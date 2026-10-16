! The three-phonon weights in two dimensions through the generic
! three_phonon_weights and the integrator's generic init: the square layer of
! the C++ tests (in-plane springs to the first and second neighbours, a
! flexural branch W = 0.3 s^2 odd under the horizontal mirror), with the
! mirror's sectors; the one-shot weights against the integrator built from
! the acoustic blocks around Gamma alone, (i, j) nodes, the states of the
! composite bands, and errors.
program test_three_phonon_2d
    use, intrinsic :: iso_c_binding, only: c_double, c_double_complex
    use tres_serols
    implicit none

    integer, parameter :: n_nodes = 16, n = 3, r = 2
    real(c_double), allocatable :: values(:, :, :), gradients(:, :, :, :)
    complex(c_double_complex), allocatable :: u(:, :, :, :), v(:, :, :, :, :)
    complex(c_double_complex) :: box(3, 3, 2, 2 * r + 1, 2 * r + 1), &
                                 bad(3, 3, 2, 4, 4)
    real(c_double) :: mirror(n, n), omega(3), e(400), top, total, h
    real(c_double) :: wn(n), dwn(2, n)
    type(three_phonon_options_t) :: options
    type(three_phonon_weights_result_t) :: a, b
    type(three_phonon_integrator_t) :: integrator
    character(:), allocatable :: msg
    integer :: i, j, w, stat

    allocate (values(n_nodes, n_nodes, n), gradients(2, n_nodes, n_nodes, n), &
              u(n, n, n_nodes, n_nodes), v(n, n, 2, n_nodes, n_nodes))
    do j = 1, n_nodes
        do i = 1, n_nodes
            call layer_node(real(i - 1, c_double) / n_nodes, &
                            real(j - 1, c_double) / n_nodes, wn, dwn, &
                            u(:, :, i, j), v(:, :, :, i, j))
            values(i, j, :) = wn
            gradients(:, i, j, :) = dwn
        end do
    end do
    mirror = 0
    mirror(1, 1) = 1
    mirror(2, 2) = 1
    mirror(3, 3) = -1
    options%n_flexural = 1
    omega = [0.9_c_double, 2.2_c_double, 3.5_c_double]

    ! one-shot, and the integrator from the blocks around Gamma (1-based:
    ! Gamma at node (1, 1), the box's centre at (r + 1, r + 1))
    call three_phonon_weights(values, gradients, u, v, [4, 8], 1, omega, a, &
                              options=options, mirror=mirror)
    call check(size(a%nodes, 1) == 2 .and. size(a%first) == 4 .and. &
               size(a%weights) > 0, "result shape")
    call check(all(a%nodes >= 1 .and. a%nodes <= n_nodes) .and. &
               all(a%bands >= 1 .and. a%bands <= n), "nodes and bands")
    do j = -r, r
        do i = -r, r
            box(:, :, :, i + r + 1, j + r + 1) = &
                v(1:3, 1:3, :, modulo(i, n_nodes) + 1, modulo(j, n_nodes) + 1)
        end do
    end do
    call integrator%init(values, gradients, u, box, options=options, &
                         mirror=mirror)
    call check(integrator%is_set(), "integrator set")
    call integrator%weights([4, 8], 1, omega, b)
    call check(all(a%first == b%first) .and. all(a%nodes == b%nodes) .and. &
               all(a%bands == b%bands) .and. all(a%weights == b%weights), &
               "integrator = one-shot")
    call integrator%weights([4, 8, 1], 1, omega, b, stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "dimension") > 0, &
               "q of the wrong dimension")

    ! emission: the nine composite bands hold nine states over omega
    top = 2.02_c_double * sqrt(maxval(values))
    e = [(top * (w - 1) / (size(e) - 1), w=1, size(e))]
    call integrator%weights([6, 3], -1, e, b)
    h = e(2) - e(1)
    total = 0
    do w = 1, size(e)
        total = total + h * merge(0.5_c_double, 1.0_c_double, &
                                  w == 1 .or. w == size(e)) * &
                sum(b%weights(b%first(w):b%first(w + 1) - 1))
    end do
    call check(abs(total - 9) < 0.05_c_double, "nine states")
    call integrator%free()
    call check(.not. integrator%is_set(), "integrator freed")

    ! the box's shape is checked
    bad = box(:, :, :, 1:4, 1:4)
    call integrator%init(values, gradients, u, bad, options=options, &
                         stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. &
               index(msg, "acoustic_velocities") > 0, "box shape")

contains

    ! The square layer at reduced q = (u1, u2): W sorted, gradients, the
    ! eigenvectors (columns) and U^T (dD/du_a) U.
    subroutine layer_node(u1, u2, w, dw, vec, vel)
        real(c_double), intent(in) :: u1, u2
        real(c_double), intent(out) :: w(n), dw(2, n)
        complex(c_double_complex), intent(out) :: vec(n, n), vel(n, n, 2)

        real(c_double) :: pi, d(n, n), dd(n, n, 2), k(2, 2), l(2), ph, s
        real(c_double) :: lam(n), m(n, n), mm(n, n), t, c, half
        integer :: bond, a, order(n), p, q
        real(c_double), parameter :: bonds(3, 4) = reshape( &
                                     [1.0_c_double, 0.0_c_double, 1.0_c_double, &
                                      0.0_c_double, 1.0_c_double, 1.0_c_double, &
                                      1.0_c_double, 1.0_c_double, 0.5_c_double, &
                                      1.0_c_double, -1.0_c_double, 0.5_c_double], &
                                     [3, 4])

        pi = acos(-1.0_c_double)
        d = 0
        dd = 0
        do bond = 1, 4
            l = bonds(1:2, bond)
            k(1, :) = [l(1) * l(1), l(1) * l(2)]
            k(2, :) = [l(1) * l(2), l(2) * l(2)]
            k = 2 * bonds(3, bond) * k / sum(l**2)
            ph = 2 * pi * (u1 * l(1) + u2 * l(2))
            d(1:2, 1:2) = d(1:2, 1:2) + k * (1 - cos(ph))
            do a = 1, 2
                dd(1:2, 1:2, a) = dd(1:2, 1:2, a) + k * 2 * pi * l(a) * sin(ph)
            end do
        end do
        s = 4 - 2 * cos(2 * pi * u1) - 2 * cos(2 * pi * u2)
        d(3, 3) = 0.3_c_double * s * s
        dd(3, 3, 1) = 0.6_c_double * s * 4 * pi * sin(2 * pi * u1)
        dd(3, 3, 2) = 0.6_c_double * s * 4 * pi * sin(2 * pi * u2)
        ! the in-plane 2 x 2 block: a rotation by t
        t = 0.5_c_double * atan2(2 * d(1, 2), d(1, 1) - d(2, 2))
        c = cos(t)
        half = sin(t)
        m = 0
        m(:, 1) = [c, half, 0.0_c_double]
        m(:, 2) = [-half, c, 0.0_c_double]
        m(3, 3) = 1
        do p = 1, n
            lam(p) = dot_product(m(:, p), matmul(d, m(:, p)))
        end do
        ! sorted by W
        order = [1, 2, 3]
        do p = 1, n - 1
            do q = p + 1, n
                if (lam(order(q)) < lam(order(p))) order([p, q]) = order([q, p])
            end do
        end do
        mm = m(:, order)
        w = lam(order)
        vec = cmplx(mm, 0.0_c_double, c_double_complex)
        do a = 1, 2
            vel(:, :, a) = cmplx(matmul(transpose(mm), matmul(dd(:, :, a), mm)), &
                                 0.0_c_double, c_double_complex)
            do p = 1, n
                dw(a, p) = real(vel(p, p, a))
            end do
        end do
    end subroutine layer_node

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_three_phonon_2d
