! The projected paths in one and two dimensions through the generic
! phonon_pdos, phonon_greens_matrix and phonon_delta_weights: a diatomic
! chain (masses 1 and 2, spring 1) and the in-plane modes of a square
! lattice (nearest springs 1, diagonal ones 1/2). The projected DOS adds up
! to the DOS, the trace of Gamma is the bands' G, the delta weights
! reproduce Gamma^delta, and the supercell's matrices are Hermitian.
program test_projected_low
    use, intrinsic :: iso_c_binding, only: c_double, c_double_complex
    use tres_serols
    implicit none

    real(c_double), parameter :: pi = acos(-1.0_c_double)
    integer, parameter :: n1 = 24, n2 = 12

    call chain()
    call layer()

contains

    ! The eigenvalues (ascending), their derivatives along dd and the
    ! eigenvectors of the Hermitian 2 x 2 matrix d.
    subroutine eig2(d, dd, w, dw, v)
        complex(c_double_complex), intent(in) :: d(2, 2), dd(2, 2)
        real(c_double), intent(out) :: w(2), dw(2)
        complex(c_double_complex), intent(out) :: v(2, 2)
        real(c_double) :: a, b, r
        integer :: k

        a = real(d(1, 1))
        b = real(d(2, 2))
        r = sqrt(((a - b) / 2)**2 + abs(d(1, 2))**2)
        w = [(a + b) / 2 - r, (a + b) / 2 + r]
        if (abs(d(1, 2)) < 1e-14_c_double) then
            if (a <= b) then
                v(:, 1) = [(1.0_c_double, 0.0_c_double), (0.0_c_double, 0.0_c_double)]
                v(:, 2) = [(0.0_c_double, 0.0_c_double), (1.0_c_double, 0.0_c_double)]
            else
                v(:, 1) = [(0.0_c_double, 0.0_c_double), (1.0_c_double, 0.0_c_double)]
                v(:, 2) = [(1.0_c_double, 0.0_c_double), (0.0_c_double, 0.0_c_double)]
            end if
        else
            do k = 1, 2
                v(:, k) = [d(1, 2), cmplx(w(k) - a, 0.0_c_double, c_double_complex)]
                v(:, k) = v(:, k) / sqrt(sum(abs(v(:, k))**2))
            end do
        end if
        do k = 1, 2
            dw(k) = real(dot_product(v(:, k), matmul(dd, v(:, k))))
        end do
    end subroutine eig2

    subroutine chain()
        real(c_double) :: values(n1, 2), gradients(n1, 2), t
        complex(c_double_complex) :: u(2, 2, n1), d(2, 2), dd(2, 2), c
        real(c_double) :: w(2), dw(2), omega(3), wq(2)
        type(phonon_pdos_result_t) :: p
        type(phonon_dos_result_t) :: dos
        type(phonon_greens_result_t) :: g
        type(phonon_greens_matrix_result_t) :: gm
        type(phonon_delta_weights_result_t) :: dwt
        integer :: i

        do i = 1, n1
            t = 2 * pi * (i - 1) / n1
            c = -(1 + exp(cmplx(0.0_c_double, -t, c_double_complex))) / sqrt(2.0_c_double)
            d = reshape([cmplx(2.0_c_double, 0.0_c_double, c_double_complex), conjg(c), &
                         c, cmplx(1.0_c_double, 0.0_c_double, c_double_complex)], [2, 2])
            c = cmplx(0.0_c_double, 2 * pi, c_double_complex) * &
                exp(cmplx(0.0_c_double, -t, c_double_complex)) / sqrt(2.0_c_double)
            dd = reshape([(0.0_c_double, 0.0_c_double), conjg(c), c, &
                          (0.0_c_double, 0.0_c_double)], [2, 2])
            call eig2(d, dd, w, dw, u(:, :, i))
            values(i, :) = w
            gradients(i, :) = dw
        end do
        omega = [0.3_c_double, 0.9_c_double, 1.6_c_double]
        call phonon_pdos(values, gradients, omega, p, u)
        call phonon_dos(values, gradients, omega, dos)
        call check(all(shape(p%pdos) == [3, 2]), "1-D pdos shape")
        call check(all(abs(sum(p%pdos, dim=2) - dos%total_dos()) &
                       < 1e-10_c_double * dos%total_dos()), "1-D pdos sums to the DOS")
        wq = [0.5_c_double, 2.5_c_double]
        call phonon_greens(values, gradients, wq, g)
        call phonon_greens_matrix(values, gradients, wq, 2, gm, u)
        call check(all(shape(gm%gamma_pv) == [4, 4, 2]), "1-D supercell shape")
        call check(maxval(abs(gm%gamma_pv(:, :, 1) &
                              - conjg(transpose(gm%gamma_pv(:, :, 1))))) < 1e-12_c_double, &
                   "1-D Gamma^PV Hermitian")
        call phonon_delta_weights(values, gradients, wq, dwt, u)
        call check(size(dwt%nodes, 1) == 1, "1-D nodes")
        do i = 1, 2
            call check(abs(-pi * real(trace(dwt%gamma_delta(:, :, i))) &
                           - sum(g%im_g(i, :))) &
                       < 1e-9_c_double * (1 + abs(sum(g%im_g(i, :)))), &
                       "1-D trace of Gamma^delta")
        end do
        call check_weights(dwt, reshape(u, [2, 2, n1]), [n1], "1-D")
    end subroutine chain

    subroutine layer()
        real(c_double) :: values(n2, n2, 2), gradients(2, n2, n2, 2)
        complex(c_double_complex) :: u(2, 2, n2, n2), d(2, 2), dd(2, 2, 2)
        real(c_double) :: w(2), dw(2), x, y, cc, omega(3), wq(2)
        type(phonon_options_t) :: options
        type(phonon_pdos_result_t) :: p
        type(phonon_dos_result_t) :: dos
        type(phonon_greens_result_t) :: g
        type(phonon_greens_matrix_result_t) :: gm
        type(phonon_delta_weights_result_t) :: dwt
        integer :: i, j, a

        do j = 1, n2
            do i = 1, n2
                x = 2 * pi * (i - 1) / n2
                y = 2 * pi * (j - 1) / n2
                cc = 1 - cos(x) * cos(y)
                d = reshape(cmplx([2 * (1 - cos(x)) + cc, sin(x) * sin(y), &
                                   sin(x) * sin(y), 2 * (1 - cos(y)) + cc], &
                                  0.0_c_double, c_double_complex), [2, 2])
                dd(:, :, 1) = 2 * pi * reshape(cmplx([2 * sin(x) + sin(x) * cos(y), &
                                                      cos(x) * sin(y), cos(x) * sin(y), &
                                                      sin(x) * cos(y)], 0.0_c_double, &
                                                     c_double_complex), [2, 2])
                dd(:, :, 2) = 2 * pi * reshape(cmplx([cos(x) * sin(y), sin(x) * cos(y), &
                                                      sin(x) * cos(y), &
                                                      2 * sin(y) + cos(x) * sin(y)], &
                                                     0.0_c_double, c_double_complex), &
                                               [2, 2])
                do a = 1, 2
                    call eig2(d, dd(:, :, a), w, dw, u(:, :, i, j))
                    gradients(a, i, j, :) = dw
                end do
                values(i, j, :) = w
            end do
        end do
        options%gamma_acoustic_radius = 2
        omega = [0.2_c_double, 1.5_c_double, 2.2_c_double]
        call phonon_pdos(values, gradients, omega, p, u, options=options)
        call phonon_dos(values, gradients, omega, dos, u, options=options)
        call check(all(abs(sum(p%pdos, dim=2) - dos%total_dos()) &
                       < 1e-9_c_double * dos%total_dos()), "2-D pdos sums to the DOS")
        wq = [-1.0_c_double, 2.25_c_double]
        call phonon_greens(values, gradients, wq, g, u, options=options)
        call phonon_greens_matrix(values, gradients, wq, [2, 1], gm, u, &
                                  options=options)
        call check(all(shape(gm%gamma_pv) == [4, 4, 2]), "2-D supercell shape")
        call check(abs(real(trace(gm%gamma_pv(1:2, 1:2, 1))) &
                       - sum(g%re_g(1, :))) &
                   < 1e-9_c_double * (1 + abs(sum(g%re_g(1, :)))), &
                   "2-D trace of Gamma^PV")
        call phonon_delta_weights(values, gradients, wq, dwt, u, options=options)
        call check(size(dwt%nodes, 1) == 2, "2-D nodes")
        call check_weights(dwt, reshape(u, [2, 2, n2 * n2]), [n2, n2], "2-D")
    end subroutine layer

    ! sum_e weights(e) U(:, b1) U(:, b2)^H = gamma_delta at each energy
    subroutine check_weights(dwt, u, grid, what)
        type(phonon_delta_weights_result_t), intent(in) :: dwt
        complex(c_double_complex), intent(in) :: u(:, :, :)
        integer, intent(in) :: grid(:)
        character(*), intent(in) :: what
        complex(c_double_complex) :: s(2, 2)
        integer :: w, e, m

        do w = 1, size(dwt%first) - 1
            s = 0
            do e = dwt%first(w), dwt%first(w + 1) - 1
                ! column-major flat index of the node (i, j)
                m = dwt%nodes(1, e)
                if (size(grid) == 2) m = m + grid(1) * (dwt%nodes(2, e) - 1)
                s = s + dwt%weights(e) * &
                    matmul(reshape(u(:, dwt%bands(1, e), m), [2, 1]), &
                           conjg(reshape(u(:, dwt%bands(2, e), m), [1, 2])))
            end do
            call check(maxval(abs(s - dwt%gamma_delta(:, :, w))) &
                       < 1e-12_c_double * (1 + maxval(abs(s))), &
                       what//" weights reproduce Gamma^delta")
        end do
    end subroutine check_weights

    function trace(a) result(t)
        complex(c_double_complex), intent(in) :: a(:, :)
        complex(c_double_complex) :: t
        integer :: i
        t = 0
        do i = 1, size(a, 1)
            t = t + a(i, i)
        end do
    end function trace

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_projected_low
