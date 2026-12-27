! The phonon paths of the module tres_serols: a simple cubic crystal (one
! atom, nearest- and next-nearest-neighbor springs) on a 6^3 grid, against
! the C interface on the same data in C order; options, results and
! errors.

! The progress callback is a module procedure, not an internal one: the C
! address of an internal procedure is a trampoline, which some compilers
! (flang) build on the stack, where it cannot run.
module test_phonons_callbacks
    use, intrinsic :: iso_c_binding, only: c_int, c_ptr, c_f_pointer
    use tres_serols_c, only: tsrls_phonon_progress
    implicit none
    private
    public :: stop_after_setup

contains

    ! A progress callback counting its calls (in user_data) and stopping at
    ! the first stage after the setup.
    integer(c_int) function stop_after_setup(progress, user_data) bind(c)
        type(c_ptr), value, intent(in) :: progress, user_data
        type(tsrls_phonon_progress), pointer :: p
        integer, pointer :: calls

        call c_f_pointer(progress, p)
        call c_f_pointer(user_data, calls)
        calls = calls + 1
        stop_after_setup = merge(1_c_int, 0_c_int, p%n_chunks > 0)
    end function stop_after_setup

end module test_phonons_callbacks

program test_phonons
    use, intrinsic :: iso_c_binding, only: &
        c_double, c_double_complex, c_int, c_int64_t, c_loc, c_ptr, &
        c_null_ptr, c_associated, c_funloc
    use tres_serols
    use test_phonons_callbacks, only: stop_after_setup
    use tres_serols_c, only: tsrls_phonon_grid, tsrls_phonon_options, &
                             tsrls_phonon_options_default, tsrls_phonon_dos, tsrls_phonon_greens, &
                             tsrls_phonon_pdos, tsrls_phonon_greens_matrix, tsrls_phonon_result_free, &
                             tsrls_phonon_result_dos, tsrls_phonon_result_greens, &
                             tsrls_phonon_result_pdos, tsrls_phonon_result_greens_matrix, &
                             tsrls_three_phonon_options, tsrls_three_phonon_options_default, &
                             tsrls_three_phonon_weights, tsrls_three_phonon_result_count, &
                             tsrls_three_phonon_result_get, tsrls_three_phonon_result_free
    implicit none

    integer, parameter :: ng = 6, n = 3, n_w = 16, n_m = 4
    real(c_double), allocatable :: values(:, :, :, :), &
                                   gradients(:, :, :, :, :)
    complex(c_double_complex), allocatable :: u(:, :, :, :, :), &
                                              v(:, :, :, :, :, :)
    real(c_double), allocatable, target :: values_c(:, :, :, :), &
                                           gradients_c(:, :, :, :, :)
    complex(c_double_complex), allocatable, target :: u_c(:, :, :, :, :), &
                                                      v_c(:, :, :, :, :, :), gm_c(:, :, :)
    real(c_double), allocatable :: c_a(:, :), c_b(:, :)
    real(c_double) :: pi, omega(n_w), w(n_w), wm(n_m), w_max
    type(phonon_options_t) :: options, projected
    type(tsrls_phonon_options) :: c_options
    type(tsrls_phonon_grid) :: grid
    type(c_ptr) :: h
    type(phonon_dos_result_t) :: d, d2
    type(phonon_velocity_dos_result_t) :: vd
    type(phonon_greens_result_t) :: g
    type(phonon_pdos_result_t) :: pd
    type(phonon_greens_matrix_result_t) :: gm
    type(phonon_delta_weights_result_t) :: dw
    type(three_phonon_weights_result_t) :: tp, tp2
    type(three_phonon_integrator_t) :: integrator
    complex(c_double_complex) :: av(3, 3, 3, 5, 5, 5)
    integer :: j, k
    type(tsrls_three_phonon_options) :: tp_options
    integer(c_int64_t), allocatable :: tp_start(:), tp_second(:), &
                                       tp_third(:), tp_node(:)
    real(c_double), allocatable :: tp_value(:)
    integer(c_int64_t) :: nnz
    complex(c_double_complex) :: contracted(n, n)
    character(:), allocatable :: msg
    integer :: stat, i, p
    integer, target :: calls
    logical :: seen(n)

    pi = acos(-1.0_c_double)
    call sample()
    w_max = maxval(values)
    do i = 1, n_w
        omega(i) = 1.05_c_double * sqrt(w_max) * (i - 1) / (n_w - 1)
    end do
    w = omega**2
    wm = w(4 :: 4)

    ! defaults: the C library's
    call tsrls_phonon_options_default(c_options)
    call check(options%max_depth == c_options%max_depth .and. &
               options%pair_max_depth == c_options%pair_max_depth .and. &
               options%acoustic_max_depth == c_options%acoustic_max_depth &
               .and. options%alpha == c_options%alpha .and. &
               options%max_point_span == c_options%max_point_span .and. &
               (options%resolve_conflicts .eqv. &
                (c_options%resolve_conflicts /= 0)) .and. &
               options%min_overlap == c_options%min_overlap .and. &
               options%volume_prefactor == c_options%volume_prefactor .and. &
               options%num_threads == c_options%num_threads .and. &
               options%fd_order == c_options%fd_order .and. &
               .not. allocated(options%allowed_pairs) .and. &
               c_options%n_allowed_pairs < 0 .and. &
               options%gamma_acoustic_radius == &
               c_options%gamma_acoustic_radius .and. &
               options%projected_memory_mb == c_options%projected_memory_mb &
               .and. options%progress_interval == c_options%progress_interval &
               .and. (options%average_degenerate .eqv. &
                      (c_options%average_degenerate /= 0)) .and. &
               options%degenerate_tolerance == &
               c_options%degenerate_tolerance &
               .and. (options%nonanalytic_at_gamma .eqv. &
                      (c_options%nonanalytic_at_gamma /= 0)) &
               .and. .not. options%progress .and. &
               .not. c_associated(c_options%progress), &
               "default options")

    options%gamma_acoustic_radius = 1
    options%max_depth = 3
    call phonon_dos(values, gradients, omega, d, eigenvectors=u, &
                    velocities=v, options=options)
    call phonon_greens(values, gradients, w, g, eigenvectors=u, &
                       velocities=v, options=options)
    ! the projected paths without the (costly) Gamma treatment
    projected = options
    projected%gamma_acoustic_radius = -1
    call phonon_pdos(values, gradients, omega, pd, eigenvectors=u, &
                     velocities=v, options=projected)
    call phonon_greens_matrix(values, gradients, wm, [1, 1, 2], gm, &
                              eigenvectors=u, velocities=v, &
                              options=projected)

    ! channels (each a treatment of some cubes): every band in one, the
    ! acoustic block (1, 2, 3) and the pair (1, 2) among them
    seen = .false.
    do i = 1, size(d%channels)
        seen(d%channels(i)%bands) = .true.
    end do
    call check(all(seen), "channels cover the bands")
    call check(any([(size(d%channels(i)%bands) == 3, &
                     i=1, size(d%channels))]), "the acoustic channel")
    call check(any([(is_pair_12(d%channels(i)%bands), &
                     i=1, size(d%channels))]), "the pair channel")
    call check(len(d%summary) > 0 .and. len(g%summary) > 0, "summary")
    call check(all(shape(d%n) == [n_w, size(d%channels)]) .and. &
               all(shape(g%re_g) == [n_w, size(g%channels)]) .and. &
               all(shape(pd%pdos) == [n_w, n]) .and. &
               all(shape(gm%pv) == [2 * n, 2 * n, n_m]), &
               "result shapes")
    associate (n_tot => d%total_n())
        call check(abs(n_tot(n_w) - n) < 1e-9_c_double .and. &
                   n_tot(1) == 0, "N from 0 to n_bands")
    end associate
    ! the modes' DOS adds up to the DOS with the same options (to the
    ! projected path's accuracy)
    call phonon_dos(values, gradients, omega, d2, eigenvectors=u, &
                    velocities=v, options=projected)
    associate (dos_tot => d2%total_dos())
        call check(maxval(abs(sum(pd%pdos, dim=2) - dos_tot)) &
                   < 1e-3_c_double * maxval(dos_tot), "sum of the pdos")
    end associate
    ! the velocity-weighted DOS: the DOS path's channels and g, and a
    ! symmetric tensor with a nonnegative diagonal
    call phonon_velocity_dos(values, gradients, omega, vd, eigenvectors=u, &
                             velocities=v, options=projected)
    call check(size(vd%channels) == size(d2%channels) .and. &
               all(shape(vd%tensor) == [3, 3, n_w, size(vd%channels)]), &
               "velocity DOS shapes")
    call check(maxval(abs(vd%dos - d2%dos)) &
               < 1e-12_c_double * maxval(abs(d2%dos)), "velocity DOS g")
    call check(all(vd%tensor == reshape(vd%tensor, shape(vd%tensor), &
                                        order=[2, 1, 3, 4])) .and. &
               all(vd%tensor(1, 1, :, :) >= 0) .and. &
               all(vd%tensor(3, 3, :, :) >= 0), "velocity DOS tensor")
    do p = 1, n_m
        call check(maxval(abs(gm%pv(:, :, p) - &
                              conjg(transpose(gm%pv(:, :, p))))) &
                   < 1e-12_c_double * max(1.0_c_double, &
                                          maxval(abs(gm%pv))), &
                   "pv Hermitian")
    end do

    ! the delta weights: their one-cell matrices are the supercell's
    ! diagonal blocks, and they contract to delta
    call phonon_delta_weights(values, gradients, wm, dw, eigenvectors=u, &
                              velocities=v, options=projected)
    call check(size(dw%first) == n_m + 1 .and. &
               dw%first(n_m + 1) == size(dw%weights) + 1, "weights' layout")
    do p = 1, n_m
        call check(same_c(dw%pv(:, :, p), gm%pv(1:n, 1:n, p)) &
                   .and. same_c(dw%delta(:, :, p), &
                                gm%delta(1:n, 1:n, p)), &
                   "one-cell matrices")
        contracted = 0
        do i = dw%first(p), dw%first(p + 1) - 1
            associate (node => dw%nodes(:, i), b => dw%bands(:, i))
                contracted = contracted + dw%weights(i) * matmul( &
                             u(:, b(1):b(1), node(1), node(2), node(3)), &
                             conjg(transpose(u(:, b(2):b(2), node(1), &
                                               node(2), node(3)))))
            end associate
        end do
        call check(same_c(contracted, dw%delta(:, :, p)), &
                   "the weights contract to delta")
    end do

    ! the same data in C order through the C interface
    allocate (values_c(ng, ng, ng, n), gradients_c(3, ng, ng, ng, n), &
              u_c(n, n, ng, ng, ng), v_c(n, n, 3, ng, ng, ng))
    values_c = reshape(values, shape(values_c), order=[3, 2, 1, 4])
    gradients_c = reshape(gradients, shape(gradients_c), &
                          order=[1, 4, 3, 2, 5])
    u_c = reshape(u, shape(u_c), order=[2, 1, 5, 4, 3])
    v_c = reshape(v, shape(v_c), order=[2, 1, 3, 6, 5, 4])
    grid%bands%n_bands = n
    grid%bands%shape = ng
    grid%bands%values = c_loc(values_c)
    grid%bands%values_strides = strides([n, ng, ng, ng])
    grid%bands%gradients = c_loc(gradients_c)
    grid%bands%gradients_strides = strides([n, ng, ng, ng, 3])
    grid%eigenvectors = c_loc(u_c)
    grid%eigenvectors_strides = strides([ng, ng, ng, n, n])
    grid%velocities = c_loc(v_c)
    grid%velocities_strides = strides([ng, ng, ng, 3, n, n])
    c_options%gamma_acoustic_radius = 1
    c_options%max_depth = 3

    allocate (c_a(n_w, size(d%channels)), c_b(n_w, size(d%channels)))
    call check(tsrls_phonon_dos(grid, omega, int(n_w, c_int64_t), &
                                c_options, h) == tsrls_ok, "C dos")
    call check(tsrls_phonon_result_dos(h, c_a, c_b) == tsrls_ok, "C dos values")
    call tsrls_phonon_result_free(h)
    call check(same(d%n, c_a) .and. same(d%dos, c_b), "dos: Fortran = C")

    call check(tsrls_phonon_greens(grid, w, int(n_w, c_int64_t), c_options, h) == tsrls_ok, "C greens")
    call check(tsrls_phonon_result_greens(h, c_a, c_b) == tsrls_ok, &
               "C greens values")
    call tsrls_phonon_result_free(h)
    call check(same(g%re_g, c_a) .and. same(g%im_g, c_b), &
               "greens: Fortran = C")

    deallocate (c_a)
    allocate (c_a(n_w, n))
    c_options%gamma_acoustic_radius = -1
    call check(tsrls_phonon_pdos(grid, omega, int(n_w, c_int64_t), &
                                 c_options, h) == tsrls_ok, "C pdos")
    call check(tsrls_phonon_result_pdos(h, c_a) == tsrls_ok, "C pdos values")
    call tsrls_phonon_result_free(h)
    call check(same(pd%pdos, c_a), "pdos: Fortran = C")

    allocate (gm_c(2 * n, 2 * n, n_m))
    call check(tsrls_phonon_greens_matrix(grid, wm, int(n_m, c_int64_t), &
                                          [1_c_int, 1_c_int, 2_c_int], &
                                          c_options, h) == tsrls_ok, &
               "C Green's-function matrix")
    call check(tsrls_phonon_result_greens_matrix(h, c_loc(gm_c), c_null_ptr) &
               == tsrls_ok, "C Green's-function matrix values")
    call tsrls_phonon_result_free(h)
    ! gm_c(column, row, point)
    do p = 1, n_m
        call check(same_c(gm%pv(:, :, p), &
                          transpose(gm_c(:, :, p))), "Green's-function matrix: Fortran = C")
    end do

    ! three-phonon processes: the same weights as through the C interface,
    ! in 1-based nodes and bands
    call three_phonon_weights(values, gradients, u, v, [3, 2, 1], -1, &
                              omega(5 :: 4), tp)
    call check(size(tp%first) == size(omega(5 :: 4)) + 1 .and. &
               tp%first(1) == 1 .and. tp%first(size(tp%first)) &
               == size(tp%weights) + 1 .and. all(tp%weights > 0) .and. &
               all(tp%bands >= 1 .and. tp%bands <= n) .and. &
               all(tp%nodes >= 1 .and. tp%nodes <= ng) .and. &
               tp%n_cone_cells_integrated > 0, "three-phonon weights")
    call three_phonon_weights(values, gradients, u, v, [3, 2, 1], -1, &
                              omega(5 :: 4), tp2, &
                              options=three_phonon_options_t(acoustic_block=.false.))
    call check(tp2%n_cone_cells == 0 .and. size(tp2%weights) > 0, &
               "three-phonon weights without the acoustic block")
    call tsrls_three_phonon_options_default(tp_options)
    call check(tsrls_three_phonon_weights(grid, [2_c_int64_t, 1_c_int64_t, &
                                                 0_c_int64_t], -1_c_int, omega(5 :: 4), &
                                          int(size(omega(5 :: 4)), c_int64_t), &
                                          tp_options, h) == tsrls_ok, &
               "C three-phonon weights")
    nnz = tsrls_three_phonon_result_count(h)
    allocate (tp_start(size(tp%first)), tp_second(nnz), tp_third(nnz), &
              tp_node(nnz), tp_value(nnz))
    call check(tsrls_three_phonon_result_get(h, tp_start, tp_second, &
                                             tp_third, tp_node, tp_value) &
               == tsrls_ok, "C three-phonon values")
    call tsrls_three_phonon_result_free(h)
    call check(nnz == size(tp%weights) .and. all(tp_start + 1 == tp%first) &
               .and. all(tp_second + 1 == tp%bands(1, :)) .and. &
               all(tp_third + 1 == tp%bands(2, :)) .and. &
               all(tp_node == (tp%nodes(1, :) - 1) * ng * ng &
                   + (tp%nodes(2, :) - 1) * ng + tp%nodes(3, :) - 1) .and. &
               all(tp_value == tp%weights), "three-phonon: Fortran = C")
    ! the integrator, from the acoustic velocity blocks around Gamma (node
    ! (1, 1, 1)) alone, answers the same query
    do k = 1, 5
        do j = 1, 5
            do i = 1, 5
                av(:, :, :, i, j, k) = v(1:3, 1:3, :, modulo(i - 3, ng) + 1, &
                                         modulo(j - 3, ng) + 1, &
                                         modulo(k - 3, ng) + 1)
            end do
        end do
    end do
    call integrator%init(values, gradients, u, av)
    call check(integrator%is_set(), "integrator set")
    call integrator%weights([3, 2, 1], -1, omega(5 :: 4), tp2)
    call check(all(tp2%first == tp%first) .and. all(tp2%bands == tp%bands) &
               .and. all(tp2%nodes == tp%nodes) .and. &
               all(tp2%weights == tp%weights), "integrator = one-shot")
    call integrator%free()
    call integrator%weights([3, 2, 1], -1, omega(5 :: 4), tp2, stat=stat, &
                            errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "not set") > 0, &
               "integrator not set")
    call three_phonon_weights(values, gradients, u, v, [3, 2, 1], 0, &
                              omega(5 :: 4), tp, stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "sign") > 0 &
               .and. .not. allocated(tp%weights), "three-phonon sign")

    ! allowed_pairs empty and no Gamma treatment: every band alone
    options%gamma_acoustic_radius = -1
    allocate (options%allowed_pairs(0))
    call phonon_dos(values, gradients, omega, d, eigenvectors=u, &
                    velocities=v, options=options)
    call check(size(d%channels) == n .and. &
               all([(size(d%channels(i)%bands) == 1, i=1, n)]), &
               "allowed_pairs")

    ! errors
    call phonon_pdos(values, gradients, omega, pd, stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "eigenvectors") > 0 &
               .and. .not. allocated(pd%pdos), "pdos without eigenvectors")
    call phonon_greens(values, gradients, w, g, eigenvectors=u(:, :, 2:, :, :), &
                       stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "eigenvectors") > 0 &
               .and. .not. allocated(g%re_g), "eigenvector shape")
    options%fd_order = 3
    call phonon_dos(values, gradients, omega, d, options=options, &
                    stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "fd_order") > 0 &
               .and. .not. allocated(d%n), "error from the library")

    ! the progress: a line per report to stderr, or a callback of one's own
    ! (here stopping the computation after the setup)
    projected%progress = .true.
    call phonon_pdos(values, gradients, omega(2:3), pd, eigenvectors=u, &
                     velocities=v, options=projected, stat=stat, errmsg=msg)
    call check(stat == 0 .and. allocated(pd%pdos), "progress to stderr")
    projected%progress_callback = c_funloc(stop_after_setup)
    projected%progress_data = c_loc(calls)
    calls = 0
    call phonon_pdos(values, gradients, omega(2:3), pd, eigenvectors=u, &
                     velocities=v, options=projected, stat=stat, errmsg=msg)
    call check(stat == tsrls_stopped .and. index(msg, "progress") > 0 &
               .and. .not. allocated(pd%pdos) .and. calls == 2, &
               "progress callback")

contains

    ! The grid data: W, its gradients, the eigenvectors U and velocity
    ! matrices U^T dD/dx_a U of D(x) = sum_R k_R (1 - cos 2 pi x.R) R^ R^T.
    subroutine sample()
        integer :: neighbors(3, 18), a, b, ii, j, k, m
        real(c_double) :: x(3), dyn(3, 3), d_dyn(3, 3, 3), vecs(3, 3), &
                          w3(3), rv(3), spring, phase

        m = 0
        do ii = -1, 1
            do j = -1, 1
                do k = -1, 1
                    if (sum([ii, j, k]**2) == 1 .or. &
                        sum([ii, j, k]**2) == 2) then
                        m = m + 1
                        neighbors(:, m) = [ii, j, k]
                    end if
                end do
            end do
        end do
        allocate (values(ng, ng, ng, n), gradients(3, ng, ng, ng, n), &
                  u(n, n, ng, ng, ng), v(n, n, 3, ng, ng, ng))
        do k = 1, ng
            do j = 1, ng
                do ii = 1, ng
                    x = real([ii, j, k] - 1, c_double) / ng
                    dyn = 0
                    d_dyn = 0
                    do m = 1, size(neighbors, 2)
                        rv = neighbors(:, m)
                        spring = merge(1.0_c_double, 0.4_c_double, &
                                       sum(rv**2) == 1)
                        phase = 2 * pi * dot_product(x, rv)
                        do b = 1, 3
                            do a = 1, 3
                                dyn(a, b) = dyn(a, b) + spring &
                                            * (1 - cos(phase)) * rv(a) &
                                            * rv(b) / sum(rv**2)
                                d_dyn(a, b, :) = d_dyn(a, b, :) + spring &
                                                 * 2 * pi * rv &
                                                 * sin(phase) * rv(a) &
                                                 * rv(b) / sum(rv**2)
                            end do
                        end do
                    end do
                    call eigh3(dyn, w3, vecs)
                    values(ii, j, k, :) = w3
                    u(:, :, ii, j, k) = vecs
                    do a = 1, 3
                        v(:, :, a, ii, j, k) = matmul(transpose(vecs), &
                                                      matmul(d_dyn(:, :, a), &
                                                             vecs))
                        do b = 1, n
                            gradients(a, ii, j, k, b) = dot_product( &
                                                        vecs(:, b), matmul(d_dyn(:, :, a), &
                                                                           vecs(:, b)))
                        end do
                    end do
                end do
            end do
        end do
    end subroutine sample

    ! Eigenvalues (ascending) and eigenvectors (columns) of a real symmetric
    ! 3 x 3 matrix, by Jacobi rotations.
    subroutine eigh3(a, w3, vecs)
        real(c_double), intent(in) :: a(3, 3)
        real(c_double), intent(out) :: w3(3), vecs(3, 3)
        real(c_double) :: b(3, 3), j(3, 3), theta, t, c, s
        integer :: sweep, p, q, order(3)

        b = a
        vecs = 0
        do p = 1, 3
            vecs(p, p) = 1
        end do
        do sweep = 1, 50
            if (b(1, 2)**2 + b(1, 3)**2 + b(2, 3)**2 &
                <= 1e-32_c_double * sum(b**2)) exit
            do p = 1, 2
                do q = p + 1, 3
                    if (b(p, q) == 0) cycle
                    theta = (b(q, q) - b(p, p)) / (2 * b(p, q))
                    t = sign(1.0_c_double, theta) &
                        / (abs(theta) + sqrt(theta**2 + 1))
                    c = 1 / sqrt(t**2 + 1)
                    s = t * c
                    j = 0
                    j(1, 1) = 1
                    j(2, 2) = 1
                    j(3, 3) = 1
                    j(p, p) = c
                    j(q, q) = c
                    j(p, q) = s
                    j(q, p) = -s
                    b = matmul(transpose(j), matmul(b, j))
                    vecs = matmul(vecs, j)
                end do
            end do
        end do
        order = [1, 2, 3]
        do p = 1, 2
            do q = p + 1, 3
                if (b(order(q), order(q)) < b(order(p), order(p))) &
                    order([p, q]) = order([q, p])
            end do
        end do
        w3 = [(b(order(p), order(p)), p=1, 3)]
        vecs = vecs(:, order)
    end subroutine eigh3

    logical function is_pair_12(bands)
        integer, intent(in) :: bands(:)
        is_pair_12 = .false.
        if (size(bands) == 2) is_pair_12 = all(bands == [1, 2])
    end function is_pair_12

    ! Row-major strides (in elements) of C dimensions dims.
    function strides(dims) result(s)
        integer, intent(in) :: dims(:)
        integer(c_int64_t) :: s(size(dims))
        integer :: a

        s(size(dims)) = 1
        do a = size(dims) - 1, 1, -1
            s(a) = s(a + 1) * dims(a + 1)
        end do
    end function strides

    ! Equal up to rounding (the threads' order of summation).
    logical function same(a, b)
        real(c_double), intent(in) :: a(:, :), b(:, :)
        same = all(abs(a - b) <= 1e-12_c_double * max(1.0_c_double, &
                                                      maxval(abs(b))))
    end function same

    logical function same_c(a, b)
        complex(c_double_complex), intent(in) :: a(:, :), b(:, :)
        same_c = all(abs(a - b) <= 1e-12_c_double * max(1.0_c_double, &
                                                        maxval(abs(b))))
    end function same_c

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_phonons
