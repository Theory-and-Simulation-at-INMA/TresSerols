! The band paths of the module tres_serols against the C interface: two
! bands on a 6 x 8 x 5 grid in Fortran order, the same data in C order
! through tres_serols_c; non-contiguous sections, masks, options, errors.
program test_bands
    use, intrinsic :: iso_c_binding, only: c_double, c_int64_t, c_loc
    use tres_serols
    use tres_serols_c, only: tsrls_band_grid, tsrls_spectra_options, &
                             tsrls_spectra_options_default, tsrls_band_dos, tsrls_band_greens, &
                             tsrls_band_velocity_dos
    implicit none

    integer, parameter :: na = 6, nb = 8, nc = 5, n_bands = 2, n_e = 57
    real(c_double), allocatable :: values(:, :, :, :), &
                                   gradients(:, :, :, :, :), wide(:, :, :, :), n(:, :), dos(:, :), &
                                   re_g(:, :), im_g(:, :), n2(:, :), dos2(:, :)
    real(c_double), allocatable, target :: values_c(:, :, :, :), &
                                           gradients_c(:, :, :, :, :)
    real(c_double) :: energies(n_e), c_n(n_e, n_bands), &
                      c_dos(n_e, n_bands), c_re_g(n_e, n_bands), c_im_g(n_e, n_bands), &
                      c_t(n_e, 6, n_bands)
    real(c_double), allocatable :: tensor(:, :, :, :)
    real(c_double) :: pi
    logical :: mask(na, nb, nc, n_bands)
    type(spectra_options_t) :: options
    type(tsrls_spectra_options) :: c_options
    type(tsrls_band_grid) :: grid
    character(:), allocatable :: msg
    type(band_delta_weights_result_t) :: weights
    real(c_double) :: g_sum
    integer :: stat, w, b, e

    pi = acos(-1.0_c_double)
    call sample(values, gradients)
    do w = 1, n_e
        energies(w) = -0.5_c_double + 9 * real(w - 1, c_double) / (n_e - 1)
    end do

    ! defaults: the C library's
    call tsrls_spectra_options_default(c_options)
    call check(options%max_depth == c_options%max_depth .and. &
               options%volume_prefactor == c_options%volume_prefactor .and. &
               options%degeneracy == c_options%degeneracy .and. &
               options%num_threads == c_options%num_threads, &
               "default options")

    options%degeneracy = 2
    call band_dos(values, gradients, energies, n, dos, options)
    call band_greens(values, gradients, energies, re_g, im_g, options)
    call check(all(shape(n) == [n_e, n_bands]) .and. &
               all(shape(re_g) == [n_e, n_bands]), "result shapes")
    call check(abs(n(n_e, 1) - 2) < 1e-12_c_double .and. &
               abs(n(n_e, 2) - 2) < 1e-12_c_double, "degeneracy")
    call check(maxval(abs(im_g + pi * dos)) < 1e-9 * maxval(dos), &
               "Im G = -pi g")

    ! the same data in C's row-major order through the C interface
    allocate (values_c(nc, nb, na, n_bands), &
              gradients_c(3, nc, nb, na, n_bands))
    values_c = reshape(values, shape(values_c), order=[3, 2, 1, 4])
    gradients_c = reshape(gradients, shape(gradients_c), &
                          order=[1, 4, 3, 2, 5])
    grid%n_bands = n_bands
    grid%shape = [na, nb, nc]
    grid%values = c_loc(values_c)
    grid%values_strides = [int(na * nb * nc, c_int64_t), &
                           int(nb * nc, c_int64_t), int(nc, c_int64_t), &
                           1_c_int64_t]
    grid%gradients = c_loc(gradients_c)
    grid%gradients_strides = [3 * grid%values_strides, 1_c_int64_t]
    c_options%degeneracy = 2
    call check(tsrls_band_dos(grid, energies, int(n_e, c_int64_t), &
                              c_options, n=c_n, dos=c_dos) == tsrls_ok, "C dos")
    call check(tsrls_band_greens(grid, energies, int(n_e, c_int64_t), &
                                 c_options, re_g=c_re_g, im_g=c_im_g) &
               == tsrls_ok, "C greens")
    call check(same(n, c_n) .and. same(dos, c_dos) .and. &
               same(re_g, c_re_g) .and. same(im_g, c_im_g), &
               "Fortran order = C order")

    ! a non-contiguous section: the bands interleaved with others
    allocate (wide(na, nb, nc, 2 * n_bands))
    wide = -7
    wide(:, :, :, 1 :: 2) = values
    call band_dos(wide(:, :, :, 1 :: 2), gradients, energies, n2, dos2, &
                  options)
    call check(same(n2, n) .and. same(dos2, dos), "non-contiguous input")

    ! a mask: band 2 off, band 1 unchanged
    mask = .true.
    mask(:, :, :, 2) = .false.
    call band_dos(values, gradients, energies, n2, dos2, options, mask)
    call check(same(n2(:, 1:1), n(:, 1:1)) .and. &
               same(dos2(:, 1:1), dos(:, 1:1)) .and. &
               all(n2(:, 2) == 0) .and. all(dos2(:, 2) == 0), "mask")
    ! half the cubes of band 1 (i <= na / 2): about half its states
    mask = .false.
    mask(1:na / 2, :, :, 1) = .true.
    call band_dos(values, gradients, energies, n2, dos2, options, mask)
    call check(abs(n2(n_e, 1) - 1) < 1e-12_c_double, "partial mask")

    ! the delta-function weights: positive, valid indices, and summed over
    ! the nodes they are g
    call band_delta_weights(values, gradients, energies, weights, options)
    call check(size(weights%first) == n_e + 1 .and. weights%first(1) == 1 &
               .and. weights%first(n_e + 1) == size(weights%weights) + 1, &
               "delta weights' layout")
    call check(all(weights%weights > 0) .and. &
               all(weights%bands >= 1 .and. weights%bands <= n_bands) .and. &
               all(weights%nodes(1, :) >= 1 .and. weights%nodes(1, :) <= na) &
               .and. all(weights%nodes(2, :) >= 1 .and. &
                         weights%nodes(2, :) <= nb) &
               .and. all(weights%nodes(3, :) >= 1 .and. &
                         weights%nodes(3, :) <= nc), "delta weights' indices")
    do w = 1, n_e
        do b = 1, n_bands
            g_sum = 0
            do e = weights%first(w), weights%first(w + 1) - 1
                if (weights%bands(e) == b) g_sum = g_sum + weights%weights(e)
            end do
            call check(abs(g_sum - dos(w, b)) <= &
                       1e-12_c_double * maxval(abs(dos)), "sum of the weights")
        end do
    end do
    mask = .true.
    mask(:, :, :, 1) = .false.
    call band_delta_weights(values, gradients, energies, weights, options, &
                            mask)
    call check(all(weights%bands == 2) .and. size(weights%bands) > 0, &
               "delta weights with a mask")

    ! the velocity-weighted DOS: g from the same points, a symmetric tensor
    ! (nearly diagonal for these separable bands, each even about some u_a:
    ! the quadrature is not mirror-symmetric, so only to its error), and
    ! the C interface's components
    call band_velocity_dos(values, gradients, energies, tensor, dos2, &
                           options)
    call check(all(shape(tensor) == [3, 3, n_e, n_bands]), "tensor shape")
    call check(same(dos2, dos), "velocity DOS's g")
    call check(all(tensor == reshape(tensor, shape(tensor), &
                                     order=[2, 1, 3, 4])), "symmetric tensor")
    call check(all(tensor(1, 1, :, :) >= 0) .and. &
               maxval(abs(tensor(1, 2, :, :))) < 1e-3 * maxval(tensor), &
               "diagonal tensor")
    call check(tsrls_band_velocity_dos(grid, energies, int(n_e, c_int64_t), &
                                       c_options, tensor=c_t, dos=c_dos) &
               == tsrls_ok, "C velocity DOS")
    call check(same(tensor(1, 1, :, :), c_t(:, 1, :)) .and. &
               same(tensor(3, 3, :, :), c_t(:, 3, :)) .and. &
               same(tensor(2, 3, :, :), c_t(:, 4, :)) .and. &
               same(tensor(1, 3, :, :), c_t(:, 5, :)) .and. &
               same(tensor(1, 2, :, :), c_t(:, 6, :)) .and. &
               same(dos2, c_dos), "velocity DOS: Fortran order = C order")
    mask = .true.
    mask(:, :, :, 2) = .false.
    call band_velocity_dos(values, gradients, energies, tensor, dos2, &
                           options, mask)
    call check(all(tensor(:, :, :, 2) == 0) .and. &
               same(dos2(:, 1:1), dos(:, 1:1)), "velocity DOS with a mask")

    ! errors, reported through stat and errmsg
    call band_dos(values, gradients(:, :, :, 2:, :), energies, n2, dos2, &
                  stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "gradients") > 0 &
               .and. .not. allocated(n2), "shape mismatch")
    call band_greens(values, gradients, energies, re_g, im_g, &
                     mask=mask(:, :, 1:2, :), stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "mask") > 0 &
               .and. .not. allocated(re_g), "mask shape")
    options%max_depth = -1
    call band_greens(values, gradients, energies, re_g, im_g, options, &
                     stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. &
               msg == "max_depth must be >= 0" .and. &
               .not. allocated(re_g), "error from the library")
    ! success resets them
    options%max_depth = 2
    call band_dos(values, gradients, energies, n2, dos2, options, &
                  stat=stat, errmsg=msg)
    call check(stat == 0 .and. msg == "" .and. allocated(n2), "success")

contains

    ! Band 1: sum_a (1 - cos 2 pi u_a), in [0, 6]; band 2: 4 + cos 2 pi u_1
    ! + 0.5 sin 2 pi u_2 - 0.3 cos 4 pi u_3, in [2.2, 5.8]
    subroutine sample(values, gradients)
        real(c_double), allocatable, intent(out) :: values(:, :, :, :), &
                                                    gradients(:, :, :, :, :)
        real(c_double) :: u(3), t(3)
        integer :: i, j, k

        allocate (values(na, nb, nc, n_bands), &
                  gradients(3, na, nb, nc, n_bands))
        do k = 1, nc
            do j = 1, nb
                do i = 1, na
                    u = [real(i - 1, c_double) / na, &
                         real(j - 1, c_double) / nb, &
                         real(k - 1, c_double) / nc]
                    t = 2 * pi * u
                    values(i, j, k, 1) = sum(1 - cos(t))
                    gradients(:, i, j, k, 1) = 2 * pi * sin(t)
                    values(i, j, k, 2) = 4 + cos(t(1)) &
                                         + 0.5_c_double * sin(t(2)) &
                                         - 0.3_c_double * cos(2 * t(3))
                    gradients(:, i, j, k, 2) = &
                        2 * pi*[-sin(t(1)), &
                                0.5_c_double * cos(t(2)), &
                                0.6_c_double * sin(2 * t(3))]
                end do
            end do
        end do
    end subroutine sample

    ! Equal up to rounding (the threads' order of summation).
    logical function same(a, b)
        real(c_double), intent(in) :: a(:, :), b(:, :)
        same = all(abs(a - b) <= 1e-12_c_double * max(1.0_c_double, &
                                                      maxval(abs(b))))
    end function same

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_bands
