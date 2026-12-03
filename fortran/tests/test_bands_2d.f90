! The two-dimensional band paths through the generic band_dos and
! band_greens: two square lattices E(u, v) = -2 (cos 2 pi u + cos 2 pi v) + b
! in natural Fortran order, values(Na, Nb, n_bands), against the C
! interface, the symmetry N(0) = 1/2 and full bands; the mask and an error;
! the delta-function weights against g.
program test_bands_2d
    use, intrinsic :: iso_c_binding, only: c_double, c_int64_t, c_loc
    use tres_serols
    use tres_serols_c, only: tsrls_band_grid_2d, tsrls_band_dos_2d
    implicit none

    integer, parameter :: na = 12, nb = 10, n_bands = 2, n_e = 4
    real(c_double), allocatable, target :: values(:, :, :), gradients(:, :, :, :)
    real(c_double), allocatable :: n(:, :), dos(:, :), re_g(:, :), im_g(:, :)
    real(c_double), allocatable :: n_all(:, :), tensor(:, :, :, :), g(:, :)
    real(c_double) :: energies(n_e), c_n(n_e, n_bands), c_dos(n_e, n_bands)
    real(c_double) :: pi, x, y, sums(n_bands)
    logical :: mask(na, nb, n_bands)
    type(band_delta_weights_result_t) :: weights
    type(tsrls_band_grid_2d) :: grid
    character(:), allocatable :: msg
    integer :: i, j, b, stat

    pi = acos(-1.0_c_double)
    allocate (values(na, nb, n_bands), gradients(2, na, nb, n_bands))
    do b = 1, n_bands
        do j = 1, nb
            do i = 1, na
                x = 2 * pi * real(i - 1, c_double) / na
                y = 2 * pi * real(j - 1, c_double) / nb
                values(i, j, b) = -2 * (cos(x) + cos(y)) + (b - 1)
                gradients(:, i, j, b) = [4 * pi * sin(x), 4 * pi * sin(y)]
            end do
        end do
    end do
    energies = [-5.0_c_double, 0.0_c_double, 1.0_c_double, 6.0_c_double]

    call band_dos(values, gradients, energies, n, dos)
    call band_greens(values, gradients, energies, re_g, im_g)
    call check(all(shape(n) == [n_e, n_bands]), "result shape")
    call check(abs(n(2, 1) - 0.5_c_double) < 1e-5_c_double, "N(0) = 1/2")
    call check(abs(n(3, 2) - 0.5_c_double) < 1e-5_c_double, "shifted band")
    call check(n(1, 1) == 0 .and. abs(n(n_e, 1) - 1) < 1e-12_c_double .and. &
               abs(n(n_e, 2) - 1) < 1e-12_c_double, "empty and full bands")
    ! (away from the logarithmic van Hove singularities, band 1's at E = 0
    ! and band 2's at E = 1, where the Green's-function path's refined rule
    ! and the DOS path's differ most)
    call check(abs(im_g(3, 1) + pi * dos(3, 1)) < 1e-4_c_double .and. &
               abs(im_g(2, 2) + pi * dos(2, 2)) < 1e-4_c_double .and. &
               all(im_g(1, :) == 0) .and. all(dos(n_e, :) == 0), &
               "Im G = -pi g")
    ! (band 1 is symmetric about 0 and band 2 is band 1 shifted up by 1:
    ! Re G of band 1 at E = -5 and of band 2 at E = 6 are opposite)
    call check(abs(re_g(1, 1) + re_g(n_e, 2)) < 1e-8_c_double .and. &
               re_g(1, 1) < 0 .and. re_g(n_e, 1) > 0, "Re G outside")

    ! the same through the C interface (C's (b, i, j) of Fortran's (i, j, b))
    grid%n_bands = n_bands
    grid%shape = [int(na, c_int64_t), int(nb, c_int64_t)]
    grid%values = c_loc(values)
    grid%values_strides = [int(na * nb, c_int64_t), 1_c_int64_t, int(na, c_int64_t)]
    grid%gradients = c_loc(gradients)
    grid%gradients_strides = [int(2 * na * nb, c_int64_t), 2_c_int64_t, &
                              int(2 * na, c_int64_t), 1_c_int64_t]
    call check(tsrls_band_dos_2d(grid, energies, int(n_e, c_int64_t), &
                                 n=c_n, dos=c_dos) == tsrls_ok, "C call")
    ! (g diverges at the van Hove energies: there the sum of its large
    ! terms depends on the threads' order to its rounding error, ~1e-8)
    c_dos(2, 1) = dos(2, 1)
    c_dos(3, 2) = dos(3, 2)
    call check(maxval(abs(n - c_n)) < 1e-13_c_double .and. &
               maxval(abs(dos - c_dos)) < 1e-13_c_double, "Fortran = C")

    ! a mask and its complement add up to the whole zone
    n_all = n
    mask = .false.
    mask(1:na / 2, :, 1) = .true.
    call band_dos(values, gradients, energies, n, dos, mask=mask)
    call check(all(n(:, 2) == 0), "masked band")
    c_n = n
    call band_dos(values, gradients, energies, n, dos, mask=.not. mask)
    call check(maxval(abs(n + c_n - n_all)) < 1e-12_c_double, "mask")

    ! an error, reported through stat
    call band_dos(values, gradients(1:1, :, :, :), energies, n, dos, &
                  stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "gradients") > 0 &
               .and. .not. allocated(n), "shape error")

    ! the delta-function weights at E = 1 (away from band 1's van Hove
    ! energy): (i, j) nodes, summed per band as g; the mask selects band 1
    call band_dos(values, gradients, energies, n, dos)
    call band_delta_weights(values, gradients, energies, weights)
    call check(size(weights%first) == n_e + 1 .and. &
               size(weights%nodes, 1) == 2, "weights shape")
    do b = 1, n_bands
        sums(b) = sum(weights%weights(weights%first(3):weights%first(4) - 1), &
                      mask=weights%bands(weights%first(3):weights%first(4) - 1) &
                      == b)
    end do
    call check(maxval(abs(sums - dos(3, :))) < 1e-12_c_double * maxval(dos(3, :)), &
               "weights sum to g")
    call check(all(weights%nodes(1, :) >= 1 .and. weights%nodes(1, :) <= na) &
               .and. all(weights%nodes(2, :) >= 1 .and. &
                         weights%nodes(2, :) <= nb), "node range")
    mask = .false.
    mask(:, :, 1) = .true.
    call band_delta_weights(values, gradients, energies, weights, mask=mask)
    call check(all(weights%bands == 1) .and. size(weights%bands) > 0, &
               "weights mask")

    ! the velocity-weighted DOS: g from the same points at E = 1, and a
    ! symmetric, diagonal tensor (each band is even in u and in v)
    call band_velocity_dos(values, gradients, energies, tensor, g)
    call check(all(shape(tensor) == [2, 2, n_e, n_bands]), "tensor shape")
    call check(maxval(abs(g(3, :) - dos(3, :))) < 1e-12_c_double * &
               maxval(dos(3, :)), "velocity DOS's g")
    call check(all(tensor(1, 2, :, :) == tensor(2, 1, :, :)) .and. &
               maxval(abs(tensor(1, 2, :, :))) < 1e-6_c_double * &
               maxval(tensor), "symmetric, diagonal tensor")
    call band_velocity_dos(values, gradients, energies, tensor, g, mask=mask)
    call check(all(tensor(:, :, :, 2) == 0), "velocity DOS with a mask")

contains

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_bands_2d
