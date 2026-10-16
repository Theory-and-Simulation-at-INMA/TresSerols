! The C interface through the module tres_serols_c: the version, and both
! band paths on a cosine band, its arrays in Fortran order described by
! their strides. Argument 1: the expected version.
program test_c_interface
    use, intrinsic :: iso_c_binding, only: c_double, c_int64_t, c_loc
    use tres_serols_c
    implicit none

    integer, parameter :: na = 8, nb = 8, nc = 6, n_e = 41
    real(c_double), allocatable, target :: values(:, :, :, :), &
                                           gradients(:, :, :, :, :)
    real(c_double) :: energies(n_e), n(n_e), dos(n_e), re_g(n_e), im_g(n_e)
    real(c_double) :: pi, u(3)
    type(tsrls_band_grid) :: grid
    type(tsrls_spectra_options) :: options
    character(64) :: expected
    integer :: i, j, k, w

    pi = acos(-1.0_c_double)
    call get_command_argument(1, expected)
    call check(c_string(tsrls_version()) == trim(expected), "version")
    call check(c_string(tsrls_last_error()) == "", "no error yet")

    ! E(u) = sum_a (1 - cos 2 pi u_a), from 0 to 6, symmetric about 3
    allocate (values(na, nb, nc, 1), gradients(3, na, nb, nc, 1))
    do k = 1, nc
        do j = 1, nb
            do i = 1, na
                u = [real(i - 1, c_double) / na, &
                     real(j - 1, c_double) / nb, &
                     real(k - 1, c_double) / nc]
                values(i, j, k, 1) = sum(1 - cos(2 * pi * u))
                gradients(:, i, j, k, 1) = 2 * pi * sin(2 * pi * u)
            end do
        end do
    end do
    do w = 1, n_e
        energies(w) = -0.5_c_double + 7 * real(w - 1, c_double) / (n_e - 1)
    end do

    ! the C indices (b, i, j, k[, a]) of Fortran arrays (i, j, k, b) and
    ! (a, i, j, k, b)
    grid%n_bands = 1
    grid%shape = [na, nb, nc]
    grid%values = c_loc(values)
    grid%values_strides = [int(na, c_int64_t) * nb * nc, 1_c_int64_t, &
                           int(na, c_int64_t), int(na, c_int64_t) * nb]
    grid%gradients = c_loc(gradients)
    grid%gradients_strides = [3_c_int64_t * na * nb * nc, 3_c_int64_t, &
                              3_c_int64_t * na, 3_c_int64_t * na * nb, &
                              1_c_int64_t]

    call tsrls_spectra_options_default(options)
    call check(options%max_depth == 6 .and. options%degeneracy == 1, &
               "default options")
    call check(tsrls_band_dos(grid, energies, int(n_e, c_int64_t), options, &
                              n=n, dos=dos) == tsrls_ok, "tsrls_band_dos")
    ! no options: the defaults
    call check(tsrls_band_greens(grid, energies, int(n_e, c_int64_t), &
                                 re_g=re_g, im_g=im_g) == tsrls_ok, &
               "tsrls_band_greens")

    call check(n(1) == 0 .and. dos(1) == 0, "below the band")
    call check(abs(n(n_e) - 1) < 1e-12_c_double .and. dos(n_e) == 0, &
               "above the band")
    call check(abs(n((n_e + 1) / 2) - 0.5_c_double) < 1e-5_c_double, &
               "half filling at the middle")
    call check(maxval(abs(im_g + pi * dos)) < 1e-9_c_double * maxval(dos), &
               "Im G = -pi g")

    ! an error: a negative number of energies
    call check(tsrls_band_dos(grid, energies, -1_c_int64_t, n=n, dos=dos) &
               == tsrls_invalid_input, "invalid input reported")
    call check(index(c_string(tsrls_last_error()), "n_energies") > 0, &
               "error message")

contains

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_c_interface
