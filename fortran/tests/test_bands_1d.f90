! The one-dimensional band paths through the generic band_dos and
! band_greens: two chains E(u) = 2 - 2 cos(2 pi u) + (b - 1) / 2 in
! natural Fortran order, values(N, n_bands), against the C interface and
! the exact N; the mask and an error. No energy is on a band edge, where
! g diverges and its value is rounding.
program test_bands_1d
    use, intrinsic :: iso_c_binding, only: c_double, c_int64_t, c_loc
    use tres_serols
    use tres_serols_c, only: tsrls_band_grid_1d, tsrls_band_dos_1d
    implicit none

    integer, parameter :: n_nodes = 64, n_bands = 2, n_e = 5
    real(c_double), allocatable, target :: values(:, :), gradients(:, :)
    real(c_double), allocatable :: n(:, :), dos(:, :), re_g(:, :), im_g(:, :)
    real(c_double), allocatable :: tensor(:, :, :, :), g(:, :)
    real(c_double) :: energies(n_e), c_n(n_e, n_bands), c_dos(n_e, n_bands)
    real(c_double) :: pi, u
    logical :: mask(n_nodes, n_bands)
    type(tsrls_band_grid_1d) :: grid
    character(:), allocatable :: msg
    integer :: i, b, stat

    pi = acos(-1.0_c_double)
    allocate (values(n_nodes, n_bands), gradients(n_nodes, n_bands))
    do b = 1, n_bands
        do i = 1, n_nodes
            u = real(i - 1, c_double) / n_nodes
            values(i, b) = 2 - 2 * cos(2 * pi * u) + 0.5_c_double * (b - 1)
            gradients(i, b) = 4 * pi * sin(2 * pi * u)
        end do
    end do
    energies = [-0.5_c_double, 1.0_c_double, 2.0_c_double, 3.5_c_double, &
                6.0_c_double]

    call band_dos(values, gradients, energies, n, dos)
    call band_greens(values, gradients, energies, re_g, im_g)
    call check(all(shape(n) == [n_e, n_bands]), "result shape")
    ! band 1 at E = 1: N = acos(1/2) / pi = 1/3, to the interpolation error
    call check(abs(n(2, 1) - 1.0_c_double / 3) < 1e-7_c_double, "exact N")
    call check(abs(n(n_e, 1) - 1) < 1e-13_c_double .and. &
               abs(n(n_e, 2) - 1) < 1e-13_c_double, "full bands")
    call check(maxval(abs(im_g + pi * dos)) < 1e-12_c_double, &
               "Im G = -pi g")

    ! the same through the C interface (C's (b, i) of Fortran's (i, b))
    grid%n_bands = n_bands
    grid%n_nodes = n_nodes
    grid%values = c_loc(values)
    grid%values_strides = [int(n_nodes, c_int64_t), 1_c_int64_t]
    grid%gradients = c_loc(gradients)
    grid%gradients_strides = [int(n_nodes, c_int64_t), 1_c_int64_t]
    call check(tsrls_band_dos_1d(grid, energies, int(n_e, c_int64_t), &
                                 n=c_n, dos=c_dos) == tsrls_ok, "C call")
    call check(all(n == c_n) .and. all(dos == c_dos), "Fortran = C")

    ! a mask: band 2 off, half of band 1's segments (symmetric band)
    mask = .false.
    mask(1:n_nodes / 2, 1) = .true.
    call band_dos(values, gradients, energies, n, dos, mask=mask)
    call check(abs(n(n_e, 1) - 0.5_c_double) < 1e-13_c_double .and. &
               all(n(:, 2) == 0), "mask")

    ! the velocity-weighted DOS: g from the same points, and at E = 1 for
    ! band 1 the exact sum over its two crossings, 2 |dE/du| = 8 pi sqrt(3/4)
    call band_dos(values, gradients, energies, n, dos)
    call band_velocity_dos(values, gradients, energies, tensor, g)
    call check(all(shape(tensor) == [1, 1, n_e, n_bands]), "tensor shape")
    call check(maxval(abs(g - dos)) < 1e-12_c_double * maxval(dos), &
               "velocity DOS's g")
    call check(abs(tensor(1, 1, 2, 1) / (4 * pi * sqrt(3.0_c_double)) - 1) &
               < 1e-5_c_double, "exact velocity DOS")
    call band_velocity_dos(values, gradients, energies, tensor, g, mask=mask)
    call check(all(tensor(1, 1, :, 2) == 0), "velocity DOS with a mask")

    ! an error, reported through stat
    call band_dos(values, gradients(1:n_nodes - 1, :), energies, n, dos, &
                  stat=stat, errmsg=msg)
    call check(stat == tsrls_invalid_input .and. index(msg, "gradients") > 0 &
               .and. .not. allocated(n), "shape error")

contains

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_bands_1d
