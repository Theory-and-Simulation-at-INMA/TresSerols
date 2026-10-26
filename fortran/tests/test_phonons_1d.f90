! The one-dimensional phonon paths through the generic phonon_dos and
! phonon_greens: a flexural branch W = x^2/2 (~ u^4 at Gamma), a linear one
! W = 3 x and an optical one, x = 1 - cos(2 pi u), with the acoustic model
! at Gamma; the full count, the model's summary, Im G = -pi g.
program test_phonons_1d
    use, intrinsic :: iso_c_binding, only: c_double
    use tres_serols
    implicit none

    integer, parameter :: n_nodes = 48, n_bands = 3
    real(c_double), allocatable :: values(:, :), gradients(:, :)
    real(c_double) :: omega(4), pi, t, x, dx
    type(phonon_options_t) :: options
    type(phonon_dos_result_t) :: d
    type(phonon_greens_result_t) :: g
    type(phonon_velocity_dos_result_t) :: v
    integer :: i

    pi = acos(-1.0_c_double)
    allocate (values(n_nodes, n_bands), gradients(n_nodes, n_bands))
    do i = 1, n_nodes
        t = 2 * pi * (i - 1) / n_nodes
        x = 1 - cos(t)
        dx = 2 * pi * sin(t)
        values(i, :) = [0.5_c_double * x * x, 3 * x, 10 + cos(t)]
        gradients(i, :) = [x * dx, 3 * dx, -2 * pi * sin(t)]
    end do
    omega = [0.01_c_double, 0.5_c_double, 2.0_c_double, 4.0_c_double]

    options%gamma_acoustic_radius = 2
    call phonon_dos(values, gradients, omega, d, options=options)
    call phonon_greens(values, gradients, omega**2, g, options=options)
    call check(size(d%channels) == n_bands .and. &
               all(shape(d%n) == [4, n_bands]), "channels and shapes")
    call check(all(abs(d%n(4, :) - 1) < 1e-12_c_double), "full bands")
    call check(index(d%summary, "acoustic band 0") > 0 .and. &
               index(d%summary, "acoustic band 1") > 0, "acoustic models")
    ! g(omega) = 2 omega g_W(omega^2), Im G = -pi g_W
    call check(maxval(abs(-g%im_g(:, 1) / pi * 2 * omega - d%dos(:, 1))) &
               < 1e-10_c_double * (1 + maxval(d%dos(:, 1))), "Im G = -pi g")
    ! the velocity-weighted DOS: g from the same points, a (1, 1) tensor
    call phonon_velocity_dos(values, gradients, omega, v, options=options)
    call check(all(shape(v%tensor) == [1, 1, 4, n_bands]) .and. &
               maxval(abs(v%dos - d%dos)) < 1e-12_c_double * maxval(d%dos) &
               .and. all(v%tensor >= 0), "velocity DOS")
    ! the flexural branch's exact N at W = 1e-4: acos(1 - sqrt(2 W)) / pi
    call phonon_dos(values, gradients, [1e-2_c_double], d, options=options)
    call check(abs(d%n(1, 1) - acos(1 - sqrt(2e-4_c_double)) / pi) &
               < 1e-3_c_double * d%n(1, 1), "flexural N at small W")

contains

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_phonons_1d
