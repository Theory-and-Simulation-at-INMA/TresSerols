! The two-dimensional phonon paths through the generic phonon_dos and
! phonon_greens: a flexural branch W = 0.3 s^2 (~ q^4 at Gamma), an in-plane
! one W = 3 s and an optical one, s = 4 - 2 cos(2 pi u1) - 2 cos(2 pi u2),
! with the acoustic model at Gamma; the full count, the model's summary,
! Im G = -pi g, and the flexural branch's N against the exact one.
program test_phonons_2d
    use, intrinsic :: iso_c_binding, only: c_double
    use tres_serols
    implicit none

    integer, parameter :: n_nodes = 16, n_bands = 3
    real(c_double), allocatable :: values(:, :, :), gradients(:, :, :, :)
    real(c_double) :: omega(3), pi, x, y, s, ds(2)
    type(phonon_options_t) :: options
    type(phonon_dos_result_t) :: d
    type(phonon_greens_result_t) :: g
    type(phonon_velocity_dos_result_t) :: v
    integer :: i, j

    pi = acos(-1.0_c_double)
    allocate (values(n_nodes, n_nodes, n_bands), &
              gradients(2, n_nodes, n_nodes, n_bands))
    do j = 1, n_nodes
        do i = 1, n_nodes
            x = 2 * pi * (i - 1) / n_nodes
            y = 2 * pi * (j - 1) / n_nodes
            s = 4 - 2 * cos(x) - 2 * cos(y)
            ds = [4 * pi * sin(x), 4 * pi * sin(y)]
            values(i, j, :) = [0.3_c_double * s * s, 3 * s, 30 + cos(x)]
            gradients(:, i, j, 1) = 0.6_c_double * s * ds
            gradients(:, i, j, 2) = 3 * ds
            gradients(:, i, j, 3) = [-2 * pi * sin(x), 0.0_c_double]
        end do
    end do
    omega = [0.1_c_double, 1.0_c_double, 6.0_c_double]

    options%gamma_acoustic_radius = 2
    call phonon_dos(values, gradients, omega, d, options=options)
    call phonon_greens(values, gradients, omega**2, g, options=options)
    call check(size(d%channels) == n_bands .and. &
               all(shape(d%n) == [3, n_bands]), "channels and shapes")
    call check(all(abs(d%n(3, 1:2) - 1) < 1e-10_c_double), "full bands")
    call check(index(d%summary, "acoustic band 0") > 0 .and. &
               index(d%summary, "acoustic band 1") > 0, "acoustic models")
    ! g(omega) = 2 omega g_W(omega^2), Im G = -pi g_W (the Green's-function
    ! path's transverse rule is refined, the DOS path's is not)
    call check(maxval(abs(-g%im_g(1:2, 1) / pi * 2 * omega(1:2) - d%dos(1:2, 1))) &
               < 1e-4_c_double * maxval(d%dos(1:2, 1)), "Im G = -pi g")
    ! the flexural branch's exact N at omega = 0.1: s < sqrt(W / 0.3)
    call check(abs(d%n(1, 1) - n_below(sqrt(omega(1)**2 / 0.3_c_double))) &
               < 1e-3_c_double * d%n(1, 1), "flexural N at small W")
    ! the velocity-weighted DOS: g from the same points, a symmetric (2, 2)
    ! tensor
    call phonon_velocity_dos(values, gradients, omega, v, options=options)
    call check(all(shape(v%tensor) == [2, 2, 3, n_bands]) .and. &
               maxval(abs(v%dos - d%dos)) < 1e-12_c_double * maxval(d%dos) &
               .and. all(v%tensor(1, 2, :, :) == v%tensor(2, 1, :, :)) .and. &
               all(v%tensor(1, 1, :, :) >= 0), "velocity DOS")
    ! band 1 marked flexural: no q**2 term, the same N
    options%flexural_bands = [1]
    call phonon_dos(values, gradients, omega, d, options=options)
    call check(index(d%summary, "acoustic band 0 (flexural)") > 0 .and. &
               index(d%summary, "acoustic band 1 (flexural)") == 0, &
               "flexural band")
    call check(abs(d%n(1, 1) - n_below(sqrt(omega(1)**2 / 0.3_c_double))) &
               < 1e-3_c_double * d%n(1, 1), "flexural N, no q**2 term")
    ! an optical band cannot be flexural
    block
        integer :: stat
        character(:), allocatable :: errmsg

        options%flexural_bands = [3]
        call phonon_dos(values, gradients, omega, d, options=options, &
                        stat=stat, errmsg=errmsg)
        call check(stat /= 0 .and. index(errmsg, "not acoustic") > 0, &
                   "optical band marked flexural")
    end block
    deallocate (options%flexural_bands)
    ! an offset that puts Gamma off the grid: a warning in the summary
    call phonon_dos(values, gradients, omega, d, &
                    offset=[0.5_c_double / n_nodes, 0.0_c_double], &
                    options=options)
    call check(index(d%summary, "not a node") > 0, "Gamma off the grid")

contains

    ! The fraction of the zone where s < s0 (midpoints in u1, exact in u2).
    function n_below(s0) result(n)
        real(c_double), intent(in) :: s0
        real(c_double) :: n, c
        integer :: k
        integer, parameter :: n_points = 100000

        n = 0
        do k = 1, n_points
            c = (4 - s0 - 2 * cos(2 * pi * (k - 0.5_c_double) / n_points)) / 2
            c = max(-1.0_c_double, min(1.0_c_double, c))
            n = n + acos(c) / pi
        end do
        n = n / n_points
    end function n_below

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_phonons_2d
