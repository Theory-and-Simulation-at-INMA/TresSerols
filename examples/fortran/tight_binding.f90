! Electrons in a simple cubic tight-binding s band, E(u) = -2 t sum_a
! cos(2 pi u_a), from its values and gradients on a 12^3 grid: N(E), g(E),
! Re G(E) and Im G(E) per spin-degenerate band, printed as a table.
!
! Built with the Fortran interface (-DTRES_SEROLS_BUILD_FORTRAN=ON) as
! tres_serols_tight_binding; see docs/guide/fortran.md.
program tight_binding
    use, intrinsic :: iso_fortran_env, only: error_unit
    use, intrinsic :: iso_c_binding, only: dp => c_double
    use tres_serols
    implicit none

    integer, parameter :: ng = 12, n_e = 61
    real(dp), parameter :: t = 1
    real(dp), allocatable :: values(:, :, :, :), gradients(:, :, :, :, :)
    real(dp), allocatable :: n(:, :), dos(:, :), re_g(:, :), im_g(:, :)
    real(dp) :: energies(n_e), pi, u(3)
    type(spectra_options_t) :: options
    character(:), allocatable :: msg
    integer :: stat, i, j, k, w

    pi = acos(-1.0_dp)

    ! the band at the nodes u = ((i, j, k) - 1) / ng, in natural Fortran
    ! order: values(i, j, k, band), gradients(:, i, j, k, band) = dE/du
    allocate (values(ng, ng, ng, 1), gradients(3, ng, ng, ng, 1))
    do k = 1, ng
        do j = 1, ng
            do i = 1, ng
                u = real([i, j, k] - 1, dp) / ng
                values(i, j, k, 1) = -2 * t * sum(cos(2 * pi * u))
                gradients(:, i, j, k, 1) = 4 * pi * t * sin(2 * pi * u)
            end do
        end do
    end do
    do w = 1, n_e
        energies(w) = -6.6_dp * t + 13.2_dp * t * (w - 1) / (n_e - 1)
    end do

    options%degeneracy = 2 ! spin

    ! the DOS path; errors through stat and errmsg
    call band_dos(values, gradients, energies, n, dos, options, &
                  stat=stat, errmsg=msg)
    if (stat /= 0) then
        write (error_unit, "(a)") "band_dos failed: "//msg
        error stop 1
    end if
    ! the Green's-function path; without stat, an error stops the program
    call band_greens(values, gradients, energies, re_g, im_g, options)

    print "(a6, 4a14)", "E", "N(E)", "g(E)", "Re G(E)", "Im G(E)"
    do w = 1, n_e
        print "(f6.2, 4es14.5)", energies(w), n(w, 1), dos(w, 1), &
            re_g(w, 1), im_g(w, 1)
    end do
    print "(a, f12.9)", "states in the full band: ", n(n_e, 1)
end program tight_binding
