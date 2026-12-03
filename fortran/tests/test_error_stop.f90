! Without stat, a failure stops the program with the error's description
! (ctest checks the output).
program test_error_stop
    use, intrinsic :: iso_c_binding, only: c_double
    use tres_serols
    implicit none

    real(c_double) :: values(4, 4, 4, 1), gradients(2, 4, 4, 4, 1), &
                      energies(3)
    real(c_double), allocatable :: n(:, :), dos(:, :)

    values = 0
    gradients = 0
    energies = 0
    call band_dos(values, gradients, energies, n, dos)
    print "(a)", "not stopped"
end program test_error_stop
