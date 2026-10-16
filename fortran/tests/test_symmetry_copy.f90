! Copying a set crystal_symmetry stops the program (ctest checks the
! output); copying an unset one is allowed.
program test_symmetry_copy
    use, intrinsic :: iso_c_binding, only: c_double
    use tres_serols
    implicit none

    type(crystal_symmetry_t) :: a, b
    real(c_double) :: lattice(3, 3), positions(3, 1)

    b = a
    lattice = reshape([1, 0, 0, 0, 1, 0, 0, 0, 1], [3, 3])
    positions = 0
    call a%init(lattice, positions, [1])
    b = a
    print "(a)", "not stopped"
end program test_symmetry_copy
