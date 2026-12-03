! The subperiodic helpers: the nodes of a plane through the zone in the
! grids' order, a line's reduced gradients from Cartesian velocities on a
! model W(q) = sum_i (1 - cos(2 pi q . a_i)) against finite differences, the
! velocity matrices' combination, and an error through stat.
program test_subperiodic
    use, intrinsic :: iso_c_binding, only: c_double, c_double_complex
    use tres_serols
    implicit none

    real(c_double) :: cell(3, 3), recip(3, 3), pi, h, q(3)
    real(c_double), allocatable :: points(:, :), plane(:, :, :), b(:, :), &
                                   dw(:, :), v(:, :), omega(:)
    complex(c_double_complex) :: cart(2, 2, 3, 1)
    complex(c_double_complex), allocatable :: red(:, :, :, :)
    integer :: k, stat
    character(:), allocatable :: errmsg

    pi = acos(-1.0_c_double)
    ! lattice vectors as columns, and the reciprocal ones (a_i . b_j =
    ! delta_ij) as columns
    cell = reshape([1.0_c_double, 0.0_c_double, 0.0_c_double, &
                    0.3_c_double, 1.1_c_double, 0.0_c_double, &
                    0.2_c_double, -0.1_c_double, 0.9_c_double], [3, 3])
    recip = transpose(inverse(cell))

    ! a plane: node (i, j) at q0 + (i - 1)/4 G1 + (j - 1)/3 G2
    call zone_section([0.1_c_double, 0.0_c_double, 0.25_c_double], &
                      reshape([1, 1, 0, 0, -1, 2], [3, 2]), [4, 3], points)
    plane = reshape(points, [3, 4, 3])
    call check(all(abs(plane(:, 2, 3) - ([0.1_c_double, 0.0_c_double, &
                                          0.25_c_double] + &
                                         [1, 1, 0] / 4.0_c_double + &
                                         [0, -1, 2] * 2 / 3.0_c_double)) &
                   < 1e-14_c_double), "the plane's nodes")

    ! a line along G = (1, -1, 2) through Gamma
    call zone_section([0.0_c_double, 0.0_c_double, 0.0_c_double], &
                      reshape([1, -1, 2], [3, 1]), [16], points)
    call section_vectors(reshape([1, -1, 2], [3, 1]), recip, b)
    allocate (omega(16), v(3, 16))
    do k = 1, 16
        q = matmul(recip, points(:, k))
        omega(k) = sqrt(w(q))
        v(:, k) = 0
        if (omega(k) > 0) v(:, k) = grad_w(q) / (2 * omega(k))
    end do
    call reduced_gradients(omega, v, b, dw)
    call check(all(shape(dw) == [1, 16]), "the gradients' shape")
    h = 1e-6_c_double
    do k = 1, 16
        q = matmul(recip, points(:, k))
        call check(abs(dw(1, k) - (w(q + h * b(:, 1)) - w(q - h * b(:, 1))) &
                       / (2 * h)) < 1e-6_c_double, "the line's gradients")
    end do

    ! the velocity matrices: sum_c b(c, a) V_c, element by element
    cart(:, :, 1, 1) = reshape([(1.0_c_double, 2.0_c_double), &
                                (3.0_c_double, 0.0_c_double), &
                                (0.0_c_double, -1.0_c_double), &
                                (2.0_c_double, 2.0_c_double)], [2, 2])
    cart(:, :, 2, 1) = 2 * cart(:, :, 1, 1)
    cart(:, :, 3, 1) = (0.0_c_double, 1.0_c_double)
    call reduced_velocity_matrices(cart, reshape([0.5_c_double, &
                                                  -1.0_c_double, &
                                                  2.0_c_double], [3, 1]), red)
    call check(all(abs(red(:, :, 1, 1) - (0.5_c_double * cart(:, :, 1, 1) - &
                                          cart(:, :, 2, 1) + &
                                          2 * cart(:, :, 3, 1))) &
                   < 1e-14_c_double), "the velocity matrices")

    call zone_section([0.0_c_double, 0.0_c_double, 0.0_c_double], &
                      reshape([1, 0, 0, 2, 0, 0], [3, 2]), [4, 4], points, &
                      stat, errmsg)
    call check(stat == tsrls_invalid_input .and. &
               index(errmsg, "linearly independent") > 0, "dependent G")

contains

    real(c_double) function w(q)
        real(c_double), intent(in) :: q(3)
        integer :: i
        w = 0
        do i = 1, 3
            w = w + i * (1 - cos(2 * pi * dot_product(cell(:, i), q)))
        end do
    end function w

    function grad_w(q) result(g)
        real(c_double), intent(in) :: q(3)
        real(c_double) :: g(3)
        integer :: i
        g = 0
        do i = 1, 3
            g = g + i * 2 * pi * sin(2 * pi * dot_product(cell(:, i), q)) &
                * cell(:, i)
        end do
    end function grad_w

    ! the inverse of a 3 x 3 matrix (adjugate over determinant)
    function inverse(a) result(r)
        real(c_double), intent(in) :: a(3, 3)
        real(c_double) :: r(3, 3)
        r(1, 1) = a(2, 2) * a(3, 3) - a(2, 3) * a(3, 2)
        r(1, 2) = a(1, 3) * a(3, 2) - a(1, 2) * a(3, 3)
        r(1, 3) = a(1, 2) * a(2, 3) - a(1, 3) * a(2, 2)
        r(2, 1) = a(2, 3) * a(3, 1) - a(2, 1) * a(3, 3)
        r(2, 2) = a(1, 1) * a(3, 3) - a(1, 3) * a(3, 1)
        r(2, 3) = a(1, 3) * a(2, 1) - a(1, 1) * a(2, 3)
        r(3, 1) = a(2, 1) * a(3, 2) - a(2, 2) * a(3, 1)
        r(3, 2) = a(1, 2) * a(3, 1) - a(1, 1) * a(3, 2)
        r(3, 3) = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)
        r = r / (a(1, 1) * r(1, 1) + a(1, 2) * r(2, 1) + a(1, 3) * r(3, 1))
    end function inverse

    subroutine check(ok, what)
        logical, intent(in) :: ok
        character(*), intent(in) :: what
        if (.not. ok) error stop "FAILED: "//what
    end subroutine check

end program test_subperiodic
