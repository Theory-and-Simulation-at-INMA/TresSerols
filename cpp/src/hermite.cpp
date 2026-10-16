#include "hermite.hpp"

#include <Eigen/LU>

namespace tres_serols::hermite
{

namespace
{

// d^d/dx^d x^p at x = corner (0 or 1)
double monomial_derivative(int p, int d, int corner)
{
    if (d > p)
        return 0.0;
    double falling = 1.0;
    for (int q = p - d + 1; q <= p; ++q)
        falling *= q;
    if (corner == 0)
        return p == d ? falling : 0.0;
    return falling;
}

Eigen::Matrix<double, 64, 64> build_inverse()
{
    Eigen::Matrix<double, 64, 64> A;
    int row = 0;
    for (const auto& c : CORNERS)
        for (const auto& d : DERIVATIVES) {
            int col = 0;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < 4; ++k)
                        A(row, col++) =
                            monomial_derivative(i, d[0], c[0]) *
                            monomial_derivative(j, d[1], c[1]) *
                            monomial_derivative(k, d[2], c[2]);
            ++row;
        }
    return A.fullPivLu().inverse();
}

} // namespace

const Eigen::Matrix<double, 64, 64>& basis_inverse()
{
    static const Eigen::Matrix<double, 64, 64> inverse =
        build_inverse();
    return inverse;
}

Coefficients coefficients(const CornerData& data)
{
    Coefficients c;
    Eigen::Map<Eigen::Matrix<double, 64, 1>>(c.data()) =
        basis_inverse() * data;
    return c;
}

} // namespace tres_serols::hermite
