// Tricubic Hermite interpolation on the unit cube (Lekien & Marsden 2005):
// the 64 power-basis coefficients c_ijk of
//   f(x, y, z) = sum_{i,j,k=0}^{3} c_ijk x^i y^j z^k
// from the 8 Hermite quantities (f, fx, fy, fz, fxy, fyz, fzx, fxyz) at each
// of the 8 corners.
#pragma once

#include <Eigen/Core>

#include <array>

namespace tres_serols::hermite
{

// Corners in the order the corner data are given: (0,0,0), (0,0,1), ...,
// (1,1,1) (lexicographic in x, y, z).
constexpr std::array<std::array<int, 3>, 8> CORNERS{{{0, 0, 0},
                                                     {0, 0, 1},
                                                     {0, 1, 0},
                                                     {0, 1, 1},
                                                     {1, 0, 0},
                                                     {1, 0, 1},
                                                     {1, 1, 0},
                                                     {1, 1, 1}}};
// Derivative orders (dx, dy, dz) of the 8 quantities per corner.
constexpr std::array<std::array<int, 3>, 8> DERIVATIVES{{{0, 0, 0},
                                                         {1, 0, 0},
                                                         {0, 1, 0},
                                                         {0, 0, 1},
                                                         {1, 1, 0},
                                                         {0, 1, 1},
                                                         {1, 0, 1},
                                                         {1, 1, 1}}};

using CornerData =
    Eigen::Matrix<double, 64, 1>; // corner-major, then quantity
using Coefficients = std::array<double, 64>; // c[i*16 + j*4 + k]

// The inverse of the 64 x 64 Hermite condition matrix (computed once).
const Eigen::Matrix<double, 64, 64>& basis_inverse();

// Power-basis coefficients from corner data in cube-local derivatives.
Coefficients coefficients(const CornerData& data);

} // namespace tres_serols::hermite
