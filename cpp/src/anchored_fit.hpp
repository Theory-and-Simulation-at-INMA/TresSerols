// The fit operator of the projected numerators at Gamma (the 3D model's box,
// the 2D acoustic block's window): a polynomial fitted to the nodes' values
// and anchored at Gamma's own node.
//
// A projected quantity's numerator there is F^H A F, F the acoustic frame
// closest to Gamma's. An operator A that annihilates the rigid translations
// (Gamma's acoustic subspace, when the force constants obey the acoustic
// sum rule; e.g. a defect's bond perturbation) gives a numerator that
// vanishes at Gamma and grows like x^2, and so contributions of order
// omega^2 on the acoustic isosurface. An unconstrained least-squares fit
// gives the polynomial a constant term of the order of the non-polynomial
// remainder over the window instead, which does not vanish with omega and
// so dominates (with either sign) at low frequency. Anchored, the constant
// is the value at Gamma, and the other coefficients fit A_m - A_Gamma by
// least squares; the fit stays exact for polynomials of its degree.
#pragma once

#include <Eigen/Core>
#include <Eigen/QR>

namespace tres_serols
{

// V: the monomials' values at the nodes (n_nodes x n_monomials), column 0
// the constant; origin: Gamma's row. Returns L (n_monomials x n_nodes), the
// coefficients from the node values.
inline Eigen::MatrixXd anchored_fit_operator(const Eigen::MatrixXd& V,
                                             Eigen::Index origin)
{
    const Eigen::Index n_mon = V.cols();
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(n_mon, V.rows());
    L(0, origin) = 1.0;
    if (n_mon > 1) {
        const Eigen::MatrixXd P = V.rightCols(n_mon - 1)
                                      .completeOrthogonalDecomposition()
                                      .pseudoInverse();
        L.bottomRows(n_mon - 1) = P;
        L.col(origin).tail(n_mon - 1) -= P.rowwise().sum();
    }
    return L;
}

} // namespace tres_serols
