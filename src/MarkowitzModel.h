#ifndef MARKOWITZ_MODEL_H
#define MARKOWITZ_MODEL_H

#include "LinearAlgebra.h"
#include "LinearSolver.h"
#include "Portfolio.h"

// ============================================================================
//  MarkowitzModel.h
//
//  Part (B): the mean-variance optimiser.  For estimated inputs (r, Sigma) the
//  optimal weights solve the KKT linear system
//
//        | Sigma   -r   -e | | w |     |   0    |
//        | -r^T     0    0 | | l |  =  | -r_P   |
//        | -e^T     0    0 | | m |     |  -1    |
//
//  (the exact sign convention of the coursework and testSolutions.m).  The
//  (n+2)x(n+2) matrix Q depends only on the estimated moments, so it is built
//  once per estimation window; only the right-hand side changes with the target
//  return r_P.  Solving is delegated to an injected LinearSolver strategy.
// ============================================================================

namespace cf {

class MarkowitzModel {
public:
    // Build the model (and assemble Q once) from estimated moments.
    MarkowitzModel(const Vector& mean, const Matrix& covariance);

    std::size_t numAssets() const { return numAssets_; }

    // The assembled KKT matrix (size n+2), exposed for verification/reporting.
    const Matrix& kktMatrix() const { return Q_; }

    // Right-hand side b for a given target return r_P.
    Vector rhs(double targetReturn) const;

    // Solve for the optimal portfolio at a target return using `solver`.
    // The full solve result (iterations, residual, ...) is optionally returned
    // through `outResult` for diagnostics.
    Portfolio optimalPortfolio(double targetReturn,
                               const LinearSolver& solver,
                               SolveResult* outResult = nullptr) const;

private:
    std::size_t numAssets_;
    Vector mean_;
    Matrix Q_;     // cached KKT matrix
};

} // namespace cf

#endif // MARKOWITZ_MODEL_H
