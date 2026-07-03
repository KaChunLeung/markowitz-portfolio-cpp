#ifndef DIRECT_SOLVER_H
#define DIRECT_SOLVER_H

#include "LinearSolver.h"

// ============================================================================
//  DirectSolver.h
//
//  Dense Gaussian elimination with partial pivoting (an LU-style factorisation
//  with row interchanges).  This is the analogue of MATLAB's "A\b" used in the
//  provided testSolutions.m.  It is robust on indefinite matrices and serves as
//  the ground truth against which the conjugate-gradient solver is validated.
// ============================================================================

namespace cf {

class DirectSolver : public LinearSolver {
public:
    SolveResult solve(const Matrix& Q, const Vector& b) const override;
    std::string name() const override { return "DirectGaussianPP"; }
};

} // namespace cf

#endif // DIRECT_SOLVER_H
