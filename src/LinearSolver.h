#ifndef LINEAR_SOLVER_H
#define LINEAR_SOLVER_H

#include "LinearAlgebra.h"
#include <string>

// ============================================================================
//  LinearSolver.h
//
//  Abstract interface for "solve  Q x = b".  Two concrete strategies are
//  provided (see ConjugateGradientSolver / DirectSolver) so the rest of the
//  code can be written against the interface and the iterative solver can be
//  cross-checked against the direct one.
// ============================================================================

namespace cf {

struct SolveResult {
    Vector x;                       // computed solution
    int    iterations = 0;          // iterations taken (0 for a direct method)
    double residualSquaredNorm = 0; // ||b - Q x||^2 at termination
    bool   converged = true;        // did the method reach its tolerance?
};

class LinearSolver {
public:
    virtual ~LinearSolver() = default;
    virtual SolveResult solve(const Matrix& Q, const Vector& b) const = 0;
    virtual std::string name() const = 0;
};

} // namespace cf

#endif // LINEAR_SOLVER_H
