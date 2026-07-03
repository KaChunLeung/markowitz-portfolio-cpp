#ifndef CONJUGATE_GRADIENT_SOLVER_H
#define CONJUGATE_GRADIENT_SOLVER_H

#include "LinearSolver.h"

// ============================================================================
//  ConjugateGradientSolver.h
//
//  Part (B) of the coursework: Algorithm 1 (Conjugate Gradient for quadratic
//  programs).
//
//      s0 = b - Q x0,   p0 = s0
//      repeat until s_k^T s_k <= eps:
//          alpha_k = (s_k^T s_k) / (p_k^T Q p_k)
//          x_{k+1} = x_k + alpha_k p_k
//          s_{k+1} = s_k - alpha_k Q p_k
//          beta_k  = (s_{k+1}^T s_{k+1}) / (s_k^T s_k)
//          p_{k+1} = s_{k+1} + beta_k p_k
//
//  Notes / design choices (discussed in the report):
//    * The Markowitz KKT matrix is symmetric but *indefinite* (a saddle-point
//      system), so classic CG is not guaranteed to converge.  In practice it
//      does for this problem; we keep a breakdown guard on p^T Q p and a hard
//      iteration cap so a pathological matrix can never hang the backtest.
//    * The stopping value is on s^T s.  The PDF suggests eps = 1e-6, but a
//      small residual does NOT imply small *solution* error here (the Sigma
//      block has tiny, ~1e-3, entries).  The default tolerance is therefore
//      much tighter; it remains a constructor argument so the trade-off can be
//      studied.
//    * x0 defaults to the all-ones vector, matching the provided conjgrad.m /
//      testSolutions.m reference so results can be compared directly.
// ============================================================================

namespace cf {

class ConjugateGradientSolver : public LinearSolver {
public:
    explicit ConjugateGradientSolver(double tolerance = 1e-14,
                                     int    maxIterations = 0,   // 0 => auto (50 * dim)
                                     double x0Value = 1.0);

    SolveResult solve(const Matrix& Q, const Vector& b) const override;
    std::string name() const override { return "ConjugateGradient"; }

    double tolerance() const { return tolerance_; }

private:
    double tolerance_;     // stop when s^T s <= tolerance_
    int    maxIterations_; // hard cap (0 => derive from problem size)
    double x0Value_;       // initial guess value for every component
};

} // namespace cf

#endif // CONJUGATE_GRADIENT_SOLVER_H
