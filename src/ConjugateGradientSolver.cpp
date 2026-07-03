#include "ConjugateGradientSolver.h"

#include <cmath>

namespace cf {

ConjugateGradientSolver::ConjugateGradientSolver(double tolerance,
                                                 int    maxIterations,
                                                 double x0Value)
    : tolerance_(tolerance), maxIterations_(maxIterations), x0Value_(x0Value) {}

SolveResult ConjugateGradientSolver::solve(const Matrix& Q, const Vector& b) const {
    const std::size_t n = b.size();
    const int maxIter = (maxIterations_ > 0)
                            ? maxIterations_
                            : static_cast<int>(50 * n);   // generous auto cap

    // 0. Initialise:  x0 = (x0Value, ...),  s0 = b - Q x0,  p0 = s0.
    Vector x(n, x0Value_);
    Vector s = b - Q * x;
    Vector p = s;
    double rsOld = s.squaredNorm();

    SolveResult result;
    int k = 0;
    for (; k < maxIter; ++k) {
        if (rsOld <= tolerance_) break;           // s_k^T s_k <= eps

        const Vector Qp = Q * p;
        const double denom = p.dot(Qp);           // p_k^T Q p_k

        // Breakdown guard: for an indefinite Q this curvature term can vanish.
        if (std::fabs(denom) < 1e-300) {
            result.converged = false;
            break;
        }

        const double alpha = rsOld / denom;
        x.axpy(alpha, p);                         // x_{k+1} = x_k + alpha p_k
        s.axpy(-alpha, Qp);                       // s_{k+1} = s_k - alpha Q p_k

        const double rsNew = s.squaredNorm();
        const double beta = rsNew / rsOld;        // Fletcher-Reeves ratio
        p = s + beta * p;                         // p_{k+1} = s_{k+1} + beta p_k
        rsOld = rsNew;
    }

    result.x = x;
    result.iterations = k;
    result.residualSquaredNorm = rsOld;
    result.converged = result.converged && (rsOld <= tolerance_);
    return result;
}

} // namespace cf
