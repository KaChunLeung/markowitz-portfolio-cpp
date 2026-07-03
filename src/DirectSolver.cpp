#include "DirectSolver.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace cf {

SolveResult DirectSolver::solve(const Matrix& Q, const Vector& b) const {
    const std::size_t n = Q.rows();
    if (Q.cols() != n || b.size() != n)
        throw std::invalid_argument("DirectSolver::solve : dimension mismatch");

    // Work on an augmented copy [A | b].
    std::vector<std::vector<double>> A(n, std::vector<double>(n + 1, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            A[i][j] = Q(i, j);
        A[i][n] = b[i];
    }

    // Forward elimination with partial pivoting.
    for (std::size_t col = 0; col < n; ++col) {
        // Pick the row with the largest pivot magnitude.
        std::size_t pivot = col;
        double best = std::fabs(A[col][col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            const double v = std::fabs(A[r][col]);
            if (v > best) { best = v; pivot = r; }
        }
        if (best < 1e-300)
            throw std::runtime_error("DirectSolver::solve : matrix is singular");
        if (pivot != col)
            std::swap(A[col], A[pivot]);

        const double diag = A[col][col];
        for (std::size_t r = col + 1; r < n; ++r) {
            const double factor = A[r][col] / diag;
            if (factor == 0.0) continue;
            for (std::size_t c = col; c <= n; ++c)
                A[r][c] -= factor * A[col][c];
        }
    }

    // Back substitution.
    Vector x(n, 0.0);
    for (std::size_t ii = 0; ii < n; ++ii) {
        const std::size_t i = n - 1 - ii;
        double s = A[i][n];
        for (std::size_t j = i + 1; j < n; ++j)
            s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }

    SolveResult result;
    result.x = x;
    result.iterations = 0;
    result.converged = true;
    const Vector residual = b - Q * x;
    result.residualSquaredNorm = residual.squaredNorm();
    return result;
}

} // namespace cf
