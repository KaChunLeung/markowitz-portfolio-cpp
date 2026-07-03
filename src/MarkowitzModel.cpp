#include "MarkowitzModel.h"

#include <stdexcept>

namespace cf {

MarkowitzModel::MarkowitzModel(const Vector& mean, const Matrix& covariance)
    : numAssets_(mean.size()), mean_(mean) {
    const std::size_t n = numAssets_;
    if (covariance.rows() != n || covariance.cols() != n)
        throw std::invalid_argument("MarkowitzModel : mean / covariance size mismatch");

    // Assemble the (n+2) x (n+2) KKT matrix:
    //   top-left n x n block  : Sigma
    //   column n              : -r          row n             : -r^T
    //   column n+1            : -e          row n+1           : -e^T
    //   bottom-right 2 x 2    : zeros
    const std::size_t dim = n + 2;
    Q_ = Matrix(dim, dim, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            Q_(i, j) = covariance(i, j);

        Q_(i, n)     = -mean_[i];   // -r  column
        Q_(i, n + 1) = -1.0;        // -e  column
        Q_(n, i)     = -mean_[i];   // -r^T row
        Q_(n + 1, i) = -1.0;        // -e^T row
    }
    // The trailing 2x2 block stays zero.
}

Vector MarkowitzModel::rhs(double targetReturn) const {
    // b = [ 0 ; ... ; 0 ; -r_P ; -1 ]
    Vector b(numAssets_ + 2, 0.0);
    b[numAssets_]     = -targetReturn;
    b[numAssets_ + 1] = -1.0;
    return b;
}

Portfolio MarkowitzModel::optimalPortfolio(double targetReturn,
                                           const LinearSolver& solver,
                                           SolveResult* outResult) const {
    const Vector b = rhs(targetReturn);
    SolveResult res = solver.solve(Q_, b);
    if (outResult) *outResult = res;

    // Extract weights (first n entries) and the two Lagrange multipliers.
    Vector w(numAssets_, 0.0);
    for (std::size_t i = 0; i < numAssets_; ++i)
        w[i] = res.x[i];
    const double lambda = res.x[numAssets_];
    const double mu     = res.x[numAssets_ + 1];

    return Portfolio(std::move(w), targetReturn, lambda, mu);
}

} // namespace cf
