#include "ParameterEstimator.h"

#include <stdexcept>

namespace cf {

Vector ParameterEstimator::estimateMean(const MarketData& window) {
    const std::size_t n = window.numDays();
    const std::size_t m = window.numAssets();
    if (n == 0) throw std::invalid_argument("estimateMean : empty window");

    Vector mean(m, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        const std::vector<double>& r = window.day(k);
        for (std::size_t i = 0; i < m; ++i)
            mean[i] += r[i];
    }
    const double inv = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < m; ++i)
        mean[i] *= inv;
    return mean;
}

Matrix ParameterEstimator::estimateCovariance(const MarketData& window, const Vector& mean) {
    const std::size_t n = window.numDays();
    const std::size_t m = window.numAssets();
    if (n < 2) throw std::invalid_argument("estimateCovariance : need at least 2 observations");
    if (mean.size() != m) throw std::invalid_argument("estimateCovariance : mean size mismatch");

    Matrix cov(m, m, 0.0);
    // Accumulate sum_k (r_ik - r_i)(r_jk - r_j); exploit symmetry (j >= i).
    std::vector<double> dev(m);
    for (std::size_t k = 0; k < n; ++k) {
        const std::vector<double>& r = window.day(k);
        for (std::size_t i = 0; i < m; ++i)
            dev[i] = r[i] - mean[i];
        for (std::size_t i = 0; i < m; ++i) {
            const double di = dev[i];
            for (std::size_t j = i; j < m; ++j)
                cov(i, j) += di * dev[j];
        }
    }

    const double inv = 1.0 / static_cast<double>(n - 1);   // unbiased estimator
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = i; j < m; ++j) {
            const double v = cov(i, j) * inv;
            cov(i, j) = v;
            cov(j, i) = v;                                  // mirror lower triangle
        }
    return cov;
}

Moments ParameterEstimator::estimate(const MarketData& window) {
    Moments out;
    out.mean = estimateMean(window);
    out.covariance = estimateCovariance(window, out.mean);
    return out;
}

} // namespace cf
