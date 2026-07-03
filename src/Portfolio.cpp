#include "Portfolio.h"

#include <algorithm>
#include <cmath>

namespace cf {

Portfolio::Portfolio(Vector weights, double targetReturn, double lambda, double mu)
    : weights_(std::move(weights)), targetReturn_(targetReturn), lambda_(lambda), mu_(mu) {}

double Portfolio::variance(const Matrix& covariance) const {
    // w^T Sigma w
    const Vector Sw = covariance * weights_;
    return weights_.dot(Sw);
}

double Portfolio::standardDeviation(const Matrix& covariance) const {
    return std::sqrt(std::max(0.0, variance(covariance)));
}

} // namespace cf
