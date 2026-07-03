#ifndef PORTFOLIO_H
#define PORTFOLIO_H

#include "LinearAlgebra.h"

// ============================================================================
//  Portfolio.h
//
//  The result of solving the Markowitz model for one target return: the asset
//  weights w (which satisfy  e^T w = 1  and, in-sample,  r^T w = targetReturn)
//  together with the two Lagrange multipliers.  The class also computes the
//  return / risk of the portfolio against an arbitrary (mean, covariance) pair,
//  which is exactly what backtesting needs: evaluate the same w both in-sample
//  and out-of-sample.
// ============================================================================

namespace cf {

class Portfolio {
public:
    Portfolio() = default;
    Portfolio(Vector weights, double targetReturn, double lambda = 0.0, double mu = 0.0);

    const Vector& weights() const { return weights_; }
    double targetReturn() const { return targetReturn_; }
    double lambda() const { return lambda_; }
    double mu() const { return mu_; }

    // Expected portfolio return  r^T w  under a given mean vector.
    double expectedReturn(const Vector& mean) const { return mean.dot(weights_); }

    // Portfolio variance  w^T Sigma w  under a given covariance matrix.
    double variance(const Matrix& covariance) const;

    // Standard deviation = sqrt(variance) (guarded against tiny negatives).
    double standardDeviation(const Matrix& covariance) const;

    // sum_i |w_i| : gross leverage (1.0 for a fully-invested long-only book).
    double grossLeverage() const { return weights_.sumAbs(); }

    // sum_i w_i : net exposure (should equal 1 by the budget constraint).
    double netExposure() const { return weights_.sum(); }

private:
    Vector weights_;
    double targetReturn_ = 0.0;
    double lambda_ = 0.0;
    double mu_ = 0.0;
};

} // namespace cf

#endif // PORTFOLIO_H
