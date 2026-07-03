#ifndef PARAMETER_ESTIMATOR_H
#define PARAMETER_ESTIMATOR_H

#include "LinearAlgebra.h"
#include "MarketData.h"

// ============================================================================
//  ParameterEstimator.h
//
//  Part (A) of the coursework: estimation of the inputs to the Markowitz model
//  from a window of returns.
//
//      mean:   r_i  = (1/n) * sum_k r_{i,k}
//      cov:  Sigma_ij = (1/(n-1)) * sum_k (r_{i,k}-r_i)(r_{j,k}-r_j)
//
//  A `Moments` bundle carries both estimates together since the backtester
//  always needs them as a pair (and the covariance depends on the mean).
// ============================================================================

namespace cf {

struct Moments {
    Vector mean;        // expected return per asset      (length = #assets)
    Matrix covariance;  // sample covariance matrix        (#assets x #assets)
};

class ParameterEstimator {
public:
    // Sample mean return for every asset over the window.
    static Vector estimateMean(const MarketData& window);

    // Sample covariance (unbiased, 1/(n-1) normalisation) given a precomputed
    // mean vector.
    static Matrix estimateCovariance(const MarketData& window, const Vector& mean);

    // Convenience: estimate mean and covariance in one call.
    static Moments estimate(const MarketData& window);
};

} // namespace cf

#endif // PARAMETER_ESTIMATOR_H
