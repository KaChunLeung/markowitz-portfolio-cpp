#ifndef BACKTESTER_H
#define BACKTESTER_H

#include "LinearSolver.h"
#include "MarketData.h"
#include "Portfolio.h"

#include <string>
#include <vector>

// ============================================================================
//  Backtester.h
//
//  Part (C): the rolling, out-of-sample evaluation of the Markowitz model.
//
//    * in-sample window of `inSampleSize` returns (default 100);
//    * solve the model for a range of target returns;
//    * evaluate each portfolio on the next `outOfSampleSize` periods (12);
//    * roll the window forward by `step` (= outOfSampleSize) and repeat.
//
//  For each target return it aggregates, across all windows:
//    - the in-sample (predicted) frontier  : target return vs in-sample risk;
//    - the out-of-sample (realised) frontier: r_oos^T w  and  w^T Sigma_oos w;
//    - a fully-rebalanced wealth path and its drawdown / Sharpe / leverage.
// ============================================================================

namespace cf {

struct BacktestConfig {
    std::size_t inSampleSize   = 100;
    std::size_t outOfSampleSize = 12;
    std::size_t step           = 12;          // roll distance (= out-of-sample block)
    std::vector<double> targetReturns;        // one portfolio per entry
};

// Per (window, target) diagnostic record.
struct BacktestRecord {
    std::size_t windowIndex;
    std::size_t windowStart;
    double targetReturn;
    double predictedReturn;     // r_in^T w   (~ target)
    double inSampleStd;         // sqrt(w^T Sigma_in w)
    double realizedReturn;      // r_oos^T w  (window average)
    double realizedStd;         // sqrt(w^T Sigma_oos w)
    double grossLeverage;       // sum |w_i|
    int    cgIterations;
    double cgResidual;          // s^T s at termination
};

// Aggregated summary for one target return (one row of the efficient frontier).
struct TargetSummary {
    double targetReturn;
    double avgPredictedReturn;   // mean over windows of r_in^T w
    double avgInSampleStd;       // mean in-sample risk
    double avgRealizedReturn;    // mean over all out-of-sample days of r^T w
    double realizedStdAvgCov;    // sqrt(mean over windows of w^T Sigma_oos w)
    double realizedStdPath;      // std of the concatenated daily strategy returns
    double sharpePath;           // avgRealizedReturn / realizedStdPath
    double avgGrossLeverage;     // mean sum|w|
    double finalWealth;          // prod(1 + r_t), ruin clamped at 0
    double totalReturnPct;       // (finalWealth - 1) * 100
    double maxDrawdown;          // worst peak-to-trough of the wealth path
    double cgAvgIterations;
    double cgMaxResidual;
};

struct BacktestResults {
    std::vector<double> targetReturns;
    std::vector<TargetSummary> summaries;
    std::vector<BacktestRecord> records;            // windows * targets
    std::vector<std::vector<double>> wealthPaths;   // [target][time], length = #oos days
    std::vector<std::vector<double>> dailyReturns;  // [target][time]
    std::vector<Portfolio> firstWindowPortfolios;   // one per target, window 0
    std::size_t numWindows = 0;
    std::size_t numOosPeriods = 0;
};

class Backtester {
public:
    Backtester(BacktestConfig config, const LinearSolver& solver);

    BacktestResults run(const MarketData& data) const;

    // Write the result tables to `outDir` (frontier, detail, wealth paths,
    // daily returns, first-window weights).
    static void writeResults(const BacktestResults& results, const std::string& outDir);

private:
    BacktestConfig config_;
    const LinearSolver& solver_;
};

} // namespace cf

#endif // BACKTESTER_H
