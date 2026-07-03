#include "Backtester.h"
#include "MarkowitzModel.h"
#include "ParameterEstimator.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace cf {

Backtester::Backtester(BacktestConfig config, const LinearSolver& solver)
    : config_(std::move(config)), solver_(solver) {}

BacktestResults Backtester::run(const MarketData& data) const {
    const std::size_t IS  = config_.inSampleSize;
    const std::size_t OOS = config_.outOfSampleSize;
    const std::size_t step = config_.step;
    const std::size_t nDays = data.numDays();
    const std::size_t nTargets = config_.targetReturns.size();

    if (nTargets == 0) throw std::invalid_argument("Backtester : no target returns set");
    if (IS + OOS > nDays) throw std::invalid_argument("Backtester : window larger than data");

    BacktestResults out;
    out.targetReturns = config_.targetReturns;
    out.wealthPaths.assign(nTargets, {});
    out.dailyReturns.assign(nTargets, {});

    // Running aggregates per target.
    std::vector<double> sumPred(nTargets, 0.0);
    std::vector<double> sumInStd(nTargets, 0.0);
    std::vector<double> sumRealRet(nTargets, 0.0);     // sum of per-window avg returns
    std::vector<double> sumRealVar(nTargets, 0.0);     // sum of w^T Sigma_oos w
    std::vector<double> sumLeverage(nTargets, 0.0);
    std::vector<double> sumCgIters(nTargets, 0.0);
    std::vector<double> maxCgResid(nTargets, 0.0);
    std::vector<double> wealth(nTargets, 1.0);         // cumulative wealth (ruin-clamped)

    std::size_t windowIndex = 0;
    for (std::size_t start = 0; start + IS + OOS <= nDays; start += step, ++windowIndex) {
        const MarketData inSample  = data.window(start, IS);
        const MarketData outSample = data.window(start + IS, OOS);

        const Moments inMom  = ParameterEstimator::estimate(inSample);
        const Moments outMom = ParameterEstimator::estimate(outSample);

        // Build the KKT system once for this window; only the RHS changes.
        const MarkowitzModel model(inMom.mean, inMom.covariance);

        for (std::size_t ti = 0; ti < nTargets; ++ti) {
            const double target = config_.targetReturns[ti];

            SolveResult cg;
            const Portfolio pf = model.optimalPortfolio(target, solver_, &cg);

            const double predRet   = pf.expectedReturn(inMom.mean);
            const double inStd      = pf.standardDeviation(inMom.covariance);
            const double realRet    = pf.expectedReturn(outMom.mean);   // r_oos^T w
            const double realVar    = pf.variance(outMom.covariance);   // w^T Sigma_oos w
            const double realStd    = std::sqrt(std::max(0.0, realVar));
            const double leverage   = pf.grossLeverage();

            // Record diagnostics.
            BacktestRecord rec;
            rec.windowIndex = windowIndex;
            rec.windowStart = start;
            rec.targetReturn = target;
            rec.predictedReturn = predRet;
            rec.inSampleStd = inStd;
            rec.realizedReturn = realRet;
            rec.realizedStd = realStd;
            rec.grossLeverage = leverage;
            rec.cgIterations = cg.iterations;
            rec.cgResidual = cg.residualSquaredNorm;
            out.records.push_back(rec);

            // Aggregate.
            sumPred[ti]    += predRet;
            sumInStd[ti]   += inStd;
            sumRealRet[ti] += realRet;
            sumRealVar[ti] += realVar;
            sumLeverage[ti]+= leverage;
            sumCgIters[ti] += cg.iterations;
            maxCgResid[ti]  = std::max(maxCgResid[ti], cg.residualSquaredNorm);

            // Day-by-day realised returns over the out-of-sample block, applying
            // the in-sample-optimal weights, building the rebalanced wealth path.
            for (std::size_t d = 0; d < OOS; ++d) {
                const std::vector<double>& r = outSample.day(d);
                double rp = 0.0;
                const Vector& w = pf.weights();
                for (std::size_t a = 0; a < w.size(); ++a)
                    rp += w[a] * r[a];

                out.dailyReturns[ti].push_back(rp);
                if (wealth[ti] > 0.0) {
                    wealth[ti] *= (1.0 + rp);
                    if (wealth[ti] < 0.0) wealth[ti] = 0.0;   // ruin (loss > 100%)
                }
                out.wealthPaths[ti].push_back(wealth[ti]);
            }

            if (windowIndex == 0)
                out.firstWindowPortfolios.push_back(pf);
        }
    }

    out.numWindows = windowIndex;
    out.numOosPeriods = windowIndex * OOS;

    // Build per-target summaries.
    const double nW = static_cast<double>(out.numWindows);
    out.summaries.resize(nTargets);
    for (std::size_t ti = 0; ti < nTargets; ++ti) {
        TargetSummary s;
        s.targetReturn = config_.targetReturns[ti];
        s.avgPredictedReturn = sumPred[ti] / nW;
        s.avgInSampleStd     = sumInStd[ti] / nW;
        s.avgRealizedReturn  = sumRealRet[ti] / nW;                    // = grand mean of daily
        s.realizedStdAvgCov  = std::sqrt(std::max(0.0, sumRealVar[ti] / nW));
        s.avgGrossLeverage   = sumLeverage[ti] / nW;
        s.cgAvgIterations    = sumCgIters[ti] / nW;
        s.cgMaxResidual      = maxCgResid[ti];

        // Realised path statistics over all out-of-sample days.
        const std::vector<double>& daily = out.dailyReturns[ti];
        const std::size_t T = daily.size();
        double mean = 0.0;
        for (double v : daily) mean += v;
        mean /= static_cast<double>(T);
        double var = 0.0;
        for (double v : daily) var += (v - mean) * (v - mean);
        var /= static_cast<double>(T - 1);
        s.realizedStdPath = std::sqrt(std::max(0.0, var));
        s.sharpePath = (s.realizedStdPath > 0.0) ? (mean / s.realizedStdPath) : 0.0;

        s.finalWealth = wealth[ti];
        s.totalReturnPct = (s.finalWealth - 1.0) * 100.0;

        // Maximum drawdown of the wealth path.
        double peak = 1.0, maxDd = 0.0;
        for (double w : out.wealthPaths[ti]) {
            peak = std::max(peak, w);
            const double dd = (peak > 0.0) ? (peak - w) / peak : 0.0;
            maxDd = std::max(maxDd, dd);
        }
        s.maxDrawdown = maxDd;

        out.summaries[ti] = s;
    }

    return out;
}

void Backtester::writeResults(const BacktestResults& results, const std::string& outDir) {
    const auto path = [&](const std::string& f) { return outDir + "/" + f; };

    // 1. Frontier / summary table (one row per target).
    {
        std::ofstream f(path("frontier_by_target.csv"));
        f << std::setprecision(10);
        f << "target_return,avg_predicted_return,avg_in_sample_std,"
             "avg_realized_return,realized_std_avgcov,realized_std_path,"
             "sharpe_path,avg_gross_leverage,final_wealth,total_return_pct,"
             "max_drawdown,cg_avg_iterations,cg_max_residual\n";
        for (const auto& s : results.summaries) {
            f << s.targetReturn << ',' << s.avgPredictedReturn << ',' << s.avgInSampleStd << ','
              << s.avgRealizedReturn << ',' << s.realizedStdAvgCov << ',' << s.realizedStdPath << ','
              << s.sharpePath << ',' << s.avgGrossLeverage << ',' << s.finalWealth << ','
              << s.totalReturnPct << ',' << s.maxDrawdown << ',' << s.cgAvgIterations << ','
              << s.cgMaxResidual << '\n';
        }
    }

    // 2. Per (window, target) detail.
    {
        std::ofstream f(path("backtest_detail.csv"));
        f << std::setprecision(10);
        f << "window_index,window_start,target_return,predicted_return,in_sample_std,"
             "realized_return,realized_std,gross_leverage,cg_iterations,cg_residual\n";
        for (const auto& r : results.records) {
            f << r.windowIndex << ',' << r.windowStart << ',' << r.targetReturn << ','
              << r.predictedReturn << ',' << r.inSampleStd << ',' << r.realizedReturn << ','
              << r.realizedStd << ',' << r.grossLeverage << ',' << r.cgIterations << ','
              << r.cgResidual << '\n';
        }
    }

    // 3. Wealth paths (rows = out-of-sample day, columns = targets).
    {
        std::ofstream f(path("wealth_paths.csv"));
        f << std::setprecision(10);
        f << "day";
        for (double t : results.targetReturns) f << ",target_" << t;
        f << '\n';
        const std::size_t T = results.numOosPeriods;
        for (std::size_t d = 0; d < T; ++d) {
            f << (d + 1);
            for (std::size_t ti = 0; ti < results.targetReturns.size(); ++ti)
                f << ',' << results.wealthPaths[ti][d];
            f << '\n';
        }
    }

    // 4. Daily realised strategy returns (rows = day, columns = targets).
    {
        std::ofstream f(path("oos_daily_returns.csv"));
        f << std::setprecision(10);
        f << "day";
        for (double t : results.targetReturns) f << ",target_" << t;
        f << '\n';
        const std::size_t T = results.numOosPeriods;
        for (std::size_t d = 0; d < T; ++d) {
            f << (d + 1);
            for (std::size_t ti = 0; ti < results.targetReturns.size(); ++ti)
                f << ',' << results.dailyReturns[ti][d];
            f << '\n';
        }
    }

    // 5. First-window optimal weights per target (rows = asset, columns = targets).
    {
        std::ofstream f(path("first_window_weights.csv"));
        f << std::setprecision(10);
        f << "asset";
        for (double t : results.targetReturns) f << ",target_" << t;
        f << '\n';
        if (!results.firstWindowPortfolios.empty()) {
            const std::size_t nAssets = results.firstWindowPortfolios.front().weights().size();
            for (std::size_t a = 0; a < nAssets; ++a) {
                f << a;
                for (const auto& pf : results.firstWindowPortfolios)
                    f << ',' << pf.weights()[a];
                f << '\n';
            }
        }
    }
}

} // namespace cf
