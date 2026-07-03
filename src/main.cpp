// ============================================================================
//  main.cpp  --  Computational Finance with C++ : Coursework Exercise 1
//
//  Markowitz mean-variance portfolio optimiser + rolling out-of-sample
//  backtest, solved with the conjugate-gradient method.
//
//  Pipeline (see the individual headers for the maths):
//      MarketData  --(window)-->  ParameterEstimator  --(mean,Sigma)-->
//      MarkowitzModel  --(KKT system)-->  LinearSolver (CG)  -->  Portfolio
//      ... all driven over rolling windows by the Backtester.
//
//  Usage:   ./portfolioSolver [data.csv] [outputDir]
//      defaults: asset_returns.csv   ../results
// ============================================================================

#include "Backtester.h"
#include "ConjugateGradientSolver.h"
#include "DirectSolver.h"
#include "MarkowitzModel.h"
#include "MarketData.h"
#include "ParameterEstimator.h"
#include "Portfolio.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace cf;

namespace {

std::vector<double> linspace(double a, double b, std::size_t n) {
    std::vector<double> v(n);
    if (n == 1) { v[0] = a; return v; }
    const double step = (b - a) / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) v[i] = a + step * static_cast<double>(i);
    return v;
}

void printRule(char c = '-', int n = 78) { std::cout << std::string(n, c) << '\n'; }

// ----------------------------------------------------------------------------
//  Verification against the provided MATLAB reference (testSolutions.m):
//  full sample, target return 0.03, compare CG with the direct solver and show
//  how the conjugate-gradient accuracy depends on the stopping tolerance.
// ----------------------------------------------------------------------------
void runVerification(const MarketData& data) {
    printRule('=');
    std::cout << "VERIFICATION  (replicates testSolutions.m: full sample, target = 0.03)\n";
    printRule('=');

    const Moments mom = ParameterEstimator::estimate(data);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Assets: " << data.numAssets() << "   Observations: " << data.numDays() << "\n";
    std::cout << "Mean return  min/avg/max : ";
    {
        double mn = mom.mean[0], mx = mom.mean[0], av = 0.0;
        for (std::size_t i = 0; i < mom.mean.size(); ++i) {
            mn = std::min(mn, mom.mean[i]); mx = std::max(mx, mom.mean[i]); av += mom.mean[i];
        }
        av /= mom.mean.size();
        std::cout << mn << " / " << av << " / " << mx << "\n";
    }

    const MarkowitzModel model(mom.mean, mom.covariance);
    const double target = 0.03;

    // Ground truth: direct Gaussian elimination (= MATLAB A\b).
    DirectSolver direct;
    SolveResult dres;
    const Portfolio pDirect = model.optimalPortfolio(target, direct, &dres);
    std::cout << "\nDirect solver (A\\b):\n";
    std::cout << "   sum(w) = " << pDirect.netExposure()
              << "   r^T w = " << pDirect.expectedReturn(mom.mean)
              << "   in-sample std = " << pDirect.standardDeviation(mom.covariance) << "\n";
    std::cout << "   residual ||b-Qx||^2 = " << std::scientific << dres.residualSquaredNorm
              << std::fixed << "\n";

    // Conjugate gradient at a range of tolerances -> show solution error vs residual.
    std::cout << "\nConjugate gradient vs direct solution (||w_cg - w_direct||):\n";
    std::cout << "   " << std::setw(10) << "tol(sTs)" << std::setw(8) << "iters"
              << std::setw(16) << "final sTs" << std::setw(18) << "||cg-direct||"
              << std::setw(12) << "sum(w)" << std::setw(12) << "r^T w" << "\n";
    for (double tol : {1e-6, 1e-10, 1e-14, 1e-18}) {
        ConjugateGradientSolver cg(tol);
        SolveResult cres;
        const Portfolio pCg = model.optimalPortfolio(target, cg, &cres);
        double diff = 0.0;
        for (std::size_t i = 0; i < pCg.weights().size(); ++i) {
            const double d = pCg.weights()[i] - pDirect.weights()[i];
            diff += d * d;
        }
        diff = std::sqrt(diff);
        std::cout << "   " << std::scientific << std::setw(10) << tol << std::fixed
                  << std::setw(8) << cres.iterations
                  << std::scientific << std::setw(16) << cres.residualSquaredNorm
                  << std::setw(18) << diff << std::fixed
                  << std::setw(12) << pCg.netExposure()
                  << std::setw(12) << pCg.expectedReturn(mom.mean) << "\n";
    }
    std::cout << "\nNote: the KKT matrix is symmetric INDEFINITE (a saddle-point system),\n"
                 "so a small residual s^T s does not guarantee small weight error.\n";
    std::cout << std::defaultfloat;
}

void printSummaryTable(const BacktestResults& r) {
    printRule('=');
    std::cout << "BACKTEST SUMMARY  (" << r.numWindows << " rolling windows, "
              << r.numOosPeriods << " out-of-sample periods)\n";
    printRule('=');
    std::cout << std::fixed << std::setprecision(4);
    std::cout << std::setw(8)  << "target%"
              << std::setw(11) << "is_ret%"
              << std::setw(11) << "is_std%"
              << std::setw(11) << "oos_ret%"
              << std::setw(11) << "oos_std%"
              << std::setw(10) << "sharpe"
              << std::setw(11) << "leverage"
              << std::setw(11) << "totRet%"
              << std::setw(10) << "maxDD%"
              << std::setw(8)  << "cgIt" << "\n";
    printRule('-');
    for (const auto& s : r.summaries) {
        std::cout << std::setw(8)  << s.targetReturn * 100.0
                  << std::setw(11) << s.avgPredictedReturn * 100.0
                  << std::setw(11) << s.avgInSampleStd * 100.0
                  << std::setw(11) << s.avgRealizedReturn * 100.0
                  << std::setw(11) << s.realizedStdPath * 100.0
                  << std::setw(10) << s.sharpePath
                  << std::setw(11) << s.avgGrossLeverage
                  << std::setw(11) << s.totalReturnPct
                  << std::setw(10) << s.maxDrawdown * 100.0
                  << std::setw(8)  << static_cast<int>(std::lround(s.cgAvgIterations)) << "\n";
    }
    printRule('-');
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string dataFile = (argc > 1) ? argv[1] : "asset_returns.csv";
    const std::string outDir   = (argc > 2) ? argv[2] : "../results";

    try {
        std::cout << "Loading returns from '" << dataFile << "' ...\n";
        const MarketData data = MarketData::loadCsv(dataFile);
        std::cout << "Loaded " << data.numDays() << " periods x "
                  << data.numAssets() << " assets.\n\n";

        // (A)+(B) correctness check against the reference solution.
        runVerification(data);

        // (C) Rolling out-of-sample backtest over 20 target returns in [0%, 10%].
        BacktestConfig cfg;
        cfg.inSampleSize = 100;
        cfg.outOfSampleSize = 12;
        cfg.step = 12;
        cfg.targetReturns = linspace(0.0, 0.10, 20);

        // Tight tolerance so the Markowitz weights are accurate (see verification).
        ConjugateGradientSolver cgSolver(1e-16);
        Backtester backtester(cfg, cgSolver);

        std::cout << "\nRunning rolling backtest ...\n";
        const BacktestResults results = backtester.run(data);

        printSummaryTable(results);

        Backtester::writeResults(results, outDir);
        std::cout << "\nResult tables written to '" << outDir << "/':\n"
                  << "   frontier_by_target.csv, backtest_detail.csv, wealth_paths.csv,\n"
                  << "   oos_daily_returns.csv, first_window_weights.csv\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
