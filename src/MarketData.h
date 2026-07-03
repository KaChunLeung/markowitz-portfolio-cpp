#ifndef MARKET_DATA_H
#define MARKET_DATA_H

#include <string>
#include <vector>
#include <cstddef>

// ============================================================================
//  MarketData.h
//
//  Holds a block of asset returns laid out as  returns[day][asset]  (the same
//  orientation as the CSV file: one row per time period, one column per asset).
//  It is responsible for loading the data with the supplied Csv parser and for
//  producing the rolling in-sample / out-of-sample sub-windows the backtester
//  needs.
// ============================================================================

namespace cf {

class MarketData {
public:
    MarketData() = default;
    MarketData(std::vector<std::vector<double>> returns);

    // Load a CSV of returns (rows = days, cols = assets) using the provided
    // Csv class.  Throws std::runtime_error if the file cannot be opened.
    static MarketData loadCsv(const std::string& fileName);

    std::size_t numDays()   const { return returns_.size(); }
    std::size_t numAssets() const { return returns_.empty() ? 0 : returns_.front().size(); }

    // Return of `asset` on `day`.
    double operator()(std::size_t day, std::size_t asset) const { return returns_[day][asset]; }

    // All asset returns on a given day.
    const std::vector<double>& day(std::size_t d) const { return returns_[d]; }

    // Contiguous sub-window [startDay, startDay + length) as a new MarketData.
    MarketData window(std::size_t startDay, std::size_t length) const;

private:
    std::vector<std::vector<double>> returns_;   // [day][asset]
};

} // namespace cf

#endif // MARKET_DATA_H
