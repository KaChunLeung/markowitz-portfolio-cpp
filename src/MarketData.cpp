#include "MarketData.h"
#include "csv.h"          // provided CSV parser

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace cf {

namespace {
// Robust string -> double (same intent as the provided read_data.cpp helper).
double stringToDouble(const std::string& s) {
    std::istringstream iss(s);
    double x = 0.0;
    if (!(iss >> x)) return 0.0;
    return x;
}
} // namespace

MarketData::MarketData(std::vector<std::vector<double>> returns)
    : returns_(std::move(returns)) {}

MarketData MarketData::loadCsv(const std::string& fileName) {
    std::ifstream file(fileName.c_str());
    if (!file.is_open())
        throw std::runtime_error("MarketData::loadCsv : cannot open file '" + fileName + "'");

    std::vector<std::vector<double>> rows;
    Csv csv(file);
    std::string line;
    while (csv.getline(line) != 0) {
        const int nfield = csv.getnfield();
        if (nfield <= 0) continue;            // skip blank trailing lines
        std::vector<double> row;
        row.reserve(static_cast<std::size_t>(nfield));
        for (int j = 0; j < nfield; ++j)
            row.push_back(stringToDouble(csv.getfield(j)));
        rows.push_back(std::move(row));
    }

    if (rows.empty())
        throw std::runtime_error("MarketData::loadCsv : no data read from '" + fileName + "'");

    return MarketData(std::move(rows));
}

MarketData MarketData::window(std::size_t startDay, std::size_t length) const {
    if (startDay + length > numDays())
        throw std::out_of_range("MarketData::window : requested window exceeds data");

    std::vector<std::vector<double>> sub;
    sub.reserve(length);
    for (std::size_t d = 0; d < length; ++d)
        sub.push_back(returns_[startDay + d]);
    return MarketData(std::move(sub));
}

} // namespace cf
