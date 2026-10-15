#include "StandaloneCandidateLedger.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{

std::vector<std::string> split(const std::string &text, char delimiter)
{
    std::vector<std::string> fields;
    std::stringstream input(text);
    std::string field;
    while (std::getline(input, field, delimiter)) fields.push_back(field);
    return fields;
}

std::vector<StandaloneCandidateLedgerExistingCell> loadCells(
    const std::string &path)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open existing CSV");
    std::string line;
    std::getline(input, line);
    const std::vector<std::string> header = split(line, ',');
    int xIndex = -1;
    int yIndex = -1;
    int zIndex = -1;
    int majorIndex = -1;
    int middleIndex = -1;
    int minorIndex = -1;
    for (int index = 0; index < static_cast<int>(header.size()); ++index)
    {
        if (header[index] == "x") xIndex = index;
        if (header[index] == "y") yIndex = index;
        if (header[index] == "z") zIndex = index;
        if (header[index] == "majorRadius") majorIndex = index;
        if (header[index] == "bRadius") middleIndex = index;
        if (header[index] == "minorRadius") minorIndex = index;
    }
    if (xIndex < 0 || yIndex < 0 || zIndex < 0) {
        throw std::runtime_error("existing CSV lacks center columns");
    }
    std::vector<StandaloneCandidateLedgerExistingCell> cells;
    while (std::getline(input, line))
    {
        const auto fields = split(line, ',');
        if (static_cast<int>(fields.size()) <= std::max({xIndex, yIndex, zIndex})) continue;
        StandaloneCandidateLedgerExistingCell cell;
        cell.x = std::stod(fields[xIndex]);
        cell.y = std::stod(fields[yIndex]);
        cell.zRaw = std::stod(fields[zIndex]);
        if (majorIndex >= 0) cell.majorRadius = std::stod(fields[majorIndex]);
        if (middleIndex >= 0) cell.middleRadius = std::stod(fields[middleIndex]);
        if (minorIndex >= 0) cell.minorRadius = std::stod(fields[minorIndex]);
        cells.push_back(cell);
    }
    return cells;
}

} // namespace

int main(int argc, char **argv)
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    if (argc < 6 || argc > 8)
    {
        std::cerr << "usage: ledger_audit input.tif existing.csv z_scale output.csv tag "
                     "[max_candidates | per_scale_limit final_limit]\n"
                     "Each limit accepts a positive integer or 'all'. "
                     "One limit applies to both stages.\n";
        return 2;
    }
    StandaloneCandidateLedgerConfig config;
    config.enabled = true;
    config.writeCsv = true;
    auto setLimit = [](const std::string &value, int &limit, bool &uncapped) {
        if (value == "all")
        {
            uncapped = true;
            return;
        }
        std::size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != value.size() || parsed <= 0)
        {
            throw std::invalid_argument("limit must be a positive integer or 'all'");
        }
        limit = parsed;
    };
    try
    {
        if (argc >= 7)
        {
            setLimit(argv[6], config.maxLocalMaximaPerScale, config.uncappedPerScale);
            setLimit(argv[argc == 8 ? 7 : 6], config.maxLedgerCandidates,
                     config.uncappedFinal);
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << "invalid candidate limit: " << error.what() << '\n';
        return 2;
    }
    std::vector<cv::Mat> slices;
    if (!cv::imreadmulti(argv[1], slices, cv::IMREAD_UNCHANGED) || slices.empty())
    {
        std::cerr << "could not read TIFF\n";
        return 2;
    }
    const auto cells = loadCells(argv[2]);
    const auto result = StandaloneCandidateLedger::analyzeVolume(
        slices, cells, std::stod(argv[3]), config);
    std::filesystem::path detailPath(argv[4]);
    detailPath.replace_extension(".entries.csv");
    StandaloneCandidateLedger::writeResultCsv(detailPath, result);

    std::ofstream out(argv[4], std::ios::app);
    if (out.tellp() == 0)
    {
        out << "tag,slices,rows,cols,existing,raw_local_maxima,ledger_entries,"
               "supplemental_ready,boundary_ready,median_ready_snr,median_ready_support,"
               "median_ready_aspect\n";
    }
    std::vector<double> readySnr;
    std::vector<double> readySupport;
    std::vector<double> readyAspect;
    int boundaryReady = 0;
    for (const auto &entry : result.entries)
    {
        if (!entry.supplementalReady) continue;
        readySnr.push_back(entry.localRawSnr);
        readySupport.push_back(entry.supportVoxelCount);
        readyAspect.push_back(entry.pcaAspect);
        boundaryReady += entry.supportTouchesBoundary ? 1 : 0;
    }
    auto median = [](std::vector<double> values) {
        if (values.empty()) return 0.0;
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    out << argv[5] << ',' << result.slices << ',' << result.rows << ','
        << result.cols << ',' << cells.size() << ',' << result.rawLocalMaximumCount
        << ',' << result.entries.size() << ',' << result.supplementalReadyCount
        << ',' << boundaryReady << ',' << median(readySnr) << ','
        << median(readySupport) << ',' << median(readyAspect) << '\n';
    std::cout << argv[5] << " existing=" << cells.size()
              << " ledger=" << result.entries.size()
              << " ready=" << result.supplementalReadyCount << '\n';
    return 0;
}
