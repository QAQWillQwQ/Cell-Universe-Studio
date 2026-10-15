#ifndef STANDALONE_CANDIDATE_LEDGER_HPP
#define STANDALONE_CANDIDATE_LEDGER_HPP

#include "StandaloneCandidateLedgerTypes.hpp"

#include <iosfwd>
#include <opencv2/core.hpp>

namespace StandaloneCandidateLedger
{

StandaloneCandidateLedgerResult analyzeVolume(
    const std::vector<cv::Mat> &rawSlices,
    const std::vector<StandaloneCandidateLedgerExistingCell> &existingCells,
    double zScaling,
    const StandaloneCandidateLedgerConfig &config);

void writeResultCsv(const std::filesystem::path &path,
                    const StandaloneCandidateLedgerResult &result);

void observeAndWrite(
    const std::filesystem::path &inputTiff,
    const std::filesystem::path &outputDirectory,
    const std::vector<StandaloneCandidateLedgerExistingCell> &existingCells,
    double zScaling,
    const StandaloneCandidateLedgerConfig &config,
    std::ostream &log,
    std::ostream &warnings);

} // namespace StandaloneCandidateLedger

#endif
