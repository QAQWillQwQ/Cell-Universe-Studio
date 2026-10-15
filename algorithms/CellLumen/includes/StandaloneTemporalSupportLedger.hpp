#ifndef STANDALONE_TEMPORAL_SUPPORT_LEDGER_HPP
#define STANDALONE_TEMPORAL_SUPPORT_LEDGER_HPP

#include "StandaloneTemporalSupportLedgerTypes.hpp"

#include <iosfwd>

namespace StandaloneTemporalSupportLedger
{

StandaloneTemporalSupportLedgerResult analyzeEvidenceSequence(
    const std::vector<StandaloneTemporalSupportFrameEvidence> &frames,
    int targetFrameIndex,
    double zScaling,
    const StandaloneTemporalSupportLedgerConfig &config);

void writeResultCsv(const std::filesystem::path &path,
                    const StandaloneTemporalSupportLedgerResult &result);

void observeEvidenceAndWrite(
    const std::vector<StandaloneTemporalSupportFrameEvidence> &frames,
    int targetFrameIndex,
    double zScaling,
    const std::filesystem::path &outputCsv,
    const StandaloneTemporalSupportLedgerConfig &config,
    std::ostream &log,
    std::ostream &warnings);

void observeRawSequenceAndWrite(
    const std::vector<StandaloneTemporalSupportRawFrame> &frames,
    int targetFrameIndex,
    double zScaling,
    const std::filesystem::path &outputCsv,
    const StandaloneCandidateLedgerConfig &candidateConfig,
    const StandaloneTemporalSupportLedgerConfig &temporalConfig,
    std::ostream &log,
    std::ostream &warnings);

} // namespace StandaloneTemporalSupportLedger

#endif
