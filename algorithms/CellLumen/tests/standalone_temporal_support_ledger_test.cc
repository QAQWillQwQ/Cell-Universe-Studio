#include "StandaloneTemporalSupportLedger.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace
{

int failures = 0;

void expect(bool condition, const char *message)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

StandaloneCandidateLedgerEntry supportEntry(double x,
                                            double y,
                                            double z,
                                            double sigma,
                                            double span,
                                            double aspect,
                                            bool represented,
                                            bool boundary,
                                            double scoreBoost = 0.0)
{
    StandaloneCandidateLedgerEntry entry;
    entry.seedX = x;
    entry.seedY = y;
    entry.seedZRaw = z;
    entry.centroidX = x;
    entry.centroidY = y;
    entry.centroidZRaw = z;
    entry.bestSigmaXY = sigma;
    entry.dogProminence = 2.0 + scoreBoost;
    entry.localRawSnr = 4.0 + scoreBoost;
    entry.persistentScaleCount = 2;
    entry.supportVoxelCount = 80;
    entry.supportPhysicalSpan = span;
    entry.pcaAspect = aspect;
    entry.supportTouchesBoundary = boundary;
    entry.representedByExisting = represented;
    entry.status = represented ? "represented_by_existing" :
        "evidence_only_below_ready_gate";
    return entry;
}

std::string readBytes(const std::filesystem::path &path)
{
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
}

} // namespace

int main()
{
    std::vector<StandaloneTemporalSupportFrameEvidence> frames(5);
    for (int frame = 0; frame < static_cast<int>(frames.size()); ++frame)
    {
        frames[static_cast<std::size_t>(frame)].explicitLabel =
            "explicit_" + std::to_string(frame);
        auto &entries = frames[static_cast<std::size_t>(frame)].ledger.entries;

        // One long moving support is represented in neighboring frames but
        // uncovered at the target. A close duplicate ridge tests one-proposal
        // ownership for the persistent component.
        const bool represented = frame != 2;
        entries.push_back(supportEntry(
            20.0 + 1.5 * frame, 31.0, 2.0, 1.5, 28.0, 7.0,
            represented, false, 1.0));
        entries.back().status = "support_too_large";
        entries.push_back(supportEntry(
            20.6 + 1.5 * frame, 31.2, 2.0, 1.4, 27.0, 6.5,
            represented, false, 0.0));

        // A clipped component travels along x=0 and must stay eligible.
        entries.push_back(supportEntry(
            0.2, 60.0 + frame, 2.0, 1.2, 11.0, 2.0,
            represented, true, 0.5));
        entries.back().status = "support_too_small";
        entries.back().supportVoxelCount = 12;

        // This location changes scale far beyond continuity bounds, so it
        // must not be promoted as one persistent shape.
        const double unstableSigma = frame == 2 ? 9.0 : 1.0;
        entries.push_back(supportEntry(
            82.0, 72.0, 2.0, unstableSigma, 4.0 * unstableSigma,
            1.5, false, false));
    }
    // A one-frame texture maximum must remain diagnostic noise.
    frames[2].ledger.entries.push_back(supportEntry(
        103.0, 15.0, 2.0, 1.0, 5.0, 1.2, false, false, 3.0));

    StandaloneTemporalSupportLedgerConfig disabled;
    const auto disabledResult =
        StandaloneTemporalSupportLedger::analyzeEvidenceSequence(
            frames, 2, 4.0, disabled);
    expect(disabledResult.proposals.empty(),
           "temporal observer defaults off with no work");

    StandaloneTemporalSupportLedgerConfig config;
    config.enabled = true;
    const auto result =
        StandaloneTemporalSupportLedger::analyzeEvidenceSequence(
            frames, 2, 4.0, config);
    expect(result.proposals.size() == 2,
           "persistent elongated and boundary components each get one proposal");
    expect(result.mergedDuplicateProposalCount >= 1,
           "duplicate ridges merge into one persistent component proposal");

    bool elongatedFound = false;
    bool boundaryFound = false;
    bool transientFound = false;
    bool unstableFound = false;
    for (const auto &proposal : result.proposals)
    {
        elongatedFound = elongatedFound ||
            (proposal.x > 20.0 && proposal.x < 30.0 &&
             proposal.elongatedSupportObserved &&
             proposal.representedFrameCount >= 3);
        boundaryFound = boundaryFound ||
            (proposal.x < 2.0 && proposal.targetTouchesBoundary);
        transientFound = transientFound ||
            std::hypot(proposal.x - 103.0, proposal.y - 15.0) < 4.0;
        unstableFound = unstableFound ||
            std::hypot(proposal.x - 82.0, proposal.y - 72.0) < 4.0;
    }
    expect(elongatedFound, "elongated temporal support is preserved");
    expect(boundaryFound, "boundary-clipped temporal support is preserved");
    expect(!transientFound, "single-frame texture does not become a proposal");
    expect(!unstableFound, "large scale discontinuity breaks temporal support");

    std::ostringstream disabledLog;
    std::ostringstream disabledWarnings;
    StandaloneTemporalSupportLedger::observeRawSequenceAndWrite(
        {{"not_read", "/definitely/not/read.tif", {}}},
        0, 4.0, "/private/tmp/not_written.csv", {}, disabled,
        disabledLog, disabledWarnings);
    expect(disabledLog.str().empty() && disabledWarnings.str().empty(),
           "default off performs no image or output IO");

    // Observer output must remain physically separate from the legacy Cell
    // Lumen CSV. This byte-for-byte sentinel is the A/B mutation barrier.
    const auto unique = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path temporary =
        std::filesystem::temp_directory_path() /
        ("cell_lumen_temporal_ledger_test_" + unique);
    std::filesystem::create_directories(temporary);
    const std::filesystem::path legacyCsv = temporary / "legacy_cells.csv";
    const std::filesystem::path observerCsv = temporary / "temporal.csv";
    {
        std::ofstream output(legacyCsv, std::ios::binary);
        output << "x,y,z\n1.125,2.25,3.5\n";
    }
    const std::string before = readBytes(legacyCsv);
    std::ostringstream log;
    std::ostringstream warnings;
    StandaloneTemporalSupportLedger::observeEvidenceAndWrite(
        frames, 2, 4.0, observerCsv, config, log, warnings);
    const std::string after = readBytes(legacyCsv);
    expect(before == after,
           "observer on leaves legacy CSV byte identical");
    expect(std::filesystem::exists(observerCsv),
           "observer writes compact CSV when explicitly enabled");
    expect(!std::filesystem::exists(temporary / "temporal.tif") &&
           !std::filesystem::exists(temporary / "temporal.npz"),
           "observer never creates TIFF or NPZ artifacts");
    expect(warnings.str().empty(), "enabled synthetic observer has no warning");
    std::filesystem::remove_all(temporary);

    if (failures != 0) return 1;
    std::cout << "standalone temporal support ledger tests passed\n";
    return 0;
}
