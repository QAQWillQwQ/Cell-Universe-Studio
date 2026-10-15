#include "TemporalMedianPeakRescue.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <vector>

namespace
{

void expect(bool condition, const char *message)
{
    if (condition) return;
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

double distance(const TemporalMedianPeakCandidate &candidate,
                double x,
                double y,
                double zRaw,
                double zScale)
{
    const double dx = candidate.x - x;
    const double dy = candidate.y - y;
    const double dz = (candidate.zRaw - zRaw) * zScale;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::vector<cv::Mat> makeFrame(int frame)
{
    constexpr int slices = 9;
    constexpr int rows = 64;
    constexpr int cols = 64;
    std::vector<cv::Mat> volume(
        slices, cv::Mat(rows, cols, CV_32F, cv::Scalar(100.0f)));
    const double weakX = 39.0 + static_cast<double>((frame % 3) - 1);
    const double weakY = 34.0 + static_cast<double>(((frame + 1) % 3) - 1);
    for (int z = 0; z < slices; ++z)
    {
        for (int y = 0; y < rows; ++y)
        {
            float *row = volume[static_cast<std::size_t>(z)].ptr<float>(y);
            for (int x = 0; x < cols; ++x)
            {
                const double weakSquared =
                    (x - weakX) * (x - weakX) +
                    (y - weakY) * (y - weakY) +
                    4.0 * (z - 4.0) * (z - 4.0);
                const double representedSquared =
                    (x - 16.0) * (x - 16.0) +
                    (y - 18.0) * (y - 18.0) +
                    4.0 * (z - 4.0) * (z - 4.0);
                const double texture = 2.0 * std::sin(0.13 * x + 0.17 * y + 0.31 * z);
                row[x] = static_cast<float>(
                    100.0 + texture +
                    36.0 * std::exp(-weakSquared / 28.0) +
                    70.0 * std::exp(-representedSquared / 24.0));
            }
        }
        // Synthetic camera padding is outside the independently supplied
        // image-derived bounds and must never become a proposal.
        volume[static_cast<std::size_t>(z)].rowRange(0, 5).setTo(0.0f);
        volume[static_cast<std::size_t>(z)].colRange(60, cols).setTo(0.0f);
    }
    return volume;
}

} // namespace

int main()
{
    std::vector<std::vector<cv::Mat>> frames;
    for (int frame = 0; frame < 7; ++frame) frames.push_back(makeFrame(frame));
    TemporalMedianPeakRescueBounds bounds{0, 59, 5, 63};
    std::vector<TemporalMedianPeakExistingCenter> existing{{16.0, 18.0, 4.0}};

    TemporalMedianPeakRescueConfig disabled;
    expect(disabled.minSupportSpanQuantile < 0.0 &&
               !disabled.fineOnlyResponseGapEnabled &&
               !disabled.ownedZCorrectionEnabled,
           "new evidence and correction routes remain default off");
    const auto off = TemporalMedianPeakRescue::analyzeVolumes(
        frames, 3, existing, 4.0, bounds, disabled);
    expect(off.candidates.empty(), "default-off rescue cannot add a candidate");

    TemporalMedianPeakRescueConfig config;
    config.enabled = true;
    config.minFrames = 4;
    config.normalizeLowPercentile = 5.0;
    config.normalizeHighPercentile = 99.5;
    config.signalSigmaXy = 1.5;
    config.signalSigmaZ = 0.7;
    config.backgroundSigmaXy = 5.0;
    config.backgroundSigmaZ = 2.0;
    config.localMaxRadiusXy = 3;
    config.localMaxRadiusZ = 1;
    config.minExistingDistance = 8.0;
    config.maxAdded = 12;
    config.coarseSignalSigmaXy = 2.5;
    config.coarseSignalSigmaZ = 0.8;
    config.coarseBackgroundSigmaXy = 7.0;
    config.coarseBackgroundSigmaZ = 2.5;
    config.coarseMaxAdded = 4;
    const auto result = TemporalMedianPeakRescue::analyzeVolumes(
        frames, 3, existing, 4.0, bounds, config);
    expect(result.sequenceFrameCount == 7, "all explicit raw frames are used");
    expect(result.targetFrameIndex == 3, "target index remains explicit");
    expect(!result.candidates.empty(), "persistent weak body creates a proposal");
    bool foundWeak = false;
    for (const auto &candidate : result.candidates)
    {
        foundWeak = foundWeak || distance(candidate, 39.0, 34.0, 4.0, 4.0) <= 6.0;
        expect(distance(candidate, 16.0, 18.0, 4.0, 4.0) >= 8.0,
               "represented body remains excluded");
        expect(candidate.x <= 59.0 && candidate.y >= 5.0,
               "image-derived bounds reject padding walls");
    }
    expect(foundWeak, "temporal median localizes weak persistent body");

    TemporalMedianPeakRescueConfig evidenceConfig = config;
    evidenceConfig.evidenceFilterEnabled = true;
    evidenceConfig.crossScaleMaxDistance = 10.0;
    evidenceConfig.temporalRankFraction = 1.0;
    evidenceConfig.minPersistentFrameFraction = 0.0;
    evidenceConfig.existingOwnershipDistance = 8.0;
    evidenceConfig.candidateCompetitionDistance = 6.0;
    evidenceConfig.adaptiveScoreMinPool = 3;
    const auto evidenceWithoutAudit = TemporalMedianPeakRescue::analyzeVolumes(
        frames, 3, existing, 4.0, bounds, evidenceConfig);
    evidenceConfig.auditCandidateLedger = true;
    const auto evidenceWithAudit = TemporalMedianPeakRescue::analyzeVolumes(
        frames, 3, existing, 4.0, bounds, evidenceConfig);
    expect(evidenceWithoutAudit.candidates.size() ==
               evidenceWithAudit.candidates.size(),
           "audit ledger cannot change published candidate count");
    for (std::size_t index = 0;
         index < evidenceWithoutAudit.candidates.size(); ++index)
    {
        expect(distance(evidenceWithoutAudit.candidates[index],
                        evidenceWithAudit.candidates[index].x,
                        evidenceWithAudit.candidates[index].y,
                        evidenceWithAudit.candidates[index].zRaw, 4.0) < 1.0e-9,
               "audit ledger cannot change candidate ordering or location");
    }
    expect(!evidenceWithAudit.evidenceAuditCandidates.empty(),
           "explicit audit mode records candidate evidence");

    TemporalMedianPeakRescueConfig correctionConfig = evidenceConfig;
    correctionConfig.auditCandidateLedger = false;
    correctionConfig.ownedZCorrectionEnabled = true;
    std::vector<TemporalMedianPeakExistingCenter> shiftedExisting{
        {16.0, 18.0, 2.5, 20.0}};
    const auto correctionResult = TemporalMedianPeakRescue::analyzeVolumes(
        frames, 3, shiftedExisting, 4.0, bounds, correctionConfig);
    expect(!correctionResult.centerCorrections.empty(),
           "owned persistent lobe produces a center correction");
    expect(correctionResult.centerCorrections.front().existingIndex == 0,
           "center correction keeps the represented cell identity");
    expect(std::abs(correctionResult.centerCorrections.front().zRaw - 2.5) >= 0.5,
           "center correction follows a distinct current-frame image lobe in Z");

    auto insufficient = frames;
    insufficient.resize(3);
    const auto shortResult = TemporalMedianPeakRescue::analyzeVolumes(
        insufficient, 1, existing, 4.0, bounds, config);
    expect(shortResult.candidates.empty(), "short sequences fail closed");

    const auto unique = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path sequenceDirectory =
        std::filesystem::temp_directory_path() /
        ("temporal_median_peak_rescue_test_" + unique);
    std::filesystem::create_directories(sequenceDirectory);
    for (int frame = 0; frame < 5; ++frame)
    {
        const auto path = sequenceDirectory /
            ("image00" + std::to_string(frame) + ".tif");
        expect(cv::imwritemulti(path.string(), makeFrame(frame)),
               "synthetic neighboring TIFF writes successfully");
    }
    config.halfWindow = 3;
    config.minFrames = 4;
    const auto firstResult = TemporalMedianPeakRescue::analyzeNeighboringFrames(
        sequenceDirectory / "image000.tif", frames.front(), existing,
        4.0, bounds, config);
    expect(firstResult.sequenceFrameCount == 4 && firstResult.targetFrameIndex == 0,
           "first numeric frame uses forward neighbors without padding");
    const auto lastResult = TemporalMedianPeakRescue::analyzeNeighboringFrames(
        sequenceDirectory / "image004.tif", frames[4], existing,
        4.0, bounds, config);
    expect(lastResult.sequenceFrameCount == 4 && lastResult.targetFrameIndex == 3,
           "last numeric frame uses backward neighbors without padding");

    std::filesystem::remove(sequenceDirectory / "image001.tif");
    std::filesystem::remove(sequenceDirectory / "image003.tif");
    const auto gappedResult = TemporalMedianPeakRescue::analyzeNeighboringFrames(
        sequenceDirectory / "image002.tif", frames[2], existing,
        4.0, bounds, config);
    expect(gappedResult.candidates.empty() && gappedResult.sequenceFrameCount == 0,
           "missing neighbors below minFrames fail closed");
    std::filesystem::remove_all(sequenceDirectory);

    std::cout << "temporal median peak rescue tests passed\n";
    return 0;
}
