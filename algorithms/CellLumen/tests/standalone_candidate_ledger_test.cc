#include "StandaloneCandidateLedger.hpp"

#include <cmath>
#include <iostream>
#include <opencv2/imgproc.hpp>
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

void addGaussian(std::vector<cv::Mat> &volume,
                 double cx,
                 double cy,
                 double cz,
                 double sx,
                 double sy,
                 double sz,
                 double amplitude)
{
    for (int z = 0; z < static_cast<int>(volume.size()); ++z)
    {
        for (int y = 0; y < volume.front().rows; ++y)
        {
            float *row = volume[static_cast<std::size_t>(z)].ptr<float>(y);
            for (int x = 0; x < volume.front().cols; ++x)
            {
                const double exponent =
                    (x - cx) * (x - cx) / (2.0 * sx * sx) +
                    (y - cy) * (y - cy) / (2.0 * sy * sy) +
                    (z - cz) * (z - cz) / (2.0 * sz * sz);
                row[x] += static_cast<float>(amplitude * std::exp(-exponent));
            }
        }
    }
}

bool hasReadyNear(const StandaloneCandidateLedgerResult &result,
                  double x,
                  double y,
                  double z,
                  double zScaling,
                  double limit)
{
    for (const auto &entry : result.entries)
    {
        if (!entry.supplementalReady) continue;
        const double dx = entry.centroidX - x;
        const double dy = entry.centroidY - y;
        const double dz = (entry.centroidZRaw - z) * zScaling;
        if (std::sqrt(dx * dx + dy * dy + dz * dz) <= limit) return true;
    }
    return false;
}

} // namespace

int main()
{
    std::vector<cv::Mat> volume(7, cv::Mat(96, 128, CV_32F, cv::Scalar(500.0)));
    cv::RNG rng(31);
    for (cv::Mat &slice : volume)
    {
        cv::Mat noise(slice.size(), CV_32F);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, 7.0);
        slice += noise;
        // A spatial pedestal imitates the Original data without requiring a
        // TIFF fixture or dataset-specific threshold.
        for (int y = 0; y < slice.rows; ++y)
        {
            float *row = slice.ptr<float>(y);
            for (int x = 0; x < slice.cols; ++x)
            {
                row[x] += static_cast<float>(0.65 * x + 0.25 * y);
            }
        }
    }
    addGaussian(volume, 28.0, 30.0, 3.0, 1.0, 1.1, 0.45, 220.0);
    addGaussian(volume, 88.0, 63.0, 3.0, 6.0, 1.5, 0.6, 150.0);

    StandaloneCandidateLedgerConfig disabled;
    const auto disabledResult = StandaloneCandidateLedger::analyzeVolume(
        volume, {}, 4.0, disabled);
    expect(disabledResult.entries.empty(), "ledger defaults off with no work");

    StandaloneCandidateLedgerConfig config;
    config.enabled = true;
    config.peakPercentile = 98.5;
    config.minDogProminence = 1.5;
    config.minLocalSnr = 2.0;
    config.sparseFallbackEnabled = false;
    config.readyDogProminence = 1.5;
    config.readyLocalSnr = 2.0;
    config.minPersistentScales = 1;
    config.minSupportVoxels = 2;
    config.minSupportPhysicalSpan = 0.0;
    config.maxLedgerCandidates = 512;
    const auto result = StandaloneCandidateLedger::analyzeVolume(
        volume, {}, 4.0, config);
    expect(hasReadyNear(result, 28.0, 30.0, 3.0, 4.0, 4.0),
           "multiscale ledger recovers tiny weak body");
    expect(hasReadyNear(result, 88.0, 63.0, 3.0, 4.0, 7.0),
           "connected support centroid represents elongated body");

    const std::vector<StandaloneCandidateLedgerExistingCell> existing = {
        {28.0, 30.0, 3.0, 4.0, 3.0, 2.0}
    };
    const auto withExisting = StandaloneCandidateLedger::analyzeVolume(
        volume, existing, 4.0, config);
    bool tinyMarkedExisting = false;
    for (const auto &entry : withExisting.entries)
    {
        const double distance = std::hypot(entry.centroidX - 28.0,
                                           entry.centroidY - 30.0);
        if (distance < 4.0 && entry.representedByExisting &&
            !entry.supplementalReady)
        {
            tinyMarkedExisting = true;
        }
    }
    expect(tinyMarkedExisting,
           "existing center suppresses duplicate without deleting anything");
    expect(hasReadyNear(withExisting, 88.0, 63.0, 3.0, 4.0, 7.0),
           "unrepresented elongated body remains supplemental");

    // A real clipped body may touch a lateral acquisition edge. Boundary
    // contact must be recorded, not silently rejected.
    addGaussian(volume, 126.0, 48.0, 3.0, 2.0, 3.0, 0.6, 230.0);
    const auto boundary = StandaloneCandidateLedger::analyzeVolume(
        volume, {}, 4.0, config);
    bool boundaryReady = false;
    for (const auto &entry : boundary.entries)
    {
        if (entry.centroidX > 122.0 && entry.supportTouchesBoundary &&
            entry.supplementalReady)
        {
            boundaryReady = true;
        }
    }
    expect(boundaryReady, "lateral boundary support stays eligible");

    std::ostringstream log;
    std::ostringstream warnings;
    StandaloneCandidateLedger::observeAndWrite(
        "/definitely/not/read.tif", "/private/tmp", {}, 4.0, disabled,
        log, warnings);
    expect(log.str().empty() && warnings.str().empty(),
           "default off performs no IO and no logging");

    if (failures != 0) return 1;
    std::cout << "standalone candidate ledger tests passed\n";
    return 0;
}
