#ifndef STANDALONE_CANDIDATE_LEDGER_TYPES_HPP
#define STANDALONE_CANDIDATE_LEDGER_TYPES_HPP

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

// This observer is deliberately unable to alter Cell Lumen output.  It keeps
// raw-image evidence for possible missed bodies in a separate, diagnostic CSV.
struct StandaloneCandidateLedgerConfig
{
    bool enabled = false;
    bool writeCsv = true;
    std::vector<double> sigmaXY = {0.5, 0.8, 1.2, 2.0, 3.5};
    double backgroundSigmaRatio = 3.75;
    double peakPercentile = 99.5;
    // Collection thresholds stay permissive because this file is an evidence
    // ledger, not an automatic add list.  Separate ready thresholds below
    // prevent weak ledger rows from being presented as actionable candidates.
    double minDogProminence = 1.0;
    double minLocalSnr = 1.5;
    // Sparse low-quality frames may not produce enough candidates at the
    // primary frame-wide percentile. Only then widen collection, while the
    // independent ready gates below remain unchanged.
    bool sparseFallbackEnabled = true;
    double sparseFallbackPeakPercentile = 95.0;
    double sparseFallbackMinDogProminence = 0.5;
    double sparseFallbackMinLocalSnr = 0.5;
    int sparseFallbackMinPrimaryCandidates = 1024;
    double readyDogProminence = 3.0;
    double readyLocalSnr = 8.0;
    double supportNoiseMultiplier = 1.25;
    double supportRadiusFactor = 8.0;
    double supportMinRadius = 6.0;
    int minSupportVoxels = 20;
    int maxSupportVoxels = 20000;
    double minSupportPhysicalSpan = 2.0;
    int minPersistentScales = 2;
    double existingCenterDistance = 5.0;
    double crossScaleDistanceFactor = 0.8;
    // Opt in explicitly: zero numeric limits keep their legacy meaning and
    // are not used as a sentinel. These flags bypass only count truncation;
    // image evidence gates, spatial suppression, and clustering still apply.
    bool uncappedPerScale = false;
    bool uncappedFinal = false;
    int maxLocalMaximaPerScale = 2048;
    int maxLedgerCandidates = 2048;
};

struct StandaloneCandidateLedgerExistingCell
{
    double x = 0.0;
    double y = 0.0;
    double zRaw = 0.0;
    double majorRadius = 0.0;
    double middleRadius = 0.0;
    double minorRadius = 0.0;
};

struct StandaloneCandidateLedgerEntry
{
    double seedX = 0.0;
    double seedY = 0.0;
    double seedZRaw = 0.0;
    double centroidX = 0.0;
    double centroidY = 0.0;
    double centroidZRaw = 0.0;
    double bestSigmaXY = 0.0;
    double dogResponse = 0.0;
    double dogProminence = 0.0;
    double localBackground = 0.0;
    double localNoiseSigma = 0.0;
    double localRawSnr = 0.0;
    int persistentScaleCount = 0;
    int supportVoxelCount = 0;
    double supportPhysicalSpan = 0.0;
    double pcaAspect = 0.0;
    double nearestExistingDistance = 0.0;
    bool supportTouchesBoundary = false;
    bool representedByExisting = false;
    bool supplementalReady = false;
    std::string status;
};

struct StandaloneCandidateLedgerResult
{
    int slices = 0;
    int rows = 0;
    int cols = 0;
    int rawLocalMaximumCount = 0;
    int supplementalReadyCount = 0;
    std::vector<StandaloneCandidateLedgerEntry> entries;
};

#endif
