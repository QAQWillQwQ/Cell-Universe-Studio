#ifndef TEMPORAL_MEDIAN_PEAK_RESCUE_HPP
#define TEMPORAL_MEDIAN_PEAK_RESCUE_HPP

#include <filesystem>
#include <opencv2/core.hpp>
#include <vector>

struct TemporalMedianPeakRescueConfig
{
    bool enabled = false;
    int halfWindow = 3;
    int minFrames = 4;
    double normalizeLowPercentile = 20.0;
    double normalizeHighPercentile = 99.9;
    double signalSigmaXy = 2.5;
    double signalSigmaZ = 0.8;
    double backgroundSigmaXy = 9.0;
    double backgroundSigmaZ = 2.5;
    int localMaxRadiusXy = 4;
    int localMaxRadiusZ = 1;
    int boundaryMargin = 0;
    double minExistingDistance = 12.0;
    int maxAdded = 100;
    double coarseSignalSigmaXy = 4.0;
    double coarseSignalSigmaZ = 1.0;
    double coarseBackgroundSigmaXy = 12.0;
    double coarseBackgroundSigmaZ = 3.0;
    int coarseMaxAdded = 10;
    bool evidenceFilterEnabled = false;
    double crossScaleMaxDistance = 18.0;
    double temporalRankFraction = 0.03;
    double minPersistentFrameFraction = 0.70;
    double existingOwnershipDistance = 18.0;
    double candidateCompetitionDistance = 24.0;
    double supportThresholdFraction = 0.35;
    double adaptiveScoreMadMultiplier = 2.5;
    int adaptiveScoreMinPool = 8;
    bool auditCandidateLedger = false;
    bool adaptiveOwnershipBySupportRadius = false;
    double adaptiveOwnershipRadiusFraction = 0.40;
    bool supportMassRelocalization = false;
    double supplementalDistanceMadMultiplier = -1.0;
    double supplementalSupportDensityMadMultiplier = -1.0;
    double fineOnlySnrMadMultiplier = -1.0;
    double targetTrackScoreMadMultiplier = -1.0;
    // Negative keeps the historical support-span behavior.  An enabled
    // quantile rejects truncated, thin-depth components using this frame's
    // candidate distribution instead of a dataset-specific voxel threshold.
    double minSupportSpanQuantile = -1.0;
    // Fine peaks without a coarse-median anchor can still be a real transient
    // body.  This opt-in route publishes only the natural upper response
    // cluster separated by a robust gap; it never uses a fixed top count.
    bool fineOnlyResponseGapEnabled = false;
    // A persistent peak that shares XY support with an existing body but has
    // a distinct Z lobe is a center-refinement observation, not another cell.
    // This remains default off and returns corrections separately from added
    // candidates so callers can preserve cell count and identity.
    bool ownedZCorrectionEnabled = false;
};

struct TemporalMedianPeakRescueBounds
{
    int minX = 0;
    int maxX = -1;
    int minY = 0;
    int maxY = -1;
};

struct TemporalMedianPeakExistingCenter
{
    double x = 0.0;
    double y = 0.0;
    double zRaw = 0.0;
    // Optional image-fit extent in physical pixels. Zero preserves the
    // center-only exclusion used by older callers.
    double supportRadius = 0.0;
};

struct TemporalMedianPeakCandidate
{
    double x = 0.0;
    double y = 0.0;
    double zRaw = 0.0;
    double score = 0.0;
    double broadScore = 0.0;
    double targetScore = 0.0;
    double positiveFrameFraction = 0.0;
    double peakFrameFraction = 0.0;
    double temporalMadRatio = 0.0;
    double localPositiveFraction = 0.0;
    double trajectoryResidual = 0.0;
    double trajectorySpan = 0.0;
    double trajectoryEfficiency = 0.0;
    double crossScaleDistance = 0.0;
    double medianCoarseRankFraction = 1.0;
    double persistentCoarseFrameFraction = 0.0;
    double targetCoarseRankFraction = 1.0;
    double targetFrameX = -1.0;
    double targetFrameY = -1.0;
    double targetFrameZRaw = -1.0;
    double projectedTargetX = -1.0;
    double projectedTargetY = -1.0;
    double projectedTargetZRaw = -1.0;
    double coarseTrajectoryResidual = 0.0;
    double coarseTrajectoryEfficiency = 0.0;
    int coarseTrajectoryFrameCount = 0;
    double linkedTargetX = -1.0;
    double linkedTargetY = -1.0;
    double linkedTargetZRaw = -1.0;
    double linkedTrajectoryResidual = 0.0;
    double linkedTrajectoryEfficiency = 0.0;
    int linkedTrajectoryFrameCount = 0;
    double rawRobustSnr = 0.0;
    int supportVoxelCount = 0;
    double supportPhysicalSpan = 0.0;
    double supportBoundingBoxDensity = 0.0;
    double supportMassCentroidX = -1.0;
    double supportMassCentroidY = -1.0;
    double supportMassCentroidZRaw = -1.0;
    double nearestExistingDistance = 0.0;
    double boundaryDistance = 0.0;
    double evidenceScore = 0.0;
    // 0=published, 1=owned, 2=no fine-scale agreement,
    // 3=temporal persistence, 4=invalid local support,
    // 5=adaptive evidence stop, 6=candidate competition,
    // 7=fine-only temporal candidate without a coarse median anchor,
    // 8=short support-span outlier.
    int evidenceDisposition = -1;
    int evidenceAuditIndex = -1;
    bool coarseScale = false;
};

struct TemporalMedianPeakCenterCorrection
{
    std::size_t existingIndex = 0;
    double zRaw = 0.0;
    double evidenceScore = 0.0;
};

struct TemporalMedianPeakRescueResult
{
    int sequenceFrameCount = 0;
    int targetFrameIndex = -1;
    int fineLocalMaximumCount = 0;
    int coarseLocalMaximumCount = 0;
    int evidenceEligibleCount = 0;
    int evidenceRejectedOwnedCount = 0;
    int evidenceRejectedPersistenceCount = 0;
    int evidenceRejectedCrossScaleCount = 0;
    int evidenceRejectedAdaptiveCount = 0;
    int evidenceCompetitionMergedCount = 0;
    double adaptiveEvidenceCutoff = 0.0;
    double evidenceScoreMin = 0.0;
    double evidenceScoreMedian = 0.0;
    double evidenceScoreMax = 0.0;
    double evidenceScoreMad = 0.0;
    double evidenceLargestGap = 0.0;
    int evidenceNaturalClusterSize = 0;
    int evidenceFineOnlyAuditCount = 0;
    int evidenceDistanceSupplementCount = 0;
    double evidenceDistanceSupplementCutoff = 0.0;
    int evidenceSupportSupplementCount = 0;
    double evidenceSupportSupplementCutoff = 0.0;
    int evidenceFineOnlyPublishedCount = 0;
    double evidenceFineOnlySnrCutoff = 0.0;
    int evidenceTargetTrackPublishedCount = 0;
    double evidenceTargetTrackScoreCutoff = 0.0;
    double evidenceSupportSpanCutoff = 0.0;
    int evidenceRejectedShortSpanCount = 0;
    int evidenceFineOnlyResponsePublishedCount = 0;
    double evidenceFineOnlyResponseCutoff = 0.0;
    int evidenceZCorrectionCount = 0;
    std::vector<TemporalMedianPeakCandidate> candidates;
    std::vector<TemporalMedianPeakCenterCorrection> centerCorrections;
    // Diagnostic-only ledger. It is populated only when auditCandidateLedger
    // is explicitly enabled and never participates in candidate selection.
    std::vector<TemporalMedianPeakCandidate> evidenceAuditCandidates;
};

namespace TemporalMedianPeakRescue
{

TemporalMedianPeakRescueResult analyzeVolumes(
    const std::vector<std::vector<cv::Mat>> &rawFrames,
    int targetFrameIndex,
    const std::vector<TemporalMedianPeakExistingCenter> &existingCenters,
    double zScaling,
    const TemporalMedianPeakRescueBounds &bounds,
    const TemporalMedianPeakRescueConfig &config);

TemporalMedianPeakRescueResult analyzeNeighboringFrames(
    const std::filesystem::path &targetImage,
    const std::vector<cv::Mat> &targetRawFrame,
    const std::vector<TemporalMedianPeakExistingCenter> &existingCenters,
    double zScaling,
    const TemporalMedianPeakRescueBounds &bounds,
    const TemporalMedianPeakRescueConfig &config);

} // namespace TemporalMedianPeakRescue

#endif
