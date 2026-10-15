#ifndef IRREGULAR_BODY_RECONCILER_HPP
#define IRREGULAR_BODY_RECONCILER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

// This module deliberately has no CellLumen or OpenCV dependency.  The caller
// provides read-only flat volumes and compact candidate facts, then decides how
// to apply the returned group decisions.  Keeping the decision engine separate
// makes the default-off integration unable to modify a validated legacy result.
namespace IrregularBodyReconciler
{

enum class Choice : std::uint8_t
{
    KeepLegacySeeds = 0,
    UseMergedBody = 1
};

enum Reason : std::uint32_t
{
    ReasonNone = 0,
    ReasonTooFewPrimarySeeds = 1u << 0,
    ReasonTooManyPrimarySeeds = 1u << 1,
    ReasonBoundaryContact = 1u << 2,
    ReasonTooFewSupportVoxels = 1u << 3,
    ReasonPcaDegenerate = 1u << 4,
    ReasonInsufficientElongation = 1u << 5,
    ReasonSeedAxisMismatch = 1u << 6,
    ReasonRawIntensityUnavailable = 1u << 7,
    ReasonWeakBridgeContinuity = 1u << 8,
    ReasonDeepBridgeValley = 1u << 9,
    ReasonMissingMergedCandidate = 1u << 10,
    ReasonDiagnosticOnly = 1u << 11,
    ReasonApplyDisabled = 1u << 12,
    ReasonMergeSupported = 1u << 13,
    ReasonTooManySupportVoxels = 1u << 14,
    ReasonBridgePathUnavailable = 1u << 15,
    ReasonExcessiveBridgeDetour = 1u << 16,
    ReasonSparseConnectedSupport = 1u << 17,
    ReasonTooManyWeakBridges = 1u << 18,
    ReasonLowGroupEvidence = 1u << 19
};

struct Config
{
    // All integration paths should leave this false unless one YAML explicitly
    // opts in.  A disabled call returns immediately without scanning volumes.
    bool enabled = false;
    // Diagnostic mode reports a recommendation but always keeps legacy seeds.
    bool diagnosticOnly = true;
    bool apply = false;

    int minPrimarySeeds = 2;
    int maxPrimarySeeds = 16;
    int minSupportVoxels = 20;
    // A giant connected component is more likely to be background or several
    // touching cells.  Refuse local path allocation above this explicit cap.
    int maxSupportVoxelsForPath = 250000;
    bool rejectBoundaryContact = true;

    // Elongation is sqrt(largest covariance eigenvalue / middle eigenvalue).
    double minMergedElongation = 1.8;
    double minSeedAxisAlignment = 0.80;
    double minPcaVariance = 1.0e-6;

    // The minimum support tree connects primary seeds through acquired body
    // voxels. Intensities are background corrected with candidate backgrounds.
    double bridgeSampleStepPhysical = 1.0;
    int minBridgeInteriorSamples = 3;
    double bridgeSampleThresholdFraction = 0.30;
    double minBridgeContinuity = 0.70;
    double minBridgeValleyRatio = 0.25;
    // The path follows measured connected support instead of a straight line.
    // A very long detour is evidence of an accidental bridge, not one body.
    double maxBridgePathDetourRatio = 3.0;

    // V3 is an independent opt-in decision policy.  When false, every V2
    // hard PCA, minimum-edge and detour decision above remains byte-for-byte
    // compatible.  V3 keeps global PCA only as a diagnostic and instead
    // combines lower-tail path evidence across a local support tree.  One weak
    // branch may be tolerated in a multi-edge tree, but disconnected paths and
    // absent raw evidence are still hard vetoes.
    bool softEvidenceV3Enabled = false;
    // Used for both the lower signal tail and the group edge distribution.
    // Values are clamped into [0, 0.5] by the evaluator.
    double softEvidenceQuantile = 0.20;
    double softEvidenceMaxWeakBridgeFraction = 0.50;
    // Long uninterrupted dim gaps are more suspicious than scattered dim
    // voxels with the same overall continuity.
    double softEvidenceMaxWeakRunFraction = 0.40;
    // Support voxels divided by local tree length is a scale-continuous body
    // density measure and does not penalize a curved or branched bounding box.
    double softEvidenceMinSupportVoxelsPerTreeLength = 2.0;
    // Bounding-box occupancy is blended in gradually as a group accumulates
    // more independent seeds. Two-peak long cells are unaffected; complex
    // sparse many-peak groups receive an uncertainty penalty rather than a
    // new binary shape gate.
    double softEvidenceMinBoundingBoxOccupancy = 0.25;
    // Aggregate target after continuity, robust valley, local detour, support
    // density, weak-run and strong-edge coverage are fused.
    double softEvidenceMinGroupScore = 0.62;

    // V4 is another independent opt-in layered on V3.  It replaces fragile
    // candidate-mean bridge normalization with endpoint evidence measured on
    // the actual support path, budgets an unavailable edge instead of
    // rejecting an otherwise well-measured many-branch body, and turns image
    // boundary contact into a score penalty.  False preserves every V2/V3
    // branch and its decisions exactly.
    bool adaptiveEvidenceV4Enabled = false;
    // Maximum score penalty for cropped support.  The actual penalty scales
    // continuously with the fraction of support lying on acquisition faces.
    double adaptiveEvidenceBoundaryPenalty = 0.08;
    // A low-seed near-round support can equally describe one multi-peak cell or
    // several touching round cells.  This weight lowers confidence smoothly;
    // increasing branch complexity removes the penalty without reviving V2's
    // global-PCA hard gate.
    double adaptiveEvidenceShapeAmbiguityWeight = 0.24;
    // Many peaks stacked mainly along the sparsely sampled acquisition axis
    // are more likely to contain several cells than an equally complex lateral
    // branch.  This continuous uncertainty leaves long XY bodies untouched.
    double adaptiveEvidenceAxialCrowdingWeight = 0.28;
};

struct CandidateView
{
    int splitLabel = 0;
    int sourceSeedLabel = 0;
    int mergedLabel = 0;
    bool primary = false;
    double sourceVoxelFraction = 0.0;

    // X/Y use raw pixel coordinates.  Z is already in the same scaled physical
    // coordinates used by Cell Lumen centers and radii.
    double centerX = 0.0;
    double centerY = 0.0;
    double centerZScaled = 0.0;
    int voxelCount = 0;
    double meanIntensity = 0.0;
    double localBackground = 0.0;
};

struct InputView
{
    int zSlices = 0;
    int rows = 0;
    int cols = 0;
    double zScale = 1.0;

    // All label volumes use ((z * rows) + y) * cols + x ordering.  The callback
    // lets Cell Lumen read its existing cv::Mat stack without allocating a
    // second full-frame float volume.  rawIntensity remains available for the
    // pure unit tests and compact callers.  When neither source is provided,
    // a merge is conservatively rejected because its bright bridge is unproven.
    const std::vector<int> *splitLabels = nullptr;
    const std::vector<int> *mergedLabels = nullptr;
    const std::vector<float> *rawIntensity = nullptr;
    std::function<float(int z, int y, int x)> rawIntensityAt;
    const std::vector<CandidateView> *splitCandidates = nullptr;
    const std::vector<CandidateView> *mergedCandidates = nullptr;
};

struct GroupMetrics
{
    int primarySeedCount = 0;
    std::size_t supportVoxelCount = 0;
    bool touchesBoundary = false;

    // Covariance order: XX, YY, ZZ, XY, XZ, YZ.  Cross terms are retained so a
    // diagonal or tilted long body is not reduced to an axis-aligned ellipsoid.
    std::array<double, 6> covariance{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    std::array<double, 3> eigenvalues{{0.0, 0.0, 0.0}};
    std::array<double, 3> principalAxis{{1.0, 0.0, 0.0}};
    double elongation = 0.0;

    // Candidate peaks are connected by a minimum tree whose edges follow the
    // actual merged-label support.  This works for curved and mildly branched
    // cells without assuming that all peaks lie on one straight PCA line.
    double minSeedAxisAlignment = 0.0;
    double meanSeedAxisAlignment = 0.0;
    double minBridgeContinuity = 0.0;
    double minBridgeValleyRatio = 0.0;
    double maxBridgePathDetourRatio = 0.0;
    int evaluatedBridges = 0;

    // V3 group evidence.  Quantiles replace the V2 all-edges-must-pass rule;
    // V2 callers may ignore these fields and retain the legacy metrics above.
    double bridgeContinuityQuantile = 0.0;
    double bridgeValleyQuantile = 0.0;
    double bridgeDetourQuantile = 0.0;
    double bridgeWeakRunQuantile = 0.0;
    int selectedBridges = 0;
    int weakBridges = 0;
    int unavailableBridges = 0;
    int catastrophicBridges = 0;
    int adaptiveReferenceBridges = 0;
    int adaptiveCrossSectionBridges = 0;
    int adaptiveCrossSectionWeakBridges = 0;
    int adaptiveCrossSectionCatastrophicBridges = 0;
    double weakBridgeFraction = 0.0;
    double measuredBridgeFraction = 0.0;
    // V4 measures the connected bright/support area in small planes normal to
    // each selected tree edge.  The reference is the smaller of the two local
    // endpoint bodies, so a naturally thin tadpole tail is not compared with
    // its large head.  A short accidental neck between two broad cells still
    // receives a low lower-tail ratio.
    double bridgeCrossSectionLowerTailQuantile = 0.0;
    double bridgeCrossSectionNarrowRunQuantile = 0.0;
    double totalTreePathLength = 0.0;
    double supportVoxelsPerTreeLength = 0.0;
    double boundingBoxOccupancy = 0.0;
    double supportDensityScore = 0.0;
    int localShellSamples = 0;
    double localShellBackground = 0.0;
    double shapeAmbiguityScore = 1.0;
    double axialSamplingConfidence = 1.0;
    double boundaryContactFraction = 0.0;
    double boundaryEvidenceMultiplier = 1.0;
    double groupEvidenceScore = 0.0;

    // Center coordinates use the same X/Y/scaled-Z convention as candidates.
    // Brightness mass naturally moves a tadpole body toward its large head;
    // for a uniformly bright long body it converges to the geometric center.
    std::array<double, 3> geometricCenter{{0.0, 0.0, 0.0}};
    std::array<double, 3> intensityMassCenter{{0.0, 0.0, 0.0}};
    double positiveIntensityMass = 0.0;
    bool intensityMassCenterValid = false;
};

struct GroupDecision
{
    int mergedLabel = 0;
    Choice recommendedChoice = Choice::KeepLegacySeeds;
    Choice appliedChoice = Choice::KeepLegacySeeds;
    std::uint32_t reasonBits = ReasonNone;
    GroupMetrics metrics;
};

struct Result
{
    std::vector<GroupDecision> groups;
    int recommendedMergedGroups = 0;
    int appliedMergedGroups = 0;
};

Result evaluate(const InputView &input, const Config &config);

inline bool hasReason(const GroupDecision &decision, Reason reason)
{
    return (decision.reasonBits & static_cast<std::uint32_t>(reason)) != 0;
}

} // namespace IrregularBodyReconciler

#endif
