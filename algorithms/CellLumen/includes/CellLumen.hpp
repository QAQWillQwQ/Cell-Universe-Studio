#ifndef CELL_LUMEN_HPP
#define CELL_LUMEN_HPP

#include "ConfigTypes.hpp"
#include "Ellipsoid.hpp"
#include "EmbryoBrightTracker.hpp"
#include "Frame.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class CellLumen
{
public:
    struct IrregularSupportRun
    {
        int z = 0;
        int y = 0;
        int x0 = 0;
        int x1 = -1;
    };

    struct IrregularSupportMask
    {
        int schemaVersion = 1;
        int zSlices = 0;
        int rows = 0;
        int cols = 0;
        int mergedLabel = 0;
        int voxelCount = 0;
        std::vector<IrregularSupportRun> runs;
    };

    struct DetectedCell
    {
        std::string name;
        cv::Point3f centerScaled;
        float zForCsv = 0.0f;
        float majorRadius = 0.0f;
        float bRadius = 0.0f;
        float minorRadius = 0.0f;
        // These angles describe the fitted ellipsoid in the same physical
        // coordinate space as the three radii. They remain exactly zero unless
        // the default-off stable-support PCA path proves a repeatable 3D basis.
        // Centers and cell counts are never derived from these values.
        float thetaX = 0.0f;
        float thetaY = 0.0f;
        float thetaZ = 0.0f;
        int voxelCount = 0;
        float meanIntensity = 0.0f;
        int shellVoxelCount = 0;
        float top10Intensity = 0.0f;
        float shellMeanIntensity = 0.0f;
        float meanMinusShell = 0.0f;
        float top10MinusShell = 0.0f;
        // These bookkeeping fields are internal only. They let final cleanup
        // distinguish a measured image ellipsoid from a legacy fallback and
        // preserve the two members of an image-proven reanchored peak pair.
        bool finalImageShapeFitted = false;
        int distinctPeakPairId = -1;
        // This identity comes from the strict close-rescue saddle test. It is
        // separate because the later reanchor scan deliberately rebuilds its
        // own pair tags before final cleanup.
        int verifiedRescuePairId = -1;
        bool verifiedPeakAnchorValid = false;
        cv::Point3f verifiedPeakAnchorScaled{};
        // The two pre-anchor centroids retain the detector's coarse separation
        // direction even when both were pulled toward the same connected body.
        // A later default-off valley-axis search can use that direction only as
        // a search cone; it never treats the coarse centroids as final output.
        bool verifiedPreAnchorCenterValid = false;
        cv::Point3f verifiedPreAnchorCenterScaled{};
        // A connected-body pass can already prove that two close candidates
        // belong to separate image peaks with a real valley, either from the
        // broad local contrast test or from independently owned component
        // peaks. Keep every such pair identifier so a later ellipsoid cleanup
        // can reuse that exact image decision instead of losing it after
        // centers or radii change.
        // The identifiers affect no output unless the corresponding default
        // off YAML protection is explicitly enabled.
        std::vector<int> connectedBodyDistinctPeakPairIds;
        // Optional exact image support from an applied irregular watershed
        // merge. Shared immutable RLE keeps normal DetectedCell copies cheap;
        // every legacy path leaves this null and remains byte-compatible at
        // the CSV/output boundary.
        std::shared_ptr<const IrregularSupportMask> irregularSupportMask;
        EmbryoBrightTracker::Comp3DStat component{};
    };

    struct ShadowExportSummary
    {
        fs::path artifactDirectory;
        int zSlices = 0;
        int rows = 0;
        int cols = 0;
        int splitCandidates = 0;
        int primarySplitCandidates = 0;
        int mergedCandidates = 0;
        int ambiguousGroups = 0;
        size_t foregroundVoxels = 0;
    };

    CellLumen(BaseConfig config, const fs::path &outputDir);

    std::vector<DetectedCell> detectCellsForFrame(const fs::path &imageFile,
                                                  bool printCellDetails = false,
                                                  bool exportFineShape = true,
                                                  bool allowNeuralController = true);

    std::vector<DetectedCell> buildInitialCsvForFrame(const fs::path &imageFile,
                                                      const fs::path &csvOutputPath);

    // Export-only shadow path for Ultrack integration. It does not mutate the
    // legacy Cell Lumen result or the main Cell Universe tracking path.
    ShadowExportSummary exportUltrackShadowArtifactsForFrame(const fs::path &imageFile);

private:
    struct SeededWatershedArtifacts
    {
        int zSlices = 0;
        int rows = 0;
        int cols = 0;
        float seedThreshold = 0.0f;
        float maskThreshold = 0.0f;
        std::vector<int> splitLabels;
        std::vector<int> mergedLabels;
        std::vector<DetectedCell> splitCells;
        std::vector<DetectedCell> mergedCells;
        // Dense split label -> original seeded-watershed label. Index zero is background.
        std::vector<int> splitSourceSeedLabels;
        // Exactly one largest connected component is primary for each source seed.
        std::vector<std::uint8_t> splitIsPrimary;
        std::vector<float> splitSourceVoxelFractions;
        // Dense split label -> dense merged label. Index zero is background.
        std::vector<int> splitToMerged;
        // Qualified per-seed candidates before biological priors.  The
        // irregular-body reconciler uses this compact mapping to replace only
        // the primary seeds belonging to one proven connected body.  Keeping
        // the original seed labels avoids a second watershed pass and lets an
        // ambiguous group fall back to the exact legacy candidate set.
        std::vector<DetectedCell> seedCellsBeforePriors;
        std::vector<int> seedLabelsBeforePriors;
    };

    struct DatasetProfile
    {
        std::string label = "default";
        float effectiveZScaling = 1.0f;
        int minHighSeedVoxels = 8;
        float seedMergeDistance = 8.0f;
        float seedSplitSeparation = 10.0f;
        float dedupDistance = 8.0f;
    };

    struct ClusterDensityShape
    {
        cv::Point3f centroidScaled{};
        float radiusX = 0.0f;
        float radiusY = 0.0f;
        float radiusZ = 0.0f;
        int supportVoxels = 0;
        float threshold = 0.0f;
        float memberSpan = 0.0f;
        float valleyRatio = 1.0f;
        float valleySupportRatio = 1.0f;
        float valleyDrop = 0.0f;
        bool twoLobeGuard = false;
    };

    BaseConfig config;
    fs::path outputDir;
    EmbryoBrightTracker tracker;
    DatasetProfile activeProfile;
    fs::path neuralControllerCsv;
    bool applyNeuralController(const fs::path &imageFile,
                               const std::vector<cv::Mat> &rawVolume,
                               std::vector<DetectedCell> &cells);


    static float clampf(float value, float lo, float hi);
    static std::string toLowerCopy(std::string value);
    static std::string extractFrameFolderName(const fs::path &imageFile);
    static std::string makeCellName(const std::string &frameStem, int index);

    DatasetProfile inferDatasetProfile(const fs::path &imageFile) const;
    float effectiveZScaling() const;
    float estimateBackgroundValue(const std::vector<cv::Mat> &volume) const;
    int computeMinComponentVoxels() const;
    std::vector<DetectedCell> detectCellsInVolume(const std::vector<cv::Mat> &volume,
                                                  const std::string &frameStem,
                                                  const fs::path &imageFile);
    std::vector<DetectedCell> detectCellsAtPercentile(const std::vector<cv::Mat> &volume,
                                                      const std::string &frameStem,
                                                      float percentileHigh) const;
    std::vector<DetectedCell> detectCellsBySeededWatershed(
        const std::vector<cv::Mat> &volume,
        const std::string &frameStem,
        SeededWatershedArtifacts *artifacts = nullptr) const;
    std::vector<DetectedCell> reconcileIrregularWatershedBodies(
        const std::vector<cv::Mat> &volume,
        const std::string &frameStem,
        const std::vector<DetectedCell> &legacyCells,
        const SeededWatershedArtifacts &artifacts) const;
    std::vector<cv::Mat> buildLocalContrastVolume(
        const std::vector<cv::Mat> &volume,
        float *normalizerOut = nullptr,
        bool *cropContextAppliedOut = nullptr) const;
    // This contrast stack is built only when a merge-protection switch is
    // enabled. Keeping it separate from seeded-watershed contrast avoids any
    // numerical or runtime change for existing default-off dataset configs.
    std::vector<cv::Mat> buildFinalMergeGuardContrastVolume(
        const std::vector<cv::Mat> &volume,
        bool keepUnclipped = false) const;
    bool shouldPreserveDistinctPeakPair(
        const std::vector<cv::Mat> &contrast,
        const DetectedCell &lhs,
        const DetectedCell &rhs,
        cv::Point3f *leftPeakRaw = nullptr,
        cv::Point3f *rightPeakRaw = nullptr,
        float *peakSeparationOut = nullptr,
        float *peakBalanceOut = nullptr,
        float *valleyRatioOut = nullptr,
        float *valleyDropOut = nullptr) const;
    DetectedCell makeDetectedCellFromComponent(const EmbryoBrightTracker::Comp3DStat &component) const;
    void estimateAdaptiveRadii(const EmbryoBrightTracker::Comp3DStat &component,
                               float &majorRadius,
                               float &bRadius,
                               float &minorRadius) const;
    std::optional<DetectedCell> detectLocalSeededCell(const std::vector<cv::Mat> &volume,
                                                      const EmbryoBrightTracker::Comp3DStat &seedComponent,
                                                      float thresholdLow) const;
    std::vector<EmbryoBrightTracker::Comp3DStat> extractLocalMaximumSeeds(
        const std::vector<cv::Mat> &volume,
        float thresholdHigh,
        const std::vector<EmbryoBrightTracker::Comp3DStat> &componentSeeds) const;
    std::vector<EmbryoBrightTracker::Comp3DStat> collapseNearbySeeds(
        const std::vector<EmbryoBrightTracker::Comp3DStat> &seeds,
        float mergeDistance) const;
    bool shouldSplitCoarseComponent(const DetectedCell &coarseCell,
                                    const std::vector<EmbryoBrightTracker::Comp3DStat> &containedSeeds) const;
    std::vector<DetectedCell> pruneLikelySatelliteCells(const std::vector<DetectedCell> &cells) const;
    void annotateSignalStats(const std::vector<cv::Mat> &volume,
                             DetectedCell &cell) const;
    std::vector<DetectedCell> applyBiologicalPriors(const std::vector<DetectedCell> &cells,
                                                    const std::vector<cv::Mat> &volume,
                                                    const std::string &stage) const;
    std::vector<DetectedCell> filterWeakSatelliteCells(const std::vector<cv::Mat> &volume,
                                                       const std::vector<DetectedCell> &cells) const;
    void refineCentersByZColumn(const std::vector<cv::Mat> &volume,
                                std::vector<DetectedCell> &cells) const;
    void reanchorCentersByDistinctPeaks(const std::vector<cv::Mat> &volume,
                                        std::vector<DetectedCell> &cells) const;
    std::vector<DetectedCell> splitCellsByLocalZPeaks(const std::vector<cv::Mat> &volume,
                                                      const std::vector<DetectedCell> &cells,
                                                      const std::string &frameStem) const;
    std::vector<DetectedCell> addZProfileRescueCandidates(const std::vector<cv::Mat> &volume,
                                                          const std::vector<DetectedCell> &cells,
                                                          const std::string &frameStem) const;
    std::vector<DetectedCell> rescueBrightPairMidpoints(const std::vector<cv::Mat> &volume,
                                                        const std::vector<DetectedCell> &cells,
                                                        const std::string &frameStem) const;
    std::vector<DetectedCell> addClusterCentroidRecallCandidates(const std::vector<cv::Mat> &volume,
                                                                 const std::vector<DetectedCell> &cells,
                                                                 const std::string &frameStem) const;
    float computeInitialPriorClusterLinkDistance(float fallbackDistance) const;
    float computeImageAdaptiveClusterDistance(
        const std::vector<DetectedCell> &cells,
        float fallbackDistance,
        float minDistance,
        float maxDistance,
        float radiusScale,
        float nearestNeighborScale,
        const char *mode) const;
    float computeAdaptiveFinalClusterDistance(
        const std::vector<DetectedCell> &cells,
        float fallbackDistance) const;
    std::optional<ClusterDensityShape> measureClusterDensityShape(
        const std::vector<cv::Mat> &volume,
        const std::vector<DetectedCell> &cells,
        const std::vector<int> &members) const;
    void exportFineShapeMasks(const fs::path &imageFile,
                              const std::vector<cv::Mat> &volume,
                              const std::vector<DetectedCell> &cells) const;
    std::vector<DetectedCell> collapseClusteredCandidates(const std::vector<cv::Mat> &volume,
                                                          const std::vector<DetectedCell> &cells,
                                                          const std::string &frameStem) const;
    std::vector<DetectedCell> filterDominatedDuplicateCandidates(const std::vector<cv::Mat> &volume,
                                                                 const std::vector<DetectedCell> &cells,
                                                                 const std::string &frameStem) const;
    std::vector<DetectedCell> filterLowDensityArtifacts(const std::vector<DetectedCell> &cells,
                                                        const std::string &frameStem) const;
    std::vector<DetectedCell> filterFinalOutputCenterRange(
        const std::vector<DetectedCell> &cells,
        const std::string &frameStem) const;
    std::vector<DetectedCell> mergeFinalAxialDuplicateCandidates(
        const std::vector<cv::Mat> &volume,
        const std::vector<DetectedCell> &cells,
        const std::string &frameStem) const;
    std::vector<DetectedCell> addFinalFinePeakRescueCandidates(
        const std::vector<cv::Mat> &volume,
        const std::vector<DetectedCell> &cells,
        const std::string &frameStem) const;
    void refineFinalCellShapesFromImage(const std::vector<cv::Mat> &volume,
                                        std::vector<DetectedCell> &cells,
                                        bool onlyUnfittedCells = false,
                                        bool forceLegacyMode = false) const;
    std::vector<DetectedCell> mergeFinalConnectedImageBodies(
        const std::vector<cv::Mat> &volume,
        const std::vector<DetectedCell> &cells,
        const std::string &frameStem) const;
    std::vector<DetectedCell> filterMutuallyContainedEllipsoidDuplicates(
        const std::vector<cv::Mat> &volume,
        const std::vector<DetectedCell> &cells,
        const std::string &frameStem) const;
    std::vector<DetectedCell> mergeLikelySameCellFragments(const std::vector<DetectedCell> &cells,
                                                           const std::vector<cv::Mat> &volume,
                                                           float thresholdLow,
                                                           float thresholdHigh) const;
    float scoreCandidateCells(const std::vector<DetectedCell> &cells,
                              int &totalVoxels,
                              int &clampedMinorCount,
                              int &verySmallCount,
                              int &veryLargeCount,
                              int &nearDuplicatePairs,
                              int &flattenedCount,
                              int &tinyFragmentCount) const;
    bool componentContainsBrightSeed(const EmbryoBrightTracker::Comp3DStat &component,
                                     const std::vector<EmbryoBrightTracker::Comp3DStat> &highComponents) const;
    std::vector<Ellipsoid> makeEllipsoids(const std::vector<DetectedCell> &cells) const;
    void saveInitialCsv(const fs::path &csvOutputPath,
                        const std::string &frameFileName,
                        const std::vector<DetectedCell> &cells) const;
    void saveFrameOutputs(const fs::path &imageFile,
                          const std::vector<cv::Mat> &realFrame,
                          const std::vector<DetectedCell> &cells) const;
};

#endif
