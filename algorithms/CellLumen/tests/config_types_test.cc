#include <gtest/gtest.h>

#include "ConfigTypes.hpp"

TEST(ConfigTypesTest, FlatCellRotationRefineEnabledDefaultsToTrue) {
    const YAML::Node node = YAML::Load(R"(
cellType: ellipsoid
cell:
  x: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  y: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  z: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  aRadius: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  cRadius: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  thetaX: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  thetaY: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  thetaZ: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  minARadius: 1.0
  maxARadius: 10.0
  minCRadius: 1.0
  maxCRadius: 10.0
simulation:
  iterations_per_cell: 1
  background_color: 0.0
  z_scaling: 1.0
  blur_sigma: 0.0
prob: {}
)");

    BaseConfig config;
    config.explodeConfig(node);

    ASSERT_TRUE(config.cell);
    EXPECT_TRUE(config.cell->flatCellRotationRefineEnabled);
}

TEST(ConfigTypesTest, FlatCellRotationRefineEnabledCanBeDisabledFromYaml) {
    const YAML::Node node = YAML::Load(R"(
cellType: ellipsoid
cell:
  x: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  y: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  z: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  aRadius: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  cRadius: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  thetaX: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  thetaY: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  thetaZ: {increase_prob: 0.0, decrease_prob: 0.0, mu: 0.0, sigma: 0.0}
  minARadius: 1.0
  maxARadius: 10.0
  minCRadius: 1.0
  maxCRadius: 10.0
  flatCellRotationRefineEnabled: false
simulation:
  iterations_per_cell: 1
  background_color: 0.0
  z_scaling: 1.0
  blur_sigma: 0.0
prob: {}
)");

    BaseConfig config;
    config.explodeConfig(node);

    ASSERT_TRUE(config.cell);
    EXPECT_FALSE(config.cell->flatCellRotationRefineEnabled);
}

TEST(ConfigTypesTest, LowRescueRefineExclusiveOwnershipIsOptIn) {
    CellLumenConfig defaults;
    EXPECT_FALSE(defaults.seededWatershedLowRescueRefineExclusiveOwnershipEnabled);

    const YAML::Node node = YAML::Load(R"(
seededWatershedLowRescueRefineExclusiveOwnershipEnabled: true
)");
    defaults.explodeConfig(node);
    EXPECT_TRUE(defaults.seededWatershedLowRescueRefineExclusiveOwnershipEnabled);
}

TEST(ConfigTypesTest, SeededWatershedContrastNormalizerQuantileIsOptIn) {
    CellLumenConfig config;
    EXPECT_FLOAT_EQ(config.seededWatershedContrastNormalizerQuantile, 0.995f);
    EXPECT_FALSE(config.seededWatershedCropContextAdaptationEnabled);
    EXPECT_FALSE(config.seededWatershedCropContextMaskDensityRoutingEnabled);

    const YAML::Node node = YAML::Load(R"(
seededWatershedContrastNormalizerQuantile: 0.98
seededWatershedCropContextAdaptationEnabled: true
seededWatershedCropContextNormalizerQuantile: 0.987
seededWatershedCropContextMaskPercentile: 87
seededWatershedCropContextMaskDensityRoutingEnabled: true
seededWatershedCropContextSparseMaskPercentile: 93
seededWatershedCropContextMaskDensityRatioLow: 0.3
seededWatershedCropContextMaskDensityRatioHigh: 0.6
seededWatershedCropContextMinEdgeContinuity: 0.75
)");
    config.explodeConfig(node);
    EXPECT_FLOAT_EQ(config.seededWatershedContrastNormalizerQuantile, 0.98f);
    EXPECT_TRUE(config.seededWatershedCropContextAdaptationEnabled);
    EXPECT_FLOAT_EQ(config.seededWatershedCropContextNormalizerQuantile, 0.987f);
    EXPECT_FLOAT_EQ(config.seededWatershedCropContextMaskPercentile, 87.0f);
    EXPECT_TRUE(config.seededWatershedCropContextMaskDensityRoutingEnabled);
    EXPECT_FLOAT_EQ(config.seededWatershedCropContextSparseMaskPercentile, 93.0f);
    EXPECT_FLOAT_EQ(config.seededWatershedCropContextMaskDensityRatioLow, 0.3f);
    EXPECT_FLOAT_EQ(config.seededWatershedCropContextMaskDensityRatioHigh, 0.6f);
    EXPECT_FLOAT_EQ(config.seededWatershedCropContextMinEdgeContinuity, 0.75f);
}

TEST(ConfigTypesTest, FinalMultiscaleCandidateRescueIsOptIn) {
    CellLumenConfig config;
    EXPECT_FALSE(config.finalMultiscaleCandidateRescueEnabled);
    EXPECT_FALSE(config.finalMultiscaleCandidateRescueRequireCropContext);
    EXPECT_EQ(config.finalMultiscaleCandidateRescueMaxAdded, 1);
    EXPECT_FLOAT_EQ(config.finalMultiscaleCandidateRescueMaxExistingDistance, -1.0f);
    EXPECT_FALSE(config.finalMultiscaleCandidateRescueUseSeedCenter);
    EXPECT_FALSE(config.finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled);
    EXPECT_TRUE(config.finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady);
    EXPECT_EQ(config.finalMultiscaleCandidateRescueMaxAddedPerOwner, 0);

    const YAML::Node node = YAML::Load(R"(
finalMultiscaleCandidateRescueEnabled: true
finalMultiscaleCandidateRescueRequireCropContext: true
finalMultiscaleCandidateRescueMaxAdded: 2
finalMultiscaleCandidateRescueMaxExistingDistance: 14
finalMultiscaleCandidateRescueUseSeedCenter: true
finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled: true
finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady: false
finalMultiscaleCandidateRescueMaxAddedPerOwner: 1
)");
    config.explodeConfig(node);
    EXPECT_TRUE(config.finalMultiscaleCandidateRescueEnabled);
    EXPECT_TRUE(config.finalMultiscaleCandidateRescueRequireCropContext);
    EXPECT_EQ(config.finalMultiscaleCandidateRescueMaxAdded, 2);
    EXPECT_FLOAT_EQ(config.finalMultiscaleCandidateRescueMaxExistingDistance, 14.0f);
    EXPECT_TRUE(config.finalMultiscaleCandidateRescueUseSeedCenter);
    EXPECT_TRUE(config.finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled);
    EXPECT_FALSE(config.finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady);
    EXPECT_EQ(config.finalMultiscaleCandidateRescueMaxAddedPerOwner, 1);
}

TEST(ConfigTypesTest, IrregularBodyAdaptiveEvidenceV4IsOptIn) {
    CellLumenConfig config;
    EXPECT_FALSE(config.irregularBodyReconcileAdaptiveEvidenceV4Enabled);

    const YAML::Node node = YAML::Load(R"(
irregularBodyReconcileAdaptiveEvidenceV4Enabled: true
irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty: 0.07
irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight: 0.30
irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight: 0.27
)");
    config.explodeConfig(node);
    EXPECT_TRUE(config.irregularBodyReconcileAdaptiveEvidenceV4Enabled);
    EXPECT_FLOAT_EQ(config.irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty,
                    0.07f);
    EXPECT_FLOAT_EQ(
        config.irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight,
        0.30f);
    EXPECT_FLOAT_EQ(config.irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight,
                    0.27f);
}
