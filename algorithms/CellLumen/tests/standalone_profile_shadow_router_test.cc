#include "StandaloneProfileShadowRouter.hpp"
#include "ConfigTypes.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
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

StandaloneProfileShadowFeatureRule rule(const std::string &feature,
                                        double minimum,
                                        double maximum,
                                        double weight = 1.0)
{
    StandaloneProfileShadowFeatureRule result;
    result.feature = feature;
    result.minValue = minimum;
    result.maxValue = maximum;
    result.weight = weight;
    return result;
}

} // namespace

int main()
{
    const auto yamlPath = std::filesystem::temp_directory_path() /
        ("cell_lumen_shadow_router_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".yaml");
    {
        std::ofstream yaml(yamlPath);
        yaml << R"(unified_density_profile_yaml:
  default_profile: safe_default
  runtime_density_profile_selection_enabled: false
  standalone_profile_shadow_enabled: true
  standalone_profile_shadow_ambiguity_margin: 0.25
  standalone_profile_shadow_rules:
    - profile: observed_only
      features:
        - {feature: foreground_hollowness, min: 0.2, max: 1.0}
profiles:
  safe_default:
    expanded_config: {sentinel: legacy_config}
)";
    }
    const YAML::Node expanded = CellUniverseConfig::loadConfigYamlNode(
        yamlPath.string());
    std::filesystem::remove(yamlPath);
    expect(expanded["sentinel"].as<std::string>() == "legacy_config",
           "unified loader keeps default expanded config");
    expect(expanded["standalone_profile_shadow_router"]["enabled"].as<bool>(),
           "unified metadata copies explicit shadow switch");
    expect(std::abs(expanded["standalone_profile_shadow_router"]
                        ["ambiguity_margin"].as<double>() - 0.25) < 1.0e-12,
           "unified metadata copies shadow threshold");
    expect(expanded["standalone_profile_shadow_router"]["profiles"].size() == 1,
           "unified metadata copies evidence rules without expanded configs");

    std::vector<cv::Mat> solid(9, cv::Mat::zeros(72, 96, CV_16U));
    for (int z = 0; z < static_cast<int>(solid.size()); ++z)
    {
        const int radius = std::max(2, 15 - std::abs(z - 4) * 2);
        cv::circle(solid[static_cast<size_t>(z)], cv::Point(48, 36), radius,
                   cv::Scalar(1200), cv::FILLED);
    }
    const auto fingerprint =
        StandaloneProfileShadowRouter::computeImageFingerprint(solid);
    expect(fingerprint.slices == 9, "fingerprint keeps slice count");
    expect(fingerprint.rows == 72 && fingerprint.cols == 96,
           "fingerprint keeps image shape");
    expect(fingerprint.features.count("foreground_hollowness") == 1,
           "fingerprint has shell evidence");
    expect(fingerprint.features.count("foreground_radial_compactness") == 1,
           "fingerprint has compactness evidence");
    expect(fingerprint.features.count("multiscale_blob_count_per_megapixel") == 1,
           "fingerprint has multiscale object evidence");
    expect(fingerprint.features.count(
               "local_contrast_projection_foreground_fraction") == 1,
           "fingerprint has polarity independent local contrast evidence");
    expect(fingerprint.features.count(
               "z_range_projection_foreground_fraction") == 1,
           "fingerprint has z variation evidence");

    const std::vector<StandaloneProfileShadowPilotCell> cells = {
        {24.0, 36.0, 4.0, 9.0, 8.0, 5.0},
        {48.0, 36.0, 4.0, 8.0, 7.0, 5.0},
        {72.0, 36.0, 4.0, 9.0, 8.0, 5.0}
    };
    const auto pilot = StandaloneProfileShadowRouter::computePilotFeatures(
        cells, 72, 96, 9);
    expect(pilot.at("pilot_candidate_count") == 3.0,
           "pilot candidate count is deterministic");
    expect(pilot.at("pilot_median_relative_radius") > 0.0,
           "pilot relative radius is available");

    StandaloneProfileShadowRouterConfig config;
    config.enabled = true;
    config.ambiguityMargin = 0.10;
    config.minEvidenceCoverage = 0.75;
    config.minRecommendedScore = 0.50;
    StandaloneProfileShadowProfileRule compact;
    compact.profile = "compact_solid";
    compact.features = {
        rule("pilot_candidate_count", 2.0, 5.0, 2.0),
        rule("pilot_median_relative_radius", 0.04, 0.20),
        rule("foreground_hollowness", -1.0, 0.30)
    };
    StandaloneProfileShadowProfileRule manyTiny;
    manyTiny.profile = "many_tiny_shell";
    manyTiny.features = {
        rule("pilot_candidate_count", 100.0, 10000.0, 2.0),
        rule("pilot_median_relative_radius", 0.0, 0.02),
        rule("foreground_hollowness", 0.40, 1.0)
    };
    config.profiles = {compact, manyTiny};
    const auto outcome = StandaloneProfileShadowRouter::scoreProfiles(
        config, fingerprint, pilot);
    expect(!outcome.ambiguous, "clear evidence can recommend a profile");
    expect(outcome.recommendedProfile == "compact_solid",
           "clear evidence chooses expected profile");

    config.profiles = {compact, compact};
    config.profiles[1].profile = "same_evidence";
    const auto tied = StandaloneProfileShadowRouter::scoreProfiles(
        config, fingerprint, pilot);
    expect(tied.ambiguous, "tied evidence is reported ambiguous");
    expect(tied.recommendedProfile.empty(),
           "ambiguous evidence never recommends a profile");

    StandaloneProfileShadowProfileRule missingSequenceEvidence;
    missingSequenceEvidence.profile = "needs_temporal_proof";
    missingSequenceEvidence.features = {
        rule("sequence_candidate_count_growth", 1.0, 10.0),
        rule("sequence_split_support", 0.5, 1.0)
    };
    config.profiles = {missingSequenceEvidence};
    const auto insufficient = StandaloneProfileShadowRouter::scoreProfiles(
        config, fingerprint, pilot);
    expect(insufficient.ambiguous && insufficient.recommendedProfile.empty(),
           "missing temporal evidence stays ambiguous");
    expect(insufficient.reason == "insufficient_evidence",
           "missing evidence reports explicit reason");

    StandaloneProfileShadowRouterConfig disabled;
    expect(!disabled.enabled, "shadow routing defaults off");
    std::ostringstream disabledLog;
    std::ostringstream disabledWarnings;
    StandaloneProfileShadowRouter::observeAndLog(
        "/definitely/not/read.tif", cells, disabled,
        disabledLog, disabledWarnings);
    expect(disabledLog.str().empty() && disabledWarnings.str().empty(),
           "default off performs no image IO or logging");

    // A failed observer must be log only. This proves it cannot throw into the
    // already completed standalone segmentation path.
    config.enabled = true;
    std::ostringstream failureLog;
    std::ostringstream failureWarnings;
    StandaloneProfileShadowRouter::observeAndLog(
        "/definitely/not/read.tif", cells, config,
        failureLog, failureWarnings);
    expect(failureLog.str().empty(), "failed observer writes no normal result");
    expect(failureWarnings.str().find("config_changed=0 output_changed=0") !=
               std::string::npos,
           "failed observer explicitly preserves config and output");

    if (failures != 0) return 1;
    std::cout << "standalone profile shadow router tests passed\n";
    return 0;
}
