#include "StandaloneRuntimeProfileSelector.hpp"
#include "ConfigTypes.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <sstream>

namespace
{

StandaloneRuntimeProfileFeatureRule feature(const std::string &name,
                                            double minimum,
                                            double maximum)
{
    StandaloneRuntimeProfileFeatureRule rule;
    rule.feature = name;
    rule.minValue = minimum;
    rule.maxValue = maximum;
    return rule;
}

} // namespace

int main(int argc, char **argv)
{
    assert(argc == 3);
    BaseConfig parsedConfig;
    parsedConfig.explodeConfig(
        CellUniverseConfig::loadConfigYamlNode(argv[1]));
    assert(parsedConfig.standaloneRuntimeProfileSelector.enabled);
    assert(parsedConfig.standaloneRuntimeProfileSelector.minRawFeatureRules == 1);
    assert(parsedConfig.standaloneRuntimeProfileSelector.minPilotFeatureRules == 2);
    assert(parsedConfig.standaloneRuntimeProfileSelector.profiles.size() == 4);
    assert(parsedConfig.runtimeDensityProfiles.size() == 4);

    std::vector<cv::Mat> volume;
    for (int z = 0; z < 3; ++z)
    {
        cv::Mat slice(8, 10, CV_16U);
        for (int y = 0; y < slice.rows; ++y)
        {
            auto *row = slice.ptr<unsigned short>(y);
            for (int x = 0; x < slice.cols; ++x)
                row[x] = static_cast<unsigned short>(10 + x + 3 * y + 5 * z);
        }
        volume.push_back(slice);
    }
    const StandaloneRuntimeProfileEvidence raw =
        StandaloneRuntimeProfileSelector::computeRawEvidence(volume);
    assert(raw.slices == 3);
    assert(raw.rows == 8);
    assert(raw.cols == 10);
    assert(raw.features.count("raw_normalized_tail_fraction_10") == 1);
    assert(std::isfinite(raw.features.at("raw_normalized_tail_fraction_10")));
    assert(raw.features.count("foreground_global_dispersion") == 1);
    assert(raw.features.count("local_contrast_projection_foreground_fraction") == 1);
    assert(raw.features.count("acquisition_lateral_padding_side_count") == 1);
    assert(raw.features.at("acquisition_lateral_padding_side_count") == 0.0);

    std::vector<cv::Mat> paddedVolume;
    for (int z = 0; z < 3; ++z)
    {
        cv::Mat slice(40, 48, CV_16U, cv::Scalar(120));
        slice.rowRange(0, 4).setTo(0);
        slice.colRange(42, 48).setTo(0);
        paddedVolume.push_back(slice);
    }
    const auto padded = StandaloneRuntimeProfileSelector::computeRawEvidence(
        paddedVolume);
    assert(padded.features.at("acquisition_lateral_padding_side_count") == 2.0);
    assert(padded.features.at(
        "acquisition_lateral_padding_total_width_fraction") > 0.20);
    assert(padded.features.at(
        "acquisition_lateral_padding_transition_confidence") >= 0.25);

    const std::vector<StandaloneRuntimeProfilePilotCell> cells = {
        {0.0, 0.0, 0.0, 2.0, 2.0, 2.0},
        {3.0, 4.0, 0.0, 2.0, 2.0, 2.0},
        {10.0, 0.0, 0.0, 2.0, 2.0, 2.0}
    };
    const auto pilot = StandaloneRuntimeProfileSelector::computePilotEvidence(
        cells, raw.rows, raw.cols, raw.slices);
    assert(pilot.at("pilot_candidate_count") == 3.0);
    assert(std::abs(pilot.at("pilot_median_nn_physical") - 5.0) < 1.0e-9);
    assert(pilot.count("pilot_median_nn_relative") == 1);
    assert(pilot.count("pilot_median_minor_major_ratio") == 1);

    // The stage YAML is standalone and keeps the conservative Pavac profile
    // when evidence is absent or ambiguous. Cross-profile Z calibration must
    // remain authored inside each expanded profile rather than being copied
    // from the default config during live replacement.
    BaseConfig unified;
    unified.explodeConfig(CellUniverseConfig::loadConfigYamlNode(argv[2]));
    assert(unified.runtimeDensityDefaultProfile == "PAVAC_V3_DEFAULT");
    assert(unified.standaloneRuntimeProfileSelector.enabled);
    assert(unified.standaloneRuntimeProfileSelector.minRawFeatureRules == 4);
    assert(unified.standaloneRuntimeProfileSelector.minPilotFeatureRules == 0);
    assert(unified.standaloneRuntimeProfileSelector.softFallbackEnabled);
    assert(std::abs(
        unified.standaloneRuntimeProfileSelector.softFallbackMinScore - 0.72) <
        1.0e-9);
    assert(std::abs(
        unified.standaloneRuntimeProfileSelector.softFallbackMinMargin - 0.06) <
        1.0e-9);
    assert(!StandaloneRuntimeProfileSelector::requiresPilotEvidence(
        unified.standaloneRuntimeProfileSelector));
    assert(unified.runtimeDensityProfiles.size() == 9);
    assert(unified.cellLumen.legacyDatasetPathInferenceDisabled);
    assert(!unified.standaloneCandidateLedger.enabled);
    for (const auto &runtimeProfile : unified.runtimeDensityProfiles)
    {
        BaseConfig expanded;
        expanded.explodeConfig(runtimeProfile.expandedConfig);
        assert(expanded.cellLumen.legacyDatasetPathInferenceDisabled);
        if (runtimeProfile.name.rfind("F001_084_", 0) == 0 ||
            runtimeProfile.name.rfind("F085_120_", 0) == 0 ||
            runtimeProfile.name.rfind("F121_170_", 0) == 0 ||
            runtimeProfile.name.rfind("F170_174_", 0) == 0)
        {
            // This refinement was rejected after it created a new CE miss and
            // changed the four-cell first frame to seven outputs on a current
            // source build. A generated Stage must not silently re-enable it.
            assert(!expanded.cellLumen
                        .seededWatershedLowRescueRefineExclusiveOwnershipEnabled);
        }
    }
    for (const auto &profileRule :
         unified.standaloneRuntimeProfileSelector.profiles)
    {
        for (const auto &featureRule : profileRule.features)
        {
            const std::string &name = featureRule.feature;
            assert(name.find("path") == std::string::npos);
            assert(name.find("dataset") == std::string::npos);
            assert(name.find("ground") == std::string::npos);
            assert(name.find("gt") == std::string::npos);
            assert(name.rfind("pilot_", 0) != 0);
        }
    }
    const auto drosProfile = std::find_if(
        unified.runtimeDensityProfiles.begin(), unified.runtimeDensityProfiles.end(),
        [](const BaseConfig::RuntimeDensityProfile &profile) {
            return profile.name == "DROS_BEST";
        });
    assert(drosProfile != unified.runtimeDensityProfiles.end());
    BaseConfig drosExpanded;
    drosExpanded.explodeConfig(drosProfile->expandedConfig);
    assert(std::abs(drosExpanded.simulation.z_scaling - 5.0f) < 1.0e-6f);
    assert(drosExpanded.cellLumen.legacyDatasetPathInferenceDisabled);

    StandaloneRuntimeProfileSelectorConfig disabled;
    const auto disabledResult =
        StandaloneRuntimeProfileSelector::selectFromEvidence(
            disabled, raw, pilot);
    assert(disabledResult.ambiguous);
    assert(disabledResult.reason == "disabled");

    // Disabled mode must fail closed before any file access. This protects all
    // historical YAMLs and also makes the test completely artifact free.
    std::ostringstream disabledLog;
    std::ostringstream disabledWarnings;
    const auto disabledFileResult =
        StandaloneRuntimeProfileSelector::selectFromFile(
            "/path/that/does/not/exist.tif",
            cells,
            disabled,
            disabledLog,
            disabledWarnings);
    assert(disabledFileResult.reason == "disabled");
    assert(disabledLog.str().empty());
    assert(disabledWarnings.str().empty());

    StandaloneRuntimeProfileSelectorConfig selector;
    selector.enabled = true;
    selector.minRawFeatureRules = 1;
    selector.minPilotFeatureRules = 2;
    selector.profiles = {
        {"early", {
            feature("raw_normalized_tail_fraction_10", 0.0, 1.0),
            feature("pilot_candidate_count", 3.0, 3.0),
            feature("pilot_median_nn_physical", 4.0, 6.0)
        }},
        {"late", {
            feature("raw_normalized_tail_fraction_10", 0.0, 1.0),
            feature("pilot_candidate_count", 4.0, 1000.0),
            feature("pilot_median_nn_physical", 0.0, 1000.0)
        }}
    };
    assert(StandaloneRuntimeProfileSelector::requiresPilotEvidence(selector));
    const auto unique = StandaloneRuntimeProfileSelector::selectFromEvidence(
        selector, raw, pilot);
    assert(!unique.ambiguous);
    assert(unique.selectedProfile == "early");
    assert(unique.matchingProfiles.size() == 1);

    selector.profiles.push_back(selector.profiles.front());
    selector.profiles.back().profile = "duplicate";
    const auto ambiguous =
        StandaloneRuntimeProfileSelector::selectFromEvidence(
            selector, raw, pilot);
    assert(ambiguous.ambiguous);
    assert(ambiguous.selectedProfile.empty());
    assert(ambiguous.reason == "multiple_exact_evidence_matches");

    selector.profiles.back().profile = "early";
    const auto sameProfileAgreement =
        StandaloneRuntimeProfileSelector::selectFromEvidence(
            selector, raw, pilot);
    assert(!sameProfileAgreement.ambiguous);
    assert(sameProfileAgreement.selectedProfile == "early");

    selector.profiles = {{"missing_raw_guard", {
        feature("pilot_candidate_count", 3.0, 3.0),
        feature("pilot_median_nn_physical", 4.0, 6.0)
    }}};
    const auto missingRaw =
        StandaloneRuntimeProfileSelector::selectFromEvidence(
            selector, raw, pilot);
    assert(missingRaw.ambiguous);
    assert(missingRaw.reason == "no_exact_evidence_match");

    selector.minPilotFeatureRules = 0;
    selector.profiles = {{"raw_only", {
        feature("raw_normalized_tail_fraction_10", 0.0, 1.0)
    }}};
    assert(!StandaloneRuntimeProfileSelector::requiresPilotEvidence(selector));
    const auto rawOnly = StandaloneRuntimeProfileSelector::selectFromEvidence(
        selector, raw, {});
    assert(!rawOnly.ambiguous);
    assert(rawOnly.selectedProfile == "raw_only");

    // A profile just outside its measured interval can be selected only by an
    // explicit soft fallback and only when it clearly beats every alternative.
    StandaloneRuntimeProfileEvidence driftEvidence;
    driftEvidence.features["raw_drift"] = 1.10;
    selector.softFallbackEnabled = true;
    selector.softFallbackMinScore = 0.70;
    selector.softFallbackMinMargin = 0.08;
    selector.profiles = {
        {"near", {feature("raw_drift", 0.0, 1.0)}},
        {"far", {feature("raw_drift", 4.0, 5.0)}}
    };
    const auto softUnique =
        StandaloneRuntimeProfileSelector::selectFromEvidence(
            selector, driftEvidence, {});
    assert(!softUnique.ambiguous);
    assert(softUnique.selectedProfile == "near");
    assert(softUnique.reason == "unique_soft_evidence_match");
    assert(softUnique.softWinningScore >= 0.70);
    assert(softUnique.softWinningMargin >= 0.08);

    // Equal small departures on opposite sides remain ambiguous and keep the
    // default profile; soft scoring is not a forced nearest-neighbor router.
    selector.profiles = {
        {"left", {feature("raw_drift", 0.0, 1.0)}},
        {"right", {feature("raw_drift", 1.2, 2.2)}}
    };
    const auto softAmbiguous =
        StandaloneRuntimeProfileSelector::selectFromEvidence(
            selector, driftEvidence, {});
    assert(softAmbiguous.ambiguous);
    assert(softAmbiguous.selectedProfile.empty());
    assert(softAmbiguous.reason == "soft_evidence_margin_ambiguous");

    std::cout << "standalone runtime profile selector focused tests passed\n";
    return 0;
}
