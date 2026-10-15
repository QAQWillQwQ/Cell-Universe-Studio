// ConfigTypes.hpp
#ifndef CONFIGTYPES_HPP
#define CONFIGTYPES_HPP
#include <vector>
#include <random>
#include <string>
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include "yaml-cpp/yaml.h"
#include "StandaloneCandidateLedgerTypes.hpp"
#include "StandaloneProfileShadowTypes.hpp"
#include "StandaloneRuntimeProfileSelectorTypes.hpp"
#include <iostream>

inline std::uint32_t &cellUniverseRandomSeedValue()
{
    static std::uint32_t seed = 0;
    return seed;
}

inline bool &cellUniverseRandomSeedConfigured()
{
    static bool configured = false;
    return configured;
}

inline std::string &cellUniverseRandomSeedSource()
{
    static std::string source = "unconfigured";
    return source;
}

enum class CellUniverseRandomUse {
    PerturbParamUniform,
    PerturbParamNormal,
    OscillationSmallStep,
    PerturbCellIndex,
    SplitProbabilityRoll
};

struct CellUniverseRandomUsageSnapshot {
    std::uint64_t perturbParamUniform = 0;
    std::uint64_t perturbParamNormal = 0;
    std::uint64_t oscillationSmallStep = 0;
    std::uint64_t perturbCellIndex = 0;
    std::uint64_t splitProbabilityRoll = 0;

    [[nodiscard]] std::uint64_t total() const
    {
        return perturbParamUniform + perturbParamNormal +
               oscillationSmallStep + perturbCellIndex +
               splitProbabilityRoll;
    }
};

inline std::atomic<std::uint64_t> &cellUniverseRandomPerturbParamUniformCalls()
{
    static std::atomic<std::uint64_t> value{0};
    return value;
}

inline std::atomic<std::uint64_t> &cellUniverseRandomPerturbParamNormalCalls()
{
    static std::atomic<std::uint64_t> value{0};
    return value;
}

inline std::atomic<std::uint64_t> &cellUniverseRandomOscillationSmallStepCalls()
{
    static std::atomic<std::uint64_t> value{0};
    return value;
}

inline std::atomic<std::uint64_t> &cellUniverseRandomPerturbCellIndexCalls()
{
    static std::atomic<std::uint64_t> value{0};
    return value;
}

inline std::atomic<std::uint64_t> &cellUniverseRandomSplitProbabilityRollCalls()
{
    static std::atomic<std::uint64_t> value{0};
    return value;
}

inline void noteCellUniverseRandomUse(CellUniverseRandomUse use,
                                      std::uint64_t calls = 1)
{
    switch (use) {
    case CellUniverseRandomUse::PerturbParamUniform:
        cellUniverseRandomPerturbParamUniformCalls().fetch_add(
            calls, std::memory_order_relaxed);
        break;
    case CellUniverseRandomUse::PerturbParamNormal:
        cellUniverseRandomPerturbParamNormalCalls().fetch_add(
            calls, std::memory_order_relaxed);
        break;
    case CellUniverseRandomUse::OscillationSmallStep:
        cellUniverseRandomOscillationSmallStepCalls().fetch_add(
            calls, std::memory_order_relaxed);
        break;
    case CellUniverseRandomUse::PerturbCellIndex:
        cellUniverseRandomPerturbCellIndexCalls().fetch_add(
            calls, std::memory_order_relaxed);
        break;
    case CellUniverseRandomUse::SplitProbabilityRoll:
        cellUniverseRandomSplitProbabilityRollCalls().fetch_add(
            calls, std::memory_order_relaxed);
        break;
    }
}

inline CellUniverseRandomUsageSnapshot cellUniverseRandomUsageSnapshot()
{
    return {
        cellUniverseRandomPerturbParamUniformCalls().load(std::memory_order_relaxed),
        cellUniverseRandomPerturbParamNormalCalls().load(std::memory_order_relaxed),
        cellUniverseRandomOscillationSmallStepCalls().load(std::memory_order_relaxed),
        cellUniverseRandomPerturbCellIndexCalls().load(std::memory_order_relaxed),
        cellUniverseRandomSplitProbabilityRollCalls().load(std::memory_order_relaxed)
    };
}

inline CellUniverseRandomUsageSnapshot
cellUniverseRandomUsageDelta(const CellUniverseRandomUsageSnapshot &before,
                             const CellUniverseRandomUsageSnapshot &after)
{
    return {
        after.perturbParamUniform - before.perturbParamUniform,
        after.perturbParamNormal - before.perturbParamNormal,
        after.oscillationSmallStep - before.oscillationSmallStep,
        after.perturbCellIndex - before.perturbCellIndex,
        after.splitProbabilityRoll - before.splitProbabilityRoll
    };
}

inline std::string
cellUniverseRandomUsageSummary(const CellUniverseRandomUsageSnapshot &usage)
{
    std::ostringstream out;
    out << "total=" << usage.total()
        << ",perturb_param_uniform=" << usage.perturbParamUniform
        << ",perturb_param_normal=" << usage.perturbParamNormal
        << ",oscillation_small_step=" << usage.oscillationSmallStep
        << ",perturb_cell_index=" << usage.perturbCellIndex
        << ",split_probability_roll=" << usage.splitProbabilityRoll;
    return out.str();
}

inline void configureCellUniverseRandomSeed(std::uint32_t seed, const std::string &source)
{
    cellUniverseRandomSeedValue() = seed;
    cellUniverseRandomSeedConfigured() = true;
    cellUniverseRandomSeedSource() = source;
}

inline std::mt19937 &cellUniverseRandomGenerator()
{
    static thread_local std::mt19937 gen([] {
        if (!cellUniverseRandomSeedConfigured()) {
            configureCellUniverseRandomSeed(
                static_cast<std::uint32_t>(std::random_device{}()),
                "random_device_lazy");
        }
        return std::mt19937(static_cast<std::mt19937::result_type>(
            cellUniverseRandomSeedValue()));
    }());
    return gen;
}

inline std::string cellUniverseRandomStateDigest()
{
    std::ostringstream state;
    state << cellUniverseRandomGenerator();
    const std::string text = state.str();
    std::uint64_t hash = 1469598103934665603ull;
    for (unsigned char ch : text) {
        hash ^= static_cast<std::uint64_t>(ch);
        hash *= 1099511628211ull;
    }
    std::ostringstream out;
    out << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}

namespace CellUniverseConfig {

inline YAML::Node mergeYamlNodes(const YAML::Node &base, const YAML::Node &overrides)
{
    if (!base || !base.IsMap() || !overrides || !overrides.IsMap()) {
        return overrides ? YAML::Clone(overrides) : YAML::Clone(base);
    }

    YAML::Node merged = YAML::Clone(base);
    for (const auto &entry : overrides) {
        const std::string key = entry.first.as<std::string>();
        if (key == "base_config") {
            continue;
        }

        if (merged[key] && merged[key].IsMap() && entry.second.IsMap()) {
            merged[key] = mergeYamlNodes(merged[key], entry.second);
        } else {
            merged[key] = YAML::Clone(entry.second);
        }
    }
    return merged;
}

inline void resolveNeuralControllerPaths(YAML::Node node,
                                        const std::filesystem::path &directory)
{
    if (node.IsMap()) {
        for (auto entry : node) {
            if (entry.first.IsScalar() &&
                entry.first.as<std::string>() == "cell_lumen" && entry.second.IsMap()) {
                const YAML::Node cellLumen = entry.second;
                YAML::Node controller = cellLumen["neuralController"];
                if (controller && controller.IsMap()) {
                    for (const auto *key : {"pythonPath", "runtimePath", "packageManifestPath",
                         "checkpointPath", "normalizerPath", "endpointMarkerPath", "ledgerPath",
                         "shapeSettingsPath", "trainingDomainPath"}) {
                        if (!controller[key] || !controller[key].IsScalar()) continue;
                        const std::string value = controller[key].as<std::string>();
                        if (!value.empty() && std::filesystem::path(value).is_relative()) {
                            controller[key] = (directory / value).lexically_normal().string();
                        }
                    }
                }
            }
            resolveNeuralControllerPaths(entry.second, directory);
        }
    } else if (node.IsSequence()) {
        for (auto entry : node) resolveNeuralControllerPaths(entry, directory);
    }
}

inline YAML::Node loadConfigYamlNode(const std::string &path)
{
    YAML::Node node = YAML::LoadFile(path);
    // Resolve only the optional neural package's paths, before inheritance and
    // profile expansion, so each relative path belongs to its declaring YAML.
    // Lexical resolution never reads a model, interpreter, or runtime file.
    resolveNeuralControllerPaths(node, std::filesystem::absolute(path).parent_path());
    YAML::Node loaded;
    if (!node["base_config"]) {
        loaded = node;
    } else {
        std::filesystem::path basePath(node["base_config"].as<std::string>());
        if (basePath.is_relative()) {
            basePath = std::filesystem::path(path).parent_path() / basePath;
        }

        loaded = mergeYamlNodes(loadConfigYamlNode(basePath.string()), node);
    }

    if (!loaded["unified_density_profile_yaml"] || !loaded["profiles"]) {
        return loaded;
    }

    const YAML::Node meta = loaded["unified_density_profile_yaml"];
    const YAML::Node profiles = loaded["profiles"];
    if (!profiles || !profiles.IsMap()) {
        return loaded;
    }

    std::string defaultProfile;
    if (meta["default_profile"]) {
        defaultProfile = meta["default_profile"].as<std::string>();
    } else {
        for (const auto &entry : profiles) {
            defaultProfile = entry.first.as<std::string>();
            break;
        }
    }
    if (defaultProfile.empty() || !profiles[defaultProfile] ||
        !profiles[defaultProfile]["expanded_config"]) {
        throw std::runtime_error(
            "Unified density profile YAML has no usable default profile.");
    }

    YAML::Node runtime = YAML::Clone(profiles[defaultProfile]["expanded_config"]);
    YAML::Node runtimeProfiles;
    runtimeProfiles["enabled"] =
        meta["runtime_density_profile_selection_enabled"]
            ? meta["runtime_density_profile_selection_enabled"].as<bool>()
            : false;
    runtimeProfiles["metric"] =
        meta["density_profile_selection_metric"]
            ? meta["density_profile_selection_metric"].as<std::string>()
            : std::string("median_nearest_neighbor_px");
    runtimeProfiles["default_profile"] = defaultProfile;
    runtimeProfiles["active_profile"] = defaultProfile;

    YAML::Node rulesByProfile;
    const bool hasDensitySelectionRules =
        meta["density_profile_selection"] &&
        meta["density_profile_selection"].IsSequence();
    if (hasDensitySelectionRules) {
        for (const auto &rule : meta["density_profile_selection"]) {
            if (!rule["profile"]) {
                continue;
            }
            const std::string name = rule["profile"].as<std::string>();
            rulesByProfile[name] = YAML::Clone(rule);
        }
    }

    YAML::Node profileList(YAML::NodeType::Sequence);
    for (const auto &entry : profiles) {
        const std::string name = entry.first.as<std::string>();
        if (!entry.second["expanded_config"]) {
            continue;
        }
        if (hasDensitySelectionRules && !rulesByProfile[name]) {
            continue;
        }
        YAML::Node profile;
        profile["name"] = name;
        profile["expanded_config"] = YAML::Clone(entry.second["expanded_config"]);
        if (rulesByProfile[name]) {
            profile["min_median_nearest_neighbor_px"] =
                rulesByProfile[name]["min_median_nearest_neighbor_px"]
                    ? rulesByProfile[name]["min_median_nearest_neighbor_px"].as<float>()
                    : -1000000000.0f;
            profile["max_median_nearest_neighbor_px"] =
                rulesByProfile[name]["max_median_nearest_neighbor_px"]
                    ? rulesByProfile[name]["max_median_nearest_neighbor_px"].as<float>()
                    : 1000000000.0f;
            profile["min_frame"] =
                rulesByProfile[name]["min_frame"]
                    ? rulesByProfile[name]["min_frame"].as<int>()
                    : std::numeric_limits<int>::min();
            profile["max_frame"] =
                rulesByProfile[name]["max_frame"]
                    ? rulesByProfile[name]["max_frame"].as<int>()
                    : std::numeric_limits<int>::max();
            profile["min_live_cells"] =
                rulesByProfile[name]["min_live_cells"]
                    ? rulesByProfile[name]["min_live_cells"].as<int>()
                    : 0;
            profile["max_live_cells"] =
                rulesByProfile[name]["max_live_cells"]
                    ? rulesByProfile[name]["max_live_cells"].as<int>()
                    : std::numeric_limits<int>::max();
        }
        profileList.push_back(profile);
    }
    runtimeProfiles["profiles"] = profileList;
    runtime["runtime_density_profiles"] = runtimeProfiles;

    // Standalone routing starts as an observer only. Keep its evidence rules
    // separate from expanded_config so there is no code path from a shadow
    // recommendation to a live parameter replacement.
    YAML::Node standaloneShadow;
    standaloneShadow["enabled"] =
        meta["standalone_profile_shadow_enabled"]
            ? meta["standalone_profile_shadow_enabled"].as<bool>()
            : false;
    standaloneShadow["use_pilot_metrics"] =
        meta["standalone_profile_shadow_use_pilot_metrics"]
            ? meta["standalone_profile_shadow_use_pilot_metrics"].as<bool>()
            : true;
    standaloneShadow["ambiguity_margin"] =
        meta["standalone_profile_shadow_ambiguity_margin"]
            ? meta["standalone_profile_shadow_ambiguity_margin"].as<double>()
            : 0.08;
    standaloneShadow["min_evidence_coverage"] =
        meta["standalone_profile_shadow_min_evidence_coverage"]
            ? meta["standalone_profile_shadow_min_evidence_coverage"].as<double>()
            : 0.55;
    standaloneShadow["min_recommended_score"] =
        meta["standalone_profile_shadow_min_recommended_score"]
            ? meta["standalone_profile_shadow_min_recommended_score"].as<double>()
            : 0.55;
    if (meta["standalone_profile_shadow_rules"]) {
        standaloneShadow["profiles"] =
            YAML::Clone(meta["standalone_profile_shadow_rules"]);
    }
    runtime["standalone_profile_shadow_router"] = standaloneShadow;

    // The multiscale ledger is another observer-only path. Unified metadata
    // may enable it for an audit, but no profile expansion can turn its
    // evidence into live centers or parameter changes.
    YAML::Node candidateLedger;
    candidateLedger["enabled"] =
        meta["standalone_candidate_ledger_enabled"]
            ? meta["standalone_candidate_ledger_enabled"].as<bool>()
            : false;
    candidateLedger["write_csv"] =
        meta["standalone_candidate_ledger_write_csv"]
            ? meta["standalone_candidate_ledger_write_csv"].as<bool>()
            : true;
    if (meta["standalone_candidate_ledger_sigma_xy"]) {
        candidateLedger["sigma_xy"] =
            YAML::Clone(meta["standalone_candidate_ledger_sigma_xy"]);
    }
    // Live final-candidate promotion can deliberately reuse the same ledger
    // evidence while the CSV observer stays disabled. Unified YAML therefore
    // needs an explicit, optional route for its ready/support thresholds. A
    // missing key still leaves BaseConfig's historical default untouched.
#define COPY_LEDGER_META(meta_name, yaml_name) \
    if (meta[meta_name]) candidateLedger[yaml_name] = YAML::Clone(meta[meta_name])
    COPY_LEDGER_META(
        "standalone_candidate_ledger_peak_percentile",
        "peak_percentile");
    COPY_LEDGER_META(
        "standalone_candidate_ledger_ready_dog_prominence",
        "ready_dog_prominence");
    COPY_LEDGER_META(
        "standalone_candidate_ledger_ready_local_snr",
        "ready_local_snr");
    COPY_LEDGER_META(
        "standalone_candidate_ledger_min_support_voxels",
        "min_support_voxels");
    COPY_LEDGER_META(
        "standalone_candidate_ledger_min_support_physical_span",
        "min_support_physical_span");
    COPY_LEDGER_META(
        "standalone_candidate_ledger_min_persistent_scales",
        "min_persistent_scales");
    COPY_LEDGER_META(
        "standalone_candidate_ledger_existing_center_distance",
        "existing_center_distance");
#undef COPY_LEDGER_META
    runtime["standalone_candidate_ledger"] = candidateLedger;

    // Live standalone profile replacement is a separate, stricter opt-in.
    // It is never inferred from the tracking scheduler switch because a
    // one-frame command has no legal frame index or tracked-cell history.
    YAML::Node standaloneRuntimeSelector;
    standaloneRuntimeSelector["enabled"] =
        meta["standalone_runtime_profile_selection_enabled"]
            ? meta["standalone_runtime_profile_selection_enabled"].as<bool>()
            : false;
    standaloneRuntimeSelector["tracking_per_frame_reselection_enabled"] =
        meta["tracking_runtime_profile_reselection_enabled"]
            ? meta["tracking_runtime_profile_reselection_enabled"].as<bool>()
            : false;
    standaloneRuntimeSelector["min_raw_feature_rules"] =
        meta["standalone_runtime_profile_min_raw_feature_rules"]
            ? meta["standalone_runtime_profile_min_raw_feature_rules"].as<int>()
            : 1;
    standaloneRuntimeSelector["min_pilot_feature_rules"] =
        meta["standalone_runtime_profile_min_pilot_feature_rules"]
            ? meta["standalone_runtime_profile_min_pilot_feature_rules"].as<int>()
            : 1;
    standaloneRuntimeSelector["soft_fallback_enabled"] =
        meta["standalone_runtime_profile_soft_fallback_enabled"]
            ? meta["standalone_runtime_profile_soft_fallback_enabled"].as<bool>()
            : false;
    standaloneRuntimeSelector["soft_fallback_min_score"] =
        meta["standalone_runtime_profile_soft_fallback_min_score"]
            ? meta["standalone_runtime_profile_soft_fallback_min_score"].as<double>()
            : 0.70;
    standaloneRuntimeSelector["soft_fallback_min_margin"] =
        meta["standalone_runtime_profile_soft_fallback_min_margin"]
            ? meta["standalone_runtime_profile_soft_fallback_min_margin"].as<double>()
            : 0.08;
    if (meta["standalone_runtime_profile_rules"]) {
        standaloneRuntimeSelector["profiles"] =
            YAML::Clone(meta["standalone_runtime_profile_rules"]);
    }
    runtime["standalone_runtime_profile_selector"] = standaloneRuntimeSelector;
    return runtime;
}

} // namespace CellUniverseConfig

class SimulationConfig {
public:
    int iterations_per_cell;
    int signal_guided_iterations_per_cell = -1;
    int random_iterations_per_cell = -1;
    std::string random_seed = "";
    float z_scaling;
    float blur_sigma;
    int z_slices;
    // Preprocessing mode:
    // iterative = existing contrast optimization plus post alignment cleanup.
    // light = percentile normalization, optional gamma, and z interpolation.
    // none = percentile normalization and z interpolation only.
    std::string preprocess_mode = "iterative";
    float light_preprocess_gamma = 1.0f;
    float iterative_penalty = 0.1f;
    float iterative_penalty_range = 0.9f;
    float iterative_reward_gate = 1.0f;
    float iterative_reward_gate_step = 0.008f;
    float iterative_reward_gate_min = 0.025f;
    float iterative_reward = 0.1f;
    float iterative_reward_gate_learning_rate = 0.05f;
    float iterative_reward_gate_min_probability = 0.001f;
    int iterative_no_improvement_patience = 50;
    float iterative_score_explosion_threshold = 5.0f;
    float iterative_candidate_max_mean = 0.40f;
    float iterative_candidate_max_saturated_fraction = 0.02f;
    int iterative_reward_gate_seed = 12345;
    float iterative_score_max = 1.5f;
    float iterative_score_target_tolerance = 0.05f;
    int iterative_max_count = 300;
    float iterative_improvement_tolerance = 0.01f;
    float iterative_score_percentile = 0.05f;
    float contrast_structure_threshold = 0.02f;
    float contrast_background_floor = 0.02f;
    float contrast_bright_fraction = 0.02f;
    float contrast_brightness_weight = 0.25f;
    float contrast_window_radius_step = 5.0f;
    float contrast_penalty_min_radius_scale = 2.0f;
    float contrast_reward_weight = 1.0f;
    float contrast_penalty_weight = 1.0f;
    float contrast_eps = 1e-6f;
    bool frame_intensity_normalization_enabled = true;
    bool frame_intensity_percentile_exclude_zeros = false;
    float frame_intensity_scale_low_percentile = 0.01f;
    float frame_intensity_scale_high_percentile = 0.995f;
    float frame_intensity_hard_max = 0.0f;
    bool edge_brightness_alignment_enabled = false;
    int edge_brightness_alignment_xy_margin = 24;
    int edge_brightness_alignment_left_offset = 0;
    int edge_brightness_alignment_right_offset = 0;
    int edge_brightness_alignment_top_offset = 0;
    int edge_brightness_alignment_bottom_offset = 0;
    float edge_brightness_alignment_max_shift = 0.20f;
    float post_alignment_black_threshold = 0.05f;
    float post_alignment_black_percentile = 0.30f;
    bool post_alignment_chunk_blackoff_enabled = true;
    int post_alignment_chunk_target_count = 30;
    int post_alignment_chunk_min_size = 5;
    int post_alignment_chunk_max_size = 10;
    float post_alignment_chunk_percentile_step = 0.001f;
    float post_alignment_chunk_max_percentile = 0.999f;
    int post_alignment_chunk_non_improvement_patience = 10;
    int post_alignment_chunk_disable_below_count = 0;
    int post_alignment_chunk_detector_threads = 4;
    bool post_alignment_tiny_particle_removal_enabled = false;
    int preprocess_radius_batch_size = 5;
    float post_process_blur_sigma = 2.5f;
    float post_process_final_blur_sigma = 0.0f;
    float post_process_final_direct_weight = 1.0f;
    float post_process_final_direct_amplification = 1.0f;
    float post_process_final_blurred_amplification = 1.0f;
    float post_alignment_final_blur_sigma = 0.0f;
    bool export_preprocessed_images = false;
    bool export_signal_debug_images = false;
    bool export_perturb_debug_images = false;
    bool export_perturb_cell_center_debug_images = false;
    bool export_frame_png = true;
    bool export_frame_tiff = false;
    // Default-off TIFF compression. Historical preview TIFFs were written
    // uncompressed for reader compatibility, but long embryo runs can create
    // very large review outputs. YAML must explicitly opt in so verified runs
    // keep identical image bytes unless a run asks for smaller files.
    bool export_frame_tiff_compression_enabled = false;
    int export_frame_tiff_compression = 1;
    bool quit_after_preprocessing = false;
    bool enable_lineage_tree_window = false;
    bool prepare_analyze_one_frame = false;
    bool release_analyzed_exported_frames = true;
    bool perturb_oscillation_boost_cells_enabled = false;
    bool perturb_oscillation_boost_trash_enabled = false;
    float perturb_oscillation_warmup_fraction = 0.30f;
    int perturb_oscillation_window = 12;
    int perturb_oscillation_min_samples = 8;
    float perturb_oscillation_sign_change_ratio = 0.60f;
    float perturb_oscillation_boost_ratio = 1.50f;
    float perturb_oscillation_max_multiplier = 4.0f;
    bool perturb_oscillation_reset_on_accept = true;
    float perturb_oscillation_small_step_probability = 0.20f;
    float perturb_oscillation_small_step_multiplier = 1.0f;
    bool perturb_oscillation_black_pixel_boost_enabled = false;
    float perturb_oscillation_black_pixel_boost_weight = 1.0f;
    float perturb_debug_cell_brightness = 0.30f;
    int perturb_debug_center_cube_radius = 2;

    // Checkpoint resume (Approach 2): skip frames 0..resume_from-1 and
    // load state from {resume_source_dir}/checkpoints/frame_{resume_from-1:03d}.txt.
    // Set resume_from=0 or -1 to disable. resume_source_dir is the output
    // folder of the run being resumed FROM.
    int resume_from = 0;
    std::string resume_source_dir = "";
    bool cube_pooling_enabled = false;
    bool cube_pooling_cost_comparison_enabled = true;
    int cube_pooling_cube_size = 5;
    std::string cube_pooling_mode = "mean";
    float cube_pooling_top_fraction = 0.10f;
    float cube_pooling_low_fraction = 0.10f;
    float adaptive_background_expand_factor = 1.1f;
    float adaptive_background_top_fraction = 0.4f;
    bool signal_guided_position_enabled = false;
    int signal_guided_box_side_length = 5;
    float signal_guided_min_box_brightness_delta = 0.0f;
    float signal_guided_min_sigma_scale = 0.35f;
    float signal_guided_sigma_range_multiplier = 1.0f;
    float signal_guided_initial_bright_fraction = 0.70f;
    float signal_guided_recursive_bright_fraction = 0.50f;
    int signal_guided_max_recursive_depth = 2;
    bool signal_map_enabled = true;
    float signal_map_blur_sigma = 2.5f;
    int signal_map_max_iterations = 15;
    float signal_map_bright_center_percentile = 0.0f;
    float signal_map_epsilon = 1e-6f;
    bool signal_map_perturb_guidance_enabled = true;
    float signal_map_cell_radius_scale = 1.2f;
    float signal_map_min_gradient_norm = 1e-6f;
    float signal_map_direction_probability_boost = 0.5f;
    float signal_map_opposing_move_damping = 0.0f;
    float signal_map_guide_strength = 0.0f;

    // Asymmetric L2 cost weight (Fix E). Per-voxel squared error is
    // multiplied by this factor when synth > real (cell covers darker
    // image region). When synth < real (cell undershoots bright region),
    // the unweighted squared error is used. 1.0 = symmetric L2 (disabled).
    // Typical: 2.0 - 4.0. Makes "parent covering dark valley between two
    // daughters" always cost more than "two daughters covering bright
    // blobs," so split-vs-no-split cost comparison is deterministic on
    // bright-coverage geometry.
    float asymmetric_cost_weight = 1.0f;
    // Minimum overshoot (synth - real) to trigger asymK amplification.
    // Below this threshold, overshoot is penalized at 1x (symmetric) —
    // treats small boundary rendering artifacts as noise. Above, the
    // full asymK applies. Eliminates double-boundary bias where two
    // daughters' boundary artifacts cost more than one parent's.
    float asymmetric_cost_threshold = 0.03f;

    // Static-Voronoi cost territory (2026-04-21). When true, each pixel in
    // a cell's bbox contributes to that cell's image cost only if the pixel
    // is closer to THIS cell's snap-anchor than to any other cell's snap-
    // anchor. Anchors are captured once per frame from previousSnapshots
    // (snap position, held fixed for the whole frame), so the Voronoi
    // boundary does NOT shift with the perturbed cell — unlike the earlier
    // live-center Voronoi attempt, this preserves the snap-anchor drift
    // penalty because a cell's own claim-region stays put even when the
    // cell moves. Prevents bloat-induced territory annexation (a511-case):
    // growing cell X to cover pixels assigned to neighbor Y gives zero
    // image-cost improvement, so there is no gradient toward bloat.
    // Rebuilt at frame start and after every split accept.
    //
    // DEFAULT OFF (2026-04-21): when enabled, cells deform to match their
    // Voronoi territory geometry — a cell surrounded by neighbors sits in a
    // polygonal wedge, and with its cost restricted to that wedge it
    // elongates to match. High elongation triggers early false-positive
    // splits (observed: e3d03 FP at f4 on 2026-04-21 with factor=static).
    // Keep disabled until the replacement "additive bleed penalty" design
    // lands — that version adds a penalty for ellipsoid volume outside own
    // territory WITHOUT replacing image cost, so shape fitting is preserved
    // and bloat is still suppressed.
    bool voronoi_cost_enabled = false;

    // Additive Voronoi bleed penalty (2026-04-21 — the fundamental bloat
    // fix). For each perturbation, we add:
    //   penalty = voronoi_bleed_penalty_weight × (count of voxels inside
    //             this cell's ellipsoid that are assigned to ANOTHER cell
    //             in the snap-anchored Voronoi map)
    // to the cost. This is ADDITIVE — it does NOT replace image cost, so
    // the normal brightness-fitting gradient is intact. But growing into
    // a neighbor's territory costs extra (proportional to the volume of
    // intrusion), so the Monte Carlo optimizer no longer has a free lunch
    // by annexing neighbor pixels.
    //
    // Why additive not replacement: the earlier replacement-cost approach
    // (voronoi_cost_enabled above) distorted cell shapes to match polygonal
    // territories → premature false splits. Additive only adds cost where
    // intrusion happens; cells still fit their own bright regions normally.
    //
    // Three pathologies directly addressed:
    //   (1) Bloat / neighbor-particle capture — expansion into neighbor
    //       territory incurs roughly quadratic growth in bleed.
    //   (2) False-positive splits — cells that would have bloated to
    //       trigger premature split-attempts now stay at normal size.
    //   (3) Cascading missed splits — FP daughters stop appearing, so
    //       they no longer block neighbor split attempts via the bio-gate
    //       "buried_in" check.
    //
    // Weight tuning: bleed counts are O(10k) for a moderately-bloating
    // cell (radius 40 in xy, 20 in z). With weight 0.5 that's 5k cost —
    // comparable to asymmetric L2 image cost per voxel times a few
    // percent of the cell volume. Tune up if bloat slips through; down
    // if legitimate growth is resisted.
    bool voronoi_bleed_penalty_enabled = true;
    float voronoi_bleed_penalty_weight = 0.5f;

    // Runtime parallelism for independent z-slice work. Keep the YAML default
    // conservative for laptop runs; OpenLab jobs can override it with
    // CELLUNIVERSE_THREADS after Slurm grants the requested CPU allocation.
    int parallel_threads = 1;
    int parallel_min_slices = 8;

    // How initial CSV z coordinates should be interpreted.
    // auto: resume CSVs with theta columns are already in optimizer z space;
    // raw: CSV z is raw TIFF/GT slice index and must be multiplied by z_scaling;
    // scaled: CSV z is already in interpolated optimizer z space.
    std::string initial_z_space = "auto";

    // Constructor with default values
    SimulationConfig() : iterations_per_cell(0),
                         z_scaling(1.0), blur_sigma(0.0f), z_slices(-1) {
    }
    void explodeConfig(const YAML::Node& node) {
        iterations_per_cell = node["iterations_per_cell"].as<int>();
        if (node["signal_guided_iterations_per_cell"]) signal_guided_iterations_per_cell = node["signal_guided_iterations_per_cell"].as<int>();
        if (node["random_iterations_per_cell"]) random_iterations_per_cell = node["random_iterations_per_cell"].as<int>();
        if (node["random_seed"]) random_seed = node["random_seed"].as<std::string>();
        z_scaling = node["z_scaling"].as<float>();
        blur_sigma = node["blur_sigma"].as<float>();
        if (node["preprocess_mode"]) preprocess_mode = node["preprocess_mode"].as<std::string>();
        if (node["light_preprocess_gamma"]) light_preprocess_gamma = node["light_preprocess_gamma"].as<float>();
        if (node["iterative_penalty"]) iterative_penalty = node["iterative_penalty"].as<float>();
        if (node["iterative_penalty_range"]) iterative_penalty_range = node["iterative_penalty_range"].as<float>();
        if (node["iterative_reward_gate"]) iterative_reward_gate = node["iterative_reward_gate"].as<float>();
        if (node["iterative_reward_gate_step"]) iterative_reward_gate_step = node["iterative_reward_gate_step"].as<float>();
        if (node["iterative_reward_gate_min"]) iterative_reward_gate_min = node["iterative_reward_gate_min"].as<float>();
        if (node["iterative_reward"]) iterative_reward = node["iterative_reward"].as<float>();
        if (node["iterative_reward_gate_learning_rate"]) iterative_reward_gate_learning_rate = node["iterative_reward_gate_learning_rate"].as<float>();
        if (node["iterative_reward_gate_min_probability"]) iterative_reward_gate_min_probability = node["iterative_reward_gate_min_probability"].as<float>();
        if (node["iterative_no_improvement_patience"]) iterative_no_improvement_patience = node["iterative_no_improvement_patience"].as<int>();
        if (node["iterative_score_explosion_threshold"]) iterative_score_explosion_threshold = node["iterative_score_explosion_threshold"].as<float>();
        if (node["iterative_candidate_max_mean"]) iterative_candidate_max_mean = node["iterative_candidate_max_mean"].as<float>();
        if (node["iterative_candidate_max_saturated_fraction"]) iterative_candidate_max_saturated_fraction = node["iterative_candidate_max_saturated_fraction"].as<float>();
        if (node["iterative_reward_gate_seed"]) iterative_reward_gate_seed = node["iterative_reward_gate_seed"].as<int>();
        if (node["iterative_score_max"]) iterative_score_max = node["iterative_score_max"].as<float>();
        if (node["iterative_score_target_tolerance"]) iterative_score_target_tolerance = node["iterative_score_target_tolerance"].as<float>();
        if (node["iterative_max_count"]) iterative_max_count = node["iterative_max_count"].as<int>();
        if (node["iterative_improvement_tolerance"]) iterative_improvement_tolerance = node["iterative_improvement_tolerance"].as<float>();
        if (node["iterative_score_percentile"]) iterative_score_percentile = node["iterative_score_percentile"].as<float>();
        if (node["contrast_structure_threshold"]) contrast_structure_threshold = node["contrast_structure_threshold"].as<float>();
        if (node["contrast_background_floor"]) contrast_background_floor = node["contrast_background_floor"].as<float>();
        if (node["contrast_bright_fraction"]) contrast_bright_fraction = node["contrast_bright_fraction"].as<float>();
        if (node["contrast_brightness_weight"]) contrast_brightness_weight = node["contrast_brightness_weight"].as<float>();
        if (node["contrast_window_radius_step"]) contrast_window_radius_step = node["contrast_window_radius_step"].as<float>();
        if (node["contrast_penalty_min_radius_scale"]) contrast_penalty_min_radius_scale = node["contrast_penalty_min_radius_scale"].as<float>();
        if (node["contrast_reward_weight"]) contrast_reward_weight = node["contrast_reward_weight"].as<float>();
        if (node["contrast_penalty_weight"]) contrast_penalty_weight = node["contrast_penalty_weight"].as<float>();
        if (node["contrast_eps"]) contrast_eps = node["contrast_eps"].as<float>();
        if (node["frame_intensity_normalization_enabled"]) frame_intensity_normalization_enabled = node["frame_intensity_normalization_enabled"].as<bool>();
        if (node["frame_intensity_percentile_exclude_zeros"]) frame_intensity_percentile_exclude_zeros = node["frame_intensity_percentile_exclude_zeros"].as<bool>();
        if (node["frame_intensity_scale_low_percentile"]) frame_intensity_scale_low_percentile = node["frame_intensity_scale_low_percentile"].as<float>();
        if (node["frame_intensity_scale_high_percentile"]) frame_intensity_scale_high_percentile = node["frame_intensity_scale_high_percentile"].as<float>();
        if (node["frame_intensity_hard_max"]) frame_intensity_hard_max = node["frame_intensity_hard_max"].as<float>();
        if (node["edge_brightness_alignment_enabled"]) edge_brightness_alignment_enabled = node["edge_brightness_alignment_enabled"].as<bool>();
        if (node["edge_brightness_alignment_xy_margin"]) edge_brightness_alignment_xy_margin = node["edge_brightness_alignment_xy_margin"].as<int>();
        if (node["edge_brightness_alignment_left_offset"]) edge_brightness_alignment_left_offset = node["edge_brightness_alignment_left_offset"].as<int>();
        if (node["edge_brightness_alignment_right_offset"]) edge_brightness_alignment_right_offset = node["edge_brightness_alignment_right_offset"].as<int>();
        if (node["edge_brightness_alignment_top_offset"]) edge_brightness_alignment_top_offset = node["edge_brightness_alignment_top_offset"].as<int>();
        if (node["edge_brightness_alignment_bottom_offset"]) edge_brightness_alignment_bottom_offset = node["edge_brightness_alignment_bottom_offset"].as<int>();
        if (node["edge_brightness_alignment_max_shift"]) edge_brightness_alignment_max_shift = node["edge_brightness_alignment_max_shift"].as<float>();
        if (node["post_alignment_black_threshold"]) post_alignment_black_threshold = node["post_alignment_black_threshold"].as<float>();
        if (node["post_alignment_black_percentile"]) post_alignment_black_percentile = node["post_alignment_black_percentile"].as<float>();
        if (node["post_alignment_chunk_blackoff_enabled"]) post_alignment_chunk_blackoff_enabled = node["post_alignment_chunk_blackoff_enabled"].as<bool>();
        if (node["post_alignment_chunk_target_count"]) post_alignment_chunk_target_count = node["post_alignment_chunk_target_count"].as<int>();
        if (node["post_alignment_chunk_min_size"]) post_alignment_chunk_min_size = node["post_alignment_chunk_min_size"].as<int>();
        if (node["post_alignment_chunk_max_size"]) post_alignment_chunk_max_size = node["post_alignment_chunk_max_size"].as<int>();
        if (node["post_alignment_chunk_percentile_step"]) post_alignment_chunk_percentile_step = node["post_alignment_chunk_percentile_step"].as<float>();
        if (node["post_alignment_chunk_max_percentile"]) post_alignment_chunk_max_percentile = node["post_alignment_chunk_max_percentile"].as<float>();
        if (node["post_alignment_chunk_non_improvement_patience"]) post_alignment_chunk_non_improvement_patience = node["post_alignment_chunk_non_improvement_patience"].as<int>();
        if (node["post_alignment_chunk_disable_below_count"]) post_alignment_chunk_disable_below_count = node["post_alignment_chunk_disable_below_count"].as<int>();
        if (node["post_alignment_chunk_detector_threads"]) post_alignment_chunk_detector_threads = node["post_alignment_chunk_detector_threads"].as<int>();
        if (node["post_alignment_tiny_particle_removal_enabled"]) post_alignment_tiny_particle_removal_enabled = node["post_alignment_tiny_particle_removal_enabled"].as<bool>();
        if (node["preprocess_radius_batch_size"]) preprocess_radius_batch_size = node["preprocess_radius_batch_size"].as<int>();
        if (node["post_process_blur_sigma"]) post_process_blur_sigma = node["post_process_blur_sigma"].as<float>();
        if (node["post_process_final_blur_sigma"]) post_process_final_blur_sigma = node["post_process_final_blur_sigma"].as<float>();
        if (node["post_process_final_direct_weight"]) post_process_final_direct_weight = node["post_process_final_direct_weight"].as<float>();
        if (node["post_process_final_direct_amplification"]) post_process_final_direct_amplification = node["post_process_final_direct_amplification"].as<float>();
        if (node["post_process_final_blurred_amplification"]) post_process_final_blurred_amplification = node["post_process_final_blurred_amplification"].as<float>();
        if (node["post_alignment_final_blur_sigma"]) post_alignment_final_blur_sigma = node["post_alignment_final_blur_sigma"].as<float>();
        if (node["export_preprocessed_images"]) export_preprocessed_images = node["export_preprocessed_images"].as<bool>();
        if (node["export_signal_debug_images"]) export_signal_debug_images = node["export_signal_debug_images"].as<bool>();
        if (node["export_perturb_debug_images"]) export_perturb_debug_images = node["export_perturb_debug_images"].as<bool>();
        if (node["export_perturb_cell_center_debug_images"]) export_perturb_cell_center_debug_images = node["export_perturb_cell_center_debug_images"].as<bool>();
        if (node["export_frame_png"]) export_frame_png = node["export_frame_png"].as<bool>();
        if (node["export_frame_tiff"]) export_frame_tiff = node["export_frame_tiff"].as<bool>();
        if (node["export_frame_tiff_compression_enabled"]) export_frame_tiff_compression_enabled = node["export_frame_tiff_compression_enabled"].as<bool>();
        if (node["export_frame_tiff_compression"]) export_frame_tiff_compression = std::max(1, node["export_frame_tiff_compression"].as<int>());
        if (node["quit_after_preprocessing"]) quit_after_preprocessing = node["quit_after_preprocessing"].as<bool>();
        if (node["enable_lineage_tree_window"]) enable_lineage_tree_window = node["enable_lineage_tree_window"].as<bool>();
        if (node["lineage_tree_window"]) enable_lineage_tree_window = node["lineage_tree_window"].as<bool>();
        if (node["prepare_analyze_one_frame"]) prepare_analyze_one_frame = node["prepare_analyze_one_frame"].as<bool>();
        if (node["release_analyzed_exported_frames"]) release_analyzed_exported_frames = node["release_analyzed_exported_frames"].as<bool>();
        if (node["perturb_oscillation_boost_cells_enabled"]) perturb_oscillation_boost_cells_enabled = node["perturb_oscillation_boost_cells_enabled"].as<bool>();
        if (node["perturb_oscillation_boost_trash_enabled"]) perturb_oscillation_boost_trash_enabled = node["perturb_oscillation_boost_trash_enabled"].as<bool>();
        if (node["perturb_oscillation_warmup_fraction"]) perturb_oscillation_warmup_fraction = node["perturb_oscillation_warmup_fraction"].as<float>();
        if (node["perturb_oscillation_window"]) perturb_oscillation_window = node["perturb_oscillation_window"].as<int>();
        if (node["perturb_oscillation_min_samples"]) perturb_oscillation_min_samples = node["perturb_oscillation_min_samples"].as<int>();
        if (node["perturb_oscillation_sign_change_ratio"]) perturb_oscillation_sign_change_ratio = node["perturb_oscillation_sign_change_ratio"].as<float>();
        if (node["perturb_oscillation_boost_ratio"]) perturb_oscillation_boost_ratio = node["perturb_oscillation_boost_ratio"].as<float>();
        if (node["perturb_oscillation_max_multiplier"]) perturb_oscillation_max_multiplier = node["perturb_oscillation_max_multiplier"].as<float>();
        if (node["perturb_oscillation_reset_on_accept"]) perturb_oscillation_reset_on_accept = node["perturb_oscillation_reset_on_accept"].as<bool>();
        if (node["perturb_oscillation_small_step_probability"]) perturb_oscillation_small_step_probability = node["perturb_oscillation_small_step_probability"].as<float>();
        if (node["perturb_oscillation_small_step_multiplier"]) perturb_oscillation_small_step_multiplier = node["perturb_oscillation_small_step_multiplier"].as<float>();
        if (node["perturb_oscillation_black_pixel_boost_enabled"]) perturb_oscillation_black_pixel_boost_enabled = node["perturb_oscillation_black_pixel_boost_enabled"].as<bool>();
        if (node["perturb_oscillation_black_pixel_boost_weight"]) perturb_oscillation_black_pixel_boost_weight = node["perturb_oscillation_black_pixel_boost_weight"].as<float>();
        if (node["perturb_debug_cell_brightness"]) perturb_debug_cell_brightness = node["perturb_debug_cell_brightness"].as<float>();
        if (node["perturb_debug_center_cube_radius"]) perturb_debug_center_cube_radius = node["perturb_debug_center_cube_radius"].as<int>();
        if (node["resume_from"]) resume_from = node["resume_from"].as<int>();
        if (node["resume_source_dir"]) resume_source_dir = node["resume_source_dir"].as<std::string>();
        if (node["cube_pooling_enabled"]) cube_pooling_enabled = node["cube_pooling_enabled"].as<bool>();
        if (node["cube_pooling_cost_comparison_enabled"]) cube_pooling_cost_comparison_enabled = node["cube_pooling_cost_comparison_enabled"].as<bool>();
        if (node["cube_pooling_cube_size"]) cube_pooling_cube_size = node["cube_pooling_cube_size"].as<int>();
        if (node["cube_pooling_mode"]) cube_pooling_mode = node["cube_pooling_mode"].as<std::string>();
        if (node["cube_pooling_top_fraction"]) cube_pooling_top_fraction = node["cube_pooling_top_fraction"].as<float>();
        if (node["cube_pooling_low_fraction"]) cube_pooling_low_fraction = node["cube_pooling_low_fraction"].as<float>();
        if (node["adaptive_background_expand_factor"]) adaptive_background_expand_factor = node["adaptive_background_expand_factor"].as<float>();
        if (node["adaptive_background_top_fraction"]) adaptive_background_top_fraction = node["adaptive_background_top_fraction"].as<float>();
        if (node["signal_guided_position_enabled"]) signal_guided_position_enabled = node["signal_guided_position_enabled"].as<bool>();
        if (node["signal_guided_box_side_length"]) signal_guided_box_side_length = node["signal_guided_box_side_length"].as<int>();
        if (node["signal_guided_min_box_brightness_delta"]) signal_guided_min_box_brightness_delta = node["signal_guided_min_box_brightness_delta"].as<float>();
        if (node["signal_guided_min_sigma_scale"]) signal_guided_min_sigma_scale = node["signal_guided_min_sigma_scale"].as<float>();
        if (node["signal_guided_sigma_range_multiplier"]) signal_guided_sigma_range_multiplier = node["signal_guided_sigma_range_multiplier"].as<float>();
        if (node["signal_guided_initial_bright_fraction"]) signal_guided_initial_bright_fraction = node["signal_guided_initial_bright_fraction"].as<float>();
        if (node["signal_guided_recursive_bright_fraction"]) signal_guided_recursive_bright_fraction = node["signal_guided_recursive_bright_fraction"].as<float>();
        if (node["signal_guided_max_recursive_depth"]) signal_guided_max_recursive_depth = node["signal_guided_max_recursive_depth"].as<int>();
        if (node["signal_map_enabled"]) signal_map_enabled = node["signal_map_enabled"].as<bool>();
        if (node["signal_map_blur_sigma"]) signal_map_blur_sigma = node["signal_map_blur_sigma"].as<float>();
        if (node["signal_map_max_iterations"]) signal_map_max_iterations = node["signal_map_max_iterations"].as<int>();
        if (node["signal_map_bright_center_percentile"]) signal_map_bright_center_percentile = node["signal_map_bright_center_percentile"].as<float>();
        if (node["signal_map_epsilon"]) signal_map_epsilon = node["signal_map_epsilon"].as<float>();
        if (node["signal_map_perturb_guidance_enabled"]) signal_map_perturb_guidance_enabled = node["signal_map_perturb_guidance_enabled"].as<bool>();
        if (node["signal_map_cell_radius_scale"]) signal_map_cell_radius_scale = node["signal_map_cell_radius_scale"].as<float>();
        if (node["signal_map_min_gradient_norm"]) signal_map_min_gradient_norm = node["signal_map_min_gradient_norm"].as<float>();
        if (node["signal_map_direction_probability_boost"]) signal_map_direction_probability_boost = node["signal_map_direction_probability_boost"].as<float>();
        if (node["signal_map_opposing_move_damping"]) signal_map_opposing_move_damping = node["signal_map_opposing_move_damping"].as<float>();
        if (node["signal_map_guide_strength"]) signal_map_guide_strength = node["signal_map_guide_strength"].as<float>();
        if (node["asymmetric_cost_weight"]) asymmetric_cost_weight = node["asymmetric_cost_weight"].as<float>();
        if (node["asymmetric_cost_threshold"]) asymmetric_cost_threshold = node["asymmetric_cost_threshold"].as<float>();
        if (node["voronoi_cost_enabled"]) voronoi_cost_enabled = node["voronoi_cost_enabled"].as<bool>();
        if (node["voronoi_bleed_penalty_enabled"]) voronoi_bleed_penalty_enabled = node["voronoi_bleed_penalty_enabled"].as<bool>();
        if (node["voronoi_bleed_penalty_weight"]) voronoi_bleed_penalty_weight = node["voronoi_bleed_penalty_weight"].as<float>();
        if (node["parallel_threads"]) parallel_threads = node["parallel_threads"].as<int>();
        if (node["parallel_min_slices"]) parallel_min_slices = node["parallel_min_slices"].as<int>();
        if (node["initial_z_space"]) initial_z_space = node["initial_z_space"].as<std::string>();
        parallel_threads = std::max(1, parallel_threads);
        parallel_min_slices = std::max(1, parallel_min_slices);
        if (initial_z_space != "auto" &&
            initial_z_space != "raw" &&
            initial_z_space != "scaled") {
            throw std::invalid_argument("simulation.initial_z_space must be one of: auto, raw, scaled");
        }
        if (preprocess_mode != "iterative" &&
            preprocess_mode != "light" &&
            preprocess_mode != "none") {
            throw std::invalid_argument("simulation.preprocess_mode must be one of: iterative, light, none");
        }
        light_preprocess_gamma = std::max(0.01f, light_preprocess_gamma);
    }
    void printConfig() const {
        std::cout << "Simulation Config\n";
        std::cout << "iterations_per_cell: " << iterations_per_cell << '\n';
        std::cout << "signal_guided_iterations_per_cell: " << signal_guided_iterations_per_cell << '\n';
        std::cout << "random_iterations_per_cell: " << random_iterations_per_cell << '\n';
        std::cout << "random_seed: " << (random_seed.empty() ? "<auto_random_device>" : random_seed) << '\n';
        std::cout << "z_scaling: " << z_scaling << '\n';
        std::cout << "blur_sigma: " << blur_sigma << '\n';
        std::cout << "preprocess_mode: " << preprocess_mode << '\n';
        std::cout << "light_preprocess_gamma: " << light_preprocess_gamma << '\n';
        std::cout << "iterative_penalty: " << iterative_penalty << '\n';
        std::cout << "iterative_penalty_range: " << iterative_penalty_range << '\n';
        std::cout << "iterative_reward_gate: " << iterative_reward_gate << '\n';
        std::cout << "iterative_reward_gate_step: " << iterative_reward_gate_step << '\n';
        std::cout << "iterative_reward_gate_min: " << iterative_reward_gate_min << '\n';
        std::cout << "iterative_reward: " << iterative_reward << '\n';
        std::cout << "iterative_reward_gate_learning_rate: " << iterative_reward_gate_learning_rate << '\n';
        std::cout << "iterative_reward_gate_min_probability: " << iterative_reward_gate_min_probability << '\n';
        std::cout << "iterative_no_improvement_patience: " << iterative_no_improvement_patience << '\n';
        std::cout << "iterative_score_explosion_threshold: " << iterative_score_explosion_threshold << '\n';
        std::cout << "iterative_candidate_max_mean: " << iterative_candidate_max_mean << '\n';
        std::cout << "iterative_candidate_max_saturated_fraction: " << iterative_candidate_max_saturated_fraction << '\n';
        std::cout << "iterative_reward_gate_seed: " << iterative_reward_gate_seed << '\n';
        std::cout << "iterative_score_max: " << iterative_score_max << '\n';
        std::cout << "iterative_score_target_tolerance: " << iterative_score_target_tolerance << '\n';
        std::cout << "iterative_max_count: " << iterative_max_count << '\n';
        std::cout << "iterative_improvement_tolerance: " << iterative_improvement_tolerance << '\n';
        std::cout << "iterative_score_percentile: " << iterative_score_percentile << '\n';
        std::cout << "contrast_structure_threshold: " << contrast_structure_threshold << '\n';
        std::cout << "contrast_background_floor: " << contrast_background_floor << '\n';
        std::cout << "contrast_bright_fraction: " << contrast_bright_fraction << '\n';
        std::cout << "contrast_brightness_weight: " << contrast_brightness_weight << '\n';
        std::cout << "contrast_window_radius_step: " << contrast_window_radius_step << '\n';
        std::cout << "contrast_penalty_min_radius_scale: " << contrast_penalty_min_radius_scale << '\n';
        std::cout << "contrast_reward_weight: " << contrast_reward_weight << '\n';
        std::cout << "contrast_penalty_weight: " << contrast_penalty_weight << '\n';
        std::cout << "contrast_eps: " << contrast_eps << '\n';
        std::cout << "frame_intensity_normalization_enabled: " << frame_intensity_normalization_enabled << '\n';
        std::cout << "frame_intensity_percentile_exclude_zeros: " << frame_intensity_percentile_exclude_zeros << '\n';
        std::cout << "frame_intensity_scale_low_percentile: " << frame_intensity_scale_low_percentile << '\n';
        std::cout << "frame_intensity_scale_high_percentile: " << frame_intensity_scale_high_percentile << '\n';
        std::cout << "frame_intensity_hard_max: " << frame_intensity_hard_max << '\n';
        std::cout << "edge_brightness_alignment_enabled: " << edge_brightness_alignment_enabled << '\n';
        std::cout << "edge_brightness_alignment_xy_margin: " << edge_brightness_alignment_xy_margin << '\n';
        std::cout << "edge_brightness_alignment_left_offset: " << edge_brightness_alignment_left_offset << '\n';
        std::cout << "edge_brightness_alignment_right_offset: " << edge_brightness_alignment_right_offset << '\n';
        std::cout << "edge_brightness_alignment_top_offset: " << edge_brightness_alignment_top_offset << '\n';
        std::cout << "edge_brightness_alignment_bottom_offset: " << edge_brightness_alignment_bottom_offset << '\n';
        std::cout << "edge_brightness_alignment_max_shift: " << edge_brightness_alignment_max_shift << '\n';
        std::cout << "post_alignment_black_threshold: " << post_alignment_black_threshold << '\n';
        std::cout << "post_alignment_black_percentile: " << post_alignment_black_percentile << '\n';
        std::cout << "post_alignment_chunk_blackoff_enabled: " << post_alignment_chunk_blackoff_enabled << '\n';
        std::cout << "post_alignment_chunk_target_count: " << post_alignment_chunk_target_count << '\n';
        std::cout << "post_alignment_chunk_min_size: " << post_alignment_chunk_min_size << '\n';
        std::cout << "post_alignment_chunk_max_size: " << post_alignment_chunk_max_size << '\n';
        std::cout << "post_alignment_chunk_percentile_step: " << post_alignment_chunk_percentile_step << '\n';
        std::cout << "post_alignment_chunk_max_percentile: " << post_alignment_chunk_max_percentile << '\n';
        std::cout << "post_alignment_chunk_non_improvement_patience: " << post_alignment_chunk_non_improvement_patience << '\n';
        std::cout << "post_alignment_chunk_disable_below_count: " << post_alignment_chunk_disable_below_count << '\n';
        std::cout << "post_alignment_chunk_detector_threads: " << post_alignment_chunk_detector_threads << '\n';
        std::cout << "post_alignment_tiny_particle_removal_enabled: " << post_alignment_tiny_particle_removal_enabled << '\n';
        std::cout << "preprocess_radius_batch_size: " << preprocess_radius_batch_size << '\n';
        std::cout << "post_process_blur_sigma: " << post_process_blur_sigma << '\n';
        std::cout << "post_process_final_blur_sigma: " << post_process_final_blur_sigma << '\n';
        std::cout << "post_process_final_direct_weight: " << post_process_final_direct_weight << '\n';
        std::cout << "post_process_final_direct_amplification: " << post_process_final_direct_amplification << '\n';
        std::cout << "post_process_final_blurred_amplification: " << post_process_final_blurred_amplification << '\n';
        std::cout << "post_alignment_final_blur_sigma: " << post_alignment_final_blur_sigma << '\n';
        std::cout << "export_preprocessed_images: " << export_preprocessed_images << '\n';
        std::cout << "export_signal_debug_images: " << export_signal_debug_images << '\n';
        std::cout << "export_perturb_debug_images: " << export_perturb_debug_images << '\n';
        std::cout << "export_perturb_cell_center_debug_images: " << export_perturb_cell_center_debug_images << '\n';
        std::cout << "export_frame_png: " << export_frame_png << '\n';
        std::cout << "export_frame_tiff: " << export_frame_tiff << '\n';
        std::cout << "export_frame_tiff_compression_enabled: " << export_frame_tiff_compression_enabled << '\n';
        std::cout << "export_frame_tiff_compression: " << export_frame_tiff_compression << '\n';
        std::cout << "quit_after_preprocessing: " << quit_after_preprocessing << '\n';
        std::cout << "enable_lineage_tree_window: " << enable_lineage_tree_window << '\n';
        std::cout << "prepare_analyze_one_frame: " << prepare_analyze_one_frame << '\n';
        std::cout << "release_analyzed_exported_frames: " << release_analyzed_exported_frames << '\n';
        std::cout << "perturb_oscillation_boost_cells_enabled: " << perturb_oscillation_boost_cells_enabled << '\n';
        std::cout << "perturb_oscillation_boost_trash_enabled: " << perturb_oscillation_boost_trash_enabled << '\n';
        std::cout << "perturb_oscillation_warmup_fraction: " << perturb_oscillation_warmup_fraction << '\n';
        std::cout << "perturb_oscillation_window: " << perturb_oscillation_window << '\n';
        std::cout << "perturb_oscillation_min_samples: " << perturb_oscillation_min_samples << '\n';
        std::cout << "perturb_oscillation_sign_change_ratio: " << perturb_oscillation_sign_change_ratio << '\n';
        std::cout << "perturb_oscillation_boost_ratio: " << perturb_oscillation_boost_ratio << '\n';
        std::cout << "perturb_oscillation_max_multiplier: " << perturb_oscillation_max_multiplier << '\n';
        std::cout << "perturb_oscillation_reset_on_accept: " << perturb_oscillation_reset_on_accept << '\n';
        std::cout << "perturb_oscillation_small_step_probability: " << perturb_oscillation_small_step_probability << '\n';
        std::cout << "perturb_oscillation_small_step_multiplier: " << perturb_oscillation_small_step_multiplier << '\n';
        std::cout << "perturb_oscillation_black_pixel_boost_enabled: " << perturb_oscillation_black_pixel_boost_enabled << '\n';
        std::cout << "perturb_oscillation_black_pixel_boost_weight: " << perturb_oscillation_black_pixel_boost_weight << '\n';
        std::cout << "perturb_debug_cell_brightness: " << perturb_debug_cell_brightness << '\n';
        std::cout << "perturb_debug_center_cube_radius: " << perturb_debug_center_cube_radius << '\n';
        std::cout << "cube_pooling_enabled: " << cube_pooling_enabled << '\n';
        std::cout << "cube_pooling_cost_comparison_enabled: " << cube_pooling_cost_comparison_enabled << '\n';
        std::cout << "cube_pooling_cube_size: " << cube_pooling_cube_size << '\n';
        std::cout << "cube_pooling_mode: " << cube_pooling_mode << '\n';
        std::cout << "cube_pooling_top_fraction: " << cube_pooling_top_fraction << '\n';
        std::cout << "cube_pooling_low_fraction: " << cube_pooling_low_fraction << '\n';
        std::cout << "adaptive_background_expand_factor: " << adaptive_background_expand_factor << '\n';
        std::cout << "adaptive_background_top_fraction: " << adaptive_background_top_fraction << '\n';
        std::cout << "signal_guided_position_enabled: " << signal_guided_position_enabled << '\n';
        std::cout << "signal_guided_box_side_length: " << signal_guided_box_side_length << '\n';
        std::cout << "signal_guided_min_box_brightness_delta: " << signal_guided_min_box_brightness_delta << '\n';
        std::cout << "signal_guided_min_sigma_scale: " << signal_guided_min_sigma_scale << '\n';
        std::cout << "signal_guided_sigma_range_multiplier: " << signal_guided_sigma_range_multiplier << '\n';
        std::cout << "signal_guided_initial_bright_fraction: " << signal_guided_initial_bright_fraction << '\n';
        std::cout << "signal_guided_recursive_bright_fraction: " << signal_guided_recursive_bright_fraction << '\n';
        std::cout << "signal_guided_max_recursive_depth: " << signal_guided_max_recursive_depth << '\n';
        std::cout << "signal_map_enabled: " << signal_map_enabled << '\n';
        std::cout << "signal_map_blur_sigma: " << signal_map_blur_sigma << '\n';
        std::cout << "signal_map_max_iterations: " << signal_map_max_iterations << '\n';
        std::cout << "signal_map_bright_center_percentile: " << signal_map_bright_center_percentile << '\n';
        std::cout << "signal_map_perturb_guidance_enabled: " << signal_map_perturb_guidance_enabled << '\n';
        std::cout << "signal_map_cell_radius_scale: " << signal_map_cell_radius_scale << '\n';
        std::cout << "signal_map_direction_probability_boost: " << signal_map_direction_probability_boost << '\n';
        std::cout << "parallel_threads: " << parallel_threads << '\n';
        std::cout << "parallel_min_slices: " << parallel_min_slices << '\n';
        std::cout << "initial_z_space: " << initial_z_space << '\n';
        std::cout << "z_slices: " << z_slices << std::endl;
    }
};

class ProbabilityConfig {
public:
    // ---- Triaxial pipeline fields (2026-04-11 redesign) ----
    float P_split_base = 0.03f;
    float P_split_max = 0.5f;

    float overlap_penalty_weight = 500.0f;
    float split_cost = 80.0f;
    // Proportional split cost: threshold = max(split_cost, fraction × baselineImageCost).
    // 0.0 = disabled (use fixed split_cost only). Typical: 0.03 = split must
    // improve cost by at least 3% of the baseline to accept.
    float split_cost_fraction = 0.0f;
    // Optional rescue for visually strong split bridges whose bbox image cost
    // is worse than the live single-parent baseline.
    bool split_bridge_cost_rescue_enabled = false;
    float split_bridge_cost_rescue_max_positive_fraction = 0.20f;
    float split_bridge_cost_rescue_max_valley_ratio = 0.40f;
    float split_bridge_cost_rescue_max_gap_density = 0.05f;
    // false keeps the original one-sided bridge rescue behavior, where the
    // bridge only needs to be darker than the brighter daughter edge. Light
    // preprocessing can enable this stricter check so both daughter sides must
    // show a real valley before a positive cost split is rescued.
    bool split_bridge_cost_rescue_require_two_sided_valley = false;
    // Quadratic position prior weight for perturbCell.
    // penalty = weight × ||cell.pos - snap.pos||²
    // Temporal anchor independent of image evidence. Prevents drift
    // when overlap/bright-neighbor halos would otherwise overpower
    // the image-based snap anchor. Typical: 50.0 (20 px drift = 20K
    // penalty; same scale as bbox image cost).
    float position_prior_weight = 0.0f;
    // Free-motion threshold (px). Drift below this pays no penalty.
    // Above, quadratic penalty: w × (drift - threshold)². 20 px covers
    // the p95 of biological motion in best22 (24 px is the p95 of
    // drift per transition).
    float position_prior_threshold = 20.0f;

    // Hard per-frame velocity cap on cell position drift from snap.
    // Any perturbation proposing a position more than this many voxels
    // from the snap position is rejected outright (not penalized, not
    // clamped — just refused). Complements the soft position_prior
    // penalty: while the prior provides a quadratic pull-back signal,
    // the cap acts as a guardrail against runaway Monte Carlo random
    // walks that the prior fails to stop in time.
    // xy limit is typically smaller (cells move slowly in plane) than
    // z limit (z can have larger per-frame drift from splits or
    // interpolation artifacts). Set to -1 to disable.
    // Recommended: xy=15, z=20 for most datasets. Observed bug case:
    // a510 drifted +18 in z (f41→f42) then +23 (f42→f43) before
    // hitting z=224 ceiling. A z cap of 15 would have blocked both.
    // 2026-04-21 (drop the cap): disabled by default. At 15 vx/frame xy the
    // cap was clipping legit biological motion during early frames (e.g.
    // 1f2ed10d and e3d03 moved 20-27 vx/frame in xy between f3-f6 in
    // perfect_45, hitting the cap and lagging ~5-13 vx per frame → ~28 vx
    // cumulative drift visible as off-center ellipsoids by f5-f6). The
    // position_prior_weight quadratic penalty (non-saturating) remains
    // active and handles late-frame drift without clipping fast biology.
    // Set to > 0 to re-enable.
    float max_perturb_drift_xy = 0.0f;
    float max_perturb_drift_z = 0.0f;

    // Birth-relative growth budget (anti-bloat). A cell's radii are capped
    // at `birthRadii × birth_growth_cap_factor` per axis, BUT only when the
    // cell also shows shape elongation >= birth_growth_cap_elong_threshold.
    // Both conditions must be true to trigger clamping — this catches the
    // classic bloat signature (big radius + elongated, meaning a cell that
    // should have split but merged into one oversize ellipsoid) while
    // leaving healthy growing cells alone.
    //
    // Example tuning (current defaults):
    //   a511 at f37: radius 1.9× birth + elong 2.07 → BOTH conditions met → clamped
    //   e3d03 at f28: radius 1.2× birth + elong 1.83 → radius condition not met → NOT clamped
    //
    // Set factor to 0 or negative to disable.
    float birth_growth_cap_factor = 1.8f;
    float birth_growth_cap_elong_threshold = 1.8f;

    int expected_daughter_pre_pass_iterations = 1;
    // Optional deterministic split scheduling from the image-grounded
    // pre-pass. When enabled, cells whose pre-pass daughter centers are
    // already well separated get exactly one split attempt before the random
    // perturb loop starts. Acceptance still goes through the normal bio,
    // bridge, and cost gates, so this only prevents probability scheduling
    // from missing a strong candidate.
    bool expected_daughter_force_split_enabled = false;
    float expected_daughter_force_min_separation_parent_fraction = 0.0f;
    int expected_daughter_force_min_kept_pixels = 0;

    // Number of candidate placements per split attempt. With two midpoint
    // options (PCA and snapshot) each generating 5 variants (primary + 2
    // rotation + 2 translation), the natural total is 10 per primary
    // direction. Raised from 5 on 2026-04-11 when the dual-midpoint logic
    // was added so both midpoints fit inside the cap.
    int split_candidates_per_attempt = 10;
    int split_candidate_burn_in_iterations = 20;
    // After the K-candidate loop picks a winner, run this many extra
    // perturb iterations on JUST the winning pair of daughters (under the
    // same tight burn-in sigmas) before the bio/cost gates fire. Lets the
    // chosen daughters settle to a refined local optimum without paying
    // the K× cost of longer per-candidate burn-ins.
    int split_final_refine_iterations = 30;
    // Per-cell position calibration pass between the pre-pass and Phase A/B.
    // Each cell gets this many perturbCell iterations with tight position
    // sigmas and ALL radius sigmas forced to 0 so the parent refines its
    // center without collapsing radii onto one incipient daughter.
    // Addresses Phase A/B's tendency to park the parent on one daughter
    // before split attempts fire.
    int split_calibration_iterations_per_cell = 50;
    float split_candidate_rotation_delta_degrees = 8.0f;
    float split_candidate_translation_delta_fraction = 0.2f;

    // Geometry gate for accepted split candidates. This rejects cases where
    // the optimizer makes a low-cost "split" by letting daughters walk far
    // away from the proposed division geometry. The limits are evaluated
    // after daughter refine and before bridge/cost gates.
    bool split_geometry_gate_enabled = true;
    float split_max_daughter_seed_drift_fraction = 1.25f;
    float split_max_daughter_axis_expansion = 1.8f;
    bool split_axis_alignment_gate_enabled = true;
    float split_axis_alignment_sphere_angle_degrees = 120.0f;
    float split_axis_alignment_elongation_shrink = 0.75f;
    float split_axis_alignment_min_angle_degrees = 20.0f;
    bool split_daughter_overlap_gate_enabled = true;
    float split_max_daughter_overlap_fraction = 0.20f;
    float split_daughter_overlap_scale = 1.0f;

    float bio_daughter_size_ratio_max = 1.5f;
    float bio_combined_volume_min_fraction = 0.6f;
    float bio_combined_volume_max_fraction = 1.3f;
    // Optional minimum daughter separation, normalized by the snapshot parent
    // max radius. Disabled at 0.0. This blocks false splits where two
    // daughters sit inside the same parent-sized blob, while allowing true
    // divisions whose daughter centers separate across the parent body.
    float bio_min_daughter_separation_parent_fraction = 0.0f;

    // Single-daughter volume gate. Reject when either daughter's volume
    // exceeds `bio_max_single_daughter_volume_fraction * refParentVolume`.
    // For a real division each daughter is ~0.5 * parent volume. One
    // daughter >0.65 * parent means "one daughter is essentially the
    // parent" — catches asymmetric "mimicking" splits like 1f2ed f4
    // (d2 volume = 0.74 * parent) where one daughter inherits the parent
    // and the other is a small bolt-on.
    float bio_max_single_daughter_volume_fraction = 0.65f;

    // Bridge brightness gate — catches the "two equal-size daughters at
    // parent center covering one continuous cell" pattern that passes
    // every other gate.
    //
    // Reuses the Voronoi-filtered bright-pixel set that PCA already
    // computed for the split attempt. Each pixel is projected onto the
    // split axis (d1→d2), normalized so -1 is d1 center and +1 is d2
    // center. Two independent signals are computed:
    //
    //   gap_density  = fraction of in-range pixels with |t| < 0.3
    //                  (in the middle ~30% of the axis between daughters)
    //   valley_ratio = mean(brightness of gap pixels) /
    //                  mean(brightness of edge pixels at 0.6 < |t| < 1.1)
    //
    // For a real division the dividing groove empties the gap (low
    // density) AND dims it (low ratio). For a fake continuous cell
    // both signals are flat — high density AND ratio ~1.0. The gate
    // fires only when BOTH signals indicate "flat profile", so real
    // divisions with a partial groove still pass.
    float bio_bridge_max_gap_density = 0.18f;
    float bio_bridge_max_valley_ratio = 0.85f;
    // Bridge tier-1: hard rejection threshold on the worst per-daughter
    // valley ratio (gap / min edge). When gap brightness equals or exceeds
    // an edge's brightness, there is no valley at all on that daughter's
    // side and the split is clearly phantom. Applied to
    // max(valleyRatio1, valleyRatio2).
    float bio_bridge_no_valley_hard_threshold = 0.95f;
    // Absolute minimum edge brightness (real-image units above background).
    // Rejects splits where one daughter's edge zone is near-background —
    // a phantom daughter sitting in empty space regardless of ratios.
    // Typical cell cores are 0.1-0.3 above background; 0.05 is ~3× bg noise.
    float bio_bridge_min_edge_brightness_absolute = 0.05f;

    // Multiplier applied to the Ellipsoid x/y/z perturbation sigmas during
    // candidate burn-in. The main-loop sigmas (x=5, y=5, z=8) let daughters
    // wander 15-25 voxels across a 20-iter burn-in, enough to leave the
    // parent footprint. 0.4 scales them to (2, 2, 3.2), limiting drift to
    // refinement distances (<10 voxels) while still letting daughters
    // settle to the local image optimum.
    float split_burn_in_pos_sigma_scale = 0.4f;

    // When true, every cost evaluation for perturbation and split uses
    // a per-cell bbox with Voronoi neighbor exclusion instead of
    // full-image asymmetric L2. Concentrates cost signal, eliminates
    // cross-cell contamination, and runs faster. See
    // `C++/docs/plans/2026-04-14-universal-bbox-cost.md`.
    // Bbox margin = bbox_margin_scale * max(a,b,c) of the cell (D1=3.0).
    bool use_bbox_cost = false;
    float bbox_margin_scale = 3.0f;

    // Per-daughter PCA radius refit in the split refine phase (A1).
    // After positional refine settles both daughters, each daughter runs
    // a short PCA shape fit (using its own built-in radii as the mask)
    // so its aRadius/bRadius/cRadius match the actual blob it covers.
    // Real daughters tighten → lower image cost, widening the cost gap
    // vs false splits where a phantom daughter has no compact cloud
    // to fit. Clamped at `split_daughter_refit_min_radius_fraction *
    // built_radius` to prevent the collapsed-sliver regression.
    // Set to 0 to disable.
    int split_daughter_refit_iterations = 3;
    float split_daughter_refit_min_radius_fraction = 0.6f;
    // Upper cap on post-refit radii: clamp at max * built_radii per axis.
    // Prevents newborn-daughter bloat when the sibling Voronoi boundary
    // is immature and the mask absorbs neighbor/halo pixels. Typically
    // 1.1 (10% over built).
    float split_daughter_refit_max_radius_fraction = 1.1f;
    bool split_daughter_refit_zstack_seed_lock_enabled = false;
    float split_daughter_refit_zstack_seed_lock_min_down_shift = 4.0f;
    float split_daughter_refit_zstack_seed_lock_z_blend = 1.0f;

    // Built-time per-axis radius scale for newly-spawned daughters.
    // Daughter radii = scale × snapshot parent radii.
    //   ∛(0.5) ≈ 0.7937: volume-preserving split (each daughter has half
    //                    the parent's volume; geometric default).
    //   1.0:             daughters as large as parent (covers more
    //                    image material on first cost eval; risk of
    //                    overlap penalty).
    //   0.85 - 0.95:     enlarged daughters — useful when the parent
    //                    PCA fit is tight and you want daughters to
    //                    cover the full real cell extent immediately
    //                    (relies on bio gates to reject if too big).
    //   0.5 - 0.7:       tighter daughters than volume-preserving;
    //                    relies on per-daughter PCA refit (A1) to grow
    //                    them back if the real cell is bigger.
    // Applied per axis equally — daughters keep the parent's aspect ratio
    // before the per-daughter PCA refit re-shapes them.
    float split_daughter_volume_scale = 0.7937f;

    // Post-PCA rescue for false fits where one ellipsoid stretches across
    // two bright blobs with a dark bridge between them. Runs after the
    // per-frame PCA shape fit, before growth caps/reference updates.
    bool pca_bridge_split_enabled = false;
    float pca_bridge_elongation_ratio = 3.0f;
    // Prolate-shape pre-filter (ported from yp_opt_speed 1ec91e7). Reject
    // bridge candidates where the high elongation comes from one collapsed
    // axis instead of a clean rod shape. R=(43,30,12) has long/short=3.58
    // (passes elong gate) but mid/short=2.5 — wedge, not rod, and the
    // bin-analysis "valley" along the long axis is not biological.
    //   long/mid >= pca_bridge_min_long_mid_ratio  → one clearly long axis
    //   mid/short <= pca_bridge_max_mid_short_ratio → two non-long axes
    //                                                 close in size
    // Set either to 0 to disable that half of the gate.
    float pca_bridge_min_long_mid_ratio = 1.35f;
    float pca_bridge_max_mid_short_ratio = 1.35f;
    float pca_bridge_black_threshold = 0.05f;
    float pca_bridge_min_black_fraction = 0.75f;
    float pca_bridge_gap_center_fraction = 0.35f;
    int pca_bridge_profile_bins = 21;
    int pca_bridge_min_gap_bins = 2;
    int pca_bridge_min_side_voxels = 40;
    float pca_bridge_daughter_radius_scale = 2.236f;
    float pca_bridge_min_radius_fraction = 0.35f;
    float pca_bridge_max_radius_fraction = 0.90f;
    float pca_bridge_min_cost_improvement = 0.0f;
    float pca_bridge_overlap_weight = -1.0f;

    ProbabilityConfig() = default;

    void explodeConfig(const YAML::Node& node) {
        if (node["P_split_base"]) P_split_base = node["P_split_base"].as<float>();
        if (node["P_split_max"]) P_split_max = node["P_split_max"].as<float>();
        if (node["overlap_penalty_weight"]) overlap_penalty_weight = node["overlap_penalty_weight"].as<float>();
        if (node["split_cost"]) split_cost = node["split_cost"].as<float>();
        if (node["split_cost_fraction"]) split_cost_fraction = node["split_cost_fraction"].as<float>();
        if (node["split_bridge_cost_rescue_enabled"]) split_bridge_cost_rescue_enabled = node["split_bridge_cost_rescue_enabled"].as<bool>();
        if (node["split_bridge_cost_rescue_max_positive_fraction"]) split_bridge_cost_rescue_max_positive_fraction = node["split_bridge_cost_rescue_max_positive_fraction"].as<float>();
        if (node["split_bridge_cost_rescue_max_valley_ratio"]) split_bridge_cost_rescue_max_valley_ratio = node["split_bridge_cost_rescue_max_valley_ratio"].as<float>();
        if (node["split_bridge_cost_rescue_max_gap_density"]) split_bridge_cost_rescue_max_gap_density = node["split_bridge_cost_rescue_max_gap_density"].as<float>();
        if (node["split_bridge_cost_rescue_require_two_sided_valley"]) split_bridge_cost_rescue_require_two_sided_valley = node["split_bridge_cost_rescue_require_two_sided_valley"].as<bool>();
        if (node["position_prior_weight"]) position_prior_weight = node["position_prior_weight"].as<float>();
        if (node["position_prior_threshold"]) position_prior_threshold = node["position_prior_threshold"].as<float>();
        if (node["max_perturb_drift_xy"]) max_perturb_drift_xy = node["max_perturb_drift_xy"].as<float>();
        if (node["max_perturb_drift_z"]) max_perturb_drift_z = node["max_perturb_drift_z"].as<float>();
        if (node["birth_growth_cap_factor"]) birth_growth_cap_factor = node["birth_growth_cap_factor"].as<float>();
        if (node["birth_growth_cap_elong_threshold"]) birth_growth_cap_elong_threshold = node["birth_growth_cap_elong_threshold"].as<float>();
        if (node["expected_daughter_pre_pass_iterations"]) expected_daughter_pre_pass_iterations = node["expected_daughter_pre_pass_iterations"].as<int>();
        if (node["expected_daughter_force_split_enabled"]) expected_daughter_force_split_enabled = node["expected_daughter_force_split_enabled"].as<bool>();
        if (node["expected_daughter_force_min_separation_parent_fraction"]) expected_daughter_force_min_separation_parent_fraction = node["expected_daughter_force_min_separation_parent_fraction"].as<float>();
        if (node["expected_daughter_force_min_kept_pixels"]) expected_daughter_force_min_kept_pixels = node["expected_daughter_force_min_kept_pixels"].as<int>();
        if (node["split_candidates_per_attempt"]) split_candidates_per_attempt = node["split_candidates_per_attempt"].as<int>();
        if (node["split_candidate_burn_in_iterations"]) split_candidate_burn_in_iterations = node["split_candidate_burn_in_iterations"].as<int>();
        if (node["split_final_refine_iterations"]) split_final_refine_iterations = node["split_final_refine_iterations"].as<int>();
        if (node["split_calibration_iterations_per_cell"]) split_calibration_iterations_per_cell = node["split_calibration_iterations_per_cell"].as<int>();
        if (node["split_candidate_rotation_delta_degrees"]) split_candidate_rotation_delta_degrees = node["split_candidate_rotation_delta_degrees"].as<float>();
        if (node["split_candidate_translation_delta_fraction"]) split_candidate_translation_delta_fraction = node["split_candidate_translation_delta_fraction"].as<float>();
        if (node["split_geometry_gate_enabled"]) split_geometry_gate_enabled = node["split_geometry_gate_enabled"].as<bool>();
        if (node["split_max_daughter_seed_drift_fraction"]) split_max_daughter_seed_drift_fraction = node["split_max_daughter_seed_drift_fraction"].as<float>();
        if (node["split_max_daughter_axis_expansion"]) split_max_daughter_axis_expansion = node["split_max_daughter_axis_expansion"].as<float>();
        if (node["split_axis_alignment_gate_enabled"]) split_axis_alignment_gate_enabled = node["split_axis_alignment_gate_enabled"].as<bool>();
        if (node["split_axis_alignment_sphere_angle_degrees"]) split_axis_alignment_sphere_angle_degrees = node["split_axis_alignment_sphere_angle_degrees"].as<float>();
        if (node["split_axis_alignment_elongation_shrink"]) split_axis_alignment_elongation_shrink = node["split_axis_alignment_elongation_shrink"].as<float>();
        if (node["split_axis_alignment_min_angle_degrees"]) split_axis_alignment_min_angle_degrees = node["split_axis_alignment_min_angle_degrees"].as<float>();
        if (node["split_daughter_overlap_gate_enabled"]) split_daughter_overlap_gate_enabled = node["split_daughter_overlap_gate_enabled"].as<bool>();
        if (node["split_max_daughter_overlap_fraction"]) split_max_daughter_overlap_fraction = node["split_max_daughter_overlap_fraction"].as<float>();
        if (node["split_daughter_overlap_scale"]) split_daughter_overlap_scale = node["split_daughter_overlap_scale"].as<float>();
        if (node["split_parent_overlap_gate_enabled"]) split_daughter_overlap_gate_enabled = node["split_parent_overlap_gate_enabled"].as<bool>();
        if (node["split_max_parent_overlap_fraction"]) split_max_daughter_overlap_fraction = node["split_max_parent_overlap_fraction"].as<float>();
        if (node["split_parent_overlap_daughter_scale"]) split_daughter_overlap_scale = node["split_parent_overlap_daughter_scale"].as<float>();
        if (node["bio_daughter_size_ratio_max"]) bio_daughter_size_ratio_max = node["bio_daughter_size_ratio_max"].as<float>();
        if (node["bio_combined_volume_min_fraction"]) bio_combined_volume_min_fraction = node["bio_combined_volume_min_fraction"].as<float>();
        if (node["bio_combined_volume_max_fraction"]) bio_combined_volume_max_fraction = node["bio_combined_volume_max_fraction"].as<float>();
        if (node["bio_min_daughter_separation_parent_fraction"]) bio_min_daughter_separation_parent_fraction = node["bio_min_daughter_separation_parent_fraction"].as<float>();
        if (node["bio_max_single_daughter_volume_fraction"]) bio_max_single_daughter_volume_fraction = node["bio_max_single_daughter_volume_fraction"].as<float>();
        if (node["bio_bridge_max_gap_density"]) bio_bridge_max_gap_density = node["bio_bridge_max_gap_density"].as<float>();
        if (node["bio_bridge_max_valley_ratio"]) bio_bridge_max_valley_ratio = node["bio_bridge_max_valley_ratio"].as<float>();
        if (node["bio_bridge_no_valley_hard_threshold"]) bio_bridge_no_valley_hard_threshold = node["bio_bridge_no_valley_hard_threshold"].as<float>();
        if (node["bio_bridge_min_edge_brightness_absolute"]) bio_bridge_min_edge_brightness_absolute = node["bio_bridge_min_edge_brightness_absolute"].as<float>();
        if (node["split_burn_in_pos_sigma_scale"]) split_burn_in_pos_sigma_scale = node["split_burn_in_pos_sigma_scale"].as<float>();
        if (node["use_bbox_cost"]) use_bbox_cost = node["use_bbox_cost"].as<bool>();
        if (node["bbox_margin_scale"]) bbox_margin_scale = node["bbox_margin_scale"].as<float>();
        if (node["split_daughter_refit_iterations"]) split_daughter_refit_iterations = node["split_daughter_refit_iterations"].as<int>();
        if (node["split_daughter_refit_min_radius_fraction"]) split_daughter_refit_min_radius_fraction = node["split_daughter_refit_min_radius_fraction"].as<float>();
        if (node["split_daughter_refit_max_radius_fraction"]) split_daughter_refit_max_radius_fraction = node["split_daughter_refit_max_radius_fraction"].as<float>();
        if (node["split_daughter_refit_zstack_seed_lock_enabled"]) split_daughter_refit_zstack_seed_lock_enabled = node["split_daughter_refit_zstack_seed_lock_enabled"].as<bool>();
        if (node["split_daughter_refit_zstack_seed_lock_min_down_shift"]) split_daughter_refit_zstack_seed_lock_min_down_shift = node["split_daughter_refit_zstack_seed_lock_min_down_shift"].as<float>();
        if (node["split_daughter_refit_zstack_seed_lock_z_blend"]) split_daughter_refit_zstack_seed_lock_z_blend = node["split_daughter_refit_zstack_seed_lock_z_blend"].as<float>();
        if (node["split_daughter_volume_scale"]) split_daughter_volume_scale = node["split_daughter_volume_scale"].as<float>();
        if (node["pca_bridge_split_enabled"]) pca_bridge_split_enabled = node["pca_bridge_split_enabled"].as<bool>();
        if (node["pca_bridge_elongation_ratio"]) pca_bridge_elongation_ratio = node["pca_bridge_elongation_ratio"].as<float>();
        if (node["pca_bridge_min_long_mid_ratio"]) pca_bridge_min_long_mid_ratio = node["pca_bridge_min_long_mid_ratio"].as<float>();
        if (node["pca_bridge_max_mid_short_ratio"]) pca_bridge_max_mid_short_ratio = node["pca_bridge_max_mid_short_ratio"].as<float>();
        if (node["pca_bridge_black_threshold"]) pca_bridge_black_threshold = node["pca_bridge_black_threshold"].as<float>();
        if (node["pca_bridge_min_black_fraction"]) pca_bridge_min_black_fraction = node["pca_bridge_min_black_fraction"].as<float>();
        if (node["pca_bridge_gap_center_fraction"]) pca_bridge_gap_center_fraction = node["pca_bridge_gap_center_fraction"].as<float>();
        if (node["pca_bridge_profile_bins"]) pca_bridge_profile_bins = node["pca_bridge_profile_bins"].as<int>();
        if (node["pca_bridge_min_gap_bins"]) pca_bridge_min_gap_bins = node["pca_bridge_min_gap_bins"].as<int>();
        if (node["pca_bridge_min_side_voxels"]) pca_bridge_min_side_voxels = node["pca_bridge_min_side_voxels"].as<int>();
        if (node["pca_bridge_daughter_radius_scale"]) pca_bridge_daughter_radius_scale = node["pca_bridge_daughter_radius_scale"].as<float>();
        if (node["pca_bridge_min_radius_fraction"]) pca_bridge_min_radius_fraction = node["pca_bridge_min_radius_fraction"].as<float>();
        if (node["pca_bridge_max_radius_fraction"]) pca_bridge_max_radius_fraction = node["pca_bridge_max_radius_fraction"].as<float>();
        if (node["pca_bridge_min_cost_improvement"]) pca_bridge_min_cost_improvement = node["pca_bridge_min_cost_improvement"].as<float>();
        if (node["pca_bridge_overlap_weight"]) pca_bridge_overlap_weight = node["pca_bridge_overlap_weight"].as<float>();

        // Legacy YAML aliases — silently map to the new names.
        if (node["split"]) P_split_base = node["split"].as<float>();
        if (node["max_split_probability"]) P_split_max = node["max_split_probability"].as<float>();
    }

    void printConfig() const {
        std::cout << "Probability Config\n";
        std::cout << "P_split_base: " << P_split_base << '\n';
        std::cout << "P_split_max: " << P_split_max << '\n';
        std::cout << "split_cost: " << split_cost << '\n';
        std::cout << "split_cost_fraction: " << split_cost_fraction << '\n';
        std::cout << "split_bridge_cost_rescue_enabled: " << split_bridge_cost_rescue_enabled << '\n';
        std::cout << "split_bridge_cost_rescue_max_positive_fraction: " << split_bridge_cost_rescue_max_positive_fraction << '\n';
        std::cout << "split_bridge_cost_rescue_max_valley_ratio: " << split_bridge_cost_rescue_max_valley_ratio << '\n';
        std::cout << "split_bridge_cost_rescue_max_gap_density: " << split_bridge_cost_rescue_max_gap_density << '\n';
        std::cout << "split_bridge_cost_rescue_require_two_sided_valley: " << split_bridge_cost_rescue_require_two_sided_valley << '\n';
        std::cout << "overlap_penalty_weight: " << overlap_penalty_weight << '\n';
        std::cout << "expected_daughter_force_split_enabled: " << expected_daughter_force_split_enabled << '\n';
        std::cout << "expected_daughter_force_min_separation_parent_fraction: " << expected_daughter_force_min_separation_parent_fraction << '\n';
        std::cout << "expected_daughter_force_min_kept_pixels: " << expected_daughter_force_min_kept_pixels << '\n';
        std::cout << "split_candidates_per_attempt: " << split_candidates_per_attempt << '\n';
        std::cout << "split_candidate_burn_in_iterations: " << split_candidate_burn_in_iterations << '\n';
        std::cout << "split_geometry_gate_enabled: " << split_geometry_gate_enabled << '\n';
        std::cout << "split_max_daughter_seed_drift_fraction: " << split_max_daughter_seed_drift_fraction << '\n';
        std::cout << "split_max_daughter_axis_expansion: " << split_max_daughter_axis_expansion << '\n';
        std::cout << "split_axis_alignment_gate_enabled: " << split_axis_alignment_gate_enabled << '\n';
        std::cout << "split_axis_alignment_sphere_angle_degrees: " << split_axis_alignment_sphere_angle_degrees << '\n';
        std::cout << "split_axis_alignment_elongation_shrink: " << split_axis_alignment_elongation_shrink << '\n';
        std::cout << "split_axis_alignment_min_angle_degrees: " << split_axis_alignment_min_angle_degrees << '\n';
        std::cout << "split_daughter_overlap_gate_enabled: " << split_daughter_overlap_gate_enabled << '\n';
        std::cout << "split_max_daughter_overlap_fraction: " << split_max_daughter_overlap_fraction << '\n';
        std::cout << "split_daughter_overlap_scale: " << split_daughter_overlap_scale << '\n';
        std::cout << "split_daughter_refit_zstack_seed_lock_enabled: " << split_daughter_refit_zstack_seed_lock_enabled << '\n';
        std::cout << "split_daughter_refit_zstack_seed_lock_min_down_shift: " << split_daughter_refit_zstack_seed_lock_min_down_shift << '\n';
        std::cout << "split_daughter_refit_zstack_seed_lock_z_blend: " << split_daughter_refit_zstack_seed_lock_z_blend << '\n';
        std::cout << "bio_daughter_size_ratio_max: " << bio_daughter_size_ratio_max << std::endl;
        std::cout << "bio_min_daughter_separation_parent_fraction: " << bio_min_daughter_separation_parent_fraction << '\n';
        std::cout << "pca_bridge_split_enabled: " << pca_bridge_split_enabled << '\n';
        std::cout << "pca_bridge_elongation_ratio: " << pca_bridge_elongation_ratio << '\n';
        std::cout << "pca_bridge_min_long_mid_ratio: " << pca_bridge_min_long_mid_ratio << '\n';
        std::cout << "pca_bridge_max_mid_short_ratio: " << pca_bridge_max_mid_short_ratio << '\n';
    }
};

class CellParams {
    //The CellParams class stores the parameters of a particular cell.
public:
    std::string name;
    CellParams(const std::string& name_)
        : name(name_){
    }
};

class PerturbParams {
    //Used with a cell config to add perturb parameters.
public:
    struct Sample {
        float offset = 0.0f;
        int direction = 0; // -1 decrease, +1 increase, 0 no signed move
    };

    float prob  = 0.0f;
    float increase_prob = -1.0f;
    float decrease_prob = -1.0f;
    float mu    = 0.0f;
    float sigma = 0.0f;
    void explodeParams(const YAML::Node& node) {
        if (node["prob"]) prob = node["prob"].as<float>();
        if (node["increase_prob"]) increase_prob = node["increase_prob"].as<float>();
        if (node["decrease_prob"]) decrease_prob = node["decrease_prob"].as<float>();
        mu = node["mu"].as<float>();
        sigma = node["sigma"].as<float>();
    }
    [[nodiscard]] Sample samplePerturb() const {
        std::mt19937 &gen = cellUniverseRandomGenerator();
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        const bool hasSeparateSignProbabilities = increase_prob >= 0.0f || decrease_prob >= 0.0f;
        if (!hasSeparateSignProbabilities) {
            noteCellUniverseRandomUse(CellUniverseRandomUse::PerturbParamUniform);
            if (dis(gen) < prob) {
                std::normal_distribution<float> d(mu, sigma);
                noteCellUniverseRandomUse(CellUniverseRandomUse::PerturbParamNormal);
                return {d(gen), 0};
            }
            return {mu, 0};
        }

        const float incProb = std::clamp(increase_prob >= 0.0f ? increase_prob : 0.0f, 0.0f, 1.0f);
        const float decProbRaw = std::clamp(decrease_prob >= 0.0f ? decrease_prob : 0.0f, 0.0f, 1.0f);
        const float decProb = std::min(decProbRaw, 1.0f - incProb);
        noteCellUniverseRandomUse(CellUniverseRandomUse::PerturbParamUniform);
        const float roll = dis(gen);
        float magnitude = std::abs(mu);
        if (sigma > 0.0f) {
            noteCellUniverseRandomUse(CellUniverseRandomUse::PerturbParamNormal);
            magnitude = std::abs(std::normal_distribution<float>(mu, sigma)(gen));
        }

        if (roll < incProb) {
            return {magnitude, 1};
        }
        if (roll < incProb + decProb) {
            return {-magnitude, -1};
        }
        return {0.0f, 0};
    }
    [[nodiscard]] Sample samplePerturbWithSignedProbabilityBias(float signedBias,
                                                                float boost) const {
        const bool hasSeparateSignProbabilities = increase_prob >= 0.0f || decrease_prob >= 0.0f;
        if (!hasSeparateSignProbabilities || std::abs(signedBias) <= 1e-6f || boost <= 0.0f) {
            return samplePerturb();
        }

        PerturbParams biased = *this;
        float inc = std::clamp(increase_prob >= 0.0f ? increase_prob : 0.0f, 0.0f, 1.0f);
        float dec = std::clamp(decrease_prob >= 0.0f ? decrease_prob : 0.0f, 0.0f, 1.0f);
        if (inc + dec > 1.0f) {
            dec = 1.0f - inc;
        }

        float amount = std::clamp(boost, 0.0f, 1.0f) * std::min(1.0f, std::abs(signedBias));
        if (signedBias > 0.0f) {
            const float fromDec = std::min(dec, amount);
            dec -= fromDec;
            inc += fromDec;
            amount -= fromDec;
            const float fromNone = std::min(1.0f - inc - dec, amount);
            inc += fromNone;
        } else {
            const float fromInc = std::min(inc, amount);
            inc -= fromInc;
            dec += fromInc;
            amount -= fromInc;
            const float fromNone = std::min(1.0f - inc - dec, amount);
            dec += fromNone;
        }

        biased.increase_prob = std::clamp(inc, 0.0f, 1.0f);
        biased.decrease_prob = std::clamp(dec, 0.0f, 1.0f - biased.increase_prob);
        return biased.samplePerturb();
    }
    [[nodiscard]] float getPerturbOffset() const {
        return samplePerturb().offset;
    }
    void adjustSignedProbability(int direction, float delta) {
        if (direction == 0 || std::abs(delta) <= 1e-9f) {
            return;
        }
        const bool hasSeparateSignProbabilities = increase_prob >= 0.0f || decrease_prob >= 0.0f;
        if (!hasSeparateSignProbabilities) {
            return;
        }

        if (direction > 0) {
            const float other = std::clamp(decrease_prob >= 0.0f ? decrease_prob : 0.0f, 0.0f, 1.0f);
            increase_prob = std::clamp((increase_prob >= 0.0f ? increase_prob : 0.0f) + delta, 0.0f, 1.0f - other);
            return;
        }

        const float other = std::clamp(increase_prob >= 0.0f ? increase_prob : 0.0f, 0.0f, 1.0f);
        decrease_prob = std::clamp((decrease_prob >= 0.0f ? decrease_prob : 0.0f) + delta, 0.0f, 1.0f - other);
    }
};

class EllipsoidConfig {
public:
    PerturbParams x{};
    PerturbParams y{};
    PerturbParams z{};
    PerturbParams aRadius{};
    PerturbParams bRadius{};
    PerturbParams cRadius{};
    PerturbParams thetaX{};
    PerturbParams thetaY{};
    PerturbParams thetaZ{};
    PerturbParams brightness{};
    double minARadius{};
    double maxARadius{};
    double minBRadius{};
    double maxBRadius{};
    double minCRadius{};
    double maxCRadius{};
    bool minAnyRadiusEnabled{false};
    double minAnyRadius{0.0};
    float initialBrightness{0.2f};
    float initialRadiusScale{1.0f};
    float backgroundColor{0.0f};
    double minBrightness{0.1};
    double maxBrightness{1.0};
    float brightnessProbabilityStep{0.02f};
    float brightnessProbabilityTrust{1.0f};
    float aRadiusProbabilityStep{0.02f};
    float aRadiusProbabilityTrust{1.0f};
    float bRadiusProbabilityStep{0.02f};
    float bRadiusProbabilityTrust{1.0f};
    float cRadiusProbabilityStep{0.02f};
    float cRadiusProbabilityTrust{1.0f};
    float brightnessUpdateBlend{0.2f};
    float brightnessMeanAmplification{1.0f};
    float brightnessMeasurementTopPercentile{0.3f};
    // Iterative PCA shape fit (per frame). Converges rotation + radii +
    // optional centroid position to the bright-pixel cloud inside a
    // Voronoi-filtered ellipsoid mask. See Frame::calibrateCellShapeViaPca.
    // Disabled when pcaShapeMaxIters <= 0.
    int pcaShapeMaxIters{15};
    // Scale factor: radius = pcaShapeRadiusScale * sqrt(eigenvalue).
    // sqrt(5) ≈ 2.236 matches variance of a uniformly-filled ellipsoid.
    float pcaShapeRadiusScale{2.236f};
    // Minimum pixel count before accepting a PCA iteration. Below this, stop.
    int pcaShapeMinPixels{50};
    // Ellipsoid-mask scale-up: bright pixels inside (scale * current ellipsoid)
    // are candidates. 1.3 allows modest growth between iterations.
    float pcaShapeMaskScale{1.3f};
    // Per-iter convergence thresholds. Iteration stops when the max radius
    // change is below this AND the max axis rotation is below the angle
    // tolerance (degrees).
    float pcaShapeConvergeRadius{0.3f};
    float pcaShapeConvergeAngleDeg{2.0f};
    // When true, PCA centroid drives the cell's position (capped per iter).
    bool  pcaShapeUpdatePosition{true};
    float pcaShapeMaxPosShiftFraction{0.5f}; // cap per-iter shift at fraction * maxR
    // 2026-06-03 center-offset diagnostic switch. This was added while
    // investigating visually shifted embryo cells in frames 85~100. It is
    // default-off because previous validated runs rely on the historical PCA
    // center movement. When enabled, PCA can still fit radii and rotation, but
    // suspicious center movement is reverted to the pre-PCA position.
    bool pcaShapeCenterDriftGuardEnabled{false};
    float pcaShapeCenterDriftGuardMaxMove{0.0f};
    float pcaShapeCenterDriftGuardMaxAbsZShift{0.0f};
    float pcaShapeCenterDriftGuardMaxNegativeZShift{0.0f};
    float pcaShapeCenterDriftGuardMaxAbsXYShift{0.0f};
    // Per-pixel intensity exponent in the PCA centroid + covariance moments.
    // Higher values → stronger emphasis on the bright core, smaller fitted
    // radii. Lower values → halo pixels contribute more, larger fitted radii.
    //   exp=1.0: linear (halo-inclusive; bloat).
    //   exp=1.5: balanced (current default) — cell tracks core+inner halo.
    //   exp=2.0: quadratic — suppresses halo ~25× vs core; tighter fits.
    //   exp=3.0+: very strong core emphasis.
    //   exp=0.5: root weighting — approximates equal per-pixel weight.
    // Fast paths detected automatically for 1.0 and 2.0; other values use
    // std::pow per pixel (small overhead).
    float pcaShapeWeightExponent{1.5f};
    // Per-cell adaptive exponent. When enabled, each cell picks its own
    // exponent based on how "core-dominated" its Voronoi-filtered bright
    // pixel cloud is. Rationale: a uniform `exp=1.3` over-shrinks bright
    // cells (core pixels swamp halo by ~10×, fit snaps tight to core);
    // dim cells have near-uniform weights so `exp=1.3` is already correct.
    // Metric: pCore = fraction of raw pixels with weight > coreThreshold.
    // Map: pCore ≤ fracLow → expDim (1.3), pCore ≥ fracHigh → expBright
    // (1.15), linear ramp between. `expDim` is `pcaShapeWeightExponent`.
    // Floor `expBright` at 1.15 — below ~1.2 halo-dominated regime begins
    // (cliff observed at exp=1.1 in run 021558).
    bool pcaShapeAdaptiveExponent{false};
    float pcaShapeWeightExponentBright{1.15f};
    float pcaShapeCoreBrightnessThreshold{0.6f};
    float pcaShapeCoreFractionLow{0.10f};
    float pcaShapeCoreFractionHigh{0.40f};
    // Adaptive output-radius inflation for peaked cells. The PCA variance
    // formula `radii = sqrt(5) * sqrt(variance)` gives the 97% containment
    // radius for a Gaussian-like (peaked) distribution — but real bright
    // cells have visible halo extending to ~3σ (99%+ containment), so the
    // fit looks too tight. Uniform/dim cells are correctly fit by sqrt(5).
    // When adaptive exponent is enabled, we apply the SAME pCore ramp to
    // a per-cell radius multiplier: uniform cells get 1.0× (unchanged),
    // peaked cells get pcaShapeRadiusInflationBright× (e.g. 1.15 for 15%
    // inflation). Overfitted cells (halo-bleed) typically have LOW pCore
    // (halo dilutes the core fraction), so they don't get additional
    // inflation — bounded-growth reference handles their cap separately.
    float pcaShapeRadiusInflationBright{1.15f};
    // Percentile for the radius computation in calibrateCellShapeViaPca.
    // For each PCA axis, the radius = Nth percentile of |projection of
    // bright pixels onto that axis|. Higher = larger radii (captures more
    // halo). Lower = tighter to core. Default 0.90.
    float pcaShapeRadiusPercentile{0.90f};
    bool pcaShapeFitGrowthCapEnabled{true};
    float pcaShapeFitGrowthCap{0.10f};
    bool trashPcaShapeFitEnabled{true};
    float trashPcaShapeMaxOriginalRadiusFactor{2.0f};
    bool trashRemovalEnabled{false};
    float trashRemovalBrightnessThreshold{0.05f};
    // Reference radius for proportional perturbation sigma scaling.
    // positionScale = max(cell.a, cell.b, cell.c) / perturbSigmaReferenceRadius.
    // Cells larger than refR take bigger steps; smaller cells take smaller
    // steps. Set to 0 to disable (all cells use base sigma unchanged).
    float perturbSigmaReferenceRadius{0.0f};
    // Random perturbation radius multiplier. Only the random perturb path
    // applies this to the radius used for position-sigma scaling; fitted
    // cell radii are not modified. 0.5 means random steps behave as if the
    // cell radius were half its current fitted radius.
    float randomPerturbRadiusRatio{0.5f};
    // Random perturb bright-core guidance. After the usual reduced random
    // position step, the candidate is nudged toward the brightest weighted
    // centroid inside the current ellipsoid. This is separate from global
    // signal-center guidance and works on the local enclosed image content.
    bool randomPerturbBrightCoreGuidanceEnabled{true};
    // Keep pixels >= this fraction of the brightest pixel inside the cell
    // when estimating the local bright core. Higher = tighter to peak.
    float randomPerturbBrightCoreThresholdFraction{0.5f};
    // Pixel weight exponent for bright-core centroid. 1=linear, 2=quadratic,
    // larger values pull harder toward the brightest center.
    float randomPerturbBrightCoreWeightExponent{2.0f};
    // Minimum trust given to a detected bright core.
    float randomPerturbBrightCoreBaseTrust{0.35f};
    // Extra trust contributed by black-vs-bright imbalance inside the cell.
    float randomPerturbBrightCoreBlackTrust{0.65f};
    // Extra trust contributed by absolute brightness of the bright core.
    float randomPerturbBrightCoreBrightnessTrust{0.65f};
    // Multiplier on the capped push toward the bright core. 0 disables the
    // added push but still allows damping movement away from the bright core.
    float randomPerturbBrightCoreGuideStrength{0.75f};
    // Maximum valid z position (interpolated z-space). Used to clamp Ellipsoid
    // center z in the constructor, preventing cells from drifting off the z-stack.
    // Default 224 = (z_slices=225) - 1. Runtime-updated by CellUniverse::loadFrame
    // to the actual interpolated slice count - 1. Not parsed from YAML.
    float maxZ{224.0f};
    ~EllipsoidConfig() = default;

    void explodeConfig(const YAML::Node& node)
    {
        x.explodeParams(node["x"]);
        y.explodeParams(node["y"]);
        z.explodeParams(node["z"]);
        thetaX.explodeParams(node["thetaX"]);
        thetaY.explodeParams(node["thetaY"]);
        thetaZ.explodeParams(node["thetaZ"]);
        // Radius + brightness perturbation blocks are optional: PCA drives
        // shape and brightness is EMA-driven.
        if (node["aRadius"]) aRadius.explodeParams(node["aRadius"]);
        if (node["bRadius"]) bRadius.explodeParams(node["bRadius"]);
        if (node["cRadius"]) cRadius.explodeParams(node["cRadius"]);
        if (node["brightness"]) brightness.explodeParams(node["brightness"]);

        minARadius = node["minARadius"].as<double>();
        maxARadius = node["maxARadius"].as<double>();
        if (node["minBRadius"]) minBRadius = node["minBRadius"].as<double>();
        if (node["maxBRadius"]) maxBRadius = node["maxBRadius"].as<double>();
        minCRadius = node["minCRadius"].as<double>();
        maxCRadius = node["maxCRadius"].as<double>();
        if (node["minAnyRadiusEnabled"]) minAnyRadiusEnabled = node["minAnyRadiusEnabled"].as<bool>();
        if (node["minAnyRadius"]) minAnyRadius = node["minAnyRadius"].as<double>();
        if (node["initialBrightness"]) initialBrightness = node["initialBrightness"].as<float>();
        if (node["initialRadiusScale"]) initialRadiusScale = node["initialRadiusScale"].as<float>();
        if (node["backgroundColor"]) backgroundColor = node["backgroundColor"].as<float>();
        if (node["minBrightness"]) minBrightness = node["minBrightness"].as<double>();
        if (node["maxBrightness"]) maxBrightness = node["maxBrightness"].as<double>();
        if (node["brightnessProbabilityStep"]) brightnessProbabilityStep = node["brightnessProbabilityStep"].as<float>();
        if (node["brightnessProbabilityTrust"]) brightnessProbabilityTrust = node["brightnessProbabilityTrust"].as<float>();
        aRadiusProbabilityStep = brightnessProbabilityStep;
        aRadiusProbabilityTrust = brightnessProbabilityTrust;
        bRadiusProbabilityStep = brightnessProbabilityStep;
        bRadiusProbabilityTrust = brightnessProbabilityTrust;
        cRadiusProbabilityStep = brightnessProbabilityStep;
        cRadiusProbabilityTrust = brightnessProbabilityTrust;
        if (node["aRadiusProbabilityStep"]) aRadiusProbabilityStep = node["aRadiusProbabilityStep"].as<float>();
        if (node["aRadiusProbabilityTrust"]) aRadiusProbabilityTrust = node["aRadiusProbabilityTrust"].as<float>();
        if (node["bRadiusProbabilityStep"]) bRadiusProbabilityStep = node["bRadiusProbabilityStep"].as<float>();
        if (node["bRadiusProbabilityTrust"]) bRadiusProbabilityTrust = node["bRadiusProbabilityTrust"].as<float>();
        if (node["cRadiusProbabilityStep"]) cRadiusProbabilityStep = node["cRadiusProbabilityStep"].as<float>();
        if (node["cRadiusProbabilityTrust"]) cRadiusProbabilityTrust = node["cRadiusProbabilityTrust"].as<float>();
        if (node["brightnessUpdateBlend"]) brightnessUpdateBlend = node["brightnessUpdateBlend"].as<float>();
        if (node["brightnessMeanAmplification"]) brightnessMeanAmplification = node["brightnessMeanAmplification"].as<float>();
        if (node["brightnessMeasurementTopPercentile"]) brightnessMeasurementTopPercentile = node["brightnessMeasurementTopPercentile"].as<float>();
        if (node["pcaShapeMaxIters"]) pcaShapeMaxIters = node["pcaShapeMaxIters"].as<int>();
        if (node["pcaShapeRadiusScale"]) pcaShapeRadiusScale = node["pcaShapeRadiusScale"].as<float>();
        if (node["pcaShapeMinPixels"]) pcaShapeMinPixels = node["pcaShapeMinPixels"].as<int>();
        if (node["pcaShapeMaskScale"]) pcaShapeMaskScale = node["pcaShapeMaskScale"].as<float>();
        if (node["pcaShapeConvergeRadius"]) pcaShapeConvergeRadius = node["pcaShapeConvergeRadius"].as<float>();
        if (node["pcaShapeConvergeAngleDeg"]) pcaShapeConvergeAngleDeg = node["pcaShapeConvergeAngleDeg"].as<float>();
        if (node["pcaShapeUpdatePosition"]) pcaShapeUpdatePosition = node["pcaShapeUpdatePosition"].as<bool>();
        if (node["pcaShapeMaxPosShiftFraction"]) pcaShapeMaxPosShiftFraction = node["pcaShapeMaxPosShiftFraction"].as<float>();
        if (node["pcaShapeCenterDriftGuardEnabled"]) pcaShapeCenterDriftGuardEnabled = node["pcaShapeCenterDriftGuardEnabled"].as<bool>();
        if (node["pcaShapeCenterDriftGuardMaxMove"]) pcaShapeCenterDriftGuardMaxMove = node["pcaShapeCenterDriftGuardMaxMove"].as<float>();
        if (node["pcaShapeCenterDriftGuardMaxAbsZShift"]) pcaShapeCenterDriftGuardMaxAbsZShift = node["pcaShapeCenterDriftGuardMaxAbsZShift"].as<float>();
        if (node["pcaShapeCenterDriftGuardMaxNegativeZShift"]) pcaShapeCenterDriftGuardMaxNegativeZShift = node["pcaShapeCenterDriftGuardMaxNegativeZShift"].as<float>();
        if (node["pcaShapeCenterDriftGuardMaxAbsXYShift"]) pcaShapeCenterDriftGuardMaxAbsXYShift = node["pcaShapeCenterDriftGuardMaxAbsXYShift"].as<float>();
        if (node["pcaShapeWeightExponent"]) pcaShapeWeightExponent = node["pcaShapeWeightExponent"].as<float>();
        if (node["pcaShapeAdaptiveExponent"]) pcaShapeAdaptiveExponent = node["pcaShapeAdaptiveExponent"].as<bool>();
        if (node["pcaShapeWeightExponentBright"]) pcaShapeWeightExponentBright = node["pcaShapeWeightExponentBright"].as<float>();
        if (node["pcaShapeCoreBrightnessThreshold"]) pcaShapeCoreBrightnessThreshold = node["pcaShapeCoreBrightnessThreshold"].as<float>();
        if (node["pcaShapeCoreFractionLow"]) pcaShapeCoreFractionLow = node["pcaShapeCoreFractionLow"].as<float>();
        if (node["pcaShapeCoreFractionHigh"]) pcaShapeCoreFractionHigh = node["pcaShapeCoreFractionHigh"].as<float>();
        if (node["pcaShapeRadiusInflationBright"]) pcaShapeRadiusInflationBright = node["pcaShapeRadiusInflationBright"].as<float>();
        if (node["pcaShapeRadiusPercentile"]) pcaShapeRadiusPercentile = node["pcaShapeRadiusPercentile"].as<float>();
        if (node["pcaShapeFitGrowthCapEnabled"]) pcaShapeFitGrowthCapEnabled = node["pcaShapeFitGrowthCapEnabled"].as<bool>();
        if (node["pcaShapeFitGrowthCap"]) pcaShapeFitGrowthCap = node["pcaShapeFitGrowthCap"].as<float>();
        if (node["trashPcaShapeFitEnabled"]) trashPcaShapeFitEnabled = node["trashPcaShapeFitEnabled"].as<bool>();
        if (node["trashPcaShapeMaxOriginalRadiusFactor"]) trashPcaShapeMaxOriginalRadiusFactor = node["trashPcaShapeMaxOriginalRadiusFactor"].as<float>();
        if (node["trashRemovalEnabled"]) trashRemovalEnabled = node["trashRemovalEnabled"].as<bool>();
        if (node["trashRemovalBrightnessThreshold"]) trashRemovalBrightnessThreshold = node["trashRemovalBrightnessThreshold"].as<float>();
        if (node["perturbSigmaReferenceRadius"]) perturbSigmaReferenceRadius = node["perturbSigmaReferenceRadius"].as<float>();
        if (node["randomPerturbRadiusRatio"]) randomPerturbRadiusRatio = node["randomPerturbRadiusRatio"].as<float>();
        if (node["randomPerturbBrightCoreGuidanceEnabled"]) randomPerturbBrightCoreGuidanceEnabled = node["randomPerturbBrightCoreGuidanceEnabled"].as<bool>();
        if (node["randomPerturbBrightCoreThresholdFraction"]) randomPerturbBrightCoreThresholdFraction = node["randomPerturbBrightCoreThresholdFraction"].as<float>();
        if (node["randomPerturbBrightCoreWeightExponent"]) randomPerturbBrightCoreWeightExponent = node["randomPerturbBrightCoreWeightExponent"].as<float>();
        if (node["randomPerturbBrightCoreBaseTrust"]) randomPerturbBrightCoreBaseTrust = node["randomPerturbBrightCoreBaseTrust"].as<float>();
        if (node["randomPerturbBrightCoreBlackTrust"]) randomPerturbBrightCoreBlackTrust = node["randomPerturbBrightCoreBlackTrust"].as<float>();
        if (node["randomPerturbBrightCoreBrightnessTrust"]) randomPerturbBrightCoreBrightnessTrust = node["randomPerturbBrightCoreBrightnessTrust"].as<float>();
        if (node["randomPerturbBrightCoreGuideStrength"]) randomPerturbBrightCoreGuideStrength = node["randomPerturbBrightCoreGuideStrength"].as<float>();
    }
};

class CellLumenConfig {
public:
    struct OutputConfig {
        // Primary segmentation CSV stays enabled. These only control exports.
        bool previewImagesEnabled = true;
        bool ellipsoidOnly = false;
    } output;
    struct NeuralControllerConfig {
        bool enabled = false;
        int responseSchema = 1; // Explicit opt-in for selection/group center changes.
        bool allowAmbiguousDomainProbe = false; // Feature/domain check only; never bypass model validation.
        std::string ambiguousDomainProbePolicy = "eligible_soft_winner_v1";
        std::string eligibleProfile = "PAVAC_V3_DEFAULT";
        std::string pythonPath;
        std::string runtimePath;
        std::string runtimeSha256;
        std::string packageManifestPath;
        std::string packageManifestSha256;
        std::string checkpointPath;
        std::string checkpointSha256;
        std::string normalizerPath;
        std::string normalizerSha256;
        std::string endpointMarkerPath;
        std::string endpointMarkerSha256;
        std::string ledgerPath;
        std::string ledgerSha256;
        std::string shapeSettingsPath;
        std::string shapeSettingsSha256;
        // Mandatory for enabled neural execution; ignored by every bypass.
        std::string trainingDomainPath;
        std::string trainingDomainSha256;
        int timeoutSeconds = 600;
        // Frozen feature/model unit contract, not biological decision cutoffs.
        float internalZScale = 7.0f;
        float physicalZScale = 4.0f;
    } neuralController;
    // Dataset-specific controls for CellLumen only. These values
    // are intentionally separated from the main optimizer so raw connected
    // component initialization can use biological priors without changing the
    // Cell Universe tracking loop.
    bool enabled = false;
    // The first Cell Lumen implementation recognized a few datasets from the
    // input path. Unified configs can opt out so routing is based only on raw
    // image evidence. False keeps every older YAML exactly as before.
    bool legacyDatasetPathInferenceDisabled = false;
    std::vector<float> percentiles{};
    float geometricCenterBlend = -1.0f;

    int minComponentVoxels = -1;
    int minHighSeedVoxels = -1;
    float seedMergeDistance = -1.0f;
    bool adaptiveSeedMergeEnabled = false;
    int adaptiveSeedMergeModerateHighSeedCount = -1;
    int adaptiveSeedMergeDenseHighSeedCount = -1;
    float adaptiveSeedMergeModerateDistance = -1.0f;
    float adaptiveSeedMergeDenseDistance = -1.0f;
    bool seedMergeUseScaledZ = false;
    float seedSplitSeparation = -1.0f;
    float dedupDistance = -1.0f;
    float dedupRadiusScale = 0.60f;
    bool adaptiveDedupEnabled = false;
    int adaptiveDedupModerateHighSeedCount = -1;
    int adaptiveDedupDenseHighSeedCount = -1;
    float adaptiveDedupModerateDistance = -1.0f;
    float adaptiveDedupModerateRadiusScale = -1.0f;
    float adaptiveDedupDenseDistance = -1.0f;
    float adaptiveDedupDenseRadiusScale = -1.0f;
    bool fragmentMergeEnabled = true;
    int fragmentMergeMaxInputCells = -1;
    float fragmentMergeSparseMinDistance = 30.0f;
    float fragmentMergeSparseMajorScale = 3.10f;
    float fragmentMergeModerateMinDistance = 20.0f;
    float fragmentMergeModerateMajorScale = 1.80f;
    bool allowSeededSplitInSparseField = false;
    float seededSplitMaxMajorRadius = -1.0f;
    float seededSplitMinSeedBalance = 0.28f;
    float seededSplitMinSeedSeparation = -1.0f;
    bool seededSplitUseScaled3DSeparation = false;
    float seededSplitMinScaled3DSeparation = -1.0f;
    float seededSplitMinScaledZSeparation = -1.0f;

    bool useScaledVoxelVolumeForRadius = true;
    float radiusInflationScale = 1.0f;
    // CellLumen historically sorts the two equatorial estimates so
    // majorRadius is always the larger value and bRadius is always the smaller.
    // Opting in instead keeps the zero-rotation output convention explicit:
    // majorRadius/aRadius follows image x and bRadius follows image y, including
    // valid y-elongated shapes where bRadius > majorRadius. False preserves the
    // established sorted-axis estimates and clamps byte-for-byte.
    bool preserveOutputXyRadiusOrderEnabled = false;
    float zCenterOffsetScaled = 0.0f;
    float minOutputMajorRadius = -1.0f;
    float minOutputBRadius = -1.0f;
    float minOutputMinorRadius = -1.0f;
    float maxOutputMajorRadius = -1.0f;
    float maxOutputBRadius = -1.0f;
    float maxOutputMinorRadius = -1.0f;
    // These optional image coordinate limits let one dataset ignore a known
    // empty acquisition area. Negative values keep the old full frame path.
    float minOutputCenterX = -1.0f;
    float maxOutputCenterX = -1.0f;
    float minOutputCenterY = -1.0f;
    float maxOutputCenterY = -1.0f;
    float minOutputCenterZScaled = -1.0f;
    float maxOutputCenterZScaled = -1.0f;

    // Some microscopy exports contain a zero or very dark padding strip along
    // only part of the camera boundary. Background subtraction turns the sharp
    // padding transition into a false bright ridge. This default-off path uses
    // the across-Z median image to infer those padded sides from image evidence
    // and never relies on a dataset name, frame number, or fixed crop width.
    bool adaptiveAcquisitionBoundaryEnabled = false;
    float adaptiveAcquisitionBoundaryLowQuantile = 0.05f;
    float adaptiveAcquisitionBoundaryThresholdBlend = 0.50f;
    int adaptiveAcquisitionBoundaryMinStableRun = 3;
    // A single dark microscope edge can be normal optical falloff rather than
    // acquisition padding. Keep legacy one-side behavior by default; low-quality
    // profiles may require multiple independently detected sides in YAML.
    int adaptiveAcquisitionBoundaryMinDetectedSides = 1;
    float adaptiveAcquisitionBoundaryInsetSigmaScale = 1.0f;
    // The historical count window can otherwise replace a clean percentile
    // result with hundreds of ridge fragments. This independent switch is used
    // only when the image-derived padded boundary was actually detected.
    bool adaptiveAcquisitionBoundaryDisableCountWatershedPreference = false;
    // Low-quality padded acquisitions can need a wider physical axial audit,
    // but applying it to every normal frame would revisit already validated
    // Pos decisions. These default-off endpoints are copied into the working
    // frame config only after the same image-derived boundary evidence fires.
    bool adaptiveAcquisitionBoundaryZProfileAdaptationEnabled = false;
    float adaptiveAcquisitionBoundaryZProfileDisableBlend = -1.0f;
    float adaptiveAcquisitionBoundaryZProfileHalfWindowScaled = -1.0f;
    float adaptiveAcquisitionBoundaryZProfileMaxShiftScaled = -1.0f;
    float adaptiveAcquisitionBoundaryZProfileMinScoreFraction = -1.0f;
    float adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices = -1.0f;
    float adaptiveAcquisitionBoundaryZProfileMinValleyProminence = -1.0f;
    bool adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled = false;
    bool adaptiveAcquisitionBoundaryZProfileAddParentCopyEnabled = false;
    // Extremely dim padded acquisitions can look globally dense because most
    // voxels sit above a tiny background tail. These overrides keep low rescue
    // available only after acquisition boundary evidence has fired.
    float adaptiveAcquisitionBoundaryLowRescueDisableBlend = -1.0f;
    int adaptiveAcquisitionBoundaryLowRescueMinVoxels = -1;
    int adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels = -1;
    float adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell = -1.0f;
    int adaptiveAcquisitionBoundaryLowRescueMaxAdded = -1;
    // Default-off localization repair for extremely dim padded acquisitions.
    // It snaps an already detected center to a measured local 3D maximum; it
    // does not create candidates or use a target cell count.
    bool adaptiveAcquisitionBoundaryLocalPeakSnapEnabled = false;
    float adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY = 40.0f;
    float adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled = 70.0f;
    float adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY = 12.0f;
    float adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled = 14.0f;
    float adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled = 10.0f;
    float adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled = 60.0f;
    bool adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled = false;
    bool adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled = false;
    float adaptiveAcquisitionBoundaryLocalRefineLowTailRadius = 10.0f;
    float adaptiveAcquisitionBoundaryLocalRefineHighTailRadius = 40.0f;
    // Padded low-quality sequences can have a narrow intensity tail in both
    // sparse and crowded fields. This optional route uses provisional centers
    // per image area, never an expected or GT cell count, to widen center
    // localization and relax axial valley evidence continuously with density.
    bool adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled = false;
    float adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel = 125.0f;
    float adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel = 140.0f;
    float adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence = 0.12f;
    float adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence = 0.009f;
    bool adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled = false;
    float adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence = 0.009f;
    float adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale = -1.0f;
    float adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale = -1.0f;
    bool adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled = false;
    float adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale = -1.0f;
    float adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio = -1.0f;
    float adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction = -1.0f;
    int adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries = -1;
    float adaptiveAcquisitionBoundaryMinOutputCenterZScaled = -1.0f;
    // Very dim nuclei can disappear from the single percentile selected by
    // the legacy score even though the same independent peak survives across
    // several lower thresholds. This default-off rescue is evaluated only
    // after acquisition padding was found from image evidence. It therefore
    // cannot change established full-field datasets.
    bool adaptiveAcquisitionBoundaryPercentileConsensusRescueEnabled = false;
    int adaptiveAcquisitionBoundaryPercentileConsensusMinSupport = 3;
    float adaptiveAcquisitionBoundaryPercentileConsensusClusterDistance = 18.0f;
    float adaptiveAcquisitionBoundaryPercentileConsensusMinCenterDistance = 18.0f;
    int adaptiveAcquisitionBoundaryPercentileConsensusMaxAdded = 8;
    // Re-anchor only two image-defined cases after final count cleanup: a
    // center close to the first or last Z slice, and a close XY pair separated
    // strongly along Z. Normal isolated centers are never moved.
    bool adaptiveAcquisitionBoundaryRelationalPeakReanchorEnabled = false;
    float adaptiveAcquisitionBoundaryRelationalPeakRadiusXy = 12.0f;
    int adaptiveAcquisitionBoundaryRelationalPeakRadiusZSlices = 3;
    float adaptiveAcquisitionBoundaryRelationalPeakBoundaryMarginSlices = 5.0f;
    float adaptiveAcquisitionBoundaryRelationalPeakPairMaxXy = 12.0f;
    float adaptiveAcquisitionBoundaryRelationalPeakPairMinZScaled = 30.0f;
    float adaptiveAcquisitionBoundaryRelationalPeakPairMaxZScaled = 60.0f;
    float adaptiveAcquisitionBoundaryRelationalPeakMaxMoveScaled = 20.0f;

    // This switch adjusts only CellLumen size rules from the measured bright
    // voxel fraction. It is off by default so every existing YAML keeps the
    // same candidate thresholds and merge distances.
    bool signalDensityAdaptationEnabled = false;
    float signalDensityIntensityThreshold = -1.0f;
    float signalDensityLowFraction = 0.0f;
    float signalDensityHighFraction = 1.0f;
    int signalDensityDenseMinVoxels = -1;
    int signalDensityDenseLowRescueMaxAdded = -1;
    float signalDensityDenseLowRescueMinDistance = -1.0f;
    float signalDensityDenseLowRescueClusterDistance = -1.0f;
    float signalDensityDenseFinalDuplicateMergeDistance = -1.0f;
    float signalDensityDenseFinalLocalRefineRadius = -1.0f;
    float signalDensityDensePostRefineDuplicateMergeDistance = -1.0f;
    float signalDensityDenseClusterCollapseLinkDistance = -1.0f;
    float signalDensityDisableLowRescueAtBlend = -1.0f;
    float signalDensityDisableBrightPairRescueAtBlend = -1.0f;
    float signalDensityDisableClusterCollapseAtBlend = -1.0f;
    // Axial double peaks are common inside crowded late-stage fluorescence
    // fields and are not the sparse missing-cell pattern targeted by the
    // Z-profile rescue. Values above 1 keep this density cutoff disabled.
    float signalDensityDisableFinalZProfileRescueAtBlend = 2.0f;

    // Some crowded volumes have a compact high-intensity tail while others
    // have broadly elevated fluorescence. Bright occupancy alone cannot tell
    // those image regimes apart. This default-off router measures the ratio
    // between the frame maximum and a stable upper quantile, then smoothly
    // interpolates only YAML-provided dense cleanup endpoints. It never sees
    // a dataset name, frame number, annotation, or expected cell count.
    bool signalTailRoutingEnabled = false;
    float signalTailReferenceQuantile = 0.999f;
    float signalTailRatioLow = 1.0f;
    float signalTailRatioHigh = 1.0f;
    float signalTailDenseHighFraction = -1.0f;
    float signalTailDenseFinalDuplicateMergeDistance = -1.0f;
    float signalTailDensePostRefineDuplicateMergeDistance = -1.0f;
    float signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend = -1.0f;
    float signalTailEnableFinalDominatedDuplicateFilterAtBlend = -1.0f;
    float signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend = -1.0f;
    float signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio = -1.0f;
    float signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio = -1.0f;
    float signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio = -1.0f;
    float signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio = -1.0f;
    float signalTailConnectedBodyAdaptationMinBlend = 2.0f;

    // Extended density controls are split into small, explicit groups. Every
    // group is default-off, so merely loading an older YAML (including one
    // that already enables signalDensityAdaptationEnabled) preserves all of
    // its established values and decisions. When a group is enabled, the
    // corresponding signalDensityDense* values are the dense endpoints of the
    // same smoothstep densityBlend used by the original adapter above.
    bool signalDensitySeededWatershedAdaptationEnabled = false;
    float signalDensityDenseSeededWatershedMinSeedDistance = 18.0f;
    float signalDensityDenseSeededWatershedCloseSeedMinDistance = 10.0f;
    float signalDensityDenseSeededWatershedMinValleyDrop = 0.0f;
    // A negative endpoint leaves the established blur untouched. Pavac can
    // opt in to a smaller dense blur without changing the larger early and
    // middle cell profiles or any YAML from another dataset.
    float signalDensityDenseSeededWatershedSignalSigma = -1.0f;

    // Contrast endpoints intentionally accept the normal disabled sentinels.
    // The booleans, rather than a sign check on either endpoint, decide whether
    // interpolation is active; this permits -1 and -1000000 to be requested as
    // legitimate dense values that turn off the respective biological gate.
    bool signalDensityBiologicalContrastAdaptationEnabled = false;
    float signalDensityDenseMinTop10MinusShell = -1.0f;
    float signalDensityDenseMinMeanMinusShell = -1000000.0f;
    // This independent sentinel keeps existing biological size gates exact.
    // A Pavac YAML may supply a dense endpoint only after image occupancy has
    // identified a crowded field, instead of replacing the sparse rule.
    bool signalDensityBiologicalVoxelAdaptationEnabled = false;
    int signalDensityDenseMinBiologicalVoxelCount = -1;

    bool signalDensityFinalLocalRefineAdaptationEnabled = false;
    float signalDensityDenseFinalLocalRefineQuantile = 0.75f;
    float signalDensityDenseFinalLocalRefineBlend = 1.0f;
    // As with finalLocalRefineZBlend, a negative dense endpoint means that Z
    // follows the dense XY blend. The adapter resolves that semantic sentinel
    // before interpolation so the effective Z motion changes continuously.
    float signalDensityDenseFinalLocalRefineZBlend = -1.0f;

    bool signalDensityFinalImageShapeAdaptationEnabled = false;
    float signalDensityDenseFinalImageShapeRadiusSigmaScale = 2.20f;

    // These late cleanup controls also use disabled sentinels. They let the
    // standalone Pavac profile turn on stronger, image protected duplicate
    // handling only at high measured density. Early and middle Pavac frames,
    // and all other datasets, retain their original filter decisions.
    bool signalDensityFinalDuplicateCleanupAdaptationEnabled = false;
    float signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment = -1.0f;
    float signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend = -1.0f;
    float signalDensityEnableFinalDominatedDuplicateFilterAtBlend = -1.0f;
    // A sparse field can safely inspect deep ellipsoid overlaps, while the
    // same rule is risky after nuclei become densely packed. This optional
    // cutoff disables only that extra overlap scope from measured image
    // density; it never uses a frame number or an annotated cell count.
    float signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend = -1.0f;

    // Dense fields contain many fitted ellipsoids that overlap even when their
    // image centers are biologically distinct. This default-off adapter can
    // tighten only the directional connected-body envelope after raw bright
    // occupancy crosses a YAML-controlled threshold. Sparse fields retain the
    // established envelope exactly; no frame number or target count is used.
    bool signalDensityFinalConnectedBodyMergeAdaptationEnabled = false;
    float signalDensityFinalConnectedBodyMergeMinRawDensityRatio = 1.0f;
    float signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio = 1.0f;

    // This optional last pass asks whether two fitted candidate centers belong
    // to one thick connected image body. It is disabled by default and uses a
    // raw bright fraction gate so sparse early frames can opt in without also
    // affecting a similarly blended but already crowded middle frame.
    bool finalConnectedBodyMergeEnabled = false;
    bool finalConnectedBodyMergeDiagnosticOnly = false;
    // A candidate pair can already have passed a strict local peak and saddle
    // test in an earlier add-only rescue. This opt-in carries that exact pair
    // identity through the broad connected-body cleanup instead of asking a
    // more strongly smoothed signal to rediscover the narrow saddle.
    bool finalConnectedBodyMergePreserveReanchoredPairs = false;
    float finalConnectedBodyMergeMaxLowDensityFractionRatio = -1.0f;
    float finalConnectedBodyMergeMaxCenterDistanceRatio = 0.80f;
    float finalConnectedBodyMergeMaxDirectionalDistanceRatio = 1.0f;
    float finalConnectedBodyMergePeakOwnershipTolerance = 1.0f;
    float finalConnectedBodyMergeSignalSigmaXY = 2.0f;
    float finalConnectedBodyMergeSignalSigmaZ = 0.75f;
    float finalConnectedBodyMergeBackgroundQuantile = 0.25f;
    float finalConnectedBodyMergeConnectivityRatio = 0.65f;
    int finalConnectedBodyMergeMinBridgeVoxels = 3;
    bool finalConnectedBodyMergeAdaptiveBridgeGateEnabled = false;
    float finalConnectedBodyMergeMinBridgeAreaToSeparationRatio = 0.0f;
    bool finalConnectedBodyMergeDistinctPeakVetoEnabled = false;
    float finalConnectedBodyMergeVetoMinRawDensityRatio = -1.0f;
    float finalConnectedBodyMergeVetoMaxRawDensityRatio = -1.0f;
    // Sparse broad cells often contain several brightness peaks without a
    // real dark valley. This optional image-density mode replaces the broad
    // distinct-peak veto with the owned-peak valley veto only below a measured
    // raw occupancy ratio. It never uses a frame number or an annotated count.
    bool finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled = false;
    float finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio = 1.0f;
    // The historical density band can intentionally suppress valley vetoes.
    // This separate opt-in lets a measured low-occupancy frame use only the
    // stricter owned-peak valley evidence, without enabling the broader peak
    // veto that overprotects texture fragments inside one early broad cell.
    bool finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled = false;
    float finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio = 0.0f;
    bool finalConnectedBodyMergeOwnedPeakValleyVetoEnabled = false;
    float finalConnectedBodyMergeOwnedPeakValleyMaxRatio = 0.0f;
    float finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation = 0.0f;
    float finalConnectedBodyMergeCentroidThresholdRatio = 0.65f;
    float finalConnectedBodyMergeMaxCenterMoveRadiusRatio = 0.65f;

    // This final image shape fit runs after the center list is complete. It
    // changes only the three output radii and never changes a center or count.
    // The separate Z scale avoids changing the detector's established Z scale.
    bool finalImageShapeRefineEnabled = false;
    float finalImageShapeOutputVoxelZScale = -1.0f;
    float finalImageShapeMaskRadiusScale = 1.15f;
    float finalImageShapeThresholdQuantile = 0.35f;
    float finalImageShapeWeightExponent = 1.0f;
    float finalImageShapeRadiusSigmaScale = 2.20f;
    int finalImageShapeMinVoxels = 50;
    float finalImageShapeMinRadiusRatio = 0.30f;
    float finalImageShapeMaxRadiusRatio = 1.05f;
    bool finalImageShapePostConnectedBodyMergeMergedOnlyEnabled = false;
    // Optional Pavac shape mode. It estimates local noise from the outer
    // search shell, grows a center-seeded 3D component at several normalized
    // thresholds, and accepts only a stable boundary plateau. The historical
    // percentile covariance fit remains byte compatible while this is false.
    bool finalImageShapeStableConnectedSupportEnabled = false;
    // Optional full covariance fit on the already accepted stable support.
    // It is deliberately separate from support selection so enabling PCA can
    // never add, remove, or move a Cell Lumen center. Rotation is accepted only
    // when eigenvalue rank and principal directions remain stable across the
    // normalized threshold plateau; otherwise the historical axis-aligned fit
    // remains in use.
    bool finalImageShapeStableSupportPcaEnabled = false;
    // Optional fallback within the default-off PCA experiment. The established
    // full-basis gate remains the first choice. When only the principal axis is
    // distinguishable and stable, this mode keeps that axis and uses an
    // axisymmetric, volume-preserving transverse section so noisy secondary
    // eigenvectors cannot create arbitrary rotations. Near-spherical supports
    // still fail the principal eigen-gap gate and retain zero rotation.
    bool finalImageShapeStableSupportPcaLongAxisFirstEnabled = false;
    // Pancake cells have a reliable surface normal even when their two broad
    // in-plane axes exchange order across nearby support thresholds. This
    // default-off counterpart to the long-axis fallback preserves that stable
    // shortest axis and uses a volume-preserving circular in-plane section.
    bool finalImageShapeStableSupportPcaShortAxisFirstEnabled = false;
    // When the pancake normal is stable but the complete basis is not, the
    // historical fallback makes both in-plane radii equal. This default-off
    // extension retains the two separately measured in-plane eigenvalues so
    // a genuinely long pancake does not become an axisymmetric disk.
    bool finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled = false;
    // A strict close-rescue peak is a reliable ownership seed but is often a
    // chromosome hotspot rather than the geometric center of the daughter.
    // This default-off mode grows each verified seed independently, then moves
    // both surviving pair members to their accepted component centroids only
    // when both sides have valid stable support. The paired all-or-none rule
    // prevents a one-sided center change from collapsing a proven split.
    bool finalImageShapeVerifiedPeakSeedCentroidEnabled = false;
    float finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio = 0.70f;
    // Replace the Euclidean bisector between a strict verified peak pair with
    // a 3D marker watershed. Each voxel belongs to the seed that reaches it
    // through the brighter bottleneck path, so the ownership boundary follows
    // the actual dark sheet even when chromosome hotspots differ in Z.
    bool finalImageShapeVerifiedPairWatershedOwnershipEnabled = false;
    float finalImageShapeVerifiedPairWatershedRadiusScale = 1.80f;
    // For a verified close pair, search a cone around the detector's coarse
    // split direction for the profile with two balanced peaks and the deepest
    // normalized saddle. The chosen valley normal supplies a half-prominence
    // short radius while the connected support keeps both broad PCA axes.
    // This is image-relative and does not use a frame, dataset, count, or GT.
    bool finalImageShapeVerifiedPairValleyAxisEnabled = false;
    float finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees = 50.0f;
    float finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction = 0.55f;
    float finalImageShapeVerifiedPairValleyAxisSearchRadiusScale = 1.60f;
    float finalImageShapeVerifiedPairValleyAxisMinDropFraction = 0.20f;
    float finalImageShapeVerifiedPairValleyAxisMinPeakBalance = 0.35f;
    float finalImageShapeVerifiedPairValleyAxisMinCenterAlignment = 0.85f;
    bool finalImageShapeVerifiedPairValleyAxisUseWatershedCenters = false;
    float finalImageShapeVerifiedPairValleySheetDarkRiseFraction = 0.35f;
    float finalImageShapeVerifiedPairValleySheetCrossRadiusScale = 1.00f;
    float finalImageShapeVerifiedPairValleySheetMinElongation = 1.75f;
    float finalImageShapeVerifiedPairValleySheetMinContinuity = 0.45f;
    float finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio = 2.50f;
    float finalImageShapeVerifiedPairValleySheetFlankContrastFraction = 0.25f;
    // Robust cross-threshold support for the long-axis-only fallback. A level
    // counts only when PCA is valid, the principal eigenvalue is separated,
    // and its axis agrees with the selected support. Requiring a fraction of
    // every PCA-valid level prevents a few accidental gaps in a near-spherical
    // cell from creating an arbitrary orientation.
    float finalImageShapePcaLongAxisMinStableLevelFraction = 1.0f;
    float finalImageShapePcaShortAxisMinStableLevelFraction = 1.0f;
    bool finalImageShapePcaDiagnosticsEnabled = false;
    float finalImageShapePcaMinAdjacentEigenGapFraction = 0.10f;
    float finalImageShapePcaMinStableAxisDot = 0.94f;
    int finalImageShapePcaMinStableLevels = 3;
    // This diagnostics switch records every normalized support threshold and
    // its local image evidence without changing threshold selection or radii.
    // It stays false by default because one line is emitted per cell and level.
    bool finalImageShapeSupportLevelDiagnosticsEnabled = false;
    // This optional selector expresses the support threshold as a fraction of
    // the cell's own seed contrast above its robust local background. It lets
    // bright and dim cells use different noise multipliers without frame IDs.
    // Stable-run, boundary, and centroid checks still decide whether a level
    // is legal, and the established midpoint selector remains exact when false.
    bool finalImageShapeSupportRelativeSeedContrastEnabled = false;
    float finalImageShapeSupportRelativeSeedContrastFraction = 0.15f;
    float finalImageShapeSupportMaskRadiusScale = 1.60f;
    int finalImageShapeSupportMinVoxels = 20;
    float finalImageShapeSupportMinRadiusRatio = 0.20f;
    float finalImageShapeSupportMaxRadiusRatio = 2.00f;
    float finalImageShapeSupportShellInnerRadiusRatio = 0.72f;
    float finalImageShapeSupportSeedRadiusRatio = 0.25f;
    float finalImageShapeSupportMinNoiseMultiplier = 0.75f;
    float finalImageShapeSupportMaxNoiseMultiplier = 3.00f;
    int finalImageShapeSupportThresholdSteps = 7;
    float finalImageShapeSupportMinLargestComponentFraction = 0.35f;
    float finalImageShapeSupportBoundaryMarginRatio = 0.08f;
    float finalImageShapeSupportMaxBoundaryFraction = 0.08f;
    float finalImageShapeSupportMaxStableAxisChange = 0.25f;
    int finalImageShapeSupportMinStableLevels = 3;
    float finalImageShapeSupportMaxCentroidShiftRadiusRatio = 0.35f;
    float finalImageShapeSupportRadiusSigmaScale = 2.2360679f;
    float finalImageShapeSupportApertureExpansionRatio = 1.50f;
    int finalImageShapeSupportMaxApertureRetries = 1;
    // This separate default-off physical guard uses center distance and the
    // two fitted directional radii. It permits the configured surface overlap
    // but prevents a large fitted ellipsoid from swallowing a neighbor.
    bool finalImageShapeNeighborConstraintEnabled = false;
    float finalImageShapeNeighborAllowedOverlapFraction = 0.05f;
    float finalImageShapeNeighborMinUniformScale = 0.50f;
    // A fitted image component is stronger evidence than an impossible center
    // layout created by duplicate candidates. This optional guard limits how
    // much volume the later neighbor projection may remove from that image fit.
    // It stays false so existing datasets keep the exact historical behavior.
    bool finalImageShapeNeighborVolumeRetentionGuardEnabled = false;
    float finalImageShapeNeighborMinVolumeRetentionFraction = 0.50f;
    // The historical neighbor guard scales all three axes together. This
    // optional solver instead projects only the axes that contribute to the
    // center-line conflict, which preserves perpendicular image evidence.
    // It remains false by default so every established YAML keeps the exact
    // uniform behavior unless it explicitly requests direction-aware radii.
    bool finalImageShapeDirectionalNeighborConstraintEnabled = false;
    int finalImageShapeDirectionalNeighborMaxIterations = 128;
    float finalImageShapeDirectionalNeighborTolerance = 1.0e-5f;

    // This optional final count pass removes only nearly vertical candidate
    // pairs that converge to the same smoothed image peak and have no bridge
    // valley. It stays off unless one dataset YAML requests it.
    bool finalAxialDuplicateMergeEnabled = false;
    int finalAxialDuplicateMergeMinCells = 0;
    float finalAxialDuplicateMergeMaxXyDistance = 3.0f;
    float finalAxialDuplicateMergeMinZSlices = 2.0f;
    float finalAxialDuplicateMergeMaxZSlices = 3.2f;
    float finalAxialDuplicateMergeMinBridgeRatio = 0.85f;
    float finalAxialDuplicateMergeMinEndpointBalance = 0.65f;
    int finalAxialDuplicateMergePeakRadiusXY = 4;
    int finalAxialDuplicateMergePeakRadiusZ = 3;

    bool signalStatsEnabled = false;
    float shellInnerScale = 1.05f;
    float shellOuterScale = 1.35f;
    float minTop10MinusShell = -1.0f;
    float minMeanMinusShell = -1000000.0f;
    int minBiologicalVoxelCount = -1;
    float minBiologicalMajorRadius = -1.0f;
    int smallArtifactSparseMaxCells = -1;
    int smallArtifactMaxVoxels = -1;
    float smallArtifactMaxTop10Intensity = -1.0f;
    float smallArtifactMaxMeanIntensity = -1.0f;
    bool rejectTinyBrightArtifacts = false;

    bool biologicalNearDuplicateMergeEnabled = false;
    float minBiologicalCenterDistance = -1.0f;
    bool adaptiveNearDuplicateMergeEnabled = false;
    int adaptiveNearDuplicateMinCells = -1;
    int adaptiveNearDuplicateMaxCells = -1;
    float adaptiveNearDuplicateDistance = -1.0f;
    float adaptiveNearDuplicateMinPairRatio = -1.0f;
    bool localMaxSeedEnabled = false;
    int localMaxSeedMinStrongSeedCount = -1;
    float localMaxSeedMinDistance = 8.0f;
    float localMaxSeedMaxPerFrameFactor = 2.5f;
    bool useHighSeedCenterForSplitCells = false;

    // Experimental raw intensity seed segmentation path. This keeps the old
    // percentile connected component method available, but lets CellLumen
    // try a marker controlled region grow that is closer to seeded watershed:
    // local background subtraction finds markers, then each marker claims only
    // nearby permissive mask voxels. It is intended for dim or bridged embryo
    // frames where one global threshold either loses cells or merges them.
    bool seededWatershedEnabled = false;
    bool seededWatershedPreferOverPercentile = false;
    // Some low-contrast volumes can leave biological candidates in the
    // independent watershed path while every percentile candidate is rejected
    // by the later contrast prior. This opt-in fallback prevents that specific
    // empty-selection failure without relaxing either detector's acceptance
    // gates. It remains false so established dataset configs keep throwing on
    // an empty percentile result unless they explicitly request the fallback.
    bool seededWatershedFallbackWhenPercentileEmptyEnabled = false;
    // Opt-in compatibility-safe grouping for unusually large cells whose one
    // connected foreground basin can contain several valid intensity peaks.
    // False preserves both the legacy per-seed result and its lower artifact
    // construction cost for every existing dataset configuration.
    bool seededWatershedConnectedBasinMergeEnabled = false;
    // Experimental irregular-body reconciliation.  Unlike the all-or-nothing
    // connected-basin option, this evaluates each face-connected watershed
    // group and keeps the old per-seed result unless elongation, measured
    // support paths and raw-intensity bridge evidence all support one body. All
    // three switches are required before a YAML can change candidate count.
    bool irregularBodyReconcileEnabled = false;
    bool irregularBodyReconcileDiagnosticOnly = true;
    bool irregularBodyReconcileApply = false;
    int irregularBodyReconcileMinPrimarySeeds = 2;
    int irregularBodyReconcileMaxPrimarySeeds = 16;
    int irregularBodyReconcileMinSupportVoxels = 20;
    int irregularBodyReconcileMaxSupportVoxelsForPath = 250000;
    bool irregularBodyReconcileRejectBoundaryTouch = true;
    float irregularBodyReconcileMinMergedElongation = 1.8f;
    float irregularBodyReconcileMinSeedAxisAlignment = 0.80f;
    float irregularBodyReconcileMinPcaVariance = 1.0e-6f;
    float irregularBodyReconcileBridgeSampleStepPhysical = 1.0f;
    int irregularBodyReconcileMinBridgeInteriorSamples = 3;
    float irregularBodyReconcileBridgeSampleThresholdFraction = 0.30f;
    float irregularBodyReconcileMinBridgeContinuity = 0.70f;
    float irregularBodyReconcileMinBridgeValleyRatio = 0.25f;
    float irregularBodyReconcileMaxBridgePathDetourRatio = 3.0f;
    // Default-off V3 replaces the global-PCA/all-bridges hard decision with a
    // local support-tree group score. The V2 fields above remain its evidence
    // targets, so old YAMLs preserve their exact behavior and output.
    bool irregularBodyReconcileSoftEvidenceV3Enabled = false;
    float irregularBodyReconcileSoftEvidenceQuantile = 0.20f;
    float irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction = 0.50f;
    float irregularBodyReconcileSoftEvidenceMaxWeakRunFraction = 0.40f;
    float irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength = 2.0f;
    float irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy = 0.25f;
    float irregularBodyReconcileSoftEvidenceMinGroupScore = 0.62f;
    // Default-off V4 keeps the V3 support-tree topology but derives bridge
    // references from current raw endpoint evidence and scores cropped bodies
    // continuously. Existing V2/V3 YAMLs never enter this path.
    bool irregularBodyReconcileAdaptiveEvidenceV4Enabled = false;
    float irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty = 0.08f;
    float irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight = 0.24f;
    float irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight = 0.28f;
    // Persist the exact accepted connected support as a versioned RLE sidecar
    // for the independent FineTopology process. This never changes the legacy
    // ellipsoid CSV and is deliberately separate from applying a center merge.
    bool irregularBodyReconcileSupportMaskSidecarEnabled = false;
    // Whole-frame safety gates protect the no-miss priority.  If one frame
    // contains too many supported groups or would remove too many centers,
    // the entire experimental reconciliation is discarded for that frame.
    int irregularBodyReconcileMaxAppliedGroups = 64;
    float irregularBodyReconcileMaxCenterReductionFraction = 0.35f;
    // Optional image-derived shape fit for a connected watershed basin. The
    // local-contrast weighted second moments determine only the three axis
    // ratios; a common scale then makes the ellipsoid volume equal the basin's
    // measured physical voxel volume. This makes thin protrusions contribute
    // through their volume instead of letting their extreme endpoints control
    // the radii, while a genuinely growing body still produces a larger output.
    // It is intentionally default-off and requires the connected-basin path so
    // every previously validated YAML retains the exact legacy radius fit.
    bool seededWatershedAutoBodyShapeEnabled = false;
    // Small or poorly sampled basins keep the legacy radius estimate because
    // their weighted covariance is not a stable three-dimensional shape cue.
    int seededWatershedAutoBodyShapeMinVoxels = 1000;
    bool seededWatershedRescueEnabled = false;
    int seededWatershedPreferBaseCountMin = -1;
    int seededWatershedPreferBaseCountMax = -1;
    float seededWatershedSignalSigma = 1.0f;
    float seededWatershedBackgroundSigma = 12.0f;
    // Quantile used to normalize the local-contrast volume before the
    // percentile/floor thresholds below. Keeping the historical 0.995 default
    // makes this an opt-in acquisition-context control for existing YAMLs.
    float seededWatershedContrastNormalizerQuantile = 0.995f;
    // Optional repair for an acquisition that ends at the configured output
    // ROI while its outer pixel band remains continuous with the neighboring
    // band (a data-derived crop cue, rather than a path or image-width rule).
    // Disabled by default so every existing YAML keeps historical thresholds.
    bool seededWatershedCropContextAdaptationEnabled = false;
    float seededWatershedCropContextNormalizerQuantile = 0.9890f;
    float seededWatershedCropContextMaskPercentile = 88.0f;
    // A sparse cropped field can need a tighter support mask than a crowded
    // cropped field: the broad low threshold may join two otherwise distinct
    // dim bodies. This optional route interpolates two YAML endpoints from
    // measured foreground occupancy. It only changes the crop-context mask;
    // full acquisitions and all existing YAMLs retain byte-compatible output.
    bool seededWatershedCropContextMaskDensityRoutingEnabled = false;
    float seededWatershedCropContextSparseMaskPercentile = 94.0f;
    float seededWatershedCropContextMaskDensityRatioLow = 0.35f;
    float seededWatershedCropContextMaskDensityRatioHigh = 0.50f;
    float seededWatershedCropContextMinEdgeContinuity = 0.80f;
    float seededWatershedSeedPercentile = 99.25f;
    float seededWatershedMaskPercentile = 94.0f;
    float seededWatershedSeedThresholdFloor = 0.08f;
    float seededWatershedMaskThresholdFloor = 0.025f;
    // Optional boundary-aware peak scan. False preserves the historical
    // interior-only 3x3x3 maximum search for every existing dataset.
    bool seededWatershedIncludeBoundaryPeaksEnabled = false;
    // A narrower opt-in for laterally cropped fields of view. It includes x/y
    // edges while retaining the legacy exclusion of the first/last z slices.
    bool seededWatershedIncludeLateralBoundaryPeaksEnabled = false;
    float seededWatershedMinSeedDistance = 18.0f;
    float seededWatershedCloseSeedMinDistance = 10.0f;
    float seededWatershedMinValleyDrop = 0.0f;
    float seededWatershedMaxGrowDistance = 30.0f;
    bool seededWatershedUseDistanceTransform = false;
    // Optional center estimate from the thick interior of each final watershed
    // label. This is intentionally disabled by default so established datasets
    // retain the exact intensity/geometric center path and its runtime cost.
    bool seededWatershedDistanceCoreCenterEnabled = false;
    // Keep voxels whose anisotropic distance-to-mask-boundary is at least this
    // fraction of the maximum for their final seed label (runtime-clamped 0..1).
    float seededWatershedDistanceCoreFraction = 0.70f;
    // Zero preserves makeDetectedCellFromComponent's center; one replaces it
    // with the unweighted core centroid (runtime-clamped 0..1).
    float seededWatershedDistanceCoreCenterBlend = 1.0f;
    float seededWatershedDistancePriorityWeight = 1.0f;
    float seededWatershedContrastPriorityWeight = 1.0f;
    float seededWatershedSeedDistancePenaltyWeight = 0.01f;
    float seededWatershedCenterSeedBlend = 0.0f;
    int seededWatershedMinVoxels = 350;
    bool seededWatershedAdaptiveMinVoxelsEnabled = false;
    int seededWatershedAdaptiveMinVoxelsCellCount = 0;
    int seededWatershedAdaptiveDenseMinVoxels = 350;
    int seededWatershedMaxSeeds = 650;
    float seededWatershedRescueMinDistance = 24.0f;
    float seededWatershedRescueMaxAddedFraction = 0.12f;
    int seededWatershedRescueMaxAdded = 40;
    bool seededWatershedLowRescueEnabled = false;
    float seededWatershedLowRescueSeedPercentile = 70.0f;
    int seededWatershedLowRescueMinVoxels = 1000;
    float seededWatershedLowRescueMinSeedDistance = -1.0f;
    float seededWatershedLowRescueCloseSeedMinDistance = -1.0f;
    float seededWatershedLowRescueMinValleyDrop = -1.0f;
    bool seededWatershedLowRescueRefineEnabled = false;
    // Assign every low-threshold candidate to at most one nearest published
    // center before refinement.  The legacy radius-neighborhood averaging is
    // preserved when this opt-in switch is false.
    bool seededWatershedLowRescueRefineExclusiveOwnershipEnabled = false;
    // Exclusive ownership can legitimately move a published seed from one
    // image peak onto a neighboring low-threshold basin.  This default-off
    // observer checks the pre-refine and proposed centers against the same
    // local two-peak evidence used by the later merge guards.  Apply remains
    // independently disabled so evidence collection cannot change output.
    bool seededWatershedLowRescueRefinePeakPairPreserveEnabled = false;
    bool seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled = false;
    int seededWatershedLowRescueRefinePeakPairPreserveMaxAdded = 0;
    float seededWatershedLowRescueRefineDistance = 24.0f;
    float seededWatershedLowRescueMinDistance = 40.0f;
    int seededWatershedLowRescueMinCandidateVoxels = 2000;
    float seededWatershedLowRescueMinTop10MinusShell = 72.0f;
    float seededWatershedLowRescueClusterDistance = -1.0f;
    bool seededWatershedLowRescueSortByDistance = false;
    int seededWatershedLowRescueMaxAdded = 16;
    int seededWatershedLowRescueMinBaseCells = -1;
    int seededWatershedLowRescueMaxBaseCells = -1;
    // The ordinary low rescue favors distant candidates and stops at a small
    // count limit. A close real neighbor can therefore remain in the image
    // candidate pool without reaching the output. This default-off overflow
    // checks only nearby candidates for two local peaks before adding them.
    bool seededWatershedLowRescueClosePeakOverflowEnabled = false;
    float seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio = -1.0f;
    int seededWatershedLowRescueClosePeakOverflowMaxAdded = 2;
    float seededWatershedLowRescueClosePeakOverflowMinDistance = 6.0f;
    float seededWatershedLowRescueClosePeakOverflowMaxDistance = 12.0f;
    bool seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled = false;
    float seededWatershedLowRescueClosePeakOverflowMaxValleyRatio = 1.0f;
    float seededWatershedLowRescueClosePeakOverflowMinValleyDrop = 0.0f;
    bool seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled = false;
    float seededWatershedLowRescueClosePeakOverflowDensityRatioLow = 0.5f;
    float seededWatershedLowRescueClosePeakOverflowDensityRatioHigh = 0.7f;
    float seededWatershedLowRescueClosePeakOverflowDenseMinDistance = -1.0f;
    float seededWatershedLowRescueClosePeakOverflowDenseMaxDistance = -1.0f;
    float seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio = -1.0f;
    float seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop = -1.0f;
    // Preserve the two image peak positions that admitted a strict close
    // rescue, then restore them after all count-changing cleanup. This avoids
    // a later broad centroid refinement pulling both daughter centers back
    // into their shared saddle. The switch is default-off for old YAML files.
    bool seededWatershedLowRescueClosePeakAnchorEnabled = false;
    // Optional morphology audit for the dark sheet between two owned peaks.
    // A true pair of long Pavac daughters often owns a long, narrow valley;
    // ordinary texture inside one broad nucleus usually makes only a local
    // dark patch. The audit is default-off and initially records evidence only.
    bool seededWatershedLowRescueValleySheetAuditEnabled = false;
    float seededWatershedLowRescueValleySheetCrossRadius = 14.0f;
    float seededWatershedLowRescueValleySheetDarkRiseFraction = 0.35f;
    int seededWatershedLowRescueValleySheetGridHalfSize = 16;
    // Optional second-scale rescue. The established broad DoG remains the main
    // detector; this independent fine DoG only proposes compact peaks that the
    // broad scale cannot represent. It is default-off and its diagnostic mode
    // cannot change centers or counts.
    bool finalFinePeakRescueEnabled = false;
    bool finalFinePeakRescueDiagnosticOnly = true;
    float finalFinePeakRescueSignalSigma = 0.80f;
    float finalFinePeakRescueBackgroundSigma = 3.00f;
    float finalFinePeakRescuePeakPercentile = 99.90f;
    float finalFinePeakRescueMinCenterDistance = 12.0f;
    float finalFinePeakRescueNmsDistance = 6.0f;
    int finalFinePeakRescueMaxCandidatesLogged = 64;
    // Production acceptance uses only measurements relative to the frame's
    // own fine DoG distribution and each candidate's local robust noise. A
    // connected 3D body must remain inside its audit aperture so truncated
    // background structures cannot masquerade as a thin cell.
    float finalFinePeakRescueMinContrastThresholdRatio = 3.30f;
    float finalFinePeakRescueMinRawSnr = 5.50f;
    float finalFinePeakRescueSupportNoiseMultiplier = 3.00f;
    float finalFinePeakRescueShellInnerRadius = 14.0f;
    float finalFinePeakRescueShellOuterRadius = 20.0f;
    int finalFinePeakRescueApertureRadiusXy = 20;
    int finalFinePeakRescueApertureRadiusZ = 4;
    int finalFinePeakRescueMinSupportVoxels = 50;
    int finalFinePeakRescueMaxSupportVoxels = 500;
    float finalFinePeakRescueMinPhysicalSpan = 14.0f;
    bool finalFinePeakRescueRejectBoundarySupport = true;
    int finalFinePeakRescueMaxAdded = 4;
    // A final multiscale observer can promote only candidates that independently
    // pass persistent-scale, local-noise, connected-support, and ownership
    // evidence. The analyzer itself remains diagnostic-only; this separate
    // default-off switch is the only path allowed to append its ready rows.
    bool finalMultiscaleCandidateRescueEnabled = false;
    bool finalMultiscaleCandidateRescueRequireCropContext = false;
    int finalMultiscaleCandidateRescueMaxAdded = 1;
    float finalMultiscaleCandidateRescueMaxExistingDistance = -1.0f;
    // The support centroid is the historical promotion center. A multiscale
    // peak can own an asymmetric support cloud, so this separate opt-in keeps
    // the stable DoG seed instead. The represented waiver remains independent:
    // a candidate inside an existing ellipsoid still needs local two-peak and
    // valley evidence before it may coexist with its nearest owner.
    bool finalMultiscaleCandidateRescueUseSeedCenter = false;
    bool finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled = false;
    // Keep the established support/persistence/SNR ready gate by default.
    // A separate experiment may let represented candidates rely on the raw
    // seed plus the still-mandatory local peak-pair/saddle proof instead.
    bool finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady = true;
    // Zero preserves the historical unlimited behavior. A positive value is
    // a frame-local safety budget after ownership and image evidence pass.
    int finalMultiscaleCandidateRescueMaxAddedPerOwner = 0;
    // A sequence-local rescue can expose nuclei that are below the usable
    // contrast of one Original frame but remain spatially persistent in the
    // neighboring raw TIFFs. The module is default-off, dataset agnostic, and
    // is allowed to run only after an independent image-boundary route fires.
    bool finalTemporalMedianPeakRescueEnabled = false;
    int finalTemporalMedianPeakRescueHalfWindow = 3;
    int finalTemporalMedianPeakRescueMinFrames = 4;
    float finalTemporalMedianPeakRescueNormalizeLowPercentile = 20.0f;
    float finalTemporalMedianPeakRescueNormalizeHighPercentile = 99.9f;
    float finalTemporalMedianPeakRescueSignalSigmaXy = 2.5f;
    float finalTemporalMedianPeakRescueSignalSigmaZ = 0.8f;
    float finalTemporalMedianPeakRescueBackgroundSigmaXy = 9.0f;
    float finalTemporalMedianPeakRescueBackgroundSigmaZ = 2.5f;
    int finalTemporalMedianPeakRescueLocalMaxRadiusXy = 4;
    int finalTemporalMedianPeakRescueLocalMaxRadiusZ = 1;
    int finalTemporalMedianPeakRescueBoundaryMargin = 0;
    float finalTemporalMedianPeakRescueMinExistingDistance = 12.0f;
    int finalTemporalMedianPeakRescueMaxAdded = 100;
    float finalTemporalMedianPeakRescueCoarseSignalSigmaXy = 4.0f;
    float finalTemporalMedianPeakRescueCoarseSignalSigmaZ = 1.0f;
    float finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy = 12.0f;
    float finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ = 3.0f;
    int finalTemporalMedianPeakRescueCoarseMaxAdded = 10;
    float finalTemporalMedianPeakRescueFallbackRadius = 8.0f;
    bool finalTemporalMedianPeakRescueEvidenceFilterEnabled = false;
    float finalTemporalMedianPeakRescueCrossScaleMaxDistance = 18.0f;
    float finalTemporalMedianPeakRescueTemporalRankFraction = 0.03f;
    float finalTemporalMedianPeakRescueMinPersistentFrameFraction = 0.70f;
    float finalTemporalMedianPeakRescueExistingOwnershipDistance = 18.0f;
    float finalTemporalMedianPeakRescueCandidateCompetitionDistance = 24.0f;
    float finalTemporalMedianPeakRescueSupportThresholdFraction = 0.35f;
    float finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier = 2.5f;
    int finalTemporalMedianPeakRescueAdaptiveScoreMinPool = 8;
    bool finalTemporalMedianPeakRescueAuditCandidateLedger = false;
    bool finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius = false;
    float finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction = 0.40f;
    bool finalTemporalMedianPeakRescueSupportMassRelocalization = false;
    float finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier = -1.0f;
    float finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier = -1.0f;
    float finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier = -1.0f;
    float finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier = -1.0f;
    float finalTemporalMedianPeakRescueMinSupportSpanQuantile = -1.0f;
    bool finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled = false;
    bool finalTemporalMedianPeakRescueOwnedZCorrectionEnabled = false;
    float finalDuplicateMergeDistance = -1.0f;
    // Real dim neighboring cells can be closer than the historical final merge
    // distance. This default-off guard checks the image for two separate local
    // contrast peaks and a valley before either final duplicate merge deletes
    // one candidate. Leaving it false preserves the exact merge decisions used
    // by every existing dataset YAML.
    bool finalMergeDistinctPeakGuardEnabled = false;
    // Cluster collapse is a separate cleanup stage, so it receives its own
    // default-off switch. An opt-in YAML can protect cluster links without
    // changing the two ordinary final duplicate merge stages.
    bool finalClusterCollapseDistinctPeakGuardEnabled = false;
    // Pavac contains close real nuclei whose smoothed glow has two separated
    // peaks but no measurable dark valley. This second, default-off cluster
    // guard accepts that image geometry only inside cluster collapse. It does
    // not relax either duplicate merge or the final ellipsoid cleanup.
    bool finalClusterCollapseShallowPeakGuardEnabled = false;
    // Candidate centers must still describe meaningfully different spatial
    // basins, and the image must contain two separate local maxima. Keeping
    // these limits separate avoids preserving nearly identical duplicates.
    float finalClusterCollapseShallowPeakMinCenterDistance = 8.0f;
    float finalClusterCollapseShallowPeakMinPeakSeparation = 4.0f;
    // Very bright compact cores can both exceed the global contrast
    // normalizer. The historical clipping then turns their peaks and the
    // intervening halo into one flat plateau. This separate default-off option
    // retains values above one only for the opt-in merge evidence stack, so
    // existing dataset configs keep the previous guard measurements exactly.
    bool finalMergeDistinctPeakUnclippedContrastEnabled = false;
    float finalMergeDistinctPeakSignalSigma = 1.5f;
    float finalMergeDistinctPeakBackgroundSigma = 8.0f;
    int finalMergeDistinctPeakSearchRadiusXY = 6;
    int finalMergeDistinctPeakSearchRadiusZ = 2;
    float finalMergeDistinctPeakMinSeparation = 6.0f;
    float finalMergeDistinctPeakMinPeakBalance = 0.05f;
    float finalMergeDistinctPeakMaxValleyRatio = 0.75f;
    float finalMergeDistinctPeakMinValleyDrop = 0.02f;
    // Preserving two candidates is not enough when both watershed centroids
    // remain between two real compact cores. This separate default-off step
    // can move a mutual-nearest pair back to the two peaks already measured by
    // the image guard, but only under stricter valley and bounded-move tests.
    bool finalDistinctPeakReanchorEnabled = false;
    bool finalDistinctPeakReanchorUnclippedContrastEnabled = false;
    float finalDistinctPeakReanchorMaxCandidateDistance = 6.0f;
    float finalDistinctPeakReanchorMinPeakSeparation = 8.0f;
    float finalDistinctPeakReanchorMinSeparationGain = 1.5f;
    float finalDistinctPeakReanchorMinPeakBalance = 0.20f;
    float finalDistinctPeakReanchorMaxValleyRatio = 0.50f;
    float finalDistinctPeakReanchorMaxMoveScaled = 12.0f;
    float finalDistinctPeakReanchorMaxMoveRadiusScale = 0.75f;
    float finalDistinctPeakReanchorMinOtherDistance = 4.0f;
    float finalDistinctPeakReanchorBlend = 1.0f;
    bool finalLocalRefineEnabled = false;
    float finalLocalRefineRadius = 24.0f;
    float finalLocalRefineQuantile = 0.75f;
    float finalLocalRefineBlend = 1.0f;
    // Default -1 preserves the old behavior where finalLocalRefineBlend moves
    // x, y, and z together. Sparse embryo tuning can set this to 0 so local
    // brightness refinement improves x/y without pulling a z-separated cell
    // toward the wrong slice.
    float finalLocalRefineZBlend = -1.0f;
    bool finalZColumnRefineEnabled = false;
    float finalZColumnRefineRadiusXY = 10.0f;
    float finalZColumnRefineHalfWindowScaled = 28.0f;
    float finalZColumnRefineQuantile = 0.75f;
    float finalZColumnRefineMinScoreFraction = 0.65f;
    float finalZColumnRefineMaxMoveScaled = 24.0f;
    float finalZColumnRefineBlend = 1.0f;
    // Default false keeps the historical symmetric z correction. Sparse early
    // embryos sometimes only need upward z recovery; enabling this skips
    // downward z moves that can collapse a real upper z peak into a lower one.
    bool finalZColumnRefinePositiveOnly = false;
    // Low-contrast stacks can place two axial brightness lobes inside one
    // refinement window. This default-off mode selects the qualified local
    // peak nearest the current candidate and averages only that peak's
    // continuous lobe instead of averaging slices across an inter-cell valley.
    bool finalZColumnRefineLocalLobeEnabled = false;
    // Nearby cells can share the same XY refinement aperture even though their
    // original watershed anchors occupy separate 3D brightness lobes. This
    // default-off mode assigns each sampled voxel to its nearest pre-refine
    // anchor before measuring Z, preventing one neighbor from pulling another
    // toward a false axial midpoint. The snapshot also avoids order-dependent
    // ownership as centers are refined one by one.
    bool finalZColumnRefineSpatialOwnershipEnabled = false;
    // A full-size XY aperture is still useful for isolated dim cells, but it
    // can mix two candidates whose projections overlap while their watershed
    // anchors occupy different Z lobes. This default-off mode shrinks the
    // aperture only for that measured neighbor geometry instead of imposing a
    // smaller radius on the whole frame.
    bool finalZColumnRefineNeighborAdaptiveRadiusEnabled = false;
    float finalZColumnRefineNeighborAdaptiveRadiusXY = 8.0f;
    float finalZColumnRefineNeighborAdaptiveRadiusScale = 0.75f;
    float finalZColumnRefineNeighborAdaptiveHalfWindowScale = 0.45f;
    float finalZColumnRefineNeighborMaxXYDistance = 14.0f;
    float finalZColumnRefineNeighborMinXYRadiusRatio = 0.55f;
    float finalZColumnRefineNeighborMaxXYRadiusRatio = 0.90f;
    float finalZColumnRefineNeighborMinZSeparationScaled = 21.0f;
    float finalZColumnRefineNeighborMaxZSeparationScaled = 84.0f;
    int finalZColumnRefineMinCells = -1;
    int finalZColumnRefineMaxCells = -1;
    // Default behavior keeps the original pre-collapse z refine stage. Some
    // early sparse tests need z correction after cluster collapse because the
    // collapse centroid can average the refined z values back toward the wrong
    // bright slice. The post-collapse switch is default-off for safety.
    bool finalZColumnRefineBeforeCollapseEnabled = true;
    bool finalPostCollapseZColumnRefineEnabled = false;
    bool finalZPeakSplitEnabled = false;
    int finalZPeakSplitMinCells = -1;
    int finalZPeakSplitMaxCells = -1;
    int finalZPeakSplitMaxAdded = 2;
    bool finalZPeakSplitAddOnlyEnabled = false;
    // Add-only split normally publishes both measured daughters alongside the
    // original center.  This optional mode keeps just the daughter that is
    // least represented by the current center set, preserving the original
    // while spending one rescue slot per independent image peak.
    bool finalZPeakSplitAddOnlyBestChildOnly = false;
    float finalZPeakSplitMinMajorRadius = 22.0f;
    float finalZPeakSplitRadiusXY = 24.0f;
    float finalZPeakSplitQuantile = 0.82f;
    float finalZPeakSplitMinPeakScoreFraction = 0.55f;
    float finalZPeakSplitMaxParentTop10MinusShell = -1.0f;
    bool finalZPeakSplitLocal3DFallbackEnabled = false;
    bool finalZPeakSplitPreferLocal3D = false;
    float finalZPeakSplitLocal3DCentroidRadiusXY = 10.0f;
    float finalZPeakSplitLocal3DCentroidHalfWindowScaled = 14.0f;
    float finalZPeakSplitMinSeparationScaled = 24.0f;
    float finalZPeakSplitMaxSeparationScaled = 70.0f;
    float finalZPeakSplitMaxCenterShiftXY = 45.0f;
    float finalZPeakSplitRadiusScale = 0.78f;
    // Default-off rescue ordering for sparse early frames. The old z-peak
    // add-only path used traversal order, which could spend the whole rescue
    // budget on ordinary bright sub-peaks before later z-biased cells were
    // checked. When enabled, all safe split candidates are scored first and
    // only the strongest center-shift rescues are committed.
    bool finalZPeakSplitPrioritizeCandidates = false;
    float finalZPeakSplitPriorityMinPeakShiftScaled = 0.0f;
    float finalZPeakSplitPriorityScoreWeight = 0.02f;
    // A weak satellite beside an unusually strong merged body can represent a
    // second dim cell. This default-off relation ranks only measured 3D peaks
    // that stay spatially independent from the strong neighbor.
    bool finalZPeakSplitContrastNeighborPriorityEnabled = false;
    bool finalZPeakSplitContrastNeighborRequired = false;
    float finalZPeakSplitContrastNeighborHighRatio = 3.0f;
    float finalZPeakSplitContrastNeighborMaxDistance = 70.0f;
    float finalZPeakSplitContrastNeighborMinPeakDistance = 18.0f;
    float finalZPeakSplitContrastNeighborPriorityBoost = 100.0f;
    // The normal z-peak split stage runs before later cleanup/collapse. Sparse
    // early frames can also need a tiny add-only split after collapse, where two
    // close z-separated cells may have become one final center. Both switches
    // preserve old behavior unless explicitly changed in YAML.
    bool finalZPeakSplitBeforeCollapseEnabled = true;
    bool finalPostCollapseZPeakSplitEnabled = false;
    // Default-off add-only rescue for final collapsed centers whose x/y is
    // reasonable but whose z profile has another strong upper slice. This is
    // designed for sparse early embryos where two cells can be very close in
    // x/y but separated in z after collapse.
    bool finalZProfileRescueAddEnabled = false;
    int finalZProfileRescueMinCells = -1;
    int finalZProfileRescueMaxCells = -1;
    int finalZProfileRescueMaxAdded = 4;
    // Deprecated legacy count-window boost fields. They are still parsed and
    // printed for old YAMLs, but the runtime boost below is evidence-driven so
    // recall does not hinge on an exact post-collapse candidate count.
    int finalZProfileRescueBoostMinCells = -1;
    int finalZProfileRescueBoostMaxCells = -1;
    int finalZProfileRescueBoostMaxAdded = -1;
    bool finalZProfileRescueEvidenceBoostEnabled = false;
    int finalZProfileRescueEvidenceBoostMaxAdded = -1;
    float finalZProfileRescueEvidenceBoostMinPriorityRatio = 0.60f;
    float finalZProfileRescueRadiusXY = 12.0f;
    float finalZProfileRescueHalfWindowScaled = 42.0f;
    float finalZProfileRescueQuantile = 0.70f;
    float finalZProfileRescueMinScoreFraction = 0.72f;
    float finalZProfileRescueMinShiftScaled = 10.0f;
    float finalZProfileRescueMaxShiftScaled = 42.0f;
    float finalZProfileRescueMinExistingDistance = 6.0f;
    float finalZProfileRescueRadiusScale = 0.90f;
    float finalZProfileRescueShiftPriorityWeight = 1.0f;
    // A high score on a later Z slice can be only the shoulder of one broad
    // nucleus. This default-off gate requires two scale-aware local maxima
    // separated by an interior valley before an add-only rescue is allowed.
    // Ratios remain intensity-scale independent; slice distances are converted
    // through effectiveZScaling() by the detector.
    bool finalZProfileRescuePeakPairEvidenceEnabled = false;
    int finalZProfileRescuePeakPairMinSliceSeparation = 2;
    float finalZProfileRescuePeakPairParentMaxOffsetSlices = 2.0f;
    float finalZProfileRescuePeakPairMinPeakBalance = 0.50f;
    float finalZProfileRescuePeakPairMinValleyProminence = 0.22f;
    // Optional and independently default-off: after the peak pair passes, move
    // only the rescued XY center to the positive high-quantile mass on its own
    // slice. This changes localization, never evidence acceptance.
    bool finalZProfileRescuePeakPairRefineXyEnabled = false;
    // A negative value preserves the historical behavior by inheriting the
    // profile-evidence radius above.  An explicit radius changes only the XY
    // centroid of an already accepted peak-pair rescue.
    float finalZProfileRescuePeakPairRefineXyRadius = -1.0f;
    // Reuse the raw signal-tail aperture before later density routing changes
    // the general local-refine radius. This remains default-off and never
    // changes which Z-profile peaks pass their balance and valley checks.
    bool finalZProfileRescuePeakPairRefineXyUseSignalTailRadius = false;
    // A merged center lies between the two measured peaks. After the pair has
    // passed all balance and valley checks, this optional step moves the old
    // center back onto the measured parent peak while the rescue owns the other
    // peak. False keeps historical add-only behavior exactly unchanged.
    bool finalZProfileRescuePeakPairReanchorParentEnabled = false;
    bool finalZProfileRescuePeakPairAddParentCopyEnabled = false;
    bool finalBrightPairMidpointRescueEnabled = false;
    int finalBrightPairMidpointRescueMinCells = -1;
    int finalBrightPairMidpointRescueMaxCells = -1;
    int finalBrightPairMidpointRescueMaxAdded = 2;
    float finalBrightPairMidpointRescueMinDistance = 34.0f;
    float finalBrightPairMidpointRescueMaxDistance = 48.0f;
    float finalBrightPairMidpointRescueMinTop10MinusShell = 55.0f;
    float finalBrightPairMidpointRescueRadiusScale = 0.85f;
    float finalBrightPairMidpointRescueMinAddedDistance = 18.0f;
    float finalBrightPairMidpointRescueMinExistingDistance = -1.0f;
    bool finalBrightPairMidpointRescueSortByExistingDistance = false;
    bool finalClusterCentroidRecallRescueEnabled = false;
    int finalClusterCentroidRecallRescueMinCells = -1;
    int finalClusterCentroidRecallRescueMaxCells = -1;
    int finalClusterCentroidRecallRescueMaxAdded = 12;
    int finalClusterCentroidRecallRescueMinClusterSize = 2;
    float finalClusterCentroidRecallRescueClusterDistance = 32.0f;
    float finalClusterCentroidRecallRescueMinAddedDistance = 6.0f;
    float finalClusterCentroidRecallRescueMinTop10MinusShell = -1.0f;
    float finalClusterCentroidRecallRescueRadiusScale = 0.90f;
    bool finalClusterCentroidCollapseEnabled = false;
    int finalClusterCentroidCollapseMinCells = -1;
    int finalClusterCentroidCollapseMaxCells = -1;
    int finalClusterCentroidCollapseMinClusterSize = 2;
    float finalClusterCentroidCollapseLinkDistance = 34.0f;
    float finalClusterCentroidCollapseRadiusScale = 1.0f;
    bool finalClusterCentroidCollapseUseSignalWeights = false;
    // This opt-in path derives one frame-local cluster distance from the
    // current candidates' equivalent ellipsoid radius and robust non-duplicate
    // spacing. It does not use a frame number or expected cell count. The
    // default remains false, so verified fixed-distance YAMLs keep their exact
    // historical cluster behavior.
    bool finalAdaptiveClusterDistanceEnabled = false;
    float finalAdaptiveClusterDistanceMin = 8.0f;
    float finalAdaptiveClusterDistanceMax = 30.0f;
    float finalAdaptiveClusterDistanceRadiusScale = 1.0f;
    float finalAdaptiveClusterDistanceNearestNeighborScale = 0.65f;
    // Default-off early embryo safety path. Sparse C. elegans frames often show
    // several bright sub-peaks inside one large nucleus, so a pure local-peak
    // detector can over split one real cell into many candidates. When enabled,
    // CellLumen reads the legal starting initial.csv and uses only its cell
    // spacing scale to choose a cluster-collapse distance. It never reads GT.
    bool initialPriorClusterCollapseEnabled = false;
    std::string initialPriorCsvPath = "";
    // Prefer current-image size and spacing evidence over an initial.csv when
    // this opt-in switch is set. This keeps the established early-embryo
    // density/valley safeguards while making the collapse portable and usable
    // when no annotation-like center file exists. Existing YAMLs retain the
    // initial.csv behavior because the default is false.
    bool initialPriorClusterCollapseImageScaleEnabled = false;
    float initialPriorClusterCollapseImageRadiusScale = 1.0f;
    float initialPriorClusterCollapseImageNearestNeighborScale = 0.65f;
    int initialPriorClusterCollapseMinCells = 1;
    int initialPriorClusterCollapseMaxCells = 90;
    int initialPriorClusterCollapseMinClusterSize = 2;
    float initialPriorClusterCollapseLinkScale = 0.18f;
    float initialPriorClusterCollapseMinLinkDistance = 24.0f;
    float initialPriorClusterCollapseMaxLinkDistance = 42.0f;
    float initialPriorClusterCollapseMaxGroupDiameter = -1.0f;
    float initialPriorClusterCollapseRadiusScale = 1.0f;
    bool initialPriorClusterCollapseUseSignalWeights = false;
    // Default-off density-aware collapse. Distance-only clustering can mistake
    // several bright peaks inside one large early cell for separate cells, but
    // it can also over-merge real close daughters. These switches let CellLumen
    // use a small PCA-like brightness-density check on each collapse group
    // before deleting candidates. They are off unless a tuning YAML enables
    // them explicitly.
    bool initialPriorClusterCollapseDensityShapeEnabled = false;
    bool initialPriorClusterCollapseDensityCentroidEnabled = false;
    bool initialPriorClusterCollapseDensityTwoLobeGuardEnabled = false;
    bool initialPriorClusterCollapseDensityUseFrameThreshold = false;
    bool initialPriorClusterCollapseDensityMomentRadiiEnabled = false;
    float initialPriorClusterCollapseDensityQuantile = 0.55f;
    float initialPriorClusterCollapseDensityFrameQuantile = 0.94f;
    float initialPriorClusterCollapseDensityPadding = 10.0f;
    int initialPriorClusterCollapseDensityMinVoxels = 80;
    float initialPriorClusterCollapseDensityRadiusSigmaScale = 2.20f;
    float initialPriorClusterCollapseDensityTwoLobeMinDistance = 28.0f;
    float initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio = 0.62f;
    float initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio = 0.35f;
    float initialPriorClusterCollapseDensityTwoLobeMinDrop = 10.0f;
    // Default-off density stage guard. Raw candidate count alone is ambiguous:
    // early over-split frames and real mid-density frames can both have about
    // fifty candidates. The number of connected collapse groups is a cleaner
    // local estimate of how many real bodies the image currently supports.
    int initialPriorClusterCollapseSkipAboveGroupCount = -1;
    // Default-off bridge guard for the transition stage. If candidate count is
    // already moderate and at least one linked collapse group exceeds the
    // configured max diameter, the frame is likely past the early "one big
    // cell with internal peaks" regime. Skipping collapse preserves recall.
    int initialPriorClusterCollapseSkipDiameterGuardMinCells = -1;
    int initialPriorClusterCollapseSkipDiameterGuardMaxCells = -1;
    // Default-off safety net for sparse collapse. Instead of blocking a whole
    // ambiguous group from collapsing, this keeps the density centroid and adds
    // back only a few strong, far member candidates. This protects recall while
    // still removing most internal fragments.
    bool initialPriorClusterCollapseAmbiguousAddbackEnabled = false;
    int initialPriorClusterCollapseAmbiguousAddbackMinCells = 1;
    int initialPriorClusterCollapseAmbiguousAddbackMaxCells = 60;
    int initialPriorClusterCollapseAmbiguousAddbackMaxAdded = 8;
    int initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup = 1;
    float initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter = 28.0f;
    float initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance = 12.0f;
    float initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell = -1.0f;
    // Default-off valley guard for early sparse collapse. Real neighboring
    // cells normally have a dark gap between their bright cores, while duplicate
    // peaks inside one large cell have a more continuous bridge. When enabled,
    // cluster collapse refuses a merge if the center-to-center line has a
    // strong low-intensity valley.
    bool initialPriorClusterCollapseValleyGuardEnabled = false;
    float initialPriorClusterCollapseValleyMaxQ20Ratio = 0.72f;
    float initialPriorClusterCollapseValleyMinDrop = 15.0f;
    // Default-off 3D slab valley guard for early CellLumen collapse. The older
    // guard samples only the center line between two peaks; this one measures
    // the darkest cross-section across the bridge volume before CellUniverse
    // GlobalSelect can discard a close-daughter hypothesis.
    bool initialPriorClusterCollapseSlabValleyGuardEnabled = false;
    float initialPriorClusterCollapseSlabValleyMaxRatio = 0.85f;
    float initialPriorClusterCollapseSlabValleyMinDrop = 0.0f;
    float initialPriorClusterCollapseSlabValleyCrossRadius = 6.0f;
    int initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab = 3;
    bool finalDominatedDuplicateFilterEnabled = false;
    int finalDominatedDuplicateFilterMinCells = -1;
    int finalDominatedDuplicateFilterMaxCells = -1;
    float finalDominatedDuplicateFilterDistance = 10.0f;
    float finalDominatedDuplicateFilterMinVoxelRatio = 2.0f;
    float finalDominatedDuplicateFilterMinSignalRatio = 1.35f;
    float finalDominatedDuplicateFilterMinRadiusRatio = 1.25f;
    float finalDominatedDuplicateFilterMaxLoserTop10MinusShell = -1.0f;
    bool finalDominatedDuplicateFilterRequireTwoSignals = true;
    // Default-off, size-normalized duplicate cleanup. A fixed pixel distance
    // cannot represent both large early cells and small crowded late cells.
    // This filter instead asks whether each fitted ellipsoid center lies deep
    // inside the other fitted ellipsoid. It keeps the strongest survivor and
    // never builds transitive clusters, so a weak bridge cannot merge two
    // otherwise separate cells. Existing datasets retain the old path unless
    // their YAML explicitly enables this stage.
    bool finalMutualEllipsoidDuplicateFilterEnabled = false;
    int finalMutualEllipsoidDuplicateFilterMinCells = -1;
    int finalMutualEllipsoidDuplicateFilterMaxCells = -1;
    float finalMutualEllipsoidDuplicateMaxContainment = 0.90f;
    // Mutual center containment misses duplicate basins whose fitted axes point
    // in different directions. This default-off extension also inspects pairs
    // whose physical center distance is a small fraction of their equivalent
    // radius sum. The existing image peak ownership guard still decides
    // whether two real close cells must be preserved.
    bool finalMutualEllipsoidDuplicateDeepOverlapEnabled = false;
    float finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio = 0.30f;
    float finalMutualEllipsoidDuplicateOutputVoxelZScale = -1.0f;
    bool finalMutualEllipsoidDuplicateCompleteLinkEnabled = true;
    bool finalMutualEllipsoidDuplicateRequireImageFitted = true;
    // Default keeps the historical brightness-first survivor. Sparse large
    // bodies may contain a small, sharper internal basin, so opt-in profiles
    // can rank eligible duplicates by image-supported ellipsoid mass first.
    bool finalMutualEllipsoidDuplicatePreferSupportMass = false;
    bool finalMutualEllipsoidDuplicatePreserveReanchoredPairs = true;
    // A later ellipsoid pass must not delete a pair that the earlier
    // connected-body pass already separated using broad local peaks with a
    // dark image valley. This remains off by default so established datasets
    // keep their exact historical cleanup behavior.
    bool finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs = false;
    // Independently owned peaks are a reliable separation cue only after the
    // measured foreground occupancy becomes dense enough that neighboring
    // cells share a broad halo. Keep this second evidence path separate from
    // the broad contrast veto so sparse large cells do not preserve internal
    // texture peaks. Both controls remain off by default.
    bool finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs = false;
    float finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio = 0.90f;
    bool finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled = true;
    bool finalMutualEllipsoidDuplicateUnclippedContrastEnabled = false;
    // A late duplicate pair may search overlapping image neighborhoods. When
    // this default-off ownership rule is enabled, each peak must also fall
    // inside its own fitted ellipsoid before it can protect that candidate.
    // This prevents two duplicate basins from borrowing a distant third peak.
    bool finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled = false;
    // One keeps the historical exact boundary. A tiny opt-in tolerance can
    // preserve a peak displaced just outside its fitted ellipsoid by rounding
    // or noisy shape fitting without disabling ownership altogether.
    float finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance = 1.0f;
    // A duplicate basin can sit inside a broad ellipsoid and borrow two real
    // peaks from neighboring cells. This optional absolute limit requires
    // each protected candidate center to remain close to its claimed peak.
    // A negative value preserves the historical ellipsoid-only ownership.
    float finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance = -1.0f;
    float finalMutualEllipsoidDuplicateDistinctPeakMinSeparation = 8.0f;
    float finalMutualEllipsoidDuplicateDistinctPeakMinBalance = 0.20f;
    float finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio = 0.30f;
    float finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop = 0.0f;
    float finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance = 4.0f;
    // Default-off final cleanup for early sparse frames. Some C. elegans input
    // stacks contain persistent floating bright dust spots. After shape fitting
    // these artifacts can have a normal-looking radius, so this filter uses
    // relative image density and component support, not radius alone.
    bool finalLowDensityArtifactFilterEnabled = false;
    int finalLowDensityArtifactFilterMinCells = 1;
    int finalLowDensityArtifactFilterMaxCells = 90;
    float finalLowDensityArtifactMaxMeanRatio = 0.62f;
    float finalLowDensityArtifactMaxVoxelRatio = 0.92f;
    float finalLowDensityArtifactMinNearestDistance = 40.0f;
    float finalLowDensityArtifactMaxMajorRadiusRatio = -1.0f;
    float finalLowDensityArtifactMaxMinorRadiusRatio = -1.0f;
    float finalPostRefineDuplicateMergeDistance = -1.0f;
    bool finalWeakSatelliteFilterEnabled = false;
    float finalWeakSatelliteNeighborDistance = 30.0f;
    int finalWeakSatelliteMaxVoxels = 1300;
    float finalWeakSatelliteMaxTop10MinusShell = 100.0f;
    float finalWeakSatelliteMaxMinorRadius = 14.5f;
    int finalWeakSatelliteNeighborMinVoxels = 2400;
    float finalWeakSatelliteNeighborVoxelRatio = 1.25f;
    bool finalSparseIsolatedFloorFilterEnabled = false;
    int finalSparseIsolatedFloorFilterMaxCells = 16;
    float finalSparseIsolatedFloorMaxMajorRadius = 18.2f;
    float finalSparseIsolatedFloorMaxMinorRadius = 18.2f;
    float finalSparseIsolatedFloorMinNearestDistance = 45.0f;
    int finalSparseIsolatedFloorWeakSignalMinCells = -1;
    int finalSparseIsolatedFloorWeakSignalMaxCells = -1;
    float finalSparseIsolatedFloorMaxTop10MinusShell = -1.0f;

    // Default-off center anchored fine shape model. This is a new option, not a
    // replacement for the verified PCA ellipsoid fitter. When enabled it builds
    // a local 3D brightness mask around each CellLumen center and exports that
    // mask as lightweight RLE rows for review or future scoring. It must stay
    // opt-in so existing tracking runs keep the same PCA behavior.
    bool fineShapeModelEnabled = false;
    bool fineShapeModelExportCsv = false;
    float fineShapeModelRadiusScale = 1.25f;
    float fineShapeModelMinRadius = 8.0f;
    float fineShapeModelMaxRadius = 64.0f;
    float fineShapeModelThresholdQuantile = 0.55f;
    float fineShapeModelThresholdFloor = 0.08f;
    float fineShapeModelSeedSearchRadius = 10.0f;
    float fineShapeModelSeedFallbackFraction = 0.85f;
    int fineShapeModelMaxVoxelsPerCell = 200000;

    // Optional fusion path for the main Cell Universe optimizer. CellLumen is
    // used only as a raw frame center rescue source; candidates still have to
    // pass distance, size, and shell contrast gates before becoming real
    // optimizer cells.
    bool fusionEnabled = false;
    int fusionStartFrame = 0;
    int fusionEveryNFrames = 1;
    float fusionMinDistanceToExisting = 24.0f;
    int fusionMinVoxels = 1000;
    float fusionMinTop10MinusShell = 60.0f;
    int fusionMaxAddedPerFrame = 12;
    float fusionRadiusScale = 1.0f;
    float fusionBrightness = -1.0f;
    std::string fusionNamePrefix = "CellLumen_rescue";
    bool fusionRepairCloseCellsEnabled = false;
    float fusionRepairMaxDistance = 18.0f;
    float fusionRepairRadiusRatio = 0.75f;
    float fusionRepairPositionBlend = 0.20f;
    float fusionRepairRadiusBlend = 0.75f;
    // Conservative CellLumen center prior for Cell Universe. This does not add a
    // new cell and does not trust CellLumen as final ground truth. It only nudges
    // an already existing Cell Universe cell toward a nearby high-recall raw
    // intensity center before the normal optimizer starts.
    bool fusionCenterPriorEnabled = false;
    // Default-off safety switch for the one-to-one CellLumen continuation
    // assignment path. The function already exists, but keeping it behind its
    // own YAML switch avoids changing verified runs when the basic center prior
    // is enabled for local repairs.
    bool fusionGlobalLumenCenterAssignmentEnabled = false;
    float fusionCenterPriorMaxDistance = 24.0f;
    float fusionCenterPriorPositionBlend = 0.35f;
    float fusionCenterPriorRadiusBlend = 0.25f;
    // Optional sparse-frame center stabilization. Early large cells can contain
    // several bright internal peaks, so choosing only the nearest CellLumen peak
    // can keep following an already drifted Universe center. When this switch is
    // enabled, peaks that are nearest to the same parent are collapsed into one
    // image-weighted center prior. It is off by default to protect previously
    // verified dense-frame behavior.
    bool fusionCenterPriorClusterCollapseEnabled = false;
    int fusionCenterPriorClusterCollapseMaxCells = 90;
    float fusionCenterPriorClusterCollapseRadius = 45.0f;
    int fusionCenterPriorClusterCollapseMinCandidates = 2;
    float fusionCenterPriorClusterCollapseMaxDiameter = 58.0f;
    float fusionCenterPriorClusterCollapsePositionBlend = 0.75f;
    bool fusionCenterPriorClusterCollapseUseSeparateZBlend = false;
    float fusionCenterPriorClusterCollapseZBlend = 1.0f;
    bool fusionCenterPriorClusterCollapseForceReanchorEnabled = false;
    float fusionCenterPriorClusterCollapseForceReanchorMinDistance = 10.0f;
    float fusionCenterPriorClusterCollapseForceReanchorMaxDistance = 18.0f;
    int fusionCenterPriorClusterCollapseForceReanchorMinVoxels = 5000;
    float fusionCenterPriorClusterCollapseForceReanchorMinSignal = 85.0f;
    // Keep direct cluster reanchor away from the first reference-capture
    // frames unless a YAML profile explicitly opts in. f000 showed that a
    // good center reanchor can still shrink initial large-cell shape references
    // if PCA is position-locked before the first normal shape fit.
    int fusionCenterPriorClusterCollapseForceReanchorMinFrame = 0;
    float fusionCenterPriorClusterCollapseDistanceWeightScale = 20.0f;
    // Default-off consistency guard. If Cell Lumen center-prior collapse has
    // already said several centers are internal peaks inside the same parent,
    // the split-prior graph should not reuse those same centers as daughters
    // for that parent in the same frame.
    bool fusionSplitPriorRejectCollapsedCenterClusterPairs = false;
    // Default-off sparse-frame rescue for true wide splits inside a collapsed
    // center cluster. f085 showed that collapse can mark two real daughters as
    // one center when the pair is very far apart but still inside a large
    // elongated parent. Require wide separation, parent elongation, and future
    // support so the f078 close internal-peak guard stays active.
    bool fusionSplitPriorCollapsedCenterPairRescueEnabled = false;
    float fusionSplitPriorCollapsedCenterPairRescueMinSeparation = 35.0f;
    float fusionSplitPriorCollapsedCenterPairRescueMinParentShape = 2.20f;
    float fusionSplitPriorCollapsedCenterPairRescueMinParentDistanceBalance = 0.75f;
    int fusionSplitPriorCollapsedCenterPairRescueMinWindowBoth = 1;
    // Default-off asymmetric rescue for the special case where collapse kept
    // exactly two strong peaks as one parent center. In that geometry the
    // parent center can sit closer to one true daughter, so the ordinary
    // balance gate is too strict; broader collapsed clusters still use the
    // normal balance requirement.
    bool fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricRescueEnabled = false;
    float fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentShape = 2.35f;
    float fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentDistanceBalance = 0.50f;
    // Default-off strong-evidence two-member recall. f085 showed a real split
    // can be delayed when cluster collapse merges exactly two high-signal,
    // future-supported daughter peaks and the existing asymmetric rescue is
    // still too strict for moderately elongated parents. Keep this separate
    // from the broad low-shape rescue so low-shape continuation texture peaks
    // do not become selectable merely because they are bright.
    bool fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowRescueEnabled = false;
    float fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentShape = 2.00f;
    float fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSeparation = 35.0f;
    float fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentDistanceBalance = 0.35f;
    int fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinWindowBoth = 2;
    int fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinVoxels = 2600;
    float fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSignal = 120.0f;
    // Default-off recall path for a broader collapsed center cluster. When a
    // cluster contains several internal peaks, only a pair spanning the cluster
    // diameter with strong signal, enough parent balance, and future support is
    // allowed back as a split prior. This avoids changing the general
    // collapsed-cluster guard while recovering true delayed divisions.
    bool fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueEnabled = false;
    int fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMaxClusterSize = 6;
    float fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSpanFraction = 0.95f;
    float fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinParentDistanceBalance = 0.60f;
    int fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinVoxels = 3200;
    float fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSignal = 100.0f;
    // Default-off high-confidence low-shape rescue. Some real divisions after
    // close-daughter delay have low current PCA elongation because the parent
    // already looks rounded, but Cell Lumen still shows two strong, far-apart
    // peaks across consecutive future windows. Require a large separation,
    // strong two-peak signal, and two-window support instead of weakening the
    // normal parent-shape gate globally.
    bool fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeRescueEnabled = false;
    float fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentShape = 1.60f;
    float fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSeparation = 45.0f;
    float fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentDistanceBalance = 0.45f;
    int fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinWindowBoth = 2;
    int fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMaxClusterSize = 6;
    float fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSpanFraction = 0.95f;
    int fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinVoxels = 3000;
    float fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSignal = 100.0f;
    // Default-off GlobalSelect bridge for wide, clean temporal-repair pairs.
    // These pairs can be correctly ranked and future-supported but miss the
    // generic selectable path by a narrow parent-distance-balance margin.
    bool fusionSplitPriorTemporalRepairWideCleanSelectableEnabled = false;
    float fusionSplitPriorTemporalRepairWideCleanSelectableMinParentShape = 2.20f;
    float fusionSplitPriorTemporalRepairWideCleanSelectableMinSeparation = 45.0f;
    float fusionSplitPriorTemporalRepairWideCleanSelectableMinParentDistanceBalance = 0.75f;
    int fusionSplitPriorTemporalRepairWideCleanSelectableMinWindowBoth = 2;
    int fusionSplitPriorTemporalRepairWideCleanSelectableMinVoxels = 1500;
    float fusionSplitPriorTemporalRepairWideCleanSelectableMinSignal = 100.0f;
    float fusionSplitPriorTemporalRepairWideCleanSelectableMaxScore = 0.0f;
    float fusionSplitPriorTemporalRepairWideCleanSelectableSelectionBonus = 80.0f;
    // Default-off GlobalSelect bridge for asymmetric temporal-repair pairs.
    // f112 showed a real split where one daughter had medium voxel support
    // while the sibling was very strong; requiring both daughters to pass the
    // same high voxel threshold made the otherwise clean pair selectable but
    // too positive-cost to be chosen. Keep this as an opt-in scored rescue with
    // two-window support and strong signal on both centers.
    bool fusionSplitPriorTemporalRepairAsymmetricStrongSelectableEnabled = false;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentShape = 2.35f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSeparation = 45.0f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentDistanceBalance = 0.28f;
    int fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWindowBoth = 2;
    int fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinStrongVoxels = 3000;
    int fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWeakVoxels = 1500;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSignal = 120.0f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxNeighborClaimPenalty = 1e-5f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxParentPersistencePenalty = 1e-5f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxRankingSoftPenalty = 12.0f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxScore = 30.0f;
    float fusionSplitPriorTemporalRepairAsymmetricStrongSelectableSelectionBonus = 80.0f;
    // Default-off soft rescue for sparse early frames. A collapsed center pair
    // may still be a real first daughter pair when the pair is wide and both
    // candidates have strong voxel support. Keep it as a scored candidate with a
    // penalty instead of hard rejecting it; dense-frame profiles should leave
    // this off unless separately verified.
    bool fusionSplitPriorCollapsedCenterPairSoftRescueEnabled = false;
    bool fusionSplitPriorCollapsedCenterPairSoftRescueRequireParentShape = false;
    // Default-off sparse-frame option. Early first divisions can be asymmetric
    // around the previous parent center, so parent-distance balance should be a
    // scored weakness instead of a hard veto only when a YAML profile opts in.
    bool fusionSplitPriorCollapsedCenterPairSoftRescueAllowAsymmetricBalance = false;
    int fusionSplitPriorCollapsedCenterPairSoftRescueMaxCells = 40;
    float fusionSplitPriorCollapsedCenterPairSoftRescueMinSeparationFraction = 0.90f;
    int fusionSplitPriorCollapsedCenterPairSoftRescueMinVoxels = 2500;
    float fusionSplitPriorCollapsedCenterPairSoftRescueMinSignal = 70.0f;
    // Default-off sparse-frame option. Borderline Cell Lumen candidates should
    // not disappear solely because watershed assigned slightly fewer voxels on
    // a rerun; when enabled, keep a low evidence floor for noise rejection and
    // convert voxel/signal shortfalls into score penalties.
    bool fusionSplitPriorCollapsedCenterPairSoftRescueAllowWeakEvidencePenalty = false;
    // Default-off pre-GlobalSelect bridge check for collapsed-center soft
    // rescue. f033 showed that a pair can pass the soft separation/voxel rules
    // while the later 3D bridge validator sees no real saddle. When enabled,
    // and when bridge preview is active for the current sparse-density frame,
    // the soft rescue must carry at least weak slab-min valley evidence before
    // it can enter GlobalSelect.
    bool fusionSplitPriorCollapsedCenterPairSoftRescueRequireBridgePreviewWeak = false;
    // Default-off soft shape-aware penalty for collapsed soft rescue. This is
    // a pre-GlobalSelect approximation of the later Frame.cpp no-valley bridge
    // check: low-shape parents with a short collapsed pair and only borderline
    // bridge contrast are more likely to be one cell with two internal peaks
    // than two daughters. Penalize that pattern in selection instead of
    // changing the global bridge threshold.
    bool fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenaltyEnabled = false;
    float fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxParentShape = 1.90f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxSeparation = 35.0f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMinValley = 0.80f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenalty = 90.0f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakVoxelFraction = 0.75f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakSignalFraction = 0.85f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueSeparationPenaltyWeight = 1.0f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueShapePenaltyWeight = 4.0f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueBalancePenaltyWeight = 8.0f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueVoxelPenaltyWeight = 0.01f;
    float fusionSplitPriorCollapsedCenterPairSoftRescueSignalPenaltyWeight = 0.25f;
    // Default-off recall path for sparse early frames. If a parent has no
    // normal near center prior, a single strong Cell Lumen center slightly
    // farther away can be the true continuation after fast embryo motion.
    bool fusionCenterPriorFarSingleEnabled = false;
    int fusionCenterPriorFarSingleMaxCells = 90;
    float fusionCenterPriorFarSingleMinDistance = 24.0f;
    float fusionCenterPriorFarSingleMaxDistance = 34.0f;
    int fusionCenterPriorFarSingleMinVoxels = 2000;
    float fusionCenterPriorFarSingleMinSignal = 65.0f;
    float fusionCenterPriorFarSinglePositionBlend = 0.75f;
    // Default-off newborn continuation rescue. A just-split daughter can move
    // farther in z than normal single-cell motion, while its Cell Lumen blob is
    // still smaller than the mature-cell far-single threshold. This keeps that
    // exception local to very young cells so dense verified frames are not
    // affected unless a YAML profile explicitly opts in.
    bool fusionCenterPriorYoungFarSingleEnabled = false;
    int fusionCenterPriorYoungFarSingleMaxAgeFrames = 2;
    // Default-off lineage safety. The young far-single path is intended for
    // just-split daughters, not for initial root cells whose first saved frame
    // also has age zero. When enabled, only names with a real lineage parent
    // suffix, such as 1_11, may use this rescue.
    bool fusionCenterPriorYoungFarSingleRequireLineageParent = false;
    int fusionCenterPriorYoungFarSingleMaxCells = 90;
    float fusionCenterPriorYoungFarSingleMinDistance = 24.0f;
    float fusionCenterPriorYoungFarSingleMaxDistance = 38.0f;
    int fusionCenterPriorYoungFarSingleMinVoxels = 1500;
    float fusionCenterPriorYoungFarSingleMinSignal = 55.0f;
    float fusionCenterPriorYoungFarSinglePositionBlend = 1.0f;
    bool fusionCenterPriorYoungFarSinglePreferPositiveZShift = false;
    float fusionCenterPriorYoungFarSingleMinPositiveZShift = 8.0f;
    float fusionCenterPriorYoungFarSingleMinExtraZShift = 6.0f;
    bool fusionCenterPriorYoungFarSingleForceReanchorEnabled = false;
    float fusionCenterPriorYoungFarSingleForceReanchorMinPositiveZShift = 8.0f;
    // Default-off guard for young positive-z overrides. A weak high-z single
    // lumen peak should not replace an already strong, nearby collapsed cluster
    // center; f072 showed that this can move a correctly tracked newborn
    // daughter above the true nucleus/lumen position.
    bool fusionCenterPriorYoungFarSingleProtectClusterCenterEnabled = false;
    int fusionCenterPriorYoungFarSingleProtectClusterMinCandidates = 2;
    int fusionCenterPriorYoungFarSingleProtectClusterMinVoxels = 5000;
    float fusionCenterPriorYoungFarSingleProtectClusterMinSignal = 90.0f;
    float fusionCenterPriorYoungFarSingleProtectClusterMaxDistance = 20.0f;
    float fusionCenterPriorYoungFarSingleProtectClusterMinSignalAdvantage = 15.0f;
    float fusionCenterPriorYoungFarSingleProtectClusterMinVoxelRatio = 2.5f;
    // Default-off guard relaxation for cases where Cell Lumen already has a
    // credible nearby center, but the final PCA bright-density centroid needs a
    // slightly larger move than the normal previous-frame drift guard allows.
    // This does not move the cell directly; it only lets PCA keep its position
    // when image evidence supports it.
    bool fusionCenterPriorModerateAnchorPcaGuardRelaxEnabled = false;
    int fusionCenterPriorModerateAnchorPcaGuardRelaxMaxCells = 90;
    float fusionCenterPriorModerateAnchorPcaGuardRelaxMaxDistance = 16.0f;
    int fusionCenterPriorModerateAnchorPcaGuardRelaxMinVoxels = 3000;
    float fusionCenterPriorModerateAnchorPcaGuardRelaxMinSignal = 70.0f;
    float fusionCenterPriorModerateAnchorPcaGuardRelaxMinShape = 1.6f;
    // CellLumen-guided split prior for Cell Universe. When two raw-intensity
    // CellLumen centers fall near one existing parent, Cell Universe can use
    // those two centers as the only daughter candidate pair. This preserves
    // the normal split validation gates but avoids broad random directions.
    bool fusionSplitPriorEnabled = false;
    bool fusionSplitPriorForceSchedule = true;
    bool fusionSplitPriorSkipRandomSplits = true;
    bool fusionSplitPriorGuidedOnly = true;
    float fusionSplitPriorMaxParentDistance = 42.0f;
    float fusionSplitPriorParentRadiusScale = 2.8f;
    float fusionSplitPriorMinSeparation = 8.0f;
    float fusionSplitPriorMinSeparationRadiusScale = 0.55f;
    // Extra CellLumen-prior-only guard for round parents. If the parent has
    // not become elongated, two very close CellLumen peaks are more likely to
    // be one cell's internal bright structure than two biological daughters.
    // A negative scale disables this guard.
    float fusionSplitPriorRoundParentMaxShape = 1.25f;
    float fusionSplitPriorRoundParentMinSeparationRadiusScale = -1.0f;
    float fusionSplitPriorMaxSeparation = 58.0f;
    float fusionSplitPriorMaxSeparationRadiusScale = 3.4f;
    float fusionSplitPriorMaxMidpointDistance = 18.0f;
    float fusionSplitPriorMaxMidpointRadiusScale = 0.80f;
    float fusionSplitPriorMaxScore = 18.0f;
    // Split priors need higher recall than rescue-cell insertion. If these are
    // negative, the older fusionMin* rescue thresholds are reused.
    int fusionSplitPriorMinVoxels = -1;
    float fusionSplitPriorMinTop10MinusShell = -1.0f;
    // Score rescue for elongated parents. A parent that PCA already fits as a
    // long ellipsoid is biologically more likely to be entering mitosis, so a
    // CellLumen pair near that parent should not be discarded by the same
    // global score cutoff used for round mature cells.
    bool fusionSplitPriorElongatedParentRescueEnabled = false;
    float fusionSplitPriorElongatedParentMinShape = 1.55f;
    float fusionSplitPriorElongatedParentMaxScore = 42.0f;
    float fusionSplitPriorElongatedParentScoreBonus = 6.0f;
    // Elongated parents can be rescued past the normal score cutoff, but not
    // when the proposed daughter centers are clearly claimed by neighboring
    // continuing cells. A negative value disables this extra guard.
    float fusionSplitPriorElongatedParentMaxNeighborClaimPenalty = -1.0f;
    // Scoring weights for assigning two CellLumen centers to one parent. Dense
    // embryo frames can put a real daughter closer to a neighboring parent, so
    // the score must balance midpoint distance with biologically plausible
    // daughter separation instead of only choosing the nearest midpoint.
    float fusionSplitPriorMidpointWeight = 1.0f;
    float fusionSplitPriorSeparationPenaltyWeight = 0.20f;
    float fusionSplitPriorSignalBonusWeight = 0.001f;
    float fusionSplitPriorLocalDensityFeatureRadius = 45.0f;
    bool fusionSplitPriorConflictReplacementEnabled = false;
    float fusionSplitPriorConflictCloseParentRadiusScale = 0.45f;
    float fusionSplitPriorConflictMinNewSeparationRadiusScale = 1.40f;
    float fusionSplitPriorConflictMinSeparationDrop = 15.0f;
    float fusionSplitPriorConflictMinOldScoreForReplacement = 10.0f;
    bool fusionSplitPriorSuppressConflictPenaltiesForAsymmetricClose = false;
    int fusionSplitPriorMaxPriorsPerFrame = 18;
    bool fusionSplitPriorWindowEnabled = false;
    int fusionSplitPriorWindowSize = 1;
    float fusionSplitPriorWindowMatchDistance = 28.0f;
    float fusionSplitPriorWindowMatchDistancePerFrame = 4.0f;
    float fusionSplitPriorWindowDaughterSupportBonus = 4.0f;
    float fusionSplitPriorWindowMissingDaughterPenalty = 5.0f;
    float fusionSplitPriorWindowParentPersistencePenalty = 6.0f;
    float fusionSplitPriorWindowBalancedDaughterBonus = 0.0f;
    float fusionSplitPriorWindowBalancedMinParentDistanceBalance = 0.65f;
    float fusionSplitPriorCleanTwoRealWindowPairMinParentDistanceBalance = 0.75f;
    float fusionSplitPriorCleanTwoRealWindowPairMaxScore = 8.0f;
    // Default-off selector rescue. If a synthetic parent-anchor split and a
    // two-real Cell Lumen split compete for the same parent, prefer the two
    // measured centers only when the future window is clean and the geometry is
    // still plausible. This avoids a one-real anchor inventing lineage cells
    // while keeping ordinary parent-anchor rescues unchanged unless YAML opts in.
    bool fusionSplitPriorCleanTwoRealParentAnchorReplacementRescueEnabled = false;
    // Default-off pre-veto path for the same replacement rescue. Some true wide
    // daughter pairs are rejected by broad duplicate guards before the normal
    // replacement rescue can mark them selectable; keep this escape hatch narrow.
    bool fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoEnabled = false;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentShape = 2.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinSeparation = 45.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinFarParentDistance = 30.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentDistanceBalance = 0.35f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMaxMidpointDistance = 14.0f;
    int fusionSplitPriorCleanTwoRealParentAnchorReplacementMinWindowBoth = 2;
    int fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowMissing = 0;
    int fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowParentPersists = 0;
    bool fusionSplitPriorCleanTwoRealParentAnchorReplacementAllowPartialFutureWithParentPersistence = false;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMinParentDistanceBalance = 0.25f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxScore = 18.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxAnchorScoreDelta = 14.0f;
    int fusionSplitPriorCleanTwoRealParentAnchorReplacementMinVoxels = 1000;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSignal = 65.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMinNearParentDistance = 6.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSeparationRadiusScale = 1.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxMidpointDistance = 22.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorReplacementSelectionBonus = 45.0f;
    // Default-off continuation replacement path. Some true divisions keep one
    // daughter almost on the old parent center while the other daughter appears
    // as a strong separated Cell Lumen center. Treat that as a separate
    // biological pattern instead of lowering the balanced replacement gates.
    bool fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementEnabled = false;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxParentDistanceBalance = 0.25f;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxNearParentDistance = 6.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinFarParentDistance = 24.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSeparationRadiusScale = 2.2f;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxMidpointDistance = 14.0f;
    int fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinVoxels = 1800;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSignal = 120.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxScore = 20.0f;
    float fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementSelectionBonus = 45.0f;
    // Default-off Ultrack-inspired selector. CellUniverse/CellLumen still
    // generate the candidates and image costs; this selector only gives a soft
    // global-selection bonus to two-real Cell Lumen hypotheses with strong
    // temporal evidence, avoiding one-metric hard decisions.
    bool fusionSplitPriorCompositeEvidenceSelectorEnabled = false;
    int fusionSplitPriorCompositeEvidenceMinWindowBoth = 2;
    int fusionSplitPriorCompositeEvidenceMaxWindowMissing = 0;
    int fusionSplitPriorCompositeEvidenceMaxWindowParentPersists = 0;
    int fusionSplitPriorCompositeEvidenceMinWeakVoxels = 1500;
    int fusionSplitPriorCompositeEvidenceMinStrongVoxels = 2000;
    float fusionSplitPriorCompositeEvidenceMinWeakSignal = 90.0f;
    float fusionSplitPriorCompositeEvidenceMinStrongSignal = 120.0f;
    float fusionSplitPriorCompositeEvidenceMinSeparationRadiusScale = 1.4f;
    float fusionSplitPriorCompositeEvidenceMaxMidpointDistance = 16.0f;
    float fusionSplitPriorCompositeEvidenceMaxRankingSoftPenalty = 12.0f;
    float fusionSplitPriorCompositeEvidenceMaxNeighborPenalty = 1e-5f;
    float fusionSplitPriorCompositeEvidenceMaxParentPersistencePenalty = 1e-5f;
    float fusionSplitPriorCompositeEvidenceMaxContinuationPenalty = 1e-5f;
    float fusionSplitPriorCompositeEvidenceMaxScore = 30.0f;
    float fusionSplitPriorCompositeEvidenceSelectionBonus = 45.0f;
    // Default-off safety for the composite selector. The selector is meant to
    // be a soft multi-evidence path, not a bypass around existing duplicate
    // protections for z-column texture pairs and low-shape ambiguous parents.
    bool fusionSplitPriorCompositeEvidenceRespectDuplicateGuardsEnabled = false;
    // Default-off Ultrack-inspired ownership competition. A strong one-real
    // parent-anchor continuation is treated as a soft claim on that CellLumen
    // candidate, so another parent must pay a penalty before stealing it for a
    // split. This keeps continuation/repair hypotheses in the same global
    // competition as split hypotheses instead of resolving them after the fact.
    bool fusionSplitPriorParentAnchorOwnershipProtectionEnabled = false;
    int fusionSplitPriorParentAnchorOwnershipMinWindowBoth = 2;
    int fusionSplitPriorParentAnchorOwnershipMaxWindowMissing = 0;
    int fusionSplitPriorParentAnchorOwnershipMaxWindowParentPersists = 0;
    int fusionSplitPriorParentAnchorOwnershipMinVoxels = 1000;
    float fusionSplitPriorParentAnchorOwnershipMinSignal = 80.0f;
    float fusionSplitPriorParentAnchorOwnershipMaxScore = 20.0f;
    float fusionSplitPriorParentAnchorOwnershipPenalty = 80.0f;
    // Default-off duplicate guard for partial future-window replacement pairs:
    // if the parent still persists in the future window and the two measured
    // centers form a compact, nearly zero-score pair, prefer continuation until
    // the daughter evidence is clean in later frames.
    bool fusionSplitPriorRejectPartialParentPersistCompactDuplicate = false;
    int fusionSplitPriorPartialParentPersistCompactMinWindowBoth = 1;
    int fusionSplitPriorPartialParentPersistCompactMaxWindowMissing = 1;
    int fusionSplitPriorPartialParentPersistCompactMinWindowParentPersists = 1;
    float fusionSplitPriorPartialParentPersistCompactMaxSeparation = 20.0f;
    float fusionSplitPriorPartialParentPersistCompactMinParentDistanceBalance = 0.75f;
    float fusionSplitPriorPartialParentPersistCompactMaxParentShape = 2.10f;
    float fusionSplitPriorPartialParentPersistCompactMaxScore = 2.0f;
    float fusionSplitPriorWindowBackedConflictSelectionBonus = 0.0f;
    float fusionSplitPriorWindowBalancedMinNearParentRadiusScale = 0.60f;
    float fusionSplitPriorWindowHighConfidenceMaxOverlapCostFraction = -1.0f;
    bool fusionSplitPriorRankingSoftGateEnabled = false;
    float fusionSplitPriorRankingSoftSeparationPenalty = 12.0f;
    float fusionSplitPriorRankingSoftMidpointPenalty = 10.0f;
    float fusionSplitPriorRankingSoftScorePenalty = 1.0f;
    float fusionSplitPriorRankingSoftNeighborPenalty = 1.0f;
    float fusionSplitPriorGlobalSelectMaxCost = 0.0f;
    // Default-off rescue for very early embryo frames where true daughters can
    // move far while CellLumen still sees a residual parent-like bright spot.
    bool fusionSplitPriorEarlyLargeSeparationRescueEnabled = false;
    bool fusionSplitPriorEarlyLargeSeparationRescueFirstFrameOnly = true;
    int fusionSplitPriorEarlyLargeSeparationRescueMaxFrame = -1;
    float fusionSplitPriorEarlyLargeSeparationMinSeparation = 44.0f;
    float fusionSplitPriorEarlyLargeSeparationMinLateralSeparation = 0.0f;
    float fusionSplitPriorEarlyLargeSeparationMinParentDistanceBalance = 0.25f;
    float fusionSplitPriorEarlyLargeSeparationMinParentShape = 1.0f;
    float fusionSplitPriorEarlyLargeSeparationMaxScore = 90.0f;
    // Default-off soft selector for sparse early true daughter pairs. The
    // geometry stays constrained, but a slightly higher local score should be a
    // weaker hypothesis in global selection rather than a hard rejection.
    bool fusionSplitPriorEarlyLargeSeparationSoftScoreSelectionEnabled = false;
    float fusionSplitPriorEarlyLargeSeparationSoftMaxScore = 90.0f;
    float fusionSplitPriorEarlyLargeSeparationSelectionBonus = 0.0f;
    int fusionSplitPriorEarlyLargeSeparationMinWindowBoth = 1;
    int fusionSplitPriorEarlyLargeSeparationMaxWindowMissing = 1;
    int fusionSplitPriorEarlyLargeSeparationMaxWindowParentPersists = 1;
    int fusionSplitPriorEarlyLargeSeparationStrictBalanceAfterFrame = -1;
    float fusionSplitPriorEarlyLargeSeparationMaxParentDistanceBalanceAfterFrame = 1.0f;
    // Default-off assignment rescue for early long-distance daughter pairs.
    // Some real early daughters are just outside the ordinary parent catch
    // radius, so they never reach the split graph even though the final pair
    // geometry is valid. This only lets strong CellLumen centers enter the
    // graph; the normal global selection and split validation still decide.
    bool fusionSplitPriorEarlyLargeSeparationAssignBeyondCatchEnabled = false;
    float fusionSplitPriorEarlyLargeSeparationAssignMaxParentDistance = 58.0f;
    int fusionSplitPriorEarlyLargeSeparationAssignMinVoxels = 1500;
    float fusionSplitPriorEarlyLargeSeparationAssignMinSignal = 80.0f;
    // Default-off rescue for checkpoint or short-window reruns where no future
    // CellLumen window is available yet. This is evidence-based, not frame-count
    // or candidate-count based: the current frame must already contain strong
    // daughter geometry and no continuation/persistence conflicts.
    bool fusionSplitPriorCurrentFrameNoWindowRescueEnabled = false;
    int fusionSplitPriorCurrentFrameNoWindowRescueMaxFrame = -1;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparation = 31.0f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparationRadiusScale = 2.0f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinLateralSeparation = 17.5f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentShape = 1.5f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentDistanceBalance = 0.35f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMaxParentDistanceBalance = 0.60f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMaxMidpointDistance = 14.0f;
    int fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakVoxels = 1000;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakSignal = 45.0f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMinStrongSignal = 85.0f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealMaxScore = 12.0f;
    float fusionSplitPriorCurrentFrameNoWindowTwoRealSelectionBonus = 40.0f;
    bool fusionSplitPriorCurrentFrameNoWindowParentAnchorEnabled = false;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMinParentShape = 1.85f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMinLateralSeparation = 17.5f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMinSeparationRadiusScale = 1.0f;
    int fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealVoxels = 2500;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealSignal = 60.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxZDominance = 0.55f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxMidpointDistance = 14.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxScore = 10.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorSelectionBonus = 40.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxTotalWorsening = 0.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxImageWorsening = 0.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxBridgeValleyRatio = 1.0f;
    float fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxSoftPenaltyFraction = 0.0f;
    // Default off. One-real parent-anchor splits have no second observed daughter
    // center, so they are much riskier than two-real CellLumen split priors. When
    // enabled, the same pre-GlobalSelect 3D saddle preview used for close
    // daughters must be strong before this no-window rescue can compete.
    bool fusionSplitPriorCurrentFrameNoWindowParentAnchorRequireBridgePreviewStrong = false;
    // Default-off pre-GlobalSelect rescue for very close early daughters. This
    // does not accept a split by itself; it only lets a clean, future-supported
    // two-real CellLumen pair survive the duplicate/internal-peak vetoes so the
    // later split bridge and cost gates can judge it.
    bool fusionSplitPriorEarlyCloseDaughterTemporalSelectableEnabled = false;
    // Default off. f019 showed that the temporal close-daughter shortcut can
    // select an internal two-peak cell when the 3D saddle preview is flat. When
    // enabled, this rescue must carry at least weak pre-GlobalSelect bridge
    // evidence in the frames where bridge preview is active.
    bool fusionSplitPriorEarlyCloseDaughterTemporalRequireBridgePreviewWeak = false;
    int fusionSplitPriorEarlyCloseDaughterTemporalMaxFrame = -1;
    int fusionSplitPriorEarlyCloseDaughterTemporalMaxCells = 48;
    float fusionSplitPriorEarlyCloseDaughterTemporalMinSeparation = 14.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxSeparation = 32.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMinLateralSeparation = 12.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxZDominance = 0.80f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxMidpointDistance = 32.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMinParentShape = 1.50f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMinParentDistanceBalance = 0.35f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxParentDistanceBalance = 0.95f;
    int fusionSplitPriorEarlyCloseDaughterTemporalMinWindowBoth = 2;
    int fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowMissing = 0;
    int fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowParentPersists = 0;
    int fusionSplitPriorEarlyCloseDaughterTemporalMinWeakVoxels = 750;
    int fusionSplitPriorEarlyCloseDaughterTemporalMinStrongVoxels = 3000;
    float fusionSplitPriorEarlyCloseDaughterTemporalMinWeakSignal = 60.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMinStrongSignal = 65.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxNeighborClaimPenalty = 1e-5f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxContinuationClaimPenalty = 1e-5f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxParentPersistencePenalty = 1e-5f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxRankingSoftPenalty = 45.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalMaxScore = 40.0f;
    float fusionSplitPriorEarlyCloseDaughterTemporalSelectionBonus = 55.0f;
    // Default-off bridge preview for split-prior selection. The final Frame.cpp
    // bridge gate still decides acceptance; this only exposes the same 3D slab
    // valley evidence before GlobalSelect so plausible close daughters are not
    // discarded as collapsed internal peaks before the final validator can run.
    bool fusionSplitPriorBridgePreviewEnabled = false;
    int fusionSplitPriorBridgePreviewMaxFrame = -1;
    int fusionSplitPriorBridgePreviewMaxCells = 48;
    float fusionSplitPriorBridgePreviewCrossRadius = 6.0f;
    int fusionSplitPriorBridgePreviewMinVoxelsPerSlab = 3;
    float fusionSplitPriorBridgePreviewStrongMaxValleyRatio = 0.85f;
    float fusionSplitPriorBridgePreviewWeakMaxValleyRatio = 0.90f;
    float fusionSplitPriorBridgePreviewMinEdgeBrightness = 0.02f;
    float fusionSplitPriorBridgePreviewCollapsedPairSelectionBonus = 28.0f;
    float fusionSplitPriorBridgePreviewSelectionBonus = 35.0f;
    // Default-off timing guard for bridge-preview-only selection. A strong
    // current-frame saddle should rescue close daughters that lack future
    // window evidence, but if the future window already supports daughters it
    // may be a one-frame-early split. Let the temporal paths score those cases
    // instead of letting bridge preview alone make them selectable.
    bool fusionSplitPriorBridgePreviewSelectableRequireNoWindowSupport = false;
    // Default-off temporal consistency guard for bridge-preview rescue. A
    // strong 3D saddle can still be an early internal double peak when the
    // future window says the parent persists and one daughter is missing.
    bool fusionSplitPriorBridgePreviewRejectParentPersistingPartialWindow = false;
    // Default-off, frame-agnostic temporal repair path. This promotes a split
    // only when future CellLumen centers keep supporting two daughters while
    // the old parent center does not persist. It replaces frame-number based
    // early rescue tuning for long-window validation runs.
    bool fusionSplitPriorTemporalRepairEnabled = false;
    int fusionSplitPriorTemporalRepairMinWindowBoth = 2;
    int fusionSplitPriorTemporalRepairMaxWindowMissing = 0;
    int fusionSplitPriorTemporalRepairMaxWindowParentPersists = 0;
    float fusionSplitPriorTemporalRepairMinSeparation = 0.0f;
    float fusionSplitPriorTemporalRepairMinSeparationRadiusScale = 1.45f;
    float fusionSplitPriorTemporalRepairMaxParentDistance = 0.0f;
    float fusionSplitPriorTemporalRepairParentRadiusScale = 0.0f;
    float fusionSplitPriorTemporalRepairMaxCandidateSeparation = -1.0f;
    float fusionSplitPriorTemporalRepairMaxCandidateSeparationRadiusScale = 4.8f;
    float fusionSplitPriorTemporalRepairMinParentDistanceBalance = 0.30f;
    float fusionSplitPriorTemporalRepairMinNearParentDistance = 6.0f;
    float fusionSplitPriorTemporalRepairMaxScore = 90.0f;
    float fusionSplitPriorTemporalRepairSelectionBonus = 95.0f;
    float fusionSplitPriorTemporalRepairMaxNeighborClaimPenalty = 1e-5f;
    float fusionSplitPriorTemporalRepairMaxContinuationClaimSoftPenalty = 1e-5f;
    bool fusionSplitPriorTemporalRepairRejectClaimBlockers = true;
    int fusionSplitPriorTemporalRepairStrongMinVoxels = 1500;
    float fusionSplitPriorTemporalRepairStrongMinSignal = 120.0f;
    // Default-off rescue for ordinary temporal repair pairs with two strong
    // current CellLumen centers. This is separate from the temporal-catch path:
    // f109 showed a true wide split already inside the normal repair radius,
    // but the ranking soft penalty was high enough that only one daughter was
    // used as a continuation center. Older profiles keep this disabled.
    bool fusionSplitPriorTemporalRepairStrongHighPenaltyRescueEnabled = false;
    int fusionSplitPriorTemporalRepairStrongHighPenaltyMinVoxels = 2500;
    float fusionSplitPriorTemporalRepairStrongHighPenaltyMinSignal = 85.0f;
    float fusionSplitPriorTemporalRepairStrongHighPenaltyMinParentShape = 2.0f;
    float fusionSplitPriorTemporalRepairStrongHighPenaltyMaxRankingSoftPenalty = 12.0f;
    // Default-off targeted relaxation for wide temporal-catch pairs. Some true
    // early daughters sit outside the normal parent catch radius and one center
    // can be slightly below the generic strong-signal threshold. Keep this
    // separate from ordinary temporal repair so older profiles stay conservative.
    bool fusionSplitPriorTemporalRepairCatchStrongEvidenceEnabled = false;
    int fusionSplitPriorTemporalRepairCatchStrongMinVoxels = 2500;
    float fusionSplitPriorTemporalRepairCatchStrongMinSignal = 85.0f;
    float fusionSplitPriorTemporalRepairCatchStrongMinParentShape = 2.0f;
    float fusionSplitPriorTemporalRepairCatchStrongMaxRankingSoftPenalty = 120.0f;
    // Default 0. This gives an opt-in score correction for strong two-real
    // temporal-catch pairs that would otherwise lose to a synthetic parent
    // anchor only because one true daughter is far from the old parent center.
    float fusionSplitPriorTemporalRepairCatchStrongScoreBonus = 0.0f;
    // Default-off diagnostic log. It explains why a current-frame CellLumen
    // center that entered through the temporal catch radius still failed to
    // become a ranked split pair.
    bool fusionSplitPriorDebugTemporalCatchPairRejectsEnabled = false;
    // Default-off rescue for sparse-frame wide lateral daughters with only
    // partial future-window support. This is intentionally separate from
    // temporal repair because it lets one parent persistence or one missing
    // future vote through only when the current CellLumen centers, parent
    // shape, midpoint, and lateral geometry all strongly agree on a split.
    bool fusionSplitPriorPartialWindowWideLateralRescueEnabled = false;
    int fusionSplitPriorPartialWindowWideLateralMinWindowBoth = 1;
    int fusionSplitPriorPartialWindowWideLateralMaxWindowMissing = 1;
    int fusionSplitPriorPartialWindowWideLateralMaxParentPersists = 1;
    float fusionSplitPriorPartialWindowWideLateralMinParentShape = 2.6f;
    float fusionSplitPriorPartialWindowWideLateralMinSeparation = 44.0f;
    float fusionSplitPriorPartialWindowWideLateralMinLateralSeparation = 40.0f;
    float fusionSplitPriorPartialWindowWideLateralMaxZDominance = 0.65f;
    float fusionSplitPriorPartialWindowWideLateralMaxMidpointDistance = 10.0f;
    float fusionSplitPriorPartialWindowWideLateralMinParentDistanceBalance = 0.75f;
    int fusionSplitPriorPartialWindowWideLateralMinVoxels = 3000;
    float fusionSplitPriorPartialWindowWideLateralMinSignal = 90.0f;
    float fusionSplitPriorPartialWindowWideLateralMaxScore = 15.0f;
    float fusionSplitPriorPartialWindowWideLateralMaxRankingSoftPenalty = 140.0f;
    float fusionSplitPriorPartialWindowWideLateralMaxNeighborClaimPenalty = 5.0f;
    float fusionSplitPriorPartialWindowWideLateralMaxContinuationClaimPenalty = 5.0f;
    float fusionSplitPriorPartialWindowWideLateralSelectionBonus = 75.0f;
    // Default-off late dense rescue. In crowded late frames a real division can
    // have two strong CellLumen daughter centers whose separation is slightly
    // above the parent-radius scaled cap because the old parent fit stayed round
    // or small. This only lets such two-real pairs enter the graph; normal global
    // selection and split validation still decide whether the split is accepted.
    bool fusionSplitPriorLateWideTwoRealPairRescueEnabled = false;
    int fusionSplitPriorLateWideTwoRealPairMinLiveCells = 300;
    int fusionSplitPriorLateWideTwoRealPairMinWindowBoth = 1;
    int fusionSplitPriorLateWideTwoRealPairMaxWindowMissing = 1;
    int fusionSplitPriorLateWideTwoRealPairMaxWindowParentPersists = 1;
    float fusionSplitPriorLateWideTwoRealPairMaxSeparation = 64.0f;
    float fusionSplitPriorLateWideTwoRealPairMaxSeparationRadiusScale = 4.2f;
    float fusionSplitPriorLateWideTwoRealPairMinLateralSeparation = 42.0f;
    float fusionSplitPriorLateWideTwoRealPairMaxZDominance = 0.35f;
    float fusionSplitPriorLateWideTwoRealPairMaxMidpointDistance = 12.0f;
    float fusionSplitPriorLateWideTwoRealPairMinParentDistanceBalance = 0.70f;
    float fusionSplitPriorLateWideTwoRealPairMinParentShape = 1.0f;
    int fusionSplitPriorLateWideTwoRealPairMinVoxels = 1800;
    float fusionSplitPriorLateWideTwoRealPairMinSignal = 120.0f;
    float fusionSplitPriorLateWideTwoRealPairSeparationPenaltyWeight = 0.35f;
    float fusionSplitPriorLateWideTwoRealPairSelectionBonus = 35.0f;
    // Default-off rescue for a very specific z-stack replacement case. A clean
    // future-window pair can choose the lower, weaker peak in the same z column;
    // this lets a partial-window pair replace that weaker peak only when it
    // shares the strong daughter, has much better voxel support, and is clearly
    // separated in z.
    bool fusionSplitPriorPartialWindowZReplacementRescueEnabled = false;
    float fusionSplitPriorPartialWindowZReplacementMinParentShape = 2.0f;
    float fusionSplitPriorPartialWindowZReplacementMinSeparation = 44.0f;
    float fusionSplitPriorPartialWindowZReplacementMinLateralSeparation = 40.0f;
    float fusionSplitPriorPartialWindowZReplacementMaxZDominance = 0.65f;
    float fusionSplitPriorPartialWindowZReplacementMaxMidpointDistance = 12.0f;
    float fusionSplitPriorPartialWindowZReplacementMinParentDistanceBalance = 0.50f;
    int fusionSplitPriorPartialWindowZReplacementMinVoxels = 3000;
    float fusionSplitPriorPartialWindowZReplacementMinSignal = 70.0f;
    float fusionSplitPriorPartialWindowZReplacementMaxScore = 15.0f;
    float fusionSplitPriorPartialWindowZReplacementMinZSeparation = 6.0f;
    float fusionSplitPriorPartialWindowZReplacementMinVoxelRatio = 1.45f;
    float fusionSplitPriorPartialWindowZReplacementSelectionBonus = 75.0f;
    // Default-off sparse-frame split guards. Early large cells can keep stable
    // internal bright texture peaks for several frames, so future-window
    // support alone is not enough evidence for one-real parent-anchor splits
    // or very tight two-real pairs.
    bool fusionSplitPriorRejectWeakParentAnchoredOneRealEnabled = false;
    int fusionSplitPriorWeakParentAnchoredOneRealMinVoxels = 2500;
    float fusionSplitPriorWeakParentAnchoredOneRealMinSignal = 85.0f;
    float fusionSplitPriorWeakParentAnchoredOneRealMinSeparationRadiusScale = 1.20f;
    float fusionSplitPriorWeakParentAnchoredOneRealMaxZDominance = 0.94f;
    float fusionSplitPriorWeakParentAnchoredOneRealMinLateralSeparation = 6.0f;
    // Default-off bypass for true partial parent-anchor splits. f018 showed a
    // real current-frame Cell Lumen daughter with slightly weak signal, but it
    // was laterally separated from the parent anchor with low z dominance and
    // partial future support. Keep the broad weak-anchor guard, but let this
    // narrow geometry pattern reach the global selector.
    bool fusionSplitPriorWeakParentAnchoredPartialBypassEnabled = false;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMinParentShape = 2.0f;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMaxScore = 8.0f;
    int fusionSplitPriorWeakParentAnchoredPartialBypassMinRealVoxels = 3000;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMinRealSignal = 75.0f;
    int fusionSplitPriorWeakParentAnchoredPartialBypassMinWindowBoth = 1;
    int fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowMissing = 1;
    int fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowParentPersists = 0;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMinSeparationRadiusScale = 1.30f;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMinLateralSeparation = 18.0f;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMaxZDominance = 0.30f;
    float fusionSplitPriorWeakParentAnchoredPartialBypassMaxMidpointDistance = 12.0f;
    // Default-off bypass for clean negative-cost one-real parent-anchor splits.
    // This is narrower than the partial-window bypass above: both lookahead
    // frames must support the split and the current real Cell Lumen seed must
    // be strong. It exists to prevent a true split from being converted into a
    // continuation reanchor when the parent elongation is just below a hard
    // profile threshold.
    bool fusionSplitPriorWeakParentAnchoredNegativeWindowBypassEnabled = false;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinParentShape = 1.90f;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxScore = 0.0f;
    int fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealVoxels = 3000;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealSignal = 120.0f;
    int fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinWindowBoth = 2;
    int fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowMissing = 0;
    int fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowParentPersists = 0;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinSeparationRadiusScale = 1.75f;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinFarDistance = 24.0f;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinLateralSeparation = 22.0f;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxZDominance = 0.35f;
    float fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxMidpointDistance = 16.0f;
    bool fusionSplitPriorRejectTightCleanWindowInternalPairEnabled = false;
    float fusionSplitPriorTightCleanWindowInternalMinSeparationRadiusScale = 1.30f;
    float fusionSplitPriorTightCleanWindowInternalMinMidpointRadiusScale = 0.45f;
    float fusionSplitPriorTightCleanWindowInternalMaxBalancedBonus = 1e-5f;
    float fusionSplitPriorTightCleanWindowInternalMaxNeighborClaimPenalty = 1e-5f;
    bool fusionSplitPriorRejectWeakBalancedCleanWindowPairEnabled = false;
    float fusionSplitPriorWeakBalancedCleanWindowMinBonus = 1.0f;
    int fusionSplitPriorWeakBalancedCleanWindowMinVoxels = 2500;
    float fusionSplitPriorWeakBalancedCleanWindowMinSignal = 85.0f;
    // Default-off bypass for the weak balanced-window guard. f060 showed a
    // true split where one Cell Lumen daughter had low voxel count but the
    // pair was wide, future-supported, high-signal, and geometrically clean.
    bool fusionSplitPriorCleanTwoRealWeakBalancedBypassEnabled = false;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxParentShape = 1.90f;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSeparation = 50.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxMidpointDistance = 12.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMinParentDistanceBalance = 0.62f;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSignal = 120.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxScore = 12.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxRawScore = 0.0f;
    // Default-off f011 rescue. A true early split can have one dimmer Cell
    // Lumen daughter, but still be much safer than f058 texture pairs when it
    // has negative cost, strong future support, large separation, a centered
    // midpoint, and balanced parent distances.
    bool fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryBypassEnabled = false;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxParentShape = 1.70f;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinSeparation = 55.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxMidpointDistance = 8.5f;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinParentDistanceBalance = 0.90f;
    int fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinVoxels = 2500;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinWeakSignal = 58.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinStrongSignal = 100.0f;
    float fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxScore = 0.0f;
    float fusionSplitPriorTemporalRepairStrongMaxNeighborClaimPenalty = 25.0f;
    float fusionSplitPriorTemporalRepairStrongMinParentDistanceBalance = 0.25f;
    float fusionSplitPriorTemporalRepairStrongAsymmetryBalance = 0.55f;
    int fusionSplitPriorTemporalRepairMinParentAgeFrames = 0;
    int fusionSplitPriorMinParentAgeFrames = 0;
    // Default false keeps resume runs treating loaded cells as already mature.
    // Early full runs from initial.csv can enable this so parent-age split
    // protection starts at firstFrame instead of being bypassed by the legacy
    // "old initial cell" marker.
    bool fusionSplitPriorTreatInitialCellsAsNew = false;
    float fusionSplitPriorParentAnchorMinShape = 1.45f;
    // Default-off continuation center repair. Unlike the older global lumen
    // assignment, this only moves an existing cell to a current CellLumen
    // center when a future window keeps supporting the new center and stops
    // supporting the old position.
    bool fusionTemporalCenterRepairEnabled = false;
    float fusionTemporalCenterRepairMinDistance = 24.0f;
    float fusionTemporalCenterRepairMaxDistance = 48.0f;
    int fusionTemporalCenterRepairMinWindowSupport = 2;
    int fusionTemporalCenterRepairMaxOldWindowSupport = 0;
    float fusionTemporalCenterRepairMinWindowDistanceGain = 6.0f;
    float fusionTemporalCenterRepairClaimMargin = 4.0f;
    int fusionTemporalCenterRepairMinCellAgeFrames = 2;
    int fusionTemporalCenterRepairOldSupportedMinVoxels = -1;
    float fusionTemporalCenterRepairOldSupportedMinSignal = -1.0f;
    bool fusionTemporalCenterRepairParentAnchorReanchorEnabled = false;
    float fusionTemporalCenterRepairParentAnchorReanchorMinShape = 2.0f;
    float fusionTemporalCenterRepairParentAnchorReanchorMinDistance = 12.0f;
    // Default-off protection for z-stack cases where a parent-anchor reanchor
    // would move a cell away from a current-frame Cell Lumen center that is
    // already future-supported. This avoids turning two nearby z-separated
    // tracks into one moved continuation.
    bool fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackEnabled = false;
    float fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMinZDominance = 0.85f;
    float fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMaxLateralMove = 8.0f;
    // Default-off middle-density exception for one-real parent-anchor priors
    // whose parent shape is not elongated enough for the generic rule, but
    // whose real Cell Lumen center is strong, future-supported, and clean.
    bool fusionTemporalCenterRepairParentAnchorStrongLowShapeReanchorEnabled = false;
    float fusionTemporalCenterRepairParentAnchorStrongLowShapeMinShape = 1.35f;
    int fusionTemporalCenterRepairParentAnchorStrongLowShapeMinVoxels = 5000;
    float fusionTemporalCenterRepairParentAnchorStrongLowShapeMinSignal = 110.0f;
    int fusionTemporalCenterRepairParentAnchorStrongLowShapeMinWindowBoth = 2;
    int fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowMissing = 0;
    int fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowParentPersists = 0;
    float fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxScore = 2.0f;
    // Default-off Ultrack-inspired temporal anchor. A Cell Lumen center can be
    // produced as an unsafe same-parent split prior, while the correct action is
    // simply to continue the existing track to that center. Score this as
    // multi-frame continuation evidence before PCA, instead of only relaxing PCA
    // and hoping the shape fit drifts in the right direction.
    bool fusionTemporalCenterRepairSplitPriorTemporalAnchorEnabled = false;
    int fusionTemporalCenterRepairSplitPriorTemporalAnchorMinWindowBoth = 2;
    int fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowMissing = 0;
    int fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowParentPersists = 0;
    int fusionTemporalCenterRepairSplitPriorTemporalAnchorMinVoxels = 1500;
    float fusionTemporalCenterRepairSplitPriorTemporalAnchorMinSignal = 120.0f;
    float fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxScore = 5.0f;
    float fusionTemporalCenterRepairSplitPriorTemporalAnchorScoreBonus = 18.0f;
    // Default-off repair for early daughter continuations that Cell Lumen
    // reports as a one-real-candidate split proposal. Rejected split proposals
    // are not always stored for later repair, so this also allows the nearest
    // current-frame Cell Lumen support to reanchor the same track when future
    // frames support the new center and the old center stops persisting.
    bool fusionTemporalCenterRepairSameParentSplitReanchorEnabled = false;
    float fusionTemporalCenterRepairSameParentSplitMinDistance = 12.0f;
    int fusionTemporalCenterRepairSameParentSplitMinVoxels = 1000;
    float fusionTemporalCenterRepairSameParentSplitMinSignal = 60.0f;
    int fusionTemporalCenterRepairSameParentSplitMinWindowSupport = 2;
    bool fusionTemporalCenterRepairSameParentRequireSupportGainWhenOldSupported = false;
    // Default-off rescue for a weak same-parent split candidate that should be
    // used as continuation evidence. This is narrower than lowering the normal
    // repair thresholds because it requires the candidate to come from this
    // parent's own split graph and still pass future support checks.
    bool fusionTemporalCenterRepairWeakSameParentContinuationEnabled = false;
    int fusionTemporalCenterRepairWeakSameParentContinuationMinVoxels = 1800;
    float fusionTemporalCenterRepairWeakSameParentContinuationMinSignal = 80.0f;
    int fusionTemporalCenterRepairWeakSameParentContinuationMinWindowSupport = 1;
    float fusionTemporalCenterRepairWeakSameParentContinuationMaxMove = 36.0f;
    // Default-off edge rescue for newly split daughters: when the old center's
    // "current-frame support" is itself this lineage's weak same-parent
    // continuation candidate and sits right at the temporal-repair min-move
    // boundary, treat that support as stale instead of blocking reanchor.
    bool fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportBypassEnabled = false;
    float fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportMargin = 1.0f;
    // Default-off rescue for one-real same-parent split priors: if the current
    // frame "old support" is exactly the same weak continuation center, that
    // support is the intended reanchor target rather than evidence to keep the
    // stale old position.
    bool fusionTemporalCenterRepairWeakSameParentContinuationOwnSupportBypassEnabled = false;
    // Default-off guard for old-supported weak own-support repairs. If the old
    // center already has the same future-window support and the candidate only
    // moves a weak center downward in Z without support gain, keep the old
    // center so a marginal continuation does not drift into an internal texture
    // peak and fail one frame later.
    bool fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardGuardEnabled = false;
    float fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMinZShift = 6.0f;
    float fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMaxSignal = 95.0f;
    // Default-off safeguard for f089-like cases: a selected split prior can
    // reserve the right Cell Lumen center, then get rejected by split gates.
    // If the reserved same-parent center is much closer to future evidence
    // than the old position, center repair may still use it as continuation.
    bool fusionTemporalCenterRepairSameParentCloserFutureOverrideEnabled = false;
    float fusionTemporalCenterRepairSameParentCloserFutureOverrideMinGain = 6.0f;
    // Default-off sibling ownership override. Middle-density clean runs showed
    // sibling daughters can both remain near one Cell Lumen center while the
    // other true center is left unused. When enabled, the current-frame support
    // at the old position is treated as unsafe if it is closer to the sibling,
    // allowing a strong future-supported center to reanchor this cell instead.
    bool fusionTemporalCenterRepairSiblingClaimOverrideEnabled = false;
    // Default-off late dense sibling repair. When Cell Lumen detects only one
    // strong center between two very close newborn sibling daughters, the
    // closer sibling can wrongly consume the shared center and leave the other
    // sibling stale. This opt-in path reserves the shared center for the stale
    // sibling and lets temporal repair move it only when the geometry and
    // future support are strong.
    bool fusionTemporalCenterRepairSiblingSharedCenterReanchorEnabled = false;
    int fusionTemporalCenterRepairSiblingSharedCenterMinLiveCells = 300;
    int fusionTemporalCenterRepairSiblingSharedCenterMaxAgeFrames = 3;
    float fusionTemporalCenterRepairSiblingSharedCenterMaxCloserDistance = 14.0f;
    float fusionTemporalCenterRepairSiblingSharedCenterMinFarDistance = 24.0f;
    float fusionTemporalCenterRepairSiblingSharedCenterMaxFarDistance = 42.0f;
    float fusionTemporalCenterRepairSiblingSharedCenterMinSiblingSeparation = 30.0f;
    float fusionTemporalCenterRepairSiblingSharedCenterMaxBetweenSlack = 8.0f;
    int fusionTemporalCenterRepairSiblingSharedCenterMinVoxels = 1800;
    float fusionTemporalCenterRepairSiblingSharedCenterMinSignal = 120.0f;
    float fusionTemporalCenterRepairSiblingSharedCenterScoreBonus = 24.0f;
    // Default-off dense-frame repair for centers already marked by the split
    // prior as belonging to a stale future-supported continuation. The split
    // prior protection only prevents another parent from stealing the center;
    // this option lets the protected owner use that same evidence as a
    // continuation reanchor in temporal center repair.
    bool fusionTemporalCenterRepairProtectedFutureOwnerReanchorEnabled = false;
    // Default-off split rejection compensation. A rejected Cell Lumen split
    // can reserve the exact center that should still be used as the parent's
    // continuation. When enabled, the rejected parent first tries that same
    // strong Cell Lumen center before falling back to random compensation.
    bool fusionSplitRejectCompensateWithSameParentCenterEnabled = false;
    float fusionSplitRejectCompensateWithSameParentCenterMinDistance = 12.0f;
    float fusionSplitRejectCompensateWithSameParentCenterMaxDistance = 48.0f;
    int fusionSplitRejectCompensateWithSameParentCenterMinVoxels = 1000;
    float fusionSplitRejectCompensateWithSameParentCenterMinSignal = 60.0f;
    float fusionSplitRejectCompensateWithSameParentCenterBlend = 1.0f;
    bool fusionSplitPriorContinuationClaimGuardEnabled = false;
    float fusionSplitPriorContinuationClaimRadiusScale = 1.15f;
    float fusionSplitPriorContinuationClaimTieMargin = 4.0f;
    float fusionSplitPriorContinuationClaimCloseParentRadiusScale = 0.60f;
    float fusionSplitPriorContinuationClaimCloseParentPenalty = 0.0f;
    // Default-off dense-frame ownership guard. Some late cells can be stale in
    // the current frame but still have strong future-window evidence. This marks
    // their far CellLumen center as protected before split selection, so another
    // parent cannot turn that continuation center into a fake daughter cheaply.
    bool fusionSplitPriorProtectFutureContinuationCandidateEnabled = false;
    float fusionSplitPriorProtectFutureContinuationMinDistance = 24.0f;
    float fusionSplitPriorProtectFutureContinuationMaxDistance = 32.0f;
    float fusionSplitPriorProtectFutureContinuationMinOldNearestCurrentDistance = 24.0f;
    int fusionSplitPriorProtectFutureContinuationMinOldWindowSupport = 1;
    int fusionSplitPriorProtectFutureContinuationMinCenterWindowSupport = 1;
    int fusionSplitPriorProtectFutureContinuationMinVoxels = 1000;
    float fusionSplitPriorProtectFutureContinuationMinSignal = 100.0f;
    float fusionSplitPriorProtectFutureContinuationPenalty = 80.0f;
    // Default-off late dense guard for a different stealing pattern: a z-stacked
    // two-real split pair can use a nearby continuation center as a fake
    // daughter even when the old owner is not stale enough for the broader
    // future-continuation protection above. Keep this feature profile-gated.
    bool fusionSplitPriorLateZContinuationStealGuardEnabled = false;
    int fusionSplitPriorLateZContinuationStealMinLiveCells = 300;
    float fusionSplitPriorLateZContinuationStealMaxSeedLateralSeparation = 12.0f;
    float fusionSplitPriorLateZContinuationStealMinSeedZDominance = 0.82f;
    float fusionSplitPriorLateZContinuationStealMaxParentDistanceBalance = 0.65f;
    float fusionSplitPriorLateZContinuationStealMaxMidpointRadiusScale = 0.35f;
    float fusionSplitPriorLateZContinuationStealMaxOtherDistance = 22.0f;
    float fusionSplitPriorLateZContinuationStealOtherRadiusScale = 1.20f;
    float fusionSplitPriorLateZContinuationStealMaxParentAdvantage = 10.0f;
    int fusionSplitPriorLateZContinuationStealMinCandidateWindowSupport = 1;
    float fusionSplitPriorLateZContinuationStealPenalty = 80.0f;
    // Default off. Late dense frames can have a center that is nearest to a
    // neighbor in the current frame, but its future-window owner is the real
    // dividing parent. When enabled, that protected future owner may still use
    // the candidate in split prior generation.
    bool fusionSplitPriorProtectedFutureOwnerAssignmentEnabled = false;
    bool fusionSplitPriorAllowWindowBackedDuplicateHandoff = false;
    float fusionSplitPriorParentAnchorCleanFutureDriftRescueMinImageGain = 0.0f;
    // Default-off safety valve for rejected one-real parent-anchor proposals.
    // A rejected split can still reanchor the parent to the single real
    // CellLumen center. In late dense frames that can pull a valid
    // continuation away from its own body, so YAML may require enough image
    // gain before this rejected-split reanchor is allowed. Negative preserves
    // legacy behavior.
    float fusionSplitPriorParentAnchorRejectReanchorMinImageGain = -1.0f;
    float fusionSplitPriorDuplicateHandoffMinContinuationPenalty = 15.0f;
    float fusionSplitPriorDuplicateHandoffNormLimit = 0.75f;
    float fusionSplitPriorDuplicateHandoffDistanceLimit = 32.0f;
    bool fusionStaleContinuationPruneEnabled = false;
    float fusionStaleContinuationPruneMaxCurrentDistance = 24.0f;
    int fusionStaleContinuationPruneMaxFutureSupport = 0;
    int fusionStaleContinuationPruneMinCellAgeFrames = 1;
    bool fusionStaleContinuationPruneReanchorParentAnchorOneRealEnabled = false;
    int fusionStaleContinuationPruneReanchorMinWindowBoth = 1;
    int fusionStaleContinuationPruneReanchorMaxWindowMissing = 1;
    int fusionStaleContinuationPruneReanchorMaxWindowParentPersists = 0;
    int fusionStaleContinuationPruneReanchorMinVoxels = 1000;
    float fusionStaleContinuationPruneReanchorMinSignal = 100.0f;
    float fusionStaleContinuationPruneReanchorMinMove = 8.0f;
    bool fusionStaleContinuationPruneLowQualityEnabled = false;
    float fusionStaleContinuationPruneLowQualityMaxBrightness = 0.12f;
    float fusionStaleContinuationPruneLowQualityMaxMajorRadius = 8.0f;
    float fusionStaleContinuationPruneLowQualityMaxMinorRadius = 5.5f;
    int fusionStaleContinuationPruneLowQualityMaxCellAgeFrames = 2;
    bool fusionStaleContinuationPruneLowQualityIgnoresProtection = false;
    bool fusionStaleContinuationPruneClaimedCenterEnabled = false;
    float fusionStaleContinuationPruneClaimedCenterMargin = 4.0f;
    bool fusionStaleContinuationPruneClaimedCenterRequireGuardOrNoFuture = true;
    bool fusionStaleContinuationPruneGuardedNoFutureIgnoresCurrentCenterEnabled = false;
    // Default-off safety switch for dense-frame stale continuation cleanup.
    // When enabled, future-window support also protects PCA-guarded cells from
    // the final generic prune path, so a real cell seen in future frames is not
    // deleted only because same-frame PCA position fitting was reverted.
    bool fusionStaleContinuationPruneFutureSupportProtectsGuardedEnabled = false;
    // Default-off repair for the same dense-frame pattern. Protection alone can
    // keep a guarded old cell at its stale position; when this switch is enabled,
    // the stale-prune pass first tries to reanchor that cell to a nearby current
    // CellLumen center that is also supported by the future window and is not
    // more strongly claimed by a neighbor.
    bool fusionStaleContinuationPruneGuardedFutureReanchorEnabled = false;
    // Default-off dense-frame ownership override for guarded reanchor. The
    // split-prior stage can identify that a future-supported CellLumen center
    // belongs to a stale continuation even when same-frame nearest-neighbor
    // geometry says a different cell is closer. Keep this off unless a density
    // profile explicitly needs that late-frame evidence.
    bool fusionStaleContinuationPruneGuardedFutureReanchorTrustProtectedOwnerEnabled = false;
    float fusionStaleContinuationPruneGuardedFutureReanchorMaxDistance = 30.0f;
    int fusionStaleContinuationPruneGuardedFutureReanchorMinFutureSupport = 1;
    float fusionStaleContinuationPruneGuardedFutureReanchorClaimMargin = 4.0f;
    int fusionStaleContinuationPruneGuardedFutureReanchorMinVoxels = 1000;
    float fusionStaleContinuationPruneGuardedFutureReanchorMinSignal = 100.0f;
    // Default-off late-density cleanup for stale continuations that were only
    // moved by same-frame random perturbation. This is narrower than generic
    // claimed-center pruning because it does not touch PCA guard cells or
    // CellLumen-guided center corrections.
    bool fusionStaleContinuationPruneRandomPerturbShadowEnabled = false;
    int fusionStaleContinuationPruneRandomPerturbShadowMinLiveCells = 300;
    int fusionStaleContinuationPruneRandomPerturbShadowMinCellAgeFrames = 20;
    float fusionStaleContinuationPruneRandomPerturbShadowClaimMargin = 4.0f;
    float fusionStaleContinuationPruneRandomPerturbShadowMaxCellDistance = -1.0f;
    // Default-off future-window guard for the random-perturb shadow cleanup.
    // When enabled by a density profile, a stale continuation is only removed
    // if its future support is at or below this value.
    int fusionStaleContinuationPruneRandomPerturbShadowMaxFutureSupport = -1;
    bool fusionStaleContinuationPruneCrowdedBridgeEnabled = false;
    float fusionStaleContinuationPruneCrowdedBridgeMaxNeighborDistance = 30.0f;
    float fusionStaleContinuationPruneCrowdedBridgeMinBrightnessAdvantage = 0.03f;
    float fusionStaleContinuationPruneCrowdedBridgeMinGuardedBrightness = 0.0f;
    float fusionStaleContinuationPruneCrowdedBridgeMaxGuardedBrightness = 0.95f;
    // Default-off future-window guard for crowded bridge cleanup. A crowded
    // guarded cell should not be deleted if future frames still see that center.
    int fusionStaleContinuationPruneCrowdedBridgeMaxFutureSupport = -1;
    bool fusionStaleContinuationPruneProtectedOneRealSyntheticEnabled = false;
    float fusionStaleContinuationPruneProtectedOneRealSyntheticMaxBrightness = 0.55f;
    float fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMajorRadius = 12.5f;
    float fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMinorRadius = 5.5f;
    float fusionStaleContinuationPruneProtectedOneRealSyntheticMaxSiblingDistance = 20.0f;
    float fusionStaleContinuationPruneProtectedOneRealSyntheticMaxIndependentCenterDistance = 18.0f;
    // Default-off protection for strong one-real splits that were accepted in
    // the current frame. f173 showed that the stale cleanup can otherwise
    // delete the synthetic daughter it just created for a true parent-anchor
    // split. Weak or positive-score synthetic daughters still use the old prune.
    bool fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticEnabled = false;
    float fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxScore = 0.0f;
    int fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinWindowBoth = 2;
    int fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowMissing = 0;
    int fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowParentPersists = 0;
    int fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealVoxels = 1800;
    float fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealSignal = 175.0f;
    float fusionSplitPriorParentAnchorContinuationMergeMinShape = -1.0f;
    float fusionSplitPriorParentAnchorContinuationMergeNormLimit = 0.72f;
    float fusionSplitPriorParentAnchorContinuationMergeDistanceLimit = 30.0f;
    float fusionSplitPriorParentAnchorContinuationMergeLineageBonus = 0.0f;
    bool fusionSplitPriorParentAnchorContinuationMergeRejectClaimConflict = false;
    // Default-off lineage repair for parent-anchor one-real splits. If the
    // synthetic daughter is immediately merged into an existing continuation,
    // the split has not produced two biological daughters; keep the remaining
    // real center but restore the original parent name.
    bool fusionSplitPriorParentAnchorContinuationMergeRollbackOneRealSplitEnabled = false;
    bool fusionTemporalCenterRepairAllowSharedClaimPcaRelax = false;
    float fusionTemporalCenterRepairSharedClaimPcaRelaxMinShape = 1.45f;
    bool fusionTemporalCenterRepairPcaRelaxRequireOwnClaimEnabled = false;
    float fusionTemporalCenterRepairPcaRelaxOwnClaimMargin = 2.0f;
    // Default-off dense-frame guard for wide PCA relax. If the old position is
    // already supported by the future window, a low-shape cell should not jump
    // to another future-supported center unless the support count actually
    // improves. This protects lineage identity without changing the normal PCA
    // fitter or early/middle profiles.
    bool fusionTemporalCenterRepairPcaRelaxRequireSupportGainForLowShapeOldSupportedEnabled = false;
    float fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMaxShape = 1.45f;
    float fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinMove = 12.0f;
    int fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinOldWindowSupport = 2;
    bool fusionSplitPriorPartialParentAnchorRescueEnabled = false;
    float fusionSplitPriorPartialParentAnchorMinShape = 1.75f;
    float fusionSplitPriorPartialParentAnchorMaxScore = 50.0f;
    int fusionSplitPriorPartialParentAnchorMinRealVoxels = 1500;
    float fusionSplitPriorPartialParentAnchorMinRealSignal = 120.0f;
    int fusionSplitPriorPartialParentAnchorMinWindowBoth = 1;
    int fusionSplitPriorPartialParentAnchorMaxWindowMissing = 1;
    int fusionSplitPriorPartialParentAnchorMaxWindowParentPersists = 1;
    // Default-off rescue for one-real parent-anchor pairs that enter through
    // the temporal catch radius. f059 showed a true far daughter with strong
    // CellLumen support and no future parent persistence, but only one future
    // vote, so the broader partial-anchor rule stayed too conservative.
    bool fusionSplitPriorTemporalCatchParentAnchorPartialWindowRescueEnabled = false;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinShape = 1.70f;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxScore = 35.0f;
    int fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealVoxels = 2500;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealSignal = 120.0f;
    int fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinWindowBoth = 1;
    int fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowMissing = 0;
    int fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowParentPersists = 0;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistance = 32.0f;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistanceRadiusScale = 2.0f;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxRankingSoftPenalty = 12.0f;
    float fusionSplitPriorTemporalCatchParentAnchorPartialWindowSelectionBonus = 70.0f;
    bool fusionSplitPriorZStackDaughterPromotionEnabled = false;
    float fusionSplitPriorZStackDaughterPromotionMaxLateral = 8.0f;
    float fusionSplitPriorZStackDaughterPromotionMinZShift = 7.0f;
    float fusionSplitPriorZStackDaughterPromotionMaxScoreDelta = 12.0f;
    int fusionSplitPriorZStackDaughterPromotionMinVoxels = 1500;
    float fusionSplitPriorZStackDaughterPromotionMinSignal = 55.0f;
    int fusionSplitPriorZStackDaughterPromotionMinWindowBoth = 1;
    int fusionSplitPriorZStackDaughterPromotionMaxWindowMissing = 1;
    int fusionSplitPriorZStackDaughterPromotionMaxWindowParentPersists = 1;
    bool fusionSplitPriorZStackDaughterPromotionPositiveOnly = true;
    bool fusionSplitPriorParentAnchorWeakGainDuplicateRescueEnabled = false;
    float fusionSplitPriorParentAnchorWeakGainCleanMinShape = 1.60f;
    float fusionSplitPriorParentAnchorWeakGainPartialMinShape = 1.70f;
    float fusionSplitPriorParentAnchorWeakGainCleanMaxScore = 8.0f;
    float fusionSplitPriorParentAnchorWeakGainPartialMaxScore = 50.0f;
    float fusionSplitPriorParentAnchorWeakGainCleanMaxOverlapCostFraction = 0.25f;
    float fusionSplitPriorParentAnchorWeakGainPartialMaxOverlapCostFraction = 1.05f;
    float fusionSplitPriorParentAnchorWeakGainCleanMinImageGain = 0.0f;
    float fusionSplitPriorParentAnchorWeakGainPartialMinImageGain = 0.0f;
    float fusionSplitPriorParentAnchorWeakGainMaxBridgeValleyRatio = 0.95f;
    bool fusionSplitPriorParentAnchorWeakGainPartialRequireConflictEvidence = true;
    bool fusionSplitPriorParentAnchorCompactPositiveOneRealRescueEnabled = false;
    float fusionSplitPriorParentAnchorCompactPositiveOneRealMaxParentShape = 1.35f;
    float fusionSplitPriorParentAnchorCompactPositiveOneRealMinPriorScore = 0.0f;
    float fusionSplitPriorParentAnchorCompactPositiveOneRealMaxPriorScore = 4.0f;
    float fusionSplitPriorParentAnchorCompactPositiveOneRealMinImageGain = 4200.0f;
    float fusionSplitPriorParentAnchorCompactPositiveOneRealMaxOverlapCostFraction = 0.08f;
    float fusionSplitPriorParentAnchorCompactPositiveOneRealMaxBridgeValleyRatio = 0.95f;
    bool fusionSplitPriorParentAnchorOneRealPostRefitGuardEnabled = false;
    float fusionSplitPriorParentAnchorOneRealMaxRefitDrift = -1.0f;
    bool fusionSplitPriorParentAnchorOneRealRefitDriftRescueEnabled = false;
    bool fusionSplitPriorParentAnchorOneRealPartialRefitDriftRescueEnabled = false;
    float fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinImageGain = 20000.0f;
    float fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxBridgeValleyRatio = 0.35f;
    float fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinBridgeGapWidth = 8.0f;
    float fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinParentShape = 1.80f;
    float fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxScore = 80.0f;
    float fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinCost = -1.0f;
    float fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinImageGain = -1.0f;
    float fusionSplitPriorParentAnchorOneRealCleanHighOverlapMaxBridgeValleyRatio = -1.0f;
    bool fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateEnabled = false;
    float fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinOverlapCost = 10000.0f;
    float fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxBridgeGapWidth = 0.0f;
    float fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinBridgeValleyRatio = 0.55f;
    float fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxParentShape = 1.75f;
    float fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinImageGain = 0.0f;
    // Default-off guard for f057-like prepass fallback false splits. These
    // are not real two-center Cell Lumen pairs; they come from PCA/prepass
    // texture. If there is no future-window support, no dark bridge gap, and
    // overlap growth cancels the image gain, the candidate is usually an
    // internal texture split rather than a true division.
    bool fusionSplitPriorRejectPrepassFallbackOverlapNoValleyEnabled = false;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMaxTotalDiff = 1000.0f;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapCost = 4000.0f;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapToImageGainRatio = 0.85f;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMaxBridgeGapWidth = 0.0f;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMinBridgeValleyRatio = 0.90f;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMinParentShape = 1.70f;
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMaxPriorScore = 8.0f;
    // Optional extra guard for compact fallback splits. A true early split can
    // start from short snapshot seeds but then refit into two far daughters
    // with a real dark valley. Internal texture splits usually stay compact
    // after refit, so YAML can set a positive maximum final axis length to
    // reject only that local pattern. Negative keeps legacy behavior.
    float fusionSplitPriorPrepassFallbackOverlapNoValleyMaxFinalAxisLen = -1.0f;
    // Default-off guard for f092-like middle-density false splits. Prepass
    // fallback can still be useful, but if it has no future support, worsens
    // total cost, and overlap cost is much larger than image gain, it is more
    // likely a duplicate split around a neighboring cell than a real division.
    bool fusionSplitPriorRejectPrepassFallbackPositiveOverlapDominatedEnabled = false;
    float fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMinOverlapToImageGainRatio = 5.0f;
    float fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMaxBridgeGapWidth = 2.0f;
    // Default-off guard for middle-density round-parent prepass fallback false splits.
    // These cases are not real Cell Lumen two-center evidence; PCA/prepass can split
    // one compact parent into a daughter plus a neighbor duplicate when overlap cost
    // dominates the small image gain and no future window supports the split.
    bool fusionSplitPriorRejectPrepassFallbackLowShapeOverlapDominatedEnabled = false;
    float fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxParentShape = 1.45f;
    float fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapCost = 8000.0f;
    float fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapToImageGainRatio = 5.0f;
    float fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxBridgeGapWidth = 0.0f;
    float fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinBridgeValleyRatio = 0.65f;
    // Default-off repair for a narrow ordering failure. Sometimes a weak Cell
    // Lumen split prior exists for a parent, so the pre-pass fallback never gets
    // ranked even though PCA found a cleaner two-daughter shape. YAML can allow
    // fallback to replace only weak-window existing priors; it is not a general
    // pre-pass priority boost.
    bool fusionSplitPriorPrepassFallbackOverrideWeakExistingPriorEnabled = false;
    float fusionSplitPriorPrepassFallbackOverrideMinParentShape = 2.10f;
    float fusionSplitPriorPrepassFallbackOverrideMaxScore = 4.0f;
    float fusionSplitPriorPrepassFallbackOverrideMaxSeparationRadiusScale = -1.0f;
    int fusionSplitPriorPrepassFallbackOverrideMinExistingWindowBoth = 2;
    int fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowMissing = 0;
    int fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowParentPersists = 0;
    bool fusionSplitPriorPrepassFallbackOverrideShortParentAnchorEnabled = false;
    float fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxExistingSeparationRadiusScale = 0.65f;
    float fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinParentShape = 2.10f;
    float fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinSourceMaxShift = 35.0f;
    float fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxSeparationRadiusScale = 3.0f;
    float fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxScore = 65.0f;
    bool fusionSplitPriorPrepassFallbackLargeShiftNoPriorEnabled = false;
    int fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinKeptPixels = 150000;
    float fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinParentShape = 2.10f;
    float fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinSourceMaxShift = 35.0f;
    float fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxSeparationRadiusScale = 3.0f;
    float fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxScore = 65.0f;
    bool fusionSplitPriorParentAnchorOneRealSeedLockOnRefitCollapse = false;
    float fusionSplitPriorParentAnchorOneRealSeedLockMaxScore = 8.0f;
    float fusionSplitPriorParentAnchorOneRealSeedLockMinSeedSeparation = 14.0f;
    float fusionSplitPriorParentAnchorOneRealSeedLockMaxFinalSeedAxisRatio = 0.75f;
    // Default-off late-density repair. In crowded late frames, PCA can pull a
    // strong one-real Cell Lumen daughter seed away from its image-supported
    // center. YAML may allow the seed position to win only when future support,
    // image gain, and cost checks agree; the normal bridge gates still run
    // afterward on the locked daughter positions.
    bool fusionSplitPriorParentAnchorOneRealLateSeedPositionLockEnabled = false;
    int fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinLiveCells = 300;
    float fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinImageGain = 5000.0f;
    float fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedTotalGain = 0.0f;
    float fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedSeparation = 20.0f;
    float fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxScore = 8.0f;
    float fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxSeedTotalWorsening = 0.0f;
    float fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxRefitDrift = 30.0f;
    bool fusionSplitPriorParentAnchorOneRealMinImageGainGuardEnabled = false;
    float fusionSplitPriorParentAnchorOneRealCleanMinImageGain = 0.0f;
    float fusionSplitPriorParentAnchorOneRealPartialMinImageGain = 0.0f;
    bool fusionSplitPriorParentAnchorOneRealPositiveWindowRescueEnabled = false;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinShape = 1.45f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxShape = 999.0f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxScore = 4.0f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxImageWorsening = 3500.0f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxTotalWorsening = 10000.0f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxOverlapCostFraction = 0.05f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxSoftPenaltyFraction = 0.01f;
    float fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxBridgeValleyRatio = 0.65f;
    int fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinRealVoxels = 1000;
    // Default-off f086 repair: a true one-real parent-anchor split can be
    // mostly separated along z while the daughters still overlap in xy, so the
    // bridge has no dark valley yet. This rescue only bypasses the no-valley
    // duplicate reject when future support, z dominance, image gain, and
    // overlap-to-gain evidence all agree.
    bool fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueEnabled = false;
    int fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinWindowBoth = 2;
    int fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowMissing = 0;
    int fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowParentPersists = 0;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinParentShape = 1.85f;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxParentShape = 2.60f;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxScore = 8.0f;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinImageGain = 15000.0f;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxOverlapToImageGainRatio = 3.0f;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinZDominance = 0.80f;
    int fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealVoxels = 1000;
    float fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealSignal = 80.0f;
    // Default-off selector guard. Future-only one-real parent-anchor splits are
    // useful very early, but after the embryo has many current-frame Cell Lumen
    // centers they can invent an extra daughter from lookahead texture.
    bool fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawEnabled = false;
    int fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMinLiveCells = 40;
    float fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMaxRawScore = 0.0f;
    bool fusionSplitPriorCompactParentAnchorWindowRescueEnabled = false;
    float fusionSplitPriorCompactParentAnchorMinShape = 1.60f;
    float fusionSplitPriorCompactParentAnchorMaxScore = 0.0f;
    int fusionSplitPriorCompactParentAnchorMinRealVoxels = 1500;
    float fusionSplitPriorCompactParentAnchorMinRealSignal = 120.0f;
    float fusionSplitPriorCompactParentAnchorMinFarDistanceRadiusScale = 0.95f;
    bool fusionSplitPriorParentAnchorSingleBlockerRescueEnabled = false;
    float fusionSplitPriorParentAnchorSingleBlockerMinShape = 1.80f;
    float fusionSplitPriorParentAnchorSingleBlockerMaxScore = 80.0f;
    int fusionSplitPriorParentAnchorSingleBlockerMinRealVoxels = 1500;
    float fusionSplitPriorParentAnchorSingleBlockerMinRealSignal = 120.0f;
    float fusionSplitPriorParentAnchorSingleBlockerMinFarDistanceRadiusScale = 1.65f;
    float fusionSplitPriorParentAnchorSingleBlockerMaxContinuationPenalty = 90.0f;
    float fusionSplitPriorParentAnchorSingleBlockerSelectionBonus = 85.0f;
    bool fusionSplitPriorLockAcceptedDaughtersForFinalPca = false;
    bool fusionSplitPriorCleanTwoRealSingleBlockerRescueEnabled = false;
    float fusionSplitPriorCleanTwoRealSingleBlockerMinParentShape = 1.0f;
    float fusionSplitPriorCleanTwoRealSingleBlockerMaxNeighborClaimPenalty = 1e-5f;
    float fusionSplitPriorCleanTwoRealSingleBlockerMinParentDistanceBalance = 0.80f;
    float fusionSplitPriorCleanTwoRealSingleBlockerMaxScore = 8.0f;
    int fusionSplitPriorCleanTwoRealSingleBlockerMinVoxels = 1800;
    float fusionSplitPriorCleanTwoRealSingleBlockerMinSignal = 120.0f;
    float fusionSplitPriorCleanTwoRealSingleBlockerSelectionBonus = 35.0f;
    bool fusionSplitPriorCleanTwoRealAsymmetricRescueEnabled = false;
    float fusionSplitPriorCleanTwoRealAsymmetricMinParentDistanceBalance = 0.45f;
    float fusionSplitPriorCleanTwoRealAsymmetricMaxScore = 18.0f;
    int fusionSplitPriorCleanTwoRealAsymmetricMinVoxels = 1500;
    float fusionSplitPriorCleanTwoRealAsymmetricMinSignal = 120.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricMaxNeighborClaimPenalty = 12.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricSelectionBonus = 24.0f;
    bool fusionSplitPriorCleanTwoRealCompactRescueEnabled = false;
    float fusionSplitPriorCleanTwoRealCompactMinParentDistanceBalance = 0.45f;
    float fusionSplitPriorCleanTwoRealCompactMaxScore = 18.0f;
    float fusionSplitPriorCleanTwoRealCompactMinParentShape = 0.0f;
    int fusionSplitPriorCleanTwoRealCompactMinVoxels = 1400;
    float fusionSplitPriorCleanTwoRealCompactMinSignal = 120.0f;
    // Default 0 preserves the original compact rescue. Raising this in YAML
    // targets delayed close-daughter splits where one real center sits near the
    // previous parent center and therefore receives a large persistence penalty.
    float fusionSplitPriorCleanTwoRealCompactMinParentPersistencePenalty = 0.0f;
    float fusionSplitPriorCleanTwoRealCompactMaxParentPersistencePenalty = 20.0f;
    float fusionSplitPriorCleanTwoRealCompactMinNearParentDistance = 6.0f;
    float fusionSplitPriorCleanTwoRealCompactMinSeparationRadiusScale = 1.0f;
    float fusionSplitPriorCleanTwoRealCompactMaxMidpointDistance = 10.0f;
    float fusionSplitPriorCleanTwoRealCompactSelectionBonus = 30.0f;
    bool fusionSplitPriorCleanTwoRealRescueBeforeDefaultNegativeGate = false;
    float fusionSplitPriorParentAnchorOneRealSharedCandidatePenalty = 0.0f;
    // Default-off late dense selector guard. A one-real parent-anchor split can
    // share its real CellLumen center with a two-real alternative that is close
    // to valid but not selectable. In that narrow case the shared-candidate
    // penalty can make both alternatives disappear from the global selector.
    bool fusionSplitPriorParentAnchorSharedCandidatePenaltyBypassEnabled = false;
    int fusionSplitPriorParentAnchorSharedPenaltyBypassMinWindowBoth = 2;
    int fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowMissing = 0;
    int fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowParentPersists = 0;
    float fusionSplitPriorParentAnchorSharedPenaltyBypassMinParentShape = 1.5f;
    float fusionSplitPriorParentAnchorSharedPenaltyBypassMaxScore = 12.0f;
    int fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealVoxels = 1000;
    float fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealSignal = 80.0f;
    float fusionSplitPriorParentAnchorSharedPenaltyBypassMinFarDistance = 24.0f;
    float fusionSplitPriorParentAnchorSharedPenaltyBypassMinLateralSeparation = 18.0f;
    float fusionSplitPriorParentAnchorSharedPenaltyBypassMaxZDominance = 0.75f;
    // Default-off late dense rescue. A true elongated parent can share one real
    // CellLumen seed with a lower-shape neighbor, giving it a small claim
    // penalty. This rescue lets that elongated parent stay selectable only when
    // the same real seed is contested by a lower-shape competitor and the
    // future window supports the split.
    bool fusionSplitPriorParentAnchorElongatedSharedClaimRescueEnabled = false;
    int fusionSplitPriorParentAnchorElongatedSharedClaimMinWindowBoth = 2;
    int fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowMissing = 0;
    int fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowParentPersists = 0;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMinParentShape = 1.70f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMaxLowCompetitorShape = 1.50f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMinShapeAdvantage = 0.25f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMaxNeighborClaimPenalty = 4.0f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMaxScore = 12.0f;
    int fusionSplitPriorParentAnchorElongatedSharedClaimMinRealVoxels = 1000;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMinRealSignal = 80.0f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMinFarDistance = 24.0f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMinLateralSeparation = 18.0f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimMaxZDominance = 0.75f;
    float fusionSplitPriorParentAnchorElongatedSharedClaimSelectionBonus = 45.0f;
    bool fusionSplitPriorParentAnchorPreferElongatedCompetitorEnabled = false;
    float fusionSplitPriorParentAnchorPreferElongatedCompetitorMaxLowShape = 1.50f;
    float fusionSplitPriorParentAnchorPreferElongatedCompetitorMinShapeAdvantage = 0.25f;
    float fusionSplitPriorParentAnchorPreferElongatedCompetitorPenalty = 35.0f;
    bool fusionSplitPriorWeakParentAnchoredFutureBypassEnabled = false;
    // Default-off selector rescue for young close splits. The generic
    // min-parent-age gate is useful against rapid false re-splits, but f086
    // showed a real close daughter can appear one frame after a parent is born.
    // This bypass requires strong current-frame Cell Lumen evidence, low
    // z-dominance, and future-window support; it is not frame-id based.
    bool fusionSplitPriorParentAnchorYoungStrongLocalRescueEnabled = false;
    int fusionSplitPriorParentAnchorYoungStrongLocalMinWindowBoth = 1;
    int fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowMissing = 1;
    int fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowParentPersists = 0;
    float fusionSplitPriorParentAnchorYoungStrongLocalMinParentShape = 1.60f;
    // Default off. Young one-real parent-anchor rescues are meant for compact
    // local divisions. Very elongated parents often contain internal texture
    // peaks that look future-supported but fail the later split/refit checks.
    float fusionSplitPriorParentAnchorYoungStrongLocalMaxParentShape = -1.0f;
    float fusionSplitPriorParentAnchorYoungStrongLocalMaxScore = 8.0f;
    int fusionSplitPriorParentAnchorYoungStrongLocalMinRealVoxels = 2500;
    float fusionSplitPriorParentAnchorYoungStrongLocalMinRealSignal = 120.0f;
    float fusionSplitPriorParentAnchorYoungStrongLocalMinFarDistance = 12.0f;
    float fusionSplitPriorParentAnchorYoungStrongLocalMinLateralSeparation = 12.0f;
    float fusionSplitPriorParentAnchorYoungStrongLocalMaxZDominance = 0.35f;
    float fusionSplitPriorParentAnchorYoungStrongLocalSelectionBonus = 55.0f;
    // Default-off duplicate guard for clean-window two-real pairs. In f086 one
    // elongated parent selected a short, unbalanced pair with no balanced-window
    // bonus; it looked like a duplicate local split rather than a new lineage
    // event. Keep this feature-gated so earlier verified frames are untouched.
    bool fusionSplitPriorRejectShortUnbalancedCleanWindowDuplicate = false;
    int fusionSplitPriorShortUnbalancedCleanWindowMinWindowBoth = 2;
    int fusionSplitPriorShortUnbalancedCleanWindowMaxWindowMissing = 0;
    int fusionSplitPriorShortUnbalancedCleanWindowMaxWindowParentPersists = 0;
    float fusionSplitPriorShortUnbalancedCleanWindowMaxBalancedBonus = 1.0e-5f;
    float fusionSplitPriorShortUnbalancedCleanWindowMinParentShape = 2.10f;
    float fusionSplitPriorShortUnbalancedCleanWindowMaxSeparation = 30.0f;
    float fusionSplitPriorShortUnbalancedCleanWindowMaxParentDistanceBalance = 0.62f;
    float fusionSplitPriorShortUnbalancedCleanWindowMinZDominance = 0.20f;
    float fusionSplitPriorShortUnbalancedCleanWindowMaxZDominance = 0.80f;
    float fusionSplitPriorShortUnbalancedCleanWindowMaxRawScore = 0.0f;
    // Default-off companion for the same f086 duplicate pattern when the
    // selector falls back to a parent-anchored one-real pair. This only rejects
    // clean-window, short, low-z-dominance parent-anchor pairs, so real compact
    // z/lateral young rescues remain available.
    bool fusionSplitPriorRejectParentAnchorCleanWindowLowZDuplicate = false;
    int fusionSplitPriorParentAnchorCleanWindowLowZMinWindowBoth = 2;
    int fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowMissing = 0;
    int fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowParentPersists = 0;
    float fusionSplitPriorParentAnchorCleanWindowLowZMinParentShape = 1.90f;
    float fusionSplitPriorParentAnchorCleanWindowLowZMaxSeparation = 24.0f;
    float fusionSplitPriorParentAnchorCleanWindowLowZMaxZDominance = 0.12f;
    float fusionSplitPriorParentAnchorCleanWindowLowZMaxScore = 0.0f;
    // Default-off companion for z-stack duplicate artifacts. In the middle
    // density stage a one-real parent-anchor pair can look future-supported
    // even when the real lumen point is mostly above/below the parent instead
    // of forming a lateral daughter. Keep it profile-gated to avoid touching
    // early large-cell rescue behavior.
    bool fusionSplitPriorRejectParentAnchorCleanWindowHighZDuplicate = false;
    int fusionSplitPriorParentAnchorCleanWindowHighZMinWindowBoth = 2;
    int fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowMissing = 0;
    int fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowParentPersists = 0;
    float fusionSplitPriorParentAnchorCleanWindowHighZMinParentShape = 1.90f;
    float fusionSplitPriorParentAnchorCleanWindowHighZMaxSeparation = 32.0f;
    float fusionSplitPriorParentAnchorCleanWindowHighZMaxLateralSeparation = 12.0f;
    float fusionSplitPriorParentAnchorCleanWindowHighZMinZDominance = 0.80f;
    float fusionSplitPriorParentAnchorCleanWindowHighZMaxRealSignal = 110.0f;
    float fusionSplitPriorParentAnchorCleanWindowHighZMaxScore = 0.0f;
    bool fusionSplitPriorCleanTwoRealHighNeighborClaimRescueEnabled = false;
    float fusionSplitPriorCleanTwoRealHighNeighborClaimMinParentDistanceBalance = 0.65f;
    float fusionSplitPriorCleanTwoRealHighNeighborClaimMaxScore = 60.0f;
    int fusionSplitPriorCleanTwoRealHighNeighborClaimMinVoxels = 1500;
    float fusionSplitPriorCleanTwoRealHighNeighborClaimMinSignal = 120.0f;
    float fusionSplitPriorCleanTwoRealHighNeighborClaimMinNeighborClaimPenalty = 12.0f;
    float fusionSplitPriorCleanTwoRealHighNeighborClaimMaxContinuationClaimPenalty = 1e-5f;
    float fusionSplitPriorCleanTwoRealHighNeighborClaimSelectionBonus = 90.0f;
    // Default off. This is a narrower late dense companion to the high neighbor
    // claim rescue. It lets a strong two-real pair survive when current-frame
    // continuation claims block both candidates, but only with clean future
    // support and bounded local claim pressure.
    bool fusionSplitPriorCleanTwoRealSharedClaimRescueEnabled = false;
    int fusionSplitPriorCleanTwoRealSharedClaimMaxBlockers = 2;
    float fusionSplitPriorCleanTwoRealSharedClaimMinParentShape = 1.0f;
    float fusionSplitPriorCleanTwoRealSharedClaimMaxNeighborClaimPenalty = 45.0f;
    float fusionSplitPriorCleanTwoRealSharedClaimMaxMidpointDistance = 10.0f;
    float fusionSplitPriorCleanTwoRealSharedClaimMaxScore = 110.0f;
    float fusionSplitPriorCleanTwoRealSharedClaimSelectionBonus = 105.0f;
    // Default off. This is a late dense selector rescue for asymmetric
    // two-real pairs that are blocked by one nearby continuation. It is meant
    // for the f171 pattern where a stronger parent has both real CellLumen
    // daughter centers, but one center is claimed by a lower-shape neighbor.
    bool fusionSplitPriorCleanTwoRealAsymmetricClaimRescueEnabled = false;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentShape = 1.55f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMaxBlockerShape = 1.45f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMinShapeAdvantage = 0.20f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentDistanceBalance = 0.35f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMaxContinuationPenalty = 45.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMaxMidpointDistance = 10.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMinFarParentDistance = 18.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMinSeparationRadiusScale = 1.20f;
    int fusionSplitPriorCleanTwoRealAsymmetricClaimMinVoxels = 1500;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMinSignal = 120.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimMaxScore = 30.0f;
    float fusionSplitPriorCleanTwoRealAsymmetricClaimSelectionBonus = 90.0f;
    bool fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoEnabled = false;
    int fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinLiveCells = 280;
    int fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinWindowBoth = 2;
    float fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinParentShape = 2.25f;
    float fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxFarDistance = 24.5f;
    float fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxMidpointDistance = 13.0f;
    float fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxNeighborClaimPenalty = 0.0f;
    // Default off: f173 showed that the late short-anchor veto can also block a
    // real, low-z-dominance one-real split with strong current and future
    // evidence. Keep the bypass narrow and profile gated so f172-style false
    // short-anchor splits remain blocked.
    bool fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassEnabled = false;
    int fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLiveCells = 310;
    int fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinWindowBoth = 2;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinParentShape = 1.35f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxParentShape = 1.65f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxScore = 0.0f;
    int fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealVoxels = 1800;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealSignal = 175.0f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinFarDistance = 16.0f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxFarDistance = 20.0f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLateralSeparation = 14.0f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxZDominance = 0.35f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxMidpointDistance = 10.0f;
    float fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxNeighborClaimPenalty = 0.0f;
    bool fusionSplitPriorCleanTwoRealDuplicateBypassEnabled = false;
    float fusionSplitPriorCleanTwoRealDuplicateBypassMinImageGain = 0.0f;
    float fusionSplitPriorCleanTwoRealDuplicateBypassMaxBridgeValleyRatio = 0.70f;
    float fusionSplitPriorCleanTwoRealDuplicateBypassMinBridgeGapWidth = 0.0f;
    float fusionSplitPriorCleanTwoRealDuplicateBypassMinParentDistanceBalance = 0.80f;
    float fusionSplitPriorCleanTwoRealDuplicateBypassMaxScore = 8.0f;
    bool fusionSplitPriorCleanTwoRealCompactDuplicateBypassEnabled = false;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinImageGain = 3500.0f;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxBridgeValleyRatio = 0.90f;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapCostFraction = 0.16f;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxSoftPenaltyFraction = 0.012f;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinParentDistanceBalance = 0.45f;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxScore = 18.0f;
    float fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapToImageGainRatio = -1.0f;
    bool fusionSplitPriorRejectLowShapeZDominantPairs = false;
    float fusionSplitPriorLowShapeZDominantMaxParentShape = 1.45f;
    // Default -1 keeps the older shared z-dominance threshold. f106 showed that
    // the low-shape duplicate guard sometimes needs a slightly wider z-column
    // definition without changing the general z-dominant tie-break behavior.
    float fusionSplitPriorLowShapeZDominantMinZDominance = -1.0f;
    // Default-off guard for early false divisions caused by the same Cell
    // Lumen bright column being represented as two Z-separated centers. Unlike
    // the broad z-dominant filter above, this only targets clean future-window
    // pairs with almost no seed XY separation.
    bool fusionSplitPriorRejectCleanWindowSeedColumnZStack = false;
    bool fusionSplitPriorCleanWindowSeedColumnRequireBalancedBonus = true;
    float fusionSplitPriorCleanWindowSeedColumnMaxLateralSeparation = 4.0f;
    float fusionSplitPriorCleanWindowSeedColumnMinZDominance = 0.92f;
    float fusionSplitPriorCleanWindowSeedColumnMinParentShape = 1.70f;
    float fusionSplitPriorCleanWindowSeedColumnMaxParentShape = 2.05f;
    // Default-off exception for real z-separated daughters. The seed-column
    // reject is useful against internal z texture, but f112 showed a true
    // division with two strong Cell Lumen centers and two-frame future support.
    bool fusionSplitPriorCleanWindowSeedColumnStrongTemporalBypassEnabled = false;
    float fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSeparation = 36.0f;
    float fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinParentDistanceBalance = 0.30f;
    int fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinVoxels = 3500;
    float fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSignal = 130.0f;
    float fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxScore = 12.0f;
    float fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxMidpointDistance = 12.0f;
    // Default-off guard for one-real parent anchored priors. A single Cell
    // Lumen center can be the upper slice of the same bright column while the
    // nearby lower slice is the safer continuation of the parent. Reject only
    // that narrow geometry so true one-sided daughters can still be rescued.
    bool fusionSplitPriorRejectParentAnchoredSeedColumnDuplicate = false;
    float fusionSplitPriorParentAnchoredSeedColumnMaxSiblingLateralSeparation = 4.0f;
    float fusionSplitPriorParentAnchoredSeedColumnMinSiblingZSeparation = 8.0f;
    float fusionSplitPriorParentAnchoredSeedColumnSiblingCloserMargin = 2.0f;
    float fusionSplitPriorParentAnchoredSeedColumnMaxSiblingAnchorDistance = 32.0f;
    float fusionSplitPriorParentAnchoredSeedColumnMinParentShape = 1.60f;
    float fusionSplitPriorParentAnchoredSeedColumnMaxParentShape = 2.20f;
    bool fusionSplitPriorRejectNonWindowLowShapeOverlapDuplicate = false;
    float fusionSplitPriorNonWindowLowShapeMaxParentShape = 1.45f;
    float fusionSplitPriorNonWindowLowShapeMinOverlapCost = 8000.0f;
    float fusionSplitPriorNonWindowLowShapeMaxBridgeGapWidth = 0.0f;
    // Default-off guard for prepass fallback splits. Prepass PCA is useful as
    // a fallback candidate, but f073 showed that a weak image gain can still
    // create a false lineage split when overlap explodes and no dark valley
    // separates the two proposed daughters.
    bool fusionSplitPriorRejectPrepassFallbackWeakImageOverlapDuplicate = false;
    float fusionSplitPriorPrepassFallbackWeakImageOverlapMaxImageGain = 2000.0f;
    float fusionSplitPriorPrepassFallbackWeakImageOverlapMinOverlapCost = 20000.0f;
    float fusionSplitPriorPrepassFallbackWeakImageOverlapMaxBridgeGapWidth = 4.0f;
    float fusionSplitPriorPrepassFallbackWeakImageOverlapMinBridgeValleyRatio = 0.80f;
    // Default-off selector guard for clean future-window pairs that are still
    // weak and asymmetric. Early large cells can keep two internal Cell Lumen
    // texture peaks across the future window; if the pair has no balanced
    // daughter bonus and one side has weak voxel or signal support, keep the
    // centers as evidence but do not commit a lineage split.
    bool fusionSplitPriorRejectWeakAsymmetricCleanWindowPairEnabled = false;
    int fusionSplitPriorWeakAsymmetricCleanWindowMinWindowBoth = 2;
    float fusionSplitPriorWeakAsymmetricCleanWindowMaxBalancedBonus = 1.0e-5f;
    float fusionSplitPriorWeakAsymmetricCleanWindowMaxParentDistanceBalance = 0.62f;
    int fusionSplitPriorWeakAsymmetricCleanWindowMinVoxels = 2500;
    float fusionSplitPriorWeakAsymmetricCleanWindowMinSignal = 85.0f;
    float fusionSplitPriorWeakAsymmetricCleanWindowMinRawScore = 0.0f;
    // Default-off middle-density guard. A future-supported pair can still be
    // a false temporal split when the parent is not elongated, the daughters
    // sit very unevenly around the parent, and the ranker cost is positive.
    bool fusionSplitPriorRejectLowShapeUnbalancedPositiveCleanWindowPairEnabled = false;
    bool fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowRequireTemporalRepair = true;
    float fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxBalancedBonus = 1.0e-5f;
    float fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentShape = 1.75f;
    float fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentDistanceBalance = 0.45f;
    float fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinScore = 0.0f;
    float fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinRawScore = 0.0f;
    float fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinSeparation = 40.0f;
    // Default-off guard for clean future-window pairs inside triaxial early
    // parents. A large flattened cell can contain two stable bright texture peaks
    // for several frames, so future support alone can create a fake lineage split.
    // This keeps those peaks as Cell Lumen evidence but blocks the Universe split
    // when the parent is not a clear long bridge and the pair has no balanced
    // daughter bonus.
    bool fusionSplitPriorRejectTriaxialNoBalancedCleanWindowPairEnabled = false;
    int fusionSplitPriorTriaxialNoBalancedCleanWindowMinWindowBoth = 2;
    float fusionSplitPriorTriaxialNoBalancedCleanWindowMaxBalancedBonus = 1.0e-5f;
    float fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentShape = 1.80f;
    float fusionSplitPriorTriaxialNoBalancedCleanWindowMaxLongMidRatio = 1.35f;
    float fusionSplitPriorTriaxialNoBalancedCleanWindowMinMidShortRatio = 1.35f;
    float fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentDistanceBalance = 0.90f;
    float fusionSplitPriorTriaxialNoBalancedCleanWindowMaxRawScore = 8.0f;
    // Default-off safety guard for early Cell Lumen window-backed pairs.
    // A future window can repeat two internal bright texture peaks inside one
    // large cell, so it is not enough evidence by itself. When enabled, reject
    // weak positive-cost split pairs if the daughter bridge has no dark valley.
    bool fusionSplitPriorRejectWeakWindowNoValleyOverlapDuplicate = false;
    float fusionSplitPriorWeakWindowNoValleyMaxImageGain = 5000.0f;
    float fusionSplitPriorWeakWindowNoValleyMinOverlapCost = 4000.0f;
    float fusionSplitPriorWeakWindowNoValleyMaxBridgeGapWidth = 4.0f;
    float fusionSplitPriorWeakWindowNoValleyMinBridgeValleyRatio = 0.95f;
    // Default-off guard for f058-like future-backed internal texture splits.
    // Two persistent bright peaks can look window-supported, but if there is no
    // balanced daughter bonus and one bridge side is not a valley, this is still
    // one continuous parent body instead of a true division.
    bool fusionSplitPriorRejectWindowOneSidedNoValleyUnbalancedPairEnabled = false;
    int fusionSplitPriorWindowOneSidedNoValleyMinWindowBoth = 2;
    float fusionSplitPriorWindowOneSidedNoValleyMaxBalancedBonus = 1.0e-5f;
    float fusionSplitPriorWindowOneSidedNoValleyMinParentShape = 2.10f;
    float fusionSplitPriorWindowOneSidedNoValleyMaxBridgeGapWidth = 6.0f;
    float fusionSplitPriorWindowOneSidedNoValleyMinWorstValleyRatio = 1.0f;
    float fusionSplitPriorWindowOneSidedNoValleyMinImageGain = 0.0f;
    // Default-off guard for high-image-gain window-backed duplicates. Some
    // internal texture peaks lower the image term, but the split is still bad
    // because daughter overlap dominates and there is no dark bridge valley.
    bool fusionSplitPriorRejectWindowNoValleyOverlapDominatedDuplicate = false;
    int fusionSplitPriorWindowNoValleyOverlapDominatedMinWindowBoth = 2;
    float fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapCost = 20000.0f;
    float fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapToImageGainRatio = 1.05f;
    float fusionSplitPriorWindowNoValleyOverlapDominatedMaxBridgeGapWidth = 0.0f;
    float fusionSplitPriorWindowNoValleyOverlapDominatedMinBridgeValleyRatio = 0.95f;
    // Default-off guard for f097-like cases where the future window supports
    // a split, but the raw image gain is too small to pay for the soft geometry
    // penalties. This protects against persistent internal bright peaks being
    // promoted into a lineage split only because the positive gate allowance is
    // large in the middle-density profile.
    bool fusionSplitPriorRejectWindowSoftPenaltyPositiveSmallGainDuplicate = false;
    int fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinWindowBoth = 2;
    float fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMaxImageGain = 3000.0f;
    float fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinSoftPenaltyToImageGainRatio = 1.0f;
    float fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinGateDiff = 0.0f;
    // Default-off guard for a more specific early failure mode: the same
    // bright column inside one large cell survives in the future window as two
    // z-separated seeds. Keep the Cell Lumen candidates available, but reject
    // the lineage split when there is no dark bridge valley and the daughter
    // overlap cost is much larger than the raw image gain.
    bool fusionSplitPriorRejectSeedZColumnNoValleyOverlapDuplicate = false;
    float fusionSplitPriorSeedZColumnNoValleyMaxSeedLateralSeparation = 7.0f;
    float fusionSplitPriorSeedZColumnNoValleyMinSeedZDominance = 0.92f;
    int fusionSplitPriorSeedZColumnNoValleyMinWindowBoth = 2;
    float fusionSplitPriorSeedZColumnNoValleyMinOverlapCost = 20000.0f;
    float fusionSplitPriorSeedZColumnNoValleyMinOverlapToImageGainRatio = 3.0f;
    float fusionSplitPriorSeedZColumnNoValleyMaxBridgeGapWidth = 0.0f;
    float fusionSplitPriorSeedZColumnNoValleyMinBridgeValleyRatio = 0.95f;
    // Default-off guard for a later variant of the same z-column duplicate.
    // f043 had strong image gain and only one-step future support, so the older
    // overlap-dominated guard could not fire. This switch rejects the pair only
    // when the seed geometry is z-dominant and the bridge has no reliable dark
    // valley on either daughter side.
    bool fusionSplitPriorRejectWeakFutureSeedZColumnNoValleyDuplicate = false;
    float fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxSeedLateralSeparation = 10.0f;
    float fusionSplitPriorWeakFutureSeedZColumnNoValleyMinSeedZDominance = 0.92f;
    int fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowBoth = 1;
    int fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowMissing = 1;
    int fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxParentPersists = 0;
    float fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxBridgeGapWidth = 12.0f;
    float fusionSplitPriorWeakFutureSeedZColumnNoValleyMinWorstBridgeValleyRatio = 0.98f;
    float fusionSplitPriorWeakFutureSeedZColumnNoValleyMinBridgeValleyFromBright = 0.85f;
    bool fusionSplitPriorReanchorNonParentDuplicateToOtherDaughter = false;
    float fusionSplitPriorNonParentDuplicateReanchorMinImageGain = 5000.0f;
    float fusionSplitPriorNonParentDuplicateReanchorMaxBridgeValleyRatio = 0.50f;
    float fusionSplitPriorNonParentDuplicateReanchorMinBridgeGapWidth = 8.0f;
    float fusionSplitPriorNonParentDuplicateReanchorMinMove = 12.0f;
    float fusionSplitPriorNonParentDuplicateReanchorMinParentDistanceBalance = 0.60f;
    // A false CellLumen split often looks like "the old parent center is still
    // present, plus one nearby neighbor." These terms keep the prior score from
    // treating that pattern as a real division while still allowing asymmetric
    // true daughter pairs in dense embryo frames.
    float fusionSplitPriorMinDaughterParentDistance = 6.0f;
    float fusionSplitPriorMinDaughterParentDistanceRadiusScale = 0.35f;
    float fusionSplitPriorMinParentDistanceBalance = 0.35f;
    float fusionSplitPriorParentPersistencePenalty = 8.0f;
    float fusionSplitPriorNeighborClaimPenalty = 3.0f;
    float fusionSplitPriorNeighborClaimMargin = 2.0f;
    // Optional hard cap after the neighbor-claim score is computed. Use this
    // when a proposed daughter pair is close enough to a continuing neighbor
    // that the pair should not enter ranked split-prior selection at all.
    float fusionSplitPriorMaxNeighborClaimPenalty = -1.0f;
    int fusionSplitPriorDebugTopN = 25;
    bool fusionSplitPriorFallbackToClassicOnReject = true;
    bool fusionSplitPriorUseDedicatedCostGate = true;
    bool fusionSplitPriorUseImageCostGate = false;
    float fusionSplitPriorCost = 0.0f;
    float fusionSplitPriorCostFraction = 0.0f;
    float fusionSplitPriorMaxPositiveCostFraction = 0.012f;
    // A positive Lumen gate allowance is only trusted when the raw image
    // improvement is strong enough to justify the geometry/overlap penalty.
    // This keeps true dense-tissue splits from being rejected by overlap
    // alone, while blocking weak duplicate splits whose image gain is tiny.
    float fusionSplitPriorPositiveGateMinImageGain = 0.0f;
    float fusionSplitPriorPositiveGateMinImageGainPenaltyRatio = 0.0f;
    // Some true CellLumen splits slightly worsen raw image cost after PCA refit
    // because daughters are close and the raw embryo background is not black.
    // Only allow that small worsening when the previous parent is elongated
    // enough to look division-ready and the soft geometry penalty is small.
    float fusionSplitPriorPositiveGateElongatedParentMinShape = -1.0f;
    float fusionSplitPriorPositiveGateElongatedMaxRawWorsening = -1.0f;
    float fusionSplitPriorPositiveGateElongatedMaxSoftPenaltyFraction = -1.0f;
    float fusionSplitPriorPositiveGateElongatedMaxScore = -1.0f;
    // When the CellLumen path evaluates raw image cost only, a false split can
    // still look good in the image term while producing a huge overlap penalty.
    // Keep this as a separate raw-fusion gate so heavy-preprocess split_cost
    // behavior is not changed.
    float fusionSplitPriorMaxOverlapCostFraction = -1.0f;
    float fusionSplitPriorHighConfidenceMaxScore = 10.0f;
    float fusionSplitPriorHighConfidenceMaxOverlapCostFraction = -1.0f;
    // CellLumen prior centers are image-derived, not random split directions.
    // A low-score prior may be valid even when the daughter PCA short axes do
    // not align with the previous parent short axis. Negative keeps the normal
    // probability.split_axis_alignment_* behavior.
    float fusionSplitPriorHighConfidenceAxisAlignmentDegrees = -1.0f;
    float fusionSplitPriorDaughterVolumeScale = 0.68f;
    float fusionSplitPriorPrefilterMaxValleyRatio = 1.15f;
    float fusionSplitPriorBridgeMaxValleyRatio = 1.15f;
    // Optional CellLumen-prior-only bridge geometry gate. A negative value
    // disables it. When enabled, the two proposed daughter ellipsoids must
    // leave at least this much surface gap along the split axis; this prevents
    // splitting one bright cell core into two heavily overlapping daughters.
    float fusionSplitPriorMinBridgeGapWidth = -1.0f;
    float fusionSplitPriorMinEdgeBrightness = 0.025f;
    float fusionSplitPriorMaxDaughterOverlapFraction = 0.20f;
    // Soft gate mode for CellLumen split priors. These gates are evaluated
    // after daughter PCA refit. They should not reject a strong raw-intensity
    // split just because one geometry metric is slightly outside a fixed
    // threshold; instead they add a cost penalty and let the final raw image
    // gate decide. The hard limits below remain as biological impossibility
    // checks for extreme overlap or no visible valley.
    bool fusionSplitPriorSoftGateEnabled = false;
    float fusionSplitPriorSoftAxisPenaltyFraction = 0.03f;
    float fusionSplitPriorSoftDaughterOverlapPenaltyFraction = 0.12f;
    float fusionSplitPriorSoftValleyPenaltyFraction = 0.08f;
    float fusionSplitPriorSoftBridgeGapPenaltyFraction = 0.04f;
    float fusionSplitPriorSoftOverlapCostPenaltyWeight = 0.50f;
    bool fusionSplitPriorBridgeEvidenceWaivesOverlapSoftPenalty = false;
    float fusionSplitPriorHardMaxDaughterOverlapFraction = 0.80f;
    float fusionSplitPriorHardMaxValleyRatio = 2.0f;
    float fusionSplitPriorHardMaxOverlapCostFraction = 1.20f;
    float fusionSplitPriorMinPostRefitLateralSeparation = -1.0f;
    float fusionSplitPriorMinPostRefitLateralSeparationRadiusScale = 0.0f;
    float fusionSplitPriorMaxZDominanceForLowLateralSeparation = 0.85f;
    // Same-parent split-prior tie-breaker. When two CellLumen pairs have
    // nearly identical ranking scores, prefer the pair whose daughter axis is
    // less like a same-XY z-stack duplicate.
    float fusionSplitPriorZDominantTieBreakScoreMargin = 0.0f;
    float fusionSplitPriorZDominantTieBreakMinZDominance = 0.85f;
    float fusionSplitPriorZDominantTieBreakMaxLateralRadiusScale = 0.85f;
    bool fusionSplitPriorDynamicOverlapEnabled = false;
    float fusionSplitPriorLocalDensityRadiusScale = 2.50f;
    float fusionSplitPriorLocalDensityOverlapBonus = 0.035f;
    float fusionSplitPriorMaxDynamicDaughterOverlapFraction = 0.65f;
    bool fusionDensityMetricsEnabled = false;
    bool fusionDensityAdaptiveGateEnabled = false;
    bool fusionBrightnessAdaptiveGateEnabled = false;
    float fusionDensityMetricsRadiusScale = 2.50f;
    int fusionDensityMetricsK = 3;
    float fusionBrightnessMetricsRadiusScale = 1.0f;
    float fusionBrightnessMetricsShellScale = 1.55f;
    bool fusionSplitPriorSkipExistingCellBuriedCheck = true;
    bool fusionSplitPriorSkipNeighborBridgeCheck = false;
    int fusionSplitPriorBurnInIterations = 6;
    int fusionSplitPriorRefineIterations = 8;
    bool fusionSplitPriorPrepassFallbackEnabled = false;
    int fusionSplitPriorPrepassFallbackMaxPriors = 0;
    int fusionSplitPriorPrepassFallbackMinKeptPixels = 50000;
    bool fusionSplitPriorPrepassFallbackLowKeptRescueEnabled = false;
    int fusionSplitPriorPrepassFallbackLowKeptRescueMinKeptPixels = 45000;
    float fusionSplitPriorPrepassFallbackLowKeptRescueMinShape = 1.45f;
    float fusionSplitPriorPrepassFallbackLowKeptRescueMaxScore = 4.0f;
    bool fusionSplitPriorPrepassFallbackLowKeptRescueBypassShapeGateEnabled = false;
    float fusionSplitPriorPrepassFallbackMinShape = 1.20f;
    float fusionSplitPriorPrepassFallbackMinSeparationRadiusScale = 0.90f;
    float fusionSplitPriorPrepassFallbackMaxSeparationRadiusScale = 1.05f;
    float fusionSplitPriorPrepassFallbackParentClaimMargin = 8.0f;
    float fusionSplitPriorPrepassFallbackMaxScore = 8.0f;
    // The pre-pass fallback should only fill true CellLumen blind spots. If
    // CellLumen already found a parent pair but ranked it as unsafe because the
    // centers are better claimed by neighbors, do not resurrect that parent
    // through fallback.
    bool fusionSplitPriorPrepassFallbackRejectBadLumenParent = false;
    bool fusionSplitPriorPrepassFallbackRejectCollapsedCenterParent = false;
    float fusionSplitPriorPrepassFallbackBadLumenMaxScore = -1.0f;
    float fusionSplitPriorPrepassFallbackBadLumenMaxNeighborClaimPenalty = -1.0f;
    // Default-off rescue for late dense frames where the normal Cell Lumen
    // pair for a parent is marked unsafe, but image-grounded PCA still finds a
    // compact low-kept split. This keeps the broad bad-parent guard intact.
    bool fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueEnabled = false;
    int fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinKeptPixels = 45000;
    float fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinShape = 1.45f;
    float fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMaxScore = 4.0f;
    int fusionSplitPriorPrepassFallbackMinParentAgeFrames = 0;
    // If image-grounded PCA pulls one daughter far away from the original
    // snapshot split seeds, the PCA direction is probably contaminated by a
    // neighboring bright cloud. In that narrow case we can fall back to the
    // original snapshot seeds, then let the normal split path's burn-in,
    // PCA refit, valley, and cost gates decide. This is only for true
    // CellLumen blind spots; it does not reopen classic random split search.
    bool fusionSplitPriorPrepassFallbackUseSnapshotSeedOnLargeDrift = false;
    float fusionSplitPriorPrepassFallbackSeedMaxShift = 25.0f;
    float fusionSplitPriorPrepassFallbackSeedMinSeparationRadiusScale = 0.55f;
    float fusionSplitPriorPrepassFallbackSeedMaxSeparationRadiusScale = 0.95f;
    float fusionSplitPriorPrepassFallbackSeedMaxScore = 16.0f;
    float fusionSplitPriorPrepassFallbackSeedMinShape = 1.40f;
    // Snapshot-seed fallback is only trusted when daughter PCA refit remains
    // near the original snapshot geometry. Negative disables this gate.
    float fusionSplitPriorSnapshotSeedMaxRefitDrift = -1.0f;
    // Default-off sparse embryo waiver. In the first few C. elegans divisions,
    // Cell Lumen can give the right daughter evidence but the snapshot seed is
    // still near the parent center. PCA then has to move farther than the
    // normal drift guard. This keeps that wider allowance explicit in YAML.
    bool fusionSplitPriorSnapshotSeedEarlyRefitWaiverEnabled = false;
    float fusionSplitPriorSnapshotSeedEarlyRefitMaxDrift = -1.0f;
    float fusionSplitPriorSnapshotSeedEarlyRefitMinParentShape = 1.35f;
    float fusionSplitPriorSnapshotSeedEarlyRefitMinFinalAxisScale = 1.55f;
    float fusionSplitPriorSnapshotSeedEarlyRefitMinTotalGainFraction = 0.02f;
    // Default false preserves the historical random-with-replacement perturb
    // schedule. Sparse early frames can enable this so every live cell gets one
    // deterministic Cell Lumen guided continuation attempt before random picks.
    bool fusionPerturbVisitEachCellOnceEnabled = false;
    bool fusionReducePostSplitPerturbEnabled = false;
    int fusionPostSplitPerturbItersPerCell = 2;

    float maxCandidateMeanVoxelCount = -1.0f;
    float candidateCellCountWeight = 0.30f;
    float candidateMeanVoxelPenaltyWeight = 1.0f;
    float candidateNearPairPenaltyWeight = 1.50f;
    float candidatePercentilePreferenceWeight = 0.0f;
    int candidateOvergrowthAlwaysBelowFirstCount = -1;
    int candidateOvergrowthMinFirstCount = -1;
    float maxCandidateCountGrowthFromFirst = -1.0f;
    float candidateOvergrowthPenaltyWeight = 0.0f;

    void explodeConfig(const YAML::Node& node) {
        if (!node) return;
        if (node["enabled"]) enabled = node["enabled"].as<bool>();
        if (const YAML::Node n = node["output"]) {
            if (n["previewImagesEnabled"]) output.previewImagesEnabled = n["previewImagesEnabled"].as<bool>();
            if (n["ellipsoidOnly"]) output.ellipsoidOnly = n["ellipsoidOnly"].as<bool>();
        }
        if (const YAML::Node n = node["neuralController"]) {
            // Validate the policy before applying this controller block.
            if (n["ambiguousDomainProbePolicy"]) {
                const std::string policy = n["ambiguousDomainProbePolicy"].as<std::string>();
                if (policy != "eligible_soft_winner_v1" && policy != "ambiguous_default_range_v1")
                    throw std::runtime_error("Unsupported neural ambiguousDomainProbePolicy");
                neuralController.ambiguousDomainProbePolicy = policy;
            }
            if (n["enabled"]) neuralController.enabled = n["enabled"].as<bool>();
            if (n["allowAmbiguousDomainProbe"]) neuralController.allowAmbiguousDomainProbe = n["allowAmbiguousDomainProbe"].as<bool>();
            if (n["responseSchema"]) {
                const int version = n["responseSchema"].as<int>();
                if (version != 1 && version != 2) throw std::runtime_error("Unsupported neural responseSchema");
                neuralController.responseSchema = version;
            }
            if (n["eligibleProfile"]) neuralController.eligibleProfile = n["eligibleProfile"].as<std::string>();
            if (n["pythonPath"]) neuralController.pythonPath = n["pythonPath"].as<std::string>();
            if (n["runtimePath"]) neuralController.runtimePath = n["runtimePath"].as<std::string>();
            if (n["runtimeSha256"]) neuralController.runtimeSha256 = n["runtimeSha256"].as<std::string>();
            if (n["packageManifestPath"]) neuralController.packageManifestPath = n["packageManifestPath"].as<std::string>();
            if (n["packageManifestSha256"]) neuralController.packageManifestSha256 = n["packageManifestSha256"].as<std::string>();
            if (n["checkpointPath"]) neuralController.checkpointPath = n["checkpointPath"].as<std::string>();
            if (n["checkpointSha256"]) neuralController.checkpointSha256 = n["checkpointSha256"].as<std::string>();
            if (n["normalizerPath"]) neuralController.normalizerPath = n["normalizerPath"].as<std::string>();
            if (n["normalizerSha256"]) neuralController.normalizerSha256 = n["normalizerSha256"].as<std::string>();
            if (n["endpointMarkerPath"]) neuralController.endpointMarkerPath = n["endpointMarkerPath"].as<std::string>();
            if (n["endpointMarkerSha256"]) neuralController.endpointMarkerSha256 = n["endpointMarkerSha256"].as<std::string>();
            if (n["ledgerPath"]) neuralController.ledgerPath = n["ledgerPath"].as<std::string>();
            if (n["ledgerSha256"]) neuralController.ledgerSha256 = n["ledgerSha256"].as<std::string>();
            if (n["shapeSettingsPath"]) neuralController.shapeSettingsPath = n["shapeSettingsPath"].as<std::string>();
            if (n["shapeSettingsSha256"]) neuralController.shapeSettingsSha256 = n["shapeSettingsSha256"].as<std::string>();
            if (n["trainingDomainPath"]) neuralController.trainingDomainPath = n["trainingDomainPath"].as<std::string>();
            if (n["trainingDomainSha256"]) neuralController.trainingDomainSha256 = n["trainingDomainSha256"].as<std::string>();
            if (n["timeoutSeconds"]) neuralController.timeoutSeconds = n["timeoutSeconds"].as<int>();
            if (n["internalZScale"]) neuralController.internalZScale = n["internalZScale"].as<float>();
            if (n["physicalZScale"]) neuralController.physicalZScale = n["physicalZScale"].as<float>();
        }

        if (node["legacyDatasetPathInferenceDisabled"]) legacyDatasetPathInferenceDisabled = node["legacyDatasetPathInferenceDisabled"].as<bool>();
        if (node["percentiles"] && node["percentiles"].IsSequence()) {
            percentiles.clear();
            for (const auto &value : node["percentiles"]) {
                percentiles.push_back(value.as<float>());
            }
        }
        if (node["geometricCenterBlend"]) geometricCenterBlend = node["geometricCenterBlend"].as<float>();

        if (node["minComponentVoxels"]) minComponentVoxels = node["minComponentVoxels"].as<int>();
        if (node["minHighSeedVoxels"]) minHighSeedVoxels = node["minHighSeedVoxels"].as<int>();
        if (node["seedMergeDistance"]) seedMergeDistance = node["seedMergeDistance"].as<float>();
        if (node["adaptiveSeedMergeEnabled"]) adaptiveSeedMergeEnabled = node["adaptiveSeedMergeEnabled"].as<bool>();
        if (node["adaptiveSeedMergeModerateHighSeedCount"]) adaptiveSeedMergeModerateHighSeedCount = node["adaptiveSeedMergeModerateHighSeedCount"].as<int>();
        if (node["adaptiveSeedMergeDenseHighSeedCount"]) adaptiveSeedMergeDenseHighSeedCount = node["adaptiveSeedMergeDenseHighSeedCount"].as<int>();
        if (node["adaptiveSeedMergeModerateDistance"]) adaptiveSeedMergeModerateDistance = node["adaptiveSeedMergeModerateDistance"].as<float>();
        if (node["adaptiveSeedMergeDenseDistance"]) adaptiveSeedMergeDenseDistance = node["adaptiveSeedMergeDenseDistance"].as<float>();
        if (node["seedMergeUseScaledZ"]) seedMergeUseScaledZ = node["seedMergeUseScaledZ"].as<bool>();
        if (node["seedSplitSeparation"]) seedSplitSeparation = node["seedSplitSeparation"].as<float>();
        if (node["dedupDistance"]) dedupDistance = node["dedupDistance"].as<float>();
        if (node["dedupRadiusScale"]) dedupRadiusScale = node["dedupRadiusScale"].as<float>();
        if (node["adaptiveDedupEnabled"]) adaptiveDedupEnabled = node["adaptiveDedupEnabled"].as<bool>();
        if (node["adaptiveDedupModerateHighSeedCount"]) adaptiveDedupModerateHighSeedCount = node["adaptiveDedupModerateHighSeedCount"].as<int>();
        if (node["adaptiveDedupDenseHighSeedCount"]) adaptiveDedupDenseHighSeedCount = node["adaptiveDedupDenseHighSeedCount"].as<int>();
        if (node["adaptiveDedupModerateDistance"]) adaptiveDedupModerateDistance = node["adaptiveDedupModerateDistance"].as<float>();
        if (node["adaptiveDedupModerateRadiusScale"]) adaptiveDedupModerateRadiusScale = node["adaptiveDedupModerateRadiusScale"].as<float>();
        if (node["adaptiveDedupDenseDistance"]) adaptiveDedupDenseDistance = node["adaptiveDedupDenseDistance"].as<float>();
        if (node["adaptiveDedupDenseRadiusScale"]) adaptiveDedupDenseRadiusScale = node["adaptiveDedupDenseRadiusScale"].as<float>();
        if (node["fragmentMergeEnabled"]) fragmentMergeEnabled = node["fragmentMergeEnabled"].as<bool>();
        if (node["fragmentMergeMaxInputCells"]) fragmentMergeMaxInputCells = node["fragmentMergeMaxInputCells"].as<int>();
        if (node["fragmentMergeSparseMinDistance"]) fragmentMergeSparseMinDistance = node["fragmentMergeSparseMinDistance"].as<float>();
        if (node["fragmentMergeSparseMajorScale"]) fragmentMergeSparseMajorScale = node["fragmentMergeSparseMajorScale"].as<float>();
        if (node["fragmentMergeModerateMinDistance"]) fragmentMergeModerateMinDistance = node["fragmentMergeModerateMinDistance"].as<float>();
        if (node["fragmentMergeModerateMajorScale"]) fragmentMergeModerateMajorScale = node["fragmentMergeModerateMajorScale"].as<float>();
        if (node["allowSeededSplitInSparseField"]) allowSeededSplitInSparseField = node["allowSeededSplitInSparseField"].as<bool>();
        if (node["seededSplitMaxMajorRadius"]) seededSplitMaxMajorRadius = node["seededSplitMaxMajorRadius"].as<float>();
        if (node["seededSplitMinSeedBalance"]) seededSplitMinSeedBalance = node["seededSplitMinSeedBalance"].as<float>();
        if (node["seededSplitMinSeedSeparation"]) seededSplitMinSeedSeparation = node["seededSplitMinSeedSeparation"].as<float>();
        if (node["seededSplitUseScaled3DSeparation"]) seededSplitUseScaled3DSeparation = node["seededSplitUseScaled3DSeparation"].as<bool>();
        if (node["seededSplitMinScaled3DSeparation"]) seededSplitMinScaled3DSeparation = node["seededSplitMinScaled3DSeparation"].as<float>();
        if (node["seededSplitMinScaledZSeparation"]) seededSplitMinScaledZSeparation = node["seededSplitMinScaledZSeparation"].as<float>();

        if (node["useScaledVoxelVolumeForRadius"]) useScaledVoxelVolumeForRadius = node["useScaledVoxelVolumeForRadius"].as<bool>();
        if (node["radiusInflationScale"]) radiusInflationScale = node["radiusInflationScale"].as<float>();
        if (node["preserveOutputXyRadiusOrderEnabled"]) preserveOutputXyRadiusOrderEnabled = node["preserveOutputXyRadiusOrderEnabled"].as<bool>();
        if (node["zCenterOffsetScaled"]) zCenterOffsetScaled = node["zCenterOffsetScaled"].as<float>();
        if (node["minOutputMajorRadius"]) minOutputMajorRadius = node["minOutputMajorRadius"].as<float>();
        if (node["minOutputBRadius"]) minOutputBRadius = node["minOutputBRadius"].as<float>();
        if (node["minOutputMinorRadius"]) minOutputMinorRadius = node["minOutputMinorRadius"].as<float>();
        if (node["maxOutputMajorRadius"]) maxOutputMajorRadius = node["maxOutputMajorRadius"].as<float>();
        if (node["maxOutputBRadius"]) maxOutputBRadius = node["maxOutputBRadius"].as<float>();
        if (node["maxOutputMinorRadius"]) maxOutputMinorRadius = node["maxOutputMinorRadius"].as<float>();
        if (node["minOutputCenterX"]) minOutputCenterX = node["minOutputCenterX"].as<float>();
        if (node["maxOutputCenterX"]) maxOutputCenterX = node["maxOutputCenterX"].as<float>();
        if (node["minOutputCenterY"]) minOutputCenterY = node["minOutputCenterY"].as<float>();
        if (node["maxOutputCenterY"]) maxOutputCenterY = node["maxOutputCenterY"].as<float>();
        if (node["minOutputCenterZScaled"]) minOutputCenterZScaled = node["minOutputCenterZScaled"].as<float>();
        if (node["maxOutputCenterZScaled"]) maxOutputCenterZScaled = node["maxOutputCenterZScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryEnabled"]) adaptiveAcquisitionBoundaryEnabled = node["adaptiveAcquisitionBoundaryEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryLowQuantile"]) adaptiveAcquisitionBoundaryLowQuantile = node["adaptiveAcquisitionBoundaryLowQuantile"].as<float>();
        if (node["adaptiveAcquisitionBoundaryThresholdBlend"]) adaptiveAcquisitionBoundaryThresholdBlend = node["adaptiveAcquisitionBoundaryThresholdBlend"].as<float>();
        if (node["adaptiveAcquisitionBoundaryMinStableRun"]) adaptiveAcquisitionBoundaryMinStableRun = node["adaptiveAcquisitionBoundaryMinStableRun"].as<int>();
        if (node["adaptiveAcquisitionBoundaryMinDetectedSides"]) adaptiveAcquisitionBoundaryMinDetectedSides = node["adaptiveAcquisitionBoundaryMinDetectedSides"].as<int>();
        if (node["adaptiveAcquisitionBoundaryInsetSigmaScale"]) adaptiveAcquisitionBoundaryInsetSigmaScale = node["adaptiveAcquisitionBoundaryInsetSigmaScale"].as<float>();
        if (node["adaptiveAcquisitionBoundaryDisableCountWatershedPreference"]) adaptiveAcquisitionBoundaryDisableCountWatershedPreference = node["adaptiveAcquisitionBoundaryDisableCountWatershedPreference"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryZProfileAdaptationEnabled"]) adaptiveAcquisitionBoundaryZProfileAdaptationEnabled = node["adaptiveAcquisitionBoundaryZProfileAdaptationEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryZProfileDisableBlend"]) adaptiveAcquisitionBoundaryZProfileDisableBlend = node["adaptiveAcquisitionBoundaryZProfileDisableBlend"].as<float>();
        if (node["adaptiveAcquisitionBoundaryZProfileHalfWindowScaled"]) adaptiveAcquisitionBoundaryZProfileHalfWindowScaled = node["adaptiveAcquisitionBoundaryZProfileHalfWindowScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryZProfileMaxShiftScaled"]) adaptiveAcquisitionBoundaryZProfileMaxShiftScaled = node["adaptiveAcquisitionBoundaryZProfileMaxShiftScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryZProfileMinScoreFraction"]) adaptiveAcquisitionBoundaryZProfileMinScoreFraction = node["adaptiveAcquisitionBoundaryZProfileMinScoreFraction"].as<float>();
        if (node["adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices"]) adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices = node["adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices"].as<float>();
        if (node["adaptiveAcquisitionBoundaryZProfileMinValleyProminence"]) adaptiveAcquisitionBoundaryZProfileMinValleyProminence = node["adaptiveAcquisitionBoundaryZProfileMinValleyProminence"].as<float>();
        if (node["adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled"]) adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled = node["adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryZProfileAddParentCopyEnabled"]) adaptiveAcquisitionBoundaryZProfileAddParentCopyEnabled = node["adaptiveAcquisitionBoundaryZProfileAddParentCopyEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryLowRescueDisableBlend"]) adaptiveAcquisitionBoundaryLowRescueDisableBlend = node["adaptiveAcquisitionBoundaryLowRescueDisableBlend"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLowRescueMinVoxels"]) adaptiveAcquisitionBoundaryLowRescueMinVoxels = node["adaptiveAcquisitionBoundaryLowRescueMinVoxels"].as<int>();
        if (node["adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels"]) adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels = node["adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels"].as<int>();
        if (node["adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell"]) adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell = node["adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLowRescueMaxAdded"]) adaptiveAcquisitionBoundaryLowRescueMaxAdded = node["adaptiveAcquisitionBoundaryLowRescueMaxAdded"].as<int>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapEnabled"]) adaptiveAcquisitionBoundaryLocalPeakSnapEnabled = node["adaptiveAcquisitionBoundaryLocalPeakSnapEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY"]) adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY = node["adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled"]) adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled = node["adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY"]) adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY = node["adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled"]) adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled = node["adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled"]) adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled = node["adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled"]) adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled = node["adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled"]) adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled = node["adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled"]) adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled = node["adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryLocalRefineLowTailRadius"]) adaptiveAcquisitionBoundaryLocalRefineLowTailRadius = node["adaptiveAcquisitionBoundaryLocalRefineLowTailRadius"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLocalRefineHighTailRadius"]) adaptiveAcquisitionBoundaryLocalRefineHighTailRadius = node["adaptiveAcquisitionBoundaryLocalRefineHighTailRadius"].as<float>();
        if (node["adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled"]) adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled = node["adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel"]) adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel = node["adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel"].as<float>();
        if (node["adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel"]) adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel = node["adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel"].as<float>();
        if (node["adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence"]) adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence = node["adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence"].as<float>();
        if (node["adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence"]) adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence = node["adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence"].as<float>();
        if (node["adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled"]) adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled = node["adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence"]) adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence = node["adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence"].as<float>();
        if (node["adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale"]) adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale = node["adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale"].as<float>();
        if (node["adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale"]) adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale = node["adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale"].as<float>();
        if (node["adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled"]) adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled = node["adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale"]) adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale = node["adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale"].as<float>();
        if (node["adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio"]) adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio = node["adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio"].as<float>();
        if (node["adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction"]) adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction = node["adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction"].as<float>();
        if (node["adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries"]) adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries = node["adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries"].as<int>();
        if (node["adaptiveAcquisitionBoundaryMinOutputCenterZScaled"]) adaptiveAcquisitionBoundaryMinOutputCenterZScaled = node["adaptiveAcquisitionBoundaryMinOutputCenterZScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryPercentileConsensusRescueEnabled"]) adaptiveAcquisitionBoundaryPercentileConsensusRescueEnabled = node["adaptiveAcquisitionBoundaryPercentileConsensusRescueEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryPercentileConsensusMinSupport"]) adaptiveAcquisitionBoundaryPercentileConsensusMinSupport = node["adaptiveAcquisitionBoundaryPercentileConsensusMinSupport"].as<int>();
        if (node["adaptiveAcquisitionBoundaryPercentileConsensusClusterDistance"]) adaptiveAcquisitionBoundaryPercentileConsensusClusterDistance = node["adaptiveAcquisitionBoundaryPercentileConsensusClusterDistance"].as<float>();
        if (node["adaptiveAcquisitionBoundaryPercentileConsensusMinCenterDistance"]) adaptiveAcquisitionBoundaryPercentileConsensusMinCenterDistance = node["adaptiveAcquisitionBoundaryPercentileConsensusMinCenterDistance"].as<float>();
        if (node["adaptiveAcquisitionBoundaryPercentileConsensusMaxAdded"]) adaptiveAcquisitionBoundaryPercentileConsensusMaxAdded = node["adaptiveAcquisitionBoundaryPercentileConsensusMaxAdded"].as<int>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakReanchorEnabled"]) adaptiveAcquisitionBoundaryRelationalPeakReanchorEnabled = node["adaptiveAcquisitionBoundaryRelationalPeakReanchorEnabled"].as<bool>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakRadiusXy"]) adaptiveAcquisitionBoundaryRelationalPeakRadiusXy = node["adaptiveAcquisitionBoundaryRelationalPeakRadiusXy"].as<float>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakRadiusZSlices"]) adaptiveAcquisitionBoundaryRelationalPeakRadiusZSlices = node["adaptiveAcquisitionBoundaryRelationalPeakRadiusZSlices"].as<int>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakBoundaryMarginSlices"]) adaptiveAcquisitionBoundaryRelationalPeakBoundaryMarginSlices = node["adaptiveAcquisitionBoundaryRelationalPeakBoundaryMarginSlices"].as<float>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakPairMaxXy"]) adaptiveAcquisitionBoundaryRelationalPeakPairMaxXy = node["adaptiveAcquisitionBoundaryRelationalPeakPairMaxXy"].as<float>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakPairMinZScaled"]) adaptiveAcquisitionBoundaryRelationalPeakPairMinZScaled = node["adaptiveAcquisitionBoundaryRelationalPeakPairMinZScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakPairMaxZScaled"]) adaptiveAcquisitionBoundaryRelationalPeakPairMaxZScaled = node["adaptiveAcquisitionBoundaryRelationalPeakPairMaxZScaled"].as<float>();
        if (node["adaptiveAcquisitionBoundaryRelationalPeakMaxMoveScaled"]) adaptiveAcquisitionBoundaryRelationalPeakMaxMoveScaled = node["adaptiveAcquisitionBoundaryRelationalPeakMaxMoveScaled"].as<float>();
        if (node["signalDensityAdaptationEnabled"]) signalDensityAdaptationEnabled = node["signalDensityAdaptationEnabled"].as<bool>();
        if (node["signalDensityIntensityThreshold"]) signalDensityIntensityThreshold = node["signalDensityIntensityThreshold"].as<float>();
        if (node["signalDensityLowFraction"]) signalDensityLowFraction = node["signalDensityLowFraction"].as<float>();
        if (node["signalDensityHighFraction"]) signalDensityHighFraction = node["signalDensityHighFraction"].as<float>();
        if (node["signalDensityDenseMinVoxels"]) signalDensityDenseMinVoxels = node["signalDensityDenseMinVoxels"].as<int>();
        if (node["signalDensityDenseLowRescueMaxAdded"]) signalDensityDenseLowRescueMaxAdded = node["signalDensityDenseLowRescueMaxAdded"].as<int>();
        if (node["signalDensityDenseLowRescueMinDistance"]) signalDensityDenseLowRescueMinDistance = node["signalDensityDenseLowRescueMinDistance"].as<float>();
        if (node["signalDensityDenseLowRescueClusterDistance"]) signalDensityDenseLowRescueClusterDistance = node["signalDensityDenseLowRescueClusterDistance"].as<float>();
        if (node["signalDensityDenseFinalDuplicateMergeDistance"]) signalDensityDenseFinalDuplicateMergeDistance = node["signalDensityDenseFinalDuplicateMergeDistance"].as<float>();
        if (node["signalDensityDenseFinalLocalRefineRadius"]) signalDensityDenseFinalLocalRefineRadius = node["signalDensityDenseFinalLocalRefineRadius"].as<float>();
        if (node["signalDensityDensePostRefineDuplicateMergeDistance"]) signalDensityDensePostRefineDuplicateMergeDistance = node["signalDensityDensePostRefineDuplicateMergeDistance"].as<float>();
        if (node["signalDensityDenseClusterCollapseLinkDistance"]) signalDensityDenseClusterCollapseLinkDistance = node["signalDensityDenseClusterCollapseLinkDistance"].as<float>();
        if (node["signalDensityDisableLowRescueAtBlend"]) signalDensityDisableLowRescueAtBlend = node["signalDensityDisableLowRescueAtBlend"].as<float>();
        if (node["signalDensityDisableBrightPairRescueAtBlend"]) signalDensityDisableBrightPairRescueAtBlend = node["signalDensityDisableBrightPairRescueAtBlend"].as<float>();
        if (node["signalDensityDisableClusterCollapseAtBlend"]) signalDensityDisableClusterCollapseAtBlend = node["signalDensityDisableClusterCollapseAtBlend"].as<float>();
        if (node["signalDensityDisableFinalZProfileRescueAtBlend"]) signalDensityDisableFinalZProfileRescueAtBlend = node["signalDensityDisableFinalZProfileRescueAtBlend"].as<float>();
        if (node["signalTailRoutingEnabled"]) signalTailRoutingEnabled = node["signalTailRoutingEnabled"].as<bool>();
        if (node["signalTailReferenceQuantile"]) signalTailReferenceQuantile = node["signalTailReferenceQuantile"].as<float>();
        if (node["signalTailRatioLow"]) signalTailRatioLow = node["signalTailRatioLow"].as<float>();
        if (node["signalTailRatioHigh"]) signalTailRatioHigh = node["signalTailRatioHigh"].as<float>();
        if (node["signalTailDenseHighFraction"]) signalTailDenseHighFraction = node["signalTailDenseHighFraction"].as<float>();
        if (node["signalTailDenseFinalDuplicateMergeDistance"]) signalTailDenseFinalDuplicateMergeDistance = node["signalTailDenseFinalDuplicateMergeDistance"].as<float>();
        if (node["signalTailDensePostRefineDuplicateMergeDistance"]) signalTailDensePostRefineDuplicateMergeDistance = node["signalTailDensePostRefineDuplicateMergeDistance"].as<float>();
        if (node["signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend"]) signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend = node["signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend"].as<float>();
        if (node["signalTailEnableFinalDominatedDuplicateFilterAtBlend"]) signalTailEnableFinalDominatedDuplicateFilterAtBlend = node["signalTailEnableFinalDominatedDuplicateFilterAtBlend"].as<float>();
        if (node["signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend"]) signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend = node["signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend"].as<float>();
        if (node["signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio"]) signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio = node["signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio"].as<float>();
        if (node["signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio"]) signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio = node["signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio"].as<float>();
        if (node["signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio"]) signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio = node["signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio"].as<float>();
        if (node["signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio"]) signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio = node["signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio"].as<float>();
        if (node["signalTailConnectedBodyAdaptationMinBlend"]) signalTailConnectedBodyAdaptationMinBlend = node["signalTailConnectedBodyAdaptationMinBlend"].as<float>();
        if (node["signalDensitySeededWatershedAdaptationEnabled"]) signalDensitySeededWatershedAdaptationEnabled = node["signalDensitySeededWatershedAdaptationEnabled"].as<bool>();
        if (node["signalDensityDenseSeededWatershedMinSeedDistance"]) signalDensityDenseSeededWatershedMinSeedDistance = node["signalDensityDenseSeededWatershedMinSeedDistance"].as<float>();
        if (node["signalDensityDenseSeededWatershedCloseSeedMinDistance"]) signalDensityDenseSeededWatershedCloseSeedMinDistance = node["signalDensityDenseSeededWatershedCloseSeedMinDistance"].as<float>();
        if (node["signalDensityDenseSeededWatershedMinValleyDrop"]) signalDensityDenseSeededWatershedMinValleyDrop = node["signalDensityDenseSeededWatershedMinValleyDrop"].as<float>();
        if (node["signalDensityDenseSeededWatershedSignalSigma"]) signalDensityDenseSeededWatershedSignalSigma = node["signalDensityDenseSeededWatershedSignalSigma"].as<float>();
        if (node["signalDensityBiologicalContrastAdaptationEnabled"]) signalDensityBiologicalContrastAdaptationEnabled = node["signalDensityBiologicalContrastAdaptationEnabled"].as<bool>();
        if (node["signalDensityDenseMinTop10MinusShell"]) signalDensityDenseMinTop10MinusShell = node["signalDensityDenseMinTop10MinusShell"].as<float>();
        if (node["signalDensityDenseMinMeanMinusShell"]) signalDensityDenseMinMeanMinusShell = node["signalDensityDenseMinMeanMinusShell"].as<float>();
        if (node["signalDensityBiologicalVoxelAdaptationEnabled"]) signalDensityBiologicalVoxelAdaptationEnabled = node["signalDensityBiologicalVoxelAdaptationEnabled"].as<bool>();
        if (node["signalDensityDenseMinBiologicalVoxelCount"]) signalDensityDenseMinBiologicalVoxelCount = node["signalDensityDenseMinBiologicalVoxelCount"].as<int>();
        if (node["signalDensityFinalLocalRefineAdaptationEnabled"]) signalDensityFinalLocalRefineAdaptationEnabled = node["signalDensityFinalLocalRefineAdaptationEnabled"].as<bool>();
        if (node["signalDensityDenseFinalLocalRefineQuantile"]) signalDensityDenseFinalLocalRefineQuantile = node["signalDensityDenseFinalLocalRefineQuantile"].as<float>();
        if (node["signalDensityDenseFinalLocalRefineBlend"]) signalDensityDenseFinalLocalRefineBlend = node["signalDensityDenseFinalLocalRefineBlend"].as<float>();
        if (node["signalDensityDenseFinalLocalRefineZBlend"]) signalDensityDenseFinalLocalRefineZBlend = node["signalDensityDenseFinalLocalRefineZBlend"].as<float>();
        if (node["signalDensityFinalImageShapeAdaptationEnabled"]) signalDensityFinalImageShapeAdaptationEnabled = node["signalDensityFinalImageShapeAdaptationEnabled"].as<bool>();
        if (node["signalDensityDenseFinalImageShapeRadiusSigmaScale"]) signalDensityDenseFinalImageShapeRadiusSigmaScale = node["signalDensityDenseFinalImageShapeRadiusSigmaScale"].as<float>();
        if (node["signalDensityFinalDuplicateCleanupAdaptationEnabled"]) signalDensityFinalDuplicateCleanupAdaptationEnabled = node["signalDensityFinalDuplicateCleanupAdaptationEnabled"].as<bool>();
        if (node["signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment"]) signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment = node["signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment"].as<float>();
        if (node["signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend"]) signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend = node["signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend"].as<float>();
        if (node["signalDensityEnableFinalDominatedDuplicateFilterAtBlend"]) signalDensityEnableFinalDominatedDuplicateFilterAtBlend = node["signalDensityEnableFinalDominatedDuplicateFilterAtBlend"].as<float>();
        if (node["signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend"]) signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend = node["signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend"].as<float>();
        if (node["signalDensityFinalConnectedBodyMergeAdaptationEnabled"]) signalDensityFinalConnectedBodyMergeAdaptationEnabled = node["signalDensityFinalConnectedBodyMergeAdaptationEnabled"].as<bool>();
        if (node["signalDensityFinalConnectedBodyMergeMinRawDensityRatio"]) signalDensityFinalConnectedBodyMergeMinRawDensityRatio = node["signalDensityFinalConnectedBodyMergeMinRawDensityRatio"].as<float>();
        if (node["signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio"]) signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio = node["signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio"].as<float>();
        if (node["finalConnectedBodyMergeEnabled"]) finalConnectedBodyMergeEnabled = node["finalConnectedBodyMergeEnabled"].as<bool>();
        if (node["finalConnectedBodyMergeDiagnosticOnly"]) finalConnectedBodyMergeDiagnosticOnly = node["finalConnectedBodyMergeDiagnosticOnly"].as<bool>();
        if (node["finalConnectedBodyMergePreserveReanchoredPairs"]) finalConnectedBodyMergePreserveReanchoredPairs = node["finalConnectedBodyMergePreserveReanchoredPairs"].as<bool>();
        if (node["finalConnectedBodyMergeMaxLowDensityFractionRatio"]) finalConnectedBodyMergeMaxLowDensityFractionRatio = node["finalConnectedBodyMergeMaxLowDensityFractionRatio"].as<float>();
        if (node["finalConnectedBodyMergeMaxCenterDistanceRatio"]) finalConnectedBodyMergeMaxCenterDistanceRatio = node["finalConnectedBodyMergeMaxCenterDistanceRatio"].as<float>();
        if (node["finalConnectedBodyMergeMaxDirectionalDistanceRatio"]) finalConnectedBodyMergeMaxDirectionalDistanceRatio = node["finalConnectedBodyMergeMaxDirectionalDistanceRatio"].as<float>();
        if (node["finalConnectedBodyMergePeakOwnershipTolerance"]) finalConnectedBodyMergePeakOwnershipTolerance = node["finalConnectedBodyMergePeakOwnershipTolerance"].as<float>();
        if (node["finalConnectedBodyMergeSignalSigmaXY"]) finalConnectedBodyMergeSignalSigmaXY = node["finalConnectedBodyMergeSignalSigmaXY"].as<float>();
        if (node["finalConnectedBodyMergeSignalSigmaZ"]) finalConnectedBodyMergeSignalSigmaZ = node["finalConnectedBodyMergeSignalSigmaZ"].as<float>();
        if (node["finalConnectedBodyMergeBackgroundQuantile"]) finalConnectedBodyMergeBackgroundQuantile = node["finalConnectedBodyMergeBackgroundQuantile"].as<float>();
        if (node["finalConnectedBodyMergeConnectivityRatio"]) finalConnectedBodyMergeConnectivityRatio = node["finalConnectedBodyMergeConnectivityRatio"].as<float>();
        if (node["finalConnectedBodyMergeMinBridgeVoxels"]) finalConnectedBodyMergeMinBridgeVoxels = node["finalConnectedBodyMergeMinBridgeVoxels"].as<int>();
        if (node["finalConnectedBodyMergeAdaptiveBridgeGateEnabled"]) finalConnectedBodyMergeAdaptiveBridgeGateEnabled = node["finalConnectedBodyMergeAdaptiveBridgeGateEnabled"].as<bool>();
        if (node["finalConnectedBodyMergeMinBridgeAreaToSeparationRatio"]) finalConnectedBodyMergeMinBridgeAreaToSeparationRatio = node["finalConnectedBodyMergeMinBridgeAreaToSeparationRatio"].as<float>();
        if (node["finalConnectedBodyMergeDistinctPeakVetoEnabled"]) finalConnectedBodyMergeDistinctPeakVetoEnabled = node["finalConnectedBodyMergeDistinctPeakVetoEnabled"].as<bool>();
        if (node["finalConnectedBodyMergeVetoMinRawDensityRatio"]) finalConnectedBodyMergeVetoMinRawDensityRatio = node["finalConnectedBodyMergeVetoMinRawDensityRatio"].as<float>();
        if (node["finalConnectedBodyMergeVetoMaxRawDensityRatio"]) finalConnectedBodyMergeVetoMaxRawDensityRatio = node["finalConnectedBodyMergeVetoMaxRawDensityRatio"].as<float>();
        if (node["finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled"]) finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled = node["finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled"].as<bool>();
        if (node["finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio"]) finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio = node["finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio"].as<float>();
        if (node["finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled"]) finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled = node["finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled"].as<bool>();
        if (node["finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio"]) finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio = node["finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio"].as<float>();
        if (node["finalConnectedBodyMergeOwnedPeakValleyVetoEnabled"]) finalConnectedBodyMergeOwnedPeakValleyVetoEnabled = node["finalConnectedBodyMergeOwnedPeakValleyVetoEnabled"].as<bool>();
        if (node["finalConnectedBodyMergeOwnedPeakValleyMaxRatio"]) finalConnectedBodyMergeOwnedPeakValleyMaxRatio = node["finalConnectedBodyMergeOwnedPeakValleyMaxRatio"].as<float>();
        if (node["finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation"]) finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation = node["finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation"].as<float>();
        if (node["finalConnectedBodyMergeCentroidThresholdRatio"]) finalConnectedBodyMergeCentroidThresholdRatio = node["finalConnectedBodyMergeCentroidThresholdRatio"].as<float>();
        if (node["finalConnectedBodyMergeMaxCenterMoveRadiusRatio"]) finalConnectedBodyMergeMaxCenterMoveRadiusRatio = node["finalConnectedBodyMergeMaxCenterMoveRadiusRatio"].as<float>();
        if (node["finalImageShapeRefineEnabled"]) finalImageShapeRefineEnabled = node["finalImageShapeRefineEnabled"].as<bool>();
        if (node["finalImageShapeOutputVoxelZScale"]) finalImageShapeOutputVoxelZScale = node["finalImageShapeOutputVoxelZScale"].as<float>();
        if (node["finalImageShapeMaskRadiusScale"]) finalImageShapeMaskRadiusScale = node["finalImageShapeMaskRadiusScale"].as<float>();
        if (node["finalImageShapeThresholdQuantile"]) finalImageShapeThresholdQuantile = node["finalImageShapeThresholdQuantile"].as<float>();
        if (node["finalImageShapeWeightExponent"]) finalImageShapeWeightExponent = node["finalImageShapeWeightExponent"].as<float>();
        if (node["finalImageShapeRadiusSigmaScale"]) finalImageShapeRadiusSigmaScale = node["finalImageShapeRadiusSigmaScale"].as<float>();
        if (node["finalImageShapeMinVoxels"]) finalImageShapeMinVoxels = node["finalImageShapeMinVoxels"].as<int>();
        if (node["finalImageShapeMinRadiusRatio"]) finalImageShapeMinRadiusRatio = node["finalImageShapeMinRadiusRatio"].as<float>();
        if (node["finalImageShapeMaxRadiusRatio"]) finalImageShapeMaxRadiusRatio = node["finalImageShapeMaxRadiusRatio"].as<float>();
        if (node["finalImageShapePostConnectedBodyMergeMergedOnlyEnabled"]) finalImageShapePostConnectedBodyMergeMergedOnlyEnabled = node["finalImageShapePostConnectedBodyMergeMergedOnlyEnabled"].as<bool>();
        if (node["finalImageShapeStableConnectedSupportEnabled"]) finalImageShapeStableConnectedSupportEnabled = node["finalImageShapeStableConnectedSupportEnabled"].as<bool>();
        if (node["finalImageShapeStableSupportPcaEnabled"]) finalImageShapeStableSupportPcaEnabled = node["finalImageShapeStableSupportPcaEnabled"].as<bool>();
        if (node["finalImageShapeStableSupportPcaLongAxisFirstEnabled"]) finalImageShapeStableSupportPcaLongAxisFirstEnabled = node["finalImageShapeStableSupportPcaLongAxisFirstEnabled"].as<bool>();
        if (node["finalImageShapeStableSupportPcaShortAxisFirstEnabled"]) finalImageShapeStableSupportPcaShortAxisFirstEnabled = node["finalImageShapeStableSupportPcaShortAxisFirstEnabled"].as<bool>();
        if (node["finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled"]) finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled = node["finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled"].as<bool>();
        if (node["finalImageShapeVerifiedPeakSeedCentroidEnabled"]) finalImageShapeVerifiedPeakSeedCentroidEnabled = node["finalImageShapeVerifiedPeakSeedCentroidEnabled"].as<bool>();
        if (node["finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio"]) finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio = node["finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio"].as<float>();
        if (node["finalImageShapeVerifiedPairWatershedOwnershipEnabled"]) finalImageShapeVerifiedPairWatershedOwnershipEnabled = node["finalImageShapeVerifiedPairWatershedOwnershipEnabled"].as<bool>();
        if (node["finalImageShapeVerifiedPairWatershedRadiusScale"]) finalImageShapeVerifiedPairWatershedRadiusScale = node["finalImageShapeVerifiedPairWatershedRadiusScale"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisEnabled"]) finalImageShapeVerifiedPairValleyAxisEnabled = node["finalImageShapeVerifiedPairValleyAxisEnabled"].as<bool>();
        if (node["finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees"]) finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees = node["finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction"]) finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction = node["finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisSearchRadiusScale"]) finalImageShapeVerifiedPairValleyAxisSearchRadiusScale = node["finalImageShapeVerifiedPairValleyAxisSearchRadiusScale"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisMinDropFraction"]) finalImageShapeVerifiedPairValleyAxisMinDropFraction = node["finalImageShapeVerifiedPairValleyAxisMinDropFraction"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisMinPeakBalance"]) finalImageShapeVerifiedPairValleyAxisMinPeakBalance = node["finalImageShapeVerifiedPairValleyAxisMinPeakBalance"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisMinCenterAlignment"]) finalImageShapeVerifiedPairValleyAxisMinCenterAlignment = node["finalImageShapeVerifiedPairValleyAxisMinCenterAlignment"].as<float>();
        if (node["finalImageShapeVerifiedPairValleyAxisUseWatershedCenters"]) finalImageShapeVerifiedPairValleyAxisUseWatershedCenters = node["finalImageShapeVerifiedPairValleyAxisUseWatershedCenters"].as<bool>();
        if (node["finalImageShapeVerifiedPairValleySheetDarkRiseFraction"]) finalImageShapeVerifiedPairValleySheetDarkRiseFraction = node["finalImageShapeVerifiedPairValleySheetDarkRiseFraction"].as<float>();
        if (node["finalImageShapeVerifiedPairValleySheetCrossRadiusScale"]) finalImageShapeVerifiedPairValleySheetCrossRadiusScale = node["finalImageShapeVerifiedPairValleySheetCrossRadiusScale"].as<float>();
        if (node["finalImageShapeVerifiedPairValleySheetMinElongation"]) finalImageShapeVerifiedPairValleySheetMinElongation = node["finalImageShapeVerifiedPairValleySheetMinElongation"].as<float>();
        if (node["finalImageShapeVerifiedPairValleySheetMinContinuity"]) finalImageShapeVerifiedPairValleySheetMinContinuity = node["finalImageShapeVerifiedPairValleySheetMinContinuity"].as<float>();
        if (node["finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio"]) finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio = node["finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio"].as<float>();
        if (node["finalImageShapeVerifiedPairValleySheetFlankContrastFraction"]) finalImageShapeVerifiedPairValleySheetFlankContrastFraction = node["finalImageShapeVerifiedPairValleySheetFlankContrastFraction"].as<float>();
        if (node["finalImageShapePcaLongAxisMinStableLevelFraction"]) finalImageShapePcaLongAxisMinStableLevelFraction = node["finalImageShapePcaLongAxisMinStableLevelFraction"].as<float>();
        if (node["finalImageShapePcaShortAxisMinStableLevelFraction"]) finalImageShapePcaShortAxisMinStableLevelFraction = node["finalImageShapePcaShortAxisMinStableLevelFraction"].as<float>();
        if (node["finalImageShapePcaDiagnosticsEnabled"]) finalImageShapePcaDiagnosticsEnabled = node["finalImageShapePcaDiagnosticsEnabled"].as<bool>();
        if (node["finalImageShapePcaMinAdjacentEigenGapFraction"]) finalImageShapePcaMinAdjacentEigenGapFraction = node["finalImageShapePcaMinAdjacentEigenGapFraction"].as<float>();
        if (node["finalImageShapePcaMinStableAxisDot"]) finalImageShapePcaMinStableAxisDot = node["finalImageShapePcaMinStableAxisDot"].as<float>();
        if (node["finalImageShapePcaMinStableLevels"]) finalImageShapePcaMinStableLevels = node["finalImageShapePcaMinStableLevels"].as<int>();
        if (node["finalImageShapeSupportLevelDiagnosticsEnabled"]) finalImageShapeSupportLevelDiagnosticsEnabled = node["finalImageShapeSupportLevelDiagnosticsEnabled"].as<bool>();
        if (node["finalImageShapeSupportRelativeSeedContrastEnabled"]) finalImageShapeSupportRelativeSeedContrastEnabled = node["finalImageShapeSupportRelativeSeedContrastEnabled"].as<bool>();
        if (node["finalImageShapeSupportRelativeSeedContrastFraction"]) finalImageShapeSupportRelativeSeedContrastFraction = node["finalImageShapeSupportRelativeSeedContrastFraction"].as<float>();
        if (node["finalImageShapeSupportMaskRadiusScale"]) finalImageShapeSupportMaskRadiusScale = node["finalImageShapeSupportMaskRadiusScale"].as<float>();
        if (node["finalImageShapeSupportMinVoxels"]) finalImageShapeSupportMinVoxels = node["finalImageShapeSupportMinVoxels"].as<int>();
        if (node["finalImageShapeSupportMinRadiusRatio"]) finalImageShapeSupportMinRadiusRatio = node["finalImageShapeSupportMinRadiusRatio"].as<float>();
        if (node["finalImageShapeSupportMaxRadiusRatio"]) finalImageShapeSupportMaxRadiusRatio = node["finalImageShapeSupportMaxRadiusRatio"].as<float>();
        if (node["finalImageShapeSupportShellInnerRadiusRatio"]) finalImageShapeSupportShellInnerRadiusRatio = node["finalImageShapeSupportShellInnerRadiusRatio"].as<float>();
        if (node["finalImageShapeSupportSeedRadiusRatio"]) finalImageShapeSupportSeedRadiusRatio = node["finalImageShapeSupportSeedRadiusRatio"].as<float>();
        if (node["finalImageShapeSupportMinNoiseMultiplier"]) finalImageShapeSupportMinNoiseMultiplier = node["finalImageShapeSupportMinNoiseMultiplier"].as<float>();
        if (node["finalImageShapeSupportMaxNoiseMultiplier"]) finalImageShapeSupportMaxNoiseMultiplier = node["finalImageShapeSupportMaxNoiseMultiplier"].as<float>();
        if (node["finalImageShapeSupportThresholdSteps"]) finalImageShapeSupportThresholdSteps = node["finalImageShapeSupportThresholdSteps"].as<int>();
        if (node["finalImageShapeSupportMinLargestComponentFraction"]) finalImageShapeSupportMinLargestComponentFraction = node["finalImageShapeSupportMinLargestComponentFraction"].as<float>();
        if (node["finalImageShapeSupportBoundaryMarginRatio"]) finalImageShapeSupportBoundaryMarginRatio = node["finalImageShapeSupportBoundaryMarginRatio"].as<float>();
        if (node["finalImageShapeSupportMaxBoundaryFraction"]) finalImageShapeSupportMaxBoundaryFraction = node["finalImageShapeSupportMaxBoundaryFraction"].as<float>();
        if (node["finalImageShapeSupportMaxStableAxisChange"]) finalImageShapeSupportMaxStableAxisChange = node["finalImageShapeSupportMaxStableAxisChange"].as<float>();
        if (node["finalImageShapeSupportMinStableLevels"]) finalImageShapeSupportMinStableLevels = node["finalImageShapeSupportMinStableLevels"].as<int>();
        if (node["finalImageShapeSupportMaxCentroidShiftRadiusRatio"]) finalImageShapeSupportMaxCentroidShiftRadiusRatio = node["finalImageShapeSupportMaxCentroidShiftRadiusRatio"].as<float>();
        if (node["finalImageShapeSupportRadiusSigmaScale"]) finalImageShapeSupportRadiusSigmaScale = node["finalImageShapeSupportRadiusSigmaScale"].as<float>();
        if (node["finalImageShapeSupportApertureExpansionRatio"]) finalImageShapeSupportApertureExpansionRatio = node["finalImageShapeSupportApertureExpansionRatio"].as<float>();
        if (node["finalImageShapeSupportMaxApertureRetries"]) finalImageShapeSupportMaxApertureRetries = node["finalImageShapeSupportMaxApertureRetries"].as<int>();
        if (node["finalImageShapeNeighborConstraintEnabled"]) finalImageShapeNeighborConstraintEnabled = node["finalImageShapeNeighborConstraintEnabled"].as<bool>();
        if (node["finalImageShapeNeighborAllowedOverlapFraction"]) finalImageShapeNeighborAllowedOverlapFraction = node["finalImageShapeNeighborAllowedOverlapFraction"].as<float>();
        if (node["finalImageShapeNeighborMinUniformScale"]) finalImageShapeNeighborMinUniformScale = node["finalImageShapeNeighborMinUniformScale"].as<float>();
        if (node["finalImageShapeNeighborVolumeRetentionGuardEnabled"]) finalImageShapeNeighborVolumeRetentionGuardEnabled = node["finalImageShapeNeighborVolumeRetentionGuardEnabled"].as<bool>();
        if (node["finalImageShapeNeighborMinVolumeRetentionFraction"]) finalImageShapeNeighborMinVolumeRetentionFraction = node["finalImageShapeNeighborMinVolumeRetentionFraction"].as<float>();
        if (node["finalImageShapeDirectionalNeighborConstraintEnabled"]) finalImageShapeDirectionalNeighborConstraintEnabled = node["finalImageShapeDirectionalNeighborConstraintEnabled"].as<bool>();
        if (node["finalImageShapeDirectionalNeighborMaxIterations"]) finalImageShapeDirectionalNeighborMaxIterations = node["finalImageShapeDirectionalNeighborMaxIterations"].as<int>();
        if (node["finalImageShapeDirectionalNeighborTolerance"]) finalImageShapeDirectionalNeighborTolerance = node["finalImageShapeDirectionalNeighborTolerance"].as<float>();
        if (node["finalAxialDuplicateMergeEnabled"]) finalAxialDuplicateMergeEnabled = node["finalAxialDuplicateMergeEnabled"].as<bool>();
        if (node["finalAxialDuplicateMergeMinCells"]) finalAxialDuplicateMergeMinCells = node["finalAxialDuplicateMergeMinCells"].as<int>();
        if (node["finalAxialDuplicateMergeMaxXyDistance"]) finalAxialDuplicateMergeMaxXyDistance = node["finalAxialDuplicateMergeMaxXyDistance"].as<float>();
        if (node["finalAxialDuplicateMergeMinZSlices"]) finalAxialDuplicateMergeMinZSlices = node["finalAxialDuplicateMergeMinZSlices"].as<float>();
        if (node["finalAxialDuplicateMergeMaxZSlices"]) finalAxialDuplicateMergeMaxZSlices = node["finalAxialDuplicateMergeMaxZSlices"].as<float>();
        if (node["finalAxialDuplicateMergeMinBridgeRatio"]) finalAxialDuplicateMergeMinBridgeRatio = node["finalAxialDuplicateMergeMinBridgeRatio"].as<float>();
        if (node["finalAxialDuplicateMergeMinEndpointBalance"]) finalAxialDuplicateMergeMinEndpointBalance = node["finalAxialDuplicateMergeMinEndpointBalance"].as<float>();
        if (node["finalAxialDuplicateMergePeakRadiusXY"]) finalAxialDuplicateMergePeakRadiusXY = node["finalAxialDuplicateMergePeakRadiusXY"].as<int>();
        if (node["finalAxialDuplicateMergePeakRadiusZ"]) finalAxialDuplicateMergePeakRadiusZ = node["finalAxialDuplicateMergePeakRadiusZ"].as<int>();

        if (node["signalStatsEnabled"]) signalStatsEnabled = node["signalStatsEnabled"].as<bool>();
        if (node["shellInnerScale"]) shellInnerScale = node["shellInnerScale"].as<float>();
        if (node["shellOuterScale"]) shellOuterScale = node["shellOuterScale"].as<float>();
        if (node["minTop10MinusShell"]) minTop10MinusShell = node["minTop10MinusShell"].as<float>();
        if (node["minMeanMinusShell"]) minMeanMinusShell = node["minMeanMinusShell"].as<float>();
        if (node["minBiologicalVoxelCount"]) minBiologicalVoxelCount = node["minBiologicalVoxelCount"].as<int>();
        if (node["minBiologicalMajorRadius"]) minBiologicalMajorRadius = node["minBiologicalMajorRadius"].as<float>();
        if (node["smallArtifactSparseMaxCells"]) smallArtifactSparseMaxCells = node["smallArtifactSparseMaxCells"].as<int>();
        if (node["smallArtifactMaxVoxels"]) smallArtifactMaxVoxels = node["smallArtifactMaxVoxels"].as<int>();
        if (node["smallArtifactMaxTop10Intensity"]) smallArtifactMaxTop10Intensity = node["smallArtifactMaxTop10Intensity"].as<float>();
        if (node["smallArtifactMaxMeanIntensity"]) smallArtifactMaxMeanIntensity = node["smallArtifactMaxMeanIntensity"].as<float>();
        if (node["rejectTinyBrightArtifacts"]) rejectTinyBrightArtifacts = node["rejectTinyBrightArtifacts"].as<bool>();

        if (node["biologicalNearDuplicateMergeEnabled"]) biologicalNearDuplicateMergeEnabled = node["biologicalNearDuplicateMergeEnabled"].as<bool>();
        if (node["minBiologicalCenterDistance"]) minBiologicalCenterDistance = node["minBiologicalCenterDistance"].as<float>();
        if (node["adaptiveNearDuplicateMergeEnabled"]) adaptiveNearDuplicateMergeEnabled = node["adaptiveNearDuplicateMergeEnabled"].as<bool>();
        if (node["adaptiveNearDuplicateMinCells"]) adaptiveNearDuplicateMinCells = node["adaptiveNearDuplicateMinCells"].as<int>();
        if (node["adaptiveNearDuplicateMaxCells"]) adaptiveNearDuplicateMaxCells = node["adaptiveNearDuplicateMaxCells"].as<int>();
        if (node["adaptiveNearDuplicateDistance"]) adaptiveNearDuplicateDistance = node["adaptiveNearDuplicateDistance"].as<float>();
        if (node["adaptiveNearDuplicateMinPairRatio"]) adaptiveNearDuplicateMinPairRatio = node["adaptiveNearDuplicateMinPairRatio"].as<float>();
        if (node["localMaxSeedEnabled"]) localMaxSeedEnabled = node["localMaxSeedEnabled"].as<bool>();
        if (node["localMaxSeedMinStrongSeedCount"]) localMaxSeedMinStrongSeedCount = node["localMaxSeedMinStrongSeedCount"].as<int>();
        if (node["localMaxSeedMinDistance"]) localMaxSeedMinDistance = node["localMaxSeedMinDistance"].as<float>();
        if (node["localMaxSeedMaxPerFrameFactor"]) localMaxSeedMaxPerFrameFactor = node["localMaxSeedMaxPerFrameFactor"].as<float>();
        if (node["useHighSeedCenterForSplitCells"]) useHighSeedCenterForSplitCells = node["useHighSeedCenterForSplitCells"].as<bool>();
        if (node["seededWatershedEnabled"]) seededWatershedEnabled = node["seededWatershedEnabled"].as<bool>();
        if (node["seededWatershedPreferOverPercentile"]) seededWatershedPreferOverPercentile = node["seededWatershedPreferOverPercentile"].as<bool>();
        if (node["seededWatershedFallbackWhenPercentileEmptyEnabled"]) seededWatershedFallbackWhenPercentileEmptyEnabled = node["seededWatershedFallbackWhenPercentileEmptyEnabled"].as<bool>();
        if (node["seededWatershedConnectedBasinMergeEnabled"]) seededWatershedConnectedBasinMergeEnabled = node["seededWatershedConnectedBasinMergeEnabled"].as<bool>();
        if (node["irregularBodyReconcileEnabled"]) irregularBodyReconcileEnabled = node["irregularBodyReconcileEnabled"].as<bool>();
        if (node["irregularBodyReconcileDiagnosticOnly"]) irregularBodyReconcileDiagnosticOnly = node["irregularBodyReconcileDiagnosticOnly"].as<bool>();
        if (node["irregularBodyReconcileApply"]) irregularBodyReconcileApply = node["irregularBodyReconcileApply"].as<bool>();
        if (node["irregularBodyReconcileMinPrimarySeeds"]) irregularBodyReconcileMinPrimarySeeds = node["irregularBodyReconcileMinPrimarySeeds"].as<int>();
        if (node["irregularBodyReconcileMaxPrimarySeeds"]) irregularBodyReconcileMaxPrimarySeeds = node["irregularBodyReconcileMaxPrimarySeeds"].as<int>();
        if (node["irregularBodyReconcileMinSupportVoxels"]) irregularBodyReconcileMinSupportVoxels = node["irregularBodyReconcileMinSupportVoxels"].as<int>();
        if (node["irregularBodyReconcileMaxSupportVoxelsForPath"]) irregularBodyReconcileMaxSupportVoxelsForPath = node["irregularBodyReconcileMaxSupportVoxelsForPath"].as<int>();
        if (node["irregularBodyReconcileRejectBoundaryTouch"]) irregularBodyReconcileRejectBoundaryTouch = node["irregularBodyReconcileRejectBoundaryTouch"].as<bool>();
        if (node["irregularBodyReconcileMinMergedElongation"]) irregularBodyReconcileMinMergedElongation = node["irregularBodyReconcileMinMergedElongation"].as<float>();
        if (node["irregularBodyReconcileMinSeedAxisAlignment"]) irregularBodyReconcileMinSeedAxisAlignment = node["irregularBodyReconcileMinSeedAxisAlignment"].as<float>();
        if (node["irregularBodyReconcileMinPcaVariance"]) irregularBodyReconcileMinPcaVariance = node["irregularBodyReconcileMinPcaVariance"].as<float>();
        if (node["irregularBodyReconcileBridgeSampleStepPhysical"]) irregularBodyReconcileBridgeSampleStepPhysical = node["irregularBodyReconcileBridgeSampleStepPhysical"].as<float>();
        if (node["irregularBodyReconcileMinBridgeInteriorSamples"]) irregularBodyReconcileMinBridgeInteriorSamples = node["irregularBodyReconcileMinBridgeInteriorSamples"].as<int>();
        if (node["irregularBodyReconcileBridgeSampleThresholdFraction"]) irregularBodyReconcileBridgeSampleThresholdFraction = node["irregularBodyReconcileBridgeSampleThresholdFraction"].as<float>();
        if (node["irregularBodyReconcileMinBridgeContinuity"]) irregularBodyReconcileMinBridgeContinuity = node["irregularBodyReconcileMinBridgeContinuity"].as<float>();
        if (node["irregularBodyReconcileMinBridgeValleyRatio"]) irregularBodyReconcileMinBridgeValleyRatio = node["irregularBodyReconcileMinBridgeValleyRatio"].as<float>();
        if (node["irregularBodyReconcileMaxBridgePathDetourRatio"]) irregularBodyReconcileMaxBridgePathDetourRatio = node["irregularBodyReconcileMaxBridgePathDetourRatio"].as<float>();
        if (node["irregularBodyReconcileSoftEvidenceV3Enabled"]) irregularBodyReconcileSoftEvidenceV3Enabled = node["irregularBodyReconcileSoftEvidenceV3Enabled"].as<bool>();
        if (node["irregularBodyReconcileSoftEvidenceQuantile"]) irregularBodyReconcileSoftEvidenceQuantile = node["irregularBodyReconcileSoftEvidenceQuantile"].as<float>();
        if (node["irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction"]) irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction = node["irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction"].as<float>();
        if (node["irregularBodyReconcileSoftEvidenceMaxWeakRunFraction"]) irregularBodyReconcileSoftEvidenceMaxWeakRunFraction = node["irregularBodyReconcileSoftEvidenceMaxWeakRunFraction"].as<float>();
        if (node["irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength"]) irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength = node["irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength"].as<float>();
        if (node["irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy"]) irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy = node["irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy"].as<float>();
        if (node["irregularBodyReconcileSoftEvidenceMinGroupScore"]) irregularBodyReconcileSoftEvidenceMinGroupScore = node["irregularBodyReconcileSoftEvidenceMinGroupScore"].as<float>();
        if (node["irregularBodyReconcileAdaptiveEvidenceV4Enabled"]) irregularBodyReconcileAdaptiveEvidenceV4Enabled = node["irregularBodyReconcileAdaptiveEvidenceV4Enabled"].as<bool>();
        if (node["irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty"]) irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty = node["irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty"].as<float>();
        if (node["irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight"]) irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight = node["irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight"].as<float>();
        if (node["irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight"]) irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight = node["irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight"].as<float>();
        if (node["irregularBodyReconcileSupportMaskSidecarEnabled"]) irregularBodyReconcileSupportMaskSidecarEnabled = node["irregularBodyReconcileSupportMaskSidecarEnabled"].as<bool>();
        if (node["irregularBodyReconcileMaxAppliedGroups"]) irregularBodyReconcileMaxAppliedGroups = node["irregularBodyReconcileMaxAppliedGroups"].as<int>();
        if (node["irregularBodyReconcileMaxCenterReductionFraction"]) irregularBodyReconcileMaxCenterReductionFraction = node["irregularBodyReconcileMaxCenterReductionFraction"].as<float>();
        if (node["seededWatershedAutoBodyShapeEnabled"]) seededWatershedAutoBodyShapeEnabled = node["seededWatershedAutoBodyShapeEnabled"].as<bool>();
        if (node["seededWatershedAutoBodyShapeMinVoxels"]) seededWatershedAutoBodyShapeMinVoxels = node["seededWatershedAutoBodyShapeMinVoxels"].as<int>();
        if (node["seededWatershedRescueEnabled"]) seededWatershedRescueEnabled = node["seededWatershedRescueEnabled"].as<bool>();
        if (node["seededWatershedPreferBaseCountMin"]) seededWatershedPreferBaseCountMin = node["seededWatershedPreferBaseCountMin"].as<int>();
        if (node["seededWatershedPreferBaseCountMax"]) seededWatershedPreferBaseCountMax = node["seededWatershedPreferBaseCountMax"].as<int>();
        if (node["seededWatershedSignalSigma"]) seededWatershedSignalSigma = node["seededWatershedSignalSigma"].as<float>();
        if (node["seededWatershedBackgroundSigma"]) seededWatershedBackgroundSigma = node["seededWatershedBackgroundSigma"].as<float>();
        if (node["seededWatershedContrastNormalizerQuantile"]) seededWatershedContrastNormalizerQuantile = node["seededWatershedContrastNormalizerQuantile"].as<float>();
        if (node["seededWatershedCropContextAdaptationEnabled"]) seededWatershedCropContextAdaptationEnabled = node["seededWatershedCropContextAdaptationEnabled"].as<bool>();
        if (node["seededWatershedCropContextNormalizerQuantile"]) seededWatershedCropContextNormalizerQuantile = node["seededWatershedCropContextNormalizerQuantile"].as<float>();
        if (node["seededWatershedCropContextMaskPercentile"]) seededWatershedCropContextMaskPercentile = node["seededWatershedCropContextMaskPercentile"].as<float>();
        if (node["seededWatershedCropContextMaskDensityRoutingEnabled"]) seededWatershedCropContextMaskDensityRoutingEnabled = node["seededWatershedCropContextMaskDensityRoutingEnabled"].as<bool>();
        if (node["seededWatershedCropContextSparseMaskPercentile"]) seededWatershedCropContextSparseMaskPercentile = node["seededWatershedCropContextSparseMaskPercentile"].as<float>();
        if (node["seededWatershedCropContextMaskDensityRatioLow"]) seededWatershedCropContextMaskDensityRatioLow = node["seededWatershedCropContextMaskDensityRatioLow"].as<float>();
        if (node["seededWatershedCropContextMaskDensityRatioHigh"]) seededWatershedCropContextMaskDensityRatioHigh = node["seededWatershedCropContextMaskDensityRatioHigh"].as<float>();
        if (node["seededWatershedCropContextMinEdgeContinuity"]) seededWatershedCropContextMinEdgeContinuity = node["seededWatershedCropContextMinEdgeContinuity"].as<float>();
        if (node["seededWatershedSeedPercentile"]) seededWatershedSeedPercentile = node["seededWatershedSeedPercentile"].as<float>();
        if (node["seededWatershedMaskPercentile"]) seededWatershedMaskPercentile = node["seededWatershedMaskPercentile"].as<float>();
        if (node["seededWatershedSeedThresholdFloor"]) seededWatershedSeedThresholdFloor = node["seededWatershedSeedThresholdFloor"].as<float>();
        if (node["seededWatershedMaskThresholdFloor"]) seededWatershedMaskThresholdFloor = node["seededWatershedMaskThresholdFloor"].as<float>();
        if (node["seededWatershedIncludeBoundaryPeaksEnabled"]) seededWatershedIncludeBoundaryPeaksEnabled = node["seededWatershedIncludeBoundaryPeaksEnabled"].as<bool>();
        if (node["seededWatershedIncludeLateralBoundaryPeaksEnabled"]) seededWatershedIncludeLateralBoundaryPeaksEnabled = node["seededWatershedIncludeLateralBoundaryPeaksEnabled"].as<bool>();
        if (node["seededWatershedMinSeedDistance"]) seededWatershedMinSeedDistance = node["seededWatershedMinSeedDistance"].as<float>();
        if (node["seededWatershedCloseSeedMinDistance"]) seededWatershedCloseSeedMinDistance = node["seededWatershedCloseSeedMinDistance"].as<float>();
        if (node["seededWatershedMinValleyDrop"]) seededWatershedMinValleyDrop = node["seededWatershedMinValleyDrop"].as<float>();
        if (node["seededWatershedMaxGrowDistance"]) seededWatershedMaxGrowDistance = node["seededWatershedMaxGrowDistance"].as<float>();
        if (node["seededWatershedUseDistanceTransform"]) seededWatershedUseDistanceTransform = node["seededWatershedUseDistanceTransform"].as<bool>();
        if (node["seededWatershedDistanceCoreCenterEnabled"]) seededWatershedDistanceCoreCenterEnabled = node["seededWatershedDistanceCoreCenterEnabled"].as<bool>();
        if (node["seededWatershedDistanceCoreFraction"]) seededWatershedDistanceCoreFraction = node["seededWatershedDistanceCoreFraction"].as<float>();
        if (node["seededWatershedDistanceCoreCenterBlend"]) seededWatershedDistanceCoreCenterBlend = node["seededWatershedDistanceCoreCenterBlend"].as<float>();
        if (node["seededWatershedDistancePriorityWeight"]) seededWatershedDistancePriorityWeight = node["seededWatershedDistancePriorityWeight"].as<float>();
        if (node["seededWatershedContrastPriorityWeight"]) seededWatershedContrastPriorityWeight = node["seededWatershedContrastPriorityWeight"].as<float>();
        if (node["seededWatershedSeedDistancePenaltyWeight"]) seededWatershedSeedDistancePenaltyWeight = node["seededWatershedSeedDistancePenaltyWeight"].as<float>();
        if (node["seededWatershedCenterSeedBlend"]) seededWatershedCenterSeedBlend = node["seededWatershedCenterSeedBlend"].as<float>();
        if (node["seededWatershedMinVoxels"]) seededWatershedMinVoxels = node["seededWatershedMinVoxels"].as<int>();
        if (node["seededWatershedAdaptiveMinVoxelsEnabled"]) seededWatershedAdaptiveMinVoxelsEnabled = node["seededWatershedAdaptiveMinVoxelsEnabled"].as<bool>();
        if (node["seededWatershedAdaptiveMinVoxelsCellCount"]) seededWatershedAdaptiveMinVoxelsCellCount = node["seededWatershedAdaptiveMinVoxelsCellCount"].as<int>();
        if (node["seededWatershedAdaptiveDenseMinVoxels"]) seededWatershedAdaptiveDenseMinVoxels = node["seededWatershedAdaptiveDenseMinVoxels"].as<int>();
        if (node["seededWatershedMaxSeeds"]) seededWatershedMaxSeeds = node["seededWatershedMaxSeeds"].as<int>();
        if (node["seededWatershedRescueMinDistance"]) seededWatershedRescueMinDistance = node["seededWatershedRescueMinDistance"].as<float>();
        if (node["seededWatershedRescueMaxAddedFraction"]) seededWatershedRescueMaxAddedFraction = node["seededWatershedRescueMaxAddedFraction"].as<float>();
        if (node["seededWatershedRescueMaxAdded"]) seededWatershedRescueMaxAdded = node["seededWatershedRescueMaxAdded"].as<int>();
        if (node["seededWatershedLowRescueEnabled"]) seededWatershedLowRescueEnabled = node["seededWatershedLowRescueEnabled"].as<bool>();
        if (node["seededWatershedLowRescueSeedPercentile"]) seededWatershedLowRescueSeedPercentile = node["seededWatershedLowRescueSeedPercentile"].as<float>();
        if (node["seededWatershedLowRescueMinVoxels"]) seededWatershedLowRescueMinVoxels = node["seededWatershedLowRescueMinVoxels"].as<int>();
        if (node["seededWatershedLowRescueMinSeedDistance"]) seededWatershedLowRescueMinSeedDistance = node["seededWatershedLowRescueMinSeedDistance"].as<float>();
        if (node["seededWatershedLowRescueCloseSeedMinDistance"]) seededWatershedLowRescueCloseSeedMinDistance = node["seededWatershedLowRescueCloseSeedMinDistance"].as<float>();
        if (node["seededWatershedLowRescueMinValleyDrop"]) seededWatershedLowRescueMinValleyDrop = node["seededWatershedLowRescueMinValleyDrop"].as<float>();
        if (node["seededWatershedLowRescueRefineEnabled"]) seededWatershedLowRescueRefineEnabled = node["seededWatershedLowRescueRefineEnabled"].as<bool>();
        if (node["seededWatershedLowRescueRefineExclusiveOwnershipEnabled"]) seededWatershedLowRescueRefineExclusiveOwnershipEnabled = node["seededWatershedLowRescueRefineExclusiveOwnershipEnabled"].as<bool>();
        if (node["seededWatershedLowRescueRefinePeakPairPreserveEnabled"]) seededWatershedLowRescueRefinePeakPairPreserveEnabled = node["seededWatershedLowRescueRefinePeakPairPreserveEnabled"].as<bool>();
        if (node["seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled"]) seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled = node["seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled"].as<bool>();
        if (node["seededWatershedLowRescueRefinePeakPairPreserveMaxAdded"]) seededWatershedLowRescueRefinePeakPairPreserveMaxAdded = node["seededWatershedLowRescueRefinePeakPairPreserveMaxAdded"].as<int>();
        if (node["seededWatershedLowRescueRefineDistance"]) seededWatershedLowRescueRefineDistance = node["seededWatershedLowRescueRefineDistance"].as<float>();
        if (node["seededWatershedLowRescueMinDistance"]) seededWatershedLowRescueMinDistance = node["seededWatershedLowRescueMinDistance"].as<float>();
        if (node["seededWatershedLowRescueMinCandidateVoxels"]) seededWatershedLowRescueMinCandidateVoxels = node["seededWatershedLowRescueMinCandidateVoxels"].as<int>();
        if (node["seededWatershedLowRescueMinTop10MinusShell"]) seededWatershedLowRescueMinTop10MinusShell = node["seededWatershedLowRescueMinTop10MinusShell"].as<float>();
        if (node["seededWatershedLowRescueClusterDistance"]) seededWatershedLowRescueClusterDistance = node["seededWatershedLowRescueClusterDistance"].as<float>();
        if (node["seededWatershedLowRescueSortByDistance"]) seededWatershedLowRescueSortByDistance = node["seededWatershedLowRescueSortByDistance"].as<bool>();
        if (node["seededWatershedLowRescueMaxAdded"]) seededWatershedLowRescueMaxAdded = node["seededWatershedLowRescueMaxAdded"].as<int>();
        if (node["seededWatershedLowRescueMinBaseCells"]) seededWatershedLowRescueMinBaseCells = node["seededWatershedLowRescueMinBaseCells"].as<int>();
        if (node["seededWatershedLowRescueMaxBaseCells"]) seededWatershedLowRescueMaxBaseCells = node["seededWatershedLowRescueMaxBaseCells"].as<int>();
        if (node["seededWatershedLowRescueClosePeakOverflowEnabled"]) seededWatershedLowRescueClosePeakOverflowEnabled = node["seededWatershedLowRescueClosePeakOverflowEnabled"].as<bool>();
        if (node["seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio"]) seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio = node["seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowMaxAdded"]) seededWatershedLowRescueClosePeakOverflowMaxAdded = node["seededWatershedLowRescueClosePeakOverflowMaxAdded"].as<int>();
        if (node["seededWatershedLowRescueClosePeakOverflowMinDistance"]) seededWatershedLowRescueClosePeakOverflowMinDistance = node["seededWatershedLowRescueClosePeakOverflowMinDistance"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowMaxDistance"]) seededWatershedLowRescueClosePeakOverflowMaxDistance = node["seededWatershedLowRescueClosePeakOverflowMaxDistance"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled"]) seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled = node["seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled"].as<bool>();
        if (node["seededWatershedLowRescueClosePeakOverflowMaxValleyRatio"]) seededWatershedLowRescueClosePeakOverflowMaxValleyRatio = node["seededWatershedLowRescueClosePeakOverflowMaxValleyRatio"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowMinValleyDrop"]) seededWatershedLowRescueClosePeakOverflowMinValleyDrop = node["seededWatershedLowRescueClosePeakOverflowMinValleyDrop"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled"]) seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled = node["seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled"].as<bool>();
        if (node["seededWatershedLowRescueClosePeakOverflowDensityRatioLow"]) seededWatershedLowRescueClosePeakOverflowDensityRatioLow = node["seededWatershedLowRescueClosePeakOverflowDensityRatioLow"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowDensityRatioHigh"]) seededWatershedLowRescueClosePeakOverflowDensityRatioHigh = node["seededWatershedLowRescueClosePeakOverflowDensityRatioHigh"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowDenseMinDistance"]) seededWatershedLowRescueClosePeakOverflowDenseMinDistance = node["seededWatershedLowRescueClosePeakOverflowDenseMinDistance"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowDenseMaxDistance"]) seededWatershedLowRescueClosePeakOverflowDenseMaxDistance = node["seededWatershedLowRescueClosePeakOverflowDenseMaxDistance"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio"]) seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio = node["seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio"].as<float>();
        if (node["seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop"]) seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop = node["seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop"].as<float>();
        if (node["seededWatershedLowRescueClosePeakAnchorEnabled"]) seededWatershedLowRescueClosePeakAnchorEnabled = node["seededWatershedLowRescueClosePeakAnchorEnabled"].as<bool>();
        if (node["seededWatershedLowRescueValleySheetAuditEnabled"]) seededWatershedLowRescueValleySheetAuditEnabled = node["seededWatershedLowRescueValleySheetAuditEnabled"].as<bool>();
        if (node["seededWatershedLowRescueValleySheetCrossRadius"]) seededWatershedLowRescueValleySheetCrossRadius = node["seededWatershedLowRescueValleySheetCrossRadius"].as<float>();
        if (node["seededWatershedLowRescueValleySheetDarkRiseFraction"]) seededWatershedLowRescueValleySheetDarkRiseFraction = node["seededWatershedLowRescueValleySheetDarkRiseFraction"].as<float>();
        if (node["seededWatershedLowRescueValleySheetGridHalfSize"]) seededWatershedLowRescueValleySheetGridHalfSize = node["seededWatershedLowRescueValleySheetGridHalfSize"].as<int>();
        if (node["finalFinePeakRescueEnabled"]) finalFinePeakRescueEnabled = node["finalFinePeakRescueEnabled"].as<bool>();
        if (node["finalFinePeakRescueDiagnosticOnly"]) finalFinePeakRescueDiagnosticOnly = node["finalFinePeakRescueDiagnosticOnly"].as<bool>();
        if (node["finalFinePeakRescueSignalSigma"]) finalFinePeakRescueSignalSigma = node["finalFinePeakRescueSignalSigma"].as<float>();
        if (node["finalFinePeakRescueBackgroundSigma"]) finalFinePeakRescueBackgroundSigma = node["finalFinePeakRescueBackgroundSigma"].as<float>();
        if (node["finalFinePeakRescuePeakPercentile"]) finalFinePeakRescuePeakPercentile = node["finalFinePeakRescuePeakPercentile"].as<float>();
        if (node["finalFinePeakRescueMinCenterDistance"]) finalFinePeakRescueMinCenterDistance = node["finalFinePeakRescueMinCenterDistance"].as<float>();
        if (node["finalFinePeakRescueNmsDistance"]) finalFinePeakRescueNmsDistance = node["finalFinePeakRescueNmsDistance"].as<float>();
        if (node["finalFinePeakRescueMaxCandidatesLogged"]) finalFinePeakRescueMaxCandidatesLogged = node["finalFinePeakRescueMaxCandidatesLogged"].as<int>();
        if (node["finalFinePeakRescueMinContrastThresholdRatio"]) finalFinePeakRescueMinContrastThresholdRatio = node["finalFinePeakRescueMinContrastThresholdRatio"].as<float>();
        if (node["finalFinePeakRescueMinRawSnr"]) finalFinePeakRescueMinRawSnr = node["finalFinePeakRescueMinRawSnr"].as<float>();
        if (node["finalFinePeakRescueSupportNoiseMultiplier"]) finalFinePeakRescueSupportNoiseMultiplier = node["finalFinePeakRescueSupportNoiseMultiplier"].as<float>();
        if (node["finalFinePeakRescueShellInnerRadius"]) finalFinePeakRescueShellInnerRadius = node["finalFinePeakRescueShellInnerRadius"].as<float>();
        if (node["finalFinePeakRescueShellOuterRadius"]) finalFinePeakRescueShellOuterRadius = node["finalFinePeakRescueShellOuterRadius"].as<float>();
        if (node["finalFinePeakRescueApertureRadiusXy"]) finalFinePeakRescueApertureRadiusXy = node["finalFinePeakRescueApertureRadiusXy"].as<int>();
        if (node["finalFinePeakRescueApertureRadiusZ"]) finalFinePeakRescueApertureRadiusZ = node["finalFinePeakRescueApertureRadiusZ"].as<int>();
        if (node["finalFinePeakRescueMinSupportVoxels"]) finalFinePeakRescueMinSupportVoxels = node["finalFinePeakRescueMinSupportVoxels"].as<int>();
        if (node["finalFinePeakRescueMaxSupportVoxels"]) finalFinePeakRescueMaxSupportVoxels = node["finalFinePeakRescueMaxSupportVoxels"].as<int>();
        if (node["finalFinePeakRescueMinPhysicalSpan"]) finalFinePeakRescueMinPhysicalSpan = node["finalFinePeakRescueMinPhysicalSpan"].as<float>();
        if (node["finalFinePeakRescueRejectBoundarySupport"]) finalFinePeakRescueRejectBoundarySupport = node["finalFinePeakRescueRejectBoundarySupport"].as<bool>();
        if (node["finalFinePeakRescueMaxAdded"]) finalFinePeakRescueMaxAdded = node["finalFinePeakRescueMaxAdded"].as<int>();
        if (node["finalMultiscaleCandidateRescueEnabled"]) finalMultiscaleCandidateRescueEnabled = node["finalMultiscaleCandidateRescueEnabled"].as<bool>();
        if (node["finalMultiscaleCandidateRescueRequireCropContext"]) finalMultiscaleCandidateRescueRequireCropContext = node["finalMultiscaleCandidateRescueRequireCropContext"].as<bool>();
        if (node["finalMultiscaleCandidateRescueMaxAdded"]) finalMultiscaleCandidateRescueMaxAdded = node["finalMultiscaleCandidateRescueMaxAdded"].as<int>();
        if (node["finalMultiscaleCandidateRescueMaxExistingDistance"]) finalMultiscaleCandidateRescueMaxExistingDistance = node["finalMultiscaleCandidateRescueMaxExistingDistance"].as<float>();
        if (node["finalMultiscaleCandidateRescueUseSeedCenter"]) finalMultiscaleCandidateRescueUseSeedCenter = node["finalMultiscaleCandidateRescueUseSeedCenter"].as<bool>();
        if (node["finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled"]) finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled = node["finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled"].as<bool>();
        if (node["finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady"]) finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady = node["finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady"].as<bool>();
        if (node["finalMultiscaleCandidateRescueMaxAddedPerOwner"]) finalMultiscaleCandidateRescueMaxAddedPerOwner = node["finalMultiscaleCandidateRescueMaxAddedPerOwner"].as<int>();
        if (node["finalTemporalMedianPeakRescueEnabled"]) finalTemporalMedianPeakRescueEnabled = node["finalTemporalMedianPeakRescueEnabled"].as<bool>();
        if (node["finalTemporalMedianPeakRescueHalfWindow"]) finalTemporalMedianPeakRescueHalfWindow = node["finalTemporalMedianPeakRescueHalfWindow"].as<int>();
        if (node["finalTemporalMedianPeakRescueMinFrames"]) finalTemporalMedianPeakRescueMinFrames = node["finalTemporalMedianPeakRescueMinFrames"].as<int>();
        if (node["finalTemporalMedianPeakRescueNormalizeLowPercentile"]) finalTemporalMedianPeakRescueNormalizeLowPercentile = node["finalTemporalMedianPeakRescueNormalizeLowPercentile"].as<float>();
        if (node["finalTemporalMedianPeakRescueNormalizeHighPercentile"]) finalTemporalMedianPeakRescueNormalizeHighPercentile = node["finalTemporalMedianPeakRescueNormalizeHighPercentile"].as<float>();
        if (node["finalTemporalMedianPeakRescueSignalSigmaXy"]) finalTemporalMedianPeakRescueSignalSigmaXy = node["finalTemporalMedianPeakRescueSignalSigmaXy"].as<float>();
        if (node["finalTemporalMedianPeakRescueSignalSigmaZ"]) finalTemporalMedianPeakRescueSignalSigmaZ = node["finalTemporalMedianPeakRescueSignalSigmaZ"].as<float>();
        if (node["finalTemporalMedianPeakRescueBackgroundSigmaXy"]) finalTemporalMedianPeakRescueBackgroundSigmaXy = node["finalTemporalMedianPeakRescueBackgroundSigmaXy"].as<float>();
        if (node["finalTemporalMedianPeakRescueBackgroundSigmaZ"]) finalTemporalMedianPeakRescueBackgroundSigmaZ = node["finalTemporalMedianPeakRescueBackgroundSigmaZ"].as<float>();
        if (node["finalTemporalMedianPeakRescueLocalMaxRadiusXy"]) finalTemporalMedianPeakRescueLocalMaxRadiusXy = node["finalTemporalMedianPeakRescueLocalMaxRadiusXy"].as<int>();
        if (node["finalTemporalMedianPeakRescueLocalMaxRadiusZ"]) finalTemporalMedianPeakRescueLocalMaxRadiusZ = node["finalTemporalMedianPeakRescueLocalMaxRadiusZ"].as<int>();
        if (node["finalTemporalMedianPeakRescueBoundaryMargin"]) finalTemporalMedianPeakRescueBoundaryMargin = node["finalTemporalMedianPeakRescueBoundaryMargin"].as<int>();
        if (node["finalTemporalMedianPeakRescueMinExistingDistance"]) finalTemporalMedianPeakRescueMinExistingDistance = node["finalTemporalMedianPeakRescueMinExistingDistance"].as<float>();
        if (node["finalTemporalMedianPeakRescueMaxAdded"]) finalTemporalMedianPeakRescueMaxAdded = node["finalTemporalMedianPeakRescueMaxAdded"].as<int>();
        if (node["finalTemporalMedianPeakRescueCoarseSignalSigmaXy"]) finalTemporalMedianPeakRescueCoarseSignalSigmaXy = node["finalTemporalMedianPeakRescueCoarseSignalSigmaXy"].as<float>();
        if (node["finalTemporalMedianPeakRescueCoarseSignalSigmaZ"]) finalTemporalMedianPeakRescueCoarseSignalSigmaZ = node["finalTemporalMedianPeakRescueCoarseSignalSigmaZ"].as<float>();
        if (node["finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy"]) finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy = node["finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy"].as<float>();
        if (node["finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ"]) finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ = node["finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ"].as<float>();
        if (node["finalTemporalMedianPeakRescueCoarseMaxAdded"]) finalTemporalMedianPeakRescueCoarseMaxAdded = node["finalTemporalMedianPeakRescueCoarseMaxAdded"].as<int>();
        if (node["finalTemporalMedianPeakRescueFallbackRadius"]) finalTemporalMedianPeakRescueFallbackRadius = node["finalTemporalMedianPeakRescueFallbackRadius"].as<float>();
        if (node["finalTemporalMedianPeakRescueEvidenceFilterEnabled"]) finalTemporalMedianPeakRescueEvidenceFilterEnabled = node["finalTemporalMedianPeakRescueEvidenceFilterEnabled"].as<bool>();
        if (node["finalTemporalMedianPeakRescueCrossScaleMaxDistance"]) finalTemporalMedianPeakRescueCrossScaleMaxDistance = node["finalTemporalMedianPeakRescueCrossScaleMaxDistance"].as<float>();
        if (node["finalTemporalMedianPeakRescueTemporalRankFraction"]) finalTemporalMedianPeakRescueTemporalRankFraction = node["finalTemporalMedianPeakRescueTemporalRankFraction"].as<float>();
        if (node["finalTemporalMedianPeakRescueMinPersistentFrameFraction"]) finalTemporalMedianPeakRescueMinPersistentFrameFraction = node["finalTemporalMedianPeakRescueMinPersistentFrameFraction"].as<float>();
        if (node["finalTemporalMedianPeakRescueExistingOwnershipDistance"]) finalTemporalMedianPeakRescueExistingOwnershipDistance = node["finalTemporalMedianPeakRescueExistingOwnershipDistance"].as<float>();
        if (node["finalTemporalMedianPeakRescueCandidateCompetitionDistance"]) finalTemporalMedianPeakRescueCandidateCompetitionDistance = node["finalTemporalMedianPeakRescueCandidateCompetitionDistance"].as<float>();
        if (node["finalTemporalMedianPeakRescueSupportThresholdFraction"]) finalTemporalMedianPeakRescueSupportThresholdFraction = node["finalTemporalMedianPeakRescueSupportThresholdFraction"].as<float>();
        if (node["finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier"]) finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier = node["finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier"].as<float>();
        if (node["finalTemporalMedianPeakRescueAdaptiveScoreMinPool"]) finalTemporalMedianPeakRescueAdaptiveScoreMinPool = node["finalTemporalMedianPeakRescueAdaptiveScoreMinPool"].as<int>();
        if (node["finalTemporalMedianPeakRescueAuditCandidateLedger"]) finalTemporalMedianPeakRescueAuditCandidateLedger = node["finalTemporalMedianPeakRescueAuditCandidateLedger"].as<bool>();
        if (node["finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius"]) finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius = node["finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius"].as<bool>();
        if (node["finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction"]) finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction = node["finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction"].as<float>();
        if (node["finalTemporalMedianPeakRescueSupportMassRelocalization"]) finalTemporalMedianPeakRescueSupportMassRelocalization = node["finalTemporalMedianPeakRescueSupportMassRelocalization"].as<bool>();
        if (node["finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier"]) finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier = node["finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier"].as<float>();
        if (node["finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier"]) finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier = node["finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier"].as<float>();
        if (node["finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier"]) finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier = node["finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier"].as<float>();
        if (node["finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier"]) finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier = node["finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier"].as<float>();
        if (node["finalTemporalMedianPeakRescueMinSupportSpanQuantile"]) finalTemporalMedianPeakRescueMinSupportSpanQuantile = node["finalTemporalMedianPeakRescueMinSupportSpanQuantile"].as<float>();
        if (node["finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled"]) finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled = node["finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled"].as<bool>();
        if (node["finalTemporalMedianPeakRescueOwnedZCorrectionEnabled"]) finalTemporalMedianPeakRescueOwnedZCorrectionEnabled = node["finalTemporalMedianPeakRescueOwnedZCorrectionEnabled"].as<bool>();
        if (node["finalDuplicateMergeDistance"]) finalDuplicateMergeDistance = node["finalDuplicateMergeDistance"].as<float>();
        if (node["finalMergeDistinctPeakGuardEnabled"]) finalMergeDistinctPeakGuardEnabled = node["finalMergeDistinctPeakGuardEnabled"].as<bool>();
        if (node["finalClusterCollapseDistinctPeakGuardEnabled"]) finalClusterCollapseDistinctPeakGuardEnabled = node["finalClusterCollapseDistinctPeakGuardEnabled"].as<bool>();
        if (node["finalClusterCollapseShallowPeakGuardEnabled"]) finalClusterCollapseShallowPeakGuardEnabled = node["finalClusterCollapseShallowPeakGuardEnabled"].as<bool>();
        if (node["finalClusterCollapseShallowPeakMinCenterDistance"]) finalClusterCollapseShallowPeakMinCenterDistance = node["finalClusterCollapseShallowPeakMinCenterDistance"].as<float>();
        if (node["finalClusterCollapseShallowPeakMinPeakSeparation"]) finalClusterCollapseShallowPeakMinPeakSeparation = node["finalClusterCollapseShallowPeakMinPeakSeparation"].as<float>();
        if (node["finalMergeDistinctPeakUnclippedContrastEnabled"]) finalMergeDistinctPeakUnclippedContrastEnabled = node["finalMergeDistinctPeakUnclippedContrastEnabled"].as<bool>();
        if (node["finalMergeDistinctPeakSignalSigma"]) finalMergeDistinctPeakSignalSigma = node["finalMergeDistinctPeakSignalSigma"].as<float>();
        if (node["finalMergeDistinctPeakBackgroundSigma"]) finalMergeDistinctPeakBackgroundSigma = node["finalMergeDistinctPeakBackgroundSigma"].as<float>();
        if (node["finalMergeDistinctPeakSearchRadiusXY"]) finalMergeDistinctPeakSearchRadiusXY = node["finalMergeDistinctPeakSearchRadiusXY"].as<int>();
        if (node["finalMergeDistinctPeakSearchRadiusZ"]) finalMergeDistinctPeakSearchRadiusZ = node["finalMergeDistinctPeakSearchRadiusZ"].as<int>();
        if (node["finalMergeDistinctPeakMinSeparation"]) finalMergeDistinctPeakMinSeparation = node["finalMergeDistinctPeakMinSeparation"].as<float>();
        if (node["finalMergeDistinctPeakMinPeakBalance"]) finalMergeDistinctPeakMinPeakBalance = node["finalMergeDistinctPeakMinPeakBalance"].as<float>();
        if (node["finalMergeDistinctPeakMaxValleyRatio"]) finalMergeDistinctPeakMaxValleyRatio = node["finalMergeDistinctPeakMaxValleyRatio"].as<float>();
        if (node["finalMergeDistinctPeakMinValleyDrop"]) finalMergeDistinctPeakMinValleyDrop = node["finalMergeDistinctPeakMinValleyDrop"].as<float>();
        if (node["finalDistinctPeakReanchorEnabled"]) finalDistinctPeakReanchorEnabled = node["finalDistinctPeakReanchorEnabled"].as<bool>();
        if (node["finalDistinctPeakReanchorUnclippedContrastEnabled"]) finalDistinctPeakReanchorUnclippedContrastEnabled = node["finalDistinctPeakReanchorUnclippedContrastEnabled"].as<bool>();
        if (node["finalDistinctPeakReanchorMaxCandidateDistance"]) finalDistinctPeakReanchorMaxCandidateDistance = node["finalDistinctPeakReanchorMaxCandidateDistance"].as<float>();
        if (node["finalDistinctPeakReanchorMinPeakSeparation"]) finalDistinctPeakReanchorMinPeakSeparation = node["finalDistinctPeakReanchorMinPeakSeparation"].as<float>();
        if (node["finalDistinctPeakReanchorMinSeparationGain"]) finalDistinctPeakReanchorMinSeparationGain = node["finalDistinctPeakReanchorMinSeparationGain"].as<float>();
        if (node["finalDistinctPeakReanchorMinPeakBalance"]) finalDistinctPeakReanchorMinPeakBalance = node["finalDistinctPeakReanchorMinPeakBalance"].as<float>();
        if (node["finalDistinctPeakReanchorMaxValleyRatio"]) finalDistinctPeakReanchorMaxValleyRatio = node["finalDistinctPeakReanchorMaxValleyRatio"].as<float>();
        if (node["finalDistinctPeakReanchorMaxMoveScaled"]) finalDistinctPeakReanchorMaxMoveScaled = node["finalDistinctPeakReanchorMaxMoveScaled"].as<float>();
        if (node["finalDistinctPeakReanchorMaxMoveRadiusScale"]) finalDistinctPeakReanchorMaxMoveRadiusScale = node["finalDistinctPeakReanchorMaxMoveRadiusScale"].as<float>();
        if (node["finalDistinctPeakReanchorMinOtherDistance"]) finalDistinctPeakReanchorMinOtherDistance = node["finalDistinctPeakReanchorMinOtherDistance"].as<float>();
        if (node["finalDistinctPeakReanchorBlend"]) finalDistinctPeakReanchorBlend = node["finalDistinctPeakReanchorBlend"].as<float>();
        if (node["finalLocalRefineEnabled"]) finalLocalRefineEnabled = node["finalLocalRefineEnabled"].as<bool>();
        if (node["finalLocalRefineRadius"]) finalLocalRefineRadius = node["finalLocalRefineRadius"].as<float>();
        if (node["finalLocalRefineQuantile"]) finalLocalRefineQuantile = node["finalLocalRefineQuantile"].as<float>();
        if (node["finalLocalRefineBlend"]) finalLocalRefineBlend = node["finalLocalRefineBlend"].as<float>();
        if (node["finalLocalRefineZBlend"]) finalLocalRefineZBlend = node["finalLocalRefineZBlend"].as<float>();
        if (node["finalZColumnRefineEnabled"]) finalZColumnRefineEnabled = node["finalZColumnRefineEnabled"].as<bool>();
        if (node["finalZColumnRefineRadiusXY"]) finalZColumnRefineRadiusXY = node["finalZColumnRefineRadiusXY"].as<float>();
        if (node["finalZColumnRefineHalfWindowScaled"]) finalZColumnRefineHalfWindowScaled = node["finalZColumnRefineHalfWindowScaled"].as<float>();
        if (node["finalZColumnRefineQuantile"]) finalZColumnRefineQuantile = node["finalZColumnRefineQuantile"].as<float>();
        if (node["finalZColumnRefineMinScoreFraction"]) finalZColumnRefineMinScoreFraction = node["finalZColumnRefineMinScoreFraction"].as<float>();
        if (node["finalZColumnRefineMaxMoveScaled"]) finalZColumnRefineMaxMoveScaled = node["finalZColumnRefineMaxMoveScaled"].as<float>();
        if (node["finalZColumnRefineBlend"]) finalZColumnRefineBlend = node["finalZColumnRefineBlend"].as<float>();
        if (node["finalZColumnRefinePositiveOnly"]) finalZColumnRefinePositiveOnly = node["finalZColumnRefinePositiveOnly"].as<bool>();
        if (node["finalZColumnRefineLocalLobeEnabled"]) finalZColumnRefineLocalLobeEnabled = node["finalZColumnRefineLocalLobeEnabled"].as<bool>();
        if (node["finalZColumnRefineSpatialOwnershipEnabled"]) finalZColumnRefineSpatialOwnershipEnabled = node["finalZColumnRefineSpatialOwnershipEnabled"].as<bool>();
        if (node["finalZColumnRefineNeighborAdaptiveRadiusEnabled"]) finalZColumnRefineNeighborAdaptiveRadiusEnabled = node["finalZColumnRefineNeighborAdaptiveRadiusEnabled"].as<bool>();
        if (node["finalZColumnRefineNeighborAdaptiveRadiusXY"]) finalZColumnRefineNeighborAdaptiveRadiusXY = node["finalZColumnRefineNeighborAdaptiveRadiusXY"].as<float>();
        if (node["finalZColumnRefineNeighborAdaptiveRadiusScale"]) finalZColumnRefineNeighborAdaptiveRadiusScale = node["finalZColumnRefineNeighborAdaptiveRadiusScale"].as<float>();
        if (node["finalZColumnRefineNeighborAdaptiveHalfWindowScale"]) finalZColumnRefineNeighborAdaptiveHalfWindowScale = node["finalZColumnRefineNeighborAdaptiveHalfWindowScale"].as<float>();
        if (node["finalZColumnRefineNeighborMaxXYDistance"]) finalZColumnRefineNeighborMaxXYDistance = node["finalZColumnRefineNeighborMaxXYDistance"].as<float>();
        if (node["finalZColumnRefineNeighborMinXYRadiusRatio"]) finalZColumnRefineNeighborMinXYRadiusRatio = node["finalZColumnRefineNeighborMinXYRadiusRatio"].as<float>();
        if (node["finalZColumnRefineNeighborMaxXYRadiusRatio"]) finalZColumnRefineNeighborMaxXYRadiusRatio = node["finalZColumnRefineNeighborMaxXYRadiusRatio"].as<float>();
        if (node["finalZColumnRefineNeighborMinZSeparationScaled"]) finalZColumnRefineNeighborMinZSeparationScaled = node["finalZColumnRefineNeighborMinZSeparationScaled"].as<float>();
        if (node["finalZColumnRefineNeighborMaxZSeparationScaled"]) finalZColumnRefineNeighborMaxZSeparationScaled = node["finalZColumnRefineNeighborMaxZSeparationScaled"].as<float>();
        if (node["finalZColumnRefineMinCells"]) finalZColumnRefineMinCells = node["finalZColumnRefineMinCells"].as<int>();
        if (node["finalZColumnRefineMaxCells"]) finalZColumnRefineMaxCells = node["finalZColumnRefineMaxCells"].as<int>();
        if (node["finalZColumnRefineBeforeCollapseEnabled"]) finalZColumnRefineBeforeCollapseEnabled = node["finalZColumnRefineBeforeCollapseEnabled"].as<bool>();
        if (node["finalPostCollapseZColumnRefineEnabled"]) finalPostCollapseZColumnRefineEnabled = node["finalPostCollapseZColumnRefineEnabled"].as<bool>();
        if (node["finalZPeakSplitEnabled"]) finalZPeakSplitEnabled = node["finalZPeakSplitEnabled"].as<bool>();
        if (node["finalZPeakSplitMinCells"]) finalZPeakSplitMinCells = node["finalZPeakSplitMinCells"].as<int>();
        if (node["finalZPeakSplitMaxCells"]) finalZPeakSplitMaxCells = node["finalZPeakSplitMaxCells"].as<int>();
        if (node["finalZPeakSplitMaxAdded"]) finalZPeakSplitMaxAdded = node["finalZPeakSplitMaxAdded"].as<int>();
        if (node["finalZPeakSplitAddOnlyEnabled"]) finalZPeakSplitAddOnlyEnabled = node["finalZPeakSplitAddOnlyEnabled"].as<bool>();
        if (node["finalZPeakSplitAddOnlyBestChildOnly"]) finalZPeakSplitAddOnlyBestChildOnly = node["finalZPeakSplitAddOnlyBestChildOnly"].as<bool>();
        if (node["finalZPeakSplitMinMajorRadius"]) finalZPeakSplitMinMajorRadius = node["finalZPeakSplitMinMajorRadius"].as<float>();
        if (node["finalZPeakSplitRadiusXY"]) finalZPeakSplitRadiusXY = node["finalZPeakSplitRadiusXY"].as<float>();
        if (node["finalZPeakSplitQuantile"]) finalZPeakSplitQuantile = node["finalZPeakSplitQuantile"].as<float>();
        if (node["finalZPeakSplitMinPeakScoreFraction"]) finalZPeakSplitMinPeakScoreFraction = node["finalZPeakSplitMinPeakScoreFraction"].as<float>();
        if (node["finalZPeakSplitMaxParentTop10MinusShell"]) finalZPeakSplitMaxParentTop10MinusShell = node["finalZPeakSplitMaxParentTop10MinusShell"].as<float>();
        if (node["finalZPeakSplitLocal3DFallbackEnabled"]) finalZPeakSplitLocal3DFallbackEnabled = node["finalZPeakSplitLocal3DFallbackEnabled"].as<bool>();
        if (node["finalZPeakSplitPreferLocal3D"]) finalZPeakSplitPreferLocal3D = node["finalZPeakSplitPreferLocal3D"].as<bool>();
        if (node["finalZPeakSplitLocal3DCentroidRadiusXY"]) finalZPeakSplitLocal3DCentroidRadiusXY = node["finalZPeakSplitLocal3DCentroidRadiusXY"].as<float>();
        if (node["finalZPeakSplitLocal3DCentroidHalfWindowScaled"]) finalZPeakSplitLocal3DCentroidHalfWindowScaled = node["finalZPeakSplitLocal3DCentroidHalfWindowScaled"].as<float>();
        if (node["finalZPeakSplitMinSeparationScaled"]) finalZPeakSplitMinSeparationScaled = node["finalZPeakSplitMinSeparationScaled"].as<float>();
        if (node["finalZPeakSplitMaxSeparationScaled"]) finalZPeakSplitMaxSeparationScaled = node["finalZPeakSplitMaxSeparationScaled"].as<float>();
        if (node["finalZPeakSplitMaxCenterShiftXY"]) finalZPeakSplitMaxCenterShiftXY = node["finalZPeakSplitMaxCenterShiftXY"].as<float>();
        if (node["finalZPeakSplitRadiusScale"]) finalZPeakSplitRadiusScale = node["finalZPeakSplitRadiusScale"].as<float>();
        if (node["finalZPeakSplitPrioritizeCandidates"]) finalZPeakSplitPrioritizeCandidates = node["finalZPeakSplitPrioritizeCandidates"].as<bool>();
        if (node["finalZPeakSplitPriorityMinPeakShiftScaled"]) finalZPeakSplitPriorityMinPeakShiftScaled = node["finalZPeakSplitPriorityMinPeakShiftScaled"].as<float>();
        if (node["finalZPeakSplitPriorityScoreWeight"]) finalZPeakSplitPriorityScoreWeight = node["finalZPeakSplitPriorityScoreWeight"].as<float>();
        if (node["finalZPeakSplitContrastNeighborPriorityEnabled"]) finalZPeakSplitContrastNeighborPriorityEnabled = node["finalZPeakSplitContrastNeighborPriorityEnabled"].as<bool>();
        if (node["finalZPeakSplitContrastNeighborRequired"]) finalZPeakSplitContrastNeighborRequired = node["finalZPeakSplitContrastNeighborRequired"].as<bool>();
        if (node["finalZPeakSplitContrastNeighborHighRatio"]) finalZPeakSplitContrastNeighborHighRatio = node["finalZPeakSplitContrastNeighborHighRatio"].as<float>();
        if (node["finalZPeakSplitContrastNeighborMaxDistance"]) finalZPeakSplitContrastNeighborMaxDistance = node["finalZPeakSplitContrastNeighborMaxDistance"].as<float>();
        if (node["finalZPeakSplitContrastNeighborMinPeakDistance"]) finalZPeakSplitContrastNeighborMinPeakDistance = node["finalZPeakSplitContrastNeighborMinPeakDistance"].as<float>();
        if (node["finalZPeakSplitContrastNeighborPriorityBoost"]) finalZPeakSplitContrastNeighborPriorityBoost = node["finalZPeakSplitContrastNeighborPriorityBoost"].as<float>();
        if (node["finalZPeakSplitBeforeCollapseEnabled"]) finalZPeakSplitBeforeCollapseEnabled = node["finalZPeakSplitBeforeCollapseEnabled"].as<bool>();
        if (node["finalPostCollapseZPeakSplitEnabled"]) finalPostCollapseZPeakSplitEnabled = node["finalPostCollapseZPeakSplitEnabled"].as<bool>();
        if (node["finalZProfileRescueAddEnabled"]) finalZProfileRescueAddEnabled = node["finalZProfileRescueAddEnabled"].as<bool>();
        if (node["finalZProfileRescueMinCells"]) finalZProfileRescueMinCells = node["finalZProfileRescueMinCells"].as<int>();
        if (node["finalZProfileRescueMaxCells"]) finalZProfileRescueMaxCells = node["finalZProfileRescueMaxCells"].as<int>();
        if (node["finalZProfileRescueMaxAdded"]) finalZProfileRescueMaxAdded = node["finalZProfileRescueMaxAdded"].as<int>();
        if (node["finalZProfileRescueBoostMinCells"]) finalZProfileRescueBoostMinCells = node["finalZProfileRescueBoostMinCells"].as<int>();
        if (node["finalZProfileRescueBoostMaxCells"]) finalZProfileRescueBoostMaxCells = node["finalZProfileRescueBoostMaxCells"].as<int>();
        if (node["finalZProfileRescueBoostMaxAdded"]) finalZProfileRescueBoostMaxAdded = node["finalZProfileRescueBoostMaxAdded"].as<int>();
        if (node["finalZProfileRescueEvidenceBoostEnabled"]) finalZProfileRescueEvidenceBoostEnabled = node["finalZProfileRescueEvidenceBoostEnabled"].as<bool>();
        if (node["finalZProfileRescueEvidenceBoostMaxAdded"]) finalZProfileRescueEvidenceBoostMaxAdded = node["finalZProfileRescueEvidenceBoostMaxAdded"].as<int>();
        if (node["finalZProfileRescueEvidenceBoostMinPriorityRatio"]) finalZProfileRescueEvidenceBoostMinPriorityRatio = node["finalZProfileRescueEvidenceBoostMinPriorityRatio"].as<float>();
        if (node["finalZProfileRescueRadiusXY"]) finalZProfileRescueRadiusXY = node["finalZProfileRescueRadiusXY"].as<float>();
        if (node["finalZProfileRescueHalfWindowScaled"]) finalZProfileRescueHalfWindowScaled = node["finalZProfileRescueHalfWindowScaled"].as<float>();
        if (node["finalZProfileRescueQuantile"]) finalZProfileRescueQuantile = node["finalZProfileRescueQuantile"].as<float>();
        if (node["finalZProfileRescueMinScoreFraction"]) finalZProfileRescueMinScoreFraction = node["finalZProfileRescueMinScoreFraction"].as<float>();
        if (node["finalZProfileRescueMinShiftScaled"]) finalZProfileRescueMinShiftScaled = node["finalZProfileRescueMinShiftScaled"].as<float>();
        if (node["finalZProfileRescueMaxShiftScaled"]) finalZProfileRescueMaxShiftScaled = node["finalZProfileRescueMaxShiftScaled"].as<float>();
        if (node["finalZProfileRescueMinExistingDistance"]) finalZProfileRescueMinExistingDistance = node["finalZProfileRescueMinExistingDistance"].as<float>();
        if (node["finalZProfileRescueRadiusScale"]) finalZProfileRescueRadiusScale = node["finalZProfileRescueRadiusScale"].as<float>();
        if (node["finalZProfileRescueShiftPriorityWeight"]) finalZProfileRescueShiftPriorityWeight = node["finalZProfileRescueShiftPriorityWeight"].as<float>();
        if (node["finalZProfileRescuePeakPairEvidenceEnabled"]) finalZProfileRescuePeakPairEvidenceEnabled = node["finalZProfileRescuePeakPairEvidenceEnabled"].as<bool>();
        if (node["finalZProfileRescuePeakPairMinSliceSeparation"]) finalZProfileRescuePeakPairMinSliceSeparation = node["finalZProfileRescuePeakPairMinSliceSeparation"].as<int>();
        if (node["finalZProfileRescuePeakPairParentMaxOffsetSlices"]) finalZProfileRescuePeakPairParentMaxOffsetSlices = node["finalZProfileRescuePeakPairParentMaxOffsetSlices"].as<float>();
        if (node["finalZProfileRescuePeakPairMinPeakBalance"]) finalZProfileRescuePeakPairMinPeakBalance = node["finalZProfileRescuePeakPairMinPeakBalance"].as<float>();
        if (node["finalZProfileRescuePeakPairMinValleyProminence"]) finalZProfileRescuePeakPairMinValleyProminence = node["finalZProfileRescuePeakPairMinValleyProminence"].as<float>();
        if (node["finalZProfileRescuePeakPairRefineXyEnabled"]) finalZProfileRescuePeakPairRefineXyEnabled = node["finalZProfileRescuePeakPairRefineXyEnabled"].as<bool>();
        if (node["finalZProfileRescuePeakPairRefineXyRadius"]) finalZProfileRescuePeakPairRefineXyRadius = node["finalZProfileRescuePeakPairRefineXyRadius"].as<float>();
        if (node["finalZProfileRescuePeakPairRefineXyUseSignalTailRadius"]) finalZProfileRescuePeakPairRefineXyUseSignalTailRadius = node["finalZProfileRescuePeakPairRefineXyUseSignalTailRadius"].as<bool>();
        if (node["finalZProfileRescuePeakPairReanchorParentEnabled"]) finalZProfileRescuePeakPairReanchorParentEnabled = node["finalZProfileRescuePeakPairReanchorParentEnabled"].as<bool>();
        if (node["finalZProfileRescuePeakPairAddParentCopyEnabled"]) finalZProfileRescuePeakPairAddParentCopyEnabled = node["finalZProfileRescuePeakPairAddParentCopyEnabled"].as<bool>();
        if (node["finalBrightPairMidpointRescueEnabled"]) finalBrightPairMidpointRescueEnabled = node["finalBrightPairMidpointRescueEnabled"].as<bool>();
        if (node["finalBrightPairMidpointRescueMinCells"]) finalBrightPairMidpointRescueMinCells = node["finalBrightPairMidpointRescueMinCells"].as<int>();
        if (node["finalBrightPairMidpointRescueMaxCells"]) finalBrightPairMidpointRescueMaxCells = node["finalBrightPairMidpointRescueMaxCells"].as<int>();
        if (node["finalBrightPairMidpointRescueMaxAdded"]) finalBrightPairMidpointRescueMaxAdded = node["finalBrightPairMidpointRescueMaxAdded"].as<int>();
        if (node["finalBrightPairMidpointRescueMinDistance"]) finalBrightPairMidpointRescueMinDistance = node["finalBrightPairMidpointRescueMinDistance"].as<float>();
        if (node["finalBrightPairMidpointRescueMaxDistance"]) finalBrightPairMidpointRescueMaxDistance = node["finalBrightPairMidpointRescueMaxDistance"].as<float>();
        if (node["finalBrightPairMidpointRescueMinTop10MinusShell"]) finalBrightPairMidpointRescueMinTop10MinusShell = node["finalBrightPairMidpointRescueMinTop10MinusShell"].as<float>();
        if (node["finalBrightPairMidpointRescueRadiusScale"]) finalBrightPairMidpointRescueRadiusScale = node["finalBrightPairMidpointRescueRadiusScale"].as<float>();
        if (node["finalBrightPairMidpointRescueMinAddedDistance"]) finalBrightPairMidpointRescueMinAddedDistance = node["finalBrightPairMidpointRescueMinAddedDistance"].as<float>();
        if (node["finalBrightPairMidpointRescueMinExistingDistance"]) finalBrightPairMidpointRescueMinExistingDistance = node["finalBrightPairMidpointRescueMinExistingDistance"].as<float>();
        if (node["finalBrightPairMidpointRescueSortByExistingDistance"]) finalBrightPairMidpointRescueSortByExistingDistance = node["finalBrightPairMidpointRescueSortByExistingDistance"].as<bool>();
        if (node["finalClusterCentroidRecallRescueEnabled"]) finalClusterCentroidRecallRescueEnabled = node["finalClusterCentroidRecallRescueEnabled"].as<bool>();
        if (node["finalClusterCentroidRecallRescueMinCells"]) finalClusterCentroidRecallRescueMinCells = node["finalClusterCentroidRecallRescueMinCells"].as<int>();
        if (node["finalClusterCentroidRecallRescueMaxCells"]) finalClusterCentroidRecallRescueMaxCells = node["finalClusterCentroidRecallRescueMaxCells"].as<int>();
        if (node["finalClusterCentroidRecallRescueMaxAdded"]) finalClusterCentroidRecallRescueMaxAdded = node["finalClusterCentroidRecallRescueMaxAdded"].as<int>();
        if (node["finalClusterCentroidRecallRescueMinClusterSize"]) finalClusterCentroidRecallRescueMinClusterSize = node["finalClusterCentroidRecallRescueMinClusterSize"].as<int>();
        if (node["finalClusterCentroidRecallRescueClusterDistance"]) finalClusterCentroidRecallRescueClusterDistance = node["finalClusterCentroidRecallRescueClusterDistance"].as<float>();
        if (node["finalClusterCentroidRecallRescueMinAddedDistance"]) finalClusterCentroidRecallRescueMinAddedDistance = node["finalClusterCentroidRecallRescueMinAddedDistance"].as<float>();
        if (node["finalClusterCentroidRecallRescueMinTop10MinusShell"]) finalClusterCentroidRecallRescueMinTop10MinusShell = node["finalClusterCentroidRecallRescueMinTop10MinusShell"].as<float>();
        if (node["finalClusterCentroidRecallRescueRadiusScale"]) finalClusterCentroidRecallRescueRadiusScale = node["finalClusterCentroidRecallRescueRadiusScale"].as<float>();
        if (node["finalClusterCentroidCollapseEnabled"]) finalClusterCentroidCollapseEnabled = node["finalClusterCentroidCollapseEnabled"].as<bool>();
        if (node["finalClusterCentroidCollapseMinCells"]) finalClusterCentroidCollapseMinCells = node["finalClusterCentroidCollapseMinCells"].as<int>();
        if (node["finalClusterCentroidCollapseMaxCells"]) finalClusterCentroidCollapseMaxCells = node["finalClusterCentroidCollapseMaxCells"].as<int>();
        if (node["finalClusterCentroidCollapseMinClusterSize"]) finalClusterCentroidCollapseMinClusterSize = node["finalClusterCentroidCollapseMinClusterSize"].as<int>();
        if (node["finalClusterCentroidCollapseLinkDistance"]) finalClusterCentroidCollapseLinkDistance = node["finalClusterCentroidCollapseLinkDistance"].as<float>();
        if (node["finalClusterCentroidCollapseRadiusScale"]) finalClusterCentroidCollapseRadiusScale = node["finalClusterCentroidCollapseRadiusScale"].as<float>();
        if (node["finalClusterCentroidCollapseUseSignalWeights"]) finalClusterCentroidCollapseUseSignalWeights = node["finalClusterCentroidCollapseUseSignalWeights"].as<bool>();
        if (node["finalAdaptiveClusterDistanceEnabled"]) finalAdaptiveClusterDistanceEnabled = node["finalAdaptiveClusterDistanceEnabled"].as<bool>();
        if (node["finalAdaptiveClusterDistanceMin"]) finalAdaptiveClusterDistanceMin = node["finalAdaptiveClusterDistanceMin"].as<float>();
        if (node["finalAdaptiveClusterDistanceMax"]) finalAdaptiveClusterDistanceMax = node["finalAdaptiveClusterDistanceMax"].as<float>();
        if (node["finalAdaptiveClusterDistanceRadiusScale"]) finalAdaptiveClusterDistanceRadiusScale = node["finalAdaptiveClusterDistanceRadiusScale"].as<float>();
        if (node["finalAdaptiveClusterDistanceNearestNeighborScale"]) finalAdaptiveClusterDistanceNearestNeighborScale = node["finalAdaptiveClusterDistanceNearestNeighborScale"].as<float>();
        if (node["initialPriorClusterCollapseEnabled"]) initialPriorClusterCollapseEnabled = node["initialPriorClusterCollapseEnabled"].as<bool>();
        if (node["initialPriorCsvPath"]) initialPriorCsvPath = node["initialPriorCsvPath"].as<std::string>();
        if (node["initialPriorClusterCollapseImageScaleEnabled"]) initialPriorClusterCollapseImageScaleEnabled = node["initialPriorClusterCollapseImageScaleEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseImageRadiusScale"]) initialPriorClusterCollapseImageRadiusScale = node["initialPriorClusterCollapseImageRadiusScale"].as<float>();
        if (node["initialPriorClusterCollapseImageNearestNeighborScale"]) initialPriorClusterCollapseImageNearestNeighborScale = node["initialPriorClusterCollapseImageNearestNeighborScale"].as<float>();
        if (node["initialPriorClusterCollapseMinCells"]) initialPriorClusterCollapseMinCells = node["initialPriorClusterCollapseMinCells"].as<int>();
        if (node["initialPriorClusterCollapseMaxCells"]) initialPriorClusterCollapseMaxCells = node["initialPriorClusterCollapseMaxCells"].as<int>();
        if (node["initialPriorClusterCollapseMinClusterSize"]) initialPriorClusterCollapseMinClusterSize = node["initialPriorClusterCollapseMinClusterSize"].as<int>();
        if (node["initialPriorClusterCollapseLinkScale"]) initialPriorClusterCollapseLinkScale = node["initialPriorClusterCollapseLinkScale"].as<float>();
        if (node["initialPriorClusterCollapseMinLinkDistance"]) initialPriorClusterCollapseMinLinkDistance = node["initialPriorClusterCollapseMinLinkDistance"].as<float>();
        if (node["initialPriorClusterCollapseMaxLinkDistance"]) initialPriorClusterCollapseMaxLinkDistance = node["initialPriorClusterCollapseMaxLinkDistance"].as<float>();
        if (node["initialPriorClusterCollapseMaxGroupDiameter"]) initialPriorClusterCollapseMaxGroupDiameter = node["initialPriorClusterCollapseMaxGroupDiameter"].as<float>();
        if (node["initialPriorClusterCollapseRadiusScale"]) initialPriorClusterCollapseRadiusScale = node["initialPriorClusterCollapseRadiusScale"].as<float>();
        if (node["initialPriorClusterCollapseUseSignalWeights"]) initialPriorClusterCollapseUseSignalWeights = node["initialPriorClusterCollapseUseSignalWeights"].as<bool>();
        if (node["initialPriorClusterCollapseDensityShapeEnabled"]) initialPriorClusterCollapseDensityShapeEnabled = node["initialPriorClusterCollapseDensityShapeEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseDensityCentroidEnabled"]) initialPriorClusterCollapseDensityCentroidEnabled = node["initialPriorClusterCollapseDensityCentroidEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseDensityTwoLobeGuardEnabled"]) initialPriorClusterCollapseDensityTwoLobeGuardEnabled = node["initialPriorClusterCollapseDensityTwoLobeGuardEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseDensityUseFrameThreshold"]) initialPriorClusterCollapseDensityUseFrameThreshold = node["initialPriorClusterCollapseDensityUseFrameThreshold"].as<bool>();
        if (node["initialPriorClusterCollapseDensityMomentRadiiEnabled"]) initialPriorClusterCollapseDensityMomentRadiiEnabled = node["initialPriorClusterCollapseDensityMomentRadiiEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseDensityQuantile"]) initialPriorClusterCollapseDensityQuantile = node["initialPriorClusterCollapseDensityQuantile"].as<float>();
        if (node["initialPriorClusterCollapseDensityFrameQuantile"]) initialPriorClusterCollapseDensityFrameQuantile = node["initialPriorClusterCollapseDensityFrameQuantile"].as<float>();
        if (node["initialPriorClusterCollapseDensityPadding"]) initialPriorClusterCollapseDensityPadding = node["initialPriorClusterCollapseDensityPadding"].as<float>();
        if (node["initialPriorClusterCollapseDensityMinVoxels"]) initialPriorClusterCollapseDensityMinVoxels = node["initialPriorClusterCollapseDensityMinVoxels"].as<int>();
        if (node["initialPriorClusterCollapseDensityRadiusSigmaScale"]) initialPriorClusterCollapseDensityRadiusSigmaScale = node["initialPriorClusterCollapseDensityRadiusSigmaScale"].as<float>();
        if (node["initialPriorClusterCollapseDensityTwoLobeMinDistance"]) initialPriorClusterCollapseDensityTwoLobeMinDistance = node["initialPriorClusterCollapseDensityTwoLobeMinDistance"].as<float>();
        if (node["initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio"]) initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio = node["initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio"].as<float>();
        if (node["initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio"]) initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio = node["initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio"].as<float>();
        if (node["initialPriorClusterCollapseDensityTwoLobeMinDrop"]) initialPriorClusterCollapseDensityTwoLobeMinDrop = node["initialPriorClusterCollapseDensityTwoLobeMinDrop"].as<float>();
        if (node["initialPriorClusterCollapseSkipAboveGroupCount"]) initialPriorClusterCollapseSkipAboveGroupCount = node["initialPriorClusterCollapseSkipAboveGroupCount"].as<int>();
        if (node["initialPriorClusterCollapseSkipDiameterGuardMinCells"]) initialPriorClusterCollapseSkipDiameterGuardMinCells = node["initialPriorClusterCollapseSkipDiameterGuardMinCells"].as<int>();
        if (node["initialPriorClusterCollapseSkipDiameterGuardMaxCells"]) initialPriorClusterCollapseSkipDiameterGuardMaxCells = node["initialPriorClusterCollapseSkipDiameterGuardMaxCells"].as<int>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackEnabled"]) initialPriorClusterCollapseAmbiguousAddbackEnabled = node["initialPriorClusterCollapseAmbiguousAddbackEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMinCells"]) initialPriorClusterCollapseAmbiguousAddbackMinCells = node["initialPriorClusterCollapseAmbiguousAddbackMinCells"].as<int>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMaxCells"]) initialPriorClusterCollapseAmbiguousAddbackMaxCells = node["initialPriorClusterCollapseAmbiguousAddbackMaxCells"].as<int>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMaxAdded"]) initialPriorClusterCollapseAmbiguousAddbackMaxAdded = node["initialPriorClusterCollapseAmbiguousAddbackMaxAdded"].as<int>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup"]) initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup = node["initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup"].as<int>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter"]) initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter = node["initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter"].as<float>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance"]) initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance = node["initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance"].as<float>();
        if (node["initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell"]) initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell = node["initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell"].as<float>();
        if (node["initialPriorClusterCollapseValleyGuardEnabled"]) initialPriorClusterCollapseValleyGuardEnabled = node["initialPriorClusterCollapseValleyGuardEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseValleyMaxQ20Ratio"]) initialPriorClusterCollapseValleyMaxQ20Ratio = node["initialPriorClusterCollapseValleyMaxQ20Ratio"].as<float>();
        if (node["initialPriorClusterCollapseValleyMinDrop"]) initialPriorClusterCollapseValleyMinDrop = node["initialPriorClusterCollapseValleyMinDrop"].as<float>();
        if (node["initialPriorClusterCollapseSlabValleyGuardEnabled"]) initialPriorClusterCollapseSlabValleyGuardEnabled = node["initialPriorClusterCollapseSlabValleyGuardEnabled"].as<bool>();
        if (node["initialPriorClusterCollapseSlabValleyMaxRatio"]) initialPriorClusterCollapseSlabValleyMaxRatio = node["initialPriorClusterCollapseSlabValleyMaxRatio"].as<float>();
        if (node["initialPriorClusterCollapseSlabValleyMinDrop"]) initialPriorClusterCollapseSlabValleyMinDrop = node["initialPriorClusterCollapseSlabValleyMinDrop"].as<float>();
        if (node["initialPriorClusterCollapseSlabValleyCrossRadius"]) initialPriorClusterCollapseSlabValleyCrossRadius = node["initialPriorClusterCollapseSlabValleyCrossRadius"].as<float>();
        if (node["initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab"]) initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab = node["initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab"].as<int>();
        if (node["finalDominatedDuplicateFilterEnabled"]) finalDominatedDuplicateFilterEnabled = node["finalDominatedDuplicateFilterEnabled"].as<bool>();
        if (node["finalDominatedDuplicateFilterMinCells"]) finalDominatedDuplicateFilterMinCells = node["finalDominatedDuplicateFilterMinCells"].as<int>();
        if (node["finalDominatedDuplicateFilterMaxCells"]) finalDominatedDuplicateFilterMaxCells = node["finalDominatedDuplicateFilterMaxCells"].as<int>();
        if (node["finalDominatedDuplicateFilterDistance"]) finalDominatedDuplicateFilterDistance = node["finalDominatedDuplicateFilterDistance"].as<float>();
        if (node["finalDominatedDuplicateFilterMinVoxelRatio"]) finalDominatedDuplicateFilterMinVoxelRatio = node["finalDominatedDuplicateFilterMinVoxelRatio"].as<float>();
        if (node["finalDominatedDuplicateFilterMinSignalRatio"]) finalDominatedDuplicateFilterMinSignalRatio = node["finalDominatedDuplicateFilterMinSignalRatio"].as<float>();
        if (node["finalDominatedDuplicateFilterMinRadiusRatio"]) finalDominatedDuplicateFilterMinRadiusRatio = node["finalDominatedDuplicateFilterMinRadiusRatio"].as<float>();
        if (node["finalDominatedDuplicateFilterMaxLoserTop10MinusShell"]) finalDominatedDuplicateFilterMaxLoserTop10MinusShell = node["finalDominatedDuplicateFilterMaxLoserTop10MinusShell"].as<float>();
        if (node["finalDominatedDuplicateFilterRequireTwoSignals"]) finalDominatedDuplicateFilterRequireTwoSignals = node["finalDominatedDuplicateFilterRequireTwoSignals"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateFilterEnabled"]) finalMutualEllipsoidDuplicateFilterEnabled = node["finalMutualEllipsoidDuplicateFilterEnabled"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateFilterMinCells"]) finalMutualEllipsoidDuplicateFilterMinCells = node["finalMutualEllipsoidDuplicateFilterMinCells"].as<int>();
        if (node["finalMutualEllipsoidDuplicateFilterMaxCells"]) finalMutualEllipsoidDuplicateFilterMaxCells = node["finalMutualEllipsoidDuplicateFilterMaxCells"].as<int>();
        if (node["finalMutualEllipsoidDuplicateMaxContainment"]) finalMutualEllipsoidDuplicateMaxContainment = node["finalMutualEllipsoidDuplicateMaxContainment"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDeepOverlapEnabled"]) finalMutualEllipsoidDuplicateDeepOverlapEnabled = node["finalMutualEllipsoidDuplicateDeepOverlapEnabled"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio"]) finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio = node["finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio"].as<float>();
        if (node["finalMutualEllipsoidDuplicateOutputVoxelZScale"]) finalMutualEllipsoidDuplicateOutputVoxelZScale = node["finalMutualEllipsoidDuplicateOutputVoxelZScale"].as<float>();
        if (node["finalMutualEllipsoidDuplicateCompleteLinkEnabled"]) finalMutualEllipsoidDuplicateCompleteLinkEnabled = node["finalMutualEllipsoidDuplicateCompleteLinkEnabled"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateRequireImageFitted"]) finalMutualEllipsoidDuplicateRequireImageFitted = node["finalMutualEllipsoidDuplicateRequireImageFitted"].as<bool>();
        if (node["finalMutualEllipsoidDuplicatePreferSupportMass"]) finalMutualEllipsoidDuplicatePreferSupportMass = node["finalMutualEllipsoidDuplicatePreferSupportMass"].as<bool>();
        if (node["finalMutualEllipsoidDuplicatePreserveReanchoredPairs"]) finalMutualEllipsoidDuplicatePreserveReanchoredPairs = node["finalMutualEllipsoidDuplicatePreserveReanchoredPairs"].as<bool>();
        if (node["finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs"]) finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs = node["finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs"].as<bool>();
        if (node["finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs"]) finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs = node["finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio"]) finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio = node["finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled"]) finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled = node["finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateUnclippedContrastEnabled"]) finalMutualEllipsoidDuplicateUnclippedContrastEnabled = node["finalMutualEllipsoidDuplicateUnclippedContrastEnabled"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled"]) finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled = node["finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled"].as<bool>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance"]) finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance = node["finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance"]) finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance = node["finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakMinSeparation"]) finalMutualEllipsoidDuplicateDistinctPeakMinSeparation = node["finalMutualEllipsoidDuplicateDistinctPeakMinSeparation"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakMinBalance"]) finalMutualEllipsoidDuplicateDistinctPeakMinBalance = node["finalMutualEllipsoidDuplicateDistinctPeakMinBalance"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio"]) finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio = node["finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop"]) finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop = node["finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop"].as<float>();
        if (node["finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance"]) finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance = node["finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance"].as<float>();
        if (node["finalLowDensityArtifactFilterEnabled"]) finalLowDensityArtifactFilterEnabled = node["finalLowDensityArtifactFilterEnabled"].as<bool>();
        if (node["finalLowDensityArtifactFilterMinCells"]) finalLowDensityArtifactFilterMinCells = node["finalLowDensityArtifactFilterMinCells"].as<int>();
        if (node["finalLowDensityArtifactFilterMaxCells"]) finalLowDensityArtifactFilterMaxCells = node["finalLowDensityArtifactFilterMaxCells"].as<int>();
        if (node["finalLowDensityArtifactMaxMeanRatio"]) finalLowDensityArtifactMaxMeanRatio = node["finalLowDensityArtifactMaxMeanRatio"].as<float>();
        if (node["finalLowDensityArtifactMaxVoxelRatio"]) finalLowDensityArtifactMaxVoxelRatio = node["finalLowDensityArtifactMaxVoxelRatio"].as<float>();
        if (node["finalLowDensityArtifactMinNearestDistance"]) finalLowDensityArtifactMinNearestDistance = node["finalLowDensityArtifactMinNearestDistance"].as<float>();
        if (node["finalLowDensityArtifactMaxMajorRadiusRatio"]) finalLowDensityArtifactMaxMajorRadiusRatio = node["finalLowDensityArtifactMaxMajorRadiusRatio"].as<float>();
        if (node["finalLowDensityArtifactMaxMinorRadiusRatio"]) finalLowDensityArtifactMaxMinorRadiusRatio = node["finalLowDensityArtifactMaxMinorRadiusRatio"].as<float>();
        if (node["finalPostRefineDuplicateMergeDistance"]) finalPostRefineDuplicateMergeDistance = node["finalPostRefineDuplicateMergeDistance"].as<float>();
        if (node["finalWeakSatelliteFilterEnabled"]) finalWeakSatelliteFilterEnabled = node["finalWeakSatelliteFilterEnabled"].as<bool>();
        if (node["finalWeakSatelliteNeighborDistance"]) finalWeakSatelliteNeighborDistance = node["finalWeakSatelliteNeighborDistance"].as<float>();
        if (node["finalWeakSatelliteMaxVoxels"]) finalWeakSatelliteMaxVoxels = node["finalWeakSatelliteMaxVoxels"].as<int>();
        if (node["finalWeakSatelliteMaxTop10MinusShell"]) finalWeakSatelliteMaxTop10MinusShell = node["finalWeakSatelliteMaxTop10MinusShell"].as<float>();
        if (node["finalWeakSatelliteMaxMinorRadius"]) finalWeakSatelliteMaxMinorRadius = node["finalWeakSatelliteMaxMinorRadius"].as<float>();
        if (node["finalWeakSatelliteNeighborMinVoxels"]) finalWeakSatelliteNeighborMinVoxels = node["finalWeakSatelliteNeighborMinVoxels"].as<int>();
        if (node["finalWeakSatelliteNeighborVoxelRatio"]) finalWeakSatelliteNeighborVoxelRatio = node["finalWeakSatelliteNeighborVoxelRatio"].as<float>();
        if (node["finalSparseIsolatedFloorFilterEnabled"]) finalSparseIsolatedFloorFilterEnabled = node["finalSparseIsolatedFloorFilterEnabled"].as<bool>();
        if (node["finalSparseIsolatedFloorFilterMaxCells"]) finalSparseIsolatedFloorFilterMaxCells = node["finalSparseIsolatedFloorFilterMaxCells"].as<int>();
        if (node["finalSparseIsolatedFloorMaxMajorRadius"]) finalSparseIsolatedFloorMaxMajorRadius = node["finalSparseIsolatedFloorMaxMajorRadius"].as<float>();
        if (node["finalSparseIsolatedFloorMaxMinorRadius"]) finalSparseIsolatedFloorMaxMinorRadius = node["finalSparseIsolatedFloorMaxMinorRadius"].as<float>();
        if (node["finalSparseIsolatedFloorMinNearestDistance"]) finalSparseIsolatedFloorMinNearestDistance = node["finalSparseIsolatedFloorMinNearestDistance"].as<float>();
        if (node["finalSparseIsolatedFloorWeakSignalMinCells"]) finalSparseIsolatedFloorWeakSignalMinCells = node["finalSparseIsolatedFloorWeakSignalMinCells"].as<int>();
        if (node["finalSparseIsolatedFloorWeakSignalMaxCells"]) finalSparseIsolatedFloorWeakSignalMaxCells = node["finalSparseIsolatedFloorWeakSignalMaxCells"].as<int>();
        if (node["finalSparseIsolatedFloorMaxTop10MinusShell"]) finalSparseIsolatedFloorMaxTop10MinusShell = node["finalSparseIsolatedFloorMaxTop10MinusShell"].as<float>();
        if (node["fineShapeModelEnabled"]) fineShapeModelEnabled = node["fineShapeModelEnabled"].as<bool>();
        if (node["fineShapeModelExportCsv"]) fineShapeModelExportCsv = node["fineShapeModelExportCsv"].as<bool>();
        if (node["fineShapeModelRadiusScale"]) fineShapeModelRadiusScale = node["fineShapeModelRadiusScale"].as<float>();
        if (node["fineShapeModelMinRadius"]) fineShapeModelMinRadius = node["fineShapeModelMinRadius"].as<float>();
        if (node["fineShapeModelMaxRadius"]) fineShapeModelMaxRadius = node["fineShapeModelMaxRadius"].as<float>();
        if (node["fineShapeModelThresholdQuantile"]) fineShapeModelThresholdQuantile = node["fineShapeModelThresholdQuantile"].as<float>();
        if (node["fineShapeModelThresholdFloor"]) fineShapeModelThresholdFloor = node["fineShapeModelThresholdFloor"].as<float>();
        if (node["fineShapeModelSeedSearchRadius"]) fineShapeModelSeedSearchRadius = node["fineShapeModelSeedSearchRadius"].as<float>();
        if (node["fineShapeModelSeedFallbackFraction"]) fineShapeModelSeedFallbackFraction = node["fineShapeModelSeedFallbackFraction"].as<float>();
        if (node["fineShapeModelMaxVoxelsPerCell"]) fineShapeModelMaxVoxelsPerCell = node["fineShapeModelMaxVoxelsPerCell"].as<int>();
        if (node["fusionEnabled"]) fusionEnabled = node["fusionEnabled"].as<bool>();
        if (node["fusionStartFrame"]) fusionStartFrame = node["fusionStartFrame"].as<int>();
        if (node["fusionEveryNFrames"]) fusionEveryNFrames = std::max(1, node["fusionEveryNFrames"].as<int>());
        if (node["fusionMinDistanceToExisting"]) fusionMinDistanceToExisting = node["fusionMinDistanceToExisting"].as<float>();
        if (node["fusionMinVoxels"]) fusionMinVoxels = node["fusionMinVoxels"].as<int>();
        if (node["fusionMinTop10MinusShell"]) fusionMinTop10MinusShell = node["fusionMinTop10MinusShell"].as<float>();
        if (node["fusionMaxAddedPerFrame"]) fusionMaxAddedPerFrame = node["fusionMaxAddedPerFrame"].as<int>();
        if (node["fusionRadiusScale"]) fusionRadiusScale = node["fusionRadiusScale"].as<float>();
        if (node["fusionBrightness"]) fusionBrightness = node["fusionBrightness"].as<float>();
        if (node["fusionNamePrefix"]) fusionNamePrefix = node["fusionNamePrefix"].as<std::string>();
        if (node["fusionRepairCloseCellsEnabled"]) fusionRepairCloseCellsEnabled = node["fusionRepairCloseCellsEnabled"].as<bool>();
        if (node["fusionRepairMaxDistance"]) fusionRepairMaxDistance = node["fusionRepairMaxDistance"].as<float>();
        if (node["fusionRepairRadiusRatio"]) fusionRepairRadiusRatio = node["fusionRepairRadiusRatio"].as<float>();
        if (node["fusionRepairPositionBlend"]) fusionRepairPositionBlend = node["fusionRepairPositionBlend"].as<float>();
        if (node["fusionRepairRadiusBlend"]) fusionRepairRadiusBlend = node["fusionRepairRadiusBlend"].as<float>();
        if (node["fusionCenterPriorEnabled"]) fusionCenterPriorEnabled = node["fusionCenterPriorEnabled"].as<bool>();
        if (node["fusionGlobalLumenCenterAssignmentEnabled"]) fusionGlobalLumenCenterAssignmentEnabled = node["fusionGlobalLumenCenterAssignmentEnabled"].as<bool>();
        if (node["fusionCenterPriorMaxDistance"]) fusionCenterPriorMaxDistance = node["fusionCenterPriorMaxDistance"].as<float>();
        if (node["fusionCenterPriorPositionBlend"]) fusionCenterPriorPositionBlend = node["fusionCenterPriorPositionBlend"].as<float>();
        if (node["fusionCenterPriorRadiusBlend"]) fusionCenterPriorRadiusBlend = node["fusionCenterPriorRadiusBlend"].as<float>();
        if (node["fusionCenterPriorClusterCollapseEnabled"]) fusionCenterPriorClusterCollapseEnabled = node["fusionCenterPriorClusterCollapseEnabled"].as<bool>();
        if (node["fusionCenterPriorClusterCollapseMaxCells"]) fusionCenterPriorClusterCollapseMaxCells = node["fusionCenterPriorClusterCollapseMaxCells"].as<int>();
        if (node["fusionCenterPriorClusterCollapseRadius"]) fusionCenterPriorClusterCollapseRadius = node["fusionCenterPriorClusterCollapseRadius"].as<float>();
        if (node["fusionCenterPriorClusterCollapseMinCandidates"]) fusionCenterPriorClusterCollapseMinCandidates = node["fusionCenterPriorClusterCollapseMinCandidates"].as<int>();
        if (node["fusionCenterPriorClusterCollapseMaxDiameter"]) fusionCenterPriorClusterCollapseMaxDiameter = node["fusionCenterPriorClusterCollapseMaxDiameter"].as<float>();
        if (node["fusionCenterPriorClusterCollapsePositionBlend"]) fusionCenterPriorClusterCollapsePositionBlend = node["fusionCenterPriorClusterCollapsePositionBlend"].as<float>();
        if (node["fusionCenterPriorClusterCollapseUseSeparateZBlend"]) fusionCenterPriorClusterCollapseUseSeparateZBlend = node["fusionCenterPriorClusterCollapseUseSeparateZBlend"].as<bool>();
        if (node["fusionCenterPriorClusterCollapseZBlend"]) fusionCenterPriorClusterCollapseZBlend = node["fusionCenterPriorClusterCollapseZBlend"].as<float>();
        if (node["fusionCenterPriorClusterCollapseForceReanchorEnabled"]) fusionCenterPriorClusterCollapseForceReanchorEnabled = node["fusionCenterPriorClusterCollapseForceReanchorEnabled"].as<bool>();
        if (node["fusionCenterPriorClusterCollapseForceReanchorMinDistance"]) fusionCenterPriorClusterCollapseForceReanchorMinDistance = node["fusionCenterPriorClusterCollapseForceReanchorMinDistance"].as<float>();
        if (node["fusionCenterPriorClusterCollapseForceReanchorMaxDistance"]) fusionCenterPriorClusterCollapseForceReanchorMaxDistance = node["fusionCenterPriorClusterCollapseForceReanchorMaxDistance"].as<float>();
        if (node["fusionCenterPriorClusterCollapseForceReanchorMinVoxels"]) fusionCenterPriorClusterCollapseForceReanchorMinVoxels = node["fusionCenterPriorClusterCollapseForceReanchorMinVoxels"].as<int>();
        if (node["fusionCenterPriorClusterCollapseForceReanchorMinSignal"]) fusionCenterPriorClusterCollapseForceReanchorMinSignal = node["fusionCenterPriorClusterCollapseForceReanchorMinSignal"].as<float>();
        if (node["fusionCenterPriorClusterCollapseForceReanchorMinFrame"]) fusionCenterPriorClusterCollapseForceReanchorMinFrame = node["fusionCenterPriorClusterCollapseForceReanchorMinFrame"].as<int>();
        if (node["fusionCenterPriorClusterCollapseDistanceWeightScale"]) fusionCenterPriorClusterCollapseDistanceWeightScale = node["fusionCenterPriorClusterCollapseDistanceWeightScale"].as<float>();
        if (node["fusionSplitPriorRejectCollapsedCenterClusterPairs"]) fusionSplitPriorRejectCollapsedCenterClusterPairs = node["fusionSplitPriorRejectCollapsedCenterClusterPairs"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairRescueEnabled"]) fusionSplitPriorCollapsedCenterPairRescueEnabled = node["fusionSplitPriorCollapsedCenterPairRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairRescueMinSeparation"]) fusionSplitPriorCollapsedCenterPairRescueMinSeparation = node["fusionSplitPriorCollapsedCenterPairRescueMinSeparation"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairRescueMinParentShape"]) fusionSplitPriorCollapsedCenterPairRescueMinParentShape = node["fusionSplitPriorCollapsedCenterPairRescueMinParentShape"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairRescueMinParentDistanceBalance"]) fusionSplitPriorCollapsedCenterPairRescueMinParentDistanceBalance = node["fusionSplitPriorCollapsedCenterPairRescueMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairRescueMinWindowBoth"]) fusionSplitPriorCollapsedCenterPairRescueMinWindowBoth = node["fusionSplitPriorCollapsedCenterPairRescueMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricRescueEnabled"]) fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricRescueEnabled = node["fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentShape"]) fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentShape = node["fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentShape"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentDistanceBalance"]) fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentDistanceBalance = node["fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowRescueEnabled"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowRescueEnabled = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentShape"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentShape = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentShape"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSeparation"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSeparation = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSeparation"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentDistanceBalance"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentDistanceBalance = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinWindowBoth"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinWindowBoth = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinVoxels"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinVoxels = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinVoxels"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSignal"]) fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSignal = node["fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSignal"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueEnabled"]) fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueEnabled = node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMaxClusterSize"]) fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMaxClusterSize = node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMaxClusterSize"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSpanFraction"]) fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSpanFraction = node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSpanFraction"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinParentDistanceBalance"]) fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinParentDistanceBalance = node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinVoxels"]) fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinVoxels = node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinVoxels"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSignal"]) fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSignal = node["fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSignal"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeRescueEnabled"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeRescueEnabled = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentShape"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentShape = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentShape"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSeparation"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSeparation = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSeparation"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentDistanceBalance"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentDistanceBalance = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinWindowBoth"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinWindowBoth = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMaxClusterSize"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMaxClusterSize = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMaxClusterSize"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSpanFraction"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSpanFraction = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSpanFraction"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinVoxels"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinVoxels = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinVoxels"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSignal"]) fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSignal = node["fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSignal"].as<float>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableEnabled"]) fusionSplitPriorTemporalRepairWideCleanSelectableEnabled = node["fusionSplitPriorTemporalRepairWideCleanSelectableEnabled"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMinParentShape"]) fusionSplitPriorTemporalRepairWideCleanSelectableMinParentShape = node["fusionSplitPriorTemporalRepairWideCleanSelectableMinParentShape"].as<float>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMinSeparation"]) fusionSplitPriorTemporalRepairWideCleanSelectableMinSeparation = node["fusionSplitPriorTemporalRepairWideCleanSelectableMinSeparation"].as<float>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMinParentDistanceBalance"]) fusionSplitPriorTemporalRepairWideCleanSelectableMinParentDistanceBalance = node["fusionSplitPriorTemporalRepairWideCleanSelectableMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMinWindowBoth"]) fusionSplitPriorTemporalRepairWideCleanSelectableMinWindowBoth = node["fusionSplitPriorTemporalRepairWideCleanSelectableMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMinVoxels"]) fusionSplitPriorTemporalRepairWideCleanSelectableMinVoxels = node["fusionSplitPriorTemporalRepairWideCleanSelectableMinVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMinSignal"]) fusionSplitPriorTemporalRepairWideCleanSelectableMinSignal = node["fusionSplitPriorTemporalRepairWideCleanSelectableMinSignal"].as<float>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableMaxScore"]) fusionSplitPriorTemporalRepairWideCleanSelectableMaxScore = node["fusionSplitPriorTemporalRepairWideCleanSelectableMaxScore"].as<float>();
        if (node["fusionSplitPriorTemporalRepairWideCleanSelectableSelectionBonus"]) fusionSplitPriorTemporalRepairWideCleanSelectableSelectionBonus = node["fusionSplitPriorTemporalRepairWideCleanSelectableSelectionBonus"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableEnabled"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableEnabled = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableEnabled"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentShape"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentShape = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentShape"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSeparation"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSeparation = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSeparation"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentDistanceBalance"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentDistanceBalance = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWindowBoth"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWindowBoth = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinStrongVoxels"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinStrongVoxels = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinStrongVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWeakVoxels"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWeakVoxels = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWeakVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSignal"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSignal = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSignal"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxNeighborClaimPenalty"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxNeighborClaimPenalty = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxParentPersistencePenalty"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxParentPersistencePenalty = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxRankingSoftPenalty"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxRankingSoftPenalty = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxScore"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxScore = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxScore"].as<float>();
        if (node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableSelectionBonus"]) fusionSplitPriorTemporalRepairAsymmetricStrongSelectableSelectionBonus = node["fusionSplitPriorTemporalRepairAsymmetricStrongSelectableSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueEnabled"]) fusionSplitPriorCollapsedCenterPairSoftRescueEnabled = node["fusionSplitPriorCollapsedCenterPairSoftRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueRequireParentShape"]) fusionSplitPriorCollapsedCenterPairSoftRescueRequireParentShape = node["fusionSplitPriorCollapsedCenterPairSoftRescueRequireParentShape"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueAllowAsymmetricBalance"]) fusionSplitPriorCollapsedCenterPairSoftRescueAllowAsymmetricBalance = node["fusionSplitPriorCollapsedCenterPairSoftRescueAllowAsymmetricBalance"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueMaxCells"]) fusionSplitPriorCollapsedCenterPairSoftRescueMaxCells = node["fusionSplitPriorCollapsedCenterPairSoftRescueMaxCells"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueMinSeparationFraction"]) fusionSplitPriorCollapsedCenterPairSoftRescueMinSeparationFraction = node["fusionSplitPriorCollapsedCenterPairSoftRescueMinSeparationFraction"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueMinVoxels"]) fusionSplitPriorCollapsedCenterPairSoftRescueMinVoxels = node["fusionSplitPriorCollapsedCenterPairSoftRescueMinVoxels"].as<int>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueMinSignal"]) fusionSplitPriorCollapsedCenterPairSoftRescueMinSignal = node["fusionSplitPriorCollapsedCenterPairSoftRescueMinSignal"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueAllowWeakEvidencePenalty"]) fusionSplitPriorCollapsedCenterPairSoftRescueAllowWeakEvidencePenalty = node["fusionSplitPriorCollapsedCenterPairSoftRescueAllowWeakEvidencePenalty"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueRequireBridgePreviewWeak"]) fusionSplitPriorCollapsedCenterPairSoftRescueRequireBridgePreviewWeak = node["fusionSplitPriorCollapsedCenterPairSoftRescueRequireBridgePreviewWeak"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenaltyEnabled"]) fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenaltyEnabled = node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenaltyEnabled"].as<bool>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxParentShape"]) fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxParentShape = node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxParentShape"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxSeparation"]) fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxSeparation = node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxSeparation"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMinValley"]) fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMinValley = node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMinValley"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenalty"]) fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenalty = node["fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenalty"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakVoxelFraction"]) fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakVoxelFraction = node["fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakVoxelFraction"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakSignalFraction"]) fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakSignalFraction = node["fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakSignalFraction"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueSeparationPenaltyWeight"]) fusionSplitPriorCollapsedCenterPairSoftRescueSeparationPenaltyWeight = node["fusionSplitPriorCollapsedCenterPairSoftRescueSeparationPenaltyWeight"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueShapePenaltyWeight"]) fusionSplitPriorCollapsedCenterPairSoftRescueShapePenaltyWeight = node["fusionSplitPriorCollapsedCenterPairSoftRescueShapePenaltyWeight"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueBalancePenaltyWeight"]) fusionSplitPriorCollapsedCenterPairSoftRescueBalancePenaltyWeight = node["fusionSplitPriorCollapsedCenterPairSoftRescueBalancePenaltyWeight"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueVoxelPenaltyWeight"]) fusionSplitPriorCollapsedCenterPairSoftRescueVoxelPenaltyWeight = node["fusionSplitPriorCollapsedCenterPairSoftRescueVoxelPenaltyWeight"].as<float>();
        if (node["fusionSplitPriorCollapsedCenterPairSoftRescueSignalPenaltyWeight"]) fusionSplitPriorCollapsedCenterPairSoftRescueSignalPenaltyWeight = node["fusionSplitPriorCollapsedCenterPairSoftRescueSignalPenaltyWeight"].as<float>();
        if (node["fusionCenterPriorFarSingleEnabled"]) fusionCenterPriorFarSingleEnabled = node["fusionCenterPriorFarSingleEnabled"].as<bool>();
        if (node["fusionCenterPriorFarSingleMaxCells"]) fusionCenterPriorFarSingleMaxCells = node["fusionCenterPriorFarSingleMaxCells"].as<int>();
        if (node["fusionCenterPriorFarSingleMinDistance"]) fusionCenterPriorFarSingleMinDistance = node["fusionCenterPriorFarSingleMinDistance"].as<float>();
        if (node["fusionCenterPriorFarSingleMaxDistance"]) fusionCenterPriorFarSingleMaxDistance = node["fusionCenterPriorFarSingleMaxDistance"].as<float>();
        if (node["fusionCenterPriorFarSingleMinVoxels"]) fusionCenterPriorFarSingleMinVoxels = node["fusionCenterPriorFarSingleMinVoxels"].as<int>();
        if (node["fusionCenterPriorFarSingleMinSignal"]) fusionCenterPriorFarSingleMinSignal = node["fusionCenterPriorFarSingleMinSignal"].as<float>();
        if (node["fusionCenterPriorFarSinglePositionBlend"]) fusionCenterPriorFarSinglePositionBlend = node["fusionCenterPriorFarSinglePositionBlend"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleEnabled"]) fusionCenterPriorYoungFarSingleEnabled = node["fusionCenterPriorYoungFarSingleEnabled"].as<bool>();
        if (node["fusionCenterPriorYoungFarSingleMaxAgeFrames"]) fusionCenterPriorYoungFarSingleMaxAgeFrames = node["fusionCenterPriorYoungFarSingleMaxAgeFrames"].as<int>();
        if (node["fusionCenterPriorYoungFarSingleRequireLineageParent"]) fusionCenterPriorYoungFarSingleRequireLineageParent = node["fusionCenterPriorYoungFarSingleRequireLineageParent"].as<bool>();
        if (node["fusionCenterPriorYoungFarSingleMaxCells"]) fusionCenterPriorYoungFarSingleMaxCells = node["fusionCenterPriorYoungFarSingleMaxCells"].as<int>();
        if (node["fusionCenterPriorYoungFarSingleMinDistance"]) fusionCenterPriorYoungFarSingleMinDistance = node["fusionCenterPriorYoungFarSingleMinDistance"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleMaxDistance"]) fusionCenterPriorYoungFarSingleMaxDistance = node["fusionCenterPriorYoungFarSingleMaxDistance"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleMinVoxels"]) fusionCenterPriorYoungFarSingleMinVoxels = node["fusionCenterPriorYoungFarSingleMinVoxels"].as<int>();
        if (node["fusionCenterPriorYoungFarSingleMinSignal"]) fusionCenterPriorYoungFarSingleMinSignal = node["fusionCenterPriorYoungFarSingleMinSignal"].as<float>();
        if (node["fusionCenterPriorYoungFarSinglePositionBlend"]) fusionCenterPriorYoungFarSinglePositionBlend = node["fusionCenterPriorYoungFarSinglePositionBlend"].as<float>();
        if (node["fusionCenterPriorYoungFarSinglePreferPositiveZShift"]) fusionCenterPriorYoungFarSinglePreferPositiveZShift = node["fusionCenterPriorYoungFarSinglePreferPositiveZShift"].as<bool>();
        if (node["fusionCenterPriorYoungFarSingleMinPositiveZShift"]) fusionCenterPriorYoungFarSingleMinPositiveZShift = node["fusionCenterPriorYoungFarSingleMinPositiveZShift"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleMinExtraZShift"]) fusionCenterPriorYoungFarSingleMinExtraZShift = node["fusionCenterPriorYoungFarSingleMinExtraZShift"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleForceReanchorEnabled"]) fusionCenterPriorYoungFarSingleForceReanchorEnabled = node["fusionCenterPriorYoungFarSingleForceReanchorEnabled"].as<bool>();
        if (node["fusionCenterPriorYoungFarSingleForceReanchorMinPositiveZShift"]) fusionCenterPriorYoungFarSingleForceReanchorMinPositiveZShift = node["fusionCenterPriorYoungFarSingleForceReanchorMinPositiveZShift"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterCenterEnabled"]) fusionCenterPriorYoungFarSingleProtectClusterCenterEnabled = node["fusionCenterPriorYoungFarSingleProtectClusterCenterEnabled"].as<bool>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterMinCandidates"]) fusionCenterPriorYoungFarSingleProtectClusterMinCandidates = node["fusionCenterPriorYoungFarSingleProtectClusterMinCandidates"].as<int>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterMinVoxels"]) fusionCenterPriorYoungFarSingleProtectClusterMinVoxels = node["fusionCenterPriorYoungFarSingleProtectClusterMinVoxels"].as<int>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterMinSignal"]) fusionCenterPriorYoungFarSingleProtectClusterMinSignal = node["fusionCenterPriorYoungFarSingleProtectClusterMinSignal"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterMaxDistance"]) fusionCenterPriorYoungFarSingleProtectClusterMaxDistance = node["fusionCenterPriorYoungFarSingleProtectClusterMaxDistance"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterMinSignalAdvantage"]) fusionCenterPriorYoungFarSingleProtectClusterMinSignalAdvantage = node["fusionCenterPriorYoungFarSingleProtectClusterMinSignalAdvantage"].as<float>();
        if (node["fusionCenterPriorYoungFarSingleProtectClusterMinVoxelRatio"]) fusionCenterPriorYoungFarSingleProtectClusterMinVoxelRatio = node["fusionCenterPriorYoungFarSingleProtectClusterMinVoxelRatio"].as<float>();
        if (node["fusionCenterPriorModerateAnchorPcaGuardRelaxEnabled"]) fusionCenterPriorModerateAnchorPcaGuardRelaxEnabled = node["fusionCenterPriorModerateAnchorPcaGuardRelaxEnabled"].as<bool>();
        if (node["fusionCenterPriorModerateAnchorPcaGuardRelaxMaxCells"]) fusionCenterPriorModerateAnchorPcaGuardRelaxMaxCells = node["fusionCenterPriorModerateAnchorPcaGuardRelaxMaxCells"].as<int>();
        if (node["fusionCenterPriorModerateAnchorPcaGuardRelaxMaxDistance"]) fusionCenterPriorModerateAnchorPcaGuardRelaxMaxDistance = node["fusionCenterPriorModerateAnchorPcaGuardRelaxMaxDistance"].as<float>();
        if (node["fusionCenterPriorModerateAnchorPcaGuardRelaxMinVoxels"]) fusionCenterPriorModerateAnchorPcaGuardRelaxMinVoxels = node["fusionCenterPriorModerateAnchorPcaGuardRelaxMinVoxels"].as<int>();
        if (node["fusionCenterPriorModerateAnchorPcaGuardRelaxMinSignal"]) fusionCenterPriorModerateAnchorPcaGuardRelaxMinSignal = node["fusionCenterPriorModerateAnchorPcaGuardRelaxMinSignal"].as<float>();
        if (node["fusionCenterPriorModerateAnchorPcaGuardRelaxMinShape"]) fusionCenterPriorModerateAnchorPcaGuardRelaxMinShape = node["fusionCenterPriorModerateAnchorPcaGuardRelaxMinShape"].as<float>();
        if (node["fusionSplitPriorEnabled"]) fusionSplitPriorEnabled = node["fusionSplitPriorEnabled"].as<bool>();
        if (node["fusionSplitPriorForceSchedule"]) fusionSplitPriorForceSchedule = node["fusionSplitPriorForceSchedule"].as<bool>();
        if (node["fusionSplitPriorSkipRandomSplits"]) fusionSplitPriorSkipRandomSplits = node["fusionSplitPriorSkipRandomSplits"].as<bool>();
        if (node["fusionSplitPriorGuidedOnly"]) fusionSplitPriorGuidedOnly = node["fusionSplitPriorGuidedOnly"].as<bool>();
        if (node["fusionSplitPriorMaxParentDistance"]) fusionSplitPriorMaxParentDistance = node["fusionSplitPriorMaxParentDistance"].as<float>();
        if (node["fusionSplitPriorParentRadiusScale"]) fusionSplitPriorParentRadiusScale = node["fusionSplitPriorParentRadiusScale"].as<float>();
        if (node["fusionSplitPriorMinSeparation"]) fusionSplitPriorMinSeparation = node["fusionSplitPriorMinSeparation"].as<float>();
        if (node["fusionSplitPriorMinSeparationRadiusScale"]) fusionSplitPriorMinSeparationRadiusScale = node["fusionSplitPriorMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorRoundParentMaxShape"]) fusionSplitPriorRoundParentMaxShape = node["fusionSplitPriorRoundParentMaxShape"].as<float>();
        if (node["fusionSplitPriorRoundParentMinSeparationRadiusScale"]) fusionSplitPriorRoundParentMinSeparationRadiusScale = node["fusionSplitPriorRoundParentMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorMaxSeparation"]) fusionSplitPriorMaxSeparation = node["fusionSplitPriorMaxSeparation"].as<float>();
        if (node["fusionSplitPriorMaxSeparationRadiusScale"]) fusionSplitPriorMaxSeparationRadiusScale = node["fusionSplitPriorMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorMaxMidpointDistance"]) fusionSplitPriorMaxMidpointDistance = node["fusionSplitPriorMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorMaxMidpointRadiusScale"]) fusionSplitPriorMaxMidpointRadiusScale = node["fusionSplitPriorMaxMidpointRadiusScale"].as<float>();
        if (node["fusionSplitPriorMaxScore"]) fusionSplitPriorMaxScore = node["fusionSplitPriorMaxScore"].as<float>();
        if (node["fusionSplitPriorMinVoxels"]) fusionSplitPriorMinVoxels = node["fusionSplitPriorMinVoxels"].as<int>();
        if (node["fusionSplitPriorMinTop10MinusShell"]) fusionSplitPriorMinTop10MinusShell = node["fusionSplitPriorMinTop10MinusShell"].as<float>();
        if (node["fusionSplitPriorElongatedParentRescueEnabled"]) fusionSplitPriorElongatedParentRescueEnabled = node["fusionSplitPriorElongatedParentRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorElongatedParentMinShape"]) fusionSplitPriorElongatedParentMinShape = node["fusionSplitPriorElongatedParentMinShape"].as<float>();
        if (node["fusionSplitPriorElongatedParentMaxScore"]) fusionSplitPriorElongatedParentMaxScore = node["fusionSplitPriorElongatedParentMaxScore"].as<float>();
        if (node["fusionSplitPriorElongatedParentScoreBonus"]) fusionSplitPriorElongatedParentScoreBonus = node["fusionSplitPriorElongatedParentScoreBonus"].as<float>();
        if (node["fusionSplitPriorElongatedParentMaxNeighborClaimPenalty"]) fusionSplitPriorElongatedParentMaxNeighborClaimPenalty = node["fusionSplitPriorElongatedParentMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorMidpointWeight"]) fusionSplitPriorMidpointWeight = node["fusionSplitPriorMidpointWeight"].as<float>();
        if (node["fusionSplitPriorSeparationPenaltyWeight"]) fusionSplitPriorSeparationPenaltyWeight = node["fusionSplitPriorSeparationPenaltyWeight"].as<float>();
        if (node["fusionSplitPriorSignalBonusWeight"]) fusionSplitPriorSignalBonusWeight = node["fusionSplitPriorSignalBonusWeight"].as<float>();
        if (node["fusionSplitPriorLocalDensityFeatureRadius"]) fusionSplitPriorLocalDensityFeatureRadius = node["fusionSplitPriorLocalDensityFeatureRadius"].as<float>();
        if (node["fusionSplitPriorConflictReplacementEnabled"]) fusionSplitPriorConflictReplacementEnabled = node["fusionSplitPriorConflictReplacementEnabled"].as<bool>();
        if (node["fusionSplitPriorConflictCloseParentRadiusScale"]) fusionSplitPriorConflictCloseParentRadiusScale = node["fusionSplitPriorConflictCloseParentRadiusScale"].as<float>();
        if (node["fusionSplitPriorConflictMinNewSeparationRadiusScale"]) fusionSplitPriorConflictMinNewSeparationRadiusScale = node["fusionSplitPriorConflictMinNewSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorConflictMinSeparationDrop"]) fusionSplitPriorConflictMinSeparationDrop = node["fusionSplitPriorConflictMinSeparationDrop"].as<float>();
        if (node["fusionSplitPriorConflictMinOldScoreForReplacement"]) fusionSplitPriorConflictMinOldScoreForReplacement = node["fusionSplitPriorConflictMinOldScoreForReplacement"].as<float>();
        if (node["fusionSplitPriorSuppressConflictPenaltiesForAsymmetricClose"]) fusionSplitPriorSuppressConflictPenaltiesForAsymmetricClose = node["fusionSplitPriorSuppressConflictPenaltiesForAsymmetricClose"].as<bool>();
        if (node["fusionSplitPriorMaxPriorsPerFrame"]) fusionSplitPriorMaxPriorsPerFrame = node["fusionSplitPriorMaxPriorsPerFrame"].as<int>();
        if (node["fusionSplitPriorWindowEnabled"]) fusionSplitPriorWindowEnabled = node["fusionSplitPriorWindowEnabled"].as<bool>();
        if (node["fusionSplitPriorWindowSize"]) fusionSplitPriorWindowSize = node["fusionSplitPriorWindowSize"].as<int>();
        if (node["fusionSplitPriorWindowMatchDistance"]) fusionSplitPriorWindowMatchDistance = node["fusionSplitPriorWindowMatchDistance"].as<float>();
        if (node["fusionSplitPriorWindowMatchDistancePerFrame"]) fusionSplitPriorWindowMatchDistancePerFrame = node["fusionSplitPriorWindowMatchDistancePerFrame"].as<float>();
        if (node["fusionSplitPriorWindowDaughterSupportBonus"]) fusionSplitPriorWindowDaughterSupportBonus = node["fusionSplitPriorWindowDaughterSupportBonus"].as<float>();
        if (node["fusionSplitPriorWindowMissingDaughterPenalty"]) fusionSplitPriorWindowMissingDaughterPenalty = node["fusionSplitPriorWindowMissingDaughterPenalty"].as<float>();
        if (node["fusionSplitPriorWindowParentPersistencePenalty"]) fusionSplitPriorWindowParentPersistencePenalty = node["fusionSplitPriorWindowParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorWindowBalancedDaughterBonus"]) fusionSplitPriorWindowBalancedDaughterBonus = node["fusionSplitPriorWindowBalancedDaughterBonus"].as<float>();
        if (node["fusionSplitPriorWindowBalancedMinParentDistanceBalance"]) fusionSplitPriorWindowBalancedMinParentDistanceBalance = node["fusionSplitPriorWindowBalancedMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWindowPairMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealWindowPairMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealWindowPairMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWindowPairMaxScore"]) fusionSplitPriorCleanTwoRealWindowPairMaxScore = node["fusionSplitPriorCleanTwoRealWindowPairMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementRescueEnabled"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementRescueEnabled = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoEnabled"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoEnabled = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentShape"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentShape = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinSeparation"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinSeparation = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinSeparation"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinFarParentDistance"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinFarParentDistance = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinFarParentDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinWindowBoth"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMinWindowBoth = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowMissing"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowMissing = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowParentPersists"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowParentPersists = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementAllowPartialFutureWithParentPersistence"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementAllowPartialFutureWithParentPersistence = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementAllowPartialFutureWithParentPersistence"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxScore"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxScore = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxAnchorScoreDelta"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxAnchorScoreDelta = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxAnchorScoreDelta"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinVoxels"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMinVoxels = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSignal"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSignal = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinNearParentDistance"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMinNearParentDistance = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinNearParentDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSeparationRadiusScale"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSeparationRadiusScale = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorReplacementSelectionBonus"]) fusionSplitPriorCleanTwoRealParentAnchorReplacementSelectionBonus = node["fusionSplitPriorCleanTwoRealParentAnchorReplacementSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementEnabled"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementEnabled = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxParentDistanceBalance"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxParentDistanceBalance = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxNearParentDistance"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxNearParentDistance = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxNearParentDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinFarParentDistance"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinFarParentDistance = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinFarParentDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSeparationRadiusScale"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSeparationRadiusScale = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinVoxels"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinVoxels = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSignal"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSignal = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxScore"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxScore = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementSelectionBonus"]) fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementSelectionBonus = node["fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceSelectorEnabled"]) fusionSplitPriorCompositeEvidenceSelectorEnabled = node["fusionSplitPriorCompositeEvidenceSelectorEnabled"].as<bool>();
        if (node["fusionSplitPriorCompositeEvidenceMinWindowBoth"]) fusionSplitPriorCompositeEvidenceMinWindowBoth = node["fusionSplitPriorCompositeEvidenceMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorCompositeEvidenceMaxWindowMissing"]) fusionSplitPriorCompositeEvidenceMaxWindowMissing = node["fusionSplitPriorCompositeEvidenceMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorCompositeEvidenceMaxWindowParentPersists"]) fusionSplitPriorCompositeEvidenceMaxWindowParentPersists = node["fusionSplitPriorCompositeEvidenceMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorCompositeEvidenceMinWeakVoxels"]) fusionSplitPriorCompositeEvidenceMinWeakVoxels = node["fusionSplitPriorCompositeEvidenceMinWeakVoxels"].as<int>();
        if (node["fusionSplitPriorCompositeEvidenceMinStrongVoxels"]) fusionSplitPriorCompositeEvidenceMinStrongVoxels = node["fusionSplitPriorCompositeEvidenceMinStrongVoxels"].as<int>();
        if (node["fusionSplitPriorCompositeEvidenceMinWeakSignal"]) fusionSplitPriorCompositeEvidenceMinWeakSignal = node["fusionSplitPriorCompositeEvidenceMinWeakSignal"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMinStrongSignal"]) fusionSplitPriorCompositeEvidenceMinStrongSignal = node["fusionSplitPriorCompositeEvidenceMinStrongSignal"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMinSeparationRadiusScale"]) fusionSplitPriorCompositeEvidenceMinSeparationRadiusScale = node["fusionSplitPriorCompositeEvidenceMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMaxMidpointDistance"]) fusionSplitPriorCompositeEvidenceMaxMidpointDistance = node["fusionSplitPriorCompositeEvidenceMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMaxRankingSoftPenalty"]) fusionSplitPriorCompositeEvidenceMaxRankingSoftPenalty = node["fusionSplitPriorCompositeEvidenceMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMaxNeighborPenalty"]) fusionSplitPriorCompositeEvidenceMaxNeighborPenalty = node["fusionSplitPriorCompositeEvidenceMaxNeighborPenalty"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMaxParentPersistencePenalty"]) fusionSplitPriorCompositeEvidenceMaxParentPersistencePenalty = node["fusionSplitPriorCompositeEvidenceMaxParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMaxContinuationPenalty"]) fusionSplitPriorCompositeEvidenceMaxContinuationPenalty = node["fusionSplitPriorCompositeEvidenceMaxContinuationPenalty"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceMaxScore"]) fusionSplitPriorCompositeEvidenceMaxScore = node["fusionSplitPriorCompositeEvidenceMaxScore"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceSelectionBonus"]) fusionSplitPriorCompositeEvidenceSelectionBonus = node["fusionSplitPriorCompositeEvidenceSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCompositeEvidenceRespectDuplicateGuardsEnabled"]) fusionSplitPriorCompositeEvidenceRespectDuplicateGuardsEnabled = node["fusionSplitPriorCompositeEvidenceRespectDuplicateGuardsEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOwnershipProtectionEnabled"]) fusionSplitPriorParentAnchorOwnershipProtectionEnabled = node["fusionSplitPriorParentAnchorOwnershipProtectionEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOwnershipMinWindowBoth"]) fusionSplitPriorParentAnchorOwnershipMinWindowBoth = node["fusionSplitPriorParentAnchorOwnershipMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorOwnershipMaxWindowMissing"]) fusionSplitPriorParentAnchorOwnershipMaxWindowMissing = node["fusionSplitPriorParentAnchorOwnershipMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorOwnershipMaxWindowParentPersists"]) fusionSplitPriorParentAnchorOwnershipMaxWindowParentPersists = node["fusionSplitPriorParentAnchorOwnershipMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorOwnershipMinVoxels"]) fusionSplitPriorParentAnchorOwnershipMinVoxels = node["fusionSplitPriorParentAnchorOwnershipMinVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorOwnershipMinSignal"]) fusionSplitPriorParentAnchorOwnershipMinSignal = node["fusionSplitPriorParentAnchorOwnershipMinSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorOwnershipMaxScore"]) fusionSplitPriorParentAnchorOwnershipMaxScore = node["fusionSplitPriorParentAnchorOwnershipMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOwnershipPenalty"]) fusionSplitPriorParentAnchorOwnershipPenalty = node["fusionSplitPriorParentAnchorOwnershipPenalty"].as<float>();
        if (node["fusionSplitPriorRejectPartialParentPersistCompactDuplicate"]) fusionSplitPriorRejectPartialParentPersistCompactDuplicate = node["fusionSplitPriorRejectPartialParentPersistCompactDuplicate"].as<bool>();
        if (node["fusionSplitPriorPartialParentPersistCompactMinWindowBoth"]) fusionSplitPriorPartialParentPersistCompactMinWindowBoth = node["fusionSplitPriorPartialParentPersistCompactMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorPartialParentPersistCompactMaxWindowMissing"]) fusionSplitPriorPartialParentPersistCompactMaxWindowMissing = node["fusionSplitPriorPartialParentPersistCompactMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorPartialParentPersistCompactMinWindowParentPersists"]) fusionSplitPriorPartialParentPersistCompactMinWindowParentPersists = node["fusionSplitPriorPartialParentPersistCompactMinWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorPartialParentPersistCompactMaxSeparation"]) fusionSplitPriorPartialParentPersistCompactMaxSeparation = node["fusionSplitPriorPartialParentPersistCompactMaxSeparation"].as<float>();
        if (node["fusionSplitPriorPartialParentPersistCompactMinParentDistanceBalance"]) fusionSplitPriorPartialParentPersistCompactMinParentDistanceBalance = node["fusionSplitPriorPartialParentPersistCompactMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorPartialParentPersistCompactMaxParentShape"]) fusionSplitPriorPartialParentPersistCompactMaxParentShape = node["fusionSplitPriorPartialParentPersistCompactMaxParentShape"].as<float>();
        if (node["fusionSplitPriorPartialParentPersistCompactMaxScore"]) fusionSplitPriorPartialParentPersistCompactMaxScore = node["fusionSplitPriorPartialParentPersistCompactMaxScore"].as<float>();
        if (node["fusionSplitPriorWindowBackedConflictSelectionBonus"]) fusionSplitPriorWindowBackedConflictSelectionBonus = node["fusionSplitPriorWindowBackedConflictSelectionBonus"].as<float>();
        if (node["fusionSplitPriorWindowBalancedMinNearParentRadiusScale"]) fusionSplitPriorWindowBalancedMinNearParentRadiusScale = node["fusionSplitPriorWindowBalancedMinNearParentRadiusScale"].as<float>();
        if (node["fusionSplitPriorWindowHighConfidenceMaxOverlapCostFraction"]) fusionSplitPriorWindowHighConfidenceMaxOverlapCostFraction = node["fusionSplitPriorWindowHighConfidenceMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorRankingSoftGateEnabled"]) fusionSplitPriorRankingSoftGateEnabled = node["fusionSplitPriorRankingSoftGateEnabled"].as<bool>();
        if (node["fusionSplitPriorRankingSoftSeparationPenalty"]) fusionSplitPriorRankingSoftSeparationPenalty = node["fusionSplitPriorRankingSoftSeparationPenalty"].as<float>();
        if (node["fusionSplitPriorRankingSoftMidpointPenalty"]) fusionSplitPriorRankingSoftMidpointPenalty = node["fusionSplitPriorRankingSoftMidpointPenalty"].as<float>();
        if (node["fusionSplitPriorRankingSoftScorePenalty"]) fusionSplitPriorRankingSoftScorePenalty = node["fusionSplitPriorRankingSoftScorePenalty"].as<float>();
        if (node["fusionSplitPriorRankingSoftNeighborPenalty"]) fusionSplitPriorRankingSoftNeighborPenalty = node["fusionSplitPriorRankingSoftNeighborPenalty"].as<float>();
        if (node["fusionSplitPriorGlobalSelectMaxCost"]) fusionSplitPriorGlobalSelectMaxCost = node["fusionSplitPriorGlobalSelectMaxCost"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationRescueEnabled"]) fusionSplitPriorEarlyLargeSeparationRescueEnabled = node["fusionSplitPriorEarlyLargeSeparationRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorEarlyLargeSeparationRescueFirstFrameOnly"]) fusionSplitPriorEarlyLargeSeparationRescueFirstFrameOnly = node["fusionSplitPriorEarlyLargeSeparationRescueFirstFrameOnly"].as<bool>();
        if (node["fusionSplitPriorEarlyLargeSeparationRescueMaxFrame"]) fusionSplitPriorEarlyLargeSeparationRescueMaxFrame = node["fusionSplitPriorEarlyLargeSeparationRescueMaxFrame"].as<int>();
        if (node["fusionSplitPriorEarlyLargeSeparationMinSeparation"]) fusionSplitPriorEarlyLargeSeparationMinSeparation = node["fusionSplitPriorEarlyLargeSeparationMinSeparation"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationMinLateralSeparation"]) fusionSplitPriorEarlyLargeSeparationMinLateralSeparation = node["fusionSplitPriorEarlyLargeSeparationMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationMinParentDistanceBalance"]) fusionSplitPriorEarlyLargeSeparationMinParentDistanceBalance = node["fusionSplitPriorEarlyLargeSeparationMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationMinParentShape"]) fusionSplitPriorEarlyLargeSeparationMinParentShape = node["fusionSplitPriorEarlyLargeSeparationMinParentShape"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationMaxScore"]) fusionSplitPriorEarlyLargeSeparationMaxScore = node["fusionSplitPriorEarlyLargeSeparationMaxScore"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationSoftScoreSelectionEnabled"]) fusionSplitPriorEarlyLargeSeparationSoftScoreSelectionEnabled = node["fusionSplitPriorEarlyLargeSeparationSoftScoreSelectionEnabled"].as<bool>();
        if (node["fusionSplitPriorEarlyLargeSeparationSoftMaxScore"]) fusionSplitPriorEarlyLargeSeparationSoftMaxScore = node["fusionSplitPriorEarlyLargeSeparationSoftMaxScore"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationSelectionBonus"]) fusionSplitPriorEarlyLargeSeparationSelectionBonus = node["fusionSplitPriorEarlyLargeSeparationSelectionBonus"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationMinWindowBoth"]) fusionSplitPriorEarlyLargeSeparationMinWindowBoth = node["fusionSplitPriorEarlyLargeSeparationMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorEarlyLargeSeparationMaxWindowMissing"]) fusionSplitPriorEarlyLargeSeparationMaxWindowMissing = node["fusionSplitPriorEarlyLargeSeparationMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorEarlyLargeSeparationMaxWindowParentPersists"]) fusionSplitPriorEarlyLargeSeparationMaxWindowParentPersists = node["fusionSplitPriorEarlyLargeSeparationMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorEarlyLargeSeparationStrictBalanceAfterFrame"]) fusionSplitPriorEarlyLargeSeparationStrictBalanceAfterFrame = node["fusionSplitPriorEarlyLargeSeparationStrictBalanceAfterFrame"].as<int>();
        if (node["fusionSplitPriorEarlyLargeSeparationMaxParentDistanceBalanceAfterFrame"]) fusionSplitPriorEarlyLargeSeparationMaxParentDistanceBalanceAfterFrame = node["fusionSplitPriorEarlyLargeSeparationMaxParentDistanceBalanceAfterFrame"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationAssignBeyondCatchEnabled"]) fusionSplitPriorEarlyLargeSeparationAssignBeyondCatchEnabled = node["fusionSplitPriorEarlyLargeSeparationAssignBeyondCatchEnabled"].as<bool>();
        if (node["fusionSplitPriorEarlyLargeSeparationAssignMaxParentDistance"]) fusionSplitPriorEarlyLargeSeparationAssignMaxParentDistance = node["fusionSplitPriorEarlyLargeSeparationAssignMaxParentDistance"].as<float>();
        if (node["fusionSplitPriorEarlyLargeSeparationAssignMinVoxels"]) fusionSplitPriorEarlyLargeSeparationAssignMinVoxels = node["fusionSplitPriorEarlyLargeSeparationAssignMinVoxels"].as<int>();
        if (node["fusionSplitPriorEarlyLargeSeparationAssignMinSignal"]) fusionSplitPriorEarlyLargeSeparationAssignMinSignal = node["fusionSplitPriorEarlyLargeSeparationAssignMinSignal"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowRescueEnabled"]) fusionSplitPriorCurrentFrameNoWindowRescueEnabled = node["fusionSplitPriorCurrentFrameNoWindowRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCurrentFrameNoWindowRescueMaxFrame"]) fusionSplitPriorCurrentFrameNoWindowRescueMaxFrame = node["fusionSplitPriorCurrentFrameNoWindowRescueMaxFrame"].as<int>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparation"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparation = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparation"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparationRadiusScale"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparationRadiusScale = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinLateralSeparation"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinLateralSeparation = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentShape"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentShape = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentShape"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentDistanceBalance"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentDistanceBalance = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMaxParentDistanceBalance"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMaxParentDistanceBalance = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMaxMidpointDistance"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMaxMidpointDistance = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakVoxels"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakVoxels = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakVoxels"].as<int>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakSignal"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakSignal = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakSignal"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinStrongSignal"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMinStrongSignal = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMinStrongSignal"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealMaxScore"]) fusionSplitPriorCurrentFrameNoWindowTwoRealMaxScore = node["fusionSplitPriorCurrentFrameNoWindowTwoRealMaxScore"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowTwoRealSelectionBonus"]) fusionSplitPriorCurrentFrameNoWindowTwoRealSelectionBonus = node["fusionSplitPriorCurrentFrameNoWindowTwoRealSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorEnabled"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorEnabled = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorEnabled"].as<bool>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinParentShape"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMinParentShape = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinParentShape"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinLateralSeparation"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMinLateralSeparation = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinSeparationRadiusScale"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMinSeparationRadiusScale = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealVoxels"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealVoxels = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealSignal"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealSignal = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealSignal"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxZDominance"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxZDominance = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxZDominance"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxMidpointDistance"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxMidpointDistance = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxScore"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxScore = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxScore"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorSelectionBonus"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorSelectionBonus = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxTotalWorsening"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxTotalWorsening = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxTotalWorsening"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxImageWorsening"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxImageWorsening = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxImageWorsening"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxBridgeValleyRatio"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxBridgeValleyRatio = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxSoftPenaltyFraction"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxSoftPenaltyFraction = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxSoftPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorCurrentFrameNoWindowParentAnchorRequireBridgePreviewStrong"]) fusionSplitPriorCurrentFrameNoWindowParentAnchorRequireBridgePreviewStrong = node["fusionSplitPriorCurrentFrameNoWindowParentAnchorRequireBridgePreviewStrong"].as<bool>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalSelectableEnabled"]) fusionSplitPriorEarlyCloseDaughterTemporalSelectableEnabled = node["fusionSplitPriorEarlyCloseDaughterTemporalSelectableEnabled"].as<bool>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalRequireBridgePreviewWeak"]) fusionSplitPriorEarlyCloseDaughterTemporalRequireBridgePreviewWeak = node["fusionSplitPriorEarlyCloseDaughterTemporalRequireBridgePreviewWeak"].as<bool>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxFrame"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxFrame = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxFrame"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxCells"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxCells = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxCells"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinSeparation"]) fusionSplitPriorEarlyCloseDaughterTemporalMinSeparation = node["fusionSplitPriorEarlyCloseDaughterTemporalMinSeparation"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxSeparation"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxSeparation = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxSeparation"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinLateralSeparation"]) fusionSplitPriorEarlyCloseDaughterTemporalMinLateralSeparation = node["fusionSplitPriorEarlyCloseDaughterTemporalMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxZDominance"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxZDominance = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxZDominance"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxMidpointDistance"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxMidpointDistance = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinParentShape"]) fusionSplitPriorEarlyCloseDaughterTemporalMinParentShape = node["fusionSplitPriorEarlyCloseDaughterTemporalMinParentShape"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinParentDistanceBalance"]) fusionSplitPriorEarlyCloseDaughterTemporalMinParentDistanceBalance = node["fusionSplitPriorEarlyCloseDaughterTemporalMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxParentDistanceBalance"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxParentDistanceBalance = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinWindowBoth"]) fusionSplitPriorEarlyCloseDaughterTemporalMinWindowBoth = node["fusionSplitPriorEarlyCloseDaughterTemporalMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowMissing"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowMissing = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowParentPersists"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowParentPersists = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinWeakVoxels"]) fusionSplitPriorEarlyCloseDaughterTemporalMinWeakVoxels = node["fusionSplitPriorEarlyCloseDaughterTemporalMinWeakVoxels"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinStrongVoxels"]) fusionSplitPriorEarlyCloseDaughterTemporalMinStrongVoxels = node["fusionSplitPriorEarlyCloseDaughterTemporalMinStrongVoxels"].as<int>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinWeakSignal"]) fusionSplitPriorEarlyCloseDaughterTemporalMinWeakSignal = node["fusionSplitPriorEarlyCloseDaughterTemporalMinWeakSignal"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMinStrongSignal"]) fusionSplitPriorEarlyCloseDaughterTemporalMinStrongSignal = node["fusionSplitPriorEarlyCloseDaughterTemporalMinStrongSignal"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxNeighborClaimPenalty"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxNeighborClaimPenalty = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxContinuationClaimPenalty"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxContinuationClaimPenalty = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxContinuationClaimPenalty"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxParentPersistencePenalty"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxParentPersistencePenalty = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxRankingSoftPenalty"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxRankingSoftPenalty = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalMaxScore"]) fusionSplitPriorEarlyCloseDaughterTemporalMaxScore = node["fusionSplitPriorEarlyCloseDaughterTemporalMaxScore"].as<float>();
        if (node["fusionSplitPriorEarlyCloseDaughterTemporalSelectionBonus"]) fusionSplitPriorEarlyCloseDaughterTemporalSelectionBonus = node["fusionSplitPriorEarlyCloseDaughterTemporalSelectionBonus"].as<float>();
        if (node["fusionSplitPriorBridgePreviewEnabled"]) fusionSplitPriorBridgePreviewEnabled = node["fusionSplitPriorBridgePreviewEnabled"].as<bool>();
        if (node["fusionSplitPriorBridgePreviewMaxFrame"]) fusionSplitPriorBridgePreviewMaxFrame = node["fusionSplitPriorBridgePreviewMaxFrame"].as<int>();
        if (node["fusionSplitPriorBridgePreviewMaxCells"]) fusionSplitPriorBridgePreviewMaxCells = node["fusionSplitPriorBridgePreviewMaxCells"].as<int>();
        if (node["fusionSplitPriorBridgePreviewCrossRadius"]) fusionSplitPriorBridgePreviewCrossRadius = node["fusionSplitPriorBridgePreviewCrossRadius"].as<float>();
        if (node["fusionSplitPriorBridgePreviewMinVoxelsPerSlab"]) fusionSplitPriorBridgePreviewMinVoxelsPerSlab = node["fusionSplitPriorBridgePreviewMinVoxelsPerSlab"].as<int>();
        if (node["fusionSplitPriorBridgePreviewStrongMaxValleyRatio"]) fusionSplitPriorBridgePreviewStrongMaxValleyRatio = node["fusionSplitPriorBridgePreviewStrongMaxValleyRatio"].as<float>();
        if (node["fusionSplitPriorBridgePreviewWeakMaxValleyRatio"]) fusionSplitPriorBridgePreviewWeakMaxValleyRatio = node["fusionSplitPriorBridgePreviewWeakMaxValleyRatio"].as<float>();
        if (node["fusionSplitPriorBridgePreviewMinEdgeBrightness"]) fusionSplitPriorBridgePreviewMinEdgeBrightness = node["fusionSplitPriorBridgePreviewMinEdgeBrightness"].as<float>();
        if (node["fusionSplitPriorBridgePreviewCollapsedPairSelectionBonus"]) fusionSplitPriorBridgePreviewCollapsedPairSelectionBonus = node["fusionSplitPriorBridgePreviewCollapsedPairSelectionBonus"].as<float>();
        if (node["fusionSplitPriorBridgePreviewSelectionBonus"]) fusionSplitPriorBridgePreviewSelectionBonus = node["fusionSplitPriorBridgePreviewSelectionBonus"].as<float>();
        if (node["fusionSplitPriorBridgePreviewSelectableRequireNoWindowSupport"]) fusionSplitPriorBridgePreviewSelectableRequireNoWindowSupport = node["fusionSplitPriorBridgePreviewSelectableRequireNoWindowSupport"].as<bool>();
        if (node["fusionSplitPriorBridgePreviewRejectParentPersistingPartialWindow"]) fusionSplitPriorBridgePreviewRejectParentPersistingPartialWindow = node["fusionSplitPriorBridgePreviewRejectParentPersistingPartialWindow"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairEnabled"]) fusionSplitPriorTemporalRepairEnabled = node["fusionSplitPriorTemporalRepairEnabled"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairMinWindowBoth"]) fusionSplitPriorTemporalRepairMinWindowBoth = node["fusionSplitPriorTemporalRepairMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorTemporalRepairMaxWindowMissing"]) fusionSplitPriorTemporalRepairMaxWindowMissing = node["fusionSplitPriorTemporalRepairMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorTemporalRepairMaxWindowParentPersists"]) fusionSplitPriorTemporalRepairMaxWindowParentPersists = node["fusionSplitPriorTemporalRepairMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorTemporalRepairMinSeparation"]) fusionSplitPriorTemporalRepairMinSeparation = node["fusionSplitPriorTemporalRepairMinSeparation"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMinSeparationRadiusScale"]) fusionSplitPriorTemporalRepairMinSeparationRadiusScale = node["fusionSplitPriorTemporalRepairMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMaxParentDistance"]) fusionSplitPriorTemporalRepairMaxParentDistance = node["fusionSplitPriorTemporalRepairMaxParentDistance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairParentRadiusScale"]) fusionSplitPriorTemporalRepairParentRadiusScale = node["fusionSplitPriorTemporalRepairParentRadiusScale"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMaxCandidateSeparation"]) fusionSplitPriorTemporalRepairMaxCandidateSeparation = node["fusionSplitPriorTemporalRepairMaxCandidateSeparation"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMaxCandidateSeparationRadiusScale"]) fusionSplitPriorTemporalRepairMaxCandidateSeparationRadiusScale = node["fusionSplitPriorTemporalRepairMaxCandidateSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMinParentDistanceBalance"]) fusionSplitPriorTemporalRepairMinParentDistanceBalance = node["fusionSplitPriorTemporalRepairMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMinNearParentDistance"]) fusionSplitPriorTemporalRepairMinNearParentDistance = node["fusionSplitPriorTemporalRepairMinNearParentDistance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMaxScore"]) fusionSplitPriorTemporalRepairMaxScore = node["fusionSplitPriorTemporalRepairMaxScore"].as<float>();
        if (node["fusionSplitPriorTemporalRepairSelectionBonus"]) fusionSplitPriorTemporalRepairSelectionBonus = node["fusionSplitPriorTemporalRepairSelectionBonus"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMaxNeighborClaimPenalty"]) fusionSplitPriorTemporalRepairMaxNeighborClaimPenalty = node["fusionSplitPriorTemporalRepairMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMaxContinuationClaimSoftPenalty"]) fusionSplitPriorTemporalRepairMaxContinuationClaimSoftPenalty = node["fusionSplitPriorTemporalRepairMaxContinuationClaimSoftPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairRejectClaimBlockers"]) fusionSplitPriorTemporalRepairRejectClaimBlockers = node["fusionSplitPriorTemporalRepairRejectClaimBlockers"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairStrongMinVoxels"]) fusionSplitPriorTemporalRepairStrongMinVoxels = node["fusionSplitPriorTemporalRepairStrongMinVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalRepairStrongMinSignal"]) fusionSplitPriorTemporalRepairStrongMinSignal = node["fusionSplitPriorTemporalRepairStrongMinSignal"].as<float>();
        if (node["fusionSplitPriorTemporalRepairStrongHighPenaltyRescueEnabled"]) fusionSplitPriorTemporalRepairStrongHighPenaltyRescueEnabled = node["fusionSplitPriorTemporalRepairStrongHighPenaltyRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairStrongHighPenaltyMinVoxels"]) fusionSplitPriorTemporalRepairStrongHighPenaltyMinVoxels = node["fusionSplitPriorTemporalRepairStrongHighPenaltyMinVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalRepairStrongHighPenaltyMinSignal"]) fusionSplitPriorTemporalRepairStrongHighPenaltyMinSignal = node["fusionSplitPriorTemporalRepairStrongHighPenaltyMinSignal"].as<float>();
        if (node["fusionSplitPriorTemporalRepairStrongHighPenaltyMinParentShape"]) fusionSplitPriorTemporalRepairStrongHighPenaltyMinParentShape = node["fusionSplitPriorTemporalRepairStrongHighPenaltyMinParentShape"].as<float>();
        if (node["fusionSplitPriorTemporalRepairStrongHighPenaltyMaxRankingSoftPenalty"]) fusionSplitPriorTemporalRepairStrongHighPenaltyMaxRankingSoftPenalty = node["fusionSplitPriorTemporalRepairStrongHighPenaltyMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairCatchStrongEvidenceEnabled"]) fusionSplitPriorTemporalRepairCatchStrongEvidenceEnabled = node["fusionSplitPriorTemporalRepairCatchStrongEvidenceEnabled"].as<bool>();
        if (node["fusionSplitPriorTemporalRepairCatchStrongMinVoxels"]) fusionSplitPriorTemporalRepairCatchStrongMinVoxels = node["fusionSplitPriorTemporalRepairCatchStrongMinVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalRepairCatchStrongMinSignal"]) fusionSplitPriorTemporalRepairCatchStrongMinSignal = node["fusionSplitPriorTemporalRepairCatchStrongMinSignal"].as<float>();
        if (node["fusionSplitPriorTemporalRepairCatchStrongMinParentShape"]) fusionSplitPriorTemporalRepairCatchStrongMinParentShape = node["fusionSplitPriorTemporalRepairCatchStrongMinParentShape"].as<float>();
        if (node["fusionSplitPriorTemporalRepairCatchStrongMaxRankingSoftPenalty"]) fusionSplitPriorTemporalRepairCatchStrongMaxRankingSoftPenalty = node["fusionSplitPriorTemporalRepairCatchStrongMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairCatchStrongScoreBonus"]) fusionSplitPriorTemporalRepairCatchStrongScoreBonus = node["fusionSplitPriorTemporalRepairCatchStrongScoreBonus"].as<float>();
        if (node["fusionSplitPriorDebugTemporalCatchPairRejectsEnabled"]) fusionSplitPriorDebugTemporalCatchPairRejectsEnabled = node["fusionSplitPriorDebugTemporalCatchPairRejectsEnabled"].as<bool>();
        if (node["fusionSplitPriorPartialWindowWideLateralRescueEnabled"]) fusionSplitPriorPartialWindowWideLateralRescueEnabled = node["fusionSplitPriorPartialWindowWideLateralRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinWindowBoth"]) fusionSplitPriorPartialWindowWideLateralMinWindowBoth = node["fusionSplitPriorPartialWindowWideLateralMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxWindowMissing"]) fusionSplitPriorPartialWindowWideLateralMaxWindowMissing = node["fusionSplitPriorPartialWindowWideLateralMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxParentPersists"]) fusionSplitPriorPartialWindowWideLateralMaxParentPersists = node["fusionSplitPriorPartialWindowWideLateralMaxParentPersists"].as<int>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinParentShape"]) fusionSplitPriorPartialWindowWideLateralMinParentShape = node["fusionSplitPriorPartialWindowWideLateralMinParentShape"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinSeparation"]) fusionSplitPriorPartialWindowWideLateralMinSeparation = node["fusionSplitPriorPartialWindowWideLateralMinSeparation"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinLateralSeparation"]) fusionSplitPriorPartialWindowWideLateralMinLateralSeparation = node["fusionSplitPriorPartialWindowWideLateralMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxZDominance"]) fusionSplitPriorPartialWindowWideLateralMaxZDominance = node["fusionSplitPriorPartialWindowWideLateralMaxZDominance"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxMidpointDistance"]) fusionSplitPriorPartialWindowWideLateralMaxMidpointDistance = node["fusionSplitPriorPartialWindowWideLateralMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinParentDistanceBalance"]) fusionSplitPriorPartialWindowWideLateralMinParentDistanceBalance = node["fusionSplitPriorPartialWindowWideLateralMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinVoxels"]) fusionSplitPriorPartialWindowWideLateralMinVoxels = node["fusionSplitPriorPartialWindowWideLateralMinVoxels"].as<int>();
        if (node["fusionSplitPriorPartialWindowWideLateralMinSignal"]) fusionSplitPriorPartialWindowWideLateralMinSignal = node["fusionSplitPriorPartialWindowWideLateralMinSignal"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxScore"]) fusionSplitPriorPartialWindowWideLateralMaxScore = node["fusionSplitPriorPartialWindowWideLateralMaxScore"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxRankingSoftPenalty"]) fusionSplitPriorPartialWindowWideLateralMaxRankingSoftPenalty = node["fusionSplitPriorPartialWindowWideLateralMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxNeighborClaimPenalty"]) fusionSplitPriorPartialWindowWideLateralMaxNeighborClaimPenalty = node["fusionSplitPriorPartialWindowWideLateralMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralMaxContinuationClaimPenalty"]) fusionSplitPriorPartialWindowWideLateralMaxContinuationClaimPenalty = node["fusionSplitPriorPartialWindowWideLateralMaxContinuationClaimPenalty"].as<float>();
        if (node["fusionSplitPriorPartialWindowWideLateralSelectionBonus"]) fusionSplitPriorPartialWindowWideLateralSelectionBonus = node["fusionSplitPriorPartialWindowWideLateralSelectionBonus"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairRescueEnabled"]) fusionSplitPriorLateWideTwoRealPairRescueEnabled = node["fusionSplitPriorLateWideTwoRealPairRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinLiveCells"]) fusionSplitPriorLateWideTwoRealPairMinLiveCells = node["fusionSplitPriorLateWideTwoRealPairMinLiveCells"].as<int>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinWindowBoth"]) fusionSplitPriorLateWideTwoRealPairMinWindowBoth = node["fusionSplitPriorLateWideTwoRealPairMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorLateWideTwoRealPairMaxWindowMissing"]) fusionSplitPriorLateWideTwoRealPairMaxWindowMissing = node["fusionSplitPriorLateWideTwoRealPairMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorLateWideTwoRealPairMaxWindowParentPersists"]) fusionSplitPriorLateWideTwoRealPairMaxWindowParentPersists = node["fusionSplitPriorLateWideTwoRealPairMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorLateWideTwoRealPairMaxSeparation"]) fusionSplitPriorLateWideTwoRealPairMaxSeparation = node["fusionSplitPriorLateWideTwoRealPairMaxSeparation"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMaxSeparationRadiusScale"]) fusionSplitPriorLateWideTwoRealPairMaxSeparationRadiusScale = node["fusionSplitPriorLateWideTwoRealPairMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinLateralSeparation"]) fusionSplitPriorLateWideTwoRealPairMinLateralSeparation = node["fusionSplitPriorLateWideTwoRealPairMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMaxZDominance"]) fusionSplitPriorLateWideTwoRealPairMaxZDominance = node["fusionSplitPriorLateWideTwoRealPairMaxZDominance"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMaxMidpointDistance"]) fusionSplitPriorLateWideTwoRealPairMaxMidpointDistance = node["fusionSplitPriorLateWideTwoRealPairMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinParentDistanceBalance"]) fusionSplitPriorLateWideTwoRealPairMinParentDistanceBalance = node["fusionSplitPriorLateWideTwoRealPairMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinParentShape"]) fusionSplitPriorLateWideTwoRealPairMinParentShape = node["fusionSplitPriorLateWideTwoRealPairMinParentShape"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinVoxels"]) fusionSplitPriorLateWideTwoRealPairMinVoxels = node["fusionSplitPriorLateWideTwoRealPairMinVoxels"].as<int>();
        if (node["fusionSplitPriorLateWideTwoRealPairMinSignal"]) fusionSplitPriorLateWideTwoRealPairMinSignal = node["fusionSplitPriorLateWideTwoRealPairMinSignal"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairSeparationPenaltyWeight"]) fusionSplitPriorLateWideTwoRealPairSeparationPenaltyWeight = node["fusionSplitPriorLateWideTwoRealPairSeparationPenaltyWeight"].as<float>();
        if (node["fusionSplitPriorLateWideTwoRealPairSelectionBonus"]) fusionSplitPriorLateWideTwoRealPairSelectionBonus = node["fusionSplitPriorLateWideTwoRealPairSelectionBonus"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementRescueEnabled"]) fusionSplitPriorPartialWindowZReplacementRescueEnabled = node["fusionSplitPriorPartialWindowZReplacementRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinParentShape"]) fusionSplitPriorPartialWindowZReplacementMinParentShape = node["fusionSplitPriorPartialWindowZReplacementMinParentShape"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinSeparation"]) fusionSplitPriorPartialWindowZReplacementMinSeparation = node["fusionSplitPriorPartialWindowZReplacementMinSeparation"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinLateralSeparation"]) fusionSplitPriorPartialWindowZReplacementMinLateralSeparation = node["fusionSplitPriorPartialWindowZReplacementMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMaxZDominance"]) fusionSplitPriorPartialWindowZReplacementMaxZDominance = node["fusionSplitPriorPartialWindowZReplacementMaxZDominance"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMaxMidpointDistance"]) fusionSplitPriorPartialWindowZReplacementMaxMidpointDistance = node["fusionSplitPriorPartialWindowZReplacementMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinParentDistanceBalance"]) fusionSplitPriorPartialWindowZReplacementMinParentDistanceBalance = node["fusionSplitPriorPartialWindowZReplacementMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinVoxels"]) fusionSplitPriorPartialWindowZReplacementMinVoxels = node["fusionSplitPriorPartialWindowZReplacementMinVoxels"].as<int>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinSignal"]) fusionSplitPriorPartialWindowZReplacementMinSignal = node["fusionSplitPriorPartialWindowZReplacementMinSignal"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMaxScore"]) fusionSplitPriorPartialWindowZReplacementMaxScore = node["fusionSplitPriorPartialWindowZReplacementMaxScore"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinZSeparation"]) fusionSplitPriorPartialWindowZReplacementMinZSeparation = node["fusionSplitPriorPartialWindowZReplacementMinZSeparation"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementMinVoxelRatio"]) fusionSplitPriorPartialWindowZReplacementMinVoxelRatio = node["fusionSplitPriorPartialWindowZReplacementMinVoxelRatio"].as<float>();
        if (node["fusionSplitPriorPartialWindowZReplacementSelectionBonus"]) fusionSplitPriorPartialWindowZReplacementSelectionBonus = node["fusionSplitPriorPartialWindowZReplacementSelectionBonus"].as<float>();
        if (node["fusionSplitPriorRejectWeakParentAnchoredOneRealEnabled"]) fusionSplitPriorRejectWeakParentAnchoredOneRealEnabled = node["fusionSplitPriorRejectWeakParentAnchoredOneRealEnabled"].as<bool>();
        if (node["fusionSplitPriorWeakParentAnchoredOneRealMinVoxels"]) fusionSplitPriorWeakParentAnchoredOneRealMinVoxels = node["fusionSplitPriorWeakParentAnchoredOneRealMinVoxels"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredOneRealMinSignal"]) fusionSplitPriorWeakParentAnchoredOneRealMinSignal = node["fusionSplitPriorWeakParentAnchoredOneRealMinSignal"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredOneRealMinSeparationRadiusScale"]) fusionSplitPriorWeakParentAnchoredOneRealMinSeparationRadiusScale = node["fusionSplitPriorWeakParentAnchoredOneRealMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredOneRealMaxZDominance"]) fusionSplitPriorWeakParentAnchoredOneRealMaxZDominance = node["fusionSplitPriorWeakParentAnchoredOneRealMaxZDominance"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredOneRealMinLateralSeparation"]) fusionSplitPriorWeakParentAnchoredOneRealMinLateralSeparation = node["fusionSplitPriorWeakParentAnchoredOneRealMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassEnabled"]) fusionSplitPriorWeakParentAnchoredPartialBypassEnabled = node["fusionSplitPriorWeakParentAnchoredPartialBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMinParentShape"]) fusionSplitPriorWeakParentAnchoredPartialBypassMinParentShape = node["fusionSplitPriorWeakParentAnchoredPartialBypassMinParentShape"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxScore"]) fusionSplitPriorWeakParentAnchoredPartialBypassMaxScore = node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMinRealVoxels"]) fusionSplitPriorWeakParentAnchoredPartialBypassMinRealVoxels = node["fusionSplitPriorWeakParentAnchoredPartialBypassMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMinRealSignal"]) fusionSplitPriorWeakParentAnchoredPartialBypassMinRealSignal = node["fusionSplitPriorWeakParentAnchoredPartialBypassMinRealSignal"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMinWindowBoth"]) fusionSplitPriorWeakParentAnchoredPartialBypassMinWindowBoth = node["fusionSplitPriorWeakParentAnchoredPartialBypassMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowMissing"]) fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowMissing = node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowParentPersists"]) fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowParentPersists = node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMinSeparationRadiusScale"]) fusionSplitPriorWeakParentAnchoredPartialBypassMinSeparationRadiusScale = node["fusionSplitPriorWeakParentAnchoredPartialBypassMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMinLateralSeparation"]) fusionSplitPriorWeakParentAnchoredPartialBypassMinLateralSeparation = node["fusionSplitPriorWeakParentAnchoredPartialBypassMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxZDominance"]) fusionSplitPriorWeakParentAnchoredPartialBypassMaxZDominance = node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxZDominance"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxMidpointDistance"]) fusionSplitPriorWeakParentAnchoredPartialBypassMaxMidpointDistance = node["fusionSplitPriorWeakParentAnchoredPartialBypassMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassEnabled"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassEnabled = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinParentShape"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinParentShape = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinParentShape"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxScore"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxScore = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealVoxels"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealVoxels = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealSignal"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealSignal = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealSignal"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinWindowBoth"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinWindowBoth = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowMissing"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowMissing = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowParentPersists"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowParentPersists = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinSeparationRadiusScale"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinSeparationRadiusScale = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinFarDistance"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinFarDistance = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinFarDistance"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinLateralSeparation"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinLateralSeparation = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxZDominance"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxZDominance = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxZDominance"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxMidpointDistance"]) fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxMidpointDistance = node["fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorRejectTightCleanWindowInternalPairEnabled"]) fusionSplitPriorRejectTightCleanWindowInternalPairEnabled = node["fusionSplitPriorRejectTightCleanWindowInternalPairEnabled"].as<bool>();
        if (node["fusionSplitPriorTightCleanWindowInternalMinSeparationRadiusScale"]) fusionSplitPriorTightCleanWindowInternalMinSeparationRadiusScale = node["fusionSplitPriorTightCleanWindowInternalMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorTightCleanWindowInternalMinMidpointRadiusScale"]) fusionSplitPriorTightCleanWindowInternalMinMidpointRadiusScale = node["fusionSplitPriorTightCleanWindowInternalMinMidpointRadiusScale"].as<float>();
        if (node["fusionSplitPriorTightCleanWindowInternalMaxBalancedBonus"]) fusionSplitPriorTightCleanWindowInternalMaxBalancedBonus = node["fusionSplitPriorTightCleanWindowInternalMaxBalancedBonus"].as<float>();
        if (node["fusionSplitPriorTightCleanWindowInternalMaxNeighborClaimPenalty"]) fusionSplitPriorTightCleanWindowInternalMaxNeighborClaimPenalty = node["fusionSplitPriorTightCleanWindowInternalMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorRejectWeakBalancedCleanWindowPairEnabled"]) fusionSplitPriorRejectWeakBalancedCleanWindowPairEnabled = node["fusionSplitPriorRejectWeakBalancedCleanWindowPairEnabled"].as<bool>();
        if (node["fusionSplitPriorWeakBalancedCleanWindowMinBonus"]) fusionSplitPriorWeakBalancedCleanWindowMinBonus = node["fusionSplitPriorWeakBalancedCleanWindowMinBonus"].as<float>();
        if (node["fusionSplitPriorWeakBalancedCleanWindowMinVoxels"]) fusionSplitPriorWeakBalancedCleanWindowMinVoxels = node["fusionSplitPriorWeakBalancedCleanWindowMinVoxels"].as<int>();
        if (node["fusionSplitPriorWeakBalancedCleanWindowMinSignal"]) fusionSplitPriorWeakBalancedCleanWindowMinSignal = node["fusionSplitPriorWeakBalancedCleanWindowMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassEnabled"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassEnabled = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxParentShape"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxParentShape = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSeparation"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSeparation = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSeparation"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSignal"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSignal = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxScore"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxScore = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxRawScore"]) fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxRawScore = node["fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxRawScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryBypassEnabled"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryBypassEnabled = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxParentShape"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxParentShape = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinSeparation"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinSeparation = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinSeparation"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinVoxels"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinVoxels = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinWeakSignal"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinWeakSignal = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinWeakSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinStrongSignal"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinStrongSignal = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinStrongSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxScore"]) fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxScore = node["fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxScore"].as<float>();
        if (node["fusionSplitPriorTemporalRepairStrongMaxNeighborClaimPenalty"]) fusionSplitPriorTemporalRepairStrongMaxNeighborClaimPenalty = node["fusionSplitPriorTemporalRepairStrongMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalRepairStrongMinParentDistanceBalance"]) fusionSplitPriorTemporalRepairStrongMinParentDistanceBalance = node["fusionSplitPriorTemporalRepairStrongMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairStrongAsymmetryBalance"]) fusionSplitPriorTemporalRepairStrongAsymmetryBalance = node["fusionSplitPriorTemporalRepairStrongAsymmetryBalance"].as<float>();
        if (node["fusionSplitPriorTemporalRepairMinParentAgeFrames"]) fusionSplitPriorTemporalRepairMinParentAgeFrames = node["fusionSplitPriorTemporalRepairMinParentAgeFrames"].as<int>();
        if (node["fusionSplitPriorMinParentAgeFrames"]) fusionSplitPriorMinParentAgeFrames = node["fusionSplitPriorMinParentAgeFrames"].as<int>();
        if (node["fusionSplitPriorTreatInitialCellsAsNew"]) fusionSplitPriorTreatInitialCellsAsNew = node["fusionSplitPriorTreatInitialCellsAsNew"].as<bool>();
        if (node["fusionSplitPriorParentAnchorMinShape"]) fusionSplitPriorParentAnchorMinShape = node["fusionSplitPriorParentAnchorMinShape"].as<float>();
        if (node["fusionTemporalCenterRepairEnabled"]) fusionTemporalCenterRepairEnabled = node["fusionTemporalCenterRepairEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairMinDistance"]) fusionTemporalCenterRepairMinDistance = node["fusionTemporalCenterRepairMinDistance"].as<float>();
        if (node["fusionTemporalCenterRepairMaxDistance"]) fusionTemporalCenterRepairMaxDistance = node["fusionTemporalCenterRepairMaxDistance"].as<float>();
        if (node["fusionTemporalCenterRepairMinWindowSupport"]) fusionTemporalCenterRepairMinWindowSupport = node["fusionTemporalCenterRepairMinWindowSupport"].as<int>();
        if (node["fusionTemporalCenterRepairMaxOldWindowSupport"]) fusionTemporalCenterRepairMaxOldWindowSupport = node["fusionTemporalCenterRepairMaxOldWindowSupport"].as<int>();
        if (node["fusionTemporalCenterRepairMinWindowDistanceGain"]) fusionTemporalCenterRepairMinWindowDistanceGain = node["fusionTemporalCenterRepairMinWindowDistanceGain"].as<float>();
        if (node["fusionTemporalCenterRepairClaimMargin"]) fusionTemporalCenterRepairClaimMargin = node["fusionTemporalCenterRepairClaimMargin"].as<float>();
        if (node["fusionTemporalCenterRepairMinCellAgeFrames"]) fusionTemporalCenterRepairMinCellAgeFrames = node["fusionTemporalCenterRepairMinCellAgeFrames"].as<int>();
        if (node["fusionTemporalCenterRepairOldSupportedMinVoxels"]) fusionTemporalCenterRepairOldSupportedMinVoxels = node["fusionTemporalCenterRepairOldSupportedMinVoxels"].as<int>();
        if (node["fusionTemporalCenterRepairOldSupportedMinSignal"]) fusionTemporalCenterRepairOldSupportedMinSignal = node["fusionTemporalCenterRepairOldSupportedMinSignal"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorReanchorEnabled"]) fusionTemporalCenterRepairParentAnchorReanchorEnabled = node["fusionTemporalCenterRepairParentAnchorReanchorEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairParentAnchorReanchorMinShape"]) fusionTemporalCenterRepairParentAnchorReanchorMinShape = node["fusionTemporalCenterRepairParentAnchorReanchorMinShape"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorReanchorMinDistance"]) fusionTemporalCenterRepairParentAnchorReanchorMinDistance = node["fusionTemporalCenterRepairParentAnchorReanchorMinDistance"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackEnabled"]) fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackEnabled = node["fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMinZDominance"]) fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMinZDominance = node["fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMinZDominance"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMaxLateralMove"]) fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMaxLateralMove = node["fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMaxLateralMove"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeReanchorEnabled"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeReanchorEnabled = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeReanchorEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinShape"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMinShape = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinShape"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinVoxels"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMinVoxels = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinVoxels"].as<int>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinSignal"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMinSignal = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinSignal"].as<float>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinWindowBoth"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMinWindowBoth = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMinWindowBoth"].as<int>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowMissing"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowMissing = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowMissing"].as<int>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowParentPersists"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowParentPersists = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowParentPersists"].as<int>();
        if (node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxScore"]) fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxScore = node["fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxScore"].as<float>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorEnabled"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorEnabled = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMinWindowBoth"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorMinWindowBoth = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMinWindowBoth"].as<int>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowMissing"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowMissing = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowMissing"].as<int>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowParentPersists"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowParentPersists = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowParentPersists"].as<int>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMinVoxels"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorMinVoxels = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMinVoxels"].as<int>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMinSignal"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorMinSignal = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMinSignal"].as<float>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxScore"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxScore = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxScore"].as<float>();
        if (node["fusionTemporalCenterRepairSplitPriorTemporalAnchorScoreBonus"]) fusionTemporalCenterRepairSplitPriorTemporalAnchorScoreBonus = node["fusionTemporalCenterRepairSplitPriorTemporalAnchorScoreBonus"].as<float>();
        if (node["fusionTemporalCenterRepairSameParentSplitReanchorEnabled"]) fusionTemporalCenterRepairSameParentSplitReanchorEnabled = node["fusionTemporalCenterRepairSameParentSplitReanchorEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairSameParentSplitMinDistance"]) fusionTemporalCenterRepairSameParentSplitMinDistance = node["fusionTemporalCenterRepairSameParentSplitMinDistance"].as<float>();
        if (node["fusionTemporalCenterRepairSameParentSplitMinVoxels"]) fusionTemporalCenterRepairSameParentSplitMinVoxels = node["fusionTemporalCenterRepairSameParentSplitMinVoxels"].as<int>();
        if (node["fusionTemporalCenterRepairSameParentSplitMinSignal"]) fusionTemporalCenterRepairSameParentSplitMinSignal = node["fusionTemporalCenterRepairSameParentSplitMinSignal"].as<float>();
        if (node["fusionTemporalCenterRepairSameParentSplitMinWindowSupport"]) fusionTemporalCenterRepairSameParentSplitMinWindowSupport = node["fusionTemporalCenterRepairSameParentSplitMinWindowSupport"].as<int>();
        if (node["fusionTemporalCenterRepairSameParentRequireSupportGainWhenOldSupported"]) fusionTemporalCenterRepairSameParentRequireSupportGainWhenOldSupported = node["fusionTemporalCenterRepairSameParentRequireSupportGainWhenOldSupported"].as<bool>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationEnabled"]) fusionTemporalCenterRepairWeakSameParentContinuationEnabled = node["fusionTemporalCenterRepairWeakSameParentContinuationEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationMinVoxels"]) fusionTemporalCenterRepairWeakSameParentContinuationMinVoxels = node["fusionTemporalCenterRepairWeakSameParentContinuationMinVoxels"].as<int>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationMinSignal"]) fusionTemporalCenterRepairWeakSameParentContinuationMinSignal = node["fusionTemporalCenterRepairWeakSameParentContinuationMinSignal"].as<float>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationMinWindowSupport"]) fusionTemporalCenterRepairWeakSameParentContinuationMinWindowSupport = node["fusionTemporalCenterRepairWeakSameParentContinuationMinWindowSupport"].as<int>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationMaxMove"]) fusionTemporalCenterRepairWeakSameParentContinuationMaxMove = node["fusionTemporalCenterRepairWeakSameParentContinuationMaxMove"].as<float>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportBypassEnabled"]) fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportBypassEnabled = node["fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportBypassEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportMargin"]) fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportMargin = node["fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportMargin"].as<float>();
        if (node["fusionTemporalCenterRepairWeakSameParentContinuationOwnSupportBypassEnabled"]) fusionTemporalCenterRepairWeakSameParentContinuationOwnSupportBypassEnabled = node["fusionTemporalCenterRepairWeakSameParentContinuationOwnSupportBypassEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardGuardEnabled"]) fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardGuardEnabled = node["fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardGuardEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMinZShift"]) fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMinZShift = node["fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMinZShift"].as<float>();
        if (node["fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMaxSignal"]) fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMaxSignal = node["fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMaxSignal"].as<float>();
        if (node["fusionTemporalCenterRepairSameParentCloserFutureOverrideEnabled"]) fusionTemporalCenterRepairSameParentCloserFutureOverrideEnabled = node["fusionTemporalCenterRepairSameParentCloserFutureOverrideEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairSameParentCloserFutureOverrideMinGain"]) fusionTemporalCenterRepairSameParentCloserFutureOverrideMinGain = node["fusionTemporalCenterRepairSameParentCloserFutureOverrideMinGain"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingClaimOverrideEnabled"]) fusionTemporalCenterRepairSiblingClaimOverrideEnabled = node["fusionTemporalCenterRepairSiblingClaimOverrideEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterReanchorEnabled"]) fusionTemporalCenterRepairSiblingSharedCenterReanchorEnabled = node["fusionTemporalCenterRepairSiblingSharedCenterReanchorEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMinLiveCells"]) fusionTemporalCenterRepairSiblingSharedCenterMinLiveCells = node["fusionTemporalCenterRepairSiblingSharedCenterMinLiveCells"].as<int>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMaxAgeFrames"]) fusionTemporalCenterRepairSiblingSharedCenterMaxAgeFrames = node["fusionTemporalCenterRepairSiblingSharedCenterMaxAgeFrames"].as<int>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMaxCloserDistance"]) fusionTemporalCenterRepairSiblingSharedCenterMaxCloserDistance = node["fusionTemporalCenterRepairSiblingSharedCenterMaxCloserDistance"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMinFarDistance"]) fusionTemporalCenterRepairSiblingSharedCenterMinFarDistance = node["fusionTemporalCenterRepairSiblingSharedCenterMinFarDistance"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMaxFarDistance"]) fusionTemporalCenterRepairSiblingSharedCenterMaxFarDistance = node["fusionTemporalCenterRepairSiblingSharedCenterMaxFarDistance"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMinSiblingSeparation"]) fusionTemporalCenterRepairSiblingSharedCenterMinSiblingSeparation = node["fusionTemporalCenterRepairSiblingSharedCenterMinSiblingSeparation"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMaxBetweenSlack"]) fusionTemporalCenterRepairSiblingSharedCenterMaxBetweenSlack = node["fusionTemporalCenterRepairSiblingSharedCenterMaxBetweenSlack"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMinVoxels"]) fusionTemporalCenterRepairSiblingSharedCenterMinVoxels = node["fusionTemporalCenterRepairSiblingSharedCenterMinVoxels"].as<int>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterMinSignal"]) fusionTemporalCenterRepairSiblingSharedCenterMinSignal = node["fusionTemporalCenterRepairSiblingSharedCenterMinSignal"].as<float>();
        if (node["fusionTemporalCenterRepairSiblingSharedCenterScoreBonus"]) fusionTemporalCenterRepairSiblingSharedCenterScoreBonus = node["fusionTemporalCenterRepairSiblingSharedCenterScoreBonus"].as<float>();
        if (node["fusionTemporalCenterRepairProtectedFutureOwnerReanchorEnabled"]) fusionTemporalCenterRepairProtectedFutureOwnerReanchorEnabled = node["fusionTemporalCenterRepairProtectedFutureOwnerReanchorEnabled"].as<bool>();
        if (node["fusionSplitRejectCompensateWithSameParentCenterEnabled"]) fusionSplitRejectCompensateWithSameParentCenterEnabled = node["fusionSplitRejectCompensateWithSameParentCenterEnabled"].as<bool>();
        if (node["fusionSplitRejectCompensateWithSameParentCenterMinDistance"]) fusionSplitRejectCompensateWithSameParentCenterMinDistance = node["fusionSplitRejectCompensateWithSameParentCenterMinDistance"].as<float>();
        if (node["fusionSplitRejectCompensateWithSameParentCenterMaxDistance"]) fusionSplitRejectCompensateWithSameParentCenterMaxDistance = node["fusionSplitRejectCompensateWithSameParentCenterMaxDistance"].as<float>();
        if (node["fusionSplitRejectCompensateWithSameParentCenterMinVoxels"]) fusionSplitRejectCompensateWithSameParentCenterMinVoxels = node["fusionSplitRejectCompensateWithSameParentCenterMinVoxels"].as<int>();
        if (node["fusionSplitRejectCompensateWithSameParentCenterMinSignal"]) fusionSplitRejectCompensateWithSameParentCenterMinSignal = node["fusionSplitRejectCompensateWithSameParentCenterMinSignal"].as<float>();
        if (node["fusionSplitRejectCompensateWithSameParentCenterBlend"]) fusionSplitRejectCompensateWithSameParentCenterBlend = node["fusionSplitRejectCompensateWithSameParentCenterBlend"].as<float>();
        if (node["fusionSplitPriorContinuationClaimGuardEnabled"]) fusionSplitPriorContinuationClaimGuardEnabled = node["fusionSplitPriorContinuationClaimGuardEnabled"].as<bool>();
        if (node["fusionSplitPriorContinuationClaimRadiusScale"]) fusionSplitPriorContinuationClaimRadiusScale = node["fusionSplitPriorContinuationClaimRadiusScale"].as<float>();
        if (node["fusionSplitPriorContinuationClaimTieMargin"]) fusionSplitPriorContinuationClaimTieMargin = node["fusionSplitPriorContinuationClaimTieMargin"].as<float>();
        if (node["fusionSplitPriorContinuationClaimCloseParentRadiusScale"]) fusionSplitPriorContinuationClaimCloseParentRadiusScale = node["fusionSplitPriorContinuationClaimCloseParentRadiusScale"].as<float>();
        if (node["fusionSplitPriorContinuationClaimCloseParentPenalty"]) fusionSplitPriorContinuationClaimCloseParentPenalty = node["fusionSplitPriorContinuationClaimCloseParentPenalty"].as<float>();
        if (node["fusionSplitPriorProtectFutureContinuationCandidateEnabled"]) fusionSplitPriorProtectFutureContinuationCandidateEnabled = node["fusionSplitPriorProtectFutureContinuationCandidateEnabled"].as<bool>();
        if (node["fusionSplitPriorProtectFutureContinuationMinDistance"]) fusionSplitPriorProtectFutureContinuationMinDistance = node["fusionSplitPriorProtectFutureContinuationMinDistance"].as<float>();
        if (node["fusionSplitPriorProtectFutureContinuationMaxDistance"]) fusionSplitPriorProtectFutureContinuationMaxDistance = node["fusionSplitPriorProtectFutureContinuationMaxDistance"].as<float>();
        if (node["fusionSplitPriorProtectFutureContinuationMinOldNearestCurrentDistance"]) fusionSplitPriorProtectFutureContinuationMinOldNearestCurrentDistance = node["fusionSplitPriorProtectFutureContinuationMinOldNearestCurrentDistance"].as<float>();
        if (node["fusionSplitPriorProtectFutureContinuationMinOldWindowSupport"]) fusionSplitPriorProtectFutureContinuationMinOldWindowSupport = node["fusionSplitPriorProtectFutureContinuationMinOldWindowSupport"].as<int>();
        if (node["fusionSplitPriorProtectFutureContinuationMinCenterWindowSupport"]) fusionSplitPriorProtectFutureContinuationMinCenterWindowSupport = node["fusionSplitPriorProtectFutureContinuationMinCenterWindowSupport"].as<int>();
        if (node["fusionSplitPriorProtectFutureContinuationMinVoxels"]) fusionSplitPriorProtectFutureContinuationMinVoxels = node["fusionSplitPriorProtectFutureContinuationMinVoxels"].as<int>();
        if (node["fusionSplitPriorProtectFutureContinuationMinSignal"]) fusionSplitPriorProtectFutureContinuationMinSignal = node["fusionSplitPriorProtectFutureContinuationMinSignal"].as<float>();
        if (node["fusionSplitPriorProtectFutureContinuationPenalty"]) fusionSplitPriorProtectFutureContinuationPenalty = node["fusionSplitPriorProtectFutureContinuationPenalty"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealGuardEnabled"]) fusionSplitPriorLateZContinuationStealGuardEnabled = node["fusionSplitPriorLateZContinuationStealGuardEnabled"].as<bool>();
        if (node["fusionSplitPriorLateZContinuationStealMinLiveCells"]) fusionSplitPriorLateZContinuationStealMinLiveCells = node["fusionSplitPriorLateZContinuationStealMinLiveCells"].as<int>();
        if (node["fusionSplitPriorLateZContinuationStealMaxSeedLateralSeparation"]) fusionSplitPriorLateZContinuationStealMaxSeedLateralSeparation = node["fusionSplitPriorLateZContinuationStealMaxSeedLateralSeparation"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealMinSeedZDominance"]) fusionSplitPriorLateZContinuationStealMinSeedZDominance = node["fusionSplitPriorLateZContinuationStealMinSeedZDominance"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealMaxParentDistanceBalance"]) fusionSplitPriorLateZContinuationStealMaxParentDistanceBalance = node["fusionSplitPriorLateZContinuationStealMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealMaxMidpointRadiusScale"]) fusionSplitPriorLateZContinuationStealMaxMidpointRadiusScale = node["fusionSplitPriorLateZContinuationStealMaxMidpointRadiusScale"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealMaxOtherDistance"]) fusionSplitPriorLateZContinuationStealMaxOtherDistance = node["fusionSplitPriorLateZContinuationStealMaxOtherDistance"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealOtherRadiusScale"]) fusionSplitPriorLateZContinuationStealOtherRadiusScale = node["fusionSplitPriorLateZContinuationStealOtherRadiusScale"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealMaxParentAdvantage"]) fusionSplitPriorLateZContinuationStealMaxParentAdvantage = node["fusionSplitPriorLateZContinuationStealMaxParentAdvantage"].as<float>();
        if (node["fusionSplitPriorLateZContinuationStealMinCandidateWindowSupport"]) fusionSplitPriorLateZContinuationStealMinCandidateWindowSupport = node["fusionSplitPriorLateZContinuationStealMinCandidateWindowSupport"].as<int>();
        if (node["fusionSplitPriorLateZContinuationStealPenalty"]) fusionSplitPriorLateZContinuationStealPenalty = node["fusionSplitPriorLateZContinuationStealPenalty"].as<float>();
        if (node["fusionSplitPriorProtectedFutureOwnerAssignmentEnabled"]) fusionSplitPriorProtectedFutureOwnerAssignmentEnabled = node["fusionSplitPriorProtectedFutureOwnerAssignmentEnabled"].as<bool>();
        if (node["fusionSplitPriorAllowWindowBackedDuplicateHandoff"]) fusionSplitPriorAllowWindowBackedDuplicateHandoff = node["fusionSplitPriorAllowWindowBackedDuplicateHandoff"].as<bool>();
        if (node["fusionSplitPriorParentAnchorCleanFutureDriftRescueMinImageGain"]) fusionSplitPriorParentAnchorCleanFutureDriftRescueMinImageGain = node["fusionSplitPriorParentAnchorCleanFutureDriftRescueMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorRejectReanchorMinImageGain"]) fusionSplitPriorParentAnchorRejectReanchorMinImageGain = node["fusionSplitPriorParentAnchorRejectReanchorMinImageGain"].as<float>();
        if (node["fusionSplitPriorDuplicateHandoffMinContinuationPenalty"]) fusionSplitPriorDuplicateHandoffMinContinuationPenalty = node["fusionSplitPriorDuplicateHandoffMinContinuationPenalty"].as<float>();
        if (node["fusionSplitPriorDuplicateHandoffNormLimit"]) fusionSplitPriorDuplicateHandoffNormLimit = node["fusionSplitPriorDuplicateHandoffNormLimit"].as<float>();
        if (node["fusionSplitPriorDuplicateHandoffDistanceLimit"]) fusionSplitPriorDuplicateHandoffDistanceLimit = node["fusionSplitPriorDuplicateHandoffDistanceLimit"].as<float>();
        if (node["fusionStaleContinuationPruneEnabled"]) fusionStaleContinuationPruneEnabled = node["fusionStaleContinuationPruneEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneMaxCurrentDistance"]) fusionStaleContinuationPruneMaxCurrentDistance = node["fusionStaleContinuationPruneMaxCurrentDistance"].as<float>();
        if (node["fusionStaleContinuationPruneMaxFutureSupport"]) fusionStaleContinuationPruneMaxFutureSupport = node["fusionStaleContinuationPruneMaxFutureSupport"].as<int>();
        if (node["fusionStaleContinuationPruneMinCellAgeFrames"]) fusionStaleContinuationPruneMinCellAgeFrames = node["fusionStaleContinuationPruneMinCellAgeFrames"].as<int>();
        if (node["fusionStaleContinuationPruneReanchorParentAnchorOneRealEnabled"]) fusionStaleContinuationPruneReanchorParentAnchorOneRealEnabled = node["fusionStaleContinuationPruneReanchorParentAnchorOneRealEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneReanchorMinWindowBoth"]) fusionStaleContinuationPruneReanchorMinWindowBoth = node["fusionStaleContinuationPruneReanchorMinWindowBoth"].as<int>();
        if (node["fusionStaleContinuationPruneReanchorMaxWindowMissing"]) fusionStaleContinuationPruneReanchorMaxWindowMissing = node["fusionStaleContinuationPruneReanchorMaxWindowMissing"].as<int>();
        if (node["fusionStaleContinuationPruneReanchorMaxWindowParentPersists"]) fusionStaleContinuationPruneReanchorMaxWindowParentPersists = node["fusionStaleContinuationPruneReanchorMaxWindowParentPersists"].as<int>();
        if (node["fusionStaleContinuationPruneReanchorMinVoxels"]) fusionStaleContinuationPruneReanchorMinVoxels = node["fusionStaleContinuationPruneReanchorMinVoxels"].as<int>();
        if (node["fusionStaleContinuationPruneReanchorMinSignal"]) fusionStaleContinuationPruneReanchorMinSignal = node["fusionStaleContinuationPruneReanchorMinSignal"].as<float>();
        if (node["fusionStaleContinuationPruneReanchorMinMove"]) fusionStaleContinuationPruneReanchorMinMove = node["fusionStaleContinuationPruneReanchorMinMove"].as<float>();
        if (node["fusionStaleContinuationPruneLowQualityEnabled"]) fusionStaleContinuationPruneLowQualityEnabled = node["fusionStaleContinuationPruneLowQualityEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneLowQualityMaxBrightness"]) fusionStaleContinuationPruneLowQualityMaxBrightness = node["fusionStaleContinuationPruneLowQualityMaxBrightness"].as<float>();
        if (node["fusionStaleContinuationPruneLowQualityMaxMajorRadius"]) fusionStaleContinuationPruneLowQualityMaxMajorRadius = node["fusionStaleContinuationPruneLowQualityMaxMajorRadius"].as<float>();
        if (node["fusionStaleContinuationPruneLowQualityMaxMinorRadius"]) fusionStaleContinuationPruneLowQualityMaxMinorRadius = node["fusionStaleContinuationPruneLowQualityMaxMinorRadius"].as<float>();
        if (node["fusionStaleContinuationPruneLowQualityMaxCellAgeFrames"]) fusionStaleContinuationPruneLowQualityMaxCellAgeFrames = node["fusionStaleContinuationPruneLowQualityMaxCellAgeFrames"].as<int>();
        if (node["fusionStaleContinuationPruneLowQualityIgnoresProtection"]) fusionStaleContinuationPruneLowQualityIgnoresProtection = node["fusionStaleContinuationPruneLowQualityIgnoresProtection"].as<bool>();
        if (node["fusionStaleContinuationPruneClaimedCenterEnabled"]) fusionStaleContinuationPruneClaimedCenterEnabled = node["fusionStaleContinuationPruneClaimedCenterEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneClaimedCenterMargin"]) fusionStaleContinuationPruneClaimedCenterMargin = node["fusionStaleContinuationPruneClaimedCenterMargin"].as<float>();
        if (node["fusionStaleContinuationPruneClaimedCenterRequireGuardOrNoFuture"]) fusionStaleContinuationPruneClaimedCenterRequireGuardOrNoFuture = node["fusionStaleContinuationPruneClaimedCenterRequireGuardOrNoFuture"].as<bool>();
        if (node["fusionStaleContinuationPruneGuardedNoFutureIgnoresCurrentCenterEnabled"]) fusionStaleContinuationPruneGuardedNoFutureIgnoresCurrentCenterEnabled = node["fusionStaleContinuationPruneGuardedNoFutureIgnoresCurrentCenterEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneFutureSupportProtectsGuardedEnabled"]) fusionStaleContinuationPruneFutureSupportProtectsGuardedEnabled = node["fusionStaleContinuationPruneFutureSupportProtectsGuardedEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorEnabled"]) fusionStaleContinuationPruneGuardedFutureReanchorEnabled = node["fusionStaleContinuationPruneGuardedFutureReanchorEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorTrustProtectedOwnerEnabled"]) fusionStaleContinuationPruneGuardedFutureReanchorTrustProtectedOwnerEnabled = node["fusionStaleContinuationPruneGuardedFutureReanchorTrustProtectedOwnerEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorMaxDistance"]) fusionStaleContinuationPruneGuardedFutureReanchorMaxDistance = node["fusionStaleContinuationPruneGuardedFutureReanchorMaxDistance"].as<float>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorMinFutureSupport"]) fusionStaleContinuationPruneGuardedFutureReanchorMinFutureSupport = node["fusionStaleContinuationPruneGuardedFutureReanchorMinFutureSupport"].as<int>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorClaimMargin"]) fusionStaleContinuationPruneGuardedFutureReanchorClaimMargin = node["fusionStaleContinuationPruneGuardedFutureReanchorClaimMargin"].as<float>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorMinVoxels"]) fusionStaleContinuationPruneGuardedFutureReanchorMinVoxels = node["fusionStaleContinuationPruneGuardedFutureReanchorMinVoxels"].as<int>();
        if (node["fusionStaleContinuationPruneGuardedFutureReanchorMinSignal"]) fusionStaleContinuationPruneGuardedFutureReanchorMinSignal = node["fusionStaleContinuationPruneGuardedFutureReanchorMinSignal"].as<float>();
        if (node["fusionStaleContinuationPruneRandomPerturbShadowEnabled"]) fusionStaleContinuationPruneRandomPerturbShadowEnabled = node["fusionStaleContinuationPruneRandomPerturbShadowEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneRandomPerturbShadowMinLiveCells"]) fusionStaleContinuationPruneRandomPerturbShadowMinLiveCells = node["fusionStaleContinuationPruneRandomPerturbShadowMinLiveCells"].as<int>();
        if (node["fusionStaleContinuationPruneRandomPerturbShadowMinCellAgeFrames"]) fusionStaleContinuationPruneRandomPerturbShadowMinCellAgeFrames = node["fusionStaleContinuationPruneRandomPerturbShadowMinCellAgeFrames"].as<int>();
        if (node["fusionStaleContinuationPruneRandomPerturbShadowClaimMargin"]) fusionStaleContinuationPruneRandomPerturbShadowClaimMargin = node["fusionStaleContinuationPruneRandomPerturbShadowClaimMargin"].as<float>();
        if (node["fusionStaleContinuationPruneRandomPerturbShadowMaxCellDistance"]) fusionStaleContinuationPruneRandomPerturbShadowMaxCellDistance = node["fusionStaleContinuationPruneRandomPerturbShadowMaxCellDistance"].as<float>();
        if (node["fusionStaleContinuationPruneRandomPerturbShadowMaxFutureSupport"]) fusionStaleContinuationPruneRandomPerturbShadowMaxFutureSupport = node["fusionStaleContinuationPruneRandomPerturbShadowMaxFutureSupport"].as<int>();
        if (node["fusionStaleContinuationPruneCrowdedBridgeEnabled"]) fusionStaleContinuationPruneCrowdedBridgeEnabled = node["fusionStaleContinuationPruneCrowdedBridgeEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneCrowdedBridgeMaxNeighborDistance"]) fusionStaleContinuationPruneCrowdedBridgeMaxNeighborDistance = node["fusionStaleContinuationPruneCrowdedBridgeMaxNeighborDistance"].as<float>();
        if (node["fusionStaleContinuationPruneCrowdedBridgeMinBrightnessAdvantage"]) fusionStaleContinuationPruneCrowdedBridgeMinBrightnessAdvantage = node["fusionStaleContinuationPruneCrowdedBridgeMinBrightnessAdvantage"].as<float>();
        if (node["fusionStaleContinuationPruneCrowdedBridgeMinGuardedBrightness"]) fusionStaleContinuationPruneCrowdedBridgeMinGuardedBrightness = node["fusionStaleContinuationPruneCrowdedBridgeMinGuardedBrightness"].as<float>();
        if (node["fusionStaleContinuationPruneCrowdedBridgeMaxGuardedBrightness"]) fusionStaleContinuationPruneCrowdedBridgeMaxGuardedBrightness = node["fusionStaleContinuationPruneCrowdedBridgeMaxGuardedBrightness"].as<float>();
        if (node["fusionStaleContinuationPruneCrowdedBridgeMaxFutureSupport"]) fusionStaleContinuationPruneCrowdedBridgeMaxFutureSupport = node["fusionStaleContinuationPruneCrowdedBridgeMaxFutureSupport"].as<int>();
        if (node["fusionStaleContinuationPruneProtectedOneRealSyntheticEnabled"]) fusionStaleContinuationPruneProtectedOneRealSyntheticEnabled = node["fusionStaleContinuationPruneProtectedOneRealSyntheticEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxBrightness"]) fusionStaleContinuationPruneProtectedOneRealSyntheticMaxBrightness = node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxBrightness"].as<float>();
        if (node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMajorRadius"]) fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMajorRadius = node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMajorRadius"].as<float>();
        if (node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMinorRadius"]) fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMinorRadius = node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMinorRadius"].as<float>();
        if (node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxSiblingDistance"]) fusionStaleContinuationPruneProtectedOneRealSyntheticMaxSiblingDistance = node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxSiblingDistance"].as<float>();
        if (node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxIndependentCenterDistance"]) fusionStaleContinuationPruneProtectedOneRealSyntheticMaxIndependentCenterDistance = node["fusionStaleContinuationPruneProtectedOneRealSyntheticMaxIndependentCenterDistance"].as<float>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticEnabled"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticEnabled = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticEnabled"].as<bool>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxScore"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxScore = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxScore"].as<float>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinWindowBoth"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinWindowBoth = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinWindowBoth"].as<int>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowMissing"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowMissing = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowMissing"].as<int>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowParentPersists"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowParentPersists = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowParentPersists"].as<int>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealVoxels"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealVoxels = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealVoxels"].as<int>();
        if (node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealSignal"]) fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealSignal = node["fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorContinuationMergeMinShape"]) fusionSplitPriorParentAnchorContinuationMergeMinShape = node["fusionSplitPriorParentAnchorContinuationMergeMinShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorContinuationMergeNormLimit"]) fusionSplitPriorParentAnchorContinuationMergeNormLimit = node["fusionSplitPriorParentAnchorContinuationMergeNormLimit"].as<float>();
        if (node["fusionSplitPriorParentAnchorContinuationMergeDistanceLimit"]) fusionSplitPriorParentAnchorContinuationMergeDistanceLimit = node["fusionSplitPriorParentAnchorContinuationMergeDistanceLimit"].as<float>();
        if (node["fusionSplitPriorParentAnchorContinuationMergeLineageBonus"]) fusionSplitPriorParentAnchorContinuationMergeLineageBonus = node["fusionSplitPriorParentAnchorContinuationMergeLineageBonus"].as<float>();
        if (node["fusionSplitPriorParentAnchorContinuationMergeRejectClaimConflict"]) fusionSplitPriorParentAnchorContinuationMergeRejectClaimConflict = node["fusionSplitPriorParentAnchorContinuationMergeRejectClaimConflict"].as<bool>();
        if (node["fusionSplitPriorParentAnchorContinuationMergeRollbackOneRealSplitEnabled"]) fusionSplitPriorParentAnchorContinuationMergeRollbackOneRealSplitEnabled = node["fusionSplitPriorParentAnchorContinuationMergeRollbackOneRealSplitEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairAllowSharedClaimPcaRelax"]) fusionTemporalCenterRepairAllowSharedClaimPcaRelax = node["fusionTemporalCenterRepairAllowSharedClaimPcaRelax"].as<bool>();
        if (node["fusionTemporalCenterRepairSharedClaimPcaRelaxMinShape"]) fusionTemporalCenterRepairSharedClaimPcaRelaxMinShape = node["fusionTemporalCenterRepairSharedClaimPcaRelaxMinShape"].as<float>();
        if (node["fusionTemporalCenterRepairPcaRelaxRequireOwnClaimEnabled"]) fusionTemporalCenterRepairPcaRelaxRequireOwnClaimEnabled = node["fusionTemporalCenterRepairPcaRelaxRequireOwnClaimEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairPcaRelaxOwnClaimMargin"]) fusionTemporalCenterRepairPcaRelaxOwnClaimMargin = node["fusionTemporalCenterRepairPcaRelaxOwnClaimMargin"].as<float>();
        if (node["fusionTemporalCenterRepairPcaRelaxRequireSupportGainForLowShapeOldSupportedEnabled"]) fusionTemporalCenterRepairPcaRelaxRequireSupportGainForLowShapeOldSupportedEnabled = node["fusionTemporalCenterRepairPcaRelaxRequireSupportGainForLowShapeOldSupportedEnabled"].as<bool>();
        if (node["fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMaxShape"]) fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMaxShape = node["fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMaxShape"].as<float>();
        if (node["fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinMove"]) fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinMove = node["fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinMove"].as<float>();
        if (node["fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinOldWindowSupport"]) fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinOldWindowSupport = node["fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinOldWindowSupport"].as<int>();
        if (node["fusionSplitPriorPartialParentAnchorRescueEnabled"]) fusionSplitPriorPartialParentAnchorRescueEnabled = node["fusionSplitPriorPartialParentAnchorRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorPartialParentAnchorMinShape"]) fusionSplitPriorPartialParentAnchorMinShape = node["fusionSplitPriorPartialParentAnchorMinShape"].as<float>();
        if (node["fusionSplitPriorPartialParentAnchorMaxScore"]) fusionSplitPriorPartialParentAnchorMaxScore = node["fusionSplitPriorPartialParentAnchorMaxScore"].as<float>();
        if (node["fusionSplitPriorPartialParentAnchorMinRealVoxels"]) fusionSplitPriorPartialParentAnchorMinRealVoxels = node["fusionSplitPriorPartialParentAnchorMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorPartialParentAnchorMinRealSignal"]) fusionSplitPriorPartialParentAnchorMinRealSignal = node["fusionSplitPriorPartialParentAnchorMinRealSignal"].as<float>();
        if (node["fusionSplitPriorPartialParentAnchorMinWindowBoth"]) fusionSplitPriorPartialParentAnchorMinWindowBoth = node["fusionSplitPriorPartialParentAnchorMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorPartialParentAnchorMaxWindowMissing"]) fusionSplitPriorPartialParentAnchorMaxWindowMissing = node["fusionSplitPriorPartialParentAnchorMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorPartialParentAnchorMaxWindowParentPersists"]) fusionSplitPriorPartialParentAnchorMaxWindowParentPersists = node["fusionSplitPriorPartialParentAnchorMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowRescueEnabled"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowRescueEnabled = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinShape"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinShape = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinShape"].as<float>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxScore"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxScore = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxScore"].as<float>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealVoxels"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealVoxels = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealSignal"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealSignal = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealSignal"].as<float>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinWindowBoth"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinWindowBoth = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowMissing"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowMissing = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowParentPersists"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowParentPersists = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistance"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistance = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistance"].as<float>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistanceRadiusScale"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistanceRadiusScale = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistanceRadiusScale"].as<float>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxRankingSoftPenalty"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxRankingSoftPenalty = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxRankingSoftPenalty"].as<float>();
        if (node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowSelectionBonus"]) fusionSplitPriorTemporalCatchParentAnchorPartialWindowSelectionBonus = node["fusionSplitPriorTemporalCatchParentAnchorPartialWindowSelectionBonus"].as<float>();
        if (node["fusionSplitPriorZStackDaughterPromotionEnabled"]) fusionSplitPriorZStackDaughterPromotionEnabled = node["fusionSplitPriorZStackDaughterPromotionEnabled"].as<bool>();
        if (node["fusionSplitPriorZStackDaughterPromotionMaxLateral"]) fusionSplitPriorZStackDaughterPromotionMaxLateral = node["fusionSplitPriorZStackDaughterPromotionMaxLateral"].as<float>();
        if (node["fusionSplitPriorZStackDaughterPromotionMinZShift"]) fusionSplitPriorZStackDaughterPromotionMinZShift = node["fusionSplitPriorZStackDaughterPromotionMinZShift"].as<float>();
        if (node["fusionSplitPriorZStackDaughterPromotionMaxScoreDelta"]) fusionSplitPriorZStackDaughterPromotionMaxScoreDelta = node["fusionSplitPriorZStackDaughterPromotionMaxScoreDelta"].as<float>();
        if (node["fusionSplitPriorZStackDaughterPromotionMinVoxels"]) fusionSplitPriorZStackDaughterPromotionMinVoxels = node["fusionSplitPriorZStackDaughterPromotionMinVoxels"].as<int>();
        if (node["fusionSplitPriorZStackDaughterPromotionMinSignal"]) fusionSplitPriorZStackDaughterPromotionMinSignal = node["fusionSplitPriorZStackDaughterPromotionMinSignal"].as<float>();
        if (node["fusionSplitPriorZStackDaughterPromotionMinWindowBoth"]) fusionSplitPriorZStackDaughterPromotionMinWindowBoth = node["fusionSplitPriorZStackDaughterPromotionMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorZStackDaughterPromotionMaxWindowMissing"]) fusionSplitPriorZStackDaughterPromotionMaxWindowMissing = node["fusionSplitPriorZStackDaughterPromotionMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorZStackDaughterPromotionMaxWindowParentPersists"]) fusionSplitPriorZStackDaughterPromotionMaxWindowParentPersists = node["fusionSplitPriorZStackDaughterPromotionMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorZStackDaughterPromotionPositiveOnly"]) fusionSplitPriorZStackDaughterPromotionPositiveOnly = node["fusionSplitPriorZStackDaughterPromotionPositiveOnly"].as<bool>();
        if (node["fusionSplitPriorParentAnchorWeakGainDuplicateRescueEnabled"]) fusionSplitPriorParentAnchorWeakGainDuplicateRescueEnabled = node["fusionSplitPriorParentAnchorWeakGainDuplicateRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorWeakGainCleanMinShape"]) fusionSplitPriorParentAnchorWeakGainCleanMinShape = node["fusionSplitPriorParentAnchorWeakGainCleanMinShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainPartialMinShape"]) fusionSplitPriorParentAnchorWeakGainPartialMinShape = node["fusionSplitPriorParentAnchorWeakGainPartialMinShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainCleanMaxScore"]) fusionSplitPriorParentAnchorWeakGainCleanMaxScore = node["fusionSplitPriorParentAnchorWeakGainCleanMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainPartialMaxScore"]) fusionSplitPriorParentAnchorWeakGainPartialMaxScore = node["fusionSplitPriorParentAnchorWeakGainPartialMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainCleanMaxOverlapCostFraction"]) fusionSplitPriorParentAnchorWeakGainCleanMaxOverlapCostFraction = node["fusionSplitPriorParentAnchorWeakGainCleanMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainPartialMaxOverlapCostFraction"]) fusionSplitPriorParentAnchorWeakGainPartialMaxOverlapCostFraction = node["fusionSplitPriorParentAnchorWeakGainPartialMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainCleanMinImageGain"]) fusionSplitPriorParentAnchorWeakGainCleanMinImageGain = node["fusionSplitPriorParentAnchorWeakGainCleanMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainPartialMinImageGain"]) fusionSplitPriorParentAnchorWeakGainPartialMinImageGain = node["fusionSplitPriorParentAnchorWeakGainPartialMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainMaxBridgeValleyRatio"]) fusionSplitPriorParentAnchorWeakGainMaxBridgeValleyRatio = node["fusionSplitPriorParentAnchorWeakGainMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorWeakGainPartialRequireConflictEvidence"]) fusionSplitPriorParentAnchorWeakGainPartialRequireConflictEvidence = node["fusionSplitPriorParentAnchorWeakGainPartialRequireConflictEvidence"].as<bool>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealRescueEnabled"]) fusionSplitPriorParentAnchorCompactPositiveOneRealRescueEnabled = node["fusionSplitPriorParentAnchorCompactPositiveOneRealRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxParentShape"]) fusionSplitPriorParentAnchorCompactPositiveOneRealMaxParentShape = node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealMinPriorScore"]) fusionSplitPriorParentAnchorCompactPositiveOneRealMinPriorScore = node["fusionSplitPriorParentAnchorCompactPositiveOneRealMinPriorScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxPriorScore"]) fusionSplitPriorParentAnchorCompactPositiveOneRealMaxPriorScore = node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxPriorScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealMinImageGain"]) fusionSplitPriorParentAnchorCompactPositiveOneRealMinImageGain = node["fusionSplitPriorParentAnchorCompactPositiveOneRealMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxOverlapCostFraction"]) fusionSplitPriorParentAnchorCompactPositiveOneRealMaxOverlapCostFraction = node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxBridgeValleyRatio"]) fusionSplitPriorParentAnchorCompactPositiveOneRealMaxBridgeValleyRatio = node["fusionSplitPriorParentAnchorCompactPositiveOneRealMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPostRefitGuardEnabled"]) fusionSplitPriorParentAnchorOneRealPostRefitGuardEnabled = node["fusionSplitPriorParentAnchorOneRealPostRefitGuardEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealMaxRefitDrift"]) fusionSplitPriorParentAnchorOneRealMaxRefitDrift = node["fusionSplitPriorParentAnchorOneRealMaxRefitDrift"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueEnabled"]) fusionSplitPriorParentAnchorOneRealRefitDriftRescueEnabled = node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealPartialRefitDriftRescueEnabled"]) fusionSplitPriorParentAnchorOneRealPartialRefitDriftRescueEnabled = node["fusionSplitPriorParentAnchorOneRealPartialRefitDriftRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinImageGain"]) fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinImageGain = node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxBridgeValleyRatio"]) fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxBridgeValleyRatio = node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinBridgeGapWidth"]) fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinBridgeGapWidth = node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinParentShape"]) fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinParentShape = node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxScore"]) fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxScore = node["fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinCost"]) fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinCost = node["fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinCost"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinImageGain"]) fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinImageGain = node["fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealCleanHighOverlapMaxBridgeValleyRatio"]) fusionSplitPriorParentAnchorOneRealCleanHighOverlapMaxBridgeValleyRatio = node["fusionSplitPriorParentAnchorOneRealCleanHighOverlapMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateEnabled"]) fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateEnabled = node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinOverlapCost"]) fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinOverlapCost = node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxBridgeGapWidth"]) fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxBridgeGapWidth = node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinBridgeValleyRatio"]) fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinBridgeValleyRatio = node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxParentShape"]) fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxParentShape = node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinImageGain"]) fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinImageGain = node["fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinImageGain"].as<float>();
        if (node["fusionSplitPriorRejectPrepassFallbackOverlapNoValleyEnabled"]) fusionSplitPriorRejectPrepassFallbackOverlapNoValleyEnabled = node["fusionSplitPriorRejectPrepassFallbackOverlapNoValleyEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxTotalDiff"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMaxTotalDiff = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxTotalDiff"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapCost"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapCost = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapToImageGainRatio"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapToImageGainRatio = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxBridgeGapWidth"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMaxBridgeGapWidth = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinBridgeValleyRatio"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMinBridgeValleyRatio = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinParentShape"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMinParentShape = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMinParentShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxPriorScore"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMaxPriorScore = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxPriorScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxFinalAxisLen"]) fusionSplitPriorPrepassFallbackOverlapNoValleyMaxFinalAxisLen = node["fusionSplitPriorPrepassFallbackOverlapNoValleyMaxFinalAxisLen"].as<float>();
        if (node["fusionSplitPriorRejectPrepassFallbackPositiveOverlapDominatedEnabled"]) fusionSplitPriorRejectPrepassFallbackPositiveOverlapDominatedEnabled = node["fusionSplitPriorRejectPrepassFallbackPositiveOverlapDominatedEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMinOverlapToImageGainRatio"]) fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMinOverlapToImageGainRatio = node["fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMinOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMaxBridgeGapWidth"]) fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMaxBridgeGapWidth = node["fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorRejectPrepassFallbackLowShapeOverlapDominatedEnabled"]) fusionSplitPriorRejectPrepassFallbackLowShapeOverlapDominatedEnabled = node["fusionSplitPriorRejectPrepassFallbackLowShapeOverlapDominatedEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxParentShape"]) fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxParentShape = node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxParentShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapCost"]) fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapCost = node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapToImageGainRatio"]) fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapToImageGainRatio = node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxBridgeGapWidth"]) fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxBridgeGapWidth = node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinBridgeValleyRatio"]) fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinBridgeValleyRatio = node["fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideWeakExistingPriorEnabled"]) fusionSplitPriorPrepassFallbackOverrideWeakExistingPriorEnabled = node["fusionSplitPriorPrepassFallbackOverrideWeakExistingPriorEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackOverrideMinParentShape"]) fusionSplitPriorPrepassFallbackOverrideMinParentShape = node["fusionSplitPriorPrepassFallbackOverrideMinParentShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideMaxScore"]) fusionSplitPriorPrepassFallbackOverrideMaxScore = node["fusionSplitPriorPrepassFallbackOverrideMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideMaxSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackOverrideMaxSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackOverrideMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideMinExistingWindowBoth"]) fusionSplitPriorPrepassFallbackOverrideMinExistingWindowBoth = node["fusionSplitPriorPrepassFallbackOverrideMinExistingWindowBoth"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowMissing"]) fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowMissing = node["fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowMissing"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowParentPersists"]) fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowParentPersists = node["fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorEnabled"]) fusionSplitPriorPrepassFallbackOverrideShortParentAnchorEnabled = node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxExistingSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxExistingSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxExistingSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinParentShape"]) fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinParentShape = node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinParentShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinSourceMaxShift"]) fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinSourceMaxShift = node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinSourceMaxShift"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxScore"]) fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxScore = node["fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorEnabled"]) fusionSplitPriorPrepassFallbackLargeShiftNoPriorEnabled = node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinKeptPixels"]) fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinKeptPixels = node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinKeptPixels"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinParentShape"]) fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinParentShape = node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinParentShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinSourceMaxShift"]) fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinSourceMaxShift = node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinSourceMaxShift"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxScore"]) fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxScore = node["fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealSeedLockOnRefitCollapse"]) fusionSplitPriorParentAnchorOneRealSeedLockOnRefitCollapse = node["fusionSplitPriorParentAnchorOneRealSeedLockOnRefitCollapse"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealSeedLockMaxScore"]) fusionSplitPriorParentAnchorOneRealSeedLockMaxScore = node["fusionSplitPriorParentAnchorOneRealSeedLockMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealSeedLockMinSeedSeparation"]) fusionSplitPriorParentAnchorOneRealSeedLockMinSeedSeparation = node["fusionSplitPriorParentAnchorOneRealSeedLockMinSeedSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealSeedLockMaxFinalSeedAxisRatio"]) fusionSplitPriorParentAnchorOneRealSeedLockMaxFinalSeedAxisRatio = node["fusionSplitPriorParentAnchorOneRealSeedLockMaxFinalSeedAxisRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockEnabled"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockEnabled = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinLiveCells"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinLiveCells = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinLiveCells"].as<int>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinImageGain"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinImageGain = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedTotalGain"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedTotalGain = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedTotalGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedSeparation"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedSeparation = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxScore"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxScore = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxSeedTotalWorsening"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxSeedTotalWorsening = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxSeedTotalWorsening"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxRefitDrift"]) fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxRefitDrift = node["fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxRefitDrift"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealMinImageGainGuardEnabled"]) fusionSplitPriorParentAnchorOneRealMinImageGainGuardEnabled = node["fusionSplitPriorParentAnchorOneRealMinImageGainGuardEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealCleanMinImageGain"]) fusionSplitPriorParentAnchorOneRealCleanMinImageGain = node["fusionSplitPriorParentAnchorOneRealCleanMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPartialMinImageGain"]) fusionSplitPriorParentAnchorOneRealPartialMinImageGain = node["fusionSplitPriorParentAnchorOneRealPartialMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueEnabled"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueEnabled = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinShape"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinShape = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxShape"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxShape = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxScore"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxScore = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxImageWorsening"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxImageWorsening = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxImageWorsening"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxTotalWorsening"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxTotalWorsening = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxTotalWorsening"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxOverlapCostFraction"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxOverlapCostFraction = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxSoftPenaltyFraction"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxSoftPenaltyFraction = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxSoftPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxBridgeValleyRatio"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxBridgeValleyRatio = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinRealVoxels"]) fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinRealVoxels = node["fusionSplitPriorParentAnchorOneRealPositiveWindowRescueMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueEnabled"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueEnabled = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinWindowBoth"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinWindowBoth = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowMissing"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowMissing = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowParentPersists"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowParentPersists = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinParentShape"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinParentShape = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxParentShape"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxParentShape = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxScore"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxScore = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinImageGain"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinImageGain = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinImageGain"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxOverlapToImageGainRatio"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxOverlapToImageGainRatio = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinZDominance"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinZDominance = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinZDominance"].as<float>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealVoxels"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealVoxels = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealSignal"]) fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealSignal = node["fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealSignal"].as<float>();
        if (node["fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawEnabled"]) fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawEnabled = node["fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawEnabled"].as<bool>();
        if (node["fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMinLiveCells"]) fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMinLiveCells = node["fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMinLiveCells"].as<int>();
        if (node["fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMaxRawScore"]) fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMaxRawScore = node["fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMaxRawScore"].as<float>();
        if (node["fusionSplitPriorCompactParentAnchorWindowRescueEnabled"]) fusionSplitPriorCompactParentAnchorWindowRescueEnabled = node["fusionSplitPriorCompactParentAnchorWindowRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCompactParentAnchorMinShape"]) fusionSplitPriorCompactParentAnchorMinShape = node["fusionSplitPriorCompactParentAnchorMinShape"].as<float>();
        if (node["fusionSplitPriorCompactParentAnchorMaxScore"]) fusionSplitPriorCompactParentAnchorMaxScore = node["fusionSplitPriorCompactParentAnchorMaxScore"].as<float>();
        if (node["fusionSplitPriorCompactParentAnchorMinRealVoxels"]) fusionSplitPriorCompactParentAnchorMinRealVoxels = node["fusionSplitPriorCompactParentAnchorMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorCompactParentAnchorMinRealSignal"]) fusionSplitPriorCompactParentAnchorMinRealSignal = node["fusionSplitPriorCompactParentAnchorMinRealSignal"].as<float>();
        if (node["fusionSplitPriorCompactParentAnchorMinFarDistanceRadiusScale"]) fusionSplitPriorCompactParentAnchorMinFarDistanceRadiusScale = node["fusionSplitPriorCompactParentAnchorMinFarDistanceRadiusScale"].as<float>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerRescueEnabled"]) fusionSplitPriorParentAnchorSingleBlockerRescueEnabled = node["fusionSplitPriorParentAnchorSingleBlockerRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerMinShape"]) fusionSplitPriorParentAnchorSingleBlockerMinShape = node["fusionSplitPriorParentAnchorSingleBlockerMinShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerMaxScore"]) fusionSplitPriorParentAnchorSingleBlockerMaxScore = node["fusionSplitPriorParentAnchorSingleBlockerMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerMinRealVoxels"]) fusionSplitPriorParentAnchorSingleBlockerMinRealVoxels = node["fusionSplitPriorParentAnchorSingleBlockerMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerMinRealSignal"]) fusionSplitPriorParentAnchorSingleBlockerMinRealSignal = node["fusionSplitPriorParentAnchorSingleBlockerMinRealSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerMinFarDistanceRadiusScale"]) fusionSplitPriorParentAnchorSingleBlockerMinFarDistanceRadiusScale = node["fusionSplitPriorParentAnchorSingleBlockerMinFarDistanceRadiusScale"].as<float>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerMaxContinuationPenalty"]) fusionSplitPriorParentAnchorSingleBlockerMaxContinuationPenalty = node["fusionSplitPriorParentAnchorSingleBlockerMaxContinuationPenalty"].as<float>();
        if (node["fusionSplitPriorParentAnchorSingleBlockerSelectionBonus"]) fusionSplitPriorParentAnchorSingleBlockerSelectionBonus = node["fusionSplitPriorParentAnchorSingleBlockerSelectionBonus"].as<float>();
        if (node["fusionSplitPriorLockAcceptedDaughtersForFinalPca"]) fusionSplitPriorLockAcceptedDaughtersForFinalPca = node["fusionSplitPriorLockAcceptedDaughtersForFinalPca"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerRescueEnabled"]) fusionSplitPriorCleanTwoRealSingleBlockerRescueEnabled = node["fusionSplitPriorCleanTwoRealSingleBlockerRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerMinParentShape"]) fusionSplitPriorCleanTwoRealSingleBlockerMinParentShape = node["fusionSplitPriorCleanTwoRealSingleBlockerMinParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerMaxNeighborClaimPenalty"]) fusionSplitPriorCleanTwoRealSingleBlockerMaxNeighborClaimPenalty = node["fusionSplitPriorCleanTwoRealSingleBlockerMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealSingleBlockerMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealSingleBlockerMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerMaxScore"]) fusionSplitPriorCleanTwoRealSingleBlockerMaxScore = node["fusionSplitPriorCleanTwoRealSingleBlockerMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerMinVoxels"]) fusionSplitPriorCleanTwoRealSingleBlockerMinVoxels = node["fusionSplitPriorCleanTwoRealSingleBlockerMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerMinSignal"]) fusionSplitPriorCleanTwoRealSingleBlockerMinSignal = node["fusionSplitPriorCleanTwoRealSingleBlockerMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSingleBlockerSelectionBonus"]) fusionSplitPriorCleanTwoRealSingleBlockerSelectionBonus = node["fusionSplitPriorCleanTwoRealSingleBlockerSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricRescueEnabled"]) fusionSplitPriorCleanTwoRealAsymmetricRescueEnabled = node["fusionSplitPriorCleanTwoRealAsymmetricRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealAsymmetricMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealAsymmetricMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricMaxScore"]) fusionSplitPriorCleanTwoRealAsymmetricMaxScore = node["fusionSplitPriorCleanTwoRealAsymmetricMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricMinVoxels"]) fusionSplitPriorCleanTwoRealAsymmetricMinVoxels = node["fusionSplitPriorCleanTwoRealAsymmetricMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricMinSignal"]) fusionSplitPriorCleanTwoRealAsymmetricMinSignal = node["fusionSplitPriorCleanTwoRealAsymmetricMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricMaxNeighborClaimPenalty"]) fusionSplitPriorCleanTwoRealAsymmetricMaxNeighborClaimPenalty = node["fusionSplitPriorCleanTwoRealAsymmetricMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricSelectionBonus"]) fusionSplitPriorCleanTwoRealAsymmetricSelectionBonus = node["fusionSplitPriorCleanTwoRealAsymmetricSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactRescueEnabled"]) fusionSplitPriorCleanTwoRealCompactRescueEnabled = node["fusionSplitPriorCleanTwoRealCompactRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealCompactMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealCompactMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMaxScore"]) fusionSplitPriorCleanTwoRealCompactMaxScore = node["fusionSplitPriorCleanTwoRealCompactMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinParentShape"]) fusionSplitPriorCleanTwoRealCompactMinParentShape = node["fusionSplitPriorCleanTwoRealCompactMinParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinVoxels"]) fusionSplitPriorCleanTwoRealCompactMinVoxels = node["fusionSplitPriorCleanTwoRealCompactMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinSignal"]) fusionSplitPriorCleanTwoRealCompactMinSignal = node["fusionSplitPriorCleanTwoRealCompactMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinParentPersistencePenalty"]) fusionSplitPriorCleanTwoRealCompactMinParentPersistencePenalty = node["fusionSplitPriorCleanTwoRealCompactMinParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMaxParentPersistencePenalty"]) fusionSplitPriorCleanTwoRealCompactMaxParentPersistencePenalty = node["fusionSplitPriorCleanTwoRealCompactMaxParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinNearParentDistance"]) fusionSplitPriorCleanTwoRealCompactMinNearParentDistance = node["fusionSplitPriorCleanTwoRealCompactMinNearParentDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMinSeparationRadiusScale"]) fusionSplitPriorCleanTwoRealCompactMinSeparationRadiusScale = node["fusionSplitPriorCleanTwoRealCompactMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealCompactMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealCompactMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactSelectionBonus"]) fusionSplitPriorCleanTwoRealCompactSelectionBonus = node["fusionSplitPriorCleanTwoRealCompactSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealRescueBeforeDefaultNegativeGate"]) fusionSplitPriorCleanTwoRealRescueBeforeDefaultNegativeGate = node["fusionSplitPriorCleanTwoRealRescueBeforeDefaultNegativeGate"].as<bool>();
        if (node["fusionSplitPriorParentAnchorOneRealSharedCandidatePenalty"]) fusionSplitPriorParentAnchorOneRealSharedCandidatePenalty = node["fusionSplitPriorParentAnchorOneRealSharedCandidatePenalty"].as<float>();
        if (node["fusionSplitPriorParentAnchorSharedCandidatePenaltyBypassEnabled"]) fusionSplitPriorParentAnchorSharedCandidatePenaltyBypassEnabled = node["fusionSplitPriorParentAnchorSharedCandidatePenaltyBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinWindowBoth"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMinWindowBoth = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowMissing"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowMissing = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowParentPersists"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowParentPersists = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinParentShape"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMinParentShape = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxScore"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMaxScore = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealVoxels"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealVoxels = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealSignal"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealSignal = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinFarDistance"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMinFarDistance = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinFarDistance"].as<float>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinLateralSeparation"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMinLateralSeparation = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxZDominance"]) fusionSplitPriorParentAnchorSharedPenaltyBypassMaxZDominance = node["fusionSplitPriorParentAnchorSharedPenaltyBypassMaxZDominance"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimRescueEnabled"]) fusionSplitPriorParentAnchorElongatedSharedClaimRescueEnabled = node["fusionSplitPriorParentAnchorElongatedSharedClaimRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinWindowBoth"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinWindowBoth = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowMissing"]) fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowMissing = node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowParentPersists"]) fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowParentPersists = node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinParentShape"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinParentShape = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxLowCompetitorShape"]) fusionSplitPriorParentAnchorElongatedSharedClaimMaxLowCompetitorShape = node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxLowCompetitorShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinShapeAdvantage"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinShapeAdvantage = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinShapeAdvantage"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxNeighborClaimPenalty"]) fusionSplitPriorParentAnchorElongatedSharedClaimMaxNeighborClaimPenalty = node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxScore"]) fusionSplitPriorParentAnchorElongatedSharedClaimMaxScore = node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinRealVoxels"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinRealVoxels = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinRealSignal"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinRealSignal = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinRealSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinFarDistance"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinFarDistance = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinFarDistance"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMinLateralSeparation"]) fusionSplitPriorParentAnchorElongatedSharedClaimMinLateralSeparation = node["fusionSplitPriorParentAnchorElongatedSharedClaimMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxZDominance"]) fusionSplitPriorParentAnchorElongatedSharedClaimMaxZDominance = node["fusionSplitPriorParentAnchorElongatedSharedClaimMaxZDominance"].as<float>();
        if (node["fusionSplitPriorParentAnchorElongatedSharedClaimSelectionBonus"]) fusionSplitPriorParentAnchorElongatedSharedClaimSelectionBonus = node["fusionSplitPriorParentAnchorElongatedSharedClaimSelectionBonus"].as<float>();
        if (node["fusionSplitPriorParentAnchorPreferElongatedCompetitorEnabled"]) fusionSplitPriorParentAnchorPreferElongatedCompetitorEnabled = node["fusionSplitPriorParentAnchorPreferElongatedCompetitorEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorPreferElongatedCompetitorMaxLowShape"]) fusionSplitPriorParentAnchorPreferElongatedCompetitorMaxLowShape = node["fusionSplitPriorParentAnchorPreferElongatedCompetitorMaxLowShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorPreferElongatedCompetitorMinShapeAdvantage"]) fusionSplitPriorParentAnchorPreferElongatedCompetitorMinShapeAdvantage = node["fusionSplitPriorParentAnchorPreferElongatedCompetitorMinShapeAdvantage"].as<float>();
        if (node["fusionSplitPriorParentAnchorPreferElongatedCompetitorPenalty"]) fusionSplitPriorParentAnchorPreferElongatedCompetitorPenalty = node["fusionSplitPriorParentAnchorPreferElongatedCompetitorPenalty"].as<float>();
        if (node["fusionSplitPriorWeakParentAnchoredFutureBypassEnabled"]) fusionSplitPriorWeakParentAnchoredFutureBypassEnabled = node["fusionSplitPriorWeakParentAnchoredFutureBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalRescueEnabled"]) fusionSplitPriorParentAnchorYoungStrongLocalRescueEnabled = node["fusionSplitPriorParentAnchorYoungStrongLocalRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMinWindowBoth"]) fusionSplitPriorParentAnchorYoungStrongLocalMinWindowBoth = node["fusionSplitPriorParentAnchorYoungStrongLocalMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowMissing"]) fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowMissing = node["fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowParentPersists"]) fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowParentPersists = node["fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMinParentShape"]) fusionSplitPriorParentAnchorYoungStrongLocalMinParentShape = node["fusionSplitPriorParentAnchorYoungStrongLocalMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMaxParentShape"]) fusionSplitPriorParentAnchorYoungStrongLocalMaxParentShape = node["fusionSplitPriorParentAnchorYoungStrongLocalMaxParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMaxScore"]) fusionSplitPriorParentAnchorYoungStrongLocalMaxScore = node["fusionSplitPriorParentAnchorYoungStrongLocalMaxScore"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMinRealVoxels"]) fusionSplitPriorParentAnchorYoungStrongLocalMinRealVoxels = node["fusionSplitPriorParentAnchorYoungStrongLocalMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMinRealSignal"]) fusionSplitPriorParentAnchorYoungStrongLocalMinRealSignal = node["fusionSplitPriorParentAnchorYoungStrongLocalMinRealSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMinFarDistance"]) fusionSplitPriorParentAnchorYoungStrongLocalMinFarDistance = node["fusionSplitPriorParentAnchorYoungStrongLocalMinFarDistance"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMinLateralSeparation"]) fusionSplitPriorParentAnchorYoungStrongLocalMinLateralSeparation = node["fusionSplitPriorParentAnchorYoungStrongLocalMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalMaxZDominance"]) fusionSplitPriorParentAnchorYoungStrongLocalMaxZDominance = node["fusionSplitPriorParentAnchorYoungStrongLocalMaxZDominance"].as<float>();
        if (node["fusionSplitPriorParentAnchorYoungStrongLocalSelectionBonus"]) fusionSplitPriorParentAnchorYoungStrongLocalSelectionBonus = node["fusionSplitPriorParentAnchorYoungStrongLocalSelectionBonus"].as<float>();
        if (node["fusionSplitPriorRejectShortUnbalancedCleanWindowDuplicate"]) fusionSplitPriorRejectShortUnbalancedCleanWindowDuplicate = node["fusionSplitPriorRejectShortUnbalancedCleanWindowDuplicate"].as<bool>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMinWindowBoth"]) fusionSplitPriorShortUnbalancedCleanWindowMinWindowBoth = node["fusionSplitPriorShortUnbalancedCleanWindowMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxWindowMissing"]) fusionSplitPriorShortUnbalancedCleanWindowMaxWindowMissing = node["fusionSplitPriorShortUnbalancedCleanWindowMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxWindowParentPersists"]) fusionSplitPriorShortUnbalancedCleanWindowMaxWindowParentPersists = node["fusionSplitPriorShortUnbalancedCleanWindowMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxBalancedBonus"]) fusionSplitPriorShortUnbalancedCleanWindowMaxBalancedBonus = node["fusionSplitPriorShortUnbalancedCleanWindowMaxBalancedBonus"].as<float>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMinParentShape"]) fusionSplitPriorShortUnbalancedCleanWindowMinParentShape = node["fusionSplitPriorShortUnbalancedCleanWindowMinParentShape"].as<float>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxSeparation"]) fusionSplitPriorShortUnbalancedCleanWindowMaxSeparation = node["fusionSplitPriorShortUnbalancedCleanWindowMaxSeparation"].as<float>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxParentDistanceBalance"]) fusionSplitPriorShortUnbalancedCleanWindowMaxParentDistanceBalance = node["fusionSplitPriorShortUnbalancedCleanWindowMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMinZDominance"]) fusionSplitPriorShortUnbalancedCleanWindowMinZDominance = node["fusionSplitPriorShortUnbalancedCleanWindowMinZDominance"].as<float>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxZDominance"]) fusionSplitPriorShortUnbalancedCleanWindowMaxZDominance = node["fusionSplitPriorShortUnbalancedCleanWindowMaxZDominance"].as<float>();
        if (node["fusionSplitPriorShortUnbalancedCleanWindowMaxRawScore"]) fusionSplitPriorShortUnbalancedCleanWindowMaxRawScore = node["fusionSplitPriorShortUnbalancedCleanWindowMaxRawScore"].as<float>();
        if (node["fusionSplitPriorRejectParentAnchorCleanWindowLowZDuplicate"]) fusionSplitPriorRejectParentAnchorCleanWindowLowZDuplicate = node["fusionSplitPriorRejectParentAnchorCleanWindowLowZDuplicate"].as<bool>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMinWindowBoth"]) fusionSplitPriorParentAnchorCleanWindowLowZMinWindowBoth = node["fusionSplitPriorParentAnchorCleanWindowLowZMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowMissing"]) fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowMissing = node["fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowParentPersists"]) fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowParentPersists = node["fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMinParentShape"]) fusionSplitPriorParentAnchorCleanWindowLowZMinParentShape = node["fusionSplitPriorParentAnchorCleanWindowLowZMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMaxSeparation"]) fusionSplitPriorParentAnchorCleanWindowLowZMaxSeparation = node["fusionSplitPriorParentAnchorCleanWindowLowZMaxSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMaxZDominance"]) fusionSplitPriorParentAnchorCleanWindowLowZMaxZDominance = node["fusionSplitPriorParentAnchorCleanWindowLowZMaxZDominance"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowLowZMaxScore"]) fusionSplitPriorParentAnchorCleanWindowLowZMaxScore = node["fusionSplitPriorParentAnchorCleanWindowLowZMaxScore"].as<float>();
        if (node["fusionSplitPriorRejectParentAnchorCleanWindowHighZDuplicate"]) fusionSplitPriorRejectParentAnchorCleanWindowHighZDuplicate = node["fusionSplitPriorRejectParentAnchorCleanWindowHighZDuplicate"].as<bool>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMinWindowBoth"]) fusionSplitPriorParentAnchorCleanWindowHighZMinWindowBoth = node["fusionSplitPriorParentAnchorCleanWindowHighZMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowMissing"]) fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowMissing = node["fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowParentPersists"]) fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowParentPersists = node["fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowParentPersists"].as<int>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMinParentShape"]) fusionSplitPriorParentAnchorCleanWindowHighZMinParentShape = node["fusionSplitPriorParentAnchorCleanWindowHighZMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMaxSeparation"]) fusionSplitPriorParentAnchorCleanWindowHighZMaxSeparation = node["fusionSplitPriorParentAnchorCleanWindowHighZMaxSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMaxLateralSeparation"]) fusionSplitPriorParentAnchorCleanWindowHighZMaxLateralSeparation = node["fusionSplitPriorParentAnchorCleanWindowHighZMaxLateralSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMinZDominance"]) fusionSplitPriorParentAnchorCleanWindowHighZMinZDominance = node["fusionSplitPriorParentAnchorCleanWindowHighZMinZDominance"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMaxRealSignal"]) fusionSplitPriorParentAnchorCleanWindowHighZMaxRealSignal = node["fusionSplitPriorParentAnchorCleanWindowHighZMaxRealSignal"].as<float>();
        if (node["fusionSplitPriorParentAnchorCleanWindowHighZMaxScore"]) fusionSplitPriorParentAnchorCleanWindowHighZMaxScore = node["fusionSplitPriorParentAnchorCleanWindowHighZMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimRescueEnabled"]) fusionSplitPriorCleanTwoRealHighNeighborClaimRescueEnabled = node["fusionSplitPriorCleanTwoRealHighNeighborClaimRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealHighNeighborClaimMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimMaxScore"]) fusionSplitPriorCleanTwoRealHighNeighborClaimMaxScore = node["fusionSplitPriorCleanTwoRealHighNeighborClaimMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinVoxels"]) fusionSplitPriorCleanTwoRealHighNeighborClaimMinVoxels = node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinSignal"]) fusionSplitPriorCleanTwoRealHighNeighborClaimMinSignal = node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinNeighborClaimPenalty"]) fusionSplitPriorCleanTwoRealHighNeighborClaimMinNeighborClaimPenalty = node["fusionSplitPriorCleanTwoRealHighNeighborClaimMinNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimMaxContinuationClaimPenalty"]) fusionSplitPriorCleanTwoRealHighNeighborClaimMaxContinuationClaimPenalty = node["fusionSplitPriorCleanTwoRealHighNeighborClaimMaxContinuationClaimPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealHighNeighborClaimSelectionBonus"]) fusionSplitPriorCleanTwoRealHighNeighborClaimSelectionBonus = node["fusionSplitPriorCleanTwoRealHighNeighborClaimSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimRescueEnabled"]) fusionSplitPriorCleanTwoRealSharedClaimRescueEnabled = node["fusionSplitPriorCleanTwoRealSharedClaimRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimMaxBlockers"]) fusionSplitPriorCleanTwoRealSharedClaimMaxBlockers = node["fusionSplitPriorCleanTwoRealSharedClaimMaxBlockers"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimMinParentShape"]) fusionSplitPriorCleanTwoRealSharedClaimMinParentShape = node["fusionSplitPriorCleanTwoRealSharedClaimMinParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimMaxNeighborClaimPenalty"]) fusionSplitPriorCleanTwoRealSharedClaimMaxNeighborClaimPenalty = node["fusionSplitPriorCleanTwoRealSharedClaimMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealSharedClaimMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealSharedClaimMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimMaxScore"]) fusionSplitPriorCleanTwoRealSharedClaimMaxScore = node["fusionSplitPriorCleanTwoRealSharedClaimMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealSharedClaimSelectionBonus"]) fusionSplitPriorCleanTwoRealSharedClaimSelectionBonus = node["fusionSplitPriorCleanTwoRealSharedClaimSelectionBonus"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimRescueEnabled"]) fusionSplitPriorCleanTwoRealAsymmetricClaimRescueEnabled = node["fusionSplitPriorCleanTwoRealAsymmetricClaimRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentShape"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentShape = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxBlockerShape"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMaxBlockerShape = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxBlockerShape"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinShapeAdvantage"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinShapeAdvantage = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinShapeAdvantage"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxContinuationPenalty"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMaxContinuationPenalty = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxContinuationPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxMidpointDistance"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMaxMidpointDistance = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinFarParentDistance"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinFarParentDistance = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinFarParentDistance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinSeparationRadiusScale"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinSeparationRadiusScale = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinVoxels"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinVoxels = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinSignal"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMinSignal = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxScore"]) fusionSplitPriorCleanTwoRealAsymmetricClaimMaxScore = node["fusionSplitPriorCleanTwoRealAsymmetricClaimMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealAsymmetricClaimSelectionBonus"]) fusionSplitPriorCleanTwoRealAsymmetricClaimSelectionBonus = node["fusionSplitPriorCleanTwoRealAsymmetricClaimSelectionBonus"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoEnabled"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoEnabled = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoEnabled"].as<bool>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinLiveCells"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinLiveCells = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinLiveCells"].as<int>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinWindowBoth"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinWindowBoth = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinParentShape"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinParentShape = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinParentShape"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxFarDistance"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxFarDistance = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxFarDistance"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxMidpointDistance"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxMidpointDistance = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxNeighborClaimPenalty"]) fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxNeighborClaimPenalty = node["fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassEnabled"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassEnabled = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLiveCells"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLiveCells = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLiveCells"].as<int>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinWindowBoth"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinWindowBoth = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinParentShape"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinParentShape = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinParentShape"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxParentShape"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxParentShape = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxParentShape"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxScore"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxScore = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealVoxels"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealVoxels = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealVoxels"].as<int>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealSignal"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealSignal = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealSignal"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinFarDistance"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinFarDistance = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinFarDistance"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxFarDistance"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxFarDistance = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxFarDistance"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLateralSeparation"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLateralSeparation = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLateralSeparation"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxZDominance"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxZDominance = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxZDominance"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxMidpointDistance"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxMidpointDistance = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxNeighborClaimPenalty"]) fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxNeighborClaimPenalty = node["fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealDuplicateBypassEnabled"]) fusionSplitPriorCleanTwoRealDuplicateBypassEnabled = node["fusionSplitPriorCleanTwoRealDuplicateBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealDuplicateBypassMinImageGain"]) fusionSplitPriorCleanTwoRealDuplicateBypassMinImageGain = node["fusionSplitPriorCleanTwoRealDuplicateBypassMinImageGain"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealDuplicateBypassMaxBridgeValleyRatio"]) fusionSplitPriorCleanTwoRealDuplicateBypassMaxBridgeValleyRatio = node["fusionSplitPriorCleanTwoRealDuplicateBypassMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealDuplicateBypassMinBridgeGapWidth"]) fusionSplitPriorCleanTwoRealDuplicateBypassMinBridgeGapWidth = node["fusionSplitPriorCleanTwoRealDuplicateBypassMinBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealDuplicateBypassMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealDuplicateBypassMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealDuplicateBypassMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealDuplicateBypassMaxScore"]) fusionSplitPriorCleanTwoRealDuplicateBypassMaxScore = node["fusionSplitPriorCleanTwoRealDuplicateBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassEnabled"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassEnabled = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinImageGain"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinImageGain = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinImageGain"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxBridgeValleyRatio"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxBridgeValleyRatio = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapCostFraction"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapCostFraction = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxSoftPenaltyFraction"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxSoftPenaltyFraction = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxSoftPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinParentDistanceBalance"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinParentDistanceBalance = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxScore"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxScore = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapToImageGainRatio"]) fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapToImageGainRatio = node["fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorRejectLowShapeZDominantPairs"]) fusionSplitPriorRejectLowShapeZDominantPairs = node["fusionSplitPriorRejectLowShapeZDominantPairs"].as<bool>();
        if (node["fusionSplitPriorLowShapeZDominantMaxParentShape"]) fusionSplitPriorLowShapeZDominantMaxParentShape = node["fusionSplitPriorLowShapeZDominantMaxParentShape"].as<float>();
        if (node["fusionSplitPriorLowShapeZDominantMinZDominance"]) fusionSplitPriorLowShapeZDominantMinZDominance = node["fusionSplitPriorLowShapeZDominantMinZDominance"].as<float>();
        if (node["fusionSplitPriorRejectCleanWindowSeedColumnZStack"]) fusionSplitPriorRejectCleanWindowSeedColumnZStack = node["fusionSplitPriorRejectCleanWindowSeedColumnZStack"].as<bool>();
        if (node["fusionSplitPriorCleanWindowSeedColumnRequireBalancedBonus"]) fusionSplitPriorCleanWindowSeedColumnRequireBalancedBonus = node["fusionSplitPriorCleanWindowSeedColumnRequireBalancedBonus"].as<bool>();
        if (node["fusionSplitPriorCleanWindowSeedColumnMaxLateralSeparation"]) fusionSplitPriorCleanWindowSeedColumnMaxLateralSeparation = node["fusionSplitPriorCleanWindowSeedColumnMaxLateralSeparation"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnMinZDominance"]) fusionSplitPriorCleanWindowSeedColumnMinZDominance = node["fusionSplitPriorCleanWindowSeedColumnMinZDominance"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnMinParentShape"]) fusionSplitPriorCleanWindowSeedColumnMinParentShape = node["fusionSplitPriorCleanWindowSeedColumnMinParentShape"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnMaxParentShape"]) fusionSplitPriorCleanWindowSeedColumnMaxParentShape = node["fusionSplitPriorCleanWindowSeedColumnMaxParentShape"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalBypassEnabled"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalBypassEnabled = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalBypassEnabled"].as<bool>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSeparation"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSeparation = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSeparation"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinParentDistanceBalance"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinParentDistanceBalance = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinVoxels"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinVoxels = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinVoxels"].as<int>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSignal"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSignal = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSignal"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxScore"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxScore = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxScore"].as<float>();
        if (node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxMidpointDistance"]) fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxMidpointDistance = node["fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxMidpointDistance"].as<float>();
        if (node["fusionSplitPriorRejectParentAnchoredSeedColumnDuplicate"]) fusionSplitPriorRejectParentAnchoredSeedColumnDuplicate = node["fusionSplitPriorRejectParentAnchoredSeedColumnDuplicate"].as<bool>();
        if (node["fusionSplitPriorParentAnchoredSeedColumnMaxSiblingLateralSeparation"]) fusionSplitPriorParentAnchoredSeedColumnMaxSiblingLateralSeparation = node["fusionSplitPriorParentAnchoredSeedColumnMaxSiblingLateralSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchoredSeedColumnMinSiblingZSeparation"]) fusionSplitPriorParentAnchoredSeedColumnMinSiblingZSeparation = node["fusionSplitPriorParentAnchoredSeedColumnMinSiblingZSeparation"].as<float>();
        if (node["fusionSplitPriorParentAnchoredSeedColumnSiblingCloserMargin"]) fusionSplitPriorParentAnchoredSeedColumnSiblingCloserMargin = node["fusionSplitPriorParentAnchoredSeedColumnSiblingCloserMargin"].as<float>();
        if (node["fusionSplitPriorParentAnchoredSeedColumnMaxSiblingAnchorDistance"]) fusionSplitPriorParentAnchoredSeedColumnMaxSiblingAnchorDistance = node["fusionSplitPriorParentAnchoredSeedColumnMaxSiblingAnchorDistance"].as<float>();
        if (node["fusionSplitPriorParentAnchoredSeedColumnMinParentShape"]) fusionSplitPriorParentAnchoredSeedColumnMinParentShape = node["fusionSplitPriorParentAnchoredSeedColumnMinParentShape"].as<float>();
        if (node["fusionSplitPriorParentAnchoredSeedColumnMaxParentShape"]) fusionSplitPriorParentAnchoredSeedColumnMaxParentShape = node["fusionSplitPriorParentAnchoredSeedColumnMaxParentShape"].as<float>();
        if (node["fusionSplitPriorRejectNonWindowLowShapeOverlapDuplicate"]) fusionSplitPriorRejectNonWindowLowShapeOverlapDuplicate = node["fusionSplitPriorRejectNonWindowLowShapeOverlapDuplicate"].as<bool>();
        if (node["fusionSplitPriorNonWindowLowShapeMaxParentShape"]) fusionSplitPriorNonWindowLowShapeMaxParentShape = node["fusionSplitPriorNonWindowLowShapeMaxParentShape"].as<float>();
        if (node["fusionSplitPriorNonWindowLowShapeMinOverlapCost"]) fusionSplitPriorNonWindowLowShapeMinOverlapCost = node["fusionSplitPriorNonWindowLowShapeMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorNonWindowLowShapeMaxBridgeGapWidth"]) fusionSplitPriorNonWindowLowShapeMaxBridgeGapWidth = node["fusionSplitPriorNonWindowLowShapeMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorRejectPrepassFallbackWeakImageOverlapDuplicate"]) fusionSplitPriorRejectPrepassFallbackWeakImageOverlapDuplicate = node["fusionSplitPriorRejectPrepassFallbackWeakImageOverlapDuplicate"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackWeakImageOverlapMaxImageGain"]) fusionSplitPriorPrepassFallbackWeakImageOverlapMaxImageGain = node["fusionSplitPriorPrepassFallbackWeakImageOverlapMaxImageGain"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackWeakImageOverlapMinOverlapCost"]) fusionSplitPriorPrepassFallbackWeakImageOverlapMinOverlapCost = node["fusionSplitPriorPrepassFallbackWeakImageOverlapMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackWeakImageOverlapMaxBridgeGapWidth"]) fusionSplitPriorPrepassFallbackWeakImageOverlapMaxBridgeGapWidth = node["fusionSplitPriorPrepassFallbackWeakImageOverlapMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackWeakImageOverlapMinBridgeValleyRatio"]) fusionSplitPriorPrepassFallbackWeakImageOverlapMinBridgeValleyRatio = node["fusionSplitPriorPrepassFallbackWeakImageOverlapMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorRejectWeakAsymmetricCleanWindowPairEnabled"]) fusionSplitPriorRejectWeakAsymmetricCleanWindowPairEnabled = node["fusionSplitPriorRejectWeakAsymmetricCleanWindowPairEnabled"].as<bool>();
        if (node["fusionSplitPriorWeakAsymmetricCleanWindowMinWindowBoth"]) fusionSplitPriorWeakAsymmetricCleanWindowMinWindowBoth = node["fusionSplitPriorWeakAsymmetricCleanWindowMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorWeakAsymmetricCleanWindowMaxBalancedBonus"]) fusionSplitPriorWeakAsymmetricCleanWindowMaxBalancedBonus = node["fusionSplitPriorWeakAsymmetricCleanWindowMaxBalancedBonus"].as<float>();
        if (node["fusionSplitPriorWeakAsymmetricCleanWindowMaxParentDistanceBalance"]) fusionSplitPriorWeakAsymmetricCleanWindowMaxParentDistanceBalance = node["fusionSplitPriorWeakAsymmetricCleanWindowMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorWeakAsymmetricCleanWindowMinVoxels"]) fusionSplitPriorWeakAsymmetricCleanWindowMinVoxels = node["fusionSplitPriorWeakAsymmetricCleanWindowMinVoxels"].as<int>();
        if (node["fusionSplitPriorWeakAsymmetricCleanWindowMinSignal"]) fusionSplitPriorWeakAsymmetricCleanWindowMinSignal = node["fusionSplitPriorWeakAsymmetricCleanWindowMinSignal"].as<float>();
        if (node["fusionSplitPriorWeakAsymmetricCleanWindowMinRawScore"]) fusionSplitPriorWeakAsymmetricCleanWindowMinRawScore = node["fusionSplitPriorWeakAsymmetricCleanWindowMinRawScore"].as<float>();
        if (node["fusionSplitPriorRejectLowShapeUnbalancedPositiveCleanWindowPairEnabled"]) fusionSplitPriorRejectLowShapeUnbalancedPositiveCleanWindowPairEnabled = node["fusionSplitPriorRejectLowShapeUnbalancedPositiveCleanWindowPairEnabled"].as<bool>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowRequireTemporalRepair"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowRequireTemporalRepair = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowRequireTemporalRepair"].as<bool>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxBalancedBonus"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxBalancedBonus = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxBalancedBonus"].as<float>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentShape"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentShape = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentShape"].as<float>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentDistanceBalance"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentDistanceBalance = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinScore"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinScore = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinScore"].as<float>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinRawScore"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinRawScore = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinRawScore"].as<float>();
        if (node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinSeparation"]) fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinSeparation = node["fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinSeparation"].as<float>();
        if (node["fusionSplitPriorRejectTriaxialNoBalancedCleanWindowPairEnabled"]) fusionSplitPriorRejectTriaxialNoBalancedCleanWindowPairEnabled = node["fusionSplitPriorRejectTriaxialNoBalancedCleanWindowPairEnabled"].as<bool>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinWindowBoth"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMinWindowBoth = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMaxBalancedBonus"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMaxBalancedBonus = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMaxBalancedBonus"].as<float>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentShape"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentShape = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentShape"].as<float>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMaxLongMidRatio"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMaxLongMidRatio = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMaxLongMidRatio"].as<float>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinMidShortRatio"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMinMidShortRatio = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinMidShortRatio"].as<float>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentDistanceBalance"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentDistanceBalance = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorTriaxialNoBalancedCleanWindowMaxRawScore"]) fusionSplitPriorTriaxialNoBalancedCleanWindowMaxRawScore = node["fusionSplitPriorTriaxialNoBalancedCleanWindowMaxRawScore"].as<float>();
        if (node["fusionSplitPriorRejectWeakWindowNoValleyOverlapDuplicate"]) fusionSplitPriorRejectWeakWindowNoValleyOverlapDuplicate = node["fusionSplitPriorRejectWeakWindowNoValleyOverlapDuplicate"].as<bool>();
        if (node["fusionSplitPriorWeakWindowNoValleyMaxImageGain"]) fusionSplitPriorWeakWindowNoValleyMaxImageGain = node["fusionSplitPriorWeakWindowNoValleyMaxImageGain"].as<float>();
        if (node["fusionSplitPriorWeakWindowNoValleyMinOverlapCost"]) fusionSplitPriorWeakWindowNoValleyMinOverlapCost = node["fusionSplitPriorWeakWindowNoValleyMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorWeakWindowNoValleyMaxBridgeGapWidth"]) fusionSplitPriorWeakWindowNoValleyMaxBridgeGapWidth = node["fusionSplitPriorWeakWindowNoValleyMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorWeakWindowNoValleyMinBridgeValleyRatio"]) fusionSplitPriorWeakWindowNoValleyMinBridgeValleyRatio = node["fusionSplitPriorWeakWindowNoValleyMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorRejectWindowOneSidedNoValleyUnbalancedPairEnabled"]) fusionSplitPriorRejectWindowOneSidedNoValleyUnbalancedPairEnabled = node["fusionSplitPriorRejectWindowOneSidedNoValleyUnbalancedPairEnabled"].as<bool>();
        if (node["fusionSplitPriorWindowOneSidedNoValleyMinWindowBoth"]) fusionSplitPriorWindowOneSidedNoValleyMinWindowBoth = node["fusionSplitPriorWindowOneSidedNoValleyMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorWindowOneSidedNoValleyMaxBalancedBonus"]) fusionSplitPriorWindowOneSidedNoValleyMaxBalancedBonus = node["fusionSplitPriorWindowOneSidedNoValleyMaxBalancedBonus"].as<float>();
        if (node["fusionSplitPriorWindowOneSidedNoValleyMinParentShape"]) fusionSplitPriorWindowOneSidedNoValleyMinParentShape = node["fusionSplitPriorWindowOneSidedNoValleyMinParentShape"].as<float>();
        if (node["fusionSplitPriorWindowOneSidedNoValleyMaxBridgeGapWidth"]) fusionSplitPriorWindowOneSidedNoValleyMaxBridgeGapWidth = node["fusionSplitPriorWindowOneSidedNoValleyMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorWindowOneSidedNoValleyMinWorstValleyRatio"]) fusionSplitPriorWindowOneSidedNoValleyMinWorstValleyRatio = node["fusionSplitPriorWindowOneSidedNoValleyMinWorstValleyRatio"].as<float>();
        if (node["fusionSplitPriorWindowOneSidedNoValleyMinImageGain"]) fusionSplitPriorWindowOneSidedNoValleyMinImageGain = node["fusionSplitPriorWindowOneSidedNoValleyMinImageGain"].as<float>();
        if (node["fusionSplitPriorRejectWindowNoValleyOverlapDominatedDuplicate"]) fusionSplitPriorRejectWindowNoValleyOverlapDominatedDuplicate = node["fusionSplitPriorRejectWindowNoValleyOverlapDominatedDuplicate"].as<bool>();
        if (node["fusionSplitPriorWindowNoValleyOverlapDominatedMinWindowBoth"]) fusionSplitPriorWindowNoValleyOverlapDominatedMinWindowBoth = node["fusionSplitPriorWindowNoValleyOverlapDominatedMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapCost"]) fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapCost = node["fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapToImageGainRatio"]) fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapToImageGainRatio = node["fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorWindowNoValleyOverlapDominatedMaxBridgeGapWidth"]) fusionSplitPriorWindowNoValleyOverlapDominatedMaxBridgeGapWidth = node["fusionSplitPriorWindowNoValleyOverlapDominatedMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorWindowNoValleyOverlapDominatedMinBridgeValleyRatio"]) fusionSplitPriorWindowNoValleyOverlapDominatedMinBridgeValleyRatio = node["fusionSplitPriorWindowNoValleyOverlapDominatedMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorRejectWindowSoftPenaltyPositiveSmallGainDuplicate"]) fusionSplitPriorRejectWindowSoftPenaltyPositiveSmallGainDuplicate = node["fusionSplitPriorRejectWindowSoftPenaltyPositiveSmallGainDuplicate"].as<bool>();
        if (node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinWindowBoth"]) fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinWindowBoth = node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMaxImageGain"]) fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMaxImageGain = node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMaxImageGain"].as<float>();
        if (node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinSoftPenaltyToImageGainRatio"]) fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinSoftPenaltyToImageGainRatio = node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinSoftPenaltyToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinGateDiff"]) fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinGateDiff = node["fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinGateDiff"].as<float>();
        if (node["fusionSplitPriorRejectSeedZColumnNoValleyOverlapDuplicate"]) fusionSplitPriorRejectSeedZColumnNoValleyOverlapDuplicate = node["fusionSplitPriorRejectSeedZColumnNoValleyOverlapDuplicate"].as<bool>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMaxSeedLateralSeparation"]) fusionSplitPriorSeedZColumnNoValleyMaxSeedLateralSeparation = node["fusionSplitPriorSeedZColumnNoValleyMaxSeedLateralSeparation"].as<float>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMinSeedZDominance"]) fusionSplitPriorSeedZColumnNoValleyMinSeedZDominance = node["fusionSplitPriorSeedZColumnNoValleyMinSeedZDominance"].as<float>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMinWindowBoth"]) fusionSplitPriorSeedZColumnNoValleyMinWindowBoth = node["fusionSplitPriorSeedZColumnNoValleyMinWindowBoth"].as<int>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMinOverlapCost"]) fusionSplitPriorSeedZColumnNoValleyMinOverlapCost = node["fusionSplitPriorSeedZColumnNoValleyMinOverlapCost"].as<float>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMinOverlapToImageGainRatio"]) fusionSplitPriorSeedZColumnNoValleyMinOverlapToImageGainRatio = node["fusionSplitPriorSeedZColumnNoValleyMinOverlapToImageGainRatio"].as<float>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMaxBridgeGapWidth"]) fusionSplitPriorSeedZColumnNoValleyMaxBridgeGapWidth = node["fusionSplitPriorSeedZColumnNoValleyMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorSeedZColumnNoValleyMinBridgeValleyRatio"]) fusionSplitPriorSeedZColumnNoValleyMinBridgeValleyRatio = node["fusionSplitPriorSeedZColumnNoValleyMinBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorRejectWeakFutureSeedZColumnNoValleyDuplicate"]) fusionSplitPriorRejectWeakFutureSeedZColumnNoValleyDuplicate = node["fusionSplitPriorRejectWeakFutureSeedZColumnNoValleyDuplicate"].as<bool>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxSeedLateralSeparation"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxSeedLateralSeparation = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxSeedLateralSeparation"].as<float>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMinSeedZDominance"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMinSeedZDominance = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMinSeedZDominance"].as<float>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowBoth"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowBoth = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowBoth"].as<int>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowMissing"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowMissing = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowMissing"].as<int>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxParentPersists"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxParentPersists = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxParentPersists"].as<int>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxBridgeGapWidth"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxBridgeGapWidth = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMinWorstBridgeValleyRatio"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMinWorstBridgeValleyRatio = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMinWorstBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMinBridgeValleyFromBright"]) fusionSplitPriorWeakFutureSeedZColumnNoValleyMinBridgeValleyFromBright = node["fusionSplitPriorWeakFutureSeedZColumnNoValleyMinBridgeValleyFromBright"].as<float>();
        if (node["fusionSplitPriorReanchorNonParentDuplicateToOtherDaughter"]) fusionSplitPriorReanchorNonParentDuplicateToOtherDaughter = node["fusionSplitPriorReanchorNonParentDuplicateToOtherDaughter"].as<bool>();
        if (node["fusionSplitPriorNonParentDuplicateReanchorMinImageGain"]) fusionSplitPriorNonParentDuplicateReanchorMinImageGain = node["fusionSplitPriorNonParentDuplicateReanchorMinImageGain"].as<float>();
        if (node["fusionSplitPriorNonParentDuplicateReanchorMaxBridgeValleyRatio"]) fusionSplitPriorNonParentDuplicateReanchorMaxBridgeValleyRatio = node["fusionSplitPriorNonParentDuplicateReanchorMaxBridgeValleyRatio"].as<float>();
        if (node["fusionSplitPriorNonParentDuplicateReanchorMinBridgeGapWidth"]) fusionSplitPriorNonParentDuplicateReanchorMinBridgeGapWidth = node["fusionSplitPriorNonParentDuplicateReanchorMinBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorNonParentDuplicateReanchorMinMove"]) fusionSplitPriorNonParentDuplicateReanchorMinMove = node["fusionSplitPriorNonParentDuplicateReanchorMinMove"].as<float>();
        if (node["fusionSplitPriorNonParentDuplicateReanchorMinParentDistanceBalance"]) fusionSplitPriorNonParentDuplicateReanchorMinParentDistanceBalance = node["fusionSplitPriorNonParentDuplicateReanchorMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorMinDaughterParentDistance"]) fusionSplitPriorMinDaughterParentDistance = node["fusionSplitPriorMinDaughterParentDistance"].as<float>();
        if (node["fusionSplitPriorMinDaughterParentDistanceRadiusScale"]) fusionSplitPriorMinDaughterParentDistanceRadiusScale = node["fusionSplitPriorMinDaughterParentDistanceRadiusScale"].as<float>();
        if (node["fusionSplitPriorMinParentDistanceBalance"]) fusionSplitPriorMinParentDistanceBalance = node["fusionSplitPriorMinParentDistanceBalance"].as<float>();
        if (node["fusionSplitPriorParentPersistencePenalty"]) fusionSplitPriorParentPersistencePenalty = node["fusionSplitPriorParentPersistencePenalty"].as<float>();
        if (node["fusionSplitPriorNeighborClaimPenalty"]) fusionSplitPriorNeighborClaimPenalty = node["fusionSplitPriorNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorNeighborClaimMargin"]) fusionSplitPriorNeighborClaimMargin = node["fusionSplitPriorNeighborClaimMargin"].as<float>();
        if (node["fusionSplitPriorMaxNeighborClaimPenalty"]) fusionSplitPriorMaxNeighborClaimPenalty = node["fusionSplitPriorMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorDebugTopN"]) fusionSplitPriorDebugTopN = node["fusionSplitPriorDebugTopN"].as<int>();
        if (node["fusionSplitPriorFallbackToClassicOnReject"]) fusionSplitPriorFallbackToClassicOnReject = node["fusionSplitPriorFallbackToClassicOnReject"].as<bool>();
        if (node["fusionSplitPriorUseDedicatedCostGate"]) fusionSplitPriorUseDedicatedCostGate = node["fusionSplitPriorUseDedicatedCostGate"].as<bool>();
        if (node["fusionSplitPriorUseImageCostGate"]) fusionSplitPriorUseImageCostGate = node["fusionSplitPriorUseImageCostGate"].as<bool>();
        if (node["fusionSplitPriorCost"]) fusionSplitPriorCost = node["fusionSplitPriorCost"].as<float>();
        if (node["fusionSplitPriorCostFraction"]) fusionSplitPriorCostFraction = node["fusionSplitPriorCostFraction"].as<float>();
        if (node["fusionSplitPriorMaxPositiveCostFraction"]) fusionSplitPriorMaxPositiveCostFraction = node["fusionSplitPriorMaxPositiveCostFraction"].as<float>();
        if (node["fusionSplitPriorPositiveGateMinImageGain"]) fusionSplitPriorPositiveGateMinImageGain = node["fusionSplitPriorPositiveGateMinImageGain"].as<float>();
        if (node["fusionSplitPriorPositiveGateMinImageGainPenaltyRatio"]) fusionSplitPriorPositiveGateMinImageGainPenaltyRatio = node["fusionSplitPriorPositiveGateMinImageGainPenaltyRatio"].as<float>();
        if (node["fusionSplitPriorPositiveGateElongatedParentMinShape"]) fusionSplitPriorPositiveGateElongatedParentMinShape = node["fusionSplitPriorPositiveGateElongatedParentMinShape"].as<float>();
        if (node["fusionSplitPriorPositiveGateElongatedMaxRawWorsening"]) fusionSplitPriorPositiveGateElongatedMaxRawWorsening = node["fusionSplitPriorPositiveGateElongatedMaxRawWorsening"].as<float>();
        if (node["fusionSplitPriorPositiveGateElongatedMaxSoftPenaltyFraction"]) fusionSplitPriorPositiveGateElongatedMaxSoftPenaltyFraction = node["fusionSplitPriorPositiveGateElongatedMaxSoftPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorPositiveGateElongatedMaxScore"]) fusionSplitPriorPositiveGateElongatedMaxScore = node["fusionSplitPriorPositiveGateElongatedMaxScore"].as<float>();
        if (node["fusionSplitPriorMaxOverlapCostFraction"]) fusionSplitPriorMaxOverlapCostFraction = node["fusionSplitPriorMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorHighConfidenceMaxScore"]) fusionSplitPriorHighConfidenceMaxScore = node["fusionSplitPriorHighConfidenceMaxScore"].as<float>();
        if (node["fusionSplitPriorHighConfidenceMaxOverlapCostFraction"]) fusionSplitPriorHighConfidenceMaxOverlapCostFraction = node["fusionSplitPriorHighConfidenceMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorHighConfidenceAxisAlignmentDegrees"]) fusionSplitPriorHighConfidenceAxisAlignmentDegrees = node["fusionSplitPriorHighConfidenceAxisAlignmentDegrees"].as<float>();
        if (node["fusionSplitPriorDaughterVolumeScale"]) fusionSplitPriorDaughterVolumeScale = node["fusionSplitPriorDaughterVolumeScale"].as<float>();
        if (node["fusionSplitPriorPrefilterMaxValleyRatio"]) fusionSplitPriorPrefilterMaxValleyRatio = node["fusionSplitPriorPrefilterMaxValleyRatio"].as<float>();
        if (node["fusionSplitPriorBridgeMaxValleyRatio"]) fusionSplitPriorBridgeMaxValleyRatio = node["fusionSplitPriorBridgeMaxValleyRatio"].as<float>();
        if (node["fusionSplitPriorMinBridgeGapWidth"]) fusionSplitPriorMinBridgeGapWidth = node["fusionSplitPriorMinBridgeGapWidth"].as<float>();
        if (node["fusionSplitPriorMinEdgeBrightness"]) fusionSplitPriorMinEdgeBrightness = node["fusionSplitPriorMinEdgeBrightness"].as<float>();
        if (node["fusionSplitPriorMaxDaughterOverlapFraction"]) fusionSplitPriorMaxDaughterOverlapFraction = node["fusionSplitPriorMaxDaughterOverlapFraction"].as<float>();
        if (node["fusionSplitPriorSoftGateEnabled"]) fusionSplitPriorSoftGateEnabled = node["fusionSplitPriorSoftGateEnabled"].as<bool>();
        if (node["fusionSplitPriorSoftAxisPenaltyFraction"]) fusionSplitPriorSoftAxisPenaltyFraction = node["fusionSplitPriorSoftAxisPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorSoftDaughterOverlapPenaltyFraction"]) fusionSplitPriorSoftDaughterOverlapPenaltyFraction = node["fusionSplitPriorSoftDaughterOverlapPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorSoftValleyPenaltyFraction"]) fusionSplitPriorSoftValleyPenaltyFraction = node["fusionSplitPriorSoftValleyPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorSoftBridgeGapPenaltyFraction"]) fusionSplitPriorSoftBridgeGapPenaltyFraction = node["fusionSplitPriorSoftBridgeGapPenaltyFraction"].as<float>();
        if (node["fusionSplitPriorSoftOverlapCostPenaltyWeight"]) fusionSplitPriorSoftOverlapCostPenaltyWeight = node["fusionSplitPriorSoftOverlapCostPenaltyWeight"].as<float>();
        if (node["fusionSplitPriorBridgeEvidenceWaivesOverlapSoftPenalty"]) fusionSplitPriorBridgeEvidenceWaivesOverlapSoftPenalty = node["fusionSplitPriorBridgeEvidenceWaivesOverlapSoftPenalty"].as<bool>();
        if (node["fusionSplitPriorHardMaxDaughterOverlapFraction"]) fusionSplitPriorHardMaxDaughterOverlapFraction = node["fusionSplitPriorHardMaxDaughterOverlapFraction"].as<float>();
        if (node["fusionSplitPriorHardMaxValleyRatio"]) fusionSplitPriorHardMaxValleyRatio = node["fusionSplitPriorHardMaxValleyRatio"].as<float>();
        if (node["fusionSplitPriorHardMaxOverlapCostFraction"]) fusionSplitPriorHardMaxOverlapCostFraction = node["fusionSplitPriorHardMaxOverlapCostFraction"].as<float>();
        if (node["fusionSplitPriorMinPostRefitLateralSeparation"]) fusionSplitPriorMinPostRefitLateralSeparation = node["fusionSplitPriorMinPostRefitLateralSeparation"].as<float>();
        if (node["fusionSplitPriorMinPostRefitLateralSeparationRadiusScale"]) fusionSplitPriorMinPostRefitLateralSeparationRadiusScale = node["fusionSplitPriorMinPostRefitLateralSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorMaxZDominanceForLowLateralSeparation"]) fusionSplitPriorMaxZDominanceForLowLateralSeparation = node["fusionSplitPriorMaxZDominanceForLowLateralSeparation"].as<float>();
        if (node["fusionSplitPriorZDominantTieBreakScoreMargin"]) fusionSplitPriorZDominantTieBreakScoreMargin = node["fusionSplitPriorZDominantTieBreakScoreMargin"].as<float>();
        if (node["fusionSplitPriorZDominantTieBreakMinZDominance"]) fusionSplitPriorZDominantTieBreakMinZDominance = node["fusionSplitPriorZDominantTieBreakMinZDominance"].as<float>();
        if (node["fusionSplitPriorZDominantTieBreakMaxLateralRadiusScale"]) fusionSplitPriorZDominantTieBreakMaxLateralRadiusScale = node["fusionSplitPriorZDominantTieBreakMaxLateralRadiusScale"].as<float>();
        if (node["fusionSplitPriorDynamicOverlapEnabled"]) fusionSplitPriorDynamicOverlapEnabled = node["fusionSplitPriorDynamicOverlapEnabled"].as<bool>();
        if (node["fusionSplitPriorLocalDensityRadiusScale"]) fusionSplitPriorLocalDensityRadiusScale = node["fusionSplitPriorLocalDensityRadiusScale"].as<float>();
        if (node["fusionSplitPriorLocalDensityOverlapBonus"]) fusionSplitPriorLocalDensityOverlapBonus = node["fusionSplitPriorLocalDensityOverlapBonus"].as<float>();
        if (node["fusionSplitPriorMaxDynamicDaughterOverlapFraction"]) fusionSplitPriorMaxDynamicDaughterOverlapFraction = node["fusionSplitPriorMaxDynamicDaughterOverlapFraction"].as<float>();
        if (node["fusionDensityMetricsEnabled"]) fusionDensityMetricsEnabled = node["fusionDensityMetricsEnabled"].as<bool>();
        if (node["fusionDensityAdaptiveGateEnabled"]) fusionDensityAdaptiveGateEnabled = node["fusionDensityAdaptiveGateEnabled"].as<bool>();
        if (node["fusionBrightnessAdaptiveGateEnabled"]) fusionBrightnessAdaptiveGateEnabled = node["fusionBrightnessAdaptiveGateEnabled"].as<bool>();
        if (node["fusionDensityMetricsRadiusScale"]) fusionDensityMetricsRadiusScale = node["fusionDensityMetricsRadiusScale"].as<float>();
        if (node["fusionDensityMetricsK"]) fusionDensityMetricsK = node["fusionDensityMetricsK"].as<int>();
        if (node["fusionBrightnessMetricsRadiusScale"]) fusionBrightnessMetricsRadiusScale = node["fusionBrightnessMetricsRadiusScale"].as<float>();
        if (node["fusionBrightnessMetricsShellScale"]) fusionBrightnessMetricsShellScale = node["fusionBrightnessMetricsShellScale"].as<float>();
        if (node["fusionSplitPriorSkipExistingCellBuriedCheck"]) fusionSplitPriorSkipExistingCellBuriedCheck = node["fusionSplitPriorSkipExistingCellBuriedCheck"].as<bool>();
        if (node["fusionSplitPriorSkipNeighborBridgeCheck"]) fusionSplitPriorSkipNeighborBridgeCheck = node["fusionSplitPriorSkipNeighborBridgeCheck"].as<bool>();
        if (node["fusionSplitPriorBurnInIterations"]) fusionSplitPriorBurnInIterations = node["fusionSplitPriorBurnInIterations"].as<int>();
        if (node["fusionSplitPriorRefineIterations"]) fusionSplitPriorRefineIterations = node["fusionSplitPriorRefineIterations"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackEnabled"]) fusionSplitPriorPrepassFallbackEnabled = node["fusionSplitPriorPrepassFallbackEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackMaxPriors"]) fusionSplitPriorPrepassFallbackMaxPriors = node["fusionSplitPriorPrepassFallbackMaxPriors"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackMinKeptPixels"]) fusionSplitPriorPrepassFallbackMinKeptPixels = node["fusionSplitPriorPrepassFallbackMinKeptPixels"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackLowKeptRescueEnabled"]) fusionSplitPriorPrepassFallbackLowKeptRescueEnabled = node["fusionSplitPriorPrepassFallbackLowKeptRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackLowKeptRescueMinKeptPixels"]) fusionSplitPriorPrepassFallbackLowKeptRescueMinKeptPixels = node["fusionSplitPriorPrepassFallbackLowKeptRescueMinKeptPixels"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackLowKeptRescueMinShape"]) fusionSplitPriorPrepassFallbackLowKeptRescueMinShape = node["fusionSplitPriorPrepassFallbackLowKeptRescueMinShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLowKeptRescueMaxScore"]) fusionSplitPriorPrepassFallbackLowKeptRescueMaxScore = node["fusionSplitPriorPrepassFallbackLowKeptRescueMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackLowKeptRescueBypassShapeGateEnabled"]) fusionSplitPriorPrepassFallbackLowKeptRescueBypassShapeGateEnabled = node["fusionSplitPriorPrepassFallbackLowKeptRescueBypassShapeGateEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackMinShape"]) fusionSplitPriorPrepassFallbackMinShape = node["fusionSplitPriorPrepassFallbackMinShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackMinSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackMinSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackMaxSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackMaxSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackParentClaimMargin"]) fusionSplitPriorPrepassFallbackParentClaimMargin = node["fusionSplitPriorPrepassFallbackParentClaimMargin"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackMaxScore"]) fusionSplitPriorPrepassFallbackMaxScore = node["fusionSplitPriorPrepassFallbackMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackRejectBadLumenParent"]) fusionSplitPriorPrepassFallbackRejectBadLumenParent = node["fusionSplitPriorPrepassFallbackRejectBadLumenParent"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackRejectCollapsedCenterParent"]) fusionSplitPriorPrepassFallbackRejectCollapsedCenterParent = node["fusionSplitPriorPrepassFallbackRejectCollapsedCenterParent"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackBadLumenMaxScore"]) fusionSplitPriorPrepassFallbackBadLumenMaxScore = node["fusionSplitPriorPrepassFallbackBadLumenMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackBadLumenMaxNeighborClaimPenalty"]) fusionSplitPriorPrepassFallbackBadLumenMaxNeighborClaimPenalty = node["fusionSplitPriorPrepassFallbackBadLumenMaxNeighborClaimPenalty"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueEnabled"]) fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueEnabled = node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueEnabled"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinKeptPixels"]) fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinKeptPixels = node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinKeptPixels"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinShape"]) fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinShape = node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinShape"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMaxScore"]) fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMaxScore = node["fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackMinParentAgeFrames"]) fusionSplitPriorPrepassFallbackMinParentAgeFrames = node["fusionSplitPriorPrepassFallbackMinParentAgeFrames"].as<int>();
        if (node["fusionSplitPriorPrepassFallbackUseSnapshotSeedOnLargeDrift"]) fusionSplitPriorPrepassFallbackUseSnapshotSeedOnLargeDrift = node["fusionSplitPriorPrepassFallbackUseSnapshotSeedOnLargeDrift"].as<bool>();
        if (node["fusionSplitPriorPrepassFallbackSeedMaxShift"]) fusionSplitPriorPrepassFallbackSeedMaxShift = node["fusionSplitPriorPrepassFallbackSeedMaxShift"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackSeedMinSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackSeedMinSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackSeedMinSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackSeedMaxSeparationRadiusScale"]) fusionSplitPriorPrepassFallbackSeedMaxSeparationRadiusScale = node["fusionSplitPriorPrepassFallbackSeedMaxSeparationRadiusScale"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackSeedMaxScore"]) fusionSplitPriorPrepassFallbackSeedMaxScore = node["fusionSplitPriorPrepassFallbackSeedMaxScore"].as<float>();
        if (node["fusionSplitPriorPrepassFallbackSeedMinShape"]) fusionSplitPriorPrepassFallbackSeedMinShape = node["fusionSplitPriorPrepassFallbackSeedMinShape"].as<float>();
        if (node["fusionSplitPriorSnapshotSeedMaxRefitDrift"]) fusionSplitPriorSnapshotSeedMaxRefitDrift = node["fusionSplitPriorSnapshotSeedMaxRefitDrift"].as<float>();
        if (node["fusionSplitPriorSnapshotSeedEarlyRefitWaiverEnabled"]) fusionSplitPriorSnapshotSeedEarlyRefitWaiverEnabled = node["fusionSplitPriorSnapshotSeedEarlyRefitWaiverEnabled"].as<bool>();
        if (node["fusionSplitPriorSnapshotSeedEarlyRefitMaxDrift"]) fusionSplitPriorSnapshotSeedEarlyRefitMaxDrift = node["fusionSplitPriorSnapshotSeedEarlyRefitMaxDrift"].as<float>();
        if (node["fusionSplitPriorSnapshotSeedEarlyRefitMinParentShape"]) fusionSplitPriorSnapshotSeedEarlyRefitMinParentShape = node["fusionSplitPriorSnapshotSeedEarlyRefitMinParentShape"].as<float>();
        if (node["fusionSplitPriorSnapshotSeedEarlyRefitMinFinalAxisScale"]) fusionSplitPriorSnapshotSeedEarlyRefitMinFinalAxisScale = node["fusionSplitPriorSnapshotSeedEarlyRefitMinFinalAxisScale"].as<float>();
        if (node["fusionSplitPriorSnapshotSeedEarlyRefitMinTotalGainFraction"]) fusionSplitPriorSnapshotSeedEarlyRefitMinTotalGainFraction = node["fusionSplitPriorSnapshotSeedEarlyRefitMinTotalGainFraction"].as<float>();
        if (node["fusionPerturbVisitEachCellOnceEnabled"]) fusionPerturbVisitEachCellOnceEnabled = node["fusionPerturbVisitEachCellOnceEnabled"].as<bool>();
        if (node["fusionReducePostSplitPerturbEnabled"]) fusionReducePostSplitPerturbEnabled = node["fusionReducePostSplitPerturbEnabled"].as<bool>();
        if (node["fusionPostSplitPerturbItersPerCell"]) fusionPostSplitPerturbItersPerCell = node["fusionPostSplitPerturbItersPerCell"].as<int>();
        if (node["maxCandidateMeanVoxelCount"]) maxCandidateMeanVoxelCount = node["maxCandidateMeanVoxelCount"].as<float>();
        if (node["candidateCellCountWeight"]) candidateCellCountWeight = node["candidateCellCountWeight"].as<float>();
        if (node["candidateMeanVoxelPenaltyWeight"]) candidateMeanVoxelPenaltyWeight = node["candidateMeanVoxelPenaltyWeight"].as<float>();
        if (node["candidateNearPairPenaltyWeight"]) candidateNearPairPenaltyWeight = node["candidateNearPairPenaltyWeight"].as<float>();
        if (node["candidatePercentilePreferenceWeight"]) candidatePercentilePreferenceWeight = node["candidatePercentilePreferenceWeight"].as<float>();
        if (node["candidateOvergrowthAlwaysBelowFirstCount"]) candidateOvergrowthAlwaysBelowFirstCount = node["candidateOvergrowthAlwaysBelowFirstCount"].as<int>();
        if (node["candidateOvergrowthMinFirstCount"]) candidateOvergrowthMinFirstCount = node["candidateOvergrowthMinFirstCount"].as<int>();
        if (node["maxCandidateCountGrowthFromFirst"]) maxCandidateCountGrowthFromFirst = node["maxCandidateCountGrowthFromFirst"].as<float>();
        if (node["candidateOvergrowthPenaltyWeight"]) candidateOvergrowthPenaltyWeight = node["candidateOvergrowthPenaltyWeight"].as<float>();
    }

    void printConfig() const {
        std::cout << "CellLumen Config\n";
        std::cout << "enabled: " << enabled << '\n';
        std::cout << "legacyDatasetPathInferenceDisabled: " << legacyDatasetPathInferenceDisabled << '\n';
        std::cout << "minComponentVoxels: " << minComponentVoxels << '\n';
        std::cout << "minHighSeedVoxels: " << minHighSeedVoxels << '\n';
        std::cout << "seedMergeDistance: " << seedMergeDistance << '\n';
        std::cout << "adaptiveSeedMergeEnabled: " << adaptiveSeedMergeEnabled << '\n';
        std::cout << "seedMergeUseScaledZ: " << seedMergeUseScaledZ << '\n';
        std::cout << "seedSplitSeparation: " << seedSplitSeparation << '\n';
        std::cout << "seededSplitUseScaled3DSeparation: " << seededSplitUseScaled3DSeparation << '\n';
        std::cout << "seededSplitMinScaled3DSeparation: " << seededSplitMinScaled3DSeparation << '\n';
        std::cout << "seededSplitMinScaledZSeparation: " << seededSplitMinScaledZSeparation << '\n';
        std::cout << "seededWatershedLowRescueMinBaseCells: " << seededWatershedLowRescueMinBaseCells << '\n';
        std::cout << "seededWatershedLowRescueMaxBaseCells: " << seededWatershedLowRescueMaxBaseCells << '\n';
        std::cout << "seededWatershedLowRescueRefinePeakPairPreserveEnabled: " << seededWatershedLowRescueRefinePeakPairPreserveEnabled << '\n';
        std::cout << "seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled: " << seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled << '\n';
        std::cout << "seededWatershedLowRescueRefinePeakPairPreserveMaxAdded: " << seededWatershedLowRescueRefinePeakPairPreserveMaxAdded << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowEnabled: " << seededWatershedLowRescueClosePeakOverflowEnabled << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio: " << seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowMaxAdded: " << seededWatershedLowRescueClosePeakOverflowMaxAdded << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowMinDistance: " << seededWatershedLowRescueClosePeakOverflowMinDistance << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowMaxDistance: " << seededWatershedLowRescueClosePeakOverflowMaxDistance << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled: " << seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowMaxValleyRatio: " << seededWatershedLowRescueClosePeakOverflowMaxValleyRatio << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowMinValleyDrop: " << seededWatershedLowRescueClosePeakOverflowMinValleyDrop << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled: " << seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDensityRatioLow: " << seededWatershedLowRescueClosePeakOverflowDensityRatioLow << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDensityRatioHigh: " << seededWatershedLowRescueClosePeakOverflowDensityRatioHigh << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDenseMinDistance: " << seededWatershedLowRescueClosePeakOverflowDenseMinDistance << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDenseMaxDistance: " << seededWatershedLowRescueClosePeakOverflowDenseMaxDistance << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio: " << seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio << '\n';
        std::cout << "seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop: " << seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop << '\n';
        std::cout << "seededWatershedLowRescueClosePeakAnchorEnabled: " << seededWatershedLowRescueClosePeakAnchorEnabled << '\n';
        std::cout << "seededWatershedLowRescueValleySheetAuditEnabled: " << seededWatershedLowRescueValleySheetAuditEnabled << '\n';
        std::cout << "seededWatershedLowRescueValleySheetCrossRadius: " << seededWatershedLowRescueValleySheetCrossRadius << '\n';
        std::cout << "seededWatershedLowRescueValleySheetDarkRiseFraction: " << seededWatershedLowRescueValleySheetDarkRiseFraction << '\n';
        std::cout << "seededWatershedLowRescueValleySheetGridHalfSize: " << seededWatershedLowRescueValleySheetGridHalfSize << '\n';
        std::cout << "finalFinePeakRescueEnabled: " << finalFinePeakRescueEnabled << '\n';
        std::cout << "finalFinePeakRescueDiagnosticOnly: " << finalFinePeakRescueDiagnosticOnly << '\n';
        std::cout << "finalFinePeakRescueSignalSigma: " << finalFinePeakRescueSignalSigma << '\n';
        std::cout << "finalFinePeakRescueBackgroundSigma: " << finalFinePeakRescueBackgroundSigma << '\n';
        std::cout << "finalFinePeakRescuePeakPercentile: " << finalFinePeakRescuePeakPercentile << '\n';
        std::cout << "finalFinePeakRescueMinCenterDistance: " << finalFinePeakRescueMinCenterDistance << '\n';
        std::cout << "finalFinePeakRescueNmsDistance: " << finalFinePeakRescueNmsDistance << '\n';
        std::cout << "finalFinePeakRescueMaxCandidatesLogged: " << finalFinePeakRescueMaxCandidatesLogged << '\n';
        std::cout << "finalFinePeakRescueMinContrastThresholdRatio: " << finalFinePeakRescueMinContrastThresholdRatio << '\n';
        std::cout << "finalFinePeakRescueMinRawSnr: " << finalFinePeakRescueMinRawSnr << '\n';
        std::cout << "finalFinePeakRescueSupportNoiseMultiplier: " << finalFinePeakRescueSupportNoiseMultiplier << '\n';
        std::cout << "finalFinePeakRescueShellInnerRadius: " << finalFinePeakRescueShellInnerRadius << '\n';
        std::cout << "finalFinePeakRescueShellOuterRadius: " << finalFinePeakRescueShellOuterRadius << '\n';
        std::cout << "finalFinePeakRescueApertureRadiusXy: " << finalFinePeakRescueApertureRadiusXy << '\n';
        std::cout << "finalFinePeakRescueApertureRadiusZ: " << finalFinePeakRescueApertureRadiusZ << '\n';
        std::cout << "finalFinePeakRescueMinSupportVoxels: " << finalFinePeakRescueMinSupportVoxels << '\n';
        std::cout << "finalFinePeakRescueMaxSupportVoxels: " << finalFinePeakRescueMaxSupportVoxels << '\n';
        std::cout << "finalFinePeakRescueMinPhysicalSpan: " << finalFinePeakRescueMinPhysicalSpan << '\n';
        std::cout << "finalFinePeakRescueRejectBoundarySupport: " << finalFinePeakRescueRejectBoundarySupport << '\n';
        std::cout << "finalFinePeakRescueMaxAdded: " << finalFinePeakRescueMaxAdded << '\n';
        std::cout << "finalMultiscaleCandidateRescueEnabled: " << finalMultiscaleCandidateRescueEnabled << '\n';
        std::cout << "finalMultiscaleCandidateRescueRequireCropContext: " << finalMultiscaleCandidateRescueRequireCropContext << '\n';
        std::cout << "finalMultiscaleCandidateRescueMaxAdded: " << finalMultiscaleCandidateRescueMaxAdded << '\n';
        std::cout << "finalMultiscaleCandidateRescueMaxExistingDistance: " << finalMultiscaleCandidateRescueMaxExistingDistance << '\n';
        std::cout << "finalMultiscaleCandidateRescueUseSeedCenter: " << finalMultiscaleCandidateRescueUseSeedCenter << '\n';
        std::cout << "finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled: " << finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled << '\n';
        std::cout << "finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady: " << finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady << '\n';
        std::cout << "finalMultiscaleCandidateRescueMaxAddedPerOwner: " << finalMultiscaleCandidateRescueMaxAddedPerOwner << '\n';
        std::cout << "finalTemporalMedianPeakRescueEnabled: " << finalTemporalMedianPeakRescueEnabled << '\n';
        std::cout << "finalTemporalMedianPeakRescueHalfWindow: " << finalTemporalMedianPeakRescueHalfWindow << '\n';
        std::cout << "finalTemporalMedianPeakRescueMinFrames: " << finalTemporalMedianPeakRescueMinFrames << '\n';
        std::cout << "finalTemporalMedianPeakRescueNormalizeLowPercentile: " << finalTemporalMedianPeakRescueNormalizeLowPercentile << '\n';
        std::cout << "finalTemporalMedianPeakRescueNormalizeHighPercentile: " << finalTemporalMedianPeakRescueNormalizeHighPercentile << '\n';
        std::cout << "finalTemporalMedianPeakRescueSignalSigmaXy: " << finalTemporalMedianPeakRescueSignalSigmaXy << '\n';
        std::cout << "finalTemporalMedianPeakRescueSignalSigmaZ: " << finalTemporalMedianPeakRescueSignalSigmaZ << '\n';
        std::cout << "finalTemporalMedianPeakRescueBackgroundSigmaXy: " << finalTemporalMedianPeakRescueBackgroundSigmaXy << '\n';
        std::cout << "finalTemporalMedianPeakRescueBackgroundSigmaZ: " << finalTemporalMedianPeakRescueBackgroundSigmaZ << '\n';
        std::cout << "finalTemporalMedianPeakRescueLocalMaxRadiusXy: " << finalTemporalMedianPeakRescueLocalMaxRadiusXy << '\n';
        std::cout << "finalTemporalMedianPeakRescueLocalMaxRadiusZ: " << finalTemporalMedianPeakRescueLocalMaxRadiusZ << '\n';
        std::cout << "finalTemporalMedianPeakRescueBoundaryMargin: " << finalTemporalMedianPeakRescueBoundaryMargin << '\n';
        std::cout << "finalTemporalMedianPeakRescueMinExistingDistance: " << finalTemporalMedianPeakRescueMinExistingDistance << '\n';
        std::cout << "finalTemporalMedianPeakRescueMaxAdded: " << finalTemporalMedianPeakRescueMaxAdded << '\n';
        std::cout << "finalTemporalMedianPeakRescueCoarseSignalSigmaXy: " << finalTemporalMedianPeakRescueCoarseSignalSigmaXy << '\n';
        std::cout << "finalTemporalMedianPeakRescueCoarseSignalSigmaZ: " << finalTemporalMedianPeakRescueCoarseSignalSigmaZ << '\n';
        std::cout << "finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy: " << finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy << '\n';
        std::cout << "finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ: " << finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ << '\n';
        std::cout << "finalTemporalMedianPeakRescueCoarseMaxAdded: " << finalTemporalMedianPeakRescueCoarseMaxAdded << '\n';
        std::cout << "finalTemporalMedianPeakRescueFallbackRadius: " << finalTemporalMedianPeakRescueFallbackRadius << '\n';
        std::cout << "finalTemporalMedianPeakRescueEvidenceFilterEnabled: " << finalTemporalMedianPeakRescueEvidenceFilterEnabled << '\n';
        std::cout << "finalTemporalMedianPeakRescueCrossScaleMaxDistance: " << finalTemporalMedianPeakRescueCrossScaleMaxDistance << '\n';
        std::cout << "finalTemporalMedianPeakRescueTemporalRankFraction: " << finalTemporalMedianPeakRescueTemporalRankFraction << '\n';
        std::cout << "finalTemporalMedianPeakRescueMinPersistentFrameFraction: " << finalTemporalMedianPeakRescueMinPersistentFrameFraction << '\n';
        std::cout << "finalTemporalMedianPeakRescueExistingOwnershipDistance: " << finalTemporalMedianPeakRescueExistingOwnershipDistance << '\n';
        std::cout << "finalTemporalMedianPeakRescueCandidateCompetitionDistance: " << finalTemporalMedianPeakRescueCandidateCompetitionDistance << '\n';
        std::cout << "finalTemporalMedianPeakRescueSupportThresholdFraction: " << finalTemporalMedianPeakRescueSupportThresholdFraction << '\n';
        std::cout << "finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier: " << finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier << '\n';
        std::cout << "finalTemporalMedianPeakRescueAdaptiveScoreMinPool: " << finalTemporalMedianPeakRescueAdaptiveScoreMinPool << '\n';
        std::cout << "finalTemporalMedianPeakRescueAuditCandidateLedger: " << finalTemporalMedianPeakRescueAuditCandidateLedger << '\n';
        std::cout << "finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius: " << finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius << '\n';
        std::cout << "finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction: " << finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction << '\n';
        std::cout << "finalTemporalMedianPeakRescueSupportMassRelocalization: " << finalTemporalMedianPeakRescueSupportMassRelocalization << '\n';
        std::cout << "finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier: " << finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier << '\n';
        std::cout << "finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier: " << finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier << '\n';
        std::cout << "finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier: " << finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier << '\n';
        std::cout << "finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier: " << finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier << '\n';
        std::cout << "finalTemporalMedianPeakRescueMinSupportSpanQuantile: " << finalTemporalMedianPeakRescueMinSupportSpanQuantile << '\n';
        std::cout << "finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled: " << finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled << '\n';
        std::cout << "finalTemporalMedianPeakRescueOwnedZCorrectionEnabled: " << finalTemporalMedianPeakRescueOwnedZCorrectionEnabled << '\n';
        std::cout << "dedupDistance: " << dedupDistance << '\n';
        std::cout << "dedupRadiusScale: " << dedupRadiusScale << '\n';
        std::cout << "adaptiveDedupEnabled: " << adaptiveDedupEnabled << '\n';
        std::cout << "fragmentMergeEnabled: " << fragmentMergeEnabled << '\n';
        std::cout << "fragmentMergeMaxInputCells: " << fragmentMergeMaxInputCells << '\n';
        std::cout << "fragmentMergeSparseMinDistance: " << fragmentMergeSparseMinDistance << '\n';
        std::cout << "fragmentMergeSparseMajorScale: " << fragmentMergeSparseMajorScale << '\n';
        std::cout << "fragmentMergeModerateMinDistance: " << fragmentMergeModerateMinDistance << '\n';
        std::cout << "fragmentMergeModerateMajorScale: " << fragmentMergeModerateMajorScale << '\n';
        std::cout << "finalLocalRefineZBlend: " << finalLocalRefineZBlend << '\n';
        std::cout << "finalZColumnRefinePositiveOnly: " << finalZColumnRefinePositiveOnly << '\n';
        std::cout << "finalZColumnRefineLocalLobeEnabled: " << finalZColumnRefineLocalLobeEnabled << '\n';
        std::cout << "finalZColumnRefineSpatialOwnershipEnabled: " << finalZColumnRefineSpatialOwnershipEnabled << '\n';
        std::cout << "finalZColumnRefineNeighborAdaptiveRadiusEnabled: " << finalZColumnRefineNeighborAdaptiveRadiusEnabled << '\n';
        std::cout << "finalZColumnRefineNeighborAdaptiveRadiusXY: " << finalZColumnRefineNeighborAdaptiveRadiusXY << '\n';
        std::cout << "finalZColumnRefineNeighborAdaptiveRadiusScale: " << finalZColumnRefineNeighborAdaptiveRadiusScale << '\n';
        std::cout << "finalZColumnRefineNeighborAdaptiveHalfWindowScale: " << finalZColumnRefineNeighborAdaptiveHalfWindowScale << '\n';
        std::cout << "finalZColumnRefineNeighborMaxXYDistance: " << finalZColumnRefineNeighborMaxXYDistance << '\n';
        std::cout << "finalZColumnRefineNeighborMinXYRadiusRatio: " << finalZColumnRefineNeighborMinXYRadiusRatio << '\n';
        std::cout << "finalZColumnRefineNeighborMaxXYRadiusRatio: " << finalZColumnRefineNeighborMaxXYRadiusRatio << '\n';
        std::cout << "finalZColumnRefineNeighborMinZSeparationScaled: " << finalZColumnRefineNeighborMinZSeparationScaled << '\n';
        std::cout << "finalZColumnRefineNeighborMaxZSeparationScaled: " << finalZColumnRefineNeighborMaxZSeparationScaled << '\n';
        std::cout << "finalZColumnRefineMinCells: " << finalZColumnRefineMinCells << '\n';
        std::cout << "finalZColumnRefineMaxCells: " << finalZColumnRefineMaxCells << '\n';
        std::cout << "finalZColumnRefineBeforeCollapseEnabled: " << finalZColumnRefineBeforeCollapseEnabled << '\n';
        std::cout << "finalPostCollapseZColumnRefineEnabled: " << finalPostCollapseZColumnRefineEnabled << '\n';
        std::cout << "finalZPeakSplitEnabled: " << finalZPeakSplitEnabled << '\n';
        std::cout << "finalZPeakSplitMinCells: " << finalZPeakSplitMinCells << '\n';
        std::cout << "finalZPeakSplitMaxCells: " << finalZPeakSplitMaxCells << '\n';
        std::cout << "finalZPeakSplitMaxAdded: " << finalZPeakSplitMaxAdded << '\n';
        std::cout << "finalZPeakSplitAddOnlyEnabled: " << finalZPeakSplitAddOnlyEnabled << '\n';
        std::cout << "finalZPeakSplitAddOnlyBestChildOnly: " << finalZPeakSplitAddOnlyBestChildOnly << '\n';
        std::cout << "finalZPeakSplitMinMajorRadius: " << finalZPeakSplitMinMajorRadius << '\n';
        std::cout << "finalZPeakSplitRadiusXY: " << finalZPeakSplitRadiusXY << '\n';
        std::cout << "finalZPeakSplitQuantile: " << finalZPeakSplitQuantile << '\n';
        std::cout << "finalZPeakSplitMinPeakScoreFraction: " << finalZPeakSplitMinPeakScoreFraction << '\n';
        std::cout << "finalZPeakSplitMaxParentTop10MinusShell: " << finalZPeakSplitMaxParentTop10MinusShell << '\n';
        std::cout << "finalZPeakSplitLocal3DFallbackEnabled: " << finalZPeakSplitLocal3DFallbackEnabled << '\n';
        std::cout << "finalZPeakSplitPreferLocal3D: " << finalZPeakSplitPreferLocal3D << '\n';
        std::cout << "finalZPeakSplitLocal3DCentroidRadiusXY: " << finalZPeakSplitLocal3DCentroidRadiusXY << '\n';
        std::cout << "finalZPeakSplitLocal3DCentroidHalfWindowScaled: " << finalZPeakSplitLocal3DCentroidHalfWindowScaled << '\n';
        std::cout << "finalZPeakSplitMinSeparationScaled: " << finalZPeakSplitMinSeparationScaled << '\n';
        std::cout << "finalZPeakSplitMaxSeparationScaled: " << finalZPeakSplitMaxSeparationScaled << '\n';
        std::cout << "finalZPeakSplitMaxCenterShiftXY: " << finalZPeakSplitMaxCenterShiftXY << '\n';
        std::cout << "finalZPeakSplitRadiusScale: " << finalZPeakSplitRadiusScale << '\n';
        std::cout << "finalZPeakSplitPrioritizeCandidates: " << finalZPeakSplitPrioritizeCandidates << '\n';
        std::cout << "finalZPeakSplitPriorityMinPeakShiftScaled: " << finalZPeakSplitPriorityMinPeakShiftScaled << '\n';
        std::cout << "finalZPeakSplitPriorityScoreWeight: " << finalZPeakSplitPriorityScoreWeight << '\n';
        std::cout << "finalZPeakSplitContrastNeighborPriorityEnabled: " << finalZPeakSplitContrastNeighborPriorityEnabled << '\n';
        std::cout << "finalZPeakSplitContrastNeighborRequired: " << finalZPeakSplitContrastNeighborRequired << '\n';
        std::cout << "finalZPeakSplitContrastNeighborHighRatio: " << finalZPeakSplitContrastNeighborHighRatio << '\n';
        std::cout << "finalZPeakSplitContrastNeighborMaxDistance: " << finalZPeakSplitContrastNeighborMaxDistance << '\n';
        std::cout << "finalZPeakSplitContrastNeighborMinPeakDistance: " << finalZPeakSplitContrastNeighborMinPeakDistance << '\n';
        std::cout << "finalZPeakSplitContrastNeighborPriorityBoost: " << finalZPeakSplitContrastNeighborPriorityBoost << '\n';
        std::cout << "finalZPeakSplitBeforeCollapseEnabled: " << finalZPeakSplitBeforeCollapseEnabled << '\n';
        std::cout << "finalPostCollapseZPeakSplitEnabled: " << finalPostCollapseZPeakSplitEnabled << '\n';
        std::cout << "finalZProfileRescueAddEnabled: " << finalZProfileRescueAddEnabled << '\n';
        std::cout << "finalZProfileRescueMaxAdded: " << finalZProfileRescueMaxAdded << '\n';
        std::cout << "finalZProfileRescueBoostMinCells: " << finalZProfileRescueBoostMinCells << '\n';
        std::cout << "finalZProfileRescueBoostMaxCells: " << finalZProfileRescueBoostMaxCells << '\n';
        std::cout << "finalZProfileRescueBoostMaxAdded: " << finalZProfileRescueBoostMaxAdded << '\n';
        std::cout << "finalZProfileRescueEvidenceBoostEnabled: " << finalZProfileRescueEvidenceBoostEnabled << '\n';
        std::cout << "finalZProfileRescueEvidenceBoostMaxAdded: " << finalZProfileRescueEvidenceBoostMaxAdded << '\n';
        std::cout << "finalZProfileRescueEvidenceBoostMinPriorityRatio: " << finalZProfileRescueEvidenceBoostMinPriorityRatio << '\n';
        std::cout << "finalZProfileRescueMinShiftScaled: " << finalZProfileRescueMinShiftScaled << '\n';
        std::cout << "finalZProfileRescueMaxShiftScaled: " << finalZProfileRescueMaxShiftScaled << '\n';
        std::cout << "finalZProfileRescueShiftPriorityWeight: " << finalZProfileRescueShiftPriorityWeight << '\n';
        std::cout << "finalZProfileRescuePeakPairEvidenceEnabled: " << finalZProfileRescuePeakPairEvidenceEnabled << '\n';
        std::cout << "finalZProfileRescuePeakPairMinSliceSeparation: " << finalZProfileRescuePeakPairMinSliceSeparation << '\n';
        std::cout << "finalZProfileRescuePeakPairParentMaxOffsetSlices: " << finalZProfileRescuePeakPairParentMaxOffsetSlices << '\n';
        std::cout << "finalZProfileRescuePeakPairMinPeakBalance: " << finalZProfileRescuePeakPairMinPeakBalance << '\n';
        std::cout << "finalZProfileRescuePeakPairMinValleyProminence: " << finalZProfileRescuePeakPairMinValleyProminence << '\n';
        std::cout << "finalZProfileRescuePeakPairRefineXyEnabled: " << finalZProfileRescuePeakPairRefineXyEnabled << '\n';
        std::cout << "finalZProfileRescuePeakPairRefineXyRadius: " << finalZProfileRescuePeakPairRefineXyRadius << '\n';
        std::cout << "finalZProfileRescuePeakPairRefineXyUseSignalTailRadius: " << finalZProfileRescuePeakPairRefineXyUseSignalTailRadius << '\n';
        std::cout << "finalZProfileRescuePeakPairReanchorParentEnabled: " << finalZProfileRescuePeakPairReanchorParentEnabled << '\n';
        std::cout << "finalZProfileRescuePeakPairAddParentCopyEnabled: " << finalZProfileRescuePeakPairAddParentCopyEnabled << '\n';
        std::cout << "finalBrightPairMidpointRescueEnabled: " << finalBrightPairMidpointRescueEnabled << '\n';
        std::cout << "finalBrightPairMidpointRescueMinCells: " << finalBrightPairMidpointRescueMinCells << '\n';
        std::cout << "finalBrightPairMidpointRescueMaxCells: " << finalBrightPairMidpointRescueMaxCells << '\n';
        std::cout << "finalBrightPairMidpointRescueMaxAdded: " << finalBrightPairMidpointRescueMaxAdded << '\n';
        std::cout << "finalBrightPairMidpointRescueMinDistance: " << finalBrightPairMidpointRescueMinDistance << '\n';
        std::cout << "finalBrightPairMidpointRescueMaxDistance: " << finalBrightPairMidpointRescueMaxDistance << '\n';
        std::cout << "finalBrightPairMidpointRescueMinTop10MinusShell: " << finalBrightPairMidpointRescueMinTop10MinusShell << '\n';
        std::cout << "finalBrightPairMidpointRescueMinExistingDistance: " << finalBrightPairMidpointRescueMinExistingDistance << '\n';
        std::cout << "finalBrightPairMidpointRescueSortByExistingDistance: " << finalBrightPairMidpointRescueSortByExistingDistance << '\n';
        std::cout << "finalClusterCentroidRecallRescueEnabled: " << finalClusterCentroidRecallRescueEnabled << '\n';
        std::cout << "finalClusterCentroidRecallRescueMinCells: " << finalClusterCentroidRecallRescueMinCells << '\n';
        std::cout << "finalClusterCentroidRecallRescueMaxCells: " << finalClusterCentroidRecallRescueMaxCells << '\n';
        std::cout << "finalClusterCentroidRecallRescueMaxAdded: " << finalClusterCentroidRecallRescueMaxAdded << '\n';
        std::cout << "finalClusterCentroidRecallRescueMinClusterSize: " << finalClusterCentroidRecallRescueMinClusterSize << '\n';
        std::cout << "finalClusterCentroidRecallRescueClusterDistance: " << finalClusterCentroidRecallRescueClusterDistance << '\n';
        std::cout << "finalClusterCentroidRecallRescueMinAddedDistance: " << finalClusterCentroidRecallRescueMinAddedDistance << '\n';
        std::cout << "finalClusterCentroidRecallRescueMinTop10MinusShell: " << finalClusterCentroidRecallRescueMinTop10MinusShell << '\n';
        std::cout << "finalClusterCentroidRecallRescueRadiusScale: " << finalClusterCentroidRecallRescueRadiusScale << '\n';
        std::cout << "finalClusterCentroidCollapseEnabled: " << finalClusterCentroidCollapseEnabled << '\n';
        std::cout << "finalClusterCentroidCollapseMinCells: " << finalClusterCentroidCollapseMinCells << '\n';
        std::cout << "finalClusterCentroidCollapseMaxCells: " << finalClusterCentroidCollapseMaxCells << '\n';
        std::cout << "finalClusterCentroidCollapseMinClusterSize: " << finalClusterCentroidCollapseMinClusterSize << '\n';
        std::cout << "finalClusterCentroidCollapseLinkDistance: " << finalClusterCentroidCollapseLinkDistance << '\n';
        std::cout << "finalClusterCentroidCollapseRadiusScale: " << finalClusterCentroidCollapseRadiusScale << '\n';
        std::cout << "finalClusterCentroidCollapseUseSignalWeights: " << finalClusterCentroidCollapseUseSignalWeights << '\n';
        std::cout << "finalMergeDistinctPeakGuardEnabled: " << finalMergeDistinctPeakGuardEnabled << '\n';
        std::cout << "finalClusterCollapseDistinctPeakGuardEnabled: " << finalClusterCollapseDistinctPeakGuardEnabled << '\n';
        std::cout << "finalClusterCollapseShallowPeakGuardEnabled: " << finalClusterCollapseShallowPeakGuardEnabled << '\n';
        std::cout << "finalClusterCollapseShallowPeakMinCenterDistance: " << finalClusterCollapseShallowPeakMinCenterDistance << '\n';
        std::cout << "finalClusterCollapseShallowPeakMinPeakSeparation: " << finalClusterCollapseShallowPeakMinPeakSeparation << '\n';
        std::cout << "finalMergeDistinctPeakUnclippedContrastEnabled: " << finalMergeDistinctPeakUnclippedContrastEnabled << '\n';
        std::cout << "finalMergeDistinctPeakSignalSigma: " << finalMergeDistinctPeakSignalSigma << '\n';
        std::cout << "finalMergeDistinctPeakBackgroundSigma: " << finalMergeDistinctPeakBackgroundSigma << '\n';
        std::cout << "finalMergeDistinctPeakSearchRadiusXY: " << finalMergeDistinctPeakSearchRadiusXY << '\n';
        std::cout << "finalMergeDistinctPeakSearchRadiusZ: " << finalMergeDistinctPeakSearchRadiusZ << '\n';
        std::cout << "finalMergeDistinctPeakMinSeparation: " << finalMergeDistinctPeakMinSeparation << '\n';
        std::cout << "finalMergeDistinctPeakMinPeakBalance: " << finalMergeDistinctPeakMinPeakBalance << '\n';
        std::cout << "finalMergeDistinctPeakMaxValleyRatio: " << finalMergeDistinctPeakMaxValleyRatio << '\n';
        std::cout << "finalMergeDistinctPeakMinValleyDrop: " << finalMergeDistinctPeakMinValleyDrop << '\n';
        std::cout << "finalDistinctPeakReanchorEnabled: " << finalDistinctPeakReanchorEnabled << '\n';
        std::cout << "finalDistinctPeakReanchorUnclippedContrastEnabled: " << finalDistinctPeakReanchorUnclippedContrastEnabled << '\n';
        std::cout << "finalDistinctPeakReanchorMaxCandidateDistance: " << finalDistinctPeakReanchorMaxCandidateDistance << '\n';
        std::cout << "finalDistinctPeakReanchorMinPeakSeparation: " << finalDistinctPeakReanchorMinPeakSeparation << '\n';
        std::cout << "finalDistinctPeakReanchorMinSeparationGain: " << finalDistinctPeakReanchorMinSeparationGain << '\n';
        std::cout << "finalDistinctPeakReanchorMinPeakBalance: " << finalDistinctPeakReanchorMinPeakBalance << '\n';
        std::cout << "finalDistinctPeakReanchorMaxValleyRatio: " << finalDistinctPeakReanchorMaxValleyRatio << '\n';
        std::cout << "finalDistinctPeakReanchorMaxMoveScaled: " << finalDistinctPeakReanchorMaxMoveScaled << '\n';
        std::cout << "finalDistinctPeakReanchorMaxMoveRadiusScale: " << finalDistinctPeakReanchorMaxMoveRadiusScale << '\n';
        std::cout << "finalDistinctPeakReanchorMinOtherDistance: " << finalDistinctPeakReanchorMinOtherDistance << '\n';
        std::cout << "finalDistinctPeakReanchorBlend: " << finalDistinctPeakReanchorBlend << '\n';
        std::cout << "finalAdaptiveClusterDistanceEnabled: " << finalAdaptiveClusterDistanceEnabled << '\n';
        std::cout << "finalAdaptiveClusterDistanceMin: " << finalAdaptiveClusterDistanceMin << '\n';
        std::cout << "finalAdaptiveClusterDistanceMax: " << finalAdaptiveClusterDistanceMax << '\n';
        std::cout << "finalAdaptiveClusterDistanceRadiusScale: " << finalAdaptiveClusterDistanceRadiusScale << '\n';
        std::cout << "finalAdaptiveClusterDistanceNearestNeighborScale: " << finalAdaptiveClusterDistanceNearestNeighborScale << '\n';
        std::cout << "initialPriorClusterCollapseEnabled: " << initialPriorClusterCollapseEnabled << '\n';
        std::cout << "initialPriorCsvPath: " << initialPriorCsvPath << '\n';
        std::cout << "initialPriorClusterCollapseImageScaleEnabled: " << initialPriorClusterCollapseImageScaleEnabled << '\n';
        std::cout << "initialPriorClusterCollapseImageRadiusScale: " << initialPriorClusterCollapseImageRadiusScale << '\n';
        std::cout << "initialPriorClusterCollapseImageNearestNeighborScale: " << initialPriorClusterCollapseImageNearestNeighborScale << '\n';
        std::cout << "initialPriorClusterCollapseMinCells: " << initialPriorClusterCollapseMinCells << '\n';
        std::cout << "initialPriorClusterCollapseMaxCells: " << initialPriorClusterCollapseMaxCells << '\n';
        std::cout << "initialPriorClusterCollapseMinClusterSize: " << initialPriorClusterCollapseMinClusterSize << '\n';
        std::cout << "initialPriorClusterCollapseLinkScale: " << initialPriorClusterCollapseLinkScale << '\n';
        std::cout << "initialPriorClusterCollapseMinLinkDistance: " << initialPriorClusterCollapseMinLinkDistance << '\n';
        std::cout << "initialPriorClusterCollapseMaxLinkDistance: " << initialPriorClusterCollapseMaxLinkDistance << '\n';
        std::cout << "initialPriorClusterCollapseMaxGroupDiameter: " << initialPriorClusterCollapseMaxGroupDiameter << '\n';
        std::cout << "initialPriorClusterCollapseRadiusScale: " << initialPriorClusterCollapseRadiusScale << '\n';
        std::cout << "initialPriorClusterCollapseUseSignalWeights: " << initialPriorClusterCollapseUseSignalWeights << '\n';
        std::cout << "initialPriorClusterCollapseDensityShapeEnabled: " << initialPriorClusterCollapseDensityShapeEnabled << '\n';
        std::cout << "initialPriorClusterCollapseDensityCentroidEnabled: " << initialPriorClusterCollapseDensityCentroidEnabled << '\n';
        std::cout << "initialPriorClusterCollapseDensityTwoLobeGuardEnabled: " << initialPriorClusterCollapseDensityTwoLobeGuardEnabled << '\n';
        std::cout << "initialPriorClusterCollapseDensityUseFrameThreshold: " << initialPriorClusterCollapseDensityUseFrameThreshold << '\n';
        std::cout << "initialPriorClusterCollapseDensityMomentRadiiEnabled: " << initialPriorClusterCollapseDensityMomentRadiiEnabled << '\n';
        std::cout << "initialPriorClusterCollapseDensityQuantile: " << initialPriorClusterCollapseDensityQuantile << '\n';
        std::cout << "initialPriorClusterCollapseDensityFrameQuantile: " << initialPriorClusterCollapseDensityFrameQuantile << '\n';
        std::cout << "initialPriorClusterCollapseDensityPadding: " << initialPriorClusterCollapseDensityPadding << '\n';
        std::cout << "initialPriorClusterCollapseDensityMinVoxels: " << initialPriorClusterCollapseDensityMinVoxels << '\n';
        std::cout << "initialPriorClusterCollapseDensityRadiusSigmaScale: " << initialPriorClusterCollapseDensityRadiusSigmaScale << '\n';
        std::cout << "initialPriorClusterCollapseDensityTwoLobeMinDistance: " << initialPriorClusterCollapseDensityTwoLobeMinDistance << '\n';
        std::cout << "initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio: " << initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio << '\n';
        std::cout << "initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio: " << initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio << '\n';
        std::cout << "initialPriorClusterCollapseDensityTwoLobeMinDrop: " << initialPriorClusterCollapseDensityTwoLobeMinDrop << '\n';
        std::cout << "initialPriorClusterCollapseSkipAboveGroupCount: " << initialPriorClusterCollapseSkipAboveGroupCount << '\n';
        std::cout << "initialPriorClusterCollapseSkipDiameterGuardMinCells: " << initialPriorClusterCollapseSkipDiameterGuardMinCells << '\n';
        std::cout << "initialPriorClusterCollapseSkipDiameterGuardMaxCells: " << initialPriorClusterCollapseSkipDiameterGuardMaxCells << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackEnabled: " << initialPriorClusterCollapseAmbiguousAddbackEnabled << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMinCells: " << initialPriorClusterCollapseAmbiguousAddbackMinCells << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMaxCells: " << initialPriorClusterCollapseAmbiguousAddbackMaxCells << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMaxAdded: " << initialPriorClusterCollapseAmbiguousAddbackMaxAdded << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup: " << initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter: " << initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance: " << initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance << '\n';
        std::cout << "initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell: " << initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell << '\n';
        std::cout << "initialPriorClusterCollapseValleyGuardEnabled: " << initialPriorClusterCollapseValleyGuardEnabled << '\n';
        std::cout << "initialPriorClusterCollapseValleyMaxQ20Ratio: " << initialPriorClusterCollapseValleyMaxQ20Ratio << '\n';
        std::cout << "initialPriorClusterCollapseValleyMinDrop: " << initialPriorClusterCollapseValleyMinDrop << '\n';
        std::cout << "initialPriorClusterCollapseSlabValleyGuardEnabled: " << initialPriorClusterCollapseSlabValleyGuardEnabled << '\n';
        std::cout << "initialPriorClusterCollapseSlabValleyMaxRatio: " << initialPriorClusterCollapseSlabValleyMaxRatio << '\n';
        std::cout << "initialPriorClusterCollapseSlabValleyMinDrop: " << initialPriorClusterCollapseSlabValleyMinDrop << '\n';
        std::cout << "initialPriorClusterCollapseSlabValleyCrossRadius: " << initialPriorClusterCollapseSlabValleyCrossRadius << '\n';
        std::cout << "initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab: " << initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab << '\n';
        std::cout << "finalDominatedDuplicateFilterEnabled: " << finalDominatedDuplicateFilterEnabled << '\n';
        // Print every gate used by this filter so a saved run log can reproduce the exact cleanup decision.
        std::cout << "finalDominatedDuplicateFilterMinCells: " << finalDominatedDuplicateFilterMinCells << '\n';
        std::cout << "finalDominatedDuplicateFilterMaxCells: " << finalDominatedDuplicateFilterMaxCells << '\n';
        std::cout << "finalDominatedDuplicateFilterDistance: " << finalDominatedDuplicateFilterDistance << '\n';
        std::cout << "finalDominatedDuplicateFilterMinVoxelRatio: " << finalDominatedDuplicateFilterMinVoxelRatio << '\n';
        std::cout << "finalDominatedDuplicateFilterMinSignalRatio: " << finalDominatedDuplicateFilterMinSignalRatio << '\n';
        std::cout << "finalDominatedDuplicateFilterMinRadiusRatio: " << finalDominatedDuplicateFilterMinRadiusRatio << '\n';
        std::cout << "finalDominatedDuplicateFilterMaxLoserTop10MinusShell: " << finalDominatedDuplicateFilterMaxLoserTop10MinusShell << '\n';
        std::cout << "finalDominatedDuplicateFilterRequireTwoSignals: " << finalDominatedDuplicateFilterRequireTwoSignals << '\n';
        std::cout << "finalMutualEllipsoidDuplicateFilterEnabled: " << finalMutualEllipsoidDuplicateFilterEnabled << '\n';
        std::cout << "finalMutualEllipsoidDuplicateFilterMinCells: " << finalMutualEllipsoidDuplicateFilterMinCells << '\n';
        std::cout << "finalMutualEllipsoidDuplicateFilterMaxCells: " << finalMutualEllipsoidDuplicateFilterMaxCells << '\n';
        std::cout << "finalMutualEllipsoidDuplicateMaxContainment: " << finalMutualEllipsoidDuplicateMaxContainment << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDeepOverlapEnabled: " << finalMutualEllipsoidDuplicateDeepOverlapEnabled << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio: " << finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio << '\n';
        std::cout << "finalMutualEllipsoidDuplicateOutputVoxelZScale: " << finalMutualEllipsoidDuplicateOutputVoxelZScale << '\n';
        std::cout << "finalMutualEllipsoidDuplicateCompleteLinkEnabled: " << finalMutualEllipsoidDuplicateCompleteLinkEnabled << '\n';
        std::cout << "finalMutualEllipsoidDuplicateRequireImageFitted: " << finalMutualEllipsoidDuplicateRequireImageFitted << '\n';
        std::cout << "finalMutualEllipsoidDuplicatePreferSupportMass: " << finalMutualEllipsoidDuplicatePreferSupportMass << '\n';
        std::cout << "finalMutualEllipsoidDuplicatePreserveReanchoredPairs: " << finalMutualEllipsoidDuplicatePreserveReanchoredPairs << '\n';
        std::cout << "finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs: " << finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs << '\n';
        std::cout << "finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs: " << finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs << '\n';
        std::cout << "finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio: " << finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled: " << finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled << '\n';
        std::cout << "finalMutualEllipsoidDuplicateUnclippedContrastEnabled: " << finalMutualEllipsoidDuplicateUnclippedContrastEnabled << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled: " << finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance: " << finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance: " << finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakMinSeparation: " << finalMutualEllipsoidDuplicateDistinctPeakMinSeparation << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakMinBalance: " << finalMutualEllipsoidDuplicateDistinctPeakMinBalance << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio: " << finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop: " << finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop << '\n';
        std::cout << "finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance: " << finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance << '\n';
        std::cout << "finalLowDensityArtifactFilterEnabled: " << finalLowDensityArtifactFilterEnabled << '\n';
        std::cout << "finalLowDensityArtifactFilterMinCells: " << finalLowDensityArtifactFilterMinCells << '\n';
        std::cout << "finalLowDensityArtifactFilterMaxCells: " << finalLowDensityArtifactFilterMaxCells << '\n';
        std::cout << "finalLowDensityArtifactMaxMeanRatio: " << finalLowDensityArtifactMaxMeanRatio << '\n';
        std::cout << "finalLowDensityArtifactMaxVoxelRatio: " << finalLowDensityArtifactMaxVoxelRatio << '\n';
        std::cout << "finalLowDensityArtifactMinNearestDistance: " << finalLowDensityArtifactMinNearestDistance << '\n';
        std::cout << "finalLowDensityArtifactMaxMajorRadiusRatio: " << finalLowDensityArtifactMaxMajorRadiusRatio << '\n';
        std::cout << "finalLowDensityArtifactMaxMinorRadiusRatio: " << finalLowDensityArtifactMaxMinorRadiusRatio << '\n';
        std::cout << "finalSparseIsolatedFloorFilterEnabled: " << finalSparseIsolatedFloorFilterEnabled << '\n';
        std::cout << "finalSparseIsolatedFloorFilterMaxCells: " << finalSparseIsolatedFloorFilterMaxCells << '\n';
        std::cout << "finalSparseIsolatedFloorMaxMajorRadius: " << finalSparseIsolatedFloorMaxMajorRadius << '\n';
        std::cout << "finalSparseIsolatedFloorMaxMinorRadius: " << finalSparseIsolatedFloorMaxMinorRadius << '\n';
        std::cout << "finalSparseIsolatedFloorMinNearestDistance: " << finalSparseIsolatedFloorMinNearestDistance << '\n';
        std::cout << "finalSparseIsolatedFloorWeakSignalMinCells: " << finalSparseIsolatedFloorWeakSignalMinCells << '\n';
        std::cout << "finalSparseIsolatedFloorWeakSignalMaxCells: " << finalSparseIsolatedFloorWeakSignalMaxCells << '\n';
        std::cout << "finalSparseIsolatedFloorMaxTop10MinusShell: " << finalSparseIsolatedFloorMaxTop10MinusShell << '\n';
        std::cout << "fineShapeModelEnabled: " << fineShapeModelEnabled << '\n';
        std::cout << "fineShapeModelExportCsv: " << fineShapeModelExportCsv << '\n';
        std::cout << "fineShapeModelRadiusScale: " << fineShapeModelRadiusScale << '\n';
        std::cout << "fineShapeModelMinRadius: " << fineShapeModelMinRadius << '\n';
        std::cout << "fineShapeModelMaxRadius: " << fineShapeModelMaxRadius << '\n';
        std::cout << "fineShapeModelThresholdQuantile: " << fineShapeModelThresholdQuantile << '\n';
        std::cout << "fineShapeModelThresholdFloor: " << fineShapeModelThresholdFloor << '\n';
        std::cout << "fineShapeModelSeedSearchRadius: " << fineShapeModelSeedSearchRadius << '\n';
        std::cout << "fineShapeModelSeedFallbackFraction: " << fineShapeModelSeedFallbackFraction << '\n';
        std::cout << "fineShapeModelMaxVoxelsPerCell: " << fineShapeModelMaxVoxelsPerCell << '\n';
        std::cout << "radiusInflationScale: " << radiusInflationScale << '\n';
        std::cout << "preserveOutputXyRadiusOrderEnabled: " << preserveOutputXyRadiusOrderEnabled << '\n';
        std::cout << "minOutputCenterX: " << minOutputCenterX << '\n';
        std::cout << "maxOutputCenterX: " << maxOutputCenterX << '\n';
        std::cout << "minOutputCenterY: " << minOutputCenterY << '\n';
        std::cout << "maxOutputCenterY: " << maxOutputCenterY << '\n';
        std::cout << "adaptiveAcquisitionBoundaryEnabled: " << adaptiveAcquisitionBoundaryEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLowQuantile: " << adaptiveAcquisitionBoundaryLowQuantile << '\n';
        std::cout << "adaptiveAcquisitionBoundaryThresholdBlend: " << adaptiveAcquisitionBoundaryThresholdBlend << '\n';
        std::cout << "adaptiveAcquisitionBoundaryMinStableRun: " << adaptiveAcquisitionBoundaryMinStableRun << '\n';
        std::cout << "adaptiveAcquisitionBoundaryMinDetectedSides: " << adaptiveAcquisitionBoundaryMinDetectedSides << '\n';
        std::cout << "adaptiveAcquisitionBoundaryInsetSigmaScale: " << adaptiveAcquisitionBoundaryInsetSigmaScale << '\n';
        std::cout << "adaptiveAcquisitionBoundaryDisableCountWatershedPreference: " << adaptiveAcquisitionBoundaryDisableCountWatershedPreference << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileAdaptationEnabled: " << adaptiveAcquisitionBoundaryZProfileAdaptationEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileDisableBlend: " << adaptiveAcquisitionBoundaryZProfileDisableBlend << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileHalfWindowScaled: " << adaptiveAcquisitionBoundaryZProfileHalfWindowScaled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileMaxShiftScaled: " << adaptiveAcquisitionBoundaryZProfileMaxShiftScaled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileMinScoreFraction: " << adaptiveAcquisitionBoundaryZProfileMinScoreFraction << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices: " << adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileMinValleyProminence: " << adaptiveAcquisitionBoundaryZProfileMinValleyProminence << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled: " << adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryZProfileAddParentCopyEnabled: " << adaptiveAcquisitionBoundaryZProfileAddParentCopyEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLowRescueDisableBlend: " << adaptiveAcquisitionBoundaryLowRescueDisableBlend << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLowRescueMinVoxels: " << adaptiveAcquisitionBoundaryLowRescueMinVoxels << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels: " << adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell: " << adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLowRescueMaxAdded: " << adaptiveAcquisitionBoundaryLowRescueMaxAdded << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapEnabled: " << adaptiveAcquisitionBoundaryLocalPeakSnapEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY: " << adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled: " << adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY: " << adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled: " << adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled: " << adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled: " << adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled: " << adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled: " << adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalRefineLowTailRadius: " << adaptiveAcquisitionBoundaryLocalRefineLowTailRadius << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLocalRefineHighTailRadius: " << adaptiveAcquisitionBoundaryLocalRefineHighTailRadius << '\n';
        std::cout << "adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled: " << adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel: " << adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel << '\n';
        std::cout << "adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel: " << adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel << '\n';
        std::cout << "adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence: " << adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence << '\n';
        std::cout << "adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence: " << adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled: " << adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence: " << adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence << '\n';
        std::cout << "adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale: " << adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale << '\n';
        std::cout << "adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale: " << adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale << '\n';
        std::cout << "adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled: " << adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled << '\n';
        std::cout << "adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale: " << adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale << '\n';
        std::cout << "adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio: " << adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio << '\n';
        std::cout << "adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction: " << adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction << '\n';
        std::cout << "adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries: " << adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries << '\n';
        std::cout << "adaptiveAcquisitionBoundaryMinOutputCenterZScaled: " << adaptiveAcquisitionBoundaryMinOutputCenterZScaled << '\n';
        std::cout << "signalDensityAdaptationEnabled: " << signalDensityAdaptationEnabled << '\n';
        std::cout << "signalDensityIntensityThreshold: " << signalDensityIntensityThreshold << '\n';
        std::cout << "signalDensityLowFraction: " << signalDensityLowFraction << '\n';
        std::cout << "signalDensityHighFraction: " << signalDensityHighFraction << '\n';
        std::cout << "signalDensityDenseMinVoxels: " << signalDensityDenseMinVoxels << '\n';
        std::cout << "signalDensityDisableFinalZProfileRescueAtBlend: " << signalDensityDisableFinalZProfileRescueAtBlend << '\n';
        std::cout << "signalTailRoutingEnabled: " << signalTailRoutingEnabled << '\n';
        std::cout << "signalTailReferenceQuantile: " << signalTailReferenceQuantile << '\n';
        std::cout << "signalTailRatioLow: " << signalTailRatioLow << '\n';
        std::cout << "signalTailRatioHigh: " << signalTailRatioHigh << '\n';
        std::cout << "signalTailDenseHighFraction: " << signalTailDenseHighFraction << '\n';
        std::cout << "signalTailDenseFinalDuplicateMergeDistance: " << signalTailDenseFinalDuplicateMergeDistance << '\n';
        std::cout << "signalTailDensePostRefineDuplicateMergeDistance: " << signalTailDensePostRefineDuplicateMergeDistance << '\n';
        std::cout << "signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend: " << signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend << '\n';
        std::cout << "signalTailEnableFinalDominatedDuplicateFilterAtBlend: " << signalTailEnableFinalDominatedDuplicateFilterAtBlend << '\n';
        std::cout << "signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend: " << signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend << '\n';
        std::cout << "signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio: " << signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio << '\n';
        std::cout << "signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio: " << signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio << '\n';
        std::cout << "signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio: " << signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio << '\n';
        std::cout << "signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio: " << signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio << '\n';
        std::cout << "signalTailConnectedBodyAdaptationMinBlend: " << signalTailConnectedBodyAdaptationMinBlend << '\n';
        std::cout << "signalDensitySeededWatershedAdaptationEnabled: " << signalDensitySeededWatershedAdaptationEnabled << '\n';
        std::cout << "signalDensityDenseSeededWatershedMinSeedDistance: " << signalDensityDenseSeededWatershedMinSeedDistance << '\n';
        std::cout << "signalDensityDenseSeededWatershedCloseSeedMinDistance: " << signalDensityDenseSeededWatershedCloseSeedMinDistance << '\n';
        std::cout << "signalDensityDenseSeededWatershedMinValleyDrop: " << signalDensityDenseSeededWatershedMinValleyDrop << '\n';
        std::cout << "signalDensityDenseSeededWatershedSignalSigma: " << signalDensityDenseSeededWatershedSignalSigma << '\n';
        std::cout << "signalDensityBiologicalContrastAdaptationEnabled: " << signalDensityBiologicalContrastAdaptationEnabled << '\n';
        std::cout << "signalDensityDenseMinTop10MinusShell: " << signalDensityDenseMinTop10MinusShell << '\n';
        std::cout << "signalDensityDenseMinMeanMinusShell: " << signalDensityDenseMinMeanMinusShell << '\n';
        std::cout << "signalDensityBiologicalVoxelAdaptationEnabled: " << signalDensityBiologicalVoxelAdaptationEnabled << '\n';
        std::cout << "signalDensityDenseMinBiologicalVoxelCount: " << signalDensityDenseMinBiologicalVoxelCount << '\n';
        std::cout << "signalDensityFinalLocalRefineAdaptationEnabled: " << signalDensityFinalLocalRefineAdaptationEnabled << '\n';
        std::cout << "signalDensityDenseFinalLocalRefineQuantile: " << signalDensityDenseFinalLocalRefineQuantile << '\n';
        std::cout << "signalDensityDenseFinalLocalRefineBlend: " << signalDensityDenseFinalLocalRefineBlend << '\n';
        std::cout << "signalDensityDenseFinalLocalRefineZBlend: " << signalDensityDenseFinalLocalRefineZBlend << '\n';
        std::cout << "signalDensityFinalImageShapeAdaptationEnabled: " << signalDensityFinalImageShapeAdaptationEnabled << '\n';
        std::cout << "signalDensityDenseFinalImageShapeRadiusSigmaScale: " << signalDensityDenseFinalImageShapeRadiusSigmaScale << '\n';
        std::cout << "signalDensityFinalDuplicateCleanupAdaptationEnabled: " << signalDensityFinalDuplicateCleanupAdaptationEnabled << '\n';
        std::cout << "signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment: " << signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment << '\n';
        std::cout << "signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend: " << signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend << '\n';
        std::cout << "signalDensityEnableFinalDominatedDuplicateFilterAtBlend: " << signalDensityEnableFinalDominatedDuplicateFilterAtBlend << '\n';
        std::cout << "signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend: " << signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend << '\n';
        std::cout << "signalDensityFinalConnectedBodyMergeAdaptationEnabled: " << signalDensityFinalConnectedBodyMergeAdaptationEnabled << '\n';
        std::cout << "signalDensityFinalConnectedBodyMergeMinRawDensityRatio: " << signalDensityFinalConnectedBodyMergeMinRawDensityRatio << '\n';
        std::cout << "signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio: " << signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio << '\n';
        std::cout << "finalConnectedBodyMergeEnabled: " << finalConnectedBodyMergeEnabled << '\n';
        std::cout << "finalConnectedBodyMergeDiagnosticOnly: " << finalConnectedBodyMergeDiagnosticOnly << '\n';
        std::cout << "finalConnectedBodyMergePreserveReanchoredPairs: " << finalConnectedBodyMergePreserveReanchoredPairs << '\n';
        std::cout << "finalConnectedBodyMergeMaxLowDensityFractionRatio: " << finalConnectedBodyMergeMaxLowDensityFractionRatio << '\n';
        std::cout << "finalConnectedBodyMergeMaxCenterDistanceRatio: " << finalConnectedBodyMergeMaxCenterDistanceRatio << '\n';
        std::cout << "finalConnectedBodyMergeMaxDirectionalDistanceRatio: " << finalConnectedBodyMergeMaxDirectionalDistanceRatio << '\n';
        std::cout << "finalConnectedBodyMergePeakOwnershipTolerance: " << finalConnectedBodyMergePeakOwnershipTolerance << '\n';
        std::cout << "finalConnectedBodyMergeSignalSigmaXY: " << finalConnectedBodyMergeSignalSigmaXY << '\n';
        std::cout << "finalConnectedBodyMergeSignalSigmaZ: " << finalConnectedBodyMergeSignalSigmaZ << '\n';
        std::cout << "finalConnectedBodyMergeBackgroundQuantile: " << finalConnectedBodyMergeBackgroundQuantile << '\n';
        std::cout << "finalConnectedBodyMergeConnectivityRatio: " << finalConnectedBodyMergeConnectivityRatio << '\n';
        std::cout << "finalConnectedBodyMergeMinBridgeVoxels: " << finalConnectedBodyMergeMinBridgeVoxels << '\n';
        std::cout << "finalConnectedBodyMergeAdaptiveBridgeGateEnabled: " << finalConnectedBodyMergeAdaptiveBridgeGateEnabled << '\n';
        std::cout << "finalConnectedBodyMergeMinBridgeAreaToSeparationRatio: " << finalConnectedBodyMergeMinBridgeAreaToSeparationRatio << '\n';
        std::cout << "finalConnectedBodyMergeDistinctPeakVetoEnabled: " << finalConnectedBodyMergeDistinctPeakVetoEnabled << '\n';
        std::cout << "finalConnectedBodyMergeVetoMinRawDensityRatio: " << finalConnectedBodyMergeVetoMinRawDensityRatio << '\n';
        std::cout << "finalConnectedBodyMergeVetoMaxRawDensityRatio: " << finalConnectedBodyMergeVetoMaxRawDensityRatio << '\n';
        std::cout << "finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled: " << finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled << '\n';
        std::cout << "finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio: " << finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio << '\n';
        std::cout << "finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled: " << finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled << '\n';
        std::cout << "finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio: " << finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio << '\n';
        std::cout << "finalConnectedBodyMergeOwnedPeakValleyVetoEnabled: " << finalConnectedBodyMergeOwnedPeakValleyVetoEnabled << '\n';
        std::cout << "finalConnectedBodyMergeOwnedPeakValleyMaxRatio: " << finalConnectedBodyMergeOwnedPeakValleyMaxRatio << '\n';
        std::cout << "finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation: " << finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation << '\n';
        std::cout << "finalConnectedBodyMergeCentroidThresholdRatio: " << finalConnectedBodyMergeCentroidThresholdRatio << '\n';
        std::cout << "finalConnectedBodyMergeMaxCenterMoveRadiusRatio: " << finalConnectedBodyMergeMaxCenterMoveRadiusRatio << '\n';
        std::cout << "finalImageShapeRefineEnabled: " << finalImageShapeRefineEnabled << '\n';
        std::cout << "finalImageShapeOutputVoxelZScale: " << finalImageShapeOutputVoxelZScale << '\n';
        std::cout << "finalImageShapeThresholdQuantile: " << finalImageShapeThresholdQuantile << '\n';
        std::cout << "finalImageShapeRadiusSigmaScale: " << finalImageShapeRadiusSigmaScale << '\n';
        std::cout << "finalImageShapePostConnectedBodyMergeMergedOnlyEnabled: " << finalImageShapePostConnectedBodyMergeMergedOnlyEnabled << '\n';
        std::cout << "finalImageShapeStableConnectedSupportEnabled: " << finalImageShapeStableConnectedSupportEnabled << '\n';
        std::cout << "finalImageShapeStableSupportPcaEnabled: " << finalImageShapeStableSupportPcaEnabled << '\n';
        std::cout << "finalImageShapeStableSupportPcaLongAxisFirstEnabled: " << finalImageShapeStableSupportPcaLongAxisFirstEnabled << '\n';
        std::cout << "finalImageShapeStableSupportPcaShortAxisFirstEnabled: " << finalImageShapeStableSupportPcaShortAxisFirstEnabled << '\n';
        std::cout << "finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled: " << finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled << '\n';
        std::cout << "finalImageShapeVerifiedPeakSeedCentroidEnabled: " << finalImageShapeVerifiedPeakSeedCentroidEnabled << '\n';
        std::cout << "finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio: " << finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio << '\n';
        std::cout << "finalImageShapeVerifiedPairWatershedOwnershipEnabled: " << finalImageShapeVerifiedPairWatershedOwnershipEnabled << '\n';
        std::cout << "finalImageShapeVerifiedPairWatershedRadiusScale: " << finalImageShapeVerifiedPairWatershedRadiusScale << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisEnabled: " << finalImageShapeVerifiedPairValleyAxisEnabled << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees: " << finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction: " << finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisSearchRadiusScale: " << finalImageShapeVerifiedPairValleyAxisSearchRadiusScale << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisMinDropFraction: " << finalImageShapeVerifiedPairValleyAxisMinDropFraction << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisMinPeakBalance: " << finalImageShapeVerifiedPairValleyAxisMinPeakBalance << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisMinCenterAlignment: " << finalImageShapeVerifiedPairValleyAxisMinCenterAlignment << '\n';
        std::cout << "finalImageShapeVerifiedPairValleyAxisUseWatershedCenters: " << finalImageShapeVerifiedPairValleyAxisUseWatershedCenters << '\n';
        std::cout << "finalImageShapeVerifiedPairValleySheetDarkRiseFraction: " << finalImageShapeVerifiedPairValleySheetDarkRiseFraction << '\n';
        std::cout << "finalImageShapeVerifiedPairValleySheetCrossRadiusScale: " << finalImageShapeVerifiedPairValleySheetCrossRadiusScale << '\n';
        std::cout << "finalImageShapeVerifiedPairValleySheetMinElongation: " << finalImageShapeVerifiedPairValleySheetMinElongation << '\n';
        std::cout << "finalImageShapeVerifiedPairValleySheetMinContinuity: " << finalImageShapeVerifiedPairValleySheetMinContinuity << '\n';
        std::cout << "finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio: " << finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio << '\n';
        std::cout << "finalImageShapeVerifiedPairValleySheetFlankContrastFraction: " << finalImageShapeVerifiedPairValleySheetFlankContrastFraction << '\n';
        std::cout << "finalImageShapePcaLongAxisMinStableLevelFraction: " << finalImageShapePcaLongAxisMinStableLevelFraction << '\n';
        std::cout << "finalImageShapePcaShortAxisMinStableLevelFraction: " << finalImageShapePcaShortAxisMinStableLevelFraction << '\n';
        std::cout << "finalImageShapePcaDiagnosticsEnabled: " << finalImageShapePcaDiagnosticsEnabled << '\n';
        std::cout << "finalImageShapePcaMinAdjacentEigenGapFraction: " << finalImageShapePcaMinAdjacentEigenGapFraction << '\n';
        std::cout << "finalImageShapePcaMinStableAxisDot: " << finalImageShapePcaMinStableAxisDot << '\n';
        std::cout << "finalImageShapePcaMinStableLevels: " << finalImageShapePcaMinStableLevels << '\n';
        std::cout << "finalImageShapeSupportLevelDiagnosticsEnabled: " << finalImageShapeSupportLevelDiagnosticsEnabled << '\n';
        std::cout << "finalImageShapeSupportRelativeSeedContrastEnabled: " << finalImageShapeSupportRelativeSeedContrastEnabled << '\n';
        std::cout << "finalImageShapeSupportRelativeSeedContrastFraction: " << finalImageShapeSupportRelativeSeedContrastFraction << '\n';
        std::cout << "finalImageShapeSupportMaskRadiusScale: " << finalImageShapeSupportMaskRadiusScale << '\n';
        std::cout << "finalImageShapeSupportMinVoxels: " << finalImageShapeSupportMinVoxels << '\n';
        std::cout << "finalImageShapeSupportMinRadiusRatio: " << finalImageShapeSupportMinRadiusRatio << '\n';
        std::cout << "finalImageShapeSupportMaxRadiusRatio: " << finalImageShapeSupportMaxRadiusRatio << '\n';
        std::cout << "finalImageShapeSupportShellInnerRadiusRatio: " << finalImageShapeSupportShellInnerRadiusRatio << '\n';
        std::cout << "finalImageShapeSupportSeedRadiusRatio: " << finalImageShapeSupportSeedRadiusRatio << '\n';
        std::cout << "finalImageShapeSupportMinNoiseMultiplier: " << finalImageShapeSupportMinNoiseMultiplier << '\n';
        std::cout << "finalImageShapeSupportMaxNoiseMultiplier: " << finalImageShapeSupportMaxNoiseMultiplier << '\n';
        std::cout << "finalImageShapeSupportThresholdSteps: " << finalImageShapeSupportThresholdSteps << '\n';
        std::cout << "finalImageShapeSupportMinLargestComponentFraction: " << finalImageShapeSupportMinLargestComponentFraction << '\n';
        std::cout << "finalImageShapeSupportBoundaryMarginRatio: " << finalImageShapeSupportBoundaryMarginRatio << '\n';
        std::cout << "finalImageShapeSupportMaxBoundaryFraction: " << finalImageShapeSupportMaxBoundaryFraction << '\n';
        std::cout << "finalImageShapeSupportMaxStableAxisChange: " << finalImageShapeSupportMaxStableAxisChange << '\n';
        std::cout << "finalImageShapeSupportMinStableLevels: " << finalImageShapeSupportMinStableLevels << '\n';
        std::cout << "finalImageShapeSupportMaxCentroidShiftRadiusRatio: " << finalImageShapeSupportMaxCentroidShiftRadiusRatio << '\n';
        std::cout << "finalImageShapeSupportRadiusSigmaScale: " << finalImageShapeSupportRadiusSigmaScale << '\n';
        std::cout << "finalImageShapeSupportApertureExpansionRatio: " << finalImageShapeSupportApertureExpansionRatio << '\n';
        std::cout << "finalImageShapeSupportMaxApertureRetries: " << finalImageShapeSupportMaxApertureRetries << '\n';
        std::cout << "finalImageShapeNeighborConstraintEnabled: " << finalImageShapeNeighborConstraintEnabled << '\n';
        std::cout << "finalImageShapeNeighborAllowedOverlapFraction: " << finalImageShapeNeighborAllowedOverlapFraction << '\n';
        std::cout << "finalImageShapeNeighborMinUniformScale: " << finalImageShapeNeighborMinUniformScale << '\n';
        std::cout << "finalImageShapeNeighborVolumeRetentionGuardEnabled: " << finalImageShapeNeighborVolumeRetentionGuardEnabled << '\n';
        std::cout << "finalImageShapeNeighborMinVolumeRetentionFraction: " << finalImageShapeNeighborMinVolumeRetentionFraction << '\n';
        std::cout << "finalImageShapeDirectionalNeighborConstraintEnabled: " << finalImageShapeDirectionalNeighborConstraintEnabled << '\n';
        std::cout << "finalImageShapeDirectionalNeighborMaxIterations: " << finalImageShapeDirectionalNeighborMaxIterations << '\n';
        std::cout << "finalImageShapeDirectionalNeighborTolerance: " << finalImageShapeDirectionalNeighborTolerance << '\n';
        std::cout << "finalAxialDuplicateMergeEnabled: " << finalAxialDuplicateMergeEnabled << '\n';
        std::cout << "finalAxialDuplicateMergeMinCells: " << finalAxialDuplicateMergeMinCells << '\n';
        std::cout << "finalAxialDuplicateMergeMaxXyDistance: " << finalAxialDuplicateMergeMaxXyDistance << '\n';
        std::cout << "finalAxialDuplicateMergeMinZSlices: " << finalAxialDuplicateMergeMinZSlices << '\n';
        std::cout << "finalAxialDuplicateMergeMaxZSlices: " << finalAxialDuplicateMergeMaxZSlices << '\n';
        std::cout << "finalAxialDuplicateMergeMinEndpointBalance: " << finalAxialDuplicateMergeMinEndpointBalance << '\n';
        std::cout << "signalStatsEnabled: " << signalStatsEnabled << '\n';
        std::cout << "minTop10MinusShell: " << minTop10MinusShell << '\n';
        std::cout << "smallArtifactMaxVoxels: " << smallArtifactMaxVoxels << '\n';
        std::cout << "minBiologicalCenterDistance: " << minBiologicalCenterDistance << '\n';
        std::cout << "seededWatershedEnabled: " << seededWatershedEnabled << '\n';
        std::cout << "seededWatershedFallbackWhenPercentileEmptyEnabled: " << seededWatershedFallbackWhenPercentileEmptyEnabled << '\n';
        std::cout << "seededWatershedConnectedBasinMergeEnabled: " << seededWatershedConnectedBasinMergeEnabled << '\n';
        std::cout << "seededWatershedContrastNormalizerQuantile: " << seededWatershedContrastNormalizerQuantile << '\n';
        std::cout << "seededWatershedCropContextAdaptationEnabled: " << seededWatershedCropContextAdaptationEnabled << '\n';
        std::cout << "seededWatershedCropContextNormalizerQuantile: " << seededWatershedCropContextNormalizerQuantile << '\n';
        std::cout << "seededWatershedCropContextMaskPercentile: " << seededWatershedCropContextMaskPercentile << '\n';
        std::cout << "seededWatershedCropContextMaskDensityRoutingEnabled: " << seededWatershedCropContextMaskDensityRoutingEnabled << '\n';
        std::cout << "seededWatershedCropContextSparseMaskPercentile: " << seededWatershedCropContextSparseMaskPercentile << '\n';
        std::cout << "seededWatershedCropContextMaskDensityRatioLow: " << seededWatershedCropContextMaskDensityRatioLow << '\n';
        std::cout << "seededWatershedCropContextMaskDensityRatioHigh: " << seededWatershedCropContextMaskDensityRatioHigh << '\n';
        std::cout << "seededWatershedCropContextMinEdgeContinuity: " << seededWatershedCropContextMinEdgeContinuity << '\n';
        std::cout << "irregularBodyReconcileEnabled: " << irregularBodyReconcileEnabled << '\n';
        std::cout << "irregularBodyReconcileDiagnosticOnly: " << irregularBodyReconcileDiagnosticOnly << '\n';
        std::cout << "irregularBodyReconcileApply: " << irregularBodyReconcileApply << '\n';
        std::cout << "irregularBodyReconcileMinPrimarySeeds: " << irregularBodyReconcileMinPrimarySeeds << '\n';
        std::cout << "irregularBodyReconcileMaxPrimarySeeds: " << irregularBodyReconcileMaxPrimarySeeds << '\n';
        std::cout << "irregularBodyReconcileMinSupportVoxels: " << irregularBodyReconcileMinSupportVoxels << '\n';
        std::cout << "irregularBodyReconcileMaxSupportVoxelsForPath: " << irregularBodyReconcileMaxSupportVoxelsForPath << '\n';
        std::cout << "irregularBodyReconcileRejectBoundaryTouch: " << irregularBodyReconcileRejectBoundaryTouch << '\n';
        std::cout << "irregularBodyReconcileMinMergedElongation: " << irregularBodyReconcileMinMergedElongation << '\n';
        std::cout << "irregularBodyReconcileMinSeedAxisAlignment: " << irregularBodyReconcileMinSeedAxisAlignment << '\n';
        std::cout << "irregularBodyReconcileMinBridgeContinuity: " << irregularBodyReconcileMinBridgeContinuity << '\n';
        std::cout << "irregularBodyReconcileMinBridgeValleyRatio: " << irregularBodyReconcileMinBridgeValleyRatio << '\n';
        std::cout << "irregularBodyReconcileMaxBridgePathDetourRatio: " << irregularBodyReconcileMaxBridgePathDetourRatio << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceV3Enabled: " << irregularBodyReconcileSoftEvidenceV3Enabled << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceQuantile: " << irregularBodyReconcileSoftEvidenceQuantile << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction: " << irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceMaxWeakRunFraction: " << irregularBodyReconcileSoftEvidenceMaxWeakRunFraction << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength: " << irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy: " << irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy << '\n';
        std::cout << "irregularBodyReconcileSoftEvidenceMinGroupScore: " << irregularBodyReconcileSoftEvidenceMinGroupScore << '\n';
        std::cout << "irregularBodyReconcileAdaptiveEvidenceV4Enabled: " << irregularBodyReconcileAdaptiveEvidenceV4Enabled << '\n';
        std::cout << "irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty: " << irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty << '\n';
        std::cout << "irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight: " << irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight << '\n';
        std::cout << "irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight: " << irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight << '\n';
        std::cout << "irregularBodyReconcileSupportMaskSidecarEnabled: " << irregularBodyReconcileSupportMaskSidecarEnabled << '\n';
        std::cout << "irregularBodyReconcileMaxAppliedGroups: " << irregularBodyReconcileMaxAppliedGroups << '\n';
        std::cout << "irregularBodyReconcileMaxCenterReductionFraction: " << irregularBodyReconcileMaxCenterReductionFraction << '\n';
        std::cout << "seededWatershedAutoBodyShapeEnabled: " << seededWatershedAutoBodyShapeEnabled << '\n';
        std::cout << "seededWatershedAutoBodyShapeMinVoxels: " << seededWatershedAutoBodyShapeMinVoxels << '\n';
        std::cout << "seededWatershedDistanceCoreCenterEnabled: " << seededWatershedDistanceCoreCenterEnabled << '\n';
        std::cout << "seededWatershedDistanceCoreFraction: " << seededWatershedDistanceCoreFraction << '\n';
        std::cout << "seededWatershedDistanceCoreCenterBlend: " << seededWatershedDistanceCoreCenterBlend << '\n';
        std::cout << "fusionEnabled: " << fusionEnabled << '\n';
        std::cout << "fusionMinDistanceToExisting: " << fusionMinDistanceToExisting << '\n';
        std::cout << "fusionMaxAddedPerFrame: " << fusionMaxAddedPerFrame << '\n';
        std::cout << "fusionRepairCloseCellsEnabled: " << fusionRepairCloseCellsEnabled << '\n';
        std::cout << "fusionCenterPriorEnabled: " << fusionCenterPriorEnabled << '\n';
        std::cout << "fusionGlobalLumenCenterAssignmentEnabled: " << fusionGlobalLumenCenterAssignmentEnabled << '\n';
        std::cout << "fusionCenterPriorClusterCollapseEnabled: " << fusionCenterPriorClusterCollapseEnabled << '\n';
        std::cout << "fusionCenterPriorClusterCollapseUseSeparateZBlend: " << fusionCenterPriorClusterCollapseUseSeparateZBlend << '\n';
        std::cout << "fusionCenterPriorClusterCollapseZBlend: " << fusionCenterPriorClusterCollapseZBlend << '\n';
        std::cout << "fusionCenterPriorClusterCollapseForceReanchorEnabled: " << fusionCenterPriorClusterCollapseForceReanchorEnabled << '\n';
        std::cout << "fusionCenterPriorClusterCollapseForceReanchorMinDistance: " << fusionCenterPriorClusterCollapseForceReanchorMinDistance << '\n';
        std::cout << "fusionCenterPriorClusterCollapseForceReanchorMaxDistance: " << fusionCenterPriorClusterCollapseForceReanchorMaxDistance << '\n';
        std::cout << "fusionCenterPriorClusterCollapseForceReanchorMinVoxels: " << fusionCenterPriorClusterCollapseForceReanchorMinVoxels << '\n';
        std::cout << "fusionCenterPriorClusterCollapseForceReanchorMinSignal: " << fusionCenterPriorClusterCollapseForceReanchorMinSignal << '\n';
        std::cout << "fusionCenterPriorClusterCollapseForceReanchorMinFrame: " << fusionCenterPriorClusterCollapseForceReanchorMinFrame << '\n';
        std::cout << "fusionSplitPriorRejectCollapsedCenterClusterPairs: " << fusionSplitPriorRejectCollapsedCenterClusterPairs << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairRescueEnabled: " << fusionSplitPriorCollapsedCenterPairRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairRescueMinSeparation: " << fusionSplitPriorCollapsedCenterPairRescueMinSeparation << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairRescueMinParentShape: " << fusionSplitPriorCollapsedCenterPairRescueMinParentShape << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairRescueMinParentDistanceBalance: " << fusionSplitPriorCollapsedCenterPairRescueMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairRescueMinWindowBoth: " << fusionSplitPriorCollapsedCenterPairRescueMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricRescueEnabled: " << fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentShape: " << fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentShape << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentDistanceBalance: " << fusionSplitPriorCollapsedCenterPairTwoMemberAsymmetricMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowRescueEnabled: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentShape: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentShape << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSeparation: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSeparation << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentDistanceBalance: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinWindowBoth: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinVoxels: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinVoxels << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSignal: " << fusionSplitPriorCollapsedCenterPairTwoMemberStrongWindowMinSignal << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueEnabled: " << fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMaxClusterSize: " << fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMaxClusterSize << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSpanFraction: " << fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSpanFraction << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinParentDistanceBalance: " << fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinVoxels: " << fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinVoxels << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSignal: " << fusionSplitPriorCollapsedCenterPairMultiMemberSpanRescueMinSignal << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeRescueEnabled: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentShape: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentShape << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSeparation: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSeparation << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentDistanceBalance: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinWindowBoth: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMaxClusterSize: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMaxClusterSize << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSpanFraction: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSpanFraction << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinVoxels: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinVoxels << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSignal: " << fusionSplitPriorCollapsedCenterPairStrongWindowLowShapeMinSignal << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableEnabled: " << fusionSplitPriorTemporalRepairWideCleanSelectableEnabled << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMinParentShape: " << fusionSplitPriorTemporalRepairWideCleanSelectableMinParentShape << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMinSeparation: " << fusionSplitPriorTemporalRepairWideCleanSelectableMinSeparation << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMinParentDistanceBalance: " << fusionSplitPriorTemporalRepairWideCleanSelectableMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMinWindowBoth: " << fusionSplitPriorTemporalRepairWideCleanSelectableMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMinVoxels: " << fusionSplitPriorTemporalRepairWideCleanSelectableMinVoxels << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMinSignal: " << fusionSplitPriorTemporalRepairWideCleanSelectableMinSignal << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableMaxScore: " << fusionSplitPriorTemporalRepairWideCleanSelectableMaxScore << '\n';
        std::cout << "fusionSplitPriorTemporalRepairWideCleanSelectableSelectionBonus: " << fusionSplitPriorTemporalRepairWideCleanSelectableSelectionBonus << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableEnabled: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableEnabled << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentShape: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentShape << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSeparation: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSeparation << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentDistanceBalance: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWindowBoth: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinStrongVoxels: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinStrongVoxels << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWeakVoxels: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinWeakVoxels << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSignal: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMinSignal << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxNeighborClaimPenalty: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxParentPersistencePenalty: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxRankingSoftPenalty: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxRankingSoftPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxScore: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableMaxScore << '\n';
        std::cout << "fusionSplitPriorTemporalRepairAsymmetricStrongSelectableSelectionBonus: " << fusionSplitPriorTemporalRepairAsymmetricStrongSelectableSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueEnabled: " << fusionSplitPriorCollapsedCenterPairSoftRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueRequireParentShape: " << fusionSplitPriorCollapsedCenterPairSoftRescueRequireParentShape << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueAllowAsymmetricBalance: " << fusionSplitPriorCollapsedCenterPairSoftRescueAllowAsymmetricBalance << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueMaxCells: " << fusionSplitPriorCollapsedCenterPairSoftRescueMaxCells << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueMinSeparationFraction: " << fusionSplitPriorCollapsedCenterPairSoftRescueMinSeparationFraction << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueMinVoxels: " << fusionSplitPriorCollapsedCenterPairSoftRescueMinVoxels << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueMinSignal: " << fusionSplitPriorCollapsedCenterPairSoftRescueMinSignal << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueAllowWeakEvidencePenalty: " << fusionSplitPriorCollapsedCenterPairSoftRescueAllowWeakEvidencePenalty << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueRequireBridgePreviewWeak: " << fusionSplitPriorCollapsedCenterPairSoftRescueRequireBridgePreviewWeak << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenaltyEnabled: " << fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenaltyEnabled << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxParentShape: " << fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxParentShape << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxSeparation: " << fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMaxSeparation << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMinValley: " << fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskMinValley << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenalty: " << fusionSplitPriorCollapsedCenterPairSoftRescueBridgeShapeRiskPenalty << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakVoxelFraction: " << fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakVoxelFraction << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakSignalFraction: " << fusionSplitPriorCollapsedCenterPairSoftRescueMinWeakSignalFraction << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueSeparationPenaltyWeight: " << fusionSplitPriorCollapsedCenterPairSoftRescueSeparationPenaltyWeight << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueShapePenaltyWeight: " << fusionSplitPriorCollapsedCenterPairSoftRescueShapePenaltyWeight << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueBalancePenaltyWeight: " << fusionSplitPriorCollapsedCenterPairSoftRescueBalancePenaltyWeight << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueVoxelPenaltyWeight: " << fusionSplitPriorCollapsedCenterPairSoftRescueVoxelPenaltyWeight << '\n';
        std::cout << "fusionSplitPriorCollapsedCenterPairSoftRescueSignalPenaltyWeight: " << fusionSplitPriorCollapsedCenterPairSoftRescueSignalPenaltyWeight << '\n';
        std::cout << "fusionCenterPriorFarSingleEnabled: " << fusionCenterPriorFarSingleEnabled << '\n';
        std::cout << "fusionCenterPriorFarSingleMinDistance: " << fusionCenterPriorFarSingleMinDistance << '\n';
        std::cout << "fusionCenterPriorFarSingleMaxDistance: " << fusionCenterPriorFarSingleMaxDistance << '\n';
        std::cout << "fusionCenterPriorFarSingleMinVoxels: " << fusionCenterPriorFarSingleMinVoxels << '\n';
        std::cout << "fusionCenterPriorFarSingleMinSignal: " << fusionCenterPriorFarSingleMinSignal << '\n';
        std::cout << "fusionCenterPriorFarSinglePositionBlend: " << fusionCenterPriorFarSinglePositionBlend << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleEnabled: " << fusionCenterPriorYoungFarSingleEnabled << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMaxAgeFrames: " << fusionCenterPriorYoungFarSingleMaxAgeFrames << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleRequireLineageParent: " << fusionCenterPriorYoungFarSingleRequireLineageParent << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMinDistance: " << fusionCenterPriorYoungFarSingleMinDistance << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMaxDistance: " << fusionCenterPriorYoungFarSingleMaxDistance << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMinVoxels: " << fusionCenterPriorYoungFarSingleMinVoxels << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMinSignal: " << fusionCenterPriorYoungFarSingleMinSignal << '\n';
        std::cout << "fusionCenterPriorYoungFarSinglePositionBlend: " << fusionCenterPriorYoungFarSinglePositionBlend << '\n';
        std::cout << "fusionCenterPriorYoungFarSinglePreferPositiveZShift: " << fusionCenterPriorYoungFarSinglePreferPositiveZShift << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMinPositiveZShift: " << fusionCenterPriorYoungFarSingleMinPositiveZShift << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleMinExtraZShift: " << fusionCenterPriorYoungFarSingleMinExtraZShift << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleForceReanchorEnabled: " << fusionCenterPriorYoungFarSingleForceReanchorEnabled << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleForceReanchorMinPositiveZShift: " << fusionCenterPriorYoungFarSingleForceReanchorMinPositiveZShift << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterCenterEnabled: " << fusionCenterPriorYoungFarSingleProtectClusterCenterEnabled << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterMinCandidates: " << fusionCenterPriorYoungFarSingleProtectClusterMinCandidates << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterMinVoxels: " << fusionCenterPriorYoungFarSingleProtectClusterMinVoxels << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterMinSignal: " << fusionCenterPriorYoungFarSingleProtectClusterMinSignal << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterMaxDistance: " << fusionCenterPriorYoungFarSingleProtectClusterMaxDistance << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterMinSignalAdvantage: " << fusionCenterPriorYoungFarSingleProtectClusterMinSignalAdvantage << '\n';
        std::cout << "fusionCenterPriorYoungFarSingleProtectClusterMinVoxelRatio: " << fusionCenterPriorYoungFarSingleProtectClusterMinVoxelRatio << '\n';
        std::cout << "fusionCenterPriorModerateAnchorPcaGuardRelaxEnabled: " << fusionCenterPriorModerateAnchorPcaGuardRelaxEnabled << '\n';
        std::cout << "fusionCenterPriorModerateAnchorPcaGuardRelaxMaxDistance: " << fusionCenterPriorModerateAnchorPcaGuardRelaxMaxDistance << '\n';
        std::cout << "fusionCenterPriorModerateAnchorPcaGuardRelaxMinVoxels: " << fusionCenterPriorModerateAnchorPcaGuardRelaxMinVoxels << '\n';
        std::cout << "fusionCenterPriorModerateAnchorPcaGuardRelaxMinSignal: " << fusionCenterPriorModerateAnchorPcaGuardRelaxMinSignal << '\n';
        std::cout << "fusionCenterPriorModerateAnchorPcaGuardRelaxMinShape: " << fusionCenterPriorModerateAnchorPcaGuardRelaxMinShape << '\n';
        std::cout << "fusionSplitPriorEnabled: " << fusionSplitPriorEnabled << '\n';
        std::cout << "fusionSplitPriorSkipRandomSplits: " << fusionSplitPriorSkipRandomSplits << '\n';
        std::cout << "fusionSplitPriorMaxPriorsPerFrame: " << fusionSplitPriorMaxPriorsPerFrame << '\n';
        std::cout << "fusionSplitPriorMaxScore: " << fusionSplitPriorMaxScore << '\n';
        std::cout << "fusionSplitPriorMinVoxels: " << fusionSplitPriorMinVoxels << '\n';
        std::cout << "fusionSplitPriorMinTop10MinusShell: " << fusionSplitPriorMinTop10MinusShell << '\n';
        std::cout << "fusionSplitPriorRoundParentMaxShape: " << fusionSplitPriorRoundParentMaxShape << '\n';
        std::cout << "fusionSplitPriorRoundParentMinSeparationRadiusScale: " << fusionSplitPriorRoundParentMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorElongatedParentRescueEnabled: " << fusionSplitPriorElongatedParentRescueEnabled << '\n';
        std::cout << "fusionSplitPriorElongatedParentMinShape: " << fusionSplitPriorElongatedParentMinShape << '\n';
        std::cout << "fusionSplitPriorElongatedParentMaxScore: " << fusionSplitPriorElongatedParentMaxScore << '\n';
        std::cout << "fusionSplitPriorElongatedParentScoreBonus: " << fusionSplitPriorElongatedParentScoreBonus << '\n';
        std::cout << "fusionSplitPriorElongatedParentMaxNeighborClaimPenalty: " << fusionSplitPriorElongatedParentMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorMidpointWeight: " << fusionSplitPriorMidpointWeight << '\n';
        std::cout << "fusionSplitPriorSeparationPenaltyWeight: " << fusionSplitPriorSeparationPenaltyWeight << '\n';
        std::cout << "fusionSplitPriorSignalBonusWeight: " << fusionSplitPriorSignalBonusWeight << '\n';
        std::cout << "fusionSplitPriorLocalDensityFeatureRadius: " << fusionSplitPriorLocalDensityFeatureRadius << '\n';
        std::cout << "fusionSplitPriorConflictReplacementEnabled: " << fusionSplitPriorConflictReplacementEnabled << '\n';
        std::cout << "fusionSplitPriorConflictCloseParentRadiusScale: " << fusionSplitPriorConflictCloseParentRadiusScale << '\n';
        std::cout << "fusionSplitPriorConflictMinNewSeparationRadiusScale: " << fusionSplitPriorConflictMinNewSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorConflictMinSeparationDrop: " << fusionSplitPriorConflictMinSeparationDrop << '\n';
        std::cout << "fusionSplitPriorConflictMinOldScoreForReplacement: " << fusionSplitPriorConflictMinOldScoreForReplacement << '\n';
        std::cout << "fusionSplitPriorSuppressConflictPenaltiesForAsymmetricClose: " << fusionSplitPriorSuppressConflictPenaltiesForAsymmetricClose << '\n';
        std::cout << "fusionSplitPriorWindowEnabled: " << fusionSplitPriorWindowEnabled << '\n';
        std::cout << "fusionSplitPriorWindowSize: " << fusionSplitPriorWindowSize << '\n';
        std::cout << "fusionSplitPriorWindowMatchDistance: " << fusionSplitPriorWindowMatchDistance << '\n';
        std::cout << "fusionSplitPriorWindowMatchDistancePerFrame: " << fusionSplitPriorWindowMatchDistancePerFrame << '\n';
        std::cout << "fusionSplitPriorWindowDaughterSupportBonus: " << fusionSplitPriorWindowDaughterSupportBonus << '\n';
        std::cout << "fusionSplitPriorWindowMissingDaughterPenalty: " << fusionSplitPriorWindowMissingDaughterPenalty << '\n';
        std::cout << "fusionSplitPriorWindowParentPersistencePenalty: " << fusionSplitPriorWindowParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorWindowBalancedDaughterBonus: " << fusionSplitPriorWindowBalancedDaughterBonus << '\n';
        std::cout << "fusionSplitPriorWindowBalancedMinParentDistanceBalance: " << fusionSplitPriorWindowBalancedMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWindowPairMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealWindowPairMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWindowPairMaxScore: " << fusionSplitPriorCleanTwoRealWindowPairMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementRescueEnabled: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoEnabled: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentShape: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinSeparation: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinSeparation << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinFarParentDistance: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinFarParentDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementPreVetoMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMinWindowBoth: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowMissing: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowParentPersists: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementAllowPartialFutureWithParentPersistence: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementAllowPartialFutureWithParentPersistence << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxScore: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxAnchorScoreDelta: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxAnchorScoreDelta << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMinVoxels: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSignal: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMinNearParentDistance: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMinNearParentDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSeparationRadiusScale: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorReplacementSelectionBonus: " << fusionSplitPriorCleanTwoRealParentAnchorReplacementSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementEnabled: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxParentDistanceBalance: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxNearParentDistance: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxNearParentDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinFarParentDistance: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinFarParentDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSeparationRadiusScale: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinVoxels: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSignal: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxScore: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementSelectionBonus: " << fusionSplitPriorCleanTwoRealParentAnchorContinuationReplacementSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceSelectorEnabled: " << fusionSplitPriorCompositeEvidenceSelectorEnabled << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMinWindowBoth: " << fusionSplitPriorCompositeEvidenceMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxWindowMissing: " << fusionSplitPriorCompositeEvidenceMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxWindowParentPersists: " << fusionSplitPriorCompositeEvidenceMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMinWeakVoxels: " << fusionSplitPriorCompositeEvidenceMinWeakVoxels << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMinStrongVoxels: " << fusionSplitPriorCompositeEvidenceMinStrongVoxels << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMinWeakSignal: " << fusionSplitPriorCompositeEvidenceMinWeakSignal << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMinStrongSignal: " << fusionSplitPriorCompositeEvidenceMinStrongSignal << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMinSeparationRadiusScale: " << fusionSplitPriorCompositeEvidenceMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxMidpointDistance: " << fusionSplitPriorCompositeEvidenceMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxRankingSoftPenalty: " << fusionSplitPriorCompositeEvidenceMaxRankingSoftPenalty << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxNeighborPenalty: " << fusionSplitPriorCompositeEvidenceMaxNeighborPenalty << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxParentPersistencePenalty: " << fusionSplitPriorCompositeEvidenceMaxParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxContinuationPenalty: " << fusionSplitPriorCompositeEvidenceMaxContinuationPenalty << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceMaxScore: " << fusionSplitPriorCompositeEvidenceMaxScore << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceSelectionBonus: " << fusionSplitPriorCompositeEvidenceSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCompositeEvidenceRespectDuplicateGuardsEnabled: " << fusionSplitPriorCompositeEvidenceRespectDuplicateGuardsEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipProtectionEnabled: " << fusionSplitPriorParentAnchorOwnershipProtectionEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipMinWindowBoth: " << fusionSplitPriorParentAnchorOwnershipMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipMaxWindowMissing: " << fusionSplitPriorParentAnchorOwnershipMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipMaxWindowParentPersists: " << fusionSplitPriorParentAnchorOwnershipMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipMinVoxels: " << fusionSplitPriorParentAnchorOwnershipMinVoxels << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipMinSignal: " << fusionSplitPriorParentAnchorOwnershipMinSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipMaxScore: " << fusionSplitPriorParentAnchorOwnershipMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorOwnershipPenalty: " << fusionSplitPriorParentAnchorOwnershipPenalty << '\n';
        std::cout << "fusionSplitPriorWindowBackedConflictSelectionBonus: " << fusionSplitPriorWindowBackedConflictSelectionBonus << '\n';
        std::cout << "fusionSplitPriorWindowBalancedMinNearParentRadiusScale: " << fusionSplitPriorWindowBalancedMinNearParentRadiusScale << '\n';
        std::cout << "fusionSplitPriorWindowHighConfidenceMaxOverlapCostFraction: " << fusionSplitPriorWindowHighConfidenceMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorRejectPartialParentPersistCompactDuplicate: " << fusionSplitPriorRejectPartialParentPersistCompactDuplicate << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMinWindowBoth: " << fusionSplitPriorPartialParentPersistCompactMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMaxWindowMissing: " << fusionSplitPriorPartialParentPersistCompactMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMinWindowParentPersists: " << fusionSplitPriorPartialParentPersistCompactMinWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMaxSeparation: " << fusionSplitPriorPartialParentPersistCompactMaxSeparation << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMinParentDistanceBalance: " << fusionSplitPriorPartialParentPersistCompactMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMaxParentShape: " << fusionSplitPriorPartialParentPersistCompactMaxParentShape << '\n';
        std::cout << "fusionSplitPriorPartialParentPersistCompactMaxScore: " << fusionSplitPriorPartialParentPersistCompactMaxScore << '\n';
        std::cout << "fusionSplitPriorRankingSoftGateEnabled: " << fusionSplitPriorRankingSoftGateEnabled << '\n';
        std::cout << "fusionSplitPriorRankingSoftSeparationPenalty: " << fusionSplitPriorRankingSoftSeparationPenalty << '\n';
        std::cout << "fusionSplitPriorRankingSoftMidpointPenalty: " << fusionSplitPriorRankingSoftMidpointPenalty << '\n';
        std::cout << "fusionSplitPriorRankingSoftScorePenalty: " << fusionSplitPriorRankingSoftScorePenalty << '\n';
        std::cout << "fusionSplitPriorRankingSoftNeighborPenalty: " << fusionSplitPriorRankingSoftNeighborPenalty << '\n';
        std::cout << "fusionSplitPriorGlobalSelectMaxCost: " << fusionSplitPriorGlobalSelectMaxCost << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationRescueEnabled: " << fusionSplitPriorEarlyLargeSeparationRescueEnabled << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationMinLateralSeparation: " << fusionSplitPriorEarlyLargeSeparationMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationMinParentShape: " << fusionSplitPriorEarlyLargeSeparationMinParentShape << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationSoftScoreSelectionEnabled: " << fusionSplitPriorEarlyLargeSeparationSoftScoreSelectionEnabled << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationSoftMaxScore: " << fusionSplitPriorEarlyLargeSeparationSoftMaxScore << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationSelectionBonus: " << fusionSplitPriorEarlyLargeSeparationSelectionBonus << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationStrictBalanceAfterFrame: " << fusionSplitPriorEarlyLargeSeparationStrictBalanceAfterFrame << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationMaxParentDistanceBalanceAfterFrame: " << fusionSplitPriorEarlyLargeSeparationMaxParentDistanceBalanceAfterFrame << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationAssignBeyondCatchEnabled: " << fusionSplitPriorEarlyLargeSeparationAssignBeyondCatchEnabled << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationAssignMaxParentDistance: " << fusionSplitPriorEarlyLargeSeparationAssignMaxParentDistance << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationAssignMinVoxels: " << fusionSplitPriorEarlyLargeSeparationAssignMinVoxels << '\n';
        std::cout << "fusionSplitPriorEarlyLargeSeparationAssignMinSignal: " << fusionSplitPriorEarlyLargeSeparationAssignMinSignal << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowRescueEnabled: " << fusionSplitPriorCurrentFrameNoWindowRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowRescueMaxFrame: " << fusionSplitPriorCurrentFrameNoWindowRescueMaxFrame << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparation: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparation << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparationRadiusScale: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinLateralSeparation: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentShape: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentShape << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentDistanceBalance: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMaxParentDistanceBalance: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMaxMidpointDistance: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakVoxels: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakVoxels << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakSignal: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinWeakSignal << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMinStrongSignal: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMinStrongSignal << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealMaxScore: " << fusionSplitPriorCurrentFrameNoWindowTwoRealMaxScore << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowTwoRealSelectionBonus: " << fusionSplitPriorCurrentFrameNoWindowTwoRealSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorEnabled: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorEnabled << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMinParentShape: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMinParentShape << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMinLateralSeparation: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMinSeparationRadiusScale: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealVoxels: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealSignal: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMinRealSignal << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxZDominance: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxZDominance << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxMidpointDistance: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxScore: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxScore << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorSelectionBonus: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxTotalWorsening: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxTotalWorsening << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxImageWorsening: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxImageWorsening << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxBridgeValleyRatio: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxSoftPenaltyFraction: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorMaxSoftPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorCurrentFrameNoWindowParentAnchorRequireBridgePreviewStrong: " << fusionSplitPriorCurrentFrameNoWindowParentAnchorRequireBridgePreviewStrong << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalSelectableEnabled: " << fusionSplitPriorEarlyCloseDaughterTemporalSelectableEnabled << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalRequireBridgePreviewWeak: " << fusionSplitPriorEarlyCloseDaughterTemporalRequireBridgePreviewWeak << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxFrame: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxFrame << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxCells: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxCells << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinSeparation: " << fusionSplitPriorEarlyCloseDaughterTemporalMinSeparation << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxSeparation: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxSeparation << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinLateralSeparation: " << fusionSplitPriorEarlyCloseDaughterTemporalMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxZDominance: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxZDominance << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxMidpointDistance: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinParentShape: " << fusionSplitPriorEarlyCloseDaughterTemporalMinParentShape << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinParentDistanceBalance: " << fusionSplitPriorEarlyCloseDaughterTemporalMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxParentDistanceBalance: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinWindowBoth: " << fusionSplitPriorEarlyCloseDaughterTemporalMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowMissing: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowParentPersists: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinWeakVoxels: " << fusionSplitPriorEarlyCloseDaughterTemporalMinWeakVoxels << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinStrongVoxels: " << fusionSplitPriorEarlyCloseDaughterTemporalMinStrongVoxels << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinWeakSignal: " << fusionSplitPriorEarlyCloseDaughterTemporalMinWeakSignal << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMinStrongSignal: " << fusionSplitPriorEarlyCloseDaughterTemporalMinStrongSignal << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxNeighborClaimPenalty: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxContinuationClaimPenalty: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxContinuationClaimPenalty << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxParentPersistencePenalty: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxRankingSoftPenalty: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxRankingSoftPenalty << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalMaxScore: " << fusionSplitPriorEarlyCloseDaughterTemporalMaxScore << '\n';
        std::cout << "fusionSplitPriorEarlyCloseDaughterTemporalSelectionBonus: " << fusionSplitPriorEarlyCloseDaughterTemporalSelectionBonus << '\n';
        std::cout << "fusionSplitPriorBridgePreviewEnabled: " << fusionSplitPriorBridgePreviewEnabled << '\n';
        std::cout << "fusionSplitPriorBridgePreviewMaxFrame: " << fusionSplitPriorBridgePreviewMaxFrame << '\n';
        std::cout << "fusionSplitPriorBridgePreviewMaxCells: " << fusionSplitPriorBridgePreviewMaxCells << '\n';
        std::cout << "fusionSplitPriorBridgePreviewCrossRadius: " << fusionSplitPriorBridgePreviewCrossRadius << '\n';
        std::cout << "fusionSplitPriorBridgePreviewMinVoxelsPerSlab: " << fusionSplitPriorBridgePreviewMinVoxelsPerSlab << '\n';
        std::cout << "fusionSplitPriorBridgePreviewStrongMaxValleyRatio: " << fusionSplitPriorBridgePreviewStrongMaxValleyRatio << '\n';
        std::cout << "fusionSplitPriorBridgePreviewWeakMaxValleyRatio: " << fusionSplitPriorBridgePreviewWeakMaxValleyRatio << '\n';
        std::cout << "fusionSplitPriorBridgePreviewMinEdgeBrightness: " << fusionSplitPriorBridgePreviewMinEdgeBrightness << '\n';
        std::cout << "fusionSplitPriorBridgePreviewCollapsedPairSelectionBonus: " << fusionSplitPriorBridgePreviewCollapsedPairSelectionBonus << '\n';
        std::cout << "fusionSplitPriorBridgePreviewSelectionBonus: " << fusionSplitPriorBridgePreviewSelectionBonus << '\n';
        std::cout << "fusionSplitPriorBridgePreviewSelectableRequireNoWindowSupport: " << fusionSplitPriorBridgePreviewSelectableRequireNoWindowSupport << '\n';
        std::cout << "fusionSplitPriorBridgePreviewRejectParentPersistingPartialWindow: " << fusionSplitPriorBridgePreviewRejectParentPersistingPartialWindow << '\n';
        std::cout << "fusionSplitPriorTemporalRepairEnabled: " << fusionSplitPriorTemporalRepairEnabled << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMinWindowBoth: " << fusionSplitPriorTemporalRepairMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxWindowMissing: " << fusionSplitPriorTemporalRepairMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxWindowParentPersists: " << fusionSplitPriorTemporalRepairMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMinSeparation: " << fusionSplitPriorTemporalRepairMinSeparation << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMinSeparationRadiusScale: " << fusionSplitPriorTemporalRepairMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxParentDistance: " << fusionSplitPriorTemporalRepairMaxParentDistance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairParentRadiusScale: " << fusionSplitPriorTemporalRepairParentRadiusScale << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxCandidateSeparation: " << fusionSplitPriorTemporalRepairMaxCandidateSeparation << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxCandidateSeparationRadiusScale: " << fusionSplitPriorTemporalRepairMaxCandidateSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMinParentDistanceBalance: " << fusionSplitPriorTemporalRepairMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMinNearParentDistance: " << fusionSplitPriorTemporalRepairMinNearParentDistance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxScore: " << fusionSplitPriorTemporalRepairMaxScore << '\n';
        std::cout << "fusionSplitPriorTemporalRepairSelectionBonus: " << fusionSplitPriorTemporalRepairSelectionBonus << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxNeighborClaimPenalty: " << fusionSplitPriorTemporalRepairMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMaxContinuationClaimSoftPenalty: " << fusionSplitPriorTemporalRepairMaxContinuationClaimSoftPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairRejectClaimBlockers: " << fusionSplitPriorTemporalRepairRejectClaimBlockers << '\n';
        std::cout << "fusionSplitPriorTemporalRepairStrongMinVoxels: " << fusionSplitPriorTemporalRepairStrongMinVoxels << '\n';
        std::cout << "fusionSplitPriorTemporalRepairStrongMinSignal: " << fusionSplitPriorTemporalRepairStrongMinSignal << '\n';
        std::cout << "fusionSplitPriorTemporalRepairCatchStrongEvidenceEnabled: " << fusionSplitPriorTemporalRepairCatchStrongEvidenceEnabled << '\n';
        std::cout << "fusionSplitPriorTemporalRepairCatchStrongMinVoxels: " << fusionSplitPriorTemporalRepairCatchStrongMinVoxels << '\n';
        std::cout << "fusionSplitPriorTemporalRepairCatchStrongMinSignal: " << fusionSplitPriorTemporalRepairCatchStrongMinSignal << '\n';
        std::cout << "fusionSplitPriorTemporalRepairCatchStrongMinParentShape: " << fusionSplitPriorTemporalRepairCatchStrongMinParentShape << '\n';
        std::cout << "fusionSplitPriorTemporalRepairCatchStrongMaxRankingSoftPenalty: " << fusionSplitPriorTemporalRepairCatchStrongMaxRankingSoftPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairCatchStrongScoreBonus: " << fusionSplitPriorTemporalRepairCatchStrongScoreBonus << '\n';
        std::cout << "fusionSplitPriorDebugTemporalCatchPairRejectsEnabled: " << fusionSplitPriorDebugTemporalCatchPairRejectsEnabled << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralRescueEnabled: " << fusionSplitPriorPartialWindowWideLateralRescueEnabled << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinWindowBoth: " << fusionSplitPriorPartialWindowWideLateralMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxWindowMissing: " << fusionSplitPriorPartialWindowWideLateralMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxParentPersists: " << fusionSplitPriorPartialWindowWideLateralMaxParentPersists << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinParentShape: " << fusionSplitPriorPartialWindowWideLateralMinParentShape << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinSeparation: " << fusionSplitPriorPartialWindowWideLateralMinSeparation << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinLateralSeparation: " << fusionSplitPriorPartialWindowWideLateralMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxZDominance: " << fusionSplitPriorPartialWindowWideLateralMaxZDominance << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxMidpointDistance: " << fusionSplitPriorPartialWindowWideLateralMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinParentDistanceBalance: " << fusionSplitPriorPartialWindowWideLateralMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinVoxels: " << fusionSplitPriorPartialWindowWideLateralMinVoxels << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMinSignal: " << fusionSplitPriorPartialWindowWideLateralMinSignal << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxScore: " << fusionSplitPriorPartialWindowWideLateralMaxScore << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxRankingSoftPenalty: " << fusionSplitPriorPartialWindowWideLateralMaxRankingSoftPenalty << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxNeighborClaimPenalty: " << fusionSplitPriorPartialWindowWideLateralMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralMaxContinuationClaimPenalty: " << fusionSplitPriorPartialWindowWideLateralMaxContinuationClaimPenalty << '\n';
        std::cout << "fusionSplitPriorPartialWindowWideLateralSelectionBonus: " << fusionSplitPriorPartialWindowWideLateralSelectionBonus << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairRescueEnabled: " << fusionSplitPriorLateWideTwoRealPairRescueEnabled << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinLiveCells: " << fusionSplitPriorLateWideTwoRealPairMinLiveCells << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinWindowBoth: " << fusionSplitPriorLateWideTwoRealPairMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMaxWindowMissing: " << fusionSplitPriorLateWideTwoRealPairMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMaxWindowParentPersists: " << fusionSplitPriorLateWideTwoRealPairMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMaxSeparation: " << fusionSplitPriorLateWideTwoRealPairMaxSeparation << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMaxSeparationRadiusScale: " << fusionSplitPriorLateWideTwoRealPairMaxSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinLateralSeparation: " << fusionSplitPriorLateWideTwoRealPairMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMaxZDominance: " << fusionSplitPriorLateWideTwoRealPairMaxZDominance << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMaxMidpointDistance: " << fusionSplitPriorLateWideTwoRealPairMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinParentDistanceBalance: " << fusionSplitPriorLateWideTwoRealPairMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinParentShape: " << fusionSplitPriorLateWideTwoRealPairMinParentShape << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinVoxels: " << fusionSplitPriorLateWideTwoRealPairMinVoxels << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairMinSignal: " << fusionSplitPriorLateWideTwoRealPairMinSignal << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairSeparationPenaltyWeight: " << fusionSplitPriorLateWideTwoRealPairSeparationPenaltyWeight << '\n';
        std::cout << "fusionSplitPriorLateWideTwoRealPairSelectionBonus: " << fusionSplitPriorLateWideTwoRealPairSelectionBonus << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementRescueEnabled: " << fusionSplitPriorPartialWindowZReplacementRescueEnabled << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinParentShape: " << fusionSplitPriorPartialWindowZReplacementMinParentShape << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinSeparation: " << fusionSplitPriorPartialWindowZReplacementMinSeparation << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinLateralSeparation: " << fusionSplitPriorPartialWindowZReplacementMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMaxZDominance: " << fusionSplitPriorPartialWindowZReplacementMaxZDominance << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMaxMidpointDistance: " << fusionSplitPriorPartialWindowZReplacementMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinParentDistanceBalance: " << fusionSplitPriorPartialWindowZReplacementMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinVoxels: " << fusionSplitPriorPartialWindowZReplacementMinVoxels << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinSignal: " << fusionSplitPriorPartialWindowZReplacementMinSignal << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMaxScore: " << fusionSplitPriorPartialWindowZReplacementMaxScore << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinZSeparation: " << fusionSplitPriorPartialWindowZReplacementMinZSeparation << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementMinVoxelRatio: " << fusionSplitPriorPartialWindowZReplacementMinVoxelRatio << '\n';
        std::cout << "fusionSplitPriorPartialWindowZReplacementSelectionBonus: " << fusionSplitPriorPartialWindowZReplacementSelectionBonus << '\n';
        std::cout << "fusionSplitPriorRejectWeakParentAnchoredOneRealEnabled: " << fusionSplitPriorRejectWeakParentAnchoredOneRealEnabled << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredOneRealMinVoxels: " << fusionSplitPriorWeakParentAnchoredOneRealMinVoxels << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredOneRealMinSignal: " << fusionSplitPriorWeakParentAnchoredOneRealMinSignal << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredOneRealMinSeparationRadiusScale: " << fusionSplitPriorWeakParentAnchoredOneRealMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredOneRealMaxZDominance: " << fusionSplitPriorWeakParentAnchoredOneRealMaxZDominance << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredOneRealMinLateralSeparation: " << fusionSplitPriorWeakParentAnchoredOneRealMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassEnabled: " << fusionSplitPriorWeakParentAnchoredPartialBypassEnabled << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMinParentShape: " << fusionSplitPriorWeakParentAnchoredPartialBypassMinParentShape << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMaxScore: " << fusionSplitPriorWeakParentAnchoredPartialBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMinRealVoxels: " << fusionSplitPriorWeakParentAnchoredPartialBypassMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMinRealSignal: " << fusionSplitPriorWeakParentAnchoredPartialBypassMinRealSignal << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMinWindowBoth: " << fusionSplitPriorWeakParentAnchoredPartialBypassMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowMissing: " << fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowParentPersists: " << fusionSplitPriorWeakParentAnchoredPartialBypassMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMinSeparationRadiusScale: " << fusionSplitPriorWeakParentAnchoredPartialBypassMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMinLateralSeparation: " << fusionSplitPriorWeakParentAnchoredPartialBypassMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMaxZDominance: " << fusionSplitPriorWeakParentAnchoredPartialBypassMaxZDominance << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredPartialBypassMaxMidpointDistance: " << fusionSplitPriorWeakParentAnchoredPartialBypassMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassEnabled: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassEnabled << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinParentShape: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinParentShape << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxScore: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealVoxels: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealSignal: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinRealSignal << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinWindowBoth: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowMissing: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowParentPersists: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinSeparationRadiusScale: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinFarDistance: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinFarDistance << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinLateralSeparation: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxZDominance: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxZDominance << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxMidpointDistance: " << fusionSplitPriorWeakParentAnchoredNegativeWindowBypassMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorRejectTightCleanWindowInternalPairEnabled: " << fusionSplitPriorRejectTightCleanWindowInternalPairEnabled << '\n';
        std::cout << "fusionSplitPriorTightCleanWindowInternalMinSeparationRadiusScale: " << fusionSplitPriorTightCleanWindowInternalMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorTightCleanWindowInternalMinMidpointRadiusScale: " << fusionSplitPriorTightCleanWindowInternalMinMidpointRadiusScale << '\n';
        std::cout << "fusionSplitPriorTightCleanWindowInternalMaxBalancedBonus: " << fusionSplitPriorTightCleanWindowInternalMaxBalancedBonus << '\n';
        std::cout << "fusionSplitPriorTightCleanWindowInternalMaxNeighborClaimPenalty: " << fusionSplitPriorTightCleanWindowInternalMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorRejectWeakBalancedCleanWindowPairEnabled: " << fusionSplitPriorRejectWeakBalancedCleanWindowPairEnabled << '\n';
        std::cout << "fusionSplitPriorWeakBalancedCleanWindowMinBonus: " << fusionSplitPriorWeakBalancedCleanWindowMinBonus << '\n';
        std::cout << "fusionSplitPriorWeakBalancedCleanWindowMinVoxels: " << fusionSplitPriorWeakBalancedCleanWindowMinVoxels << '\n';
        std::cout << "fusionSplitPriorWeakBalancedCleanWindowMinSignal: " << fusionSplitPriorWeakBalancedCleanWindowMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassEnabled: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxParentShape: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSeparation: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSeparation << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSignal: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxScore: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxRawScore: " << fusionSplitPriorCleanTwoRealWeakBalancedBypassMaxRawScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryBypassEnabled: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryBypassEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxParentShape: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinSeparation: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinSeparation << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinVoxels: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinWeakSignal: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinWeakSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinStrongSignal: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMinStrongSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxScore: " << fusionSplitPriorCleanTwoRealWeakBalancedNegativeGeometryMaxScore << '\n';
        std::cout << "fusionSplitPriorTemporalRepairStrongMaxNeighborClaimPenalty: " << fusionSplitPriorTemporalRepairStrongMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalRepairStrongMinParentDistanceBalance: " << fusionSplitPriorTemporalRepairStrongMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairStrongAsymmetryBalance: " << fusionSplitPriorTemporalRepairStrongAsymmetryBalance << '\n';
        std::cout << "fusionSplitPriorTemporalRepairMinParentAgeFrames: " << fusionSplitPriorTemporalRepairMinParentAgeFrames << '\n';
        std::cout << "fusionSplitPriorMinParentAgeFrames: " << fusionSplitPriorMinParentAgeFrames << '\n';
        std::cout << "fusionSplitPriorTreatInitialCellsAsNew: " << fusionSplitPriorTreatInitialCellsAsNew << '\n';
        std::cout << "fusionTemporalCenterRepairEnabled: " << fusionTemporalCenterRepairEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairMinDistance: " << fusionTemporalCenterRepairMinDistance << '\n';
        std::cout << "fusionTemporalCenterRepairMaxDistance: " << fusionTemporalCenterRepairMaxDistance << '\n';
        std::cout << "fusionTemporalCenterRepairMinWindowSupport: " << fusionTemporalCenterRepairMinWindowSupport << '\n';
        std::cout << "fusionTemporalCenterRepairMaxOldWindowSupport: " << fusionTemporalCenterRepairMaxOldWindowSupport << '\n';
        std::cout << "fusionTemporalCenterRepairMinWindowDistanceGain: " << fusionTemporalCenterRepairMinWindowDistanceGain << '\n';
        std::cout << "fusionTemporalCenterRepairClaimMargin: " << fusionTemporalCenterRepairClaimMargin << '\n';
        std::cout << "fusionTemporalCenterRepairMinCellAgeFrames: " << fusionTemporalCenterRepairMinCellAgeFrames << '\n';
        std::cout << "fusionTemporalCenterRepairOldSupportedMinVoxels: " << fusionTemporalCenterRepairOldSupportedMinVoxels << '\n';
        std::cout << "fusionTemporalCenterRepairOldSupportedMinSignal: " << fusionTemporalCenterRepairOldSupportedMinSignal << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorReanchorEnabled: " << fusionTemporalCenterRepairParentAnchorReanchorEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorReanchorMinShape: " << fusionTemporalCenterRepairParentAnchorReanchorMinShape << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorReanchorMinDistance: " << fusionTemporalCenterRepairParentAnchorReanchorMinDistance << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackEnabled: " << fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMinZDominance: " << fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMinZDominance << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMaxLateralMove: " << fusionTemporalCenterRepairParentAnchorPreserveOldSupportedZStackMaxLateralMove << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeReanchorEnabled: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeReanchorEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMinShape: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMinShape << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMinVoxels: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMinVoxels << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMinSignal: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMinSignal << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMinWindowBoth: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMinWindowBoth << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowMissing: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowMissing << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowParentPersists: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxWindowParentPersists << '\n';
        std::cout << "fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxScore: " << fusionTemporalCenterRepairParentAnchorStrongLowShapeMaxScore << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorEnabled: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorMinWindowBoth: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorMinWindowBoth << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowMissing: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowMissing << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowParentPersists: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxWindowParentPersists << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorMinVoxels: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorMinVoxels << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorMinSignal: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorMinSignal << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxScore: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorMaxScore << '\n';
        std::cout << "fusionTemporalCenterRepairSplitPriorTemporalAnchorScoreBonus: " << fusionTemporalCenterRepairSplitPriorTemporalAnchorScoreBonus << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentSplitReanchorEnabled: " << fusionTemporalCenterRepairSameParentSplitReanchorEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentSplitMinDistance: " << fusionTemporalCenterRepairSameParentSplitMinDistance << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentSplitMinVoxels: " << fusionTemporalCenterRepairSameParentSplitMinVoxels << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentSplitMinSignal: " << fusionTemporalCenterRepairSameParentSplitMinSignal << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentSplitMinWindowSupport: " << fusionTemporalCenterRepairSameParentSplitMinWindowSupport << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentRequireSupportGainWhenOldSupported: " << fusionTemporalCenterRepairSameParentRequireSupportGainWhenOldSupported << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationEnabled: " << fusionTemporalCenterRepairWeakSameParentContinuationEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationMinVoxels: " << fusionTemporalCenterRepairWeakSameParentContinuationMinVoxels << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationMinSignal: " << fusionTemporalCenterRepairWeakSameParentContinuationMinSignal << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationMinWindowSupport: " << fusionTemporalCenterRepairWeakSameParentContinuationMinWindowSupport << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationMaxMove: " << fusionTemporalCenterRepairWeakSameParentContinuationMaxMove << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportBypassEnabled: " << fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportBypassEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportMargin: " << fusionTemporalCenterRepairWeakSameParentContinuationNearMinMoveOldSupportMargin << '\n';
        std::cout << "fusionTemporalCenterRepairWeakSameParentContinuationOwnSupportBypassEnabled: " << fusionTemporalCenterRepairWeakSameParentContinuationOwnSupportBypassEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardGuardEnabled: " << fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardGuardEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMinZShift: " << fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMinZShift << '\n';
        std::cout << "fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMaxSignal: " << fusionTemporalCenterRepairWeakOwnSupportNoGainDownwardMaxSignal << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentCloserFutureOverrideEnabled: " << fusionTemporalCenterRepairSameParentCloserFutureOverrideEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairSameParentCloserFutureOverrideMinGain: " << fusionTemporalCenterRepairSameParentCloserFutureOverrideMinGain << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingClaimOverrideEnabled: " << fusionTemporalCenterRepairSiblingClaimOverrideEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterReanchorEnabled: " << fusionTemporalCenterRepairSiblingSharedCenterReanchorEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMinLiveCells: " << fusionTemporalCenterRepairSiblingSharedCenterMinLiveCells << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMaxAgeFrames: " << fusionTemporalCenterRepairSiblingSharedCenterMaxAgeFrames << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMaxCloserDistance: " << fusionTemporalCenterRepairSiblingSharedCenterMaxCloserDistance << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMinFarDistance: " << fusionTemporalCenterRepairSiblingSharedCenterMinFarDistance << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMaxFarDistance: " << fusionTemporalCenterRepairSiblingSharedCenterMaxFarDistance << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMinSiblingSeparation: " << fusionTemporalCenterRepairSiblingSharedCenterMinSiblingSeparation << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMaxBetweenSlack: " << fusionTemporalCenterRepairSiblingSharedCenterMaxBetweenSlack << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMinVoxels: " << fusionTemporalCenterRepairSiblingSharedCenterMinVoxels << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterMinSignal: " << fusionTemporalCenterRepairSiblingSharedCenterMinSignal << '\n';
        std::cout << "fusionTemporalCenterRepairSiblingSharedCenterScoreBonus: " << fusionTemporalCenterRepairSiblingSharedCenterScoreBonus << '\n';
        std::cout << "fusionTemporalCenterRepairProtectedFutureOwnerReanchorEnabled: " << fusionTemporalCenterRepairProtectedFutureOwnerReanchorEnabled << '\n';
        std::cout << "fusionSplitRejectCompensateWithSameParentCenterEnabled: " << fusionSplitRejectCompensateWithSameParentCenterEnabled << '\n';
        std::cout << "fusionSplitRejectCompensateWithSameParentCenterMinDistance: " << fusionSplitRejectCompensateWithSameParentCenterMinDistance << '\n';
        std::cout << "fusionSplitRejectCompensateWithSameParentCenterMaxDistance: " << fusionSplitRejectCompensateWithSameParentCenterMaxDistance << '\n';
        std::cout << "fusionSplitRejectCompensateWithSameParentCenterMinVoxels: " << fusionSplitRejectCompensateWithSameParentCenterMinVoxels << '\n';
        std::cout << "fusionSplitRejectCompensateWithSameParentCenterMinSignal: " << fusionSplitRejectCompensateWithSameParentCenterMinSignal << '\n';
        std::cout << "fusionSplitRejectCompensateWithSameParentCenterBlend: " << fusionSplitRejectCompensateWithSameParentCenterBlend << '\n';
        std::cout << "fusionSplitPriorParentAnchorMinShape: " << fusionSplitPriorParentAnchorMinShape << '\n';
        std::cout << "fusionSplitPriorContinuationClaimGuardEnabled: " << fusionSplitPriorContinuationClaimGuardEnabled << '\n';
        std::cout << "fusionSplitPriorContinuationClaimRadiusScale: " << fusionSplitPriorContinuationClaimRadiusScale << '\n';
        std::cout << "fusionSplitPriorContinuationClaimTieMargin: " << fusionSplitPriorContinuationClaimTieMargin << '\n';
        std::cout << "fusionSplitPriorContinuationClaimCloseParentRadiusScale: " << fusionSplitPriorContinuationClaimCloseParentRadiusScale << '\n';
        std::cout << "fusionSplitPriorContinuationClaimCloseParentPenalty: " << fusionSplitPriorContinuationClaimCloseParentPenalty << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationCandidateEnabled: " << fusionSplitPriorProtectFutureContinuationCandidateEnabled << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMinDistance: " << fusionSplitPriorProtectFutureContinuationMinDistance << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMaxDistance: " << fusionSplitPriorProtectFutureContinuationMaxDistance << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMinOldNearestCurrentDistance: " << fusionSplitPriorProtectFutureContinuationMinOldNearestCurrentDistance << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMinOldWindowSupport: " << fusionSplitPriorProtectFutureContinuationMinOldWindowSupport << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMinCenterWindowSupport: " << fusionSplitPriorProtectFutureContinuationMinCenterWindowSupport << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMinVoxels: " << fusionSplitPriorProtectFutureContinuationMinVoxels << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationMinSignal: " << fusionSplitPriorProtectFutureContinuationMinSignal << '\n';
        std::cout << "fusionSplitPriorProtectFutureContinuationPenalty: " << fusionSplitPriorProtectFutureContinuationPenalty << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealGuardEnabled: " << fusionSplitPriorLateZContinuationStealGuardEnabled << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMinLiveCells: " << fusionSplitPriorLateZContinuationStealMinLiveCells << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMaxSeedLateralSeparation: " << fusionSplitPriorLateZContinuationStealMaxSeedLateralSeparation << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMinSeedZDominance: " << fusionSplitPriorLateZContinuationStealMinSeedZDominance << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMaxParentDistanceBalance: " << fusionSplitPriorLateZContinuationStealMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMaxMidpointRadiusScale: " << fusionSplitPriorLateZContinuationStealMaxMidpointRadiusScale << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMaxOtherDistance: " << fusionSplitPriorLateZContinuationStealMaxOtherDistance << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealOtherRadiusScale: " << fusionSplitPriorLateZContinuationStealOtherRadiusScale << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMaxParentAdvantage: " << fusionSplitPriorLateZContinuationStealMaxParentAdvantage << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealMinCandidateWindowSupport: " << fusionSplitPriorLateZContinuationStealMinCandidateWindowSupport << '\n';
        std::cout << "fusionSplitPriorLateZContinuationStealPenalty: " << fusionSplitPriorLateZContinuationStealPenalty << '\n';
        std::cout << "fusionSplitPriorProtectedFutureOwnerAssignmentEnabled: " << fusionSplitPriorProtectedFutureOwnerAssignmentEnabled << '\n';
        std::cout << "fusionSplitPriorAllowWindowBackedDuplicateHandoff: " << fusionSplitPriorAllowWindowBackedDuplicateHandoff << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanFutureDriftRescueMinImageGain: " << fusionSplitPriorParentAnchorCleanFutureDriftRescueMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorRejectReanchorMinImageGain: " << fusionSplitPriorParentAnchorRejectReanchorMinImageGain << '\n';
        std::cout << "fusionSplitPriorDuplicateHandoffMinContinuationPenalty: " << fusionSplitPriorDuplicateHandoffMinContinuationPenalty << '\n';
        std::cout << "fusionSplitPriorDuplicateHandoffNormLimit: " << fusionSplitPriorDuplicateHandoffNormLimit << '\n';
        std::cout << "fusionSplitPriorDuplicateHandoffDistanceLimit: " << fusionSplitPriorDuplicateHandoffDistanceLimit << '\n';
        std::cout << "fusionStaleContinuationPruneEnabled: " << fusionStaleContinuationPruneEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneMaxCurrentDistance: " << fusionStaleContinuationPruneMaxCurrentDistance << '\n';
        std::cout << "fusionStaleContinuationPruneMaxFutureSupport: " << fusionStaleContinuationPruneMaxFutureSupport << '\n';
        std::cout << "fusionStaleContinuationPruneMinCellAgeFrames: " << fusionStaleContinuationPruneMinCellAgeFrames << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorParentAnchorOneRealEnabled: " << fusionStaleContinuationPruneReanchorParentAnchorOneRealEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorMinWindowBoth: " << fusionStaleContinuationPruneReanchorMinWindowBoth << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorMaxWindowMissing: " << fusionStaleContinuationPruneReanchorMaxWindowMissing << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorMaxWindowParentPersists: " << fusionStaleContinuationPruneReanchorMaxWindowParentPersists << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorMinVoxels: " << fusionStaleContinuationPruneReanchorMinVoxels << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorMinSignal: " << fusionStaleContinuationPruneReanchorMinSignal << '\n';
        std::cout << "fusionStaleContinuationPruneReanchorMinMove: " << fusionStaleContinuationPruneReanchorMinMove << '\n';
        std::cout << "fusionStaleContinuationPruneLowQualityEnabled: " << fusionStaleContinuationPruneLowQualityEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneLowQualityMaxBrightness: " << fusionStaleContinuationPruneLowQualityMaxBrightness << '\n';
        std::cout << "fusionStaleContinuationPruneLowQualityMaxMajorRadius: " << fusionStaleContinuationPruneLowQualityMaxMajorRadius << '\n';
        std::cout << "fusionStaleContinuationPruneLowQualityMaxMinorRadius: " << fusionStaleContinuationPruneLowQualityMaxMinorRadius << '\n';
        std::cout << "fusionStaleContinuationPruneLowQualityMaxCellAgeFrames: " << fusionStaleContinuationPruneLowQualityMaxCellAgeFrames << '\n';
        std::cout << "fusionStaleContinuationPruneLowQualityIgnoresProtection: " << fusionStaleContinuationPruneLowQualityIgnoresProtection << '\n';
        std::cout << "fusionStaleContinuationPruneClaimedCenterEnabled: " << fusionStaleContinuationPruneClaimedCenterEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneClaimedCenterMargin: " << fusionStaleContinuationPruneClaimedCenterMargin << '\n';
        std::cout << "fusionStaleContinuationPruneClaimedCenterRequireGuardOrNoFuture: " << fusionStaleContinuationPruneClaimedCenterRequireGuardOrNoFuture << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedNoFutureIgnoresCurrentCenterEnabled: " << fusionStaleContinuationPruneGuardedNoFutureIgnoresCurrentCenterEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneFutureSupportProtectsGuardedEnabled: " << fusionStaleContinuationPruneFutureSupportProtectsGuardedEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorEnabled: " << fusionStaleContinuationPruneGuardedFutureReanchorEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorTrustProtectedOwnerEnabled: " << fusionStaleContinuationPruneGuardedFutureReanchorTrustProtectedOwnerEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorMaxDistance: " << fusionStaleContinuationPruneGuardedFutureReanchorMaxDistance << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorMinFutureSupport: " << fusionStaleContinuationPruneGuardedFutureReanchorMinFutureSupport << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorClaimMargin: " << fusionStaleContinuationPruneGuardedFutureReanchorClaimMargin << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorMinVoxels: " << fusionStaleContinuationPruneGuardedFutureReanchorMinVoxels << '\n';
        std::cout << "fusionStaleContinuationPruneGuardedFutureReanchorMinSignal: " << fusionStaleContinuationPruneGuardedFutureReanchorMinSignal << '\n';
        std::cout << "fusionStaleContinuationPruneRandomPerturbShadowEnabled: " << fusionStaleContinuationPruneRandomPerturbShadowEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneRandomPerturbShadowMinLiveCells: " << fusionStaleContinuationPruneRandomPerturbShadowMinLiveCells << '\n';
        std::cout << "fusionStaleContinuationPruneRandomPerturbShadowMinCellAgeFrames: " << fusionStaleContinuationPruneRandomPerturbShadowMinCellAgeFrames << '\n';
        std::cout << "fusionStaleContinuationPruneRandomPerturbShadowClaimMargin: " << fusionStaleContinuationPruneRandomPerturbShadowClaimMargin << '\n';
        std::cout << "fusionStaleContinuationPruneRandomPerturbShadowMaxCellDistance: " << fusionStaleContinuationPruneRandomPerturbShadowMaxCellDistance << '\n';
        std::cout << "fusionStaleContinuationPruneRandomPerturbShadowMaxFutureSupport: " << fusionStaleContinuationPruneRandomPerturbShadowMaxFutureSupport << '\n';
        std::cout << "fusionStaleContinuationPruneCrowdedBridgeEnabled: " << fusionStaleContinuationPruneCrowdedBridgeEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneCrowdedBridgeMaxNeighborDistance: " << fusionStaleContinuationPruneCrowdedBridgeMaxNeighborDistance << '\n';
        std::cout << "fusionStaleContinuationPruneCrowdedBridgeMinBrightnessAdvantage: " << fusionStaleContinuationPruneCrowdedBridgeMinBrightnessAdvantage << '\n';
        std::cout << "fusionStaleContinuationPruneCrowdedBridgeMinGuardedBrightness: " << fusionStaleContinuationPruneCrowdedBridgeMinGuardedBrightness << '\n';
        std::cout << "fusionStaleContinuationPruneCrowdedBridgeMaxGuardedBrightness: " << fusionStaleContinuationPruneCrowdedBridgeMaxGuardedBrightness << '\n';
        std::cout << "fusionStaleContinuationPruneCrowdedBridgeMaxFutureSupport: " << fusionStaleContinuationPruneCrowdedBridgeMaxFutureSupport << '\n';
        std::cout << "fusionStaleContinuationPruneProtectedOneRealSyntheticEnabled: " << fusionStaleContinuationPruneProtectedOneRealSyntheticEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneProtectedOneRealSyntheticMaxBrightness: " << fusionStaleContinuationPruneProtectedOneRealSyntheticMaxBrightness << '\n';
        std::cout << "fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMajorRadius: " << fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMajorRadius << '\n';
        std::cout << "fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMinorRadius: " << fusionStaleContinuationPruneProtectedOneRealSyntheticMaxMinorRadius << '\n';
        std::cout << "fusionStaleContinuationPruneProtectedOneRealSyntheticMaxSiblingDistance: " << fusionStaleContinuationPruneProtectedOneRealSyntheticMaxSiblingDistance << '\n';
        std::cout << "fusionStaleContinuationPruneProtectedOneRealSyntheticMaxIndependentCenterDistance: " << fusionStaleContinuationPruneProtectedOneRealSyntheticMaxIndependentCenterDistance << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticEnabled: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticEnabled << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxScore: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxScore << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinWindowBoth: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinWindowBoth << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowMissing: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowMissing << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowParentPersists: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMaxWindowParentPersists << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealVoxels: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealVoxels << '\n';
        std::cout << "fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealSignal: " << fusionStaleContinuationPruneKeepStrongAcceptedOneRealSyntheticMinRealSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorContinuationMergeMinShape: " << fusionSplitPriorParentAnchorContinuationMergeMinShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorContinuationMergeNormLimit: " << fusionSplitPriorParentAnchorContinuationMergeNormLimit << '\n';
        std::cout << "fusionSplitPriorParentAnchorContinuationMergeDistanceLimit: " << fusionSplitPriorParentAnchorContinuationMergeDistanceLimit << '\n';
        std::cout << "fusionSplitPriorParentAnchorContinuationMergeLineageBonus: " << fusionSplitPriorParentAnchorContinuationMergeLineageBonus << '\n';
        std::cout << "fusionSplitPriorParentAnchorContinuationMergeRejectClaimConflict: " << fusionSplitPriorParentAnchorContinuationMergeRejectClaimConflict << '\n';
        std::cout << "fusionSplitPriorParentAnchorContinuationMergeRollbackOneRealSplitEnabled: " << fusionSplitPriorParentAnchorContinuationMergeRollbackOneRealSplitEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairAllowSharedClaimPcaRelax: " << fusionTemporalCenterRepairAllowSharedClaimPcaRelax << '\n';
        std::cout << "fusionTemporalCenterRepairSharedClaimPcaRelaxMinShape: " << fusionTemporalCenterRepairSharedClaimPcaRelaxMinShape << '\n';
        std::cout << "fusionTemporalCenterRepairPcaRelaxRequireOwnClaimEnabled: " << fusionTemporalCenterRepairPcaRelaxRequireOwnClaimEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairPcaRelaxOwnClaimMargin: " << fusionTemporalCenterRepairPcaRelaxOwnClaimMargin << '\n';
        std::cout << "fusionTemporalCenterRepairPcaRelaxRequireSupportGainForLowShapeOldSupportedEnabled: " << fusionTemporalCenterRepairPcaRelaxRequireSupportGainForLowShapeOldSupportedEnabled << '\n';
        std::cout << "fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMaxShape: " << fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMaxShape << '\n';
        std::cout << "fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinMove: " << fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinMove << '\n';
        std::cout << "fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinOldWindowSupport: " << fusionTemporalCenterRepairPcaRelaxLowShapeOldSupportedMinOldWindowSupport << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorRescueEnabled: " << fusionSplitPriorPartialParentAnchorRescueEnabled << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMinShape: " << fusionSplitPriorPartialParentAnchorMinShape << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMaxScore: " << fusionSplitPriorPartialParentAnchorMaxScore << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMinRealVoxels: " << fusionSplitPriorPartialParentAnchorMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMinRealSignal: " << fusionSplitPriorPartialParentAnchorMinRealSignal << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMinWindowBoth: " << fusionSplitPriorPartialParentAnchorMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMaxWindowMissing: " << fusionSplitPriorPartialParentAnchorMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorPartialParentAnchorMaxWindowParentPersists: " << fusionSplitPriorPartialParentAnchorMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowRescueEnabled: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowRescueEnabled << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinShape: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinShape << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxScore: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxScore << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealVoxels: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealSignal: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinRealSignal << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinWindowBoth: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowMissing: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowParentPersists: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistance: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistance << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistanceRadiusScale: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMinFarDistanceRadiusScale << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxRankingSoftPenalty: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowMaxRankingSoftPenalty << '\n';
        std::cout << "fusionSplitPriorTemporalCatchParentAnchorPartialWindowSelectionBonus: " << fusionSplitPriorTemporalCatchParentAnchorPartialWindowSelectionBonus << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionEnabled: " << fusionSplitPriorZStackDaughterPromotionEnabled << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMaxLateral: " << fusionSplitPriorZStackDaughterPromotionMaxLateral << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMinZShift: " << fusionSplitPriorZStackDaughterPromotionMinZShift << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMaxScoreDelta: " << fusionSplitPriorZStackDaughterPromotionMaxScoreDelta << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMinVoxels: " << fusionSplitPriorZStackDaughterPromotionMinVoxels << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMinSignal: " << fusionSplitPriorZStackDaughterPromotionMinSignal << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMinWindowBoth: " << fusionSplitPriorZStackDaughterPromotionMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMaxWindowMissing: " << fusionSplitPriorZStackDaughterPromotionMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionMaxWindowParentPersists: " << fusionSplitPriorZStackDaughterPromotionMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorZStackDaughterPromotionPositiveOnly: " << fusionSplitPriorZStackDaughterPromotionPositiveOnly << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainDuplicateRescueEnabled: " << fusionSplitPriorParentAnchorWeakGainDuplicateRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainCleanMinShape: " << fusionSplitPriorParentAnchorWeakGainCleanMinShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainPartialMinShape: " << fusionSplitPriorParentAnchorWeakGainPartialMinShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainCleanMaxScore: " << fusionSplitPriorParentAnchorWeakGainCleanMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainPartialMaxScore: " << fusionSplitPriorParentAnchorWeakGainPartialMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainCleanMaxOverlapCostFraction: " << fusionSplitPriorParentAnchorWeakGainCleanMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainPartialMaxOverlapCostFraction: " << fusionSplitPriorParentAnchorWeakGainPartialMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainCleanMinImageGain: " << fusionSplitPriorParentAnchorWeakGainCleanMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainPartialMinImageGain: " << fusionSplitPriorParentAnchorWeakGainPartialMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainMaxBridgeValleyRatio: " << fusionSplitPriorParentAnchorWeakGainMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorWeakGainPartialRequireConflictEvidence: " << fusionSplitPriorParentAnchorWeakGainPartialRequireConflictEvidence << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealRescueEnabled: " << fusionSplitPriorParentAnchorCompactPositiveOneRealRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealMaxParentShape: " << fusionSplitPriorParentAnchorCompactPositiveOneRealMaxParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealMinPriorScore: " << fusionSplitPriorParentAnchorCompactPositiveOneRealMinPriorScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealMaxPriorScore: " << fusionSplitPriorParentAnchorCompactPositiveOneRealMaxPriorScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealMinImageGain: " << fusionSplitPriorParentAnchorCompactPositiveOneRealMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealMaxOverlapCostFraction: " << fusionSplitPriorParentAnchorCompactPositiveOneRealMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorParentAnchorCompactPositiveOneRealMaxBridgeValleyRatio: " << fusionSplitPriorParentAnchorCompactPositiveOneRealMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealPostRefitGuardEnabled: " << fusionSplitPriorParentAnchorOneRealPostRefitGuardEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealMaxRefitDrift: " << fusionSplitPriorParentAnchorOneRealMaxRefitDrift << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealRefitDriftRescueEnabled: " << fusionSplitPriorParentAnchorOneRealRefitDriftRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealPartialRefitDriftRescueEnabled: " << fusionSplitPriorParentAnchorOneRealPartialRefitDriftRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinImageGain: " << fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxBridgeValleyRatio: " << fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinBridgeGapWidth: " << fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinParentShape: " << fusionSplitPriorParentAnchorOneRealRefitDriftRescueMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxScore: " << fusionSplitPriorParentAnchorOneRealRefitDriftRescueMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinCost: " << fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinCost << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinImageGain: " << fusionSplitPriorParentAnchorOneRealCleanHighOverlapMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealCleanHighOverlapMaxBridgeValleyRatio: " << fusionSplitPriorParentAnchorOneRealCleanHighOverlapMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateEnabled: " << fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinOverlapCost: " << fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxBridgeGapWidth: " << fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinBridgeValleyRatio: " << fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxParentShape: " << fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMaxParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinImageGain: " << fusionSplitPriorParentAnchorOneRealOverlapNoGapDuplicateMinImageGain << '\n';
        std::cout << "fusionSplitPriorRejectPrepassFallbackOverlapNoValleyEnabled: " << fusionSplitPriorRejectPrepassFallbackOverlapNoValleyEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMaxTotalDiff: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMaxTotalDiff << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapCost: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapToImageGainRatio: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMinOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMaxBridgeGapWidth: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMinBridgeValleyRatio: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMinParentShape: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMinParentShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMaxPriorScore: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMaxPriorScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverlapNoValleyMaxFinalAxisLen: " << fusionSplitPriorPrepassFallbackOverlapNoValleyMaxFinalAxisLen << '\n';
        std::cout << "fusionSplitPriorRejectPrepassFallbackPositiveOverlapDominatedEnabled: " << fusionSplitPriorRejectPrepassFallbackPositiveOverlapDominatedEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMinOverlapToImageGainRatio: " << fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMinOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMaxBridgeGapWidth: " << fusionSplitPriorPrepassFallbackPositiveOverlapDominatedMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorRejectPrepassFallbackLowShapeOverlapDominatedEnabled: " << fusionSplitPriorRejectPrepassFallbackLowShapeOverlapDominatedEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxParentShape: " << fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxParentShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapCost: " << fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapToImageGainRatio: " << fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxBridgeGapWidth: " << fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinBridgeValleyRatio: " << fusionSplitPriorPrepassFallbackLowShapeOverlapDominatedMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideWeakExistingPriorEnabled: " << fusionSplitPriorPrepassFallbackOverrideWeakExistingPriorEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideMinParentShape: " << fusionSplitPriorPrepassFallbackOverrideMinParentShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideMaxScore: " << fusionSplitPriorPrepassFallbackOverrideMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideMaxSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackOverrideMaxSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideMinExistingWindowBoth: " << fusionSplitPriorPrepassFallbackOverrideMinExistingWindowBoth << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowMissing: " << fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowMissing << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowParentPersists: " << fusionSplitPriorPrepassFallbackOverrideMaxExistingWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideShortParentAnchorEnabled: " << fusionSplitPriorPrepassFallbackOverrideShortParentAnchorEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxExistingSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxExistingSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinParentShape: " << fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinParentShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinSourceMaxShift: " << fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMinSourceMaxShift << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxScore: " << fusionSplitPriorPrepassFallbackOverrideShortParentAnchorMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLargeShiftNoPriorEnabled: " << fusionSplitPriorPrepassFallbackLargeShiftNoPriorEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinKeptPixels: " << fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinKeptPixels << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinParentShape: " << fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinParentShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinSourceMaxShift: " << fusionSplitPriorPrepassFallbackLargeShiftNoPriorMinSourceMaxShift << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxScore: " << fusionSplitPriorPrepassFallbackLargeShiftNoPriorMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealSeedLockOnRefitCollapse: " << fusionSplitPriorParentAnchorOneRealSeedLockOnRefitCollapse << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealSeedLockMaxScore: " << fusionSplitPriorParentAnchorOneRealSeedLockMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealSeedLockMinSeedSeparation: " << fusionSplitPriorParentAnchorOneRealSeedLockMinSeedSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealSeedLockMaxFinalSeedAxisRatio: " << fusionSplitPriorParentAnchorOneRealSeedLockMaxFinalSeedAxisRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockEnabled: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinLiveCells: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinLiveCells << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinImageGain: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedTotalGain: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedTotalGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedSeparation: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMinSeedSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxScore: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxSeedTotalWorsening: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxSeedTotalWorsening << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxRefitDrift: " << fusionSplitPriorParentAnchorOneRealLateSeedPositionLockMaxRefitDrift << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealMinImageGainGuardEnabled: " << fusionSplitPriorParentAnchorOneRealMinImageGainGuardEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealCleanMinImageGain: " << fusionSplitPriorParentAnchorOneRealCleanMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealPartialMinImageGain: " << fusionSplitPriorParentAnchorOneRealPartialMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueEnabled: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinWindowBoth: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowMissing: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowParentPersists: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinParentShape: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxParentShape: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxScore: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinImageGain: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinImageGain << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxOverlapToImageGainRatio: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMaxOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinZDominance: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinZDominance << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealVoxels: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealSignal: " << fusionSplitPriorParentAnchorOneRealZCloseNoValleyRescueMinRealSignal << '\n';
        std::cout << "fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawEnabled: " << fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawEnabled << '\n';
        std::cout << "fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMinLiveCells: " << fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMinLiveCells << '\n';
        std::cout << "fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMaxRawScore: " << fusionSplitPriorRejectFutureOnlyParentAnchorPositiveRawMaxRawScore << '\n';
        std::cout << "fusionSplitPriorCompactParentAnchorWindowRescueEnabled: " << fusionSplitPriorCompactParentAnchorWindowRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCompactParentAnchorMinShape: " << fusionSplitPriorCompactParentAnchorMinShape << '\n';
        std::cout << "fusionSplitPriorCompactParentAnchorMaxScore: " << fusionSplitPriorCompactParentAnchorMaxScore << '\n';
        std::cout << "fusionSplitPriorCompactParentAnchorMinRealVoxels: " << fusionSplitPriorCompactParentAnchorMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorCompactParentAnchorMinRealSignal: " << fusionSplitPriorCompactParentAnchorMinRealSignal << '\n';
        std::cout << "fusionSplitPriorCompactParentAnchorMinFarDistanceRadiusScale: " << fusionSplitPriorCompactParentAnchorMinFarDistanceRadiusScale << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerRescueEnabled: " << fusionSplitPriorParentAnchorSingleBlockerRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerMinShape: " << fusionSplitPriorParentAnchorSingleBlockerMinShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerMaxScore: " << fusionSplitPriorParentAnchorSingleBlockerMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerMinRealVoxels: " << fusionSplitPriorParentAnchorSingleBlockerMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerMinRealSignal: " << fusionSplitPriorParentAnchorSingleBlockerMinRealSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerMinFarDistanceRadiusScale: " << fusionSplitPriorParentAnchorSingleBlockerMinFarDistanceRadiusScale << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerMaxContinuationPenalty: " << fusionSplitPriorParentAnchorSingleBlockerMaxContinuationPenalty << '\n';
        std::cout << "fusionSplitPriorParentAnchorSingleBlockerSelectionBonus: " << fusionSplitPriorParentAnchorSingleBlockerSelectionBonus << '\n';
        std::cout << "fusionSplitPriorLockAcceptedDaughtersForFinalPca: " << fusionSplitPriorLockAcceptedDaughtersForFinalPca << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerRescueEnabled: " << fusionSplitPriorCleanTwoRealSingleBlockerRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerMinParentShape: " << fusionSplitPriorCleanTwoRealSingleBlockerMinParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerMaxNeighborClaimPenalty: " << fusionSplitPriorCleanTwoRealSingleBlockerMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealSingleBlockerMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerMaxScore: " << fusionSplitPriorCleanTwoRealSingleBlockerMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerMinVoxels: " << fusionSplitPriorCleanTwoRealSingleBlockerMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerMinSignal: " << fusionSplitPriorCleanTwoRealSingleBlockerMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSingleBlockerSelectionBonus: " << fusionSplitPriorCleanTwoRealSingleBlockerSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricRescueEnabled: " << fusionSplitPriorCleanTwoRealAsymmetricRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealAsymmetricMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricMaxScore: " << fusionSplitPriorCleanTwoRealAsymmetricMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricMinVoxels: " << fusionSplitPriorCleanTwoRealAsymmetricMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricMinSignal: " << fusionSplitPriorCleanTwoRealAsymmetricMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricMaxNeighborClaimPenalty: " << fusionSplitPriorCleanTwoRealAsymmetricMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricSelectionBonus: " << fusionSplitPriorCleanTwoRealAsymmetricSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactRescueEnabled: " << fusionSplitPriorCleanTwoRealCompactRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealCompactMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMaxScore: " << fusionSplitPriorCleanTwoRealCompactMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinParentShape: " << fusionSplitPriorCleanTwoRealCompactMinParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinVoxels: " << fusionSplitPriorCleanTwoRealCompactMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinSignal: " << fusionSplitPriorCleanTwoRealCompactMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinParentPersistencePenalty: " << fusionSplitPriorCleanTwoRealCompactMinParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMaxParentPersistencePenalty: " << fusionSplitPriorCleanTwoRealCompactMaxParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinNearParentDistance: " << fusionSplitPriorCleanTwoRealCompactMinNearParentDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMinSeparationRadiusScale: " << fusionSplitPriorCleanTwoRealCompactMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealCompactMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactSelectionBonus: " << fusionSplitPriorCleanTwoRealCompactSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealRescueBeforeDefaultNegativeGate: " << fusionSplitPriorCleanTwoRealRescueBeforeDefaultNegativeGate << '\n';
        std::cout << "fusionSplitPriorParentAnchorOneRealSharedCandidatePenalty: " << fusionSplitPriorParentAnchorOneRealSharedCandidatePenalty << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedCandidatePenaltyBypassEnabled: " << fusionSplitPriorParentAnchorSharedCandidatePenaltyBypassEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMinWindowBoth: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowMissing: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowParentPersists: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMinParentShape: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMaxScore: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealVoxels: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealSignal: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMinRealSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMinFarDistance: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMinFarDistance << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMinLateralSeparation: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorSharedPenaltyBypassMaxZDominance: " << fusionSplitPriorParentAnchorSharedPenaltyBypassMaxZDominance << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimRescueEnabled: " << fusionSplitPriorParentAnchorElongatedSharedClaimRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinWindowBoth: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowMissing: " << fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowParentPersists: " << fusionSplitPriorParentAnchorElongatedSharedClaimMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinParentShape: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMaxLowCompetitorShape: " << fusionSplitPriorParentAnchorElongatedSharedClaimMaxLowCompetitorShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinShapeAdvantage: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinShapeAdvantage << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMaxNeighborClaimPenalty: " << fusionSplitPriorParentAnchorElongatedSharedClaimMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMaxScore: " << fusionSplitPriorParentAnchorElongatedSharedClaimMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinRealVoxels: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinRealSignal: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinRealSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinFarDistance: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinFarDistance << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMinLateralSeparation: " << fusionSplitPriorParentAnchorElongatedSharedClaimMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimMaxZDominance: " << fusionSplitPriorParentAnchorElongatedSharedClaimMaxZDominance << '\n';
        std::cout << "fusionSplitPriorParentAnchorElongatedSharedClaimSelectionBonus: " << fusionSplitPriorParentAnchorElongatedSharedClaimSelectionBonus << '\n';
        std::cout << "fusionSplitPriorParentAnchorPreferElongatedCompetitorEnabled: " << fusionSplitPriorParentAnchorPreferElongatedCompetitorEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorPreferElongatedCompetitorMaxLowShape: " << fusionSplitPriorParentAnchorPreferElongatedCompetitorMaxLowShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorPreferElongatedCompetitorMinShapeAdvantage: " << fusionSplitPriorParentAnchorPreferElongatedCompetitorMinShapeAdvantage << '\n';
        std::cout << "fusionSplitPriorParentAnchorPreferElongatedCompetitorPenalty: " << fusionSplitPriorParentAnchorPreferElongatedCompetitorPenalty << '\n';
        std::cout << "fusionSplitPriorWeakParentAnchoredFutureBypassEnabled: " << fusionSplitPriorWeakParentAnchoredFutureBypassEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalRescueEnabled: " << fusionSplitPriorParentAnchorYoungStrongLocalRescueEnabled << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMinWindowBoth: " << fusionSplitPriorParentAnchorYoungStrongLocalMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowMissing: " << fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowParentPersists: " << fusionSplitPriorParentAnchorYoungStrongLocalMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMinParentShape: " << fusionSplitPriorParentAnchorYoungStrongLocalMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMaxParentShape: " << fusionSplitPriorParentAnchorYoungStrongLocalMaxParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMaxScore: " << fusionSplitPriorParentAnchorYoungStrongLocalMaxScore << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMinRealVoxels: " << fusionSplitPriorParentAnchorYoungStrongLocalMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMinRealSignal: " << fusionSplitPriorParentAnchorYoungStrongLocalMinRealSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMinFarDistance: " << fusionSplitPriorParentAnchorYoungStrongLocalMinFarDistance << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMinLateralSeparation: " << fusionSplitPriorParentAnchorYoungStrongLocalMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalMaxZDominance: " << fusionSplitPriorParentAnchorYoungStrongLocalMaxZDominance << '\n';
        std::cout << "fusionSplitPriorParentAnchorYoungStrongLocalSelectionBonus: " << fusionSplitPriorParentAnchorYoungStrongLocalSelectionBonus << '\n';
        std::cout << "fusionSplitPriorRejectShortUnbalancedCleanWindowDuplicate: " << fusionSplitPriorRejectShortUnbalancedCleanWindowDuplicate << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMinWindowBoth: " << fusionSplitPriorShortUnbalancedCleanWindowMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxWindowMissing: " << fusionSplitPriorShortUnbalancedCleanWindowMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxWindowParentPersists: " << fusionSplitPriorShortUnbalancedCleanWindowMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxBalancedBonus: " << fusionSplitPriorShortUnbalancedCleanWindowMaxBalancedBonus << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMinParentShape: " << fusionSplitPriorShortUnbalancedCleanWindowMinParentShape << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxSeparation: " << fusionSplitPriorShortUnbalancedCleanWindowMaxSeparation << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxParentDistanceBalance: " << fusionSplitPriorShortUnbalancedCleanWindowMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMinZDominance: " << fusionSplitPriorShortUnbalancedCleanWindowMinZDominance << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxZDominance: " << fusionSplitPriorShortUnbalancedCleanWindowMaxZDominance << '\n';
        std::cout << "fusionSplitPriorShortUnbalancedCleanWindowMaxRawScore: " << fusionSplitPriorShortUnbalancedCleanWindowMaxRawScore << '\n';
        std::cout << "fusionSplitPriorRejectParentAnchorCleanWindowLowZDuplicate: " << fusionSplitPriorRejectParentAnchorCleanWindowLowZDuplicate << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMinWindowBoth: " << fusionSplitPriorParentAnchorCleanWindowLowZMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowMissing: " << fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowParentPersists: " << fusionSplitPriorParentAnchorCleanWindowLowZMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMinParentShape: " << fusionSplitPriorParentAnchorCleanWindowLowZMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMaxSeparation: " << fusionSplitPriorParentAnchorCleanWindowLowZMaxSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMaxZDominance: " << fusionSplitPriorParentAnchorCleanWindowLowZMaxZDominance << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowLowZMaxScore: " << fusionSplitPriorParentAnchorCleanWindowLowZMaxScore << '\n';
        std::cout << "fusionSplitPriorRejectParentAnchorCleanWindowHighZDuplicate: " << fusionSplitPriorRejectParentAnchorCleanWindowHighZDuplicate << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMinWindowBoth: " << fusionSplitPriorParentAnchorCleanWindowHighZMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowMissing: " << fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowParentPersists: " << fusionSplitPriorParentAnchorCleanWindowHighZMaxWindowParentPersists << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMinParentShape: " << fusionSplitPriorParentAnchorCleanWindowHighZMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMaxSeparation: " << fusionSplitPriorParentAnchorCleanWindowHighZMaxSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMaxLateralSeparation: " << fusionSplitPriorParentAnchorCleanWindowHighZMaxLateralSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMinZDominance: " << fusionSplitPriorParentAnchorCleanWindowHighZMinZDominance << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMaxRealSignal: " << fusionSplitPriorParentAnchorCleanWindowHighZMaxRealSignal << '\n';
        std::cout << "fusionSplitPriorParentAnchorCleanWindowHighZMaxScore: " << fusionSplitPriorParentAnchorCleanWindowHighZMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimRescueEnabled: " << fusionSplitPriorCleanTwoRealHighNeighborClaimRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealHighNeighborClaimMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimMaxScore: " << fusionSplitPriorCleanTwoRealHighNeighborClaimMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimMinVoxels: " << fusionSplitPriorCleanTwoRealHighNeighborClaimMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimMinSignal: " << fusionSplitPriorCleanTwoRealHighNeighborClaimMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimMinNeighborClaimPenalty: " << fusionSplitPriorCleanTwoRealHighNeighborClaimMinNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimMaxContinuationClaimPenalty: " << fusionSplitPriorCleanTwoRealHighNeighborClaimMaxContinuationClaimPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealHighNeighborClaimSelectionBonus: " << fusionSplitPriorCleanTwoRealHighNeighborClaimSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimRescueEnabled: " << fusionSplitPriorCleanTwoRealSharedClaimRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimMaxBlockers: " << fusionSplitPriorCleanTwoRealSharedClaimMaxBlockers << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimMinParentShape: " << fusionSplitPriorCleanTwoRealSharedClaimMinParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimMaxNeighborClaimPenalty: " << fusionSplitPriorCleanTwoRealSharedClaimMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealSharedClaimMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimMaxScore: " << fusionSplitPriorCleanTwoRealSharedClaimMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealSharedClaimSelectionBonus: " << fusionSplitPriorCleanTwoRealSharedClaimSelectionBonus << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimRescueEnabled: " << fusionSplitPriorCleanTwoRealAsymmetricClaimRescueEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentShape: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMaxBlockerShape: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMaxBlockerShape << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinShapeAdvantage: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinShapeAdvantage << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMaxContinuationPenalty: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMaxContinuationPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMaxMidpointDistance: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinFarParentDistance: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinFarParentDistance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinSeparationRadiusScale: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinVoxels: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMinSignal: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimMaxScore: " << fusionSplitPriorCleanTwoRealAsymmetricClaimMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealAsymmetricClaimSelectionBonus: " << fusionSplitPriorCleanTwoRealAsymmetricClaimSelectionBonus << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoEnabled: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoEnabled << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinLiveCells: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinLiveCells << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinWindowBoth: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinParentShape: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMinParentShape << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxFarDistance: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxFarDistance << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxMidpointDistance: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxNeighborClaimPenalty: " << fusionSplitPriorLateParentAnchorOneRealShortElongatedVetoMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassEnabled: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassEnabled << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLiveCells: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLiveCells << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinWindowBoth: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinParentShape: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinParentShape << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxParentShape: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxParentShape << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxScore: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealVoxels: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealVoxels << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealSignal: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinRealSignal << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinFarDistance: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinFarDistance << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxFarDistance: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxFarDistance << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLateralSeparation: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMinLateralSeparation << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxZDominance: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxZDominance << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxMidpointDistance: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxNeighborClaimPenalty: " << fusionSplitPriorLateParentAnchorOneRealStrongNegativeBypassMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealDuplicateBypassEnabled: " << fusionSplitPriorCleanTwoRealDuplicateBypassEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealDuplicateBypassMinImageGain: " << fusionSplitPriorCleanTwoRealDuplicateBypassMinImageGain << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealDuplicateBypassMaxBridgeValleyRatio: " << fusionSplitPriorCleanTwoRealDuplicateBypassMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealDuplicateBypassMinBridgeGapWidth: " << fusionSplitPriorCleanTwoRealDuplicateBypassMinBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealDuplicateBypassMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealDuplicateBypassMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealDuplicateBypassMaxScore: " << fusionSplitPriorCleanTwoRealDuplicateBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassEnabled: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassEnabled << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinImageGain: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinImageGain << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxBridgeValleyRatio: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapCostFraction: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxSoftPenaltyFraction: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxSoftPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinParentDistanceBalance: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxScore: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapToImageGainRatio: " << fusionSplitPriorCleanTwoRealCompactDuplicateBypassMaxOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorRejectLowShapeZDominantPairs: " << fusionSplitPriorRejectLowShapeZDominantPairs << '\n';
        std::cout << "fusionSplitPriorLowShapeZDominantMaxParentShape: " << fusionSplitPriorLowShapeZDominantMaxParentShape << '\n';
        std::cout << "fusionSplitPriorLowShapeZDominantMinZDominance: " << fusionSplitPriorLowShapeZDominantMinZDominance << '\n';
        std::cout << "fusionSplitPriorRejectCleanWindowSeedColumnZStack: " << fusionSplitPriorRejectCleanWindowSeedColumnZStack << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnRequireBalancedBonus: " << fusionSplitPriorCleanWindowSeedColumnRequireBalancedBonus << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnMaxLateralSeparation: " << fusionSplitPriorCleanWindowSeedColumnMaxLateralSeparation << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnMinZDominance: " << fusionSplitPriorCleanWindowSeedColumnMinZDominance << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnMinParentShape: " << fusionSplitPriorCleanWindowSeedColumnMinParentShape << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnMaxParentShape: " << fusionSplitPriorCleanWindowSeedColumnMaxParentShape << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalBypassEnabled: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalBypassEnabled << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSeparation: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSeparation << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinParentDistanceBalance: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinVoxels: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinVoxels << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSignal: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalMinSignal << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxScore: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxScore << '\n';
        std::cout << "fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxMidpointDistance: " << fusionSplitPriorCleanWindowSeedColumnStrongTemporalMaxMidpointDistance << '\n';
        std::cout << "fusionSplitPriorRejectParentAnchoredSeedColumnDuplicate: " << fusionSplitPriorRejectParentAnchoredSeedColumnDuplicate << '\n';
        std::cout << "fusionSplitPriorParentAnchoredSeedColumnMaxSiblingLateralSeparation: " << fusionSplitPriorParentAnchoredSeedColumnMaxSiblingLateralSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchoredSeedColumnMinSiblingZSeparation: " << fusionSplitPriorParentAnchoredSeedColumnMinSiblingZSeparation << '\n';
        std::cout << "fusionSplitPriorParentAnchoredSeedColumnSiblingCloserMargin: " << fusionSplitPriorParentAnchoredSeedColumnSiblingCloserMargin << '\n';
        std::cout << "fusionSplitPriorParentAnchoredSeedColumnMaxSiblingAnchorDistance: " << fusionSplitPriorParentAnchoredSeedColumnMaxSiblingAnchorDistance << '\n';
        std::cout << "fusionSplitPriorParentAnchoredSeedColumnMinParentShape: " << fusionSplitPriorParentAnchoredSeedColumnMinParentShape << '\n';
        std::cout << "fusionSplitPriorParentAnchoredSeedColumnMaxParentShape: " << fusionSplitPriorParentAnchoredSeedColumnMaxParentShape << '\n';
        std::cout << "fusionSplitPriorRejectNonWindowLowShapeOverlapDuplicate: " << fusionSplitPriorRejectNonWindowLowShapeOverlapDuplicate << '\n';
        std::cout << "fusionSplitPriorNonWindowLowShapeMaxParentShape: " << fusionSplitPriorNonWindowLowShapeMaxParentShape << '\n';
        std::cout << "fusionSplitPriorNonWindowLowShapeMinOverlapCost: " << fusionSplitPriorNonWindowLowShapeMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorNonWindowLowShapeMaxBridgeGapWidth: " << fusionSplitPriorNonWindowLowShapeMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorRejectPrepassFallbackWeakImageOverlapDuplicate: " << fusionSplitPriorRejectPrepassFallbackWeakImageOverlapDuplicate << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackWeakImageOverlapMaxImageGain: " << fusionSplitPriorPrepassFallbackWeakImageOverlapMaxImageGain << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackWeakImageOverlapMinOverlapCost: " << fusionSplitPriorPrepassFallbackWeakImageOverlapMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackWeakImageOverlapMaxBridgeGapWidth: " << fusionSplitPriorPrepassFallbackWeakImageOverlapMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackWeakImageOverlapMinBridgeValleyRatio: " << fusionSplitPriorPrepassFallbackWeakImageOverlapMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorRejectWeakAsymmetricCleanWindowPairEnabled: " << fusionSplitPriorRejectWeakAsymmetricCleanWindowPairEnabled << '\n';
        std::cout << "fusionSplitPriorWeakAsymmetricCleanWindowMinWindowBoth: " << fusionSplitPriorWeakAsymmetricCleanWindowMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorWeakAsymmetricCleanWindowMaxBalancedBonus: " << fusionSplitPriorWeakAsymmetricCleanWindowMaxBalancedBonus << '\n';
        std::cout << "fusionSplitPriorWeakAsymmetricCleanWindowMaxParentDistanceBalance: " << fusionSplitPriorWeakAsymmetricCleanWindowMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorWeakAsymmetricCleanWindowMinVoxels: " << fusionSplitPriorWeakAsymmetricCleanWindowMinVoxels << '\n';
        std::cout << "fusionSplitPriorWeakAsymmetricCleanWindowMinSignal: " << fusionSplitPriorWeakAsymmetricCleanWindowMinSignal << '\n';
        std::cout << "fusionSplitPriorWeakAsymmetricCleanWindowMinRawScore: " << fusionSplitPriorWeakAsymmetricCleanWindowMinRawScore << '\n';
        std::cout << "fusionSplitPriorRejectLowShapeUnbalancedPositiveCleanWindowPairEnabled: " << fusionSplitPriorRejectLowShapeUnbalancedPositiveCleanWindowPairEnabled << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowRequireTemporalRepair: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowRequireTemporalRepair << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxBalancedBonus: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxBalancedBonus << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentShape: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentShape << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentDistanceBalance: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMaxParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinScore: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinScore << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinRawScore: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinRawScore << '\n';
        std::cout << "fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinSeparation: " << fusionSplitPriorLowShapeUnbalancedPositiveCleanWindowMinSeparation << '\n';
        std::cout << "fusionSplitPriorRejectTriaxialNoBalancedCleanWindowPairEnabled: " << fusionSplitPriorRejectTriaxialNoBalancedCleanWindowPairEnabled << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMinWindowBoth: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMaxBalancedBonus: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMaxBalancedBonus << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentShape: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentShape << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMaxLongMidRatio: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMaxLongMidRatio << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMinMidShortRatio: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMinMidShortRatio << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentDistanceBalance: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorTriaxialNoBalancedCleanWindowMaxRawScore: " << fusionSplitPriorTriaxialNoBalancedCleanWindowMaxRawScore << '\n';
        std::cout << "fusionSplitPriorRejectWeakWindowNoValleyOverlapDuplicate: " << fusionSplitPriorRejectWeakWindowNoValleyOverlapDuplicate << '\n';
        std::cout << "fusionSplitPriorWeakWindowNoValleyMaxImageGain: " << fusionSplitPriorWeakWindowNoValleyMaxImageGain << '\n';
        std::cout << "fusionSplitPriorWeakWindowNoValleyMinOverlapCost: " << fusionSplitPriorWeakWindowNoValleyMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorWeakWindowNoValleyMaxBridgeGapWidth: " << fusionSplitPriorWeakWindowNoValleyMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorWeakWindowNoValleyMinBridgeValleyRatio: " << fusionSplitPriorWeakWindowNoValleyMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorRejectWindowOneSidedNoValleyUnbalancedPairEnabled: " << fusionSplitPriorRejectWindowOneSidedNoValleyUnbalancedPairEnabled << '\n';
        std::cout << "fusionSplitPriorWindowOneSidedNoValleyMinWindowBoth: " << fusionSplitPriorWindowOneSidedNoValleyMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorWindowOneSidedNoValleyMaxBalancedBonus: " << fusionSplitPriorWindowOneSidedNoValleyMaxBalancedBonus << '\n';
        std::cout << "fusionSplitPriorWindowOneSidedNoValleyMinParentShape: " << fusionSplitPriorWindowOneSidedNoValleyMinParentShape << '\n';
        std::cout << "fusionSplitPriorWindowOneSidedNoValleyMaxBridgeGapWidth: " << fusionSplitPriorWindowOneSidedNoValleyMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorWindowOneSidedNoValleyMinWorstValleyRatio: " << fusionSplitPriorWindowOneSidedNoValleyMinWorstValleyRatio << '\n';
        std::cout << "fusionSplitPriorWindowOneSidedNoValleyMinImageGain: " << fusionSplitPriorWindowOneSidedNoValleyMinImageGain << '\n';
        std::cout << "fusionSplitPriorRejectWindowNoValleyOverlapDominatedDuplicate: " << fusionSplitPriorRejectWindowNoValleyOverlapDominatedDuplicate << '\n';
        std::cout << "fusionSplitPriorWindowNoValleyOverlapDominatedMinWindowBoth: " << fusionSplitPriorWindowNoValleyOverlapDominatedMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapCost: " << fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapToImageGainRatio: " << fusionSplitPriorWindowNoValleyOverlapDominatedMinOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorWindowNoValleyOverlapDominatedMaxBridgeGapWidth: " << fusionSplitPriorWindowNoValleyOverlapDominatedMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorWindowNoValleyOverlapDominatedMinBridgeValleyRatio: " << fusionSplitPriorWindowNoValleyOverlapDominatedMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorRejectWindowSoftPenaltyPositiveSmallGainDuplicate: " << fusionSplitPriorRejectWindowSoftPenaltyPositiveSmallGainDuplicate << '\n';
        std::cout << "fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinWindowBoth: " << fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMaxImageGain: " << fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMaxImageGain << '\n';
        std::cout << "fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinSoftPenaltyToImageGainRatio: " << fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinSoftPenaltyToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinGateDiff: " << fusionSplitPriorWindowSoftPenaltyPositiveSmallGainMinGateDiff << '\n';
        std::cout << "fusionSplitPriorRejectSeedZColumnNoValleyOverlapDuplicate: " << fusionSplitPriorRejectSeedZColumnNoValleyOverlapDuplicate << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMaxSeedLateralSeparation: " << fusionSplitPriorSeedZColumnNoValleyMaxSeedLateralSeparation << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMinSeedZDominance: " << fusionSplitPriorSeedZColumnNoValleyMinSeedZDominance << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMinWindowBoth: " << fusionSplitPriorSeedZColumnNoValleyMinWindowBoth << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMinOverlapCost: " << fusionSplitPriorSeedZColumnNoValleyMinOverlapCost << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMinOverlapToImageGainRatio: " << fusionSplitPriorSeedZColumnNoValleyMinOverlapToImageGainRatio << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMaxBridgeGapWidth: " << fusionSplitPriorSeedZColumnNoValleyMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorSeedZColumnNoValleyMinBridgeValleyRatio: " << fusionSplitPriorSeedZColumnNoValleyMinBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorRejectWeakFutureSeedZColumnNoValleyDuplicate: " << fusionSplitPriorRejectWeakFutureSeedZColumnNoValleyDuplicate << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxSeedLateralSeparation: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxSeedLateralSeparation << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMinSeedZDominance: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMinSeedZDominance << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowBoth: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowBoth << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowMissing: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxWindowMissing << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxParentPersists: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxParentPersists << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxBridgeGapWidth: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMaxBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMinWorstBridgeValleyRatio: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMinWorstBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorWeakFutureSeedZColumnNoValleyMinBridgeValleyFromBright: " << fusionSplitPriorWeakFutureSeedZColumnNoValleyMinBridgeValleyFromBright << '\n';
        std::cout << "fusionSplitPriorReanchorNonParentDuplicateToOtherDaughter: " << fusionSplitPriorReanchorNonParentDuplicateToOtherDaughter << '\n';
        std::cout << "fusionSplitPriorNonParentDuplicateReanchorMinImageGain: " << fusionSplitPriorNonParentDuplicateReanchorMinImageGain << '\n';
        std::cout << "fusionSplitPriorNonParentDuplicateReanchorMaxBridgeValleyRatio: " << fusionSplitPriorNonParentDuplicateReanchorMaxBridgeValleyRatio << '\n';
        std::cout << "fusionSplitPriorNonParentDuplicateReanchorMinBridgeGapWidth: " << fusionSplitPriorNonParentDuplicateReanchorMinBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorNonParentDuplicateReanchorMinMove: " << fusionSplitPriorNonParentDuplicateReanchorMinMove << '\n';
        std::cout << "fusionSplitPriorNonParentDuplicateReanchorMinParentDistanceBalance: " << fusionSplitPriorNonParentDuplicateReanchorMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorMinDaughterParentDistance: " << fusionSplitPriorMinDaughterParentDistance << '\n';
        std::cout << "fusionSplitPriorMinParentDistanceBalance: " << fusionSplitPriorMinParentDistanceBalance << '\n';
        std::cout << "fusionSplitPriorParentPersistencePenalty: " << fusionSplitPriorParentPersistencePenalty << '\n';
        std::cout << "fusionSplitPriorNeighborClaimPenalty: " << fusionSplitPriorNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorMaxNeighborClaimPenalty: " << fusionSplitPriorMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorUseDedicatedCostGate: " << fusionSplitPriorUseDedicatedCostGate << '\n';
        std::cout << "fusionSplitPriorUseImageCostGate: " << fusionSplitPriorUseImageCostGate << '\n';
        std::cout << "fusionSplitPriorMaxPositiveCostFraction: " << fusionSplitPriorMaxPositiveCostFraction << '\n';
        std::cout << "fusionSplitPriorPositiveGateMinImageGain: " << fusionSplitPriorPositiveGateMinImageGain << '\n';
        std::cout << "fusionSplitPriorPositiveGateMinImageGainPenaltyRatio: " << fusionSplitPriorPositiveGateMinImageGainPenaltyRatio << '\n';
        std::cout << "fusionSplitPriorPositiveGateElongatedParentMinShape: " << fusionSplitPriorPositiveGateElongatedParentMinShape << '\n';
        std::cout << "fusionSplitPriorPositiveGateElongatedMaxRawWorsening: " << fusionSplitPriorPositiveGateElongatedMaxRawWorsening << '\n';
        std::cout << "fusionSplitPriorPositiveGateElongatedMaxSoftPenaltyFraction: " << fusionSplitPriorPositiveGateElongatedMaxSoftPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorPositiveGateElongatedMaxScore: " << fusionSplitPriorPositiveGateElongatedMaxScore << '\n';
        std::cout << "fusionSplitPriorMaxOverlapCostFraction: " << fusionSplitPriorMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorHighConfidenceMaxScore: " << fusionSplitPriorHighConfidenceMaxScore << '\n';
        std::cout << "fusionSplitPriorHighConfidenceMaxOverlapCostFraction: " << fusionSplitPriorHighConfidenceMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorHighConfidenceAxisAlignmentDegrees: " << fusionSplitPriorHighConfidenceAxisAlignmentDegrees << '\n';
        std::cout << "fusionSplitPriorDaughterVolumeScale: " << fusionSplitPriorDaughterVolumeScale << '\n';
        std::cout << "fusionSplitPriorPrefilterMaxValleyRatio: " << fusionSplitPriorPrefilterMaxValleyRatio << '\n';
        std::cout << "fusionSplitPriorBridgeMaxValleyRatio: " << fusionSplitPriorBridgeMaxValleyRatio << '\n';
        std::cout << "fusionSplitPriorMinBridgeGapWidth: " << fusionSplitPriorMinBridgeGapWidth << '\n';
        std::cout << "fusionSplitPriorMinEdgeBrightness: " << fusionSplitPriorMinEdgeBrightness << '\n';
        std::cout << "fusionSplitPriorMaxDaughterOverlapFraction: " << fusionSplitPriorMaxDaughterOverlapFraction << '\n';
        std::cout << "fusionSplitPriorSoftGateEnabled: " << fusionSplitPriorSoftGateEnabled << '\n';
        std::cout << "fusionSplitPriorSoftAxisPenaltyFraction: " << fusionSplitPriorSoftAxisPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorSoftDaughterOverlapPenaltyFraction: " << fusionSplitPriorSoftDaughterOverlapPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorSoftValleyPenaltyFraction: " << fusionSplitPriorSoftValleyPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorSoftBridgeGapPenaltyFraction: " << fusionSplitPriorSoftBridgeGapPenaltyFraction << '\n';
        std::cout << "fusionSplitPriorSoftOverlapCostPenaltyWeight: " << fusionSplitPriorSoftOverlapCostPenaltyWeight << '\n';
        std::cout << "fusionSplitPriorBridgeEvidenceWaivesOverlapSoftPenalty: " << fusionSplitPriorBridgeEvidenceWaivesOverlapSoftPenalty << '\n';
        std::cout << "fusionSplitPriorHardMaxDaughterOverlapFraction: " << fusionSplitPriorHardMaxDaughterOverlapFraction << '\n';
        std::cout << "fusionSplitPriorHardMaxValleyRatio: " << fusionSplitPriorHardMaxValleyRatio << '\n';
        std::cout << "fusionSplitPriorHardMaxOverlapCostFraction: " << fusionSplitPriorHardMaxOverlapCostFraction << '\n';
        std::cout << "fusionSplitPriorZDominantTieBreakScoreMargin: " << fusionSplitPriorZDominantTieBreakScoreMargin << '\n';
        std::cout << "fusionSplitPriorZDominantTieBreakMinZDominance: " << fusionSplitPriorZDominantTieBreakMinZDominance << '\n';
        std::cout << "fusionSplitPriorZDominantTieBreakMaxLateralRadiusScale: " << fusionSplitPriorZDominantTieBreakMaxLateralRadiusScale << '\n';
        std::cout << "fusionSplitPriorDynamicOverlapEnabled: " << fusionSplitPriorDynamicOverlapEnabled << '\n';
        std::cout << "fusionSplitPriorLocalDensityRadiusScale: " << fusionSplitPriorLocalDensityRadiusScale << '\n';
        std::cout << "fusionSplitPriorLocalDensityOverlapBonus: " << fusionSplitPriorLocalDensityOverlapBonus << '\n';
        std::cout << "fusionSplitPriorMaxDynamicDaughterOverlapFraction: " << fusionSplitPriorMaxDynamicDaughterOverlapFraction << '\n';
        std::cout << "fusionDensityMetricsEnabled: " << fusionDensityMetricsEnabled << '\n';
        std::cout << "fusionDensityAdaptiveGateEnabled: " << fusionDensityAdaptiveGateEnabled << '\n';
        std::cout << "fusionBrightnessAdaptiveGateEnabled: " << fusionBrightnessAdaptiveGateEnabled << '\n';
        std::cout << "fusionDensityMetricsRadiusScale: " << fusionDensityMetricsRadiusScale << '\n';
        std::cout << "fusionDensityMetricsK: " << fusionDensityMetricsK << '\n';
        std::cout << "fusionBrightnessMetricsRadiusScale: " << fusionBrightnessMetricsRadiusScale << '\n';
        std::cout << "fusionBrightnessMetricsShellScale: " << fusionBrightnessMetricsShellScale << '\n';
        std::cout << "fusionSplitPriorSkipExistingCellBuriedCheck: " << fusionSplitPriorSkipExistingCellBuriedCheck << '\n';
        std::cout << "fusionSplitPriorSkipNeighborBridgeCheck: " << fusionSplitPriorSkipNeighborBridgeCheck << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackEnabled: " << fusionSplitPriorPrepassFallbackEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMaxPriors: " << fusionSplitPriorPrepassFallbackMaxPriors << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMinKeptPixels: " << fusionSplitPriorPrepassFallbackMinKeptPixels << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowKeptRescueEnabled: " << fusionSplitPriorPrepassFallbackLowKeptRescueEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowKeptRescueMinKeptPixels: " << fusionSplitPriorPrepassFallbackLowKeptRescueMinKeptPixels << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowKeptRescueMinShape: " << fusionSplitPriorPrepassFallbackLowKeptRescueMinShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowKeptRescueMaxScore: " << fusionSplitPriorPrepassFallbackLowKeptRescueMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackLowKeptRescueBypassShapeGateEnabled: " << fusionSplitPriorPrepassFallbackLowKeptRescueBypassShapeGateEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMinShape: " << fusionSplitPriorPrepassFallbackMinShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMinSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMaxSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackMaxSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackParentClaimMargin: " << fusionSplitPriorPrepassFallbackParentClaimMargin << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMaxScore: " << fusionSplitPriorPrepassFallbackMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackRejectBadLumenParent: " << fusionSplitPriorPrepassFallbackRejectBadLumenParent << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackRejectCollapsedCenterParent: " << fusionSplitPriorPrepassFallbackRejectCollapsedCenterParent << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackBadLumenMaxScore: " << fusionSplitPriorPrepassFallbackBadLumenMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackBadLumenMaxNeighborClaimPenalty: " << fusionSplitPriorPrepassFallbackBadLumenMaxNeighborClaimPenalty << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueEnabled: " << fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueEnabled << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinKeptPixels: " << fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinKeptPixels << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinShape: " << fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMinShape << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMaxScore: " << fusionSplitPriorPrepassFallbackBadLumenLowKeptRescueMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackMinParentAgeFrames: " << fusionSplitPriorPrepassFallbackMinParentAgeFrames << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackUseSnapshotSeedOnLargeDrift: " << fusionSplitPriorPrepassFallbackUseSnapshotSeedOnLargeDrift << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackSeedMaxShift: " << fusionSplitPriorPrepassFallbackSeedMaxShift << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackSeedMinSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackSeedMinSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackSeedMaxSeparationRadiusScale: " << fusionSplitPriorPrepassFallbackSeedMaxSeparationRadiusScale << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackSeedMaxScore: " << fusionSplitPriorPrepassFallbackSeedMaxScore << '\n';
        std::cout << "fusionSplitPriorPrepassFallbackSeedMinShape: " << fusionSplitPriorPrepassFallbackSeedMinShape << '\n';
        std::cout << "fusionSplitPriorSnapshotSeedMaxRefitDrift: " << fusionSplitPriorSnapshotSeedMaxRefitDrift << '\n';
        std::cout << "fusionSplitPriorSnapshotSeedEarlyRefitWaiverEnabled: " << fusionSplitPriorSnapshotSeedEarlyRefitWaiverEnabled << '\n';
        std::cout << "fusionSplitPriorSnapshotSeedEarlyRefitMaxDrift: " << fusionSplitPriorSnapshotSeedEarlyRefitMaxDrift << '\n';
        std::cout << "fusionSplitPriorSnapshotSeedEarlyRefitMinParentShape: " << fusionSplitPriorSnapshotSeedEarlyRefitMinParentShape << '\n';
        std::cout << "fusionSplitPriorSnapshotSeedEarlyRefitMinFinalAxisScale: " << fusionSplitPriorSnapshotSeedEarlyRefitMinFinalAxisScale << '\n';
        std::cout << "fusionSplitPriorSnapshotSeedEarlyRefitMinTotalGainFraction: " << fusionSplitPriorSnapshotSeedEarlyRefitMinTotalGainFraction << '\n';
        std::cout << "fusionPerturbVisitEachCellOnceEnabled: " << fusionPerturbVisitEachCellOnceEnabled << '\n';
        std::cout << "fusionReducePostSplitPerturbEnabled: " << fusionReducePostSplitPerturbEnabled << '\n';
        std::cout << "fusionPostSplitPerturbItersPerCell: " << fusionPostSplitPerturbItersPerCell << '\n';
        std::cout << "maxCandidateMeanVoxelCount: " << maxCandidateMeanVoxelCount << '\n';
        std::cout << "maxCandidateCountGrowthFromFirst: " << maxCandidateCountGrowthFromFirst << '\n';
    }
};

class BaseConfig {
public:
    std::string cellType;
    std::unique_ptr<EllipsoidConfig> cell;
    SimulationConfig simulation;
    ProbabilityConfig prob;
    CellLumenConfig cellLumen;
    struct RuntimeDensityProfile {
        std::string name;
        float minMedianNearestNeighborPx = -1000000000.0f;
        float maxMedianNearestNeighborPx = 1000000000.0f;
        // Optional rule guards for density profiles. Median nearest-neighbor
        // alone can misclassify sparse early divisions because a new daughter
        // pair is locally close even when the whole embryo is still low density.
        int minFrame = std::numeric_limits<int>::min();
        int maxFrame = std::numeric_limits<int>::max();
        int minLiveCells = 0;
        int maxLiveCells = std::numeric_limits<int>::max();
        YAML::Node expandedConfig;
    };
    bool runtimeDensityProfileSelectionEnabled = false;
    std::string runtimeDensityProfileMetric = "median_nearest_neighbor_px";
    std::string runtimeDensityDefaultProfile;
    std::string runtimeDensityActiveProfile;
    std::vector<RuntimeDensityProfile> runtimeDensityProfiles;
    StandaloneProfileShadowRouterConfig standaloneProfileShadowRouter;
    StandaloneCandidateLedgerConfig standaloneCandidateLedger;
    StandaloneRuntimeProfileSelectorConfig standaloneRuntimeProfileSelector;

    BaseConfig() = default;
    ~BaseConfig() = default;

    // Deep copy (unique_ptr requires explicit copy)
    BaseConfig(const BaseConfig& other)
        : cellType(other.cellType),
          cell(other.cell ? std::make_unique<EllipsoidConfig>(*other.cell) : nullptr),
          simulation(other.simulation),
          prob(other.prob),
          cellLumen(other.cellLumen),
          runtimeDensityProfileSelectionEnabled(other.runtimeDensityProfileSelectionEnabled),
          runtimeDensityProfileMetric(other.runtimeDensityProfileMetric),
          runtimeDensityDefaultProfile(other.runtimeDensityDefaultProfile),
          runtimeDensityActiveProfile(other.runtimeDensityActiveProfile),
          runtimeDensityProfiles(other.runtimeDensityProfiles),
          standaloneProfileShadowRouter(other.standaloneProfileShadowRouter),
          standaloneCandidateLedger(other.standaloneCandidateLedger),
          standaloneRuntimeProfileSelector(other.standaloneRuntimeProfileSelector) {}

    BaseConfig& operator=(const BaseConfig& other) {
        if (this != &other) {
            cellType = other.cellType;
            cell = other.cell ? std::make_unique<EllipsoidConfig>(*other.cell) : nullptr;
            simulation = other.simulation;
            prob = other.prob;
            cellLumen = other.cellLumen;
            runtimeDensityProfileSelectionEnabled = other.runtimeDensityProfileSelectionEnabled;
            runtimeDensityProfileMetric = other.runtimeDensityProfileMetric;
            runtimeDensityDefaultProfile = other.runtimeDensityDefaultProfile;
            runtimeDensityActiveProfile = other.runtimeDensityActiveProfile;
            runtimeDensityProfiles = other.runtimeDensityProfiles;
            standaloneProfileShadowRouter = other.standaloneProfileShadowRouter;
            standaloneCandidateLedger = other.standaloneCandidateLedger;
            standaloneRuntimeProfileSelector = other.standaloneRuntimeProfileSelector;
        }
        return *this;
    }

    // Move operations auto-generated correctly by unique_ptr
    BaseConfig(BaseConfig&&) noexcept = default;
    BaseConfig& operator=(BaseConfig&&) noexcept = default;

    void explodeConfig(const YAML::Node& node) {
        cellType = node["cellType"].as<std::string>();
        cell = std::make_unique<EllipsoidConfig>();
        cell->explodeConfig(node["cell"]);
        simulation.explodeConfig(node["simulation"]);
        prob.explodeConfig(node["prob"]);
        if (node["cell_lumen"]) cellLumen.explodeConfig(node["cell_lumen"]);
        if (node["runtime_density_profiles"]) {
            const YAML::Node runtime = node["runtime_density_profiles"];
            if (runtime["enabled"]) {
                runtimeDensityProfileSelectionEnabled =
                    runtime["enabled"].as<bool>();
            }
            if (runtime["metric"]) {
                runtimeDensityProfileMetric = runtime["metric"].as<std::string>();
            }
            if (runtime["default_profile"]) {
                runtimeDensityDefaultProfile =
                    runtime["default_profile"].as<std::string>();
            }
            if (runtime["active_profile"]) {
                runtimeDensityActiveProfile =
                    runtime["active_profile"].as<std::string>();
            } else {
                runtimeDensityActiveProfile = runtimeDensityDefaultProfile;
            }
            runtimeDensityProfiles.clear();
            if (runtime["profiles"] && runtime["profiles"].IsSequence()) {
                for (const auto &entry : runtime["profiles"]) {
                    if (!entry["name"] || !entry["expanded_config"]) {
                        continue;
                    }
                    RuntimeDensityProfile profile;
                    profile.name = entry["name"].as<std::string>();
                    if (entry["min_median_nearest_neighbor_px"]) {
                        profile.minMedianNearestNeighborPx =
                            entry["min_median_nearest_neighbor_px"].as<float>();
                    }
                    if (entry["max_median_nearest_neighbor_px"]) {
                        profile.maxMedianNearestNeighborPx =
                            entry["max_median_nearest_neighbor_px"].as<float>();
                    }
                    if (entry["min_frame"]) {
                        profile.minFrame = entry["min_frame"].as<int>();
                    }
                    if (entry["max_frame"]) {
                        profile.maxFrame = entry["max_frame"].as<int>();
                    }
                    if (entry["min_live_cells"]) {
                        profile.minLiveCells = entry["min_live_cells"].as<int>();
                    }
                    if (entry["max_live_cells"]) {
                        profile.maxLiveCells = entry["max_live_cells"].as<int>();
                    }
                    profile.expandedConfig =
                        YAML::Clone(entry["expanded_config"]);
                    runtimeDensityProfiles.push_back(profile);
                }
            }
        }
        standaloneProfileShadowRouter = {};
        if (node["standalone_profile_shadow_router"]) {
            const YAML::Node shadow = node["standalone_profile_shadow_router"];
            if (shadow["enabled"]) {
                standaloneProfileShadowRouter.enabled = shadow["enabled"].as<bool>();
            }
            if (shadow["use_pilot_metrics"]) {
                standaloneProfileShadowRouter.usePilotMetrics =
                    shadow["use_pilot_metrics"].as<bool>();
            }
            if (shadow["ambiguity_margin"]) {
                standaloneProfileShadowRouter.ambiguityMargin =
                    shadow["ambiguity_margin"].as<double>();
            }
            if (shadow["min_evidence_coverage"]) {
                standaloneProfileShadowRouter.minEvidenceCoverage =
                    shadow["min_evidence_coverage"].as<double>();
            }
            if (shadow["min_recommended_score"]) {
                standaloneProfileShadowRouter.minRecommendedScore =
                    shadow["min_recommended_score"].as<double>();
            }
            if (shadow["profiles"] && shadow["profiles"].IsSequence()) {
                for (const auto &profileNode : shadow["profiles"]) {
                    if (!profileNode["profile"] || !profileNode["features"] ||
                        !profileNode["features"].IsSequence()) {
                        continue;
                    }
                    StandaloneProfileShadowProfileRule profile;
                    profile.profile = profileNode["profile"].as<std::string>();
                    if (profileNode["min_evidence_coverage"]) {
                        profile.minEvidenceCoverage =
                            profileNode["min_evidence_coverage"].as<double>();
                    }
                    for (const auto &featureNode : profileNode["features"]) {
                        if (!featureNode["feature"]) continue;
                        StandaloneProfileShadowFeatureRule feature;
                        feature.feature = featureNode["feature"].as<std::string>();
                        if (featureNode["min"]) {
                            feature.minValue = featureNode["min"].as<double>();
                        }
                        if (featureNode["max"]) {
                            feature.maxValue = featureNode["max"].as<double>();
                        }
                        if (featureNode["soft_margin"]) {
                            feature.softMargin = featureNode["soft_margin"].as<double>();
                        }
                        if (featureNode["weight"]) {
                            feature.weight = featureNode["weight"].as<double>();
                        }
                        profile.features.push_back(std::move(feature));
                    }
                    standaloneProfileShadowRouter.profiles.push_back(std::move(profile));
                }
            }
        }
        standaloneCandidateLedger = {};
        if (node["standalone_candidate_ledger"]) {
            const YAML::Node ledger = node["standalone_candidate_ledger"];
            if (ledger["enabled"]) {
                standaloneCandidateLedger.enabled = ledger["enabled"].as<bool>();
            }
            if (ledger["write_csv"]) {
                standaloneCandidateLedger.writeCsv = ledger["write_csv"].as<bool>();
            }
            if (ledger["sigma_xy"] && ledger["sigma_xy"].IsSequence()) {
                standaloneCandidateLedger.sigmaXY.clear();
                for (const auto &value : ledger["sigma_xy"]) {
                    standaloneCandidateLedger.sigmaXY.push_back(value.as<double>());
                }
            }
#define LOAD_LEDGER_DOUBLE(yaml_name, member_name) \
            if (ledger[yaml_name]) standaloneCandidateLedger.member_name = ledger[yaml_name].as<double>()
#define LOAD_LEDGER_INT(yaml_name, member_name) \
            if (ledger[yaml_name]) standaloneCandidateLedger.member_name = ledger[yaml_name].as<int>()
            LOAD_LEDGER_DOUBLE("background_sigma_ratio", backgroundSigmaRatio);
            LOAD_LEDGER_DOUBLE("peak_percentile", peakPercentile);
            LOAD_LEDGER_DOUBLE("min_dog_prominence", minDogProminence);
            LOAD_LEDGER_DOUBLE("min_local_snr", minLocalSnr);
            LOAD_LEDGER_DOUBLE("ready_dog_prominence", readyDogProminence);
            LOAD_LEDGER_DOUBLE("ready_local_snr", readyLocalSnr);
            LOAD_LEDGER_DOUBLE("support_noise_multiplier", supportNoiseMultiplier);
            LOAD_LEDGER_DOUBLE("support_radius_factor", supportRadiusFactor);
            LOAD_LEDGER_DOUBLE("support_min_radius", supportMinRadius);
            LOAD_LEDGER_INT("min_support_voxels", minSupportVoxels);
            LOAD_LEDGER_INT("max_support_voxels", maxSupportVoxels);
            LOAD_LEDGER_DOUBLE("min_support_physical_span", minSupportPhysicalSpan);
            LOAD_LEDGER_INT("min_persistent_scales", minPersistentScales);
            LOAD_LEDGER_DOUBLE("existing_center_distance", existingCenterDistance);
            LOAD_LEDGER_DOUBLE("cross_scale_distance_factor", crossScaleDistanceFactor);
            LOAD_LEDGER_INT("max_local_maxima_per_scale", maxLocalMaximaPerScale);
            LOAD_LEDGER_INT("max_ledger_candidates", maxLedgerCandidates);
#undef LOAD_LEDGER_DOUBLE
#undef LOAD_LEDGER_INT
        }
        standaloneRuntimeProfileSelector = {};
        if (node["standalone_runtime_profile_selector"]) {
            const YAML::Node selector =
                node["standalone_runtime_profile_selector"];
            if (selector["enabled"]) {
                standaloneRuntimeProfileSelector.enabled =
                    selector["enabled"].as<bool>();
            }
            if (selector["tracking_per_frame_reselection_enabled"]) {
                standaloneRuntimeProfileSelector.trackingPerFrameReselectionEnabled =
                    selector["tracking_per_frame_reselection_enabled"].as<bool>();
            }
            if (selector["min_raw_feature_rules"]) {
                standaloneRuntimeProfileSelector.minRawFeatureRules =
                    std::max(0, selector["min_raw_feature_rules"].as<int>());
            }
            if (selector["min_pilot_feature_rules"]) {
                standaloneRuntimeProfileSelector.minPilotFeatureRules =
                    std::max(0, selector["min_pilot_feature_rules"].as<int>());
            }
            if (selector["soft_fallback_enabled"]) {
                standaloneRuntimeProfileSelector.softFallbackEnabled =
                    selector["soft_fallback_enabled"].as<bool>();
            }
            if (selector["soft_fallback_min_score"]) {
                standaloneRuntimeProfileSelector.softFallbackMinScore =
                    std::clamp(
                        selector["soft_fallback_min_score"].as<double>(),
                        0.0,
                        1.0);
            }
            if (selector["soft_fallback_min_margin"]) {
                standaloneRuntimeProfileSelector.softFallbackMinMargin =
                    std::max(
                        0.0,
                        selector["soft_fallback_min_margin"].as<double>());
            }
            if (selector["profiles"] && selector["profiles"].IsSequence()) {
                for (const auto &profileNode : selector["profiles"]) {
                    if (!profileNode["profile"] || !profileNode["features"] ||
                        !profileNode["features"].IsSequence()) {
                        continue;
                    }
                    StandaloneRuntimeProfileRule profile;
                    profile.profile = profileNode["profile"].as<std::string>();
                    for (const auto &featureNode : profileNode["features"]) {
                        if (!featureNode["feature"]) continue;
                        StandaloneRuntimeProfileFeatureRule feature;
                        feature.feature = featureNode["feature"].as<std::string>();
                        if (featureNode["min"]) {
                            feature.minValue = featureNode["min"].as<double>();
                        }
                        if (featureNode["max"]) {
                            feature.maxValue = featureNode["max"].as<double>();
                        }
                        profile.features.push_back(std::move(feature));
                    }
                    standaloneRuntimeProfileSelector.profiles.push_back(
                        std::move(profile));
                }
            }
        }
    }

    void printConfig() const {
        simulation.printConfig();
        prob.printConfig();
        cellLumen.printConfig();
        std::cout << "runtimeDensityProfileSelectionEnabled: "
                  << runtimeDensityProfileSelectionEnabled << '\n';
        if (runtimeDensityProfileSelectionEnabled) {
            std::cout << "runtimeDensityProfileMetric: "
                      << runtimeDensityProfileMetric << '\n';
            std::cout << "runtimeDensityActiveProfile: "
                      << runtimeDensityActiveProfile << '\n';
            std::cout << "runtimeDensityProfileCount: "
                      << runtimeDensityProfiles.size() << '\n';
        }
        if (standaloneProfileShadowRouter.enabled) {
            std::cout << "standaloneProfileShadowEnabled: 1\n";
            std::cout << "standaloneProfileShadowRuleCount: "
                      << standaloneProfileShadowRouter.profiles.size() << '\n';
        }
        if (standaloneCandidateLedger.enabled) {
            std::cout << "standaloneCandidateLedgerEnabled: 1\n";
            std::cout << "standaloneCandidateLedgerDiagnosticOnly: 1\n";
        }
        if (standaloneRuntimeProfileSelector.enabled) {
            std::cout << "standaloneRuntimeProfileSelectorEnabled: 1\n";
            std::cout << "trackingRuntimeProfileReselectionEnabled: "
                      << standaloneRuntimeProfileSelector
                             .trackingPerFrameReselectionEnabled
                      << '\n';
            std::cout << "standaloneRuntimeProfileSelectorRuleCount: "
                      << standaloneRuntimeProfileSelector.profiles.size() << '\n';
            std::cout << "standaloneRuntimeProfileSelectorSoftFallbackEnabled: "
                      << standaloneRuntimeProfileSelector.softFallbackEnabled << '\n';
        }
    }
};

#endif
