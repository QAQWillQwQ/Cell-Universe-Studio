#include <iostream>
#include <cstdio>
#include "types.hpp"
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include "ConfigTypes.hpp"
#include "CellFactory.hpp"
#include "yaml-cpp/yaml.h"
#include "Ellipsoid.hpp"
#include "CellUniverse.hpp"
#include "CellLumen.hpp"
#include "StandaloneCandidateLedger.hpp"
#include "StandaloneProfileShadowRouter.hpp"
#include "StandaloneRuntimeProfileSelector.hpp"
#include "ImageHandler.hpp"
#include "LineageTreeCreator.hpp"
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <filesystem>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

class Args
{
public:
    std::string config{};
    std::string input{};
    int firstFrame = 0;
    int lastFrame = 0;
    std::string initial{};
    std::string output{};
    int continueFrom = -1;
    // Optional checkpoint-resume args (2026-04-22). When provided via the
    // run_celluniverse.sh launcher (sourced from the INI preset), these
    // override config.simulation.resume_from / resume_source_dir. Absent
    // (argc < 9) → resume defaults to disabled (0 / "").
    int resumeFromFrame = 0;
    std::string resumeSourceDir{};
};

class CellLumenArgs
{
public:
    std::string inputFile{};
    std::string output{};
    std::string config{};
    std::string csvOutput{};
    std::string initialPriorCsv{};
};

// helper function to load the config
void loadConfig(const std::string &path, BaseConfig &config)
{
    YAML::Node node = CellUniverseConfig::loadConfigYamlNode(path);
    config.explodeConfig(node);
}

bool parseRuntimeSeed(const std::string &text, std::uint32_t &seed)
{
    if (text.empty()) {
        return false;
    }
    try
    {
        size_t parsed = 0;
        const unsigned long long value = std::stoull(text, &parsed, 10);
        if (parsed != text.size() ||
            value > static_cast<unsigned long long>(std::numeric_limits<std::uint32_t>::max()))
        {
            return false;
        }
        seed = static_cast<std::uint32_t>(value);
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

void applyRuntimeOverrides(BaseConfig &config)
{
    const char *threadEnv = std::getenv("CELLUNIVERSE_THREADS");
    std::string threadSource = "config";

    if (threadEnv != nullptr && std::string(threadEnv).size() > 0)
    {
        try
        {
            config.simulation.parallel_threads = std::stoi(threadEnv);
            threadSource = "CELLUNIVERSE_THREADS";
        }
        catch (const std::exception &)
        {
            std::cerr << "[WARN] Ignoring invalid CELLUNIVERSE_THREADS="
                      << threadEnv << "; using config value "
                      << config.simulation.parallel_threads << '\n';
        }
    }

    config.simulation.parallel_threads = std::max(1, config.simulation.parallel_threads);
    config.simulation.parallel_min_slices = std::max(1, config.simulation.parallel_min_slices);

    const unsigned int hardwareThreads = std::thread::hardware_concurrency();
    if (hardwareThreads > 0 &&
        config.simulation.parallel_threads > static_cast<int>(hardwareThreads))
    {
        std::cerr << "[WARN] Requested parallel_threads="
                  << config.simulation.parallel_threads
                  << " but hardware_concurrency=" << hardwareThreads
                  << "; clamping to hardware_concurrency." << '\n';
        config.simulation.parallel_threads = static_cast<int>(hardwareThreads);
    }

    cv::setNumThreads(config.simulation.parallel_threads);
#ifdef _OPENMP
    omp_set_num_threads(config.simulation.parallel_threads);
#endif

    const char *seedEnv = std::getenv("CELLUNIVERSE_SEED");
    const std::string seedEnvText =
        (seedEnv != nullptr) ? std::string(seedEnv) : std::string();
    const std::string configSeedText = config.simulation.random_seed;
    std::uint32_t runtimeSeed = 0;
    std::string seedSource;
    bool deterministicSeed = false;

    if (!seedEnvText.empty()) {
        if (parseRuntimeSeed(seedEnvText, runtimeSeed)) {
            seedSource = "CELLUNIVERSE_SEED";
            deterministicSeed = true;
        } else {
            std::cerr << "[WARN] Ignoring invalid CELLUNIVERSE_SEED="
                      << seedEnvText << "; falling back to random_device." << '\n';
        }
    }

    if (seedSource.empty() && !configSeedText.empty() &&
        configSeedText != "auto" && configSeedText != "random_device")
    {
        if (parseRuntimeSeed(configSeedText, runtimeSeed)) {
            seedSource = "config.random_seed";
            deterministicSeed = true;
        } else {
            std::cerr << "[WARN] Ignoring invalid config random_seed="
                      << configSeedText << "; falling back to random_device." << '\n';
        }
    }

    if (seedSource.empty()) {
        runtimeSeed = static_cast<std::uint32_t>(std::random_device{}());
        seedSource = "random_device";
    }
    configureCellUniverseRandomSeed(runtimeSeed, seedSource);
    config.simulation.random_seed = std::to_string(runtimeSeed);

    std::cout << "[Runtime Parallelism] mode="
              << (config.simulation.parallel_threads > 1 ? "parallel_z_slices" : "single_thread")
              << " threads=" << config.simulation.parallel_threads
              << " source=" << threadSource
              << " hardware_concurrency=" << hardwareThreads
              << " parallel_min_slices=" << config.simulation.parallel_min_slices
              << " opencv_threads=" << cv::getNumThreads()
              << std::endl;
    std::cout << "[Runtime Random] seed=" << runtimeSeed
              << " source=" << seedSource
              << " deterministic=" << (deterministicSeed ? 1 : 0)
              << " generator=std::mt19937"
              << " thread_local=1"
              << " env_CELLUNIVERSE_SEED="
              << (seedEnvText.empty() ? "<unset>" : seedEnvText)
              << " config_random_seed="
              << (configSeedText.empty() ? "<unset>" : configSeedText)
              << std::endl;
    std::cout << "[Efficiency Metric] primary=seconds_per_frame"
              << " normalized=seconds_per_cell_iteration"
              << " realtime=iterations_per_second"
              << " note=split_attempts_are_reported_separately_because_they_are_much_more_expensive"
              << std::endl;
}

bool applyStandaloneRuntimeProfile(BaseConfig &config,
                                   const std::string &selectedProfile,
                                   bool preserveExplicitInitialPriorOverride)
{
    if (selectedProfile.empty()) {
        return false;
    }

    const auto selected = std::find_if(
        config.runtimeDensityProfiles.begin(),
        config.runtimeDensityProfiles.end(),
        [&selectedProfile](const BaseConfig::RuntimeDensityProfile &profile) {
            return profile.name == selectedProfile;
        });
    if (selected == config.runtimeDensityProfiles.end()) {
        std::cerr << "[WARN] CellLumen standalone runtime profile selector "
                  << "kept default profile because selected profile is not "
                  << "present in expanded runtime profiles: "
                  << selectedProfile << " config_changed=0\n";
        return false;
    }

    if (config.runtimeDensityActiveProfile == selectedProfile) {
        std::cout << "[CellLumen Standalone Runtime Profile Apply]"
                  << " selectedProfile=" << selectedProfile
                  << " config_changed=0\n";
        return true;
    }

    BaseConfig selectedConfig;
    selectedConfig.explodeConfig(selected->expandedConfig);

    // Profile expansion contains the authored algorithm parameters, while
    // these values belong to this live standalone process. Preserve them so
    // routing cannot silently discard CLI priors, observers, seed, or thread
    // limits. This mirrors the tracking scheduler's established replacement
    // boundary without using its frame number or tracked-cell history.
    const auto runtimeProfiles = config.runtimeDensityProfiles;
    const bool runtimeEnabled = config.runtimeDensityProfileSelectionEnabled;
    const std::string runtimeMetric = config.runtimeDensityProfileMetric;
    const std::string runtimeDefault = config.runtimeDensityDefaultProfile;
    const StandaloneProfileShadowRouterConfig shadowRouter =
        config.standaloneProfileShadowRouter;
    const StandaloneCandidateLedgerConfig candidateLedger =
        config.standaloneCandidateLedger;
    const StandaloneRuntimeProfileSelectorConfig runtimeSelector =
        config.standaloneRuntimeProfileSelector;

    const int parallelThreads = config.simulation.parallel_threads;
    const int parallelMinSlices = config.simulation.parallel_min_slices;
    const int resumeFrom = config.simulation.resume_from;
    const std::string resumeSourceDir = config.simulation.resume_source_dir;
    const std::string randomSeed = config.simulation.random_seed;
    const bool initialPriorEnabled =
        config.cellLumen.initialPriorClusterCollapseEnabled;
    const std::string initialPriorPath =
        config.cellLumen.initialPriorCsvPath;

    selectedConfig.runtimeDensityProfiles = runtimeProfiles;
    selectedConfig.runtimeDensityProfileSelectionEnabled = runtimeEnabled;
    selectedConfig.runtimeDensityProfileMetric = runtimeMetric;
    selectedConfig.runtimeDensityDefaultProfile = runtimeDefault;
    selectedConfig.runtimeDensityActiveProfile = selectedProfile;
    selectedConfig.standaloneProfileShadowRouter = shadowRouter;
    selectedConfig.standaloneCandidateLedger = candidateLedger;
    selectedConfig.standaloneRuntimeProfileSelector = runtimeSelector;

    // Z calibration belongs to the selected microscopy profile. Preserving the
    // default profile here made a valid Drosophila selection silently run with
    // Pavac spacing. Cell Lumen refreshes z_slices from the loaded stack, so
    // neither authored Z value is a process-only runtime override.
    selectedConfig.simulation.parallel_threads = parallelThreads;
    selectedConfig.simulation.parallel_min_slices = parallelMinSlices;
    selectedConfig.simulation.resume_from = resumeFrom;
    selectedConfig.simulation.resume_source_dir = resumeSourceDir;
    selectedConfig.simulation.random_seed = randomSeed;
    // A fifth standalone CLI argument is an explicit runtime override and must
    // survive profile replacement. Without that argument, the selected
    // profile's own image-independent starting prior is authoritative. Always
    // copying the Pavac default here silently disabled the proven C. elegans
    // early-body collapse after the pixel selector had chosen the CE profile.
    if (preserveExplicitInitialPriorOverride)
    {
        selectedConfig.cellLumen.initialPriorClusterCollapseEnabled =
            initialPriorEnabled;
        selectedConfig.cellLumen.initialPriorCsvPath = initialPriorPath;
    }

    config = std::move(selectedConfig);
    if (config.cell) {
        Ellipsoid::cellConfig = *config.cell;
    }
    std::cout << "[CellLumen Standalone Runtime Profile Apply]"
              << " selectedProfile=" << selectedProfile
              << " config_changed=1\n";
    return true;
}

void applyTrackingInitialPriorOverride(BaseConfig &config, const Args &args)
{
    if (args.initial.empty())
    {
        return;
    }

    // Main tracking runs already receive the legal starting initial.csv as a
    // required CLI argument. Use that same file for Cell Lumen's early spacing
    // prior so shared YAML files do not depend on a developer machine path.
    const std::string previousPath = config.cellLumen.initialPriorCsvPath;
    std::error_code previousExistsError;
    const bool previousExists =
        !previousPath.empty() &&
        fs::exists(fs::path(previousPath), previousExistsError) &&
        !previousExistsError;
    config.cellLumen.initialPriorCsvPath = args.initial;

    std::cout << "[Runtime InitialPriorCsv]"
              << " mode=tracking"
              << " source=initial_arg"
              << " path=" << config.cellLumen.initialPriorCsvPath
              << " previous=" << (previousPath.empty() ? "<empty>" : previousPath)
              << " previous_exists=" << previousExists
              << " collapse_enabled="
              << config.cellLumen.initialPriorClusterCollapseEnabled
              << " reason=portable_cell_lumen_initial_prior"
              << std::endl;
}

Args initArgs(int argc, char *argv[]) {
    // parse args here
    Args args;

    args.firstFrame = std::stoi(argv[ff]);
    std::cout << "Loading args:\n";
    std::cout << "First frame: " << args.firstFrame << '\n'
              << std::flush;
    args.lastFrame = std::stoi(argv[lf]);
    std::cout << "Last frame: " << args.lastFrame << '\n'
              << std::flush;
    args.initial = argv[initial];
    std::cout << "Initial CSV path: " << args.initial << '\n'
              << std::flush;
    args.input = argv[input];
    std::cout << "Input: " << args.input << '\n'
              << std::flush;
    args.output = argv[output];
    std::cout << "Output folder: " << args.output << '\n'
              << std::flush;
    args.config = argv[config];
    std::cout << "Config file: " << args.config << '\n'
              << std::flush;
    args.continueFrom = -1;

    // Optional resume args (positions 7 and 8). Both must be present to
    // activate resume; either missing → leave defaults (resume disabled).
    // argc indexing: argv[0]=binary, argv[1]=ff, ..., argv[6]=initial,
    // argv[7]=resumeFrom, argv[8]=resumeSourceDir.
    if (argc > static_cast<int>(resumeFrom)) {
        try {
            args.resumeFromFrame = std::stoi(argv[resumeFrom]);
        } catch (const std::exception &) {
            args.resumeFromFrame = 0;
        }
        std::cout << "Resume from frame (arg): " << args.resumeFromFrame
                  << '\n' << std::flush;
    }
    if (argc > static_cast<int>(resumeSourceDir)) {
        args.resumeSourceDir = argv[resumeSourceDir];
        std::cout << "Resume source dir (arg): " << args.resumeSourceDir
                  << '\n' << std::flush;
    }

    return args;
}

CellLumenArgs initCellLumenArgs(int argc, char *argv[])
{
    CellLumenArgs args;
    args.inputFile = argv[2];
    args.output = argv[3];
    args.config = argv[4];
    args.csvOutput = argv[5];
    if (argc > 6)
    {
        args.initialPriorCsv = argv[6];
    }

    std::cout << "Loading CellLumen args:\n";
    std::cout << "Input frame: " << args.inputFile << '\n' << std::flush;
    std::cout << "Output folder: " << args.output << '\n' << std::flush;
    std::cout << "Config file: " << args.config << '\n' << std::flush;
    std::cout << "CSV output: " << args.csvOutput << '\n' << std::flush;
    if (!args.initialPriorCsv.empty())
    {
        std::cout << "Initial prior CSV: " << args.initialPriorCsv << '\n'
                  << std::flush;
    }
    return args;
}

int main(int argc, char *argv[])
{
    // Suppress OpenCV TIFF warnings (ColorMap tag noise from microscopy TIFFs)
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    // Note: progress/status lines use std::endl for immediate visibility
    // through pipes (tee). Inner-loop diagnostics use '\n' for performance.

    if (argc >= 2 && std::string(argv[1]) == "--lineage-tree")
    {
        LineageTreeCreator::RenderOptions options;
        int argi = 2;
        while (argi < argc)
        {
            const std::string opt = argv[argi];
            if (opt == "--first-frame" && argi + 1 < argc)
            {
                options.firstFrame = std::stoi(argv[argi + 1]);
                argi += 2;
            }
            else if (opt == "--last-frame" && argi + 1 < argc)
            {
                options.lastFrame = std::stoi(argv[argi + 1]);
                argi += 2;
            }
            else if (opt == "--fps" && argi + 1 < argc)
            {
                options.fps = std::stod(argv[argi + 1]);
                argi += 2;
            }
            else
            {
                break;
            }
        }

        if (argc - argi < 2)
        {
            std::cerr << "Usage: celluniverse --lineage-tree [--first-frame N] [--last-frame N] [--fps F] "
                      << "<output.png|output.mp4> <cells.csv> [cells.csv ...]\n"
                      << "GIF output is handled by C++/scripts/make_lineage_tree_demo.py.\n";
            return 1;
        }

        std::vector<std::string> csvPaths;
        const std::string lineageOutput = argv[argi++];
        for (int i = argi; i < argc; ++i)
        {
            csvPaths.emplace_back(argv[i]);
        }

        const bool ok = LineageTreeCreator::renderCsvFiles(csvPaths, lineageOutput, options);
        return ok ? 0 : 1;
    }

    const std::string command = argc >= 2 ? std::string(argv[1]) : std::string();
    if (command == "--cell-lumen-shadow" || command == "--CellLumenShadow")
    {
        if (argc < 5)
        {
            std::cerr << "Usage: celluniverse --cell-lumen-shadow <input_frame.tif> "
                         "<output_dir> <config.yaml> [initial_prior.csv]\n";
            return 1;
        }

        const fs::path inputFrame = argv[2];
        const fs::path shadowOutput = argv[3];
        const std::string configPath = argv[4];
        BaseConfig config;
        loadConfig(configPath, config);
        if (argc > 5)
        {
            config.cellLumen.initialPriorCsvPath = argv[5];
            config.cellLumen.initialPriorClusterCollapseEnabled = true;
        }
        applyRuntimeOverrides(config);
        fs::create_directories(shadowOutput);
        CellLumen cellLumen(config, shadowOutput);
        const CellLumen::ShadowExportSummary summary =
            cellLumen.exportUltrackShadowArtifactsForFrame(inputFrame);
        std::cout << "[CellLumen Ultrack Shadow Complete] artifacts="
                  << summary.artifactDirectory
                  << " split_candidates=" << summary.splitCandidates
                  << " primary_split_candidates=" << summary.primarySplitCandidates
                  << " merged_candidates=" << summary.mergedCandidates
                  << " ambiguous_groups=" << summary.ambiguousGroups
                  << std::endl;
        return 0;
    }

    if (command == "--cell-lumen" || command == "--CellLumen")
    {
        if (argc < 6)
        {
            std::cerr << "Usage: celluniverse --cell-lumen <input_frame.tif> <output_dir> <config.yaml> <csv_output> [initial_prior.csv]\n";
            return 1;
        }

        CellLumenArgs args = initCellLumenArgs(argc, argv);
        BaseConfig config;
        loadConfig(args.config, config);
        if (!args.initialPriorCsv.empty())
        {
            // Standalone CellLumen keeps the old four-argument behavior by
            // default. A fifth argument explicitly enables the early initial
            // prior collapse for experiments that need legal initial.csv scale
            // information without changing the main tracking run.
            config.cellLumen.initialPriorCsvPath = args.initialPriorCsv;
            config.cellLumen.initialPriorClusterCollapseEnabled = true;
        }
        applyRuntimeOverrides(config);
        fs::create_directories(args.output);

        if (config.standaloneRuntimeProfileSelector.enabled)
        {
            std::vector<StandaloneRuntimeProfilePilotCell> pilotCells;
            try
            {
                const bool needsPilot =
                    StandaloneRuntimeProfileSelector::requiresPilotEvidence(
                        config.standaloneRuntimeProfileSelector);
                if (needsPilot)
                {
                    // Pilot geometry comes only from the current image. It is
                    // constructed solely when an authored rule asks for a
                    // pilot_* feature; raw-only dispatch cannot be blocked by
                    // a default-profile detection failure.
                    CellLumen pilotLumen(config, fs::path(args.output));
                    const std::vector<CellLumen::DetectedCell> pilotDetections =
                        pilotLumen.detectCellsForFrame(
                            fs::path(args.inputFile), false, false, false);
                    pilotCells.reserve(pilotDetections.size());
                    for (const auto &cell : pilotDetections)
                    {
                        pilotCells.push_back({
                            cell.centerScaled.x,
                            cell.centerScaled.y,
                            cell.centerScaled.z,
                            cell.majorRadius,
                            cell.bRadius,
                            cell.minorRadius
                        });
                    }
                }
                else
                {
                    std::cout << "[CellLumen Standalone Runtime Profile Pilot]"
                              << " required=0 skipped=raw_only_rules\n";
                }
                const StandaloneRuntimeProfileSelection selection =
                    StandaloneRuntimeProfileSelector::selectFromFile(
                        fs::path(args.inputFile),
                        pilotCells,
                        config.standaloneRuntimeProfileSelector,
                        std::cout,
                        std::cerr);
                if (!selection.ambiguous) {
                    applyStandaloneRuntimeProfile(
                        config,
                        selection.selectedProfile,
                        !args.initialPriorCsv.empty());
                } else {
                    std::cerr << "[WARN] CellLumen standalone runtime profile "
                              << "selector kept default profile: reason="
                              << selection.reason << " config_changed=0\n";
                }
            }
            catch (const std::exception &error)
            {
                // Only rules that explicitly require pilot evidence can enter
                // this path. Keep the established default profile on failure.
                std::cerr << "[WARN] CellLumen standalone runtime profile "
                          << "selector pilot failed; kept default profile: "
                          << error.what() << " config_changed=0\n";
            }
            catch (...)
            {
                std::cerr << "[WARN] CellLumen standalone runtime profile "
                          << "selector pilot failed with unknown error; kept "
                          << "default profile config_changed=0\n";
            }
        }

        config.printConfig();
        CellLumen cellLumen(config, fs::path(args.output));
        const std::vector<CellLumen::DetectedCell> cells =
            cellLumen.buildInitialCsvForFrame(
                fs::path(args.inputFile), fs::path(args.csvOutput));
        if (config.standaloneProfileShadowRouter.enabled)
        {
            // Run only after the legacy CSV and preview path has completed.
            // The observer receives copies of measured geometry and has no
            // reference to CellLumen or BaseConfig, so it cannot alter either.
            std::vector<StandaloneProfileShadowPilotCell> pilotCells;
            pilotCells.reserve(cells.size());
            for (const auto &cell : cells)
            {
                pilotCells.push_back({
                    cell.centerScaled.x,
                    cell.centerScaled.y,
                    cell.centerScaled.z,
                    cell.majorRadius,
                    cell.bRadius,
                    cell.minorRadius
                });
            }
            StandaloneProfileShadowRouter::observeAndLog(
                fs::path(args.inputFile),
                pilotCells,
                config.standaloneProfileShadowRouter,
                std::cout,
                std::cerr);
        }
        if (config.standaloneCandidateLedger.enabled)
        {
            // This second observer is additive evidence only. It receives a
            // const copy of existing centers and writes a separate ledger
            // after the legacy CSV is complete, so it cannot remove, move, or
            // append any Cell Lumen result.
            std::vector<StandaloneCandidateLedgerExistingCell> existingCells;
            existingCells.reserve(cells.size());
            for (const auto &cell : cells)
            {
                existingCells.push_back({
                    cell.centerScaled.x,
                    cell.centerScaled.y,
                    cell.zForCsv,
                    cell.majorRadius,
                    cell.bRadius,
                    cell.minorRadius
                });
            }
            StandaloneCandidateLedger::observeAndWrite(
                fs::path(args.inputFile),
                fs::path(args.output),
                existingCells,
                config.simulation.z_scaling,
                config.standaloneCandidateLedger,
                std::cout,
                std::cerr);
        }
        return 0;
    }

    // check user input
    if (argc < 7)
    {
        std::cerr << "Usage: celluniverse <firstFrame> <lastFrame> <input_pattern_or_dir_or_file> <output_dir> <config.yaml> <initial.csv>\n";
        return 1;
    }


    // parse args
    Args args = initArgs(argc, argv);

    // load config
    BaseConfig config;
    loadConfig(args.config, config);

    // CLI resume args (from run_celluniverse.sh INI preset) override whatever
    // was parsed from the YAML. Use argv-based detection so "absent CLI arg"
    // (argc < 8 / 9) does NOT clobber a YAML-set value.
    if (argc > static_cast<int>(resumeFrom)) {
        config.simulation.resume_from = args.resumeFromFrame;
    }
    if (argc > static_cast<int>(resumeSourceDir)) {
        config.simulation.resume_source_dir = args.resumeSourceDir;
    }

    applyRuntimeOverrides(config);

    // Resolve one frame with the conservative top-level configuration, then
    // choose the initial acquisition/phase profile from that frame's pixels
    // before any tracking state is created. Physical Z calibration is locked
    // here; an explicitly enabled raw-pixel scheduler may still change the
    // algorithm phase profile before later frames are loaded. The selected
    // initial profile may carry its own Z calibration and preprocessing, so
    // paths are resolved again afterward.
    // No dataset name, path token, frame number, or annotation is evidence.
    PathVec imageFilePaths = ImageHandler::getImageFilePaths(args.input, args.firstFrame, args.lastFrame, config);
    if (config.standaloneRuntimeProfileSelector.enabled && !imageFilePaths.empty())
    {
        std::vector<StandaloneRuntimeProfilePilotCell> pilotCells;
        try
        {
            const bool needsPilot =
                StandaloneRuntimeProfileSelector::requiresPilotEvidence(
                    config.standaloneRuntimeProfileSelector);
            if (needsPilot)
            {
                // A future profile may explicitly author pilot_* evidence. In
                // that case use an output-free detection on the first image,
                // matching standalone semantics. Current unified rules are
                // raw-only and therefore skip this extra pass.
                CellLumen pilotLumen(config, fs::path(args.output));
                const std::vector<CellLumen::DetectedCell> pilotDetections =
                    pilotLumen.detectCellsForFrame(
                        imageFilePaths.front(), false, false, false);
                pilotCells.reserve(pilotDetections.size());
                for (const auto &cell : pilotDetections)
                {
                    pilotCells.push_back({
                        cell.centerScaled.x,
                        cell.centerScaled.y,
                        cell.centerScaled.z,
                        cell.majorRadius,
                        cell.bRadius,
                        cell.minorRadius
                    });
                }
            }
            else
            {
                std::cout << "[CellLumen Tracking Runtime Profile Pilot]"
                          << " required=0 skipped=raw_only_rules\n";
            }

            const StandaloneRuntimeProfileSelection selection =
                StandaloneRuntimeProfileSelector::selectFromFile(
                    imageFilePaths.front(),
                    pilotCells,
                    config.standaloneRuntimeProfileSelector,
                    std::cout,
                    std::cerr);
            if (!selection.ambiguous)
            {
                const bool applied = applyStandaloneRuntimeProfile(
                    config, selection.selectedProfile, false);
                std::cout << "[CellLumen Tracking Acquisition Profile]"
                          << " initial_selected=" << selection.selectedProfile
                          << " z_calibration_locked=1"
                          << " per_frame_reselection="
                          << config.standaloneRuntimeProfileSelector
                                 .trackingPerFrameReselectionEnabled
                          << " config_applied=" << applied
                          << " evidence=first_frame_raw_pixels\n";
                imageFilePaths = ImageHandler::getImageFilePaths(
                    args.input, args.firstFrame, args.lastFrame, config);
            }
            else
            {
                std::cerr << "[WARN] CellLumen tracking acquisition selector "
                          << "kept default profile: reason="
                          << selection.reason
                          << " config_changed=0\n";
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "[WARN] CellLumen tracking acquisition selector "
                      << "kept default profile: " << error.what()
                      << " config_changed=0\n";
        }
        catch (...)
        {
            std::cerr << "[WARN] CellLumen tracking acquisition selector "
                      << "kept default profile after unknown error"
                      << " config_changed=0\n";
        }
    }

    // The required tracking initial.csv is a legal runtime prior and replaces
    // any non-portable authored path only after acquisition profile selection.
    applyTrackingInitialPriorOverride(config, args);
    config.printConfig();

    if (config.cellType == "ellipsoid" && config.cell) {
        Ellipsoid::cellConfig = *config.cell;
    }

    // load cells
    std::string firstFrameFile;
    if (!imageFilePaths.empty()) {
        firstFrameFile = imageFilePaths.front().filename().string();
        std::cout << "[INFO] firstFrameFile=" << firstFrameFile << '\n';
    } else {
        std::cerr << "[WARN] imageFilePaths is empty; cannot determine initial frame filename." << '\n';
    }

    if (config.simulation.quit_after_preprocessing) {
        CellUniverse preprocessOnlyLineage({}, imageFilePaths, config, args.output, args.firstFrame, args.continueFrom);
        preprocessOnlyLineage.preprocessAllFramesAlignedToMinimumBackground(false);
        std::cout << "[DEBUG] quit_after_preprocessing=true; exiting after preprocessing/load phase." << std::endl;
        return 0;
    }

    // load cells here
    CellFactory cellFactory(config);
    std::map<Path, std::vector<Ellipsoid>> cells = cellFactory.createCells(args.initial, config.simulation.z_slices / 2,
                                                                        config.simulation.z_scaling, firstFrameFile,
                                                                        config.simulation.initial_z_space);
    // create lineage
    CellUniverse lineage = CellUniverse(cells, imageFilePaths, config, args.output, args.firstFrame, args.continueFrom);
    const bool prepareAnalyzeOneFrame =
        (config.simulation.prepare_analyze_one_frame ||
         (config.cellLumen.enabled && config.cellLumen.fusionEnabled) ||
         (config.standaloneRuntimeProfileSelector.enabled &&
          config.standaloneRuntimeProfileSelector
              .trackingPerFrameReselectionEnabled)) &&
        !config.simulation.quit_after_preprocessing;
    if (prepareAnalyzeOneFrame) {
        std::cout << "[INFO] prepare_analyze_one_frame=true; each frame will be prepared immediately before optimize()."
                  << std::endl;
        if (config.cellLumen.enabled && config.cellLumen.fusionEnabled &&
            !config.simulation.prepare_analyze_one_frame) {
            std::cout << "[INFO] cell_lumen.fusionEnabled=true; forcing per-frame prepare so raw CellLumen rescue runs before optimization."
                      << std::endl;
        }
        if (config.standaloneRuntimeProfileSelector.enabled &&
            config.standaloneRuntimeProfileSelector
                .trackingPerFrameReselectionEnabled &&
            !config.simulation.prepare_analyze_one_frame) {
            std::cout << "[INFO] tracking pixel profile reselection enabled; "
                      << "forcing per-frame prepare so each selected profile "
                      << "preprocesses its own raw frame."
                      << std::endl;
        }
    } else {
        lineage.preprocessAllFramesAlignedToMinimumBackground(true);
    }

    // Checkpoint resume (Approach 2): resume_from is the absolute dataset
    // frame to analyze next. Load `{resume_source_dir}/checkpoints/
    // frame_{resume_from - 1:03d}.txt`, install its copied-forward cells into
    // the local frame corresponding to resume_from, then start the loop there.
    int loopStart = 0;
    if (config.simulation.resume_from > 0 && !config.simulation.resume_source_dir.empty()) {
        const int resumeFrame = config.simulation.resume_from;
        const int checkpointFrame = resumeFrame - 1;
        const int targetLocalFrame = resumeFrame - args.firstFrame;
        if (targetLocalFrame < 0 ||
            targetLocalFrame >= static_cast<int>(lineage.length())) {
            std::cerr << "[Resume] invalid resume_from=" << resumeFrame
                      << " for requested frame range [" << args.firstFrame
                      << "," << args.lastFrame << "]; aborting to avoid an invalid resume run\n";
            return 2;
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "frame_%03d.txt", checkpointFrame);
            const std::string ckptPath =
                config.simulation.resume_source_dir + "/checkpoints/" + buf;
            if (lineage.loadCheckpoint(checkpointFrame, targetLocalFrame, ckptPath)) {
                loopStart = targetLocalFrame;
                if (resumeFrame > args.firstFrame) {
                    std::cout << "[Resume] skipping absolute frames "
                              << args.firstFrame << ".." << (resumeFrame - 1)
                              << " (local 0.." << (loopStart - 1) << ")"
                              << " — loaded checkpoint from " << ckptPath << std::endl;
                } else {
                    std::cout << "[Resume] starting at absolute frame "
                              << resumeFrame
                              << " from checkpoint " << ckptPath
                              << " without replaying earlier frames" << std::endl;
                }
            } else {
                std::cerr << "[Resume] checkpoint load failed; aborting to avoid a duplicate or empty-state run\n";
                return 2;
            }
        }
    }

    // Run
    auto start = std::chrono::steady_clock::now();
    for (int frame = loopStart; frame < lineage.length(); ++frame)
    {
        // M2 Option A: lazy-load this frame's images (raw TIFF load +
        // percentile normalize + iterative preprocess). Constructor only
        // sampled for percentiles; actual frame data is loaded here.
        lineage.prepareFrame(frame);

        lineage.optimize(frame);

        lineage.copyCellsForward(frame + 1);

        lineage.saveImages(frame);

        lineage.saveCells(frame);

        if (config.simulation.release_analyzed_exported_frames) {
            // Release image-heavy stacks after exported outputs and saved cells.
            // Later frames use copied cells, checkpoints, and cached summaries.
            lineage.releaseFrameImages(frame);
        }

        // Checkpoint for potential future resume.
        lineage.saveCheckpoint(frame);
    }
    auto end = std::chrono::steady_clock::now(); // timer end


    // end this program
    std::chrono::duration<double> elapsed_seconds = end - start;

    std::cout << "Time elapsed: " << elapsed_seconds.count() << " seconds" << std::endl;

    return 0;
}
