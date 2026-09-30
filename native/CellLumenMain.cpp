#include "CellLumen.hpp"
#include "ConfigTypes.hpp"
#include "Ellipsoid.hpp"
#include "StandaloneRuntimeProfileSelector.hpp"
#include "yaml-cpp/yaml.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

namespace
{
bool parseRuntimeSeed(const std::string &text, std::uint32_t &seed)
{
    if (text.empty())
    {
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
    if (threadEnv != nullptr && std::string(threadEnv).size() > 0)
    {
        try
        {
            config.simulation.parallel_threads = std::stoi(threadEnv);
        }
        catch (const std::exception &)
        {
            std::cerr << "[WARN] Ignoring invalid CELLUNIVERSE_THREADS=" << threadEnv << '\n';
        }
    }

    config.simulation.parallel_threads = std::max(1, config.simulation.parallel_threads);
    config.simulation.parallel_min_slices = std::max(1, config.simulation.parallel_min_slices);
    const unsigned int hardwareThreads = std::thread::hardware_concurrency();
    if (hardwareThreads > 0 &&
        config.simulation.parallel_threads > static_cast<int>(hardwareThreads))
    {
        config.simulation.parallel_threads = static_cast<int>(hardwareThreads);
    }
    cv::setNumThreads(config.simulation.parallel_threads);
#ifdef _OPENMP
    omp_set_num_threads(config.simulation.parallel_threads);
#endif

    const char *seedEnv = std::getenv("CELLUNIVERSE_SEED");
    const std::string seedEnvText = seedEnv == nullptr ? std::string() : std::string(seedEnv);
    const std::string configSeedText = config.simulation.random_seed;
    std::uint32_t runtimeSeed = 0;
    std::string seedSource;

    if (!seedEnvText.empty() && parseRuntimeSeed(seedEnvText, runtimeSeed))
    {
        seedSource = "CELLUNIVERSE_SEED";
    }
    if (seedSource.empty() && !configSeedText.empty() &&
        configSeedText != "auto" && configSeedText != "random_device" &&
        parseRuntimeSeed(configSeedText, runtimeSeed))
    {
        seedSource = "config.random_seed";
    }
    if (seedSource.empty())
    {
        runtimeSeed = static_cast<std::uint32_t>(std::random_device{}());
        seedSource = "random_device";
    }

    configureCellUniverseRandomSeed(runtimeSeed, seedSource);
    config.simulation.random_seed = std::to_string(runtimeSeed);
    std::cout << "[Runtime Parallelism] threads=" << config.simulation.parallel_threads
              << " hardware_concurrency=" << hardwareThreads << std::endl;
    std::cout << "[Runtime Random] seed=" << runtimeSeed
              << " source=" << seedSource << std::endl;
}

bool applyStandaloneRuntimeProfile(
    BaseConfig &config,
    const std::string &selectedProfile,
    bool preserveExplicitInitialPriorOverride)
{
    if (selectedProfile.empty()) return false;
    const auto selected = std::find_if(
        config.runtimeDensityProfiles.begin(),
        config.runtimeDensityProfiles.end(),
        [&selectedProfile](const BaseConfig::RuntimeDensityProfile &profile) {
            return profile.name == selectedProfile;
        });
    if (selected == config.runtimeDensityProfiles.end())
    {
        std::cerr << "[WARN] CellLumen standalone runtime profile selector "
                  << "kept default profile because selected profile is not "
                  << "present in expanded runtime profiles: "
                  << selectedProfile << " config_changed=0\n";
        return false;
    }
    if (config.runtimeDensityActiveProfile == selectedProfile)
    {
        std::cout << "[CellLumen Standalone Runtime Profile Apply]"
                  << " selectedProfile=" << selectedProfile
                  << " config_changed=0\n";
        return true;
    }

    BaseConfig selectedConfig;
    selectedConfig.explodeConfig(selected->expandedConfig);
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
    const std::string initialPriorPath = config.cellLumen.initialPriorCsvPath;

    selectedConfig.runtimeDensityProfiles = runtimeProfiles;
    selectedConfig.runtimeDensityProfileSelectionEnabled = runtimeEnabled;
    selectedConfig.runtimeDensityProfileMetric = runtimeMetric;
    selectedConfig.runtimeDensityDefaultProfile = runtimeDefault;
    selectedConfig.runtimeDensityActiveProfile = selectedProfile;
    selectedConfig.standaloneProfileShadowRouter = shadowRouter;
    selectedConfig.standaloneCandidateLedger = candidateLedger;
    selectedConfig.standaloneRuntimeProfileSelector = runtimeSelector;
    selectedConfig.simulation.parallel_threads = parallelThreads;
    selectedConfig.simulation.parallel_min_slices = parallelMinSlices;
    selectedConfig.simulation.resume_from = resumeFrom;
    selectedConfig.simulation.resume_source_dir = resumeSourceDir;
    selectedConfig.simulation.random_seed = randomSeed;
    if (preserveExplicitInitialPriorOverride)
    {
        selectedConfig.cellLumen.initialPriorClusterCollapseEnabled =
            initialPriorEnabled;
        selectedConfig.cellLumen.initialPriorCsvPath = initialPriorPath;
    }

    config = std::move(selectedConfig);
    if (config.cell) Ellipsoid::cellConfig = *config.cell;
    std::cout << "[CellLumen Standalone Runtime Profile Apply]"
              << " selectedProfile=" << selectedProfile
              << " config_changed=1\n";
    return true;
}

void selectStandaloneRuntimeProfile(BaseConfig &config,
                                    const fs::path &inputFile,
                                    const fs::path &outputDir,
                                    bool explicitInitialPrior)
{
    if (!config.standaloneRuntimeProfileSelector.enabled) return;
    std::vector<StandaloneRuntimeProfilePilotCell> pilotCells;
    try
    {
        if (StandaloneRuntimeProfileSelector::requiresPilotEvidence(
                config.standaloneRuntimeProfileSelector))
        {
            CellLumen pilotLumen(config, outputDir);
            const auto pilotDetections = pilotLumen.detectCellsForFrame(
                inputFile, false, false, false);
            pilotCells.reserve(pilotDetections.size());
            for (const auto &cell : pilotDetections)
            {
                pilotCells.push_back({
                    cell.centerScaled.x,
                    cell.centerScaled.y,
                    cell.centerScaled.z,
                    cell.majorRadius,
                    cell.bRadius,
                    cell.minorRadius,
                });
            }
        }
        else
        {
            std::cout << "[CellLumen Standalone Runtime Profile Pilot]"
                      << " required=0 skipped=raw_only_rules\n";
        }
        const auto selection = StandaloneRuntimeProfileSelector::selectFromFile(
            inputFile,
            pilotCells,
            config.standaloneRuntimeProfileSelector,
            std::cout,
            std::cerr);
        if (!selection.ambiguous)
        {
            applyStandaloneRuntimeProfile(
                config, selection.selectedProfile, explicitInitialPrior);
        }
        else
        {
            std::cerr << "[WARN] CellLumen standalone runtime profile selector "
                      << "kept default profile: reason=" << selection.reason
                      << " config_changed=0\n";
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << "[WARN] CellLumen standalone runtime profile selector "
                  << "pilot failed; kept default profile: " << error.what()
                  << " config_changed=0\n";
    }
    catch (...)
    {
        std::cerr << "[WARN] CellLumen standalone runtime profile selector "
                  << "pilot failed with unknown error; kept default profile "
                  << "config_changed=0\n";
    }
}
}

int main(int argc, char *argv[])
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    if (argc < 6 || (std::string(argv[1]) != "--cell-lumen" && std::string(argv[1]) != "--CellLumen"))
    {
        std::cerr << "Usage: celluniverse --cell-lumen <input_frame.tif> <output_dir> <config.yaml> <csv_output> [initial_prior.csv]\n";
        return 1;
    }

    const fs::path inputFile = argv[2];
    const fs::path outputDir = argv[3];
    const fs::path configPath = argv[4];
    const fs::path csvOutput = argv[5];

    BaseConfig config;
    YAML::Node node = CellUniverseConfig::loadConfigYamlNode(configPath.string());
    config.explodeConfig(node);
    if (argc > 6)
    {
        config.cellLumen.initialPriorCsvPath = argv[6];
        config.cellLumen.initialPriorClusterCollapseEnabled = true;
    }
    applyRuntimeOverrides(config);
    selectStandaloneRuntimeProfile(
        config, inputFile, outputDir, argc > 6);
    config.printConfig();

    fs::create_directories(outputDir);
    CellLumen cellLumen(config, outputDir);
    cellLumen.buildInitialCsvForFrame(inputFile, csvOutput);
    return 0;
}
