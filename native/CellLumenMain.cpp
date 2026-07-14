#include "CellLumen.hpp"
#include "ConfigTypes.hpp"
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
    config.printConfig();

    fs::create_directories(outputDir);
    CellLumen cellLumen(config, outputDir);
    cellLumen.buildInitialCsvForFrame(inputFile, csvOutput);
    return 0;
}
