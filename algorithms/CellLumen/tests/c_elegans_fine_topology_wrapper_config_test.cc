#include "ConfigTypes.hpp"

#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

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

std::string emitted(const YAML::Node &node)
{
    YAML::Emitter emitter;
    emitter << node;
    return emitter.c_str();
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: config_test CE_BASE CE_WRAPPER\n";
        return 2;
    }
    const YAML::Node rawWrapper = YAML::LoadFile(argv[2]);
    const YAML::Node base = CellUniverseConfig::loadConfigYamlNode(argv[1]);
    const YAML::Node wrapper = CellUniverseConfig::loadConfigYamlNode(argv[2]);

    // Studio recursively merges the wrapper before selecting the unified
    // expanded_config used for a C++ center run. An ordinary root cell_lumen
    // override would be discarded by that profile selection, so the independent
    // mapping is intentionally metadata for Studio's FineTopology launcher.
    expect(rawWrapper["fine_topology"] &&
               rawWrapper["fine_topology"]["fineTopologyPrototypeEnabled"],
           "wrapper keeps FineTopology in one independent top-level mapping");
    expect(!rawWrapper["cell_lumen"],
           "wrapper does not override the CE center detector mapping");

    // Compare every C++ section that can affect center generation. The C++
    // parser ignores unrelated mappings, so this checks behavior without
    // pretending that FineTopology is a C++ center-runtime feature.
    expect(emitted(base["cell"]) == emitted(wrapper["cell"]),
           "wrapper preserves the CE default cell config exactly");
    expect(emitted(base["simulation"]) == emitted(wrapper["simulation"]),
           "wrapper preserves the CE default simulation config exactly");
    expect(emitted(base["prob"]) == emitted(wrapper["prob"]),
           "wrapper preserves the CE default probability config exactly");
    expect(emitted(base["cell_lumen"]) == emitted(wrapper["cell_lumen"]),
           "wrapper preserves the CE default center detector config exactly");
    expect(emitted(base["runtime_density_profiles"]) ==
               emitted(wrapper["runtime_density_profiles"]),
           "wrapper preserves all CE runtime density profiles exactly");
    return failures == 0 ? 0 : 1;
}
