#ifndef STANDALONE_RUNTIME_PROFILE_SELECTOR_HPP
#define STANDALONE_RUNTIME_PROFILE_SELECTOR_HPP

#include "StandaloneRuntimeProfileSelectorTypes.hpp"

#include <filesystem>
#include <iosfwd>
#include <map>
#include <opencv2/core.hpp>
#include <vector>

namespace StandaloneRuntimeProfileSelector
{

// Public in-memory helpers keep focused tests free of TIFF artifacts.
StandaloneRuntimeProfileEvidence computeRawEvidence(
    const std::vector<cv::Mat> &volume);

std::map<std::string, double> computePilotEvidence(
    const std::vector<StandaloneRuntimeProfilePilotCell> &cells,
    int rows,
    int cols,
    int slices);

// Raw-only profile rules must not pay for, or depend on, a complete default
// Cell Lumen run. The caller uses this audit before constructing a pilot.
bool requiresPilotEvidence(
    const StandaloneRuntimeProfileSelectorConfig &config);

StandaloneRuntimeProfileSelection selectFromEvidence(
    const StandaloneRuntimeProfileSelectorConfig &config,
    StandaloneRuntimeProfileEvidence rawEvidence,
    const std::map<std::string, double> &pilotEvidence);

// This function never throws. Missing or ambiguous evidence keeps the caller
// on its already loaded default profile.
StandaloneRuntimeProfileSelection selectFromFile(
    const std::filesystem::path &imageFile,
    const std::vector<StandaloneRuntimeProfilePilotCell> &cells,
    const StandaloneRuntimeProfileSelectorConfig &config,
    std::ostream &out,
    std::ostream &warningOut) noexcept;

} // namespace StandaloneRuntimeProfileSelector

#endif
