#ifndef STANDALONE_PROFILE_SHADOW_ROUTER_HPP
#define STANDALONE_PROFILE_SHADOW_ROUTER_HPP

#include "StandaloneProfileShadowTypes.hpp"

#include <filesystem>
#include <iosfwd>
#include <opencv2/core.hpp>
#include <vector>

namespace StandaloneProfileShadowRouter
{

// These two functions are kept public so synthetic in-memory volumes and
// candidates can test the observer without writing TIFF files.
StandaloneProfileShadowFingerprint computeImageFingerprint(
    const std::vector<cv::Mat> &volume);

std::map<std::string, double> computePilotFeatures(
    const std::vector<StandaloneProfileShadowPilotCell> &cells,
    int rows,
    int cols,
    int slices);

StandaloneProfileShadowOutcome scoreProfiles(
    const StandaloneProfileShadowRouterConfig &config,
    const StandaloneProfileShadowFingerprint &fingerprint,
    const std::map<std::string, double> &pilotFeatures = {});

void observeAndLog(
    const std::filesystem::path &imageFile,
    const std::vector<StandaloneProfileShadowPilotCell> &cells,
    const StandaloneProfileShadowRouterConfig &config,
    std::ostream &out,
    std::ostream &warningOut) noexcept;

} // namespace StandaloneProfileShadowRouter

#endif
