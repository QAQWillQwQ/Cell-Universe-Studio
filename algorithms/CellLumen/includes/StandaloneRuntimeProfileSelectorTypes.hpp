#ifndef STANDALONE_RUNTIME_PROFILE_SELECTOR_TYPES_HPP
#define STANDALONE_RUNTIME_PROFILE_SELECTOR_TYPES_HPP

#include <limits>
#include <map>
#include <string>
#include <vector>

// Live standalone profile replacement is deliberately separate from the
// observer-only shadow router. A configuration must explicitly opt in here,
// and every rule is evaluated from the current image and pilot segmentation.
struct StandaloneRuntimeProfileFeatureRule
{
    std::string feature;
    double minValue = -std::numeric_limits<double>::infinity();
    double maxValue = std::numeric_limits<double>::infinity();
};

struct StandaloneRuntimeProfileRule
{
    std::string profile;
    std::vector<StandaloneRuntimeProfileFeatureRule> features;
};

struct StandaloneRuntimeProfileSelectorConfig
{
    // Default false protects every established YAML and standalone result.
    bool enabled = false;
    // Tracking may opt in to evaluating the same raw-pixel rules before each
    // frame is loaded.  This is separate from `enabled`: historical unified
    // YAMLs selected one acquisition profile at startup and must keep doing so
    // unless they explicitly request per-frame phase adaptation.
    bool trackingPerFrameReselectionEnabled = false;
    int minRawFeatureRules = 1;
    int minPilotFeatureRules = 1;
    // Exact authored intervals stay authoritative. This default-off fallback
    // is used only when no profile matches every interval, allowing a nearby
    // pixel signature to select a profile instead of silently becoming the
    // default acquisition. Scores are normalized by each interval width.
    bool softFallbackEnabled = false;
    double softFallbackMinScore = 0.70;
    double softFallbackMinMargin = 0.08;
    std::vector<StandaloneRuntimeProfileRule> profiles;
};

struct StandaloneRuntimeProfilePilotCell
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double majorRadius = 0.0;
    double bRadius = 0.0;
    double minorRadius = 0.0;
};

struct StandaloneRuntimeProfileEvidence
{
    int slices = 0;
    int rows = 0;
    int cols = 0;
    std::map<std::string, double> features;
};

struct StandaloneRuntimeProfileSelection
{
    std::string selectedProfile;
    bool ambiguous = true;
    std::string reason = "not_evaluated";
    std::vector<std::string> matchingProfiles;
    std::map<std::string, double> softProfileScores;
    double softWinningScore = 0.0;
    double softWinningMargin = 0.0;
    StandaloneRuntimeProfileEvidence evidence;
};

#endif
