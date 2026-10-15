#ifndef STANDALONE_PROFILE_SHADOW_TYPES_HPP
#define STANDALONE_PROFILE_SHADOW_TYPES_HPP

#include <limits>
#include <map>
#include <string>
#include <vector>

// A shadow rule is evidence only. It never stores an expanded Cell Lumen
// configuration, which makes it impossible for the observer to apply a
// profile by accident.
struct StandaloneProfileShadowFeatureRule
{
    std::string feature;
    double minValue = -std::numeric_limits<double>::infinity();
    double maxValue = std::numeric_limits<double>::infinity();
    double softMargin = 0.0;
    double weight = 1.0;
};

struct StandaloneProfileShadowProfileRule
{
    std::string profile;
    double minEvidenceCoverage = -1.0;
    std::vector<StandaloneProfileShadowFeatureRule> features;
};

struct StandaloneProfileShadowRouterConfig
{
    // Default false is intentional. Shadow collection must be explicitly
    // requested by a unified YAML and still cannot change the active profile.
    bool enabled = false;
    bool usePilotMetrics = true;
    double ambiguityMargin = 0.08;
    double minEvidenceCoverage = 0.55;
    double minRecommendedScore = 0.55;
    std::vector<StandaloneProfileShadowProfileRule> profiles;
};

struct StandaloneProfileShadowFingerprint
{
    int slices = 0;
    int rows = 0;
    int cols = 0;
    std::map<std::string, double> features;
};

struct StandaloneProfileShadowPilotCell
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double majorRadius = 0.0;
    double bRadius = 0.0;
    double minorRadius = 0.0;
};

struct StandaloneProfileShadowProfileScore
{
    std::string profile;
    double rawScore = 0.0;
    double adjustedScore = 0.0;
    double evidenceCoverage = 0.0;
    int observedFeatureCount = 0;
    int configuredFeatureCount = 0;
    bool sufficientEvidence = false;
    std::vector<std::string> evidence;
};

struct StandaloneProfileShadowOutcome
{
    std::string recommendedProfile;
    bool ambiguous = true;
    std::string reason = "not_evaluated";
    double winningMargin = 0.0;
    std::vector<StandaloneProfileShadowProfileScore> scores;
};

#endif
