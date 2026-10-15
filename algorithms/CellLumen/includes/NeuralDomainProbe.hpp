#pragma once
#include "StandaloneRuntimeProfileSelectorTypes.hpp"
#include <cmath>
#include <set>
#include <string>

namespace NeuralDomainProbe {
// This grants permission only to extract image features and check the frozen
// training domain. It does not authorize a model forward or change the profile.
inline bool eligible(bool enabled, int responseSchema, bool optIn,
                     bool selectorEnabled, bool needsPilot,
                     const StandaloneRuntimeProfileSelection &selection,
                     const std::string &activeProfile,
                     const std::string &modelProfile) {
    if (!enabled || responseSchema != 2 || !optIn || !selectorEnabled || needsPilot ||
        modelProfile.empty() || activeProfile != modelProfile || !selection.ambiguous ||
        !selection.selectedProfile.empty() || !selection.matchingProfiles.empty() ||
        selection.reason != "soft_evidence_margin_ambiguous") return false;
    const auto winner = selection.softProfileScores.find(modelProfile);
    if (winner == selection.softProfileScores.end() || !std::isfinite(winner->second)) return false;
    for (const auto &entry : selection.softProfileScores) {
        if (!std::isfinite(entry.second) || entry.second < 0 || entry.second > 1) return false;
        if (entry.first != modelProfile && entry.second >= winner->second) return false;
    }
    return selection.softProfileScores.size() > 1;
}

// Return the actual unique maximum, never the configured model's name. Equal
// maxima and invalid scorecards have no winner; no new score margin is used.
inline std::string uniqueSoftWinner(const std::map<std::string, double> &scores) {
    std::string winner;
    double maximum = -1.0;
    bool tied = false;
    for (const auto &entry : scores) {
        if (entry.first.empty() || !std::isfinite(entry.second) || entry.second < 0 || entry.second > 1)
            return {};
        if (entry.second > maximum) {
            maximum = entry.second;
            winner = entry.first;
            tied = false;
        } else if (entry.second == maximum) {
            tied = true;
        }
    }
    return tied ? std::string{} : winner;
}

inline bool eligibleForPolicy(bool enabled, int responseSchema, bool optIn,
                              bool selectorEnabled, bool needsPilot, bool selectionFresh,
                              const StandaloneRuntimeProfileSelection &selection,
                              const std::string &activeProfile,
                              const std::string &modelProfile,
                              const std::string &policy,
                              const std::string &defaultProfile,
                              bool softFallbackEnabled,
                              const std::vector<std::string> &configuredProfileNames) {
    if (!selectionFresh) return false;
    if (policy == "eligible_soft_winner_v1")
        return eligible(enabled, responseSchema, optIn, selectorEnabled, needsPilot,
                        selection, activeProfile, modelProfile);
    if (policy != "ambiguous_default_range_v1") return false;
    // This opt-in extends only an undecided default Pavac route. Explicit
    // foreign selections and exact-match ambiguity remain protected.
    if (!enabled || responseSchema != 2 || !optIn || !selectorEnabled || needsPilot ||
        !softFallbackEnabled || modelProfile != "PAVAC_V3_DEFAULT" ||
        activeProfile != modelProfile || defaultProfile != modelProfile ||
        !selection.ambiguous || !selection.selectedProfile.empty() ||
        !selection.matchingProfiles.empty() || selection.reason != "soft_evidence_margin_ambiguous")
        return false;
    std::set<std::string> configured;
    for (const auto &name : configuredProfileNames)
        if (name.empty() || !configured.insert(name).second) return false;
    if (configured.size() < 2 || !configured.count(modelProfile) ||
        configured.size() != selection.softProfileScores.size()) return false;
    for (const auto &entry : selection.softProfileScores)
        if (!configured.count(entry.first)) return false;
    return !uniqueSoftWinner(selection.softProfileScores).empty();
}
}
