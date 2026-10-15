#include "StandaloneRuntimeProfileSelector.hpp"
#include "StandaloneProfileShadowRouter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace
{

constexpr double kEpsilon = 1.0e-12;

double percentile(std::vector<float> values, double fraction)
{
    if (values.empty()) return 0.0;
    fraction = std::clamp(fraction, 0.0, 1.0);
    const size_t index = static_cast<size_t>(
        std::floor(fraction * static_cast<double>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

double median(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if ((values.size() % 2) != 0) return values[middle];
    return 0.5 * (values[middle - 1] + values[middle]);
}

std::vector<float> deterministicVolumeSample(const std::vector<cv::Mat> &volume,
                                             size_t limit = 240000)
{
    size_t total = 0;
    for (const auto &slice : volume) total += slice.total();
    const size_t stride = std::max<size_t>(1, (total + limit - 1) / limit);

    std::vector<float> sample;
    sample.reserve(std::min(total, limit));
    size_t linearIndex = 0;
    for (const auto &slice : volume)
    {
        cv::Mat asFloat;
        slice.convertTo(asFloat, CV_32F);
        for (int y = 0; y < asFloat.rows; ++y)
        {
            const float *row = asFloat.ptr<float>(y);
            for (int x = 0; x < asFloat.cols; ++x, ++linearIndex)
            {
                if ((linearIndex % stride) == 0 && std::isfinite(row[x]))
                    sample.push_back(row[x]);
            }
        }
    }
    return sample;
}

std::vector<cv::Mat> loadRawVolume(const std::filesystem::path &imageFile)
{
    if (!std::filesystem::exists(imageFile))
        throw std::runtime_error("runtime selector input image does not exist");

    std::vector<cv::Mat> input;
    std::string extension = imageFile.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (extension == ".tif" || extension == ".tiff")
    {
        cv::imreadmulti(imageFile.string(), input,
                        cv::IMREAD_ANYDEPTH | cv::IMREAD_GRAYSCALE);
    }
    else
    {
        cv::Mat image = cv::imread(
            imageFile.string(), cv::IMREAD_ANYDEPTH | cv::IMREAD_GRAYSCALE);
        if (!image.empty()) input.push_back(image);
    }
    if (input.empty())
        throw std::runtime_error("runtime selector could not read input image");
    return input;
}

bool isRawFeature(const std::string &feature)
{
    // Every rule that is not produced by the output-free pilot belongs to the
    // raw image audit. This also admits the richer image fingerprint names
    // shared with the shadow router without maintaining two fragile lists.
    return feature.rfind("pilot_", 0) != 0;
}

bool isPilotFeature(const std::string &feature)
{
    return feature.rfind("pilot_", 0) == 0;
}

std::string compactNumber(double value)
{
    std::ostringstream out;
    out << std::setprecision(6) << value;
    return out.str();
}

double softIntervalScore(
    double value,
    const StandaloneRuntimeProfileFeatureRule &rule)
{
    if (!std::isfinite(value)) return 0.0;
    if (value >= rule.minValue && value <= rule.maxValue) return 1.0;

    const double distance = value < rule.minValue
        ? rule.minValue - value
        : value - rule.maxValue;
    double scale = 1.0;
    if (std::isfinite(rule.minValue) && std::isfinite(rule.maxValue))
    {
        const double intervalWidth = std::max(0.0, rule.maxValue - rule.minValue);
        const double magnitude = std::max({
            1.0e-6,
            std::abs(rule.minValue),
            std::abs(rule.maxValue)});
        scale = std::max(intervalWidth, 0.10 * magnitude);
    }
    else
    {
        const double finiteBoundary = std::isfinite(rule.minValue)
            ? rule.minValue
            : rule.maxValue;
        scale = std::max(1.0e-6, 0.10 * std::abs(finiteBoundary));
    }
    return std::exp(-distance / scale);
}

} // namespace

namespace StandaloneRuntimeProfileSelector
{

bool requiresPilotEvidence(
    const StandaloneRuntimeProfileSelectorConfig &config)
{
    if (!config.enabled) return false;
    if (config.minPilotFeatureRules > 0) return true;
    for (const auto &profile : config.profiles)
    {
        for (const auto &rule : profile.features)
        {
            if (isPilotFeature(rule.feature)) return true;
        }
    }
    return false;
}

StandaloneRuntimeProfileEvidence computeRawEvidence(
    const std::vector<cv::Mat> &volume)
{
    StandaloneRuntimeProfileEvidence evidence;
    if (volume.empty() || volume.front().empty()) return evidence;
    evidence.slices = static_cast<int>(volume.size());
    evidence.rows = volume.front().rows;
    evidence.cols = volume.front().cols;

    const std::vector<float> sample = deterministicVolumeSample(volume);
    if (sample.empty()) return evidence;
    const double p50 = percentile(sample, 0.50);
    const double p995 = percentile(sample, 0.995);
    const double span = std::max(p995 - p50, kEpsilon);
    double finiteSum = 0.0;
    size_t finiteCount = 0;
    size_t tail10Count = 0;
    size_t tail20Count = 0;
    const double tail10Threshold = p50 + 0.10 * span;
    const double tail20Threshold = p50 + 0.20 * span;
    for (float value : sample)
    {
        if (!std::isfinite(value)) continue;
        finiteSum += value;
        ++finiteCount;
        if (value >= tail10Threshold) ++tail10Count;
        if (value >= tail20Threshold) ++tail20Count;
    }
    const double denominator = std::max<size_t>(1, finiteCount);
    evidence.features = {
        {"raw_slice_count", static_cast<double>(evidence.slices)},
        {"raw_xy_megapixels",
            static_cast<double>(evidence.rows) * evidence.cols / 1.0e6},
        {"raw_normalized_mean",
            ((finiteSum / denominator) - p50) / span},
        {"raw_normalized_tail_fraction_10", tail10Count / denominator},
        {"raw_normalized_tail_fraction_20", tail20Count / denominator}
    };

    // Reuse the already audited GT-free shadow fingerprint in the live
    // selector. It measures whole-volume geometry, contrast and blob scale
    // directly from pixels; no dataset path, frame number or annotation enters
    // this evidence. Keeping one implementation also prevents the observer and
    // the actual selector from silently disagreeing about a feature.
    const StandaloneProfileShadowFingerprint fingerprint =
        StandaloneProfileShadowRouter::computeImageFingerprint(volume);
    evidence.features.insert(
        fingerprint.features.begin(), fingerprint.features.end());
    return evidence;
}

std::map<std::string, double> computePilotEvidence(
    const std::vector<StandaloneRuntimeProfilePilotCell> &cells,
    int rows,
    int cols,
    int slices)
{
    std::map<std::string, double> features;
    features["pilot_candidate_count"] = static_cast<double>(cells.size());
    const double megapixels = std::max(
        1.0e-6, static_cast<double>(rows) * cols / 1.0e6);
    features["pilot_candidate_count_per_megapixel"] = cells.size() / megapixels;
    if (cells.empty()) return features;

    std::vector<double> nearest;
    std::vector<double> relativeRadii;
    const double minDimension = std::max(1, std::min(rows, cols));
    nearest.reserve(cells.size());
    relativeRadii.reserve(cells.size());
    for (size_t i = 0; i < cells.size(); ++i)
    {
        const auto &cell = cells[i];
        relativeRadii.push_back(std::cbrt(std::max(
            0.0, cell.majorRadius * cell.bRadius * cell.minorRadius)) /
            minDimension);
        double best = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < cells.size(); ++j)
        {
            if (i == j) continue;
            const double dx = cell.x - cells[j].x;
            const double dy = cell.y - cells[j].y;
            const double dz = cell.z - cells[j].z;
            best = std::min(best, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        if (std::isfinite(best)) nearest.push_back(best);
    }
    features["pilot_median_nn_physical"] = median(std::move(nearest));
    features["pilot_median_relative_radius"] = median(std::move(relativeRadii));
    features["pilot_slice_count"] = static_cast<double>(slices);

    std::vector<StandaloneProfileShadowPilotCell> shadowCells;
    shadowCells.reserve(cells.size());
    for (const auto &cell : cells)
    {
        shadowCells.push_back({
            cell.x, cell.y, cell.z,
            cell.majorRadius, cell.bRadius, cell.minorRadius
        });
    }
    const auto sharedPilot = StandaloneProfileShadowRouter::computePilotFeatures(
        shadowCells, rows, cols, slices);
    features.insert(sharedPilot.begin(), sharedPilot.end());
    return features;
}

StandaloneRuntimeProfileSelection selectFromEvidence(
    const StandaloneRuntimeProfileSelectorConfig &config,
    StandaloneRuntimeProfileEvidence rawEvidence,
    const std::map<std::string, double> &pilotEvidence)
{
    StandaloneRuntimeProfileSelection outcome;
    outcome.evidence = std::move(rawEvidence);
    outcome.evidence.features.insert(pilotEvidence.begin(), pilotEvidence.end());
    if (!config.enabled)
    {
        outcome.reason = "disabled";
        return outcome;
    }

    for (const auto &profile : config.profiles)
    {
        if (profile.profile.empty() || profile.features.empty()) continue;
        int rawRuleCount = 0;
        int pilotRuleCount = 0;
        bool matched = true;
        for (const auto &rule : profile.features)
        {
            if (isRawFeature(rule.feature)) ++rawRuleCount;
            if (isPilotFeature(rule.feature)) ++pilotRuleCount;
            const auto found = outcome.evidence.features.find(rule.feature);
            if (found == outcome.evidence.features.end() ||
                !std::isfinite(found->second) ||
                found->second < rule.minValue ||
                found->second > rule.maxValue)
            {
                matched = false;
                break;
            }
        }
        if (rawRuleCount < std::max(0, config.minRawFeatureRules) ||
            pilotRuleCount < std::max(0, config.minPilotFeatureRules))
        {
            matched = false;
        }
        if (matched && std::find(outcome.matchingProfiles.begin(),
                                outcome.matchingProfiles.end(),
                                profile.profile) == outcome.matchingProfiles.end())
        {
            // One behavior may have several independent evidence signatures.
            // Matching two signatures for the same profile is agreement, not
            // an ambiguous choice between two different algorithms.
            outcome.matchingProfiles.push_back(profile.profile);
        }
    }

    if (outcome.matchingProfiles.empty())
    {
        if (!config.softFallbackEnabled)
        {
            outcome.reason = "no_exact_evidence_match";
            return outcome;
        }

        // Compare only complete, sufficiently authored signatures. A profile
        // can own several signatures; its strongest one is the profile score.
        // Exact matches above always win, so this path handles acquisition
        // drift just outside a measured interval and never weakens ambiguity
        // protection between two exact algorithms.
        for (const auto &profile : config.profiles)
        {
            if (profile.profile.empty() || profile.features.empty()) continue;
            int rawRuleCount = 0;
            int pilotRuleCount = 0;
            double scoreSum = 0.0;
            bool completeEvidence = true;
            for (const auto &rule : profile.features)
            {
                if (isRawFeature(rule.feature)) ++rawRuleCount;
                if (isPilotFeature(rule.feature)) ++pilotRuleCount;
                const auto found = outcome.evidence.features.find(rule.feature);
                if (found == outcome.evidence.features.end() ||
                    !std::isfinite(found->second))
                {
                    completeEvidence = false;
                    break;
                }
                scoreSum += softIntervalScore(found->second, rule);
            }
            if (!completeEvidence ||
                rawRuleCount < std::max(0, config.minRawFeatureRules) ||
                pilotRuleCount < std::max(0, config.minPilotFeatureRules))
            {
                continue;
            }
            const double score = scoreSum /
                static_cast<double>(profile.features.size());
            auto existing = outcome.softProfileScores.find(profile.profile);
            if (existing == outcome.softProfileScores.end() ||
                score > existing->second)
            {
                outcome.softProfileScores[profile.profile] = score;
            }
        }
        std::vector<std::pair<std::string, double>> ranked(
            outcome.softProfileScores.begin(),
            outcome.softProfileScores.end());
        std::stable_sort(
            ranked.begin(), ranked.end(),
            [](const auto &lhs, const auto &rhs) {
                if (std::abs(lhs.second - rhs.second) > kEpsilon)
                    return lhs.second > rhs.second;
                return lhs.first < rhs.first;
            });
        if (ranked.empty())
        {
            outcome.reason = "no_complete_soft_evidence";
            return outcome;
        }
        outcome.softWinningScore = ranked.front().second;
        const double runnerUp = ranked.size() > 1 ? ranked[1].second : 0.0;
        outcome.softWinningMargin = outcome.softWinningScore - runnerUp;
        if (outcome.softWinningScore + kEpsilon <
            std::clamp(config.softFallbackMinScore, 0.0, 1.0))
        {
            outcome.reason = "soft_evidence_score_too_low";
            return outcome;
        }
        if (ranked.size() > 1 &&
            outcome.softWinningMargin + kEpsilon <
                std::max(0.0, config.softFallbackMinMargin))
        {
            outcome.reason = "soft_evidence_margin_ambiguous";
            return outcome;
        }
        outcome.selectedProfile = ranked.front().first;
        outcome.ambiguous = false;
        outcome.reason = "unique_soft_evidence_match";
        return outcome;
    }
    if (outcome.matchingProfiles.size() != 1)
    {
        outcome.reason = "multiple_exact_evidence_matches";
        return outcome;
    }
    outcome.selectedProfile = outcome.matchingProfiles.front();
    outcome.ambiguous = false;
    outcome.reason = "unique_exact_evidence_match";
    return outcome;
}

StandaloneRuntimeProfileSelection selectFromFile(
    const std::filesystem::path &imageFile,
    const std::vector<StandaloneRuntimeProfilePilotCell> &cells,
    const StandaloneRuntimeProfileSelectorConfig &config,
    std::ostream &out,
    std::ostream &warningOut) noexcept
{
    StandaloneRuntimeProfileSelection outcome;
    if (!config.enabled)
    {
        outcome.reason = "disabled";
        return outcome;
    }
    try
    {
        StandaloneRuntimeProfileEvidence raw = computeRawEvidence(
            loadRawVolume(imageFile));
        const auto pilot = computePilotEvidence(
            cells, raw.rows, raw.cols, raw.slices);
        outcome = selectFromEvidence(config, std::move(raw), pilot);

        out << "[CellLumen Standalone Runtime Profile Selector]"
            << " enabled=1"
            << " selected="
            << (outcome.selectedProfile.empty() ? "none" : outcome.selectedProfile)
            << " ambiguous=" << (outcome.ambiguous ? 1 : 0)
            << " reason=" << outcome.reason
            << " exact_matches=" << outcome.matchingProfiles.size()
            << " soft_winning_score="
            << compactNumber(outcome.softWinningScore)
            << " soft_winning_margin="
            << compactNumber(outcome.softWinningMargin);
        for (const auto &score : outcome.softProfileScores)
            out << " soft_score_" << score.first << '='
                << compactNumber(score.second);
        for (const auto &feature : outcome.evidence.features)
            out << ' ' << feature.first << '=' << compactNumber(feature.second);
        out << '\n';
        return outcome;
    }
    catch (const std::exception &error)
    {
        outcome.reason = "evidence_error";
        warningOut << "[WARN] CellLumen standalone runtime profile selector "
                   << "kept default profile: " << error.what()
                   << " config_changed=0\n";
        return outcome;
    }
    catch (...)
    {
        outcome.reason = "unknown_evidence_error";
        warningOut << "[WARN] CellLumen standalone runtime profile selector "
                   << "kept default profile after unknown evidence error"
                   << " config_changed=0\n";
        return outcome;
    }
}

} // namespace StandaloneRuntimeProfileSelector
