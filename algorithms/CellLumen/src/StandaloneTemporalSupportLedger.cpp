#include "StandaloneTemporalSupportLedger.hpp"

#include "StandaloneCandidateLedger.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace
{

struct EvidenceNode
{
    int frameIndex = -1;
    const StandaloneCandidateLedgerEntry *entry = nullptr;
    double evidenceScore = 0.0;
};

struct TemporalTrack
{
    std::vector<EvidenceNode> nodes;
    std::vector<double> linkCosts;
};

double physicalDistance(double ax,
                        double ay,
                        double az,
                        double bx,
                        double by,
                        double bz,
                        double zScaling)
{
    const double dx = ax - bx;
    const double dy = ay - by;
    const double dz = (az - bz) * zScaling;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double positiveRatio(double a, double b)
{
    if (!(a > 0.0) || !(b > 0.0)) return 1.0;
    return a / b;
}

double evidenceScore(const StandaloneCandidateLedgerEntry &entry)
{
    const double prominence = std::max(0.0, entry.dogProminence);
    const double snr = std::max(0.0, entry.localRawSnr);
    const double scales = std::max(1, entry.persistentScaleCount);
    const double support = std::max(1, entry.supportVoxelCount);
    return std::log1p(prominence) * std::log1p(snr) *
        std::sqrt(static_cast<double>(scales)) * std::log1p(support);
}

bool finiteEntry(const StandaloneCandidateLedgerEntry &entry)
{
    return std::isfinite(entry.centroidX) && std::isfinite(entry.centroidY) &&
        std::isfinite(entry.centroidZRaw) && std::isfinite(entry.seedX) &&
        std::isfinite(entry.seedY) && std::isfinite(entry.seedZRaw) &&
        std::isfinite(entry.bestSigmaXY) && std::isfinite(entry.dogProminence) &&
        std::isfinite(entry.localRawSnr) && std::isfinite(entry.supportPhysicalSpan) &&
        std::isfinite(entry.pcaAspect);
}

bool elongatedEvidence(const StandaloneCandidateLedgerEntry &entry)
{
    return entry.pcaAspect >= 3.0 ||
        (entry.bestSigmaXY > 0.0 &&
         entry.supportPhysicalSpan >= 5.0 * entry.bestSigmaXY);
}

bool eligibleEvidence(const StandaloneCandidateLedgerEntry &entry,
                      const StandaloneTemporalSupportLedgerConfig &config)
{
    if (!finiteEntry(entry) || entry.supportVoxelCount < config.minSupportVoxels ||
        entry.dogProminence < config.minDogProminence ||
        entry.localRawSnr < config.minLocalSnr)
    {
        return false;
    }
    // The temporal observer intentionally owns a lower voxel gate than the
    // single-frame ready tier, so a support_too_small row may still be useful.
    // Overflow remains legal only when its measured shape is clipped or long;
    // this preserves real boundary cells and MDA ridges without accepting an
    // arbitrary frame-wide foreground component.
    if (entry.status == "support_too_large" &&
        !entry.supportTouchesBoundary && !elongatedEvidence(entry))
        return false;
    return entry.status != "support_span_too_small" &&
        entry.status != "same_support_as_stronger_peak";
}

std::vector<EvidenceNode> selectFrameEvidence(
    const StandaloneTemporalSupportFrameEvidence &frame,
    int frameIndex,
    const StandaloneTemporalSupportLedgerConfig &config)
{
    std::vector<EvidenceNode> eligible;
    eligible.reserve(frame.ledger.entries.size());
    for (const auto &entry : frame.ledger.entries)
    {
        if (!eligibleEvidence(entry, config)) continue;
        eligible.push_back({frameIndex, &entry, evidenceScore(entry)});
    }
    std::stable_sort(eligible.begin(), eligible.end(), [](const auto &a, const auto &b) {
        if (a.evidenceScore != b.evidenceScore) return a.evidenceScore > b.evidenceScore;
        if (a.entry->supportTouchesBoundary != b.entry->supportTouchesBoundary)
            return a.entry->supportTouchesBoundary;
        return a.entry->pcaAspect > b.entry->pcaAspect;
    });

    const int limit = std::max(0, config.maxEvidencePerFrame);
    if (limit == 0 || static_cast<int>(eligible.size()) <= limit) return eligible;

    // Texture-heavy frames can otherwise consume the entire bounded pool.
    // Reserve evidence slots for clipped and elongated supports before filling
    // by raw evidence score. This is shape-based and never uses annotations.
    const int reserveEach = std::max(1, limit / 8);
    std::vector<EvidenceNode> selected;
    selected.reserve(static_cast<std::size_t>(limit));
    std::unordered_set<const StandaloneCandidateLedgerEntry *> used;
    auto reserve = [&](auto predicate) {
        int count = 0;
        for (const auto &node : eligible)
        {
            if (count >= reserveEach || static_cast<int>(selected.size()) >= limit) break;
            if (!predicate(*node.entry) || used.count(node.entry) != 0) continue;
            selected.push_back(node);
            used.insert(node.entry);
            ++count;
        }
    };
    reserve([](const auto &entry) { return entry.supportTouchesBoundary; });
    reserve([](const auto &entry) { return elongatedEvidence(entry); });
    for (const auto &node : eligible)
    {
        if (static_cast<int>(selected.size()) >= limit) break;
        if (used.insert(node.entry).second) selected.push_back(node);
    }
    std::stable_sort(selected.begin(), selected.end(), [](const auto &a, const auto &b) {
        return a.evidenceScore > b.evidenceScore;
    });
    return selected;
}

double linkCost(const EvidenceNode &previous,
                const EvidenceNode &current,
                double zScaling,
                const StandaloneTemporalSupportLedgerConfig &config)
{
    const int frameGap = current.frameIndex - previous.frameIndex;
    if (frameGap <= 0 || frameGap > config.maxMissingFrameGap + 1)
        return std::numeric_limits<double>::infinity();

    const auto &a = *previous.entry;
    const auto &b = *current.entry;
    const double scaleRatio = positiveRatio(b.bestSigmaXY, a.bestSigmaXY);
    if (scaleRatio < config.minScaleRatio || scaleRatio > config.maxScaleRatio)
        return std::numeric_limits<double>::infinity();

    const double spanRatio = positiveRatio(
        std::max(b.supportPhysicalSpan, 2.0 * b.bestSigmaXY),
        std::max(a.supportPhysicalSpan, 2.0 * a.bestSigmaXY));
    if (spanRatio < config.minSpanRatio || spanRatio > config.maxSpanRatio)
        return std::numeric_limits<double>::infinity();

    double aspectCost = 0.0;
    if (a.pcaAspect > 0.0 && b.pcaAspect > 0.0)
    {
        aspectCost = std::abs(std::log(b.pcaAspect / a.pcaAspect));
        if (aspectCost > config.maxAspectLogChange)
            return std::numeric_limits<double>::infinity();
    }

    const double spanA = std::max(2.0 * a.bestSigmaXY, a.supportPhysicalSpan);
    const double spanB = std::max(2.0 * b.bestSigmaXY, b.supportPhysicalSpan);
    double motionLimit = config.maxMotionPhysical * static_cast<double>(frameGap) +
        config.supportSpanMotionFactor * std::min(spanA, spanB);
    if (a.supportTouchesBoundary || b.supportTouchesBoundary)
    {
        // A clipped support centroid can move inward when a cell enters the
        // field. Relax only its temporal distance; never reject the boundary.
        motionLimit += 0.25 * config.maxMotionPhysical;
    }
    motionLimit = std::max(1.0e-6, motionLimit);
    const double distance = physicalDistance(
        a.centroidX, a.centroidY, a.centroidZRaw,
        b.centroidX, b.centroidY, b.centroidZRaw, zScaling);
    if (distance > motionLimit) return std::numeric_limits<double>::infinity();

    const double scaleDenominator = std::max(1.0e-6,
        std::log(config.maxScaleRatio / config.minScaleRatio));
    const double spanDenominator = std::max(1.0e-6,
        std::log(config.maxSpanRatio / config.minSpanRatio));
    return distance / motionLimit +
        std::abs(std::log(scaleRatio)) / scaleDenominator +
        std::abs(std::log(spanRatio)) / spanDenominator +
        aspectCost / std::max(1.0e-6, config.maxAspectLogChange);
}

bool sameTargetComponent(const StandaloneTemporalSupportProposal &a,
                         const StandaloneTemporalSupportProposal &b,
                         double zScaling,
                         const StandaloneTemporalSupportLedgerConfig &config)
{
    const double spanA = std::max(2.0 * a.targetSigmaXY, a.targetSupportSpan);
    const double spanB = std::max(2.0 * b.targetSigmaXY, b.targetSupportSpan);
    const double limit = std::max(config.minTargetMergeDistance,
        config.targetMergeSpanFactor * std::min(spanA, spanB));
    const double centroidDistance = physicalDistance(
        a.x, a.y, a.zRaw, b.x, b.y, b.zRaw, zScaling);
    const double seedDistance = physicalDistance(
        a.seedX, a.seedY, a.seedZRaw,
        b.seedX, b.seedY, b.seedZRaw, zScaling);
    return std::min(centroidDistance, seedDistance) <= limit;
}

std::string csvNumber(double value)
{
    if (!std::isfinite(value)) return "";
    std::ostringstream out;
    out << std::setprecision(10) << value;
    return out.str();
}

std::string csvText(const std::string &value)
{
    if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
    std::string escaped = "\"";
    for (const char character : value)
    {
        if (character == '\"') escaped += '\"';
        escaped += character;
    }
    escaped += '\"';
    return escaped;
}

void validateSequence(int frameCount,
                      int targetFrameIndex,
                      double zScaling,
                      const StandaloneTemporalSupportLedgerConfig &config)
{
    if (frameCount < config.minSequenceFrames ||
        frameCount > config.maxSequenceFrames)
    {
        throw std::runtime_error(
            "temporal support sequence must stay inside explicit bounded frame count");
    }
    if (targetFrameIndex < 0 || targetFrameIndex >= frameCount)
        throw std::runtime_error("temporal support target index is outside explicit sequence");
    if (config.minPersistentFrames < 2 ||
        config.minPersistentFrames > frameCount)
        throw std::runtime_error("temporal support persistent-frame gate is invalid");
    if (config.maxMissingFrameGap < 0 || config.maxEvidencePerFrame < 1 ||
        config.maxProposals < 0 || !(zScaling > 0.0))
        throw std::runtime_error("temporal support observer config is invalid");
}

void writeCsvImpl(const std::filesystem::path &path,
                  const StandaloneTemporalSupportLedgerResult &result)
{
    if (path.extension() != ".csv")
        throw std::runtime_error("temporal support observer only writes compact CSV");
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("cannot open temporal support CSV: " + path.string());
    output << "component_id,target_frame_index,target_label,x,y,z_raw,seed_x,seed_y,"
              "seed_z_raw,target_sigma_xy,target_support_span,target_pca_aspect,"
              "mean_evidence_score,mean_link_cost,first_frame_index,last_frame_index,"
              "persistent_frame_count,represented_frame_count,target_touches_boundary,"
              "elongated_support_observed,status\n";
    for (const auto &proposal : result.proposals)
    {
        output << proposal.componentId << ',' << proposal.targetFrameIndex << ','
               << csvText(proposal.targetLabel) << ',' << csvNumber(proposal.x) << ','
               << csvNumber(proposal.y) << ',' << csvNumber(proposal.zRaw) << ','
               << csvNumber(proposal.seedX) << ',' << csvNumber(proposal.seedY) << ','
               << csvNumber(proposal.seedZRaw) << ','
               << csvNumber(proposal.targetSigmaXY) << ','
               << csvNumber(proposal.targetSupportSpan) << ','
               << csvNumber(proposal.targetPcaAspect) << ','
               << csvNumber(proposal.meanEvidenceScore) << ','
               << csvNumber(proposal.meanLinkCost) << ','
               << proposal.firstFrameIndex << ',' << proposal.lastFrameIndex << ','
               << proposal.persistentFrameCount << ','
               << proposal.representedFrameCount << ','
               << (proposal.targetTouchesBoundary ? 1 : 0) << ','
               << (proposal.elongatedSupportObserved ? 1 : 0) << ','
               << proposal.status << '\n';
    }
}

} // namespace

namespace StandaloneTemporalSupportLedger
{

StandaloneTemporalSupportLedgerResult analyzeEvidenceSequence(
    const std::vector<StandaloneTemporalSupportFrameEvidence> &frames,
    int targetFrameIndex,
    double zScaling,
    const StandaloneTemporalSupportLedgerConfig &config)
{
    StandaloneTemporalSupportLedgerResult result;
    if (!config.enabled) return result;
    validateSequence(static_cast<int>(frames.size()), targetFrameIndex,
                     zScaling, config);
    result.sequenceFrameCount = static_cast<int>(frames.size());
    result.targetFrameIndex = targetFrameIndex;

    std::vector<std::vector<EvidenceNode>> nodesByFrame;
    nodesByFrame.reserve(frames.size());
    for (int frameIndex = 0; frameIndex < static_cast<int>(frames.size()); ++frameIndex)
    {
        nodesByFrame.push_back(selectFrameEvidence(
            frames[static_cast<std::size_t>(frameIndex)], frameIndex, config));
        result.eligibleEvidenceCount +=
            static_cast<int>(nodesByFrame.back().size());
    }

    std::vector<TemporalTrack> tracks;
    for (int frameIndex = 0; frameIndex < static_cast<int>(nodesByFrame.size()); ++frameIndex)
    {
        std::unordered_set<int> assignedTracks;
        for (const EvidenceNode &node : nodesByFrame[static_cast<std::size_t>(frameIndex)])
        {
            int bestTrack = -1;
            double bestCost = std::numeric_limits<double>::infinity();
            for (int trackIndex = 0; trackIndex < static_cast<int>(tracks.size()); ++trackIndex)
            {
                if (assignedTracks.count(trackIndex) != 0) continue;
                const TemporalTrack &track = tracks[static_cast<std::size_t>(trackIndex)];
                if (track.nodes.empty()) continue;
                const double cost = linkCost(
                    track.nodes.back(), node, zScaling, config);
                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestTrack = trackIndex;
                }
            }
            if (bestTrack < 0)
            {
                TemporalTrack track;
                track.nodes.push_back(node);
                tracks.push_back(std::move(track));
            }
            else
            {
                TemporalTrack &track = tracks[static_cast<std::size_t>(bestTrack)];
                track.nodes.push_back(node);
                track.linkCosts.push_back(bestCost);
                assignedTracks.insert(bestTrack);
            }
        }
    }
    result.linkedTrackCount = static_cast<int>(tracks.size());

    std::vector<StandaloneTemporalSupportProposal> candidates;
    for (const TemporalTrack &track : tracks)
    {
        if (static_cast<int>(track.nodes.size()) < config.minPersistentFrames) continue;
        ++result.persistentTrackCount;
        const auto target = std::find_if(
            track.nodes.begin(), track.nodes.end(),
            [targetFrameIndex](const EvidenceNode &node) {
                return node.frameIndex == targetFrameIndex;
            });
        if (target == track.nodes.end() || target->entry->representedByExisting) continue;
        ++result.targetUncoveredTrackCount;

        StandaloneTemporalSupportProposal proposal;
        proposal.targetFrameIndex = targetFrameIndex;
        proposal.targetLabel = frames[static_cast<std::size_t>(targetFrameIndex)].explicitLabel;
        proposal.x = target->entry->centroidX;
        proposal.y = target->entry->centroidY;
        proposal.zRaw = target->entry->centroidZRaw;
        proposal.seedX = target->entry->seedX;
        proposal.seedY = target->entry->seedY;
        proposal.seedZRaw = target->entry->seedZRaw;
        proposal.targetSigmaXY = target->entry->bestSigmaXY;
        proposal.targetSupportSpan = target->entry->supportPhysicalSpan;
        proposal.targetPcaAspect = target->entry->pcaAspect;
        proposal.targetTouchesBoundary = target->entry->supportTouchesBoundary;
        proposal.firstFrameIndex = track.nodes.front().frameIndex;
        proposal.lastFrameIndex = track.nodes.back().frameIndex;
        proposal.persistentFrameCount = static_cast<int>(track.nodes.size());
        for (const EvidenceNode &node : track.nodes)
        {
            proposal.meanEvidenceScore += node.evidenceScore;
            proposal.representedFrameCount += node.entry->representedByExisting ? 1 : 0;
            proposal.elongatedSupportObserved = proposal.elongatedSupportObserved ||
                elongatedEvidence(*node.entry);
        }
        proposal.meanEvidenceScore /= static_cast<double>(track.nodes.size());
        if (!track.linkCosts.empty())
        {
            proposal.meanLinkCost = std::accumulate(
                track.linkCosts.begin(), track.linkCosts.end(), 0.0) /
                static_cast<double>(track.linkCosts.size());
        }
        if (proposal.targetTouchesBoundary)
            proposal.status = "persistent_boundary_support_diagnostic_only";
        else if (proposal.elongatedSupportObserved)
            proposal.status = "persistent_elongated_support_diagnostic_only";
        else
            proposal.status = "persistent_support_diagnostic_only";
        candidates.push_back(std::move(proposal));
    }

    std::stable_sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
        if (a.persistentFrameCount != b.persistentFrameCount)
            return a.persistentFrameCount > b.persistentFrameCount;
        if (a.meanEvidenceScore != b.meanEvidenceScore)
            return a.meanEvidenceScore > b.meanEvidenceScore;
        return a.meanLinkCost < b.meanLinkCost;
    });
    for (auto &candidate : candidates)
    {
        bool duplicate = false;
        for (const auto &kept : result.proposals)
        {
            if (sameTargetComponent(candidate, kept, zScaling, config))
            {
                duplicate = true;
                ++result.mergedDuplicateProposalCount;
                break;
            }
        }
        if (duplicate) continue;
        if (static_cast<int>(result.proposals.size()) >= config.maxProposals) break;
        candidate.componentId = static_cast<int>(result.proposals.size());
        result.proposals.push_back(std::move(candidate));
    }
    return result;
}

void writeResultCsv(const std::filesystem::path &path,
                    const StandaloneTemporalSupportLedgerResult &result)
{
    writeCsvImpl(path, result);
}

void observeEvidenceAndWrite(
    const std::vector<StandaloneTemporalSupportFrameEvidence> &frames,
    int targetFrameIndex,
    double zScaling,
    const std::filesystem::path &outputCsv,
    const StandaloneTemporalSupportLedgerConfig &config,
    std::ostream &log,
    std::ostream &warnings)
{
    if (!config.enabled) return;
    try
    {
        const auto result = analyzeEvidenceSequence(
            frames, targetFrameIndex, zScaling, config);
        if (config.writeCsv) writeCsvImpl(outputCsv, result);
        log << "[CellLumen Temporal Support Ledger] diagnostic_only=1 output_changed=0 "
            << "config_changed=0 sequence_frames=" << result.sequenceFrameCount
            << " target_index=" << result.targetFrameIndex
            << " eligible_evidence=" << result.eligibleEvidenceCount
            << " persistent_tracks=" << result.persistentTrackCount
            << " proposals=" << result.proposals.size();
        if (config.writeCsv) log << " csv=" << outputCsv;
        log << '\n';
    }
    catch (const std::exception &error)
    {
        warnings << "[CellLumen Temporal Support Ledger Warning] " << error.what()
                 << " diagnostic_only=1 output_changed=0 config_changed=0\n";
    }
    catch (...)
    {
        warnings << "[CellLumen Temporal Support Ledger Warning] unknown observer failure "
                 << "diagnostic_only=1 output_changed=0 config_changed=0\n";
    }
}

void observeRawSequenceAndWrite(
    const std::vector<StandaloneTemporalSupportRawFrame> &frames,
    int targetFrameIndex,
    double zScaling,
    const std::filesystem::path &outputCsv,
    const StandaloneCandidateLedgerConfig &candidateConfig,
    const StandaloneTemporalSupportLedgerConfig &temporalConfig,
    std::ostream &log,
    std::ostream &warnings)
{
    if (!temporalConfig.enabled) return;
    try
    {
        validateSequence(static_cast<int>(frames.size()), targetFrameIndex,
                         zScaling, temporalConfig);
        StandaloneCandidateLedgerConfig internalCandidate = candidateConfig;
        internalCandidate.enabled = true;
        internalCandidate.writeCsv = false;
        std::vector<StandaloneTemporalSupportFrameEvidence> evidence;
        evidence.reserve(frames.size());
        for (const auto &frame : frames)
        {
            std::vector<cv::Mat> slices;
            if (!cv::imreadmulti(frame.inputTiff.string(), slices,
                                 cv::IMREAD_UNCHANGED) || slices.empty())
            {
                throw std::runtime_error(
                    "could not read one explicitly supplied temporal TIFF volume");
            }
            StandaloneTemporalSupportFrameEvidence item;
            item.explicitLabel = frame.explicitLabel;
            item.ledger = StandaloneCandidateLedger::analyzeVolume(
                slices, frame.existingCells, zScaling, internalCandidate);
            evidence.push_back(std::move(item));
        }
        observeEvidenceAndWrite(evidence, targetFrameIndex, zScaling,
                                outputCsv, temporalConfig, log, warnings);
    }
    catch (const std::exception &error)
    {
        warnings << "[CellLumen Temporal Support Ledger Warning] " << error.what()
                 << " diagnostic_only=1 output_changed=0 config_changed=0\n";
    }
    catch (...)
    {
        warnings << "[CellLumen Temporal Support Ledger Warning] unknown raw-sequence failure "
                 << "diagnostic_only=1 output_changed=0 config_changed=0\n";
    }
}

} // namespace StandaloneTemporalSupportLedger
