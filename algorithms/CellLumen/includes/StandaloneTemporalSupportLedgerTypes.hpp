#ifndef STANDALONE_TEMPORAL_SUPPORT_LEDGER_TYPES_HPP
#define STANDALONE_TEMPORAL_SUPPORT_LEDGER_TYPES_HPP

#include "StandaloneCandidateLedgerTypes.hpp"

#include <filesystem>
#include <string>
#include <vector>

// Temporal support is observer-only. It can recommend one location for a
// persistent raw-image component, but it has no access to a mutable Cell Lumen
// result and therefore cannot add, remove, or move a detected cell.
struct StandaloneTemporalSupportLedgerConfig
{
    bool enabled = false;
    bool writeCsv = true;
    int minSequenceFrames = 2;
    int maxSequenceFrames = 7;
    int minPersistentFrames = 3;
    int maxMissingFrameGap = 1;
    int maxEvidencePerFrame = 2048;
    int maxProposals = 512;
    int minSupportVoxels = 8;
    double minDogProminence = 0.25;
    double minLocalSnr = 0.25;
    double maxMotionPhysical = 12.0;
    double supportSpanMotionFactor = 0.35;
    double minScaleRatio = 0.35;
    double maxScaleRatio = 2.85;
    double minSpanRatio = 0.20;
    double maxSpanRatio = 5.0;
    double maxAspectLogChange = 1.25;
    double minTargetMergeDistance = 3.0;
    double targetMergeSpanFactor = 0.20;
};

struct StandaloneTemporalSupportFrameEvidence
{
    // Labels are supplied by the caller and used only in the diagnostic CSV.
    // The observer never parses them for a dataset name or frame number.
    std::string explicitLabel;
    StandaloneCandidateLedgerResult ledger;
};

struct StandaloneTemporalSupportRawFrame
{
    std::string explicitLabel;
    std::filesystem::path inputTiff;
    std::vector<StandaloneCandidateLedgerExistingCell> existingCells;
};

struct StandaloneTemporalSupportProposal
{
    int componentId = -1;
    int targetFrameIndex = -1;
    std::string targetLabel;
    double x = 0.0;
    double y = 0.0;
    double zRaw = 0.0;
    double seedX = 0.0;
    double seedY = 0.0;
    double seedZRaw = 0.0;
    double targetSigmaXY = 0.0;
    double targetSupportSpan = 0.0;
    double targetPcaAspect = 0.0;
    double meanEvidenceScore = 0.0;
    double meanLinkCost = 0.0;
    int firstFrameIndex = -1;
    int lastFrameIndex = -1;
    int persistentFrameCount = 0;
    int representedFrameCount = 0;
    bool targetTouchesBoundary = false;
    bool elongatedSupportObserved = false;
    std::string status;
};

struct StandaloneTemporalSupportLedgerResult
{
    int sequenceFrameCount = 0;
    int targetFrameIndex = -1;
    int eligibleEvidenceCount = 0;
    int linkedTrackCount = 0;
    int persistentTrackCount = 0;
    int targetUncoveredTrackCount = 0;
    int mergedDuplicateProposalCount = 0;
    std::vector<StandaloneTemporalSupportProposal> proposals;
};

#endif
