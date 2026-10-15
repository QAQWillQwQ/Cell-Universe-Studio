#include "StandaloneTemporalSupportLedger.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace
{

std::vector<std::string> split(const std::string &text, char delimiter)
{
    std::vector<std::string> fields;
    std::stringstream input(text);
    std::string field;
    while (std::getline(input, field, delimiter)) fields.push_back(field);
    return fields;
}

double number(const std::vector<std::string> &fields,
              const std::unordered_map<std::string, int> &columns,
              const std::string &name)
{
    const auto column = columns.find(name);
    if (column == columns.end() || column->second >= static_cast<int>(fields.size()) ||
        fields[static_cast<std::size_t>(column->second)].empty())
        return 0.0;
    return std::stod(fields[static_cast<std::size_t>(column->second)]);
}

bool flag(const std::vector<std::string> &fields,
          const std::unordered_map<std::string, int> &columns,
          const std::string &name)
{
    return number(fields, columns, name) != 0.0;
}

StandaloneCandidateLedgerResult readLedger(const std::string &path)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open explicitly supplied ledger CSV");
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("empty ledger CSV");
    const auto header = split(line, ',');
    std::unordered_map<std::string, int> columns;
    for (int index = 0; index < static_cast<int>(header.size()); ++index)
        columns[header[static_cast<std::size_t>(index)]] = index;

    StandaloneCandidateLedgerResult result;
    while (std::getline(input, line))
    {
        const auto fields = split(line, ',');
        StandaloneCandidateLedgerEntry entry;
        entry.seedX = number(fields, columns, "seed_x");
        entry.seedY = number(fields, columns, "seed_y");
        entry.seedZRaw = number(fields, columns, "seed_z_raw");
        entry.centroidX = number(fields, columns, "centroid_x");
        entry.centroidY = number(fields, columns, "centroid_y");
        entry.centroidZRaw = number(fields, columns, "centroid_z_raw");
        entry.bestSigmaXY = number(fields, columns, "best_sigma_xy");
        entry.dogProminence = number(fields, columns, "dog_prominence");
        entry.localRawSnr = number(fields, columns, "local_raw_snr");
        entry.persistentScaleCount = static_cast<int>(
            number(fields, columns, "persistent_scale_count"));
        entry.supportVoxelCount = static_cast<int>(
            number(fields, columns, "support_voxels"));
        entry.supportPhysicalSpan = number(fields, columns, "support_physical_span");
        entry.pcaAspect = number(fields, columns, "pca_aspect");
        entry.supportTouchesBoundary = flag(
            fields, columns, "support_touches_boundary");
        entry.representedByExisting = flag(
            fields, columns, "represented_by_existing");
        entry.supplementalReady = flag(fields, columns, "supplemental_ready");
        const auto status = columns.find("status");
        if (status != columns.end() && status->second < static_cast<int>(fields.size()))
            entry.status = fields[static_cast<std::size_t>(status->second)];
        result.entries.push_back(std::move(entry));
    }
    return result;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 8)
    {
        std::cerr << "usage: temporal_ledger_audit target_index z_scale output.csv "
                     "label1 ledger1.csv [label2 ledger2.csv ...]\n";
        return 2;
    }
    if ((argc - 4) % 2 != 0)
    {
        std::cerr << "every explicit label needs one ledger CSV\n";
        return 2;
    }
    try
    {
        std::vector<StandaloneTemporalSupportFrameEvidence> frames;
        for (int index = 4; index < argc; index += 2)
        {
            StandaloneTemporalSupportFrameEvidence frame;
            frame.explicitLabel = argv[index];
            frame.ledger = readLedger(argv[index + 1]);
            frames.push_back(std::move(frame));
        }
        StandaloneTemporalSupportLedgerConfig config;
        config.enabled = true;
        const auto result =
            StandaloneTemporalSupportLedger::analyzeEvidenceSequence(
                frames, std::stoi(argv[1]), std::stod(argv[2]), config);
        StandaloneTemporalSupportLedger::writeResultCsv(argv[3], result);
        std::cout << "diagnostic_only=1 frames=" << result.sequenceFrameCount
                  << " target_index=" << result.targetFrameIndex
                  << " evidence=" << result.eligibleEvidenceCount
                  << " tracks=" << result.linkedTrackCount
                  << " persistent=" << result.persistentTrackCount
                  << " proposals=" << result.proposals.size() << '\n';
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
