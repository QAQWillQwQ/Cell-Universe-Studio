#pragma once
#include "CellLumen.hpp"
#include <cmath>
#include <set>
#include <stdexcept>

namespace NeuralControllerContract {
inline void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error("Neural controller contract: " + message);
}
inline bool eligible(bool enabled, bool selectorEnabled, bool needsPilot,
                     bool ambiguous, const std::string &reason,
                     const std::string &selected, const std::string &active,
                     const std::string &configuredProfile) {
    return enabled && selectorEnabled && !needsPilot && !ambiguous &&
        (reason == "unique_exact_evidence_match" || reason == "unique_soft_evidence_match") &&
        !configuredProfile.empty() && selected == configuredProfile && active == selected;
}
inline float finite(const YAML::Node &row, const char *key) {
    const double value = row[key].as<double>();
    const float converted = static_cast<float>(value);
    require(std::isfinite(value) && std::isfinite(converted), std::string("nonfinite ") + key);
    return converted;
}
inline std::vector<CellLumen::DetectedCell> validate(
    const YAML::Node &response, const std::vector<CellLumen::DetectedCell> &baseline,
    int width, int height, int depth, float internalZ, float physicalZ) {
    require(response["schema"].as<int>() == 1 && response["status"].as<std::string>() == "completed", "response not completed");
    require(response["baseline_count"].as<size_t>() == baseline.size(), "baseline count mismatch");
    require(response["internal_z_scale"].as<float>() == internalZ && response["physical_z_scale"].as<float>() == physicalZ, "unit mismatch");
    const auto rows = response["rows"];
    require(rows.IsSequence() && rows.size() > 0, "missing rows");
    std::set<std::string> names;
    std::set<int> seenOriginals;
    std::vector<CellLumen::DetectedCell> output;
    for (size_t index = 0; index < rows.size(); ++index) {
        const auto row = rows[index];
        require(row["output_row"].as<size_t>() == index + 1, "output rows not contiguous");
        const std::string kind = row["kind"].as<std::string>();
        const bool rescue = kind == "rescue";
        require(rescue || kind == "original" || kind == "merged", "unknown row kind");
        const int anchor = row["saved_original_row"].as<int>();
        const auto sources = row["original_rows"];
        require(sources.IsSequence(), "missing source mapping");
        require(rescue ? (anchor == 0 && sources.size() == 0) : (anchor > 0 && size_t(anchor) <= baseline.size()), "anchor out of range");
        std::set<int> localSources;
        for (const auto &source : sources) {
            const int id = source.as<int>();
            require(id > 0 && size_t(id) <= baseline.size(), "source out of range");
            require(localSources.insert(id).second && seenOriginals.insert(id).second, "source mapped twice");
        }
        if (!rescue) {
            require(localSources.count(anchor), "saved anchor not in source group");
            require(kind == "merged" ? sources.size() >= 2 : sources.size() == 1, "row kind/source count mismatch");
        }
        const bool fitted = row["shape_fitted"].as<bool>();
        require(!fitted || kind == "merged", "shape fitter changed a nonmerged row");
        CellLumen::DetectedCell cell = rescue ? CellLumen::DetectedCell{} : baseline[size_t(anchor - 1)];
        const std::string name = row["name"].as<std::string>();
        require(!name.empty() && names.insert(name).second, "empty or duplicate name");
        const float x = finite(row, "x"), y = finite(row, "y"), z = finite(row, "z");
        require(x >= 0 && x <= width - 1 && y >= 0 && y <= height - 1 && z >= 0 && z <= depth - 1, "center outside raw image");
        if (rescue) {
            cell.name = name;
            cell.centerScaled = cv::Point3f(x, y, z * internalZ);
            cell.zForCsv = z;
        } else {
            require(name == cell.name && x == cell.centerScaled.x && y == cell.centerScaled.y && z == cell.zForCsv, "saved original identity or center changed");
        }
        const float a = finite(row, "majorRadius"), b = finite(row, "bRadius"), c = finite(row, "minorRadius");
        const float tx = finite(row, "theta_x"), ty = finite(row, "theta_y"), tz = finite(row, "theta_z");
        require(a > 0 && b > 0 && c > 0, "nonpositive radius");
        if (!rescue && !fitted) require(a == cell.majorRadius && b == cell.bRadius && c == cell.minorRadius && tx == cell.thetaX && ty == cell.thetaY && tz == cell.thetaZ, "unfitted original shape changed");
        cell.majorRadius = a; cell.bRadius = b; cell.minorRadius = c;
        cell.thetaX = tx; cell.thetaY = ty; cell.thetaZ = tz;
        if (kind == "merged") { cell.irregularSupportMask.reset(); cell.finalImageShapeFitted = fitted || cell.finalImageShapeFitted; }
        output.push_back(std::move(cell));
    }
    require(seenOriginals.size() == baseline.size(), "original missing from complete mapping");
    return output;
}
} // namespace NeuralControllerContract
