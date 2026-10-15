#pragma once
#include "NeuralControllerContract.hpp"
#include <array>
#include <cstdint>

// Schema 2 is deliberately separate from the deployed schema 1 validator.
// The caller must explicitly authorize schema 2 and recompute signal metadata.
namespace NeuralSelectionContract {
inline std::vector<CellLumen::DetectedCell> validate(
    const YAML::Node &response, const std::vector<CellLumen::DetectedCell> &baseline,
    int width, int height, int depth, float internalZ, float physicalZ) {
    using NeuralControllerContract::require;
    using NeuralControllerContract::finite;
    require(response["schema"].as<int>() == 2 && response["status"].as<std::string>() == "completed", "selection response schema/status");
    require(width > 0 && height > 0 && depth > 0 && std::isfinite(internalZ) && internalZ > 0 && std::isfinite(physicalZ) && physicalZ > 0, "selection dimensions/units");
    require(response["baseline_count"].as<size_t>() == baseline.size(), "selection baseline count");
    require(response["internal_z_scale"].as<float>() == internalZ && response["physical_z_scale"].as<float>() == physicalZ, "selection unit mismatch");
    const auto rows = response["rows"], rejected = response["rejected_originals"];
    require(rows.IsSequence() && rows.size() > 0 && rejected.IsSequence(), "selection rows or rejections missing");
    std::set<int> accounted;
    std::set<int64_t> candidates;
    std::set<std::string> names;
    const std::array<int,3> dimensions{width,height,depth};
    auto account = [&](int id) {
        require(id > 0 && size_t(id) <= baseline.size() && accounted.insert(id).second, "selection source missing, invalid or duplicated");
    };
    auto candidate = [&](const YAML::Node &node) {
        const auto id = node.as<int64_t>();
        require(id >= 0 && candidates.insert(id).second, "selection candidate invalid or duplicated");
    };
    std::vector<CellLumen::DetectedCell> result;
    for (size_t i=0;i<rows.size();++i) {
        const auto row=rows[i];
        require(row["output_row"].as<size_t>() == i+1 && row["kind"].as<std::string>() == "selected_group", "selection row order/kind");
        const auto ids=row["candidate_ids"], points=row["candidate_centers"], bindings=row["candidate_original_rows"], sources=row["original_rows"];
        require(ids.IsSequence() && ids.size()>0 && points.IsSequence() && points.size()==ids.size() && bindings.IsSequence() && bindings.size()==ids.size() && sources.IsSequence(), "selection provenance dimensions");
        std::set<int> bound, declared;
        std::array<long double,3> sum{};
        for(size_t j=0;j<ids.size();++j) {
            candidate(ids[j]); const auto point=points[j];
            require(point.IsSequence() && point.size()==3, "selection candidate coordinate shape");
            std::array<float,3> value{};
            for(size_t axis=0;axis<3;++axis) {
                const double v=point[axis].as<double>();
                require(std::isfinite(v) && v>=0 && v<=dimensions[axis]-1, "selection candidate outside image");
                sum[axis]+=v; value[axis]=static_cast<float>(v);
            }
            const int original=bindings[j].as<int>();
            require(original>=0, "negative selection source binding");
            if(original) {
                account(original);bound.insert(original);const auto &b=baseline[size_t(original-1)];
                require(value[0]==b.centerScaled.x && value[1]==b.centerScaled.y && value[2]==b.zForCsv, "selection original coordinate binding");
            }
        }
        for(const auto &source:sources) require(declared.insert(source.as<int>()).second, "duplicate declared selection source");
        require(declared==bound, "selection declared sources differ from candidate bindings");
        CellLumen::DetectedCell cell{}; cell.name=row["name"].as<std::string>();
        require(!cell.name.empty() && names.insert(cell.name).second, "selection empty/duplicate name");
        const float x=finite(row,"x"),y=finite(row,"y"),z=finite(row,"z");
        require(x==static_cast<float>(sum[0]/ids.size()) && y==static_cast<float>(sum[1]/ids.size()) && z==static_cast<float>(sum[2]/ids.size()), "selection center differs from candidate mean");
        require(std::isfinite(z*internalZ), "selection internal coordinate overflow");
        cell.centerScaled=cv::Point3f(x,y,z*internalZ);cell.zForCsv=z;
        cell.majorRadius=finite(row,"majorRadius");cell.bRadius=finite(row,"bRadius");cell.minorRadius=finite(row,"minorRadius");
        require(cell.majorRadius>0 && cell.bRadius>0 && cell.minorRadius>0, "selection nonpositive radius");
        cell.thetaX=finite(row,"theta_x");cell.thetaY=finite(row,"theta_y");cell.thetaZ=finite(row,"theta_z");
        cell.finalImageShapeFitted=row["shape_fitted"].as<bool>();
        result.push_back(std::move(cell));
    }
    for(const auto &row:rejected) {
        account(row["original_row"].as<int>());candidate(row["candidate_id"]);
        const double score=row["selection_logit"].as<double>();
        require(std::isfinite(score) && score<=0 && row["reason"].as<std::string>()=="selection_nonpositive", "selection invalid rejection evidence");
    }
    require(accounted.size()==baseline.size(), "selection incomplete baseline partition");
    return result;
}
inline std::vector<CellLumen::DetectedCell> validateConfigured(
    int expectedSchema, const YAML::Node &response,
    const std::vector<CellLumen::DetectedCell> &baseline,
    int width, int height, int depth, float internalZ, float physicalZ) {
    NeuralControllerContract::require(expectedSchema==1 || expectedSchema==2, "unsupported configured response schema");
    NeuralControllerContract::require(response["schema"].as<int>()==expectedSchema, "response differs from configured schema");
    if(expectedSchema==2) return validate(response,baseline,width,height,depth,internalZ,physicalZ);
    return NeuralControllerContract::validate(response,baseline,width,height,depth,internalZ,physicalZ);
}
} // namespace NeuralSelectionContract
