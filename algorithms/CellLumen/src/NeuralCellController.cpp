#include "../includes/CellLumen.hpp"
#include "../includes/NeuralControllerContract.hpp"
#include "../includes/NeuralSelectionContract.hpp"
#include "../includes/NeuralDomainProbe.hpp"
#include "../includes/NeuralControllerProcess.hpp"
#include "../includes/StandaloneRuntimeProfileSelector.hpp"
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#if defined(__APPLE__) || defined(__linux__)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace {
std::string quote(const std::string &value) {
    std::ostringstream out; out << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') out << '\\' << char(ch);
        else if (ch < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(ch) << std::dec;
        else out << char(ch);
    }
    out << '"'; return out.str();
}
void writeJson(const fs::path &path, const std::map<std::string, std::string> &fields) {
    std::ofstream stream(path); if (!stream) throw std::runtime_error("Cannot create " + path.string());
    stream << "{\n"; bool first = true;
    for (const auto &entry : fields) { if (!first) stream << ",\n"; first = false; stream << quote(entry.first) << ": " << quote(entry.second); }
    stream << "\n}\n"; stream.close(); if (!stream) throw std::runtime_error("Cannot write " + path.string());
}

std::string namesJson(const std::vector<std::string> &names) {
    std::ostringstream out; out << '[';
    bool first = true;
    for (const auto &name : names) {
        if (!first) out << ',';
        first = false; out << quote(name);
    }
    out << ']'; return out.str();
}

std::string scoresJson(const std::map<std::string, double> &scores) {
    std::ostringstream out; out.imbue(std::locale::classic());
    out << std::setprecision(17) << '{';
    bool first = true;
    for (const auto &entry : scores) {
        NeuralControllerContract::require(std::isfinite(entry.second), "nonfinite soft profile score");
        if (!first) out << ',';
        first = false; out << quote(entry.first) << ':' << entry.second;
    }
    out << '}'; return out.str();
}

void initializeRescueSignal(const std::vector<cv::Mat> &volume, CellLumen::DetectedCell &cell,
                            float zScale, const CellLumenConfig &config) {
    // Rescue bookkeeping comes from this raw image, never a nearby cell.
    const double x = cell.thetaX, y = cell.thetaY, z = cell.thetaZ;
    const double cx=std::cos(x),sx=std::sin(x),cy=std::cos(y),sy=std::sin(y),cz=std::cos(z),sz=std::sin(z);
    cv::Matx33d rotation(cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,-sy,cy*sx,cy*cx);
    const double inner=config.shellInnerScale,outer=config.shellOuterScale;
    NeuralControllerContract::require(std::isfinite(inner) && std::isfinite(outer) && inner>=1. && outer>inner,
        "invalid existing signal shell configuration");
    const double radius=std::max({cell.majorRadius,cell.bRadius,cell.minorRadius})*outer;
    // Clamp in floating point before converting, including finite but very large geometry.
    const auto clip=[](double value,int maximum){return int(std::clamp(value,0.,double(maximum)));};
    const int x0=clip(std::floor(cell.centerScaled.x-radius),volume[0].cols-1),x1=clip(std::ceil(cell.centerScaled.x+radius),volume[0].cols-1);
    const int y0=clip(std::floor(cell.centerScaled.y-radius),volume[0].rows-1),y1=clip(std::ceil(cell.centerScaled.y+radius),volume[0].rows-1);
    const int z0=clip(std::floor(cell.zForCsv-radius/zScale),int(volume.size())-1),z1=clip(std::ceil(cell.zForCsv+radius/zScale),int(volume.size())-1);
    std::vector<float> inside,shell;
    cell.component = {}; cell.component.x0=x0;cell.component.x1=x1;cell.component.y0=y0;cell.component.y1=y1;cell.component.z0=z0;cell.component.z1=z1;
    for(int iz=z0;iz<=z1;++iz) for(int iy=y0;iy<=y1;++iy) for(int ix=x0;ix<=x1;++ix) {
        const float intensity=volume[size_t(iz)].at<float>(iy,ix); if(!std::isfinite(intensity)) continue;
        const cv::Vec3d local=rotation.t()*cv::Vec3d(ix-cell.centerScaled.x,iy-cell.centerScaled.y,(iz-cell.zForCsv)*zScale);
        const double rho=std::pow(local[0]/cell.majorRadius,2)+std::pow(local[1]/cell.bRadius,2)+std::pow(local[2]/cell.minorRadius,2);
        if(rho<=1.) {
            inside.push_back(intensity);auto &m=cell.component;++m.vox;m.sumI+=intensity;m.ux+=ix;m.uy+=iy;m.uz+=iz;
            const double w=std::max(0.f,intensity);m.sumW+=w;m.sx+=w*ix;m.sy+=w*iy;m.sz+=w*iz;
        } else if(rho>inner*inner && rho<=outer*outer) shell.push_back(intensity);
    }
    cell.voxelCount=int(inside.size());cell.shellVoxelCount=int(shell.size());
    if(!inside.empty()) {
        cell.meanIntensity=float(std::accumulate(inside.begin(),inside.end(),0.)/inside.size());
        std::sort(inside.begin(),inside.end(),std::greater<float>());const size_t n=std::max<size_t>(1,size_t(std::ceil(inside.size()*0.1)));
        cell.top10Intensity=float(std::accumulate(inside.begin(),inside.begin()+n,0.)/n);
    }
    if(!shell.empty()) cell.shellMeanIntensity=float(std::accumulate(shell.begin(),shell.end(),0.)/shell.size());
    cell.meanMinusShell=cell.meanIntensity-cell.shellMeanIntensity;cell.top10MinusShell=cell.top10Intensity-cell.shellMeanIntensity;
}
} // namespace

bool CellLumen::applyNeuralController(const fs::path &imageFile,
                                    const std::vector<cv::Mat> &rawVolume,
                                    std::vector<DetectedCell> &cells) {
    const auto &options=config.cellLumen.neuralController;
    if (!options.enabled) return false; // No file/model/interpreter access by default.
    fs::path work;
    try {
        const auto &selector=config.standaloneRuntimeProfileSelector;
        if (!selector.enabled || StandaloneRuntimeProfileSelector::requiresPilotEvidence(selector)) {
            std::cout << "[CellLumen Neural] bypass=selector_disabled_or_requires_pilot baseline_preserved=1\n"; return false;
        }
        // The already loaded current raw stack supplies fresh evidence. No pilot
        // or detector is launched, and an old selected profile is insufficient.
        const auto selection=StandaloneRuntimeProfileSelector::selectFromEvidence(selector,
            StandaloneRuntimeProfileSelector::computeRawEvidence(rawVolume), {});
        // Several authored signatures may name one profile. The selector
        // combines them by maximum score, so serialize each name only once.
        std::set<std::string> configuredNames;
        for (const auto &rule : selector.profiles) configuredNames.insert(rule.profile);
        const std::vector<std::string> profileNames(configuredNames.begin(), configuredNames.end());
        const bool selectedEligible=NeuralControllerContract::eligible(options.enabled,selector.enabled,false,selection.ambiguous,
            selection.reason,selection.selectedProfile,config.runtimeDensityActiveProfile,options.eligibleProfile);
        const bool domainProbe=NeuralDomainProbe::eligibleForPolicy(options.enabled,options.responseSchema,
            options.allowAmbiguousDomainProbe,selector.enabled,false,true,selection,
            config.runtimeDensityActiveProfile,options.eligibleProfile,options.ambiguousDomainProbePolicy,
            config.runtimeDensityDefaultProfile,selector.softFallbackEnabled,profileNames);
        if (!selectedEligible && !domainProbe) {
            std::cout << "[CellLumen Neural] bypass=fresh_selection_not_eligible baseline_preserved=1\n"; return false;
        }
        if (cells.size()<2) { std::cout << "[CellLumen Neural] bypass=insufficient_baseline baseline_preserved=1\n"; return false; }
        NeuralControllerContract::require(effectiveZScaling()==options.internalZScale &&
            config.cellLumen.finalImageShapeOutputVoxelZScale==options.physicalZScale &&
            config.cellLumen.finalImageShapeStableSupportPcaEnabled,"active coordinate/rotation contract mismatch");
        NeuralControllerContract::require(!rawVolume.empty() && rawVolume[0].type()==CV_32F,"raw volume must be nonempty float32");
        for(const auto &path:{options.pythonPath,options.runtimePath,options.packageManifestPath,options.checkpointPath,
            options.normalizerPath,options.endpointMarkerPath,options.ledgerPath,options.shapeSettingsPath,options.trainingDomainPath})
            NeuralControllerContract::require(fs::path(path).is_absolute() && fs::is_regular_file(path),"configured file missing: "+path);
        // Refuse a mixed old-mesh/new-ellipsoid publication. A fresh output
        // directory avoids any destructive cleanup of earlier artifacts.
        for(const auto &suffix:{"_fine_shape_summary.csv","_fine_shape_runs.csv","_irregular_support_v1.csv"})
            NeuralControllerContract::require(!fs::exists(outputDir/"fine_shape_masks"/(imageFile.stem().string()+suffix)),"existing shape sidecars; use a fresh output directory");
        work=NeuralControllerProcess::createWorkDirectory(outputDir/"neural_controller");
        saveInitialCsv(work/"baseline.csv",imageFile.filename().string(),cells);
        std::map<std::string,std::string> request={{"schema","cell_lumen_native_request_v1"},{"enabled","true"},
            {"raw",fs::absolute(imageFile).string()},{"baseline",(work/"baseline.csv").string()},
            {"baseline_count",std::to_string(cells.size())},{"response_schema",std::to_string(options.responseSchema)},{"depth",std::to_string(rawVolume.size())},
            {"height",std::to_string(rawVolume[0].rows)},{"width",std::to_string(rawVolume[0].cols)},
            {"selected_profile",selection.selectedProfile},{"active_profile",config.runtimeDensityActiveProfile},
            {"eligible_profile",options.eligibleProfile},{"selection_reason",selection.reason},{"selection_fresh","true"},{"selection_ambiguous",selection.ambiguous ? "true" : "false"},
            {"domain_probe",domainProbe ? "true" : "false"},
            {"domain_probe_policy",options.ambiguousDomainProbePolicy},
            {"default_profile",config.runtimeDensityDefaultProfile},
            {"soft_winning_profile",NeuralDomainProbe::uniqueSoftWinner(selection.softProfileScores)},
            {"soft_profile_scores_json",scoresJson(selection.softProfileScores)},
            {"configured_profile_names_json",namesJson(profileNames)},
            {"matching_profiles_json",namesJson(selection.matchingProfiles)},
            {"selector_enabled",selector.enabled ? "true" : "false"},
            {"selector_requires_pilot","false"},
            {"selector_soft_fallback_enabled",selector.softFallbackEnabled ? "true" : "false"},
            {"internal_z_scale",std::to_string(options.internalZScale)},{"physical_z_scale",std::to_string(options.physicalZScale)},
            {"runtime_sha256",options.runtimeSha256},{"package_manifest_path",options.packageManifestPath},{"package_manifest_sha256",options.packageManifestSha256},
            {"checkpoint_path",options.checkpointPath},{"checkpoint_sha256",options.checkpointSha256},
            {"normalizer_path",options.normalizerPath},{"normalizer_sha256",options.normalizerSha256},
            {"endpoint_marker_path",options.endpointMarkerPath},{"endpoint_marker_sha256",options.endpointMarkerSha256},
            {"ledger_path",options.ledgerPath},{"ledger_sha256",options.ledgerSha256},
            {"shape_settings_path",options.shapeSettingsPath},{"shape_settings_sha256",options.shapeSettingsSha256},
            {"training_domain_path",options.trainingDomainPath},{"training_domain_sha256",options.trainingDomainSha256},
            {"timeout_seconds",std::to_string(options.timeoutSeconds)}};
        writeJson(work/"native_request.json",request);
        NeuralControllerProcess::run({options.pythonPath,"-E","-B",options.runtimePath,"--request",(work/"native_request.json").string()},options.timeoutSeconds);
        const YAML::Node response=YAML::LoadFile((work/"response.json").string());
        if (response["status"].as<std::string>()=="abstained") {
            const std::string reason=response["reason"].as<std::string>();
            NeuralControllerContract::require(response["model_forward_calls"].as<int>()==0,"abstention ran model");
            writeJson(work/"bridge_status.json",{{"status","abstained_baseline_preserved"},{"reason",reason},
                {"baseline_count",std::to_string(cells.size())},{"model_forward_calls","0"},
                {"guarantee","training support check only; no accuracy guarantee"}});
            std::cout << "[CellLumen Neural] abstained=" << reason << " baseline_preserved=1 model_forward_calls=0\n";
            return false;
        }
        auto validated=NeuralSelectionContract::validateConfigured(options.responseSchema,response,cells,rawVolume[0].cols,rawVolume[0].rows,int(rawVolume.size()),options.internalZScale,options.physicalZScale);
        NeuralControllerContract::require(response["model_checkpoint_sha256"].as<std::string>()==options.checkpointSha256,"checkpoint identity mismatch");
        NeuralControllerContract::require(fs::path(response["output_csv"].as<std::string>())==work/"corrected.csv" && fs::is_regular_file(work/"corrected.csv"),"output path mismatch");
        for(size_t i=0;i<validated.size();++i) if(options.responseSchema==2 || response["rows"][i]["kind"].as<std::string>()=="rescue")
            initializeRescueSignal(rawVolume,validated[i],options.physicalZScale,config.cellLumen);
        writeJson(work/"bridge_status.json",{{"status","applied"},{"model_qualified","false"},{"output_geometry","ellipsoid"},
            {"fine_shape_export","suppressed"},{"rescue_metadata","measured in raw physical ellipsoid"},{"baseline_count",std::to_string(cells.size())},{"final_count",std::to_string(validated.size())}});
        neuralControllerCsv=work/"corrected.csv";
        std::cout << "[CellLumen Neural] applied=1 cells=" << validated.size() << " artifacts=" << work << " model_qualified=0\n";
        cells.swap(validated); // The final nonthrowing commit after all validation and IO.
        return true;
    } catch(const std::exception &error) {
        if(!work.empty()) { try { writeJson(work/"bridge_status.json",{{"status","failed_baseline_preserved"},{"reason",error.what()}}); } catch(...) {} }
        std::cerr << "[WARN] CellLumen neural controller failed; complete_baseline_preserved=1 reason=" << error.what() << '\n';
        return false;
    }
}
