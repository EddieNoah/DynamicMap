#include "PostScanMapAlignmentAdapter.h"
#include "PostScanAlignmentUncertainty.h"
#include "PostScanTrackReconstruction.h"
#include "PostScanPriorRematcher.h"
#include "System.h"
#include "VisualFeatureMap.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <boost/filesystem.hpp>
#include <pcl/common/transforms.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>

namespace {
using Pair = ORB_SLAM3::PostScanMapAlignmentAdapter::LandmarkCorrespondence;
constexpr uint64_t kUnset = std::numeric_limits<uint64_t>::max();

std::vector<std::string> Split(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    bool closedQuote = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (closedQuote && c != ',')
            throw std::runtime_error("unexpected text after CSV closing quote");
        if (c == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                field.push_back('"'); ++i;
            } else if (quoted) { quoted = false; closedQuote = true; }
            else {
                if (!field.empty()) throw std::runtime_error("CSV quote inside unquoted field");
                quoted = true;
            }
        } else if (c == ',' && !quoted) {
            fields.push_back(field); field.clear(); closedQuote = false;
        } else field.push_back(c);
    }
    if (quoted) throw std::runtime_error("unterminated CSV quote");
    fields.push_back(field);
    return fields;
}

bool ReadLine(std::istream& input,std::string* line) {
    if (!std::getline(input,*line)) {
        if (input.bad()) throw std::runtime_error("failed reading CSV stream");
        return false;
    }
    if (!line->empty() && line->back() == '\r') line->pop_back();
    return true;
}

struct Csv {
    std::ifstream stream;
    std::map<std::string,std::size_t> columns;
    std::size_t width = 0;
    explicit Csv(const std::string& path) : stream(path) {
        std::string line;
        if (!stream || !ReadLine(stream,&line))
            throw std::runtime_error("cannot read " + path);
        const auto header = Split(line);
        width = header.size();
        for (std::size_t i=0; i<header.size(); ++i)
            if (header[i].empty() || !columns.emplace(header[i],i).second)
                throw std::runtime_error("duplicate CSV column: " + header[i]);
    }
    bool Next(std::vector<std::string>* row) {
        std::string line;
        if (!ReadLine(stream,&line)) return false;
        *row = Split(line);
        if (row->size() != width)
            throw std::runtime_error("CSV row has wrong column count");
        return true;
    }
    bool Has(const std::string& name) const { return columns.count(name) != 0; }
    std::size_t Index(const std::string& name) const {
        const auto it = columns.find(name);
        if (it == columns.end()) throw std::runtime_error("missing CSV column: " + name);
        return it->second;
    }
    const std::string& Get(const std::vector<std::string>& row,
                           const std::string& name) const { return row.at(Index(name)); }
};

template <typename T> T Parse(const std::string& text, const char* name) {
    std::istringstream input(text); T value{}; char extra = 0;
    if (!(input >> value) || (input >> extra))
        throw std::runtime_error(std::string("invalid ") + name + " in correspondence CSV");
    return value;
}

float ParseFloat(const std::string& text, const char* name) {
    const float value = Parse<float>(text,name);
    if (!std::isfinite(value)) throw std::runtime_error(std::string("non-finite ") + name);
    return value;
}

uint64_t ParseU64(const std::string& text, const char* name) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string("invalid unsigned ") + name);
    return Parse<uint64_t>(text,name);
}

void ParseSidecar(const std::string& path, std::vector<Pair>* output,
                  bool* completeQuality, uint64_t* expectedMap,
                  uint64_t* expectedRevision, uint64_t* expectedSegment,
                  bool archivedInput = false, bool wholeMap = false) {
    Csv csv(path);
    for (const auto& name : {"local_track_id","prior_feature_index","frame_index"})
        if (!csv.Has(name)) throw std::runtime_error("missing required correspondence column: " + std::string(name));
    const bool hasOldProvenance = csv.Has("coordinate_revision") || csv.Has("recovery_epoch");
    if (hasOldProvenance && (!csv.Has("coordinate_revision") || !csv.Has("recovery_epoch")))
        throw std::runtime_error("partial legacy provenance columns");
    const std::vector<std::string> quality = {
        "map_id","capture_coordinate_revision","segment_id","query_feature_index",
        "pixel_x","pixel_y","octave","inverse_sigma2","pnp_reprojection_error_px",
        "local_reprojection_error_px","descriptor_distance","pnp_inlier_ratio",
        "pnp_spatial_coverage"};
    bool full = true, any = false;
    for (const auto& name : quality) { full = full && csv.Has(name); any = any || csv.Has(name); }
    *completeQuality = full;
    if ((any && !full) || (full && !hasOldProvenance))
        throw std::runtime_error("partial correspondence quality metadata");
    const std::size_t expectedWidth = full ? 18 : (hasOldProvenance ? 5 : 3);
    if (csv.width != expectedWidth)
        throw std::runtime_error("unsupported correspondence CSV columns");
    std::vector<std::string> row;
    while (csv.Next(&row)) {
        Pair pair;
        pair.local_track_id = ParseU64(csv.Get(row,"local_track_id"),"local_track_id");
        pair.prior_feature_index = ParseU64(csv.Get(row,"prior_feature_index"),"prior_feature_index");
        pair.frame_index = Parse<int>(csv.Get(row,"frame_index"),"frame_index");
        if (pair.local_track_id == ORB_SLAM3::kInvalidVisualTrackId ||
            pair.prior_feature_index == ORB_SLAM3::kInvalidVisualFeatureIndex || pair.frame_index < 0)
            throw std::runtime_error("invalid identity or frame in correspondence CSV");
        if (hasOldProvenance) {
            pair.coordinate_revision = ParseU64(csv.Get(row,"coordinate_revision"),"coordinate_revision");
            pair.recovery_epoch = ParseU64(csv.Get(row,"recovery_epoch"),"recovery_epoch");
        }
        if (full) {
            pair.map_id = ParseU64(csv.Get(row,"map_id"),"map_id");
            pair.capture_coordinate_revision = ParseU64(csv.Get(row,"capture_coordinate_revision"),"capture_coordinate_revision");
            pair.segment_id = ParseU64(csv.Get(row,"segment_id"),"segment_id");
            pair.query_feature_index = Parse<int>(csv.Get(row,"query_feature_index"),"query_feature_index");
            pair.pixel_x = ParseFloat(csv.Get(row,"pixel_x"),"pixel_x");
            pair.pixel_y = ParseFloat(csv.Get(row,"pixel_y"),"pixel_y");
            pair.octave = Parse<int>(csv.Get(row,"octave"),"octave");
            pair.inverse_sigma2 = ParseFloat(csv.Get(row,"inverse_sigma2"),"inverse_sigma2");
            pair.pnp_reprojection_error_px = ParseFloat(csv.Get(row,"pnp_reprojection_error_px"),"pnp_reprojection_error_px");
            pair.local_reprojection_error_px = ParseFloat(csv.Get(row,"local_reprojection_error_px"),"local_reprojection_error_px");
            pair.descriptor_distance = ParseFloat(csv.Get(row,"descriptor_distance"),"descriptor_distance");
            pair.pnp_inlier_ratio = ParseFloat(csv.Get(row,"pnp_inlier_ratio"),"pnp_inlier_ratio");
            pair.pnp_spatial_coverage = ParseFloat(csv.Get(row,"pnp_spatial_coverage"),"pnp_spatial_coverage");
            if (*expectedMap == kUnset) *expectedMap = pair.map_id;
            if (!archivedInput && *expectedRevision == kUnset) *expectedRevision = pair.coordinate_revision;
            if (!archivedInput && *expectedSegment == kUnset) *expectedSegment = pair.segment_id;
            if (pair.map_id != *expectedMap || (!archivedInput &&
                (pair.coordinate_revision != *expectedRevision ||
                 (!wholeMap && pair.segment_id != *expectedSegment))))
                throw std::runtime_error("correspondence quality metadata mixes map/revision/segment");
        }
        output->push_back(pair);
    }
    if (output->empty() && !archivedInput) throw std::runtime_error("empty correspondence CSV");
}

double ParseDouble(const std::string& text,const char* name,bool allowNonfinite=false) {
    std::size_t consumed = 0;
    const double value = std::stod(text,&consumed);
    if (consumed != text.size() || (!allowNonfinite && !std::isfinite(value)))
        throw std::runtime_error(std::string("invalid ") + name);
    return value;
}

ORB_SLAM3::FinalizedFramePoseVector ReadFinalPoses(
    const std::string& path,uint64_t explicitRevision) {
    Csv csv(path);
    for (const auto& name : {"frame_index","timestamp","map_id","lost","pose_valid",
                             "tx","ty","tz","qx","qy","qz","qw"}) csv.Index(name);
    if (!csv.Has("coordinate_revision") && explicitRevision == kUnset)
        throw std::runtime_error("unversioned finalized poses require --revision");
    ORB_SLAM3::FinalizedFramePoseVector result;
    std::set<int> indices;
    std::set<double> timestamps;
    std::vector<std::string> row;
    while (csv.Next(&row)) {
        const int index = Parse<int>(csv.Get(row,"frame_index"),"frame_index");
        ORB_SLAM3::FinalizedFramePose pose;
        pose.timestamp = ParseDouble(csv.Get(row,"timestamp"),"timestamp");
        pose.map_id = ParseU64(csv.Get(row,"map_id"),"map_id");
        pose.coordinate_revision = csv.Has("coordinate_revision")
            ? ParseU64(csv.Get(row,"coordinate_revision"),"coordinate_revision") : explicitRevision;
        const int lost = Parse<int>(csv.Get(row,"lost"),"lost");
        const int valid = Parse<int>(csv.Get(row,"pose_valid"),"pose_valid");
        const int hold = csv.Has("pose_is_unverified_hold")
            ? Parse<int>(csv.Get(row,"pose_is_unverified_hold"),"pose_is_unverified_hold") : 0;
        if (index < 0 || (lost != 0 && lost != 1) || (valid != 0 && valid != 1) ||
            (hold != 0 && hold != 1) || !indices.insert(index).second ||
            !timestamps.insert(pose.timestamp).second)
            throw std::runtime_error("invalid or duplicate finalized pose identity/state");
        pose.pose_valid = valid && !lost && !hold;
        pose.lost = !pose.pose_valid;
        double values[7];
        const char* names[] = {"tx","ty","tz","qx","qy","qz","qw"};
        for (int i=0; i<7; ++i)
            values[i] = ParseDouble(csv.Get(row,names[i]),names[i],!pose.pose_valid);
        if (pose.pose_valid) {
            Eigen::Quaternionf quaternion(values[6],values[3],values[4],values[5]);
            if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f ||
                std::abs(quaternion.norm()-1.0f) > 1e-3f)
                throw std::runtime_error("invalid finalized pose quaternion");
            quaternion.normalize();
            pose.camera_from_world = Sophus::SE3f(quaternion,
                Eigen::Vector3f(values[0],values[1],values[2])).inverse();
        }
        result.push_back(std::move(pose));
    }
    if (result.empty()) throw std::runtime_error("empty finalized pose CSV");
    return result;
}

void ReadRuntimeCamera(const std::string& path,ORB_SLAM3::VisualCameraModel* camera,
                       float* orbScale) {
    cv::FileStorage settings(path,cv::FileStorage::READ);
    if (!settings.isOpened()) throw std::runtime_error("cannot read runtime settings: " + path);
    if (!settings["Camera.type"].empty()) {
        std::string type; settings["Camera.type"] >> type;
        if (type != "PinHole" && type != "Pinhole")
            throw std::runtime_error("archive reconstruction requires pinhole runtime settings");
    }
    const std::string prefix = settings["Camera1.fx"].empty() ? "Camera." : "Camera1.";
    const auto number = [&](const std::string& name) {
        const cv::FileNode node = settings[name];
        if (node.empty() || (!node.isInt() && !node.isReal()))
            throw std::runtime_error("missing numeric runtime setting: " + name);
        const double value = static_cast<double>(node);
        if (!std::isfinite(value)) throw std::runtime_error("non-finite runtime setting: " + name);
        return value;
    };
    camera->fx = number(prefix+"fx"); camera->fy = number(prefix+"fy");
    camera->cx = number(prefix+"cx"); camera->cy = number(prefix+"cy");
    camera->width = number("Camera.width"); camera->height = number("Camera.height");
    if (!settings["ORBextractor.scaleFactor"].empty()) *orbScale = number("ORBextractor.scaleFactor");
    const int resizedWidth = settings["Camera.newWidth"].empty() ? camera->width : number("Camera.newWidth");
    const int resizedHeight = settings["Camera.newHeight"].empty() ? camera->height : number("Camera.newHeight");
    if (camera->width <= 0 || camera->height <= 0 || resizedWidth <= 0 || resizedHeight <= 0 ||
        camera->fx <= 0 || camera->fy <= 0 || !std::isfinite(camera->fx) ||
        !std::isfinite(camera->fy) || !std::isfinite(camera->cx) || !std::isfinite(camera->cy))
        throw std::runtime_error("invalid runtime pinhole camera");
    const float sx = static_cast<float>(resizedWidth)/camera->width;
    const float sy = static_cast<float>(resizedHeight)/camera->height;
    camera->fx *= sx; camera->cx *= sx; camera->fy *= sy; camera->cy *= sy;
    camera->width = resizedWidth; camera->height = resizedHeight;
    camera->distortion.clear(); // Archive pixels already use ideal rays.
}

bool Replay(const ORB_SLAM3::VisualFeatureMap& source,
            const ORB_SLAM3::VisualFeatureMap& prior,const std::vector<Pair>& pairs,
            const ORB_SLAM3::PostScanMapAlignmentAdapter::Config& config,
            const std::string& label,const std::string& edgeAudit,
            const std::string& sourcePcd,const std::string& registeredPcd) {
    ORB_SLAM3::PostScanMapAlignmentAdapter adapter(config);
    ORB_SLAM3::PostScanMapAlignmentAdapter::Result result;
    std::string error;
    const bool accepted = adapter.Align(source,prior,nullptr,pairs,&result,&error);
    const auto& d = result.diagnostics;
    ORB_SLAM3::PostScanAlignmentUncertainty::Result uncertainty;
    std::string uncertaintyError;
    const bool uncertaintyValid = accepted && ORB_SLAM3::PostScanAlignmentUncertainty::Estimate(
        source,prior,result.verified_correspondences,result.verified_local_track_ids,
        result.map_from_local,&uncertainty,&uncertaintyError);
    std::cout << std::setprecision(9) << "replay=" << label
              << " accepted=" << accepted << " reason=" << error
              << " quality_required=" << config.require_correspondence_quality
              << " input_rows=" << pairs.size() << " source_tracks=" << source.Size()
              << " usable_pairs=" << d.usable_supplied_correspondences
              << " quality_rejected=" << d.quality_rejected_correspondences
              << " candidate_pairs=" << d.unique_candidate_pairs
              << " candidate_tracks=" << d.unique_candidate_tracks
              << " candidate_targets=" << d.unique_candidate_targets
              << " selected_edge_rows=" << result.verified_correspondences.size()
              << " selected_tracks=" << result.verified_local_track_ids.size()
              << " fusion_rows=" << d.fusion_eligible_correspondences
              << " fusion_tracks=" << d.fusion_eligible_tracks
              << " inliers=" << d.registration.ransacInliers
              << " ratio=" << d.registration.ransacInlierRatio
              << " paired_rmse_m=" << d.correspondence_rmse_m
              << " paired_overlap=" << d.registration.selectedVoxelOverlap
              << " frames=" << d.independent_support_frames
              << " heldout_tracks=" << d.registration.heldoutSources
              << " heldout_inliers=" << d.registration.heldoutInliers
              << " heldout_ratio=" << d.registration.heldoutInlierRatio
              << " heldout_overlap=" << d.registration.heldoutVoxelOverlap
              << " heldout_rmse_m=" << d.registration.heldoutRmse
              << " full_cloud_icp=" << d.whole_map_full_cloud_icp_accepted
              << " full_cloud_fitness_m2=" << d.whole_map_full_cloud_fitness_m2
              << " full_cloud_source_overlap=" << d.whole_map_full_cloud_source_overlap
              << " full_cloud_target_overlap=" << d.whole_map_full_cloud_target_overlap << '\n'
              << "uncertainty_valid=" << uncertaintyValid
              << " uncertainty_pairs=" << uncertainty.paired_landmarks
              << " uncertainty_reason=" << uncertaintyError << '\n'
              << result.map_from_local << '\n';
    if (!edgeAudit.empty() && !ORB_SLAM3::PostScanTrackReconstruction::SaveCorrespondencesAtomic(
            result.verified_correspondences,edgeAudit,&error)) throw std::runtime_error(error);
    if (accepted && !registeredPcd.empty()) {
        pcl::PointCloud<pcl::PointXYZ> inputCloud;
        pcl::PointCloud<pcl::PointXYZ> registeredCloud;
        if (pcl::io::loadPCDFile(sourcePcd, inputCloud) < 0)
            throw std::runtime_error("cannot load full source PCD: " + sourcePcd);
        pcl::transformPointCloud(inputCloud, registeredCloud, result.map_from_local);
        if (pcl::io::savePCDFileBinary(registeredPcd, registeredCloud) < 0)
            throw std::runtime_error("cannot save registered full source PCD: " + registeredPcd);
        std::cout << "registered_pcd=" << registeredPcd
                  << " points=" << registeredCloud.size() << '\n';
    }
    return accepted;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: post_scan_registration_replay SOURCE.vmap PRIOR.vmap metric|sim3 "
                     "[--archive FILE --finalized-poses CSV --settings YAML] "
                     "[--revision N] [--correspondences CSV] [--geometry-aware 0|1] "
                     "[--rematch 0|1 --image-support 0|1 --prior-index KIDX] "
                     "[--whole-map 0|1] "
                     "[--whole-map-correction-bounds TRANSLATION_M ROTATION_DEG] "
                     "[--source-pcd SOURCE.pcd --registered-pcd OUTPUT.pcd] "
                     "[--relaxed-update-profile 0|1] "
                     "[--seed N] "
                     "[--edge-audit CSV] [--reconstruction-audit CSV]\n";
        return 2;
    }
    const std::string sourcePath = argv[1];
    const std::string mode = argv[3];
    if (mode != "metric" && mode != "sim3") return 2;
    try {
        std::string archivePath,posesPath,settingsPath,edgeAudit,reconstructionAudit,
                    priorIndexPath,sourcePcd,registeredPcd;
        std::string pairsPath = sourcePath + ".correspondences.csv";
        bool geometryAware = true, rematch = false, imageSupport = true;
        bool wholeMap = false;
        bool relaxedUpdateProfile = false;
        bool wholeMapCorrectionBoundsSet = false;
        float wholeMapCorrectionTranslationM = 0.0f;
        float wholeMapCorrectionRotationDeg = 0.0f;
        uint64_t explicitRevision = kUnset;
        uint64_t seed = 1337;
        for (int i=4; i<argc; ++i) {
            const std::string option = argv[i];
            if (++i >= argc) throw std::runtime_error("missing option value: " + option);
            if (option == "--archive") archivePath = argv[i];
            else if (option == "--finalized-poses") posesPath = argv[i];
            else if (option == "--settings") settingsPath = argv[i];
            else if (option == "--edge-audit") edgeAudit = argv[i];
            else if (option == "--reconstruction-audit") reconstructionAudit = argv[i];
            else if (option == "--correspondences") pairsPath = argv[i];
            else if (option == "--prior-index") priorIndexPath = argv[i];
            else if (option == "--source-pcd") sourcePcd = argv[i];
            else if (option == "--registered-pcd") registeredPcd = argv[i];
            else if (option == "--whole-map") {
                const std::string value = argv[i];
                if (value != "0" && value != "1")
                    throw std::runtime_error("expected binary whole-map mode");
                wholeMap = value == "1";
            }
            else if (option == "--whole-map-correction-bounds") {
                wholeMapCorrectionBoundsSet = true;
                wholeMapCorrectionTranslationM = ParseFloat(argv[i], "whole-map correction translation bound");
                if (++i >= argc)
                    throw std::runtime_error("missing rotation bound for " + option);
                wholeMapCorrectionRotationDeg = ParseFloat(argv[i], "whole-map correction rotation bound");
                if (wholeMapCorrectionTranslationM < 0.0f ||
                    wholeMapCorrectionRotationDeg < 0.0f ||
                    wholeMapCorrectionRotationDeg > 180.0f)
                    throw std::runtime_error("whole-map correction bounds are outside valid ranges");
            }
            else if (option == "--geometry-aware" || option == "--rematch" || option == "--image-support") {
                const std::string value = argv[i];
                if (value != "0" && value != "1") throw std::runtime_error("expected binary replay mode");
                if (option == "--geometry-aware") geometryAware = value == "1";
                else if (option == "--rematch") rematch = value == "1";
                else imageSupport = value == "1";
            }
            else if (option == "--relaxed-update-profile") {
                const std::string value = argv[i];
                if (value != "0" && value != "1")
                    throw std::runtime_error("expected binary relaxed update profile");
                relaxedUpdateProfile = value == "1";
            }
            else if (option == "--revision") explicitRevision = ParseU64(argv[i],"revision");
            else if (option == "--seed") seed = ParseU64(argv[i],"seed");
            else throw std::runtime_error("unknown option: " + option);
        }
        if (archivePath.empty() != posesPath.empty() || archivePath.empty() != settingsPath.empty())
            throw std::runtime_error("--archive, --finalized-poses and --settings must be supplied together");
        if (sourcePcd.empty() != registeredPcd.empty())
            throw std::runtime_error("--source-pcd and --registered-pcd must be supplied together");
        if(seed > static_cast<uint64_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("seed must fit a nonnegative signed 32-bit integer");
        cv::setRNGSeed(static_cast<int>(seed));
        std::srand(static_cast<unsigned int>(seed));
        std::cout << "random_seed=" << seed << '\n';
        if (rematch && (archivePath.empty() || priorIndexPath.empty()))
            throw std::runtime_error("rematching requires archive inputs and --prior-index");
        namespace fs = boost::filesystem;
        const auto normalized = [](const std::string& path) {
            if (path.empty()) return std::string();
            return fs::weakly_canonical(fs::absolute(path)).string();
        };
        for (const auto& output : {edgeAudit,reconstructionAudit}) {
            if (output.empty()) continue;
            for (const auto& input : {sourcePath,std::string(argv[2]),archivePath,posesPath,settingsPath,
                                      sourcePath+".ids.csv",pairsPath,priorIndexPath,sourcePcd})
                if (!input.empty() && normalized(output) == normalized(input))
                    throw std::runtime_error("replay audit output would overwrite an input");
        }
        if (!registeredPcd.empty()) {
            for (const auto& input : {sourcePath,std::string(argv[2]),sourcePcd})
                if (!input.empty() && normalized(registeredPcd) == normalized(input))
                    throw std::runtime_error("registered PCD output would overwrite an input");
        }
        if (!edgeAudit.empty() && !reconstructionAudit.empty() && normalized(edgeAudit) == normalized(reconstructionAudit))
            throw std::runtime_error("audit outputs must be distinct");
        ORB_SLAM3::VisualFeatureMap source, prior;
        ORB_SLAM3::VisualCameraModel camera,priorCamera;
        std::string error;
        if (!ORB_SLAM3::VisualFeatureMap::Load(sourcePath, &source, &camera, &error) ||
            !ORB_SLAM3::VisualFeatureMap::Load(argv[2], &prior, &priorCamera, &error)) throw std::runtime_error(error);
        std::ifstream idsFile(sourcePath + ".ids.csv");
        if (!idsFile) throw std::runtime_error("Missing source identity sidecar");
        std::string line;
        if (!ReadLine(idsFile,&line) || line != "feature_index,local_track_id") throw std::runtime_error("invalid source identity header");
        std::vector<uint64_t> ids;
        while (ReadLine(idsFile,&line)) {
            const auto fields = Split(line);
            if (fields.size() != 2) throw std::runtime_error("malformed source identity row");
            const auto index = ParseU64(fields[0],"feature_index");
            if (index != ids.size()) throw std::runtime_error("non-contiguous source identity sidecar");
            ids.push_back(ParseU64(fields[1],"local_track_id"));
        }
        if (ids.size() != source.Size() || !source.SetFeatures(source.Features(),ids,&error)) throw std::runtime_error(error.empty() ? "source identity count mismatch" : error);
        std::vector<Pair> pairs;
        bool completeQuality = false;
        uint64_t expectedMap = kUnset, expectedRevision = kUnset, expectedSegment = kUnset;
        ParseSidecar(pairsPath, &pairs, &completeQuality, &expectedMap, &expectedRevision,
                     &expectedSegment, !archivePath.empty(), wholeMap);
        ORB_SLAM3::PostScanMapAlignmentAdapter::Config config;
        config.metric_alignment = mode == "metric";
        config.maximum_target_landmarks = 4096;
        config.minimum_nonmetric_scale = 0.5f;
        config.maximum_nonmetric_scale = 2.0f;
        config.expected_map_id = expectedMap;
        config.expected_coordinate_revision = expectedRevision;
        config.expected_segment_id = wholeMap ? kUnset : expectedSegment;
        config.whole_map_registration = wholeMap;
        config.whole_map_full_cloud_icp = wholeMap && config.metric_alignment;
        config.force_trusted_correspondences = completeQuality;
        config.require_correspondence_quality = completeQuality;
        config.validate_disjoint_track_holdout = completeQuality;
        if (completeQuality) {
            config.maximum_source_position_sigma_m = 0.15f;
            config.maximum_fusion_source_position_sigma_m = 0.15f;
            config.maximum_registration_source_position_sigma_m = 0.40f;
        }
        if (relaxedUpdateProfile) config.ApplyRelaxedUpdateProfile();
        if (wholeMapCorrectionBoundsSet) {
            if (!wholeMap)
                throw std::runtime_error("whole-map correction bounds require --whole-map 1");
            // Explicit replay bounds intentionally override the profile
            // default and are useful for diagnostic exports.
            config.whole_map_icp_max_correction_translation_m =
                wholeMapCorrectionTranslationM;
            config.whole_map_icp_max_correction_rotation_deg =
                wholeMapCorrectionRotationDeg;
        }
        if (archivePath.empty())
            return Replay(source,prior,pairs,config,"snapshot",edgeAudit,
                          sourcePcd,registeredPcd) ? 0 : 1;
        ORB_SLAM3::ExplorationSubmap archive;
        if (!ORB_SLAM3::ExplorationSubmap::Load(archivePath,&archive,&error)) throw std::runtime_error(error);
        std::map<int,const ORB_SLAM3::ExplorationSubmapFrame*> frames;
        for (const auto& frame : archive.Frames())
            if (!frames.emplace(frame.frame_index,&frame).second)
                throw std::runtime_error("duplicate archive frame identity");
        std::set<uint64_t> maps;
        for (auto& pair : pairs) {
            const auto found = frames.find(pair.frame_index);
            if (found == frames.end()) throw std::runtime_error("correspondence frame is missing from archive");
            const auto& frame = *found->second;
            if ((pair.map_id != kUnset && pair.map_id != frame.map_id) ||
                (pair.capture_coordinate_revision != kUnset && pair.capture_coordinate_revision != frame.coordinate_revision) ||
                (pair.recovery_epoch != kUnset && pair.recovery_epoch != frame.visual_recovery_epoch))
                throw std::runtime_error("correspondence/archive provenance mismatch");
            pair.map_id = frame.map_id;
            pair.capture_coordinate_revision = frame.coordinate_revision;
            pair.recovery_epoch = frame.visual_recovery_epoch;
            if (pair.coordinate_revision == kUnset) pair.coordinate_revision = frame.coordinate_revision;
            maps.insert(pair.map_id);
        }
        if (maps.size() != 1) throw std::runtime_error("source correspondence sidecar spans multiple maps");
        const auto poses = ReadFinalPoses(posesPath,explicitRevision);
        uint64_t finalRevision = explicitRevision;
        if (finalRevision == kUnset) {
            bool foundRevision = false;
            for (const auto& pose : poses) if (pose.pose_valid && pose.map_id == *maps.begin())
                { finalRevision = foundRevision ? std::max(finalRevision,pose.coordinate_revision) : pose.coordinate_revision; foundRevision = true; }
            if (!foundRevision) throw std::runtime_error("no valid finalized pose for source map");
        }
        ORB_SLAM3::PostScanTrackReconstruction::Config reconstruction;
        reconstruction.map_id = *maps.begin();
        reconstruction.final_coordinate_revision = finalRevision;
        reconstruction.require_metric_frames = mode == "metric";
        reconstruction.geometry_aware_selection = geometryAware;
        reconstruction.maximum_position_sigma_m = relaxedUpdateProfile ? 0.75f :
            config.maximum_registration_source_position_sigma_m;
        ReadRuntimeCamera(settingsPath,&camera,&reconstruction.orb_scale_factor);
        ORB_SLAM3::PostScanLocalMapSnapshot::LandmarkVector live;
        for (std::size_t i=0; i<source.Size(); ++i) {
            ORB_SLAM3::PostScanLocalMapSnapshot::Landmark landmark;
            landmark.id = ids[i]; landmark.position = source.Features()[i].position;
            landmark.descriptor = source.Features()[i].descriptor;
            live.push_back(std::move(landmark));
        }
        ORB_SLAM3::PostScanTrackReconstruction::SegmentVector segments;
        if (!ORB_SLAM3::PostScanTrackReconstruction::Build(archive.Frames(),poses,live,pairs,
                camera,reconstruction,&segments,&error)) throw std::runtime_error(error);
        if (!reconstructionAudit.empty() && !ORB_SLAM3::PostScanTrackReconstruction::SaveReportAtomic(
                segments,reconstructionAudit,&error)) throw std::runtime_error(error);
        bool accepted = false;
        std::vector<Pair> wholePairs;
        auto wholeFeatures = source.Features();
        std::map<uint64_t, std::size_t> wholeIndices;
        for(std::size_t i = 0; i < ids.size(); ++i) {
            wholeIndices.emplace(ids[i], i);
            if(wholeMap) wholeFeatures[i].triangulation_position_sigma_m = -1.0f;
        }
        ORB_SLAM3::VisualKeyframeIndex priorIndex;
        if (rematch && (!ORB_SLAM3::VisualKeyframeIndex::Load(priorIndexPath,&priorIndex,&error) ||
                        !priorIndex.CompatibleWithFeatureMap(prior))) throw std::runtime_error(error);
        for (auto& segment : segments) {
            if (segment.snapshot.Size() > 0) {
                std::vector<Pair> trainingPairs;
                if (!ORB_SLAM3::PostScanPriorRematcher::FilterTrainingCorrespondences(
                        segment, segment.correspondences, &trainingPairs, &error))
                    throw std::runtime_error(error);
                segment.correspondences = std::move(trainingPairs);
                if (rematch) {
                    ORB_SLAM3::PostScanPriorRematcher::Result matched;
                    ORB_SLAM3::PostScanPriorRematcher::Config rematcherConfig;
                    rematcherConfig.independent_image_support = imageSupport;
                    rematcherConfig.maximum_registration_source_position_sigma_m = 0.40f;
                    if (!ORB_SLAM3::PostScanPriorRematcher::Build(segment,archive.Frames(),poses,
                            prior,priorIndex,camera,rematcherConfig,
                            &matched,&error)) throw std::runtime_error(error);
                    std::vector<Pair> combined;
                    ORB_SLAM3::PostScanPriorRematcher::Merge(segment.correspondences,
                        matched.correspondences,&combined);
                    segment.correspondences = std::move(combined);
                    std::cout << "rematched_segment=" << segment.segment_id
                              << " image_support=" << imageSupport
                              << " frozen_image_rows=" << segment.image_support_observations.size()
                              << " new_rows=" << matched.correspondences.size()
                              << " combined_rows=" << segment.correspondences.size() << '\n';
                    if (!reconstructionAudit.empty() &&
                        !ORB_SLAM3::PostScanPriorRematcher::SaveReportAtomic(matched,
                            reconstructionAudit+".segment_"+std::to_string(segment.segment_id)+".rematch.csv",
                            &error)) throw std::runtime_error(error);
                }
            }
            std::cout << "reconstructed_segment=" << segment.segment_id
                      << " frames=" << segment.report.usable_frames
                      << " tracks=" << segment.report.input_tracks << "->" << segment.report.output_tracks
                      << " pairs=" << segment.report.input_correspondences << "->" << segment.report.output_correspondences
                      << " duplicate_track_frames=" << segment.report.duplicate_track_frame_features
                      << " holdout_rejected=" << segment.report.rejected_holdout
                      << " sigma_rejected=" << segment.report.rejected_position_sigma
                      << " identity_rejected=" << segment.report.ambiguous_feature_identities
                      << " reason=" << segment.report.rejection_reason << '\n';
            if(wholeMap) {
                if(!segment.report.rejection_reason.empty() || segment.snapshot.Empty()) continue;
                wholePairs.insert(wholePairs.end(), segment.correspondences.begin(), segment.correspondences.end());
                for(std::size_t i = 0; i < segment.snapshot.Size(); ++i) {
                    const auto found = wholeIndices.find(segment.snapshot.TransientMapPointIds()[i]);
                    if(found == wholeIndices.end()) continue;
                    auto& native = wholeFeatures[found->second];
                    const auto& reconstructed = segment.snapshot.Features()[i];
                    const float sigma = reconstructed.triangulation_position_sigma_m;
                    if(!std::isfinite(sigma) || sigma <= 0 ||
                       sigma > config.maximum_registration_source_position_sigma_m ||
                       (native.position-reconstructed.position).norm() > config.correspondence_inlier_distance_m) continue;
                    if(native.triangulation_position_sigma_m < 0 || sigma < native.triangulation_position_sigma_m)
                        native.triangulation_position_sigma_m = sigma;
                }
                continue;
            }
            config.expected_map_id = segment.map_id;
            config.expected_coordinate_revision = segment.final_coordinate_revision;
            config.expected_segment_id = segment.segment_id;
            config.force_trusted_correspondences = true;
            config.require_correspondence_quality = completeQuality;
            config.validate_disjoint_track_holdout = completeQuality;
            if (relaxedUpdateProfile) config.ApplyRelaxedUpdateProfile();
            accepted |= Replay(segment.snapshot,prior,segment.correspondences,config,
                "archive_segment_"+std::to_string(segment.segment_id),
                edgeAudit.empty() ? std::string() : edgeAudit+".segment_"+std::to_string(segment.segment_id)+".csv",
                std::string(), std::string());
        }
        if(wholeMap) {
            // Rebuild correspondences/support, then estimate exactly one
            // transform for the saved native whole-scan cloud. Segment
            // reconstructions never get independently transformed/stiched.
            ORB_SLAM3::VisualFeatureMap wholeSource;
            if(!wholeSource.SetFeatures(std::move(wholeFeatures), ids, &error)) throw std::runtime_error(error);
            config.expected_map_id = *maps.begin();
            config.expected_coordinate_revision = finalRevision;
            config.expected_segment_id = kUnset;
            config.force_trusted_correspondences = true;
            config.require_correspondence_quality = completeQuality;
            config.validate_disjoint_track_holdout = completeQuality;
            accepted = Replay(wholeSource, prior, wholePairs, config, "archive_whole_scan",
                              edgeAudit, sourcePcd, registeredPcd);
        }
        return accepted ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << "post_scan_registration_replay: " << exception.what() << '\n';
        return 2;
    }
}
