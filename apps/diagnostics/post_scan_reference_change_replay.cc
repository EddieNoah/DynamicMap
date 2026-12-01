#include "FeatureMapBeliefAdapter.h"
#include "PostScanAppearanceUpdate.h"
#include "PostScanReferenceChangeAudit.h"
#include "VisualFeatureMap.h"
#include "VisualKeyframeIndex.h"

#include <boost/filesystem.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace ORB_SLAM3;
constexpr int kExitInput = 2;

struct Arguments {
    std::string jointMap, jointIndex;
    std::string parentMap, parentIndex, candidateMap, candidateIndex;
    std::string frames, settings, queryLog, output, auditReport;
};

std::string Json(const std::string& value) {
    std::ostringstream stream;
    stream << '"';
    for (const unsigned char c : value) {
        switch (c) {
        case '"': stream << "\\\""; break;
        case '\\': stream << "\\\\"; break;
        case '\n': stream << "\\n"; break;
        case '\r': stream << "\\r"; break;
        case '\t': stream << "\\t"; break;
        default:
            if (c < 0x20) stream << "\\u" << std::hex << std::setw(4)
                << std::setfill('0') << static_cast<int>(c) << std::dec;
            else stream << static_cast<char>(c);
        }
    }
    return stream.str()+'"';
}

std::string Canonical(const std::string& path) {
    if (path.empty()) return {};
    return boost::filesystem::weakly_canonical(
        boost::filesystem::absolute(path)).string();
}

void RequireDistinct(const Arguments& args) {
    std::vector<std::pair<const char*,std::string>> paths = {
        {"parent-map",args.parentMap},{"parent-index",args.parentIndex},
        {"candidate-map",args.candidateMap},{"candidate-index",args.candidateIndex},
        {"frames",args.frames},{"settings",args.settings},{"query-log",args.queryLog},
        {"output",args.output}};
    for (const auto& item : paths) if (item.second.empty())
        throw std::runtime_error(std::string("missing --")+item.first);
    if (!args.auditReport.empty()) paths.emplace_back("reference-change-audit-report",args.auditReport);
    if (!args.jointMap.empty()) paths.emplace_back("joint-map",args.jointMap);
    if (!args.jointIndex.empty()) paths.emplace_back("joint-index",args.jointIndex);
    std::vector<std::string> inputs;
    for (const auto& item : paths) {
        const std::string normalized = Canonical(item.second);
        for (const auto& previous : inputs) {
            if (normalized == previous ||
                (boost::filesystem::exists(normalized) && boost::filesystem::exists(previous) &&
                 boost::filesystem::equivalent(normalized,previous)))
                throw std::runtime_error("input/output paths must be distinct");
        }
        inputs.push_back(normalized);
    }
    for (const auto& map : {args.parentMap,args.candidateMap,args.jointMap}) {
        if (map.empty()) continue;
        const auto repository = Canonical(FeatureMapBeliefAdapter::RepositoryPath(map));
        const auto output = Canonical(args.output);
        if (output == repository || output.compare(0,repository.size()+1,repository+"/") == 0)
            throw std::runtime_error("output must be outside input belief repositories");
    }
}

Arguments ParseArguments(int argc, char** argv) {
    Arguments args;
    std::set<std::string> options;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (!options.insert(option).second) throw std::runtime_error("duplicate option "+option);
        if (index+1 >= argc) throw std::runtime_error("missing value for "+option);
        const std::string value = argv[++index];
        if (option == "--parent-map") args.parentMap = value;
        else if (option == "--parent-index") args.parentIndex = value;
        else if (option == "--candidate-map") args.candidateMap = value;
        else if (option == "--candidate-index") args.candidateIndex = value;
        else if (option == "--frames") args.frames = value;
        else if (option == "--settings") args.settings = value;
        else if (option == "--query-log") args.queryLog = value;
        else if (option == "--output") args.output = value;
        else if (option == "--reference-change-audit-report") args.auditReport = value;
        else if (option == "--joint-map") args.jointMap = value;
        else if (option == "--joint-index") args.jointIndex = value;
        else throw std::runtime_error("unknown option "+option);
    }
    RequireDistinct(args);
    return args;
}

struct Summary {
    bool found = false;
    std::string beliefRobotId;
    std::map<std::string,std::string> values;
};

const std::string& Value(const Summary& summary, const std::string& name) {
    const auto found = summary.values.find(name);
    if (found == summary.values.end()) throw std::runtime_error("query summary missing "+name);
    return found->second;
}

std::size_t UnsignedValue(const Summary& summary, const std::string& name) {
    const std::string& text = Value(summary,name);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("invalid query summary integer "+name);
    std::size_t used = 0;
    const unsigned long long value = std::stoull(text,&used);
    if (used != text.size() || value > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("query summary integer outside range "+name);
    return static_cast<std::size_t>(value);
}

int IntValue(const Summary& summary, const std::string& name, int minimum) {
    const std::size_t value = UnsignedValue(summary,name);
    if (value < static_cast<std::size_t>(minimum) || value > std::numeric_limits<int>::max())
        throw std::runtime_error("query summary uses a weaker or invalid threshold "+name);
    return static_cast<int>(value);
}

float AngleValue(const Summary& summary) {
    const std::string& text = Value(summary,"reference_change_viewpoint_angle_deg");
    std::size_t used = 0;
    const float value = std::stof(text,&used);
    if (used != text.size() || !std::isfinite(value) || value < 0 || value > 60)
        throw std::runtime_error("query summary uses invalid or weakened viewpoint threshold");
    return value;
}

Summary ReadSummary(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open query log: "+path);
    Summary summary;
    std::string line;
    const std::string robotDeclaration = "[visual-localization] belief robot_id=";
    while (std::getline(stream,line)) {
        if (line.compare(0,robotDeclaration.size(),robotDeclaration) == 0) {
            const std::string robotId = line.substr(robotDeclaration.size());
            // The merger serializes robot IDs as robot:bit, and query logs
            // carry one token per identity. Never infer this identity from
            // the replay process environment or a contributor in the candidate.
            if (robotId.empty() || std::any_of(robotId.begin(),robotId.end(),
                    [](unsigned char c) { return c <= 0x20 || c == 0x7f || c == ':'; }))
                throw std::runtime_error("query log has an invalid belief robot identity");
            if (!summary.beliefRobotId.empty() && summary.beliefRobotId != robotId)
                throw std::runtime_error("query log has conflicting belief robot identities");
            summary.beliefRobotId = robotId;
        }
        if (line.find("[visual-localization] query finished:") == std::string::npos) continue;
        if (summary.found) throw std::runtime_error("query log has multiple query finished summaries");
        summary.found = true;
        std::istringstream fields(line.substr(line.find("query finished:")+15));
        std::string token;
        while (fields >> token) {
            const std::size_t equal = token.find('=');
            if (equal != std::string::npos) {
                const std::string key = token.substr(0,equal);
                const std::string value = token.substr(equal+1);
                const auto inserted = summary.values.emplace(key,value);
                if (!inserted.second && inserted.first->second != value)
                    throw std::runtime_error("query summary has conflicting duplicate key");
            }
        }
    }
    if (!summary.found) throw std::runtime_error("query log has no query finished summary");
    if (summary.beliefRobotId.empty())
        throw std::runtime_error("query log has no writer belief robot identity declaration");
    const auto summaryRobot = summary.values.find("belief_robot_id");
    if (summaryRobot != summary.values.end() && summaryRobot->second != summary.beliefRobotId)
        throw std::runtime_error("query summary belief robot identity differs from writer declaration");
    const auto get = [&](const char* key) {
        const auto found = summary.values.find(key);
        return found == summary.values.end() ? std::string() : found->second;
    };
    if (get("map_update_type") != "reference_maintenance" &&
        !(get("map_update_type") == "geometry" &&
          get("maintenance_stage_map") != "none" && !get("maintenance_stage_map").empty()))
        throw std::runtime_error("query summary map_update_type is not reference_maintenance");
    if (get("reference_change_audit_passed") != "1")
        throw std::runtime_error("query summary reference-change audit did not pass");
    if (UnsignedValue(summary,"reference_change_evidence") == 0)
        throw std::runtime_error("query summary has no reference-change evidence");
    if (UnsignedValue(summary,"appearance_geometry_changes") != 0)
        throw std::runtime_error("query summary reports appearance geometry changes");
    return summary;
}

VisualCameraModel ReadCamera(const std::string& path) {
    cv::FileStorage settings(path,cv::FileStorage::READ);
    if (!settings.isOpened()) throw std::runtime_error("cannot open settings: "+path);
    if (!settings["Camera.type"].empty()) {
        std::string type; settings["Camera.type"] >> type;
        if (type != "PinHole" && type != "Pinhole")
            throw std::runtime_error("reference replay requires a pinhole runtime camera");
    }
    const auto read = [&](const std::string& name) {
        const cv::FileNode node = settings[name];
        if (node.empty() || (!node.isInt() && !node.isReal())) throw std::runtime_error("missing numeric setting "+name);
        const double value = static_cast<double>(node);
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite setting "+name);
        return value;
    };
    const auto dimension = [&](const std::string& name) {
        const double value = read(name);
        if (value < 1 || value > 100000 || value != std::floor(value))
            throw std::runtime_error("invalid camera dimension "+name);
        return static_cast<int>(value);
    };
    const std::string prefix = settings["Camera1.fx"].empty() ? "Camera." : "Camera1.";
    VisualCameraModel camera;
    camera.fx = read(prefix+"fx"); camera.fy = read(prefix+"fy");
    camera.cx = read(prefix+"cx"); camera.cy = read(prefix+"cy");
    camera.width = dimension("Camera.width");
    camera.height = dimension("Camera.height");
    const int oldWidth = camera.width, oldHeight = camera.height;
    if (!settings["Camera.newWidth"].empty()) camera.width = dimension("Camera.newWidth");
    if (!settings["Camera.newHeight"].empty()) camera.height = dimension("Camera.newHeight");
    camera.fx *= static_cast<float>(camera.width)/oldWidth;
    camera.cx *= static_cast<float>(camera.width)/oldWidth;
    camera.fy *= static_cast<float>(camera.height)/oldHeight;
    camera.cy *= static_cast<float>(camera.height)/oldHeight;
    camera.distortion.clear();
    if (!std::isfinite(camera.fx) || !std::isfinite(camera.fy) || !std::isfinite(camera.cx) ||
        !std::isfinite(camera.cy) || camera.fx <= 0 || camera.fy <= 0 || camera.width <= 0 || camera.height <= 0)
        throw std::runtime_error("invalid runtime camera");
    return camera;
}

bool SameRecord(const VisualKeyframeRecord& a, const VisualKeyframeRecord& b) {
    if (a.keyframe_id != b.keyframe_id || a.timestamp != b.timestamp ||
        std::memcmp(a.camera_center.data(),b.camera_center.data(),3*sizeof(float)) != 0 ||
        a.feature_indices != b.feature_indices || a.descriptors.size() != b.descriptors.size()) return false;
    return cv::norm(a.descriptors,b.descriptors,cv::NORM_INF) == 0.0;
}

bool SameBytes(const std::string& a, const std::string& b) {
    if (!boost::filesystem::is_regular_file(a) || !boost::filesystem::is_regular_file(b) ||
        boost::filesystem::file_size(a) != boost::filesystem::file_size(b)) return false;
    std::ifstream left(a,std::ios::binary), right(b,std::ios::binary);
    if (!left || !right) return false;
    std::istreambuf_iterator<char> first(left), end, second(right);
    while (first != end && second != end && *first == *second) { ++first; ++second; }
    return first == end && second == end && !left.bad() && !right.bad();
}

bool GeometryUnchanged(const VisualFeatureMap& parent,const VisualFeatureMap& candidate,
                       std::size_t boundary, bool allowCandidateActivation) {
    if (parent.Size() != candidate.Size()) return false;
    for (std::size_t index = 0; index < parent.Size(); ++index) {
        const auto& before = parent.Features()[index];
        const auto& after = candidate.Features()[index];
        if (std::memcmp(before.position.data(),after.position.data(),3*sizeof(float)) != 0 ||
            before.triangulation_position_sigma_m != after.triangulation_position_sigma_m ||
            cv::norm(before.descriptor,after.descriptor,cv::NORM_INF) != 0.0) return false;
        if (before.globally_verified != after.globally_verified &&
            !(allowCandidateActivation && index >= boundary && !before.globally_verified &&
              after.globally_verified && after.trusted_map_validation_count >= 3)) return false;
        if (index < boundary &&
            (before.trusted_map_validation_count != after.trusted_map_validation_count ||
             before.last_trusted_validation_source_id != after.last_trusted_validation_source_id ||
             before.last_trusted_validation_frame != after.last_trusted_validation_frame)) return false;
    }
    return true;
}

void VerifyIndex(const VisualFeatureMap& parent,const VisualFeatureMap& candidate,
    const VisualKeyframeIndex& parentIndex,const VisualKeyframeIndex& candidateIndex,
    const PostScanAppearanceUpdate::Result& appearance,
    const VisualFeatureObservationAssociationVector& accepted) {
    if (!parentIndex.CompatibleWithFeatureMap(parent) ||
        !candidateIndex.CompatibleWithFeatureMap(candidate) ||
        candidateIndex.FeatureFingerprint() == 0 ||
        candidateIndex.FeatureFingerprint() != candidate.PrefixFingerprint(candidateIndex.IndexedFeatureCount()) ||
        candidateIndex.IndexedFeatureCount() != candidate.Size() ||
        parentIndex.ReferenceFeatureCount() == 0 ||
        parentIndex.ReferenceFeatureCount() != candidateIndex.ReferenceFeatureCount() ||
        parentIndex.Size() > candidateIndex.Size())
        throw std::runtime_error("candidate index map compatibility or reference boundary failed");
    uint64_t maximumId = 0;
    for (std::size_t index = 0; index < parentIndex.Size(); ++index) {
        if (!SameRecord(parentIndex.Records()[index],candidateIndex.Records()[index]))
            throw std::runtime_error("candidate index changed or removed inherited records");
        maximumId = std::max(maximumId,parentIndex.Records()[index].keyframe_id);
    }
    if (accepted.size() != appearance.observations.size())
        throw std::runtime_error("appearance association shape mismatch");
    struct View {
        double timestamp = -1;
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        std::size_t count = 0;
        std::map<std::size_t,std::vector<cv::Mat>> rows;
    };
    std::map<std::pair<uint32_t,int>,View> views;
    for (std::size_t index = 0; index < accepted.size(); ++index) {
        if (accepted[index] == kInvalidVisualFeatureIndex) continue;
        const auto& observation = appearance.observations[index];
        auto& view = views[{observation.source_id,observation.frame_index}];
        if (view.count == 0) view.timestamp = observation.timestamp;
        if (view.timestamp != observation.timestamp || !observation.has_camera_center)
            throw std::runtime_error("appearance view identity is inconsistent");
        view.sum += observation.camera_center.cast<double>();
        ++view.count;
        view.rows[accepted[index]].push_back(observation.descriptor);
    }
    for (std::size_t index = parentIndex.Size(); index < candidateIndex.Size(); ++index) {
        const auto& record = candidateIndex.Records()[index];
        if (maximumId == std::numeric_limits<uint64_t>::max() || record.keyframe_id != ++maximumId)
            throw std::runtime_error("candidate query index identifiers are not append-only");
        bool supported = false;
        for (const auto& entry : views) {
            const auto& view = entry.second;
            const Eigen::Vector3f center = (view.sum*(1.0/static_cast<double>(view.count))).cast<float>();
            if (record.timestamp != view.timestamp ||
                std::memcmp(record.camera_center.data(),center.data(),3*sizeof(float)) != 0) continue;
            bool allRows = true;
            std::set<std::size_t> unique;
            for (int row = 0; row < record.descriptors.rows; ++row) {
                const auto id = record.feature_indices[row];
                const auto found = view.rows.find(id);
                if (!unique.insert(id).second || found == view.rows.end()) { allRows = false; break; }
                bool descriptorFound = false;
                for (const auto& descriptor : found->second)
                    if (cv::norm(record.descriptors.row(row),descriptor,cv::NORM_INF) == 0.0)
                        descriptorFound = true;
                if (!descriptorFound) { allRows = false; break; }
            }
            if (allRows) { supported = true; break; }
        }
        if (!supported) throw std::runtime_error("candidate query index descriptor or viewpoint lacks audited appearance evidence");
    }
}

struct TemporaryDirectory {
    boost::filesystem::path path;
    TemporaryDirectory() : path(boost::filesystem::temp_directory_path()/
        boost::filesystem::unique_path("dm8-reference-replay-%%%%-%%%%-%%%%")) {
        if (!boost::filesystem::create_directory(path))
            throw std::runtime_error("cannot create reference replay temporary directory");
    }
    ~TemporaryDirectory() { boost::system::error_code error; boost::filesystem::remove_all(path,error); }
};

void VerifyBelief(const FeatureMapBeliefAdapter& expected,
                 const FeatureMapBeliefAdapter& candidate,
                 const std::vector<BeliefVoxel>& inherited,
                 bool inheritedRepository) {
    const BeliefMap* left = expected.Belief();
    const BeliefMap* right = candidate.Belief();
    if (!left || !right || left->VoxelSize() != right->VoxelSize())
        throw std::runtime_error("candidate belief voxel scale differs from replay");
    const auto metadata = [](const BeliefMap& belief) {
        const auto entries = belief.GetAllMeta();
        return std::map<std::string,std::string>(entries.begin(),entries.end());
    };
    const auto expectedMetadata = metadata(*left);
    const auto candidateMetadata = metadata(*right);
    if (expectedMetadata != candidateMetadata) {
        std::string differingKey;
        for (const auto& entry : expectedMetadata) {
            const auto supplied = candidateMetadata.find(entry.first);
            if (supplied == candidateMetadata.end() || supplied->second != entry.second) {
                differingKey = entry.first;
                break;
            }
        }
        if (differingKey.empty()) {
            for (const auto& entry : candidateMetadata)
                if (!expectedMetadata.count(entry.first)) { differingKey = entry.first; break; }
        }
        throw std::runtime_error("candidate belief metadata or evidence watermarks differ from replay: "+differingKey);
    }
    using Key = std::tuple<int32_t,int32_t,int32_t>;
    const auto key = [](const BeliefVoxel& voxel) {
        return Key(voxel.key.x,voxel.key.y,voxel.key.z);
    };
    std::map<Key,BeliefVoxel> prior, actual;
    for (const auto& voxel : inherited) prior.emplace(key(voxel),voxel);
    const auto actualSnapshot = right->Snapshot();
    for (const auto& voxel : actualSnapshot)
        if (!actual.emplace(key(voxel),voxel).second)
            throw std::runtime_error("candidate belief has duplicate voxel keys");
    const auto expectedSnapshot = left->Snapshot();
    if (actual.size() != expectedSnapshot.size())
        throw std::runtime_error("candidate belief voxel count differs from replay");
    // The merger records wall-clock time. Compare all inherited timestamps
    // exactly and consistently substitute only times created by this route.
    std::map<int64_t,int64_t> routeTimes;
    const int64_t maximumRouteTime = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count() + 1000000;
    const auto sameTime = [&](int64_t replay, int64_t supplied, int64_t old) {
        if (inheritedRepository && replay == old) return supplied == old;
        if (supplied <= 0 || supplied > maximumRouteTime ||
            (inheritedRepository && supplied < old)) return false;
        const auto inserted = routeTimes.emplace(replay,supplied);
        return inserted.second || inserted.first->second == supplied;
    };
    for (const auto& a : expectedSnapshot) {
        const auto found = actual.find(key(a));
        const auto old = prior.find(key(a));
        if (found == actual.end() || old == prior.end())
            throw std::runtime_error("candidate belief changed inherited voxel identities");
        const auto& b = found->second;
        const auto& p = old->second;
        if (a.log_odds != b.log_odds || a.n_observers != b.n_observers ||
            a.n_positive != b.n_positive || a.n_negative != b.n_negative ||
            std::memcmp(a.centroid.data(),b.centroid.data(),3*sizeof(float)) != 0 ||
            a.contributor_mask != b.contributor_mask ||
            a.positive_contributor_mask != b.positive_contributor_mask ||
            a.free_space_contributor_mask != b.free_space_contributor_mask ||
            a.prior_seed != b.prior_seed || a.live_positive != b.live_positive ||
            a.live_positive_contributor_mask != b.live_positive_contributor_mask ||
            a.committed != b.committed || a.tombstoned != b.tombstoned ||
            a.w_sum != b.w_sum ||
            std::memcmp(a.c_mean.data(),b.c_mean.data(),3*sizeof(double)) != 0 ||
            std::memcmp(a.c_M2.data(),b.c_M2.data(),3*sizeof(double)) != 0 ||
            a.view_bins != b.view_bins || a.desc_match_count != b.desc_match_count ||
            a.desc_total_count != b.desc_total_count ||
            a.descriptor.type() != b.descriptor.type() || a.descriptor.size() != b.descriptor.size() ||
            cv::norm(a.descriptor,b.descriptor,cv::NORM_INF) != 0.0 ||
            !sameTime(a.first_seen_us,b.first_seen_us,p.first_seen_us) ||
            !sameTime(a.last_update_us,b.last_update_us,p.last_update_us) ||
            b.first_seen_us > b.last_update_us)
            throw std::runtime_error("candidate belief voxel state differs from independent replay");
    }
}

void WriteResult(const Arguments& args, const Summary& summary,
                 const VisualFeatureMap& parent, const VisualFeatureMap& candidate,
                 const VisualKeyframeIndex& parentIndex, const VisualKeyframeIndex& candidateIndex,
                 std::size_t boundary, const PostScanReferenceChangeAudit::Result& reference,
                 const FeatureMapBeliefAdapter::Report& lifecycle,
                 const PostScanAppearanceUpdate::Result& appearance,
                 const FeatureMapBeliefAdapter::Report& appearanceMerge,
                 bool geometryMatch, bool indexMatch, bool bytesMatch, bool verified) {
    const auto temporary = args.output+".tmp."+boost::filesystem::unique_path("%%%%-%%%%-%%%%").string();
    std::ofstream stream(temporary,std::ios::out|std::ios::trunc);
    if (!stream) throw std::runtime_error("cannot write output JSON");
    const auto& r = reference.report;
    const auto& lr = lifecycle.reference_lifecycle;
    const auto& ar = appearanceMerge.appearance_update;
    stream << "{\n  \"schema_version\":1,\n  \"verified\":" << (verified?"true":"false")
           << ",\n  \"map_update_type\":\"reference_maintenance\""
           << ",\n  \"update_type\":\"reference_maintenance\",\n  \"accepted\":true"
           << ",\n  \"parent_map\":" << Json(Canonical(args.parentMap))
           << ",\n  \"candidate_map\":" << Json(Canonical(args.candidateMap))
           << ",\n  \"parent_index\":" << Json(Canonical(args.parentIndex))
           << ",\n  \"candidate_index\":" << Json(Canonical(args.candidateIndex))
           << ",\n  \"frames\":" << Json(Canonical(args.frames))
           << ",\n  \"settings\":" << Json(Canonical(args.settings))
           << ",\n  \"query_log\":" << Json(Canonical(args.queryLog))
           << ",\n  \"belief_robot_id\":" << Json(summary.beliefRobotId)
           << ",\n  \"reference_change_audit_report\":" << Json(Canonical(args.auditReport))
           << ",\n  \"parent_belief_repository\":" << Json(Canonical(FeatureMapBeliefAdapter::RepositoryPath(args.parentMap)))
           << ",\n  \"candidate_belief_repository\":" << Json(Canonical(FeatureMapBeliefAdapter::RepositoryPath(args.candidateMap)))
           << ",\n  \"candidate_belief_verified\":true"
           << ",\n  \"joint_map\":" << Json(Canonical(args.jointMap))
           << ",\n  \"joint_index\":" << Json(Canonical(args.jointIndex))
           << ",\n  \"joint_prefix_verified\":" << (!args.jointMap.empty()?"true":"false")
           << ",\n  \"immutable_boundary\":" << boundary
           << ",\n  \"parent_index_boundary\":" << parentIndex.ReferenceFeatureCount()
           << ",\n  \"candidate_index_boundary\":" << candidateIndex.ReferenceFeatureCount()
           << ",\n  \"parent_indexed_features\":" << parentIndex.IndexedFeatureCount()
           << ",\n  \"candidate_indexed_features\":" << candidateIndex.IndexedFeatureCount()
           << ",\n  \"parent_feature_count\":" << parent.Size()
           << ",\n  \"candidate_feature_count\":" << candidate.Size()
           << ",\n  \"feature_count\":" << candidate.Size()
           << ",\n  \"new_xyz_count\":0"
           << ",\n  \"reference_evidence\":" << lifecycle.valid_observations
           << (summary.values.count("reference_change_schema_revision") &&
                Value(summary,"reference_change_schema_revision") == "3"
                ? ",\n  \"candidate_features_considered\":"+std::to_string(r.candidate_features_considered)+
                  ",\n  \"candidate_matched_evidence\":"+std::to_string(r.candidate_matched_evidence)+
                  ",\n  \"candidate_weak_miss_evidence\":"+std::to_string(r.candidate_weak_miss_evidence)+
                  ",\n  \"candidate_newly_verified\":"+std::to_string(lr.newly_verified) : std::string())
           << ",\n  \"reference_matched\":" << r.matched_evidence
           << ",\n  \"reference_weak_misses\":" << r.weak_miss_evidence
           << ",\n  \"reference_unknown\":" << r.unknown_rows
           << ",\n  \"reference_suppressed\":" << lr.temporally_suppressed+lr.viewpoint_suppressed
           << ",\n  \"reference_duplicate_evidence\":" << lifecycle.reference_duplicate_evidence
           << ",\n  \"reference_uncertain\":" << lr.became_uncertain
           << ",\n  \"reference_obsolete\":" << lr.became_obsolete
           << ",\n  \"reference_reactivated\":" << lr.reactivated
           << ",\n  \"appearance_features_updated\":" << ar.features_refreshed
           << ",\n  \"appearance_descriptors_added\":" << ar.descriptor_rows_added+ar.descriptor_rows_replaced
           << ",\n  \"appearance_validated_observations\":" << appearance.observations.size()
           << ",\n  \"appearance_accepted_observations\":" << ar.accepted_observations
           << ",\n  \"appearance_geometry_changes\":" << ar.geometry_updates
           << ",\n  \"immutable_geometry_verified\":" << (geometryMatch?"true":"false")
           << ",\n  \"candidate_index_verified\":" << (indexMatch?"true":"false")
           << ",\n  \"index_verified\":" << (indexMatch?"true":"false")
           << ",\n  \"candidate_bytes_match\":" << (bytesMatch?"true":"false")
           << ",\n  \"map_bytes_match\":" << (bytesMatch?"true":"false")
           << ",\n  \"reference_report_bytes_match\":true"
           << ",\n  \"reference_change_failures_to_uncertain\":"
              << UnsignedValue(summary,"reference_change_failures_to_uncertain")
           << ",\n  \"reference_change_failures_to_obsolete\":"
              << UnsignedValue(summary,"reference_change_failures_to_obsolete")
           << ",\n  \"reference_change_successes_to_reactivate\":"
              << UnsignedValue(summary,"reference_change_successes_to_reactivate")
           << ",\n  \"reference_change_minimum_frame_gap\":"
              << UnsignedValue(summary,"reference_change_minimum_frame_gap")
           << ",\n  \"reference_change_viewpoint_angle_deg\":" << AngleValue(summary)
           << ",\n  \"reference_audit_frames\":" << r.input_frames
           << ",\n  \"appearance_audit_frames\":" << appearance.report.input_frames << "\n}\n";
    stream.flush();
    if (!stream.good()) { stream.close(); std::remove(temporary.c_str()); throw std::runtime_error("failed writing replay JSON"); }
    stream.close();
    if (!stream.good() || std::rename(temporary.c_str(),args.output.c_str()) != 0) {
        std::remove(temporary.c_str());
        throw std::runtime_error("failed atomically committing replay JSON");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        Arguments args = ParseArguments(argc,argv);
        const Summary summary = ReadSummary(args.queryLog);
        if (Value(summary,"map_update_type") == "geometry" &&
            Canonical(Value(summary,"maintenance_stage_map")) != Canonical(args.candidateMap))
            throw std::runtime_error("joint maintenance stage does not match query summary");
        if (args.auditReport.empty()) args.auditReport = Value(summary,"reference_change_audit_report");
        RequireDistinct(args);
        VisualFeatureMap parent,candidate;
        VisualCameraModel parentCamera,candidateCamera;
        std::string error;
        if (!VisualFeatureMap::Load(args.parentMap,&parent,&parentCamera,&error) ||
            !VisualFeatureMap::Load(args.candidateMap,&candidate,&candidateCamera,&error))
            throw std::runtime_error(error);
        VisualKeyframeIndex parentIndex,candidateIndex;
        if (!VisualKeyframeIndex::Load(args.parentIndex,&parentIndex,&error) ||
            !VisualKeyframeIndex::Load(args.candidateIndex,&candidateIndex,&error))
            throw std::runtime_error(error);
        const std::size_t boundary = parentIndex.ReferenceFeatureCount();
        bool indexMatch = parentIndex.CompatibleWithFeatureMap(parent) &&
            candidateIndex.CompatibleWithFeatureMap(candidate) &&
            boundary == candidateIndex.ReferenceFeatureCount() &&
            parentIndex.IndexedFeatureCount() <= candidateIndex.IndexedFeatureCount() &&
            boundary <= parent.Size() && boundary <= candidate.Size() &&
            parent.PrefixFingerprint(boundary) == candidate.PrefixFingerprint(boundary);
        if (indexMatch && parentIndex.Records().size() > candidateIndex.Records().size()) indexMatch = false;
        if (indexMatch)
            for (std::size_t i=0; i<parentIndex.Records().size(); ++i)
                if (!SameRecord(parentIndex.Records()[i],candidateIndex.Records()[i])) { indexMatch=false; break; }
        if (!indexMatch) throw std::runtime_error("candidate index does not inherit parent records/boundary");
        const VisualCameraModel camera = ReadCamera(args.settings);
        PostScanReferenceChangeAudit::FrameVector frames;
        if (!PostScanReferenceChangeAudit::LoadFrames(args.frames,&frames,&error)) throw std::runtime_error(error);
        PostScanAppearanceUpdate::FrameVector appearanceFrames;
        appearanceFrames.reserve(frames.size());
        for (const auto& frame : frames) appearanceFrames.push_back(frame.matched_inliers);
        PostScanAppearanceUpdate::Result appearance;
        PostScanAppearanceUpdate::Config appearanceConfig;
        if (!PostScanAppearanceUpdate::Audit(parent,boundary,appearanceFrames,camera,appearanceConfig,&appearance,&error))
            throw std::runtime_error(error);
        PostScanReferenceChangeAudit::Result reference;
        PostScanReferenceChangeAudit::Config referenceConfig;
        const std::size_t revision = summary.values.count("reference_change_schema_revision")
            ? UnsignedValue(summary,"reference_change_schema_revision") : 1;
        if (revision < 1 || revision > 3) throw std::runtime_error("unsupported reference audit schema revision");
        const bool revisedPolicy = revision >= 2;
        const bool candidatePolicy = revision >= 3;
        referenceConfig.allow_descriptor_absence_misses = revisedPolicy;
        referenceConfig.validate_unverified_candidates = candidatePolicy;
        referenceConfig.maximum_viewpoint_angle_deg = AngleValue(summary);
        if (!PostScanReferenceChangeAudit::Audit(parent,boundary,frames,camera,referenceConfig,&reference,&error,
                                                  &parentIndex,&appearance)) throw std::runtime_error(error);
        TemporaryDirectory temporary;
        const std::string reproducedReport = (temporary.path/"reference.csv").string();
        if (!PostScanReferenceChangeAudit::SaveReportAtomic(reproducedReport,reference,&error))
            throw std::runtime_error(error);
        if (!SameBytes(reproducedReport,args.auditReport))
            throw std::runtime_error("saved reference audit report differs from fresh replay");
        FeatureMapBeliefAdapter::Config beliefConfig;
        beliefConfig.robot_id = summary.beliefRobotId;
        beliefConfig.enable_view_based_misses = false;
        FeatureMapBeliefAdapter adapter(beliefConfig);
        const std::string repository = FeatureMapBeliefAdapter::RepositoryPath(args.parentMap);
        if (!adapter.Load(repository,parent,&error)) throw std::runtime_error(error);
        const auto inheritedBelief = adapter.Belief()->Snapshot();
        const bool inheritedRepository = boost::filesystem::exists(repository);
        VisualFeatureMap expected = parent;
        VisualFeatureLifecycleConfig lifecycleConfig;
        lifecycleConfig.allow_verified_revalidation = revisedPolicy;
        lifecycleConfig.allow_unverified_candidate_validation = candidatePolicy;
        lifecycleConfig.minimum_trusted_validation_count = candidatePolicy ? 3 : 2;
        lifecycleConfig.failures_to_uncertain = IntValue(summary,"reference_change_failures_to_uncertain",3);
        lifecycleConfig.failures_to_obsolete = IntValue(summary,"reference_change_failures_to_obsolete",8);
        lifecycleConfig.successes_to_reactivate = IntValue(summary,"reference_change_successes_to_reactivate",2);
        lifecycleConfig.minimum_failure_frame_gap = IntValue(summary,"reference_change_minimum_frame_gap",5);
        lifecycleConfig.require_viewpoint_compatibility = true;
        lifecycleConfig.maximum_viewpoint_angle_deg = referenceConfig.maximum_viewpoint_angle_deg;
        FeatureMapBeliefAdapter::Report lifecycle;
        if (!adapter.UpdateReferenceEvidence(&expected,boundary,reference.evidence,lifecycleConfig,&lifecycle,&error))
            throw std::runtime_error(error);
        VisualFeatureAppearanceUpdateConfig appearanceUpdateConfig;
        VisualFeatureObservationAssociationVector acceptedAssociations;
        FeatureMapBeliefAdapter::Report appearanceMerge;
        if (!appearance.observations.empty() && !adapter.UpdateAppearances(&expected,appearance.observations,appearance.associations,
                                       appearanceUpdateConfig,&acceptedAssociations,&appearanceMerge,&error,
                                       !revisedPolicy || Value(summary,"map_update_type") != "geometry"))
            throw std::runtime_error(error);
        if (appearanceMerge.geometry_updates != 0) throw std::runtime_error("appearance replay changed geometry");
        if (UnsignedValue(summary,"reference_change_evidence") != lifecycle.valid_observations ||
            UnsignedValue(summary,"reference_change_uncertain") != lifecycle.reference_lifecycle.became_uncertain ||
            UnsignedValue(summary,"reference_change_obsolete") != lifecycle.reference_lifecycle.became_obsolete ||
            UnsignedValue(summary,"reference_change_reactivated") != lifecycle.reference_lifecycle.reactivated ||
            UnsignedValue(summary,"appearance_features_updated") != appearanceMerge.appearance_update.features_refreshed ||
            UnsignedValue(summary,"appearance_descriptors_added") != appearanceMerge.appearance_update.descriptor_rows_added+
                appearanceMerge.appearance_update.descriptor_rows_replaced ||
            UnsignedValue(summary,"appearance_validated_observations") != appearance.observations.size())
            throw std::runtime_error("query summary counts differ from fresh independent evidence replay");
        if (candidatePolicy &&
            (UnsignedValue(summary,"candidate_features_considered") != reference.report.candidate_features_considered ||
             UnsignedValue(summary,"candidate_matched_evidence") != reference.report.candidate_matched_evidence ||
             UnsignedValue(summary,"candidate_weak_miss_evidence") != reference.report.candidate_weak_miss_evidence ||
             UnsignedValue(summary,"candidate_newly_verified") != lifecycle.reference_lifecycle.newly_verified))
            throw std::runtime_error("candidate activation counts differ from independent replay");
        VerifyIndex(parent,candidate,parentIndex,candidateIndex,appearance,acceptedAssociations);
        const std::string expectedPath = (temporary.path/"expected.vmap").string();
        if (!expected.SaveAtomic(expectedPath,parentCamera,&error)) throw std::runtime_error(error);
        const bool bytesMatch = SameBytes(expectedPath,args.candidateMap);
        const bool geometryMatch = GeometryUnchanged(parent,candidate,boundary,candidatePolicy) &&
            GeometryUnchanged(parent,expected,boundary,candidatePolicy) &&
            reference.report.geometry_updates == 0 && reference.report.physical_disappearances == 0 &&
            appearanceMerge.geometry_updates == 0 && appearanceMerge.appended_features == 0;
        const bool verified = indexMatch && geometryMatch && bytesMatch &&
            lifecycle.valid_observations > 0 && appearanceMerge.geometry_updates == 0;
        if (!verified) throw std::runtime_error("candidate differs from replay or immutable geometry");
        const std::string reproducedBelief = (temporary.path/"expected_belief").string();
        if (!adapter.Save(reproducedBelief,expected,&error)) throw std::runtime_error(error);
        const std::string candidateRepository = FeatureMapBeliefAdapter::RepositoryPath(args.candidateMap);
        if (!boost::filesystem::is_directory(candidateRepository))
            throw std::runtime_error("candidate belief repository is missing");
        FeatureMapBeliefAdapter candidateAdapter(beliefConfig);
        if (!candidateAdapter.Load(candidateRepository,candidate,&error)) throw std::runtime_error(error);
        VerifyBelief(adapter,candidateAdapter,inheritedBelief,inheritedRepository);
        if (!args.jointMap.empty()) {
            if (Value(summary,"map_update_type") != "geometry" || args.jointIndex.empty())
                throw std::runtime_error("joint verification requires a geometry update and index");
            VisualFeatureMap joint;
            VisualCameraModel jointCamera;
            VisualKeyframeIndex jointIndex;
            if (!VisualFeatureMap::Load(args.jointMap,&joint,&jointCamera,&error) ||
                !VisualKeyframeIndex::Load(args.jointIndex,&jointIndex,&error) ||
                joint.Size() < candidate.Size() || !jointIndex.CompatibleWithFeatureMap(joint) ||
                jointIndex.IndexedFeatureCount() != joint.Size() ||
                jointIndex.ReferenceFeatureCount() != boundary || jointIndex.Size() < parentIndex.Size())
                throw std::runtime_error("joint map/index does not preserve the audited prefix");
            for (std::size_t i=0;i<parentIndex.Size();++i)
                if (!SameRecord(parentIndex.Records()[i],jointIndex.Records()[i]))
                    throw std::runtime_error("joint index changed inherited records");
            VisualFeatureVector prefix(joint.Features().begin(),
                                       joint.Features().begin()+candidate.Size());
            VisualFeatureMap prefixMap;
            const std::string prefixPath = (temporary.path/"joint-prefix.vmap").string();
            if (!prefixMap.SetFeatures(std::move(prefix),&error) ||
                !prefixMap.SaveAtomic(prefixPath,jointCamera,&error) ||
                !SameBytes(prefixPath,args.candidateMap))
                throw std::runtime_error("geometry changed independently maintained feature records");
            FeatureMapBeliefAdapter jointBelief(beliefConfig);
            if (!jointBelief.Load(FeatureMapBeliefAdapter::RepositoryPath(args.jointMap),joint,&error))
                throw std::runtime_error(error);
            const auto stageMeta = adapter.Belief()->GetAllMeta();
            const auto jointMeta = jointBelief.Belief()->GetAllMeta();
            std::map<std::string,std::string> stageWatermarks,jointWatermarks;
            for (const auto& entry : stageMeta)
                if (entry.first.find("reference_evidence_") == 0) stageWatermarks.insert(entry);
            for (const auto& entry : jointMeta)
                if (entry.first.find("reference_evidence_") == 0) jointWatermarks.insert(entry);
            if (stageWatermarks != jointWatermarks)
                throw std::runtime_error("joint belief lost independently replayed evidence watermarks");
        }
        WriteResult(args,summary,parent,candidate,parentIndex,candidateIndex,boundary,
                    reference,lifecycle,appearance,appearanceMerge,geometryMatch,indexMatch,bytesMatch,verified);
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "post_scan_reference_change_replay: " << exception.what() << '\n';
        return kExitInput;
    }
}
