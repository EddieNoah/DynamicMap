#include "FeatureMapBeliefAdapter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <boost/filesystem.hpp>
#include <opencv2/calib3d.hpp>
#include <map>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ORB_SLAM3 {

namespace {

bool Error(std::string* output, const std::string& message) {
    if (output) *output = message;
    return false;
}

int64_t NowUs() {
    using namespace std::chrono;
    return duration_cast<microseconds>(
        system_clock::now().time_since_epoch()).count();
}

bool FileFingerprint(const std::string& path, uint64_t* hash) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return false;
    *hash = 1469598103934665603ull;
    char buffer[8192];
    while (stream) {
        stream.read(buffer, sizeof(buffer));
        for (std::streamsize i = 0; i < stream.gcount(); ++i) {
            *hash ^= static_cast<unsigned char>(buffer[i]);
            *hash *= 1099511628211ull;
        }
    }
    return stream.eof() && !stream.bad();
}

bool CheckRepositoryPayload(const std::string& path) {
    std::ifstream manifest((boost::filesystem::path(path) / "integrity.txt").string());
    if (!manifest) return false;
    for (const char* expected : {"meta.txt", "beliefs.bin", "descriptors.bin"}) {
        std::string name;
        uint64_t recorded = 0, actual = 0;
        if (!(manifest >> name >> recorded) || name != expected ||
            !FileFingerprint((boost::filesystem::path(path) / expected).string(), &actual) ||
            actual != recorded) return false;
    }
    return true;
}

bool ParseSize(const std::string& text, std::size_t* value) {
    if (!value || text.empty()) return false;
    try {
        const unsigned long long parsed = std::stoull(text);
        *value = static_cast<std::size_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseU64(const std::string& text, uint64_t* value) {
    if (!value || text.empty()) return false;
    try {
        *value = static_cast<uint64_t>(std::stoull(text));
        return true;
    } catch (...) {
        return false;
    }
}

struct HitAccumulator {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3d position_sum = Eigen::Vector3d::Zero();
    std::size_t position_count = 0;
    cv::Mat descriptor;
    std::set<int> frame_indices;
    std::set<uint64_t> source_frames;
    std::vector<std::size_t> observation_indices;
};

int SeparatedObservationCount(
    const VisualFeatureObservationVector& observations,
    const std::vector<std::size_t>& indices,
    const FeatureMapBeliefAdapter::Config& config) {
    auto ordered = indices;
    std::sort(ordered.begin(), ordered.end(), [&](std::size_t first,
                                                std::size_t second) {
        return std::tie(observations[first].timestamp,
                        observations[first].frame_index) <
               std::tie(observations[second].timestamp,
                        observations[second].frame_index);
    });
    const VisualFeatureObservation* previous = nullptr;
    std::set<std::pair<uint32_t, int>> used;
    int count = 0;
    for (const std::size_t index : ordered) {
        const auto& observation = observations[index];
        const auto identity = std::make_pair(observation.source_id,
                                             observation.frame_index);
        if (used.count(identity)) continue;
        if (previous) {
            const bool moved = observation.has_camera_center &&
                previous->has_camera_center &&
                observation.camera_center.allFinite() &&
                previous->camera_center.allFinite() &&
                (observation.camera_center - previous->camera_center).norm() >=
                    std::max(1.e-4f, config.minimum_evidence_baseline_m);
            const bool elapsed = observation.timestamp - previous->timestamp >=
                std::max(1.e-3, config.minimum_evidence_time_gap_s);
            if (!moved && !elapsed) continue;
        }
        used.insert(identity);
        previous = &observation;
        if (++count >= std::max(1, config.maximum_evidence_views)) break;
    }
    return std::max(1, count);
}

}  // namespace

FeatureMapBeliefAdapter::FeatureMapBeliefAdapter()
    : FeatureMapBeliefAdapter(Config()) {}

FeatureMapBeliefAdapter::FeatureMapBeliefAdapter(const Config& config)
    : mConfig(config),
      mBelief(new BeliefMap(std::max(1.0e-4f, config.voxel_size))) {}

std::string FeatureMapBeliefAdapter::RepositoryPath(
    const std::string& feature_map_path) {
    if (feature_map_path.empty()) return std::string();
    boost::filesystem::path path(feature_map_path);
    if (path.extension() == ".vmap") {
        return (path.parent_path() /
                (path.stem().string() + "_belief_repo")).string();
    }
    return feature_map_path + "_belief_repo";
}

VoxelKey FeatureMapBeliefAdapter::ToVoxel(const Eigen::Vector3f& point,
                                          float voxel_size) {
    const float size = std::max(1.0e-4f, voxel_size);
    return VoxelKey{
        static_cast<int>(std::floor(point.x() / size)),
        static_cast<int>(std::floor(point.y() / size)),
        static_cast<int>(std::floor(point.z() / size))};
}

bool FeatureMapBeliefAdapter::IsUsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

bool FeatureMapBeliefAdapter::MakeView(
    const VisualCameraModel& camera, const Eigen::Matrix4f& camera_from_map,
    const std::vector<cv::KeyPoint>& keypoints, const cv::Mat& descriptors,
    ObservationDelta::KeyFrameView* output) {
    if (!output || !camera_from_map.allFinite() || camera.width <= 0 || camera.height <= 0 ||
        !std::isfinite(camera.fx) || !std::isfinite(camera.fy) || camera.fx <= 0 || camera.fy <= 0 ||
        descriptors.type() != CV_8U || descriptors.cols != 32 ||
        descriptors.rows != static_cast<int>(keypoints.size()) || keypoints.empty()) return false;
    std::vector<cv::Point2f> raw, undistorted;
    for (const auto& keypoint : keypoints) raw.push_back(keypoint.pt);
    const cv::Mat K = (cv::Mat_<double>(3,3) << camera.fx, 0, camera.cx,
                      0, camera.fy, camera.cy, 0, 0, 1);
    if (camera.distortion.empty()) undistorted = raw;
    else cv::undistortPoints(raw, undistorted, K, cv::Mat(camera.distortion), cv::noArray(), K);
    ObservationDelta::KeyFrameView view;
    view.T_global_to_camera = camera_from_map;
    view.position_in_global = -camera_from_map.block<3,3>(0,0).transpose() *
                               camera_from_map.block<3,1>(0,3);
    view.fx = camera.fx; view.fy = camera.fy; view.cx = camera.cx; view.cy = camera.cy;
    view.max_x = camera.width; view.max_y = camera.height;
    view.max_depth = 8.f;
    view.has_pinhole_bounds = true;
    view.feature_grid_cols = 64; view.feature_grid_rows = 48;
    view.feature_grid_width_inv = 64.f / camera.width;
    view.feature_grid_height_inv = 48.f / camera.height;
    view.feature_grid.resize(64 * 48);
    for (std::size_t i = 0; i < undistorted.size(); ++i) {
        const auto& p = undistorted[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 ||
            p.x >= view.max_x || p.y >= view.max_y) continue;
        ObservationDelta::KeyFrameView::Feature f;
        f.x = p.x; f.y = p.y; f.descriptor = descriptors.row(static_cast<int>(i)).clone();
        const int cell = static_cast<int>(p.y * view.feature_grid_height_inv) * 64 +
                         static_cast<int>(p.x * view.feature_grid_width_inv);
        view.feature_grid[cell].push_back(view.features.size());
        view.features.push_back(std::move(f));
    }
    if (view.features.empty()) return false;
    *output = std::move(view);
    return true;
}

bool FeatureMapBeliefAdapter::EnsureMapCompatibility(
    const VisualFeatureMap& feature_map,
    std::string* error) const {
    if (!mBelief) return Error(error, "belief sidecar is not initialized");
    if (!mReferenceKnown) return true;
    if (feature_map.Size() < mReferenceFeatureCount) {
        return Error(error, "feature map is shorter than the sidecar prefix");
    }
    const uint64_t fingerprint = feature_map.PrefixFingerprint(
        mReferenceFeatureCount);
    if (fingerprint != mReferenceFingerprint) {
        std::ostringstream message;
        message << "feature-map prefix fingerprint mismatch: expected "
                << mReferenceFingerprint << " got " << fingerprint;
        return Error(error, message.str());
    }
    return true;
}

bool FeatureMapBeliefAdapter::SeedFromFeatureMap(
    const VisualFeatureMap& feature_map,
    std::string* error) {
    if (!mBelief) return Error(error, "belief sidecar is not initialized");
    if (feature_map.Empty()) {
        return Error(error, "cannot seed a belief sidecar from an empty map");
    }

    std::unordered_map<VoxelKey, std::tuple<Eigen::Vector3f, cv::Mat>, VoxelKeyHash> seeds;
    for (const VisualFeature& feature : feature_map.Features()) {
        if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
            !feature.position.allFinite() ||
            !IsUsableDescriptor(feature.descriptor)) {
            continue;
        }
        const VoxelKey key = ToVoxel(feature.position, mConfig.voxel_size);
        auto it = seeds.find(key);
        if (it == seeds.end()) {
            seeds.emplace(key, std::make_tuple(feature.position,
                                               feature.descriptor.clone()));
        }
    }
    if (seeds.empty()) {
        return Error(error, "feature map has no usable geometry/descriptors");
    }

    std::vector<std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>> values;
    values.reserve(seeds.size());
    for (auto& item : seeds) {
        values.emplace_back(item.first, std::get<0>(item.second),
                            std::get<1>(item.second));
    }
    mBelief->SeedVoxels(values);
    mBelief->SetMeta("adapter.version", "1");
    mBelief->SetMeta("adapter.voxel_size", std::to_string(mConfig.voxel_size));
    mReferenceFeatureCount = feature_map.Size();
    mReferenceFingerprint = feature_map.PrefixFingerprint(
        mReferenceFeatureCount);
    mReferenceKnown = true;
    if (error) error->clear();
    return true;
}

bool FeatureMapBeliefAdapter::Load(const std::string& repository_path,
                                    const VisualFeatureMap& feature_map,
                                    std::string* error) {
    mBelief.reset(new BeliefMap(std::max(1.0e-4f, mConfig.voxel_size)));
    mReferenceKnown = false;
    const bool hasRepository =
        !repository_path.empty() &&
        boost::filesystem::exists(boost::filesystem::path(repository_path) /
                                "meta.txt");
    if (!hasRepository) {
        if (!repository_path.empty() && boost::filesystem::exists(repository_path)) {
            return Error(error, "existing belief repository has no metadata: " + repository_path);
        }
        // The first route is allowed to establish the sidecar in memory. The
        // caller decides when and how the staged repository is committed.
        if (!SeedFromFeatureMap(feature_map, error)) return false;
        if (error) error->clear();
        return true;
    }

    for (const char* name : {"beliefs.bin", "descriptors.bin"}) {
        if (!boost::filesystem::is_regular_file(boost::filesystem::path(repository_path) / name))
            return Error(error, "belief repository is incomplete: " + repository_path);
    }
    if (!CheckRepositoryPayload(repository_path))
        return Error(error, "belief repository integrity verification failed: " + repository_path);

    if (!mBelief->Load(repository_path)) {
        return Error(error, "failed to load belief repository: " +
                            repository_path);
    }
    const std::string voxelText = mBelief->GetMeta("adapter.voxel_size", "");
    if (mBelief->GetMeta("adapter.version", "") != "1" || voxelText.empty())
        return Error(error, "unbound or unsupported belief repository");
    if (!voxelText.empty()) {
        try {
            const float stored = std::stof(voxelText);
            if (!std::isfinite(stored) || std::abs(stored - mConfig.voxel_size) > 1.0e-5f) {
                return Error(error, "belief repository voxel size mismatch");
            }
        } catch (...) {
            return Error(error, "invalid adapter.voxel_size metadata");
        }
    }
    const std::string countText =
        mBelief->GetMeta("adapter.feature_map_count", "");
    const std::string fingerprintText =
        mBelief->GetMeta("adapter.feature_map_fingerprint", "");
    if (countText.empty() || fingerprintText.empty()) {
        return Error(error, "belief repository lacks feature-map identity metadata");
    }
    if (!ParseSize(countText, &mReferenceFeatureCount) ||
        !ParseU64(fingerprintText, &mReferenceFingerprint)) {
        return Error(error, "invalid feature-map fingerprint metadata");
    }
    mReferenceKnown = true;
    if (!EnsureMapCompatibility(feature_map, error) ||
        feature_map.Size() != mReferenceFeatureCount) {
        mReferenceKnown = false;
        return Error(error, "belief repository does not match the feature-map generation");
    }
    if (error) error->clear();
    return true;
}

bool FeatureMapBeliefAdapter::Save(const std::string& repository_path,
                                    const VisualFeatureMap& feature_map,
                                    std::string* error) {
    if (repository_path.empty()) return Error(error, "empty belief repository path");
    if (!mBelief) return Error(error, "belief sidecar is not initialized");
    if (!EnsureMapCompatibility(feature_map, error)) return false;

    mBelief->SetMeta("adapter.version", "1");
    mBelief->SetMeta("adapter.voxel_size", std::to_string(mConfig.voxel_size));
    mBelief->SetMeta("adapter.feature_map_count",
                     std::to_string(feature_map.Size()));
    mBelief->SetMeta("adapter.feature_map_fingerprint",
                     std::to_string(feature_map.PrefixFingerprint(
                         feature_map.Size())));
    mReferenceFeatureCount = feature_map.Size();
    mReferenceFingerprint = feature_map.PrefixFingerprint(
        feature_map.Size());
    mReferenceKnown = true;

    BeliefMapMerger merger(mBelief.get(), BeliefMapMerger::Config());
    merger.LoadAssignments(*mBelief);
    merger.SaveAssignments(*mBelief);
    if (!mBelief->Save(repository_path)) {
        return Error(error, "failed to save belief repository: " +
                            repository_path);
    }
    std::ofstream manifest((boost::filesystem::path(repository_path) / "integrity.txt").string());
    for (const char* name : {"meta.txt", "beliefs.bin", "descriptors.bin"}) {
        uint64_t hash = 0;
        if (!FileFingerprint((boost::filesystem::path(repository_path) / name).string(), &hash))
            return Error(error, "cannot fingerprint staged belief repository");
        manifest << name << " " << hash << "\n";
    }
    manifest.close();
    if (!manifest || !CheckRepositoryPayload(repository_path))
        return Error(error, "cannot verify staged belief repository");
    if (error) error->clear();
    return true;
}

bool FeatureMapBeliefAdapter::UpdateAppearances(
    VisualFeatureMap* feature_map,
    const VisualFeatureObservationVector& observations,
    const VisualFeatureObservationAssociationVector& associations,
    const VisualFeatureAppearanceUpdateConfig& update_config,
    VisualFeatureObservationAssociationVector* accepted_associations,
    Report* report, std::string* error, bool update_belief) {
    Report localReport;
    Report& result = report ? *report : localReport;
    result = Report();
    result.appearance_only = true;
    result.input_observations = observations.size();
    if (accepted_associations)
        accepted_associations->assign(observations.size(), kInvalidVisualFeatureIndex);
    if (!feature_map || observations.size() != associations.size())
        return Error(error, "invalid appearance feature-map/association inputs");
    if (!mReferenceKnown) {
        if (!SeedFromFeatureMap(*feature_map, error)) return false;
        result.repository_seeded = true;
    }
    if (!EnsureMapCompatibility(*feature_map, error)) return false;

    VisualFeatureObservationVector eligible;
    VisualFeatureObservationAssociationVector eligibleIds;
    std::vector<std::size_t> inputIndices;
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const std::size_t id = associations[i];
        if (id >= feature_map->Size()) { ++result.skipped_untrusted; continue; }
        const VisualFeature& feature = feature_map->Features()[id];
        BeliefVoxel voxel;
        if (!mBelief->GetVoxel(ToVoxel(feature.position, mConfig.voxel_size), voxel) ||
            !voxel.committed || voxel.tombstoned) {
            ++result.skipped_untrusted;
            continue;
        }
        eligible.push_back(observations[i]);
        eligibleIds.push_back(id);
        inputIndices.push_back(i);
    }
    VisualFeatureObservationAssociationVector acceptedIds;
    if (!feature_map->UpdateConfirmedAppearances(
            eligible, eligibleIds, update_config, &result.appearance_update,
            error, &acceptedIds)) return false;

    std::unordered_map<VoxelKey, ObservationDelta::Hit, VoxelKeyHash> hits;
    std::unordered_map<VoxelKey, std::set<uint64_t>, VoxelKeyHash> frames;
    for (std::size_t i = 0; i < eligible.size(); ++i) {
        if (acceptedIds[i] == kInvalidVisualFeatureIndex) continue;
        const auto& observation = eligible[i];
        const auto& feature = feature_map->Features()[acceptedIds[i]];
        const VoxelKey key = ToVoxel(feature.position, mConfig.voxel_size);
        BeliefVoxel voxel;
        if (!mBelief->GetVoxel(key, voxel) || !voxel.committed || voxel.tombstoned) continue;
        ObservationDelta::Hit& hit = hits[key];
        if (hit.descriptor.empty()) {
            hit.key = key;
            hit.centroid = voxel.centroid;
            hit.descriptor = observation.descriptor.reshape(1, 1).clone();
            hit.n_points = 1;
            hit.appearance_only = true;
        }
        frames[key].insert((static_cast<uint64_t>(observation.source_id) << 32) |
                          static_cast<uint32_t>(observation.frame_index));
        if (accepted_associations) (*accepted_associations)[inputIndices[i]] = acceptedIds[i];
        ++result.valid_observations;
    }
    ObservationDelta delta;
    delta.robot_id = mConfig.robot_id;
    delta.ts_us = NowUs();
    delta.voxel_size = mConfig.voxel_size;
    delta.observable_radius = 0.0f;
    for (auto& entry : hits) {
        entry.second.n_views = static_cast<int32_t>(frames[entry.first].size());
        delta.hits.push_back(std::move(entry.second));
    }
    result.hit_voxels = update_belief ? delta.hits.size() : 0;
    if (update_belief && !delta.hits.empty()) {
        BeliefMapMerger::Config config;
        config.L_HIT = mConfig.hit_log_odds;
        config.L_CLAMP = mConfig.log_odds_clamp;
        config.decayAlpha = 1.0f;
        config.enableProjectionProbe = false;
        config.enableViewBasedMisses = false;
        config.enableRayFreeSpace = false;
        config.enableProjectedDepthFreeSpace = false;
        config.enableCoherentFreeSpace = false;
        config.enableNeighborhoodCarving = false;
        config.enableTombstoneRecovery = false;
        BeliefMapMerger merger(mBelief.get(), config);
        merger.LoadAssignments(*mBelief);
        result.merge = merger.Merge(delta);
        merger.SaveAssignments(*mBelief);
    }
    // Identity-bound descriptor bank updates are the sole map mutation.
    // Fingerprinting continues to protect the canonical descriptor and XYZ.
    mReferenceFeatureCount = feature_map->Size();
    mReferenceFingerprint = feature_map->PrefixFingerprint(mReferenceFeatureCount);
    result.feature_update.input_observations = observations.size();
    result.feature_update.valid_observations = result.valid_observations;
    result.feature_update.matched_existing_features = result.valid_observations;
    if (error) error->clear();
    return true;
}

bool FeatureMapBeliefAdapter::UpdateReferenceEvidence(
    VisualFeatureMap* feature_map, std::size_t trusted_reference_boundary,
    const VisualFeatureLifecycleEvidenceVector& evidence,
    const VisualFeatureLifecycleConfig& config, Report* report,
    std::string* error) {
    Report localReport;
    Report& result = report ? *report : localReport;
    result = Report();
    result.input_observations = evidence.size();
    if (!feature_map || !mReferenceKnown || !mBelief ||
        trusted_reference_boundary == 0 ||
        trusted_reference_boundary > feature_map->Size())
        return Error(error, "invalid reference-evidence update target");
    if (!EnsureMapCompatibility(*feature_map, error)) return false;

    if (!std::isfinite(config.maximum_viewpoint_angle_deg) ||
        config.maximum_viewpoint_angle_deg < 0.0f)
        return Error(error, "invalid reference lifecycle viewpoint threshold");
    VisualFeatureLifecycleConfig conservative = config;
    conservative.require_viewpoint_compatibility = true;
    conservative.allow_obsolete_reactivation = true;
    conservative.minimum_failure_frame_gap = std::max(5, config.minimum_failure_frame_gap);
    conservative.failures_to_uncertain = std::max(3, config.failures_to_uncertain);
    conservative.failures_to_obsolete = std::max(8, config.failures_to_obsolete);
    conservative.successes_to_reactivate = std::max(2, config.successes_to_reactivate);
    conservative.maximum_viewpoint_angle_deg = std::min(60.0f, config.maximum_viewpoint_angle_deg);
    if (config.allow_unverified_candidate_validation)
        conservative.minimum_trusted_validation_count = std::max(3, config.minimum_trusted_validation_count);

    using Identity = std::tuple<uint32_t, int, std::size_t>;
    std::map<Identity, VisualFeatureLifecycleEvidence> unique;
    for (const auto& item : evidence) {
        if (item.feature_index >= feature_map->Size() || item.frame_index < 0 ||
            !std::isfinite(item.timestamp) || item.timestamp < 0.0 ||
            !std::isfinite(item.reprojection_error_px) ||
            (item.reprojection_error_px < 0.0f && item.reprojection_error_px != -1.0f) ||
            !std::isfinite(item.position_error_m) ||
            (item.position_error_m < 0.0f && item.position_error_m != -1.0f) ||
            (item.reference_viewpoint_known &&
             (!std::isfinite(item.minimum_viewpoint_angle_deg) ||
              item.minimum_viewpoint_angle_deg < 0.0f ||
              item.minimum_viewpoint_angle_deg > 180.0f)) ||
            !item.predicted_visible ||
            (item.trusted_map_validation && (!config.allow_unverified_candidate_validation ||
                !item.matched || item.feature_index < trusted_reference_boundary)) ||
            (item.feature_index >= trusted_reference_boundary &&
             !feature_map->Features()[item.feature_index].globally_verified &&
             (!config.allow_unverified_candidate_validation ||
              !item.matched || !item.trusted_map_validation)) ||
            feature_map->Features()[item.feature_index].lifecycle ==
                VisualFeatureLifecycleState::REPLACED ||
            (item.matched && (!std::isfinite(item.reprojection_error_px) ||
                             item.reprojection_error_px < 0.0f ||
                             item.reprojection_error_px > 3.0f)) ||
            (!item.matched && (!item.reference_viewpoint_known ||
                              !std::isfinite(item.minimum_viewpoint_angle_deg) ||
                              item.minimum_viewpoint_angle_deg < 0.0f ||
                              item.minimum_viewpoint_angle_deg >
                                  conservative.maximum_viewpoint_angle_deg)))
            return Error(error, "untrusted reference lifecycle evidence");
        const Identity identity(item.source_id, item.frame_index, item.feature_index);
        const auto inserted = unique.emplace(identity, item);
        if (!inserted.second) {
            const auto& previous = inserted.first->second;
            if (previous.matched != item.matched ||
                previous.timestamp != item.timestamp ||
                previous.reprojection_error_px != item.reprojection_error_px ||
                previous.position_error_m != item.position_error_m ||
                previous.trusted_map_validation != item.trusted_map_validation ||
                previous.reference_viewpoint_known != item.reference_viewpoint_known ||
                previous.minimum_viewpoint_angle_deg != item.minimum_viewpoint_angle_deg)
                return Error(error, "conflicting reference lifecycle identity");
            ++result.reference_duplicate_evidence;
        }
    }

    // Persist a per-source/feature watermark so reopening the same archive
    // cannot manufacture another independent observation in a fresh process.
    std::map<std::string, std::pair<int, double>> watermarks;
    VisualFeatureLifecycleEvidenceVector accepted;
    for (const auto& row : unique) {
        const auto& item = row.second;
        const std::string key = "reference_evidence_" +
            std::to_string(item.source_id) + "_" + std::to_string(item.feature_index);
        auto found = watermarks.find(key);
        if (found == watermarks.end()) {
            int frame = -1;
            double timestamp = -1.0;
            if (mBelief->HasMeta(key)) {
                std::istringstream saved(mBelief->GetMeta(key));
                char extra = 0;
                if (!(saved >> frame >> timestamp) || (saved >> extra) ||
                    frame < 0 || !std::isfinite(timestamp) || timestamp < 0.0)
                    return Error(error, "invalid persisted reference evidence watermark");
            }
            found = watermarks.emplace(key, std::make_pair(frame, timestamp)).first;
        }
        if ((found->second.first >= 0 &&
             item.frame_index - found->second.first < conservative.minimum_failure_frame_gap) ||
            item.timestamp <= found->second.second) {
            ++result.reference_duplicate_evidence;
            continue;
        }
        auto acceptedItem = item;
        // Leave-landmark-out reference evidence can mature an already trusted
        // suffix without using that landmark to establish its own pose.
        acceptedItem.trusted_map_validation = item.trusted_map_validation ||
            (config.allow_verified_revalidation && acceptedItem.matched &&
            acceptedItem.feature_index >= trusted_reference_boundary &&
            feature_map->Features()[acceptedItem.feature_index].globally_verified);
        accepted.push_back(acceptedItem);
        found->second = {item.frame_index, item.timestamp};
    }
    VisualFeatureMap staged = *feature_map;
    if (!staged.ApplyLifecycleEvidence(accepted, conservative,
                                      &result.reference_lifecycle, error)) return false;
    *feature_map = std::move(staged);
    for (const auto& watermark : watermarks) {
        if (watermark.second.first < 0) continue;
        std::ostringstream value;
        value.precision(17);
        value << watermark.second.first << ' ' << watermark.second.second;
        mBelief->SetMeta(watermark.first, value.str());
    }
    result.valid_observations = accepted.size();
    mReferenceFeatureCount = feature_map->Size();
    mReferenceFingerprint = feature_map->PrefixFingerprint(mReferenceFeatureCount);
    if (error) error->clear();
    return true;
}

bool FeatureMapBeliefAdapter::Update(
    VisualFeatureMap* feature_map,
    const VisualFeatureObservationVector& observations,
    const VisualFeatureMapUpdateConfig& update_config,
    VisualFeatureObservationAssociationVector* associations,
    Report* report,
    std::string* error,
    const std::vector<ObservationDelta::KeyFrameView>& views) {
    Report localReport;
    Report& result = report ? *report : localReport;
    result = Report();
    result.input_observations = observations.size();
    if (associations) {
        associations->assign(observations.size(),
                             kInvalidVisualFeatureIndex);
    }
    if (!feature_map) return Error(error, "null feature map");
    for (const auto& observation : observations) {
        if (observation.observation_origin == static_cast<uint8_t>(
                VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE))
            return Error(error, "appearance evidence requires UpdateAppearances");
    }
    if (!mBelief) {
        mBelief.reset(new BeliefMap(std::max(1.0e-4f, mConfig.voxel_size)));
    }
    if (!mReferenceKnown) {
        if (feature_map->Empty()) {
            return Error(error, "cannot initialize adapter from an empty map");
        }
        // A caller that skipped Load still gets safe first-run behavior.
        if (!SeedFromFeatureMap(*feature_map, error)) return false;
        result.repository_seeded = true;
    }
    if (!EnsureMapCompatibility(*feature_map, error)) return false;

    // The audited compatibility path contributes once per route. Whole-scan
    // fusion instead counts separated real KF observations, with a bounded
    // number of evidence items per voxel.
    std::unordered_map<VoxelKey, HitAccumulator, VoxelKeyHash> buckets;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const VisualFeatureObservation& observation = observations[index];
        if (observation.frame_index < 0 || !std::isfinite(observation.timestamp) ||
            !observation.position.allFinite() ||
            !IsUsableDescriptor(observation.descriptor)) {
            ++result.skipped_untrusted;
            continue;
        }
        ++result.valid_observations;
        HitAccumulator& bucket = buckets[ToVoxel(
            observation.position, mConfig.voxel_size)];
        bucket.position_sum += observation.position.cast<double>();
        ++bucket.position_count;
        bucket.observation_indices.push_back(index);
        if (bucket.descriptor.empty()) {
            bucket.descriptor = observation.descriptor.reshape(1, 1).clone();
        }
        if (observation.frame_index >= 0) {
            bucket.frame_indices.insert(observation.frame_index);
        }
    }

    ObservationDelta delta;
    delta.robot_id = mConfig.robot_id;
    delta.ts_us = NowUs();
    delta.voxel_size = mConfig.voxel_size;
    delta.observable_radius = 0.0f;
    delta.keyframe_views = views;
    for (const auto& view : views) delta.kf_positions_in_global.push_back(view.position_in_global);
    delta.hits.reserve(buckets.size());
    for (auto& item : buckets) {
        HitAccumulator& bucket = item.second;
        ObservationDelta::Hit hit;
        hit.key = item.first;
        hit.centroid = (bucket.position_sum /
                        static_cast<double>(std::max<std::size_t>(
                            1, bucket.position_count))).cast<float>();
        hit.descriptor = bucket.descriptor;
        hit.n_points = 1;  // one Bayesian evidence item per route/voxel
        hit.n_views = static_cast<int32_t>(std::max<std::size_t>(
            1, bucket.frame_indices.size() + bucket.source_frames.size()));
        if (mConfig.simple_whole_scan_fusion) {
            hit.n_views = SeparatedObservationCount(
                observations, bucket.observation_indices, mConfig);
            std::set<std::pair<uint32_t, uint64_t>> tracks;
            for (const auto index : bucket.observation_indices) {
                const auto& observation = observations[index];
                tracks.emplace(observation.source_id,
                    observation.track_id == kInvalidVisualTrackId
                        ? static_cast<uint64_t>(index) : observation.track_id);
            }
            hit.n_points = static_cast<int32_t>(tracks.size());
        }
        hit.source_mask = EvidenceSparseMapPoint;
        delta.hits.push_back(std::move(hit));
    }
    result.hit_voxels = delta.hits.size();

    std::unordered_set<VoxelKey, VoxelKeyHash> committedBefore;
    for (const BeliefVoxel& voxel : mBelief->Snapshot()) {
        if (voxel.committed && !voxel.tombstoned) {
            committedBefore.insert(voxel.key);
        }
    }

    BeliefMapMerger::Config mergerConfig;
    mergerConfig.simpleWholeScanFusion = mConfig.simple_whole_scan_fusion;
    mergerConfig.maximumEvidenceViews = mConfig.maximum_evidence_views;
    mergerConfig.minimumEvidenceBaselineM = mConfig.minimum_evidence_baseline_m;
    mergerConfig.minimumEvidenceTimeGapS = mConfig.minimum_evidence_time_gap_s;
    mergerConfig.sparseVisibilityDepthToleranceM =
        mConfig.sparse_visibility_depth_tolerance_m;
    mergerConfig.commitThresh = mConfig.commit_threshold;
    mergerConfig.forgetThresh = mConfig.forget_threshold;
    mergerConfig.L_HIT = mConfig.hit_log_odds;
    mergerConfig.L_CLAMP = mConfig.log_odds_clamp;
    mergerConfig.minContributors = std::max(1, mConfig.min_contributors);
    mergerConfig.minCandidatePositive =
        std::max(1, mConfig.min_candidate_positive);
    mergerConfig.minCandidateViews = std::max(1, mConfig.min_candidate_views);
    mergerConfig.minCandidateWeight = std::max(0.0f,
                                                mConfig.min_candidate_weight);
    mergerConfig.minCandidateClusterSize =
        std::max(1, mConfig.min_candidate_cluster_size);
    mergerConfig.enableViewBasedMisses = mConfig.enable_view_based_misses;
    // No sparse monocular delta contains a measured depth ray.  Even when a
    // caller asks for visual misses, never enable ray-free deletion paths.
    mergerConfig.enableRayFreeSpace = false;
    mergerConfig.enableProjectedDepthFreeSpace = false;
    mergerConfig.enableCoherentFreeSpace = false;
    mergerConfig.enableNeighborhoodCarving = false;
    mergerConfig.enableSoftDelete = mConfig.retain_demoted;
    BeliefMapMerger merger(mBelief.get(), mergerConfig);
    merger.LoadAssignments(*mBelief);
    result.merge = merger.Merge(delta);
    merger.SaveAssignments(*mBelief);

    result.promoted_voxels = result.merge.commit.promoted.size();
    result.demoted_voxels = result.merge.commit.demoted.size();
    result.restored_voxels = result.merge.commit.restored.size();
    result.pending_voxels = result.merge.commit.pending.size();

    // Retire before associating new tracks. Otherwise a vanished old feature
    // can consume a nearby promoted track and then be retired afterward,
    // leaving the new occupied voxel without a usable landmark.
    if (mConfig.simple_whole_scan_fusion) {
        std::unordered_set<VoxelKey, VoxelKeyHash> removed;
        for (const auto& entry : result.merge.commit.demoted)
            removed.insert(entry.key);
        for (std::size_t index = 0; index < feature_map->Size(); ++index) {
            const auto& feature = feature_map->Features()[index];
            if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
                feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
                !removed.count(ToVoxel(feature.position, mConfig.voxel_size))) continue;
            if (!feature_map->MarkFeatureObsolete(index, error)) return false;
            ++result.obsolete_features;
        }
    }

    std::unordered_set<VoxelKey, VoxelKeyHash> acceptedKeys = committedBefore;
    for (const BeliefMap::VoxelEntry& entry : result.merge.commit.promoted) {
        acceptedKeys.insert(entry.key);
    }
    for (const BeliefMap::VoxelEntry& entry : result.merge.commit.restored) {
        acceptedKeys.insert(entry.key);
    }
    if (mConfig.simple_whole_scan_fusion) {
        acceptedKeys.clear();
        for (const auto& voxel : mBelief->Snapshot())
            if (voxel.committed && !voxel.tombstoned)
                acceptedKeys.insert(voxel.key);
    }

    VisualFeatureObservationVector accepted;
    std::vector<std::size_t> acceptedInputIndices;
    accepted.reserve(observations.size());
    acceptedInputIndices.reserve(observations.size());
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const VisualFeatureObservation& observation = observations[index];
        if (observation.frame_index < 0 || !std::isfinite(observation.timestamp) ||
            !observation.position.allFinite() ||
            !IsUsableDescriptor(observation.descriptor)) continue;
        if (acceptedKeys.find(ToVoxel(observation.position,
                                     mConfig.voxel_size)) ==
            acceptedKeys.end()) {
            continue;
        }
        accepted.push_back(observation);
        acceptedInputIndices.push_back(index);
    }

    VisualFeatureObservationAssociationVector localAssociations;
    const std::size_t featureCountBefore = feature_map->Size();
    if (mConfig.simple_whole_scan_fusion) {
        std::unordered_set<VoxelKey, VoxelKeyHash> restoredKeys;
        for (const auto& entry : result.merge.commit.restored)
            restoredKeys.insert(entry.key);
        std::vector<std::size_t> restorable;
        for (std::size_t index = 0; index < feature_map->Size(); ++index) {
            const auto key = ToVoxel(feature_map->Features()[index].position,
                                     mConfig.voxel_size);
            if (restoredKeys.count(key) || acceptedKeys.count(key))
                restorable.push_back(index);
        }
        if (!feature_map->MergeCommittedLandmarks(accepted, update_config,
                &result.feature_update, error, &localAssociations, restorable))
            return false;
    } else {
        if (!feature_map->AppendConfirmedObservations(accepted, update_config,
                &result.feature_update, error, &localAssociations)) return false;
    }
    if (associations) {
        for (std::size_t index = 0; index < accepted.size(); ++index) {
            if (index >= localAssociations.size() ||
                acceptedInputIndices[index] >= associations->size()) {
                continue;
            }
            (*associations)[acceptedInputIndices[index]] =
                localAssociations[index];
        }
    }
    result.appended_features = feature_map->Size() - featureCountBefore;

    if (!mConfig.simple_whole_scan_fusion) result.obsolete_features = 0;
    std::unordered_set<VoxelKey, VoxelKeyHash> demotedKeys;
    for (const auto& entry : result.merge.commit.demoted) demotedKeys.insert(entry.key);
    for (std::size_t index = 0; index < feature_map->Size(); ++index) {
        if (!mConfig.simple_whole_scan_fusion &&
            update_config.preserve_existing_records && index < featureCountBefore) continue;
        const auto& feature = feature_map->Features()[index];
        if (feature.lifecycle != VisualFeatureLifecycleState::OBSOLETE &&
            feature.lifecycle != VisualFeatureLifecycleState::REPLACED &&
            demotedKeys.count(ToVoxel(feature.position, mConfig.voxel_size))) {
            if (!feature_map->MarkFeatureObsolete(index, error)) return false;
            ++result.obsolete_features;
        }
    }
    // AppendConfirmedObservations can refine existing landmark geometry.
    // Advance identity only after this authorized in-memory update succeeds;
    // Save must still reject unrelated mutations made by a caller afterward.
    mReferenceFeatureCount = feature_map->Size();
    mReferenceFingerprint = feature_map->PrefixFingerprint(mReferenceFeatureCount);
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
