#include "PostScanReferenceChangeAudit.h"

#include <Eigen/Eigenvalues>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

namespace ORB_SLAM3 {
namespace {

using Audit = PostScanReferenceChangeAudit;
using FrameIdentity = std::pair<uint32_t, int>;
using TargetIdentity = std::tuple<uint32_t, int, std::size_t>;
using Support = std::map<std::size_t, const PostScanAppearanceUpdate::Match*>;
constexpr float kRadiansToDegrees = 57.29577951308232f;
constexpr std::size_t kNoPose = std::numeric_limits<std::size_t>::max();

bool Fail(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

bool Usable(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
        descriptor.total() == 32;
}

int Distance(const cv::Mat& left, const cv::Mat& right) {
    if (!Usable(left) || !Usable(right)) return 257;
    return static_cast<int>(cv::norm(left.reshape(1, 1), right.reshape(1, 1),
                                     cv::NORM_HAMMING));
}

int BankDistance(const VisualFeature& feature, const cv::Mat& descriptor) {
    int distance = Distance(feature.descriptor, descriptor);
    for (const cv::Mat& row : feature.descriptors)
        distance = std::min(distance, Distance(row, descriptor));
    return distance;
}

bool TargetAlias(const VisualFeature& target, const VisualFeature& candidate,
                 const Audit::Config& config) {
    if ((target.position - candidate.position).norm() > 1.0e-4f) return false;
    if (BankDistance(target,candidate.descriptor) <= config.pose.maximum_descriptor_distance) return true;
    for (const cv::Mat& descriptor : candidate.descriptors)
        if (BankDistance(target,descriptor) <= config.pose.maximum_descriptor_distance) return true;
    return false;
}

bool Trusted(const VisualFeature& feature, std::size_t index, std::size_t boundary) {
    return index < boundary || feature.globally_verified;
}

bool InImage(const Eigen::Vector2f& pixel, const VisualCameraModel& camera) {
    return pixel.allFinite() && pixel.x() >= 0.0f && pixel.y() >= 0.0f &&
        pixel.x() < camera.width && pixel.y() < camera.height;
}

bool Project(const Eigen::Vector3f& point, const Sophus::SE3f& pose,
             const VisualCameraModel& camera, const Audit::Config& config,
             Eigen::Vector2f* pixel, float* depth) {
    const Eigen::Vector3f p = pose * point;
    *depth = p.z();
    if (!p.allFinite() || p.z() <= config.pose.minimum_positive_depth_m) return false;
    *pixel = Eigen::Vector2f(camera.fx * p.x() / p.z() + camera.cx,
                            camera.fy * p.y() / p.z() + camera.cy);
    return InImage(*pixel, camera);
}

bool ValidConfig(const VisualCameraModel& camera, const Audit::Config& config) {
    const auto positive = [](float value) { return std::isfinite(value) && value > 0.0f; };
    const auto& p = config.pose;
    return positive(camera.fx) && positive(camera.fy) &&
        std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
        camera.width > 0 && camera.height > 0 &&
        p.minimum_frame_landmarks >= 20 && p.minimum_leave_one_out_landmarks >= 19 &&
        p.minimum_image_grid_cells >= 3 && p.image_grid_cols > 0 && p.image_grid_cols <= 64 &&
        p.image_grid_rows > 0 && p.image_grid_rows <= 64 &&
        p.minimum_independent_views >= 3 && p.minimum_frame_gap >= 5 &&
        positive(p.maximum_reprojection_error_px) && p.maximum_reprojection_error_px <= 3.0f &&
        positive(p.minimum_positive_depth_m) && positive(p.minimum_geometry_spread_m) &&
        positive(p.maximum_leave_one_out_translation_delta_m) &&
        p.maximum_leave_one_out_translation_delta_m <= 0.15f &&
        positive(p.maximum_leave_one_out_rotation_delta_deg) &&
        p.maximum_leave_one_out_rotation_delta_deg <= 3.0f &&
        p.maximum_descriptor_distance >= 0 && p.maximum_descriptor_distance <= 55 &&
        p.maximum_appearance_distance >= 0 && p.maximum_appearance_distance <= 32 &&
        positive(config.maximum_viewpoint_angle_deg) && config.maximum_viewpoint_angle_deg <= 60.0f &&
        positive(config.local_search_radius_px) && config.local_search_radius_px <= 12.0f &&
        positive(config.context_radius_px) && config.context_radius_px > config.local_search_radius_px &&
        positive(config.maximum_context_depth_delta_m) && positive(config.foreground_depth_tolerance_m) &&
        config.minimum_local_keypoints >= 4 && config.minimum_local_quadrants >= 3 &&
        config.minimum_local_quadrants <= 4 && config.minimum_context_landmarks >= 3 &&
        positive(config.local_descriptor_ratio) && config.local_descriptor_ratio <= 0.80f;
}

bool FrameUsable(const Audit::Frame& frame, const VisualCameraModel& camera) {
    const auto& f = frame.matched_inliers;
    if (f.frame_index < 0 || !std::isfinite(f.timestamp) || f.timestamp < 0.0 ||
        !f.camera_from_map.matrix().allFinite() || frame.keypoints.empty() ||
        frame.descriptors.type() != CV_8U || frame.descriptors.cols != 32 ||
        frame.descriptors.rows != static_cast<int>(frame.keypoints.size())) return false;
    for (const cv::KeyPoint& keypoint : frame.keypoints)
        if (!InImage(Eigen::Vector2f(keypoint.pt.x, keypoint.pt.y), camera) ||
            keypoint.octave < 0 || keypoint.octave > 30) return false;
    return true;
}

uint64_t Fingerprint(const Audit::Frame& frame) {
    uint64_t hash = 1469598103934665603ull;
    const auto bytes = [&hash](const void* data, std::size_t size) {
        const unsigned char* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) { hash ^= p[i]; hash *= 1099511628211ull; }
    };
    for (const auto& keypoint : frame.keypoints) {
        bytes(&keypoint.pt.x, sizeof(float)); bytes(&keypoint.pt.y, sizeof(float));
        bytes(&keypoint.octave, sizeof(int));
    }
    for (int row = 0; row < frame.descriptors.rows; ++row)
        bytes(frame.descriptors.ptr<unsigned char>(row), 32);
    // Match order is immaterial; the full-image query row order is identity.
    std::vector<std::string> matches;
    for (const auto& match : frame.matched_inliers.matches) {
        std::ostringstream item;
        item.imbue(std::locale::classic());
        item << std::setprecision(9) << match.feature_index << ':' << match.pixel.x()
             << ':' << match.pixel.y() << ':' << match.octave << ':';
        if (Usable(match.descriptor))
            item.write(reinterpret_cast<const char*>(match.descriptor.reshape(1, 1).ptr<unsigned char>()), 32);
        matches.push_back(item.str());
    }
    std::sort(matches.begin(), matches.end());
    for (const std::string& match : matches) bytes(match.data(), match.size());
    return hash;
}

int QueryIndex(const Audit::Frame& frame, const PostScanAppearanceUpdate::Match& match) {
    int result = -1;
    for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
        const cv::KeyPoint& keypoint = frame.keypoints[i];
        if ((match.pixel - Eigen::Vector2f(keypoint.pt.x, keypoint.pt.y)).norm() > 1.0e-3f ||
            match.octave != keypoint.octave ||
            Distance(match.descriptor, frame.descriptors.row(static_cast<int>(i))) != 0) continue;
        if (result >= 0) return -1;
        result = static_cast<int>(i);
    }
    return result;
}

Support CollectSupport(const VisualFeatureMap& map, std::size_t boundary,
                       const Audit::Frame& frame, const VisualCameraModel& camera,
                       const Audit::Config& config,
                       std::map<std::size_t, int>* queryIndices) {
    Support result;
    std::set<std::size_t> conflicts;
    for (const auto& match : frame.matched_inliers.matches) {
        if (match.feature_index >= map.Size() || conflicts.count(match.feature_index)) continue;
        const auto& feature = map.Features()[match.feature_index];
        Eigen::Vector2f projected;
        float depth = -1.0f;
        const int query = QueryIndex(frame, match);
        if (!Trusted(feature, match.feature_index, boundary) ||
            feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED || query < 0 ||
            !Project(feature.position, frame.matched_inliers.camera_from_map, camera,
                     config, &projected, &depth) ||
            (projected - match.pixel).norm() > config.pose.maximum_reprojection_error_px ||
            BankDistance(feature, match.descriptor) > config.pose.maximum_descriptor_distance) continue;
        const auto old = result.find(match.feature_index);
        if (old != result.end() && (old->second->pixel - match.pixel).norm() <= 1.0e-4f &&
            Distance(old->second->descriptor, match.descriptor) == 0) continue;
        if (old != result.end()) {
            result.erase(old); queryIndices->erase(match.feature_index);
            conflicts.insert(match.feature_index);
        } else {
            result.emplace(match.feature_index, &match);
            (*queryIndices)[match.feature_index] = query;
        }
    }
    std::map<int, std::vector<std::size_t>> owners;
    for (const auto& row : *queryIndices) owners[row.second].push_back(row.first);
    for (const auto& owner : owners) if (owner.second.size() != 1)
        for (std::size_t id : owner.second) { result.erase(id); queryIndices->erase(id); }
    return result;
}

bool SupportGeometry(const VisualFeatureMap& map, const Support& support,
                     const VisualCameraModel& camera, const Audit::Config& config,
                     Audit::PoseEvidence* evidence) {
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    std::set<int> cells;
    for (const auto& row : support) {
        mean += map.Features()[row.first].position.cast<double>();
        const int x = std::min(config.pose.image_grid_cols - 1,
            static_cast<int>(row.second->pixel.x() * config.pose.image_grid_cols / camera.width));
        const int y = std::min(config.pose.image_grid_rows - 1,
            static_cast<int>(row.second->pixel.y() * config.pose.image_grid_rows / camera.height));
        cells.insert(y * config.pose.image_grid_cols + x);
    }
    evidence->image_grid_cells = cells.size();
    if (support.empty() || cells.size() < config.pose.minimum_image_grid_cells) return false;
    mean /= static_cast<double>(support.size());
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const auto& row : support) {
        const Eigen::Vector3d delta = map.Features()[row.first].position.cast<double>() - mean;
        covariance.noalias() += delta * delta.transpose();
    }
    covariance /= static_cast<double>(support.size());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(covariance);
    return spectrum.info() == Eigen::Success && spectrum.eigenvalues()[1] >=
        static_cast<double>(config.pose.minimum_geometry_spread_m * config.pose.minimum_geometry_spread_m);
}

bool VerifyPose(const VisualFeatureMap& map, const Support& support,
                const Audit::Frame& frame, const VisualCameraModel& camera,
                const Audit::Config& config, Audit::PoseEvidence* evidence) {
    if (!evidence->camera_from_map.matrix().allFinite() ||
        !SupportGeometry(map, support, camera, config, evidence)) return false;
    evidence->source_id = frame.matched_inliers.source_id;
    evidence->frame_index = frame.matched_inliers.frame_index;
    evidence->timestamp = frame.matched_inliers.timestamp;
    evidence->translation_delta_m = (evidence->camera_from_map.inverse().translation() -
        frame.matched_inliers.camera_from_map.inverse().translation()).norm();
    const Eigen::Matrix3f delta = evidence->camera_from_map.rotationMatrix() *
        frame.matched_inliers.camera_from_map.rotationMatrix().transpose();
    evidence->rotation_delta_deg = std::acos(std::max(-1.0f, std::min(1.0f,
        (delta.trace() - 1.0f) * 0.5f))) * kRadiansToDegrees;
    if (!std::isfinite(evidence->translation_delta_m) ||
        evidence->translation_delta_m > config.pose.maximum_leave_one_out_translation_delta_m ||
        !std::isfinite(evidence->rotation_delta_deg) ||
        evidence->rotation_delta_deg > config.pose.maximum_leave_one_out_rotation_delta_deg) return false;
    evidence->independent_support_indices.clear();
    evidence->maximum_reprojection_error_px = 0.0f;
    for (const auto& row : support) {
        Eigen::Vector2f pixel;
        float depth = -1.0f;
        if (!Project(map.Features()[row.first].position, evidence->camera_from_map,
                     camera, config, &pixel, &depth)) return false;
        const float residual = (pixel - row.second->pixel).norm();
        if (!std::isfinite(residual) || residual > config.pose.maximum_reprojection_error_px) return false;
        evidence->maximum_reprojection_error_px =
            std::max(evidence->maximum_reprojection_error_px, residual);
        evidence->independent_support_indices.push_back(row.first);
    }
    return true;
}

bool SolvePose(const VisualFeatureMap& map, const Support& support,
               const Audit::Frame& frame, const VisualCameraModel& camera,
               const Audit::Config& config, std::size_t minimum,
               Audit::PoseEvidence* evidence) {
    if (support.size() < minimum || !SupportGeometry(map, support, camera, config, evidence)) return false;
    std::vector<cv::Point3f> object;
    std::vector<cv::Point2f> image;
    for (const auto& row : support) {
        const auto& point = map.Features()[row.first].position;
        object.emplace_back(point.x(), point.y(), point.z());
        image.emplace_back(row.second->pixel.x(), row.second->pixel.y());
    }
    const cv::Mat intrinsic = (cv::Mat_<double>(3, 3) << camera.fx, 0., camera.cx,
                               0., camera.fy, camera.cy, 0., 0., 1.);
    cv::Mat rvec, tvec, rotation;
    try {
        if (!cv::solvePnP(object, image, intrinsic, cv::Mat(), rvec, tvec, false, cv::SOLVEPNP_EPNP) ||
            !cv::solvePnP(object, image, intrinsic, cv::Mat(), rvec, tvec, true, cv::SOLVEPNP_ITERATIVE) ||
            !cv::checkRange(rvec) || !cv::checkRange(tvec)) return false;
        cv::Rodrigues(rvec, rotation);
        Eigen::Matrix3f R;
        Eigen::Vector3f t;
        for (int i = 0; i < 3; ++i) {
            t[i] = static_cast<float>(tvec.at<double>(i));
            for (int j = 0; j < 3; ++j) R(i, j) = static_cast<float>(rotation.at<double>(i, j));
        }
        if (!R.allFinite() || !t.allFinite()) return false;
        evidence->camera_from_map = Sophus::SE3f(R, t);
    } catch (const cv::Exception&) { return false; }
    return VerifyPose(map, support, frame, camera, config, evidence);
}

int Quadrant(const Eigen::Vector2f& delta) {
    return (delta.x() >= 0.0f ? 1 : 0) + (delta.y() >= 0.0f ? 2 : 0);
}

using Rays = std::vector<std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>>;

Rays ReferenceRays(const VisualFeatureMap& map, const VisualKeyframeIndex* index) {
    Rays rays(map.Size());
    if (!index || !index->CompatibleWithFeatureMap(map)) return rays;
    for (const auto& record : index->Records()) {
        if (!record.camera_center.allFinite()) continue;
        for (uint32_t id : record.feature_indices) {
            if (id >= map.Size()) continue;
            const Eigen::Vector3f ray = map.Features()[id].position - record.camera_center;
            const float length = ray.norm();
            if (ray.allFinite() && std::isfinite(length) && length > 1.0e-6f)
                rays[id].push_back(ray / length);
        }
    }
    return rays;
}

void Viewpoint(const VisualFeature& feature, const Audit::PoseEvidence& pose,
               const Rays& rays, const Audit::Config& config, Audit::Row* row) {
    if (rays[row->evidence.feature_index].empty()) return;
    Eigen::Vector3f ray = feature.position - pose.camera_from_map.inverse().translation();
    const float length = ray.norm();
    if (!ray.allFinite() || !std::isfinite(length) || length <= 1.0e-6f) return;
    ray /= length;
    float cosine = -1.0f;
    for (const auto& reference : rays[row->evidence.feature_index])
        cosine = std::max(cosine, ray.dot(reference));
    row->evidence.reference_viewpoint_known = true;
    row->evidence.minimum_viewpoint_angle_deg =
        std::acos(std::max(-1.0f, std::min(1.0f, cosine))) * kRadiansToDegrees;
    row->reference_viewpoint_verified = row->evidence.minimum_viewpoint_angle_deg <=
        config.maximum_viewpoint_angle_deg;
}

// The target is absent from support. Stable, similarly deep landmarks around
// it supply context; arbitrary unmatched corners do not establish visibility.
void ClassifyUnmatched(const VisualFeatureMap& map, const Support& support,
                       const std::map<std::size_t, int>& supportQueries,
                       const Audit::Frame& frame, const VisualCameraModel& camera,
                       const Audit::Config& config, const Audit::PoseEvidence& pose,
                       Audit::Row* row, cv::Mat* matchedDescriptor) {
    const auto& feature = map.Features()[row->evidence.feature_index];
    const Eigen::Vector2f projected(row->projected_u, row->projected_v);
    std::set<int> localQuadrants;
    int bestLocal = 257;
    int secondClose = 257;
    int bestClose = 257;
    int bestQuery = -1;
    std::set<int> supportQueryIds;
    for (const auto& entry : supportQueries) supportQueryIds.insert(entry.second);
    int bestUnownedLocal = 257;
    for (std::size_t i = 0; i < frame.keypoints.size(); ++i) {
        const cv::KeyPoint& keypoint = frame.keypoints[i];
        const Eigen::Vector2f delta = Eigen::Vector2f(keypoint.pt.x, keypoint.pt.y) - projected;
        const float radius = delta.norm();
        if (radius > config.local_search_radius_px) continue;
        ++row->local_keypoints;
        if (radius >= config.pose.maximum_reprojection_error_px)
            localQuadrants.insert(Quadrant(delta));
        const int distance = BankDistance(feature, frame.descriptors.row(static_cast<int>(i)));
        bestLocal = std::min(bestLocal, distance);
        if (!supportQueryIds.count(static_cast<int>(i))) bestUnownedLocal = std::min(bestUnownedLocal, distance);
        if (radius <= config.pose.maximum_reprojection_error_px) {
            if (distance < bestClose) { secondClose = bestClose; bestClose = distance; bestQuery = static_cast<int>(i); }
            else secondClose = std::min(secondClose, distance);
        }
    }
    row->local_quadrants = localQuadrants.size();
    row->minimum_local_descriptor_distance = bestLocal == 257 ? -1 : bestLocal;
    if (bestClose <= config.pose.maximum_descriptor_distance) {
        if (!supportQueryIds.count(bestQuery) &&
            static_cast<float>(bestClose) < config.local_descriptor_ratio * secondClose) {
            row->kind = Audit::Kind::MATCHED;
            row->reason = Audit::Reason::INDEPENDENT_MATCH;
            row->query_feature_index = bestQuery;
            const auto& pixel = frame.keypoints[bestQuery].pt;
            row->evidence.reprojection_error_px =
                (Eigen::Vector2f(pixel.x, pixel.y) - projected).norm();
            *matchedDescriptor = frame.descriptors.row(bestQuery).clone();
            return;
        }
        row->reason = Audit::Reason::AMBIGUOUS_LOCAL_ASSOCIATION;
        return;
    }
    if (!row->evidence.reference_viewpoint_known) {
        row->reason = Audit::Reason::MISSING_REFERENCE_VIEWPOINT; return;
    }
    if (!row->reference_viewpoint_verified) {
        row->reason = Audit::Reason::INCOMPATIBLE_VIEWPOINT; return;
    }
    if (row->local_keypoints < config.minimum_local_keypoints ||
        row->local_quadrants < config.minimum_local_quadrants) {
        row->reason = Audit::Reason::INSUFFICIENT_LOCAL_TEXTURE; return;
    }
    std::set<int> contextQuadrants;
    bool foreground = false;
    for (const auto& entry : support) {
        if (entry.first == row->evidence.feature_index) continue;
        Eigen::Vector2f pixel;
        float depth = -1.0f;
        if (!Project(map.Features()[entry.first].position, pose.camera_from_map,
                     camera, config, &pixel, &depth)) continue;
        const Eigen::Vector2f delta = pixel - projected;
        if (delta.norm() > config.context_radius_px) continue;
        if (delta.norm() <= config.local_search_radius_px &&
            depth + config.foreground_depth_tolerance_m < row->projected_depth_m) foreground = true;
        if (std::abs(depth - row->projected_depth_m) <= config.maximum_context_depth_delta_m &&
            delta.norm() > config.pose.maximum_reprojection_error_px) {
            ++row->context_landmarks;
            contextQuadrants.insert(Quadrant(delta));
        }
    }
    row->context_quadrants = contextQuadrants.size();
    if (foreground) { row->reason = Audit::Reason::OCCLUSION_UNCERTAIN; return; }
    if (row->context_landmarks < config.minimum_context_landmarks ||
        row->context_quadrants < config.minimum_local_quadrants) {
        row->reason = Audit::Reason::INSUFFICIENT_CONTEXT_SUPPORT; return;
    }
    if (!config.allow_descriptor_absence_misses && bestLocal > config.pose.maximum_descriptor_distance) {
        row->reason = Audit::Reason::NO_COMPATIBLE_LOCAL_DESCRIPTOR; return;
    }
    if (bestLocal <= config.pose.maximum_descriptor_distance &&
        bestUnownedLocal > config.pose.maximum_descriptor_distance) {
        row->reason = Audit::Reason::AMBIGUOUS_LOCAL_ASSOCIATION; return;
    }
    row->kind = Audit::Kind::WEAK_MISS;
    row->reason = Audit::Reason::REPEATED_TEXTURED_MISS;
}

template<typename Writer>
bool WriteAtomic(const std::string& path, const Writer& write, std::string* error) {
    if (path.empty()) return Fail(error, "reference change audit output path is empty");
    static std::atomic<unsigned long long> serial{0};
    const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::string temporary = path + ".tmp." + std::to_string(now) + "." + std::to_string(++serial);
    std::ofstream stream(temporary, std::ios::out | std::ios::trunc);
    const auto abort = [&](const std::string& message) {
        stream.close(); std::remove(temporary.c_str());
        return Fail(error, message + ": " + path);
    };
    if (!stream.is_open()) return abort("cannot open reference change audit output");
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    write(stream); stream.flush();
    if (!stream.good()) return abort("cannot flush reference change audit output");
    stream.close();
    if (!stream.good()) return abort("cannot close reference change audit output");
    if (std::rename(temporary.c_str(), path.c_str()) != 0)
        return abort("cannot commit reference change audit output");
    if (error) error->clear();
    return true;
}

}  // namespace

bool PostScanReferenceChangeAudit::Audit(
    const VisualFeatureMap& map, std::size_t boundary, const FrameVector& frames,
    const VisualCameraModel& camera, const Config& config, Result* output,
    std::string* error, const VisualKeyframeIndex* priorIndex,
    const PostScanAppearanceUpdate::Result* positiveAudit) {
    if (!output) return Fail(error, "null reference change audit output");
    *output = Result();
    if (boundary == 0 || boundary > map.Size() || !ValidConfig(camera, config))
        return Fail(error, "invalid reference change audit inputs or configuration");
    if (priorIndex && (!priorIndex->CompatibleWithFeatureMap(map) ||
        priorIndex->ReferenceFeatureCount() != boundary))
        return Fail(error, "reference change audit index does not belong to frozen prior");
    using Cached = std::pair<const VisualFeatureObservation*, const PostScanAppearanceUpdate::Evidence*>;
    std::map<TargetIdentity, Cached> cached;
    if (positiveAudit) {
        if (positiveAudit->observations.size() != positiveAudit->associations.size() ||
            positiveAudit->observations.size() != positiveAudit->evidence.size())
            return Fail(error, "reference change audit positive evidence is not parallel");
        for (std::size_t i = 0; i < positiveAudit->observations.size(); ++i) {
            const auto& observation = positiveAudit->observations[i];
            const std::size_t id = positiveAudit->associations[i];
            const auto& proof = positiveAudit->evidence[i];
            const TargetIdentity identity(observation.source_id, observation.frame_index, id);
            if (id >= map.Size() || !proof.descriptor_verified ||
                !cached.emplace(identity, Cached(&observation, &proof)).second)
                return Fail(error, "reference change audit positive identity is invalid or duplicated");
        }
    }
    Report& report = output->report;
    report.input_frames = frames.size(); report.input_features = map.Size();
    std::map<FrameIdentity, const Frame*> uniqueFrames;
    std::set<FrameIdentity> conflictingFrames;
    for (const Frame& frame : frames) {
        const auto& f = frame.matched_inliers;
        const FrameIdentity identity(f.source_id, f.frame_index);
        if (conflictingFrames.count(identity)) continue;
        if (!FrameUsable(frame, camera)) { ++report.invalid_frames; continue; }
        const auto old = uniqueFrames.find(identity);
        if (old == uniqueFrames.end()) uniqueFrames.emplace(identity, &frame);
        else if (std::abs(old->second->matched_inliers.timestamp - f.timestamp) > 1.0e-4 ||
                 (old->second->matched_inliers.camera_from_map.matrix() - f.camera_from_map.matrix()).cwiseAbs().maxCoeff() > 1.0e-5f ||
                 Fingerprint(*old->second) != Fingerprint(frame)) {
            uniqueFrames.erase(old); conflictingFrames.insert(identity); ++report.conflicting_frames;
        } else ++report.duplicate_frames;
    }
    const Rays rays = ReferenceRays(map, priorIndex);
    std::map<std::pair<std::size_t, uint32_t>, std::vector<std::size_t>> rowsByFeature;
    std::vector<cv::Mat> matchedDescriptors;
    for (const auto& frameEntry : uniqueFrames) {
        const Frame& frame = *frameEntry.second;
        const auto& f = frame.matched_inliers;
        std::map<std::size_t, int> supportQueries;
        const Support support = CollectSupport(map, boundary, frame, camera, config, &supportQueries);
        std::set<std::size_t> rawMatched;
        for (const auto& match : f.matches) rawMatched.insert(match.feature_index);
        PoseEvidence allPose;
        const bool frameSupported = SolvePose(map, support, frame, camera, config,
            config.pose.minimum_frame_landmarks, &allPose);
        std::size_t allPoseIndex = kNoPose;
        if (frameSupported) {
            allPoseIndex = output->poses.size(); output->poses.push_back(allPose);
            ++report.frames_supported; ++report.pose_solutions;
        } else ++report.frames_rejected_support;
        std::map<int, std::vector<std::size_t>> localOwners;
        for (std::size_t id = 0; id < map.Size(); ++id) {
            const auto& feature = map.Features()[id];
            const bool candidate = id >= boundary && !feature.globally_verified &&
                config.validate_unverified_candidates;
            Eigen::Vector2f initialPixel;
            float initialDepth = -1.0f;
            if (!Project(feature.position, f.camera_from_map, camera, config,
                         &initialPixel, &initialDepth)) continue;
            Row row;
            row.evidence.feature_index = id; row.evidence.source_id = f.source_id;
            row.evidence.frame_index = f.frame_index; row.evidence.timestamp = f.timestamp;
            row.projected_u = initialPixel.x(); row.projected_v = initialPixel.y();
            row.projected_depth_m = initialDepth;
            row.reason = Reason::INSUFFICIENT_POSE_SUPPORT;
            cv::Mat matchedDescriptor;
            if (!Trusted(feature, id, boundary) && !candidate) row.reason = Reason::UNTRUSTED_FEATURE;
            else if (feature.lifecycle == VisualFeatureLifecycleState::REPLACED) row.reason = Reason::REPLACED_FEATURE;
            else if (!Usable(feature.descriptor)) row.reason = Reason::INVALID_FEATURE;
            else if (frameSupported) {
                const auto match = support.find(id);
                Support independent = support;
                for (auto it = independent.begin(); it != independent.end();) {
                    if (it->first == id || TargetAlias(feature,map.Features()[it->first],config))
                        it = independent.erase(it);
                    else ++it;
                }
                const bool aliasesRemoved = independent.size() != support.size();
                const Support* independentSupport = &support;
                PoseEvidence heldPose;
                const PoseEvidence* heldPoseView = &allPose;
                bool heldSupported = false;
                // An unverified candidate is absent from CollectSupport even
                // if a caller supplied its raw match. Its image measurement
                // is re-associated only after the frozen trusted pose solves.
                if (match == support.end() && (!rawMatched.count(id) || candidate) && !aliasesRemoved) {
                    row.pose_support_index = allPoseIndex;
                    heldSupported = true;
                } else if (match != support.end() || ((!rawMatched.count(id) || candidate) && aliasesRemoved)) {
                    independentSupport = &independent;
                    heldPoseView = &heldPose;
                    const auto cache = cached.find(TargetIdentity(f.source_id, f.frame_index, id));
                    if (match != support.end() && cache != cached.end()) {
                        const auto& observation = *cache->second.first;
                        const auto& proof = *cache->second.second;
                        const std::set<std::size_t> cachedIds(proof.independent_feature_indices.begin(),
                                                              proof.independent_feature_indices.end());
                        bool identitiesValid = cachedIds.size() == proof.independent_feature_indices.size() &&
                            cachedIds.size() >= config.pose.minimum_leave_one_out_landmarks && !cachedIds.count(id) &&
                            proof.independent_inliers == cachedIds.size() &&
                            std::abs(observation.timestamp - f.timestamp) <= 1.0e-4 &&
                            (observation.position - feature.position).norm() <= 1.0e-6f &&
                            (observation.pixel - match->second->pixel).norm() <= 1.0e-4f &&
                            Distance(observation.descriptor, match->second->descriptor) == 0;
                        Support cachedSupport;
                        for (std::size_t supportId : cachedIds) {
                            const auto found = independent.find(supportId);
                            if (found == independent.end()) identitiesValid = false;
                            else cachedSupport.emplace(*found);
                        }
                        heldPose.camera_from_map = proof.leaveout_camera_from_map;
                        heldSupported = identitiesValid && VerifyPose(map, cachedSupport, frame, camera, config, &heldPose);
                        if (heldSupported) { independent = cachedSupport; ++report.reused_leaveout_solutions; }
                    }
                    if (!heldSupported) heldSupported = SolvePose(map, independent, frame, camera, config,
                        config.pose.minimum_leave_one_out_landmarks, &heldPose);
                    if (heldSupported) {
                        row.pose_support_index = output->poses.size(); output->poses.push_back(heldPose);
                        ++report.pose_solutions;
                    }
                } else row.reason = Reason::UNVERIFIED_TARGET_MATCH;
                Eigen::Vector2f projected;
                float depth = -1.0f;
                if (heldSupported && Project(feature.position, heldPoseView->camera_from_map,
                                            camera, config, &projected, &depth)) {
                    row.projected_u = projected.x(); row.projected_v = projected.y();
                    row.projected_depth_m = depth;
                    Viewpoint(feature, *heldPoseView, rays, config, &row);
                    if (match != support.end()) {
                        const float residual = (projected - match->second->pixel).norm();
                        if (residual <= config.pose.maximum_reprojection_error_px) {
                            row.kind = Kind::MATCHED; row.reason = Reason::INDEPENDENT_MATCH;
                            row.query_feature_index = supportQueries.at(id);
                            row.evidence.reprojection_error_px = residual;
                            matchedDescriptor = match->second->descriptor.clone();
                        } else row.reason = Reason::UNVERIFIED_TARGET_MATCH;
                    } else {
                        ClassifyUnmatched(map, *independentSupport, supportQueries, frame, camera, config,
                                          *heldPoseView, &row, &matchedDescriptor);
                        if (row.kind == Kind::MATCHED)
                            localOwners[row.query_feature_index].push_back(output->rows.size());
                    }
                } else if (heldSupported) row.reason = Reason::OUTSIDE_IMAGE;
            }
            const std::size_t rowIndex = output->rows.size();
            output->rows.push_back(row); matchedDescriptors.push_back(std::move(matchedDescriptor));
            rowsByFeature[std::make_pair(id, f.source_id)].push_back(rowIndex);
        }
        for (const auto& owner : localOwners) if (owner.second.size() > 1)
            for (std::size_t row : owner.second) {
                output->rows[row].kind = Kind::UNKNOWN;
                output->rows[row].reason = Reason::AMBIGUOUS_LOCAL_ASSOCIATION;
            }
    }
    for (const auto& feature : rowsByFeature) {
        const std::size_t id = feature.first.first;
        const bool candidate = config.validate_unverified_candidates && id >= boundary &&
            !map.Features()[id].globally_verified &&
            map.Features()[id].lifecycle != VisualFeatureLifecycleState::REPLACED;
        std::vector<std::size_t> matched, missed;
        for (std::size_t slot : feature.second) {
            if (output->rows[slot].kind == Kind::MATCHED) matched.push_back(slot);
            else if (output->rows[slot].kind == Kind::WEAK_MISS) missed.push_back(slot);
        }
        // One session with a successful observation cannot supply negative
        // evidence for the same feature. This avoids mixed-view retirement.
        if (!matched.empty()) {
            for (std::size_t slot : missed) {
                output->rows[slot].kind = Kind::UNKNOWN;
                output->rows[slot].reason = Reason::CONFLICTING_MATCH_AND_MISS;
            }
            missed.clear();
        }
        std::vector<std::size_t> compatible;
        if (!matched.empty()) {
            std::size_t bestCount = 0;
            for (std::size_t seed : matched) {
                std::vector<std::size_t> cluster;
                int previous = -1;
                std::size_t independent = 0;
                for (std::size_t slot : matched) {
                    if (Distance(matchedDescriptors[seed], matchedDescriptors[slot]) >
                        config.pose.maximum_appearance_distance) continue;
                    cluster.push_back(slot);
                    const int frame = output->rows[slot].evidence.frame_index;
                    if (previous < 0 || static_cast<int64_t>(frame) - previous >= config.pose.minimum_frame_gap) {
                        previous = frame; ++independent;
                    }
                }
                if (independent > bestCount) { bestCount = independent; compatible = std::move(cluster); }
            }
        } else compatible = missed;
        std::set<std::size_t> selected;
        int previous = -1;
        for (std::size_t slot : compatible) {
            const int frame = output->rows[slot].evidence.frame_index;
            if (previous < 0 || static_cast<int64_t>(frame) - previous >= config.pose.minimum_frame_gap) {
                previous = frame; selected.insert(slot);
            }
        }
        // Candidate positives accumulate in the serialized trusted counter.
        // A single independently solved image contributes one observation,
        // but does not itself make the candidate usable for localization.
        const bool enough = (candidate && !matched.empty() && !selected.empty()) ||
            selected.size() >= static_cast<std::size_t>(config.pose.minimum_independent_views);
        for (std::size_t slot : feature.second) {
            Row& row = output->rows[slot];
            if (row.kind == Kind::UNKNOWN) continue;
            if (!enough || !selected.count(slot)) {
                row.kind = Kind::UNKNOWN;
                row.reason = enough ? Reason::TEMPORALLY_SUPPRESSED : Reason::INSUFFICIENT_REPEATED_SUPPORT;
                continue;
            }
            if (candidate && row.kind != Kind::MATCHED) {
                // An unverified suffix can be promoted only by an independent
                // positive descriptor match. A negative observation is not
                // trusted lifecycle evidence for a point that has never been
                // admitted to localization.
                row.kind = Kind::UNKNOWN;
                row.reason = Reason::UNVERIFIED_TARGET_MATCH;
                continue;
            }
            row.emitted = true; row.evidence.predicted_visible = true;
            row.evidence.matched = row.kind == Kind::MATCHED;
            row.evidence.trusted_map_validation = candidate && row.evidence.matched;
            output->evidence.push_back(row.evidence);
            if (row.kind == Kind::MATCHED) {
                ++report.matched_evidence;
                if (candidate) ++report.candidate_matched_evidence;
                if (map.Features()[row.evidence.feature_index].lifecycle == VisualFeatureLifecycleState::OBSOLETE)
                    ++report.restored_feature_evidence;
            } else {
                ++report.weak_miss_evidence;
                if (candidate) ++report.candidate_weak_miss_evidence;
            }
        }
    }
    std::sort(output->evidence.begin(), output->evidence.end(), [](const VisualFeatureLifecycleEvidence& left,
                                                               const VisualFeatureLifecycleEvidence& right) {
        return std::tie(left.source_id, left.frame_index, left.feature_index) <
            std::tie(right.source_id, right.frame_index, right.feature_index);
    });
    report.audited_rows = output->rows.size();
    std::set<std::size_t> consideredCandidates;
    for (const Row& row : output->rows) {
        const auto id = row.evidence.feature_index;
        if (config.validate_unverified_candidates && id >= boundary &&
            !map.Features()[id].globally_verified &&
            map.Features()[id].lifecycle != VisualFeatureLifecycleState::REPLACED)
            consideredCandidates.insert(id);
    }
    report.candidate_features_considered = consideredCandidates.size();
    report.output_evidence = output->evidence.size();
    for (const Row& row : output->rows) if (row.kind == Kind::UNKNOWN) ++report.unknown_rows;
    if (error) error->clear();
    return true;
}

const char* PostScanReferenceChangeAudit::KindName(Kind kind) {
    switch (kind) {
        case Kind::UNKNOWN: return "unknown";
        case Kind::MATCHED: return "matched";
        case Kind::WEAK_MISS: return "weak_miss";
    }
    return "invalid";
}

const char* PostScanReferenceChangeAudit::ReasonName(Reason reason) {
    switch (reason) {
        case Reason::INVALID_FRAME: return "invalid_frame";
        case Reason::CONFLICTING_FRAME: return "conflicting_frame";
        case Reason::UNTRUSTED_FEATURE: return "untrusted_feature";
        case Reason::REPLACED_FEATURE: return "replaced_feature";
        case Reason::INVALID_FEATURE: return "invalid_feature";
        case Reason::INSUFFICIENT_POSE_SUPPORT: return "insufficient_pose_support";
        case Reason::OUTSIDE_IMAGE: return "outside_image";
        case Reason::UNVERIFIED_TARGET_MATCH: return "unverified_target_match";
        case Reason::INDEPENDENT_MATCH: return "independent_match";
        case Reason::MISSING_REFERENCE_VIEWPOINT: return "missing_reference_viewpoint";
        case Reason::INCOMPATIBLE_VIEWPOINT: return "incompatible_viewpoint";
        case Reason::INSUFFICIENT_LOCAL_TEXTURE: return "insufficient_local_texture";
        case Reason::INSUFFICIENT_CONTEXT_SUPPORT: return "insufficient_context_support";
        case Reason::OCCLUSION_UNCERTAIN: return "occlusion_uncertain";
        case Reason::AMBIGUOUS_LOCAL_ASSOCIATION: return "ambiguous_local_association";
        case Reason::NO_COMPATIBLE_LOCAL_DESCRIPTOR: return "no_compatible_local_descriptor";
        case Reason::REPEATED_TEXTURED_MISS: return "repeated_textured_miss";
        case Reason::INSUFFICIENT_REPEATED_SUPPORT: return "insufficient_repeated_support";
        case Reason::TEMPORALLY_SUPPRESSED: return "temporally_suppressed";
        case Reason::CONFLICTING_MATCH_AND_MISS: return "conflicting_match_and_miss";
    }
    return "invalid";
}

bool PostScanReferenceChangeAudit::SaveReportAtomic(const std::string& path,
                                                   const Result& result,
                                                   std::string* error) {
    for (const Row& row : result.rows)
        if (row.pose_support_index != kNoPose && row.pose_support_index >= result.poses.size())
            return Fail(error, "invalid reference audit pose index");
    return WriteAtomic(path, [&](std::ostream& stream) {
        stream << "source_id,frame_index,timestamp,feature_index,kind,reason,emitted,predicted_visible,matched,"
            "query_feature_index,projected_u,projected_v,projected_depth_m,reprojection_error_px,"
            "reference_viewpoint_known,minimum_viewpoint_angle_deg,reference_viewpoint_verified,"
            "local_keypoints,local_quadrants,context_landmarks,context_quadrants,minimum_local_descriptor_distance,"
            "pose_support_index,independent_support_indices,pose_grid_cells,pose_max_reprojection_error_px,"
            "pose_translation_delta_m,pose_rotation_delta_deg,trusted_map_validation,physical_disappearance,"
            "camera_from_map_00,camera_from_map_01,camera_from_map_02,camera_from_map_03,"
            "camera_from_map_10,camera_from_map_11,camera_from_map_12,camera_from_map_13,"
            "camera_from_map_20,camera_from_map_21,camera_from_map_22,camera_from_map_23\n";
        for (const Row& row : result.rows) {
            const auto& e = row.evidence;
            stream << e.source_id << ',' << e.frame_index << ',' << e.timestamp << ',' << e.feature_index << ','
                << KindName(row.kind) << ',' << ReasonName(row.reason) << ',' << row.emitted << ','
                << e.predicted_visible << ',' << e.matched << ',' << row.query_feature_index << ','
                << row.projected_u << ',' << row.projected_v << ',' << row.projected_depth_m << ','
                << e.reprojection_error_px << ',' << e.reference_viewpoint_known << ','
                << e.minimum_viewpoint_angle_deg << ',' << row.reference_viewpoint_verified << ','
                << row.local_keypoints << ',' << row.local_quadrants << ',' << row.context_landmarks << ','
                << row.context_quadrants << ',' << row.minimum_local_descriptor_distance << ',';
            if (row.pose_support_index == kNoPose) stream << "-1,\"\",0,-1,-1,-1,";
            else {
                const auto& pose = result.poses[row.pose_support_index];
                stream << row.pose_support_index << ",\"";
                for (std::size_t i = 0; i < pose.independent_support_indices.size(); ++i) {
                    if (i) stream << ';';
                    stream << pose.independent_support_indices[i];
                }
                stream << "\"," << pose.image_grid_cells << ',' << pose.maximum_reprojection_error_px << ','
                       << pose.translation_delta_m << ',' << pose.rotation_delta_deg << ',';
            }
            stream << e.trusted_map_validation << ",0";
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) {
                stream << ',';
                if (row.pose_support_index == kNoPose) stream << 0;
                else stream << result.poses[row.pose_support_index].camera_from_map.matrix()(i, j);
            }
            stream << '\n';
        }
    }, error);
}

namespace {

bool ArchiveFrameUsable(const Audit::Frame& frame) {
    const auto& f = frame.matched_inliers;
    if (f.frame_index < 0 || !std::isfinite(f.timestamp) || f.timestamp < 0.0 ||
        !f.camera_from_map.matrix().allFinite() || frame.keypoints.empty() ||
        frame.descriptors.type() != CV_8U || frame.descriptors.cols != 32 ||
        frame.descriptors.rows != static_cast<int>(frame.keypoints.size())) return false;
    for (const cv::KeyPoint& point : frame.keypoints)
        if (!std::isfinite(point.pt.x) || !std::isfinite(point.pt.y) ||
            !std::isfinite(point.size) || !std::isfinite(point.angle) ||
            !std::isfinite(point.response) || point.octave < 0 || point.octave > 30) return false;
    for (const auto& match : f.matches)
        if (!match.pixel.allFinite() || !Usable(match.descriptor) ||
            match.octave < 0 || match.octave > 30 ||
            match.feature_index == kInvalidVisualFeatureIndex) return false;
    return true;
}

bool ReadUnsigned(const cv::FileNode& node, uint64_t maximum, uint64_t* output) {
    if (!node.isString()) return false;
    const std::string value = static_cast<std::string>(node);
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) return false;
    try {
        std::size_t consumed = 0;
        const uint64_t parsed = std::stoull(value, &consumed);
        if (consumed != value.size() || parsed > maximum) return false;
        *output = parsed;
        return true;
    } catch (const std::exception&) { return false; }
}

bool ReadInteger(const cv::FileNode& node, int* output) {
    if (!node.isInt()) return false;
    *output = static_cast<int>(node);
    return true;
}

bool ReadReal(const cv::FileNode& node, double* output) {
    if (!node.isInt() && !node.isReal()) return false;
    *output = static_cast<double>(node);
    return std::isfinite(*output);
}

cv::Mat PoseMatrix(const Sophus::SE3f& pose) {
    cv::Mat matrix(4, 4, CV_32F);
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
        matrix.at<float>(i, j) = pose.matrix()(i, j);
    return matrix;
}

cv::Mat PoseParameters(const Sophus::SE3f& pose) {
    cv::Mat parameters(7,1,CV_32F);
    std::copy(pose.data(),pose.data()+7,parameters.ptr<float>());
    return parameters;
}

bool ReadPose(const cv::FileNode& node, const cv::FileNode& parameterNode,
              bool exactParametersRequired, Sophus::SE3f* pose) {
    if (node.empty()) return false;
    cv::Mat matrix;
    node >> matrix;
    if (matrix.rows != 4 || matrix.cols != 4 ||
        (matrix.type() != CV_32F && matrix.type() != CV_64F) || !cv::checkRange(matrix)) return false;
    matrix.convertTo(matrix, CV_32F);
    Eigen::Matrix4f T;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
        T(i, j) = matrix.at<float>(i, j);
    const Eigen::Matrix3f R = T.block<3, 3>(0, 0);
    if (!T.allFinite() || (T.row(3) - Eigen::RowVector4f(0, 0, 0, 1)).cwiseAbs().maxCoeff() > 1.0e-6f ||
        (R * R.transpose() - Eigen::Matrix3f::Identity()).cwiseAbs().maxCoeff() > 1.0e-5f ||
        std::abs(R.determinant() - 1.0f) > 1.0e-5f) return false;
    if (parameterNode.empty()) {
        if (exactParametersRequired) return false;
        *pose = Sophus::SE3f(R,T.block<3,1>(0,3));
        return true;
    }
    cv::Mat parameters;
    parameterNode >> parameters;
    if (parameters.rows != 7 || parameters.cols != 1 || parameters.type() != CV_32F ||
        !cv::checkRange(parameters)) return false;
    const float* values = parameters.ptr<float>();
    const Eigen::Map<const Eigen::Vector4f> quaternion(values);
    if (std::abs(quaternion.squaredNorm()-1.0f) > 1.0e-5f) return false;
    // Validated raw coefficients preserve the exact floating-point pose used
    // in production. Matrix -> quaternion conversion changes it by a few ulps.
    std::copy(values,values+7,pose->data());
    if ((pose->matrix()-T).cwiseAbs().maxCoeff() != 0.0f) return false;
    return true;
}

}  // namespace

bool PostScanReferenceChangeAudit::SaveFramesAtomic(const std::string& path,
                                                   const FrameVector& frames,
                                                   std::string* error) {
    for (const Frame& frame : frames)
        if (!ArchiveFrameUsable(frame)) return Fail(error, "invalid reference change audit frame archive input");
    std::string document;
    try {
        cv::FileStorage storage("reference_change_frames.yml",
            cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_YAML);
        storage << "format" << "dynamicmap_reference_change_frames" << "version" << 2;
        storage << "pixel_coordinates" << "ideal_camera";
        storage << "frames" << "[";
        for (const Frame& frame : frames) {
            const auto& f = frame.matched_inliers;
            storage << "{" << "source_id" << std::to_string(f.source_id)
                << "frame_index" << f.frame_index << "timestamp" << f.timestamp
                << "camera_from_map" << PoseMatrix(f.camera_from_map)
                << "camera_from_map_parameters" << PoseParameters(f.camera_from_map)
                << "descriptors" << frame.descriptors << "keypoints" << "[";
            for (const cv::KeyPoint& point : frame.keypoints)
                storage << "{" << "x" << point.pt.x << "y" << point.pt.y
                    << "size" << point.size << "angle" << point.angle << "response" << point.response
                    << "octave" << point.octave << "class_id" << point.class_id << "}";
            storage << "]" << "matches" << "[";
            for (const auto& match : f.matches)
                storage << "{" << "feature_index" << std::to_string(match.feature_index)
                    << "u" << match.pixel.x() << "v" << match.pixel.y() << "octave" << match.octave
                    << "descriptor" << match.descriptor.reshape(1, 1) << "}";
            storage << "]" << "}";
        }
        storage << "]";
        document = storage.releaseAndGetString();
    } catch (const cv::Exception&) { return Fail(error, "cannot encode reference change audit frame archive"); }
    return WriteAtomic(path, [&](std::ostream& stream) { stream << document; }, error);
}

bool PostScanReferenceChangeAudit::LoadFrames(const std::string& path,
                                             FrameVector* frames,
                                             std::string* error) {
    if (!frames) return Fail(error, "null reference change audit frame archive output");
    frames->clear();
    FrameVector decoded;
    try {
        cv::FileStorage storage(path, cv::FileStorage::READ);
        if (!storage.isOpened() || !storage["format"].isString() ||
            static_cast<std::string>(storage["format"]) != "dynamicmap_reference_change_frames" ||
            !storage["version"].isInt() || (static_cast<int>(storage["version"]) != 1 &&
                                          static_cast<int>(storage["version"]) != 2) ||
            !storage["pixel_coordinates"].isString() ||
            static_cast<std::string>(storage["pixel_coordinates"]) != "ideal_camera" ||
            !storage["frames"].isSeq()) return Fail(error, "invalid reference change audit frame archive header");
        for (const cv::FileNode& node : storage["frames"]) {
            Frame frame;
            auto& f = frame.matched_inliers;
            uint64_t source = 0;
            if (!node.isMap() || !ReadUnsigned(node["source_id"], std::numeric_limits<uint32_t>::max(), &source) ||
                !ReadInteger(node["frame_index"], &f.frame_index) ||
                !ReadReal(node["timestamp"], &f.timestamp) ||
                !ReadPose(node["camera_from_map"],node["camera_from_map_parameters"],
                          static_cast<int>(storage["version"]) >= 2,&f.camera_from_map) ||
                !node["keypoints"].isSeq() || !node["matches"].isSeq() || node["descriptors"].empty())
                return Fail(error, "invalid reference change audit archived frame metadata");
            f.source_id = static_cast<uint32_t>(source);
            node["descriptors"] >> frame.descriptors;
            for (const cv::FileNode& row : node["keypoints"]) {
                cv::KeyPoint point;
                double x, y, size, angle, response;
                if (!row.isMap() || !ReadReal(row["x"], &x) || !ReadReal(row["y"], &y) ||
                    !ReadReal(row["size"], &size) || !ReadReal(row["angle"], &angle) ||
                    !ReadReal(row["response"], &response) || !ReadInteger(row["octave"], &point.octave) ||
                    !ReadInteger(row["class_id"], &point.class_id))
                    return Fail(error, "invalid reference change audit archived keypoint");
                point.pt = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
                point.size = static_cast<float>(size); point.angle = static_cast<float>(angle);
                point.response = static_cast<float>(response); frame.keypoints.push_back(point);
            }
            for (const cv::FileNode& row : node["matches"]) {
                PostScanAppearanceUpdate::Match match;
                uint64_t feature = 0;
                double u, v;
                if (!row.isMap() || !ReadUnsigned(row["feature_index"],
                        std::numeric_limits<std::size_t>::max(), &feature) ||
                    !ReadReal(row["u"], &u) || !ReadReal(row["v"], &v) ||
                    !ReadInteger(row["octave"], &match.octave) || row["descriptor"].empty())
                    return Fail(error, "invalid reference change audit archived match");
                match.feature_index = static_cast<std::size_t>(feature);
                match.pixel = Eigen::Vector2f(static_cast<float>(u), static_cast<float>(v));
                row["descriptor"] >> match.descriptor;
                f.matches.push_back(std::move(match));
            }
            if (!ArchiveFrameUsable(frame)) return Fail(error, "invalid reference change audit archived frame content");
            decoded.push_back(std::move(frame));
        }
    } catch (const cv::Exception&) { return Fail(error, "cannot decode reference change audit frame archive"); }
    *frames = std::move(decoded);
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
