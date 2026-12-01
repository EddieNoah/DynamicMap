#include "PostScanAppearanceUpdate.h"

#include <Eigen/Eigenvalues>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace ORB_SLAM3 {
namespace {

using Identity = std::pair<uint32_t, int>;
using Matches = std::map<std::size_t, const PostScanAppearanceUpdate::Match*>;

bool Fail(PostScanAppearanceUpdate::Result* output, std::string* error,
          const std::string& message) {
    if (output) *output = PostScanAppearanceUpdate::Result();
    if (error) *error = message;
    return false;
}

bool Usable(const cv::Mat& row) {
    return !row.empty() && row.type() == CV_8U && row.total() == 32;
}

int Distance(const cv::Mat& left, const cv::Mat& right) {
    if (!Usable(left) || !Usable(right)) return 257;
    return static_cast<int>(cv::norm(left.reshape(1, 1), right.reshape(1, 1),
                                     cv::NORM_HAMMING));
}

bool InImage(const Eigen::Vector2f& pixel, const VisualCameraModel& camera) {
    return pixel.allFinite() && pixel.x() >= 0.0f && pixel.y() >= 0.0f &&
        pixel.x() < camera.width && pixel.y() < camera.height;
}

bool Project(const Eigen::Vector3f& worldPoint, const Sophus::SE3f& pose,
             const VisualCameraModel& camera,
             const PostScanAppearanceUpdate::Config& config,
             const Eigen::Vector2f& measured, float* residual) {
    const Eigen::Vector3f point = pose * worldPoint;
    if (!point.allFinite() || point.z() <= config.minimum_positive_depth_m ||
        !InImage(measured, camera)) return false;
    const Eigen::Vector2f pixel(camera.fx * point.x() / point.z() + camera.cx,
                                camera.fy * point.y() / point.z() + camera.cy);
    *residual = (pixel - measured).norm();
    return InImage(pixel, camera) && std::isfinite(*residual) &&
        *residual <= config.maximum_reprojection_error_px;
}

uint64_t FrameMatchFingerprint(const PostScanAppearanceUpdate::Frame& frame) {
    const auto hashBytes = [](uint64_t hash, const void* bytes, std::size_t size) {
        const unsigned char* data = static_cast<const unsigned char*>(bytes);
        for (std::size_t i = 0; i < size; ++i) {
            hash ^= data[i];
            hash *= 1099511628211ull;
        }
        return hash;
    };
    std::vector<uint64_t> entries;
    for (const auto& match : frame.matches) {
        uint64_t hash = hashBytes(1469598103934665603ull,
                                 &match.feature_index, sizeof(match.feature_index));
        hash = hashBytes(hash, match.pixel.data(), 2 * sizeof(float));
        hash = hashBytes(hash, &match.octave, sizeof(match.octave));
        if (Usable(match.descriptor))
            hash = hashBytes(hash, match.descriptor.reshape(1, 1).ptr<unsigned char>(), 32);
        entries.push_back(hash);
    }
    std::sort(entries.begin(), entries.end());
    return hashBytes(1469598103934665603ull, entries.data(),
                     entries.size() * sizeof(uint64_t));
}

bool LeaveOneOut(const VisualFeatureMap& map, const Matches& matches,
                 std::size_t heldFeature, const VisualCameraModel& camera,
                 const PostScanAppearanceUpdate::Frame& frame,
                 const PostScanAppearanceUpdate::Config& config,
                 PostScanAppearanceUpdate::Evidence* evidence,
                 bool* solved) {
    *solved = false;
    std::vector<cv::Point3f> objectPoints;
    std::vector<cv::Point2f> imagePoints;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& row : matches) {
        if (row.first == heldFeature) continue;
        const Eigen::Vector3f& point = map.Features()[row.first].position;
        objectPoints.emplace_back(point.x(), point.y(), point.z());
        imagePoints.emplace_back(row.second->pixel.x(), row.second->pixel.y());
        evidence->independent_feature_indices.push_back(row.first);
        mean += point.cast<double>();
    }
    if (objectPoints.size() < config.minimum_leave_one_out_landmarks) return false;
    mean /= static_cast<double>(objectPoints.size());
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const auto& point : objectPoints) {
        const Eigen::Vector3d delta = Eigen::Vector3d(point.x, point.y, point.z) - mean;
        covariance.noalias() += delta * delta.transpose();
    }
    covariance /= static_cast<double>(objectPoints.size());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(covariance);
    if (spectrum.info() != Eigen::Success ||
        spectrum.eigenvalues()[1] < static_cast<double>(
            config.minimum_geometry_spread_m * config.minimum_geometry_spread_m)) return false;

    const cv::Mat intrinsic = (cv::Mat_<double>(3, 3) <<
        camera.fx, 0.0, camera.cx, 0.0, camera.fy, camera.cy, 0.0, 0.0, 1.0);
    cv::Mat rvec, tvec, rotation;
    try {
        // No initial pose, held pixel or held descriptor enters this objective.
        if (!cv::solvePnP(objectPoints, imagePoints, intrinsic, cv::Mat(),
                          rvec, tvec, false, cv::SOLVEPNP_EPNP) ||
            !cv::solvePnP(objectPoints, imagePoints, intrinsic, cv::Mat(),
                          rvec, tvec, true, cv::SOLVEPNP_ITERATIVE)) return false;
        if (!cv::checkRange(rvec) || !cv::checkRange(tvec)) return false;
        cv::Rodrigues(rvec, rotation);
    } catch (const cv::Exception&) { return false; }
    Eigen::Matrix3f R;
    Eigen::Vector3f t;
    for (int row = 0; row < 3; ++row) {
        t[row] = static_cast<float>(tvec.at<double>(row));
        for (int column = 0; column < 3; ++column)
            R(row, column) = static_cast<float>(rotation.at<double>(row, column));
    }
    if (!R.allFinite() || !t.allFinite()) return false;
    evidence->leaveout_camera_from_map = Sophus::SE3f(R, t);
    *solved = true;
    const Sophus::SE3f& pose = evidence->leaveout_camera_from_map;
    const float positionDelta = (pose.inverse().translation() -
        frame.camera_from_map.inverse().translation()).norm();
    const Eigen::Matrix3f deltaRotation = pose.rotationMatrix() *
        frame.camera_from_map.rotationMatrix().transpose();
    const float rotationDeg = std::acos(std::max(-1.0f, std::min(1.0f,
        (deltaRotation.trace() - 1.0f) * 0.5f))) * 180.0f / 3.14159265358979323846f;
    if (!std::isfinite(positionDelta) || positionDelta >
            config.maximum_leave_one_out_translation_delta_m ||
        !std::isfinite(rotationDeg) || rotationDeg >
            config.maximum_leave_one_out_rotation_delta_deg) return false;
    for (const auto& row : matches) {
        if (row.first == heldFeature) continue;
        float residual = -1.0f;
        if (!Project(map.Features()[row.first].position, pose, camera, config,
                     row.second->pixel, &residual)) return false;
        ++evidence->independent_inliers;
    }
    return Project(map.Features()[heldFeature].position, pose, camera, config,
                   matches.at(heldFeature)->pixel,
                   &evidence->leaveout_reprojection_error_px);
}

struct AuditedRow {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    VisualFeatureObservation observation;
    PostScanAppearanceUpdate::Evidence evidence;
};
using RowVector = std::vector<AuditedRow, Eigen::aligned_allocator<AuditedRow>>;

}  // namespace

bool PostScanAppearanceUpdate::Audit(
    const VisualFeatureMap& map, std::size_t immutableBoundary,
    const FrameVector& frames, const VisualCameraModel& camera,
    const Config& config, Result* output, std::string* error) {
    if (!output) return Fail(nullptr, error, "null appearance audit output");
    *output = Result();
    if (immutableBoundary == 0 || immutableBoundary > map.Size() ||
        !std::isfinite(camera.fx) || camera.fx <= 0.0f ||
        !std::isfinite(camera.fy) || camera.fy <= 0.0f ||
        !std::isfinite(camera.cx) || !std::isfinite(camera.cy) ||
        camera.width <= 0 || camera.height <= 0 ||
        config.minimum_frame_landmarks < 20 ||
        config.minimum_leave_one_out_landmarks < 19 ||
        config.minimum_image_grid_cells < 3 || config.image_grid_cols < 1 ||
        config.image_grid_rows < 1 || config.minimum_independent_views < 3 ||
        config.minimum_frame_gap < 5 ||
        !std::isfinite(config.maximum_reprojection_error_px) ||
        config.maximum_reprojection_error_px <= 0.0f ||
        !std::isfinite(config.minimum_positive_depth_m) || config.minimum_positive_depth_m <= 0.0f ||
        !std::isfinite(config.minimum_geometry_spread_m) || config.minimum_geometry_spread_m <= 0.0f ||
        !std::isfinite(config.maximum_leave_one_out_translation_delta_m) ||
        config.maximum_leave_one_out_translation_delta_m <= 0.0f ||
        !std::isfinite(config.maximum_leave_one_out_rotation_delta_deg) ||
        config.maximum_leave_one_out_rotation_delta_deg <= 0.0f ||
        config.maximum_descriptor_distance < 0 || config.maximum_descriptor_distance > 256 ||
        config.maximum_appearance_distance < 0 || config.maximum_appearance_distance > 256)
        return Fail(output, error, "invalid appearance audit inputs or configuration");

    Report& audit = output->report;
    audit.input_frames = frames.size();
    std::map<Identity, const Frame*> uniqueFrames;
    std::set<Identity> conflictingFrames;
    for (const Frame& frame : frames) {
        audit.input_matches += frame.matches.size();
        if (frame.frame_index < 0 || !std::isfinite(frame.timestamp) ||
            frame.timestamp < 0.0 || !frame.camera_from_map.matrix().allFinite()) {
            ++audit.invalid_frames;
            continue;
        }
        const Identity identity(frame.source_id, frame.frame_index);
        if (conflictingFrames.count(identity)) continue;
        const auto found = uniqueFrames.find(identity);
        if (found == uniqueFrames.end()) uniqueFrames.emplace(identity, &frame);
        else if (std::abs(found->second->timestamp - frame.timestamp) > 1.0e-4 ||
                 (found->second->camera_from_map.matrix() - frame.camera_from_map.matrix()).cwiseAbs().maxCoeff() > 1.0e-5f ||
                 FrameMatchFingerprint(*found->second) != FrameMatchFingerprint(frame)) {
            uniqueFrames.erase(found);
            conflictingFrames.insert(identity);
            ++audit.conflicting_frames;
        } else ++audit.duplicate_frames;
    }
    std::map<std::size_t, RowVector> rowsByFeature;
    for (const auto& frameRow : uniqueFrames) {
        const Frame& frame = *frameRow.second;
        Matches unique;
        std::set<std::size_t> conflicts;
        for (const Match& match : frame.matches) {
            if (match.feature_index >= map.Size() || conflicts.count(match.feature_index)) {
                ++audit.matches_rejected_identity;
                continue;
            }
            const VisualFeature& feature = map.Features()[match.feature_index];
            if ((match.feature_index >= immutableBoundary && !feature.globally_verified) ||
                feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
                feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
                !feature.position.allFinite()) {
                ++audit.matches_rejected_identity;
                continue;
            }
            float residual = -1.0f;
            if (!Project(feature.position, frame.camera_from_map, camera, config,
                         match.pixel, &residual)) {
                ++audit.matches_rejected_geometry;
                continue;
            }
            int distance = Distance(feature.descriptor, match.descriptor);
            for (const cv::Mat& descriptor : feature.descriptors)
                distance = std::min(distance, Distance(descriptor, match.descriptor));
            if (distance > config.maximum_descriptor_distance) {
                ++audit.matches_rejected_descriptor;
                continue;
            }
            const auto previous = unique.find(match.feature_index);
            if (previous == unique.end()) unique.emplace(match.feature_index, &match);
            else if ((previous->second->pixel - match.pixel).norm() > 1.0e-4f ||
                     Distance(previous->second->descriptor, match.descriptor) != 0) {
                unique.erase(previous);
                conflicts.insert(match.feature_index);
                ++audit.conflicting_matches;
            } else ++audit.duplicate_matches;
        }
        std::set<int> cells;
        for (const auto& row : unique) {
            const int x = std::min(config.image_grid_cols - 1,
                static_cast<int>(row.second->pixel.x() * config.image_grid_cols / camera.width));
            const int y = std::min(config.image_grid_rows - 1,
                static_cast<int>(row.second->pixel.y() * config.image_grid_rows / camera.height));
            cells.insert(y * config.image_grid_cols + x);
        }
        if (unique.size() < config.minimum_frame_landmarks ||
            cells.size() < config.minimum_image_grid_cells) {
            ++audit.frames_rejected_support;
            continue;
        }
        ++audit.frames_supported;
        for (const auto& row : unique) {
            AuditedRow candidate;
            bool solved = false;
            ++audit.leave_one_out_attempts;
            const bool verified = LeaveOneOut(map, unique, row.first, camera,
                frame, config, &candidate.evidence, &solved);
            audit.leave_one_out_solved += solved ? 1 : 0;
            if (!verified) {
                ++audit.leave_one_out_rejected;
                continue;
            }
            ++audit.leave_one_out_verified;
            candidate.evidence.descriptor_verified = true;
            candidate.evidence.octave = std::max(0, row.second->octave);
            auto& observation = candidate.observation;
            observation.position = map.Features()[row.first].position;
            observation.pixel = row.second->pixel;
            observation.descriptor = row.second->descriptor.reshape(1, 1).clone();
            observation.timestamp = frame.timestamp;
            observation.source_id = frame.source_id;
            observation.frame_index = frame.frame_index;
            observation.observation_origin = static_cast<uint8_t>(
                VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE);
            const Sophus::SE3f mapFromCamera = frame.camera_from_map.inverse();
            observation.camera_center = mapFromCamera.translation();
            observation.map_from_camera_rotation = mapFromCamera.rotationMatrix();
            observation.has_camera_center = true;
            // This is explicitly UNKNOWN geometry and zero triangulation.
            rowsByFeature[row.first].push_back(std::move(candidate));
        }
    }
    for (const auto& feature : rowsByFeature) {
        const RowVector& rows = feature.second;
        std::vector<std::size_t> best;
        std::size_t bestIndependent = 0;
        int64_t bestCost = std::numeric_limits<int64_t>::max();
        for (std::size_t seed = 0; seed < rows.size(); ++seed) {
            int lastFrame = -1;
            std::size_t independent = 0;
            int64_t cost = 0;
            std::vector<std::size_t> compatible;
            for (std::size_t slot = 0; slot < rows.size(); ++slot) {
                if (rows[slot].observation.source_id != rows[seed].observation.source_id) continue;
                const int distance = Distance(rows[seed].observation.descriptor,
                                              rows[slot].observation.descriptor);
                if (distance > config.maximum_appearance_distance) continue;
                compatible.push_back(slot);
                const int frame = rows[slot].observation.frame_index;
                if (lastFrame < 0 || static_cast<int64_t>(frame) - lastFrame >= config.minimum_frame_gap) {
                    lastFrame = frame;
                    ++independent;
                    cost += distance;
                }
            }
            if (independent > bestIndependent || (independent == bestIndependent && cost < bestCost)) {
                bestIndependent = independent;
                bestCost = cost;
                best = std::move(compatible);
            }
        }
        if (bestIndependent < static_cast<std::size_t>(config.minimum_independent_views)) {
            ++audit.features_rejected_support;
            continue;
        }
        ++audit.features_supported;
        for (const std::size_t slot : best) {
            output->observations.push_back(rows[slot].observation);
            output->associations.push_back(feature.first);
            output->evidence.push_back(rows[slot].evidence);
        }
    }
    audit.output_observations = output->observations.size();
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
