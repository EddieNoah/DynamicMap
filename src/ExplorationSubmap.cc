#include "ExplorationSubmap.h"

#include <boost/filesystem.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <unordered_map>

namespace ORB_SLAM3 {
namespace {

namespace fs = boost::filesystem;
constexpr char kMagic[] = "DM8EXSUB";
constexpr uint32_t kVersion = 3;
constexpr uint32_t kOldestReadableVersion = 1;

template <typename T>
bool WritePod(std::ostream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return stream.good();
}

template <typename T>
bool ReadPod(std::istream& stream, T* value) {
    if (!value) return false;
    stream.read(reinterpret_cast<char*>(value), sizeof(T));
    return stream.good();
}

bool WriteBytes(std::ostream& stream, const void* data, std::size_t size) {
    if (size == 0) return true;
    if (!data) return false;
    stream.write(static_cast<const char*>(data),
                 static_cast<std::streamsize>(size));
    return stream.good();
}

bool ReadBytes(std::istream& stream, void* data, std::size_t size) {
    if (size == 0) return true;
    if (!data) return false;
    stream.read(static_cast<char*>(data),
                static_cast<std::streamsize>(size));
    return stream.good();
}

bool ValidDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

bool WriteDescriptor(std::ostream& stream, const cv::Mat& descriptor) {
    const uint8_t valid = ValidDescriptor(descriptor) ? 1 : 0;
    if (!WritePod(stream, valid)) return false;
    unsigned char bytes[32] = {};
    if (valid != 0) {
        const cv::Mat row = descriptor.reshape(1, 1);
        std::memcpy(bytes, row.ptr<unsigned char>(), sizeof(bytes));
    }
    return WriteBytes(stream, bytes, sizeof(bytes));
}

bool ReadDescriptor(std::istream& stream, cv::Mat* descriptor) {
    if (!descriptor) return false;
    uint8_t valid = 0;
    unsigned char bytes[32] = {};
    if (!ReadPod(stream, &valid) || !ReadBytes(stream, bytes, sizeof(bytes)) ||
        valid > 1) return false;
    descriptor->release();
    if (valid != 0) {
        *descriptor = cv::Mat(1, 32, CV_8U, bytes).clone();
    }
    return true;
}

bool WritePose(std::ostream& stream, const Sophus::SE3f& pose) {
    const Eigen::Matrix4f matrix = pose.matrix();
    return WriteBytes(stream, matrix.data(), sizeof(float) * 16);
}

bool ReadPose(std::istream& stream, Sophus::SE3f* pose) {
    if (!pose) return false;
    Eigen::Matrix4f matrix;
    if (!ReadBytes(stream, matrix.data(), sizeof(float) * 16) ||
        !matrix.allFinite()) return false;
    *pose = Sophus::SE3f(matrix.block<3, 3>(0, 0),
                         matrix.block<3, 1>(0, 3));
    return true;
}

bool WriteLocalObservation(std::ostream& stream,
                           const LocalVisualFeatureObservation& value) {
    const uint8_t flags =
        (value.has_camera_center ? 1 : 0) |
        (value.has_projection_geometry ? 2 : 0) |
        (value.has_fixed_map_camera_pose ? 4 : 0);
    const int32_t frame = value.frame_index;
    const int32_t anchorAge = value.anchor_age_frames;
    const uint8_t origin = value.observation_origin;
    const uint8_t geometry = static_cast<uint8_t>(value.geometry_source);
    const uint64_t track = value.track_id;
    const uint32_t triangulation = value.triangulation_observations;
    return WriteBytes(stream, value.local_position.data(), sizeof(float) * 3) &&
           WriteBytes(stream, value.local_camera_center.data(), sizeof(float) * 3) &&
           WriteBytes(stream, value.pixel.data(), sizeof(float) * 2) &&
           WriteBytes(stream, value.local_from_camera_rotation.data(), sizeof(float) * 9) &&
           WriteBytes(stream, value.fixed_map_camera_center.data(), sizeof(float) * 3) &&
           WriteBytes(stream, value.fixed_map_from_camera_rotation.data(), sizeof(float) * 9) &&
           WriteDescriptor(stream, value.descriptor) &&
           WritePod(stream, value.timestamp) && WritePod(stream, frame) &&
           WritePod(stream, value.source_id) && WritePod(stream, origin) &&
           WritePod(stream, track) && WritePod(stream, anchorAge) &&
           WritePod(stream, triangulation) &&
           WritePod(stream, value.local_position_uncertainty_m) &&
           WritePod(stream, flags) && WritePod(stream, geometry);
}

bool ReadLocalObservation(std::istream& stream,
                          LocalVisualFeatureObservation* value) {
    if (!value) return false;
    int32_t frame = -1;
    int32_t anchorAge = -1;
    uint8_t origin = 0;
    uint8_t geometry = 0;
    uint64_t track = kInvalidVisualTrackId;
    uint32_t triangulation = 0;
    uint8_t flags = 0;
    if (!ReadBytes(stream, value->local_position.data(), sizeof(float) * 3) ||
        !ReadBytes(stream, value->local_camera_center.data(), sizeof(float) * 3) ||
        !ReadBytes(stream, value->pixel.data(), sizeof(float) * 2) ||
        !ReadBytes(stream, value->local_from_camera_rotation.data(), sizeof(float) * 9) ||
        !ReadBytes(stream, value->fixed_map_camera_center.data(), sizeof(float) * 3) ||
        !ReadBytes(stream, value->fixed_map_from_camera_rotation.data(), sizeof(float) * 9) ||
        !ReadDescriptor(stream, &value->descriptor) ||
        !ReadPod(stream, &value->timestamp) || !ReadPod(stream, &frame) ||
        !ReadPod(stream, &value->source_id) || !ReadPod(stream, &origin) ||
        !ReadPod(stream, &track) || !ReadPod(stream, &anchorAge) ||
        !ReadPod(stream, &triangulation) ||
        !ReadPod(stream, &value->local_position_uncertainty_m) ||
        !ReadPod(stream, &flags) || !ReadPod(stream, &geometry) || flags > 7) {
        return false;
    }
    if (geometry > static_cast<uint8_t>(VisualObservationGeometrySource::DEPTH_MEASUREMENT)) {
        return false;
    }
    value->frame_index = frame;
    value->anchor_age_frames = anchorAge;
    value->observation_origin = origin;
    value->track_id = track;
    value->triangulation_observations = triangulation;
    value->has_camera_center = (flags & 1) != 0;
    value->has_projection_geometry = (flags & 2) != 0;
    value->has_fixed_map_camera_pose = (flags & 4) != 0;
    value->geometry_source = static_cast<VisualObservationGeometrySource>(geometry);
    return value->local_position.allFinite() && value->pixel.allFinite();
}

bool WriteFinalizedObservation(std::ostream& stream,
                               const VisualFeatureObservation& value) {
    const int32_t frame = value.frame_index;
    const int32_t anchorAge = value.anchor_age_frames;
    const uint8_t flags = (value.has_camera_center ? 1 : 0) |
                          (value.has_projection_geometry ? 2 : 0);
    const uint8_t geometry = static_cast<uint8_t>(value.geometry_source);
    return WriteBytes(stream, value.position.data(), sizeof(float) * 3) &&
           WriteBytes(stream, value.camera_center.data(), sizeof(float) * 3) &&
           WriteBytes(stream, value.pixel.data(), sizeof(float) * 2) &&
           WriteBytes(stream, value.map_from_camera_rotation.data(),
                      sizeof(float) * 9) &&
           WriteDescriptor(stream, value.descriptor) &&
           WritePod(stream, value.timestamp) && WritePod(stream, frame) &&
           WritePod(stream, value.source_id) &&
           WritePod(stream, value.observation_origin) &&
           WritePod(stream, value.track_id) &&
           WritePod(stream, value.bridge_generation) &&
           WritePod(stream, value.segment_id) && WritePod(stream, anchorAge) &&
           WritePod(stream, value.triangulation_observations) &&
           WritePod(stream, value.local_position_uncertainty_m) &&
           WritePod(stream, value.bridge_translation_uncertainty_m) &&
           WritePod(stream, value.bridge_rotation_uncertainty_m) &&
           WritePod(stream, value.position_uncertainty_m) &&
           WritePod(stream, flags) && WritePod(stream, geometry);
}

bool ReadFinalizedObservation(std::istream& stream,
                              VisualFeatureObservation* value) {
    if (!value) return false;
    int32_t frame = -1;
    int32_t anchorAge = -1;
    uint8_t flags = 0;
    uint8_t geometry = 0;
    if (!ReadBytes(stream, value->position.data(), sizeof(float) * 3) ||
        !ReadBytes(stream, value->camera_center.data(), sizeof(float) * 3) ||
        !ReadBytes(stream, value->pixel.data(), sizeof(float) * 2) ||
        !ReadBytes(stream, value->map_from_camera_rotation.data(),
                   sizeof(float) * 9) ||
        !ReadDescriptor(stream, &value->descriptor) ||
        !ReadPod(stream, &value->timestamp) || !ReadPod(stream, &frame) ||
        !ReadPod(stream, &value->source_id) ||
        !ReadPod(stream, &value->observation_origin) ||
        !ReadPod(stream, &value->track_id) ||
        !ReadPod(stream, &value->bridge_generation) ||
        !ReadPod(stream, &value->segment_id) ||
        !ReadPod(stream, &anchorAge) ||
        !ReadPod(stream, &value->triangulation_observations) ||
        !ReadPod(stream, &value->local_position_uncertainty_m) ||
        !ReadPod(stream, &value->bridge_translation_uncertainty_m) ||
        !ReadPod(stream, &value->bridge_rotation_uncertainty_m) ||
        !ReadPod(stream, &value->position_uncertainty_m) ||
        !ReadPod(stream, &flags) || !ReadPod(stream, &geometry) || flags > 3 ||
        geometry > static_cast<uint8_t>(
                       VisualObservationGeometrySource::DEPTH_MEASUREMENT)) {
        return false;
    }
    value->frame_index = frame;
    value->anchor_age_frames = anchorAge;
    value->has_camera_center = (flags & 1) != 0;
    value->has_projection_geometry = (flags & 2) != 0;
    value->geometry_source =
        static_cast<VisualObservationGeometrySource>(geometry);
    return value->position.allFinite() && value->pixel.allFinite() &&
           value->map_from_camera_rotation.allFinite() &&
           std::isfinite(value->timestamp);
}

bool WriteFeature(std::ostream& stream, const ExplorationSubmapFeature& value) {
    const int32_t octave = value.octave;
    const uint8_t hasPosition = value.has_local_position ? 1 : 0;
    return WriteBytes(stream, value.pixel.data(), sizeof(float) * 2) &&
           WriteBytes(stream, value.local_position.data(), sizeof(float) * 3) &&
           WriteDescriptor(stream, value.descriptor) &&
           WritePod(stream, value.track_id) && WritePod(stream, octave) &&
           WritePod(stream, hasPosition);
}

bool ReadFeature(std::istream& stream, ExplorationSubmapFeature* value) {
    if (!value) return false;
    int32_t octave = -1;
    uint8_t hasPosition = 0;
    if (!ReadBytes(stream, value->pixel.data(), sizeof(float) * 2) ||
        !ReadBytes(stream, value->local_position.data(), sizeof(float) * 3) ||
        !ReadDescriptor(stream, &value->descriptor) ||
        !ReadPod(stream, &value->track_id) || !ReadPod(stream, &octave) ||
        !ReadPod(stream, &hasPosition) || hasPosition > 1) return false;
    value->octave = octave;
    value->has_local_position = hasPosition != 0;
    return value->pixel.allFinite() && value->local_position.allFinite();
}

bool ValidCount(uint32_t count) { return count <= 5000000u; }

}  // namespace

bool ExplorationSubmap::SetFinalizedUpdateCandidate(
    std::size_t referenceFeatureCount,
    uint64_t referencePrefixFingerprint,
    VisualFeatureObservationVector observations,
    std::string* error) {
    if (referenceFeatureCount == 0) {
        if (error) *error = "finalized candidate has no reference features";
        return false;
    }
    for (VisualFeatureObservation& observation : observations) {
        if (!observation.position.allFinite() ||
            !observation.pixel.allFinite() ||
            !observation.map_from_camera_rotation.allFinite() ||
            !std::isfinite(observation.timestamp) ||
            observation.frame_index < 0 || !ValidDescriptor(observation.descriptor)) {
            if (error) *error = "invalid finalized update observation";
            return false;
        }
        observation.descriptor = observation.descriptor.reshape(1, 1).clone();
    }
    mReferenceFeatureCount = referenceFeatureCount;
    mReferencePrefixFingerprint = referencePrefixFingerprint;
    mFinalizedUpdateCandidate = std::move(observations);
    mHasFinalizedUpdateCandidate = true;
    if (error) error->clear();
    return true;
}

bool ExplorationSubmap::AddFrame(ExplorationSubmapFrame frame,
                                  std::string* error) {
    if (frame.frame_index < 0 || !std::isfinite(frame.timestamp) ||
        !frame.map_from_local.matrix().allFinite() ||
        !std::isfinite(frame.map_from_local_scale) ||
        frame.map_from_local_scale <= 0.0f ||
        (frame.pose_valid && !frame.camera_from_local.matrix().allFinite()) ||
        (frame.has_anchor &&
         (!frame.prior_camera_from_map.matrix().allFinite() ||
          frame.anchor_inliers < 0 ||
          !std::isfinite(frame.anchor_reprojection_rmse_px) ||
          frame.anchor_reprojection_rmse_px < 0.0f)) ||
        (frame.velocity_valid && !frame.velocity.allFinite()) ||
        (frame.imu_bias_valid &&
         (!std::isfinite(frame.imu_bias.bax) ||
          !std::isfinite(frame.imu_bias.bay) ||
          !std::isfinite(frame.imu_bias.baz) ||
          !std::isfinite(frame.imu_bias.bwx) ||
          !std::isfinite(frame.imu_bias.bwy) ||
          !std::isfinite(frame.imu_bias.bwz)))) {
        if (error) *error = "invalid exploration frame";
        return false;
    }
    if (!frame.pose_valid) frame.camera_from_local = Sophus::SE3f();
    if (frame.has_anchor && !frame.prior_camera_from_map.matrix().allFinite()) {
        if (error) *error = "invalid exploration anchor";
        return false;
    }
    for (const ExplorationSubmapFeature& feature : frame.features) {
        if (!feature.pixel.allFinite() ||
            (feature.has_local_position && !feature.local_position.allFinite()) ||
            !ValidDescriptor(feature.descriptor)) {
            if (error) *error = "invalid exploration feature";
            return false;
        }
    }
    for (const LocalVisualFeatureObservation& observation : frame.observations) {
        if (!observation.local_position.allFinite() ||
            !ValidDescriptor(observation.descriptor)) {
            if (error) *error = "invalid exploration observation";
            return false;
        }
    }
    for (const IMU::Point& sample : frame.imu_samples) {
        if (!sample.a.allFinite() || !sample.w.allFinite() ||
            !std::isfinite(sample.t)) {
            if (error) *error = "invalid exploration IMU sample";
            return false;
        }
    }
    for (ExplorationSubmapFeature& feature : frame.features) {
        feature.descriptor = feature.descriptor.reshape(1, 1).clone();
    }
    for (LocalVisualFeatureObservation& observation : frame.observations) {
        observation.descriptor = observation.descriptor.reshape(1, 1).clone();
    }
    mFrames.push_back(std::move(frame));
    if (error) error->clear();
    return true;
}

ExplorationSubmapReport ExplorationSubmap::Report() const {
    ExplorationSubmapReport report;
    report.frames = mFrames.size();
    std::set<uint64_t> generations;
    for (const ExplorationSubmapFrame& frame : mFrames) {
        report.pose_valid_frames += frame.pose_valid ? 1u : 0u;
        report.anchored_frames += frame.has_anchor ? 1u : 0u;
        report.metric_ready_frames += frame.metric_ready ? 1u : 0u;
        report.map_update_eligible_frames += frame.map_update_eligible ? 1u : 0u;
        report.features += frame.features.size();
        report.observations += frame.observations.size();
        report.imu_samples += frame.imu_samples.size();
        generations.insert(frame.bridge_generation);
    }
    report.map_generations = generations.size();
    return report;
}

bool ExplorationSubmap::EvaluateBridges(
    const GlobalAnchorConfig& config,
    ExplorationSubmapBridgeResultVector* output,
    std::string* error) const {
    if (!output) {
        if (error) *error = "exploration bridge output is null";
        return false;
    }

    output->clear();
    if (mFrames.empty()) {
        if (error) error->clear();
        return true;
    }

    // A bridge estimate is meaningful only inside one coordinate generation.
    // Keep groups contiguous as well as keyed: if the same map/revision is
    // revisited after another generation, the two visits must not be merged.
    struct GroupKey {
        uint64_t map_id = 0;
        uint64_t coordinate_revision = 0;
        uint64_t bridge_generation = 0;
    };

    auto sameKey = [](const GroupKey& left, const GroupKey& right) {
        return left.map_id == right.map_id &&
               left.coordinate_revision == right.coordinate_revision &&
               left.bridge_generation == right.bridge_generation;
    };

    std::size_t groupBegin = 0;
    GroupKey key{mFrames.front().map_id,
                 mFrames.front().coordinate_revision,
                 mFrames.front().bridge_generation};

    const auto finalize = [&](std::size_t begin, std::size_t end,
                              const GroupKey& groupKey) {
        ExplorationSubmapBridgeResult result;
        result.map_id = groupKey.map_id;
        result.coordinate_revision = groupKey.coordinate_revision;
        result.bridge_generation = groupKey.bridge_generation;
        result.first_frame_slot = begin;
        result.last_frame_slot = end;
        result.frames = end >= begin ? end - begin + 1 : 0;
        if (result.frames > 0) {
            result.first_frame_index = mFrames[begin].frame_index;
            result.last_frame_index = mFrames[end].frame_index;
        }

        GlobalAnchorEstimator estimator(config);
        for (std::size_t index = begin; index <= end; ++index) {
            const ExplorationSubmapFrame& frame = mFrames[index];
            if (!frame.pose_valid || !frame.metric_ready ||
                !frame.has_anchor) {
                estimator.Tick();
                continue;
            }
            ++result.anchor_frames;
            GlobalAnchorObservation observation;
            observation.prior_camera_from_map = frame.prior_camera_from_map;
            observation.slam_camera_from_local = frame.camera_from_local;
            observation.inliers = frame.anchor_inliers;
            observation.reprojection_rmse_px =
                frame.anchor_reprojection_rmse_px;
            observation.frame_index = frame.frame_index;
            observation.timestamp = frame.timestamp;
            GlobalAnchorUpdate update;
            if (estimator.AddAnchor(observation, &update)) {
                ++result.accepted_anchors;
            } else {
                ++result.rejected_anchors;
                if (!update.rejection_reason.empty()) {
                    result.last_rejection_reason = update.rejection_reason;
                }
            }
        }

        result.valid = estimator.Valid();
        result.stable = estimator.Stable();
        result.scale_observable = estimator.ScaleObservable();
        result.scale_validated = estimator.ScaleValidated();
        result.estimator_generation = estimator.Generation();
        result.estimator_window_size = estimator.WindowSize();
        result.translation_rmse_m = estimator.TranslationRmseM();
        result.rotation_rmse_deg = estimator.RotationRmseDeg();
        result.estimated_scale = estimator.EstimatedScale();
        result.scale_mad = estimator.ScaleMad();
        result.similarity_fit_valid = estimator.SimilarityFitValid();
        result.similarity_scale = estimator.SimilarityScale();
        result.similarity_rmse_m = estimator.SimilarityRmseM();
        if (result.valid) {
            result.map_from_local = estimator.MapFromLocal();
            result.map_from_local_scale = 1.0f;
            if (result.scale_validated && result.similarity_fit_valid) {
                result.map_from_local = estimator.SimilarityMapFromLocal();
                result.map_from_local_scale = estimator.MapFromLocalScale();
            }
        }
        output->push_back(std::move(result));
    };

    for (std::size_t index = 1; index < mFrames.size(); ++index) {
        const ExplorationSubmapFrame& frame = mFrames[index];
        const GroupKey frameKey{frame.map_id, frame.coordinate_revision,
                                frame.bridge_generation};
        if (!sameKey(key, frameKey)) {
            finalize(groupBegin, index - 1, key);
            groupBegin = index;
            key = frameKey;
        }
    }
    finalize(groupBegin, mFrames.size() - 1, key);
    if (error) error->clear();
    return true;
}

bool ExplorationSubmap::EvaluateBridges(
    const GlobalAnchorConfig& config,
    const ExplorationSubmapFinalPoseVector& finalizedPoses,
    ExplorationSubmapBridgeResultVector* output,
    std::string* error,
    double timestampTolerance) const {
    if (!output) {
        if (error) *error = "exploration bridge output is null";
        return false;
    }
    if (!std::isfinite(timestampTolerance) || timestampTolerance <= 0.0) {
        if (error) *error = "invalid finalized pose timestamp tolerance";
        return false;
    }
    if (mFrames.empty()) {
        output->clear();
        if (error) error->clear();
        return true;
    }

    // Work on a value copy. The archive remains an exact record of the
    // online run, while the bridge estimator below sees the latest backend
    // poses after LocalMapping/LoopClosing/BA have finished.
    ExplorationSubmap patched = *this;
    std::vector<uint8_t> poseStatus(mFrames.size(), 0);
    std::vector<std::size_t> poseOrder;
    poseOrder.reserve(finalizedPoses.size());
    for (std::size_t index = 0; index < finalizedPoses.size(); ++index) {
        if (std::isfinite(finalizedPoses[index].timestamp)) {
            poseOrder.push_back(index);
        }
    }
    std::sort(poseOrder.begin(), poseOrder.end(),
              [&finalizedPoses](std::size_t left, std::size_t right) {
                  return finalizedPoses[left].timestamp <
                         finalizedPoses[right].timestamp;
              });
    // status: 1 = matched, 2 = no timestamp match, 3 = lost/non-finite,
    // 4 = matching pose belongs to another Atlas map.
    for (std::size_t index = 0; index < patched.mFrames.size(); ++index) {
        ExplorationSubmapFrame& frame = patched.mFrames[index];
        const ExplorationSubmapFinalPose* best = nullptr;
        double bestDistance = std::numeric_limits<double>::infinity();
        if (!std::isfinite(frame.timestamp) || poseOrder.empty()) {
            frame.pose_valid = false;
            poseStatus[index] = 2;
            continue;
        }
        const auto lower = std::lower_bound(
            poseOrder.begin(), poseOrder.end(), frame.timestamp,
            [&finalizedPoses](std::size_t poseIndex, double timestamp) {
                return finalizedPoses[poseIndex].timestamp < timestamp;
            });
        const auto consider = [&](decltype(lower) candidateIt) {
            if (candidateIt == poseOrder.end()) return;
            const ExplorationSubmapFinalPose& candidate =
                finalizedPoses[*candidateIt];
            const double distance =
                std::abs(candidate.timestamp - frame.timestamp);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = &candidate;
            }
        };
        consider(lower);
        if (lower != poseOrder.begin()) {
            consider(lower - 1);
        }
        if (!best || bestDistance > timestampTolerance) {
            frame.pose_valid = false;
            poseStatus[index] = 2;
            continue;
        }
        if (best->lost || !best->camera_from_world.matrix().allFinite()) {
            frame.pose_valid = false;
            poseStatus[index] = 3;
            continue;
        }
        if (static_cast<uint64_t>(best->map_id) != frame.map_id) {
            frame.pose_valid = false;
            poseStatus[index] = 4;
            continue;
        }
        frame.camera_from_local = best->camera_from_world;
        frame.pose_valid = true;
        poseStatus[index] = 1;
    }

    if (!patched.EvaluateBridges(config, output, error)) return false;
    for (ExplorationSubmapBridgeResult& result : *output) {
        for (std::size_t index = result.first_frame_slot;
             index <= result.last_frame_slot && index < poseStatus.size();
             ++index) {
            switch (poseStatus[index]) {
                case 1: ++result.finalized_pose_matches; break;
                case 2: ++result.finalized_pose_misses; break;
                case 3: ++result.finalized_pose_lost; break;
                case 4: ++result.finalized_pose_wrong_map; break;
                default: break;
            }
        }
    }
    if (error) error->clear();
    return true;
}

bool ExplorationSubmap::BuildFinalizedObservations(
    const GlobalAnchorConfig& config,
    const ExplorationSubmapFinalPoseVector& finalizedPoses,
    const ExplorationSubmapFinalLandmarkVector& finalizedLandmarks,
    VisualFeatureObservationVector* output,
    ExplorationSubmapObservationReport* report,
    std::string* error,
    double timestampTolerance) const {
    if (!output) {
        if (error) *error = "finalized observation output is null";
        return false;
    }
    if (!std::isfinite(timestampTolerance) || timestampTolerance <= 0.0) {
        if (error) *error = "invalid finalized pose timestamp tolerance";
        return false;
    }
    output->clear();
    ExplorationSubmapObservationReport localReport;
    localReport.input_frames = mFrames.size();
    if (mFrames.empty()) {
        if (report) *report = localReport;
        if (error) error->clear();
        return true;
    }

    ExplorationSubmapBridgeResultVector bridges;
    if (!EvaluateBridges(config, finalizedPoses, &bridges, error,
                         timestampTolerance)) {
        return false;
    }
    std::unordered_map<uint64_t, const ExplorationSubmapFinalLandmark*>
        landmarks;
    landmarks.reserve(finalizedLandmarks.size());
    for (const ExplorationSubmapFinalLandmark& landmark : finalizedLandmarks) {
        if (landmark.id == kInvalidVisualTrackId ||
            !landmark.position.allFinite()) {
            continue;
        }
        landmarks[landmark.id] = &landmark;
    }
    std::vector<std::size_t> poseOrder;
    poseOrder.reserve(finalizedPoses.size());
    for (std::size_t index = 0; index < finalizedPoses.size(); ++index) {
        if (std::isfinite(finalizedPoses[index].timestamp)) {
            poseOrder.push_back(index);
        }
    }
    std::sort(poseOrder.begin(), poseOrder.end(),
              [&finalizedPoses](std::size_t left, std::size_t right) {
                  return finalizedPoses[left].timestamp <
                         finalizedPoses[right].timestamp;
              });
    const auto FindPose = [&](double timestamp)
        -> const ExplorationSubmapFinalPose* {
        if (!std::isfinite(timestamp) || poseOrder.empty()) return nullptr;
        const auto right = std::lower_bound(
            poseOrder.begin(), poseOrder.end(), timestamp,
            [&finalizedPoses](std::size_t index, double value) {
                return finalizedPoses[index].timestamp < value;
            });
        const ExplorationSubmapFinalPose* best = nullptr;
        double bestDistance = std::numeric_limits<double>::infinity();
        const auto Consider = [&](decltype(right) candidate) {
            if (candidate == poseOrder.end()) return;
            const ExplorationSubmapFinalPose& pose =
                finalizedPoses[*candidate];
            const double distance = std::abs(pose.timestamp - timestamp);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = &pose;
            }
        };
        Consider(right);
        if (right != poseOrder.begin()) Consider(right - 1);
        return best && bestDistance <= timestampTolerance ? best : nullptr;
    };
    for (const ExplorationSubmapBridgeResult& bridge : bridges) {
        if (bridge.valid) ++localReport.valid_bridge_groups;
        if (bridge.stable) ++localReport.stable_bridge_groups;
        if (!bridge.stable || bridge.last_frame_slot < bridge.first_frame_slot) {
            continue;
        }

        const float rotationRad = bridge.rotation_rmse_deg *
            3.14159265358979323846f / 180.0f;
        const float scale = std::isfinite(bridge.map_from_local_scale) &&
                bridge.map_from_local_scale > 0.0f
            ? bridge.map_from_local_scale : 1.0f;
        for (std::size_t slot = bridge.first_frame_slot;
             slot <= bridge.last_frame_slot && slot < mFrames.size(); ++slot) {
            const ExplorationSubmapFrame& frame = mFrames[slot];
            // A finalized bridge can span frames recorded before VI has a
            // metric scale. Their local MapPoints cannot be transformed into
            // the persistent map reliably, even after later anchors make the
            // group stable.
            if (!frame.metric_ready) continue;
            const ExplorationSubmapFinalPose* pose = FindPose(frame.timestamp);
            if (!pose || pose->lost ||
                !pose->camera_from_world.matrix().allFinite() ||
                static_cast<uint64_t>(pose->map_id) != frame.map_id) {
                continue;
            }
            ++localReport.stable_frames;
            const Sophus::SE3f localFromCamera = pose->camera_from_world.inverse();
            const Eigen::Vector3f localCameraCenter =
                localFromCamera.translation();
            if (!localCameraCenter.allFinite()) continue;
            const Eigen::Matrix3f localFromCameraRotation =
                localFromCamera.rotationMatrix();
            if (!localFromCameraRotation.allFinite()) continue;

            for (const LocalVisualFeatureObservation& cached : frame.observations) {
                ++localReport.input_observations;
                if (cached.track_id == kInvalidVisualTrackId ||
                    cached.geometry_source !=
                        VisualObservationGeometrySource::TRIANGULATED_MAP_POINT ||
                    !cached.pixel.allFinite() ||
                    !ValidDescriptor(cached.descriptor)) {
                    ++localReport.rejected_geometry;
                    continue;
                }
                const auto landmark = landmarks.find(cached.track_id);
                if (landmark == landmarks.end()) {
                    ++localReport.missing_final_landmarks;
                    continue;
                }
                const Eigen::Vector3f mapPosition =
                    scale * (bridge.map_from_local.rotationMatrix() *
                             landmark->second->position) +
                    bridge.map_from_local.translation();
                const Eigen::Vector3f mapCameraCenter =
                    scale * (bridge.map_from_local.rotationMatrix() *
                             localCameraCenter) +
                    bridge.map_from_local.translation();
                const Eigen::Matrix3f mapFromCameraRotation =
                    bridge.map_from_local.rotationMatrix() *
                    localFromCameraRotation;
                if (!mapPosition.allFinite() || !mapCameraCenter.allFinite() ||
                    !mapFromCameraRotation.allFinite()) {
                    ++localReport.rejected_geometry;
                    continue;
                }
                VisualFeatureObservation observation;
                observation.position = mapPosition;
                observation.camera_center = mapCameraCenter;
                observation.pixel = cached.pixel;
                observation.map_from_camera_rotation = mapFromCameraRotation;
                observation.descriptor = cached.descriptor.clone();
                observation.timestamp = cached.timestamp;
                observation.frame_index = cached.frame_index;
                observation.source_id = cached.source_id;
                observation.observation_origin = static_cast<uint8_t>(
                    VisualObservationOrigin::STABLE_BRIDGE);
                observation.track_id = cached.track_id;
                observation.bridge_generation = bridge.bridge_generation;
                observation.segment_id = bridge.first_frame_slot + 1;
                observation.anchor_age_frames = cached.anchor_age_frames;
                observation.triangulation_observations =
                    landmark->second->observations;
                observation.local_position_uncertainty_m =
                    cached.local_position_uncertainty_m;
                observation.bridge_translation_uncertainty_m =
                    bridge.translation_rmse_m;
                observation.bridge_rotation_uncertainty_m =
                    scale * landmark->second->position.norm() * rotationRad;
                const float localUncertainty =
                    cached.local_position_uncertainty_m >= 0.0f
                    ? scale * cached.local_position_uncertainty_m : -1.0f;
                // Keep this diagnostic in local-map units; the combined
                // position sigma below is expressed in the map frame.
                observation.position_uncertainty_m =
                    CombineIndependentPositionUncertaintyM(
                        CombineIndependentPositionUncertaintyM(
                            localUncertainty,
                            observation.bridge_translation_uncertainty_m),
                        observation.bridge_rotation_uncertainty_m);
                observation.has_camera_center = true;
                observation.has_projection_geometry = true;
                observation.geometry_source =
                    VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
                output->push_back(std::move(observation));
                ++localReport.output_observations;
            }
        }
    }
    if (report) *report = localReport;
    if (error) error->clear();
    return true;
}

bool ExplorationSubmap::SaveAtomic(const std::string& path,
                                    std::string* error) const {
    if (path.empty()) {
        if (error) *error = "exploration submap path is empty";
        return false;
    }
    if (mFrames.size() > std::numeric_limits<uint32_t>::max() ||
        mFinalizedUpdateCandidate.size() >
            std::numeric_limits<uint32_t>::max()) {
        if (error) *error = "exploration submap exceeds archive limits";
        return false;
    }
    fs::path output(path);
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    const std::string temporary = path + ".tmp";
    std::ofstream stream(temporary.c_str(), std::ios::binary | std::ios::trunc);
    if (!stream.is_open()) {
        if (error) *error = "cannot open exploration submap output: " + path;
        return false;
    }
    const uint32_t count = static_cast<uint32_t>(mFrames.size());
    bool ok = WriteBytes(stream, kMagic, sizeof(kMagic) - 1) &&
        WritePod(stream, kVersion) && WritePod(stream, count);
    for (const ExplorationSubmapFrame& frame : mFrames) {
        const int32_t frameIndex = frame.frame_index;
        const uint8_t flags =
            (frame.pose_valid ? 1 : 0) | (frame.metric_ready ? 2 : 0) |
            (frame.bridge_stable ? 4 : 0) | (frame.map_update_eligible ? 8 : 0) |
            (frame.has_anchor ? 16 : 0) | (frame.velocity_valid ? 32 : 0) |
            (frame.imu_bias_valid ? 64 : 0) |
            (frame.pose_jump_reset ? 128 : 0);
        const uint64_t mapId = frame.map_id;
        const uint32_t featureCount = static_cast<uint32_t>(frame.features.size());
        const uint32_t observationCount = static_cast<uint32_t>(frame.observations.size());
        const uint32_t imuCount = static_cast<uint32_t>(frame.imu_samples.size());
        ok = ok && WritePod(stream, frameIndex) && WritePod(stream, frame.timestamp) &&
            WritePod(stream, mapId) && WritePod(stream, frame.coordinate_revision) &&
            WritePod(stream, frame.visual_recovery_epoch) &&
            WritePod(stream, frame.bridge_generation) && WritePod(stream, flags) &&
            WritePose(stream, frame.camera_from_local) &&
            WritePose(stream, frame.map_from_local) &&
            WritePod(stream, frame.map_from_local_scale) &&
            WritePose(stream, frame.prior_camera_from_map) &&
            WriteBytes(stream, frame.velocity.data(), sizeof(float) * 3) &&
            WritePod(stream, frame.imu_bias.bax) && WritePod(stream, frame.imu_bias.bay) &&
            WritePod(stream, frame.imu_bias.baz) && WritePod(stream, frame.imu_bias.bwx) &&
            WritePod(stream, frame.imu_bias.bwy) && WritePod(stream, frame.imu_bias.bwz) &&
            WritePod(stream, frame.anchor_inliers) &&
            WritePod(stream, frame.anchor_reprojection_rmse_px) &&
            WritePod(stream, featureCount) && WritePod(stream, observationCount) &&
            WritePod(stream, imuCount);
        if (!ok) break;
        for (const ExplorationSubmapFeature& feature : frame.features)
            ok = ok && WriteFeature(stream, feature);
        for (const LocalVisualFeatureObservation& observation : frame.observations)
            ok = ok && WriteLocalObservation(stream, observation);
        for (const IMU::Point& sample : frame.imu_samples) {
            ok = ok && WriteBytes(stream, sample.a.data(), sizeof(float) * 3) &&
                WriteBytes(stream, sample.w.data(), sizeof(float) * 3) &&
                WritePod(stream, sample.t);
        }
        if (!ok) break;
    }
    const uint8_t hasFinalizedCandidate =
        mHasFinalizedUpdateCandidate ? 1 : 0;
    const uint64_t referenceFeatureCount =
        static_cast<uint64_t>(mReferenceFeatureCount);
    const uint32_t finalizedObservationCount = static_cast<uint32_t>(
        mFinalizedUpdateCandidate.size());
    ok = ok && WritePod(stream, hasFinalizedCandidate) &&
         WritePod(stream, referenceFeatureCount) &&
         WritePod(stream, mReferencePrefixFingerprint) &&
         WritePod(stream, finalizedObservationCount);
    for (const VisualFeatureObservation& observation :
         mFinalizedUpdateCandidate) {
        ok = ok && WriteFinalizedObservation(stream, observation);
        if (!ok) break;
    }
    stream.flush();
    stream.close();
    if (!ok || !stream.good()) {
        fs::remove(temporary);
        if (error) *error = "failed while writing exploration submap: " + path;
        return false;
    }
    boost::system::error_code ec;
    fs::rename(temporary, output, ec);
    if (ec) {
        fs::remove(output, ec);
        fs::rename(temporary, output, ec);
    }
    if (ec) {
        fs::remove(temporary);
        if (error) *error = "cannot publish exploration submap: " + ec.message();
        return false;
    }
    if (error) error->clear();
    return true;
}

bool ExplorationSubmap::Load(const std::string& path,
                             ExplorationSubmap* output,
                             std::string* error) {
    if (!output) {
        if (error) *error = "exploration submap output is null";
        return false;
    }
    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream.is_open()) {
        if (error) *error = "cannot open exploration submap: " + path;
        return false;
    }
    char magic[sizeof(kMagic) - 1] = {};
    uint32_t version = 0;
    uint32_t count = 0;
    if (!ReadBytes(stream, magic, sizeof(magic)) ||
        std::memcmp(magic, kMagic, sizeof(magic)) != 0 ||
        !ReadPod(stream, &version) || version < kOldestReadableVersion ||
        version > kVersion ||
        !ReadPod(stream, &count) || !ValidCount(count)) {
        if (error) *error = "invalid exploration submap header";
        return false;
    }
    ExplorationSubmap loaded;
    loaded.mFrames.reserve(count);
    for (uint32_t index = 0; index < count; ++index) {
        ExplorationSubmapFrame frame;
        int32_t frameIndex = -1;
        uint64_t mapId = 0;
        uint8_t flags = 0;
        uint32_t featureCount = 0, observationCount = 0, imuCount = 0;
        if (!ReadPod(stream, &frameIndex) || !ReadPod(stream, &frame.timestamp) ||
            !ReadPod(stream, &mapId) || !ReadPod(stream, &frame.coordinate_revision) ||
            !ReadPod(stream, &frame.visual_recovery_epoch) ||
            !ReadPod(stream, &frame.bridge_generation) || !ReadPod(stream, &flags) ||
            (version < 3 && (flags & 128u) != 0) ||
            !ReadPose(stream, &frame.camera_from_local) ||
            !ReadPose(stream, &frame.map_from_local) ||
            !ReadPod(stream, &frame.map_from_local_scale) ||
            !ReadPose(stream, &frame.prior_camera_from_map) ||
            !ReadBytes(stream, frame.velocity.data(), sizeof(float) * 3) ||
            !ReadPod(stream, &frame.imu_bias.bax) || !ReadPod(stream, &frame.imu_bias.bay) ||
            !ReadPod(stream, &frame.imu_bias.baz) || !ReadPod(stream, &frame.imu_bias.bwx) ||
            !ReadPod(stream, &frame.imu_bias.bwy) || !ReadPod(stream, &frame.imu_bias.bwz) ||
            !ReadPod(stream, &frame.anchor_inliers) ||
            !ReadPod(stream, &frame.anchor_reprojection_rmse_px) ||
            !ReadPod(stream, &featureCount) || !ReadPod(stream, &observationCount) ||
            !ReadPod(stream, &imuCount) || !ValidCount(featureCount) ||
            !ValidCount(observationCount) || !ValidCount(imuCount)) {
            if (error) *error = "invalid exploration submap frame";
            return false;
        }
        frame.frame_index = frameIndex;
        frame.map_id = mapId;
        frame.pose_valid = (flags & 1) != 0;
        frame.metric_ready = (flags & 2) != 0;
        frame.bridge_stable = (flags & 4) != 0;
        frame.map_update_eligible = (flags & 8) != 0;
        frame.has_anchor = (flags & 16) != 0;
        frame.velocity_valid = (flags & 32) != 0;
        frame.imu_bias_valid = (flags & 64) != 0;
        frame.pose_jump_reset = version >= 3 && (flags & 128u) != 0;
        frame.features.resize(featureCount);
        frame.observations.resize(observationCount);
        frame.imu_samples.clear();
        frame.imu_samples.reserve(imuCount);
        for (ExplorationSubmapFeature& feature : frame.features) {
            if (!ReadFeature(stream, &feature)) {
                if (error) *error = "invalid exploration feature";
                return false;
            }
        }
        for (LocalVisualFeatureObservation& observation : frame.observations) {
            if (!ReadLocalObservation(stream, &observation)) {
                if (error) *error = "invalid exploration observation";
                return false;
            }
        }
        for (uint32_t imuIndex = 0; imuIndex < imuCount; ++imuIndex) {
            IMU::Point sample(0.0f, 0.0f, 0.0f,
                              0.0f, 0.0f, 0.0f, 0.0);
            if (!ReadBytes(stream, sample.a.data(), sizeof(float) * 3) ||
                !ReadBytes(stream, sample.w.data(), sizeof(float) * 3) ||
                !ReadPod(stream, &sample.t)) {
                if (error) *error = "invalid exploration IMU sample";
                return false;
            }
            frame.imu_samples.push_back(sample);
        }
        if (!loaded.AddFrame(std::move(frame), error)) return false;
    }
    if (version >= 2) {
        uint8_t hasCandidate = 0;
        uint64_t referenceFeatureCount = 0;
        uint64_t referenceFingerprint = 0;
        uint32_t observationCount = 0;
        if (!ReadPod(stream, &hasCandidate) || hasCandidate > 1 ||
            !ReadPod(stream, &referenceFeatureCount) ||
            referenceFeatureCount > std::numeric_limits<std::size_t>::max() ||
            !ReadPod(stream, &referenceFingerprint) ||
            !ReadPod(stream, &observationCount) ||
            !ValidCount(observationCount) ||
            (hasCandidate == 0 && observationCount != 0) ||
            (hasCandidate != 0 && referenceFeatureCount == 0)) {
            if (error) *error = "invalid finalized exploration candidate";
            return false;
        }
        if (hasCandidate != 0) {
            VisualFeatureObservationVector observations;
            observations.resize(observationCount);
            for (VisualFeatureObservation& observation : observations) {
                if (!ReadFinalizedObservation(stream, &observation)) {
                    if (error) *error = "invalid finalized update observation";
                    return false;
                }
            }
            if (!loaded.SetFinalizedUpdateCandidate(
                    static_cast<std::size_t>(referenceFeatureCount),
                    referenceFingerprint, std::move(observations), error)) {
                return false;
            }
        }
    }
    *output = std::move(loaded);
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
