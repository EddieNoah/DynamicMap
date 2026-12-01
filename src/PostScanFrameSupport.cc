#include "PostScanFrameSupport.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ORB_SLAM3 {
namespace {

bool Fail(PostScanFrameSupport::Result* result, std::string* error,
          const std::string& message) {
    if (result) *result = PostScanFrameSupport::Result();
    if (error) *error = message;
    return false;
}

bool ValidConfig(const PostScanFrameSupport::Config& config,
                 std::string* error) {
    if (config.minimum_verified_landmarks == 0 ||
        config.minimum_image_grid_cells == 0 ||
        config.image_grid_columns <= 0 || config.image_grid_rows <= 0 ||
        config.image_grid_columns > 64 || config.image_grid_rows > 64 ||
        config.minimum_image_grid_cells >
            static_cast<std::size_t>(config.image_grid_columns *
                                     config.image_grid_rows) ||
        (config.accepted_whole_map_alignment &&
         (config.minimum_local_landmarks < 12 ||
          config.minimum_local_image_grid_cells < 3 ||
          config.minimum_local_image_grid_cells >
              static_cast<std::size_t>(config.image_grid_columns *
                                       config.image_grid_rows))) ||
        !std::isfinite(config.maximum_reprojection_error_px) ||
        config.maximum_reprojection_error_px <= 0.0f ||
        !std::isfinite(config.minimum_positive_depth_m) ||
        config.minimum_positive_depth_m <= 0.0f ||
        !std::isfinite(config.pyramid_scale_factor) ||
        config.pyramid_scale_factor < 1.0f) {
        if (error) *error = "invalid post-scan frame-support configuration";
        return false;
    }
    return true;
}

}  // namespace

bool PostScanFrameSupport::Evaluate(
    const Sophus::SE3f& camera_from_local,
    const VisualCameraModel& camera,
    const LandmarkPositionMap& landmark_positions,
    const LocalVisualFeatureObservationVector& cached_observations,
    const VerifiedTrackSet& verified_local_track_ids,
    const Config& config,
    Result* result,
    std::string* error,
    const std::vector<int>* observation_octaves) {
    if (!result) return Fail(nullptr, error, "null frame-support result");
    *result = Result();
    if (!ValidConfig(config, error)) return false;
    if (!camera_from_local.matrix().allFinite()) {
        return Fail(result, error, "non-finite final camera pose");
    }
    if (!std::isfinite(camera.fx) || !std::isfinite(camera.fy) ||
        camera.fx <= 0.0f || camera.fy <= 0.0f ||
        !std::isfinite(camera.cx) || !std::isfinite(camera.cy)) {
        return Fail(result, error, "invalid camera intrinsics");
    }
    if (camera.width <= 0 || camera.height <= 0) {
        return Fail(result, error, "invalid camera image dimensions");
    }
    if (observation_octaves &&
        observation_octaves->size() != cached_observations.size()) {
        return Fail(result, error, "octave vector does not match observations");
    }

    result->observation_supported.assign(cached_observations.size(), 0);
    result->reprojection_error_px.assign(
        cached_observations.size(), std::numeric_limits<float>::quiet_NaN());

    // Track IDs are counted once.  When a frame contains duplicate cached
    // observations, keep the lowest-error observation as the representative
    // for image-grid coverage.  This prevents duplicate rows from creating
    // artificial frame support.
    struct BestObservation {
        std::size_t index = 0;
        float error = std::numeric_limits<float>::infinity();
        int cell = -1;
    };
    std::unordered_map<uint64_t, BestObservation> bestByTrack;
    std::unordered_set<uint64_t> seenTrackIds;
    std::unordered_set<int> cells;
    std::unordered_set<uint64_t> localTracks;
    std::unordered_set<int> localCells;
    const int cellColumns = config.image_grid_columns;
    const int cellRows = config.image_grid_rows;

    for (std::size_t index = 0; index < cached_observations.size(); ++index) {
        const LocalVisualFeatureObservation& observation =
            cached_observations[index];
        const auto markRejected = [&result]() {
            ++result->geometry_rejected_observations;
        };
        if (observation.track_id == kInvalidVisualTrackId) {
            ++result->missing_landmark_observations;
            markRejected();
            continue;
        }
        if (!seenTrackIds.insert(observation.track_id).second) {
            ++result->duplicate_track_observations;
        }
        const auto point = landmark_positions.find(observation.track_id);
        if (point == landmark_positions.end() || !point->second.allFinite()) {
            ++result->missing_landmark_observations;
            markRejected();
            continue;
        }
        const Eigen::Vector2f pixel = observation.pixel;
        if (!pixel.allFinite() || pixel.x() < 0.0f ||
            pixel.x() >= camera.width || pixel.y() < 0.0f ||
            pixel.y() >= camera.height) {
            ++result->bad_pixel_observations;
            markRejected();
            continue;
        }
        const Eigen::Vector3f cameraPoint =
            camera_from_local * point->second;
        if (!cameraPoint.allFinite() ||
            cameraPoint.z() <= config.minimum_positive_depth_m) {
            ++result->nonpositive_depth_observations;
            markRejected();
            continue;
        }
        const Eigen::Vector2f projected(
            camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx,
            camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy);
        if (!projected.allFinite() || projected.x() < 0.0f ||
            projected.x() >= camera.width || projected.y() < 0.0f ||
            projected.y() >= camera.height) {
            ++result->reprojection_rejected_observations;
            markRejected();
            continue;
        }
        const float pixelError = (projected - pixel).norm();
        result->reprojection_error_px[index] = pixelError;
        int octave = 0;
        if (observation_octaves) {
            octave = (*observation_octaves)[index];
            if (octave < -1 || octave > 30) {
                ++result->reprojection_rejected_observations;
                markRejected();
                continue;
            }
            octave = std::max(0, octave);
        }
        const float octaveScale = std::pow(
            config.pyramid_scale_factor, static_cast<float>(octave));
        const float normalizedError = pixelError / octaveScale;
        if (!std::isfinite(pixelError) || !std::isfinite(octaveScale) ||
            octaveScale <= 0.0f || !std::isfinite(normalizedError) ||
            normalizedError > config.maximum_reprojection_error_px) {
            ++result->reprojection_rejected_observations;
            markRejected();
            continue;
        }
        result->observation_supported[index] = 1;
        ++result->geometry_valid_observations;
        const int column = std::min(
            cellColumns - 1,
            std::max(0, static_cast<int>(
                std::floor(pixel.x() * cellColumns /
                           static_cast<float>(camera.width)))));
        const int row = std::min(
            cellRows - 1,
            std::max(0, static_cast<int>(
                std::floor(pixel.y() * cellRows /
                           static_cast<float>(camera.height)))));
        const int cell = row * cellColumns + column;
        localTracks.insert(observation.track_id);
        localCells.insert(cell);
        if (verified_local_track_ids.find(observation.track_id) ==
            verified_local_track_ids.end()) {
            continue;
        }
        auto existing = bestByTrack.find(observation.track_id);
        if (existing != bestByTrack.end()) {
            if (normalizedError < existing->second.error) {
                existing->second = BestObservation{index, normalizedError, cell};
            }
        } else {
            bestByTrack.emplace(observation.track_id,
                                BestObservation{index, normalizedError, cell});
        }
    }

    for (const auto& item : bestByTrack) {
        ++result->verified_landmarks;
        cells.insert(item.second.cell);
    }
    result->image_grid_cells = cells.size();
    result->local_landmarks = localTracks.size();
    result->local_image_grid_cells = localCells.size();
    result->frame_supported =
        result->verified_landmarks >= config.minimum_verified_landmarks &&
        result->image_grid_cells >= config.minimum_image_grid_cells;
    if (!result->frame_supported && config.accepted_whole_map_alignment &&
        result->local_landmarks >= config.minimum_local_landmarks &&
        result->local_image_grid_cells >= config.minimum_local_image_grid_cells) {
        result->frame_supported = true;
        result->supported_by_whole_map = true;
    }
    if (!result->frame_supported) {
        std::fill(result->observation_supported.begin(),
                  result->observation_supported.end(), 0);
    }
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
