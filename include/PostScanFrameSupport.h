#ifndef ORB_SLAM3_POST_SCAN_FRAME_SUPPORT_H
#define ORB_SLAM3_POST_SCAN_FRAME_SUPPORT_H

#include "SessionSubmap.h"
#include "VisualFeatureMap.h"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ORB_SLAM3 {

// Scan-end, value-only geometry audit for one locally tracked frame.  The
// audit deliberately consumes only final local SLAM values; it never reads a
// GT pose, a prior-map pose, or a Tracker object.
class PostScanFrameSupport {
public:
    using LandmarkPositionMap = std::unordered_map<uint64_t, Eigen::Vector3f>;
    using VerifiedTrackSet = std::unordered_set<uint64_t>;

    struct Config {
        std::size_t minimum_verified_landmarks = 6;
        std::size_t minimum_image_grid_cells = 3;
        int image_grid_columns = 4;
        int image_grid_rows = 4;
        float maximum_reprojection_error_px = 5.0f;
        float minimum_positive_depth_m = 1.0e-4f;
        float pyramid_scale_factor = 1.2f;
        // Caller may authorize expansion using an accepted metric whole-map
        // ICP. Local support still needs distinct tracks and image coverage.
        bool accepted_whole_map_alignment = false;
        std::size_t minimum_local_landmarks = 12;
        std::size_t minimum_local_image_grid_cells = 3;
    };

    struct Result {
        bool frame_supported = false;
        std::size_t verified_landmarks = 0;
        std::size_t image_grid_cells = 0;
        std::size_t local_landmarks = 0;
        std::size_t local_image_grid_cells = 0;
        bool supported_by_whole_map = false;
        std::size_t geometry_valid_observations = 0;
        std::size_t geometry_rejected_observations = 0;
        std::size_t duplicate_track_observations = 0;
        std::size_t missing_landmark_observations = 0;
        std::size_t bad_pixel_observations = 0;
        std::size_t nonpositive_depth_observations = 0;
        std::size_t reprojection_rejected_observations = 0;
        // One entry per cached observation, in input order.  A true entry
        // means this frame has sufficient registered or local support and this row's
        // final local point reprojects consistently.  Geometrically valid
        // new tracks may pass after the verified tracks support the frame;
        // no row passes for an unsupported frame.
        std::vector<uint8_t> observation_supported;
        std::vector<float> reprojection_error_px;
    };

    // Returns true when the audit itself completed with valid inputs.  A
    // valid but weak frame returns true with result->frame_supported=false.
    static bool Evaluate(
        const Sophus::SE3f& camera_from_local,
        const VisualCameraModel& camera,
        const LandmarkPositionMap& landmark_positions,
        const LocalVisualFeatureObservationVector& cached_observations,
        const VerifiedTrackSet& verified_local_track_ids,
        const Config& config,
        Result* result,
        std::string* error = nullptr,
        // Parallel ORB levels when available; -1 uses the level-0 threshold.
        // cached_observations.pixel is already undistorted, so the camera's
        // distortion field is intentionally not applied a second time.
        const std::vector<int>* observation_octaves = nullptr);
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_POST_SCAN_FRAME_SUPPORT_H
