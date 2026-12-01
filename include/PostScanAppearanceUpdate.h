#ifndef ORB_SLAM3_POST_SCAN_APPEARANCE_UPDATE_H
#define ORB_SLAM3_POST_SCAN_APPEARANCE_UPDATE_H

#include "VisualFeatureMap.h"
#include <Eigen/StdVector>
#include <sophus/se3.hpp>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Accepted old-prior PnP images only; this audit never estimates a map-to-SLAM
// transform or creates a landmark. Pixels already use the ideal camera.
class PostScanAppearanceUpdate {
public:
    struct Match {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        std::size_t feature_index = kInvalidVisualFeatureIndex;
        Eigen::Vector2f pixel = Eigen::Vector2f::Zero();
        cv::Mat descriptor;
        int octave = 0;
    };
    using MatchVector = std::vector<Match, Eigen::aligned_allocator<Match>>;

    struct Frame {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Sophus::SE3f camera_from_map;
        uint32_t source_id = 0;
        int frame_index = -1;
        double timestamp = -1.0;
        MatchVector matches;
    };
    using FrameVector = std::vector<Frame, Eigen::aligned_allocator<Frame>>;

    struct Config {
        std::size_t minimum_frame_landmarks = 20;
        std::size_t minimum_leave_one_out_landmarks = 19;
        std::size_t minimum_image_grid_cells = 3;
        int image_grid_cols = 4;
        int image_grid_rows = 4;
        float maximum_reprojection_error_px = 3.0f;
        float maximum_leave_one_out_translation_delta_m = 0.15f;
        float maximum_leave_one_out_rotation_delta_deg = 3.0f;
        float minimum_positive_depth_m = 1.0e-4f;
        float minimum_geometry_spread_m = 0.01f;
        int minimum_independent_views = 3;
        int minimum_frame_gap = 5;
        int maximum_descriptor_distance = 55;
        int maximum_appearance_distance = 32;
    };

    struct Report {
        bool appearance_only = true;
        std::size_t input_frames = 0;
        std::size_t input_matches = 0;
        std::size_t invalid_frames = 0;
        std::size_t duplicate_frames = 0;
        std::size_t conflicting_frames = 0;
        std::size_t frames_supported = 0;
        std::size_t frames_rejected_support = 0;
        std::size_t matches_rejected_identity = 0;
        std::size_t matches_rejected_geometry = 0;
        std::size_t matches_rejected_descriptor = 0;
        std::size_t duplicate_matches = 0;
        std::size_t conflicting_matches = 0;
        std::size_t leave_one_out_attempts = 0;
        std::size_t leave_one_out_solved = 0;
        std::size_t leave_one_out_verified = 0;
        std::size_t leave_one_out_rejected = 0;
        std::size_t features_supported = 0;
        std::size_t features_rejected_support = 0;
        std::size_t output_observations = 0;
        std::size_t geometry_updates = 0;
        std::size_t appended_features = 0;
    };

    struct Evidence {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Sophus::SE3f leaveout_camera_from_map;
        float leaveout_reprojection_error_px = -1.0f;
        std::size_t independent_inliers = 0;
        bool descriptor_verified = false;
        int octave = 0;
        // Every entry is a distinct old-map landmark and excludes the
        // observation's own feature index; the pose objective uses only these.
        std::vector<std::size_t> independent_feature_indices;
    };
    using EvidenceVector = std::vector<Evidence, Eigen::aligned_allocator<Evidence>>;

    struct Result {
        VisualFeatureObservationVector observations;
        VisualFeatureObservationAssociationVector associations;
        EvidenceVector evidence;  // parallel to observations and associations
        Report report;
    };

    // immutable_boundary is the input prior's .kidx ReferenceFeatureCount,
    // not the full input map size. Caller captures only original accepted
    // PnP inliers belonging to this exact prior; the module verifies again.
    static bool Audit(const VisualFeatureMap& map,
                      std::size_t immutable_boundary,
                      const FrameVector& frames,
                      const VisualCameraModel& camera,
                      const Config& config,
                      Result* output,
                      std::string* error = nullptr);
};

}  // namespace ORB_SLAM3
#endif
