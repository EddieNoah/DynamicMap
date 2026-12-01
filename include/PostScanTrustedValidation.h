#ifndef ORB_SLAM3_POST_SCAN_TRUSTED_VALIDATION_H
#define ORB_SLAM3_POST_SCAN_TRUSTED_VALIDATION_H

#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Validate appended points against independently accepted old-map camera
// poses after the scan.  This module returns lifecycle evidence; it never
// writes a Tracker pose or changes globally_verified by itself.
class PostScanTrustedValidation {
public:
    struct TrustedView {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Sophus::SE3f camera_from_map;
        uint32_t source_id = 0;
        int frame_index = -1;
        double timestamp = -1.0;
        // Caller counts distinct final 3-D registration inlier tracks that
        // belong to the old trusted map.  New points must not contribute to
        // this count or to the PnP pose that produced camera_from_map.
        std::size_t verified_reference_landmarks = 0;
    };
    using TrustedViewVector = std::vector<
        TrustedView, Eigen::aligned_allocator<TrustedView>>;

    struct Config {
        std::size_t minimum_independent_views = 3;
        int minimum_frame_gap = 5;
        std::size_t minimum_reference_landmarks = 6;
        float maximum_reprojection_error_px = 3.0f;
        float minimum_positive_depth_m = 1.0e-4f;
        float maximum_association_position_error_m = 0.12f;
        int maximum_descriptor_distance = 55;
        double maximum_timestamp_delta_s = 1.0e-4;
        bool revalidate_verified_features = false;
    };

    struct Report {
        std::size_t input_observations = 0;
        std::size_t input_views = 0;
        std::size_t trusted_views = 0;
        std::size_t invalid_views = 0;
        std::size_t conflicting_view_identities = 0;
        std::size_t appended_features_considered = 0;
        std::size_t appended_features_supported = 0;
        std::size_t observations_rejected_association = 0;
        std::size_t observations_rejected_view_identity = 0;
        std::size_t observations_rejected_geometry = 0;
        std::size_t duplicate_observations = 0;
        std::size_t temporally_suppressed_observations = 0;
        std::size_t output_evidence = 0;
    };
    // Refine only current-run tracks using independently anchored RGB poses.
    // The prior map is never moved; tracks without enough support keep their
    // scan reconstruction and still need the ordinary validation below.
    static bool RefineObservations(const VisualFeatureObservationVector& observations,
                                   const TrustedViewVector& trusted_views,
                                   const VisualCameraModel& camera,
                                   VisualFeatureObservationVector* refined,
                                   std::size_t* refined_tracks = nullptr,
                                   std::string* error = nullptr);

    // Pixels are already undistorted, as in cached SLAM observations.  The
    // camera distortion field is intentionally not applied again.  Each
    // observation must map to its own source/frame/timestamp TrustedView.
    // A valid call may succeed with no evidence when support is insufficient.
    static bool Validate(
        const VisualFeatureMap& final_map,
        // Production passes the current scan's starting map size: inherited
        // candidates are handled by the replayable frozen-image maintenance
        // stage, and must not be modified again after that stage is saved.
        std::size_t base_feature_boundary,
        const VisualFeatureObservationVector& audited_observations,
        const VisualFeatureObservationAssociationVector& associations,
        const TrustedViewVector& trusted_views,
        const VisualCameraModel& camera,
        const Config& config,
        VisualFeatureLifecycleEvidenceVector* output_evidence,
        Report* report = nullptr,
        std::string* error = nullptr);
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_POST_SCAN_TRUSTED_VALIDATION_H
