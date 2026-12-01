#ifndef ORB_SLAM3_LEGACY_MONO_MAP_UPDATE_H
#define ORB_SLAM3_LEGACY_MONO_MAP_UPDATE_H

#include "MapUpdater.h"
#include "ObservationDelta.h"
#include "VisualFeatureMap.h"
#include "PostScanLocalMapSnapshot.h"

#include <string>
#include <vector>

namespace ORB_SLAM3 {

class BeliefMap;
class Map;

// Scan-end bridge for the legacy whole-map update. The final SLAM landmarks
// and observing keyframes are read directly; no point is reconstructed or
// refined, and neither the prior nor the SLAM map is modified.
class LegacyMonoMapUpdate {
public:
    struct Config {
        std::string robot_id = "visual_localization";
        float voxel_size = 0.05f;
        bool metric_alignment = true;
        float observable_radius = 5.0f;
        unsigned minimum_keyframe_observations = 2;
        float maximum_normalized_reprojection_error = 3.0f;
        // Fixed native points only: reject poorly observed depth individually,
        // before alignment, occupancy evidence and feature insertion.
        float minimum_parallax_deg = 0.5f;
        float maximum_position_sigma_m = 0.5f;
        int minimum_ransac_inliers = 12;
        // Legacy admission uses absolute inlier support and ICP/overlap.
        // Descriptor inlier ratio remains an alignment diagnostic only.
        float maximum_icp_fitness_m2 = 0.5f;
        float minimum_voxel_overlap = 0.02f;

        void ApplyRelaxedUpdateProfile() {
            minimum_ransac_inliers = 3;
            maximum_icp_fitness_m2 = 0.16f;
            minimum_voxel_overlap = 0.0f;
        }
    };

    struct LandmarkQuality {
        bool accepted = false;
        std::string rejection_reason;
        std::size_t valid_keyframes = 0;
        float maximum_parallax_deg = 0.0f;
        // Conditional on the saved KF poses; includes octave pixel variance.
        float position_sigma_m = -1.0f;
    };

    struct Result {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        bool accepted = false;
        std::string rejection_reason;
        Eigen::Matrix4f map_from_local = Eigen::Matrix4f::Identity();
        MapUpdater::AlignmentDiagnostics alignment;
        std::size_t final_map_points = 0;
        std::size_t registration_source_points = 0;
        std::size_t prior_map_points = 0;
        std::size_t usable_landmarks = 0;
        std::size_t rejected_landmarks = 0;
        std::size_t rejected_insufficient_observations = 0;
        std::size_t rejected_insufficient_parallax = 0;
        std::size_t rejected_position_uncertainty = 0;
        VisualFeatureObservationVector observations;
        std::vector<ObservationDelta::KeyFrameView> views;
    };

    // Geometry-only, value-based audit. Descriptors do not affect uncertainty;
    // no point triangulation/refinement and no mutation of native state.
    static bool EvaluateLandmarkQuality(
        const PostScanLocalMapSnapshot::Landmark& landmark,
        const Config& config, LandmarkQuality* quality);

    // Call after mapping/loop-closing workers have drained. The transform is
    // used for update evidence only; callers must not install it in Tracker.
    // Returns false for invalid input, failed registration or no usable points;
    // diagnostic counts and rejection_reason remain available in Result.
    static bool Build(Map* final_map,
                      const VisualFeatureMap& immutable_prior,
                      const BeliefMap* belief,
                      const Config& config,
                      Result* result,
                      std::string* error = nullptr);
};

} // namespace ORB_SLAM3
#endif
