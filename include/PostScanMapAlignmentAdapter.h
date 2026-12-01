#ifndef ORB_SLAM3_POST_SCAN_MAP_ALIGNMENT_ADAPTER_H
#define ORB_SLAM3_POST_SCAN_MAP_ALIGNMENT_ADAPTER_H

#include "MapUpdater.h"
#include "VisualFeatureMap.h"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace ORB_SLAM3 {

class Map;

// Scan-end-only alignment from one local SLAM map to an immutable prior
// VisualFeatureMap.  The result is intended for map-update observations only;
// callers must not install map_from_local into Tracker or rewrite the local
// trajectory with it.
class PostScanMapAlignmentAdapter {
public:
    struct Config {
        // Full bank-aware descriptor verification is quadratic in sampled
        // source/target counts. Trusted identities instead use bounded
        // unique pairs and never compare every source with every target.
        std::size_t maximum_source_landmarks = 2000;
        std::size_t maximum_target_landmarks = 2000;
        float sampling_cell_size_m = 0.20f;
        VisualLandmarkGeometryConfig source_geometry;
        // Bound the residual of the independently reconstructed 3-D matches.
        // An initialized IMU map has metric geometry; allowing Sim(3) does
        // not justify metre-scale registration tolerances.
        float correspondence_inlier_distance_m = 0.20f;
        int minimum_independent_support_frames = 3;
        int minimum_support_correspondences_per_frame = 6;
        int minimum_support_frame_gap = 5;

        bool metric_alignment = true;
        float metric_scale_tolerance = 0.05f;
        float minimum_nonmetric_scale = 0.25f;
        float maximum_nonmetric_scale = 4.0f;

        int minimum_feature_matches = 20;
        int minimum_ransac_inliers = 12;
        float minimum_ransac_inlier_ratio = 0.30f;
        float maximum_icp_fitness_m2 = 0.04f;
        float minimum_voxel_overlap = 0.20f;
        float maximum_rotation_orthogonality_error = 1.0e-3f;
        float maximum_homogeneous_row_error = 1.0e-4f;
        float alignment_voxel_size_m = 0.05f;
        // Bind reconstructed geometry to its final Atlas revision. Capture
        // revision remains separate provenance and is never reinterpreted.
        uint64_t expected_coordinate_revision =
            std::numeric_limits<uint64_t>::max();
        uint64_t expected_map_id = std::numeric_limits<uint64_t>::max();
        uint64_t expected_segment_id = std::numeric_limits<uint64_t>::max();
        // A whole Atlas map has one coordinate frame even when its trusted
        // image evidence was collected across multiple stable track segments.
        bool whole_map_registration = false;
        // Reproduce the legacy scan-end geometry refinement: use the trusted
        // correspondence fit as the seed, then refine against the complete
        // source and prior landmark clouds. Persistent feature fusion remains
        // identity- and descriptor-gated downstream.
        bool whole_map_full_cloud_icp = false;
        float whole_map_icp_max_correspondence_distance_m = 0.20f;
        int whole_map_icp_max_iterations = 50;
        float whole_map_icp_max_correction_translation_m = 0.30f;
        float whole_map_icp_max_correction_rotation_deg = 5.0f;
        bool force_trusted_correspondences = false;
        bool require_correspondence_quality = false;
        // Explicit experiment-only profile for bringing sparse monocular
        // updates through the scan-end path.  The default remains the
        // conservative production gate; callers must opt in deliberately.
        bool relaxed_update_profile = false;
        float maximum_pnp_reprojection_error_px = 3.0f;
        float maximum_local_reprojection_error_px = 3.0f;
        float maximum_descriptor_distance = 50.0f;
        float minimum_pnp_inlier_ratio = 0.30f;
        float minimum_pnp_spatial_coverage = 0.0f;
        float maximum_source_position_sigma_m = 0.25f;
        // Registration may use uncertain local points as weighted hypotheses.
        // Fusion keeps the stricter bound below and never persists these
        // uncertain points as verified map geometry.
        float maximum_registration_source_position_sigma_m = 0.40f;
        float maximum_fusion_source_position_sigma_m = 0.15f;
        bool validate_disjoint_track_holdout = false;
        std::size_t minimum_heldout_tracks = 6;

        void ApplyRelaxedUpdateProfile() {
            relaxed_update_profile = true;
            minimum_feature_matches = 3;
            minimum_ransac_inliers = 3;
            minimum_ransac_inlier_ratio = 0.20f;
            minimum_independent_support_frames = 1;
            minimum_support_correspondences_per_frame = 1;
            minimum_support_frame_gap = 1;
            correspondence_inlier_distance_m = 0.40f;
            maximum_icp_fitness_m2 = 0.16f;
            minimum_voxel_overlap = 0.0f;
            metric_scale_tolerance = 0.20f;
            maximum_source_position_sigma_m = 0.40f;
            maximum_registration_source_position_sigma_m = 0.40f;
            // The sparse monocular correspondence fit can carry a bounded
            // local-map bias into the full-cloud ICP seed.  Let the explicit
            // relaxed profile correct up to 1 m, while the final ICP fitness,
            // overlap, correspondence and rigid-transform gates remain active.
            whole_map_icp_max_correction_translation_m = 1.0f;
            // Relaxed registration may use uncertain points as hypotheses,
            // but persistent fusion keeps the production 0.15 m bound.
            maximum_fusion_source_position_sigma_m = 0.15f;
            validate_disjoint_track_holdout = false;
            minimum_heldout_tracks = 0;
        }
    };

    struct AlignmentDiagnostics {
        bool accepted = false;
        std::string rejection_reason;

        std::size_t source_landmarks_seen = 0;
        std::size_t source_landmarks_selected = 0;
        std::size_t source_landmarks_dropped_for_budget = 0;
        std::size_t source_landmarks_dropped_invalid = 0;
        std::size_t source_landmarks_dropped_geometry = 0;
        std::size_t supplied_correspondences = 0;
        std::size_t usable_supplied_correspondences = 0;
        std::size_t conflicting_local_tracks = 0;
        std::size_t conflicting_target_landmarks = 0;
        std::size_t revision_mixed_tracks = 0;
        std::size_t recovery_mixed_tracks = 0;
        std::size_t wrong_coordinate_revision = 0;
        std::size_t unversioned_correspondences = 0;
        std::size_t quality_rejected_correspondences = 0;
        std::size_t fusion_rejected_correspondences = 0;
        std::size_t fusion_eligible_correspondences = 0;
        std::size_t fusion_eligible_tracks = 0;
        std::size_t unique_candidate_pairs = 0;
        std::size_t unique_candidate_tracks = 0;
        std::size_t unique_candidate_targets = 0;
        std::size_t independent_support_frames = 0;
        bool supplied_correspondences_used = false;
        bool icp_correction_rejected = false;
        float correspondence_rmse_m = std::numeric_limits<float>::infinity();
        float correspondence_p95_m = std::numeric_limits<float>::infinity();

        bool whole_map_full_cloud_icp_attempted = false;
        bool whole_map_full_cloud_icp_accepted = false;
        std::size_t whole_map_full_cloud_source_points = 0;
        std::size_t whole_map_full_cloud_target_points = 0;
        float whole_map_full_cloud_fitness_m2 = std::numeric_limits<float>::infinity();
        float whole_map_full_cloud_source_overlap = 0.0f;
        float whole_map_full_cloud_target_overlap = 0.0f;
        float whole_map_full_cloud_correction_translation_m = 0.0f;
        float whole_map_full_cloud_correction_rotation_deg = 0.0f;

        std::size_t target_landmarks_seen = 0;
        std::size_t target_landmarks_selected = 0;
        std::size_t target_landmarks_dropped_for_budget = 0;
        std::size_t target_landmarks_dropped_for_candidate_pruning = 0;
        std::size_t target_landmarks_dropped_invalid = 0;
        std::size_t target_landmarks_dropped_lifecycle = 0;
        bool target_descriptor_index_used = false;
        std::size_t target_descriptor_index_candidates = 0;
        std::size_t target_descriptor_index_matches_examined = 0;
        bool belief_quality_weights_used = false;
        bool belief_resolution_mismatch = false;

        float rotation_orthogonality_error = 0.0f;
        float rotation_determinant = 0.0f;
        float transform_scale = 0.0f;

        MapUpdater::AlignmentDiagnostics registration;
    };

    // Pixel-to-landmark identity established by an accepted prior-map PnP.
    // No PnP pose or coordinate transform is passed to the registration.
    // The final scan-end source coordinates provide the independent 3-D
    // measurement; repeated observations of one pair count once.
    struct LandmarkCorrespondence {
        uint64_t local_track_id = kInvalidVisualTrackId;
        std::size_t prior_feature_index = kInvalidVisualFeatureIndex;
        int frame_index = -1;
        // Geometry version after final-pose reconstruction, distinct from
        // the capture revision recorded below.
        uint64_t coordinate_revision = std::numeric_limits<uint64_t>::max();
        uint64_t recovery_epoch = std::numeric_limits<uint64_t>::max();
        uint64_t map_id = std::numeric_limits<uint64_t>::max();
        uint64_t capture_coordinate_revision = std::numeric_limits<uint64_t>::max();
        uint64_t segment_id = std::numeric_limits<uint64_t>::max();
        int query_feature_index = -1;
        float pixel_x = -1.0f;
        float pixel_y = -1.0f;
        int octave = -1;
        float inverse_sigma2 = -1.0f;
        float pnp_reprojection_error_px = -1.0f;
        float local_reprojection_error_px = -1.0f;
        float descriptor_distance = -1.0f;
        float pnp_inlier_ratio = -1.0f;
        float pnp_spatial_coverage = -1.0f;
    };

    struct Result {
        Eigen::Matrix4f map_from_local = Eigen::Matrix4f::Identity();
        AlignmentDiagnostics diagnostics;
        std::vector<uint64_t> verified_local_track_ids;
        // Exact selected identity edges and their independent support rows.
        // Downstream uncertainty/lifecycle must use this table, not the
        // ambiguous proposal graph supplied to Align.
        std::vector<LandmarkCorrespondence> verified_correspondences;
    };

    PostScanMapAlignmentAdapter();
    explicit PostScanMapAlignmentAdapter(const Config& config);

    // Align exactly one source Map.  Atlas maps/coordinate segments must be
    // passed separately.  Neither source_local_map nor prior_map is mutated.
    // A successful return means all reliability gates passed and result holds
    // map_from_local.  On failure result remains identity with a reason.
    bool Align(Map* source_local_map,
               const VisualFeatureMap& prior_map,
               const BeliefMap* prior_belief,
               Result* result,
               std::string* error = nullptr) const;

    // The snapshot must contain finalized, geometry-audited source points.
    // TransientMapPointIds identifies original local MapPoint track IDs.
    // Empty input uses bank-aware matching unless force_trusted_correspondences
    // is set; production callers use it to keep failed identity batches closed.
    bool Align(const VisualFeatureMap& source_snapshot,
               const VisualFeatureMap& prior_map,
               const BeliefMap* prior_belief,
               const std::vector<LandmarkCorrespondence>& correspondences,
               Result* result,
               std::string* error = nullptr) const;

    const Config& GetConfig() const { return mConfig; }

private:
    bool AlignTrusted(
        const VisualFeatureMap& source_snapshot,
        const VisualFeatureMap& prior_map,
        const BeliefMap* prior_belief,
        const std::vector<LandmarkCorrespondence>& correspondences,
        Result* result, std::string* error) const;
    Config mConfig;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_POST_SCAN_MAP_ALIGNMENT_ADAPTER_H
