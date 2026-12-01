#ifndef ORB_SLAM3_SPARSE_RGB_VOXEL_EVIDENCE_H
#define ORB_SLAM3_SPARSE_RGB_VOXEL_EVIDENCE_H

#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <Eigen/StdVector>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

struct SparseRgbVoxelKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const SparseRgbVoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
    bool operator<(const SparseRgbVoxelKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

struct SparseRgbVoxelEvidenceConfig {
    float voxel_size_m = 0.20f;
    int minimum_track_observation_frames = 3;
    int minimum_triangulation_observations = 2;
    float maximum_track_position_rmse_m = 0.08f;
    int maximum_track_descriptor_distance = 55;
    float maximum_position_uncertainty_m = 0.25f;
    float minimum_camera_baseline_m = 0.05f;
    float minimum_view_angle_deg = 0.5f;
    int view_azimuth_bins = 16;
    int view_elevation_bins = 6;
    std::size_t maximum_observations_per_track = 12;

    // The overlap check validates the local-to-map transform for the complete
    // delayed session. Non-overlapping qualified voxels remain eligible for
    // map expansion once the session-level check passes.
    int reference_overlap_radius_voxels = 1;
    float maximum_reference_distance_m = 0.30f;
    std::size_t minimum_reference_overlap_voxels = 3;
    float minimum_reference_overlap_ratio = 0.05f;

    // Optional conservative update policy. The session-level overlap check
    // above remains mandatory; this additionally requires every admitted
    // segment to have a recent map anchor and its own prior-map overlap.
    // Disabled by default so existing update behavior is unchanged.
    bool segment_gate_enabled = false;
    int maximum_segment_anchor_age_frames = 15;
    std::size_t minimum_segment_overlap_voxels = 3;
    float minimum_segment_overlap_ratio = 0.50f;

    void ApplyRelaxedUpdateProfile() {
        minimum_track_observation_frames = 2;
        minimum_triangulation_observations = 2;
        maximum_track_position_rmse_m = 0.12f;
        maximum_track_descriptor_distance = 80;
        maximum_position_uncertainty_m = 0.75f;
        minimum_camera_baseline_m = 0.03f;
        minimum_view_angle_deg = 0.25f;
        maximum_observations_per_track = 20;
        // Once the complete scan has been aligned, expansion should not
        // dilute its overlap ratio. Still require three occupied old voxels.
        minimum_reference_overlap_ratio = 0.0f;
    }
};

struct SparseRgbVoxelEvidence {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    SparseRgbVoxelKey key;
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    std::size_t observation_count = 0;
    std::size_t track_count = 0;
    std::size_t frame_count = 0;
    std::size_t source_count = 0;
    std::size_t view_bin_count = 0;
    float centroid_spread_rmse_m = 0.0f;
    float mean_track_position_rmse_m = 0.0f;
    float mean_descriptor_distance = 0.0f;
    float maximum_descriptor_distance = 0.0f;
    float maximum_camera_baseline_m = 0.0f;
    float maximum_view_angle_deg = 0.0f;
    bool overlaps_reference = false;
};

using SparseRgbVoxelEvidenceVector = std::vector<
    SparseRgbVoxelEvidence,
    Eigen::aligned_allocator<SparseRgbVoxelEvidence>>;

struct SparseRgbUncertaintySummary {
    std::size_t sample_count = 0;
    float p50_m = 0.0f;
    float p95_m = 0.0f;
    float maximum_m = 0.0f;
};

struct SparseRgbSegmentAudit {
    uint32_t source_id = 0;
    uint64_t bridge_generation = 0;
    uint64_t segment_id = 0;
    std::size_t qualified_tracks = 0;
    std::size_t qualified_voxels = 0;
    std::size_t reference_overlap_voxels = 0;
    float reference_overlap_ratio = 0.0f;
    int maximum_anchor_age_frames = -1;
    std::size_t missing_anchor_age_observations = 0;
    bool anchor_age_passed = false;
    bool overlap_count_passed = false;
    bool overlap_ratio_passed = false;
    bool accepted = false;
};

// Complete quality evidence for a track that passed both the track-level
// checks and the final session/segment admission gates. Observation counts
// are measured after invalid and same-frame duplicate removal; only the
// emitted observations are subject to the per-track output limit.
struct SparseRgbAdmittedTrackEvidence {
    uint32_t source_id = 0;
    uint64_t bridge_generation = 0;
    uint64_t segment_id = 0;
    uint64_t track_id = kInvalidVisualTrackId;
    std::size_t unique_observation_count = 0;
    std::size_t emitted_observation_count = 0;
    uint32_t maximum_triangulation_observations = 0;
    float position_rmse_m = 0.0f;
    float mean_descriptor_distance = 0.0f;
    float maximum_descriptor_distance = 0.0f;
    float maximum_position_uncertainty_m = -1.0f;
    float maximum_camera_baseline_m = 0.0f;
    float maximum_view_angle_deg = 0.0f;
    std::size_t view_bin_count = 0;
    int maximum_anchor_age_frames = -1;
    std::size_t missing_anchor_age_observations = 0;
};

struct SparseRgbVoxelAuditReport {
    std::size_t input_observations = 0;
    std::size_t valid_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t missing_track_identity_observations = 0;
    std::size_t duplicate_observations = 0;
    std::size_t candidate_tracks = 0;
    std::size_t tracks_accepted = 0;
    std::size_t tracks_rejected_short = 0;
    std::size_t tracks_rejected_geometry = 0;
    std::size_t tracks_rejected_residual = 0;
    std::size_t tracks_rejected_descriptor = 0;
    std::size_t tracks_rejected_uncertainty = 0;
    std::size_t tracks_rejected_view = 0;
    // Observation summaries are computed after invalid and same-frame
    // duplicate removal.  The track summary contains the per-track maximum
    // used by the uncertainty gate after geometry/residual checks.
    SparseRgbUncertaintySummary position_uncertainty;
    SparseRgbUncertaintySummary local_position_uncertainty;
    SparseRgbUncertaintySummary bridge_translation_uncertainty;
    SparseRgbUncertaintySummary bridge_rotation_uncertainty;
    SparseRgbUncertaintySummary track_max_position_uncertainty;
    std::size_t qualified_voxels = 0;
    std::size_t reference_overlap_voxels = 0;
    float reference_overlap_ratio = 0.0f;
    bool reference_overlap_passed = false;
    bool segment_gate_enabled = false;
    bool segment_gate_passed = false;
    std::size_t candidate_segments = 0;
    std::size_t accepted_segments = 0;
    std::size_t segments_rejected_anchor_age = 0;
    std::size_t segments_rejected_missing_anchor_age = 0;
    std::size_t segments_rejected_overlap_count = 0;
    std::size_t segments_rejected_overlap_ratio = 0;
    std::vector<SparseRgbSegmentAudit> segments;
    std::vector<SparseRgbAdmittedTrackEvidence> admitted_tracks;
    std::size_t accepted_observations = 0;
    std::size_t isolated_observations = 0;
};

// Positive-only evidence audit for sparse RGB observations. It never traces
// camera rays and never interprets a missing descriptor match as free space.
class SparseRgbVoxelEvidenceAccumulator {
public:
    explicit SparseRgbVoxelEvidenceAccumulator(
        SparseRgbVoxelEvidenceConfig config =
            SparseRgbVoxelEvidenceConfig());

    bool Audit(const VisualFeatureObservationVector& observations,
               const VisualFeatureVector& reference_features,
               VisualFeatureObservationVector* accepted_observations,
               SparseRgbVoxelAuditReport* report = nullptr,
               std::string* error = nullptr);

    const SparseRgbVoxelEvidenceVector& Voxels() const { return mVoxels; }
    const SparseRgbVoxelEvidenceConfig& Config() const { return mConfig; }

private:
    SparseRgbVoxelEvidenceConfig mConfig;
    SparseRgbVoxelEvidenceVector mVoxels;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_SPARSE_RGB_VOXEL_EVIDENCE_H
