#ifndef ORB_SLAM3_RETROACTIVE_SUBMAP_H
#define ORB_SLAM3_RETROACTIVE_SUBMAP_H

#include "ExplorationSubmap.h"
#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class VisualKeyframeIndex;

// A small value-only similarity transform.  It maps points from one local
// segment into the reference-map frame: p_map = scale * rotation * p + t.
// Keeping this type independent of g2o/Sophus makes the retrospective pass
// usable after the Atlas has been torn down.
struct RetroactiveSimilarity {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    float scale = 1.0f;
    Eigen::Matrix3f rotation = Eigen::Matrix3f::Identity();
    Eigen::Vector3f translation = Eigen::Vector3f::Zero();

    bool IsFinite() const;
    Eigen::Vector3f MapPoint(const Eigen::Vector3f& point) const;
    RetroactiveSimilarity Inverse() const;
    RetroactiveSimilarity Compose(const RetroactiveSimilarity& right) const;
};

enum class RetroactiveSegmentStatus : uint8_t {
    UNRESOLVED = 0,
    ANCHORED = 1,
    PROPAGATED = 2,
    REJECTED = 3
};

const char* RetroactiveSegmentStatusName(RetroactiveSegmentStatus status);

// Configuration for relocalizing archived frames that did not obtain an
// online prior-map anchor.  The pass is intentionally bounded and
// diagnostic-only: accepted candidates are first checked for segment-wide
// scale and consensus before they can constrain the graph, and never
// authorize a persistent-map update by themselves.
struct HistoricalRelocalizationConfig {
    bool enabled = true;
    bool skip_existing_anchors = true;
    // TorWIC archives commonly contain more than one thousand frames.  Keep
    // enough diagnostic candidates to reach the later, well-triangulated
    // portion of the run; callers can still bound processing by passing a
    // smaller value explicitly.
    std::size_t maximum_candidates = 4096;

    int minimum_matches = 6;
    int ransac_iterations = 256;
    float descriptor_ratio = 0.80f;
    int maximum_descriptor_distance = 64;
    float maximum_residual_m = 0.25f;
    float maximum_rmse_m = 0.18f;
    float minimum_inlier_ratio = 0.35f;
    float minimum_spatial_span_m = 0.20f;
    float minimum_triangle_area_m2 = 1e-4f;
    float minimum_scale = 0.50f;
    float maximum_scale = 2.00f;
    bool allow_similarity_scale = true;
    // Inertial initialization establishes a metric prior, not an exact scale.
    // Permit only a bounded, geometrically audited correction in metric data.
    float metric_minimum_scale = 0.75f;
    float metric_maximum_scale = 1.30f;
    float metric_maximum_rmse_m = 0.10f;
    bool require_mutual_descriptor_match = true;
    // Use map-frame PnP against archived pixels when enough local MapPoints
    // are available. This produces a direct SE(3) localization measurement
    // and avoids an unnecessary descriptor-only 3-D/3-D fit.
    bool use_reference_pnp = true;
    int pnp_minimum_inliers = 20;
    float pnp_minimum_inlier_ratio = 0.45f;
    float pnp_maximum_rmse_px = 3.0f;
    float pnp_minimum_spatial_coverage = 0.02f;
    // Solved PnP hypotheses that miss the per-frame acceptance gate may be
    // retained as tentative evidence. They remain unusable for pose output
    // until the existing segment-wide scale, consensus, temporal-span, and
    // metric-residual audits all pass.
    int pnp_tentative_minimum_inliers = 20;
    float pnp_tentative_minimum_inlier_ratio = 0.25f;
    float pnp_tentative_minimum_spatial_coverage = 0.01f;
    int pnp_ransac_iterations = 300;
    float pnp_ransac_reprojection_error_px = 3.0f;
    // PnP is metric in map coordinates. Several independent camera-centre
    // baselines estimate local-to-map scale, including a bounded correction
    // of metric-ready motion whose inertial initialization retained drift.
    bool estimate_pnp_scale_from_local_motion = true;
    float pnp_scale_minimum_local_baseline_m = 1.0f;
    float pnp_scale_minimum_map_baseline_m = 0.25f;
    float pnp_scale_maximum_log_mad = 0.12f;
    float pnp_scale_maximum_relative_baseline_residual = 0.15f;
    float pnp_consensus_minimum_dominance_ratio = 1.50f;
    // Multiple agreeing anchors clustered at one short moment do not
    // constrain a long drifting segment. Require the accepted anchor set to
    // span this fraction of the segment's frame range.
    float minimum_consistent_anchor_temporal_span_ratio = 0.05f;
    float maximum_anchor_translation_disagreement_m = 0.45f;
    float maximum_anchor_rotation_disagreement_deg = 12.0f;
    float maximum_anchor_log_scale_disagreement = 0.12f;
    // A descriptor-only 3-D fit from one frame is weaker evidence than map
    // PnP: repeated scene geometry can produce a plausible fit that is wrong
    // for a long drifting segment. Require independent frame support, unless
    // the lone fit has substantially stronger geometric support.
    int minimum_consistent_descriptor_anchors = 3;
    int strong_single_descriptor_anchor_minimum_inliers = 25;
    float strong_single_descriptor_anchor_minimum_inlier_ratio = 0.60f;
    // A single frame-level PnP pose can recover that frame, but cannot by
    // itself validate one transform for an entire drifting local segment.
    int minimum_consistent_pnp_anchors = 3;
};

struct HistoricalAnchorCandidate {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    std::size_t frame_slot = 0;
    int frame_index = -1;
    double timestamp = -1.0;
    uint64_t map_id = 0;
    uint64_t coordinate_revision = 0;
    uint64_t visual_recovery_epoch = 0;
    uint64_t bridge_generation = 0;
    std::size_t source_features = 0;
    std::size_t descriptor_matches = 0;
    std::size_t inliers = 0;
    std::size_t pnp_inliers = 0;
    float inlier_ratio = 0.0f;
    float rmse_m = 0.0f;
    float pnp_rmse_px = 0.0f;
    float pnp_spatial_coverage = 0.0f;
    float pnp_positive_depth_ratio = 0.0f;
    std::vector<int> pnp_inlier_feature_indices;
    float spatial_span_m = 0.0f;
    float median_descriptor_distance = 0.0f;
    bool accepted = false;
    bool pnp_based = false;
    // Provenance flag for a weak PnP hypothesis. It stays true after a
    // successful segment audit so reports distinguish promoted weak anchors
    // from candidates that passed the ordinary per-frame gate.
    bool pnp_tentative = false;
    bool pnp_hypothesis_valid = false;
    // A multi-frame consensus can validate exact candidate frames even when
    // local scale or segment residuals are insufficient to align neighbors.
    bool exact_pose_consensus_accepted = false;
    std::size_t pnp_consensus_support = 0;
    std::size_t pnp_consensus_unique_features = 0;
    float pnp_consensus_medoid_feature_jaccard = 0.0f;
    std::string pnp_segment_audit_reason = "not_evaluated";
    std::string pnp_rejection_reason = "not_attempted";
    RetroactiveSimilarity pnp_map_from_local;
    // `map_from_local` preserves the direct per-frame PnP measurement, whose
    // unit scale is required to reproduce that frame's exact camera pose.
    // The separate segment transform is estimated only after scale and
    // same-generation consensus checks; accepted may therefore be true while
    // segment_consensus_accepted is false.
    RetroactiveSimilarity map_from_local;
    RetroactiveSimilarity segment_map_from_local;
    float segment_scale = 1.0f;
    bool segment_consensus_accepted = false;
    std::string segment_consensus_reason = "not_evaluated";
    std::string reason;
};

using HistoricalAnchorCandidateVector = std::vector<
    HistoricalAnchorCandidate,
    Eigen::aligned_allocator<HistoricalAnchorCandidate>>;

struct HistoricalRelocalizationReport {
    std::size_t frames_considered = 0;
    std::size_t frames_with_geometry = 0;
    std::size_t candidates = 0;
    std::size_t accepted = 0;
    std::size_t tentative = 0;
    std::size_t tentative_confirmed = 0;
    std::size_t rejected = 0;
    std::size_t skipped_existing_anchors = 0;
    std::size_t insufficient_features = 0;
    std::size_t truncated_frames = 0;
};

struct RetroactiveSubmapConfig {
    // Segment keys are map/revision/generation boundaries in the archive.
    // A zero generation is retained as a valid key; unresolved segments are
    // never silently joined to a later generation.
    bool split_on_visual_recovery_epoch = true;

    int minimum_shared_features = 6;
    int ransac_iterations = 256;
    float descriptor_ratio = 0.80f;
    int maximum_descriptor_distance = 64;
    float maximum_residual_m = 0.25f;
    float maximum_final_rmse_m = 0.18f;
    float minimum_inlier_ratio = 0.35f;
    float minimum_spatial_span_m = 0.20f;
    float minimum_triangle_area_m2 = 1e-4f;
    float minimum_scale = 0.50f;
    float maximum_scale = 2.00f;
    bool allow_similarity_scale = true;
    float metric_minimum_scale = 0.75f;
    float metric_maximum_scale = 1.30f;
    float metric_maximum_rmse_m = 0.10f;
    bool require_mutual_descriptor_match = true;

    // Stable bridge frames and optional reference-map descriptor matches are
    // unary anchors. They are held to stricter residual gates than a segment
    // to segment edge because they are allowed to move a whole component.
    int minimum_anchor_features = 6;
    float maximum_anchor_rmse_m = 0.25f;
    // Online prior poses can establish a bounded trajectory-only similarity
    // before historical relocalization spans the full coordinate segment.
    float pose_anchor_minimum_local_baseline_m = 0.50f;
    // A direct 3-D fit from the pooled segment feature set to the reference
    // map can move an entire local trajectory segment. Require stronger
    // geometric support than a segment-to-segment edge so this path cannot
    // bypass the historical-anchor consensus gate with a small match set.
    int minimum_reference_map_anchor_inliers = 25;
    float minimum_reference_map_anchor_inlier_ratio = 0.60f;
    float maximum_cycle_error_m = 0.45f;
    float maximum_cycle_rotation_deg = 12.0f;
    int maximum_propagation_hops = 32;
    bool refine_propagated_transforms = true;

    // A coordinate reset can split two otherwise continuous portions of the
    // camera trajectory into different local segments.  When no descriptor
    // edge survives that boundary, a short temporal bridge may carry a
    // trusted neighbouring segment's global pose across the reset.  The
    // result is provisional and remains subject to the observation audit.
    // Enable explicitly for diagnostic trajectories only. The normal path
    // requires visual correspondences across a reset.
    bool temporal_bridge_enabled = false;
    int temporal_bridge_max_frame_gap = 1;
    // Keep the default to one reset boundary. Longer provisional chains can
    // be enabled explicitly, but their uncertainty is not map-update evidence.
    int temporal_bridge_max_hops = 1;
    // Temporal bridging carries an SE(3) transform and therefore cannot
    // recover the scale of a pre-metric local segment. Require metric-ready
    // boundary poses by default; callers may opt into trajectory-only
    // provisional bridging when they explicitly accept unknown scale.
    bool temporal_bridge_require_metric = true;
    // Deprecated: local-origin distance is arbitrary and is not a valid
    // bridge gate. Retained for source compatibility.
    float temporal_bridge_max_local_origin_m = 2.0f;
    // Maximum camera-center displacement from a boundary pose to its nearest
    // valid inward pose, checked independently in each metric segment.
    float temporal_bridge_max_local_step_m = 1.0f;

    // Archived-frame relocalization supplies additional unary anchors when a
    // reference map is available. It remains read-only until the caller
    // performs the later reliability audit.
    bool historical_relocalization_enabled = true;
    HistoricalRelocalizationConfig historical_relocalization =
        HistoricalRelocalizationConfig();

    // Jointly refine all resolved segment-to-map Sim(3) transforms after the
    // validated anchor/edge graph has been built.  This is a posterior
    // trajectory operation: it never changes the live Atlas while a query is
    // running.
    bool global_pose_graph_refinement = true;
    int global_pose_graph_iterations = 8;
    float global_pose_graph_huber_delta = 0.35f;
    float global_pose_graph_anchor_weight = 2.0f;
    float global_pose_graph_edge_weight = 1.0f;
    // Keep the initial validated propagation as a soft prior. This prevents a
    // weakly constrained component with one absolute anchor from moving by a
    // large arbitrary similarity merely to reduce noisy cycle residuals.
    float global_pose_graph_initial_weight = 0.50f;
    // Do not apply a posterior graph solution that moves a segment too far
    // from its already validated propagation result. These limits are checked
    // per movable segment and reject the whole refinement when any one fails.
    float global_pose_graph_max_translation_correction_m = 0.75f;
    float global_pose_graph_max_rotation_correction_deg = 10.0f;
    float global_pose_graph_max_log_scale_correction = 0.12f;

    // Posterior frame-level refinement from the archived local camera
    // motion.  These are visual/metric relative factors, not synthetic IMU
    // measurements: only consecutive metric frames from the same coordinate
    // generation are connected.  Coordinate/reset boundaries are hard cuts.
    bool frame_motion_refinement = true;
    int frame_motion_iterations = 5;
    float frame_motion_huber_delta = 0.35f;
    float frame_motion_relative_weight = 0.25f;
    // Non-anchor map poses are only initialization estimates, not independent
    // observations. Keep their unary prior weak so visual relative motion and
    // trusted global anchors can correct accumulated drift.
    float frame_motion_absolute_weight = 0.01f;
    float frame_motion_anchor_weight = 2.0f;
    float frame_motion_initial_weight = 0.005f;
    float frame_motion_max_translation_correction_m = 0.50f;
    float frame_motion_max_rotation_correction_deg = 8.0f;
    // Refine only intervals bracketed by two trusted absolute anchors whose
    // archive frame-index separation is within this limit. A one-sided tail
    // remains at its original estimate because it has no drift closure.
    int frame_motion_max_anchor_gap_frames = 240;
};

struct RetroactiveSegmentInfo {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t segment_id = 0;
    uint64_t map_id = 0;
    uint64_t coordinate_revision = 0;
    uint64_t visual_recovery_epoch = 0;
    uint64_t bridge_generation = 0;
    std::size_t first_frame_slot = 0;
    std::size_t last_frame_slot = 0;
    int first_frame_index = -1;
    int last_frame_index = -1;
};

struct RetroactiveSegmentTransform {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    RetroactiveSegmentInfo segment;
    RetroactiveSegmentStatus status = RetroactiveSegmentStatus::UNRESOLVED;
    RetroactiveSimilarity map_from_segment;
    std::size_t anchor_matches = 0;
    std::size_t edge_matches = 0;
    std::size_t inliers = 0;
    float inlier_ratio = 0.0f;
    float rmse_m = 0.0f;
    float spatial_span_m = 0.0f;
    float cycle_error_m = 0.0f;
    float cycle_rotation_deg = 0.0f;
    int propagation_hops = -1;
    std::string reason;
};

struct RetroactiveFramePose {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    std::size_t frame_slot = 0;
    int frame_index = -1;
    uint64_t segment_id = 0;
    bool resolved = false;
    bool stable_anchor = false;
    // Historical PnP poses are always retained at their exact frame. Only
    // candidates that also passed segment-wide scale and consensus checks
    // become strong unary anchors in the frame-motion graph.
    bool historical_pnp_consensus = false;
    // camera_from_map is the SE(3) pose obtained after applying the segment
    // similarity. Scale is necessarily represented by the camera centre; the
    // returned orientation remains a proper rotation.
    Sophus::SE3f camera_from_map = Sophus::SE3f();
    RetroactiveSimilarity map_from_local;
    std::string reason;
};

struct RetroactiveRegistrationReport {
    std::size_t segments = 0;
    std::size_t edges = 0;
    std::size_t accepted_edges = 0;
    std::size_t anchored_segments = 0;
    std::size_t propagated_segments = 0;
    std::size_t cycle_rejected_segments = 0;
    std::size_t temporal_bridged_segments = 0;
    std::size_t temporal_bridge_rejected = 0;
    std::size_t unresolved_segments = 0;
    std::size_t resolved_frames = 0;
    std::size_t unresolved_frames = 0;
    bool global_pose_graph_applied = false;
    int global_pose_graph_iterations = 0;
    std::size_t global_pose_graph_nodes = 0;
    std::size_t global_pose_graph_edges = 0;
    std::size_t global_pose_graph_anchors = 0;
    float global_pose_graph_rmse_before = 0.0f;
    float global_pose_graph_rmse_after = 0.0f;
    float global_pose_graph_anchor_rmse_before = 0.0f;
    float global_pose_graph_anchor_rmse_after = 0.0f;
    bool frame_motion_refinement_applied = false;
    int frame_motion_refinement_iterations = 0;
    std::size_t frame_motion_refinement_nodes = 0;
    std::size_t frame_motion_refinement_edges = 0;
    std::size_t frame_motion_refinement_anchors = 0;
    float frame_motion_rmse_before = 0.0f;
    float frame_motion_rmse_after = 0.0f;
    std::size_t frame_motion_refinement_windows = 0;
    std::size_t frame_motion_refinement_windows_applied = 0;
    std::size_t frame_motion_refinement_windows_rejected = 0;
    std::size_t frame_motion_refinement_supported_nodes = 0;
    std::size_t historical_frames_considered = 0;
    std::size_t historical_candidates = 0;
    std::size_t historical_accepted = 0;
    std::size_t historical_rejected = 0;
    std::size_t historical_tentative = 0;
    std::size_t historical_tentative_confirmed = 0;
    std::size_t historical_tentative_segment_confirmed = 0;
    std::size_t historical_anchored_segments = 0;
};

struct RetroactiveSubmapResult {
    std::vector<RetroactiveSegmentInfo,
                Eigen::aligned_allocator<RetroactiveSegmentInfo>> segments;
    std::vector<RetroactiveSegmentTransform,
                Eigen::aligned_allocator<RetroactiveSegmentTransform>>
        transforms;
    std::vector<RetroactiveFramePose,
                Eigen::aligned_allocator<RetroactiveFramePose>> poses;
    HistoricalAnchorCandidateVector historical_candidates;
    RetroactiveRegistrationReport report;

    void Clear();
};

// Read-only conversion report for observations recovered from a resolved
// retroactive segment. This report is intentionally separate from the sparse
// RGB audit: it describes coordinate conversion, while the audit decides
// whether converted observations may enter the persistent map.
struct RetroactiveObservationReport {
    std::size_t input_frames = 0;
    std::size_t resolved_frames = 0;
    std::size_t unresolved_frames = 0;
    std::size_t skipped_provisional_frames = 0;
    std::size_t skipped_ineligible_frames = 0;
    std::size_t input_observations = 0;
    std::size_t output_observations = 0;
    std::size_t skipped_stable_frames = 0;
    std::size_t skipped_non_metric_frames = 0;
    // Frames that were not eligible during online tracking but were admitted
    // by the posterior segment registration audit.  These are the only
    // non-eligible frames allowed to contribute retroactive map evidence.
    std::size_t retroactive_audited_frames = 0;
    std::size_t skipped_unreliable_resolved_frames = 0;
    std::size_t skipped_invalid_geometry = 0;
    std::size_t skipped_missing_descriptor = 0;
};

// Offline registration of unanchored local submaps. The routine never
// mutates the archive or VisualFeatureMap.  It first uses stable bridge
// frames (and optional reference-map landmarks) as anchors, then joins local
// segments with robust descriptor/3-D similarity edges and propagates only
// through a validated graph. Components without a path to a stable anchor
// remain UNRESOLVED so callers cannot accidentally update the map with them.
class RetroactiveSubmapRegistration {
public:
    // Relocalize archived frame features against the trusted visual map.
    // Historical PnP requires a compatible keyframe sidecar so appended
    // unverified landmarks cannot enter the pose estimate. PnP measurements
    // are retained only at their exact frame; a same-segment consensus is
    // required before they anchor the whole local segment.
    static bool RelocalizeHistoricalFrames(
        const ExplorationSubmap& archive,
        const VisualFeatureMap& reference_map,
        const HistoricalRelocalizationConfig& config,
        HistoricalAnchorCandidateVector* output,
        HistoricalRelocalizationReport* report = nullptr,
        std::string* error = nullptr,
        const VisualCameraModel* camera = nullptr,
        const VisualKeyframeIndex* keyframe_index = nullptr);

    // Convert all resolved archive frames into the reference-map coordinate
    // system using the final segment Sim(3) solution. By default observations
    // from frames that already had a stable online bridge are omitted because
    // the ordinary finalized bridge path already supplies them; set
    // includeStableFrames when a complete retroactive replay is desired.
    static bool BuildRetroactiveObservations(
        const ExplorationSubmap& archive,
        const RetroactiveSubmapResult& registration,
        VisualFeatureObservationVector* output,
        RetroactiveObservationReport* report = nullptr,
        bool includeStableFrames = false,
        std::string* error = nullptr);

    static bool Register(
        const ExplorationSubmap& archive,
        const RetroactiveSubmapConfig& config,
        RetroactiveSubmapResult* output,
        const VisualFeatureMap* reference_map = nullptr,
        std::string* error = nullptr,
        const VisualCameraModel* reference_camera = nullptr,
        const VisualKeyframeIndex* reference_keyframe_index = nullptr);

    // Re-run the frame-level posterior motion pass on an already registered
    // result. This is useful when a caller has added a bounded absolute pose
    // measurement after registration; the operation is atomic and leaves the
    // result unchanged when its safety gate rejects the update.
    static bool RefineFrameMotion(
        const ExplorationSubmap& archive,
        const RetroactiveSubmapConfig& config,
        RetroactiveSubmapResult* result,
        std::string* error = nullptr);
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_RETROACTIVE_SUBMAP_H
