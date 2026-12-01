#ifndef ORB_SLAM3_VISUAL_FEATURE_MAP_H
#define ORB_SLAM3_VISUAL_FEATURE_MAP_H

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class Map;
class MapPoint;

enum class VisualLandmarkGeometryRejection : uint8_t {
    NONE = 0,
    INVALID_LANDMARK = 1,
    NONFINITE_POSITION = 2,
    INSUFFICIENT_OBSERVATIONS = 3,
    INSUFFICIENT_PARALLAX = 4,
    DISTANCE_OUTLIER = 5
};

const char* VisualLandmarkGeometryRejectionName(
    VisualLandmarkGeometryRejection rejection);

struct VisualLandmarkGeometryConfig {
    bool enabled = true;
    std::size_t minimum_keyframe_observations = 2;
    float minimum_parallax_deg = 1.0f;
    std::size_t minimum_distance_group_samples = 8;

    // Distances are evaluated in log space, so a uniform rescaling of a
    // monocular map does not change which landmarks pass. The lower-bound
    // ratio keeps this gate conservative when the robust spread is tiny.
    float distance_log_mad_multiplier = 4.0f;
    float minimum_distance_outlier_ratio = 10.0f;
};

struct VisualLandmarkGeometrySample {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    std::vector<Eigen::Vector3f,
                Eigen::aligned_allocator<Eigen::Vector3f>> camera_centers;
    // Parallel observation-group identities. MapPoint evaluation uses the
    // observing KeyFrame ID, allowing each view to establish its own robust
    // distance distribution across landmarks.
    std::vector<uint64_t> camera_group_ids;
};

using VisualLandmarkGeometrySampleVector = std::vector<
    VisualLandmarkGeometrySample,
    Eigen::aligned_allocator<VisualLandmarkGeometrySample>>;

struct VisualLandmarkGeometryDecision {
    bool accepted = false;
    VisualLandmarkGeometryRejection rejection =
        VisualLandmarkGeometryRejection::INVALID_LANDMARK;
    std::size_t valid_keyframe_observations = 0;
    std::size_t distance_modeled_observations = 0;
    std::size_t distance_observations_rejected = 0;
    float maximum_parallax_deg = 0.0f;
    float median_observation_distance = -1.0f;
    float maximum_distance_to_group_median_ratio = -1.0f;
    float maximum_distance_to_group_limit_ratio = -1.0f;
};

struct VisualLandmarkGeometryReport {
    // MapPoint-backed callers may pass vectors aligned with image keypoints,
    // where null entries are expected. Keep the total slot count while
    // reporting actual candidates separately so null tracking slots are not
    // mistaken for rejected landmarks.
    std::size_t input_landmarks = 0;
    std::size_t non_null_landmarks = 0;
    std::size_t null_landmark_slots = 0;
    std::size_t accepted_landmarks = 0;
    std::size_t rejected_invalid_landmark = 0;
    std::size_t rejected_nonfinite_position = 0;
    std::size_t rejected_insufficient_observations = 0;
    std::size_t rejected_insufficient_parallax = 0;
    std::size_t rejected_distance_outlier = 0;
    std::size_t distance_groups_evaluated = 0;
    std::size_t distance_observations_rejected = 0;
    std::size_t distance_distribution_landmarks = 0;

    // These remain in the source map's units. Their ratios, and all gate
    // decisions, are invariant to a uniform monocular scale change.
    float median_observation_distance = -1.0f;
    float log_distance_mad = -1.0f;
    float maximum_observation_distance = -1.0f;
};

// Lifecycle is deliberately conservative: a feature is only downgraded when
// it was expected to be visible and failed to match.  Obsolete and replaced
// records remain in the file so old map geometry is auditable. They are not
// eligible to consume later update observations.
enum class VisualFeatureLifecycleState : uint8_t {
    ACTIVE = 0,
    UNCERTAIN = 1,
    OBSOLETE = 2,
    REPLACED = 3
};

const char* VisualFeatureLifecycleStateName(
    VisualFeatureLifecycleState state);

// A compact, persistent representation of the part of an ORB-SLAM map that
// is needed for image-based relocalization.  It deliberately does not store
// keyframe graph state or dense geometry.
struct VisualFeature {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    cv::Mat descriptor;  // 1 x 32, CV_8U
    // A small appearance bank for this landmark.  descriptor is retained as
    // the representative entry for v1/v2 compatibility; the bank is
    // serialized in v3 and may contain several view-specific ORB rows.
    std::vector<cv::Mat> descriptors;
    uint32_t observations = 0;

    VisualFeatureLifecycleState lifecycle =
        VisualFeatureLifecycleState::ACTIVE;
    uint32_t successful_matches = 0;
    uint32_t consecutive_failures = 0;
    uint32_t consecutive_successes = 0;
    double last_observation_time = -1.0;
    uint32_t source_count = 0;
    uint32_t last_source_id = 0;

    // Running stability statistics over matched evidence. The variance
    // fields use the population convention (M2 / successful_matches).
    float mean_reprojection_error_px = 0.0f;
    float reprojection_error_variance_px2 = 0.0f;
    float mean_position_error_m = 0.0f;
    float position_error_variance_m2 = 0.0f;

    // Approximate RMS 3-D position sigma from fixed-pose triangulation.
    // Negative means that the map has no such geometry estimate.
    float triangulation_position_sigma_m = -1.0f;

    // In the legacy audited update path, appended landmarks wait for anchored
    // image validation. The whole-scan path sets this when registered SLAM
    // geometry crosses the voxel occupancy threshold.
    uint32_t trusted_map_validation_count = 0;
    uint32_t last_trusted_validation_source_id = 0;
    int32_t last_trusted_validation_frame = -1;
    bool globally_verified = false;
};

using VisualFeatureVector = std::vector<
    VisualFeature, Eigen::aligned_allocator<VisualFeature>>;

struct VisualCameraModel {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    int width = 0;
    int height = 0;
    std::vector<float> distortion;
};

enum class VisualObservationGeometrySource : uint8_t {
    UNKNOWN = 0,
    TRIANGULATED_MAP_POINT = 1,
    DEPTH_MEASUREMENT = 2
};

constexpr uint64_t kInvalidVisualTrackId =
    std::numeric_limits<uint64_t>::max();
constexpr std::size_t kInvalidVisualFeatureIndex =
    std::numeric_limits<std::size_t>::max();

enum class VisualObservationOrigin : uint8_t {
    STABLE_BRIDGE = 0,
    CLOSED_SLAM_GAP = 1,
    // Observation was recovered by the offline historical relocalization and
    // retroactive segment registration pass. It is still subject to the same
    // positive-only RGB/geometric audit before persistence.
    RETROACTIVE_RELOCALIZATION = 2,
    // A finalized local SLAM map was aligned to the prior feature map after
    // the scan. This frame conversion is for map-update observations only;
    // it never changes the local SLAM trajectory.
    POST_SCAN_MAP_REGISTRATION = 3,
    // Positive-only prior-image appearance evidence. Its XYZ is the existing
    // landmark identity, never a new triangulation or geometry measurement.
    POST_SCAN_PRIOR_APPEARANCE = 4,
};

// A feature observed during a fallback interval. Its position must already
// be expressed in the persistent reference-map frame.
struct VisualFeatureObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    Eigen::Vector3f camera_center = Eigen::Vector3f::Zero();
    Eigen::Vector2f pixel = Eigen::Vector2f::Zero();
    int octave = -1;
    float inverse_sigma2 = -1.0f;
    Eigen::Matrix3f map_from_camera_rotation = Eigen::Matrix3f::Identity();
    cv::Mat descriptor;  // 1 x 32, CV_8U
    double timestamp = 0.0;
    int frame_index = -1;
    uint32_t source_id = 0;
    uint8_t observation_origin = static_cast<uint8_t>(
        VisualObservationOrigin::STABLE_BRIDGE);
    uint64_t track_id = kInvalidVisualTrackId;
    uint64_t bridge_generation = 0;
    uint64_t segment_id = 0;
    int anchor_age_frames = -1;
    uint32_t triangulation_observations = 0;
    // Transient diagnostics for RGB-only update auditing.  These fields are
    // not serialized in the persistent .vmap format.  The combined position
    // uncertainty is the root-sum-square of the available components.
    float local_position_uncertainty_m = -1.0f;
    float bridge_translation_uncertainty_m = -1.0f;
    float bridge_rotation_uncertainty_m = -1.0f;
    float position_uncertainty_m = -1.0f;
    bool has_camera_center = false;
    bool has_projection_geometry = false;
    VisualObservationGeometrySource geometry_source =
        VisualObservationGeometrySource::UNKNOWN;
};

// Combine independent position-uncertainty sigmas in metres.  Optional
// uncertainty values use -1 for unknown; if any contribution is unknown, the
// combined value remains unknown instead of treating the missing error as 0.
float CombineIndependentPositionUncertaintyM(float first_uncertainty_m,
                                             float second_uncertainty_m);

using VisualFeatureObservationVector = std::vector<
    VisualFeatureObservation,
    Eigen::aligned_allocator<VisualFeatureObservation>>;

// Parallel to an input VisualFeatureObservationVector.  An entry is either
// the persistent feature that consumed that observation or
// kInvalidVisualFeatureIndex when the observation stayed pending/rejected.
using VisualFeatureObservationAssociationVector = std::vector<std::size_t>;

struct VisualFeatureMapUpdateConfig {
    // MergeCommittedLandmarks counts ACTIVE/UNCERTAIN records. Recoverable
    // OBSOLETE/REPLACED history retains stable IDs without using live slots.
    // The historical AppendConfirmedObservations API keeps its total cap.
    std::size_t max_features = 100000;
    // Whole-scan additions only. Keep multiple useful features per occupied
    // voxel while bounding new density; inherited features are not evicted.
    std::size_t maximum_new_landmarks_per_voxel = 8;
    float landmark_budget_voxel_size_m = 0.05f;
    int minimum_confirmations = 3;
    int minimum_frame_gap = 3;
    float maximum_position_spread_m = 0.12f;
    int maximum_descriptor_distance = 55;
    float existing_position_tolerance_m = 0.15f;
    std::size_t maximum_pending_clusters = 20000;

    // Online RGB map updates should only consume triangulated, well-localized
    // observations when the caller enables these optional gates.  Unknown
    // legacy geometry (UNKNOWN) remains accepted for API compatibility.
    int minimum_triangulation_observations = 0;
    float maximum_position_uncertainty_m = -1.0f;
    bool use_position_uncertainty_weights = true;
    bool refine_existing_geometry = true;
    bool preserve_existing_records = false;

    void ApplyRelaxedUpdateProfile() {
        minimum_confirmations = 2;
        minimum_frame_gap = 1;
        maximum_position_spread_m = 0.20f;
        maximum_descriptor_distance = 80;
        existing_position_tolerance_m = 0.15f;
        minimum_triangulation_observations = 2;
        maximum_position_uncertainty_m = 0.75f;
        // Expand the map without moving its high-accuracy reference geometry.
        refine_existing_geometry = false;
    }
};

struct VisualFeatureMapUpdateReport {
    std::size_t input_observations = 0;
    std::size_t valid_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t matched_existing_features = 0;
    std::size_t confirmed_features = 0;
    std::size_t pending_clusters = 0;
    std::size_t capacity_rejections = 0;
    std::size_t triangulation_rejections = 0;
    std::size_t uncertainty_rejections = 0;
    std::size_t reoptimized_existing_features = 0;
    // Whole-scan merge budget diagnostics; retained history is not counted.
    std::size_t capacity_live_before = 0;
    std::size_t capacity_live_after = 0;
    std::size_t restored_features = 0;
    std::size_t local_capacity_rejections = 0;
};

struct VisualFeatureLifecycleConfig {
    int failures_to_uncertain = 3;
    int failures_to_obsolete = 8;
    int successes_to_reactivate = 2;
    // Consecutive image frames are highly correlated. A visible miss is
    // counted at most once within this many frames for a given source; a
    // source change always provides independent evidence.
    int minimum_failure_frame_gap = 1;
    // Experimental RGB-only negative-evidence gate. A successful geometric
    // match is always retained. When enabled, an unmatched feature ages only
    // if the current camera-to-landmark ray is close to at least one viewing
    // ray stored in the persistent keyframe sidecar.
    bool require_viewpoint_compatibility = false;
    float maximum_viewpoint_angle_deg = 60.0f;
    // Only the independent reference-image audit may restore a soft-retired
    // point. Ordinary matching and new-geometry association keep it excluded.
    bool allow_obsolete_reactivation = false;
    bool allow_verified_revalidation = false;
    // Enabled only for independently replayed frozen-image evidence.
    bool allow_unverified_candidate_validation = false;
    // Current-run validation retains the existing two-view rule. Frozen-image
    // cross-run candidate maintenance uses at least three independent views.
    int minimum_trusted_validation_count = 2;
};

struct VisualFeatureLifecycleEvidence {
    std::size_t feature_index = 0;
    bool predicted_visible = false;
    bool matched = false;
    double timestamp = -1.0;
    int frame_index = -1;
    uint32_t source_id = 0;
    float reprojection_error_px = -1.0f;
    float position_error_m = -1.0f;
    // Transient metadata derived from the keyframe sidecar. It is deliberately
    // attached to evidence rather than serialized in .vmap so the same frame
    // evidence can be evaluated under multiple lifecycle policies.
    bool reference_viewpoint_known = false;
    float minimum_viewpoint_angle_deg = -1.0f;
    // Set only for an appended feature matched while the camera pose itself
    // was supported by trusted global-map landmarks.
    bool trusted_map_validation = false;
};

struct VisualFeatureAppearanceUpdateConfig {
    int minimum_confirmations = 3;
    int minimum_frame_gap = 5;
    int maximum_descriptor_distance = 55;
    int maximum_appearance_distance = 32;
};

struct VisualFeatureAppearanceUpdateReport {
    std::size_t input_observations = 0;
    std::size_t valid_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t duplicate_observations = 0;
    std::size_t conflicting_observations = 0;
    std::size_t features_supported = 0;
    std::size_t features_rejected_support = 0;
    std::size_t features_refreshed = 0;
    std::size_t descriptor_rows_added = 0;
    std::size_t descriptor_rows_replaced = 0;
    std::size_t duplicate_appearances = 0;
    std::size_t saturated_appearances_preserved = 0;
    std::size_t accepted_observations = 0;
    // Always zero: this API has no geometry or landmark-creation path.
    std::size_t geometry_updates = 0;
    std::size_t appended_features = 0;
};

using VisualFeatureLifecycleEvidenceVector = std::vector<
    VisualFeatureLifecycleEvidence>;

struct VisualFeatureLifecycleReport {
    std::size_t input_evidence = 0;
    std::size_t visible_evidence = 0;
    std::size_t matched_evidence = 0;
    std::size_t ignored_unobserved = 0;
    std::size_t temporally_suppressed = 0;
    std::size_t viewpoint_checked = 0;
    std::size_t viewpoint_compatible = 0;
    std::size_t viewpoint_suppressed = 0;
    std::size_t viewpoint_unknown = 0;
    std::size_t invalid_evidence = 0;
    std::size_t became_uncertain = 0;
    std::size_t became_obsolete = 0;
    std::size_t reactivated = 0;
    std::size_t newly_verified = 0;
};

class VisualFeatureMap {
public:
    // Select usable MapPoints from one ORB-SLAM map.  Points are ordered by
    // observation count, which makes maxFeatures a predictable quality cap.
    static bool FromMap(Map* map,
                        std::size_t maxFeatures,
                        int minimumObservations,
                        VisualFeatureMap* output,
                        std::string* error = nullptr);

    static bool FromMap(
        Map* map,
        std::size_t maxFeatures,
        int minimumObservations,
        const VisualLandmarkGeometryConfig& geometryConfig,
        VisualFeatureMap* output,
        VisualLandmarkGeometryReport* geometryReport,
        std::string* error = nullptr);

    // The sample overload keeps the scale-independent geometry policy
    // directly testable. EvaluateMapPointGeometry gathers the same inputs
    // from live ORB-SLAM MapPoints for reference export and fallback updates.
    static bool EvaluateLandmarkGeometry(
        const VisualLandmarkGeometrySampleVector& samples,
        const VisualLandmarkGeometryConfig& config,
        std::vector<VisualLandmarkGeometryDecision>* decisions,
        VisualLandmarkGeometryReport* report = nullptr,
        std::string* error = nullptr);

    static bool EvaluateMapPointGeometry(
        const std::vector<MapPoint*>& mapPoints,
        const VisualLandmarkGeometryConfig& config,
        std::vector<VisualLandmarkGeometryDecision>* decisions,
        VisualLandmarkGeometryReport* report = nullptr,
        std::string* error = nullptr);

    bool Save(const std::string& path,
              const VisualCameraModel& camera,
              std::string* error = nullptr) const;

    bool SaveAtomic(const std::string& path,
                    const VisualCameraModel& camera,
                    std::string* error = nullptr) const;

    static bool Load(const std::string& path,
                     VisualFeatureMap* output,
                     VisualCameraModel* camera,
                     std::string* error = nullptr);

    // Replace the records after validating their shape.  This is mainly
    // useful for deterministic tests and small offline import tools; normal
    // map export uses FromMap().
    bool SetFeatures(VisualFeatureVector features,
                     std::string* error = nullptr);

    // Offline builders that reuse live ORB-SLAM tracks can preserve the
    // source MapPoint IDs so a matching keyframe sidecar can be generated in
    // the same process. The IDs remain transient and are not serialized.
    bool SetFeatures(VisualFeatureVector features,
                     std::vector<uint64_t> mapPointIds,
                     std::string* error);

    // Transform all feature positions with a similarity transform.  This is
    // used when a monocular SLAM map is converted to a metric reference frame.
    bool TransformPositions(float scale,
                            const Eigen::Matrix3f& rotation,
                            const Eigen::Vector3f& translation,
                            std::string* error = nullptr);

    // Append only observations with independent temporal support and
    // consistent 3-D positions. Existing features are never removed.
    bool AppendConfirmedObservations(
        const VisualFeatureObservationVector& observations,
        const VisualFeatureMapUpdateConfig& config =
            VisualFeatureMapUpdateConfig(),
        VisualFeatureMapUpdateReport* report = nullptr,
        std::string* error = nullptr,
        VisualFeatureObservationAssociationVector* associations = nullptr);

    // Merge final SLAM tracks whose voxels have already crossed the occupancy
    // threshold. Keep existing XYZ and stable IDs; no second track-clustering
    // or independent activation gate. Actual measured descriptor rows populate
    // each landmark's appearance bank and returned keyframe associations.
    // Restore matching obsolete records before appending new tracks, subject
    // to the same live-feature budget. Retired records remain serialized.
    bool MergeCommittedLandmarks(
        const VisualFeatureObservationVector& observations,
        const VisualFeatureMapUpdateConfig& config,
        VisualFeatureMapUpdateReport* report = nullptr,
        std::string* error = nullptr,
        VisualFeatureObservationAssociationVector* associations = nullptr,
        const std::vector<std::size_t>& restorable_features = {});

    // Consume independently PnP-audited appearances by exact landmark ID.
    // Preserve representative descriptor, XYZ, uncertainty and verification.
    // acceptedAssociations is parallel to observations; rejected rows become
    // kInvalidVisualFeatureIndex and must not enter saved route records.
    bool UpdateConfirmedAppearances(
        const VisualFeatureObservationVector& observations,
        const VisualFeatureObservationAssociationVector& associations,
        const VisualFeatureAppearanceUpdateConfig& config,
        VisualFeatureAppearanceUpdateReport* report = nullptr,
        std::string* error = nullptr,
        VisualFeatureObservationAssociationVector* acceptedAssociations = nullptr);

    // Apply per-frame visibility/matching evidence. A failed observation is
    // counted only when predicted_visible is true; unknown or occluded
    // regions therefore do not age a feature. This operation never erases a
    // feature record.
    bool ApplyLifecycleEvidence(
        const VisualFeatureLifecycleEvidenceVector& evidence,
        const VisualFeatureLifecycleConfig& config =
            VisualFeatureLifecycleConfig(),
        VisualFeatureLifecycleReport* report = nullptr,
        std::string* error = nullptr);

    bool MarkFeatureObsolete(std::size_t featureIndex,
                             std::string* error = nullptr);
    bool MarkFeatureReplaced(std::size_t featureIndex,
                             std::string* error = nullptr);

    void Clear();
    std::size_t Size() const { return mFeatures.size(); }
    bool Empty() const { return mFeatures.empty(); }
    const VisualFeatureVector& Features() const { return mFeatures; }

    // During reference-map export, keep the originating ORB-SLAM MapPoint
    // identifiers in process memory.  They are intentionally not serialized:
    // the persistent .vmap format remains independent of a live ORB-SLAM
    // Atlas, while the optional keyframe retrieval sidecar can use this
    // association to connect keyframe descriptors to exported landmarks.
    const std::vector<uint64_t>& TransientMapPointIds() const {
        return mTransientMapPointIds;
    }

    // Stable hash of the first ``count`` records' geometry and descriptors.
    // It is used by the optional keyframe sidecar to detect a map rebuilt with
    // different feature ordering while still allowing append-only updates.
    uint64_t PrefixFingerprint(std::size_t count) const;

private:
    // Process-local temporal evidence. Keeping one stamp per source prevents
    // an observation from another input source from erasing the frame/time
    // gap that still applies to an earlier source.
    struct TemporalEvidenceStamp {
        uint32_t source_id = 0;
        int frame_index = -1;
        double timestamp = -1.0;
    };

    struct PendingCluster {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
        cv::Mat representative_descriptor;
        // Independent temporal supports used to keep the representative
        // descriptor deterministic while a track-level batch is assembled.
        // Pending state is process-local and is never serialized to .vmap.
        std::vector<cv::Mat> descriptor_samples;
        std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>
            positions;
        // Per-observation uncertainty is process-local and accompanies the
        // positions so a pending track can be reweighted over several calls.
        std::vector<float> position_uncertainties;
        double position_weight_sum = 0.0;
        int confirmations = 0;
        int last_frame_index = -1;
        double last_timestamp = -1.0;
        uint32_t last_source_id = 0;
        std::vector<uint32_t> source_ids;
        std::vector<TemporalEvidenceStamp> source_evidence;
    };

    using PendingClusterVector = std::vector<
        PendingCluster, Eigen::aligned_allocator<PendingCluster>>;

    VisualFeatureVector mFeatures;
    PendingClusterVector mPendingClusters;

    // Parallel to mFeatures and intentionally not serialized. It extends the
    // persisted last-source/time fields with per-source frame state while a
    // map remains live in one process.
    std::vector<std::vector<TemporalEvidenceStamp>>
        mLastObservationAssociationEvidence;

    // Parallel to mFeatures while a map is being exported.  Loaded maps and
    // maps assembled through SetFeatures contain kInvalidVisualTrackId values.
    std::vector<uint64_t> mTransientMapPointIds;

    struct LifecycleEvidenceStamp {
        int frame_index = -1;
        double timestamp = -1.0;
        uint32_t source_id = 0;
        bool valid = false;
    };
    // These stamps are deliberately process-local. They prevent a burst of
    // adjacent frames from dominating one query while keeping v1/v2 map file
    // compatibility and resetting naturally for a fresh query process.
    std::vector<LifecycleEvidenceStamp> mLastLifecycleEvidence;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_VISUAL_FEATURE_MAP_H
