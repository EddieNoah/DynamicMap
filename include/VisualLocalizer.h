#ifndef ORB_SLAM3_VISUAL_LOCALIZER_H
#define ORB_SLAM3_VISUAL_LOCALIZER_H

#include "VisualFeatureMap.h"
#include "VisualKeyframeIndex.h"
#include "GlobalPosePrior.h"
#include "ExplorationSubmap.h"

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class ORBextractor;

struct VisualQueryFeatures {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    int image_width = 0;
    int image_height = 0;
};

// A known association between a persistent landmark and an image pixel.
// pixel uses the same (possibly distorted) effective-image coordinates as
// VisualQueryFeatures::keypoints.
struct VisualTrackedFeature {
    int feature_index = -1;
    cv::Point2f pixel;
    int octave = -1;
};

// A map identity associated with an actual row of the current ORB packet.
// Temporal association keeps this identity; it does not supply a pose prior.
struct VisualQueryMapAssociation {
    int feature_index = -1;
    int query_feature_index = -1;
    float descriptor_distance = 0.0f;
};

// Controls the descriptor gate used when relocalizing a value-only archived
// exploration frame.  The pose itself is still estimated by the same
// trusted-map PnP path as LocalizeTrackedPixels().  Non-positive distance/
// minimum-match values and a non-finite ratio use the corresponding
// VisualLocalizationConfig value.
struct VisualArchivedFrameRelocalizationConfig {
    int maximum_descriptor_distance = -1;
    float descriptor_ratio = -1.0f;
    int minimum_descriptor_matches = -1;
    bool require_mutual_descriptor_match = true;
    // Require compatible sidecar provenance and exclude unverified appended
    // landmarks before descriptor matching as well as before PnP.
    bool trusted_map_features_only = false;
};

// A lightweight global retrieval stage. It ranks persistent-map landmarks by
// descriptor votes, then restricts the expensive one-to-one matcher and PnP
// verification to the highest-scoring candidate set. The exhaustive matcher
// remains an automatic fallback when retrieval is sparse or geometrically
// unsuccessful.
struct VisualRetrievalConfig {
    bool enabled = true;
    int top_k_per_query = 4;
    int maximum_candidates = 4096;
    int minimum_candidates = 64;
    int maximum_hamming_distance = 96;
    // Prefer a persistent image-level keyframe sidecar when one is loaded.
    // Landmark-level descriptor voting remains the fallback path.
    bool use_persistent_keyframes = true;
    // A keyframe sidecar stores one representative descriptor per landmark.
    // When landmarks also have view-specific descriptor banks, the default
    // fail-open path supplements them with landmark-level retrieval. This
    // opt-in mode tests keyframe-restricted proposals while MatchDescriptors
    // still searches every descriptor in each selected landmark's bank.
    bool allow_keyframe_candidates_with_appearance_bank = false;
    // Experimental path: estimate an independent PnP hypothesis for each
    // retrieved keyframe instead of fitting one mixed-keyframe union.
    bool independent_keyframe_hypotheses = false;
    int top_keyframes = 8;
    bool supplement_route_records = false;
    // Runtime-only binary descriptor proposal used by the persistent
    // keyframe index. These knobs do not change the serialized sidecar.
    bool use_keyframe_coarse_index = true;
    int keyframe_coarse_search_neighbours = 32;
    int keyframe_coarse_max_query_descriptors = 400;
    int keyframe_coarse_max_candidates = 1400;
};

struct VisualLocalizationConfig {
    int orb_features = 2000;
    float orb_scale_factor = 1.2f;
    int orb_levels = 8;
    int orb_initial_fast_threshold = 20;
    int orb_minimum_fast_threshold = 7;

    int max_hamming_distance = 80;
    float descriptor_ratio = 0.80f;
    // When strict matching fails, optionally retry while keeping the query to
    // map ratio test and mutual-best check but relaxing only the reverse ratio.
    // This is disabled by default and never changes the pose acceptance gates.
    bool relaxed_reverse_ratio_fallback = false;
    // Absolute reverse (map to query) ratio used by the opt-in retry. The
    // forward query-to-map ratio always remains descriptor_ratio.
    float relaxed_reverse_descriptor_ratio = 0.90f;
    bool exclude_unverified_appended_descriptors = false;
    int minimum_descriptor_matches = 12;
    int minimum_inliers = 20;
    float minimum_inlier_ratio = 0.45f;
    // Projection-guided recovery already has a pose prediction and a local
    // search window.  It can use a lower match ratio, but still requires a
    // substantial geometric consensus and the ordinary reprojection/depth
    // checks below.
    int projection_minimum_inliers = 30;
    float projection_minimum_inlier_ratio = 0.20f;
    float maximum_reprojection_rmse = 4.0f;
    float minimum_spatial_coverage = 0.01f;
    int minimum_image_grid_cells = 0;
    // Use the application's final quality policy before choosing a hypothesis.
    bool enforce_global_prior_quality = false;
    int global_prior_minimum_inliers = 20;
    float global_prior_minimum_inlier_ratio = 0.45f;
    float global_prior_minimum_coverage = 0.12f;
    int global_prior_minimum_grid_cells = 4;
    float global_prior_maximum_rmse_px = 2.2f;
    float minimum_positive_depth_ratio = 0.90f;
    // Updated landmarks can be geometrically self-consistent while sharing
    // one map-frame bias. Query mode may use this threshold to prevent such a
    // pose from creating more persistent landmarks while still retaining the
    // pose for tracking. A zero minimum keeps the historical behaviour.
    int minimum_reference_inliers_for_update = 0;
    // Minimum support from the immutable map prefix plus previously verified
    // appended landmarks required before PnP can anchor the global trajectory.
    int minimum_trusted_map_inliers = 10;
    // Standalone callers without a .kidx provenance sidecar remain
    // diagnostic-only by default. Archived-frame replay may explicitly opt
    // into treating the loaded map as its trusted reference.
    bool allow_unindexed_features_for_pose = false;
    int ransac_iterations = 200;
    float ransac_reprojection_error = 4.0f;
    float ransac_confidence = 0.999f;

    // When a recent map pose is available, search only near the projected
    // landmark positions before falling back to global retrieval.
    bool projection_tracking_enabled = true;
    float projection_search_radius_px = 20.0f;
    float projection_image_margin_px = 10.0f;
    int projection_max_hamming_distance = 60;
    float projection_descriptor_ratio = 0.85f;
    // A projection-guided pose is expected to stay close to the motion-model
    // prediction.  These optional bounds reject a geometrically consistent
    // but discontinuous projection result.  They apply only to
    // LocalizeTracked(); global LocalizePrepared() results are unaffected.
    // A non-positive value disables the corresponding bound.
    float projection_max_translation_correction_m = -1.0f;
    float projection_max_rotation_correction_deg = -1.0f;

    // Persistent map records carry running reprojection/position statistics.
    // Use those statistics to prefer stable landmarks during pose estimation.
    // The default keeps the historical behavior when all records have the
    // default (zero) statistics.
    bool enable_quality_weighting = true;
    float quality_weight_floor = 0.25f;
    float quality_weight_ceiling = 4.0f;
    float quality_reprojection_scale_px = 2.0f;
    float quality_position_scale_m = 0.05f;
    // GT-built landmarks carry a fixed-pose triangulation sigma in meters.
    // Use it as a relative quality penalty; old maps keep the unknown sentinel.
    float quality_geometry_sigma_scale_m = 0.05f;
    float appended_initial_pose_weight = 0.25f;
    int appended_full_weight_validation_count = 8;
    float refinement_huber_delta_px = 2.0f;
    int weighted_refinement_iterations = 3;
    float covariance_pixel_sigma_px = 1.0f;

    // Depth is optional.  When enough valid depth samples are available it
    // becomes an additional consistency check rather than a hard dependency.
    bool enable_depth_gate = true;
    int minimum_depth_samples = 8;
    float depth_absolute_tolerance_m = 0.12f;
    float depth_relative_tolerance = 0.06f;
    float minimum_depth_inlier_ratio = 0.55f;

    // Lifecycle evidence is emitted only after a finite pose has been
    // estimated. A map feature is considered visible when its projection is
    // in front of the camera and inside the image (with this margin).
    bool record_lifecycle_evidence = true;
    // Optional per-correspondence diagnostics for offline localization audits.
    // Disabled by default because a result can contain hundreds of rows.
    bool record_pnp_match_diagnostics = false;
    float lifecycle_visibility_margin_px = 1.0f;
    // RGB-only visibility is intentionally conservative. A projected map
    // point is counted as visible only when the current image has a nearby
    // detected keypoint, unless this gate is explicitly disabled. This avoids
    // retiring most of a sparse map simply because a textureless or occluded
    // region produced no ORB response.
    bool lifecycle_require_nearby_keypoint = true;
    float lifecycle_keypoint_radius_px = 12.0f;
    // A nearby keypoint is only visibility support when at least one local
    // descriptor is reasonably compatible with the map landmark. This keeps
    // dense texture and unrelated corners from turning into repeated misses.
    int lifecycle_max_descriptor_distance = 55;
    float lifecycle_occlusion_tolerance_m = 0.15f;

    VisualRetrievalConfig retrieval;
};

struct VisualPnPMatchDiagnostic {
    int query_feature_index = -1;
    int feature_index = -1;
    // -1 means that no compatible reference-prefix sidecar was available;
    // otherwise 0 is a reference feature and 1 is an appended feature.
    int appended = -1;
    // Whether this correspondence was allowed to influence the PnP pose.
    // Unverified appended landmarks remain in the diagnostics and are scored
    // against the pose, but they do not enter RANSAC or pose refinement.
    bool used_for_pnp = false;
    // Reprojection-consistent with the final pose, including diagnostic-only
    // matches that did not participate in estimating that pose.
    bool inlier = false;
    float descriptor_distance = 0.0f;
    float quality_weight = 1.0f;
    float reprojection_error_px =
        std::numeric_limits<float>::quiet_NaN();
    float u = 0.0f;
    float v = 0.0f;
};

using VisualPnPMatchDiagnosticVector =
    std::vector<VisualPnPMatchDiagnostic>;

struct VisualLocalizationResult {
    bool solved = false;
    bool accepted = false;

    int feature_count = 0;
    int descriptor_matches = 0;
    int inliers = 0;
    int positive_depth_inliers = 0;
    int image_grid_cells = 0;

    bool projection_tracking_attempted = false;
    bool temporal_tracking_attempted = false;
    bool temporal_tracking_used = false;
    int temporal_associations = 0;
    bool projection_tracking_used = false;
    bool projection_pose_jump_rejected = false;
    int projected_landmarks = 0;
    int projection_matches = 0;
    float projection_translation_correction_m =
        std::numeric_limits<float>::quiet_NaN();
    float projection_rotation_correction_deg =
        std::numeric_limits<float>::quiet_NaN();

    float best_hamming_distance = 0.0f;
    float inlier_ratio = 0.0f;
    float reprojection_rmse = 0.0f;
    float spatial_coverage = 0.0f;
    float positive_depth_ratio = 0.0f;

    // Diagnostics for quality-weighted pose estimation. These fields are
    // transient and are not part of the .vmap format.
    bool quality_weighting_used = false;
    float quality_weight_min = 1.0f;
    float quality_weight_max = 1.0f;
    float quality_weight_mean = 1.0f;
    float weighted_inlier_score = 0.0f;
    int weighted_refinement_iterations = 0;

    // Approximate covariance/information for e = log(T_camera_map^-1 T),
    // ordered [rotation, translation] as in GlobalPosePrior/g2o. These are
    // right-tangent matrices; re-express them if the map coordinates change.
    bool pose_information_valid = false;
    Eigen::Matrix<double, 6, 6> pose_covariance =
        Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> pose_information =
        Eigen::Matrix<double, 6, 6>::Identity();
    // RMS marginal standard deviations of physical camera-centre position
    // and rotation, computed before transport to the world right tangent.
    // In particular, translation sigma does not depend on the world origin.
    float pose_translation_sigma_m = 0.0f;
    float pose_rotation_sigma_rad = 0.0f;

    int depth_samples = 0;
    int depth_inliers = 0;
    float depth_inlier_ratio = 0.0f;
    float depth_rmse_m = 0.0f;

    int retrieval_candidates = 0;
    int retrieval_voted_features = 0;
    float retrieval_best_score = 0.0f;
    bool retrieval_fallback_exhaustive = false;
    // The reverse-ratio retry runs only after the strict global match/PnP path
    // is not accepted. `used` means the retry supplied the returned accepted
    // pose; candidate counts also expose retries rejected by the normal gates.
    bool relaxed_reverse_ratio_attempted = false;
    bool relaxed_reverse_ratio_used = false;
    int relaxed_reverse_ratio_descriptor_matches = 0;
    int relaxed_reverse_ratio_inliers = 0;
    bool relaxed_reverse_ratio_solved = false;
    float relaxed_reverse_ratio_inlier_ratio =
        std::numeric_limits<float>::quiet_NaN();
    float relaxed_reverse_ratio_reprojection_rmse =
        std::numeric_limits<float>::quiet_NaN();
    float relaxed_reverse_ratio_spatial_coverage =
        std::numeric_limits<float>::quiet_NaN();
    float relaxed_reverse_ratio_positive_depth_ratio =
        std::numeric_limits<float>::quiet_NaN();
    int relaxed_reverse_ratio_image_grid_cells = -1;
    std::string relaxed_reverse_ratio_rejection_reason;
    bool keyframe_retrieval_attempted = false;
    int keyframe_retrieval_candidates = 0;
    int keyframe_retrieval_voted_descriptors = 0;
    int keyframe_retrieval_selected_keyframes = 0;
    float keyframe_retrieval_best_score = 0.0f;
    bool keyframe_retrieval_fallback_landmark = false;
    int keyframe_retrieval_query_descriptors = 0;
    bool keyframe_coarse_index_attempted = false;
    bool keyframe_coarse_index_used = false;
    int keyframe_coarse_index_candidate_rows = 0;
    int keyframe_appended_landmarks_considered = 0;
    int keyframe_appended_landmarks_voted = 0;
    int keyframe_appended_landmarks_selected = 0;
    int keyframe_route_records_considered = 0;
    int keyframe_route_records_with_votes = 0;
    int keyframe_route_records_selected = 0;
    int keyframe_appended_landmarks_keyframe_proposed = 0;
    int keyframe_appended_landmarks_direct_proposed = 0;
    bool keyframe_hypotheses_attempted = false;
    int keyframe_hypotheses_tested = 0;
    int keyframe_hypotheses_accepted = 0;
    int keyframe_hypothesis_consensus_records = 0;
    bool keyframe_hypothesis_consensus_used = false;
    bool keyframe_hypothesis_union_validated = false;
    bool keyframe_hypotheses_ambiguous = false;
    std::int64_t keyframe_hypothesis_winner_id = -1;

    // A compatible keyframe sidecar identifies the immutable reference-map
    // prefix independently of how much of the updated map is indexed. The
    // historical indexed_feature_count field reports that provenance boundary
    // for CSV compatibility. These counters measure whether descriptors from
    // the appended suffix survive descriptor matching and agree with the
    // pose estimated from trusted correspondences.
    bool appended_landmark_boundary_known = false;
    int indexed_feature_count = -1;
    int appended_landmark_matches = -1;
    int appended_landmark_inliers = -1;
    int reference_landmark_inliers = -1;
    int verified_appended_landmark_inliers = -1;
    int trusted_map_inliers = -1;
    bool globally_trusted_pose = false;
    float appended_landmark_inlier_ratio = -1.0f;

    // Accepted persistent-map 2D-3D measurements. These are fed into the
    // same pose optimization as normal SLAM observations.
    GlobalMapObservationVector map_observations;

    // Correspondences from the final matching attempt selected by Localize().
    // `used_for_pnp` distinguishes pose-estimation inputs from unverified
    // appended points scored against the resulting pose. Failed attempts
    // retain rows with no inliers and unavailable reprojection errors as NaN.
    // This remains empty unless record_pnp_match_diagnostics is enabled.
    VisualPnPMatchDiagnosticVector pnp_match_diagnostics;

    // Per-frame evidence for the persistent feature lifecycle. Entries are
    // emitted only for map features predicted to be visible from the solved
    // pose; callers should fill timestamp/frame_index before applying them.
    VisualFeatureLifecycleEvidenceVector lifecycle_evidence;

    Sophus::SE3f T_camera_map = Sophus::SE3f();
    std::string rejection_reason;
};

// Result of matching one archived ExplorationSubmapFrame to the persistent
// visual map. archive_to_map_feature is parallel to frame.features and keeps
// -1 for features that were not associated. tracked_features and
// tracked_archive_feature_indices contain the compact set passed to the
// existing PnP estimator. map_from_local is populated when both the archived
// local camera pose and the resulting global pose are finite; it is a rigid
// estimate and does not claim to recover a monocular scale correction.
struct VisualArchivedFrameRelocalizationResult {
    VisualLocalizationResult localization;
    std::vector<int> archive_to_map_feature;
    std::vector<float> archive_descriptor_distance;
    std::vector<VisualTrackedFeature> tracked_features;
    std::vector<int> tracked_archive_feature_indices;
    bool map_from_local_valid = false;
    Sophus::SE3f map_from_local = Sophus::SE3f();
    std::string rejection_reason;
};

enum class VisualLocalizationSelectionSource {
    NONE = 0,
    REFERENCE = 1,
    FALLBACK = 2
};

// Select a localization result without comparing scores across maps. A valid
// reference-map pose always wins; the fallback map is considered only after
// the reference result has failed its acceptance gates.
struct VisualLocalizationSelection {
    VisualLocalizationSelectionSource source =
        VisualLocalizationSelectionSource::NONE;
    const VisualLocalizationResult* result = nullptr;
};

const char* VisualLocalizationSelectionSourceName(
    VisualLocalizationSelectionSource source);

VisualLocalizationSelection SelectReferenceFirstLocalization(
    const VisualLocalizationResult& reference,
    const VisualLocalizationResult* fallback);

// Lifecycle/update evidence must be applied to the map whose feature indices
// produced the accepted localization.  Reference-first write-back is the one
// deliberate exception: when an explicit fallback output is selected, both
// reference and fallback evidence are recorded in that append-only target.
enum class VisualLocalizationEvidenceTarget {
    NONE = 0,
    REFERENCE = 1,
    FALLBACK = 2
};

VisualLocalizationEvidenceTarget SelectVisualLocalizationEvidenceTarget(
    bool referenceFirst,
    bool fallbackWriteTarget,
    VisualLocalizationSelectionSource source);

const char* VisualLocalizationEvidenceTargetName(
    VisualLocalizationEvidenceTarget target);

// A reference-first query can write lifecycle and observation evidence only
// to its explicit append-only fallback descendant.  The optional update A/B
// arms below still clone the immutable reference map, so combining one of
// them with that write-back mode would give the shadow arm a feature-index
// namespace that does not contain fallback-map suffix features.
bool ReferenceFirstUpdateShadowOutputsConflict(
    bool referenceFirstLocalization,
    bool referenceFirstUpdateOutput,
    bool lifecycleViewpointShadowOutput,
    bool sessionLocalAnchorShadowOutput,
    bool sparseVoxelSegmentShadowOutput,
    bool finalizedSimilarityShadowOutput);

enum class VisualLocalizationState {
    MAP_LOCALIZATION = 0,
    DEGRADED_LOCALIZATION = 1,
    SLAM_FALLBACK = 2,
    MAP_RELOCALIZATION = 3
};

const char* VisualLocalizationStateName(VisualLocalizationState state);

struct LocalizationStateMachineConfig {
    int failures_to_fallback = 3;
    int successes_to_recover = 3;
};

// Hysteresis prevents a single bad frame from switching the navigation source
// and prevents a marginal match from immediately switching it back.
class LocalizationStateMachine {
public:
    explicit LocalizationStateMachine(
        LocalizationStateMachineConfig config = LocalizationStateMachineConfig());

    VisualLocalizationState Update(bool priorAccepted);
    VisualLocalizationState State() const { return mState; }
    int FailureStreak() const { return mFailureStreak; }
    int RecoveryStreak() const { return mRecoveryStreak; }

private:
    LocalizationStateMachineConfig mConfig;
    VisualLocalizationState mState = VisualLocalizationState::MAP_LOCALIZATION;
    int mFailureStreak = 0;
    int mRecoveryStreak = 0;
};

bool GlobalPriorPassesQualityPolicy(const VisualLocalizationResult& result,
                                   const VisualLocalizationConfig& config,
                                   std::string* rejection_reason = nullptr);

class VisualLocalizer {
public:
    VisualLocalizer(const VisualFeatureMap& featureMap,
                    const VisualCameraModel& camera,
                    const VisualLocalizationConfig& config =
                        VisualLocalizationConfig(),
                    const VisualKeyframeIndex* keyframeIndex = nullptr);
    ~VisualLocalizer();

    VisualLocalizer(const VisualLocalizer&) = delete;
    VisualLocalizer& operator=(const VisualLocalizer&) = delete;

    // gray must be an 8-bit single-channel image at the effective camera
    // resolution.  depthMeters is optional and, when present, must be CV_32F
    // at the same resolution.
    VisualLocalizationResult Localize(
        const cv::Mat& gray,
        const cv::Mat& depthMeters = cv::Mat()) const;

    // Extract once and reuse the exact same query observations across several
    // maps. This is useful for a reference-first cascade and keeps its two PnP
    // attempts directly comparable.
    bool ExtractQueryFeatures(const cv::Mat& gray,
                              VisualQueryFeatures* output,
                              std::string* error = nullptr) const;
    VisualLocalizationResult LocalizePrepared(
        const VisualQueryFeatures& query,
        const cv::Mat& depthMeters = cv::Mat()) const;
    // When a separately verified temporal pose already exists, a scheduled
    // refresh may inspect retrieval candidates without a redundant full-map
    // retry. The caller keeps that verified temporal result if refresh fails.
    // Calls without a temporal backup retain exhaustive recovery by default.
    VisualLocalizationResult LocalizePrepared(
        const VisualQueryFeatures& query, const cv::Mat& depthMeters,
        bool allowExhaustiveFallback) const;

    // Same trusted-map estimator and final gates as global localization.
    // Unlike archived pixels, these associations retain current ORB row IDs.
    VisualLocalizationResult LocalizeAssociations(
        const VisualQueryFeatures& query,
        const std::vector<VisualQueryMapAssociation>& associations,
        const cv::Mat& depthMeters = cv::Mat()) const;

    VisualLocalizationResult LocalizeTracked(
        const VisualQueryFeatures& query,
        const Sophus::SE3f& predictedCameraFromMap,
        const cv::Mat& depthMeters = cv::Mat(),
        float searchRadiusPx = -1.0f) const;

    // Estimate pose from already associated persistent landmarks and pixels.
    // The input order is local to this call, not an ORB-SLAM Frame index.
    VisualLocalizationResult LocalizeTrackedPixels(
        const std::vector<VisualTrackedFeature>& trackedFeatures,
        const cv::Mat& depthMeters = cv::Mat()) const;

    // Relocalize a value-only archived frame without re-reading its image.
    // Archived descriptors are matched to the persistent descriptor bank,
    // then the resulting pixel/feature associations are sent through the
    // normal trusted-map PnP estimator.  This is intentionally read-only and
    // does not modify either the archive or the feature map.
    VisualArchivedFrameRelocalizationResult LocalizeArchivedFrame(
        const ExplorationSubmapFrame& frame,
        const VisualArchivedFrameRelocalizationConfig& config =
            VisualArchivedFrameRelocalizationConfig()) const;

    // The feature map is append-only/lifecycle-updated while a query is
    // running. Rebuild the compact descriptor and viewing-ray caches after a
    // committed update so the same localizer immediately sees new features
    // and stops proposing retired ones.
    void RefreshMapCaches();

private:
    struct DescriptorMatch {
        int query = -1;
        int train = -1;
        float distance = 0.0f;
    };

    bool IsCameraUsable() const;
    void BuildMapCaches();
    std::vector<int> RetrieveCandidates(
        const cv::Mat& queryDescriptors,
        VisualLocalizationResult* result,
        std::vector<VisualKeyframeCandidateSet>* candidateSets = nullptr) const;
    std::vector<DescriptorMatch> MatchDescriptors(
        const cv::Mat& queryDescriptors,
        const std::vector<int>* candidateIndices,
        bool relaxReverseRatio = false) const;
    std::vector<DescriptorMatch> MatchByProjection(
        const VisualQueryFeatures& query,
        const Sophus::SE3f& predictedCameraFromMap,
        float searchRadiusPx,
        int* projectedLandmarks) const;
    bool EstimatePose(const std::vector<DescriptorMatch>& matches,
                      const std::vector<cv::KeyPoint>& keypoints,
                      const cv::Mat& depthMeters,
                      VisualLocalizationResult* result) const;
    void RecordAppendedLandmarkMatches(
        const std::vector<DescriptorMatch>& matches,
        VisualLocalizationResult* result) const;
    void RecordSparseMatchDiagnostics(
        const std::vector<DescriptorMatch>& matches,
        const std::vector<cv::KeyPoint>& keypoints,
        VisualLocalizationResult* result) const;
    void RecordLifecycleEvidence(
        const std::vector<DescriptorMatch>& matches,
        const std::vector<cv::KeyPoint>& keypoints,
        const cv::Mat& queryDescriptors,
        const cv::Mat& depthMeters,
        VisualLocalizationResult* result) const;

    const VisualFeatureMap& mFeatureMap;
    VisualCameraModel mCamera;
    VisualLocalizationConfig mConfig;
    cv::Mat mCameraMatrix;
    cv::Mat mDistortion;
    cv::Mat mMapDescriptors;
    mutable std::unique_ptr<ORBextractor> mExtractor;
    // Descriptor rows are kept only for active, valid map records. Retrieval
    // and candidate matching operate on this compact matrix and translate
    // rows back to persistent feature indices through this vector.
    std::vector<int> mDescriptorMapIndices;
    std::vector<int> mFeatureDescriptorRows;
    bool mHasAppearanceBank = false;
    using ReferenceViewingRayVector = std::vector<
        Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>;
    // One camera-to-landmark unit ray for each persistent keyframe
    // association. The outer vector follows VisualFeatureMap feature indices.
    std::vector<ReferenceViewingRayVector> mReferenceViewingRays;
    const VisualKeyframeIndex* mKeyframeIndex = nullptr;
    bool mAppendedLandmarkBoundaryKnown = false;
    std::size_t mIndexedFeatureCount = 0;
    std::size_t mAppendedFeatureBoundary = 0;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_VISUAL_LOCALIZER_H
