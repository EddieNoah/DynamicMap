#ifndef ORB_SLAM3_POST_SCAN_PRIOR_REMATCHER_H
#define ORB_SLAM3_POST_SCAN_PRIOR_REMATCHER_H

#include "PostScanTrackReconstruction.h"
#include "VisualLocalizer.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Image-only, keyframe-restricted identity proposals for final local tracks.
// Source XYZ is used only for a final local reprojection check, never for
// descriptor matching, prior PnP or a local-to-prior registration seed.
class PostScanPriorRematcher {
public:
    using Correspondence = PostScanMapAlignmentAdapter::LandmarkCorrespondence;

    struct Config {
        VisualLocalizationConfig localization;
        VisualKeyframeIndexConfig retrieval;
        int pose_support_folds = 3;
        int minimum_frame_gap = 1;
        uint64_t random_seed = 1337;
        bool independent_image_support = true;
        // Independent image support is a proposal stage for identity
        // recovery.  It may use fewer inliers than the ordinary online
        // localization gate, but the resulting pose still has to pass the
        // same reprojection, depth, ratio and spatial checks and downstream
        // registration/fusion gates remain unchanged.
        int minimum_independent_pose_inliers = 20;
        bool allow_sparse_independent_pose_support = false;
        float maximum_descriptor_distance = 50.0f;
        float maximum_pnp_reprojection_error_px = 3.0f;
        float maximum_local_reprojection_error_px = 3.0f;
        float maximum_normalized_local_error = 2.4477468f;
        float maximum_source_position_sigma_m = 0.15f;
        // The rematcher emits candidate identities up to this uncertainty.
        // PostScanMapAlignmentAdapter performs the independent strict fusion
        // gate before any point can update the persistent map.
        float maximum_registration_source_position_sigma_m = 0.40f;
        double timestamp_tolerance_s = 1.0e-5;

        Config();
    };

    struct FrameAudit {
        int frame_index = -1;
        std::size_t training_features = 0;
        std::size_t independent_image_features = 0;
        std::size_t invalid_image_support = 0;
        std::size_t retrieved_keyframes = 0;
        std::size_t descriptor_proposals = 0;
        std::size_t training_descriptor_proposals = 0;
        std::size_t independent_pose_tests = 0;
        std::size_t minimum_pose_support = 0;
        std::size_t maximum_pose_support = 0;
        std::size_t insufficient_pose_support = 0;
        std::size_t pose_solver_failures = 0;
        std::size_t pose_quality_rejections = 0;
        std::size_t alias_support_rejections = 0;
        std::size_t consensus_support_rejections = 0;
        std::size_t independent_poses_accepted = 0;
        std::size_t rejected_pnp_pixels = 0;
        std::size_t rejected_local_pixels = 0;
        std::size_t output_correspondences = 0;
        std::string rejection_reason;
    };

    struct Result {
        uint64_t map_id = 0;
        uint64_t segment_id = 0;
        std::size_t input_training_tracks = 0;
        std::size_t rejected_training_identities = 0;
        std::size_t skipped_frames = 0;
        std::vector<Correspondence> correspondences;
        std::vector<FrameAudit> frames;
    };

    // Only training_landmarks produce correspondence rows. Independent image
    // support may also supply raw tracks without accepted local XYZ, using the
    // reconstruction's frozen image partition. Holdout pixels are never read.
    // Each track fold is tested using other folds, excluding target aliases.
    static bool Build(
        const PostScanTrackReconstruction::Segment& segment,
        const ExplorationSubmapFrameVector& frames,
        const std::vector<FinalizedFramePose,
            Eigen::aligned_allocator<FinalizedFramePose>>& finalized_poses,
        const VisualFeatureMap& prior_map,
        const VisualKeyframeIndex& prior_index,
        const VisualCameraModel& camera,
        const Config& config,
        Result* output,
        std::string* error = nullptr);

    // Preserve alternative identity edges for the downstream one-to-one
    // consensus. Exact duplicate rows prefer independently rematched evidence.
    static void Merge(const std::vector<Correspondence>& captured,
                      const std::vector<Correspondence>& rematched,
                      std::vector<Correspondence>* output);

    // Remove captured rows that were built from reconstruction holdouts or
    // have conflicting identities or per-frame capture provenance. This is
    // the mandatory pre-merge filter
    // for callers combining archived and rematched proposal tables.
    static bool FilterTrainingCorrespondences(
        const PostScanTrackReconstruction::Segment& segment,
        const std::vector<Correspondence>& input,
        std::vector<Correspondence>* output,
        std::string* error = nullptr);

    static bool SaveReportAtomic(const Result& result, const std::string& path,
                                 std::string* error = nullptr);
};

}  // namespace ORB_SLAM3

#endif
