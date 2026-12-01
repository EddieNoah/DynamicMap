#ifndef ORB_SLAM3_POST_SCAN_TRACK_RECONSTRUCTION_H
#define ORB_SLAM3_POST_SCAN_TRACK_RECONSTRUCTION_H

#include "ExplorationSubmap.h"
#include "PostScanLocalMapSnapshot.h"
#include "PostScanMapAlignmentAdapter.h"

#include <limits>
#include <map>

namespace ORB_SLAM3 {

struct FinalizedFramePose;

// Reconstructs archived monocular tracks in the finalized local gauge. Only
// pixels, descriptors, track identities and final camera poses enter fitting.
// Archived feature pixels must be undistorted (copied from Frame::mvKeysUn);
// camera.distortion is deliberately not applied a second time.
class PostScanTrackReconstruction {
public:
    struct Config {
        uint64_t map_id = std::numeric_limits<uint64_t>::max();
        uint64_t final_coordinate_revision = std::numeric_limits<uint64_t>::max();
        bool require_metric_frames = true;
        float orb_scale_factor = 1.2f;
        double timestamp_tolerance = 1.0e-5;
        int minimum_independent_frame_gap = 5;
        // Frozen first/latest independent observations validate the complete
        // temporal interval; additional heldouts span its interior evenly.
        std::size_t minimum_holdout_frames = 2;
        float maximum_holdout_normalized_error = 2.4477468f;
        float maximum_position_sigma_m = 0.15f;
        float maximum_correspondence_reprojection_error_px = 3.0f;
        bool geometry_aware_selection = true;
        // Retained for configuration compatibility; true is rejected because
        // the registration snapshot must remain independent of held-out pixels.
        bool refit_all_views_after_holdout = false;
        PostScanLocalMapSnapshot::Config snapshot_config;

        Config() { snapshot_config.geometry.minimum_keyframe_observations = 3; }
    };

    struct TrackAudit {
        uint64_t track_id = kInvalidVisualTrackId;
        std::size_t input_frames = 0;
        std::size_t independent_frames = 0;
        std::size_t fitting_frames = 0;
        std::size_t holdout_frames = 0;
        std::size_t temporal_capacity_frames = 0;
        std::size_t training_candidate_frames = 0;
        std::vector<int> fit_frame_ids;
        std::vector<int> holdout_frame_ids;
        bool geometry_aware_selection = true;
        double fit_selection_score = 0.0;
        float fit_maximum_baseline_m = 0.0f;
        float fit_maximum_ray_angle_deg = 0.0f;
        bool missing_live_landmark = false;
        bool accepted = false;
        // Independent residuals against the fit-only point; position sigma
        // remains conditional on the supplied final camera poses.
        float holdout_normalized_error_p50 = -1.0f;
        float holdout_normalized_error_max = -1.0f;
        float position_sigma_m = -1.0f;
        std::string rejection_reason;
    };

    struct Report {
        std::size_t input_frames = 0;
        std::size_t usable_frames = 0;
        std::size_t invalid_frames = 0;
        std::size_t nonmetric_frames = 0;
        std::size_t missing_final_poses = 0;
        std::size_t ambiguous_final_poses = 0;
        std::size_t invalid_final_poses = 0;
        std::size_t wrong_map_poses = 0;
        std::size_t wrong_revision_poses = 0;
        std::size_t invalid_features = 0;
        std::size_t duplicate_track_frame_features = 0;
        std::size_t input_tracks = 0;
        std::size_t missing_live_landmarks = 0;
        std::size_t rejected_insufficient_frames = 0;
        std::size_t rejected_triangulation = 0;
        std::size_t rejected_fitting_geometry = 0;
        std::size_t rejected_holdout = 0;
        std::size_t rejected_position_sigma = 0;
        std::size_t output_tracks = 0;
        std::size_t input_correspondences = 0;
        std::size_t missing_source_correspondences = 0;
        std::size_t mixed_provenance_correspondences = 0;
        std::size_t ambiguous_feature_identities = 0;
        std::size_t rejected_local_reprojection = 0;
        std::size_t output_correspondences = 0;
        std::string rejection_reason;
        std::vector<TrackAudit> tracks;
    };

    struct Segment {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t map_id = 0;
        // First capture revision, retained for historical report consumers.
        // A segment is defined by its verified FINAL gauge and may contain
        // multiple capture revisions from ordinary BA. Exact provenance is
        // recorded per frame below and is never replaced by this summary.
        uint64_t capture_coordinate_revision = 0;
        uint64_t final_coordinate_revision = std::numeric_limits<uint64_t>::max();
        uint64_t recovery_epoch = 0;
        uint64_t segment_id = 0;
        std::size_t first_frame_slot = 0;
        std::size_t last_frame_slot = 0; // inclusive
        int first_frame_index = -1;
        int last_frame_index = -1;
        std::vector<int> frame_indices;
        std::map<int, uint64_t> frame_capture_coordinate_revisions;
        // Empty per-frame provenance is supported only for legacy/manual
        // homogeneous segments, which must match their scalar revision.
        bool MatchesCaptureRevision(int frame_index, uint64_t revision) const;
        VisualFeatureMap snapshot;
        PostScanLocalMapSnapshot::Report snapshot_report;
        struct ImageSupportObservation {
            uint64_t track_id = kInvalidVisualTrackId;
            int frame_index = -1;
            int query_feature_index = -1;
        };
        // Frozen image identities outside each track's holdout neighborhood.
        // These need no accepted local XYZ and never create source landmarks.
        std::vector<ImageSupportObservation> image_support_observations;
        int reconstruction_holdout_frame_gap = 5;
        // Accepted fit-only points with exact archived measurement identities.
        PostScanLocalMapSnapshot::LandmarkVector training_landmarks;
        std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence> correspondences;
        Report report;
    };
    using SegmentVector = std::vector<Segment, Eigen::aligned_allocator<Segment>>;

    static bool Build(
        const ExplorationSubmapFrameVector& frames,
        const std::vector<FinalizedFramePose,
            Eigen::aligned_allocator<FinalizedFramePose>>& finalized_poses,
        const PostScanLocalMapSnapshot::LandmarkVector& live_landmarks,
        const std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence>& correspondences,
        const VisualCameraModel& camera, const Config& config,
        SegmentVector* output, std::string* error = nullptr);

    static bool SaveCorrespondencesAtomic(
        const std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence>& correspondences,
        const std::string& path, std::string* error = nullptr);
    // Emits segment/track summaries, frozen fitting/holdout frame identities
    // and held-out residuals measured against fit-only geometry.
    static bool SaveReportAtomic(const SegmentVector& segments,
                                 const std::string& path,
                                 std::string* error = nullptr);
};

} // namespace ORB_SLAM3
#endif
