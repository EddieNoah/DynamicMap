#ifndef ORB_SLAM3_POST_SCAN_REFERENCE_CHANGE_AUDIT_H
#define ORB_SLAM3_POST_SCAN_REFERENCE_CHANGE_AUDIT_H

#include "PostScanAppearanceUpdate.h"
#include "VisualKeyframeIndex.h"

#include <limits>

namespace ORB_SLAM3 {

// RGB evidence about a frozen prior, independent of local-map registration.
// A weak miss means repeatable visual mismatch, never measured free space.
class PostScanReferenceChangeAudit {
public:
    struct Frame {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        PostScanAppearanceUpdate::Frame matched_inliers;
        std::vector<cv::KeyPoint> keypoints;  // ideal-camera image coordinates
        cv::Mat descriptors;               // keypoints.size() x 32, CV_8U
    };
    using FrameVector = std::vector<Frame, Eigen::aligned_allocator<Frame>>;

    struct Config {
        PostScanAppearanceUpdate::Config pose;
        float maximum_viewpoint_angle_deg = 60.0f;
        float local_search_radius_px = 12.0f;
        float context_radius_px = 48.0f;
        float maximum_context_depth_delta_m = 0.30f;
        float foreground_depth_tolerance_m = 0.15f;
        std::size_t minimum_local_keypoints = 4;
        std::size_t minimum_local_quadrants = 3;
        std::size_t minimum_context_landmarks = 3;
        float local_descriptor_ratio = 0.80f;
        bool allow_descriptor_absence_misses = false;
        // Frozen unverified suffix points may be targets, but never pose
        // support. Independent positive observations are emitted even when
        // this scan alone has too few views; the persistent lifecycle counts
        // separated observations across scans before releasing quarantine.
        bool validate_unverified_candidates = false;
    };

    enum class Kind { UNKNOWN, MATCHED, WEAK_MISS };
    enum class Reason {
        INVALID_FRAME, CONFLICTING_FRAME, UNTRUSTED_FEATURE, REPLACED_FEATURE,
        INVALID_FEATURE, INSUFFICIENT_POSE_SUPPORT, OUTSIDE_IMAGE,
        UNVERIFIED_TARGET_MATCH, INDEPENDENT_MATCH,
        MISSING_REFERENCE_VIEWPOINT, INCOMPATIBLE_VIEWPOINT,
        INSUFFICIENT_LOCAL_TEXTURE, INSUFFICIENT_CONTEXT_SUPPORT,
        OCCLUSION_UNCERTAIN, AMBIGUOUS_LOCAL_ASSOCIATION,
        NO_COMPATIBLE_LOCAL_DESCRIPTOR, REPEATED_TEXTURED_MISS,
        INSUFFICIENT_REPEATED_SUPPORT, TEMPORALLY_SUPPRESSED,
        CONFLICTING_MATCH_AND_MISS
    };

    struct PoseEvidence {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Sophus::SE3f camera_from_map;
        uint32_t source_id = 0;
        int frame_index = -1;
        double timestamp = -1.0;
        std::vector<std::size_t> independent_support_indices;
        std::size_t image_grid_cells = 0;
        float maximum_reprojection_error_px = -1.0f;
        float translation_delta_m = -1.0f;
        float rotation_delta_deg = -1.0f;
    };
    using PoseEvidenceVector = std::vector<PoseEvidence,
        Eigen::aligned_allocator<PoseEvidence>>;

    struct Row {
        VisualFeatureLifecycleEvidence evidence;
        Kind kind = Kind::UNKNOWN;
        Reason reason = Reason::INVALID_FRAME;
        std::size_t pose_support_index = std::numeric_limits<std::size_t>::max();
        int query_feature_index = -1;
        float projected_u = -1.0f;
        float projected_v = -1.0f;
        float projected_depth_m = -1.0f;
        int minimum_local_descriptor_distance = -1;
        std::size_t local_keypoints = 0;
        std::size_t local_quadrants = 0;
        std::size_t context_landmarks = 0;
        std::size_t context_quadrants = 0;
        bool reference_viewpoint_verified = false;
        bool emitted = false;
    };

    struct Report {
        std::size_t input_frames = 0;
        std::size_t invalid_frames = 0;
        std::size_t duplicate_frames = 0;
        std::size_t conflicting_frames = 0;
        std::size_t frames_supported = 0;
        std::size_t frames_rejected_support = 0;
        std::size_t pose_solutions = 0;
        std::size_t reused_leaveout_solutions = 0;
        std::size_t input_features = 0;
        std::size_t audited_rows = 0;
        std::size_t matched_evidence = 0;
        std::size_t weak_miss_evidence = 0;
        std::size_t restored_feature_evidence = 0;
        std::size_t unknown_rows = 0;
        std::size_t output_evidence = 0;
        std::size_t geometry_updates = 0;
        std::size_t physical_disappearances = 0;
        std::size_t candidate_features_considered = 0;
        std::size_t candidate_matched_evidence = 0;
        std::size_t candidate_weak_miss_evidence = 0;
    };

    struct Result {
        VisualFeatureLifecycleEvidenceVector evidence;
        std::vector<Row> rows;
        PoseEvidenceVector poses;
        Report report;
    };

    // frozen_map is the input generation before any current-run update.
    // Prefix features and previously verified suffix features are eligible;
    // OBSOLETE targets may recover, but cannot support any pose. REPLACED
    // targets never recover. Optional candidate validation uses only poses
    // solved from the frozen trusted set, excluding the target and aliases.
    // Cached positive audit must refer to these frames.
    static bool Audit(const VisualFeatureMap& frozen_map,
                      std::size_t immutable_boundary,
                      const FrameVector& frames,
                      const VisualCameraModel& camera,
                      const Config& config,
                      Result* output,
                      std::string* error = nullptr,
                      const VisualKeyframeIndex* prior_index = nullptr,
                      const PostScanAppearanceUpdate::Result* positive_audit = nullptr);

    static const char* KindName(Kind kind);
    static const char* ReasonName(Reason reason);
    static bool SaveReportAtomic(const std::string& path, const Result& result,
                                 std::string* error = nullptr);
    static bool SaveFramesAtomic(const std::string& path, const FrameVector& frames,
                                 std::string* error = nullptr);
    static bool LoadFrames(const std::string& path, FrameVector* frames,
                           std::string* error = nullptr);
};

}  // namespace ORB_SLAM3
#endif
