#ifndef ORB_SLAM3_FEATURE_MAP_BELIEF_ADAPTER_H
#define ORB_SLAM3_FEATURE_MAP_BELIEF_ADAPTER_H

#include "BeliefMap.h"
#include "BeliefMapMerger.h"
#include "ObservationDelta.h"
#include "VisualFeatureMap.h"

#include <string>
#include <memory>
#include <vector>

namespace ORB_SLAM3 {

// Bridges registered final SLAM landmarks to the legacy voxel belief store.
// The normal whole-scan path has one occupancy decision for both geometry and
// localization eligibility. The historical audited path remains available to
// existing offline callers. Neither path estimates a pose or uses GT data.
class FeatureMapBeliefAdapter {
public:
    struct Config {
        // Enabled by the monocular+IMU query entrypoint. Defaults to false
        // here only to preserve historical offline adapter callers.
        bool simple_whole_scan_fusion = false;
        int maximum_evidence_views = 8;
        float minimum_evidence_baseline_m = 0.05f;
        double minimum_evidence_time_gap_s = 0.25;
        float sparse_visibility_depth_tolerance_m = 0.15f;
        float voxel_size = 0.05f;
        std::string robot_id = "visual_localization";

        // Use the legacy textured-neighbourhood descriptor probe for weak
        // visual misses. Measured depth free-space rays remain disabled.
        bool enable_view_based_misses = true;

        // New voxels need independent frame support before they become part
        // of the persistent feature map.  Existing committed voxels are
        // refreshed by every accepted positive observation.
        int min_candidate_positive = 1;
        int min_candidate_views = 2;
        float min_candidate_weight = 1.0f;
        int min_candidate_cluster_size = 1;
        int min_contributors = 1;
        float commit_threshold = 0.8f;
        float forget_threshold = 0.2f;
        float hit_log_odds = 1.4f;
        float log_odds_clamp = 2.5f;
        bool retain_demoted = true;
    };

    struct Report {
        bool repository_loaded = false;
        bool repository_seeded = false;
        bool repository_saved = false;
        std::size_t input_observations = 0;
        std::size_t valid_observations = 0;
        std::size_t hit_voxels = 0;
        std::size_t promoted_voxels = 0;
        std::size_t demoted_voxels = 0;
        std::size_t restored_voxels = 0;
        std::size_t pending_voxels = 0;
        std::size_t appended_features = 0;
        std::size_t obsolete_features = 0;
        std::size_t skipped_untrusted = 0;
        BeliefMapMerger::MergeReport merge;
        VisualFeatureMapUpdateReport feature_update;
        bool appearance_only = false;
        std::size_t geometry_updates = 0;
        VisualFeatureAppearanceUpdateReport appearance_update;
        VisualFeatureLifecycleReport reference_lifecycle;
        std::size_t reference_duplicate_evidence = 0;
    };

    FeatureMapBeliefAdapter();
    explicit FeatureMapBeliefAdapter(const Config& config);

    // Load the sidecar while checking that it belongs to the supplied map.
    // A missing sidecar is treated as a first run and is seeded in memory
    // from the supplied map.  No file is written by Load.
    bool Load(const std::string& repository_path,
              const VisualFeatureMap& feature_map,
              std::string* error = nullptr);

    // Save only the in-memory belief sidecar.  The caller owns the transaction
    // that stages and commits the .vmap and this directory together.  Save
    // verifies that the current map retains the loaded prefix before updating
    // the fingerprint metadata.
    bool Save(const std::string& repository_path,
              const VisualFeatureMap& feature_map,
              std::string* error = nullptr);

    bool Loaded() const { return mReferenceKnown; }
    const BeliefMap* Belief() const { return mBelief.get(); }
    const Config& GetConfig() const { return mConfig; }

    // Derive a sidecar path from a persistent .vmap path.  The resulting
    // directory is intentionally separate from .vmap/.kidx so old readers
    // continue to work unchanged.
    static std::string RepositoryPath(const std::string& feature_map_path);

    static bool MakeView(const VisualCameraModel& camera,
                         const Eigen::Matrix4f& camera_from_map,
                         const std::vector<cv::KeyPoint>& keypoints,
                         const cv::Mat& descriptors,
                         ObservationDelta::KeyFrameView* output);

    // Apply one registered scan. Whole-scan fusion counts separated KF views,
    // directly merges committed landmarks, and retires demoted voxels. Save
    // is separate; observations and views must already use the prior frame.
    bool Update(VisualFeatureMap* feature_map,
                const VisualFeatureObservationVector& observations,
                const VisualFeatureMapUpdateConfig& update_config,
                VisualFeatureObservationAssociationVector* associations,
                Report* report = nullptr,
                std::string* error = nullptr,
                const std::vector<ObservationDelta::KeyFrameView>& views = {});

    // Inputs must come from PostScanAppearanceUpdate's independent prior-PnP
    // audit. Only refresh identity-addressed old appearances and one positive
    // route hit per already committed voxel; no XYZ samples or negative views.
    // accepted_associations remains parallel to input observations and retains
    // exact existing feature IDs for real-query keyframe sidecar extension.
    bool UpdateAppearances(
        VisualFeatureMap* feature_map,
        const VisualFeatureObservationVector& observations,
        const VisualFeatureObservationAssociationVector& associations,
        const VisualFeatureAppearanceUpdateConfig& update_config,
        VisualFeatureObservationAssociationVector* accepted_associations,
        Report* report = nullptr,
        std::string* error = nullptr,
        // Geometry already contributed this route's positive voxel evidence.
        bool update_belief = true);

    // Only independently audited input-reference observations enter here.
    // Apply lifecycle evidence once per source/frame/feature; it is not a
    // second voxel miss and never inserts or changes 3-D geometry.
    bool UpdateReferenceEvidence(
        VisualFeatureMap* feature_map,
        std::size_t trusted_reference_boundary,
        const VisualFeatureLifecycleEvidenceVector& evidence,
        const VisualFeatureLifecycleConfig& config,
        Report* report = nullptr,
        std::string* error = nullptr);


private:
    static VoxelKey ToVoxel(const Eigen::Vector3f& point, float voxel_size);
    static bool IsUsableDescriptor(const cv::Mat& descriptor);
    bool EnsureMapCompatibility(const VisualFeatureMap& feature_map,
                                std::string* error) const;
    bool SeedFromFeatureMap(const VisualFeatureMap& feature_map,
                            std::string* error);

    Config mConfig;
    std::unique_ptr<BeliefMap> mBelief;
    std::size_t mReferenceFeatureCount = 0;
    uint64_t mReferenceFingerprint = 0;
    bool mReferenceKnown = false;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_FEATURE_MAP_BELIEF_ADAPTER_H
