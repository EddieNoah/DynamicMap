#ifndef ORB_SLAM3_VISUAL_KEYFRAME_INDEX_H
#define ORB_SLAM3_VISUAL_KEYFRAME_INDEX_H

#include "VisualFeatureMap.h"
#include "VisualDescriptorIndex.h"

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class Map;

// A persistent image-level signature.  The descriptor rows are a bounded,
// deterministic subset of the ORB descriptors observed by one ORB-SLAM
// keyframe.  feature_indices points into the companion VisualFeatureMap and
// lets retrieval propose actual 3-D landmarks without rebuilding a live
// SLAM keyframe database.
struct VisualKeyframeRecord {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t keyframe_id = 0;
    double timestamp = -1.0;
    Eigen::Vector3f camera_center = Eigen::Vector3f::Zero();
    // Full pose and per-observation image geometry are persisted for the
    // scan-end multi-view graph. Older sidecars leave these vectors empty and
    // remain readable; new records always populate them when available.
    Eigen::Matrix4f camera_from_world = Eigen::Matrix4f::Identity();
    cv::Mat descriptors;  // N x 32, CV_8U
    std::vector<uint32_t> feature_indices;
    std::vector<Eigen::Vector2f, Eigen::aligned_allocator<Eigen::Vector2f>> pixels;
    std::vector<int> octaves;
    std::vector<float> inverse_sigma2;
};

using VisualKeyframeRecordVector = std::vector<
    VisualKeyframeRecord, Eigen::aligned_allocator<VisualKeyframeRecord>>;

struct VisualKeyframeIndexConfig {
    std::size_t maximum_keyframes = 2000;
    // Initial map budgets and persistent query growth have different lifetimes.
    bool allow_query_capacity_growth = false;
    std::size_t maximum_query_keyframes = 20000;
    bool merge_duplicate_query_views = false;
    std::size_t maximum_descriptors_per_keyframe = 512;
    int minimum_descriptors_per_keyframe = 8;
    int top_keyframes = 8;
    // Return each selected keyframe's members as a separate proposal. The
    // legacy union candidate vector is still produced for compatibility and
    // for a measured fallback when no individual hypothesis is reliable.
    bool collect_candidate_sets = false;
    // Experimental: preserve the global top-k and add a fixed top-k/4 quota
    // of voted records that contain post-reference landmarks.
    bool supplement_route_records = false;
    bool exclude_unverified_appended_features = false;
    int top_k_per_query = 4;
    int maximum_hamming_distance = 96;
    std::size_t maximum_candidates = 4096;
    int minimum_candidates = 16;
    // A runtime-only LSH proposal can replace the flat descriptor scan. It is
    // fail-open: disabled or unavailable coarse retrieval returns no proposal
    // and the caller falls back to the existing landmark/exhaustive paths.
    bool use_coarse_index = true;
    int coarse_search_neighbours = 32;
    // A full-resolution ORB frame can contain several thousand descriptors.
    // Uniformly sampling this query side keeps image-level voting bounded;
    // geometric verification still uses every query descriptor afterward.
    int coarse_max_query_descriptors = 400;
    // Keyframe expansion is a proposal, so retain the strongest feature
    // votes instead of passing every landmark observed by the selected
    // keyframes to the expensive mutual matcher.
    int coarse_max_candidates = 1400;
};

struct VisualKeyframeCandidateSet {
    int record_index = -1;
    uint64_t keyframe_id = 0;
    int descriptor_votes = 0;
    float descriptor_score = 0.0f;
    std::vector<int> feature_indices;
};

struct VisualKeyframeRetrievalResult {
    bool attempted = false;
    int keyframes_considered = 0;
    int keyframes_with_votes = 0;
    int selected_keyframes = 0;
    int candidate_features = 0;
    int voted_descriptors = 0;
    float best_score = 0.0f;
    bool coarse_index_attempted = false;
    bool coarse_index_used = false;
    int coarse_index_candidate_rows = 0;
    int query_descriptors_considered = 0;
    // Counts refer to features after ReferenceFeatureCount(), regardless of
    // whether they are represented by keyframe records or the unindexed
    // runtime fallback.
    int appended_landmarks_considered = 0;
    int appended_landmarks_voted = 0;
    int appended_landmarks_selected = 0;
    int route_records_considered = 0;
    int route_records_with_votes = 0;
    int route_records_selected = 0;
    int appended_landmarks_keyframe_proposed = 0;
    int appended_landmarks_direct_proposed = 0;
    // Populated only when collect_candidate_sets is enabled. These sets
    // preserve the selected-record boundary that the legacy union erases.
    std::vector<VisualKeyframeCandidateSet> candidate_sets;
};

struct VisualKeyframeIndexExtensionReport {
    std::size_t input_observations = 0;
    std::size_t associated_observations = 0;
    std::size_t invalid_associations = 0;
    std::size_t duplicate_frame_landmarks = 0;
    std::size_t candidate_frames = 0;
    std::size_t candidate_records = 0;
    std::size_t split_records = 0;
    std::size_t insufficient_descriptor_frames = 0;
    std::size_t capacity_dropped_frames = 0;
    std::size_t capacity_dropped_records = 0;
    std::size_t records_added = 0;
    std::size_t descriptor_references_added = 0;
    std::size_t appended_features = 0;
    std::size_t appended_features_covered = 0;
    bool full_suffix_indexed = false;
    std::size_t multiview_observations_added = 0;
};

// The index is deliberately a sidecar to .vmap.  This keeps v1/v2 feature
// maps readable and allows an index to be regenerated independently when a
// map is updated.  A missing or stale sidecar is always a recoverable
// condition: VisualLocalizer falls back to landmark-level descriptor votes.
class VisualKeyframeIndex {
public:
    static bool FromMap(Map* map,
                        const VisualFeatureMap& featureMap,
                        const VisualKeyframeIndexConfig& config,
                        VisualKeyframeIndex* output,
                        std::string* error = nullptr);

    // Copy this sidecar and append bounded records built from descriptors
    // actually measured during a registered query session. The inherited
    // sidecar must already index the complete pre-update map. Extension fails
    // closed unless every newly appended feature remains represented after
    // per-frame and keyframe-capacity sampling.
    bool ExtendWithObservations(
        const VisualFeatureMap& featureMap,
        std::size_t preUpdateFeatureCount,
        const VisualFeatureObservationVector& observations,
        const VisualFeatureObservationAssociationVector& associations,
        const VisualKeyframeIndexConfig& config,
        VisualKeyframeIndex* output,
        VisualKeyframeIndexExtensionReport* report = nullptr,
        std::string* error = nullptr,
        bool include_existing_only_views = false) const;

    bool Save(const std::string& path, std::string* error = nullptr) const;
    bool SaveAtomic(const std::string& path,
                    std::string* error = nullptr) const;
    // Rebind the sidecar to a map after append-only/lifecycle updates. The
    // indexed feature prefix must still exist in the same order.
    bool RefreshFeatureFingerprint(const VisualFeatureMap& featureMap,
                                   std::string* error = nullptr,
                                   bool requireExistingMatch = true);
    static bool Load(const std::string& path,
                     VisualKeyframeIndex* output,
                     std::string* error = nullptr);

    // Reject an index that cannot refer to the current map.  Appended map
    // features are allowed because existing feature indices remain stable.
    bool CompatibleWithFeatureCount(std::size_t featureCount) const {
        return mIndexedFeatureCount <= featureCount;
    }
    bool CompatibleWithFeatureMap(const VisualFeatureMap& featureMap) const;
    std::size_t IndexedFeatureCount() const { return mIndexedFeatureCount; }
    // Immutable provenance boundary between the original reference map and
    // all crowdsourced suffix features. It is distinct from the number of
    // features currently represented by keyframe records.
    std::size_t ReferenceFeatureCount() const { return mReferenceFeatureCount; }
    uint64_t FeatureFingerprint() const { return mFeatureFingerprint; }

    bool TransformPositions(float scale,
                            const Eigen::Matrix3f& rotation,
                            const Eigen::Vector3f& translation,
                            std::string* error = nullptr);

    // Public for deterministic unit tests and small offline index builders.
    bool SetRecords(VisualKeyframeRecordVector records,
                    std::size_t indexedFeatureCount,
                    std::string* error = nullptr,
                    uint64_t featureFingerprint = 0,
                    std::size_t referenceFeatureCount = 0);

    std::vector<int> RetrieveCandidates(
        const cv::Mat& queryDescriptors,
        const VisualFeatureMap& featureMap,
        const VisualKeyframeIndexConfig& config,
        VisualKeyframeRetrievalResult* result = nullptr) const;

    bool Empty() const { return mRecords.empty(); }
    std::size_t Size() const { return mRecords.size(); }
    const VisualKeyframeRecordVector& Records() const { return mRecords; }
    std::size_t StoredDescriptorReferences() const;
    std::size_t UniqueDescriptorCount() const;
    bool HasCompleteObservationGraph() const;

private:
    struct FlatDescriptorMetadata {
        int feature_index = -1;
        // A persistent landmark can be observed by several keyframes.  The
        // descriptor is stored once in the runtime matcher while its vote is
        // propagated to every keyframe that contains the landmark.
        std::vector<int> record_indices;
    };

    void RebuildFlattened() const;
    void RebuildAppended(const VisualFeatureMap& featureMap) const;
    static bool ValidateRecord(const VisualKeyframeRecord& record,
                               std::string* error);

    VisualKeyframeRecordVector mRecords;
    std::size_t mIndexedFeatureCount = 0;
    std::size_t mReferenceFeatureCount = 0;
    uint64_t mFeatureFingerprint = 0;

    // These are derived from mRecords and kept mutable so retrieval remains a
    // const operation.  They are never serialized.
    mutable bool mFlattenedValid = false;
    mutable cv::Mat mFlattenedDescriptors;
    mutable std::vector<FlatDescriptorMetadata> mFlattenedMetadata;
    mutable std::unique_ptr<VisualDescriptorIndex> mCoarseIndex;
    // Keep every feature after the immutable reference boundary in a separate
    // runtime matrix. This direct proposal remains available after a route
    // index is extended, so place records supplement rather than replace the
    // descriptor fallback for crowdsourced landmarks.
    mutable std::size_t mAppendedCacheFeatureCount = 0;
    mutable cv::Mat mAppendedDescriptors;
    mutable std::vector<int> mAppendedFeatureIndices;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_VISUAL_KEYFRAME_INDEX_H
