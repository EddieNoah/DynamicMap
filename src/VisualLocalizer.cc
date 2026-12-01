#include "VisualLocalizer.h"

#include "ORBextractor.h"
#include "ORBmatcher.h"

#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ORB_SLAM3 {
namespace {

class MatchingStageTimer {
public:
    MatchingStageTimer(const char* stage, int queryRows = 0, int mapRows = 0)
        : stage_(stage), queryRows_(queryRows), mapRows_(mapRows) {
        const char* flag = std::getenv("ROOM_MAPPING_PROFILE_MATCHING");
        enabled_ = flag && flag[0] != '\0' && flag[0] != '0';
        if(enabled_) start_ = std::chrono::steady_clock::now();
    }
    ~MatchingStageTimer() {
        if(!enabled_) return;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start_).count();
        std::cerr << "[matching-profile] stage=" << stage_
                  << " query_rows=" << queryRows_ << " map_rows=" << mapRows_
                  << " ms=" << ms << std::endl;
    }
private:
    const char* stage_;
    int queryRows_, mapRows_;
    bool enabled_ = false;
    std::chrono::steady_clock::time_point start_;
};

bool FiniteMatrix(const cv::Mat& matrix) {
    if (matrix.empty()) return false;
    try {
        return cv::checkRange(matrix);
    } catch (const cv::Exception&) {
        return false;
    }
}

bool ValidBinaryDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

std::string JoinReasons(const std::vector<std::string>& reasons) {
    std::ostringstream output;
    for (std::size_t i = 0; i < reasons.size(); ++i) {
        if (i > 0) output << ";";
        output << reasons[i];
    }
    return output.str();
}

}  // namespace

bool GlobalPriorPassesQualityPolicy(const VisualLocalizationResult& result,
                                   const VisualLocalizationConfig& config,
                                   std::string* rejectionReason) {
    std::vector<std::string> reasons;
    if (result.inliers < config.global_prior_minimum_inliers)
        reasons.push_back("global_prior_few_inliers");
    if (!std::isfinite(result.inlier_ratio) ||
        result.inlier_ratio < config.global_prior_minimum_inlier_ratio)
        reasons.push_back("global_prior_low_inlier_ratio");
    if (!std::isfinite(result.spatial_coverage) ||
        result.spatial_coverage < config.global_prior_minimum_coverage)
        reasons.push_back("global_prior_low_coverage");
    if (result.image_grid_cells < config.global_prior_minimum_grid_cells)
        reasons.push_back("global_prior_low_grid_coverage");
    if (!std::isfinite(result.reprojection_rmse) ||
        result.reprojection_rmse > config.global_prior_maximum_rmse_px)
        reasons.push_back("global_prior_high_rmse");
    if (rejectionReason) *rejectionReason = JoinReasons(reasons);
    return reasons.empty();
}

const char* VisualLocalizationStateName(VisualLocalizationState state) {
    switch (state) {
        case VisualLocalizationState::MAP_LOCALIZATION:
            return "MAP_LOCALIZATION";
        case VisualLocalizationState::DEGRADED_LOCALIZATION:
            return "DEGRADED_LOCALIZATION";
        case VisualLocalizationState::SLAM_FALLBACK:
            return "SLAM_FALLBACK";
        case VisualLocalizationState::MAP_RELOCALIZATION:
            return "MAP_RELOCALIZATION";
        default:
            return "UNKNOWN";
    }
}

const char* VisualLocalizationSelectionSourceName(
    VisualLocalizationSelectionSource source) {
    switch (source) {
        case VisualLocalizationSelectionSource::REFERENCE:
            return "reference";
        case VisualLocalizationSelectionSource::FALLBACK:
            return "fallback";
        case VisualLocalizationSelectionSource::NONE:
        default:
            return "none";
    }
}

VisualLocalizationSelection SelectReferenceFirstLocalization(
    const VisualLocalizationResult& reference,
    const VisualLocalizationResult* fallback) {
    if (reference.accepted) {
        return VisualLocalizationSelection{
            VisualLocalizationSelectionSource::REFERENCE, &reference};
    }
    if (fallback && fallback->accepted) {
        return VisualLocalizationSelection{
            VisualLocalizationSelectionSource::FALLBACK, fallback};
    }
    return VisualLocalizationSelection();
}

VisualLocalizationEvidenceTarget SelectVisualLocalizationEvidenceTarget(
    bool referenceFirst,
    bool fallbackWriteTarget,
    VisualLocalizationSelectionSource source) {
    if (source == VisualLocalizationSelectionSource::NONE) {
        return VisualLocalizationEvidenceTarget::NONE;
    }
    if (referenceFirst) {
        // A reference-first cascade is read-only unless the caller names an
        // output descendant explicitly.  Once that target exists, it owns the
        // shared prefix as well as appended features, so evidence from either
        // accepted arm is routed there.
        return fallbackWriteTarget
            ? VisualLocalizationEvidenceTarget::FALLBACK
            : VisualLocalizationEvidenceTarget::NONE;
    }
    return source == VisualLocalizationSelectionSource::REFERENCE
        ? VisualLocalizationEvidenceTarget::REFERENCE
        : VisualLocalizationEvidenceTarget::NONE;
}

const char* VisualLocalizationEvidenceTargetName(
    VisualLocalizationEvidenceTarget target) {
    switch (target) {
        case VisualLocalizationEvidenceTarget::REFERENCE:
            return "reference";
        case VisualLocalizationEvidenceTarget::FALLBACK:
            return "fallback";
        case VisualLocalizationEvidenceTarget::NONE:
        default:
            return "none";
    }
}

bool ReferenceFirstUpdateShadowOutputsConflict(
    bool referenceFirstLocalization,
    bool referenceFirstUpdateOutput,
    bool lifecycleViewpointShadowOutput,
    bool sessionLocalAnchorShadowOutput,
    bool sparseVoxelSegmentShadowOutput,
    bool finalizedSimilarityShadowOutput) {
    if (!referenceFirstLocalization || !referenceFirstUpdateOutput) {
        return false;
    }
    return lifecycleViewpointShadowOutput ||
           sessionLocalAnchorShadowOutput ||
           sparseVoxelSegmentShadowOutput ||
           finalizedSimilarityShadowOutput;
}

LocalizationStateMachine::LocalizationStateMachine(
    LocalizationStateMachineConfig config)
    : mConfig(config) {
    mConfig.failures_to_fallback = std::max(1, mConfig.failures_to_fallback);
    mConfig.successes_to_recover = std::max(1, mConfig.successes_to_recover);
}

VisualLocalizationState LocalizationStateMachine::Update(bool priorAccepted) {
    if (priorAccepted) {
        mFailureStreak = 0;
        if (mState == VisualLocalizationState::SLAM_FALLBACK) {
            ++mRecoveryStreak;
            if (mRecoveryStreak >= mConfig.successes_to_recover) {
                mState = VisualLocalizationState::MAP_LOCALIZATION;
                mRecoveryStreak = 0;
            } else {
                mState = VisualLocalizationState::MAP_RELOCALIZATION;
            }
        } else {
            mRecoveryStreak = 0;
            mState = VisualLocalizationState::MAP_LOCALIZATION;
        }
        return mState;
    }

    mRecoveryStreak = 0;
    ++mFailureStreak;
    if (mState == VisualLocalizationState::SLAM_FALLBACK) {
        return mState;
    }
    if (mFailureStreak >= mConfig.failures_to_fallback) {
        mState = VisualLocalizationState::SLAM_FALLBACK;
    } else {
        mState = VisualLocalizationState::DEGRADED_LOCALIZATION;
    }
    return mState;
}

VisualLocalizer::VisualLocalizer(const VisualFeatureMap& featureMap,
                                 const VisualCameraModel& camera,
                                 const VisualLocalizationConfig& config,
                                 const VisualKeyframeIndex* keyframeIndex)
    : mFeatureMap(featureMap),
      mCamera(camera),
      mConfig(config),
      mKeyframeIndex(keyframeIndex) {
    if (mKeyframeIndex &&
        mKeyframeIndex->CompatibleWithFeatureMap(mFeatureMap)) {
        mIndexedFeatureCount = mKeyframeIndex->IndexedFeatureCount();
        mAppendedFeatureBoundary = mKeyframeIndex->ReferenceFeatureCount();
        mAppendedLandmarkBoundaryKnown =
            mAppendedFeatureBoundary <= mFeatureMap.Size();
    }
    mConfig.max_hamming_distance =
        std::max(1, mConfig.max_hamming_distance);
    mConfig.descriptor_ratio =
        std::max(0.1f, std::min(0.99f, mConfig.descriptor_ratio));
    if (!std::isfinite(mConfig.relaxed_reverse_descriptor_ratio) ||
        mConfig.relaxed_reverse_descriptor_ratio <= 0.0f ||
        mConfig.relaxed_reverse_descriptor_ratio >= 1.0f) {
        mConfig.relaxed_reverse_descriptor_ratio = 0.90f;
    }
    mConfig.relaxed_reverse_descriptor_ratio = std::max(
        mConfig.descriptor_ratio,
        std::min(0.99f, mConfig.relaxed_reverse_descriptor_ratio));
    mConfig.minimum_descriptor_matches =
        std::max(4, mConfig.minimum_descriptor_matches);
    mConfig.minimum_inliers = std::max(4, mConfig.minimum_inliers);
    mConfig.minimum_inlier_ratio =
        std::max(0.0f, std::min(1.0f, mConfig.minimum_inlier_ratio));
    mConfig.projection_minimum_inliers = std::max(
        mConfig.minimum_inliers, mConfig.projection_minimum_inliers);
    mConfig.projection_minimum_inlier_ratio = std::max(
        0.0f, std::min(mConfig.minimum_inlier_ratio,
                        mConfig.projection_minimum_inlier_ratio));
    mConfig.maximum_reprojection_rmse =
        std::max(0.1f, mConfig.maximum_reprojection_rmse);
    mConfig.minimum_spatial_coverage =
        std::max(0.0f, std::min(1.0f, mConfig.minimum_spatial_coverage));
    mConfig.minimum_positive_depth_ratio =
        std::max(0.0f, std::min(1.0f, mConfig.minimum_positive_depth_ratio));
    mConfig.minimum_reference_inliers_for_update =
        std::max(0, mConfig.minimum_reference_inliers_for_update);
    mConfig.minimum_trusted_map_inliers =
        std::max(1, mConfig.minimum_trusted_map_inliers);
    mConfig.ransac_iterations = std::max(20, mConfig.ransac_iterations);
    mConfig.ransac_reprojection_error =
        std::max(0.1f, mConfig.ransac_reprojection_error);
    mConfig.ransac_confidence =
        std::max(0.5f, std::min(0.999999f, mConfig.ransac_confidence));
    mConfig.quality_weight_floor = std::max(
        0.01f, std::min(1.0f, mConfig.quality_weight_floor));
    mConfig.quality_weight_ceiling = std::max(
        mConfig.quality_weight_floor,
        std::min(16.0f, mConfig.quality_weight_ceiling));
    mConfig.quality_reprojection_scale_px = std::max(
        0.01f, mConfig.quality_reprojection_scale_px);
    mConfig.quality_position_scale_m = std::max(
        0.0001f, mConfig.quality_position_scale_m);
    mConfig.quality_geometry_sigma_scale_m = std::max(
        0.0001f, mConfig.quality_geometry_sigma_scale_m);
    mConfig.appended_initial_pose_weight = std::max(
        0.01f, std::min(1.0f, mConfig.appended_initial_pose_weight));
    mConfig.appended_full_weight_validation_count = std::max(
        3, mConfig.appended_full_weight_validation_count);
    mConfig.refinement_huber_delta_px = std::max(
        0.1f, mConfig.refinement_huber_delta_px);
    mConfig.weighted_refinement_iterations = std::max(
        0, std::min(20, mConfig.weighted_refinement_iterations));
    mConfig.covariance_pixel_sigma_px = std::max(
        0.05f, mConfig.covariance_pixel_sigma_px);
    mConfig.minimum_depth_samples = std::max(1, mConfig.minimum_depth_samples);
    mConfig.depth_absolute_tolerance_m =
        std::max(0.001f, mConfig.depth_absolute_tolerance_m);
    mConfig.depth_relative_tolerance =
        std::max(0.0f, mConfig.depth_relative_tolerance);
    mConfig.minimum_depth_inlier_ratio =
        std::max(0.0f, std::min(1.0f, mConfig.minimum_depth_inlier_ratio));
    mConfig.lifecycle_visibility_margin_px =
        std::max(0.0f, std::min(32.0f, mConfig.lifecycle_visibility_margin_px));
    if (!std::isfinite(mConfig.lifecycle_keypoint_radius_px) ||
        mConfig.lifecycle_keypoint_radius_px <= 0.0f) {
        mConfig.lifecycle_keypoint_radius_px = 12.0f;
    }
    mConfig.lifecycle_keypoint_radius_px = std::min(
        128.0f, mConfig.lifecycle_keypoint_radius_px);
    mConfig.lifecycle_max_descriptor_distance = std::max(
        1, std::min(256, mConfig.lifecycle_max_descriptor_distance));
    if (!std::isfinite(mConfig.lifecycle_occlusion_tolerance_m) ||
        mConfig.lifecycle_occlusion_tolerance_m <= 0.0f) {
        mConfig.lifecycle_occlusion_tolerance_m = 0.15f;
    }
    mConfig.retrieval.top_k_per_query = std::max(
        1, std::min(32, mConfig.retrieval.top_k_per_query));
    mConfig.retrieval.maximum_candidates = std::max(
        4, mConfig.retrieval.maximum_candidates);
    mConfig.retrieval.minimum_candidates = std::max(
        4, std::min(mConfig.retrieval.maximum_candidates,
                     mConfig.retrieval.minimum_candidates));
    mConfig.retrieval.maximum_hamming_distance = std::max(
        1, std::min(256, mConfig.retrieval.maximum_hamming_distance));
    mConfig.retrieval.top_keyframes = std::max(
        1, std::min(128, mConfig.retrieval.top_keyframes));
    if (!std::isfinite(mConfig.projection_search_radius_px) ||
        mConfig.projection_search_radius_px < 1.0f) {
        mConfig.projection_search_radius_px = 20.0f;
    }
    if (!std::isfinite(mConfig.projection_image_margin_px) ||
        mConfig.projection_image_margin_px < 0.0f) {
        mConfig.projection_image_margin_px = 10.0f;
    }
    mConfig.projection_max_hamming_distance = std::max(
        1, std::min(256, mConfig.projection_max_hamming_distance));
    if (!std::isfinite(mConfig.projection_descriptor_ratio) ||
        mConfig.projection_descriptor_ratio <= 0.0f ||
        mConfig.projection_descriptor_ratio >= 1.0f) {
        mConfig.projection_descriptor_ratio = 0.85f;
    }
    if (!std::isfinite(mConfig.projection_max_translation_correction_m)) {
        mConfig.projection_max_translation_correction_m = -1.0f;
    }
    if (!std::isfinite(mConfig.projection_max_rotation_correction_deg)) {
        mConfig.projection_max_rotation_correction_deg = -1.0f;
    }

    mCameraMatrix = (cv::Mat_<float>(3, 3)
        << mCamera.fx, 0.0f, mCamera.cx,
           0.0f, mCamera.fy, mCamera.cy,
           0.0f, 0.0f, 1.0f);
    if (!mCamera.distortion.empty()) {
        mDistortion = cv::Mat(static_cast<int>(mCamera.distortion.size()),
                              1, CV_32F);
        for (std::size_t i = 0; i < mCamera.distortion.size(); ++i) {
            mDistortion.at<float>(static_cast<int>(i), 0) =
                mCamera.distortion[i];
        }
    }

    const int nFeatures = std::max(100, std::min(20000, mConfig.orb_features));
    mConfig.orb_scale_factor =
        std::max(1.01f, std::min(2.0f, mConfig.orb_scale_factor));
    mConfig.orb_levels = std::max(1, std::min(16, mConfig.orb_levels));
    mConfig.orb_initial_fast_threshold =
        std::max(1, std::min(100, mConfig.orb_initial_fast_threshold));
    mConfig.orb_minimum_fast_threshold =
        std::max(1, std::min(100, mConfig.orb_minimum_fast_threshold));
    // The query extractor follows the same ORB pyramid family as the map
    // builder.  The feature count is intentionally bounded independently of
    // the number of map records so a very dense map remains responsive.
    mExtractor.reset(new ORBextractor(
        nFeatures, mConfig.orb_scale_factor, mConfig.orb_levels,
        mConfig.orb_initial_fast_threshold,
        mConfig.orb_minimum_fast_threshold));

    BuildMapCaches();
}

VisualLocalizer::~VisualLocalizer() = default;

void VisualLocalizer::RefreshMapCaches() {
    // The keyframe index object is owned by the caller and may have been
    // extended in place. Re-read its coverage before rebuilding the caches.
    mIndexedFeatureCount = 0;
    mAppendedFeatureBoundary = 0;
    mAppendedLandmarkBoundaryKnown = false;
    if (mKeyframeIndex &&
        mKeyframeIndex->CompatibleWithFeatureMap(mFeatureMap)) {
        mIndexedFeatureCount = mKeyframeIndex->IndexedFeatureCount();
        mAppendedFeatureBoundary = mKeyframeIndex->ReferenceFeatureCount();
        mAppendedLandmarkBoundaryKnown =
            mAppendedFeatureBoundary <= mFeatureMap.Size();
    }
    BuildMapCaches();
}

void VisualLocalizer::BuildMapCaches() {
    mMapDescriptors.release();
    mDescriptorMapIndices.clear();
    mFeatureDescriptorRows.assign(mFeatureMap.Size(), -1);
    mHasAppearanceBank = false;

    if (!mFeatureMap.Empty()) {
        // Build a compact active-only descriptor matrix. Keeping retired rows
        // in the BF index can consume the top-k retrieval slots when an old
        // descriptor is duplicated by a replacement feature; invalid rows
        // would have the same effect through all-zero descriptors.
        std::vector<int> activeIndices;
        std::vector<cv::Mat> descriptorRows;
        activeIndices.reserve(mFeatureMap.Size());
        for (std::size_t i = 0; i < mFeatureMap.Size(); ++i) {
            const VisualFeature& feature = mFeatureMap.Features()[i];
            if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
                feature.lifecycle == VisualFeatureLifecycleState::REPLACED) {
                continue;
            }
            if (mConfig.exclude_unverified_appended_descriptors &&
                mAppendedLandmarkBoundaryKnown &&
                i >= mAppendedFeatureBoundary && !feature.globally_verified) {
                continue;
            }
            std::vector<cv::Mat> bank = feature.descriptors;
            if (bank.size() > 1) mHasAppearanceBank = true;
            if (bank.empty() && !feature.descriptor.empty()) {
                bank.push_back(feature.descriptor);
            }
            for (const cv::Mat& raw : bank) {
                const cv::Mat descriptor = raw.reshape(1, 1);
                if (descriptor.empty() || descriptor.type() != CV_8U ||
                    descriptor.cols != 32) continue;
                activeIndices.push_back(static_cast<int>(i));
                descriptorRows.push_back(descriptor.clone());
            }
        }
        if (!activeIndices.empty()) {
            mMapDescriptors = cv::Mat(
                static_cast<int>(activeIndices.size()), 32, CV_8U);
            for (std::size_t row = 0; row < activeIndices.size(); ++row) {
                descriptorRows[row].copyTo(
                    mMapDescriptors.row(static_cast<int>(row)));
            }
            mDescriptorMapIndices = std::move(activeIndices);
            for (std::size_t row = 0; row < mDescriptorMapIndices.size(); ++row) {
                const std::size_t featureIndex = static_cast<std::size_t>(
                    mDescriptorMapIndices[row]);
                if (mFeatureDescriptorRows[featureIndex] < 0) {
                    mFeatureDescriptorRows[featureIndex] = static_cast<int>(row);
                }
            }
        }
    }

    mReferenceViewingRays.clear();
    mReferenceViewingRays.resize(mFeatureMap.Size());
    if (mAppendedLandmarkBoundaryKnown && mKeyframeIndex) {
        for (const VisualKeyframeRecord& record : mKeyframeIndex->Records()) {
            if (!record.camera_center.allFinite()) continue;
            for (const uint32_t rawFeatureIndex : record.feature_indices) {
                const std::size_t featureIndex =
                    static_cast<std::size_t>(rawFeatureIndex);
                if (featureIndex >= mFeatureMap.Size() ||
                    featureIndex >= mIndexedFeatureCount) {
                    continue;
                }
                Eigen::Vector3f ray =
                    mFeatureMap.Features()[featureIndex].position -
                    record.camera_center;
                const float norm = ray.norm();
                if (!ray.allFinite() || !std::isfinite(norm) ||
                    norm <= 1e-6f) {
                    continue;
                }
                mReferenceViewingRays[featureIndex].push_back(ray / norm);
            }
        }
    }
}

bool VisualLocalizer::IsCameraUsable() const {
    if (!(std::isfinite(mCamera.fx) && std::isfinite(mCamera.fy) &&
           std::isfinite(mCamera.cx) && std::isfinite(mCamera.cy) &&
           mCamera.fx > 0.0f && mCamera.fy > 0.0f &&
           mCamera.width > 0 && mCamera.height > 0 &&
           FiniteMatrix(mCameraMatrix))) {
        return false;
    }
    for (const float coefficient : mCamera.distortion) {
        if (!std::isfinite(coefficient)) return false;
    }
    return true;
}

std::vector<int> VisualLocalizer::RetrieveCandidates(
    const cv::Mat& queryDescriptors,
    VisualLocalizationResult* result,
    std::vector<VisualKeyframeCandidateSet>* candidateSets) const {
    MatchingStageTimer timer("retrieval", queryDescriptors.rows, mMapDescriptors.rows);
    std::vector<int> candidates;
    if (candidateSets) candidateSets->clear();
    if (queryDescriptors.empty() || mMapDescriptors.empty() ||
        queryDescriptors.type() != CV_8U || queryDescriptors.cols != 32 ||
        mMapDescriptors.type() != CV_8U || mMapDescriptors.cols != 32) {
        return candidates;
    }

    // A persistent keyframe sidecar is the image-level proposal stage. It
    // returns feature indices already associated with selected reference
    // keyframes, so the existing one-to-one matcher and PnP verifier remain
    // the only pose-estimation authority. If the sidecar is sparse or stale,
    // continue with the landmark-level proposal below.
    if (mKeyframeIndex && mConfig.retrieval.use_persistent_keyframes &&
        !mKeyframeIndex->Empty() &&
        mKeyframeIndex->CompatibleWithFeatureMap(mFeatureMap)) {
        VisualKeyframeIndexConfig keyframeConfig;
        keyframeConfig.top_keyframes = mConfig.retrieval.top_keyframes;
        keyframeConfig.collect_candidate_sets =
            mConfig.retrieval.independent_keyframe_hypotheses;
        keyframeConfig.supplement_route_records =
            mConfig.retrieval.supplement_route_records;
        keyframeConfig.exclude_unverified_appended_features =
            mConfig.exclude_unverified_appended_descriptors;
        keyframeConfig.top_k_per_query = mConfig.retrieval.top_k_per_query;
        keyframeConfig.maximum_hamming_distance =
            mConfig.retrieval.maximum_hamming_distance;
        keyframeConfig.maximum_candidates =
            static_cast<std::size_t>(mConfig.retrieval.maximum_candidates);
        keyframeConfig.minimum_candidates = mConfig.retrieval.minimum_candidates;
        keyframeConfig.use_coarse_index =
            mConfig.retrieval.use_keyframe_coarse_index;
        keyframeConfig.coarse_search_neighbours =
            mConfig.retrieval.keyframe_coarse_search_neighbours;
        keyframeConfig.coarse_max_query_descriptors =
            mConfig.retrieval.keyframe_coarse_max_query_descriptors;
        keyframeConfig.coarse_max_candidates =
            mConfig.retrieval.keyframe_coarse_max_candidates;
        VisualKeyframeRetrievalResult keyframeResult;
        candidates = mKeyframeIndex->RetrieveCandidates(
            queryDescriptors, mFeatureMap, keyframeConfig, &keyframeResult);
        if (candidateSets) {
            *candidateSets = std::move(keyframeResult.candidate_sets);
        }
        if (result) {
            result->keyframe_retrieval_attempted = keyframeResult.attempted;
            result->keyframe_retrieval_candidates =
                keyframeResult.candidate_features;
            result->keyframe_retrieval_voted_descriptors =
                keyframeResult.voted_descriptors;
            result->keyframe_retrieval_selected_keyframes =
                keyframeResult.selected_keyframes;
            result->keyframe_retrieval_best_score = keyframeResult.best_score;
            result->keyframe_retrieval_query_descriptors =
                keyframeResult.query_descriptors_considered;
            result->keyframe_coarse_index_attempted =
                keyframeResult.coarse_index_attempted;
            result->keyframe_coarse_index_used =
                keyframeResult.coarse_index_used;
            result->keyframe_coarse_index_candidate_rows =
                keyframeResult.coarse_index_candidate_rows;
            result->keyframe_appended_landmarks_considered =
                keyframeResult.appended_landmarks_considered;
            result->keyframe_appended_landmarks_voted =
                keyframeResult.appended_landmarks_voted;
            result->keyframe_appended_landmarks_selected =
                keyframeResult.appended_landmarks_selected;
            result->keyframe_route_records_considered =
                keyframeResult.route_records_considered;
            result->keyframe_route_records_with_votes =
                keyframeResult.route_records_with_votes;
            result->keyframe_route_records_selected =
                keyframeResult.route_records_selected;
            result->keyframe_appended_landmarks_keyframe_proposed =
                keyframeResult.appended_landmarks_keyframe_proposed;
            result->keyframe_appended_landmarks_direct_proposed =
                keyframeResult.appended_landmarks_direct_proposed;
            result->retrieval_candidates = keyframeResult.candidate_features;
            result->retrieval_voted_features = keyframeResult.voted_descriptors;
            result->retrieval_best_score = keyframeResult.best_score;
        }
        const int usefulProposalSize = std::max(
            4, std::min(mConfig.retrieval.minimum_candidates,
                        mConfig.minimum_descriptor_matches));
        // The sidecar stores one compact descriptor per landmark. When a
        // feature has view-specific bank entries, use the landmark-level
        // retrieval below so an alternate appearance can propose that
        // feature even if its primary sidecar row is not close enough.
        if (static_cast<int>(candidates.size()) >= usefulProposalSize &&
            (!mHasAppearanceBank ||
             mConfig.retrieval
                 .allow_keyframe_candidates_with_appearance_bank)) {
            return candidates;
        }
        candidates.clear();
        if (result) result->keyframe_retrieval_fallback_landmark = true;
    }

    std::vector<std::vector<cv::DMatch>> nearest;
    try {
        cv::BFMatcher matcher(cv::NORM_HAMMING, false);
        matcher.knnMatch(queryDescriptors, mMapDescriptors, nearest,
                         mConfig.retrieval.top_k_per_query);
    } catch (const cv::Exception&) {
        return candidates;
    }

    struct Vote {
        int count = 0;
        float score = 0.0f;
    };
    std::vector<Vote> votes(static_cast<std::size_t>(mMapDescriptors.rows));
    int votedFeatures = 0;
    float bestScore = 0.0f;
    for (const std::vector<cv::DMatch>& row : nearest) {
        for (const cv::DMatch& match : row) {
            if (match.trainIdx < 0 ||
                match.trainIdx >= mMapDescriptors.rows ||
                match.distance > mConfig.retrieval.maximum_hamming_distance) {
                continue;
            }
            // Lifecycle retirement is a hard exclusion for new localization.
            // Apply it during retrieval as well as in the later one-to-one
            // matcher; otherwise stale records can consume the candidate
            // budget and hide active landmarks with the same descriptor.
            const float score = 1.0f /
                (1.0f + std::max(0.0f, match.distance));
            Vote& vote = votes[static_cast<std::size_t>(match.trainIdx)];
            if (vote.count == 0) ++votedFeatures;
            ++vote.count;
            vote.score += score;
            bestScore = std::max(bestScore, vote.score);
        }
    }
    if (result) {
        result->retrieval_voted_features = votedFeatures;
        result->retrieval_best_score = bestScore;
    }
    if (votedFeatures < mConfig.retrieval.minimum_candidates) return candidates;

    std::vector<int> ranked;
    ranked.reserve(static_cast<std::size_t>(votedFeatures));
    for (int index = 0; index < mMapDescriptors.rows; ++index) {
        if (votes[static_cast<std::size_t>(index)].count > 0 &&
            index < static_cast<int>(mDescriptorMapIndices.size())) {
            ranked.push_back(index);
        }
    }
    std::sort(ranked.begin(), ranked.end(), [&](int left, int right) {
        const Vote& a = votes[static_cast<std::size_t>(left)];
        const Vote& b = votes[static_cast<std::size_t>(right)];
        if (a.score != b.score) return a.score > b.score;
        if (a.count != b.count) return a.count > b.count;
        return left < right;
    });
    const std::size_t limit = std::min<std::size_t>(
        ranked.size(), static_cast<std::size_t>(
            mConfig.retrieval.maximum_candidates));
    candidates.reserve(limit);
    std::unordered_set<int> selectedFeatures;
    for (std::size_t rank = 0; rank < limit; ++rank) {
        const int featureIndex = mDescriptorMapIndices[
            static_cast<std::size_t>(ranked[rank])];
        if (selectedFeatures.insert(featureIndex).second) {
            candidates.push_back(featureIndex);
        }
    }
    if (candidates.size() < static_cast<std::size_t>(
            mConfig.retrieval.minimum_candidates)) {
        candidates.clear();
    }
    if (result) {
        result->retrieval_candidates = static_cast<int>(candidates.size());
    }
    return candidates;
}

std::vector<VisualLocalizer::DescriptorMatch>
VisualLocalizer::MatchDescriptors(
    const cv::Mat& queryDescriptors,
    const std::vector<int>* candidateIndices,
    bool relaxReverseRatio) const {
    MatchingStageTimer timer(candidateIndices ? "match_candidates" : "match_all",
                             queryDescriptors.rows, mMapDescriptors.rows);
    std::vector<DescriptorMatch> matches;
    if (queryDescriptors.empty() || mMapDescriptors.empty() ||
        queryDescriptors.type() != CV_8U || queryDescriptors.cols != 32 ||
        mMapDescriptors.type() != CV_8U || mMapDescriptors.cols != 32) {
        return matches;
    }

    std::vector<int> mapIndices;
    std::vector<int> trainRows;
    cv::Mat trainDescriptors;
    if (candidateIndices) {
        MatchingStageTimer collectTimer("candidate_rows", queryDescriptors.rows,
                                         mMapDescriptors.rows);
        const char* legacyLookup = std::getenv("ROOM_MAPPING_LEGACY_DESCRIPTOR_LOOKUP");
        const bool useLegacyLookup = legacyLookup && legacyLookup[0] == '1';
        std::unordered_set<int> seen;
        mapIndices.reserve(candidateIndices->size() * 2);
        trainRows.reserve(candidateIndices->size() * 2);
        for (const int index : *candidateIndices) {
            if (index < 0 ||
                !seen.insert(index).second) {
                continue;
            }
            // BuildMapCaches appends every bank's rows contiguously and
            // stores its first row. Preserve the exact old descriptor row
            // order, including alternate appearances, without scanning all
            // map rows once per candidate/hypothesis.
            if(useLegacyLookup) {
                for (std::size_t row = 0; row < mDescriptorMapIndices.size(); ++row) {
                    if (mDescriptorMapIndices[row] != index) continue;
                    mapIndices.push_back(index);
                    trainRows.push_back(static_cast<int>(row));
                }
            } else if(static_cast<std::size_t>(index) < mFeatureDescriptorRows.size()) {
                const int first = mFeatureDescriptorRows[static_cast<std::size_t>(index)];
                for(int row = first; row >= 0 &&
                    row < static_cast<int>(mDescriptorMapIndices.size()) &&
                    mDescriptorMapIndices[static_cast<std::size_t>(row)] == index; ++row) {
                    mapIndices.push_back(index);
                    trainRows.push_back(row);
                }
            }
        }
        if (mapIndices.empty()) return matches;
        trainDescriptors = cv::Mat(static_cast<int>(mapIndices.size()),
                                   mMapDescriptors.cols, CV_8U);
        for (std::size_t row = 0; row < mapIndices.size(); ++row) {
            const int descriptorRow = trainRows[row];
            if (descriptorRow < 0 || descriptorRow >= mMapDescriptors.rows) {
                return matches;
            }
            mMapDescriptors.row(descriptorRow).copyTo(
                trainDescriptors.row(static_cast<int>(row)));
        }
    } else {
        trainDescriptors = mMapDescriptors;
        mapIndices = mDescriptorMapIndices;
    }

    std::vector<std::vector<cv::DMatch>> forward;
    std::vector<std::vector<cv::DMatch>> reverse;
    std::vector<int> reverseRows;
    try {
        cv::BFMatcher matcher(cv::NORM_HAMMING, false);
        {
            MatchingStageTimer forwardTimer("match_forward", queryDescriptors.rows,
                                            trainDescriptors.rows);
            matcher.knnMatch(queryDescriptors, trainDescriptors, forward, 2);
        }
        {
            // Reverse nearest neighbours are consulted only for the winning
            // train rows that pass the forward distance/ratio tests. Their
            // reverse search still uses ALL query descriptors, with the same
            // order and tie handling. Skipping the other train rows is exact,
            // including appearance-bank duplicates and relaxed reverse ratio.
            const char* legacyReverse = std::getenv(
                "ROOM_MAPPING_LEGACY_REVERSE_MATCHING");
            const bool useLegacyReverse = legacyReverse && legacyReverse[0] == '1';
            cv::Mat reverseDescriptors;
            if(useLegacyReverse) {
                reverseDescriptors = trainDescriptors;
            } else {
                std::vector<bool> needed(trainDescriptors.rows, false);
                for(const auto& candidates : forward) {
                    if(candidates.empty()) continue;
                    const auto& best = candidates.front();
                    if(best.trainIdx < 0 || best.trainIdx >= trainDescriptors.rows ||
                       best.distance > mConfig.max_hamming_distance) continue;
                    const cv::DMatch* second = nullptr;
                    for(std::size_t i = 1; i < candidates.size(); ++i) {
                        const auto& candidate = candidates[i];
                        if(candidate.trainIdx < 0 ||
                           candidate.trainIdx >= trainDescriptors.rows ||
                           mapIndices[candidate.trainIdx] != mapIndices[best.trainIdx]) {
                            second = &candidate;
                            break;
                        }
                    }
                    if(second && best.distance >= mConfig.descriptor_ratio * second->distance)
                        continue;
                    needed[best.trainIdx] = true;
                }
                for(int row = 0; row < trainDescriptors.rows; ++row)
                    if(needed[row]) reverseRows.push_back(row);
                reverseDescriptors.create(static_cast<int>(reverseRows.size()), 32, CV_8U);
                for(std::size_t row = 0; row < reverseRows.size(); ++row)
                    trainDescriptors.row(reverseRows[row]).copyTo(
                        reverseDescriptors.row(static_cast<int>(row)));
            }
            MatchingStageTimer reverseTimer("match_reverse", queryDescriptors.rows,
                                            reverseDescriptors.rows);
            if(!reverseDescriptors.empty())
                matcher.knnMatch(reverseDescriptors, queryDescriptors, reverse, 2);
        }
    } catch (const cv::Exception&) {
        return matches;
    }

    std::vector<int> reverseBest(static_cast<std::size_t>(
        trainDescriptors.rows), -1);
    const float reverseRatio = relaxReverseRatio
        ? mConfig.relaxed_reverse_descriptor_ratio
        : mConfig.descriptor_ratio;
    for (int mapIndex = 0; mapIndex < static_cast<int>(reverse.size());
         ++mapIndex) {
        const auto& reverseCandidates =
            reverse[static_cast<std::size_t>(mapIndex)];
        if (reverseCandidates.size() < 2) continue;
        const cv::DMatch& best = reverseCandidates[0];
        const cv::DMatch& second = reverseCandidates[1];
        if (best.distance <= mConfig.max_hamming_distance &&
            best.distance < reverseRatio * second.distance) {
            const int originalRow = reverseRows.empty() ? mapIndex : reverseRows[mapIndex];
            reverseBest[static_cast<std::size_t>(originalRow)] = best.trainIdx;
        }
    }

    for (const auto& forwardCandidates : forward) {
        if (forwardCandidates.empty()) continue;
        const cv::DMatch& best = forwardCandidates[0];
        if (best.trainIdx < 0 ||
            best.trainIdx >= static_cast<int>(mapIndices.size())) continue;
        const cv::DMatch* second = nullptr;
        for (std::size_t candidateIndex = 1;
             candidateIndex < forwardCandidates.size(); ++candidateIndex) {
            const cv::DMatch& candidate = forwardCandidates[candidateIndex];
            if (candidate.trainIdx < 0 ||
                candidate.trainIdx >= static_cast<int>(mapIndices.size()) ||
                mapIndices[static_cast<std::size_t>(candidate.trainIdx)] !=
                    mapIndices[static_cast<std::size_t>(best.trainIdx)]) {
                second = &candidate;
                break;
            }
        }
        // A single landmark may contribute several appearance rows. Do not
        // reject an otherwise valid match merely because its second-nearest
        // row belongs to the same landmark; ratio testing is only meaningful
        // against a competing 3-D feature.
        const bool hasCompetingFeature = second != nullptr;
        if (!second) {
            static const cv::DMatch kNoSecond;
            second = &kNoSecond;
        }
        if (best.distance > mConfig.max_hamming_distance ||
            (hasCompetingFeature &&
             best.distance >= mConfig.descriptor_ratio * second->distance) ||
            best.trainIdx < 0 ||
            best.trainIdx >= static_cast<int>(reverseBest.size()) ||
            reverseBest[static_cast<std::size_t>(best.trainIdx)] !=
                best.queryIdx) {
            continue;
        }
        const int globalMapIndex = mapIndices[static_cast<std::size_t>(
            best.trainIdx)];
        if (globalMapIndex < 0 ||
            globalMapIndex >= static_cast<int>(mFeatureMap.Size())) continue;
        // Retired records remain serialized for auditability, but they must
        // not participate in new localization correspondences.
        const VisualFeatureLifecycleState lifecycle =
            mFeatureMap.Features()[static_cast<std::size_t>(globalMapIndex)].lifecycle;
        if (lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            lifecycle == VisualFeatureLifecycleState::REPLACED) {
            continue;
        }
        DescriptorMatch match;
        match.query = best.queryIdx;
        match.train = globalMapIndex;
        match.distance = best.distance;
        matches.push_back(match);
    }

    std::sort(matches.begin(), matches.end(),
              [](const DescriptorMatch& left, const DescriptorMatch& right) {
                  return left.distance < right.distance;
              });
    std::unordered_set<int> usedQueries;
    std::unordered_set<int> usedMapFeatures;
    std::vector<DescriptorMatch> uniqueMatches;
    uniqueMatches.reserve(matches.size());
    for (const DescriptorMatch& match : matches) {
        if (usedQueries.insert(match.query).second &&
            usedMapFeatures.insert(match.train).second) {
            uniqueMatches.push_back(match);
        }
    }
    return uniqueMatches;
}

std::vector<VisualLocalizer::DescriptorMatch>
VisualLocalizer::MatchByProjection(
    const VisualQueryFeatures& query,
    const Sophus::SE3f& predictedCameraFromMap,
    float searchRadiusPx,
    int* projectedLandmarks) const {
    if (projectedLandmarks) *projectedLandmarks = 0;
    std::vector<DescriptorMatch> matches;
    const Eigen::Matrix4f transform = predictedCameraFromMap.matrix();
    if (!transform.allFinite() || query.descriptors.empty() ||
        query.keypoints.empty()) {
        return matches;
    }

    const Eigen::Matrix3f rotation =
        predictedCameraFromMap.rotationMatrix();
    const Eigen::Vector3f translation =
        predictedCameraFromMap.translation();
    cv::Mat rotationMat(3, 3, CV_32F);
    cv::Mat translationMat(3, 1, CV_32F);
    for (int row = 0; row < 3; ++row) {
        translationMat.at<float>(row, 0) = translation(row);
        for (int column = 0; column < 3; ++column) {
            rotationMat.at<float>(row, column) = rotation(row, column);
        }
    }
    cv::Mat rvec;
    try {
        cv::Rodrigues(rotationMat, rvec);
    } catch (const cv::Exception&) {
        return matches;
    }

    std::vector<cv::Point3f> objectPoints;
    objectPoints.reserve(mFeatureMap.Size());
    for (const VisualFeature& feature : mFeatureMap.Features()) {
        objectPoints.emplace_back(feature.position.x(), feature.position.y(),
                                  feature.position.z());
    }
    std::vector<cv::Point2f> projections;
    try {
        cv::projectPoints(objectPoints, rvec, translationMat, mCameraMatrix,
                          mDistortion, projections);
    } catch (const cv::Exception&) {
        return matches;
    }
    if (projections.size() != mFeatureMap.Size()) return matches;

    const float radius = std::isfinite(searchRadiusPx) &&
            searchRadiusPx >= 1.0f
        ? searchRadiusPx
        : mConfig.projection_search_radius_px;
    const float radiusSquared = radius * radius;
    const int gridColumns = std::max(
        1, static_cast<int>(std::ceil(mCamera.width / radius)));
    const int gridRows = std::max(
        1, static_cast<int>(std::ceil(mCamera.height / radius)));
    std::vector<std::vector<int>> grid(
        static_cast<std::size_t>(gridColumns * gridRows));
    const float margin = mConfig.projection_image_margin_px;
    int visible = 0;
    for (std::size_t featureIndex = 0;
         featureIndex < mFeatureMap.Size(); ++featureIndex) {
        const VisualFeature& feature = mFeatureMap.Features()[featureIndex];
        if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
            mFeatureDescriptorRows[featureIndex] < 0) {
            continue;
        }
        const Eigen::Vector3f cameraPoint =
            rotation * feature.position + translation;
        const cv::Point2f& projection = projections[featureIndex];
        if (!cameraPoint.allFinite() || cameraPoint.z() <= 0.0f ||
            !std::isfinite(projection.x) || !std::isfinite(projection.y) ||
            projection.x < margin || projection.y < margin ||
            projection.x >= mCamera.width - margin ||
            projection.y >= mCamera.height - margin) {
            continue;
        }
        const int column = std::min(
            gridColumns - 1,
            std::max(0, static_cast<int>(projection.x / radius)));
        const int row = std::min(
            gridRows - 1,
            std::max(0, static_cast<int>(projection.y / radius)));
        grid[static_cast<std::size_t>(row * gridColumns + column)].push_back(
            static_cast<int>(featureIndex));
        ++visible;
    }
    if (projectedLandmarks) *projectedLandmarks = visible;

    for (int queryIndex = 0;
         queryIndex < static_cast<int>(query.keypoints.size()); ++queryIndex) {
        const cv::Point2f& point = query.keypoints[
            static_cast<std::size_t>(queryIndex)].pt;
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            point.x < 0.0f || point.y < 0.0f ||
            point.x >= mCamera.width || point.y >= mCamera.height) {
            continue;
        }
        const int centerColumn = std::min(
            gridColumns - 1,
            std::max(0, static_cast<int>(point.x / radius)));
        const int centerRow = std::min(
            gridRows - 1,
            std::max(0, static_cast<int>(point.y / radius)));
        int bestFeature = -1;
        int bestDistance = 257;
        int secondDistance = 257;
        const cv::Mat queryDescriptor = query.descriptors.row(queryIndex);
        for (int row = std::max(0, centerRow - 1);
             row <= std::min(gridRows - 1, centerRow + 1); ++row) {
            for (int column = std::max(0, centerColumn - 1);
                 column <= std::min(gridColumns - 1, centerColumn + 1);
                 ++column) {
                for (const int featureIndex :
                     grid[static_cast<std::size_t>(row * gridColumns + column)]) {
                    const cv::Point2f& projection = projections[
                        static_cast<std::size_t>(featureIndex)];
                    const float dx = point.x - projection.x;
                    const float dy = point.y - projection.y;
                    if (dx * dx + dy * dy > radiusSquared) continue;
                    const VisualFeature& feature = mFeatureMap.Features()[
                        static_cast<std::size_t>(featureIndex)];
                    int distance = 257;
                    if (!feature.descriptors.empty()) {
                        for (const cv::Mat& raw : feature.descriptors) {
                            const cv::Mat descriptor = raw.reshape(1, 1);
                            if (descriptor.type() == CV_8U &&
                                descriptor.cols == 32) {
                                distance = std::min(
                                    distance, static_cast<int>(cv::norm(
                                        queryDescriptor, descriptor,
                                        cv::NORM_HAMMING)));
                            }
                        }
                    } else if (!feature.descriptor.empty()) {
                        const cv::Mat descriptor =
                            feature.descriptor.reshape(1, 1);
                        if (descriptor.type() == CV_8U && descriptor.cols == 32) {
                            distance = static_cast<int>(cv::norm(
                                queryDescriptor, descriptor, cv::NORM_HAMMING));
                        }
                    }
                    if (distance < bestDistance) {
                        secondDistance = bestDistance;
                        bestDistance = distance;
                        bestFeature = featureIndex;
                    } else if (distance < secondDistance) {
                        secondDistance = distance;
                    }
                }
            }
        }
        if (bestFeature < 0 ||
            bestDistance > mConfig.projection_max_hamming_distance ||
            (secondDistance <= 256 &&
             bestDistance >= mConfig.projection_descriptor_ratio *
                                 secondDistance)) {
            continue;
        }
        matches.push_back(DescriptorMatch{
            queryIndex, bestFeature, static_cast<float>(bestDistance)});
    }

    std::sort(matches.begin(), matches.end(),
              [](const DescriptorMatch& left, const DescriptorMatch& right) {
                  return left.distance < right.distance;
              });
    std::unordered_set<int> usedFeatures;
    std::vector<DescriptorMatch> uniqueMatches;
    uniqueMatches.reserve(matches.size());
    for (const DescriptorMatch& match : matches) {
        if (usedFeatures.insert(match.train).second) {
            uniqueMatches.push_back(match);
        }
    }
    return uniqueMatches;
}

void VisualLocalizer::RecordAppendedLandmarkMatches(
    const std::vector<DescriptorMatch>& matches,
    VisualLocalizationResult* result) const {
    if (!result) return;
    result->appended_landmark_boundary_known =
        mAppendedLandmarkBoundaryKnown;
    result->indexed_feature_count = mAppendedLandmarkBoundaryKnown
        ? static_cast<int>(std::min<std::size_t>(
              mAppendedFeatureBoundary,
              static_cast<std::size_t>(std::numeric_limits<int>::max())))
        : -1;
    result->appended_landmark_matches = -1;
    result->appended_landmark_inliers = -1;
    result->reference_landmark_inliers = -1;
    result->appended_landmark_inlier_ratio = -1.0f;
    if (!mAppendedLandmarkBoundaryKnown) return;

    result->appended_landmark_matches = 0;
    result->appended_landmark_inliers = 0;
    for (const DescriptorMatch& match : matches) {
        if (match.train >= 0 &&
            static_cast<std::size_t>(match.train) >=
                mAppendedFeatureBoundary) {
            ++result->appended_landmark_matches;
        }
    }
}

void VisualLocalizer::RecordSparseMatchDiagnostics(
    const std::vector<DescriptorMatch>& matches,
    const std::vector<cv::KeyPoint>& keypoints,
    VisualLocalizationResult* result) const {
    if(!result || !mConfig.record_pnp_match_diagnostics) return;
    result->pnp_match_diagnostics.clear();
    for(const auto& match : matches) {
        if(match.train < 0 || match.train >= static_cast<int>(mFeatureMap.Size()) ||
           match.query < 0 || match.query >= static_cast<int>(keypoints.size())) continue;
        const auto& feature = mFeatureMap.Features()[match.train];
        const auto& point = keypoints[match.query].pt;
        if(!feature.position.allFinite() || !std::isfinite(point.x) || !std::isfinite(point.y)) continue;
        VisualPnPMatchDiagnostic diagnostic;
        diagnostic.feature_index = match.train;
        diagnostic.query_feature_index = match.query;
        diagnostic.appended = mAppendedLandmarkBoundaryKnown
            ? (static_cast<std::size_t>(match.train) >= mAppendedFeatureBoundary ? 1 : 0) : -1;
        diagnostic.used_for_pnp =
            (mConfig.allow_unindexed_features_for_pose && !mAppendedLandmarkBoundaryKnown) ||
            (mAppendedLandmarkBoundaryKnown &&
             (static_cast<std::size_t>(match.train) < mAppendedFeatureBoundary || feature.globally_verified));
        diagnostic.descriptor_distance = match.distance;
        diagnostic.u = point.x; diagnostic.v = point.y;
        result->pnp_match_diagnostics.push_back(diagnostic);
    }
}

bool VisualLocalizer::EstimatePose(
    const std::vector<DescriptorMatch>& matches,
    const std::vector<cv::KeyPoint>& keypoints,
    const cv::Mat& depthMeters,
    VisualLocalizationResult* result) const {
    MatchingStageTimer timer("pose_verification", static_cast<int>(keypoints.size()),
                             static_cast<int>(matches.size()));
    if (!result) return false;
    // EstimatePose can be retried with an exhaustive correspondence set. Do
    // not retain observations from the failed/proposal attempt when the
    // caller reuses the result object.
    result->map_observations.clear();
    if (matches.size() < 4) {
        result->rejection_reason = "too_few_geometry_matches";
        return false;
    }

    std::vector<cv::Point3f> objectPoints;
    std::vector<cv::Point2f> imagePoints;
    std::vector<int> geometryMapIndices;
    std::vector<int> geometryQueryIndices;
    std::vector<float> qualityWeights;
    std::vector<float> qualityThresholdWeights;
    std::vector<int> poseGeometryIndices;
    objectPoints.reserve(matches.size());
    imagePoints.reserve(matches.size());
    geometryMapIndices.reserve(matches.size());
    geometryQueryIndices.reserve(matches.size());
    qualityWeights.reserve(matches.size());
    qualityThresholdWeights.reserve(matches.size());
    float qualityWeightMin = std::numeric_limits<float>::infinity();
    float qualityWeightMax = 0.0f;
    double qualityWeightSum = 0.0;
    if (mConfig.record_pnp_match_diagnostics) {
        result->pnp_match_diagnostics.clear();
        result->pnp_match_diagnostics.reserve(matches.size());
    }
    for (const DescriptorMatch& match : matches) {
        if (match.train < 0 ||
            match.train >= static_cast<int>(mFeatureMap.Size()) ||
            match.query < 0 ||
            match.query >= static_cast<int>(keypoints.size())) {
            continue;
        }
        const Eigen::Vector3f& position =
            mFeatureMap.Features()[static_cast<std::size_t>(match.train)].position;
        const cv::Point2f imagePoint =
            keypoints[static_cast<std::size_t>(match.query)].pt;
        if (!position.allFinite() || !std::isfinite(imagePoint.x) ||
            !std::isfinite(imagePoint.y)) {
            continue;
        }
        objectPoints.emplace_back(position.x(), position.y(), position.z());
        imagePoints.push_back(imagePoint);
        geometryMapIndices.push_back(match.train);
        geometryQueryIndices.push_back(match.query);
        const VisualFeature& feature = mFeatureMap.Features()[
            static_cast<std::size_t>(match.train)];
        // Without a compatible keyframe sidecar there is no appended suffix
        // to quarantine.  Treat the loaded map as the trusted reference in
        // that case; otherwise archived-frame relocalization (and ordinary
        // standalone localization against a .vmap) would build zero PnP
        // correspondences even though every feature is valid.
        const bool usableForPose = (mConfig.allow_unindexed_features_for_pose &&
                                    !mAppendedLandmarkBoundaryKnown) ||
            (mAppendedLandmarkBoundaryKnown &&
            (static_cast<std::size_t>(match.train) <
                 mAppendedFeatureBoundary ||
             feature.globally_verified));
        if (usableForPose) {
            poseGeometryIndices.push_back(
                static_cast<int>(objectPoints.size() - 1));
        }
        float qualityWeight = 1.0f;
        float qualityThresholdWeight = 1.0f;
        if (mConfig.enable_quality_weighting) {
            const float reprojectionSigma = feature.successful_matches > 0
                ? std::sqrt(std::max(0.0f,
                    feature.reprojection_error_variance_px2))
                : 0.0f;
            const float positionSigma = feature.successful_matches > 0
                ? std::sqrt(std::max(0.0f,
                    feature.position_error_variance_m2))
                : 0.0f;
            const float reprojectionPenalty =
                std::max(0.0f, feature.mean_reprojection_error_px) +
                reprojectionSigma;
            const float positionPenalty =
                std::max(0.0f, feature.mean_position_error_m) + positionSigma;
            const float penalty =
                reprojectionPenalty / mConfig.quality_reprojection_scale_px +
                positionPenalty / mConfig.quality_position_scale_m;
            qualityWeight = 1.0f / (1.0f + std::max(0.0f, penalty));
            qualityWeight = std::max(mConfig.quality_weight_floor,
                                     std::min(mConfig.quality_weight_ceiling,
                                              qualityWeight));
            qualityThresholdWeight = qualityWeight;

            // A weakly triangulated point should contribute less to weighted
            // pose refinement, but it must not receive a wider RANSAC
            // reprojection gate. Keeping the gate tied to the established
            // appearance/track statistics prevents uncertain 3-D points from
            // turning descriptor outliers into PnP support.
            if (std::isfinite(feature.triangulation_position_sigma_m) &&
                feature.triangulation_position_sigma_m >= 0.0f) {
                const float geometryWeight = 1.0f /
                    (1.0f + feature.triangulation_position_sigma_m /
                               mConfig.quality_geometry_sigma_scale_m);
                qualityWeight = std::max(
                    mConfig.quality_weight_floor,
                    std::min(mConfig.quality_weight_ceiling,
                             qualityWeight * geometryWeight));
            }
            if (mAppendedLandmarkBoundaryKnown &&
                static_cast<std::size_t>(match.train) >= mAppendedFeatureBoundary) {
                const float maturity = std::min(1.0f, std::max(0.0f,
                    (static_cast<float>(feature.trusted_map_validation_count) - 2.0f) /
                    (mConfig.appended_full_weight_validation_count - 2.0f)));
                qualityWeight *= mConfig.appended_initial_pose_weight +
                    (1.0f - mConfig.appended_initial_pose_weight) * maturity;
            }
        }
        qualityWeights.push_back(qualityWeight);
        qualityThresholdWeights.push_back(qualityThresholdWeight);
        qualityWeightMin = std::min(qualityWeightMin, qualityWeight);
        qualityWeightMax = std::max(qualityWeightMax, qualityWeight);
        qualityWeightSum += qualityWeight;
        if (mConfig.record_pnp_match_diagnostics) {
            VisualPnPMatchDiagnostic diagnostic;
            diagnostic.query_feature_index = match.query;
            diagnostic.feature_index = match.train;
            diagnostic.appended = mAppendedLandmarkBoundaryKnown
                ? (static_cast<std::size_t>(match.train) >=
                           mAppendedFeatureBoundary
                       ? 1
                       : 0)
                : -1;
            diagnostic.used_for_pnp = usableForPose;
            diagnostic.descriptor_distance = match.distance;
            diagnostic.u = imagePoint.x;
            diagnostic.v = imagePoint.y;
            result->pnp_match_diagnostics.push_back(diagnostic);
        }
    }
    if (objectPoints.size() < 4) {
        result->rejection_reason = "too_few_finite_geometry_matches";
        return false;
    }
    result->quality_weighting_used =
        mConfig.enable_quality_weighting && !qualityWeights.empty();
    result->quality_weight_min = qualityWeightMin;
    result->quality_weight_max = qualityWeightMax;
    result->quality_weight_mean = static_cast<float>(
        qualityWeightSum / static_cast<double>(qualityWeights.size()));

    std::vector<cv::Point3f> poseObjectPoints;
    std::vector<cv::Point2f> poseImagePoints;
    std::vector<float> poseQualityWeights;
    std::vector<float> poseQualityThresholdWeights;
    std::vector<uint8_t> poseGeometryMask(objectPoints.size(), 0);
    poseObjectPoints.reserve(poseGeometryIndices.size());
    poseImagePoints.reserve(poseGeometryIndices.size());
    poseQualityWeights.reserve(poseGeometryIndices.size());
    poseQualityThresholdWeights.reserve(poseGeometryIndices.size());
    for (const int index : poseGeometryIndices) {
        if (index < 0 || index >= static_cast<int>(objectPoints.size())) {
            continue;
        }
        poseObjectPoints.push_back(objectPoints[static_cast<std::size_t>(index)]);
        poseImagePoints.push_back(imagePoints[static_cast<std::size_t>(index)]);
        poseQualityWeights.push_back(qualityWeights[static_cast<std::size_t>(index)]);
        poseQualityThresholdWeights.push_back(
            qualityThresholdWeights[static_cast<std::size_t>(index)]);
        poseGeometryMask[static_cast<std::size_t>(index)] = 1;
    }
    if (poseObjectPoints.size() < 4) {
        result->rejection_reason = "too_few_trusted_geometry_matches";
        return false;
    }

    cv::Mat rvec, tvec;
    std::vector<int> inlierIndices;
    const auto RunPnP = [&](int method) {
        rvec.release();
        tvec.release();
        inlierIndices.clear();
        try {
            return cv::solvePnPRansac(
                poseObjectPoints, poseImagePoints, mCameraMatrix, mDistortion,
                rvec, tvec, false, mConfig.ransac_iterations,
                mConfig.ransac_reprojection_error, mConfig.ransac_confidence,
                inlierIndices, method);
        } catch (const cv::Exception&) {
            return false;
        }
    };

    bool solved = RunPnP(cv::SOLVEPNP_EPNP);
    if ((!solved || inlierIndices.size() < 4) && poseObjectPoints.size() >= 4) {
        solved = RunPnP(cv::SOLVEPNP_ITERATIVE);
    }

    if (solved) {
        if (rvec.type() != CV_64F) rvec.convertTo(rvec, CV_64F);
        if (tvec.type() != CV_64F) tvec.convertTo(tvec, CV_64F);
    }

    std::vector<int> validInliers;
    validInliers.reserve(inlierIndices.size());
    for (const int index : inlierIndices) {
        if (index >= 0 && index < static_cast<int>(poseObjectPoints.size())) {
            validInliers.push_back(index);
        }
    }
    if (!solved || validInliers.size() < 4 || !FiniteMatrix(rvec) ||
        !FiniteMatrix(tvec)) {
        result->rejection_reason = "pnp_failed";
        return false;
    }

    // OpenCV's RANSAC uses one global pixel threshold. Re-score its consensus
    // with the persistent landmark quality: stable points get a tighter
    // threshold while uncertain points cannot dominate the pose. With the
    // default map statistics all weights are one, preserving the old result.
    if (mConfig.enable_quality_weighting) {
        std::vector<cv::Point2f> initialProjection;
        try {
            cv::projectPoints(poseObjectPoints, rvec, tvec, mCameraMatrix,
                              mDistortion, initialProjection);
        } catch (const cv::Exception&) {
            initialProjection.clear();
        }
        if (initialProjection.size() == poseObjectPoints.size()) {
            std::vector<int> qualityInliers;
            qualityInliers.reserve(validInliers.size());
            for (const int index : validInliers) {
                const cv::Point2f& observed =
                    poseImagePoints[static_cast<std::size_t>(index)];
                const cv::Point2f& prediction =
                    initialProjection[static_cast<std::size_t>(index)];
                const float error = std::hypot(
                    observed.x - prediction.x, observed.y - prediction.y);
                const float weight = poseQualityThresholdWeights[
                    static_cast<std::size_t>(index)];
                const float threshold = mConfig.ransac_reprojection_error /
                    std::sqrt(std::max(1.0f, weight));
                if (std::isfinite(error) && error <= threshold) {
                    qualityInliers.push_back(index);
                }
            }
            if (qualityInliers.size() >= 4) validInliers.swap(qualityInliers);
        }
    }

    // Refine only with the RANSAC inliers.  This is a local least-squares pose
    // refinement; it does not alter the descriptor correspondences.
    const auto poseWeightBounds = std::minmax_element(
        poseQualityWeights.begin(), poseQualityWeights.end());
    const bool nonuniformPoseWeights = poseWeightBounds.first !=
        poseQualityWeights.end() &&
        *poseWeightBounds.second - *poseWeightBounds.first > 1e-5f;
    if (validInliers.size() >= 6 && !nonuniformPoseWeights) {
        std::vector<cv::Point3f> inlierObjectPoints;
        std::vector<cv::Point2f> inlierImagePoints;
        inlierObjectPoints.reserve(validInliers.size());
        inlierImagePoints.reserve(validInliers.size());
        for (const int index : validInliers) {
            inlierObjectPoints.push_back(
                poseObjectPoints[static_cast<std::size_t>(index)]);
            inlierImagePoints.push_back(
                poseImagePoints[static_cast<std::size_t>(index)]);
        }
        try {
            cv::Mat refinedRvec = rvec.clone();
            cv::Mat refinedTvec = tvec.clone();
            const bool refined = cv::solvePnP(
                inlierObjectPoints, inlierImagePoints, mCameraMatrix,
                mDistortion, refinedRvec, refinedTvec, true,
                cv::SOLVEPNP_ITERATIVE);
            if (refined && FiniteMatrix(refinedRvec) &&
                FiniteMatrix(refinedTvec)) {
                rvec = refinedRvec;
                tvec = refinedTvec;
            }
        } catch (const cv::Exception&) {
            // Keep the RANSAC estimate if refinement is unavailable or
            // degenerate for this particular point configuration.
        }
    }

    // Weighted Gauss-Newton refinement. OpenCV does not expose per-point
    // weights in solvePnP, so the quality-aware normal equations are applied
    // after its RANSAC initialization. This also gives the same Jacobian used
    // below for the pose covariance estimate.
    auto BuildWeightedSystem = [&](const cv::Mat& currentRvec,
                                   const cv::Mat& currentTvec,
                                   const std::vector<int>& indices,
                                   bool cameraTangent,
                                   Eigen::Matrix<double, 6, 6>* normal,
                                   Eigen::Matrix<double, 6, 1>* gradient,
                                   double* weightedSquaredError) {
        if (!normal || !gradient || !weightedSquaredError) return false;
        normal->setZero();
        gradient->setZero();
        *weightedSquaredError = 0.0;
        std::vector<cv::Point2f> predictions;
        cv::Mat jacobian;
        try {
            cv::projectPoints(poseObjectPoints, currentRvec, currentTvec,
                              mCameraMatrix, mDistortion, predictions,
                              jacobian);
        } catch (const cv::Exception&) {
            return false;
        }
        if (predictions.size() != poseObjectPoints.size() || jacobian.empty()) {
            return false;
        }
        cv::Mat jacobian64;
        jacobian.convertTo(jacobian64, CV_64F);
        Eigen::Matrix3d cameraRotation;
        Eigen::Vector3d cameraTranslation;
        if (cameraTangent) {
            cv::Mat rotation;
            cv::Rodrigues(currentRvec, rotation);
            for (int row = 0; row < 3; ++row) {
                cameraTranslation(row) = currentTvec.at<double>(row);
                for (int column = 0; column < 3; ++column) {
                    cameraRotation(row, column) =
                        rotation.at<double>(row, column);
                }
            }
        }
        for (const int index : indices) {
            if (index < 0 || index >= static_cast<int>(predictions.size())) {
                continue;
            }
            const cv::Point2f& prediction =
                predictions[static_cast<std::size_t>(index)];
            const cv::Point2f& observed =
                poseImagePoints[static_cast<std::size_t>(index)];
            const double rx = static_cast<double>(observed.x - prediction.x);
            const double ry = static_cast<double>(observed.y - prediction.y);
            if (!std::isfinite(rx) || !std::isfinite(ry)) return false;
            const double quality = static_cast<double>(
                std::max(0.01f, poseQualityWeights[
                    static_cast<std::size_t>(index)]));
            const double residualNorm = std::hypot(rx, ry);
            const double delta = mConfig.refinement_huber_delta_px;
            const double robust = residualNorm <= delta ? 1.0 : delta / residualNorm;
            const double weight = quality * robust;
            Eigen::Matrix<double, 2, 6> jac;
            for (int row = 0; row < 2; ++row) {
                // OpenCV stores [rvec, tvec, intrinsics, distortion].
                for (int column = 0; column < 3; ++column) {
                    jac(row, column) = jacobian64.at<double>(2 * index + row,
                                                              3 + column);
                    jac(row, 3 + column) = jacobian64.at<double>(
                        2 * index + row, column);
                }
            }
            if (cameraTangent) {
                // For T' = exp([rotation, translation]) T, the projection
                // Jacobian is Dproject(Pc) [-hat(Pc), I]. OpenCV's tvec
                // columns already include the distortion derivatives.
                const cv::Point3f& point = poseObjectPoints[index];
                const Eigen::Vector3d cameraPoint = cameraRotation *
                    Eigen::Vector3d(point.x, point.y, point.z) +
                    cameraTranslation;
                const Eigen::Matrix<double, 2, 3> projection =
                    jac.leftCols<3>();
                jac.leftCols<3>() =
                    -projection * Sophus::SO3d::hat(cameraPoint);
                jac.rightCols<3>() = projection;
            }
            if (!jac.allFinite()) return false;
            const Eigen::Vector2d residual(rx, ry);
            *normal += weight * jac.transpose() * jac;
            *gradient += weight * jac.transpose() * residual;
            *weightedSquaredError += quality * (residualNorm <= delta
                ? residual.squaredNorm() : 2.0 * delta * residualNorm - delta * delta);
        }
        return normal->allFinite() && gradient->allFinite() &&
               std::isfinite(*weightedSquaredError);
    };

    const auto ClassifyPoseInliers = [&]() {
        std::vector<cv::Point2f> predictions;
        cv::Mat R;
        std::vector<int> indices;
        try {
            cv::projectPoints(poseObjectPoints, rvec, tvec, mCameraMatrix,
                              mDistortion, predictions);
            cv::Rodrigues(rvec, R);
        } catch (const cv::Exception&) { return indices; }
        for (std::size_t index = 0; index < predictions.size(); ++index) {
            const auto& p = poseObjectPoints[index];
            const double z = R.at<double>(2, 0) * p.x + R.at<double>(2, 1) * p.y +
                R.at<double>(2, 2) * p.z + tvec.at<double>(2);
            const double residual = cv::norm(poseImagePoints[index] - predictions[index]);
            const float threshold = mConfig.ransac_reprojection_error /
                std::sqrt(std::max(1.0f, poseQualityThresholdWeights[index]));
            if (z > 0.0 && std::isfinite(residual) && residual <= threshold)
                indices.push_back(static_cast<int>(index));
        }
        return indices;
    };
    // Refit after each physical reclassification. Low information weights
    // never widen the pixel gate, and every accepted step decreases Huber loss.
    const auto RefineActiveSet = [&]() {
        for (int iteration = 0;
             iteration < mConfig.weighted_refinement_iterations;
             ++iteration) {
            Eigen::Matrix<double, 6, 6> normal;
            Eigen::Matrix<double, 6, 1> gradient;
            double weightedSquaredError = 0.0;
            if (!BuildWeightedSystem(rvec, tvec, validInliers, false,
                    &normal, &gradient, &weightedSquaredError)) {
                break;
            }
            const double damping = std::max(1e-9, normal.trace() * 1e-9);
            normal.diagonal().array() += damping;
            const Eigen::Matrix<double, 6, 1> update = normal.ldlt().solve(gradient);
            if (!update.allFinite()) break;
            bool acceptedStep = false;
            for (double step = 1.0; step >= 1.0 / 64.0; step *= 0.5) {
                cv::Mat trialR = rvec.clone(), trialT = tvec.clone();
                for (int component = 0; component < 3; ++component) {
                    trialT.at<double>(component, 0) += step * update(component);
                    trialR.at<double>(component, 0) += step * update(3 + component);
                }
                Eigen::Matrix<double, 6, 6> trialNormal;
                Eigen::Matrix<double, 6, 1> trialGradient;
                double trialError = 0.0;
                if (BuildWeightedSystem(trialR, trialT, validInliers, false,
                        &trialNormal, &trialGradient, &trialError) &&
                    trialError <= weightedSquaredError) {
                    rvec = trialR;
                    tvec = trialT;
                    acceptedStep = true;
                    break;
                }
            }
            if (!acceptedStep) break;
            ++result->weighted_refinement_iterations;
            if (update.norm() < 1e-8) break;
        }
    };
    bool consistentFinalSet = false;
    for (int pass = 0; pass < 6; ++pass) {
        RefineActiveSet();
        const auto classified = ClassifyPoseInliers();
        if (classified == validInliers) {
            consistentFinalSet = true;
            break;
        }
        validInliers = classified;
        if (validInliers.size() < 4) {
            result->rejection_reason = "too_few_final_geometry_inliers";
            return false;
        }
    }
    if (!consistentFinalSet) {
        result->rejection_reason = "unstable_final_geometry_inliers";
        return false;
    }
    std::vector<uint8_t> finalGeometryMask(objectPoints.size(), 0);
    for (const int index : validInliers)
        finalGeometryMask[poseGeometryIndices[static_cast<std::size_t>(index)]] = 1;

    // Invert in the camera's left tangent: unlike additive Rodrigues/tvec
    // parameters it describes physical rotation and camera-centre motion,
    // independently of the arbitrary world origin. The prior edge uses the
    // right tangent log(T_prior^-1 T_current), so transport both matrices.
    {
        Eigen::Matrix<double, 6, 6> normal;
        Eigen::Matrix<double, 6, 1> gradient;
        double weightedSquaredError = 0.0;
        if (BuildWeightedSystem(rvec, tvec, validInliers, true, &normal, &gradient,
                                &weightedSquaredError)) {
            const double dof = std::max(
                1.0, 2.0 * static_cast<double>(validInliers.size()) - 6.0);
            const double residualVariance = std::max(
                static_cast<double>(mConfig.covariance_pixel_sigma_px *
                                    mConfig.covariance_pixel_sigma_px),
                weightedSquaredError / dof);
            normal = 0.5 * (normal + normal.transpose()).eval();
            normal.diagonal().array() += 1e-9;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(
                normal);
            if (solver.info() == Eigen::Success &&
                solver.eigenvalues().minCoeff() > 1e-12) {
                const Eigen::Matrix<double, 6, 6> inverse =
                    solver.eigenvectors() *
                    solver.eigenvalues().cwiseInverse().asDiagonal() *
                    solver.eigenvectors().transpose();
                const Eigen::Matrix<double, 6, 6> covariance =
                    residualVariance * inverse;
                if (covariance.allFinite()) {
                    cv::Mat rotation;
                    cv::Rodrigues(rvec, rotation);
                    Eigen::Matrix3d R;
                    Eigen::Vector3d t;
                    for (int row = 0; row < 3; ++row) {
                        t(row) = tvec.at<double>(row);
                        for (int column = 0; column < 3; ++column) {
                            R(row, column) = rotation.at<double>(row, column);
                        }
                    }
                    // Ad_T for [rotation, translation], not Sophus's order.
                    Eigen::Matrix<double, 6, 6> rightToCamera =
                        Eigen::Matrix<double, 6, 6>::Zero();
                    rightToCamera.topLeftCorner<3, 3>() = R;
                    rightToCamera.bottomRightCorner<3, 3>() = R;
                    rightToCamera.bottomLeftCorner<3, 3>() =
                        Sophus::SO3d::hat(t) * R;
                    Eigen::Matrix<double, 6, 6> cameraToRight =
                        Eigen::Matrix<double, 6, 6>::Zero();
                    cameraToRight.topLeftCorner<3, 3>() = R.transpose();
                    cameraToRight.bottomRightCorner<3, 3>() = R.transpose();
                    cameraToRight.bottomLeftCorner<3, 3>() =
                        -R.transpose() * Sophus::SO3d::hat(t);
                    result->pose_covariance =
                        cameraToRight * covariance * cameraToRight.transpose();
                    result->pose_information = rightToCamera.transpose() *
                        normal * rightToCamera / residualVariance;
                    result->pose_covariance = 0.5 *
                        (result->pose_covariance +
                         result->pose_covariance.transpose()).eval();
                    result->pose_information = 0.5 *
                        (result->pose_information +
                         result->pose_information.transpose()).eval();
                    // d(camera centre) = -R^T d(left translation); its
                    // variance trace is invariant to rotation and origin.
                    const double translationVariance = std::max(
                        0.0, covariance.bottomRightCorner<3, 3>().trace() / 3.0);
                    const double rotationVariance = std::max(
                        0.0, covariance.topLeftCorner<3, 3>().trace() / 3.0);
                    result->pose_translation_sigma_m = static_cast<float>(
                        std::sqrt(translationVariance));
                    result->pose_rotation_sigma_rad = static_cast<float>(
                        std::sqrt(rotationVariance));
                    result->pose_information_valid =
                        result->pose_information.allFinite() &&
                        result->pose_covariance.allFinite() &&
                        std::isfinite(result->pose_translation_sigma_m) &&
                        std::isfinite(result->pose_rotation_sigma_rad) &&
                        result->pose_translation_sigma_m > 0.0f &&
                        result->pose_rotation_sigma_rad > 0.0f;
                }
            }
        }
    }

    cv::Mat rotation;
    try {
        cv::Rodrigues(rvec, rotation);
    } catch (const cv::Exception&) {
        result->rejection_reason = "invalid_rotation";
        return false;
    }
    if (!FiniteMatrix(rotation) || rotation.rows != 3 || rotation.cols != 3) {
        result->rejection_reason = "invalid_rotation";
        return false;
    }

    std::vector<cv::Point2f> projected;
    try {
        cv::projectPoints(objectPoints, rvec, tvec, mCameraMatrix,
                          mDistortion, projected);
    } catch (const cv::Exception&) {
        result->rejection_reason = "projection_failed";
        return false;
    }
    if (projected.size() != objectPoints.size()) {
        result->rejection_reason = "projection_size_mismatch";
        return false;
    }

    cv::Mat rotationFloat;
    cv::Mat translationFloat;
    rotation.convertTo(rotationFloat, CV_32F);
    tvec.convertTo(translationFloat, CV_32F);
    if (rotationFloat.rows != 3 || rotationFloat.cols != 3 ||
        translationFloat.total() != 3 || !FiniteMatrix(rotationFloat) ||
        !FiniteMatrix(translationFloat)) {
        result->rejection_reason = "nonfinite_pose";
        return false;
    }
    Eigen::Matrix3f eigenRotation;
    Eigen::Vector3f eigenTranslation;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            eigenRotation(row, column) = rotationFloat.at<float>(row, column);
        }
        eigenTranslation(row) = translationFloat.at<float>(row, 0);
    }
    if (!eigenRotation.allFinite() || !eigenTranslation.allFinite() ||
        !std::isfinite(eigenRotation.determinant()) ||
        std::abs(eigenRotation.determinant() - 1.0f) > 0.05f) {
        result->rejection_reason = "nonfinite_pose";
        return false;
    }

    double squaredError = 0.0;
    float minX = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    std::set<int> occupiedCells;
    const float imageWidth = std::max(1, mCamera.width);
    const float imageHeight = std::max(1, mCamera.height);
    int positiveDepth = 0;
    std::vector<int> poseConsistentMatches;
    std::vector<int> metricInliers;
    poseConsistentMatches.reserve(objectPoints.size());
    metricInliers.reserve(poseGeometryIndices.size());
    if (mConfig.record_pnp_match_diagnostics) {
        for (std::size_t index = 0; index < projected.size(); ++index) {
            const cv::Point2f& observed = imagePoints[index];
            const cv::Point2f& prediction = projected[index];
            if (!std::isfinite(prediction.x) ||
                !std::isfinite(prediction.y)) {
                continue;
            }
            const double dx = static_cast<double>(observed.x) -
                              static_cast<double>(prediction.x);
            const double dy = static_cast<double>(observed.y) -
                              static_cast<double>(prediction.y);
            const double error = std::hypot(dx, dy);
            if (std::isfinite(error) &&
                error <= static_cast<double>(
                             std::numeric_limits<float>::max())) {
                result->pnp_match_diagnostics[index].reprojection_error_px =
                    static_cast<float>(error);
            }
        }
    }
    for (std::size_t rawIndex = 0; rawIndex < objectPoints.size(); ++rawIndex) {
        const int index = static_cast<int>(rawIndex);
        const cv::Point2f& observed = imagePoints[rawIndex];
        const cv::Point2f& prediction = projected[rawIndex];
        if (!std::isfinite(prediction.x) || !std::isfinite(prediction.y)) continue;
        const float dx = observed.x - prediction.x;
        const float dy = observed.y - prediction.y;
        const float weight = qualityThresholdWeights[rawIndex];
        const float threshold = mConfig.ransac_reprojection_error /
            std::sqrt(std::max(1.0f, weight));
        if (!std::isfinite(dx) || !std::isfinite(dy) ||
            std::hypot(dx, dy) > threshold) {
            continue;
        }
        if (poseGeometryMask[rawIndex] && !finalGeometryMask[rawIndex]) continue;
        poseConsistentMatches.push_back(index);
        if (!finalGeometryMask[rawIndex]) continue;
        metricInliers.push_back(index);
        squaredError += dx * dx + dy * dy;
        minX = std::min(minX, observed.x);
        maxX = std::max(maxX, observed.x);
        minY = std::min(minY, observed.y);
        maxY = std::max(maxY, observed.y);

        const int cellX = std::max(0, std::min(3,
            static_cast<int>(std::floor(4.0f * observed.x / imageWidth))));
        const int cellY = std::max(0, std::min(2,
            static_cast<int>(std::floor(3.0f * observed.y / imageHeight))));
        occupiedCells.insert(cellY * 4 + cellX);

        const cv::Point3f& objectPoint =
            objectPoints[static_cast<std::size_t>(index)];
        const Eigen::Vector3f cameraPoint =
            eigenRotation * Eigen::Vector3f(
                objectPoint.x, objectPoint.y, objectPoint.z) +
            eigenTranslation;
        if (cameraPoint.allFinite() && cameraPoint.z() > 0.0f) {
            ++positiveDepth;
        }
    }

    if (metricInliers.size() < 4) {
        result->rejection_reason = "invalid_reprojection_metrics";
        return false;
    }

    // Export exactly the correspondences that survived the final geometric
    // re-scoring.  The downstream optimizer consumes these fixed 3-D points
    // as ordinary unary reprojection observations; it must not consume the
    // independent PnP pose as a second pose estimate.  Keep this list tied to
    // the local geometry arrays because descriptor matching may have skipped
    // invalid map records before reaching this point.
    // PnP uses distorted image pixels, while ORB-SLAM's Pinhole edges use
    // ideal pixels. Convert the geometry array once, preserving its indices
    // so skipped query features cannot shift the exported associations.
    std::vector<cv::Point2f> optimizerPixels = imagePoints;
    if (!mDistortion.empty()) {
        try {
            cv::undistortPoints(imagePoints, optimizerPixels, mCameraMatrix,
                                mDistortion, cv::noArray(), mCameraMatrix);
        } catch (const cv::Exception&) {
            optimizerPixels.clear();
        }
    }
    result->map_observations.reserve(metricInliers.size());
    for (const int index : metricInliers) {
        if (index < 0 ||
            index >= static_cast<int>(objectPoints.size()) ||
            !poseGeometryMask[static_cast<std::size_t>(index)] ||
            index >= static_cast<int>(optimizerPixels.size()) ||
            index >= static_cast<int>(qualityWeights.size()) ||
            index >= static_cast<int>(geometryMapIndices.size()) ||
            index >= static_cast<int>(geometryQueryIndices.size())) {
            continue;
        }
        const cv::Point3f& point = objectPoints[static_cast<std::size_t>(index)];
        const cv::Point2f& pixel = optimizerPixels[static_cast<std::size_t>(index)];
        const float weight = qualityWeights[static_cast<std::size_t>(index)];
        GlobalMapObservation observation;
        observation.world_point = Eigen::Vector3f(point.x, point.y, point.z);
        observation.pixel = Eigen::Vector2f(pixel.x, pixel.y);
        observation.query_feature_index =
            geometryQueryIndices[static_cast<std::size_t>(index)];
        // Preserve the stable index in the persistent feature map.  The
        // query feature index belongs to this image only; feature_index is
        // what lets Tracking reuse one fixed Atlas MapPoint on later frames.
        observation.feature_index =
            geometryMapIndices[static_cast<std::size_t>(index)];
        const float positionSigma = mFeatureMap.Features()[static_cast<std::size_t>(
            observation.feature_index)].triangulation_position_sigma_m;
        if(std::isfinite(positionSigma) && positionSigma >= 0)
            observation.position_sigma_m = positionSigma;
        const int queryOctave = keypoints[static_cast<std::size_t>(
            observation.query_feature_index)].octave;
        if (queryOctave >= 0 && queryOctave < mConfig.orb_levels) {
            observation.octave = queryOctave;
        }
        const float pyramidSigma = mConfig.covariance_pixel_sigma_px *
            std::pow(mConfig.orb_scale_factor,
                     static_cast<float>(std::max(0, observation.octave)));
        observation.information_weight = std::max(0.01f, weight) /
            std::max(0.0025f, pyramidSigma * pyramidSigma);
        observation.camera_index = 0;
        if (observation.IsFinite()) {
            result->map_observations.push_back(observation);
        }
    }
    if (mConfig.record_pnp_match_diagnostics) {
        for (const int index : poseConsistentMatches) {
            if (index >= 0 &&
                index < static_cast<int>(
                    result->pnp_match_diagnostics.size())) {
                result->pnp_match_diagnostics[static_cast<std::size_t>(index)]
                    .inlier = true;
            }
        }
    }
    result->solved = true;
    result->inliers = static_cast<int>(metricInliers.size());
    result->inlier_ratio = poseGeometryIndices.empty()
        ? 0.0f : static_cast<float>(result->inliers) /
                  static_cast<float>(poseGeometryIndices.size());
    result->reprojection_rmse = metricInliers.empty()
        ? std::numeric_limits<float>::infinity()
        : static_cast<float>(std::sqrt(
              squaredError / static_cast<double>(metricInliers.size())));
    result->spatial_coverage =
        std::max(0.0f, std::min(1.0f,
            ((maxX - minX) * (maxY - minY)) /
            (imageWidth * imageHeight)));
    result->image_grid_cells = static_cast<int>(occupiedCells.size());
    result->positive_depth_inliers = positiveDepth;
    result->positive_depth_ratio = metricInliers.empty()
        ? 0.0f : static_cast<float>(positiveDepth) /
                  static_cast<float>(metricInliers.size());
    double weightedInlierScore = 0.0;
    for (const int index : metricInliers) {
        if (index >= 0 && index < static_cast<int>(qualityWeights.size())) {
            weightedInlierScore += qualityWeights[static_cast<std::size_t>(index)];
        }
    }
    result->weighted_inlier_score = static_cast<float>(weightedInlierScore);
    if (mAppendedLandmarkBoundaryKnown) {
        result->appended_landmark_inliers = 0;
        result->verified_appended_landmark_inliers = 0;
        result->reference_landmark_inliers = 0;
        for (const int index : poseConsistentMatches) {
            if (index >= 0 &&
                index < static_cast<int>(geometryMapIndices.size()) &&
                geometryMapIndices[static_cast<std::size_t>(index)] >= 0 &&
                static_cast<std::size_t>(
                    geometryMapIndices[static_cast<std::size_t>(index)]) >=
                    mAppendedFeatureBoundary) {
                ++result->appended_landmark_inliers;
                const std::size_t featureIndex = static_cast<std::size_t>(
                    geometryMapIndices[static_cast<std::size_t>(index)]);
                if (finalGeometryMask[static_cast<std::size_t>(index)] &&
                    featureIndex < mFeatureMap.Features().size() &&
                    mFeatureMap.Features()[featureIndex].globally_verified) {
                    ++result->verified_appended_landmark_inliers;
                }
            }
        }
        for (const int index : metricInliers) {
            if (index >= 0 &&
                index < static_cast<int>(geometryMapIndices.size()) &&
                geometryMapIndices[static_cast<std::size_t>(index)] >= 0 &&
                static_cast<std::size_t>(geometryMapIndices[
                    static_cast<std::size_t>(index)]) <
                    mAppendedFeatureBoundary) {
                ++result->reference_landmark_inliers;
            }
        }
        result->trusted_map_inliers = result->reference_landmark_inliers +
            result->verified_appended_landmark_inliers;
        result->globally_trusted_pose =
            result->trusted_map_inliers >=
                mConfig.minimum_trusted_map_inliers;
        result->appended_landmark_inlier_ratio =
            result->appended_landmark_matches > 0
            ? static_cast<float>(result->appended_landmark_inliers) /
                  static_cast<float>(result->appended_landmark_matches)
            : 0.0f;
    }

    if (!depthMeters.empty() && depthMeters.type() == CV_32F &&
        depthMeters.cols == mCamera.width && depthMeters.rows == mCamera.height) {
        double depthSquaredError = 0.0;
        for (const int index : metricInliers) {
            const cv::Point2f& imagePoint = imagePoints[static_cast<std::size_t>(index)];
            const int x = static_cast<int>(std::lround(imagePoint.x));
            const int y = static_cast<int>(std::lround(imagePoint.y));
            if (x < 0 || x >= depthMeters.cols || y < 0 || y >= depthMeters.rows) continue;

            const float measured = depthMeters.at<float>(y, x);
            if (!std::isfinite(measured) || measured <= 0.0f) continue;
            const cv::Point3f& objectPoint =
                objectPoints[static_cast<std::size_t>(index)];
            const Eigen::Vector3f cameraPoint =
                eigenRotation * Eigen::Vector3f(
                    objectPoint.x, objectPoint.y, objectPoint.z) +
                eigenTranslation;
            const float predicted = cameraPoint.z();
            if (!std::isfinite(predicted) || predicted <= 0.0f) continue;
            const float error = std::abs(predicted - measured);
            depthSquaredError += error * error;
            ++result->depth_samples;
            const float tolerance = std::max(
                mConfig.depth_absolute_tolerance_m,
                mConfig.depth_relative_tolerance * measured);
            if (error <= tolerance) ++result->depth_inliers;
        }
        if (result->depth_samples > 0) {
            result->depth_inlier_ratio = static_cast<float>(result->depth_inliers) /
                static_cast<float>(result->depth_samples);
            result->depth_rmse_m = std::sqrt(
                depthSquaredError / static_cast<float>(result->depth_samples));
        }
    }

    std::vector<std::string> rejectionReasons;
    const bool projectionRecovery = result->projection_tracking_attempted;
    const int minimumInliers = projectionRecovery
        ? mConfig.projection_minimum_inliers : mConfig.minimum_inliers;
    const float minimumInlierRatio = projectionRecovery
        ? mConfig.projection_minimum_inlier_ratio
        : mConfig.minimum_inlier_ratio;
    if (result->inliers < minimumInliers) {
        rejectionReasons.push_back("too_few_inliers");
    }
    if (result->inlier_ratio < minimumInlierRatio) {
        rejectionReasons.push_back("low_inlier_ratio");
    }
    if (!std::isfinite(result->reprojection_rmse) ||
        result->reprojection_rmse > mConfig.maximum_reprojection_rmse) {
        rejectionReasons.push_back("high_reprojection_error");
    }
    if (result->spatial_coverage < mConfig.minimum_spatial_coverage) {
        rejectionReasons.push_back("poor_spatial_distribution");
    }
    if (result->image_grid_cells < mConfig.minimum_image_grid_cells)
        rejectionReasons.push_back("poor_grid_distribution");
    if (mConfig.enforce_global_prior_quality) {
        std::string finalReason;
        if (!GlobalPriorPassesQualityPolicy(*result, mConfig, &finalReason))
            rejectionReasons.push_back(finalReason);
    }
    if (result->positive_depth_ratio < mConfig.minimum_positive_depth_ratio) {
        rejectionReasons.push_back("negative_depth");
    }
    if (mConfig.enable_depth_gate &&
        result->depth_samples >= mConfig.minimum_depth_samples &&
        result->depth_inlier_ratio < mConfig.minimum_depth_inlier_ratio) {
        rejectionReasons.push_back("depth_inconsistency");
    }

    result->T_camera_map = Sophus::SE3f(eigenRotation, eigenTranslation);
    result->accepted = rejectionReasons.empty();
    // `accepted` describes a geometrically sound PnP hypothesis. A separate
    // support bit decides whether its map frame is trustworthy enough to
    // steer SLAM, the global bridge, or persistent map updates.
    result->rejection_reason = JoinReasons(rejectionReasons);
    return true;
}

VisualLocalizationResult VisualLocalizer::Localize(
    const cv::Mat& gray,
    const cv::Mat& depthMeters) const {
    VisualLocalizationResult result;
    RecordAppendedLandmarkMatches({}, &result);
    if (!IsCameraUsable()) {
        result.rejection_reason = "invalid_camera";
        return result;
    }
    if (gray.empty() || gray.type() != CV_8UC1 ||
        gray.cols != mCamera.width || gray.rows != mCamera.height) {
        result.rejection_reason = "invalid_image_resolution_or_type";
        return result;
    }
    if (!depthMeters.empty() &&
        (depthMeters.type() != CV_32F ||
         depthMeters.cols != mCamera.width || depthMeters.rows != mCamera.height)) {
        result.rejection_reason = "invalid_depth_resolution_or_type";
        return result;
    }
    if (mFeatureMap.Empty() || mMapDescriptors.empty() || !mExtractor) {
        result.rejection_reason = "empty_feature_map";
        return result;
    }

    VisualQueryFeatures query;
    std::string extractionError;
    if (!ExtractQueryFeatures(gray, &query, &extractionError)) {
        result.feature_count = static_cast<int>(query.keypoints.size());
        result.rejection_reason = extractionError.empty()
            ? "no_query_features" : extractionError;
        return result;
    }
    return LocalizePrepared(query, depthMeters);
}

bool VisualLocalizer::ExtractQueryFeatures(
    const cv::Mat& gray,
    VisualQueryFeatures* output,
    std::string* error) const {
    if (error) error->clear();
    if (!output) {
        if (error) *error = "null_query_output";
        return false;
    }
    *output = VisualQueryFeatures();
    if (!IsCameraUsable()) {
        if (error) *error = "invalid_camera";
        return false;
    }
    if (gray.empty() || gray.type() != CV_8UC1 ||
        gray.cols != mCamera.width || gray.rows != mCamera.height) {
        if (error) *error = "invalid_image_resolution_or_type";
        return false;
    }
    if (!mExtractor) {
        if (error) *error = "empty_feature_map";
        return false;
    }

    output->image_width = gray.cols;
    output->image_height = gray.rows;
    std::vector<int> lappingArea = {0, 0};
    (*mExtractor)(gray, cv::Mat(), output->keypoints, output->descriptors,
                  lappingArea);
    if (output->descriptors.empty()) {
        if (error) *error = "no_query_features";
        return false;
    }
    return true;
}

VisualLocalizationResult VisualLocalizer::LocalizePrepared(
    const VisualQueryFeatures& query,
    const cv::Mat& depthMeters) const {
    return LocalizePrepared(query, depthMeters, true);
}

VisualLocalizationResult VisualLocalizer::LocalizePrepared(
    const VisualQueryFeatures& query, const cv::Mat& depthMeters,
    bool allowExhaustiveFallback) const {
    MatchingStageTimer timer("localize_prepared", query.descriptors.rows, mMapDescriptors.rows);
    VisualLocalizationResult result;
    RecordAppendedLandmarkMatches({}, &result);
    result.feature_count = static_cast<int>(query.keypoints.size());
    if (!IsCameraUsable()) {
        result.rejection_reason = "invalid_camera";
        return result;
    }
    if (query.image_width != mCamera.width ||
        query.image_height != mCamera.height) {
        result.rejection_reason = "invalid_image_resolution_or_type";
        return result;
    }
    if (!depthMeters.empty() &&
        (depthMeters.type() != CV_32F ||
         depthMeters.cols != mCamera.width ||
         depthMeters.rows != mCamera.height)) {
        result.rejection_reason = "invalid_depth_resolution_or_type";
        return result;
    }
    if (mFeatureMap.Empty() || mMapDescriptors.empty()) {
        result.rejection_reason = "empty_feature_map";
        return result;
    }
    if (query.descriptors.empty()) {
        result.rejection_reason = query.keypoints.empty()
            ? "no_query_features" : "invalid_query_features";
        return result;
    }
    if (query.descriptors.type() != CV_8U ||
        query.descriptors.cols != 32 ||
        query.descriptors.rows != static_cast<int>(query.keypoints.size())) {
        result.rejection_reason = "invalid_query_features";
        return result;
    }

    const std::vector<cv::KeyPoint>& keypoints = query.keypoints;
    const cv::Mat& descriptors = query.descriptors;

    std::vector<int> retrievalCandidates;
    std::vector<VisualKeyframeCandidateSet> keyframeCandidateSets;
    const bool persistentKeyframeRetrieval =
        mKeyframeIndex && mConfig.retrieval.use_persistent_keyframes &&
        !mKeyframeIndex->Empty() &&
        mKeyframeIndex->CompatibleWithFeatureMap(mFeatureMap);
    const bool retrievalRequested = mConfig.retrieval.enabled &&
        (persistentKeyframeRetrieval ||
         mFeatureMap.Size() > static_cast<std::size_t>(
             mConfig.retrieval.maximum_candidates));
    if (retrievalRequested) {
        retrievalCandidates = RetrieveCandidates(
            descriptors, &result, &keyframeCandidateSets);
        // An empty proposal means that the vote floor was not reached (or
        // that descriptor retrieval failed). The matcher below will run on
        // the complete map; expose that decision in the result so callers
        // can distinguish a deliberate exhaustive fallback from a disabled
        // retrieval stage.
        if (retrievalCandidates.empty()) {
            result.retrieval_fallback_exhaustive = true;
        }
    }

    const bool canUseIndividualKeyframeHypotheses =
        mConfig.retrieval.independent_keyframe_hypotheses &&
        !keyframeCandidateSets.empty() &&
        (!mHasAppearanceBank ||
         mConfig.retrieval.allow_keyframe_candidates_with_appearance_bank);
    if (canUseIndividualKeyframeHypotheses) {
        struct AcceptedHypothesis {
            VisualLocalizationResult result;
            std::vector<DescriptorMatch> matches;
            std::vector<int> feature_indices;
            int record_index = -1;
            uint64_t keyframe_id = 0;
        };
        result.keyframe_hypotheses_attempted = true;
        std::vector<AcceptedHypothesis,
                    Eigen::aligned_allocator<AcceptedHypothesis>> acceptedHypotheses;
        int testedHypotheses = 0;
        for (const VisualKeyframeCandidateSet& candidateSet :
             keyframeCandidateSets) {
            if (candidateSet.feature_indices.empty()) continue;
            std::vector<std::vector<int>> variants{candidateSet.feature_indices};
            if (mAppendedLandmarkBoundaryKnown) {
                std::vector<int> stableFeatures;
                for (const int index : candidateSet.feature_indices)
                    if (index >= 0 && static_cast<std::size_t>(index) < mAppendedFeatureBoundary)
                        stableFeatures.push_back(index);
                if (!stableFeatures.empty() && stableFeatures.size() != candidateSet.feature_indices.size())
                    variants.push_back(std::move(stableFeatures));
            }
            const uint64_t candidateRng = cv::theRNG().state;
            uint64_t nextCandidateRng = candidateRng;
            for (std::size_t variant = 0; variant < variants.size(); ++variant) {
                cv::theRNG().state = candidateRng;
                ++testedHypotheses;
                std::vector<DescriptorMatch> candidateMatches =
                    MatchDescriptors(descriptors, &variants[variant]);
                if (static_cast<int>(candidateMatches.size()) <
                    mConfig.minimum_descriptor_matches) {
                    continue;
                }

                VisualLocalizationResult candidateResult = result;
                RecordAppendedLandmarkMatches(candidateMatches, &candidateResult);
                candidateResult.descriptor_matches = static_cast<int>(
                    candidateMatches.size());
                if (!candidateMatches.empty()) {
                    candidateResult.best_hamming_distance =
                        candidateMatches.front().distance;
                }
                EstimatePose(candidateMatches, keypoints, depthMeters,
                             &candidateResult);
                if (variant == 0) nextCandidateRng = cv::theRNG().state;
                if (!candidateResult.accepted ||
                    !candidateResult.globally_trusted_pose) {
                    continue;
                }
                acceptedHypotheses.push_back(AcceptedHypothesis{
                    std::move(candidateResult), std::move(candidateMatches),
                    variants[variant], candidateSet.record_index,
                    candidateSet.keyframe_id});
            }
            cv::theRNG().state = nextCandidateRng;
        }
        result.keyframe_hypotheses_tested = testedHypotheses;
        result.keyframe_hypotheses_accepted = static_cast<int>(
            acceptedHypotheses.size());

        if (!acceptedHypotheses.empty()) {
            const auto betterHypothesis =
                [](const AcceptedHypothesis& left,
                   const AcceptedHypothesis& right) {
                    if (left.result.inliers != right.result.inliers) {
                        return left.result.inliers > right.result.inliers;
                    }
                    if (left.result.inlier_ratio !=
                        right.result.inlier_ratio) {
                        return left.result.inlier_ratio >
                               right.result.inlier_ratio;
                    }
                    if (left.result.reprojection_rmse !=
                        right.result.reprojection_rmse) {
                        return left.result.reprojection_rmse <
                               right.result.reprojection_rmse;
                    }
                    if (left.result.spatial_coverage !=
                        right.result.spatial_coverage) {
                        return left.result.spatial_coverage >
                               right.result.spatial_coverage;
                    }
                    return left.keyframe_id < right.keyframe_id;
                };
            const auto comparableSupport =
                [](const VisualLocalizationResult& left,
                   const VisualLocalizationResult& right) {
                    return right.inliers >= static_cast<int>(std::ceil(
                               0.90 * static_cast<double>(left.inliers))) &&
                           right.inlier_ratio >= left.inlier_ratio - 0.05f &&
                           right.reprojection_rmse <=
                               left.reprojection_rmse + 0.5f &&
                           right.spatial_coverage >=
                               left.spatial_coverage * 0.75f;
                };
            std::sort(acceptedHypotheses.begin(),
                      acceptedHypotheses.end(), betterHypothesis);

            const auto poseDifference = [](
                const VisualLocalizationResult& left,
                const VisualLocalizationResult& right) {
                const Eigen::Vector3f leftCenter =
                    left.T_camera_map.inverse().translation();
                const Eigen::Vector3f rightCenter =
                    right.T_camera_map.inverse().translation();
                const float translation = (leftCenter - rightCenter).norm();
                const Eigen::Matrix3f relativeRotation =
                    left.T_camera_map.so3().matrix() *
                    right.T_camera_map.so3().matrix().transpose();
                const float cosine = std::max(
                    -1.0f, std::min(1.0f,
                        0.5f * (relativeRotation.trace() - 1.0f)));
                const float rotationDegrees = std::acos(cosine) * 180.0f /
                    static_cast<float>(CV_PI);
                return std::make_pair(translation, rotationDegrees);
            };
            const auto samePoseCluster = [&](const VisualLocalizationResult& left,
                                             const VisualLocalizationResult& right) {
                const std::pair<float, float> difference =
                    poseDifference(left, right);
                return difference.first <= 1.5f &&
                       difference.second <= 15.0f;
            };

            struct HypothesisCluster {
                std::vector<std::size_t> members;
            };
            std::vector<HypothesisCluster> clusters;
            for (std::size_t hypothesisIndex = 0;
                 hypothesisIndex < acceptedHypotheses.size();
                 ++hypothesisIndex) {
                bool inserted = false;
                for (HypothesisCluster& cluster : clusters) {
                    const AcceptedHypothesis& representative =
                        acceptedHypotheses[cluster.members.front()];
                    if (samePoseCluster(
                            representative.result,
                            acceptedHypotheses[hypothesisIndex].result)) {
                        cluster.members.push_back(hypothesisIndex);
                        inserted = true;
                        break;
                    }
                }
                if (!inserted) {
                    HypothesisCluster cluster;
                    cluster.members.push_back(hypothesisIndex);
                    clusters.push_back(std::move(cluster));
                }
            }

            struct ClusterOutcome {
                AcceptedHypothesis hypothesis;
                int member_count = 1;
                bool consensus_used = false;
                bool union_validated = false;
            };
            std::vector<ClusterOutcome,
                        Eigen::aligned_allocator<ClusterOutcome>> clusterOutcomes;
            clusterOutcomes.reserve(clusters.size());
            for (const HypothesisCluster& cluster : clusters) {
                const std::size_t representativeIndex =
                    cluster.members.front();
                AcceptedHypothesis outcome =
                    acceptedHypotheses[representativeIndex];
                bool consensusUsed = false;
                if (cluster.members.size() > 1) {
                    std::vector<int> consensusFeatures;
                    std::unordered_set<int> uniqueFeatures;
                    for (const std::size_t memberIndex : cluster.members) {
                        for (const int featureIndex :
                             acceptedHypotheses[memberIndex].feature_indices) {
                            if (featureIndex >= 0 &&
                                uniqueFeatures.insert(featureIndex).second) {
                                consensusFeatures.push_back(featureIndex);
                            }
                        }
                    }
                    std::vector<DescriptorMatch> consensusMatches =
                        MatchDescriptors(descriptors, &consensusFeatures);
                    if (static_cast<int>(consensusMatches.size()) >=
                        mConfig.minimum_descriptor_matches) {
                        VisualLocalizationResult consensusResult = result;
                        RecordAppendedLandmarkMatches(consensusMatches,
                                                      &consensusResult);
                        consensusResult.descriptor_matches =
                            static_cast<int>(consensusMatches.size());
                        if (!consensusMatches.empty()) {
                            consensusResult.best_hamming_distance =
                                consensusMatches.front().distance;
                        }
                        EstimatePose(consensusMatches, keypoints, depthMeters,
                                     &consensusResult);
                        AcceptedHypothesis proposal{consensusResult, consensusMatches,
                            consensusFeatures, outcome.record_index, outcome.keyframe_id};
                        if (consensusResult.accepted &&
                            consensusResult.globally_trusted_pose &&
                            samePoseCluster(consensusResult, outcome.result) &&
                            betterHypothesis(proposal, outcome)) {
                            outcome.result = std::move(consensusResult);
                            outcome.matches = std::move(consensusMatches);
                            outcome.feature_indices =
                                std::move(consensusFeatures);
                            consensusUsed = true;
                        }
                    }
                }
                std::set<uint64_t> supportingRecords;
                for (const std::size_t member : cluster.members)
                    supportingRecords.insert(acceptedHypotheses[member].keyframe_id);
                clusterOutcomes.push_back(ClusterOutcome{
                    std::move(outcome),
                    static_cast<int>(supportingRecords.size()), consensusUsed,
                    false});
            }

            // The legacy keyframe union can recover support that no single
            // record contains. Use it only when its independently re-estimated
            // pose agrees with exactly one trusted per-keyframe cluster.
            // This preserves recall without letting a cross-place union choose
            // an unrelated map pose on its own.
            bool conflictingUnionHypothesis = false;
            if (!retrievalCandidates.empty()) {
                std::vector<DescriptorMatch> unionMatches =
                    MatchDescriptors(descriptors, &retrievalCandidates);
                if (static_cast<int>(unionMatches.size()) >=
                    mConfig.minimum_descriptor_matches) {
                    VisualLocalizationResult unionResult = result;
                    RecordAppendedLandmarkMatches(unionMatches, &unionResult);
                    unionResult.descriptor_matches =
                        static_cast<int>(unionMatches.size());
                    if (!unionMatches.empty()) {
                        unionResult.best_hamming_distance =
                            unionMatches.front().distance;
                    }
                    EstimatePose(unionMatches, keypoints, depthMeters,
                                 &unionResult);
                    if (unionResult.accepted &&
                        unionResult.globally_trusted_pose) {
                        std::vector<std::size_t> compatibleClusters;
                        for (std::size_t clusterIndex = 0;
                             clusterIndex < clusterOutcomes.size();
                             ++clusterIndex) {
                            if (samePoseCluster(
                                    unionResult,
                                    clusterOutcomes[clusterIndex]
                                        .hypothesis.result)) {
                                compatibleClusters.push_back(clusterIndex);
                            }
                        }
                        if (compatibleClusters.size() == 1) {
                            ClusterOutcome& compatible = clusterOutcomes[
                                compatibleClusters.front()];
                            compatible.union_validated = true;
                            if (betterHypothesis(
                                    AcceptedHypothesis{
                                        unionResult, unionMatches,
                                        retrievalCandidates,
                                        compatible.hypothesis.record_index,
                                        compatible.hypothesis.keyframe_id},
                                    compatible.hypothesis)) {
                                compatible.hypothesis.result =
                                    std::move(unionResult);
                                compatible.hypothesis.matches =
                                    std::move(unionMatches);
                                compatible.hypothesis.feature_indices =
                                    retrievalCandidates;
                            }
                        } else if (compatibleClusters.empty()) {
                            std::size_t strongestCluster = 0;
                            for (std::size_t clusterIndex = 1;
                                 clusterIndex < clusterOutcomes.size();
                                 ++clusterIndex) {
                                if (betterHypothesis(
                                        clusterOutcomes[clusterIndex]
                                            .hypothesis,
                                        clusterOutcomes[strongestCluster]
                                            .hypothesis)) {
                                    strongestCluster = clusterIndex;
                                }
                            }
                            const VisualLocalizationResult& strongest =
                                clusterOutcomes[strongestCluster]
                                    .hypothesis.result;
                            conflictingUnionHypothesis =
                                comparableSupport(strongest, unionResult) &&
                                !samePoseCluster(strongest, unionResult);
                        }
                    }
                }
            }
            std::sort(clusterOutcomes.begin(), clusterOutcomes.end(),
                      [&](const ClusterOutcome& left,
                          const ClusterOutcome& right) {
                          if (betterHypothesis(left.hypothesis,
                                               right.hypothesis)) {
                              return true;
                          }
                          if (betterHypothesis(right.hypothesis,
                                               left.hypothesis)) {
                              return false;
                          }
                          return left.hypothesis.keyframe_id <
                                 right.hypothesis.keyframe_id;
                      });

            const VisualLocalizationResult& best =
                clusterOutcomes.front().hypothesis.result;
            bool ambiguous = conflictingUnionHypothesis;
            for (std::size_t index = 1;
                 index < clusterOutcomes.size(); ++index) {
                const VisualLocalizationResult& other =
                    clusterOutcomes[index].hypothesis.result;
                if (!comparableSupport(best, other)) continue;
                if (!samePoseCluster(best, other)) {
                    ambiguous = true;
                    break;
                }
            }

            ClusterOutcome winner = std::move(clusterOutcomes.front());
            result = std::move(winner.hypothesis.result);
            result.keyframe_hypotheses_attempted = true;
            result.keyframe_hypotheses_tested = testedHypotheses;
            result.keyframe_hypotheses_accepted = static_cast<int>(
                acceptedHypotheses.size());
            result.keyframe_hypothesis_winner_id =
                static_cast<std::int64_t>(winner.hypothesis.keyframe_id);
            result.keyframe_hypothesis_consensus_records =
                winner.member_count;
            result.keyframe_hypothesis_consensus_used =
                winner.consensus_used;
            result.keyframe_hypothesis_union_validated =
                winner.union_validated;
            result.keyframe_hypotheses_ambiguous = ambiguous;
            if (ambiguous) {
                // Conflicting strong map hypotheses must not be turned back
                // into an arbitrary pose by the legacy mixed-set fallback.
                result.solved = false;
                result.accepted = false;
                result.globally_trusted_pose = false;
                result.map_observations.clear();
                result.lifecycle_evidence.clear();
                result.rejection_reason =
                    "ambiguous_keyframe_pose_hypotheses";
                return result;
            }
            if (mConfig.record_lifecycle_evidence && result.solved) {
                RecordLifecycleEvidence(winner.hypothesis.matches, keypoints,
                                        descriptors, depthMeters, &result);
            }
            return result;
        }
    }

    const std::vector<int>* candidateSet = nullptr;
    if (!retrievalCandidates.empty()) candidateSet = &retrievalCandidates;
    // This snapshot contains only query/retrieval diagnostics. A relaxed
    // attempt starts from it so rejected strict PnP state cannot leak into
    // the fallback hypothesis.
    if(!candidateSet && !allowExhaustiveFallback) {
        result.retrieval_fallback_exhaustive = false;
        result.rejection_reason = "no_refresh_candidates_temporal_backup";
        return result;
    }
    const VisualLocalizationResult proposalMetadata = result;
    std::vector<DescriptorMatch> matches = MatchDescriptors(
        descriptors, candidateSet);
    RecordAppendedLandmarkMatches(matches, &result);
    result.descriptor_matches = static_cast<int>(matches.size());
    if (!matches.empty()) result.best_hamming_distance = matches.front().distance;

    // A sparse retrieval set is only a proposal. If it cannot provide enough
    // correspondences, retry against the complete persistent map before
    // declaring the frame a failure. This keeps retrieval fail-open for
    // unchanged scenes while retaining the speedup when it is useful.
    if (allowExhaustiveFallback && candidateSet && result.descriptor_matches <
            mConfig.minimum_descriptor_matches) {
        matches = MatchDescriptors(descriptors, nullptr);
        RecordAppendedLandmarkMatches(matches, &result);
        result.retrieval_fallback_exhaustive = true;
        result.descriptor_matches = static_cast<int>(matches.size());
        if (!matches.empty()) {
            result.best_hamming_distance = matches.front().distance;
        }
    }
    if (result.descriptor_matches < mConfig.minimum_descriptor_matches) {
        result.rejection_reason = "too_few_descriptor_matches";
        // Sparse strict matches may seed image-to-image associations, but
        // cannot estimate a pose until the unchanged match floor is reached.
        RecordSparseMatchDiagnostics(matches, keypoints, &result);
    } else {
        EstimatePose(matches, keypoints, depthMeters, &result);
    }

    if (allowExhaustiveFallback && candidateSet && !result.accepted &&
        result.descriptor_matches >= mConfig.minimum_descriptor_matches) {
        // Geometric verification is the final authority. A candidate set can
        // be descriptor-plausible yet omit a spatially useful correspondence;
        // retry once exhaustively before returning a rejected pose.
        VisualLocalizationResult exhaustiveResult;
        exhaustiveResult.feature_count = result.feature_count;
        exhaustiveResult.retrieval_candidates = result.retrieval_candidates;
        exhaustiveResult.retrieval_voted_features =
            result.retrieval_voted_features;
        exhaustiveResult.retrieval_best_score = result.retrieval_best_score;
        exhaustiveResult.retrieval_fallback_exhaustive = true;
        exhaustiveResult.keyframe_retrieval_attempted =
            result.keyframe_retrieval_attempted;
        exhaustiveResult.keyframe_retrieval_candidates =
            result.keyframe_retrieval_candidates;
        exhaustiveResult.keyframe_retrieval_voted_descriptors =
            result.keyframe_retrieval_voted_descriptors;
        exhaustiveResult.keyframe_retrieval_selected_keyframes =
            result.keyframe_retrieval_selected_keyframes;
        exhaustiveResult.keyframe_retrieval_best_score =
            result.keyframe_retrieval_best_score;
        exhaustiveResult.keyframe_retrieval_fallback_landmark =
            result.keyframe_retrieval_fallback_landmark;
        exhaustiveResult.keyframe_retrieval_query_descriptors =
            result.keyframe_retrieval_query_descriptors;
        exhaustiveResult.keyframe_coarse_index_attempted =
            result.keyframe_coarse_index_attempted;
        exhaustiveResult.keyframe_coarse_index_used =
            result.keyframe_coarse_index_used;
        exhaustiveResult.keyframe_coarse_index_candidate_rows =
            result.keyframe_coarse_index_candidate_rows;
        exhaustiveResult.keyframe_appended_landmarks_considered =
            result.keyframe_appended_landmarks_considered;
        exhaustiveResult.keyframe_appended_landmarks_voted =
            result.keyframe_appended_landmarks_voted;
        exhaustiveResult.keyframe_appended_landmarks_selected =
            result.keyframe_appended_landmarks_selected;
        exhaustiveResult.keyframe_route_records_considered =
            result.keyframe_route_records_considered;
        exhaustiveResult.keyframe_route_records_with_votes =
            result.keyframe_route_records_with_votes;
        exhaustiveResult.keyframe_route_records_selected =
            result.keyframe_route_records_selected;
        exhaustiveResult.keyframe_appended_landmarks_keyframe_proposed =
            result.keyframe_appended_landmarks_keyframe_proposed;
        exhaustiveResult.keyframe_appended_landmarks_direct_proposed =
            result.keyframe_appended_landmarks_direct_proposed;
        exhaustiveResult.keyframe_hypotheses_attempted =
            result.keyframe_hypotheses_attempted;
        exhaustiveResult.keyframe_hypotheses_tested =
            result.keyframe_hypotheses_tested;
        exhaustiveResult.keyframe_hypotheses_accepted =
            result.keyframe_hypotheses_accepted;
        exhaustiveResult.keyframe_hypothesis_consensus_records =
            result.keyframe_hypothesis_consensus_records;
        exhaustiveResult.keyframe_hypothesis_consensus_used =
            result.keyframe_hypothesis_consensus_used;
        exhaustiveResult.keyframe_hypothesis_union_validated =
            result.keyframe_hypothesis_union_validated;
        exhaustiveResult.keyframe_hypotheses_ambiguous =
            result.keyframe_hypotheses_ambiguous;
        exhaustiveResult.keyframe_hypothesis_winner_id =
            result.keyframe_hypothesis_winner_id;
        const std::vector<DescriptorMatch> exhaustiveMatches =
            MatchDescriptors(descriptors, nullptr);
        RecordAppendedLandmarkMatches(exhaustiveMatches, &exhaustiveResult);
        exhaustiveResult.descriptor_matches =
            static_cast<int>(exhaustiveMatches.size());
        if (!exhaustiveMatches.empty()) {
            exhaustiveResult.best_hamming_distance =
                exhaustiveMatches.front().distance;
        }
        if (exhaustiveResult.descriptor_matches >=
            mConfig.minimum_descriptor_matches) {
            EstimatePose(exhaustiveMatches, keypoints, depthMeters,
                         &exhaustiveResult);
            if (exhaustiveResult.accepted ||
                exhaustiveResult.inliers > result.inliers) {
                result = exhaustiveResult;
                matches = exhaustiveMatches;
            }
        }
    }

    if (mConfig.relaxed_reverse_ratio_fallback && !result.accepted) {
        // The diagnostic retry must not consume the caller thread's OpenCV
        // RNG stream. Otherwise rejected fallback PnP attempts can change
        // downstream SLAM RANSAC behavior and confound controlled A/B runs.
        const uint64_t rngStateBeforeRelaxedRetry = cv::theRNG().state;
        result.relaxed_reverse_ratio_attempted = true;
        VisualLocalizationResult relaxedMetadata = proposalMetadata;
        relaxedMetadata.relaxed_reverse_ratio_attempted = true;
        relaxedMetadata.retrieval_fallback_exhaustive =
            result.retrieval_fallback_exhaustive;
        bool relaxedDiagnosticRecorded = false;
        bool relaxedDiagnosticAccepted = false;
        int relaxedDiagnosticInliers = 0;
        int relaxedDiagnosticMatches = 0;
        const auto recordRelaxedDiagnostics =
            [&](int matchCount, const VisualLocalizationResult& attempt) {
                const int inlierCount = attempt.inliers;
                const bool accepted = attempt.accepted;
                const bool better = !relaxedDiagnosticRecorded ||
                    (accepted && !relaxedDiagnosticAccepted) ||
                    (accepted == relaxedDiagnosticAccepted &&
                     inlierCount > relaxedDiagnosticInliers) ||
                    (accepted == relaxedDiagnosticAccepted &&
                     inlierCount == relaxedDiagnosticInliers &&
                     matchCount > relaxedDiagnosticMatches);
                if (!better) return;
                relaxedDiagnosticRecorded = true;
                relaxedDiagnosticAccepted = accepted;
                relaxedDiagnosticInliers = inlierCount;
                relaxedDiagnosticMatches = matchCount;
                result.relaxed_reverse_ratio_descriptor_matches = matchCount;
                result.relaxed_reverse_ratio_inliers = inlierCount;
                result.relaxed_reverse_ratio_solved = attempt.solved;
                result.relaxed_reverse_ratio_inlier_ratio = attempt.solved
                    ? attempt.inlier_ratio
                    : std::numeric_limits<float>::quiet_NaN();
                result.relaxed_reverse_ratio_reprojection_rmse =
                    attempt.solved ? attempt.reprojection_rmse
                                   : std::numeric_limits<float>::quiet_NaN();
                result.relaxed_reverse_ratio_spatial_coverage = attempt.solved
                    ? attempt.spatial_coverage
                    : std::numeric_limits<float>::quiet_NaN();
                result.relaxed_reverse_ratio_positive_depth_ratio =
                    attempt.solved ? attempt.positive_depth_ratio
                                   : std::numeric_limits<float>::quiet_NaN();
                result.relaxed_reverse_ratio_image_grid_cells = attempt.solved
                    ? attempt.image_grid_cells : -1;
                result.relaxed_reverse_ratio_rejection_reason =
                    attempt.rejection_reason;
            };

        const auto tryRelaxedMatches = [&](const std::vector<int>* indices,
                                           bool exhaustive) {
            const std::vector<DescriptorMatch> relaxedMatches =
                MatchDescriptors(descriptors, indices, true);
            const int relaxedMatchCount = static_cast<int>(
                relaxedMatches.size());
            if (relaxedMatchCount < mConfig.minimum_descriptor_matches) {
                VisualLocalizationResult insufficientMatches = relaxedMetadata;
                insufficientMatches.descriptor_matches = relaxedMatchCount;
                insufficientMatches.rejection_reason =
                    "too_few_descriptor_matches";
                recordRelaxedDiagnostics(relaxedMatchCount,
                                         insufficientMatches);
                return false;
            }

            VisualLocalizationResult relaxedResult = relaxedMetadata;
            if (exhaustive) {
                relaxedResult.retrieval_fallback_exhaustive = true;
            }
            RecordAppendedLandmarkMatches(relaxedMatches, &relaxedResult);
            relaxedResult.descriptor_matches = static_cast<int>(
                relaxedMatches.size());
            if (!relaxedMatches.empty()) {
                relaxedResult.best_hamming_distance =
                    relaxedMatches.front().distance;
            }
            EstimatePose(relaxedMatches, keypoints, depthMeters,
                         &relaxedResult);
            recordRelaxedDiagnostics(relaxedMatchCount, relaxedResult);
            if (!relaxedResult.accepted) return false;

            relaxedResult.relaxed_reverse_ratio_attempted = true;
            relaxedResult.relaxed_reverse_ratio_used = true;
            relaxedResult.relaxed_reverse_ratio_descriptor_matches =
                static_cast<int>(relaxedMatches.size());
            relaxedResult.relaxed_reverse_ratio_inliers =
                relaxedResult.inliers;
            relaxedResult.relaxed_reverse_ratio_solved =
                relaxedResult.solved;
            relaxedResult.relaxed_reverse_ratio_inlier_ratio =
                relaxedResult.inlier_ratio;
            relaxedResult.relaxed_reverse_ratio_reprojection_rmse =
                relaxedResult.reprojection_rmse;
            relaxedResult.relaxed_reverse_ratio_spatial_coverage =
                relaxedResult.spatial_coverage;
            relaxedResult.relaxed_reverse_ratio_positive_depth_ratio =
                relaxedResult.positive_depth_ratio;
            relaxedResult.relaxed_reverse_ratio_image_grid_cells =
                relaxedResult.image_grid_cells;
            relaxedResult.relaxed_reverse_ratio_rejection_reason =
                relaxedResult.rejection_reason;
            result = std::move(relaxedResult);
            matches = relaxedMatches;
            return true;
        };

        bool relaxedAccepted = tryRelaxedMatches(candidateSet, false);
        if (!relaxedAccepted && candidateSet && allowExhaustiveFallback) {
            tryRelaxedMatches(nullptr, true);
        }
        cv::theRNG().state = rngStateBeforeRelaxedRetry;
    }
    if (mConfig.record_lifecycle_evidence && result.solved) {
        RecordLifecycleEvidence(matches, keypoints, descriptors, depthMeters,
                                &result);
    }
    return result;
}

VisualLocalizationResult VisualLocalizer::LocalizeAssociations(
    const VisualQueryFeatures& query,
    const std::vector<VisualQueryMapAssociation>& associations,
    const cv::Mat& depthMeters) const {
    MatchingStageTimer timer("temporal_verification", query.descriptors.rows,
                             static_cast<int>(associations.size()));
    VisualLocalizationResult result;
    result.temporal_tracking_attempted = true;
    result.feature_count = static_cast<int>(query.keypoints.size());
    RecordAppendedLandmarkMatches({}, &result);
    if(!IsCameraUsable()) {
        result.rejection_reason = "invalid_camera";
        return result;
    }
    if(query.image_width != mCamera.width || query.image_height != mCamera.height) {
        result.rejection_reason = "invalid_image_resolution_or_type";
        return result;
    }
    if(!depthMeters.empty() && (depthMeters.type() != CV_32F ||
        depthMeters.cols != mCamera.width || depthMeters.rows != mCamera.height)) {
        result.rejection_reason = "invalid_depth_resolution_or_type";
        return result;
    }
    if(mFeatureMap.Empty() || mMapDescriptors.empty()) {
        result.rejection_reason = "empty_feature_map";
        return result;
    }
    if(query.descriptors.empty() || query.descriptors.type() != CV_8U ||
       query.descriptors.cols != 32 ||
       query.descriptors.rows != static_cast<int>(query.keypoints.size())) {
        result.rejection_reason = query.keypoints.empty()
            ? "no_query_features" : "invalid_query_features";
        return result;
    }
    std::vector<DescriptorMatch> proposals;
    std::unordered_map<int, int> queryCounts, mapCounts;
    std::set<std::pair<int, int>> pairs;
    for(const auto& association : associations) {
        const int mapIndex = association.feature_index;
        const int queryIndex = association.query_feature_index;
        if(mapIndex < 0 || mapIndex >= static_cast<int>(mFeatureMap.Size()) ||
           queryIndex < 0 || queryIndex >= query.descriptors.rows ||
           mapIndex >= static_cast<int>(mFeatureDescriptorRows.size()) ||
           mFeatureDescriptorRows[mapIndex] < 0) continue;
        const auto& feature = mFeatureMap.Features()[mapIndex];
        const auto& pixel = query.keypoints[queryIndex].pt;
        const bool trusted =
            (mConfig.allow_unindexed_features_for_pose && !mAppendedLandmarkBoundaryKnown) ||
            (mAppendedLandmarkBoundaryKnown &&
             (static_cast<std::size_t>(mapIndex) < mAppendedFeatureBoundary || feature.globally_verified));
        if(!trusted || !feature.position.allFinite() ||
           feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
           feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
           !std::isfinite(pixel.x) || !std::isfinite(pixel.y) ||
           pixel.x < 0 || pixel.x >= mCamera.width ||
           pixel.y < 0 || pixel.y >= mCamera.height) continue;
        // Recheck the real current descriptor; the cache's distance is only
        // diagnostic and cannot authorize a stale or forged association.
        float distance = std::numeric_limits<float>::infinity();
        const auto compare = [&](const cv::Mat& descriptor) {
            if(ValidBinaryDescriptor(descriptor))
                distance = std::min(distance, static_cast<float>(cv::norm(
                    descriptor.reshape(1, 1), query.descriptors.row(queryIndex), cv::NORM_HAMMING)));
        };
        compare(feature.descriptor);
        for(const auto& descriptor : feature.descriptors) compare(descriptor);
        if(!std::isfinite(distance) || distance > mConfig.max_hamming_distance ||
           !pairs.emplace(mapIndex, queryIndex).second) continue;
        proposals.push_back({queryIndex, mapIndex, distance});
        ++queryCounts[queryIndex]; ++mapCounts[mapIndex];
    }
    std::vector<DescriptorMatch> matches;
    for(const auto& match : proposals)
        if(queryCounts[match.query] == 1 && mapCounts[match.train] == 1)
            matches.push_back(match);
    std::sort(matches.begin(), matches.end(), [](const DescriptorMatch& a, const DescriptorMatch& b) {
        if(a.distance != b.distance) return a.distance < b.distance;
        return a.train < b.train;
    });
    result.temporal_associations = result.descriptor_matches = static_cast<int>(matches.size());
    RecordAppendedLandmarkMatches(matches, &result);
    if(!matches.empty()) result.best_hamming_distance = matches.front().distance;
    if(result.descriptor_matches < mConfig.minimum_descriptor_matches) {
        result.rejection_reason = "too_few_descriptor_matches";
        RecordSparseMatchDiagnostics(matches, query.keypoints, &result);
        return result;
    }
    // Do not mark this as projection recovery: that has a different inlier
    // policy. The original global PnP gates and true ORB row IDs apply here.
    EstimatePose(matches, query.keypoints, depthMeters, &result);
    result.temporal_tracking_used = result.accepted && result.globally_trusted_pose;
    if(mConfig.record_lifecycle_evidence && result.solved)
        RecordLifecycleEvidence(matches, query.keypoints, query.descriptors, depthMeters, &result);
    return result;
}

VisualLocalizationResult VisualLocalizer::LocalizeTracked(
    const VisualQueryFeatures& query,
    const Sophus::SE3f& predictedCameraFromMap,
    const cv::Mat& depthMeters,
    float searchRadiusPx) const {
    VisualLocalizationResult result;
    result.projection_tracking_attempted = true;
    RecordAppendedLandmarkMatches({}, &result);
    result.feature_count = static_cast<int>(query.keypoints.size());
    if (!mConfig.projection_tracking_enabled) {
        result.rejection_reason = "projection_tracking_disabled";
        return result;
    }
    if (!IsCameraUsable()) {
        result.rejection_reason = "invalid_camera";
        return result;
    }
    if (query.image_width != mCamera.width ||
        query.image_height != mCamera.height) {
        result.rejection_reason = "invalid_image_resolution_or_type";
        return result;
    }
    if (!depthMeters.empty() &&
        (depthMeters.type() != CV_32F ||
         depthMeters.cols != mCamera.width ||
         depthMeters.rows != mCamera.height)) {
        result.rejection_reason = "invalid_depth_resolution_or_type";
        return result;
    }
    if (mFeatureMap.Empty() || mMapDescriptors.empty()) {
        result.rejection_reason = "empty_feature_map";
        return result;
    }
    if (query.descriptors.empty() || query.descriptors.type() != CV_8U ||
        query.descriptors.cols != 32 ||
        query.descriptors.rows != static_cast<int>(query.keypoints.size())) {
        result.rejection_reason = query.keypoints.empty()
            ? "no_query_features" : "invalid_query_features";
        return result;
    }

    std::vector<DescriptorMatch> matches = MatchByProjection(
        query, predictedCameraFromMap,
        (std::isfinite(searchRadiusPx) && searchRadiusPx >= 1.0f)
            ? searchRadiusPx : mConfig.projection_search_radius_px,
        &result.projected_landmarks);
    result.projection_matches = static_cast<int>(matches.size());
    result.descriptor_matches = result.projection_matches;
    RecordAppendedLandmarkMatches(matches, &result);
    if (!matches.empty()) {
        result.best_hamming_distance = matches.front().distance;
    }
    if (result.descriptor_matches < mConfig.minimum_descriptor_matches) {
        result.rejection_reason = "projection_too_few_matches";
        return result;
    }

    EstimatePose(matches, query.keypoints, depthMeters, &result);
    // Projection matching is a local recovery step.  Its pose must remain
    // close to the prediction used to select the correspondences; otherwise
    // a wrong but internally consistent match can introduce a discontinuity.
    // This check is deliberately local to LocalizeTracked().  A global PnP
    // result from LocalizePrepared() is allowed to perform a large jump when
    // it relocalizes after an outage.
    if (result.accepted &&
        (mConfig.projection_max_translation_correction_m > 0.0f ||
         mConfig.projection_max_rotation_correction_deg > 0.0f)) {
        const Sophus::SE3f& estimated = result.T_camera_map;
        const Eigen::Vector3f predictedCenter =
            predictedCameraFromMap.inverse().translation();
        const Eigen::Vector3f estimatedCenter = estimated.inverse().translation();
        const float translationCorrection =
            (predictedCenter - estimatedCenter).norm();
        // Compare both orientations as world-from-camera rotations.  The
        // poses themselves are stored camera-from-map, so multiplying their
        // camera rotations directly would compare rotations expressed in
        // different camera frames.
        const Sophus::SO3f predictedWorldFromCamera =
            predictedCameraFromMap.inverse().so3();
        const Sophus::SO3f estimatedWorldFromCamera =
            estimated.inverse().so3();
        const float rotationCorrectionDeg = static_cast<float>(
            (predictedWorldFromCamera.inverse() *
             estimatedWorldFromCamera).log().norm() * 57.29577951308232);
        result.projection_translation_correction_m = translationCorrection;
        result.projection_rotation_correction_deg = rotationCorrectionDeg;
        const bool translationExceeded =
            mConfig.projection_max_translation_correction_m > 0.0f &&
            (!std::isfinite(translationCorrection) ||
             translationCorrection >
                 mConfig.projection_max_translation_correction_m);
        const bool rotationExceeded =
            mConfig.projection_max_rotation_correction_deg > 0.0f &&
            (!std::isfinite(rotationCorrectionDeg) ||
             rotationCorrectionDeg >
                 mConfig.projection_max_rotation_correction_deg);
        if (translationExceeded || rotationExceeded) {
            result.accepted = false;
            result.projection_pose_jump_rejected = true;
            result.projection_tracking_used = false;
            result.rejection_reason = "projection_pose_jump";
        }
    }
    result.projection_tracking_used = result.accepted;
    if (mConfig.record_lifecycle_evidence && result.solved &&
        !result.projection_pose_jump_rejected) {
        RecordLifecycleEvidence(matches, query.keypoints, query.descriptors,
                                depthMeters, &result);
    }
    return result;
}

VisualLocalizationResult VisualLocalizer::LocalizeTrackedPixels(
    const std::vector<VisualTrackedFeature>& trackedFeatures,
    const cv::Mat& depthMeters) const {
    VisualLocalizationResult result;
    result.projection_tracking_attempted = true;
    result.feature_count = static_cast<int>(trackedFeatures.size());
    RecordAppendedLandmarkMatches({}, &result);
    if (!IsCameraUsable()) {
        result.rejection_reason = "invalid_camera";
        return result;
    }
    if (!depthMeters.empty() &&
        (depthMeters.type() != CV_32F ||
         depthMeters.cols != mCamera.width ||
         depthMeters.rows != mCamera.height)) {
        result.rejection_reason = "invalid_depth_resolution_or_type";
        return result;
    }
    if (mFeatureMap.Empty()) {
        result.rejection_reason = "empty_feature_map";
        return result;
    }

    std::vector<cv::KeyPoint> keypoints;
    std::vector<DescriptorMatch> matches;
    keypoints.reserve(trackedFeatures.size());
    matches.reserve(trackedFeatures.size());
    std::unordered_set<int> usedFeatures;
    for (const VisualTrackedFeature& tracked : trackedFeatures) {
        if (tracked.feature_index < 0 ||
            tracked.feature_index >= static_cast<int>(mFeatureMap.Size()) ||
            !std::isfinite(tracked.pixel.x) ||
            !std::isfinite(tracked.pixel.y) ||
            !usedFeatures.insert(tracked.feature_index).second) {
            continue;
        }
        const VisualFeature& feature = mFeatureMap.Features()[
            static_cast<std::size_t>(tracked.feature_index)];
        if (!feature.position.allFinite() ||
            feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED) {
            continue;
        }
        cv::KeyPoint keypoint(tracked.pixel, 1.0f);
        keypoint.octave = tracked.octave;
        matches.push_back(DescriptorMatch{
            static_cast<int>(keypoints.size()), tracked.feature_index, 0.0f});
        keypoints.push_back(keypoint);
    }

    result.projected_landmarks = static_cast<int>(matches.size());
    result.projection_matches = static_cast<int>(matches.size());
    result.descriptor_matches = result.projection_matches;
    RecordAppendedLandmarkMatches(matches, &result);
    if (result.descriptor_matches < mConfig.minimum_descriptor_matches) {
        result.rejection_reason = "projection_too_few_matches";
        return result;
    }

    EstimatePose(matches, keypoints, depthMeters, &result);
    for (GlobalMapObservation& observation : result.map_observations) {
        const int temporaryIndex = observation.query_feature_index;
        if (temporaryIndex >= 0 &&
            temporaryIndex < static_cast<int>(keypoints.size())) {
            observation.octave = keypoints[
                static_cast<std::size_t>(temporaryIndex)].octave;
        }
        observation.query_feature_index = -1;
    }
    result.projection_tracking_used = result.accepted;
    return result;
}

VisualArchivedFrameRelocalizationResult
VisualLocalizer::LocalizeArchivedFrame(
    const ExplorationSubmapFrame& frame,
    const VisualArchivedFrameRelocalizationConfig& config) const {
    VisualArchivedFrameRelocalizationResult output;
    output.archive_to_map_feature.assign(frame.features.size(), -1);
    output.archive_descriptor_distance.assign(
        frame.features.size(), std::numeric_limits<float>::quiet_NaN());
    output.localization.feature_count = static_cast<int>(frame.features.size());
    RecordAppendedLandmarkMatches({}, &output.localization);

    if (!IsCameraUsable()) {
        output.rejection_reason = "invalid_camera";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }
    if (mFeatureMap.Empty() || mMapDescriptors.empty()) {
        output.rejection_reason = "empty_feature_map";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }
    if (config.trusted_map_features_only &&
        !mAppendedLandmarkBoundaryKnown) {
        output.rejection_reason = "trusted_map_boundary_unavailable";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }

    // Archived sidecars contain one descriptor per tracked feature, whereas
    // the persistent map keeps a compact bank with one or more rows per
    // landmark. Keep the row-to-archive mapping explicit so invalid sidecar
    // entries never shift the feature identity used by PnP or later Sim(3)
    // fitting.
    std::vector<int> archiveRows;
    archiveRows.reserve(frame.features.size());
    cv::Mat queryDescriptors;
    for (std::size_t archiveIndex = 0;
         archiveIndex < frame.features.size(); ++archiveIndex) {
        const cv::Mat descriptor = frame.features[archiveIndex].descriptor;
        if (!ValidBinaryDescriptor(descriptor)) continue;
        const cv::Mat row = descriptor.reshape(1, 1);
        queryDescriptors.push_back(row);
        archiveRows.push_back(static_cast<int>(archiveIndex));
    }
    if (queryDescriptors.empty()) {
        output.rejection_reason = "no_archived_descriptors";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }

    // In historical replay, filter appended candidates before descriptor
    // matching. Filtering only inside EstimatePose is insufficient: an
    // unverified suffix landmark can otherwise win the descriptor match and
    // hide the true reference-prefix correspondence from PnP.
    cv::Mat archivedMapDescriptors;
    std::vector<int> archivedMapFeatures;
    archivedMapFeatures.reserve(mDescriptorMapIndices.size());
    for (int mapRow = 0; mapRow < mMapDescriptors.rows; ++mapRow) {
        if (mapRow >= static_cast<int>(mDescriptorMapIndices.size())) continue;
        const int featureIndex = mDescriptorMapIndices[
            static_cast<std::size_t>(mapRow)];
        if (featureIndex < 0 ||
            featureIndex >= static_cast<int>(mFeatureMap.Size())) continue;
        if (config.trusted_map_features_only &&
            static_cast<std::size_t>(featureIndex) >=
                mAppendedFeatureBoundary &&
            !mFeatureMap.Features()[static_cast<std::size_t>(featureIndex)]
                 .globally_verified) {
            continue;
        }
        archivedMapDescriptors.push_back(mMapDescriptors.row(mapRow));
        archivedMapFeatures.push_back(featureIndex);
    }
    if (archivedMapDescriptors.empty()) {
        output.rejection_reason = "no_trusted_map_descriptors";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }

    const int maximumDistance = config.maximum_descriptor_distance > 0
        ? config.maximum_descriptor_distance : mConfig.max_hamming_distance;
    const float descriptorRatio =
        std::isfinite(config.descriptor_ratio) &&
                config.descriptor_ratio > 0.0f &&
                config.descriptor_ratio < 1.0f
            ? config.descriptor_ratio
            : mConfig.descriptor_ratio;
    const int minimumMatches = config.minimum_descriptor_matches > 0
        ? config.minimum_descriptor_matches
        : mConfig.minimum_descriptor_matches;

    std::vector<std::vector<cv::DMatch>> forward;
    std::vector<std::vector<cv::DMatch>> reverse;
    try {
        cv::BFMatcher matcher(cv::NORM_HAMMING, false);
        matcher.knnMatch(queryDescriptors, archivedMapDescriptors, forward, 2);
        matcher.knnMatch(archivedMapDescriptors, queryDescriptors, reverse, 2);
    } catch (const cv::Exception&) {
        output.rejection_reason = "descriptor_matching_failed";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }

    // Reverse nearest-neighbour checks are kept at descriptor-row level. A
    // landmark can have multiple appearance rows, so the forward ratio below
    // deliberately searches for a competing *landmark* rather than treating
    // another row of the same landmark as an ambiguous match.
    std::vector<int> reverseBest(archivedMapDescriptors.rows, -1);
    for (int mapRow = 0; mapRow < static_cast<int>(reverse.size()); ++mapRow) {
        const std::vector<cv::DMatch>& candidates =
            reverse[static_cast<std::size_t>(mapRow)];
        if (candidates.empty()) continue;
        const cv::DMatch& best = candidates.front();
        if (best.trainIdx < 0 || best.trainIdx >= queryDescriptors.rows ||
            best.distance > maximumDistance) {
            continue;
        }
        bool ratioAccepted = true;
        if (candidates.size() >= 2) {
            const cv::DMatch& second = candidates[1];
            ratioAccepted = best.distance < descriptorRatio * second.distance;
        }
        if (ratioAccepted) reverseBest[static_cast<std::size_t>(mapRow)] =
            best.trainIdx;
    }

    struct ArchivedMatch {
        int query_row = -1;
        int map_row = -1;
        int feature_index = -1;
        float distance = 0.0f;
    };
    std::vector<ArchivedMatch> candidates;
    candidates.reserve(forward.size());
    for (const std::vector<cv::DMatch>& queryCandidates : forward) {
        if (queryCandidates.empty()) continue;
        const cv::DMatch& best = queryCandidates.front();
        if (best.queryIdx < 0 || best.queryIdx >= queryDescriptors.rows ||
            best.trainIdx < 0 ||
            best.trainIdx >= archivedMapDescriptors.rows ||
            best.distance > maximumDistance) {
            continue;
        }
        const int bestFeature = archivedMapFeatures[
            static_cast<std::size_t>(best.trainIdx)];
        if (bestFeature < 0 ||
            bestFeature >= static_cast<int>(mFeatureMap.Size())) {
            continue;
        }
        const VisualFeatureLifecycleState lifecycle =
            mFeatureMap.Features()[static_cast<std::size_t>(bestFeature)].lifecycle;
        if (lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            lifecycle == VisualFeatureLifecycleState::REPLACED) {
            continue;
        }

        const cv::DMatch* competing = nullptr;
        for (std::size_t index = 1; index < queryCandidates.size(); ++index) {
            const cv::DMatch& candidate = queryCandidates[index];
            if (candidate.trainIdx < 0 ||
                candidate.trainIdx >= archivedMapDescriptors.rows) {
                continue;
            }
            if (archivedMapFeatures[static_cast<std::size_t>(candidate.trainIdx)] !=
                bestFeature) {
                competing = &candidate;
                break;
            }
        }
        if (competing &&
            best.distance >= descriptorRatio * competing->distance) {
            continue;
        }
        if (config.require_mutual_descriptor_match &&
            (best.trainIdx >= static_cast<int>(reverseBest.size()) ||
             reverseBest[static_cast<std::size_t>(best.trainIdx)] !=
                 best.queryIdx)) {
            continue;
        }
        candidates.push_back(ArchivedMatch{
            best.queryIdx, best.trainIdx, bestFeature, best.distance});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const ArchivedMatch& left, const ArchivedMatch& right) {
                  return left.distance < right.distance;
              });
    std::unordered_set<int> usedQueries;
    std::unordered_set<int> usedFeatures;
    for (const ArchivedMatch& match : candidates) {
        if (!usedQueries.insert(match.query_row).second ||
            !usedFeatures.insert(match.feature_index).second) {
            continue;
        }
        if (match.query_row < 0 ||
            match.query_row >= static_cast<int>(archiveRows.size())) {
            continue;
        }
        const int archiveIndex = archiveRows[
            static_cast<std::size_t>(match.query_row)];
        if (archiveIndex < 0 ||
            archiveIndex >= static_cast<int>(frame.features.size())) {
            continue;
        }
        output.archive_to_map_feature[static_cast<std::size_t>(archiveIndex)] =
            match.feature_index;
        output.archive_descriptor_distance[
            static_cast<std::size_t>(archiveIndex)] = match.distance;
        const ExplorationSubmapFeature& archivedFeature =
            frame.features[static_cast<std::size_t>(archiveIndex)];
        VisualTrackedFeature tracked;
        tracked.feature_index = match.feature_index;
        tracked.pixel = cv::Point2f(archivedFeature.pixel.x(),
                                    archivedFeature.pixel.y());
        tracked.octave = archivedFeature.octave;
        output.tracked_features.push_back(tracked);
        output.tracked_archive_feature_indices.push_back(archiveIndex);
    }

    output.localization.descriptor_matches =
        static_cast<int>(output.tracked_features.size());
    if (output.tracked_features.size() <
        static_cast<std::size_t>(std::max(1, minimumMatches))) {
        output.rejection_reason = "too_few_archived_descriptor_matches";
        output.localization.rejection_reason = output.rejection_reason;
        return output;
    }

    output.localization = LocalizeTrackedPixels(output.tracked_features);
    // LocalizeTrackedPixels reports the compact tracked count. Keep the
    // archived frame count visible to callers while preserving all PnP fields.
    output.localization.feature_count = static_cast<int>(frame.features.size());
    output.rejection_reason = output.localization.rejection_reason;

    if (output.localization.solved &&
        frame.camera_from_local.matrix().allFinite() &&
        output.localization.T_camera_map.matrix().allFinite()) {
        const Sophus::SE3f mapFromLocal =
            output.localization.T_camera_map.inverse() * frame.camera_from_local;
        if (mapFromLocal.matrix().allFinite()) {
            output.map_from_local = mapFromLocal;
            output.map_from_local_valid = true;
        }
    }
    return output;
}

void VisualLocalizer::RecordLifecycleEvidence(
    const std::vector<DescriptorMatch>& matches,
    const std::vector<cv::KeyPoint>& keypoints,
    const cv::Mat& queryDescriptors,
    const cv::Mat& depthMeters,
    VisualLocalizationResult* result) const {
    if (!result || !result->solved || mFeatureMap.Empty() ||
        keypoints.empty()) {
        return;
    }

    const Eigen::Matrix3f rotation = result->T_camera_map.rotationMatrix();
    const Eigen::Vector3f translation = result->T_camera_map.translation();
    if (!rotation.allFinite() || !translation.allFinite()) return;

    std::unordered_map<int, const DescriptorMatch*> matchesByFeature;
    matchesByFeature.reserve(matches.size());
    for (const DescriptorMatch& match : matches) {
        if (match.train < 0 || match.train >= static_cast<int>(mFeatureMap.Size()) ||
            match.query < 0 || match.query >= static_cast<int>(keypoints.size())) {
            continue;
        }
        // MatchDescriptors already enforces one-to-one matching. Keep the
        // lowest-distance entry if this helper is called with external data.
        const auto found = matchesByFeature.find(match.train);
        if (found == matchesByFeature.end() ||
            match.distance < found->second->distance) {
            matchesByFeature[match.train] = &match;
        }
    }

    std::vector<cv::Point3f> objectPoints;
    objectPoints.reserve(mFeatureMap.Size());
    for (const VisualFeature& feature : mFeatureMap.Features()) {
        objectPoints.emplace_back(feature.position.x(), feature.position.y(),
                                  feature.position.z());
    }
    cv::Mat rotationMat(3, 3, CV_32F);
    cv::Mat translationMat(3, 1, CV_32F);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            rotationMat.at<float>(row, column) = rotation(row, column);
        }
        translationMat.at<float>(row, 0) = translation(row);
    }
    cv::Mat rvec;
    try {
        cv::Rodrigues(rotationMat, rvec);
    } catch (const cv::Exception&) {
        return;
    }
    std::vector<cv::Point2f> projections;
    try {
        cv::projectPoints(objectPoints, rvec, translationMat, mCameraMatrix,
                          mDistortion, projections);
    } catch (const cv::Exception&) {
        return;
    }
    if (projections.size() != mFeatureMap.Size()) return;

    const float margin = mConfig.lifecycle_visibility_margin_px;
    const float width = static_cast<float>(mCamera.width);
    const float height = static_cast<float>(mCamera.height);
    const float nearbyRadius = mConfig.lifecycle_keypoint_radius_px;
    const float nearbyRadiusSquared = nearbyRadius * nearbyRadius;
    const Eigen::Vector3f cameraCenter =
        -rotation.transpose() * translation;
    const int gridCellSize = std::max(1, static_cast<int>(std::ceil(
        nearbyRadius)));
    const int gridCols = std::max(1, static_cast<int>(std::ceil(
        width / static_cast<float>(gridCellSize))));
    const int gridRows = std::max(1, static_cast<int>(std::ceil(
        height / static_cast<float>(gridCellSize))));
    std::vector<std::vector<int>> keypointGrid(
        static_cast<std::size_t>(gridCols * gridRows));
    for (std::size_t keypointIndex = 0; keypointIndex < keypoints.size();
         ++keypointIndex) {
        const cv::Point2f point = keypoints[keypointIndex].pt;
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            point.x < 0.0f || point.x >= width || point.y < 0.0f ||
            point.y >= height) {
            continue;
        }
        const int cellX = std::max(0, std::min(
            gridCols - 1, static_cast<int>(point.x / gridCellSize)));
        const int cellY = std::max(0, std::min(
            gridRows - 1, static_cast<int>(point.y / gridCellSize)));
        keypointGrid[static_cast<std::size_t>(cellY * gridCols + cellX)]
            .push_back(static_cast<int>(keypointIndex));
    }
    const auto HasNearbyKeypoint = [&](const cv::Point2f& point) {
        if (!mConfig.lifecycle_require_nearby_keypoint) return true;
        const int centerX = std::max(0, std::min(
            gridCols - 1, static_cast<int>(point.x / gridCellSize)));
        const int centerY = std::max(0, std::min(
            gridRows - 1, static_cast<int>(point.y / gridCellSize)));
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int cellX = centerX + dx;
                const int cellY = centerY + dy;
                if (cellX < 0 || cellX >= gridCols || cellY < 0 ||
                    cellY >= gridRows) {
                    continue;
                }
                const auto& bucket = keypointGrid[
                    static_cast<std::size_t>(cellY * gridCols + cellX)];
                for (const int keypointIndex : bucket) {
                    if (keypointIndex < 0 ||
                        keypointIndex >= static_cast<int>(keypoints.size())) {
                        continue;
                    }
                    const cv::Point2f delta =
                        keypoints[static_cast<std::size_t>(keypointIndex)].pt -
                        point;
                    if (delta.dot(delta) <= nearbyRadiusSquared) return true;
                }
            }
        }
        return false;
    };
    const auto HasNearbyDescriptor = [&](const cv::Point2f& point,
                                         const VisualFeature& feature) {
        if (!mConfig.lifecycle_require_nearby_keypoint ||
            queryDescriptors.empty() || queryDescriptors.type() != CV_8U ||
            queryDescriptors.cols != 32) {
            return false;
        }
        const int centerX = std::max(0, std::min(
            gridCols - 1, static_cast<int>(point.x / gridCellSize)));
        const int centerY = std::max(0, std::min(
            gridRows - 1, static_cast<int>(point.y / gridCellSize)));
        std::vector<cv::Mat> descriptorBank = feature.descriptors;
        if (descriptorBank.empty() && !feature.descriptor.empty()) {
            descriptorBank.push_back(feature.descriptor);
        }
        if (descriptorBank.empty()) {
            return false;
        }
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int cellX = centerX + dx;
                const int cellY = centerY + dy;
                if (cellX < 0 || cellX >= gridCols || cellY < 0 ||
                    cellY >= gridRows) {
                    continue;
                }
                const auto& bucket = keypointGrid[
                    static_cast<std::size_t>(cellY * gridCols + cellX)];
                for (const int keypointIndex : bucket) {
                    if (keypointIndex < 0 ||
                        keypointIndex >= queryDescriptors.rows) continue;
                    const cv::Point2f delta =
                        keypoints[static_cast<std::size_t>(keypointIndex)].pt -
                        point;
                    if (delta.dot(delta) > nearbyRadiusSquared) continue;
                    const cv::Mat queryDescriptor = queryDescriptors.row(
                        keypointIndex);
                    for (const cv::Mat& rawMapDescriptor : descriptorBank) {
                        const cv::Mat mapDescriptor = rawMapDescriptor.reshape(1, 1);
                        if (mapDescriptor.empty() || mapDescriptor.type() != CV_8U ||
                            mapDescriptor.cols != 32) continue;
                        const double distance = cv::norm(
                            queryDescriptor, mapDescriptor, cv::NORM_HAMMING);
                        if (std::isfinite(distance) &&
                            distance <= mConfig.lifecycle_max_descriptor_distance) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };
    result->lifecycle_evidence.clear();
    result->lifecycle_evidence.reserve(mFeatureMap.Size());
    for (std::size_t featureIndex = 0; featureIndex < mFeatureMap.Size();
         ++featureIndex) {
        const VisualFeature& feature = mFeatureMap.Features()[featureIndex];
        // Descriptor eligibility is fixed when the localizer is constructed.
        // This also keeps lifecycle evidence identical for primary and shadow
        // policies even if one policy retires a feature earlier in the query.
        if (featureIndex >= mFeatureDescriptorRows.size() ||
            mFeatureDescriptorRows[featureIndex] < 0) {
            continue;
        }
        const Eigen::Vector3f cameraPoint =
            rotation * feature.position + translation;
        const cv::Point2f& projection = projections[featureIndex];
        if (!cameraPoint.allFinite() || cameraPoint.z() <= 0.0f ||
            !std::isfinite(projection.x) || !std::isfinite(projection.y) ||
            projection.x < -margin || projection.x > width - 1.0f + margin ||
            projection.y < -margin || projection.y > height - 1.0f + margin) {
            continue;
        }

        // A valid projection alone is not enough evidence of visibility in a
        // sparse RGB map. If no current keypoint is nearby, the cause may be
        // occlusion, blur, scale mismatch, or an untextured surface; leave it
        // unknown so lifecycle counters do not age the feature.
        const auto found = matchesByFeature.find(static_cast<int>(featureIndex));
        if (mConfig.lifecycle_require_nearby_keypoint) {
            if (!HasNearbyKeypoint(projection) ||
                (found == matchesByFeature.end() &&
                 !HasNearbyDescriptor(projection, feature))) {
                continue;
            }
        }
        if (!depthMeters.empty() && depthMeters.type() == CV_32F) {
            const int depthX = static_cast<int>(std::lround(projection.x));
            const int depthY = static_cast<int>(std::lround(projection.y));
            if (depthX >= 0 && depthX < depthMeters.cols && depthY >= 0 &&
                depthY < depthMeters.rows) {
                const float measured = depthMeters.at<float>(depthY, depthX);
                if (std::isfinite(measured) && measured > 0.0f) {
                    const float tolerance = std::max(
                        mConfig.lifecycle_occlusion_tolerance_m,
                        mConfig.depth_relative_tolerance * measured);
                    if (cameraPoint.z() > measured + tolerance) continue;
                }
            }
        }

        VisualFeatureLifecycleEvidence evidence;
        evidence.feature_index = featureIndex;
        evidence.predicted_visible = true;
        Eigen::Vector3f currentRay = feature.position - cameraCenter;
        const float currentRayNorm = currentRay.norm();
        if (cameraCenter.allFinite() && currentRay.allFinite() &&
            std::isfinite(currentRayNorm) && currentRayNorm > 1e-6f &&
            featureIndex < mReferenceViewingRays.size() &&
            !mReferenceViewingRays[featureIndex].empty()) {
            currentRay /= currentRayNorm;
            float maximumCosine = -1.0f;
            for (const Eigen::Vector3f& referenceRay :
                 mReferenceViewingRays[featureIndex]) {
                maximumCosine = std::max(
                    maximumCosine, currentRay.dot(referenceRay));
            }
            maximumCosine = std::max(-1.0f, std::min(1.0f, maximumCosine));
            constexpr float kRadiansToDegrees =
                57.2957795130823208768f;
            const float angle = std::acos(maximumCosine) * kRadiansToDegrees;
            if (std::isfinite(angle)) {
                evidence.reference_viewpoint_known = true;
                evidence.minimum_viewpoint_angle_deg = angle;
            }
        }
        if (found != matchesByFeature.end()) {
            const cv::Point2f observed =
                keypoints[static_cast<std::size_t>(found->second->query)].pt;
            const float dx = observed.x - projection.x;
            const float dy = observed.y - projection.y;
            const float reprojectionError = std::sqrt(dx * dx + dy * dy);
            evidence.reprojection_error_px = reprojectionError;
            // A descriptor hit is lifecycle evidence only when it is also
            // geometrically compatible with the solved pose. Outliers remain
            // visible in the report through their reprojection error.
            evidence.matched = std::isfinite(reprojectionError) &&
                reprojectionError <= mConfig.ransac_reprojection_error;
            if (evidence.matched && !depthMeters.empty() &&
                depthMeters.type() == CV_32F) {
                const int depthX = static_cast<int>(std::lround(observed.x));
                const int depthY = static_cast<int>(std::lround(observed.y));
                if (depthX >= 0 && depthX < depthMeters.cols && depthY >= 0 &&
                    depthY < depthMeters.rows) {
                    const float depth = depthMeters.at<float>(depthY, depthX);
                    if (std::isfinite(depth) && depth > 0.0f) {
                        const Eigen::Vector3f observedCamera(
                            (observed.x - mCamera.cx) / mCamera.fx * depth,
                            (observed.y - mCamera.cy) / mCamera.fy * depth,
                            depth);
                        const float positionError =
                            (observedCamera - cameraPoint).norm();
                        if (std::isfinite(positionError)) {
                            evidence.position_error_m = positionError;
                        }
                    }
                }
            }
        }
        result->lifecycle_evidence.push_back(evidence);
    }
}

}  // namespace ORB_SLAM3
