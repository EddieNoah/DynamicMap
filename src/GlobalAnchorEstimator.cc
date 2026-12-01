#include "GlobalAnchorEstimator.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace ORB_SLAM3 {
namespace {

constexpr float kPi = 3.14159265358979323846f;

bool FiniteTransform(const Sophus::SE3f& transform) {
    const Eigen::Matrix4f matrix = transform.matrix();
    return matrix.allFinite();
}

float Median(std::vector<float>* values) {
    if (!values || values->empty()) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const std::size_t middle = values->size() / 2;
    std::nth_element(values->begin(), values->begin() + middle, values->end());
    const float upper = (*values)[middle];
    if (values->size() % 2 != 0) return upper;
    const float lower = *std::max_element(values->begin(),
                                          values->begin() + middle);
    return 0.5f * (lower + upper);
}

}  // namespace

const char* GlobalAnchorStateName(GlobalAnchorState state) {
    switch (state) {
        case GlobalAnchorState::UNINITIALIZED: return "UNINITIALIZED";
        case GlobalAnchorState::WARMING: return "WARMING";
        case GlobalAnchorState::STABLE: return "STABLE";
        case GlobalAnchorState::DEGRADED: return "DEGRADED";
        default: return "UNKNOWN";
    }
}

GlobalAnchorEstimator::GlobalAnchorEstimator(GlobalAnchorConfig config)
    : mConfig(config) {
    mConfig.window_size = std::max<std::size_t>(1, mConfig.window_size);
    mConfig.minimum_anchors = std::max(
        1, std::min(static_cast<int>(mConfig.window_size),
                    mConfig.minimum_anchors));
    mConfig.stable_updates = std::max(1, mConfig.stable_updates);
    mConfig.minimum_inliers = std::max(4, mConfig.minimum_inliers);
    if (!std::isfinite(mConfig.maximum_reprojection_rmse_px) ||
        mConfig.maximum_reprojection_rmse_px <= 0.0f) {
        mConfig.maximum_reprojection_rmse_px = 8.0f;
    }
    if (!std::isfinite(mConfig.maximum_translation_jump_m) ||
        mConfig.maximum_translation_jump_m <= 0.0f) {
        mConfig.maximum_translation_jump_m = 1.5f;
    }
    if (!std::isfinite(mConfig.maximum_rotation_jump_deg) ||
        mConfig.maximum_rotation_jump_deg <= 0.0f) {
        mConfig.maximum_rotation_jump_deg = 25.0f;
    }
    if (!std::isfinite(mConfig.maximum_translation_residual_m) ||
        mConfig.maximum_translation_residual_m <= 0.0f) {
        mConfig.maximum_translation_residual_m = 0.20f;
    }
    if (!std::isfinite(mConfig.maximum_rotation_residual_deg) ||
        mConfig.maximum_rotation_residual_deg <= 0.0f) {
        mConfig.maximum_rotation_residual_deg = 5.0f;
    }
    mConfig.scale_window_size = std::max<std::size_t>(
        2, mConfig.scale_window_size);
    mConfig.minimum_scale_pairs = std::max<std::size_t>(
        1, mConfig.minimum_scale_pairs);
    if (!std::isfinite(mConfig.minimum_scale_baseline_m) ||
        mConfig.minimum_scale_baseline_m <= 0.0f) {
        mConfig.minimum_scale_baseline_m = 0.50f;
    }
    if (!std::isfinite(mConfig.minimum_scale) ||
        mConfig.minimum_scale <= 0.0f) {
        mConfig.minimum_scale = 0.90f;
    }
    if (!std::isfinite(mConfig.maximum_scale) ||
        mConfig.maximum_scale <= mConfig.minimum_scale) {
        mConfig.maximum_scale = std::max(
            1.10f, mConfig.minimum_scale + 0.01f);
    }
    if (!std::isfinite(mConfig.maximum_scale_mad) ||
        mConfig.maximum_scale_mad <= 0.0f) {
        mConfig.maximum_scale_mad = 0.05f;
    }
    if (!std::isfinite(mConfig.maximum_similarity_rmse_m) ||
        mConfig.maximum_similarity_rmse_m <= 0.0f) {
        mConfig.maximum_similarity_rmse_m = 0.10f;
    }
    mConfig.reanchor_after_rejections = std::max(
        1, mConfig.reanchor_after_rejections);
    mConfig.maximum_anchor_gap_frames = std::max(
        1, mConfig.maximum_anchor_gap_frames);
    mConfig.maximum_propagation_gap_frames = std::max(
        1, mConfig.maximum_propagation_gap_frames);
}

bool GlobalAnchorEstimator::CanPropagate() const {
    const std::size_t rejectionLimit = static_cast<std::size_t>(
        std::max(2, std::min(mConfig.reanchor_after_rejections,
                             mConfig.stable_updates)));
    return mPropagationAvailable &&
           mPropagationGeneration == mGeneration &&
           !(mState == GlobalAnchorState::DEGRADED &&
             mConsecutiveRejections >= rejectionLimit) &&
           mFramesSincePropagationAnchor <=
               mConfig.maximum_propagation_gap_frames &&
           mPropagationRotation.coeffs().allFinite() &&
           mPropagationTranslation.allFinite() &&
           std::isfinite(mPropagationScale) && mPropagationScale > 0.0f;
}

void GlobalAnchorEstimator::CapturePropagationTransform() {
    if (!mHasEstimate || !mRotation.coeffs().allFinite() ||
        !mTranslation.allFinite()) {
        return;
    }
    mPropagationAvailable = true;
    mPropagationGeneration = mGeneration;
    const Sophus::SE3f mapFromLocal = SimilarityMapFromLocal();
    mPropagationRotation = Eigen::Quaternionf(mapFromLocal.rotationMatrix());
    mPropagationTranslation = mapFromLocal.translation();
    mPropagationScale = MapFromLocalScale();
    mFramesSincePropagationAnchor = 0;
}

void GlobalAnchorEstimator::InvalidatePropagationTransform() {
    mPropagationAvailable = false;
    mPropagationGeneration = mGeneration;
    mPropagationRotation = Eigen::Quaternionf::Identity();
    mPropagationTranslation = Eigen::Vector3f::Zero();
    mPropagationScale = 1.0f;
    mFramesSincePropagationAnchor = 0;
}

bool GlobalAnchorEstimator::ValidRotation(const Eigen::Matrix3f& rotation) {
    if (!rotation.allFinite()) return false;
    const float determinant = rotation.determinant();
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    return std::isfinite(determinant) &&
           std::abs(determinant - 1.0f) <= 0.05f &&
           std::isfinite(orthogonality) && orthogonality <= 0.08f;
}

float GlobalAnchorEstimator::RotationDistanceDeg(
    const Eigen::Quaternionf& left,
    const Eigen::Quaternionf& right) {
    if (!left.coeffs().allFinite() || !right.coeffs().allFinite() ||
        left.norm() <= 1e-6f || right.norm() <= 1e-6f) {
        return std::numeric_limits<float>::infinity();
    }
    Eigen::Quaternionf relative = left.conjugate() * right;
    relative.normalize();
    const float scalar = std::max(-1.0f, std::min(1.0f,
                                                   std::abs(relative.w())));
    return 2.0f * std::atan2(relative.vec().norm(), scalar) * 180.0f / kPi;
}

bool GlobalAnchorEstimator::MakeCandidate(
    const GlobalAnchorObservation& observation,
    AnchorSample* sample,
    std::string* error) const {
    if (!sample) {
        if (error) *error = "null anchor sample";
        return false;
    }
    if (observation.inliers < mConfig.minimum_inliers) {
        if (error) *error = "too_few_anchor_inliers";
        return false;
    }
    if (!std::isfinite(observation.reprojection_rmse_px) ||
        observation.reprojection_rmse_px < 0.0f ||
        observation.reprojection_rmse_px >
            mConfig.maximum_reprojection_rmse_px) {
        if (error) *error = "anchor_reprojection_quality";
        return false;
    }
    if (!FiniteTransform(observation.prior_camera_from_map) ||
        !FiniteTransform(observation.slam_camera_from_local)) {
        if (error) *error = "nonfinite_anchor_pose";
        return false;
    }

    // T_map_from_local = T_map_from_camera * T_camera_from_local.
    const Eigen::Matrix4f mapFromLocal =
        observation.prior_camera_from_map.inverse().matrix() *
        observation.slam_camera_from_local.matrix();
    const Eigen::Matrix3f rotation = mapFromLocal.block<3, 3>(0, 0);
    const Eigen::Vector3f translation = mapFromLocal.block<3, 1>(0, 3);
    if (!ValidRotation(rotation) || !translation.allFinite()) {
        if (error) *error = "invalid_anchor_transform";
        return false;
    }
    Eigen::Quaternionf quaternion(rotation);
    if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
        if (error) *error = "invalid_anchor_rotation";
        return false;
    }
    quaternion.normalize();

    sample->rotation = rotation;
    sample->translation = translation;
    sample->quaternion = quaternion;
    sample->prior_camera_center =
        observation.prior_camera_from_map.inverse().translation();
    sample->local_camera_center =
        observation.slam_camera_from_local.inverse().translation();
    if (!sample->prior_camera_center.allFinite() ||
        !sample->local_camera_center.allFinite()) {
        if (error) *error = "nonfinite_anchor_camera_center";
        return false;
    }
    const float rmse = std::max(0.25f, observation.reprojection_rmse_px);
    sample->weight = std::max(0.1f, std::min(100.0f,
                                                static_cast<float>(observation.inliers) /
                                                    rmse));
    sample->frame_index = observation.frame_index;
    sample->timestamp = observation.timestamp;
    if (error) error->clear();
    return true;
}

void GlobalAnchorEstimator::Reestimate() {
    if (mWindow.empty()) return;

    float totalWeight = 0.0f;
    Eigen::Vector3f translation = Eigen::Vector3f::Zero();
    Eigen::Vector4f quaternionSum = Eigen::Vector4f::Zero();
    const Eigen::Quaternionf reference = mWindow.front().quaternion;
    for (const AnchorSample& sample : mWindow) {
        const float weight = std::max(0.001f, sample.weight);
        totalWeight += weight;
        translation += weight * sample.translation;
        Eigen::Quaternionf quaternion = sample.quaternion;
        if (reference.dot(quaternion) < 0.0f) quaternion.coeffs() *= -1.0f;
        quaternionSum += weight * quaternion.coeffs();
    }
    if (!std::isfinite(totalWeight) || totalWeight <= 0.0f) return;
    translation /= totalWeight;
    Eigen::Quaternionf quaternion(quaternionSum[3], quaternionSum[0],
                                  quaternionSum[1], quaternionSum[2]);
    if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
        return;
    }
    quaternion.normalize();
    if (!translation.allFinite()) return;
    mTranslation = translation;
    mRotation = quaternion;

    float squaredTranslation = 0.0f;
    float squaredRotation = 0.0f;
    mTranslationCovarianceM2.setZero();
    mRotationCovarianceRad2.setZero();
    for (const AnchorSample& sample : mWindow) {
        const Eigen::Vector3f translationDelta =
            sample.translation - mTranslation;
        const float translationResidual = translationDelta.norm();
        const float rotationResidual =
            RotationDistanceDeg(mRotation, sample.quaternion);
        const float weight = std::max(0.001f, sample.weight);
        mTranslationCovarianceM2 +=
            weight * translationDelta * translationDelta.transpose();
        Eigen::Quaternionf relative =
            mRotation.conjugate() * sample.quaternion;
        if (relative.w() < 0.0f) relative.coeffs() *= -1.0f;
        relative.normalize();
        const Eigen::AngleAxisf angleAxis(relative);
        if (std::isfinite(angleAxis.angle()) && angleAxis.axis().allFinite()) {
            const Eigen::Vector3f rotationDelta =
                angleAxis.axis() * angleAxis.angle();
            mRotationCovarianceRad2 +=
                weight * rotationDelta * rotationDelta.transpose();
        }
        if (std::isfinite(translationResidual)) {
            squaredTranslation += translationResidual * translationResidual;
        }
        if (std::isfinite(rotationResidual)) {
            squaredRotation += rotationResidual * rotationResidual;
        }
    }
    mTranslationCovarianceM2 /= totalWeight;
    mRotationCovarianceRad2 /= totalWeight;
    const float count = static_cast<float>(std::max<std::size_t>(1,
                                                                  mWindow.size()));
    mTranslationRmseM = std::sqrt(std::max(0.0f, squaredTranslation / count));
    mRotationRmseDeg = std::sqrt(std::max(0.0f, squaredRotation / count));
}

void GlobalAnchorEstimator::ResetScaleEvidence() {
    mScaleWindow.clear();
    mScaleObservable = false;
    mScaleValidated = false;
    mEstimatedScale = 0.0f;
    mScaleMad = 0.0f;
    mSimilarityFitValid = false;
    mSimilarityScale = 0.0f;
    mSimilarityRmseM = 0.0f;
    mSimilarityRotation = Eigen::Quaternionf::Identity();
    mSimilarityTranslation = Eigen::Vector3f::Zero();
    mScalePairCount = 0;
    mLocalTrajectorySpanM = 0.0f;
    mPriorTrajectorySpanM = 0.0f;
}

void GlobalAnchorEstimator::ReestimateScale() {
    mScaleObservable = false;
    mScaleValidated = false;
    mEstimatedScale = 0.0f;
    mScaleMad = 0.0f;
    mScalePairCount = 0;
    mLocalTrajectorySpanM = 0.0f;
    mPriorTrajectorySpanM = 0.0f;
    mSimilarityFitValid = false;
    mSimilarityScale = 0.0f;
    mSimilarityRmseM = 0.0f;
    mSimilarityRotation = Eigen::Quaternionf::Identity();
    mSimilarityTranslation = Eigen::Vector3f::Zero();

    std::vector<float> ratios;
    for (std::size_t left = 0; left < mScaleWindow.size(); ++left) {
        for (std::size_t right = left + 1; right < mScaleWindow.size();
             ++right) {
            const float localDistance =
                (mScaleWindow[right].local_camera_center -
                 mScaleWindow[left].local_camera_center).norm();
            const float priorDistance =
                (mScaleWindow[right].prior_camera_center -
                 mScaleWindow[left].prior_camera_center).norm();
            if (!std::isfinite(localDistance) ||
                !std::isfinite(priorDistance)) {
                continue;
            }
            mLocalTrajectorySpanM = std::max(mLocalTrajectorySpanM,
                                             localDistance);
            mPriorTrajectorySpanM = std::max(mPriorTrajectorySpanM,
                                             priorDistance);
            if (localDistance < mConfig.minimum_scale_baseline_m ||
                priorDistance <= 1e-6f) {
                continue;
            }
            const float ratio = priorDistance / localDistance;
            if (std::isfinite(ratio) && ratio > 0.0f) ratios.push_back(ratio);
        }
    }

    mScalePairCount = ratios.size();
    if (mScalePairCount < mConfig.minimum_scale_pairs ||
        mLocalTrajectorySpanM < mConfig.minimum_scale_baseline_m) {
        return;
    }

    mEstimatedScale = Median(&ratios);
    if (!std::isfinite(mEstimatedScale) || mEstimatedScale <= 0.0f) return;
    std::vector<float> absoluteDeviations;
    absoluteDeviations.reserve(ratios.size());
    for (const float ratio : ratios) {
        absoluteDeviations.push_back(std::abs(ratio - mEstimatedScale));
    }
    mScaleMad = Median(&absoluteDeviations);
    if (!std::isfinite(mScaleMad)) return;

    float totalWeight = 0.0f;
    Eigen::Vector3f localCentroid = Eigen::Vector3f::Zero();
    Eigen::Vector3f priorCentroid = Eigen::Vector3f::Zero();
    Eigen::Vector4f quaternionSum = Eigen::Vector4f::Zero();
    const Eigen::Quaternionf reference = mScaleWindow.front().quaternion;
    for (const AnchorSample& sample : mScaleWindow) {
        const float weight = std::max(0.001f, sample.weight);
        totalWeight += weight;
        localCentroid += weight * sample.local_camera_center;
        priorCentroid += weight * sample.prior_camera_center;
        Eigen::Quaternionf quaternion = sample.quaternion;
        if (reference.dot(quaternion) < 0.0f) quaternion.coeffs() *= -1.0f;
        quaternionSum += weight * quaternion.coeffs();
    }
    if (std::isfinite(totalWeight) && totalWeight > 0.0f) {
        localCentroid /= totalWeight;
        priorCentroid /= totalWeight;
        Eigen::Quaternionf rotation(
            quaternionSum[3], quaternionSum[0], quaternionSum[1],
            quaternionSum[2]);
        if (rotation.coeffs().allFinite() && rotation.norm() > 1e-6f &&
            localCentroid.allFinite() && priorCentroid.allFinite()) {
            rotation.normalize();
            const Eigen::Matrix3f rotationMatrix = rotation.toRotationMatrix();
            float numerator = 0.0f;
            float denominator = 0.0f;
            for (const AnchorSample& sample : mScaleWindow) {
                const float weight = std::max(0.001f, sample.weight);
                const Eigen::Vector3f localDelta =
                    sample.local_camera_center - localCentroid;
                const Eigen::Vector3f priorDelta =
                    sample.prior_camera_center - priorCentroid;
                numerator += weight *
                    (rotationMatrix * localDelta).dot(priorDelta);
                denominator += weight * localDelta.squaredNorm();
            }
            if (std::isfinite(numerator) && std::isfinite(denominator) &&
                denominator > 1e-8f) {
                const float scale = numerator / denominator;
                const Eigen::Vector3f translation = priorCentroid -
                    scale * (rotationMatrix * localCentroid);
                if (std::isfinite(scale) && scale > 0.0f &&
                    translation.allFinite()) {
                    float squaredResidual = 0.0f;
                    std::size_t residualCount = 0;
                    for (const AnchorSample& sample : mScaleWindow) {
                        const Eigen::Vector3f residual =
                            scale * (rotationMatrix *
                                     sample.local_camera_center) +
                            translation - sample.prior_camera_center;
                        if (!residual.allFinite()) continue;
                        squaredResidual += residual.squaredNorm();
                        ++residualCount;
                    }
                    if (residualCount > 0) {
                        mSimilarityRmseM = std::sqrt(std::max(
                            0.0f, squaredResidual /
                                static_cast<float>(residualCount)));
                        mSimilarityFitValid =
                            std::isfinite(mSimilarityRmseM);
                        mSimilarityScale = scale;
                        mSimilarityRotation = rotation;
                        mSimilarityTranslation = translation;
                    }
                }
            }
        }
    }

    mScaleObservable = true;
    const float minimumAcceptedScale = mConfig.allow_pre_metric_similarity
        ? std::min(0.05f, mConfig.minimum_scale)
        : mConfig.minimum_scale;
    const float maximumAcceptedScale = mConfig.allow_pre_metric_similarity
        ? std::max(20.0f, mConfig.maximum_scale)
        : mConfig.maximum_scale;
    if (mConfig.use_similarity_scale_fit) {
        mScaleValidated = mSimilarityFitValid &&
            mSimilarityScale >= minimumAcceptedScale &&
            mSimilarityScale <= maximumAcceptedScale &&
            mSimilarityRmseM <= mConfig.maximum_similarity_rmse_m;
    } else {
        mScaleValidated = mEstimatedScale >= minimumAcceptedScale &&
                          mEstimatedScale <= maximumAcceptedScale &&
                          mScaleMad <= mConfig.maximum_scale_mad;
    }
}

void GlobalAnchorEstimator::FillUpdate(GlobalAnchorUpdate* update) const {
    if (!update) return;
    update->window_size = mWindow.size();
    update->consecutive_rejections = mConsecutiveRejections;
    update->translation_rmse_m = mTranslationRmseM;
    update->rotation_rmse_deg = mRotationRmseDeg;
    update->scale_observable = mScaleObservable;
    update->scale_validated = mScaleValidated;
    update->estimated_scale = mEstimatedScale;
    update->scale_mad = mScaleMad;
    update->similarity_fit_valid = mSimilarityFitValid;
    update->similarity_scale = mSimilarityScale;
    update->similarity_rmse_m = mSimilarityRmseM;
    update->scale_pair_count = mScalePairCount;
    update->local_trajectory_span_m = mLocalTrajectorySpanM;
    update->prior_trajectory_span_m = mPriorTrajectorySpanM;
    update->generation = mGeneration;
    update->state = mState;
}

bool GlobalAnchorEstimator::AddAnchor(
    const GlobalAnchorObservation& observation,
    GlobalAnchorUpdate* update) {
    GlobalAnchorUpdate localUpdate;
    // AddAnchor() and Tick() are mutually exclusive per input frame.  Age the
    // current anchor and last globally verified transform here as well so
    // rejected anchors do not keep either trajectory path alive forever.
    if (mFramesSinceAnchor < std::numeric_limits<int>::max()) {
        ++mFramesSinceAnchor;
    }
    if (mPropagationAvailable &&
        mFramesSincePropagationAnchor < std::numeric_limits<int>::max()) {
        ++mFramesSincePropagationAnchor;
    }
    std::string error;
    AnchorSample candidate;
    if (!MakeCandidate(observation, &candidate, &error)) {
        // Re-anchoring requires consecutive, geometrically comparable
        // alternative transforms. A malformed measurement breaks that run.
        mReanchorCandidates.clear();
        ++mConsecutiveRejections;
        localUpdate.rejected = true;
        localUpdate.rejection_reason = error;
        const std::size_t degradeAfter = static_cast<std::size_t>(
            std::max(2, std::min(mConfig.reanchor_after_rejections,
                                 mConfig.stable_updates)));
        if (mState == GlobalAnchorState::STABLE &&
            mConsecutiveRejections >= degradeAfter) {
            mState = GlobalAnchorState::DEGRADED;
            mStableStreak = 0;
            localUpdate.became_degraded = true;
        }
        FillUpdate(&localUpdate);
        if (update) *update = localUpdate;
        return false;
    }

    if (mHasEstimate) {
        localUpdate.candidate_translation_jump_m =
            (candidate.translation - mTranslation).norm();
        localUpdate.candidate_rotation_jump_deg =
            RotationDistanceDeg(mRotation, candidate.quaternion);
        const bool similarityFitConsistent =
            mConfig.allow_pre_metric_similarity &&
            mSimilarityFitValid &&
            std::isfinite(mSimilarityRmseM) &&
            mSimilarityRmseM <= mConfig.maximum_similarity_rmse_m;
        float candidateSimilarityResidual =
            std::numeric_limits<float>::infinity();
        if (similarityFitConsistent) {
            const Eigen::Vector3f predictedPrior =
                mSimilarityScale *
                    (mSimilarityRotation * candidate.local_camera_center) +
                mSimilarityTranslation;
            candidateSimilarityResidual =
                (predictedPrior - candidate.prior_camera_center).norm();
        }
        // Before a Sim(3) fit is available, translation in the rigid
        // candidate is expected to drift with the robot motion.  Rejecting it
        // against the window mean would discard the very anchors needed to
        // estimate scale.  Keep the rotation jump check, then switch to the
        // similarity residual as soon as a fit exists.
        const bool translationJumpTooLarge = similarityFitConsistent
            ? !std::isfinite(candidateSimilarityResidual) ||
                  candidateSimilarityResidual >
                      mConfig.maximum_translation_jump_m
            : (!mConfig.allow_pre_metric_similarity &&
               localUpdate.candidate_translation_jump_m >
                   mConfig.maximum_translation_jump_m);
        const bool jumpTooLarge =
            !std::isfinite(localUpdate.candidate_translation_jump_m) ||
            !std::isfinite(localUpdate.candidate_rotation_jump_deg) ||
            translationJumpTooLarge ||
            localUpdate.candidate_rotation_jump_deg >
                mConfig.maximum_rotation_jump_deg;
        // A map correction can establish a new, internally consistent bridge
        // without exceeding the much looser hard-jump bounds. Keep such a
        // candidate out of the active window until the existing repeated-
        // alternative test confirms a real coordinate change.
        const bool outsideCurrentCluster =
            mWindow.size() >=
                    static_cast<std::size_t>(mConfig.minimum_anchors) &&
            !similarityFitConsistent &&
            (!mConfig.allow_pre_metric_similarity) &&
            (localUpdate.candidate_translation_jump_m >
                 mConfig.maximum_translation_residual_m ||
             localUpdate.candidate_rotation_jump_deg >
                 mConfig.maximum_rotation_residual_deg);
        if (jumpTooLarge || outsideCurrentCluster) {
            ++mConsecutiveRejections;
            localUpdate.rejected = true;
            localUpdate.rejection_reason = jumpTooLarge
                ? "anchor_jump"
                : "anchor_coordinate_change";

            bool sameAlternative = mReanchorCandidates.empty();
            if (!mReanchorCandidates.empty()) {
                const AnchorSample& reference = mReanchorCandidates.front();
                const float translationDifference =
                    (candidate.translation - reference.translation).norm();
                const float rotationDifference = RotationDistanceDeg(
                    candidate.quaternion, reference.quaternion);
                sameAlternative = std::isfinite(translationDifference) &&
                    std::isfinite(rotationDifference) &&
                    translationDifference <=
                        mConfig.maximum_translation_residual_m &&
                    rotationDifference <=
                        mConfig.maximum_rotation_residual_deg;
            }
            if (!sameAlternative) mReanchorCandidates.clear();
            mReanchorCandidates.push_back(candidate);
            while (mReanchorCandidates.size() >
                   static_cast<std::size_t>(
                       mConfig.reanchor_after_rejections)) {
                mReanchorCandidates.pop_front();
            }
            const std::size_t degradeAfter = static_cast<std::size_t>(
                std::max(2, std::min(mConfig.reanchor_after_rejections,
                                     mConfig.stable_updates)));
            if (mState == GlobalAnchorState::STABLE &&
                mConsecutiveRejections >= degradeAfter) {
                mState = GlobalAnchorState::DEGRADED;
                mStableStreak = 0;
                localUpdate.became_degraded = true;
            }
            // Do not let a single coordinate-frame reset strand the bridge
            // forever.  A repeated alternative transform is treated as a
            // new generation and must warm up again before being used.
            if (mReanchorCandidates.size() >=
                static_cast<std::size_t>(mConfig.reanchor_after_rejections)) {
                mWindow.assign(mReanchorCandidates.begin(),
                               mReanchorCandidates.end());
                while (mWindow.size() > mConfig.window_size) {
                    mWindow.pop_front();
                }
                mReanchorCandidates.clear();
                ResetScaleEvidence();
                mScaleWindow.assign(mWindow.begin(), mWindow.end());
                while (mScaleWindow.size() > mConfig.scale_window_size) {
                    mScaleWindow.pop_front();
                }
                mHasEstimate = true;
                mState = GlobalAnchorState::WARMING;
                mStableStreak = 0;
                mConsecutiveRejections = 0;
                ++mGeneration;
                mFramesSinceAnchor = 0;
                Reestimate();
                ReestimateScale();
                // Several mutually consistent alternative anchors have
                // confirmed a revised local coordinate frame.  Its estimate
                // may still be warming for update purposes. Expose it for
                // bounded navigation only when scale and rigid residuals are
                // already valid; otherwise wait for the ordinary STABLE
                // transition below.
                const bool reanchorConsistent =
                    mWindow.size() >= static_cast<std::size_t>(
                        mConfig.minimum_anchors) &&
                    std::isfinite(mTranslationRmseM) &&
                    std::isfinite(mRotationRmseDeg) &&
                    mTranslationRmseM <=
                        mConfig.maximum_translation_residual_m &&
                    mRotationRmseDeg <=
                        mConfig.maximum_rotation_residual_deg &&
                    mScaleValidated;
                if (reanchorConsistent) {
                    CapturePropagationTransform();
                } else {
                    InvalidatePropagationTransform();
                }
                localUpdate.reset_generation = true;
                localUpdate.accepted = true;
                localUpdate.rejected = false;
                localUpdate.rejection_reason.clear();
                FillUpdate(&localUpdate);
                if (update) *update = localUpdate;
                return true;
            } else {
                FillUpdate(&localUpdate);
                if (update) *update = localUpdate;
                return false;
            }
        }
    }

    mReanchorCandidates.clear();
    const GlobalAnchorState previousState = mState;
    if (!mHasEstimate) {
        mHasEstimate = true;
        if (mGeneration == 0) ++mGeneration;
    }
    mWindow.push_back(candidate);
    while (mWindow.size() > mConfig.window_size) mWindow.pop_front();
    mScaleWindow.push_back(candidate);
    while (mScaleWindow.size() > mConfig.scale_window_size) {
        mScaleWindow.pop_front();
    }
    mConsecutiveRejections = 0;
    mFramesSinceAnchor = 0;
    Reestimate();
    ReestimateScale();

    // A new accepted anchor inside the current coordinate generation confirms
    // that the frozen propagation transform is still applicable. It may be
    // insufficient for the strict STABLE/update state (for example while
    // scale evidence is noisy), but it should reset the bounded navigation
    // age rather than expire solely because the strict state is warming.
    if (mPropagationAvailable &&
        mPropagationGeneration == mGeneration) {
        mFramesSincePropagationAnchor = 0;
    }

    const bool internallyConsistent =
        std::isfinite(mTranslationRmseM) &&
        std::isfinite(mRotationRmseDeg) &&
        mTranslationRmseM <= mConfig.maximum_translation_residual_m &&
        mRotationRmseDeg <= mConfig.maximum_rotation_residual_deg;
    const bool similarityInternallyConsistent =
        mConfig.allow_pre_metric_similarity &&
        mSimilarityFitValid && std::isfinite(mSimilarityRmseM) &&
        mSimilarityRmseM <= mConfig.maximum_similarity_rmse_m &&
        std::isfinite(mRotationRmseDeg) &&
        mRotationRmseDeg <= mConfig.maximum_rotation_residual_deg;
    if (mWindow.size() >= static_cast<std::size_t>(mConfig.minimum_anchors) &&
        (internallyConsistent || similarityInternallyConsistent) &&
        mScaleValidated) {
        ++mStableStreak;
        if (mStableStreak >= mConfig.stable_updates) {
            mState = GlobalAnchorState::STABLE;
        } else {
            mState = GlobalAnchorState::WARMING;
        }
    } else {
        mStableStreak = 0;
        mState = (previousState == GlobalAnchorState::STABLE ||
                  previousState == GlobalAnchorState::DEGRADED) &&
                         mScaleObservable && !mScaleValidated
                     ? GlobalAnchorState::DEGRADED
                     : GlobalAnchorState::WARMING;
    }

    localUpdate.accepted = true;
    localUpdate.became_stable =
        previousState != GlobalAnchorState::STABLE &&
        mState == GlobalAnchorState::STABLE;
    localUpdate.became_degraded =
        previousState == GlobalAnchorState::STABLE &&
        mState == GlobalAnchorState::DEGRADED;
    if (mState == GlobalAnchorState::STABLE) {
        CapturePropagationTransform();
    }
    FillUpdate(&localUpdate);
    if (update) *update = localUpdate;
    return true;
}

void GlobalAnchorEstimator::Tick() {
    if (mFramesSinceAnchor < std::numeric_limits<int>::max()) {
        ++mFramesSinceAnchor;
    }
    if (mPropagationAvailable &&
        mFramesSincePropagationAnchor < std::numeric_limits<int>::max()) {
        ++mFramesSincePropagationAnchor;
    }
    if (mHasEstimate && mState == GlobalAnchorState::STABLE &&
        mFramesSinceAnchor > mConfig.maximum_anchor_gap_frames) {
        mState = GlobalAnchorState::DEGRADED;
        mStableStreak = 0;
    }
}

Sophus::SE3f GlobalAnchorEstimator::MapFromLocal() const {
    if (!mHasEstimate || !mRotation.coeffs().allFinite() ||
        !mTranslation.allFinite()) {
        return Sophus::SE3f();
    }
    return Sophus::SE3f(mRotation.toRotationMatrix(), mTranslation);
}

Sophus::SE3f GlobalAnchorEstimator::SimilarityMapFromLocal() const {
    if (!mScaleValidated || !mSimilarityFitValid ||
        !mSimilarityRotation.coeffs().allFinite() ||
        !mSimilarityTranslation.allFinite()) {
        return MapFromLocal();
    }
    return Sophus::SE3f(mSimilarityRotation.toRotationMatrix(),
                        mSimilarityTranslation);
}

float GlobalAnchorEstimator::MapFromLocalScale() const {
    if (!mScaleValidated || !mSimilarityFitValid ||
        !std::isfinite(mSimilarityScale) || mSimilarityScale <= 0.0f) {
        return 1.0f;
    }
    return mSimilarityScale;
}

bool GlobalAnchorEstimator::ProvisionalSimilarityUsable() const {
    if (!mConfig.allow_pre_metric_similarity || !mHasEstimate ||
        mWindow.size() < static_cast<std::size_t>(mConfig.minimum_anchors) ||
        !mRotation.coeffs().allFinite() || mRotation.norm() <= 1e-6f ||
        !mTranslation.allFinite() ||
        !std::isfinite(mRotationRmseDeg) ||
        mRotationRmseDeg > mConfig.maximum_rotation_jump_deg ||
        !std::isfinite(mTranslationRmseM) ||
        mTranslationRmseM > mConfig.maximum_translation_jump_m) {
        return false;
    }
    if (!mSimilarityFitValid) return true;
    return std::isfinite(mSimilarityRmseM) &&
           mSimilarityRmseM <= mConfig.maximum_similarity_rmse_m &&
           std::isfinite(mSimilarityScale) && mSimilarityScale > 0.0f &&
           mSimilarityScale >= std::min(0.05f, mConfig.minimum_scale) &&
           mSimilarityScale <= std::max(20.0f, mConfig.maximum_scale) &&
           mSimilarityRotation.coeffs().allFinite() &&
           mSimilarityRotation.norm() > 1e-6f &&
           mSimilarityTranslation.allFinite();
}

Sophus::SE3f GlobalAnchorEstimator::ProvisionalSimilarityMapFromLocal() const {
    if (!ProvisionalSimilarityUsable()) return Sophus::SE3f();
    if (!mSimilarityFitValid) return MapFromLocal();
    Eigen::Quaternionf rotation = mSimilarityRotation;
    rotation.normalize();
    return Sophus::SE3f(rotation.toRotationMatrix(), mSimilarityTranslation);
}

float GlobalAnchorEstimator::ProvisionalSimilarityScale() const {
    return ProvisionalSimilarityUsable() && mSimilarityFitValid
        ? mSimilarityScale : 1.0f;
}

bool GlobalAnchorEstimator::VisualBootstrapUsable(float minimum_map_baseline_m) const {
    return mConfig.allow_pre_metric_similarity && Stable() &&
        mScaleObservable && mScaleValidated && mSimilarityFitValid &&
        mConsecutiveRejections == 0 && mFramesSinceAnchor == 0 &&
        mScalePairCount >= mConfig.minimum_scale_pairs &&
        std::isfinite(minimum_map_baseline_m) && minimum_map_baseline_m > 0.0f &&
        mPriorTrajectorySpanM >= minimum_map_baseline_m &&
        mLocalTrajectorySpanM >= mConfig.minimum_scale_baseline_m &&
        std::isfinite(mSimilarityRmseM) &&
        mSimilarityRmseM <= mConfig.maximum_similarity_rmse_m &&
        std::isfinite(mRotationRmseDeg) &&
        mRotationRmseDeg <= mConfig.maximum_rotation_residual_deg &&
        ProvisionalSimilarityUsable();
}

bool GlobalAnchorEstimator::ValidatedSimilarityTrajectoryUsable(
    int maximum_anchor_age_frames) const {
    if (maximum_anchor_age_frames < 0 || !mHasEstimate ||
        (mState != GlobalAnchorState::WARMING &&
         mState != GlobalAnchorState::STABLE) ||
        mWindow.size() < static_cast<std::size_t>(mConfig.minimum_anchors) ||
        mConsecutiveRejections != 0 ||
        mFramesSinceAnchor > maximum_anchor_age_frames ||
        !mScaleObservable || !mScaleValidated || !mSimilarityFitValid ||
        mScalePairCount < mConfig.minimum_scale_pairs ||
        !std::isfinite(mSimilarityScale) ||
        mSimilarityScale < mConfig.minimum_scale ||
        mSimilarityScale > mConfig.maximum_scale ||
        !std::isfinite(mTranslationRmseM) ||
        mTranslationRmseM > mConfig.maximum_translation_residual_m ||
        !std::isfinite(mRotationRmseDeg) ||
        mRotationRmseDeg > mConfig.maximum_rotation_residual_deg ||
        !std::isfinite(mSimilarityRmseM) ||
        mSimilarityRmseM > mConfig.maximum_similarity_rmse_m ||
        !mSimilarityRotation.coeffs().allFinite() ||
        mSimilarityRotation.norm() <= 1e-6f ||
        !mSimilarityTranslation.allFinite()) {
        return false;
    }
    return ValidRotation(mSimilarityRotation.toRotationMatrix());
}

namespace {

bool TryConvertCameraBySimilarity(
    const Sophus::SE3f& slamCameraFromLocal,
    const Sophus::SE3f& mapFromLocal,
    float scale,
    Sophus::SE3f* output) {
    if (!output || !FiniteTransform(slamCameraFromLocal) ||
        !FiniteTransform(mapFromLocal) || !std::isfinite(scale) ||
        scale <= 0.0f) {
        return false;
    }
    const Sophus::SE3f localFromCamera = slamCameraFromLocal.inverse();
    const Eigen::Matrix3f mapFromCameraRotation =
        mapFromLocal.rotationMatrix() * localFromCamera.rotationMatrix();
    const Eigen::Vector3f mapCameraCenter =
        scale * mapFromLocal.rotationMatrix() *
            localFromCamera.translation() +
        mapFromLocal.translation();
    if (!mapFromCameraRotation.allFinite() || !mapCameraCenter.allFinite()) {
        return false;
    }
    const Sophus::SE3f cameraFromMap =
        Sophus::SE3f(mapFromCameraRotation, mapCameraCenter).inverse();
    if (!FiniteTransform(cameraFromMap)) return false;
    *output = cameraFromMap;
    return true;
}

Sophus::SE3f ConvertCameraBySimilarity(
    const Sophus::SE3f& slamCameraFromLocal,
    const Sophus::SE3f& mapFromLocal,
    float scale) {
    Sophus::SE3f output;
    TryConvertCameraBySimilarity(slamCameraFromLocal, mapFromLocal, scale,
                                 &output);
    return output;
}

}  // namespace

bool GlobalAnchorEstimator::TryConvertCameraForValidatedTrajectory(
    const Sophus::SE3f& slam_camera_from_local,
    int maximum_anchor_age_frames,
    Sophus::SE3f* output) const {
    return ValidatedSimilarityTrajectoryUsable(maximum_anchor_age_frames) &&
        TryConvertCameraBySimilarity(slam_camera_from_local,
                                     SimilarityMapFromLocal(),
                                     MapFromLocalScale(), output);
}

Sophus::SE3f GlobalAnchorEstimator::ConvertCameraForValidatedTrajectory(
    const Sophus::SE3f& slam_camera_from_local,
    int maximum_anchor_age_frames) const {
    Sophus::SE3f output;
    TryConvertCameraForValidatedTrajectory(slam_camera_from_local,
                                           maximum_anchor_age_frames,
                                           &output);
    return output;
}

Sophus::SE3f GlobalAnchorEstimator::ConvertCamera(
    const Sophus::SE3f& slam_camera_from_local) const {
    if (!mHasEstimate || !FiniteTransform(slam_camera_from_local)) {
        return Sophus::SE3f();
    }
    return ConvertCameraBySimilarity(slam_camera_from_local,
                                     SimilarityMapFromLocal(),
                                     MapFromLocalScale());
}

Sophus::SE3f GlobalAnchorEstimator::ConvertCameraForPropagation(
    const Sophus::SE3f& slam_camera_from_local) const {
    if (!CanPropagate() || !FiniteTransform(slam_camera_from_local)) {
        return Sophus::SE3f();
    }
    const Sophus::SE3f propagationMapFromLocal(
        mPropagationRotation.toRotationMatrix(), mPropagationTranslation);
    return ConvertCameraBySimilarity(slam_camera_from_local,
                                     propagationMapFromLocal,
                                     mPropagationScale);
}

void GlobalAnchorEstimator::AdoptInstalledCoordinateFrame() {
    mWindow.clear();
    mScaleWindow.clear();
    mReanchorCandidates.clear();
    mHasEstimate = true;
    mRotation = Eigen::Quaternionf::Identity();
    mTranslation = Eigen::Vector3f::Zero();
    mState = GlobalAnchorState::STABLE;
    mStableStreak = mConfig.stable_updates;
    mFramesSinceAnchor = 0;
    mConsecutiveRejections = 0;
    ++mGeneration;

    // The Atlas installation is deliberately rigid in the first online
    // implementation.  Keep the bridge's scale evidence metric and
    // identity until fresh matches provide a new estimate.
    mScaleObservable = true;
    mScaleValidated = true;
    mEstimatedScale = 1.0f;
    mScaleMad = 0.0f;
    mSimilarityFitValid = true;
    mSimilarityScale = 1.0f;
    mSimilarityRmseM = 0.0f;
    mSimilarityRotation = Eigen::Quaternionf::Identity();
    mSimilarityTranslation = Eigen::Vector3f::Zero();
    mScalePairCount = 0;
    mLocalTrajectorySpanM = 0.0f;
    mPriorTrajectorySpanM = 0.0f;
    mInstalledIdentityBridge = true;
    CapturePropagationTransform();
}

void GlobalAnchorEstimator::Reset() {
    mWindow.clear();
    ResetScaleEvidence();
    mReanchorCandidates.clear();
    mHasEstimate = false;
    mInstalledIdentityBridge = false;
    mRotation = Eigen::Quaternionf::Identity();
    mTranslation = Eigen::Vector3f::Zero();
    mState = GlobalAnchorState::UNINITIALIZED;
    mStableStreak = 0;
    mFramesSinceAnchor = 0;
    mConsecutiveRejections = 0;
    ++mGeneration;
    InvalidatePropagationTransform();
    mTranslationRmseM = 0.0f;
    mRotationRmseDeg = 0.0f;
    mTranslationCovarianceM2.setZero();
    mRotationCovarianceRad2.setZero();
}

}  // namespace ORB_SLAM3
