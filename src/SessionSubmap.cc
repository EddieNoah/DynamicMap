#include "SessionSubmap.h"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

namespace ORB_SLAM3 {
namespace {

constexpr float kPi = 3.14159265358979323846f;

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

Eigen::Vector3f TransformSimilarity(const Sophus::SE3f& rigid,
                                    float scale,
                                    const Eigen::Vector3f& point) {
    return scale * (rigid.rotationMatrix() * point) + rigid.translation();
}

Eigen::Vector3f RotationVectorFrom(const Eigen::Matrix3f& base,
                                   const Eigen::Matrix3f& value) {
    Eigen::Quaternionf relative(base.transpose() * value);
    if (!relative.coeffs().allFinite() || relative.norm() <= 1e-8f) {
        return Eigen::Vector3f::Zero();
    }
    relative.normalize();
    if (relative.w() < 0.0f) relative.coeffs() *= -1.0f;
    const float sineHalf = relative.vec().norm();
    if (sineHalf <= 1e-8f) return Eigen::Vector3f::Zero();
    const float angle = 2.0f * std::atan2(sineHalf, relative.w());
    return relative.vec() * (angle / sineHalf);
}

Eigen::Matrix3f RotationFromVector(const Eigen::Vector3f& vector) {
    const float angle = vector.norm();
    if (!std::isfinite(angle) || angle <= 1e-8f) {
        return Eigen::Matrix3f::Identity();
    }
    return Eigen::AngleAxisf(angle, vector / angle).toRotationMatrix();
}

std::vector<float> NormalizedInverseVarianceWeights(
    const std::vector<float>& uncertainty,
    float floor) {
    std::vector<float> weights;
    weights.reserve(uncertainty.size());
    for (const float value : uncertainty) {
        const float bounded = std::max(floor, value);
        weights.push_back(1.0f / (bounded * bounded));
    }
    std::vector<float> ordered = weights;
    std::sort(ordered.begin(), ordered.end());
    const float median = ordered.empty()
        ? 1.0f : ordered[ordered.size() / 2];
    const float normalizer = std::max(1e-8f, median);
    for (float& weight : weights) {
        weight = std::max(0.05f, std::min(20.0f, weight / normalizer));
    }
    return weights;
}

bool SmoothVectorChain(const Eigen::MatrixXf& measurements,
                       const std::vector<float>& baseWeights,
                       const std::vector<int>& frameIndices,
                       float smoothnessWeight,
                       const Eigen::Vector3f& prior,
                       float priorWeight,
                       float huberThreshold,
                       Eigen::MatrixXf* output) {
    if (!output || measurements.rows() < 2 || measurements.cols() != 3 ||
        baseWeights.size() != static_cast<std::size_t>(measurements.rows()) ||
        frameIndices.size() !=
            static_cast<std::size_t>(measurements.rows())) {
        return false;
    }
    const int count = measurements.rows();
    Eigen::MatrixXf estimate = measurements;
    for (int iteration = 0; iteration < 4; ++iteration) {
        Eigen::MatrixXf system = Eigen::MatrixXf::Zero(count, count);
        Eigen::MatrixXf rhs = Eigen::MatrixXf::Zero(count, 3);
        for (int index = 0; index < count; ++index) {
            const float residual =
                (estimate.row(index) - measurements.row(index)).norm();
            const float robustWeight = residual > huberThreshold
                ? huberThreshold / std::max(residual, 1e-8f) : 1.0f;
            const float weight = baseWeights[static_cast<std::size_t>(index)] *
                robustWeight;
            system(index, index) += weight;
            rhs.row(index) += weight * measurements.row(index);
            if (priorWeight > 0.0f) {
                system(index, index) += priorWeight;
                rhs.row(index) += priorWeight * prior.transpose();
            }
        }
        for (int index = 1; index < count; ++index) {
            const int gap = std::max(
                1, frameIndices[static_cast<std::size_t>(index)] -
                   frameIndices[static_cast<std::size_t>(index - 1)]);
            const float weight = smoothnessWeight /
                static_cast<float>(gap);
            system(index - 1, index - 1) += weight;
            system(index, index) += weight;
            system(index - 1, index) -= weight;
            system(index, index - 1) -= weight;
        }
        Eigen::LDLT<Eigen::MatrixXf> decomposition(system);
        if (decomposition.info() != Eigen::Success) return false;
        const Eigen::MatrixXf solved = decomposition.solve(rhs);
        if (decomposition.info() != Eigen::Success || !solved.allFinite()) {
            return false;
        }
        estimate = solved;
    }
    *output = estimate;
    return true;
}

}  // namespace

SessionSubmapAccumulator::SessionSubmapAccumulator(SessionSubmapConfig config)
    : mConfig(config) {
    mConfig.maximum_observations = std::max<std::size_t>(
        1, mConfig.maximum_observations);
    mConfig.minimum_segment_observation_frames = std::max(
        1, mConfig.minimum_segment_observation_frames);
    mConfig.maximum_segment_frames = std::max(
        mConfig.minimum_segment_observation_frames,
        mConfig.maximum_segment_frames);
    if (!std::isfinite(mConfig.maximum_bridge_drift_m) ||
        mConfig.maximum_bridge_drift_m <= 0.0f) {
        mConfig.maximum_bridge_drift_m = 0.25f;
    }
    if (!std::isfinite(mConfig.maximum_bridge_drift_deg) ||
        mConfig.maximum_bridge_drift_deg <= 0.0f) {
        mConfig.maximum_bridge_drift_deg = 5.0f;
    }
    if (!std::isfinite(mConfig.maximum_bridge_scale_drift) ||
        mConfig.maximum_bridge_scale_drift <= 0.0f) {
        mConfig.maximum_bridge_scale_drift = 0.05f;
    }
    if (!std::isfinite(mConfig.maximum_bridge_translation_rmse_m) ||
        mConfig.maximum_bridge_translation_rmse_m <= 0.0f) {
        mConfig.maximum_bridge_translation_rmse_m = 0.20f;
    }
    if (!std::isfinite(mConfig.maximum_bridge_rotation_rmse_deg) ||
        mConfig.maximum_bridge_rotation_rmse_deg <= 0.0f) {
        mConfig.maximum_bridge_rotation_rmse_deg = 5.0f;
    }
    mConfig.minimum_local_anchor_updates = std::max<std::size_t>(
        2, mConfig.minimum_local_anchor_updates);
    mConfig.maximum_local_anchor_gap_frames = std::max(
        1, mConfig.maximum_local_anchor_gap_frames);
    if (!std::isfinite(mConfig.local_anchor_smoothness_weight) ||
        mConfig.local_anchor_smoothness_weight < 0.0f) {
        mConfig.local_anchor_smoothness_weight = 2.0f;
    }
    if (!std::isfinite(mConfig.local_anchor_segment_prior_weight) ||
        mConfig.local_anchor_segment_prior_weight < 0.0f) {
        mConfig.local_anchor_segment_prior_weight = 2.0f;
    }
    if (!std::isfinite(mConfig.local_anchor_huber_translation_m) ||
        mConfig.local_anchor_huber_translation_m <= 0.0f) {
        mConfig.local_anchor_huber_translation_m = 0.08f;
    }
    if (!std::isfinite(mConfig.local_anchor_huber_rotation_deg) ||
        mConfig.local_anchor_huber_rotation_deg <= 0.0f) {
        mConfig.local_anchor_huber_rotation_deg = 1.0f;
    }
    if (!std::isfinite(mConfig.maximum_local_anchor_correction_m) ||
        mConfig.maximum_local_anchor_correction_m <= 0.0f) {
        mConfig.maximum_local_anchor_correction_m = 0.25f;
    }
    if (!std::isfinite(mConfig.maximum_local_anchor_correction_deg) ||
        mConfig.maximum_local_anchor_correction_deg <= 0.0f) {
        mConfig.maximum_local_anchor_correction_deg = 3.0f;
    }
}

bool SessionSubmapAccumulator::ValidTransform(
    const Sophus::SE3f& transform) {
    const Eigen::Matrix4f matrix = transform.matrix();
    if (!matrix.allFinite()) return false;
    const Eigen::Matrix3f rotation = matrix.block<3, 3>(0, 0);
    const float determinant = rotation.determinant();
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    return std::isfinite(determinant) &&
           std::abs(determinant - 1.0f) <= 0.05f &&
           std::isfinite(orthogonality) && orthogonality <= 0.08f;
}

float SessionSubmapAccumulator::RotationDistanceDeg(
    const Sophus::SE3f& left,
    const Sophus::SE3f& right) {
    if (!ValidTransform(left) || !ValidTransform(right)) {
        return std::numeric_limits<float>::infinity();
    }
    Eigen::Quaternionf leftQuaternion(left.rotationMatrix());
    Eigen::Quaternionf rightQuaternion(right.rotationMatrix());
    leftQuaternion.normalize();
    rightQuaternion.normalize();
    Eigen::Quaternionf relative =
        leftQuaternion.conjugate() * rightQuaternion;
    relative.normalize();
    const float scalar = std::max(-1.0f, std::min(1.0f,
                                                   std::abs(relative.w())));
    return 2.0f * std::atan2(relative.vec().norm(), scalar) * 180.0f / kPi;
}

Sophus::SE3f SessionSubmapAccumulator::InterpolateTransform(
    const Sophus::SE3f& left,
    const Sophus::SE3f& right,
    float ratio) {
    const float boundedRatio = std::max(0.0f, std::min(1.0f, ratio));
    Eigen::Quaternionf leftQuaternion(left.rotationMatrix());
    Eigen::Quaternionf rightQuaternion(right.rotationMatrix());
    leftQuaternion.normalize();
    rightQuaternion.normalize();
    if (leftQuaternion.dot(rightQuaternion) < 0.0f) {
        rightQuaternion.coeffs() *= -1.0f;
    }
    Eigen::Quaternionf quaternion = leftQuaternion.slerp(
        boundedRatio, rightQuaternion);
    quaternion.normalize();
    const Eigen::Vector3f translation =
        (1.0f - boundedRatio) * left.translation() +
        boundedRatio * right.translation();
    return Sophus::SE3f(quaternion.toRotationMatrix(), translation);
}

void SessionSubmapAccumulator::AddAnchorControl(
    Segment* segment,
    const Sophus::SE3f& map_from_local,
    float map_from_local_scale,
    float translation_rmse_m,
    float rotation_rmse_deg,
    int frame_index) {
    if (!segment || frame_index < 0 || !ValidTransform(map_from_local) ||
        !std::isfinite(map_from_local_scale) ||
        map_from_local_scale <= 0.0f ||
        !std::isfinite(translation_rmse_m) || translation_rmse_m < 0.0f ||
        !std::isfinite(rotation_rmse_deg) || rotation_rmse_deg < 0.0f) {
        return;
    }
    BridgeControlPoint control;
    control.map_from_local = map_from_local;
    control.map_from_local_scale = map_from_local_scale;
    control.translation_rmse_m = translation_rmse_m;
    control.rotation_rmse_deg = rotation_rmse_deg;
    control.frame_index = frame_index;
    if (!segment->anchor_controls.empty() &&
        segment->anchor_controls.back().frame_index == frame_index) {
        segment->anchor_controls.back() = control;
        return;
    }
    segment->anchor_controls.push_back(std::move(control));
}

bool SessionSubmapAccumulator::SmoothAnchorControls(
    const Segment& segment,
    BridgeControlPointVector* controls,
    float* maximum_translation_adjustment_m,
    float* maximum_rotation_adjustment_deg) const {
    if (!controls || !maximum_translation_adjustment_m ||
        !maximum_rotation_adjustment_deg) {
        return false;
    }
    *maximum_translation_adjustment_m = 0.0f;
    *maximum_rotation_adjustment_deg = 0.0f;
    *controls = segment.anchor_controls;
    if (!mConfig.local_anchor_refinement ||
        !mConfig.local_anchor_pose_graph ||
        controls->size() < mConfig.minimum_local_anchor_updates ||
        controls->size() < 2 ||
        mConfig.local_anchor_smoothness_weight <= 0.0f) {
        return false;
    }

    const int count = static_cast<int>(controls->size());
    Eigen::MatrixXf translations(count, 3);
    Eigen::MatrixXf rotationVectors(count, 3);
    std::vector<float> translationUncertainty;
    std::vector<float> rotationUncertainty;
    std::vector<int> frameIndices;
    translationUncertainty.reserve(controls->size());
    rotationUncertainty.reserve(controls->size());
    frameIndices.reserve(controls->size());
    const Eigen::Matrix3f baseRotation =
        segment.map_from_local.rotationMatrix();
    for (int index = 0; index < count; ++index) {
        const BridgeControlPoint& control =
            (*controls)[static_cast<std::size_t>(index)];
        translations.row(index) = control.map_from_local.translation();
        rotationVectors.row(index) = RotationVectorFrom(
            baseRotation, control.map_from_local.rotationMatrix());
        translationUncertainty.push_back(control.translation_rmse_m);
        rotationUncertainty.push_back(control.rotation_rmse_deg);
        frameIndices.push_back(control.frame_index);
    }

    Eigen::MatrixXf smoothedTranslations;
    Eigen::MatrixXf smoothedRotations;
    const std::vector<float> translationWeights =
        NormalizedInverseVarianceWeights(translationUncertainty, 0.02f);
    const std::vector<float> rotationWeights =
        NormalizedInverseVarianceWeights(rotationUncertainty, 0.20f);
    if (!SmoothVectorChain(
            translations, translationWeights, frameIndices,
            mConfig.local_anchor_smoothness_weight,
            segment.map_from_local.translation(),
            mConfig.local_anchor_segment_prior_weight,
            mConfig.local_anchor_huber_translation_m,
            &smoothedTranslations) ||
        !SmoothVectorChain(
            rotationVectors, rotationWeights, frameIndices,
            mConfig.local_anchor_smoothness_weight,
            Eigen::Vector3f::Zero(),
            mConfig.local_anchor_segment_prior_weight,
            mConfig.local_anchor_huber_rotation_deg * kPi / 180.0f,
            &smoothedRotations)) {
        *controls = segment.anchor_controls;
        return false;
    }

    for (int index = 0; index < count; ++index) {
        BridgeControlPoint& control =
            (*controls)[static_cast<std::size_t>(index)];
        const Sophus::SE3f original = control.map_from_local;
        const Eigen::Vector3f translation =
            smoothedTranslations.row(index).transpose();
        const Eigen::Vector3f rotationVector =
            smoothedRotations.row(index).transpose();
        control.map_from_local = Sophus::SE3f(
            baseRotation * RotationFromVector(rotationVector), translation);
        if (!ValidTransform(control.map_from_local)) {
            *controls = segment.anchor_controls;
            return false;
        }
        const float translationAdjustment =
            (control.map_from_local.translation() -
             original.translation()).norm();
        const float rotationAdjustment = RotationDistanceDeg(
            control.map_from_local, original);
        *maximum_translation_adjustment_m = std::max(
            *maximum_translation_adjustment_m, translationAdjustment);
        *maximum_rotation_adjustment_deg = std::max(
            *maximum_rotation_adjustment_deg, rotationAdjustment);
        control.translation_rmse_m = std::max(
            control.translation_rmse_m, translationAdjustment);
        control.rotation_rmse_deg = std::max(
            control.rotation_rmse_deg, rotationAdjustment);
    }
    return true;
}

bool SessionSubmapAccumulator::RefinedBridgeForObservation(
    const Segment& segment,
    const BridgeControlPointVector& controls,
    const LocalVisualFeatureObservation& observation,
    Sophus::SE3f* map_from_local,
    float* map_from_local_scale,
    float* translation_rmse_m,
    float* rotation_rmse_deg,
    bool* correction_limited) const {
    if (!map_from_local || !map_from_local_scale ||
        !translation_rmse_m || !rotation_rmse_deg) {
        return false;
    }
    if (correction_limited) *correction_limited = false;
    *map_from_local = segment.map_from_local;
    *map_from_local_scale = segment.map_from_local_scale;
    *translation_rmse_m = segment.maximum_translation_rmse_m;
    *rotation_rmse_deg = segment.maximum_rotation_rmse_deg;
    if (!mConfig.local_anchor_refinement || observation.frame_index < 0 ||
        controls.size() < mConfig.minimum_local_anchor_updates) {
        return false;
    }

    const auto right = std::lower_bound(
        controls.begin(), controls.end(), observation.frame_index,
        [](const BridgeControlPoint& control, int frameIndex) {
            return control.frame_index < frameIndex;
        });
    const BridgeControlPoint* leftControl = nullptr;
    const BridgeControlPoint* rightControl = nullptr;
    if (right != controls.end() &&
        right->frame_index == observation.frame_index) {
        leftControl = &*right;
        rightControl = &*right;
    } else if (right == controls.begin()) {
        rightControl = &*right;
    } else if (right == controls.end()) {
        leftControl = &controls.back();
    } else {
        leftControl = &*(right - 1);
        rightControl = &*right;
    }

    if (leftControl && rightControl && leftControl != rightControl) {
        const int gap = rightControl->frame_index - leftControl->frame_index;
        if (gap <= 0 || gap > mConfig.maximum_local_anchor_gap_frames) {
            return false;
        }
        const float ratio = static_cast<float>(
            observation.frame_index - leftControl->frame_index) /
            static_cast<float>(gap);
        *map_from_local = InterpolateTransform(
            leftControl->map_from_local, rightControl->map_from_local, ratio);
        *map_from_local_scale = std::exp(
            (1.0f - ratio) * std::log(leftControl->map_from_local_scale) +
            ratio * std::log(rightControl->map_from_local_scale));
        *translation_rmse_m = std::max(
            leftControl->translation_rmse_m,
            rightControl->translation_rmse_m);
        *rotation_rmse_deg = std::max(
            leftControl->rotation_rmse_deg,
            rightControl->rotation_rmse_deg);
    } else {
        const BridgeControlPoint* nearest = leftControl
            ? leftControl : rightControl;
        if (!nearest ||
            std::abs(observation.frame_index - nearest->frame_index) >
                mConfig.maximum_local_anchor_gap_frames) {
            return false;
        }
        *map_from_local = nearest->map_from_local;
        *map_from_local_scale = nearest->map_from_local_scale;
        *translation_rmse_m = nearest->translation_rmse_m;
        *rotation_rmse_deg = nearest->rotation_rmse_deg;
    }

    if (!ValidTransform(*map_from_local) ||
        !std::isfinite(*map_from_local_scale) ||
        *map_from_local_scale <= 0.0f) {
        return false;
    }
    if (mConfig.local_anchor_pose_graph) {
        const float translationCorrection =
            (map_from_local->translation() -
             segment.map_from_local.translation()).norm();
        const float rotationCorrection = RotationDistanceDeg(
            *map_from_local, segment.map_from_local);
        float ratio = 1.0f;
        if (translationCorrection >
            mConfig.maximum_local_anchor_correction_m) {
            ratio = std::min(
                ratio, mConfig.maximum_local_anchor_correction_m /
                           translationCorrection);
        }
        if (rotationCorrection >
            mConfig.maximum_local_anchor_correction_deg) {
            ratio = std::min(
                ratio, mConfig.maximum_local_anchor_correction_deg /
                           rotationCorrection);
        }
        if (ratio < 1.0f) {
            *map_from_local = InterpolateTransform(
                segment.map_from_local, *map_from_local, ratio);
            if (correction_limited) *correction_limited = true;
        }
    }
    return ValidTransform(*map_from_local) &&
           std::isfinite(*map_from_local_scale) &&
           *map_from_local_scale > 0.0f;
}

bool SessionSubmapAccumulator::StartSegment(
    uint64_t generation,
    const Sophus::SE3f& map_from_local,
    float translation_rmse_m,
    float rotation_rmse_deg,
    int frame_index,
    bool accepted_anchor_this_frame,
    float map_from_local_scale) {
    if (!ValidTransform(map_from_local) ||
        !std::isfinite(map_from_local_scale) ||
        map_from_local_scale <= 0.0f ||
        !std::isfinite(translation_rmse_m) || translation_rmse_m < 0.0f ||
        !std::isfinite(rotation_rmse_deg) || rotation_rmse_deg < 0.0f ||
        translation_rmse_m > mConfig.maximum_bridge_translation_rmse_m ||
        rotation_rmse_deg > mConfig.maximum_bridge_rotation_rmse_deg) {
        return false;
    }
    mActiveSegment = Segment();
    mActiveSegment.generation = generation;
    mActiveSegment.segment_id = mNextSegmentId++;
    mActiveSegment.initial_map_from_local = map_from_local;
    mActiveSegment.map_from_local = map_from_local;
    mActiveSegment.initial_map_from_local_scale = map_from_local_scale;
    mActiveSegment.map_from_local_scale = map_from_local_scale;
    mActiveSegment.maximum_translation_rmse_m = translation_rmse_m;
    mActiveSegment.maximum_rotation_rmse_deg = rotation_rmse_deg;
    mActiveSegment.first_frame_index = frame_index;
    mActiveSegment.last_frame_index = frame_index;
    mActiveSegment.accepted_anchor_updates =
        accepted_anchor_this_frame ? 1u : 0u;
    if (accepted_anchor_this_frame) {
        AddAnchorControl(&mActiveSegment, map_from_local,
                         map_from_local_scale,
                         translation_rmse_m, rotation_rmse_deg,
                         frame_index);
    }
    mHasActiveSegment = true;
    ++mTotals.segments_opened;
    return true;
}

bool SessionSubmapAccumulator::UpdateBridge(
    uint64_t generation,
    bool stable,
    const Sophus::SE3f& map_from_local,
    float translation_rmse_m,
    float rotation_rmse_deg,
    int frame_index,
    bool accepted_anchor_this_frame,
    float map_from_local_scale) {
    const bool qualityUsable =
        stable && ValidTransform(map_from_local) &&
        std::isfinite(map_from_local_scale) &&
        map_from_local_scale > 0.0f &&
        std::isfinite(translation_rmse_m) && translation_rmse_m >= 0.0f &&
        std::isfinite(rotation_rmse_deg) && rotation_rmse_deg >= 0.0f &&
        translation_rmse_m <= mConfig.maximum_bridge_translation_rmse_m &&
        rotation_rmse_deg <= mConfig.maximum_bridge_rotation_rmse_deg;
    if (!qualityUsable) {
        CloseActiveSegment();
        return false;
    }
    if (!mHasActiveSegment) {
        return StartSegment(generation, map_from_local,
                            translation_rmse_m, rotation_rmse_deg,
                            frame_index, accepted_anchor_this_frame,
                            map_from_local_scale);
    }

    const bool generationChanged =
        generation != mActiveSegment.generation;
    const bool segmentTooLong =
        frame_index >= 0 && mActiveSegment.first_frame_index >= 0 &&
        frame_index - mActiveSegment.first_frame_index >=
            mConfig.maximum_segment_frames;
    const float bridgeTranslationDrift =
        (map_from_local.translation() -
         mActiveSegment.initial_map_from_local.translation()).norm();
    const float bridgeRotationDrift = RotationDistanceDeg(
        mActiveSegment.initial_map_from_local, map_from_local);
    const float bridgeScaleDrift = std::abs(std::log(
        map_from_local_scale /
        mActiveSegment.initial_map_from_local_scale));
    const bool bridgeDrifted =
        !std::isfinite(bridgeTranslationDrift) ||
        !std::isfinite(bridgeRotationDrift) ||
        !std::isfinite(bridgeScaleDrift) ||
        bridgeTranslationDrift > mConfig.maximum_bridge_drift_m ||
        bridgeRotationDrift > mConfig.maximum_bridge_drift_deg ||
        bridgeScaleDrift > mConfig.maximum_bridge_scale_drift;
    if (generationChanged || segmentTooLong || bridgeDrifted) {
        CloseActiveSegment();
        return StartSegment(generation, map_from_local,
                            translation_rmse_m, rotation_rmse_deg,
                            frame_index, accepted_anchor_this_frame,
                            map_from_local_scale);
    }

    mActiveSegment.map_from_local = map_from_local;
    mActiveSegment.map_from_local_scale = map_from_local_scale;
    mActiveSegment.maximum_translation_rmse_m = std::max(
        mActiveSegment.maximum_translation_rmse_m, translation_rmse_m);
    mActiveSegment.maximum_rotation_rmse_deg = std::max(
        mActiveSegment.maximum_rotation_rmse_deg, rotation_rmse_deg);
    mActiveSegment.last_frame_index = frame_index;
    if (accepted_anchor_this_frame) {
        ++mActiveSegment.accepted_anchor_updates;
        AddAnchorControl(&mActiveSegment, map_from_local,
                         map_from_local_scale,
                         translation_rmse_m, rotation_rmse_deg,
                         frame_index);
    }
    return true;
}

std::size_t SessionSubmapAccumulator::AddLocalObservations(
    const LocalVisualFeatureObservationVector& observations) {
    mTotals.input_observations += observations.size();
    if (!mHasActiveSegment) {
        mTotals.unanchored_observations += observations.size();
        return 0;
    }

    std::size_t accepted = 0;
    for (const LocalVisualFeatureObservation& observation : observations) {
        if (!observation.local_position.allFinite() ||
            !UsableDescriptor(observation.descriptor) ||
            (observation.frame_index < 0 &&
             !std::isfinite(observation.timestamp)) ||
            (observation.has_camera_center &&
             !observation.local_camera_center.allFinite()) ||
            (observation.has_projection_geometry &&
             (!observation.pixel.allFinite() ||
              !observation.local_from_camera_rotation.allFinite())) ||
            (observation.has_fixed_map_camera_pose &&
             (!observation.fixed_map_camera_center.allFinite() ||
              !observation.fixed_map_from_camera_rotation.allFinite())) ||
            (!std::isfinite(observation.local_position_uncertainty_m) &&
             observation.local_position_uncertainty_m != -1.0f) ||
            observation.local_position_uncertainty_m < -1.0f) {
            ++mTotals.invalid_observations;
            continue;
        }
        if (mStoredObservationCount >= mConfig.maximum_observations) {
            ++mTotals.capacity_rejections;
            continue;
        }
        LocalVisualFeatureObservation stored = observation;
        stored.descriptor = observation.descriptor.reshape(1, 1).clone();
        mActiveSegment.observations.push_back(std::move(stored));
        ++mStoredObservationCount;
        ++mTotals.stored_observations;
        ++accepted;

        bool newObservationFrame = false;
        if (observation.frame_index >= 0) {
            newObservationFrame =
                observation.frame_index !=
                mActiveSegment.last_observation_frame_index;
            mActiveSegment.last_observation_frame_index =
                observation.frame_index;
        } else if (std::isfinite(observation.timestamp)) {
            newObservationFrame =
                !std::isfinite(mActiveSegment.last_observation_timestamp) ||
                std::abs(observation.timestamp -
                         mActiveSegment.last_observation_timestamp) > 1e-6;
            mActiveSegment.last_observation_timestamp = observation.timestamp;
        }
        if (newObservationFrame) ++mActiveSegment.observation_frame_count;
    }
    return accepted;
}

void SessionSubmapAccumulator::CloseActiveSegment() {
    if (!mHasActiveSegment) return;
    if (!mActiveSegment.observations.empty()) {
        mSegments.push_back(std::move(mActiveSegment));
        ++mTotals.segments_closed;
    }
    mActiveSegment = Segment();
    mHasActiveSegment = false;
}

bool SessionSubmapAccumulator::Drain(
    VisualFeatureObservationVector* output,
    SessionSubmapReport* report) {
    if (!output) return false;
    CloseActiveSegment();
    output->clear();
    output->reserve(mStoredObservationCount);

    for (const Segment& segment : mSegments) {
        mTotals.local_anchor_control_points +=
            segment.anchor_controls.size();
        if (segment.observation_frame_count <
            mConfig.minimum_segment_observation_frames) {
            ++mTotals.segments_rejected_short;
            continue;
        }
        if (!ValidTransform(segment.map_from_local) ||
            !std::isfinite(segment.map_from_local_scale) ||
            segment.map_from_local_scale <= 0.0f ||
            !std::isfinite(segment.maximum_translation_rmse_m) ||
            !std::isfinite(segment.maximum_rotation_rmse_deg) ||
            segment.maximum_translation_rmse_m >
                mConfig.maximum_bridge_translation_rmse_m ||
            segment.maximum_rotation_rmse_deg >
                mConfig.maximum_bridge_rotation_rmse_deg) {
            ++mTotals.segments_rejected_quality;
            continue;
        }

        const std::size_t before = output->size();
        bool segmentLocallyRefined = false;
        BridgeControlPointVector refinedControls;
        float maximumTranslationSmoothing = 0.0f;
        float maximumRotationSmoothing = 0.0f;
        const bool controlsSmoothed = SmoothAnchorControls(
            segment, &refinedControls, &maximumTranslationSmoothing,
            &maximumRotationSmoothing);
        if (refinedControls.empty()) {
            refinedControls = segment.anchor_controls;
        }
        if (controlsSmoothed) {
            mTotals.local_anchor_controls_smoothed +=
                refinedControls.size();
            mTotals.maximum_local_anchor_smoothing_m = std::max(
                mTotals.maximum_local_anchor_smoothing_m,
                maximumTranslationSmoothing);
            mTotals.maximum_local_anchor_smoothing_deg = std::max(
                mTotals.maximum_local_anchor_smoothing_deg,
                maximumRotationSmoothing);
        }
        // MapPoint coordinates are snapshots from a mutable local map. Use one
        // track-level correction, as before, unless an explicit local-anchor
        // policy is enabled. The ray and camera centre below remain tied to
        // their own observation frame.
        using TrackIdentity = std::pair<uint32_t, uint64_t>;
        std::map<TrackIdentity, std::vector<int>> trackFrames;
        for (const LocalVisualFeatureObservation& local :
             segment.observations) {
            if (local.track_id != kInvalidVisualTrackId &&
                local.frame_index >= 0) {
                trackFrames[TrackIdentity(local.source_id, local.track_id)].
                    push_back(local.frame_index);
            }
        }
        for (auto& item : trackFrames) {
            std::sort(item.second.begin(), item.second.end());
        }
        for (const LocalVisualFeatureObservation& local :
             segment.observations) {
            LocalVisualFeatureObservation alignmentObservation = local;
            if (local.track_id != kInvalidVisualTrackId) {
                const auto frames = trackFrames.find(
                    TrackIdentity(local.source_id, local.track_id));
                if (frames != trackFrames.end() &&
                    !frames->second.empty()) {
                    alignmentObservation.frame_index =
                        frames->second[frames->second.size() / 2];
                }
            }
            Sophus::SE3f observationMapFromLocal = segment.map_from_local;
            float observationMapFromLocalScale =
                segment.map_from_local_scale;
            float bridgeTranslationRmseM =
                segment.maximum_translation_rmse_m;
            float bridgeRotationRmseDeg =
                segment.maximum_rotation_rmse_deg;
            bool correctionLimited = false;
            const bool usedLocalAnchor = RefinedBridgeForObservation(
                segment, refinedControls, alignmentObservation,
                &observationMapFromLocal, &observationMapFromLocalScale,
                &bridgeTranslationRmseM,
                &bridgeRotationRmseDeg, &correctionLimited);
            if (usedLocalAnchor) {
                ++mTotals.observations_using_local_anchor_controls;
                if (correctionLimited) {
                    ++mTotals.observations_local_anchor_limited;
                }
                const float translationCorrection =
                    (observationMapFromLocal.translation() -
                     segment.map_from_local.translation()).norm();
                const float rotationCorrection = RotationDistanceDeg(
                    observationMapFromLocal, segment.map_from_local);
                if (std::isfinite(translationCorrection)) {
                    mTotals.maximum_local_anchor_correction_m = std::max(
                        mTotals.maximum_local_anchor_correction_m,
                        translationCorrection);
                }
                if (std::isfinite(rotationCorrection)) {
                    mTotals.maximum_local_anchor_correction_deg = std::max(
                        mTotals.maximum_local_anchor_correction_deg,
                        rotationCorrection);
                }
                if ((std::isfinite(translationCorrection) &&
                     translationCorrection > 1e-5f) ||
                    (std::isfinite(rotationCorrection) &&
                     rotationCorrection > 1e-4f)) {
                    ++mTotals.observations_locally_refined;
                    segmentLocallyRefined = true;
                }
            } else {
                ++mTotals.observations_using_segment_transform;
            }
            const Eigen::Vector3f mapPosition = TransformSimilarity(
                observationMapFromLocal, observationMapFromLocalScale,
                local.local_position);
            if (!mapPosition.allFinite()) continue;
            VisualFeatureObservation observation;
            observation.position = mapPosition;
            if (local.has_camera_center &&
                local.local_camera_center.allFinite()) {
                Sophus::SE3f cameraMapFromLocal = segment.map_from_local;
                float cameraMapFromLocalScale =
                    segment.map_from_local_scale;
                float cameraTranslationRmseM =
                    segment.maximum_translation_rmse_m;
                float cameraRotationRmseDeg =
                    segment.maximum_rotation_rmse_deg;
                RefinedBridgeForObservation(
                    segment, refinedControls, local, &cameraMapFromLocal,
                    &cameraMapFromLocalScale,
                    &cameraTranslationRmseM, &cameraRotationRmseDeg);
                observation.camera_center = TransformSimilarity(
                    cameraMapFromLocal, cameraMapFromLocalScale,
                    local.local_camera_center);
                observation.has_camera_center =
                    observation.camera_center.allFinite();
            }
            if (local.has_projection_geometry) {
                Sophus::SE3f projectionMapFromLocal = segment.map_from_local;
                float projectionScale = segment.map_from_local_scale;
                float projectionTranslationRmseM =
                    segment.maximum_translation_rmse_m;
                float projectionRotationRmseDeg =
                    segment.maximum_rotation_rmse_deg;
                RefinedBridgeForObservation(
                    segment, refinedControls, local,
                    &projectionMapFromLocal, &projectionScale,
                    &projectionTranslationRmseM,
                    &projectionRotationRmseDeg);
                observation.pixel = local.pixel;
                observation.map_from_camera_rotation =
                    projectionMapFromLocal.rotationMatrix() *
                    local.local_from_camera_rotation;
                if (local.has_fixed_map_camera_pose) {
                    observation.camera_center =
                        local.fixed_map_camera_center;
                    observation.has_camera_center = true;
                    observation.map_from_camera_rotation =
                        local.fixed_map_from_camera_rotation;
                }
                observation.has_projection_geometry =
                    observation.pixel.allFinite() &&
                    observation.map_from_camera_rotation.allFinite();
            }
            observation.descriptor = local.descriptor.clone();
            observation.timestamp = local.timestamp;
            observation.frame_index = local.frame_index;
            observation.source_id = local.source_id;
            observation.observation_origin = local.observation_origin;
            observation.track_id = local.track_id;
            observation.bridge_generation = segment.generation;
            observation.segment_id = segment.segment_id;
            observation.anchor_age_frames = local.anchor_age_frames;
            observation.triangulation_observations =
                local.triangulation_observations;
            const float localUncertainty =
                local.local_position_uncertainty_m >= 0.0f
                    ? observationMapFromLocalScale *
                          local.local_position_uncertainty_m
                    : -1.0f;
            const float rotationRad = bridgeRotationRmseDeg *
                kPi / 180.0f;
            const float bridgeRotationUncertainty =
                observationMapFromLocalScale *
                local.local_position.norm() * rotationRad;
            observation.local_position_uncertainty_m =
                local.local_position_uncertainty_m;
            observation.bridge_translation_uncertainty_m =
                bridgeTranslationRmseM;
            observation.bridge_rotation_uncertainty_m =
                bridgeRotationUncertainty;
            observation.position_uncertainty_m =
                CombineIndependentPositionUncertaintyM(
                    CombineIndependentPositionUncertaintyM(
                        localUncertainty, bridgeTranslationRmseM),
                    bridgeRotationUncertainty);
            observation.geometry_source = local.geometry_source;
            output->push_back(std::move(observation));
        }
        if (segmentLocallyRefined) ++mTotals.segments_locally_refined;
        if (output->size() > before) {
            ++mTotals.segments_committed;
            mTotals.committed_observations += output->size() - before;
        } else {
            ++mTotals.segments_rejected_quality;
        }
    }

    mSegments.clear();
    mStoredObservationCount = 0;
    if (report) *report = mTotals;
    return true;
}

}  // namespace ORB_SLAM3
