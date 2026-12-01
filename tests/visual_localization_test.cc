#include "GlobalAnchorEstimator.h"
#include "ExplorationSubmap.h"
#include "PoseWindowOptimizer.h"
#include "ORBextractor.h"
#include "SessionSubmap.h"
#include "SparseRgbVoxelEvidence.h"
#include "VisualFeatureMap.h"
#include "VisualLocalizer.h"

#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>

namespace {

bool Check(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

cv::Mat MakeTestImage() {
    cv::Mat image(480, 640, CV_8UC1, cv::Scalar(0));
    // A deterministic textured image gives the same ORB implementation a
    // stable set of distinctive, non-coplanar feature correspondences.
    cv::RNG rng(0x5eed1234);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    for (int y = 24; y < image.rows - 24; y += 48) {
        for (int x = 24; x < image.cols - 24; x += 48) {
            cv::circle(image, cv::Point(x, y), 7, cv::Scalar(255), 2);
            cv::line(image, cv::Point(x - 12, y), cv::Point(x + 12, y),
                     cv::Scalar(0), 1);
            cv::line(image, cv::Point(x, y - 12), cv::Point(x, y + 12),
                     cv::Scalar(0), 1);
        }
    }
    return image;
}

bool NearlyEqual(float left, float right, float tolerance) {
    return std::isfinite(left) && std::isfinite(right) &&
           std::abs(left - right) <= tolerance;
}

cv::Mat MakeDescriptor(unsigned char value) {
    return cv::Mat(1, 32, CV_8U, cv::Scalar(value)).clone();
}

ORB_SLAM3::VisualFeatureObservation MakeObservation(
    const Eigen::Vector3f& position,
    const cv::Mat& descriptor,
    int frameIndex) {
    ORB_SLAM3::VisualFeatureObservation observation;
    observation.position = position;
    observation.descriptor = descriptor.clone();
    observation.frame_index = frameIndex;
    observation.timestamp = static_cast<double>(frameIndex) / 10.0;
    return observation;
}

bool MakeReferenceIndex(const ORB_SLAM3::VisualFeatureMap& map,
                       std::size_t referenceFeatureCount,
                       ORB_SLAM3::VisualKeyframeIndex* index,
                       std::string* error) {
    if (!index || map.Empty() || referenceFeatureCount == 0 ||
        referenceFeatureCount > map.Size()) {
        return false;
    }
    ORB_SLAM3::VisualKeyframeRecord record;
    record.keyframe_id = 1;
    record.timestamp = 0.0;
    record.camera_center = Eigen::Vector3f::Zero();
    record.descriptors = map.Features().front().descriptor.reshape(1, 1).clone();
    record.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecordVector records;
    records.push_back(std::move(record));
    return index->SetRecords(std::move(records), map.Size(), error,
                             map.PrefixFingerprint(map.Size()),
                             referenceFeatureCount);
}

bool MakeFullFeatureReferenceIndex(
    const ORB_SLAM3::VisualFeatureMap& map,
    ORB_SLAM3::VisualKeyframeIndex* index,
    std::string* error) {
    if (!index || map.Empty()) return false;
    ORB_SLAM3::VisualKeyframeRecord record;
    record.keyframe_id = 1;
    record.timestamp = 0.0;
    record.camera_center = Eigen::Vector3f::Zero();
    record.descriptors = cv::Mat(
        static_cast<int>(map.Size()), 32, CV_8U);
    record.feature_indices.reserve(map.Size());
    for (std::size_t featureIndex = 0;
         featureIndex < map.Size(); ++featureIndex) {
        const cv::Mat descriptor =
            map.Features()[featureIndex].descriptor.reshape(1, 1);
        if (descriptor.rows != 1 || descriptor.cols != 32 ||
            descriptor.type() != CV_8U) {
            return false;
        }
        descriptor.copyTo(record.descriptors.row(
            static_cast<int>(featureIndex)));
        record.feature_indices.push_back(
            static_cast<uint32_t>(featureIndex));
    }
    ORB_SLAM3::VisualKeyframeRecordVector records;
    records.push_back(std::move(record));
    return index->SetRecords(
        std::move(records), map.Size(), error,
        map.PrefixFingerprint(map.Size()), map.Size());
}

bool CheckPnPInformation(
    const ORB_SLAM3::VisualLocalizationResult& result,
    const ORB_SLAM3::VisualFeatureMap& map,
    const ORB_SLAM3::VisualCameraModel& camera) {
    // Independently differentiate the actual right-perturbed projection,
    // rather than repeating the implementation's analytic Jacobian/adjoint.
    std::vector<cv::Point3d> points;
    for (const auto& match : result.pnp_match_diagnostics) {
        if (!match.inlier) continue;
        const Eigen::Vector3f& point = map.Features()[match.feature_index].position;
        points.emplace_back(point.x(), point.y(), point.z());
    }
    if (!Check(result.pose_information_valid && points.size() >= 6,
               "PnP exposes finite covariance for numerical check")) return false;
    const cv::Mat K = (cv::Mat_<double>(3, 3) <<
        camera.fx, 0, camera.cx, 0, camera.fy, camera.cy, 0, 0, 1);
    const auto Project = [&](const Sophus::SE3d& pose) {
        cv::Mat R(3, 3, CV_64F), t(3, 1, CV_64F), r;
        for (int row = 0; row < 3; ++row) {
            t.at<double>(row) = pose.translation()(row);
            for (int column = 0; column < 3; ++column) {
                R.at<double>(row, column) = pose.rotationMatrix()(row, column);
            }
        }
        cv::Rodrigues(R, r);
        std::vector<cv::Point2d> projected;
        cv::projectPoints(points, r, t, K, camera.distortion, projected);
        return projected;
    };
    const Sophus::SE3d pose = result.T_camera_map.cast<double>();
    Eigen::MatrixXd jacobian(2 * points.size(), 6);
    const double epsilon = 1e-7;
    for (int column = 0; column < 6; ++column) {
        // Sophus exp is [translation, rotation]; the prior uses the reverse.
        Eigen::Matrix<double, 6, 1> tangent =
            Eigen::Matrix<double, 6, 1>::Zero();
        tangent((column + 3) % 6) = epsilon;
        const auto positive = Project(pose * Sophus::SE3d::exp(tangent));
        const auto negative = Project(pose * Sophus::SE3d::exp(-tangent));
        for (std::size_t index = 0; index < points.size(); ++index) {
            jacobian(2 * index, column) =
                (positive[index].x - negative[index].x) / (2 * epsilon);
            jacobian(2 * index + 1, column) =
                (positive[index].y - negative[index].y) / (2 * epsilon);
        }
    }
    // These synthetic observations have subpixel residuals, hence the
    // configured one-pixel variance floor is the information normalizer.
    const Eigen::Matrix<double, 6, 6> expected = jacobian.transpose() * jacobian;
    const double relativeError = (expected - result.pose_information).norm() /
        expected.norm();
    return Check(relativeError < 2e-3,
                 "PnP information matches right-perturbation projection Jacobian: " +
                     std::to_string(relativeError));
}

}  // namespace

int main() {
    bool ok = true;

    ORB_SLAM3::PoseWindowConfig poseWindowConfig;
    poseWindowConfig.window_size = 4;
    poseWindowConfig.relative_weight = 0.5f;
    ORB_SLAM3::PoseWindowOptimizer poseWindow(poseWindowConfig);
    Sophus::SE3f optimizedWindowPose;
    const Sophus::SE3f identityPose;
    ok &= Check(!poseWindow.Add(0, identityPose, identityPose, false,
                                &optimizedWindowPose),
                "pose window requires more than one frame");
    const Sophus::SE3f relativeStep(
        Eigen::Matrix3f::Identity(), Eigen::Vector3f(0.1f, 0.0f, 0.0f));
    const Sophus::SE3f noisyAbsolute(
        Eigen::Matrix3f::Identity(), Eigen::Vector3f(0.13f, 0.0f, 0.0f));
    ok &= Check(poseWindow.Add(1, noisyAbsolute, relativeStep, true,
                               &optimizedWindowPose) &&
                    optimizedWindowPose.translation().x() > 0.10f &&
                    optimizedWindowPose.translation().x() < 0.13f,
                "pose window balances absolute and relative constraints");


    // Cross-map localization follows a strict cascade. A reference result
    // that passed its own gates cannot be displaced by a numerically stronger
    // fallback result, while a rejected (even solved) pose cannot leak into
    // the navigation output.
    ORB_SLAM3::VisualLocalizationResult referenceSelectionResult;
    referenceSelectionResult.solved = true;
    referenceSelectionResult.accepted = true;
    referenceSelectionResult.inliers = 20;
    referenceSelectionResult.reprojection_rmse = 3.0f;
    referenceSelectionResult.T_camera_map = Sophus::SE3f(
        Eigen::Matrix3f::Identity(), Eigen::Vector3f(1.0f, 0.0f, 0.0f));
    ORB_SLAM3::VisualLocalizationResult fallbackSelectionResult;
    fallbackSelectionResult.solved = true;
    fallbackSelectionResult.accepted = true;
    fallbackSelectionResult.inliers = 200;
    fallbackSelectionResult.reprojection_rmse = 0.1f;
    fallbackSelectionResult.T_camera_map = Sophus::SE3f(
        Eigen::Matrix3f::Identity(), Eigen::Vector3f(2.0f, 0.0f, 0.0f));
    ORB_SLAM3::VisualLocalizationSelection localizationSelection =
        ORB_SLAM3::SelectReferenceFirstLocalization(
            referenceSelectionResult, &fallbackSelectionResult);
    ok &= Check(
        localizationSelection.source ==
                ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE &&
            localizationSelection.result == &referenceSelectionResult &&
            NearlyEqual(localizationSelection.result->T_camera_map.translation().x(),
                        1.0f, 1e-6f),
        "reference-first selection cannot be overwritten by fallback score");

    referenceSelectionResult.accepted = false;
    referenceSelectionResult.inliers = 300;
    localizationSelection = ORB_SLAM3::SelectReferenceFirstLocalization(
        referenceSelectionResult, &fallbackSelectionResult);
    ok &= Check(
        localizationSelection.source ==
                ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK &&
            localizationSelection.result == &fallbackSelectionResult &&
            NearlyEqual(localizationSelection.result->T_camera_map.translation().x(),
                        2.0f, 1e-6f),
        "accepted fallback is selected after rejected reference");

    fallbackSelectionResult.accepted = false;
    localizationSelection = ORB_SLAM3::SelectReferenceFirstLocalization(
        referenceSelectionResult, &fallbackSelectionResult);
    ok &= Check(
        localizationSelection.source ==
                ORB_SLAM3::VisualLocalizationSelectionSource::NONE &&
            localizationSelection.result == nullptr,
        "two rejected map poses produce no selected localization");
    localizationSelection = ORB_SLAM3::SelectReferenceFirstLocalization(
        referenceSelectionResult, nullptr);
    ok &= Check(localizationSelection.result == nullptr,
                "an unattempted fallback cannot produce a selected pose");

    // Evidence routing follows the selected map's feature-index namespace.
    // A reference-first cascade stays read-only until an explicit descendant
    // output is supplied; with that output, both arms write to the fallback
    // descendant so a suffix index cannot be applied to the reference map.
    ok &= Check(
        ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
            false, false,
            ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE) ==
            ORB_SLAM3::VisualLocalizationEvidenceTarget::REFERENCE,
        "ordinary localization routes reference evidence to reference map");
    ok &= Check(
        ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
            false, false,
            ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK) ==
            ORB_SLAM3::VisualLocalizationEvidenceTarget::NONE,
        "unexpected fallback source is rejected outside cascade");
    ok &= Check(
        ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
            true, false,
            ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK) ==
            ORB_SLAM3::VisualLocalizationEvidenceTarget::NONE,
        "read-only reference-first cascade drops mutation target");
    ok &= Check(
        ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
            true, true,
            ORB_SLAM3::VisualLocalizationSelectionSource::NONE) ==
            ORB_SLAM3::VisualLocalizationEvidenceTarget::NONE,
        "missing localization evidence never receives a mutation target");
    ok &= Check(
        ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
            true, true,
            ORB_SLAM3::VisualLocalizationSelectionSource::REFERENCE) ==
            ORB_SLAM3::VisualLocalizationEvidenceTarget::FALLBACK &&
            ORB_SLAM3::SelectVisualLocalizationEvidenceTarget(
                true, true,
                ORB_SLAM3::VisualLocalizationSelectionSource::FALLBACK) ==
            ORB_SLAM3::VisualLocalizationEvidenceTarget::FALLBACK,
        "explicit reference-first output routes both arms to fallback map");

    // Update A/B arms clone the reference map.  They cannot be published in
    // the same process that writes a reference-first fallback descendant,
    // because fallback-localization evidence may address appended feature
    // indices that do not exist in those reference clones.
    ok &= Check(
        !ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
            false, true, true, true, true, true),
        "ordinary update mode permits shadow outputs");
    ok &= Check(
        !ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
            true, false, true, true, true, true),
        "read-only reference-first mode has no fallback write conflict");
    ok &= Check(
        !ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
            true, true, false, false, false, false),
        "reference-first fallback update permits no shadow arms");
    ok &= Check(
        ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
            true, true, true, false, false, false) &&
            ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
                true, true, false, true, false, false) &&
            ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
                true, true, false, false, true, false) &&
            ORB_SLAM3::ReferenceFirstUpdateShadowOutputsConflict(
                true, true, false, false, false, true),
        "each reference-clone shadow arm is rejected with fallback write-back");

    // Landmark filtering must reject weak triangulation and extreme depth
    // without depending on the arbitrary global scale of a monocular map.
    ORB_SLAM3::VisualLandmarkGeometrySampleVector geometrySamples;
    for (int index = 0; index < 6; ++index) {
        ORB_SLAM3::VisualLandmarkGeometrySample sample;
        const float x = 0.2f * static_cast<float>(index);
        const float depth = 5.0f + 0.1f * static_cast<float>(index);
        sample.position = Eigen::Vector3f(x, 0.0f, depth);
        sample.camera_centers.push_back(
            Eigen::Vector3f(x - 0.1f, 0.0f, 0.0f));
        sample.camera_centers.push_back(
            Eigen::Vector3f(x + 0.1f, 0.0f, 0.0f));
        geometrySamples.push_back(std::move(sample));
    }
    ORB_SLAM3::VisualLandmarkGeometrySample distanceOutlier;
    distanceOutlier.position = Eigen::Vector3f(0.0f, 0.0f, 500.0f);
    distanceOutlier.camera_centers.push_back(
        Eigen::Vector3f(-10.0f, 0.0f, 0.0f));
    distanceOutlier.camera_centers.push_back(
        Eigen::Vector3f(10.0f, 0.0f, 0.0f));
    geometrySamples.push_back(std::move(distanceOutlier));
    ORB_SLAM3::VisualLandmarkGeometrySample lowParallax;
    lowParallax.position = Eigen::Vector3f(0.0f, 0.0f, 5.0f);
    lowParallax.camera_centers.push_back(
        Eigen::Vector3f(-0.0001f, 0.0f, 0.0f));
    lowParallax.camera_centers.push_back(
        Eigen::Vector3f(0.0001f, 0.0f, 0.0f));
    geometrySamples.push_back(std::move(lowParallax));
    ORB_SLAM3::VisualLandmarkGeometrySample singleView;
    singleView.position = Eigen::Vector3f(0.0f, 0.0f, 5.0f);
    singleView.camera_centers.push_back(Eigen::Vector3f::Zero());
    geometrySamples.push_back(std::move(singleView));
    ORB_SLAM3::VisualLandmarkGeometrySample invalidGeometry;
    invalidGeometry.position = Eigen::Vector3f(
        std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f);
    invalidGeometry.camera_centers.push_back(Eigen::Vector3f::Zero());
    invalidGeometry.camera_centers.push_back(Eigen::Vector3f::UnitX());
    geometrySamples.push_back(std::move(invalidGeometry));
    for (ORB_SLAM3::VisualLandmarkGeometrySample& sample :
         geometrySamples) {
        for (std::size_t index = 0;
             index < sample.camera_centers.size(); ++index) {
            sample.camera_group_ids.push_back(index);
        }
    }

    ORB_SLAM3::VisualLandmarkGeometryConfig geometryConfig;
    std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision>
        geometryDecisions;
    ORB_SLAM3::VisualLandmarkGeometryReport geometryReport;
    std::string geometryError;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::EvaluateLandmarkGeometry(
                    geometrySamples, geometryConfig, &geometryDecisions,
                    &geometryReport, &geometryError),
                "landmark geometry evaluation succeeds: " + geometryError);
    ok &= Check(geometryReport.accepted_landmarks == 6 &&
                    geometryReport.rejected_distance_outlier == 1 &&
                    geometryReport.rejected_insufficient_parallax == 1 &&
                    geometryReport.rejected_insufficient_observations == 1 &&
                    geometryReport.rejected_nonfinite_position == 1 &&
                    geometryReport.distance_groups_evaluated == 2 &&
                    geometryReport.distance_observations_rejected == 2,
                "landmark geometry reports each rejection reason");
    ok &= Check(
        geometryDecisions[6].rejection ==
            ORB_SLAM3::VisualLandmarkGeometryRejection::DISTANCE_OUTLIER &&
        geometryDecisions[6].median_observation_distance > 400.0f &&
        geometryDecisions[6].distance_modeled_observations == 2 &&
        geometryDecisions[6].distance_observations_rejected == 2 &&
        geometryDecisions[6].maximum_distance_to_group_limit_ratio > 1.0f &&
        geometryDecisions[7].rejection ==
            ORB_SLAM3::VisualLandmarkGeometryRejection::
                INSUFFICIENT_PARALLAX &&
        geometryDecisions[8].rejection ==
            ORB_SLAM3::VisualLandmarkGeometryRejection::
                INSUFFICIENT_OBSERVATIONS,
        "landmark geometry keeps rejection decisions per landmark");
    ok &= Check(
        std::string(ORB_SLAM3::VisualLandmarkGeometryRejectionName(
            ORB_SLAM3::VisualLandmarkGeometryRejection::DISTANCE_OUTLIER)) ==
            "distance_outlier",
        "landmark geometry exposes stable diagnostic rejection names");

    ORB_SLAM3::VisualLandmarkGeometrySampleVector scaledGeometrySamples =
        geometrySamples;
    for (ORB_SLAM3::VisualLandmarkGeometrySample& sample :
         scaledGeometrySamples) {
        sample.position *= 0.01f;
        for (Eigen::Vector3f& cameraCenter : sample.camera_centers) {
            cameraCenter *= 0.01f;
        }
    }
    std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision>
        scaledGeometryDecisions;
    ORB_SLAM3::VisualLandmarkGeometryReport scaledGeometryReport;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::EvaluateLandmarkGeometry(
                    scaledGeometrySamples, geometryConfig,
                    &scaledGeometryDecisions, &scaledGeometryReport,
                    &geometryError),
                "scaled landmark geometry evaluation succeeds: " +
                    geometryError);
    bool scaleInvariantDecisions =
        scaledGeometryDecisions.size() == geometryDecisions.size();
    for (std::size_t index = 0;
         scaleInvariantDecisions && index < geometryDecisions.size();
         ++index) {
        scaleInvariantDecisions =
            scaledGeometryDecisions[index].accepted ==
                geometryDecisions[index].accepted &&
            scaledGeometryDecisions[index].rejection ==
                geometryDecisions[index].rejection;
    }
    ok &= Check(scaleInvariantDecisions &&
                    NearlyEqual(
                        scaledGeometryReport.maximum_observation_distance,
                        0.01f * geometryReport.maximum_observation_distance,
                        1e-3f),
                "landmark geometry decisions are monocular-scale invariant");

    // A stricter experimental distance policy must be independently
    // evaluable without changing the production defaults. The last point is
    // about nine times farther than the local distribution: it passes the
    // current ratio floor of 10 and fails the strict candidate floor of 8.
    ORB_SLAM3::VisualLandmarkGeometrySampleVector policySamples;
    for (int index = 0; index < 8; ++index) {
        ORB_SLAM3::VisualLandmarkGeometrySample sample;
        sample.position = Eigen::Vector3f(
            0.0f, 0.0f, 5.0f + 0.05f * static_cast<float>(index));
        sample.camera_centers.push_back(
            Eigen::Vector3f(-0.5f, 0.0f, 0.0f));
        sample.camera_centers.push_back(
            Eigen::Vector3f(0.5f, 0.0f, 0.0f));
        sample.camera_group_ids.push_back(0);
        sample.camera_group_ids.push_back(1);
        policySamples.push_back(std::move(sample));
    }
    ORB_SLAM3::VisualLandmarkGeometrySample policyOutlier;
    policyOutlier.position = Eigen::Vector3f(0.0f, 0.0f, 45.0f);
    policyOutlier.camera_centers.push_back(
        Eigen::Vector3f(-0.5f, 0.0f, 0.0f));
    policyOutlier.camera_centers.push_back(
        Eigen::Vector3f(0.5f, 0.0f, 0.0f));
    policyOutlier.camera_group_ids.push_back(0);
    policyOutlier.camera_group_ids.push_back(1);
    policySamples.push_back(std::move(policyOutlier));

    std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision>
        currentPolicyDecisions;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::EvaluateLandmarkGeometry(
                    policySamples, geometryConfig, &currentPolicyDecisions,
                    nullptr, &geometryError),
                "current distance policy evaluation succeeds: " +
                    geometryError);
    ORB_SLAM3::VisualLandmarkGeometryConfig strictPolicyConfig =
        geometryConfig;
    strictPolicyConfig.distance_log_mad_multiplier = 2.0f;
    strictPolicyConfig.minimum_distance_outlier_ratio = 8.0f;
    std::vector<ORB_SLAM3::VisualLandmarkGeometryDecision>
        strictPolicyDecisions;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::EvaluateLandmarkGeometry(
                    policySamples, strictPolicyConfig,
                    &strictPolicyDecisions, nullptr, &geometryError),
                "strict distance policy evaluation succeeds: " +
                    geometryError);
    ok &= Check(
        currentPolicyDecisions.size() == policySamples.size() &&
        strictPolicyDecisions.size() == policySamples.size() &&
        currentPolicyDecisions.back().accepted &&
        !strictPolicyDecisions.back().accepted &&
        strictPolicyDecisions.back().rejection ==
            ORB_SLAM3::VisualLandmarkGeometryRejection::DISTANCE_OUTLIER,
        "strict distance candidate rejects a point retained by defaults");

    // State-machine hysteresis is part of the externally observable control
    // policy and is checked independently from image geometry.
    ORB_SLAM3::LocalizationStateMachine machine(
        ORB_SLAM3::LocalizationStateMachineConfig{3, 2});
    ok &= Check(machine.State() ==
                    ORB_SLAM3::VisualLocalizationState::MAP_LOCALIZATION,
                "initial state");
    ok &= Check(machine.Update(false) ==
                    ORB_SLAM3::VisualLocalizationState::DEGRADED_LOCALIZATION,
                "first failure is degraded");
    ok &= Check(machine.Update(false) ==
                    ORB_SLAM3::VisualLocalizationState::DEGRADED_LOCALIZATION,
                "second failure remains degraded");
    ok &= Check(machine.Update(false) ==
                    ORB_SLAM3::VisualLocalizationState::SLAM_FALLBACK,
                "third failure enters fallback");
    ok &= Check(machine.Update(true) ==
                    ORB_SLAM3::VisualLocalizationState::MAP_RELOCALIZATION,
                "first recovery is relocalization");
    ok &= Check(machine.Update(true) ==
                    ORB_SLAM3::VisualLocalizationState::MAP_LOCALIZATION,
                "second recovery returns to map localization");

    // A local-to-global bridge must be supported by several consistent pose
    // pairs.  One accepted PnP frame is insufficient, and one implausible
    // jump must not replace an already stable transform.
    ORB_SLAM3::GlobalAnchorConfig anchorConfig;
    anchorConfig.window_size = 5;
    anchorConfig.minimum_anchors = 3;
    anchorConfig.stable_updates = 2;
    anchorConfig.minimum_inliers = 8;
    anchorConfig.maximum_translation_jump_m = 0.4f;
    anchorConfig.maximum_rotation_jump_deg = 10.0f;
    anchorConfig.maximum_translation_residual_m = 0.1f;
    anchorConfig.maximum_rotation_residual_deg = 3.0f;
    anchorConfig.scale_window_size = 8;
    anchorConfig.minimum_scale_pairs = 1;
    anchorConfig.minimum_scale_baseline_m = 0.15f;
    anchorConfig.minimum_scale = 0.9f;
    anchorConfig.maximum_scale = 1.1f;
    anchorConfig.maximum_scale_mad = 0.05f;
    anchorConfig.reanchor_after_rejections = 3;
    anchorConfig.maximum_anchor_gap_frames = 2;
    anchorConfig.maximum_propagation_gap_frames = 5;
    ORB_SLAM3::GlobalAnchorEstimator anchorEstimator(anchorConfig);
    const Sophus::SE3f trueMapFromLocal(
        Eigen::AngleAxisf(0.12f, Eigen::Vector3f::UnitZ()).toRotationMatrix(),
        Eigen::Vector3f(1.0f, -2.0f, 0.5f));
    const auto CameraFromMap = [](
        const Sophus::SE3f& mapFromLocal,
        const Sophus::SE3f& cameraFromLocal) {
        const Eigen::Matrix4f matrix =
            cameraFromLocal.matrix() * mapFromLocal.inverse().matrix();
        return Sophus::SE3f(matrix.block<3, 3>(0, 0),
                            matrix.block<3, 1>(0, 3));
    };
    ORB_SLAM3::GlobalAnchorUpdate anchorUpdate;
    Sophus::SE3f lastLocalPose;
    for (int index = 0; index < 4; ++index) {
        lastLocalPose = Sophus::SE3f(
            Eigen::AngleAxisf(0.01f * static_cast<float>(index),
                              Eigen::Vector3f::UnitY()).toRotationMatrix(),
            Eigen::Vector3f(0.1f * static_cast<float>(index), 0.0f, 0.0f));
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = lastLocalPose;
        observation.prior_camera_from_map =
            CameraFromMap(trueMapFromLocal, lastLocalPose);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = index;
        observation.timestamp = 0.1 * static_cast<double>(index);
        ok &= Check(anchorEstimator.AddAnchor(observation, &anchorUpdate),
                    "consistent global anchor is accepted");
        if (index < 3) {
            ok &= Check(!anchorEstimator.Stable(),
                        "bridge is not exposed before multi-frame warm-up");
        }
    }
    ok &= Check(anchorEstimator.Stable(),
                "consistent multi-frame anchors stabilize bridge");
    ok &= Check(anchorEstimator.ScaleObservable() &&
                    anchorEstimator.ScaleValidated() &&
                    std::abs(anchorEstimator.EstimatedScale() - 1.0f) < 1e-4f,
                "metric camera motion validates bridge scale");
    const Sophus::SE3f estimatedMapFromLocal =
        anchorEstimator.MapFromLocal();
    ok &= Check((estimatedMapFromLocal.matrix() -
                 trueMapFromLocal.matrix()).norm() < 1e-4f,
                "bridge estimates the known local-to-map transform");
    const Sophus::SE3f expectedCameraFromMap =
        CameraFromMap(trueMapFromLocal, lastLocalPose);
    const Sophus::SE3f convertedCameraFromMap =
        anchorEstimator.ConvertCamera(lastLocalPose);
    ok &= Check((expectedCameraFromMap.matrix() -
                 convertedCameraFromMap.matrix()).norm() < 1e-4f,
                "bridge converts a local camera pose to map coordinates");

    const Sophus::SE3f jumpedMapFromLocal(
        trueMapFromLocal.rotationMatrix(),
        trueMapFromLocal.translation() + Eigen::Vector3f(5.0f, 0.0f, 0.0f));
    ORB_SLAM3::GlobalAnchorObservation jumpedObservation;
    jumpedObservation.slam_camera_from_local = lastLocalPose;
    jumpedObservation.prior_camera_from_map =
        CameraFromMap(jumpedMapFromLocal, lastLocalPose);
    jumpedObservation.inliers = 40;
    jumpedObservation.reprojection_rmse_px = 1.0f;
    jumpedObservation.frame_index = 10;
    ok &= Check(!anchorEstimator.AddAnchor(jumpedObservation, &anchorUpdate) &&
                    anchorEstimator.Stable(),
                "one anchor jump is rejected without replacing stable bridge");
    jumpedObservation.frame_index = 11;
    ok &= Check(!anchorEstimator.AddAnchor(jumpedObservation, &anchorUpdate) &&
                    anchorEstimator.State() ==
                        ORB_SLAM3::GlobalAnchorState::DEGRADED,
                "repeated anchor jumps degrade bridge");
    const uint64_t oldGeneration = anchorEstimator.Generation();
    jumpedObservation.frame_index = 12;
    ok &= Check(anchorEstimator.AddAnchor(jumpedObservation, &anchorUpdate) &&
                    anchorUpdate.reset_generation &&
                    anchorEstimator.Generation() == oldGeneration + 1 &&
                    !anchorEstimator.Stable(),
                "persistent coordinate shift starts a new bridge generation");

    // A smaller coordinate correction may be below the hard jump limit but
    // still lie outside the established rigid cluster. Repeated measurements
    // of that alternative must also start a clean scale-evidence generation.
    ORB_SLAM3::GlobalAnchorConfig correctedConfig = anchorConfig;
    correctedConfig.maximum_translation_jump_m = 2.0f;
    ORB_SLAM3::GlobalAnchorEstimator correctedEstimator(correctedConfig);
    for (int index = 0; index < 4; ++index) {
        const Sophus::SE3f localPose(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(0.1f * static_cast<float>(index), 0.0f, 0.0f));
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = localPose;
        observation.prior_camera_from_map =
            CameraFromMap(trueMapFromLocal, localPose);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 40 + index;
        correctedEstimator.AddAnchor(observation, nullptr);
    }
    ok &= Check(correctedEstimator.Stable(),
                "moderate-correction test starts from a stable bridge");
    const Sophus::SE3f correctedMapFromLocal(
        trueMapFromLocal.rotationMatrix(),
        trueMapFromLocal.translation() + Eigen::Vector3f(0.6f, 0.0f, 0.0f));
    const uint64_t correctedGeneration = correctedEstimator.Generation();
    for (int index = 0; index < 3; ++index) {
        const Sophus::SE3f localPose(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(0.2f * static_cast<float>(index), 0.0f, 0.0f));
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = localPose;
        observation.prior_camera_from_map =
            CameraFromMap(correctedMapFromLocal, localPose);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 50 + index;
        const bool accepted = correctedEstimator.AddAnchor(
            observation, &anchorUpdate);
        if (index < 2) {
            ok &= Check(!accepted &&
                            anchorUpdate.rejection_reason ==
                                "anchor_coordinate_change",
                        "one moderate correction remains tentative");
        } else {
            ok &= Check(accepted && anchorUpdate.reset_generation &&
                            correctedEstimator.Generation() ==
                                correctedGeneration + 1,
                        "persistent moderate correction starts new generation");
        }
    }

    ORB_SLAM3::GlobalAnchorEstimator gapEstimator(anchorConfig);
    for (int index = 0; index < 4; ++index) {
        const Sophus::SE3f localPose(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(0.1f * static_cast<float>(index), 0.0f, 0.0f));
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = localPose;
        observation.prior_camera_from_map =
            CameraFromMap(trueMapFromLocal, localPose);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = index;
        gapEstimator.AddAnchor(observation, nullptr);
    }
    gapEstimator.Tick();
    gapEstimator.Tick();
    ok &= Check(gapEstimator.Stable(),
                "short prior outage retains stable bridge");
    gapEstimator.Tick();
    ok &= Check(gapEstimator.State() ==
                    ORB_SLAM3::GlobalAnchorState::DEGRADED,
                "long prior outage degrades bridge before map updates");
    ok &= Check(gapEstimator.CanPropagate(),
                "degraded bridge retains a bounded navigation transform");
    const Sophus::SE3f propagatedCameraFromMap =
        gapEstimator.ConvertCameraForPropagation(lastLocalPose);
    ok &= Check((propagatedCameraFromMap.matrix() -
                 expectedCameraFromMap.matrix()).norm() < 1e-4f,
                "degraded bridge propagates the last stable transform");
    for (int index = 0;
         index < anchorConfig.maximum_propagation_gap_frames; ++index) {
        gapEstimator.Tick();
    }
    ok &= Check(!gapEstimator.CanPropagate(),
                "stale navigation transform expires at the bounded gap");

    // A bridge that has never reached STABLE must not expose its warming
    // estimate for navigation, even if it already has a finite candidate.
    ORB_SLAM3::GlobalAnchorEstimator warmingEstimator(anchorConfig);
    ORB_SLAM3::GlobalAnchorObservation warmingObservation;
    warmingObservation.slam_camera_from_local = lastLocalPose;
    warmingObservation.prior_camera_from_map = expectedCameraFromMap;
    warmingObservation.inliers = 30;
    warmingObservation.reprojection_rmse_px = 1.0f;
    warmingObservation.frame_index = 200;
    ok &= Check(warmingEstimator.AddAnchor(warmingObservation, nullptr) &&
                    warmingEstimator.Valid() &&
                    !warmingEstimator.Stable() &&
                    !warmingEstimator.CanPropagate(),
                "initial warming bridge cannot drive global pose output");

    gapEstimator.Reset();
    ok &= Check(!gapEstimator.Valid() && !gapEstimator.CanPropagate(),
                "coordinate reset invalidates propagated transform");

    // A short SE(3) window can be internally consistent while every pose pair
    // shares the same wrong trajectory scale.  Camera-centre distance ratios
    // must keep such a bridge unavailable even though its rigid residual is
    // below the ordinary threshold.
    ORB_SLAM3::GlobalAnchorConfig scaleConfig = anchorConfig;
    scaleConfig.stable_updates = 1;
    scaleConfig.maximum_translation_residual_m = 0.2f;
    scaleConfig.scale_window_size = 10;
    scaleConfig.minimum_scale_pairs = 3;
    scaleConfig.minimum_scale_baseline_m = 0.15f;
    ORB_SLAM3::GlobalAnchorEstimator wrongScaleEstimator(scaleConfig);
    const auto CameraPoseFromCenter = [](const Eigen::Vector3f& center) {
        return Sophus::SE3f(Eigen::Matrix3f::Identity(), -center);
    };
    for (int index = 0; index < 4; ++index) {
        const Eigen::Vector3f localCenter(
            0.2f * static_cast<float>(index), 0.0f, 0.0f);
        const Eigen::Vector3f priorCenter =
            Eigen::Vector3f(1.0f, -2.0f, 0.5f) + 1.25f * localCenter;
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local =
            CameraPoseFromCenter(localCenter);
        observation.prior_camera_from_map =
            CameraPoseFromCenter(priorCenter);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 20 + index;
        ok &= Check(wrongScaleEstimator.AddAnchor(observation, nullptr),
                    "wrong-scale pose pair remains a valid anchor measurement");
    }
    ok &= Check(
        wrongScaleEstimator.TranslationRmseM() <
            scaleConfig.maximum_translation_residual_m &&
            wrongScaleEstimator.ScaleObservable() &&
            std::abs(wrongScaleEstimator.EstimatedScale() - 1.25f) < 1e-4f &&
            !wrongScaleEstimator.ScaleValidated() &&
            !wrongScaleEstimator.Stable(),
        "common scale bias is rejected despite a consistent rigid window");

    ORB_SLAM3::GlobalAnchorEstimator inconsistentScaleEstimator(scaleConfig);
    const float inconsistentPriorX[] = {0.0f, 0.7f, 2.0f, 3.0f};
    for (int index = 0; index < 4; ++index) {
        const Eigen::Vector3f localCenter(static_cast<float>(index), 0.0f, 0.0f);
        const Eigen::Vector3f priorCenter =
            Eigen::Vector3f(1.0f + inconsistentPriorX[index], -2.0f, 0.5f);
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local =
            CameraPoseFromCenter(localCenter);
        observation.prior_camera_from_map =
            CameraPoseFromCenter(priorCenter);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 60 + index;
        inconsistentScaleEstimator.AddAnchor(observation, nullptr);
    }
    ok &= Check(inconsistentScaleEstimator.ScaleObservable() &&
                    std::abs(inconsistentScaleEstimator.EstimatedScale() -
                             1.0f) < 1e-4f &&
                    inconsistentScaleEstimator.ScaleMad() >
                        scaleConfig.maximum_scale_mad &&
                    !inconsistentScaleEstimator.ScaleValidated() &&
                    !inconsistentScaleEstimator.Stable(),
                "in-range median with dispersed scale evidence stays warming");

    ORB_SLAM3::GlobalAnchorConfig shortMotionConfig = scaleConfig;
    shortMotionConfig.minimum_scale_baseline_m = 0.5f;
    ORB_SLAM3::GlobalAnchorEstimator shortMotionEstimator(shortMotionConfig);
    for (int index = 0; index < 4; ++index) {
        const Eigen::Vector3f center(
            0.05f * static_cast<float>(index), 0.0f, 0.0f);
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = CameraPoseFromCenter(center);
        observation.prior_camera_from_map = CameraPoseFromCenter(
            Eigen::Vector3f(1.0f, -2.0f, 0.5f) + center);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 30 + index;
        shortMotionEstimator.AddAnchor(observation, nullptr);
    }
    ok &= Check(!shortMotionEstimator.ScaleObservable() &&
                    !shortMotionEstimator.ScaleValidated() &&
                    !shortMotionEstimator.Stable() &&
                    shortMotionEstimator.State() ==
                        ORB_SLAM3::GlobalAnchorState::WARMING,
                "insufficient motion keeps scale-dependent bridge warming");

    // Equal weighting of all pairwise ratios overstates scale dispersion when
    // the camera-centre noise is roughly constant in metres: short baselines
    // have much noisier ratios than long baselines. A single similarity fit
    // must accept a globally coherent trajectory while retaining the original
    // pairwise MAD as a diagnostic.
    ORB_SLAM3::GlobalAnchorConfig similarityConfig = scaleConfig;
    similarityConfig.window_size = 10;
    similarityConfig.scale_window_size = 10;
    similarityConfig.minimum_scale_pairs = 3;
    similarityConfig.stable_updates = 1;
    similarityConfig.maximum_similarity_rmse_m = 0.06f;
    ORB_SLAM3::GlobalAnchorConfig legacyNoisyConfig = similarityConfig;
    legacyNoisyConfig.use_similarity_scale_fit = false;
    similarityConfig.use_similarity_scale_fit = true;
    ORB_SLAM3::GlobalAnchorEstimator legacyNoisyEstimator(
        legacyNoisyConfig);
    ORB_SLAM3::GlobalAnchorEstimator similarityEstimator(similarityConfig);
    for (int index = 0; index < 10; ++index) {
        const Eigen::Vector3f localCenter(
            0.2f * static_cast<float>(index), 0.0f, 0.0f);
        const float alternatingNoise = index % 2 == 0 ? 0.04f : -0.04f;
        const Eigen::Vector3f priorCenter(
            1.0f + 1.04f * localCenter.x() + alternatingNoise,
            -2.0f, 0.5f);
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local =
            CameraPoseFromCenter(localCenter);
        observation.prior_camera_from_map =
            CameraPoseFromCenter(priorCenter);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 100 + index;
        legacyNoisyEstimator.AddAnchor(observation, nullptr);
        similarityEstimator.AddAnchor(observation, nullptr);
    }
    ok &= Check(legacyNoisyEstimator.ScaleMad() >
                    legacyNoisyConfig.maximum_scale_mad &&
                    !legacyNoisyEstimator.ScaleValidated() &&
                    !legacyNoisyEstimator.Stable(),
                "short-baseline ratio dispersion retains legacy rejection");
    ok &= Check(similarityEstimator.SimilarityFitValid() &&
                    similarityEstimator.SimilarityRmseM() < 0.06f &&
                    similarityEstimator.SimilarityScale() > 0.9f &&
                    similarityEstimator.SimilarityScale() < 1.1f &&
                    similarityEstimator.ScaleValidated() &&
                    similarityEstimator.Stable(),
                "global similarity residual validates coherent noisy scale");
    const Eigen::Vector3f scaledTestCenter(2.2f, 0.0f, 0.0f);
    const Sophus::SE3f scaledTestPose =
        CameraPoseFromCenter(scaledTestCenter);
    const Sophus::SE3f convertedScaledTestPose =
        similarityEstimator.ConvertCamera(scaledTestPose);
    const Eigen::Vector3f convertedScaledTestCenter =
        convertedScaledTestPose.inverse().translation();
    const Eigen::Vector3f expectedScaledTestCenter(
        1.0f + 1.04f * scaledTestCenter.x(), -2.0f, 0.5f);
    ok &= Check(
        std::abs(similarityEstimator.MapFromLocalScale() - 1.04f) < 0.02f &&
            (convertedScaledTestCenter - expectedScaledTestCenter).norm() <
                0.08f,
        "bridge conversion applies validated scale to the camera centre");

    // A final accepted anchor can supply the first observable scale while
    // the STABLE streak is still one update short. The trajectory-only API
    // may use this complete fit without promoting its map-update state.
    ORB_SLAM3::GlobalAnchorConfig trajectoryConfig = anchorConfig;
    trajectoryConfig.use_similarity_scale_fit = true;
    trajectoryConfig.minimum_scale_pairs = 6;
    trajectoryConfig.maximum_scale = 1.30f;
    trajectoryConfig.maximum_similarity_rmse_m = 0.06f;
    const float trajectoryScale = 1.18f;
    const auto TrajectoryAnchor = [&](int index, float mapNoiseY = 0.0f,
                                      float rotationNoiseRad = 0.0f) {
        const Eigen::Vector3f localCenter(0.2f * index, 0.0f, 0.0f);
        const Eigen::Vector3f mapCenter = trueMapFromLocal.translation() +
            trajectoryScale * trueMapFromLocal.rotationMatrix() *
                localCenter + Eigen::Vector3f(0.0f, mapNoiseY, 0.0f);
        const Eigen::Matrix3f mapFromCameraRotation =
            trueMapFromLocal.rotationMatrix() *
            Eigen::AngleAxisf(rotationNoiseRad, Eigen::Vector3f::UnitZ())
                .toRotationMatrix();
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = CameraPoseFromCenter(localCenter);
        observation.prior_camera_from_map =
            Sophus::SE3f(mapFromCameraRotation, mapCenter).inverse();
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 180 + index;
        observation.timestamp = 18.0 + 0.1 * index;
        return observation;
    };
    ORB_SLAM3::GlobalAnchorEstimator trajectoryEstimator(trajectoryConfig);
    for (int index = 0; index < 4; ++index) {
        ok &= Check(trajectoryEstimator.AddAnchor(TrajectoryAnchor(index)),
                    "trajectory similarity anchor is accepted");
        if (index < 3) {
            ok &= Check(!trajectoryEstimator
                             .ValidatedSimilarityTrajectoryUsable(3),
                        "trajectory bridge waits for observable validated scale");
        }
    }
    ok &= Check(trajectoryEstimator.ScaleValidated() &&
                    trajectoryEstimator.State() ==
                        ORB_SLAM3::GlobalAnchorState::WARMING &&
                    trajectoryEstimator.ValidatedSimilarityTrajectoryUsable(0) &&
                    !trajectoryEstimator.Stable() &&
                    !trajectoryEstimator.CanPropagate(),
                "validated warming fit supports trajectory only");
    const Eigen::Vector3f trajectoryTestCenter(2.0f, 1.0f, 0.3f);
    const Sophus::SE3f trajectoryTestPose =
        CameraPoseFromCenter(trajectoryTestCenter);
    const Sophus::SE3f trajectoryConverted =
        trajectoryEstimator.ConvertCameraForValidatedTrajectory(
            trajectoryTestPose, 3);
    const Sophus::SE3f trajectoryExpected = Sophus::SE3f(
        trueMapFromLocal.rotationMatrix(), trueMapFromLocal.translation() +
            trajectoryScale * trueMapFromLocal.rotationMatrix() *
                trajectoryTestCenter).inverse();
    Sophus::SE3f trajectoryTryConverted;
    ok &= Check(trajectoryEstimator.TryConvertCameraForValidatedTrajectory(
                    trajectoryTestPose, 3, &trajectoryTryConverted) &&
                    (trajectoryTryConverted.matrix() -
                     trajectoryExpected.matrix()).norm() < 1e-4f &&
                    (trajectoryConverted.matrix() - trajectoryExpected.matrix())
                        .norm() < 1e-4f &&
                    !trajectoryEstimator.Stable() &&
                    !trajectoryEstimator.CanPropagate(),
                "trajectory conversion applies scale without granting stability");
    Sophus::SE3f nonfiniteTrajectoryPose = trajectoryTestPose;
    nonfiniteTrajectoryPose.translation().x() =
        std::numeric_limits<float>::quiet_NaN();
    Sophus::SE3f failedTrajectoryOutput = trajectoryExpected;
    ok &= Check(!trajectoryEstimator.TryConvertCameraForValidatedTrajectory(
                    nonfiniteTrajectoryPose, 3, &failedTrajectoryOutput) &&
                    (failedTrajectoryOutput.matrix() -
                     trajectoryExpected.matrix()).norm() < 1e-6f &&
                    (trajectoryEstimator.ConvertCameraForValidatedTrajectory(
                     nonfiniteTrajectoryPose, 3).matrix() -
                 Eigen::Matrix4f::Identity()).norm() < 1e-6f,
                "trajectory conversion refuses a nonfinite local camera pose");
    const Sophus::SE3f overflowingTrajectoryPose = CameraPoseFromCenter(
        Eigen::Vector3f(std::numeric_limits<float>::max() * 0.99f,
                        0.0f, 0.0f));
    ok &= Check(overflowingTrajectoryPose.matrix().allFinite() &&
                    !trajectoryEstimator.TryConvertCameraForValidatedTrajectory(
                        overflowingTrajectoryPose, 3, &failedTrajectoryOutput) &&
                    (failedTrajectoryOutput.matrix() -
                     trajectoryExpected.matrix()).norm() < 1e-6f &&
                    !trajectoryEstimator.TryConvertCameraForValidatedTrajectory(
                        trajectoryTestPose, 3, nullptr),
                "finite-input overflow and null output return explicit failure");

    ORB_SLAM3::GlobalAnchorEstimator identityTrajectoryEstimator(
        trajectoryConfig);
    ORB_SLAM3::GlobalAnchorConfig bootstrapConfig = trajectoryConfig;
    bootstrapConfig.allow_pre_metric_similarity = true;
    bootstrapConfig.minimum_scale_baseline_m = 0.01f;
    bootstrapConfig.minimum_anchors = 5;
    bootstrapConfig.stable_updates = 2;
    bootstrapConfig.window_size = 8;
    ORB_SLAM3::GlobalAnchorEstimator bootstrapEstimator(bootstrapConfig);
    for (int i = 0; i < 8; ++i) {
        ORB_SLAM3::GlobalAnchorObservation anchor;
        anchor.frame_index = i;
        anchor.timestamp = 0.1 * i;
        anchor.inliers = 40;
        anchor.reprojection_rmse_px = 1;
        anchor.slam_camera_from_local = CameraPoseFromCenter(
            Eigen::Vector3f(0.02f * i, 0, 0));
        anchor.prior_camera_from_map = CameraPoseFromCenter(
            Eigen::Vector3f(1 + 0.16f * i, -2, 0));
        bootstrapEstimator.AddAnchor(anchor);
        if (i < 3)
            ok &= Check(!bootstrapEstimator.VisualBootstrapUsable(),
                        "few anchors cannot bootstrap visual factors");
    }
    ok &= Check(bootstrapEstimator.VisualBootstrapUsable() &&
                    std::abs(bootstrapEstimator.ProvisionalSimilarityScale() - 8.f) < 1e-3f,
                "bootstrap observes nonmetric scale from independent moving cameras");
    ok &= Check(!bootstrapEstimator.VisualBootstrapUsable(2.f),
                "bootstrap requires baseline in measured map units");
    bootstrapEstimator.Reset();
    ok &= Check(!bootstrapEstimator.VisualBootstrapUsable(),
                "bootstrap cannot cross coordinate resets");
    for (int index = 0; index < 4; ++index) {
        ORB_SLAM3::GlobalAnchorObservation observation = TrajectoryAnchor(index);
        observation.prior_camera_from_map = observation.slam_camera_from_local;
        identityTrajectoryEstimator.AddAnchor(observation);
    }
    Sophus::SE3f identityTrajectoryOutput = trajectoryExpected;
    ok &= Check(identityTrajectoryEstimator.TryConvertCameraForValidatedTrajectory(
                    Sophus::SE3f(), 0, &identityTrajectoryOutput) &&
                    (identityTrajectoryOutput.matrix() -
                     Eigen::Matrix4f::Identity()).norm() < 1e-6f,
                "valid identity map camera pose is reported as conversion success");

    ORB_SLAM3::GlobalAnchorEstimator rejectedTrajectoryEstimator =
        trajectoryEstimator;
    ORB_SLAM3::GlobalAnchorObservation rejectedTrajectoryAnchor =
        TrajectoryAnchor(4);
    rejectedTrajectoryAnchor.inliers = 0;
    ok &= Check(!rejectedTrajectoryEstimator.AddAnchor(
                    rejectedTrajectoryAnchor) &&
                    rejectedTrajectoryEstimator.FramesSinceAnchor() == 1 &&
                    rejectedTrajectoryEstimator.ScaleValidated() &&
                    !rejectedTrajectoryEstimator
                         .ValidatedSimilarityTrajectoryUsable(3),
                "rejected anchors age and invalidate the temporary trajectory fit");
    for (int age = 1; age <= 3; ++age) {
        trajectoryEstimator.Tick();
        ok &= Check(trajectoryEstimator.FramesSinceAnchor() == age &&
                        trajectoryEstimator
                            .ValidatedSimilarityTrajectoryUsable(3) &&
                        !trajectoryEstimator
                             .ValidatedSimilarityTrajectoryUsable(0),
                    "warming trajectory fit remains usable only within anchor age");
    }
    trajectoryEstimator.Tick();
    ok &= Check(!trajectoryEstimator.ValidatedSimilarityTrajectoryUsable(3) &&
                    !trajectoryEstimator.ValidatedSimilarityTrajectoryUsable(-1) &&
                    !trajectoryEstimator.TryConvertCameraForValidatedTrajectory(
                        trajectoryTestPose, 3, &failedTrajectoryOutput) &&
                    (failedTrajectoryOutput.matrix() -
                     trajectoryExpected.matrix()).norm() < 1e-6f &&
                    (trajectoryEstimator.ConvertCameraForValidatedTrajectory(
                         trajectoryTestPose, 3).matrix() -
                     Eigen::Matrix4f::Identity()).norm() < 1e-6f,
                "expired trajectory fit cannot restart a global trajectory chain");
    ok &= Check(trajectoryEstimator.AddAnchor(TrajectoryAnchor(4)) &&
                    trajectoryEstimator.FramesSinceAnchor() == 0 &&
                    trajectoryEstimator.ValidatedSimilarityTrajectoryUsable(0),
                "fresh accepted anchor renews the bounded trajectory fit");
    trajectoryEstimator.Reset();
    ok &= Check(!trajectoryEstimator.ValidatedSimilarityTrajectoryUsable(90),
                "coordinate reset invalidates the temporary trajectory bridge");
    trajectoryEstimator.AdoptInstalledCoordinateFrame();
    ok &= Check(!trajectoryEstimator.ValidatedSimilarityTrajectoryUsable(90),
                "installed identity is not a newly anchored trajectory fit");

    // A legacy pairwise policy can validate scale despite a poor full fit.
    // The trajectory gate independently requires the strict similarity RMSE.
    ORB_SLAM3::GlobalAnchorConfig poorFitConfig = trajectoryConfig;
    poorFitConfig.use_similarity_scale_fit = false;
    poorFitConfig.maximum_similarity_rmse_m = 0.01f;
    ORB_SLAM3::GlobalAnchorEstimator poorFitEstimator(poorFitConfig);
    for (int index = 0; index < 4; ++index) {
        poorFitEstimator.AddAnchor(TrajectoryAnchor(
            index, index % 2 == 0 ? 0.03f : -0.03f));
    }
    ok &= Check(poorFitEstimator.ScaleValidated() &&
                    poorFitEstimator.SimilarityRmseM() >
                        poorFitConfig.maximum_similarity_rmse_m &&
                    !poorFitEstimator.ValidatedSimilarityTrajectoryUsable(3),
                "pairwise scale validation cannot bypass trajectory fit quality");

    ORB_SLAM3::GlobalAnchorConfig poorRigidConfig = trajectoryConfig;
    poorRigidConfig.allow_pre_metric_similarity = true;
    poorRigidConfig.maximum_translation_residual_m = 0.005f;
    ORB_SLAM3::GlobalAnchorEstimator poorRigidEstimator(poorRigidConfig);
    ORB_SLAM3::GlobalAnchorConfig poorRotationConfig = trajectoryConfig;
    poorRotationConfig.allow_pre_metric_similarity = true;
    poorRotationConfig.maximum_rotation_residual_deg = 1.0f;
    ORB_SLAM3::GlobalAnchorEstimator poorRotationEstimator(poorRotationConfig);
    for (int index = 0; index < 4; ++index) {
        poorRigidEstimator.AddAnchor(TrajectoryAnchor(index));
        poorRotationEstimator.AddAnchor(TrajectoryAnchor(
            index, 0.0f, index % 2 == 0 ? 0.07f : -0.07f));
    }
    ok &= Check(poorRigidEstimator.ScaleValidated() &&
                    poorRigidEstimator.TranslationRmseM() >
                        poorRigidConfig.maximum_translation_residual_m &&
                    !poorRigidEstimator.ValidatedSimilarityTrajectoryUsable(3),
                "trajectory bridge keeps the conservative rigid residual gate");
    ok &= Check(poorRotationEstimator.ScaleValidated() &&
                    poorRotationEstimator.RotationRmseDeg() >
                        poorRotationConfig.maximum_rotation_residual_deg &&
                    !poorRotationEstimator.ValidatedSimilarityTrajectoryUsable(3),
                "trajectory bridge rejects inconsistent anchor rotations");
    ok &= Check(!warmingEstimator.ValidatedSimilarityTrajectoryUsable(90) &&
                    !wrongScaleEstimator.ValidatedSimilarityTrajectoryUsable(90) &&
                    !shortMotionEstimator.ValidatedSimilarityTrajectoryUsable(90),
                "insufficient anchors, rejected scale and no motion remain unusable");
    // Full-fit validation intentionally keeps pairwise MAD diagnostic. A
    // coherent fit accepted above remains usable even when legacy MAD fails.
    ok &= Check(similarityEstimator.ScaleMad() >
                    similarityConfig.maximum_scale_mad &&
                    similarityEstimator.ValidatedSimilarityTrajectoryUsable(0),
                "trajectory full-fit gate does not add a pairwise MAD veto");

    ORB_SLAM3::GlobalAnchorConfig observabilityLossConfig = similarityConfig;
    observabilityLossConfig.window_size = 5;
    observabilityLossConfig.scale_window_size = 4;
    observabilityLossConfig.minimum_scale_pairs = 1;
    ORB_SLAM3::GlobalAnchorEstimator observabilityLossEstimator(
        observabilityLossConfig);
    for (int index = 0; index < 4; ++index) {
        const Eigen::Vector3f center(
            0.2f * static_cast<float>(index), 0.0f, 0.0f);
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = CameraPoseFromCenter(center);
        observation.prior_camera_from_map = CameraFromMap(
            trueMapFromLocal, observation.slam_camera_from_local);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 120 + index;
        observabilityLossEstimator.AddAnchor(observation, nullptr);
    }
    ok &= Check(observabilityLossEstimator.ScaleValidated() &&
                    observabilityLossEstimator.SimilarityFitValid(),
                "moving similarity window starts with observable scale");
    for (int index = 0; index < 4; ++index) {
        const Eigen::Vector3f center(0.6f, 0.0f, 0.0f);
        ORB_SLAM3::GlobalAnchorObservation observation;
        observation.slam_camera_from_local = CameraPoseFromCenter(center);
        observation.prior_camera_from_map = CameraFromMap(
            trueMapFromLocal, observation.slam_camera_from_local);
        observation.inliers = 30;
        observation.reprojection_rmse_px = 1.0f;
        observation.frame_index = 130 + index;
        observabilityLossEstimator.AddAnchor(observation, nullptr);
    }
    ok &= Check(!observabilityLossEstimator.ScaleObservable() &&
                    !observabilityLossEstimator.ScaleValidated() &&
                    !observabilityLossEstimator.SimilarityFitValid() &&
                    observabilityLossEstimator.SimilarityScale() == 0.0f &&
                    !observabilityLossEstimator
                         .ValidatedSimilarityTrajectoryUsable(90),
                "stationary scale window clears stale similarity evidence");

    const ORB_SLAM3::SessionSubmapConfig defaultSubmapConfig;
    ok &= Check(defaultSubmapConfig.local_anchor_refinement &&
                    defaultSubmapConfig.local_anchor_pose_graph,
                "session submap enables bounded anchor graph by default");

    // Session observations remain in the local frame until Drain(). Accepted
    // bridge estimates become local control points, so a changing bridge can
    // correct the segment without baking an early estimate into each point.
    ORB_SLAM3::SessionSubmapConfig submapConfig;
    submapConfig.maximum_observations = 20;
    submapConfig.minimum_segment_observation_frames = 2;
    submapConfig.maximum_segment_frames = 20;
    submapConfig.maximum_bridge_drift_m = 0.5f;
    submapConfig.maximum_bridge_drift_deg = 10.0f;
    submapConfig.maximum_bridge_translation_rmse_m = 0.2f;
    submapConfig.maximum_bridge_rotation_rmse_deg = 5.0f;
    submapConfig.local_anchor_refinement = true;
    // Keep this block focused on interpolation; the dedicated pose-graph
    // case below enables graph smoothing explicitly.
    submapConfig.local_anchor_pose_graph = false;
    ORB_SLAM3::SessionSubmapAccumulator submapAccumulator(submapConfig);
    ok &= Check(submapAccumulator.UpdateBridge(
                    1, true, trueMapFromLocal, 0.02f, 0.5f, 20, true),
                "stable bridge opens a session submap segment");
    ORB_SLAM3::LocalVisualFeatureObservation firstLocal;
    firstLocal.local_position = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    firstLocal.descriptor = MakeDescriptor(80);
    firstLocal.frame_index = 20;
    firstLocal.timestamp = 2.0;
    firstLocal.anchor_age_frames = 4;
    firstLocal.local_position_uncertainty_m = 0.04f;

    // Exercise the library defaults end to end: no local-anchor flags are
    // changed, yet the bounded pose graph must smooth the accepted controls
    // and expose nonzero drain statistics.
    ORB_SLAM3::SessionSubmapAccumulator defaultAccumulator;
    ORB_SLAM3::LocalVisualFeatureObservation defaultLocal = firstLocal;
    const float defaultControlOffsets[] = {0.0f, 0.02f, 0.06f};
    for (int index = 0; index < 3; ++index) {
        const Sophus::SE3f defaultControl(
            trueMapFromLocal.rotationMatrix(),
            trueMapFromLocal.translation() + Eigen::Vector3f(
                defaultControlOffsets[index], 0.0f, 0.0f));
        const int frameIndex = 40 + index;
        defaultAccumulator.UpdateBridge(
            1, true, defaultControl, 0.02f, 0.5f, frameIndex, true);
        defaultLocal.frame_index = frameIndex;
        defaultLocal.timestamp = 4.0 + 0.1 * index;
        defaultAccumulator.AddLocalObservations({defaultLocal});
    }
    ORB_SLAM3::VisualFeatureObservationVector defaultCommitted;
    ORB_SLAM3::SessionSubmapReport defaultReport;
    defaultAccumulator.Drain(&defaultCommitted, &defaultReport);
    ok &= Check(defaultReport.local_anchor_controls_smoothed == 3 &&
                    defaultReport.maximum_local_anchor_smoothing_m > 0.0f,
                "default session submap runs the anchor pose graph");

    ok &= Check(submapAccumulator.AddLocalObservations({firstLocal}) == 1,
                "local observation is retained without eager transform");
    const Sophus::SE3f refinedMapFromLocal(
        trueMapFromLocal.rotationMatrix(),
        trueMapFromLocal.translation() + Eigen::Vector3f(0.1f, 0.0f, 0.0f));
    ok &= Check(submapAccumulator.UpdateBridge(
                    1, true, refinedMapFromLocal, 0.03f, 0.7f, 21, true),
                "small bridge refinement updates active segment");
    ORB_SLAM3::LocalVisualFeatureObservation secondLocal = firstLocal;
    secondLocal.local_position = Eigen::Vector3f(0.2f, 0.0f, 1.0f);
    secondLocal.frame_index = 21;
    secondLocal.timestamp = 2.1;
    secondLocal.anchor_age_frames = 5;
    submapAccumulator.AddLocalObservations({secondLocal});
    ORB_SLAM3::VisualFeatureObservationVector committedObservations;
    ORB_SLAM3::SessionSubmapReport submapReport;
    ok &= Check(submapAccumulator.Drain(
                    &committedObservations, &submapReport),
                "qualified session submap drains successfully");
    ok &= Check(committedObservations.size() == 2 &&
                    submapReport.segments_committed == 1 &&
                    submapReport.committed_observations == 2 &&
                    submapReport.local_anchor_control_points == 2 &&
                    submapReport.segments_locally_refined == 1 &&
                    submapReport.
                        observations_using_local_anchor_controls == 2 &&
                    submapReport.observations_locally_refined == 1 &&
                    NearlyEqual(
                        submapReport.maximum_local_anchor_correction_m,
                        0.1f, 1e-5f),
                "multi-frame session segment is committed");
    if (committedObservations.size() == 2) {
        ok &= Check((committedObservations[0].position -
                     trueMapFromLocal * firstLocal.local_position).norm() <
                        1e-5f,
                    "local anchor control preserves the earlier transform");
        ok &= Check((committedObservations[1].position -
                     refinedMapFromLocal * secondLocal.local_position).norm() <
                        1e-5f,
                    "local anchor control applies the later transform");
        ok &= Check(NearlyEqual(
                        committedObservations[0].local_position_uncertainty_m,
                        0.04f, 1e-6f) &&
                    NearlyEqual(
                        committedObservations[0].
                            bridge_translation_uncertainty_m,
                        0.02f, 1e-6f) &&
                    committedObservations[0].
                        bridge_rotation_uncertainty_m > 0.0f &&
                    committedObservations[0].position_uncertainty_m > 0.04f &&
                    committedObservations[0].anchor_age_frames == 4 &&
                    committedObservations[1].anchor_age_frames == 5,
                    "submap drain retains uncertainty and anchor age");
    }

    ORB_SLAM3::SessionSubmapConfig similaritySubmapConfig = submapConfig;
    similaritySubmapConfig.local_anchor_refinement = false;
    ORB_SLAM3::SessionSubmapAccumulator similaritySubmap(
        similaritySubmapConfig);
    ORB_SLAM3::LocalVisualFeatureObservation scaledLocal = firstLocal;
    scaledLocal.local_position = Eigen::Vector3f(0.4f, -0.2f, 1.0f);
    scaledLocal.local_camera_center = Eigen::Vector3f(0.1f, 0.2f, 0.3f);
    scaledLocal.has_camera_center = true;
    scaledLocal.frame_index = 30;
    const float localToMapScale = 1.2f;
    similaritySubmap.UpdateBridge(
        1, true, trueMapFromLocal, 0.03f, 0.5f, 30, true,
        localToMapScale);
    similaritySubmap.AddLocalObservations({scaledLocal});
    scaledLocal.frame_index = 31;
    similaritySubmap.UpdateBridge(
        1, true, trueMapFromLocal, 0.03f, 0.5f, 31, true,
        localToMapScale);
    similaritySubmap.AddLocalObservations({scaledLocal});
    committedObservations.clear();
    similaritySubmap.Drain(&committedObservations, &submapReport);
    const Eigen::Vector3f expectedScaledPosition =
        localToMapScale *
            (trueMapFromLocal.rotationMatrix() * scaledLocal.local_position) +
        trueMapFromLocal.translation();
    const Eigen::Vector3f expectedScaledCamera =
        localToMapScale *
            (trueMapFromLocal.rotationMatrix() *
             scaledLocal.local_camera_center) +
        trueMapFromLocal.translation();
    ok &= Check(committedObservations.size() == 2 &&
                    (committedObservations.front().position -
                     expectedScaledPosition).norm() < 1e-5f &&
                    committedObservations.front().has_camera_center &&
                    (committedObservations.front().camera_center -
                     expectedScaledCamera).norm() < 1e-5f &&
                    NearlyEqual(
                        committedObservations.front().
                            local_position_uncertainty_m,
                        scaledLocal.local_position_uncertainty_m, 1e-6f) &&
                    committedObservations.front().position_uncertainty_m >
                        localToMapScale *
                            scaledLocal.local_position_uncertainty_m,
                "session similarity applies scale to points and camera centres");

    ORB_SLAM3::SessionSubmapAccumulator landmarkAccumulator(submapConfig);
    const Sophus::SE3f middleMapFromLocal(
        trueMapFromLocal.rotationMatrix(),
        trueMapFromLocal.translation() +
            Eigen::Vector3f(0.1f, 0.0f, 0.0f));
    const Sophus::SE3f lastMapFromLocal(
        trueMapFromLocal.rotationMatrix(),
        trueMapFromLocal.translation() +
            Eigen::Vector3f(0.2f, 0.0f, 0.0f));
    ORB_SLAM3::LocalVisualFeatureObservation trackedLocal = firstLocal;
    trackedLocal.local_position = Eigen::Vector3f(0.3f, 0.0f, 1.0f);
    trackedLocal.track_id = 101;
    trackedLocal.frame_index = 20;
    landmarkAccumulator.UpdateBridge(
        1, true, trueMapFromLocal, 0.02f, 0.5f, 20, true);
    landmarkAccumulator.AddLocalObservations({trackedLocal});
    trackedLocal.frame_index = 21;
    landmarkAccumulator.UpdateBridge(
        1, true, middleMapFromLocal, 0.02f, 0.5f, 21, false);
    landmarkAccumulator.AddLocalObservations({trackedLocal});
    trackedLocal.frame_index = 22;
    landmarkAccumulator.UpdateBridge(
        1, true, lastMapFromLocal, 0.02f, 0.5f, 22, true);
    landmarkAccumulator.AddLocalObservations({trackedLocal});
    committedObservations.clear();
    landmarkAccumulator.Drain(&committedObservations, &submapReport);
    bool oneLandmarkCoordinate = committedObservations.size() == 3;
    const Eigen::Vector3f expectedTrackedPosition =
        middleMapFromLocal * trackedLocal.local_position;
    for (const ORB_SLAM3::VisualFeatureObservation& observation :
         committedObservations) {
        oneLandmarkCoordinate = oneLandmarkCoordinate &&
            (observation.position - expectedTrackedPosition).norm() < 1e-5f;
    }
    ok &= Check(oneLandmarkCoordinate &&
                    submapReport.observations_locally_refined == 3,
                "one tracked landmark uses one median-time correction");

    ORB_SLAM3::SessionSubmapConfig poseGraphConfig = submapConfig;
    poseGraphConfig.local_anchor_pose_graph = true;
    poseGraphConfig.local_anchor_smoothness_weight = 0.2f;
    poseGraphConfig.local_anchor_huber_translation_m = 0.05f;
    poseGraphConfig.maximum_local_anchor_correction_m = 0.001f;
    ORB_SLAM3::SessionSubmapAccumulator poseGraphAccumulator(
        poseGraphConfig);
    const float controlOffsets[] = {0.0f, 0.02f, 0.40f, 0.06f, 0.08f};
    ORB_SLAM3::LocalVisualFeatureObservation graphObservation = firstLocal;
    graphObservation.local_position = Eigen::Vector3f::Zero();
    for (int index = 0; index < 5; ++index) {
        const Sophus::SE3f control(
            trueMapFromLocal.rotationMatrix(),
            trueMapFromLocal.translation() +
                Eigen::Vector3f(controlOffsets[index], 0.0f, 0.0f));
        poseGraphAccumulator.UpdateBridge(
            1, true, control, 0.02f, 0.5f, 40 + index, true);
        graphObservation.frame_index = 40 + index;
        graphObservation.timestamp = 4.0 + 0.1 * index;
        poseGraphAccumulator.AddLocalObservations({graphObservation});
    }
    committedObservations.clear();
    poseGraphAccumulator.Drain(&committedObservations, &submapReport);
    const Eigen::Vector3f finalSegmentTranslation =
        trueMapFromLocal.translation() + Eigen::Vector3f(0.08f, 0.0f, 0.0f);
    const bool outlierBounded = committedObservations.size() == 5 &&
        (committedObservations[2].position - finalSegmentTranslation).norm() <=
            0.0011f;
    ok &= Check(outlierBounded,
                "local anchor pose graph bounds an outlier control");
    ok &= Check(submapReport.local_anchor_controls_smoothed == 5 &&
                    submapReport.maximum_local_anchor_smoothing_m > 0.01f,
                "local anchor pose graph smooths all controls");
    ok &= Check(submapReport.observations_local_anchor_limited > 0,
                "local anchor correction guard reports a limited observation");

    ORB_SLAM3::SessionSubmapAccumulator shortAccumulator(submapConfig);
    shortAccumulator.UpdateBridge(
        1, true, trueMapFromLocal, 0.02f, 0.5f, 30, true);
    firstLocal.frame_index = 30;
    shortAccumulator.AddLocalObservations({firstLocal});
    committedObservations.clear();
    shortAccumulator.Drain(&committedObservations, &submapReport);
    ok &= Check(committedObservations.empty() &&
                    submapReport.segments_rejected_short == 1,
                "one-frame session segment is isolated from persistent map");

    // Sparse RGB evidence accepts only a tracked, triangulated point with
    // independent multi-view support.  Repeated samples from one frame are
    // removed, unstable geometry is rejected, and the whole batch is held
    // back when it has no overlap with the persistent map.
    ORB_SLAM3::SparseRgbVoxelEvidenceConfig voxelConfig;
    voxelConfig.voxel_size_m = 0.2f;
    voxelConfig.minimum_track_observation_frames = 3;
    voxelConfig.minimum_triangulation_observations = 2;
    voxelConfig.maximum_track_position_rmse_m = 0.03f;
    voxelConfig.maximum_track_descriptor_distance = 20;
    voxelConfig.maximum_position_uncertainty_m = 0.1f;
    voxelConfig.minimum_camera_baseline_m = 0.1f;
    voxelConfig.minimum_view_angle_deg = 1.0f;
    voxelConfig.minimum_reference_overlap_voxels = 1;
    voxelConfig.minimum_reference_overlap_ratio = 1.0f;
    voxelConfig.maximum_reference_distance_m = 0.25f;
    ORB_SLAM3::VisualFeatureObservationVector rgbEvidence;
    for (int index = 0; index < 3; ++index) {
        ORB_SLAM3::VisualFeatureObservation observation;
        observation.position = Eigen::Vector3f(
            1.0f + 0.005f * static_cast<float>(index), 0.0f, 2.0f);
        observation.camera_center = Eigen::Vector3f(
            0.2f * static_cast<float>(index), 0.0f, 0.0f);
        observation.has_camera_center = true;
        observation.descriptor = MakeDescriptor(17);
        observation.frame_index = 10 + 3 * index;
        observation.timestamp = 1.0 + 0.1 * index;
        observation.source_id = 7;
        observation.track_id = 42;
        observation.bridge_generation = 2;
        observation.segment_id = 3;
        observation.anchor_age_frames = 2;
        observation.triangulation_observations = 4;
        observation.local_position_uncertainty_m =
            0.01f * static_cast<float>(index + 1);
        observation.bridge_translation_uncertainty_m =
            0.005f * static_cast<float>(index + 1);
        observation.bridge_rotation_uncertainty_m =
            0.002f * static_cast<float>(index + 1);
        observation.position_uncertainty_m =
            0.02f + 0.01f * static_cast<float>(index);
        observation.geometry_source =
            ORB_SLAM3::VisualObservationGeometrySource::
                TRIANGULATED_MAP_POINT;
        rgbEvidence.push_back(std::move(observation));
    }
    rgbEvidence.push_back(rgbEvidence.front());
    ORB_SLAM3::VisualFeatureObservation unstable = rgbEvidence.front();
    unstable.track_id = 43;
    unstable.position = Eigen::Vector3f(2.0f, 0.0f, 2.0f);
    unstable.frame_index = 10;
    rgbEvidence.push_back(unstable);
    unstable.position.x() = 2.2f;
    unstable.frame_index = 13;
    rgbEvidence.push_back(unstable);
    unstable.position.x() = 2.4f;
    unstable.frame_index = 16;
    rgbEvidence.push_back(unstable);

    ORB_SLAM3::VisualFeature referenceFeature;
    referenceFeature.position = Eigen::Vector3f(1.0f, 0.0f, 2.0f);
    referenceFeature.descriptor = MakeDescriptor(17);
    ORB_SLAM3::VisualFeatureVector referenceFeatures;
    referenceFeatures.push_back(referenceFeature);
    ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator voxelAccumulator(
        voxelConfig);
    ORB_SLAM3::VisualFeatureObservationVector auditedRgbEvidence;
    ORB_SLAM3::SparseRgbVoxelAuditReport voxelReport;
    std::string voxelError;
    ok &= Check(voxelAccumulator.Audit(
                    rgbEvidence, referenceFeatures, &auditedRgbEvidence,
                    &voxelReport, &voxelError),
                "sparse RGB evidence audit runs: " + voxelError);
    ok &= Check(voxelReport.duplicate_observations == 1 &&
                    voxelReport.tracks_rejected_residual == 1 &&
                    voxelReport.tracks_accepted == 1 &&
                    voxelReport.reference_overlap_passed &&
                    auditedRgbEvidence.size() == 3,
                "sparse RGB audit gates duplicate and unstable tracks");
    ok &= Check(voxelAccumulator.Voxels().size() == 1 &&
                    voxelAccumulator.Voxels()[0].source_count == 1 &&
                    voxelAccumulator.Voxels()[0].view_bin_count >= 1,
                "sparse RGB voxel retains aggregate view/source statistics");
    ok &= Check(voxelReport.position_uncertainty.sample_count == 6 &&
                    NearlyEqual(
                        voxelReport.position_uncertainty.maximum_m,
                        0.04f, 1e-6f) &&
                    voxelReport.local_position_uncertainty.sample_count == 6 &&
                    voxelReport.bridge_translation_uncertainty.sample_count ==
                        6 &&
                    voxelReport.bridge_rotation_uncertainty.sample_count == 6 &&
                    voxelReport.track_max_position_uncertainty.sample_count ==
                        1 &&
                    NearlyEqual(
                        voxelReport.track_max_position_uncertainty.maximum_m,
                        0.04f, 1e-6f),
                "sparse RGB audit reports uncertainty distributions");
    ok &= Check(voxelReport.admitted_tracks.size() == 1 &&
                    voxelReport.admitted_tracks[0].source_id == 7 &&
                    voxelReport.admitted_tracks[0].bridge_generation == 2 &&
                    voxelReport.admitted_tracks[0].segment_id == 3 &&
                    voxelReport.admitted_tracks[0].track_id == 42 &&
                    voxelReport.admitted_tracks[0].unique_observation_count ==
                        3 &&
                    voxelReport.admitted_tracks[0].emitted_observation_count ==
                        3 &&
                    voxelReport.admitted_tracks[0].
                            maximum_triangulation_observations == 4 &&
                    NearlyEqual(
                        voxelReport.admitted_tracks[0].
                            maximum_camera_baseline_m,
                        0.4f, 1e-6f) &&
                    voxelReport.admitted_tracks[0].maximum_view_angle_deg >=
                        1.0f &&
                    NearlyEqual(
                        voxelReport.admitted_tracks[0].
                            maximum_position_uncertainty_m,
                        0.04f, 1e-6f) &&
                    voxelReport.admitted_tracks[0].
                            maximum_anchor_age_frames == 2,
                "sparse RGB audit retains admitted-track provenance");

    ORB_SLAM3::SparseRgbVoxelEvidenceConfig expansionVoxelConfig;
    expansionVoxelConfig.ApplyRelaxedUpdateProfile();
    expansionVoxelConfig.minimum_reference_overlap_voxels = 1;
    auto expansionEvidence = rgbEvidence;
    for (auto& observation : expansionEvidence) observation.position_uncertainty_m = 0.60f;
    ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator expansionAccumulator(expansionVoxelConfig);
    ORB_SLAM3::SparseRgbVoxelAuditReport expansionReport;
    ORB_SLAM3::VisualFeatureObservationVector expansionAccepted;
    ok &= Check(expansionAccumulator.Audit(expansionEvidence, referenceFeatures,
                    &expansionAccepted, &expansionReport, &voxelError) &&
                    expansionReport.reference_overlap_passed && expansionReport.tracks_accepted == 1 &&
                    expansionReport.tracks_rejected_residual == 1,
                "expanded profile admits bounded uncertainty but rejects unstable tracks");
    for (auto& observation : expansionEvidence) observation.position_uncertainty_m = 0.80f;
    ok &= Check(expansionAccumulator.Audit(expansionEvidence, referenceFeatures,
                    &expansionAccepted, &expansionReport, &voxelError) &&
                    expansionAccepted.empty() && expansionReport.tracks_rejected_uncertainty == 1,
                "expanded profile retains a finite uncertainty ceiling");

    ORB_SLAM3::VisualFeatureVector distantReference;
    ORB_SLAM3::VisualFeature distant = referenceFeature;
    distant.position = Eigen::Vector3f(10.0f, 0.0f, 2.0f);
    distantReference.push_back(distant);
    auditedRgbEvidence.clear();
    voxelReport = ORB_SLAM3::SparseRgbVoxelAuditReport();
    ok &= Check(voxelAccumulator.Audit(
                    rgbEvidence, distantReference, &auditedRgbEvidence,
                    &voxelReport, &voxelError),
                "sparse RGB overlap audit runs without prior overlap");
    ok &= Check(!voxelReport.reference_overlap_passed &&
                    auditedRgbEvidence.empty() &&
                    voxelReport.isolated_observations == rgbEvidence.size(),
                "sparse RGB audit fails closed without prior overlap");

    // The optional shadow policy evaluates each segment independently. The
    // same MapPoint ID may recur after a segment split, so segment identity
    // must prevent those observations from being merged into one track.
    ORB_SLAM3::VisualFeatureObservationVector jointGateEvidence;
    for (int segmentIndex = 0; segmentIndex < 3; ++segmentIndex) {
        const float positionOffset = segmentIndex == 0
            ? 0.0f : (segmentIndex == 1 ? 0.4f : 2.0f);
        const int observationCount = segmentIndex == 1 ? 20 : 3;
        for (int observationIndex = 0;
             observationIndex < observationCount;
             ++observationIndex) {
            ORB_SLAM3::VisualFeatureObservation observation =
                rgbEvidence[static_cast<std::size_t>(observationIndex % 3)];
            observation.position.x() += positionOffset;
            observation.frame_index =
                100 * segmentIndex + observationIndex;
            observation.timestamp = 0.1 * observation.frame_index;
            observation.camera_center.x() =
                0.2f * static_cast<float>(observationIndex);
            observation.segment_id =
                static_cast<uint64_t>(10 + segmentIndex);
            // Index 2 is intentionally omitted by the 12-sample limiter for
            // this 20-observation track. The gate must still see its age.
            observation.anchor_age_frames =
                segmentIndex == 1 && observationIndex == 2 ? 8 : 2;
            jointGateEvidence.push_back(std::move(observation));
        }
    }
    ORB_SLAM3::VisualFeatureVector jointGateReference = referenceFeatures;
    ORB_SLAM3::VisualFeature secondReference = referenceFeature;
    secondReference.position.x() += 0.4f;
    jointGateReference.push_back(secondReference);
    ORB_SLAM3::SparseRgbVoxelEvidenceConfig jointGateConfig = voxelConfig;
    jointGateConfig.minimum_reference_overlap_voxels = 1;
    jointGateConfig.minimum_reference_overlap_ratio = 0.5f;
    jointGateConfig.segment_gate_enabled = true;
    jointGateConfig.maximum_segment_anchor_age_frames = 5;
    jointGateConfig.minimum_segment_overlap_voxels = 1;
    jointGateConfig.minimum_segment_overlap_ratio = 1.0f;
    ORB_SLAM3::SparseRgbVoxelEvidenceAccumulator jointGateAccumulator(
        jointGateConfig);
    auditedRgbEvidence.clear();
    voxelReport = ORB_SLAM3::SparseRgbVoxelAuditReport();
    ok &= Check(jointGateAccumulator.Audit(
                    jointGateEvidence, jointGateReference,
                    &auditedRgbEvidence, &voxelReport, &voxelError),
                "joint segment gate audit runs: " + voxelError);
    bool onlyFreshOverlappingSegment = auditedRgbEvidence.size() == 3;
    for (const ORB_SLAM3::VisualFeatureObservation& observation :
         auditedRgbEvidence) {
        onlyFreshOverlappingSegment = onlyFreshOverlappingSegment &&
            observation.segment_id == 10;
    }
    ok &= Check(voxelReport.reference_overlap_passed &&
                    voxelReport.segment_gate_passed &&
                    voxelReport.candidate_tracks == 3 &&
                    voxelReport.candidate_segments == 3 &&
                    voxelReport.accepted_segments == 1 &&
                    voxelReport.segments_rejected_anchor_age == 1 &&
                    voxelReport.segments_rejected_overlap_count == 1 &&
                    voxelReport.segments_rejected_overlap_ratio == 1 &&
                    onlyFreshOverlappingSegment,
                "joint gate isolates stale and non-overlapping segments");

    const cv::Mat image = MakeTestImage();
    const float fx = 420.0f;
    const float fy = 418.0f;
    const float cx = 320.0f;
    const float cy = 240.0f;

    ORB_SLAM3::ORBextractor extractor(1200, 1.2f, 8, 20, 7);
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    std::vector<int> lappingArea = {0, 0};
    extractor(image, cv::Mat(), keypoints, descriptors, lappingArea);
    ok &= Check(descriptors.type() == CV_8U && descriptors.cols == 32,
                "synthetic descriptors have ORB shape");
    ok &= Check(keypoints.size() == static_cast<std::size_t>(descriptors.rows),
                "keypoint and descriptor counts agree");

    // Use a nontrivial, known camera pose. For each detected image feature,
    // construct the corresponding world point by back-projecting a chosen
    // camera depth and applying the inverse pose. The localizer must recover
    // the original camera-from-map transform through PnP.
    const Eigen::Matrix3f trueRotation =
        (Eigen::AngleAxisf(0.075f, Eigen::Vector3f::UnitY()) *
         Eigen::AngleAxisf(-0.045f, Eigen::Vector3f::UnitX()))
            .toRotationMatrix();
    const Eigen::Vector3f trueTranslation(0.18f, -0.11f, 0.32f);
    const Sophus::SE3f trueCameraFromMap(trueRotation, trueTranslation);

    ORB_SLAM3::VisualFeatureVector features;
    const int featureLimit = std::min(160, descriptors.rows);
    features.reserve(static_cast<std::size_t>(featureLimit));
    for (int index = 0; index < featureLimit; ++index) {
        const cv::Point2f pixel = keypoints[static_cast<std::size_t>(index)].pt;
        const float depth = 2.5f + 0.003f * static_cast<float>(index % 47);
        const Eigen::Vector3f cameraPoint(
            (pixel.x - cx) * depth / fx,
            (pixel.y - cy) * depth / fy,
            depth);
        ORB_SLAM3::VisualFeature feature;
        feature.position = trueCameraFromMap.inverse() * cameraPoint;
        feature.descriptor = descriptors.row(index).clone();
        if (index == 0) {
            cv::Mat alternate = feature.descriptor.clone();
            alternate.at<unsigned char>(0, 0) ^= 0x01u;
            feature.descriptors.push_back(std::move(alternate));
        }
        feature.observations = 3;
        if (index == 0) feature.triangulation_position_sigma_m = 0.025f;
        if (index == featureLimit - 1) {
            feature.trusted_map_validation_count = 2;
            feature.last_trusted_validation_source_id = 17;
            feature.last_trusted_validation_frame = 42;
            feature.globally_verified = true;
        }
        features.push_back(std::move(feature));
    }

    ORB_SLAM3::VisualFeatureMap featureMap;
    std::string error;
    ok &= Check(featureMap.SetFeatures(std::move(features), &error),
                "synthetic feature map accepts valid records: " + error);
    ok &= Check(featureMap.Size() >= 12, "synthetic feature map is nontrivial");

    ORB_SLAM3::VisualCameraModel camera;
    camera.fx = fx;
    camera.fy = fy;
    camera.cx = cx;
    camera.cy = cy;
    camera.width = image.cols;
    camera.height = image.rows;
    camera.distortion = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const std::string mapPath = "/tmp/visual_localization_test.vmap";
    ok &= Check(featureMap.Save(mapPath, camera, &error),
                "feature map saves: " + error);
    ORB_SLAM3::VisualFeatureMap loadedMap;
    ORB_SLAM3::VisualCameraModel loadedCamera;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::Load(
                    mapPath, &loadedMap, &loadedCamera, &error),
                "feature map loads: " + error);
    ok &= Check(loadedMap.Size() == featureMap.Size(),
                "save/load preserves feature count");
    ok &= Check(NearlyEqual(loadedCamera.fx, camera.fx, 1e-6f) &&
                    loadedCamera.width == camera.width,
                "save/load preserves camera model");
    ok &= Check(!loadedMap.Features().empty() &&
                    loadedMap.Features().front().descriptors.size() >= 2,
                "v5 save/load preserves multiple feature descriptors");
    ok &= Check(!loadedMap.Features().empty() &&
                    NearlyEqual(
                        loadedMap.Features().front()
                            .triangulation_position_sigma_m,
                        0.025f, 1e-6f),
                "v5 save/load preserves triangulation position uncertainty");
    ok &= Check(loadedMap.Features().back().globally_verified &&
                    loadedMap.Features().back().trusted_map_validation_count == 2 &&
                    loadedMap.Features().back().last_trusted_validation_source_id == 17 &&
                    loadedMap.Features().back().last_trusted_validation_frame == 42,
                "save/load preserves appended-landmark global verification");

    // A v4 record ends immediately after trusted-map validation. Downgrade a
    // one-feature v5 fixture by removing its appended sigma and changing only
    // the header version; old maps must load with the unknown sentinel.
    ORB_SLAM3::VisualFeature legacyFeature;
    legacyFeature.position = Eigen::Vector3f(0.2f, -0.1f, 3.0f);
    legacyFeature.descriptor = cv::Mat::zeros(1, 32, CV_8U);
    legacyFeature.triangulation_position_sigma_m = 0.08f;
    ORB_SLAM3::VisualFeatureVector legacyFeatures;
    legacyFeatures.push_back(std::move(legacyFeature));
    ORB_SLAM3::VisualFeatureMap legacySourceMap;
    const std::string legacySourcePath =
        "/tmp/visual_localization_v4_source.vmap";
    const std::string legacyPath = "/tmp/visual_localization_v4_test.vmap";
    ok &= Check(legacySourceMap.SetFeatures(std::move(legacyFeatures), &error) &&
                    legacySourceMap.Save(legacySourcePath, camera, &error),
                "single-feature v5 compatibility fixture is written: " + error);
    std::ifstream legacySource(legacySourcePath, std::ios::binary);
    std::vector<char> legacyBytes;
    if (legacySource) {
        legacySource.seekg(0, std::ios::end);
        const std::streamoff legacySize = legacySource.tellg();
        legacySource.seekg(0, std::ios::beg);
        if (legacySize > 4) {
            legacyBytes.resize(static_cast<std::size_t>(legacySize));
            legacySource.read(legacyBytes.data(), legacySize);
        }
    }
    if (legacyBytes.size() > 4) {
        const uint32_t legacyVersion = 4;
        std::memcpy(legacyBytes.data() + sizeof(uint64_t), &legacyVersion,
                    sizeof(legacyVersion));
        legacyBytes.resize(legacyBytes.size() - sizeof(float));
        std::ofstream legacyOutput(
            legacyPath, std::ios::binary | std::ios::trunc);
        legacyOutput.write(legacyBytes.data(),
                           static_cast<std::streamsize>(legacyBytes.size()));
    }
    ORB_SLAM3::VisualFeatureMap legacyLoadedMap;
    ORB_SLAM3::VisualCameraModel legacyLoadedCamera;
    ok &= Check(!legacyBytes.empty() &&
                    ORB_SLAM3::VisualFeatureMap::Load(
                        legacyPath, &legacyLoadedMap, &legacyLoadedCamera,
                        &error),
                "v4 feature map loads after v5 migration: " + error);
    ok &= Check(!legacyLoadedMap.Features().empty() &&
                    legacyLoadedMap.Features()[0]
                            .triangulation_position_sigma_m == -1.0f,
                "v4 map geometry uncertainty defaults to unknown");

    ORB_SLAM3::VisualKeyframeIndex fullReferenceIndex;
    ok &= Check(MakeReferenceIndex(loadedMap, loadedMap.Size(),
                                   &fullReferenceIndex, &error),
                "synthetic reference map has compatible provenance: " + error);

    ORB_SLAM3::VisualLocalizationConfig config;
    config.orb_features = 1200;
    config.minimum_descriptor_matches = 8;
    config.minimum_inliers = 8;
    config.minimum_inlier_ratio = 0.45f;
    config.maximum_reprojection_rmse = 1.0f;
    config.minimum_spatial_coverage = 0.0f;
    config.minimum_positive_depth_ratio = 0.95f;
    config.enable_depth_gate = false;
    config.ransac_reprojection_error = 1.0f;

    ORB_SLAM3::VisualLocalizer unknownProvenanceLocalizer(
        loadedMap, loadedCamera, config);
    const auto unknownProvenance =
        unknownProvenanceLocalizer.Localize(image);
    ok &= Check(!unknownProvenance.solved && !unknownProvenance.accepted &&
                    !unknownProvenance.globally_trusted_pose &&
                    unknownProvenance.map_observations.empty(),
                "map without a compatible sidecar cannot provide a pose or SLAM observations");

    ORB_SLAM3::VisualLocalizer localizer(
        loadedMap, loadedCamera, config, &fullReferenceIndex);
    const uint64_t directComparisonSeed = 0x8a31f55bULL;
    cv::theRNG().state = directComparisonSeed;
    const ORB_SLAM3::VisualLocalizationResult result = localizer.Localize(image);
    const uint64_t directComparisonEndState = cv::theRNG().state;
    ok &= Check(result.solved, "PnP solves synthetic correspondence set");
    ok &= Check(result.accepted, "synthetic pose passes quality gates: " +
                                    result.rejection_reason);
    ok &= Check(result.inliers >= config.minimum_inliers,
                "synthetic pose has enough inliers");
    ok &= Check(result.appended_landmark_boundary_known &&
                    result.indexed_feature_count ==
                        static_cast<int>(loadedMap.Size()) &&
                    result.appended_landmark_matches == 0 &&
                    result.appended_landmark_inliers == 0 &&
                    result.globally_trusted_pose,
                "compatible reference sidecar establishes global trust");
    ok &= Check(result.pnp_match_diagnostics.empty(),
                "PnP match diagnostics are disabled by default");

    // A cascade must extract the query image only once, then reuse the exact
    // same observations for each map. The prepared path must retain the
    // behavior of Localize(), and it must not consume or modify its input.
    ORB_SLAM3::VisualLocalizer preparedLocalizer(
        loadedMap, loadedCamera, config, &fullReferenceIndex);
    ORB_SLAM3::VisualQueryFeatures preparedQuery;
    std::string preparedQueryError;
    cv::theRNG().state = directComparisonSeed;
    ok &= Check(preparedLocalizer.ExtractQueryFeatures(
                    image, &preparedQuery, &preparedQueryError),
                "query features can be prepared once: " +
                    preparedQueryError);

    // A duplicate query descriptor makes the reverse ratio borderline for
    // one landmark. Strict matching must reject that correspondence; the
    // opt-in retry may recover it by relaxing only map-to-query ratio while
    // mutual-best matching still excludes the duplicate query row.
    constexpr std::size_t reverseRatioFeature = 10;
    const auto FlipDescriptorBits = [](const cv::Mat& source, int bitCount) {
        cv::Mat changed = source.reshape(1, 1).clone();
        for (int bit = 0; bit < bitCount; ++bit) {
            const int byteIndex = bit / 8;
            const unsigned char bitMask = static_cast<unsigned char>(
                1u << static_cast<unsigned int>(bit % 8));
            changed.at<unsigned char>(0, byteIndex) ^= bitMask;
        }
        return changed;
    };
    ORB_SLAM3::VisualFeatureVector reverseRatioFeatures =
        loadedMap.Features();
    reverseRatioFeatures[reverseRatioFeature].descriptor = FlipDescriptorBits(
        descriptors.row(static_cast<int>(reverseRatioFeature)), 8);
    reverseRatioFeatures[reverseRatioFeature].descriptors.clear();
    ORB_SLAM3::VisualFeatureMap reverseRatioMap;
    ok &= Check(reverseRatioMap.SetFeatures(
                    std::move(reverseRatioFeatures), &error),
                "reverse-ratio fixture map is valid: " + error);
    ORB_SLAM3::VisualKeyframeIndex reverseRatioIndex;
    ok &= Check(MakeFullFeatureReferenceIndex(
                    reverseRatioMap, &reverseRatioIndex, &error),
                "reverse-ratio fixture has trusted provenance: " + error);

    ORB_SLAM3::VisualQueryFeatures reverseRatioQuery;
    reverseRatioQuery.image_width = image.cols;
    reverseRatioQuery.image_height = image.rows;
    reverseRatioQuery.keypoints.assign(
        keypoints.begin(), keypoints.begin() +
            static_cast<std::ptrdiff_t>(reverseRatioMap.Size()));
    reverseRatioQuery.descriptors = cv::Mat(
        static_cast<int>(reverseRatioMap.Size() + 1), 32, CV_8U);
    for (std::size_t featureIndex = 0;
         featureIndex < reverseRatioMap.Size(); ++featureIndex) {
        descriptors.row(static_cast<int>(featureIndex)).copyTo(
            reverseRatioQuery.descriptors.row(
                static_cast<int>(featureIndex)));
    }
    reverseRatioQuery.keypoints.push_back(
        keypoints[reverseRatioFeature]);
    cv::Mat competingQueryDescriptor = descriptors.row(
        static_cast<int>(reverseRatioFeature)).clone();
    competingQueryDescriptor.at<unsigned char>(0, 1) ^= 0x01u;
    competingQueryDescriptor.copyTo(reverseRatioQuery.descriptors.row(
        static_cast<int>(reverseRatioMap.Size())));

    ORB_SLAM3::VisualLocalizationConfig strictReverseRatioConfig = config;
    strictReverseRatioConfig.minimum_descriptor_matches =
        static_cast<int>(reverseRatioMap.Size()) - 1;
    strictReverseRatioConfig.minimum_inliers =
        static_cast<int>(reverseRatioMap.Size());
    strictReverseRatioConfig.minimum_trusted_map_inliers = 8;
    strictReverseRatioConfig.retrieval.enabled = false;
    strictReverseRatioConfig.record_lifecycle_evidence = false;
    strictReverseRatioConfig.record_pnp_match_diagnostics = true;
    strictReverseRatioConfig.descriptor_ratio = 0.80f;
    strictReverseRatioConfig.relaxed_reverse_descriptor_ratio = 0.90f;
    ORB_SLAM3::VisualLocalizer strictReverseRatioLocalizer(
        reverseRatioMap, loadedCamera, strictReverseRatioConfig,
        &reverseRatioIndex);
    cv::theRNG().state = 0x5a13d77ULL;
    const ORB_SLAM3::VisualLocalizationResult strictReverseRatioResult =
        strictReverseRatioLocalizer.LocalizePrepared(reverseRatioQuery);
    const uint64_t strictReverseRatioRngEndState = cv::theRNG().state;
    ok &= Check(!strictReverseRatioResult.accepted &&
                    !strictReverseRatioResult
                         .relaxed_reverse_ratio_attempted &&
                    strictReverseRatioResult.descriptor_matches ==
                        static_cast<int>(reverseRatioMap.Size()) - 1 &&
                    strictReverseRatioResult.solved &&
                    strictReverseRatioResult.inliers <
                        strictReverseRatioConfig.minimum_inliers,
                "strict reverse ratio reaches PnP but fails the existing inlier gate; matches=" +
                    std::to_string(strictReverseRatioResult.descriptor_matches) +
                    " reason=" + strictReverseRatioResult.rejection_reason +
                    " accepted=" +
                    std::to_string(strictReverseRatioResult.accepted));

    ORB_SLAM3::VisualLocalizationConfig reverseFallbackConfig =
        strictReverseRatioConfig;
    reverseFallbackConfig.relaxed_reverse_ratio_fallback = true;
    ORB_SLAM3::VisualLocalizer reverseFallbackLocalizer(
        reverseRatioMap, loadedCamera, reverseFallbackConfig,
        &reverseRatioIndex);
    cv::theRNG().state = 0x5a13d77ULL;
    const ORB_SLAM3::VisualLocalizationResult reverseFallbackResult =
        reverseFallbackLocalizer.LocalizePrepared(reverseRatioQuery);
    const uint64_t reverseFallbackRngEndState = cv::theRNG().state;
    const bool duplicateQueryExcluded = std::all_of(
        reverseFallbackResult.pnp_match_diagnostics.begin(),
        reverseFallbackResult.pnp_match_diagnostics.end(),
        [&](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
            return match.query_feature_index !=
                static_cast<int>(reverseRatioMap.Size());
        });
    ok &= Check(reverseFallbackResult.accepted &&
                    reverseFallbackResult.globally_trusted_pose &&
                    reverseFallbackResult.relaxed_reverse_ratio_attempted &&
                    reverseFallbackResult.relaxed_reverse_ratio_used &&
                    reverseFallbackResult.descriptor_matches ==
                        static_cast<int>(reverseRatioMap.Size()) &&
                    reverseFallbackResult
                            .relaxed_reverse_ratio_descriptor_matches ==
                        static_cast<int>(reverseRatioMap.Size()) &&
                    reverseFallbackResult.relaxed_reverse_ratio_inliers >=
                        reverseFallbackConfig.minimum_inliers &&
                    reverseFallbackResult.relaxed_reverse_ratio_solved &&
                    reverseFallbackResult
                            .relaxed_reverse_ratio_inlier_ratio >=
                        reverseFallbackConfig.minimum_inlier_ratio &&
                    reverseFallbackResult
                            .relaxed_reverse_ratio_rejection_reason.empty() &&
                    duplicateQueryExcluded &&
                    reverseFallbackRngEndState ==
                        strictReverseRatioRngEndState,
                "reverse-ratio fallback recovers PnP while mutual-best rejects a non-mutual duplicate; matches=" +
                    std::to_string(reverseFallbackResult.descriptor_matches) +
                    " retry_matches=" + std::to_string(
                        reverseFallbackResult
                            .relaxed_reverse_ratio_descriptor_matches) +
                    " retry_inliers=" + std::to_string(
                        reverseFallbackResult.relaxed_reverse_ratio_inliers) +
                    " attempted=" + std::to_string(
                        reverseFallbackResult.relaxed_reverse_ratio_attempted) +
                    " used=" + std::to_string(
                        reverseFallbackResult.relaxed_reverse_ratio_used) +
                    " retry_solved=" + std::to_string(
                        reverseFallbackResult.relaxed_reverse_ratio_solved) +
                    " retry_inlier_ratio=" + std::to_string(
                        reverseFallbackResult
                            .relaxed_reverse_ratio_inlier_ratio) +
                    " retry_reason=" +
                        reverseFallbackResult
                            .relaxed_reverse_ratio_rejection_reason +
                    " reason=" + reverseFallbackResult.rejection_reason);
    cv::theRNG().state = directComparisonSeed;

    ORB_SLAM3::VisualFeatureVector geometryWeightedFeatures =
        loadedMap.Features();
    for (ORB_SLAM3::VisualFeature& feature : geometryWeightedFeatures) {
        feature.triangulation_position_sigma_m = 0.1f;
    }
    ORB_SLAM3::VisualFeatureMap geometryWeightedMap;
    ok &= Check(geometryWeightedMap.SetFeatures(
                    std::move(geometryWeightedFeatures), &error),
                "uncertainty-weighted map is valid: " + error);
    ORB_SLAM3::VisualKeyframeIndex geometryWeightIndex;
    ok &= Check(MakeReferenceIndex(
                    geometryWeightedMap, geometryWeightedMap.Size(),
                    &geometryWeightIndex, &error),
                "uncertainty-weighted map has a reference index: " + error);
    ORB_SLAM3::VisualLocalizationConfig geometryWeightConfig = config;
    geometryWeightConfig.retrieval.enabled = false;
    geometryWeightConfig.record_lifecycle_evidence = false;
    ORB_SLAM3::VisualLocalizer geometryWeightedLocalizer(
        geometryWeightedMap, loadedCamera, geometryWeightConfig,
        &geometryWeightIndex);
    const uint64_t geometryWeightRngState = cv::theRNG().state;
    cv::theRNG().state = 0x317ab8dULL;
    const ORB_SLAM3::VisualLocalizationResult geometryWeightedResult =
        geometryWeightedLocalizer.LocalizePrepared(preparedQuery);
    cv::theRNG().state = geometryWeightRngState;
    ok &= Check(geometryWeightedResult.accepted &&
                    geometryWeightedResult.quality_weighting_used &&
                    geometryWeightedResult.quality_weight_mean > 0.30f &&
                    geometryWeightedResult.quality_weight_mean < 0.36f,
                "triangulation uncertainty reduces the localization point weights");
    ORB_SLAM3::VisualFeatureVector transformFeatures =
        geometryWeightedMap.Features();
    ORB_SLAM3::VisualFeatureMap transformMap;
    ok &= Check(transformMap.SetFeatures(std::move(transformFeatures), &error),
                "uncertainty transform map is valid: " + error);
    ok &= Check(transformMap.TransformPositions(
                    2.0f, Eigen::Matrix3f::Identity(), Eigen::Vector3f::Zero(),
                    &error) &&
                    NearlyEqual(transformMap.Features()[0]
                                    .triangulation_position_sigma_m,
                                0.2f, 1e-6f),
                "map similarity scaling also scales metric point uncertainty");
    const std::vector<cv::KeyPoint> preparedKeypoints =
        preparedQuery.keypoints;
    const cv::Mat preparedDescriptors = preparedQuery.descriptors.clone();
    const ORB_SLAM3::VisualLocalizationResult preparedResult =
        preparedLocalizer.LocalizePrepared(preparedQuery);
    const uint64_t preparedComparisonEndState = cv::theRNG().state;
    const uint64_t preparedRngState = 0x6c0de917ULL;
    cv::theRNG().state = preparedRngState;
    const ORB_SLAM3::VisualLocalizationResult repeatedPreparedResult =
        preparedLocalizer.LocalizePrepared(preparedQuery);
    const uint64_t repeatedPreparedEndState = cv::theRNG().state;
    cv::theRNG().state = preparedRngState;
    const ORB_SLAM3::VisualLocalizationResult repeatedPreparedResult2 =
        preparedLocalizer.LocalizePrepared(preparedQuery);
    const uint64_t repeatedPreparedEndState2 = cv::theRNG().state;
    const bool preparedPoseMatchesDirect =
        preparedResult.solved == result.solved &&
        (!preparedResult.solved ||
         (preparedResult.T_camera_map.matrix() -
          result.T_camera_map.matrix()).norm() < 1e-5f);
    ok &= Check(preparedResult.accepted == result.accepted &&
                    preparedResult.rejection_reason ==
                        result.rejection_reason &&
                    preparedResult.feature_count == result.feature_count &&
                    preparedResult.descriptor_matches ==
                        result.descriptor_matches &&
                    preparedResult.inliers == result.inliers &&
                    preparedPoseMatchesDirect &&
                    preparedComparisonEndState == directComparisonEndState,
                "prepared and direct localization produce the same result");
    ok &= Check(repeatedPreparedResult.accepted == preparedResult.accepted &&
                    repeatedPreparedResult.accepted ==
                        repeatedPreparedResult2.accepted &&
                    repeatedPreparedResult.rejection_reason ==
                        repeatedPreparedResult2.rejection_reason &&
                    repeatedPreparedResult.solved ==
                        repeatedPreparedResult2.solved &&
                    repeatedPreparedResult.inliers ==
                        repeatedPreparedResult2.inliers &&
                    repeatedPreparedResult.descriptor_matches ==
                        repeatedPreparedResult2.descriptor_matches &&
                    (!repeatedPreparedResult.solved ||
                     (repeatedPreparedResult.T_camera_map.matrix() -
                      repeatedPreparedResult2.T_camera_map.matrix()).norm() <
                         1e-5f) &&
                    repeatedPreparedEndState == repeatedPreparedEndState2 &&
                    preparedQuery.keypoints.size() ==
                        preparedKeypoints.size() &&
                    cv::countNonZero(preparedQuery.descriptors !=
                                     preparedDescriptors) == 0,
                "one prepared query can be reused without changing its result");

    // A periodic refresh with a verified temporal backup must not silently
    // invoke a full-map match. With no retrieval proposals it returns a
    // rejection, leaving the caller's temporal pose untouched; the normal
    // recovery entry point still solves the same query exhaustively.
    const auto boundedRefresh = geometryWeightedLocalizer.LocalizePrepared(
        preparedQuery, cv::Mat(), false);
    cv::theRNG().state = 0x317ab8dULL;
    const auto fullRecovery = geometryWeightedLocalizer.LocalizePrepared(preparedQuery);
    ok &= Check(!boundedRefresh.accepted &&
                    !boundedRefresh.retrieval_fallback_exhaustive &&
                    boundedRefresh.map_observations.empty() &&
                    boundedRefresh.rejection_reason ==
                        "no_refresh_candidates_temporal_backup" &&
                    fullRecovery.accepted,
                "bounded refresh defers to temporal backup while full recovery remains available");

    // Individual keyframe hypotheses must not combine descriptor matches
    // from separate map regions. A strong correct record should win over a
    // small shifted copy, while two equally strong shifted copies must be
    // rejected as ambiguous instead of reaching the legacy union fallback.
    const auto makeCandidateRecord = [](
        const ORB_SLAM3::VisualFeatureMap& map, uint64_t keyframeId,
        std::size_t firstFeature, std::size_t featureCount) {
        ORB_SLAM3::VisualKeyframeRecord record;
        record.keyframe_id = keyframeId;
        record.timestamp = static_cast<double>(keyframeId);
        record.camera_center = Eigen::Vector3f::Zero();
        record.descriptors = cv::Mat(static_cast<int>(featureCount), 32,
                                     CV_8U);
        record.feature_indices.reserve(featureCount);
        for (std::size_t offset = 0; offset < featureCount; ++offset) {
            const std::size_t featureIndex = firstFeature + offset;
            map.Features()[featureIndex].descriptor.reshape(1, 1).copyTo(
                record.descriptors.row(static_cast<int>(offset)));
            record.feature_indices.push_back(
                static_cast<uint32_t>(featureIndex));
        }
        return record;
    };
    const std::size_t baseFeatureCount = loadedMap.Size();
    ORB_SLAM3::VisualLocalizationConfig independentConfig = config;
    independentConfig.minimum_trusted_map_inliers = 12;
    independentConfig.record_lifecycle_evidence = false;
    independentConfig.retrieval.independent_keyframe_hypotheses = true;
    independentConfig.retrieval.allow_keyframe_candidates_with_appearance_bank =
        true;
    independentConfig.retrieval.top_keyframes = 2;
    independentConfig.retrieval.use_keyframe_coarse_index = false;

    ORB_SLAM3::VisualFeatureVector oneWeakCopyFeatures = loadedMap.Features();
    constexpr std::size_t weakCopyCount = 11;
    for (std::size_t index = 0; index < weakCopyCount; ++index) {
        ORB_SLAM3::VisualFeature shifted = loadedMap.Features()[index];
        shifted.position.x() += 3.0f;
        oneWeakCopyFeatures.push_back(std::move(shifted));
    }
    ORB_SLAM3::VisualFeatureMap oneWeakCopyMap;
    ok &= Check(oneWeakCopyMap.SetFeatures(std::move(oneWeakCopyFeatures),
                                           &error),
                "independent-hypothesis map accepts a weak shifted copy: " +
                    error);
    ORB_SLAM3::VisualKeyframeRecordVector oneWeakCopyRecords;
    oneWeakCopyRecords.push_back(makeCandidateRecord(
        oneWeakCopyMap, 301, 0, baseFeatureCount));
    oneWeakCopyRecords.push_back(makeCandidateRecord(
        oneWeakCopyMap, 302, baseFeatureCount, weakCopyCount));
    ORB_SLAM3::VisualKeyframeIndex oneWeakCopyIndex;
    ok &= Check(oneWeakCopyIndex.SetRecords(
                    std::move(oneWeakCopyRecords), oneWeakCopyMap.Size(),
                    &error,
                    oneWeakCopyMap.PrefixFingerprint(oneWeakCopyMap.Size()),
                    oneWeakCopyMap.Size()),
                "independent-hypothesis sidecar accepts two records: " +
                    error);
    ORB_SLAM3::VisualLocalizer independentLocalizer(
        oneWeakCopyMap, loadedCamera, independentConfig, &oneWeakCopyIndex);
    cv::theRNG().state = 0x77b13d29ULL;
    const ORB_SLAM3::VisualLocalizationResult independentWinner =
        independentLocalizer.LocalizePrepared(preparedQuery);
    const bool observationsComeOnlyFromWinner =
        !independentWinner.map_observations.empty() &&
        std::all_of(
            independentWinner.map_observations.begin(),
            independentWinner.map_observations.end(),
            [&](const ORB_SLAM3::GlobalMapObservation& observation) {
                return observation.feature_index >= 0 &&
                    static_cast<std::size_t>(observation.feature_index) <
                        baseFeatureCount;
            });
    ok &= Check(independentWinner.accepted &&
                    independentWinner.globally_trusted_pose &&
                    independentWinner.keyframe_hypotheses_attempted &&
                    independentWinner.keyframe_hypotheses_tested == 2 &&
                    independentWinner.keyframe_hypotheses_accepted == 1 &&
                    independentWinner.keyframe_hypothesis_winner_id == 301 &&
                    observationsComeOnlyFromWinner,
                "independent PnP selects the trusted record and keeps its observations isolated");

    ORB_SLAM3::VisualKeyframeRecordVector splitRecords;
    splitRecords.push_back(makeCandidateRecord(loadedMap, 351, 0, 20));
    splitRecords.push_back(makeCandidateRecord(loadedMap, 352, 20, 20));
    ORB_SLAM3::VisualKeyframeIndex splitIndex;
    ok &= Check(splitIndex.SetRecords(
                    std::move(splitRecords), loadedMap.Size(), &error,
                    loadedMap.PrefixFingerprint(loadedMap.Size()),
                    loadedMap.Size()),
                "same-pose records form a valid consensus fixture: " + error);
    ORB_SLAM3::VisualLocalizer splitLocalizer(
        loadedMap, loadedCamera, independentConfig, &splitIndex);
    cv::theRNG().state = 0x177c0a31ULL;
    const ORB_SLAM3::VisualLocalizationResult splitConsensus =
        splitLocalizer.LocalizePrepared(preparedQuery);
    ok &= Check(splitConsensus.accepted &&
                    splitConsensus.globally_trusted_pose &&
                    splitConsensus.keyframe_hypotheses_accepted == 2 &&
                    splitConsensus.keyframe_hypothesis_consensus_records == 2 &&
                    splitConsensus.keyframe_hypothesis_consensus_used &&
                    splitConsensus.inliers >= 35,
                "consistent per-keyframe poses are reverified as one consensus-only union");

    ORB_SLAM3::VisualLocalizationConfig verifiedUnionConfig =
        independentConfig;
    verifiedUnionConfig.minimum_trusted_map_inliers = 20;
    ORB_SLAM3::VisualKeyframeRecordVector verifiedUnionRecords;
    verifiedUnionRecords.push_back(
        makeCandidateRecord(loadedMap, 371, 0, 30));
    verifiedUnionRecords.push_back(
        makeCandidateRecord(loadedMap, 372, 30, 15));
    ORB_SLAM3::VisualKeyframeIndex verifiedUnionIndex;
    ok &= Check(verifiedUnionIndex.SetRecords(
                    std::move(verifiedUnionRecords), loadedMap.Size(),
                    &error, loadedMap.PrefixFingerprint(loadedMap.Size()),
                    loadedMap.Size()),
                "verified-union fixture accepts a strong anchor and weak group: " +
                    error);
    ORB_SLAM3::VisualLocalizer verifiedUnionLocalizer(
        loadedMap, loadedCamera, verifiedUnionConfig, &verifiedUnionIndex);
    cv::theRNG().state = 0x61c93e07ULL;
    const ORB_SLAM3::VisualLocalizationResult verifiedUnion =
        verifiedUnionLocalizer.LocalizePrepared(preparedQuery);
    ok &= Check(verifiedUnion.accepted &&
                    verifiedUnion.globally_trusted_pose &&
                    verifiedUnion.keyframe_hypotheses_accepted == 1 &&
                    verifiedUnion.keyframe_hypothesis_union_validated &&
                    verifiedUnion.inliers >= 40,
                "legacy union may add support only after matching the trusted per-keyframe pose");

    ORB_SLAM3::VisualFeatureVector twoStrongCopyFeatures =
        loadedMap.Features();
    for (const ORB_SLAM3::VisualFeature& feature : loadedMap.Features()) {
        ORB_SLAM3::VisualFeature shifted = feature;
        shifted.position.x() += 3.0f;
        twoStrongCopyFeatures.push_back(std::move(shifted));
    }
    ORB_SLAM3::VisualFeatureMap twoStrongCopyMap;
    ok &= Check(twoStrongCopyMap.SetFeatures(std::move(twoStrongCopyFeatures),
                                             &error),
                "ambiguity fixture accepts two strong shifted copies: " +
                    error);
    ORB_SLAM3::VisualKeyframeRecordVector twoStrongCopyRecords;
    twoStrongCopyRecords.push_back(makeCandidateRecord(
        twoStrongCopyMap, 401, 0, baseFeatureCount));
    twoStrongCopyRecords.push_back(makeCandidateRecord(
        twoStrongCopyMap, 402, baseFeatureCount, baseFeatureCount));
    ORB_SLAM3::VisualKeyframeIndex twoStrongCopyIndex;
    ok &= Check(twoStrongCopyIndex.SetRecords(
                    std::move(twoStrongCopyRecords), twoStrongCopyMap.Size(),
                    &error,
                    twoStrongCopyMap.PrefixFingerprint(twoStrongCopyMap.Size()),
                    twoStrongCopyMap.Size()),
                "ambiguity fixture sidecar accepts both records: " + error);
    ORB_SLAM3::VisualLocalizer ambiguousLocalizer(
        twoStrongCopyMap, loadedCamera, independentConfig,
        &twoStrongCopyIndex);
    cv::theRNG().state = 0x77b13d29ULL;
    const ORB_SLAM3::VisualLocalizationResult ambiguousHypotheses =
        ambiguousLocalizer.LocalizePrepared(preparedQuery);
    ok &= Check(!ambiguousHypotheses.accepted &&
                    !ambiguousHypotheses.solved &&
                    !ambiguousHypotheses.globally_trusted_pose &&
                    ambiguousHypotheses.keyframe_hypotheses_ambiguous &&
                    ambiguousHypotheses.keyframe_hypotheses_tested == 2 &&
                    ambiguousHypotheses.keyframe_hypotheses_accepted == 2 &&
                    ambiguousHypotheses.map_observations.empty() &&
                    ambiguousHypotheses.rejection_reason ==
                        "ambiguous_keyframe_pose_hypotheses",
                "conflicting strong per-keyframe poses are rejected without mixed-set fallback");

    cv::theRNG().state = 0x92431ULL;
    const ORB_SLAM3::VisualLocalizationResult trackedResult =
        preparedLocalizer.LocalizeTracked(
            preparedQuery, preparedResult.T_camera_map);
    ok &= Check(trackedResult.projection_tracking_attempted &&
                    trackedResult.projection_tracking_used &&
                    trackedResult.projected_landmarks > 0 &&
                    trackedResult.projection_matches >=
                        config.minimum_descriptor_matches &&
                    trackedResult.accepted,
                "projection-guided matching localizes from a reliable pose");

    const Sophus::SE3f badPrediction(
        Eigen::Matrix3f::Identity(), Eigen::Vector3f(100.0f, 0.0f, 0.0f));
    const ORB_SLAM3::VisualLocalizationResult badTrackedResult =
        preparedLocalizer.LocalizeTracked(preparedQuery, badPrediction);
    cv::theRNG().state = 0x92431ULL;
    const ORB_SLAM3::VisualLocalizationResult globalAfterBadPrediction =
        preparedLocalizer.LocalizePrepared(preparedQuery);
    ok &= Check(badTrackedResult.projection_tracking_attempted &&
                    !badTrackedResult.accepted &&
                    globalAfterBadPrediction.accepted,
                "global localization remains available after a bad projection");

    ORB_SLAM3::VisualQueryFeatures malformedPreparedQuery = preparedQuery;
    malformedPreparedQuery.descriptors = cv::Mat();
    ok &= Check(preparedLocalizer.LocalizePrepared(malformedPreparedQuery)
                        .rejection_reason == "invalid_query_features",
                "prepared query rejects keypoints without descriptors");
    malformedPreparedQuery = preparedQuery;
    malformedPreparedQuery.descriptors = cv::Mat(
        static_cast<int>(preparedQuery.keypoints.size()), 16, CV_8U,
        cv::Scalar(0));
    ok &= Check(preparedLocalizer.LocalizePrepared(malformedPreparedQuery)
                        .rejection_reason == "invalid_query_features",
                "prepared query rejects malformed descriptors");
    malformedPreparedQuery = preparedQuery;
    malformedPreparedQuery.image_width -= 1;
    ok &= Check(preparedLocalizer.LocalizePrepared(malformedPreparedQuery)
                        .rejection_reason ==
                    "invalid_image_resolution_or_type",
                "prepared query rejects the wrong image dimensions");

    // Use distorted pixels and a reordered query to exercise the interface
    // between PnP and the ideal-pixel reprojection edges. One invalid query
    // coordinate is skipped before PnP, so compact geometry indices must not
    // be confused with the original query feature indices.
    {
        const uint64_t savedObservationRngState = cv::theRNG().state;
        cv::theRNG().state = 0x91a337dULL;
        ORB_SLAM3::VisualCameraModel distortedCamera = loadedCamera;
        distortedCamera.distortion =
            {0.07547f, -0.03149f, 0.00102f, 0.00210f, -0.00094f};
        const cv::Mat K = (cv::Mat_<double>(3, 3) <<
            camera.fx, 0, camera.cx, 0, camera.fy, camera.cy, 0, 0, 1);
        cv::Mat rotation(3, 3, CV_64F), translation(3, 1, CV_64F), rvec;
        for (int row = 0; row < 3; ++row) {
            translation.at<double>(row) = trueTranslation(row);
            for (int column = 0; column < 3; ++column) {
                rotation.at<double>(row, column) = trueRotation(row, column);
            }
        }
        cv::Rodrigues(rotation, rvec);
        std::vector<cv::Point3f> points;
        for (const auto& feature : loadedMap.Features()) {
            points.emplace_back(feature.position.x(), feature.position.y(),
                                feature.position.z());
        }
        std::vector<cv::Point2f> distortedPixels;
        cv::projectPoints(points, rvec, translation, K,
                          distortedCamera.distortion, distortedPixels);
        ORB_SLAM3::VisualQueryFeatures distortedQuery;
        distortedQuery.image_width = camera.width;
        distortedQuery.image_height = camera.height;
        const int count = static_cast<int>(points.size());
        distortedQuery.descriptors = cv::Mat(count, 32, CV_8U);
        for (int queryIndex = 0; queryIndex < count; ++queryIndex) {
            const int featureIndex = count - 1 - queryIndex;
            cv::KeyPoint keypoint(distortedPixels[featureIndex], 31.0f);
            keypoint.octave = queryIndex % config.orb_levels;
            if (queryIndex == 0) keypoint.octave = -1;
            if (queryIndex == 1) keypoint.octave = config.orb_levels;
            if (queryIndex == 5) {
                keypoint.pt.x = std::numeric_limits<float>::quiet_NaN();
            }
            distortedQuery.keypoints.push_back(keypoint);
            loadedMap.Features()[featureIndex].descriptor.copyTo(
                distortedQuery.descriptors.row(queryIndex));
        }
        ORB_SLAM3::VisualLocalizationConfig observationConfig = config;
        observationConfig.retrieval.enabled = false;
        observationConfig.record_lifecycle_evidence = false;
        observationConfig.enable_quality_weighting = false;
        observationConfig.covariance_pixel_sigma_px = 4.0f;
        ORB_SLAM3::VisualLocalizer observationLocalizer(
            loadedMap, distortedCamera, observationConfig,
            &fullReferenceIndex);
        const auto observed = observationLocalizer.LocalizePrepared(distortedQuery);
        ok &= Check(observed.accepted &&
                        observed.map_observations.size() ==
                            static_cast<std::size_t>(observed.inliers) &&
                        observed.inliers >= count - 2,
                    "distorted query exports its finite PnP inliers");
        bool validObservations = true;
        bool nonzeroDistortion = false;
        bool highOctavePresent = false;
        bool invalidOctavePresent = false;
        std::vector<bool> seenQueries(count, false);
        for (const auto& observation : observed.map_observations) {
            const int queryIndex = observation.query_feature_index;
            if (queryIndex < 0 || queryIndex >= count || queryIndex == 5 ||
                seenQueries[queryIndex]) {
                validObservations = false;
                continue;
            }
            seenQueries[queryIndex] = true;
            const int featureIndex = count - 1 - queryIndex;
            const Eigen::Vector3f& worldPoint =
                loadedMap.Features()[featureIndex].position;
            const Eigen::Vector3f cameraPoint = trueCameraFromMap * worldPoint;
            const Eigen::Vector2f expectedPixel(
                camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx,
                camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy);
            const int queryOctave = distortedQuery.keypoints[queryIndex].octave;
            const int expectedOctave = queryOctave >= 0 &&
                    queryOctave < config.orb_levels ? queryOctave : -1;
            const float expectedWeight = 1.0f /
                (observationConfig.covariance_pixel_sigma_px *
                 observationConfig.covariance_pixel_sigma_px *
                 std::pow(config.orb_scale_factor,
                          2.0f * std::max(0, expectedOctave)));
            validObservations = validObservations &&
                observation.IsFinite() && observation.camera_index == 0 &&
                observation.octave == expectedOctave &&
                (observation.world_point - worldPoint).norm() < 1e-6f &&
                (observation.pixel - expectedPixel).norm() < 2e-3f &&
                std::abs(observation.information_weight - expectedWeight) < 1e-6f;
            const cv::Point2f& raw = distortedQuery.keypoints[queryIndex].pt;
            nonzeroDistortion = nonzeroDistortion ||
                (observation.pixel - Eigen::Vector2f(raw.x, raw.y)).norm() > 1.0f;
            highOctavePresent = highOctavePresent || expectedOctave >= 6;
            invalidOctavePresent = invalidOctavePresent || expectedOctave == -1;
        }
        ok &= Check(validObservations && nonzeroDistortion &&
                        highOctavePresent && invalidOctavePresent,
                    "exported observations preserve query identity, ideal pixels, "
                    "pyramid level and pixel-noise weight");
        cv::theRNG().state = savedObservationRngState;
    }

    // The information must describe the prior edge's actual SE(3) residual,
    // also when the camera is rotated and the map origin is far away. Merely
    // swapping OpenCV's rvec/tvec Hessian blocks fails this numerical check.
    ORB_SLAM3::VisualLocalizationConfig informationConfig = config;
    informationConfig.enable_quality_weighting = false;
    informationConfig.record_pnp_match_diagnostics = true;
    informationConfig.retrieval.enabled = false;
    informationConfig.weighted_refinement_iterations = 0;
    ORB_SLAM3::VisualLocalizer informationLocalizer(
        loadedMap, loadedCamera, informationConfig, &fullReferenceIndex);
    const auto informationResult =
        informationLocalizer.LocalizePrepared(preparedQuery);
    ok &= CheckPnPInformation(informationResult, loadedMap, loadedCamera);
    const Eigen::Matrix3f changedWorldRotation =
        (Eigen::AngleAxisf(0.65f, Eigen::Vector3f::UnitZ()) *
         Eigen::AngleAxisf(-0.4f, Eigen::Vector3f::UnitY())).toRotationMatrix();
    const Sophus::SE3f changedWorldFromOriginal(
        changedWorldRotation, Eigen::Vector3f(1000.0f, -2000.0f, 500.0f));
    ORB_SLAM3::VisualFeatureVector distantFeatures = loadedMap.Features();
    for (auto& feature : distantFeatures) {
        feature.position = changedWorldFromOriginal * feature.position;
    }
    ORB_SLAM3::VisualFeatureMap distantMap;
    ok &= Check(distantMap.SetFeatures(std::move(distantFeatures), &error),
                "translated/rotated map is valid: " + error);
    ORB_SLAM3::VisualKeyframeIndex distantReferenceIndex;
    ok &= Check(MakeReferenceIndex(distantMap, distantMap.Size(),
                                   &distantReferenceIndex, &error),
                "translated map has compatible provenance: " + error);
    ORB_SLAM3::VisualLocalizer distantLocalizer(
        distantMap, loadedCamera, informationConfig, &distantReferenceIndex);
    const auto distantResult = distantLocalizer.LocalizePrepared(preparedQuery);
    ok &= Check(distantResult.accepted &&
                    distantResult.inliers == informationResult.inliers,
                "same observations localize after a large world-coordinate change");
    ok &= CheckPnPInformation(distantResult, distantMap, loadedCamera);
    ok &= Check(std::abs(distantResult.pose_translation_sigma_m /
                            informationResult.pose_translation_sigma_m - 1.0f) < 0.01f &&
                    std::abs(distantResult.pose_rotation_sigma_rad /
                            informationResult.pose_rotation_sigma_rad - 1.0f) < 0.01f,
                "camera-centre and rotation uncertainty are independent of world origin");

    ORB_SLAM3::VisualLocalizationConfig diagnosticConfig = config;
    {
        auto qualityPolicy = config;
        qualityPolicy.enforce_global_prior_quality = true;
        qualityPolicy.global_prior_minimum_inliers = static_cast<int>(loadedMap.Size())+1;
        ORB_SLAM3::VisualLocalizer policyLocalizer(loadedMap,loadedCamera,qualityPolicy,&fullReferenceIndex);
        const auto policyResult = policyLocalizer.LocalizePrepared(preparedQuery);
        ok &= Check(!policyResult.accepted &&
            policyResult.rejection_reason.find("global_prior_few_inliers") != std::string::npos,
            "final prior quality rejects a hypothesis before candidate selection");
    }
    diagnosticConfig.record_lifecycle_evidence = false;
    diagnosticConfig.record_pnp_match_diagnostics = true;
    ORB_SLAM3::VisualLocalizer diagnosticLocalizer(
        loadedMap, loadedCamera, diagnosticConfig, &fullReferenceIndex);
    const ORB_SLAM3::VisualLocalizationResult diagnosed =
        diagnosticLocalizer.Localize(image);
    const std::size_t diagnosedInliers = static_cast<std::size_t>(
        std::count_if(
            diagnosed.pnp_match_diagnostics.begin(),
            diagnosed.pnp_match_diagnostics.end(),
            [](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
                return match.inlier;
            }));
    const bool diagnosedKnownBoundary = std::all_of(
        diagnosed.pnp_match_diagnostics.begin(),
        diagnosed.pnp_match_diagnostics.end(),
        [](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
            return match.appended == 0 && match.used_for_pnp &&
                   match.query_feature_index >= 0 &&
                   match.feature_index >= 0 &&
                   std::isfinite(match.reprojection_error_px);
        });
    ok &= Check(diagnosed.accepted &&
                    !diagnosed.pnp_match_diagnostics.empty() &&
                    diagnosed.pnp_match_diagnostics.size() ==
                        static_cast<std::size_t>(
                            diagnosed.descriptor_matches) &&
                    diagnosedInliers ==
                        static_cast<std::size_t>(diagnosed.inliers) &&
                    diagnosedKnownBoundary,
                "PnP diagnostics retain finite final correspondences and inliers");
    std::size_t lifecycleVisible = 0;
    std::size_t lifecycleMatched = 0;
    for (const auto& evidence : result.lifecycle_evidence) {
        lifecycleVisible += evidence.predicted_visible ? 1u : 0u;
        lifecycleMatched += evidence.matched ? 1u : 0u;
    }
    ok &= Check(lifecycleVisible > 0,
                "solved localization emits visible-feature evidence");
    ok &= Check(lifecycleMatched > 0,
                "solved localization emits geometrically matched evidence");
    if (result.solved) {
        const Eigen::Matrix<float, 3, 4> expected =
            trueCameraFromMap.matrix().template block<3, 4>(0, 0);
        const Eigen::Matrix<float, 3, 4> estimated =
            result.T_camera_map.matrix().template block<3, 4>(0, 0);
        ok &= Check((expected - estimated).norm() < 0.03f,
                    "recovered pose is close to ground truth");
    }

    const std::size_t indexedPrefix = loadedMap.Size() / 2;
    ORB_SLAM3::VisualKeyframeRecord attributionRecord;
    attributionRecord.keyframe_id = 1;
    attributionRecord.timestamp = 0.0;
    attributionRecord.camera_center = Eigen::Vector3f::Zero();
    attributionRecord.descriptors =
        loadedMap.Features()[0].descriptor.reshape(1, 1).clone();
    attributionRecord.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecordVector attributionRecords;
    attributionRecords.push_back(std::move(attributionRecord));
    ORB_SLAM3::VisualKeyframeIndex attributionIndex;
    ok &= Check(attributionIndex.SetRecords(
                    std::move(attributionRecords), indexedPrefix, &error,
                    loadedMap.PrefixFingerprint(indexedPrefix)),
                "attribution sidecar accepts a valid feature prefix: " + error);
    ORB_SLAM3::VisualLocalizationConfig attributionConfig = config;
    attributionConfig.retrieval.enabled = false;
    attributionConfig.record_lifecycle_evidence = false;
    attributionConfig.record_pnp_match_diagnostics = true;

    ORB_SLAM3::VisualKeyframeIndex shortTrustedPrefixIndex;
    ok &= Check(MakeReferenceIndex(loadedMap, 12,
                                   &shortTrustedPrefixIndex, &error),
                "short trusted prefix index is valid: " + error);
    ORB_SLAM3::VisualLocalizationConfig appendedCannotRescueConfig =
        attributionConfig;
    appendedCannotRescueConfig.minimum_inliers = 14;
    appendedCannotRescueConfig.minimum_inlier_ratio = 0.0f;
    appendedCannotRescueConfig.minimum_trusted_map_inliers = 10;
    ORB_SLAM3::VisualLocalizer appendedCannotRescueLocalizer(
        loadedMap, loadedCamera, appendedCannotRescueConfig,
        &shortTrustedPrefixIndex);
    const ORB_SLAM3::VisualLocalizationResult appendedCannotRescue =
        appendedCannotRescueLocalizer.Localize(image);
    ok &= Check(appendedCannotRescue.solved &&
                    !appendedCannotRescue.accepted &&
                    appendedCannotRescue.globally_trusted_pose &&
                    appendedCannotRescue.inliers <
                        appendedCannotRescueConfig.minimum_inliers &&
                    appendedCannotRescue.appended_landmark_inliers > 0,
                "unverified appended matches cannot lift a weak trusted pose over the inlier gate: solved=" +
                    std::to_string(appendedCannotRescue.solved) +
                    " accepted=" + std::to_string(appendedCannotRescue.accepted) +
                    " trusted=" + std::to_string(appendedCannotRescue.globally_trusted_pose) +
                    " inliers=" + std::to_string(appendedCannotRescue.inliers) +
                    " trusted_inliers=" + std::to_string(appendedCannotRescue.trusted_map_inliers) +
                    " appended=" + std::to_string(appendedCannotRescue.appended_landmark_inliers) +
                    " reason=" + appendedCannotRescue.rejection_reason);

    ORB_SLAM3::VisualLocalizer attributionLocalizer(
        loadedMap, loadedCamera, attributionConfig, &attributionIndex);
    const ORB_SLAM3::VisualLocalizationResult attributed =
        attributionLocalizer.Localize(image);
    ok &= Check(attributed.accepted &&
                    attributed.appended_landmark_boundary_known &&
                    attributed.indexed_feature_count ==
                        static_cast<int>(indexedPrefix),
                "compatible sidecar exposes the appended-landmark boundary");
    ok &= Check(attributed.appended_landmark_matches > 0 &&
                    attributed.appended_landmark_inliers > 0 &&
                    attributed.appended_landmark_inliers <=
                        attributed.appended_landmark_matches &&
                    attributed.trusted_map_inliers ==
                        attributed.reference_landmark_inliers +
                            attributed.verified_appended_landmark_inliers &&
                    attributed.appended_landmark_inlier_ratio > 0.0f &&
                    attributed.appended_landmark_inlier_ratio <= 1.0f,
                "appended landmark matches and PnP inliers are counted");

    const int diagnosticAppendedMatches = static_cast<int>(std::count_if(
        attributed.pnp_match_diagnostics.begin(),
        attributed.pnp_match_diagnostics.end(),
        [](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
            return match.appended == 1;
        }));
    const int diagnosticAppendedInliers = static_cast<int>(std::count_if(
        attributed.pnp_match_diagnostics.begin(),
        attributed.pnp_match_diagnostics.end(),
        [](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
            return match.appended == 1 && match.inlier;
        }));
    const int unverifiedAppendedPoseInputs = static_cast<int>(std::count_if(
        attributed.pnp_match_diagnostics.begin(),
        attributed.pnp_match_diagnostics.end(),
        [&](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
            return match.appended == 1 &&
                   match.feature_index >= 0 &&
                   static_cast<std::size_t>(match.feature_index) >=
                       indexedPrefix &&
                   !loadedMap.Features()[static_cast<std::size_t>(
                       match.feature_index)].globally_verified &&
                   match.used_for_pnp;
        }));
    ok &= Check(diagnosticAppendedMatches ==
                        attributed.appended_landmark_matches &&
                    diagnosticAppendedInliers ==
                        attributed.appended_landmark_inliers &&
                    unverifiedAppendedPoseInputs == 0 &&
                    std::all_of(
                        attributed.map_observations.begin(),
                        attributed.map_observations.end(),
                        [&](const ORB_SLAM3::GlobalMapObservation& observation) {
                            return observation.feature_index >= 0 &&
                                (static_cast<std::size_t>(
                                     observation.feature_index) < indexedPrefix ||
                                 loadedMap.Features()[static_cast<std::size_t>(
                                     observation.feature_index)].globally_verified);
                        }),
                "unverified appended matches are checked but cannot steer PnP or SLAM");

    ORB_SLAM3::VisualKeyframeRecord fullyIndexedAttributionRecord;
    auto quarantinedConfig = attributionConfig;
    quarantinedConfig.exclude_unverified_appended_descriptors = true;
    ORB_SLAM3::VisualLocalizer quarantinedLocalizer(
        loadedMap, loadedCamera, quarantinedConfig, &attributionIndex);
    const auto quarantined = quarantinedLocalizer.Localize(image);
    ok &= Check(quarantined.accepted &&
                    std::all_of(quarantined.pnp_match_diagnostics.begin(),
                        quarantined.pnp_match_diagnostics.end(),
                        [&](const ORB_SLAM3::VisualPnPMatchDiagnostic& match) {
                            return match.appended != 1 ||
                                (match.feature_index >= 0 && loadedMap.Features()[
                                    static_cast<std::size_t>(match.feature_index)].globally_verified);
                        }),
                "expanded-map descriptor matching excludes unverified new competitors");
    fullyIndexedAttributionRecord.keyframe_id = 2;
    fullyIndexedAttributionRecord.timestamp = 0.0;
    fullyIndexedAttributionRecord.camera_center = Eigen::Vector3f::Zero();
    fullyIndexedAttributionRecord.descriptors =
        loadedMap.Features()[0].descriptor.reshape(1, 1).clone();
    fullyIndexedAttributionRecord.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecordVector fullyIndexedAttributionRecords;
    fullyIndexedAttributionRecords.push_back(
        std::move(fullyIndexedAttributionRecord));
    ORB_SLAM3::VisualKeyframeIndex fullyIndexedAttributionIndex;
    ok &= Check(fullyIndexedAttributionIndex.SetRecords(
                    std::move(fullyIndexedAttributionRecords),
                    loadedMap.Size(), &error,
                    loadedMap.PrefixFingerprint(loadedMap.Size()),
                    indexedPrefix),
                "fully indexed sidecar preserves reference provenance: " +
                    error);
    ORB_SLAM3::VisualLocalizer fullyIndexedAttributionLocalizer(
        loadedMap, loadedCamera, attributionConfig,
        &fullyIndexedAttributionIndex);
    const ORB_SLAM3::VisualLocalizationResult fullyIndexedAttributed =
        fullyIndexedAttributionLocalizer.Localize(image);
    ok &= Check(fullyIndexedAttributed.accepted &&
                    fullyIndexedAttributed.indexed_feature_count ==
                        static_cast<int>(indexedPrefix) &&
                    fullyIndexedAttributed.appended_landmark_matches > 0 &&
                    fullyIndexedAttributed.appended_landmark_inliers > 0,
                "suffix attribution is independent of retrieval index extent");

    ORB_SLAM3::VisualKeyframeRecord candidateOnlyRecord;
    candidateOnlyRecord.keyframe_id = 3;
    candidateOnlyRecord.timestamp = 0.0;
    candidateOnlyRecord.camera_center = Eigen::Vector3f::Zero();
    candidateOnlyRecord.descriptors =
        loadedMap.Features()[0].descriptor.reshape(1, 1).clone();
    candidateOnlyRecord.feature_indices.push_back(0);
    ORB_SLAM3::VisualKeyframeRecordVector candidateOnlyRecords;
    candidateOnlyRecords.push_back(std::move(candidateOnlyRecord));
    ORB_SLAM3::VisualKeyframeIndex candidateOnlyIndex;
    ok &= Check(candidateOnlyIndex.SetRecords(
                    std::move(candidateOnlyRecords), loadedMap.Size(), &error,
                    loadedMap.PrefixFingerprint(loadedMap.Size()), 1),
                "candidate-only sidecar retains one original reference feature: " +
                    error);
    ORB_SLAM3::VisualLocalizer candidateOnlyLocalizer(
        loadedMap, loadedCamera, attributionConfig, &candidateOnlyIndex);
    const ORB_SLAM3::VisualLocalizationResult candidateOnly =
        candidateOnlyLocalizer.Localize(image);
    ok &= Check(!candidateOnly.solved && !candidateOnly.accepted &&
                    !candidateOnly.globally_trusted_pose &&
                    candidateOnly.rejection_reason ==
                        "too_few_trusted_geometry_matches",
                "unverified appended-only matches cannot produce a pose");

    ORB_SLAM3::VisualFeatureVector verifiedFeatures = loadedMap.Features();
    for (std::size_t index = 1; index < verifiedFeatures.size(); ++index) {
        verifiedFeatures[index].globally_verified = true;
        verifiedFeatures[index].trusted_map_validation_count = 2;
    }
    ORB_SLAM3::VisualFeatureMap verifiedMap;
    ok &= Check(verifiedMap.SetFeatures(std::move(verifiedFeatures), &error),
                "verified appended feature map is valid: " + error);
    ORB_SLAM3::VisualLocalizer verifiedLocalizer(
        verifiedMap, loadedCamera, attributionConfig, &candidateOnlyIndex);
    const ORB_SLAM3::VisualLocalizationResult verifiedOnly =
        verifiedLocalizer.Localize(image);
    ok &= Check(verifiedOnly.accepted &&
                    verifiedOnly.verified_appended_landmark_inliers >=
                        attributionConfig.minimum_trusted_map_inliers &&
                    verifiedOnly.globally_trusted_pose,
                "verified appended landmarks can support a later global pose");

    // Global retrieval is a proposal stage, not a second pose estimator. A
    // map larger than the candidate budget should still localize using the
    // highest-voted active landmarks, and an intentionally undersized
    // proposal must fall back to exhaustive matching before reporting a
    // failure. The distractors use valid descriptors/positions so this test
    // exercises the real descriptor-index mapping rather than a mock path.
    ORB_SLAM3::VisualFeatureVector denseRetrievalFeatures =
        loadedMap.Features();
    cv::RNG distractorRng(0x91a7c0de);
    const std::size_t baseRetrievalSize = denseRetrievalFeatures.size();
    const std::size_t distractorCount = 320;
    denseRetrievalFeatures.reserve(baseRetrievalSize + distractorCount);
    for (std::size_t index = 0; index < distractorCount; ++index) {
        ORB_SLAM3::VisualFeature distractor;
        distractor.position = Eigen::Vector3f(
            100.0f + static_cast<float>(index),
            40.0f + 0.37f * static_cast<float>(index % 31),
            20.0f + 0.19f * static_cast<float>(index % 47));
        distractor.descriptor = cv::Mat(1, 32, CV_8U);
        distractorRng.fill(distractor.descriptor, cv::RNG::UNIFORM, 0, 256);
        distractor.observations = 1;
        denseRetrievalFeatures.push_back(std::move(distractor));
    }
    ORB_SLAM3::VisualFeatureMap denseRetrievalMap;
    ok &= Check(denseRetrievalMap.SetFeatures(
                    std::move(denseRetrievalFeatures), &error),
                "dense retrieval map accepts distractors: " + error);
    ok &= Check(denseRetrievalMap.Size() > 320,
                "dense retrieval map exceeds retrieval candidate budget");
    ORB_SLAM3::VisualKeyframeIndex denseRetrievalIndex;
    ok &= Check(MakeReferenceIndex(denseRetrievalMap,
                                   denseRetrievalMap.Size(),
                                   &denseRetrievalIndex, &error),
                "dense retrieval map has compatible provenance: " + error);

    ORB_SLAM3::VisualLocalizationConfig retrievalConfig = config;
    retrievalConfig.retrieval.enabled = true;
    retrievalConfig.retrieval.top_k_per_query = 2;
    retrievalConfig.retrieval.maximum_candidates = 64;
    retrievalConfig.retrieval.minimum_candidates = 8;
    retrievalConfig.retrieval.maximum_hamming_distance = 32;
    ORB_SLAM3::VisualLocalizer retrievalLocalizer(
        denseRetrievalMap, loadedCamera, retrievalConfig,
        &denseRetrievalIndex);
    const ORB_SLAM3::VisualLocalizationResult retrieved =
        retrievalLocalizer.Localize(image);
    ok &= Check(retrieved.retrieval_voted_features >=
                    retrievalConfig.retrieval.minimum_candidates,
                "global retrieval accumulates descriptor votes");
    ok &= Check(retrieved.retrieval_candidates > 0 &&
                    retrieved.retrieval_candidates <=
                        retrievalConfig.retrieval.maximum_candidates,
                "global retrieval respects candidate budget");
    ok &= Check(retrieved.accepted && !retrieved.retrieval_fallback_exhaustive,
                "candidate-restricted PnP succeeds without exhaustive fallback: " +
                    retrieved.rejection_reason);
    if (retrieved.accepted) {
        ok &= Check((retrieved.T_camera_map.matrix() -
                     trueCameraFromMap.matrix()).norm() < 0.03f,
                    "candidate-restricted pose retains descriptor index mapping");
    }

    ORB_SLAM3::VisualFeatureVector bankRetrievalFeatures =
        denseRetrievalMap.Features();
    if (!bankRetrievalFeatures.empty()) {
        ORB_SLAM3::VisualFeature& bankFeature = bankRetrievalFeatures.front();
        cv::Mat alternateDescriptor = bankFeature.descriptor.clone();
        alternateDescriptor.at<unsigned char>(0, 0) ^= 0xff;
        bankFeature.descriptors.clear();
        bankFeature.descriptors.push_back(bankFeature.descriptor.clone());
        bankFeature.descriptors.push_back(std::move(alternateDescriptor));
    }
    ORB_SLAM3::VisualFeatureMap bankRetrievalMap;
    ok &= Check(bankRetrievalMap.SetFeatures(
                    std::move(bankRetrievalFeatures), &error),
                "appearance-bank retrieval map is valid: " + error);
    ORB_SLAM3::VisualKeyframeIndex bankRetrievalIndex;
    ok &= Check(MakeFullFeatureReferenceIndex(
                    bankRetrievalMap, &bankRetrievalIndex, &error),
                "appearance-bank retrieval index covers map: " + error);
    ORB_SLAM3::VisualLocalizationConfig bankFallbackConfig =
        retrievalConfig;
    ORB_SLAM3::VisualLocalizer bankFallbackLocalizer(
        bankRetrievalMap, loadedCamera, bankFallbackConfig,
        &bankRetrievalIndex);
    const ORB_SLAM3::VisualLocalizationResult bankFallback =
        bankFallbackLocalizer.Localize(image);
    ok &= Check(bankFallback.keyframe_retrieval_fallback_landmark &&
                    bankFallback.accepted,
                "appearance-bank retrieval keeps the default landmark fallback");

    ORB_SLAM3::VisualLocalizationConfig bankProposalConfig =
        retrievalConfig;
    bankProposalConfig.retrieval
        .allow_keyframe_candidates_with_appearance_bank = true;
    ORB_SLAM3::VisualLocalizer bankProposalLocalizer(
        bankRetrievalMap, loadedCamera, bankProposalConfig,
        &bankRetrievalIndex);
    const ORB_SLAM3::VisualLocalizationResult bankProposal =
        bankProposalLocalizer.Localize(image);
    ok &= Check(!bankProposal.keyframe_retrieval_fallback_landmark &&
                    bankProposal.accepted &&
                    !bankProposal.retrieval_fallback_exhaustive,
                "appearance-bank keyframe proposal localizes without fallback: " +
                    bankProposal.rejection_reason);
    if (bankProposal.accepted) {
        ok &= Check((bankProposal.T_camera_map.matrix() -
                     trueCameraFromMap.matrix()).norm() < 0.03f,
                    "appearance-bank proposal retains accurate PnP");
    }

    ORB_SLAM3::VisualLocalizationConfig fallbackRetrievalConfig =
        retrievalConfig;
    fallbackRetrievalConfig.retrieval.maximum_candidates = 4;
    fallbackRetrievalConfig.retrieval.minimum_candidates = 4;
    fallbackRetrievalConfig.record_pnp_match_diagnostics = true;
    ORB_SLAM3::VisualLocalizer fallbackRetrievalLocalizer(
        denseRetrievalMap, loadedCamera, fallbackRetrievalConfig,
        &denseRetrievalIndex);
    const ORB_SLAM3::VisualLocalizationResult fallbackRetrieved =
        fallbackRetrievalLocalizer.Localize(image);
    ok &= Check(fallbackRetrieved.retrieval_candidates == 4,
                "undersized retrieval proposal is reported");
    ok &= Check(fallbackRetrieved.retrieval_fallback_exhaustive &&
                    fallbackRetrieved.accepted,
                "failed candidate proposal falls back to exhaustive PnP: " +
                    fallbackRetrieved.rejection_reason);
    ok &= Check(fallbackRetrieved.pnp_match_diagnostics.size() ==
                    static_cast<std::size_t>(
                        fallbackRetrieved.descriptor_matches) &&
                    fallbackRetrieved.pnp_match_diagnostics.size() > 4,
                "PnP diagnostics retain only the selected exhaustive attempt");

    // Projection-only visibility is deliberately conservative. Add a valid
    // map landmark whose projection is in an image region with no detected
    // keypoint; it must not be aged by lifecycle evidence. Disabling the
    // nearby-keypoint gate is an explicit diagnostic mode and should expose
    // that same projected landmark.
    ORB_SLAM3::VisualFeatureVector visibilityFeatures = loadedMap.Features();
    ORB_SLAM3::VisualFeature visibilityOnly;
    const Eigen::Vector3f visibilityCameraPoint(
        (4.0f - cx) * 2.7f / fx, (4.0f - cy) * 2.7f / fy, 2.7f);
    visibilityOnly.position = trueCameraFromMap.inverse() *
        visibilityCameraPoint;
    visibilityOnly.descriptor = MakeDescriptor(251);
    visibilityOnly.observations = 2;
    const std::size_t visibilityOnlyIndex = visibilityFeatures.size();
    visibilityFeatures.push_back(std::move(visibilityOnly));
    ORB_SLAM3::VisualFeatureMap visibilityMap;
    ok &= Check(visibilityMap.SetFeatures(std::move(visibilityFeatures),
                                          &error),
                "visibility test map accepts projected landmark: " + error);
    ORB_SLAM3::VisualKeyframeIndex visibilityReferenceIndex;
    ok &= Check(MakeReferenceIndex(visibilityMap, loadedMap.Size(),
                                   &visibilityReferenceIndex, &error),
                "visibility map retains trusted reference prefix: " + error);
    ORB_SLAM3::VisualLocalizationConfig visibilityConfig = config;
    visibilityConfig.retrieval.enabled = false;
    visibilityConfig.lifecycle_require_nearby_keypoint = true;
    visibilityConfig.lifecycle_keypoint_radius_px = 4.0f;
    ORB_SLAM3::VisualLocalizer visibilityLocalizer(
        visibilityMap, loadedCamera, visibilityConfig,
        &visibilityReferenceIndex);
    const ORB_SLAM3::VisualLocalizationResult gatedVisibility =
        visibilityLocalizer.Localize(image);
    bool projectedWithoutNearbyKeypoint = false;
    for (const auto& evidence : gatedVisibility.lifecycle_evidence) {
        projectedWithoutNearbyKeypoint = projectedWithoutNearbyKeypoint ||
            evidence.feature_index == visibilityOnlyIndex;
    }
    ok &= Check(!projectedWithoutNearbyKeypoint,
                "nearby-keypoint gate suppresses unsupported visibility");
    visibilityConfig.lifecycle_require_nearby_keypoint = false;
    ORB_SLAM3::VisualLocalizer ungatedVisibilityLocalizer(
        visibilityMap, loadedCamera, visibilityConfig,
        &visibilityReferenceIndex);
    const ORB_SLAM3::VisualLocalizationResult ungatedVisibility =
        ungatedVisibilityLocalizer.Localize(image);
    projectedWithoutNearbyKeypoint = false;
    for (const auto& evidence : ungatedVisibility.lifecycle_evidence) {
        projectedWithoutNearbyKeypoint = projectedWithoutNearbyKeypoint ||
            evidence.feature_index == visibilityOnlyIndex;
    }
    ok &= Check(projectedWithoutNearbyKeypoint,
                "projection-only lifecycle diagnostic exposes landmark: solved=" +
                    std::to_string(ungatedVisibility.solved) +
                    " accepted=" + std::to_string(ungatedVisibility.accepted) +
                    " lifecycle=" + std::to_string(
                        ungatedVisibility.lifecycle_evidence.size()));

    // An image with no usable structure must be rejected rather than yielding
    // an uninitialized pose.
    const cv::Mat blank(image.size(), CV_8UC1, cv::Scalar(127));
    const ORB_SLAM3::VisualLocalizationResult rejected = localizer.Localize(blank);
    ok &= Check(!rejected.accepted && !rejected.solved,
                "featureless query is rejected");

    // The update accumulator is tested independently from PnP.  In
    // particular, observations from one image must not count as independent
    // confirmations, while temporally separated and geometrically consistent
    // observations must eventually become a new library record.
    ORB_SLAM3::VisualFeatureVector baseFeatures;
    ORB_SLAM3::VisualFeature baseFeature;
    baseFeature.position = Eigen::Vector3f::Zero();
    baseFeature.descriptor = MakeDescriptor(17);
    baseFeature.observations = 5;
    baseFeatures.push_back(std::move(baseFeature));

    ORB_SLAM3::VisualFeatureMap updateMap;
    ok &= Check(updateMap.SetFeatures(std::move(baseFeatures), &error),
                "update test map accepts base feature: " + error);

    ORB_SLAM3::VisualFeatureMapUpdateConfig updateConfig;
    updateConfig.max_features = 10;
    updateConfig.minimum_confirmations = 3;
    updateConfig.minimum_frame_gap = 3;
    updateConfig.maximum_position_spread_m = 0.05f;
    updateConfig.maximum_descriptor_distance = 10;
    updateConfig.existing_position_tolerance_m = 0.10f;
    updateConfig.maximum_pending_clusters = 10;
    const Eigen::Vector3f newPosition(2.0f, 1.0f, 3.0f);
    const cv::Mat newDescriptor = MakeDescriptor(33);

    ORB_SLAM3::VisualFeatureObservationVector sameFrame;
    sameFrame.push_back(MakeObservation(newPosition, newDescriptor, 10));
    sameFrame.push_back(MakeObservation(newPosition, newDescriptor, 10));
    sameFrame.push_back(MakeObservation(newPosition, newDescriptor, 10));
    ORB_SLAM3::VisualFeatureMapUpdateReport updateReport;
    ok &= Check(updateMap.AppendConfirmedObservations(
                    sameFrame, updateConfig, &updateReport, &error),
                "same-frame update observations are processed: " + error);
    ok &= Check(updateMap.Size() == 1 &&
                    updateReport.confirmed_features == 0 &&
                    updateReport.pending_clusters == 1,
                "same-frame observations do not confirm a feature");

    ORB_SLAM3::VisualFeatureObservationVector shortGap;
    shortGap.push_back(MakeObservation(newPosition, newDescriptor, 11));
    ok &= Check(updateMap.AppendConfirmedObservations(
                    shortGap, updateConfig, &updateReport, &error),
                "short-gap update observation is processed: " + error);
    ok &= Check(updateMap.Size() == 1 && updateReport.confirmed_features == 0,
                "an observation inside the frame gap remains pending");

    ORB_SLAM3::VisualFeatureObservationVector secondSupport;
    secondSupport.push_back(MakeObservation(newPosition, newDescriptor, 13));
    ok &= Check(updateMap.AppendConfirmedObservations(
                    secondSupport, updateConfig, &updateReport, &error),
                "second temporally separated observation is processed: " + error);
    ok &= Check(updateMap.Size() == 1 && updateReport.confirmed_features == 0,
                "two independent observations are still below confirmation floor");

    ORB_SLAM3::VisualFeatureObservationVector thirdSupport;
    thirdSupport.push_back(MakeObservation(newPosition, newDescriptor, 16));
    ok &= Check(updateMap.AppendConfirmedObservations(
                    thirdSupport, updateConfig, &updateReport, &error),
                "third temporally separated observation is processed: " + error);
    ok &= Check(updateMap.Size() == 2 && updateReport.confirmed_features == 1,
                "three temporally separated observations confirm one feature");
    const uint32_t untrackedPromotedCount =
        updateMap.Features()[1].observations;
    ORB_SLAM3::VisualFeatureObservationVector untrackedPromotedTooSoon;
    untrackedPromotedTooSoon.push_back(MakeObservation(
        newPosition, newDescriptor, 17));
    ok &= Check(updateMap.AppendConfirmedObservations(
                    untrackedPromotedTooSoon, updateConfig, &updateReport,
                    &error),
                "untracked promoted-feature evidence is processed: " + error);
    ok &= Check(updateReport.matched_existing_features == 1 &&
                    updateMap.Features()[1].observations ==
                        untrackedPromotedCount,
                "untracked pending time state follows a promoted feature");

    // RGB-only online additions require triangulated support and bounded
    // position uncertainty.  When several independent supports are accepted,
    // the persistent landmark is re-estimated with inverse-variance weights.
    ORB_SLAM3::VisualFeatureMap qualityMap;
    ORB_SLAM3::VisualFeature qualityBase;
    qualityBase.position = Eigen::Vector3f::Zero();
    qualityBase.descriptor = MakeDescriptor(41);
    qualityBase.observations = 2;
    ORB_SLAM3::VisualFeatureVector qualityFeatures;
    qualityFeatures.push_back(std::move(qualityBase));
    ok &= Check(qualityMap.SetFeatures(std::move(qualityFeatures), &error),
                "quality-gated map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig qualityConfig = updateConfig;
    qualityConfig.minimum_frame_gap = 1;
    qualityConfig.existing_position_tolerance_m = 0.5f;
    qualityConfig.minimum_triangulation_observations = 2;
    qualityConfig.maximum_position_uncertainty_m = 0.25f;
    ORB_SLAM3::VisualFeatureObservation rejectedGeometry = MakeObservation(
        Eigen::Vector3f(0.1f, 0.0f, 0.0f), MakeDescriptor(41), 0);
    rejectedGeometry.geometry_source =
        ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
    rejectedGeometry.triangulation_observations = 1;
    rejectedGeometry.position_uncertainty_m = 0.05f;
    ok &= Check(qualityMap.AppendConfirmedObservations(
                    {rejectedGeometry}, qualityConfig, &updateReport, &error),
                "low-support observation is processed: " + error);
    ok &= Check(updateReport.triangulation_rejections == 1 &&
                    updateReport.valid_observations == 0,
                "low triangulation support is rejected");
    ORB_SLAM3::VisualFeatureObservation rejectedUncertainty = MakeObservation(
        Eigen::Vector3f(0.1f, 0.0f, 0.0f), MakeDescriptor(41), 1);
    rejectedUncertainty.geometry_source =
        ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
    rejectedUncertainty.triangulation_observations = 3;
    rejectedUncertainty.position_uncertainty_m = 0.5f;
    ok &= Check(qualityMap.AppendConfirmedObservations(
                    {rejectedUncertainty}, qualityConfig, &updateReport,
                    &error),
                "high-uncertainty observation is processed: " + error);
    ok &= Check(updateReport.uncertainty_rejections == 1 &&
                    updateReport.valid_observations == 0,
                "high position uncertainty is rejected");

    ORB_SLAM3::VisualFeatureObservation qualityFirst = MakeObservation(
        Eigen::Vector3f(0.1f, 0.0f, 0.0f), MakeDescriptor(41), 2);
    qualityFirst.geometry_source =
        ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
    qualityFirst.triangulation_observations = 3;
    qualityFirst.position_uncertainty_m = 0.05f;
    ORB_SLAM3::VisualFeatureObservation qualitySecond = MakeObservation(
        Eigen::Vector3f(0.3f, 0.0f, 0.0f), MakeDescriptor(41), 3);
    qualitySecond.geometry_source =
        ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
    qualitySecond.triangulation_observations = 3;
    qualitySecond.position_uncertainty_m = 0.20f;
    ok &= Check(qualityMap.AppendConfirmedObservations(
                    {qualityFirst, qualitySecond}, qualityConfig,
                    &updateReport, &error),
                "multi-view quality observations are processed: " + error);
    ok &= Check(updateReport.matched_existing_features == 2 &&
                    updateReport.reoptimized_existing_features == 1 &&
                    qualityMap.Features()[0].position.x() > 0.1f &&
                    qualityMap.Features()[0].position.x() < 0.16f,
                "existing landmark is re-estimated with uncertainty weights");

    // A caller may request an input-observation to persistent-feature mapping
    // for construction of real query keyframe records. Only observations
    // compatible with the final feature descriptor are linked. When a pending
    // cluster is promoted in this call, every accepted member is backfilled.
    // A duplicate from one frame remains linked without adding a confirmation.
    ORB_SLAM3::VisualFeatureVector associationBaseFeatures;
    ORB_SLAM3::VisualFeature associationBase;
    associationBase.position = Eigen::Vector3f::Zero();
    associationBase.descriptor = MakeDescriptor(12);
    associationBase.observations = 2;
    associationBaseFeatures.push_back(std::move(associationBase));
    ORB_SLAM3::VisualFeatureMap associationMap;
    ok &= Check(associationMap.SetFeatures(
                    std::move(associationBaseFeatures), &error),
                "association map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig associationConfig = updateConfig;
    associationConfig.minimum_confirmations = 2;
    associationConfig.minimum_frame_gap = 1;
    ORB_SLAM3::VisualFeatureObservationVector associationObservations;
    associationObservations.push_back(MakeObservation(
        Eigen::Vector3f(0.02f, 0.0f, 0.0f), MakeDescriptor(91), 4));
    associationObservations.push_back(MakeObservation(
        newPosition, newDescriptor, 10));
    associationObservations.push_back(MakeObservation(
        newPosition, newDescriptor, 10));
    associationObservations.push_back(MakeObservation(
        newPosition, newDescriptor, 11));
    ORB_SLAM3::VisualFeatureObservationAssociationVector associations;
    ok &= Check(associationMap.AppendConfirmedObservations(
                    associationObservations, associationConfig,
                    &updateReport, &error, &associations),
                "update returns observation associations: " + error);
    ok &= Check(associationMap.Size() == 2 && associations.size() == 4 &&
                    associations[0] ==
                        ORB_SLAM3::kInvalidVisualFeatureIndex &&
                    associations[1] == 1 &&
                    associations[2] == 1 && associations[3] == 1,
                "only descriptor-compatible observations are associated");
    ok &= Check(associationMap.Features()[0].observations == 2 &&
                    updateReport.matched_existing_features == 0,
                "descriptor-incompatible observations do not update old features");
    ok &= Check(associationMap.Features()[1].observations == 2,
                "same-frame associated duplicate is not a confirmation");

    // Existing library features are not duplicated by update observations.
    ORB_SLAM3::VisualFeatureObservationVector existing;
    existing.push_back(MakeObservation(
        Eigen::Vector3f(0.03f, 0.0f, 0.0f), MakeDescriptor(17), 20));
    ok &= Check(updateMap.AppendConfirmedObservations(
                    existing, updateConfig, &updateReport, &error),
                "existing-feature observation is processed: " + error);
    ok &= Check(updateMap.Size() == 2 &&
                    updateReport.matched_existing_features == 1,
                "nearby existing feature is not appended");

    // An incompatible nearest feature must not hide a slightly farther
    // descriptor-compatible feature inside the same spatial gate.
    ORB_SLAM3::VisualFeatureVector fallbackSelectionFeatures;
    ORB_SLAM3::VisualFeature fallbackNearest;
    fallbackNearest.position = Eigen::Vector3f::Zero();
    fallbackNearest.descriptor = MakeDescriptor(0);
    fallbackNearest.observations = 4;
    fallbackSelectionFeatures.push_back(std::move(fallbackNearest));
    ORB_SLAM3::VisualFeature fallbackCompatible;
    fallbackCompatible.position = Eigen::Vector3f(0.08f, 0.0f, 0.0f);
    fallbackCompatible.descriptor = MakeDescriptor(3);
    fallbackCompatible.observations = 7;
    fallbackSelectionFeatures.push_back(std::move(fallbackCompatible));
    ORB_SLAM3::VisualFeatureMap fallbackSelectionMap;
    ok &= Check(fallbackSelectionMap.SetFeatures(
                    std::move(fallbackSelectionFeatures), &error),
                "fallback-selection map accepts base features: " + error);
    ORB_SLAM3::VisualFeatureObservationVector fallbackSelectionObservations;
    fallbackSelectionObservations.push_back(MakeObservation(
        Eigen::Vector3f(0.02f, 0.0f, 0.0f), MakeDescriptor(3), 21));
    ORB_SLAM3::VisualFeatureObservationAssociationVector fallbackSelectionLinks;
    ok &= Check(fallbackSelectionMap.AppendConfirmedObservations(
                    fallbackSelectionObservations, updateConfig,
                    &updateReport, &error, &fallbackSelectionLinks),
                "fallback observation selects a compatible old feature: " +
                    error);
    ok &= Check(fallbackSelectionMap.Size() == 2 &&
                    updateReport.matched_existing_features == 1 &&
                    fallbackSelectionMap.Features()[0].observations == 4 &&
                    fallbackSelectionMap.Features()[1].observations == 8 &&
                    fallbackSelectionLinks.size() == 1 &&
                    fallbackSelectionLinks[0] == 1,
                "incompatible nearest feature does not hide a valid candidate");

    // The fallback path has no stable track id, but it must retain the same
    // per-source time history across calls when it matches an old feature.
    ORB_SLAM3::VisualFeature untrackedExistingFeature;
    untrackedExistingFeature.position = Eigen::Vector3f(6.0f, 1.0f, 2.0f);
    untrackedExistingFeature.descriptor = MakeDescriptor(44);
    untrackedExistingFeature.observations = 4;
    ORB_SLAM3::VisualFeatureVector untrackedExistingFeatures;
    untrackedExistingFeatures.push_back(std::move(untrackedExistingFeature));
    ORB_SLAM3::VisualFeatureMap untrackedExistingMap;
    ok &= Check(untrackedExistingMap.SetFeatures(
                    std::move(untrackedExistingFeatures), &error),
                "untracked-existing map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureObservationVector untrackedInitial;
    untrackedInitial.push_back(MakeObservation(
        Eigen::Vector3f(6.0f, 1.0f, 2.0f), MakeDescriptor(44), 0));
    untrackedInitial.back().source_id = 30;
    untrackedInitial.push_back(MakeObservation(
        Eigen::Vector3f(6.0f, 1.0f, 2.0f), MakeDescriptor(44), 0));
    untrackedInitial.back().source_id = 31;
    ok &= Check(untrackedExistingMap.AppendConfirmedObservations(
                    untrackedInitial, updateConfig, &updateReport, &error),
                "untracked multi-source old-feature evidence is processed: " +
                    error);
    ok &= Check(untrackedExistingMap.Features()[0].observations == 6,
                "two untracked sources add two old-feature supports");
    ORB_SLAM3::VisualFeatureObservationVector untrackedTooSoon;
    untrackedTooSoon.push_back(MakeObservation(
        Eigen::Vector3f(6.0f, 1.0f, 2.0f), MakeDescriptor(44), 1));
    untrackedTooSoon.back().source_id = 30;
    ok &= Check(untrackedExistingMap.AppendConfirmedObservations(
                    untrackedTooSoon, updateConfig, &updateReport, &error),
                "untracked short-gap old-feature evidence is processed: " +
                    error);
    ok &= Check(updateReport.matched_existing_features == 1 &&
                    untrackedExistingMap.Features()[0].observations == 6,
                "untracked old-feature match does not duplicate evidence");
    ORB_SLAM3::VisualFeatureObservationVector untrackedSeparated;
    untrackedSeparated.push_back(MakeObservation(
        Eigen::Vector3f(6.0f, 1.0f, 2.0f), MakeDescriptor(44), 3));
    untrackedSeparated.back().source_id = 30;
    ok &= Check(untrackedExistingMap.AppendConfirmedObservations(
                    untrackedSeparated, updateConfig, &updateReport, &error),
                "untracked separated old-feature evidence is processed: " +
                    error);
    ok &= Check(untrackedExistingMap.Features()[0].observations == 7,
                "untracked old-feature source history persists across calls");

    const auto SetTrackIdentity = [](
        ORB_SLAM3::VisualFeatureObservation* observation,
        uint32_t sourceId, uint64_t bridgeGeneration,
        uint64_t segmentId, uint64_t trackId) {
        observation->source_id = sourceId;
        observation->bridge_generation = bridgeGeneration;
        observation->segment_id = segmentId;
        observation->track_id = trackId;
    };
    ORB_SLAM3::VisualFeatureMapUpdateConfig regressionTrackConfig =
        updateConfig;
    regressionTrackConfig.minimum_confirmations = 2;
    regressionTrackConfig.minimum_frame_gap = 1;
    regressionTrackConfig.maximum_position_spread_m = 0.15f;
    regressionTrackConfig.maximum_descriptor_distance = 100;
    regressionTrackConfig.existing_position_tolerance_m = 0.10f;

    // Retired records remain available for audit, but cannot consume new
    // update evidence because neither obsolete nor replaced records can be
    // used for localization. Compatible evidence must instead create a new
    // active feature, without mutating the retired record.
    const ORB_SLAM3::VisualFeatureLifecycleState retiredStates[] = {
        ORB_SLAM3::VisualFeatureLifecycleState::OBSOLETE,
        ORB_SLAM3::VisualFeatureLifecycleState::REPLACED};
    for (const ORB_SLAM3::VisualFeatureLifecycleState retiredState :
         retiredStates) {
        ORB_SLAM3::VisualFeature retiredFeature;
        retiredFeature.position = Eigen::Vector3f(4.0f, 1.0f, 2.0f);
        retiredFeature.descriptor = MakeDescriptor(52);
        retiredFeature.observations = 9;
        retiredFeature.lifecycle = retiredState;
        retiredFeature.successful_matches = 3;
        retiredFeature.last_observation_time = 0.5;
        retiredFeature.source_count = 2;
        retiredFeature.last_source_id = 6;
        ORB_SLAM3::VisualFeatureVector retiredFeatures;
        retiredFeatures.push_back(std::move(retiredFeature));
        ORB_SLAM3::VisualFeatureMap retiredMap;
        ok &= Check(retiredMap.SetFeatures(
                        std::move(retiredFeatures), &error),
                    "retired-association map accepts base feature: " + error);
        const uint64_t retiredFingerprint =
            retiredMap.PrefixFingerprint(1);

        ORB_SLAM3::VisualFeatureObservationVector retiredObservations;
        for (int frame = 20; frame < 22; ++frame) {
            retiredObservations.push_back(MakeObservation(
                Eigen::Vector3f(4.0f, 1.0f, 2.0f),
                MakeDescriptor(52), frame));
            SetTrackIdentity(&retiredObservations.back(), 8, 2, 4, 300);
        }
        ORB_SLAM3::VisualFeatureObservationAssociationVector retiredLinks;
        ORB_SLAM3::VisualFeatureMapUpdateReport retiredReport;
        ok &= Check(retiredMap.AppendConfirmedObservations(
                        retiredObservations, regressionTrackConfig,
                        &retiredReport,
                        &error, &retiredLinks),
                    "retired feature observations are processed: " + error);
        const bool allRetiredObservationsRelinked =
            retiredLinks.size() == retiredObservations.size() &&
            std::all_of(retiredLinks.begin(), retiredLinks.end(),
                        [](std::size_t index) { return index == 1; });
        ok &= Check(
            retiredMap.Size() == 2 &&
                retiredMap.PrefixFingerprint(1) == retiredFingerprint &&
                retiredMap.Features()[0].lifecycle == retiredState &&
                retiredMap.Features()[0].observations == 9 &&
                retiredMap.Features()[0].successful_matches == 3 &&
                retiredMap.Features()[0].last_observation_time == 0.5 &&
                retiredMap.Features()[0].source_count == 2 &&
                retiredMap.Features()[0].last_source_id == 6 &&
                retiredReport.matched_existing_features == 0 &&
                retiredReport.confirmed_features == 1 &&
                retiredMap.Features()[1].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE &&
                retiredMap.Features()[1].observations == 2 &&
                allRetiredObservationsRelinked,
            "retired feature cannot consume observations that form a new "
            "active feature");
    }

    // Evidence for one candidate can arrive in several complete tracks.
    // Reassigning the numeric track ids must not change temporal filtering.
    // In particular, A={0,10} and B={5,6} with a three-frame gap have the
    // independent supports {0,5,10}; processing either whole track first
    // cannot discard the interleaved support at frame 5.
    const auto MakeInterleavedTrackInput = [&](bool swapTrackIds) {
        ORB_SLAM3::VisualFeatureObservationVector batch;
        const int frames[] = {0, 5, 6, 10};
        const bool belongsToA[] = {true, false, false, true};
        for (int index = 0; index < 4; ++index) {
            const int frame = frames[index];
            batch.push_back(MakeObservation(
                Eigen::Vector3f(3.0f + 0.001f * frame, 2.0f, 1.0f),
                MakeDescriptor(61), frame));
            const uint64_t trackA = swapTrackIds ? 200 : 100;
            const uint64_t trackB = swapTrackIds ? 100 : 200;
            SetTrackIdentity(&batch.back(), 9, 3, 5,
                             belongsToA[index] ? trackA : trackB);
        }
        return batch;
    };
    const auto MakeInterleavedTrackMap = [&]() {
        ORB_SLAM3::VisualFeature base;
        base.position = Eigen::Vector3f::Zero();
        base.descriptor = MakeDescriptor(61);
        base.observations = 1;
        ORB_SLAM3::VisualFeatureVector features;
        features.push_back(std::move(base));
        ORB_SLAM3::VisualFeatureMap map;
        map.SetFeatures(std::move(features), &error);
        return map;
    };
    ORB_SLAM3::VisualFeatureMapUpdateConfig interleavedConfig =
        regressionTrackConfig;
    interleavedConfig.minimum_confirmations = 3;
    interleavedConfig.minimum_frame_gap = 3;
    interleavedConfig.maximum_position_spread_m = 0.05f;
    ORB_SLAM3::VisualFeatureMap interleavedOriginalMap =
        MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureMap interleavedSwappedMap =
        MakeInterleavedTrackMap();
    const ORB_SLAM3::VisualFeatureObservationVector interleavedOriginal =
        MakeInterleavedTrackInput(false);
    const ORB_SLAM3::VisualFeatureObservationVector interleavedSwapped =
        MakeInterleavedTrackInput(true);
    ORB_SLAM3::VisualFeatureObservationAssociationVector
        interleavedOriginalLinks;
    ORB_SLAM3::VisualFeatureObservationAssociationVector
        interleavedSwappedLinks;
    ORB_SLAM3::VisualFeatureMapUpdateReport interleavedOriginalReport;
    ORB_SLAM3::VisualFeatureMapUpdateReport interleavedSwappedReport;
    ok &= Check(interleavedOriginalMap.AppendConfirmedObservations(
                    interleavedOriginal, interleavedConfig,
                    &interleavedOriginalReport, &error,
                    &interleavedOriginalLinks),
                "interleaved tracks are processed: " + error);
    ok &= Check(interleavedSwappedMap.AppendConfirmedObservations(
                    interleavedSwapped, interleavedConfig,
                    &interleavedSwappedReport, &error,
                    &interleavedSwappedLinks),
                "track-id-swapped interleaved tracks are processed: " +
                    error);
    const bool allInterleavedOriginalLinked =
        interleavedOriginalLinks.size() == interleavedOriginal.size() &&
        std::all_of(interleavedOriginalLinks.begin(),
                    interleavedOriginalLinks.end(),
                    [](std::size_t index) { return index == 1; });
    const bool allInterleavedSwappedLinked =
        interleavedSwappedLinks.size() == interleavedSwapped.size() &&
        std::all_of(interleavedSwappedLinks.begin(),
                    interleavedSwappedLinks.end(),
                    [](std::size_t index) { return index == 1; });
    const bool interleavedFeaturesAvailable =
        interleavedOriginalMap.Size() == 2 &&
        interleavedSwappedMap.Size() == 2;
    bool interleavedFeatureContentsEqual = false;
    if (interleavedFeaturesAvailable) {
        const ORB_SLAM3::VisualFeature& originalFeature =
            interleavedOriginalMap.Features()[1];
        const ORB_SLAM3::VisualFeature& swappedFeature =
            interleavedSwappedMap.Features()[1];
        interleavedFeatureContentsEqual =
            (originalFeature.position - swappedFeature.position).norm() <
                1e-7f &&
            (originalFeature.position -
             Eigen::Vector3f(3.005f, 2.0f, 1.0f)).norm() < 1e-6f &&
            cv::norm(originalFeature.descriptor,
                     swappedFeature.descriptor, cv::NORM_INF) == 0.0 &&
            originalFeature.observations == 3 &&
            swappedFeature.observations == 3 &&
            originalFeature.lifecycle ==
                ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE &&
            swappedFeature.lifecycle ==
                ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE;
    }
    ok &= Check(
        interleavedFeaturesAvailable &&
            interleavedOriginalReport.confirmed_features == 1 &&
            interleavedSwappedReport.confirmed_features == 1 &&
            interleavedOriginalMap.PrefixFingerprint(
                interleavedOriginalMap.Size()) ==
                interleavedSwappedMap.PrefixFingerprint(
                    interleavedSwappedMap.Size()) &&
            interleavedFeatureContentsEqual &&
            allInterleavedOriginalLinked && allInterleavedSwappedLinked,
        "interleaved pending support is independent of numeric track ids");

    // Time filtering must be applied after candidate observations from all
    // tracks have been combined. With a three-frame gap, filtering A={2,4}
    // before merging B={0} would incorrectly discard frame 4; the combined
    // sequence has the two independent supports {0,4}.
    ORB_SLAM3::VisualFeatureMapUpdateConfig repartitionedConfig =
        regressionTrackConfig;
    repartitionedConfig.minimum_confirmations = 2;
    repartitionedConfig.minimum_frame_gap = 3;
    repartitionedConfig.maximum_position_spread_m = 0.05f;
    ORB_SLAM3::VisualFeatureMap repartitionedMap = MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureObservationVector repartitionedObservations;
    const int repartitionedFrames[] = {0, 2, 4};
    const float repartitionedOffsets[] = {0.0f, 0.06f, 0.0f};
    const uint64_t repartitionedTracks[] = {200, 100, 100};
    for (int index = 0; index < 3; ++index) {
        repartitionedObservations.push_back(MakeObservation(
            Eigen::Vector3f(3.0f + repartitionedOffsets[index],
                            2.0f, 1.0f), MakeDescriptor(61),
            repartitionedFrames[index]));
        SetTrackIdentity(&repartitionedObservations.back(), 9, 3, 5,
                         repartitionedTracks[index]);
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector repartitionedLinks;
    ORB_SLAM3::VisualFeatureMapUpdateReport repartitionedReport;
    ok &= Check(repartitionedMap.AppendConfirmedObservations(
                    repartitionedObservations, repartitionedConfig,
                    &repartitionedReport, &error, &repartitionedLinks),
                "cross-track temporal candidates are processed: " + error);
    const bool repartitionedSupportsLinked =
        repartitionedLinks.size() == repartitionedObservations.size() &&
        repartitionedLinks[0] == 1 &&
        repartitionedLinks[1] ==
            ORB_SLAM3::kInvalidVisualFeatureIndex &&
        repartitionedLinks[2] == 1;
    ok &= Check(repartitionedMap.Size() == 2 &&
                    repartitionedReport.confirmed_features == 1 &&
                    repartitionedMap.Features()[1].observations == 2 &&
                    repartitionedSupportsLinked,
                "cross-track temporal filtering retains frames zero and four");

    // Tracked and untracked observations share the same temporal selection.
    // Treating either kind as a separate phase would lose frame four after
    // frame two is rejected by the final position gate.
    ORB_SLAM3::VisualFeatureMap mixedPendingMap = MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureObservationVector mixedPendingObservations;
    const int mixedPendingFrames[] = {0, 2, 4};
    const float mixedPendingOffsets[] = {0.0f, 0.06f, 0.0f};
    for (int index = 0; index < 3; ++index) {
        mixedPendingObservations.push_back(MakeObservation(
            Eigen::Vector3f(3.0f + mixedPendingOffsets[index],
                            2.0f, 1.0f),
            MakeDescriptor(61), mixedPendingFrames[index]));
        if (index == 0) {
            mixedPendingObservations.back().source_id = 9;
        } else {
            SetTrackIdentity(&mixedPendingObservations.back(),
                             9, 3, 5, 600);
        }
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector mixedPendingLinks;
    ORB_SLAM3::VisualFeatureMapUpdateReport mixedPendingReport;
    ok &= Check(mixedPendingMap.AppendConfirmedObservations(
                    mixedPendingObservations, repartitionedConfig,
                    &mixedPendingReport, &error, &mixedPendingLinks),
                "mixed tracked and untracked pending evidence is processed: " +
                    error);
    const bool mixedPendingSupportsLinked =
        mixedPendingLinks.size() == mixedPendingObservations.size() &&
        mixedPendingLinks[0] == 1 &&
        mixedPendingLinks[1] ==
            ORB_SLAM3::kInvalidVisualFeatureIndex &&
        mixedPendingLinks[2] == 1;
    ok &= Check(
        mixedPendingMap.Size() == 2 &&
            mixedPendingReport.matched_existing_features == 0 &&
            mixedPendingReport.confirmed_features == 1 &&
            mixedPendingReport.pending_clusters == 0 &&
            mixedPendingMap.Features()[1].observations == 2 &&
            (mixedPendingMap.Features()[1].position -
             Eigen::Vector3f(3.0f, 2.0f, 1.0f)).norm() < 1e-6f &&
            mixedPendingSupportsLinked,
        "mixed pending evidence retains frames zero and four");

    // Frame-indexed observations may legitimately omit timestamps. Such a
    // feature must use the persistent sentinel instead of serializing NaN.
    ORB_SLAM3::VisualFeatureMap missingTimestampMap =
        MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureObservationVector missingTimestampObservations;
    for (const int frame : {0, 3}) {
        missingTimestampObservations.push_back(MakeObservation(
            Eigen::Vector3f(4.0f, 3.0f, 2.0f), MakeDescriptor(62), frame));
        missingTimestampObservations.back().timestamp =
            std::numeric_limits<double>::quiet_NaN();
        SetTrackIdentity(&missingTimestampObservations.back(),
                         40, 3, 5, 700);
    }
    ORB_SLAM3::VisualFeatureMapUpdateReport missingTimestampReport;
    ok &= Check(missingTimestampMap.AppendConfirmedObservations(
                    missingTimestampObservations, repartitionedConfig,
                    &missingTimestampReport, &error),
                "frame-only pending evidence is processed: " + error);
    ok &= Check(
        missingTimestampMap.Size() == 2 &&
            missingTimestampReport.confirmed_features == 1 &&
            missingTimestampMap.Features()[1].last_observation_time == -1.0 &&
            missingTimestampMap.TransientMapPointIds().size() ==
                missingTimestampMap.Size(),
        "missing timestamps stay valid and parallel feature state stays aligned");
    const std::string missingTimestampMapPath =
        "/tmp/visual_localization_missing_timestamp_test.vmap";
    ORB_SLAM3::VisualFeatureMap missingTimestampReloaded;
    ORB_SLAM3::VisualCameraModel missingTimestampCamera;
    ok &= Check(missingTimestampMap.Save(
                    missingTimestampMapPath, camera, &error) &&
                    ORB_SLAM3::VisualFeatureMap::Load(
                        missingTimestampMapPath, &missingTimestampReloaded,
                        &missingTimestampCamera, &error),
                "frame-only update map saves and reloads: " + error);

    // A second source with an earlier timestamp must not move the persistent
    // pending time backward or detach it from the source that supplied it.
    ORB_SLAM3::VisualFeatureMap monotonicTimestampMap =
        MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureObservation monotonicFirst = MakeObservation(
        Eigen::Vector3f(4.5f, 3.0f, 2.0f), MakeDescriptor(63), 0);
    monotonicFirst.source_id = 41;
    monotonicFirst.timestamp = 1.0;
    ok &= Check(monotonicTimestampMap.AppendConfirmedObservations(
                    {monotonicFirst}, repartitionedConfig,
                    &missingTimestampReport, &error),
                "initial pending timestamp is processed: " + error);
    ORB_SLAM3::VisualFeatureObservation monotonicSecond = MakeObservation(
        Eigen::Vector3f(4.5f, 3.0f, 2.0f), MakeDescriptor(63), 3);
    monotonicSecond.source_id = 42;
    monotonicSecond.timestamp = 0.5;
    ok &= Check(monotonicTimestampMap.AppendConfirmedObservations(
                    {monotonicSecond}, repartitionedConfig,
                    &missingTimestampReport, &error),
                "later-frame pending evidence is processed: " + error);
    ok &= Check(monotonicTimestampMap.Size() == 2 &&
                    monotonicTimestampMap.Features()[1].
                        last_observation_time == 1.0 &&
                    monotonicTimestampMap.Features()[1].last_source_id == 41,
                "pending timestamp and source do not move backward");

    // Advancing a source by frame number without a timestamp must preserve
    // its previous valid timestamp. A later timestamp-only observation can
    // then use that state for the temporal-gap check.
    ORB_SLAM3::VisualFeatureMap mixedClockMap = MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureMapUpdateConfig mixedClockConfig =
        repartitionedConfig;
    mixedClockConfig.minimum_confirmations = 3;
    ORB_SLAM3::VisualFeatureObservation mixedClockFirst = MakeObservation(
        Eigen::Vector3f(4.75f, 3.0f, 2.0f), MakeDescriptor(64), 0);
    mixedClockFirst.source_id = 43;
    mixedClockFirst.timestamp = 1.0;
    ok &= Check(mixedClockMap.AppendConfirmedObservations(
                    {mixedClockFirst}, mixedClockConfig,
                    &missingTimestampReport, &error),
                "initial mixed-clock evidence is processed: " + error);
    ORB_SLAM3::VisualFeatureObservation mixedClockFrame = MakeObservation(
        Eigen::Vector3f(4.75f, 3.0f, 2.0f), MakeDescriptor(64), 3);
    mixedClockFrame.source_id = 43;
    mixedClockFrame.timestamp = std::numeric_limits<double>::quiet_NaN();
    ORB_SLAM3::VisualFeatureObservation mixedClockTimestamp =
        MakeObservation(Eigen::Vector3f(4.75f, 3.0f, 2.0f),
                        MakeDescriptor(64), -1);
    mixedClockTimestamp.source_id = 43;
    mixedClockTimestamp.timestamp = 2.0;
    ok &= Check(mixedClockMap.AppendConfirmedObservations(
                    {mixedClockFrame, mixedClockTimestamp}, mixedClockConfig,
                    &missingTimestampReport, &error),
                "mixed frame/timestamp evidence is processed: " + error);
    ok &= Check(
        mixedClockMap.Size() == 2 &&
            missingTimestampReport.confirmed_features == 1 &&
            mixedClockMap.Features()[1].observations == 3 &&
            mixedClockMap.Features()[1].last_observation_time == 2.0,
        "missing timestamp does not erase valid temporal state");

    ORB_SLAM3::VisualFeatureMap invalidTimestampMap =
        MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureObservation invalidTimestamp = MakeObservation(
        Eigen::Vector3f(4.9f, 3.0f, 2.0f), MakeDescriptor(65), -1);
    invalidTimestamp.timestamp = -0.5;
    ok &= Check(invalidTimestampMap.AppendConfirmedObservations(
                    {invalidTimestamp}, mixedClockConfig,
                    &missingTimestampReport, &error),
                "negative timestamp-only evidence is handled: " + error);
    ok &= Check(invalidTimestampMap.Size() == 1 &&
                    missingTimestampReport.valid_observations == 0 &&
                    missingTimestampReport.invalid_observations == 1 &&
                    missingTimestampReport.pending_clusters == 0,
                "timestamp-only evidence requires a valid nonnegative time");

    ORB_SLAM3::VisualFeature frameOnlyExistingFeature;
    frameOnlyExistingFeature.position =
        Eigen::Vector3f(5.25f, 3.0f, 2.0f);
    frameOnlyExistingFeature.descriptor = MakeDescriptor(66);
    frameOnlyExistingFeature.observations = 2;
    ORB_SLAM3::VisualFeatureVector frameOnlyExistingFeatures;
    frameOnlyExistingFeatures.push_back(
        std::move(frameOnlyExistingFeature));
    ORB_SLAM3::VisualFeatureMap frameOnlyExistingMap;
    ok &= Check(frameOnlyExistingMap.SetFeatures(
                    std::move(frameOnlyExistingFeatures), &error),
                "frame-only existing map accepts a base feature: " + error);
    ORB_SLAM3::VisualFeatureObservation frameOnlyExisting = MakeObservation(
        Eigen::Vector3f(5.25f, 3.0f, 2.0f), MakeDescriptor(66), 10);
    frameOnlyExisting.source_id = 77;
    frameOnlyExisting.timestamp =
        std::numeric_limits<double>::quiet_NaN();
    ok &= Check(frameOnlyExistingMap.AppendConfirmedObservations(
                    {frameOnlyExisting}, mixedClockConfig,
                    &missingTimestampReport, &error),
                "frame-only old-feature evidence is processed: " + error);
    ok &= Check(frameOnlyExistingMap.Features()[0].observations == 3 &&
                    frameOnlyExistingMap.Features()[0].source_count == 1 &&
                    frameOnlyExistingMap.Features()[0].last_source_id == 77 &&
                    frameOnlyExistingMap.Features()[0].
                        last_observation_time == -1.0,
                "frame-only old-feature evidence records its source");

    // Per-source temporal state must survive API calls. Both sources at frame
    // zero are independent, but source 9 at frame one is still inside its own
    // gap even though source 10 was the most recently processed source.
    ORB_SLAM3::VisualFeatureMapUpdateConfig crossCallConfig =
        regressionTrackConfig;
    crossCallConfig.minimum_confirmations = 3;
    crossCallConfig.minimum_frame_gap = 3;
    crossCallConfig.maximum_position_spread_m = 0.05f;
    ORB_SLAM3::VisualFeatureMap crossCallPendingMap =
        MakeInterleavedTrackMap();
    ORB_SLAM3::VisualFeatureObservationVector crossCallInitial;
    crossCallInitial.push_back(MakeObservation(
        Eigen::Vector3f(3.0f, 2.0f, 1.0f), MakeDescriptor(61), 0));
    SetTrackIdentity(&crossCallInitial.back(), 9, 3, 5, 301);
    crossCallInitial.push_back(MakeObservation(
        Eigen::Vector3f(3.0f, 2.0f, 1.0f), MakeDescriptor(61), 0));
    SetTrackIdentity(&crossCallInitial.back(), 10, 3, 5, 302);
    ORB_SLAM3::VisualFeatureMapUpdateReport crossCallReport;
    ok &= Check(crossCallPendingMap.AppendConfirmedObservations(
                    crossCallInitial, crossCallConfig, &crossCallReport,
                    &error),
                "multi-source pending evidence is processed: " + error);
    ok &= Check(crossCallPendingMap.Size() == 1 &&
                    crossCallReport.pending_clusters == 1,
                "two sources leave a three-confirmation candidate pending");

    ORB_SLAM3::VisualFeatureObservationVector crossCallTooSoon;
    crossCallTooSoon.push_back(MakeObservation(
        Eigen::Vector3f(3.0f, 2.0f, 1.0f), MakeDescriptor(61), 1));
    SetTrackIdentity(&crossCallTooSoon.back(), 9, 3, 5, 303);
    ok &= Check(crossCallPendingMap.AppendConfirmedObservations(
                    crossCallTooSoon, crossCallConfig, &crossCallReport,
                    &error),
                "same-source short-gap evidence is processed: " + error);
    ok &= Check(crossCallPendingMap.Size() == 1 &&
                    crossCallReport.confirmed_features == 0 &&
                    crossCallReport.pending_clusters == 1,
                "another source cannot reset a pending source's time gap");

    ORB_SLAM3::VisualFeatureObservationVector crossCallSeparated;
    crossCallSeparated.push_back(MakeObservation(
        Eigen::Vector3f(3.0f, 2.0f, 1.0f), MakeDescriptor(61), 3));
    SetTrackIdentity(&crossCallSeparated.back(), 9, 3, 5, 304);
    ok &= Check(crossCallPendingMap.AppendConfirmedObservations(
                    crossCallSeparated, crossCallConfig, &crossCallReport,
                    &error),
                "same-source separated evidence is processed: " + error);
    ok &= Check(crossCallPendingMap.Size() == 2 &&
                    crossCallReport.confirmed_features == 1,
                "per-source pending time gap persists across calls");

    const uint32_t promotedPendingCount =
        crossCallPendingMap.Features()[1].observations;
    ORB_SLAM3::VisualFeatureObservationVector promotedTooSoon;
    promotedTooSoon.push_back(MakeObservation(
        Eigen::Vector3f(3.0f, 2.0f, 1.0f), MakeDescriptor(61), 4));
    SetTrackIdentity(&promotedTooSoon.back(), 9, 3, 5, 305);
    ok &= Check(crossCallPendingMap.AppendConfirmedObservations(
                    promotedTooSoon, crossCallConfig, &crossCallReport,
                    &error),
                "newly promoted feature evidence is processed: " + error);
    ok &= Check(crossCallReport.matched_existing_features == 1 &&
                    crossCallPendingMap.Features()[1].observations ==
                        promotedPendingCount,
                "pending time state follows a promoted feature");

    // Several tracks can associate with the same old feature in one call.
    // Every compatible observation is linked, while the persistent evidence
    // count only advances for independent source/frame supports.
    ORB_SLAM3::VisualFeature sharedExistingFeature;
    sharedExistingFeature.position = Eigen::Vector3f(5.0f, 2.0f, 1.0f);
    sharedExistingFeature.descriptor = MakeDescriptor(72);
    sharedExistingFeature.observations = 7;
    sharedExistingFeature.source_count = 1;
    sharedExistingFeature.last_source_id = 7;
    ORB_SLAM3::VisualFeatureVector sharedExistingFeatures;
    sharedExistingFeatures.push_back(std::move(sharedExistingFeature));
    ORB_SLAM3::VisualFeatureMap sharedExistingMap;
    ok &= Check(sharedExistingMap.SetFeatures(
                    std::move(sharedExistingFeatures), &error),
                "shared-existing map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig sharedExistingConfig =
        regressionTrackConfig;
    sharedExistingConfig.minimum_frame_gap = 3;
    ORB_SLAM3::VisualFeatureObservationVector sharedExistingObservations;
    const uint32_t sharedSources[] = {7, 7, 7, 7, 8};
    const int sharedFrames[] = {10, 10, 11, 13, 10};
    for (int index = 0; index < 5; ++index) {
        sharedExistingObservations.push_back(MakeObservation(
            Eigen::Vector3f(5.0f, 2.0f, 1.0f), MakeDescriptor(72),
            sharedFrames[index]));
        SetTrackIdentity(&sharedExistingObservations.back(),
                         sharedSources[index], 4, 6,
                         static_cast<uint64_t>(400 + index));
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector sharedExistingLinks;
    ORB_SLAM3::VisualFeatureMapUpdateReport sharedExistingReport;
    ok &= Check(sharedExistingMap.AppendConfirmedObservations(
                    sharedExistingObservations, sharedExistingConfig,
                    &sharedExistingReport, &error, &sharedExistingLinks),
                "multi-track existing-feature observations are processed: " +
                    error);
    const bool allSharedExistingLinked =
        sharedExistingLinks.size() == sharedExistingObservations.size() &&
        std::all_of(sharedExistingLinks.begin(), sharedExistingLinks.end(),
                    [](std::size_t index) { return index == 0; });
    ok &= Check(sharedExistingMap.Size() == 1 &&
                    sharedExistingReport.matched_existing_features == 5 &&
                    sharedExistingReport.confirmed_features == 0 &&
                    sharedExistingMap.Features()[0].observations == 10 &&
                    allSharedExistingLinked,
                "multi-track old-feature evidence counts three independent "
                "supports while linking all five observations");

    ORB_SLAM3::VisualFeatureMap mixedExistingMap = sharedExistingMap;
    const uint32_t mixedExistingInitialCount =
        mixedExistingMap.Features()[0].observations;
    ORB_SLAM3::VisualFeatureObservationVector mixedExistingObservations;
    const int mixedExistingFrames[] = {0, 2, 4};
    for (int index = 0; index < 3; ++index) {
        mixedExistingObservations.push_back(MakeObservation(
            Eigen::Vector3f(5.0f, 2.0f, 1.0f), MakeDescriptor(72),
            mixedExistingFrames[index]));
        if (index == 0) {
            mixedExistingObservations.back().source_id = 30;
        } else {
            SetTrackIdentity(&mixedExistingObservations.back(),
                             30, 4, 6, 600);
        }
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector mixedExistingLinks;
    ORB_SLAM3::VisualFeatureMapUpdateReport mixedExistingReport;
    ok &= Check(mixedExistingMap.AppendConfirmedObservations(
                    mixedExistingObservations, sharedExistingConfig,
                    &mixedExistingReport, &error, &mixedExistingLinks),
                "mixed tracked and untracked old-feature evidence is "
                "processed: " + error);
    const bool allMixedExistingLinked =
        mixedExistingLinks.size() == mixedExistingObservations.size() &&
        std::all_of(mixedExistingLinks.begin(), mixedExistingLinks.end(),
                    [](std::size_t index) { return index == 0; });
    ok &= Check(
        mixedExistingMap.Size() == 1 &&
            mixedExistingReport.matched_existing_features == 3 &&
            mixedExistingReport.confirmed_features == 0 &&
            mixedExistingMap.Features()[0].observations ==
                mixedExistingInitialCount + 2 &&
            allMixedExistingLinked,
        "mixed old-feature evidence counts frames zero and four once");

    // Apply the same cross-call source/time rule when observations associate
    // with an inherited feature: every match is reported, while only an
    // independent temporal support advances the stored evidence count.
    ORB_SLAM3::VisualFeatureMap crossCallExistingMap = sharedExistingMap;
    const uint32_t existingInitialCount =
        crossCallExistingMap.Features()[0].observations;
    ORB_SLAM3::VisualFeatureObservationVector existingFirstCall;
    existingFirstCall.push_back(MakeObservation(
        Eigen::Vector3f(5.0f, 2.0f, 1.0f), MakeDescriptor(72), 20));
    SetTrackIdentity(&existingFirstCall.back(), 20, 4, 6, 501);
    existingFirstCall.push_back(MakeObservation(
        Eigen::Vector3f(5.0f, 2.0f, 1.0f), MakeDescriptor(72), 20));
    SetTrackIdentity(&existingFirstCall.back(), 21, 4, 6, 502);
    ok &= Check(crossCallExistingMap.AppendConfirmedObservations(
                    existingFirstCall, sharedExistingConfig,
                    &sharedExistingReport, &error),
                "multi-source old-feature evidence is processed: " + error);
    ok &= Check(crossCallExistingMap.Features()[0].observations ==
                    existingInitialCount + 2,
                "two new sources add two old-feature supports");

    ORB_SLAM3::VisualFeatureObservationVector existingTooSoon;
    existingTooSoon.push_back(MakeObservation(
        Eigen::Vector3f(5.0f, 2.0f, 1.0f), MakeDescriptor(72), 21));
    SetTrackIdentity(&existingTooSoon.back(), 20, 4, 6, 503);
    ok &= Check(crossCallExistingMap.AppendConfirmedObservations(
                    existingTooSoon, sharedExistingConfig,
                    &sharedExistingReport, &error),
                "short-gap old-feature evidence is processed: " + error);
    ok &= Check(sharedExistingReport.matched_existing_features == 1 &&
                    crossCallExistingMap.Features()[0].observations ==
                        existingInitialCount + 2,
                "old-feature match is reported without duplicate evidence");

    ORB_SLAM3::VisualFeatureObservationVector existingSeparated;
    existingSeparated.push_back(MakeObservation(
        Eigen::Vector3f(5.0f, 2.0f, 1.0f), MakeDescriptor(72), 23));
    SetTrackIdentity(&existingSeparated.back(), 20, 4, 6, 504);
    ok &= Check(crossCallExistingMap.AppendConfirmedObservations(
                    existingSeparated, sharedExistingConfig,
                    &sharedExistingReport, &error),
                "separated old-feature evidence is processed: " + error);
    ok &= Check(crossCallExistingMap.Features()[0].observations ==
                    existingInitialCount + 3,
                "old-feature per-source time gap persists across calls");

    // A complete track is associated from its aggregate geometry. Its first
    // observation may be close to an old feature without splitting the later
    // observations into a newly promoted feature.
    ORB_SLAM3::VisualFeatureVector wholeTrackBaseFeatures;
    ORB_SLAM3::VisualFeature wholeTrackBase;
    wholeTrackBase.position = Eigen::Vector3f::Zero();
    wholeTrackBase.descriptor = MakeDescriptor(10);
    wholeTrackBase.observations = 2;
    wholeTrackBaseFeatures.push_back(std::move(wholeTrackBase));
    ORB_SLAM3::VisualFeatureMap wholeTrackMap;
    ok &= Check(wholeTrackMap.SetFeatures(
                    std::move(wholeTrackBaseFeatures), &error),
                "whole-track map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig trackConfig = updateConfig;
    trackConfig.minimum_confirmations = 2;
    trackConfig.minimum_frame_gap = 1;
    trackConfig.maximum_position_spread_m = 0.15f;
    trackConfig.maximum_descriptor_distance = 100;
    trackConfig.existing_position_tolerance_m = 0.10f;
    ORB_SLAM3::VisualFeatureObservationVector wholeTrackObservations;
    wholeTrackObservations.push_back(MakeObservation(
        Eigen::Vector3f(0.02f, 0.0f, 0.0f), MakeDescriptor(10), 0));
    wholeTrackObservations.push_back(MakeObservation(
        Eigen::Vector3f(0.20f, 0.0f, 0.0f), MakeDescriptor(10), 1));
    wholeTrackObservations.push_back(MakeObservation(
        Eigen::Vector3f(0.20f, 0.0f, 0.0f), MakeDescriptor(10), 2));
    for (auto& observation : wholeTrackObservations) {
        SetTrackIdentity(&observation, 4, 2, 8, 77);
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector wholeTrackLinks;
    ok &= Check(wholeTrackMap.AppendConfirmedObservations(
                    wholeTrackObservations, trackConfig, &updateReport,
                    &error, &wholeTrackLinks),
                "whole-track observations are processed: " + error);
    ok &= Check(wholeTrackMap.Size() == 2 &&
                    updateReport.confirmed_features == 1 &&
                    wholeTrackLinks.size() == 3 &&
                    wholeTrackLinks[0] == 1 &&
                    wholeTrackLinks[1] == 1 &&
                    wholeTrackLinks[2] == 1,
                "one track has exactly one final feature association");

    // Existing-feature selection uses the track descriptor before spatial
    // distance when both candidates satisfy the configured gates.
    ORB_SLAM3::VisualFeatureVector descriptorPriorityFeatures;
    ORB_SLAM3::VisualFeature spatiallyNearest;
    spatiallyNearest.position = Eigen::Vector3f::Zero();
    spatiallyNearest.descriptor = MakeDescriptor(0);
    descriptorPriorityFeatures.push_back(std::move(spatiallyNearest));
    ORB_SLAM3::VisualFeature descriptorNearest;
    descriptorNearest.position = Eigen::Vector3f(0.08f, 0.0f, 0.0f);
    descriptorNearest.descriptor = MakeDescriptor(3);
    descriptorPriorityFeatures.push_back(std::move(descriptorNearest));
    ORB_SLAM3::VisualFeatureMap descriptorPriorityMap;
    ok &= Check(descriptorPriorityMap.SetFeatures(
                    std::move(descriptorPriorityFeatures), &error),
                "descriptor-priority map accepts base features: " + error);
    ORB_SLAM3::VisualFeatureObservationVector descriptorPriorityObservations;
    const int descriptorPriorityFrames[] = {0, 0, 1};
    for (const int frame : descriptorPriorityFrames) {
        descriptorPriorityObservations.push_back(MakeObservation(
            Eigen::Vector3f(0.02f, 0.0f, 0.0f), MakeDescriptor(3), frame));
        SetTrackIdentity(&descriptorPriorityObservations.back(),
                         1, 1, 1, 90);
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector descriptorPriorityLinks;
    ok &= Check(descriptorPriorityMap.AppendConfirmedObservations(
                    descriptorPriorityObservations, trackConfig,
                    &updateReport, &error, &descriptorPriorityLinks),
                "descriptor-priority observations are processed: " + error);
    ok &= Check(descriptorPriorityMap.Size() == 2 &&
                    updateReport.matched_existing_features == 3 &&
                    descriptorPriorityMap.Features()[1].observations == 2 &&
                    descriptorPriorityLinks.size() == 3 &&
                    descriptorPriorityLinks[0] == 1 &&
                    descriptorPriorityLinks[1] == 1 &&
                    descriptorPriorityLinks[2] == 1,
                "old-feature selection counts only independent track supports");

    // Aggregate matching cannot make descriptor compatibility transitive.
    // The representative is within 55 bits of the old feature and every
    // member is within 55 bits of the representative, while the last member
    // is still 64 bits from the final old feature and must remain unlinked.
    ORB_SLAM3::VisualFeatureVector finalGateFeatures;
    ORB_SLAM3::VisualFeature finalGateFeature;
    finalGateFeature.position = Eigen::Vector3f::Zero();
    finalGateFeature.descriptor = MakeDescriptor(1);
    finalGateFeature.observations = 4;
    finalGateFeatures.push_back(std::move(finalGateFeature));
    ORB_SLAM3::VisualFeatureMap finalGateMap;
    ok &= Check(finalGateMap.SetFeatures(
                    std::move(finalGateFeatures), &error),
                "final-gate map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig finalGateConfig = trackConfig;
    finalGateConfig.maximum_descriptor_distance = 55;
    ORB_SLAM3::VisualFeatureObservationVector finalGateObservations;
    finalGateObservations.push_back(MakeObservation(
        Eigen::Vector3f::Zero(), MakeDescriptor(0), 0));
    finalGateObservations.push_back(MakeObservation(
        Eigen::Vector3f::Zero(), MakeDescriptor(0), 1));
    finalGateObservations.push_back(MakeObservation(
        Eigen::Vector3f::Zero(), MakeDescriptor(2), 2));
    for (auto& observation : finalGateObservations) {
        SetTrackIdentity(&observation, 2, 3, 4, 91);
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector finalGateLinks;
    ok &= Check(finalGateMap.AppendConfirmedObservations(
                    finalGateObservations, finalGateConfig,
                    &updateReport, &error, &finalGateLinks),
                "final descriptor gate observations are processed: " + error);
    ok &= Check(finalGateMap.Size() == 1 &&
                    finalGateMap.Features()[0].observations == 6 &&
                    updateReport.matched_existing_features == 2 &&
                    finalGateLinks.size() == 3 &&
                    finalGateLinks[0] == 0 && finalGateLinks[1] == 0 &&
                    finalGateLinks[2] ==
                        ORB_SLAM3::kInvalidVisualFeatureIndex,
                "every old-feature association passes the final descriptor gate");

    // The numeric MapPoint id is not globally unique. Every component of the
    // source/generation/segment/track identity participates in grouping.
    ORB_SLAM3::VisualFeatureVector identityBaseFeatures;
    ORB_SLAM3::VisualFeature identityBase;
    identityBase.position = Eigen::Vector3f::Zero();
    identityBase.descriptor = MakeDescriptor(30);
    identityBaseFeatures.push_back(std::move(identityBase));
    ORB_SLAM3::VisualFeatureMap identityMap;
    ok &= Check(identityMap.SetFeatures(
                    std::move(identityBaseFeatures), &error),
                "full-identity map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureObservationVector identityObservations;
    const uint32_t identitySources[] = {1, 1, 1, 2};
    const uint64_t identityGenerations[] = {1, 2, 1, 1};
    const uint64_t identitySegments[] = {1, 1, 2, 1};
    for (int group = 0; group < 4; ++group) {
        for (int frame = 0; frame < 2; ++frame) {
            identityObservations.push_back(MakeObservation(
                Eigen::Vector3f(2.0f + static_cast<float>(group), 0.0f, 0.0f),
                MakeDescriptor(30), frame));
            SetTrackIdentity(
                &identityObservations.back(), identitySources[group],
                identityGenerations[group], identitySegments[group], 9);
        }
    }
    ORB_SLAM3::VisualFeatureObservationAssociationVector identityLinks;
    ok &= Check(identityMap.AppendConfirmedObservations(
                    identityObservations, trackConfig, &updateReport,
                    &error, &identityLinks),
                "full-identity observations are processed: " + error);
    std::set<std::size_t> identityTargets(identityLinks.begin(),
                                          identityLinks.end());
    ok &= Check(identityMap.Size() == 5 &&
                    updateReport.confirmed_features == 4 &&
                    identityTargets.size() == 4 &&
                    identityTargets.count(
                        ORB_SLAM3::kInvalidVisualFeatureIndex) == 0,
                "equal numeric track ids with different provenance stay separate");

    // Tracks sharing one physical candidate join the same pending cluster
    // before promotion. Input permutation cannot change the resulting map,
    // and a same-frame duplicate is linked without becoming a confirmation.
    const auto MakeDelayedPromotionInput = [&]() {
        ORB_SLAM3::VisualFeatureObservationVector batch;
        batch.push_back(MakeObservation(
            Eigen::Vector3f(2.00f, 1.0f, 0.0f), MakeDescriptor(44), 0));
        SetTrackIdentity(&batch.back(), 3, 5, 7, 100);
        batch.push_back(MakeObservation(
            Eigen::Vector3f(2.01f, 1.0f, 0.0f), MakeDescriptor(45), 0));
        SetTrackIdentity(&batch.back(), 3, 5, 7, 100);
        batch.push_back(MakeObservation(
            Eigen::Vector3f(2.00f, 1.0f, 0.0f), MakeDescriptor(44), 1));
        SetTrackIdentity(&batch.back(), 3, 5, 7, 100);
        for (int frame = 0; frame < 2; ++frame) {
            batch.push_back(MakeObservation(
                Eigen::Vector3f(2.02f, 1.0f, 0.0f), MakeDescriptor(44), frame));
            SetTrackIdentity(&batch.back(), 3, 5, 7, 200);
        }
        return batch;
    };
    const auto MakeDelayedPromotionMap = [&]() {
        ORB_SLAM3::VisualFeatureVector features;
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f::Zero();
        feature.descriptor = MakeDescriptor(44);
        features.push_back(std::move(feature));
        ORB_SLAM3::VisualFeatureMap map;
        map.SetFeatures(std::move(features), &error);
        return map;
    };
    ORB_SLAM3::VisualFeatureObservationVector delayedForward =
        MakeDelayedPromotionInput();
    ORB_SLAM3::VisualFeatureObservationVector delayedReverse = delayedForward;
    std::reverse(delayedReverse.begin(), delayedReverse.end());
    ORB_SLAM3::VisualFeatureMap delayedForwardMap = MakeDelayedPromotionMap();
    ORB_SLAM3::VisualFeatureMap delayedReverseMap = MakeDelayedPromotionMap();
    ORB_SLAM3::VisualFeatureObservationAssociationVector delayedForwardLinks;
    ORB_SLAM3::VisualFeatureObservationAssociationVector delayedReverseLinks;
    ok &= Check(delayedForwardMap.AppendConfirmedObservations(
                    delayedForward, trackConfig, &updateReport,
                    &error, &delayedForwardLinks),
                "forward delayed-promotion batch is processed: " + error);
    ok &= Check(delayedReverseMap.AppendConfirmedObservations(
                    delayedReverse, trackConfig, &updateReport,
                    &error, &delayedReverseLinks),
                "reversed delayed-promotion batch is processed: " + error);
    const bool allForwardLinked = std::all_of(
        delayedForwardLinks.begin(), delayedForwardLinks.end(),
        [](std::size_t index) { return index == 1; });
    const bool allReverseLinked = std::all_of(
        delayedReverseLinks.begin(), delayedReverseLinks.end(),
        [](std::size_t index) { return index == 1; });
    ok &= Check(delayedForwardMap.Size() == 2 &&
                    delayedReverseMap.Size() == 2 &&
                    delayedForwardMap.PrefixFingerprint(2) ==
                        delayedReverseMap.PrefixFingerprint(2) &&
                    delayedForwardMap.Features()[1].observations == 2 &&
                    delayedReverseMap.Features()[1].observations == 2 &&
                    allForwardLinked && allReverseLinked,
                "track batching delays promotion and is input-order deterministic");

    // A geometrically unstable candidate and a descriptor-incompatible
    // candidate must not be promoted merely because they share a location.
    ORB_SLAM3::VisualFeatureVector spreadBaseFeatures;
    ORB_SLAM3::VisualFeature spreadBase;
    spreadBase.position = Eigen::Vector3f::Zero();
    spreadBase.descriptor = MakeDescriptor(1);
    spreadBase.observations = 1;
    spreadBaseFeatures.push_back(std::move(spreadBase));
    ORB_SLAM3::VisualFeatureMap spreadMap;
    ok &= Check(spreadMap.SetFeatures(std::move(spreadBaseFeatures), &error),
                "spread test map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig strictConfig = updateConfig;
    strictConfig.minimum_confirmations = 6;
    strictConfig.minimum_frame_gap = 1;
    strictConfig.maximum_position_spread_m = 0.05f;
    strictConfig.maximum_pending_clusters = 10;
    const Eigen::Vector3f spreadPosition(2.0f, 2.0f, 2.0f);
    ORB_SLAM3::VisualFeatureObservationVector spreadObservations;
    spreadObservations.push_back(MakeObservation(
        spreadPosition, MakeDescriptor(7), 0));
    spreadObservations.push_back(MakeObservation(
        spreadPosition + Eigen::Vector3f(0.049f, 0.0f, 0.0f),
        MakeDescriptor(7), 1));
    spreadObservations.push_back(MakeObservation(
        spreadPosition + Eigen::Vector3f(-0.024f, 0.0f, 0.0f),
        MakeDescriptor(7), 2));
    spreadObservations.push_back(MakeObservation(
        spreadPosition + Eigen::Vector3f(-0.041f, 0.0f, 0.0f),
        MakeDescriptor(7), 3));
    // This sample is close enough to the current centroid to be considered
    // the same tentative track, but it would move the oldest sample beyond
    // the allowed cluster spread. It must therefore be rejected.
    spreadObservations.push_back(MakeObservation(
        spreadPosition + Eigen::Vector3f(-0.053f, 0.0f, 0.0f),
        MakeDescriptor(7), 4));
    ok &= Check(spreadMap.AppendConfirmedObservations(
                    spreadObservations, strictConfig, &updateReport, &error),
                "spread test observations are processed: " + error);
    ok &= Check(spreadMap.Size() == 1 &&
                    updateReport.confirmed_features == 0 &&
                    updateReport.pending_clusters == 2,
                "spatially unstable candidate is rejected");

    ORB_SLAM3::VisualFeatureVector descriptorBaseFeatures;
    ORB_SLAM3::VisualFeature descriptorBase;
    descriptorBase.position = Eigen::Vector3f::Zero();
    descriptorBase.descriptor = MakeDescriptor(2);
    descriptorBase.observations = 1;
    descriptorBaseFeatures.push_back(std::move(descriptorBase));
    ORB_SLAM3::VisualFeatureMap descriptorMap;
    ok &= Check(descriptorMap.SetFeatures(
                    std::move(descriptorBaseFeatures), &error),
                "descriptor test map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureObservationVector descriptorObservations;
    descriptorObservations.push_back(MakeObservation(
        Eigen::Vector3f(2.0f, 2.0f, 2.0f), MakeDescriptor(3), 0));
    descriptorObservations.push_back(MakeObservation(
        Eigen::Vector3f(2.0f, 2.0f, 2.0f), MakeDescriptor(240), 1));
    ok &= Check(descriptorMap.AppendConfirmedObservations(
                    descriptorObservations, strictConfig, &updateReport, &error),
                "descriptor test observations are processed: " + error);
    ok &= Check(descriptorMap.Size() == 1 &&
                    updateReport.confirmed_features == 0 &&
                    updateReport.pending_clusters == 2,
                "descriptor-incompatible observations stay separate");

    // Invalid records and pending-cluster capacity are reported rather than
    // silently changing the persistent feature set.
    ORB_SLAM3::VisualFeatureObservation invalidObservation =
        MakeObservation(Eigen::Vector3f::Zero(), MakeDescriptor(4), 0);
    invalidObservation.position.x() =
        std::numeric_limits<float>::quiet_NaN();
    ORB_SLAM3::VisualFeatureObservationVector invalidRecords;
    invalidRecords.push_back(std::move(invalidObservation));
    ok &= Check(updateMap.AppendConfirmedObservations(
                    invalidRecords, updateConfig, &updateReport, &error),
                "invalid update record is handled: " + error);
    ok &= Check(updateReport.invalid_observations == 1,
                "invalid update record is reported");

    ORB_SLAM3::VisualFeatureMap capacityMap;
    ORB_SLAM3::VisualFeatureVector capacityFeatures;
    ORB_SLAM3::VisualFeature capacityBase;
    capacityBase.position = Eigen::Vector3f::Zero();
    capacityBase.descriptor = MakeDescriptor(5);
    capacityFeatures.push_back(std::move(capacityBase));
    ok &= Check(capacityMap.SetFeatures(std::move(capacityFeatures), &error),
                "capacity test map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureMapUpdateConfig capacityConfig = updateConfig;
    capacityConfig.maximum_pending_clusters = 1;
    ORB_SLAM3::VisualFeatureObservationVector capacityObservations;
    capacityObservations.push_back(MakeObservation(
        Eigen::Vector3f(2.0f, 0.0f, 0.0f), MakeDescriptor(6), 0));
    capacityObservations.push_back(MakeObservation(
        Eigen::Vector3f(3.0f, 0.0f, 0.0f), MakeDescriptor(6), 0));
    ok &= Check(capacityMap.AppendConfirmedObservations(
                    capacityObservations, capacityConfig, &updateReport, &error),
                "pending capacity is handled: " + error);
    ok &= Check(capacityMap.Size() == 1 &&
                    updateReport.capacity_rejections == 1 &&
                    updateReport.pending_clusters == 1,
                "pending-cluster capacity prevents unbounded growth");

    // Lifecycle evidence is conservative: an unknown/occluded feature does
    // not age, repeated visible failures move it through uncertain to
    // obsolete, and a tentative feature can reactivate after stable matches.
    ORB_SLAM3::VisualFeature lifecycleFeature;
    lifecycleFeature.position = Eigen::Vector3f(1.0f, 1.0f, 1.0f);
    lifecycleFeature.descriptor = MakeDescriptor(42);
    lifecycleFeature.observations = 4;
    lifecycleFeature.source_count = 1;
    ORB_SLAM3::VisualFeatureVector lifecycleRecords;
    lifecycleRecords.push_back(std::move(lifecycleFeature));
    ORB_SLAM3::VisualFeatureMap lifecycleMap;
    ok &= Check(lifecycleMap.SetFeatures(std::move(lifecycleRecords), &error),
                "lifecycle map accepts base feature: " + error);
    ORB_SLAM3::VisualFeatureLifecycleConfig lifecycleConfig;
    lifecycleConfig.failures_to_uncertain = 2;
    lifecycleConfig.failures_to_obsolete = 4;
    lifecycleConfig.successes_to_reactivate = 2;
    ORB_SLAM3::VisualFeatureLifecycleReport lifecycleReport;
    ORB_SLAM3::VisualFeatureLifecycleEvidence unknown;
    unknown.feature_index = 0;
    unknown.frame_index = 0;
    unknown.timestamp = 0.0;
    unknown.predicted_visible = false;
    ok &= Check(lifecycleMap.ApplyLifecycleEvidence(
                    {unknown}, lifecycleConfig, &lifecycleReport, &error),
                "unknown lifecycle evidence is handled: " + error);
    ok &= Check(lifecycleReport.ignored_unobserved == 1 &&
                    lifecycleMap.Features()[0].consecutive_failures == 0,
                "unobserved feature remains unknown");

    ORB_SLAM3::VisualFeatureLifecycleEvidence invalidLifecycle = unknown;
    invalidLifecycle.predicted_visible = true;
    invalidLifecycle.timestamp =
        -std::numeric_limits<double>::infinity();
    invalidLifecycle.frame_index = 1;
    ok &= Check(lifecycleMap.ApplyLifecycleEvidence(
                    {invalidLifecycle}, lifecycleConfig, &lifecycleReport,
                    &error),
                "non-finite lifecycle evidence is handled: " + error);
    ok &= Check(lifecycleReport.invalid_evidence == 1 &&
                    lifecycleMap.Features()[0].consecutive_failures == 0,
                "non-finite lifecycle evidence is rejected");

    ORB_SLAM3::VisualFeatureLifecycleEvidence failure = unknown;
    failure.predicted_visible = true;
    failure.matched = false;
    failure.frame_index = 1;
    ok &= Check(lifecycleMap.ApplyLifecycleEvidence(
                    {failure, failure}, lifecycleConfig, &lifecycleReport,
                    &error),
                "duplicate visible evidence is handled: " + error);
    ok &= Check(lifecycleReport.visible_evidence == 1 &&
                    lifecycleMap.Features()[0].consecutive_failures == 1 &&
                    lifecycleMap.Features()[0].lifecycle ==
                        ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE,
                "same-frame failure is counted once");
    failure.frame_index = 2;
    ok &= Check(lifecycleMap.ApplyLifecycleEvidence(
                    {failure}, lifecycleConfig, &lifecycleReport, &error),
                "second visible failure is handled: " + error);
    ok &= Check(lifecycleMap.Features()[0].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::UNCERTAIN &&
                    lifecycleReport.became_uncertain == 1,
                "repeated visible failures enter uncertain state");
    failure.frame_index = 3;
    lifecycleMap.ApplyLifecycleEvidence({failure}, lifecycleConfig,
                                        &lifecycleReport, &error);
    failure.frame_index = 4;
    lifecycleMap.ApplyLifecycleEvidence({failure}, lifecycleConfig,
                                        &lifecycleReport, &error);
    ok &= Check(lifecycleMap.Features()[0].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::OBSOLETE &&
                    lifecycleReport.became_obsolete == 1,
                "persistent visible failures retire feature conservatively");
    ORB_SLAM3::VisualFeatureLifecycleEvidence recovery = failure;
    recovery.matched = true;
    recovery.frame_index = 5;
    recovery.timestamp = 0.5;
    recovery.source_id = 7;
    lifecycleMap.ApplyLifecycleEvidence({recovery}, lifecycleConfig,
                                        &lifecycleReport, &error);
    ok &= Check(lifecycleMap.Features()[0].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::OBSOLETE &&
                    lifecycleMap.Features()[0].successful_matches == 1 &&
                    lifecycleMap.Features()[0].source_count == 2,
                "obsolete feature is retained after a late match");

    ORB_SLAM3::VisualFeatureVector reactivationRecords;
    ORB_SLAM3::VisualFeature reactivationFeature;
    reactivationFeature.position = Eigen::Vector3f(2.0f, 2.0f, 2.0f);
    reactivationFeature.descriptor = MakeDescriptor(43);
    reactivationFeature.lifecycle =
        ORB_SLAM3::VisualFeatureLifecycleState::UNCERTAIN;
    reactivationFeature.consecutive_failures = 2;
    reactivationRecords.push_back(std::move(reactivationFeature));
    ORB_SLAM3::VisualFeatureMap reactivationMap;
    reactivationMap.SetFeatures(std::move(reactivationRecords), &error);
    ORB_SLAM3::VisualFeatureLifecycleEvidence match;
    match.feature_index = 0;
    match.predicted_visible = true;
    match.matched = true;
    match.frame_index = 10;
    match.timestamp = 1.0;
    reactivationMap.ApplyLifecycleEvidence({match}, lifecycleConfig,
                                           &lifecycleReport, &error);
    match.frame_index = 11;
    reactivationMap.ApplyLifecycleEvidence({match}, lifecycleConfig,
                                           &lifecycleReport, &error);
    ok &= Check(reactivationMap.Features()[0].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::ACTIVE &&
                    lifecycleReport.reactivated == 1,
                "uncertain feature reactivates after stable matches");

    ORB_SLAM3::VisualFeature pendingFeature;
    pendingFeature.position = Eigen::Vector3f(4.0f, 1.0f, 2.0f);
    pendingFeature.descriptor = MakeDescriptor(91);
    ORB_SLAM3::VisualFeatureVector pendingFeatures;
    pendingFeatures.push_back(std::move(pendingFeature));
    ORB_SLAM3::VisualFeatureMap pendingMap;
    ok &= Check(pendingMap.SetFeatures(std::move(pendingFeatures), &error),
                "pending feature map is valid: " + error);
    ORB_SLAM3::VisualFeatureLifecycleEvidence trustedMatch;
    trustedMatch.feature_index = 0;
    trustedMatch.predicted_visible = true;
    trustedMatch.matched = true;
    trustedMatch.timestamp = 1.0;
    trustedMatch.frame_index = 10;
    trustedMatch.source_id = 71;
    trustedMatch.trusted_map_validation = true;
    pendingMap.ApplyLifecycleEvidence({trustedMatch}, lifecycleConfig,
                                      &lifecycleReport, &error);
    trustedMatch.frame_index = 12;
    trustedMatch.timestamp = 1.2;
    pendingMap.ApplyLifecycleEvidence({trustedMatch}, lifecycleConfig,
                                      &lifecycleReport, &error);
    ok &= Check(!pendingMap.Features()[0].globally_verified &&
                    pendingMap.Features()[0].trusted_map_validation_count == 1,
                "nearby same-route matches do not immediately verify a new point");
    trustedMatch.frame_index = 15;
    trustedMatch.timestamp = 1.5;
    pendingMap.ApplyLifecycleEvidence({trustedMatch}, lifecycleConfig,
                                      &lifecycleReport, &error);
    ok &= Check(pendingMap.Features()[0].globally_verified &&
                    pendingMap.Features()[0].trusted_map_validation_count == 2 &&
                    lifecycleReport.newly_verified == 1,
                "spaced observations from a trusted map pose verify a new point");

    ORB_SLAM3::VisualFeatureVector gapRecords;
    ORB_SLAM3::VisualFeature gapFeature;
    gapFeature.position = Eigen::Vector3f(3.0f, 3.0f, 3.0f);
    gapFeature.descriptor = MakeDescriptor(44);
    gapRecords.push_back(std::move(gapFeature));
    ORB_SLAM3::VisualFeatureMap gapMap;
    ok &= Check(gapMap.SetFeatures(std::move(gapRecords), &error),
                "lifecycle gap map accepts feature: " + error);
    ORB_SLAM3::VisualFeatureLifecycleConfig gapConfig = lifecycleConfig;
    gapConfig.failures_to_uncertain = 2;
    gapConfig.failures_to_obsolete = 4;
    gapConfig.minimum_failure_frame_gap = 3;
    ORB_SLAM3::VisualFeatureLifecycleReport gapReport;
    ORB_SLAM3::VisualFeatureLifecycleEvidence gapEvidence;
    gapEvidence.feature_index = 0;
    gapEvidence.predicted_visible = true;
    gapEvidence.matched = false;
    gapEvidence.source_id = 11;
    std::size_t gapSuppressed = 0;
    for (int frame = 0; frame < 4; ++frame) {
        gapEvidence.frame_index = frame;
        gapMap.ApplyLifecycleEvidence({gapEvidence}, gapConfig,
                                      &gapReport, &error);
        gapSuppressed += gapReport.temporally_suppressed;
    }
    ok &= Check(gapMap.Features()[0].consecutive_failures == 2 &&
                    gapSuppressed == 2 &&
                    gapMap.Features()[0].lifecycle ==
                        ORB_SLAM3::VisualFeatureLifecycleState::UNCERTAIN,
                "correlated lifecycle misses are temporally suppressed");
    gapEvidence.source_id = 12;
    gapEvidence.frame_index = 4;
    gapMap.ApplyLifecycleEvidence({gapEvidence}, gapConfig, &gapReport, &error);
    ok &= Check(gapMap.Features()[0].consecutive_failures == 3,
                "source transition provides independent lifecycle evidence");

    // Adding a confirmed feature must extend lifecycle state without erasing
    // the temporal stamp already stored for older features.
    ORB_SLAM3::VisualFeature lifecycleAppendFeature;
    lifecycleAppendFeature.position = Eigen::Vector3f(3.5f, 3.5f, 3.5f);
    lifecycleAppendFeature.descriptor = MakeDescriptor(46);
    ORB_SLAM3::VisualFeatureVector lifecycleAppendRecords;
    lifecycleAppendRecords.push_back(std::move(lifecycleAppendFeature));
    ORB_SLAM3::VisualFeatureMap lifecycleAppendMap;
    ok &= Check(lifecycleAppendMap.SetFeatures(
                    std::move(lifecycleAppendRecords), &error),
                "lifecycle append map accepts feature: " + error);
    ORB_SLAM3::VisualFeatureLifecycleEvidence lifecycleAppendMiss;
    lifecycleAppendMiss.feature_index = 0;
    lifecycleAppendMiss.predicted_visible = true;
    lifecycleAppendMiss.matched = false;
    lifecycleAppendMiss.source_id = 50;
    lifecycleAppendMiss.frame_index = 0;
    lifecycleAppendMap.ApplyLifecycleEvidence(
        {lifecycleAppendMiss}, gapConfig, &gapReport, &error);
    ORB_SLAM3::VisualFeatureObservationVector lifecycleAppendObservations;
    lifecycleAppendObservations.push_back(MakeObservation(
        Eigen::Vector3f(8.0f, 8.0f, 8.0f), MakeDescriptor(47), 0));
    lifecycleAppendObservations.back().source_id = 60;
    lifecycleAppendObservations.push_back(MakeObservation(
        Eigen::Vector3f(8.0f, 8.0f, 8.0f), MakeDescriptor(47), 3));
    lifecycleAppendObservations.back().source_id = 60;
    ok &= Check(lifecycleAppendMap.AppendConfirmedObservations(
                    lifecycleAppendObservations, repartitionedConfig,
                    &missingTimestampReport, &error),
                "feature append preserves lifecycle state: " + error);
    lifecycleAppendMiss.frame_index = 1;
    ok &= Check(lifecycleAppendMap.ApplyLifecycleEvidence(
                    {lifecycleAppendMiss}, gapConfig, &gapReport, &error),
                "old lifecycle evidence remains usable after append: " +
                    error);
    ok &= Check(lifecycleAppendMap.Size() == 2 &&
                    lifecycleAppendMap.Features()[0].consecutive_failures ==
                        1 &&
                    gapReport.temporally_suppressed == 1,
                "feature append retains old lifecycle temporal state");

    ORB_SLAM3::VisualFeature viewpointFeature;
    viewpointFeature.position = Eigen::Vector3f(4.0f, 4.0f, 4.0f);
    viewpointFeature.descriptor = MakeDescriptor(45);
    ORB_SLAM3::VisualFeatureVector viewpointRecords;
    viewpointRecords.push_back(std::move(viewpointFeature));
    ORB_SLAM3::VisualFeatureMap viewpointMap;
    ok &= Check(viewpointMap.SetFeatures(std::move(viewpointRecords), &error),
                "viewpoint lifecycle map accepts feature: " + error);
    ORB_SLAM3::VisualFeatureLifecycleConfig viewpointConfig = lifecycleConfig;
    viewpointConfig.require_viewpoint_compatibility = true;
    viewpointConfig.maximum_viewpoint_angle_deg = 60.0f;
    ORB_SLAM3::VisualFeatureLifecycleEvidence viewpointMiss;
    viewpointMiss.feature_index = 0;
    viewpointMiss.predicted_visible = true;
    viewpointMiss.matched = false;
    viewpointMiss.frame_index = 20;
    viewpointMiss.source_id = 13;
    viewpointMiss.reference_viewpoint_known = true;
    viewpointMiss.minimum_viewpoint_angle_deg = 15.0f;
    ORB_SLAM3::VisualFeatureLifecycleReport viewpointReport;
    ok &= Check(viewpointMap.ApplyLifecycleEvidence(
                    {viewpointMiss}, viewpointConfig, &viewpointReport, &error),
                "compatible-view miss is handled: " + error);
    ok &= Check(viewpointMap.Features()[0].consecutive_failures == 1 &&
                    viewpointReport.viewpoint_checked == 1 &&
                    viewpointReport.viewpoint_compatible == 1 &&
                    viewpointReport.viewpoint_suppressed == 0,
                "compatible-view miss advances lifecycle failure count");

    viewpointMiss.frame_index = 21;
    viewpointMiss.minimum_viewpoint_angle_deg = 120.0f;
    viewpointMap.ApplyLifecycleEvidence(
        {viewpointMiss}, viewpointConfig, &viewpointReport, &error);
    ok &= Check(viewpointMap.Features()[0].consecutive_failures == 1 &&
                    viewpointReport.viewpoint_checked == 1 &&
                    viewpointReport.viewpoint_compatible == 0 &&
                    viewpointReport.viewpoint_suppressed == 1,
                "reverse-view miss is suppressed");

    viewpointMiss.frame_index = 22;
    viewpointMiss.reference_viewpoint_known = false;
    viewpointMiss.minimum_viewpoint_angle_deg = -1.0f;
    viewpointMap.ApplyLifecycleEvidence(
        {viewpointMiss}, viewpointConfig, &viewpointReport, &error);
    ok &= Check(viewpointMap.Features()[0].consecutive_failures == 1 &&
                    viewpointReport.viewpoint_unknown == 1 &&
                    viewpointReport.viewpoint_suppressed == 1,
                "missing reference direction fails closed for a miss");

    viewpointMiss.frame_index = 23;
    viewpointMiss.matched = true;
    viewpointMiss.reference_viewpoint_known = true;
    viewpointMiss.minimum_viewpoint_angle_deg = 120.0f;
    viewpointMap.ApplyLifecycleEvidence(
        {viewpointMiss}, viewpointConfig, &viewpointReport, &error);
    ok &= Check(viewpointMap.Features()[0].consecutive_failures == 0 &&
                    viewpointMap.Features()[0].consecutive_successes == 1 &&
                    viewpointReport.matched_evidence == 1 &&
                    viewpointReport.viewpoint_suppressed == 0,
                "reverse-view geometric match remains positive evidence");

    ORB_SLAM3::VisualFeature legacyViewpointFeature;
    legacyViewpointFeature.position = Eigen::Vector3f(5.0f, 5.0f, 5.0f);
    legacyViewpointFeature.descriptor = MakeDescriptor(46);
    ORB_SLAM3::VisualFeatureVector legacyViewpointRecords;
    legacyViewpointRecords.push_back(std::move(legacyViewpointFeature));
    ORB_SLAM3::VisualFeatureMap legacyViewpointMap;
    legacyViewpointMap.SetFeatures(std::move(legacyViewpointRecords), &error);
    ORB_SLAM3::VisualFeatureLifecycleConfig legacyViewpointConfig =
        viewpointConfig;
    legacyViewpointConfig.require_viewpoint_compatibility = false;
    viewpointMiss.matched = false;
    viewpointMiss.frame_index = 24;
    viewpointMiss.reference_viewpoint_known = false;
    viewpointMiss.minimum_viewpoint_angle_deg = -1.0f;
    legacyViewpointMap.ApplyLifecycleEvidence(
        {viewpointMiss}, legacyViewpointConfig, &viewpointReport, &error);
    ok &= Check(
        legacyViewpointMap.Features()[0].consecutive_failures == 1 &&
            viewpointReport.viewpoint_unknown == 1 &&
            viewpointReport.viewpoint_suppressed == 0,
        "disabled viewpoint gate preserves legacy miss behavior");

    ok &= Check(lifecycleMap.MarkFeatureReplaced(0, &error),
                "feature can be marked replaced: " + error);
    ok &= Check(lifecycleMap.Features()[0].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::REPLACED,
                "replacement state is externally visible");
    const std::string lifecycleMapPath =
        "/tmp/visual_localization_lifecycle_test.vmap";
    ORB_SLAM3::VisualFeatureMap lifecycleReloaded;
    ORB_SLAM3::VisualCameraModel lifecycleCamera;
    ok &= Check(lifecycleMap.Save(lifecycleMapPath, camera, &error),
                "lifecycle state serializes: " + error);
    ok &= Check(ORB_SLAM3::VisualFeatureMap::Load(
                    lifecycleMapPath, &lifecycleReloaded, &lifecycleCamera,
                    &error),
                "lifecycle state reloads: " + error);
    ok &= Check(lifecycleReloaded.Features()[0].lifecycle ==
                    ORB_SLAM3::VisualFeatureLifecycleState::REPLACED &&
                    lifecycleReloaded.Features()[0].successful_matches == 1,
                "lifecycle evidence survives save/load");

    const std::string atomicMapPath = "/tmp/visual_localization_atomic_test.vmap";
    std::remove(atomicMapPath.c_str());
    ok &= Check(updateMap.SaveAtomic(atomicMapPath, camera, &error),
                "updated feature map saves atomically: " + error);
    ORB_SLAM3::VisualFeatureMap reloadedUpdateMap;
    ORB_SLAM3::VisualCameraModel reloadedUpdateCamera;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::Load(
                    atomicMapPath, &reloadedUpdateMap, &reloadedUpdateCamera,
                    &error),
                "atomically saved update map reloads: " + error);
    ok &= Check(reloadedUpdateMap.Size() == updateMap.Size(),
                "atomic save/load preserves updated feature count");

    // The exploratory sidecar keeps coordinate generations separate and can
    // re-estimate one bridge from several archived anchor frames without
    // touching the persistent feature map.
    ORB_SLAM3::ExplorationSubmap exploration;
    for (int frameIndex = 0; frameIndex < 5; ++frameIndex) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 0.1 * frameIndex;
        frame.map_id = 7;
        frame.coordinate_revision = 3;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = frameIndex != 0;
        frame.bridge_stable = true;
        frame.has_anchor = true;
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(-0.2f * frameIndex, 0.0f, 0.0f));
        frame.prior_camera_from_map = frame.camera_from_local;
        frame.anchor_inliers = 30;
        frame.anchor_reprojection_rmse_px = 1.0f;
        ok &= Check(exploration.AddFrame(std::move(frame), &error),
                    "exploration frame is accepted: " + error);
    }
    ORB_SLAM3::ExplorationSubmapFrame newGeneration;
    newGeneration.frame_index = 5;
    newGeneration.timestamp = 0.5;
    newGeneration.map_id = 7;
    newGeneration.coordinate_revision = 4;
    newGeneration.bridge_generation = 2;
    newGeneration.pose_valid = true;
    ok &= Check(exploration.AddFrame(std::move(newGeneration), &error),
                "unanchored exploration generation is retained: " + error);

    ORB_SLAM3::GlobalAnchorConfig explorationConfig;
    explorationConfig.minimum_anchors = 3;
    explorationConfig.stable_updates = 1;
    explorationConfig.minimum_inliers = 4;
    explorationConfig.scale_window_size = 5;
    explorationConfig.minimum_scale_pairs = 1;
    explorationConfig.minimum_scale_baseline_m = 0.05f;
    explorationConfig.minimum_scale = 0.5f;
    explorationConfig.maximum_scale = 2.0f;
    explorationConfig.maximum_similarity_rmse_m = 0.05f;
    ORB_SLAM3::ExplorationSubmapBridgeResultVector bridgeResults;
    ok &= Check(exploration.EvaluateBridges(
                    explorationConfig, &bridgeResults, &error),
                "exploration bridges can be evaluated: " + error);
    ok &= Check(bridgeResults.size() == 2 && bridgeResults[0].valid &&
                    bridgeResults[0].stable &&
                    bridgeResults[0].anchor_frames == 4 &&
                    bridgeResults[0].accepted_anchors == 4 &&
                    bridgeResults[0].translation_rmse_m < 1e-5f &&
                    bridgeResults[0].rotation_rmse_deg < 1e-5f &&
                    bridgeResults[0].map_from_local.translation().norm() <
                        1e-5f &&
                    !bridgeResults[1].valid,
                "exploration bridge stays within coordinate generations");
    ORB_SLAM3::ExplorationSubmapFinalPoseVector finalizedExplorationPoses;
    for (int frameIndex = 0; frameIndex < 5; ++frameIndex) {
        ORB_SLAM3::ExplorationSubmapFinalPose pose;
        pose.timestamp = 0.1 * frameIndex;
        pose.map_id = 7;
        pose.lost = false;
        pose.camera_from_world = Sophus::SE3f(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(-0.2f * frameIndex, 0.0f, 0.0f));
        finalizedExplorationPoses.push_back(std::move(pose));
    }
    ORB_SLAM3::ExplorationSubmapBridgeResultVector finalizedBridgeResults;
    ok &= Check(exploration.EvaluateBridges(
                    explorationConfig, finalizedExplorationPoses,
                    &finalizedBridgeResults, &error),
                "exploration bridges accept finalized backend poses: " +
                    error);
    ok &= Check(finalizedBridgeResults.size() == 2 &&
                    finalizedBridgeResults[0].valid &&
                    finalizedBridgeResults[0].finalized_pose_matches == 5 &&
                    finalizedBridgeResults[1].finalized_pose_misses == 1,
                "finalized bridge audit replaces online poses by timestamp");
    finalizedExplorationPoses[2].map_id = 99;
    finalizedBridgeResults.clear();
    ok &= Check(exploration.EvaluateBridges(
                    explorationConfig, finalizedExplorationPoses,
                    &finalizedBridgeResults, &error),
                "finalized bridge audit handles wrong-map poses: " + error);
    ok &= Check(finalizedBridgeResults.size() == 2 &&
                    finalizedBridgeResults[0].finalized_pose_wrong_map == 1,
                "wrong-map finalized pose is excluded from bridge");

    // Finalized replay must be able to rebuild map-frame observations from
    // the final backend pose and MapPoint snapshots without mutating the
    // archived online sidecar.
    ORB_SLAM3::ExplorationSubmap finalizedObservationSubmap;
    for (int frameIndex = 0; frameIndex < 4; ++frameIndex) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 1.0 + 0.1 * frameIndex;
        frame.map_id = 7;
        frame.coordinate_revision = 3;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = frameIndex != 0;
        frame.bridge_stable = true;
        frame.has_anchor = true;
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(-0.1f * frameIndex, 0.0f, 0.0f));
        frame.prior_camera_from_map = frame.camera_from_local;
        frame.anchor_inliers = 30;
        frame.anchor_reprojection_rmse_px = 1.0f;
        ORB_SLAM3::LocalVisualFeatureObservation observation;
        observation.local_position = Eigen::Vector3f(0.0f, 0.0f, 4.0f);
        observation.local_camera_center =
            frame.camera_from_local.inverse().translation();
        observation.pixel = Eigen::Vector2f(320.0f, 240.0f);
        observation.local_from_camera_rotation =
            Eigen::Matrix3f::Identity();
        observation.has_camera_center = true;
        observation.has_projection_geometry = true;
        observation.descriptor = cv::Mat::zeros(1, 32, CV_8U);
        observation.frame_index = frameIndex;
        observation.timestamp = frame.timestamp;
        observation.track_id = 42;
        observation.geometry_source =
            ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
        frame.observations.push_back(std::move(observation));
        ok &= Check(finalizedObservationSubmap.AddFrame(std::move(frame), &error),
                    "finalized observation frame is accepted: " + error);
    }
    ORB_SLAM3::ExplorationSubmapFinalLandmarkVector finalLandmarks;
    ORB_SLAM3::ExplorationSubmapFinalLandmark finalLandmark;
    finalLandmark.id = 42;
    finalLandmark.position = Eigen::Vector3f(0.0f, 0.0f, 4.0f);
    finalLandmark.observations = 3;
    finalLandmarks.push_back(finalLandmark);
    ORB_SLAM3::ExplorationSubmapFinalPoseVector finalObservationPoses;
    for (int frameIndex = 0; frameIndex < 4; ++frameIndex) {
        ORB_SLAM3::ExplorationSubmapFinalPose pose;
        pose.timestamp = 1.0 + 0.1 * frameIndex;
        pose.map_id = 7;
        pose.lost = false;
        pose.camera_from_world = Sophus::SE3f(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(-0.1f * frameIndex, 0.0f, 0.0f));
        finalObservationPoses.push_back(std::move(pose));
    }
    ORB_SLAM3::VisualFeatureObservationVector finalizedObservations;
    ORB_SLAM3::ExplorationSubmapObservationReport observationReport;
    ok &= Check(finalizedObservationSubmap.BuildFinalizedObservations(
                    explorationConfig, finalObservationPoses, finalLandmarks,
                    &finalizedObservations, &observationReport, &error),
                "finalized observations can be rebuilt: " + error);
    ok &= Check(observationReport.output_observations == 3 &&
                    observationReport.missing_final_landmarks == 0 &&
                    finalizedObservations.size() == 3 &&
                    (finalizedObservations[0].position -
                         Eigen::Vector3f(0.0f, 0.0f, 4.0f)).norm() < 1e-5f,
                "finalized observations use final map geometry");
    const std::string explorationPath =
        "/tmp/visual_localization_exploration_submap_test.bin";
    std::remove(explorationPath.c_str());
    ok &= Check(exploration.SaveAtomic(explorationPath, &error),
                "exploration sidecar saves atomically: " + error);
    ORB_SLAM3::ExplorationSubmap explorationReloaded;
    ok &= Check(ORB_SLAM3::ExplorationSubmap::Load(
                    explorationPath, &explorationReloaded, &error),
                "exploration sidecar reloads: " + error);
    const ORB_SLAM3::ExplorationSubmapReport explorationReport =
        explorationReloaded.Report();
    ok &= Check(explorationReport.frames == 6 &&
                    explorationReport.pose_valid_frames == 6 &&
                    explorationReloaded.Frames()[0].map_id == 7,
                "exploration sidecar preserves frame metadata");

    ORB_SLAM3::ExplorationSubmap poseJumpArchive;
    ORB_SLAM3::ExplorationSubmapFrame poseJumpFrame;
    poseJumpFrame.frame_index = 9;
    poseJumpFrame.timestamp = 0.9;
    poseJumpFrame.map_id = 7;
    poseJumpFrame.coordinate_revision = 3;
    poseJumpFrame.bridge_generation = 1;
    poseJumpFrame.pose_valid = true;
    poseJumpFrame.pose_jump_reset = true;
    ok &= Check(poseJumpArchive.AddFrame(poseJumpFrame, &error),
                "pose-jump boundary frame is accepted: " + error);
    const std::string poseJumpPath =
        "/tmp/visual_localization_exploration_pose_jump_v3_test.bin";
    ok &= Check(poseJumpArchive.SaveAtomic(poseJumpPath, &error),
                "pose-jump archive saves: " + error);
    ORB_SLAM3::ExplorationSubmap poseJumpReloaded;
    ok &= Check(ORB_SLAM3::ExplorationSubmap::Load(
                    poseJumpPath, &poseJumpReloaded, &error),
                "pose-jump archive reloads: " + error);
    ok &= Check(poseJumpReloaded.Size() == 1 &&
                    poseJumpReloaded.Frames()[0].pose_jump_reset,
                "v3 sidecar preserves the pose-jump boundary flag");

    std::ifstream explorationArchiveInput(
        explorationPath.c_str(), std::ios::binary);
    const std::string explorationArchive(
        (std::istreambuf_iterator<char>(explorationArchiveInput)),
        std::istreambuf_iterator<char>());

    // Version 2 archives have the same frame layout as v3, but no pose-jump
    // flag. Downgrade this no-jump archive to verify v2 remains readable.
    const std::string legacyV2Path =
        "/tmp/visual_localization_exploration_submap_v2_test.bin";
    if (explorationArchive.size() >= 8 + sizeof(uint32_t)) {
        std::string legacyV2Archive = explorationArchive;
        const uint32_t legacyV2Version = 2;
        std::memcpy(&legacyV2Archive[8], &legacyV2Version,
                    sizeof(legacyV2Version));
        std::ofstream legacyV2Output(
            legacyV2Path.c_str(), std::ios::binary | std::ios::trunc);
        legacyV2Output.write(legacyV2Archive.data(),
                             static_cast<std::streamsize>(legacyV2Archive.size()));
        legacyV2Output.close();
        ORB_SLAM3::ExplorationSubmap legacyV2Reloaded;
        ok &= Check(ORB_SLAM3::ExplorationSubmap::Load(
                        legacyV2Path, &legacyV2Reloaded, &error),
                    "version-2 exploration sidecar remains readable: " + error);
        ok &= Check(legacyV2Reloaded.Size() == 6 &&
                        !legacyV2Reloaded.Frames()[0].pose_jump_reset,
                    "version-2 sidecar defaults pose-jump flags to false");
    }

    // Version 1 archives end after their frame records. Convert the v3
    // no-candidate archive above into that exact legacy shape and keep its
    // frame payload intact to exercise backward compatibility.
    const std::string legacyExplorationPath =
        "/tmp/visual_localization_exploration_submap_v1_test.bin";
    ok &= Check(explorationArchive.size() >= 8 + sizeof(uint32_t) + 21,
                "v3 exploration archive contains its empty candidate trailer");
    if (explorationArchive.size() >= 8 + sizeof(uint32_t) + 21) {
        std::string legacyArchive = explorationArchive;
        const uint32_t legacyVersion = 1;
        std::memcpy(&legacyArchive[8], &legacyVersion, sizeof(legacyVersion));
        legacyArchive.resize(legacyArchive.size() - 21);
        std::ofstream legacyArchiveOutput(
            legacyExplorationPath.c_str(),
            std::ios::binary | std::ios::trunc);
        legacyArchiveOutput.write(legacyArchive.data(),
                                  static_cast<std::streamsize>(
                                      legacyArchive.size()));
        legacyArchiveOutput.close();
        ORB_SLAM3::ExplorationSubmap legacyExplorationReloaded;
        ok &= Check(ORB_SLAM3::ExplorationSubmap::Load(
                        legacyExplorationPath, &legacyExplorationReloaded,
                        &error),
                    "version-1 exploration sidecar remains readable: " +
                        error);
        ok &= Check(legacyExplorationReloaded.Size() == 6 &&
                        !legacyExplorationReloaded.HasFinalizedUpdateCandidate(),
                    "version-1 sidecar keeps its frames without a candidate");
    }

    const ORB_SLAM3::VisualFeatureObservation expectedCandidate =
        finalizedObservations.front();
    ORB_SLAM3::VisualFeatureObservationVector archivedCandidate =
        finalizedObservations;
    ok &= Check(exploration.SetFinalizedUpdateCandidate(
                    123, 0x9f23a84b7612d5c1ull,
                    std::move(archivedCandidate), &error),
                "finalized update candidate binds to a reference prefix: " +
                    error);
    ok &= Check(exploration.SaveAtomic(explorationPath, &error),
                "submap with its final update candidate saves atomically: " +
                    error);
    ORB_SLAM3::ExplorationSubmap candidateReloaded;
    ok &= Check(ORB_SLAM3::ExplorationSubmap::Load(
                    explorationPath, &candidateReloaded, &error),
                "submap with its final update candidate reloads: " + error);
    const auto& reloadedCandidates =
        candidateReloaded.FinalizedUpdateCandidate();
    ok &= Check(candidateReloaded.HasFinalizedUpdateCandidate() &&
                    candidateReloaded.ReferenceFeatureCount() == 123 &&
                    candidateReloaded.ReferencePrefixFingerprint() ==
                        0x9f23a84b7612d5c1ull &&
                    reloadedCandidates.size() == finalizedObservations.size(),
                "candidate and reference-map binding survive serialization");
    ok &= Check(!reloadedCandidates.empty() &&
                    (reloadedCandidates.front().position -
                     expectedCandidate.position).norm() < 1e-6f &&
                    (reloadedCandidates.front().camera_center -
                     expectedCandidate.camera_center).norm() < 1e-6f &&
                    reloadedCandidates.front().timestamp ==
                        expectedCandidate.timestamp &&
                    reloadedCandidates.front().frame_index ==
                        expectedCandidate.frame_index &&
                    reloadedCandidates.front().track_id ==
                        expectedCandidate.track_id &&
                    cv::norm(reloadedCandidates.front().descriptor,
                             expectedCandidate.descriptor, cv::NORM_INF) == 0.0,
                "serialized update candidate keeps geometry and descriptor");
    candidateReloaded.Clear();
    ok &= Check(!candidateReloaded.HasFinalizedUpdateCandidate() &&
                    candidateReloaded.ReferenceFeatureCount() == 0 &&
                    candidateReloaded.FinalizedUpdateCandidate().empty(),
                "clearing a submap also clears its candidate binding");

    ORB_SLAM3::VisualFeatureMap emptyMap;
    ok &= Check(!emptyMap.SaveAtomic(atomicMapPath, camera, &error),
                "empty map cannot replace an existing atomic output");
    ORB_SLAM3::VisualFeatureMap preservedMap;
    ORB_SLAM3::VisualCameraModel preservedCamera;
    ok &= Check(ORB_SLAM3::VisualFeatureMap::Load(
                    atomicMapPath, &preservedMap, &preservedCamera, &error),
                "previous atomic output remains readable after failed save: " +
                    error);
    ok &= Check(preservedMap.Size() == updateMap.Size(),
                "failed atomic save leaves previous output untouched");

    std::remove(mapPath.c_str());
    std::remove(lifecycleMapPath.c_str());
    std::remove(atomicMapPath.c_str());
    std::remove(missingTimestampMapPath.c_str());
    std::remove(explorationPath.c_str());
    std::remove(legacyExplorationPath.c_str());
    if (!ok) return 1;
    std::cout << "visual_localization_test: PASS" << std::endl;
    return 0;
}
