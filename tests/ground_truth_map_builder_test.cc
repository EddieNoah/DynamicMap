#include "GroundTruthMapBuilder.h"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace {

bool Check(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

Eigen::Matrix3d LookAt(const Eigen::Vector3d& center,
                       const Eigen::Vector3d& target) {
    const Eigen::Vector3d z = (target - center).normalized();
    const Eigen::Vector3d x = Eigen::Vector3d::UnitY().cross(z).normalized();
    const Eigen::Vector3d y = z.cross(x).normalized();
    Eigen::Matrix3d worldFromCamera;
    worldFromCamera.col(0) = x;
    worldFromCamera.col(1) = y;
    worldFromCamera.col(2) = z;
    return worldFromCamera;
}

Eigen::Vector2d Project(
    const ORB_SLAM3::GroundTruthPinholeCamera& camera,
    const Eigen::Vector3d& point,
    const Eigen::Vector3d& center,
    const Eigen::Matrix3d& worldFromCamera) {
    const Eigen::Vector3d cameraPoint =
        worldFromCamera.transpose() * (point - center);
    return Eigen::Vector2d(
        camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx,
        camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy);
}

ORB_SLAM3::GroundTruthLandmarkInput MakeLandmark(
    uint64_t mapPointId,
    const Eigen::Vector3d& point,
    const ORB_SLAM3::GroundTruthPinholeCamera& camera,
    double baselineScale = 1.0) {
    ORB_SLAM3::GroundTruthLandmarkInput input;
    input.map_point_id = mapPointId;
    for (int index = 0; index < 5; ++index) {
        const double offset = (static_cast<double>(index) - 2.0) *
            0.45 * baselineScale;
        const Eigen::Vector3d center(offset, 0.08 * (index % 2), 0.0);
        const Eigen::Matrix3d rotation = LookAt(center, point);
        ORB_SLAM3::GroundTruthFeatureObservation observation;
        observation.world_from_camera_rotation = rotation;
        observation.world_from_camera_translation = center;
        observation.pixel = Project(camera, point, center, rotation);
        observation.pixel += Eigen::Vector2d(
            0.04 * (index - 2), 0.03 * ((index % 3) - 1));
        observation.keyframe_id = static_cast<uint64_t>(100 + index);
        observation.timestamp = 0.1 * index;
        input.observations.push_back(observation);
    }
    return input;
}

}  // namespace

int main() {
    bool ok = true;
    ORB_SLAM3::GroundTruthPinholeCamera camera;
    camera.fx = 520.0;
    camera.fy = 515.0;
    camera.cx = 320.0;
    camera.cy = 240.0;

    const Eigen::Vector3d expected(0.2, -0.15, 5.0);
    ORB_SLAM3::GroundTruthLandmarkInput robustInput =
        MakeLandmark(4242, expected, camera);
    ORB_SLAM3::GroundTruthFeatureObservation outlier =
        robustInput.observations[2];
    outlier.keyframe_id = 999;
    outlier.timestamp = 0.9;
    outlier.world_from_camera_translation = Eigen::Vector3d(0.25, -0.1, 0.0);
    outlier.world_from_camera_rotation =
        LookAt(outlier.world_from_camera_translation, expected);
    outlier.pixel = Project(camera, expected,
                            outlier.world_from_camera_translation,
                            outlier.world_from_camera_rotation) +
                    Eigen::Vector2d(85.0, -60.0);
    robustInput.observations.push_back(outlier);

    ORB_SLAM3::GroundTruthMapBuilder builder;
    ORB_SLAM3::GroundTruthLandmarkResult robustResult;
    std::string error;
    ok &= Check(builder.ReconstructLandmark(
                    camera, robustInput, &robustResult, &error),
                "robust reconstruction call succeeds: " + error);
    ok &= Check(robustResult.diagnostics.accepted,
                "well-observed landmark is accepted");
    ok &= Check(robustResult.map_point_id == 4242,
                "original MapPoint ID is retained");
    ok &= Check(robustResult.diagnostics.inlier_observations == 5 &&
                    robustResult.diagnostics.outlier_observations == 1 &&
                    robustResult.inlier_observation_indices.size() == 5,
                "one bad pixel association is rejected");
    ok &= Check((robustResult.position - expected).norm() < 0.005,
                "fixed-pose reconstruction recovers the metric point");
    ok &= Check(robustResult.diagnostics.final_reprojection_rmse_px < 0.2 &&
                    robustResult.diagnostics.maximum_parallax_deg > 10.0,
                "accepted landmark exposes reprojection and parallax quality");
    ok &= Check(std::isfinite(
                    robustResult.diagnostics.triangulation_position_sigma_m) &&
                    robustResult.diagnostics.triangulation_position_sigma_m >
                        0.0 &&
                    robustResult.diagnostics.triangulation_position_sigma_m <
                        0.05,
                "accepted landmark reports finite metric position uncertainty");

    ORB_SLAM3::VisualFeatureObservationVector queryObservations;
    for (const ORB_SLAM3::GroundTruthFeatureObservation& fixed :
         robustInput.observations) {
        ORB_SLAM3::VisualFeatureObservation observation;
        observation.position = Eigen::Vector3f(0.8f, 0.4f, 4.2f);
        observation.camera_center =
            fixed.world_from_camera_translation.cast<float>();
        observation.pixel = fixed.pixel.cast<float>();
        observation.map_from_camera_rotation =
            fixed.world_from_camera_rotation.cast<float>();
        observation.descriptor = cv::Mat::zeros(1, 32, CV_8U);
        observation.frame_index = static_cast<int>(fixed.keyframe_id);
        observation.timestamp = fixed.timestamp;
        observation.source_id = 7;
        observation.track_id = 4242;
        observation.bridge_generation = 2;
        observation.segment_id = 3;
        observation.has_camera_center = true;
        observation.has_projection_geometry = true;
        observation.geometry_source =
            ORB_SLAM3::VisualObservationGeometrySource::
                TRIANGULATED_MAP_POINT;
        queryObservations.push_back(std::move(observation));
    }
    ORB_SLAM3::VisualFeatureObservationVector refinedObservations;
    ORB_SLAM3::FixedPoseFeatureRefinementReport refinementReport;
    ok &= Check(builder.RefineFeatureObservations(
                    camera, queryObservations, &refinedObservations,
                    &refinementReport, &error),
                "query-track fixed-pose refinement succeeds: " + error);
    bool refinedPositionsCorrect = refinedObservations.size() == 5;
    for (const ORB_SLAM3::VisualFeatureObservation& observation :
         refinedObservations) {
        refinedPositionsCorrect = refinedPositionsCorrect &&
            (observation.position.cast<double>() - expected).norm() < 0.005 &&
            observation.triangulation_observations == 5 &&
            observation.local_position_uncertainty_m > 0.f &&
            observation.position_uncertainty_m >= observation.local_position_uncertainty_m;
    }
    ok &= Check(refinedPositionsCorrect &&
                    refinementReport.input_tracks == 1 &&
                    refinementReport.refined_tracks == 1 &&
                    refinementReport.rejected_tracks == 0 &&
                    refinementReport.rejected_observations == 1,
                "query-track refinement replaces the point and drops the "
                "bad pixel observation");

    ORB_SLAM3::VisualFeatureObservationVector duplicatedQuery = queryObservations;
    duplicatedQuery.insert(duplicatedQuery.end(), queryObservations.begin(),
                           queryObservations.end());
    ORB_SLAM3::VisualFeatureObservationVector deduplicatedRefinement;
    ok &= Check(builder.RefineFeatureObservations(
                    camera, duplicatedQuery, &deduplicatedRefinement,
                    &refinementReport, &error) &&
                    deduplicatedRefinement.size() == refinedObservations.size(),
                "replaying the same images cannot inflate triangulation support");
    for (std::size_t i = 0; i < deduplicatedRefinement.size() &&
                            i < refinedObservations.size(); ++i) {
        ok &= Check(deduplicatedRefinement[i].triangulation_observations == 5 &&
                    std::abs(deduplicatedRefinement[i].local_position_uncertainty_m -
                             refinedObservations[i].local_position_uncertainty_m) < 1e-7f,
                    "duplicate images cannot shrink position uncertainty");
    }
    ORB_SLAM3::VisualFeatureObservationVector repeatedSingleFrame(
        5, queryObservations.front());
    ok &= Check(builder.RefineFeatureObservations(
                    camera, repeatedSingleFrame, &deduplicatedRefinement,
                    &refinementReport, &error) && deduplicatedRefinement.empty(),
                "one image repeated five times cannot reconstruct a landmark");

    // Use asymmetric intrinsics, non-coplanar camera centers, independent
    // camera rotations, and pixel noise so the ray least-squares estimate is
    // not already the reprojection-error optimum. This catches a reversed
    // Gauss-Newton update sign, which the nearly exact geometry above cannot.
    ORB_SLAM3::GroundTruthPinholeCamera optimizationCamera;
    optimizationCamera.fx = 700.0;
    optimizationCamera.fy = 450.0;
    optimizationCamera.cx = 310.0;
    optimizationCamera.cy = 230.0;
    const Eigen::Vector3d optimizationPoint(1.5, 0.8, 4.0);
    const Eigen::Vector3d optimizationCenters[] = {
        Eigen::Vector3d(-1.0, 0.0, 0.0),
        Eigen::Vector3d(-0.5, 0.2, 0.1),
        Eigen::Vector3d(0.0, -0.2, 0.0),
        Eigen::Vector3d(0.5, 0.1, -0.1),
        Eigen::Vector3d(1.0, -0.1, 0.2)};
    const double optimizationYaw[] = {-0.12, -0.06, 0.0, 0.07, 0.14};
    const Eigen::Vector2d optimizationNoise[] = {
        Eigen::Vector2d(4.0, -3.0),
        Eigen::Vector2d(-5.0, 2.0),
        Eigen::Vector2d(3.0, 4.0),
        Eigen::Vector2d(-2.0, -5.0),
        Eigen::Vector2d(5.0, 1.0)};
    ORB_SLAM3::GroundTruthLandmarkInput optimizationInput;
    optimizationInput.map_point_id = 4290;
    for (int index = 0; index < 5; ++index) {
        ORB_SLAM3::GroundTruthFeatureObservation observation;
        observation.world_from_camera_rotation =
            Eigen::AngleAxisd(optimizationYaw[index],
                              Eigen::Vector3d::UnitY())
                .toRotationMatrix();
        observation.world_from_camera_translation =
            optimizationCenters[index];
        observation.pixel = Project(
            optimizationCamera, optimizationPoint,
            observation.world_from_camera_translation,
            observation.world_from_camera_rotation) +
            optimizationNoise[index];
        observation.keyframe_id = static_cast<uint64_t>(300 + index);
        observation.timestamp = 0.1 * index;
        optimizationInput.observations.push_back(observation);
    }
    ORB_SLAM3::GroundTruthMapBuilderConfig optimizationConfig;
    optimizationConfig.maximum_reprojection_error_px = 30.0;
    optimizationConfig.maximum_reprojection_rmse_px = 20.0;
    optimizationConfig.huber_delta_px = 20.0;
    ORB_SLAM3::GroundTruthMapBuilder optimizationBuilder(
        optimizationConfig);
    ORB_SLAM3::GroundTruthLandmarkResult optimizationResult;
    ok &= Check(optimizationBuilder.ReconstructLandmark(
                    optimizationCamera, optimizationInput,
                    &optimizationResult, &error),
                "noisy asymmetric reconstruction call succeeds: " + error);
    ok &= Check(optimizationResult.diagnostics.accepted &&
                    optimizationResult.diagnostics.optimization_iterations > 0,
                "noisy asymmetric landmark is optimized and accepted");
    ok &= Check(
        optimizationResult.diagnostics.final_reprojection_rmse_px + 0.01 <
            optimizationResult.diagnostics.initial_reprojection_rmse_px,
        "point optimization lowers reprojection RMSE");

    ORB_SLAM3::GroundTruthLandmarkInput longTrack;
    longTrack.map_point_id = 4343;
    for (int index = 0; index < 100; ++index) {
        const double offset = static_cast<double>(index) / 99.0 - 0.5;
        const Eigen::Vector3d center(offset, 0.0, 0.0);
        const Eigen::Matrix3d rotation = LookAt(center, expected);
        ORB_SLAM3::GroundTruthFeatureObservation observation;
        observation.world_from_camera_rotation = rotation;
        observation.world_from_camera_translation = center;
        observation.pixel = Project(camera, expected, center, rotation);
        observation.keyframe_id = static_cast<uint64_t>(1000 + index);
        observation.timestamp = 0.1 * index;
        longTrack.observations.push_back(observation);
    }
    ORB_SLAM3::GroundTruthFeatureObservation longTrackOutlier =
        longTrack.observations[50];
    longTrackOutlier.keyframe_id = 2000;
    longTrackOutlier.timestamp = 20.0;
    longTrackOutlier.pixel += Eigen::Vector2d(300.0, 90.0);
    longTrack.observations.push_back(longTrackOutlier);
    ORB_SLAM3::GroundTruthLandmarkResult longTrackResult;
    ok &= Check(builder.ReconstructLandmark(
                    camera, longTrack, &longTrackResult, &error),
                "long-track reconstruction call succeeds: " + error);
    ok &= Check(longTrackResult.diagnostics.accepted &&
                    longTrackResult.diagnostics.inlier_observations == 100 &&
                    longTrackResult.diagnostics.outlier_observations == 1 &&
                    (longTrackResult.position - expected).norm() < 1e-6,
                "bounded pair hypotheses retain good pairs in a long track");

    ORB_SLAM3::GroundTruthLandmarkInput lowParallax =
        MakeLandmark(5151, expected, camera, 1e-4);
    ORB_SLAM3::GroundTruthLandmarkResult lowParallaxResult;
    ok &= Check(builder.ReconstructLandmark(
                    camera, lowParallax, &lowParallaxResult, &error),
                "low-parallax reconstruction call succeeds");
    ok &= Check(!lowParallaxResult.diagnostics.accepted &&
                    lowParallaxResult.diagnostics.rejection ==
                        ORB_SLAM3::GroundTruthLandmarkRejection::
                            INSUFFICIENT_PARALLAX,
                "near-coincident views are rejected by parallax");

    ORB_SLAM3::GroundTruthLandmarkInput tooShort = robustInput;
    tooShort.map_point_id = 6161;
    tooShort.observations.resize(2);
    ORB_SLAM3::GroundTruthLandmarkResult tooShortResult;
    ok &= Check(builder.ReconstructLandmark(
                    camera, tooShort, &tooShortResult, &error),
                "short-track reconstruction call succeeds");
    ok &= Check(!tooShortResult.diagnostics.accepted &&
                    tooShortResult.diagnostics.rejection ==
                        ORB_SLAM3::GroundTruthLandmarkRejection::
                            INSUFFICIENT_OBSERVATIONS,
                "tracks with too few frames are rejected");

    const Eigen::Vector3d farPoint(0.0, 0.0, 100.0);
    ORB_SLAM3::GroundTruthLandmarkInput farInput =
        MakeLandmark(7171, farPoint, camera, 5.0);
    ORB_SLAM3::GroundTruthLandmarkResult farResult;
    ok &= Check(builder.ReconstructLandmark(
                    camera, farInput, &farResult, &error),
                "far-point reconstruction call succeeds");
    ok &= Check(!farResult.diagnostics.accepted &&
                    farResult.diagnostics.rejection ==
                        ORB_SLAM3::GroundTruthLandmarkRejection::
                            DEPTH_OUT_OF_RANGE,
                "points beyond the configured metric depth are rejected");

    ORB_SLAM3::GroundTruthMapBuilderConfig illConditionedConfig;
    illConditionedConfig.maximum_linear_condition_number = 10.0;
    ORB_SLAM3::GroundTruthMapBuilder illConditionedBuilder(
        illConditionedConfig);
    ORB_SLAM3::GroundTruthLandmarkResult illConditionedResult;
    ok &= Check(illConditionedBuilder.ReconstructLandmark(
                    camera, robustInput, &illConditionedResult, &error),
                "ill-conditioned reconstruction call succeeds");
    ok &= Check(!illConditionedResult.diagnostics.accepted &&
                    illConditionedResult.diagnostics.rejection ==
                        ORB_SLAM3::GroundTruthLandmarkRejection::
                            ILL_CONDITIONED_GEOMETRY,
                "failed triangulation hypotheses are reported as "
                "ill-conditioned geometry");

    ORB_SLAM3::GroundTruthLandmarkInput invalidObservation = robustInput;
    invalidObservation.map_point_id = 8181;
    invalidObservation.observations[0].pixel.x() =
        std::numeric_limits<double>::quiet_NaN();
    ORB_SLAM3::GroundTruthLandmarkResult invalidResult;
    ok &= Check(builder.ReconstructLandmark(
                    camera, invalidObservation, &invalidResult, &error),
                "one invalid observation does not abort its track");
    ok &= Check(invalidResult.diagnostics.accepted &&
                    invalidResult.diagnostics.invalid_observations == 1,
                "invalid observations are excluded and diagnosed");

    ORB_SLAM3::GroundTruthLandmarkInputVector batch;
    batch.push_back(robustInput);
    batch.push_back(lowParallax);
    batch.push_back(tooShort);
    batch.push_back(farInput);
    ORB_SLAM3::GroundTruthMapBuildResult buildResult;
    ok &= Check(builder.Build(camera, batch, &buildResult, &error),
                "batch map build succeeds: " + error);
    ok &= Check(buildResult.positions.size() == 1 &&
                    buildResult.map_point_ids.size() == 1 &&
                    buildResult.map_point_ids[0] == 4242 &&
                    buildResult.accepted_input_indices[0] == 0,
                "accepted batch outputs preserve MapPoint identity and order");
    ok &= Check(buildResult.landmark_results.size() == 4 &&
                    buildResult.report.accepted_landmarks == 1 &&
                    buildResult.report.rejected_landmarks == 3 &&
                    buildResult.report.rejected_insufficient_parallax == 1 &&
                    buildResult.report.rejected_insufficient_observations == 1 &&
                    buildResult.report.rejected_depth_out_of_range == 1,
                "batch report accounts for each rejection reason");

    ORB_SLAM3::GroundTruthPinholeCamera invalidCamera = camera;
    invalidCamera.fx = 0.0;
    ok &= Check(!builder.Build(invalidCamera, batch, &buildResult, &error) &&
                    !error.empty(),
                "invalid camera intrinsics fail the build call");

    if (!ok) return 1;
    std::cout << "ground_truth_map_builder_test passed" << std::endl;
    return 0;
}
