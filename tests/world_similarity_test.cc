#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"
#include "Optimizer.h"
#include "System.h"
#include "G2oTypes.h"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <string>

namespace {

bool Check(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

bool Near(const Eigen::Vector3f& actual,
          const Eigen::Vector3f& expected,
          float tolerance = 1e-5f) {
    return actual.allFinite() && expected.allFinite() &&
           (actual - expected).norm() <= tolerance;
}

bool NearRotation(const Eigen::Matrix3f& actual,
                  const Eigen::Matrix3f& expected,
                  float tolerance = 1e-5f) {
    return actual.allFinite() && expected.allFinite() &&
           (actual - expected).norm() <= tolerance;
}

Eigen::Vector3f CameraCoordinates(const Sophus::SE3f& camera_from_world,
                                  const Eigen::Vector3f& world_point) {
    return camera_from_world * world_point;
}

Eigen::Matrix<double,6,1> PriorResidual(const Sophus::SE3f& prior,
                                      const Sophus::SE3f& estimate) {
    const Eigen::Matrix<double,6,1> tangent =
        (prior.cast<double>().inverse() * estimate.cast<double>()).log();
    Eigen::Matrix<double,6,1> residual;
    residual << tangent.tail<3>(), tangent.head<3>();
    return residual;
}

}  // namespace

int main() {
    bool ok = true;

    // Inertial tracking uses a fixed world gravity direction.  A bridge may
    // therefore contain yaw, and only a small tilt for numerical noise.
    const Sophus::SE3f yawOnly(
        Eigen::AngleAxisf(0.8f, Eigen::Vector3f::UnitZ()).toRotationMatrix(),
        Eigen::Vector3f::Zero());
    const Sophus::SE3f smallTilt(
        (Eigen::AngleAxisf(0.04f, Eigen::Vector3f::UnitX()) *
         Eigen::AngleAxisf(-0.8f, Eigen::Vector3f::UnitZ())).toRotationMatrix(),
        Eigen::Vector3f::Zero());
    const Sophus::SE3f excessiveTilt(
        (Eigen::AngleAxisf(0.12f, Eigen::Vector3f::UnitX()) *
         Eigen::AngleAxisf(-0.8f, Eigen::Vector3f::UnitZ())).toRotationMatrix(),
        Eigen::Vector3f::Zero());
    const Sophus::SE3f upsideDown(
        Eigen::AngleAxisf(3.14159265358979323846f,
                          Eigen::Vector3f::UnitX()).toRotationMatrix(),
        Eigen::Vector3f::Zero());
    ok &= Check(ORB_SLAM3::System::IsGravityCompatibleMapTransform(yawOnly),
                "Yaw-only bridge preserves gravity");
    ok &= Check(ORB_SLAM3::System::IsGravityCompatibleMapTransform(smallTilt),
                "Small bridge tilt is tolerated");
    ok &= Check(!ORB_SLAM3::System::IsGravityCompatibleMapTransform(excessiveTilt),
                "Excessive bridge tilt is rejected");
    ok &= Check(!ORB_SLAM3::System::IsGravityCompatibleMapTransform(upsideDown),
                "Gravity inversion is rejected");

    const Eigen::Matrix3f old_world_from_camera_rotation =
        (Eigen::AngleAxisf(0.31f, Eigen::Vector3f::UnitZ()) *
         Eigen::AngleAxisf(-0.18f, Eigen::Vector3f::UnitY()))
            .toRotationMatrix();
    const Eigen::Vector3f old_camera_center(1.2f, -0.7f, 2.4f);
    const Sophus::SE3f old_world_from_camera(
        old_world_from_camera_rotation, old_camera_center);

    const Eigen::Matrix3f new_world_from_old_world_rotation =
        Eigen::AngleAxisf(-0.47f, Eigen::Vector3f::UnitZ())
            .toRotationMatrix();
    const Eigen::Vector3f new_world_from_old_world_translation(
        -3.0f, 1.1f, 0.6f);
    const float scale = 1.7f;
    const Eigen::Vector3f old_velocity(0.8f, -0.2f, 0.1f);
    const Eigen::Vector3f old_world_point(2.0f, 0.5f, 5.1f);

    ORB_SLAM3::Frame frame;
    frame.SetPose(old_world_from_camera.inverse());
    frame.SetVelocity(old_velocity);
    const Eigen::Vector3f camera_point_before =
        CameraCoordinates(frame.GetPose(), old_world_point);

    frame.ApplyWorldSimilarity(new_world_from_old_world_rotation,
                               new_world_from_old_world_translation,
                               scale);

    const Eigen::Vector3f expected_camera_center =
        scale * new_world_from_old_world_rotation * old_camera_center +
        new_world_from_old_world_translation;
    const Eigen::Matrix3f expected_world_from_camera_rotation =
        new_world_from_old_world_rotation *
        old_world_from_camera_rotation;
    const Eigen::Vector3f expected_velocity =
        scale * new_world_from_old_world_rotation * old_velocity;
    const Eigen::Vector3f new_world_point =
        scale * new_world_from_old_world_rotation * old_world_point +
        new_world_from_old_world_translation;

    ok &= Check(Near(frame.GetCameraCenter(), expected_camera_center),
                "Frame camera centre follows the world similarity");
    ok &= Check(NearRotation(frame.GetRwc(),
                             expected_world_from_camera_rotation),
                "Frame camera orientation follows the world rotation");
    ok &= Check(Near(frame.GetVelocity(), expected_velocity),
                "Frame world velocity is rotated and scaled");
    ok &= Check(Near(CameraCoordinates(frame.GetPose(), new_world_point),
                     scale * camera_point_before),
                "Frame and world point keep the same projection ray");

    const Sophus::SE3f transformed_pose = frame.GetPose();
    const Eigen::Vector3f transformed_velocity = frame.GetVelocity();
    frame.ApplyWorldSimilarity(Eigen::Matrix3f::Identity(),
                               Eigen::Vector3f::Zero(), -1.0f);
    ok &= Check(Near(frame.GetPose().translation(),
                     transformed_pose.translation()) &&
                    NearRotation(frame.GetPose().rotationMatrix(),
                                 transformed_pose.rotationMatrix()) &&
                    Near(frame.GetVelocity(), transformed_velocity),
                "Frame rejects a non-positive scale without mutation");

    // Exercise the Atlas-level primitive used by System. A default KeyFrame
    // is sufficient here because pose and velocity are set explicitly, while
    // the MapPoint has no observations so UpdateNormalAndDepth is a no-op.
    ORB_SLAM3::Map map;
    ORB_SLAM3::KeyFrame keyframe;
    ORB_SLAM3::MapPoint map_point;
    keyframe.SetPose(old_world_from_camera.inverse());
    keyframe.SetVelocity(old_velocity);
    map_point.SetWorldPos(old_world_point);
    const Eigen::Vector3f old_normal =
        Eigen::Vector3f(0.2f, -0.4f, 0.7f).normalized();
    map_point.SetNormalVector(old_normal);
    const uint64_t revision_before = map.GetCoordinateRevisionEpoch();

    // A visual-localization observation stored on a keyframe must follow the
    // same world-coordinate change as the keyframe itself.  Otherwise a
    // later local BA would pull the pose toward the obsolete pre-installation
    // world.
    ORB_SLAM3::GlobalPosePrior keyframe_prior;
    keyframe_prior.Tcw = old_world_from_camera.inverse();
    keyframe_prior.map_id = map.GetId();
    keyframe_prior.coordinate_revision = revision_before;
    keyframe_prior.information.setIdentity();
    ORB_SLAM3::GlobalMapObservation fixed_observation;
    fixed_observation.world_point = old_world_point;
    fixed_observation.pixel = Eigen::Vector2f(320.0f, 240.0f);
    keyframe_prior.observations.push_back(fixed_observation);
    keyframe.SetGlobalPosePrior(keyframe_prior);
    ok &= Check(keyframe.HasGlobalPosePrior(),
                "KeyFrame accepts a finite global pose prior");

    map.AddKeyFrame(&keyframe);
    map.AddMapPoint(&map_point);

    const Sophus::SE3f new_world_from_old_world(
        new_world_from_old_world_rotation,
        new_world_from_old_world_translation);
    map.ApplyScaledRotation(new_world_from_old_world, scale, true);

    ORB_SLAM3::GlobalPosePrior transformed_prior;
    ok &= Check(keyframe.GetGlobalPosePrior(&transformed_prior),
                "KeyFrame keeps its prior after a map transform");
    ok &= Check(transformed_prior.coordinate_revision ==
                    map.GetCoordinateRevisionEpoch(),
                "KeyFrame prior revision follows the map revision");
    ok &= Check(Near(transformed_prior.Tcw.inverse().translation(),
                     expected_camera_center),
                "KeyFrame prior camera centre follows the map transform");
    ok &= Check(NearRotation(transformed_prior.Tcw.inverse().rotationMatrix(),
                             expected_world_from_camera_rotation),
                "KeyFrame prior orientation follows the map transform");
    ok &= Check(transformed_prior.observations.size() == 1 &&
                    Near(transformed_prior.observations.front().world_point,
                         new_world_point),
                "Fixed-map observation follows the exact world similarity");

    ok &= Check(Near(keyframe.GetCameraCenter(), expected_camera_center),
                "Map transform updates KeyFrame camera centre");
    ok &= Check(NearRotation(keyframe.GetPoseInverse().rotationMatrix(),
                             expected_world_from_camera_rotation),
                "Map transform updates KeyFrame orientation");
    ok &= Check(Near(keyframe.GetVelocity(), expected_velocity),
                "Map transform rotates and scales KeyFrame velocity");
    ok &= Check(Near(map_point.GetWorldPos(), new_world_point),
                "Map transform updates MapPoint position");
    ok &= Check(Near(map_point.GetNormal(), old_normal),
                "Unobserved MapPoint normal is not corrupted");
    ok &= Check(map.GetCoordinateRevisionEpoch() == revision_before + 1,
                "Map transform publishes one coordinate revision");
    ok &= Check(Near(CameraCoordinates(keyframe.GetPose(),
                                      map_point.GetWorldPos()),
                     scale * camera_point_before),
                "KeyFrame and MapPoint keep the same projection ray");

    // A coordinate change must preserve the likelihood, not only its centre.
    // Nonzero rotation residuals expose the world-origin cross terms.
    ORB_SLAM3::GlobalPosePrior measured = keyframe_prior;
    measured.information.diagonal() << 8.0, 11.0, 14.0, 3.0, 5.0, 7.0;
    measured.information(1,4) = measured.information(4,1) = 0.4;
    ORB_SLAM3::GlobalPosePrior perturbed = measured;
    Eigen::Matrix<float,6,1> perturbation;
    perturbation << 0.11f, -0.06f, 0.08f, 0.03f, 0.07f, -0.02f;
    perturbed.Tcw = measured.Tcw * Sophus::SE3f::exp(perturbation);
    const auto residualBefore = PriorResidual(measured.Tcw, perturbed.Tcw);
    const double costBefore = residualBefore.dot(
        measured.information * residualBefore);
    ok &= Check(measured.ApplyWorldSimilarity(new_world_from_old_world, scale) &&
                perturbed.ApplyWorldSimilarity(new_world_from_old_world, scale),
                "Measurement and trial pose can change world coordinates");
    const auto residualAfter = PriorResidual(measured.Tcw, perturbed.Tcw);
    const double costAfter = residualAfter.dot(measured.information * residualAfter);
    ok &= Check(std::abs(costBefore-costAfter) < 1e-5,
                "World similarity preserves the full prior Mahalanobis cost");
    const Eigen::Matrix3f inverseRotation =
        new_world_from_old_world_rotation.transpose();
    const Sophus::SE3f inverseSimilarity(
        inverseRotation,
        -inverseRotation * new_world_from_old_world_translation / scale);
    ok &= Check(measured.ApplyWorldSimilarity(inverseSimilarity, 1.0f/scale) &&
                Near(measured.Tcw.translation(), keyframe_prior.Tcw.translation()),
                "Inverse similarity returns the camera measurement");

    const ORB_SLAM3::GlobalPosePrior unchanged_prior = keyframe.GetGlobalPosePrior();
    ORB_SLAM3::GlobalPosePrior queued = unchanged_prior;
    queued.map_instance = &map;
    const uint64_t queued_revision = queued.coordinate_revision;
    for(int revision = 0; revision < 3; ++revision)
        map.InformCoordinateRevision();
    ok &= Check(map.RebindQueuedGlobalPosePrior(&queued) &&
                    map.GetCoordinateRevisionEpoch() == queued_revision + 3 &&
                    queued.coordinate_revision == map.GetCoordinateRevisionEpoch(),
                "Queued prior follows three backend-only revisions in the same Map");
    ORB_SLAM3::Map other_map;
    other_map.ChangeId(map.GetId());
    while(other_map.GetCoordinateRevisionEpoch() <
          map.GetCoordinateRevisionEpoch())
        other_map.InformCoordinateRevision();
    ORB_SLAM3::GlobalPosePrior foreign_instance = queued;
    foreign_instance.map_instance = &other_map;
    ok &= Check(other_map.GetId() == map.GetId() &&
                    other_map.GetCoordinateRevisionEpoch() ==
                        map.GetCoordinateRevisionEpoch() &&
                    !map.RebindQueuedGlobalPosePrior(&foreign_instance),
                "Colliding map ID and revision cannot bypass Map instance binding");
    ORB_SLAM3::GlobalPosePrior revised_prior = keyframe.GetGlobalPosePrior();
    ok &= Check(revised_prior.coordinate_revision == map.GetCoordinateRevisionEpoch() &&
                revised_prior.Tcw.matrix() == unchanged_prior.Tcw.matrix() &&
                revised_prior.information == unchanged_prior.information,
                "Backend revision keeps the original measurement and weight");
    keyframe.SetGlobalPosePrior(unchanged_prior); // Deliberately stale.
    map.InformCoordinateRevision();
    ORB_SLAM3::GlobalPosePrior before_transform = queued;
    ok &= Check(map.RebindQueuedGlobalPosePrior(&before_transform) &&
                    before_transform.coordinate_revision ==
                        map.GetCoordinateRevisionEpoch(),
                "Prior is current immediately before a world transform");
    map.ApplyScaledRotation(Sophus::SE3f(), 1.0f, false);
    ok &= Check(!map.RebindQueuedGlobalPosePrior(&before_transform),
                "Immediately preceding prior cannot cross a world transform");
    ORB_SLAM3::GlobalPosePrior after_transform = before_transform;
    after_transform.coordinate_revision = map.GetCoordinateRevisionEpoch();
    ok &= Check(map.RebindQueuedGlobalPosePrior(&after_transform),
                "Fresh prior is accepted after world transform");
    ok &= Check(keyframe.GetGlobalPosePrior().coordinate_revision ==
                    unchanged_prior.coordinate_revision,
                "Neither backend revision nor world transform revives stale priors");
    revised_prior.map_id = map.GetId()+1;
    revised_prior.coordinate_revision = map.GetCoordinateRevisionEpoch();
    keyframe.SetGlobalPosePrior(revised_prior);
    map.InformCoordinateRevision();
    ok &= Check(keyframe.GetGlobalPosePrior().coordinate_revision ==
                    revised_prior.coordinate_revision,
                "Backend revision does not adopt observations from another map");

    ORB_SLAM3::Map cleared_map;
    ORB_SLAM3::KeyFrame anchored_keyframe;
    ORB_SLAM3::MapPoint anchored_point;
    anchored_keyframe.SetPose(old_world_from_camera.inverse());
    anchored_keyframe.SetVelocity(old_velocity);
    anchored_point.SetWorldPos(old_world_point);
    cleared_map.AddKeyFrame(&anchored_keyframe);
    cleared_map.AddMapPoint(&anchored_point);
    ok &= Check(!cleared_map.IsExternalWorldInstalled(),
                "Fresh Map has no external world installed");
    cleared_map.MarkExternalWorldInstalled();
    ok &= Check(cleared_map.IsExternalWorldInstalled(),
                "Map records installation of an external world");
    const Sophus::SE3f anchored_pose = anchored_keyframe.GetPose();
    const Eigen::Vector3f anchored_velocity = anchored_keyframe.GetVelocity();
    const Eigen::Vector3f anchored_position = anchored_point.GetWorldPos();
    const uint64_t anchored_revision =
        cleared_map.GetCoordinateRevisionEpoch();
    ok &= Check(!cleared_map.TryApplyInertialScaleRefinement(
                    new_world_from_old_world, scale, true) &&
                    Near(anchored_keyframe.GetPose().translation(),
                         anchored_pose.translation()) &&
                    NearRotation(anchored_keyframe.GetPose().rotationMatrix(),
                                 anchored_pose.rotationMatrix()) &&
                    Near(anchored_keyframe.GetVelocity(), anchored_velocity) &&
                    Near(anchored_point.GetWorldPos(), anchored_position) &&
                    cleared_map.GetCoordinateRevisionEpoch() ==
                        anchored_revision,
                "Installed external world rejects inertial scale refinement "
                "without changing the map");
    ORB_SLAM3::GlobalPosePrior before_clear;
    before_clear.map_id = cleared_map.GetId();
    before_clear.coordinate_revision =
        cleared_map.GetCoordinateRevisionEpoch();
    before_clear.map_instance = &cleared_map;
    cleared_map.InformCoordinateRevision();
    ok &= Check(cleared_map.IsExternalWorldInstalled() &&
                    !cleared_map.TryApplyInertialScaleRefinement(
                        new_world_from_old_world, scale, true) &&
                    cleared_map.RebindQueuedGlobalPosePrior(&before_clear),
                "Ordinary backend revision preserves the external world "
                "and rebinds its prior");
    cleared_map.clear();
    ok &= Check(!cleared_map.IsExternalWorldInstalled(),
                "Map clear removes the external-world installation state");
    ok &= Check(!cleared_map.RebindQueuedGlobalPosePrior(&before_clear),
                "Prior from immediately before map clear is rejected");
    ORB_SLAM3::GlobalPosePrior after_clear = before_clear;
    after_clear.coordinate_revision =
        cleared_map.GetCoordinateRevisionEpoch();
    ok &= Check(cleared_map.RebindQueuedGlobalPosePrior(&after_clear),
                "Fresh prior is accepted after map clear");
    const uint64_t revision_after_clear =
        cleared_map.GetCoordinateRevisionEpoch();
    ok &= Check(cleared_map.TryApplyInertialScaleRefinement(
                    Sophus::SE3f(), 1.1f, true) &&
                    cleared_map.GetCoordinateRevisionEpoch() ==
                        revision_after_clear + 1,
                "Map clear restores ordinary inertial scale refinement");

    // A rigid world change preserves marginalized inertial cost including
    // pose/velocity cross terms and the nonzero linear term.
    ORB_SLAM3::Frame inertial_frame;
    inertial_frame.SetPose(old_world_from_camera.inverse());
    inertial_frame.SetVelocity(old_velocity);
    ORB_SLAM3::Matrix15d H = ORB_SLAM3::Matrix15d::Identity();
    H(0,6) = H(6,0) = 0.2;
    H(4,7) = H(7,4) = -0.3;
    ORB_SLAM3::Vector15d gradient = ORB_SLAM3::Vector15d::LinSpaced(15, -0.2, 0.3);
    inertial_frame.mpcpi = new ORB_SLAM3::ConstraintPoseImu(
        old_world_from_camera_rotation.cast<double>(), old_camera_center.cast<double>(),
        old_velocity.cast<double>(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        H, gradient);
    const auto initial_constraint = *inertial_frame.mpcpi;
    const ORB_SLAM3::Vector15d delta =
        ORB_SLAM3::Vector15d::LinSpaced(15, 0.03, 0.2);
    const double inertialCostBefore = delta.dot(initial_constraint.H * delta) +
        2.0 * initial_constraint.gradient.dot(delta);
    inertial_frame.ApplyWorldSimilarity(new_world_from_old_world_rotation,
                                        new_world_from_old_world_translation, 1.0f);
    ORB_SLAM3::Vector15d newDelta = delta;
    newDelta.segment<3>(6) =
        new_world_from_old_world_rotation.cast<double>() * delta.segment<3>(6);
    const double inertialCostAfter = newDelta.dot(inertial_frame.mpcpi->H * newDelta) +
        2.0 * inertial_frame.mpcpi->gradient.dot(newDelta);
    ok &= Check(std::abs(inertialCostBefore-inertialCostAfter) < 1e-6 &&
                (inertial_frame.mpcpi->twb -
                 (new_world_from_old_world_rotation.cast<double>() *
                  initial_constraint.twb +
                  new_world_from_old_world_translation.cast<double>())).norm() < 1e-9,
                "Rigid world change preserves marginalized IMU states, H and gradient");
    inertial_frame.ApplyWorldSimilarity(Eigen::Matrix3f::Identity(),
                                        Eigen::Vector3f::Zero(), 1.2f);
    ok &= Check(inertial_frame.mpcpi == nullptr,
                "Scale correction drops old metric inertial linearization for rebuilding");

    // The per-frame acknowledgement must describe an edge that was actually
    // accepted by g2o, rather than merely a non-null prior pointer.  A frame
    // with no feature observations isolates the unary prior edge for this
    // check.
    ORB_SLAM3::Frame prior_frame;
    prior_frame.N = 0;
    prior_frame.Nleft = -1;
    prior_frame.SetPose(Sophus::SE3f());
    ORB_SLAM3::GlobalPosePrior valid_prior;
    ok &= Check(valid_prior.maximum_tracking_translation_delta_m < 0.0 &&
                    valid_prior.maximum_tracking_rotation_delta_rad < 0.0,
                "global prior keeps tracking consistency overrides optional");
    valid_prior.Tcw = Sophus::SE3f(
        Eigen::Matrix3f::Identity(), Eigen::Vector3f(0.4f, -0.2f, 0.1f));
    valid_prior.information.setIdentity();
    double prior_translation_delta = 0.0;
    double prior_rotation_delta = 0.0;
    ok &= Check(ORB_SLAM3::GlobalPosePriorWithinPoseDelta(
                    valid_prior, Sophus::SE3f(), 1.0, 1.0,
                    &prior_translation_delta, &prior_rotation_delta) &&
                    std::abs(prior_translation_delta -
                             valid_prior.Tcw.inverse().translation().norm()) <
                        1e-6 &&
                    prior_rotation_delta < 1e-6,
                "Global prior accepts a bounded camera-centre correction");
    ok &= Check(!ORB_SLAM3::GlobalPosePriorWithinPoseDelta(
                    valid_prior, Sophus::SE3f(), 0.1, 1.0),
                "Global prior rejects an excessive translation correction");
    bool prior_edge_added = false;
    ORB_SLAM3::Optimizer::PoseOptimization(
        &prior_frame, &valid_prior, &prior_edge_added);
    ok &= Check(prior_edge_added,
                "Pose optimizer acknowledges an inserted global prior edge");

    ORB_SLAM3::Frame invalid_prior_frame;
    invalid_prior_frame.N = 0;
    invalid_prior_frame.Nleft = -1;
    invalid_prior_frame.SetPose(Sophus::SE3f());
    ORB_SLAM3::GlobalPosePrior indefinite_prior = valid_prior;
    indefinite_prior.information.setIdentity();
    indefinite_prior.information(0, 1) = 2.0;
    indefinite_prior.information(1, 0) = 2.0;
    prior_edge_added = true;
    ORB_SLAM3::Optimizer::PoseOptimization(
        &invalid_prior_frame, &indefinite_prior, &prior_edge_added);
    ok &= Check(!prior_edge_added,
                "Pose optimizer rejects an indefinite global prior edge");

    const ORB_SLAM3::TrackingFrameSnapshot empty_snapshot;
    ok &= Check(!empty_snapshot.global_pose_prior_consumed &&
                    !empty_snapshot.global_pose_prior_accepted &&
                    !empty_snapshot.global_pose_prior_optimized &&
                    !empty_snapshot.global_pose_prior_applied &&
                    !empty_snapshot.global_pose_prior_delta_tested &&
                    !empty_snapshot.global_pose_prior_delta_within_limit &&
                    empty_snapshot.global_pose_prior_frame_id == -1,
                "Tracking snapshot starts with no global prior acknowledgement");

    return ok ? 0 : 1;
}
