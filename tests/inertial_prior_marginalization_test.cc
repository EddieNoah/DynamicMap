#include "G2oTypes.h"
#include "Optimizer.h"
#include "Map.h"
#include "MapPoint.h"
#include <algorithm>
#include <cstdlib>
#include <memory>
#include "Tracking.h"
#include "CameraModels/Pinhole.h"
#include "RelativeMapConstraint.h"

#include <cmath>
#include <iostream>

using namespace ORB_SLAM3;

namespace {
bool Check(bool condition, const char* message)
{
    if(!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

void PrepareFrame(Frame& frame, const IMU::Calib& calibration)
{
    frame.N = 0;
    frame.Nleft = -1;
    frame.mbf = 0;
    frame.mpCamera = nullptr;
    frame.mpCamera2 = nullptr;
    frame.mImuCalib = calibration;
    frame.SetImuPoseVelocity(Eigen::Matrix3f::Identity(),
                            Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero());
}

void PrepareKeyFrame(KeyFrame& keyframe, const IMU::Calib& calibration)
{
    keyframe.mnId = 0;
    keyframe.bImu = false;
    keyframe.mpCamera = nullptr;
    keyframe.mpCamera2 = nullptr;
    keyframe.mImuCalib = calibration;
    keyframe.SetPose(calibration.mTcb);
    keyframe.SetVelocity(Eigen::Vector3f::Zero());
    keyframe.SetNewBias(IMU::Bias());
}

void PrepareVisualFrame(Frame& frame, GeometricCamera* camera,
                        const IMU::Calib& calibration,
                        const Sophus::SE3f& initialPose,
                        const Eigen::Vector3f& velocity)
{
    frame.N = 0;
    frame.Nleft = -1;
    frame.mbf = 0.0f;
    frame.mpCamera = camera;
    frame.mpCamera2 = nullptr;
    frame.mImuCalib = calibration;
    frame.SetImuPoseVelocity(Eigen::Matrix3f::Identity(),
                             Eigen::Vector3f::Zero(), velocity);
    frame.SetPose(initialPose);
}

GlobalMapObservationVector MakeObservations(
    Pinhole& camera, const Sophus::SE3f& trueTcw,
    const std::vector<Eigen::Vector3f>& points)
{
    GlobalMapObservationVector observations;
    observations.reserve(points.size());
    for(const Eigen::Vector3f& point : points)
    {
        const Eigen::Vector3f cameraPoint = trueTcw * point;
        const Eigen::Vector3d cameraPointD = cameraPoint.cast<double>();
        const Eigen::Vector2d pixel = camera.project(cameraPointD);
        GlobalMapObservation observation;
        observation.world_point = point;
        observation.pixel = pixel.cast<float>();
        observation.information_weight = 1.0f;
        observation.camera_index = 0;
        observation.octave = 0;
        observation.query_feature_index = 1000 + observations.size();
        observations.push_back(observation);
    }
    return observations;
}

// Independent central differences through the real body-pose update, using
// a larger step than g2o's default, check the information carried into mpcpi.
Eigen::Matrix<double,6,6> PosePriorHessian(Frame& frame,
                                         const GlobalPosePrior& prior)
{
    const ImuCamPose original(&frame);
    Eigen::Matrix<double,6,6> J;
    const g2o::SE3Quat measurement(
        prior.Tcw.unit_quaternion().cast<double>(),
        prior.Tcw.translation().cast<double>());
    for(int i=0; i<6; ++i)
    {
        double delta[6] = {};
        delta[i] = 1e-6;
        ImuCamPose plus = original;
        plus.Update(delta);
        delta[i] = -1e-6;
        ImuCamPose minus = original;
        minus.Update(delta);
        J.col(i) = ((measurement.inverse() *
                     g2o::SE3Quat(plus.Rcw[0], plus.tcw[0])).log() -
                    (measurement.inverse() *
                     g2o::SE3Quat(minus.Rcw[0], minus.tcw[0])).log()) / 2e-6;
    }
    return J.transpose() * prior.information * J;
}

Matrix15d OptimizeStationaryFrame(const IMU::Calib& calibration,
                                 const GlobalPosePrior* prior,
                                 bool previousFrame, bool missingPrior = false,
                                 double* robustHessianError = nullptr,
                                 GeometricCamera* camera = nullptr,
                                 GlobalMapOptimizationStats* stats = nullptr,
                                 bool longerKeyframeHistory = false)
{
    KeyFrame keyframe;
    PrepareKeyFrame(keyframe, calibration);
    keyframe.mpCamera = camera;
    IMU::Preintegrated integration(IMU::Bias(), calibration);
    for(int i=0; i<10; ++i)
        integration.IntegrateNewMeasurement(
            Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE),
            Eigen::Vector3f::Zero(), 0.01f);
    IMU::Preintegrated keyframeIntegration(&integration);
    if(longerKeyframeHistory)
        for(int i=0; i<40; ++i)
            keyframeIntegration.IntegrateNewMeasurement(
                Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE),
                Eigen::Vector3f::Zero(), 0.01f);
    Frame frame;
    PrepareFrame(frame, calibration);
    frame.mpCamera = camera;
    frame.mpLastKeyFrame = &keyframe;
    frame.mpImuPreintegrated = &keyframeIntegration;
    frame.mpImuPreintegratedFrame = &integration;
    Frame previous;
    PrepareFrame(previous, calibration);
    previous.mpCamera = camera;
    frame.mpPrevFrame = &previous;
    if(previousFrame && !missingPrior)
        previous.mpcpi = new ConstraintPoseImu(
            Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
            Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
            Eigen::Vector3d::Zero(), Matrix15d::Identity() * 100.0);
    bool added = false;
    if(previousFrame)
        Optimizer::PoseInertialOptimizationLastFrame(&frame, false, prior, &added);
    else
        Optimizer::PoseInertialOptimizationLastKeyFrame(&frame, false, prior, &added);
    if(added != (prior != nullptr) || !frame.mpcpi)
        return Matrix15d::Constant(std::numeric_limits<double>::quiet_NaN());
    if(stats)
        *stats = frame.global_map_optimization;
    const Matrix15d H = frame.mpcpi->H;
    if(robustHessianError && prior && !previousFrame)
    {
        VertexPose oldPose(&keyframe), pose(&frame);
        VertexVelocity oldVelocity(&keyframe), velocity(&frame);
        VertexGyroBias oldGyro(&keyframe);
        VertexAccBias oldAcceleration(&keyframe);
        EdgeInertial inertial(&integration);
        inertial.setVertex(0, &oldPose);
        inertial.setVertex(1, &oldVelocity);
        inertial.setVertex(2, &oldGyro);
        inertial.setVertex(3, &oldAcceleration);
        inertial.setVertex(4, &pose);
        inertial.setVertex(5, &velocity);
        g2o::JacobianWorkspace workspace;
        workspace.updateSize(&inertial);
        workspace.allocate();
        static_cast<g2o::OptimizableGraph::Edge*>(&inertial)->linearizeOplus(workspace);
        Matrix15d reconstructed = Matrix15d::Zero();
        reconstructed.topLeftCorner<9,9>() = inertial.GetHessian2();
        reconstructed.block<3,3>(9,9) = integration.C.block<3,3>(9,9).cast<double>().inverse();
        reconstructed.block<3,3>(12,12) = integration.C.block<3,3>(12,12).cast<double>().inverse();
        const g2o::SE3Quat measurement(prior->Tcw.unit_quaternion().cast<double>(),
                                      prior->Tcw.translation().cast<double>());
        const Vector6d residual = (measurement.inverse() *
            g2o::SE3Quat(pose.estimate().Rcw[0], pose.estimate().tcw[0])).log();
        const double squaredError = residual.dot(prior->information * residual);
        const double weight = std::min(1.0, std::sqrt(12.592 / squaredError));
        const Eigen::Matrix<double,6,6> expectedPrior = weight * PosePriorHessian(frame, *prior);
        reconstructed.topLeftCorner<6,6>() += expectedPrior;
        *robustHessianError = (H - reconstructed).norm() / expectedPrior.norm();
    }
    delete frame.mpcpi;
    return H;
}

Matrix15d OptimizeStationaryFrameWithRelativeConstraint(
    const IMU::Calib& calibration,
    const RelativeMapConstraint& relativeConstraint,
    bool* relativeEdgeAdded,
    Sophus::SE3f* optimizedImuPose = nullptr,
    Eigen::Vector3f* optimizedVelocity = nullptr,
    bool* nextFrameConsumedPrior = nullptr)
{
    KeyFrame keyframe;
    PrepareKeyFrame(keyframe, calibration);
    IMU::Preintegrated integration(IMU::Bias(), calibration);
    for(int i=0; i<10; ++i)
        integration.IntegrateNewMeasurement(
            Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE),
            Eigen::Vector3f::Zero(), 0.01f);

    Frame frame;
    PrepareFrame(frame, calibration);
    frame.mpLastKeyFrame = &keyframe;
    frame.mpImuPreintegrated = &integration;
    frame.mpImuPreintegratedFrame = &integration;
    bool edgeAdded = false;
    Optimizer::PoseInertialOptimizationLastKeyFrame(
        &frame, false, nullptr, nullptr, &relativeConstraint, &edgeAdded);
    if(relativeEdgeAdded)
        *relativeEdgeAdded = edgeAdded;
    if(!frame.mpcpi || !frame.GetPose().matrix().allFinite() ||
       !frame.GetImuPose().matrix().allFinite() ||
       !frame.GetVelocity().allFinite())
        return Matrix15d::Constant(
            std::numeric_limits<double>::quiet_NaN());

    if(optimizedImuPose)
        *optimizedImuPose = frame.GetImuPose();
    if(optimizedVelocity)
        *optimizedVelocity = frame.GetVelocity();
    const Matrix15d H = frame.mpcpi->H;

    if(nextFrameConsumedPrior)
    {
        IMU::Preintegrated nextInterval(IMU::Bias(), calibration);
        nextInterval.IntegrateNewMeasurement(
            Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE),
            Eigen::Vector3f::Zero(), 0.01f);
        Frame nextFrame;
        PrepareFrame(nextFrame, calibration);
        nextFrame.SetImuPoseVelocity(
            frame.GetImuPose().rotationMatrix(),
            frame.GetImuPose().translation(), frame.GetVelocity());
        nextFrame.mImuBias = frame.mImuBias;
        nextFrame.mPredBias = frame.mPredBias;
        nextFrame.mpLastKeyFrame = &keyframe;
        nextFrame.mpPrevFrame = &frame;
        nextFrame.mpImuPreintegrated = &integration;
        nextFrame.mpImuPreintegratedFrame = &nextInterval;
        Optimizer::PoseInertialOptimizationLastFrame(&nextFrame);
        *nextFrameConsumedPrior = frame.mpcpi == nullptr &&
            nextFrame.mpcpi && nextFrame.GetPose().matrix().allFinite() &&
            nextFrame.GetVelocity().allFinite();
        if(nextFrame.mpcpi)
        {
            delete nextFrame.mpcpi;
            nextFrame.mpcpi = nullptr;
        }
    }

    delete frame.mpcpi;
    frame.mpcpi = nullptr;
    return H;
}

bool TestRelativeConstraintWithUncertainPreviousState(
    const IMU::Calib& calibration)
{
    KeyFrame keyframe;
    PrepareKeyFrame(keyframe, calibration);
    IMU::Preintegrated interval(IMU::Bias(), calibration);
    for(int i=0; i<10; ++i)
        interval.IntegrateNewMeasurement(
            Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE),
            Eigen::Vector3f::Zero(), 0.01f);

    Frame previous;
    PrepareFrame(previous, calibration);
    const Sophus::SE3f previousPose = previous.GetImuPose();
    const Eigen::Vector3f previousVelocity = previous.GetVelocity();
    const Sophus::SE3f keyframePose = keyframe.GetPose();
    // This synthetic state represents an already marginalized estimate with
    // uncertain velocity, not an artificial production recovery covariance.
    Matrix15d previousInformation = Matrix15d::Identity() * 10000.0;
    previousInformation.block<3,3>(6,6) =
        Eigen::Matrix3d::Identity() * 0.01;
    previous.mpcpi = new ConstraintPoseImu(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), previousInformation);

    Frame desired;
    PrepareFrame(desired, calibration);
    desired.SetImuPoseVelocity(Eigen::Matrix3f::Identity(),
        Eigen::Vector3f(0.25f, 0.0f, 0.0f), Eigen::Vector3f::Zero());
    RelativeMapConstraint constraint;
    constraint.previous_frame_id = 1;
    constraint.current_frame_id = 2;
    constraint.previous_camera_from_local = previous.GetPose();
    constraint.previous_camera_from_current_camera =
        previous.GetPose() * desired.GetPose().inverse();
    constraint.information = Eigen::Matrix<double,6,6>::Identity() * 1000.0;
    constraint.robust_kernel_enabled = false;

    Frame frame;
    PrepareFrame(frame, calibration);
    frame.mpPrevFrame = &previous;
    frame.mpLastKeyFrame = &keyframe;
    frame.mpImuPreintegrated = &interval;
    frame.mpImuPreintegratedFrame = &interval;
    bool edgeAdded = false;
    Optimizer::PoseInertialOptimizationLastFrame(
        &frame, false, nullptr, nullptr, &constraint, &edgeAdded);
    const auto& stats = frame.global_map_optimization;
    bool ok = Check(edgeAdded && frame.mpcpi &&
                    frame.mpcpi->H.allFinite() &&
                    frame.mpcpi->gradient.allFinite(),
                    "last-frame relative recovery produces a finite marginal prior");
    ok &= Check(stats.path == 3 &&
                stats.external_pose_prior_factors.before.edges == 1 &&
                stats.marginalized_prior_factors.before.edges == 1 &&
                stats.inertial_factors.before.edges == 1 &&
                std::isfinite(stats.external_pose_prior_factors.before.chi2_per_dof) &&
                stats.external_pose_prior_factors.before.chi2_per_dof > 1.0 &&
                std::isfinite(stats.external_pose_prior_factors.before.pose_gradient_norm) &&
                stats.external_pose_prior_factors.before.pose_gradient_norm > 1.0,
                "nonzero relative factor and previous-state prior are diagnosed together");
    const double lastFrameResidual =
        (frame.GetImuPosition() - desired.GetImuPosition()).norm();
    bool keyframeEdgeAdded = false;
    Sophus::SE3f fixedKeyframeResult;
    OptimizeStationaryFrameWithRelativeConstraint(
        calibration, constraint, &keyframeEdgeAdded, &fixedKeyframeResult);
    const double keyframeResidual =
        (fixedKeyframeResult.translation() - desired.GetImuPosition()).norm();
    std::cout << "relative conflict residual: keyframe=" << keyframeResidual
              << " last_frame=" << lastFrameResidual
              << " velocity=" << frame.GetVelocity().transpose() << '\n';
    ok &= Check(keyframeEdgeAdded && std::isfinite(lastFrameResidual) &&
                lastFrameResidual < 0.025 &&
                lastFrameResidual < keyframeResidual * 0.2 &&
                frame.GetVelocity().allFinite() &&
                frame.GetVelocity().norm() > 0.1,
                "previous velocity uncertainty permits a real relative-pose correction");
    ok &= Check(previous.mpcpi == nullptr &&
                (previous.GetImuPose().matrix() - previousPose.matrix()).norm() < 1e-8 &&
                (previous.GetVelocity() - previousVelocity).norm() < 1e-8 &&
                (keyframe.GetPose().matrix() - keyframePose.matrix()).norm() < 1e-8 &&
                keyframe.GetVelocity().norm() < 1e-8,
                "consumed previous prior does not rewrite previous frame or keyframe state");

    if(frame.mpcpi)
    {
        IMU::Preintegrated nextInterval(frame.mImuBias, calibration);
        for(int i=0; i<10; ++i)
            nextInterval.IntegrateNewMeasurement(
                Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE),
                Eigen::Vector3f::Zero(), 0.01f);
        Frame nextFrame;
        PrepareFrame(nextFrame, calibration);
        nextFrame.SetImuPoseVelocity(
            frame.GetImuRotation(),
            frame.GetImuPosition() + frame.GetVelocity() * nextInterval.dT,
            frame.GetVelocity());
        nextFrame.mImuBias = frame.mImuBias;
        nextFrame.mPredBias = frame.mPredBias;
        nextFrame.mpLastKeyFrame = &keyframe;
        nextFrame.mpPrevFrame = &frame;
        nextFrame.mpImuPreintegrated = &interval;
        nextFrame.mpImuPreintegratedFrame = &nextInterval;
        Optimizer::PoseInertialOptimizationLastFrame(&nextFrame);
        ok &= Check(frame.mpcpi == nullptr && nextFrame.mpcpi &&
                    nextFrame.mpcpi->H.allFinite() &&
                    nextFrame.mpcpi->gradient.allFinite() &&
                    nextFrame.GetPose().matrix().allFinite() &&
                    nextFrame.GetVelocity().allFinite() &&
                    nextFrame.GetVelocity().norm() >
                        frame.GetVelocity().norm() * 0.5 &&
                    nextFrame.GetImuPosition().x() >
                        frame.GetImuPosition().x() + 0.05f,
                    "next-frame optimization consumes the corrected nonzero-state prior");
        delete nextFrame.mpcpi;
        nextFrame.mpcpi = nullptr;
    }
    delete frame.mpcpi;
    frame.mpcpi = nullptr;
    delete previous.mpcpi;
    previous.mpcpi = nullptr;
    return ok;
}

bool TestRelativeReuseEligibility(const IMU::Calib& calibration)
{
    Frame frame;
    PrepareFrame(frame, calibration);
    frame.SetPose(Sophus::SE3f());
    frame.global_map_optimization.path = 3;
    frame.global_map_optimization.external_pose_prior_factors.before.edges = 1;
    frame.mpcpi = new ConstraintPoseImu(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Matrix15d::Identity());

    RelativeMapConstraint constraint;
    constraint.previous_frame_id = 10;
    constraint.current_frame_id = 11;
    constraint.local_map_id = 7;
    constraint.local_coordinate_revision = 9;
    constraint.source_generation = 4;
    constraint.information = Eigen::Matrix<double,6,6>::Identity();

    bool ok = Check(
        Tracking::CanReuseRelativeMapInertialState(
            frame, constraint, true, true, 7, 9, 4),
        "joint relative VI state passes exact reuse eligibility");
    ok &= Check(
        !Tracking::CanReuseRelativeMapInertialState(
            frame, constraint, false, true, 7, 9, 4) &&
        !Tracking::CanReuseRelativeMapInertialState(
            frame, constraint, true, true, 7, 8, 4) &&
        !Tracking::CanReuseRelativeMapInertialState(
            frame, constraint, true, true, 7, 9, 5),
        "unoptimized, stale-revision, and stale-generation states cannot be reused");
    delete frame.mpcpi;
    frame.mpcpi = nullptr;
    return ok;
}
// A rejected visual fallback must not export inlier flags from the
// rejected pose: TrackLocalMap recounts these flags independently of return0.
bool RejectedFallbackDropsVisualEvidence()
{
    const IMU::Calib calibration(Sophus::SE3f(), .02f,.1f,.01f,.02f);
    Pinhole camera({420.f,415.f,320.f,240.f});
    KeyFrame keyframe;
    PrepareKeyFrame(keyframe,calibration);
    keyframe.mpCamera = &camera;
    IMU::Preintegrated integration(IMU::Bias(),calibration);
    for(int i=0;i<10;++i)
        integration.IntegrateNewMeasurement(Eigen::Vector3f(0,0,IMU::GRAVITY_VALUE),
                                             Eigen::Vector3f::Zero(),.01f);
    Frame frame;
    PrepareVisualFrame(frame,&camera,calibration,Sophus::SE3f(),Eigen::Vector3f::Zero());
    frame.mpLastKeyFrame = &keyframe;
    frame.mpImuPreintegrated = &integration;
    frame.mvInvLevelSigma2 = {1.f};
    frame.mvLevelSigma2 = {1.f};
    const Sophus::SE3f truth(Eigen::Matrix3f::Identity(),Eigen::Vector3f(.002f,-.001f,.0005f));
    std::vector<std::unique_ptr<MapPoint>> points;
    for(int i=0;i<24;++i) {
        const Eigen::Vector3f point(-1.f+.4f*(i%6),-.8f+.5f*(i/6),3.f+.13f*i);
        std::unique_ptr<MapPoint> mapPoint(new MapPoint);
        mapPoint->SetWorldPos(point);
        frame.mvpMapPoints.push_back(mapPoint.get());
        const Eigen::Vector3d cameraPoint=(truth*point).cast<double>();
        const Eigen::Vector2d pixel=camera.project(cameraPoint);
        frame.mvKeysUn.emplace_back(cv::Point2f(pixel.x(),pixel.y()),31.f);
        frame.mvKeysUn.back().octave=0;
        frame.mvuRight.push_back(-1.f);
        frame.mvbOutlier.push_back(false);
        points.push_back(std::move(mapPoint));
    }
    frame.N=points.size();
    const auto seed=frame.GetPose();
    const char* existing=std::getenv("ROOM_MAPPING_INERTIAL_MAX_POSE_STEP_M");
    const std::string saved=existing ? existing : "";
    const bool hadExisting=existing!=nullptr;
    setenv("ROOM_MAPPING_INERTIAL_MAX_POSE_STEP_M","0.000001",1);
    bool edgeAdded=false,relativeAdded=false;
    const int inliers=Optimizer::PoseInertialOptimizationLastKeyFrame(
        &frame,false,nullptr,&edgeAdded,nullptr,&relativeAdded);
    if(hadExisting) setenv("ROOM_MAPPING_INERTIAL_MAX_POSE_STEP_M",saved.c_str(),1);
    else unsetenv("ROOM_MAPPING_INERTIAL_MAX_POSE_STEP_M");
    const int retained=std::count(frame.mvbOutlier.begin(),frame.mvbOutlier.end(),false);
    std::cout << "rejected fallback return=" << inliers << " retained_inlier_flags=" << retained << '\n';
    const bool ok=Check(inliers==0 && (seed.matrix()-frame.GetPose().matrix()).norm()<1e-7f,
        "rejected VI and visual candidates restore the original prediction") &&
        Check(retained==0 && !edgeAdded && !relativeAdded,
        "rejected fallback cannot be counted as successful visual tracking");
    delete frame.mpcpi;frame.mpcpi=nullptr;
    return ok;
}
} // namespace

int main()
{
    bool ok = RejectedFallbackDropsVisualEvidence();
    const Sophus::SE3f body_from_camera(
        Eigen::AngleAxisf(0.31f, Eigen::Vector3f::UnitY()).toRotationMatrix(),
        Eigen::Vector3f(0.2f, -0.1f, 0.05f));
    const IMU::Calib calibration(body_from_camera, 0.02f, 0.1f, 0.01f, 0.02f);
    // The previous-frame factor spans 0.1s regardless of how long ago the
    // keyframe was created. Changing only that unused 0.1/0.5s history must
    // not change the actual API's marginalized information.
    const Matrix15d shortHistory = OptimizeStationaryFrame(calibration, nullptr, true);
    const Matrix15d longHistory = OptimizeStationaryFrame(
        calibration, nullptr, true, false, nullptr, nullptr, nullptr, true);
    const double historyLeak = (shortHistory - longHistory).norm();
    std::cout << "previous-frame random-walk keyframe-history leak: " << historyLeak << '\n';
    ok &= Check(shortHistory.allFinite() && longHistory.allFinite() && historyLeak < 1e-6,
                "previous-frame random walk uses exactly its frame interval");
    ok &= Check((OptimizeStationaryFrame(calibration, nullptr, false) -
        OptimizeStationaryFrame(calibration, nullptr, false, false,
                                nullptr, nullptr, nullptr, true)).norm() > 1.0,
                "keyframe-anchored optimizer still uses full keyframe history");
    Frame reference;
    PrepareFrame(reference, calibration);
    GlobalPosePrior prior;
    prior.Tcw = reference.GetPose();
    prior.information.diagonal() << 110, 120, 130, 140, 150, 160;
    Matrix15d expected = Matrix15d::Zero();
    expected.topLeftCorner<6,6>() = PosePriorHessian(reference, prior);
    for(bool previousFrame : {false, true})
    {
        const Matrix15d without = OptimizeStationaryFrame(calibration, nullptr, previousFrame);
        const Matrix15d with = OptimizeStationaryFrame(calibration, &prior, previousFrame);
        const double error = ((with - without) - expected).norm() / expected.norm();
        std::cout << (previousFrame ? "last frame" : "last keyframe")
                  << " prior Hessian relative error: " << error << '\n';
        ok &= Check(std::isfinite(error) && error < 5e-4,
                    "current pose prior enters mpcpi exactly once in body tangent");
    }
    ok &= Check((OptimizeStationaryFrame(calibration, &prior, true, true) -
                 OptimizeStationaryFrame(calibration, &prior, false)).norm() < 1e-5,
                "missing previous-frame prior rebuilds from keyframe");

    GlobalPosePrior conflicting = prior;
    conflicting.Tcw.translation() += Eigen::Vector3f(10.0f, -6.0f, 3.0f);
    double robustHessianError = 0.0;
    OptimizeStationaryFrame(calibration, &conflicting, false, false, &robustHessianError);
    std::cout << "robust prior Hessian relative error: " << robustHessianError << '\n';
    ok &= Check(std::isfinite(robustHessianError) && robustHessianError < 1e-2,
                "mpcpi uses the robust weight at the final linearization");

    RelativeMapConstraint relativeConstraint;
    relativeConstraint.previous_frame_id = 1;
    relativeConstraint.current_frame_id = 2;
    relativeConstraint.previous_camera_from_local = Sophus::SE3f();
    relativeConstraint.previous_camera_from_current_camera = Sophus::SE3f();
    relativeConstraint.information =
        Eigen::Matrix<double,6,6>::Identity() * 20.0;
    bool relativeEdgeAdded = false;
    bool nextFrameConsumedPrior = false;
    Sophus::SE3f recoveredImuPose;
    Eigen::Vector3f recoveredVelocity;
    const Matrix15d withoutRelative =
        OptimizeStationaryFrame(calibration, nullptr, false);
    const Matrix15d withRelative = OptimizeStationaryFrameWithRelativeConstraint(
        calibration, relativeConstraint, &relativeEdgeAdded,
        &recoveredImuPose, &recoveredVelocity, &nextFrameConsumedPrior);
    ok &= Check(relativeEdgeAdded && withRelative.allFinite(),
                "relative map factor enters the live VI optimizer");
    ok &= Check((withRelative - withoutRelative).norm() > 1.0,
                "relative factor is retained in the VI marginal prior");
    ok &= Check(recoveredImuPose.matrix().allFinite() &&
                recoveredVelocity.allFinite(),
                "relative recovery returns finite IMU pose and velocity");
    ok &= Check(nextFrameConsumedPrior,
                "next-frame VI optimization consumes the rebuilt prior");
    ok &= TestRelativeConstraintWithUncertainPreviousState(calibration);
    ok &= TestRelativeReuseEligibility(calibration);

    // A nonzero gradient must survive encoding at an unchanged reference.
    Matrix15d H = Matrix15d::Identity() * 7.0;
    H(0, 3) = H(3, 0) = 1.0;
    Vector15d gradient = Vector15d::LinSpaced(15, -0.2, 0.3);
    ConstraintPoseImu constraint(Eigen::Matrix3d::Identity(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), H, gradient);
    VertexPose pose(&reference);
    VertexVelocity velocity;
    velocity.setEstimate(Eigen::Vector3d::Zero());
    VertexGyroBias gyro;
    gyro.setEstimate(Eigen::Vector3d::Zero());
    VertexAccBias acceleration;
    acceleration.setEstimate(Eigen::Vector3d::Zero());
    EdgePriorPoseImu edge(&constraint);
    edge.setVertex(0, &pose);
    edge.setVertex(1, &velocity);
    edge.setVertex(2, &gyro);
    edge.setVertex(3, &acceleration);
    edge.computeError();
    ok &= Check((edge.information() * edge.error() - gradient).norm() < 1e-6,
                "marginalized prior retains the positive linear term");
    const double delta = 1e-5;
    const double originalCost = edge.chi2();
    const Eigen::Vector3d direction(0.3, -0.2, 0.1);
    velocity.setEstimate(delta * direction);
    edge.computeError();
    const double expectedChange = 2 * delta * gradient.segment<3>(6).dot(direction) +
        delta * delta * direction.dot(H.block<3,3>(6,6) * direction);
    ok &= Check(std::abs(edge.chi2() - originalCost - expectedChange) < 1e-9,
                "marginalized prior cost matches Hessian and gradient");

    // A prior on the origin keyframe must not disappear behind a fixed gauge.
    Map map;
    KeyFrame keyframe;
    PrepareKeyFrame(keyframe, calibration);
    keyframe.UpdateMap(&map);
    map.AddKeyFrame(&keyframe);
    GlobalPosePrior absolute = prior;
    absolute.Tcw.translation() += Eigen::Vector3f(0.1f, -0.05f, 0.02f);
    absolute.map_id = map.GetId();
    absolute.coordinate_revision = map.GetCoordinateRevisionEpoch();
    keyframe.SetGlobalPosePrior(absolute);
    Optimizer::GlobalBundleAdjustemnt(&map, 15, nullptr, keyframe.mnId, true);
    ok &= Check((keyframe.GetPose().matrix() - absolute.Tcw.matrix()).norm() < 1e-4,
                "global visual BA optimizes the origin's absolute observation");
    keyframe.SetPose(calibration.mTcb);
    Optimizer::FullInertialBA(&map, 15, false, 0, nullptr, false);
    ok &= Check((keyframe.GetPose().matrix() - absolute.Tcw.matrix()).norm() < 1e-4,
                "full inertial BA retains the absolute observation");

    // Regression for the unified map-observation path.  The camera pose is
    // seeded from the prior even when the IMU-to-camera transform is not the
    // identity, while the frame velocity remains the caller's state.
    Pinhole camera({420.0f, 415.0f, 320.0f, 240.0f});
    const Sophus::SE3f trueTcw(
        Eigen::AngleAxisf(0.18f, Eigen::Vector3f::UnitY()).toRotationMatrix(),
        Eigen::Vector3f(0.25f, -0.12f, 0.08f));
    const Sophus::SE3f wrongTcw(
        Eigen::AngleAxisf(-0.22f, Eigen::Vector3f::UnitX()).toRotationMatrix(),
        Eigen::Vector3f(-0.4f, 0.3f, 0.2f));
    const Eigen::Vector3f expectedVelocity(0.17f, -0.08f, 0.04f);
    const IMU::Calib nonIdentityCalibration(
        Sophus::SE3f(Eigen::AngleAxisf(0.31f, Eigen::Vector3f::UnitY())
                         .toRotationMatrix(),
                     Eigen::Vector3f(0.2f, -0.1f, 0.05f)),
        0.02f, 0.1f, 0.01f, 0.02f);
    const std::vector<Eigen::Vector3f> mapPoints = {
        {-1.1f, -0.7f, 3.2f}, {0.9f, -0.8f, 3.5f},
        {1.2f, 0.7f, 4.0f}, {-0.8f, 0.9f, 3.7f},
        {0.1f, 0.2f, 2.8f}, {-1.4f, 0.4f, 4.4f},
        {1.5f, -0.1f, 4.8f}, {0.3f, -1.0f, 3.9f},
        {-0.2f, 1.2f, 5.1f}, {0.7f, 1.0f, 4.3f},
        {-1.6f, -0.2f, 5.4f}, {1.6f, 0.8f, 5.8f}};
    Frame visualFrame;
    PrepareVisualFrame(visualFrame, &camera, nonIdentityCalibration,
                       wrongTcw, expectedVelocity);
    GlobalPosePrior observationPrior;
    observationPrior.Tcw = trueTcw;
    observationPrior.observations = MakeObservations(
        camera, trueTcw, mapPoints);
    bool observationEdgeAdded = false;
    const int observationInliers = Optimizer::PoseOptimization(
        &visualFrame, &observationPrior, &observationEdgeAdded);
    ok &= Check(observationEdgeAdded && observationInliers >= 10,
                "map observations enter motion-only pose optimization");
    ok &= Check((visualFrame.GetPose().matrix() - trueTcw.matrix()).norm() < 1e-4,
                "map-observation optimization recovers the seeded camera pose");
    ok &= Check((visualFrame.GetVelocity() - expectedVelocity).norm() < 1e-6,
                "camera-pose seeding keeps the frame velocity unchanged");
    ok &= Check((visualFrame.GetImuPose().matrix() -
                 (trueTcw.inverse() * nonIdentityCalibration.mTcb).matrix()).norm()
                    < 1e-4,
                "camera seed is converted through the non-identity IMU extrinsic");
    Frame uninitializedVelocityFrame;
    uninitializedVelocityFrame.N = 0;
    uninitializedVelocityFrame.Nleft = -1;
    uninitializedVelocityFrame.mbf = 0.0f;
    uninitializedVelocityFrame.mpCamera = &camera;
    uninitializedVelocityFrame.mpCamera2 = nullptr;
    uninitializedVelocityFrame.mImuCalib = nonIdentityCalibration;
    uninitializedVelocityFrame.SetPose(wrongTcw);
    Optimizer::PoseOptimization(&uninitializedVelocityFrame, &observationPrior);
    ok &= Check(!uninitializedVelocityFrame.HasVelocity(),
                "visual camera-pose seeding does not invent an IMU velocity");

    // A map correction after fallback is not physical motion. The current
    // VIO velocity survives a direct match; displacement is a seed only for
    // consecutive direct observations in the same map generation.
    GlobalPosePrior boundObservationPrior = observationPrior;
    boundObservationPrior.map_id = 7;
    boundObservationPrior.coordinate_revision = 3;
    auto velocityAfterMapMatch = [&](bool previousDirect,
                                     uint64_t previousRevision,
                                     bool currentHasVelocity,
                                     float previousOffsetX) {
        Frame previous, current;
        PrepareVisualFrame(previous, &camera, nonIdentityCalibration,
                           trueTcw, Eigen::Vector3f::Zero());
        PrepareVisualFrame(current, &camera, nonIdentityCalibration,
                           wrongTcw, expectedVelocity);
        const Sophus::SE3f mapBodyPose =
            trueTcw.inverse() * nonIdentityCalibration.mTcb;
        previous.SetImuPoseVelocity(
            mapBodyPose.rotationMatrix(),
            mapBodyPose.translation() +
                Eigen::Vector3f(previousOffsetX, 0.0f, 0.0f),
            Eigen::Vector3f::Zero());
        previous.mTimeStamp = 0.9;
        previous.global_map_pose_valid = previousDirect;
        previous.persistent_map_pose_valid = true;
        previous.global_map_id = 7;
        previous.global_map_revision = previousRevision;
        current.mTimeStamp = 1.0;
        current.mpPrevFrame = &previous;
        if(!currentHasVelocity)
            current.ClearVelocity();
        Optimizer::PoseOptimization(&current, &boundObservationPrior);
        return current.GetVelocity();
    };
    ok &= Check((velocityAfterMapMatch(false, 3, true, -0.7f) -
                 expectedVelocity).norm() < 1e-5f,
                "fallback-to-map correction preserves finite VIO velocity");
    ok &= Check(velocityAfterMapMatch(false, 3, false, -0.7f).norm() < 1e-5f,
                "fallback-to-map correction does not invent velocity");
    ok &= Check((velocityAfterMapMatch(true, 3, false, -0.02f) -
                 Eigen::Vector3f(0.2f, 0.0f, 0.0f)).norm() < 1e-4f,
                "consecutive direct matches may seed missing velocity");
    ok &= Check(velocityAfterMapMatch(true, 2, false, -0.7f).norm() < 1e-5f,
                "old map generation cannot seed velocity by displacement");

    // Fixed-map edges retain their robust loss in the final optimization:
    // one bad match must not pull twelve compatible observations far away.
    GlobalPosePrior contaminatedPrior = observationPrior;
    GlobalMapObservation badObservation = observationPrior.observations[4];
    badObservation.pixel += Eigen::Vector2f(180.0f, -140.0f);
    badObservation.query_feature_index = 2000;
    contaminatedPrior.observations.push_back(badObservation);
    Frame robustFrame;
    PrepareVisualFrame(robustFrame, &camera, nonIdentityCalibration,
                       wrongTcw, expectedVelocity);
    Optimizer::PoseOptimization(&robustFrame, &contaminatedPrior);
    const Sophus::SE3f robustTcw = robustFrame.GetPose();
    const double robustPositionError =
        (robustTcw.inverse().translation() - trueTcw.inverse().translation()).norm();
    const double robustRotationError =
        (robustTcw.so3() * trueTcw.so3().inverse()).log().norm();
    double cleanSquaredError = 0.0;
    for(const GlobalMapObservation& observation : observationPrior.observations)
    {
        const Eigen::Vector3d cameraPoint =
            (robustTcw * observation.world_point).cast<double>();
        cleanSquaredError +=
            (camera.project(cameraPoint) - observation.pixel.cast<double>()).squaredNorm();
    }
    const double cleanRmse =
        std::sqrt(cleanSquaredError / observationPrior.observations.size());
    std::cout << "one bad map match: position error " << robustPositionError
              << " m, rotation error " << robustRotationError
              << " rad, clean reprojection RMSE " << cleanRmse << " px\n";
    ok &= Check(std::isfinite(cleanRmse) && cleanRmse < 1.0 &&
                 robustPositionError < 0.05 && robustRotationError < 0.02,
                "fixed-map Huber loss protects the final pose from a grossly wrong match");

    // Query indices belong to a different ORB extraction.  Duplicate image
    // measurements are identified by camera, octave and pixel instead.
    Frame duplicateFrame;
    PrepareVisualFrame(duplicateFrame, &camera, nonIdentityCalibration,
                       wrongTcw, Eigen::Vector3f::Zero());
    MapPoint localPoints[4];
    duplicateFrame.N = 4;
    duplicateFrame.mvpMapPoints.resize(4);
    duplicateFrame.mvbOutlier.assign(4, false);
    duplicateFrame.mvuRight.assign(4, -1.0f);
    duplicateFrame.mvInvLevelSigma2 = {1.0f, 1.0f / 1.44f};
    for(int index = 0; index < 4; ++index)
    {
        Eigen::Vector3f localPoint = mapPoints[index];
        if(index == 0)
            localPoint.x() += 0.8f; // A stale local point at the same pixel.
        localPoints[index].SetWorldPos(localPoint);
        duplicateFrame.mvpMapPoints[index] = &localPoints[index];
        const Eigen::Vector2f pixel = observationPrior.observations[index].pixel;
        duplicateFrame.mvKeysUn.emplace_back(
            pixel.x() + (index == 2 ? 0.05f : 0.0f), pixel.y(),
            1.0f, -1.0f, 0.0f, index == 3 ? 1 : 0);
    }
    bool duplicatePriorAdded = false;
    const int duplicateInliers = Optimizer::PoseOptimization(
        &duplicateFrame, &observationPrior, &duplicatePriorAdded);
    const auto& duplicateStats = duplicateFrame.global_map_optimization;
    ok &= Check(duplicatePriorAdded && duplicateStats.path == 1 &&
                 duplicateStats.observations == static_cast<int>(mapPoints.size()) &&
                 duplicateStats.duplicate_slam_observations == 2 &&
                 duplicateInliers == static_cast<int>(mapPoints.size()) + 2,
                "only identical camera-pyramid pixels are counted once, regardless of query ID");
    ok &= Check(duplicateFrame.mvbOutlier[0] &&
                 !duplicateFrame.mvbOutlier[1] &&
                 !duplicateFrame.mvbOutlier[2] &&
                 !duplicateFrame.mvbOutlier[3],
                "excluded stale SLAM points are rejected while nearby and other-octave points survive");
    int localRecoveryInliers = 0;
    for(std::size_t index = 0; index < duplicateFrame.mvpMapPoints.size(); ++index)
    {
        MapPoint* point = duplicateFrame.mvpMapPoints[index];
        if(point && !point->isBad() && !duplicateFrame.mvbOutlier[index])
            ++localRecoveryInliers;
    }
    ok &= Check(localRecoveryInliers == 3 &&
                 localRecoveryInliers < duplicateInliers &&
                 static_cast<double>(localRecoveryInliers) / duplicateFrame.N <= 1.0,
                "recovery support is local inliers, not the optimizer's combined correspondence count");
    ok &= Check(std::isfinite(duplicateStats.reprojection_before_px) &&
                 std::isfinite(duplicateStats.reprojection_after_px) &&
                 duplicateStats.reprojection_after_px < 0.05 &&
                 std::isfinite(duplicateStats.translation_delta_m) &&
                 std::isfinite(duplicateStats.rotation_delta_rad),
                "map-observation diagnostics describe the actual optimized result");

    // The same observations also enter both inertial paths.  A stationary
    // scene makes the IMU and map observations exactly compatible.
    GlobalPosePrior stationaryMapPrior;
    stationaryMapPrior.Tcw = calibration.mTcb;
    stationaryMapPrior.observations = MakeObservations(
        camera, stationaryMapPrior.Tcw, mapPoints);
    for(bool previousFrame : {false, true})
    {
        GlobalMapOptimizationStats stats;
        const Matrix15d mapHessian = OptimizeStationaryFrame(
            calibration, &stationaryMapPrior, previousFrame, false, nullptr,
            &camera, &stats);
        ok &= Check(mapHessian.allFinite() &&
                     stats.path == (previousFrame ? 3 : 2) &&
                     stats.observations == static_cast<int>(mapPoints.size()) &&
                     stats.duplicate_slam_observations == 0,
                    "both inertial optimizers consume the fixed map observations");
        ok &= Check(std::isfinite(stats.reprojection_before_px) &&
                     stats.reprojection_before_px < 1e-3 &&
                     std::isfinite(stats.reprojection_after_px) &&
                     stats.reprojection_after_px < 1e-3 &&
                     stats.translation_delta_m < 1e-4 &&
                     stats.rotation_delta_rad < 1e-4,
                    "compatible IMU and map factors leave a stationary pose unchanged");
    }

    // The analytic map-observation Jacobian must match the actual manifold
    // update used by VertexPose.  This catches a camera/body frame mix-up
    // that can make a seemingly valid prior move away from its landmarks.
    Frame jacobianFrame;
    PrepareVisualFrame(jacobianFrame, &camera, nonIdentityCalibration,
                       trueTcw, Eigen::Vector3f::Zero());
    VertexPose jacobianVertex(&jacobianFrame);
    const Eigen::Vector3f jacobianPoint(0.4f, -0.3f, 3.6f);
    EdgeMonoOnlyPose jacobianEdge(jacobianPoint, 0);
    jacobianEdge.setVertex(0, &jacobianVertex);
    const Eigen::Vector3d jacobianCameraPoint =
        (trueTcw * jacobianPoint).cast<double>();
    jacobianEdge.setMeasurement(camera.project(jacobianCameraPoint));
    jacobianEdge.computeError();
    g2o::JacobianWorkspace jacobianWorkspace;
    jacobianWorkspace.updateSize(&jacobianEdge);
    jacobianWorkspace.allocate();
    static_cast<g2o::OptimizableGraph::Edge*>(&jacobianEdge)->linearizeOplus(
        jacobianWorkspace);
    const Eigen::Matrix<double, 2, 6> analyticJacobian =
        jacobianEdge.jacobianOplusXi();
    Eigen::Matrix<double, 2, 6> numericJacobian;
    const double jacobianStep = 1e-7;
    for(int column = 0; column < 6; ++column)
    {
        double update[6] = {};
        update[column] = jacobianStep;
        ImuCamPose plus = jacobianVertex.estimate();
        plus.Update(update);
        update[column] = -jacobianStep;
        ImuCamPose minus = jacobianVertex.estimate();
        minus.Update(update);
        const Eigen::Vector2d measurement = jacobianEdge.measurement();
        numericJacobian.col(column) =
            (measurement - plus.Project(jacobianPoint.cast<double>())) -
            (measurement - minus.Project(jacobianPoint.cast<double>()));
        numericJacobian.col(column) /= 2.0 * jacobianStep;
    }
    ok &= Check((analyticJacobian - numericJacobian).norm() < 1e-4,
                "map-observation Jacobian matches the body manifold update");
    return ok ? 0 : 1;
}
