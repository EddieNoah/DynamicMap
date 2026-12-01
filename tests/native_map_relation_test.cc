#include "NativeMapReprojection.h"
#include "Optimizer.h"
#include "CameraModels/Pinhole.h"
#include "third_party/g2o/g2o/core/jacobian_workspace.h"
#include <iostream>
#include <stdexcept>
#include <memory>

using namespace ORB_SLAM3;
namespace {
void Require(bool value, const char* message) {
    if(!value) throw std::runtime_error(message);
}
Sophus::SE3f Gauge() {
    return Sophus::SE3f(Sophus::SO3f::exp(Eigen::Vector3f(0, 0, .17f)),
                       Eigen::Vector3f(.7f, -.3f, .08f));
}
Sophus::SE3f BodyTruth(int id) {
    return Gauge() * Sophus::SE3f(Sophus::SO3f(), Eigen::Vector3f(.2f*id, 0, 0));
}

template<class Edge>
double CheckJacobian(Edge& edge) {
    g2o::JacobianWorkspace workspace;
    workspace.updateSize(&edge); workspace.allocate();
    static_cast<g2o::OptimizableGraph::Edge*>(&edge)->linearizeOplus(workspace);
    const Eigen::MatrixXd first = edge.jacobianOplusXi();
    const Eigen::MatrixXd second = edge.jacobianOplusXj();
    double maximum = 0;
    for(int side = 0; side < 2; ++side) {
        auto* vertex = static_cast<g2o::OptimizableGraph::Vertex*>(edge.vertex(side));
        const Eigen::MatrixXd& actual = side == 0 ? first : second;
        Eigen::MatrixXd numerical(2, vertex->dimension());
        for(int axis = 0; axis < vertex->dimension(); ++axis) {
            Eigen::VectorXd delta = Eigen::VectorXd::Zero(vertex->dimension());
            delta[axis] = 1e-6;
            vertex->push(); vertex->oplus(delta.data()); edge.computeError();
            const Eigen::Vector2d positive = edge.error(); vertex->pop();
            delta[axis] = -1e-6;
            vertex->push(); vertex->oplus(delta.data()); edge.computeError();
            numerical.col(axis) = (positive - edge.error()) / 2e-6; vertex->pop();
        }
        maximum = std::max(maximum, (actual - numerical).norm() / (1 + numerical.norm()));
    }
    Require(maximum < 2e-6, "shared-map pixel Jacobian is inconsistent with native vertex updates");
    return maximum;
}

void Jacobians() {
    Pinhole camera({400, 390, 320, 240});
    g2o::VertexSE3Expmap relation, visual;
    relation.setEstimate(g2o::SE3Quat(Eigen::Quaterniond(Sophus::SO3d::exp(
        Eigen::Vector3d(.03, -.02, .1)).matrix()), Eigen::Vector3d(.4, -.2, .1)));
    visual.setEstimate(g2o::SE3Quat(Eigen::Quaterniond(Sophus::SO3d::exp(
        Eigen::Vector3d(-.02, .03, -.04)).matrix()), Eigen::Vector3d(-.1, .1, .2)));
    const Eigen::Vector3d point(.3, -.2, 4.2);
    EdgeNativeMapSE3 se3;
    se3.point = point; se3.camera = &camera;
    se3.camera_from_primary = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(.01, -.02, .03)),
                                         Eigen::Vector3d(.05, -.03, .02));
    se3.setVertex(0, &visual); se3.setVertex(1, &relation);
    double maximum = CheckJacobian(se3);
    ImuCamPose estimate;
    estimate.Rwb = Sophus::SO3d::exp(Eigen::Vector3d(.02, -.03, .04)).matrix();
    estimate.twb = Eigen::Vector3d(.2, -.1, .3);
    estimate.Rcb = {se3.camera_from_primary.rotationMatrix()};
    estimate.tcb = {se3.camera_from_primary.translation()};
    estimate.pCamera = {&camera};
    estimate.Rcw = {estimate.Rcb[0] * estimate.Rwb.transpose()};
    estimate.tcw = {estimate.tcb[0] - estimate.Rcw[0] * estimate.twb};
    estimate.Rwb0 = estimate.Rwb; estimate.DR.setIdentity();
    VertexPose inertial;
    inertial.setEstimate(estimate);
    EdgeNativeMapPose pose;
    pose.point = point; pose.setVertex(0, &inertial); pose.setVertex(1, &relation);
    maximum = std::max(maximum, CheckJacobian(pose));
    g2o::VertexSim3Expmap similarity;
    similarity.setEstimate(g2o::Sim3(visual.estimate().rotation(), visual.estimate().translation(), 1.07));
    similarity._fix_scale = false;
    EdgeNativeMapSim3 sim3;
    sim3.point = point; sim3.camera = &camera; sim3.camera_from_primary = se3.camera_from_primary;
    sim3.setVertex(0, &similarity); sim3.setVertex(1, &relation);
    maximum = std::max(maximum, CheckJacobian(sim3));
    similarity._fix_scale = true;
    maximum = std::max(maximum, CheckJacobian(sim3));
    VertexPose4DoF yaw;
    yaw.setEstimate(estimate); yaw.SetGravity(Eigen::Vector3d(.1, -.2, -9.8));
    EdgeNativeMap4DoF four;
    four.point = point; four.setVertex(0, &yaw); four.setVertex(1, &relation);
    maximum = std::max(maximum, CheckJacobian(four));
    std::cout << "shared_map_maximum_jacobian_relative_error=" << maximum << '\n';
}

void NativeSolve(bool initializeRelation) {
    Map map; map.SetInertialSensor(); map.SetImuInitialized(); map.SetInitKFid(0);
    Pinhole camera({400, 400, 320, 240});
    const Sophus::SE3f cameraFromBody(Sophus::SO3f::exp(Eigen::Vector3f(.02f, -.03f, .01f)),
                                    Eigen::Vector3f(.04f, -.03f, .02f));
    const IMU::Calib calibration(cameraFromBody, .002f, .02f, .0001f, .001f);
    std::vector<std::unique_ptr<Frame>> frames;
    std::vector<std::unique_ptr<KeyFrame>> keyframes;
    std::vector<std::unique_ptr<IMU::Preintegrated>> intervals;
    const Sophus::SE3f initialRelation(Sophus::SO3f::exp(Eigen::Vector3f(.015f, -.01f, .19f)),
                                     Eigen::Vector3f(.79f, -.35f, .12f));
    for(int id = 0; id < 5; ++id) {
        std::unique_ptr<Frame> frame(new Frame);
        frame->mnId = id; frame->mTimeStamp = .2*id; frame->mnDataset = 0;
        frame->N = 60; frame->Nleft = -1; frame->Nright = 0;
        frame->mpCamera = &camera; frame->mpCamera2 = nullptr; frame->mpORBvocabulary = nullptr;
        frame->mImuCalib = calibration; frame->mnScaleLevels = 1; frame->mfScaleFactor = 1;
        frame->mvScaleFactors = frame->mvInvScaleFactors = {1};
        frame->mvLevelSigma2 = frame->mvInvLevelSigma2 = {1};
        frame->mvuRight.assign(60, -1); frame->mvDepth.assign(60, -1);
        frame->mvpMapPoints.assign(60, nullptr); frame->mvbOutlier.assign(60, false);
        frame->mDescriptors = cv::Mat::zeros(60, 32, CV_8U);
        const auto body = BodyTruth(id);
        frame->SetImuPoseVelocity((body.so3()*Sophus::SO3f::exp(Eigen::Vector3f(0, 0, .008f*id))).matrix(),
            body.translation() + Eigen::Vector3f(.025f*id*id, -.015f*id, .005f*id),
            Gauge().rotationMatrix()*Eigen::Vector3f(1.1f, .01f, 0));
        GlobalPosePrior prior;
        prior.observations_only = true; prior.observation_source_id = "raw-metric-reference";
        prior.observation_camera_from_map = calibration.mTcb * body.inverse() * Gauge();
        prior.observation_camera_from_map_known = true;
        prior.Tcw = Sophus::SE3f(Sophus::SO3f(), Eigen::Vector3f(100, -50, 30));
        prior.information *= 1e12; // A contradictory derived pose must remain irrelevant.
        prior.map_id = map.GetId(); prior.coordinate_revision = map.GetCoordinateRevisionEpoch();
        for(int feature = 0; feature < 60; ++feature) {
            GlobalMapObservation observation;
            observation.map_point = Eigen::Vector3f(-1.2f+.35f*(feature%8), -.7f+.25f*(feature/8), 3.5f+.23f*(feature%7));
            observation.map_point_known = true; observation.map_position_sigma_m = .005f;
            observation.world_point = initialRelation * observation.map_point;
            observation.position_sigma_m = .005f; observation.information_weight = 4;
            observation.query_feature_index = observation.feature_index = feature; observation.octave = 0;
            const Sophus::SE3f cameraFromMap = calibration.mTcb * body.inverse() * Gauge();
            const Eigen::Vector3d cameraPoint = (cameraFromMap * observation.map_point).cast<double>();
            observation.pixel = camera.project(cameraPoint).cast<float>();
            prior.observations.push_back(observation);
            frame->mvKeysUn.emplace_back(observation.pixel.x(), observation.pixel.y(), 1, -1, 0, 0);
        }
        prior.observation_world_from_map = initialRelation;
        if(id) {
            std::unique_ptr<IMU::Preintegrated> interval(new IMU::Preintegrated(IMU::Bias(), calibration));
            for(int sample = 0; sample < 40; ++sample)
                interval->IntegrateNewMeasurement(Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE), Eigen::Vector3f::Zero(), .005f);
            frame->mpImuPreintegrated = interval.get(); intervals.push_back(std::move(interval));
        }
        std::unique_ptr<KeyFrame> keyframe(new KeyFrame(*frame, &map, nullptr));
        keyframe->mnId = id; keyframe->bImu = true;
        if(id) { keyframe->mPrevKF = keyframes.back().get(); keyframes.back()->mNextKF = keyframe.get(); }
        keyframe->SetGlobalPosePrior(prior); map.AddKeyFrame(keyframe.get());
        keyframes.push_back(std::move(keyframe)); frames.push_back(std::move(frame));
    }
    if(initializeRelation) {
        std::lock_guard<std::mutex> lock(map.mMutexMapUpdate);
        Require(map.CommitMapReprojectionAlignment("raw-metric-reference", initialRelation), "failed to initialize relation");
    }
    const uint64_t revision = map.GetCoordinateRevisionEpoch();
    const Eigen::Vector3f originalXYZ = frames[0]->mvKeysUn.empty() ? Eigen::Vector3f::Zero() :
        Eigen::Vector3f(-1.2f, -.7f, 3.5f);
    Optimizer::FullInertialBA(&map, 20);
    double maximum = 0;
    for(int id = 0; id < 5; ++id) {
        const auto expected = BodyTruth(id) * calibration.mTbc;
        maximum = std::max(maximum, static_cast<double>((keyframes[id]->GetPoseInverse().matrix() - expected.matrix()).norm()));
        GlobalPosePrior prior;
        Require(keyframes[id]->GetGlobalPosePrior(&prior) &&
                (prior.observations[0].map_point - originalXYZ).norm() == 0 &&
                prior.observations[0].map_position_sigma_m == .005f,
                "joint BA modified immutable reference geometry");
    }
    Require(maximum < .003, "native VI BA did not jointly correct trajectory and relation");
    Sophus::SE3f relation;
    float scale;
    Require(map.GetMapReprojectionAlignment("raw-metric-reference", &relation, &scale) &&
            (relation.matrix() - Gauge().matrix()).norm() < .003 && scale == 1.0f &&
            map.GetCoordinateRevisionEpoch() == revision,
            "shared relation used an incorrect gauge/scale/revision");
    std::cout << "native_shared_relation_pose_error=" << maximum << '\n';
    const LoopClosing::KeyFrameAndPose empty;
    const std::map<KeyFrame*, std::set<KeyFrame*>> noConnections;
    for(int mode = 0; mode < 2; ++mode) {
        for(int id = 1; id < 5; ++id) {
            auto body = BodyTruth(id);
            body.so3() = body.so3()*Sophus::SO3f::exp(Eigen::Vector3f(0, 0, .008f*id));
            body.translation() += Eigen::Vector3f(.03f*id, -.01f*id, .005f*id);
            keyframes[id]->SetPose((body*calibration.mTbc).inverse());
        }
        if(mode == 0) Optimizer::OptimizeEssentialGraph(&map, keyframes[0].get(), keyframes[4].get(), empty, empty, noConnections, true);
        else Optimizer::OptimizeEssentialGraph4DoF(&map, keyframes[0].get(), keyframes[4].get(), empty, empty, noConnections);
        for(int id = 0; id < 5; ++id)
            Require((keyframes[id]->GetPoseInverse().matrix() - (BodyTruth(id)*calibration.mTbc).matrix()).norm() < .003,
                    "loop graph lost the shared raw-map relation");
    }
    for(int id = 0; id < 5; ++id) {
        GlobalPosePrior prior; keyframes[id]->GetGlobalPosePrior(&prior);
        for(int feature = 57; feature < 60; ++feature) prior.observations[feature].pixel += Eigen::Vector2f(120, -100);
        keyframes[id]->SetGlobalPosePrior(prior);
    }
    const int before = map.GetMapChangeIndex();
    Optimizer::FullInertialBA(&map, 15);
    Require(map.GetMapChangeIndex() > before, "joint graph could not stabilize its physical outlier mask");
    for(int id = 0; id < 5; ++id)
        Require((keyframes[id]->GetPoseInverse().matrix() - (BodyTruth(id)*calibration.mTbc).matrix()).norm() < .003,
                "joint graph outliers corrupted valid states");
    map.GetMapReprojectionAlignment("raw-metric-reference", &relation);
    Optimizer::FullInertialBA(&map, 15, false, 17);
    Sophus::SE3f staged;
    map.GetMapReprojectionAlignment("raw-metric-reference", &staged);
    Require((staged.matrix() - relation.matrix()).norm() == 0, "delayed GBA installed its relation before its poses");
    {
        std::lock_guard<std::mutex> lock(map.mMutexMapUpdate);
        Require(map.CommitStagedMapReprojectionAlignment(17), "delayed relation did not commit with its GBA");
        map.StageMapReprojectionAlignment(18, "raw-metric-reference", relation, 1);
        map.ApplyScaledRotation(Sophus::SE3f(), 1.1f, true);
        Require(!map.CommitStagedMapReprojectionAlignment(18), "stale relation crossed a true coordinate change");
    }
    GlobalPosePrior archived; keyframes[2]->GetGlobalPosePrior(&archived);
    Require((archived.observations[0].map_point - originalXYZ).norm() == 0,
            "world re-expression changed original map XYZ");
    Require((archived.observation_camera_from_map.matrix() -
             (calibration.mTcb * BodyTruth(2).inverse() * Gauge()).matrix()).norm() < 1e-6,
            "world re-expression changed original PnP initialization");
}
}
int main() {
    try { Jacobians(); NativeSolve(true); NativeSolve(false); std::cout << "native_map_relation_test: PASS\n"; return 0; }
    catch(const std::exception& error) { std::cerr << "native_map_relation_test: " << error.what() << '\n'; return 1; }
}
