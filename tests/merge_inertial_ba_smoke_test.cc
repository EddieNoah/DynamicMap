#include "LoopClosing.h"
#include "Optimizer.h"
#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "Frame.h"
#include "CameraModels/Pinhole.h"

#include <cmath>
#include <iostream>

using namespace ORB_SLAM3;

namespace {

bool Check(bool condition, const char* message)
{
    if(!condition)
        std::cerr << "FAIL: " << message << '\n';
    return condition;
}

void PrepareFrame(Frame& frame, Pinhole* camera, const Sophus::SE3f& pose,
                  int featureCount)
{
    frame.N = featureCount;
    frame.Nleft = -1;
    frame.mpCamera = camera;
    frame.mpCamera2 = nullptr;
    frame.SetPose(pose);
    frame.mnScaleLevels = 1;
    frame.mvScaleFactors = {1.0f};
    frame.mvLevelSigma2 = {1.0f};
    frame.mvInvLevelSigma2.assign(1, 1.0f);
    frame.mvuRight.assign(featureCount, -1.0f);
    frame.mvDepth.assign(featureCount, -1.0f);
    frame.mvpMapPoints.assign(featureCount, nullptr);
    frame.mvbOutlier.assign(featureCount, false);
    frame.mvKeysUn.clear();
    for(int i = 0; i < featureCount; ++i)
        frame.mvKeysUn.emplace_back(320.0f, 240.0f, 1.0f, -1.0f, 0.0f, 0);
}

GlobalMapObservation MakeObservation(Pinhole& camera,
                                     const Sophus::SE3f& Tcw,
                                     const Eigen::Vector3f& point)
{
    GlobalMapObservation observation;
    observation.world_point = point;
    const Eigen::Vector3d cameraPoint = (Tcw * point).cast<double>();
    observation.pixel = camera.project(cameraPoint).cast<float>();
    observation.information_weight = 1.0f;
    observation.camera_index = 0;
    observation.query_feature_index = 0;
    observation.octave = 0;
    return observation;
}

} // namespace

int main()
{
    bool ok = true;

    // First exercise the exact source-binding policy used by MergeLocal:
    // a valid source prior is transformed, while a foreign or stale prior is
    // rejected so the caller can clear it instead of guessing coordinates.
    GlobalPosePrior prior;
    prior.Tcw = Sophus::SE3f(
        Eigen::AngleAxisf(0.2f, Eigen::Vector3f::UnitZ()).toRotationMatrix(),
        Eigen::Vector3f(0.4f, -0.3f, 1.1f));
    prior.map_id = 11;
    prior.coordinate_revision = 7;
    prior.observations.push_back(GlobalMapObservation());
    prior.observations.front().world_point = Eigen::Vector3f(0, 0, 3);
    prior.observations.front().pixel = Eigen::Vector2f(320, 240);
    prior.observations.front().query_feature_index = 0;
    const Eigen::Vector3f oldPoint = prior.observations.front().world_point;
    const g2o::Sim3 targetFromSource(
        Eigen::AngleAxisd(-0.35, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
        Eigen::Vector3d(2.0, -1.0, 0.5), 1.25);
    ok &= Check(LoopClosing::TransformGlobalPosePriorForMergeForTest(
                    &prior, targetFromSource, 11, 7, 99, 13),
                "source-bound prior is transformed for the destination map");
    ok &= Check(prior.map_id == 99 && prior.coordinate_revision == 13 &&
                    (prior.observations.front().world_point - oldPoint).norm() > 1e-3,
                "prior binding and fixed 3-D observations follow the welding Sim3");

    GlobalPosePrior foreign = prior;
    ok &= Check(!LoopClosing::TransformGlobalPosePriorForMergeForTest(
                    &foreign, targetFromSource, 11, 7, 99, 13),
                "foreign prior is rejected instead of silently rebound");
    GlobalPosePrior stale = prior;
    stale.map_id = 11;
    stale.coordinate_revision = 6;
    ok &= Check(!LoopClosing::TransformGlobalPosePriorForMergeForTest(
                    &stale, targetFromSource, 11, 7, 99, 13),
                "stale prior revision is rejected");

    // Build the smallest real BA graph that keeps one non-fixed current
    // keyframe and a fixed merge keyframe.  The call below is the production
    // MergeInertialBA implementation, not a mock, and must insert at least
    // one fixed-map reprojection edge from the current keyframe's prior.
    Map map;
    Pinhole camera({400.0f, 400.0f, 320.0f, 240.0f});
    const Sophus::SE3f identity;

    Frame previousFrame;
    PrepareFrame(previousFrame, &camera, identity, 0);
    KeyFrame previous(previousFrame, &map, nullptr);
    previous.UpdateMap(&map);
    previous.mnId = 1;

    const Eigen::Vector3f point(0.1f, -0.15f, 3.0f);
    Frame currentFrame;
    PrepareFrame(currentFrame, &camera, identity, 1);
    const Eigen::Vector3d pointDouble = point.cast<double>();
    const Eigen::Vector2d currentPixel = camera.project(pointDouble);
    currentFrame.mvKeysUn[0] = cv::KeyPoint(
        cv::Point2f(static_cast<float>(currentPixel.x()),
                    static_cast<float>(currentPixel.y())),
        1.0f, -1.0f, 0.0f, 0);
    KeyFrame current(currentFrame, &map, nullptr);
    current.UpdateMap(&map);
    current.mnId = 2;

    Frame mergeFrame;
    PrepareFrame(mergeFrame, &camera, identity, 0);
    KeyFrame merge(mergeFrame, &map, nullptr);
    merge.UpdateMap(&map);
    merge.mnId = 3;

    current.mPrevKF = &previous;
    previous.mNextKF = &current;
    map.AddKeyFrame(&previous);
    map.AddKeyFrame(&current);
    map.AddKeyFrame(&merge);

    MapPoint mapPoint(point, &current, &map);
    mapPoint.SetNormalVector(Eigen::Vector3f(0, 0, -1));
    current.AddMapPoint(&mapPoint, 0);
    mapPoint.AddObservation(&current, 0);
    map.AddMapPoint(&mapPoint);

    GlobalPosePrior mapPrior;
    mapPrior.Tcw = current.GetPose();
    mapPrior.map_id = map.GetId();
    mapPrior.coordinate_revision = map.GetCoordinateRevisionEpoch();
    mapPrior.observations.push_back(MakeObservation(camera, mapPrior.Tcw, point));
    current.SetGlobalPosePrior(mapPrior);
    ok &= Check(current.HasGlobalPosePrior(),
                "current merge keyframe accepts a bound map prior");

    Optimizer::ResetLastMergeInertialBAStats();
    bool stop = false;
    LoopClosing::KeyFrameAndPose correctedPoses;
    Optimizer::MergeInertialBA(&current, &merge, &stop, &map, correctedPoses);
    const Optimizer::MergeInertialBAStats stats =
        Optimizer::GetLastMergeInertialBAStats();
    std::cout << "merge BA map_prior_keyframes=" << stats.map_prior_keyframes
              << " map_prior_edges=" << stats.map_prior_edges
              << " map_id=" << stats.map_id
              << " coordinate_revision=" << stats.coordinate_revision << '\n';
    ok &= Check(stats.map_prior_keyframes >= 1,
                "merge BA snapshots the current keyframe prior");
    ok &= Check(stats.map_prior_edges >= 1,
                "merge BA inserts a nonzero fixed-map observation edge");
    ok &= Check(correctedPoses.find(&current) != correctedPoses.end(),
                "merge BA publishes the optimized current keyframe pose");
    ok &= Check(current.HasGlobalPosePrior(),
                "valid map prior survives a successful merge BA");

    return ok ? 0 : 1;
}
