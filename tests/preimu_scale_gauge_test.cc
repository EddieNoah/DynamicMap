#include "Optimizer.h"
#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "Frame.h"
#include "CameraModels/Pinhole.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

using namespace ORB_SLAM3;

namespace {

enum class Case { FreeScale, Degenerate, Initialized, TwoFixed, Persistent, Stereo, GlobalPrior };

bool Check(bool condition, const char* message)
{
    if(!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

// Exercise the real production LBA graph. Measurements are synthetic pixels;
// no dataset GT, initializer, map-to-local fit, or extra scale factor is used.
bool Run(Case kind)
{
    Map map;
    map.SetInertialSensor();
    if(kind == Case::Initialized) map.SetImuInitialized();
    Pinhole camera({400.0f, 400.0f, 320.0f, 240.0f});
    constexpr int count = 24;
    const int cameraCount = kind == Case::TwoFixed ? 4 : 3;
    std::vector<Eigen::Vector3f> measuredPoints;
    for(int i = 0; i < count; ++i)
        measuredPoints.emplace_back(-0.7f + 0.2f * (i % 8),
                                    -0.3f + 0.3f * (i / 8),
                                    3.8f + 0.17f * (i % 5));
    std::vector<std::unique_ptr<Frame>> frames;
    std::vector<std::unique_ptr<KeyFrame>> keyframes;
    for(int i = 0; i < cameraCount; ++i)
    {
        std::unique_ptr<Frame> frame(new Frame);
        frame->mnId = 100 + i;
        frame->mTimeStamp = 0.3 * i;
        frame->mnDataset = 0;
        frame->N = count;
        frame->Nleft = -1;
        frame->Nright = 0;
        frame->mpCamera = &camera;
        frame->mpCamera2 = nullptr;
        frame->mpORBvocabulary = nullptr;
        frame->fx = frame->fy = 400.0f;
        frame->cx = 320.0f;
        frame->cy = 240.0f;
        frame->invfx = frame->invfy = 1.0f / 400.0f;
        frame->mbf = 40.0f;
        frame->mb = 0.1f;
        frame->mThDepth = 40.0f;
        frame->mnScaleLevels = 1;
        frame->mfScaleFactor = 1.0f;
        frame->mfLogScaleFactor = 0.0f;
        frame->mvScaleFactors = frame->mvInvScaleFactors = {1.0f};
        frame->mvLevelSigma2 = frame->mvInvLevelSigma2 = {1.0f};
        frame->mvuRight.assign(count, -1.0f);
        frame->mvDepth.assign(count, -1.0f);
        frame->mvpMapPoints.assign(count, nullptr);
        frame->mvbOutlier.assign(count, false);
        frame->mDescriptors = cv::Mat::zeros(count, 32, CV_8U);
        const Eigen::Vector3f measuredCenter(0.2f * i, 0.0f, 0.0f);
        const Eigen::Vector3f seedCenter = kind == Case::Degenerate
            ? Eigen::Vector3f::Zero()
            : Eigen::Vector3f(0.32f * i, 0.008f * i, 0.003f * i);
        frame->SetPose(Sophus::SE3f(Eigen::Matrix3f::Identity(), -seedCenter));
        for(int j = 0; j < count; ++j)
        {
            const Eigen::Vector3f pc = measuredPoints[j] - measuredCenter;
            const Eigen::Vector3d pcDouble = pc.cast<double>();
            const Eigen::Vector2f pixel = camera.project(pcDouble).cast<float>();
            frame->mvKeysUn.emplace_back(pixel.x(), pixel.y(), 1.0f, -1.0f, 0.0f, 0);
            if(kind == Case::Stereo)
                frame->mvuRight[j] = pixel.x() - frame->mbf / pc.z();
        }
        std::unique_ptr<KeyFrame> keyframe(new KeyFrame(*frame, &map, nullptr));
        keyframe->mnId = i;
        map.AddKeyFrame(keyframe.get());
        frames.push_back(std::move(frame));
        keyframes.push_back(std::move(keyframe));
    }
    std::vector<std::unique_ptr<MapPoint>> points;
    for(int j = 0; j < count; ++j)
    {
        std::unique_ptr<MapPoint> point(new MapPoint(
            measuredPoints[j] * 1.25f, keyframes[2].get(), &map));
        if(kind == Case::Persistent && j == 0)
            point->SetPersistentMapPoint(true);
        for(auto& keyframe : keyframes)
        {
            keyframe->AddMapPoint(point.get(), j);
            point->AddObservation(keyframe.get(), j);
        }
        map.AddMapPoint(point.get());
        points.push_back(std::move(point));
    }
    // Origin and middle are local. In TwoFixed, KF3 is deliberately outside
    // the local camera pool but observes the same points, becoming fixed too.
    keyframes[2]->AddConnection(keyframes[0].get(), count);
    keyframes[2]->AddConnection(keyframes[1].get(), count);
    if(kind == Case::GlobalPrior)
    {
        GlobalPosePrior prior;
        prior.map_id = map.GetId();
        prior.coordinate_revision = map.GetCoordinateRevisionEpoch();
        prior.Tcw = keyframes[2]->GetPose();
        GlobalMapObservation observation;
        observation.world_point = points[0]->GetWorldPos();
        const Eigen::Vector3d cameraPoint =
            (prior.Tcw * observation.world_point).cast<double>();
        observation.pixel = camera.project(cameraPoint).cast<float>();
        observation.information_weight = 1.0f;
        observation.query_feature_index = 0;
        observation.octave = 0;
        observation.camera_index = 0;
        prior.observations.push_back(observation);
        keyframes[2]->SetGlobalPosePrior(prior);
    }
    const Sophus::SE3f originPose = keyframes[0]->GetPose();
    const Sophus::SE3f currentPose = keyframes[2]->GetPose();
    const Eigen::Vector3f firstPoint = points[0]->GetWorldPos();
    const float baseline = (keyframes[2]->GetCameraCenter() -
                            keyframes[0]->GetCameraCenter()).norm();
    std::atomic_bool stop(false);
    int fixed = 0, optimized = 0, landmarks = 0, edges = 0;
    std::ostringstream trace;
    auto* oldBuffer = std::cout.rdbuf(trace.rdbuf());
    Optimizer::LocalBundleAdjustment(keyframes[2].get(), &stop, &map,
                                    fixed, optimized, landmarks, edges);
    std::cout.rdbuf(oldBuffer);
    bool ok = true;
    if(kind == Case::FreeScale)
    {
        ok &= Check(trace.str().find("action=normalized") != std::string::npos,
                    "free-scale production LBA normalizes its gauge");
        const float solvedBaseline = (keyframes[2]->GetCameraCenter() -
                                      keyframes[0]->GetCameraCenter()).norm();
        ok &= Check(std::abs(solvedBaseline - baseline) < 1e-5f,
                    "incoming arbitrary baseline is retained");
        ok &= Check((keyframes[0]->GetPose().matrix() - originPose.matrix()).norm() == 0.0f,
                    "the sole fixed camera is unchanged");
    }
    else if(kind == Case::Degenerate)
    {
        ok &= Check(trace.str().find("degenerate_input_baseline") != std::string::npos,
                    "degenerate input is rejected before commit");
        ok &= Check(map.GetMapChangeIndex() == 0 &&
                    (keyframes[2]->GetPose().matrix() - currentPose.matrix()).norm() == 0.0f &&
                    (points[0]->GetWorldPos() - firstPoint).norm() == 0.0f,
                    "rejected LBA preserves camera and landmark state");
        for(const auto& point : points)
            ok &= Check(point->Observations() == cameraCount && !point->isBad(),
                        "rejected LBA does not erase observations");
    }
    else
        ok &= Check(trace.str().find("[PreImuScaleGauge]") == std::string::npos,
                    "observed or initialized scale skips normalization");
    return ok;
}

} // namespace

int main()
{
    setenv("ROOM_MAPPING_PREIMU_SCALE_GAUGE", "1", 1);
    setenv("ROOM_MAPPING_PREIMU_SCALE_GAUGE_DEBUG", "1", 1);
    bool ok = true;
    for(Case kind : {Case::FreeScale, Case::Degenerate, Case::Initialized,
                     Case::TwoFixed, Case::Persistent, Case::Stereo, Case::GlobalPrior})
        ok = Run(kind) && ok;
    return ok ? 0 : 1;
}
