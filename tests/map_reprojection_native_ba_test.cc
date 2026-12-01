#include "Optimizer.h"
#include "Map.h"
#include "Frame.h"
#include "KeyFrame.h"
#include "CameraModels/Pinhole.h"
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace ORB_SLAM3;
namespace {
void Require(bool condition, const char* message) {
    if(!condition) throw std::runtime_error(message);
}
Sophus::SE3f Truth(int frame) {
    return Sophus::SE3f(Sophus::SO3f(), Eigen::Vector3f(.2f*frame, 0, 0));
}
}
int main() {
    try {
        Map map;
        map.SetInertialSensor(); map.SetImuInitialized();
        Pinhole camera({400, 400, 320, 240});
        const IMU::Calib calibration(Sophus::SE3f(), .002f, .02f, .0001f, .001f);
        std::vector<std::unique_ptr<Frame>> frames;
        std::vector<std::unique_ptr<KeyFrame>> keyframes;
        std::vector<std::unique_ptr<IMU::Preintegrated>> intervals;
        for(int id = 0; id < 4; ++id) {
            std::unique_ptr<Frame> frame(new Frame);
            frame->mnId = id; frame->mTimeStamp = .2*id; frame->mnDataset = 0;
            frame->N = 30; frame->Nleft = -1; frame->Nright = 0;
            frame->mpCamera = &camera; frame->mpCamera2 = nullptr;
            frame->mpORBvocabulary = nullptr; frame->mImuCalib = calibration;
            frame->mnScaleLevels = 1; frame->mfScaleFactor = 1;
            frame->mvScaleFactors = frame->mvInvScaleFactors = {1};
            frame->mvLevelSigma2 = frame->mvInvLevelSigma2 = {1};
            frame->mvuRight.assign(30, -1); frame->mvDepth.assign(30, -1);
            frame->mvpMapPoints.assign(30, nullptr); frame->mvbOutlier.assign(30, false);
            frame->mDescriptors = cv::Mat::zeros(30, 32, CV_8U);
            frame->SetImuPoseVelocity(Sophus::SO3f::exp(Eigen::Vector3f(0, 0, .01f*id)).matrix(),
                Eigen::Vector3f(.2f+.25f*id, .02f*id, -.01f*id), Eigen::Vector3f(1.2f, 0, 0));
            GlobalPosePrior prior;
            prior.observations_only = true;
            prior.observation_source_id = "metric-map";
            // A deliberately inconsistent pose/information must have no
            // influence: observations_only forbids every derived pose edge.
            prior.Tcw = Sophus::SE3f(Sophus::SO3f::exp(Eigen::Vector3f(.3f, -.4f, .7f)),
                                     Eigen::Vector3f(100, -50, 30));
            prior.information *= 1e12;
            prior.map_id = map.GetId(); prior.coordinate_revision = map.GetCoordinateRevisionEpoch();
            for(int feature = 0; feature < 30; ++feature) {
                GlobalMapObservation observation;
                observation.world_point = Eigen::Vector3f(-.8f+.35f*(feature%6), -.5f+.3f*(feature/6), 4+.2f*(feature%5));
                const Eigen::Vector3d camera_point = (Truth(id).inverse() * observation.world_point).cast<double>();
                observation.pixel = camera.project(camera_point).cast<float>();
                observation.information_weight = 4; observation.position_sigma_m = .005f;
                observation.query_feature_index = observation.feature_index = feature;
                observation.octave = 0;
                prior.observations.push_back(observation);
                frame->mvKeysUn.emplace_back(observation.pixel.x(), observation.pixel.y(), 1, -1, 0, 0);
            }
            if(id) {
                std::unique_ptr<IMU::Preintegrated> interval(new IMU::Preintegrated(IMU::Bias(), calibration));
                for(int sample = 0; sample < 40; ++sample) interval->IntegrateNewMeasurement(
                    Eigen::Vector3f(0, 0, IMU::GRAVITY_VALUE), Eigen::Vector3f::Zero(), .005f);
                frame->mpImuPreintegrated = interval.get();
                intervals.push_back(std::move(interval));
            }
            std::unique_ptr<KeyFrame> keyframe(new KeyFrame(*frame, &map, nullptr));
            keyframe->mnId = id;
            if(id) { keyframe->mPrevKF = keyframes.back().get(); keyframes.back()->mNextKF = keyframe.get(); }
            keyframe->SetGlobalPosePrior(prior);
            map.AddKeyFrame(keyframe.get());
            keyframes.push_back(std::move(keyframe)); frames.push_back(std::move(frame));
        }
        Optimizer::FullInertialBA(&map, 15);
        double maximum_error = 0;
        for(int id = 0; id < 4; ++id) {
            const double error = (keyframes[id]->GetPoseInverse().matrix() - Truth(id).matrix()).norm();
            maximum_error = std::max(maximum_error, error);
            Require(error < .003, "native joint BA did not follow stored raw pixels");
        }
        // The same pixel-only constraints must survive both native loop
        // graph parameterizations; no PnP pose is available as a substitute.
        const LoopClosing::KeyFrameAndPose emptyPoses;
        const std::map<KeyFrame*, std::set<KeyFrame*>> emptyConnections;
        for(int mode = 0; mode < 2; ++mode) {
            for(int id = 0; id < 4; ++id) keyframes[id]->SetPose(Sophus::SE3f(
                Sophus::SO3f::exp(Eigen::Vector3f(0, 0, .03f)),
                Truth(id).translation() + Eigen::Vector3f(.08f, -.04f, .02f)).inverse());
            if(mode == 0) Optimizer::OptimizeEssentialGraph(&map, keyframes[0].get(), keyframes[3].get(),
                emptyPoses, emptyPoses, emptyConnections, true);
            else Optimizer::OptimizeEssentialGraph4DoF(&map, keyframes[0].get(), keyframes[3].get(),
                emptyPoses, emptyPoses, emptyConnections);
            for(int id = 0; id < 4; ++id)
                Require((keyframes[id]->GetPoseInverse().matrix() - Truth(id).matrix()).norm() < .003,
                        "loop graph dropped pixel-only map constraints");
        }
        // A real solve must stabilize its pixel mask and commit despite raw
        // archived correspondences that become outliers during joint BA.
        std::vector<GlobalPosePrior> cleanPriors;
        for(int id = 0; id < 4; ++id) {
            GlobalPosePrior raw;
            Require(keyframes[id]->GetGlobalPosePrior(&raw), "missing pixel archive");
            cleanPriors.push_back(raw);
            for(int feature = 27; feature < 30; ++feature)
                raw.observations[feature].pixel += Eigen::Vector2f(120, -100);
            keyframes[id]->SetGlobalPosePrior(raw);
            keyframes[id]->SetPose(Sophus::SE3f(Sophus::SO3f(),
                Truth(id).translation() + Eigen::Vector3f(.05f, -.02f, .01f)).inverse());
        }
        const int beforeOutlierSolve = map.GetMapChangeIndex();
        Optimizer::FullInertialBA(&map, 15);
        Require(map.GetMapChangeIndex() > beforeOutlierSolve,
                "native BA rejected a solvable final outlier mask");
        double outlier_error = 0;
        for(int id = 0; id < 4; ++id) {
            outlier_error = std::max(outlier_error, static_cast<double>(
                (keyframes[id]->GetPoseInverse().matrix() - Truth(id).matrix()).norm()));
            GlobalPosePrior archived;
            Require(keyframes[id]->GetGlobalPosePrior(&archived) &&
                    archived.observations.size() == 30 &&
                    (archived.observations[29].pixel - cleanPriors[id].observations[29].pixel).norm() > 100,
                    "native BA altered raw rejected measurements");
            keyframes[id]->SetGlobalPosePrior(cleanPriors[id]);
        }
        Require(outlier_error < .003, "native BA outliers corrupted accepted poses");
        std::cout << "native_BA_outlier_pose_error=" << outlier_error << '\n';
        GlobalPosePrior prior;
        Require(keyframes[2]->GetGlobalPosePrior(&prior), "BA lost stored observation");
        const auto raw_point = prior.observations[0].world_point.eval();
        const uint64_t original_revision = map.GetCoordinateRevisionEpoch();
        {
            std::lock_guard<std::mutex> lock(map.mMutexMapUpdate);
            map.InformCoordinateRevision();
        }
        Require(map.IsSameWorldRevision(original_revision) && keyframes[2]->GetGlobalPosePrior(&prior) &&
                (prior.observations[0].world_point - raw_point).norm() == 0,
                "same-world correction invalidated raw map evidence");
        const Sophus::SE3f relation(Sophus::SO3f::exp(Eigen::Vector3f(.1f, -.2f, .3f)),
                                    Eigen::Vector3f(1, -2, .4f));
        const Sophus::SE3f old_pose = keyframes[2]->GetPose();
        {
            std::lock_guard<std::mutex> lock(map.mMutexMapUpdate);
            Require(map.UpdateMapReprojectionAlignment("metric-map", relation), "shared relation was not committed");
        }
        Require(keyframes[2]->GetGlobalPosePrior(&prior) &&
                (prior.observations[0].world_point - relation*raw_point).norm() < 2e-6 &&
                (keyframes[2]->GetPose().matrix() - old_pose.matrix()).norm() == 0,
                "alignment sync moved native poses or used inconsistent map points");
        const uint64_t before_world_change = map.GetCoordinateRevisionEpoch();
        {
            std::lock_guard<std::mutex> lock(map.mMutexMapUpdate);
            map.ApplyScaledRotation(relation, 1.1f, true);
        }
        Require(!map.IsSameWorldRevision(before_world_change), "true world change did not invalidate backend segment");
        {
            std::lock_guard<std::mutex> lock(map.mMutexMapUpdate);
            map.UpdateMapReprojectionAlignment("metric-map", Sophus::SE3f(), {}, true);
        }
        Require(keyframes[2]->GetGlobalPosePrior(&prior) &&
                (prior.observations[0].world_point - raw_point).norm() < 3e-6 &&
                std::abs(prior.observations[0].position_sigma_m - .005f) < 1e-7f &&
                !map.IsExternalWorldInstalled(), "world/scale re-expression corrupted measurements or disabled native initialization");
        std::cout << "native_BA_maximum_pose_error=" << maximum_error << '\n';
        std::cout << "map_reprojection_native_ba_test: PASS\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "map_reprojection_native_ba_test: " << error.what() << '\n';
        return 1;
    }
}
