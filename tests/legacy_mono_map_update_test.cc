#include "LegacyMonoMapUpdate.h"
#include "CameraModels/Pinhole.h"
#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"

#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <memory>

using namespace ORB_SLAM3;

namespace {
bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

cv::Mat Descriptor(int seed) {
    cv::Mat output(1,32,CV_8U);
    cv::RNG random(static_cast<uint64_t>(seed)*982451653u+17u);
    random.fill(output,cv::RNG::UNIFORM,0,256);
    return output;
}

Eigen::Vector3f Position(int index) {
    if (index >= 40) {
        cv::RNG random(static_cast<uint64_t>(index)*32452843u+23u);
        // Irregular occupied cloud: descriptors may disagree while geometry aligns.
        const float x = random.uniform(-0.8f,0.8f);
        const float y = random.uniform(-0.5f,0.5f);
        const float z = random.uniform(3.0f,5.0f);
        return Eigen::Vector3f(x,y,z);
    }
    if (index >= 32)
        return Eigen::Vector3f(2.6f+0.08f*(index-32),0.15f*(index%4),6.0f);
    return Eigen::Vector3f(-0.8f+0.21f*(index%8),
                           -0.5f+0.24f*(index/8),
                           3.5f+0.1f*(index%3));
}

bool TestNativeFinalPointsAndVisibility(bool low_inlier_ratio = false) {
    const int point_count = low_inlier_ratio ? 200 : 43;
    auto native_position = [&](int index) {
        if (!low_inlier_ratio && index >= 40)
            return Eigen::Vector3f(0.25f,0.1f,index == 40 ? 13000.f : index == 41 ? 50.f : 20.f);
        return Position(index);
    };
    const int qualified_count = low_inlier_ratio ? 200 : 38;
    Map map;
    Pinhole camera({500.f,510.f,320.f,240.f});
    std::vector<std::unique_ptr<KeyFrame>> keyframes;
    std::vector<std::unique_ptr<MapPoint>> points;
    Frame::mnMinX = 0; Frame::mnMaxX = 640;
    Frame::mnMinY = 0; Frame::mnMaxY = 480;
    Frame::fx = 500; Frame::fy = 510; Frame::cx = 320; Frame::cy = 240;
    Frame::invfx = 1.f/500; Frame::invfy = 1.f/510;
    Frame::mfGridElementWidthInv = FRAME_GRID_COLS/640.f;
    Frame::mfGridElementHeightInv = FRAME_GRID_ROWS/480.f;
    for (int view = 0; view < 3; ++view) {
        Frame frame;
        frame.mnId = 10+10*view;
        frame.mTimeStamp = 0.3*view;
        frame.N = point_count;
        frame.Nleft = frame.Nright = -1;
        frame.mbf = frame.mb = frame.mThDepth = 0;
        frame.mpCamera = &camera; frame.mpCamera2 = nullptr;
        frame.mpORBvocabulary = nullptr;
        frame.mnScaleLevels = 1; frame.mfScaleFactor = 1; frame.mfLogScaleFactor = 0;
        frame.mvScaleFactors = frame.mvLevelSigma2 = frame.mvInvLevelSigma2 = {1};
        frame.mnDataset = 0;
        frame.mK_.setIdentity();
        frame.mvuRight.assign(point_count,-1); frame.mvDepth.assign(point_count,-1);
        frame.mvpMapPoints.resize(point_count,nullptr);
        frame.mDescriptors = cv::Mat(point_count,32,CV_8U);
        const Eigen::Vector3f translation(-0.2f*view,0,0);
        for (int index = 0; index < point_count; ++index) {
            const Eigen::Vector3f point = native_position(index)+translation;
            float x = 500*point.x()/point.z()+320;
            if (!low_inlier_ratio && index == 1) x += 100;
            frame.mvKeysUn.emplace_back(x,510*point.y()/point.z()+240,1);
            Descriptor(index).copyTo(frame.mDescriptors.row(index));
        }
        frame.mvKeys = frame.mvKeysUn;
        frame.SetPose(Sophus::SE3f(Eigen::Matrix3f::Identity(),translation));
        keyframes.emplace_back(new KeyFrame(frame,&map,nullptr));
        map.AddKeyFrame(keyframes.back().get());
    }
    VisualFeatureVector prior_features;
    Eigen::Matrix4f truth = Eigen::Matrix4f::Identity();
    truth.block<3,3>(0,0) = Eigen::AngleAxisf(0.13f,Eigen::Vector3f::UnitZ()).toRotationMatrix();
    truth.block<3,1>(0,3) = Eigen::Vector3f(0.4f,-0.2f,0.1f);
    for (int index = 0; index < point_count; ++index) {
        points.emplace_back(new MapPoint(native_position(index),keyframes.front().get(),&map));
        points.back()->SetDescriptor(Descriptor(index));
        map.AddMapPoint(points.back().get());
        const int observation_count = !low_inlier_ratio && index == 0 ? 1 : 3;
        for (int view = 0; view < observation_count; ++view) {
            points.back()->AddObservation(keyframes[view].get(),index);
            keyframes[view]->AddMapPoint(points.back().get(),index);
        }
        if (index < 32 || (low_inlier_ratio && index >= 40)) {
            VisualFeature prior;
            // Keep the same occupied target cloud, but deliberately permute
            // the descriptor associations on 160 points. Only 32 descriptor
            // pairs support the correct SE3; ICP still sees the actual cloud.
            const int target_index = index < 40 ? index : 40+(index-40+79)%160;
            prior.position = MapUpdater::TransformPoint(Position(target_index),truth);
            prior.descriptor = Descriptor(index);
            prior.observations = 3;
            prior_features.push_back(std::move(prior));
        }
    }
    VisualFeatureMap prior;
    std::string error;
    if (!Check(prior.SetFeatures(std::move(prior_features),&error),"build synthetic prior")) return false;
    const uint64_t original_fingerprint = prior.PrefixFingerprint(prior.Size());
    LegacyMonoMapUpdate::Config config;
    LegacyMonoMapUpdate::Result result;
    if (!Check(LegacyMonoMapUpdate::Build(&map,prior,nullptr,config,&result,&error),
               error.c_str())) return false;
    bool unchanged = prior.PrefixFingerprint(prior.Size()) == original_fingerprint;
    for (int index = 0; index < point_count; ++index)
        unchanged &= (points[index]->GetWorldPos()-native_position(index)).norm() == 0.0f;
    for (int view = 0; view < 3; ++view)
        unchanged &= (keyframes[view]->GetPose().translation()-Eigen::Vector3f(-0.2f*view,0,0)).norm() == 0.0f;
    bool observations_valid = true;
    for (const auto& observation : result.observations)
        observations_valid &= (low_inlier_ratio || (observation.track_id != points[0]->mnId &&
            observation.track_id != points[1]->mnId)) && observation.frame_index >= 10 &&
            observation.has_projection_geometry && observation.octave == 0 &&
            observation.triangulation_observations == 3 &&
            observation.local_position_uncertainty_m > 0 &&
            observation.local_position_uncertainty_m <= config.maximum_position_sigma_m;
    bool depth_present = true;
    for (const auto& view : result.views)
        depth_present &= view.frame_id >= 10 && view.timestamp >= 0 &&
            view.features.size() == static_cast<std::size_t>(point_count) && view.features[2].landmark_depth > 0 &&
            (low_inlier_ratio || (view.features[1].landmark_depth == 0 &&
                view.features[40].landmark_depth == 0 && view.features[41].landmark_depth == 0 &&
                view.features[42].landmark_depth == 0));
    if (low_inlier_ratio && !Check(result.alignment.ransacInlierRatio < 0.20f &&
            result.alignment.ransacInliers >= config.minimum_ransac_inliers,
            "enough absolute inliers and good ICP/overlap admit a low-ratio whole scan")) return false;
    if (low_inlier_ratio && !Check(result.alignment.selectedCandidate != 0 &&
            result.alignment.ransacInliers == 32 &&
            std::abs(result.alignment.ransacInlierRatio-32.f/192.f) < 1.e-6f,
            "admission diagnostics describe the final ICP-ranked candidate")) return false;
    LegacyMonoMapUpdate::Config insufficient_support = config;
    insufficient_support.minimum_ransac_inliers = point_count+1;
    LegacyMonoMapUpdate::Result rejected;
    if (!Check(!LegacyMonoMapUpdate::Build(&map,prior,nullptr,insufficient_support,&rejected,&error) &&
            rejected.rejection_reason.find("failed=absolute_inliers;") != std::string::npos &&
            rejected.observations.empty(),
            "absolute inlier floor still rejects without exporting fusion evidence")) return false;
    return Check(result.accepted && (result.map_from_local-truth).norm() < 1.e-3f,
                 "legacy whole-cloud SE3 recovers final map transform") &&
        Check(result.final_map_points == static_cast<std::size_t>(point_count) &&
                  result.registration_source_points == static_cast<std::size_t>(qualified_count) &&
                  result.prior_map_points == static_cast<std::size_t>(low_inlier_ratio ? 192 : 32) &&
                  result.usable_landmarks == static_cast<std::size_t>(qualified_count) &&
                  result.rejected_landmarks == static_cast<std::size_t>(point_count-qualified_count),
              "invalid depth is excluded from alignment, fusion and sparse visibility individually") &&
        Check(low_inlier_ratio || (result.rejected_insufficient_observations == 2 &&
                  result.rejected_insufficient_parallax == 2 && result.rejected_position_uncertainty == 1),
              "reprojection-perfect far and uncertain points are diagnosed without vetoing the map") &&
        Check(result.alignment.selectedIcpFitness < 1.e-4f,
              "new uncovered objects do not veto whole-map alignment fitness") &&
        Check(result.observations.size() == static_cast<std::size_t>(qualified_count*3) && observations_valid,
              "actual final KF identities and descriptors are exported without reconstructing geometry") &&
        Check(result.views.size() == 3 && depth_present,
              "visibility carries all actual KF features and only consistent sparse depths") &&
        Check(unchanged,"registration and evidence extraction preserve native map and prior");
}

bool TestFixedPointGeometryQuality() {
    auto make_landmark = [](float depth, float baseline) {
        PostScanLocalMapSnapshot::Landmark point;
        point.position = Eigen::Vector3f(0.2f,0.1f,depth);
        for (int index = 0; index < 3; ++index) {
            PostScanLocalMapSnapshot::Observation observation;
            observation.keyframe_id = index;
            observation.timestamp = index*0.3;
            observation.fx = observation.fy = 500;
            observation.cx = 320; observation.cy = 240;
            observation.camera_from_local(0,3) = -baseline*index/2;
            const Eigen::Vector3f camera_point = point.position+
                observation.camera_from_local.block<3,1>(0,3);
            observation.pixel = Eigen::Vector2f(500*camera_point.x()/depth+320,
                                                500*camera_point.y()/depth+240);
            point.observations.push_back(observation);
        }
        return point;
    };
    LegacyMonoMapUpdate::Config config;
    LegacyMonoMapUpdate::LandmarkQuality quality;
    const auto good = make_landmark(4.f,0.4f);
    if (!Check(LegacyMonoMapUpdate::EvaluateLandmarkQuality(good,config,&quality) &&
        quality.position_sigma_m > 0 && quality.position_sigma_m < 0.1f,
        "observed fixed native point gets a finite pixel-noise uncertainty")) return false;
    const float original_sigma = quality.position_sigma_m;
    auto duplicate = good;
    duplicate.observations.insert(duplicate.observations.end(),good.observations.begin(),good.observations.end());
    if (!Check(LegacyMonoMapUpdate::EvaluateLandmarkQuality(duplicate,config,&quality) &&
        quality.valid_keyframes == 3 && std::abs(quality.position_sigma_m-original_sigma) < 1.e-6f,
        "duplicate KF evidence does not artificially improve uncertainty")) return false;
    auto shifted = good;
    Eigen::Matrix4f gauge = Eigen::Matrix4f::Identity();
    gauge.block<3,3>(0,0) = Eigen::AngleAxisf(0.4f,Eigen::Vector3f::UnitY()).toRotationMatrix();
    gauge.block<3,1>(0,3) = Eigen::Vector3f(100,20,-30);
    shifted.position = MapUpdater::TransformPoint(good.position,gauge);
    for (auto& observation : shifted.observations)
        observation.camera_from_local = (observation.camera_from_local*gauge.inverse()).eval();
    if (!Check(LegacyMonoMapUpdate::EvaluateLandmarkQuality(shifted,config,&quality) &&
        std::abs(quality.position_sigma_m-original_sigma) < 1.e-4f,
        "quality is rigid-gauge invariant and does not require proximity to the old map")) return false;
    const auto far = make_landmark(13000.f,0.4f);
    if (!Check(!LegacyMonoMapUpdate::EvaluateLandmarkQuality(far,config,&quality) &&
        quality.rejection_reason == "insufficient_parallax",
        "kilometre-scale point with zero reprojection residual still fails depth support")) return false;
    const auto uncertain = make_landmark(20.f,0.4f);
    if (!Check(!LegacyMonoMapUpdate::EvaluateLandmarkQuality(uncertain,config,&quality) &&
        quality.rejection_reason == "position_uncertainty" &&
        quality.maximum_parallax_deg > config.minimum_parallax_deg,
        "adequate angular parallax alone cannot hide excessive depth uncertainty")) return false;
    const auto no_baseline = make_landmark(4.f,0.f);
    return Check(!LegacyMonoMapUpdate::EvaluateLandmarkQuality(no_baseline,config,&quality) &&
        quality.rejection_reason == "insufficient_parallax",
        "different KF identities at the same center cannot establish depth");
}

bool TestIndexedRegistrationAndRng() {
    Map source, target;
    std::vector<std::unique_ptr<MapPoint>> source_points, target_points;
    const Eigen::Vector3f shift(0.4f,-0.1f,0.2f);
    for (int index = 0; index < 640; ++index) {
        const Eigen::Vector3f position(-1.5f+0.15f*(index%20),
            -1.0f+0.2f*((index/20)%8),2.0f+0.3f*(index/160));
        source_points.emplace_back(new MapPoint(position,nullptr,&source));
        target_points.emplace_back(new MapPoint(position+shift,nullptr,&target));
        source_points.back()->SetDescriptor(Descriptor(index));
        target_points.back()->SetDescriptor(Descriptor(index));
        source.AddMapPoint(source_points.back().get());
        target.AddMapPoint(target_points.back().get());
    }
    MapUpdater updater;
    updater.SetMetricAlignment(true);
    updater.SetIndexedFeatureMatching(true);
    const uint64_t saved_random_state = cv::theRNG().state;
    float fitness;
    const Eigen::Matrix4f transform = updater.ComputeAlignment(&source,&target,0.05f,nullptr,&fitness);
    return Check((transform.block<3,1>(0,3)-shift).norm() < 1.e-3f &&
                  (transform.block<3,3>(0,0)-Eigen::Matrix3f::Identity()).norm() < 1.e-3f &&
                  fitness < 1.e-4f && updater.GetLastAlignmentDiagnostics().ransacInliers > 100,
                 "indexed descriptor proposals retain legacy verified registration") &&
        Check(cv::theRNG().state == saved_random_state,"indexed matching preserves external OpenCV RNG");
}
} // namespace

int main() {
    if (!TestFixedPointGeometryQuality() || !TestNativeFinalPointsAndVisibility() || !TestNativeFinalPointsAndVisibility(true) ||
        !TestIndexedRegistrationAndRng()) return 1;
    std::cout << "legacy_mono_map_update_test passed\n";
    return 0;
}
