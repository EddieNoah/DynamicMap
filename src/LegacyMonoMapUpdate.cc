#include "LegacyMonoMapUpdate.h"

#include "BeliefMap.h"
#include "CameraModels/GeometricCamera.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"
#include "PostScanLocalMapSnapshot.h"
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ORB_SLAM3 {
namespace {

bool Reject(LegacyMonoMapUpdate::Result* result, std::string* error,
            const std::string& reason) {
    if (result) result->rejection_reason = reason;
    if (error) *error = reason;
    return false;
}

bool UsableDescriptor(const cv::Mat& descriptor) {
    return descriptor.type() == CV_8U && descriptor.total() == 32;
}

uint32_t SourceId(const std::string& robot) {
    uint32_t hash = 2166136261u;
    for (const unsigned char ch : robot) {
        hash ^= ch;
        hash *= 16777619u;
    }
    return hash;
}

bool ValidObservation(const PostScanLocalMapSnapshot::Observation& observation,
                      const Eigen::Vector3f& position, float maximum_error,
                      bool require_descriptor = true) {
    if ((require_descriptor && !UsableDescriptor(observation.descriptor)) ||
        !observation.camera_from_local.allFinite() ||
        !observation.pixel.allFinite() || !std::isfinite(observation.timestamp) ||
        observation.timestamp < 0.0 || !std::isfinite(observation.fx) ||
        !std::isfinite(observation.fy) || observation.fx <= 0.0f ||
        observation.fy <= 0.0f || !std::isfinite(observation.cx) ||
        !std::isfinite(observation.cy) || !std::isfinite(observation.inverse_sigma2) ||
        observation.inverse_sigma2 <= 0.0f) return false;
    const Eigen::Matrix3f rotation = observation.camera_from_local.block<3,3>(0,0);
    if ((rotation.transpose()*rotation-Eigen::Matrix3f::Identity()).norm() > 1.e-3f ||
        std::abs(rotation.determinant()-1.f) > 1.e-3f ||
        (observation.camera_from_local.row(3)-Eigen::RowVector4f(0,0,0,1)).norm() > 1.e-4f)
        return false;
    const Eigen::Vector3f camera_point =
        observation.camera_from_local.block<3,3>(0,0) * position +
        observation.camera_from_local.block<3,1>(0,3);
    if (!camera_point.allFinite() || camera_point.z() <= 1.0e-4f) return false;
    const Eigen::Vector2f pixel(
        observation.fx * camera_point.x() / camera_point.z() + observation.cx,
        observation.fy * camera_point.y() / camera_point.z() + observation.cy);
    return pixel.allFinite() && (pixel - observation.pixel).squaredNorm() *
        observation.inverse_sigma2 <= maximum_error * maximum_error;
}

// Map's destructor does not own MapPoints. Keep explicit point ownership for
// these temporary registration containers and never add observations to them.
struct RegistrationMap {
    Map map;
    std::vector<std::unique_ptr<MapPoint>> points;

    void Add(const Eigen::Vector3f& position, const cv::Mat& descriptor) {
        std::unique_ptr<MapPoint> point(new MapPoint(position, nullptr, &map));
        if (UsableDescriptor(descriptor))
            point->SetDescriptor(descriptor.reshape(1,1).clone());
        map.AddMapPoint(point.get());
        points.push_back(std::move(point));
    }
};

bool MakeKeyframeView(KeyFrame* keyframe, Map* final_map,
                      const Eigen::Matrix4f& local_from_map,
                      const LegacyMonoMapUpdate::Config& config,
                      const std::unordered_set<uint64_t>& supported_landmarks,
                      ObservationDelta::KeyFrameView* output) {
    if (!keyframe || keyframe->isBad() || keyframe->GetMap() != final_map ||
        !keyframe->mpCamera ||
        keyframe->mpCamera->GetType() != GeometricCamera::CAM_PINHOLE ||
        keyframe->mpCamera->size() < 4 || !output) return false;
    ObservationDelta::KeyFrameView view;
    view.frame_id = keyframe->mnFrameId;
    view.timestamp = keyframe->mTimeStamp;
    const Eigen::Matrix4f camera_from_local = keyframe->GetPose().matrix();
    view.T_global_to_camera = camera_from_local * local_from_map;
    if (!view.T_global_to_camera.allFinite()) return false;
    const Eigen::Matrix4f map_from_camera = view.T_global_to_camera.inverse();
    view.position_in_global = map_from_camera.block<3,1>(0,3);
    view.fx = keyframe->mpCamera->getParameter(0);
    view.fy = keyframe->mpCamera->getParameter(1);
    view.cx = keyframe->mpCamera->getParameter(2);
    view.cy = keyframe->mpCamera->getParameter(3);
    view.min_x = keyframe->mnMinX; view.max_x = keyframe->mnMaxX;
    view.min_y = keyframe->mnMinY; view.max_y = keyframe->mnMaxY;
    view.max_depth = config.observable_radius;
    if (!std::isfinite(view.fx) || !std::isfinite(view.fy) ||
        view.fx <= 0.0f || view.fy <= 0.0f ||
        view.max_x <= view.min_x || view.max_y <= view.min_y ||
        keyframe->mDescriptors.type() != CV_8U ||
        keyframe->mDescriptors.cols != 32) return false;
    view.has_pinhole_bounds = true;
    view.feature_grid_cols = std::max(1,keyframe->mnGridCols);
    view.feature_grid_rows = std::max(1,keyframe->mnGridRows);
    view.feature_grid_width_inv = view.feature_grid_cols / (view.max_x-view.min_x);
    view.feature_grid_height_inv = view.feature_grid_rows / (view.max_y-view.min_y);
    view.feature_grid.resize(view.feature_grid_cols * view.feature_grid_rows);
    const auto map_points = keyframe->GetMapPointMatches();
    const std::size_t count = std::min(keyframe->mvKeysUn.size(),
        static_cast<std::size_t>(keyframe->mDescriptors.rows));
    for (std::size_t index = 0; index < count; ++index) {
        const auto& key = keyframe->mvKeysUn[index];
        if (!std::isfinite(key.pt.x) || !std::isfinite(key.pt.y) ||
            key.pt.x < view.min_x || key.pt.x >= view.max_x ||
            key.pt.y < view.min_y || key.pt.y >= view.max_y) continue;
        ObservationDelta::KeyFrameView::Feature feature;
        feature.x = key.pt.x; feature.y = key.pt.y;
        feature.descriptor = keyframe->mDescriptors.row(static_cast<int>(index)).clone();
        MapPoint* point = index < map_points.size() ? map_points[index] : nullptr;
        if (point && !point->isBad() && point->GetMap() == final_map &&
            supported_landmarks.count(point->mnId)) {
            const Eigen::Vector3f camera_point =
                camera_from_local.block<3,3>(0,0) * point->GetWorldPos() +
                camera_from_local.block<3,1>(0,3);
            if (camera_point.allFinite() && camera_point.z() > 0.0f) {
                const Eigen::Vector2f projection(
                    view.fx * camera_point.x()/camera_point.z()+view.cx,
                    view.fy * camera_point.y()/camera_point.z()+view.cy);
                const float inverse_sigma2 = key.octave >= 0 &&
                    static_cast<std::size_t>(key.octave) < keyframe->mvInvLevelSigma2.size()
                    ? keyframe->mvInvLevelSigma2[key.octave] : 1.0f;
                if (projection.allFinite() && inverse_sigma2 > 0.0f &&
                    (projection-Eigen::Vector2f(feature.x,feature.y)).squaredNorm() *
                        inverse_sigma2 <= config.maximum_normalized_reprojection_error *
                            config.maximum_normalized_reprojection_error)
                    feature.landmark_depth = camera_point.z();
            }
        }
        const int column = static_cast<int>((feature.x-view.min_x)*view.feature_grid_width_inv);
        const int row = static_cast<int>((feature.y-view.min_y)*view.feature_grid_height_inv);
        if (column < 0 || column >= view.feature_grid_cols ||
            row < 0 || row >= view.feature_grid_rows) continue;
        view.feature_grid[row*view.feature_grid_cols+column].push_back(view.features.size());
        view.features.push_back(std::move(feature));
    }
    if (view.features.empty()) return false;
    *output = std::move(view);
    return true;
}

} // namespace

bool LegacyMonoMapUpdate::EvaluateLandmarkQuality(
    const PostScanLocalMapSnapshot::Landmark& landmark,
    const Config& config, LandmarkQuality* quality) {
    if (!quality) return false;
    *quality = LandmarkQuality();
    auto reject = [&](const char* reason) {
        quality->rejection_reason = reason;
        return false;
    };
    if (!landmark.position.allFinite() || config.minimum_keyframe_observations < 2 ||
        !std::isfinite(config.minimum_parallax_deg) || config.minimum_parallax_deg <= 0.f ||
        config.minimum_parallax_deg >= 90.f ||
        !std::isfinite(config.maximum_position_sigma_m) || config.maximum_position_sigma_m <= 0.f ||
        !std::isfinite(config.maximum_normalized_reprojection_error) ||
        config.maximum_normalized_reprojection_error <= 0.f)
        return reject("invalid_geometry");

    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> rays;
    std::set<uint64_t> keyframes;
    for (const auto& observation : landmark.observations) {
        if (observation.camera_side != 0 ||
            !ValidObservation(observation, landmark.position,
                config.maximum_normalized_reprojection_error, false) ||
            !keyframes.insert(observation.keyframe_id).second) continue;
        const Eigen::Matrix3d rotation =
            observation.camera_from_local.block<3,3>(0,0).cast<double>();
        const Eigen::Vector3d translation =
            observation.camera_from_local.block<3,1>(0,3).cast<double>();
        const Eigen::Vector3d camera_point = rotation*landmark.position.cast<double>()+translation;
        const Eigen::Vector3d center = -rotation.transpose()*translation;
        rays.push_back((landmark.position.cast<double>()-center).normalized());
        const double inverse_z = 1.0/camera_point.z();
        Eigen::Matrix<double,2,3> projection;
        projection << observation.fx*inverse_z, 0,
            -observation.fx*camera_point.x()*inverse_z*inverse_z,
            0, observation.fy*inverse_z,
            -observation.fy*camera_point.y()*inverse_z*inverse_z;
        const Eigen::Matrix<double,2,3> jacobian = projection*rotation;
        information += observation.inverse_sigma2*jacobian.transpose()*jacobian;
    }
    quality->valid_keyframes = keyframes.size();
    if (keyframes.size() < config.minimum_keyframe_observations)
        return reject("insufficient_observations");
    double minimum_cosine = 1.0;
    for (std::size_t first = 0; first < rays.size(); ++first)
        for (std::size_t second = first+1; second < rays.size(); ++second)
            minimum_cosine = std::min(minimum_cosine, rays[first].dot(rays[second]));
    quality->maximum_parallax_deg = static_cast<float>(
        std::acos(std::max(-1.0, std::min(1.0, minimum_cosine)))*180.0/std::acos(-1.0));
    if (quality->maximum_parallax_deg < config.minimum_parallax_deg)
        return reject("insufficient_parallax");
    if (!information.allFinite()) return reject("position_uncertainty");
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(information);
    if (spectrum.info() != Eigen::Success || spectrum.eigenvalues().maxCoeff() <= 0.0 ||
        spectrum.eigenvalues().minCoeff() <= 1.e-12*spectrum.eigenvalues().maxCoeff())
        return reject("position_uncertainty");
    const double sigma = std::sqrt(spectrum.eigenvalues().cwiseInverse().sum()/3.0);
    quality->position_sigma_m = static_cast<float>(sigma);
    if (!std::isfinite(sigma) || sigma > config.maximum_position_sigma_m)
        return reject("position_uncertainty");
    quality->accepted = true;
    return true;
}

bool LegacyMonoMapUpdate::Build(Map* final_map,
    const VisualFeatureMap& immutable_prior, const BeliefMap* belief,
    const Config& config, Result* result, std::string* error) {
    if (!result) return Reject(nullptr,error,"null legacy whole-map update result");
    *result = Result();
    if (!final_map || final_map->IsBad() || immutable_prior.Empty())
        return Reject(result,error,"invalid final SLAM map or empty prior");
    if (!std::isfinite(config.voxel_size) || config.voxel_size <= 0.0f ||
        !std::isfinite(config.observable_radius) || config.observable_radius <= 0.0f ||
        !std::isfinite(config.maximum_normalized_reprojection_error) ||
        config.maximum_normalized_reprojection_error <= 0.0f ||
        !std::isfinite(config.minimum_parallax_deg) || config.minimum_parallax_deg <= 0.f ||
        config.minimum_parallax_deg >= 90.f ||
        !std::isfinite(config.maximum_position_sigma_m) || config.maximum_position_sigma_m <= 0.f ||
        config.minimum_keyframe_observations < 2 || config.minimum_ransac_inliers < 3 ||
        !std::isfinite(config.maximum_icp_fitness_m2) || config.maximum_icp_fitness_m2 < 0.0f ||
        !std::isfinite(config.minimum_voxel_overlap) || config.minimum_voxel_overlap < 0.0f ||
        config.minimum_voxel_overlap > 1.0f)
        return Reject(result,error,"invalid legacy whole-map update configuration");
    if (config.metric_alignment && final_map->IsInertial() && !final_map->isImuInitialized())
        return Reject(result,error,"inertial map has not established metric scale");

    auto source_points = final_map->GetAllMapPoints();
    std::sort(source_points.begin(),source_points.end(),[](MapPoint* first,MapPoint* second) {
        if (!first || !second) return first != nullptr;
        return first->mnId < second->mnId;
    });
    RegistrationMap source, target;
    std::unordered_map<uint64_t, LandmarkQuality> quality_by_id;
    for (MapPoint* point : source_points) {
        if (!point || point->isBad() || point->GetMap() != final_map) continue;
        const Eigen::Vector3f position = point->GetWorldPos();
        if (!position.allFinite()) continue;
        ++result->final_map_points;
        PostScanLocalMapSnapshot::Landmark landmark;
        LandmarkQuality quality;
        if (!PostScanLocalMapSnapshot::CaptureLandmark(point,&landmark,false,nullptr) ||
            !EvaluateLandmarkQuality(landmark,config,&quality)) {
            ++result->rejected_landmarks;
            if (quality.rejection_reason == "insufficient_observations")
                ++result->rejected_insufficient_observations;
            else if (quality.rejection_reason == "insufficient_parallax")
                ++result->rejected_insufficient_parallax;
            else if (quality.rejection_reason == "position_uncertainty")
                ++result->rejected_position_uncertainty;
            continue;
        }
        quality_by_id.emplace(point->mnId,quality);
        source.Add(position,point->GetDescriptor());
    }
    for (const VisualFeature& feature : immutable_prior.Features()) {
        if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
            !feature.position.allFinite() || !UsableDescriptor(feature.descriptor)) continue;
        target.Add(feature.position,feature.descriptor);
    }
    result->registration_source_points = source.points.size();
    result->prior_map_points = target.points.size();
    if (source.points.size() < 3 || target.points.size() < 3)
        return Reject(result,error,"insufficient whole-map registration points");

    MapUpdater updater;
    updater.SetMetricAlignment(config.metric_alignment);
    updater.SetIndexedFeatureMatching(true);
    const BeliefMap* registration_belief = belief &&
        std::abs(belief->VoxelSize()-config.voxel_size) <= 1.0e-5f ? belief : nullptr;
    float fitness = std::numeric_limits<float>::infinity();
    result->map_from_local = updater.ComputeAlignment(
        &source.map,&target.map,config.voxel_size,registration_belief,&fitness);
    result->alignment = updater.GetLastAlignmentDiagnostics();
    const auto& transform = result->map_from_local;
    const Eigen::Matrix3f rotation_scale = transform.block<3,3>(0,0);
    const float scale = std::cbrt(rotation_scale.determinant());
    const Eigen::Matrix3f rotation = rotation_scale / scale;
    const bool valid_transform = transform.allFinite() && std::isfinite(scale) &&
        scale > 0.0f && (transform.row(3)-Eigen::RowVector4f(0,0,0,1)).norm() < 1.0e-4f &&
        (rotation.transpose()*rotation-Eigen::Matrix3f::Identity()).norm() < 1.0e-3f &&
        std::abs(rotation.determinant()-1.0f) < 1.0e-3f &&
        (config.metric_alignment ? std::abs(scale-1.0f) < 1.0e-3f : scale >= 0.25f && scale <= 4.0f);
    if (!valid_transform || result->alignment.ransacInliers < config.minimum_ransac_inliers ||
        !std::isfinite(fitness) || fitness > config.maximum_icp_fitness_m2 ||
        !std::isfinite(result->alignment.selectedVoxelOverlap) ||
        result->alignment.selectedVoxelOverlap < config.minimum_voxel_overlap) {
        std::ostringstream reason;
        reason << "whole-map registration rejected: failed=";
        if (!valid_transform) reason << "invalid_transform;";
        if (result->alignment.ransacInliers < config.minimum_ransac_inliers)
            reason << "absolute_inliers;";
        if (!std::isfinite(fitness) || fitness > config.maximum_icp_fitness_m2)
            reason << "icp_fitness;";
        if (!std::isfinite(result->alignment.selectedVoxelOverlap) ||
            result->alignment.selectedVoxelOverlap < config.minimum_voxel_overlap)
            reason << "voxel_overlap;";
        reason << " inliers=" << result->alignment.ransacInliers
               << " min_inliers=" << config.minimum_ransac_inliers
               << " inlier_ratio=" << result->alignment.ransacInlierRatio
               << " fitness=" << fitness << " overlap=" << result->alignment.selectedVoxelOverlap
               << " scale=" << scale;
        return Reject(result,error,reason.str());
    }

    const Eigen::Matrix4f local_from_map = transform.inverse();
    const uint32_t source_id = SourceId(config.robot_id);
    std::unordered_set<uint64_t> supported_landmarks;
    auto keyframes = final_map->GetAllKeyFrames();
    std::unordered_map<uint64_t,KeyFrame*> keyframes_by_id;
    for (KeyFrame* keyframe : keyframes) {
        if (keyframe && !keyframe->isBad() && keyframe->GetMap() == final_map)
            keyframes_by_id.emplace(keyframe->mnId,keyframe);
    }
    for (MapPoint* point : source_points) {
        if (!point || point->isBad() || point->GetMap() != final_map) continue;
        const auto quality = quality_by_id.find(point->mnId);
        if (quality == quality_by_id.end()) continue;
        PostScanLocalMapSnapshot::Landmark landmark;
        if (!PostScanLocalMapSnapshot::CaptureLandmark(point,&landmark,true,nullptr) ||
            !landmark.position.allFinite()) {
            ++result->rejected_landmarks;
            continue;
        }
        std::set<uint64_t> usable_keyframes;
        std::vector<const PostScanLocalMapSnapshot::Observation*> observations;
        for (const auto& observation : landmark.observations) {
            if (observation.camera_side != 0 ||
                !ValidObservation(observation,landmark.position,
                    config.maximum_normalized_reprojection_error)) continue;
            if (usable_keyframes.insert(observation.keyframe_id).second)
                observations.push_back(&observation);
        }
        if (observations.size() < config.minimum_keyframe_observations) {
            ++result->rejected_landmarks;
            continue;
        }
        ++result->usable_landmarks;
        supported_landmarks.insert(landmark.id);
        const Eigen::Vector3f registered_position = MapUpdater::TransformPoint(landmark.position,transform);
        for (const auto* observation : observations) {
            if (observation->frame_id > static_cast<uint64_t>(std::numeric_limits<int>::max())) continue;
            VisualFeatureObservation output;
            output.position = registered_position;
            const Eigen::Matrix4f camera_from_map = observation->camera_from_local * local_from_map;
            const Eigen::Matrix4f map_from_camera = camera_from_map.inverse();
            output.camera_center = map_from_camera.block<3,1>(0,3);
            output.map_from_camera_rotation = map_from_camera.block<3,3>(0,0)/scale;
            output.pixel = observation->pixel;
            const auto native_keyframe = keyframes_by_id.find(observation->keyframe_id);
            if (native_keyframe != keyframes_by_id.end() && observation->feature_index >= 0 &&
                static_cast<std::size_t>(observation->feature_index) < native_keyframe->second->mvKeysUn.size())
                output.octave = native_keyframe->second->mvKeysUn[observation->feature_index].octave;
            output.inverse_sigma2 = observation->inverse_sigma2;
            output.descriptor = observation->descriptor.clone();
            output.timestamp = observation->timestamp;
            output.frame_index = static_cast<int>(observation->frame_id);
            output.source_id = source_id;
            output.track_id = landmark.id;
            output.triangulation_observations = static_cast<uint32_t>(observations.size());
            output.local_position_uncertainty_m = quality->second.position_sigma_m*scale;
            output.has_camera_center = true;
            output.has_projection_geometry = true;
            output.geometry_source = VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
            output.observation_origin = static_cast<uint8_t>(VisualObservationOrigin::POST_SCAN_MAP_REGISTRATION);
            result->observations.push_back(std::move(output));
        }
    }
    std::sort(keyframes.begin(),keyframes.end(),[](KeyFrame* first,KeyFrame* second) {
        if (!first || !second) return first != nullptr;
        return first->mnFrameId < second->mnFrameId;
    });
    for (KeyFrame* keyframe : keyframes) {
        ObservationDelta::KeyFrameView view;
        if (MakeKeyframeView(keyframe,final_map,local_from_map,config,supported_landmarks,&view))
            result->views.push_back(std::move(view));
    }
    if (result->observations.empty())
        return Reject(result,error,"whole-map registration has no supported final SLAM observations");
    result->accepted = true;
    if (error) error->clear();
    return true;
}

} // namespace ORB_SLAM3
