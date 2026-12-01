#ifndef ORB_SLAM3_GLOBAL_POSE_PRIOR_H
#define ORB_SLAM3_GLOBAL_POSE_PRIOR_H

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <vector>
#include <sophus/se3.hpp>

#include <cstdint>
#include <cmath>
#include <limits>
#include <array>
#include <string>

namespace ORB_SLAM3
{

class Map;

// A persistent-map 2D-3D observation attached to one visual localization
// result. The point is fixed in the active map world. The pixel is expressed
// in the camera model used by the optimizer (undistorted for Pinhole), at the
// same image resolution. It is consumed alongside ordinary SLAM observations.
struct GlobalMapObservation
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3f world_point = Eigen::Vector3f::Zero();
    // Immutable persistent-map coordinates. world_point is only the current
    // representation used by single-frame tracking/legacy callers; native
    // joint BA consumes map_point through one shared map-to-world vertex.
    Eigen::Vector3f map_point = Eigen::Vector3f::Zero();
    float map_position_sigma_m = -1.0f;
    bool map_point_known = false;
    Eigen::Vector2f pixel = Eigen::Vector2f::Zero();
    float information_weight = 1.0f;
    // Isotropic map-point position uncertainty, in this world's metres.
    // -1 means unknown; the optimizer then uses its conservative default.
    float position_sigma_m = -1.0f;
    int camera_index = 0;
    // Index in the shared query/Frame feature array. -1 is retained for old
    // callers that did not preserve a feature identity.
    int query_feature_index = -1;
    // Stable index in the persistent VisualFeatureMap.  Unlike the query
    // index this identity survives the independent ORB extraction used by
    // the localizer and is used to keep one Atlas MapPoint alive across
    // frames.  -1 is retained for old callers.
    int feature_index = -1;
    // ORB pyramid level, or -1 when the query did not provide a valid level.
    int octave = -1;

    bool IsFinite() const
    {
        return world_point.allFinite() && pixel.allFinite() &&
               (!map_point_known || (map_point.allFinite() &&
                std::isfinite(map_position_sigma_m) && map_position_sigma_m >= -1.0f)) &&
               std::isfinite(information_weight) &&
               information_weight > 0.0f &&
               std::isfinite(position_sigma_m) && position_sigma_m >= -1.0f &&
               (camera_index == 0 || camera_index == 1) &&
               query_feature_index >= -1 && feature_index >= -1 &&
               octave >= -1;
    }
};

using GlobalMapObservationVector = std::vector<
    GlobalMapObservation,
    Eigen::aligned_allocator<GlobalMapObservation>>;

struct TrackingFactorSnapshot
{
    int edges = 0;
    int active_edges = 0;
    int degrees_of_freedom = 0;
    double chi2_per_dof = std::numeric_limits<double>::quiet_NaN();
    double robust_cost_per_dof = std::numeric_limits<double>::quiet_NaN();
    double pixel_rmse = std::numeric_limits<double>::quiet_NaN();
    double pose_gradient_norm = std::numeric_limits<double>::quiet_NaN();
    double auxiliary_gradient_norm = std::numeric_limits<double>::quiet_NaN();
    std::array<double, 6> pose_gradient{{0, 0, 0, 0, 0, 0}};
};

struct TrackingFactorDiagnostics
{
    TrackingFactorSnapshot before;
    TrackingFactorSnapshot after;
};

// Diagnostics for one frame optimization, from the seeded initial state to
// the optimizer result. Subsequent backend changes do not recompute these.
struct GlobalMapOptimizationStats
{
    // 0: none, 1: visual, 2: inertial last keyframe, 3: inertial last frame.
    int path = 0;
    int observations = 0;
    int duplicate_slam_observations = 0;
    double reprojection_before_px = std::numeric_limits<double>::quiet_NaN();
    double reprojection_after_px = std::numeric_limits<double>::quiet_NaN();
    double translation_delta_m = std::numeric_limits<double>::quiet_NaN();
    double rotation_delta_rad = std::numeric_limits<double>::quiet_NaN();
    TrackingFactorDiagnostics map_visual_factors;
    TrackingFactorDiagnostics local_visual_factors;
    // The local visual factor group includes both ordinary SLAM landmarks and
    // temporary landmarks injected from the persistent reference map. Keep
    // their residuals separate so a large combined error can be attributed.
    TrackingFactorDiagnostics ordinary_slam_point_visual_factors;
    TrackingFactorDiagnostics persistent_map_point_visual_factors;
    TrackingFactorDiagnostics external_pose_prior_factors;
    TrackingFactorDiagnostics inertial_factors;
    TrackingFactorDiagnostics bias_random_walk_factors;
    TrackingFactorDiagnostics marginalized_prior_factors;
    double map_local_gradient_cosine_before =
        std::numeric_limits<double>::quiet_NaN();
    double map_local_gradient_cosine_after =
        std::numeric_limits<double>::quiet_NaN();
    double map_inertial_gradient_cosine_before =
        std::numeric_limits<double>::quiet_NaN();
    double map_inertial_gradient_cosine_after =
        std::numeric_limits<double>::quiet_NaN();
};

// A one-shot absolute camera-pose measurement supplied by the external
// visual-localization stage.  Tcw is the usual ORB-SLAM convention
// (camera-from-world).  The world named by map_id/coordinate_revision must be
// the same world as the active Atlas when the measurement is consumed.
struct GlobalPosePrior
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Sophus::SE3f Tcw = Sophus::SE3f();
    // Information of e = log(Tcw_prior^-1 * Tcw_current), ordered as
    // [rotation, translation] (g2o order, not Sophus' tangent order).
    Eigen::Matrix<double, 6, 6> information =
        Eigen::Matrix<double, 6, 6>::Identity();
    // Reprojection quality of the map-supported association in pixels.  This
    // is measured before the SLAM optimizer runs and is used only to scale
    // the map-factor information; NaN keeps compatibility with older callers.
    double map_reprojection_rmse_px =
        std::numeric_limits<double>::quiet_NaN();

    // Optional bounds for the ordinary tracking consistency check. Negative
    // values keep the tracker's existing defaults. Recovery uses these
    // per-prior bounds when provided, then falls back to its environment
    // configured validation bound.
    double maximum_tracking_translation_delta_m = -1.0;
    double maximum_tracking_rotation_delta_rad = -1.0;

    // frame_id is an application-level frame number.  It is kept for
    // diagnostics and for callers that want to associate a prior with one
    // input image; ORB-SLAM's internal Frame::mnId need not be identical.
    long long frame_id = -1;

    // max() means "unbound".  Revision zero is a valid map revision, so it
    // cannot be used as the unbound sentinel.
    uint64_t map_id = std::numeric_limits<uint64_t>::max();
    uint64_t coordinate_revision = std::numeric_limits<uint64_t>::max();
    // Runtime identity only. A map ID can be reassigned during Atlas merge.
    // Keyframe-stored priors clear this pointer before storage.
    Map* map_instance = nullptr;

    bool valid = true;

    // Raw pixels alone are measurements in this mode. Tcw is bookkeeping,
    // never an additional PnP pose edge or a recovery/initialization command.
    bool observations_only = false;
    std::string observation_source_id;
    // Raw PnP estimate initializes the shared relation once; it is never a
    // pose factor and does not follow changes of the native world frame.
    Sophus::SE3f observation_camera_from_map;
    bool observation_camera_from_map_known = false;
    Sophus::SE3f observation_world_from_map;
    float observation_world_scale = 1.0f;

    // Optional persistent-map observations.  When present they are the
    // actual visual measurements used by the pose optimizer; the SE(3) pose
    // above remains a robust association prior and initialization aid.
    GlobalMapObservationVector observations;

    bool HasRawMapObservations() const
    {
        if(!observations_only || observation_source_id.empty() || observations.empty())
            return false;
        for(const auto& observation : observations)
            if(!observation.map_point_known) return false;
        return true;
    }

    // Refresh a representation without modifying the original XYZ/pixels.
    bool ExpressMapObservations(const Sophus::SE3f& world_from_map, float scale)
    {
        if(!HasRawMapObservations() || !world_from_map.matrix().allFinite() ||
           !std::isfinite(scale) || scale <= 0) return false;
        for(auto& observation : observations) {
            observation.world_point = scale * world_from_map.rotationMatrix() *
                observation.map_point + world_from_map.translation();
            observation.position_sigma_m = observation.map_position_sigma_m < 0
                ? -1.0f : scale * observation.map_position_sigma_m;
        }
        observation_world_from_map = world_from_map;
        observation_world_scale = scale;
        return true;
    }

    bool IsFinite() const
    {
        if(!valid || !Tcw.matrix().allFinite() || !information.allFinite() ||
           (observation_camera_from_map_known &&
            !observation_camera_from_map.matrix().allFinite()) ||
           !observation_world_from_map.matrix().allFinite() ||
           !std::isfinite(observation_world_scale) || observation_world_scale <= 0 ||
           (!std::isnan(map_reprojection_rmse_px) &&
            (!std::isfinite(map_reprojection_rmse_px) ||
             map_reprojection_rmse_px < 0.0)))
            return false;
        for(const GlobalMapObservation& observation : observations)
            if(!observation.IsFinite()) return false;
        return true;
    }

    bool HasMapBinding() const
    {
        return map_id != std::numeric_limits<uint64_t>::max();
    }

    bool HasRevisionBinding() const
    {
        return coordinate_revision != std::numeric_limits<uint64_t>::max();
    }

    // Change world coordinates: x_new = scale * R * x_old + t. This is a
    // representation change, not a new measurement or an optimization update.
    bool ApplyWorldSimilarity(const Sophus::SE3f& new_from_old, float scale)
    {
        if(!IsFinite() || !new_from_old.matrix().allFinite() ||
           !std::isfinite(scale) || scale <= 0.0f)
            return false;

        const Eigen::Matrix3d R = new_from_old.rotationMatrix().cast<double>();
        const Eigen::Vector3d t = new_from_old.translation().cast<double>();
        // e_new = Ad_[R,t] diag(I,scale*I) e_old. Preserve cross terms,
        // including the lever arm introduced by moving the world origin.
        Eigen::Matrix<double,6,6> old_from_new =
            Eigen::Matrix<double,6,6>::Zero();
        old_from_new.topLeftCorner<3,3>() = R.transpose();
        old_from_new.bottomRightCorner<3,3>() = R.transpose() / scale;
        old_from_new.bottomLeftCorner<3,3>() =
            -R.transpose() * Sophus::SO3d::hat(t) / scale;
        const Eigen::Matrix<double,6,6> transformed_information =
            old_from_new.transpose() * information * old_from_new;
        const Sophus::SE3f old_Twc = Tcw.inverse();
        const Sophus::SE3f new_Twc(
            new_from_old.rotationMatrix() * old_Twc.rotationMatrix(),
            scale * new_from_old.rotationMatrix() * old_Twc.translation() +
                new_from_old.translation());
        if(!new_Twc.matrix().allFinite() ||
           !transformed_information.allFinite())
            return false;
        Tcw = new_Twc.inverse();
        information = 0.5 * (transformed_information +
                             transformed_information.transpose());
        for(GlobalMapObservation& observation : observations)
        {
            observation.world_point = scale *
                new_from_old.rotationMatrix() * observation.world_point +
                new_from_old.translation();
            if(observation.position_sigma_m >= 0)
                observation.position_sigma_m *= scale;
        }
        observation_world_from_map = Sophus::SE3f(
            new_from_old.so3() * observation_world_from_map.so3(),
            scale * new_from_old.rotationMatrix() *
                observation_world_from_map.translation() + new_from_old.translation());
        observation_world_scale *= scale;
        return true;
    }
};

// Compare two camera-from-world poses through their camera centres and
// orientations in the shared world frame.  This gate is used before a normal
// tracking optimization accepts an external correction and after recovery
// optimization verifies the result.
inline bool GlobalPosePriorWithinPoseDelta(
    const GlobalPosePrior& prior,
    const Sophus::SE3f& camera_from_world,
    double maximum_translation,
    double maximum_rotation,
    double* translation_delta = nullptr,
    double* rotation_delta = nullptr)
{
    double translation = std::numeric_limits<double>::infinity();
    double rotation = std::numeric_limits<double>::infinity();
    if(prior.IsFinite() && camera_from_world.matrix().allFinite() &&
       std::isfinite(maximum_translation) && maximum_translation >= 0.0 &&
       std::isfinite(maximum_rotation) && maximum_rotation >= 0.0)
    {
        const Sophus::SE3f prior_world_from_camera = prior.Tcw.inverse();
        const Sophus::SE3f world_from_camera = camera_from_world.inverse();
        translation = static_cast<double>((
            prior_world_from_camera.translation() -
            world_from_camera.translation()).norm());
        const Sophus::SO3f relative_rotation =
            prior_world_from_camera.so3().inverse() *
            world_from_camera.so3();
        rotation = static_cast<double>(relative_rotation.log().norm());
    }

    if(translation_delta)
        *translation_delta = translation;
    if(rotation_delta)
        *rotation_delta = rotation;
    return std::isfinite(translation) && std::isfinite(rotation) &&
           translation <= maximum_translation &&
           rotation <= maximum_rotation;
}

} // namespace ORB_SLAM3

#endif // ORB_SLAM3_GLOBAL_POSE_PRIOR_H
