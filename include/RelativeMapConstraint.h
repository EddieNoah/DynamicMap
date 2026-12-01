#ifndef DYNAMICMAP_RELATIVE_MAP_CONSTRAINT_H
#define DYNAMICMAP_RELATIVE_MAP_CONSTRAINT_H

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/StdVector>
#include <sophus/se3.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ORB_SLAM3
{

// A relative constraint produced by two independently accepted prior-map
// observations.  It deliberately contains no map-to-SLAM transform: the
// pose factor is expressed between the two camera frames and can therefore
// be consumed by the local visual-inertial tracker in its own coordinate
// system.
//
// The pose follows the ORB-SLAM convention used by the optimizer:
// `previous_camera_from_current_camera` maps a point expressed in the current
// camera frame into the previous camera frame.  The residual used by the
// tracker is
//
//   log(Z_previous_from_current^-1 *
//       T_camera_previous_from_local *
//       T_local_from_camera_current).
//
// The information matrix uses the g2o ordering [rotation, translation], as
// does GlobalPosePrior.  The map metadata is for auditing and stale-measurement
// rejection only; it never binds the SLAM trajectory to the prior-map frame.
struct RelativeMapConstraint
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    static constexpr long long kInvalidFrameId = -1;
    static constexpr uint64_t kInvalidMapVersion =
        std::numeric_limits<uint64_t>::max();

    long long previous_frame_id = kInvalidFrameId;
    long long current_frame_id = kInvalidFrameId;
    // Local SLAM pose of the previous/anchor camera (T_Cprevious_L).  It is
    // a value snapshot captured before the next Track* call, so the factor
    // can be evaluated without estimating any map-to-local transform.
    Sophus::SE3f previous_camera_from_local = Sophus::SE3f();
    Sophus::SE3f previous_camera_from_current_camera = Sophus::SE3f();
    Eigen::Matrix<double, 6, 6> information =
        Eigen::Matrix<double, 6, 6>::Identity();
    // Well-validated endpoint matches can be trusted to correct accumulated
    // local drift even when their residual against the IMU prediction is
    // large.  Keep robust loss enabled by default; Tracker may disable it
    // only after both endpoint matches pass its stricter recovery gate.
    bool robust_kernel_enabled = true;

    // Quality metadata from the two prior-map pose solves.  It is retained
    // for diagnostics and for the tracker reliability gate; it is not used
    // as an absolute pose measurement.
    // Support of the two endpoint map solves.  Keeping both values is useful
    // for auditing a relative factor: a high-quality current solve must not
    // hide a weak anchor solve (or vice versa).
    int previous_inliers = 0;
    int current_inliers = 0;
    // Backward-compatible aggregate support used by older diagnostics.
    int inliers = 0;
    double previous_reprojection_rmse_px =
        std::numeric_limits<double>::quiet_NaN();
    double current_reprojection_rmse_px =
        std::numeric_limits<double>::quiet_NaN();
    double reprojection_rmse_px = std::numeric_limits<double>::quiet_NaN();
    // Local Atlas identity at which previous_camera_from_local was sampled.
    // These fields are metadata only; they never define a map-to-local pose.
    uint64_t local_map_id = kInvalidMapVersion;
    uint64_t local_coordinate_revision = kInvalidMapVersion;

    // A caller can use this generation to invalidate factors after a local
    // tracker reset or a visual-recovery boundary.  Zero is a valid first
    // generation, so no sentinel semantics are assigned to this field.
    uint64_t source_generation = 0;
    bool valid = true;

    bool IsFinite() const
    {
        if(!valid || previous_frame_id < 0 || current_frame_id < 0 ||
           previous_frame_id == current_frame_id ||
           !previous_camera_from_local.matrix().allFinite() ||
           !previous_camera_from_current_camera.matrix().allFinite() ||
           !information.allFinite() || previous_inliers < 0 ||
           current_inliers < 0 || inliers < 0 ||
           (inliers > 0 && inliers > std::min(previous_inliers,
                                               current_inliers)) ||
           (!std::isnan(previous_reprojection_rmse_px) &&
            (!std::isfinite(previous_reprojection_rmse_px) ||
             previous_reprojection_rmse_px < 0.0)) ||
           (!std::isnan(current_reprojection_rmse_px) &&
            (!std::isfinite(current_reprojection_rmse_px) ||
             current_reprojection_rmse_px < 0.0)) ||
           (!std::isnan(reprojection_rmse_px) &&
            (!std::isfinite(reprojection_rmse_px) ||
             reprojection_rmse_px < 0.0)))
            return false;

        // A malformed information matrix must never reach a g2o/Eigen
        // factor.  Checking only the diagonal is insufficient: a symmetric
        // matrix can have positive diagonal entries and still be indefinite.
        // Reject such factors at the queue boundary instead of silently
        // dropping them while constructing the optimizer edge.
        const Eigen::Matrix<double, 6, 6> symmetricInformation =
            0.5 * (information + information.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(
            symmetricInformation);
        if(solver.info() != Eigen::Success ||
           !solver.eigenvalues().allFinite() ||
           solver.eigenvalues().minCoeff() <= 1e-9)
            return false;
        return true;
    }
};

} // namespace ORB_SLAM3

#endif // DYNAMICMAP_RELATIVE_MAP_CONSTRAINT_H
