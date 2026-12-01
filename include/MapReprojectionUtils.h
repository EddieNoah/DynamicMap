#ifndef DYNAMICMAP_MAP_REPROJECTION_UTILS_H
#define DYNAMICMAP_MAP_REPROJECTION_UTILS_H

#include "GlobalPosePrior.h"
#include "GeometricCamera.h"
#include <Eigen/Cholesky>
#include <algorithm>

namespace ORB_SLAM3 {
// Freeze this information at graph construction so optimization and objective
// acceptance use the same covariance. Include uncertain triangulated XYZ;
// a pixel match alone cannot make a new map point geometrically precise.
inline Eigen::Matrix2d MapReprojectionInformation(
    const GlobalMapObservation& observation, GeometricCamera* camera,
    const Eigen::Vector3d& camera_point)
{
    const double uncertainty = std::max(1e-3, static_cast<double>(
        camera->uncertainty2(observation.pixel.cast<double>())));
    Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity() *
        uncertainty / observation.information_weight;
    const double sigma = observation.position_sigma_m >= 0
        ? std::max(0.005, static_cast<double>(observation.position_sigma_m)) : 0.02;
    if(camera_point.allFinite() && camera_point.z() > 1e-6) {
        const Eigen::Matrix<double,2,3> jacobian = camera->projectJac(camera_point);
        if(jacobian.allFinite()) covariance += sigma * sigma * jacobian * jacobian.transpose();
    }
    return covariance.ldlt().solve(Eigen::Matrix2d::Identity());
}
} // namespace ORB_SLAM3
#endif
