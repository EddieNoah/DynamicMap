#ifndef ORB_SLAM3_POST_SCAN_ALIGNMENT_UNCERTAINTY_H
#define ORB_SLAM3_POST_SCAN_ALIGNMENT_UNCERTAINTY_H

#include "PostScanMapAlignmentAdapter.h"
#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <limits>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Conditional scan-end uncertainty approximation: independent isotropic
// point errors and fixed local/reference camera poses. This is not the joint
// Atlas posterior, and correlations between triangulated points are omitted.
class PostScanAlignmentUncertainty {
public:
    struct Result {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        bool valid = false;
        // Order [translation_m, rotation_rad], rotation about map_centroid.
        Eigen::Matrix<double,6,6> covariance =
            Eigen::Matrix<double,6,6>::Zero();
        Eigen::Vector3d map_centroid = Eigen::Vector3d::Zero();
        Eigen::Matrix3d residual_scatter_m2 = Eigen::Matrix3d::Zero();
        std::size_t paired_landmarks = 0;
        std::size_t unknown_source_sigmas = 0;
        std::size_t unknown_target_sigmas = 0;
        // Explicit conservative fallback for maps without point sigmas.
        double unknown_point_sigma_m = 0.05;

        // Largest propagated one-sigma position axis at this mapped point.
        // Returns infinity when the estimate or the point is invalid.
        double PositionSigma(const Eigen::Vector3d& mapped_position) const;
    };

    static bool Estimate(
        const VisualFeatureMap& source_snapshot,
        const VisualFeatureMap& prior_snapshot,
        const std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence>& correspondences,
        const std::vector<uint64_t>& verified_track_ids,
        const Eigen::Matrix4f& map_from_local,
        Result* result, std::string* error = nullptr);
};

} // namespace ORB_SLAM3
#endif
