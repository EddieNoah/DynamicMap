#ifndef ORB_SLAM3_GROUND_TRUTH_MAP_BUILDER_H
#define ORB_SLAM3_GROUND_TRUTH_MAP_BUILDER_H

#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <Eigen/StdVector>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Pixels supplied to the builder must be undistorted coordinates from
// KeyFrame::mvKeysUn. The intrinsics must describe that same pinhole image.
struct GroundTruthPinholeCamera {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
};

struct GroundTruthFeatureObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();

    // x_world = world_from_camera_rotation * x_camera +
    //           world_from_camera_translation
    Eigen::Matrix3d world_from_camera_rotation =
        Eigen::Matrix3d::Identity();
    Eigen::Vector3d world_from_camera_translation =
        Eigen::Vector3d::Zero();
    uint64_t keyframe_id = 0;
    double timestamp = -1.0;
};

using GroundTruthFeatureObservationVector = std::vector<
    GroundTruthFeatureObservation,
    Eigen::aligned_allocator<GroundTruthFeatureObservation>>;

struct GroundTruthLandmarkInput {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t map_point_id = 0;
    GroundTruthFeatureObservationVector observations;
};

using GroundTruthLandmarkInputVector = std::vector<
    GroundTruthLandmarkInput,
    Eigen::aligned_allocator<GroundTruthLandmarkInput>>;

struct GroundTruthMapBuilderConfig {
    std::size_t minimum_observations = 3;
    double minimum_parallax_deg = 1.5;
    double minimum_depth_m = 0.1;
    double maximum_depth_m = 80.0;
    double maximum_camera_distance_m = 80.0;
    double maximum_reprojection_rmse_px = 2.0;
    double maximum_reprojection_error_px = 4.0;

    int maximum_optimization_iterations = 15;
    double huber_delta_px = 2.0;
    double convergence_tolerance_m = 1e-6;
    double maximum_linear_condition_number = 1e8;

    // Pair hypotheses make the initial estimate robust to erroneous ORB-SLAM
    // associations. The widest-baseline pairs are evaluated first.
    std::size_t maximum_pair_hypotheses = 64;
};

enum class GroundTruthLandmarkRejection : uint8_t {
    NONE = 0,
    INVALID_INPUT = 1,
    INSUFFICIENT_OBSERVATIONS = 2,
    INSUFFICIENT_PARALLAX = 3,
    ILL_CONDITIONED_GEOMETRY = 4,
    INSUFFICIENT_INLIERS = 5,
    OPTIMIZATION_FAILED = 6,
    DEPTH_OUT_OF_RANGE = 7,
    DISTANCE_OUT_OF_RANGE = 8,
    REPROJECTION_ERROR = 9
};

const char* GroundTruthLandmarkRejectionName(
    GroundTruthLandmarkRejection rejection);

struct GroundTruthLandmarkDiagnostics {
    bool accepted = false;
    GroundTruthLandmarkRejection rejection =
        GroundTruthLandmarkRejection::INVALID_INPUT;
    std::size_t input_observations = 0;
    std::size_t valid_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t inlier_observations = 0;
    std::size_t outlier_observations = 0;
    std::size_t pair_hypotheses_tested = 0;
    int optimization_iterations = 0;
    bool optimization_converged = false;

    double maximum_parallax_deg = 0.0;
    double linear_condition_number = -1.0;
    // Approximate 3-D point sigma from the final inlier reprojection Hessian,
    // assuming one-pixel image measurement noise. Unknown when geometry is
    // not accepted or the covariance cannot be estimated.
    double triangulation_position_sigma_m = -1.0;
    double initial_reprojection_rmse_px = -1.0;
    double final_reprojection_rmse_px = -1.0;
    double maximum_reprojection_error_px = -1.0;
    double minimum_depth_m = -1.0;
    double maximum_depth_m = -1.0;
    double maximum_camera_distance_m = -1.0;
};

struct GroundTruthLandmarkResult {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    uint64_t map_point_id = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    // Indices refer to GroundTruthLandmarkInput::observations.
    std::vector<std::size_t> inlier_observation_indices;
    GroundTruthLandmarkDiagnostics diagnostics;
};

using GroundTruthLandmarkResultVector = std::vector<
    GroundTruthLandmarkResult,
    Eigen::aligned_allocator<GroundTruthLandmarkResult>>;
using GroundTruthPositionVector = std::vector<
    Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>;

struct GroundTruthMapBuildReport {
    std::size_t input_landmarks = 0;
    std::size_t accepted_landmarks = 0;
    std::size_t rejected_landmarks = 0;
    std::size_t rejected_invalid_input = 0;
    std::size_t rejected_insufficient_observations = 0;
    std::size_t rejected_insufficient_parallax = 0;
    std::size_t rejected_ill_conditioned_geometry = 0;
    std::size_t rejected_insufficient_inliers = 0;
    std::size_t rejected_optimization_failed = 0;
    std::size_t rejected_depth_out_of_range = 0;
    std::size_t rejected_distance_out_of_range = 0;
    std::size_t rejected_reprojection_error = 0;

    std::size_t input_observations = 0;
    std::size_t valid_observations = 0;
    std::size_t invalid_observations = 0;
    std::size_t inlier_observations = 0;
    std::size_t outlier_observations = 0;
    double mean_reprojection_rmse_px = -1.0;
    double p95_reprojection_rmse_px = -1.0;
    double maximum_reprojection_rmse_px = -1.0;
    double mean_triangulation_position_sigma_m = -1.0;
    double p95_triangulation_position_sigma_m = -1.0;
    double maximum_triangulation_position_sigma_m = -1.0;
};

struct GroundTruthMapBuildResult {
    // Accepted outputs are parallel and retain input landmark order.
    GroundTruthPositionVector positions;
    std::vector<uint64_t> map_point_ids;
    std::vector<std::size_t> accepted_input_indices;

    // One diagnostic entry is retained for every input landmark.
    GroundTruthLandmarkResultVector landmark_results;
    GroundTruthMapBuildReport report;
};

struct FixedPoseFeatureRefinementReport {
    std::size_t input_observations = 0;
    std::size_t input_tracks = 0;
    std::size_t refined_tracks = 0;
    std::size_t rejected_tracks = 0;
    std::size_t output_observations = 0;
    std::size_t rejected_observations = 0;
};

class GroundTruthMapBuilder {
public:
    explicit GroundTruthMapBuilder(
        GroundTruthMapBuilderConfig config = GroundTruthMapBuilderConfig());

    bool ReconstructLandmark(
        const GroundTruthPinholeCamera& camera,
        const GroundTruthLandmarkInput& input,
        GroundTruthLandmarkResult* result,
        std::string* error = nullptr) const;

    bool Build(const GroundTruthPinholeCamera& camera,
               const GroundTruthLandmarkInputVector& inputs,
               GroundTruthMapBuildResult* result,
               std::string* error = nullptr) const;

    // Re-triangulate tracked query observations while holding their aligned
    // map-frame camera poses fixed. Only robust inlier observations survive.
    bool RefineFeatureObservations(
        const GroundTruthPinholeCamera& camera,
        const VisualFeatureObservationVector& observations,
        VisualFeatureObservationVector* refined,
        FixedPoseFeatureRefinementReport* report = nullptr,
        std::string* error = nullptr) const;

    const GroundTruthMapBuilderConfig& Config() const { return mConfig; }

private:
    GroundTruthMapBuilderConfig mConfig;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_GROUND_TRUTH_MAP_BUILDER_H
