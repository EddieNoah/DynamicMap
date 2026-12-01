#ifndef ORB_SLAM3_FIXED_SCALE_IMU_INITIALIZER_H
#define ORB_SLAM3_FIXED_SCALE_IMU_INITIALIZER_H

#include "ImuTypes.h"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ORB_SLAM3 {
class KeyFrame;
class Map;

// Candidate-only inertial initialization in an already metric visual world.
// The caller holds Map::mMutexMapUpdate throughout Solve and the subsequent
// revision-checked commit. Solve does not acquire that lock or change live
// poses, velocities, biases or preintegration.
// Complete raw IMU samples must exist for every link ending at the newest
// usable keyframe. Success authorizes inertial state initialization only;
// the caller must not interpret it as having completed visual-inertial BA.
class FixedScaleImuInitializer {
public:
    struct Config {
        std::size_t minimum_keyframes = 5;
        std::size_t maximum_keyframes = 80;
        double minimum_duration = 1.0;
        double maximum_link_duration = 2.0;
        int iterations = 60;
        double gyro_bias_prior_sigma = 0.05;
        double acc_bias_prior_sigma = 0.5;
        Eigen::Vector3d gyro_bias_prior = Eigen::Vector3d::Zero();
        Eigen::Vector3d acc_bias_prior = Eigen::Vector3d::Zero();
        // Approximate fixed visual-pose uncertainty, explicitly added to the
        // inertial residual covariance instead of treating poses as exact.
        double fixed_position_sigma = 0.02;
        double fixed_rotation_sigma = 0.01;
        double maximum_gyro_bias_norm = 0.3;
        double maximum_acc_bias_norm = 2.5;
        double maximum_velocity_norm = 20.0;
        double maximum_whitened_rms = 5.0;
        double maximum_link_whitened_rms = 15.0;
        // Acceptance requires all eight bias/gravity dimensions to be
        // observable from IMU and fixed visual poses without bias priors.
        // Priors may stabilize optimization, but cannot authorize commit.
        double maximum_gravity_angle_std = 0.15; // radians, data-only uncertainty
        double maximum_data_gyro_bias_std = 0.1;
        double maximum_data_acc_bias_std = 1.0;
        double maximum_data_condition = 1e12;
        double maximum_posterior_condition = 1e12;
    };
    struct State {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        KeyFrame* keyframe = nullptr;
        unsigned long keyframe_id = 0;
        // Value copy of the solved keyframe's timestamp. This lets consumers
        // interpolate the returned inertial state without dereferencing a
        // live KeyFrame from another thread.
        double timestamp = std::numeric_limits<double>::quiet_NaN();
        Eigen::Vector3d velocity_map = Eigen::Vector3d::Zero();
        IMU::Bias bias;
    };
    struct Result {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Map* map = nullptr;
        unsigned long map_id = 0;
        std::uint64_t coordinate_revision = 0;
        Eigen::Vector3d gravity_map = Eigen::Vector3d::Zero();
        Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
        Eigen::Vector3d acc_bias = Eigen::Vector3d::Zero();
        std::vector<State, Eigen::aligned_allocator<State>> states;
    };
    struct Report {
        // Population and newest connected component are reported separately
        // so an early initialization rejection still explains which gate
        // failed. `keyframes`/`imu_links` retain their meaning as the actual
        // candidate window used by the solver.
        std::size_t map_keyframes = 0;
        std::size_t usable_keyframes = 0;
        std::size_t chain_keyframes = 0;
        std::size_t chain_imu_links = 0;
        unsigned long newest_keyframe_id = 0;
        std::string chain_end_reason;
        std::size_t keyframes = 0;
        std::size_t imu_links = 0;
        double duration = 0.0;
        double initial_cost = std::numeric_limits<double>::quiet_NaN();
        double final_cost = std::numeric_limits<double>::quiet_NaN();
        double inertial_chi2 = std::numeric_limits<double>::quiet_NaN();
        int residual_dimensions = 0;
        int nominal_degrees_of_freedom = 0;
        double whitened_rms = std::numeric_limits<double>::quiet_NaN();
        double maximum_link_whitened_rms = std::numeric_limits<double>::quiet_NaN();
        // Information after eliminating all velocity variables. Data-only
        // rank is reported separately from prior-regularized uncertainty.
        double data_minimum_eigenvalue = 0.0;
        int data_rank = 0;
        double data_condition = std::numeric_limits<double>::infinity();
        double data_gravity_angle_std = std::numeric_limits<double>::infinity();
        double data_gyro_bias_std = std::numeric_limits<double>::infinity();
        double data_acc_bias_std = std::numeric_limits<double>::infinity();
        double posterior_minimum_eigenvalue = 0.0;
        double posterior_condition = std::numeric_limits<double>::infinity();
        double gravity_angle_std = std::numeric_limits<double>::infinity();
        // Residual recomputed from raw IMU measurements at the final bias,
        // independently of the optimizer's first-order bias correction.
        double reintegrated_whitened_rms = std::numeric_limits<double>::quiet_NaN();
        bool uses_bias_priors = true;
        bool accepted = false;
        std::string reason;
    };
    static bool Solve(Map* map, const Config& config, Result* result,
                      Report* report = nullptr, std::string* error = nullptr);
};
} // namespace ORB_SLAM3
#endif
