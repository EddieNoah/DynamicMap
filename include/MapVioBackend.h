#ifndef DYNAMICMAP_MAP_VIO_BACKEND_H
#define DYNAMICMAP_MAP_VIO_BACKEND_H

#include "ImuTypes.h"
#include "GlobalPosePrior.h"
#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ORB_SLAM3 {
class GeometricCamera;

// Measurement-level metric VIO backend. Its odometry world is independent of
// the persistent-map world. Trusted fixed-map pixels constrain the raw VI
// graph through one shared metric SE(3) odom_from_map. PnP initializes that
// relation; it is not counted as another pose measurement. Pose-only callers
// retain the legacy relative-factor path for controlled ablations.
class MapVioBackend {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    static constexpr uint64_t kInvalidId = std::numeric_limits<uint64_t>::max();

    struct State {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t frame_id = kInvalidId;
        double timestamp = -1.0;
        Sophus::SE3d odom_from_body;
        Eigen::Vector3d velocity_odom = Eigen::Vector3d::Zero();
        IMU::Bias bias;
    };
    struct LocalObservation {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        // Stable input-image feature identity, shared by both visual sources.
        // Never derive a relative-motion factor from exported pose differences.
        uint64_t measurement_id = kInvalidId;
        uint64_t landmark_id = kInvalidId;
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        Eigen::Vector3d initial_point_odom = Eigen::Vector3d::Zero();
        double inverse_variance = 1.0;
    };
    struct MapAnchor {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        // T_camera_map is used only for association gating/initial alignment
        // when observations are supplied, never as an extra pose factor.
        Sophus::SE3d camera_from_map;
        GlobalMapObservationVector observations;
        // Right-tangent covariance for Log(T_prior^-1 T), ordered
        // [rotation, translation], matching VisualLocalizer's PnP covariance.
        Eigen::Matrix<double, 6, 6> covariance =
            Eigen::Matrix<double, 6, 6>::Identity();
        int inliers = 0;
        double reprojection_rmse_px = std::numeric_limits<double>::quiet_NaN();
        // A map/version source label prevents differencing unrelated map
        // worlds. Empty is retained for legacy callers with one fixed map.
        std::string source_id;
    };
    using StateVector = std::vector<State, Eigen::aligned_allocator<State>>;
    using LocalObservations = std::vector<LocalObservation, Eigen::aligned_allocator<LocalObservation>>;
    struct OptimizedLandmark {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t landmark_id = kInvalidId;
        Eigen::Vector3d point_odom = Eigen::Vector3d::Zero();
    };

    struct FrameInput {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        State initial_state; // Gauge seed, and native initialization on deferred frames.
        bool metric_ready = false;
        // Native inertial BA maturity; this controls a solver trust region,
        // never supplies a second pose measurement. Legacy callers are mature.
        bool inertial_initialization_complete = true;
        // Exactly last accepted timestamp -> this timestamp, raw preintegration.
        // Copied privately; the backend never mutates the live tracker object.
        std::shared_ptr<IMU::Preintegrated> imu_from_previous;
        LocalObservations local_observations;
        bool has_map_anchor = false;
        MapAnchor map_anchor;
    };
    struct Config {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        IMU::Calib calibration;
        GeometricCamera* camera = nullptr; // Caller owns the calibrated camera.
        Eigen::Vector3d gravity_odom = Eigen::Vector3d(0, 0, -IMU::GRAVITY_VALUE);
        std::size_t window_size = 8;
        // Keep several independent map anchors in the active graph.  A
        // larger anchor set preserves long-baseline map-relative factors
        // while the pose/landmark state still slides through window_size.
        std::size_t maximum_active_anchors = 8;
        std::size_t maximum_landmarks = 256;
        int iterations = 8;
        // Zero keeps the regular iteration setting. The live Tracker uses a
        // cheaper propagation solve until a new independent map anchor arrives.
        int iterations_without_anchor = 0;
        bool incremental_graph = true;
        // Native tracking still runs each frame; retain every raw interval and
        // pixel while deferring only this extra solve. Anchors/startup force it.
        std::size_t solve_interval = 1;
        bool export_current_state_prior = false;
        bool control_startup_steps = false;
        double startup_maximum_translation_step_m = 0.15;
        double startup_maximum_rotation_step_rad = 0.05235987756; // 3 degrees.
        std::size_t startup_minimum_multiview_landmarks = 20;
        std::size_t startup_minimum_mature_frames = 5;
        bool trust_high_quality_relative_factors = false;
        bool map_reprojections = true;
        double visual_huber_delta = 2.44774683068;
        double visual_outlier_chi2 = 9.21034037198;
        double maximum_imu_interval_s = 1.0;
        int minimum_anchor_inliers = 20;
        std::size_t minimum_anchor_frame_gap = 8;
        double minimum_anchor_translation_m = 0.25;
        double minimum_anchor_rotation_rad = 0.13962634016; // 8 degrees.
        double maximum_anchor_translation_innovation_m = 4.0;
        double maximum_anchor_rotation_innovation_rad = 2.09439510239; // 120 degrees.
        double maximum_anchor_rmse_px = 3.5;
        double map_rotation_sigma_floor_rad = 0.01745329252; // 1 degree.
        double map_translation_sigma_floor_m = 0.05;
        double map_relative_huber_delta = 3.547;
        double initial_velocity_sigma_mps = 0.5;
        double initial_gyro_bias_sigma = 0.05;
        double initial_acc_bias_sigma = 0.2;
    };
    struct Result {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        State state;
        StateVector window_states;
        std::vector<OptimizedLandmark, Eigen::aligned_allocator<OptimizedLandmark>>
            window_landmarks;
        // Full history for this backend segment. States older than the active
        // window are retained at their final marginalized odometry estimate.
        // Reset starts a new segment and clears this history.
        StateVector history_states;
        uint64_t history_segment_id = 0;
        std::vector<Sophus::SE3d, Eigen::aligned_allocator<Sophus::SE3d>>
            history_camera_from_odom;
        Sophus::SE3d camera_from_odom;
        bool local_valid = false;
        // Populated by Tracker's public snapshot wrapper after a successful
        // live-state commit. A standalone diagnostic backend leaves it false.
        bool tracker_state_applied = false;
        bool optimization_performed = false;
        std::size_t pending_frames = 0;
        double solve_time_ms = 0.0;
        std::size_t graph_reused_vertices = 0;
        std::size_t graph_reused_factors = 0;
        double graph_update_time_ms = 0.0;
        bool map_anchor_accepted = false;
        bool map_alignment_valid = false;
        Sophus::SE3d odom_from_map;
        std::string map_source_id;
        std::size_t map_reprojection_factors = 0;
        std::size_t rejected_map_reprojections = 0;
        std::size_t current_map_reprojection_inliers = 0;
        double map_reprojection_rmse_px = std::numeric_limits<double>::quiet_NaN();
        struct FrameMapObservations {
            uint64_t frame_id = kInvalidId;
            // Map-world XYZ and final active pixels; native BA re-expresses
            // them through the same shared alignment, without a PnP edge.
            GlobalMapObservationVector observations;
        };
        std::vector<FrameMapObservations> window_map_observations;
        std::size_t map_relative_factors = 0;
        std::size_t rejected_map_anchors = 0;
        std::size_t local_visual_factors = 0;
        std::size_t unobservable_local_landmarks = 0;
        std::size_t imu_factors = 0;
        std::size_t duplicate_observations = 0;
        std::size_t recycled_single_view_landmarks = 0;
        std::size_t retired_multiview_landmarks = 0;
        std::size_t reopened_multiview_landmarks = 0;
        std::size_t retired_multiview_pixels = 0;
        std::size_t excluded_retired_multiview_pixels = 0;
        std::size_t skipped_retirement_multiview_landmarks = 0;
        std::size_t deferred_reopen_local_observations = 0;
        std::size_t track_prior_factors = 0;
        std::size_t track_prior_measurements = 0;
        std::size_t final_reclassified_local_observations = 0;
        std::size_t final_reclassification_passes = 0;
        std::size_t budget_rejected_local_observations = 0;
        std::size_t marginalized_frames = 0;
        std::size_t prior_dimension = 0;
        std::size_t prior_measurements = 0;
        double map_relative_rmse_m = std::numeric_limits<double>::quiet_NaN();
        // Robust measurement objective on the same final active factor set.
        double initial_cost = 0.0;
        double final_cost = 0.0;
        // Unrobustified chi-square is diagnostic, not the LM acceptance cost.
        double initial_raw_cost = 0.0;
        double final_raw_cost = 0.0;
        // A finite uphill LM proposal was shortened on the very same active
        // measurement set. Zero retains this Solve checkpoint, normally the
        // real IMU propagation (a prior-point retirement may rebuild Solve).
        // Physical, positive-depth, rank and marginal checks still
        // apply; this does not accept an uphill objective or add a pose prior.
        bool optimization_fallback = false;
        // Also reports startup trust-region shortening independently of the
        // cost-recovery flag above; all states and H/g use this accepted step.
        double optimization_step_scale = 1.0;
        bool startup_control_active = false;
        bool startup_step_limited = false;
        std::size_t startup_multiview_landmarks = 0;
        double startup_translation_limit_m = 0.0;
        double startup_rotation_limit_rad = 0.0;
        // Gaussian marginal for this exact result.state, in the Tracker's
        // [body rotation, body-local translation, world velocity, bg, ba]
        // tangent. It contains each raw measurement once.
        bool state_prior_valid = false;
        Eigen::Matrix<double, 15, 15> state_prior_information =
            Eigen::Matrix<double, 15, 15>::Zero();
        Eigen::Matrix<double, 15, 1> state_prior_gradient =
            Eigen::Matrix<double, 15, 1>::Zero();
    };

    explicit MapVioBackend(const Config& config);
    ~MapVioBackend();
    MapVioBackend(const MapVioBackend&) = delete;
    MapVioBackend& operator=(const MapVioBackend&) = delete;

    // Transactional: rejected input/optimization leaves the complete backend
    // state (including the measurement-backed Schur prior) unchanged.
    // `include_history=false` keeps per-frame operation bounded by the active
    // window. Call Snapshot(..., true) once at a segment boundary to materialize
    // the complete trajectory for export.
    bool Process(const FrameInput& input, Result* output,
                 std::string* error = nullptr, bool include_history = true);
    // Solve all queued raw observations before final export; no new input.
    bool Flush(Result* output, std::string* error = nullptr,
               bool include_history = true);
    bool Snapshot(Result* output, bool include_history = true) const;
    // Discards this segment and starts an empty one with a new segment ID.
    void Reset();
    // Sets the gravity vector in odometry-world coordinates before a segment
    // receives its first frame. Rejects updates after the segment has started.
    bool SetGravity(const Eigen::Vector3d& gravity_odom,
                    std::string* error = nullptr);
    // Same-world native BA/loop correction: re-seed estimates while keeping
    // all raw sources and Schur H/g. Reset/world-frame changes use Reset().
    bool Reseed(const StateVector& states,
                const std::vector<OptimizedLandmark, Eigen::aligned_allocator<OptimizedLandmark>>& points,
                std::string* error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
} // namespace ORB_SLAM3
#endif
