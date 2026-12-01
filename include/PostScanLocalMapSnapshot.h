#ifndef ORB_SLAM3_POST_SCAN_LOCAL_MAP_SNAPSHOT_H
#define ORB_SLAM3_POST_SCAN_LOCAL_MAP_SNAPSHOT_H

#include "VisualFeatureMap.h"

#include <Eigen/Core>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class Map;
class MapPoint;

// A value-only, final local-map snapshot for scan-end registration.  Camera
// poses remain fixed; any point refinement affects this snapshot alone.
class PostScanLocalMapSnapshot {
public:
    struct Observation {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t keyframe_id = 0;
        uint64_t frame_id = kInvalidVisualTrackId; // native Frame identity
        double timestamp = 0.0;
        int feature_index = -1; // row in native KF descriptor matrix
        int camera_side = 0; // 0: primary camera; 1: secondary camera
        Eigen::Matrix4f camera_from_local = Eigen::Matrix4f::Identity();
        Eigen::Vector2f pixel = Eigen::Vector2f::Zero(); // undistorted
        float fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
        float inverse_sigma2 = 1.0f;
        cv::Mat descriptor;
    };
    using ObservationVector = std::vector<Observation,
        Eigen::aligned_allocator<Observation>>;

    struct Landmark {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t id = kInvalidVisualTrackId;
        Eigen::Vector3f position = Eigen::Vector3f::Zero();
        cv::Mat descriptor;
        ObservationVector observations;
    };
    using LandmarkVector = std::vector<Landmark,
        Eigen::aligned_allocator<Landmark>>;

    struct Config {
        VisualLandmarkGeometryConfig geometry;
        std::size_t maximum_features = 100000;
        // sqrt(chi2_2D(0.95)); residuals include the KF octave variance.
        float maximum_normalized_reprojection_error = 2.4477468f;
        float minimum_inlier_ratio = 0.70f;
        bool refine_points = true;
        // Online pose correction can retain a point when every valid view
        // already passes the same pixel gate, avoiding unnecessary refits.
        bool refine_only_inconsistent_points = false;
        int refinement_iterations = 8;
    };

    struct Report {
        std::size_t input_landmarks = 0;
        std::size_t invalid_landmarks = 0;
        std::size_t invalid_observations = 0;
        std::size_t usable_keyframe_observations = 0;
        std::size_t rejected_insufficient_observations = 0;
        std::size_t rejected_reprojection = 0;
        std::size_t rejected_unobservable_depth = 0;
        std::size_t initially_inconsistent_landmarks = 0;
        std::size_t refined_landmarks = 0;
        std::size_t geometry_accepted_landmarks = 0;
        std::size_t output_landmarks = 0;
        std::size_t dropped_for_budget = 0;
        float input_normalized_reprojection_p50 = -1.0f;
        float input_normalized_reprojection_p95 = -1.0f;
        float output_normalized_reprojection_p50 = -1.0f;
        float output_normalized_reprojection_p95 = -1.0f;
        float output_position_sigma_p50_m = -1.0f;
        float output_position_sigma_p95_m = -1.0f;
        VisualLandmarkGeometryReport geometry;
    };

    // Call after mapping workers drain. No Atlas, KF or MapPoint is modified.
    // Capture includes actual final KF pixels/poses; unsupported camera
    // models are rejected rather than silently projected as pinhole.
    static bool Capture(Map* map, LandmarkVector* landmarks,
                        std::string* error = nullptr);
    // Capture actual observing KF geometry without modifying map objects.
    // Geometry-only capture avoids cloning descriptor banks during tracking.
    static bool CaptureLandmark(MapPoint* point, Landmark* landmark,
                                bool include_descriptors = true,
                                std::string* error = nullptr);
    // Fixed-pose multiview correction in the existing local frame. Descriptor
    // values are irrelevant; unsupported depth/geometry leaves output intact.
    static bool RefineLandmark(const Landmark& landmark, const Config& config,
                               Eigen::Vector3f* position,
                               std::string* error = nullptr);
    // Raw captured KF measurement evidence, including rows later rejected
    // by reprojection/geometry audits. Matrices are row-major CSV columns;
    // ORB descriptors use hexadecimal bytes. No Atlas object is modified.
    static bool SaveMeasurementsAtomic(const LandmarkVector& landmarks,
                                       const std::string& path,
                                       std::string* error = nullptr);
    static bool Build(Map* map, const Config& config,
                      VisualFeatureMap* output, Report* report = nullptr,
                      std::string* error = nullptr);
    // Deterministic value-only entry point for offline replay and validation.
    static bool Build(const LandmarkVector& landmarks, const Config& config,
                      VisualFeatureMap* output, Report* report = nullptr,
                      std::string* error = nullptr);
};

} // namespace ORB_SLAM3
#endif
