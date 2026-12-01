#ifndef OBSERVATION_DELTA_H
#define OBSERVATION_DELTA_H

#include "MapUpdater.h"  // VoxelKey

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

enum ObservationEvidenceSource : uint8_t {
    EvidenceSparseMapPoint = 1u << 0,
    EvidenceSensorDepth    = 1u << 1,
    // A committed old voxel was tested directly against current RGB-D depth.
    EvidenceProjectedDepth = 1u << 2
};

// 客户端 → 服务端的传输单元
struct ObservationDelta {
    std::string robot_id;
    int64_t     ts_us            = 0;
    float       voxel_size       = 0.0f;

    // 客户端坐标系 → 主地图全局坐标系的最终变换（粗+ICP）
    Eigen::Matrix4f T_client_to_global = Eigen::Matrix4f::Identity();

    // 关键帧轨迹（已变换到 global），用于服务端构造可观测性掩码
    std::vector<Eigen::Vector3f> kf_positions_in_global;
    float observable_radius = 5.0f;

    // 单个关键帧的轻量视锥模型。T_global_to_camera 把 global 点变换到该关键帧相机坐标；
    // has_pinhole_bounds=true 时使用针孔投影 + 图像边界判断，否则退化为前向视锥角判断。
    struct KeyFrameView {
        struct Feature {
            float x = 0.f;
            float y = 0.f;
            cv::Mat descriptor; // 1x32 CV_8U, may be empty
            // Final monocular SLAM landmark depth in this camera. This is
            // sparse reconstructed geometry, never a measured RGB-D depth.
            // Nonpositive values mean that visibility is unknown.
            float landmark_depth = 0.f;
        };

        uint64_t frame_id = std::numeric_limits<uint64_t>::max();
        double timestamp = -1.0;

        Eigen::Vector3f position_in_global = Eigen::Vector3f::Zero();
        Eigen::Matrix4f T_global_to_camera = Eigen::Matrix4f::Identity();
        float fx = 0.f;
        float fy = 0.f;
        float cx = 0.f;
        float cy = 0.f;
        float min_x = 0.f;
        float min_y = 0.f;
        float max_x = 0.f;
        float max_y = 0.f;
        float max_depth = 0.f;
        float min_forward_cos = 0.f;
        bool  has_pinhole_bounds = false;

        // Sparse ORB support for projection-based old-voxel probing. The grid is
        // image-space only and is rebuilt inside DeltaBuilder for this update.
        int feature_grid_cols = 0;
        int feature_grid_rows = 0;
        float feature_grid_width_inv = 0.f;
        float feature_grid_height_inv = 0.f;
        std::vector<Feature> features;
        std::vector<std::vector<int>> feature_grid;
    };
    std::vector<KeyFrameView> keyframe_views;

    struct Hit {
        VoxelKey        key;
        cv::Mat         descriptor;
        Eigen::Vector3f centroid;
        int32_t         n_points = 1;   // 本桶内的 MapPoint 数，用作 Welford 权重
        // Number of distinct keyframes that supplied a depth observation for
        // this voxel in the current route.  This is deliberately separate
        // from n_points: a dense image can contribute many pixels from one
        // frame, but that is still only one temporal piece of evidence.
        int32_t         n_views = 1;
        uint8_t         source_mask = EvidenceSparseMapPoint;
        // A verified image re-observed an already committed old voxel.
        // No new 3-D measurement exists: preserve Welford and view bins,
        // prohibit insertion/promotion, and retain route-level positive hit.
        bool            appearance_only = false;
    };
    std::vector<Hit> hits;

    // 深度射线在表面之前穿过的体素是显式自由空间。与单目“没提取到
    // 特征”不同，它可以作为删除证据；n_views 是支持该结论的不同关键帧数。
    struct FreeSpace {
        VoxelKey key;
        int32_t n_views = 0;
        // Direct old-voxel depth tests. A free view measured the current
        // surface behind the old voxel; an occupied view agreed with it.
        int32_t projected_free_views = 0;
        int32_t projected_occupied_views = 0;
        Eigen::Vector3f view_dir = Eigen::Vector3f::Zero();
        uint8_t source_mask = EvidenceSensorDepth;
    };
    std::vector<FreeSpace> free_space;
};

} // namespace ORB_SLAM3

#endif // OBSERVATION_DELTA_H
