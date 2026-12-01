#include "DeltaBuilder.h"
#include "MapPoint.h"
#include "Map.h"
#include "KeyFrame.h"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {

namespace {
inline VoxelKey ToVoxel(const Eigen::Vector3f& p, float voxelSize) {
    VoxelKey k;
    k.x = static_cast<int>(std::floor(p.x() / voxelSize));
    k.y = static_cast<int>(std::floor(p.y() / voxelSize));
    k.z = static_cast<int>(std::floor(p.z() / voxelSize));
    return k;
}

inline Eigen::Vector3f Apply(const Eigen::Matrix4f& T, const Eigen::Vector3f& p) {
    Eigen::Vector4f h(p.x(), p.y(), p.z(), 1.f);
    Eigen::Vector4f r = T * h;
    float w = (std::abs(r.w()) < 1e-9f) ? 1.f : r.w();
    return Eigen::Vector3f(r.x()/w, r.y()/w, r.z()/w);
}

inline Eigen::Matrix4f ToMatrix4f(const Sophus::SE3f& T) {
    return T.matrix();
}

void FillHits(Map* pNewMap,
              const Eigen::Matrix4f& T_client_to_global,
              float voxelSize,
              ObservationDelta& delta) {
    if (!pNewMap) return;

    // 把每个 MapPoint 变换到 global，按体素分桶
    struct Bucket {
        Eigen::Vector3f sum    = Eigen::Vector3f::Zero();
        int             count  = 0;
        cv::Mat         desc;        // 取桶内第一个有效描述符
    };
    std::unordered_map<VoxelKey, Bucket, VoxelKeyHash> buckets;

    const auto vpMPs = pNewMap->GetAllMapPoints();
    buckets.reserve(vpMPs.size());
    for (MapPoint* pMP : vpMPs) {
        if (!pMP || pMP->isBad()) continue;
        Eigen::Vector3f g = Apply(T_client_to_global, pMP->GetWorldPos());
        VoxelKey k = ToVoxel(g, voxelSize);
        auto& b = buckets[k];
        b.sum += g; ++b.count;
        if (b.desc.empty()) {
            cv::Mat d = pMP->GetDescriptor();
            if (!d.empty() && d.type() == CV_8U && d.total() == 32) {
                b.desc = d.clone();
            }
        }
    }

    delta.hits.reserve(buckets.size());
    for (auto& kv : buckets) {
        ObservationDelta::Hit h;
        h.key        = kv.first;
        h.centroid   = kv.second.sum / static_cast<float>(kv.second.count);
        h.descriptor = kv.second.desc; // 可能为空
        h.n_points   = kv.second.count;
        delta.hits.push_back(std::move(h));
    }
}

void FillViewFeatures(KeyFrame* kf, ObservationDelta::KeyFrameView& view) {
    if (!kf || !view.has_pinhole_bounds) return;
    if (kf->mnGridCols <= 0 || kf->mnGridRows <= 0) return;

    view.feature_grid_cols = kf->mnGridCols;
    view.feature_grid_rows = kf->mnGridRows;
    view.feature_grid_width_inv = kf->mfGridElementWidthInv;
    view.feature_grid_height_inv = kf->mfGridElementHeightInv;
    view.feature_grid.assign(
        static_cast<size_t>(view.feature_grid_cols * view.feature_grid_rows),
        std::vector<int>());

    const size_t nKeys = kf->mvKeysUn.size();
    view.features.reserve(nKeys);
    for (size_t i = 0; i < nKeys; ++i) {
        const cv::KeyPoint& kp = kf->mvKeysUn[i];
        const float x = kp.pt.x;
        const float y = kp.pt.y;
        if (x < view.min_x || x > view.max_x ||
            y < view.min_y || y > view.max_y) {
            continue;
        }

        const int ix = static_cast<int>(
            std::floor((x - view.min_x) * view.feature_grid_width_inv));
        const int iy = static_cast<int>(
            std::floor((y - view.min_y) * view.feature_grid_height_inv));
        if (ix < 0 || ix >= view.feature_grid_cols ||
            iy < 0 || iy >= view.feature_grid_rows) {
            continue;
        }

        ObservationDelta::KeyFrameView::Feature f;
        f.x = x;
        f.y = y;
        if (static_cast<int>(i) < kf->mDescriptors.rows &&
            kf->mDescriptors.type() == CV_8U &&
            kf->mDescriptors.cols == 32) {
            f.descriptor = kf->mDescriptors.row(static_cast<int>(i)).clone();
        }

        const int featureIdx = static_cast<int>(view.features.size());
        view.features.push_back(std::move(f));
        view.feature_grid[static_cast<size_t>(iy * view.feature_grid_cols + ix)]
            .push_back(featureIdx);
    }
}

int64_t NowUs() {
    using namespace std::chrono;
    return duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
}
} // namespace

DeltaBuilder::DeltaBuilder(std::string robot_id, float voxelSize)
    : mRobotId(std::move(robot_id)), mVoxelSize(voxelSize) {}

ObservationDelta DeltaBuilder::Build(
    Map* pNewMap,
    const Eigen::Matrix4f& T_client_to_global,
    const std::vector<Eigen::Vector3f>& kf_positions_client,
    float observable_radius) {

    ObservationDelta delta;
    delta.robot_id            = mRobotId;
    delta.ts_us               = NowUs();
    delta.voxel_size          = mVoxelSize;
    delta.T_client_to_global  = T_client_to_global;
    delta.observable_radius   = observable_radius;

    // KF 轨迹 → global
    delta.kf_positions_in_global.reserve(kf_positions_client.size());
    for (const auto& p : kf_positions_client) {
        delta.kf_positions_in_global.push_back(Apply(T_client_to_global, p));
    }

    FillHits(pNewMap, T_client_to_global, mVoxelSize, delta);

    std::cout << "[DeltaBuilder] robot=" << mRobotId
              << " hits=" << delta.hits.size()
              << " kfs=" << delta.kf_positions_in_global.size()
              << " views=" << delta.keyframe_views.size() << std::endl;
    return delta;
}

ObservationDelta DeltaBuilder::Build(
    Map* pNewMap,
    const Eigen::Matrix4f& T_client_to_global,
    const std::vector<KeyFrame*>& keyframes_client,
    float observable_radius) {

    ObservationDelta delta;
    delta.robot_id            = mRobotId;
    delta.ts_us               = NowUs();
    delta.voxel_size          = mVoxelSize;
    delta.T_client_to_global  = T_client_to_global;
    delta.observable_radius   = observable_radius;

    delta.kf_positions_in_global.reserve(keyframes_client.size());
    delta.keyframe_views.reserve(keyframes_client.size());

    const Eigen::Matrix4f T_global_to_client = T_client_to_global.inverse();
    for (KeyFrame* kf : keyframes_client) {
        if (!kf || kf->isBad()) continue;

        const Eigen::Vector3f c_client = kf->GetCameraCenter();
        const Eigen::Vector3f c_global = Apply(T_client_to_global, c_client);
        delta.kf_positions_in_global.push_back(c_global);

        ObservationDelta::KeyFrameView view;
        view.position_in_global = c_global;
        view.max_depth = observable_radius;

        const Eigen::Matrix4f T_client_to_camera = ToMatrix4f(kf->GetPose());
        view.T_global_to_camera = T_client_to_camera * T_global_to_client;

        view.fx = kf->fx;
        view.fy = kf->fy;
        view.cx = kf->cx;
        view.cy = kf->cy;
        view.min_x = static_cast<float>(kf->mnMinX);
        view.min_y = static_cast<float>(kf->mnMinY);
        view.max_x = static_cast<float>(kf->mnMaxX);
        view.max_y = static_cast<float>(kf->mnMaxY);

        const bool boundsOk = view.max_x > view.min_x && view.max_y > view.min_y;
        const bool intrOk = std::isfinite(view.fx) && std::isfinite(view.fy)
                         && std::abs(view.fx) > 1e-6f && std::abs(view.fy) > 1e-6f;
        view.has_pinhole_bounds = boundsOk && intrOk;

        if (view.has_pinhole_bounds) {
            const float left   = (view.min_x - view.cx) / view.fx;
            const float right  = (view.max_x - view.cx) / view.fx;
            const float top    = (view.min_y - view.cy) / view.fy;
            const float bottom = (view.max_y - view.cy) / view.fy;
            const float maxTan = std::max(
                std::max(std::abs(left), std::abs(right)),
                std::max(std::abs(top),  std::abs(bottom)));
            view.min_forward_cos = 1.0f / std::sqrt(1.0f + maxTan * maxTan);
        } else {
            view.min_forward_cos = 0.5f; // 约 120° 兜底视锥
        }
        FillViewFeatures(kf, view);
        delta.keyframe_views.push_back(view);
    }

    FillHits(pNewMap, T_client_to_global, mVoxelSize, delta);

    std::cout << "[DeltaBuilder] robot=" << mRobotId
              << " hits=" << delta.hits.size()
              << " kfs=" << delta.kf_positions_in_global.size()
              << " views=" << delta.keyframe_views.size() << std::endl;
    return delta;
}

} // namespace ORB_SLAM3
