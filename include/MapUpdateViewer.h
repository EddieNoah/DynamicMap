#ifndef MAPUPDATEVIEWER_H
#define MAPUPDATEVIEWER_H

#include <Eigen/Dense>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <string>

namespace ORB_SLAM3 {

// 独立的 Pangolin 窗口，用于显示一次增量更新的状态差分：
//   白色 - 更新前地图
//   蓝色 - 配准后的当前观测
//   绿色 - 本轮新提交的地图点
//   红色 - 本轮从已提交地图中删除的点
class MapUpdateViewer {
public:
    struct CameraFrustum {
        Eigen::Vector3f origin = Eigen::Vector3f::Zero();
        Eigen::Vector3f corners[4] = {
            Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(),
            Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero()
        };
    };

    MapUpdateViewer();
    ~MapUpdateViewer();

    // 启动可视化线程；非阻塞
    void Start(const std::string& windowName = "Incremental Map Update");

    // 设置更新前地图点云（白色显示）。RGB-D 模式传入稠密已提交体素。
    void SetInitialPoints(const std::vector<Eigen::Vector3f>& points);

    // 设置配准后的当前路线观测（蓝色，用于直观检查配准质量）。
    void SetAlignedNewPoints(const std::vector<Eigen::Vector3f>& points);

    // 体素网格可视化：传入 (体素 key, 体素中心) 列表。
    // voxelSize 决定线框边长。两次调用之间会替换旧数据。
    void SetOldVoxels(const std::vector<Eigen::Vector3i>& keys, float voxelSize);
    void SetNewVoxels(const std::vector<Eigen::Vector3i>& keys, float voxelSize);

    // Belief 热力图：每个点 (centroid, belief∈[0,1])。低=蓝、中=灰、高=红。
    void SetBeliefField(const std::vector<Eigen::Vector3f>& centroids,
                        const std::vector<float>& beliefs);

    // 候选体素（forget < belief < commit），半透明黄色线框
    void SetCandidateVoxels(const std::vector<Eigen::Vector3i>& keys, float voxelSize);

    // 可观测性视锥线框：origin + 远平面四角点，global 坐标系。
    void SetCameraFrustums(const std::vector<CameraFrustum>& frustums);

    // 增量推送：被删除/新增的点
    void AddRemovedPoints(const std::vector<Eigen::Vector3f>& points);
    void AddAddedPoints(const std::vector<Eigen::Vector3f>& points);

    // 标记 diff 完成；窗口仍保持显示，直到用户关闭或调用 Shutdown
    void SetFinished();

    // 等待用户关闭窗口（阻塞调用线程）
    void WaitUntilClosed();

    // 强制停止
    void Shutdown();

    bool IsRunning() const { return mbRunning.load(); }

private:
    void Run(std::string windowName);

    std::thread mThread;
    std::atomic<bool> mbRunning;
    std::atomic<bool> mbFinishRequested;
    std::atomic<bool> mbFinishedFlag;   // diff 完成

    std::mutex mMutex;
    std::vector<Eigen::Vector3f> mInitialPoints;
    std::vector<Eigen::Vector3f> mAlignedNewPoints;
    std::vector<Eigen::Vector3f> mRemovedPoints;
    std::vector<Eigen::Vector3f> mAddedPoints;

    std::vector<Eigen::Vector3i> mOldVoxelKeys;
    std::vector<Eigen::Vector3i> mNewVoxelKeys;
    float mOldVoxelSize{0.0f};
    float mNewVoxelSize{0.0f};

    std::vector<Eigen::Vector3f> mBeliefCentroids;
    std::vector<float>           mBeliefValues;

    std::vector<Eigen::Vector3i> mCandidateVoxelKeys;
    float mCandidateVoxelSize{0.0f};

    std::vector<CameraFrustum> mCameraFrustums;
};

} // namespace ORB_SLAM3

#endif // MAPUPDATEVIEWER_H
