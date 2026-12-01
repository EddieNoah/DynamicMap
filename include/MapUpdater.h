// MapUpdater.h
#ifndef MAPUPDATER_H
#define MAPUPDATER_H
#define BOOST_MPL_LIMIT_VECTOR_SIZE 40
#define BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS

#include <vector>
#include <string>
#include <tuple>
#include <limits>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <Eigen/Dense>
#include <boost/filesystem.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <opencv2/opencv.hpp>
#include <pcl/kdtree/kdtree_flann.h>

// 1. 定义自定义点类型（使用PCL的宏声明基础字段）
struct ORBPoint : public pcl::PointXYZ {  // 继承PointXYZ，自动包含x,y,z字段
    uchar descriptor[32]; // 32字节ORB描述符

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
} EIGEN_ALIGN16;

// 2. 注册点类型到PCL（关键修正）
POINT_CLOUD_REGISTER_POINT_STRUCT(ORBPoint,
    (float, x, x)
    (float, y, y)
    (float, z, z)
    (uchar, descriptor[0], descriptor0)
    (uchar, descriptor[1], descriptor1)
    (uchar, descriptor[2], descriptor2)
    (uchar, descriptor[3], descriptor3)
    (uchar, descriptor[4], descriptor4)
    (uchar, descriptor[5], descriptor5)
    (uchar, descriptor[6], descriptor6)
    (uchar, descriptor[7], descriptor7)
    (uchar, descriptor[8], descriptor8)
    (uchar, descriptor[9], descriptor9)
    (uchar, descriptor[10], descriptor10)
    (uchar, descriptor[11], descriptor11)
    (uchar, descriptor[12], descriptor12)
    (uchar, descriptor[13], descriptor13)
    (uchar, descriptor[14], descriptor14)
    (uchar, descriptor[15], descriptor15)
    (uchar, descriptor[16], descriptor16)
    (uchar, descriptor[17], descriptor17)
    (uchar, descriptor[18], descriptor18)
    (uchar, descriptor[19], descriptor19)
    (uchar, descriptor[20], descriptor20)
    (uchar, descriptor[21], descriptor21)
    (uchar, descriptor[22], descriptor22)
    (uchar, descriptor[23], descriptor23)
    (uchar, descriptor[24], descriptor24)
    (uchar, descriptor[25], descriptor25)
    (uchar, descriptor[26], descriptor26)
    (uchar, descriptor[27], descriptor27)
    (uchar, descriptor[28], descriptor28)
    (uchar, descriptor[29], descriptor29)
    (uchar, descriptor[30], descriptor30)
    (uchar, descriptor[31], descriptor31)
)

namespace ORB_SLAM3 {

class MapPoint;
class Map;
class MapUpdateViewer;
class BeliefMap;

namespace fs = boost::filesystem;

typedef ORBPoint PCLPoint;
typedef pcl::PointCloud<PCLPoint> PCLPointCloud;

// 体素索引（整数坐标 (i,j,k) = floor(pos / voxelSize)）
struct VoxelKey {
    int x;
    int y;
    int z;
    bool operator==(const VoxelKey& o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const noexcept {
        size_t h = std::hash<int>()(k.x);
        h ^= std::hash<int>()(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

class MapUpdater {
public:
    MapUpdater();

    struct AlignmentDiagnostics {
        // Paired scan-end registration measures residuals against the same
        // landmark identity. Its fitness is the independent paired 3-D MSE,
        // and voxel support uses radius sqrt(3) * voxelSize. The legacy path
        // reports unrestricted NN ICP MSE and exact occupancy-cell overlap.
        bool pairedCorrespondenceAudit = false;
        uint32_t randomSeed = 1337u;
        int featureMatches = 0;
        int ransacInliers = 0;
        float ransacInlierRatio = 0.0f;
        float ransacScore = 0.0f;
        float coarseScale = 0.0f;
        int candidateCount = 0;
        int selectedCandidate = -1;
        float selectedIcpFitness = std::numeric_limits<float>::infinity();
        float selectedVoxelOverlap = 0.0f;
        float selectedScore = -std::numeric_limits<float>::infinity();
        float finalScale = 0.0f;
        int correspondenceCandidateEdges = 0;
        int independentSupportFrames = 0;
        int trainingSources = 0;
        int heldoutSources = 0;
        int heldoutInliers = 0;
        float heldoutInlierRatio = 0.0f;
        float heldoutVoxelOverlap = 0.0f;
        float heldoutRmse = std::numeric_limits<float>::infinity();
    };


    struct DenseGlobalAlignmentDiagnostics {
        bool valid = false;
        int sourceCells = 0;
        int targetCells = 0;
        float initialOverlap = 0.0f;
        float bestOverlap = 0.0f;
        float correctionX = 0.0f;
        float correctionY = 0.0f;
        float correctionZ = 0.0f;
        float correctionYawDeg = 0.0f;
    };

    struct DenseSeedVariant {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
        float occupancyOverlap = 0.0f;
        bool occupancyCorrected = false;
    };

    // -------- 文件读写 --------
    bool SaveMapToPCD(Map* pMap, const std::string& savePath);
    // Save the sparse registration sidecar after applying a caller-owned
    // effective pose correction to each MapPoint.  The callback is used only
    // while serializing; the SLAM map itself is never modified.
    bool SaveMapToPCD(
        Map* pMap,
        const std::string& savePath,
        const std::function<Eigen::Vector3f(MapPoint*)>& pointTransform);
    Map* LoadMapFromPCD(const std::string& loadPath);

    // -------- 增量更新主接口 --------
    // 在 pOldMap 上原地做增删，并把结果保存回 mapPath。
    // viewer 可为 nullptr；若提供则实时可视化删除/新增点。
    // 返回是否实际写盘成功。
    bool IncrementalUpdate(Map* pNewMap,
                           Map* pOldMap,
                           const std::string& mapPath,
                           float voxelSize,
                           MapUpdateViewer* viewer = nullptr);

    // -------- 配准 --------
    // pBeliefMap（可选）：用 belief 的 Quality(σ + 视角覆盖) 给旧地图点加权，
    // 让"长期高精度多视角的点"主导 RANSAC + Umeyama；初次建图（无 belief）传 nullptr。
    // 粗配准（基于 ORB 描述符 + Sim3 RANSAC，返回含 scale 的 4x4 矩阵）
    Eigen::Matrix4f FeatureBasedAlign(Map* pNewMap, Map* pOldMap,
                                      const BeliefMap* pBeliefMap = nullptr);
    // 精配准（PCL ICP），输入粗配准结果 initGuess，返回 init * ICP 修正后的最终矩阵
    // outFitness 非空时返回 ICP fitness（getFitnessScore()）；未收敛时返回 +∞
    Eigen::Matrix4f ICPRefine(Map* pNewMap, Map* pOldMap,
                              const Eigen::Matrix4f& initGuess,
                              float maxCorrespondenceDist = 0.5f,
                              int maxIterations = 50,
                              float* outFitness = nullptr);
    // Metric dense-surface refinement used by RGB-D updates. The returned
    // transform is rigid. outOverlap is the directed source-to-target fraction
    // and outReverseOverlap is the target-to-aligned-source fraction within
    // maxCorrespondenceDist after refinement.
    Eigen::Matrix4f ICPRefinePoints(
        const std::vector<Eigen::Vector3f>& sourcePoints,
        const std::vector<Eigen::Vector3f>& targetPoints,
        const Eigen::Matrix4f& initGuess,
        float maxCorrespondenceDist,
        int maxIterations = 40,
        // Mean squared nearest-neighbor residual over source points whose
        // nearest target lies within maxCorrespondenceDist. Unmatched points
        // are represented by outOverlap, not by unbounded fitness penalties.
        float* outFitness = nullptr,
        float* outOverlap = nullptr,
        float* outReverseOverlap = nullptr);
    // Gravity-aligned RGB-D maps can still be shifted onto a neighbouring
    // repeated aisle by descriptor RANSAC. Search a bounded yaw/XY correction
    // on a multi-height occupancy grid before local ICP.
    Eigen::Matrix4f SearchGravityAlignedDenseCorrection(
        const std::vector<Eigen::Vector3f>& sourcePoints,
        const std::vector<Eigen::Vector3f>& targetPoints,
        const Eigen::Matrix4f& initGuess,
        float gridResolution,
        float maxTranslation,
        float maxVerticalTranslation,
        float maxYawDeg,
        float yawStepDeg,
        DenseGlobalAlignmentDiagnostics* diagnostics = nullptr);
    // Camera centres are a nearly planar, one-dimensional signal.  They
    // must not be passed through the multi-height surface occupancy search:
    // that search intentionally discards points close to the floor, which is
    // exactly where a camera trajectory lies.  This dedicated SE(2) search
    // generates translation votes from the two paths and verifies the best
    // hypotheses with a symmetric, partial-route-aware distance score.
    Eigen::Matrix4f SearchCameraPathCorrection(
        const std::vector<Eigen::Vector3f>& sourcePositions,
        const std::vector<Eigen::Vector3f>& targetPositions,
        const Eigen::Matrix4f& initGuess,
        float gridResolution,
        float maxTranslation,
        float maxYawDeg,
        float yawStepDeg,
        float matchDistance,
        float localReferenceRadiusM,
        DenseGlobalAlignmentDiagnostics* diagnostics = nullptr);
    // Occupancy search is ambiguous in warehouses with parallel, repeated
    // aisles. Always retain the descriptor seed (with only the independently
    // estimated vertical correction) beside an accepted occupancy optimum so
    // both can be verified by metric geometry and route evidence.
    static std::vector<DenseSeedVariant> BuildDenseSeedVariants(
        const Eigen::Matrix4f& sparseSeed,
        const Eigen::Matrix4f& occupancyCorrected,
        const DenseGlobalAlignmentDiagnostics& diagnostics,
        float minimumOccupancyOverlap,
        float minimumOccupancyGain);
    // 一站式：粗配 + ICP 精配 → T_client_to_global；outFitness 同上
    Eigen::Matrix4f ComputeAlignment(Map* pNewMap, Map* pOldMap,
                                     float voxelSizeHint = 0.3f,
                                     const BeliefMap* pBeliefMap = nullptr,
                                     float* outFitness = nullptr);
    // Scan-end registration using landmark identities recovered by trusted
    // image matching. The source/target coordinates must be independently
    // reconstructed final 3-D geometry. ICP operates on RANSAC support only,
    // and may not degrade that support. Unrelated or changed scene points
    // cannot drag the seed or dominate its quality measurement.
    Eigen::Matrix4f ComputeAlignmentFromCorrespondences(
        const std::vector<Eigen::Vector3f>& source,
        const std::vector<Eigen::Vector3f>& target,
        float inlierDistanceM,
        float voxelSizeM,
        float* outFitness = nullptr,
        std::vector<int>* outInlierIndices = nullptr);

    struct CorrespondenceCandidate {
        std::size_t source_index = 0;
        std::size_t target_index = 0;
        float quality_weight = 1.0f;
        std::vector<int> support_frames;
    };

    struct CorrespondenceConsensusConfig {
        float inlier_distance_m = 0.20f;
        float voxel_size_m = 0.05f;
        int minimum_independent_support_frames = 3;
        int minimum_support_correspondences_per_frame = 6;
        int minimum_support_frame_gap = 5;
        int minimum_inliers = 12;
        float minimum_inlier_ratio = 0.30f;
        float maximum_paired_mse_m2 = 0.04f;
        float minimum_paired_overlap = 0.20f;
        float minimum_scale = 0.25f;
        float maximum_scale = 4.0f;
        std::vector<std::size_t> heldout_source_indices;
    };

    // Ambiguous identities remain candidate edges. Each hypothesis has
    // unique source/target samples and maximum-cardinality one-to-one
    // geometric support. Ratios use every supplied unique source point.
    Eigen::Matrix4f ComputeAlignmentFromCandidateCorrespondences(
        const std::vector<Eigen::Vector3f>& source,
        const std::vector<Eigen::Vector3f>& target,
        const std::vector<CorrespondenceCandidate>& candidates,
        const CorrespondenceConsensusConfig& config,
        float* outFitness = nullptr,
        std::vector<int>* outSelectedEdgeIndices = nullptr);

    // -------- 多机一致体素 BA（v3：Huber 鲁棒核 + IRLS） --------
    // 把"多次观测累积出来的体素 Welford 中心"当作 anchor，鲁棒迭代精修变换；
    // 单目使用 Sim(3)，RGB-D 的 metric 模式严格使用 SE(3)：
    //   1) 用当前 T 把 pNewMap 的每个 MP 投到全局；
    //   2) 查它所在体素是否在 BeliefMap 中、是否已被 ≥minContributors 个机器人确认；
    //   3) 命中 → 形成 (new_pt → voxel.centroid) 对应对，初始权重 = voxel.Quality()；
    //   4) 算残差 r_i，对超过 huberThresh 的对乘以 huberThresh/r_i（线性衰减，不完全屏蔽）；
    //   5) 加权 Umeyama 估新 T；重复直到 ΔT 收敛或达到 maxIter。
    //
    // 与 ICP 不同：
    //   - 对应不是"最近邻"，是"src→所在体素的多机共识中心"，结构化、对 dynamic 鲁棒；
    //   - Huber 鲁棒核让错配/动态物体的权重自动衰减，不会污染 Sim3 解；
    //   - 权重信号来自 belief 累积，扫描越多 anchor 越准，闭环 self-improving。
    //
    // 返回精修后的 T；若 anchor 数量不足（< minAnchors），返回 initT 原样。
    // outRMSE 非空：返回最后一轮所有 anchor 的 RMSE（米）——可作为守门员主指标。
    // outAnchors 非空：返回最后一轮的 anchor 数。
    Eigen::Matrix4f RefineAlignmentWithConsensusVoxels(
        Map* pNewMap,
        const BeliefMap& bmap,
        const Eigen::Matrix4f& initT,
        int   minContributors = 2,
        int   maxIter         = 5,
        float convergenceEps  = 1e-4f,
        int   minAnchors      = 30,
        float huberThresh     = 0.10f,  // 残差超过 10cm 触发线性衰减
        float* outRMSE        = nullptr,
        int*   outAnchors     = nullptr);

    // -------- 参数 --------
    void SetSpatialDistanceThresh(float thresh) { mSpatialDistanceThresh = thresh; }
    void SetVoxelSize(float v) { mVoxelSize = v; }
    // RGB-D 已有米制尺度，配准只能估计 SE(3)，不得让 Sim(3) 再缩放深度几何。
    void SetMetricAlignment(bool enabled) { mMetricAlignment = enabled; }
    // Propose a bounded set of descriptor neighbours through the existing
    // binary index, then apply the legacy Hamming/ratio/mutual checks. This
    // affects feature matching only; ICP still receives both entire clouds.
    // Disabled by default so legacy callers retain exhaustive matching.
    void SetIndexedFeatureMatching(bool enabled) { mIndexedFeatureMatching = enabled; }
    float GetVoxelSize() const { return mVoxelSize; }
    AlignmentDiagnostics GetLastAlignmentDiagnostics() const { return mLastAlignmentDiag; }
    std::vector<Eigen::Matrix4f> GetLastAlignmentCandidateTransforms() const;

    // -------- 辅助（保留原接口，便于调试/外部使用） --------
    std::vector<Eigen::Vector3f> ExtractPoints(Map* pMap);

    // 几何/体素工具（公开供 main / 其他模块复用）
    static Eigen::Vector3f TransformPoint(const Eigen::Vector3f& p,
                                          const Eigen::Matrix4f& T);
    static VoxelKey PointToVoxel(const Eigen::Vector3f& p, float voxelSize);

private:
    struct AlignmentCandidate {
        Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
        std::vector<int> inlierIdx;
        int inliers = 0;
        float inlierRatio = 0.0f;
        float ransacScore = 0.0f;
        float scale = 0.0f;
        float icpFitness = std::numeric_limits<float>::infinity();
        float voxelOverlap = 0.0f;
        float totalScore = -std::numeric_limits<float>::infinity();
        int independentSupportFrames = 0;
        bool reliabilityQualified = false;
    };

    float mSpatialDistanceThresh = 1.0f; // 特征匹配的空间距离约束（米）
    float mVoxelSize = 0.3f;             // 体素边长（米）
    bool mMetricAlignment = false;
    bool mIndexedFeatureMatching = false;
    // Registration has its own stream; native SLAM/DBoW2 rand() calls must
    // not alter its hypotheses, or be reseeded by scan-end registration.
    uint32_t mRandomSeed;
    std::mt19937 mRandomEngine;
    AlignmentDiagnostics mLastAlignmentDiag;
    std::vector<AlignmentCandidate> mLastAlignmentCandidates;

    // -------- 几何/转换 --------
    PCLPoint ConvertMapPointToPCL(MapPoint* pMP);
    MapPoint* ConvertPCLToMapPoint(const PCLPoint& pclPoint, Map* pMap);

    std::vector<Eigen::Vector3f> TransformPoints(
        const std::vector<Eigen::Vector3f>& points,
        const Eigen::Matrix4f& transform);

    // 把 pMap 里的所有有效 MapPoint 按体素分桶；transform 为单位阵表示不变换
    std::unordered_map<VoxelKey, std::vector<MapPoint*>, VoxelKeyHash>
    BuildVoxelMap(Map* pMap, float voxelSize, const Eigen::Matrix4f& transform);

    // -------- 配准辅助 --------
    // pBeliefMap 可选；非空时给每个匹配生成对应权重（来自 dst 点所在体素的 Quality()）
    void MatchMapPoints(
        const std::vector<MapPoint*>& vpNewMPs,
        const std::vector<MapPoint*>& vpOldMPs,
        std::vector<Eigen::Vector3f>& srcPoints,
        std::vector<Eigen::Vector3f>& dstPoints,
        std::vector<float>* dstWeights = nullptr,
        const BeliefMap* pBeliefMap = nullptr,
        float voxelSize = 0.0f);
    // weights 为空 → 退化成等权 RANSAC（按内点 *个数* 取最优）；
    // 非空 → 按内点 *权重之和* 取最优，并用加权 Umeyama 重估。
    Eigen::Matrix4f EstimateTransformRANSAC(
        const std::vector<Eigen::Vector3f>& src,
        const std::vector<Eigen::Vector3f>& dst,
        int maxIterations,
        float inlierThresh,
        const std::vector<float>* weights = nullptr);
    std::vector<AlignmentCandidate> EstimateTransformRANSACHypotheses(
        const std::vector<Eigen::Vector3f>& src,
        const std::vector<Eigen::Vector3f>& dst,
        int maxIterations,
        float inlierThresh,
        const std::vector<float>* weights = nullptr,
        int maxCandidates = 6);
    Eigen::Matrix4f EstimateTransform(
        const std::vector<Eigen::Vector3f>& src,
        const std::vector<Eigen::Vector3f>& dst,
        const std::vector<float>* weights = nullptr);
    float ComputeVoxelOverlap(Map* pNewMap, Map* pOldMap,
                              const Eigen::Matrix4f& T,
                              float voxelSize) const;
    static float TransformScale(const Eigen::Matrix4f& T);
    std::vector<int> RandomSample(int k, int n);
    static int DescriptorDistance(const cv::Mat& a, const cv::Mat& b);
};

} // namespace ORB_SLAM3

#endif
