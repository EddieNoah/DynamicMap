#ifndef BELIEFMAP_H
#define BELIEFMAP_H

#include "MapUpdater.h"  // 复用 VoxelKey / VoxelKeyHash

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include <cstdint>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ORB_SLAM3 {

// 单体素状态：内部用 log-odds 存储，避免数值塌缩。
// belief = sigmoid(log_odds) ∈ [0,1]
//
// centroid 用 Welford 在线加权均值维护：每次 positive 观测带一个权重 w
// （DeltaBuilder 用桶内点数）。累计均值随观测次数稳定收敛到真实位置；
// 二阶矩 c_M2 顺带给出坐标 σ，作为几何精度指标。
struct BeliefVoxel {
    VoxelKey   key;
    float      log_odds       = 0.0f;       // 0 ↔ belief=0.5
    int32_t    n_observers    = 0;
    int32_t    n_positive     = 0;
    int32_t    n_negative     = 0;
    int64_t    last_update_us = 0;
    int64_t    first_seen_us  = 0;
    Eigen::Vector3f centroid  = Eigen::Vector3f::Zero();
    cv::Mat    descriptor;                  // 32 字节，可能为空
    uint32_t   contributor_mask = 0;        // bit i = robot bit i 观测过（hit 或 miss）
    uint32_t   positive_contributor_mask = 0; // bit i = robot bit i 正向确认过（hit）
    uint32_t   free_space_contributor_mask = 0; // bit i = robot bit i 用实测深度射线确认自由空间
    // V8 separates the authoritative prior from observations collected in
    // the current update campaign.  The old seed used synthetic counters and
    // an all-ones mask, which made it impossible to tell whether a surface
    // had actually been seen after the map was deployed.
    bool       prior_seed       = false;
    int32_t    live_positive    = 0;
    uint32_t   live_positive_contributor_mask = 0;
    bool       committed       = false;     // 是否已经被记入主地图（用于检测 promote/demote 跨阈值）
    // A demoted voxel is retained as a tombstone when reversible deletion is
    // enabled.  Tombstones are excluded from committed geometry/export, but
    // preserve their history so a later RGB-D hit can restore them directly.
    bool       tombstoned      = false;

    // ---- Welford 在线加权均值/方差（仅 positive 观测累计）----
    double          w_sum  = 0.0;                          // 累计权重
    Eigen::Vector3d c_mean = Eigen::Vector3d::Zero();      // 高精度均值（centroid 的源头）
    Eigen::Vector3d c_M2   = Eigen::Vector3d::Zero();      // 加权二阶矩

    // ---- 视角覆盖：32 bin 球面直方图（8 方位角 × 4 高度角）----
    // 每次 hit 根据 KF→体素方向 set 对应 bit。popcount/32 ∈ [0,1] 表示视角多样性。
    uint32_t        view_bins = 0;

    // ---- 描述符一致性：滑动统计每次新描述符与"已存储描述符"的 Hamming 命中次数 ----
    // 同一面墙不同时间扫到的描述符 Hamming 距离应该很小；动态物体则不稳定。
    // 不参与 belief 决策，仅作为 Quality 的查询信号。
    uint16_t        desc_match_count = 0;   // hd < kDescHammingHit 的次数
    uint16_t        desc_total_count = 0;   // 参与比较的次数（不含首次写入）

    float Belief() const {
        // 钳位防 inf
        float l = log_odds;
        if (l >  20.f) l =  20.f;
        if (l < -20.f) l = -20.f;
        return 1.0f / (1.0f + std::exp(-l));
    }

    // 各轴标准差（米）。w_sum<=1 时返回 0：尚不足以估方差。
    Eigen::Vector3f Sigma() const {
        if (w_sum <= 1.0) return Eigen::Vector3f::Zero();
        Eigen::Vector3d v = c_M2 / w_sum;
        return Eigen::Vector3f(
            static_cast<float>(std::sqrt(std::max(0.0, v.x()))),
            static_cast<float>(std::sqrt(std::max(0.0, v.y()))),
            static_cast<float>(std::sqrt(std::max(0.0, v.z()))));
    }

    // 标量"几何精度分"：σ 越小越接近 1，越大越接近 0
    float Precision(float sigma_ref = 0.05f) const {
        Eigen::Vector3f s = Sigma();
        float sigma_norm = std::sqrt(s.x()*s.x() + s.y()*s.y() + s.z()*s.z());
        return std::exp(-sigma_norm / std::max(1e-6f, sigma_ref));
    }

    // 视角覆盖度 ∈ [0,1]：1 表示 32 个 bin 全亮，视角完整
    float ViewCoverage() const {
        return static_cast<float>(__builtin_popcount(view_bins)) / 32.0f;
    }

    // 多机一致性 ∈ [0,1]：popcount(positive_contributor_mask) / N_expected，clamp 到 1。
    // 默认 N_expected=4 对应你的"3-4 台设备众包"场景。
    float ContribDiversity(int n_expected = 4) const {
        if (n_expected <= 0) return 1.0f;
        int n = __builtin_popcount(positive_contributor_mask);
        float v = static_cast<float>(n) / static_cast<float>(n_expected);
        return v > 1.0f ? 1.0f : v;
    }

    // 新鲜度 ∈ (0,1]：last_update_us 越久远越接近 0。
    // tau_us 是衰减时间常数（不是半衰期）；30 天 ≈ 2.59e12 μs。
    // 任一时间戳为 0 → 不启用 freshness，返回 1（保持兼容）。
    float Freshness(int64_t now_us,
                    double  tau_us = 30.0 * 24.0 * 3600.0 * 1e6) const {
        if (now_us <= 0 || last_update_us <= 0) return 1.0f;
        double age = static_cast<double>(now_us - last_update_us);
        if (age <= 0.0) return 1.0f;
        return static_cast<float>(std::exp(-age / std::max(1.0, tau_us)));
    }

    // 描述符一致性 ∈ [0,1]：滑动命中率；样本不足返回中性 0.5。
    float DescConsistency() const {
        if (desc_total_count < 2) return 0.5f;
        return static_cast<float>(desc_match_count)
             / static_cast<float>(desc_total_count);
    }

    // 综合"质量分" ∈ (0,1]：5 个因子相乘。
    // - Precision  ：高斯衰减，σ 越小越接近 1
    // - ViewCov    ：0.25 floor，避免初次贡献体素权重直接 0
    // - Diversity  ：0.50 floor，单机也保留一半权重（不强制多机）
    // - Freshness  ：无 floor，long-stale 体素可以真正贬值（核心：拉动"未变化区域"评价）
    // - DescConsist：0.50 floor，描述符历史短或不一致的体素保留基础权重
    // now_us=0 → freshness 自动跳过（返回 1.0），与历史调用兼容
    float Quality(float sigma_ref       = 0.05f,
                  int64_t now_us        = 0,
                  int   n_expected      = 4,
                  double tau_us         = 30.0 * 24.0 * 3600.0 * 1e6) const {
        float p = Precision(sigma_ref);
        float c = 0.25f + 0.75f * ViewCoverage();
        float d = 0.50f + 0.50f * ContribDiversity(n_expected);
        float f = Freshness(now_us, tau_us);
        float h = 0.50f + 0.50f * DescConsistency();
        return p * c * d * f * h;
    }
};

// 主存储：体素 -> BeliefVoxel
class BeliefMap {
public:
    explicit BeliefMap(float voxelSize);

    float VoxelSize() const { return mVoxelSize; }
    size_t Size() const;
    bool   Has(const VoxelKey& k) const;
    float  GetBelief(const VoxelKey& k) const;
    bool   GetVoxel(const VoxelKey& k, BeliefVoxel& out) const;

    // 几何质量查询：用于把"过往多视角累积的精度"反馈给上层 SLAM 配准。
    // 返回 [0,1]：未找到/无统计返回 0。
    // 上层（MapUpdater）会按 world 坐标 → VoxelKey 调用本接口拿权重。
    // now_us > 0 时启用 freshness：陈旧体素权重自动衰减。
    float  QualityAt(const VoxelKey& k,
                     float sigma_ref  = 0.05f,
                     int64_t now_us   = 0,
                     int   n_expected = 4,
                     double tau_us    = 30.0 * 24.0 * 3600.0 * 1e6) const;

    // 多机一致体素查询（给 #4 BA 用）：体素必须存在、Welford 已收敛（w_sum>0）、
    // 且 positive_contributor_mask 的 popcount ≥ minContributors。
    // 命中时填 outCentroid / outQuality 并返回 true。
    bool   GetConsensusAnchor(const VoxelKey& k,
                              int minContributors,
                              Eigen::Vector3f& outCentroid,
                              float& outQuality,
                              float sigma_ref  = 0.05f,
                              int64_t now_us   = 0,
                              int   n_expected = 4,
                              double tau_us    = 30.0 * 24.0 * 3600.0 * 1e6) const;

    // 刷新体素的 last_update_us（不改 log_odds / Welford / view_bins / contributor_mask）。
    // 给 Merger 在 hit 邻域传播"新鲜度"用：未变化但相邻的体素也算最近被确认过。
    void   RefreshTimestamp(const VoxelKey& k, int64_t ts_us);

    // 把一次观测吸收到对应体素：positive=true 表示这次确实看到了，
    // false 表示该体素本应被看到但没看到（miss）。
    // L_obs 是 log-odds 增量，由外部 Merger 决定（hit / miss 不同）。
    // weight 是 Welford 均值/方差的累积权重：positive 时通常用桶内点数，
    // miss 不参与几何均值更新，可传 0。
    // view_dir 是 KF→体素的方向（已归一化）；非零向量会被映射到 32 bin 球面直方图
    // 中并 set 对应 bit；零向量表示无视角信息（miss 或种子）。
    void UpsertObservation(const VoxelKey& k,
                           bool positive,
                           float L_obs,
                           const cv::Mat& descriptor,
                           const Eigen::Vector3f& centroid,
                           uint32_t robot_bit,
                           int64_t  ts_us,
                           float    weight    = 1.0f,
                           const Eigen::Vector3f& view_dir = Eigen::Vector3f::Zero(),
                           float    L_clamp = 5.0f,
                           bool     reliable_free_space = false,
                           bool     update_geometry = true);

    // 时间衰减：所有体素 log_odds *= alpha
    void DecayAll(float alpha);

    // 阈值化提交。pending = forget < belief < commit；
    // 跨过 commit 的体素归入 promoted；未提交体素跌破 forget 会被清理。
    // 已提交体素只有在 belief 跌破 forget 且 miss 证据足够强时才 demote，
    // 避免纯视觉稀疏点云偶发未命中把稳定静态区域误删。
    // retainDemoted=true 时，demoted 体素改为保留为 tombstone：它不进入
    // committed geometry，但仍可由后续有足够支持的 RGB-D occupied hit 恢复。
    // entries 同时携带 centroid，方便上层做可视化。
    //
    // minViewBins：体素必须有至少这么多个被点亮的视角 bin（popcount(view_bins)）
    // 才能 promote 进主图。0 关闭该机制；典型值 2~4，可有效阻挡单视角孤立噪点。
    struct VoxelEntry {
        VoxelKey         key;
        Eigen::Vector3f  centroid;
        float            belief;
        int              n_observers;
        int              n_positive_observers;
    };
    struct CommitResult {
        std::vector<VoxelEntry> promoted;
        std::vector<VoxelEntry> demoted;
        std::vector<VoxelEntry> restored;
        std::vector<VoxelEntry> pending;
        size_t pending_low_belief = 0;
        size_t pending_contributors = 0;
        size_t pending_view_bins = 0;
        size_t pending_positive_count = 0;
        size_t pending_weight = 0;
        size_t pending_not_current = 0;
        size_t pending_cluster = 0;
        size_t tombstones_retained = 0;
    };

    // Return committed voxels that would satisfy the normal demotion rule
    // without mutating the map.  The merger uses this preview to construct a
    // bounded, evidence-constrained neighbourhood carve before the single
    // transactional Commit() call.
    std::vector<VoxelEntry> FindCommittedDemotionCandidates(
        float forgetThresh = 0.2f,
        int   minDemoteMisses = 6,
        float minDemoteMissRatio = 0.18f,
        int   minDemoteFreeSpaceContributors = 0) const;

    // Restore a retained demoted voxel after a sufficiently supported current
    // occupied observation.  The caller supplies a floor for belief so the
    // restored voxel is not immediately removed by the next commit.
    bool RestoreTombstone(const VoxelKey& k,
                          float minimumBelief = 0.5f,
                          VoxelEntry* restored = nullptr);
    CommitResult Commit(float commitThresh = 0.8f,
                        float forgetThresh = 0.2f,
                        int   minContributors = 1,
                        int   minViewBins     = 0,
                        int   minDemoteMisses = 6,
                        float minDemoteMissRatio = 0.18f,
                        int   minDemoteFreeSpaceContributors = 0,
                        int   minCandidatePositive = 1,
                        int   minCandidateClusterSize = 1,
                        float minCandidateWeight = 1.0f,
                        const std::unordered_set<
                            VoxelKey, VoxelKeyHash>* promotionEligible =
                            nullptr,
                        bool retainDemoted = false);

    // 把当前 belief >= exportThresh 的体素质心导出 PCD（机器人定位用）
    bool ExportPCD(const std::string& pcdPath, float exportThresh = 0.8f) const;

    // RGB-D 权威地图导出：只写已经 commit 的表面体素，不把候选层混入最终地图。
    bool ExportCommittedPCD(const std::string& pcdPath) const;

    // 当前观测层导出：保留完整 belief 仓库作为历史/定位地图，但只导出本轮
    // 被真实正观测确认过的 committed 体素用于当前地图质量评价。
    bool ExportCurrentObservedPCD(const std::string& pcdPath,
                                  int minLivePositive = 1,
                                  int minLiveContributors = 1) const;

    // 持久化：map_repo/ 目录。结构详见 docs/CrowdsourcedBeliefMap.md §6
    bool Load(const std::string& dir);
    bool Save(const std::string& dir) const;

    // 元数据 KV：用于把上层信息（例如 robot_id → bit 映射）随主地图一起持久化。
    // - SetMeta/GetMeta 操作内存映射；Load/Save 时会自动从/向 meta.txt 同步。
    // - 已被仓库使用的 key：voxel_size、format_version。请上层使用形如 "merger.robotbit.xxx"
    //   的命名空间式 key，避免冲突。
    void                    SetMeta(const std::string& key, const std::string& value);
    bool                    HasMeta(const std::string& key) const;
    std::string             GetMeta(const std::string& key, const std::string& def = "") const;
    std::vector<std::pair<std::string, std::string>> GetAllMeta() const;

    // 把一组体素（key, centroid, descriptor）以"已被多数贡献者高置信度确认"的状态
    // 直接灌入主存储。用于初始建图场景：第一次建图就当成"权威种子"，
    // 后续任何 min_contributors 阈值都不会把它们打成 pending。
    void SeedVoxels(const std::vector<std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>>& voxels,
                    float seed_log_odds  = 2.2f,
                    int   seed_observers = 32,
                    uint32_t seed_mask   = 0xFFFFFFFFu,
                    int64_t  ts_us       = 0);

    // Clears occupancy state while preserving metadata. This is deliberately
    // separate from normal Bayesian updating and is used only when unchanged
    // RGB-D prior routes are jointly optimized and re-seeded from raw depth
    // observations.
    void ClearVoxels();

    // 调试 / 可视化用：拿出全部体素（拷贝）
    std::vector<BeliefVoxel> Snapshot() const;

    struct CommittedGeometryVoxel {
        VoxelKey key;
        Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    };

    // RGB-D visibility probing only needs compact committed geometry, not
    // descriptors and the full Bayesian history of every voxel.
    std::vector<CommittedGeometryVoxel> CommittedGeometry() const;

private:
    float mVoxelSize;
    mutable std::mutex mMutex;
    std::unordered_map<VoxelKey, BeliefVoxel, VoxelKeyHash> mVoxels;
    std::unordered_map<std::string, std::string> mMeta;
};

} // namespace ORB_SLAM3

#endif // BELIEFMAP_H
