#ifndef BELIEFMAPMERGER_H
#define BELIEFMAPMERGER_H

#include "BeliefMap.h"
#include "ObservationDelta.h"

#include <string>
#include <unordered_map>

namespace ORB_SLAM3 {

class BeliefMapMerger {
public:
    struct Config {
        // One finalized monocular scan supplies separated-view evidence;
        // a probability crossing is the only add/remove decision. Other
        // callers retain the legacy route-level evidence policy.
        bool simpleWholeScanFusion = false;
        int maximumEvidenceViews = 8;
        float minimumEvidenceBaselineM = 0.05f;
        double minimumEvidenceTimeGapS = 0.25;
        float sparseVisibilityDepthToleranceM = 0.15f;
        // 对称随机游走：commit/forget 距 0.5 等距（log_odds = ±1.39）
        float commitThresh    = 0.8f;
        float forgetThresh    = 0.2f;
        // 单目稀疏 SLAM 中，hit 是强证据，miss 只是"本轮没形成稳定点"的弱证据。
        // 因此 miss 默认弱于 hit，避免同一路径重复扫描时把未命中的静态体素快速误删。
        float L_HIT           = +1.40f;
        float L_MISS          = -0.55f;
        // 旧体素投影到新关键帧后，若局部 ORB 描述符仍匹配，给一个弱正向确认。
        // 它表示"旧物体仍被看见"，比新点 hit 弱，但能抵消稀疏建图漏点造成的假删除。
        float L_PROJECT_CONFIRM = +0.45f;
        // RGB-D 射线明确穿过旧体素时的自由空间证据。每轮最多累计
        // maxRayFreeObservations 次，避免单段视频因关键帧过密而过度删除。
        float L_RAY_FREE      = -0.75f;
        // 上限砍半：状态不会"过度自信"，翻转所需观测数随之减半
        float L_CLAMP         = 2.5f;
        float decayAlpha      = 1.0f;   // 1.0 = 不衰减；任何 < 1 都会主动腐蚀已建立的认知
        // 3-4 台设备众包：新增点必须 ≥2 个不同机器人共同确认，杜绝单机错误。
        // demote 使用下面的 miss 强度门槛；不直接复用新增点的贡献者约束。
        int   minContributors = 2;
        // 视角覆盖：promote 时要求至少 N 个不同视角 bin（popcount(view_bins) ≥ N）
        // 0 关闭。典型 2~4：阻挡单视角孤立噪点进入主图。
        int   minViewBins     = 0;
        // 已提交体素的删除门槛：belief 跌破 forget 之后，还必须满足 miss 次数
        // 和 miss 占比约束。这样变化区域仍会在多轮一致 miss 后删除，而静态区域
        // 不会因为少量稀疏重建漏点立刻从主地图消失。
        int   minDemoteMisses = 6;
        float minDemoteMissRatio = 0.18f;
        // RGB-D 的可靠自由空间由独立贡献者计数。达到该数量后仍要求
        // belief 与 miss 次数过门槛，但不再受初始种子的历史正观测比例压制。
        // 0 保持单目旧行为；RGB-D 推荐 2。
        int   minDemoteFreeSpaceContributors = 0;
        // miss 时按视角覆盖度放大 |L_MISS|：实际 L = L_MISS × (1 + boost × ViewCoverage)。
        // 0 = 不偏不倚（推荐）；> 0 会让高覆盖体素的 miss 比 hit 更重，整体偏向删除。
        float viewMissBoost   = 0.0f;

        // 投影可观测模型：旧体素在关键帧投影附近必须有足够特征证据，才算一次有效探测。
        // matched → 弱 confirm；textured but unmatched → miss；no local feature → unknown。
        bool  enableProjectionProbe = true;
        float projectionSearchRadiusPx = 12.0f;
        int   projectionDescMatchThreshold = 80;
        int   minMissTexturedViews = 2;
        int   minConfirmMatchedViews = 1;

        // 单目保留基于视锥/描述符的弱 miss；RGB-D 应关闭它并只使用
        // 有实测深度终点的 ray-free 证据。
        bool  enableViewBasedMisses = true;
        bool  enableRayFreeSpace = true;
        int   minRayFreeViews = 2;
        int   maxRayFreeObservations = 3;

        // Direct RGB-D old-voxel projection is more reliable than a sampled
        // generic ray. It needs a multi-keyframe consensus, may override only
        // neighbouring (not exact) occupied hits, and accumulates a bounded
        // amount of stronger free-space evidence per route.
        bool  enableProjectedDepthFreeSpace = true;
        int   minProjectedFreeViews = 3;
        int   projectedFreeConsensusMargin = 2;
        int   maxProjectedFreeObservations = 4;
        int   projectedHitProtectionRadiusVoxels = 0;
        float L_PROJECTED_FREE = -1.0f;

        // 深度射线会因像素抽样在薄物体上留下孔洞。对当前未命中、周围又有
        // 多条可靠自由射线的已提交体素，在连通区域内补齐同等强度的 miss。
        // 当前 occupied hit 邻域具有最高优先级，防止位姿小误差侵蚀静态表面。
        bool  enableCoherentFreeSpace = true;
        int   coherentFreeRadiusVoxels = 2;
        int   coherentMinFreeNeighbors = 4;
        int   coherentMinComponentSize = 4;
        int   coherentHitProtectionRadiusVoxels = 2;
        int   coherentFreeObservations = 3;

        // 新增点候选层：未提交体素先作为 candidate 保留，只有具备局部簇支撑
        // 和足够点数/观测次数后才 promote 到最终地图。
        int   minCandidatePositive = 1;
        int   minCandidateClusterSize = 2;
        float minCandidateWeight = 2.0f;
        // RGB-D candidates must be observed by this many distinct keyframes
        // in the current route before they can be promoted. Low-support hits
        // remain in the candidate layer and may accumulate on later routes.
        int   minCandidateViews = 1;

        // RGB-D reversible deletion.  A demoted voxel is kept as a
        // tombstone, so a later occupied depth observation can restore it
        // without rebuilding its history from scratch.
        bool enableSoftDelete = false;
        bool enableTombstoneRecovery = false;
        int  minTombstoneRestoreViews = 2;
        float tombstoneRestoreBelief = 0.5f;

        // Evidence-constrained neighbourhood carving.  This is deliberately
        // separate from coherent free-space inference: it starts from a
        // voxel that already passes the normal demotion rule and only expands
        // through nearby voxels supported by current free-space observations.
        bool enableNeighborhoodCarving = false;
        int  neighborhoodCarveRadiusVoxels = 1;
        int  neighborhoodCarveMinFreeViews = 2;
        int  neighborhoodCarveMinFreeNeighbors = 2;
        int  neighborhoodCarveEvidenceObservations = 2;
        int  neighborhoodCarveHitProtectionRadiusVoxels = 1;
        float L_NEIGHBOR_CARVE = -0.75f;
    };

    struct MergeReport {
        size_t voxels_observed         = 0;
        size_t voxels_added_to_map     = 0;
        size_t voxels_removed_from_map = 0;
        size_t voxels_pending          = 0;
        size_t projected_confirmed     = 0;
        size_t projected_missed        = 0;
        size_t projected_unknown       = 0;
        size_t raycast_missed          = 0;
        size_t projected_depth_missed  = 0;
        size_t projected_depth_conflicted = 0;
        size_t coherent_raycast_missed = 0;
        size_t coherent_components     = 0;
        size_t candidate_views_eligible = 0;
        size_t candidate_views_rejected = 0;
        size_t tombstones_restored = 0;
        size_t neighborhood_carve_candidates = 0;
        size_t neighborhood_carve_updates = 0;
        size_t neighborhood_carve_protected = 0;
        size_t neighborhood_carve_removed = 0;
        size_t positive_view_evidence = 0;
        size_t negative_view_evidence = 0;
        size_t occluded_views = 0;
        size_t unsupported_visibility_views = 0;
        // 本轮 commit 的明细（centroid 在 global 坐标系）
        BeliefMap::CommitResult commit;
    };

    BeliefMapMerger(BeliefMap* map, Config cfg);

    // 主入口：吃一个 delta，更新 belief 并执行一次 commit
    MergeReport Merge(const ObservationDelta& delta);

    // 也允许外部独立做 commit
    BeliefMap::CommitResult CommitOnly(
        const std::unordered_set<VoxelKey, VoxelKeyHash>*
            promotionEligible = nullptr);

    // 给当前 robot_id 分配/查询位掩码
    uint32_t  RobotBit(const std::string& robot_id);

    // robot_id ↔ bit 的持久化：写入/读取 BeliefMap 的 meta KV。
    // 调用 BeliefMap::Load 之后立刻 LoadAssignments；BeliefMap::Save 之前 SaveAssignments。
    void LoadAssignments(const BeliefMap& map);
    void SaveAssignments(BeliefMap& map) const;

    // 调试 / 检查
    const std::unordered_map<std::string, uint32_t>& GetAssignments() const {
        return mRobotBitAssign;
    }

    const Config& GetConfig() const { return mCfg; }

private:
    MergeReport MergeWholeScan(const ObservationDelta& delta);
    BeliefMap* mMap;
    Config     mCfg;
    std::unordered_map<std::string, uint32_t> mRobotBitAssign;
    int        mNextBit = 0;
};

} // namespace ORB_SLAM3

#endif // BELIEFMAPMERGER_H
