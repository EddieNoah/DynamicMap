#include "BeliefMapMerger.h"

#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace ORB_SLAM3 {

namespace {
inline Eigen::Vector3f ApplyHomogeneous(const Eigen::Matrix4f& T,
                                        const Eigen::Vector3f& p) {
    Eigen::Vector4f h(p.x(), p.y(), p.z(), 1.f);
    Eigen::Vector4f r = T * h;
    const float w = (std::abs(r.w()) < 1e-9f) ? 1.f : r.w();
    return Eigen::Vector3f(r.x() / w, r.y() / w, r.z() / w);
}

bool IsObservableByView(const BeliefVoxel& v,
                        const ObservationDelta::KeyFrameView& view,
                        float voxelSize,
                        float defaultRadius) {
    const float maxDepth = (view.max_depth > 0.f) ? view.max_depth : defaultRadius;
    if (maxDepth > 0.f) {
        const float d2 = (v.centroid - view.position_in_global).squaredNorm();
        if (d2 > maxDepth * maxDepth) return false;
    }

    const Eigen::Vector3f pc = ApplyHomogeneous(view.T_global_to_camera, v.centroid);
    if (!pc.allFinite() || pc.z() <= 1e-4f) return false;

    if (view.has_pinhole_bounds &&
        std::abs(view.fx) > 1e-6f &&
        std::abs(view.fy) > 1e-6f) {
        const float u = view.fx * (pc.x() / pc.z()) + view.cx;
        const float vv = view.fy * (pc.y() / pc.z()) + view.cy;
        const float pixelMargin = std::max(
            8.0f,
            0.5f * voxelSize / std::max(1e-3f, pc.z()) *
                std::max(std::abs(view.fx), std::abs(view.fy)));
        return u >= view.min_x - pixelMargin &&
               u <= view.max_x + pixelMargin &&
               vv >= view.min_y - pixelMargin &&
               vv <= view.max_y + pixelMargin;
    }

    const float norm = pc.norm();
    if (norm <= 1e-6f) return false;
    const float forwardCos = pc.z() / norm;
    return forwardCos >= view.min_forward_cos;
}

bool IsObservableByAnyView(const BeliefVoxel& v,
                           const ObservationDelta& delta,
                           float voxelSize) {
    for (const auto& view : delta.keyframe_views) {
        if (IsObservableByView(v, view, voxelSize, delta.observable_radius)) {
            return true;
        }
    }
    return false;
}

bool IsValidDescriptor(const cv::Mat& d) {
    if (d.empty() || d.type() != CV_8U || d.total() != 32) return false;
    const uint8_t* p = d.ptr<uint8_t>();
    for (int i = 0; i < 32; ++i) {
        if (p[i] != 0) return true;
    }
    return false;
}

int Hamming32(const cv::Mat& a, const cv::Mat& b) {
    if (!IsValidDescriptor(a) || !IsValidDescriptor(b)) return 256;
    const uint8_t* pa = a.ptr<uint8_t>();
    const uint8_t* pb = b.ptr<uint8_t>();
    int hd = 0;
    for (int i = 0; i < 32; ++i) {
        hd += __builtin_popcount(static_cast<unsigned>(pa[i] ^ pb[i]));
    }
    return hd;
}

struct ProjectionProbeResult {
    bool projected = false;
    bool textured = false;
    bool matched = false;
    bool occluded = false;
    bool background_supported = false;
    float u = 0.f;
    float v = 0.f;
    Eigen::Vector3f view_dir = Eigen::Vector3f::Zero();
    cv::Mat matched_descriptor;
};

bool ProjectToView(const BeliefVoxel& voxel,
                   const ObservationDelta::KeyFrameView& view,
                   float voxelSize,
                   float defaultRadius,
                   float& u,
                   float& v,
                   Eigen::Vector3f& viewDir) {
    const float maxDepth = (view.max_depth > 0.f) ? view.max_depth : defaultRadius;
    if (maxDepth > 0.f) {
        const float d2 = (voxel.centroid - view.position_in_global).squaredNorm();
        if (d2 > maxDepth * maxDepth) return false;
    }

    const Eigen::Vector3f pc = ApplyHomogeneous(view.T_global_to_camera, voxel.centroid);
    if (!pc.allFinite() || pc.z() <= 1e-4f) return false;

    viewDir = voxel.centroid - view.position_in_global;

    if (!view.has_pinhole_bounds ||
        std::abs(view.fx) <= 1e-6f ||
        std::abs(view.fy) <= 1e-6f) {
        const float norm = pc.norm();
        if (norm <= 1e-6f) return false;
        const float forwardCos = pc.z() / norm;
        return forwardCos >= view.min_forward_cos;
    }

    u = view.fx * (pc.x() / pc.z()) + view.cx;
    v = view.fy * (pc.y() / pc.z()) + view.cy;
    const float pixelMargin = std::max(
        8.0f,
        0.5f * voxelSize / std::max(1e-3f, pc.z()) *
            std::max(std::abs(view.fx), std::abs(view.fy)));
    return u >= view.min_x - pixelMargin &&
           u <= view.max_x + pixelMargin &&
           v >= view.min_y - pixelMargin &&
           v <= view.max_y + pixelMargin;
}

ProjectionProbeResult ProbeProjectedVoxel(
    const BeliefVoxel& voxel,
    const ObservationDelta::KeyFrameView& view,
    float voxelSize,
    float defaultRadius,
    float searchRadiusPx,
    int descMatchThreshold,
    float sparseDepthTolerance = -1.f) {

    ProjectionProbeResult out;
    if (!ProjectToView(voxel, view, voxelSize, defaultRadius,
                       out.u, out.v, out.view_dir)) {
        return out;
    }
    out.projected = true;

    if (!IsValidDescriptor(voxel.descriptor)) {
        return out;
    }

    if (!view.has_pinhole_bounds ||
        view.features.empty() ||
        view.feature_grid.empty() ||
        view.feature_grid_cols <= 0 ||
        view.feature_grid_rows <= 0 ||
        view.feature_grid_width_inv <= 0.f ||
        view.feature_grid_height_inv <= 0.f) {
        return out;
    }

    const float radius = std::max(4.0f, searchRadiusPx);
    const float r2 = radius * radius;
    const int minCx = std::max(0, static_cast<int>(
        std::floor((out.u - radius - view.min_x) * view.feature_grid_width_inv)));
    const int maxCx = std::min(view.feature_grid_cols - 1, static_cast<int>(
        std::floor((out.u + radius - view.min_x) * view.feature_grid_width_inv)));
    const int minCy = std::max(0, static_cast<int>(
        std::floor((out.v - radius - view.min_y) * view.feature_grid_height_inv)));
    const int maxCy = std::min(view.feature_grid_rows - 1, static_cast<int>(
        std::floor((out.v + radius - view.min_y) * view.feature_grid_height_inv)));
    if (minCx > maxCx || minCy > maxCy) return out;

    int bestDist = std::numeric_limits<int>::max();
    int bestIdx = -1;
    const float oldDepth = ApplyHomogeneous(
        view.T_global_to_camera, voxel.centroid).z();
    for (int cy = minCy; cy <= maxCy; ++cy) {
        for (int cx = minCx; cx <= maxCx; ++cx) {
            const auto& cell = view.feature_grid[
                static_cast<size_t>(cy * view.feature_grid_cols + cx)];
            for (int idx : cell) {
                if (idx < 0 || idx >= static_cast<int>(view.features.size())) continue;
                const auto& f = view.features[static_cast<size_t>(idx)];
                const float dx = f.x - out.u;
                const float dy = f.y - out.v;
                if (dx * dx + dy * dy > r2) continue;
                if (sparseDepthTolerance >= 0.f &&
                    std::isfinite(f.landmark_depth) && f.landmark_depth > 0.f) {
                    if (f.landmark_depth < oldDepth - sparseDepthTolerance)
                        out.occluded = true;
                    if (f.landmark_depth > oldDepth + sparseDepthTolerance &&
                        IsValidDescriptor(f.descriptor))
                        out.background_supported = true;
                }
                out.textured = true;
                const int hd = Hamming32(voxel.descriptor, f.descriptor);
                if (hd < bestDist) {
                    bestDist = hd;
                    bestIdx = idx;
                }
            }
        }
    }

    if (bestIdx >= 0 && bestDist <= descMatchThreshold) {
        out.matched = true;
        out.matched_descriptor =
            view.features[static_cast<size_t>(bestIdx)].descriptor.clone();
    }
    if (sparseDepthTolerance >= 0.f && out.occluded) out.matched = false;
    return out;
}

bool IndependentView(const ObservationDelta::KeyFrameView& view,
                     const ObservationDelta::KeyFrameView& previous,
                     float minimumBaseline, double minimumTimeGap) {
    const uint64_t unknown = std::numeric_limits<uint64_t>::max();
    if (view.frame_id != unknown && view.frame_id == previous.frame_id)
        return false;
    if (view.position_in_global.allFinite() &&
        previous.position_in_global.allFinite() &&
        (view.position_in_global - previous.position_in_global).norm() >=
            std::max(1.e-4f, minimumBaseline)) return true;
    if (std::isfinite(view.timestamp) && view.timestamp >= 0.0 &&
        std::isfinite(previous.timestamp) && previous.timestamp >= 0.0 &&
        view.timestamp - previous.timestamp >= std::max(1.e-3, minimumTimeGap))
        return true;
    return false;
}

bool HasVoxelWithin(
    const std::unordered_set<VoxelKey, VoxelKeyHash>& voxels,
    const VoxelKey& center,
    int radius) {
    radius = std::max(0, radius);
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dz = -radius; dz <= radius; ++dz) {
                if (voxels.find(VoxelKey{
                        center.x + dx, center.y + dy, center.z + dz}) !=
                    voxels.end()) {
                    return true;
                }
            }
        }
    }
    return false;
}

int CountVoxelsWithin(
    const std::unordered_set<VoxelKey, VoxelKeyHash>& voxels,
    const VoxelKey& center,
    int radius) {
    radius = std::max(0, radius);
    int count = 0;
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dz = -radius; dz <= radius; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                if (voxels.find(VoxelKey{
                        center.x + dx, center.y + dy, center.z + dz}) !=
                    voxels.end()) {
                    ++count;
                }
            }
        }
    }
    return count;
}
} // namespace

BeliefMapMerger::BeliefMapMerger(BeliefMap* map, Config cfg)
    : mMap(map), mCfg(std::move(cfg)) {}

uint32_t BeliefMapMerger::RobotBit(const std::string& robot_id) {
    auto it = mRobotBitAssign.find(robot_id);
    if (it != mRobotBitAssign.end()) return it->second;
    if (mNextBit >= 32) {
        std::cerr << "[BeliefMapMerger] robot 数量已超过 32，"
                     "新 robot " << robot_id << " 将与 bit0 冲突" << std::endl;
        mRobotBitAssign[robot_id] = 1u;
        return 1u;
    }
    uint32_t bit = (1u << mNextBit++);
    mRobotBitAssign[robot_id] = bit;
    return bit;
}

void BeliefMapMerger::LoadAssignments(const BeliefMap& map) {
    mRobotBitAssign.clear();
    mNextBit = 0;

    // 期望格式：
    //   merger.robotbit.count=N
    //   merger.robotbit.0=robot01:1
    //   merger.robotbit.1=robot02:2
    //   ...
    std::string countStr = map.GetMeta("merger.robotbit.count", "");
    if (countStr.empty()) return;
    int count = 0;
    try { count = std::stoi(countStr); } catch (...) { count = 0; }

    int maxBitIndex = -1;
    for (int i = 0; i < count; ++i) {
        std::string entry = map.GetMeta("merger.robotbit." + std::to_string(i), "");
        if (entry.empty()) continue;
        auto sep = entry.find(':');
        if (sep == std::string::npos) continue;
        std::string rid = entry.substr(0, sep);
        uint32_t bit = 0;
        try { bit = static_cast<uint32_t>(std::stoul(entry.substr(sep + 1))); }
        catch (...) { continue; }
        if (bit == 0) continue;
        mRobotBitAssign[rid] = bit;

        // 推导 bit 索引（用于恢复 mNextBit）
        for (int b = 0; b < 32; ++b) {
            if (bit == (1u << b)) {
                if (b > maxBitIndex) maxBitIndex = b;
                break;
            }
        }
    }
    mNextBit = maxBitIndex + 1;
    if (mNextBit < 0) mNextBit = 0;
    if (mNextBit > 32) mNextBit = 32;

    std::cout << "[BeliefMapMerger] LoadAssignments: "
              << mRobotBitAssign.size() << " 个 robot；nextBit=" << mNextBit
              << std::endl;
}

void BeliefMapMerger::SaveAssignments(BeliefMap& map) const {
    map.SetMeta("merger.robotbit.count", std::to_string(mRobotBitAssign.size()));
    int i = 0;
    for (const auto& kv : mRobotBitAssign) {
        std::ostringstream oss;
        oss << kv.first << ":" << kv.second;
        map.SetMeta("merger.robotbit." + std::to_string(i), oss.str());
        ++i;
    }
}

BeliefMap::CommitResult BeliefMapMerger::CommitOnly(
    const std::unordered_set<VoxelKey, VoxelKeyHash>* promotionEligible) {
    return mMap->Commit(mCfg.commitThresh, mCfg.forgetThresh,
                        mCfg.minContributors, mCfg.minViewBins,
                        mCfg.minDemoteMisses, mCfg.minDemoteMissRatio,
                        mCfg.minDemoteFreeSpaceContributors,
                        mCfg.minCandidatePositive,
                        mCfg.minCandidateClusterSize,
                        mCfg.minCandidateWeight,
                        promotionEligible,
                        mCfg.enableSoftDelete);
}

BeliefMapMerger::MergeReport BeliefMapMerger::Merge(const ObservationDelta& delta) {
    MergeReport rep;
    if (!mMap) return rep;

    if (std::abs(delta.voxel_size - mMap->VoxelSize()) > 1e-5f) {
        std::cerr << "[BeliefMapMerger] delta.voxel_size=" << delta.voxel_size
                  << " 与主地图 " << mMap->VoxelSize() << " 不一致，拒收" << std::endl;
        return rep;
    }

    if (mCfg.simpleWholeScanFusion) return MergeWholeScan(delta);

    const uint32_t bit = RobotBit(delta.robot_id);

    const bool appearanceOnlyRoute = !delta.hits.empty() &&
        std::all_of(delta.hits.begin(), delta.hits.end(),
                    [](const ObservationDelta::Hit& hit) {
                        return hit.appearance_only;
                    });

    // 0. 先做时间衰减（如果配置了）
    if (!appearanceOnlyRoute && mCfg.decayAlpha < 1.0f)
        mMap->DecayAll(mCfg.decayAlpha);

    // KF 点云：hit 阶段用来找最近 KF 算 view_dir；miss 阶段作为旧 delta 的半径兜底
    pcl::PointCloud<pcl::PointXYZ>::Ptr kfCloud(new pcl::PointCloud<pcl::PointXYZ>());
    kfCloud->reserve(delta.kf_positions_in_global.size());
    for (const auto& p : delta.kf_positions_in_global) {
        kfCloud->push_back(pcl::PointXYZ(p.x(), p.y(), p.z()));
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> kfKd;
    if (!kfCloud->empty()) kfKd.setInputCloud(kfCloud);

    // 1. 把 hits 全部当作 positive 写入（同时构造 set 方便后面 miss 计算）
    std::unordered_set<VoxelKey, VoxelKeyHash> hitSet;
    hitSet.reserve(delta.hits.size());
    std::unordered_set<VoxelKey, VoxelKeyHash> promotionEligible;
    promotionEligible.reserve(delta.hits.size());
    std::vector<BeliefMap::VoxelEntry> restoredEntries;
    struct QualifiedFreeEvidence {
        int ray_views = 0;
        int projected_free_views = 0;
        int projected_occupied_views = 0;
        bool ray_qualified = false;
        bool projected_qualified = false;
    };
    std::unordered_map<VoxelKey, QualifiedFreeEvidence, VoxelKeyHash>
        qualifiedFree;
    std::unordered_set<VoxelKey, VoxelKeyHash> reliableFreeSet;
    std::unordered_set<VoxelKey, VoxelKeyHash> coherentFreeSet;
    const int hitProtectionRadius = std::max(
        0, mCfg.coherentHitProtectionRadiusVoxels);
    const int minimumCandidateViews = std::max(1, mCfg.minCandidateViews);
    // 面邻居偏移：±x ±y ±z，用于把"新鲜度"传播到相邻已存在体素
    static constexpr int kFaceNbr[6][3] = {
        { 1, 0, 0},{-1, 0, 0},{ 0, 1, 0},{ 0,-1, 0},{ 0, 0, 1},{ 0, 0,-1}
    };
    for (const auto& h : delta.hits) {
        BeliefVoxel beforeHit;
        if (h.appearance_only &&
            (!mMap->GetVoxel(h.key, beforeHit) ||
             !beforeHit.committed || beforeHit.tombstoned)) continue;
        const bool canRestore = mCfg.enableTombstoneRecovery &&
            (h.source_mask & EvidenceSensorDepth) != 0 &&
            std::max(1, h.n_views) >=
                std::max(1, mCfg.minTombstoneRestoreViews) &&
            mMap->GetVoxel(h.key, beforeHit) && beforeHit.tombstoned;
        const float w = static_cast<float>(std::max(1, h.n_points));
        // view_dir = 最近 KF → 体素 centroid 的归一化方向
        Eigen::Vector3f view_dir = Eigen::Vector3f::Zero();
        if (!kfCloud->empty()) {
            pcl::PointXYZ q(h.centroid.x(), h.centroid.y(), h.centroid.z());
            std::vector<int> idx; std::vector<float> sq;
            if (kfKd.nearestKSearch(q, 1, idx, sq) > 0 && !idx.empty()) {
                const auto& kp = (*kfCloud)[idx[0]];
                view_dir = h.centroid - Eigen::Vector3f(kp.x, kp.y, kp.z);
            }
        }
        mMap->UpsertObservation(h.key, /*positive=*/true, mCfg.L_HIT,
                                h.descriptor, h.centroid,
                                bit, delta.ts_us, /*weight=*/w,
                                view_dir, mCfg.L_CLAMP,
                                /*reliable_free_space=*/false,
                                /*update_geometry=*/!h.appearance_only);
        if (canRestore) {
            BeliefMap::VoxelEntry restored;
            if (mMap->RestoreTombstone(
                    h.key, mCfg.tombstoneRestoreBelief, &restored)) {
                restoredEntries.push_back(restored);
                ++rep.tombstones_restored;
            }
        }
        hitSet.insert(h.key);
        if (!h.appearance_only &&
            std::max(1, h.n_views) >= minimumCandidateViews) {
            promotionEligible.insert(h.key);
            ++rep.candidate_views_eligible;
        } else {
            ++rep.candidate_views_rejected;
        }
        ++rep.voxels_observed;
    }

    // Appearance refresh cannot trigger any negative observation, global
    // decay, unrelated candidate commit or deletion. Ordinary hit routes
    // keep the existing geometry/commit behavior below.
    if (appearanceOnlyRoute) return rep;

    // 2. RGB-D free-space evidence. Generic sampled rays retain conservative
    // neighbourhood protection. Direct old-voxel depth probes use their own
    // free/occupied consensus and protect only an exact current hit.
    if ((mCfg.enableRayFreeSpace || mCfg.enableProjectedDepthFreeSpace) &&
        !delta.free_space.empty()) {
        qualifiedFree.reserve(delta.free_space.size());
        const int minimumViews = std::max(1, mCfg.minRayFreeViews);
        const int minimumProjectedViews = std::max(
            1, mCfg.minProjectedFreeViews);
        const int projectedConsensusMargin = std::max(
            0, mCfg.projectedFreeConsensusMargin);
        for (const auto& free : delta.free_space) {
            QualifiedFreeEvidence evidence;
            bool keep = false;
            if (mCfg.enableRayFreeSpace &&
                (free.source_mask & EvidenceSensorDepth) != 0 &&
                free.n_views >= minimumViews) {
                evidence.ray_views = free.n_views;
                evidence.ray_qualified = true;
                keep = true;
            }
            if (mCfg.enableProjectedDepthFreeSpace &&
                (free.source_mask & EvidenceProjectedDepth) != 0) {
                evidence.projected_free_views =
                    free.projected_free_views;
                evidence.projected_occupied_views =
                    free.projected_occupied_views;
                evidence.projected_qualified =
                    free.projected_free_views >= minimumProjectedViews &&
                    free.projected_free_views >=
                        free.projected_occupied_views +
                            projectedConsensusMargin;
                keep = keep || evidence.projected_qualified;
                if (!evidence.projected_qualified &&
                    free.projected_free_views > 0) {
                    ++rep.projected_depth_conflicted;
                }
            }
            if (!keep) continue;
            auto& stored = qualifiedFree[free.key];
            stored.ray_views = std::max(
                stored.ray_views, evidence.ray_views);
            stored.projected_free_views = std::max(
                stored.projected_free_views,
                evidence.projected_free_views);
            stored.projected_occupied_views = std::max(
                stored.projected_occupied_views,
                evidence.projected_occupied_views);
            stored.ray_qualified = stored.ray_qualified ||
                                   evidence.ray_qualified;
            stored.projected_qualified = stored.projected_qualified ||
                                         evidence.projected_qualified;
        }

        // A measured occupied endpoint protects a small neighborhood. This is
        // deliberately evaluated before applying explicit free rays: minor pose
        // or voxel-boundary errors must not carve a still-visible static surface.
        reliableFreeSet.reserve(qualifiedFree.size());

        for (const auto& item : qualifiedFree) {
            const VoxelKey& key = item.first;
            const QualifiedFreeEvidence& evidence = item.second;
            const bool useProjected = evidence.projected_qualified;
            const int protectionRadius = useProjected
                ? std::max(0, mCfg.projectedHitProtectionRadiusVoxels)
                : hitProtectionRadius;
            if (HasVoxelWithin(hitSet, key, protectionRadius)) {
                if (useProjected) ++rep.projected_depth_conflicted;
                continue;
            }
            // Keep the evidence set even when the corresponding old voxel is
            // absent.  Such free cells can still provide local support for a
            // neighbouring retained voxel during the carving pass.
            reliableFreeSet.insert(key);
            if (evidence.ray_qualified &&
                !HasVoxelWithin(hitSet, key, hitProtectionRadius)) {
                coherentFreeSet.insert(key);
            }
            BeliefVoxel voxel;
            if (!mMap->GetVoxel(key, voxel)) continue;
            const int repeats = useProjected
                ? std::min(
                    std::max(1, mCfg.maxProjectedFreeObservations),
                    std::max(1, evidence.projected_free_views))
                : std::min(
                    std::max(1, mCfg.maxRayFreeObservations),
                    std::max(1, evidence.ray_views));
            const float logOdds = useProjected
                ? mCfg.L_PROJECTED_FREE : mCfg.L_RAY_FREE;
            for (int i = 0; i < repeats; ++i) {
                mMap->UpsertObservation(
                    key, /*positive=*/false, logOdds,
                    cv::Mat(), voxel.centroid, bit, delta.ts_us,
                    /*weight=*/0.f, Eigen::Vector3f::Zero(), mCfg.L_CLAMP,
                    /*reliable_free_space=*/true);
                ++rep.voxels_observed;
            }
            if (useProjected) {
                ++rep.projected_depth_missed;
            } else {
                ++rep.raycast_missed;
            }

            // Coherent hole filling remains tied to conservative generic rays.
            // A projected probe may bypass neighbouring hits for its exact old
            // voxel, but must not use that bypass to erode unknown neighbours.
            // reliableFreeSet was populated above for both direct ray and
            // projected-depth evidence; the latter is intentionally allowed
            // to support only the bounded carve pass below.
        }

        if (mCfg.enableCoherentFreeSpace && !coherentFreeSet.empty()) {
            const auto snapshot = mMap->Snapshot();
            std::unordered_set<VoxelKey, VoxelKeyHash> coherentCandidates;
            std::unordered_set<VoxelKey, VoxelKeyHash> inferredCandidates;
            coherentCandidates.reserve(snapshot.size() / 8 + 1);
            inferredCandidates.reserve(snapshot.size() / 16 + 1);
            const int freeRadius = std::max(1, mCfg.coherentFreeRadiusVoxels);
            const int minimumNeighbors = std::max(
                1, mCfg.coherentMinFreeNeighbors);

            for (const BeliefVoxel& voxel : snapshot) {
                if (!voxel.committed || !voxel.centroid.allFinite()) continue;
                if (HasVoxelWithin(hitSet, voxel.key, hitProtectionRadius)) continue;
                if (coherentFreeSet.find(voxel.key) != coherentFreeSet.end()) {
                    coherentCandidates.insert(voxel.key);
                    continue;
                }
                if (CountVoxelsWithin(
                        coherentFreeSet, voxel.key, freeRadius) >=
                    minimumNeighbors) {
                    coherentCandidates.insert(voxel.key);
                    inferredCandidates.insert(voxel.key);
                }
            }

            std::unordered_set<VoxelKey, VoxelKeyHash> visited;
            visited.reserve(coherentCandidates.size());
            const int minimumComponent = std::max(
                1, mCfg.coherentMinComponentSize);
            const int inferredRepeats = std::max(
                1, mCfg.coherentFreeObservations);
            for (const VoxelKey& seed : coherentCandidates) {
                if (visited.find(seed) != visited.end()) continue;
                std::vector<VoxelKey> stack{seed};
                std::vector<VoxelKey> component;
                visited.insert(seed);
                while (!stack.empty()) {
                    const VoxelKey current = stack.back();
                    stack.pop_back();
                    component.push_back(current);
                    for (int dx = -1; dx <= 1; ++dx) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dz = -1; dz <= 1; ++dz) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                const VoxelKey neighbor{
                                    current.x + dx,
                                    current.y + dy,
                                    current.z + dz};
                                if (coherentCandidates.find(neighbor) ==
                                        coherentCandidates.end() ||
                                    visited.find(neighbor) != visited.end()) {
                                    continue;
                                }
                                visited.insert(neighbor);
                                stack.push_back(neighbor);
                            }
                        }
                    }
                }
                if (static_cast<int>(component.size()) < minimumComponent) {
                    continue;
                }
                ++rep.coherent_components;
                for (const VoxelKey& key : component) {
                    if (inferredCandidates.find(key) ==
                        inferredCandidates.end()) {
                        continue;
                    }
                    BeliefVoxel voxel;
                    if (!mMap->GetVoxel(key, voxel)) continue;
                    for (int i = 0; i < inferredRepeats; ++i) {
                        mMap->UpsertObservation(
                            key, /*positive=*/false, mCfg.L_RAY_FREE,
                            cv::Mat(), voxel.centroid, bit, delta.ts_us,
                            /*weight=*/0.f, Eigen::Vector3f::Zero(),
                            mCfg.L_CLAMP,
                            /*reliable_free_space=*/true);
                        ++rep.voxels_observed;
                    }
                    ++rep.coherent_raycast_missed;
                }
            }
        }
    }
    // 2. 邻域新鲜度传播：每个 hit 顺手刷它 6 个面邻居的 last_update_us。
    //    语义：本轮被看见的位置，其紧邻已存在体素也算"最近被光顾"。
    //    只触碰已存在体素；不动 log_odds / Welford / view_bins / contributor_mask。
    //    放在 hit 全部写完之后做：避免邻居刚被刷新就被 miss 阶段覆盖时间戳。
    for (const auto& h : delta.hits) {
        for (int n = 0; n < 6; ++n) {
            VoxelKey nk{ h.key.x + kFaceNbr[n][0],
                         h.key.y + kFaceNbr[n][1],
                         h.key.z + kFaceNbr[n][2] };
            if (hitSet.find(nk) != hitSet.end()) continue;   // 自身已在本轮 hit
            mMap->RefreshTimestamp(nk, delta.ts_us);
        }
    }

    // 2. 构造可观测性掩码：优先使用关键帧投影 + 局部 ORB 探测；
    //    旧 delta 无视锥/特征时退回半径走廊。
    if (mCfg.enableViewBasedMisses && !delta.keyframe_views.empty()) {
        for (const auto& v : mMap->Snapshot()) {
            if (hitSet.find(v.key) != hitSet.end()) continue; // 已 hit

            int texturedMissViews = 0;
            int matchedViews = 0;
            bool hadProjection = false;
            Eigen::Vector3f matchedViewDir = Eigen::Vector3f::Zero();
            cv::Mat matchedDescriptor;

            if (mCfg.enableProjectionProbe) {
                for (const auto& view : delta.keyframe_views) {
                    ProjectionProbeResult probe = ProbeProjectedVoxel(
                        v, view, mMap->VoxelSize(), delta.observable_radius,
                        mCfg.projectionSearchRadiusPx,
                        mCfg.projectionDescMatchThreshold);
                    if (!probe.projected) continue;
                    hadProjection = true;
                    if (!probe.textured) continue;
                    if (probe.matched) {
                        ++matchedViews;
                        matchedViewDir = probe.view_dir;
                        matchedDescriptor = probe.matched_descriptor;
                        if (matchedViews >= std::max(1, mCfg.minConfirmMatchedViews)) break;
                    } else {
                        ++texturedMissViews;
                    }
                }
            } else {
                hadProjection = IsObservableByAnyView(v, delta, mMap->VoxelSize());
                texturedMissViews = hadProjection ? std::max(1, mCfg.minMissTexturedViews) : 0;
            }

            if (matchedViews >= std::max(1, mCfg.minConfirmMatchedViews)) {
                mMap->UpsertObservation(v.key, /*positive=*/true, mCfg.L_PROJECT_CONFIRM,
                                        matchedDescriptor, v.centroid,
                                        bit, delta.ts_us, /*weight=*/0.25f,
                                        matchedViewDir, mCfg.L_CLAMP);
                ++rep.voxels_observed;
                ++rep.projected_confirmed;
                continue;
            }

            if (texturedMissViews >= std::max(1, mCfg.minMissTexturedViews)) {
                const float boost = 1.0f + mCfg.viewMissBoost * v.ViewCoverage();
                const float L     = mCfg.L_MISS * boost;
                mMap->UpsertObservation(v.key, /*positive=*/false, L,
                                        cv::Mat(), v.centroid,
                                        bit, delta.ts_us, /*weight=*/0.f,
                                        Eigen::Vector3f::Zero(), mCfg.L_CLAMP);
                ++rep.voxels_observed;
                ++rep.projected_missed;
                continue;
            }

            if (hadProjection) ++rep.projected_unknown;
        }
    } else if (mCfg.enableViewBasedMisses &&
               !kfCloud->empty() && delta.observable_radius > 0.f) {
        const float r2 = delta.observable_radius * delta.observable_radius;
        for (const auto& v : mMap->Snapshot()) {
            if (hitSet.find(v.key) != hitSet.end()) continue; // 已 hit
            pcl::PointXYZ q(v.centroid.x(), v.centroid.y(), v.centroid.z());
            std::vector<int> idx; std::vector<float> sq;
            if (kfKd.nearestKSearch(q, 1, idx, sq) > 0 && !sq.empty() && sq[0] <= r2) {
                // 高 coverage 体素的 miss 更狠：曾经多视角确认 → 本次普遍看不到 = 强证据
                const float boost = 1.0f + mCfg.viewMissBoost * v.ViewCoverage();
                const float L     = mCfg.L_MISS * boost;
                mMap->UpsertObservation(v.key, /*positive=*/false, L,
                                        cv::Mat(), v.centroid,
                                        bit, delta.ts_us, /*weight=*/0.f,
                                        Eigen::Vector3f::Zero(), mCfg.L_CLAMP);
                ++rep.voxels_observed;
            }
        }
    }

    // 3. Evidence-constrained neighbourhood carving.  First identify the
    // voxels that already pass the ordinary demotion rule, then walk only a
    // bounded face-connected neighbourhood.  A neighbour receives extra
    // negative evidence only when the current route also supplies direct or
    // local coherent free-space support.  This preserves static surfaces
    // beside a changed object while removing the thin residual shell caused
    // by voxelisation and sparse depth sampling.
    std::unordered_set<VoxelKey, VoxelKeyHash> carvedCandidates;
    if (mCfg.enableSoftDelete && mCfg.enableNeighborhoodCarving &&
        !reliableFreeSet.empty()) {
        const auto demotionSeeds = mMap->FindCommittedDemotionCandidates(
            mCfg.forgetThresh, mCfg.minDemoteMisses,
            mCfg.minDemoteMissRatio,
            mCfg.minDemoteFreeSpaceContributors);
        std::unordered_set<VoxelKey, VoxelKeyHash> seedSet;
        seedSet.reserve(demotionSeeds.size());
        for (const auto& seed : demotionSeeds) seedSet.insert(seed.key);

        const int radius = std::max(
            1, mCfg.neighborhoodCarveRadiusVoxels);
        const int minimumFreeViews = std::max(
            1, mCfg.neighborhoodCarveMinFreeViews);
        const int minimumFreeNeighbors = std::max(
            1, mCfg.neighborhoodCarveMinFreeNeighbors);
        const int hitProtection = std::max(
            0, mCfg.neighborhoodCarveHitProtectionRadiusVoxels);
        const int extraEvidence = std::max(
            1, mCfg.neighborhoodCarveEvidenceObservations);

        const auto directFreeViews = [&](const VoxelKey& key) {
            if (reliableFreeSet.find(key) == reliableFreeSet.end()) {
                return 0;
            }
            const auto it = qualifiedFree.find(key);
            if (it == qualifiedFree.end()) return 0;
            return std::max(it->second.ray_views,
                            it->second.projected_free_views);
        };
        const auto supportedByCurrentFreeSpace = [&](const VoxelKey& key) {
            return directFreeViews(key) >= minimumFreeViews ||
                   CountVoxelsWithin(
                       reliableFreeSet, key, 1) >= minimumFreeNeighbors;
        };

        std::unordered_set<VoxelKey, VoxelKeyHash> visited;
        visited.reserve(demotionSeeds.size() * 8 + 1);
        std::vector<std::pair<VoxelKey, int>> frontier;
        frontier.reserve(demotionSeeds.size() * 8 + 1);
        for (const auto& seed : demotionSeeds) {
            if (visited.insert(seed.key).second) {
                frontier.emplace_back(seed.key, 0);
            }
        }

        for (size_t index = 0; index < frontier.size(); ++index) {
            const VoxelKey current = frontier[index].first;
            const int depth = frontier[index].second;
            if (depth >= radius) continue;
            for (const auto& offset : kFaceNbr) {
                const VoxelKey neighbor{
                    current.x + offset[0],
                    current.y + offset[1],
                    current.z + offset[2]};
                if (!visited.insert(neighbor).second) continue;
                if (seedSet.find(neighbor) != seedSet.end()) {
                    frontier.emplace_back(neighbor, depth + 1);
                    continue;
                }

                BeliefVoxel voxel;
                if (!mMap->GetVoxel(neighbor, voxel) ||
                    !voxel.committed || voxel.tombstoned) {
                    continue;
                }
                if (HasVoxelWithin(hitSet, neighbor, hitProtection)) {
                    ++rep.neighborhood_carve_protected;
                    continue;
                }
                if (!supportedByCurrentFreeSpace(neighbor)) continue;

                if (carvedCandidates.insert(neighbor).second) {
                    frontier.emplace_back(neighbor, depth + 1);
                }
            }
        }

        rep.neighborhood_carve_candidates = carvedCandidates.size();
        for (const VoxelKey& key : carvedCandidates) {
            BeliefVoxel voxel;
            if (!mMap->GetVoxel(key, voxel) ||
                !voxel.committed || voxel.tombstoned ||
                HasVoxelWithin(hitSet, key, hitProtection)) {
                ++rep.neighborhood_carve_protected;
                continue;
            }
            for (int i = 0; i < extraEvidence; ++i) {
                mMap->UpsertObservation(
                    key, /*positive=*/false, mCfg.L_NEIGHBOR_CARVE,
                    cv::Mat(), voxel.centroid, bit, delta.ts_us,
                    /*weight=*/0.f, Eigen::Vector3f::Zero(), mCfg.L_CLAMP,
                    /*reliable_free_space=*/true);
                ++rep.neighborhood_carve_updates;
                ++rep.voxels_observed;
            }
        }
    }

    // 4. 阈值化提交。所有 hit、普通自由空间和邻域 carving 证据均已
    // 写入后只提交一次，避免邻域操作与主删除之间出现半更新状态。
    // Keep all hits in hitSet for protection and visibility logic, but use a
    // stricter set for candidate promotion. Existing committed voxels are
    // updated normally; only uncommitted additions are gated here.
    auto cr = CommitOnly(&promotionEligible);
    rep.voxels_added_to_map     = cr.promoted.size();
    rep.voxels_removed_from_map = cr.demoted.size();
    rep.voxels_pending          = cr.pending.size();
    for (const auto& entry : cr.demoted) {
        if (carvedCandidates.find(entry.key) != carvedCandidates.end()) {
            ++rep.neighborhood_carve_removed;
        }
    }
    cr.restored = std::move(restoredEntries);
    rep.voxels_added_to_map += cr.restored.size();
    rep.tombstones_restored = cr.restored.size();
    rep.commit                  = std::move(cr);
    return rep;
}

BeliefMapMerger::MergeReport BeliefMapMerger::MergeWholeScan(
    const ObservationDelta& delta) {
    MergeReport report;
    const uint32_t bit = RobotBit(delta.robot_id);
    const int limit = std::max(1, mCfg.maximumEvidenceViews);
    std::unordered_set<VoxelKey, VoxelKeyHash> hits;
    std::unordered_set<VoxelKey, VoxelKeyHash> eligible;
    std::vector<BeliefMap::VoxelEntry> restored;

    // A final SLAM track is one geometric sample. Separated observing views
    // increase occupancy confidence without multiplying its geometric weight.
    for (const auto& hit : delta.hits) {
        if (!hits.insert(hit.key).second) continue;
        BeliefVoxel before;
        const bool existed = mMap->GetVoxel(hit.key, before);
        if (hit.appearance_only &&
            (!existed || !before.committed || before.tombstoned)) continue;
        const int views = std::min(limit, std::max(1, hit.n_views));
        const float weight = static_cast<float>(std::max(1, hit.n_points)) /
                             static_cast<float>(views);
        const bool updateGeometry = !hit.appearance_only &&
                                    (!existed || !before.committed);
        for (int index = 0; index < views; ++index) {
            mMap->UpsertObservation(hit.key, true, mCfg.L_HIT,
                hit.descriptor, hit.centroid, bit, delta.ts_us, weight,
                Eigen::Vector3f::Zero(), mCfg.L_CLAMP, false, updateGeometry);
            ++report.positive_view_evidence;
        }
        ++report.voxels_observed;
        if (hit.appearance_only) continue;
        eligible.insert(hit.key);
        ++report.candidate_views_eligible;
        if (existed && before.tombstoned &&
            mMap->GetBelief(hit.key) >= mCfg.commitThresh) {
            BeliefMap::VoxelEntry entry;
            if (mMap->RestoreTombstone(hit.key, mCfg.commitThresh, &entry))
                restored.push_back(entry);
        }
    }

    const bool appearanceOnly = !delta.hits.empty() &&
        std::all_of(delta.hits.begin(), delta.hits.end(),
            [](const ObservationDelta::Hit& hit) { return hit.appearance_only; });
    if (appearanceOnly) return report;

    // Absence of a sparse landmark is not free space. A negative observation
    // additionally needs a textured, reconstructed background beyond the old
    // voxel. Foreground depth, unknown depth and empty views contribute zero.
    if (mCfg.enableViewBasedMisses) {
        for (const auto& voxel : mMap->Snapshot()) {
            if (voxel.tombstoned || hits.count(voxel.key)) continue;
            int positive = 0, negative = 0;
            bool projected = false;
            const ObservationDelta::KeyFrameView* previous = nullptr;
            std::unordered_set<uint64_t> usedFrames;
            const uint64_t unknown = std::numeric_limits<uint64_t>::max();
            for (const auto& view : delta.keyframe_views) {
                if (positive + negative >= limit) break;
                if ((view.frame_id != unknown && usedFrames.count(view.frame_id)) ||
                    (previous && !IndependentView(view, *previous,
                        mCfg.minimumEvidenceBaselineM,
                        mCfg.minimumEvidenceTimeGapS))) continue;
                const ProjectionProbeResult probe = ProbeProjectedVoxel(
                    voxel, view, mMap->VoxelSize(), delta.observable_radius,
                    mCfg.projectionSearchRadiusPx,
                    mCfg.projectionDescMatchThreshold,
                    std::max(2.f * mMap->VoxelSize(),
                             mCfg.sparseVisibilityDepthToleranceM));
                projected = projected || probe.projected;
                if (!probe.projected) continue;
                if (probe.occluded) {
                    ++report.occluded_views;
                    continue;
                }
                const bool missing = probe.textured &&
                    probe.background_supported && !probe.matched;
                if (!probe.matched && !missing) {
                    ++report.unsupported_visibility_views;
                    continue;
                }
                if (view.frame_id != unknown) usedFrames.insert(view.frame_id);
                previous = &view;
                if (probe.matched) {
                    mMap->UpsertObservation(voxel.key, true,
                        mCfg.L_PROJECT_CONFIRM, probe.matched_descriptor,
                        voxel.centroid, bit, delta.ts_us, 0.25f,
                        probe.view_dir, mCfg.L_CLAMP, false,
                        !voxel.committed);
                    ++positive;
                    ++report.positive_view_evidence;
                } else {
                    mMap->UpsertObservation(voxel.key, false, mCfg.L_MISS,
                        cv::Mat(), voxel.centroid, bit, delta.ts_us, 0.f,
                        Eigen::Vector3f::Zero(), mCfg.L_CLAMP);
                    ++negative;
                    ++report.negative_view_evidence;
                }
            }
            if (positive + negative > 0) ++report.voxels_observed;
            if (positive > 0) ++report.projected_confirmed;
            if (negative > 0) ++report.projected_missed;
            if (projected && positive + negative == 0) ++report.projected_unknown;
        }
    }

    // Thresholds decide; robot diversity and synthetic seed-history ratios
    // do not veto sufficient evidence from this single scan.
    report.commit = mMap->Commit(mCfg.commitThresh, mCfg.forgetThresh,
        1, 0, 1, 0.f, 0, 1, 1, 0.f, &eligible, true);
    report.commit.restored = std::move(restored);
    report.voxels_added_to_map = report.commit.promoted.size() +
                                 report.commit.restored.size();
    report.voxels_removed_from_map = report.commit.demoted.size();
    report.voxels_pending = report.commit.pending.size();
    report.tombstones_restored = report.commit.restored.size();
    return report;
}

} // namespace ORB_SLAM3
