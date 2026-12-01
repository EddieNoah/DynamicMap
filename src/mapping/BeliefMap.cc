#include "BeliefMap.h"
#include "PcdIOUtils.h"

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <boost/filesystem.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unordered_set>

namespace ORB_SLAM3 {

namespace fs_local = boost::filesystem;

BeliefMap::BeliefMap(float voxelSize) : mVoxelSize(voxelSize) {}

size_t BeliefMap::Size() const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mVoxels.size();
}

bool BeliefMap::Has(const VoxelKey& k) const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mVoxels.find(k) != mVoxels.end();
}

float BeliefMap::GetBelief(const VoxelKey& k) const {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (it == mVoxels.end()) return 0.5f;  // 未观测：中立先验
    return it->second.Belief();
}

bool BeliefMap::GetVoxel(const VoxelKey& k, BeliefVoxel& out) const {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (it == mVoxels.end()) return false;
    out = it->second;
    return true;
}

float BeliefMap::QualityAt(const VoxelKey& k,
                           float sigma_ref,
                           int64_t now_us,
                           int   n_expected,
                           double tau_us) const {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (it == mVoxels.end()) return 0.0f;
    if (!it->second.committed || it->second.tombstoned) return 0.0f;
    return it->second.Quality(sigma_ref, now_us, n_expected, tau_us);
}

bool BeliefMap::GetConsensusAnchor(const VoxelKey& k,
                                   int minContributors,
                                   Eigen::Vector3f& outCentroid,
                                   float& outQuality,
                                   float sigma_ref,
                                   int64_t now_us,
                                   int   n_expected,
                                   double tau_us) const {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (it == mVoxels.end()) return false;
    const BeliefVoxel& v = it->second;
    if (!v.committed || v.tombstoned) return false;
    if (v.w_sum <= 0.0) return false;
    int n = __builtin_popcount(v.positive_contributor_mask);
    if (n < minContributors) return false;
    outCentroid = v.centroid;
    outQuality  = v.Quality(sigma_ref, now_us, n_expected, tau_us);
    return true;
}

void BeliefMap::RefreshTimestamp(const VoxelKey& k, int64_t ts_us) {
    if (ts_us <= 0) return;
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (it == mVoxels.end()) return;
    if (ts_us > it->second.last_update_us) {
        it->second.last_update_us = ts_us;
    }
}

namespace {
// 把单位方向向量映射到 32 bin 球面直方图（8 方位角 × 4 高度角）。
// 返回 [0,32) 的 bit 索引；零向量返回 -1 表示无效。
inline int DirToBin(const Eigen::Vector3f& dir) {
    float n2 = dir.squaredNorm();
    if (n2 < 1e-12f) return -1;
    Eigen::Vector3f d = dir / std::sqrt(n2);
    // 高度角 elev ∈ [-π/2, π/2] → 4 bin
    float elev = std::asin(std::max(-1.0f, std::min(1.0f, d.z())));
    int eb = static_cast<int>(std::floor((elev + static_cast<float>(M_PI_2))
                                          / static_cast<float>(M_PI) * 4.0f));
    if (eb < 0) eb = 0; if (eb > 3) eb = 3;
    // 方位角 azim ∈ [-π, π] → 8 bin
    float azim = std::atan2(d.y(), d.x());
    int ab = static_cast<int>(std::floor((azim + static_cast<float>(M_PI))
                                          / static_cast<float>(2.0 * M_PI) * 8.0f));
    if (ab < 0) ab = 0; if (ab > 7) ab = 7;
    return eb * 8 + ab; // [0,32)
}

// 32 字节 ORB 描述符的 Hamming 距离。a/b 必须 32B CV_8U。
inline int DescHamming32(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty()) return 256;
    if (a.type() != CV_8U || b.type() != CV_8U) return 256;
    if (a.total() != 32 || b.total() != 32) return 256;
    const uint8_t* pa = a.ptr<uint8_t>();
    const uint8_t* pb = b.ptr<uint8_t>();
    int hd = 0;
    for (int i = 0; i < 32; ++i) {
        hd += __builtin_popcount(static_cast<unsigned>(pa[i] ^ pb[i]));
    }
    return hd;
}

// 命中阈值：256 bit 的 25%。低于此值视作"与历史描述符一致"。
constexpr int kDescHammingHit = 64;

inline bool HasStrongDemoteEvidence(const BeliefVoxel& v,
                                    int minDemoteMisses,
                                    float minDemoteMissRatio,
                                    int minDemoteFreeSpaceContributors) {
    if (v.n_negative < std::max(1, minDemoteMisses)) return false;
    if (minDemoteFreeSpaceContributors > 0 &&
        __builtin_popcount(v.free_space_contributor_mask) >=
            minDemoteFreeSpaceContributors) {
        return true;
    }
    if (minDemoteMissRatio <= 0.0f) return true;
    const int total = std::max(1, v.n_positive + v.n_negative);
    const float missRatio = static_cast<float>(v.n_negative) /
                            static_cast<float>(total);
    return missRatio >= minDemoteMissRatio;
}
} // namespace

void BeliefMap::UpsertObservation(const VoxelKey& k,
                                  bool positive,
                                  float L_obs,
                                  const cv::Mat& descriptor,
                                  const Eigen::Vector3f& centroid,
                                  uint32_t robot_bit,
                                  int64_t  ts_us,
                                  float    weight,
                                  const Eigen::Vector3f& view_dir,
                                  float    L_clamp,
                                  bool     reliable_free_space,
                                  bool     update_geometry) {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (!update_geometry &&
        (!positive || it == mVoxels.end() ||
         !it->second.committed || it->second.tombstoned)) return;
    if (it == mVoxels.end()) {
        BeliefVoxel v;
        v.key = k;
        v.first_seen_us = ts_us;
        it = mVoxels.emplace(k, v).first;
    }
    BeliefVoxel& v = it->second;

    const float previousLogOdds = v.log_odds;
    v.log_odds += L_obs;
    v.log_odds = std::max(-L_clamp, std::min(L_clamp, v.log_odds));
    if (!update_geometry) v.log_odds = std::max(previousLogOdds, v.log_odds);

    v.last_update_us = ts_us;
    if (positive) {
        ++v.n_positive;
        ++v.live_positive;
        v.live_positive_contributor_mask |= robot_bit;
        // 描述符一致性：先比对再覆盖
        if (!descriptor.empty() &&
            descriptor.type() == CV_8U &&
            descriptor.total() == 32) {
            if (!v.descriptor.empty()) {
                int hd = DescHamming32(v.descriptor, descriptor);
                if (hd < kDescHammingHit) ++v.desc_match_count;
                ++v.desc_total_count;
                // uint16 溢出防护：滑动衰减（保留比例不变）
                if (v.desc_total_count >= 32000) {
                    v.desc_match_count = static_cast<uint16_t>(v.desc_match_count >> 1);
                    v.desc_total_count = static_cast<uint16_t>(v.desc_total_count >> 1);
                }
            }
            v.descriptor = descriptor.clone();
        }
        // An appearance is not an independent 3-D sample. Preserve every
        // geometric statistic, including view bins, for those positive hits.
        if (update_geometry) {
            // Welford 在线加权均值/方差
            const double w = (weight > 0.f) ? static_cast<double>(weight) : 1.0;
            const Eigen::Vector3d obs(centroid.x(), centroid.y(), centroid.z());
            const double w_new = v.w_sum + w;
            const Eigen::Vector3d delta = obs - v.c_mean;
            v.c_mean += (w / w_new) * delta;
            v.c_M2   += w * delta.cwiseProduct(obs - v.c_mean);
            v.w_sum   = w_new;
            v.centroid = v.c_mean.cast<float>();
            // 视角覆盖：把 KF 视线方向归入对应 bin
            int bin = DirToBin(view_dir);
            if (bin >= 0) v.view_bins |= (1u << bin);
        }
        v.positive_contributor_mask |= robot_bit;
    } else {
        ++v.n_negative;
        if (reliable_free_space) {
            v.free_space_contributor_mask |= robot_bit;
        }
    }
    if ((v.contributor_mask & robot_bit) == 0) {
        v.contributor_mask |= robot_bit;
        ++v.n_observers;
    }
}

void BeliefMap::DecayAll(float alpha) {
    if (alpha >= 1.0f) return;
    std::lock_guard<std::mutex> lock(mMutex);
    for (auto& kv : mVoxels) {
        kv.second.log_odds *= alpha;
    }
}

void BeliefMap::SeedVoxels(
    const std::vector<std::tuple<VoxelKey, Eigen::Vector3f, cv::Mat>>& voxels,
    float seed_log_odds,
    int   seed_observers,
    uint32_t seed_mask,
    int64_t  ts_us) {
    // ts_us==0 时用"现在"作为种子时间戳；否则 Freshness(now) 会立刻把
    // 刚出生的种子判成"无穷陈旧"（last_update_us=0 → age=now → exp(-巨大数)）。
    if (ts_us <= 0) {
        using namespace std::chrono;
        ts_us = duration_cast<microseconds>(
                    system_clock::now().time_since_epoch()).count();
    }
    std::lock_guard<std::mutex> lock(mMutex);
    for (const auto& tup : voxels) {
        const VoxelKey& k        = std::get<0>(tup);
        const Eigen::Vector3f& c = std::get<1>(tup);
        const cv::Mat& d         = std::get<2>(tup);

        BeliefVoxel v;
        v.key              = k;
        v.log_odds         = seed_log_odds;
        v.n_observers      = seed_observers;
        v.n_positive       = seed_observers;
        v.n_negative       = 0;
        v.last_update_us   = ts_us;
        v.first_seen_us    = ts_us;
        v.centroid         = c;
        v.contributor_mask = seed_mask;
        v.positive_contributor_mask = seed_mask;
        v.prior_seed        = true;
        v.live_positive     = 0;
        v.live_positive_contributor_mask = 0;
        v.committed        = true;          // 种子直接进入主地图，跨阈值检测从此开始
        v.tombstoned       = false;
        // Welford 用首次种子作为起点：把 c 看作 seed_observers 次零方差观测
        v.w_sum            = static_cast<double>(std::max(1, seed_observers));
        v.c_mean           = Eigen::Vector3d(c.x(), c.y(), c.z());
        v.c_M2             = Eigen::Vector3d::Zero();
        // 种子假设视角完整（SfM 多视角三角化的产物）
        v.view_bins        = 0xFFFFFFFFu;
        if (!d.empty() && d.type() == CV_8U && d.total() == 32) {
            v.descriptor = d.clone();
        }
        mVoxels[k] = std::move(v);
    }
}

void BeliefMap::ClearVoxels() {
    std::lock_guard<std::mutex> lock(mMutex);
    mVoxels.clear();
}

std::vector<BeliefMap::VoxelEntry>
BeliefMap::FindCommittedDemotionCandidates(
    float forgetThresh,
    int   minDemoteMisses,
    float minDemoteMissRatio,
    int   minDemoteFreeSpaceContributors) const {
    std::vector<VoxelEntry> result;
    std::lock_guard<std::mutex> lock(mMutex);
    result.reserve(mVoxels.size() / 16 + 1);
    for (const auto& item : mVoxels) {
        const BeliefVoxel& v = item.second;
        if (!v.committed || v.tombstoned) continue;
        if (v.Belief() >= forgetThresh ||
            !HasStrongDemoteEvidence(
                v, minDemoteMisses, minDemoteMissRatio,
                minDemoteFreeSpaceContributors)) {
            continue;
        }
        result.push_back(VoxelEntry{
            item.first, v.centroid, v.Belief(), v.n_observers,
            __builtin_popcount(v.positive_contributor_mask)});
    }
    return result;
}

bool BeliefMap::RestoreTombstone(const VoxelKey& k,
                                 float minimumBelief,
                                 VoxelEntry* restored) {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mVoxels.find(k);
    if (it == mVoxels.end() || !it->second.tombstoned) return false;

    BeliefVoxel& v = it->second;
    const float p = std::max(1e-4f, std::min(1.0f - 1e-4f,
                                             minimumBelief));
    const float minimumLogOdds = std::log(p / (1.0f - p));
    v.log_odds = std::max(v.log_odds, minimumLogOdds);
    v.committed = true;
    v.tombstoned = false;
    if (restored) {
        *restored = VoxelEntry{
            k, v.centroid, v.Belief(), v.n_observers,
            __builtin_popcount(v.positive_contributor_mask)};
    }
    return true;
}

BeliefMap::CommitResult BeliefMap::Commit(float commitThresh,
                                          float forgetThresh,
                                          int   minContributors,
                                          int   minViewBins,
                                          int   minDemoteMisses,
                                          float minDemoteMissRatio,
                                          int   minDemoteFreeSpaceContributors,
                                          int   minCandidatePositive,
                                          int   minCandidateClusterSize,
                                          float minCandidateWeight,
                                          const std::unordered_set<
                                              VoxelKey, VoxelKeyHash>*
                                              promotionEligible,
                                          bool retainDemoted) {
    CommitResult result;
    std::lock_guard<std::mutex> lock(mMutex);

    std::unordered_set<VoxelKey, VoxelKeyHash> candidateKeys;
    std::unordered_map<VoxelKey, VoxelEntry, VoxelKeyHash> candidateEntries;

    for (auto it = mVoxels.begin(); it != mVoxels.end(); ) {
        BeliefVoxel& v = it->second;
        const float b  = v.Belief();
        const int nPositiveObservers = __builtin_popcount(v.positive_contributor_mask);
        VoxelEntry entry{ it->first, v.centroid, b, v.n_observers, nPositiveObservers };

        // 已 committed 的体素：belief 跌破 forget 后，仍需足够 miss 证据才 demote。
        // 纯视觉稀疏点云的"没看到点"不是自由空间观测，不能当成强删除证据。
        if (v.committed) {
            if (b < forgetThresh &&
                HasStrongDemoteEvidence(
                    v, minDemoteMisses, minDemoteMissRatio,
                    minDemoteFreeSpaceContributors)) {
                result.demoted.push_back(entry);
                if (retainDemoted) {
                    // Keep a reversible tombstone in the belief repository.
                    // It is absent from committed exports, while its history
                    // remains available for a later occupied-depth recovery.
                    v.committed = false;
                    v.tombstoned = true;
                    ++result.tombstones_retained;
                    ++it;
                } else {
                    it = mVoxels.erase(it);
                }
                continue;
            }
            // 仍然有效；不再列入 promoted/pending（避免被当成新增）
            ++it;
            continue;
        }

        // A retained tombstone is neither a visible map voxel nor a normal
        // candidate.  Keep it until explicit occupied evidence restores it.
        if (v.tombstoned) {
            if (retainDemoted) {
                ++it;
            } else {
                it = mVoxels.erase(it);
            }
            continue;
        }

        // 未 committed 的体素：
        //   - 跌破 forget → 直接擦除（视作 demoted，但既未 commit 也很少出现）
        //   - 跨过 commit ∧ 贡献者足够 ∧ 视角覆盖足够 → promoted，标记 committed
        //   - 其它 → pending（包括视角不足的"单视角孤立点"）
        if (b < forgetThresh) {
            result.demoted.push_back(entry);
            it = mVoxels.erase(it);
            continue;
        }
        const int viewBinsOn = __builtin_popcount(v.view_bins);
        const bool observedInCurrentMerge = !promotionEligible ||
            promotionEligible->find(it->first) != promotionEligible->end();
        if (b >= commitThresh
            && nPositiveObservers >= minContributors
            && viewBinsOn   >= minViewBins
            && v.n_positive >= std::max(1, minCandidatePositive)
            && v.w_sum >= static_cast<double>(std::max(0.0f, minCandidateWeight))
            && observedInCurrentMerge) {
            candidateKeys.insert(it->first);
            candidateEntries.emplace(it->first, entry);
        } else {
            result.pending.push_back(entry);
            if (b < commitThresh) {
                ++result.pending_low_belief;
            } else if (nPositiveObservers < minContributors) {
                ++result.pending_contributors;
            } else if (viewBinsOn < minViewBins) {
                ++result.pending_view_bins;
            } else if (v.n_positive < std::max(1, minCandidatePositive)) {
                ++result.pending_positive_count;
            } else if (v.w_sum < static_cast<double>(
                           std::max(0.0f, minCandidateWeight))) {
                ++result.pending_weight;
            } else {
                ++result.pending_not_current;
            }
        }
        ++it;
    }

    std::unordered_set<VoxelKey, VoxelKeyHash> promotableKeys;
    if (!candidateKeys.empty()) {
        const int minCluster = std::max(1, minCandidateClusterSize);
        if (minCluster <= 1) {
            promotableKeys = candidateKeys;
        } else {
            std::unordered_set<VoxelKey, VoxelKeyHash> visited;
            visited.reserve(candidateKeys.size());
            promotableKeys.reserve(candidateKeys.size());

            for (const auto& seed : candidateKeys) {
                if (visited.find(seed) != visited.end()) continue;

                std::vector<VoxelKey> stack;
                std::vector<VoxelKey> component;
                stack.push_back(seed);
                visited.insert(seed);

                while (!stack.empty()) {
                    const VoxelKey cur = stack.back();
                    stack.pop_back();
                    component.push_back(cur);

                    for (int dx = -1; dx <= 1; ++dx) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dz = -1; dz <= 1; ++dz) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                VoxelKey nb{cur.x + dx, cur.y + dy, cur.z + dz};
                                if (candidateKeys.find(nb) == candidateKeys.end()) continue;
                                if (visited.find(nb) != visited.end()) continue;
                                visited.insert(nb);
                                stack.push_back(nb);
                            }
                        }
                    }
                }

                if (static_cast<int>(component.size()) >= minCluster) {
                    for (const auto& k : component) promotableKeys.insert(k);
                }
            }
        }
    }

    for (const auto& kv : candidateEntries) {
        auto it = mVoxels.find(kv.first);
        if (it == mVoxels.end()) continue;
        if (promotableKeys.find(kv.first) != promotableKeys.end()) {
            it->second.committed = true;
            it->second.tombstoned = false;
            result.promoted.push_back(kv.second);
        } else {
            result.pending.push_back(kv.second);
            ++result.pending_cluster;
        }
    }
    return result;
}

bool BeliefMap::ExportPCD(const std::string& pcdPath, float exportThresh) const {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    {
        std::lock_guard<std::mutex> lock(mMutex);
        cloud->reserve(mVoxels.size());
        for (const auto& kv : mVoxels) {
            if (kv.second.tombstoned ||
                kv.second.Belief() < exportThresh) continue;
            const auto& c = kv.second.centroid;
            cloud->push_back(pcl::PointXYZ(c.x(), c.y(), c.z()));
        }
    }
    cloud->width = static_cast<uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = false;

    fs_local::path dir = fs_local::path(pcdPath).parent_path();
    if (!dir.empty() && !fs_local::exists(dir)) {
        fs_local::create_directories(dir);
    }
    if (cloud->empty()) {
        std::cerr << "[BeliefMap] ExportPCD: 没有跨阈值的体素，跳过写盘" << std::endl;
        return false;
    }
    if (!SavePCDBinaryPortable(pcdPath, *cloud, "BeliefMap")) {
        std::cerr << "[BeliefMap] ExportPCD 失败: " << pcdPath << std::endl;
        return false;
    }
    std::cout << "[BeliefMap] ExportPCD: " << pcdPath
              << "，点数=" << cloud->size() << std::endl;
    return true;
}

bool BeliefMap::ExportCommittedPCD(const std::string& pcdPath) const {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    {
        std::lock_guard<std::mutex> lock(mMutex);
        cloud->reserve(mVoxels.size());
        for (const auto& kv : mVoxels) {
            if (!kv.second.committed || kv.second.tombstoned ||
                !kv.second.centroid.allFinite()) continue;
            const auto& c = kv.second.centroid;
            cloud->push_back(pcl::PointXYZ(c.x(), c.y(), c.z()));
        }
    }
    cloud->width = static_cast<uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = false;

    fs_local::path dir = fs_local::path(pcdPath).parent_path();
    if (!dir.empty() && !fs_local::exists(dir)) fs_local::create_directories(dir);
    if (cloud->empty()) {
        std::cerr << "[RGB-D 最终稠密地图] 没有已提交占据体素，无法导出"
                  << std::endl;
        return false;
    }
    if (!SavePCDBinaryPortable(pcdPath, *cloud, "BeliefMap")) {
        std::cerr << "[RGB-D 最终稠密地图] 导出失败：" << pcdPath
                  << std::endl;
        return false;
    }
    std::cout << "[RGB-D 最终稠密地图] 保存成功：" << pcdPath
              << "，已提交占据体素=" << cloud->size()
              << "，输出点数=" << cloud->size()
              << "，体素边长=" << mVoxelSize << " m" << std::endl;
    return true;
}

bool BeliefMap::ExportCurrentObservedPCD(
    const std::string& pcdPath,
    int minLivePositive,
    int minLiveContributors) const {
    const int minimumPositive = std::max(1, minLivePositive);
    const int minimumContributors = std::max(1, minLiveContributors);
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(
        new pcl::PointCloud<pcl::PointXYZ>());
    {
        std::lock_guard<std::mutex> lock(mMutex);
        cloud->reserve(mVoxels.size());
        for (const auto& kv : mVoxels) {
            const BeliefVoxel& voxel = kv.second;
            if (!voxel.committed || voxel.tombstoned ||
                !voxel.centroid.allFinite() ||
                voxel.live_positive < minimumPositive ||
                __builtin_popcount(voxel.live_positive_contributor_mask) <
                    minimumContributors) {
                continue;
            }
            cloud->push_back(pcl::PointXYZ(
                voxel.centroid.x(), voxel.centroid.y(), voxel.centroid.z()));
        }
    }
    cloud->width = static_cast<uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = false;

    fs_local::path dir = fs_local::path(pcdPath).parent_path();
    if (!dir.empty() && !fs_local::exists(dir)) {
        fs_local::create_directories(dir);
    }
    if (cloud->empty()) {
        std::cerr << "[BeliefMap] ExportCurrentObservedPCD: "
                     "当前观测层为空"
                  << std::endl;
        return false;
    }
    if (!SavePCDBinaryPortable(pcdPath, *cloud, "BeliefMap")) {
        std::cerr << "[BeliefMap] ExportCurrentObservedPCD 失败: "
                  << pcdPath << std::endl;
        return false;
    }
    std::cout << "[BeliefMap] ExportCurrentObservedPCD: " << pcdPath
              << "，当前确认体素=" << cloud->size()
              << " min_hits=" << minimumPositive
              << " min_contributors=" << minimumContributors << std::endl;
    return true;
}

// ----------------------------------------------------------------------------
// 持久化：beliefs.bin（定长 N 字节/体素，版本相关） + descriptors.bin（32 字节/体素）
//          + meta.txt（voxelSize、版本号）
// V1=60B, V2=68B（加 flags+reserved），V3=124B（再加 Welford 字段），
// V4=132B（再加 view_bins + reserved2），V5=136B（再加 desc_match/desc_total），
// V6=136B（把 V5 reserved2 改为 positive_contributor_mask，区分 hit 与 miss），
// V7=140B（增加可靠深度自由空间贡献者掩码），
// V8=148B（显式记录当前更新轮次的正观测计数/贡献者；flags bit2=tombstone）
// ----------------------------------------------------------------------------
namespace {
constexpr uint32_t kBeliefRecordSizeV1 = 60;
constexpr uint32_t kBeliefRecordSizeV2 = 68;
constexpr uint32_t kBeliefRecordSizeV3 = 124;
constexpr uint32_t kBeliefRecordSizeV4 = 132;
constexpr uint32_t kBeliefRecordSizeV5 = 136;
constexpr uint32_t kBeliefRecordSizeV6 = 136;
constexpr uint32_t kBeliefRecordSizeV7 = 140;
constexpr uint32_t kBeliefRecordSizeV8 = 148;

#pragma pack(push, 1)
struct BeliefRecordV1 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
};
struct BeliefRecordV2 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;        // bit0 = committed, bit2 = tombstoned
    uint32_t reserved;
};
struct BeliefRecordV3 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;
    uint32_t reserved;
    double   w_sum;
    double   cm_x, cm_y, cm_z;
    double   M2_x, M2_y, M2_z;
};
struct BeliefRecordV4 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;
    uint32_t reserved;
    double   w_sum;
    double   cm_x, cm_y, cm_z;
    double   M2_x, M2_y, M2_z;
    uint32_t view_bins;
    uint32_t reserved2;
};
struct BeliefRecordV5 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;
    uint32_t reserved;
    double   w_sum;
    double   cm_x, cm_y, cm_z;
    double   M2_x, M2_y, M2_z;
    uint32_t view_bins;
    uint32_t reserved2;
    uint16_t desc_match_count;
    uint16_t desc_total_count;
};
struct BeliefRecordV6 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;
    uint32_t reserved;
    double   w_sum;
    double   cm_x, cm_y, cm_z;
    double   M2_x, M2_y, M2_z;
    uint32_t view_bins;
    uint32_t positive_contributor_mask;
    uint16_t desc_match_count;
    uint16_t desc_total_count;
};
struct BeliefRecordV7 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;
    uint32_t reserved;
    double   w_sum;
    double   cm_x, cm_y, cm_z;
    double   M2_x, M2_y, M2_z;
    uint32_t view_bins;
    uint32_t positive_contributor_mask;
    uint16_t desc_match_count;
    uint16_t desc_total_count;
    uint32_t free_space_contributor_mask;
};
struct BeliefRecordV8 {
    int32_t  ix, iy, iz;
    float    log_odds;
    int32_t  n_observers;
    int32_t  n_positive;
    int32_t  n_negative;
    int64_t  last_update_us;
    int64_t  first_seen_us;
    float    cx, cy, cz;
    uint32_t contributor_mask;
    uint32_t flags;
    uint32_t reserved;
    double   w_sum;
    double   cm_x, cm_y, cm_z;
    double   M2_x, M2_y, M2_z;
    uint32_t view_bins;
    uint32_t positive_contributor_mask;
    uint16_t desc_match_count;
    uint16_t desc_total_count;
    uint32_t free_space_contributor_mask;
    int32_t  live_positive;
    uint32_t live_positive_contributor_mask;
};
#pragma pack(pop)
static_assert(sizeof(BeliefRecordV1) == kBeliefRecordSizeV1, "V1 layout");
static_assert(sizeof(BeliefRecordV2) == kBeliefRecordSizeV2, "V2 layout");
static_assert(sizeof(BeliefRecordV3) == kBeliefRecordSizeV3, "V3 layout");
static_assert(sizeof(BeliefRecordV4) == kBeliefRecordSizeV4, "V4 layout");
static_assert(sizeof(BeliefRecordV5) == kBeliefRecordSizeV5, "V5 layout");
static_assert(sizeof(BeliefRecordV6) == kBeliefRecordSizeV6, "V6 layout");
static_assert(sizeof(BeliefRecordV7) == kBeliefRecordSizeV7, "V7 layout");
static_assert(sizeof(BeliefRecordV8) == kBeliefRecordSizeV8, "V8 layout");

constexpr uint32_t kCurrentFormatVersion = 8;
constexpr uint32_t kFlagCommitted        = 0x1u;
constexpr uint32_t kFlagPriorSeed        = 0x2u;
constexpr uint32_t kFlagTombstoned       = 0x4u;

void InferLegacyEpochEvidence(BeliefVoxel& voxel) {
    const bool seedLike = voxel.committed && voxel.n_positive >= 32 &&
        voxel.positive_contributor_mask == 0xFFFFFFFFu &&
        voxel.view_bins == 0xFFFFFFFFu;
    voxel.prior_seed = seedLike;
    voxel.live_positive = seedLike
        ? std::max(0, voxel.n_positive - 32)
        : std::max(0, voxel.n_positive);
    // Legacy seed masks are synthetic all-ones values, so their real live
    // contributors cannot be recovered. Fresh experiments start from a seed
    // repository with live_positive=0 and V8 records all later contributors.
    voxel.live_positive_contributor_mask = seedLike
        ? 0u : voxel.positive_contributor_mask;
}
} // namespace

void BeliefMap::SetMeta(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> lock(mMutex);
    mMeta[key] = value;
}

bool BeliefMap::HasMeta(const std::string& key) const {
    std::lock_guard<std::mutex> lock(mMutex);
    return mMeta.find(key) != mMeta.end();
}

std::string BeliefMap::GetMeta(const std::string& key, const std::string& def) const {
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mMeta.find(key);
    if (it == mMeta.end()) return def;
    return it->second;
}

std::vector<std::pair<std::string, std::string>> BeliefMap::GetAllMeta() const {
    std::lock_guard<std::mutex> lock(mMutex);
    return { mMeta.begin(), mMeta.end() };
}

bool BeliefMap::Save(const std::string& dir) const {
    if (!fs_local::exists(dir)) fs_local::create_directories(dir);

    const std::string meta = (fs_local::path(dir) / "meta.txt").string();
    const std::string bel  = (fs_local::path(dir) / "beliefs.bin").string();
    const std::string des  = (fs_local::path(dir) / "descriptors.bin").string();

    std::ofstream fmeta(meta);
    if (!fmeta) { std::cerr << "[BeliefMap] meta 写入失败" << std::endl; return false; }
    fmeta << "voxel_size=" << mVoxelSize << "\n"
          << "format_version=" << kCurrentFormatVersion << "\n";
    {
        std::lock_guard<std::mutex> lock(mMutex);
        for (const auto& kv : mMeta) {
            if (kv.first == "voxel_size" || kv.first == "format_version") continue;
            fmeta << kv.first << "=" << kv.second << "\n";
        }
    }
    fmeta.close();

    std::ofstream fbel(bel,  std::ios::binary);
    std::ofstream fdes(des,  std::ios::binary);
    if (!fbel || !fdes) {
        std::cerr << "[BeliefMap] 二进制文件打开失败" << std::endl;
        return false;
    }

    size_t committedCount = 0;
    size_t tombstoneCount = 0;
    std::lock_guard<std::mutex> lock(mMutex);
    for (const auto& kv : mVoxels) {
        const BeliefVoxel& v = kv.second;
        if (v.committed) ++committedCount;
        if (v.tombstoned) ++tombstoneCount;
        BeliefRecordV8 r{};
        r.ix = v.key.x; r.iy = v.key.y; r.iz = v.key.z;
        r.log_odds = v.log_odds;
        r.n_observers = v.n_observers;
        r.n_positive  = v.n_positive;
        r.n_negative  = v.n_negative;
        r.last_update_us = v.last_update_us;
        r.first_seen_us  = v.first_seen_us;
        r.cx = v.centroid.x(); r.cy = v.centroid.y(); r.cz = v.centroid.z();
        r.contributor_mask = v.contributor_mask;
        r.flags = (v.committed ? kFlagCommitted : 0u) |
                  (v.prior_seed ? kFlagPriorSeed : 0u) |
                  (v.tombstoned ? kFlagTombstoned : 0u);
        r.reserved = 0;
        r.w_sum  = v.w_sum;
        r.cm_x   = v.c_mean.x(); r.cm_y = v.c_mean.y(); r.cm_z = v.c_mean.z();
        r.M2_x   = v.c_M2.x();   r.M2_y = v.c_M2.y();   r.M2_z = v.c_M2.z();
        r.view_bins = v.view_bins;
        r.positive_contributor_mask = v.positive_contributor_mask;
        r.desc_match_count = v.desc_match_count;
        r.desc_total_count = v.desc_total_count;
        r.free_space_contributor_mask = v.free_space_contributor_mask;
        r.live_positive = v.live_positive;
        r.live_positive_contributor_mask =
            v.live_positive_contributor_mask;
        fbel.write(reinterpret_cast<const char*>(&r), sizeof(r));

        char desc[32] = {0};
        if (!v.descriptor.empty() &&
            v.descriptor.type() == CV_8U &&
            v.descriptor.total() == 32) {
            std::memcpy(desc, v.descriptor.ptr<uchar>(), 32);
        }
        fdes.write(desc, 32);
    }
    fbel.close(); fdes.close();
    const size_t trackedCount = mVoxels.size();
    const size_t candidateCount = trackedCount >= committedCount + tombstoneCount
        ? trackedCount - committedCount - tombstoneCount : 0;
    std::cout << "[Belief 状态仓库] 保存成功：" << dir
              << "，跟踪体素=" << trackedCount
              << "（已提交=" << committedCount
              << "，候选/未提交=" << candidateCount
              << "，可恢复删除=" << tombstoneCount
              << "；跟踪体素数不是点云点数）" << std::endl;
    return true;
}

bool BeliefMap::Load(const std::string& dir) {
    const std::string meta = (fs_local::path(dir) / "meta.txt").string();
    const std::string bel  = (fs_local::path(dir) / "beliefs.bin").string();
    const std::string des  = (fs_local::path(dir) / "descriptors.bin").string();

    if (!fs_local::exists(meta)) {
        std::cerr << "[BeliefMap] Load: " << meta << " 不存在，按空地图初始化" << std::endl;
        return false;
    }
    std::ifstream fmeta(meta);
    std::string line;
    float fileVoxelSize = mVoxelSize;
    uint32_t fileFormatVersion = 1;
    std::unordered_map<std::string, std::string> loadedMeta;
    while (std::getline(fmeta, line)) {
        auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        std::string k = line.substr(0, pos);
        std::string v = line.substr(pos + 1);
        if (k == "voxel_size") {
            try { fileVoxelSize = std::stof(v); } catch (...) {}
        } else if (k == "format_version") {
            try { fileFormatVersion = static_cast<uint32_t>(std::stoul(v)); }
            catch (...) { fileFormatVersion = 1; }
        } else {
            loadedMeta.emplace(std::move(k), std::move(v));
        }
    }
    if (std::abs(fileVoxelSize - mVoxelSize) > 1e-5f) {
        std::cerr << "[BeliefMap] voxel_size 不匹配 (file=" << fileVoxelSize
                  << ", arg=" << mVoxelSize << ")，按文件值采用" << std::endl;
        mVoxelSize = fileVoxelSize;
    }

    std::ifstream fbel(bel,  std::ios::binary);
    std::ifstream fdes(des,  std::ios::binary);
    if (!fbel) {
        std::cerr << "[BeliefMap] beliefs.bin 不存在" << std::endl;
        return false;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    mVoxels.clear();
    mMeta = std::move(loadedMeta);
    char desc[32];
    if (fileFormatVersion >= 8) {
        BeliefRecordV8 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.positive_contributor_mask;
            v.free_space_contributor_mask = r.free_space_contributor_mask;
            v.prior_seed = (r.flags & kFlagPriorSeed) != 0;
            v.live_positive = std::max(0, r.live_positive);
            v.live_positive_contributor_mask =
                r.live_positive_contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            v.tombstoned = (r.flags & kFlagTombstoned) != 0;
            if (v.tombstoned) v.committed = false;
            v.w_sum  = r.w_sum;
            v.c_mean = Eigen::Vector3d(r.cm_x, r.cm_y, r.cm_z);
            v.c_M2   = Eigen::Vector3d(r.M2_x, r.M2_y, r.M2_z);
            v.view_bins = r.view_bins;
            v.desc_match_count = r.desc_match_count;
            v.desc_total_count = r.desc_total_count;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else if (fileFormatVersion >= 7) {
        BeliefRecordV7 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.positive_contributor_mask;
            v.free_space_contributor_mask = r.free_space_contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            v.w_sum  = r.w_sum;
            v.c_mean = Eigen::Vector3d(r.cm_x, r.cm_y, r.cm_z);
            v.c_M2   = Eigen::Vector3d(r.M2_x, r.M2_y, r.M2_z);
            v.view_bins = r.view_bins;
            v.desc_match_count = r.desc_match_count;
            v.desc_total_count = r.desc_total_count;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else if (fileFormatVersion >= 6) {
        BeliefRecordV6 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.positive_contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            v.w_sum  = r.w_sum;
            v.c_mean = Eigen::Vector3d(r.cm_x, r.cm_y, r.cm_z);
            v.c_M2   = Eigen::Vector3d(r.M2_x, r.M2_y, r.M2_z);
            v.view_bins = r.view_bins;
            v.desc_match_count = r.desc_match_count;
            v.desc_total_count = r.desc_total_count;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else if (fileFormatVersion == 5) {
        BeliefRecordV5 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            // V5 只有总观察者 mask，历史 hit/miss 无法拆分；保守沿用为正向 mask，
            // 使旧仓库保持原有行为，新的 miss 从 V6 起不再提升正向贡献者数。
            v.positive_contributor_mask = r.contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            v.w_sum  = r.w_sum;
            v.c_mean = Eigen::Vector3d(r.cm_x, r.cm_y, r.cm_z);
            v.c_M2   = Eigen::Vector3d(r.M2_x, r.M2_y, r.M2_z);
            v.view_bins = r.view_bins;
            v.desc_match_count = r.desc_match_count;
            v.desc_total_count = r.desc_total_count;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else if (fileFormatVersion == 4) {
        BeliefRecordV4 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            v.w_sum  = r.w_sum;
            v.c_mean = Eigen::Vector3d(r.cm_x, r.cm_y, r.cm_z);
            v.c_M2   = Eigen::Vector3d(r.M2_x, r.M2_y, r.M2_z);
            v.view_bins = r.view_bins;
            // V4 → V5：desc 一致性历史缺失，retain 0/0 → DescConsistency 返回 0.5 中性
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else if (fileFormatVersion == 3) {
        BeliefRecordV3 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            v.w_sum  = r.w_sum;
            v.c_mean = Eigen::Vector3d(r.cm_x, r.cm_y, r.cm_z);
            v.c_M2   = Eigen::Vector3d(r.M2_x, r.M2_y, r.M2_z);
            // V3 → V4 兼容：committed 体素假设全视角，否则空（必须靠新观测重建）
            v.view_bins = v.committed ? 0xFFFFFFFFu : 0u;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else if (fileFormatVersion == 2) {
        BeliefRecordV2 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.contributor_mask;
            v.committed = (r.flags & kFlagCommitted) != 0;
            // V2 → V4 兼容：把现有 centroid 当作 max(n_positive,1) 次零方差观测
            v.w_sum  = static_cast<double>(std::max(1, v.n_positive));
            v.c_mean = Eigen::Vector3d(r.cx, r.cy, r.cz);
            v.c_M2   = Eigen::Vector3d::Zero();
            v.view_bins = v.committed ? 0xFFFFFFFFu : 0u;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    } else {
        BeliefRecordV1 r{};
        while (fbel.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            BeliefVoxel v;
            v.key = {r.ix, r.iy, r.iz};
            v.log_odds = r.log_odds;
            v.n_observers = r.n_observers;
            v.n_positive  = r.n_positive;
            v.n_negative  = r.n_negative;
            v.last_update_us = r.last_update_us;
            v.first_seen_us  = r.first_seen_us;
            v.centroid = Eigen::Vector3f(r.cx, r.cy, r.cz);
            v.contributor_mask = r.contributor_mask;
            v.positive_contributor_mask = r.contributor_mask;
            // V1 没有 committed 字段：把所有体素当作"已 commit 的基线"，
            // 这样下一轮 update 不会把全图都报成 promoted。
            v.committed = true;
            v.w_sum  = static_cast<double>(std::max(1, v.n_positive));
            v.c_mean = Eigen::Vector3d(r.cx, r.cy, r.cz);
            v.c_M2   = Eigen::Vector3d::Zero();
            v.view_bins = 0xFFFFFFFFu;
            if (fdes.read(desc, 32)) {
                v.descriptor = cv::Mat(1, 32, CV_8U);
                std::memcpy(v.descriptor.data, desc, 32);
            }
            mVoxels.emplace(v.key, std::move(v));
        }
    }
    if (fileFormatVersion < 8) {
        for (auto& item : mVoxels) {
            InferLegacyEpochEvidence(item.second);
        }
    }
    size_t committedCount = 0;
    size_t tombstoneCount = 0;
    for (const auto& item : mVoxels) {
        if (item.second.committed) ++committedCount;
        if (item.second.tombstoned) ++tombstoneCount;
    }
    const size_t candidateCount = mVoxels.size() >= committedCount + tombstoneCount
        ? mVoxels.size() - committedCount - tombstoneCount : 0;
    std::cout << "[Belief 状态仓库] 加载成功：" << dir
              << "，跟踪体素=" << mVoxels.size()
              << "（已提交=" << committedCount
              << "，候选/未提交=" << candidateCount
              << "，可恢复删除=" << tombstoneCount
              << "），格式=v" << fileFormatVersion << std::endl;
    return true;
}

std::vector<BeliefVoxel> BeliefMap::Snapshot() const {
    std::vector<BeliefVoxel> out;
    std::lock_guard<std::mutex> lock(mMutex);
    out.reserve(mVoxels.size());
    for (const auto& kv : mVoxels) out.push_back(kv.second);
    return out;
}

std::vector<BeliefMap::CommittedGeometryVoxel>
BeliefMap::CommittedGeometry() const {
    std::vector<CommittedGeometryVoxel> out;
    std::lock_guard<std::mutex> lock(mMutex);
    out.reserve(mVoxels.size());
    for (const auto& item : mVoxels) {
        const BeliefVoxel& voxel = item.second;
        if (!voxel.committed || voxel.tombstoned ||
            !voxel.centroid.allFinite()) continue;
        out.push_back(CommittedGeometryVoxel{item.first, voxel.centroid});
    }
    return out;
}

} // namespace ORB_SLAM3
