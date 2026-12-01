#include "MapUpdater.h"
#include "MapUpdateViewer.h"
#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "Converter.h"
#include "BeliefMap.h"
#include "PcdIOUtils.h"
#include "VisualDescriptorIndex.h"

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/icp.h>
#include <pcl/common/common.h>
#include <pcl/kdtree/kdtree_flann.h>

#include <cmath>
#include <chrono>
#include <array>
#include <climits>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <map>
#include <set>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {

namespace {
uint32_t ConfiguredAlignmentSeed() {
    constexpr uint32_t fallback = 1337u;
    const char* value = std::getenv("ROOM_MAPPING_RANDOM_SEED");
    if (!value || value[0] == '\0') return fallback;
    uint32_t seed = 0;
    for (const char* digit = value; *digit; ++digit) {
        if (*digit < '0' || *digit > '9') return fallback;
        const uint32_t next = static_cast<uint32_t>(*digit - '0');
        if (seed > (std::numeric_limits<uint32_t>::max() - next) / 10u)
            return fallback;
        seed = seed * 10u + next;
    }
    return seed;
}

// 当前墙钟时间（μs）。给 BeliefMap::QualityAt / GetConsensusAnchor 算 freshness 用。
inline int64_t NowUs() {
    using namespace std::chrono;
    return duration_cast<microseconds>(
        system_clock::now().time_since_epoch()).count();
}

struct GridCell2D {
    int x = 0;
    int y = 0;
    bool operator==(const GridCell2D& other) const {
        return x == other.x && y == other.y;
    }
};

struct GridCell2DHash {
    size_t operator()(const GridCell2D& cell) const noexcept {
        size_t hash = std::hash<int>()(cell.x);
        hash ^= std::hash<int>()(cell.y) + 0x9e3779b9 +
                (hash << 6) + (hash >> 2);
        return hash;
    }
};

float Quantile(std::vector<float> values, float fraction) {
    if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
    const float bounded = std::max(0.0f, std::min(1.0f, fraction));
    const size_t index = static_cast<size_t>(
        std::lround(bounded * static_cast<float>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

float RobustSpatialDiagonal(const std::vector<Eigen::Vector3f>& points) {
    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<float> zs;
    xs.reserve(points.size());
    ys.reserve(points.size());
    zs.reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        if (!point.allFinite()) continue;
        xs.push_back(point.x());
        ys.push_back(point.y());
        zs.push_back(point.z());
    }
    if (xs.size() < 6) return 0.0f;
    const float lower = xs.size() >= 20 ? 0.02f : 0.0f;
    const float upper = xs.size() >= 20 ? 0.98f : 1.0f;
    const Eigen::Vector3f minimum(
        Quantile(xs, lower), Quantile(ys, lower), Quantile(zs, lower));
    const Eigen::Vector3f maximum(
        Quantile(xs, upper), Quantile(ys, upper), Quantile(zs, upper));
    const float diagonal = (maximum - minimum).norm();
    return std::isfinite(diagonal) ? diagonal : 0.0f;
}

struct RobustPointBounds {
    float xMin = 0.0f;
    float xMax = 0.0f;
    float yMin = 0.0f;
    float yMax = 0.0f;
    float floorZ = 0.0f;
    bool valid = false;
};

RobustPointBounds EstimateRobustBounds(
    const std::vector<Eigen::Vector3f>& points) {
    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<float> zs;
    xs.reserve(points.size());
    ys.reserve(points.size());
    zs.reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        if (!point.allFinite()) continue;
        xs.push_back(point.x());
        ys.push_back(point.y());
        zs.push_back(point.z());
    }
    RobustPointBounds bounds;
    if (xs.size() < 100) return bounds;
    bounds.xMin = Quantile(xs, 0.005f);
    bounds.xMax = Quantile(xs, 0.995f);
    bounds.yMin = Quantile(ys, 0.005f);
    bounds.yMax = Quantile(ys, 0.995f);
    bounds.floorZ = Quantile(zs, 0.02f);
    bounds.valid = std::isfinite(bounds.xMin) &&
                   std::isfinite(bounds.xMax) &&
                   std::isfinite(bounds.yMin) &&
                   std::isfinite(bounds.yMax) &&
                   std::isfinite(bounds.floorZ) &&
                   bounds.xMax > bounds.xMin &&
                   bounds.yMax > bounds.yMin;
    return bounds;
}

int HeightBand(float relativeZ) {
    if (relativeZ >= 0.30f && relativeZ < 1.0f) return 0;
    if (relativeZ >= 1.0f && relativeZ < 2.0f) return 1;
    if (relativeZ >= 2.0f && relativeZ < 3.2f) return 2;
    return -1;
}
} // namespace

MapUpdater::MapUpdater()
    : mRandomSeed(ConfiguredAlignmentSeed()), mRandomEngine(mRandomSeed) {
    mLastAlignmentDiag.randomSeed = mRandomSeed;
}

// ============================================================
// MapPoint <-> PCL 点 转换
// ============================================================
PCLPoint MapUpdater::ConvertMapPointToPCL(MapPoint* pMP) {
    PCLPoint pclP;
    if (!pMP || pMP->isBad()) {
        pclP.x = pclP.y = pclP.z = 0.0f;
        std::memset(pclP.descriptor, 0, 32);
        return pclP;
    }

    Eigen::Vector3f pos = pMP->GetWorldPos();
    pclP.x = pos.x();
    pclP.y = pos.y();
    pclP.z = pos.z();

    cv::Mat desc = pMP->GetDescriptor();
    if (!desc.empty() && desc.type() == CV_8U && desc.total() == 32) {
        std::memcpy(pclP.descriptor, desc.ptr<uchar>(), 32);
    } else {
        std::memset(pclP.descriptor, 0, 32);
    }
    return pclP;
}

MapPoint* MapUpdater::ConvertPCLToMapPoint(const PCLPoint& pclPoint, Map* pMap) {
    if (!pMap) return nullptr;
    if (std::isnan(pclPoint.x) || std::isnan(pclPoint.y) || std::isnan(pclPoint.z)) {
        return nullptr;
    }

    Eigen::Vector3f pos(pclPoint.x, pclPoint.y, pclPoint.z);
    MapPoint* pMP = new MapPoint(pos, nullptr, pMap);
    if (!pMP) return nullptr;

    cv::Mat desc(1, 32, CV_8U);
    std::memcpy(desc.data, pclPoint.descriptor, 32);
    pMP->SetDescriptor(desc);
    return pMP;
}

// ============================================================
// 读写 PCD
// ============================================================
bool MapUpdater::SaveMapToPCD(Map* pMap, const std::string& savePath) {
    return SaveMapToPCD(
        pMap, savePath,
        std::function<Eigen::Vector3f(MapPoint*)>());
}

bool MapUpdater::SaveMapToPCD(
    Map* pMap,
    const std::string& savePath,
    const std::function<Eigen::Vector3f(MapPoint*)>& pointTransform) {
    if (!pMap) {
        std::cerr << "[MapUpdater] 输入地图为空，无法保存PCD！" << std::endl;
        return false;
    }
    std::vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();
    if (vpMPs.empty()) {
        std::cerr << "[MapUpdater] 地图无有效点，无法保存PCD！" << std::endl;
        return false;
    }

    PCLPointCloud::Ptr cloud(new PCLPointCloud());
    cloud->reserve(vpMPs.size());
    for (MapPoint* pMP : vpMPs) {
        if (!pMP || pMP->isBad()) continue;
        PCLPoint point = ConvertMapPointToPCL(pMP);
        const Eigen::Vector3f position = pointTransform
            ? pointTransform(pMP) : pMP->GetWorldPos();
        if (!position.allFinite()) continue;
        point.x = position.x();
        point.y = position.y();
        point.z = position.z();
        cloud->push_back(point);
    }
    if (cloud->points.empty()) {
        std::cerr << "[MapUpdater] 变换后没有有效点，无法保存PCD！"
                  << std::endl;
        return false;
    }
    cloud->width = static_cast<uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = false;

    fs::path dir = fs::path(savePath).parent_path();
    if (!dir.empty() && !fs::exists(dir)) {
        try { fs::create_directories(dir); }
        catch (const fs::filesystem_error& e) {
            std::cerr << "[MapUpdater] 创建目录失败：" << e.what() << std::endl;
            return false;
        }
    }

    if (!SavePCDBinaryPortable(savePath, *cloud, "MapUpdater")) {
        std::cerr << "[MapUpdater] 保存PCD失败！路径：" << savePath << std::endl;
        return false;
    }
    std::cout << "[ORB 稀疏描述符点云] 保存成功：" << savePath
              << "，ORB MapPoint=" << cloud->points.size()
              << "（用于配准，不是 RGB-D 最终稠密地图）" << std::endl;
    return true;
}

Map* MapUpdater::LoadMapFromPCD(const std::string& loadPath) {
    if (!fs::exists(loadPath)) {
        std::cerr << "[MapUpdater] PCD文件不存在！路径：" << loadPath << std::endl;
        return nullptr;
    }

    PCLPointCloud::Ptr cloud(new PCLPointCloud());
    if (pcl::io::loadPCDFile(loadPath, *cloud) == -1) {
        std::cerr << "[MapUpdater] 读取PCD失败！路径：" << loadPath << std::endl;
        return nullptr;
    }
    if (cloud->points.empty()) {
        std::cerr << "[MapUpdater] PCD文件无有效点！" << std::endl;
        return nullptr;
    }

    Map* pMap = new Map();
    for (const auto& pclP : cloud->points) {
        MapPoint* pMP = ConvertPCLToMapPoint(pclP, pMap);
        if (pMP) pMap->AddMapPoint(pMP);
    }
    std::cout << "[ORB 稀疏描述符点云] 加载成功：" << loadPath
              << "，转换后的 ORB MapPoint="
              << pMap->GetAllMapPoints().size()
              << "（用于配准）" << std::endl;
    return pMap;
}

// ============================================================
// 点提取与几何工具
// ============================================================
std::vector<Eigen::Vector3f> MapUpdater::ExtractPoints(Map* pMap) {
    std::vector<Eigen::Vector3f> points;
    if (!pMap) return points;
    const std::vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();
    points.reserve(vpMPs.size());
    for (MapPoint* pMP : vpMPs) {
        if (!pMP || pMP->isBad()) continue;
        points.push_back(pMP->GetWorldPos());
    }
    return points;
}

Eigen::Vector3f MapUpdater::TransformPoint(const Eigen::Vector3f& p,
                                           const Eigen::Matrix4f& T) {
    Eigen::Vector4f ph(p.x(), p.y(), p.z(), 1.0f);
    Eigen::Vector4f pt = T * ph;
    float w = (std::abs(pt.w()) < 1e-9f) ? 1.0f : pt.w();
    return Eigen::Vector3f(pt.x() / w, pt.y() / w, pt.z() / w);
}

std::vector<Eigen::Vector3f> MapUpdater::TransformPoints(
    const std::vector<Eigen::Vector3f>& points,
    const Eigen::Matrix4f& transform) {
    std::vector<Eigen::Vector3f> out;
    out.reserve(points.size());
    for (const auto& p : points) out.push_back(TransformPoint(p, transform));
    return out;
}

VoxelKey MapUpdater::PointToVoxel(const Eigen::Vector3f& p, float voxelSize) {
    VoxelKey k;
    k.x = static_cast<int>(std::floor(p.x() / voxelSize));
    k.y = static_cast<int>(std::floor(p.y() / voxelSize));
    k.z = static_cast<int>(std::floor(p.z() / voxelSize));
    return k;
}

std::unordered_map<VoxelKey, std::vector<MapPoint*>, VoxelKeyHash>
MapUpdater::BuildVoxelMap(Map* pMap, float voxelSize, const Eigen::Matrix4f& transform) {
    std::unordered_map<VoxelKey, std::vector<MapPoint*>, VoxelKeyHash> voxels;
    if (!pMap) return voxels;

    const bool needTransform = !transform.isApprox(Eigen::Matrix4f::Identity());
    std::vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();
    voxels.reserve(vpMPs.size());

    for (MapPoint* pMP : vpMPs) {
        if (!pMP || pMP->isBad()) continue;
        Eigen::Vector3f pos = pMP->GetWorldPos();
        if (needTransform) pos = TransformPoint(pos, transform);
        VoxelKey k = PointToVoxel(pos, voxelSize);
        voxels[k].push_back(pMP);
    }
    return voxels;
}

// ============================================================
// 增量更新：以体素为单位增删
// ============================================================
bool MapUpdater::IncrementalUpdate(Map* pNewMap,
                                   Map* pOldMap,
                                   const std::string& mapPath,
                                   float voxelSize,
                                   MapUpdateViewer* viewer) {
    if (!pNewMap || !pOldMap) {
        std::cerr << "[MapUpdater] 新地图/旧地图为空！" << std::endl;
        return false;
    }
    if (voxelSize <= 0.0f) voxelSize = mVoxelSize;
    SetVoxelSize(voxelSize);

    // 3. 先把旧地图作为可视化初始状态推送（保证用户立刻看到旧地图）
    if (viewer) {
        viewer->SetInitialPoints(ExtractPoints(pOldMap));
    }

    // 1. 粗配准（Sim3，含 scale）：把新地图变换到旧地图坐标系
    Eigen::Matrix4f T_coarse = FeatureBasedAlign(pNewMap, pOldMap);
    std::cout << "[MapUpdater] 粗配准矩阵(含scale):\n" << T_coarse << std::endl;

    // 2. ICP 精配准：在粗配的初值上继续逼近
    Eigen::Matrix4f T_final = ICPRefine(pNewMap, pOldMap, T_coarse,
                                        /*maxCorrDist*/ std::max(0.5f, voxelSize * 3.0f),
                                        /*maxIters*/    50);
    std::cout << "[MapUpdater] ICP 精配准矩阵:\n" << T_final << std::endl;

    // 3.1 把变换后的新地图整体推送到 viewer（蓝色），用户可直观判定配准效果
    if (viewer) {
        std::vector<Eigen::Vector3f> alignedNew;
        const auto& vpNewMPs = pNewMap->GetAllMapPoints();
        alignedNew.reserve(vpNewMPs.size());
        for (MapPoint* pMP : vpNewMPs) {
            if (!pMP || pMP->isBad()) continue;
            alignedNew.push_back(TransformPoint(pMP->GetWorldPos(), T_final));
        }
        viewer->SetAlignedNewPoints(alignedNew);
    }

    // 4. 体素化：旧地图保持原坐标系，新地图使用最终变换矩阵
    auto oldVoxels = BuildVoxelMap(pOldMap, voxelSize, Eigen::Matrix4f::Identity());
    auto newVoxels = BuildVoxelMap(pNewMap, voxelSize, T_final);
    std::cout << "[MapUpdater] 体素数：old=" << oldVoxels.size()
              << "，new=" << newVoxels.size() << std::endl;

    // 4.1 把体素 key 推送给 viewer，用于网格可视化
    if (viewer) {
        std::vector<Eigen::Vector3i> oldKeys, newKeys;
        oldKeys.reserve(oldVoxels.size());
        newKeys.reserve(newVoxels.size());
        for (const auto& kv : oldVoxels) oldKeys.emplace_back(kv.first.x, kv.first.y, kv.first.z);
        for (const auto& kv : newVoxels) newKeys.emplace_back(kv.first.x, kv.first.y, kv.first.z);
        viewer->SetOldVoxels(oldKeys, voxelSize);
        viewer->SetNewVoxels(newKeys, voxelSize);
    }

    if (oldVoxels.empty() && newVoxels.empty()) {
        std::cerr << "[MapUpdater] 双方都无体素，跳过更新" << std::endl;
        return false;
    }

    size_t removedVoxels = 0, addedVoxels = 0, sharedVoxels = 0;
    size_t removedPts = 0, addedPts = 0;

    // 4. 旧有新无 -> 删除（旧地图体素，遍历每个 key 检查是否在新地图中）
    {
        std::vector<Eigen::Vector3f> removedPositions;
        for (const auto& kv : oldVoxels) {
            if (newVoxels.find(kv.first) != newVoxels.end()) {
                ++sharedVoxels;
                continue;
            }
            ++removedVoxels;
            for (MapPoint* pMP : kv.second) {
                if (!pMP) continue;
                removedPositions.push_back(pMP->GetWorldPos());
                pOldMap->EraseMapPoint(pMP);
                pMP->SetBadFlag();
                ++removedPts;
            }
        }
        if (viewer && !removedPositions.empty()) {
            viewer->AddRemovedPoints(removedPositions);
        }
    }

    // 5. 旧无新有 -> 新增（新地图体素，把其中的点转换坐标后克隆进旧地图）
    {
        std::vector<Eigen::Vector3f> addedPositions;
        for (const auto& kv : newVoxels) {
            if (oldVoxels.find(kv.first) != oldVoxels.end()) continue; // 已在 shared 里统计
            ++addedVoxels;
            for (MapPoint* pSrc : kv.second) {
                if (!pSrc || pSrc->isBad()) continue;
                Eigen::Vector3f pos = TransformPoint(pSrc->GetWorldPos(), T_final);
                MapPoint* pNew = new MapPoint(pos, nullptr, pOldMap);
                cv::Mat desc = pSrc->GetDescriptor();
                if (!desc.empty() && desc.type() == CV_8U && desc.total() == 32) {
                    pNew->SetDescriptor(desc.clone());
                }
                pOldMap->AddMapPoint(pNew);
                addedPositions.push_back(pos);
                ++addedPts;
            }
        }
        if (viewer && !addedPositions.empty()) {
            viewer->AddAddedPoints(addedPositions);
        }
    }

    std::cout << "[MapUpdater] 体素变化：共享=" << sharedVoxels
              << "，删除=" << removedVoxels << " (" << removedPts << " 点)"
              << "，新增=" << addedVoxels << " (" << addedPts << " 点)" << std::endl;

    if (viewer) viewer->SetFinished();

    // 6. 保存回原路径
    bool ok = SaveMapToPCD(pOldMap, mapPath);
    if (ok) {
        std::cout << "[MapUpdater] 增量更新完成，地图写回：" << mapPath << std::endl;
    } else {
        std::cerr << "[MapUpdater] 增量更新完成但写盘失败：" << mapPath << std::endl;
    }
    return ok;
}

// ============================================================
// ============================================================
// 配准：基于 ORB 描述符的 3D-3D RANSAC 对齐
// ============================================================
Eigen::Matrix4f MapUpdater::ComputeAlignment(Map* pNewMap, Map* pOldMap,
                                             float voxelSizeHint,
                                             const BeliefMap* pBeliefMap,
                                             float* outFitness) {
    if (outFitness) *outFitness = std::numeric_limits<float>::infinity();
    if (!pNewMap || !pOldMap) return Eigen::Matrix4f::Identity();
    if (voxelSizeHint > 0.0f) SetVoxelSize(voxelSizeHint);
    const float sparseIcpDistance = mMetricAlignment
        ? std::max(0.20f, std::min(0.40f, 4.0f * mVoxelSize))
        : std::max(0.5f, mVoxelSize * 3.0f);

    Eigen::Matrix4f T_coarse = FeatureBasedAlign(pNewMap, pOldMap, pBeliefMap);
    if (mLastAlignmentCandidates.empty()) {
        return ICPRefine(pNewMap, pOldMap, T_coarse,
                         sparseIcpDistance, 50, outFitness);
    }

    AlignmentCandidate best;
    std::vector<AlignmentCandidate> scoredCandidates;
    scoredCandidates.reserve(mLastAlignmentCandidates.size());
    for (size_t i = 0; i < mLastAlignmentCandidates.size(); ++i) {
        AlignmentCandidate c = mLastAlignmentCandidates[i];
        if (!c.T.allFinite()) continue;

        float icpFitness = std::numeric_limits<float>::infinity();
        Eigen::Matrix4f T_icp = ICPRefine(pNewMap, pOldMap, c.T,
                                          sparseIcpDistance,
                                          50, &icpFitness);
        c.T = T_icp;
        c.icpFitness = icpFitness;
        c.scale = TransformScale(T_icp);
        const float overlapVoxel = mMetricAlignment
            ? std::max(0.20f, mVoxelSize)
            : mVoxelSize;
        c.voxelOverlap = ComputeVoxelOverlap(
            pNewMap, pOldMap, T_icp, overlapVoxel);

        const bool scaleOk = std::isfinite(c.scale) && c.scale >= 0.25f && c.scale <= 4.0f;
        const float fitnessTerm = std::isfinite(icpFitness) ? std::min(icpFitness, 1.0f) : 1.0f;
        c.totalScore = c.ransacScore
                     + 30.0f * c.voxelOverlap
                     + 0.25f * static_cast<float>(c.inliers)
                     - 10.0f * fitnessTerm
                     + (scaleOk ? 0.0f : -100.0f);
        scoredCandidates.push_back(c);

        std::cout << "[MapUpdater] candidate " << i
                  << " inliers=" << c.inliers
                  << " ratio=" << c.inlierRatio
                  << " scale=" << c.scale
                  << " icpFitness=" << c.icpFitness
                  << " voxelOverlap=" << c.voxelOverlap
                  << " score=" << c.totalScore << std::endl;

        if (c.totalScore > best.totalScore) {
            best = c;
            mLastAlignmentDiag.selectedCandidate = static_cast<int>(i);
        }
    }

    if (scoredCandidates.empty()) {
        return T_coarse;
    }

    mLastAlignmentCandidates = scoredCandidates;
    // Admission must inspect the support of the transform actually returned,
    // rather than the initial RANSAC winner before ICP/overlap ranking.
    mLastAlignmentDiag.ransacInliers = best.inliers;
    mLastAlignmentDiag.ransacInlierRatio = best.inlierRatio;
    mLastAlignmentDiag.ransacScore = best.ransacScore;
    mLastAlignmentDiag.selectedIcpFitness = best.icpFitness;
    mLastAlignmentDiag.selectedVoxelOverlap = best.voxelOverlap;
    mLastAlignmentDiag.selectedScore = best.totalScore;
    mLastAlignmentDiag.finalScale = best.scale;
    if (outFitness) *outFitness = best.icpFitness;
    std::cout << "[MapUpdater] selected candidate=" << mLastAlignmentDiag.selectedCandidate
              << " score=" << best.totalScore
              << " inliers=" << best.inliers
              << " voxelOverlap=" << best.voxelOverlap
              << " scale=" << best.scale << std::endl;
    return best.T;
}

std::vector<Eigen::Matrix4f>
MapUpdater::GetLastAlignmentCandidateTransforms() const {
    std::vector<Eigen::Matrix4f> transforms;
    transforms.reserve(mLastAlignmentCandidates.size());
    for (const AlignmentCandidate& candidate : mLastAlignmentCandidates) {
        if (candidate.T.allFinite()) transforms.push_back(candidate.T);
    }
    return transforms;
}

Eigen::Matrix4f MapUpdater::ComputeAlignmentFromCorrespondences(
    const std::vector<Eigen::Vector3f>& source,
    const std::vector<Eigen::Vector3f>& target,
    float inlierDistanceM, float voxelSizeM,
    float* outFitness, std::vector<int>* outInlierIndices) {
    mLastAlignmentDiag = AlignmentDiagnostics{};
    mLastAlignmentDiag.randomSeed = mRandomSeed;
    mLastAlignmentDiag.pairedCorrespondenceAudit = true;
    mLastAlignmentCandidates.clear();
    if (outFitness) *outFitness = std::numeric_limits<float>::infinity();
    if (outInlierIndices) outInlierIndices->clear();
    if (source.size() != target.size() || source.size() < 3 ||
        !std::isfinite(inlierDistanceM) || inlierDistanceM <= 0.0f ||
        !std::isfinite(voxelSizeM) || voxelSizeM <= 0.0f) {
        return Eigen::Matrix4f::Identity();
    }
    for (std::size_t index = 0; index < source.size(); ++index) {
        if (!source[index].allFinite() || !target[index].allFinite()) {
            return Eigen::Matrix4f::Identity();
        }
    }
    mLastAlignmentDiag.featureMatches = static_cast<int>(source.size());
    const float squaredThreshold = inlierDistanceM * inlierDistanceM;
    const auto observable = [](const std::vector<Eigen::Vector3f>& points) {
        if (points.size() < 3) return false;
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (const Eigen::Vector3f& point : points) mean += point.cast<double>();
        mean /= static_cast<double>(points.size());
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (const Eigen::Vector3f& point : points) {
            const Eigen::Vector3d delta = point.cast<double>() - mean;
            covariance.noalias() += delta * delta.transpose();
        }
        covariance /= static_cast<double>(points.size());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance);
        if (eigen.info() != Eigen::Success) return false;
        const auto values = eigen.eigenvalues();
        // A plane constrains rotation, a straight line does not. Require
        // independent spread in two axes and a 20-cm-scale landmark patch.
        return values.allFinite() && values[2] >= 0.01 &&
               values[1] >= values[2] * 1.0e-4;
    };
    if (!observable(source) || !observable(target)) {
        return Eigen::Matrix4f::Identity();
    }
    const auto evaluate = [&](const Eigen::Matrix4f& transform,
                              AlignmentCandidate* candidate) {
        candidate->T = transform;
        candidate->scale = TransformScale(transform);
        candidate->inlierIdx.clear();
        double squaredError = 0.0;
        int occupiedSupport = 0;
        for (std::size_t index = 0; index < source.size(); ++index) {
            const Eigen::Vector3f transformed =
                TransformPoint(source[index], transform);
            const float residualSquared =
                (transformed - target[index]).squaredNorm();
            if (residualSquared > squaredThreshold) continue;
            candidate->inlierIdx.push_back(static_cast<int>(index));
            squaredError += residualSquared;
            // Sparse features rarely land in exactly the same 5-cm cell.
            // Verify adjacent cells with their paired landmark identity;
            // a neighbouring repeated shelf cannot count as support.
            if (residualSquared <= 3.0f * voxelSizeM * voxelSizeM) {
                ++occupiedSupport;
            }
        }
        candidate->inliers = static_cast<int>(candidate->inlierIdx.size());
        candidate->inlierRatio = static_cast<float>(candidate->inliers) /
                                static_cast<float>(source.size());
        candidate->ransacScore = static_cast<float>(candidate->inliers);
        candidate->icpFitness = candidate->inliers > 0
            ? static_cast<float>(squaredError / candidate->inliers)
            : std::numeric_limits<float>::infinity();
        candidate->voxelOverlap = static_cast<float>(occupiedSupport) /
                                  static_cast<float>(source.size());
        candidate->totalScore = candidate->ransacScore -
            10.0f * candidate->icpFitness;
    };

    auto candidates = EstimateTransformRANSACHypotheses(
        source, target, 3000, inlierDistanceM, nullptr, 6);
    AlignmentCandidate best;
    for (std::size_t slot = 0; slot < candidates.size(); ++slot) {
        AlignmentCandidate candidate;
        evaluate(candidates[slot].T, &candidate);
        // Refit and reclassify until the support is stable. The historical
        // API reports pre-refit inlier counts, which must not be trusted for
        // a persistent update after its transform changes.
        for (int iteration = 0; iteration < 4 && candidate.inliers >= 3;
             ++iteration) {
            std::vector<Eigen::Vector3f> supportedSource, supportedTarget;
            for (const int index : candidate.inlierIdx) {
                supportedSource.push_back(source[static_cast<std::size_t>(index)]);
                supportedTarget.push_back(target[static_cast<std::size_t>(index)]);
            }
            AlignmentCandidate refitted;
            const Eigen::Matrix4f transform =
                EstimateTransform(supportedSource, supportedTarget);
            if (!transform.allFinite()) break;
            evaluate(transform, &refitted);
            if (refitted.inliers < candidate.inliers ||
                (refitted.inliers == candidate.inliers &&
                 refitted.icpFitness > candidate.icpFitness + 1.0e-8f)) break;
            const bool stable = refitted.inlierIdx == candidate.inlierIdx;
            candidate = std::move(refitted);
            if (stable) break;
        }

        // Restrict nearest-neighbour refinement to independent 3-D support.
        // No unverified source point participates in ICP or its objective.
        if (candidate.inliers >= 20) {
            std::vector<Eigen::Vector3f> supportedSource, supportedTarget;
            for (const int index : candidate.inlierIdx) {
                supportedSource.push_back(source[static_cast<std::size_t>(index)]);
                supportedTarget.push_back(target[static_cast<std::size_t>(index)]);
            }
            AlignmentCandidate refined;
            const Eigen::Matrix4f transform = ICPRefinePoints(
                supportedSource, supportedTarget, candidate.T,
                inlierDistanceM, 30);
            if (transform.allFinite()) {
                evaluate(transform, &refined);
                if (refined.inliers >= candidate.inliers &&
                    refined.icpFitness <= candidate.icpFitness + 1.0e-8f &&
                    refined.voxelOverlap >= candidate.voxelOverlap) {
                    candidate = std::move(refined);
                }
            }
        }
        std::vector<Eigen::Vector3f> supportSource, supportTarget;
        for (const int index : candidate.inlierIdx) {
            supportSource.push_back(source[static_cast<std::size_t>(index)]);
            supportTarget.push_back(target[static_cast<std::size_t>(index)]);
        }
        const float determinant = candidate.T.block<3, 3>(0, 0).determinant();
        if (!candidate.T.allFinite() || !std::isfinite(determinant) ||
            determinant <= 0.0f || !observable(supportSource) ||
            !observable(supportTarget)) continue;
        mLastAlignmentCandidates.push_back(candidate);
        if (candidate.totalScore > best.totalScore) {
            best = candidate;
            mLastAlignmentDiag.selectedCandidate =
                static_cast<int>(mLastAlignmentCandidates.size() - 1);
        }
    }
    if (mLastAlignmentCandidates.empty() || best.inliers < 3) {
        return Eigen::Matrix4f::Identity();
    }
    mLastAlignmentDiag.candidateCount =
        static_cast<int>(mLastAlignmentCandidates.size());
    mLastAlignmentDiag.ransacInliers = best.inliers;
    mLastAlignmentDiag.ransacInlierRatio = best.inlierRatio;
    mLastAlignmentDiag.ransacScore = best.ransacScore;
    mLastAlignmentDiag.coarseScale = best.scale;
    mLastAlignmentDiag.finalScale = best.scale;
    mLastAlignmentDiag.selectedIcpFitness = best.icpFitness;
    mLastAlignmentDiag.selectedVoxelOverlap = best.voxelOverlap;
    mLastAlignmentDiag.selectedScore = best.totalScore;
    if (outFitness) *outFitness = best.icpFitness;
    if (outInlierIndices) *outInlierIndices = best.inlierIdx;
    std::cout << "[MapUpdater] scan-end paired geometry inliers="
              << best.inliers << '/' << source.size()
              << " ratio=" << best.inlierRatio
              << " residual_m2=" << best.icpFitness
              << " paired_voxel_overlap=" << best.voxelOverlap
              << " random_seed=" << mRandomSeed
              << " scale=" << best.scale << std::endl;
    return best.T;
}

Eigen::Matrix4f MapUpdater::ComputeAlignmentFromCandidateCorrespondences(
    const std::vector<Eigen::Vector3f>& source,
    const std::vector<Eigen::Vector3f>& target,
    const std::vector<CorrespondenceCandidate>& edges,
    const CorrespondenceConsensusConfig& config,
    float* outFitness, std::vector<int>* outSelectedEdgeIndices) {
    mLastAlignmentDiag = AlignmentDiagnostics{};
    mLastAlignmentDiag.randomSeed = mRandomSeed;
    mLastAlignmentDiag.pairedCorrespondenceAudit = true;
    mLastAlignmentCandidates.clear();
    if (outFitness) *outFitness = std::numeric_limits<float>::infinity();
    if (outSelectedEdgeIndices) outSelectedEdgeIndices->clear();
    if (source.size() < 3 || target.size() < 3 || edges.size() < 3 ||
        !std::isfinite(config.inlier_distance_m) || config.inlier_distance_m <= 0 ||
        !std::isfinite(config.voxel_size_m) || config.voxel_size_m <= 0 ||
        config.minimum_independent_support_frames < 0 ||
        config.minimum_support_correspondences_per_frame < 1 ||
        config.minimum_support_frame_gap < 1 || config.minimum_inliers < 3 ||
        !std::isfinite(config.minimum_inlier_ratio) || config.minimum_inlier_ratio < 0 ||
        config.minimum_inlier_ratio > 1 || !std::isfinite(config.maximum_paired_mse_m2) ||
        config.maximum_paired_mse_m2 < 0 || !std::isfinite(config.minimum_paired_overlap) ||
        config.minimum_paired_overlap < 0 || config.minimum_paired_overlap > 1 ||
        !std::isfinite(config.minimum_scale) || config.minimum_scale <= 0 ||
        !std::isfinite(config.maximum_scale) || config.maximum_scale < config.minimum_scale) {
        return Eigen::Matrix4f::Identity();
    }
    for (const auto& point : source) if (!point.allFinite()) return Eigen::Matrix4f::Identity();
    for (const auto& point : target) if (!point.allFinite()) return Eigen::Matrix4f::Identity();
    std::vector<std::vector<int>> edgesBySource(source.size());
    std::vector<double> sourceWeights(source.size(), 0.0);
    std::vector<uint8_t> heldout(source.size(), 0);
    for (const auto index : config.heldout_source_indices) {
        if (index >= source.size() || heldout[index]) return Eigen::Matrix4f::Identity();
        heldout[index] = 1;
    }
    const std::size_t trainingCount = source.size() - config.heldout_source_indices.size();
    if (trainingCount < 3) return Eigen::Matrix4f::Identity();
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto& edge = edges[i];
        if (edge.source_index >= source.size() || edge.target_index >= target.size() ||
            !std::isfinite(edge.quality_weight) || edge.quality_weight <= 0) {
            return Eigen::Matrix4f::Identity();
        }
        edgesBySource[edge.source_index].push_back(static_cast<int>(i));
        if (!heldout[edge.source_index])
            sourceWeights[edge.source_index] = std::max(sourceWeights[edge.source_index],
                                                      static_cast<double>(edge.quality_weight));
    }
    if (std::count_if(sourceWeights.begin(), sourceWeights.end(),
                      [](double weight) { return weight > 0; }) < 3)
        return Eigen::Matrix4f::Identity();
    mLastAlignmentDiag.featureMatches = static_cast<int>(source.size());
    mLastAlignmentDiag.correspondenceCandidateEdges = static_cast<int>(edges.size());
    mLastAlignmentDiag.trainingSources = static_cast<int>(trainingCount);
    mLastAlignmentDiag.heldoutSources = static_cast<int>(config.heldout_source_indices.size());
    const float threshold2 = config.inlier_distance_m * config.inlier_distance_m;
    const float overlap2 = 3.0f * config.voxel_size_m * config.voxel_size_m;
    const auto observable = [](const std::vector<Eigen::Vector3f>& points) {
        if (points.size() < 3) return false;
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (const auto& point : points) mean += point.cast<double>();
        mean /= static_cast<double>(points.size());
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (const auto& point : points) {
            const Eigen::Vector3d delta = point.cast<double>() - mean;
            covariance.noalias() += delta * delta.transpose();
        }
        covariance /= static_cast<double>(points.size());
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance);
        return eigen.info() == Eigen::Success && eigen.eigenvalues().allFinite() &&
            eigen.eigenvalues()[2] >= 0.01 &&
            eigen.eigenvalues()[1] >= eigen.eigenvalues()[2] * 1.0e-4;
    };
    const auto evaluate = [&](const Eigen::Matrix4f& transform, AlignmentCandidate* candidate,
                              bool heldoutOnly, const std::set<std::size_t>& excludedTargets) {
        *candidate = AlignmentCandidate();
        candidate->T = transform;
        candidate->scale = TransformScale(transform);
        if (!transform.allFinite() || candidate->scale <= 0) return;
        std::vector<float> residual2(edges.size(), std::numeric_limits<float>::infinity());
        std::vector<std::vector<int>> adjacent(source.size());
        for (std::size_t s = 0; s < source.size(); ++s) {
            if (static_cast<bool>(heldout[s]) != heldoutOnly) continue;
            const Eigen::Vector3f transformed = TransformPoint(source[s], transform);
            for (const int index : edgesBySource[s]) {
                const auto& edge = edges[static_cast<std::size_t>(index)];
                if (excludedTargets.count(edge.target_index)) continue;
                const float distance2 = (transformed - target[edge.target_index]).squaredNorm();
                if (!std::isfinite(distance2) || distance2 > threshold2) continue;
                residual2[static_cast<std::size_t>(index)] = distance2;
                adjacent[s].push_back(index);
            }
            std::sort(adjacent[s].begin(), adjacent[s].end(), [&](int a, int b) {
                if (residual2[a] != residual2[b]) return residual2[a] < residual2[b];
                if (edges[a].quality_weight != edges[b].quality_weight)
                    return edges[a].quality_weight > edges[b].quality_weight;
                return edges[a].target_index < edges[b].target_index;
            });
        }
        // Augmenting paths enforce maximum-cardinality identity consensus;
        // deterministic residual/quality ordering resolves equal-cardinality
        // ambiguity without depending on the proposal row order.
        std::vector<int> order(source.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (adjacent[a].empty() != adjacent[b].empty()) return !adjacent[a].empty();
            if (adjacent[a].empty()) return a < b;
            const int ae = adjacent[a].front(), be = adjacent[b].front();
            if (residual2[ae] != residual2[be]) return residual2[ae] < residual2[be];
            if (edges[ae].quality_weight != edges[be].quality_weight)
                return edges[ae].quality_weight > edges[be].quality_weight;
            return a < b;
        });
        std::vector<int> assignedTarget(target.size(), -1);
        std::vector<std::size_t> visitedTarget(target.size(), 0);
        std::size_t visit = 0;
        for (const int s : order) {
            if (adjacent[s].empty()) continue;
            ++visit;
            std::function<bool(int)> augment = [&](int current) {
                for (const int index : adjacent[current]) {
                    const auto t = edges[index].target_index;
                    if (visitedTarget[t] == visit) continue;
                    visitedTarget[t] = visit;
                    if (assignedTarget[t] < 0 ||
                        augment(static_cast<int>(edges[assignedTarget[t]].source_index))) {
                        assignedTarget[t] = index;
                        return true;
                    }
                }
                return false;
            };
            augment(s);
        }
        double squaredError = 0.0;
        double quality = 0.0;
        int overlap = 0;
        std::map<int, std::set<std::size_t>> tracksPerFrame;
        for (const int index : assignedTarget) {
            if (index < 0) continue;
            candidate->inlierIdx.push_back(index);
            squaredError += residual2[index];
            quality += edges[index].quality_weight;
            if (residual2[index] <= overlap2) ++overlap;
            for (const int frame : edges[index].support_frames)
                if (frame >= 0) tracksPerFrame[frame].insert(edges[index].source_index);
        }
        std::sort(candidate->inlierIdx.begin(), candidate->inlierIdx.end());
        candidate->inliers = static_cast<int>(candidate->inlierIdx.size());
        const std::size_t denominator = heldoutOnly ? config.heldout_source_indices.size() : trainingCount;
        candidate->inlierRatio = denominator ? static_cast<float>(candidate->inliers) / denominator : 0;
        candidate->icpFitness = candidate->inliers ?
            static_cast<float>(squaredError / candidate->inliers) :
            std::numeric_limits<float>::infinity();
        candidate->voxelOverlap = denominator ? static_cast<float>(overlap) / denominator : 0;
        int lastFrame = -std::max(1, config.minimum_support_frame_gap);
        for (const auto& frame : tracksPerFrame) {
            if (frame.second.size() < static_cast<std::size_t>(
                    std::max(1, config.minimum_support_correspondences_per_frame)) ||
                frame.first - lastFrame < config.minimum_support_frame_gap) continue;
            ++candidate->independentSupportFrames;
            lastFrame = frame.first;
        }
        candidate->ransacScore = static_cast<float>(quality);
        candidate->totalScore = candidate->inliers +
            0.001f * candidate->ransacScore - 10.0f * candidate->icpFitness;
        candidate->reliabilityQualified =
            candidate->independentSupportFrames >= config.minimum_independent_support_frames &&
            candidate->inliers >= config.minimum_inliers &&
            candidate->inlierRatio >= config.minimum_inlier_ratio &&
            candidate->icpFitness <= config.maximum_paired_mse_m2 &&
            candidate->voxelOverlap >= config.minimum_paired_overlap &&
            candidate->scale >= config.minimum_scale && candidate->scale <= config.maximum_scale;
    };
    const auto better = [&](const AlignmentCandidate& a, const AlignmentCandidate& b) {
        if (a.reliabilityQualified != b.reliabilityQualified) return a.reliabilityQualified;
        if (a.independentSupportFrames >= config.minimum_independent_support_frames &&
            b.independentSupportFrames < config.minimum_independent_support_frames) return true;
        if (a.independentSupportFrames < config.minimum_independent_support_frames &&
            b.independentSupportFrames >= config.minimum_independent_support_frames) return false;
        if (a.totalScore != b.totalScore) return a.totalScore > b.totalScore;
        return a.inlierIdx < b.inlierIdx;
    };
    const auto insert = [&](AlignmentCandidate candidate) {
        if (candidate.inliers < 3) return;
        for (auto& existing : mLastAlignmentCandidates) {
            if (existing.inlierIdx != candidate.inlierIdx) continue;
            if (better(candidate, existing)) {
                existing = std::move(candidate);
                std::sort(mLastAlignmentCandidates.begin(), mLastAlignmentCandidates.end(), better);
            }
            return;
        }
        mLastAlignmentCandidates.push_back(std::move(candidate));
        std::sort(mLastAlignmentCandidates.begin(), mLastAlignmentCandidates.end(), better);
        if (mLastAlignmentCandidates.size() > 16) mLastAlignmentCandidates.resize(16);
    };
    std::discrete_distribution<std::size_t> sampleSource(sourceWeights.begin(), sourceWeights.end());
    for (int iteration = 0; iteration < 3000; ++iteration) {
        std::array<std::size_t, 3> sources{{source.size(), source.size(), source.size()}};
        std::array<std::size_t, 3> targets{{target.size(), target.size(), target.size()}};
        std::vector<Eigen::Vector3f> sampleS, sampleT;
        for (int slot = 0; slot < 3; ++slot) {
            bool found = false;
            for (int retry = 0; retry < 32 && !found; ++retry) {
                const auto s = sampleSource(mRandomEngine);
                if (edgesBySource[s].empty() || std::find(sources.begin(), sources.end(), s) != sources.end()) continue;
                std::vector<double> weights;
                for (const int index : edgesBySource[s]) weights.push_back(edges[index].quality_weight);
                std::discrete_distribution<std::size_t> sampleEdge(weights.begin(), weights.end());
                const int index = edgesBySource[s][sampleEdge(mRandomEngine)];
                const auto t = edges[index].target_index;
                if (std::find(targets.begin(), targets.end(), t) != targets.end()) continue;
                sources[slot] = s; targets[slot] = t;
                sampleS.push_back(source[s]); sampleT.push_back(target[t]); found = true;
            }
            if (!found) break;
        }
        if (sampleS.size() != 3) continue;
        const auto nonCollinear = [](const std::vector<Eigen::Vector3f>& points) {
            const Eigen::Vector3f a = points[1] - points[0], b = points[2] - points[0];
            const float product = a.squaredNorm() * b.squaredNorm();
            return product > 1e-12f && a.cross(b).squaredNorm() > 1e-6f * product;
        };
        if (!nonCollinear(sampleS) || !nonCollinear(sampleT)) continue;
        AlignmentCandidate candidate;
        evaluate(EstimateTransform(sampleS, sampleT), &candidate, false, {});
        insert(std::move(candidate));
    }
    const auto proposals = mLastAlignmentCandidates;
    mLastAlignmentCandidates.clear();
    for (auto candidate : proposals) {
        for (int iteration = 0; iteration < 4 && candidate.inliers >= 3; ++iteration) {
            std::vector<Eigen::Vector3f> supportedS, supportedT;
            std::vector<float> weights;
            for (const int index : candidate.inlierIdx) {
                supportedS.push_back(source[edges[index].source_index]);
                supportedT.push_back(target[edges[index].target_index]);
                weights.push_back(edges[index].quality_weight);
            }
            AlignmentCandidate refitted;
            evaluate(EstimateTransform(supportedS, supportedT, &weights), &refitted, false, {});
            if (!better(refitted, candidate) && refitted.inlierIdx != candidate.inlierIdx) break;
            if (refitted.icpFitness > candidate.icpFitness + 1e-8f &&
                refitted.inlierIdx == candidate.inlierIdx) break;
            const bool stable = refitted.inlierIdx == candidate.inlierIdx;
            candidate = std::move(refitted);
            if (stable) break;
        }
        std::vector<Eigen::Vector3f> supportedS, supportedT;
        for (const int index : candidate.inlierIdx) {
            supportedS.push_back(source[edges[index].source_index]);
            supportedT.push_back(target[edges[index].target_index]);
        }
        if (!observable(supportedS) || !observable(supportedT) ||
            candidate.T.block<3, 3>(0, 0).determinant() <= 0) continue;
        if (candidate.inliers >= 20) {
            AlignmentCandidate refined;
            evaluate(ICPRefinePoints(supportedS, supportedT, candidate.T,
                                    config.inlier_distance_m, 30), &refined, false, {});
            if (refined.inliers >= candidate.inliers &&
                refined.icpFitness <= candidate.icpFitness + 1e-8f &&
                refined.voxelOverlap >= candidate.voxelOverlap &&
                (!candidate.reliabilityQualified || refined.reliabilityQualified)) {
                candidate = std::move(refined);
            }
        }
        // ICP may change both the transform and the selected identity
        // support. Re-check the final support rather than inheriting the
        // pre-ICP observability decision.
        supportedS.clear();
        supportedT.clear();
        supportedS.reserve(candidate.inlierIdx.size());
        supportedT.reserve(candidate.inlierIdx.size());
        for (const int index : candidate.inlierIdx) {
            if (index < 0 || static_cast<std::size_t>(index) >= edges.size()) {
                supportedS.clear();
                supportedT.clear();
                break;
            }
            supportedS.push_back(source[edges[index].source_index]);
            supportedT.push_back(target[edges[index].target_index]);
        }
        if (!observable(supportedS) || !observable(supportedT) ||
            !candidate.T.allFinite() ||
            candidate.T.block<3, 3>(0, 0).determinant() <= 0) continue;
        insert(std::move(candidate));
    }
    if (mLastAlignmentCandidates.empty()) return Eigen::Matrix4f::Identity();
    AlignmentCandidate best = mLastAlignmentCandidates.front();
    const bool trainingSupportQualified = best.reliabilityQualified;
    if (!config.heldout_source_indices.empty()) {
        std::set<std::size_t> usedTargets;
        for (const int index : best.inlierIdx) usedTargets.insert(edges[index].target_index);
        AlignmentCandidate validation;
        // This is the first use of withheld geometry. Its result never
        // changes the fitted transform or selects another train hypothesis.
        evaluate(best.T, &validation, true, usedTargets);
        mLastAlignmentDiag.heldoutInliers = validation.inliers;
        mLastAlignmentDiag.heldoutInlierRatio = validation.inlierRatio;
        mLastAlignmentDiag.heldoutVoxelOverlap = validation.voxelOverlap;
        mLastAlignmentDiag.heldoutRmse = std::sqrt(validation.icpFitness);
        const double squaredError = static_cast<double>(best.icpFitness) * best.inliers +
            (validation.inliers ? static_cast<double>(validation.icpFitness) * validation.inliers : 0.0);
        const double overlapCount = best.voxelOverlap * trainingCount +
            validation.voxelOverlap * config.heldout_source_indices.size();
        best.inlierIdx.insert(best.inlierIdx.end(), validation.inlierIdx.begin(), validation.inlierIdx.end());
        std::sort(best.inlierIdx.begin(), best.inlierIdx.end());
        best.inliers += validation.inliers;
        best.inlierRatio = static_cast<float>(best.inliers) / source.size();
        best.icpFitness = static_cast<float>(squaredError / std::max(1, best.inliers));
        best.voxelOverlap = static_cast<float>(overlapCount / source.size());
        std::map<int, std::set<std::size_t>> tracksPerFrame;
        for (const int index : best.inlierIdx)
            for (const int frame : edges[index].support_frames)
                if (frame >= 0) tracksPerFrame[frame].insert(edges[index].source_index);
        best.independentSupportFrames = 0;
        int lastFrame = -std::max(1, config.minimum_support_frame_gap);
        for (const auto& frame : tracksPerFrame) {
            if (frame.second.size() < static_cast<std::size_t>(
                    std::max(1, config.minimum_support_correspondences_per_frame)) ||
                frame.first - lastFrame < config.minimum_support_frame_gap) continue;
            ++best.independentSupportFrames; lastFrame = frame.first;
        }
        if (!trainingSupportQualified)
            best.independentSupportFrames = 0;
    }
    mLastAlignmentDiag.candidateCount = static_cast<int>(mLastAlignmentCandidates.size());
    mLastAlignmentDiag.selectedCandidate = 0;
    mLastAlignmentDiag.ransacInliers = best.inliers;
    mLastAlignmentDiag.ransacInlierRatio = best.inlierRatio;
    mLastAlignmentDiag.ransacScore = best.ransacScore;
    mLastAlignmentDiag.coarseScale = best.scale;
    mLastAlignmentDiag.finalScale = best.scale;
    mLastAlignmentDiag.selectedIcpFitness = best.icpFitness;
    mLastAlignmentDiag.selectedVoxelOverlap = best.voxelOverlap;
    mLastAlignmentDiag.selectedScore = best.totalScore;
    mLastAlignmentDiag.independentSupportFrames = best.independentSupportFrames;
    if (outFitness) *outFitness = best.icpFitness;
    if (outSelectedEdgeIndices) *outSelectedEdgeIndices = best.inlierIdx;
    return best.T;
}

// ============================================================
// 多机一致体素 BA（v3）：Huber 鲁棒核 + IRLS 联合优化
//
// 在 v1 的"src → 共识体素 centroid"对应基础上加 Huber 鲁棒核：
//   - 每对的 base 权重 = belief.Quality()（先验：长期高质量点更可信）
//   - 每对的 robust 权重 = w_base × huber(|residual|, threshold)
//   - 残差小的对正常贡献；残差大的对（错配/动态物体）权重线性衰减但不完全屏蔽
//   - IRLS：动态重算权重 → 加权 Umeyama → 新 T → 重算残差 → 直到收敛
//
// 输出 RMSE 和 anchor 数，给守门员作主指标。
// ============================================================
Eigen::Matrix4f MapUpdater::RefineAlignmentWithConsensusVoxels(
    Map* pNewMap,
    const BeliefMap& bmap,
    const Eigen::Matrix4f& initT,
    int   minContributors,
    int   maxIter,
    float convergenceEps,
    int   minAnchors,
    float huberThresh,
    float* outRMSE,
    int*   outAnchors) {

    if (outRMSE)    *outRMSE    = std::numeric_limits<float>::infinity();
    if (outAnchors) *outAnchors = 0;

    if (!pNewMap || bmap.Size() == 0) return initT;
    const float vs = bmap.VoxelSize();
    if (vs <= 0.f) return initT;

    std::vector<MapPoint*> vpMPs = pNewMap->GetAllMapPoints();
    if (vpMPs.empty()) return initT;

    // 预筛：所有有效 client 坐标 MP
    std::vector<Eigen::Vector3f> srcLocal;
    srcLocal.reserve(vpMPs.size());
    for (MapPoint* mp : vpMPs) {
        if (!mp || mp->isBad()) continue;
        srcLocal.push_back(mp->GetWorldPos());
    }
    if (srcLocal.empty()) return initT;

    Eigen::Matrix4f T = initT;
    int   lastAnchors = 0;
    float lastRMSE    = std::numeric_limits<float>::infinity();
    const float huberSq = huberThresh * huberThresh;
    const int64_t now_us = NowUs();   // freshness 基准：陈旧 anchor 权重自动衰减

    for (int iter = 0; iter < maxIter; ++iter) {
        // 1) 用当前 T 建立 src→anchor 对应：投到全局 → 查体素 → 命中共识体素
        std::vector<Eigen::Vector3f> src;  src.reserve(srcLocal.size());
        std::vector<Eigen::Vector3f> dst;  dst.reserve(srcLocal.size());
        std::vector<float>           qBase;  qBase.reserve(srcLocal.size());

        for (const auto& p : srcLocal) {
            Eigen::Vector3f g = TransformPoint(p, T);
            VoxelKey k = PointToVoxel(g, vs);
            Eigen::Vector3f anchor;
            float q = 0.f;
            if (!bmap.GetConsensusAnchor(k, minContributors, anchor, q,
                                         /*sigma_ref=*/0.05f, now_us)) continue;
            src.push_back(p);
            dst.push_back(anchor);
            qBase.push_back(std::max(0.05f, q));
        }

        const int nAnchors = static_cast<int>(src.size());
        if (nAnchors < minAnchors) {
            std::cout << "[MapUpdater] BA(v3) iter=" << iter
                      << " anchors=" << nAnchors << " < " << minAnchors
                      << "，停止精修（信号不足）" << std::endl;
            break;
        }

        // 2) 算每对的残差，套 Huber 计算 robust 权重
        std::vector<float> wRobust(nAnchors);
        double sumSq = 0.0;
        int    huberDownweighted = 0;
        for (int i = 0; i < nAnchors; ++i) {
            Eigen::Vector3f pT = TransformPoint(src[i], T);
            float r2 = (pT - dst[i]).squaredNorm();
            float scale = 1.0f;
            if (r2 > huberSq) {
                // |r| > thresh：权重线性衰减 thresh/|r|
                scale = huberThresh / std::sqrt(r2);
                ++huberDownweighted;
            }
            wRobust[i] = qBase[i] * scale;
            sumSq += r2;
        }
        float rmse = static_cast<float>(std::sqrt(sumSq / nAnchors));

        // 3) 加权 Umeyama
        Eigen::Matrix4f Tnew = EstimateTransform(src, dst, &wRobust);
        if (!Tnew.allFinite()) {
            std::cout << "[MapUpdater] BA(v3) iter=" << iter << " 解非有限，停止" << std::endl;
            break;
        }

        // 4) 收敛判定
        float dnorm = (Tnew - T).norm();
        std::cout << "[MapUpdater] BA(v3) iter=" << iter
                  << " anchors=" << nAnchors
                  << " RMSE=" << rmse << " m"
                  << " huber衰减=" << huberDownweighted << "/" << nAnchors
                  << " |ΔT|=" << dnorm << std::endl;

        T = Tnew;
        lastAnchors = nAnchors;
        lastRMSE    = rmse;
        if (dnorm < convergenceEps) {
            std::cout << "[MapUpdater] BA(v3) 收敛（|ΔT|<" << convergenceEps << "）" << std::endl;
            break;
        }
    }

    if (outRMSE)    *outRMSE    = lastRMSE;
    if (outAnchors) *outAnchors = lastAnchors;

    if (lastAnchors > 0) {
        std::cout << "[MapUpdater] 多机一致 BA(v3) 完成，最终 anchors=" << lastAnchors
                  << " RMSE=" << lastRMSE << " m" << std::endl;
    }
    return T;
}

Eigen::Matrix4f MapUpdater::FeatureBasedAlign(Map* pNewMap, Map* pOldMap,
                                              const BeliefMap* pBeliefMap) {
    mLastAlignmentDiag = AlignmentDiagnostics{};
    mLastAlignmentDiag.randomSeed = mRandomSeed;
    if (!pNewMap || !pOldMap) return Eigen::Matrix4f::Identity();

    std::vector<MapPoint*> vpNewMPs = pNewMap->GetAllMapPoints();
    std::vector<MapPoint*> vpOldMPs = pOldMap->GetAllMapPoints();
    if (vpNewMPs.empty() || vpOldMPs.empty()) {
        std::cerr << "[MapUpdater] 地图点不足，无法配准" << std::endl;
        return Eigen::Matrix4f::Identity();
    }

    std::vector<Eigen::Vector3f> srcPoints, dstPoints;
    std::vector<float> dstWeights;
    const bool useQuality = (pBeliefMap != nullptr) && (mVoxelSize > 0.f);
    MatchMapPoints(vpNewMPs, vpOldMPs, srcPoints, dstPoints,
                   useQuality ? &dstWeights : nullptr,
                   useQuality ? pBeliefMap : nullptr,
                   useQuality ? mVoxelSize : 0.0f);
    mLastAlignmentDiag.featureMatches = static_cast<int>(srcPoints.size());
    if (srcPoints.size() < 3) {
        std::cerr << "[MapUpdater] 有效匹配 < 3，返回单位矩阵" << std::endl;
        return Eigen::Matrix4f::Identity();
    }

    // Raw min/max is easily dominated by a handful of corrupt ORB map points.
    // Metric RGB-D alignment must stay at a physically meaningful tolerance.
    const float diag = RobustSpatialDiagonal(dstPoints);
    const float inlierThresh = mMetricAlignment
        ? std::max(0.10f, std::min(0.30f, diag * 0.015f))
        : std::max(0.05f, diag * 0.02f);
    std::cout << "[MapUpdater] RANSAC 内点阈值=" << inlierThresh
              << " (旧地图鲁棒对角线=" << diag << ")"
              << (useQuality ? " [quality-weighted]" : "") << std::endl;

    Eigen::Matrix4f T = EstimateTransformRANSAC(srcPoints, dstPoints, 3000, inlierThresh,
                                                useQuality ? &dstWeights : nullptr);
    mLastAlignmentDiag.coarseScale = std::cbrt(std::abs(T.block<3,3>(0,0).determinant()));
    mLastAlignmentDiag.candidateCount = static_cast<int>(mLastAlignmentCandidates.size());
    return T;
}

Eigen::Matrix4f MapUpdater::ICPRefine(Map* pNewMap, Map* pOldMap,
                                      const Eigen::Matrix4f& initGuess,
                                      float maxCorrespondenceDist,
                                      int maxIterations,
                                      float* outFitness) {
    if (outFitness) *outFitness = std::numeric_limits<float>::infinity();
    if (!pNewMap || !pOldMap) return initGuess;

    pcl::PointCloud<pcl::PointXYZ>::Ptr src(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::PointCloud<pcl::PointXYZ>::Ptr tgt(new pcl::PointCloud<pcl::PointXYZ>());
    std::vector<Eigen::Vector3f> targetPositions;
    targetPositions.reserve(pOldMap->GetAllMapPoints().size());
    for (MapPoint* pMP : pNewMap->GetAllMapPoints()) {
        if (!pMP || pMP->isBad()) continue;
        Eigen::Vector3f p = pMP->GetWorldPos();
        src->push_back(pcl::PointXYZ(p.x(), p.y(), p.z()));
    }
    for (MapPoint* pMP : pOldMap->GetAllMapPoints()) {
        if (!pMP || pMP->isBad()) continue;
        Eigen::Vector3f p = pMP->GetWorldPos();
        tgt->push_back(pcl::PointXYZ(p.x(), p.y(), p.z()));
        targetPositions.push_back(p);
    }
    if (src->empty() || tgt->empty()) {
        std::cerr << "[MapUpdater] ICP 输入为空，跳过精配准" << std::endl;
        return initGuess;
    }

    // Use robust extents so isolated map-point explosions cannot turn local
    // ICP into a kilometre-scale nearest-neighbour matcher.
    {
        const float diagonal = RobustSpatialDiagonal(targetPositions);
        if (mMetricAlignment) {
            maxCorrespondenceDist = std::max(
                0.15f, std::min(0.50f, maxCorrespondenceDist));
        } else {
            maxCorrespondenceDist = std::max(
                maxCorrespondenceDist, diagonal * 0.05f);
        }
        std::cout << "[MapUpdater] ICP maxCorrespondenceDist="
                  << maxCorrespondenceDist
                  << " (tgt 鲁棒对角=" << diagonal << ")" << std::endl;
    }

    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(src);
    icp.setInputTarget(tgt);
    icp.setMaxCorrespondenceDistance(maxCorrespondenceDist);
    icp.setMaximumIterations(maxIterations);
    icp.setTransformationEpsilon(1e-8);
    icp.setEuclideanFitnessEpsilon(1e-6);

    pcl::PointCloud<pcl::PointXYZ> aligned;
    icp.align(aligned, initGuess);
    if (!icp.hasConverged()) {
        std::cerr << "[MapUpdater] ICP 未收敛，使用粗配准结果" << std::endl;
        return initGuess;
    }
    // The simple whole-scan updater must allow points belonging to newly
    // occupied regions outside the prior. Evaluate alignment on the pairs
    // admitted by ICP, rather than letting uncovered geometry veto a scan.
    // PCL compares squared distances against getFitnessScore's max_range.
    float fitness = static_cast<float>(mIndexedFeatureMatching
        ? icp.getFitnessScore(maxCorrespondenceDist * maxCorrespondenceDist)
        : icp.getFitnessScore());
    if (outFitness) *outFitness = fitness;
    std::cout << "[MapUpdater] ICP 收敛，fitness=" << fitness << std::endl;
    return icp.getFinalTransformation();
}

Eigen::Matrix4f MapUpdater::ICPRefinePoints(
    const std::vector<Eigen::Vector3f>& sourcePoints,
    const std::vector<Eigen::Vector3f>& targetPoints,
    const Eigen::Matrix4f& initGuess,
    float maxCorrespondenceDist,
    int maxIterations,
    float* outFitness,
    float* outOverlap,
    float* outReverseOverlap) {
    if (outFitness) *outFitness = std::numeric_limits<float>::infinity();
    if (outOverlap) *outOverlap = 0.0f;
    if (outReverseOverlap) *outReverseOverlap = 0.0f;
    if (!initGuess.allFinite() || !std::isfinite(maxCorrespondenceDist) ||
        maxCorrespondenceDist <= 0.0f || sourcePoints.size() < 20 ||
        targetPoints.size() < 20) {
        return initGuess;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr source(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::PointCloud<pcl::PointXYZ>::Ptr target(new pcl::PointCloud<pcl::PointXYZ>());
    source->reserve(sourcePoints.size());
    target->reserve(targetPoints.size());
    for (const Eigen::Vector3f& point : sourcePoints) {
        if (point.allFinite()) source->push_back(pcl::PointXYZ(point.x(), point.y(), point.z()));
    }
    for (const Eigen::Vector3f& point : targetPoints) {
        if (point.allFinite()) target->push_back(pcl::PointXYZ(point.x(), point.y(), point.z()));
    }
    if (source->size() < 20 || target->size() < 20) return initGuess;

    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(source);
    icp.setInputTarget(target);
    icp.setMaxCorrespondenceDistance(maxCorrespondenceDist);
    icp.setMaximumIterations(std::max(1, maxIterations));
    icp.setTransformationEpsilon(1e-9);
    icp.setEuclideanFitnessEpsilon(1e-7);
    pcl::PointCloud<pcl::PointXYZ> aligned;
    icp.align(aligned, initGuess);
    if (!icp.hasConverged() || !icp.getFinalTransformation().allFinite()) {
        return initGuess;
    }

    const Eigen::Matrix4f refined = icp.getFinalTransformation();

    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(target);
    const float maxDistanceSquared = maxCorrespondenceDist * maxCorrespondenceDist;
    size_t overlapping = 0;
    double inlierSquaredDistanceSum = 0.0;
    std::vector<int> indices(1);
    std::vector<float> squaredDistances(1);
    for (const Eigen::Vector3f& point : sourcePoints) {
        if (!point.allFinite()) continue;
        const Eigen::Vector3f transformed = TransformPoint(point, refined);
        const pcl::PointXYZ query(transformed.x(), transformed.y(), transformed.z());
        if (tree.nearestKSearch(query, 1, indices, squaredDistances) > 0 &&
            !squaredDistances.empty() && squaredDistances.front() <= maxDistanceSquared) {
            ++overlapping;
            inlierSquaredDistanceSum += squaredDistances.front();
        }
    }
    if (outFitness) {
        *outFitness = overlapping > 0
            ? static_cast<float>(inlierSquaredDistanceSum / overlapping)
            : std::numeric_limits<float>::infinity();
    }
    if (outOverlap) {
        *outOverlap = static_cast<float>(overlapping) /
                      static_cast<float>(std::max<size_t>(1, sourcePoints.size()));
    }
    if (outReverseOverlap) {
        pcl::PointCloud<pcl::PointXYZ>::Ptr alignedSource(
            new pcl::PointCloud<pcl::PointXYZ>(aligned));
        pcl::KdTreeFLANN<pcl::PointXYZ> reverseTree;
        reverseTree.setInputCloud(alignedSource);
        size_t reverseOverlapping = 0;
        for (const Eigen::Vector3f& point : targetPoints) {
            if (!point.allFinite()) continue;
            const pcl::PointXYZ query(point.x(), point.y(), point.z());
            if (reverseTree.nearestKSearch(
                    query, 1, indices, squaredDistances) > 0 &&
                !squaredDistances.empty() &&
                squaredDistances.front() <= maxDistanceSquared) {
                ++reverseOverlapping;
            }
        }
        *outReverseOverlap = static_cast<float>(reverseOverlapping) /
            static_cast<float>(std::max<size_t>(1, targetPoints.size()));
    }
    return refined;
}

Eigen::Matrix4f MapUpdater::SearchGravityAlignedDenseCorrection(
    const std::vector<Eigen::Vector3f>& sourcePoints,
    const std::vector<Eigen::Vector3f>& targetPoints,
    const Eigen::Matrix4f& initGuess,
    float gridResolution,
    float maxTranslation,
    float maxVerticalTranslation,
    float maxYawDeg,
    float yawStepDeg,
    DenseGlobalAlignmentDiagnostics* diagnostics) {
    DenseGlobalAlignmentDiagnostics report;
    if (diagnostics) *diagnostics = report;
    if (!initGuess.allFinite() || sourcePoints.size() < 100 ||
        targetPoints.size() < 100 || !std::isfinite(gridResolution) ||
        gridResolution <= 0.0f || !std::isfinite(maxTranslation) ||
        maxTranslation <= 0.0f || !std::isfinite(maxYawDeg) ||
        maxYawDeg < 0.0f || !std::isfinite(maxVerticalTranslation) ||
        maxVerticalTranslation < 0.0f || !std::isfinite(yawStepDeg) ||
        yawStepDeg <= 0.0f) {
        return initGuess;
    }

    const std::vector<Eigen::Vector3f> sourceBase =
        TransformPoints(sourcePoints, initGuess);
    const RobustPointBounds sourceBounds = EstimateRobustBounds(sourceBase);
    const RobustPointBounds targetBounds = EstimateRobustBounds(targetPoints);
    if (!sourceBounds.valid || !targetBounds.valid) return initGuess;
    report.correctionZ = std::max(
        -maxVerticalTranslation,
        std::min(maxVerticalTranslation,
                 targetBounds.floorZ - sourceBounds.floorZ));

    using CellSet = std::unordered_set<GridCell2D, GridCell2DHash>;
    std::array<CellSet, 3> targetCells;
    for (const Eigen::Vector3f& point : targetPoints) {
        if (!point.allFinite() || point.x() < targetBounds.xMin ||
            point.x() > targetBounds.xMax || point.y() < targetBounds.yMin ||
            point.y() > targetBounds.yMax) {
            continue;
        }
        const int band = HeightBand(point.z() - targetBounds.floorZ);
        if (band < 0) continue;
        targetCells[static_cast<size_t>(band)].insert(GridCell2D{
            static_cast<int>(std::floor(point.x() / gridResolution)),
            static_cast<int>(std::floor(point.y() / gridResolution))});
    }
    for (const CellSet& cells : targetCells) {
        report.targetCells += static_cast<int>(cells.size());
    }
    if (report.targetCells < 100) return initGuess;

    const int shiftCells = std::max(
        1, static_cast<int>(std::floor(maxTranslation / gridResolution)));
    const int yawSteps = std::max(
        0, static_cast<int>(std::floor(maxYawDeg / yawStepDeg + 1e-4f)));
    float bestScore = -1.0f;
    float bestYaw = 0.0f;
    int bestShiftX = 0;
    int bestShiftY = 0;
    int bestSourceCells = 0;

    for (int yawIndex = -yawSteps; yawIndex <= yawSteps; ++yawIndex) {
        const float yawDeg = static_cast<float>(yawIndex) * yawStepDeg;
        const float yaw = yawDeg * static_cast<float>(M_PI / 180.0);
        const float cosine = std::cos(yaw);
        const float sine = std::sin(yaw);
        std::array<CellSet, 3> sourceCells;
        int minX = std::numeric_limits<int>::max();
        int maxX = std::numeric_limits<int>::min();
        int minY = std::numeric_limits<int>::max();
        int maxY = std::numeric_limits<int>::min();

        for (const Eigen::Vector3f& point : sourceBase) {
            if (!point.allFinite() || point.x() < sourceBounds.xMin ||
                point.x() > sourceBounds.xMax || point.y() < sourceBounds.yMin ||
                point.y() > sourceBounds.yMax) {
                continue;
            }
            const int band = HeightBand(point.z() - sourceBounds.floorZ);
            if (band < 0) continue;
            const float x = cosine * point.x() - sine * point.y();
            const float y = sine * point.x() + cosine * point.y();
            const GridCell2D cell{
                static_cast<int>(std::floor(x / gridResolution)),
                static_cast<int>(std::floor(y / gridResolution))};
            sourceCells[static_cast<size_t>(band)].insert(cell);
            minX = std::min(minX, cell.x);
            maxX = std::max(maxX, cell.x);
            minY = std::min(minY, cell.y);
            maxY = std::max(maxY, cell.y);
        }

        int sourceCellCount = 0;
        for (const CellSet& cells : sourceCells) {
            sourceCellCount += static_cast<int>(cells.size());
        }
        if (sourceCellCount < 100 || minX > maxX || minY > maxY) continue;
        const int templateWidth = maxX - minX + 1;
        const int templateHeight = maxY - minY + 1;
        if (templateWidth <= 0 || templateHeight <= 0 ||
            templateWidth > 4096 || templateHeight > 4096) {
            continue;
        }

        cv::Mat summedScores = cv::Mat::zeros(
            2 * shiftCells + 1, 2 * shiftCells + 1, CV_32F);
        for (size_t band = 0; band < sourceCells.size(); ++band) {
            if (sourceCells[band].empty() || targetCells[band].empty()) continue;
            cv::Mat sourceRaster = cv::Mat::zeros(
                templateHeight, templateWidth, CV_32F);
            for (const GridCell2D& cell : sourceCells[band]) {
                sourceRaster.at<float>(cell.y - minY, cell.x - minX) = 1.0f;
            }

            const int searchWidth = templateWidth + 2 * shiftCells;
            const int searchHeight = templateHeight + 2 * shiftCells;
            cv::Mat targetRaster = cv::Mat::zeros(
                searchHeight, searchWidth, CV_32F);
            const int searchMinX = minX - shiftCells;
            const int searchMinY = minY - shiftCells;
            for (const GridCell2D& cell : targetCells[band]) {
                const int x = cell.x - searchMinX;
                const int y = cell.y - searchMinY;
                if (x >= 0 && x < searchWidth && y >= 0 && y < searchHeight) {
                    targetRaster.at<float>(y, x) = 1.0f;
                }
            }
            cv::dilate(targetRaster, targetRaster, cv::Mat(), cv::Point(-1, -1), 1);
            cv::Mat bandScores;
            cv::matchTemplate(targetRaster, sourceRaster, bandScores, cv::TM_CCORR);
            summedScores += bandScores;
        }

        if (yawIndex == 0) {
            report.initialOverlap = summedScores.at<float>(
                shiftCells, shiftCells) / static_cast<float>(sourceCellCount);
        }
        for (int y = 0; y < summedScores.rows; ++y) {
            const int shiftY = y - shiftCells;
            for (int x = 0; x < summedScores.cols; ++x) {
                const int shiftX = x - shiftCells;
                const float translation = gridResolution * std::sqrt(
                    static_cast<float>(shiftX * shiftX + shiftY * shiftY));
                if (translation > maxTranslation + 1e-4f) continue;
                const float score = summedScores.at<float>(y, x) /
                                    static_cast<float>(sourceCellCount);
                if (score <= bestScore) continue;
                bestScore = score;
                bestYaw = yawDeg;
                bestShiftX = shiftX;
                bestShiftY = shiftY;
                bestSourceCells = sourceCellCount;
            }
        }
    }

    if (!std::isfinite(bestScore) || bestScore < 0.0f ||
        bestSourceCells < 100) {
        return initGuess;
    }
    report.valid = true;
    report.sourceCells = bestSourceCells;
    report.bestOverlap = bestScore;
    report.correctionX = static_cast<float>(bestShiftX) * gridResolution;
    report.correctionY = static_cast<float>(bestShiftY) * gridResolution;
    report.correctionYawDeg = bestYaw;
    if (diagnostics) *diagnostics = report;

    const float bestYawRad = bestYaw * static_cast<float>(M_PI / 180.0);
    Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
    correction(0, 0) = std::cos(bestYawRad);
    correction(0, 1) = -std::sin(bestYawRad);
    correction(1, 0) = std::sin(bestYawRad);
    correction(1, 1) = std::cos(bestYawRad);
    correction(0, 3) = report.correctionX;
    correction(1, 3) = report.correctionY;
    correction(2, 3) = report.correctionZ;
    return correction * initGuess;
}

Eigen::Matrix4f MapUpdater::SearchCameraPathCorrection(
    const std::vector<Eigen::Vector3f>& sourcePositions,
    const std::vector<Eigen::Vector3f>& targetPositions,
    const Eigen::Matrix4f& initGuess,
    float gridResolution,
    float maxTranslation,
    float maxYawDeg,
    float yawStepDeg,
    float matchDistance,
    float localReferenceRadiusM,
    DenseGlobalAlignmentDiagnostics* diagnostics) {
    DenseGlobalAlignmentDiagnostics report;
    if (diagnostics) *diagnostics = report;
    if (!initGuess.allFinite() || sourcePositions.size() < 4 ||
        targetPositions.size() < 4 || !std::isfinite(gridResolution) ||
        gridResolution <= 0.0f || !std::isfinite(maxTranslation) ||
        maxTranslation <= 0.0f || !std::isfinite(maxYawDeg) ||
        maxYawDeg < 0.0f || !std::isfinite(yawStepDeg) ||
        yawStepDeg <= 0.0f || !std::isfinite(matchDistance) ||
        matchDistance <= 0.0f || !std::isfinite(localReferenceRadiusM) ||
        localReferenceRadiusM < matchDistance) {
        return initGuess;
    }

    // Keep one representative per XY grid cell.  The archive and the
    // current route can have very different frame rates; using every frame
    // would make the denser trajectory dominate the translation vote.
    auto PreparePath = [&](const std::vector<Eigen::Vector3f>& input,
                           size_t maximum) {
        std::vector<Eigen::Vector3f> output;
        output.reserve(std::min(input.size(), maximum));
        std::unordered_set<GridCell2D, GridCell2DHash> occupied;
        occupied.reserve(std::min(input.size(), maximum) * 2u);
        for (const Eigen::Vector3f& point : input) {
            if (!point.allFinite()) continue;
            const GridCell2D cell{
                static_cast<int>(std::floor(point.x() / gridResolution)),
                static_cast<int>(std::floor(point.y() / gridResolution))};
            if (occupied.insert(cell).second) output.push_back(point);
            if (output.size() >= maximum) break;
        }
        return output;
    };

    const std::vector<Eigen::Vector3f> source =
        PreparePath(TransformPoints(sourcePositions, initGuess), 800u);
    const std::vector<Eigen::Vector3f> target =
        PreparePath(targetPositions, 1600u);
    if (source.size() < 4 || target.size() < 4) return initGuess;
    report.sourceCells = static_cast<int>(source.size());
    report.targetCells = static_cast<int>(target.size());

    using Point2 = Eigen::Vector2f;
    std::vector<Point2> sourceXY;
    std::vector<Point2> targetXY;
    sourceXY.reserve(source.size());
    targetXY.reserve(target.size());
    for (const Eigen::Vector3f& point : source) {
        sourceXY.emplace_back(point.x(), point.y());
    }
    for (const Eigen::Vector3f& point : target) {
        targetXY.emplace_back(point.x(), point.y());
    }

    auto CellFor = [&](const Point2& point) {
        return GridCell2D{
            static_cast<int>(std::floor(point.x() / gridResolution)),
            static_cast<int>(std::floor(point.y() / gridResolution))};
    };
    std::unordered_map<GridCell2D, std::vector<int>, GridCell2DHash>
        targetBuckets;
    targetBuckets.reserve(targetXY.size() * 2u);
    for (size_t index = 0; index < targetXY.size(); ++index) {
        targetBuckets[CellFor(targetXY[index])].push_back(
            static_cast<int>(index));
    }

    const int matchRadiusCells = std::max(
        1, static_cast<int>(std::ceil(matchDistance / gridResolution)) + 1);
    const int localRadiusCells = std::max(
        matchRadiusCells,
        static_cast<int>(std::ceil(localReferenceRadiusM / gridResolution)) +
            1);
    const float matchSquared = matchDistance * matchDistance;
    const float localSquared = localReferenceRadiusM * localReferenceRadiusM;

    auto NearestDistanceSquared = [&](const Point2& query,
                                      const std::unordered_map<
                                          GridCell2D, std::vector<int>,
                                          GridCell2DHash>& buckets,
                                      const std::vector<Point2>& points,
                                      int radiusCells) {
        const GridCell2D center = CellFor(query);
        float best = std::numeric_limits<float>::infinity();
        for (int dy = -radiusCells; dy <= radiusCells; ++dy) {
            for (int dx = -radiusCells; dx <= radiusCells; ++dx) {
                const GridCell2D cell{center.x + dx, center.y + dy};
                const auto found = buckets.find(cell);
                if (found == buckets.end()) continue;
                for (const int index : found->second) {
                    const Point2 difference = query - points[
                        static_cast<size_t>(index)];
                    best = std::min(best, difference.squaredNorm());
                }
            }
        }
        return best;
    };

    struct PathScore {
        float score = -std::numeric_limits<float>::infinity();
        float sourceOverlap = 0.0f;
        float localReverse = 0.0f;
        float sourceQuality = 0.0f;
        float reverseQuality = 0.0f;
        int localReference = 0;
    };

    auto Evaluate = [&](const std::vector<Point2>& rotatedSource,
                        float translationX, float translationY) {
        PathScore result;
        std::vector<Point2> transformed;
        transformed.reserve(rotatedSource.size());
        for (const Point2& point : rotatedSource) {
            transformed.emplace_back(
                point.x() + translationX, point.y() + translationY);
        }

        std::unordered_map<GridCell2D, std::vector<int>, GridCell2DHash>
            sourceBuckets;
        sourceBuckets.reserve(transformed.size() * 2u);
        for (size_t index = 0; index < transformed.size(); ++index) {
            sourceBuckets[CellFor(transformed[index])].push_back(
                static_cast<int>(index));
        }

        int sourceMatches = 0;
        float sourceQuality = 0.0f;
        for (const Point2& point : transformed) {
            const float squared = NearestDistanceSquared(
                point, targetBuckets, targetXY, localRadiusCells);
            if (std::isfinite(squared)) {
                const float distance = std::sqrt(squared);
                if (squared <= matchSquared) ++sourceMatches;
                sourceQuality += std::max(
                    0.0f, 1.0f - distance / matchDistance);
            }
        }

        int localReference = 0;
        int localMatches = 0;
        float reverseQuality = 0.0f;
        for (const Point2& point : targetXY) {
            const float squared = NearestDistanceSquared(
                point, sourceBuckets, transformed, localRadiusCells);
            if (!std::isfinite(squared) || squared > localSquared) continue;
            ++localReference;
            const float distance = std::sqrt(squared);
            if (squared <= matchSquared) ++localMatches;
            reverseQuality += std::max(
                0.0f, 1.0f - distance / matchDistance);
        }

        result.sourceOverlap = static_cast<float>(sourceMatches) /
            static_cast<float>(std::max<size_t>(1u, transformed.size()));
        result.sourceQuality = sourceQuality /
            static_cast<float>(std::max<size_t>(1u, transformed.size()));
        result.localReference = localReference;
        if (localReference > 0) {
            result.localReverse = static_cast<float>(localMatches) /
                static_cast<float>(localReference);
            result.reverseQuality = reverseQuality /
                static_cast<float>(localReference);
        }

        // A local reverse denominator prevents a short route from being
        // penalized by the unobserved remainder of a complete prior route.
        // Give very small local corridors only half weight so an accidental
        // contact with a few points cannot win the global search.
        const float localConfidence = std::min(
            1.0f, static_cast<float>(localReference) / 24.0f);
        const float reverseTerm = result.reverseQuality *
            (0.50f + 0.50f * localConfidence);
        result.score = 0.70f * result.sourceQuality +
                       0.30f * reverseTerm;
        return result;
    };

    auto Better = [](const PathScore& left, const PathScore& right) {
        if (left.score != right.score) return left.score > right.score;
        if (left.sourceQuality != right.sourceQuality) {
            return left.sourceQuality > right.sourceQuality;
        }
        return left.localReference > right.localReference;
    };

    // The zero correction is retained as a diagnostic even when it is not a
    // translation-vote candidate.
    std::vector<Point2> zeroRotated = sourceXY;
    const PathScore initialScore = Evaluate(zeroRotated, 0.0f, 0.0f);
    report.initialOverlap = initialScore.score > 0.0f
        ? initialScore.score : 0.0f;

    float bestYawDeg = 0.0f;
    float bestTranslationX = 0.0f;
    float bestTranslationY = 0.0f;
    PathScore bestScore = initialScore;
    bool found = std::isfinite(bestScore.score);

    const int yawSteps = std::max(
        0, static_cast<int>(std::floor(maxYawDeg / yawStepDeg + 1e-4f)));
    const int maximumVoteCandidates = 8;
    for (int yawIndex = -yawSteps; yawIndex <= yawSteps; ++yawIndex) {
        const float yawDeg = static_cast<float>(yawIndex) * yawStepDeg;
        const float yaw = yawDeg * static_cast<float>(M_PI / 180.0);
        const float cosine = std::cos(yaw);
        const float sine = std::sin(yaw);
        std::vector<Point2> rotated;
        rotated.reserve(sourceXY.size());
        for (const Point2& point : sourceXY) {
            rotated.emplace_back(
                cosine * point.x() - sine * point.y(),
                sine * point.x() + cosine * point.y());
        }

        struct Vote {
            GridCell2D cell;
            int count = 0;
        };
        std::unordered_map<GridCell2D, int, GridCell2DHash> votes;
        votes.reserve(sourceXY.size() * 4u);
        for (const Point2& sourcePoint : rotated) {
            for (const Point2& targetPoint : targetXY) {
                const float translationX = targetPoint.x() - sourcePoint.x();
                const float translationY = targetPoint.y() - sourcePoint.y();
                if (translationX * translationX +
                        translationY * translationY >
                    maxTranslation * maxTranslation) {
                    continue;
                }
                const GridCell2D cell{
                    static_cast<int>(std::lround(
                        translationX / gridResolution)),
                    static_cast<int>(std::lround(
                        translationY / gridResolution))};
                ++votes[cell];
            }
        }

        std::vector<Vote> ordered;
        ordered.reserve(votes.size());
        for (const auto& item : votes) {
            ordered.push_back(Vote{item.first, item.second});
        }
        std::sort(ordered.begin(), ordered.end(),
            [](const Vote& left, const Vote& right) {
                return left.count > right.count;
            });
        if (ordered.size() > maximumVoteCandidates) {
            ordered.resize(maximumVoteCandidates);
        }

        std::unordered_set<GridCell2D, GridCell2DHash> candidateCells;
        candidateCells.reserve(ordered.size() * 16u + 1u);
        candidateCells.insert(GridCell2D{0, 0});
        for (const Vote& vote : ordered) {
            // Evaluate a small neighbourhood around each quantized vote so
            // the grid does not impose a 25 cm translation error on ICP.
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    candidateCells.insert(GridCell2D{
                        vote.cell.x + dx, vote.cell.y + dy});
                }
            }
        }

        for (const GridCell2D& cell : candidateCells) {
            const float translationX =
                static_cast<float>(cell.x) * gridResolution;
            const float translationY =
                static_cast<float>(cell.y) * gridResolution;
            if (translationX * translationX +
                    translationY * translationY >
                maxTranslation * maxTranslation + 1e-4f) {
                continue;
            }
            const PathScore score = Evaluate(
                rotated, translationX, translationY);
            if (!found || Better(score, bestScore)) {
                found = true;
                bestScore = score;
                bestYawDeg = yawDeg;
                bestTranslationX = translationX;
                bestTranslationY = translationY;
            }
        }
    }

    if (!found || !std::isfinite(bestScore.score) ||
        bestScore.sourceQuality <= 0.0f) {
        return initGuess;
    }
    report.valid = true;
    report.bestOverlap = std::max(0.0f, bestScore.score);
    report.correctionX = bestTranslationX;
    report.correctionY = bestTranslationY;
    report.correctionYawDeg = bestYawDeg;
    if (diagnostics) *diagnostics = report;

    const float yaw = bestYawDeg * static_cast<float>(M_PI / 180.0);
    Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
    correction(0, 0) = std::cos(yaw);
    correction(0, 1) = -std::sin(yaw);
    correction(1, 0) = std::sin(yaw);
    correction(1, 1) = std::cos(yaw);
    correction(0, 3) = bestTranslationX;
    correction(1, 3) = bestTranslationY;
    return correction * initGuess;
}

std::vector<MapUpdater::DenseSeedVariant>
MapUpdater::BuildDenseSeedVariants(
    const Eigen::Matrix4f& sparseSeed,
    const Eigen::Matrix4f& occupancyCorrected,
    const DenseGlobalAlignmentDiagnostics& diagnostics,
    float minimumOccupancyOverlap,
    float minimumOccupancyGain) {
    std::vector<DenseSeedVariant> variants;
    if (!sparseSeed.allFinite()) return variants;

    Eigen::Matrix4f verticalSeed = sparseSeed;
    if (diagnostics.valid && std::isfinite(diagnostics.correctionZ)) {
        Eigen::Matrix4f verticalCorrection = Eigen::Matrix4f::Identity();
        verticalCorrection(2, 3) = diagnostics.correctionZ;
        verticalSeed = verticalCorrection * sparseSeed;
    }
    DenseSeedVariant original;
    original.transform = verticalSeed;
    original.occupancyOverlap = diagnostics.valid &&
            std::isfinite(diagnostics.initialOverlap)
        ? diagnostics.initialOverlap : 0.0f;
    variants.push_back(original);

    const float gain = diagnostics.bestOverlap - diagnostics.initialOverlap;
    const bool correctionAccepted = diagnostics.valid &&
        occupancyCorrected.allFinite() &&
        std::isfinite(diagnostics.bestOverlap) &&
        std::isfinite(gain) &&
        diagnostics.bestOverlap >= minimumOccupancyOverlap &&
        gain >= minimumOccupancyGain;
    if (!correctionAccepted) return variants;

    const Eigen::Matrix4f difference =
        occupancyCorrected * verticalSeed.inverse();
    const float translation = difference.block<3, 1>(0, 3).norm();
    const float matrixDifference =
        (occupancyCorrected - verticalSeed).cwiseAbs().maxCoeff();
    if (translation < 0.02f && matrixDifference < 1e-3f) return variants;

    DenseSeedVariant corrected;
    corrected.transform = occupancyCorrected;
    corrected.occupancyOverlap = diagnostics.bestOverlap;
    corrected.occupancyCorrected = true;
    variants.push_back(corrected);
    return variants;
}

void MapUpdater::MatchMapPoints(
    const std::vector<MapPoint*>& vpNewMPs,
    const std::vector<MapPoint*>& vpOldMPs,
    std::vector<Eigen::Vector3f>& srcPoints,
    std::vector<Eigen::Vector3f>& dstPoints,
    std::vector<float>* dstWeights,
    const BeliefMap* pBeliefMap,
    float voxelSize) {

    auto oldPointOrder = vpOldMPs;
    auto newPointOrder = vpNewMPs;
    if (mIndexedFeatureMatching) {
        const auto stableOrder = [](MapPoint* first, MapPoint* second) {
            if (!first || !second) return first != nullptr;
            return first->mnId < second->mnId;
        };
        std::sort(oldPointOrder.begin(),oldPointOrder.end(),stableOrder);
        std::sort(newPointOrder.begin(),newPointOrder.end(),stableOrder);
    }
    // 收集旧地图所有有效点的描述符 + 位姿
    std::vector<cv::Mat> oldDescriptors;
    std::vector<Eigen::Vector3f> oldPositions;
    oldDescriptors.reserve(vpOldMPs.size());
    oldPositions.reserve(vpOldMPs.size());
    for (MapPoint* pOldMP : oldPointOrder) {
        if (!pOldMP || pOldMP->isBad()) continue;
        cv::Mat desc = pOldMP->GetDescriptor();
        if (desc.empty() || desc.type() != CV_8U || desc.total() != 32) continue;
        oldDescriptors.push_back(desc);
        oldPositions.push_back(pOldMP->GetWorldPos());
    }
    if (oldDescriptors.empty()) return;

    std::vector<cv::Mat> newDescriptors;
    std::vector<Eigen::Vector3f> newPositions;
    newDescriptors.reserve(vpNewMPs.size());
    newPositions.reserve(vpNewMPs.size());
    for (MapPoint* pNewMP : newPointOrder) {
        if (!pNewMP || pNewMP->isBad()) continue;
        cv::Mat desc = pNewMP->GetDescriptor();
        if (desc.empty() || desc.type() != CV_8U || desc.total() != 32) continue;
        newDescriptors.push_back(desc);
        newPositions.push_back(pNewMP->GetWorldPos());
    }
    if (newDescriptors.empty()) return;

    // 由于新旧地图初始时坐标系/尺度都未知，这里不做空间约束；
    // 但会做 Lowe ratio + 近似互检，减少重复纹理导致的单向假匹配。
    const float ratioThresh = 0.8f;
    const int   absDistMax  = 50;
    const int   strongDist  = 32;
    std::vector<int> bestOldForNew(newDescriptors.size(), -1);
    std::vector<int> bestDist1ForNew(newDescriptors.size(), INT_MAX);
    std::vector<int> bestDist2ForNew(newDescriptors.size(), INT_MAX);
    std::vector<int> bestNewForOld(oldDescriptors.size(), -1);
    std::vector<int> bestDistForOld(oldDescriptors.size(), INT_MAX);

    bool usedIndex = false;
    if (mIndexedFeatureMatching && oldDescriptors.size() >= 512 && newDescriptors.size() >= 512) {
        cv::Mat oldRows(static_cast<int>(oldDescriptors.size()),32,CV_8U);
        cv::Mat newRows(static_cast<int>(newDescriptors.size()),32,CV_8U);
        for (std::size_t index = 0; index < oldDescriptors.size(); ++index)
            oldDescriptors[index].reshape(1,1).copyTo(oldRows.row(static_cast<int>(index)));
        for (std::size_t index = 0; index < newDescriptors.size(); ++index)
            newDescriptors[index].reshape(1,1).copyTo(newRows.row(static_cast<int>(index)));
        VisualDescriptorIndexConfig indexConfig;
        indexConfig.table_number = 12;
        indexConfig.key_size = 16;
        indexConfig.multi_probe_level = 1;
        indexConfig.search_neighbours = 32;
        VisualDescriptorIndex oldIndex, newIndex;
        std::vector<std::vector<cv::DMatch>> forward, reverse;
        cv::RNG& random = cv::theRNG();
        const uint64_t savedRandomState = random.state;
        random.state = ConfiguredAlignmentSeed();
        const bool oldReady = oldIndex.Build(oldRows,indexConfig,nullptr);
        random.state = ConfiguredAlignmentSeed()+1u;
        const bool newReady = newIndex.Build(newRows,indexConfig,nullptr);
        random.state = savedRandomState;
        if (oldReady && newReady && oldIndex.KnnMatch(newRows,32,&forward) &&
            newIndex.KnnMatch(oldRows,32,&reverse)) {
            for (std::size_t ni = 0; ni < forward.size(); ++ni) {
                for (const auto& candidate : forward[ni]) {
                    const int oi = candidate.trainIdx;
                    if (oi < 0 || static_cast<std::size_t>(oi) >= oldDescriptors.size()) continue;
                    const int distance = DescriptorDistance(newDescriptors[ni],oldDescriptors[oi]);
                    if (distance < bestDist1ForNew[ni]) {
                        bestDist2ForNew[ni] = bestDist1ForNew[ni];
                        bestDist1ForNew[ni] = distance;
                        bestOldForNew[ni] = oi;
                    } else if (distance < bestDist2ForNew[ni]) {
                        bestDist2ForNew[ni] = distance;
                    }
                }
            }
            for (std::size_t oi = 0; oi < reverse.size(); ++oi) {
                for (const auto& candidate : reverse[oi]) {
                    const int ni = candidate.trainIdx;
                    if (ni < 0 || static_cast<std::size_t>(ni) >= newDescriptors.size()) continue;
                    const int distance = DescriptorDistance(oldDescriptors[oi],newDescriptors[ni]);
                    if (distance < bestDistForOld[oi]) {
                        bestDistForOld[oi] = distance;
                        bestNewForOld[oi] = ni;
                    }
                }
            }
            usedIndex = true;
        }
    }
    if (!usedIndex) {
        for (size_t ni = 0; ni < newDescriptors.size(); ++ni) {
            int minDist1 = INT_MAX, minDist2 = INT_MAX, bestOldIdx = -1;
            for (size_t oi = 0; oi < oldDescriptors.size(); ++oi) {
                int dist = DescriptorDistance(newDescriptors[ni], oldDescriptors[oi]);
                if (dist < minDist1) {
                    minDist2 = minDist1;
                    minDist1 = dist;
                    bestOldIdx = static_cast<int>(oi);
                } else if (dist < minDist2) {
                    minDist2 = dist;
                }
                if (dist < bestDistForOld[oi]) {
                    bestDistForOld[oi] = dist;
                    bestNewForOld[oi] = static_cast<int>(ni);
                }
            }
            bestOldForNew[ni] = bestOldIdx;
            bestDist1ForNew[ni] = minDist1;
            bestDist2ForNew[ni] = minDist2;
        }
    }

    int mutualAccepted = 0;
    int strongAccepted = 0;
    for (size_t ni = 0; ni < newDescriptors.size(); ++ni) {
        const int bestOldIdx = bestOldForNew[ni];
        if (bestOldIdx < 0) continue;
        const int minDist1 = bestDist1ForNew[ni];
        const int minDist2 = bestDist2ForNew[ni];
        const bool ratioOk = minDist1 < absDistMax &&
                             minDist2 < INT_MAX &&
                             minDist1 < minDist2 * ratioThresh;
        if (!ratioOk) continue;

        const bool mutual = bestNewForOld[bestOldIdx] == static_cast<int>(ni);
        const bool veryStrong = minDist1 <= strongDist;
        if (!mutual && !veryStrong) continue;

        srcPoints.push_back(newPositions[ni]);
        const Eigen::Vector3f& dstP = oldPositions[bestOldIdx];
        dstPoints.push_back(dstP);
        if (mutual) ++mutualAccepted;
        else ++strongAccepted;
        if (dstWeights && pBeliefMap && voxelSize > 0.f) {
            VoxelKey k = PointToVoxel(dstP, voxelSize);
            // freshness 启用：陈旧体素的权重自动衰减
            float q = pBeliefMap->QualityAt(k, /*sigma_ref=*/0.05f, NowUs());
            // 给最低权重 0.05 兜底，避免新近 promote 但 quality 还很低的点被完全屏蔽
            dstWeights->push_back(std::max(0.05f, q));
        }
    }
    std::cout << "[MapUpdater] 特征匹配对数：" << srcPoints.size()
              << " (mutual=" << mutualAccepted
              << ", strong=" << strongAccepted
              << ", indexed=" << usedIndex << ")";
    if (dstWeights && !dstWeights->empty()) {
        double sum = 0; float wmin = 1e9f, wmax = 0.f;
        for (float w : *dstWeights) { sum += w; if (w < wmin) wmin = w; if (w > wmax) wmax = w; }
        std::cout << " 权重 min=" << wmin << " max=" << wmax
                  << " mean=" << (sum / dstWeights->size());
    }
    std::cout << std::endl;
}

Eigen::Matrix4f MapUpdater::EstimateTransformRANSAC(
    const std::vector<Eigen::Vector3f>& src,
    const std::vector<Eigen::Vector3f>& dst,
    int maxIterations, float inlierThresh,
    const std::vector<float>* weights) {

    mLastAlignmentCandidates.clear();
    mLastAlignmentCandidates = EstimateTransformRANSACHypotheses(
        src, dst, maxIterations, inlierThresh, weights, 6);
    if (mLastAlignmentCandidates.empty()) return Eigen::Matrix4f::Identity();

    const AlignmentCandidate& best = mLastAlignmentCandidates.front();
    std::cout << "[MapUpdater] RANSAC 内点：" << best.inliers << "/" << src.size();
    if (weights) std::cout << " score=" << best.ransacScore;
    std::cout << " candidates=" << mLastAlignmentCandidates.size() << std::endl;
    mLastAlignmentDiag.ransacInliers = best.inliers;
    mLastAlignmentDiag.ransacInlierRatio = best.inlierRatio;
    mLastAlignmentDiag.ransacScore = best.ransacScore;
    return best.T;
}

std::vector<MapUpdater::AlignmentCandidate> MapUpdater::EstimateTransformRANSACHypotheses(
    const std::vector<Eigen::Vector3f>& src,
    const std::vector<Eigen::Vector3f>& dst,
    int maxIterations, float inlierThresh,
    const std::vector<float>* weights,
    int maxCandidates) {

    const int n = static_cast<int>(src.size());
    if (n < 3) return {};
    const bool weighted = (weights != nullptr) && (static_cast<int>(weights->size()) == n);
    const float sqThresh = inlierThresh * inlierThresh;
    std::vector<AlignmentCandidate> candidates;

    auto isDuplicate = [](const AlignmentCandidate& a, const AlignmentCandidate& b) {
        const float tDiff = (a.T.block<3,1>(0,3) - b.T.block<3,1>(0,3)).norm();
        const float sDiff = std::abs(a.scale - b.scale);
        const float mDiff = (a.T - b.T).norm();
        return tDiff < 0.20f && sDiff < 0.08f && mDiff < 0.40f;
    };

    auto insertCandidate = [&](AlignmentCandidate cand) {
        if (!cand.T.allFinite() || cand.inliers < 3) return;
        for (auto& existing : candidates) {
            if (!isDuplicate(cand, existing)) continue;
            const bool better = weighted ? (cand.ransacScore > existing.ransacScore)
                                         : (cand.inliers > existing.inliers);
            if (better) existing = std::move(cand);
            return;
        }
        candidates.push_back(std::move(cand));
    };

    for (int iter = 0; iter < maxIterations; ++iter) {
        std::vector<int> indices = RandomSample(3, n);
        std::vector<Eigen::Vector3f> srcSample, dstSample;
        for (int idx : indices) {
            srcSample.push_back(src[idx]);
            dstSample.push_back(dst[idx]);
        }

        const auto nonCollinear = [](const std::vector<Eigen::Vector3f>& points) {
            const Eigen::Vector3f a = points[1] - points[0];
            const Eigen::Vector3f b = points[2] - points[0];
            const float product = a.squaredNorm() * b.squaredNorm();
            return product > 1.0e-12f &&
                   a.cross(b).squaredNorm() > 1.0e-6f * product;
        };
        if (!nonCollinear(srcSample) || !nonCollinear(dstSample)) continue;

        Eigen::Matrix4f T = EstimateTransform(srcSample, dstSample);
        if (!T.allFinite()) continue;

        AlignmentCandidate cand;
        cand.T = T;
        cand.scale = TransformScale(T);
        float score = 0.f;
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3f pT = TransformPoint(src[i], T);
            float d2 = (pT - dst[i]).squaredNorm();
            if (d2 < sqThresh) {
                cand.inlierIdx.push_back(i);
                score += weighted ? (*weights)[i] : 1.0f;
            }
        }

        cand.inliers = static_cast<int>(cand.inlierIdx.size());
        cand.inlierRatio = static_cast<float>(cand.inliers) / n;
        cand.ransacScore = score;
        if (cand.inliers < 3) continue;

        // 用全部内点重估一次（更稳）；带权时调用加权 Umeyama
        std::vector<Eigen::Vector3f> srcIn, dstIn;
        std::vector<float> wIn;
        srcIn.reserve(cand.inliers);
        dstIn.reserve(cand.inliers);
        if (weighted) wIn.reserve(cand.inliers);
        for (int i : cand.inlierIdx) {
            srcIn.push_back(src[i]); dstIn.push_back(dst[i]);
            if (weighted) wIn.push_back((*weights)[i]);
        }
        Eigen::Matrix4f Trefined = EstimateTransform(srcIn, dstIn,
                                                     weighted ? &wIn : nullptr);
        if (Trefined.allFinite()) {
            cand.T = Trefined;
            cand.scale = TransformScale(Trefined);
        }
        insertCandidate(std::move(cand));

        std::sort(candidates.begin(), candidates.end(),
                  [weighted](const AlignmentCandidate& a, const AlignmentCandidate& b) {
                      if (weighted) return a.ransacScore > b.ransacScore;
                      return a.inliers > b.inliers;
                  });
        if (static_cast<int>(candidates.size()) > maxCandidates) {
            candidates.resize(maxCandidates);
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [weighted](const AlignmentCandidate& a, const AlignmentCandidate& b) {
                  if (weighted) return a.ransacScore > b.ransacScore;
                  return a.inliers > b.inliers;
              });
    return candidates;
}

Eigen::Matrix4f MapUpdater::EstimateTransform(
    const std::vector<Eigen::Vector3f>& src,
    const std::vector<Eigen::Vector3f>& dst,
    const std::vector<float>* weights) {

    // Umeyama 闭式解。单目允许 Sim(3)；RGB-D 使用 metric SE(3)。
    // 这里用"加权重采样到质心 + 加权方差/协方差"自实现，等价于把每个点视为权重份。
    const int n = static_cast<int>(src.size());
    if (n < 3) return Eigen::Matrix4f::Identity();

    const bool weighted = (weights != nullptr) && (static_cast<int>(weights->size()) == n);

    if (!weighted) {
        Eigen::Matrix<float, 3, Eigen::Dynamic> S(3, n), D(3, n);
        for (int i = 0; i < n; ++i) {
            S.col(i) = src[i];
            D.col(i) = dst[i];
        }
        return Eigen::umeyama(S, D, /*withScaling=*/!mMetricAlignment).cast<float>();
    }

    // 加权 Umeyama：均值/协方差/方差都按 w 加权
    double wsum = 0.0;
    for (int i = 0; i < n; ++i) wsum += std::max(0.f, (*weights)[i]);
    if (wsum < 1e-9) return Eigen::Matrix4f::Identity();

    Eigen::Vector3d muS = Eigen::Vector3d::Zero(), muD = Eigen::Vector3d::Zero();
    for (int i = 0; i < n; ++i) {
        double w = std::max(0.f, (*weights)[i]);
        muS += w * src[i].cast<double>();
        muD += w * dst[i].cast<double>();
    }
    muS /= wsum; muD /= wsum;

    Eigen::Matrix3d Sigma_DS = Eigen::Matrix3d::Zero();
    double varS = 0.0;
    for (int i = 0; i < n; ++i) {
        double w = std::max(0.f, (*weights)[i]);
        Eigen::Vector3d ds = src[i].cast<double>() - muS;
        Eigen::Vector3d dd = dst[i].cast<double>() - muD;
        Sigma_DS += w * (dd * ds.transpose());
        varS    += w * ds.squaredNorm();
    }
    Sigma_DS /= wsum;
    varS    /= wsum;
    if (varS < 1e-12) return Eigen::Matrix4f::Identity();

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(Sigma_DS,
                                          Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Vector3d S = svd.singularValues();
    Eigen::Matrix3d Sd = Eigen::Matrix3d::Identity();
    if (U.determinant() * V.determinant() < 0) Sd(2, 2) = -1.0;

    Eigen::Matrix3d R = U * Sd * V.transpose();
    const double scale = mMetricAlignment
        ? 1.0
        : (Sd.diagonal().asDiagonal() * S).sum() / varS;
    Eigen::Vector3d t = muD - scale * R * muS;

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3,3>(0,0) = scale * R;
    T.block<3,1>(0,3) = t;
    return T.cast<float>();
}

float MapUpdater::ComputeVoxelOverlap(Map* pNewMap, Map* pOldMap,
                                       const Eigen::Matrix4f& T,
                                       float voxelSize) const {
    if (!pNewMap || !pOldMap || voxelSize <= 0.0f || !T.allFinite()) return 0.0f;

    std::unordered_set<VoxelKey, VoxelKeyHash> oldKeys;
    for (MapPoint* mp : pOldMap->GetAllMapPoints()) {
        if (!mp || mp->isBad()) continue;
        oldKeys.insert(PointToVoxel(mp->GetWorldPos(), voxelSize));
    }
    if (oldKeys.empty()) return 0.0f;

    std::unordered_set<VoxelKey, VoxelKeyHash> newKeys;
    for (MapPoint* mp : pNewMap->GetAllMapPoints()) {
        if (!mp || mp->isBad()) continue;
        newKeys.insert(PointToVoxel(TransformPoint(mp->GetWorldPos(), T), voxelSize));
    }
    if (newKeys.empty()) return 0.0f;

    size_t shared = 0;
    for (const auto& k : newKeys) {
        if (oldKeys.count(k)) ++shared;
    }
    return static_cast<float>(shared) / static_cast<float>(newKeys.size());
}

float MapUpdater::TransformScale(const Eigen::Matrix4f& T) {
    if (!T.allFinite()) return 0.0f;
    Eigen::Matrix3f R = T.block<3,3>(0,0);
    return std::cbrt(std::abs(R.determinant()));
}

std::vector<int> MapUpdater::RandomSample(int k, int n) {
    if (k < 0 || n < 0 || k > n) return {};
    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), mRandomEngine);
    return std::vector<int>(indices.begin(), indices.begin() + k);
}

int MapUpdater::DescriptorDistance(const cv::Mat& a, const cv::Mat& b) {
    if (a.type() != CV_8U || b.type() != CV_8U) return INT_MAX;
    if (a.total() != 32 || b.total() != 32) return INT_MAX;
    const uchar* pa = a.ptr<uchar>();
    const uchar* pb = b.ptr<uchar>();
    int dist = 0;
    for (int i = 0; i < 32; ++i) dist += __builtin_popcount(pa[i] ^ pb[i]);
    return dist;
}

} // namespace ORB_SLAM3
