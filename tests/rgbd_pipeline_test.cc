#include "BeliefMap.h"
#include "BeliefMapMerger.h"
#include "FrameInput.h"
#include "ImuInput.h"
#include "Map.h"
#include "MapPoint.h"
#include "MapUpdater.h"
#include "RgbdDenseMapper.h"
#include "RgbdLocalPoseRefiner.h"
#include "RgbdPriorRouteFusion.h"

#include <boost/filesystem.hpp>
#include <opencv2/imgcodecs.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = boost::filesystem;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (condition) return;
    ++failures;
    std::cerr << "FAIL: " << message << std::endl;
}

void WriteImage(const fs::path& path, int width, int height, uint16_t value) {
    cv::Mat image(height, width, CV_16UC1, cv::Scalar(value));
    Check(cv::imwrite(path.string(), image), "cannot write " + path.string());
}

void TestFrameInput(const fs::path& root) {
    const fs::path rgb = root / "rgb";
    fs::create_directories(rgb);
    WriteImage(rgb / "frame10.png", 8, 6, 10);
    WriteImage(rgb / "frame2.png", 8, 6, 2);
    WriteImage(rgb / "frame1.png", 8, 6, 1);

    ORB_SLAM3::FrameInput input(rgb.string(), 5.0, cv::IMREAD_UNCHANGED);
    Check(input.Open(), "image directory should open");
    Check(input.FrameCount() == 3, "image count should be three");
    Check(fs::path(input.ImagePaths()[0]).filename().string() == "frame1.png",
          "natural sort first image");
    Check(fs::path(input.ImagePaths()[1]).filename().string() == "frame2.png",
          "natural sort second image");
    Check(fs::path(input.ImagePaths()[2]).filename().string() == "frame10.png",
          "natural sort third image");

    ORB_SLAM3::InputFrame frame;
    Check(input.ReadAt(1, frame), "random image access should work");
    Check(frame.index == 1 && frame.image.at<uint16_t>(0, 0) == 2,
          "random access must preserve stable source index");

    const fs::path shortDepth = root / "depth_short";
    fs::create_directories(shortDepth);
    WriteImage(shortDepth / "frame1.png", 8, 6, 1000);
    WriteImage(shortDepth / "frame2.png", 8, 6, 1000);
    ORB_SLAM3::FrameInput shortInput(
        shortDepth.string(), 5.0, cv::IMREAD_UNCHANGED);
    Check(shortInput.Open(), "short depth sequence should open");
    std::string error;
    Check(!ORB_SLAM3::FrameInput::ValidatePair(input, shortInput, &error),
          "different RGB/depth counts must be rejected");

    const fs::path oneRgb = root / "one_rgb";
    const fs::path oneDepth = root / "one_depth";
    fs::create_directories(oneRgb);
    fs::create_directories(oneDepth);
    WriteImage(oneRgb / "1.png", 8, 6, 1);
    WriteImage(oneDepth / "1.png", 9, 6, 1000);
    ORB_SLAM3::FrameInput rgbSize(oneRgb.string(), 5.0, cv::IMREAD_UNCHANGED);
    ORB_SLAM3::FrameInput depthSize(oneDepth.string(), 5.0, cv::IMREAD_UNCHANGED);
    Check(rgbSize.Open() && depthSize.Open(), "size test inputs should open");
    Check(!ORB_SLAM3::FrameInput::ValidatePair(rgbSize, depthSize, &error),
          "different RGB/depth sizes must be rejected");
}

void TestInertialTimeline(const fs::path& root) {
    const fs::path timestampPath = root / "frame_times.txt";
    {
        std::ofstream output(timestampPath.string());
        output << "0.10\n0.21\n0.31\n";
    }
    ORB_SLAM3::FrameTimestampSequence timestamps;
    std::string error;
    Check(timestamps.Load(timestampPath.string(), 3, &error),
          "frame timestamps should load");
    Check(timestamps.Size() == 3 &&
          std::abs(timestamps.At(1) - 0.21) < 1e-12,
          "frame timestamp values should be preserved");
    Check(ORB_SLAM3::FrameTimestampSequence::NearestIndex(
              timestamps.Values(), 0.205) == 1,
          "nearest timestamp lookup should find the depth frame");
    Check(!timestamps.Load(timestampPath.string(), 4, &error),
          "timestamp count mismatch should be rejected");

    const fs::path imuPath = root / "imu.txt";
    {
        std::ofstream output(imuPath.string());
        output << "0.00 1 2 3 4 5 6\n"
               << "0.05 2 3 4 5 6 7\n"
               << "0.10 3 4 5 6 7 8\n"
               << "0.15 4 5 6 7 8 9\n";
    }
    ORB_SLAM3::ImuInput imu;
    Check(imu.Load(imuPath.string(), &error), "TorWIC IMU rows should load");
    Check(imu.Covers(0.02, 0.14, 0.02, &error),
          "IMU should cover the image interval");
    const auto firstBatch = imu.ConsumeThrough(0.07);
    Check(firstBatch.size() == 3 &&
          std::abs(firstBatch.back().t - 0.10) < 1e-12,
          "IMU batch should include the first sample after the frame");
    Check((firstBatch.front().w - Eigen::Vector3f(1.0f, 2.0f, 3.0f)).norm() < 1e-6f &&
          (firstBatch.front().a - Eigen::Vector3f(4.0f, 5.0f, 6.0f)).norm() < 1e-6f,
          "TorWIC gyro/accelerometer columns should map to ORB-SLAM correctly");
    const auto secondBatch = imu.ConsumeThrough(0.14);
    Check(secondBatch.size() == 1 && imu.Remaining() == 0,
          "IMU samples must be consumed exactly once");
}

void TestGeometryAndBelief(const fs::path& root) {
    const Eigen::Vector3f point = ORB_SLAM3::RgbdDenseMapper::BackProjectPixel(
        60, 40, 2.0f, 100.0f, 100.0f, 50.0f, 40.0f);
    Check((point - Eigen::Vector3f(0.2f, 0.0f, 2.0f)).norm() < 1e-6f,
          "pinhole back-projection should be metric");

    const float frontalWeight =
        ORB_SLAM3::RgbdDenseMapper::ComputeIncidenceWeight(
            Eigen::Vector3f(0.0f, 0.0f, 2.0f),
            Eigen::Vector3f(-0.1f, 0.0f, 2.0f),
            Eigen::Vector3f(0.1f, 0.0f, 2.0f),
            Eigen::Vector3f(0.0f, -0.1f, 2.0f),
            Eigen::Vector3f(0.0f, 0.1f, 2.0f),
            0.12f, 0.55f, 0.15f);
    const float grazingWeight =
        ORB_SLAM3::RgbdDenseMapper::ComputeIncidenceWeight(
            Eigen::Vector3f(0.05f, 0.0f, 2.0f),
            Eigen::Vector3f(0.05f, -0.1f, 2.0f),
            Eigen::Vector3f(0.05f, 0.1f, 2.0f),
            Eigen::Vector3f(0.05f, 0.0f, 1.9f),
            Eigen::Vector3f(0.05f, 0.0f, 2.1f),
            0.12f, 0.55f, 0.15f);
    Check(std::abs(frontalWeight - 1.0f) < 1e-6f,
          "front-facing depth surface should retain full weight");
    Check(grazingWeight < 0.0f,
          "extreme grazing depth surface should be rejected");

    const Eigen::Vector3f origin = Eigen::Vector3f::Zero();
    const Eigen::Vector3f surface(0.0f, 0.0f, 1.0f);
    const auto freeKeys = ORB_SLAM3::RgbdDenseMapper::TraceFreeVoxels(
        origin, surface, 0.1f, 0.1f);
    const ORB_SLAM3::VoxelKey surfaceKey{0, 0, 10};
    bool containsSurface = false;
    for (const auto& key : freeKeys) {
        if (key == surfaceKey) containsSurface = true;
    }
    Check(!freeKeys.empty(), "ray tracing should produce free voxels");
    Check(!containsSurface, "ray tracing must not mark the surface voxel free");

    ORB_SLAM3::BeliefMap map(0.1f);
    std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>> seeds;
    seeds.emplace_back(surfaceKey, surface, cv::Mat());
    map.SeedVoxels(seeds);

    ORB_SLAM3::ObservationDelta delta;
    delta.robot_id = "test_robot";
    delta.voxel_size = 0.1f;
    ORB_SLAM3::ObservationDelta::Hit hit;
    hit.key = surfaceKey;
    hit.centroid = surface;
    hit.source_mask = ORB_SLAM3::EvidenceSensorDepth;
    delta.hits.push_back(hit);
    ORB_SLAM3::ObservationDelta::FreeSpace free;
    free.key = surfaceKey;
    free.n_views = 5;
    delta.free_space.push_back(free);

    ORB_SLAM3::BeliefMapMerger::Config config;
    config.enableViewBasedMisses = false;
    config.minContributors = 1;
    ORB_SLAM3::BeliefMapMerger merger(&map, config);
    merger.Merge(delta);
    ORB_SLAM3::BeliefVoxel voxel;
    Check(map.GetVoxel(surfaceKey, voxel), "hit voxel should remain in belief map");
    Check(voxel.n_negative == 0,
          "occupied evidence must take priority over free evidence in one delta");
    Check(voxel.prior_seed && voxel.live_positive == 1 &&
              __builtin_popcount(
                  voxel.live_positive_contributor_mask) == 1,
          "V8 belief state must separate prior seeds from live update evidence");

    const fs::path pcd = root / "committed.pcd";
    Check(map.ExportCommittedPCD(pcd.string()), "committed PCD export should work");
    pcl::PointCloud<pcl::PointXYZ> cloud;
    Check(pcl::io::loadPCDFile(pcd.string(), cloud) == 0,
          "exported committed PCD should reload");
    Check(cloud.size() == 1, "exported PCD should contain one committed voxel");

    const fs::path currentPcd = root / "current_observed.pcd";
    Check(map.ExportCurrentObservedPCD(currentPcd.string(), 1, 1),
          "current-observation PCD export should work");
    cloud.clear();
    Check(pcl::io::loadPCDFile(currentPcd.string(), cloud) == 0 &&
              cloud.size() == 1,
          "current-observation PCD should contain the live-confirmed seed");
}

void TestCoherentFreeSpaceDeletion(const fs::path& root) {
    ORB_SLAM3::BeliefMap map(0.1f);
    std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>> seeds;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            const ORB_SLAM3::VoxelKey key{x, y, 10};
            seeds.emplace_back(
                key, Eigen::Vector3f(0.1f * x, 0.1f * y, 1.0f), cv::Mat());
        }
    }
    map.SeedVoxels(seeds);

    ORB_SLAM3::BeliefMapMerger::Config config;
    config.enableViewBasedMisses = false;
    config.minContributors = 1;
    config.minDemoteMisses = 6;
    config.minDemoteMissRatio = 0.18f;
    config.minDemoteFreeSpaceContributors = 2;
    config.minRayFreeViews = 2;
    config.maxRayFreeObservations = 3;
    config.enableCoherentFreeSpace = true;
    config.coherentFreeRadiusVoxels = 1;
    config.coherentMinFreeNeighbors = 4;
    config.coherentMinComponentSize = 4;
    config.coherentHitProtectionRadiusVoxels = 1;
    config.coherentFreeObservations = 3;

    const auto makeDelta = [](const std::string& robot) {
        ORB_SLAM3::ObservationDelta delta;
        delta.robot_id = robot;
        delta.voxel_size = 0.1f;
        for (int x = -1; x <= 1; ++x) {
            for (int y = -1; y <= 1; ++y) {
                if (x == 0 && y == 0) continue;
                ORB_SLAM3::ObservationDelta::FreeSpace free;
                free.key = {x, y, 10};
                free.n_views = 4;
                delta.free_space.push_back(free);
            }
        }
        return delta;
    };

    ORB_SLAM3::BeliefMapMerger firstMerger(&map, config);
    const auto firstReport = firstMerger.Merge(makeDelta("depth_route_a"));
    Check(map.Size() == 9 && firstReport.coherent_raycast_missed == 1,
          "one depth contributor must retain the object while filling a missed ray hole");
    ORB_SLAM3::BeliefVoxel center;
    Check(map.GetVoxel({0, 0, 10}, center) && center.n_negative == 3 &&
              __builtin_popcount(center.free_space_contributor_mask) == 1,
          "coherent free-space evidence should be recorded as reliable and contributor-specific");

    const fs::path repo = root / "coherent_belief_repo";
    firstMerger.SaveAssignments(map);
    Check(map.Save(repo.string()), "v8 belief state should save");
    ORB_SLAM3::BeliefMap reloaded(0.1f);
    Check(reloaded.Load(repo.string()), "v8 belief state should reload");
    ORB_SLAM3::BeliefMapMerger secondMerger(&reloaded, config);
    secondMerger.LoadAssignments(reloaded);
    const auto secondReport = secondMerger.Merge(makeDelta("depth_route_b"));
    Check(reloaded.Size() == 0 && secondReport.commit.demoted.size() == 9,
          "two independent coherent depth-free observations should remove the complete object");

    ORB_SLAM3::BeliefMap protectedMap(0.1f);
    protectedMap.SeedVoxels(seeds);
    ORB_SLAM3::ObservationDelta protectedDelta = makeDelta("depth_route_a");
    ORB_SLAM3::ObservationDelta::Hit hit;
    hit.key = {0, 0, 10};
    hit.centroid = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    hit.source_mask = ORB_SLAM3::EvidenceSensorDepth;
    protectedDelta.hits.push_back(hit);
    ORB_SLAM3::BeliefMapMerger protectedMerger(&protectedMap, config);
    protectedMerger.Merge(protectedDelta);
    Check(protectedMap.GetVoxel({0, 0, 10}, center) && center.n_negative == 0,
          "a current occupied depth endpoint must protect nearby static voxels from coherent carving");
}

void TestNeighbourCarvingAndTombstoneRecovery(const fs::path& root) {
    const ORB_SLAM3::VoxelKey center{0, 0, 10};
    const ORB_SLAM3::VoxelKey neighbour{1, 0, 10};
    const ORB_SLAM3::VoxelKey staticKey{5, 0, 10};

    ORB_SLAM3::BeliefMap map(0.1f);
    std::vector<std::tuple<ORB_SLAM3::VoxelKey,
                           Eigen::Vector3f, cv::Mat>> seeds;
    seeds.emplace_back(center, Eigen::Vector3f(0.0f, 0.0f, 1.0f), cv::Mat());
    seeds.emplace_back(neighbour, Eigen::Vector3f(0.1f, 0.0f, 1.0f), cv::Mat());
    seeds.emplace_back(staticKey, Eigen::Vector3f(0.5f, 0.0f, 1.0f), cv::Mat());
    map.SeedVoxels(seeds, 2.2f, 32, 0xFFFFFFFFu, 100);

    ORB_SLAM3::BeliefMapMerger::Config config;
    config.enableViewBasedMisses = false;
    config.enableRayFreeSpace = true;
    config.enableProjectedDepthFreeSpace = false;
    config.enableCoherentFreeSpace = false;
    config.enableSoftDelete = true;
    config.enableTombstoneRecovery = true;
    config.minContributors = 1;
    config.minRayFreeViews = 1;
    config.maxRayFreeObservations = 2;
    config.L_RAY_FREE = -2.0f;
    config.L_CLAMP = 5.0f;
    config.minDemoteMisses = 2;
    config.minDemoteMissRatio = 0.0f;
    config.minDemoteFreeSpaceContributors = 1;
    config.enableNeighborhoodCarving = true;
    config.neighborhoodCarveRadiusVoxels = 1;
    config.neighborhoodCarveMinFreeViews = 1;
    config.neighborhoodCarveMinFreeNeighbors = 2;
    config.neighborhoodCarveEvidenceObservations = 2;
    config.neighborhoodCarveHitProtectionRadiusVoxels = 0;
    config.L_NEIGHBOR_CARVE = -2.0f;
    config.minTombstoneRestoreViews = 2;
    config.tombstoneRestoreBelief = 0.5f;

    ORB_SLAM3::ObservationDelta removal;
    removal.robot_id = "delete_route";
    removal.ts_us = 200;
    removal.voxel_size = 0.1f;
    const auto addFree = [&](const ORB_SLAM3::VoxelKey& key) {
        ORB_SLAM3::ObservationDelta::FreeSpace free;
        free.key = key;
        free.n_views = 2;
        free.source_mask = ORB_SLAM3::EvidenceSensorDepth;
        removal.free_space.push_back(free);
    };
    addFree(center);
    // These cells are free in the current depth scan but are not old map
    // voxels.  Together with the center they provide local support for the
    // one-voxel neighbourhood carve.
    addFree({1, 1, 10});
    addFree({1, -1, 10});

    ORB_SLAM3::BeliefMapMerger merger(&map, config);
    const auto removalReport = merger.Merge(removal);
    ORB_SLAM3::BeliefVoxel voxel;
    Check(removalReport.neighborhood_carve_candidates == 1 &&
              removalReport.neighborhood_carve_updates == 2 &&
              removalReport.neighborhood_carve_removed == 1,
          "neighbour carving should be bounded by local free-space evidence");
    Check(removalReport.commit.demoted.size() == 2 &&
              removalReport.commit.tombstones_retained == 2,
          "the seed and its supported neighbour should be retained as tombstones");
    Check(map.GetVoxel(center, voxel) && voxel.tombstoned && !voxel.committed &&
              map.GetVoxel(neighbour, voxel) && voxel.tombstoned && !voxel.committed,
          "soft deletion should hide both demoted voxels without discarding history");
    Check(map.GetVoxel(staticKey, voxel) && voxel.committed && !voxel.tombstoned,
          "a distant voxel without current free-space evidence must remain committed");

    const fs::path repo = root / "soft_delete_belief_repo";
    merger.SaveAssignments(map);
    Check(map.Save(repo.string()), "soft-delete belief state should save");
    ORB_SLAM3::BeliefMap reloaded(0.1f);
    Check(reloaded.Load(repo.string()), "soft-delete belief state should reload");
    Check(reloaded.GetVoxel(center, voxel) && voxel.tombstoned &&
              !voxel.committed && reloaded.GetVoxel(neighbour, voxel) &&
              voxel.tombstoned,
          "tombstone state should survive v8 serialization");

    const fs::path hiddenPcd = root / "without_tombstones.pcd";
    pcl::PointCloud<pcl::PointXYZ> cloud;
    Check(reloaded.ExportCommittedPCD(hiddenPcd.string()) &&
              pcl::io::loadPCDFile(hiddenPcd.string(), cloud) == 0 &&
              cloud.size() == 1,
          "committed export must exclude retained tombstones");

    ORB_SLAM3::ObservationDelta restoration;
    restoration.robot_id = "recovery_route";
    restoration.ts_us = 300;
    restoration.voxel_size = 0.1f;
    const auto addHit = [&](const ORB_SLAM3::VoxelKey& key,
                            const Eigen::Vector3f& point) {
        ORB_SLAM3::ObservationDelta::Hit hit;
        hit.key = key;
        hit.centroid = point;
        hit.n_views = 2;
        hit.source_mask = ORB_SLAM3::EvidenceSensorDepth;
        restoration.hits.push_back(hit);
    };
    addHit(center, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
    addHit(neighbour, Eigen::Vector3f(0.1f, 0.0f, 1.0f));

    ORB_SLAM3::BeliefMapMerger recovery(&reloaded, config);
    recovery.LoadAssignments(reloaded);
    const auto restorationReport = recovery.Merge(restoration);
    Check(restorationReport.tombstones_restored == 2 &&
              restorationReport.commit.restored.size() == 2,
          "supported occupied depth hits should restore both tombstones");
    Check(reloaded.GetVoxel(center, voxel) && voxel.committed &&
              !voxel.tombstoned && reloaded.GetVoxel(neighbour, voxel) &&
              voxel.committed && !voxel.tombstoned,
          "restored voxels should re-enter committed geometry");

    const fs::path restoredPcd = root / "with_restored_voxels.pcd";
    cloud.clear();
    Check(reloaded.ExportCommittedPCD(restoredPcd.string()) &&
              pcl::io::loadPCDFile(restoredPcd.string(), cloud) == 0 &&
              cloud.size() == 3,
          "committed export should contain the restored and static voxels");
}

void TestProjectedDepthUpdates() {
    const ORB_SLAM3::VoxelKey oldKey{0, 0, 10};
    const Eigen::Vector3f oldPoint(0.0f, 0.0f, 1.0f);
    const auto seed = [&](ORB_SLAM3::BeliefMap& map) {
        std::vector<std::tuple<ORB_SLAM3::VoxelKey,
                               Eigen::Vector3f, cv::Mat>> seeds;
        seeds.emplace_back(oldKey, oldPoint, cv::Mat());
        map.SeedVoxels(seeds);
    };
    const auto config = []() {
        ORB_SLAM3::BeliefMapMerger::Config value;
        value.enableViewBasedMisses = false;
        value.enableRayFreeSpace = false;
        value.enableCoherentFreeSpace = false;
        value.enableProjectedDepthFreeSpace = true;
        value.minProjectedFreeViews = 3;
        value.projectedFreeConsensusMargin = 2;
        value.maxProjectedFreeObservations = 4;
        value.projectedHitProtectionRadiusVoxels = 0;
        value.L_PROJECTED_FREE = -1.0f;
        value.minDemoteMisses = 4;
        value.minDemoteFreeSpaceContributors = 1;
        value.minContributors = 1;
        value.minCandidateClusterSize = 2;
        value.minCandidateWeight = 1.0f;
        return value;
    };
    const auto projectedFree = [&](int freeViews, int occupiedViews) {
        ORB_SLAM3::ObservationDelta delta;
        delta.robot_id = "depth_route";
        delta.voxel_size = 0.1f;
        ORB_SLAM3::ObservationDelta::FreeSpace free;
        free.key = oldKey;
        free.n_views = freeViews;
        free.projected_free_views = freeViews;
        free.projected_occupied_views = occupiedViews;
        free.source_mask = ORB_SLAM3::EvidenceProjectedDepth;
        delta.free_space.push_back(free);
        return delta;
    };

    ORB_SLAM3::BeliefMap removed(0.1f);
    seed(removed);
    ORB_SLAM3::BeliefMapMerger removalMerger(&removed, config());
    const auto removalReport = removalMerger.Merge(projectedFree(4, 0));
    Check(!removed.Has(oldKey) &&
              removalReport.projected_depth_missed == 1 &&
              removalReport.commit.demoted.size() == 1,
          "four consistent projected depth views should remove an old voxel in one route");

    ORB_SLAM3::BeliefMap conflicted(0.1f);
    seed(conflicted);
    ORB_SLAM3::BeliefMapMerger conflictMerger(&conflicted, config());
    const auto conflictReport = conflictMerger.Merge(projectedFree(3, 2));
    ORB_SLAM3::BeliefVoxel voxel;
    Check(conflicted.GetVoxel(oldKey, voxel) && voxel.n_negative == 0 &&
              conflictReport.projected_depth_conflicted == 1,
          "mixed free/occupied projected views must remain unknown");

    ORB_SLAM3::BeliefMap neighbourHit(0.1f);
    seed(neighbourHit);
    ORB_SLAM3::ObservationDelta neighbourDelta = projectedFree(4, 0);
    ORB_SLAM3::ObservationDelta::Hit neighbour;
    neighbour.key = {1, 0, 10};
    neighbour.centroid = Eigen::Vector3f(0.1f, 0.0f, 1.0f);
    neighbour.source_mask = ORB_SLAM3::EvidenceSensorDepth;
    neighbourDelta.hits.push_back(neighbour);
    ORB_SLAM3::BeliefMapMerger neighbourMerger(&neighbourHit, config());
    neighbourMerger.Merge(neighbourDelta);
    Check(!neighbourHit.Has(oldKey),
          "a neighbouring current surface must not shield a directly tested removed voxel");

    ORB_SLAM3::BeliefMap exactHit(0.1f);
    seed(exactHit);
    ORB_SLAM3::ObservationDelta exactDelta = projectedFree(4, 0);
    ORB_SLAM3::ObservationDelta::Hit exact;
    exact.key = oldKey;
    exact.centroid = oldPoint;
    exact.source_mask = ORB_SLAM3::EvidenceSensorDepth;
    exactDelta.hits.push_back(exact);
    ORB_SLAM3::BeliefMapMerger exactMerger(&exactHit, config());
    exactMerger.Merge(exactDelta);
    Check(exactHit.GetVoxel(oldKey, voxel) && voxel.n_negative == 0,
          "an exact occupied hit must veto projected deletion evidence");

    ORB_SLAM3::BeliefMap additions(0.1f);
    ORB_SLAM3::ObservationDelta additionDelta;
    additionDelta.robot_id = "new_surface_route";
    additionDelta.voxel_size = 0.1f;
    for (int x = 0; x < 2; ++x) {
        ORB_SLAM3::ObservationDelta::Hit hit;
        hit.key = {x, 0, 10};
        hit.centroid = Eigen::Vector3f(0.1f * x, 0.0f, 1.0f);
        hit.n_points = 1;
        hit.source_mask = ORB_SLAM3::EvidenceSensorDepth;
        additionDelta.hits.push_back(hit);
    }

    ORB_SLAM3::BeliefMap staleCandidates(0.1f);
    auto conservativeConfig = config();
    conservativeConfig.minCandidateWeight = 2.0f;
    ORB_SLAM3::BeliefMapMerger conservativeMerger(
        &staleCandidates, conservativeConfig);
    conservativeMerger.Merge(additionDelta);
    ORB_SLAM3::ObservationDelta emptyDelta;
    emptyDelta.robot_id = "another_route";
    emptyDelta.voxel_size = 0.1f;
    ORB_SLAM3::BeliefMapMerger staleMerger(&staleCandidates, config());
    const auto staleReport = staleMerger.Merge(emptyDelta);
    Check(staleReport.commit.promoted.empty() &&
              staleReport.commit.pending_not_current == 2,
          "relaxed thresholds must not release candidates absent from the current observation");

    ORB_SLAM3::BeliefMapMerger additionMerger(&additions, config());
    const auto additionReport = additionMerger.Merge(additionDelta);
    Check(additionReport.commit.promoted.size() == 2 &&
              additions.GetVoxel({0, 0, 10}, voxel) && voxel.committed &&
              additions.GetVoxel({1, 0, 10}, voxel) && voxel.committed,
          "a connected RGB-D surface should promote one-sample boundary voxels");

    // Pixel density from a single frame must not substitute for temporal
    // support. The first observation remains pending; a later route with two
    // distinct supporting keyframes can promote it.
    ORB_SLAM3::BeliefMap temporal(0.1f);
    auto temporalConfig = config();
    temporalConfig.minCandidateViews = 2;
    ORB_SLAM3::BeliefMapMerger temporalMerger(&temporal, temporalConfig);
    ORB_SLAM3::ObservationDelta oneView = additionDelta;
    for (auto& hit : oneView.hits) hit.n_views = 1;
    const auto firstTemporal = temporalMerger.Merge(oneView);
    Check(firstTemporal.commit.promoted.empty() &&
              firstTemporal.candidate_views_rejected == 2 &&
              temporal.GetVoxel({0, 0, 10}, voxel) && !voxel.committed,
          "single-keyframe candidates must remain pending");
    ORB_SLAM3::ObservationDelta twoViews = additionDelta;
    for (auto& hit : twoViews.hits) hit.n_views = 2;
    const auto secondTemporal = temporalMerger.Merge(twoViews);
    Check(secondTemporal.commit.promoted.size() == 2 &&
              temporal.GetVoxel({0, 0, 10}, voxel) && voxel.committed,
          "multi-keyframe support should promote accumulated candidates");
}

void TestMetricAlignmentDoesNotScale() {
    ORB_SLAM3::Map map;
    const std::vector<Eigen::Vector3f> source = {
        {0.2f, 0.2f, 0.2f},
        {1.2f, 0.2f, 0.2f},
        {0.2f, 1.2f, 0.2f},
        {0.2f, 0.2f, 1.2f}
    };

    ORB_SLAM3::BeliefMap belief(1.0f);
    std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>> seeds;
    for (const Eigen::Vector3f& point : source) {
        auto* mapPoint = new ORB_SLAM3::MapPoint(point, nullptr, &map);
        map.AddMapPoint(mapPoint);
        const Eigen::Vector3f scaledAnchor = 1.1f * point;
        seeds.emplace_back(
            ORB_SLAM3::MapUpdater::PointToVoxel(point, belief.VoxelSize()),
            scaledAnchor, cv::Mat());
    }
    belief.SeedVoxels(seeds);

    ORB_SLAM3::MapUpdater updater;
    updater.SetMetricAlignment(true);
    float rmse = 0.0f;
    int anchors = 0;
    const Eigen::Matrix4f transform = updater.RefineAlignmentWithConsensusVoxels(
        &map, belief, Eigen::Matrix4f::Identity(),
        1, 1, 1e-6f, 4, 1.0f, &rmse, &anchors);
    const float scale = std::cbrt(std::abs(
        transform.block<3, 3>(0, 0).determinant()));

    Check(anchors == 4, "metric alignment test should use all anchors");
    Check(std::abs(scale - 1.0f) < 1e-5f,
          "metric RGB-D alignment must not estimate scale");
}

void TestMapClearPublishesRevision() {
    ORB_SLAM3::Map map;
    const uint64_t coordinateRevision = map.GetCoordinateRevisionEpoch();
    const int changeIndex = map.GetMapChangeIndex();

    auto* mapPoint = new ORB_SLAM3::MapPoint(
        Eigen::Vector3f(0.2f, -0.1f, 1.0f), nullptr, &map);
    map.AddMapPoint(mapPoint);
    map.clear();

    Check(map.MapPointsInMap() == 0,
          "map clear should erase all map points");
    Check(map.GetCoordinateRevisionEpoch() == coordinateRevision + 1,
          "map clear should publish a new coordinate revision");
    Check(map.GetMapChangeIndex() == changeIndex + 1,
          "map clear should publish an ordinary map change");
    delete mapPoint;
}

void TestDenseIcpRefinement() {
    std::vector<Eigen::Vector3f> source;
    std::vector<Eigen::Vector3f> target;
    const Eigen::Vector3f translation(0.08f, -0.04f, 0.03f);
    for (int i = 0; i < 120; ++i) {
        const float x = 0.017f * static_cast<float>(i);
        const float y = 0.35f * std::sin(0.31f * static_cast<float>(i));
        const float z = 0.22f * std::cos(0.19f * static_cast<float>(i)) +
                        0.003f * static_cast<float>(i);
        const Eigen::Vector3f point(x, y, z);
        source.push_back(point);
        target.push_back(point + translation);
    }

    ORB_SLAM3::MapUpdater updater;
    updater.SetMetricAlignment(true);
    float fitness = 0.0f;
    float overlap = 0.0f;
    const Eigen::Matrix4f transform = updater.ICPRefinePoints(
        source, target, Eigen::Matrix4f::Identity(), 0.20f, 50,
        &fitness, &overlap);
    const float scale = std::cbrt(std::abs(
        transform.block<3, 3>(0, 0).determinant()));

    Check((transform.block<3, 1>(0, 3) - translation).norm() < 0.01f,
          "dense RGB-D ICP should recover metric translation");
    Check(std::abs(scale - 1.0f) < 1e-5f,
          "dense RGB-D ICP must remain rigid");
    Check(std::isfinite(fitness) && overlap > 0.95f,
          "dense RGB-D ICP should report strong overlap");
}

void TestDenseGlobalAlignmentInRepeatedAisles() {
    std::vector<Eigen::Vector3f> target;
    const std::array<float, 3> shelfHeights{{0.55f, 1.45f, 2.55f}};
    for (int row = -2; row <= 2; ++row) {
        const float y = 2.4f * static_cast<float>(row);
        const float xMin = -11.8f + 0.35f * static_cast<float>(row + 2);
        const float xMax = 11.6f - 0.45f * static_cast<float>(2 - row);
        for (float x = xMin; x <= xMax; x += 0.12f) {
            const float gapCenter = -7.0f + 3.1f * static_cast<float>(row + 2);
            const float gapHalfWidth = 0.25f + 0.08f * static_cast<float>(row + 2);
            if (std::abs(x - gapCenter) < gapHalfWidth) continue;
            for (float z : shelfHeights) {
                target.emplace_back(x, y - 0.08f, z);
                target.emplace_back(x, y + 0.08f, z);
            }
        }
        for (float x = xMin; x <= xMax; x += 0.30f) {
            target.emplace_back(x, y, 0.0f);
        }
        for (float offset = -0.75f; offset <= 0.75f; offset += 0.10f) {
            for (float z : shelfHeights) {
                target.emplace_back(xMin, y + offset, z);
                target.emplace_back(xMax, y + offset, z);
            }
        }
    }

    const std::vector<Eigen::Vector3f> source = target;
    Eigen::Matrix4f wrongInitial = Eigen::Matrix4f::Identity();
    wrongInitial.block<3, 3>(0, 0) = Eigen::AngleAxisf(
        -4.0f * static_cast<float>(M_PI) / 180.0f,
        Eigen::Vector3f::UnitZ()).toRotationMatrix();
    wrongInitial.block<3, 1>(0, 3) = Eigen::Vector3f(-4.2f, 2.6f, 0.65f);

    ORB_SLAM3::MapUpdater updater;
    updater.SetMetricAlignment(true);
    ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics diagnostics;
    const Eigen::Matrix4f recovered =
        updater.SearchGravityAlignedDenseCorrection(
            source, target, wrongInitial,
            0.20f, 6.0f, 1.0f, 6.0f, 0.5f, &diagnostics);
    const Eigen::AngleAxisf remainingRotation(
        recovered.block<3, 3>(0, 0));

    Check(diagnostics.valid && diagnostics.sourceCells > 100 &&
          diagnostics.targetCells > 100,
          "dense global alignment should build a valid multi-height search");
    Check(diagnostics.bestOverlap > diagnostics.initialOverlap + 0.10f,
          "dense global alignment should improve repeated-aisle overlap");
    Check(std::abs(diagnostics.correctionZ + 0.65f) < 0.05f,
          "dense global alignment should estimate the vertical offset");
    Check(recovered.block<3, 1>(0, 3).norm() < 0.45f &&
          std::abs(remainingRotation.angle()) <
              1.25f * static_cast<float>(M_PI) / 180.0f,
          "dense global alignment should recover the correct repeated aisle");
}

void TestRepeatedAisleCandidateGuards() {
    Eigen::Matrix4f sparseSeed = Eigen::Matrix4f::Identity();
    sparseSeed.block<3, 1>(0, 3) = Eigen::Vector3f(0.2f, -0.1f, 0.7f);
    Eigen::Matrix4f wrongOccupancy = sparseSeed;
    wrongOccupancy.block<3, 1>(0, 3) +=
        Eigen::Vector3f(-5.0f, 2.4f, -0.2f);
    ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics diagnostics;
    diagnostics.valid = true;
    diagnostics.initialOverlap = 0.37f;
    diagnostics.bestOverlap = 0.44f;
    diagnostics.correctionZ = -0.2f;

    const auto variants = ORB_SLAM3::MapUpdater::BuildDenseSeedVariants(
        sparseSeed, wrongOccupancy, diagnostics, 0.25f, 0.05f);
    Check(variants.size() == 2 &&
          !variants.front().occupancyCorrected &&
          variants.back().occupancyCorrected,
          "a high-overlap neighbouring aisle must not discard the sparse seed");
    Check((variants.front().transform.block<3, 1>(0, 3) -
           Eigen::Vector3f(0.2f, -0.1f, 0.5f)).norm() < 1e-5f,
          "the retained sparse variant should receive only vertical correction");

    ORB_SLAM3::RgbdDensePointVector sourcePath;
    ORB_SLAM3::RgbdPriorRoute reference;
    reference.route_id = "reference";
    for (int index = 0; index < 40; ++index) {
        const Eigen::Vector3f position(
            0.25f * static_cast<float>(index),
            0.05f * std::sin(0.3f * static_cast<float>(index)), 0.8f);
        sourcePath.push_back(position);
        ORB_SLAM3::RgbdPriorFrame frame;
        frame.camera_position = position;
        frame.points.push_back(position + Eigen::Vector3f(0.0f, 1.0f, 0.0f));
        frame.weights.push_back(1.0f);
        reference.frames.push_back(std::move(frame));
    }
    ORB_SLAM3::RgbdPriorRouteVector references;
    references.push_back(std::move(reference));
    const auto matching =
        ORB_SLAM3::RgbdPriorRouteFusion::EvaluateCameraPathOverlap(
            sourcePath, references, Eigen::Matrix4f::Identity(), 0.6f);
    Eigen::Matrix4f neighbouringAisle = Eigen::Matrix4f::Identity();
    neighbouringAisle(1, 3) = 3.0f;
    const auto wrong =
        ORB_SLAM3::RgbdPriorRouteFusion::EvaluateCameraPathOverlap(
            sourcePath, references, neighbouringAisle, 0.6f);
    Check(matching.valid && matching.symmetric_overlap > 0.95f &&
          wrong.valid && wrong.symmetric_overlap < 0.05f,
          "camera-path overlap should reject an adjacent parallel aisle");
}

void TestCameraPathGlobalCorrection() {
    std::vector<Eigen::Vector3f> source;
    for (int index = 0; index < 80; ++index) {
        const float x = 0.12f * static_cast<float>(index);
        const float y = 0.80f * std::sin(0.22f * static_cast<float>(index));
        source.emplace_back(x, y, 0.45f);
    }
    // Add a turn and a short return leg so the path has a discriminative
    // shape even when a parallel aisle is present in the target.
    for (int index = 0; index < 24; ++index) {
        source.emplace_back(
            9.5f - 0.10f * static_cast<float>(index),
            0.80f + 0.10f * static_cast<float>(index), 0.45f);
    }

    const float yaw = 31.0f * static_cast<float>(M_PI / 180.0);
    const Eigen::Matrix2f rotation =
        Eigen::Rotation2Df(yaw).toRotationMatrix();
    const Eigen::Vector2f translation(4.25f, -2.75f);
    std::vector<Eigen::Vector3f> target;
    target.reserve(source.size() + 80u);
    for (const Eigen::Vector3f& point : source) {
        const Eigen::Vector2f transformed =
            rotation * point.head<2>() + translation;
        target.emplace_back(transformed.x(), transformed.y(), 0.40f);
    }
    // A distractor with a similar dominant direction but a different turn.
    for (int index = 0; index < 80; ++index) {
        target.emplace_back(
            -4.0f + 0.12f * static_cast<float>(index), 3.5f, 0.40f);
    }

    ORB_SLAM3::MapUpdater updater;
    ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics diagnostics;
    const Eigen::Matrix4f recovered = updater.SearchCameraPathCorrection(
        source, target, Eigen::Matrix4f::Identity(), 0.25f, 12.0f,
        180.0f, 3.0f, 0.60f, 2.5f, &diagnostics);
    const float recoveredYaw = std::atan2(
        recovered(1, 0), recovered(0, 0)) * 180.0f /
        static_cast<float>(M_PI);

    Check(diagnostics.valid && diagnostics.bestOverlap > 0.55f,
          "camera-path search should produce a valid high-overlap candidate");
    Check((recovered.block<3, 1>(0, 3) -
           Eigen::Vector3f(translation.x(), translation.y(), 0.0f)).norm() <
              0.40f &&
          std::abs(recoveredYaw - 30.0f) < 4.0f,
          "camera-path search should recover the distinctive global pose");
}

void TestPlanarPoseRegularization() {
    ORB_SLAM3::RgbdPoseMatrixVector poses;
    for (int index = 0; index < 31; ++index) {
        const float alpha = static_cast<float>(index) / 30.0f;
        const float yaw = (-70.0f + 140.0f * alpha) *
                          static_cast<float>(M_PI / 180.0);
        const float tilt = (-2.0f + 4.0f * alpha) *
                           static_cast<float>(M_PI / 180.0);
        Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
        pose.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(tilt, Eigen::Vector3f::UnitX())
                .toRotationMatrix() *
            Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ())
                .toRotationMatrix() *
            Eigen::AngleAxisf(
                90.0f * static_cast<float>(M_PI / 180.0),
                Eigen::Vector3f::UnitX()).toRotationMatrix();
        pose.block<3, 1>(0, 3) = Eigen::Vector3f(
            0.25f * static_cast<float>(index),
            std::sin(0.2f * static_cast<float>(index)),
            -0.50f + alpha);
        poses.push_back(pose);
    }

    ORB_SLAM3::RgbdPlanarPoseConfig config;
    config.enabled = true;
    config.minimum_keyframes = 10;
    config.maximum_height_correction_m = 1.0f;
    config.maximum_tilt_correction_deg = 4.0f;
    ORB_SLAM3::RgbdPlanarPoseReport report;
    const auto corrections =
        ORB_SLAM3::RgbdDenseMapper::EstimatePlanarPoseCorrections(
            poses, config, &report);

    std::vector<float> heights;
    std::vector<Eigen::Vector3f> localGravity;
    for (size_t index = 0; index < poses.size(); ++index) {
        const Eigen::Matrix4f corrected = corrections[index] * poses[index];
        heights.push_back(corrected(2, 3));
        Eigen::Vector3f direction =
            corrected.block<3, 3>(0, 0).transpose() *
            Eigen::Vector3f::UnitZ();
        localGravity.push_back(direction.normalized());
    }
    Eigen::Vector3f meanGravity = Eigen::Vector3f::Zero();
    for (const Eigen::Vector3f& direction : localGravity) {
        meanGravity += direction;
    }
    meanGravity.normalize();
    float maximumGravityDisagreement = 0.0f;
    for (const Eigen::Vector3f& direction : localGravity) {
        maximumGravityDisagreement = std::max(
            maximumGravityDisagreement,
            std::acos(std::max(-1.0f, std::min(
                1.0f, direction.dot(meanGravity)))) * 57.2957795131f);
    }
    const auto heightRange = std::minmax_element(
        heights.begin(), heights.end());
    Check(report.applied && report.keyframes_corrected == 31,
          "planar pose prior should correct every drifting keyframe");
    Check(report.height_span_before_m > 0.85f &&
          report.height_span_after_m < 1e-4f &&
          *heightRange.second - *heightRange.first < 1e-4f,
          "planar pose prior should remove camera-height drift");
    Check(report.tilt_p90_before_deg > 1.0f &&
          report.tilt_p90_after_deg < 0.05f &&
          maximumGravityDisagreement < 0.05f,
          "planar pose prior should remove roll/pitch drift while yaw varies");
}

Eigen::Vector3f ApplyTransform(const Eigen::Matrix4f& transform,
                               const Eigen::Vector3f& point) {
    return (transform * Eigen::Vector4f(
        point.x(), point.y(), point.z(), 1.0f)).head<3>();
}

void TestLocalPoseRefinement() {
    ORB_SLAM3::LocalPosePointVector target;
    for (int first = -18; first <= 18; ++first) {
        for (int second = -12; second <= 12; ++second) {
            const float a = 0.08f * static_cast<float>(first);
            const float b = 0.08f * static_cast<float>(second);
            target.emplace_back(a, b, 0.0f);
            target.emplace_back(0.0f, a, b + 1.2f);
            target.emplace_back(a, -1.1f, b + 1.2f);
        }
    }

    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = Eigen::AngleAxisf(
        1.2f * static_cast<float>(M_PI) / 180.0f,
        Eigen::Vector3f(0.3f, 0.8f, 0.2f).normalized()).toRotationMatrix();
    expected.block<3, 1>(0, 3) = Eigen::Vector3f(0.07f, -0.045f, 0.035f);
    const Eigen::Matrix4f inverseExpected = expected.inverse();
    ORB_SLAM3::LocalPosePointVector source;
    source.reserve(target.size());
    for (const Eigen::Vector3f& point : target) {
        source.push_back(ApplyTransform(inverseExpected, point));
    }

    ORB_SLAM3::RgbdLocalPoseRefinementConfig config;
    config.minimum_matches = 100;
    config.maximum_correspondence_m = 0.25f;
    config.huber_m = 0.06f;
    config.minimum_inlier_ratio = 0.20f;
    config.maximum_correction_m = 0.20f;
    config.maximum_rotation_deg = 3.0f;
    config.minimum_improvement_m = 0.001f;
    config.accepted_residual_m = 0.04f;
    config.normal_neighbors = 12;
    config.minimum_normal_match_ratio = 0.40f;
    ORB_SLAM3::RgbdLocalPoseRefiner refiner(target, config);
    const auto window = refiner.RefineWindow(source, 10, 0, 20);
    Check(window.report.accepted,
          "point-to-plane local pose correction should be accepted");
    Check(window.report.median_after_m < 0.025f &&
          window.report.median_after_m < window.report.median_before_m,
          "local pose correction should reduce tilted-surface residual");
    const float scale = std::cbrt(std::abs(
        window.correction.block<3, 3>(0, 0).determinant()));
    Check(std::abs(scale - 1.0f) < 1e-5f,
          "local RGB-D pose correction must remain SE(3)");
    Check((ApplyTransform(window.correction, source.front()) -
           target.front()).norm() < 0.035f,
          "local pose correction should recover known surface geometry");

    ORB_SLAM3::RgbdLocalPoseWindow first = window;
    ORB_SLAM3::RgbdLocalPoseWindow second = window;
    first.center = 5;
    first.begin = 0;
    first.end = 12;
    first.correction = Eigen::Matrix4f::Identity();
    first.correction(1, 3) = 0.08f;
    first.report.accepted = true;
    first.report.median_before_m = 0.10f;
    first.report.median_after_m = 0.04f;
    first.report.correction_displacement_m = 0.08f;
    first.report.correction_rotation_deg = 0.0f;
    second.center = 15;
    second.begin = 8;
    second.end = 20;
    second.correction = Eigen::Matrix4f::Identity();
    second.correction(1, 3) = 0.14f;
    second.report.accepted = true;
    second.report.median_before_m = 0.11f;
    second.report.median_after_m = 0.045f;
    second.report.correction_displacement_m = 0.14f;
    second.report.correction_rotation_deg = 0.0f;
    ORB_SLAM3::RgbdLocalPoseWindowVector windows{first, second};
    ORB_SLAM3::LocalPosePointVector pivots(
        21, Eigen::Vector3f::Zero());
    std::vector<int> support;
    const auto blended = refiner.BlendCorrections(pivots, windows, &support);
    float maximumJump = 0.0f;
    for (size_t index = 1; index < blended.size(); ++index) {
        maximumJump = std::max(maximumJump,
            std::abs(blended[index](1, 3) - blended[index - 1](1, 3)));
    }
    Check(support[10] > 0 && maximumJump < 0.02f,
          "overlapping local-pose windows should blend smoothly");

    ORB_SLAM3::RgbdLocalPoseRefinementConfig strictConfig = config;
    strictConfig.route_min_improvement_m = 0.01f;
    strictConfig.route_min_improvement_ratio = 0.20f;
    strictConfig.route_min_accepted_window_ratio = 0.50f;
    strictConfig.route_max_displacement_p90_m = 0.05f;
    strictConfig.route_max_rotation_p90_deg = 0.5f;
    strictConfig.segment_max_displacement_m = 0.16f;
    strictConfig.segment_max_rotation_deg = 1.0f;
    strictConfig.segment_max_transition_m = 0.08f;
    strictConfig.segment_max_transition_deg = 0.5f;
    ORB_SLAM3::RgbdLocalPoseRefiner strictRefiner(target, strictConfig);
    std::vector<int> strictSupport = support;
    ORB_SLAM3::RgbdLocalPoseRouteReport routeReport;
    const auto guarded = strictRefiner.GuardRouteCorrections(
        pivots, windows, blended, &strictSupport, &routeReport);
    Check(!routeReport.route_accepted &&
          routeReport.segmented_fallback_accepted &&
          routeReport.segments_accepted == 1 &&
          !guarded[10].isApprox(Eigen::Matrix4f::Identity()) &&
          guarded.front().isApprox(Eigen::Matrix4f::Identity()) &&
          guarded.back().isApprox(Eigen::Matrix4f::Identity()),
          "segment guard should retain a safe contiguous correction");

    strictConfig.segmented_guard_enabled = false;
    ORB_SLAM3::RgbdLocalPoseRefiner allOrNothingRefiner(
        target, strictConfig);
    strictSupport = support;
    const auto rejected = allOrNothingRefiner.GuardRouteCorrections(
        pivots, windows, blended, &strictSupport, &routeReport);
    Check(!routeReport.route_accepted &&
          rejected[10].isApprox(Eigen::Matrix4f::Identity()) &&
          strictSupport[10] == 0,
          "route guard should reject excessive/non-improving corrections");

    ORB_SLAM3::RgbdLocalPoseWindowVector lowResidualWindows = windows;
    for (auto& lowResidualWindow : lowResidualWindows) {
        lowResidualWindow.report.median_before_m = 0.020f;
        lowResidualWindow.report.median_after_m = 0.0185f;
    }
    ORB_SLAM3::RgbdLocalPoseRefinementConfig adaptiveConfig = config;
    adaptiveConfig.route_min_improvement_m = 0.010f;
    adaptiveConfig.route_min_improvement_ratio = 0.05f;
    adaptiveConfig.route_min_accepted_window_ratio = 0.50f;
    adaptiveConfig.route_max_displacement_p90_m = 0.20f;
    adaptiveConfig.route_max_rotation_p90_deg = 1.0f;
    adaptiveConfig.segmented_guard_enabled = false;
    ORB_SLAM3::RgbdLocalPoseRefiner adaptiveRefiner(
        target, adaptiveConfig);
    std::vector<int> adaptiveSupport = support;
    const auto adaptiveGuarded = adaptiveRefiner.GuardRouteCorrections(
        pivots, lowResidualWindows, blended, &adaptiveSupport, &routeReport);
    Check(routeReport.route_accepted &&
          !adaptiveGuarded[10].isApprox(Eigen::Matrix4f::Identity()),
          "route guard should scale absolute gain for low-residual routes");
}

void TestFramePoseGraphRefinement() {
    ORB_SLAM3::LocalPosePointVector target;
    for (int xIndex = 0; xIndex <= 70; ++xIndex) {
        const float x = 0.10f * static_cast<float>(xIndex);
        for (int zIndex = 1; zIndex <= 20; ++zIndex) {
            const float z = 0.10f * static_cast<float>(zIndex);
            target.emplace_back(x, -1.5f, z);
            target.emplace_back(x, 1.5f, z);
        }
        for (int yIndex = -14; yIndex <= 14; ++yIndex) {
            target.emplace_back(
                x, 0.10f * static_cast<float>(yIndex), 0.0f);
        }
    }

    constexpr int frameCount = 12;
    std::vector<ORB_SLAM3::LocalPosePointVector> frames(frameCount);
    ORB_SLAM3::LocalPosePointVector pivots;
    std::vector<float> lateralErrors;
    pivots.reserve(frameCount);
    lateralErrors.reserve(frameCount);
    for (int frame = 0; frame < frameCount; ++frame) {
        const float centerX = 0.7f + 0.48f * static_cast<float>(frame);
        const float lateralError = 0.020f +
            0.006f * static_cast<float>(frame);
        pivots.emplace_back(centerX, lateralError, 1.0f);
        lateralErrors.push_back(lateralError);
        if (frame == 6) {
            for (int index = 0; index < 8; ++index) {
                frames[frame].emplace_back(
                    centerX, -1.5f + lateralError,
                    0.2f + 0.1f * static_cast<float>(index));
            }
            continue;
        }
        for (int xStep = -6; xStep <= 6; ++xStep) {
            const float x = centerX + 0.10f * static_cast<float>(xStep);
            for (int zIndex = 2; zIndex <= 18; ++zIndex) {
                const float z = 0.10f * static_cast<float>(zIndex);
                frames[frame].emplace_back(x, -1.5f + lateralError, z);
                frames[frame].emplace_back(x, 1.5f + lateralError, z);
            }
            for (int yIndex = -12; yIndex <= 12; ++yIndex) {
                frames[frame].emplace_back(
                    x, 0.10f * static_cast<float>(yIndex) + lateralError,
                    0.0f);
            }
        }
    }

    ORB_SLAM3::RgbdLocalPoseRefinementConfig config;
    config.minimum_matches = 20;
    config.maximum_correspondence_m = 0.18f;
    config.normal_neighbors = 10;
    config.maximum_normal_curvature = 0.08f;
    config.minimum_normal_match_ratio = 0.25f;
    config.minimum_point_to_plane_rank = 3;
    config.point_to_plane_min_eigen_ratio = 1e-5f;
    config.maximum_correction_m = 0.16f;
    config.maximum_rotation_deg = 1.5f;
    config.frame_pose_graph_enabled = true;
    config.frame_pose_graph_iterations = 6;
    config.frame_pose_graph_min_matches = 20;
    config.frame_pose_graph_max_correspondence_m = 0.16f;
    config.frame_pose_graph_huber_m = 0.04f;
    config.frame_pose_graph_trim_quantile = 0.85f;
    config.frame_pose_graph_identity_regularization = 0.03f;
    config.frame_pose_graph_odometry_regularization = 0.45f;
    config.frame_pose_graph_acceleration_regularization = 1.2f;
    config.frame_pose_graph_max_step_m = 0.03f;
    config.frame_pose_graph_max_step_deg = 0.25f;
    config.frame_pose_graph_min_supported_frame_ratio = 0.60f;
    config.frame_pose_graph_min_improvement_m = 0.0002f;
    config.frame_pose_graph_min_improvement_ratio = 0.01f;
    config.frame_pose_graph_max_displacement_p90_m = 0.14f;
    config.frame_pose_graph_max_rotation_p90_deg = 0.8f;
    config.frame_pose_graph_max_transition_p90_m = 0.025f;
    config.frame_pose_graph_max_transition_p90_deg = 0.20f;
    config.trajectory_max_interpolation_gap_frames = 3;

    ORB_SLAM3::RgbdLocalPoseRefiner refiner(target, config);
    ORB_SLAM3::LocalPoseMatrixVector initial(
        frameCount, Eigen::Matrix4f::Identity());
    const Eigen::Matrix3f oversizedInitialRotation = Eigen::AngleAxisf(
        1.1f * static_cast<float>(M_PI) / 180.0f,
        Eigen::Vector3f::UnitX()).toRotationMatrix();
    for (int frame = 0; frame < frameCount; ++frame) {
        initial[frame].block<3, 3>(0, 0) = oversizedInitialRotation;
        initial[frame].block<3, 1>(0, 3) = pivots[frame] -
            oversizedInitialRotation * pivots[frame];
    }
    std::vector<int> initialSupport(frameCount, 0);
    std::vector<int> support;
    ORB_SLAM3::RgbdFramePoseGraphReport report;
    const auto corrections = refiner.RefineFramePoseGraph(
        frames, pivots, initial, initialSupport, &support, &report);

    float meanBefore = 0.0f;
    float meanAfter = 0.0f;
    float maximumLongitudinalDrift = 0.0f;
    float maximumRotation = 0.0f;
    for (int frame = 0; frame < frameCount; ++frame) {
        const Eigen::Vector3f correctedPivot = ApplyTransform(
            corrections[frame], pivots[frame]);
        meanBefore += std::abs(lateralErrors[frame]);
        meanAfter += std::abs(correctedPivot.y());
        maximumLongitudinalDrift = std::max(
            maximumLongitudinalDrift,
            std::abs(correctedPivot.x() - pivots[frame].x()));
        maximumRotation = std::max(maximumRotation,
            Eigen::AngleAxisf(corrections[frame].block<3, 3>(0, 0))
                .angle() * 180.0f / static_cast<float>(M_PI));
    }
    meanBefore /= static_cast<float>(frameCount);
    meanAfter /= static_cast<float>(frameCount);
    Check(report.accepted && report.frames_anchored >= frameCount - 2,
          "frame pose graph should accept well-supported corridor anchors");
    Check(meanAfter < 0.45f * meanBefore,
          "frame pose graph should remove systematic lateral pose drift");
    Check(maximumLongitudinalDrift < 0.015f,
          "frame pose graph should preserve the unobservable aisle direction");
    Check(maximumRotation <=
              0.981f * config.frame_pose_graph_max_rotation_p90_deg,
          "frame pose graph iterates should stay inside its safety gate");
    Check(support.size() == frameCount && support[6] > 0 &&
          report.transition_p90_m < 0.025f,
          "relative-motion edges should bridge one unsupported depth frame");
}

void TestFramePoseGraphPairwiseGeometry() {
    ORB_SLAM3::LocalPosePointVector target;
    const auto appendPriorSection = [&](float beginX, float endX) {
        const int begin = static_cast<int>(std::lround(beginX * 10.0f));
        const int end = static_cast<int>(std::lround(endX * 10.0f));
        for (int xIndex = begin; xIndex <= end; ++xIndex) {
            const float x = 0.10f * static_cast<float>(xIndex);
            for (int zIndex = 1; zIndex <= 20; ++zIndex) {
                const float z = 0.10f * static_cast<float>(zIndex);
                target.emplace_back(x, -1.5f, z);
                target.emplace_back(x, 1.5f, z);
            }
            for (int yIndex = -14; yIndex <= 14; ++yIndex) {
                target.emplace_back(
                    x, 0.10f * static_cast<float>(yIndex), 0.0f);
            }
        }
    };
    appendPriorSection(0.0f, 1.4f);
    appendPriorSection(4.6f, 6.0f);

    constexpr int frameCount = 10;
    std::vector<ORB_SLAM3::LocalPosePointVector> frames(frameCount);
    ORB_SLAM3::LocalPosePointVector pivots;
    std::vector<float> lateralErrors;
    for (int frame = 0; frame < frameCount; ++frame) {
        const float centerX = 0.70f + 0.50f * static_cast<float>(frame);
        const float phase = static_cast<float>(M_PI) *
            static_cast<float>(frame) / static_cast<float>(frameCount - 1);
        const float lateralError = 0.03f + 0.09f * std::sin(phase);
        pivots.emplace_back(centerX, lateralError, 1.0f);
        lateralErrors.push_back(lateralError);
        for (int xStep = -6; xStep <= 6; ++xStep) {
            const float x = centerX + 0.10f * static_cast<float>(xStep);
            for (int zIndex = 2; zIndex <= 18; ++zIndex) {
                const float z = 0.10f * static_cast<float>(zIndex);
                frames[frame].emplace_back(
                    x, -1.5f + lateralError, z);
                frames[frame].emplace_back(
                    x, 1.5f + lateralError, z);
            }
            for (int yIndex = -12; yIndex <= 12; ++yIndex) {
                frames[frame].emplace_back(
                    x, 0.10f * static_cast<float>(yIndex) +
                        lateralError, 0.0f);
            }
        }
    }

    ORB_SLAM3::RgbdLocalPoseRefinementConfig config;
    config.minimum_matches = 20;
    config.maximum_correspondence_m = 0.16f;
    config.normal_neighbors = 10;
    config.maximum_normal_curvature = 0.08f;
    config.minimum_normal_match_ratio = 0.20f;
    config.minimum_point_to_plane_rank = 3;
    config.point_to_plane_min_eigen_ratio = 1e-5f;
    config.maximum_correction_m = 0.18f;
    config.maximum_rotation_deg = 1.0f;
    config.frame_pose_graph_enabled = true;
    config.frame_pose_graph_iterations = 8;
    config.frame_pose_graph_min_matches = 20;
    config.frame_pose_graph_max_correspondence_m = 0.16f;
    config.frame_pose_graph_huber_m = 0.04f;
    config.frame_pose_graph_trim_quantile = 0.85f;
    config.frame_pose_graph_identity_regularization = 0.08f;
    config.frame_pose_graph_odometry_regularization = 0.80f;
    config.frame_pose_graph_acceleration_regularization = 2.0f;
    config.frame_pose_graph_pairwise_enabled = true;
    config.frame_pose_graph_pairwise_regularization = 0.80f;
    config.frame_pose_graph_pairwise_min_matches = 20;
    config.frame_pose_graph_pairwise_max_correspondence_m = 0.16f;
    config.frame_pose_graph_pairwise_huber_m = 0.03f;
    config.frame_pose_graph_pairwise_trim_quantile = 0.80f;
    config.frame_pose_graph_pairwise_max_median_residual_m = 0.05f;
    config.frame_pose_graph_max_step_m = 0.04f;
    config.frame_pose_graph_max_step_deg = 0.25f;
    config.frame_pose_graph_min_supported_frame_ratio = 0.10f;
    config.frame_pose_graph_min_improvement_m = 0.0001f;
    config.frame_pose_graph_min_improvement_ratio = 0.005f;
    config.frame_pose_graph_max_displacement_p90_m = 0.17f;
    config.frame_pose_graph_max_rotation_p90_deg = 0.8f;
    config.frame_pose_graph_max_transition_p90_m = 0.05f;
    config.frame_pose_graph_max_transition_p90_deg = 0.30f;
    config.trajectory_max_interpolation_gap_frames = frameCount;

    ORB_SLAM3::LocalPoseMatrixVector initial(
        frameCount, Eigen::Matrix4f::Identity());
    std::vector<int> initialSupport(frameCount, 0);
    std::vector<int> pairSupport;
    ORB_SLAM3::RgbdFramePoseGraphReport pairReport;
    ORB_SLAM3::RgbdLocalPoseRefiner pairRefiner(target, config);
    const auto pairCorrections = pairRefiner.RefineFramePoseGraph(
        frames, pivots, initial, initialSupport,
        &pairSupport, &pairReport);

    ORB_SLAM3::RgbdLocalPoseRefinementConfig baselineConfig = config;
    baselineConfig.frame_pose_graph_pairwise_enabled = false;
    ORB_SLAM3::RgbdLocalPoseRefiner baselineRefiner(target, baselineConfig);
    std::vector<int> baselineSupport;
    ORB_SLAM3::RgbdFramePoseGraphReport baselineReport;
    const auto baselineCorrections = baselineRefiner.RefineFramePoseGraph(
        frames, pivots, initial, initialSupport,
        &baselineSupport, &baselineReport);

    float pairMiddleError = 0.0f;
    float baselineMiddleError = 0.0f;
    int middleFrames = 0;
    for (int frame = 2; frame <= frameCount - 3; ++frame) {
        pairMiddleError += std::abs(ApplyTransform(
            pairCorrections[frame], pivots[frame]).y());
        baselineMiddleError += std::abs(ApplyTransform(
            baselineCorrections[frame], pivots[frame]).y());
        ++middleFrames;
    }
    pairMiddleError /= static_cast<float>(middleFrames);
    baselineMiddleError /= static_cast<float>(middleFrames);
    Check(pairReport.accepted &&
              pairReport.pair_edges_supported >= frameCount - 2 &&
              pairReport.pair_matches > 200,
          "adjacent RGB-D geometry should create a supported frame chain");
    Check(pairMiddleError < 0.92f * baselineMiddleError,
          "pairwise geometry should correct drift through a prior-map gap");
    Check(pairReport.pair_median_after_m <
              pairReport.pair_median_before_m,
          "pairwise frame residual should decrease after graph refinement");
}

void TestFramePoseGraphLoopClosure() {
    ORB_SLAM3::LocalPosePointVector target;
    for (int xIndex = -6; xIndex <= 46; ++xIndex) {
        const float x = 0.10f * static_cast<float>(xIndex);
        for (int zIndex = 1; zIndex <= 20; ++zIndex) {
            const float z = 0.10f * static_cast<float>(zIndex);
            target.emplace_back(x, -1.2f, z);
            target.emplace_back(x, 1.2f, z);
        }
    }

    constexpr int frameCount = 12;
    std::vector<ORB_SLAM3::LocalPosePointVector> frames(frameCount);
    ORB_SLAM3::LocalPosePointVector pivots;
    std::vector<float> lateralErrors;
    for (int frame = 0; frame < frameCount; ++frame) {
        const int routeIndex = frame < 6 ? frame : 11 - frame;
        const float centerX = 0.8f * static_cast<float>(routeIndex);
        const float lateralError = frame < 6
            ? 0.03f
            : 0.13f + 0.01f * static_cast<float>(frame - 6);
        pivots.emplace_back(centerX, lateralError, 1.0f);
        lateralErrors.push_back(lateralError);
        for (int xStep = -6; xStep <= 6; ++xStep) {
            const float x = centerX + 0.10f * static_cast<float>(xStep);
            for (int zIndex = 1; zIndex <= 20; ++zIndex) {
                const float z = 0.10f * static_cast<float>(zIndex);
                frames[frame].emplace_back(
                    x, -1.2f + lateralError, z);
                frames[frame].emplace_back(
                    x, 1.2f + lateralError, z);
            }
        }
    }

    ORB_SLAM3::RgbdLocalPoseRefinementConfig config;
    config.minimum_matches = 30;
    config.maximum_correspondence_m = 0.08f;
    config.normal_neighbors = 10;
    config.maximum_normal_curvature = 0.08f;
    config.minimum_normal_match_ratio = 0.20f;
    config.minimum_point_to_plane_rank = 3;
    config.point_to_plane_min_eigen_ratio = 1e-5f;
    config.maximum_correction_m = 0.30f;
    config.maximum_rotation_deg = 2.5f;
    config.frame_pose_graph_iterations = 8;
    config.frame_pose_graph_min_matches = 30;
    config.frame_pose_graph_max_correspondence_m = 0.08f;
    config.frame_pose_graph_huber_m = 0.03f;
    config.frame_pose_graph_trim_quantile = 0.80f;
    config.frame_pose_graph_identity_regularization = 0.10f;
    config.frame_pose_graph_odometry_regularization = 0.80f;
    config.frame_pose_graph_acceleration_regularization = 2.0f;
    config.frame_pose_graph_pairwise_enabled = true;
    config.frame_pose_graph_pairwise_regularization = 0.80f;
    config.frame_pose_graph_pairwise_min_matches = 30;
    config.frame_pose_graph_pairwise_max_correspondence_m = 0.20f;
    config.frame_pose_graph_pairwise_huber_m = 0.04f;
    config.frame_pose_graph_pairwise_trim_quantile = 0.75f;
    config.frame_pose_graph_pairwise_max_median_residual_m = 0.07f;
    config.frame_pose_graph_loop_enabled = true;
    config.frame_pose_graph_loop_regularization = 3.0f;
    config.frame_pose_graph_loop_min_temporal_separation = 4;
    config.frame_pose_graph_loop_max_edges_per_frame = 1;
    config.frame_pose_graph_loop_search_radius_m = 0.30f;
    config.frame_pose_graph_loop_min_matches = 40;
    config.frame_pose_graph_loop_max_correspondence_m = 0.20f;
    config.frame_pose_graph_loop_huber_m = 0.035f;
    config.frame_pose_graph_loop_trim_quantile = 0.75f;
    config.frame_pose_graph_loop_max_median_residual_m = 0.16f;
    config.frame_pose_graph_loop_min_symmetric_overlap = 0.20f;
    config.frame_pose_graph_loop_min_supported_edge_ratio = 0.50f;
    config.frame_pose_graph_loop_supported_displacement_p90_m = 0.28f;
    config.frame_pose_graph_loop_supported_rotation_p90_deg = 2.0f;
    config.frame_pose_graph_max_step_m = 0.05f;
    config.frame_pose_graph_max_step_deg = 0.25f;
    config.frame_pose_graph_min_supported_frame_ratio = 0.20f;
    config.frame_pose_graph_min_improvement_m = 0.0001f;
    config.frame_pose_graph_min_improvement_ratio = 0.005f;
    config.frame_pose_graph_max_displacement_p90_m = 0.17f;
    config.frame_pose_graph_max_rotation_p90_deg = 0.8f;
    config.frame_pose_graph_max_transition_p90_m = 0.08f;
    config.frame_pose_graph_max_transition_p90_deg = 0.35f;
    config.trajectory_max_interpolation_gap_frames = frameCount;

    ORB_SLAM3::LocalPoseMatrixVector initial(
        frameCount, Eigen::Matrix4f::Identity());
    std::vector<int> initialSupport(frameCount, 0);
    std::vector<int> loopSupport;
    ORB_SLAM3::RgbdFramePoseGraphReport loopReport;
    ORB_SLAM3::RgbdLocalPoseRefiner loopRefiner(target, config);
    const auto loopCorrections = loopRefiner.RefineFramePoseGraph(
        frames, pivots, initial, initialSupport,
        &loopSupport, &loopReport);

    ORB_SLAM3::RgbdLocalPoseRefinementConfig baselineConfig = config;
    baselineConfig.frame_pose_graph_loop_enabled = false;
    ORB_SLAM3::RgbdLocalPoseRefiner baselineRefiner(
        target, baselineConfig);
    std::vector<int> baselineSupport;
    ORB_SLAM3::RgbdFramePoseGraphReport baselineReport;
    const auto baselineCorrections = baselineRefiner.RefineFramePoseGraph(
        frames, pivots, initial, initialSupport,
        &baselineSupport, &baselineReport);

    float loopReturnError = 0.0f;
    float baselineReturnError = 0.0f;
    for (int frame = 6; frame < frameCount; ++frame) {
        loopReturnError += std::abs(ApplyTransform(
            loopCorrections[frame], pivots[frame]).y());
        baselineReturnError += std::abs(ApplyTransform(
            baselineCorrections[frame], pivots[frame]).y());
    }
    loopReturnError /= 6.0f;
    baselineReturnError /= 6.0f;
    std::cout << "[loop regression] candidates="
              << loopReport.loop_edges_candidates
              << " supported=" << loopReport.loop_edges_supported
              << " matches=" << loopReport.loop_matches
              << " residual=" << loopReport.loop_median_before_m
              << " -> " << loopReport.loop_median_after_m
              << " anchor=" << loopReport.median_before_m
              << " -> " << loopReport.median_after_m
              << " relaxed=" << loopReport.loop_envelope_relaxed
              << " accepted=" << loopReport.accepted
              << " return_error=" << loopReturnError
              << " baseline=" << baselineReturnError << std::endl;
    Check(loopReport.accepted &&
              loopReport.loop_edges_supported >= 4 &&
              loopReport.loop_matches > 500 &&
              loopReport.loop_envelope_relaxed,
          "verified non-adjacent revisits should relax the graph envelope");
    Check(loopReturnError < 0.82f * baselineReturnError,
          "loop geometry should reduce drift on the unanchored return route");
    Check(loopReport.loop_median_after_m <
              loopReport.loop_median_before_m,
          "non-adjacent loop residual should decrease after refinement");
}

void TestFramePoseGraphSelfConsistencyOnly() {
    constexpr int routeLength = 7;
    constexpr int frameCount = 2 * routeLength;
    std::vector<ORB_SLAM3::LocalPosePointVector> frames(frameCount);
    ORB_SLAM3::LocalPosePointVector pivots;
    pivots.reserve(frameCount);
    for (int frame = 0; frame < frameCount; ++frame) {
        const int routeIndex = frame < routeLength
            ? frame
            : frameCount - 1 - frame;
        const float centerX = 0.65f * static_cast<float>(routeIndex);
        const float lateralError = frame < routeLength
            ? 0.01f * static_cast<float>(routeIndex)
            : 0.16f + 0.01f * static_cast<float>(frame - routeLength);
        pivots.emplace_back(centerX, lateralError, 1.0f);
        for (int xStep = -7; xStep <= 7; ++xStep) {
            const float x = centerX + 0.10f * static_cast<float>(xStep);
            for (int zIndex = 1; zIndex <= 18; ++zIndex) {
                const float z = 0.10f * static_cast<float>(zIndex);
                frames[frame].emplace_back(
                    x, -1.2f + lateralError, z);
                frames[frame].emplace_back(
                    x, 1.2f + lateralError, z);
            }
            for (int yIndex = -11; yIndex <= 11; ++yIndex) {
                frames[frame].emplace_back(
                    x, 0.10f * static_cast<float>(yIndex) +
                        lateralError, 0.0f);
            }
        }
    }

    ORB_SLAM3::RgbdLocalPoseRefinementConfig config;
    config.enabled = true;
    config.minimum_matches = 30;
    config.maximum_correspondence_m = 0.24f;
    config.normal_neighbors = 10;
    config.maximum_normal_curvature = 0.08f;
    config.minimum_normal_match_ratio = 0.20f;
    config.minimum_point_to_plane_rank = 3;
    config.point_to_plane_min_eigen_ratio = 1e-5f;
    config.maximum_correction_m = 0.30f;
    config.maximum_rotation_deg = 2.5f;
    config.frame_pose_graph_enabled = true;
    config.frame_pose_graph_iterations = 10;
    config.frame_pose_graph_identity_regularization = 0.08f;
    config.frame_pose_graph_odometry_regularization = 0.80f;
    config.frame_pose_graph_acceleration_regularization = 1.5f;
    config.frame_pose_graph_pairwise_enabled = true;
    config.frame_pose_graph_pairwise_regularization = 1.0f;
    config.frame_pose_graph_pairwise_min_matches = 30;
    config.frame_pose_graph_pairwise_max_correspondence_m = 0.22f;
    config.frame_pose_graph_pairwise_huber_m = 0.04f;
    config.frame_pose_graph_pairwise_trim_quantile = 0.80f;
    config.frame_pose_graph_pairwise_max_median_residual_m = 0.18f;
    config.frame_pose_graph_loop_enabled = true;
    config.frame_pose_graph_loop_regularization = 4.0f;
    config.frame_pose_graph_loop_min_temporal_separation = 5;
    config.frame_pose_graph_loop_max_edges_per_frame = 1;
    config.frame_pose_graph_loop_search_radius_m = 0.35f;
    config.frame_pose_graph_loop_min_matches = 40;
    config.frame_pose_graph_loop_max_correspondence_m = 0.25f;
    config.frame_pose_graph_loop_huber_m = 0.04f;
    config.frame_pose_graph_loop_trim_quantile = 0.80f;
    config.frame_pose_graph_loop_max_median_residual_m = 0.20f;
    config.frame_pose_graph_loop_min_symmetric_overlap = 0.25f;
    config.frame_pose_graph_loop_min_supported_edge_ratio = 0.50f;
    config.frame_pose_graph_loop_supported_displacement_p90_m = 0.28f;
    config.frame_pose_graph_loop_supported_rotation_p90_deg = 2.0f;
    config.frame_pose_graph_max_step_m = 0.05f;
    config.frame_pose_graph_max_step_deg = 0.25f;
    config.frame_pose_graph_min_supported_frame_ratio = 0.75f;
    config.frame_pose_graph_min_improvement_m = 0.0001f;
    config.frame_pose_graph_min_improvement_ratio = 0.005f;
    config.frame_pose_graph_max_displacement_p90_m = 0.28f;
    config.frame_pose_graph_max_rotation_p90_deg = 1.0f;
    config.frame_pose_graph_max_transition_p90_m = 0.08f;
    config.frame_pose_graph_max_transition_p90_deg = 0.35f;
    config.trajectory_max_interpolation_gap_frames = frameCount;

    const ORB_SLAM3::LocalPosePointVector emptyTarget;
    ORB_SLAM3::RgbdLocalPoseRefiner refiner(emptyTarget, config);
    ORB_SLAM3::LocalPoseMatrixVector initial(
        frameCount, Eigen::Matrix4f::Identity());
    std::vector<int> initialSupport(frameCount, 0);
    std::vector<int> support;
    ORB_SLAM3::RgbdFramePoseGraphReport report;
    const auto corrections = refiner.RefineFramePoseGraph(
        frames, pivots, initial, initialSupport, &support, &report);

    float closureBefore = 0.0f;
    float closureAfter = 0.0f;
    for (int routeIndex = 0; routeIndex < routeLength; ++routeIndex) {
        const int outbound = routeIndex;
        const int inbound = frameCount - 1 - routeIndex;
        closureBefore += std::abs(
            pivots[outbound].y() - pivots[inbound].y());
        closureAfter += std::abs(
            ApplyTransform(corrections[outbound], pivots[outbound]).y() -
            ApplyTransform(corrections[inbound], pivots[inbound]).y());
    }
    closureBefore /= static_cast<float>(routeLength);
    closureAfter /= static_cast<float>(routeLength);
    std::cout << "[self-consistency regression] relative_frames="
              << report.frames_relative_supported << "/"
              << report.frames_total
              << " pairs=" << report.pair_edges_supported << "/"
              << report.pair_edges_total
              << " loops=" << report.loop_edges_supported << "/"
              << report.loop_edges_candidates
              << " residual=" << report.median_before_m << " -> "
              << report.median_after_m
              << " closure=" << closureBefore << " -> " << closureAfter
              << " accepted=" << report.accepted << std::endl;
    Check(report.attempted && report.self_consistency_only &&
              report.frames_anchored == 0,
          "target-free frame graph should use relative geometry only");
    Check(report.accepted &&
              report.frames_relative_supported >= frameCount - 2,
          "target-free frame graph should accept a supported revisit chain");
    Check(report.loop_edges_supported >= 4 &&
              report.loop_median_after_m < report.loop_median_before_m,
          "target-free frame graph should reduce loop geometry residuals");
    Check(closureAfter < 0.70f * closureBefore,
          "target-free frame graph should reduce outbound-return drift");
}

void TestCorrectedRayGeometry() {
    Eigen::Matrix4f correction = Eigen::Matrix4f::Identity();
    correction.block<3, 3>(0, 0) = Eigen::AngleAxisf(
        1.0f * static_cast<float>(M_PI) / 180.0f,
        Eigen::Vector3f::UnitY()).toRotationMatrix();
    correction.block<3, 1>(0, 3) = Eigen::Vector3f(1.0f, 0.5f, 0.0f);
    const Eigen::Matrix4f corrected =
        ORB_SLAM3::RgbdDenseMapper::ApplyPoseCorrection(
            Eigen::Matrix4f::Identity(), correction);
    const Eigen::Vector3f origin = ApplyTransform(
        corrected, Eigen::Vector3f::Zero());
    const Eigen::Vector3f surface = ApplyTransform(
        corrected, Eigen::Vector3f(0.0f, 0.0f, 1.0f));
    const auto free = ORB_SLAM3::RgbdDenseMapper::TraceFreeVoxels(
        origin, surface, 0.1f, 0.1f);
    const ORB_SLAM3::VoxelKey occupied =
        ORB_SLAM3::MapUpdater::PointToVoxel(surface, 0.1f);
    Check((origin - correction.block<3, 1>(0, 3)).norm() < 1e-6f,
          "pose correction should move the free-space ray origin");
    Check(occupied.x >= 10 && !free.empty() && free.front().x >= 10,
          "pose correction should move occupied and free-space geometry together");
}

float RouteMeanY(const ORB_SLAM3::RgbdPriorRoute& route) {
    double sum = 0.0;
    size_t count = 0;
    for (const auto& frame : route.frames) {
        for (const Eigen::Vector3f& point : frame.points) {
            sum += point.y();
            ++count;
        }
    }
    return count > 0 ? static_cast<float>(sum / count) : 0.0f;
}

ORB_SLAM3::RgbdPriorRoute MakeSyntheticPriorRoute(
    const std::string& id, float yOffset) {
    ORB_SLAM3::RgbdPriorRoute route;
    route.route_id = id;
    for (int frameIndex = 0; frameIndex < 8; ++frameIndex) {
        ORB_SLAM3::RgbdPriorFrame frame;
        frame.camera_position = Eigen::Vector3f(
            0.18f * static_cast<float>(frameIndex), yOffset, -0.5f);
        for (int first = -8; first <= 8; ++first) {
            for (int second = -5; second <= 5; ++second) {
                const float x = 0.18f * static_cast<float>(frameIndex) +
                                0.035f * static_cast<float>(first);
                const float z = 0.05f * static_cast<float>(second) +
                    0.01f * std::sin(0.7f * static_cast<float>(first));
                const float y = yOffset +
                    0.025f * std::sin(0.4f * static_cast<float>(first)) +
                    0.012f * static_cast<float>(second);
                frame.points.emplace_back(x, y, z);
                frame.weights.push_back(
                    second == -5 ? 0.25f : 1.0f);
            }
        }
        route.frames.push_back(std::move(frame));
    }
    return route;
}

float PrincipalXyAngle(const ORB_SLAM3::RgbdPriorFrame& frame,
                       size_t pointCount) {
    const size_t count = std::min(pointCount, frame.points.size());
    Eigen::Vector2f centroid = Eigen::Vector2f::Zero();
    for (size_t index = 0; index < count; ++index) {
        centroid += frame.points[index].head<2>();
    }
    centroid /= static_cast<float>(std::max<size_t>(1, count));
    Eigen::Matrix2f covariance = Eigen::Matrix2f::Zero();
    for (size_t index = 0; index < count; ++index) {
        const Eigen::Vector2f centered =
            frame.points[index].head<2>() - centroid;
        covariance.noalias() += centered * centered.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> solver(covariance);
    const Eigen::Vector2f axis = solver.eigenvectors().col(1);
    return std::atan2(axis.y(), axis.x());
}

float ParallelAngleDifference(float left, float right) {
    return 0.5f * std::abs(std::atan2(
        std::sin(2.0f * (left - right)),
        std::cos(2.0f * (left - right))));
}

void TestManhattanYawRegularization() {
    ORB_SLAM3::RgbdPriorRoute route;
    route.route_id = "warehouse";
    constexpr int frameCount = 25;
    size_t firstPlanePoints = 0;
    for (int frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
        ORB_SLAM3::RgbdPriorFrame frame;
        frame.camera_position = Eigen::Vector3f(
            0.25f * static_cast<float>(frameIndex), 0.0f, 0.5f);
        const float alpha = static_cast<float>(frameIndex) /
                            static_cast<float>(frameCount - 1);
        const float drift = (-5.0f + 10.0f * alpha) *
                            static_cast<float>(M_PI / 180.0);
        const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
            drift, Eigen::Vector3f::UnitZ()).toRotationMatrix();

        for (int xIndex = -10; xIndex <= 10; ++xIndex) {
            for (int zIndex = 1; zIndex <= 10; ++zIndex) {
                const Eigen::Vector3f local(
                    0.10f * static_cast<float>(xIndex), -1.0f,
                    0.20f * static_cast<float>(zIndex));
                frame.points.push_back(
                    frame.camera_position + rotation * local);
                frame.weights.push_back(1.0f);
            }
        }
        firstPlanePoints = frame.points.size();
        for (int yIndex = -10; yIndex <= 10; ++yIndex) {
            for (int zIndex = 1; zIndex <= 10; ++zIndex) {
                const Eigen::Vector3f local(
                    1.0f, 0.10f * static_cast<float>(yIndex),
                    0.20f * static_cast<float>(zIndex));
                frame.points.push_back(
                    frame.camera_position + rotation * local);
                frame.weights.push_back(1.0f);
            }
        }
        route.frames.push_back(std::move(frame));
    }
    ORB_SLAM3::RgbdPriorRouteVector routes;
    routes.push_back(std::move(route));
    const std::vector<Eigen::Vector3f> camerasBefore = [&]() {
        std::vector<Eigen::Vector3f> output;
        for (const auto& frame : routes.front().frames) {
            output.push_back(frame.camera_position);
        }
        return output;
    }();
    const float angleBefore = ParallelAngleDifference(
        PrincipalXyAngle(routes.front().frames.front(), firstPlanePoints),
        PrincipalXyAngle(routes.front().frames.back(), firstPlanePoints));

    ORB_SLAM3::RgbdManhattanYawConfig config;
    config.enabled = true;
    config.minimum_frames = 10;
    config.minimum_normals_per_frame = 20;
    config.normal_neighbors = 10;
    config.maximum_points_per_frame = 1000;
    config.normal_voxel_m = 0.08f;
    config.temporal_radius_frames = 2;
    config.maximum_yaw_correction_deg = 8.0f;
    config.maximum_yaw_transition_deg = 1.0f;
    const ORB_SLAM3::RgbdManhattanYawReport report =
        ORB_SLAM3::RgbdPriorRouteFusion::RegularizeManhattanYaw(
            routes, config);
    const float angleAfter = ParallelAngleDifference(
        PrincipalXyAngle(routes.front().frames.front(), firstPlanePoints),
        PrincipalXyAngle(routes.front().frames.back(), firstPlanePoints));

    Check(report.applied && report.frames_with_evidence >= 20 &&
          report.frames_corrected >= 20,
          "Manhattan yaw regularizer should use vertical warehouse planes");
    Check(angleBefore > 8.0f * static_cast<float>(M_PI / 180.0) &&
          angleAfter < 1.5f * static_cast<float>(M_PI / 180.0),
          "Manhattan yaw regularizer should remove route-wise heading drift");
    Check(report.yaw_p90_after_deg < report.yaw_p90_before_deg,
          "Manhattan yaw report should show a smaller residual");
    for (size_t index = 0; index < camerasBefore.size(); ++index) {
        Check((routes.front().frames[index].camera_position -
               camerasBefore[index]).norm() < 1e-6f,
              "Manhattan yaw regularizer must preserve camera positions");
    }
}

void TestManhattanLateralRegularization() {
    ORB_SLAM3::RgbdPriorRoute route;
    route.route_id = "straight-aisle";
    constexpr int frameCount = 41;
    for (int frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
        ORB_SLAM3::RgbdPriorFrame frame;
        const float alpha = static_cast<float>(frameIndex) /
                            static_cast<float>(frameCount - 1);
        frame.camera_position = Eigen::Vector3f(
            0.25f * static_cast<float>(frameIndex),
            -0.30f + 0.60f * alpha, 0.50f);
        for (int xIndex = -10; xIndex <= 10; ++xIndex) {
            for (int zIndex = 1; zIndex <= 10; ++zIndex) {
                frame.points.push_back(
                    frame.camera_position + Eigen::Vector3f(
                        0.10f * static_cast<float>(xIndex), -1.0f,
                        0.20f * static_cast<float>(zIndex)));
                frame.weights.push_back(1.0f);
            }
        }
        route.frames.push_back(std::move(frame));
    }
    ORB_SLAM3::RgbdPriorRouteVector routes;
    routes.push_back(std::move(route));

    std::vector<float> xBefore;
    xBefore.reserve(routes.front().frames.size());
    Eigen::Vector3f centroidBefore = Eigen::Vector3f::Zero();
    std::vector<Eigen::Vector3f> firstOffsets;
    for (const auto& frame : routes.front().frames) {
        xBefore.push_back(frame.camera_position.x());
        centroidBefore += frame.camera_position;
        firstOffsets.push_back(
            frame.points.front() - frame.camera_position);
    }
    centroidBefore /= static_cast<float>(frameCount);
    const auto pathAngle = [](const ORB_SLAM3::RgbdPriorRoute& value) {
        const Eigen::Vector2f delta =
            value.frames.back().camera_position.head<2>() -
            value.frames.front().camera_position.head<2>();
        return std::abs(std::atan2(delta.y(), delta.x()));
    };
    const float angleBefore = pathAngle(routes.front());

    ORB_SLAM3::RgbdManhattanYawConfig evidence;
    evidence.minimum_frames = 10;
    evidence.minimum_normals_per_frame = 20;
    evidence.normal_neighbors = 10;
    evidence.maximum_points_per_frame = 1000;
    evidence.normal_voxel_m = 0.08f;
    evidence.minimum_frame_strength = 0.10f;
    ORB_SLAM3::RgbdManhattanLateralConfig config;
    config.enabled = true;
    config.minimum_frames = 12;
    config.minimum_segment_length_m = 2.0f;
    config.tangent_radius_frames = 3;
    config.maximum_heading_residual_deg = 20.0f;
    config.endpoint_taper_frames = 3;
    config.maximum_lateral_correction_m = 0.40f;
    config.maximum_lateral_transition_m = 0.08f;
    config.correction_fraction = 0.80f;
    const ORB_SLAM3::RgbdManhattanLateralReport report =
        ORB_SLAM3::RgbdPriorRouteFusion::
            RegularizeManhattanLateralDrift(routes, evidence, config);
    const float angleAfter = pathAngle(routes.front());

    Check(report.applied && report.segments_corrected == 1 &&
          report.segments_surface_supported == 1 &&
          report.frames_corrected >= 35 &&
          report.maximum_lateral_correction_m <=
              config.maximum_lateral_correction_m + 1e-6f,
          "Manhattan lateral regularizer should detect a long aisle segment");
    Check(angleAfter < 0.35f * angleBefore &&
          report.lateral_p90_after_m < 0.40f *
              report.lateral_p90_before_m &&
          report.surface_p90_after_m < 0.40f *
              report.surface_p90_before_m,
          "Manhattan lateral regularizer should reduce straight-path drift");

    Eigen::Vector3f centroidAfter = Eigen::Vector3f::Zero();
    for (size_t index = 0; index < routes.front().frames.size(); ++index) {
        const auto& frame = routes.front().frames[index];
        centroidAfter += frame.camera_position;
        Check(std::abs(frame.camera_position.x() - xBefore[index]) < 1e-6f,
              "lateral regularization must preserve along-track position");
        Check((frame.points.front() - frame.camera_position -
               firstOffsets[index]).norm() < 1e-6f,
              "lateral regularization must preserve camera-local geometry");
    }
    centroidAfter /= static_cast<float>(frameCount);
    Check((centroidAfter - centroidBefore).norm() < 1e-5f &&
          report.maximum_route_gauge_shift_m < 1e-5f,
          "lateral regularization must preserve the route coordinate gauge");
}

void TestManhattanLateralSurfaceGuard() {
    ORB_SLAM3::RgbdPriorRoute route;
    route.route_id = "straight-surface-curved-camera";
    constexpr int frameCount = 41;
    std::vector<Eigen::Vector3f> camerasBefore;
    for (int frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
        ORB_SLAM3::RgbdPriorFrame frame;
        const float alpha = static_cast<float>(frameIndex) /
                            static_cast<float>(frameCount - 1);
        frame.camera_position = Eigen::Vector3f(
            0.25f * static_cast<float>(frameIndex),
            -0.30f + 0.60f * alpha, 0.50f);
        camerasBefore.push_back(frame.camera_position);
        for (int xIndex = -10; xIndex <= 10; ++xIndex) {
            for (int zIndex = 1; zIndex <= 10; ++zIndex) {
                frame.points.push_back(Eigen::Vector3f(
                    frame.camera_position.x() +
                        0.10f * static_cast<float>(xIndex),
                    -1.0f,
                    0.20f * static_cast<float>(zIndex)));
                frame.weights.push_back(1.0f);
            }
        }
        route.frames.push_back(std::move(frame));
    }
    ORB_SLAM3::RgbdPriorRouteVector routes;
    routes.push_back(std::move(route));

    ORB_SLAM3::RgbdManhattanYawConfig evidence;
    evidence.minimum_frames = 10;
    evidence.minimum_normals_per_frame = 20;
    evidence.normal_neighbors = 10;
    evidence.maximum_points_per_frame = 1000;
    evidence.normal_voxel_m = 0.08f;
    evidence.minimum_frame_strength = 0.10f;
    ORB_SLAM3::RgbdManhattanLateralConfig config;
    config.enabled = true;
    config.minimum_frames = 12;
    config.minimum_segment_length_m = 2.0f;
    config.tangent_radius_frames = 3;
    config.maximum_heading_residual_deg = 20.0f;
    config.endpoint_taper_frames = 3;
    config.maximum_lateral_correction_m = 0.40f;
    config.maximum_lateral_transition_m = 0.08f;
    config.correction_fraction = 0.80f;
    config.minimum_surface_frames = 8;
    config.minimum_surface_residual_m = 0.04f;

    const ORB_SLAM3::RgbdManhattanLateralReport report =
        ORB_SLAM3::RgbdPriorRouteFusion::
            RegularizeManhattanLateralDrift(routes, evidence, config);
    Check(!report.applied && report.segments_surface_supported == 1 &&
          report.segments_corrected == 0 && report.segments_rejected == 1,
          "lateral surface guard should reject a path-only correction");
    for (size_t index = 0; index < camerasBefore.size(); ++index) {
        Check((routes.front().frames[index].camera_position -
               camerasBefore[index]).norm() < 1e-6f,
              "rejected lateral correction must leave the route unchanged");
    }
}

void TestManhattanLinearSurfaceTiltPass() {
    const auto makeRoute = [](const std::string& id, bool tilted) {
        ORB_SLAM3::RgbdPriorRoute route;
        route.route_id = id;
        constexpr int frameCount = 61;
        for (int frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
            ORB_SLAM3::RgbdPriorFrame frame;
            const float x = 0.20f * static_cast<float>(frameIndex);
            const float slope = tilted ? 0.05f : 0.0f;
            const float localIrregularity = tilted ? 0.0f
                : 0.18f * std::sin(0.65f * static_cast<float>(frameIndex));
            frame.camera_position = Eigen::Vector3f(
                x, slope * x + localIrregularity, 0.50f);
            for (int xIndex = -10; xIndex <= 10; ++xIndex) {
                for (int zIndex = 1; zIndex <= 10; ++zIndex) {
                    frame.points.push_back(Eigen::Vector3f(
                        x + 0.10f * static_cast<float>(xIndex),
                        -1.0f + slope * x + localIrregularity,
                        0.20f * static_cast<float>(zIndex)));
                    frame.weights.push_back(1.0f);
                }
            }
            route.frames.push_back(std::move(frame));
        }
        return route;
    };

    ORB_SLAM3::RgbdManhattanYawConfig evidence;
    evidence.minimum_frames = 10;
    evidence.minimum_normals_per_frame = 20;
    evidence.normal_neighbors = 10;
    evidence.maximum_points_per_frame = 1000;
    evidence.normal_voxel_m = 0.08f;
    evidence.minimum_frame_strength = 0.10f;
    ORB_SLAM3::RgbdManhattanLateralConfig config;
    config.enabled = true;
    config.linear_surface_tilt_only = true;
    config.minimum_frames = 12;
    config.minimum_segment_length_m = 2.0f;
    config.tangent_radius_frames = 3;
    config.maximum_heading_residual_deg = 20.0f;
    config.endpoint_taper_frames = 3;
    config.maximum_surface_tilt_correction_m = 0.80f;
    config.surface_tilt_correction_fraction = 1.0f;
    config.maximum_lateral_transition_m = 0.08f;
    config.minimum_surface_frames = 8;
    config.minimum_surface_tilt_deg = 0.75f;
    config.minimum_surface_tilt_improvement_deg = 0.10f;

    ORB_SLAM3::RgbdPriorRouteVector tiltedRoutes;
    tiltedRoutes.push_back(makeRoute("tilted-rack", true));
    const auto pathAngle = [](const ORB_SLAM3::RgbdPriorRoute& route) {
        const Eigen::Vector2f delta =
            route.frames.back().camera_position.head<2>() -
            route.frames.front().camera_position.head<2>();
        return std::abs(std::atan2(delta.y(), delta.x()));
    };
    const float beforeAngle = pathAngle(tiltedRoutes.front());
    const ORB_SLAM3::RgbdManhattanLateralReport tiltedReport =
        ORB_SLAM3::RgbdPriorRouteFusion::RegularizeManhattanLateralDrift(
            tiltedRoutes, evidence, config);
    const float afterAngle = pathAngle(tiltedRoutes.front());
    Check(tiltedReport.applied && tiltedReport.segments_corrected == 1 &&
          tiltedReport.surface_tilt_p90_before_deg > 2.0f &&
          tiltedReport.surface_tilt_p90_after_deg < 0.75f &&
          afterAngle < 0.35f * beforeAngle,
          "linear surface-tilt pass should remove global rack inclination");

    ORB_SLAM3::RgbdPriorRouteVector irregularRoutes;
    irregularRoutes.push_back(makeRoute("irregular-straight-rack", false));
    std::vector<Eigen::Vector3f> camerasBefore;
    for (const auto& frame : irregularRoutes.front().frames) {
        camerasBefore.push_back(frame.camera_position);
    }
    const ORB_SLAM3::RgbdManhattanLateralReport irregularReport =
        ORB_SLAM3::RgbdPriorRouteFusion::RegularizeManhattanLateralDrift(
            irregularRoutes, evidence, config);
    Check(!irregularReport.applied &&
          irregularReport.segments_corrected == 0 &&
          irregularReport.segments_rejected >= 1,
          "linear surface-tilt pass should ignore non-linear shelf clutter");
    for (size_t index = 0; index < camerasBefore.size(); ++index) {
        Check((irregularRoutes.front().frames[index].camera_position -
               camerasBefore[index]).norm() < 1e-6f,
              "rejected surface-tilt pass must preserve camera positions");
    }
}

void TestManhattanLateralPerSurfaceTiltGuard() {
    ORB_SLAM3::RgbdPriorRoute route;
    route.route_id = "opposing-rack-slopes";
    constexpr int frameCount = 61;
    for (int frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
        ORB_SLAM3::RgbdPriorFrame frame;
        const float x = 0.20f * static_cast<float>(frameIndex);
        frame.camera_position = Eigen::Vector3f(x, 0.025f * x, 0.50f);
        for (int xIndex = -10; xIndex <= 10; ++xIndex) {
            for (int zIndex = 1; zIndex <= 10; ++zIndex) {
                const float pointX = x +
                    0.10f * static_cast<float>(xIndex);
                const float pointZ =
                    0.20f * static_cast<float>(zIndex);
                frame.points.emplace_back(pointX, -1.0f, pointZ);
                frame.weights.push_back(1.0f);
                frame.points.emplace_back(
                    pointX, 1.0f + 0.05f * x, pointZ);
                frame.weights.push_back(1.0f);
            }
        }
        route.frames.push_back(std::move(frame));
    }
    ORB_SLAM3::RgbdPriorRouteVector routes;
    routes.push_back(std::move(route));
    const ORB_SLAM3::RgbdPriorRouteVector routesBefore = routes;

    ORB_SLAM3::RgbdManhattanYawConfig evidence;
    evidence.minimum_frames = 10;
    evidence.minimum_normals_per_frame = 20;
    evidence.normal_neighbors = 10;
    evidence.maximum_points_per_frame = 1000;
    evidence.normal_voxel_m = 0.08f;
    evidence.minimum_frame_strength = 0.10f;
    ORB_SLAM3::RgbdManhattanLateralConfig config;
    config.enabled = true;
    config.minimum_frames = 12;
    config.minimum_segment_length_m = 2.0f;
    config.tangent_radius_frames = 3;
    config.maximum_heading_residual_deg = 20.0f;
    config.endpoint_taper_frames = 0;
    config.maximum_lateral_correction_m = 0.40f;
    config.maximum_lateral_transition_m = 0.08f;
    config.correction_fraction = 1.0f;
    config.minimum_surface_frames = 8;
    config.minimum_surface_residual_m = 0.04f;
    config.maximum_surface_tilt_increase_deg = 0.25f;

    const ORB_SLAM3::RgbdManhattanLateralReport report =
        ORB_SLAM3::RgbdPriorRouteFusion::RegularizeManhattanLateralDrift(
            routes, evidence, config);
    Check(!report.applied && report.segments_corrected == 0 &&
          report.segments_tilt_guarded >= 1,
          "per-surface tilt guard should reject an aggregate-only gain");
    Check(!report.segment_reports.empty() &&
          report.segment_reports.front().decision == "surface-tilt-guard" &&
          report.segment_reports.front().maximum_surface_tilt_increase_deg >
              config.maximum_surface_tilt_increase_deg,
          "tilt-guard rejection should expose the degraded rack face");
    Check(routes.size() == routesBefore.size() &&
          routes.front().frames.size() == routesBefore.front().frames.size(),
          "rejected tilt correction must preserve the route structure");
    for (size_t frameIndex = 0;
         frameIndex < routes.front().frames.size(); ++frameIndex) {
        const auto& after = routes.front().frames[frameIndex];
        const auto& before = routesBefore.front().frames[frameIndex];
        Check((after.camera_position - before.camera_position).norm() < 1e-6f,
              "tilt-guard rejection must preserve camera positions");
        Check(after.points.size() == before.points.size(),
              "tilt-guard rejection must preserve dense observations");
        for (size_t pointIndex = 0; pointIndex < after.points.size();
             ++pointIndex) {
            Check((after.points[pointIndex] - before.points[pointIndex]).norm() <
                      1e-6f,
                  "tilt-guard rejection must preserve dense point geometry");
        }
    }
}

void TestPriorRouteFusion(const fs::path& root) {
    ORB_SLAM3::RgbdPriorRouteVector routes;
    routes.push_back(MakeSyntheticPriorRoute("cw", -0.08f));
    routes.push_back(MakeSyntheticPriorRoute("ccw", 0.08f));
    const float firstBefore = RouteMeanY(routes[0]);
    const float secondBefore = RouteMeanY(routes[1]);

    ORB_SLAM3::RgbdLocalPoseRefinementConfig local;
    local.window_keyframes = 4;
    local.window_step = 2;
    local.minimum_matches = 30;
    local.maximum_iterations = 20;
    local.maximum_correspondence_m = 0.30f;
    local.huber_m = 0.08f;
    local.minimum_inlier_ratio = 0.20f;
    local.maximum_correction_m = 0.25f;
    local.maximum_rotation_deg = 3.0f;
    local.minimum_improvement_m = 0.001f;
    local.accepted_residual_m = 0.10f;
    local.use_point_to_plane = false;
    local.route_min_improvement_m = 0.001f;
    local.route_min_improvement_ratio = 0.01f;
    local.route_min_accepted_window_ratio = 0.40f;
    local.route_max_displacement_p90_m = 0.22f;
    local.route_max_rotation_p90_deg = 2.0f;
    local.segment_min_windows = 1;
    local.segment_min_improvement_m = 0.001f;
    local.segment_min_improvement_ratio = 0.01f;
    local.segment_max_displacement_m = 0.22f;
    local.segment_max_rotation_deg = 2.0f;

    ORB_SLAM3::RgbdPriorFusionConfig fusion;
    fusion.optimization_iterations = 1;
    fusion.correction_fraction = 0.5f;
    fusion.optimization_voxel_m = 0.04f;
    fusion.max_points_per_frame = 2000;
    fusion.max_points_per_window = 6000;
    fusion.max_target_points = 20000;
    const auto report = ORB_SLAM3::RgbdPriorRouteFusion::Optimize(
        routes, local, fusion);
    const float firstAfter = RouteMeanY(routes[0]);
    const float secondAfter = RouteMeanY(routes[1]);

    Check(report.route_updates_accepted == 2 &&
          report.frames_corrected > 0,
          "joint prior optimizer should accept both reciprocal routes");
    Check(std::abs(secondAfter - firstAfter) <
          0.75f * std::abs(secondBefore - firstBefore),
          "joint prior optimizer should reduce cross-route surface separation");
    Check(firstAfter > firstBefore + 0.01f &&
          secondAfter < secondBefore - 0.01f,
          "joint prior optimizer should move both routes instead of freezing one");

    const auto seeds = ORB_SLAM3::RgbdPriorRouteFusion::BuildSeedVoxels(
        routes, 0.05f);
    Check(!seeds.empty(), "joint prior observations should rebuild occupied voxels");

    const fs::path archive = root / "routes.bin";
    Check(ORB_SLAM3::RgbdPriorRouteFusion::Save(
              archive.string(), routes),
          "prior route archive should save atomically");
    ORB_SLAM3::RgbdPriorRouteVector loaded;
    Check(ORB_SLAM3::RgbdPriorRouteFusion::Load(
              archive.string(), loaded),
          "prior route archive should reload");
    Check(loaded.size() == 2 && loaded[0].route_id == "cw" &&
          loaded[0].frames.size() == routes[0].frames.size() &&
          loaded[0].frames[0].points.size() ==
              routes[0].frames[0].points.size() &&
          std::abs(loaded[0].frames[0].weights[0] - 0.25f) < 1e-6f,
          "prior route archive should preserve frames, points, and weights");

    ORB_SLAM3::BeliefMap map(0.05f);
    map.SetMeta("keep", "yes");
    map.SeedVoxels(seeds);
    map.ClearVoxels();
    Check(map.Size() == 0 && map.GetMeta("keep") == "yes",
          "prior rebuild reset should clear voxels but retain metadata");
}

} // namespace

int main() {
    const fs::path root = fs::temp_directory_path() /
        fs::unique_path("dynamicmap-rgbd-test-%%%%-%%%%");
    fs::create_directories(root);
    TestFrameInput(root);
    TestInertialTimeline(root);
    TestGeometryAndBelief(root);
    TestCoherentFreeSpaceDeletion(root);
    TestNeighbourCarvingAndTombstoneRecovery(root);
    TestProjectedDepthUpdates();
    TestMetricAlignmentDoesNotScale();
    TestMapClearPublishesRevision();
    TestDenseIcpRefinement();
    TestDenseGlobalAlignmentInRepeatedAisles();
    TestRepeatedAisleCandidateGuards();
    TestCameraPathGlobalCorrection();
    TestPlanarPoseRegularization();
    TestLocalPoseRefinement();
    TestFramePoseGraphRefinement();
    TestFramePoseGraphPairwiseGeometry();
    TestFramePoseGraphLoopClosure();
    TestFramePoseGraphSelfConsistencyOnly();
    TestCorrectedRayGeometry();
    TestManhattanYawRegularization();
    TestManhattanLateralRegularization();
    TestManhattanLateralSurfaceGuard();
    TestManhattanLinearSurfaceTiltPass();
    TestManhattanLateralPerSurfaceTiltGuard();
    TestPriorRouteFusion(root);
    fs::remove_all(root);
    if (failures != 0) {
        std::cerr << failures << " RGB-D pipeline test(s) failed" << std::endl;
        return 1;
    }
    std::cout << "RGB-D pipeline tests passed" << std::endl;
    return 0;
}
