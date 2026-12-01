#include "RetroactiveSubmap.h"
#include "VisualKeyframeIndex.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <tuple>

namespace {

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "[retroactive-submap-test] " << message << "\n";
    return condition;
}

cv::Mat Descriptor(int value) {
    cv::Mat descriptor(1, 32, CV_8U);
    for (int i = 0; i < descriptor.cols; ++i) {
        descriptor.at<unsigned char>(0, i) =
            static_cast<unsigned char>((value * 31 + i * 17) & 0xff);
    }
    return descriptor;
}

cv::Mat PnPDescriptor(int value) {
    cv::Mat descriptor(1, 32, CV_8U);
    cv::RNG rng(static_cast<uint64_t>(value) * 7919u + 0x5eedu);
    rng.fill(descriptor, cv::RNG::UNIFORM, 0, 256);
    return descriptor;
}

}  // namespace

int InspectArchive(int argc, char** argv) {
    ORB_SLAM3::ExplorationSubmap archive;
    std::string error;
    if (!ORB_SLAM3::ExplorationSubmap::Load(argv[1], &archive, &error)) {
        std::cerr << "[retroactive-submap-test] archive load failed: "
                  << error << "\n";
        return 2;
    }
    if (argc >= 3 && std::string(argv[2]) == "dump") {
        const auto& frames = archive.Frames();
        auto center = [](const ORB_SLAM3::ExplorationSubmapFrame& frame)
                -> Eigen::Vector3f {
            if (!frame.pose_valid || !frame.camera_from_local.matrix().allFinite()) {
                return Eigen::Vector3f::Constant(
                    std::numeric_limits<float>::quiet_NaN());
            }
            return -frame.camera_from_local.rotationMatrix().transpose() *
                   frame.camera_from_local.translation();
        };
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const bool boundary = i == 0 ||
                frames[i].map_id != frames[i - 1].map_id ||
                frames[i].coordinate_revision != frames[i - 1].coordinate_revision ||
                frames[i].visual_recovery_epoch != frames[i - 1].visual_recovery_epoch ||
                frames[i].bridge_generation != frames[i - 1].bridge_generation ||
                frames[i].pose_jump_reset;
            if (!boundary) continue;
            const Eigen::Vector3f c = center(frames[i]);
            std::cout << "boundary slot=" << i << " frame=" << frames[i].frame_index
                      << " key=" << frames[i].map_id << "/"
                      << frames[i].coordinate_revision << "/"
                      << frames[i].visual_recovery_epoch << "/"
                      << frames[i].bridge_generation
                      << " pose_jump_reset="
                      << (frames[i].pose_jump_reset ? 1 : 0)
                      << " pose=" << (frames[i].pose_valid ? 1 : 0)
                      << " cx=" << c.x() << " cy=" << c.y() << " cz=" << c.z()
                      << " metric=" << (frames[i].metric_ready ? 1 : 0) << "\n";
        }
        return 0;
    }
    ORB_SLAM3::VisualFeatureMap reference;
    ORB_SLAM3::VisualCameraModel camera;
    ORB_SLAM3::VisualKeyframeIndex referenceKeyframeIndex;
    const ORB_SLAM3::VisualKeyframeIndex* referenceKeyframeIndexPointer = nullptr;
    const ORB_SLAM3::VisualFeatureMap* referencePointer = nullptr;
    if (argc >= 3) {
        if (!ORB_SLAM3::VisualFeatureMap::Load(
                argv[2], &reference, &camera, &error)) {
            std::cerr << "[retroactive-submap-test] reference map load failed: "
                      << error << "\n";
            return 2;
        }
        referencePointer = &reference;
    }
    if (argc >= 5 && std::string(argv[4]) == "keyframes") {
        if (argc < 6 || !ORB_SLAM3::VisualKeyframeIndex::Load(
                argv[5], &referenceKeyframeIndex, &error)) {
            std::cerr << "[retroactive-submap-test] keyframe index load failed: "
                      << error << "\n";
            return 2;
        }
        referenceKeyframeIndexPointer = &referenceKeyframeIndex;
    }
    std::size_t archiveAnchors = 0, archiveStable = 0, archivePose = 0,
                archiveMetric = 0, archiveObs = 0, archiveObsMetric = 0;
    std::map<uint64_t, std::size_t> archiveMaps;
    for (const auto& frame : archive.Frames()) {
        archiveAnchors += frame.has_anchor ? 1u : 0u;
        archiveStable += frame.bridge_stable ? 1u : 0u;
        archivePose += frame.pose_valid ? 1u : 0u;
        archiveMetric += frame.metric_ready ? 1u : 0u;
        archiveObs += frame.observations.size();
        if (frame.metric_ready) archiveObsMetric += frame.observations.size();
        ++archiveMaps[frame.map_id];
    }
    std::cout << "archive_frames=" << archive.Frames().size()
              << " archive_pose_valid=" << archivePose
              << " archive_has_anchor=" << archiveAnchors
              << " archive_bridge_stable=" << archiveStable
              << " archive_metric_ready=" << archiveMetric
              << " archive_observations=" << archiveObs
              << " archive_metric_observations=" << archiveObsMetric
              << " archive_maps=" << archiveMaps.size() << "\n";
    if (argc >= 5 && std::string(argv[4]) == "dump") {
        const auto& frames = archive.Frames();
        auto center = [](const ORB_SLAM3::ExplorationSubmapFrame& frame)
                -> Eigen::Vector3f {
            if (!frame.pose_valid || !frame.camera_from_local.matrix().allFinite()) {
                return Eigen::Vector3f::Constant(
                    std::numeric_limits<float>::quiet_NaN());
            }
            return -frame.camera_from_local.rotationMatrix().transpose() *
                   frame.camera_from_local.translation();
        };
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const bool boundary = i == 0 ||
                frames[i].map_id != frames[i - 1].map_id ||
                frames[i].coordinate_revision != frames[i - 1].coordinate_revision ||
                frames[i].visual_recovery_epoch != frames[i - 1].visual_recovery_epoch ||
                frames[i].bridge_generation != frames[i - 1].bridge_generation;
            if (!boundary) continue;
            const Eigen::Vector3f c = center(frames[i]);
            std::cout << "boundary slot=" << i << " frame=" << frames[i].frame_index
                      << " key=" << frames[i].map_id << "/"
                      << frames[i].coordinate_revision << "/"
                      << frames[i].visual_recovery_epoch << "/"
                      << frames[i].bridge_generation
                      << " pose=" << (frames[i].pose_valid ? 1 : 0)
                      << " cx=" << c.x() << " cy=" << c.y() << " cz=" << c.z()
                      << " metric=" << (frames[i].metric_ready ? 1 : 0) << "\n";
        }
        return 0;
    }
    ORB_SLAM3::RetroactiveSubmapConfig config;
    if (argc >= 5 && std::string(argv[4]) != "keyframes") {
        config.global_pose_graph_initial_weight =
            static_cast<float>(std::atof(argv[4]));
    }
    if (argc >= 6 && std::string(argv[5]) == "relaxed") {
        config.historical_relocalization.maximum_residual_m = 2.0f;
        config.historical_relocalization.maximum_rmse_m = 2.0f;
        config.historical_relocalization.minimum_inlier_ratio = 0.20f;
        config.historical_relocalization.minimum_spatial_span_m = 0.05f;
        config.historical_relocalization.minimum_triangle_area_m2 = 1e-5f;
        config.historical_relocalization.minimum_matches = 4;
        config.maximum_residual_m = 2.0f;
        config.maximum_anchor_rmse_m = 2.0f;
        config.maximum_final_rmse_m = 2.0f;
        config.minimum_inlier_ratio = 0.20f;
        config.minimum_spatial_span_m = 0.05f;
        config.minimum_triangle_area_m2 = 1e-5f;
    }
    if (argc >= 7 && std::string(argv[6]) == "loose_pnp") {
        config.historical_relocalization.pnp_minimum_inliers = 10;
        config.historical_relocalization.pnp_minimum_inlier_ratio = 0.25f;
    }
    // Offline sensitivity probe only. Production registration keeps temporal
    // bridging disabled by default; this opt-in measures whether the strict
    // metric/local-step gates can safely recover earlier reset segments.
    if (argc >= 7 && std::string(argv[6]) == "temporal_bridge") {
        config.temporal_bridge_enabled = true;
    }
    if (argc >= 7 && std::string(argv[6]) == "temporal_bridge_2") {
        config.temporal_bridge_enabled = true;
        config.temporal_bridge_max_hops = 2;
    }
    if (argc >= 7 && std::string(argv[6]) == "temporal_bridge_4") {
        config.temporal_bridge_enabled = true;
        config.temporal_bridge_max_hops = 4;
    }
    // Bound historical relocalization when replaying a large saved archive
    // for a focused frame-range diagnostic. This is intentionally exposed
    // only by the test executable; production callers retain their own
    // configuration and defaults.
    if (argc >= 7) {
        const std::string option(argv[6]);
        const std::string prefix("history_limit=");
        if (option.compare(0, prefix.size(), prefix) == 0) {
            const unsigned long limit = std::strtoul(
                option.c_str() + prefix.size(), nullptr, 10);
            if (limit > 0) {
                config.historical_relocalization.maximum_candidates =
                    static_cast<std::size_t>(limit);
            }
        }
    }
    // Offline sensitivity probe only: determine whether the frame-motion
    // graph is being held back by its per-frame correction gate. This option
    // is confined to the test executable and never changes runtime defaults.
    if (argc >= 8 && std::string(argv[7]) == "frame_motion_recovery") {
        config.frame_motion_max_translation_correction_m = 5.0f;
        config.frame_motion_max_rotation_correction_deg = 45.0f;
        config.frame_motion_relative_weight = 1.0f;
        config.frame_motion_absolute_weight = 0.05f;
        config.frame_motion_anchor_weight = 8.0f;
        config.frame_motion_initial_weight = 0.005f;
    }
    ORB_SLAM3::RetroactiveSubmapResult result;
    if (!ORB_SLAM3::RetroactiveSubmapRegistration::Register(
            archive, config, &result, referencePointer, &error,
            referencePointer ? &camera : nullptr,
            referenceKeyframeIndexPointer)) {
        std::cerr << "[retroactive-submap-test] registration failed: "
                  << error << "\n";
        return 2;
    }
    const auto& report = result.report;
    std::cout << "segments=" << report.segments
              << " anchored=" << report.anchored_segments
              << " propagated=" << report.propagated_segments
              << " resolved_frames=" << report.resolved_frames
              << " unresolved_frames=" << report.unresolved_frames
              << " graph_applied=" << (report.global_pose_graph_applied ? 1 : 0)
              << " graph_nodes=" << report.global_pose_graph_nodes
              << " graph_edges=" << report.global_pose_graph_edges
              << " graph_anchors=" << report.global_pose_graph_anchors
              << " graph_rmse_before=" << report.global_pose_graph_rmse_before
              << " graph_rmse_after=" << report.global_pose_graph_rmse_after
              << " graph_anchor_rmse_before="
              << report.global_pose_graph_anchor_rmse_before
              << " graph_anchor_rmse_after="
              << report.global_pose_graph_anchor_rmse_after
              << " frame_motion_applied="
              << (report.frame_motion_refinement_applied ? 1 : 0)
              << " frame_motion_nodes="
              << report.frame_motion_refinement_nodes
              << " frame_motion_edges="
              << report.frame_motion_refinement_edges
              << " frame_motion_anchors="
              << report.frame_motion_refinement_anchors
              << " frame_motion_rmse_before="
              << report.frame_motion_rmse_before
              << " frame_motion_rmse_after="
              << report.frame_motion_rmse_after
              << " frame_motion_windows="
              << report.frame_motion_refinement_windows
              << " frame_motion_windows_applied="
              << report.frame_motion_refinement_windows_applied
              << " frame_motion_windows_rejected="
              << report.frame_motion_refinement_windows_rejected
              << " frame_motion_supported_nodes="
              << report.frame_motion_refinement_supported_nodes << "\n";
    std::cout << "historical_frames=" << report.historical_frames_considered
              << " historical_candidates=" << report.historical_candidates
              << " historical_accepted=" << report.historical_accepted
              << " historical_rejected=" << report.historical_rejected
              << " historical_anchored_segments="
              << report.historical_anchored_segments << "\n";
    std::map<std::string, std::size_t> historicalReasons;
    for (const auto& candidate : result.historical_candidates) {
        ++historicalReasons[candidate.reason];
    }
    for (const auto& entry : historicalReasons) {
        std::cout << "historical_reason=" << entry.first
                  << " count=" << entry.second << "\n";
    }
    std::size_t maxSource = 0, maxMatches = 0, maxInliers = 0;
    float maxRatio = 0.0f, maxSpan = 0.0f, minRmse = 1e9f;
    int maxSourceFrame = -1, maxMatchFrame = -1, maxInlierFrame = -1;
    for (const auto& candidate : result.historical_candidates) {
        if (candidate.accepted) {
            std::cout << "historical_accepted_frame=" << candidate.frame_index
                      << " slot=" << candidate.frame_slot
                      << " matches=" << candidate.descriptor_matches
                      << " inliers=" << candidate.inliers
                      << " ratio=" << candidate.inlier_ratio
                      << " rmse=" << candidate.rmse_m
                      << " span=" << candidate.spatial_span_m
                      << " scale=" << candidate.map_from_local.scale
                      << " tx=" << candidate.map_from_local.translation.x()
                      << " ty=" << candidate.map_from_local.translation.y()
                      << " tz=" << candidate.map_from_local.translation.z()
                      << "\n";
        }
        if (candidate.source_features > maxSource) {
            maxSource = candidate.source_features;
            maxSourceFrame = candidate.frame_index;
        }
        if (candidate.descriptor_matches > maxMatches) {
            maxMatches = candidate.descriptor_matches;
            maxMatchFrame = candidate.frame_index;
        }
        if (candidate.inliers > maxInliers) {
            maxInliers = candidate.inliers;
            maxInlierFrame = candidate.frame_index;
        }
        maxRatio = std::max(maxRatio, candidate.inlier_ratio);
        maxSpan = std::max(maxSpan, candidate.spatial_span_m);
        if (candidate.rmse_m > 0.0f) minRmse = std::min(minRmse, candidate.rmse_m);
    }
    std::cout << "historical_max_source=" << maxSource
              << " frame=" << maxSourceFrame
              << " historical_max_matches=" << maxMatches
              << " frame=" << maxMatchFrame
              << " historical_max_inliers=" << maxInliers
              << " frame=" << maxInlierFrame
              << " historical_max_ratio=" << maxRatio
              << " historical_max_span=" << maxSpan
              << " historical_min_rmse=" << minRmse << "\n";
    for (const auto& transform : result.transforms) {
        std::cout << "segment=" << transform.segment.segment_id
                  << " range=" << transform.segment.first_frame_index << "-"
                  << transform.segment.last_frame_index
                  << " status=" << static_cast<int>(transform.status)
                  << " reason=" << transform.reason
                  << " scale=" << transform.map_from_segment.scale
                  << " anchors=" << transform.anchor_matches
                  << " edge_matches=" << transform.edge_matches
                  << " inliers=" << transform.inliers
                  << " ratio=" << transform.inlier_ratio
                  << " rmse=" << transform.rmse_m
                  << " span=" << transform.spatial_span_m
                  << " cycle_error=" << transform.cycle_error_m << "\n";
    }
    if (argc >= 4) {
        std::ofstream output(argv[3]);
        if (!output.is_open()) {
            std::cerr << "[retroactive-submap-test] cannot open output: "
                      << argv[3] << "\n";
            return 2;
        }
        output << "frame_index,frame_slot,segment_id,resolved,tx,ty,tz,qx,qy,qz,qw,reason\n";
        output.precision(12);
        for (const auto& pose : result.poses) {
            const Eigen::Vector3f center = pose.resolved
                ? pose.camera_from_map.inverse().translation()
                : Eigen::Vector3f::Zero();
            const Eigen::Quaternionf rotation = pose.resolved
                ? Eigen::Quaternionf(pose.camera_from_map.rotationMatrix())
                : Eigen::Quaternionf::Identity();
            output << pose.frame_index << "," << pose.frame_slot << ","
                   << pose.segment_id << "," << (pose.resolved ? 1 : 0)
                   << "," << center.x() << "," << center.y() << ","
                   << center.z() << "," << rotation.x() << ","
                   << rotation.y() << "," << rotation.z() << ","
                   << rotation.w() << "," << pose.reason << "\n";
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2) return InspectArchive(argc, argv);
    ORB_SLAM3::ExplorationSubmap archive;
    const Eigen::Vector3f shift(2.0f, -1.0f, 0.5f);
    std::string error;

    ORB_SLAM3::ExplorationSubmapFrame anchored;
    anchored.frame_index = 10;
    anchored.timestamp = 1.0;
    anchored.map_id = 1;
    anchored.coordinate_revision = 1;
    anchored.bridge_generation = 1;
    anchored.pose_valid = true;
    anchored.metric_ready = true;
    anchored.bridge_stable = true;
    anchored.has_anchor = true;
    anchored.anchor_inliers = 20;
    anchored.camera_from_local = Sophus::SE3f();
    anchored.map_from_local = Sophus::SE3f();
    for (int i = 0; i < 8; ++i) {
        ORB_SLAM3::ExplorationSubmapFeature feature;
        feature.track_id = static_cast<uint64_t>(i + 1);
        feature.descriptor = Descriptor(i + 1);
        feature.has_local_position = true;
        feature.local_position = Eigen::Vector3f(
            static_cast<float>(i % 4), static_cast<float>(i / 4),
            1.0f + 0.25f * static_cast<float>(i));
        anchored.features.push_back(feature);
    }
    bool ok = archive.AddFrame(std::move(anchored));

    ORB_SLAM3::ExplorationSubmapFrame unanchored;
    unanchored.frame_index = 11;
    unanchored.timestamp = 1.1;
    unanchored.map_id = 1;
    unanchored.coordinate_revision = 1;
    unanchored.bridge_generation = 2;
    unanchored.pose_valid = true;
    unanchored.metric_ready = true;
    unanchored.camera_from_local = Sophus::SE3f();
    unanchored.map_from_local = Sophus::SE3f();
    for (int i = 0; i < 8; ++i) {
        ORB_SLAM3::ExplorationSubmapFeature feature;
        feature.track_id = static_cast<uint64_t>(i + 1);
        feature.descriptor = Descriptor(i + 1);
        feature.has_local_position = true;
        feature.local_position = Eigen::Vector3f(
            static_cast<float>(i % 4), static_cast<float>(i / 4),
            1.0f + 0.25f * static_cast<float>(i)) - shift;
        unanchored.features.push_back(feature);
    }
    ok = archive.AddFrame(std::move(unanchored)) && ok;

    ORB_SLAM3::RetroactiveSubmapConfig config;
    config.minimum_shared_features = 6;
    config.minimum_anchor_features = 6;
    config.ransac_iterations = 64;
    ORB_SLAM3::RetroactiveSubmapResult result;
    ok = ORB_SLAM3::RetroactiveSubmapRegistration::Register(
             archive, config, &result, nullptr) && ok;
    ok = Check(ok, "registration failed") && ok;
    ok = Check(result.report.segments == 2, "unexpected segment count") && ok;
    ok = Check(result.report.accepted_edges >= 1, "shared edge was not accepted") && ok;
    ok = Check(result.report.anchored_segments == 1, "anchor count mismatch") && ok;
    ok = Check(result.report.propagated_segments == 1, "segment was not propagated") && ok;
    ok = Check(result.report.resolved_frames == 2, "both frames were not resolved") && ok;
    if (result.transforms.size() == 2) {
        ok = Check(std::abs(result.transforms[1].map_from_segment.translation.x() - shift.x()) < 0.05f,
                   "propagated translation x is incorrect") && ok;
        ok = Check(std::abs(result.transforms[1].map_from_segment.translation.y() - shift.y()) < 0.05f,
                   "propagated translation y is incorrect") && ok;
    }

    // A segment loop can close geometrically on the wrong repeated-scene
    // placement. Keep the direct anchor, but reject propagated placements
    // when an independent path contradicts the first graph path.
    ORB_SLAM3::ExplorationSubmap contradictoryCycleArchive;
    const auto MakeCycleFrame = [](int frameIndex, uint64_t generation,
                                   bool stableAnchor) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 20.0 + 0.1 * frameIndex;
        frame.map_id = 60;
        frame.coordinate_revision = 1;
        frame.bridge_generation = generation;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.bridge_stable = stableAnchor;
        frame.has_anchor = stableAnchor;
        frame.anchor_inliers = stableAnchor ? 20 : 0;
        frame.camera_from_local = Sophus::SE3f();
        frame.map_from_local = Sophus::SE3f();
        return frame;
    };
    const auto AddCycleFeatureSet = [](ORB_SLAM3::ExplorationSubmapFrame* frame,
                                       uint64_t firstTrack,
                                       const Eigen::Vector3f& offset) {
        for (int i = 0; i < 8; ++i) {
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = firstTrack + static_cast<uint64_t>(i);
            feature.descriptor = Descriptor(static_cast<int>(firstTrack) + i);
            feature.has_local_position = true;
            feature.local_position = Eigen::Vector3f(
                static_cast<float>(i % 4), static_cast<float>(i / 4),
                1.0f + 0.25f * static_cast<float>(i)) + offset;
            frame->features.push_back(std::move(feature));
        }
    };
    const Eigen::Vector3f cycleAB(1.0f, 0.0f, 0.0f);
    const Eigen::Vector3f cycleBC(1.0f, 0.0f, 0.0f);
    const Eigen::Vector3f cycleCA(1.0f, 0.0f, 0.0f);
    auto cycleA = MakeCycleFrame(20, 1, true);
    auto cycleB = MakeCycleFrame(21, 2, false);
    auto cycleC = MakeCycleFrame(22, 3, false);
    AddCycleFeatureSet(&cycleA, 1000, Eigen::Vector3f::Zero());
    AddCycleFeatureSet(&cycleB, 1000, -cycleAB);
    AddCycleFeatureSet(&cycleB, 2000, Eigen::Vector3f::Zero());
    AddCycleFeatureSet(&cycleC, 2000, -cycleBC);
    AddCycleFeatureSet(&cycleC, 3000, Eigen::Vector3f::Zero());
    AddCycleFeatureSet(&cycleA, 3000, -cycleCA);
    ok = Check(contradictoryCycleArchive.AddFrame(std::move(cycleA), &error),
               "contradictory cycle anchor setup failed") && ok;
    ok = Check(contradictoryCycleArchive.AddFrame(std::move(cycleB), &error),
               "contradictory cycle middle setup failed") && ok;
    ok = Check(contradictoryCycleArchive.AddFrame(std::move(cycleC), &error),
               "contradictory cycle target setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapConfig contradictoryCycleConfig;
    contradictoryCycleConfig.historical_relocalization_enabled = false;
    contradictoryCycleConfig.minimum_shared_features = 6;
    contradictoryCycleConfig.ransac_iterations = 64;
    ORB_SLAM3::RetroactiveSubmapResult contradictoryCycleResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   contradictoryCycleArchive, contradictoryCycleConfig,
                   &contradictoryCycleResult, nullptr, &error),
               "contradictory cycle registration failed") && ok;
    ok = Check(contradictoryCycleResult.report.accepted_edges == 3 &&
                   contradictoryCycleResult.report.anchored_segments == 1 &&
                   contradictoryCycleResult.report.cycle_rejected_segments == 2 &&
                   contradictoryCycleResult.report.propagated_segments == 0 &&
                   contradictoryCycleResult.report.resolved_frames == 1 &&
                   contradictoryCycleResult.report.unresolved_frames == 2,
               "inconsistent segment cycle propagated poses into the global map") && ok;
    ok = Check(contradictoryCycleResult.transforms.size() == 3 &&
                   contradictoryCycleResult.transforms[1].status ==
                       ORB_SLAM3::RetroactiveSegmentStatus::REJECTED &&
                   contradictoryCycleResult.transforms[2].status ==
                       ORB_SLAM3::RetroactiveSegmentStatus::REJECTED,
               "inconsistent cycle component was not marked rejected") && ok;

    // Historical frame relocalization should recover an unanchored frame
    // directly from the immutable reference feature map. This exercises the
    // same descriptor/RANSAC path used by the offline replay stage.
    ORB_SLAM3::VisualFeatureMap referenceMap;
    ORB_SLAM3::VisualFeatureVector referenceFeatures;
    for (int i = 0; i < 8; ++i) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f(
            static_cast<float>(i % 4), static_cast<float>(i / 4),
            1.0f + 0.25f * static_cast<float>(i));
        feature.descriptor = Descriptor(i + 1);
        feature.observations = 4;
        referenceFeatures.push_back(std::move(feature));
    }
    ok = Check(referenceMap.SetFeatures(std::move(referenceFeatures), &error),
               "historical reference map setup failed") && ok;

    ORB_SLAM3::ExplorationSubmap historicalArchive;
    ORB_SLAM3::ExplorationSubmapFrame historical;
    historical.frame_index = 22;
    historical.timestamp = 2.2;
    historical.map_id = 7;
    historical.coordinate_revision = 3;
    historical.bridge_generation = 9;
    historical.pose_valid = true;
    historical.metric_ready = true;
    for (int i = 0; i < 8; ++i) {
        ORB_SLAM3::ExplorationSubmapFeature feature;
        feature.track_id = static_cast<uint64_t>(100 + i);
        feature.descriptor = Descriptor(i + 1);
        feature.has_local_position = true;
        feature.local_position = Eigen::Vector3f(
            static_cast<float>(i % 4), static_cast<float>(i / 4),
            1.0f + 0.25f * static_cast<float>(i)) - shift;
        historical.features.push_back(std::move(feature));
    }
    ok = Check(historicalArchive.AddFrame(std::move(historical), &error),
               "historical archive setup failed") && ok;

    ORB_SLAM3::HistoricalRelocalizationConfig historicalConfig;
    historicalConfig.minimum_matches = 6;
    historicalConfig.maximum_candidates = 8;
    historicalConfig.ransac_iterations = 64;
    ORB_SLAM3::HistoricalAnchorCandidateVector candidates;
    ORB_SLAM3::HistoricalRelocalizationReport historicalReport;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   RelocalizeHistoricalFrames(
                       historicalArchive, referenceMap, historicalConfig,
                       &candidates, &historicalReport, &error),
               "historical relocalization failed") && ok;
    ok = Check(historicalReport.accepted == 1 && candidates.size() == 1,
               "historical anchor was not accepted") && ok;
    if (candidates.size() == 1) {
        ok = Check(candidates.front().accepted,
                   "historical candidate is not marked accepted") && ok;
        ok = Check(std::abs(candidates.front().map_from_local.translation.x() -
                            shift.x()) < 0.05f,
                   "historical translation x is incorrect") && ok;
        ok = Check(std::abs(candidates.front().map_from_local.translation.y() -
                            shift.y()) < 0.05f,
                   "historical translation y is incorrect") && ok;
    }

    ORB_SLAM3::ExplorationSubmapFrame insufficient;
    insufficient.frame_index = 23;
    insufficient.timestamp = 2.3;
    insufficient.map_id = 7;
    insufficient.coordinate_revision = 3;
    insufficient.bridge_generation = 9;
    for (int i = 0; i < 2; ++i) {
        ORB_SLAM3::ExplorationSubmapFeature feature;
        feature.descriptor = Descriptor(i + 1);
        feature.has_local_position = true;
        feature.local_position = Eigen::Vector3f::Zero();
        insufficient.features.push_back(std::move(feature));
    }
    ok = Check(historicalArchive.AddFrame(std::move(insufficient), &error),
               "insufficient historical archive setup failed") && ok;
    candidates.clear();
    historicalReport = ORB_SLAM3::HistoricalRelocalizationReport();
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   RelocalizeHistoricalFrames(
                       historicalArchive, referenceMap, historicalConfig,
                       &candidates, &historicalReport, &error),
               "historical rejection pass failed") && ok;
    ok = Check(historicalReport.accepted == 1 && historicalReport.rejected == 1,
               "insufficient historical frame was not rejected") && ok;

    for (int frameIndex : {24, 25}) {
        ORB_SLAM3::ExplorationSubmapFrame agreeing;
        agreeing.frame_index = frameIndex;
        agreeing.timestamp = 2.0 + 0.1 * frameIndex;
        agreeing.map_id = 7;
        agreeing.coordinate_revision = 3;
        agreeing.bridge_generation = 9;
        agreeing.pose_valid = true;
        agreeing.metric_ready = true;
        for (std::size_t i = 0; i < referenceMap.Features().size(); ++i) {
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(100 + i);
            feature.descriptor = Descriptor(static_cast<int>(i) + 1);
            feature.has_local_position = true;
            feature.local_position = referenceMap.Features()[i].position - shift;
            agreeing.features.push_back(std::move(feature));
        }
        ok = Check(historicalArchive.AddFrame(std::move(agreeing), &error),
                   "agreeing historical frame setup failed") && ok;
    }

    ORB_SLAM3::RetroactiveSubmapConfig integratedConfig;
    integratedConfig.minimum_shared_features = 6;
    integratedConfig.minimum_anchor_features = 6;
    integratedConfig.ransac_iterations = 64;
    integratedConfig.historical_relocalization_enabled = true;
    integratedConfig.historical_relocalization = historicalConfig;
    ORB_SLAM3::RetroactiveSubmapResult integratedResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   historicalArchive, integratedConfig, &integratedResult,
                   &referenceMap, &error),
               "integrated historical registration failed") && ok;
    ok = Check(integratedResult.report.historical_accepted == 3 &&
                   integratedResult.report.historical_anchored_segments == 1 &&
                   integratedResult.report.resolved_frames == 3,
               "consistent historical anchors were not integrated into registration") && ok;

    // A coordinate-generation boundary without shared descriptors can still
    // be bridged for the trajectory when consecutive local poses are valid.
    // The target remains non-metric here, so this verifies trajectory-only
    // recovery without authorizing a map observation update.
    ORB_SLAM3::ExplorationSubmap temporalArchive;
    ORB_SLAM3::ExplorationSubmapFrame temporalAnchor;
    temporalAnchor.frame_index = 30;
    temporalAnchor.timestamp = 3.0;
    temporalAnchor.map_id = 11;
    temporalAnchor.coordinate_revision = 1;
    temporalAnchor.bridge_generation = 1;
    temporalAnchor.pose_valid = true;
    temporalAnchor.metric_ready = true;
    temporalAnchor.bridge_stable = true;
    temporalAnchor.has_anchor = true;
    temporalAnchor.anchor_inliers = 20;
    temporalAnchor.camera_from_local = Sophus::SE3f();
    temporalAnchor.map_from_local = Sophus::SE3f();
    ok = Check(temporalArchive.AddFrame(std::move(temporalAnchor), &error),
               "temporal anchor setup failed") && ok;
    ORB_SLAM3::ExplorationSubmapFrame temporalTarget;
    temporalTarget.frame_index = 31;
    temporalTarget.timestamp = 3.1;
    temporalTarget.map_id = 11;
    temporalTarget.coordinate_revision = 2;
    temporalTarget.bridge_generation = 2;
    temporalTarget.pose_valid = true;
    temporalTarget.metric_ready = false;
    temporalTarget.camera_from_local = Sophus::SE3f();
    temporalTarget.map_from_local = Sophus::SE3f();
    ok = Check(temporalArchive.AddFrame(std::move(temporalTarget), &error),
               "temporal target setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapConfig temporalConfig;
    temporalConfig.historical_relocalization_enabled = false;
    temporalConfig.minimum_shared_features = 6;
    // Temporal bridging is an explicit diagnostic fixture.  Production
    // registration keeps it disabled unless a caller opts in because a
    // coordinate reset without visual evidence is only provisional.
    temporalConfig.temporal_bridge_enabled = true;
    ORB_SLAM3::RetroactiveSubmapResult temporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   temporalArchive, temporalConfig, &temporalResult, nullptr,
                   &error),
               "temporal bridge registration failed") && ok;
    ok = Check(temporalResult.report.temporal_bridged_segments == 0 &&
                   temporalResult.report.resolved_frames == 1,
               "non-metric temporal boundary was bridged by default") && ok;
    temporalConfig.temporal_bridge_require_metric = false;
    ORB_SLAM3::RetroactiveSubmapResult provisionalTemporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   temporalArchive, temporalConfig, &provisionalTemporalResult,
                   nullptr, &error),
               "explicit provisional temporal bridge registration failed") && ok;
    ok = Check(provisionalTemporalResult.report.temporal_bridged_segments == 1 &&
                   provisionalTemporalResult.report.resolved_frames == 2,
               "explicit non-metric temporal bridge did not resolve the target frame") && ok;

    // A large arbitrary local-origin offset must not reject a metric bridge.
    // Instead, the nearest valid inward pose on each side must remain within
    // the configured local camera-step threshold.
    const auto MakeMetricTemporalArchive = [](float sourceStep,
                                               float targetStep) {
        ORB_SLAM3::ExplorationSubmap archive;
        const auto MakeFrame = [](int frameIndex, uint64_t revision,
                                  const Eigen::Vector3f& cameraCenter,
                                  bool anchor) {
            ORB_SLAM3::ExplorationSubmapFrame frame;
            frame.frame_index = frameIndex;
            frame.timestamp = 0.1 * frameIndex;
            frame.map_id = 22;
            frame.coordinate_revision = revision;
            frame.bridge_generation = revision;
            frame.pose_valid = true;
            frame.metric_ready = true;
            frame.bridge_stable = anchor;
            frame.has_anchor = anchor;
            frame.anchor_inliers = anchor ? 20 : 0;
            frame.camera_from_local = Sophus::SE3f(
                Eigen::Quaternionf::Identity(), -cameraCenter);
            return frame;
        };
        archive.AddFrame(MakeFrame(39, 1,
                                   Eigen::Vector3f(-sourceStep, 0, 0), false));
        archive.AddFrame(MakeFrame(40, 1, Eigen::Vector3f::Zero(), true));
        archive.AddFrame(MakeFrame(41, 2, Eigen::Vector3f(10.0f, 0, 0), false));
        archive.AddFrame(MakeFrame(42, 2,
                                   Eigen::Vector3f(10.0f + targetStep, 0, 0),
                                   false));
        return archive;
    };
    ORB_SLAM3::RetroactiveSubmapConfig metricTemporalConfig;
    metricTemporalConfig.historical_relocalization_enabled = false;
    metricTemporalConfig.minimum_shared_features = 6;
    metricTemporalConfig.temporal_bridge_enabled = true;
    metricTemporalConfig.temporal_bridge_max_local_step_m = 0.5f;
    ORB_SLAM3::ExplorationSubmap offsetTemporalArchive =
        MakeMetricTemporalArchive(0.1f, 0.1f);
    ORB_SLAM3::RetroactiveSubmapResult offsetTemporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   offsetTemporalArchive, metricTemporalConfig,
                   &offsetTemporalResult, nullptr, &error),
               "offset metric temporal bridge registration failed") && ok;
    ok = Check(offsetTemporalResult.report.temporal_bridged_segments == 1 &&
                   offsetTemporalResult.report.resolved_frames == 4 &&
                   offsetTemporalResult.transforms.size() == 2 &&
                   offsetTemporalResult.transforms[1].reason ==
                       "temporal_boundary_bridge" &&
                   std::abs(offsetTemporalResult.transforms[1]
                                .map_from_segment.scale - 1.0f) < 1e-4f,
               "large local-origin offset rejected a small-step metric bridge") && ok;
    ORB_SLAM3::ExplorationSubmap fastTemporalArchive =
        MakeMetricTemporalArchive(0.1f, 0.6f);
    ORB_SLAM3::RetroactiveSubmapResult fastTemporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   fastTemporalArchive, metricTemporalConfig,
                   &fastTemporalResult, nullptr, &error),
               "large-step temporal bridge registration failed") && ok;
    ok = Check(fastTemporalResult.report.temporal_bridged_segments == 0 &&
                   fastTemporalResult.report.temporal_bridge_rejected > 0 &&
                   fastTemporalResult.report.resolved_frames == 2,
               "metric temporal bridge ignored an excessive local boundary step") && ok;
    ORB_SLAM3::ExplorationSubmap fastSourceTemporalArchive =
        MakeMetricTemporalArchive(0.6f, 0.1f);
    ORB_SLAM3::RetroactiveSubmapResult fastSourceTemporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   fastSourceTemporalArchive, metricTemporalConfig,
                   &fastSourceTemporalResult, nullptr, &error),
               "large source-step temporal bridge registration failed") && ok;
    ok = Check(fastSourceTemporalResult.report.temporal_bridged_segments == 0 &&
                   fastSourceTemporalResult.report.temporal_bridge_rejected > 0 &&
                   fastSourceTemporalResult.report.resolved_frames == 2,
               "metric temporal bridge ignored an excessive source boundary step") && ok;

    // A short provisional bridge should unlock a disconnected component's
    // robust visual edge. The visual edge resolves the second segment while
    // preserving the provisional provenance of the whole component.
    ORB_SLAM3::ExplorationSubmap temporalEdgeArchive;
    const auto MakeTemporalEdgeFrame = [](int frameIndex, uint64_t revision,
                                          const Eigen::Vector3f& cameraCenter,
                                          bool withFeatures,
                                          const Eigen::Vector3f& pointOffset,
                                          bool anchor) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 0.1 * frameIndex;
        frame.map_id = 23;
        frame.coordinate_revision = revision;
        frame.bridge_generation = revision;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.bridge_stable = anchor;
        frame.has_anchor = anchor;
        frame.anchor_inliers = anchor ? 20 : 0;
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Quaternionf::Identity(), -cameraCenter);
        if (withFeatures) {
            for (int i = 0; i < 8; ++i) {
                ORB_SLAM3::ExplorationSubmapFeature feature;
                feature.track_id = static_cast<uint64_t>(900 + i);
                feature.descriptor = Descriptor(100 + i);
                feature.has_local_position = true;
                feature.local_position = Eigen::Vector3f(
                    static_cast<float>(i & 1),
                    static_cast<float>((i >> 1) & 1),
                    static_cast<float>((i >> 2) & 1)) + pointOffset;
                frame.features.push_back(std::move(feature));
            }
        }
        return frame;
    };
    ok = Check(temporalEdgeArchive.AddFrame(MakeTemporalEdgeFrame(
                   59, 1, Eigen::Vector3f(-0.1f, 0, 0), false,
                   Eigen::Vector3f::Zero(), false), &error),
               "temporal visual-edge source neighbor setup failed") && ok;
    ok = Check(temporalEdgeArchive.AddFrame(MakeTemporalEdgeFrame(
                   60, 1, Eigen::Vector3f::Zero(), false,
                   Eigen::Vector3f::Zero(), true), &error),
               "temporal visual-edge anchor setup failed") && ok;
    ok = Check(temporalEdgeArchive.AddFrame(MakeTemporalEdgeFrame(
                   61, 2, Eigen::Vector3f(10.0f, 0, 0), true,
                   Eigen::Vector3f::Zero(), false), &error),
               "temporal visual-edge bridge setup failed") && ok;
    ok = Check(temporalEdgeArchive.AddFrame(MakeTemporalEdgeFrame(
                   62, 2, Eigen::Vector3f(10.1f, 0, 0), true,
                   Eigen::Vector3f::Zero(), false), &error),
               "temporal visual-edge bridge neighbor setup failed") && ok;
    ok = Check(temporalEdgeArchive.AddFrame(MakeTemporalEdgeFrame(
                   63, 3, Eigen::Vector3f(-20.0f, 0, 0), true,
                   Eigen::Vector3f(0.2f, -0.1f, 0.3f), false), &error),
               "temporal visual-edge target setup failed") && ok;
    ok = Check(temporalEdgeArchive.AddFrame(MakeTemporalEdgeFrame(
                   64, 3, Eigen::Vector3f(-19.9f, 0, 0), true,
                   Eigen::Vector3f(0.2f, -0.1f, 0.3f), false), &error),
               "temporal visual-edge target neighbor setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult temporalEdgeResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   temporalEdgeArchive, metricTemporalConfig,
                   &temporalEdgeResult, nullptr, &error),
               "temporal visual-edge registration failed") && ok;
    ok = Check(temporalEdgeResult.report.temporal_bridged_segments == 1 &&
                   temporalEdgeResult.report.accepted_edges >= 1 &&
                   temporalEdgeResult.report.resolved_frames == 6 &&
                   temporalEdgeResult.transforms.size() == 3 &&
                   temporalEdgeResult.transforms[2].reason ==
                       "temporal_edge_propagation" &&
                   temporalEdgeResult.poses[4].reason ==
                       "temporal_edge_propagation",
               "visual edge did not propagate the provisional bridge safely") && ok;

    // The hop limit is a chain-depth limit, even when the segment scan can
    // discover a newly bridged neighbor during the same pass.
    ORB_SLAM3::ExplorationSubmap temporalChainArchive;
    const auto MakeTemporalChainFrame = [](int frameIndex, uint64_t revision,
                                           const Eigen::Vector3f& cameraCenter,
                                           bool anchor) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 0.1 * frameIndex;
        frame.map_id = 24;
        frame.coordinate_revision = revision;
        frame.bridge_generation = revision;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.bridge_stable = anchor;
        frame.has_anchor = anchor;
        frame.anchor_inliers = anchor ? 20 : 0;
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Quaternionf::Identity(), -cameraCenter);
        return frame;
    };
    temporalChainArchive.AddFrame(MakeTemporalChainFrame(
        69, 1, Eigen::Vector3f(-0.1f, 0, 0), false));
    temporalChainArchive.AddFrame(MakeTemporalChainFrame(
        70, 1, Eigen::Vector3f::Zero(), true));
    temporalChainArchive.AddFrame(MakeTemporalChainFrame(
        71, 2, Eigen::Vector3f(10.0f, 0, 0), false));
    temporalChainArchive.AddFrame(MakeTemporalChainFrame(
        72, 2, Eigen::Vector3f(10.1f, 0, 0), false));
    temporalChainArchive.AddFrame(MakeTemporalChainFrame(
        73, 3, Eigen::Vector3f(-4.0f, 0, 0), false));
    temporalChainArchive.AddFrame(MakeTemporalChainFrame(
        74, 3, Eigen::Vector3f(-3.9f, 0, 0), false));
    ORB_SLAM3::RetroactiveSubmapConfig oneHopTemporalConfig =
        metricTemporalConfig;
    oneHopTemporalConfig.temporal_bridge_max_hops = 1;
    ORB_SLAM3::RetroactiveSubmapResult oneHopTemporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   temporalChainArchive, oneHopTemporalConfig,
                   &oneHopTemporalResult, nullptr, &error),
               "one-hop temporal chain registration failed") && ok;
    ok = Check(oneHopTemporalResult.report.temporal_bridged_segments == 1 &&
                   oneHopTemporalResult.report.resolved_frames == 4,
               "one-hop temporal bridge limit allowed a second reset") && ok;
    ORB_SLAM3::RetroactiveSubmapConfig twoHopTemporalConfig =
        oneHopTemporalConfig;
    twoHopTemporalConfig.temporal_bridge_max_hops = 2;
    ORB_SLAM3::RetroactiveSubmapResult twoHopTemporalResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   temporalChainArchive, twoHopTemporalConfig,
                   &twoHopTemporalResult, nullptr, &error),
               "two-hop temporal chain registration failed") && ok;
    ok = Check(twoHopTemporalResult.report.temporal_bridged_segments == 2 &&
                   twoHopTemporalResult.report.resolved_frames == 6 &&
                   twoHopTemporalResult.transforms[2].reason ==
                       "temporal_boundary_bridge",
               "explicit two-hop temporal bridge configuration was ignored") && ok;

    // A pair of independently anchored coordinate generations with a small
    // but measurable edge/anchor disagreement must exercise the posterior
    // segment graph.  The graph is allowed to move the second transform only
    // within its correction safety gate.
    ORB_SLAM3::ExplorationSubmap graphArchive;
    const Eigen::Vector3f graphShift(0.20f, -0.10f, 0.05f);
    auto MakeGraphFrame = [&](int frameIndex, uint64_t revision,
                              const Eigen::Vector3f& offset) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 4.0 + 0.1 * frameIndex;
        frame.map_id = 50;
        frame.coordinate_revision = revision;
        frame.bridge_generation = revision;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.bridge_stable = true;
        frame.has_anchor = true;
        frame.anchor_inliers = 20;
        frame.camera_from_local = Sophus::SE3f();
        frame.map_from_local = Sophus::SE3f();
        for (int i = 0; i < 8; ++i) {
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(500 + i);
            feature.descriptor = Descriptor(i + 1);
            feature.has_local_position = true;
            feature.local_position = Eigen::Vector3f(
                static_cast<float>(i % 4), static_cast<float>(i / 4),
                1.0f + 0.25f * static_cast<float>(i)) - offset;
            frame.features.push_back(std::move(feature));
        }
        return frame;
    };
    ok = Check(graphArchive.AddFrame(MakeGraphFrame(100, 1,
                                                    Eigen::Vector3f::Zero()),
                                    &error),
               "graph anchor frame setup failed") && ok;
    ok = Check(graphArchive.AddFrame(MakeGraphFrame(101, 2, graphShift),
                                    &error),
               "graph disagreement frame setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapConfig graphConfig;
    graphConfig.minimum_shared_features = 6;
    graphConfig.minimum_anchor_features = 6;
    graphConfig.ransac_iterations = 64;
    ORB_SLAM3::RetroactiveSubmapResult graphResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   graphArchive, graphConfig, &graphResult, nullptr, &error),
               "posterior graph registration failed") && ok;
    ok = Check(graphResult.report.global_pose_graph_applied,
               "posterior graph did not apply a supported correction") && ok;
    ok = Check(graphResult.report.global_pose_graph_nodes == 2 &&
                   graphResult.report.global_pose_graph_edges >= 1 &&
                   graphResult.report.global_pose_graph_anchors >= 2,
               "posterior graph diagnostics are incomplete") && ok;

    // Frame-level posterior motion refinement: an otherwise consistent
    // same-generation pair receives a bounded absolute-pose offset. The
    // local relative edge must pull that pose back without exceeding its
    // correction gate.
    ORB_SLAM3::ExplorationSubmap motionArchive;
    auto MakeMotionFrame = [](int frameIndex, uint64_t revision,
                              bool stable, bool hasAnchor) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 10.0 + 0.1 * frameIndex;
        frame.map_id = 80;
        frame.coordinate_revision = revision;
        frame.visual_recovery_epoch = 0;
        frame.bridge_generation = revision;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.bridge_stable = stable;
        frame.has_anchor = hasAnchor;
        frame.anchor_inliers = hasAnchor ? 20 : 0;
        frame.camera_from_local = Sophus::SE3f();
        frame.map_from_local = Sophus::SE3f();
        frame.prior_camera_from_map = Sophus::SE3f();
        return frame;
    };
    ok = Check(motionArchive.AddFrame(MakeMotionFrame(200, 1, true, true),
                                      &error),
               "frame motion first anchor setup failed") && ok;
    ok = Check(motionArchive.AddFrame(MakeMotionFrame(201, 1, false, false),
                                      &error),
               "frame motion target setup failed") && ok;
    ok = Check(motionArchive.AddFrame(MakeMotionFrame(202, 1, true, true),
                                      &error),
               "frame motion second anchor setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapConfig motionConfig;
    motionConfig.historical_relocalization_enabled = false;
    motionConfig.temporal_bridge_enabled = true;
    motionConfig.frame_motion_relative_weight = 1.0f;
    motionConfig.frame_motion_absolute_weight = 0.05f;
    motionConfig.frame_motion_anchor_weight = 5.0f;
    motionConfig.frame_motion_initial_weight = 0.01f;
    motionConfig.frame_motion_max_translation_correction_m = 0.5f;
    motionConfig.frame_motion_max_rotation_correction_deg = 8.0f;
    ORB_SLAM3::RetroactiveSubmapResult motionResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   motionArchive, motionConfig, &motionResult, nullptr, &error),
               "frame motion registration failed") && ok;
    ok = Check(motionResult.poses.size() == 3,
               "frame motion registration did not produce three poses") && ok;
    if (motionResult.poses.size() == 3) {
        Eigen::Vector3f offset =
            motionResult.poses[1].camera_from_map.translation();
        offset.x() += 0.10f;
        motionResult.poses[1].camera_from_map = Sophus::SE3f(
            motionResult.poses[1].camera_from_map.rotationMatrix(), offset);
        const Eigen::Vector3f before =
            motionResult.poses[1].camera_from_map.translation();
        ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::RefineFrameMotion(
                       motionArchive, motionConfig, &motionResult, &error),
                   "frame motion refinement call failed") && ok;
        ok = Check(motionResult.report.frame_motion_refinement_applied &&
                       motionResult.report.frame_motion_refinement_edges == 2 &&
                       motionResult.report.frame_motion_refinement_nodes == 3 &&
                       motionResult.report.frame_motion_refinement_anchors == 2 &&
                       motionResult.report.frame_motion_refinement_windows == 1 &&
                       motionResult.report.frame_motion_refinement_windows_applied == 1 &&
                       motionResult.report.frame_motion_refinement_supported_nodes == 1 &&
                       motionResult.report.frame_motion_rmse_after <
                           motionResult.report.frame_motion_rmse_before,
                   "anchor-bracketed frame motion window did not refine") && ok;
        const Eigen::Vector3f after =
            motionResult.poses[1].camera_from_map.translation();
        ok = Check((after - before).norm() <=
                       motionConfig.frame_motion_max_translation_correction_m,
                   "frame motion correction exceeded safety gate") && ok;
        ok = Check(motionResult.poses[0].camera_from_map.matrix().isApprox(
                       Sophus::SE3f().matrix(), 1e-6f) &&
                       motionResult.poses[2].camera_from_map.matrix().isApprox(
                           Sophus::SE3f().matrix(), 1e-6f),
                   "frame motion refinement changed a trusted anchor pose") && ok;
    }

    // A long metric trajectory with 20 percent local scale drift is bracketed
    // by three independent absolute anchors. The graph should distribute the
    // closure correction across the two supported intervals and leave the
    // unanchored tail unchanged.
    ORB_SLAM3::ExplorationSubmap driftArchive;
    ORB_SLAM3::RetroactiveSubmapResult driftResult;
    constexpr int kDriftFrames = 25;
    constexpr int kAnchorGap = 10;
    for (int i = 0; i < kDriftFrames; ++i) {
        const bool anchor = i == 0 || i == 10 || i == 20;
        ORB_SLAM3::ExplorationSubmapFrame frame =
            MakeMotionFrame(400 + i, 1, anchor, anchor);
        const float localCenter = 0.12f * static_cast<float>(i);
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Quaternionf::Identity(),
            Eigen::Vector3f(-localCenter, 0.0f, 0.0f));
        ok = Check(driftArchive.AddFrame(frame, &error),
                   "long drift frame setup failed") && ok;

        ORB_SLAM3::RetroactiveFramePose pose;
        pose.frame_slot = static_cast<std::size_t>(i);
        pose.frame_index = 400 + i;
        pose.segment_id = 901;
        pose.resolved = true;
        pose.stable_anchor = anchor;
        pose.reason = anchor ? "historical_pnp_anchor"
                             : "temporal_edge_propagation";
        pose.map_from_local.scale = 1.0f;
        const float mapCenter = anchor
            ? 0.10f * static_cast<float>(i) : localCenter;
        pose.camera_from_map = Sophus::SE3f(
            Eigen::Quaternionf::Identity(),
            Eigen::Vector3f(-mapCenter, 0.0f, 0.0f));
        driftResult.poses.push_back(std::move(pose));
    }
    ORB_SLAM3::RetroactiveSubmapConfig driftConfig = motionConfig;
    driftConfig.frame_motion_max_anchor_gap_frames = kAnchorGap + 1;
    driftConfig.frame_motion_absolute_weight = 0.005f;
    driftConfig.frame_motion_initial_weight = 0.001f;
    driftConfig.frame_motion_max_translation_correction_m = 0.5f;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::RefineFrameMotion(
                   driftArchive, driftConfig, &driftResult, &error),
               "long drift frame motion refinement call failed") && ok;
    const auto CameraCenterX = [](const Sophus::SE3f& cameraFromMap) {
        return -cameraFromMap.translation().x();
    };
    double driftRmseBefore = 0.0;
    double driftRmseAfter = 0.0;
    for (int i = 0; i <= 20; ++i) {
        const float truth = 0.10f * static_cast<float>(i);
        const float before = (i == 0 || i == 10 || i == 20)
            ? truth : 0.12f * static_cast<float>(i);
        const float after = CameraCenterX(
            driftResult.poses[static_cast<std::size_t>(i)].camera_from_map);
        driftRmseBefore += static_cast<double>((before - truth) * (before - truth));
        driftRmseAfter += static_cast<double>((after - truth) * (after - truth));
    }
    driftRmseBefore = std::sqrt(driftRmseBefore / 21.0);
    driftRmseAfter = std::sqrt(driftRmseAfter / 21.0);
    ok = Check(driftResult.report.frame_motion_refinement_applied &&
                   driftResult.report.frame_motion_refinement_windows == 2 &&
                   driftResult.report.frame_motion_refinement_windows_applied == 2 &&
                   driftResult.report.frame_motion_refinement_supported_nodes == 18 &&
                   driftRmseAfter < driftRmseBefore * 0.25,
               "distributed anchors did not correct the synthetic accumulated drift") && ok;
    ok = Check(driftResult.poses[5].reason.find("temporal_") !=
                   std::string::npos &&
                   driftResult.poses[5].reason.find("frame_motion_refinement") !=
                       std::string::npos,
               "refining a provisional pose erased its provenance") && ok;
    ORB_SLAM3::VisualFeatureObservationVector driftObservations;
    ORB_SLAM3::RetroactiveObservationReport driftConversionReport;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   BuildRetroactiveObservations(
                       driftArchive, driftResult, &driftObservations,
                       &driftConversionReport, true, &error),
               "provisional optimized observations conversion failed") && ok;
    ok = Check(driftObservations.empty() &&
                   driftConversionReport.skipped_provisional_frames >= 18,
               "optimized provisional interval became persistent-map evidence") && ok;
    for (int i = 21; i < kDriftFrames; ++i) {
        const float before = 0.12f * static_cast<float>(i);
        const float after = CameraCenterX(
            driftResult.poses[static_cast<std::size_t>(i)].camera_from_map);
        ok = Check(std::abs(after - before) < 1e-5f,
                   "unanchored tail was modified by a one-sided graph solve") && ok;
    }

    // Independent windows let a correction in one interval be bounded
    // locally without vetoing updates in its neighboring intervals.
    ORB_SLAM3::ExplorationSubmap independentWindowArchive;
    ORB_SLAM3::RetroactiveSubmapResult independentWindowResult;
    for (int i = 0; i < 7; ++i) {
        const bool anchor = i % 2 == 0;
        ORB_SLAM3::ExplorationSubmapFrame frame =
            MakeMotionFrame(500 + i, 1, anchor, anchor);
        ok = Check(independentWindowArchive.AddFrame(frame, &error),
                   "independent window frame setup failed") && ok;
        ORB_SLAM3::RetroactiveFramePose pose;
        pose.frame_slot = static_cast<std::size_t>(i);
        pose.frame_index = 500 + i;
        pose.segment_id = 902;
        pose.resolved = true;
        pose.stable_anchor = anchor;
        pose.map_from_local.scale = 1.0f;
        independentWindowResult.poses.push_back(std::move(pose));
    }
    independentWindowResult.poses[1].camera_from_map.translation().x() = -0.1f;
    independentWindowResult.poses[3].camera_from_map.translation().x() = -2.0f;
    independentWindowResult.poses[5].camera_from_map.translation().x() = -0.1f;
    ORB_SLAM3::RetroactiveSubmapConfig independentWindowConfig = motionConfig;
    independentWindowConfig.frame_motion_max_anchor_gap_frames = 3;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::RefineFrameMotion(
                   independentWindowArchive, independentWindowConfig,
                   &independentWindowResult, &error),
               "independent window refinement call failed") && ok;
    ok = Check(independentWindowResult.report.frame_motion_refinement_windows == 3 &&
                   independentWindowResult.report.frame_motion_refinement_windows_applied == 3,
               "one interval's correction blocked a neighboring anchored window") && ok;
    const std::vector<float> independentWindowInitialX = {
        0.0f, -0.1f, 0.0f, -2.0f, 0.0f, -0.1f, 0.0f};
    for (int i : {1, 3, 5}) {
        const float correction = std::abs(
            independentWindowResult.poses[static_cast<std::size_t>(i)]
                .camera_from_map.translation().x() -
            independentWindowInitialX[static_cast<std::size_t>(i)]);
        ok = Check(correction <=
                       independentWindowConfig.frame_motion_max_translation_correction_m +
                           1e-4f,
                   "bounded per-window correction exceeded configured limit") && ok;
    }

    // Coordinate-generation changes are hard cuts for frame motion. The
    // temporal bridge may still recover the trajectory, but no relative edge
    // or frame correction is allowed across that boundary.
    ORB_SLAM3::ExplorationSubmap resetMotionArchive;
    ok = Check(resetMotionArchive.AddFrame(MakeMotionFrame(210, 1, true, true),
                                           &error),
               "reset motion anchor setup failed") && ok;
    ok = Check(resetMotionArchive.AddFrame(MakeMotionFrame(211, 2, false, false),
                                           &error),
               "reset motion target setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult resetMotionResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   resetMotionArchive, motionConfig, &resetMotionResult,
                   nullptr, &error),
               "reset motion registration failed") && ok;
    if (resetMotionResult.poses.size() == 2) {
        const Sophus::SE3f before = resetMotionResult.poses[1].camera_from_map;
        ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::RefineFrameMotion(
                       resetMotionArchive, motionConfig, &resetMotionResult,
                       &error),
                   "reset frame motion refinement call failed") && ok;
        ok = Check(!resetMotionResult.report.frame_motion_refinement_applied &&
                       resetMotionResult.report.frame_motion_refinement_edges == 0 &&
                       resetMotionResult.poses[1].camera_from_map.matrix().isApprox(
                           before.matrix(), 1e-6f),
                   "reset boundary was incorrectly connected by frame motion") && ok;
    } else {
        ok = Check(false, "reset motion registration did not produce two poses") && ok;
    }

    // A same-Atlas pose jump can leave all generation counters unchanged.
    // Keep it as a hard trajectory boundary and do not temporally bridge the
    // suspected discontinuity back into the global frame.
    ORB_SLAM3::ExplorationSubmap poseJumpArchive;
    ORB_SLAM3::ExplorationSubmapFrame poseJumpAnchor =
        MakeMotionFrame(220, 1, true, true);
    ORB_SLAM3::ExplorationSubmapFrame poseJumpTarget =
        MakeMotionFrame(221, 1, false, false);
    poseJumpTarget.pose_jump_reset = true;
    ok = Check(poseJumpArchive.AddFrame(std::move(poseJumpAnchor), &error),
               "same-generation pose-jump anchor setup failed") && ok;
    ok = Check(poseJumpArchive.AddFrame(std::move(poseJumpTarget), &error),
               "same-generation pose-jump target setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult poseJumpResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   poseJumpArchive, motionConfig, &poseJumpResult,
                   nullptr, &error),
               "same-generation pose-jump registration failed") && ok;
    ok = Check(poseJumpResult.report.segments == 2 &&
                   poseJumpResult.report.temporal_bridged_segments == 0 &&
                   poseJumpResult.report.temporal_bridge_rejected > 0 &&
                   poseJumpResult.report.resolved_frames == 1,
               "same-generation pose jump was merged or temporally bridged") && ok;

    // The jump marker blocks only unsupported temporal continuation. Reliable
    // shared 3D observations can still align the new segment independently.
    ORB_SLAM3::ExplorationSubmap poseJumpGeometryArchive;
    const auto MakePoseJumpGeometryFrame = [&MakeMotionFrame](
            int frameIndex, bool anchor) {
        ORB_SLAM3::ExplorationSubmapFrame frame =
            MakeMotionFrame(frameIndex, 1, anchor, anchor);
        for (int i = 0; i < 8; ++i) {
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(990 + i);
            feature.descriptor = Descriptor(500 + i);
            feature.has_local_position = true;
            feature.local_position = Eigen::Vector3f(
                static_cast<float>(i & 1),
                static_cast<float>((i >> 1) & 1),
                static_cast<float>((i >> 2) & 1));
            frame.features.push_back(std::move(feature));
        }
        return frame;
    };
    ok = Check(poseJumpGeometryArchive.AddFrame(
                   MakePoseJumpGeometryFrame(222, true), &error),
               "pose-jump geometry source setup failed") && ok;
    ORB_SLAM3::ExplorationSubmapFrame poseJumpGeometryTarget =
        MakePoseJumpGeometryFrame(223, false);
    poseJumpGeometryTarget.pose_jump_reset = true;
    ok = Check(poseJumpGeometryArchive.AddFrame(
                   std::move(poseJumpGeometryTarget), &error),
               "pose-jump geometry target setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult poseJumpGeometryResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   poseJumpGeometryArchive, motionConfig,
                   &poseJumpGeometryResult, nullptr, &error),
               "pose-jump geometry registration failed") && ok;
    ok = Check(poseJumpGeometryResult.report.segments == 2 &&
                   poseJumpGeometryResult.report.temporal_bridged_segments == 0 &&
                   poseJumpGeometryResult.report.accepted_edges >= 1 &&
                   poseJumpGeometryResult.report.resolved_frames == 2 &&
                   poseJumpGeometryResult.transforms.size() == 2 &&
                   poseJumpGeometryResult.transforms[1].reason ==
                       "segment_edge_propagation",
               "pose-jump boundary blocked reliable geometric alignment") && ok;

    // The frame-motion pass also treats the marker as a direct edge cut even
    // if a caller supplies equal segment IDs for both sides.
    ORB_SLAM3::ExplorationSubmap poseJumpMotionArchive;
    ORB_SLAM3::ExplorationSubmapFrame poseJumpMotionBefore =
        MakeMotionFrame(230, 1, false, false);
    ORB_SLAM3::ExplorationSubmapFrame poseJumpMotionAfter =
        MakeMotionFrame(231, 1, false, false);
    poseJumpMotionAfter.pose_jump_reset = true;
    ok = Check(poseJumpMotionArchive.AddFrame(
                   std::move(poseJumpMotionBefore), &error),
               "pose-jump frame-motion source setup failed") && ok;
    ok = Check(poseJumpMotionArchive.AddFrame(
                   std::move(poseJumpMotionAfter), &error),
               "pose-jump frame-motion target setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult poseJumpMotionResult;
    for (std::size_t slot = 0; slot < 2; ++slot) {
        ORB_SLAM3::RetroactiveFramePose pose;
        pose.frame_slot = slot;
        pose.frame_index = 230 + static_cast<int>(slot);
        pose.segment_id = 77;
        pose.resolved = true;
        pose.camera_from_map = Sophus::SE3f(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(static_cast<float>(slot), 0.0f, 0.0f));
        pose.map_from_local.scale = 1.0f;
        poseJumpMotionResult.poses.push_back(std::move(pose));
    }
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::RefineFrameMotion(
                   poseJumpMotionArchive, motionConfig,
                   &poseJumpMotionResult, &error),
               "pose-jump frame-motion refinement call failed") && ok;
    ok = Check(poseJumpMotionResult.report.frame_motion_refinement_edges == 0 &&
                   poseJumpMotionResult.report.frame_motion_refinement_windows == 0,
               "frame-motion graph crossed a same-generation pose jump") && ok;

    // A resolved retroactive pose is not by itself permission to contribute
    // observations to the persistent map.  The archive records whether the
    // online frame ever satisfied the map-update eligibility gate; preserve
    // that provenance through the offline conversion step.
    auto MakeUpdateGateFrame = [](bool updateEligible) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = 300;
        frame.timestamp = 30.0;
        frame.map_id = 88;
        frame.coordinate_revision = 1;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.bridge_stable = true;
        frame.map_update_eligible = updateEligible;
        frame.has_anchor = true;
        frame.camera_from_local = Sophus::SE3f();

        ORB_SLAM3::LocalVisualFeatureObservation observation;
        observation.local_position = Eigen::Vector3f(1.0f, 0.0f, 2.0f);
        observation.local_camera_center = Eigen::Vector3f::Zero();
        observation.pixel = Eigen::Vector2f(100.0f, 120.0f);
        observation.local_from_camera_rotation = Eigen::Matrix3f::Identity();
        observation.descriptor = Descriptor(77);
        observation.frame_index = frame.frame_index;
        observation.timestamp = frame.timestamp;
        observation.track_id = 7001;
        observation.triangulation_observations = 3;
        observation.has_camera_center = true;
        observation.has_projection_geometry = true;
        observation.geometry_source =
            ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
        frame.observations.push_back(std::move(observation));
        return frame;
    };
    auto MakeUpdateGateRegistration = []() {
        ORB_SLAM3::RetroactiveSubmapResult registration;
        ORB_SLAM3::RetroactiveFramePose pose;
        pose.frame_slot = 0;
        pose.frame_index = 300;
        pose.segment_id = 900;
        pose.resolved = true;
        pose.stable_anchor = true;
        pose.reason = "stable_anchor";
        registration.poses.push_back(pose);
        return registration;
    };

    ORB_SLAM3::ExplorationSubmap ineligibleArchive;
    ok = Check(ineligibleArchive.AddFrame(MakeUpdateGateFrame(false), &error),
               "ineligible update frame setup failed") && ok;
    ORB_SLAM3::VisualFeatureObservationVector convertedObservations;
    ORB_SLAM3::RetroactiveObservationReport conversionReport;
    const ORB_SLAM3::RetroactiveSubmapResult trustedRegistration =
        MakeUpdateGateRegistration();
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   BuildRetroactiveObservations(
                       ineligibleArchive, trustedRegistration,
                       &convertedObservations, &conversionReport, true,
                       &error),
               "ineligible retroactive conversion failed") && ok;
    ok = Check(convertedObservations.empty() &&
                   conversionReport.skipped_ineligible_frames == 1 &&
                   conversionReport.resolved_frames == 1,
               "resolved retroactive pose bypassed map-update eligibility") && ok;

    ORB_SLAM3::ExplorationSubmap eligibleArchive;
    ok = Check(eligibleArchive.AddFrame(MakeUpdateGateFrame(true), &error),
               "eligible update frame setup failed") && ok;
    convertedObservations.clear();
    conversionReport = ORB_SLAM3::RetroactiveObservationReport();
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   BuildRetroactiveObservations(
                       eligibleArchive, trustedRegistration,
                       &convertedObservations, &conversionReport, true,
                       &error),
               "eligible retroactive conversion failed") && ok;
    ok = Check(convertedObservations.size() == 1 &&
                   conversionReport.skipped_ineligible_frames == 0 &&
                   convertedObservations.front().track_id == 7001,
               "eligible stable observation was not converted") && ok;
    ORB_SLAM3::RetroactiveSubmapResult provisionalRegistration =
        MakeUpdateGateRegistration();
    provisionalRegistration.poses.front().stable_anchor = false;
    provisionalRegistration.poses.front().reason =
        "temporal_edge_propagation";
    convertedObservations.clear();
    conversionReport = ORB_SLAM3::RetroactiveObservationReport();
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   BuildRetroactiveObservations(
                       eligibleArchive, provisionalRegistration,
                       &convertedObservations, &conversionReport, true,
                       &error),
               "provisional temporal conversion failed") && ok;
    ok = Check(convertedObservations.empty() &&
                   conversionReport.skipped_provisional_frames == 1 &&
                   conversionReport.skipped_ineligible_frames == 0,
               "provisional temporal pose became persistent-map evidence") && ok;

    // Historical PnP measurements may provide exact global poses for their
    // own frames, but a single outlier must not drag a whole local segment
    // through interpolation. This fixture has three mutually consistent PnP
    // anchors, an unlocalized frame between the first two, and a fourth PnP
    // result that disagrees with the same-generation consensus.
    ORB_SLAM3::VisualCameraModel pnpCamera;
    pnpCamera.fx = 500.0f;
    pnpCamera.fy = 500.0f;
    pnpCamera.cx = 320.0f;
    pnpCamera.cy = 240.0f;
    pnpCamera.width = 640;
    pnpCamera.height = 480;
    ORB_SLAM3::VisualFeatureVector pnpReferenceFeatures;
    std::vector<cv::Mat> pnpDescriptors;
    for (int i = 0; i < 32; ++i) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f(
            (static_cast<float>(i % 8) - 3.5f) * 0.35f,
            (static_cast<float>(i / 8) - 1.5f) * 0.35f,
            3.0f + 0.35f * static_cast<float>(i % 5));
        feature.descriptor = PnPDescriptor(i + 1);
        feature.observations = 4;
        pnpDescriptors.push_back(feature.descriptor.clone());
        pnpReferenceFeatures.push_back(std::move(feature));
    }
    ORB_SLAM3::VisualFeatureMap pnpReferenceMap;
    ok = Check(pnpReferenceMap.SetFeatures(
                   std::move(pnpReferenceFeatures), &error),
               "historical PnP reference map setup failed") && ok;
    ORB_SLAM3::VisualKeyframeRecord pnpKeyframe;
    pnpKeyframe.keyframe_id = 1;
    pnpKeyframe.timestamp = 0.0;
    pnpKeyframe.camera_center = Eigen::Vector3f::Zero();
    pnpKeyframe.descriptors = cv::Mat(
        static_cast<int>(pnpDescriptors.size()), 32, CV_8U);
    for (std::size_t i = 0; i < pnpDescriptors.size(); ++i) {
        pnpDescriptors[i].copyTo(pnpKeyframe.descriptors.row(
            static_cast<int>(i)));
        pnpKeyframe.feature_indices.push_back(static_cast<uint32_t>(i));
    }
    ORB_SLAM3::VisualKeyframeRecordVector pnpKeyframes;
    pnpKeyframes.push_back(std::move(pnpKeyframe));
    ORB_SLAM3::VisualKeyframeIndex pnpKeyframeIndex;
    ok = Check(pnpKeyframeIndex.SetRecords(
                   std::move(pnpKeyframes), pnpReferenceMap.Size(), &error,
                   pnpReferenceMap.PrefixFingerprint(pnpReferenceMap.Size()),
                   pnpReferenceMap.Size()),
               "historical PnP keyframe index setup failed") && ok;

    auto MakePnpFrame = [&](int frameIndex, float mapFromLocalX,
                            bool withFeatures) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 40.0 + 0.1 * frameIndex;
        frame.map_id = 91;
        frame.coordinate_revision = 1;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.camera_from_local = Sophus::SE3f();
        if (!withFeatures) return frame;
        for (std::size_t i = 0; i < pnpReferenceMap.Features().size(); ++i) {
            const Eigen::Vector3f localPoint =
                pnpReferenceMap.Features()[i].position -
                Eigen::Vector3f(mapFromLocalX, 0.0f, 0.0f);
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(1000 + i);
            feature.descriptor = pnpDescriptors[i].clone();
            feature.local_position = localPoint;
            feature.has_local_position = true;
            feature.pixel = Eigen::Vector2f(
                pnpCamera.fx * localPoint.x() / localPoint.z() + pnpCamera.cx,
                pnpCamera.fy * localPoint.y() / localPoint.z() + pnpCamera.cy);
            frame.features.push_back(std::move(feature));
        }
        return frame;
    };
    ORB_SLAM3::ExplorationSubmap pnpArchive;
    ok = Check(pnpArchive.AddFrame(MakePnpFrame(400, 0.0f, true), &error),
               "first historical PnP frame setup failed") && ok;
    ok = Check(pnpArchive.AddFrame(MakePnpFrame(401, 0.0f, false), &error),
               "unlocalized historical PnP frame setup failed") && ok;
    ok = Check(pnpArchive.AddFrame(MakePnpFrame(402, 0.20f, true), &error),
               "second historical PnP frame setup failed") && ok;
    ok = Check(pnpArchive.AddFrame(MakePnpFrame(403, 0.35f, true), &error),
               "third historical PnP frame setup failed") && ok;
    ok = Check(pnpArchive.AddFrame(MakePnpFrame(404, 1.50f, true), &error),
               "outlier historical PnP frame setup failed") && ok;

    ORB_SLAM3::RetroactiveSubmapConfig pnpConfig;
    pnpConfig.temporal_bridge_enabled = false;
    pnpConfig.global_pose_graph_refinement = false;
    pnpConfig.frame_motion_refinement = false;
    pnpConfig.historical_relocalization.minimum_matches = 20;
    pnpConfig.historical_relocalization.minimum_consistent_pnp_anchors = 3;
    pnpConfig.historical_relocalization.pnp_minimum_inliers = 20;
    pnpConfig.historical_relocalization.pnp_minimum_inlier_ratio = 0.45f;
    pnpConfig.historical_relocalization.pnp_maximum_rmse_px = 3.0f;
    ORB_SLAM3::RetroactiveSubmapResult pnpResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   pnpArchive, pnpConfig, &pnpResult, &pnpReferenceMap,
                   &error, &pnpCamera, &pnpKeyframeIndex),
               "historical PnP registration failed") && ok;
    const auto CandidateAtSlot = [&pnpResult](std::size_t slot)
            -> const ORB_SLAM3::HistoricalAnchorCandidate* {
        for (const auto& candidate : pnpResult.historical_candidates) {
            if (candidate.frame_slot == slot) return &candidate;
        }
        return nullptr;
    };
    const auto* pnpFirst = CandidateAtSlot(0);
    const auto* pnpSecond = CandidateAtSlot(2);
    const auto* pnpThird = CandidateAtSlot(3);
    const auto* pnpOutlier = CandidateAtSlot(4);
    ok = Check(pnpFirst && pnpFirst->accepted && pnpFirst->pnp_based &&
                   pnpSecond && pnpSecond->accepted && pnpSecond->pnp_based &&
                   pnpThird && pnpThird->accepted && pnpThird->pnp_based,
               "three consistent historical PnP anchors were not retained") && ok;
    ok = Check(pnpOutlier && pnpOutlier->accepted &&
                   !pnpOutlier->segment_consensus_accepted &&
                   pnpOutlier->segment_consensus_reason ==
                       "pnp_consensus_outlier",
               "inconsistent PnP pose was not isolated from segment consensus") && ok;
    ok = Check(pnpResult.poses.size() == pnpArchive.Frames().size() &&
                   pnpResult.poses[1].resolved,
               "consistent PnP anchors did not resolve the intervening frame") && ok;
    if (pnpFirst && pnpSecond && pnpThird && pnpResult.poses.size() == 5) {
        const Eigen::Vector3f firstTranslation =
            pnpFirst->map_from_local.translation;
        const Eigen::Vector3f secondTranslation =
            pnpSecond->map_from_local.translation;
        const Eigen::Vector3f thirdTranslation =
            pnpThird->map_from_local.translation;
        const Eigen::Vector3f middleTranslation =
            pnpResult.poses[1].map_from_local.translation;
        const float nearestAnchorDistance = std::min(
            (middleTranslation - firstTranslation).norm(),
            std::min((middleTranslation - secondTranslation).norm(),
                     (middleTranslation - thirdTranslation).norm()));
        const Eigen::Vector3f oldInterpolatedTranslation =
            0.5f * (firstTranslation + secondTranslation);
        ok = Check((firstTranslation - secondTranslation).norm() > 0.12f &&
                       nearestAnchorDistance < 0.03f &&
                       (middleTranslation - oldInterpolatedTranslation).norm() >
                           0.06f,
                   "unlocalized frame was interpolated between PnP anchors") && ok;
    }

    // Weak but solved PnP hypotheses must remain unavailable on their own,
    // then become usable only when the segment-wide scale, dominant-cluster,
    // temporal-span, and metric-pose audits agree across multiple frames.
    auto MakeTentativePnpFrame = [&](int frameIndex, float localCenterX) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 70.0 + 0.1 * frameIndex;
        frame.map_id = 94;
        frame.coordinate_revision = 1;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(-localCenterX, 0.0f, 0.0f));
        const float mapFromLocalX = 0.25f;
        for (std::size_t i = 0; i < pnpReferenceMap.Features().size(); ++i) {
            const Eigen::Vector3f localPoint =
                pnpReferenceMap.Features()[i].position -
                Eigen::Vector3f(mapFromLocalX, 0.0f, 0.0f);
            const Eigen::Vector3f cameraPoint = localPoint -
                Eigen::Vector3f(localCenterX, 0.0f, 0.0f);
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(2000 + i);
            feature.descriptor = pnpDescriptors[i].clone();
            feature.local_position = localPoint;
            feature.has_local_position = true;
            feature.pixel = Eigen::Vector2f(
                pnpCamera.fx * cameraPoint.x() / cameraPoint.z() +
                    pnpCamera.cx,
                pnpCamera.fy * cameraPoint.y() / cameraPoint.z() +
                    pnpCamera.cy);
            // Keep 24/32 correspondences geometrically sound so the pose is
            // solvable, but below the strict 0.80 per-frame ratio used below.
            if (i >= 24) feature.pixel.x() += 80.0f;
            frame.features.push_back(std::move(feature));
        }
        return frame;
    };
    ORB_SLAM3::ExplorationSubmap tentativePnpArchive;
    for (const auto& item : std::vector<std::pair<int, float>>{
             {700, 0.0f}, {702, 0.4f}, {704, 0.8f}}) {
        ok = Check(tentativePnpArchive.AddFrame(
                       MakeTentativePnpFrame(item.first, item.second),
                       &error),
                   "tentative PnP archive setup failed") && ok;
    }
    ORB_SLAM3::RetroactiveSubmapConfig tentativePnpConfig = pnpConfig;
    tentativePnpConfig.pose_anchor_minimum_local_baseline_m = 0.1f;
    tentativePnpConfig.historical_relocalization
        .pnp_minimum_inlier_ratio = 0.80f;
    tentativePnpConfig.historical_relocalization
        .pnp_tentative_minimum_inlier_ratio = 0.25f;
    tentativePnpConfig.historical_relocalization
        .pnp_tentative_minimum_spatial_coverage = 0.01f;
    tentativePnpConfig.historical_relocalization
        .pnp_scale_minimum_local_baseline_m = 0.1f;
    tentativePnpConfig.historical_relocalization
        .pnp_scale_minimum_map_baseline_m = 0.1f;
    ORB_SLAM3::HistoricalAnchorCandidateVector tentativeCandidates;
    ORB_SLAM3::HistoricalRelocalizationReport tentativeReport;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   RelocalizeHistoricalFrames(
                       tentativePnpArchive, pnpReferenceMap,
                       tentativePnpConfig.historical_relocalization,
                       &tentativeCandidates, &tentativeReport, &error,
                       &pnpCamera, &pnpKeyframeIndex),
               "tentative PnP candidate collection failed") && ok;
    bool candidatesRemainUnaccepted = tentativeCandidates.size() == 3 &&
        tentativeReport.tentative == 3 && tentativeReport.accepted == 0;
    for (const auto& candidate : tentativeCandidates) {
        candidatesRemainUnaccepted = candidatesRemainUnaccepted &&
            !candidate.accepted && candidate.pnp_tentative &&
            candidate.pnp_hypothesis_valid && candidate.pnp_based &&
            candidate.pnp_map_from_local.IsFinite() &&
            candidate.pnp_rejection_reason.find("low_inlier_ratio") !=
                std::string::npos;
    }
    ok = Check(candidatesRemainUnaccepted,
               "weak PnP hypotheses bypassed the segment-consensus gate") && ok;

    ORB_SLAM3::RetroactiveSubmapResult tentativePnpResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   tentativePnpArchive, tentativePnpConfig,
                   &tentativePnpResult, &pnpReferenceMap, &error,
                   &pnpCamera, &pnpKeyframeIndex),
               "tentative PnP segment registration failed") && ok;
    bool tentativeAnchorsConfirmed =
        tentativePnpResult.report.historical_tentative == 3 &&
        tentativePnpResult.report.historical_tentative_confirmed == 3 &&
        tentativePnpResult.report.historical_accepted == 3 &&
        tentativePnpResult.report.historical_anchored_segments == 1 &&
        tentativePnpResult.poses.size() == 3;
    for (const auto& candidate : tentativePnpResult.historical_candidates) {
        tentativeAnchorsConfirmed = tentativeAnchorsConfirmed &&
            candidate.accepted && candidate.pnp_tentative &&
            candidate.exact_pose_consensus_accepted &&
            candidate.segment_consensus_accepted &&
            !candidate.pnp_inlier_feature_indices.empty() &&
            candidate.pnp_consensus_support == 3 &&
            candidate.pnp_consensus_unique_features > 0 &&
            (candidate.segment_consensus_reason ==
                 "dominant_pnp_cluster_confirmed_tentative" ||
             candidate.segment_consensus_reason ==
                 "map_pose_anchor_consensus");
    }
    ok = Check(tentativeAnchorsConfirmed,
               "consistent weak PnP hypotheses were not promoted after audit") && ok;

    // Frame-level consensus may recover only the frames that produced PnP
    // measurements when a short, non-metric segment cannot validate scale.
    // Such poses remain out of the segment transform and map-update path.
    auto MakeFrameOnlyTentative = [&](int frameIndex, float localCenterX,
                                      bool withPnpFeatures) {
        ORB_SLAM3::ExplorationSubmapFrame frame = MakeTentativePnpFrame(
            frameIndex, localCenterX);
        frame.metric_ready = false;
        for (auto& feature : frame.features) {
            feature.has_local_position = false;
        }
        if (!withPnpFeatures) frame.features.clear();
        return frame;
    };
    ORB_SLAM3::ExplorationSubmap frameOnlyArchive;
    for (const auto& item : std::vector<std::tuple<int, float, bool>>{
             {800, 0.0f, true}, {801, 0.2f, false},
             {802, 0.4f, true}, {803, 0.6f, false},
             {804, 0.8f, true}}) {
        ok = Check(frameOnlyArchive.AddFrame(
                       MakeFrameOnlyTentative(
                           std::get<0>(item), std::get<1>(item),
                           std::get<2>(item)),
                       &error),
                   "frame-only tentative archive setup failed") && ok;
    }
    ORB_SLAM3::RetroactiveSubmapConfig frameOnlyConfig = tentativePnpConfig;
    frameOnlyConfig.temporal_bridge_enabled = false;
    frameOnlyConfig.global_pose_graph_refinement = false;
    frameOnlyConfig.frame_motion_refinement = false;
    frameOnlyConfig.historical_relocalization
        .pnp_scale_minimum_local_baseline_m = 1.0f;
    ORB_SLAM3::RetroactiveSubmapResult frameOnlyResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   frameOnlyArchive, frameOnlyConfig, &frameOnlyResult,
                   &pnpReferenceMap, &error, &pnpCamera,
                   &pnpKeyframeIndex),
               "non-metric frame-only tentative registration failed") && ok;
    bool exactFramesOnly = frameOnlyResult.poses.size() == 5 &&
        frameOnlyResult.report.historical_tentative == 3 &&
        frameOnlyResult.report.historical_tentative_confirmed == 3 &&
        frameOnlyResult.report.historical_tentative_segment_confirmed == 0 &&
        frameOnlyResult.report.historical_accepted == 3 &&
        frameOnlyResult.report.historical_anchored_segments == 0 &&
        frameOnlyResult.report.resolved_frames == 3 &&
        frameOnlyResult.poses[0].resolved &&
        !frameOnlyResult.poses[1].resolved &&
        frameOnlyResult.poses[2].resolved &&
        !frameOnlyResult.poses[3].resolved &&
        frameOnlyResult.poses[4].resolved &&
        frameOnlyResult.poses[0].historical_pnp_consensus &&
        !frameOnlyResult.poses[1].historical_pnp_consensus;
    for (const auto& candidate : frameOnlyResult.historical_candidates) {
        if (!candidate.pnp_tentative) continue;
        exactFramesOnly = exactFramesOnly && candidate.accepted &&
            candidate.pnp_tentative &&
            candidate.exact_pose_consensus_accepted &&
            !candidate.segment_consensus_accepted &&
            candidate.pnp_segment_audit_reason == "pnp_scale_unobservable";
    }
    ok = Check(exactFramesOnly,
               "weak PnP consensus propagated into an unverified segment") && ok;
    ORB_SLAM3::VisualFeatureObservationVector frameOnlyObservations;
    ORB_SLAM3::RetroactiveObservationReport frameOnlyObservationReport;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   BuildRetroactiveObservations(
                       frameOnlyArchive, frameOnlyResult,
                       &frameOnlyObservations,
                       &frameOnlyObservationReport, false, &error) &&
                   frameOnlyObservations.empty(),
               "frame-only tentative poses entered retroactive map updates") && ok;

    ORB_SLAM3::ExplorationSubmap underSupportedArchive;
    ok = Check(underSupportedArchive.AddFrame(
                   MakeFrameOnlyTentative(900, 0.0f, true), &error) &&
                   underSupportedArchive.AddFrame(
                       MakeFrameOnlyTentative(902, 0.4f, true), &error),
               "under-supported tentative archive setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult underSupportedResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   underSupportedArchive, frameOnlyConfig,
                   &underSupportedResult, &pnpReferenceMap, &error,
                   &pnpCamera, &pnpKeyframeIndex),
               "under-supported tentative registration failed") && ok;
    bool underSupportedRejected =
        underSupportedResult.report.historical_tentative == 2 &&
        underSupportedResult.report.historical_tentative_confirmed == 0 &&
        underSupportedResult.report.historical_accepted == 0 &&
        underSupportedResult.report.resolved_frames == 0;
    for (const auto& candidate : underSupportedResult.historical_candidates) {
        underSupportedRejected = underSupportedRejected &&
            candidate.pnp_tentative && !candidate.accepted &&
            !candidate.exact_pose_consensus_accepted &&
            !candidate.segment_consensus_accepted;
    }
    ok = Check(underSupportedRejected,
               "under-supported tentative PnP poses were accepted") && ok;

    // A descriptor-only 3-D fit can recover the exact frame that supplied
    // the measurement, but one such fit cannot promote its local segment.
    // The exact-frame result remains provisional and cannot update the map.
    ORB_SLAM3::RetroactiveSubmapConfig descriptorConfig;
    descriptorConfig.temporal_bridge_enabled = false;
    descriptorConfig.global_pose_graph_refinement = false;
    descriptorConfig.frame_motion_refinement = false;
    descriptorConfig.historical_relocalization.use_reference_pnp = false;
    auto MakeDescriptorFrame = [&](int frameIndex, bool withFeatures,
                                   std::size_t featureCount) {
        ORB_SLAM3::ExplorationSubmapFrame frame = MakePnpFrame(
            frameIndex, 0.0f, withFeatures);
        frame.map_id = 96;
        if (frame.features.size() > featureCount) {
            frame.features.resize(featureCount);
        }
        return frame;
    };
    ORB_SLAM3::ExplorationSubmap weakDescriptorArchive;
    ORB_SLAM3::ExplorationSubmapFrame weakDescriptorFrame =
        MakeDescriptorFrame(900, true, 14);
    weakDescriptorFrame.map_update_eligible = true;
    ORB_SLAM3::LocalVisualFeatureObservation weakDescriptorObservation;
    weakDescriptorObservation.local_position = Eigen::Vector3f(1.0f, 0.0f, 2.0f);
    weakDescriptorObservation.local_camera_center = Eigen::Vector3f::Zero();
    weakDescriptorObservation.pixel = Eigen::Vector2f(100.0f, 120.0f);
    weakDescriptorObservation.local_from_camera_rotation =
        Eigen::Matrix3f::Identity();
    weakDescriptorObservation.descriptor = Descriptor(77);
    weakDescriptorObservation.frame_index = 900;
    weakDescriptorObservation.timestamp = weakDescriptorFrame.timestamp;
    weakDescriptorObservation.track_id = 7001;
    weakDescriptorObservation.triangulation_observations = 3;
    weakDescriptorObservation.has_camera_center = true;
    weakDescriptorObservation.has_projection_geometry = true;
    weakDescriptorObservation.geometry_source =
        ORB_SLAM3::VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
    weakDescriptorFrame.observations.push_back(
        std::move(weakDescriptorObservation));
    ok = Check(weakDescriptorArchive.AddFrame(
                   std::move(weakDescriptorFrame), &error),
               "weak descriptor anchor frame setup failed") && ok;
    ok = Check(weakDescriptorArchive.AddFrame(
                   MakeDescriptorFrame(901, false, 0), &error),
               "weak descriptor neighbor frame setup failed") && ok;
    ok = Check(weakDescriptorArchive.AddFrame(
                   MakeDescriptorFrame(902, false, 0), &error),
               "weak descriptor segment tail setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult weakDescriptorResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   weakDescriptorArchive, descriptorConfig,
                   &weakDescriptorResult, &pnpReferenceMap, &error),
               "weak descriptor historical registration failed") && ok;
    const auto DescriptorCandidateAtSlot = [](
            const ORB_SLAM3::RetroactiveSubmapResult& result,
            std::size_t slot)
            -> const ORB_SLAM3::HistoricalAnchorCandidate* {
        for (const auto& candidate : result.historical_candidates) {
            if (candidate.frame_slot == slot) return &candidate;
        }
        return nullptr;
    };
    const auto* weakDescriptor = DescriptorCandidateAtSlot(
        weakDescriptorResult, 0);
    ok = Check(weakDescriptor && weakDescriptor->accepted &&
                   weakDescriptor->inliers == 14 &&
                   !weakDescriptor->segment_consensus_accepted &&
                   weakDescriptor->segment_consensus_reason ==
                       "insufficient_descriptor_segment_consensus" &&
                   weakDescriptorResult.report.historical_anchored_segments == 0 &&
                   weakDescriptorResult.report.resolved_frames == 1 &&
                   weakDescriptorResult.poses.size() == 3 &&
                   weakDescriptorResult.poses[0].resolved &&
                   !weakDescriptorResult.poses[0].stable_anchor &&
                   weakDescriptorResult.poses[0].reason ==
                       "provisional_historical_descriptor_anchor" &&
                   !weakDescriptorResult.poses[1].resolved &&
                   !weakDescriptorResult.poses[2].resolved,
               "one weak descriptor fit incorrectly anchored its whole segment") && ok;

    ORB_SLAM3::VisualFeatureObservationVector weakDescriptorObservations;
    ORB_SLAM3::RetroactiveObservationReport weakDescriptorConversionReport;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   BuildRetroactiveObservations(
                       weakDescriptorArchive, weakDescriptorResult,
                       &weakDescriptorObservations,
                       &weakDescriptorConversionReport, true, &error),
               "provisional descriptor conversion failed") && ok;
    ok = Check(weakDescriptorObservations.empty() &&
                   weakDescriptorConversionReport.resolved_frames == 1 &&
                   weakDescriptorConversionReport.skipped_provisional_frames == 1 &&
                   weakDescriptorConversionReport.skipped_ineligible_frames == 0,
               "exact descriptor pose became persistent-map evidence") && ok;

    ORB_SLAM3::ExplorationSubmap multiDescriptorArchive;
    for (int slot = 0; slot < 3; ++slot) {
        ok = Check(multiDescriptorArchive.AddFrame(
                       MakeDescriptorFrame(910 + slot, true, 14), &error),
                   "multi-frame descriptor anchor setup failed") && ok;
    }
    ORB_SLAM3::RetroactiveSubmapResult multiDescriptorResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   multiDescriptorArchive, descriptorConfig,
                   &multiDescriptorResult, &pnpReferenceMap, &error),
               "multi-frame descriptor historical registration failed") && ok;
    bool descriptorConsensusAccepted = true;
    for (std::size_t slot = 0; slot < 3; ++slot) {
        const auto* candidate = DescriptorCandidateAtSlot(
            multiDescriptorResult, slot);
        descriptorConsensusAccepted = descriptorConsensusAccepted && candidate &&
            candidate->accepted && !candidate->pnp_based &&
            candidate->segment_consensus_accepted &&
            candidate->segment_consensus_reason == "descriptor_consensus";
    }
    ok = Check(descriptorConsensusAccepted &&
                   multiDescriptorResult.report.historical_anchored_segments == 1 &&
                   multiDescriptorResult.report.resolved_frames == 3,
               "consistent descriptor anchors did not promote their segment") && ok;

    ORB_SLAM3::ExplorationSubmap clusteredDescriptorArchive;
    for (int slot = 0; slot < 3; ++slot) {
        ok = Check(clusteredDescriptorArchive.AddFrame(
                       MakeDescriptorFrame(913 + slot, true, 14), &error),
                   "clustered descriptor anchor setup failed") && ok;
    }
    ok = Check(clusteredDescriptorArchive.AddFrame(
                   MakeDescriptorFrame(1091, false, 0), &error),
               "long descriptor segment tail setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult clusteredDescriptorResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   clusteredDescriptorArchive, descriptorConfig,
                   &clusteredDescriptorResult, &pnpReferenceMap, &error),
               "clustered descriptor registration failed") && ok;
    bool clusteredDescriptorRejected = true;
    for (std::size_t slot = 0; slot < 3; ++slot) {
        const auto* candidate = DescriptorCandidateAtSlot(
            clusteredDescriptorResult, slot);
        clusteredDescriptorRejected = clusteredDescriptorRejected && candidate &&
            candidate->accepted && !candidate->segment_consensus_accepted &&
            candidate->segment_consensus_reason ==
                "insufficient_descriptor_segment_consensus";
    }
    ok = Check(clusteredDescriptorRejected &&
                   clusteredDescriptorResult.report.historical_anchored_segments == 0 &&
                   clusteredDescriptorResult.report.resolved_frames == 3 &&
                   clusteredDescriptorResult.poses.size() == 4 &&
                   clusteredDescriptorResult.poses[0].resolved &&
                   clusteredDescriptorResult.poses[1].resolved &&
                   clusteredDescriptorResult.poses[2].resolved &&
                   !clusteredDescriptorResult.poses[3].resolved,
               "clustered descriptor anchors propagated across a long drifting segment") && ok;

    // The reference-map fit may estimate scale while VIO is still
    // non-metric. Once the segment is metric-ready, the same scaled geometry
    // must not shrink the final trajectory through a Sim(3) anchor.
    const auto AddDirectScaleReferenceFrame = [&referenceMap, &error](
            ORB_SLAM3::ExplorationSubmap* archive, int frameIndex,
            bool metricReady) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 100.0 + 0.1 * frameIndex;
        frame.map_id = 97;
        frame.coordinate_revision = 1;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = metricReady;
        frame.camera_from_local = Sophus::SE3f();
        for (std::size_t i = 0; i < referenceMap.Features().size(); ++i) {
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(1300 + i);
            feature.descriptor = Descriptor(static_cast<int>(i) + 1);
            feature.has_local_position = true;
            feature.local_position = 0.75f * referenceMap.Features()[i].position;
            frame.features.push_back(std::move(feature));
        }
        return archive->AddFrame(std::move(frame), &error);
    };
    ORB_SLAM3::ExplorationSubmap nonMetricDirectScaleArchive;
    ok = Check(AddDirectScaleReferenceFrame(
                   &nonMetricDirectScaleArchive, 930, false),
               "non-metric scale fixture setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapConfig directScaleConfig;
    directScaleConfig.minimum_shared_features = 6;
    directScaleConfig.minimum_anchor_features = 6;
    directScaleConfig.minimum_reference_map_anchor_inliers = 8;
    directScaleConfig.historical_relocalization_enabled = false;
    directScaleConfig.temporal_bridge_enabled = false;
    directScaleConfig.global_pose_graph_refinement = false;
    directScaleConfig.frame_motion_refinement = false;
    ORB_SLAM3::RetroactiveSubmapResult nonMetricDirectScaleResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   nonMetricDirectScaleArchive, directScaleConfig,
                   &nonMetricDirectScaleResult,
                   &referenceMap, &error),
               "non-metric reference-scale registration failed") && ok;
    ok = Check(nonMetricDirectScaleResult.report.resolved_frames == 1 &&
                   nonMetricDirectScaleResult.transforms.size() == 1 &&
                   std::abs(nonMetricDirectScaleResult.transforms[0]
                                .map_from_segment.scale - 4.0f / 3.0f) < 0.05f,
               "non-metric reference fit did not recover its scale") && ok;

    ORB_SLAM3::ExplorationSubmap metricDirectScaleArchive;
    ok = Check(AddDirectScaleReferenceFrame(
                   &metricDirectScaleArchive, 931, true),
               "metric scale fixture setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult metricDirectScaleResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   metricDirectScaleArchive, directScaleConfig,
                   &metricDirectScaleResult,
                   &referenceMap, &error),
               "metric reference-scale registration failed") && ok;
    ok = Check(metricDirectScaleResult.report.resolved_frames == 0 &&
                   metricDirectScaleResult.transforms.size() == 1 &&
                   metricDirectScaleResult.transforms[0].status ==
                       ORB_SLAM3::RetroactiveSegmentStatus::UNRESOLVED,
               "metric segment accepted an inconsistent Sim(3) reference fit") && ok;

    // The keyframe sidecar records the immutable feature prefix. Appended
    // landmarks with plausible descriptors must be removed before historical
    // descriptor matching, so they cannot validate themselves as a PnP map.
    ORB_SLAM3::VisualFeatureVector suffixMapFeatures;
    std::vector<cv::Mat> suffixMapDescriptors;
    for (int i = 0; i < 64; ++i) {
        ORB_SLAM3::VisualFeature feature;
        const bool appended = i >= 32;
        const int descriptorSeed = appended ? 1000 + i : 200 + i;
        feature.position = Eigen::Vector3f(
            (static_cast<float>(i % 8) - 3.5f) * 0.30f,
            (static_cast<float>(i / 8) - 3.5f) * 0.20f,
            3.5f + 0.15f * static_cast<float>(i % 7));
        feature.descriptor = PnPDescriptor(descriptorSeed);
        feature.observations = 3;
        feature.globally_verified = false;
        suffixMapDescriptors.push_back(feature.descriptor.clone());
        suffixMapFeatures.push_back(std::move(feature));
    }
    ORB_SLAM3::VisualFeatureMap suffixReferenceMap;
    ok = Check(suffixReferenceMap.SetFeatures(
                   std::move(suffixMapFeatures), &error),
               "suffix PnP reference map setup failed") && ok;
    ORB_SLAM3::VisualKeyframeRecord suffixKeyframe;
    suffixKeyframe.keyframe_id = 2;
    suffixKeyframe.timestamp = 0.0;
    suffixKeyframe.camera_center = Eigen::Vector3f::Zero();
    suffixKeyframe.descriptors = cv::Mat(64, 32, CV_8U);
    for (std::size_t i = 0; i < suffixMapDescriptors.size(); ++i) {
        suffixMapDescriptors[i].copyTo(suffixKeyframe.descriptors.row(
            static_cast<int>(i)));
        suffixKeyframe.feature_indices.push_back(static_cast<uint32_t>(i));
    }
    ORB_SLAM3::VisualKeyframeRecordVector suffixKeyframes;
    suffixKeyframes.push_back(std::move(suffixKeyframe));
    ORB_SLAM3::VisualKeyframeIndex suffixKeyframeIndex;
    ok = Check(suffixKeyframeIndex.SetRecords(
                   std::move(suffixKeyframes), suffixReferenceMap.Size(),
                   &error,
                   suffixReferenceMap.PrefixFingerprint(
                       suffixReferenceMap.Size()),
                   32),
               "suffix PnP keyframe index setup failed") && ok;
    ORB_SLAM3::ExplorationSubmap suffixArchive;
    ORB_SLAM3::ExplorationSubmapFrame suffixOnlyFrame;
    suffixOnlyFrame.frame_index = 500;
    suffixOnlyFrame.timestamp = 50.0;
    suffixOnlyFrame.map_id = 92;
    suffixOnlyFrame.coordinate_revision = 1;
    suffixOnlyFrame.bridge_generation = 1;
    suffixOnlyFrame.pose_valid = true;
    suffixOnlyFrame.metric_ready = true;
    suffixOnlyFrame.camera_from_local = Sophus::SE3f();
    for (std::size_t i = 32; i < suffixMapDescriptors.size(); ++i) {
        const Eigen::Vector3f point =
            suffixReferenceMap.Features()[i].position;
        ORB_SLAM3::ExplorationSubmapFeature feature;
        feature.descriptor = suffixMapDescriptors[i].clone();
        feature.pixel = Eigen::Vector2f(
            pnpCamera.fx * point.x() / point.z() + pnpCamera.cx,
            pnpCamera.fy * point.y() / point.z() + pnpCamera.cy);
        // Deliberately omit local MapPoint geometry: only the historical PnP
        // path could otherwise turn these suffix descriptors into an anchor.
        suffixOnlyFrame.features.push_back(std::move(feature));
    }
    ok = Check(suffixArchive.AddFrame(std::move(suffixOnlyFrame), &error),
               "suffix-only PnP archive setup failed") && ok;
    ORB_SLAM3::HistoricalAnchorCandidateVector suffixCandidates;
    ORB_SLAM3::HistoricalRelocalizationReport suffixReport;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::
                   RelocalizeHistoricalFrames(
                       suffixArchive, suffixReferenceMap,
                       pnpConfig.historical_relocalization,
                       &suffixCandidates, &suffixReport, &error,
                       &pnpCamera, &suffixKeyframeIndex),
               "suffix-only historical relocalization failed") && ok;
    ok = Check(suffixCandidates.size() == 1 &&
                   !suffixCandidates.front().accepted &&
                   suffixCandidates.front().descriptor_matches < 20,
               "unverified appended descriptors entered historical PnP matching") && ok;

    // Segment scale is not observable from one PnP pose. For a non-metric
    // local trajectory, several independent camera centres can recover the
    // Sim(3) scale. The same centre measurements marked metric-ready must keep
    // scale fixed at one and therefore cannot validate this inconsistent
    // whole-segment transform.
    ORB_SLAM3::VisualFeatureVector scaleReferenceFeatures;
    std::vector<cv::Mat> scaleDescriptors;
    for (std::size_t i = 0; i < pnpDescriptors.size(); ++i) {
        ORB_SLAM3::VisualFeature feature;
        feature.position = Eigen::Vector3f(
            1.0f + (static_cast<float>(i % 8) - 3.5f) * 0.80f,
            1.0f + (static_cast<float>(i / 8) - 1.5f) * 1.40f,
            12.0f + 0.40f * static_cast<float>(i % 5));
        feature.descriptor = pnpDescriptors[i].clone();
        feature.observations = 4;
        scaleDescriptors.push_back(feature.descriptor.clone());
        scaleReferenceFeatures.push_back(std::move(feature));
    }
    ORB_SLAM3::VisualFeatureMap scaleReferenceMap;
    ok = Check(scaleReferenceMap.SetFeatures(
                   std::move(scaleReferenceFeatures), &error),
               "scale PnP reference map setup failed") && ok;
    ORB_SLAM3::VisualKeyframeRecord scaleKeyframe;
    scaleKeyframe.keyframe_id = 3;
    scaleKeyframe.timestamp = 0.0;
    scaleKeyframe.camera_center = Eigen::Vector3f::Zero();
    scaleKeyframe.descriptors = cv::Mat(
        static_cast<int>(scaleDescriptors.size()), 32, CV_8U);
    for (std::size_t i = 0; i < scaleDescriptors.size(); ++i) {
        scaleDescriptors[i].copyTo(scaleKeyframe.descriptors.row(
            static_cast<int>(i)));
        scaleKeyframe.feature_indices.push_back(static_cast<uint32_t>(i));
    }
    ORB_SLAM3::VisualKeyframeRecordVector scaleKeyframes;
    scaleKeyframes.push_back(std::move(scaleKeyframe));
    ORB_SLAM3::VisualKeyframeIndex scaleKeyframeIndex;
    ok = Check(scaleKeyframeIndex.SetRecords(
                   std::move(scaleKeyframes), scaleReferenceMap.Size(),
                   &error,
                   scaleReferenceMap.PrefixFingerprint(
                       scaleReferenceMap.Size()),
                   scaleReferenceMap.Size()),
               "scale PnP keyframe index setup failed") && ok;

    auto MakeCenterPnpFrame = [&](int frameIndex,
                                  const Eigen::Vector3f& localCenter,
                                  const Eigen::Vector3f& mapCenter,
                                  bool metricReady, bool withFeatures) {
        ORB_SLAM3::ExplorationSubmapFrame frame;
        frame.frame_index = frameIndex;
        frame.timestamp = 60.0 + 0.1 * frameIndex;
        frame.map_id = 95;
        frame.coordinate_revision = 1;
        frame.bridge_generation = 1;
        frame.pose_valid = true;
        frame.metric_ready = metricReady;
        frame.camera_from_local = Sophus::SE3f(
            Eigen::Matrix3f::Identity(), -localCenter);
        if (!withFeatures) return frame;
        for (std::size_t i = 0;
             i < scaleReferenceMap.Features().size(); ++i) {
            const Eigen::Vector3f& point =
                scaleReferenceMap.Features()[i].position;
            ORB_SLAM3::ExplorationSubmapFeature feature;
            feature.track_id = static_cast<uint64_t>(3000 + i);
            feature.descriptor = scaleDescriptors[i].clone();
            feature.pixel = Eigen::Vector2f(
                pnpCamera.fx * (point.x() - mapCenter.x()) / point.z() +
                    pnpCamera.cx,
                pnpCamera.fy * (point.y() - mapCenter.y()) / point.z() +
                    pnpCamera.cy);
            // The scale estimator should depend on camera-centre motion, not
            // on a pooled local MapPoint fit that could independently anchor
            // the segment.
            frame.features.push_back(std::move(feature));
        }
        return frame;
    };
    const Eigen::Vector3f localCenters[] = {
        Eigen::Vector3f(0.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.5f, 0.5f, 0.0f),
        Eigen::Vector3f(1.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.0f, 1.0f, 0.0f),
        Eigen::Vector3f(1.0f, 1.0f, 0.0f)};
    const Eigen::Vector3f scaledMapCenters[] = {
        Eigen::Vector3f(0.0f, 0.0f, 0.0f),
        Eigen::Vector3f(1.0f, 1.0f, 0.0f),
        Eigen::Vector3f(2.0f, 0.0f, 0.0f),
        Eigen::Vector3f(0.0f, 2.0f, 0.0f),
        Eigen::Vector3f(2.0f, 2.0f, 0.0f)};
    auto MakeScaleArchive = [&](bool metricReady) {
        ORB_SLAM3::ExplorationSubmap archive;
        for (std::size_t slot = 0; slot < 5; ++slot) {
            const bool withPnp = slot != 1;
            archive.AddFrame(MakeCenterPnpFrame(
                600 + static_cast<int>(slot), localCenters[slot],
                scaledMapCenters[slot], metricReady, withPnp));
        }
        return archive;
    };
    ORB_SLAM3::RetroactiveSubmapConfig scaleConfig;
    scaleConfig.temporal_bridge_enabled = false;
    scaleConfig.global_pose_graph_refinement = false;
    scaleConfig.frame_motion_refinement = false;
    scaleConfig.historical_relocalization.minimum_matches = 20;
    scaleConfig.historical_relocalization.minimum_consistent_pnp_anchors = 3;
    scaleConfig.historical_relocalization.pnp_minimum_inliers = 20;
    scaleConfig.historical_relocalization.pnp_minimum_inlier_ratio = 0.45f;
    scaleConfig.historical_relocalization.pnp_maximum_rmse_px = 3.0f;
    ORB_SLAM3::ExplorationSubmap nonmetricScaleArchive =
        MakeScaleArchive(false);
    ORB_SLAM3::RetroactiveSubmapResult nonmetricScaleResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   nonmetricScaleArchive, scaleConfig,
                   &nonmetricScaleResult, &scaleReferenceMap, &error,
                   &pnpCamera, &scaleKeyframeIndex),
               "non-metric PnP scale registration failed") && ok;
    const auto ScaleCandidateAtSlot = [](
            const ORB_SLAM3::RetroactiveSubmapResult& result,
            std::size_t slot)
            -> const ORB_SLAM3::HistoricalAnchorCandidate* {
        for (const auto& candidate : result.historical_candidates) {
            if (candidate.frame_slot == slot) return &candidate;
        }
        return nullptr;
    };
    bool nonmetricAnchorsAccepted = true;
    for (const std::size_t slot : {0u, 2u, 3u, 4u}) {
        const auto* candidate = ScaleCandidateAtSlot(
            nonmetricScaleResult, slot);
        nonmetricAnchorsAccepted = nonmetricAnchorsAccepted && candidate &&
            candidate->accepted && candidate->pnp_based &&
            candidate->segment_consensus_accepted &&
            std::abs(candidate->segment_scale - 2.0f) < 0.05f &&
            std::abs(candidate->map_from_local.scale - 1.0f) < 1e-4f;
    }
    ok = Check(nonmetricAnchorsAccepted &&
                   nonmetricScaleResult.report.historical_anchored_segments ==
                       1,
               "non-metric PnP anchors did not establish a scale-2 segment") && ok;
    ok = Check(nonmetricScaleResult.poses.size() == 5 &&
                   nonmetricScaleResult.poses[1].resolved &&
                   std::abs(nonmetricScaleResult.poses[1].map_from_local.scale -
                            2.0f) < 0.05f &&
                   (nonmetricScaleResult.poses[1].map_from_local.MapPoint(
                        localCenters[1]) - scaledMapCenters[1]).norm() < 0.10f,
               "scale-2 consensus was not applied to the intervening frame") && ok;

    ORB_SLAM3::ExplorationSubmap metricScaleArchive = MakeScaleArchive(true);
    ORB_SLAM3::RetroactiveSubmapResult metricScaleResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   metricScaleArchive, scaleConfig, &metricScaleResult,
                   &scaleReferenceMap, &error, &pnpCamera,
                   &scaleKeyframeIndex),
               "metric-ready PnP scale registration failed") && ok;
    bool metricAnchorsStayAtUnitScale = true;
    for (const std::size_t slot : {0u, 2u, 3u, 4u}) {
        const auto* candidate = ScaleCandidateAtSlot(metricScaleResult, slot);
        metricAnchorsStayAtUnitScale = metricAnchorsStayAtUnitScale &&
            candidate && candidate->accepted && candidate->pnp_based &&
            !candidate->segment_consensus_accepted &&
            std::abs(candidate->map_from_local.scale - 1.0f) < 1e-4f &&
            std::abs(candidate->segment_scale - 1.0f) < 1e-4f;
    }
    ok = Check(metricAnchorsStayAtUnitScale &&
                   metricScaleResult.report.historical_anchored_segments == 0 &&
                   metricScaleResult.poses.size() == 5 &&
                   !metricScaleResult.poses[1].resolved,
               "metric-ready PnP segment did not lock scale to one") && ok;

    // One strong PnP frame remains useful at its exact timestamp, but cannot
    // place its unlocalized neighbor in the global map.
    ORB_SLAM3::ExplorationSubmap singlePnpArchive;
    ok = Check(singlePnpArchive.AddFrame(MakeCenterPnpFrame(
                   700, Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(),
                   false, true), &error),
               "single PnP anchor setup failed") && ok;
    ok = Check(singlePnpArchive.AddFrame(MakeCenterPnpFrame(
                   701, Eigen::Vector3f(0.5f, 0.0f, 0.0f),
                   Eigen::Vector3f(1.0f, 0.0f, 0.0f), false, false), &error),
               "single PnP unlocalized neighbor setup failed") && ok;
    ORB_SLAM3::RetroactiveSubmapResult singlePnpResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   singlePnpArchive, scaleConfig, &singlePnpResult,
                   &scaleReferenceMap, &error, &pnpCamera,
                   &scaleKeyframeIndex),
               "single-anchor historical PnP registration failed") && ok;
    const auto* singlePnpCandidate = ScaleCandidateAtSlot(singlePnpResult, 0);
    ok = Check(singlePnpCandidate && singlePnpCandidate->accepted &&
                   !singlePnpCandidate->segment_consensus_accepted &&
                   singlePnpResult.poses.size() == 2 &&
                   singlePnpResult.poses[0].resolved &&
                   !singlePnpResult.poses[1].resolved &&
                   singlePnpResult.report.historical_anchored_segments == 0,
               "one PnP frame incorrectly propagated its segment transform") && ok;

    // Two equally supported, mutually incompatible pose clusters must not
    // choose a winner for the whole segment. Exact PnP poses still remain at
    // all six accepted image frames for trajectory reporting.
    ORB_SLAM3::ExplorationSubmap conflictingClustersArchive;
    for (int slot = 0; slot < 7; ++slot) {
        const bool withPnp = slot < 6;
        const Eigen::Vector3f mapCenter = slot < 3
            ? Eigen::Vector3f::Zero()
            : Eigen::Vector3f(2.0f, 0.0f, 0.0f);
        conflictingClustersArchive.AddFrame(MakeCenterPnpFrame(
            800 + slot, Eigen::Vector3f::Zero(), mapCenter, true, withPnp));
    }
    ORB_SLAM3::RetroactiveSubmapResult conflictingClustersResult;
    ok = Check(ORB_SLAM3::RetroactiveSubmapRegistration::Register(
                   conflictingClustersArchive, scaleConfig,
                   &conflictingClustersResult, &scaleReferenceMap, &error,
                   &pnpCamera, &scaleKeyframeIndex),
               "conflicting historical PnP clusters registration failed") && ok;
    bool exactClusterPosesRetained = true;
    bool ambiguousConsensusReported = true;
    for (std::size_t slot = 0; slot < 6; ++slot) {
        const auto* candidate = ScaleCandidateAtSlot(
            conflictingClustersResult, slot);
        exactClusterPosesRetained = exactClusterPosesRetained && candidate &&
            candidate->accepted && candidate->pnp_based &&
            conflictingClustersResult.poses.size() > slot &&
            conflictingClustersResult.poses[slot].resolved &&
            conflictingClustersResult.poses[slot].reason ==
                "historical_pnp_anchor";
        ambiguousConsensusReported = ambiguousConsensusReported && candidate &&
            !candidate->segment_consensus_accepted &&
            candidate->segment_consensus_reason == "ambiguous_pnp_clusters";
    }
    ok = Check(exactClusterPosesRetained && ambiguousConsensusReported &&
                   conflictingClustersResult.report.historical_anchored_segments ==
                       0 &&
                   conflictingClustersResult.poses.size() == 7 &&
                   !conflictingClustersResult.poses[6].resolved,
               "equal-size conflicting PnP clusters anchored the segment") && ok;
    return ok ? 0 : 1;
}
