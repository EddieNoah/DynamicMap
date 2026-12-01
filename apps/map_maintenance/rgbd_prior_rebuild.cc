#include "BeliefMap.h"
#include "RgbdPriorRouteFusion.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

float ParseFloat(const char* text, const char* name) {
    try {
        size_t consumed = 0;
        const float value = std::stof(text, &consumed);
        if (consumed != std::string(text).size() || !std::isfinite(value)) {
            throw std::runtime_error("invalid");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("invalid ") + name + ": " + text);
    }
}

int ParseInt(const char* text, const char* name) {
    try {
        size_t consumed = 0;
        const int value = std::stoi(text, &consumed);
        if (consumed != std::string(text).size()) {
            throw std::runtime_error("invalid");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("invalid ") + name + ": " + text);
    }
}

void PrintReport(const ORB_SLAM3::RgbdManhattanLateralReport& report,
                 int iteration) {
    std::cout << "[RGB-D prior rebuild] iteration=" << iteration
              << " segments=" << report.segments_corrected << "/"
              << report.segments_detected
              << " surface_supported=" << report.segments_surface_supported
              << " rejected=" << report.segments_rejected
              << " tilt_guarded=" << report.segments_tilt_guarded
              << " path_p90=" << report.lateral_p90_before_m << " -> "
              << report.lateral_p90_after_m << " m"
              << " surface_p90=" << report.surface_p90_before_m << " -> "
              << report.surface_p90_after_m << " m"
              << " surface_tilt_p90="
              << report.surface_tilt_p90_before_deg << " -> "
              << report.surface_tilt_p90_after_deg << " deg"
              << " max=" << report.maximum_lateral_correction_m << " m"
              << (report.applied ? " => applied" : " => stopped")
              << std::endl;
    for (const auto& segment : report.segment_reports) {
        std::cout << "  route=" << segment.route_id
                  << " frames=" << segment.begin_frame << "-"
                  << segment.end_frame
                  << " surface_frames=" << segment.surface_frames
                  << " path=" << segment.path_p90_before_m << " -> "
                  << segment.path_p90_after_m << " m"
                  << " surface=" << segment.surface_p90_before_m << " -> "
                  << segment.surface_p90_after_m << " m"
                  << " tilt=" << segment.surface_tilt_before_deg << " -> "
                  << segment.surface_tilt_after_deg << " deg"
                  << " max_tilt_increase="
                  << segment.maximum_surface_tilt_increase_deg << " deg"
                  << " candidate_max="
                  << segment.maximum_candidate_correction_m << " m"
                  << " => " << segment.decision << std::endl;
    }
}

void PrintRackReport(const ORB_SLAM3::RgbdRackPlaneReport& report,
                     int iteration) {
    std::cout << "[RGB-D rack rebuild] iteration=" << iteration
              << " segments=" << report.segments_corrected << "/"
              << report.segments_detected
              << " rejected=" << report.segments_rejected
              << " frames=" << report.frames_corrected << "/"
              << report.frames_total
              << " surface_frames=" << report.surface_frames
              << " samples=" << report.surface_samples
              << " residual=" << report.residual_p90_before_m << " -> "
              << report.residual_p90_after_m << " m"
              << " tilt=" << report.tilt_p90_before_deg << " -> "
              << report.tilt_p90_after_deg << " deg"
              << " max=" << report.maximum_lateral_correction_m << " m/"
              << report.maximum_yaw_correction_deg << " deg"
              << (report.applied ? " => applied" : " => stopped")
              << std::endl;
    for (const auto& segment : report.segment_reports) {
        std::cout << "  route=" << segment.route_id
                  << " frames=" << segment.begin_frame << "-"
                  << segment.end_frame
                  << " surface_frames=" << segment.surface_frames
                  << " samples=" << segment.surface_samples
                  << " residual=" << segment.residual_p90_before_m << " -> "
                  << segment.residual_p90_after_m << " m"
                  << " tilt=" << segment.tilt_before_deg << " -> "
                  << segment.tilt_after_deg << " deg"
                  << " correction=" << segment.maximum_lateral_correction_m
                  << " m/" << segment.maximum_yaw_correction_deg << " deg"
                  << " => " << segment.decision << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 7) {
        std::cerr
            << "Usage: " << argv[0]
            << " <belief_repo> <output_map.pcd> <voxel_m>"
               " [max_correction_m] [fraction] [iterations]"
            << std::endl;
        return 2;
    }

    try {
        const std::string repoDirectory = argv[1];
        const std::string outputMap = argv[2];
        const float voxelSize = ParseFloat(argv[3], "voxel size");
        const float maximumCorrection = argc >= 5
            ? ParseFloat(argv[4], "maximum correction") : 0.80f;
        const float correctionFraction = argc >= 6
            ? ParseFloat(argv[5], "correction fraction") : 1.0f;
        const int iterations = argc >= 7
            ? ParseInt(argv[6], "iterations") : 1;
        if (voxelSize <= 0.0f || maximumCorrection <= 0.0f ||
            correctionFraction <= 0.0f || correctionFraction > 1.0f ||
            iterations < 1 || iterations > 5) {
            throw std::runtime_error("arguments are outside supported ranges");
        }

        const std::string archive =
            ORB_SLAM3::RgbdPriorRouteFusion::ArchivePath(repoDirectory);
        ORB_SLAM3::RgbdPriorRouteVector routes;
        if (!ORB_SLAM3::RgbdPriorRouteFusion::Load(archive, routes)) {
            throw std::runtime_error("cannot load prior archive: " + archive);
        }

        ORB_SLAM3::RgbdManhattanYawConfig evidence;
        ORB_SLAM3::RgbdManhattanLateralConfig config;
        config.enabled = true;
        config.linear_surface_tilt_only = true;
        config.maximum_surface_tilt_correction_m = maximumCorrection;
        config.surface_tilt_correction_fraction = correctionFraction;
        bool changed = false;
        ORB_SLAM3::RgbdRackPlaneConfig rackConfig;
        const char* rackEnv = std::getenv("ROOM_MAPPING_PRIOR_REBUILD_RACK");
        rackConfig.enabled = !rackEnv || std::string(rackEnv) != "0";
        rackConfig.maximum_lateral_correction_m = maximumCorrection;
        rackConfig.correction_fraction = correctionFraction;
        for (int iteration = 1; iteration <= iterations; ++iteration) {
            const auto report = ORB_SLAM3::RgbdPriorRouteFusion::
                RegularizeManhattanRackPlanes(routes, evidence, rackConfig);
            PrintRackReport(report, iteration);
            changed = changed || report.applied;
            if (!report.applied) break;
        }

        // The legacy pass is a fallback. Let the joint rack-plane model see
        // the original surface evidence before applying a second correction.
        const char* legacyEnv = std::getenv(
            "ROOM_MAPPING_PRIOR_REBUILD_LEGACY_LATERAL");
        const bool legacyEnabled = !legacyEnv || std::string(legacyEnv) != "0";
        if (legacyEnabled) {
            for (int iteration = 1; iteration <= iterations; ++iteration) {
                const auto report = ORB_SLAM3::RgbdPriorRouteFusion::
                    RegularizeManhattanLateralDrift(routes, evidence, config);
                PrintReport(report, iteration);
                changed = changed || report.applied;
                if (!report.applied) break;
            }
        }

        const auto seeds = ORB_SLAM3::RgbdPriorRouteFusion::BuildSeedVoxels(
            routes, voxelSize);
        if (seeds.empty()) {
            throw std::runtime_error("regularized prior produced no voxels");
        }
        ORB_SLAM3::BeliefMap map(voxelSize);
        if (!map.Load(repoDirectory)) {
            throw std::runtime_error("cannot load belief repository: " +
                                     repoDirectory);
        }
        map.ClearVoxels();
        map.SeedVoxels(seeds);
        map.SetMeta("rgbd.manhattan_lateral_surface_guard", "1");
        if (!ORB_SLAM3::RgbdPriorRouteFusion::Save(archive, routes) ||
            !map.ExportCommittedPCD(outputMap) ||
            !map.Save(repoDirectory)) {
            throw std::runtime_error("cannot persist rebuilt prior");
        }
        std::cout << "[RGB-D prior rebuild] routes=" << routes.size()
                  << " voxels=" << seeds.size()
                  << " changed=" << (changed ? "yes" : "no")
                  << " map=" << outputMap << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[RGB-D prior rebuild] " << error.what() << std::endl;
        return 1;
    }
}
