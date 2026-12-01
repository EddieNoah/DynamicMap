#include "ExplorationSubmap.h"
#include "VisualKeyframeIndex.h"
#include "VisualLocalizer.h"

#include <opencv2/core.hpp>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>

using namespace ORB_SLAM3;

static void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

static std::map<std::string, std::string> ReadConfig(const char* path) {
    std::ifstream stream(path);
    Require(bool(stream), "cannot open query configuration");
    std::map<std::string, std::string> values;
    std::string line;
    while (std::getline(stream, line)) {
        const auto delimiter = line.find('=');
        if (delimiter != std::string::npos)
            values.emplace(line.substr(0, delimiter), line.substr(delimiter + 1));
    }
    return values;
}

static VisualQueryFeatures Prepared(const ExplorationSubmapFrame& frame,
                                    const VisualCameraModel& camera, float scale) {
    VisualQueryFeatures query;
    query.image_width = camera.width;
    query.image_height = camera.height;
    for (const auto& feature : frame.features) {
        if (feature.descriptor.empty() || feature.descriptor.type() != CV_8U ||
            feature.descriptor.total() != 32 || !feature.pixel.allFinite()) continue;
        cv::KeyPoint keypoint;
        keypoint.pt = cv::Point2f(feature.pixel.x(), feature.pixel.y());
        keypoint.octave = std::max(0, feature.octave);
        keypoint.size = 31.f * std::pow(scale, keypoint.octave);
        query.keypoints.push_back(keypoint);
        query.descriptors.push_back(feature.descriptor.reshape(1, 1));
    }
    return query;
}

int main(int argc, char** argv) {
    if(argc != 8 && argc != 9) {
        std::cerr << "prior_localization_replay ARCHIVE SETTINGS RUN_CONFIG PRIOR.vmap OUTPUT.csv START END [SEED]\n";
        return 2;
    }
    try {
        const auto recorded = ReadConfig(argv[3]);
        const auto integer = [&](const char* key, int fallback) {
            const auto found = recorded.find(key);
            return found == recorded.end() ? fallback : std::stoi(found->second);
        };
        const auto real = [&](const char* key, float fallback) {
            const auto found = recorded.find(key);
            return found == recorded.end() ? fallback : std::stof(found->second);
        };
        VisualLocalizationConfig config;
        cv::FileStorage settings(argv[2], cv::FileStorage::READ);
        Require(settings.isOpened(), "cannot load recorded camera settings");
        VisualCameraModel camera;
        camera.fx = float(double(settings["Camera1.fx"]));
        camera.fy = float(double(settings["Camera1.fy"]));
        camera.cx = float(double(settings["Camera1.cx"]));
        camera.cy = float(double(settings["Camera1.cy"]));
        camera.width = int(settings["Camera.width"]);
        camera.height = int(settings["Camera.height"]);
        const int newWidth = settings["Camera.newWidth"].empty()
            ? camera.width : int(settings["Camera.newWidth"]);
        const int newHeight = settings["Camera.newHeight"].empty()
            ? camera.height : int(settings["Camera.newHeight"]);
        Require(camera.width > 0 && camera.height > 0 && newWidth > 0 && newHeight > 0,
                "invalid recorded image dimensions");
        camera.fx *= float(newWidth) / camera.width;
        camera.cx *= float(newWidth) / camera.width;
        camera.fy *= float(newHeight) / camera.height;
        camera.cy *= float(newHeight) / camera.height;
        camera.width = newWidth;
        camera.height = newHeight;
        // ExplorationSubmap stores ideal (undistorted) pixels.
        camera.distortion.clear();
        config.orb_scale_factor = float(double(settings["ORBextractor.scaleFactor"]));
        config.minimum_inliers = integer("global_prior_min_inliers", config.minimum_inliers);
        config.enforce_global_prior_quality = true;
        config.global_prior_minimum_inliers = integer("global_prior_min_inliers", config.global_prior_minimum_inliers);
        config.global_prior_minimum_inlier_ratio = real("global_prior_min_inlier_ratio", config.global_prior_minimum_inlier_ratio);
        config.global_prior_minimum_coverage = real("global_prior_min_coverage", config.global_prior_minimum_coverage);
        config.global_prior_minimum_grid_cells = integer("global_prior_min_grid_cells", config.global_prior_minimum_grid_cells);
        config.global_prior_maximum_rmse_px = real("global_prior_max_rmse", config.global_prior_maximum_rmse_px);
        config.minimum_inlier_ratio = real("localization_min_inlier_ratio", config.minimum_inlier_ratio);
        config.maximum_reprojection_rmse = real("localization_max_rmse", config.maximum_reprojection_rmse);
        config.minimum_spatial_coverage = real("localization_min_coverage", config.minimum_spatial_coverage);
        config.max_hamming_distance = integer("localization_max_hamming", config.max_hamming_distance);
        config.descriptor_ratio = real("localization_descriptor_ratio", config.descriptor_ratio);
        config.ransac_iterations = integer("pnp_ransac_iterations", config.ransac_iterations);
        config.relaxed_reverse_ratio_fallback = integer("relaxed_reverse_ratio_fallback", 0) != 0;
        config.relaxed_reverse_descriptor_ratio = real("relaxed_reverse_descriptor_ratio", .9f);
        config.retrieval.allow_keyframe_candidates_with_appearance_bank = integer("keyframe_bank_proposal", 1) != 0;
        config.retrieval.independent_keyframe_hypotheses = integer("keyframe_independent_hypotheses", 1) != 0;
        config.retrieval.top_keyframes = integer("keyframe_top_k", 8);
        config.retrieval.keyframe_coarse_max_candidates = integer("keyframe_coarse_max_candidates", 1400);
        config.exclude_unverified_appended_descriptors = true;
        config.record_lifecycle_evidence = false;
        const int startFrame = std::stoi(argv[6]), endFrame = std::stoi(argv[7]);
        Require(startFrame >= 0 && (endFrame == -1 || endFrame > startFrame), "invalid replay frame range");
        const int seed = argc == 9 ? std::stoi(argv[8]) : integer("random_seed", 1337);
        std::string error;
        ExplorationSubmap archive;
        Require(ExplorationSubmap::Load(argv[1], &archive, &error), error);
        VisualFeatureMap map;
        VisualKeyframeIndex index;
        VisualCameraModel stored;
        const std::string mapPath(argv[4]);
        Require(VisualFeatureMap::Load(mapPath, &map, &stored, &error), error);
        Require(VisualKeyframeIndex::Load(mapPath + ".kidx", &index, &error), error);
        Require(index.CompatibleWithFeatureMap(map), "incompatible map/index");
        cv::setRNGSeed(seed);
        VisualLocalizer localizer(map, camera, config, &index);
        std::ifstream existing(argv[5]);
        Require(!existing.good(), "output already exists");
        std::ofstream output(argv[5]);
        Require(bool(output), "cannot open output CSV");
        output << std::setprecision(12)
               << "frame_index,timestamp,query_features,solved,accepted,globally_trusted,"
                  "inliers,descriptor_matches,reprojection_rmse_px,image_grid_cells,rejection,"
                  "localization_ms,tx,ty,tz,qx,qy,qz,qw\n";
        std::size_t processed = 0, accepted = 0;
        for(const auto& frame : archive.Frames()) {
            if(frame.frame_index < startFrame || (endFrame >= 0 && frame.frame_index >= endFrame)) continue;
            const auto query = Prepared(frame, camera, config.orb_scale_factor);
            cv::setRNGSeed(seed + frame.frame_index);
            const int64 start = cv::getTickCount();
            const auto result = localizer.LocalizePrepared(query);
            const double elapsed = 1000. * (cv::getTickCount()-start) / cv::getTickFrequency();
            const auto pose = result.T_camera_map.inverse();
            const auto t = pose.translation();
            const auto q = pose.unit_quaternion();
            output << frame.frame_index << ',' << frame.timestamp << ',' << query.keypoints.size() << ','
                   << result.solved << ',' << result.accepted << ',' << result.globally_trusted_pose << ','
                   << result.inliers << ',' << result.descriptor_matches << ',' << result.reprojection_rmse << ','
                   << result.image_grid_cells << ',' << result.rejection_reason << ',' << elapsed << ','
                   << t.x() << ',' << t.y() << ',' << t.z() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
            accepted += result.accepted && result.globally_trusted_pose;
            if(++processed % 25 == 0) {
                output.flush();
                std::cout << "processed=" << processed << " accepted=" << accepted << '\n' << std::flush;
            }
        }
        Require(processed > 0, "selected range has no saved frames");
        output.flush();
        Require(bool(output), "failed writing localization replay");
        std::cout << "frames=" << processed << " accepted=" << accepted
                  << " online_trajectory=0 GT_used=0 unverified_descriptors_excluded=1\n";
        std::cout << "global_prior_quality_enforced=1 seed_policy=recorded_seed_plus_frame_index\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "prior_localization_replay: " << error.what() << '\n';
        return 2;
    }
}
