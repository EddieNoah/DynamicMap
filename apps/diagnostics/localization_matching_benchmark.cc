#include "VisualLocalizer.h"
#include "ORBextractor.h"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

// Fixed image/feature packet and RNG: measure exact matching optimizations without
// asynchronous SLAM or changing image/feature identity. No GT is loaded.
int main(int argc, char** argv) {
    if(argc != 5) {
        std::cerr << "localization_matching_benchmark MAP.vmap SETTINGS IMAGE OUTPUT.csv\n";
        return 2;
    }
    using namespace ORB_SLAM3;
    try {
        cv::setNumThreads(1);
        VisualFeatureMap map;
        VisualKeyframeIndex index;
        VisualCameraModel camera;
        std::string error;
        if(!VisualFeatureMap::Load(argv[1], &map, &camera, &error) ||
           !VisualKeyframeIndex::Load(std::string(argv[1])+".kidx", &index, &error))
            throw std::runtime_error(error);
        cv::FileStorage settings(argv[2], cv::FileStorage::READ);
        camera.fx = double(settings["Camera1.fx"]);
        camera.fy = double(settings["Camera1.fy"]);
        camera.cx = double(settings["Camera1.cx"]);
        camera.cy = double(settings["Camera1.cy"]);
        camera.width = int(settings["Camera.width"]);
        camera.height = int(settings["Camera.height"]);
        VisualLocalizationConfig config;
        config.ransac_iterations = 200;
        config.record_lifecycle_evidence = false;
        config.record_pnp_match_diagnostics = true;
        config.retrieval.allow_keyframe_candidates_with_appearance_bank = true;
        config.retrieval.independent_keyframe_hypotheses = true;
        config.retrieval.keyframe_coarse_max_candidates = 1400;
        config.enforce_global_prior_quality = true;
        VisualLocalizer localizer(map, camera, config, &index);
        cv::Mat gray = cv::imread(argv[3], cv::IMREAD_GRAYSCALE);
        if(gray.empty()) throw std::runtime_error("cannot load image");
        std::ifstream existing(argv[4]);
        if(existing.good()) throw std::runtime_error("output exists");
        std::ofstream output(argv[4]);
        output << std::setprecision(12)
               << "budget,legacy_lookup,legacy_reverse,features,accepted,matches,inliers,rmse,tx,ty,tz,"
                  "rng_after,total_ms\n";
        for(int budget : {20000,4000}) {
            ORBextractor extractor(budget, float(double(settings["ORBextractor.scaleFactor"])),
                int(settings["ORBextractor.nLevels"]),int(settings["ORBextractor.iniThFAST"]),
                int(settings["ORBextractor.minThFAST"]));
            VisualQueryFeatures query;
            query.image_width = gray.cols;
            query.image_height = gray.rows;
            std::vector<int> lap = {0,1000};
            extractor(gray, cv::Mat(), query.keypoints, query.descriptors, lap);
            VisualLocalizationResult baseline;
            uint64_t baselineRng = 0;
            for(int legacy : {1,0}) {
                setenv("ROOM_MAPPING_LEGACY_DESCRIPTOR_LOOKUP", legacy ? "1" : "0",1);
                setenv("ROOM_MAPPING_LEGACY_REVERSE_MATCHING", legacy ? "1" : "0",1);
                cv::setRNGSeed(1337);
                const auto start = std::chrono::steady_clock::now();
                const auto result = localizer.LocalizePrepared(query);
                const double ms = std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start).count();
                const uint64_t rng = cv::theRNG().state;
                if(legacy) { baseline = result; baselineRng = rng; }
                else if(result.accepted != baseline.accepted ||
                        result.descriptor_matches != baseline.descriptor_matches ||
                        result.inliers != baseline.inliers || baselineRng != rng ||
                        result.rejection_reason != baseline.rejection_reason ||
                        (result.T_camera_map.matrix()-baseline.T_camera_map.matrix()).norm() != 0.f)
                    throw std::runtime_error("matching optimization changed result or RNG");
                if(!legacy) {
                    if(result.pnp_match_diagnostics.size() != baseline.pnp_match_diagnostics.size())
                        throw std::runtime_error("matching optimization changed correspondences");
                    for(std::size_t i=0; i<result.pnp_match_diagnostics.size(); ++i) {
                        const auto& a = result.pnp_match_diagnostics[i];
                        const auto& b = baseline.pnp_match_diagnostics[i];
                        if(a.query_feature_index != b.query_feature_index ||
                           a.feature_index != b.feature_index ||
                           a.descriptor_distance != b.descriptor_distance ||
                           a.used_for_pnp != b.used_for_pnp || a.inlier != b.inlier)
                            throw std::runtime_error("matching optimization changed correspondence identities");
                    }
                }
                const auto t = result.T_camera_map.translation();
                output << budget << ',' << legacy << ',' << legacy << ',' << query.descriptors.rows << ','
                       << result.accepted << ',' << result.descriptor_matches << ','
                       << result.inliers << ',' << result.reprojection_rmse << ','
                       << t.x() << ',' << t.y() << ',' << t.z() << ',' << rng << ',' << ms << '\n';
                output.flush();
                std::cout << "budget=" << budget << " legacy=" << legacy
                          << " ms=" << ms << " inliers=" << result.inliers << std::endl;
            }
        }
        return 0;
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
