#include "VisualTemporalMapTracker.h"
#include "ORBextractor.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>

using namespace ORB_SLAM3;

namespace {
bool Check(bool condition, const char* message) {
    if(!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

cv::Mat Image() {
    cv::Mat image(480, 640, CV_8UC1);
    cv::RNG rng(0x37ed);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(image, image, cv::Size(3, 3), .5);
    return image;
}
VisualQueryFeatures Extract(const cv::Mat& image) {
    ORBextractor extractor(900, 1.2f, 8, 20, 7);
    VisualQueryFeatures query;
    std::vector<int> overlap{0, 0};
    extractor(image, cv::Mat(), query.keypoints, query.descriptors, overlap);
    query.image_width = image.cols; query.image_height = image.rows;
    return query;
}
bool ReferenceIndex(const VisualFeatureMap& map, std::size_t boundary,
                    VisualKeyframeIndex* index, std::string* error) {
    VisualKeyframeRecord record;
    record.keyframe_id = 1;
    record.timestamp = 0;
    record.camera_center.setZero();
    for(std::size_t i = 0; i < map.Size(); ++i) {
        record.descriptors.push_back(map.Features()[i].descriptor);
        record.feature_indices.push_back(i);
    }
    VisualKeyframeRecordVector records;
    records.push_back(std::move(record));
    return index->SetRecords(std::move(records), map.Size(), error,
                            map.PrefixFingerprint(map.Size()), boundary);
}
VisualLocalizationResult Metadata(const VisualLocalizationResult& seed) {
    VisualLocalizationResult metadata;
    metadata.appended_landmark_boundary_known = seed.appended_landmark_boundary_known;
    metadata.indexed_feature_count = seed.indexed_feature_count;
    return metadata;
}
}

int main() {
    bool ok = true;
    std::string error;
    VisualCameraModel camera;
    camera.fx = camera.fy = 400;
    camera.cx = 320; camera.cy = 240;
    camera.width = 640; camera.height = 480;
    VisualLocalizationConfig config;
    config.record_pnp_match_diagnostics = true;
    config.record_lifecycle_evidence = false;
    config.retrieval.enabled = false;
    config.enforce_global_prior_quality = true;
    const cv::Mat original = Image();
    cv::Mat moved;
    const cv::Mat transform = (cv::Mat_<double>(2, 3) << 1, 0, 2, 0, 1, 1);
    cv::warpAffine(original, moved, transform, original.size(), cv::INTER_NEAREST);
    const auto initial = Extract(original);
    const auto current = Extract(moved);
    if(!Check(initial.keypoints.size() > 100 && current.keypoints.size() > 100,
              "fixture extracts real ORB rows from two translated textured images")) return 1;
    const std::size_t boundary = initial.keypoints.size() - 12;
    VisualFeatureVector features;
    for(std::size_t i = 0; i < initial.keypoints.size(); ++i) {
        const auto& keypoint = initial.keypoints[i];
        const float z = 4.0f + .035f * (i % 31);
        VisualFeature feature;
        feature.position = Eigen::Vector3f(
            (keypoint.pt.x - camera.cx) / camera.fx * z,
            (keypoint.pt.y - camera.cy) / camera.fy * z, z);
        feature.descriptor = initial.descriptors.row(i).clone();
        feature.globally_verified = i == boundary;
        features.push_back(feature);
    }
    features[0].lifecycle = VisualFeatureLifecycleState::OBSOLETE;
    features[1].lifecycle = VisualFeatureLifecycleState::REPLACED;
    VisualFeatureMap map;
    VisualKeyframeIndex index;
    if(!Check(map.SetFeatures(features, &error) && ReferenceIndex(map, boundary, &index, &error),
              "fixture creates trusted prefix, verified suffix, quarantine and retired records")) {
        std::cerr << error << std::endl; return 1;
    }
    VisualLocalizer localizer(map, camera, config, &index);
    cv::theRNG().state = 1337;
    const auto seed = localizer.LocalizePrepared(initial);
    if(!Check(seed.accepted && seed.globally_trusted_pose && seed.inliers > 100,
              "real global matching supplies a geometrically verified starting association set")) {
        std::cerr << seed.rejection_reason << std::endl; return 1;
    }
    const auto metadata = Metadata(seed);
    VisualTemporalMapTracker tracker;
    ok &= Check(tracker.Advance(original, initial, seed, map, 0, 0).empty(),
                "a single frame cannot promote a temporal association");
    const auto associations = tracker.Advance(moved, current, metadata, map, 1, .05);
    ok &= Check(associations.size() >= 20,
                "forward/backward optical flow recovers actual current ORB associations without new global matches");
    VisualTemporalMapTracker splitTracker;
    ok &= Check(splitTracker.TrackFrame(original, initial, metadata, map, 0, 0).empty(),
                "track-first cannot seed itself from a pose or descriptors alone");
    splitTracker.SeedCurrent(initial, seed, map, 0, 0);
    const auto splitAssociations = splitTracker.TrackFrame(moved, current, metadata, map, 1, .05);
    ok &= Check(splitAssociations.size() == associations.size(),
                "split TrackFrame/SeedCurrent preserves real association identities");
    for(std::size_t i = 0; i < splitAssociations.size() && i < associations.size(); ++i)
        ok &= Check(splitAssociations[i].feature_index == associations[i].feature_index &&
                    splitAssociations[i].query_feature_index == associations[i].query_feature_index,
                    "track-first returns exactly the prior Advance association rows");
    VisualTemporalMapTracker::Config ageConfig;
    ageConfig.maximum_age_frames = 2;
    VisualTemporalMapTracker ageTracker(ageConfig);
    ageTracker.TrackFrame(original, initial, metadata, map, 0, 0);
    ageTracker.SeedCurrent(initial, seed, map, 0, 0);
    ok &= Check(!ageTracker.TrackFrame(original, initial, metadata, map, 1, .05).empty() &&
                !ageTracker.TrackFrame(original, initial, metadata, map, 2, .10).empty() &&
                ageTracker.TrackFrame(original, initial, metadata, map, 3, .15).empty(),
                "accepted temporal poses cannot refresh their own bounded global seed age");
    std::set<int> rows, identities;
    for(const auto& association : associations) {
        ok &= Check(rows.insert(association.query_feature_index).second &&
                    identities.insert(association.feature_index).second &&
                    association.feature_index >= 2 &&
                    (association.feature_index < static_cast<int>(boundary) ||
                     map.Features()[association.feature_index].globally_verified),
                    "returned associations are one-to-one, trusted and active");
        const auto& pixel = current.keypoints[association.query_feature_index].pt;
        const auto& old = initial.keypoints[association.feature_index].pt;
        ok &= Check(cv::norm(pixel - old - cv::Point2f(2, 1)) <= 3.5,
                    "association pixel follows the real image displacement");
    }
    cv::theRNG().state = 1337;
    const auto localized = localizer.LocalizeAssociations(current, associations);
    ok &= Check(localized.accepted && localized.globally_trusted_pose &&
                localized.temporal_tracking_used && !localized.projection_tracking_attempted &&
                localized.inliers >= config.global_prior_minimum_inliers,
                "temporal associations enter the unchanged global PnP quality policy");
    std::set<int> observationRows;
    for(const auto& observation : localized.map_observations) {
        const int row = observation.query_feature_index;
        ok &= Check(row >= 0 && row < current.descriptors.rows &&
                    observationRows.insert(row).second &&
                    (observation.pixel - Eigen::Vector2f(current.keypoints[row].pt.x,
                                                        current.keypoints[row].pt.y)).norm() < 1e-4,
                    "map measurements retain true current ORB row identities and pixels");
    }
    auto few = associations;
    few.resize(std::min<std::size_t>(12, few.size()));
    auto strict = config;
    strict.projection_minimum_inliers = 4;
    strict.projection_minimum_inlier_ratio = 0;
    VisualLocalizer strictLocalizer(map, camera, strict, &index);
    const auto insufficient = strictLocalizer.LocalizeAssociations(current, few);
    ok &= Check(!insufficient.accepted && !insufficient.temporal_tracking_used &&
                !insufficient.projection_tracking_attempted,
                "temporal recovery cannot borrow the weaker projection inlier policy");
    auto duplicates = associations;
    duplicates.insert(duplicates.end(), associations.begin(), associations.end());
    cv::theRNG().state = 1337;
    const auto unique = localizer.LocalizeAssociations(current, duplicates);
    ok &= Check(unique.descriptor_matches == localized.descriptor_matches &&
                unique.inliers == localized.inliers,
                "duplicate identities cannot multiply geometric support");
    auto aliased = associations;
    for(auto& association : aliased) association.query_feature_index = 0;
    ok &= Check(!localizer.LocalizeAssociations(current, aliased).accepted,
                "competing map identities cannot claim one query pixel");
    VisualLocalizer noProvenance(map, camera, config);
    ok &= Check(!noProvenance.LocalizeAssociations(current, associations).accepted,
                "the temporal estimator cannot bypass missing trusted-map provenance");
    VisualQueryFeatures wrongDescriptors = current;
    wrongDescriptors.descriptors = cv::Mat(current.descriptors.size(), CV_8U, cv::Scalar(0));
    ok &= Check(!localizer.LocalizeAssociations(wrongDescriptors, associations).accepted,
                "current appearance is independently rechecked instead of trusting cached distances");
    VisualQueryFeatures clustered = current;
    for(std::size_t i = 0; i < clustered.keypoints.size(); ++i)
        clustered.keypoints[i].pt = cv::Point2f(320 + .05f * (i % 3), 240 + .05f * (i % 5));
    ok &= Check(!localizer.LocalizeAssociations(clustered, associations).accepted,
                "tracked correspondences still reject poor geometric distribution");

    // Sparse strict matching can seed tracks before reaching the PnP floor;
    // it cannot supply an accepted pose in that first image.
    auto sparse = initial;
    sparse.keypoints.assign(initial.keypoints.begin() + 2, initial.keypoints.begin() + 10);
    sparse.descriptors = initial.descriptors.rowRange(2, 10).clone();
    const auto sparseSeed = localizer.LocalizePrepared(sparse);
    ok &= Check(!sparseSeed.accepted && !sparseSeed.solved &&
                sparseSeed.pnp_match_diagnostics.size() == 8,
                "below-floor strict matches are recorded without solving or relaxing PnP");
    tracker.Reset();
    tracker.Advance(original, sparse, sparseSeed, map, 0, 0);
    ok &= Check(!tracker.Advance(moved, current, metadata, map, 1, .05).empty(),
                "sparse identities can accumulate a second real image observation");

    tracker.Reset();
    tracker.Advance(original, initial, seed, map, 0, 0);
    ok &= Check(tracker.Advance(moved, current, metadata, map, 2, .05).empty(),
                "a skipped frame resets rather than reusing stale flow");
    tracker.Advance(original, initial, seed, map, 3, .1);
    ok &= Check(tracker.Advance(moved, current, metadata, map, 4, 2).empty(),
                "a timestamp discontinuity clears maturity");
    VisualFeatureMap otherMap;
    otherMap.SetFeatures(features, &error);
    tracker.Reset();
    tracker.Advance(original, initial, seed, map, 0, 0);
    ok &= Check(tracker.Advance(moved, current, metadata, otherMap, 1, .05).empty(),
                "a different map identity cannot inherit temporal evidence");
    tracker.Reset();
    tracker.Advance(original, initial, seed, map, 0, 0);
    cv::Mat blank(original.size(), CV_8UC1, cv::Scalar(0));
    ok &= Check(tracker.Advance(blank, current, metadata, map, 1, .05).empty(),
                "flow failure and photometric dropout cannot promote descriptors alone");
    tracker.Reset();
    auto forged = metadata;
    for(int feature : {0, 1, static_cast<int>(boundary + 1)}) {
        VisualPnPMatchDiagnostic match;
        match.feature_index = feature; match.query_feature_index = feature;
        match.used_for_pnp = true;
        forged.pnp_match_diagnostics.push_back(match);
    }
    tracker.Advance(original, initial, forged, map, 0, 0);
    ok &= Check(tracker.Advance(moved, current, metadata, map, 1, .05).empty(),
                "retired and quarantined features cannot seed flow even with forged eligibility");
    auto conflictSeed = metadata;
    for(int feature : {2, 3}) {
        VisualPnPMatchDiagnostic match;
        match.feature_index = feature; match.query_feature_index = 2;
        match.used_for_pnp = true;
        conflictSeed.pnp_match_diagnostics.push_back(match);
    }
    VisualTemporalMapTracker::Config conflictConfig;
    conflictConfig.maximum_hamming_distance = 256;
    VisualTemporalMapTracker conflictTracker(conflictConfig);
    conflictTracker.Advance(original, initial, conflictSeed, map, 0, 0);
    ok &= Check(conflictTracker.Advance(moved, current, metadata, map, 1, .05).empty(),
                "ambiguous fresh seeds cannot persist by input-order selection");
    std::cout << "temporal associations=" << associations.size()
              << " accepted inliers=" << localized.inliers << std::endl;
    std::cout << (ok ? "visual_temporal_map_tracker_test: PASS" :
                      "visual_temporal_map_tracker_test: FAIL") << std::endl;
    return ok ? 0 : 1;
}
