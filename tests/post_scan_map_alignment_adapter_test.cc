#include "Map.h"
#include "MapPoint.h"
#include "BeliefMap.h"
#include "PostScanMapAlignmentAdapter.h"

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace ORB_SLAM3;

namespace {

bool Check(bool value, const char* label) {
    if (!value) std::cerr << "FAIL: " << label << '\n';
    return value;
}

Eigen::Vector3f MakePoint(int index);

bool TestIcpFitnessUsesOnlyInRangePairs() {
    std::vector<Eigen::Vector3f> source;
    std::vector<Eigen::Vector3f> target;
    for (int index = 0; index < 120; ++index)
        source.push_back(MakePoint(index));
    for (int index = 0; index < 40; ++index)
        target.push_back(source[static_cast<std::size_t>(index)]);
    for (int index = 0; index < 40; ++index)
        target.push_back(MakePoint(index + 300) + Eigen::Vector3f(100, 40, -20));

    MapUpdater updater;
    float fitness = std::numeric_limits<float>::infinity();
    float sourceOverlap = 0.0f;
    float targetOverlap = 0.0f;
    const Eigen::Matrix4f refined = updater.ICPRefinePoints(
        source, target, Eigen::Matrix4f::Identity(), 0.10f, 40,
        &fitness, &sourceOverlap, &targetOverlap);
    return Check(refined.allFinite() &&
                     (refined - Eigen::Matrix4f::Identity()).norm() < 1.0e-4f,
                 "partial-overlap ICP preserves the aligned overlap") &&
        Check(std::isfinite(fitness) && fitness < 1.0e-4f &&
                  sourceOverlap >= 0.30f && sourceOverlap < 0.80f &&
                  targetOverlap > 0.30f && targetOverlap < 0.80f,
              "ICP fitness measures in-range residuals and reports unmatched regions as overlap");
}

bool TestOptionalPositionUncertaintyComposition() {
    const float known = CombineIndependentPositionUncertaintyM(0.03f, 0.04f);
    const float unknownLocal =
        CombineIndependentPositionUncertaintyM(-1.0f, 0.02f);
    const float unknownAlignment =
        CombineIndependentPositionUncertaintyM(0.02f, -1.0f);
    const float invalid = CombineIndependentPositionUncertaintyM(
        std::numeric_limits<float>::quiet_NaN(), 0.02f);
    return Check(std::abs(known - 0.05f) < 1.0e-6f,
                 "known independent position uncertainties combine by RSS") &&
        Check(unknownLocal == -1.0f && unknownAlignment == -1.0f &&
                  invalid == -1.0f,
              "an unknown component keeps combined position uncertainty unknown");
}

cv::Mat MakeDescriptor(int seed) {
    cv::Mat descriptor(1, 32, CV_8U);
    cv::RNG rng(static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ull + 17u);
    rng.fill(descriptor, cv::RNG::UNIFORM, 0, 256);
    return descriptor;
}

cv::Mat MutateDescriptor(const cv::Mat& base, int bit_count,
                        int bit_offset = 0) {
    cv::Mat descriptor = base.clone();
    unsigned char* bytes = descriptor.ptr<unsigned char>(0);
    for (int index = 0; index < bit_count; ++index) {
        const int bit = (bit_offset * 29 + index * 37) % 256;
        bytes[bit / 8] ^= static_cast<unsigned char>(1u << (bit % 8));
    }
    return descriptor;
}

Eigen::Vector3f MakePoint(int index) {
    const int column = index % 8;
    const int row = (index / 8) % 8;
    const int layer = index / 64;
    return Eigen::Vector3f(
        -1.8f + 0.47f * column + 0.013f * row,
        -1.5f + 0.43f * row + 0.009f * layer,
        1.0f + 0.38f * layer + 0.011f * column * row);
}

class AlignmentSeedEnvironment {
public:
    AlignmentSeedEnvironment() {
        const char* value = std::getenv("ROOM_MAPPING_RANDOM_SEED");
        mHadValue = value != nullptr;
        if (value) mPrevious = value;
    }
    ~AlignmentSeedEnvironment() {
        if (mHadValue)
            setenv("ROOM_MAPPING_RANDOM_SEED", mPrevious.c_str(), 1);
        else
            unsetenv("ROOM_MAPPING_RANDOM_SEED");
    }
private:
    bool mHadValue = false;
    std::string mPrevious;
};

bool TestPairedAlignmentSeedAndGlobalRandIsolation() {
    AlignmentSeedEnvironment environment;
    setenv("ROOM_MAPPING_RANDOM_SEED", "1337", 1);
    std::vector<Eigen::Vector3f> source, target;
    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        0.22f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    const Eigen::Vector3f translation(2.1f, -0.8f, 0.35f);
    for (int index = 0; index < 120; ++index) {
        const Eigen::Vector3f point = MakePoint(index);
        source.push_back(point);
        Eigen::Vector3f observed = rotation * point + translation;
        // Real nonzero residuals exercise the actual RANSAC/refit/ICP path.
        observed += Eigen::Vector3f(
            0.006f * std::sin(static_cast<float>(index)),
            0.004f * std::cos(0.7f * index),
            0.003f * std::sin(0.3f * index));
        if (index >= 96) observed += Eigen::Vector3f(6.0f, -4.0f, 2.0f);
        target.push_back(observed);
    }

    std::srand(90137u);
    const int expectedBefore = std::rand();
    const int expectedAfter = std::rand();
    std::srand(90137u);
    const int observedBefore = std::rand();
    MapUpdater first;
    first.SetMetricAlignment(true);
    std::vector<int> firstInliers;
    float firstFitness = 0.0f;
    const Eigen::Matrix4f firstTransform = first.ComputeAlignmentFromCorrespondences(
        source, target, 0.2f, 0.05f, &firstFitness, &firstInliers);
    const int observedAfter = std::rand();
    bool ok = Check(observedBefore == expectedBefore && observedAfter == expectedAfter,
                    "paired alignment neither reseeds nor consumes the global C rand stream");

    // Native code may seed and consume rand() independently before another
    // registration object receives the same input and configured seed.
    std::srand(17u);
    for (int index = 0; index < 37; ++index) (void)std::rand();
    MapUpdater second;
    second.SetMetricAlignment(true);
    std::vector<int> secondInliers;
    float secondFitness = 0.0f;
    const Eigen::Matrix4f secondTransform = second.ComputeAlignmentFromCorrespondences(
        source, target, 0.2f, 0.05f, &secondFitness, &secondInliers);
    const auto firstDiagnostics = first.GetLastAlignmentDiagnostics();
    const auto secondDiagnostics = second.GetLastAlignmentDiagnostics();
    ok &= Check(firstDiagnostics.randomSeed == 1337u &&
                    secondDiagnostics.randomSeed == 1337u,
                "alignment diagnostics retain the actual private random seed");
    ok &= Check(firstInliers.size() == 96 && firstInliers == secondInliers &&
                    firstDiagnostics.ransacInliers == secondDiagnostics.ransacInliers &&
                    (firstTransform - secondTransform).norm() == 0.0f &&
                    firstFitness == secondFitness,
                "fresh objects repeat actual paired transforms and inlier identities despite global rand calls");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = rotation;
    expected.block<3, 1>(0, 3) = translation;
    ok &= Check((firstTransform - expected).norm() < 0.01f &&
                    std::isfinite(firstFitness) && firstFitness > 0.0f,
                "seed isolation preserves a real noisy paired-geometry solution");
    return ok;
}

bool TestAlignmentSeedBoundariesAndFallback() {
    AlignmentSeedEnvironment environment;
    bool ok = true;
    const struct { const char* value; uint32_t expected; } cases[] = {
        {nullptr, 1337u}, {"", 1337u}, {"0", 0u}, {"0007", 7u},
        {"4294967295", std::numeric_limits<uint32_t>::max()},
        {"4294967296", 1337u}, {"-1", 1337u}, {"12junk", 1337u}
    };
    for (const auto& item : cases) {
        if (item.value) setenv("ROOM_MAPPING_RANDOM_SEED", item.value, 1);
        else unsetenv("ROOM_MAPPING_RANDOM_SEED");
        MapUpdater updater;
        ok &= Check(updater.GetLastAlignmentDiagnostics().randomSeed == item.expected,
                    "private alignment seed accepts uint32 values and defaults invalid or missing input");
    }
    setenv("ROOM_MAPPING_RANDOM_SEED", "42", 1);
    MapUpdater existing;
    setenv("ROOM_MAPPING_RANDOM_SEED", "9", 1);
    MapUpdater later;
    return Check(existing.GetLastAlignmentDiagnostics().randomSeed == 42u &&
                     later.GetLastAlignmentDiagnostics().randomSeed == 9u,
                 "each updater captures its own configured seed at construction") && ok;
}

void AddMapPoint(Map* map,
                 std::vector<std::unique_ptr<MapPoint>>* owned_points,
                 const Eigen::Vector3f& position,
                 const cv::Mat& descriptor) {
    std::unique_ptr<MapPoint> point(
        new MapPoint(position, nullptr, map));
    point->SetDescriptor(descriptor);
    map->AddMapPoint(point.get());
    owned_points->push_back(std::move(point));
}

VisualFeature MakeFeature(const Eigen::Vector3f& position,
                          const cv::Mat& descriptor,
                          VisualFeatureLifecycleState lifecycle) {
    VisualFeature feature;
    feature.position = position;
    feature.descriptor = descriptor.clone();
    feature.lifecycle = lifecycle;
    return feature;
}

bool TestMetricSe3Alignment() {
    bool ok = true;
    Map local_map;
    std::vector<std::unique_ptr<MapPoint>> owned_points;
    VisualFeatureVector prior_features;

    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        0.37f, Eigen::Vector3f(0.3f, -0.6f, 0.7f).normalized()).toRotationMatrix();
    const Eigen::Vector3f translation(1.15f, -0.72f, 0.43f);
    const int count = 96;
    for (int index = 0; index < count; ++index) {
        const Eigen::Vector3f local = MakePoint(index);
        const cv::Mat descriptor = MakeDescriptor(index + 1);
        AddMapPoint(&local_map, &owned_points, local, descriptor);
        prior_features.push_back(MakeFeature(
            rotation * local + translation, descriptor,
            index % 3 == 0 ? VisualFeatureLifecycleState::UNCERTAIN
                           : VisualFeatureLifecycleState::ACTIVE));
    }
    // These descriptors would add false geometric correspondences if the
    // adapter admitted obsolete/replaced map entries.
    for (int index = 0; index < 8; ++index) {
        prior_features.push_back(MakeFeature(
            Eigen::Vector3f(20.0f + index, -12.0f, 8.0f),
            MakeDescriptor(1000 + index),
            index % 2 == 0 ? VisualFeatureLifecycleState::OBSOLETE
                           : VisualFeatureLifecycleState::REPLACED));
    }

    VisualFeatureMap prior_map;
    std::string error;
    ok &= Check(prior_map.SetFeatures(std::move(prior_features), &error),
                "build prior feature map for metric alignment");

    PostScanMapAlignmentAdapter::Config config;
    config.source_geometry.enabled = false;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    BeliefMap mismatched_belief(0.10f);
    const bool accepted = adapter.Align(&local_map, prior_map,
                                        &mismatched_belief,
                                        &result, &error);
    ok &= Check(accepted && result.diagnostics.accepted,
                "accept a reliable synthetic SE3 registration");
    ok &= Check(result.diagnostics.target_landmarks_selected ==
                    static_cast<std::size_t>(count) &&
                result.diagnostics.target_landmarks_dropped_lifecycle == 8,
                "target registration map includes only ACTIVE/UNCERTAIN points");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = rotation;
    expected.block<3, 1>(0, 3) = translation;
    ok &= Check((result.map_from_local - expected).norm() < 0.02f,
                "recover known map_from_local SE3 transform");
    ok &= Check(std::abs(result.diagnostics.transform_scale - 1.0f) < 0.01f &&
                result.diagnostics.registration.ransacInliers >= 12 &&
                result.diagnostics.registration.selectedIcpFitness <= 0.04f,
                "SE3 result reports metric scale and accepted geometry gates");
    ok &= Check(result.diagnostics.belief_resolution_mismatch &&
                    !result.diagnostics.belief_quality_weights_used,
                "belief weights are disabled when the voxel grid resolution differs");
    return ok;
}

bool TestNonmetricSim3Alignment() {
    bool ok = true;
    Map local_map;
    std::vector<std::unique_ptr<MapPoint>> owned_points;
    VisualFeatureVector prior_features;

    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        -0.24f, Eigen::Vector3f(0.1f, 0.8f, 0.5f).normalized()).toRotationMatrix();
    const Eigen::Vector3f translation(-0.6f, 0.9f, 1.2f);
    const float scale = 1.18f;
    for (int index = 0; index < 72; ++index) {
        const Eigen::Vector3f local = MakePoint(index + 4);
        const cv::Mat descriptor = MakeDescriptor(index + 300);
        AddMapPoint(&local_map, &owned_points, local, descriptor);
        prior_features.push_back(MakeFeature(
            scale * rotation * local + translation, descriptor,
            VisualFeatureLifecycleState::ACTIVE));
    }
    VisualFeatureMap prior_map;
    std::string error;
    ok &= Check(prior_map.SetFeatures(std::move(prior_features), &error),
                "build prior feature map for similarity alignment");

    PostScanMapAlignmentAdapter::Config config;
    config.source_geometry.enabled = false;
    config.metric_alignment = false;
    config.minimum_nonmetric_scale = 0.5f;
    config.maximum_nonmetric_scale = 2.0f;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    const bool accepted = adapter.Align(&local_map, prior_map, nullptr,
                                        &result, &error);
    ok &= Check(accepted && result.diagnostics.accepted,
                "accept a reliable synthetic Sim3 registration");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = scale * rotation;
    expected.block<3, 1>(0, 3) = translation;
    ok &= Check((result.map_from_local - expected).norm() < 0.03f &&
                std::abs(result.diagnostics.transform_scale - scale) < 0.02f,
                "recover known map_from_local Sim3 transform");
    return ok;
}

bool TestInsufficientMatchesRejected() {
    bool ok = true;
    Map local_map;
    std::vector<std::unique_ptr<MapPoint>> owned_points;
    VisualFeatureVector prior_features;

    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        0.2f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    const Eigen::Vector3f translation(0.8f, -0.3f, 0.2f);
    for (int index = 0; index < 24; ++index) {
        const Eigen::Vector3f local = MakePoint(index + 15);
        const cv::Mat descriptor = MakeDescriptor(index + 500);
        AddMapPoint(&local_map, &owned_points, local, descriptor);
        if (index < 6) {
            prior_features.push_back(MakeFeature(
                rotation * local + translation, descriptor,
                VisualFeatureLifecycleState::ACTIVE));
        } else {
            prior_features.push_back(MakeFeature(
                Eigen::Vector3f(4.0f + index, 3.0f, 1.0f),
                MakeDescriptor(index + 1500),
                VisualFeatureLifecycleState::ACTIVE));
        }
    }
    VisualFeatureMap prior_map;
    std::string error;
    ok &= Check(prior_map.SetFeatures(std::move(prior_features), &error),
                "build prior map for insufficient-match test");

    PostScanMapAlignmentAdapter::Config config;
    config.source_geometry.enabled = false;
    config.minimum_feature_matches = 12;
    config.minimum_ransac_inliers = 4;
    config.minimum_ransac_inlier_ratio = 0.1f;
    config.maximum_source_landmarks = 64;
    config.maximum_target_landmarks = 64;
    config.minimum_voxel_overlap = 0.0f;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    const bool accepted = adapter.Align(&local_map, prior_map, nullptr,
                                        &result, &error);
    ok &= Check(!accepted && !result.diagnostics.accepted,
                "reject registration with fewer descriptor matches than required");
    ok &= Check(result.map_from_local.isApprox(Eigen::Matrix4f::Identity()) &&
                result.diagnostics.registration.featureMatches <
                    config.minimum_feature_matches &&
                result.diagnostics.rejection_reason.find(
                    "insufficient descriptor matches") != std::string::npos,
                "under-matched result stays identity and reports the gate reason");
    return ok;
}

bool TestLargePriorDescriptorIndexAndBudgets() {
    bool ok = true;
    Map local_map;
    std::vector<std::unique_ptr<MapPoint>> owned_points;
    VisualFeatureVector prior_features;

    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        0.19f, Eigen::Vector3f(0.4f, 0.2f, -0.7f).normalized())
                                        .toRotationMatrix();
    const Eigen::Vector3f translation(0.72f, -1.1f, 0.36f);
    const int matched_count = 96;
    for (int index = 0; index < matched_count; ++index) {
        const Eigen::Vector3f local = MakePoint(index + 8);
        const Eigen::Vector3f prior = rotation * local + translation;
        const cv::Mat descriptor = MakeDescriptor(index + 2200);
        AddMapPoint(&local_map, &owned_points, local, descriptor);

        // The canonical descriptor is deliberately from another view. A
        // matching view exists only in the feature's appearance bank.
        VisualFeature feature = MakeFeature(
            prior, MutateDescriptor(descriptor, 12, index + 3),
            VisualFeatureLifecycleState::ACTIVE);
        feature.descriptors.push_back(descriptor);
        prior_features.push_back(std::move(feature));

        // Nearby one-bit variants create more valid LSH candidates than the
        // target landmark budget, while retaining one 3-D landmark each.
        for (int variant = 0; variant < 4; ++variant) {
            prior_features.push_back(MakeFeature(
                prior, MutateDescriptor(descriptor, 1, variant + 1),
                VisualFeatureLifecycleState::ACTIVE));
        }
    }
    const std::size_t correspondence_and_variant_count =
        prior_features.size();
    for (int index = 0; index < 1700; ++index) {
        prior_features.push_back(MakeFeature(
            Eigen::Vector3f(30.0f + 0.03f * index, -18.0f, 7.0f),
            MakeDescriptor(12000 + index),
            VisualFeatureLifecycleState::ACTIVE));
    }

    VisualFeatureMap prior_map;
    std::string error;
    ok &= Check(prior_map.SetFeatures(std::move(prior_features), &error),
                "build a prior map larger than the descriptor budget");

    PostScanMapAlignmentAdapter::Config config;
    config.source_geometry.enabled = false;
    config.maximum_source_landmarks = 128;
    config.maximum_target_landmarks = 256;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    const bool accepted = adapter.Align(&local_map, prior_map, nullptr,
                                        &result, &error);
    ok &= Check(accepted && result.diagnostics.accepted,
                "register against a large prior through the descriptor index");
    ok &= Check(result.diagnostics.target_landmarks_seen > 2000 &&
                    result.diagnostics.target_descriptor_index_used,
                "large prior uses bounded descriptor-index candidate retrieval");
    ok &= Check(result.diagnostics.source_landmarks_selected <=
                    config.maximum_source_landmarks &&
                    result.diagnostics.target_landmarks_selected <=
                        config.maximum_target_landmarks &&
                    result.diagnostics.target_landmarks_selected ==
                        config.maximum_target_landmarks,
                "source and target registration snapshots obey their budgets");
    ok &= Check(result.diagnostics.target_descriptor_index_candidates >
                    config.maximum_target_landmarks &&
                    result.diagnostics.target_landmarks_dropped_for_budget >
                        0 &&
                    result.diagnostics
                        .target_landmarks_dropped_for_candidate_pruning > 0,
                "candidate pruning and budget drops are diagnosed separately");
    ok &= Check(result.diagnostics.registration.featureMatches >=
                    config.minimum_feature_matches &&
                    result.diagnostics.registration.ransacInliers >=
                        config.minimum_ransac_inliers,
                "bank-assisted descriptor candidates retain geometric support");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = rotation;
    expected.block<3, 1>(0, 3) = translation;
    ok &= Check((result.map_from_local - expected).norm() < 0.03f,
                "recover the known transform using a non-primary bank descriptor");

    PostScanMapAlignmentAdapter::Result repeated;
    const bool repeatedAccepted = adapter.Align(
        &local_map, prior_map, nullptr, &repeated, &error);
    ok &= Check(repeatedAccepted &&
                    repeated.diagnostics.target_landmarks_selected ==
                        result.diagnostics.target_landmarks_selected &&
                    repeated.diagnostics.target_descriptor_index_candidates ==
                        result.diagnostics.target_descriptor_index_candidates &&
                    (repeated.map_from_local - result.map_from_local).norm() <
                        1.0e-4f,
                "bounded descriptor candidate selection is repeatable");
    ok &= Check(prior_map.Size() ==
                    correspondence_and_variant_count + 1700 &&
                    local_map.GetAllMapPoints().size() ==
                        static_cast<std::size_t>(matched_count),
                "registration leaves the source and prior maps unchanged");
    return ok;
}

bool TestLargeSourceSpatialSamplingBudget() {
    bool ok = true;
    Map local_map;
    std::vector<std::unique_ptr<MapPoint>> owned_points;
    VisualFeatureVector prior_features;

    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        -0.13f, Eigen::Vector3f(-0.2f, 0.7f, 0.5f).normalized())
                                        .toRotationMatrix();
    const Eigen::Vector3f translation(-0.45f, 0.62f, 0.28f);
    const int count = 2200;
    for (int index = 0; index < count; ++index) {
        const Eigen::Vector3f local = MakePoint(index);
        const cv::Mat descriptor = MakeDescriptor(index + 24000);
        AddMapPoint(&local_map, &owned_points, local, descriptor);
        prior_features.push_back(MakeFeature(
            rotation * local + translation, descriptor,
            VisualFeatureLifecycleState::ACTIVE));
    }
    VisualFeatureMap prior_map;
    std::string error;
    ok &= Check(prior_map.SetFeatures(std::move(prior_features), &error),
                "build a dense source-sampling test prior");

    PostScanMapAlignmentAdapter::Config config;
    config.source_geometry.enabled = false;
    config.maximum_source_landmarks = 160;
    config.maximum_target_landmarks = 4096;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    const bool accepted = adapter.Align(&local_map, prior_map, nullptr,
                                        &result, &error);
    ok &= Check(accepted && result.diagnostics.accepted,
                "recover a transform from a spatially sampled large source");
    ok &= Check(result.diagnostics.source_landmarks_seen ==
                    static_cast<std::size_t>(count) &&
                    result.diagnostics.source_landmarks_selected ==
                        config.maximum_source_landmarks &&
                    result.diagnostics.source_landmarks_dropped_for_budget ==
                        static_cast<std::size_t>(count) -
                            config.maximum_source_landmarks,
                "large source is deterministically capped before registration");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = rotation;
    expected.block<3, 1>(0, 3) = translation;
    ok &= Check((result.map_from_local - expected).norm() < 0.03f,
                "source spatial sampling preserves the known map transform");
    return ok;
}

bool TestSnapshotIdentitiesAndIndependentGeometry() {
    VisualFeatureVector local, prior;
    std::vector<uint64_t> ids;
    std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence> pairs;
    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        0.22f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    const Eigen::Vector3f translation(2.1f, -0.8f, 0.35f);
    for (int index = 0; index < 120; ++index) {
        const Eigen::Vector3f point = MakePoint(index);
        const uint64_t id = 9000 + index;
        // The descriptor-only global match is intentionally impossible.
        // The PnP identity still requires independent final 3-D verification.
        local.push_back(MakeFeature(point, MakeDescriptor(40000 + index),
                                    VisualFeatureLifecycleState::ACTIVE));
        ids.push_back(id);
        Eigen::Vector3f target = rotation * point + translation;
        if (index >= 96) target += Eigen::Vector3f(6.0f, -4.0f, 2.0f);
        prior.push_back(MakeFeature(target, MakeDescriptor(50000 + index),
                                    VisualFeatureLifecycleState::ACTIVE));
        for (int repeat = 0; repeat < 4; ++repeat) {
            PostScanMapAlignmentAdapter::LandmarkCorrespondence pair;
            pair.local_track_id = id;
            pair.prior_feature_index = index;
            pair.frame_index = 10 + (index % 8) * 10 + repeat;
            pairs.push_back(pair);
        }
    }
    // Unrelated far points cannot degrade a reliable subset's ICP score.
    for (int index = 0; index < 100; ++index) {
        local.push_back(MakeFeature(
            Eigen::Vector3f(600.0f + index, -300.0f, 100.0f),
            MakeDescriptor(60000 + index), VisualFeatureLifecycleState::ACTIVE));
        ids.push_back(10000 + index);
    }
    VisualFeatureMap source, target;
    std::string error;
    bool ok = Check(source.SetFeatures(std::move(local), ids, &error) &&
                    target.SetFeatures(std::move(prior), &error),
                    "build independent final source and prior snapshots");
    PostScanMapAlignmentAdapter adapter;
    PostScanMapAlignmentAdapter::Result result;
    ok &= Check(adapter.Align(source, target, nullptr, pairs, &result, &error),
                "PnP identities seed independent scan-end 3-D registration");
    Eigen::Matrix4f expected = Eigen::Matrix4f::Identity();
    expected.block<3, 3>(0, 0) = rotation;
    expected.block<3, 1>(0, 3) = translation;
    ok &= Check((result.map_from_local - expected).norm() < 0.001f &&
                    result.diagnostics.registration.featureMatches == 120 &&
                    result.diagnostics.registration.ransacInliers == 96 &&
                    result.verified_local_track_ids.size() == 96 &&
                    result.diagnostics.registration.selectedIcpFitness < 1.0e-8f,
                "duplicate image observations count once and wrong 3-D identities stay out");
    for (const uint64_t id : result.verified_local_track_ids) {
        ok &= Check(id >= 9000 && id < 9096,
                    "only independently verified source tracks authorize contribution");
    }
    for (auto& pair : pairs) pair.frame_index = 15;
    ok &= Check(!adapter.Align(source, target, nullptr, pairs, &result, &error) &&
                    result.verified_local_track_ids.empty() &&
                    result.map_from_local.isApprox(Eigen::Matrix4f::Identity()),
                "a single image cannot authorize scan-end persistent registration");
    pairs[0].frame_index = 30;
    pairs[1].frame_index = 45;
    ok &= Check(!adapter.Align(source, target, nullptr, pairs, &result, &error) &&
                    result.diagnostics.independent_support_frames == 1,
                "two isolated reobservations cannot masquerade as independent frame support");
    // PnP poses are never trusted in place of reconstruction: contradictory
    // final geometry is rejected even with hundreds of image identity rows.
    VisualFeatureVector contradicted = source.Features();
    for (std::size_t index = 0; index < contradicted.size(); ++index) {
        contradicted[index].position += Eigen::Vector3f(
            static_cast<float>((index * 17) % 13),
            static_cast<float>((index * 23) % 19),
            static_cast<float>((index * 31) % 17));
    }
    VisualFeatureMap invalidSource;
    ok &= Check(invalidSource.SetFeatures(std::move(contradicted), ids, &error),
                "build contradictory final reconstruction");
    for (auto& pair : pairs) pair.frame_index = 10 + 10 * static_cast<int>(pair.local_track_id % 8);
    ok &= Check(!adapter.Align(invalidSource, target, nullptr, pairs, &result, &error),
                "trusted image identities do not bypass the final 3-D reliability gates");
    return ok;
}

bool TestFullSourceAndTargetAppearanceBanks() {
    VisualFeatureVector local, prior;
    const Eigen::Vector3f translation(0.7f, -0.3f, 0.2f);
    for (int index = 0; index < 96; ++index) {
        const cv::Mat matching = MakeDescriptor(70000 + index);
        VisualFeature source = MakeFeature(MakePoint(index),
            MutateDescriptor(matching, 64, index + 1),
            VisualFeatureLifecycleState::ACTIVE);
        source.descriptors.push_back(matching);
        VisualFeature target = MakeFeature(MakePoint(index) + translation,
            MutateDescriptor(matching, 72, index + 2),
            VisualFeatureLifecycleState::ACTIVE);
        target.descriptors.push_back(matching);
        target.descriptors.push_back(MutateDescriptor(matching, 1, index + 3));
        local.push_back(std::move(source));
        prior.push_back(std::move(target));
    }
    VisualFeatureMap source, target;
    std::string error;
    bool ok = Check(source.SetFeatures(std::move(local), &error) &&
                    target.SetFeatures(std::move(prior), &error),
                    "build maps with only non-primary appearances in common");
    PostScanMapAlignmentAdapter adapter;
    PostScanMapAlignmentAdapter::Result result;
    ok &= Check(adapter.Align(source, target, nullptr, {}, &result, &error),
                "both source and target banks participate in proposal and exact matching");
    ok &= Check(result.diagnostics.registration.featureMatches == 96 &&
                    (result.map_from_local.block<3, 1>(0, 3) - translation).norm() < 0.001f,
                "multiple appearances of one landmark are not Lowe second-neighbour competitors");
    return ok;
}

bool TestTrustedPairTargetBudget() {
    VisualFeatureVector local, prior;
    std::vector<uint64_t> ids;
    std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence> pairs;
    const Eigen::Vector3f translation(0.7f, -0.3f, 0.2f);
    for (int index = 0; index < 128; ++index) {
        const cv::Mat descriptor = MakeDescriptor(74000 + index);
        local.push_back(MakeFeature(MakePoint(index), descriptor,
                                    VisualFeatureLifecycleState::ACTIVE));
        prior.push_back(MakeFeature(MakePoint(index) + translation, descriptor,
                                    VisualFeatureLifecycleState::ACTIVE));
        ids.push_back(13000 + index);
        for (const int frame : {10, 20, 30}) {
            PostScanMapAlignmentAdapter::LandmarkCorrespondence pair;
            pair.local_track_id = ids.back();
            pair.prior_feature_index = index;
            pair.frame_index = frame;
            pairs.push_back(pair);
        }
    }
    for (int index = 0; index < 400; ++index) {
        prior.push_back(MakeFeature(Eigen::Vector3f(100.0f + index, 50.0f, 8.0f),
            MakeDescriptor(75000 + index), VisualFeatureLifecycleState::ACTIVE));
    }
    VisualFeatureMap source, target;
    std::string error;
    bool ok = Check(source.SetFeatures(std::move(local), ids, &error) &&
                    target.SetFeatures(std::move(prior), &error),
                    "build trusted-pair source with an oversized unrelated prior");
    PostScanMapAlignmentAdapter::Config config;
    config.maximum_source_landmarks = 128;
    config.maximum_target_landmarks = 32;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    ok &= Check(!adapter.Align(source, target, nullptr, pairs, &result, &error),
                "target budget cannot hide unsupported eligible source tracks");
    ok &= Check(result.diagnostics.target_landmarks_seen == 528 &&
                    result.diagnostics.target_landmarks_selected == 32 &&
                    result.diagnostics.target_landmarks_dropped_for_candidate_pruning == 400 &&
                    result.diagnostics.target_landmarks_dropped_for_budget == 96 &&
                    result.diagnostics.registration.featureMatches == 128 &&
                    result.diagnostics.registration.ransacInliers == 32 &&
                    std::abs(result.diagnostics.registration.ransacInlierRatio - 0.25f) < 1e-6f &&
                    result.verified_local_track_ids.empty(),
                "target-budget drops stay in the source denominator and cannot pass the ratio gate");
    return ok;
}

bool TestMapPointerGeometryGateIsDefault() {
    Map map;
    std::vector<std::unique_ptr<MapPoint>> owned;
    VisualFeatureVector features;
    for (int index = 0; index < 32; ++index) {
        const cv::Mat descriptor = MakeDescriptor(80000 + index);
        AddMapPoint(&map, &owned, MakePoint(index), descriptor);
        features.push_back(MakeFeature(MakePoint(index), descriptor,
                                      VisualFeatureLifecycleState::ACTIVE));
    }
    VisualFeatureMap prior;
    std::string error;
    bool ok = Check(prior.SetFeatures(std::move(features), &error),
                    "build under-observed map source");
    PostScanMapAlignmentAdapter adapter;
    PostScanMapAlignmentAdapter::Result result;
    // Reusing a formerly successful result must not preserve stale support
    // when FromMap rejects an empty geometry-audited snapshot early.
    result.map_from_local.block<3, 1>(0, 3) = Eigen::Vector3f(9.0f, 2.0f, 1.0f);
    result.diagnostics.accepted = true;
    result.verified_local_track_ids.push_back(1234);
    ok &= Check(!adapter.Align(&map, prior, nullptr, &result, &error) &&
                    result.diagnostics.source_landmarks_seen == 32 &&
                    result.diagnostics.source_landmarks_dropped_geometry == 32 &&
                    !result.diagnostics.accepted &&
                    result.verified_local_track_ids.empty() &&
                    result.map_from_local.isApprox(Eigen::Matrix4f::Identity()),
                "default live source gate rejects points without independent keyframe geometry");
    return ok;
}

bool TestDegenerateAndReflectedCorrespondencesRejected() {
    std::vector<Eigen::Vector3f> source, target;
    for (int index = 0; index < 40; ++index) {
        source.emplace_back(0.2f * index, 0.0f, 0.0f);
        target.emplace_back(0.2f * index + 1.0f, 0.4f, -0.2f);
    }
    MapUpdater updater;
    updater.SetMetricAlignment(true);
    std::vector<int> inliers;
    float fitness = 0.0f;
    updater.ComputeAlignmentFromCorrespondences(
        source, target, 0.2f, 0.05f, &fitness, &inliers);
    bool ok = Check(inliers.empty() && !std::isfinite(fitness) &&
                    updater.GetLastAlignmentDiagnostics().candidateCount == 0,
                    "collinear 3-D identities cannot constrain a persistent-map transform");
    source.clear(); target.clear();
    for (int index = 0; index < 120; ++index) {
        const Eigen::Vector3f point(
            -2.0f + 1.0f * (index % 5),
            -2.5f + 1.0f * ((index / 5) % 6),
            -1.5f + 1.0f * (index / 30));
        source.push_back(point);
        target.emplace_back(-point.x(), point.y(), point.z() + 0.7f);
    }
    updater.ComputeAlignmentFromCorrespondences(
        source, target, 0.05f, 0.05f, &fitness, &inliers);
    const auto diagnostics = updater.GetLastAlignmentDiagnostics();
    ok &= Check(diagnostics.ransacInlierRatio < 0.6f,
                "non-planar mirror geometry cannot become a full-support proper rotation");
    return ok;
}

bool TestAmbiguousEdgesResolveWithoutInflatingSupport() {
    VisualFeatureVector local, prior;
    std::vector<uint64_t> ids;
    std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence> pairs;
    const Eigen::Vector3f translation(0.4f, -0.7f, 0.2f);
    for (int index = 0; index < 40; ++index) {
        auto localFeature = MakeFeature(MakePoint(index),
                                        MakeDescriptor(91000 + index),
                                        VisualFeatureLifecycleState::ACTIVE);
        localFeature.triangulation_position_sigma_m = 0.03f;
        local.push_back(std::move(localFeature));
        prior.push_back(MakeFeature(MakePoint(index) + translation,
                                    MakeDescriptor(92000 + index),
                                    VisualFeatureLifecycleState::ACTIVE));
        ids.push_back(50000 + index);
        for (const int frame : {10, 20, 30}) {
            PostScanMapAlignmentAdapter::LandmarkCorrespondence pair;
            pair.local_track_id = ids.back();
            pair.prior_feature_index = index == 1 ? 0 :
                static_cast<std::size_t>(index);
            pair.frame_index = frame;
            pair.coordinate_revision = 8;
            pair.recovery_epoch = 3;
            pairs.push_back(pair);
        }
    }
    // One local track has two candidates and two tracks claim one target.
    // Geometry must select exact edges without duplicating either endpoint.
    pairs.push_back({ids[0], 2, 10, 8, 3});
    pairs.push_back({ids[1], 0, 10, 8, 3});

    VisualFeatureMap source, target;
    std::string error;
    bool ok = Check(source.SetFeatures(std::move(local), ids, &error) &&
                    target.SetFeatures(std::move(prior), &error),
                    "build versioned conflict snapshots");
    PostScanMapAlignmentAdapter::Config config;
    config.expected_coordinate_revision = 8;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    ok &= Check(adapter.Align(source, target, nullptr, pairs, &result, &error),
                "ambiguous same-generation identities register by geometric consensus");
    ok &= Check(result.diagnostics.conflicting_local_tracks == 1 &&
                    result.diagnostics.conflicting_target_landmarks == 2 &&
                    result.diagnostics.registration.featureMatches == 40 &&
                    result.diagnostics.registration.ransacInliers == 39 &&
                    result.verified_local_track_ids.size() == 39 &&
                    result.verified_correspondences.size() == 117,
                "ambiguous edges count one source and one target per selected identity");
    for (const auto& row : result.verified_correspondences)
        ok &= Check(row.local_track_id - ids.front() == row.prior_feature_index,
                    "verified table contains the actual geometrically selected edge");
    VisualFeatureMap descriptorFree = source;
    // Deliberately invalidate only retrieval storage after normal snapshot
    // construction; trusted identities must never inspect this storage.
    for (auto& feature : const_cast<VisualFeatureVector&>(descriptorFree.Features())) {
        feature.descriptor.release(); feature.descriptors.clear();
    }
    ok &= Check(adapter.Align(descriptorFree, target, nullptr, pairs, &result, &error),
                "trusted geometry does not require a source descriptor bank");
    auto mixed = pairs;
    mixed.back().coordinate_revision = 9;
    ok &= Check(!adapter.Align(source, target, nullptr, mixed, &result, &error) &&
                    result.verified_correspondences.empty(),
                "mixed geometry revisions reject the entire batch");
    mixed = pairs; mixed.back().recovery_epoch = 4;
    ok &= Check(!adapter.Align(source, target, nullptr, mixed, &result, &error),
                "mixed recovery epochs cannot form one global fit");
    mixed = pairs; mixed.back().segment_id = 2;
    ok &= Check(!adapter.Align(source, target, nullptr, mixed, &result, &error),
                "mixed segments cannot form one global fit");
    auto wholeMapRows = pairs;
    for (auto& row : wholeMapRows) {
        row.map_id = 7;
        row.capture_coordinate_revision = 2;
        row.segment_id = row.frame_index == 10 ? 4 : 5;
        row.recovery_epoch = row.frame_index == 30 ? 6 : 3;
        row.query_feature_index = static_cast<int>(row.prior_feature_index);
        row.pixel_x = 100.0f + row.query_feature_index;
        row.pixel_y = 120.0f + row.frame_index;
        row.octave = 0;
        row.inverse_sigma2 = 1.0f;
        row.pnp_reprojection_error_px = 0.4f;
        row.local_reprojection_error_px = 0.2f;
        row.descriptor_distance = 12.0f;
        row.pnp_inlier_ratio = 0.9f;
        row.pnp_spatial_coverage = 0.6f;
    }
    auto wholeMapConfig = config;
    wholeMapConfig.expected_segment_id = std::numeric_limits<uint64_t>::max();
    wholeMapConfig.expected_map_id = 7;
    wholeMapConfig.whole_map_registration = true;
    wholeMapConfig.whole_map_full_cloud_icp = true;
    wholeMapConfig.require_correspondence_quality = true;
    wholeMapConfig.force_trusted_correspondences = true;
    wholeMapConfig.validate_disjoint_track_holdout = true;
    PostScanMapAlignmentAdapter wholeMapAdapter(wholeMapConfig);
    const bool wholeMapAligned = wholeMapAdapter.Align(
        source, target, nullptr, wholeMapRows, &result, &error);
    if (!wholeMapAligned) {
        std::cerr << "whole-map diagnostic: " << error << " ("
                  << result.diagnostics.rejection_reason << ") source="
                  << result.diagnostics.source_landmarks_seen << "/"
                  << result.diagnostics.source_landmarks_selected << " usable="
                  << result.diagnostics.usable_supplied_correspondences << " pairs="
                  << result.diagnostics.unique_candidate_pairs << " tracks="
                  << result.diagnostics.unique_candidate_tracks << " rejected_quality="
                  << result.diagnostics.quality_rejected_correspondences << " ids="
                  << source.Size() << "/" << wholeMapRows.size() << "\n";
    }
    ok &= Check(wholeMapAligned,
                "one whole-map transform accepts qualified support across track segments and recovery epochs");
    ok &= Check((result.map_from_local.block<3, 1>(0, 3) -
                 Eigen::Vector3f(0.4f, -0.7f, 0.2f)).norm() < 0.001f &&
                    result.verified_local_track_ids.size() == 39,
                "whole-map registration estimates one transform from the combined correspondence set");
    ok &= Check(result.diagnostics.whole_map_full_cloud_icp_attempted &&
                    result.diagnostics.whole_map_full_cloud_icp_accepted &&
                    result.diagnostics.whole_map_full_cloud_source_points == source.Size() &&
                    result.diagnostics.whole_map_full_cloud_target_points == target.Size() &&
                    std::isfinite(result.diagnostics.whole_map_full_cloud_fitness_m2) &&
                    result.diagnostics.whole_map_full_cloud_source_overlap >=
                        wholeMapConfig.minimum_voxel_overlap &&
                    result.diagnostics.registration.heldoutInliers >= 3,
                "metric whole-map ICP uses complete clouds and revalidates held-out identities");
    auto relaxedProfile = wholeMapConfig;
    relaxedProfile.ApplyRelaxedUpdateProfile();
    ok &= Check(relaxedProfile.whole_map_icp_max_correction_translation_m >= 1.0f &&
                    relaxedProfile.whole_map_icp_max_correction_rotation_deg ==
                        wholeMapConfig.whole_map_icp_max_correction_rotation_deg,
                "relaxed whole-map profile permits bounded ICP seed correction while retaining rotation gate");
    auto nonMetricWholeMapConfig = wholeMapConfig;
    nonMetricWholeMapConfig.metric_alignment = false;
    PostScanMapAlignmentAdapter nonMetricWholeMapAdapter(nonMetricWholeMapConfig);
    ok &= Check(!nonMetricWholeMapAdapter.Align(
                    source, target, nullptr, wholeMapRows, &result, &error) &&
                    result.diagnostics.rejection_reason.find("requires a metric") !=
                        std::string::npos,
                "full-cloud rigid ICP refuses a nonmetric whole-map gauge");
    config.require_correspondence_quality = true;
    PostScanMapAlignmentAdapter strict(config);
    ok &= Check(!strict.Align(source, target, nullptr, pairs, &result, &error) &&
                    result.diagnostics.quality_rejected_correspondences == pairs.size(),
                "production quality path rejects missing metadata");
    config.force_trusted_correspondences = true;
    PostScanMapAlignmentAdapter forced(config);
    ok &= Check(!forced.Align(source, target, nullptr, {}, &result, &error) &&
                    result.diagnostics.supplied_correspondences_used,
                "empty trusted input cannot fall back to descriptor registration");
    return ok;
}

bool TestCandidateRankingAndIndependentHoldout() {
    std::vector<Eigen::Vector3f> source, target;
    std::vector<MapUpdater::CorrespondenceCandidate> edges;
    const Eigen::Vector3f expected(0.5f, -0.2f, 0.4f);
    const Eigen::Vector3f localOnly(5.0f, 2.0f, -0.7f);
    for (int index = 0; index < 60; ++index) {
        source.push_back(MakePoint(index));
        target.push_back(MakePoint(index) + expected);
        MapUpdater::CorrespondenceCandidate edge;
        edge.source_index = index; edge.target_index = index;
        edge.support_frames = {10, 20, 30}; edges.push_back(edge);
    }
    // The larger two-frame fit must not displace a qualifying three-frame
    // fit; both hypotheses use exactly the same source-track denominator.
    for (int index = 0; index < 60; ++index) {
        target.push_back(MakePoint(index) + localOnly);
        MapUpdater::CorrespondenceCandidate edge;
        edge.source_index = index; edge.target_index = 60 + index;
        edge.support_frames = {10, 20}; edge.quality_weight = 2.0f;
        edges.push_back(edge);
    }
    MapUpdater::CorrespondenceConsensusConfig config;
    MapUpdater updater; updater.SetMetricAlignment(true);
    float fitness;
    std::vector<int> selected;
    const auto transform = updater.ComputeAlignmentFromCandidateCorrespondences(
        source, target, edges, config, &fitness, &selected);
    bool ok = Check((transform.block<3, 1>(0, 3) - expected).norm() < 0.001f &&
                    updater.GetLastAlignmentDiagnostics().independentSupportFrames == 3 &&
                    selected.size() == source.size(),
                    "independent frame qualification precedes candidate score");
    // Use a clean one-to-one training table with ten disjoint withheld IDs.
    target.resize(60); edges.resize(60);
    for (std::size_t index = 50; index < 60; ++index)
        config.heldout_source_indices.push_back(index);
    MapUpdater clean; clean.SetMetricAlignment(true);
    const auto cleanTransform = clean.ComputeAlignmentFromCandidateCorrespondences(
        source, target, edges, config, &fitness, &selected);
    ok &= Check(clean.GetLastAlignmentDiagnostics().heldoutInliers == 10 &&
                    clean.GetLastAlignmentDiagnostics().trainingSources == 50 &&
                    selected.size() == 60,
                "clean heldout geometry validates the fixed training transform");
    for (std::size_t index = 50; index < 60; ++index)
        target[index] += Eigen::Vector3f(4, -7, 3);
    MapUpdater corrupted; corrupted.SetMetricAlignment(true);
    const auto corruptTransform = corrupted.ComputeAlignmentFromCandidateCorrespondences(
        source, target, edges, config, &fitness, &selected);
    ok &= Check((corruptTransform - cleanTransform).norm() < 1e-6f &&
                    corrupted.GetLastAlignmentDiagnostics().heldoutInliers == 0 &&
                    selected.size() == 50,
                "withheld geometry cannot influence RANSAC, refinement or candidate selection");
    return ok;
}

bool TestStrictTrustedQualityAndIndependentHoldout() {
    VisualFeatureVector local, prior;
    std::vector<uint64_t> ids;
    std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence> pairs;
    const Eigen::Vector3f translation(0.4f, -0.7f, 0.2f);
    for (int index = 0; index < 60; ++index) {
        auto feature = MakeFeature(MakePoint(index), MakeDescriptor(95000 + index),
                                   VisualFeatureLifecycleState::ACTIVE);
        feature.triangulation_position_sigma_m = 0.03f;
        local.push_back(feature);
        prior.push_back(MakeFeature(MakePoint(index) + translation,
                                   MakeDescriptor(96000 + index),
                                   VisualFeatureLifecycleState::ACTIVE));
        ids.push_back(60000 + index);
        for (const int frame : {10, 20, 30}) {
            PostScanMapAlignmentAdapter::LandmarkCorrespondence row;
            row.local_track_id = ids.back();
            row.prior_feature_index = index;
            row.frame_index = frame;
            row.map_id = 7;
            row.coordinate_revision = 8;
            row.capture_coordinate_revision = 2;
            row.segment_id = 4;
            row.recovery_epoch = 3;
            row.query_feature_index = index;
            row.pixel_x = 100.0f + index;
            row.pixel_y = 120.0f + frame;
            row.octave = 0;
            row.inverse_sigma2 = 1.0f;
            row.pnp_reprojection_error_px = 0.4f;
            row.local_reprojection_error_px = 0.2f;
            row.descriptor_distance = 12.0f;
            row.pnp_inlier_ratio = 0.9f;
            row.pnp_spatial_coverage = 0.6f;
            pairs.push_back(row);
        }
    }
    VisualFeatureMap source, target;
    std::string error;
    bool ok = Check(source.SetFeatures(std::move(local), ids, &error) &&
                    target.SetFeatures(prior, &error),
                    "construct strict trusted final-geometry snapshots");
    PostScanMapAlignmentAdapter::Config config;
    config.expected_map_id = 7;
    config.expected_coordinate_revision = 8;
    config.expected_segment_id = 4;
    config.require_correspondence_quality = true;
    config.force_trusted_correspondences = true;
    config.validate_disjoint_track_holdout = true;
    config.maximum_source_position_sigma_m = 0.15f;
    PostScanMapAlignmentAdapter adapter(config);
    PostScanMapAlignmentAdapter::Result result;
    ok &= Check(adapter.Align(source, target, nullptr, pairs, &result, &error),
                "strict production quality and disjoint holdout accept valid support");
    ok &= Check((result.map_from_local.block<3, 1>(0, 3) - translation).norm() < 0.001f &&
                    result.diagnostics.registration.featureMatches == 60 &&
                    result.diagnostics.registration.trainingSources == 48 &&
                    result.diagnostics.registration.heldoutSources == 12 &&
                    result.diagnostics.registration.heldoutInliers == 12 &&
                    result.diagnostics.registration.ransacInliers == 60 &&
                    result.verified_local_track_ids.size() == 60 &&
                    result.verified_correspondences.size() == 180,
                "strict accepted output retains exact selected training and heldout support");
    for (const auto& row : result.verified_correspondences)
        ok &= Check(row.local_track_id == ids[row.prior_feature_index] &&
                        row.query_feature_index == static_cast<int>(row.prior_feature_index) &&
                        row.map_id == 7 && row.coordinate_revision == 8 &&
                        row.capture_coordinate_revision == 2 && row.segment_id == 4 &&
                        row.recovery_epoch == 3 && row.descriptor_distance == 12.0f,
                    "strict verified edge rows preserve capture and final provenance and quality");

    // Registration and fusion use deliberately different uncertainty gates:
    // the weighted registration may use the weaker half of the tracks, while
    // the persistent-map output must contain only the strict 15 cm subset.
    VisualFeatureVector uncertainFeatures = source.Features();
    for (std::size_t index = 30; index < uncertainFeatures.size(); ++index)
        uncertainFeatures[index].triangulation_position_sigma_m = 0.30f;
    VisualFeatureMap uncertainSource;
    ok &= Check(uncertainSource.SetFeatures(std::move(uncertainFeatures), ids,
                                            &error),
                "construct mixed-uncertainty registration snapshot");
    config.maximum_registration_source_position_sigma_m = 0.40f;
    config.maximum_fusion_source_position_sigma_m = 0.15f;
    PostScanMapAlignmentAdapter mixedUncertainty(config);
    PostScanMapAlignmentAdapter::Result mixedResult;
    ok &= Check(mixedUncertainty.Align(uncertainSource, target, nullptr, pairs,
                                       &mixedResult, &error),
                "weighted registration accepts uncertain candidate tracks");
    ok &= Check(mixedResult.diagnostics.registration.featureMatches == 60 &&
                    mixedResult.diagnostics.fusion_eligible_tracks == 30 &&
                    mixedResult.verified_local_track_ids.size() == 30 &&
                    mixedResult.verified_correspondences.size() == 90,
                "strict fusion output excludes uncertain registration-only tracks");

    std::vector<std::pair<uint64_t, std::size_t>> holdoutOrder;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        uint64_t hash = ids[index] + 0x9e3779b97f4a7c15ULL;
        hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
        hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
        holdoutOrder.emplace_back(hash ^ (hash >> 31), index);
    }
    std::sort(holdoutOrder.begin(), holdoutOrder.end());
    for (std::size_t index = 0; index < 12; ++index)
        prior[holdoutOrder[index].second].position += Eigen::Vector3f(4, -7, 3);
    VisualFeatureMap corrupted;
    ok &= Check(corrupted.SetFeatures(std::move(prior), &error),
                "construct heldout-only target corruption");
    ok &= Check(!adapter.Align(source, corrupted, nullptr, pairs, &result, &error) &&
                    result.diagnostics.rejection_reason.find("disjoint") != std::string::npos &&
                    result.diagnostics.registration.trainingSources == 48 &&
                    result.diagnostics.registration.heldoutInliers == 0 &&
                    result.verified_correspondences.empty() &&
                    result.verified_local_track_ids.empty() &&
                    (result.map_from_local - Eigen::Matrix4f::Identity()).norm() == 0.0f,
                "heldout-only corruption rejects training fit and clears downstream support");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= TestIcpFitnessUsesOnlyInRangePairs();
    ok &= TestOptionalPositionUncertaintyComposition();
    ok &= TestPairedAlignmentSeedAndGlobalRandIsolation();
    ok &= TestAlignmentSeedBoundariesAndFallback();
    ok &= TestMetricSe3Alignment();
    ok &= TestNonmetricSim3Alignment();
    ok &= TestInsufficientMatchesRejected();
    ok &= TestLargePriorDescriptorIndexAndBudgets();
    ok &= TestLargeSourceSpatialSamplingBudget();
    ok &= TestSnapshotIdentitiesAndIndependentGeometry();
    ok &= TestFullSourceAndTargetAppearanceBanks();
    ok &= TestTrustedPairTargetBudget();
    ok &= TestMapPointerGeometryGateIsDefault();
    ok &= TestDegenerateAndReflectedCorrespondencesRejected();
    ok &= TestAmbiguousEdgesResolveWithoutInflatingSupport();
    ok &= TestCandidateRankingAndIndependentHoldout();
    ok &= TestStrictTrustedQualityAndIndependentHoldout();
    return ok ? 0 : 1;
}
