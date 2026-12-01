#include "PostScanFrameSupport.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

using namespace ORB_SLAM3;

namespace {

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

Eigen::Vector3f PointForPixel(float u, float v, float depth = 4.0f) {
    return Eigen::Vector3f((u - 320.0f) * depth / 500.0f,
                           (v - 240.0f) * depth / 500.0f, depth);
}

LocalVisualFeatureObservation Observation(uint64_t id, float u, float v) {
    LocalVisualFeatureObservation observation;
    observation.track_id = id;
    observation.pixel = Eigen::Vector2f(u, v);
    return observation;
}

}  // namespace

int main() {
    bool ok = true;
    VisualCameraModel camera;
    camera.fx = camera.fy = 500.0f;
    camera.cx = 320.0f;
    camera.cy = 240.0f;
    camera.width = 640;
    camera.height = 480;

    PostScanFrameSupport::LandmarkPositionMap points;
    PostScanFrameSupport::VerifiedTrackSet verified;
    LocalVisualFeatureObservationVector observations;
    const float pixels[][2] = {
        {80.0f, 80.0f}, {240.0f, 80.0f}, {400.0f, 80.0f},
        {560.0f, 320.0f}, {80.0f, 320.0f}, {400.0f, 320.0f}};
    for (uint64_t index = 0; index < 6; ++index) {
        const Eigen::Vector3f point =
            PointForPixel(pixels[index][0], pixels[index][1]);
        points.emplace(index + 1, point);
        verified.insert(index + 1);
        observations.push_back(
            Observation(index + 1, pixels[index][0], pixels[index][1]));
    }
    const LocalVisualFeatureObservationVector originalObservations = observations;

    PostScanFrameSupport::Result result;
    std::string error;
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "valid frame audit completes");
    ok &= Check(result.frame_supported && result.verified_landmarks == 6 &&
                    result.image_grid_cells >= 3 &&
                    result.geometry_valid_observations == 6,
                "six accurate tracks across image cells support frame");

    points.emplace(20, PointForPixel(270.0f, 350.0f));
    points.emplace(21, PointForPixel(300.0f, 350.0f));
    observations.push_back(Observation(20, 270.0f, 350.0f));
    observations.push_back(Observation(21, 309.0f, 350.0f));
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "new-track geometry audit completes");
    ok &= Check(result.frame_supported && result.verified_landmarks == 6 &&
                    result.observation_supported[6] == 1 &&
                    result.observation_supported[7] == 0 &&
                    result.reprojection_rejected_observations == 1,
                "supported frame admits a consistent new track and rejects a bad pixel");

    std::vector<int> octaves(observations.size(), 0);
    octaves.back() = 4;
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error, &octaves),
                "octave-aware geometry audit completes");
    ok &= Check(result.frame_supported && result.observation_supported[7] == 1,
                "known ORB level normalizes pixel noise before the five-pixel gate");

    observations = originalObservations;

    LocalVisualFeatureObservation duplicate = Observation(1, 600.0f, 450.0f);
    observations.push_back(duplicate);
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "duplicate observation audit completes");
    ok &= Check(result.frame_supported && result.verified_landmarks == 6 &&
                    result.duplicate_track_observations == 1,
                "duplicate track cannot inflate support");

    PostScanFrameSupport::LandmarkPositionMap badDepth = points;
    badDepth[1].z() = -1.0f;
    observations.resize(6);
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, badDepth, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "negative depth audit completes");
    ok &= Check(!result.observation_supported[0] &&
                    result.nonpositive_depth_observations == 1,
                "nonpositive depth is rejected");

    observations[0].pixel = Eigen::Vector2f(1000.0f, 1000.0f);
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "bad pixel audit completes");
    ok &= Check(!result.observation_supported[0] &&
                    result.bad_pixel_observations == 1,
                "out of image pixel is rejected");

    observations = originalObservations;
    observations.resize(5);
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "weak frame audit completes");
    ok &= Check(!result.frame_supported && result.verified_landmarks == 5 &&
                    std::all_of(result.observation_supported.begin(),
                                result.observation_supported.end(),
                                [](uint8_t value) { return value == 0; }),
                "weak frame clears all positive observation permissions");

    observations = originalObservations;
    observations.push_back(Observation(20, 270.0f, 350.0f));
    const PostScanFrameSupport::VerifiedTrackSet noVerifiedTracks;
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, noVerifiedTracks,
                    PostScanFrameSupport::Config(), &result, &error),
                "unverified frame geometry audit completes");
    ok &= Check(!result.frame_supported && result.verified_landmarks == 0 &&
                    result.geometry_valid_observations == 7 &&
                    std::all_of(result.observation_supported.begin(),
                                result.observation_supported.end(),
                                [](uint8_t value) { return value == 0; }),
                "unverified geometry cannot authorize a frame or its new points");

    auto expansionConfig = PostScanFrameSupport::Config();
    expansionConfig.accepted_whole_map_alignment = true;
    LocalVisualFeatureObservationVector expansionObservations;
    for (uint64_t index = 0; index < 12; ++index) {
        const float u = 60.0f + 140.0f * static_cast<float>(index % 4);
        const float v = 60.0f + 140.0f * static_cast<float>(index / 4);
        points.emplace(index + 100, PointForPixel(u, v));
        expansionObservations.push_back(Observation(index + 100, u, v));
    }
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, expansionObservations,
                    noVerifiedTracks, expansionConfig, &result, &error) &&
                    result.frame_supported && result.supported_by_whole_map &&
                    result.local_landmarks == 12 && result.verified_landmarks == 0,
                "accepted whole-map alignment admits distributed local expansion");
    expansionObservations.pop_back();
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, expansionObservations,
                    noVerifiedTracks, expansionConfig, &result, &error) &&
                    !result.frame_supported,
                "whole-map expansion still rejects insufficient local geometry");
    expansionObservations.assign(12, Observation(100, 60.0f, 60.0f));
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, expansionObservations,
                    noVerifiedTracks, expansionConfig, &result, &error) &&
                    !result.frame_supported && result.local_landmarks == 1,
                "duplicate local pixels cannot fabricate expansion support");

    observations.clear();
    for (int index = 0; index < 12; ++index) {
        observations.push_back(Observation(1, 80.0f, 80.0f));
    }
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "repeated ID frame audit completes");
    ok &= Check(!result.frame_supported && result.verified_landmarks == 1 &&
                    result.duplicate_track_observations == 11 &&
                    result.image_grid_cells == 1,
                "many copies of one accurate track cannot invent support or coverage");

    observations.clear();
    auto clusteredPoints = points;
    for (uint64_t index = 0; index < 6; ++index) {
        const float u = 65.0f + 8.0f * index;
        clusteredPoints[index + 1] = PointForPixel(u, 70.0f);
        observations.push_back(Observation(index + 1, u, 70.0f));
    }
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, clusteredPoints, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "clustered frame audit completes");
    ok &= Check(!result.frame_supported && result.verified_landmarks == 6 &&
                    result.image_grid_cells == 1,
                "six verified points in one image cell do not support a frame");

    auto nonfinitePoints = points;
    nonfinitePoints[1].x() = std::numeric_limits<float>::quiet_NaN();
    observations = originalObservations;
    ok &= Check(PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), camera, nonfinitePoints, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error),
                "nonfinite point audit completes safely");
    ok &= Check(!result.frame_supported &&
                    result.missing_landmark_observations == 1,
                "nonfinite final point cannot count toward frame support");

    VisualCameraModel invalidCamera = camera;
    invalidCamera.fx = 0.0f;
    ok &= Check(!PostScanFrameSupport::Evaluate(
                    Sophus::SE3f(), invalidCamera, points, observations, verified,
                    PostScanFrameSupport::Config(), &result, &error) &&
                    !result.frame_supported && result.observation_supported.empty(),
                "invalid intrinsics reject audit without stale permissions");

    return ok ? 0 : 1;
}
