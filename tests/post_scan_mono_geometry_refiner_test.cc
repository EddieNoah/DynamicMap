#include "PostScanMonoGeometryRefiner.h"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>

using namespace ORB_SLAM3;

namespace {

PostScanLocalMapSnapshot::Observation MakeObservation(
    uint64_t keyframeId, double timestamp, const Eigen::Matrix4f& pose,
    const Eigen::Vector3f& point) {
    PostScanLocalMapSnapshot::Observation observation;
    observation.keyframe_id = keyframeId;
    observation.timestamp = timestamp;
    observation.camera_from_local = pose;
    observation.fx = 100.0f;
    observation.fy = 100.0f;
    observation.cx = 0.0f;
    observation.cy = 0.0f;
    const Eigen::Vector3f cameraPoint =
        pose.block<3,3>(0,0)*point + pose.block<3,1>(0,3);
    observation.pixel = Eigen::Vector2f(
        observation.fx*cameraPoint.x()/cameraPoint.z(),
        observation.fy*cameraPoint.y()/cameraPoint.z());
    observation.inverse_sigma2 = 1.0f;
    return observation;
}

bool Check(bool condition, const char* message) {
    if (condition) return true;
    std::cerr << message << std::endl;
    return false;
}

}  // namespace

int main() {
    PostScanLocalMapSnapshot::LandmarkVector landmarks;
    Eigen::Matrix4f first = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f second = Eigen::Matrix4f::Identity();
    second(0,3) = -0.5f;
    PostScanMonoGeometryRefiner::AnchorVector anchors;
    for (uint64_t index = 0; index < 8; ++index) {
        const Eigen::Vector3f point(
            -0.8f + 0.23f*static_cast<float>(index % 4),
            -0.4f + 0.25f*static_cast<float>(index / 4),
            4.0f + 0.15f*static_cast<float>(index % 3));
        PostScanLocalMapSnapshot::Landmark landmark;
        landmark.id = index + 1;
        landmark.position = point;
        landmark.observations.push_back(MakeObservation(10,0.0,first,point));
        landmark.observations.push_back(MakeObservation(20,1.0,second,point));
        landmarks.push_back(std::move(landmark));
        PostScanMonoGeometryRefiner::Anchor anchor;
        anchor.local_track_id = index + 1;
        anchor.target_position = point + Eigen::Vector3f(1.0f,0.0f,0.0f);
        anchors.push_back(std::move(anchor));
    }

    const auto original = landmarks;
    PostScanMonoGeometryRefiner::Config config;
    config.minimum_pose_observations = 1;
    config.maximum_iterations = 2;
    PostScanMonoGeometryRefiner::Report report;
    std::string error;
    if (!Check(PostScanMonoGeometryRefiner::Refine(
                   &landmarks, anchors, config, &report, &error),
               "refiner returned failure")) return 1;
    if (!Check(report.accepted && report.coarse_transform_applied,
               "anchor-supported coarse refinement was not accepted")) return 1;
    if (!Check(report.final_cost < report.initial_cost,
               "refinement cost did not decrease")) return 1;
    if (!Check(report.maximum_pose_translation_correction_m <=
                   config.maximum_pose_translation_correction_m + 1e-4f &&
               report.maximum_pose_rotation_correction_deg <=
                   config.maximum_pose_rotation_correction_deg + 1e-3f,
               "accepted pose correction exceeded configured limit")) return 1;
    if (!Check((landmarks.front().position -
                (original.front().position + Eigen::Vector3f(1,0,0))).norm() < 1e-3f,
               "coarse anchor transform did not move the value snapshot")) return 1;

    PostScanMonoGeometryRefiner::AnchorVector noAnchors;
    auto unchanged = original;
    PostScanMonoGeometryRefiner::Report rejected;
    if (!Check(PostScanMonoGeometryRefiner::Refine(
                   &unchanged, noAnchors, config, &rejected, &error),
               "empty-anchor refiner returned failure")) return 1;
    if (!Check(!rejected.accepted &&
               (unchanged.front().position-original.front().position).norm() < 1e-6f,
               "unanchored refinement leaked a temporary update")) return 1;

    // A behind-camera observation must contribute a penalty rather than being
    // silently omitted from the objective. The exact valid views alone do not
    // justify accepting a snapshot that still contains this invalid row.
    auto invalidDepth = original;
    Eigen::Matrix4f behind = Eigen::Matrix4f::Identity();
    behind.block<3,3>(0,0) =
        Eigen::AngleAxisf(3.14159265358979323846f,
                          Eigen::Vector3f::UnitY()).toRotationMatrix();
    for (auto& landmark : invalidDepth)
        landmark.observations.push_back(MakeObservation(
            30, 2.0, behind, landmark.position));
    PostScanMonoGeometryRefiner::Report invalidReport;
    if (!Check(PostScanMonoGeometryRefiner::Refine(
                   &invalidDepth, noAnchors, config, &invalidReport, &error),
               "invalid-depth refinement returned failure")) return 1;
    if (!Check(!invalidReport.accepted &&
               (invalidDepth.front().position-original.front().position).norm() < 1e-6f,
               "invalid-depth refinement was accepted or leaked an update")) return 1;
    return 0;
}
