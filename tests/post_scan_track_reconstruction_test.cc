#include "PostScanTrackReconstruction.h"
#include "System.h"

#include <boost/filesystem.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <tuple>

using namespace ORB_SLAM3;

namespace {
using Reconstruction = PostScanTrackReconstruction;
using Correspondence = PostScanMapAlignmentAdapter::LandmarkCorrespondence;

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

VisualCameraModel Camera() {
    VisualCameraModel camera;
    camera.fx = 500; camera.fy = 510; camera.cx = 320; camera.cy = 240;
    camera.width = 640; camera.height = 480;
    return camera;
}

struct Fixture {
    ExplorationSubmapFrameVector frames;
    FinalizedFramePoseVector poses;
    std::vector<Correspondence> pairs;
};

Fixture MakeFixture(int count = 31, int firstIndex = 0, uint64_t track = 42,
    float baseline = 0.04f, Eigen::Vector3f truth = Eigen::Vector3f(0.1f,0.2f,4.0f)) {
    Fixture fixture;
    const auto camera = Camera();
    for (int index = 0; index < count; ++index) {
        ExplorationSubmapFrame frame;
        frame.frame_index = firstIndex+index;
        frame.timestamp = 0.1*(frame.frame_index+1);
        frame.map_id = 7;
        frame.coordinate_revision = 2;
        frame.visual_recovery_epoch = 3;
        frame.pose_valid = true;
        frame.metric_ready = true;
        // The archived geometry is deliberately unrelated to final geometry.
        frame.camera_from_local = Sophus::SE3f(Eigen::Matrix3f::Identity(),Eigen::Vector3f(99,99,99));
        frame.prior_camera_from_map = frame.camera_from_local;
        FinalizedFramePose pose;
        pose.timestamp = frame.timestamp;
        pose.map_id = frame.map_id;
        pose.coordinate_revision = 8;
        pose.pose_valid = true;
        pose.lost = false;
        pose.camera_from_world = Sophus::SE3f(Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(-baseline*index,0,0));
        const Eigen::Vector3f cameraPoint = pose.camera_from_world*truth;
        ExplorationSubmapFeature feature;
        feature.track_id = track;
        feature.octave = 0;
        feature.descriptor = cv::Mat(1,32,CV_8U,cv::Scalar(index+19)).clone();
        feature.pixel = Eigen::Vector2f(camera.fx*cameraPoint.x()/cameraPoint.z()+camera.cx,
            camera.fy*cameraPoint.y()/cameraPoint.z()+camera.cy);
        feature.local_position = Eigen::Vector3f(-90,80,-7);
        feature.has_local_position = true;
        frame.features.push_back(feature);
        fixture.frames.push_back(std::move(frame));
        fixture.poses.push_back(std::move(pose));
        Correspondence pair;
        pair.local_track_id = track;
        pair.prior_feature_index = 9;
        pair.frame_index = firstIndex+index;
        pair.map_id = 7;
        pair.coordinate_revision = 2;
        pair.recovery_epoch = 3;
        pair.query_feature_index = 0;
        pair.pixel_x = feature.pixel.x(); pair.pixel_y = feature.pixel.y();
        pair.octave = 0;
        pair.pnp_reprojection_error_px = 0.2f;
        pair.descriptor_distance = 12;
        pair.pnp_inlier_ratio = 0.8f;
        fixture.pairs.push_back(pair);
    }
    return fixture;
}

Reconstruction::Config Config() {
    Reconstruction::Config config;
    config.map_id = 7;
    config.final_coordinate_revision = 8;
    return config;
}

bool Build(const Fixture& fixture, Reconstruction::SegmentVector* segments,
           const Reconstruction::Config& config = Config(),
           const PostScanLocalMapSnapshot::LandmarkVector& live = {}) {
    std::string error;
    const bool built = Reconstruction::Build(fixture.frames,fixture.poses,live,
        fixture.pairs,Camera(),config,segments,&error);
    if (!built) std::cerr << "Build error: " << error << '\n';
    return built;
}

std::size_t OutputTracks(const Reconstruction::SegmentVector& segments) {
    std::size_t count = 0;
    for (const auto& segment : segments) count += segment.report.output_tracks;
    return count;
}

bool TestMissingAtlasTrackAndReadOnlyGeometry() {
    auto fixture = MakeFixture();
    const auto originalPixel = fixture.frames[10].features[0].pixel;
    const auto originalArchived = fixture.frames[10].features[0].local_position;
    const auto originalPose = fixture.poses[10].camera_from_world.matrix();
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments),"pixel-only track build succeeds")) return false;
    if (!Check(segments.size() == 1 && segments[0].snapshot.Size() == 1,
        "missing Atlas track is reconstructed into one independent segment")) return false;
    const auto& segment = segments[0];
    const auto& track = segment.report.tracks[0];
    if (!Check((segment.snapshot.Features()[0].position-Eigen::Vector3f(0.1f,0.2f,4)).norm() < 1.0e-4f &&
        segment.snapshot.TransientMapPointIds() == std::vector<uint64_t>{42},
        "final pixels and poses recover geometry and original track identity")) return false;
    if (!Check(track.accepted && track.missing_live_landmark && track.fitting_frames == 5 &&
        track.holdout_frames == 2 && track.holdout_normalized_error_max < 1.0e-3f &&
        segment.report.missing_live_landmarks == 1,
        "audit preserves independent holdout evidence for missing tracks")) return false;
    if (!Check(segment.correspondences.size() == fixture.pairs.size() &&
        segment.correspondences[0].coordinate_revision == 8 &&
        segment.correspondences[0].capture_coordinate_revision == 2 &&
        segment.correspondences[0].local_reprojection_error_px < 1.0e-3f,
        "final geometry provenance remains distinct from capture provenance")) return false;
    if (!Check(segment.training_landmarks.size() == 1 &&
        segment.training_landmarks[0].observations.size() == track.fitting_frames &&
        track.holdout_frame_ids == std::vector<int>({0,30}),
        "accepted training evidence exposes exact identities without held-out observations")) return false;
    PostScanLocalMapSnapshot::Landmark old;
    old.id = 42;
    old.position = Eigen::Vector3f(100,-100,200);
    Reconstruction::SegmentVector withLive;
    if (!Check(Build(fixture,&withLive,Config(),{old}) &&
        (withLive[0].snapshot.Features()[0].position-segment.snapshot.Features()[0].position).norm() == 0 &&
        !withLive[0].report.tracks[0].missing_live_landmark,
        "live coordinates affect only membership diagnostics")) return false;
    return Check((fixture.frames[10].features[0].pixel-originalPixel).norm() == 0 &&
        (fixture.frames[10].features[0].local_position-originalArchived).norm() == 0 &&
        fixture.poses[10].camera_from_world.matrix().isApprox(originalPose) &&
        fixture.pairs[0].coordinate_revision == 2 && old.position.x() == 100,
        "archive, poses, identities and live seeds remain read-only");
}

bool TestContiguousStableSegmentsRemainIndependent() {
    Fixture fixture;
    for (int group = 0; group < 4; ++group) {
        auto part = MakeFixture(31,31*group,42);
        for (auto& frame : part.frames) {
            frame.coordinate_revision = group == 0 ? 2 : 4;
            frame.visual_recovery_epoch = group <= 1 ? 3 : 5;
        }
        if (group == 3) part.frames.front().pose_jump_reset = true;
        for (auto& pair : part.pairs) {
            pair.coordinate_revision = group == 0 ? 2 : 4;
            pair.recovery_epoch = group <= 1 ? 3 : 5;
        }
        for (auto& pose : part.poses) pose.coordinate_revision = group == 0 ? 8 : 9;
        fixture.frames.insert(fixture.frames.end(),part.frames.begin(),part.frames.end());
        fixture.poses.insert(fixture.poses.end(),part.poses.begin(),part.poses.end());
        fixture.pairs.insert(fixture.pairs.end(),part.pairs.begin(),part.pairs.end());
    }
    Reconstruction::SegmentVector segments;
    auto config = Config();
    config.final_coordinate_revision = std::numeric_limits<uint64_t>::max();
    if (!Check(Build(fixture,&segments,config) && segments.size() == 4 && OutputTracks(segments) == 4,
        "final gauge, recovery and pose reset split the same track into independent segments")) return false;
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const auto& segment = segments[index];
        if (!Check(segment.segment_id == index && segment.first_frame_slot == 31*index &&
            segment.last_frame_slot == 31*index+30 && segment.frame_indices.size() == 31 &&
            segment.correspondences.size() == 31 && segment.correspondences[0].segment_id == index,
            "segment source, exact frame range and correspondence provenance stay together")) return false;
    }
    return true;
}

bool TestCaptureRevisionTransitionsReconstructInFinalGauge() {
    auto fixture = MakeFixture();
    Reconstruction::SegmentVector baseline, rebuilt;
    if (!Check(Build(fixture,&baseline) && OutputTracks(baseline) == 1,
        "homogeneous capture baseline reconstructs a qualified track")) return false;
    for (std::size_t index = 0; index < fixture.frames.size(); ++index) {
        // Ordinary online BA can publish a new capture revision every frame.
        // All final poses are independently resolved into the same map/gauge.
        fixture.frames[index].coordinate_revision = 2+index;
        fixture.pairs[index].coordinate_revision = 2+index;
        fixture.pairs[index].capture_coordinate_revision = 2+index;
    }
    auto forgedExplicit = fixture.pairs[15];
    forgedExplicit.capture_coordinate_revision = fixture.frames[0].coordinate_revision;
    auto forgedLegacy = fixture.pairs[16];
    forgedLegacy.capture_coordinate_revision = std::numeric_limits<uint64_t>::max();
    forgedLegacy.coordinate_revision = fixture.frames[0].coordinate_revision;
    fixture.pairs.push_back(forgedExplicit);
    fixture.pairs.push_back(forgedLegacy);
    if (!Check(Build(fixture,&rebuilt) && rebuilt.size() == 1 && OutputTracks(rebuilt) == 1,
        "harmless capture revisions do not strand a long track in single-frame segments")) return false;
    const auto& segment = rebuilt[0];
    const auto& audit = segment.report.tracks[0];
    const auto& original = baseline[0].report.tracks[0];
    if (!Check(segment.frame_capture_coordinate_revisions.size() == fixture.frames.size() &&
        segment.correspondences.size() == fixture.frames.size() &&
        segment.report.mixed_provenance_correspondences == 2 &&
        audit.fit_frame_ids == original.fit_frame_ids &&
        audit.holdout_frame_ids == original.holdout_frame_ids &&
        audit.fitting_frames >= 3 && audit.holdout_frames >= 2 &&
        audit.position_sigma_m == original.position_sigma_m &&
        segment.snapshot.Features()[0].position.isApprox(baseline[0].snapshot.Features()[0].position,0),
        "revision regrouping retains identical fit/holdout gates and rejects forged frame provenance")) return false;
    for (const auto& row : segment.correspondences)
        if (!Check(row.coordinate_revision == 8 && row.capture_coordinate_revision ==
                fixture.frames[static_cast<std::size_t>(row.frame_index)].coordinate_revision &&
            segment.MatchesCaptureRevision(row.frame_index,row.capture_coordinate_revision),
            "each resolved row preserves its own archived capture revision")) return false;
    if (!Check(!segment.MatchesCaptureRevision(15,segment.capture_coordinate_revision) &&
        !segment.MatchesCaptureRevision(99,segment.capture_coordinate_revision),
        "a mixed segment cannot substitute the first capture revision or an absent frame")) return false;
    const int held = audit.holdout_frame_ids.front();
    fixture.frames[static_cast<std::size_t>(held)].features[0].pixel.x() += 20;
    fixture.pairs[static_cast<std::size_t>(held)].pixel_x += 20;
    return Check(Build(fixture,&rebuilt) && rebuilt.size() == 1 && OutputTracks(rebuilt) == 0 &&
        rebuilt[0].report.rejected_holdout == 1 &&
        rebuilt[0].report.tracks[0].fit_frame_ids == original.fit_frame_ids &&
        rebuilt[0].report.tracks[0].holdout_frame_ids == original.holdout_frame_ids,
        "mixed-revision grouping cannot use holdout outliers to refit or relax the audit");
}

bool TestMapAndFrameGapBoundariesRemainIndependent() {
    auto fixture = MakeFixture(62);
    auto config = Config();
    config.map_id = std::numeric_limits<uint64_t>::max();
    for (std::size_t index = 31; index < fixture.frames.size(); ++index) {
        fixture.frames[index].map_id = 11;
        fixture.poses[index].map_id = 11;
        fixture.pairs[index].map_id = 11;
    }
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments,config) && segments.size() == 2 && OutputTracks(segments) == 2 &&
        segments[0].map_id == 7 && segments[1].map_id == 11,
        "same final revision never joins different Atlas maps")) return false;
    fixture = MakeFixture(62);
    for (std::size_t index = 31; index < fixture.frames.size(); ++index) {
        ++fixture.frames[index].frame_index;
        fixture.frames[index].timestamp += 0.1;
        fixture.poses[index].timestamp = fixture.frames[index].timestamp;
        ++fixture.pairs[index].frame_index;
    }
    return Check(Build(fixture,&segments) && segments.size() == 2 && OutputTracks(segments) == 2 &&
        segments[0].last_frame_index == 30 && segments[1].first_frame_index == 32,
        "missing archive frames remain a reconstruction boundary in one final gauge");
}

bool TestMapFilteringKeepsArchiveSlotsAndIdealPixels() {
    auto fixture = MakeFixture(62);
    for (std::size_t index = 0; index < 31; ++index) {
        fixture.frames[index].map_id = 11;
        fixture.poses[index].map_id = 11;
        fixture.pairs[index].map_id = 11;
    }
    auto camera = Camera();
    // Archive pixels are already ideal even when runtime calibration has
    // nonzero distortion, so geometry must not undistort them again.
    camera.distortion = {0.1f,-0.03f,0.002f,0.001f};
    Reconstruction::SegmentVector segments;
    std::string error;
    if (!Check(Reconstruction::Build(fixture.frames,fixture.poses,{},fixture.pairs,camera,
        Config(),&segments,&error) && segments.size() == 1 && OutputTracks(segments) == 1,
        "configured map excludes other map segments while using ideal archived pixels")) return false;
    const auto& segment = segments[0];
    return Check(segment.first_frame_slot == 31 && segment.last_frame_slot == 61 &&
        segment.first_frame_index == 31 && segment.last_frame_index == 61 &&
        segment.correspondences.size() == 31 &&
        (segment.snapshot.Features()[0].position-Eigen::Vector3f(0.1f,0.2f,4)).norm() < 1.0e-4f,
        "filtered segment keeps original archive slots and calibrated final geometry");
}

bool TestExactFeatureIdentityAndAmbiguousLegacyRows() {
    auto fixture = MakeFixture();
    auto second = fixture.frames[0].features[0];
    second.pixel.x() += 0.25f;
    second.octave = 1;
    fixture.frames[0].features.push_back(second);
    Correspondence ambiguous = fixture.pairs[0];
    ambiguous.query_feature_index = -1;
    ambiguous.pixel_x = ambiguous.pixel_y = -1;
    ambiguous.octave = -1;
    fixture.pairs.push_back(ambiguous);
    Correspondence uniquePixel = ambiguous;
    uniquePixel.pixel_x = second.pixel.x(); uniquePixel.pixel_y = second.pixel.y();
    fixture.pairs.push_back(uniquePixel);
    Correspondence wrongExact = fixture.pairs[0];
    wrongExact.query_feature_index = 1;
    fixture.pairs.push_back(wrongExact);
    Correspondence wrongRevision = fixture.pairs[1];
    wrongRevision.coordinate_revision = 6;
    fixture.pairs.push_back(wrongRevision);
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments) && segments.size() == 1 && OutputTracks(segments) == 1,
        "duplicate same-track rows never invent independent camera support")) return false;
    const auto& segment = segments[0];
    return Check(segment.report.duplicate_track_frame_features == 1 &&
        segment.report.ambiguous_feature_identities == 2 &&
        segment.report.mixed_provenance_correspondences == 1 &&
        segment.correspondences.size() == 32 && segment.correspondences.back().query_feature_index == 1,
        "exact row and unique legacy pixel resolve safely while ambiguous and mixed rows are rejected");
}

bool TestHeldOutPixelsCannotLeakIntoFit() {
    auto fixture = MakeFixture();
    // Greedy gap-5 support is {0,5,10,15,20,25,30}; first/latest are held out.
    fixture.frames[0].features[0].pixel.x() += 15;
    fixture.pairs[0].pixel_x += 15;
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments) && segments.size() == 1 && OutputTracks(segments) == 0,
        "an independently held-out outlier rejects otherwise perfect fitting geometry")) return false;
    const auto& report = segments[0].report;
    return Check(report.rejected_holdout == 1 && report.tracks[0].fitting_frames == 5 &&
        report.tracks[0].holdout_normalized_error_max > 14 &&
        report.rejected_fitting_geometry == 0 && !report.rejection_reason.empty(),
        "failed holdout evidence is reported separately from fitting residuals");
}

void SetCameraCenter(Fixture* fixture, std::size_t index, float centerX,
                     const Eigen::Vector3f& truth = Eigen::Vector3f(0.1f,0.2f,4.0f)) {
    fixture->poses[index].camera_from_world = Sophus::SE3f(Eigen::Matrix3f::Identity(),
        Eigen::Vector3f(-centerX,0,0));
    const auto camera = Camera();
    const Eigen::Vector3f cameraPoint = fixture->poses[index].camera_from_world*truth;
    auto& feature = fixture->frames[index].features[0];
    feature.pixel = Eigen::Vector2f(camera.fx*cameraPoint.x()/cameraPoint.z()+camera.cx,
        camera.fy*cameraPoint.y()/cameraPoint.z()+camera.cy);
    fixture->pairs[index].pixel_x = feature.pixel.x();
    fixture->pairs[index].pixel_y = feature.pixel.y();
}

bool TestLateSingletonAssociationNeedsIndependentValidation() {
    auto fixture = MakeFixture(131);
    // Keep the reappearing landmark inside the camera image and the absent
    // interval's camera history continuous; invalid pixels are not holdouts.
    for (std::size_t index = 31; index <= 130; ++index)
        SetCameraCenter(&fixture,index,1.2f+0.8f*static_cast<float>(index-30)/100.0f);
    // Archive/camera history remains continuous, but this landmark has an
    // early cluster and one reappearance after a long observation gap.
    for (std::size_t index = 31; index < 130; ++index)
        fixture.frames[index].features.clear();
    fixture.pairs.erase(std::remove_if(fixture.pairs.begin(),fixture.pairs.end(),
        [](const Correspondence& pair) { return pair.frame_index > 30 && pair.frame_index < 130; }),
        fixture.pairs.end());
    Reconstruction::SegmentVector correct, aliased;
    if (!Check(Build(fixture,&correct) && OutputTracks(correct) == 1 &&
        correct[0].report.tracks[0].holdout_frame_ids == std::vector<int>({0,130}) &&
        (correct[0].snapshot.Features()[0].position-Eigen::Vector3f(0.1f,0.2f,4)).norm() < 1e-4f,
        "a correct long-gap static observation remains independently validated")) return false;
    const auto& accepted = correct[0].report.tracks[0];
    // Same initial bearing, different depth at the later reappearance.
    // The late camera gives an approximately 21-pixel error against the true
    // early-cluster point, so it must be validation rather than training.
    SetCameraCenter(&fixture,130,2.0f,Eigen::Vector3f(0.109f,0.218f,4.36f));
    if (!Check(Build(fixture,&aliased) && OutputTracks(aliased) == 0 &&
        aliased[0].report.rejected_holdout == 1 &&
        aliased[0].report.rejected_fitting_geometry == 0 &&
        aliased[0].report.rejected_position_sigma == 0 &&
        aliased[0].report.tracks[0].holdout_normalized_error_max > 18,
        "long-gap singleton alias is rejected by existing heldout pixels, not a new gate")) return false;
    const auto& rejected = aliased[0].report.tracks[0];
    if (!Check(rejected.fit_frame_ids == accepted.fit_frame_ids &&
        rejected.holdout_frame_ids == accepted.holdout_frame_ids &&
        rejected.position_sigma_m == accepted.position_sigma_m,
        "late alias cannot change the frozen fitting selection or its uncertainty")) return false;
    for (const auto& image : aliased[0].image_support_observations)
        if (!Check(image.frame_index >= 5 && image.frame_index <= 30,
            "first/latest heldout neighborhoods stay absent from image rematching support")) return false;
    return true;
}

bool TestExtraHoldoutsSpanObservationInterval() {
    const auto fixture = MakeFixture(41);
    auto config = Config();
    config.minimum_holdout_frames = 3;
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments,config) && OutputTracks(segments) == 1 &&
        segments[0].report.tracks[0].holdout_frame_ids == std::vector<int>({0,20,40}),
        "additional heldout identities remain evenly spaced between temporal endpoints")) return false;
    const auto& track = segments[0].report.tracks[0];
    for (const auto& observation : segments[0].training_landmarks[0].observations)
        for (const int held : track.holdout_frame_ids)
            if (!Check(std::abs(static_cast<int>(observation.keyframe_id)-held) >= 5,
                "every extra holdout preserves the original independent training gap")) return false;
    return true;
}

bool TestGeometrySelectionRecoversRealOffLatticeBaseline() {
    auto fixture = MakeFixture();
    for (std::size_t index = 0; index < fixture.frames.size(); ++index) SetCameraCenter(&fixture,index,0);
    SetCameraCenter(&fixture,6,-0.8f);
    SetCameraCenter(&fixture,24,0.8f);
    auto temporalConfig = Config();
    temporalConfig.geometry_aware_selection = false;
    Reconstruction::SegmentVector temporal, geometric;
    if (!Check(Build(fixture,&temporal,temporalConfig) && OutputTracks(temporal) == 0,
        "old earliest temporal lattice has no depth baseline despite real unsampled views")) return false;
    if (!Check(Build(fixture,&geometric) && OutputTracks(geometric) == 1,
        "one geometry-aware training selection recovers actual off-lattice multiview support")) return false;
    const auto& track = geometric[0].report.tracks[0];
    if (!Check(std::find(track.fit_frame_ids.begin(),track.fit_frame_ids.end(),6) != track.fit_frame_ids.end() &&
        std::find(track.fit_frame_ids.begin(),track.fit_frame_ids.end(),24) != track.fit_frame_ids.end() &&
        track.holdout_frame_ids == temporal[0].report.tracks[0].holdout_frame_ids &&
        track.fit_maximum_baseline_m > 1.59f && track.fit_maximum_ray_angle_deg > 20 &&
        track.position_sigma_m > 0 && track.position_sigma_m <= 0.15f &&
        (geometric[0].snapshot.Features()[0].position-Eigen::Vector3f(0.1f,0.2f,4)).norm() < 1.0e-4f,
        "geometry score preserves frozen holdouts and selects three real well-separated rays")) return false;
    std::vector<int> allFrames = track.fit_frame_ids;
    allFrames.insert(allFrames.end(),track.holdout_frame_ids.begin(),track.holdout_frame_ids.end());
    std::sort(allFrames.begin(),allFrames.end());
    for (std::size_t index = 1; index < allFrames.size(); ++index)
        if (!Check(allFrames[index]-allFrames[index-1] >= 5,
            "geometric fitting and frozen holdouts obey the existing temporal independence gap")) return false;
    return true;
}

bool TestSelectionUsesOctaveQualityAndRetainsMultipleViews() {
    auto fixture = MakeFixture(36);
    for (const int index : {0,5,25,30,35}) {
        fixture.frames[index].features[0].octave = 8;
        fixture.pairs[index].octave = 8;
    }
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments) && OutputTracks(segments) == 1,
        "real high-quality off-lattice frames yield conditioned observable geometry")) return false;
    const auto& track = segments[0].report.tracks[0];
    bool offLattice = false;
    for (const int index : track.fit_frame_ids) {
        offLattice = offLattice || index%5 != 0;
        if (!Check(fixture.frames[index].features[0].octave == 0,
            "training score accounts for original octave variance")) return false;
    }
    return Check(offLattice && track.fitting_frames >= 4 && track.training_candidate_frames > track.fitting_frames,
        "selection retains more than the minimum fitting support without reverting to earliest sampling");
}

bool TestHeldOutPixelAndPoseNeverChangeTrainingGeometry() {
    auto fixture = MakeFixture();
    Reconstruction::SegmentVector baseline, changed, rejected;
    if (!Check(Build(fixture,&baseline) && OutputTracks(baseline) == 1,
        "fit-only holdout independence baseline builds")) return false;
    fixture.frames[0].features[0].pixel.x() += 1.0f;
    fixture.poses[0].camera_from_world = Sophus::SE3f(Eigen::Matrix3f::Identity(),
        fixture.poses[0].camera_from_world.translation()+Eigen::Vector3f(0.002f,0,0));
    if (!Check(Build(fixture,&changed) && OutputTracks(changed) == 1,
        "small held-out perturbation passes unchanged audit limits")) return false;
    const auto& before = baseline[0].report.tracks[0];
    const auto& after = changed[0].report.tracks[0];
    if (!Check(before.fit_frame_ids == after.fit_frame_ids &&
        before.holdout_frame_ids == after.holdout_frame_ids && before.fit_selection_score == after.fit_selection_score &&
        (baseline[0].snapshot.Features()[0].position-changed[0].snapshot.Features()[0].position).norm() == 0 &&
        before.position_sigma_m == after.position_sigma_m && after.holdout_normalized_error_max > 0.5f,
        "held-out pixels and camera poses influence only their independent audit, not training scores or XYZ")) return false;
    fixture.frames[0].features[0].pixel.x() += 20;
    if (!Check(Build(fixture,&rejected) && OutputTracks(rejected) == 0 &&
        rejected[0].report.rejected_holdout == 1,
        "large held-out error rejects the fixed training hypothesis")) return false;
    return Check(rejected[0].report.tracks[0].fit_frame_ids == before.fit_frame_ids &&
        rejected[0].report.tracks[0].holdout_frame_ids == before.holdout_frame_ids &&
        rejected[0].report.tracks[0].fit_selection_score == before.fit_selection_score,
        "failed held-out audit cannot reselect views or try a second training group");
}

bool TestPoseMatchingAndBadSegmentIsolation() {
    auto fixture = MakeFixture(62);
    fixture.poses[0].lost = true;
    fixture.poses[1].map_id = 19;
    fixture.poses[2].coordinate_revision = 9;
    fixture.poses[3].pose_valid = false;
    fixture.poses.push_back(fixture.poses[4]);
    fixture.poses.erase(fixture.poses.begin()+5);
    for (std::size_t index = 0; index < 6; ++index) fixture.frames[index].metric_ready = true;
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments) && OutputTracks(segments) == 1,
        "bad finalized frames do not suppress subsequent good segment reconstruction")) return false;
    std::size_t lost = 0, wrongMap = 0, wrongRevision = 0, invalid = 0, ambiguous = 0, missing = 0;
    for (const auto& segment : segments) {
        lost += segment.report.invalid_final_poses;
        wrongMap += segment.report.wrong_map_poses;
        wrongRevision += segment.report.wrong_revision_poses;
        invalid += segment.report.invalid_frames;
        ambiguous += segment.report.ambiguous_final_poses;
        missing += segment.report.missing_final_poses;
    }
    if (!Check(lost == 2 && wrongMap == 1 && wrongRevision == 1 && invalid == 0 &&
        ambiguous == 1 && missing == 1 && segments.back().first_frame_index == 6,
        "lost, wrong-map, wrong-generation, duplicate and missing poses have distinct counters")) return false;
    fixture.frames[6].metric_ready = false;
    fixture.frames[7].timestamp = fixture.frames[8].timestamp;
    if (!Check(Build(fixture,&segments) && OutputTracks(segments) == 1,
        "nonmetric and reused timestamp frames split reliable support safely")) return false;
    std::size_t nonmetric = 0;
    ambiguous = 0;
    for (const auto& segment : segments) {
        nonmetric += segment.report.nonmetric_frames;
        ambiguous += segment.report.ambiguous_final_poses;
    }
    return Check(nonmetric == 1 && ambiguous == 3,
        "a backend timestamp consumed by two archived frames cannot invent support");
}

bool TestMinimumSupportAndSigmaPolicy() {
    auto tooShort = MakeFixture(21);
    auto config = Config();
    config.snapshot_config.geometry.minimum_keyframe_observations = 2;
    Reconstruction::SegmentVector segments;
    if (!Check(Build(tooShort,&segments,config) && OutputTracks(segments) == 1 &&
        segments[0].report.tracks[0].fitting_frames == 3 && segments[0].report.tracks[0].holdout_frames == 2,
        "snapshot legacy minimum cannot reduce independent fitting policy below three views")) return false;
    auto insufficient = MakeFixture(20);
    if (!Check(Build(insufficient,&segments,config) && OutputTracks(segments) == 0 &&
        segments[0].report.rejected_insufficient_frames == 1,
        "four independent frames cannot satisfy fitting and holdout requirements")) return false;
    // Endpoint holdouts leave fitting views inside the observation interval.
    // Keep their parallax above the existing one-degree geometry gate so this
    // fixture still exercises the independent metric uncertainty rejection.
    auto uncertain = MakeFixture(31,0,42,0.04f,Eigen::Vector3f(0.1f,0.2f,30));
    if (!Check(Build(uncertain,&segments) && OutputTracks(segments) == 0 &&
        segments[0].report.rejected_position_sigma == 1,
        "long-range geometry with small metric baseline fails position uncertainty policy")) return false;
    auto pureRotation = MakeFixture(31,0,42,0.0f);
    return Check(Build(pureRotation,&segments) && OutputTracks(segments) == 0,
        "zero-baseline pixels cannot create observable depth");
}

bool TestFrozenImageSupportIsIndependentOfGeometryAcceptance() {
    using ImageIdentity = std::tuple<uint64_t,int,int>;
    const auto identities = [](const Reconstruction::Segment& segment) {
        std::set<ImageIdentity> result;
        for (const auto& image : segment.image_support_observations)
            result.emplace(image.track_id,image.frame_index,image.query_feature_index);
        return result;
    };
    auto fixture = MakeFixture();
    Reconstruction::SegmentVector accepted, heldOutRejected, uncertain, shortTrack;
    if (!Check(Build(fixture,&accepted) && OutputTracks(accepted) == 1,
        "frozen image support baseline retains qualified source geometry")) return false;
    const auto frozen = identities(accepted[0]);
    if (!Check(frozen.size() == 21 && accepted[0].reconstruction_holdout_frame_gap == 5,
        "image support includes clean unselected views outside frozen holdout neighborhoods")) return false;
    for (const auto& image : accepted[0].image_support_observations)
        for (const int held : accepted[0].report.tracks[0].holdout_frame_ids)
            if (!Check(std::abs(image.frame_index-held) >= 5,
                "held-out pixels and neighboring views cannot support prior PnP")) return false;
    fixture.frames[0].features[0].pixel.x() += 20;
    fixture.frames[0].features[0].descriptor.setTo(cv::Scalar(255));
    if (!Check(Build(fixture,&heldOutRejected) && OutputTracks(heldOutRejected) == 0 &&
        heldOutRejected[0].report.rejected_holdout == 1 &&
        identities(heldOutRejected[0]) == frozen,
        "held-out mutation affects geometry audit only, never the raw support identities")) return false;
    if (!Check(Build(MakeFixture(31,0,42,0.04f,Eigen::Vector3f(0.1f,0.2f,30)),&uncertain) &&
        OutputTracks(uncertain) == 0 && uncertain[0].report.rejected_position_sigma == 1 &&
        identities(uncertain[0]) == frozen && uncertain[0].training_landmarks.empty(),
        "position-sigma rejection does not discard image-only pose support or create sources")) return false;
    auto shortFixture = MakeFixture(4);
    if (!Check(Build(shortFixture,&shortTrack) && OutputTracks(shortTrack) == 0 &&
        shortTrack[0].report.tracks[0].holdout_frame_ids.empty() &&
        shortTrack[0].image_support_observations.size() == 4 && shortTrack[0].training_landmarks.empty(),
        "short tracks without reconstructed XYZ still retain exact independent image identities")) return false;
    auto duplicate = shortFixture.frames[0].features[0];
    duplicate.descriptor.release();
    shortFixture.frames[0].features.push_back(duplicate);
    if (!Check(Build(shortFixture,&shortTrack) &&
        shortTrack[0].report.duplicate_track_frame_features == 1 &&
        shortTrack[0].image_support_observations.size() == 3,
        "an invalid-descriptor raw duplicate invalidates both same-frame track slots")) return false;
    for (const auto& image : shortTrack[0].image_support_observations)
        if (!Check(image.frame_index != 0,"ambiguous raw image slot cannot survive support freezing")) return false;
    return true;
}

bool TestAtomicAuditsAndInvalidConfig() {
    auto fixture = MakeFixture();
    Reconstruction::SegmentVector segments;
    if (!Check(Build(fixture,&segments),"audit fixture builds")) return false;
    namespace fs = boost::filesystem;
    const fs::path directory = fs::temp_directory_path()/fs::unique_path("dm-track-audit-%%%%-%%%%");
    fs::create_directory(directory);
    std::string error;
    const auto pairsPath = (directory/"pairs.csv").string();
    const auto reportPath = (directory/"tracks.csv").string();
    bool pass = Reconstruction::SaveCorrespondencesAtomic(segments[0].correspondences,pairsPath,&error) &&
        Reconstruction::SaveReportAtomic(segments,reportPath,&error);
    std::ifstream pairStream(pairsPath), reportStream(reportPath);
    const std::string pairs((std::istreambuf_iterator<char>(pairStream)),std::istreambuf_iterator<char>());
    const std::string reports((std::istreambuf_iterator<char>(reportStream)),std::istreambuf_iterator<char>());
    pass = Check(pass && pairs.find("query_feature_index,pixel_x,pixel_y") != std::string::npos &&
        reports.find("holdout_normalized_error_max") != std::string::npos && reports.find("track,0,7") != std::string::npos &&
        reports.find("fit_frame_ids,holdout_frame_ids") != std::string::npos &&
        reports.find("final_camera_poses_fixed") != std::string::npos &&
        reports.find("capture_revision_count,frame_capture_revisions") != std::string::npos &&
        reports.find("0:2;1:2") != std::string::npos,
        "atomic CSV outputs persist exact identity and held-out track audits") && pass;
    auto badConfig = Config();
    badConfig.maximum_position_sigma_m = std::numeric_limits<float>::quiet_NaN();
    const std::size_t previous = segments.size();
    pass = Check(!Reconstruction::Build(fixture.frames,fixture.poses,{},fixture.pairs,Camera(),badConfig,
        &segments,&error) && segments.size() == previous && segments[0].snapshot.Size() == 1,
        "invalid reconstruction config leaves output untouched") && pass;
    badConfig = Config();
    badConfig.refit_all_views_after_holdout = true;
    pass = Check(!Reconstruction::Build(fixture.frames,fixture.poses,{},fixture.pairs,Camera(),badConfig,
        &segments,&error) && segments[0].snapshot.Size() == 1,
        "compatibility refit flag cannot reintroduce held-out pixel leakage") && pass;
    fs::remove_all(directory);
    return pass;
}
} // namespace

int main() {
    if (!TestMissingAtlasTrackAndReadOnlyGeometry() ||
        !TestContiguousStableSegmentsRemainIndependent() ||
        !TestCaptureRevisionTransitionsReconstructInFinalGauge() ||
        !TestMapAndFrameGapBoundariesRemainIndependent() ||
        !TestMapFilteringKeepsArchiveSlotsAndIdealPixels() ||
        !TestExactFeatureIdentityAndAmbiguousLegacyRows() ||
        !TestHeldOutPixelsCannotLeakIntoFit() ||
        !TestLateSingletonAssociationNeedsIndependentValidation() ||
        !TestExtraHoldoutsSpanObservationInterval() ||
        !TestGeometrySelectionRecoversRealOffLatticeBaseline() ||
        !TestSelectionUsesOctaveQualityAndRetainsMultipleViews() ||
        !TestHeldOutPixelAndPoseNeverChangeTrainingGeometry() ||
        !TestPoseMatchingAndBadSegmentIsolation() ||
        !TestMinimumSupportAndSigmaPolicy() ||
        !TestFrozenImageSupportIsIndependentOfGeometryAcceptance() ||
        !TestAtomicAuditsAndInvalidConfig()) return 1;
    std::cout << "post-scan track reconstruction tests passed\n";
    return 0;
}
