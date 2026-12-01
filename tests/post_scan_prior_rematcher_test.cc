#include "PostScanPriorRematcher.h"
#include "System.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <string>

using namespace ORB_SLAM3;

namespace {
using Rematcher = PostScanPriorRematcher;

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

struct Fixture {
    VisualCameraModel camera;
    VisualFeatureMap prior;
    VisualKeyframeIndex index;
    PostScanTrackReconstruction::Segment segment;
    ExplorationSubmapFrameVector frames;
    FinalizedFramePoseVector poses;
};

Fixture MakeFixture() {
    Fixture fixture;
    fixture.camera.fx = 500; fixture.camera.fy = 510;
    fixture.camera.cx = 320; fixture.camera.cy = 240;
    fixture.camera.width = 640; fixture.camera.height = 480;
    fixture.camera.distortion = {0.4f, -0.2f, 0.1f, 0.05f};
    auto& segment = fixture.segment;
    segment.map_id = 7;
    segment.segment_id = 4;
    segment.capture_coordinate_revision = 2;
    segment.final_coordinate_revision = 9;
    segment.recovery_epoch = 3;
    segment.first_frame_slot = 1;
    segment.last_frame_slot = 4;
    segment.first_frame_index = 100;
    segment.last_frame_index = 121;
    const Eigen::Vector3f localOffset(0.7f, -0.2f, 0.1f);
    cv::RNG random(7719);
    VisualFeatureVector priorFeatures, sourceFeatures;
    std::vector<uint64_t> sourceIds;
    for (int index = 0; index < 60; ++index) {
        VisualFeature feature;
        feature.position = Eigen::Vector3f(random.uniform(-1.5f, 1.5f),
            random.uniform(-1.0f, 1.0f), random.uniform(3.3f, 6.2f));
        feature.descriptor = cv::Mat(1, 32, CV_8U);
        random.fill(feature.descriptor, cv::RNG::UNIFORM, 0, 256);
        feature.observations = 5;
        priorFeatures.push_back(feature);
        feature.position += localOffset;
        feature.triangulation_position_sigma_m = 0.02f;
        sourceFeatures.push_back(feature);
        sourceIds.push_back(1000 + index);
        PostScanLocalMapSnapshot::Landmark landmark;
        landmark.id = sourceIds.back();
        landmark.position = feature.position;
        landmark.descriptor = feature.descriptor;
        segment.training_landmarks.push_back(std::move(landmark));
        PostScanTrackReconstruction::TrackAudit audit;
        audit.track_id = sourceIds.back();
        audit.fit_frame_ids = {100, 107, 114};
        audit.holdout_frame_ids = {121};
        segment.report.tracks.push_back(std::move(audit));
    }
    // A perfect descriptor alias in an unverified suffix must not consume
    // the trusted original identity, even when its record is retrieved.
    VisualFeature suffix = priorFeatures[0];
    suffix.position = Eigen::Vector3f(-0.1f, 0.1f, 4.8f);
    suffix.globally_verified = false;
    priorFeatures.push_back(suffix);
    std::string error;
    fixture.prior.SetFeatures(std::move(priorFeatures), &error);
    segment.snapshot.SetFeatures(std::move(sourceFeatures), std::move(sourceIds), &error);

    VisualKeyframeRecord record;
    record.keyframe_id = 71;
    record.timestamp = 1.0;
    for (int index = 0; index < 61; ++index) {
        // Feature 59 is a trusted perfect match outside the retrieved record.
        if (index == 59) continue;
        record.feature_indices.push_back(static_cast<uint32_t>(index));
        record.descriptors.push_back(fixture.prior.Features()[index].descriptor);
    }
    VisualKeyframeRecordVector records;
    records.push_back(std::move(record));
    fixture.index.SetRecords(std::move(records), fixture.prior.Size(), &error,
        fixture.prior.PrefixFingerprint(fixture.prior.Size()), 60);

    fixture.frames.push_back(ExplorationSubmapFrame());
    fixture.frames[0].frame_index = 17;
    for (int slot = 0; slot < 4; ++slot) {
        ExplorationSubmapFrame frame;
        frame.frame_index = 100 + 7 * slot;
        frame.timestamp = 10.0 + 0.7 * slot;
        frame.map_id = 7;
        frame.coordinate_revision = 2;
        frame.visual_recovery_epoch = 3;
        frame.pose_valid = true;
        frame.metric_ready = true;
        frame.camera_from_local = Sophus::SE3f(Eigen::Matrix3f::Identity(),
            Eigen::Vector3f(91, 92, 93));
        FinalizedFramePose pose;
        pose.timestamp = frame.timestamp;
        pose.map_id = 7;
        pose.coordinate_revision = 9;
        pose.pose_valid = true;
        pose.lost = false;
        pose.camera_from_world = Sophus::SE3f(Eigen::Matrix3f::Identity(),
            -localOffset - Eigen::Vector3f(0.04f * slot, 0, 0));
        frame.features.push_back(ExplorationSubmapFeature());
        for (int index = 0; index < 60; ++index) {
            const auto& source = segment.snapshot.Features()[index];
            const Eigen::Vector3f cameraPoint = pose.camera_from_world * source.position;
            ExplorationSubmapFeature feature;
            feature.track_id = 1000 + index;
            feature.octave = 0;
            feature.descriptor = source.descriptor.clone();
            feature.pixel = Eigen::Vector2f(fixture.camera.fx * cameraPoint.x() / cameraPoint.z() + fixture.camera.cx,
                fixture.camera.fy * cameraPoint.y() / cameraPoint.z() + fixture.camera.cy);
            feature.has_local_position = true;
            feature.local_position = Eigen::Vector3f(-90, -91, -92);
            frame.features.push_back(feature);
            if (slot < 3) {
                segment.image_support_observations.push_back(
                    {feature.track_id, frame.frame_index, index + 1});
                PostScanLocalMapSnapshot::Observation observation;
                observation.frame_id = frame.frame_index;
                observation.keyframe_id = frame.frame_index;
                observation.timestamp = frame.timestamp;
                observation.feature_index = index + 1;
                observation.pixel = feature.pixel;
                observation.descriptor = feature.descriptor;
                observation.camera_from_local = pose.camera_from_world.matrix();
                observation.fx = fixture.camera.fx; observation.fy = fixture.camera.fy;
                observation.cx = fixture.camera.cx; observation.cy = fixture.camera.cy;
                observation.inverse_sigma2 = 1;
                segment.training_landmarks[index].observations.push_back(std::move(observation));
            }
        }
        segment.frame_indices.push_back(frame.frame_index);
        fixture.frames.push_back(std::move(frame));
        fixture.poses.push_back(std::move(pose));
    }
    return fixture;
}

Rematcher::Config Config() {
    Rematcher::Config config;
    config.retrieval.use_coarse_index = false;
    config.retrieval.top_keyframes = 1;
    return config;
}

bool AddKeyframeRecord(Fixture* fixture, uint64_t keyframeId,
                       const std::set<int>& keepFeatures = {}) {
    if (!fixture || fixture->index.Records().empty()) return false;
    const auto& original = fixture->index.Records().front();
    VisualKeyframeRecord second = original;
    second.keyframe_id = keyframeId;
    second.timestamp += 1.0;
    if (!keepFeatures.empty()) {
        cv::Mat descriptors;
        std::vector<uint32_t> featureIndices;
        for (int row = 0; row < second.descriptors.rows; ++row) {
            const int feature = static_cast<int>(second.feature_indices[static_cast<std::size_t>(row)]);
            if (!keepFeatures.count(feature)) continue;
            descriptors.push_back(second.descriptors.row(row));
            featureIndices.push_back(static_cast<uint32_t>(feature));
        }
        second.descriptors = std::move(descriptors);
        second.feature_indices = std::move(featureIndices);
    }
    VisualKeyframeRecordVector records;
    records.push_back(original);
    records.push_back(std::move(second));
    std::string error;
    return fixture->index.SetRecords(std::move(records), fixture->index.IndexedFeatureCount(),
        &error, fixture->index.FeatureFingerprint(), fixture->index.ReferenceFeatureCount());
}

bool SetSparseTrainingAndRawRecords(Fixture* fixture) {
    if (!fixture) return false;
    VisualKeyframeRecord training;
    training.keyframe_id = 71;
    training.timestamp = 1.0;
    training.feature_indices.push_back(0);
    training.descriptors.push_back(fixture->prior.Features()[0].descriptor);

    VisualKeyframeRecord raw;
    raw.keyframe_id = 72;
    raw.timestamp = 2.0;
    for (int feature = 1; feature <= 20; ++feature) {
        raw.feature_indices.push_back(static_cast<uint32_t>(feature));
        raw.descriptors.push_back(
            fixture->prior.Features()[static_cast<std::size_t>(feature)].descriptor);
    }
    VisualKeyframeRecordVector records;
    records.push_back(std::move(training));
    records.push_back(std::move(raw));
    std::string error;
    return fixture->index.SetRecords(std::move(records), fixture->prior.Size(), &error,
        fixture->prior.PrefixFingerprint(fixture->prior.Size()), 60);
}

bool Build(const Fixture& fixture, Rematcher::Result* result,
           const Rematcher::Config& config = Config()) {
    std::string error;
    const bool success = Rematcher::Build(fixture.segment, fixture.frames,
        fixture.poses, fixture.prior, fixture.index, fixture.camera, config, result, &error);
    if (!success) std::cerr << error << '\n';
    return success;
}

uint64_t TrackHash(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

bool RetainTrainingTracks(Fixture* fixture, std::size_t count) {
    fixture->segment.training_landmarks.resize(count);
    VisualFeatureVector features;
    std::vector<uint64_t> ids;
    for (std::size_t index = 0; index < count; ++index) {
        features.push_back(fixture->segment.snapshot.Features()[index]);
        ids.push_back(fixture->segment.snapshot.TransientMapPointIds()[index]);
    }
    std::string error;
    return fixture->segment.snapshot.SetFeatures(std::move(features), std::move(ids), &error);
}

bool SameCorrespondences(const Rematcher::Result& first, const Rematcher::Result& second) {
    if (first.correspondences.size() != second.correspondences.size()) return false;
    for (std::size_t index = 0; index < first.correspondences.size(); ++index) {
        const auto& a = first.correspondences[index];
        const auto& b = second.correspondences[index];
        if (a.local_track_id != b.local_track_id || a.prior_feature_index != b.prior_feature_index ||
            a.frame_index != b.frame_index || a.query_feature_index != b.query_feature_index ||
            a.pnp_reprojection_error_px != b.pnp_reprojection_error_px ||
            a.local_reprojection_error_px != b.local_reprojection_error_px ||
            a.pnp_inlier_ratio != b.pnp_inlier_ratio || a.pnp_spatial_coverage != b.pnp_spatial_coverage ||
            a.descriptor_distance != b.descriptor_distance) return false;
    }
    return true;
}

bool RebuildIndex(Fixture* fixture) {
    VisualKeyframeRecord record;
    record.keyframe_id = 71;
    record.timestamp = 1.0;
    for (std::size_t index = 0; index < fixture->prior.Size(); ++index) {
        if (index == 59) continue;
        record.feature_indices.push_back(static_cast<uint32_t>(index));
        record.descriptors.push_back(fixture->prior.Features()[index].descriptor);
    }
    VisualKeyframeRecordVector records;
    records.push_back(std::move(record));
    std::string error;
    return fixture->index.SetRecords(std::move(records), fixture->prior.Size(), &error,
        fixture->prior.PrefixFingerprint(fixture->prior.Size()), 60);
}

bool InstallAlternateAppearanceBank(Fixture* fixture) {
    if (!fixture) return false;
    const auto& sourceFeatures = fixture->prior.Features();
    VisualFeatureVector features;
    features.reserve(sourceFeatures.size());
    for (std::size_t index = 0; index < sourceFeatures.size(); ++index) {
        const VisualFeature& source = sourceFeatures[index];
        VisualFeature feature;
        feature.position = source.position;
        feature.descriptor = source.descriptor.clone();
        feature.observations = source.observations;
        feature.lifecycle = source.lifecycle;
        feature.successful_matches = source.successful_matches;
        feature.consecutive_failures = source.consecutive_failures;
        feature.consecutive_successes = source.consecutive_successes;
        feature.last_observation_time = source.last_observation_time;
        feature.source_count = source.source_count;
        feature.last_source_id = source.last_source_id;
        feature.mean_reprojection_error_px = source.mean_reprojection_error_px;
        feature.reprojection_error_variance_px2 = source.reprojection_error_variance_px2;
        feature.mean_position_error_m = source.mean_position_error_m;
        feature.position_error_variance_m2 = source.position_error_variance_m2;
        feature.triangulation_position_sigma_m = source.triangulation_position_sigma_m;
        feature.trusted_map_validation_count = source.trusted_map_validation_count;
        feature.last_trusted_validation_source_id = source.last_trusted_validation_source_id;
        feature.last_trusted_validation_frame = source.last_trusted_validation_frame;
        feature.globally_verified = source.globally_verified;
        feature.descriptors.push_back(feature.descriptor.clone());
        if (index > 0) {
            cv::Mat alternate = feature.descriptor.clone();
            alternate.at<unsigned char>(0, 0) ^= 0xff;
            feature.descriptors.push_back(std::move(alternate));
        }
        features.push_back(std::move(feature));
    }
    std::string error;
    if (!fixture->prior.SetFeatures(std::move(features), &error) ||
        !RebuildIndex(fixture) || !AddKeyframeRecord(fixture, 72)) {
        return false;
    }
    // Keep the keyframe sidecar on the representative descriptors while the
    // archived raw support uses a validated alternate bank row. The holdout
    // frame is deliberately untouched and remains outside the support table.
    for (std::size_t slot = 1; slot <= 3; ++slot) {
        for (std::size_t index = 1; index < 60; ++index) {
            const auto& feature = fixture->prior.Features()[index];
            if (feature.descriptors.size() < 2) return false;
            fixture->frames[slot].features[index + 1].descriptor =
                feature.descriptors.back().clone();
        }
    }
    return true;
}

Fixture MakeMinimumSupportFixture(int* distinguishedSupport = nullptr) {
    auto fixture = MakeFixture();
    RetainTrainingTracks(&fixture, 1);
    const uint64_t evaluatedFold = TrackHash(1000) % 3;
    std::set<uint64_t> kept{1000};
    for (int index = 1; index < 59 && kept.size() < 21; ++index) {
        if (TrackHash(1000 + index) % 3 == evaluatedFold) continue;
        if (distinguishedSupport && kept.size() == 1) *distinguishedSupport = index;
        kept.insert(1000 + index);
    }
    auto& supports = fixture.segment.image_support_observations;
    supports.erase(std::remove_if(supports.begin(), supports.end(),
        [&](const auto& row) { return !kept.count(row.track_id); }), supports.end());
    return fixture;
}

bool TestBoundedTrainingIdentityAndProvenance() {
    auto fixture = MakeFixture();
    const auto oldFingerprint = fixture.prior.PrefixFingerprint(fixture.prior.Size());
    const auto oldLocal = fixture.segment.snapshot.Features()[0].position;
    const uint64_t rngState = cv::theRNG().state;
    Rematcher::Result result;
    if (!Check(Build(fixture, &result), "bounded rematching succeeds")) return false;
    if (!Check(result.correspondences.size() == 3 * 59 && result.frames.size() == 3,
        "training image slots produce rows without a full-map or holdout fallback")) return false;
    std::map<int, std::set<std::size_t>> pairs;
    for (const auto& row : result.correspondences) {
        if (!Check(row.frame_index == 100 || row.frame_index == 107 || row.frame_index == 114,
            "frame identity is not an archive vector offset")) return false;
        if (!Check(row.prior_feature_index < 59 && row.local_track_id == 1000 + row.prior_feature_index &&
            row.query_feature_index == static_cast<int>(row.prior_feature_index) + 1 &&
            row.map_id == 7 && row.segment_id == 4 && row.coordinate_revision == 9 &&
            row.capture_coordinate_revision == 2 && row.recovery_epoch == 3 &&
            row.octave == 0 && row.inverse_sigma2 == 1 && row.descriptor_distance == 0 &&
            row.pnp_reprojection_error_px < 0.01f && row.local_reprojection_error_px < 0.01f &&
            row.pnp_inlier_ratio > 0.99f && row.pnp_spatial_coverage > 0.01f,
            "complete row retains native identity, quality and independent provenance")) return false;
        if (!Check(pairs[row.frame_index].insert(row.prior_feature_index).second,
            "retrieved-record duplicates never amplify image support")) return false;
    }
    return Check(fixture.prior.PrefixFingerprint(fixture.prior.Size()) == oldFingerprint &&
        fixture.segment.snapshot.Features()[0].position.isApprox(oldLocal) && cv::theRNG().state == rngState,
        "prior, local geometry and caller random state remain unchanged");
}

bool TestFrozenHoldoutIsolation() {
    auto fixture = MakeFixture();
    Rematcher::Result baseline, changed;
    if (!Build(fixture, &baseline)) return false;
    for (auto& feature : fixture.frames.back().features) {
        feature.pixel = Eigen::Vector2f(1, 1);
        feature.descriptor = cv::Mat(1, 32, CV_8U, cv::Scalar(0));
        feature.track_id = 1000;
    }
    fixture.frames.back().camera_from_local = Sophus::SE3f(Eigen::Matrix3f::Identity(), Eigen::Vector3f(80, 0, 0));
    if (!Check(Build(fixture, &changed), "changed holdout frame does not change the matching objective")) return false;
    if (!Check(changed.correspondences.size() == baseline.correspondences.size(),
        "unread reconstruction holdout pixels cannot select identities")) return false;
    for (std::size_t index = 0; index < baseline.correspondences.size(); ++index)
        if (!Check(changed.correspondences[index].prior_feature_index == baseline.correspondences[index].prior_feature_index &&
            changed.correspondences[index].frame_index == baseline.correspondences[index].frame_index &&
            changed.correspondences[index].pnp_reprojection_error_px == baseline.correspondences[index].pnp_reprojection_error_px,
            "frozen holdout mutation leaves independently evaluated rows identical")) return false;
    return true;
}

bool TestFinalGaugeRematchingPreservesPerFrameCaptureRevisions() {
    auto fixture = MakeFixture();
    Rematcher::Result baseline, mixed, invalidArchive;
    if (!Build(fixture, &baseline)) return false;
    for (std::size_t slot = fixture.segment.first_frame_slot;
         slot <= fixture.segment.last_frame_slot; ++slot) {
        auto& frame = fixture.frames[slot];
        frame.coordinate_revision = 2+3*(slot-fixture.segment.first_frame_slot);
        fixture.segment.frame_capture_coordinate_revisions.emplace(
            frame.frame_index,frame.coordinate_revision);
    }
    if (!Check(Build(fixture, &mixed) &&
        mixed.correspondences.size() == baseline.correspondences.size(),
        "final-gauge rematching accepts verified training pixels across ordinary capture revisions")) return false;
    for (std::size_t index = 0; index < mixed.correspondences.size(); ++index) {
        const auto& row = mixed.correspondences[index];
        const auto expected = fixture.segment.frame_capture_coordinate_revisions.find(row.frame_index);
        if (!Check(expected != fixture.segment.frame_capture_coordinate_revisions.end() &&
            row.capture_coordinate_revision == expected->second && row.coordinate_revision == 9 &&
            row.prior_feature_index == baseline.correspondences[index].prior_feature_index &&
            row.pnp_reprojection_error_px == baseline.correspondences[index].pnp_reprojection_error_px,
            "regrouping changes provenance storage without changing held-out identity hypotheses")) return false;
    }
    std::vector<Rematcher::Correspondence> captured = mixed.correspondences;
    auto forged = captured.back();
    forged.capture_coordinate_revision = fixture.segment.capture_coordinate_revision;
    captured.push_back(forged);
    auto absent = captured.front();
    absent.frame_index = 99;
    captured.push_back(absent);
    auto holdout = captured.front();
    holdout.frame_index = 121;
    holdout.capture_coordinate_revision = fixture.segment.frame_capture_coordinate_revisions.at(121);
    captured.push_back(holdout);
    std::vector<Rematcher::Correspondence> filtered;
    std::string error;
    if (!Check(Rematcher::FilterTrainingCorrespondences(fixture.segment,captured,&filtered,&error) &&
        filtered.size() == mixed.correspondences.size(),
        "mixed-revision training filter rejects forged capture provenance, absent frames and holdouts")) return false;
    for (std::size_t index = 0; index < filtered.size(); ++index)
        if (!Check(filtered[index].capture_coordinate_revision == mixed.correspondences[index].capture_coordinate_revision,
            "captured training rows retain exact per-frame revisions after filtering")) return false;
    fixture.frames[2].coordinate_revision += 1;
    if (!Check(Build(fixture, &invalidArchive),
        "an archive provenance mismatch is rejected without inventing another frame identity")) return false;
    for (const auto& row : invalidArchive.correspondences)
        if (!Check(row.frame_index != 107,
            "per-frame provenance is checked against the actual archived frame before matching")) return false;
    return Check(!invalidArchive.correspondences.empty() &&
        invalidArchive.correspondences.size() < mixed.correspondences.size(),
        "a changed archived revision invalidates only its own support frame");
}

bool TestIndependentQueryErrorCannotFitPose() {
    auto fixture = MakeFixture();
    for (auto& frame : fixture.frames) {
        if (frame.features.size() < 2) continue;
        frame.features[1].pixel.x() += 30;
    }
    for (auto& observation : fixture.segment.training_landmarks[0].observations)
        observation.pixel.x() += 30;
    Rematcher::Result result;
    if (!Check(Build(fixture, &result), "bad evaluated pixel does not abort independent poses")) return false;
    for (const auto& row : result.correspondences)
        if (!Check(row.local_track_id != 1000, "held query cannot support the PnP used to accept itself")) return false;
    std::size_t rejected = 0;
    for (const auto& frame : result.frames) rejected += frame.rejected_pnp_pixels;
    return Check(rejected >= 3 && !result.correspondences.empty(),
        "independent pose rejects displaced query and retains supported other tracks");
}

bool TestProvenanceAndAliasRejection() {
    auto fixture = MakeFixture();
    fixture.frames[1].visual_recovery_epoch += 1;
    fixture.frames[2].features.push_back(fixture.frames[2].features[1]);
    Rematcher::Result result;
    if (!Check(Build(fixture, &result), "invalid raw identities are rejected without cross-epoch fallback")) return false;
    for (const auto& row : result.correspondences)
        if (!Check(row.frame_index != 100 && !(row.frame_index == 107 && row.local_track_id == 1000),
            "wrong recovery and duplicate same-frame track produce no correspondence")) return false;
    auto missing = MakeFixture();
    missing.segment.training_landmarks.clear();
    std::string error;
    if (!Check(!Rematcher::Build(missing.segment, missing.frames, missing.poses, missing.prior,
        missing.index, missing.camera, Config(), &result, &error),
        "absent frozen training table fails closed")) return false;
    auto stale = MakeFixture();
    VisualFeatureVector features = stale.prior.Features();
    features[0].position.x() += 1;
    stale.prior.SetFeatures(std::move(features), &error);
    return Check(!Rematcher::Build(stale.segment, stale.frames, stale.poses, stale.prior,
        stale.index, stale.camera, Config(), &result, &error),
        "stale keyframe provenance cannot trigger exhaustive matching");
}

bool TestMergeExactRowsOnly() {
    Rematcher::Correspondence captured;
    captured.map_id = 7; captured.coordinate_revision = 9;
    captured.capture_coordinate_revision = 2; captured.segment_id = 4;
    captured.recovery_epoch = 3; captured.frame_index = 100;
    captured.local_track_id = 1000; captured.prior_feature_index = 0;
    captured.pnp_reprojection_error_px = 2;
    auto rematched = captured;
    rematched.pnp_reprojection_error_px = 0.1f;
    auto alternative = rematched;
    alternative.prior_feature_index = 1;
    std::vector<Rematcher::Correspondence> merged;
    Rematcher::Merge({captured, captured}, {rematched, alternative}, &merged);
    return Check(merged.size() == 2 && merged[0].pnp_reprojection_error_px == 0.1f &&
        merged[1].prior_feature_index == 1,
        "merge prefers independent duplicates but preserves identity alternatives for geometry consensus");
}

bool TestCapturedTrainingFilter() {
    const auto fixture = MakeFixture();
    Rematcher::Result result;
    if (!Build(fixture, &result) || result.correspondences.empty()) return false;
    const auto valid = result.correspondences.front();
    auto holdout = valid;
    holdout.frame_index = 121;
    auto wrongSlot = valid;
    wrongSlot.query_feature_index += 1;
    auto wrongRecovery = valid;
    wrongRecovery.recovery_epoch += 1;
    auto wrongOctave = valid;
    wrongOctave.inverse_sigma2 = 0.2f;
    auto alternative = valid;
    alternative.prior_feature_index = 60;
    std::vector<Rematcher::Correspondence> filtered;
    std::string error;
    if (!Check(Rematcher::FilterTrainingCorrespondences(fixture.segment,
        {valid, valid, holdout, wrongSlot, wrongRecovery, wrongOctave, alternative},
        &filtered, &error), "captured rows can be restricted to frozen training identities")) return false;
    return Check(filtered.size() == 2 && filtered[0].prior_feature_index == valid.prior_feature_index &&
        filtered[1].prior_feature_index == 60,
        "holdout, feature-slot, recovery and octave conflicts cannot reenter via captured merge");
}

bool TestOrdinaryPoseGates() {
    auto fixture = MakeFixture();
    fixture.segment.training_landmarks.resize(35);
    auto config = Config();
    config.independent_image_support = false;
    config.localization.projection_minimum_inliers = 100;
    Rematcher::Result ordinary, stricter;
    std::string error;
    if (!Check(Rematcher::Build(fixture.segment, fixture.frames, fixture.poses,
        fixture.prior, fixture.index, fixture.camera, config, &ordinary, &error) &&
        !ordinary.correspondences.empty(),
        "image-only rematching uses ordinary pose gates without inheriting projection recovery budget")) return false;
    config.localization.minimum_inliers = 30;
    return Check(Rematcher::Build(fixture.segment, fixture.frames, fixture.poses,
        fixture.prior, fixture.index, fixture.camera, config, &stricter, &error) &&
        stricter.correspondences.empty(),
        "configured ordinary inlier requirement remains enforced on independent support");
}

bool TestIndependentRawSupportLiftsTrainingGate() {
    auto fixture = MakeFixture();
    if (!RetainTrainingTracks(&fixture, 4)) return false;
    auto config = Config();
    if (!Check(AddKeyframeRecord(&fixture, 72),
        "independent support fixture has two retrieved keyframes")) return false;
    config.retrieval.top_keyframes = 2;
    config.localization.projection_minimum_inliers = 100;
    Rematcher::Result result;
    if (!Check(Build(fixture, &result, config), "raw image support rematching succeeds")) return false;
    if (!Check(result.correspondences.size() == 12,
        "four reconstructed tracks use independent support without accepted local XYZ")) return false;
    for (const auto& row : result.correspondences)
        if (!Check(row.local_track_id < 1004 && row.prior_feature_index < 4,
            "only accepted training identities produce output")) return false;
    for (const auto& frame : result.frames)
        if (!Check(frame.independent_image_features >= 20 && frame.independent_poses_accepted > 0,
            "independent support is visible in audit and accepted by ordinary PnP")) return false;

    auto legacy = Config();
    legacy.independent_image_support = false;
    Rematcher::Result withoutSupport;
    if (!Check(Build(fixture, &withoutSupport, legacy), "training-only A/B rematching succeeds")) return false;
    return Check(withoutSupport.correspondences.empty(),
        "training-only baseline cannot pass with four reconstructed tracks");
}

bool TestIndependentSupportIdentityAndHoldoutIsolation() {
    auto fixture = MakeMinimumSupportFixture();
    if (!Check(AddKeyframeRecord(&fixture, 72),
        "support isolation fixture has two retrieved keyframes")) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    Rematcher::Result baseline;
    if (!Build(fixture, &baseline, config)) return false;

    // The support table has no holdout row. Mutating the archived holdout must
    // therefore leave the independently audited training output byte-stable.
    for (auto& feature : fixture.frames.back().features) {
        feature.pixel = Eigen::Vector2f(2, 2);
        feature.descriptor = cv::Mat(1, 32, CV_8U, cv::Scalar(0));
        feature.track_id = kInvalidVisualTrackId;
    }
    Rematcher::Result holdoutChanged;
    if (!Check(Build(fixture, &holdoutChanged, config), "holdout mutation does not abort independent support")) return false;
    if (!Check(SameCorrespondences(baseline, holdoutChanged),
        "support and rematched output are independent of frozen holdout pixels")) return false;

    auto invalid = MakeMinimumSupportFixture();
    if (!AddKeyframeRecord(&invalid, 72)) return false;
    invalid.segment.image_support_observations.push_back({1000, 100, 9999});
    invalid.segment.image_support_observations.push_back({1001, 100, 1});
    invalid.segment.image_support_observations.push_back({1000, 100, 1});
    Rematcher::Result invalidResult;
    if (!Check(Build(invalid, &invalidResult, config), "invalid support rows are skipped fail-closed")) return false;
    return Check(SameCorrespondences(baseline, invalidResult),
        "wrong slot, conflicting track and duplicate support cannot create identities");
}

bool TestCrossKeyframeConsensusOnlyFiltersRawSupport() {
    auto consistent = MakeMinimumSupportFixture();
    if (!Check(AddKeyframeRecord(&consistent, 72),
        "consensus fixture has a second full keyframe record")) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    Rematcher::Result accepted;
    if (!Check(Build(consistent, &accepted, config),
        "cross-keyframe support build succeeds")) return false;
    std::size_t consensusRejected = 0;
    for (const auto& frame : accepted.frames) consensusRejected += frame.consensus_support_rejections;
    if (!Check(consensusRejected == 0 && !accepted.correspondences.empty(),
        "raw support with the same prior identity in two records remains usable")) return false;

    auto inconsistent = MakeMinimumSupportFixture();
    if (!Check(AddKeyframeRecord(&inconsistent, 72, {0}),
        "inconsistent fixture has a partial second keyframe record")) return false;
    Rematcher::Result rejected;
    if (!Check(Build(inconsistent, &rejected, config),
        "inconsistent support build remains conservative")) return false;
    consensusRejected = 0;
    for (const auto& frame : rejected.frames) consensusRejected += frame.consensus_support_rejections;
    return Check(consensusRejected > 0 && rejected.correspondences.empty(),
        "a raw identity seen in only one retrieved keyframe cannot support PnP");
}

bool TestRawSupportUsesValidatedAppearanceBank() {
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    auto representative = MakeMinimumSupportFixture();
    Rematcher::Result baseline;
    if (!Check(AddKeyframeRecord(&representative, 72),
        "appearance-bank fixture has two retrieved keyframes")) return false;
    if (!Check(Build(representative, &baseline, config) && baseline.correspondences.size() == 3,
        "representative descriptors establish the baseline raw-support pose")) return false;
    auto fixture = MakeMinimumSupportFixture();
    if (!Check(InstallAlternateAppearanceBank(&fixture),
        "appearance-bank fixture installs validated alternate descriptors")) return false;
    Rematcher::Result alternate;
    if (!Check(Build(fixture, &alternate, config),
        "alternate appearance rows remain usable for raw support")) return false;
    std::size_t consensusRejected = 0;
    for (const auto& frame : alternate.frames)
        consensusRejected += frame.consensus_support_rejections;
    return Check(consensusRejected == 0 && alternate.correspondences.size() == baseline.correspondences.size(),
        "same-landmark appearance-bank evidence passes two-keyframe consensus without changing output identity");
}

bool TestRawRetrievalAddsMissingKeyframeRecord() {
    auto fixture = MakeFixture();
    if (!Check(RetainTrainingTracks(&fixture, 1),
        "raw retrieval fixture keeps one qualified training track")) return false;
    if (!Check(SetSparseTrainingAndRawRecords(&fixture),
        "raw retrieval fixture installs disjoint training and support records")) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 1;
    Rematcher::Result result;
    if (!Check(Build(fixture, &result, config),
        "raw-only retrieval supplements the training candidate set")) return false;
    if (!Check(!result.frames.empty(), "raw retrieval fixture produces frame audits")) return false;
    for (const auto& frame : result.frames) {
        if (!Check(frame.retrieved_keyframes == 2,
            "training and raw retrieval merge two distinct real records")) return false;
        if (!Check(frame.descriptor_proposals >= 20,
            "raw retrieval contributes descriptors from the second record")) return false;
    }
    std::size_t accepted = 0;
    for (const auto& frame : result.frames) accepted += frame.independent_poses_accepted;
    return Check(accepted == 0 && result.correspondences.empty(),
        "one raw record and its synthetic union cannot bypass two-record consensus");
}

bool TestSupportDoesNotUseSourceGeometry() {
    auto fixture = MakeMinimumSupportFixture();
    if (!Check(AddKeyframeRecord(&fixture, 72),
        "source geometry fixture has two retrieved keyframes")) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    Rematcher::Result baseline;
    if (!Build(fixture, &baseline, config)) return false;
    for (auto& frame : fixture.frames) {
        for (auto& feature : frame.features) {
            feature.has_local_position = false;
            feature.local_position = Eigen::Vector3f(900, -800, 700);
        }
    }
    Rematcher::Result mutated;
    if (!Check(Build(fixture, &mutated, config), "raw support remains image-only")) return false;
    return Check(SameCorrespondences(baseline, mutated),
        "support matching and prior PnP never consume archived local XYZ");
}

bool TestSupportPartitionFailsClosed() {
    auto fixture = MakeMinimumSupportFixture();
    fixture.segment.image_support_observations.push_back({1000, 121, 1});
    Rematcher::Result result;
    std::string error;
    if (!Check(!Rematcher::Build(fixture.segment, fixture.frames, fixture.poses,
        fixture.prior, fixture.index, fixture.camera, Config(), &result, &error),
        "a frozen holdout cannot reenter through the support table")) return false;

    auto neighbor = MakeMinimumSupportFixture();
    neighbor.segment.report.tracks[0].holdout_frame_ids = {115};
    if (!Check(!Rematcher::Build(neighbor.segment, neighbor.frames, neighbor.poses,
        neighbor.prior, neighbor.index, neighbor.camera, Config(), &result, &error),
        "a holdout neighbor cannot reenter through the support table")) return false;

    auto unknown = MakeMinimumSupportFixture();
    unknown.segment.report.tracks.clear();
    return Check(!Rematcher::Build(unknown.segment, unknown.frames, unknown.poses,
        unknown.prior, unknown.index, unknown.camera, Config(), &result, &error),
        "support without a frozen track partition fails closed");
}

bool TestDuplicateRawSupportCannotMeetPoseGate() {
    int duplicateIndex = -1;
    auto fixture = MakeMinimumSupportFixture(&duplicateIndex);
    if (!AddKeyframeRecord(&fixture, 72)) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    Rematcher::Result baseline;
    if (!Check(Build(fixture, &baseline, config) && baseline.correspondences.size() == 3,
        "twenty independent raw supports meet the ordinary inlier gate")) return false;
    for (std::size_t slot = 1; slot <= 3; ++slot) {
        auto duplicate = fixture.frames[slot].features[static_cast<std::size_t>(duplicateIndex) + 1];
        duplicate.descriptor.release();
        fixture.frames[slot].features.push_back(std::move(duplicate));
    }
    Rematcher::Result duplicated;
    if (!Check(Build(fixture, &duplicated, config), "duplicate raw support is skipped")) return false;
    if (!Check(duplicated.correspondences.empty(),
        "even an invalid-descriptor alias cannot turn nineteen tracks into twenty supports")) return false;
    std::size_t invalid = 0;
    for (const auto& frame : duplicated.frames) invalid += frame.invalid_image_support;
    return Check(invalid >= 3, "duplicate support identity rejection is audited");
}

bool TestPriorAliasCannotValidateTarget() {
    int aliasIndex = -1;
    auto fixture = MakeMinimumSupportFixture(&aliasIndex);
    if (!AddKeyframeRecord(&fixture, 72)) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    Rematcher::Result baseline;
    if (!Check(Build(fixture, &baseline, config) && baseline.correspondences.size() == 3,
        "minimum independent support fixture accepts its training target")) return false;
    VisualFeatureVector priorFeatures = fixture.prior.Features();
    auto& alias = priorFeatures[static_cast<std::size_t>(aliasIndex)];
    alias.position = priorFeatures[0].position;
    alias.descriptor = priorFeatures[0].descriptor.clone();
    alias.descriptor.at<unsigned char>(0, 0) ^= 1;
    alias.descriptors.clear();
    std::string error;
    if (!fixture.prior.SetFeatures(std::move(priorFeatures), &error) ||
        !RebuildIndex(&fixture) || !AddKeyframeRecord(&fixture, 72)) return false;
    const Eigen::Vector3f localOffset(0.7f, -0.2f, 0.1f);
    for (std::size_t slot = 1; slot <= 3; ++slot) {
        auto& archived = fixture.frames[slot].features[static_cast<std::size_t>(aliasIndex) + 1];
        const auto& aliasFeature = fixture.prior.Features()[static_cast<std::size_t>(aliasIndex)];
        archived.descriptor = aliasFeature.descriptor.clone();
        const Eigen::Vector3f cameraPoint = fixture.poses[slot - 1].camera_from_world *
            (aliasFeature.position + localOffset);
        archived.pixel = Eigen::Vector2f(fixture.camera.fx * cameraPoint.x() / cameraPoint.z() + fixture.camera.cx,
            fixture.camera.fy * cameraPoint.y() / cameraPoint.z() + fixture.camera.cy);
    }
    Rematcher::Result aliased;
    if (!Check(Build(fixture, &aliased, config), "prior target alias is audited")) return false;
    if (!Check(aliased.correspondences.empty(),
        "another prior index for the tested landmark cannot support its own acceptance")) return false;
    std::size_t removed = 0;
    for (const auto& frame : aliased.frames) removed += frame.alias_support_rejections;
    return Check(removed >= 3, "prior aliases are removed before PnP and reported");
}

bool TestIndependentImageSupportKeepsOrdinaryGate() {
    auto fixture = MakeMinimumSupportFixture();
    if (!AddKeyframeRecord(&fixture, 72)) return false;
    auto config = Config();
    config.retrieval.top_keyframes = 2;
    config.localization.minimum_inliers = 21;
    Rematcher::Result result;
    return Check(Build(fixture, &result, config) && result.correspondences.empty(),
        "independent raw support still obeys the configured ordinary inlier threshold");
}
}  // namespace

int main() {
    bool okay = true;
    okay &= TestBoundedTrainingIdentityAndProvenance();
    okay &= TestFrozenHoldoutIsolation();
    okay &= TestFinalGaugeRematchingPreservesPerFrameCaptureRevisions();
    okay &= TestIndependentQueryErrorCannotFitPose();
    okay &= TestProvenanceAndAliasRejection();
    okay &= TestMergeExactRowsOnly();
    okay &= TestCapturedTrainingFilter();
    okay &= TestOrdinaryPoseGates();
    okay &= TestIndependentRawSupportLiftsTrainingGate();
    okay &= TestCrossKeyframeConsensusOnlyFiltersRawSupport();
    okay &= TestRawRetrievalAddsMissingKeyframeRecord();
    okay &= TestRawSupportUsesValidatedAppearanceBank();
    okay &= TestIndependentSupportIdentityAndHoldoutIsolation();
    okay &= TestSupportDoesNotUseSourceGeometry();
    okay &= TestSupportPartitionFailsClosed();
    okay &= TestDuplicateRawSupportCannotMeetPoseGate();
    okay &= TestPriorAliasCannotValidateTarget();
    okay &= TestIndependentImageSupportKeepsOrdinaryGate();
    return okay ? 0 : 1;
}
