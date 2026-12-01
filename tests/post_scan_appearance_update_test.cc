#include "PostScanAppearanceUpdate.h"
#include "FeatureMapBeliefAdapter.h"
#include "VisualKeyframeIndex.h"

#include <boost/filesystem.hpp>
#include <algorithm>
#include <iostream>
#include <string>

using namespace ORB_SLAM3;
namespace {

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

cv::Mat Descriptor(int code) {
    cv::Mat result = cv::Mat::zeros(1, 32, CV_8U);
    result.at<unsigned char>(0, 0) = static_cast<unsigned char>(code);
    return result;
}

struct Fixture {
    VisualFeatureMap map;
    VisualCameraModel camera;
    PostScanAppearanceUpdate::FrameVector frames;
    Fixture() {
        camera.fx = camera.fy = 450.0f;
        camera.cx = 320.0f; camera.cy = 240.0f;
        camera.width = 640; camera.height = 480;
        camera.distortion = {-0.2f, 0.04f, 0.001f, 0.0f};
        VisualFeatureVector features;
        for (int i = 0; i < 24; ++i) {
            VisualFeature feature;
            feature.position = Eigen::Vector3f((i % 6 - 2.5f) * 0.45f,
                (i / 6 - 1.5f) * 0.55f, 3.0f + 0.17f * (i % 4));
            feature.descriptor = Descriptor(0);
            feature.observations = 8;
            feature.triangulation_position_sigma_m = 0.07f;
            features.push_back(feature);
        }
        std::string error;
        if (!map.SetFeatures(std::move(features), &error))
            std::cerr << "fixture map failed: " << error << '\n';
        for (int i = 0; i < 3; ++i) {
            PostScanAppearanceUpdate::Frame frame;
            frame.source_id = 11;
            frame.frame_index = 5 * i;
            frame.timestamp = 1.0 + 0.5 * i;
            frame.camera_from_map = Sophus::SE3f(
                Sophus::SO3f(), Eigen::Vector3f(-0.06f * i, 0.01f * i, 0));
            for (std::size_t id = 0; id < map.Size(); ++id) {
                PostScanAppearanceUpdate::Match match;
                match.feature_index = id;
                const auto point = frame.camera_from_map * map.Features()[id].position;
                match.pixel = Eigen::Vector2f(camera.fx * point.x() / point.z() + camera.cx,
                                              camera.fy * point.y() / point.z() + camera.cy);
                match.descriptor = Descriptor(7);
                match.octave = 2;
                frame.matches.push_back(std::move(match));
            }
            frames.push_back(std::move(frame));
        }
    }
    bool Audit(PostScanAppearanceUpdate::Result* result) const {
        std::string error;
        return PostScanAppearanceUpdate::Audit(map, map.Size(), frames, camera,
            PostScanAppearanceUpdate::Config(), result, &error);
    }
};

bool TestLeaveOneOutEvidenceAndImmutableFeatureGeometry() {
    Fixture fixture;
    PostScanAppearanceUpdate::Result audit;
    bool ok = Check(fixture.Audit(&audit) && audit.observations.size() == 72 &&
                    audit.report.leave_one_out_verified == 72 &&
                    audit.report.frames_supported == 3 &&
                    audit.report.features_supported == 24,
                    "three supported views independently audit all old landmarks");
    ok &= Check(audit.observations.size() == audit.evidence.size() &&
                    audit.associations.size() == audit.evidence.size(),
                "identity and independent-pose evidence remains parallel");
    for (std::size_t i = 0; i < audit.observations.size(); ++i) {
        const auto& evidence = audit.evidence[i];
        ok &= Check(evidence.independent_inliers == 23 && evidence.descriptor_verified &&
                        evidence.leaveout_reprojection_error_px < 0.01f &&
                        std::find(evidence.independent_feature_indices.begin(),
                                  evidence.independent_feature_indices.end(), audit.associations[i]) ==
                            evidence.independent_feature_indices.end() &&
                        audit.observations[i].geometry_source == VisualObservationGeometrySource::UNKNOWN &&
                        audit.observations[i].triangulation_observations == 0,
                    "held landmark never enters pose objective or claims new triangulation");
    }
    const uint64_t fingerprint = fixture.map.PrefixFingerprint(fixture.map.Size());
    const VisualFeatureVector before = fixture.map.Features();
    VisualFeatureAppearanceUpdateReport report;
    VisualFeatureObservationAssociationVector accepted;
    std::string error;
    ok &= Check(fixture.map.UpdateConfirmedAppearances(audit.observations,
        audit.associations, VisualFeatureAppearanceUpdateConfig(), &report, &error, &accepted),
        "audited appearances update exact old IDs");
    ok &= Check(report.features_refreshed == 24 && report.descriptor_rows_added == 24 &&
                    report.geometry_updates == 0 && report.appended_features == 0 &&
                    accepted == audit.associations &&
                    fixture.map.PrefixFingerprint(fixture.map.Size()) == fingerprint,
                "appearance-only update preserves canonical identity and produces no geometry");
    for (std::size_t i = 0; i < fixture.map.Size(); ++i) {
        const auto& feature = fixture.map.Features()[i];
        ok &= Check((feature.position - before[i].position).norm() == 0.0f &&
                        cv::norm(feature.descriptor, before[i].descriptor, cv::NORM_HAMMING) == 0 &&
                        feature.descriptors.size() == 2 &&
                        feature.observations == before[i].observations &&
                        feature.successful_matches == before[i].successful_matches &&
                        feature.globally_verified == before[i].globally_verified &&
                        feature.triangulation_position_sigma_m == before[i].triangulation_position_sigma_m,
                    "only appearance bank changes");
    }
    return ok;
}

bool TestRejectedSupportCannotLearn() {
    PostScanAppearanceUpdate::Result result;
    Fixture adjacent;
    for (int i = 0; i < 3; ++i) adjacent.frames[i].frame_index = i;
    bool ok = Check(adjacent.Audit(&result) && result.observations.empty(),
                    "correlated nearby views cannot learn appearances");
    Fixture duplicate;
    duplicate.frames.assign(6, duplicate.frames.front());
    ok &= Check(duplicate.Audit(&result) && result.observations.empty() &&
                    result.report.duplicate_frames == 5,
                "duplicate accepted frame copies cannot invent independent support");
    Fixture sparse;
    for (auto& frame : sparse.frames) frame.matches.resize(19);
    ok &= Check(sparse.Audit(&result) && result.observations.empty() &&
                    result.report.frames_rejected_support == 3,
                "nineteen total reference matches are insufficient");
    Fixture suffix;
    std::string error;
    ok &= Check(PostScanAppearanceUpdate::Audit(suffix.map, 5, suffix.frames, suffix.camera,
        PostScanAppearanceUpdate::Config(), &result, &error) && result.observations.empty(),
        "unverified suffix cannot pose-support or receive appearance learning");
    Fixture brokenGeometry;
    for (auto& frame : brokenGeometry.frames) frame.matches.front().pixel.x() += 30.0f;
    ok &= Check(brokenGeometry.Audit(&result) &&
                    std::find(result.associations.begin(), result.associations.end(), 0) ==
                        result.associations.end() && result.report.matches_rejected_geometry == 3,
                "wrong image measurements cannot learn that feature appearance");
    Fixture selfSupported;
    for (auto& frame : selfSupported.frames) {
        // The supplied pose admits this held measurement (<3 px), but all
        // other pixels independently recover a pose that rejects it (>3 px).
        frame.camera_from_map.translation().x() += 0.006f;
        frame.matches.front().pixel.x() += 3.5f;
    }
    ok &= Check(selfSupported.Audit(&result) &&
                    result.report.matches_rejected_geometry == 0 &&
                    result.report.leave_one_out_rejected >= 3 &&
                    std::find(result.associations.begin(), result.associations.end(), 0) ==
                        result.associations.end(),
                "leave-one-out rejects a target admitted by its self-supported input pose");
    Fixture conflict;
    auto different = conflict.frames.front();
    different.matches.front().pixel.x() += 1;
    conflict.frames.push_back(different);
    ok &= Check(conflict.Audit(&result) && result.observations.empty() &&
                    result.report.conflicting_frames == 1,
                "different data claiming one frame identity invalidates that frame");
    return ok;
}

VisualFeatureObservationVector BankObservations(const VisualFeature& feature, int code) {
    VisualFeatureObservationVector rows;
    for (int i = 0; i < 3; ++i) {
        VisualFeatureObservation observation;
        observation.position = feature.position;
        observation.descriptor = Descriptor(code);
        observation.pixel = Eigen::Vector2f(320, 240);
        observation.source_id = 1;
        observation.frame_index = 5 * i;
        observation.timestamp = i;
        observation.has_camera_center = true;
        observation.observation_origin = static_cast<uint8_t>(VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE);
        rows.push_back(observation);
    }
    return rows;
}

bool TestFullBankKeepsRepresentativeAndReplacesOnlyRedundancy() {
    VisualFeature feature;
    feature.position = Eigen::Vector3f(0, 0, 3);
    feature.descriptor = Descriptor(0);
    for (int i = 0; i < 8; ++i) feature.descriptors.push_back(Descriptor(i));
    VisualFeatureMap map;
    std::string error;
    bool ok = Check(map.SetFeatures(VisualFeatureVector{feature}, &error), "full bank fixture");
    VisualFeatureAppearanceUpdateReport report;
    auto observations = BankObservations(map.Features()[0], 0x38);
    const VisualFeatureObservationAssociationVector associations(3, 0);
    ok &= Check(map.UpdateConfirmedAppearances(observations, associations,
        VisualFeatureAppearanceUpdateConfig(), &report, &error) &&
        report.descriptor_rows_replaced == 1 && map.Features()[0].descriptors.size() == 8 &&
        cv::norm(map.Features()[0].descriptor, Descriptor(0), cv::NORM_HAMMING) == 0 &&
        cv::norm(map.Features()[0].descriptors[1], Descriptor(0x38), cv::NORM_HAMMING) == 0,
        "full bank replaces deterministic redundant noncanonical appearance");
    const auto learned = map.Features()[0].descriptors;
    std::reverse(observations.begin(), observations.end());
    VisualFeatureMap reordered;
    reordered.SetFeatures(VisualFeatureVector{feature}, &error);
    ok &= Check(reordered.UpdateConfirmedAppearances(observations, associations,
        VisualFeatureAppearanceUpdateConfig(), &report, &error), "reordered support updates");
    for (std::size_t i = 0; i < learned.size(); ++i)
        ok &= Check(cv::norm(learned[i], reordered.Features()[0].descriptors[i], cv::NORM_HAMMING) == 0,
                    "bank update is deterministic under input ordering");
    observations = BankObservations(map.Features()[0], 0x38);
    ok &= Check(map.UpdateConfirmedAppearances(observations, associations,
        VisualFeatureAppearanceUpdateConfig(), &report, &error) &&
        report.features_refreshed == 0 && report.duplicate_appearances == 1,
        "already learned appearance does not create duplicate bank rows");
    return ok;
}

bool TestLegacyAppearanceHitNeverChangesGeometryOrPromotesCandidates() {
    BeliefMap belief(0.05f);
    const VoxelKey oldKey{0, 0, 60}, candidateKey{30, 0, 60}, missingKey{40, 0, 60};
    belief.SeedVoxels({std::make_tuple(oldKey, Eigen::Vector3f(0.01f, 0.01f, 3.01f), Descriptor(0))}, 6.0f);
    belief.UpsertObservation(candidateKey, true, 2.0f, Descriptor(0),
        Eigen::Vector3f(1.51f, 0.01f, 3.01f), 1, 1);
    BeliefVoxel oldBefore, candidateBefore, after, candidateAfter;
    belief.GetVoxel(oldKey, oldBefore); belief.GetVoxel(candidateKey, candidateBefore);
    BeliefMapMerger::Config config;
    config.decayAlpha = 0.5f;
    config.minContributors = 1; config.minCandidateClusterSize = 1;
    config.minCandidateWeight = 1;
    BeliefMapMerger merger(&belief, config);
    ObservationDelta delta;
    delta.robot_id = "appearance"; delta.voxel_size = 0.05f; delta.ts_us = 50;
    for (const auto& key : {oldKey, candidateKey, missingKey}) {
        ObservationDelta::Hit hit;
        hit.key = key; hit.centroid = Eigen::Vector3f(100, 200, 300);
        hit.descriptor = Descriptor(7); hit.appearance_only = true;
        hit.n_views = 99;
        delta.hits.push_back(hit);
    }
    auto report = merger.Merge(delta);
    belief.GetVoxel(oldKey, after); belief.GetVoxel(candidateKey, candidateAfter);
    bool ok = Check(report.voxels_observed == 1 && report.voxels_added_to_map == 0 &&
        report.voxels_removed_from_map == 0 && !belief.Has(missingKey) &&
        !candidateAfter.committed && candidateAfter.log_odds == candidateBefore.log_odds &&
        after.log_odds >= oldBefore.log_odds && after.w_sum == oldBefore.w_sum &&
        (after.centroid - oldBefore.centroid).norm() == 0 &&
        (after.c_mean - oldBefore.c_mean).norm() == 0 &&
        (after.c_M2 - oldBefore.c_M2).norm() == 0 && after.view_bins == oldBefore.view_bins &&
        after.n_positive == oldBefore.n_positive + 1 &&
        cv::norm(after.descriptor, Descriptor(7), cv::NORM_HAMMING) == 0,
        "appearance route preserves all geometry and occupancy while refreshing old appearance");
    delta.hits.resize(1);
    delta.hits.front().appearance_only = false;
    delta.hits.front().centroid = oldBefore.centroid + Eigen::Vector3f(0.01f, 0, 0);
    merger.Merge(delta);
    belief.GetVoxel(oldKey, after);
    ok &= Check(after.w_sum == oldBefore.w_sum + 1 &&
                    after.c_mean.x() > oldBefore.c_mean.x(),
                "ordinary legacy positive hit still updates Welford by default");
    return ok;
}

bool TestAdapterIdentityUpdateAndRepositoryCompatibility() {
    Fixture fixture;
    PostScanAppearanceUpdate::Result audit;
    bool ok = Check(fixture.Audit(&audit), "adapter input audited");
    FeatureMapBeliefAdapter adapter;
    std::string error;
    ok &= Check(adapter.Load("", fixture.map, &error), "appearance adapter seed");
    const auto before = adapter.Belief()->Snapshot();
    const std::size_t points = fixture.map.Size();
    FeatureMapBeliefAdapter::Report report;
    VisualFeatureObservationAssociationVector accepted;
    VisualFeatureMapUpdateReport geometryReport;
    ok &= Check(!fixture.map.AppendConfirmedObservations(audit.observations,
        VisualFeatureMapUpdateConfig(), &geometryReport, &error, &accepted) &&
        !adapter.Update(&fixture.map, audit.observations, VisualFeatureMapUpdateConfig(),
                        &accepted, &report, &error),
        "appearance provenance cannot fall through into any geometry update API");
    ok &= Check(adapter.UpdateAppearances(&fixture.map, audit.observations, audit.associations,
        VisualFeatureAppearanceUpdateConfig(), &accepted, &report, &error) &&
        report.appearance_only && report.hit_voxels == 24 &&
        report.appearance_update.features_refreshed == 24 &&
        report.appended_features == 0 && report.geometry_updates == 0 &&
        report.merge.voxels_added_to_map == 0 && report.merge.projected_missed == 0 &&
        fixture.map.Size() == points && accepted == audit.associations,
        "adapter uses direct old identity and one route hit per committed voxel");
    for (const auto& voxel : before) {
        BeliefVoxel after;
        adapter.Belief()->GetVoxel(voxel.key, after);
        ok &= Check(after.w_sum == voxel.w_sum && after.view_bins == voxel.view_bins &&
            (after.c_mean - voxel.c_mean).norm() == 0 && (after.c_M2 - voxel.c_M2).norm() == 0,
            "adapter never manufactures independent XYZ evidence");
    }
    const auto noHitBefore = adapter.Belief()->Snapshot();
    ok &= Check(adapter.UpdateAppearances(&fixture.map, audit.observations, audit.associations,
        VisualFeatureAppearanceUpdateConfig(), &accepted, &report, &error, false) &&
        accepted == audit.associations && report.hit_voxels == 0,
        "joint geometry route retains appearance associations without a second belief hit");
    for (const auto& voxel : noHitBefore) {
        BeliefVoxel after;
        adapter.Belief()->GetVoxel(voxel.key, after);
        ok &= Check(after.log_odds == voxel.log_odds && after.n_positive == voxel.n_positive,
            "joint appearance maintenance does not double-count route evidence");
    }
    ok &= Check(adapter.UpdateAppearances(&fixture.map, {}, {},
        VisualFeatureAppearanceUpdateConfig(), &accepted, &report, &error) &&
        report.hit_voxels == 0 && report.appearance_update.features_refreshed == 0 &&
        report.merge.voxels_added_to_map == 0,
        "empty appearance route skips merger and cannot promote unrelated candidates");
    for (const auto& voxel : noHitBefore) {
        BeliefVoxel after;
        adapter.Belief()->GetVoxel(voxel.key, after);
        ok &= Check(after.log_odds == voxel.log_odds && after.n_positive == voxel.n_positive &&
            after.w_sum == voxel.w_sum && after.view_bins == voxel.view_bins,
            "empty appearance route produces no decay, hits or geometric statistics");
    }
    const boost::filesystem::path temp = boost::filesystem::temp_directory_path() /
        boost::filesystem::unique_path("dm8-appearance-%%%%-%%%%");
    ok &= Check(adapter.Save(temp.string(), fixture.map, &error), "appearance generation saves bound repository");
    FeatureMapBeliefAdapter loaded;
    ok &= Check(loaded.Load(temp.string(), fixture.map, &error), "appearance generation reloads compatibly");
    boost::filesystem::remove_all(temp);
    return ok;
}

bool TestJointGeometryAndAppearanceBundle() {
    Fixture fixture;
    PostScanAppearanceUpdate::Result audit;
    std::string error;
    bool ok = Check(fixture.Audit(&audit), "joint route appearance audit");
    const auto boundary = fixture.map.Size();
    const auto fingerprint = fixture.map.PrefixFingerprint(boundary);
    VisualKeyframeRecord record;
    record.keyframe_id = 0;
    record.timestamp = 0.0;
    for (std::size_t i = 0; i < boundary; ++i) {
        record.descriptors.push_back(fixture.map.Features()[i].descriptor);
        record.feature_indices.push_back(static_cast<uint32_t>(i));
    }
    VisualKeyframeIndex index;
    ok &= Check(index.SetRecords(VisualKeyframeRecordVector{record}, boundary,
                                &error, fingerprint, boundary), "joint route reference index");
    FeatureMapBeliefAdapter adapter;
    const auto temp = boost::filesystem::temp_directory_path() /
        boost::filesystem::unique_path("dm8-joint-%%%%-%%%%");
    boost::filesystem::create_directories(temp);
    ok &= Check(adapter.Load((temp / "missing").string(), fixture.map, &error),
                "joint route belief seed");
    FeatureMapBeliefAdapter::Report appearanceReport, geometryReport;
    VisualFeatureObservationAssociationVector appearanceIds, geometryIds;
    ok &= Check(adapter.UpdateAppearances(&fixture.map, audit.observations, audit.associations,
        VisualFeatureAppearanceUpdateConfig(), &appearanceIds, &appearanceReport, &error, false) &&
        appearanceReport.appearance_update.features_refreshed == 24,
        "geometry-success route retains independent appearance learning");
    VisualFeatureObservationVector geometry;
    for (int i = 0; i < 2; ++i) {
        VisualFeatureObservation observation;
        observation.position = Eigen::Vector3f(2.01f, 0.01f, 3.01f);
        observation.camera_center = Eigen::Vector3f(0.1f * i, 0, 0);
        observation.has_camera_center = true;
        observation.descriptor = Descriptor(255);
        observation.timestamp = 1.0 + i;
        observation.frame_index = 20 + i * 5;
        observation.source_id = 11;
        observation.track_id = 99;
        observation.geometry_source = VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
        observation.triangulation_observations = 3;
        observation.position_uncertainty_m = 0.60f;
        geometry.push_back(observation);
    }
    VisualFeatureMapUpdateConfig config;
    config.ApplyRelaxedUpdateProfile();
    ok &= Check(adapter.Update(&fixture.map, geometry, config, &geometryIds,
        &geometryReport, &error) && geometryReport.appended_features == 1 &&
        fixture.map.PrefixFingerprint(boundary) == fingerprint,
        "joint route also appends new geometry without changing old XYZ");
    geometry.insert(geometry.end(), audit.observations.begin(), audit.observations.end());
    geometryIds.insert(geometryIds.end(), appearanceIds.begin(), appearanceIds.end());
    VisualKeyframeIndex extended;
    VisualKeyframeIndexExtensionReport extension;
    ok &= Check(index.ExtendWithObservations(fixture.map, boundary, geometry, geometryIds,
        VisualKeyframeIndexConfig(), &extended, &extension, &error, true) &&
        extension.appended_features_covered == 1 && extension.records_added >= 4,
        "one sidecar contains both new points and old-feature appearance route records");
    const auto mapPath = (temp / "joint.vmap").string();
    ok &= Check(fixture.map.SaveAtomic(mapPath, fixture.camera, &error) &&
        extended.SaveAtomic(mapPath + ".kidx", &error) &&
        adapter.Save((temp / "belief").string(), fixture.map, &error),
        "joint map/index/belief payloads serialize");
    VisualFeatureMap reloaded;
    VisualCameraModel camera;
    VisualKeyframeIndex reloadedIndex;
    FeatureMapBeliefAdapter reloadedBelief;
    ok &= Check(VisualFeatureMap::Load(mapPath, &reloaded, &camera, &error) &&
        VisualKeyframeIndex::Load(mapPath + ".kidx", &reloadedIndex, &error) &&
        reloadedIndex.CompatibleWithFeatureMap(reloaded) &&
        reloadedBelief.Load((temp / "belief").string(), reloaded, &error) &&
        reloaded.Size() == boundary + 1 && reloaded.Features()[0].descriptors.size() == 2,
        "fresh process sees both geometry and appearance in a compatible bundle");
    boost::filesystem::remove_all(temp);
    if (!ok) std::cerr << error << '\n';
    return ok;
}

}  // namespace
int main() {
    bool ok = true;
    ok &= TestLeaveOneOutEvidenceAndImmutableFeatureGeometry();
    ok &= TestRejectedSupportCannotLearn();
    ok &= TestFullBankKeepsRepresentativeAndReplacesOnlyRedundancy();
    ok &= TestLegacyAppearanceHitNeverChangesGeometryOrPromotesCandidates();
    ok &= TestAdapterIdentityUpdateAndRepositoryCompatibility();
    ok &= TestJointGeometryAndAppearanceBundle();
    return ok ? 0 : 1;
}
