#include "FeatureMapBeliefAdapter.h"
#include "VisualKeyframeIndex.h"
#include <boost/filesystem.hpp>
#include <fstream>
#include <iostream>
#include <limits>

using namespace ORB_SLAM3;
namespace fs = boost::filesystem;

bool Check(bool value, const char* label) {
    if (!value) std::cerr << "FAIL: " << label << '\n';
    return value;
}

bool WholeScanFusionTests(const fs::path& temp) {
    bool ok = true;
    std::string error;
    const cv::Mat oldDescriptor = cv::Mat::ones(1, 32, CV_8U) * 17;
    const cv::Mat changedDescriptor = cv::Mat::ones(1, 32, CV_8U) * 255;
    VisualFeature prior;
    prior.position = Eigen::Vector3f(0.01f, 0.01f, 2.01f);
    prior.descriptor = oldDescriptor.clone();
    const VoxelKey oldKey{0, 0, 40};
    FeatureMapBeliefAdapter::Config fusion;
    fusion.simple_whole_scan_fusion = true;
    fusion.robot_id = "single_robot";
    // Diversity settings cannot impose a second condition after sufficient
    // within-scan confidence in this mode.
    fusion.min_contributors = 4;
    VisualFeatureMapUpdateConfig update;
    update.minimum_confirmations = 100;
    update.preserve_existing_records = true;
    VisualCameraModel camera;
    camera.fx = camera.fy = 100.f;
    camera.cx = camera.cy = 100.f;
    camera.width = camera.height = 200;
    std::vector<cv::KeyPoint> pixels{cv::KeyPoint(100.5f, 100.5f, 1.f)};
    auto viewsAtDepth = [&](float depth) {
        std::vector<ObservationDelta::KeyFrameView> views;
        for (int index = 0; index < 12; ++index) {
            ObservationDelta::KeyFrameView view;
            FeatureMapBeliefAdapter::MakeView(camera,
                Eigen::Matrix4f::Identity(), pixels, changedDescriptor, &view);
            view.frame_id = index * 10;
            view.timestamp = index * 0.5;
            view.features.front().landmark_depth = depth;
            views.push_back(std::move(view));
        }
        return views;
    };
    auto seed = [&](VisualFeatureMap* map, FeatureMapBeliefAdapter* adapter) {
        return map->SetFeatures(VisualFeatureVector{prior}, &error) &&
               adapter->Load("", *map, &error);
    };
    auto observationsFor = [&](const Eigen::Vector3f& position, int count) {
        VisualFeatureObservationVector observations;
        for (int index = 0; index < count; ++index) {
            VisualFeatureObservation observation;
            observation.position = position;
            observation.descriptor = oldDescriptor.clone();
            observation.frame_index = 100 + index * 10;
            observation.timestamp = 10.0 + index * 0.5;
            observation.track_id = 900;
            observation.source_id = 31;
            observation.geometry_source =
                VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
            observation.triangulation_observations = count;
            observations.push_back(std::move(observation));
        }
        return observations;
    };

    VisualFeatureMap map;
    FeatureMapBeliefAdapter adapter(fusion);
    ok &= Check(seed(&map, &adapter), "whole-scan fixture seeds");
    auto observations = observationsFor(Eigen::Vector3f(1.01f, 0.01f, 2.01f), 2);
    observations[1].descriptor = changedDescriptor.clone();
    FeatureMapBeliefAdapter::Report report;
    VisualFeatureObservationAssociationVector associations;
    ok &= Check(adapter.Update(&map, observations, update, &associations,
                               &report, &error), "whole-scan add succeeds");
    BeliefVoxel voxel;
    ok &= Check(map.Size() == 2 && report.appended_features == 1 &&
                report.promoted_voxels == 1 && map.Features()[1].globally_verified &&
                map.Features()[1].descriptors.size() == 2 &&
                associations == VisualFeatureObservationAssociationVector({1, 1}),
                "probability immediately activates a final SLAM track without descriptor unanimity");
    ok &= Check(adapter.Belief()->GetVoxel(VoxelKey{20, 0, 40}, voxel) &&
                voxel.n_positive == 2 && voxel.n_observers == 1 &&
                std::abs(voxel.w_sum - 1.0) < 1.e-6,
                "separated views increase belief while one track has one geometric weight");

    VisualFeatureMap removalMap;
    FeatureMapBeliefAdapter removal(fusion);
    ok &= Check(seed(&removalMap, &removal), "single-scan removal fixture");
    const auto background = viewsAtDepth(3.f);
    ok &= Check(removal.Update(&removalMap, {}, update, &associations,
                &report, &error, background), "single-scan visible removal succeeds");
    ok &= Check(report.demoted_voxels == 1 && report.obsolete_features == 1 &&
                removalMap.Size() == 1 &&
                removalMap.Features()[0].lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
                removal.Belief()->GetVoxel(oldKey, voxel) && voxel.tombstoned &&
                voxel.n_negative == 8 && report.merge.negative_view_evidence == 8,
                "one robot deletes a visible vanished feature with bounded eight-view evidence");
    ok &= Check(removal.Save((temp / "whole_scan_removed").string(), removalMap, &error),
                "whole-scan tombstone persists");
    FeatureMapBeliefAdapter restoration(fusion);
    ok &= Check(restoration.Load((temp / "whole_scan_removed").string(), removalMap, &error) &&
                restoration.Update(&removalMap, observationsFor(prior.position, 3),
                    update, &associations, &report, &error),
                "monocular occupied evidence restores persisted feature");
    ok &= Check(removalMap.Size() == 1 && report.restored_voxels == 1 &&
                report.appended_features == 0 &&
                removalMap.Features()[0].lifecycle == VisualFeatureLifecycleState::ACTIVE &&
                (removalMap.Features()[0].position - prior.position).norm() < 1.e-6f &&
                associations == VisualFeatureObservationAssociationVector({0, 0, 0}),
                "restoration preserves old feature ID and reference geometry");

    for (const float depth : {0.f, 1.f}) {
        VisualFeatureMap protectedMap;
        FeatureMapBeliefAdapter protectedAdapter(fusion);
        ok &= Check(seed(&protectedMap, &protectedAdapter) &&
                    protectedAdapter.Update(&protectedMap, {}, update, nullptr,
                        &report, &error, viewsAtDepth(depth)),
                    "unknown and occluded visibility fixtures run");
        ok &= Check(protectedAdapter.Belief()->GetVoxel(oldKey, voxel) &&
                    voxel.n_negative == 0 && report.demoted_voxels == 0 &&
                    protectedMap.Features()[0].lifecycle == VisualFeatureLifecycleState::ACTIVE,
                    "unknown depth and foreground occlusion never count as disappearance");
    }
    VisualFeatureMap repeatedMap;
    FeatureMapBeliefAdapter repeated(fusion);
    auto duplicates = background;
    for (auto& view : duplicates) {
        view.frame_id = 7;
        view.timestamp = 1.0;
    }
    ok &= Check(seed(&repeatedMap, &repeated) &&
                repeated.Update(&repeatedMap, {}, update, nullptr, &report,
                    &error, duplicates) && repeated.Belief()->GetVoxel(oldKey, voxel) &&
                voxel.n_negative == 1 && report.demoted_voxels == 0,
                "duplicate keyframes cannot manufacture deletion confidence");

    // Keep insufficient probability in the sidecar across independently
    // restarted scans; it must not depend on process-local pending clusters.
    auto pendingConfig = fusion;
    pendingConfig.commit_threshold = 0.9f;
    VisualFeatureMap pendingMap;
    FeatureMapBeliefAdapter pending(pendingConfig);
    auto closeViews = observationsFor(Eigen::Vector3f(2.01f, 0.01f, 2.01f), 2);
    closeViews[1].timestamp = closeViews[0].timestamp + 0.01;
    ok &= Check(seed(&pendingMap, &pending) &&
                pending.Update(&pendingMap, closeViews, update, nullptr, &report, &error) &&
                pendingMap.Size() == 1 && report.pending_voxels == 1 &&
                pending.Save((temp / "whole_scan_pending").string(), pendingMap, &error),
                "insufficient voxel probability persists without feature clustering");
    FeatureMapBeliefAdapter next(pendingConfig);
    for (auto& observation : closeViews) observation.timestamp += 20.0;
    ok &= Check(next.Load((temp / "whole_scan_pending").string(), pendingMap, &error) &&
                next.Update(&pendingMap, closeViews, update, nullptr, &report, &error) &&
                pendingMap.Size() == 2 && report.promoted_voxels == 1 &&
                pendingMap.Features()[1].globally_verified,
                "later same-robot scan can complete probability and activate the feature");
    return ok;
}

bool WholeScanCapacityTests(const fs::path& temp) {
    std::string error;
    bool ok = true;
    VisualFeatureVector features(4);
    for (std::size_t index = 0; index < features.size(); ++index) {
        features[index].position = Eigen::Vector3f(static_cast<float>(index),0,2);
        features[index].descriptor = cv::Mat::ones(1,32,CV_8U)*17;
    }
    features[1].lifecycle = VisualFeatureLifecycleState::OBSOLETE;
    features[2].lifecycle = VisualFeatureLifecycleState::REPLACED;
    features[3].lifecycle = VisualFeatureLifecycleState::UNCERTAIN;
    VisualFeatureMap map;
    ok &= Check(map.SetFeatures(features,&error),"capacity fixture retains retired history");
    VisualFeatureMapUpdateConfig config;
    config.max_features = 3;
    auto observation = [](uint64_t track, float x) {
        VisualFeatureObservation row;
        row.track_id = track;
        row.source_id = 1;
        row.frame_index = 10;
        row.timestamp = 1;
        row.position = Eigen::Vector3f(x,0,2);
        row.descriptor = cv::Mat::ones(1,32,CV_8U)*17;
        row.local_position_uncertainty_m = 0.03f;
        return row;
    };
    VisualFeatureMapUpdateReport report;
    VisualFeatureObservationAssociationVector associations;
    // New track sorts before restoration, yet restoration must get the slot.
    ok &= Check(map.MergeCommittedLandmarks({observation(10,4),observation(99,1)},
        config,&report,&error,&associations,{1}),"restore/new capacity transaction succeeds");
    ok &= Check(map.Size() == 4 && map.Features()[1].lifecycle == VisualFeatureLifecycleState::ACTIVE &&
        map.Features()[2].lifecycle == VisualFeatureLifecycleState::REPLACED &&
        report.restored_features == 1 && report.confirmed_features == 0 && report.capacity_rejections == 1 &&
        report.capacity_live_before == 2 && report.capacity_live_after == 3 &&
        associations == VisualFeatureObservationAssociationVector({kInvalidVisualFeatureIndex,1}),
        "restoration precedes new insertion; uncertain consumes capacity, retired history does not");
    ok &= Check(map.MarkFeatureObsolete(0,&error),"retiring a point releases one live slot");
    ok &= Check(map.MergeCommittedLandmarks({observation(10,4),observation(11,4.02f)},
        config,&report,&error,&associations),"append after retirement succeeds");
    ok &= Check(map.Size() == 5 && report.confirmed_features == 1 && report.capacity_rejections == 0 &&
        report.capacity_live_before == 2 && report.capacity_live_after == 3 &&
        associations == VisualFeatureObservationAssociationVector({4,4}) &&
        map.Features()[0].lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
        map.Features()[4].triangulation_position_sigma_m == 0.03f,
        "freed capacity admits geometry and duplicate new tracks merge without changing persistent IDs");
    ok &= Check(map.MergeCommittedLandmarks({observation(20,4),observation(21,6),observation(22,0)},
        config,&report,&error,&associations,{0}),"full live-budget matching succeeds");
    ok &= Check(map.Size() == 5 && report.capacity_rejections == 2 &&
        report.capacity_live_after == 3 && report.restored_features == 0 &&
        associations[0] == 4 && associations[1] == kInvalidVisualFeatureIndex &&
        associations[2] == kInvalidVisualFeatureIndex,
        "full live budget allows existing matches while preventing appends and over-budget restoration");
    VisualCameraModel camera;
    camera.fx = camera.fy = 100;
    camera.cx = camera.cy = 100;
    camera.width = camera.height = 200;
    const std::string path = (temp/"capacity_history.vmap").string();
    VisualFeatureMap loaded;
    VisualCameraModel loaded_camera;
    ok &= Check(map.Save(path,camera,&error) && VisualFeatureMap::Load(path,&loaded,&loaded_camera,&error),
        "retained history and new stable IDs survive native serialization");
    ok &= Check(loaded.Size() == 5 && loaded.Features()[0].lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
        loaded.Features()[2].lifecycle == VisualFeatureLifecycleState::REPLACED &&
        loaded.Features()[4].position == map.Features()[4].position,
        "saved record count may exceed active capacity without dropping recoverable history");
    VisualKeyframeRecord record;
    record.keyframe_id = 3;
    record.timestamp = 1;
    record.descriptors = cv::Mat(5,32,CV_8U);
    for (uint32_t index = 0; index < 5; ++index) {
        loaded.Features()[index].descriptor.copyTo(record.descriptors.row(index));
        record.feature_indices.push_back(index);
    }
    VisualKeyframeIndex index, reloaded_index;
    ok &= Check(index.SetRecords(VisualKeyframeRecordVector{record},loaded.Size(),&error,
        loaded.PrefixFingerprint(loaded.Size())) && index.Save(path+".kidx",&error) &&
        VisualKeyframeIndex::Load(path+".kidx",&reloaded_index,&error) &&
        reloaded_index.CompatibleWithFeatureMap(loaded) &&
        reloaded_index.Records()[0].feature_indices.back() == 4,
        "native index keeps retired and appended feature IDs when total records exceed live budget");
    VisualFeatureMap dense;
    VisualFeature initial;
    initial.position = Eigen::Vector3f(0.01f,0.01f,2.01f);
    initial.descriptor = cv::Mat::zeros(1,32,CV_8U);
    ok &= Check(dense.SetFeatures(VisualFeatureVector{initial},&error),"local budget fixture");
    config.max_features = 10;
    config.maximum_new_landmarks_per_voxel = 2;
    auto first = observation(100,0.02f);
    first.position = Eigen::Vector3f(0.02f,0.01f,2.01f);
    first.descriptor = cv::Mat::ones(1,32,CV_8U)*255;
    auto extra = first;
    extra.track_id = 101;
    extra.position.x() = 0.03f;
    extra.descriptor = cv::Mat(1,32,CV_8U,cv::Scalar(170));
    auto refresh = first;
    refresh.track_id = 102;
    ok &= Check(dense.MergeCommittedLandmarks({first,extra,refresh},config,&report,&error,&associations),
        "occupied-voxel new appearance, redundant track and density budget run");
    if (!(dense.Size() == 2 && report.local_capacity_rejections == 1 &&
        associations == VisualFeatureObservationAssociationVector({1,kInvalidVisualFeatureIndex,1}))) {
        std::cerr << "density diagnostic size=" << dense.Size() << " added=" << report.confirmed_features
                  << " local_rejected=" << report.local_capacity_rejections
                  << " global_rejected=" << report.capacity_rejections << " associations=";
        for (const auto id : associations) std::cerr << id << ',';
        std::cerr << '\n';
    }
    ok &= Check(dense.Size() == 2 && report.confirmed_features == 1 &&
        report.local_capacity_rejections == 1 && report.capacity_rejections == 0 &&
        associations == VisualFeatureObservationAssociationVector({1,kInvalidVisualFeatureIndex,1}),
        "occupied voxel accepts a distinct feature and still merges at its density limit");
    ok &= Check(dense.MarkFeatureObsolete(1,&error) &&
        dense.MergeCommittedLandmarks({extra},config,&report,&error,&associations) &&
        dense.Size() == 3 && report.confirmed_features == 1 &&
        report.local_capacity_rejections == 0 && associations[0] == 2,
        "retired local feature releases density budget while preserving its record ID");
    return ok;
}

int main() {
    bool ok = true;
    std::string error;
    fs::path temp = fs::temp_directory_path() / fs::unique_path("dm8-belief-%%%%-%%%%");
    fs::create_directories(temp);
    ok &= WholeScanCapacityTests(temp);
    VisualFeatureMap map;
    VisualFeature feature;
    feature.position = Eigen::Vector3f(0.01f, 0.01f, 2.01f);
    feature.descriptor = cv::Mat::ones(1, 32, CV_8U) * 17;
    VisualFeatureVector features{feature};
    ok &= Check(map.SetFeatures(features, &error), "seed feature map");
    FeatureMapBeliefAdapter adapter;
    ok &= Check(adapter.Load((temp / "missing").string(), map, &error), "first generation seeds in memory");
    ok &= Check(!fs::exists(temp / "missing"), "load does not persist");
    VisualFeatureMapUpdateConfig config;
    config.minimum_confirmations = 3;
    config.minimum_frame_gap = 3;
    VisualFeatureObservationVector observations;
    for (int i = 0; i < 3; ++i) {
        VisualFeatureObservation o;
        o.position = Eigen::Vector3f(1.01f, 0.01f, 2.01f);
        o.descriptor = cv::Mat::ones(1, 32, CV_8U) * 255;
        o.frame_index = i * 4;
        o.timestamp = 0.4 * i;
        o.source_id = 1;
        o.track_id = 25;
        observations.push_back(o);
    }
    FeatureMapBeliefAdapter::Report report;
    VisualFeatureObservationAssociationVector associations;
    ok &= Check(adapter.Update(&map, observations, config, &associations, &report, &error), "merge audited route");
    ok &= Check(map.Size() == 2 && report.appended_features == 1 &&
                report.promoted_voxels == 1 && report.feature_update.confirmed_features == 1,
                "independent frames promote one feature in first route");
    ok &= Check(associations.size() == 3 && associations[0] == 1 &&
                associations[1] == 1 && associations[2] == 1,
                "associations retain original observation indexing");
    BeliefVoxel voxel;
    ok &= Check(adapter.Belief()->GetVoxel(VoxelKey{20, 0, 40}, voxel) &&
                voxel.n_positive == 1 && voxel.n_observers == 1,
                "repeated frames contribute one route-level Bayesian hit");
    ok &= Check(adapter.Save((temp / "round1").string(), map, &error), "save map-bound generation");
    FeatureMapBeliefAdapter next;
    ok &= Check(next.Load((temp / "round1").string(), map, &error), "next route loads same generation");
    for (auto& o : observations) { o.timestamp += 5.; o.source_id = 2; }
    ok &= Check(next.Update(&map, observations, config, &associations, &report, &error), "second route refreshes");
    ok &= Check(map.Size() == 2 && report.appended_features == 0 &&
                next.Belief()->GetVoxel(VoxelKey{20, 0, 40}, voxel) &&
                voxel.n_positive == 2 && voxel.n_observers == 1,
                "sessions accumulate without inventing distinct robots or duplicate features");

    // Multiple copies from one frame cannot invent independent support.
    auto duplicated = observations;
    for (auto& o : duplicated) { o.position.x() = 3.01f; o.frame_index = 40; o.timestamp = 10.; o.track_id = 30; }
    ok &= Check(next.Update(&map, duplicated, config, &associations, &report, &error), "one-frame input handled");
    ok &= Check(map.Size() == 2 && report.promoted_voxels == 0, "one-frame duplicates stay pending");
    for (auto& o : duplicated) o.frame_index = -1;
    ok &= Check(next.Update(&map, duplicated, config, &associations, &report, &error) &&
                report.hit_voxels == 0 && report.skipped_untrusted == 3,
                "unknown frame identity is not independent evidence");
    ok &= Check(next.Save((temp / "round2").string(), map, &error), "save accumulated generation");
    VisualFeatureMap wrong;
    features[0].position.x() += 1;
    ok &= Check(wrong.SetFeatures(features, &error), "construct unrelated map");
    FeatureMapBeliefAdapter mismatch;
    ok &= Check(!mismatch.Load((temp / "round2").string(), wrong, &error), "reject unrelated map generation");
    fs::create_directories(temp / "corrupt");
    ok &= Check(!mismatch.Load((temp / "corrupt").string(), map, &error), "existing empty repository is corruption, not first run");
    std::ofstream damaged((temp / "round2" / "beliefs.bin").string(), std::ios::binary | std::ios::trunc);
    damaged << 'x'; damaged.close();
    ok &= Check(!mismatch.Load((temp / "round2").string(), map, &error), "reject truncated belief payload");

    VisualFeatureMap probeMap;
    feature.position = Eigen::Vector3f(0, 0, 2);
    ok &= Check(probeMap.SetFeatures(VisualFeatureVector{feature}, &error), "projection seed");
    FeatureMapBeliefAdapter probeAdapter;
    ok &= Check(probeAdapter.Load((temp / "probe_missing").string(), probeMap, &error), "projection adapter");
    VisualCameraModel camera;
    camera.fx = camera.fy = 400; camera.cx = 320; camera.cy = 240;
    camera.width = 640; camera.height = 480;
    std::vector<cv::KeyPoint> keys{cv::KeyPoint(320, 240, 8)};
    ObservationDelta::KeyFrameView view;
    ok &= Check(FeatureMapBeliefAdapter::MakeView(camera, Eigen::Matrix4f::Identity(),
                  keys, feature.descriptor, &view), "construct projection view from camera observations");
    ok &= Check(probeAdapter.Update(&probeMap, {}, config, &associations, &report, &error, {view}) &&
                report.merge.projected_confirmed == 1, "legacy descriptor probe confirms old geometry");
    const cv::Mat other = cv::Mat::ones(1, 32, CV_8U) * 255;
    FeatureMapBeliefAdapter::MakeView(camera, Eigen::Matrix4f::Identity(), keys, other, &view);
    ok &= Check(probeAdapter.Update(&probeMap, {}, config, &associations, &report, &error, {view}) &&
                report.merge.projected_missed == 0, "single textured miss is insufficient");
    auto view2 = view;
    view2.T_global_to_camera(0, 3) = -0.01f;
    view2.position_in_global.x() = 0.01f;
    for (int i = 0; i < 12; ++i)
        ok &= Check(probeAdapter.Update(&probeMap, {}, config, &associations, &report, &error,
                                       {view, view2}), "repeated audited route misses");
    ok &= Check(probeMap.Features()[0].lifecycle == VisualFeatureLifecycleState::OBSOLETE,
                "legacy demotion is reflected in persistent visual map without erasing records");
    VisualFeatureMap lifecycleMap;
    feature.lifecycle = VisualFeatureLifecycleState::ACTIVE;
    ok &= Check(lifecycleMap.SetFeatures(VisualFeatureVector{feature}, &error),
                "reference lifecycle seed");
    FeatureMapBeliefAdapter lifecycleAdapter;
    ok &= Check(lifecycleAdapter.Load((temp / "lifecycle_missing").string(), lifecycleMap, &error),
                "reference lifecycle repository");
    VisualFeatureLifecycleEvidenceVector misses;
    for (int i = 0; i < 8; ++i) {
        VisualFeatureLifecycleEvidence item;
        item.feature_index = 0;
        item.source_id = 99;
        item.frame_index = 10 + i * 5;
        item.timestamp = 1.0 + i;
        item.predicted_visible = true;
        item.reference_viewpoint_known = true;
        item.minimum_viewpoint_angle_deg = 10.f;
        misses.push_back(item);
    }
    auto repeatedMisses = misses;
    repeatedMisses.insert(repeatedMisses.end(), misses.begin(), misses.end());
    const auto originalPosition = lifecycleMap.Features()[0].position;
    const auto originalBank = lifecycleMap.Features()[0].descriptors;
    BeliefVoxel beliefBefore;
    lifecycleAdapter.Belief()->GetVoxel(VoxelKey{0, 0, 40}, beliefBefore);
    ok &= Check(lifecycleAdapter.UpdateReferenceEvidence(&lifecycleMap, 1, repeatedMisses,
                    VisualFeatureLifecycleConfig(), &report, &error),
                "reference misses update without geometry registration");
    ok &= Check(report.valid_observations == 8 && report.reference_duplicate_evidence == 8 &&
                    lifecycleMap.Features()[0].consecutive_failures == 8 &&
                    lifecycleMap.Features()[0].lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
                    lifecycleMap.Features()[0].position == originalPosition &&
                    lifecycleMap.Features()[0].descriptors.size() == originalBank.size(),
                "weak misses counted once and preserve geometry and appearance");
    BeliefVoxel beliefAfter;
    lifecycleAdapter.Belief()->GetVoxel(VoxelKey{0, 0, 40}, beliefAfter);
    ok &= Check(beliefBefore.n_negative == beliefAfter.n_negative &&
                    beliefBefore.log_odds == beliefAfter.log_odds &&
                    beliefBefore.w_sum == beliefAfter.w_sum,
                "feature miss does not create a duplicate voxel penalty");
    ok &= Check(lifecycleAdapter.Save((temp / "lifecycle_saved").string(), lifecycleMap, &error),
                "reference evidence watermark saved");
    FeatureMapBeliefAdapter reloadedLifecycle;
    ok &= Check(reloadedLifecycle.Load((temp / "lifecycle_saved").string(), lifecycleMap, &error) &&
                    reloadedLifecycle.UpdateReferenceEvidence(&lifecycleMap, 1, misses,
                        VisualFeatureLifecycleConfig(), &report, &error) &&
                    report.valid_observations == 0 && report.reference_duplicate_evidence == 8 &&
                    lifecycleMap.Features()[0].consecutive_failures == 8,
                "fresh process replay cannot count same archived misses twice");
    auto adjacent = misses.back();
    adjacent.frame_index += 1;
    adjacent.timestamp += 0.1;
    adjacent.matched = true;
    adjacent.reprojection_error_px = 0.2f;
    ok &= Check(reloadedLifecycle.UpdateReferenceEvidence(&lifecycleMap, 1, {adjacent},
                    VisualFeatureLifecycleConfig(), &report, &error) &&
                    report.valid_observations == 0 &&
                    lifecycleMap.Features()[0].consecutive_successes == 0,
                "persisted independence gap also suppresses adjacent positive evidence");
    auto conflict = misses;
    conflict.push_back(misses[0]);
    conflict.back().matched = true;
    conflict.back().reprojection_error_px = 0.1f;
    ok &= Check(!reloadedLifecycle.UpdateReferenceEvidence(&lifecycleMap, 1, conflict,
                    VisualFeatureLifecycleConfig(), &report, &error) &&
                    lifecycleMap.Features()[0].consecutive_failures == 8,
                "conflicting identities fail without partial mutation");
    VisualFeatureLifecycleEvidenceVector recoveries;
    for (int i = 0; i < 2; ++i) {
        auto item = misses[0];
        item.frame_index = 60 + i * 5;
        item.timestamp = 20. + i;
        item.matched = true;
        item.reprojection_error_px = 0.2f;
        recoveries.push_back(item);
    }
    auto invalidRecoveries = recoveries;
    invalidRecoveries.back().position_error_m = std::numeric_limits<float>::quiet_NaN();
    ok &= Check(!reloadedLifecycle.UpdateReferenceEvidence(&lifecycleMap, 1, invalidRecoveries,
                    VisualFeatureLifecycleConfig(), &report, &error) &&
                    lifecycleMap.Features()[0].consecutive_successes == 0,
                "invalid optional quality fails before advancing evidence watermarks");
    ok &= Check(reloadedLifecycle.UpdateReferenceEvidence(&lifecycleMap, 1, recoveries,
                    VisualFeatureLifecycleConfig(), &report, &error) &&
                    report.reference_lifecycle.reactivated == 1 &&
                    lifecycleMap.Features()[0].lifecycle == VisualFeatureLifecycleState::ACTIVE,
                "independently verified repeated matches restore soft-retired reference feature");
    VisualFeatureMap expandedMap;
    feature.position = Eigen::Vector3f(0.01f, 0.01f, 2.01f);
    feature.descriptor = cv::Mat::ones(1, 32, CV_8U) * 17;
    feature.descriptors.clear();
    ok &= Check(expandedMap.SetFeatures(VisualFeatureVector{feature}, &error), "expansion seed");
    FeatureMapBeliefAdapter expandedAdapter;
    ok &= Check(expandedAdapter.Load((temp / "expanded_missing").string(), expandedMap, &error),
                "expansion belief seed");
    VisualFeatureMapUpdateConfig expandedConfig;
    expandedConfig.ApplyRelaxedUpdateProfile();
    VisualFeatureObservationVector expandedObservations;
    for (int i = 0; i < 2; ++i) {
        VisualFeatureObservation o;
        o.position = Eigen::Vector3f(0.06f, 0.01f, 2.01f);
        o.descriptor = feature.descriptor.clone();
        o.frame_index = i * 5;
        o.timestamp = 1.0 + i;
        o.source_id = 321;
        o.track_id = 321;
        o.triangulation_observations = 3;
        o.geometry_source = VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
        o.position_uncertainty_m = 0.60f;
        expandedObservations.push_back(o);
        o.position.x() = 1.01f;
        o.descriptor = cv::Mat(1, 32, CV_8U, cv::Scalar(255));
        o.track_id = 322;
        expandedObservations.push_back(o);
    }
    const bool expansionUpdated = expandedAdapter.Update(
        &expandedMap, expandedObservations, expandedConfig,
        &associations, &report, &error);
    if (!expansionUpdated || expandedMap.Size() != 2 || report.appended_features != 1) {
        std::cerr << "expansion: updated=" << expansionUpdated
                  << " size=" << expandedMap.Size()
                  << " appended=" << report.appended_features
                  << " matched=" << report.feature_update.matched_existing_features
                  << " pending=" << report.feature_update.pending_clusters
                  << " invalid=" << report.feature_update.invalid_observations
                  << " uncertainty_rejected=" << report.feature_update.uncertainty_rejections
                  << " error=" << error << '\n';
    }
    ok &= Check(expansionUpdated && expandedMap.Size() == 2 &&
                    report.appended_features == 1 &&
                    expandedMap.Features()[0].position == feature.position &&
                    !expandedMap.Features()[1].globally_verified,
                "expansion adds two-view geometry while preserving reference XYZ and quarantine");
    ok &= Check(expandedAdapter.Save((temp / "expanded_saved").string(), expandedMap, &error),
                "expanded generation has a compatible saved belief repository");
    ok &= WholeScanFusionTests(temp);
    fs::remove_all(temp);
    return ok ? 0 : 1;
}
