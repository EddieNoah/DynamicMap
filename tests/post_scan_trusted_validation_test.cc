#include "PostScanTrustedValidation.h"

#include <Eigen/Core>

#include <iostream>
#include <string>

using namespace ORB_SLAM3;

namespace {

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

cv::Mat Descriptor(unsigned char value) {
    return cv::Mat(1, 32, CV_8U, cv::Scalar(value)).clone();
}

struct Fixture {
    VisualFeatureMap map;
    VisualCameraModel camera;
    PostScanTrustedValidation::TrustedViewVector views;
    VisualFeatureObservationVector observations;
    VisualFeatureObservationAssociationVector associations;

    Fixture() {
        camera.fx = camera.fy = 500.0f;
        camera.cx = 320.0f;
        camera.cy = 240.0f;
        camera.width = 640;
        camera.height = 480;
        // Cached pixels already use the ideal image; nonzero raw-camera
        // distortion must not be applied to them again by this module.
        camera.distortion = {-0.2f, 0.04f, 0.0f, 0.0f};
        VisualFeatureVector features(3);
        features[0].position = Eigen::Vector3f(0.0f, 0.0f, 4.0f);
        features[0].descriptor = Descriptor(0);
        features[1].position = Eigen::Vector3f(0.2f, 0.1f, 4.0f);
        features[1].descriptor = Descriptor(0x55);
        features[1].descriptors = {Descriptor(0x55), Descriptor(0xaa)};
        features[2].position = Eigen::Vector3f(-0.4f, 0.2f, 3.0f);
        features[2].descriptor = Descriptor(0x0f);
        std::string error;
        if (!map.SetFeatures(std::move(features), &error)) {
            std::cerr << "fixture failed: " << error << '\n';
        }
        for (int index = 0; index < 3; ++index) {
            PostScanTrustedValidation::TrustedView view;
            view.source_id = 9;
            view.frame_index = index * 5;
            view.timestamp = 1.0 + index * 0.5;
            view.verified_reference_landmarks = 6;
            view.camera_from_map = Sophus::SE3f(
                Sophus::SO3f(), Eigen::Vector3f(-0.05f * index, 0.0f, 0.0f));
            views.push_back(view);
            const Eigen::Vector3f point =
                view.camera_from_map * map.Features()[1].position;
            VisualFeatureObservation observation;
            observation.position = map.Features()[1].position;
            observation.pixel = Eigen::Vector2f(
                camera.fx * point.x() / point.z() + camera.cx,
                camera.fy * point.y() / point.z() + camera.cy);
            observation.source_id = view.source_id;
            observation.frame_index = view.frame_index;
            observation.timestamp = view.timestamp;
            observation.descriptor = Descriptor(0xaa);
            observation.track_id = 40;
            observation.has_projection_geometry = true;
            observations.push_back(observation);
            associations.push_back(1);
        }
    }

    bool Validate(VisualFeatureLifecycleEvidenceVector* evidence,
                  PostScanTrustedValidation::Report* report,
                  std::string* error) const {
        return PostScanTrustedValidation::Validate(
            map, 1, observations, associations, views, camera,
            PostScanTrustedValidation::Config(), evidence, report, error);
    }
};

bool TestTrustedOldMapViewsVerifySuffix() {
    Fixture fixture;
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    std::string error;
    bool ok = Check(fixture.Validate(&evidence, &report, &error),
                    "trusted suffix audit completes");
    ok &= Check(evidence.size() == 3 && report.appended_features_supported == 1 &&
                    report.output_evidence == 3 &&
                    !fixture.map.Features()[1].globally_verified,
                "three separated old-map views produce evidence without mutating map");
    for (const auto& row : evidence) {
        ok &= Check(row.feature_index == 1 && row.matched &&
                        row.predicted_visible && row.trusted_map_validation,
                    "evidence keeps suffix identity and trusted positive status");
    }
    VisualFeatureMap applied = fixture.map;
    VisualFeatureLifecycleConfig lifecycle;
    lifecycle.require_viewpoint_compatibility = false;
    VisualFeatureLifecycleReport lifecycleReport;
    ok &= Check(applied.ApplyLifecycleEvidence(
                    evidence, lifecycle, &lifecycleReport, &error),
                "existing lifecycle API consumes trusted scan-end evidence");
    ok &= Check(applied.Features()[1].globally_verified &&
                    applied.Features()[1].trusted_map_validation_count >= 2 &&
                    lifecycleReport.newly_verified == 1 &&
                    !applied.Features()[2].globally_verified,
                "only independently checked suffix becomes verified");
    fixture.map = applied;
    ok &= Check(fixture.Validate(&evidence, &report, &error) && evidence.empty(),
                "already verified suffix is not revalidated or overcounted");
    for (auto& view : fixture.views) { view.frame_index += 20; view.timestamp += 2.0; }
    for (auto& observation : fixture.observations) { observation.frame_index += 20; observation.timestamp += 2.0; }
    PostScanTrustedValidation::Config revalidation;
    revalidation.revalidate_verified_features = true;
    lifecycle.allow_verified_revalidation = true;
    ok &= Check(PostScanTrustedValidation::Validate(fixture.map,1,fixture.observations,
        fixture.associations,fixture.views,fixture.camera,revalidation,&evidence,&report,&error) &&
        evidence.size() == 3 && fixture.map.ApplyLifecycleEvidence(evidence,lifecycle,&lifecycleReport,&error) &&
        fixture.map.Features()[1].trusted_map_validation_count ==
            applied.Features()[1].trusted_map_validation_count + 3 && lifecycleReport.newly_verified == 0,
        "later independent views mature an already verified point without another promotion");
    ok &= Check(PostScanTrustedValidation::Validate(fixture.map,1,fixture.observations,
        fixture.associations,fixture.views,fixture.camera,revalidation,&evidence,&report,&error) && evidence.empty(),
        "replaying old validation views does not manufacture maturity");
    return ok;
}

bool TestLocalSelfConsistencyDoesNotValidateGlobalPose() {
    Fixture fixture;
    // These image measurements and cached local camera values still agree
    // with the point.  The independently accepted old-map pose contradicts
    // them, so local self-consistency must not release the point quarantine.
    for (auto& view : fixture.views) {
        view.camera_from_map.translation().x() += 1.0f;
    }
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    std::string error;
    return Check(fixture.Validate(&evidence, &report, &error) &&
                     evidence.empty() &&
                     report.observations_rejected_geometry == 3 &&
                     !fixture.map.Features()[1].globally_verified,
                 "wrong old-map poses reject locally consistent new points");
}

bool TestTwoIndependentViewsForExpandedMap() {
    Fixture fixture;
    fixture.views.resize(2);
    fixture.observations.resize(2);
    fixture.associations.resize(2);
    PostScanTrustedValidation::Config config;
    config.minimum_independent_views = 2;
    config.maximum_reprojection_error_px = 5.0f;
    config.maximum_association_position_error_m = 0.20f;
    config.maximum_descriptor_distance = 80;
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    VisualFeatureLifecycleReport lifecycle;
    std::string error;
    bool ok = Check(PostScanTrustedValidation::Validate(
        fixture.map, 1, fixture.observations, fixture.associations, fixture.views,
        fixture.camera, config, &evidence, &report, &error) && evidence.size() == 2 &&
        fixture.map.ApplyLifecycleEvidence(evidence, VisualFeatureLifecycleConfig(),
                                          &lifecycle, &error) &&
        fixture.map.Features()[1].globally_verified && lifecycle.newly_verified == 1,
        "two separated old-map anchors release an expanded landmark");
    Fixture repeated;
    repeated.views.resize(2);
    repeated.observations.resize(2);
    repeated.associations.resize(2);
    repeated.views[1] = repeated.views[0];
    repeated.observations[1] = repeated.observations[0];
    ok &= Check(PostScanTrustedValidation::Validate(
        repeated.map, 1, repeated.observations, repeated.associations, repeated.views,
        repeated.camera, config, &evidence, &report, &error) && evidence.empty(),
        "two copies of one anchor cannot release a new landmark");
    return ok;
}

bool TestDuplicateAndNearbyViewsAreNotIndependent() {
    Fixture fixture;
    fixture.observations.assign(12, fixture.observations.front());
    fixture.associations.assign(12, 1);
    fixture.views.assign(12, fixture.views.front());
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    std::string error;
    bool ok = Check(fixture.Validate(&evidence, &report, &error) &&
                        evidence.empty() && report.trusted_views == 1 &&
                        report.duplicate_observations == 11,
                    "duplicate observation/view copies cannot invent support");
    Fixture nearby;
    for (int index = 0; index < 3; ++index) {
        nearby.views[index].frame_index = index;
        nearby.observations[index].frame_index = index;
    }
    ok &= Check(nearby.Validate(&evidence, &report, &error) &&
                    evidence.empty() &&
                    report.temporally_suppressed_observations == 2,
                "adjacent views cannot pass the five-frame gap rule");
    Fixture insufficient;
    insufficient.views.resize(2);
    insufficient.observations.resize(2);
    insufficient.associations.resize(2);
    ok &= Check(insufficient.Validate(&evidence, &report, &error) &&
                    evidence.empty(),
                "two separated views do not pass the default three-view gate");
    return ok;
}

bool TestIdentityAndOldReferenceSupport() {
    Fixture fixture;
    for (auto& observation : fixture.observations) ++observation.source_id;
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    std::string error;
    bool ok = Check(fixture.Validate(&evidence, &report, &error) &&
                        evidence.empty() &&
                        report.observations_rejected_view_identity == 3,
                    "source mismatch cannot borrow another view's old-map pose");
    Fixture timestamp;
    for (auto& observation : timestamp.observations) observation.timestamp += 0.01;
    ok &= Check(timestamp.Validate(&evidence, &report, &error) &&
                    evidence.empty() &&
                    report.observations_rejected_view_identity == 3,
                "timestamp mismatch rejects a reused frame identity");
    Fixture association;
    association.associations.assign(3, 2);
    ok &= Check(association.Validate(&evidence, &report, &error) &&
                    evidence.empty() &&
                    report.observations_rejected_association == 3,
                "wrong feature association fails stored position and appearance audit");
    Fixture weakReference;
    weakReference.views.back().verified_reference_landmarks = 5;
    ok &= Check(weakReference.Validate(&evidence, &report, &error) &&
                    evidence.empty() && report.invalid_views == 1,
                "a view lacking six old-map supports cannot complete verification");
    Fixture conflict;
    auto conflictingView = conflict.views.back();
    conflictingView.camera_from_map.translation().x() += 0.5f;
    conflict.views.push_back(conflictingView);
    ok &= Check(conflict.Validate(&evidence, &report, &error) &&
                    evidence.empty() && report.conflicting_view_identities == 1,
                "different poses claiming one source/frame invalidate that view");
    return ok;
}

bool TestDistinctSourcesAndProductionLifecycleDeduplication() {
    Fixture fixture;
    // Frame numbers are local to each scan. Three independently accepted
    // views from different scans may all have frame_index zero.
    for (std::size_t index = 0; index < fixture.views.size(); ++index) {
        fixture.views[index].source_id = static_cast<uint32_t>(20 + index);
        fixture.views[index].frame_index = 0;
        fixture.observations[index].source_id =
            fixture.views[index].source_id;
        fixture.observations[index].frame_index = 0;
    }
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    std::string error;
    bool ok = Check(fixture.Validate(&evidence, &report, &error) &&
                        evidence.size() == 3 &&
                        report.appended_features_supported == 1,
                    "independent sources retain their same-number frame support");

    // Exercise the production lifecycle API, including repeated copies of
    // every measurement. Source identity must distinguish scans, while a
    // duplicate within one scan must never add success or validation credit.
    const auto distinctEvidence = evidence;
    evidence.insert(evidence.end(), distinctEvidence.begin(),
                    distinctEvidence.end());
    VisualFeatureLifecycleConfig config;
    VisualFeatureLifecycleReport applied;
    ok &= Check(fixture.map.ApplyLifecycleEvidence(
                    evidence, config, &applied, &error),
                "production lifecycle consumes evidence from independent scans");
    ok &= Check(fixture.map.Features()[1].globally_verified &&
                    fixture.map.Features()[1].successful_matches == 3 &&
                    fixture.map.Features()[1].trusted_map_validation_count == 2 &&
                    applied.matched_evidence == 3 && applied.newly_verified == 1,
                "production deduplicates feature/source/frame without merging scans");
    return ok;
}

bool TestPositiveDepthAndInputFailure() {
    Fixture fixture;
    for (auto& view : fixture.views) view.camera_from_map.translation().z() -= 5.0f;
    VisualFeatureLifecycleEvidenceVector evidence;
    PostScanTrustedValidation::Report report;
    std::string error;
    bool ok = Check(fixture.Validate(&evidence, &report, &error) &&
                        evidence.empty() &&
                        report.observations_rejected_geometry == 3,
                    "points behind old-map camera never verify");
    Fixture invalid;
    invalid.associations.pop_back();
    evidence.push_back(VisualFeatureLifecycleEvidence());
    ok &= Check(!invalid.Validate(&evidence, &report, &error) && evidence.empty(),
                "invalid parallel associations fail without stale evidence");
    return ok;
}

bool TestIndependentTrackRefinement() {
    Fixture fixture;
    for (auto& view:fixture.views) view.camera_from_map.translation().x() *= 6.f;
    for (std::size_t i=0;i<fixture.observations.size();++i) {
        const auto point=fixture.views[i].camera_from_map*fixture.map.Features()[1].position;
        fixture.observations[i].pixel=Eigen::Vector2f(fixture.camera.fx*point.x()/point.z()+fixture.camera.cx,
            fixture.camera.fy*point.y()/point.z()+fixture.camera.cy);
        fixture.observations[i].position.x() += .1f;
        fixture.observations[i].geometry_source=VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
        fixture.observations[i].local_position_uncertainty_m=.5f;
        fixture.observations[i].bridge_translation_uncertainty_m=.1f;
    }
    VisualFeatureObservationVector refined;
    std::size_t tracks=0;
    std::string error;
    bool ok=Check(PostScanTrustedValidation::RefineObservations(fixture.observations,fixture.views,
        fixture.camera,&refined,&tracks,&error) && tracks==1 && refined.size()==3 &&
        (refined.front().position-fixture.map.Features()[1].position).norm()<1e-3f &&
        refined.front().position_uncertainty_m>=.1f,
        "independent fixed RGB poses improve a current-run track while retaining pose uncertainty");
    fixture.views.resize(1);
    ok &= Check(PostScanTrustedValidation::RefineObservations(fixture.observations,fixture.views,
        fixture.camera,&refined,&tracks,&error) && tracks==0 &&
        (refined.front().position-fixture.observations.front().position).norm()==0.f,
        "one trusted image cannot manufacture refined geometry");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= TestTrustedOldMapViewsVerifySuffix();
    ok &= TestLocalSelfConsistencyDoesNotValidateGlobalPose();
    ok &= TestTwoIndependentViewsForExpandedMap();
    ok &= TestDuplicateAndNearbyViewsAreNotIndependent();
    ok &= TestIdentityAndOldReferenceSupport();
    ok &= TestDistinctSourcesAndProductionLifecycleDeduplication();
    ok &= TestPositiveDepthAndInputFailure();
    ok &= TestIndependentTrackRefinement();
    return ok ? 0 : 1;
}
