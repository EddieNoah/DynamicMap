#include "PostScanTrustedValidation.h"
#include "GroundTruthMapBuilder.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace ORB_SLAM3 {
namespace {

using ViewIdentity = std::pair<uint32_t, int>;

bool Fail(VisualFeatureLifecycleEvidenceVector* output,
          PostScanTrustedValidation::Report* report,
          std::string* error, const std::string& message) {
    if (output) output->clear();
    if (report) *report = PostScanTrustedValidation::Report();
    if (error) *error = message;
    return false;
}

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
        descriptor.total() == 32;
}

bool CompatibleDescriptor(const VisualFeature& feature,
                          const cv::Mat& descriptor, int maximum_distance) {
    if (!UsableDescriptor(descriptor)) return false;
    const cv::Mat row = descriptor.reshape(1, 1);
    const auto compatible = [&](const cv::Mat& candidate) {
        return UsableDescriptor(candidate) &&
            cv::norm(row, candidate.reshape(1, 1), cv::NORM_HAMMING) <=
                maximum_distance;
    };
    if (compatible(feature.descriptor)) return true;
    for (const cv::Mat& candidate : feature.descriptors) {
        if (compatible(candidate)) return true;
    }
    return false;
}

bool ValidConfig(const PostScanTrustedValidation::Config& config) {
    return config.minimum_independent_views >= 2 &&
        config.minimum_frame_gap >= 1 &&
        config.minimum_reference_landmarks >= 6 &&
        std::isfinite(config.maximum_reprojection_error_px) &&
        config.maximum_reprojection_error_px > 0.0f &&
        std::isfinite(config.minimum_positive_depth_m) &&
        config.minimum_positive_depth_m > 0.0f &&
        std::isfinite(config.maximum_association_position_error_m) &&
        config.maximum_association_position_error_m > 0.0f &&
        config.maximum_descriptor_distance >= 0 &&
        config.maximum_descriptor_distance <= 256 &&
        std::isfinite(config.maximum_timestamp_delta_s) &&
        config.maximum_timestamp_delta_s >= 0.0;
}

}  // namespace

bool PostScanTrustedValidation::RefineObservations(
    const VisualFeatureObservationVector& observations, const TrustedViewVector& trustedViews,
    const VisualCameraModel& camera, VisualFeatureObservationVector* refined,
    std::size_t* refinedTracks, std::string* error) {
    if (!refined) { if (error) *error = "null trusted refinement output"; return false; }
    *refined = observations;
    if (refinedTracks) *refinedTracks = 0;
    std::map<ViewIdentity,const TrustedView*> views;
    std::set<ViewIdentity> conflicts;
    for (const auto& view : trustedViews) {
        if (view.frame_index < 0 || !std::isfinite(view.timestamp) ||
            !view.camera_from_map.matrix().allFinite() || view.verified_reference_landmarks < 6) continue;
        const ViewIdentity key(view.source_id,view.frame_index);
        const auto inserted = views.emplace(key,&view);
        if (!inserted.second && (inserted.first->second->timestamp != view.timestamp ||
            !inserted.first->second->camera_from_map.matrix().isApprox(view.camera_from_map.matrix(),1e-6f)))
            conflicts.insert(key);
    }
    using Track = std::tuple<uint32_t,uint64_t,uint64_t,uint64_t>;
    const auto track = [](const VisualFeatureObservation& o) {
        return Track(o.source_id,o.segment_id,o.bridge_generation,o.track_id);
    };
    VisualFeatureObservationVector anchored;
    std::map<Track,int> lastFrame;
    for (const auto& o : observations) {
        const ViewIdentity key(o.source_id,o.frame_index);
        const auto found = views.find(key);
        if (found == views.end() || conflicts.count(key) || o.track_id == kInvalidVisualTrackId ||
            !o.pixel.allFinite() || std::abs(o.timestamp-found->second->timestamp) > 1e-4) continue;
        const auto previous = lastFrame.find(track(o));
        if (previous != lastFrame.end() && o.frame_index-previous->second < 5) continue;
        auto row = o;
        const auto pose = found->second->camera_from_map.inverse();
        row.camera_center = pose.translation();
        row.map_from_camera_rotation = pose.rotationMatrix();
        row.has_camera_center = row.has_projection_geometry = true;
        anchored.push_back(row);
        lastFrame[track(o)] = o.frame_index;
    }
    GroundTruthMapBuilderConfig config;
    config.minimum_observations = 3;
    config.minimum_parallax_deg = 0.5f;
    config.maximum_reprojection_rmse_px = 2.2f;
    config.maximum_reprojection_error_px = 3.0f;
    GroundTruthPinholeCamera pinhole;
    pinhole.fx=camera.fx; pinhole.fy=camera.fy; pinhole.cx=camera.cx; pinhole.cy=camera.cy;
    VisualFeatureObservationVector reconstructed;
    if (!GroundTruthMapBuilder(config).RefineFeatureObservations(pinhole,anchored,&reconstructed,nullptr,error))
        return false;
    std::map<Track,VisualFeatureObservation> estimates;
    for (const auto& o : reconstructed)
        if (std::isfinite(o.local_position_uncertainty_m) && o.local_position_uncertainty_m >= 0.0f &&
            o.local_position_uncertainty_m <= 0.20f) estimates.emplace(track(o),o);
    std::set<Track> changed;
    for (auto& o : *refined) {
        const auto found = estimates.find(track(o));
        if (found == estimates.end() || (o.position-found->second.position).norm() > 0.20f) continue;
        o.position = found->second.position;
        o.local_position_uncertainty_m = found->second.local_position_uncertainty_m;
        const float translationSigma = std::max(0.0f,o.bridge_translation_uncertainty_m);
        const float rotationSigma = std::max(0.0f,o.bridge_rotation_uncertainty_m);
        o.position_uncertainty_m = std::sqrt(o.local_position_uncertainty_m *
            o.local_position_uncertainty_m + translationSigma*translationSigma + rotationSigma*rotationSigma);
        changed.insert(track(o));
    }
    if (refinedTracks) *refinedTracks = changed.size();
    if (error) error->clear();
    return true;
}

bool PostScanTrustedValidation::Validate(
    const VisualFeatureMap& final_map,
    std::size_t base_feature_boundary,
    const VisualFeatureObservationVector& audited_observations,
    const VisualFeatureObservationAssociationVector& associations,
    const TrustedViewVector& trusted_views,
    const VisualCameraModel& camera,
    const Config& config,
    VisualFeatureLifecycleEvidenceVector* output_evidence,
    Report* report,
    std::string* error) {
    if (!output_evidence) {
        return Fail(nullptr, report, error, "null trusted-validation output");
    }
    output_evidence->clear();
    if (report) *report = Report();
    if (!ValidConfig(config) || base_feature_boundary == 0 ||
        base_feature_boundary > final_map.Size() ||
        associations.size() != audited_observations.size() ||
        !std::isfinite(camera.fx) || camera.fx <= 0.0f ||
        !std::isfinite(camera.fy) || camera.fy <= 0.0f ||
        !std::isfinite(camera.cx) || !std::isfinite(camera.cy) ||
        camera.width <= 0 || camera.height <= 0) {
        return Fail(output_evidence, report, error,
                    "invalid trusted-validation inputs or configuration");
    }

    Report audit;
    audit.input_observations = audited_observations.size();
    audit.input_views = trusted_views.size();
    std::map<ViewIdentity, const TrustedView*> usableViews;
    std::set<ViewIdentity> conflictingViews;
    for (const TrustedView& view : trusted_views) {
        if (view.frame_index < 0 || !std::isfinite(view.timestamp) ||
            view.timestamp < 0.0 ||
            !view.camera_from_map.matrix().allFinite() ||
            view.verified_reference_landmarks <
                config.minimum_reference_landmarks) {
            ++audit.invalid_views;
            continue;
        }
        const ViewIdentity identity(view.source_id, view.frame_index);
        if (conflictingViews.count(identity)) continue;
        const auto found = usableViews.find(identity);
        if (found == usableViews.end()) {
            usableViews.emplace(identity, &view);
            continue;
        }
        // Duplicate copies of one view are not independent evidence.  Two
        // different poses/timestamps claiming the same source/frame are
        // ambiguous, so neither is allowed to validate an appended point.
        if (std::abs(found->second->timestamp - view.timestamp) >
                config.maximum_timestamp_delta_s ||
            (found->second->camera_from_map.matrix() -
             view.camera_from_map.matrix()).cwiseAbs().maxCoeff() > 1.0e-5f) {
            usableViews.erase(found);
            conflictingViews.insert(identity);
            ++audit.conflicting_view_identities;
        }
    }
    audit.trusted_views = usableViews.size();

    using EvidenceByView = std::map<ViewIdentity, VisualFeatureLifecycleEvidence>;
    std::map<std::size_t, EvidenceByView> evidenceByFeature;
    std::set<std::size_t> consideredFeatures;
    const auto inImage = [&](const Eigen::Vector2f& pixel) {
        return pixel.allFinite() && pixel.x() >= 0.0f &&
            pixel.x() < camera.width && pixel.y() >= 0.0f &&
            pixel.y() < camera.height;
    };
    for (std::size_t index = 0; index < audited_observations.size(); ++index) {
        const std::size_t featureIndex = associations[index];
        if (featureIndex == kInvalidVisualFeatureIndex ||
            featureIndex >= final_map.Size()) {
            ++audit.observations_rejected_association;
            continue;
        }
        if (featureIndex < base_feature_boundary) continue;
        const VisualFeature& feature = final_map.Features()[featureIndex];
        if ((!config.revalidate_verified_features && feature.globally_verified) ||
            feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED) {
            continue;
        }
        consideredFeatures.insert(featureIndex);
        const VisualFeatureObservation& observation = audited_observations[index];
        if (feature.trusted_map_validation_count > 0 &&
            observation.source_id == feature.last_trusted_validation_source_id &&
            static_cast<int64_t>(observation.frame_index) -
                feature.last_trusted_validation_frame < config.minimum_frame_gap)
            continue;
        const float associationError =
            (observation.position - feature.position).norm();
        if (!feature.position.allFinite() || !observation.position.allFinite() ||
            !std::isfinite(associationError) || associationError >
                config.maximum_association_position_error_m ||
            !CompatibleDescriptor(feature, observation.descriptor,
                                  config.maximum_descriptor_distance)) {
            ++audit.observations_rejected_association;
            continue;
        }
        const ViewIdentity identity(observation.source_id,
                                    observation.frame_index);
        const auto view = usableViews.find(identity);
        if (view == usableViews.end() ||
            !std::isfinite(observation.timestamp) ||
            observation.timestamp < 0.0 ||
            std::abs(observation.timestamp - view->second->timestamp) >
                config.maximum_timestamp_delta_s) {
            ++audit.observations_rejected_view_identity;
            continue;
        }
        const Eigen::Vector3f cameraPoint =
            view->second->camera_from_map * feature.position;
        if (!cameraPoint.allFinite() || cameraPoint.z() <=
                config.minimum_positive_depth_m || !inImage(observation.pixel)) {
            ++audit.observations_rejected_geometry;
            continue;
        }
        const Eigen::Vector2f projected(
            camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx,
            camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy);
        const float residual = (projected - observation.pixel).norm();
        if (!inImage(projected) || !std::isfinite(residual) ||
            residual > config.maximum_reprojection_error_px) {
            ++audit.observations_rejected_geometry;
            continue;
        }
        VisualFeatureLifecycleEvidence evidence;
        evidence.feature_index = featureIndex;
        evidence.predicted_visible = true;
        evidence.matched = true;
        evidence.timestamp = observation.timestamp;
        evidence.frame_index = observation.frame_index;
        evidence.source_id = observation.source_id;
        evidence.reprojection_error_px = residual;
        evidence.position_error_m = associationError;
        evidence.trusted_map_validation = true;
        auto& rows = evidenceByFeature[featureIndex];
        const auto existing = rows.find(identity);
        if (existing == rows.end()) rows.emplace(identity, evidence);
        else {
            ++audit.duplicate_observations;
            if (evidence.reprojection_error_px <
                existing->second.reprojection_error_px) {
                existing->second = evidence;
            }
        }
    }
    audit.appended_features_considered = consideredFeatures.size();
    for (const auto& feature : evidenceByFeature) {
        std::map<uint32_t, int> lastSelectedFrame;
        std::size_t independent = 0;
        for (const auto& row : feature.second) {
            const auto last = lastSelectedFrame.find(row.first.first);
            if (last == lastSelectedFrame.end() ||
                static_cast<int64_t>(row.first.second) - last->second >=
                    config.minimum_frame_gap) {
                lastSelectedFrame[row.first.first] = row.first.second;
                ++independent;
            } else {
                ++audit.temporally_suppressed_observations;
            }
        }
        if (independent < config.minimum_independent_views) continue;
        ++audit.appended_features_supported;
        // The group passes the independent-view requirement before emitting
        // anything.  All distinct geometrically consistent views are then
        // passed to the existing lifecycle counter, which applies its own
        // temporal separation and persistent validation history.
        for (const auto& row : feature.second) {
            output_evidence->push_back(row.second);
        }
    }
    audit.output_evidence = output_evidence->size();
    if (report) *report = audit;
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
