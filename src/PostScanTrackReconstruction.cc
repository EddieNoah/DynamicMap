#include "PostScanTrackReconstruction.h"
#include "System.h"

#include <Eigen/SVD>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <utility>

namespace ORB_SLAM3 {
namespace {
using Reconstruction = PostScanTrackReconstruction;
using Snapshot = PostScanLocalMapSnapshot;
using Correspondence = PostScanMapAlignmentAdapter::LandmarkCorrespondence;
constexpr uint64_t kUnknown = std::numeric_limits<uint64_t>::max();

bool Fail(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

bool DescriptorUsable(const cv::Mat& descriptor) {
    return descriptor.type() == CV_8U && descriptor.rows == 1 && descriptor.cols == 32;
}

bool PoseUsable(const Sophus::SE3f& pose) {
    const Eigen::Matrix4f matrix = pose.matrix();
    if (!matrix.allFinite()) return false;
    const Eigen::Matrix3f rotation = matrix.block<3,3>(0,0);
    return (rotation.transpose()*rotation-Eigen::Matrix3f::Identity()).norm() < 1.0e-3f &&
        std::abs(rotation.determinant()-1.0f) < 1.0e-3f;
}

bool ConfigUsable(const Reconstruction::Config& config, const VisualCameraModel& camera) {
    return std::isfinite(camera.fx) && camera.fx > 0 &&
        std::isfinite(camera.fy) && camera.fy > 0 &&
        std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
        std::isfinite(config.orb_scale_factor) && config.orb_scale_factor >= 1.0f &&
        std::isfinite(config.timestamp_tolerance) && config.timestamp_tolerance >= 0 &&
        config.minimum_independent_frame_gap >= 1 && config.minimum_holdout_frames >= 2 &&
        config.minimum_holdout_frames <= 32 &&
        !config.refit_all_views_after_holdout &&
        std::isfinite(config.maximum_holdout_normalized_error) &&
        config.maximum_holdout_normalized_error > 0 &&
        std::isfinite(config.maximum_position_sigma_m) && config.maximum_position_sigma_m > 0 &&
        std::isfinite(config.maximum_correspondence_reprojection_error_px) &&
        config.maximum_correspondence_reprojection_error_px > 0 &&
        config.snapshot_config.maximum_features > 0 && config.snapshot_config.geometry.enabled &&
        config.snapshot_config.geometry.minimum_distance_group_samples >= 2 &&
        std::isfinite(config.snapshot_config.geometry.minimum_parallax_deg) &&
        config.snapshot_config.geometry.minimum_parallax_deg > 0 &&
        config.snapshot_config.geometry.minimum_parallax_deg < 180 &&
        std::isfinite(config.snapshot_config.geometry.distance_log_mad_multiplier) &&
        config.snapshot_config.geometry.distance_log_mad_multiplier >= 0 &&
        std::isfinite(config.snapshot_config.geometry.minimum_distance_outlier_ratio) &&
        config.snapshot_config.geometry.minimum_distance_outlier_ratio >= 1 &&
        std::isfinite(config.snapshot_config.maximum_normalized_reprojection_error) &&
        config.snapshot_config.maximum_normalized_reprojection_error > 0 &&
        std::isfinite(config.snapshot_config.minimum_inlier_ratio) &&
        config.snapshot_config.minimum_inlier_ratio > 0 &&
        config.snapshot_config.minimum_inlier_ratio <= 1 &&
        config.snapshot_config.refinement_iterations >= 0 &&
        config.snapshot_config.refinement_iterations <= 100;
}

enum class FrameState { USABLE, INVALID, NONMETRIC, MISSING, AMBIGUOUS,
                        INVALID_FINAL, WRONG_MAP, WRONG_REVISION };
struct MatchedFrame {
    const FinalizedFramePose* pose = nullptr;
    FrameState state = FrameState::INVALID;
};

std::vector<MatchedFrame> MatchPoses(const ExplorationSubmapFrameVector& frames,
    const std::vector<FinalizedFramePose, Eigen::aligned_allocator<FinalizedFramePose>>& poses,
    const Reconstruction::Config& config) {
    std::vector<std::pair<double,std::size_t>> ordered;
    for (std::size_t index = 0; index < poses.size(); ++index)
        if (std::isfinite(poses[index].timestamp)) ordered.emplace_back(poses[index].timestamp,index);
    std::sort(ordered.begin(),ordered.end());
    std::vector<MatchedFrame> matches(frames.size());
    std::map<std::size_t,std::vector<std::size_t>> consumers;
    for (std::size_t slot = 0; slot < frames.size(); ++slot) {
        const auto& frame = frames[slot];
        auto& match = matches[slot];
        if (frame.frame_index < 0 || !std::isfinite(frame.timestamp) || frame.timestamp < 0 ||
            !frame.pose_valid) continue;
        if (config.require_metric_frames && !frame.metric_ready) {
            match.state = FrameState::NONMETRIC;
            continue;
        }
        const auto first = std::lower_bound(ordered.begin(),ordered.end(),
            std::make_pair(frame.timestamp-config.timestamp_tolerance,std::size_t{0}));
        auto last = first;
        while (last != ordered.end() && last->first <= frame.timestamp+config.timestamp_tolerance) ++last;
        if (first == last) { match.state = FrameState::MISSING; continue; }
        if (std::distance(first,last) != 1) { match.state = FrameState::AMBIGUOUS; continue; }
        const std::size_t poseIndex = first->second;
        const auto& pose = poses[poseIndex];
        match.pose = &pose;
        consumers[poseIndex].push_back(slot);
        if (pose.map_id != frame.map_id || (config.map_id != kUnknown && frame.map_id != config.map_id))
            match.state = FrameState::WRONG_MAP;
        else if (frame.coordinate_revision == kUnknown ||
                 pose.coordinate_revision == kUnknown ||
                 (config.final_coordinate_revision != kUnknown &&
                  pose.coordinate_revision != config.final_coordinate_revision))
            match.state = FrameState::WRONG_REVISION;
        else if (!pose.pose_valid || pose.lost || !PoseUsable(pose.camera_from_world))
            match.state = FrameState::INVALID_FINAL;
        else match.state = FrameState::USABLE;
    }
    // One backend pose cannot independently support two archived frames.
    for (const auto& entry : consumers)
        if (entry.second.size() > 1)
            for (const std::size_t slot : entry.second) matches[slot].state = FrameState::AMBIGUOUS;
    return matches;
}

void CountFrame(FrameState state, Reconstruction::Report* report) {
    ++report->input_frames;
    switch (state) {
    case FrameState::USABLE: ++report->usable_frames; break;
    case FrameState::INVALID: ++report->invalid_frames; break;
    case FrameState::NONMETRIC: ++report->nonmetric_frames; break;
    case FrameState::MISSING: ++report->missing_final_poses; break;
    case FrameState::AMBIGUOUS: ++report->ambiguous_final_poses; break;
    case FrameState::INVALID_FINAL: ++report->invalid_final_poses; break;
    case FrameState::WRONG_MAP: ++report->wrong_map_poses; break;
    case FrameState::WRONG_REVISION: ++report->wrong_revision_poses; break;
    }
}

bool Contiguous(const ExplorationSubmapFrame& before, const ExplorationSubmapFrame& after,
                const MatchedFrame& beforeMatch, const MatchedFrame& afterMatch) {
    // Pixels are rebuilt using these independently resolved final poses.
    // Ordinary BA capture revisions therefore do not delimit geometry, but
    // actual map/gauge changes, recovery, lost frames and archive gaps do.
    return beforeMatch.state == FrameState::USABLE && afterMatch.state == FrameState::USABLE &&
        !after.pose_jump_reset && before.map_id == after.map_id &&
        before.visual_recovery_epoch == after.visual_recovery_epoch &&
        static_cast<int64_t>(after.frame_index) == static_cast<int64_t>(before.frame_index)+1 &&
        after.timestamp > before.timestamp &&
        beforeMatch.pose->coordinate_revision == afterMatch.pose->coordinate_revision;
}

bool Triangulate(const Snapshot::ObservationVector& observations, Eigen::Vector3f* position) {
    if (!position || observations.size() < 2) return false;
    Eigen::MatrixXd equations(2*observations.size(),4);
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const auto& observation = observations[index];
        const Eigen::Matrix<double,3,4> pose = observation.camera_from_local.block<3,4>(0,0).cast<double>();
        const double weight = std::sqrt(observation.inverse_sigma2);
        const double x = (observation.pixel.x()-observation.cx)/observation.fx;
        const double y = (observation.pixel.y()-observation.cy)/observation.fy;
        equations.row(2*index) = weight*observation.fx*(pose.row(0)-x*pose.row(2));
        equations.row(2*index+1) = weight*observation.fy*(pose.row(1)-y*pose.row(2));
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(equations,Eigen::ComputeFullV);
    const Eigen::Vector4d homogeneous = svd.matrixV().col(3);
    if (!homogeneous.allFinite() || std::abs(homogeneous.w()) < 1.0e-10) return false;
    const Eigen::Vector3d point = homogeneous.head<3>()/homogeneous.w();
    *position = point.cast<float>();
    return point.allFinite() && position->allFinite();
}

float ReprojectionError(const Snapshot::Observation& observation, const Eigen::Vector3f& point) {
    const Eigen::Vector3f camera = observation.camera_from_local.block<3,3>(0,0)*point+
        observation.camera_from_local.block<3,1>(0,3);
    if (!camera.allFinite() || camera.z() <= 1.0e-6f) return std::numeric_limits<float>::infinity();
    const Eigen::Vector2f projected(observation.fx*camera.x()/camera.z()+observation.cx,
        observation.fy*camera.y()/camera.z()+observation.cy);
    return (projected-observation.pixel).norm();
}

Snapshot::Observation MakeObservation(const ExplorationSubmapFrame& frame,
    const ExplorationSubmapFeature& feature, int featureIndex, const FinalizedFramePose& pose,
    const VisualCameraModel& camera, const Reconstruction::Config& config) {
    Snapshot::Observation observation;
    observation.keyframe_id = static_cast<uint64_t>(frame.frame_index);
    observation.frame_id = static_cast<uint64_t>(frame.frame_index);
    observation.timestamp = frame.timestamp;
    observation.feature_index = featureIndex;
    observation.camera_from_local = pose.camera_from_world.matrix();
    observation.pixel = feature.pixel;
    observation.fx = camera.fx; observation.fy = camera.fy;
    observation.cx = camera.cx; observation.cy = camera.cy;
    observation.inverse_sigma2 = std::pow(config.orb_scale_factor,-2.0f*feature.octave);
    observation.descriptor = feature.descriptor.clone();
    return observation;
}

struct Track {
    Snapshot::Landmark fitting;
    Snapshot::ObservationVector holdout;
    std::size_t audit_index = 0;
};
using TrackMap = std::map<uint64_t,Track>;

std::map<uint64_t,std::size_t> FeatureIndices(const VisualFeatureMap& map) {
    std::map<uint64_t,std::size_t> indices;
    const auto& ids = map.TransientMapPointIds();
    for (std::size_t index = 0; index < ids.size(); ++index) indices.emplace(ids[index],index);
    return indices;
}

bool SigmaUsable(const VisualFeature& feature, const Reconstruction::Config& config) {
    return std::isfinite(feature.triangulation_position_sigma_m) &&
        feature.triangulation_position_sigma_m > 0 &&
        feature.triangulation_position_sigma_m <= config.maximum_position_sigma_m;
}

float Percentile(std::vector<float> values, double quantile) {
    if (values.empty()) return -1.0f;
    std::sort(values.begin(),values.end());
    const double index = quantile*(values.size()-1);
    const std::size_t lower = static_cast<std::size_t>(index);
    const std::size_t upper = std::min(lower+1,values.size()-1);
    return values[lower]+static_cast<float>(index-lower)*(values[upper]-values[lower]);
}

Eigen::Vector3d CameraCenter(const Snapshot::Observation& observation) {
    return -observation.camera_from_local.block<3,3>(0,0).cast<double>().transpose()*
        observation.camera_from_local.block<3,1>(0,3).cast<double>();
}

Eigen::Vector3d WorldRay(const Snapshot::Observation& observation) {
    const Eigen::Vector3d cameraRay((observation.pixel.x()-observation.cx)/observation.fx,
        (observation.pixel.y()-observation.cy)/observation.fy,1.0);
    return (observation.camera_from_local.block<3,3>(0,0).cast<double>().transpose()*cameraRay).normalized();
}

struct SelectionCell {
    double score = -std::numeric_limits<double>::infinity();
    std::size_t count = 0;
    std::size_t previous_row = 0;
    std::size_t previous_state = 0;
    bool selected = false;
};

// A single interval-DP maximizes training-only geometric information subject
// to the temporal gap and minimum fitting count. No residual or held-out
// camera/pixel can select a second hypothesis or change this observation set.
std::vector<std::size_t> SelectTraining(const Snapshot::ObservationVector& candidates,
    std::size_t minimumCount, int gap, std::vector<double>* weights) {
    const std::size_t count = candidates.size();
    weights->assign(count,0.0);
    std::vector<Eigen::Vector3d,Eigen::aligned_allocator<Eigen::Vector3d>> centers, rays;
    for (const auto& observation : candidates) {
        centers.push_back(CameraCenter(observation));
        rays.push_back(WorldRay(observation));
    }
    std::vector<double> baseline2(count,0.0), sine2(count,0.0);
    double maximumBaseline2 = 0.0, maximumSine2 = 0.0;
    for (std::size_t first = 0; first < count; ++first)
        for (std::size_t second = first+1; second < count; ++second) {
            if (candidates[second].keyframe_id-candidates[first].keyframe_id < static_cast<uint64_t>(gap))
                continue;
            const double baseline = (centers[first]-centers[second]).squaredNorm();
            const double cosine = std::max(-1.0,std::min(1.0,rays[first].dot(rays[second])));
            const double sine = std::max(0.0,1.0-cosine*cosine);
            baseline2[first] = std::max(baseline2[first],baseline);
            baseline2[second] = std::max(baseline2[second],baseline);
            sine2[first] = std::max(sine2[first],sine);
            sine2[second] = std::max(sine2[second],sine);
            maximumBaseline2 = std::max(maximumBaseline2,baseline);
            maximumSine2 = std::max(maximumSine2,sine);
        }
    for (std::size_t index = 0; index < count; ++index)
        (*weights)[index] = candidates[index].inverse_sigma2*(0.05+
            (maximumBaseline2 > 1.0e-12 ? baseline2[index]/maximumBaseline2 : 0.0)+
            (maximumSine2 > 1.0e-12 ? sine2[index]/maximumSine2 : 0.0));
    if (count < minimumCount) return {};
    const std::size_t states = minimumCount+1;
    std::vector<std::vector<SelectionCell>> dynamic(count+1,std::vector<SelectionCell>(states));
    dynamic[0][0].score = 0.0;
    std::size_t compatible = 0;
    for (std::size_t row = 1; row <= count; ++row) {
        for (std::size_t state = 0; state < states; ++state) {
            dynamic[row][state] = dynamic[row-1][state];
            dynamic[row][state].previous_row = row-1;
            dynamic[row][state].previous_state = state;
            dynamic[row][state].selected = false;
        }
        while (compatible < row-1 && candidates[compatible].keyframe_id+
               static_cast<uint64_t>(gap) <= candidates[row-1].keyframe_id) ++compatible;
        for (std::size_t state = 0; state < states; ++state) {
            const auto& previous = dynamic[compatible][state];
            if (!std::isfinite(previous.score)) continue;
            const std::size_t next = std::min(minimumCount,state+1);
            const double score = previous.score+(*weights)[row-1];
            auto& cell = dynamic[row][next];
            if (score > cell.score+1.0e-12 ||
                (std::abs(score-cell.score) <= 1.0e-12 && previous.count+1 > cell.count)) {
                cell.score = score;
                cell.count = previous.count+1;
                cell.previous_row = compatible;
                cell.previous_state = state;
                cell.selected = true;
            }
        }
    }
    if (!std::isfinite(dynamic[count][minimumCount].score)) return {};
    std::vector<std::size_t> selected;
    std::size_t row = count, state = minimumCount;
    while (row > 0) {
        const auto cell = dynamic[row][state];
        if (cell.selected) selected.push_back(row-1);
        row = cell.previous_row;
        state = cell.previous_state;
    }
    std::reverse(selected.begin(),selected.end());
    return selected;
}

bool FreezeAndSelect(const std::map<int,Snapshot::Observation>& frames,
    std::size_t minimumFittingFrames, const Reconstruction::Config& config,
    Track* track, Reconstruction::TrackAudit* audit) {
    Snapshot::ObservationVector temporal;
    int64_t previous = -static_cast<int64_t>(config.minimum_independent_frame_gap);
    for (const auto& entry : frames)
        if (static_cast<int64_t>(entry.first)-previous >= config.minimum_independent_frame_gap) {
            temporal.push_back(entry.second);
            previous = entry.first;
        }
    audit->temporal_capacity_frames = temporal.size();
    if (minimumFittingFrames > temporal.size() ||
        config.minimum_holdout_frames > temporal.size()-minimumFittingFrames) return false;
    std::set<uint64_t> heldIds;
    for (std::size_t hold = 0; hold < config.minimum_holdout_frames; ++hold) {
        // Freeze validation across the complete observation interval. Middle
        // quantiles can both land in an early cluster while a single late
        // re-association supplies the fitting point's depth without validation.
        // First/latest views (and evenly spaced extras) are selected by image
        // identity only; their pixels and poses never enter training scores.
        const auto& observation = temporal[hold*(temporal.size()-1)/(config.minimum_holdout_frames-1)];
        heldIds.insert(observation.keyframe_id);
        track->holdout.push_back(observation);
        audit->holdout_frame_ids.push_back(static_cast<int>(observation.keyframe_id));
    }
    Snapshot::ObservationVector candidates;
    for (const auto& entry : frames) {
        const uint64_t id = entry.second.keyframe_id;
        bool separated = true;
        for (const uint64_t held : heldIds)
            if (std::abs(static_cast<int64_t>(id)-static_cast<int64_t>(held)) <
                config.minimum_independent_frame_gap) separated = false;
        if (separated) candidates.push_back(entry.second);
    }
    audit->training_candidate_frames = candidates.size();
    std::vector<double> weights;
    auto selected = SelectTraining(candidates,minimumFittingFrames,
        config.minimum_independent_frame_gap,&weights);
    if (!config.geometry_aware_selection) {
        selected.clear();
        for (const auto& observation : temporal) {
            if (heldIds.count(observation.keyframe_id)) continue;
            const auto found = std::lower_bound(candidates.begin(),candidates.end(),observation.keyframe_id,
                [](const Snapshot::Observation& candidate,uint64_t id) { return candidate.keyframe_id < id; });
            selected.push_back(static_cast<std::size_t>(std::distance(candidates.begin(),found)));
        }
    }
    for (const std::size_t index : selected) {
        track->fitting.observations.push_back(candidates[index]);
        audit->fit_frame_ids.push_back(static_cast<int>(candidates[index].keyframe_id));
        audit->fit_selection_score += weights[index];
    }
    audit->fitting_frames = track->fitting.observations.size();
    audit->holdout_frames = track->holdout.size();
    audit->independent_frames = audit->fitting_frames+audit->holdout_frames;
    for (std::size_t first = 0; first < track->fitting.observations.size(); ++first)
        for (std::size_t second = first+1; second < track->fitting.observations.size(); ++second) {
            const auto& a = track->fitting.observations[first];
            const auto& b = track->fitting.observations[second];
            audit->fit_maximum_baseline_m = std::max(audit->fit_maximum_baseline_m,
                static_cast<float>((CameraCenter(a)-CameraCenter(b)).norm()));
            const double cosine = std::max(-1.0,std::min(1.0,WorldRay(a).dot(WorldRay(b))));
            audit->fit_maximum_ray_angle_deg = std::max(audit->fit_maximum_ray_angle_deg,
                static_cast<float>(std::acos(cosine)*180.0/3.14159265358979323846));
        }
    return audit->fitting_frames >= minimumFittingFrames;
}

void ReconstructSegment(const ExplorationSubmapFrameVector& frames,
    const std::vector<MatchedFrame>& matches, const std::set<uint64_t>& liveIds,
    const VisualCameraModel& camera, const Reconstruction::Config& config,
    Reconstruction::Segment* segment) {
    auto& report = segment->report;
    segment->reconstruction_holdout_frame_gap = config.minimum_independent_frame_gap;
    if (report.usable_frames == 0) {
        report.rejection_reason = "segment has no valid metric finalized camera poses";
        return;
    }
    std::map<uint64_t,std::map<int,Snapshot::Observation>> trackFrames;
    std::set<std::pair<uint64_t,int>> duplicateRows;
    for (std::size_t slot = segment->first_frame_slot; slot <= segment->last_frame_slot; ++slot) {
        const auto& frame = frames[slot];
        if (matches[slot].state != FrameState::USABLE) continue;
        std::map<uint64_t, std::size_t> occurrences;
        for (const auto& feature : frame.features) ++occurrences[feature.track_id];
        for (const auto& occurrence : occurrences)
            if (occurrence.first != kInvalidVisualTrackId && occurrence.second > 1)
                report.duplicate_track_frame_features += occurrence.second - 1;
        for (std::size_t index = 0; index < frame.features.size(); ++index) {
            const auto& feature = frame.features[index];
            if (feature.track_id == kInvalidVisualTrackId) continue;
            if (occurrences[feature.track_id] != 1) continue;
            if (!feature.pixel.allFinite() || feature.pixel.x() < 0 || feature.pixel.y() < 0 ||
                feature.pixel.x() >= camera.width || feature.pixel.y() >= camera.height ||
                feature.octave < 0 || feature.octave > 30 ||
                !DescriptorUsable(feature.descriptor)) { ++report.invalid_features; continue; }
            auto observation = MakeObservation(frame,feature,static_cast<int>(index),
                *matches[slot].pose,camera,config);
            if (!std::isfinite(observation.inverse_sigma2) || observation.inverse_sigma2 <= 0) {
                ++report.invalid_features;
                continue;
            }
            auto& perFrame = trackFrames[feature.track_id];
            if (duplicateRows.count({feature.track_id,frame.frame_index})) {
                ++report.duplicate_track_frame_features;
                continue;
            }
            const auto inserted = perFrame.emplace(frame.frame_index,observation);
            if (!inserted.second) {
                ++report.duplicate_track_frame_features;
                perFrame.erase(inserted.first);
                duplicateRows.insert({feature.track_id,frame.frame_index});
            }
        }
    }
    const std::size_t minimumFittingFrames = std::max<std::size_t>(3,
        config.snapshot_config.geometry.minimum_keyframe_observations);
    Snapshot::Config snapshotConfig = config.snapshot_config;
    snapshotConfig.geometry.minimum_keyframe_observations = minimumFittingFrames;
    snapshotConfig.refine_points = true;
    snapshotConfig.refine_only_inconsistent_points = false;
    TrackMap tracks;
    Snapshot::LandmarkVector fitting;
    for (const auto& entry : trackFrames) {
        Reconstruction::TrackAudit audit;
        audit.track_id = entry.first;
        audit.geometry_aware_selection = config.geometry_aware_selection;
        audit.input_frames = entry.second.size();
        audit.missing_live_landmark = liveIds.count(entry.first) == 0;
        if (audit.missing_live_landmark) ++report.missing_live_landmarks;
        Track track;
        track.fitting.id = entry.first;
        track.audit_index = report.tracks.size();
        const bool selected = FreezeAndSelect(entry.second,minimumFittingFrames,config,&track,&audit);
        // Freeze image-only support before any geometry or holdout residual
        // gate. Short tracks can support prior PnP without producing local XYZ.
        for (const auto& frame : entry.second) {
            bool heldNeighborhood = false;
            for (const int held : audit.holdout_frame_ids)
                if (std::abs(static_cast<int64_t>(frame.first) - held) <
                    config.minimum_independent_frame_gap) heldNeighborhood = true;
            if (heldNeighborhood) continue;
            Reconstruction::Segment::ImageSupportObservation image;
            image.track_id = entry.first;
            image.frame_index = frame.first;
            image.query_feature_index = frame.second.feature_index;
            segment->image_support_observations.push_back(image);
        }
        if (!selected) {
            audit.rejection_reason = "insufficient independent fitting and held-out frames";
            ++report.rejected_insufficient_frames;
            report.tracks.push_back(std::move(audit));
            continue;
        }
        track.fitting.descriptor = track.fitting.observations.front().descriptor.clone();
        if (!Triangulate(track.fitting.observations,&track.fitting.position)) {
            audit.rejection_reason = "pixel-only triangulation seed failed";
            ++report.rejected_triangulation;
            report.tracks.push_back(std::move(audit));
            continue;
        }
        fitting.push_back(track.fitting);
        tracks.emplace(entry.first,std::move(track));
        report.tracks.push_back(std::move(audit));
    }
    report.input_tracks = report.tracks.size();
    if (fitting.empty()) {
        report.rejection_reason = "no tracks have sufficient independent pixel evidence";
        return;
    }
    VisualFeatureMap fitted;
    std::string buildError;
    Snapshot::Report fittingReport;
    Snapshot::Build(fitting,snapshotConfig,&fitted,&fittingReport,&buildError);
    segment->snapshot_report = fittingReport;
    const auto fittedIndices = FeatureIndices(fitted);
    std::set<uint64_t> qualified;
    for (auto& entry : tracks) {
        auto& audit = report.tracks[entry.second.audit_index];
        const auto index = fittedIndices.find(entry.first);
        if (index == fittedIndices.end()) {
            audit.rejection_reason = "fitting reprojection, parallax or depth audit rejected track";
            ++report.rejected_fitting_geometry;
            continue;
        }
        const auto& feature = fitted.Features()[index->second];
        audit.position_sigma_m = feature.triangulation_position_sigma_m;
        std::vector<float> heldErrors;
        bool heldPass = true;
        for (const auto& observation : entry.second.holdout) {
            const float normalized = ReprojectionError(observation,feature.position)*
                std::sqrt(observation.inverse_sigma2);
            heldErrors.push_back(normalized);
            if (!std::isfinite(normalized) || normalized > config.maximum_holdout_normalized_error)
                heldPass = false;
        }
        std::sort(heldErrors.begin(),heldErrors.end());
        audit.holdout_normalized_error_max = heldErrors.back();
        const std::size_t middle = heldErrors.size()/2;
        audit.holdout_normalized_error_p50 = heldErrors.size()%2 ? heldErrors[middle] :
            0.5f*(heldErrors[middle-1]+heldErrors[middle]);
        if (!heldPass) {
            audit.rejection_reason = "held-out pixel reprojection rejected track";
            ++report.rejected_holdout;
            continue;
        }
        if (!SigmaUsable(feature,config)) {
            audit.rejection_reason = "conditional fitting position sigma exceeds limit";
            ++report.rejected_position_sigma;
            continue;
        }
        qualified.insert(entry.first);
    }
    VisualFeatureVector outputFeatures;
    std::vector<uint64_t> outputIds;
    std::vector<float> outputSigmas, outputResiduals;
    for (const uint64_t id : qualified) {
        auto& audit = report.tracks[tracks[id].audit_index];
        const auto& feature = fitted.Features()[fittedIndices.at(id)];
        audit.accepted = true;
        outputFeatures.push_back(feature);
        outputIds.push_back(id);
        outputSigmas.push_back(feature.triangulation_position_sigma_m);
        auto trainingLandmark = tracks[id].fitting;
        trainingLandmark.position = feature.position;
        trainingLandmark.observations.clear();
        for (const auto& observation : tracks[id].fitting.observations) {
            const float normalized = ReprojectionError(observation,feature.position)*
                std::sqrt(observation.inverse_sigma2);
            if (std::isfinite(normalized) &&
                normalized <= snapshotConfig.maximum_normalized_reprojection_error) {
                outputResiduals.push_back(normalized);
                trainingLandmark.observations.push_back(observation);
            }
        }
        segment->training_landmarks.push_back(std::move(trainingLandmark));
    }
    segment->snapshot_report.output_landmarks = outputFeatures.size();
    segment->snapshot_report.output_normalized_reprojection_p50 = Percentile(outputResiduals,0.50);
    segment->snapshot_report.output_normalized_reprojection_p95 = Percentile(outputResiduals,0.95);
    segment->snapshot_report.output_position_sigma_p50_m = Percentile(outputSigmas,0.50);
    segment->snapshot_report.output_position_sigma_p95_m = Percentile(outputSigmas,0.95);
    if (outputFeatures.empty()) {
        report.rejection_reason = "no tracks passed fitting, held-out pixels and uncertainty gates";
        return;
    }
    if (!segment->snapshot.SetFeatures(std::move(outputFeatures),std::move(outputIds),&buildError)) {
        report.rejection_reason = buildError;
        return;
    }
    report.output_tracks = segment->snapshot.Size();
}

void ResolveCorrespondences(const ExplorationSubmapFrameVector& frames,
    const std::vector<MatchedFrame>& matches, const std::vector<Correspondence>& rows,
    const VisualCameraModel& camera, const Reconstruction::Config& config,
    Reconstruction::Segment* segment) {
    const auto sourceIndices = FeatureIndices(segment->snapshot);
    std::map<int,std::size_t> frameSlots;
    for (std::size_t slot = segment->first_frame_slot; slot <= segment->last_frame_slot; ++slot)
        frameSlots.emplace(frames[slot].frame_index,slot);
    auto& report = segment->report;
    for (const auto& row : rows) {
        const auto slotEntry = frameSlots.find(row.frame_index);
        if (slotEntry == frameSlots.end()) continue;
        ++report.input_correspondences;
        const std::size_t slot = slotEntry->second;
        const auto& frame = frames[slot];
        const uint64_t captureRevision = row.capture_coordinate_revision == kUnknown ?
            row.coordinate_revision : row.capture_coordinate_revision;
        if ((row.map_id != kUnknown && row.map_id != segment->map_id) ||
            (captureRevision != kUnknown && captureRevision != frame.coordinate_revision) ||
            (row.recovery_epoch != kUnknown && row.recovery_epoch != segment->recovery_epoch) ||
            (row.segment_id != kUnknown && row.segment_id != segment->segment_id)) {
            ++report.mixed_provenance_correspondences;
            continue;
        }
        const auto source = sourceIndices.find(row.local_track_id);
        if (source == sourceIndices.end() || matches[slot].state != FrameState::USABLE ||
            row.prior_feature_index == kInvalidVisualFeatureIndex) {
            ++report.missing_source_correspondences;
            continue;
        }
        const bool hasPixel = std::isfinite(row.pixel_x) && std::isfinite(row.pixel_y) &&
            row.pixel_x >= 0 && row.pixel_y >= 0;
        const auto identityMatches = [&](std::size_t index) {
            const auto& feature = frame.features[index];
            return feature.track_id == row.local_track_id &&
                (row.octave < 0 || row.octave == feature.octave) &&
                (!hasPixel || (feature.pixel-Eigen::Vector2f(row.pixel_x,row.pixel_y)).norm() <= 1.0e-3f);
        };
        int featureIndex = -1;
        if (row.query_feature_index >= 0) {
            if (static_cast<std::size_t>(row.query_feature_index) < frame.features.size() &&
                identityMatches(static_cast<std::size_t>(row.query_feature_index))) featureIndex = row.query_feature_index;
        } else {
            for (std::size_t index = 0; index < frame.features.size(); ++index) {
                if (!identityMatches(index)) continue;
                if (featureIndex >= 0) { featureIndex = -1; break; }
                featureIndex = static_cast<int>(index);
            }
        }
        if (featureIndex < 0) { ++report.ambiguous_feature_identities; continue; }
        const auto& feature = frame.features[featureIndex];
        if (!feature.pixel.allFinite() || feature.octave < 0 || feature.octave > 30 ||
            !DescriptorUsable(feature.descriptor)) { ++report.ambiguous_feature_identities; continue; }
        const auto observation = MakeObservation(frame,feature,featureIndex,*matches[slot].pose,camera,config);
        const float residual = ReprojectionError(observation,segment->snapshot.Features()[source->second].position);
        if (!std::isfinite(residual) || residual > config.maximum_correspondence_reprojection_error_px ||
            residual*std::sqrt(observation.inverse_sigma2) >
                config.snapshot_config.maximum_normalized_reprojection_error) {
            ++report.rejected_local_reprojection;
            continue;
        }
        Correspondence resolved = row;
        resolved.map_id = segment->map_id;
        resolved.capture_coordinate_revision = frame.coordinate_revision;
        resolved.coordinate_revision = segment->final_coordinate_revision;
        resolved.recovery_epoch = segment->recovery_epoch;
        resolved.segment_id = segment->segment_id;
        resolved.query_feature_index = featureIndex;
        resolved.pixel_x = feature.pixel.x(); resolved.pixel_y = feature.pixel.y();
        resolved.octave = feature.octave;
        resolved.inverse_sigma2 = observation.inverse_sigma2;
        resolved.local_reprojection_error_px = residual;
        segment->correspondences.push_back(std::move(resolved));
    }
    report.output_correspondences = segment->correspondences.size();
}

template<typename Writer>
bool WriteAtomic(const std::string& path, const Writer& write, std::string* error) {
    if (path.empty()) return Fail(error,"track reconstruction output path is empty");
    static std::atomic<unsigned long long> serial{0};
    const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::string temporary = path+".tmp."+std::to_string(now)+"."+std::to_string(++serial);
    std::ofstream stream(temporary,std::ios::out | std::ios::trunc);
    const auto abort = [&](const std::string& reason) {
        stream.close();
        std::remove(temporary.c_str());
        return Fail(error,reason+": "+path);
    };
    if (!stream.is_open()) return abort("cannot open track reconstruction output");
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    write(stream);
    stream.flush();
    if (!stream.good()) return abort("cannot flush track reconstruction output");
    stream.close();
    if (!stream.good()) return abort("cannot close track reconstruction output");
    if (std::rename(temporary.c_str(),path.c_str()) != 0)
        return abort("cannot atomically commit track reconstruction output");
    if (error) error->clear();
    return true;
}

std::string CsvString(const std::string& value) {
    std::string escaped = "\"";
    for (const char character : value) {
        if (character == '"') escaped += '"';
        escaped += character;
    }
    return escaped+'"';
}

std::string FrameIds(const std::vector<int>& frames) {
    std::string joined;
    for (const int id : frames) {
        if (!joined.empty()) joined += ';';
        joined += std::to_string(id);
    }
    return CsvString(joined);
}

std::string CaptureRevisions(const Reconstruction::Segment& segment) {
    std::string joined;
    for (const auto& frame : segment.frame_capture_coordinate_revisions) {
        if (!joined.empty()) joined += ';';
        joined += std::to_string(frame.first)+":"+std::to_string(frame.second);
    }
    return CsvString(joined);
}
} // namespace

bool PostScanTrackReconstruction::Segment::MatchesCaptureRevision(
    int frameIndex, uint64_t revision) const {
    if (frameIndex < 0 || revision == kUnknown) return false;
    if (!frame_capture_coordinate_revisions.empty()) {
        const auto expected = frame_capture_coordinate_revisions.find(frameIndex);
        return expected != frame_capture_coordinate_revisions.end() &&
            expected->second == revision;
    }
    if (!frame_indices.empty() &&
        std::find(frame_indices.begin(), frame_indices.end(), frameIndex) == frame_indices.end())
        return false;
    return capture_coordinate_revision != kUnknown &&
        capture_coordinate_revision == revision;
}

bool PostScanTrackReconstruction::Build(
    const ExplorationSubmapFrameVector& frames,
    const std::vector<FinalizedFramePose, Eigen::aligned_allocator<FinalizedFramePose>>& finalized_poses,
    const Snapshot::LandmarkVector& live_landmarks, const std::vector<Correspondence>& correspondences,
    const VisualCameraModel& camera, const Config& config, SegmentVector* output,
    std::string* error) {
    if (!output || !ConfigUsable(config,camera)) return Fail(error,"invalid track reconstruction configuration");
    const auto matches = MatchPoses(frames,finalized_poses,config);
    std::set<uint64_t> liveIds;
    for (const auto& landmark : live_landmarks)
        if (landmark.id != kInvalidVisualTrackId) liveIds.insert(landmark.id);
    SegmentVector segments;
    for (std::size_t slot = 0; slot < frames.size(); ++slot) {
        if (config.map_id != kUnknown && frames[slot].map_id != config.map_id) continue;
        if (slot == 0 || !Contiguous(frames[slot-1],frames[slot],matches[slot-1],matches[slot])) {
            Segment segment;
            segment.segment_id = segments.size();
            segment.map_id = frames[slot].map_id;
            segment.capture_coordinate_revision = frames[slot].coordinate_revision;
            segment.recovery_epoch = frames[slot].visual_recovery_epoch;
            segment.first_frame_slot = slot;
            segment.first_frame_index = frames[slot].frame_index;
            if (matches[slot].state == FrameState::USABLE)
                segment.final_coordinate_revision = matches[slot].pose->coordinate_revision;
            segments.push_back(std::move(segment));
        }
        auto& segment = segments.back();
        segment.last_frame_slot = slot;
        segment.last_frame_index = frames[slot].frame_index;
        segment.frame_indices.push_back(frames[slot].frame_index);
        segment.frame_capture_coordinate_revisions.emplace(
            frames[slot].frame_index, frames[slot].coordinate_revision);
        CountFrame(matches[slot].state,&segment.report);
    }
    for (auto& segment : segments) {
        ReconstructSegment(frames,matches,liveIds,camera,config,&segment);
        ResolveCorrespondences(frames,matches,correspondences,camera,config,&segment);
    }
    *output = std::move(segments);
    if (error) error->clear();
    return true;
}

bool PostScanTrackReconstruction::SaveCorrespondencesAtomic(
    const std::vector<Correspondence>& rows, const std::string& path, std::string* error) {
    return WriteAtomic(path,[&](std::ostream& stream) {
        stream << "local_track_id,prior_feature_index,frame_index,coordinate_revision,recovery_epoch,"
                  "map_id,capture_coordinate_revision,segment_id,query_feature_index,pixel_x,pixel_y,"
                  "octave,inverse_sigma2,pnp_reprojection_error_px,local_reprojection_error_px,"
                  "descriptor_distance,pnp_inlier_ratio,pnp_spatial_coverage\n";
        for (const auto& row : rows)
            stream << row.local_track_id << ',' << row.prior_feature_index << ',' << row.frame_index << ','
                   << row.coordinate_revision << ',' << row.recovery_epoch << ',' << row.map_id << ','
                   << row.capture_coordinate_revision << ',' << row.segment_id << ',' << row.query_feature_index << ','
                   << row.pixel_x << ',' << row.pixel_y << ',' << row.octave << ',' << row.inverse_sigma2 << ','
                   << row.pnp_reprojection_error_px << ',' << row.local_reprojection_error_px << ','
                   << row.descriptor_distance << ',' << row.pnp_inlier_ratio << ',' << row.pnp_spatial_coverage << '\n';
    },error);
}

bool PostScanTrackReconstruction::SaveReportAtomic(
    const SegmentVector& segments, const std::string& path, std::string* error) {
    return WriteAtomic(path,[&](std::ostream& stream) {
        stream << "record_type,segment_id,map_id,capture_coordinate_revision,final_coordinate_revision,recovery_epoch,"
                  "first_frame_slot,last_frame_slot,first_frame_index,last_frame_index,input_frames,usable_frames,"
                  "invalid_frames,nonmetric_frames,missing_final_poses,ambiguous_final_poses,invalid_final_poses,"
                  "wrong_map_poses,wrong_revision_poses,invalid_features,duplicate_track_frame_features,input_tracks,"
                  "missing_live_landmarks,rejected_insufficient_frames,rejected_triangulation,rejected_fitting_geometry,"
                  "rejected_holdout,rejected_position_sigma,output_tracks,input_correspondences,missing_source_correspondences,"
                  "mixed_provenance_correspondences,ambiguous_feature_identities,rejected_local_reprojection,output_correspondences,"
                  "track_id,track_input_frames,independent_frames,fitting_frames,holdout_frames,missing_live_landmark,accepted,"
                  "holdout_normalized_error_p50,holdout_normalized_error_max,position_sigma_m,rejection_reason,"
                  "selection_policy,temporal_capacity_frames,training_candidate_frames,fit_frame_ids,holdout_frame_ids,"
                  "fit_selection_score,fit_maximum_baseline_m,fit_maximum_ray_angle_deg,position_sigma_conditioning,"
                  "capture_revision_count,frame_capture_revisions\n";
        for (const auto& segment : segments) {
            const auto& r = segment.report;
            std::set<uint64_t> captureRevisions;
            for (const auto& frame : segment.frame_capture_coordinate_revisions)
                captureRevisions.insert(frame.second);
            if (captureRevisions.empty() && segment.capture_coordinate_revision != kUnknown)
                captureRevisions.insert(segment.capture_coordinate_revision);
            const auto prefix = [&](const char* type) {
                stream << type << ',' << segment.segment_id << ',' << segment.map_id << ','
                       << segment.capture_coordinate_revision << ',' << segment.final_coordinate_revision << ','
                       << segment.recovery_epoch << ',' << segment.first_frame_slot << ',' << segment.last_frame_slot << ','
                       << segment.first_frame_index << ',' << segment.last_frame_index << ',' << r.input_frames << ','
                       << r.usable_frames << ',' << r.invalid_frames << ',' << r.nonmetric_frames << ','
                       << r.missing_final_poses << ',' << r.ambiguous_final_poses << ',' << r.invalid_final_poses << ','
                       << r.wrong_map_poses << ',' << r.wrong_revision_poses << ',' << r.invalid_features << ','
                       << r.duplicate_track_frame_features << ',' << r.input_tracks << ',' << r.missing_live_landmarks << ','
                       << r.rejected_insufficient_frames << ',' << r.rejected_triangulation << ','
                       << r.rejected_fitting_geometry << ',' << r.rejected_holdout << ',' << r.rejected_position_sigma << ','
                       << r.output_tracks << ',' << r.input_correspondences << ',' << r.missing_source_correspondences << ','
                       << r.mixed_provenance_correspondences << ',' << r.ambiguous_feature_identities << ','
                       << r.rejected_local_reprojection << ',' << r.output_correspondences;
            };
            prefix("segment");
            for (int column = 0; column < 10; ++column) stream << ',';
            stream << ',' << CsvString(r.rejection_reason);
            for (int column = 0; column < 9; ++column) stream << ',';
            stream << ',' << captureRevisions.size() << ',' << CaptureRevisions(segment) << '\n';
            for (const auto& track : r.tracks) {
                prefix("track");
                stream << ',' << track.track_id << ',' << track.input_frames << ',' << track.independent_frames << ','
                       << track.fitting_frames << ',' << track.holdout_frames << ',' << track.missing_live_landmark << ','
                       << track.accepted << ',' << track.holdout_normalized_error_p50 << ','
                       << track.holdout_normalized_error_max << ',' << track.position_sigma_m << ','
                       << CsvString(track.rejection_reason) << ','
                       << (track.geometry_aware_selection ? "geometry_aware" : "temporal_baseline") << ','
                       << track.temporal_capacity_frames << ',' << track.training_candidate_frames << ','
                       << FrameIds(track.fit_frame_ids) << ',' << FrameIds(track.holdout_frame_ids) << ','
                       << track.fit_selection_score << ',' << track.fit_maximum_baseline_m << ','
                       << track.fit_maximum_ray_angle_deg << ",final_camera_poses_fixed,"
                       << captureRevisions.size() << ",\n";
            }
        }
    },error);
}

} // namespace ORB_SLAM3
