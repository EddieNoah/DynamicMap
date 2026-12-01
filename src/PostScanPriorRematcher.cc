#include "PostScanPriorRematcher.h"
#include "System.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <tuple>

namespace ORB_SLAM3 {
namespace {
using Rematcher = PostScanPriorRematcher;
using Correspondence = Rematcher::Correspondence;
using Observation = PostScanLocalMapSnapshot::Observation;
using RowKey = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                          int, uint64_t, std::size_t>;

struct RngRestore {
    uint64_t state = cv::theRNG().state;
    ~RngRestore() { cv::theRNG().state = state; }
};

bool Fail(std::string* error, const std::string& reason) {
    if (error) *error = reason;
    return false;
}

bool DescriptorUsable(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
        descriptor.total() == 32;
}

// A keyframe sidecar stores one representative descriptor per landmark, while
// the persistent feature map may retain several view-specific descriptors.
// Keep sidecar consensus tied to the same landmark and accept a query when it
// agrees with any validated appearance-bank entry for that landmark.
bool AppearanceBankAgrees(const VisualFeature& feature,
                          const cv::Mat& query,
                          float maximumDistance) {
    if (!DescriptorUsable(query)) return false;
    const auto Compatible = [&](const cv::Mat& candidate) {
        return DescriptorUsable(candidate) &&
            cv::norm(query.reshape(1, 1), candidate.reshape(1, 1),
                     cv::NORM_HAMMING) < maximumDistance;
    };
    if (Compatible(feature.descriptor)) return true;
    for (const cv::Mat& candidate : feature.descriptors)
        if (Compatible(candidate)) return true;
    return false;
}

bool PixelUsable(const ExplorationSubmapFeature& feature, const VisualCameraModel& camera) {
    return feature.pixel.allFinite() && feature.pixel.x() >= 0 && feature.pixel.y() >= 0 &&
        feature.pixel.x() < camera.width && feature.pixel.y() < camera.height &&
        feature.octave >= 0 && feature.octave <= 30 && DescriptorUsable(feature.descriptor);
}

bool TargetAlias(const VisualFeature& left, const VisualFeature& right, float maximumDistance) {
    if ((left.position - right.position).norm() > 1.0e-4f) return false;
    const auto compatible = [maximumDistance](const cv::Mat& a, const cv::Mat& b) {
        return DescriptorUsable(a) && DescriptorUsable(b) &&
            cv::norm(a.reshape(1, 1), b.reshape(1, 1), cv::NORM_HAMMING) < maximumDistance;
    };
    if (compatible(left.descriptor, right.descriptor)) return true;
    for (const auto& a : left.descriptors) {
        if (compatible(a, right.descriptor)) return true;
        for (const auto& b : right.descriptors) if (compatible(a, b)) return true;
    }
    for (const auto& b : right.descriptors) if (compatible(left.descriptor, b)) return true;
    return false;
}

bool Trusted(const VisualFeatureMap& map, std::size_t boundary, std::size_t index) {
    if (index >= map.Size()) return false;
    const auto& feature = map.Features()[index];
    return (index < boundary || feature.globally_verified) &&
        feature.position.allFinite() &&
        (feature.lifecycle == VisualFeatureLifecycleState::ACTIVE ||
         feature.lifecycle == VisualFeatureLifecycleState::UNCERTAIN);
}

uint64_t Hash(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

float Reprojection(const Eigen::Vector3f& point, const Sophus::SE3f& pose,
                   const Eigen::Vector2f& pixel, const VisualCameraModel& camera) {
    const Eigen::Vector3f cameraPoint = pose * point;
    if (!cameraPoint.allFinite() || cameraPoint.z() <= 1.0e-6f)
        return std::numeric_limits<float>::infinity();
    const Eigen::Vector2f projected(camera.fx * cameraPoint.x() / cameraPoint.z() + camera.cx,
        camera.fy * cameraPoint.y() / cameraPoint.z() + camera.cy);
    return (projected - pixel).norm();
}

const FinalizedFramePose* FinalPose(
    const ExplorationSubmapFrame& frame,
    const PostScanTrackReconstruction::Segment& segment,
    const FinalizedFramePoseVector& poses, double tolerance) {
    const FinalizedFramePose* found = nullptr;
    for (const auto& pose : poses) {
        if (!pose.pose_valid || pose.lost || pose.map_id != segment.map_id ||
            pose.coordinate_revision != segment.final_coordinate_revision ||
            !pose.camera_from_world.matrix().allFinite() ||
            !std::isfinite(pose.timestamp) ||
            std::abs(pose.timestamp - frame.timestamp) > tolerance) continue;
        if (found) return nullptr;
        found = &pose;
    }
    return found;
}

RowKey Key(const Correspondence& row) {
    return std::make_tuple(row.map_id, row.coordinate_revision,
        row.capture_coordinate_revision, row.recovery_epoch, row.segment_id,
        row.frame_index, row.local_track_id, row.prior_feature_index);
}

float RowError(const Correspondence& row) {
    if (!std::isfinite(row.pnp_reprojection_error_px) ||
        !std::isfinite(row.local_reprojection_error_px) ||
        row.pnp_reprojection_error_px < 0 || row.local_reprojection_error_px < 0)
        return std::numeric_limits<float>::infinity();
    return row.pnp_reprojection_error_px + row.local_reprojection_error_px;
}

std::string CsvString(const std::string& value) {
    std::string result = "\"";
    for (const char character : value) {
        if (character == '"') result += '"';
        result += character;
    }
    return result + '"';
}

// The bounded map contains only members of one retrieved trusted record.
// Reusing the archive matcher on it cannot reach an exhaustive prior map.
bool CandidateMap(const VisualFeatureMap& prior, const VisualKeyframeIndex& index,
    const VisualKeyframeCandidateSet& candidate, VisualFeatureMap* bounded,
    VisualKeyframeIndex* boundedIndex, std::vector<std::size_t>* originalIndices,
    std::string* error) {
    if (candidate.record_index < -1 ||
        candidate.record_index >= 0 &&
        static_cast<std::size_t>(candidate.record_index) >= index.Records().size())
        return false;
    std::set<std::size_t> wanted;
    for (const int feature : candidate.feature_indices)
        if (feature >= 0 && Trusted(prior, index.ReferenceFeatureCount(),
                                    static_cast<std::size_t>(feature)))
            wanted.insert(static_cast<std::size_t>(feature));
    std::map<std::size_t, uint32_t> compact;
    VisualFeatureVector features;
    VisualKeyframeRecord localRecord;
    localRecord.keyframe_id = candidate.keyframe_id;
    if (candidate.record_index >= 0) {
        const auto& record = index.Records()[static_cast<std::size_t>(candidate.record_index)];
        localRecord.timestamp = record.timestamp;
        localRecord.camera_center = record.camera_center;
        for (std::size_t row = 0; row < record.feature_indices.size(); ++row) {
            const std::size_t original = record.feature_indices[row];
            if (!wanted.count(original)) continue;
            auto entry = compact.find(original);
            if (entry == compact.end()) {
                const uint32_t slot = static_cast<uint32_t>(features.size());
                compact[original] = slot;
                features.push_back(prior.Features()[original]);
                originalIndices->push_back(original);
                entry = compact.find(original);
            }
            localRecord.descriptors.push_back(record.descriptors.row(static_cast<int>(row)));
            localRecord.feature_indices.push_back(entry->second);
        }
    } else {
        // A bounded union is used only as a final fallback after each
        // retrieved keyframe hypothesis has failed. It remains limited to
        // the union of retrieved records and never becomes an exhaustive map.
        // The synthetic record has no physical keyframe timestamp; use a
        // finite neutral value so the sidecar validator can represent it.
        localRecord.timestamp = 0.0;
        localRecord.camera_center = Eigen::Vector3f::Zero();
        for (const auto& record : index.Records()) {
            for (std::size_t row = 0; row < record.feature_indices.size(); ++row) {
                const std::size_t original = record.feature_indices[row];
                if (!wanted.count(original)) continue;
                auto entry = compact.find(original);
                if (entry == compact.end()) {
                    const uint32_t slot = static_cast<uint32_t>(features.size());
                    compact[original] = slot;
                    features.push_back(prior.Features()[original]);
                    originalIndices->push_back(original);
                    entry = compact.find(original);
                }
                localRecord.descriptors.push_back(record.descriptors.row(static_cast<int>(row)));
                localRecord.feature_indices.push_back(entry->second);
            }
        }
    }
    if (features.empty() || !bounded->SetFeatures(std::move(features), error)) return false;
    VisualKeyframeRecordVector records;
    records.push_back(std::move(localRecord));
    return boundedIndex->SetRecords(std::move(records), bounded->Size(), error,
        bounded->PrefixFingerprint(bounded->Size()), bounded->Size());
}

bool ConfigUsable(const Rematcher::Config& config, const VisualCameraModel& camera) {
    return config.pose_support_folds >= 2 && config.pose_support_folds <= 8 &&
        config.minimum_frame_gap >= 1 && config.localization.minimum_inliers >= 20 &&
        config.minimum_independent_pose_inliers >= 8 &&
        (!config.allow_sparse_independent_pose_support ||
         config.minimum_independent_pose_inliers <=
             config.localization.minimum_inliers) &&
        config.localization.minimum_inlier_ratio >= 0.30f &&
        config.localization.minimum_inlier_ratio <= 1.0f &&
        std::isfinite(config.maximum_descriptor_distance) &&
        config.maximum_descriptor_distance > 0 && config.maximum_descriptor_distance <= 50 &&
        std::isfinite(config.maximum_pnp_reprojection_error_px) &&
        config.maximum_pnp_reprojection_error_px > 0 && config.maximum_pnp_reprojection_error_px <= 3 &&
        std::isfinite(config.maximum_local_reprojection_error_px) &&
        config.maximum_local_reprojection_error_px > 0 && config.maximum_local_reprojection_error_px <= 3 &&
        std::isfinite(config.maximum_normalized_local_error) &&
        config.maximum_normalized_local_error > 0 && config.maximum_normalized_local_error <= 2.4477468f &&
        std::isfinite(config.maximum_source_position_sigma_m) &&
        config.maximum_source_position_sigma_m > 0 && config.maximum_source_position_sigma_m <= 0.15f &&
        std::isfinite(config.maximum_registration_source_position_sigma_m) &&
        config.maximum_registration_source_position_sigma_m >= config.maximum_source_position_sigma_m &&
        config.maximum_registration_source_position_sigma_m <= 1.0f &&
        std::isfinite(config.timestamp_tolerance_s) && config.timestamp_tolerance_s >= 0 &&
        std::isfinite(camera.fx) && camera.fx > 0 && std::isfinite(camera.fy) && camera.fy > 0 &&
        std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
        camera.width > 0 && camera.height > 0;
}
}  // namespace

PostScanPriorRematcher::Config::Config() {
    retrieval.collect_candidate_sets = true;
    localization.max_hamming_distance = 49;
    localization.relaxed_reverse_ratio_fallback = false;
    localization.record_lifecycle_evidence = false;
    localization.allow_unindexed_features_for_pose = false;
}

bool PostScanPriorRematcher::Build(
    const PostScanTrackReconstruction::Segment& segment,
    const ExplorationSubmapFrameVector& frames,
    const FinalizedFramePoseVector& finalizedPoses,
    const VisualFeatureMap& prior, const VisualKeyframeIndex& index,
    const VisualCameraModel& camera, const Config& config,
    Result* output, std::string* error) {
    if (!output) return Fail(error, "null scan-end prior rematching result");
    *output = Result();
    output->map_id = segment.map_id;
    output->segment_id = segment.segment_id;
    if (!ConfigUsable(config, camera)) return Fail(error, "invalid scan-end prior rematching configuration");
    if (index.Empty() || !index.CompatibleWithFeatureMap(prior) ||
        index.ReferenceFeatureCount() == 0 || index.ReferenceFeatureCount() > prior.Size())
        return Fail(error, "prior rematching requires a compatible trusted keyframe index");
    const auto unknown = std::numeric_limits<uint64_t>::max();
    if (segment.final_coordinate_revision == unknown || segment.capture_coordinate_revision == unknown ||
        segment.recovery_epoch == unknown || segment.map_id == unknown || segment.segment_id == unknown ||
        segment.first_frame_slot > segment.last_frame_slot || segment.last_frame_slot >= frames.size())
        return Fail(error, "prior rematching segment provenance is invalid");
    if (segment.snapshot.TransientMapPointIds().size() != segment.snapshot.Size())
        return Fail(error, "prior rematching snapshot lacks source track identities");

    std::map<uint64_t, std::size_t> sourceIndices;
    for (std::size_t slot = 0; slot < segment.snapshot.Size(); ++slot) {
        const auto id = segment.snapshot.TransientMapPointIds()[slot];
        if (id == kInvalidVisualTrackId || !sourceIndices.emplace(id, slot).second)
            return Fail(error, "prior rematching source track identity is invalid or duplicated");
    }
    if (segment.snapshot.Size() && segment.training_landmarks.empty())
        return Fail(error, "prior rematching requires frozen reconstruction training observations");
    RngRestore restoreRng;
    cv::theRNG().state = config.random_seed;

    std::map<int, std::size_t> frameSlots;
    std::set<int> ambiguousFrames;
    for (std::size_t slot = segment.first_frame_slot; slot <= segment.last_frame_slot; ++slot) {
        if (!frameSlots.emplace(frames[slot].frame_index, slot).second)
            ambiguousFrames.insert(frames[slot].frame_index);
    }
    std::map<uint64_t, const PostScanTrackReconstruction::TrackAudit*> trackPartitions;
    if (config.independent_image_support) {
        if (segment.reconstruction_holdout_frame_gap < 1)
            return Fail(error, "invalid frozen image support holdout gap");
        for (const auto& track : segment.report.tracks)
            if (track.track_id == kInvalidVisualTrackId ||
                !trackPartitions.emplace(track.track_id, &track).second)
                return Fail(error, "invalid frozen image support track partition");
    }
    const auto heldNeighborhood = [&](uint64_t trackId, int frameIndex) {
        const auto partition = trackPartitions.find(trackId);
        if (partition == trackPartitions.end()) return false;
        for (const int held : partition->second->holdout_frame_ids)
            if (std::abs(static_cast<int64_t>(frameIndex) - held) <
                segment.reconstruction_holdout_frame_gap) return true;
        return false;
    };
    std::map<int, std::set<int>> imageSupportRows;
    std::map<int, std::size_t> invalidSupportRows;
    std::map<int, std::map<uint64_t, std::size_t>> trackOccurrences;
    for (const auto& entry : frameSlots)
        for (const auto& feature : frames[entry.second].features)
            ++trackOccurrences[entry.first][feature.track_id];
    if (config.independent_image_support) {
        std::set<std::tuple<uint64_t, int, int>> identities;
        for (const auto& image : segment.image_support_observations) {
            if (!trackPartitions.count(image.track_id))
                return Fail(error, "image support lacks a frozen reconstruction partition");
            if (heldNeighborhood(image.track_id, image.frame_index))
                return Fail(error, "reconstruction holdout cannot enter prior pose support");
            const auto slot = frameSlots.find(image.frame_index);
            if (slot == frameSlots.end() || ambiguousFrames.count(image.frame_index)) {
                ++invalidSupportRows[image.frame_index]; continue;
            }
            const auto& frame = frames[slot->second];
            if (frame.map_id != segment.map_id ||
                !segment.MatchesCaptureRevision(frame.frame_index, frame.coordinate_revision) ||
                frame.visual_recovery_epoch != segment.recovery_epoch || !frame.pose_valid || !frame.metric_ready ||
                !std::isfinite(frame.timestamp) || frame.timestamp < 0 ||
                image.query_feature_index < 0 ||
                static_cast<std::size_t>(image.query_feature_index) >= frame.features.size()) {
                ++invalidSupportRows[image.frame_index]; continue;
            }
            const auto& feature = frame.features[static_cast<std::size_t>(image.query_feature_index)];
            if (feature.track_id != image.track_id || image.track_id == kInvalidVisualTrackId ||
                trackOccurrences[image.frame_index][image.track_id] != 1 || !PixelUsable(feature, camera)) {
                ++invalidSupportRows[image.frame_index]; continue;
            }
            if (!identities.emplace(image.track_id, image.frame_index, image.query_feature_index).second) continue;
            imageSupportRows[image.frame_index].insert(image.query_feature_index);
        }
    }
    using TrainingRows = std::map<int, std::map<int, const Observation*>>;
    TrainingRows trainingRows;
    std::set<uint64_t> trainingIds;
    for (const auto& landmark : segment.training_landmarks) {
        ++output->input_training_tracks;
        const auto source = sourceIndices.find(landmark.id);
        if (source == sourceIndices.end() || !trainingIds.insert(landmark.id).second)
            return Fail(error, "prior rematching training track is absent or duplicated");
        const auto& feature = segment.snapshot.Features()[source->second];
        if (!feature.position.allFinite() || !std::isfinite(feature.triangulation_position_sigma_m) ||
            feature.triangulation_position_sigma_m <= 0 ||
            feature.triangulation_position_sigma_m >
                config.maximum_registration_source_position_sigma_m) {
            ++output->rejected_training_identities;
            continue;
        }
        for (const auto& observation : landmark.observations) {
            if (observation.frame_id > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                ++output->rejected_training_identities; continue;
            }
            const int frameIndex = static_cast<int>(observation.frame_id);
            if (config.independent_image_support &&
                (!trackPartitions.count(landmark.id) || heldNeighborhood(landmark.id, frameIndex)))
                return Fail(error, "training image identity conflicts with frozen holdout partition");
            const auto frameSlot = frameSlots.find(frameIndex);
            if (frameSlot == frameSlots.end() || ambiguousFrames.count(frameIndex)) {
                ++output->rejected_training_identities; continue;
            }
            const auto& frame = frames[frameSlot->second];
            if (frame.map_id != segment.map_id ||
                !segment.MatchesCaptureRevision(frame.frame_index, frame.coordinate_revision) ||
                frame.visual_recovery_epoch != segment.recovery_epoch || !frame.pose_valid || !frame.metric_ready ||
                observation.feature_index < 0 ||
                static_cast<std::size_t>(observation.feature_index) >= frame.features.size()) {
                ++output->rejected_training_identities; continue;
            }
            const auto& archived = frame.features[static_cast<std::size_t>(observation.feature_index)];
            if (archived.track_id != landmark.id || !PixelUsable(archived, camera) ||
                !observation.pixel.allFinite() || (archived.pixel - observation.pixel).norm() > 1.0e-3f ||
                !DescriptorUsable(observation.descriptor) ||
                cv::norm(archived.descriptor.reshape(1, 1), observation.descriptor.reshape(1, 1), cv::NORM_HAMMING) != 0 ||
                !std::isfinite(observation.inverse_sigma2) || observation.inverse_sigma2 <= 0 ||
                !std::isfinite(observation.timestamp) ||
                std::abs(observation.timestamp - frame.timestamp) > config.timestamp_tolerance_s) {
                ++output->rejected_training_identities; continue;
            }
            const auto inserted = trainingRows[frameIndex].emplace(observation.feature_index, &observation);
            if (!inserted.second) return Fail(error, "prior rematching duplicate frozen training observation");
        }
    }

    VisualCameraModel undistortedCamera = camera;
    undistortedCamera.distortion.clear();
    auto localizerConfig = config.localization;
    localizerConfig.relaxed_reverse_ratio_fallback = false;
    localizerConfig.record_lifecycle_evidence = false;
    localizerConfig.allow_unindexed_features_for_pose = false;
    // These descriptor proposals have no motion-prediction seed. The tracked
    // pixel API labels all inputs as projection recovery, so explicitly use
    // the caller's ordinary PnP gates for this image-only hypothesis.
    localizerConfig.projection_minimum_inliers = localizerConfig.minimum_inliers;
    localizerConfig.projection_minimum_inlier_ratio = localizerConfig.minimum_inlier_ratio;
    if (config.independent_image_support &&
        config.allow_sparse_independent_pose_support &&
        config.minimum_independent_pose_inliers <
            localizerConfig.minimum_inliers) {
        // This is only the image-only identity proposal stage.  A sparse but
        // well-spread set of prior matches can establish a hypothesis; final
        // map registration still requires its unchanged one-to-one RANSAC,
        // independent-frame, overlap and fusion gates.
        localizerConfig.minimum_descriptor_matches = std::min(
            localizerConfig.minimum_descriptor_matches,
            config.minimum_independent_pose_inliers);
        localizerConfig.minimum_inliers = std::min(
            localizerConfig.minimum_inliers,
            config.minimum_independent_pose_inliers);
        localizerConfig.projection_minimum_inliers =
            localizerConfig.minimum_inliers;
    }
    auto retrievalConfig = config.retrieval;
    retrievalConfig.collect_candidate_sets = true;
    std::map<RowKey, Correspondence> selectedRows;
    int64_t lastFrame = -static_cast<int64_t>(config.minimum_frame_gap);
    for (const auto& frameEntry : trainingRows) {
        const int frameIndex = frameEntry.first;
        if (static_cast<int64_t>(frameIndex) - lastFrame < config.minimum_frame_gap) {
            ++output->skipped_frames; continue;
        }
        lastFrame = frameIndex;
        FrameAudit audit;
        audit.frame_index = frameIndex;
        audit.invalid_image_support = invalidSupportRows[frameIndex];
        const auto& frame = frames[frameSlots[frameIndex]];
        const auto* finalPose = FinalPose(frame, segment, finalizedPoses, config.timestamp_tolerance_s);
        if (!finalPose) {
            audit.rejection_reason = "training frame lacks a unique matching final pose";
            output->frames.push_back(std::move(audit)); continue;
        }
        ExplorationSubmapFrame trainingQuery = frame;
        ExplorationSubmapFrame rawSupportQuery = frame;
        for (auto& feature : trainingQuery.features) feature.descriptor.release();
        for (auto& feature : rawSupportQuery.features) feature.descriptor.release();
        cv::Mat queryDescriptors;
        std::map<int, const Observation*> usableRows;
        for (const auto& training : frameEntry.second) {
            const auto& feature = frame.features[static_cast<std::size_t>(training.first)];
            if (trackOccurrences[frameIndex][feature.track_id] != 1 ||
                !training.second->camera_from_local.isApprox(finalPose->camera_from_world.matrix(), 1.0e-5f)) {
                ++output->rejected_training_identities; continue;
            }
            usableRows.emplace(training.first, training.second);
            trainingQuery.features[static_cast<std::size_t>(training.first)].descriptor = feature.descriptor;
        }
        audit.training_features = usableRows.size();
        if (usableRows.empty()) {
            audit.rejection_reason = "no unambiguous frozen training image features";
            output->frames.push_back(std::move(audit)); continue;
        }
        std::set<int> supportRows;
        if (config.independent_image_support) supportRows = imageSupportRows[frameIndex];
        else for (const auto& row : usableRows) supportRows.insert(row.first);
        audit.independent_image_features = supportRows.size();
        for (const int slot : supportRows)
            if (slot >= 0 && static_cast<std::size_t>(slot) < rawSupportQuery.features.size())
                rawSupportQuery.features[static_cast<std::size_t>(slot)].descriptor =
                    frame.features[static_cast<std::size_t>(slot)].descriptor;
        const auto MatchPrior = [&](VisualLocalizer& localizer,
                                    const VisualArchivedFrameRelocalizationConfig& matching) {
            const auto training = localizer.LocalizeArchivedFrame(trainingQuery, matching);
            VisualArchivedFrameRelocalizationResult merged;
            merged.archive_to_map_feature.assign(frame.features.size(), -1);
            merged.archive_descriptor_distance.assign(
                frame.features.size(), std::numeric_limits<float>::quiet_NaN());
            std::set<int> usedArchives;
            std::set<int> usedTargets;
            const auto append = [&](const VisualArchivedFrameRelocalizationResult& source) {
                for (std::size_t pair = 0; pair < source.tracked_features.size(); ++pair) {
                    if (pair >= source.tracked_archive_feature_indices.size()) continue;
                    const int archiveSlot = source.tracked_archive_feature_indices[pair];
                    const int target = source.tracked_features[pair].feature_index;
                    if (archiveSlot < 0 || target < 0 ||
                        !usedArchives.insert(archiveSlot).second ||
                        !usedTargets.insert(target).second) continue;
                    merged.tracked_features.push_back(source.tracked_features[pair]);
                    merged.tracked_archive_feature_indices.push_back(archiveSlot);
                    merged.archive_to_map_feature[static_cast<std::size_t>(archiveSlot)] = target;
                    if (static_cast<std::size_t>(archiveSlot) < source.archive_descriptor_distance.size())
                        merged.archive_descriptor_distance[static_cast<std::size_t>(archiveSlot)] =
                            source.archive_descriptor_distance[static_cast<std::size_t>(archiveSlot)];
                }
            };
            append(training);
            if (config.independent_image_support) {
                const auto raw = localizer.LocalizeArchivedFrame(rawSupportQuery, matching);
                append(raw);
            }
            return merged;
        };
        // Keep keyframe retrieval anchored to qualified training identities.
        // Raw image support is released only after candidate keyframes are
        // selected; flooding the global index with short-track descriptors
        // changes the retrieval objective and can hide the useful candidates.
        for (const auto& row : usableRows) {
            const auto& feature = trainingQuery.features[static_cast<std::size_t>(row.first)];
            if (DescriptorUsable(feature.descriptor))
                queryDescriptors.push_back(feature.descriptor.reshape(1, 1));
        }
        VisualKeyframeRetrievalResult retrieval;
        index.RetrieveCandidates(queryDescriptors, prior, retrievalConfig, &retrieval);
        VisualKeyframeRetrievalResult rawRetrieval;
        cv::Mat rawQueryDescriptors;
        if (config.independent_image_support) {
            // The raw-support rows are deliberately queried in a separate
            // retrieval pass.  They must be able to recover a keyframe that
            // contains an independent appearance even when no qualified
            // reconstruction-training row from that keyframe was selected.
            for (const int slot : supportRows) {
                if (slot < 0 || static_cast<std::size_t>(slot) >= rawSupportQuery.features.size())
                    continue;
                if (usableRows.count(slot)) continue;
                const auto& feature = rawSupportQuery.features[static_cast<std::size_t>(slot)];
                if (DescriptorUsable(feature.descriptor))
                    rawQueryDescriptors.push_back(feature.descriptor.reshape(1, 1));
            }
            if (!rawQueryDescriptors.empty())
                index.RetrieveCandidates(rawQueryDescriptors, prior, retrievalConfig, &rawRetrieval);
        }
        // Merge only real sidecar records.  A record may be selected by both
        // passes; retain one candidate and union its feature list so it still
        // contributes exactly one keyframe vote to raw-support consensus.
        std::vector<VisualKeyframeCandidateSet> candidateWork = retrieval.candidate_sets;
        const auto sameRecord = [](const VisualKeyframeCandidateSet& left,
                                   const VisualKeyframeCandidateSet& right) {
            return left.record_index >= 0 && right.record_index >= 0 &&
                left.record_index == right.record_index;
        };
        const auto mergeRetrieved = [&](const VisualKeyframeRetrievalResult& addition) {
            for (const auto& candidate : addition.candidate_sets) {
                auto existing = std::find_if(candidateWork.begin(), candidateWork.end(),
                    [&](const VisualKeyframeCandidateSet& current) {
                        return sameRecord(current, candidate);
                    });
                if (existing == candidateWork.end()) {
                    candidateWork.push_back(candidate);
                    continue;
                }
                if (candidate.descriptor_score > existing->descriptor_score ||
                    (candidate.descriptor_score == existing->descriptor_score &&
                     candidate.descriptor_votes > existing->descriptor_votes)) {
                    existing->descriptor_votes = candidate.descriptor_votes;
                    existing->descriptor_score = candidate.descriptor_score;
                }
                existing->feature_indices.insert(existing->feature_indices.end(),
                    candidate.feature_indices.begin(), candidate.feature_indices.end());
                std::sort(existing->feature_indices.begin(), existing->feature_indices.end());
                existing->feature_indices.erase(std::unique(existing->feature_indices.begin(),
                    existing->feature_indices.end()), existing->feature_indices.end());
            }
        };
        mergeRetrieved(rawRetrieval);
        audit.retrieved_keyframes = candidateWork.size();
        // A raw descriptor must agree with multiple independently retrieved
        // keyframes before it can support prior-image PnP. Training rows keep
        // their historical support path below, so sparse retrieval cannot
        // weaken the raw-only association policy.
        const std::size_t requiredSupportVotes = 2;
        std::map<int, std::map<std::size_t, std::set<int>>> supportConsensus;
        struct CandidateProposal {
            int record_index = -1;
            uint64_t keyframe_id = 0;
            std::vector<std::size_t> originals;
            VisualArchivedFrameRelocalizationResult proposed;
        };
        std::vector<CandidateProposal> proposals;
        // Collect all individual-keyframe evidence before any fold is tested.
        // Otherwise the first record would be evaluated with one vote and
        // could never benefit from a matching second record encountered later.
        if (config.independent_image_support) for (const auto& candidate : candidateWork) {
            VisualFeatureMap bounded;
            VisualKeyframeIndex boundedIndex;
            std::vector<std::size_t> originals;
            std::string boundedError;
            if (!CandidateMap(prior, index, candidate, &bounded, &boundedIndex, &originals, &boundedError)) continue;
            VisualLocalizer localizer(bounded, undistortedCamera, localizerConfig, &boundedIndex);
            VisualArchivedFrameRelocalizationConfig matching;
            matching.maximum_descriptor_distance = static_cast<int>(std::ceil(config.maximum_descriptor_distance)) - 1;
            matching.descriptor_ratio = localizerConfig.descriptor_ratio;
            matching.minimum_descriptor_matches = std::numeric_limits<int>::max();
            matching.trusted_map_features_only = true;
            const auto proposed = MatchPrior(localizer, matching);
            audit.descriptor_proposals += proposed.tracked_features.size();
            for (const int archiveSlot : proposed.tracked_archive_feature_indices)
                if (usableRows.count(archiveSlot)) ++audit.training_descriptor_proposals;
            for (std::size_t pair = 0; pair < proposed.tracked_features.size(); ++pair) {
                const int archiveSlot = proposed.tracked_archive_feature_indices[pair];
                if (!supportRows.count(archiveSlot)) continue;
                const int compactTarget = proposed.tracked_features[pair].feature_index;
                if (compactTarget < 0 || static_cast<std::size_t>(compactTarget) >= originals.size()) continue;
                const std::size_t priorSlot = originals[static_cast<std::size_t>(compactTarget)];
                const auto& queryFeature = frame.features[static_cast<std::size_t>(archiveSlot)];
                // CandidateMap has already established that this record
                // contains priorSlot. Validate the actual matched appearance
                // against the same landmark's persistent descriptor bank;
                // the record's representative row may be view-specific.
                const bool sidecarAgrees =
                    AppearanceBankAgrees(prior.Features()[priorSlot],
                                         queryFeature.descriptor,
                                         config.maximum_descriptor_distance);
                if (sidecarAgrees && candidate.record_index >= 0)
                    supportConsensus[archiveSlot][priorSlot].insert(
                        candidate.record_index);
            }
            proposals.push_back(CandidateProposal{
                candidate.record_index, candidate.keyframe_id, std::move(originals),
                std::move(proposed)});
        }
        if (config.independent_image_support && candidateWork.size() > 1) {
            VisualKeyframeCandidateSet boundedUnion;
            boundedUnion.record_index = -1;
            boundedUnion.keyframe_id = Hash(static_cast<uint64_t>(frameIndex) ^
                0xd1b54a32d192ed03ULL);
            std::set<int> unionFeatures;
            for (const auto& candidate : candidateWork)
                unionFeatures.insert(candidate.feature_indices.begin(), candidate.feature_indices.end());
            boundedUnion.feature_indices.assign(unionFeatures.begin(), unionFeatures.end());
            candidateWork.push_back(std::move(boundedUnion));
        }
        if (!config.independent_image_support) for (const auto& candidate : candidateWork) {
            // The union is a bounded last resort. Once an individual
            // keyframe hypothesis is trusted, do not add a second pose
            // objective or duplicate its evidence.
            if (candidate.record_index < 0 && audit.independent_poses_accepted > 0) continue;
            VisualFeatureMap bounded;
            VisualKeyframeIndex boundedIndex;
            std::vector<std::size_t> originals;
            std::string boundedError;
            if (!CandidateMap(prior, index, candidate, &bounded, &boundedIndex, &originals, &boundedError)) continue;
            VisualLocalizer localizer(bounded, undistortedCamera, localizerConfig, &boundedIndex);
            VisualArchivedFrameRelocalizationConfig matching;
            matching.maximum_descriptor_distance = static_cast<int>(std::ceil(config.maximum_descriptor_distance)) - 1;
            matching.descriptor_ratio = localizerConfig.descriptor_ratio;
            matching.minimum_descriptor_matches = std::numeric_limits<int>::max();
            matching.trusted_map_features_only = true;
            // Ask the existing matcher for identity proposals only. This
            // unreachable match budget prevents a self-fitted proposal pose.
            const auto proposed = MatchPrior(localizer, matching);
            audit.descriptor_proposals += proposed.tracked_features.size();
            for (const int archiveSlot : proposed.tracked_archive_feature_indices)
                if (usableRows.count(archiveSlot)) ++audit.training_descriptor_proposals;
            if (candidate.record_index >= 0) {
                for (std::size_t pair = 0; pair < proposed.tracked_features.size(); ++pair) {
                    const int archiveSlot = proposed.tracked_archive_feature_indices[pair];
                    if (!supportRows.count(archiveSlot)) continue;
                    const int compactTarget = proposed.tracked_features[pair].feature_index;
                    if (compactTarget < 0 ||
                        static_cast<std::size_t>(compactTarget) >= originals.size()) continue;
                    const std::size_t priorSlot = originals[static_cast<std::size_t>(compactTarget)];
                    const auto& queryFeature = frame.features[static_cast<std::size_t>(archiveSlot)];
                    const bool sidecarAgrees =
                        AppearanceBankAgrees(prior.Features()[priorSlot],
                                             queryFeature.descriptor,
                                             config.maximum_descriptor_distance);
                    if (sidecarAgrees && candidate.record_index >= 0)
                        supportConsensus[archiveSlot][priorSlot].insert(
                            candidate.record_index);
                }
            }
            for (int fold = 0; fold < config.pose_support_folds; ++fold) {
                std::set<int> evaluatedTargets;
                std::vector<std::size_t> evaluated;
                for (std::size_t pair = 0; pair < proposed.tracked_features.size(); ++pair) {
                    const int archiveSlot = proposed.tracked_archive_feature_indices[pair];
                    const auto id = frame.features[static_cast<std::size_t>(archiveSlot)].track_id;
                    if (usableRows.count(archiveSlot) &&
                        static_cast<int>(Hash(id) % config.pose_support_folds) == fold) {
                        evaluated.push_back(pair);
                        evaluatedTargets.insert(proposed.tracked_features[pair].feature_index);
                    }
                }
                if (evaluated.empty()) continue;
                std::vector<VisualTrackedFeature> support;
                for (std::size_t pair = 0; pair < proposed.tracked_features.size(); ++pair) {
                    const int archiveSlot = proposed.tracked_archive_feature_indices[pair];
                    const auto id = frame.features[static_cast<std::size_t>(archiveSlot)].track_id;
                    const int target = proposed.tracked_features[pair].feature_index;
                    if (!supportRows.count(archiveSlot) ||
                        static_cast<int>(Hash(id) % config.pose_support_folds) == fold) continue;
                    // Qualified training rows retain the historical support
                    // path. Cross-keyframe consensus is required only for
                    // raw-only observations introduced by this mode.
                    if (config.independent_image_support && !usableRows.count(archiveSlot)) {
                        if (target < 0 || static_cast<std::size_t>(target) >= originals.size()) continue;
                        const auto supportIt = supportConsensus.find(archiveSlot);
                        const auto priorIt = supportIt == supportConsensus.end()
                            ? std::map<std::size_t, std::set<int>>::const_iterator()
                            : supportIt->second.find(originals[static_cast<std::size_t>(target)]);
                        const std::size_t votes =
                            supportIt == supportConsensus.end() || priorIt == supportIt->second.end()
                            ? 0 : priorIt->second.size();
                        if (votes < requiredSupportVotes) {
                            ++audit.consensus_support_rejections;
                            continue;
                        }
                    }
                    bool alias = evaluatedTargets.count(target) != 0;
                    for (const int tested : evaluatedTargets)
                        if (TargetAlias(bounded.Features()[tested], bounded.Features()[target],
                                        config.maximum_descriptor_distance)) alias = true;
                    if (alias) { ++audit.alias_support_rejections; continue; }
                    support.push_back(proposed.tracked_features[pair]);
                }
                ++audit.independent_pose_tests;
                if (audit.independent_pose_tests == 1) audit.minimum_pose_support = support.size();
                audit.minimum_pose_support = std::min(audit.minimum_pose_support, support.size());
                audit.maximum_pose_support = std::max(audit.maximum_pose_support, support.size());
                if (support.size() < static_cast<std::size_t>(std::max(
                        localizerConfig.minimum_descriptor_matches, localizerConfig.minimum_inliers))) {
                    ++audit.insufficient_pose_support; continue;
                }
                cv::theRNG().state = Hash(config.random_seed ^ Hash(static_cast<uint64_t>(frameIndex)) ^
                    Hash(candidate.keyframe_id) ^ Hash(static_cast<uint64_t>(fold)));
                const auto pose = localizer.LocalizeTrackedPixels(support);
                if (!pose.accepted || !pose.globally_trusted_pose ||
                    !pose.T_camera_map.matrix().allFinite()) {
                    if (!pose.solved) ++audit.pose_solver_failures;
                    else ++audit.pose_quality_rejections;
                    continue;
                }
                ++audit.independent_poses_accepted;
                for (const auto pair : evaluated) {
                    const int archiveSlot = proposed.tracked_archive_feature_indices[pair];
                    const auto& archived = frame.features[static_cast<std::size_t>(archiveSlot)];
                    const auto& tracked = proposed.tracked_features[pair];
                    if (tracked.feature_index < 0 ||
                        static_cast<std::size_t>(tracked.feature_index) >= originals.size()) continue;
                    const std::size_t priorSlot = originals[static_cast<std::size_t>(tracked.feature_index)];
                    const float pnpError = Reprojection(prior.Features()[priorSlot].position,
                        pose.T_camera_map, archived.pixel, undistortedCamera);
                    if (!std::isfinite(pnpError) || pnpError > config.maximum_pnp_reprojection_error_px) {
                        ++audit.rejected_pnp_pixels; continue;
                    }
                    const auto source = sourceIndices.find(archived.track_id);
                    const auto observation = usableRows.find(archiveSlot);
                    if (source == sourceIndices.end() || observation == usableRows.end()) continue;
                    const float localError = Reprojection(segment.snapshot.Features()[source->second].position,
                        finalPose->camera_from_world, archived.pixel, undistortedCamera);
                    if (!std::isfinite(localError) || localError > config.maximum_local_reprojection_error_px ||
                        localError * std::sqrt(observation->second->inverse_sigma2) > config.maximum_normalized_local_error) {
                        ++audit.rejected_local_pixels; continue;
                    }
                    Correspondence row;
                    row.local_track_id = archived.track_id;
                    row.prior_feature_index = priorSlot;
                    row.frame_index = frameIndex;
                    row.map_id = segment.map_id;
                    row.coordinate_revision = segment.final_coordinate_revision;
                    row.capture_coordinate_revision = frame.coordinate_revision;
                    row.recovery_epoch = segment.recovery_epoch;
                    row.segment_id = segment.segment_id;
                    row.query_feature_index = archiveSlot;
                    row.pixel_x = archived.pixel.x(); row.pixel_y = archived.pixel.y();
                    row.octave = archived.octave;
                    row.inverse_sigma2 = observation->second->inverse_sigma2;
                    row.pnp_reprojection_error_px = pnpError;
                    row.local_reprojection_error_px = localError;
                    row.descriptor_distance = proposed.archive_descriptor_distance[static_cast<std::size_t>(archiveSlot)];
                    row.pnp_inlier_ratio = pose.inlier_ratio;
                    row.pnp_spatial_coverage = pose.spatial_coverage;
                    auto previous = selectedRows.find(Key(row));
                    if (previous == selectedRows.end() || RowError(row) < RowError(previous->second))
                        selectedRows[Key(row)] = row;
                }
            }
        }
        if (config.independent_image_support) {
            VisualKeyframeCandidateSet unionCandidate;
            unionCandidate.record_index = -1;
            unionCandidate.keyframe_id = Hash(static_cast<uint64_t>(frameIndex) ^
                0xd1b54a32d192ed03ULL);
            std::set<int> unionFeatures;
            for (const auto& candidate : candidateWork)
                if (candidate.record_index >= 0)
                    unionFeatures.insert(candidate.feature_indices.begin(),
                                         candidate.feature_indices.end());
            unionCandidate.feature_indices.assign(unionFeatures.begin(),
                                                  unionFeatures.end());

            VisualFeatureMap unionMap;
            VisualKeyframeIndex unionIndex;
            std::vector<std::size_t> unionOriginals;
            std::string unionError;
            if (!CandidateMap(prior, index, unionCandidate, &unionMap,
                              &unionIndex, &unionOriginals, &unionError))
                unionOriginals.clear();
            std::map<std::size_t, int> unionSlots;
            for (std::size_t slot = 0; slot < unionOriginals.size(); ++slot)
                unionSlots.emplace(unionOriginals[slot], static_cast<int>(slot));

            struct Aggregate {
                VisualTrackedFeature tracked;
                float descriptor_distance =
                    std::numeric_limits<float>::infinity();
                std::set<int> record_indices;
            };
            std::map<int, std::map<std::size_t, Aggregate>> aggregates;
            const auto AddProposal = [&](const CandidateProposal& proposal) {
                for (std::size_t pair = 0;
                     pair < proposal.proposed.tracked_features.size(); ++pair) {
                    const int archiveSlot =
                        proposal.proposed.tracked_archive_feature_indices[pair];
                    if (!supportRows.count(archiveSlot)) continue;
                    const int compactTarget =
                        proposal.proposed.tracked_features[pair].feature_index;
                    if (compactTarget < 0 ||
                        static_cast<std::size_t>(compactTarget) >=
                            proposal.originals.size()) continue;
                    const std::size_t priorSlot =
                        proposal.originals[static_cast<std::size_t>(compactTarget)];
                    if (unionSlots.find(priorSlot) == unionSlots.end()) continue;
                    const auto& queryFeature =
                        frame.features[static_cast<std::size_t>(archiveSlot)];
                    if (!AppearanceBankAgrees(
                            prior.Features()[priorSlot], queryFeature.descriptor,
                            config.maximum_descriptor_distance)) continue;
                    auto& aggregate = aggregates[archiveSlot][priorSlot];
                    const float distance =
                        static_cast<std::size_t>(archiveSlot) <
                                proposal.proposed.archive_descriptor_distance.size()
                            ? proposal.proposed.archive_descriptor_distance[
                                  static_cast<std::size_t>(archiveSlot)]
                            : std::numeric_limits<float>::infinity();
                    if (aggregate.record_indices.empty() &&
                        !std::isfinite(aggregate.descriptor_distance))
                        aggregate.tracked = proposal.proposed.tracked_features[pair];
                    if (distance < aggregate.descriptor_distance) {
                        aggregate.descriptor_distance = distance;
                        aggregate.tracked = proposal.proposed.tracked_features[pair];
                    }
                    if (proposal.record_index >= 0)
                        aggregate.record_indices.insert(proposal.record_index);
                }
            };
            for (const auto& proposal : proposals) AddProposal(proposal);
            VisualLocalizer unionLocalizer(unionMap, undistortedCamera,
                                           localizerConfig, &unionIndex);
            VisualArchivedFrameRelocalizationResult unionProposed;
            if (!unionOriginals.empty()) {
                VisualArchivedFrameRelocalizationConfig matching;
                matching.maximum_descriptor_distance =
                    static_cast<int>(std::ceil(config.maximum_descriptor_distance)) - 1;
                matching.descriptor_ratio = localizerConfig.descriptor_ratio;
                matching.minimum_descriptor_matches =
                    std::numeric_limits<int>::max();
                matching.trusted_map_features_only = true;
                unionProposed = MatchPrior(unionLocalizer, matching);
                audit.descriptor_proposals += unionProposed.tracked_features.size();
                for (const int archiveSlot :
                     unionProposed.tracked_archive_feature_indices)
                    if (usableRows.count(archiveSlot))
                        ++audit.training_descriptor_proposals;
                CandidateProposal synthetic;
                synthetic.record_index = -1;
                synthetic.keyframe_id = unionCandidate.keyframe_id;
                synthetic.originals = unionOriginals;
                synthetic.proposed = unionProposed;
                AddProposal(synthetic);
            }

            const auto BetterAggregate = [](const Aggregate& left,
                                             const Aggregate& right) {
                if (left.record_indices.size() != right.record_indices.size())
                    return left.record_indices.size() > right.record_indices.size();
                const bool leftFinite = std::isfinite(left.descriptor_distance);
                const bool rightFinite = std::isfinite(right.descriptor_distance);
                if (leftFinite != rightFinite) return leftFinite;
                if (leftFinite && left.descriptor_distance != right.descriptor_distance)
                    return left.descriptor_distance < right.descriptor_distance;
                return left.tracked.feature_index < right.tracked.feature_index;
            };
            const auto Aliases = [&](std::size_t left, std::size_t right) {
                if (left >= prior.Size() || right >= prior.Size()) return true;
                return TargetAlias(prior.Features()[left], prior.Features()[right],
                                   config.maximum_descriptor_distance);
            };
            for (int fold = 0; fold < config.pose_support_folds; ++fold) {
                std::map<int, const Aggregate*> evaluated;
                for (const auto& archive : aggregates) {
                    if (!usableRows.count(archive.first)) continue;
                    const auto& feature =
                        frame.features[static_cast<std::size_t>(archive.first)];
                    if (static_cast<int>(Hash(feature.track_id) %
                                         config.pose_support_folds) != fold)
                        continue;
                    const Aggregate* best = nullptr;
                    for (const auto& target : archive.second)
                        if (!best || BetterAggregate(target.second, *best))
                            best = &target.second;
                    if (best) evaluated.emplace(archive.first, best);
                }
                if (evaluated.empty()) continue;
                std::set<std::size_t> evaluatedTargets;
                for (const auto& entry : evaluated) {
                    const auto archive = aggregates.find(entry.first);
                    if (archive == aggregates.end()) continue;
                    for (const auto& target : archive->second)
                        if (&target.second == entry.second) {
                            evaluatedTargets.insert(target.first);
                            break;
                        }
                }
                std::vector<VisualTrackedFeature> support;
                std::set<std::size_t> usedSupportTargets;
                for (const auto& archive : aggregates) {
                    const int archiveSlot = archive.first;
                    if (!supportRows.count(archiveSlot)) continue;
                    const auto& feature =
                        frame.features[static_cast<std::size_t>(archiveSlot)];
                    if (static_cast<int>(Hash(feature.track_id) %
                                         config.pose_support_folds) == fold)
                        continue;
                    const Aggregate* best = nullptr;
                    std::size_t bestPrior = 0;
                    for (const auto& target : archive.second) {
                        const std::size_t priorSlot = target.first;
                        const Aggregate& candidate = target.second;
                        if (!usableRows.count(archiveSlot) &&
                            candidate.record_indices.size() < requiredSupportVotes) {
                            ++audit.consensus_support_rejections;
                            continue;
                        }
                        bool alias = false;
                        for (const std::size_t evaluatedTarget : evaluatedTargets)
                            if (Aliases(evaluatedTarget, priorSlot)) {
                                alias = true;
                                break;
                            }
                        for (const std::size_t usedTarget : usedSupportTargets)
                            if (Aliases(usedTarget, priorSlot)) {
                                alias = true;
                                break;
                            }
                        if (alias) {
                            ++audit.alias_support_rejections;
                            continue;
                        }
                        if (!best || BetterAggregate(candidate, *best)) {
                            best = &candidate;
                            bestPrior = priorSlot;
                        }
                    }
                    if (!best) continue;
                    const auto unionSlot = unionSlots.find(bestPrior);
                    if (unionSlot == unionSlots.end()) continue;
                    VisualTrackedFeature tracked = best->tracked;
                    tracked.feature_index = unionSlot->second;
                    support.push_back(tracked);
                    usedSupportTargets.insert(bestPrior);
                }
                ++audit.independent_pose_tests;
                if (audit.independent_pose_tests == 1)
                    audit.minimum_pose_support = support.size();
                audit.minimum_pose_support =
                    std::min(audit.minimum_pose_support, support.size());
                audit.maximum_pose_support =
                    std::max(audit.maximum_pose_support, support.size());
                if (support.size() < static_cast<std::size_t>(std::max(
                        localizerConfig.minimum_descriptor_matches,
                        localizerConfig.minimum_inliers))) {
                    ++audit.insufficient_pose_support;
                    continue;
                }
                cv::theRNG().state =
                    Hash(config.random_seed ^ Hash(static_cast<uint64_t>(frameIndex)) ^
                         Hash(unionCandidate.keyframe_id) ^ Hash(static_cast<uint64_t>(fold)));
                const auto pose = unionLocalizer.LocalizeTrackedPixels(support);
                if (!pose.accepted || !pose.globally_trusted_pose ||
                    !pose.T_camera_map.matrix().allFinite()) {
                    if (!pose.solved) ++audit.pose_solver_failures;
                    else ++audit.pose_quality_rejections;
                    continue;
                }
                ++audit.independent_poses_accepted;
                for (const auto& evaluatedEntry : evaluated) {
                    const int archiveSlot = evaluatedEntry.first;
                    const Aggregate& match = *evaluatedEntry.second;
                    std::size_t priorSlot = kInvalidVisualFeatureIndex;
                    const auto archive = aggregates.find(archiveSlot);
                    if (archive != aggregates.end()) {
                        for (const auto& target : archive->second)
                            if (&target.second == &match) {
                                priorSlot = target.first;
                                break;
                            }
                    }
                    if (priorSlot == kInvalidVisualFeatureIndex) continue;
                    const auto source = sourceIndices.find(
                        frame.features[static_cast<std::size_t>(archiveSlot)].track_id);
                    const auto observation = usableRows.find(archiveSlot);
                    if (source == sourceIndices.end() || observation == usableRows.end())
                        continue;
                    const auto& archived =
                        frame.features[static_cast<std::size_t>(archiveSlot)];
                    const float pnpError = Reprojection(
                        prior.Features()[priorSlot].position, pose.T_camera_map,
                        archived.pixel, undistortedCamera);
                    if (!std::isfinite(pnpError) ||
                        pnpError > config.maximum_pnp_reprojection_error_px) {
                        ++audit.rejected_pnp_pixels;
                        continue;
                    }
                    const float localError = Reprojection(
                        segment.snapshot.Features()[source->second].position,
                        finalPose->camera_from_world, archived.pixel,
                        undistortedCamera);
                    if (!std::isfinite(localError) ||
                        localError > config.maximum_local_reprojection_error_px ||
                        localError * std::sqrt(observation->second->inverse_sigma2) >
                            config.maximum_normalized_local_error) {
                        ++audit.rejected_local_pixels;
                        continue;
                    }
                    Correspondence row;
                    row.local_track_id = archived.track_id;
                    row.prior_feature_index = priorSlot;
                    row.frame_index = frameIndex;
                    row.map_id = segment.map_id;
                    row.coordinate_revision = segment.final_coordinate_revision;
                    row.capture_coordinate_revision = frame.coordinate_revision;
                    row.recovery_epoch = segment.recovery_epoch;
                    row.segment_id = segment.segment_id;
                    row.query_feature_index = archiveSlot;
                    row.pixel_x = archived.pixel.x();
                    row.pixel_y = archived.pixel.y();
                    row.octave = archived.octave;
                    row.inverse_sigma2 = observation->second->inverse_sigma2;
                    row.pnp_reprojection_error_px = pnpError;
                    row.local_reprojection_error_px = localError;
                    row.descriptor_distance = match.descriptor_distance;
                    row.pnp_inlier_ratio = pose.inlier_ratio;
                    row.pnp_spatial_coverage = pose.spatial_coverage;
                    auto previous = selectedRows.find(Key(row));
                    if (previous == selectedRows.end() ||
                        RowError(row) < RowError(previous->second))
                        selectedRows[Key(row)] = row;
                }
            }
        }
        if (audit.retrieved_keyframes == 0) audit.rejection_reason = "no prior keyframe candidates";
        else if (audit.independent_poses_accepted == 0) audit.rejection_reason = "no independent split-support prior pose";
        output->frames.push_back(std::move(audit));
    }
    std::map<int, std::size_t> counts;
    for (const auto& row : selectedRows) {
        output->correspondences.push_back(row.second);
        ++counts[row.second.frame_index];
    }
    for (auto& frame : output->frames) frame.output_correspondences = counts[frame.frame_index];
    if (error) error->clear();
    return true;
}

void PostScanPriorRematcher::Merge(const std::vector<Correspondence>& captured,
    const std::vector<Correspondence>& rematched, std::vector<Correspondence>* output) {
    if (!output) return;
    std::map<RowKey, Correspondence> rows;
    for (const auto& row : captured) rows.emplace(Key(row), row);
    for (const auto& row : rematched) rows[Key(row)] = row;
    std::vector<Correspondence> merged;
    merged.reserve(rows.size());
    for (const auto& row : rows) merged.push_back(row.second);
    *output = std::move(merged);
}

bool PostScanPriorRematcher::FilterTrainingCorrespondences(
    const PostScanTrackReconstruction::Segment& segment,
    const std::vector<Correspondence>& input, std::vector<Correspondence>* output,
    std::string* error) {
    if (!output) return Fail(error, "null frozen training correspondence output");
    using Identity = std::pair<uint64_t, int>;
    std::map<Identity, const Observation*> observations;
    std::set<uint64_t> sourceIds;
    for (const auto& landmark : segment.training_landmarks) {
        if (landmark.id == kInvalidVisualTrackId || !sourceIds.insert(landmark.id).second)
            return Fail(error, "invalid or duplicated frozen training track");
        for (const auto& observation : landmark.observations) {
            if (observation.frame_id > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                observation.feature_index < 0 || !observation.pixel.allFinite() ||
                !std::isfinite(observation.inverse_sigma2) || observation.inverse_sigma2 <= 0 ||
                !observations.emplace(Identity(landmark.id, static_cast<int>(observation.frame_id)),
                    &observation).second)
                return Fail(error, "invalid or conflicting frozen training image identity");
        }
    }
    std::map<RowKey, Correspondence> filtered;
    for (const auto& row : input) {
        if (row.map_id != segment.map_id || row.segment_id != segment.segment_id ||
            row.coordinate_revision != segment.final_coordinate_revision ||
            !segment.MatchesCaptureRevision(row.frame_index, row.capture_coordinate_revision) ||
            row.recovery_epoch != segment.recovery_epoch || row.frame_index < 0 ||
            row.octave < 0 || row.octave > 30 || row.query_feature_index < 0 ||
            !std::isfinite(row.pixel_x) || !std::isfinite(row.pixel_y) ||
            !std::isfinite(row.inverse_sigma2) || row.inverse_sigma2 <= 0) continue;
        const auto expected = observations.find(Identity(row.local_track_id, row.frame_index));
        if (expected == observations.end() ||
            row.query_feature_index != expected->second->feature_index ||
            (Eigen::Vector2f(row.pixel_x, row.pixel_y) - expected->second->pixel).norm() > 1.0e-3f ||
            std::abs(row.inverse_sigma2 - expected->second->inverse_sigma2) >
                1.0e-6f * std::max(1.0f, expected->second->inverse_sigma2)) continue;
        const auto previous = filtered.find(Key(row));
        if (previous == filtered.end() || RowError(row) < RowError(previous->second))
            filtered[Key(row)] = row;
    }
    std::vector<Correspondence> rows;
    rows.reserve(filtered.size());
    for (const auto& row : filtered) rows.push_back(row.second);
    *output = std::move(rows);
    if (error) error->clear();
    return true;
}

bool PostScanPriorRematcher::SaveReportAtomic(const Result& result,
    const std::string& path, std::string* error) {
    if (path.empty()) return Fail(error, "empty prior rematching report path");
    static std::atomic<unsigned long long> serial{0};
    const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::string temporary = path + ".tmp." + std::to_string(now) + "." + std::to_string(++serial);
    std::ofstream stream(temporary, std::ios::out | std::ios::trunc);
    if (!stream) return Fail(error, "cannot open prior rematching report");
    stream.imbue(std::locale::classic());
    stream << "map_id,segment_id,input_training_tracks,rejected_training_identities,skipped_frames,"
              "frame_index,training_features,retrieved_keyframes,descriptor_proposals,"
              "independent_pose_tests,independent_poses_accepted,rejected_pnp_pixels,"
              "rejected_local_pixels,output_correspondences,rejection_reason,"
              "independent_image_features,invalid_image_support,training_descriptor_proposals,"
              "minimum_pose_support,maximum_pose_support,insufficient_pose_support,"
              "pose_solver_failures,pose_quality_rejections,alias_support_rejections,"
              "consensus_support_rejections\n";
    for (const auto& frame : result.frames) {
        stream << result.map_id << ',' << result.segment_id << ',' << result.input_training_tracks << ','
            << result.rejected_training_identities << ',' << result.skipped_frames << ','
            << frame.frame_index << ',' << frame.training_features << ',' << frame.retrieved_keyframes << ','
            << frame.descriptor_proposals << ',' << frame.independent_pose_tests << ','
            << frame.independent_poses_accepted << ',' << frame.rejected_pnp_pixels << ','
            << frame.rejected_local_pixels << ',' << frame.output_correspondences << ','
            << CsvString(frame.rejection_reason) << ',' << frame.independent_image_features << ','
            << frame.invalid_image_support << ',' << frame.training_descriptor_proposals << ','
            << frame.minimum_pose_support << ',' << frame.maximum_pose_support << ','
            << frame.insufficient_pose_support << ',' << frame.pose_solver_failures << ','
            << frame.pose_quality_rejections << ',' << frame.alias_support_rejections << ','
            << frame.consensus_support_rejections << '\n';
    }
    stream.flush();
    const bool good = stream.good();
    stream.close();
    if (!good || !stream.good() || std::rename(temporary.c_str(), path.c_str()) != 0) {
        std::remove(temporary.c_str());
        return Fail(error, "cannot commit prior rematching report");
    }
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
