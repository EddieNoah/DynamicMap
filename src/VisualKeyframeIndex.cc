#include "VisualKeyframeIndex.h"

#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ORB_SLAM3 {
namespace {

constexpr char kMagic[8] = {'V', 'K', 'I', 'D', 'X', '0', '0', '1'};
constexpr uint32_t kVersion = 4;
constexpr uint32_t kDescriptorBytes = 32;
constexpr uint32_t kMaximumRecords = 1000000;
constexpr uint32_t kMaximumDescriptors = 20000000;

bool SetError(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

template <typename T>
bool WriteValue(std::ofstream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return stream.good();
}

template <typename T>
bool ReadValue(std::ifstream& stream, T* value) {
    if (!value) return false;
    stream.read(reinterpret_cast<char*>(value), sizeof(T));
    return stream.good();
}

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == kDescriptorBytes;
}

// A keyframe sidecar must retain the descriptor that was actually observed by
// that keyframe. The map-point representative is a robust aggregate, but it
// can belong to a different viewing appearance and is therefore insufficient
// for image-level retrieval. Monocular records use the left index; the right
// index is a valid fallback for stereo records.
cv::Mat DescriptorObservedByKeyframe(MapPoint* mapPoint,
                                     KeyFrame* keyframe,
                                     const VisualFeature& feature) {
    if (mapPoint && keyframe) {
        const auto indices = mapPoint->GetIndexInKeyFrame(keyframe);
        const int observed[] = {std::get<0>(indices), std::get<1>(indices)};
        for (const int index : observed) {
            if (index < 0 || index >= keyframe->mDescriptors.rows) continue;
            const cv::Mat descriptor = keyframe->mDescriptors.row(index);
            if (UsableDescriptor(descriptor)) return descriptor.reshape(1, 1);
        }
    }
    const cv::Mat representative = feature.descriptor.reshape(1, 1);
    return UsableDescriptor(representative) ? representative : cv::Mat();
}

cv::Mat NormalizeDescriptor(const cv::Mat& descriptor) {
    if (!UsableDescriptor(descriptor)) return cv::Mat();
    const cv::Mat row = descriptor.reshape(1, 1);
    return row.cols == static_cast<int>(kDescriptorBytes)
        ? row.clone() : cv::Mat();
}

bool FinitePose(const Eigen::Vector3f& position) {
    return position.allFinite();
}

struct KeyframeCandidate {
    KeyFrame* keyframe = nullptr;
    std::size_t descriptor_count = 0;
};

struct RecordEntry {
    uint32_t feature_index = 0;
    cv::Mat descriptor;
    Eigen::Vector2f pixel = Eigen::Vector2f(-1.0f, -1.0f);
    int octave = -1;
    float inverse_sigma2 = -1.0f;
    bool has_geometry = false;
};

}  // namespace

bool VisualKeyframeIndex::ValidateRecord(
    const VisualKeyframeRecord& record, std::string* error) {
    if (!FinitePose(record.camera_center) || !record.camera_from_world.allFinite() ||
        !std::isfinite(record.timestamp) || record.timestamp < 0.0) {
        return SetError(error, "keyframe record has an invalid pose or timestamp");
    }
    if (record.descriptors.empty() || record.descriptors.type() != CV_8U ||
        record.descriptors.cols != static_cast<int>(kDescriptorBytes) ||
        record.descriptors.rows <= 0 ||
        record.descriptors.rows !=
            static_cast<int>(record.feature_indices.size())) {
        return SetError(error, "keyframe record descriptor/index shape is invalid");
    }
    for (int row = 0; row < record.descriptors.rows; ++row) {
        if (!UsableDescriptor(record.descriptors.row(row))) {
            return SetError(error, "keyframe record contains an invalid descriptor");
        }
    }
    const std::size_t rows = static_cast<std::size_t>(record.descriptors.rows);
    const bool hasPixels = !record.pixels.empty();
    const bool hasGeometry = hasPixels || !record.octaves.empty() ||
        !record.inverse_sigma2.empty();
    if (hasGeometry && (record.pixels.size() != rows ||
                        record.octaves.size() != rows ||
                        record.inverse_sigma2.size() != rows)) {
        return SetError(error, "keyframe record observation geometry shape is invalid");
    }
    if (hasGeometry) {
        for (std::size_t row = 0; row < rows; ++row) {
            if (!record.pixels[row].allFinite() ||
                record.octaves[row] < 0 || record.octaves[row] > 30 ||
                !std::isfinite(record.inverse_sigma2[row]) ||
                record.inverse_sigma2[row] <= 0.0f) {
                return SetError(error, "keyframe record contains invalid observation geometry");
            }
        }
    }
    return true;
}

bool VisualKeyframeIndex::HasCompleteObservationGraph() const {
    if (mRecords.empty()) return false;
    for (const VisualKeyframeRecord& record : mRecords) {
        const std::size_t rows = static_cast<std::size_t>(record.descriptors.rows);
        if (rows == 0 || record.pixels.size() != rows ||
            record.octaves.size() != rows ||
            record.inverse_sigma2.size() != rows) return false;
    }
    return true;
}

bool VisualKeyframeIndex::SetRecords(VisualKeyframeRecordVector records,
                                      std::size_t indexedFeatureCount,
                                      std::string* error,
                                      uint64_t featureFingerprint,
                                      std::size_t referenceFeatureCount) {
    if (records.empty()) return SetError(error, "keyframe index is empty");
    if (records.size() > kMaximumRecords) {
        return SetError(error, "too many keyframe records");
    }
    if (indexedFeatureCount == 0) {
        return SetError(error, "indexed feature count is zero");
    }
    if (referenceFeatureCount == 0) {
        referenceFeatureCount = indexedFeatureCount;
    }
    if (referenceFeatureCount > indexedFeatureCount) {
        return SetError(error,
                        "reference feature boundary exceeds indexed features");
    }
    for (VisualKeyframeRecord& record : records) {
        if (!ValidateRecord(record, error)) return false;
        for (const uint32_t index : record.feature_indices) {
            if (static_cast<std::size_t>(index) >= indexedFeatureCount) {
                return SetError(error, "keyframe record refers past feature map");
            }
        }
        record.descriptors = record.descriptors.clone();
    }
    mRecords = std::move(records);
    mIndexedFeatureCount = indexedFeatureCount;
    mReferenceFeatureCount = referenceFeatureCount;
    mFeatureFingerprint = featureFingerprint;
    mFlattenedValid = false;
    mFlattenedDescriptors.release();
    mFlattenedMetadata.clear();
    mCoarseIndex.reset();
    mAppendedCacheFeatureCount = 0;
    mAppendedDescriptors.release();
    mAppendedFeatureIndices.clear();
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::FromMap(
    Map* map,
    const VisualFeatureMap& featureMap,
    const VisualKeyframeIndexConfig& requestedConfig,
    VisualKeyframeIndex* output,
    std::string* error) {
    if (!map) return SetError(error, "map is null");
    if (!output) return SetError(error, "output keyframe index is null");
    if (featureMap.Empty()) return SetError(error, "feature map is empty");

    VisualKeyframeIndexConfig config = requestedConfig;
    config.maximum_keyframes = std::max<std::size_t>(1, config.maximum_keyframes);
    config.maximum_descriptors_per_keyframe = std::max<std::size_t>(
        1, config.maximum_descriptors_per_keyframe);
    config.minimum_descriptors_per_keyframe = std::max(
        1, config.minimum_descriptors_per_keyframe);

    // FromMap() records this transient association while selecting map
    // points.  It avoids an O(keyframes * map_features) geometric search and
    // also remains valid when two landmarks happen to share a descriptor.
    std::unordered_map<uint64_t, std::size_t> featureByMapPoint;
    const std::vector<uint64_t>& mapPointIds =
        featureMap.TransientMapPointIds();
    if (mapPointIds.size() == featureMap.Size()) {
        featureByMapPoint.reserve(featureMap.Size());
        for (std::size_t index = 0; index < mapPointIds.size(); ++index) {
            if (mapPointIds[index] == kInvalidVisualTrackId) continue;
            featureByMapPoint.emplace(mapPointIds[index], index);
        }
    }
    if (featureByMapPoint.empty()) {
        return SetError(error,
                        "feature map has no transient MapPoint associations; "
                        "rebuild the keyframe index together with reference export");
    }

    std::vector<KeyframeCandidate> candidates;
    const std::vector<KeyFrame*> keyframes = map->GetAllKeyFrames();
    candidates.reserve(keyframes.size());
    for (KeyFrame* keyframe : keyframes) {
        if (!keyframe || keyframe->isBad()) continue;
        const std::vector<MapPoint*> mapPoints = keyframe->GetMapPointMatches();
        std::size_t usable = 0;
        for (MapPoint* mapPoint : mapPoints) {
            if (!mapPoint || mapPoint->isBad()) continue;
            if (featureByMapPoint.find(static_cast<uint64_t>(mapPoint->mnId)) ==
                featureByMapPoint.end()) continue;
            ++usable;
        }
        if (usable >= static_cast<std::size_t>(
                          config.minimum_descriptors_per_keyframe)) {
            candidates.push_back(KeyframeCandidate{keyframe, usable});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const KeyframeCandidate& left, const KeyframeCandidate& right) {
                  if (left.keyframe->mTimeStamp != right.keyframe->mTimeStamp) {
                      return left.keyframe->mTimeStamp < right.keyframe->mTimeStamp;
                  }
                  return left.keyframe->mnId < right.keyframe->mnId;
              });
    if (candidates.size() > config.maximum_keyframes) {
        // Uniform temporal sampling keeps coverage over the route and avoids
        // selecting only the densest portion of a long sequence.
        std::vector<KeyframeCandidate> sampled;
        sampled.reserve(config.maximum_keyframes);
        for (std::size_t i = 0; i < config.maximum_keyframes; ++i) {
            const std::size_t source = (i * candidates.size()) /
                config.maximum_keyframes;
            sampled.push_back(candidates[std::min(source, candidates.size() - 1)]);
        }
        candidates = std::move(sampled);
    }

    VisualKeyframeRecordVector records;
    records.reserve(candidates.size());
    for (const KeyframeCandidate& candidate : candidates) {
        KeyFrame* keyframe = candidate.keyframe;
        if (!keyframe) continue;
        const std::vector<MapPoint*> mapPoints = keyframe->GetMapPointMatches();
        std::vector<RecordEntry> entries;
        entries.reserve(std::min<std::size_t>(
            mapPoints.size(), config.maximum_descriptors_per_keyframe));
        std::set<uint32_t> seenFeatures;
        for (std::size_t row = 0; row < mapPoints.size(); ++row) {
            if (entries.size() >= config.maximum_descriptors_per_keyframe) break;
            MapPoint* mapPoint = mapPoints[row];
            if (!mapPoint || mapPoint->isBad()) continue;
            const auto found = featureByMapPoint.find(
                static_cast<uint64_t>(mapPoint->mnId));
            if (found == featureByMapPoint.end()) continue;
            const std::size_t featureIndex = found->second;
            if (featureIndex >= featureMap.Size() ||
                featureIndex > std::numeric_limits<uint32_t>::max() ||
                !seenFeatures.insert(static_cast<uint32_t>(featureIndex)).second) {
                continue;
            }
            const VisualFeature& feature = featureMap.Features()[featureIndex];
            const cv::Mat descriptor = DescriptorObservedByKeyframe(
                mapPoint, keyframe, feature);
            if (!UsableDescriptor(descriptor)) continue;
            RecordEntry entry;
            entry.feature_index = static_cast<uint32_t>(featureIndex);
            entry.descriptor = descriptor.clone();
            const auto indices = mapPoint->GetIndexInKeyFrame(keyframe);
            const int observedIndex = std::get<0>(indices) >= 0
                ? std::get<0>(indices) : std::get<1>(indices);
            if (observedIndex >= 0 &&
                observedIndex < static_cast<int>(keyframe->mvKeysUn.size()) &&
                observedIndex < keyframe->mDescriptors.rows) {
                const cv::KeyPoint& keypoint = keyframe->mvKeysUn[
                    static_cast<std::size_t>(observedIndex)];
                const int octave = keypoint.octave;
                if (octave >= 0 && octave < static_cast<int>(keyframe->mvInvLevelSigma2.size()) &&
                    std::isfinite(keypoint.pt.x) && std::isfinite(keypoint.pt.y) &&
                    keyframe->mvInvLevelSigma2[static_cast<std::size_t>(octave)] > 0.0f) {
                    entry.pixel = Eigen::Vector2f(keypoint.pt.x, keypoint.pt.y);
                    entry.octave = octave;
                    entry.inverse_sigma2 = keyframe->mvInvLevelSigma2[
                        static_cast<std::size_t>(octave)];
                    entry.has_geometry = true;
                }
            }
            entries.push_back(std::move(entry));
        }
        if (entries.size() < static_cast<std::size_t>(
                                 config.minimum_descriptors_per_keyframe)) {
            continue;
        }
        if (entries.size() > config.maximum_descriptors_per_keyframe) {
            std::vector<RecordEntry> sampled;
            sampled.reserve(config.maximum_descriptors_per_keyframe);
            for (std::size_t i = 0;
                 i < config.maximum_descriptors_per_keyframe; ++i) {
                const std::size_t source = (i * entries.size()) /
                    config.maximum_descriptors_per_keyframe;
                sampled.push_back(std::move(entries[
                    std::min(source, entries.size() - 1)]));
            }
            entries = std::move(sampled);
        }

        const Eigen::Vector3f center = keyframe->GetCameraCenter();
        if (!FinitePose(center) || !std::isfinite(keyframe->mTimeStamp) ||
            keyframe->mTimeStamp < 0.0) {
            continue;
        }
        VisualKeyframeRecord record;
        record.keyframe_id = static_cast<uint64_t>(keyframe->mnId);
        record.timestamp = keyframe->mTimeStamp;
        record.camera_center = center;
        record.camera_from_world = keyframe->GetPose().matrix();
        record.descriptors = cv::Mat(static_cast<int>(entries.size()),
                                     static_cast<int>(kDescriptorBytes), CV_8U);
        record.feature_indices.reserve(entries.size());
        const bool allGeometry = std::all_of(
            entries.begin(), entries.end(),
            [](const RecordEntry& entry) { return entry.has_geometry; });
        if (allGeometry) {
            record.pixels.reserve(entries.size());
            record.octaves.reserve(entries.size());
            record.inverse_sigma2.reserve(entries.size());
        }
        for (std::size_t row = 0; row < entries.size(); ++row) {
            entries[row].descriptor.copyTo(record.descriptors.row(
                static_cast<int>(row)));
            record.feature_indices.push_back(entries[row].feature_index);
            if (allGeometry) {
                record.pixels.push_back(entries[row].pixel);
                record.octaves.push_back(entries[row].octave);
                record.inverse_sigma2.push_back(entries[row].inverse_sigma2);
            }
        }
        records.push_back(std::move(record));
    }
    if (records.empty()) {
        return SetError(error, "no keyframe has enough exported landmarks");
    }
    return output->SetRecords(
        std::move(records), featureMap.Size(), error,
        featureMap.PrefixFingerprint(featureMap.Size()));
}

bool VisualKeyframeIndex::ExtendWithObservations(
    const VisualFeatureMap& featureMap,
    std::size_t preUpdateFeatureCount,
    const VisualFeatureObservationVector& observations,
    const VisualFeatureObservationAssociationVector& associations,
    const VisualKeyframeIndexConfig& requestedConfig,
    VisualKeyframeIndex* output,
    VisualKeyframeIndexExtensionReport* report,
    std::string* error,
    bool include_existing_only_views) const {
    VisualKeyframeIndexExtensionReport localReport;
    VisualKeyframeIndexExtensionReport& result = report ? *report : localReport;
    result = VisualKeyframeIndexExtensionReport();
    result.input_observations = observations.size();

    if (!output) return SetError(error, "output keyframe index is null");
    if (featureMap.Empty()) return SetError(error, "feature map is empty");
    if (observations.size() != associations.size()) {
        return SetError(error,
                        "observation association count does not match input");
    }
    if (preUpdateFeatureCount != mIndexedFeatureCount) {
        return SetError(
            error,
            "inherited keyframe index does not cover the complete pre-update map");
    }
    if (preUpdateFeatureCount > featureMap.Size()) {
        return SetError(error, "pre-update feature count exceeds updated map");
    }
    if (!CompatibleWithFeatureMap(featureMap)) {
        return SetError(error,
                        "updated map does not preserve the indexed feature prefix");
    }
    if (featureMap.Size() >
        static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        return SetError(error, "updated map exceeds keyframe index range");
    }

    VisualKeyframeIndexConfig config = requestedConfig;
    config.maximum_keyframes = std::max<std::size_t>(1,
                                                       config.maximum_keyframes);
    config.maximum_descriptors_per_keyframe = std::max<std::size_t>(
        1, config.maximum_descriptors_per_keyframe);
    config.minimum_descriptors_per_keyframe = std::max(
        1, config.minimum_descriptors_per_keyframe);
    result.appended_features = featureMap.Size() - preUpdateFeatureCount;

    struct FrameKey {
        uint32_t source_id = 0;
        int frame_index = -1;
        double timestamp_key = -1.0;

        bool operator<(const FrameKey& other) const {
            if (source_id != other.source_id) {
                return source_id < other.source_id;
            }
            if (frame_index != other.frame_index) {
                return frame_index < other.frame_index;
            }
            return timestamp_key < other.timestamp_key;
        }
    };
    struct FrameEntry {
        std::size_t feature_index = kInvalidVisualFeatureIndex;
        std::size_t observation_index = 0;
        int descriptor_distance = std::numeric_limits<int>::max();
    };
    struct FrameData {
        double timestamp = -1.0;
        double center_x = 0.0;
        double center_y = 0.0;
        double center_z = 0.0;
        std::size_t center_samples = 0;
        Eigen::Matrix3f map_from_camera_rotation = Eigen::Matrix3f::Identity();
        bool has_camera_rotation = false;
        std::map<std::size_t, FrameEntry> entries;
    };

    std::map<FrameKey, FrameData> frames;
    for (std::size_t observationIndex = 0;
         observationIndex < observations.size(); ++observationIndex) {
        const std::size_t featureIndex = associations[observationIndex];
        if (featureIndex == kInvalidVisualFeatureIndex) continue;
        ++result.associated_observations;
        const VisualFeatureObservation& observation =
            observations[observationIndex];
        if (featureIndex >= featureMap.Size() ||
            !UsableDescriptor(observation.descriptor) ||
            !observation.has_camera_center ||
            !observation.camera_center.allFinite() ||
            !std::isfinite(observation.timestamp) ||
            observation.timestamp < 0.0) {
            ++result.invalid_associations;
            continue;
        }

        FrameKey key;
        key.source_id = observation.source_id;
        key.frame_index = observation.frame_index;
        key.timestamp_key = observation.frame_index >= 0
            ? -1.0 : observation.timestamp;
        FrameData& frame = frames[key];
        if (frame.center_samples == 0) frame.timestamp = observation.timestamp;
        frame.center_x += observation.camera_center.x();
        frame.center_y += observation.camera_center.y();
        frame.center_z += observation.camera_center.z();
        ++frame.center_samples;
        if (observation.has_projection_geometry &&
            observation.map_from_camera_rotation.allFinite()) {
            if (!frame.has_camera_rotation) {
                frame.map_from_camera_rotation =
                    observation.map_from_camera_rotation;
                frame.has_camera_rotation = true;
            } else if ((frame.map_from_camera_rotation -
                        observation.map_from_camera_rotation).norm() > 1.0e-3f) {
                frame.has_camera_rotation = false;
            }
        }

        const cv::Mat observedDescriptor =
            NormalizeDescriptor(observation.descriptor);
        const cv::Mat mapDescriptor = NormalizeDescriptor(
            featureMap.Features()[featureIndex].descriptor);
        if (observedDescriptor.empty() || mapDescriptor.empty()) {
            ++result.invalid_associations;
            continue;
        }
        const int distance = static_cast<int>(std::lround(cv::norm(
            observedDescriptor, mapDescriptor, cv::NORM_HAMMING)));
        const auto found = frame.entries.find(featureIndex);
        if (found == frame.entries.end()) {
            FrameEntry entry;
            entry.feature_index = featureIndex;
            entry.observation_index = observationIndex;
            entry.descriptor_distance = distance;
            frame.entries.emplace(featureIndex, entry);
        } else {
            ++result.duplicate_frame_landmarks;
            if (distance < found->second.descriptor_distance) {
                found->second.observation_index = observationIndex;
                found->second.descriptor_distance = distance;
            }
        }
    }

    VisualKeyframeRecordVector candidateRecords;
    std::vector<std::vector<std::size_t>> candidateAppendedFeatures;
    std::vector<std::size_t> candidateFrameOrdinals;
    std::size_t frameOrdinal = 0;
    std::size_t candidateFrameCount = 0;
    for (const auto& frameItem : frames) {
        const FrameData& frame = frameItem.second;
        std::vector<FrameEntry> oldEntries;
        std::vector<FrameEntry> appendedEntries;
        oldEntries.reserve(frame.entries.size());
        appendedEntries.reserve(frame.entries.size());
        for (const auto& entryItem : frame.entries) {
            if (entryItem.first >= preUpdateFeatureCount) {
                appendedEntries.push_back(entryItem.second);
            } else {
                oldEntries.push_back(entryItem.second);
            }
        }
        if (appendedEntries.empty() && include_existing_only_views &&
            oldEntries.size() >= static_cast<std::size_t>(config.minimum_descriptors_per_keyframe)) {
            // Independently verified appearance observations are real route
            // measurements even when this scan adds no 3-D landmarks.
            appendedEntries = std::move(oldEntries);
            oldEntries.clear();
        }
        if (appendedEntries.empty() || frame.center_samples == 0) {
            if (include_existing_only_views && frame.center_samples > 0)
                ++result.insufficient_descriptor_frames;
            ++frameOrdinal;
            continue;
        }
        ++candidateFrameCount;

        // An extension record is useful even when it contains only one newly
        // appended landmark. The ordinary reference-map builder still applies
        // minimum_descriptors_per_keyframe; applying that threshold here would
        // discard real route evidence for sparsely observed new landmarks.
        // If one frame contains more appended landmarks than fit in a record,
        // keep every appended landmark by emitting several records with the
        // same timestamp and camera centre. Old-map descriptors only fill the
        // space left after the appended suffix has been represented.
        const std::size_t limit = config.maximum_descriptors_per_keyframe;
        const double inverseSamples =
            1.0 / static_cast<double>(frame.center_samples);
        const Eigen::Vector3f cameraCenter(
            static_cast<float>(frame.center_x * inverseSamples),
            static_cast<float>(frame.center_y * inverseSamples),
            static_cast<float>(frame.center_z * inverseSamples));

        std::size_t appendedOffset = 0;
        std::size_t chunkOrdinal = 0;
        while (appendedOffset < appendedEntries.size()) {
            const std::size_t appendedCount = std::min(
                limit, appendedEntries.size() - appendedOffset);
            std::vector<FrameEntry> selected;
            selected.reserve(limit);
            selected.insert(
                selected.end(), appendedEntries.begin() + appendedOffset,
                appendedEntries.begin() + appendedOffset + appendedCount);

            const std::size_t oldCount = std::min(
                limit - selected.size(), oldEntries.size());
            if (oldCount == oldEntries.size()) {
                selected.insert(selected.end(), oldEntries.begin(),
                                oldEntries.end());
            } else if (oldCount > 0) {
                const std::size_t offset =
                    (frameOrdinal + chunkOrdinal) % oldEntries.size();
                for (std::size_t sample = 0; sample < oldCount; ++sample) {
                    const std::size_t base =
                        (sample * oldEntries.size()) / oldCount;
                    selected.push_back(
                        oldEntries[(base + offset) % oldEntries.size()]);
                }
            }
            std::sort(selected.begin(), selected.end(),
                      [](const FrameEntry& left, const FrameEntry& right) {
                          return left.feature_index < right.feature_index;
                      });

            VisualKeyframeRecord record;
            record.timestamp = frame.timestamp;
            record.camera_center = cameraCenter;
            record.camera_from_world = Eigen::Matrix4f::Identity();
            record.camera_from_world.block<3, 1>(0, 3) = -cameraCenter;
            record.descriptors = cv::Mat(
                static_cast<int>(selected.size()),
                static_cast<int>(kDescriptorBytes), CV_8U);
            record.feature_indices.reserve(selected.size());
            const bool allGeometry = std::all_of(
                selected.begin(), selected.end(), [&](const FrameEntry& entry) {
                    const auto& observation = observations[entry.observation_index];
                    return observation.pixel.allFinite() &&
                        observation.octave >= 0 && observation.octave <= 30 &&
                        std::isfinite(observation.inverse_sigma2) &&
                        observation.inverse_sigma2 > 0.0f &&
                        observation.has_projection_geometry &&
                        observation.map_from_camera_rotation.allFinite();
                });
            const bool hasPose = allGeometry && frame.has_camera_rotation;
            if (hasPose) {
                const Eigen::Matrix3f cameraFromWorld =
                    frame.map_from_camera_rotation.transpose();
                record.camera_from_world.block<3, 3>(0, 0) = cameraFromWorld;
                record.camera_from_world.block<3, 1>(0, 3) =
                    -cameraFromWorld * cameraCenter;
            }
            if (hasPose) {
                record.pixels.reserve(selected.size());
                record.octaves.reserve(selected.size());
                record.inverse_sigma2.reserve(selected.size());
            }
            std::vector<std::size_t> covered;
            covered.reserve(appendedCount);
            for (std::size_t row = 0; row < selected.size(); ++row) {
                const FrameEntry& entry = selected[row];
                NormalizeDescriptor(
                    observations[entry.observation_index].descriptor)
                    .copyTo(record.descriptors.row(static_cast<int>(row)));
                record.feature_indices.push_back(
                    static_cast<uint32_t>(entry.feature_index));
                if (hasPose) {
                    const auto& observation = observations[entry.observation_index];
                    record.pixels.push_back(observation.pixel);
                    record.octaves.push_back(observation.octave);
                    record.inverse_sigma2.push_back(observation.inverse_sigma2);
                    ++result.multiview_observations_added;
                }
                if (entry.feature_index >= preUpdateFeatureCount) {
                    covered.push_back(entry.feature_index);
                }
            }
            candidateRecords.push_back(std::move(record));
            candidateAppendedFeatures.push_back(std::move(covered));
            candidateFrameOrdinals.push_back(frameOrdinal);
            appendedOffset += appendedCount;
            ++chunkOrdinal;
        }
        ++frameOrdinal;
    }
    result.candidate_frames = candidateFrameCount;
    result.candidate_records = candidateRecords.size();
    result.split_records = candidateRecords.size() - candidateFrameCount;
    if (config.merge_duplicate_query_views) {
        VisualKeyframeRecordVector compact;
        std::vector<std::vector<std::size_t>> compactFeatures;
        std::vector<std::size_t> compactOrdinals;
        for (std::size_t i=0; i<candidateRecords.size(); ++i) {
            const auto& proposed = candidateRecords[i];
            const auto redundant = [&](const VisualKeyframeRecord& retained) {
                if ((proposed.camera_center-retained.camera_center).norm() > 0.05f) return false;
                std::size_t equal = 0;
                std::unordered_map<uint32_t,int> retainedRows;
                for (std::size_t row=0; row<retained.feature_indices.size(); ++row)
                    retainedRows.emplace(retained.feature_indices[row],static_cast<int>(row));
                for (std::size_t row=0; row<proposed.feature_indices.size(); ++row) {
                    const auto found = retainedRows.find(proposed.feature_indices[row]);
                    if (found == retainedRows.end()) {
                        if (proposed.feature_indices[row] >= preUpdateFeatureCount) return false;
                        continue;
                    }
                    if (cv::norm(proposed.descriptors.row(static_cast<int>(row)),
                                 retained.descriptors.row(found->second),cv::NORM_HAMMING) <= 8) ++equal;
                }
                return equal >= (9*proposed.feature_indices.size()+9)/10;
            };
            if (std::any_of(mRecords.begin(),mRecords.end(),redundant) ||
                std::any_of(compact.begin(),compact.end(),redundant)) continue;
            compact.push_back(proposed);
            compactFeatures.push_back(candidateAppendedFeatures[i]);
            compactOrdinals.push_back(candidateFrameOrdinals[i]);
        }
        candidateRecords = std::move(compact);
        candidateAppendedFeatures = std::move(compactFeatures);
        candidateFrameOrdinals = std::move(compactOrdinals);
        result.candidate_records = candidateRecords.size();
    }

    const auto PreserveCompatibleIndex = [&]() {
        VisualKeyframeRecordVector copiedRecords = mRecords;
        if (!output->SetRecords(
                std::move(copiedRecords), featureMap.Size(), error,
                featureMap.PrefixFingerprint(featureMap.Size()),
                mReferenceFeatureCount)) {
            return false;
        }
        result.full_suffix_indexed = true;
        if (error) error->clear();
        return true;
    };
    if (result.appended_features == 0 && !include_existing_only_views) {
        return PreserveCompatibleIndex();
    }
    const std::size_t maximumRecords = std::min<std::size_t>(kMaximumRecords,
        config.allow_query_capacity_growth
            ? std::max(config.maximum_keyframes, config.maximum_query_keyframes)
            : config.maximum_keyframes);
    if (mRecords.size() >= maximumRecords) {
        result.capacity_dropped_frames = candidateFrameCount;
        result.capacity_dropped_records = candidateRecords.size();
        // Appearance learning preserves the indexed XYZ/canonical prefix.
        // Additional retrieval records are useful, but their capacity must
        // not prevent saving a verified bank-only map generation.
        if (result.appended_features == 0 && include_existing_only_views)
            return PreserveCompatibleIndex();
        return SetError(error,
                        "keyframe capacity leaves no room for query records");
    }
    if (candidateRecords.empty()) {
        // A few reliable appearance landmarks can survive the three-view
        // audit while each frame has too few entries for a useful record.
        // Keep the inherited compatible sidecar and the diagnostic counts;
        // new 3-D landmarks still require full suffix coverage below.
        if (result.appended_features == 0 && include_existing_only_views)
            return PreserveCompatibleIndex();
        return SetError(error,
                        "no query frame has enough associated descriptors");
    }

    const std::size_t availableRecords = std::min<std::size_t>(
        maximumRecords - mRecords.size(),
        static_cast<std::size_t>(kMaximumRecords) - mRecords.size());
    std::vector<std::size_t> selectedRecords;
    selectedRecords.reserve(std::min(availableRecords,
                                     candidateRecords.size()));
    if (candidateRecords.size() <= availableRecords) {
        for (std::size_t index = 0; index < candidateRecords.size(); ++index) {
            selectedRecords.push_back(index);
        }
    } else {
        std::vector<unsigned char> selected(candidateRecords.size(), 0);
        std::vector<unsigned char> covered(result.appended_features, 0);
        while (selectedRecords.size() < availableRecords) {
            std::size_t best = candidateRecords.size();
            std::size_t bestGain = 0;
            for (std::size_t candidate = 0;
                 candidate < candidateRecords.size(); ++candidate) {
                if (selected[candidate]) continue;
                std::size_t gain = 0;
                for (const std::size_t featureIndex :
                     candidateAppendedFeatures[candidate]) {
                    const std::size_t suffixIndex =
                        featureIndex - preUpdateFeatureCount;
                    if (suffixIndex < covered.size() && !covered[suffixIndex]) {
                        ++gain;
                    }
                }
                if (gain > bestGain) {
                    bestGain = gain;
                    best = candidate;
                }
            }
            if (best == candidateRecords.size() || bestGain == 0) break;
            selected[best] = 1;
            selectedRecords.push_back(best);
            for (const std::size_t featureIndex :
                 candidateAppendedFeatures[best]) {
                const std::size_t suffixIndex =
                    featureIndex - preUpdateFeatureCount;
                if (suffixIndex < covered.size()) covered[suffixIndex] = 1;
            }
        }
        if (selectedRecords.size() < availableRecords) {
            std::vector<std::size_t> remaining;
            for (std::size_t candidate = 0;
                 candidate < candidateRecords.size(); ++candidate) {
                if (!selected[candidate]) remaining.push_back(candidate);
            }
            const std::size_t needed = std::min(
                availableRecords - selectedRecords.size(), remaining.size());
            for (std::size_t sample = 0; sample < needed; ++sample) {
                const std::size_t position =
                    (sample * remaining.size()) / needed;
                selectedRecords.push_back(remaining[position]);
            }
        }
        std::sort(selectedRecords.begin(), selectedRecords.end());
        selectedRecords.erase(std::unique(selectedRecords.begin(),
                                          selectedRecords.end()),
                              selectedRecords.end());
    }
    std::vector<unsigned char> selectedRecord(candidateRecords.size(), 0);
    for (const std::size_t recordIndex : selectedRecords) {
        selectedRecord[recordIndex] = 1;
    }
    std::set<std::size_t> droppedFrames;
    for (std::size_t recordIndex = 0;
         recordIndex < candidateRecords.size(); ++recordIndex) {
        if (!selectedRecord[recordIndex]) {
            droppedFrames.insert(candidateFrameOrdinals[recordIndex]);
        }
    }
    result.capacity_dropped_frames = droppedFrames.size();
    result.capacity_dropped_records =
        candidateRecords.size() - selectedRecords.size();

    std::vector<unsigned char> suffixCovered(result.appended_features, 0);
    for (const std::size_t recordIndex : selectedRecords) {
        for (const std::size_t featureIndex :
             candidateAppendedFeatures[recordIndex]) {
            const std::size_t suffixIndex =
                featureIndex - preUpdateFeatureCount;
            if (suffixIndex < suffixCovered.size()) {
                suffixCovered[suffixIndex] = 1;
            }
        }
    }
    result.appended_features_covered = static_cast<std::size_t>(
        std::count(suffixCovered.begin(), suffixCovered.end(),
                   static_cast<unsigned char>(1)));
    if (result.appended_features_covered != result.appended_features) {
        return SetError(
            error,
            "retained query records do not cover every appended feature");
    }

    uint64_t maximumKeyframeId = 0;
    for (const VisualKeyframeRecord& record : mRecords) {
        maximumKeyframeId = std::max(maximumKeyframeId, record.keyframe_id);
    }
    if (!selectedRecords.empty() &&
        maximumKeyframeId > std::numeric_limits<uint64_t>::max() -
                                selectedRecords.size()) {
        return SetError(error, "query keyframe identifier range is exhausted");
    }
    VisualKeyframeRecordVector records = mRecords;
    records.reserve(records.size() + selectedRecords.size());
    for (const std::size_t recordIndex : selectedRecords) {
        VisualKeyframeRecord record = candidateRecords[recordIndex];
        record.keyframe_id = ++maximumKeyframeId;
        result.descriptor_references_added +=
            static_cast<std::size_t>(record.descriptors.rows);
        records.push_back(std::move(record));
    }
    result.records_added = selectedRecords.size();
    if (!output->SetRecords(
            std::move(records), featureMap.Size(), error,
            featureMap.PrefixFingerprint(featureMap.Size()),
            mReferenceFeatureCount)) {
        return false;
    }
    result.full_suffix_indexed = true;
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::Save(const std::string& path,
                               std::string* error) const {
    if (mRecords.empty()) return SetError(error, "cannot save an empty keyframe index");
    if (mRecords.size() > kMaximumRecords) {
        return SetError(error, "keyframe index is too large");
    }
    uint64_t descriptorCount = 0;
    for (const VisualKeyframeRecord& record : mRecords) {
        if (!ValidateRecord(record, error)) return false;
        descriptorCount += static_cast<uint64_t>(record.descriptors.rows);
        if (descriptorCount > kMaximumDescriptors) {
            return SetError(error, "keyframe index has too many descriptors");
        }
    }
    std::ofstream stream(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!stream.is_open()) {
        return SetError(error, "cannot open keyframe index for writing: " + path);
    }
    stream.write(kMagic, sizeof(kMagic));
    const uint32_t recordCount = static_cast<uint32_t>(mRecords.size());
    const uint64_t featureCount = static_cast<uint64_t>(mIndexedFeatureCount);
    const uint64_t referenceFeatureCount =
        static_cast<uint64_t>(mReferenceFeatureCount);
    if (!stream.good() || !WriteValue(stream, kVersion) ||
        !WriteValue(stream, featureCount) ||
        !WriteValue(stream, mFeatureFingerprint) ||
        !WriteValue(stream, referenceFeatureCount) ||
        !WriteValue(stream, recordCount)) {
        return SetError(error, "failed while writing keyframe index header");
    }
    for (const VisualKeyframeRecord& record : mRecords) {
        const uint32_t count = static_cast<uint32_t>(record.descriptors.rows);
        const bool recordHasGraph =
            record.pixels.size() == count && record.octaves.size() == count &&
            record.inverse_sigma2.size() == count;
        const uint8_t graph = recordHasGraph ? 1 : 0;
        if (!WriteValue(stream, record.keyframe_id) ||
            !WriteValue(stream, record.timestamp) ||
            !WriteValue(stream, record.camera_center.x()) ||
            !WriteValue(stream, record.camera_center.y()) ||
            !WriteValue(stream, record.camera_center.z()) ||
            !WriteValue(stream, graph)) {
            return SetError(error, "failed while writing keyframe record header");
        }
        if (recordHasGraph) {
            for (int row = 0; row < 4; ++row)
                for (int column = 0; column < 4; ++column)
                    if (!WriteValue(stream, record.camera_from_world(row, column)))
                        return SetError(error, "failed while writing keyframe pose");
        }
        if (!WriteValue(stream, count)) {
            return SetError(error, "failed while writing keyframe record header");
        }
        for (int row = 0; row < record.descriptors.rows; ++row) {
            stream.write(reinterpret_cast<const char*>(
                             record.descriptors.ptr<unsigned char>(row)),
                         kDescriptorBytes);
            const uint32_t featureIndex = record.feature_indices[
                static_cast<std::size_t>(row)];
            if (!stream.good() || !WriteValue(stream, featureIndex)) {
                return SetError(error, "failed while writing keyframe descriptor");
            }
            if (recordHasGraph &&
                (!WriteValue(stream, record.pixels[static_cast<std::size_t>(row)].x()) ||
                 !WriteValue(stream, record.pixels[static_cast<std::size_t>(row)].y()) ||
                 !WriteValue(stream, record.octaves[static_cast<std::size_t>(row)]) ||
                 !WriteValue(stream, record.inverse_sigma2[static_cast<std::size_t>(row)]))) {
                return SetError(error, "failed while writing keyframe observation geometry");
            }
        }
    }
    stream.flush();
    if (!stream.good()) return SetError(error, "failed while flushing keyframe index");
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::SaveAtomic(const std::string& path,
                                     std::string* error) const {
    if (path.empty()) return SetError(error, "keyframe index path is empty");
    static unsigned long long serial = 0;
    const long long now = static_cast<long long>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const std::string temporaryPath = path + ".tmp." + std::to_string(now) +
        "." + std::to_string(++serial);
    std::string saveError;
    if (!Save(temporaryPath, &saveError)) {
        std::remove(temporaryPath.c_str());
        return SetError(error, saveError);
    }
    if (std::rename(temporaryPath.c_str(), path.c_str()) != 0) {
        std::remove(temporaryPath.c_str());
        return SetError(error, "cannot atomically commit keyframe index: " + path);
    }
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::RefreshFeatureFingerprint(
    const VisualFeatureMap& featureMap, std::string* error,
    bool requireExistingMatch) {
    if (mRecords.empty() || mIndexedFeatureCount == 0) {
        return SetError(error, "cannot refresh an empty keyframe index");
    }
    if (mIndexedFeatureCount > featureMap.Size()) {
        return SetError(error, "updated feature map is shorter than index prefix");
    }
    const uint64_t fingerprint =
        featureMap.PrefixFingerprint(mIndexedFeatureCount);
    if (requireExistingMatch && mFeatureFingerprint != 0 &&
        fingerprint != mFeatureFingerprint) {
        return SetError(
            error,
            "feature-map prefix changed; refusing to rebind stale sidecar");
    }
    mFeatureFingerprint = fingerprint;
    if (mFeatureFingerprint == 0) {
        return SetError(error, "updated feature-map fingerprint is invalid");
    }
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::Load(const std::string& path,
                               VisualKeyframeIndex* output,
                               std::string* error) {
    if (!output) return SetError(error, "output keyframe index is null");
    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream.is_open()) {
        return SetError(error, "cannot open keyframe index: " + path);
    }
    char magic[sizeof(kMagic)] = {};
    stream.read(magic, sizeof(magic));
    if (!stream.good() || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        return SetError(error, "invalid keyframe index magic");
    }
    uint32_t version = 0;
    uint64_t featureCount = 0;
    uint64_t featureFingerprint = 0;
    uint64_t referenceFeatureCount = 0;
    uint32_t recordCount = 0;
    if (!ReadValue(stream, &version) || !ReadValue(stream, &featureCount)) {
        return SetError(error, "truncated keyframe index header");
    }
    if (version == 1) {
        if (!ReadValue(stream, &recordCount)) {
            return SetError(error, "truncated keyframe index header");
        }
        referenceFeatureCount = featureCount;
    } else if (version == 2) {
        if (!ReadValue(stream, &featureFingerprint) ||
            !ReadValue(stream, &recordCount)) {
            return SetError(error, "truncated keyframe index header");
        }
        referenceFeatureCount = featureCount;
    } else if (version == 3) {
        if (!ReadValue(stream, &featureFingerprint) ||
            !ReadValue(stream, &referenceFeatureCount) ||
            !ReadValue(stream, &recordCount)) {
            return SetError(error, "truncated keyframe index header");
        }
    } else if (version == kVersion) {
        if (!ReadValue(stream, &featureFingerprint) ||
            !ReadValue(stream, &referenceFeatureCount) ||
            !ReadValue(stream, &recordCount)) {
            return SetError(error, "truncated keyframe index header");
        }
    } else {
        return SetError(error, "unsupported keyframe index version");
    }
    if (recordCount == 0 || recordCount > kMaximumRecords ||
        featureCount == 0 || referenceFeatureCount == 0 ||
        referenceFeatureCount > featureCount ||
        referenceFeatureCount >
            static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return SetError(error, "invalid keyframe index header");
    }
    VisualKeyframeRecordVector records;
    records.reserve(recordCount);
    uint64_t descriptorCount = 0;
    for (uint32_t index = 0; index < recordCount; ++index) {
        VisualKeyframeRecord record;
        uint32_t count = 0;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        uint8_t graph = 0;
        if (!ReadValue(stream, &record.keyframe_id) ||
            !ReadValue(stream, &record.timestamp) || !ReadValue(stream, &x) ||
            !ReadValue(stream, &y) || !ReadValue(stream, &z) ||
            (version >= kVersion && !ReadValue(stream, &graph))) {
            return SetError(error, "truncated keyframe record header");
        }
        if (version >= kVersion && graph > 1)
            return SetError(error, "invalid keyframe observation graph flag");
        if (version >= kVersion && graph) {
            for (int row = 0; row < 4; ++row)
                for (int column = 0; column < 4; ++column)
                    if (!ReadValue(stream, &record.camera_from_world(row, column)))
                        return SetError(error, "truncated keyframe pose");
            record.pixels.reserve(count);
            record.octaves.reserve(count);
            record.inverse_sigma2.reserve(count);
        }
        if (!ReadValue(stream, &count)) {
            return SetError(error, "truncated keyframe record header");
        }
        if (count == 0 || count > kMaximumDescriptors ||
            descriptorCount + count > kMaximumDescriptors) {
            return SetError(error, "invalid keyframe descriptor count");
        }
        descriptorCount += count;
        record.camera_center = Eigen::Vector3f(x, y, z);
        record.descriptors = cv::Mat(static_cast<int>(count),
                                     static_cast<int>(kDescriptorBytes), CV_8U);
        record.feature_indices.reserve(count);
        for (uint32_t row = 0; row < count; ++row) {
            stream.read(reinterpret_cast<char*>(record.descriptors.ptr<unsigned char>(
                                static_cast<int>(row))),
                        kDescriptorBytes);
            uint32_t featureIndex = 0;
            if (!stream.good() || !ReadValue(stream, &featureIndex) ||
                static_cast<uint64_t>(featureIndex) >= featureCount) {
                return SetError(error, "invalid keyframe feature index");
            }
            record.feature_indices.push_back(featureIndex);
            if (version >= kVersion && graph) {
                float px = 0.0f, py = 0.0f, inverseSigma2 = 0.0f;
                int octave = -1;
                if (!ReadValue(stream, &px) || !ReadValue(stream, &py) ||
                    !ReadValue(stream, &octave) || !ReadValue(stream, &inverseSigma2))
                    return SetError(error, "truncated keyframe observation geometry");
                record.pixels.emplace_back(px, py);
                record.octaves.push_back(octave);
                record.inverse_sigma2.push_back(inverseSigma2);
            }
        }
        if (!ValidateRecord(record, error)) return false;
        records.push_back(std::move(record));
    }
    if (!output->SetRecords(std::move(records),
                            static_cast<std::size_t>(featureCount), error,
                            featureFingerprint,
                            static_cast<std::size_t>(referenceFeatureCount))) {
        return false;
    }
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::TransformPositions(
    float scale,
    const Eigen::Matrix3f& rotation,
    const Eigen::Vector3f& translation,
    std::string* error) {
    if (!std::isfinite(scale) || scale <= 0.0f || !rotation.allFinite() ||
        !translation.allFinite()) {
        return SetError(error, "invalid keyframe similarity transform");
    }
    const float determinant = rotation.determinant();
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    if (!std::isfinite(determinant) || std::abs(determinant - 1.0f) > 0.05f ||
        orthogonality > 0.08f) {
        return SetError(error, "keyframe similarity rotation is invalid");
    }
    for (VisualKeyframeRecord& record : mRecords) {
        record.camera_center = scale * rotation * record.camera_center +
            translation;
        if (!record.camera_center.allFinite()) {
            return SetError(error, "keyframe transform produced non-finite pose");
        }
    }
    if (error) error->clear();
    return true;
}

bool VisualKeyframeIndex::CompatibleWithFeatureMap(
    const VisualFeatureMap& featureMap) const {
    if (!CompatibleWithFeatureCount(featureMap.Size())) return false;
    // Version-1 sidecars predate fingerprints. Loading them is supported for
    // diagnostics, but enabling them would silently pair feature indices with
    // a different rebuilt map. Require a version-2 fingerprint for use.
    if (mFeatureFingerprint == 0) return false;
    return featureMap.PrefixFingerprint(mIndexedFeatureCount) ==
        mFeatureFingerprint;
}

void VisualKeyframeIndex::RebuildFlattened() const {
    if (mFlattenedValid) return;
    mFlattenedDescriptors.release();
    mFlattenedMetadata.clear();
    mCoarseIndex.reset();

    // Collapse exact repeated landmark/descriptor references in memory while
    // retaining distinct view-specific descriptors. Each flattened row keeps
    // the keyframes that contain the landmark; the final bank check decides
    // whether that appearance is valid for the current query.
    std::map<std::pair<uint32_t, std::string>, std::size_t>
        rowByFeatureDescriptor;
    std::map<uint32_t, std::vector<int>> recordsByFeature;
    std::map<uint32_t, std::vector<std::size_t>> metadataRowsByFeature;
    std::vector<cv::Mat> descriptorRows;
    descriptorRows.reserve(StoredDescriptorReferences());
    for (std::size_t recordIndex = 0; recordIndex < mRecords.size();
         ++recordIndex) {
        const VisualKeyframeRecord& record = mRecords[recordIndex];
        if (record.descriptors.type() != CV_8U || record.descriptors.cols != 32 ||
            record.descriptors.rows <= 0 ||
            record.descriptors.rows !=
                static_cast<int>(record.feature_indices.size())) {
            continue;
        }
        for (int row = 0; row < record.descriptors.rows; ++row) {
            const uint32_t featureIndex = record.feature_indices[
                static_cast<std::size_t>(row)];
            const cv::Mat descriptor = record.descriptors.row(row);
            const std::string descriptorKey(
                reinterpret_cast<const char*>(descriptor.ptr<unsigned char>(0)),
                descriptor.total());
            std::vector<int>& featureRecords = recordsByFeature[featureIndex];
            if (featureRecords.empty() || featureRecords.back() !=
                                             static_cast<int>(recordIndex)) {
                featureRecords.push_back(static_cast<int>(recordIndex));
            }
            const auto inserted = rowByFeatureDescriptor.emplace(
                std::make_pair(featureIndex, descriptorKey),
                mFlattenedMetadata.size());
            if (inserted.second) {
                FlatDescriptorMetadata metadata;
                metadata.feature_index = static_cast<int>(featureIndex);
                metadata.record_indices = featureRecords;
                mFlattenedMetadata.push_back(std::move(metadata));
                descriptorRows.push_back(record.descriptors.row(row));
                metadataRowsByFeature[featureIndex].push_back(
                    inserted.first->second);
            }
            // Every appearance of this landmark is a valid proposal for every
            // record that contains the landmark. The bank match is validated
            // again by the caller before pose support is counted, so this
            // preserves cross-keyframe consensus when views use different rows.
            const auto metadataRows = metadataRowsByFeature.find(featureIndex);
            if (metadataRows != metadataRowsByFeature.end()) {
                for (const std::size_t metadataIndex : metadataRows->second) {
                    if (metadataIndex < mFlattenedMetadata.size()) {
                        mFlattenedMetadata[metadataIndex].record_indices =
                            featureRecords;
                    }
                }
            }
        }
    }
    if (descriptorRows.empty()) {
        mFlattenedDescriptors.release();
        mFlattenedMetadata.clear();
        mFlattenedValid = true;
        return;
    }
    mFlattenedDescriptors = cv::Mat(
        static_cast<int>(descriptorRows.size()), 32, CV_8U);
    for (std::size_t row = 0; row < descriptorRows.size(); ++row) {
        descriptorRows[row].copyTo(mFlattenedDescriptors.row(
            static_cast<int>(row)));
    }
    // Build the approximate inverted index only after the flattened matrix is
    // complete. It is intentionally best-effort: a small map, unsupported
    // FLANN backend, or allocation failure leaves the portable sidecar fully
    // usable through the existing flat BF path.
    VisualDescriptorIndexConfig coarseConfig;
    // RetrieveCandidates supplies the per-run neighbour limit. Keep the
    // runtime index capable of honoring the full public range instead of
    // silently clipping configurable values above the default of 32.
    coarseConfig.search_neighbours = 256;
    std::string coarseError;
    mCoarseIndex.reset(new VisualDescriptorIndex());
    if (!mCoarseIndex->Build(mFlattenedDescriptors, coarseConfig,
                             &coarseError)) {
        mCoarseIndex.reset();
    }
    mFlattenedValid = true;
}

std::size_t VisualKeyframeIndex::StoredDescriptorReferences() const {
    std::size_t count = 0;
    for (const VisualKeyframeRecord& record : mRecords) {
        if (record.descriptors.rows > 0) {
            count += static_cast<std::size_t>(record.descriptors.rows);
        }
    }
    return count;
}

void VisualKeyframeIndex::RebuildAppended(
    const VisualFeatureMap& featureMap) const {
    if (mAppendedCacheFeatureCount == featureMap.Size()) return;
    mAppendedCacheFeatureCount = featureMap.Size();
    mAppendedDescriptors.release();
    mAppendedFeatureIndices.clear();
    if (featureMap.Size() <= mReferenceFeatureCount) return;

    std::vector<cv::Mat> rows;
    rows.reserve(featureMap.Size() - mReferenceFeatureCount);
    mAppendedFeatureIndices.reserve(
        featureMap.Size() - mReferenceFeatureCount);
    for (std::size_t index = mReferenceFeatureCount;
         index < featureMap.Size(); ++index) {
        const VisualFeature& feature = featureMap.Features()[index];
        std::vector<cv::Mat> bank = feature.descriptors;
        if (bank.empty() && !feature.descriptor.empty()) {
            bank.push_back(feature.descriptor);
        }
        for (const cv::Mat& raw : bank) {
            const cv::Mat descriptor = raw.reshape(1, 1);
            if (!UsableDescriptor(descriptor)) continue;
            rows.push_back(descriptor);
            mAppendedFeatureIndices.push_back(static_cast<int>(index));
        }
    }
    if (rows.empty()) return;
    mAppendedDescriptors = cv::Mat(
        static_cast<int>(rows.size()), static_cast<int>(kDescriptorBytes),
        CV_8U);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        rows[row].copyTo(mAppendedDescriptors.row(static_cast<int>(row)));
    }
}

std::size_t VisualKeyframeIndex::UniqueDescriptorCount() const {
    RebuildFlattened();
    return mFlattenedMetadata.size();
}

std::vector<int> VisualKeyframeIndex::RetrieveCandidates(
    const cv::Mat& queryDescriptors,
    const VisualFeatureMap& featureMap,
    const VisualKeyframeIndexConfig& requestedConfig,
    VisualKeyframeRetrievalResult* result) const {
    VisualKeyframeRetrievalResult localResult;
    VisualKeyframeRetrievalResult& output = result ? *result : localResult;
    output = VisualKeyframeRetrievalResult();
    output.attempted = true;
    std::vector<int> candidates;
    if (queryDescriptors.empty() || queryDescriptors.type() != CV_8U ||
        queryDescriptors.cols != static_cast<int>(kDescriptorBytes) ||
        featureMap.Empty() || mRecords.empty()) {
        return candidates;
    }
    VisualKeyframeIndexConfig config = requestedConfig;
    config.top_keyframes = std::max(1, config.top_keyframes);
    config.top_k_per_query = std::max(1, std::min(32, config.top_k_per_query));
    config.maximum_hamming_distance = std::max(
        1, std::min(256, config.maximum_hamming_distance));
    config.maximum_candidates = std::max<std::size_t>(
        4, config.maximum_candidates);
    config.coarse_search_neighbours = std::max(
        1, std::min(256, config.coarse_search_neighbours));
    config.coarse_max_query_descriptors = std::max(
        0, std::min(20000, config.coarse_max_query_descriptors));
    config.coarse_max_candidates = std::max(4, config.coarse_max_candidates);

    const auto EligibleFeature = [&](std::size_t index) {
        if (index >= featureMap.Size()) return false;
        const auto& feature = featureMap.Features()[index];
        return feature.lifecycle != VisualFeatureLifecycleState::OBSOLETE &&
            feature.lifecycle != VisualFeatureLifecycleState::REPLACED &&
            (!config.exclude_unverified_appended_features ||
             index < mReferenceFeatureCount || feature.globally_verified);
    };

    RebuildFlattened();
    if (mFlattenedDescriptors.empty() || mFlattenedMetadata.empty()) return candidates;
    RebuildAppended(featureMap);
    output.keyframes_considered = static_cast<int>(mRecords.size());
    std::vector<unsigned char> routeRecords(mRecords.size(), 0);
    for (std::size_t recordIndex = 0; recordIndex < mRecords.size();
         ++recordIndex) {
        for (const uint32_t featureIndex :
             mRecords[recordIndex].feature_indices) {
            if (static_cast<std::size_t>(featureIndex) >=
                mReferenceFeatureCount) {
                routeRecords[recordIndex] = 1;
                ++output.route_records_considered;
                break;
            }
        }
    }
    std::vector<unsigned char> appendedConsidered(featureMap.Size(), 0);
    for (const FlatDescriptorMetadata& metadata : mFlattenedMetadata) {
        if (metadata.feature_index >= 0 &&
            static_cast<std::size_t>(metadata.feature_index) >=
                mReferenceFeatureCount &&
            static_cast<std::size_t>(metadata.feature_index) <
                featureMap.Size()) {
            appendedConsidered[static_cast<std::size_t>(
                metadata.feature_index)] = 1;
        }
    }
    for (const int featureIndex : mAppendedFeatureIndices) {
        if (featureIndex >= 0 &&
            static_cast<std::size_t>(featureIndex) >=
                mReferenceFeatureCount &&
            static_cast<std::size_t>(featureIndex) < featureMap.Size()) {
            appendedConsidered[static_cast<std::size_t>(featureIndex)] = 1;
        }
    }
    output.appended_landmarks_considered = static_cast<int>(std::min<
        std::size_t>(
            static_cast<std::size_t>(std::count(
                appendedConsidered.begin(), appendedConsidered.end(),
                static_cast<unsigned char>(1))),
            static_cast<std::size_t>(std::numeric_limits<int>::max())));

    cv::Mat retrievalDescriptors = queryDescriptors;
    if (config.coarse_max_query_descriptors > 0 &&
        queryDescriptors.rows > config.coarse_max_query_descriptors) {
        retrievalDescriptors = cv::Mat(config.coarse_max_query_descriptors,
                                       queryDescriptors.cols, CV_8U);
        for (int row = 0; row < retrievalDescriptors.rows; ++row) {
            const int source = std::min(
                queryDescriptors.rows - 1,
                (row * queryDescriptors.rows) /
                    retrievalDescriptors.rows);
            queryDescriptors.row(source).copyTo(retrievalDescriptors.row(row));
        }
    }
    output.query_descriptors_considered = retrievalDescriptors.rows;

    std::vector<std::vector<cv::DMatch>> nearest;
    bool coarseUsed = false;
    if (config.use_coarse_index && mCoarseIndex &&
        mCoarseIndex->Ready()) {
        output.coarse_index_attempted = true;
        std::size_t coarseRows = 0;
        const int neighbours = std::max(
            config.top_k_per_query, config.coarse_search_neighbours);
        coarseUsed = mCoarseIndex->KnnMatch(
            retrievalDescriptors, neighbours, &nearest, &coarseRows);
        if (coarseUsed) {
            output.coarse_index_used = true;
            std::unordered_set<int> uniqueRows;
            for (const std::vector<cv::DMatch>& row : nearest) {
                for (const cv::DMatch& match : row) {
                    if (match.trainIdx >= 0 &&
                        match.trainIdx < mFlattenedDescriptors.rows) {
                        uniqueRows.insert(match.trainIdx);
                    }
                }
            }
            output.coarse_index_candidate_rows = static_cast<int>(
                std::min<std::size_t>(uniqueRows.size(),
                                      static_cast<std::size_t>(
                                          std::numeric_limits<int>::max())));
        }
    }
    if (!coarseUsed) {
        try {
            cv::BFMatcher matcher(cv::NORM_HAMMING, false);
            matcher.knnMatch(retrievalDescriptors, mFlattenedDescriptors, nearest,
                             config.top_k_per_query);
        } catch (const cv::Exception&) {
            return candidates;
        }
    }

    struct Vote {
        int count = 0;
        float score = 0.0f;
    };
    std::vector<Vote> recordVotes(mRecords.size());
    std::vector<int> featureVotes(featureMap.Size(), 0);
    std::vector<float> featureScores(featureMap.Size(), 0.0f);
    std::vector<unsigned char> featureSelected(featureMap.Size(), 0);
    int votedDescriptors = 0;
    float bestScore = 0.0f;
    for (const std::vector<cv::DMatch>& row : nearest) {
        std::unordered_set<int> recordsSeen;
        std::unordered_set<int> featuresSeen;
        bool descriptorVoted = false;
        for (const cv::DMatch& match : row) {
            if (match.trainIdx < 0 ||
                match.trainIdx >= static_cast<int>(mFlattenedMetadata.size()) ||
                match.distance > config.maximum_hamming_distance) {
                continue;
            }
            const FlatDescriptorMetadata& metadata = mFlattenedMetadata[
                static_cast<std::size_t>(match.trainIdx)];
            if (metadata.feature_index < 0 ||
                metadata.feature_index >= static_cast<int>(featureMap.Size())) {
                continue;
            }
            if (!EligibleFeature(static_cast<std::size_t>(metadata.feature_index))) {
                continue;
            }
            const float matchScore = 1.0f /
                (1.0f + std::max(0.0f, match.distance));
            if (featuresSeen.insert(metadata.feature_index).second) {
                ++featureVotes[static_cast<std::size_t>(metadata.feature_index)];
                featureScores[static_cast<std::size_t>(metadata.feature_index)] +=
                    matchScore;
            }
            for (const int recordIndex : metadata.record_indices) {
                if (recordIndex < 0 ||
                    recordIndex >= static_cast<int>(recordVotes.size()) ||
                    !recordsSeen.insert(recordIndex).second) {
                    continue;
                }
                Vote& vote = recordVotes[
                    static_cast<std::size_t>(recordIndex)];
                ++vote.count;
                vote.score += matchScore;
                bestScore = std::max(bestScore, vote.score);
                descriptorVoted = true;
            }
        }
        // This metric counts query descriptors, rather than multiplying the
        // same query observation by every keyframe containing its landmark.
        // Keyframe vote propagation still happens in recordVotes above.
        if (descriptorVoted) ++votedDescriptors;
    }
    output.voted_descriptors = votedDescriptors;
    output.best_score = bestScore;
    std::vector<int> rankedRecords;
    for (std::size_t index = 0; index < recordVotes.size(); ++index) {
        if (recordVotes[index].count > 0) rankedRecords.push_back(
            static_cast<int>(index));
    }
    output.keyframes_with_votes = static_cast<int>(rankedRecords.size());
    for (const int recordIndex : rankedRecords) {
        if (recordIndex >= 0 &&
            recordIndex < static_cast<int>(routeRecords.size()) &&
            routeRecords[static_cast<std::size_t>(recordIndex)]) {
            ++output.route_records_with_votes;
        }
    }
    std::sort(rankedRecords.begin(), rankedRecords.end(),
              [&](int left, int right) {
                  const Vote& a = recordVotes[static_cast<std::size_t>(left)];
                  const Vote& b = recordVotes[static_cast<std::size_t>(right)];
                  if (a.score != b.score) return a.score > b.score;
                  if (a.count != b.count) return a.count > b.count;
                  return left < right;
              });
    std::vector<int> selectedRecords;
    const int routeSupplementTarget = config.supplement_route_records ?
        std::max(1, config.top_keyframes / 4) : 0;
    selectedRecords.reserve(static_cast<std::size_t>(config.top_keyframes) +
                            static_cast<std::size_t>(routeSupplementTarget));
    const std::size_t globalLimit = std::min<std::size_t>(
        rankedRecords.size(), static_cast<std::size_t>(config.top_keyframes));
    int selectedRouteRecords = 0;
    for (std::size_t index = 0; index < globalLimit; ++index) {
        const int recordIndex = rankedRecords[index];
        selectedRecords.push_back(recordIndex);
        if (routeRecords[static_cast<std::size_t>(recordIndex)]) {
            ++selectedRouteRecords;
        }
    }
    // Old-route records can dominate a global top-k even when many new-route
    // records receive valid votes. Preserve the original top-k, then add a
    // small deterministic route quota. Landmark expansion remains under the
    // unchanged candidate cap below.
    for (const int recordIndex : rankedRecords) {
        if (selectedRouteRecords >= routeSupplementTarget) break;
        if (!routeRecords[static_cast<std::size_t>(recordIndex)] ||
            std::find(selectedRecords.begin(), selectedRecords.end(),
                      recordIndex) != selectedRecords.end()) {
            continue;
        }
        selectedRecords.push_back(recordIndex);
        ++selectedRouteRecords;
    }
    rankedRecords = std::move(selectedRecords);
    output.selected_keyframes = static_cast<int>(rankedRecords.size());
    std::vector<unsigned char> selected(mRecords.size(), 0);
    for (const int index : rankedRecords) {
        if (index >= 0 && index < static_cast<int>(selected.size())) {
            selected[static_cast<std::size_t>(index)] = 1;
            if (routeRecords[static_cast<std::size_t>(index)]) {
                ++output.route_records_selected;
            }
        }
    }

    for (std::size_t row = 0; row < mFlattenedMetadata.size(); ++row) {
        const FlatDescriptorMetadata& metadata = mFlattenedMetadata[row];
        if (metadata.feature_index < 0 ||
            metadata.feature_index >= static_cast<int>(featureMap.Size())) {
            continue;
        }
        if (!EligibleFeature(static_cast<std::size_t>(metadata.feature_index))) {
            continue;
        }
        for (const int recordIndex : metadata.record_indices) {
            if (recordIndex < 0 ||
                recordIndex >= static_cast<int>(selected.size()) ||
                !selected[static_cast<std::size_t>(recordIndex)]) {
                continue;
            }
            featureSelected[static_cast<std::size_t>(metadata.feature_index)] =
                1;
            break;
        }
    }
    std::vector<int> rankedFeatures;
    for (std::size_t index = 0; index < featureVotes.size(); ++index) {
        if (featureSelected[index] && featureVotes[index] > 0) rankedFeatures.push_back(
            static_cast<int>(index));
    }
    // Keep selected-keyframe members with no direct descriptor vote as a
    // low-priority tail. They can supply useful spatial correspondences when
    // a query descriptor was sampled out, but must not displace exact votes.
    for (std::size_t index = 0; index < featureSelected.size(); ++index) {
        if (featureSelected[index] && featureVotes[index] == 0) {
            rankedFeatures.push_back(static_cast<int>(index));
        }
    }
    std::sort(rankedFeatures.begin(), rankedFeatures.end(),
              [&](int left, int right) {
                  const std::size_t a = static_cast<std::size_t>(left);
                  const std::size_t b = static_cast<std::size_t>(right);
                  if (featureScores[a] != featureScores[b]) {
                      return featureScores[a] > featureScores[b];
                  }
                  if (featureVotes[a] != featureVotes[b]) {
                      return featureVotes[a] > featureVotes[b];
                  }
                  return left < right;
              });
    {
        std::unordered_set<int> keyframeAppended;
        for (const int featureIndex : rankedFeatures) {
            if (featureIndex >= 0 &&
                static_cast<std::size_t>(featureIndex) >=
                    mReferenceFeatureCount) {
                keyframeAppended.insert(featureIndex);
            }
        }
        output.appended_landmarks_keyframe_proposed = static_cast<int>(
            std::min<std::size_t>(
                keyframeAppended.size(),
                static_cast<std::size_t>(std::numeric_limits<int>::max())));
    }

    // Vote over the provenance suffix separately and reserve part of the
    // proposal budget for it. The same direct proposal is retained after the
    // suffix gains real route records: those records add place context but do
    // not make crowdsourced landmarks disappear behind the keyframe cap.
    struct AppendedVote {
        int count = 0;
        float score = 0.0f;
    };
    std::vector<AppendedVote> appendedVotes(
        mAppendedFeatureIndices.size());
    std::vector<int> rankedAppended;
    if (!mAppendedDescriptors.empty()) {
        std::vector<std::vector<cv::DMatch>> appendedNearest;
        try {
            cv::BFMatcher matcher(cv::NORM_HAMMING, false);
            matcher.knnMatch(
                retrievalDescriptors, mAppendedDescriptors, appendedNearest,
                std::min(config.top_k_per_query,
                         mAppendedDescriptors.rows));
        } catch (const cv::Exception&) {
            appendedNearest.clear();
        }
        for (const std::vector<cv::DMatch>& row : appendedNearest) {
            std::unordered_set<int> featuresSeen;
            for (const cv::DMatch& match : row) {
                if (match.trainIdx < 0 ||
                    match.trainIdx >=
                        static_cast<int>(mAppendedFeatureIndices.size()) ||
                    match.distance > config.maximum_hamming_distance ||
                    !featuresSeen.insert(match.trainIdx).second) {
                    continue;
                }
                const int featureIndex = mAppendedFeatureIndices[
                    static_cast<std::size_t>(match.trainIdx)];
                if (featureIndex < 0 ||
                    featureIndex >= static_cast<int>(featureMap.Size())) {
                    continue;
                }
                if (!EligibleFeature(static_cast<std::size_t>(featureIndex))) {
                    continue;
                }
                AppendedVote& vote = appendedVotes[
                    static_cast<std::size_t>(match.trainIdx)];
                ++vote.count;
                vote.score += 1.0f /
                    (1.0f + std::max(0.0f, match.distance));
            }
        }
        for (std::size_t row = 0; row < appendedVotes.size(); ++row) {
            if (appendedVotes[row].count > 0) {
                rankedAppended.push_back(static_cast<int>(row));
            }
        }
        std::sort(rankedAppended.begin(), rankedAppended.end(),
                  [&](int left, int right) {
                      const AppendedVote& a = appendedVotes[
                          static_cast<std::size_t>(left)];
                      const AppendedVote& b = appendedVotes[
                          static_cast<std::size_t>(right)];
                      if (a.score != b.score) return a.score > b.score;
                      if (a.count != b.count) return a.count > b.count;
                      return left < right;
                  });
    }
    output.appended_landmarks_direct_proposed = static_cast<int>(
        std::min<std::size_t>(
            rankedAppended.size(),
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
    const std::size_t totalLimit = std::min<std::size_t>(
        config.maximum_candidates,
        static_cast<std::size_t>(config.coarse_max_candidates));
    const std::size_t appendedReserve = rankedAppended.empty() ? 0 :
        std::min<std::size_t>(
            rankedAppended.size(),
            std::max<std::size_t>(4, totalLimit / 4));
    std::vector<int> reservedAppended;
    reservedAppended.reserve(appendedReserve);
    std::unordered_set<int> reservedAppendedSet;
    for (std::size_t index = 0; index < appendedReserve; ++index) {
        const int featureIndex = mAppendedFeatureIndices[
            static_cast<std::size_t>(rankedAppended[index])];
        if (reservedAppendedSet.insert(featureIndex).second) {
            reservedAppended.push_back(featureIndex);
        }
    }
    const std::size_t keyframeLimit = totalLimit - reservedAppended.size();
    candidates.reserve(totalLimit);
    std::unordered_set<int> selectedCandidates;
    selectedCandidates.reserve(totalLimit * 2u + 1u);
    for (const int featureIndex : rankedFeatures) {
        if (candidates.size() >= keyframeLimit) break;
        if (reservedAppendedSet.find(featureIndex) !=
                reservedAppendedSet.end() ||
            !selectedCandidates.insert(featureIndex).second) {
            continue;
        }
        candidates.push_back(featureIndex);
    }
    for (const int featureIndex : reservedAppended) {
        if (candidates.size() >= totalLimit) break;
        if (selectedCandidates.insert(featureIndex).second) {
            candidates.push_back(featureIndex);
        }
    }
    // If selected keyframes supplied fewer candidates than their lane can
    // hold, let the remaining direct suffix votes use the free capacity.
    for (std::size_t index = appendedReserve;
         index < rankedAppended.size() && candidates.size() < totalLimit;
         ++index) {
        const int featureIndex = mAppendedFeatureIndices[
            static_cast<std::size_t>(rankedAppended[index])];
        if (selectedCandidates.insert(featureIndex).second) {
            candidates.push_back(featureIndex);
        }
    }
    std::vector<unsigned char> appendedVoted(featureMap.Size(), 0);
    for (std::size_t featureIndex = mReferenceFeatureCount;
         featureIndex < featureVotes.size(); ++featureIndex) {
        if (featureVotes[featureIndex] > 0) {
            appendedVoted[featureIndex] = 1;
        }
    }
    for (std::size_t row = 0; row < appendedVotes.size(); ++row) {
        if (appendedVotes[row].count <= 0 ||
            row >= mAppendedFeatureIndices.size()) {
            continue;
        }
        const int featureIndex = mAppendedFeatureIndices[row];
        if (featureIndex >= 0 &&
            static_cast<std::size_t>(featureIndex) >=
                mReferenceFeatureCount &&
            static_cast<std::size_t>(featureIndex) < featureMap.Size()) {
            appendedVoted[static_cast<std::size_t>(featureIndex)] = 1;
        }
    }
    output.appended_landmarks_voted = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(std::count(
            appendedVoted.begin(), appendedVoted.end(),
            static_cast<unsigned char>(1))),
        static_cast<std::size_t>(std::numeric_limits<int>::max())));
    std::unordered_set<int> appendedSelected;
    for (const int featureIndex : candidates) {
        if (featureIndex >= 0 &&
            static_cast<std::size_t>(featureIndex) >=
                mReferenceFeatureCount) {
            appendedSelected.insert(featureIndex);
        }
    }
    output.appended_landmarks_selected = static_cast<int>(std::min<
        std::size_t>(appendedSelected.size(),
                     static_cast<std::size_t>(
                         std::numeric_limits<int>::max())));
    if (config.collect_candidate_sets) {
        output.candidate_sets.reserve(rankedRecords.size());
        for (const int recordIndex : rankedRecords) {
            if (recordIndex < 0 ||
                recordIndex >= static_cast<int>(mRecords.size())) {
                continue;
            }
            const VisualKeyframeRecord& record = mRecords[
                static_cast<std::size_t>(recordIndex)];
            VisualKeyframeCandidateSet candidateSet;
            candidateSet.record_index = recordIndex;
            candidateSet.keyframe_id = record.keyframe_id;
            candidateSet.descriptor_votes = recordVotes[
                static_cast<std::size_t>(recordIndex)].count;
            candidateSet.descriptor_score = recordVotes[
                static_cast<std::size_t>(recordIndex)].score;
            candidateSet.feature_indices.reserve(record.feature_indices.size());
            std::unordered_set<int> recordFeatures;
            for (const uint32_t rawFeatureIndex : record.feature_indices) {
                if (static_cast<std::size_t>(rawFeatureIndex) >=
                        featureMap.Size() ||
                    rawFeatureIndex > static_cast<uint32_t>(
                        std::numeric_limits<int>::max())) {
                    continue;
                }
                const int featureIndex = static_cast<int>(rawFeatureIndex);
                if (!EligibleFeature(static_cast<std::size_t>(featureIndex)) ||
                    !recordFeatures.insert(featureIndex).second) {
                    continue;
                }
                candidateSet.feature_indices.push_back(featureIndex);
            }
            if (!candidateSet.feature_indices.empty()) {
                output.candidate_sets.push_back(std::move(candidateSet));
            }
        }
    }
    output.candidate_features = static_cast<int>(candidates.size());
    return candidates;
}

}  // namespace ORB_SLAM3
