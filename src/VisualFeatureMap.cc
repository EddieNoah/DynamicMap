#include "VisualFeatureMap.h"

#include "Map.h"
#include "MapPoint.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {

float CombineIndependentPositionUncertaintyM(float firstUncertaintyM,
                                              float secondUncertaintyM) {
    if (!std::isfinite(firstUncertaintyM) || firstUncertaintyM < 0.0f ||
        !std::isfinite(secondUncertaintyM) || secondUncertaintyM < 0.0f) {
        return -1.0f;
    }
    return std::hypot(firstUncertaintyM, secondUncertaintyM);
}

namespace {

constexpr char kMagic[8] = {'V', 'L', 'M', 'A', 'P', '0', '0', '1'};
constexpr uint32_t kVersion = 5;
constexpr uint32_t kDescriptorBytes = 32;
constexpr uint32_t kMaximumFeatureDescriptors = 8;
constexpr uint32_t kMaximumSerializedFeatures = 2000000;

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

bool FiniteCamera(const VisualCameraModel& camera) {
    return std::isfinite(camera.fx) && std::isfinite(camera.fy) &&
           std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
           camera.fx > 0.0f && camera.fy > 0.0f &&
           camera.width > 0 && camera.height > 0;
}

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == kDescriptorBytes;
}

cv::Mat NormalizedDescriptor(const cv::Mat& descriptor) {
    if (!UsableDescriptor(descriptor)) return cv::Mat();
    const cv::Mat normalized = descriptor.reshape(1, 1);
    return normalized.cols == static_cast<int>(kDescriptorBytes)
        ? normalized.clone() : cv::Mat();
}

bool DescriptorEqual(const cv::Mat& left, const cv::Mat& right) {
    const cv::Mat a = NormalizedDescriptor(left);
    const cv::Mat b = NormalizedDescriptor(right);
    return !a.empty() && !b.empty() &&
           cv::norm(a, b, cv::NORM_INF) == 0.0;
}

void NormalizeDescriptorBank(VisualFeature* feature) {
    if (!feature) return;
    std::vector<cv::Mat> bank;
    bank.reserve(std::min<std::size_t>(
        kMaximumFeatureDescriptors, feature->descriptors.size() + 1));
    const cv::Mat primary = NormalizedDescriptor(feature->descriptor);
    if (!primary.empty()) bank.push_back(primary);
    for (const cv::Mat& raw : feature->descriptors) {
        const cv::Mat descriptor = NormalizedDescriptor(raw);
        if (descriptor.empty()) continue;
        bool duplicate = false;
        for (const cv::Mat& existing : bank) {
            if (DescriptorEqual(existing, descriptor)) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate && bank.size() < kMaximumFeatureDescriptors) {
            bank.push_back(descriptor);
        }
    }
    feature->descriptors = std::move(bank);
    if (!feature->descriptors.empty()) {
        feature->descriptor = feature->descriptors.front().clone();
    }
}

std::vector<cv::Mat> DescriptorBankFromMapPoint(MapPoint* mapPoint) {
    std::vector<cv::Mat> bank;
    if (!mapPoint) return bank;
    const auto Add = [&](const cv::Mat& raw) {
        const cv::Mat descriptor = NormalizedDescriptor(raw);
        if (descriptor.empty() || bank.size() >= kMaximumFeatureDescriptors) {
            return;
        }
        for (const cv::Mat& existing : bank) {
            if (DescriptorEqual(existing, descriptor)) return;
        }
        bank.push_back(descriptor);
    };
    Add(mapPoint->GetDescriptor());
    const std::map<KeyFrame*, std::tuple<int, int>> observations =
        mapPoint->GetObservations();
    for (const auto& observation : observations) {
        KeyFrame* keyFrame = observation.first;
        if (!keyFrame || keyFrame->isBad() || keyFrame->mDescriptors.empty() ||
            keyFrame->mDescriptors.type() != CV_8U) {
            continue;
        }
        const int indices[2] = {
            std::get<0>(observation.second),
            std::get<1>(observation.second)};
        for (const int index : indices) {
            if (index < 0 || index >= keyFrame->mDescriptors.rows) continue;
            Add(keyFrame->mDescriptors.row(index));
            if (bank.size() >= kMaximumFeatureDescriptors) return bank;
        }
    }
    return bank;
}

struct Candidate {
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    cv::Mat descriptor;
    std::vector<cv::Mat> descriptors;
    uint32_t observations = 0;
    uint64_t map_point_id = kInvalidVisualTrackId;
};

struct SpatialKey {
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator<(const SpatialKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

SpatialKey MakeSpatialKey(const Eigen::Vector3f& position, float cellSize) {
    const float safeCellSize = std::max(1e-4f, cellSize);
    return SpatialKey{
        static_cast<int>(std::floor(position.x() / safeCellSize)),
        static_cast<int>(std::floor(position.y() / safeCellSize)),
        static_cast<int>(std::floor(position.z() / safeCellSize))};
}

int HammingDistance(const cv::Mat& left, const cv::Mat& right) {
    if (!UsableDescriptor(left) || !UsableDescriptor(right)) return 255;
    try {
        return static_cast<int>(cv::norm(left, right, cv::NORM_HAMMING));
    } catch (const cv::Exception&) {
        return 255;
    }
}

cv::Mat MajorityDescriptor(const std::vector<cv::Mat>& descriptors) {
    cv::Mat result(1, static_cast<int>(kDescriptorBytes), CV_8U,
                   cv::Scalar(0));
    if (descriptors.empty()) return result;
    for (int column = 0; column < static_cast<int>(kDescriptorBytes);
         ++column) {
        unsigned char value = 0;
        for (int bit = 0; bit < 8; ++bit) {
            std::size_t ones = 0;
            for (const cv::Mat& descriptor : descriptors) {
                const cv::Mat normalized = descriptor.reshape(1, 1);
                if ((normalized.at<unsigned char>(0, column) &
                     (1u << bit)) != 0u) {
                    ++ones;
                }
            }
            if (2 * ones >= descriptors.size()) {
                value = static_cast<unsigned char>(value | (1u << bit));
            }
        }
        result.at<unsigned char>(0, column) = value;
    }
    return result;
}

bool ValidLifecycleState(VisualFeatureLifecycleState state) {
    return state == VisualFeatureLifecycleState::ACTIVE ||
           state == VisualFeatureLifecycleState::UNCERTAIN ||
           state == VisualFeatureLifecycleState::OBSOLETE ||
           state == VisualFeatureLifecycleState::REPLACED;
}

bool EligibleForObservationAssociation(VisualFeatureLifecycleState state) {
    return state == VisualFeatureLifecycleState::ACTIVE ||
           state == VisualFeatureLifecycleState::UNCERTAIN;
}

bool ValidLastObservationTime(double value) {
    return value == -1.0 || (std::isfinite(value) && value >= 0.0);
}

bool ValidOptionalNonnegative(float value) {
    return value == -1.0f || (std::isfinite(value) && value >= 0.0f);
}

float MedianValue(std::vector<float> values) {
    if (values.empty()) return -1.0f;
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    const float upper = values[middle];
    if (values.size() % 2 != 0) return upper;
    const float lower = *std::max_element(values.begin(),
                                          values.begin() + middle);
    return 0.5f * (lower + upper);
}

float RobustMaximumDistance(
    const std::vector<float>& logDistances,
    const VisualLandmarkGeometryConfig& config,
    float* medianDistance = nullptr,
    float* logMadOutput = nullptr) {
    if (logDistances.empty()) return -1.0f;
    const float medianLogDistance = MedianValue(logDistances);
    std::vector<float> absoluteLogDeviations;
    absoluteLogDeviations.reserve(logDistances.size());
    for (const float logDistance : logDistances) {
        absoluteLogDeviations.push_back(
            std::abs(logDistance - medianLogDistance));
    }
    const float logMad = MedianValue(absoluteLogDeviations);
    const float robustSigma = 1.4826f * std::max(0.0f, logMad);
    const float logMargin = std::max(
        config.distance_log_mad_multiplier * robustSigma,
        std::log(config.minimum_distance_outlier_ratio));
    const float maximumLogDistance = medianLogDistance + logMargin;
    const float maximumFiniteLog =
        std::log(std::numeric_limits<float>::max());
    if (medianDistance) *medianDistance = std::exp(medianLogDistance);
    if (logMadOutput) *logMadOutput = logMad;
    return maximumLogDistance < maximumFiniteLog
        ? std::exp(maximumLogDistance)
        : std::numeric_limits<float>::max();
}

template <typename T>
void SaturatingIncrement(T* value) {
    if (!value || *value == std::numeric_limits<T>::max()) return;
    ++(*value);
}

uint64_t Fnv1aUpdate(uint64_t hash, const void* data, std::size_t bytes) {
    if (!data) return hash;
    const unsigned char* values = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0; index < bytes; ++index) {
        hash ^= static_cast<uint64_t>(values[index]);
        hash *= 1099511628211ull;
    }
    return hash;
}

void UpdateRunningStatistic(float sample,
                            uint32_t sampleCount,
                            float* mean,
                            float* variance) {
    if (!mean || !variance || !std::isfinite(sample) || sampleCount == 0) {
        return;
    }
    if (sampleCount == 1 || !std::isfinite(*mean) ||
        !std::isfinite(*variance) || *variance < 0.0f) {
        *mean = sample;
        *variance = 0.0f;
        return;
    }
    const float delta = sample - *mean;
    *mean += delta / static_cast<float>(sampleCount);
    const float delta2 = sample - *mean;
    const float previousM2 = *variance * static_cast<float>(sampleCount - 1);
    const float updatedM2 = previousM2 + delta * delta2;
    *variance = std::max(0.0f, updatedM2 / static_cast<float>(sampleCount));
}

}  // namespace

const char* VisualFeatureLifecycleStateName(
    VisualFeatureLifecycleState state) {
    switch (state) {
        case VisualFeatureLifecycleState::ACTIVE: return "active";
        case VisualFeatureLifecycleState::UNCERTAIN: return "uncertain";
        case VisualFeatureLifecycleState::OBSOLETE: return "obsolete";
        case VisualFeatureLifecycleState::REPLACED: return "replaced";
        default: return "unknown";
    }
}

const char* VisualLandmarkGeometryRejectionName(
    VisualLandmarkGeometryRejection rejection) {
    switch (rejection) {
        case VisualLandmarkGeometryRejection::NONE:
            return "none";
        case VisualLandmarkGeometryRejection::INVALID_LANDMARK:
            return "invalid_landmark";
        case VisualLandmarkGeometryRejection::NONFINITE_POSITION:
            return "nonfinite_position";
        case VisualLandmarkGeometryRejection::INSUFFICIENT_OBSERVATIONS:
            return "insufficient_observations";
        case VisualLandmarkGeometryRejection::INSUFFICIENT_PARALLAX:
            return "insufficient_parallax";
        case VisualLandmarkGeometryRejection::DISTANCE_OUTLIER:
            return "distance_outlier";
        default:
            return "unknown";
    }
}

bool VisualFeatureMap::FromMap(Map* map,
                               std::size_t maxFeatures,
                               int minimumObservations,
                               VisualFeatureMap* output,
                               std::string* error) {
    return FromMap(map, maxFeatures, minimumObservations,
                   VisualLandmarkGeometryConfig(), output, nullptr, error);
}

bool VisualFeatureMap::EvaluateLandmarkGeometry(
    const VisualLandmarkGeometrySampleVector& samples,
    const VisualLandmarkGeometryConfig& config,
    std::vector<VisualLandmarkGeometryDecision>* decisions,
    VisualLandmarkGeometryReport* report,
    std::string* error) {
    if (!decisions) return SetError(error, "geometry decisions are null");
    if (config.minimum_keyframe_observations < 2) {
        return SetError(error,
                        "minimum geometry observations must be at least two");
    }
    if (config.minimum_distance_group_samples < 2) {
        return SetError(error,
                        "minimum distance-group samples must be at least two");
    }
    if (!std::isfinite(config.minimum_parallax_deg) ||
        config.minimum_parallax_deg < 0.0f ||
        config.minimum_parallax_deg >= 180.0f) {
        return SetError(error, "invalid minimum landmark parallax");
    }
    if (!std::isfinite(config.distance_log_mad_multiplier) ||
        config.distance_log_mad_multiplier < 0.0f) {
        return SetError(error, "invalid landmark distance MAD multiplier");
    }
    if (!std::isfinite(config.minimum_distance_outlier_ratio) ||
        config.minimum_distance_outlier_ratio < 1.0f) {
        return SetError(error, "invalid landmark distance outlier ratio");
    }

    VisualLandmarkGeometryReport localReport;
    localReport.input_landmarks = samples.size();
    localReport.non_null_landmarks = samples.size();
    decisions->assign(samples.size(), VisualLandmarkGeometryDecision());

    constexpr uint64_t kInvalidGroupId =
        std::numeric_limits<uint64_t>::max();
    std::unordered_map<uint64_t, std::vector<float>> groupLogDistances;
    if (config.enabled) {
        for (const VisualLandmarkGeometrySample& sample : samples) {
            if (!sample.position.allFinite() ||
                sample.camera_group_ids.size() !=
                    sample.camera_centers.size()) {
                continue;
            }
            for (std::size_t observationIndex = 0;
                 observationIndex < sample.camera_centers.size();
                 ++observationIndex) {
                const uint64_t groupId =
                    sample.camera_group_ids[observationIndex];
                const Eigen::Vector3f& cameraCenter =
                    sample.camera_centers[observationIndex];
                if (groupId == kInvalidGroupId ||
                    !cameraCenter.allFinite()) {
                    continue;
                }
                const float distance =
                    (sample.position - cameraCenter).norm();
                if (std::isfinite(distance) && distance > 0.0f) {
                    groupLogDistances[groupId].push_back(std::log(distance));
                }
            }
        }
    }
    struct DistanceGroupStatistics {
        float median_distance = -1.0f;
        float maximum_distance = -1.0f;
    };
    std::unordered_map<uint64_t, DistanceGroupStatistics>
        groupDistanceStatistics;
    groupDistanceStatistics.reserve(groupLogDistances.size());
    for (const auto& item : groupLogDistances) {
        if (item.second.size() < config.minimum_distance_group_samples) {
            continue;
        }
        float medianDistance = -1.0f;
        const float maximumDistance =
            RobustMaximumDistance(item.second, config, &medianDistance);
        if (std::isfinite(medianDistance) && medianDistance > 0.0f &&
            std::isfinite(maximumDistance) && maximumDistance > 0.0f) {
            groupDistanceStatistics[item.first] =
                DistanceGroupStatistics{medianDistance, maximumDistance};
        }
    }
    localReport.distance_groups_evaluated =
        groupDistanceStatistics.size();

    std::vector<std::size_t> distanceCandidates;
    std::vector<float> logDistances;
    distanceCandidates.reserve(samples.size());
    logDistances.reserve(samples.size());
    constexpr float kRadiansToDegrees =
        57.2957795130823208768f;

    for (std::size_t sampleIndex = 0;
         sampleIndex < samples.size(); ++sampleIndex) {
        const VisualLandmarkGeometrySample& sample = samples[sampleIndex];
        VisualLandmarkGeometryDecision& decision =
            (*decisions)[sampleIndex];
        if (!sample.position.allFinite()) {
            decision.rejection =
                VisualLandmarkGeometryRejection::NONFINITE_POSITION;
            ++localReport.rejected_nonfinite_position;
            continue;
        }
        if (!config.enabled) {
            decision.accepted = true;
            decision.rejection = VisualLandmarkGeometryRejection::NONE;
            ++localReport.accepted_landmarks;
            continue;
        }

        std::vector<Eigen::Vector3f,
                    Eigen::aligned_allocator<Eigen::Vector3f>> rays;
        std::vector<float> distances;
        std::vector<uint64_t> groupIds;
        rays.reserve(sample.camera_centers.size());
        distances.reserve(sample.camera_centers.size());
        groupIds.reserve(sample.camera_centers.size());
        for (std::size_t observationIndex = 0;
             observationIndex < sample.camera_centers.size();
             ++observationIndex) {
            const Eigen::Vector3f& cameraCenter =
                sample.camera_centers[observationIndex];
            if (!cameraCenter.allFinite()) continue;
            const Eigen::Vector3f displacement =
                sample.position - cameraCenter;
            const float distance = displacement.norm();
            if (!std::isfinite(distance) || distance <= 0.0f) continue;
            const Eigen::Vector3f ray = displacement / distance;
            if (!ray.allFinite()) continue;
            rays.push_back(ray);
            distances.push_back(distance);
            groupIds.push_back(
                sample.camera_group_ids.size() ==
                        sample.camera_centers.size()
                    ? sample.camera_group_ids[observationIndex]
                    : kInvalidGroupId);
        }
        decision.valid_keyframe_observations = rays.size();
        decision.median_observation_distance = MedianValue(distances);
        if (rays.size() < config.minimum_keyframe_observations) {
            decision.rejection = VisualLandmarkGeometryRejection::
                INSUFFICIENT_OBSERVATIONS;
            ++localReport.rejected_insufficient_observations;
            continue;
        }

        std::vector<Eigen::Vector3f,
                    Eigen::aligned_allocator<Eigen::Vector3f>> filteredRays;
        std::vector<float> filteredDistances;
        filteredRays.reserve(rays.size());
        filteredDistances.reserve(distances.size());
        for (std::size_t observationIndex = 0;
             observationIndex < rays.size(); ++observationIndex) {
            const auto group = groupDistanceStatistics.find(
                groupIds[observationIndex]);
            if (group != groupDistanceStatistics.end()) {
                ++decision.distance_modeled_observations;
                decision.maximum_distance_to_group_median_ratio = std::max(
                    decision.maximum_distance_to_group_median_ratio,
                    distances[observationIndex] /
                        group->second.median_distance);
                decision.maximum_distance_to_group_limit_ratio = std::max(
                    decision.maximum_distance_to_group_limit_ratio,
                    distances[observationIndex] /
                        group->second.maximum_distance);
                if (distances[observationIndex] >
                    group->second.maximum_distance) {
                    ++decision.distance_observations_rejected;
                    ++localReport.distance_observations_rejected;
                    continue;
                }
            }
            filteredRays.push_back(rays[observationIndex]);
            filteredDistances.push_back(distances[observationIndex]);
        }
        if (filteredRays.size() < config.minimum_keyframe_observations) {
            decision.rejection =
                VisualLandmarkGeometryRejection::DISTANCE_OUTLIER;
            ++localReport.rejected_distance_outlier;
            continue;
        }
        rays.swap(filteredRays);
        distances.swap(filteredDistances);

        float minimumCosine = 1.0f;
        for (std::size_t left = 0; left + 1 < rays.size(); ++left) {
            for (std::size_t right = left + 1; right < rays.size(); ++right) {
                minimumCosine = std::min(
                    minimumCosine,
                    std::max(-1.0f, std::min(1.0f,
                        rays[left].dot(rays[right]))));
            }
        }
        decision.maximum_parallax_deg =
            std::acos(minimumCosine) * kRadiansToDegrees;
        if (!std::isfinite(decision.maximum_parallax_deg) ||
            decision.maximum_parallax_deg < config.minimum_parallax_deg) {
            decision.rejection =
                VisualLandmarkGeometryRejection::INSUFFICIENT_PARALLAX;
            ++localReport.rejected_insufficient_parallax;
            continue;
        }

        decision.median_observation_distance = MedianValue(distances);
        if (!std::isfinite(decision.median_observation_distance) ||
            decision.median_observation_distance <= 0.0f) {
            decision.rejection =
                VisualLandmarkGeometryRejection::NONFINITE_POSITION;
            ++localReport.rejected_nonfinite_position;
            continue;
        }
        distanceCandidates.push_back(sampleIndex);
        logDistances.push_back(
            std::log(decision.median_observation_distance));
    }

    if (!distanceCandidates.empty()) {
        float medianDistance = -1.0f;
        float logMad = -1.0f;
        const float maximumDistance = RobustMaximumDistance(
            logDistances, config, &medianDistance, &logMad);
        localReport.distance_distribution_landmarks = logDistances.size();
        localReport.median_observation_distance = medianDistance;
        localReport.log_distance_mad = logMad;
        localReport.maximum_observation_distance = maximumDistance;

        for (const std::size_t sampleIndex : distanceCandidates) {
            VisualLandmarkGeometryDecision& decision =
                (*decisions)[sampleIndex];
            if (decision.median_observation_distance > maximumDistance) {
                decision.rejection =
                    VisualLandmarkGeometryRejection::DISTANCE_OUTLIER;
                ++localReport.rejected_distance_outlier;
                continue;
            }
            decision.accepted = true;
            decision.rejection = VisualLandmarkGeometryRejection::NONE;
            ++localReport.accepted_landmarks;
        }
    }

    if (report) *report = localReport;
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::EvaluateMapPointGeometry(
    const std::vector<MapPoint*>& mapPoints,
    const VisualLandmarkGeometryConfig& config,
    std::vector<VisualLandmarkGeometryDecision>* decisions,
    VisualLandmarkGeometryReport* report,
    std::string* error) {
    if (!decisions) return SetError(error, "geometry decisions are null");

    decisions->assign(mapPoints.size(), VisualLandmarkGeometryDecision());
    VisualLandmarkGeometrySampleVector samples;
    std::vector<std::size_t> sourceIndices;
    samples.reserve(mapPoints.size());
    sourceIndices.reserve(mapPoints.size());
    std::size_t nullLandmarkSlots = 0;
    std::size_t nonNullLandmarks = 0;
    std::size_t invalidLandmarks = 0;

    for (std::size_t index = 0; index < mapPoints.size(); ++index) {
        MapPoint* mapPoint = mapPoints[index];
        if (!mapPoint) {
            (*decisions)[index].rejection =
                VisualLandmarkGeometryRejection::INVALID_LANDMARK;
            ++nullLandmarkSlots;
            continue;
        }
        ++nonNullLandmarks;
        if (mapPoint->isBad()) {
            (*decisions)[index].rejection =
                VisualLandmarkGeometryRejection::INVALID_LANDMARK;
            ++invalidLandmarks;
            continue;
        }

        VisualLandmarkGeometrySample sample;
        sample.position = mapPoint->GetWorldPos();
        const std::map<KeyFrame*, std::tuple<int, int>> observations =
            mapPoint->GetObservations();
        sample.camera_centers.reserve(observations.size());
        for (const auto& observation : observations) {
            KeyFrame* keyFrame = observation.first;
            if (!keyFrame || keyFrame->isBad()) continue;
            const Eigen::Vector3f cameraCenter = keyFrame->GetCameraCenter();
            if (cameraCenter.allFinite()) {
                sample.camera_centers.push_back(cameraCenter);
                sample.camera_group_ids.push_back(
                    static_cast<uint64_t>(keyFrame->mnId));
            }
        }
        samples.push_back(std::move(sample));
        sourceIndices.push_back(index);
    }

    std::vector<VisualLandmarkGeometryDecision> sampleDecisions;
    VisualLandmarkGeometryReport sampleReport;
    if (!EvaluateLandmarkGeometry(samples, config, &sampleDecisions,
                                  &sampleReport, error)) {
        return false;
    }
    for (std::size_t index = 0; index < sourceIndices.size(); ++index) {
        (*decisions)[sourceIndices[index]] = sampleDecisions[index];
    }
    sampleReport.input_landmarks = mapPoints.size();
    sampleReport.non_null_landmarks = nonNullLandmarks;
    sampleReport.null_landmark_slots = nullLandmarkSlots;
    sampleReport.rejected_invalid_landmark = invalidLandmarks;
    if (report) *report = sampleReport;
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::FromMap(
    Map* map,
    std::size_t maxFeatures,
    int minimumObservations,
    const VisualLandmarkGeometryConfig& geometryConfig,
    VisualFeatureMap* output,
    VisualLandmarkGeometryReport* geometryReport,
    std::string* error) {
    if (!map) return SetError(error, "map is null");
    if (!output) return SetError(error, "output feature map is null");
    if (maxFeatures == 0) {
        return SetError(error, "maxFeatures must be greater than zero");
    }

    const int minimum = std::max(0, minimumObservations);
    std::vector<Candidate> candidates;
    const std::vector<MapPoint*> mapPoints = map->GetAllMapPoints();
    candidates.reserve(mapPoints.size());

    std::vector<VisualLandmarkGeometryDecision> geometryDecisions;
    if (!EvaluateMapPointGeometry(mapPoints, geometryConfig,
                                  &geometryDecisions, geometryReport,
                                  error)) {
        return false;
    }

    for (std::size_t mapPointIndex = 0;
         mapPointIndex < mapPoints.size(); ++mapPointIndex) {
        MapPoint* mapPoint = mapPoints[mapPointIndex];
        if (!mapPoint || mapPoint->isBad()) continue;
        if (mapPointIndex >= geometryDecisions.size() ||
            !geometryDecisions[mapPointIndex].accepted) {
            continue;
        }
        const Eigen::Vector3f position = mapPoint->GetWorldPos();
        if (!position.allFinite()) continue;

        const int observations = std::max(0, mapPoint->Observations());
        if (observations < minimum) continue;

        std::vector<cv::Mat> descriptors = DescriptorBankFromMapPoint(mapPoint);
        if (descriptors.empty()) continue;

        Candidate candidate;
        candidate.position = position;
        candidate.descriptor = descriptors.front().clone();
        candidate.descriptors = std::move(descriptors);
        candidate.observations = static_cast<uint32_t>(observations);
        candidate.map_point_id = static_cast<uint64_t>(mapPoint->mnId);
        candidates.push_back(std::move(candidate));
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& left, const Candidate& right) {
                  if (left.observations != right.observations) {
                      return left.observations > right.observations;
                  }
                  if (left.position.x() != right.position.x()) {
                      return left.position.x() < right.position.x();
                  }
                  if (left.position.y() != right.position.y()) {
                      return left.position.y() < right.position.y();
                  }
                  return left.position.z() < right.position.z();
              });

    if (candidates.size() > maxFeatures) candidates.resize(maxFeatures);

    output->mFeatures.clear();
    output->mPendingClusters.clear();
    output->mLastObservationAssociationEvidence.clear();
    output->mLastLifecycleEvidence.clear();
    output->mTransientMapPointIds.clear();
    output->mFeatures.reserve(candidates.size());
    output->mTransientMapPointIds.reserve(candidates.size());
    for (Candidate& candidate : candidates) {
        VisualFeature feature;
        feature.position = candidate.position;
        feature.descriptor = std::move(candidate.descriptor);
        feature.descriptors = std::move(candidate.descriptors);
        NormalizeDescriptorBank(&feature);
        feature.observations = candidate.observations;
        feature.successful_matches = candidate.observations;
        feature.source_count = candidate.observations > 0 ? 1u : 0u;
        output->mFeatures.push_back(std::move(feature));
        output->mTransientMapPointIds.push_back(candidate.map_point_id);
    }
    output->mLastObservationAssociationEvidence.assign(
        output->mFeatures.size(), std::vector<TemporalEvidenceStamp>());
    output->mLastLifecycleEvidence.assign(
        output->mFeatures.size(), LifecycleEvidenceStamp());

    if (output->mFeatures.empty()) {
        return SetError(error, "the map contains no usable ORB features");
    }
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::Save(const std::string& path,
                            const VisualCameraModel& camera,
                            std::string* error) const {
    if (mFeatures.empty()) return SetError(error, "cannot save an empty feature map");
    if (!FiniteCamera(camera)) return SetError(error, "invalid camera model");
    if (camera.distortion.size() > 16) {
        return SetError(error, "too many distortion coefficients");
    }
    if (mFeatures.size() > kMaximumSerializedFeatures) {
        return SetError(error, "feature map is too large to serialize");
    }

    std::ofstream stream(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!stream.is_open()) {
        return SetError(error, "cannot open feature map for writing: " + path);
    }

    stream.write(kMagic, sizeof(kMagic));
    const uint32_t featureCount = static_cast<uint32_t>(mFeatures.size());
    const uint32_t distortionCount = static_cast<uint32_t>(camera.distortion.size());
    if (!stream.good() || !WriteValue(stream, kVersion) ||
        !WriteValue(stream, featureCount) ||
        !WriteValue(stream, camera.fx) || !WriteValue(stream, camera.fy) ||
        !WriteValue(stream, camera.cx) || !WriteValue(stream, camera.cy) ||
        !WriteValue(stream, camera.width) || !WriteValue(stream, camera.height) ||
        !WriteValue(stream, distortionCount)) {
        return SetError(error, "failed while writing feature map header");
    }
    for (float coefficient : camera.distortion) {
        if (!WriteValue(stream, coefficient)) {
            return SetError(error, "failed while writing distortion coefficients");
        }
    }

    for (const VisualFeature& feature : mFeatures) {
        if (!feature.position.allFinite() || feature.descriptor.empty() ||
            feature.descriptor.type() != CV_8U ||
            feature.descriptor.total() != kDescriptorBytes ||
            !std::isfinite(feature.triangulation_position_sigma_m) ||
            (feature.triangulation_position_sigma_m < 0.0f &&
             feature.triangulation_position_sigma_m != -1.0f)) {
            return SetError(error, "feature map contains an invalid feature");
        }
        const cv::Mat descriptor = feature.descriptor.reshape(1, 1);
        if (descriptor.cols != static_cast<int>(kDescriptorBytes)) {
            return SetError(error, "feature descriptor is not 32 bytes");
        }
        const uint32_t observations = feature.observations;
        if (!WriteValue(stream, feature.position.x()) ||
            !WriteValue(stream, feature.position.y()) ||
            !WriteValue(stream, feature.position.z()) ||
            !WriteValue(stream, observations)) {
            return SetError(error, "failed while writing feature records");
        }
        stream.write(reinterpret_cast<const char*>(descriptor.ptr<uchar>(0)),
                     kDescriptorBytes);
        if (!stream.good()) {
            return SetError(error, "failed while writing feature descriptor");
        }
        if (kVersion >= 3) {
            std::vector<cv::Mat> bank;
            bank.reserve(feature.descriptors.size() + 1);
            bank.push_back(descriptor.clone());
            for (const cv::Mat& raw : feature.descriptors) {
                const cv::Mat extra = NormalizedDescriptor(raw);
                if (extra.empty()) continue;
                bool duplicate = false;
                for (const cv::Mat& existing : bank) {
                    if (DescriptorEqual(existing, extra)) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate && bank.size() < kMaximumFeatureDescriptors) {
                    bank.push_back(extra);
                }
            }
            const uint32_t bankCount = static_cast<uint32_t>(bank.size());
            if (bankCount == 0 || bankCount > kMaximumFeatureDescriptors ||
                !WriteValue(stream, bankCount)) {
                return SetError(error, "failed while writing feature descriptor bank");
            }
            for (std::size_t bankIndex = 1; bankIndex < bank.size(); ++bankIndex) {
                const cv::Mat row = bank[bankIndex].reshape(1, 1);
                stream.write(reinterpret_cast<const char*>(row.ptr<uchar>(0)),
                             kDescriptorBytes);
                if (!stream.good()) {
                    return SetError(error, "failed while writing feature descriptor bank");
                }
            }
        }
        const uint8_t lifecycle = static_cast<uint8_t>(feature.lifecycle);
        if (!ValidLifecycleState(feature.lifecycle) ||
            !ValidLastObservationTime(feature.last_observation_time) ||
            !WriteValue(stream, lifecycle) ||
            !WriteValue(stream, feature.successful_matches) ||
            !WriteValue(stream, feature.consecutive_failures) ||
            !WriteValue(stream, feature.consecutive_successes) ||
            !WriteValue(stream, feature.last_observation_time) ||
            !WriteValue(stream, feature.source_count) ||
            !WriteValue(stream, feature.last_source_id) ||
            !WriteValue(stream, feature.mean_reprojection_error_px) ||
            !WriteValue(stream, feature.reprojection_error_variance_px2) ||
            !WriteValue(stream, feature.mean_position_error_m) ||
            !WriteValue(stream, feature.position_error_variance_m2)) {
            return SetError(error, "failed while writing feature lifecycle");
        }
        const uint8_t globallyVerified = feature.globally_verified ? 1u : 0u;
        if (kVersion >= 4 &&
            (!WriteValue(stream, feature.trusted_map_validation_count) ||
             !WriteValue(stream,
                         feature.last_trusted_validation_source_id) ||
             !WriteValue(stream, feature.last_trusted_validation_frame) ||
             !WriteValue(stream, globallyVerified))) {
            return SetError(error,
                            "failed while writing trusted-map validation");
        }
        if (!WriteValue(stream, feature.triangulation_position_sigma_m)) {
            return SetError(error,
                            "failed while writing triangulation uncertainty");
        }
    }

    stream.flush();
    if (!stream.good()) {
        return SetError(error, "failed while flushing feature map");
    }
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::SaveAtomic(const std::string& path,
                                  const VisualCameraModel& camera,
                                  std::string* error) const {
    if (path.empty()) return SetError(error, "feature map path is empty");

    // The temporary file is placed beside the destination so that the final
    // rename is a same-filesystem atomic commit. Save() performs all record
    // validation before returning, and the previous destination is untouched
    // if either writing or committing fails.
    static unsigned long long serial = 0;
    const long long now = static_cast<long long>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const std::string temporaryPath =
        path + ".tmp." + std::to_string(now) + "." +
        std::to_string(++serial);

    std::string saveError;
    if (!Save(temporaryPath, camera, &saveError)) {
        std::remove(temporaryPath.c_str());
        return SetError(error, saveError);
    }

    if (std::rename(temporaryPath.c_str(), path.c_str()) != 0) {
        std::remove(temporaryPath.c_str());
        return SetError(error, "cannot atomically commit feature map: " + path);
    }
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::Load(const std::string& path,
                            VisualFeatureMap* output,
                            VisualCameraModel* camera,
                            std::string* error) {
    if (!output) return SetError(error, "output feature map is null");
    if (!camera) return SetError(error, "output camera model is null");

    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream.is_open()) {
        return SetError(error, "cannot open feature map: " + path);
    }

    char magic[sizeof(kMagic)] = {};
    stream.read(magic, sizeof(magic));
    if (!stream.good() || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        return SetError(error, "invalid visual feature map magic");
    }

    uint32_t version = 0;
    uint32_t featureCount = 0;
    uint32_t distortionCount = 0;
    if (!ReadValue(stream, &version) || !ReadValue(stream, &featureCount) ||
        !ReadValue(stream, &camera->fx) || !ReadValue(stream, &camera->fy) ||
        !ReadValue(stream, &camera->cx) || !ReadValue(stream, &camera->cy) ||
        !ReadValue(stream, &camera->width) || !ReadValue(stream, &camera->height) ||
        !ReadValue(stream, &distortionCount)) {
        return SetError(error, "truncated visual feature map header");
    }
    if (version < 1 || version > kVersion) {
        return SetError(error, "unsupported visual feature map version");
    }
    if (featureCount == 0 || featureCount > kMaximumSerializedFeatures) {
        return SetError(error, "invalid feature count in visual feature map");
    }
    if (distortionCount > 16) {
        return SetError(error, "invalid distortion coefficient count");
    }
    camera->distortion.assign(distortionCount, 0.0f);
    for (float& coefficient : camera->distortion) {
        if (!ReadValue(stream, &coefficient) || !std::isfinite(coefficient)) {
            return SetError(error, "invalid distortion coefficient");
        }
    }
    if (!FiniteCamera(*camera)) return SetError(error, "invalid camera in feature map");

    VisualFeatureVector loaded;
    loaded.reserve(featureCount);
    for (uint32_t index = 0; index < featureCount; ++index) {
        VisualFeature feature;
        uint32_t observations = 0;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (!ReadValue(stream, &x) || !ReadValue(stream, &y) ||
            !ReadValue(stream, &z) || !ReadValue(stream, &observations)) {
            return SetError(error, "truncated visual feature record");
        }
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return SetError(error, "non-finite feature position");
        }
        feature.position = Eigen::Vector3f(x, y, z);
        feature.observations = observations;
        feature.descriptor = cv::Mat(1, static_cast<int>(kDescriptorBytes), CV_8U);
        stream.read(reinterpret_cast<char*>(feature.descriptor.ptr<uchar>(0)),
                    kDescriptorBytes);
        if (!stream.good()) return SetError(error, "truncated feature descriptor");
        feature.descriptors.clear();
        feature.descriptors.push_back(feature.descriptor.clone());
        if (version >= 3) {
            uint32_t bankCount = 0;
            if (!ReadValue(stream, &bankCount) || bankCount == 0 ||
                bankCount > kMaximumFeatureDescriptors) {
                return SetError(error, "invalid feature descriptor bank count");
            }
            for (uint32_t bankIndex = 1; bankIndex < bankCount; ++bankIndex) {
                cv::Mat descriptor(1, static_cast<int>(kDescriptorBytes), CV_8U);
                stream.read(reinterpret_cast<char*>(descriptor.ptr<uchar>(0)),
                            kDescriptorBytes);
                if (!stream.good()) {
                    return SetError(error, "truncated feature descriptor bank");
                }
                feature.descriptors.push_back(std::move(descriptor));
            }
        }
        if (version >= 2) {
            uint8_t lifecycle = 0;
            if (!ReadValue(stream, &lifecycle) ||
                !ReadValue(stream, &feature.successful_matches) ||
                !ReadValue(stream, &feature.consecutive_failures) ||
                !ReadValue(stream, &feature.consecutive_successes) ||
                !ReadValue(stream, &feature.last_observation_time) ||
                !ReadValue(stream, &feature.source_count) ||
                !ReadValue(stream, &feature.last_source_id) ||
                !ReadValue(stream, &feature.mean_reprojection_error_px) ||
                !ReadValue(stream, &feature.reprojection_error_variance_px2) ||
                !ReadValue(stream, &feature.mean_position_error_m) ||
                !ReadValue(stream, &feature.position_error_variance_m2)) {
                return SetError(error, "truncated feature lifecycle record");
            }
            feature.lifecycle = static_cast<VisualFeatureLifecycleState>(lifecycle);
            if (!ValidLifecycleState(feature.lifecycle) ||
                !ValidLastObservationTime(feature.last_observation_time) ||
                !std::isfinite(feature.mean_reprojection_error_px) ||
                feature.mean_reprojection_error_px < 0.0f ||
                !std::isfinite(feature.reprojection_error_variance_px2) ||
                feature.reprojection_error_variance_px2 < 0.0f ||
                !std::isfinite(feature.mean_position_error_m) ||
                feature.mean_position_error_m < 0.0f ||
                !std::isfinite(feature.position_error_variance_m2) ||
                feature.position_error_variance_m2 < 0.0f) {
                return SetError(error, "invalid feature lifecycle record");
            }
        } else {
            feature.successful_matches = feature.observations;
            feature.source_count = feature.observations > 0 ? 1u : 0u;
        }
        if (version >= 4) {
            uint8_t globallyVerified = 0;
            if (!ReadValue(stream, &feature.trusted_map_validation_count) ||
                !ReadValue(stream,
                           &feature.last_trusted_validation_source_id) ||
                !ReadValue(stream, &feature.last_trusted_validation_frame) ||
                !ReadValue(stream, &globallyVerified) ||
                globallyVerified > 1 ||
                (globallyVerified != 0 &&
                 feature.trusted_map_validation_count < 2)) {
                return SetError(error,
                                "invalid trusted-map validation record");
            }
            feature.globally_verified = globallyVerified != 0;
        }
        if (version >= 5 &&
            (!ReadValue(stream, &feature.triangulation_position_sigma_m) ||
             !std::isfinite(feature.triangulation_position_sigma_m) ||
             (feature.triangulation_position_sigma_m < 0.0f &&
              feature.triangulation_position_sigma_m != -1.0f))) {
            return SetError(error,
                            "invalid triangulation uncertainty record");
        }
        NormalizeDescriptorBank(&feature);
        loaded.push_back(std::move(feature));
    }

    output->mFeatures = std::move(loaded);
    output->mPendingClusters.clear();
    output->mLastObservationAssociationEvidence.assign(
        output->mFeatures.size(),
        std::vector<TemporalEvidenceStamp>());
    for (std::size_t index = 0; index < output->mFeatures.size(); ++index) {
        const VisualFeature& feature = output->mFeatures[index];
        if (feature.source_count == 0 ||
            !std::isfinite(feature.last_observation_time) ||
            feature.last_observation_time < 0.0) {
            continue;
        }
        TemporalEvidenceStamp stamp;
        stamp.source_id = feature.last_source_id;
        stamp.timestamp = feature.last_observation_time;
        output->mLastObservationAssociationEvidence[index].push_back(stamp);
    }
    output->mTransientMapPointIds.assign(
        output->mFeatures.size(), kInvalidVisualTrackId);
    output->mLastLifecycleEvidence.assign(
        output->mFeatures.size(), LifecycleEvidenceStamp());
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::SetFeatures(VisualFeatureVector features,
                                   std::string* error) {
    const std::size_t featureCount = features.size();
    return SetFeatures(
        std::move(features),
        std::vector<uint64_t>(featureCount, kInvalidVisualTrackId), error);
}

bool VisualFeatureMap::SetFeatures(VisualFeatureVector features,
                                   std::vector<uint64_t> mapPointIds,
                                   std::string* error) {
    if (features.empty()) return SetError(error, "feature list is empty");
    if (features.size() > kMaximumSerializedFeatures) {
        return SetError(error, "feature list is too large");
    }
    if (mapPointIds.size() != features.size()) {
        return SetError(error,
                        "MapPoint ID list does not match the feature list");
    }

    for (VisualFeature& feature : features) {
        if (!feature.position.allFinite()) {
            return SetError(error, "feature list contains a non-finite position");
        }
        if (!UsableDescriptor(feature.descriptor)) {
            return SetError(error, "feature list contains an invalid descriptor");
        }
        if (!ValidLifecycleState(feature.lifecycle) ||
            !ValidLastObservationTime(feature.last_observation_time) ||
            !std::isfinite(feature.mean_reprojection_error_px) ||
            feature.mean_reprojection_error_px < 0.0f ||
            !std::isfinite(feature.reprojection_error_variance_px2) ||
            feature.reprojection_error_variance_px2 < 0.0f ||
            !std::isfinite(feature.mean_position_error_m) ||
            feature.mean_position_error_m < 0.0f ||
            !std::isfinite(feature.position_error_variance_m2) ||
            feature.position_error_variance_m2 < 0.0f ||
            !std::isfinite(feature.triangulation_position_sigma_m) ||
            (feature.triangulation_position_sigma_m < 0.0f &&
             feature.triangulation_position_sigma_m != -1.0f)) {
            return SetError(error, "feature list contains invalid lifecycle state");
        }
        feature.descriptor = NormalizedDescriptor(feature.descriptor);
        if (feature.descriptor.empty() && !feature.descriptors.empty()) {
            feature.descriptor = NormalizedDescriptor(feature.descriptors.front());
        }
        if (feature.descriptor.empty()) {
            return SetError(error, "feature descriptor is not 32 bytes");
        }
        NormalizeDescriptorBank(&feature);
        if (feature.descriptors.empty()) {
            return SetError(error, "feature descriptor bank is empty");
        }
    }

    mFeatures = std::move(features);
    mPendingClusters.clear();
    mLastObservationAssociationEvidence.assign(
        mFeatures.size(), std::vector<TemporalEvidenceStamp>());
    for (std::size_t index = 0; index < mFeatures.size(); ++index) {
        const VisualFeature& feature = mFeatures[index];
        if (feature.source_count == 0 ||
            !std::isfinite(feature.last_observation_time) ||
            feature.last_observation_time < 0.0) {
            continue;
        }
        TemporalEvidenceStamp stamp;
        stamp.source_id = feature.last_source_id;
        stamp.timestamp = feature.last_observation_time;
        mLastObservationAssociationEvidence[index].push_back(stamp);
    }
    mTransientMapPointIds = std::move(mapPointIds);
    mLastLifecycleEvidence.assign(mFeatures.size(), LifecycleEvidenceStamp());
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::TransformPositions(
    float scale,
    const Eigen::Matrix3f& rotation,
    const Eigen::Vector3f& translation,
    std::string* error) {
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return SetError(error, "similarity scale is invalid");
    }
    if (!rotation.allFinite() || !translation.allFinite()) {
        return SetError(error, "similarity transform is non-finite");
    }
    const float determinant = rotation.determinant();
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    if (!std::isfinite(determinant) || std::abs(determinant - 1.0f) > 0.05f ||
        orthogonality > 0.08f) {
        return SetError(error, "similarity rotation is not a valid rotation");
    }
    for (VisualFeature& feature : mFeatures) {
        feature.position = scale * rotation * feature.position + translation;
        if (feature.triangulation_position_sigma_m >= 0.0f) {
            feature.triangulation_position_sigma_m *= scale;
        }
        if (!feature.position.allFinite() ||
            !std::isfinite(feature.triangulation_position_sigma_m)) {
            return SetError(error, "similarity transform produced a non-finite position");
        }
    }
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::AppendConfirmedObservations(
    const VisualFeatureObservationVector& observations,
    const VisualFeatureMapUpdateConfig& requestedConfig,
    VisualFeatureMapUpdateReport* report,
    std::string* error,
    VisualFeatureObservationAssociationVector* associations) {
    VisualFeatureMapUpdateReport localReport;
    VisualFeatureMapUpdateReport& result = report ? *report : localReport;
    result = VisualFeatureMapUpdateReport();
    result.input_observations = observations.size();
    if (associations) {
        associations->assign(observations.size(),
                             kInvalidVisualFeatureIndex);
    }

    for (const auto& observation : observations) {
        if (observation.observation_origin == static_cast<uint8_t>(
                VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE)) {
            return SetError(error, "appearance evidence cannot enter 3-D feature refinement");
        }
    }

    VisualFeatureMapUpdateConfig config = requestedConfig;
    config.minimum_confirmations = std::max(1, config.minimum_confirmations);
    config.minimum_frame_gap = std::max(1, config.minimum_frame_gap);
    config.maximum_position_spread_m = std::max(
        1e-4f, config.maximum_position_spread_m);
    config.maximum_descriptor_distance = std::max(
        0, std::min(255, config.maximum_descriptor_distance));
    config.existing_position_tolerance_m = std::max(
        1e-4f, config.existing_position_tolerance_m);
    config.minimum_triangulation_observations = std::max(
        0, config.minimum_triangulation_observations);
    if (!std::isfinite(config.maximum_position_uncertainty_m) ||
        config.maximum_position_uncertainty_m <= 0.0f) {
        config.maximum_position_uncertainty_m = -1.0f;
    }

    // A small uncertainty-aware weight keeps well-triangulated observations
    // influential without allowing a near-zero reported sigma to dominate.
    const auto ObservationWeight = [&](const VisualFeatureObservation& observation) {
        if (!config.use_position_uncertainty_weights ||
            !std::isfinite(observation.position_uncertainty_m) ||
            observation.position_uncertainty_m < 0.0f) {
            return 1.0;
        }
        const double sigma = std::max(
            0.01, static_cast<double>(observation.position_uncertainty_m));
        return 1.0 / (sigma * sigma + 1.0e-4);
    };

    if (mLastObservationAssociationEvidence.size() != mFeatures.size()) {
        mLastObservationAssociationEvidence.resize(mFeatures.size());
    }
    if (mTransientMapPointIds.size() != mFeatures.size()) {
        mTransientMapPointIds.resize(mFeatures.size(),
                                     kInvalidVisualTrackId);
    }
    if (mLastLifecycleEvidence.size() != mFeatures.size()) {
        mLastLifecycleEvidence.resize(mFeatures.size());
    }
    // The persistent format only retains the most recent source/timestamp.
    // Use that pair as a timestamp-only baseline when no process-local stamp
    // for the source exists (for example immediately after loading a map).
    for (std::size_t index = 0; index < mFeatures.size(); ++index) {
        const VisualFeature& feature = mFeatures[index];
        if (feature.source_count == 0 ||
            !std::isfinite(feature.last_observation_time) ||
            feature.last_observation_time < 0.0) {
            continue;
        }
        std::vector<TemporalEvidenceStamp>& evidence =
            mLastObservationAssociationEvidence[index];
        const bool haveSource = std::any_of(
            evidence.begin(), evidence.end(),
            [&](const TemporalEvidenceStamp& stamp) {
                return stamp.source_id == feature.last_source_id;
            });
        if (!haveSource) {
            TemporalEvidenceStamp stamp;
            stamp.source_id = feature.last_source_id;
            stamp.timestamp = feature.last_observation_time;
            evidence.push_back(stamp);
        }
    }

    if (config.max_features == 0) {
        return SetError(error, "update feature capacity must be greater than zero");
    }
    if (config.maximum_pending_clusters == 0) {
        // A zero pending budget is a valid explicit request, but it cannot
        // confirm any new feature. Keep the operation successful and report
        // the rejected candidates below.
    }

    using Index = std::map<SpatialKey, std::vector<std::size_t>>;
    const float indexCell = std::max(
        config.existing_position_tolerance_m,
        config.maximum_position_spread_m);
    Index existingIndex;
    for (std::size_t index = 0; index < mFeatures.size(); ++index) {
        if (!mFeatures[index].position.allFinite() ||
            !EligibleForObservationAssociation(mFeatures[index].lifecycle)) {
            continue;
        }
        existingIndex[MakeSpatialKey(mFeatures[index].position, indexCell)]
            .push_back(index);
    }

    const auto DescriptorCompatible = [&](const cv::Mat& descriptor,
                                          const cv::Mat& representative) {
        return HammingDistance(descriptor, representative) <=
               config.maximum_descriptor_distance;
    };

    using PendingIndex = std::map<SpatialKey, std::set<std::size_t>>;
    PendingIndex pendingIndex;
    // Pending clusters can survive across API calls, whereas association
    // indices are meaningful only for this input vector. Keep a call-local
    // parallel list and move it with the swap-and-pop cluster storage.
    std::vector<std::vector<std::size_t>> pendingObservationIndices(
        mPendingClusters.size());
    // Freeze the state carried into this call and rebuild every cluster from
    // that baseline plus all call-local candidates assigned to it. This makes
    // confirmation independent of the numeric order of track identifiers:
    // interleaved tracks are filtered together in temporal order instead of
    // letting the first processed track advance the cluster past the others.
    PendingClusterVector pendingBaselines = mPendingClusters;
    // Keep every call-local candidate until all tracks assigned to the
    // cluster have been combined. Per-track temporal filtering here would
    // lose valid evidence when tracks interleave in time.
    std::vector<std::vector<std::size_t>> pendingSupportIndices(
        mPendingClusters.size());
    const auto AddPendingIndex = [&](std::size_t index) {
        if (index >= mPendingClusters.size()) return;
        pendingIndex[MakeSpatialKey(
            mPendingClusters[index].centroid, indexCell)].insert(index);
    };
    const auto RemovePendingIndex = [&](std::size_t index,
                                        const Eigen::Vector3f& position) {
        const SpatialKey key = MakeSpatialKey(position, indexCell);
        const auto bucket = pendingIndex.find(key);
        if (bucket == pendingIndex.end()) return;
        bucket->second.erase(index);
        if (bucket->second.empty()) pendingIndex.erase(bucket);
    };
    // Pending clusters are spatially indexed. Without this index, a long
    // fallback sequence would compare every observation with every tentative
    // feature and make the update stage quadratic in the number of frames.
    for (std::size_t index = 0; index < mPendingClusters.size(); ++index) {
        AddPendingIndex(index);
    }

    const auto FindTemporalEvidence = [](
        const std::vector<TemporalEvidenceStamp>& stamps,
        uint32_t sourceId) {
            for (std::size_t index = 0; index < stamps.size(); ++index) {
                if (stamps[index].source_id == sourceId) return index;
            }
            return stamps.size();
        };

    const auto TemporalGapFromStamp = [&](
        const TemporalEvidenceStamp& stamp,
        const VisualFeatureObservation& observation) {
            if (observation.frame_index >= 0 && stamp.frame_index >= 0) {
                return observation.frame_index - stamp.frame_index >=
                       config.minimum_frame_gap;
            }
            if (std::isfinite(observation.timestamp) &&
                std::isfinite(stamp.timestamp) && stamp.timestamp >= 0.0) {
                // FrameInput supplies frame indices. This fallback keeps the
                // public API useful for timestamp-only offline callers while
                // still rejecting duplicate observations from one instant.
                const double minimumTimeGap =
                    0.001 * static_cast<double>(config.minimum_frame_gap);
                return observation.timestamp - stamp.timestamp >=
                       minimumTimeGap;
            }
            return false;
        };

    const auto UpdateTemporalStamp = [](
        TemporalEvidenceStamp* stamp,
        const VisualFeatureObservation& observation) {
            if (!stamp) return;
            stamp->source_id = observation.source_id;
            if (observation.frame_index >= 0 &&
                (stamp->frame_index < 0 ||
                 observation.frame_index > stamp->frame_index)) {
                stamp->frame_index = observation.frame_index;
            }
            if (std::isfinite(observation.timestamp) &&
                observation.timestamp >= 0.0 &&
                (stamp->timestamp < 0.0 ||
                 observation.timestamp > stamp->timestamp)) {
                stamp->timestamp = observation.timestamp;
            }
        };

    const auto UpdateTemporalEvidence = [&](
        std::vector<TemporalEvidenceStamp>* stamps,
        const VisualFeatureObservation& observation) {
            if (!stamps) return;
            const std::size_t index = FindTemporalEvidence(
                *stamps, observation.source_id);
            if (index == stamps->size()) {
                TemporalEvidenceStamp stamp;
                UpdateTemporalStamp(&stamp, observation);
                stamps->push_back(stamp);
                return;
            }
            UpdateTemporalStamp(&(*stamps)[index], observation);
        };

    const auto AddPendingSource = [](PendingCluster* cluster,
                                     uint32_t sourceId) {
        if (!cluster) return;
        if (std::find(cluster->source_ids.begin(),
                      cluster->source_ids.end(), sourceId) ==
            cluster->source_ids.end()) {
            cluster->source_ids.push_back(sourceId);
        }
    };

    using TrackIdentity =
        std::tuple<uint32_t, uint64_t, uint64_t, uint64_t>;
    std::map<TrackIdentity, std::vector<std::size_t>> trackedObservations;
    std::vector<std::size_t> untrackedObservations;
    for (std::size_t observationIndex = 0;
         observationIndex < observations.size(); ++observationIndex) {
        const VisualFeatureObservation& observation = observations[observationIndex];
        if (!observation.position.allFinite() ||
            !UsableDescriptor(observation.descriptor) ||
            (observation.frame_index < 0 &&
             (!std::isfinite(observation.timestamp) ||
              observation.timestamp < 0.0)) ||
            (observation.position_uncertainty_m != -1.0f &&
             (!std::isfinite(observation.position_uncertainty_m) ||
              observation.position_uncertainty_m < 0.0f))) {
            ++result.invalid_observations;
            continue;
        }
        if (config.minimum_triangulation_observations > 0 &&
            (observation.geometry_source ==
                 VisualObservationGeometrySource::DEPTH_MEASUREMENT ||
             (observation.geometry_source ==
                  VisualObservationGeometrySource::TRIANGULATED_MAP_POINT &&
              observation.triangulation_observations <
                  static_cast<uint32_t>(config.minimum_triangulation_observations)))) {
            ++result.triangulation_rejections;
            continue;
        }
        if (config.maximum_position_uncertainty_m > 0.0f &&
            observation.position_uncertainty_m >= 0.0f &&
            observation.position_uncertainty_m >
                config.maximum_position_uncertainty_m) {
            ++result.uncertainty_rejections;
            continue;
        }
        ++result.valid_observations;

        if (observation.track_id == kInvalidVisualTrackId) {
            untrackedObservations.push_back(observationIndex);
        } else {
            trackedObservations[TrackIdentity(
                observation.source_id, observation.bridge_generation,
                observation.segment_id, observation.track_id)].push_back(
                    observationIndex);
        }
    }

    const std::size_t initialFeatureCount = mFeatures.size();
    const auto ObservationIndexLess = [&](std::size_t leftIndex,
                                          std::size_t rightIndex) {
        const VisualFeatureObservation& left = observations[leftIndex];
        const VisualFeatureObservation& right = observations[rightIndex];
        const bool leftHasFrame = left.frame_index >= 0;
        const bool rightHasFrame = right.frame_index >= 0;
        if (leftHasFrame && rightHasFrame &&
            left.frame_index != right.frame_index) {
            return left.frame_index < right.frame_index;
        }
        if (leftHasFrame != rightHasFrame) {
            return leftHasFrame;
        }
        const bool leftHasTimestamp = std::isfinite(left.timestamp);
        const bool rightHasTimestamp = std::isfinite(right.timestamp);
        if (leftHasTimestamp != rightHasTimestamp) {
            return leftHasTimestamp;
        }
        if (leftHasTimestamp && left.timestamp != right.timestamp) {
            return left.timestamp < right.timestamp;
        }

        for (int axis = 0; axis < 3; ++axis) {
            if (left.position[axis] != right.position[axis]) {
                return left.position[axis] < right.position[axis];
            }
        }
        const cv::Mat leftDescriptor = left.descriptor.reshape(1, 1);
        const cv::Mat rightDescriptor = right.descriptor.reshape(1, 1);
        for (int column = 0;
             column < static_cast<int>(kDescriptorBytes); ++column) {
            const unsigned char leftValue =
                leftDescriptor.at<unsigned char>(0, column);
            const unsigned char rightValue =
                rightDescriptor.at<unsigned char>(0, column);
            if (leftValue != rightValue) return leftValue < rightValue;
        }
        return leftIndex < rightIndex;
    };

    const auto IndependentSupportsBySource =
        [&](const std::vector<std::size_t>& members,
            const std::vector<TemporalEvidenceStamp>& baselineEvidence,
            std::vector<TemporalEvidenceStamp>* updatedEvidence) {
            std::map<uint32_t, std::vector<std::size_t>> membersBySource;
            for (const std::size_t member : members) {
                membersBySource[observations[member].source_id].push_back(
                    member);
            }

            std::vector<std::size_t> supports;
            std::vector<TemporalEvidenceStamp> evidence = baselineEvidence;
            for (auto& source : membersBySource) {
                std::vector<std::size_t>& sourceMembers = source.second;
                std::sort(sourceMembers.begin(), sourceMembers.end(),
                          ObservationIndexLess);
                std::size_t stampIndex = FindTemporalEvidence(
                    evidence, source.first);
                bool havePrevious = stampIndex != evidence.size();
                for (const std::size_t member : sourceMembers) {
                    const VisualFeatureObservation& observation =
                        observations[member];
                    if (havePrevious && !TemporalGapFromStamp(
                            evidence[stampIndex], observation)) {
                        continue;
                    }
                    supports.push_back(member);
                    UpdateTemporalEvidence(&evidence, observation);
                    stampIndex = FindTemporalEvidence(
                        evidence, source.first);
                    havePrevious = true;
                }
            }
            if (updatedEvidence) *updatedEvidence = std::move(evidence);
            return supports;
        };

    const auto DescriptorForObservations =
        [&](const std::vector<std::size_t>& members) {
            std::vector<cv::Mat> descriptors;
            descriptors.reserve(members.size());
            for (const std::size_t member : members) {
                descriptors.push_back(
                    NormalizedDescriptor(observations[member].descriptor));
            }
            return MajorityDescriptor(descriptors);
        };

    const auto CentroidForObservations =
        [&](const std::vector<std::size_t>& members) -> Eigen::Vector3f {
            if (members.empty()) return Eigen::Vector3f::Zero();
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            double weightSum = 0.0;
            for (const std::size_t member : members) {
                const VisualFeatureObservation& observation =
                    observations[member];
                const double weight = ObservationWeight(observation);
                sum += weight * observation.position.cast<double>();
                weightSum += weight;
            }
            return (sum / std::max(1.0, weightSum)).cast<float>();
        };

    const auto TrackInternallyConsistent =
        [&](const std::vector<std::size_t>& supports,
            const Eigen::Vector3f& centroid,
            const cv::Mat& representative) {
            for (const std::size_t support : supports) {
                const VisualFeatureObservation& observation =
                    observations[support];
                const float distance =
                    (observation.position - centroid).norm();
                if (!std::isfinite(distance) ||
                    distance > config.maximum_position_spread_m ||
                    !DescriptorCompatible(observation.descriptor,
                                          representative)) {
                    return false;
                }
            }
            return true;
        };

    const auto ObservationCompatibleWithFeature =
        [&](const VisualFeatureObservation& observation,
            const VisualFeature& feature, float positionTolerance) {
            const float positionDistance =
                (observation.position - feature.position).norm();
            int descriptorDistance = HammingDistance(
                observation.descriptor, feature.descriptor);
            for (const cv::Mat& descriptor : feature.descriptors) {
                descriptorDistance = std::min(
                    descriptorDistance,
                    HammingDistance(observation.descriptor, descriptor));
            }
            return std::isfinite(positionDistance) &&
                   positionDistance <= positionTolerance &&
                   descriptorDistance <= config.maximum_descriptor_distance;
        };

    const auto FindTrackExisting = [&](const Eigen::Vector3f& centroid,
                                       const cv::Mat& representative) {
        std::size_t found = initialFeatureCount;
        int bestDescriptorDistance = std::numeric_limits<int>::max();
        float bestPositionDistance = std::numeric_limits<float>::infinity();
        const SpatialKey center = MakeSpatialKey(centroid, indexCell);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const SpatialKey key{center.x + dx, center.y + dy,
                                         center.z + dz};
                    const auto bucket = existingIndex.find(key);
                    if (bucket == existingIndex.end()) continue;
                    for (const std::size_t index : bucket->second) {
                        if (index >= initialFeatureCount) continue;
                        const float positionDistance =
                            (mFeatures[index].position - centroid).norm();
                        int descriptorDistance = HammingDistance(
                            representative, mFeatures[index].descriptor);
                        for (const cv::Mat& descriptor :
                             mFeatures[index].descriptors) {
                            descriptorDistance = std::min(
                                descriptorDistance,
                                HammingDistance(representative, descriptor));
                        }
                        if (!std::isfinite(positionDistance) ||
                            positionDistance >
                                config.existing_position_tolerance_m ||
                            descriptorDistance >
                                config.maximum_descriptor_distance) {
                            continue;
                        }
                        if (descriptorDistance < bestDescriptorDistance ||
                            (descriptorDistance == bestDescriptorDistance &&
                             (positionDistance < bestPositionDistance ||
                              (positionDistance == bestPositionDistance &&
                               index < found)))) {
                            bestDescriptorDistance = descriptorDistance;
                            bestPositionDistance = positionDistance;
                            found = index;
                        }
                    }
                }
            }
        }
        return found;
    };

    const auto RebuildPendingFromCandidates =
        [&](const PendingCluster& baseline,
            const std::vector<std::size_t>& callCandidates,
            PendingCluster* output) {
            if (!output || callCandidates.empty()) return false;

            // Tracks are only labels. Re-select all call-local support in
            // source/time order so interleaved tracks produce the same
            // cluster regardless of their numeric track ids.
            std::map<uint32_t, std::vector<std::size_t>> supportsBySource;
            for (const std::size_t support : callCandidates) {
                supportsBySource[observations[support].source_id].push_back(
                    support);
            }

            std::vector<std::size_t> selectedSupports;
            for (auto& source : supportsBySource) {
                std::vector<std::size_t>& sourceSupports = source.second;
                std::sort(sourceSupports.begin(), sourceSupports.end(),
                          ObservationIndexLess);

                std::size_t stampIndex = FindTemporalEvidence(
                    baseline.source_evidence, source.first);
                bool havePrevious =
                    stampIndex != baseline.source_evidence.size();
                TemporalEvidenceStamp previousStamp;
                if (havePrevious) {
                    previousStamp = baseline.source_evidence[stampIndex];
                }
                for (const std::size_t support : sourceSupports) {
                    const VisualFeatureObservation& observation =
                        observations[support];
                    const bool separated = !havePrevious ||
                        TemporalGapFromStamp(previousStamp, observation);
                    if (!separated) continue;
                    selectedSupports.push_back(support);
                    havePrevious = true;
                    UpdateTemporalStamp(&previousStamp, observation);
                }
            }
            if (selectedSupports.empty() && baseline.confirmations <= 0) {
                return false;
            }

            PendingCluster candidate = baseline;
            if (candidate.descriptor_samples.empty() &&
                candidate.confirmations > 0 &&
                UsableDescriptor(candidate.representative_descriptor)) {
                candidate.descriptor_samples.push_back(
                    candidate.representative_descriptor.clone());
            }

            double positionWeightSum = candidate.position_weight_sum;
            if (!std::isfinite(positionWeightSum) || positionWeightSum <= 0.0) {
                positionWeightSum = static_cast<double>(std::max(
                    0, candidate.confirmations));
            }
            Eigen::Vector3d positionSum =
                candidate.centroid.cast<double>() * positionWeightSum;
            if (candidate.position_uncertainties.size() <
                candidate.positions.size()) {
                candidate.position_uncertainties.resize(
                    candidate.positions.size(), -1.0f);
            }
            for (const std::size_t support : selectedSupports) {
                const VisualFeatureObservation& observation =
                    observations[support];
                const double weight = ObservationWeight(observation);
                positionSum += weight * observation.position.cast<double>();
                positionWeightSum += weight;
                candidate.positions.push_back(observation.position);
                candidate.position_uncertainties.push_back(
                    observation.position_uncertainty_m);
                candidate.descriptor_samples.push_back(
                    NormalizedDescriptor(observation.descriptor));
                AddPendingSource(&candidate, observation.source_id);
                UpdateTemporalEvidence(
                    &candidate.source_evidence, observation);
            }
            candidate.position_weight_sum = positionWeightSum;
            candidate.confirmations = baseline.confirmations +
                static_cast<int>(selectedSupports.size());
            if (candidate.confirmations <= 0 || positionWeightSum <= 0.0) {
                return false;
            }
            candidate.centroid = (positionSum / positionWeightSum).cast<float>();
            candidate.representative_descriptor =
                MajorityDescriptor(candidate.descriptor_samples);

            float maximumSpread = 0.0f;
            for (const Eigen::Vector3f& position : candidate.positions) {
                maximumSpread = std::max(
                    maximumSpread,
                    (candidate.centroid - position).norm());
            }
            if (!std::isfinite(maximumSpread) ||
                maximumSpread > config.maximum_position_spread_m) {
                return false;
            }
            for (const cv::Mat& descriptor : candidate.descriptor_samples) {
                if (!DescriptorCompatible(
                        descriptor, candidate.representative_descriptor)) {
                    return false;
                }
            }

            // Keep the process-local diagnostics monotonic across calls.
            // A valid frame can accompany an absent timestamp, and neither
            // that absence nor an older timestamp may overwrite newer state
            // already carried by the pending cluster.
            uint32_t latestFrameSource = candidate.last_source_id;
            bool advancedFrame = false;
            for (const std::size_t support : selectedSupports) {
                const VisualFeatureObservation& observation =
                    observations[support];
                if (observation.frame_index >= 0 &&
                    (candidate.last_frame_index < 0 ||
                     observation.frame_index >=
                         candidate.last_frame_index)) {
                    candidate.last_frame_index = observation.frame_index;
                    latestFrameSource = observation.source_id;
                    advancedFrame = true;
                }
                if (std::isfinite(observation.timestamp) &&
                    observation.timestamp >= 0.0 &&
                    (candidate.last_timestamp < 0.0 ||
                     observation.timestamp >= candidate.last_timestamp)) {
                    candidate.last_timestamp = observation.timestamp;
                    candidate.last_source_id = observation.source_id;
                }
            }
            if (candidate.last_timestamp < 0.0 && advancedFrame) {
                candidate.last_source_id = latestFrameSource;
            }
            *output = std::move(candidate);
            return true;
        };

    // Complete tracks remain batch units, while observations without a stable
    // track identity enter the same pipeline as one-member groups. Processing
    // both kinds together prevents their type from overriding source/time
    // order during evidence selection.
    std::vector<std::vector<std::size_t>> untrackedGroups;
    untrackedGroups.reserve(untrackedObservations.size());
    for (const std::size_t observationIndex : untrackedObservations) {
        untrackedGroups.push_back(
            std::vector<std::size_t>(1, observationIndex));
    }

    // Promotion is deliberately delayed until every group has selected a
    // pending cluster, so a feature created by one group cannot capture a
    // later group from the same call.
    std::vector<std::vector<std::size_t>*> orderedGroups;
    orderedGroups.reserve(trackedObservations.size() +
                          untrackedGroups.size());
    for (auto& track : trackedObservations) {
        std::sort(track.second.begin(), track.second.end(),
                  ObservationIndexLess);
        orderedGroups.push_back(&track.second);
    }
    for (std::vector<std::size_t>& group : untrackedGroups) {
        orderedGroups.push_back(&group);
    }
    std::sort(
        orderedGroups.begin(), orderedGroups.end(),
        [&](const std::vector<std::size_t>* left,
            const std::vector<std::size_t>* right) {
            const std::size_t shared = std::min(left->size(), right->size());
            for (std::size_t index = 0; index < shared; ++index) {
                if (ObservationIndexLess((*left)[index], (*right)[index])) {
                    return true;
                }
                if (ObservationIndexLess((*right)[index], (*left)[index])) {
                    return false;
                }
            }
            return left->size() < right->size();
        });

    std::map<std::size_t, std::vector<std::size_t>>
        existingAcceptedObservationIndices;
    for (std::vector<std::size_t>* orderedGroup : orderedGroups) {
        std::vector<std::size_t>& members = *orderedGroup;
        std::sort(members.begin(), members.end(), ObservationIndexLess);
        const Eigen::Vector3f centroid =
            CentroidForObservations(members);
        const cv::Mat representative =
            DescriptorForObservations(members);
        if (!TrackInternallyConsistent(members, centroid,
                                       representative)) {
            continue;
        }

        const std::size_t existingFeature =
            FindTrackExisting(centroid, representative);
        if (existingFeature < initialFeatureCount) {
            VisualFeature& feature = mFeatures[existingFeature];
            std::vector<std::size_t> acceptedMembers;
            acceptedMembers.reserve(members.size());
            for (const std::size_t member : members) {
                if (ObservationCompatibleWithFeature(
                        observations[member], feature,
                        config.existing_position_tolerance_m)) {
                    acceptedMembers.push_back(member);
                }
            }

            if (!acceptedMembers.empty()) {
                std::vector<std::size_t>& featureMembers =
                    existingAcceptedObservationIndices[existingFeature];
                featureMembers.insert(featureMembers.end(),
                                      acceptedMembers.begin(),
                                      acceptedMembers.end());
                for (const std::size_t member : acceptedMembers) {
                    if (associations) {
                        (*associations)[member] = existingFeature;
                    }
                }
                result.matched_existing_features += acceptedMembers.size();
                continue;
            }
        }

        std::size_t bestPending = mPendingClusters.size();
        int bestDescriptorDistance = std::numeric_limits<int>::max();
        float bestPositionDistance = std::numeric_limits<float>::infinity();
        PendingCluster bestCandidate;
        const SpatialKey center = MakeSpatialKey(centroid, indexCell);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const SpatialKey key{center.x + dx, center.y + dy,
                                         center.z + dz};
                    const auto bucket = pendingIndex.find(key);
                    if (bucket == pendingIndex.end()) continue;
                    for (const std::size_t index : bucket->second) {
                        if (index >= mPendingClusters.size()) continue;
                        const PendingCluster& cluster = mPendingClusters[index];
                        const int descriptorDistance = HammingDistance(
                            representative,
                            cluster.representative_descriptor);
                        const float positionDistance =
                            (centroid - cluster.centroid).norm();
                        if (descriptorDistance >
                                config.maximum_descriptor_distance ||
                            !std::isfinite(positionDistance) ||
                            positionDistance >
                                config.maximum_position_spread_m) {
                            continue;
                        }
                        PendingCluster candidate;
                        std::vector<std::size_t> candidateSupports =
                            pendingSupportIndices[index];
                        candidateSupports.insert(candidateSupports.end(),
                                                 members.begin(),
                                                 members.end());
                        if (!RebuildPendingFromCandidates(
                                pendingBaselines[index], candidateSupports,
                                &candidate)) {
                            continue;
                        }
                        if (descriptorDistance < bestDescriptorDistance ||
                            (descriptorDistance == bestDescriptorDistance &&
                             (positionDistance < bestPositionDistance ||
                              (positionDistance == bestPositionDistance &&
                               index < bestPending)))) {
                            bestDescriptorDistance = descriptorDistance;
                            bestPositionDistance = positionDistance;
                            bestPending = index;
                            bestCandidate = std::move(candidate);
                        }
                    }
                }
            }
        }

        if (bestPending == mPendingClusters.size()) {
            if (mPendingClusters.size() >=
                config.maximum_pending_clusters) {
                result.capacity_rejections += members.size();
                continue;
            }
            PendingCluster candidate;
            if (!RebuildPendingFromCandidates(PendingCluster(), members,
                                              &candidate)) {
                continue;
            }
            mPendingClusters.push_back(std::move(candidate));
            pendingBaselines.push_back(PendingCluster());
            pendingSupportIndices.push_back(members);
            pendingObservationIndices.push_back(members);
            AddPendingIndex(mPendingClusters.size() - 1);
            continue;
        }

        const Eigen::Vector3f oldCentroid =
            mPendingClusters[bestPending].centroid;
        RemovePendingIndex(bestPending, oldCentroid);
        mPendingClusters[bestPending] = std::move(bestCandidate);
        pendingSupportIndices[bestPending].insert(
            pendingSupportIndices[bestPending].end(), members.begin(),
            members.end());
        pendingObservationIndices[bestPending].insert(
            pendingObservationIndices[bestPending].end(),
            members.begin(), members.end());
        AddPendingIndex(bestPending);
    }

    // Several track ids can describe the same old landmark in one frame.
    // Keep every compatible association, but advance persistent observation
    // statistics only once per independent source/time support.
    for (auto& accepted : existingAcceptedObservationIndices) {
        if (config.preserve_existing_records) continue;
        VisualFeature& feature = mFeatures[accepted.first];
        std::vector<TemporalEvidenceStamp>& featureEvidence =
            mLastObservationAssociationEvidence[accepted.first];
        const std::vector<TemporalEvidenceStamp> baselineEvidence =
            featureEvidence;
        std::vector<TemporalEvidenceStamp> updatedEvidence;
        const std::vector<std::size_t> independentSupports =
            IndependentSupportsBySource(accepted.second, baselineEvidence,
                                        &updatedEvidence);
        // Re-estimate an existing landmark only after multiple independent
        // supports. Uncertainty weighting reduces the influence of a weak
        // monocular triangulation while the association gate bounds drift.
        if (config.refine_existing_geometry && independentSupports.size() >= 2) {
            Eigen::Vector3d positionSum = Eigen::Vector3d::Zero();
            double weightSum = 0.0;
            for (const std::size_t support : independentSupports) {
                const double weight = ObservationWeight(observations[support]);
                positionSum += weight * observations[support].position.cast<double>();
                weightSum += weight;
            }
            if (std::isfinite(weightSum) && weightSum > 0.0) {
                const Eigen::Vector3f refinedPosition =
                    (positionSum / weightSum).cast<float>();
                const float displacement =
                    (refinedPosition - feature.position).norm();
                if (refinedPosition.allFinite() && std::isfinite(displacement)) {
                    feature.position = refinedPosition;
                    if (displacement > 1e-6f) {
                        ++result.reoptimized_existing_features;
                    }
                }
            }
        }
        for (std::size_t supportIndex = 0;
             supportIndex < independentSupports.size(); ++supportIndex) {
            SaturatingIncrement(&feature.observations);
            const cv::Mat descriptor = NormalizedDescriptor(
                observations[independentSupports[supportIndex]].descriptor);
            if (!descriptor.empty()) {
                bool duplicate = false;
                for (const cv::Mat& existing : feature.descriptors) {
                    if (DescriptorEqual(existing, descriptor)) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate && feature.descriptors.size() <
                                      kMaximumFeatureDescriptors) {
                    feature.descriptors.push_back(descriptor);
                }
            }
        }
        NormalizeDescriptorBank(&feature);
        featureEvidence = std::move(updatedEvidence);

        std::set<uint32_t> sources;
        double latestTimestamp = feature.last_observation_time;
        uint32_t latestSource = feature.last_source_id;
        for (const std::size_t member : independentSupports) {
            const VisualFeatureObservation& observation =
                observations[member];
            sources.insert(observation.source_id);
            if (observation.timestamp >= 0.0 &&
                std::isfinite(observation.timestamp) &&
                (latestTimestamp < 0.0 ||
                 observation.timestamp >= latestTimestamp)) {
                latestTimestamp = observation.timestamp;
                latestSource = observation.source_id;
            }
        }
        if (latestTimestamp < 0.0) {
            int latestFrame = -1;
            for (const TemporalEvidenceStamp& stamp : featureEvidence) {
                if (stamp.frame_index > latestFrame ||
                    (stamp.frame_index == latestFrame &&
                     stamp.frame_index >= 0 &&
                     stamp.source_id > latestSource)) {
                    latestFrame = stamp.frame_index;
                    latestSource = stamp.source_id;
                }
            }
        }
        const uint32_t previousSource = feature.last_source_id;
        const bool hadPreviousSource = feature.source_count > 0;
        for (const uint32_t source : sources) {
            const bool knownInProcess = std::any_of(
                baselineEvidence.begin(), baselineEvidence.end(),
                [&](const TemporalEvidenceStamp& stamp) {
                    return stamp.source_id == source;
                });
            if (!knownInProcess &&
                (!hadPreviousSource || source != previousSource)) {
                SaturatingIncrement(&feature.source_count);
            }
        }
        if (!sources.empty()) feature.last_source_id = latestSource;
        feature.last_observation_time = latestTimestamp;
    }

    if (!orderedGroups.empty()) {
        std::vector<bool> removePending(mPendingClusters.size(), false);
        for (std::size_t index = 0; index < mPendingClusters.size(); ++index) {
            PendingCluster& cluster = mPendingClusters[index];
            if (cluster.confirmations < config.minimum_confirmations) continue;
            removePending[index] = true;
            if (mFeatures.size() >= config.max_features) {
                ++result.capacity_rejections;
                continue;
            }

            VisualFeature feature;
            feature.position = cluster.centroid;
            feature.descriptor = cluster.representative_descriptor.clone();
            for (const cv::Mat& descriptor : cluster.descriptor_samples) {
                if (feature.descriptors.size() >= kMaximumFeatureDescriptors) {
                    break;
                }
                const cv::Mat normalized = NormalizedDescriptor(descriptor);
                if (normalized.empty()) continue;
                bool duplicate = false;
                for (const cv::Mat& existing : feature.descriptors) {
                    if (DescriptorEqual(existing, normalized)) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) feature.descriptors.push_back(normalized);
            }
            NormalizeDescriptorBank(&feature);
            feature.observations = static_cast<uint32_t>(
                std::min<unsigned long long>(
                    static_cast<unsigned long long>(
                        std::max(0, cluster.confirmations)),
                    std::numeric_limits<uint32_t>::max()));
            feature.source_count = static_cast<uint32_t>(std::min<
                std::size_t>(cluster.source_ids.size(),
                             std::numeric_limits<uint32_t>::max()));
            feature.last_source_id = cluster.last_source_id;
            feature.last_observation_time =
                ValidLastObservationTime(cluster.last_timestamp)
                    ? cluster.last_timestamp
                    : -1.0;
            const std::size_t insertedIndex = mFeatures.size();
            mFeatures.push_back(std::move(feature));
            mLastObservationAssociationEvidence.resize(insertedIndex);
            mLastObservationAssociationEvidence.push_back(
                cluster.source_evidence);
            mTransientMapPointIds.resize(insertedIndex,
                                         kInvalidVisualTrackId);
            mTransientMapPointIds.push_back(kInvalidVisualTrackId);
            mLastLifecycleEvidence.resize(insertedIndex);
            mLastLifecycleEvidence.push_back(LifecycleEvidenceStamp());
            existingIndex[MakeSpatialKey(
                mFeatures[insertedIndex].position, indexCell)].push_back(
                    insertedIndex);
            if (associations) {
                for (const std::size_t member :
                     pendingObservationIndices[index]) {
                    if (member < observations.size() &&
                        ObservationCompatibleWithFeature(
                            observations[member], mFeatures[insertedIndex],
                            config.maximum_position_spread_m)) {
                        (*associations)[member] = insertedIndex;
                    }
                }
            }
            ++result.confirmed_features;
        }

        PendingClusterVector retainedClusters;
        PendingClusterVector retainedBaselines;
        std::vector<std::vector<std::size_t>> retainedSupportIndices;
        std::vector<std::vector<std::size_t>> retainedObservationIndices;
        retainedClusters.reserve(mPendingClusters.size());
        retainedBaselines.reserve(mPendingClusters.size());
        retainedSupportIndices.reserve(mPendingClusters.size());
        retainedObservationIndices.reserve(mPendingClusters.size());
        for (std::size_t index = 0; index < mPendingClusters.size(); ++index) {
            if (removePending[index]) continue;
            retainedClusters.push_back(std::move(mPendingClusters[index]));
            retainedBaselines.push_back(std::move(pendingBaselines[index]));
            retainedSupportIndices.push_back(
                std::move(pendingSupportIndices[index]));
            retainedObservationIndices.push_back(
                std::move(pendingObservationIndices[index]));
        }
        mPendingClusters = std::move(retainedClusters);
        pendingBaselines = std::move(retainedBaselines);
        pendingSupportIndices = std::move(retainedSupportIndices);
        pendingObservationIndices = std::move(retainedObservationIndices);
        pendingIndex.clear();
        for (std::size_t index = 0; index < mPendingClusters.size(); ++index) {
            AddPendingIndex(index);
        }
    }

    result.pending_clusters = mPendingClusters.size();
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::MergeCommittedLandmarks(
    const VisualFeatureObservationVector& observations,
    const VisualFeatureMapUpdateConfig& config,
    VisualFeatureMapUpdateReport* report,
    std::string* error,
    VisualFeatureObservationAssociationVector* associations,
    const std::vector<std::size_t>& restorable_features) {
    VisualFeatureMapUpdateReport local;
    VisualFeatureMapUpdateReport& result = report ? *report : local;
    result = VisualFeatureMapUpdateReport();
    result.input_observations = observations.size();
    if (associations) associations->assign(observations.size(),
                                         kInvalidVisualFeatureIndex);
    if (config.max_features == 0 || config.maximum_new_landmarks_per_voxel == 0 ||
        !std::isfinite(config.landmark_budget_voxel_size_m) || config.landmark_budget_voxel_size_m <= 0.f ||
        !std::isfinite(config.existing_position_tolerance_m) ||
        config.existing_position_tolerance_m <= 0.f)
        return SetError(error, "invalid committed-landmark merge limits");

    using Identity = std::pair<uint32_t, uint64_t>;
    std::map<Identity, std::vector<std::size_t>> tracks;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const auto& observation = observations[index];
        if (!observation.position.allFinite() ||
            !UsableDescriptor(observation.descriptor) ||
            observation.frame_index < 0 || !std::isfinite(observation.timestamp)) {
            ++result.invalid_observations;
            continue;
        }
        const uint64_t track = observation.track_id == kInvalidVisualTrackId
            ? static_cast<uint64_t>(index) : observation.track_id;
        tracks[Identity(observation.source_id, track)].push_back(index);
        ++result.valid_observations;
    }
    const std::set<std::size_t> restorable(restorable_features.begin(),
                                         restorable_features.end());
    std::map<SpatialKey, std::vector<std::size_t>> spatial;
    const float cell = config.existing_position_tolerance_m;
    for (std::size_t index = 0; index < mFeatures.size(); ++index) {
        const auto& feature = mFeatures[index];
        if (!feature.position.allFinite() ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
            (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
             !restorable.count(index))) continue;
        spatial[MakeSpatialKey(feature.position, cell)].push_back(index);
    }
    mTransientMapPointIds.resize(mFeatures.size(), kInvalidVisualTrackId);
    mLastObservationAssociationEvidence.resize(mFeatures.size());
    mLastLifecycleEvidence.resize(mFeatures.size());

    // Retained tombstones do not occupy localization capacity. Existing
    // associations/restorations get first use of slots before new geometry.
    std::size_t live_count = std::count_if(mFeatures.begin(),mFeatures.end(),
        [](const VisualFeature& feature) {
            return feature.lifecycle == VisualFeatureLifecycleState::ACTIVE ||
                   feature.lifecycle == VisualFeatureLifecycleState::UNCERTAIN;
        });
    std::set<Identity> unmatched_tracks;
    std::map<SpatialKey, std::size_t> live_voxel_counts;
    for (const auto& feature : mFeatures)
        if (feature.lifecycle == VisualFeatureLifecycleState::ACTIVE ||
            feature.lifecycle == VisualFeatureLifecycleState::UNCERTAIN)
            ++live_voxel_counts[MakeSpatialKey(feature.position,config.landmark_budget_voxel_size_m)];
    result.capacity_live_before = live_count;
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& track : tracks) {
            if (pass == 1 && !unmatched_tracks.count(track.first)) continue;
            const auto& members = track.second;
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            std::set<int> frames;
            std::vector<cv::Mat> descriptors;
            double latestTime = -1.0;
            for (const std::size_t member : members) {
                const auto& observation = observations[member];
                sum += observation.position.cast<double>();
                frames.insert(observation.frame_index);
                descriptors.push_back(NormalizedDescriptor(observation.descriptor));
                latestTime = std::max(latestTime, observation.timestamp);
            }
            const Eigen::Vector3f position =
                (sum / static_cast<double>(members.size())).cast<float>();
            const SpatialKey center = MakeSpatialKey(position, cell);
            const SpatialKey budget_voxel = MakeSpatialKey(position,config.landmark_budget_voxel_size_m);
            std::size_t found = kInvalidVisualFeatureIndex;
            int bestDistance = config.maximum_descriptor_distance + 1;
            float bestPositionDistance = cell + 1.f;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        const auto bucket = spatial.find(SpatialKey{
                            center.x + dx, center.y + dy, center.z + dz});
                        if (bucket == spatial.end()) continue;
                        for (const std::size_t index : bucket->second) {
                            const auto& feature = mFeatures[index];
                            if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
                                live_count >= config.max_features) continue;
                            const float distance = (feature.position - position).norm();
                            if (distance > cell) continue;
                            int descriptorDistance = 256;
                            for (const auto& measured : descriptors) {
                                descriptorDistance = std::min(descriptorDistance,
                                    HammingDistance(measured, feature.descriptor));
                                for (const auto& stored : feature.descriptors)
                                    descriptorDistance = std::min(descriptorDistance,
                                        HammingDistance(measured, stored));
                            }
                            if (descriptorDistance > config.maximum_descriptor_distance)
                                continue;
                            if (descriptorDistance < bestDistance ||
                                (descriptorDistance == bestDistance &&
                                 distance < bestPositionDistance)) {
                                found = index;
                                bestDistance = descriptorDistance;
                                bestPositionDistance = distance;
                            }
                        }
                    }
                }
            }
            if (found == kInvalidVisualFeatureIndex) {
                if (pass == 0) {
                    unmatched_tracks.insert(track.first);
                    continue;
                }
                if (live_count >= config.max_features || mFeatures.size() >= kMaximumSerializedFeatures) {
                    ++result.capacity_rejections;
                    continue;
                }
                if (live_voxel_counts[budget_voxel] >= config.maximum_new_landmarks_per_voxel) {
                    ++result.local_capacity_rejections;
                    continue;
                }
                VisualFeature feature;
                feature.position = position;
                feature.descriptor = descriptors.front().clone();
                feature.triangulation_position_sigma_m =
                    observations[members.front()].local_position_uncertainty_m;
                found = mFeatures.size();
                mFeatures.push_back(std::move(feature));
                mTransientMapPointIds.push_back(observations[members.front()].track_id);
                mLastObservationAssociationEvidence.emplace_back();
                mLastLifecycleEvidence.emplace_back();
                spatial[MakeSpatialKey(position, cell)].push_back(found);
                ++result.confirmed_features;
                ++live_count;
                ++live_voxel_counts[budget_voxel];
            } else {
                result.matched_existing_features += members.size();
            }
            VisualFeature& feature = mFeatures[found];
            if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE) {
                ++live_count;
                ++result.restored_features;
                ++live_voxel_counts[MakeSpatialKey(feature.position,config.landmark_budget_voxel_size_m)];
            }
            feature.lifecycle = VisualFeatureLifecycleState::ACTIVE;
            feature.globally_verified = true;
            feature.trusted_map_validation_count = std::max<uint32_t>(
                feature.trusted_map_validation_count,
                static_cast<uint32_t>(std::max<std::size_t>(2, frames.size())));
            feature.consecutive_failures = 0;
            feature.consecutive_successes = static_cast<uint32_t>(frames.size());
            for (const int frame : frames) {
                (void)frame;
                SaturatingIncrement(&feature.observations);
                SaturatingIncrement(&feature.successful_matches);
            }
            if (feature.source_count == 0 || feature.last_source_id != track.first.first)
                SaturatingIncrement(&feature.source_count);
            feature.last_source_id = track.first.first;
            feature.last_observation_time = latestTime;
            // Preserve the original representative and XYZ. Fill the small bank
            // with actual view descriptors without an all-views consensus veto.
            NormalizeDescriptorBank(&feature);
            for (const auto& descriptor : descriptors) {
                if (feature.descriptors.size() >= kMaximumFeatureDescriptors) break;
                const bool duplicate = std::any_of(feature.descriptors.begin(),
                    feature.descriptors.end(), [&](const cv::Mat& stored) {
                        return DescriptorEqual(stored, descriptor);
                    });
                if (!duplicate) feature.descriptors.push_back(descriptor.clone());
            }
            if (associations)
                for (const std::size_t member : members) (*associations)[member] = found;
        }
    }
    result.capacity_live_after = live_count;
    result.pending_clusters = 0;
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::UpdateConfirmedAppearances(
    const VisualFeatureObservationVector& observations,
    const VisualFeatureObservationAssociationVector& associations,
    const VisualFeatureAppearanceUpdateConfig& config,
    VisualFeatureAppearanceUpdateReport* report,
    std::string* error,
    VisualFeatureObservationAssociationVector* acceptedAssociations) {
    VisualFeatureAppearanceUpdateReport audit;
    audit.input_observations = observations.size();
    if (report) *report = audit;
    if (acceptedAssociations)
        acceptedAssociations->assign(observations.size(), kInvalidVisualFeatureIndex);
    if (observations.size() != associations.size() ||
        config.minimum_confirmations < 3 || config.minimum_frame_gap < 5 ||
        config.maximum_descriptor_distance < 0 ||
        config.maximum_descriptor_distance > 256 ||
        config.maximum_appearance_distance < 0 ||
        config.maximum_appearance_distance > 256) {
        return SetError(error, "invalid appearance observations or configuration");
    }
    using Identity = std::pair<uint32_t, int>;
    std::map<std::size_t, std::map<Identity, std::size_t>> rows;
    std::set<std::tuple<std::size_t, uint32_t, int>> conflicts;
    for (std::size_t index = 0; index < observations.size(); ++index) {
        const auto& observation = observations[index];
        const std::size_t featureIndex = associations[index];
        if (featureIndex >= mFeatures.size() || observation.frame_index < 0 ||
            !std::isfinite(observation.timestamp) || observation.timestamp < 0.0 ||
            !observation.position.allFinite() || !observation.pixel.allFinite() ||
            !observation.has_camera_center || !observation.camera_center.allFinite() ||
            observation.observation_origin != static_cast<uint8_t>(
                VisualObservationOrigin::POST_SCAN_PRIOR_APPEARANCE) ||
            observation.geometry_source != VisualObservationGeometrySource::UNKNOWN ||
            observation.triangulation_observations != 0 ||
            !UsableDescriptor(observation.descriptor)) {
            ++audit.invalid_observations;
            continue;
        }
        const VisualFeature& feature = mFeatures[featureIndex];
        int distance = HammingDistance(feature.descriptor, observation.descriptor);
        for (const cv::Mat& descriptor : feature.descriptors)
            distance = std::min(distance, HammingDistance(descriptor, observation.descriptor));
        if (!EligibleForObservationAssociation(feature.lifecycle) ||
            (feature.position - observation.position).norm() > 1.0e-6f ||
            distance > config.maximum_descriptor_distance) {
            ++audit.invalid_observations;
            continue;
        }
        ++audit.valid_observations;
        const Identity identity(observation.source_id, observation.frame_index);
        const auto conflictKey = std::make_tuple(featureIndex, identity.first, identity.second);
        if (conflicts.count(conflictKey)) continue;
        auto& featureRows = rows[featureIndex];
        const auto found = featureRows.find(identity);
        if (found == featureRows.end()) featureRows.emplace(identity, index);
        else {
            const auto& previous = observations[found->second];
            if (std::abs(previous.timestamp - observation.timestamp) > 1.0e-4 ||
                (previous.pixel - observation.pixel).norm() > 1.0e-4f ||
                HammingDistance(previous.descriptor, observation.descriptor) != 0) {
                featureRows.erase(found);
                conflicts.insert(conflictKey);
                ++audit.conflicting_observations;
            } else ++audit.duplicate_observations;
        }
    }
    for (const auto& featureRows : rows) {
        std::vector<std::size_t> bestRows;
        std::size_t bestIndependent = 0;
        int64_t bestCost = std::numeric_limits<int64_t>::max();
        std::size_t bestSeed = 0;
        for (const auto& seed : featureRows.second) {
            std::map<uint32_t, int> lastFrame;
            std::vector<std::size_t> compatible;
            std::size_t independent = 0;
            int64_t cost = 0;
            for (const auto& row : featureRows.second) {
                // One audited route must supply the full three-view support;
                // isolated observations from unrelated scans are insufficient.
                if (row.first.first != seed.first.first) continue;
                const int distance = HammingDistance(observations[seed.second].descriptor,
                                                     observations[row.second].descriptor);
                if (distance > config.maximum_appearance_distance) continue;
                compatible.push_back(row.second);
                const auto previous = lastFrame.find(row.first.first);
                if (previous == lastFrame.end() ||
                    static_cast<int64_t>(row.first.second) - previous->second >=
                        config.minimum_frame_gap) {
                    lastFrame[row.first.first] = row.first.second;
                    ++independent;
                    cost += distance;
                }
            }
            if (independent > bestIndependent ||
                (independent == bestIndependent && cost < bestCost)) {
                bestIndependent = independent;
                bestCost = cost;
                bestSeed = seed.second;
                bestRows = std::move(compatible);
            }
        }
        if (bestIndependent < static_cast<std::size_t>(config.minimum_confirmations)) {
            ++audit.features_rejected_support;
            continue;
        }
        ++audit.features_supported;
        for (const std::size_t row : bestRows) {
            if (acceptedAssociations) (*acceptedAssociations)[row] = featureRows.first;
            ++audit.accepted_observations;
        }
        VisualFeature& feature = mFeatures[featureRows.first];
        const cv::Mat candidate = NormalizedDescriptor(observations[bestSeed].descriptor);
        std::vector<cv::Mat> bank{NormalizedDescriptor(feature.descriptor)};
        for (const cv::Mat& descriptor : feature.descriptors) {
            bool duplicate = false;
            for (const cv::Mat& existing : bank)
                duplicate = duplicate || DescriptorEqual(existing, descriptor);
            if (!duplicate && UsableDescriptor(descriptor) &&
                bank.size() < kMaximumFeatureDescriptors)
                bank.push_back(NormalizedDescriptor(descriptor));
        }
        int candidateIsolation = 256;
        for (const cv::Mat& descriptor : bank)
            candidateIsolation = std::min(candidateIsolation, HammingDistance(candidate, descriptor));
        if (candidateIsolation == 0) {
            ++audit.duplicate_appearances;
            continue;
        }
        if (bank.size() < kMaximumFeatureDescriptors) {
            bank.push_back(candidate);
            ++audit.descriptor_rows_added;
        } else {
            std::size_t redundant = 1;
            int minimumIsolation = 257;
            for (std::size_t slot = 1; slot < bank.size(); ++slot) {
                int isolation = 256;
                for (std::size_t other = 0; other < bank.size(); ++other)
                    if (other != slot)
                        isolation = std::min(isolation, HammingDistance(bank[slot], bank[other]));
                if (isolation < minimumIsolation) {
                    minimumIsolation = isolation;
                    redundant = slot;
                }
            }
            if (candidateIsolation <= minimumIsolation) {
                ++audit.saturated_appearances_preserved;
                continue;
            }
            bank[redundant] = candidate;
            ++audit.descriptor_rows_replaced;
        }
        // Only this bank assignment is authorized; do not call normal 3-D
        // association/refinement or lifecycle verification from this API.
        feature.descriptors = std::move(bank);
        ++audit.features_refreshed;
    }
    if (report) *report = audit;
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::ApplyLifecycleEvidence(
    const VisualFeatureLifecycleEvidenceVector& evidence,
    const VisualFeatureLifecycleConfig& requestedConfig,
    VisualFeatureLifecycleReport* report,
    std::string* error) {
    VisualFeatureLifecycleReport localReport;
    VisualFeatureLifecycleReport& result = report ? *report : localReport;
    result = VisualFeatureLifecycleReport();
    result.input_evidence = evidence.size();

    VisualFeatureLifecycleConfig config = requestedConfig;
    config.failures_to_uncertain = std::max(1, config.failures_to_uncertain);
    config.failures_to_obsolete = std::max(
        config.failures_to_uncertain, config.failures_to_obsolete);
    config.successes_to_reactivate = std::max(1, config.successes_to_reactivate);
    config.minimum_failure_frame_gap = std::max(
        1, config.minimum_failure_frame_gap);
    if (!std::isfinite(config.maximum_viewpoint_angle_deg)) {
        config.maximum_viewpoint_angle_deg = 60.0f;
    }
    config.maximum_viewpoint_angle_deg = std::max(
        0.0f, std::min(180.0f, config.maximum_viewpoint_angle_deg));
    if (mLastLifecycleEvidence.size() != mFeatures.size()) {
        mLastLifecycleEvidence.assign(mFeatures.size(), LifecycleEvidenceStamp());
    }

    // One feature/source/frame identifies an image measurement. A different
    // scan may legitimately reuse the same frame number. Duplicate copies
    // from the same scan still cannot advance a state more than once.
    std::set<std::tuple<std::size_t, uint32_t, int>> seenFrames;
    for (const VisualFeatureLifecycleEvidence& item : evidence) {
        if (item.feature_index >= mFeatures.size()) {
            ++result.invalid_evidence;
            continue;
        }
        if (item.frame_index >= 0 &&
            !seenFrames.insert(std::make_tuple(item.feature_index,
                                               item.source_id,
                                               item.frame_index)).second) {
            continue;
        }
        if (!ValidLastObservationTime(item.timestamp) ||
            !ValidOptionalNonnegative(item.reprojection_error_px) ||
            !ValidOptionalNonnegative(item.position_error_m) ||
            (item.reference_viewpoint_known &&
             (!std::isfinite(item.minimum_viewpoint_angle_deg) ||
              item.minimum_viewpoint_angle_deg < 0.0f ||
              item.minimum_viewpoint_angle_deg > 180.0f))) {
            ++result.invalid_evidence;
            continue;
        }
        if (!item.predicted_visible) {
            ++result.ignored_unobserved;
            continue;
        }
        ++result.visible_evidence;

        // Positive evidence is independent of viewing direction: a real
        // descriptor/geometric match can reactivate a landmark from a newly
        // observed direction. Only misses are filtered by this policy.
        if (!item.matched) {
            if (item.reference_viewpoint_known) {
                ++result.viewpoint_checked;
                if (item.minimum_viewpoint_angle_deg <=
                    config.maximum_viewpoint_angle_deg) {
                    ++result.viewpoint_compatible;
                } else if (config.require_viewpoint_compatibility) {
                    ++result.viewpoint_suppressed;
                    continue;
                }
            } else {
                ++result.viewpoint_unknown;
                if (config.require_viewpoint_compatibility) {
                    ++result.viewpoint_suppressed;
                    continue;
                }
            }
        }

        VisualFeature& feature = mFeatures[item.feature_index];
        LifecycleEvidenceStamp& stamp =
            mLastLifecycleEvidence[item.feature_index];
        const bool sameSource = stamp.valid &&
            stamp.source_id == item.source_id;
        bool temporallyClose = false;
        if (sameSource && item.frame_index >= 0 && stamp.frame_index >= 0) {
            temporallyClose = item.frame_index - stamp.frame_index <
                config.minimum_failure_frame_gap;
        } else if (sameSource && std::isfinite(item.timestamp) &&
                   item.timestamp >= 0.0 && stamp.timestamp >= 0.0) {
            const double minimumGap = 0.001 * static_cast<double>(
                config.minimum_failure_frame_gap);
            temporallyClose = item.timestamp - stamp.timestamp < minimumGap;
        }
        if (!item.matched && temporallyClose) {
            ++result.temporally_suppressed;
            continue;
        }
        stamp.frame_index = item.frame_index;
        stamp.timestamp = item.timestamp;
        stamp.source_id = item.source_id;
        stamp.valid = true;
        if (item.matched) {
            ++result.matched_evidence;
            SaturatingIncrement(&feature.successful_matches);
            SaturatingIncrement(&feature.observations);
            feature.consecutive_failures = 0;
            SaturatingIncrement(&feature.consecutive_successes);
            if (item.timestamp >= 0.0) {
                feature.last_observation_time = item.timestamp;
            }
            if (feature.source_count == 0 ||
                item.source_id != feature.last_source_id) {
                SaturatingIncrement(&feature.source_count);
                feature.last_source_id = item.source_id;
            }
            const uint32_t supportCount = feature.successful_matches;
            if (item.reprojection_error_px >= 0.0f) {
                UpdateRunningStatistic(item.reprojection_error_px, supportCount,
                                       &feature.mean_reprojection_error_px,
                                       &feature.reprojection_error_variance_px2);
            }
            if (item.position_error_m >= 0.0f) {
                UpdateRunningStatistic(item.position_error_m, supportCount,
                                       &feature.mean_position_error_m,
                                       &feature.position_error_variance_m2);
            }
            if (item.trusted_map_validation &&
                (!feature.globally_verified || config.allow_verified_revalidation)) {
                const bool firstValidation =
                    feature.trusted_map_validation_count == 0;
                const bool newSource = !firstValidation &&
                    item.source_id !=
                        feature.last_trusted_validation_source_id;
                const bool separatedFrame = !firstValidation &&
                    item.frame_index >= 0 &&
                    feature.last_trusted_validation_frame >= 0 &&
                    item.frame_index -
                            feature.last_trusted_validation_frame >= 5;
                if (firstValidation || newSource || separatedFrame) {
                    SaturatingIncrement(
                        &feature.trusted_map_validation_count);
                    feature.last_trusted_validation_source_id =
                        item.source_id;
                    feature.last_trusted_validation_frame =
                        item.frame_index;
                    if (feature.trusted_map_validation_count >= static_cast<uint32_t>(
                            std::max(2, config.minimum_trusted_validation_count)) &&
                        !feature.globally_verified) {
                        feature.globally_verified = true;
                        ++result.newly_verified;
                    }
                }
            }
            if ((feature.lifecycle == VisualFeatureLifecycleState::UNCERTAIN ||
                 (config.allow_obsolete_reactivation &&
                  feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE)) &&
                feature.consecutive_successes >=
                    static_cast<uint32_t>(config.successes_to_reactivate)) {
                feature.lifecycle = VisualFeatureLifecycleState::ACTIVE;
                ++result.reactivated;
            }
            continue;
        }

        feature.consecutive_successes = 0;
        SaturatingIncrement(&feature.consecutive_failures);
        if (feature.lifecycle == VisualFeatureLifecycleState::ACTIVE &&
            feature.consecutive_failures >=
                static_cast<uint32_t>(config.failures_to_uncertain)) {
            feature.lifecycle = VisualFeatureLifecycleState::UNCERTAIN;
            ++result.became_uncertain;
        }
        if (feature.lifecycle == VisualFeatureLifecycleState::UNCERTAIN &&
            feature.consecutive_failures >=
                static_cast<uint32_t>(config.failures_to_obsolete)) {
            feature.lifecycle = VisualFeatureLifecycleState::OBSOLETE;
            ++result.became_obsolete;
        }
    }
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::MarkFeatureObsolete(std::size_t featureIndex,
                                            std::string* error) {
    if (featureIndex >= mFeatures.size()) {
        return SetError(error, "feature index is out of range");
    }
    if (mFeatures[featureIndex].lifecycle !=
        VisualFeatureLifecycleState::REPLACED) {
        mFeatures[featureIndex].lifecycle =
            VisualFeatureLifecycleState::OBSOLETE;
    }
    if (error) error->clear();
    return true;
}

bool VisualFeatureMap::MarkFeatureReplaced(std::size_t featureIndex,
                                            std::string* error) {
    if (featureIndex >= mFeatures.size()) {
        return SetError(error, "feature index is out of range");
    }
    mFeatures[featureIndex].lifecycle =
        VisualFeatureLifecycleState::REPLACED;
    if (error) error->clear();
    return true;
}

void VisualFeatureMap::Clear() {
    mFeatures.clear();
    mPendingClusters.clear();
    mLastObservationAssociationEvidence.clear();
    mTransientMapPointIds.clear();
    mLastLifecycleEvidence.clear();
}

uint64_t VisualFeatureMap::PrefixFingerprint(std::size_t count) const {
    const std::size_t limit = std::min(count, mFeatures.size());
    uint64_t hash = 1469598103934665603ull;
    hash = Fnv1aUpdate(hash, &limit, sizeof(limit));
    for (std::size_t index = 0; index < limit; ++index) {
        const VisualFeature& feature = mFeatures[index];
        hash = Fnv1aUpdate(hash, feature.position.data(),
                           sizeof(float) * 3);
        const cv::Mat descriptor = feature.descriptor.reshape(1, 1);
        if (UsableDescriptor(descriptor)) {
            hash = Fnv1aUpdate(hash, descriptor.ptr<unsigned char>(0),
                               kDescriptorBytes);
        }
    }
    return hash;
}

}  // namespace ORB_SLAM3
