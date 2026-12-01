#include "SparseRgbVoxelEvidence.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ORB_SLAM3 {
namespace {

constexpr float kPi = 3.14159265358979323846f;

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

cv::Mat NormalizedDescriptor(const cv::Mat& descriptor) {
    return descriptor.reshape(1, 1).clone();
}

std::size_t MixHash(std::size_t seed, uint64_t value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33;
    return seed ^ (static_cast<std::size_t>(value) +
                   static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) +
                   (seed << 6) + (seed >> 2));
}

struct VoxelKeyHash {
    std::size_t operator()(const SparseRgbVoxelKey& key) const {
        std::size_t result = 0;
        result = MixHash(result, static_cast<uint64_t>(key.x));
        result = MixHash(result, static_cast<uint64_t>(key.y));
        result = MixHash(result, static_cast<uint64_t>(key.z));
        return result;
    }
};

struct TrackKey {
    uint32_t source_id = 0;
    uint64_t bridge_generation = 0;
    uint64_t segment_id = 0;
    uint64_t track_id = kInvalidVisualTrackId;

    bool operator==(const TrackKey& other) const {
        return source_id == other.source_id &&
               bridge_generation == other.bridge_generation &&
               segment_id == other.segment_id &&
               track_id == other.track_id;
    }
};

struct TrackKeyHash {
    std::size_t operator()(const TrackKey& key) const {
        std::size_t result = 0;
        result = MixHash(result, key.source_id);
        result = MixHash(result, key.bridge_generation);
        result = MixHash(result, key.segment_id);
        result = MixHash(result, key.track_id);
        return result;
    }
};

struct SegmentKey {
    uint32_t source_id = 0;
    uint64_t bridge_generation = 0;
    uint64_t segment_id = 0;

    bool operator==(const SegmentKey& other) const {
        return source_id == other.source_id &&
               bridge_generation == other.bridge_generation &&
               segment_id == other.segment_id;
    }
};

struct SegmentKeyHash {
    std::size_t operator()(const SegmentKey& key) const {
        std::size_t result = 0;
        result = MixHash(result, key.source_id);
        result = MixHash(result, key.bridge_generation);
        result = MixHash(result, key.segment_id);
        return result;
    }
};

using ObservationVector = std::vector<
    VisualFeatureObservation,
    Eigen::aligned_allocator<VisualFeatureObservation>>;

struct TrackCandidate {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    TrackKey key;
    ObservationVector observations;
    std::set<std::pair<int, int64_t>> temporal_keys;
};

struct AcceptedTrack {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    TrackKey key;
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    float position_rmse_m = 0.0f;
    float mean_descriptor_distance = 0.0f;
    float maximum_descriptor_distance = 0.0f;
    float maximum_camera_baseline_m = 0.0f;
    float maximum_view_angle_deg = 0.0f;
    std::size_t view_bin_count = 0;
    std::size_t unique_observation_count = 0;
    uint32_t maximum_triangulation_observations = 0;
    float maximum_position_uncertainty_m = -1.0f;
    int maximum_anchor_age_frames = -1;
    std::size_t missing_anchor_age_observations = 0;
    ObservationVector observations;
};

using TrackCandidateVector = std::vector<
    TrackCandidate, Eigen::aligned_allocator<TrackCandidate>>;
using AcceptedTrackVector = std::vector<
    AcceptedTrack, Eigen::aligned_allocator<AcceptedTrack>>;
using PositionVector = std::vector<
    Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>;

bool ValidOptionalUncertainty(float value) {
    return std::isfinite(value) && value >= -1.0f;
}

float Quantile(std::vector<float>* sortedValues, float quantile) {
    if (!sortedValues || sortedValues->empty()) return 0.0f;
    const float bounded = std::max(0.0f, std::min(1.0f, quantile));
    const float index = bounded *
        static_cast<float>(sortedValues->size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(index));
    const std::size_t upper = std::min(
        lower + 1, sortedValues->size() - 1);
    const float ratio = index - static_cast<float>(lower);
    return (1.0f - ratio) * (*sortedValues)[lower] +
        ratio * (*sortedValues)[upper];
}

void SummarizeUncertainty(std::vector<float> values,
                          SparseRgbUncertaintySummary* summary) {
    if (!summary) return;
    *summary = SparseRgbUncertaintySummary();
    values.erase(std::remove_if(
        values.begin(), values.end(), [](float value) {
            return !std::isfinite(value) || value < 0.0f;
        }), values.end());
    if (values.empty()) return;
    std::sort(values.begin(), values.end());
    summary->sample_count = values.size();
    summary->p50_m = Quantile(&values, 0.50f);
    summary->p95_m = Quantile(&values, 0.95f);
    summary->maximum_m = values.back();
}

bool PointToVoxel(const Eigen::Vector3f& point,
                 float voxel_size_m,
                 SparseRgbVoxelKey* key) {
    if (!key || !point.allFinite() || !std::isfinite(voxel_size_m) ||
        voxel_size_m <= 0.0f) {
        return false;
    }
    const double limit =
        static_cast<double>(std::numeric_limits<int64_t>::max()) * 0.999;
    const auto Coordinate = [&](float value, int64_t* output) {
        const double quotient = std::floor(
            static_cast<double>(value) / static_cast<double>(voxel_size_m));
        if (!std::isfinite(quotient) || std::abs(quotient) > limit) {
            return false;
        }
        *output = static_cast<int64_t>(quotient);
        return true;
    };
    return Coordinate(point.x(), &key->x) &&
           Coordinate(point.y(), &key->y) &&
           Coordinate(point.z(), &key->z);
}

std::pair<int, int64_t> TemporalKey(
    const VisualFeatureObservation& observation) {
    if (observation.frame_index >= 0) {
        return std::make_pair(0,
                              static_cast<int64_t>(observation.frame_index));
    }
    const double scaled = observation.timestamp * 1000000.0;
    if (!std::isfinite(scaled) ||
        scaled < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
        scaled > static_cast<double>(std::numeric_limits<int64_t>::max())) {
        return std::make_pair(1, std::numeric_limits<int64_t>::min());
    }
    return std::make_pair(1, static_cast<int64_t>(std::llround(scaled)));
}

cv::Mat MajorityDescriptor(const ObservationVector& observations) {
    cv::Mat result(1, 32, CV_8U, cv::Scalar(0));
    if (observations.empty()) return result;
    for (int column = 0; column < 32; ++column) {
        unsigned char value = 0;
        for (int bit = 0; bit < 8; ++bit) {
            std::size_t ones = 0;
            for (const VisualFeatureObservation& observation : observations) {
                const cv::Mat descriptor = observation.descriptor.reshape(1, 1);
                if ((descriptor.at<unsigned char>(0, column) & (1u << bit)) !=
                    0u) {
                    ++ones;
                }
            }
            if (2 * ones >= observations.size()) {
                value = static_cast<unsigned char>(value | (1u << bit));
            }
        }
        result.at<unsigned char>(0, column) = value;
    }
    return result;
}

float ApproximateMaximumDistance(const PositionVector& positions) {
    if (positions.size() < 2) return 0.0f;
    const auto FarthestFrom = [&](const Eigen::Vector3f& center) {
        std::size_t best = 0;
        float bestDistance = -1.0f;
        for (std::size_t index = 0; index < positions.size(); ++index) {
            const float distance = (positions[index] - center).squaredNorm();
            if (std::isfinite(distance) && distance > bestDistance) {
                bestDistance = distance;
                best = index;
            }
        }
        return best;
    };
    const std::size_t first = FarthestFrom(positions.front());
    const std::size_t second = FarthestFrom(positions[first]);
    return (positions[first] - positions[second]).norm();
}

float ApproximateMaximumAngleDeg(const PositionVector& directions) {
    if (directions.size() < 2) return 0.0f;
    const auto FarthestFrom = [&](const Eigen::Vector3f& direction) {
        std::size_t best = 0;
        float smallestDot = 2.0f;
        for (std::size_t index = 0; index < directions.size(); ++index) {
            const float dot = direction.dot(directions[index]);
            if (std::isfinite(dot) && dot < smallestDot) {
                smallestDot = dot;
                best = index;
            }
        }
        return best;
    };
    const std::size_t first = FarthestFrom(directions.front());
    const std::size_t second = FarthestFrom(directions[first]);
    const float dot = std::max(-1.0f, std::min(
        1.0f, directions[first].dot(directions[second])));
    return std::acos(dot) * 180.0f / kPi;
}

int ViewBin(const Eigen::Vector3f& direction,
            int azimuth_bins,
            int elevation_bins) {
    const float azimuth = std::atan2(direction.y(), direction.x());
    const float elevation = std::asin(std::max(
        -1.0f, std::min(1.0f, direction.z())));
    int azimuthBin = static_cast<int>(std::floor(
        (azimuth + kPi) * static_cast<float>(azimuth_bins) /
        (2.0f * kPi)));
    int elevationBin = static_cast<int>(std::floor(
        (elevation + 0.5f * kPi) * static_cast<float>(elevation_bins) /
        kPi));
    azimuthBin = std::max(0, std::min(azimuth_bins - 1, azimuthBin));
    elevationBin = std::max(0,
                            std::min(elevation_bins - 1, elevationBin));
    return elevationBin * azimuth_bins + azimuthBin;
}

void ComputeViewStatistics(const ObservationVector& observations,
                           const Eigen::Vector3f& point,
                           int azimuth_bins,
                           int elevation_bins,
                           float* maximum_baseline_m,
                           float* maximum_angle_deg,
                           std::size_t* view_bin_count) {
    PositionVector cameraCenters;
    PositionVector directions;
    std::unordered_set<int> bins;
    cameraCenters.reserve(observations.size());
    directions.reserve(observations.size());
    for (const VisualFeatureObservation& observation : observations) {
        if (!observation.has_camera_center ||
            !observation.camera_center.allFinite()) {
            continue;
        }
        Eigen::Vector3f direction = observation.camera_center - point;
        const float norm = direction.norm();
        if (!std::isfinite(norm) || norm <= 1e-5f) continue;
        direction /= norm;
        cameraCenters.push_back(observation.camera_center);
        directions.push_back(direction);
        bins.insert(ViewBin(direction, azimuth_bins, elevation_bins));
    }
    if (maximum_baseline_m) {
        *maximum_baseline_m = ApproximateMaximumDistance(cameraCenters);
    }
    if (maximum_angle_deg) {
        *maximum_angle_deg = ApproximateMaximumAngleDeg(directions);
    }
    if (view_bin_count) *view_bin_count = bins.size();
}

ObservationVector LimitObservations(const ObservationVector& observations,
                                    std::size_t maximum) {
    if (observations.size() <= maximum) return observations;
    ObservationVector selected;
    selected.reserve(maximum);
    if (maximum == 1) {
        selected.push_back(observations.front());
        return selected;
    }
    for (std::size_t index = 0; index < maximum; ++index) {
        const std::size_t source =
            (index * (observations.size() - 1)) / (maximum - 1);
        selected.push_back(observations[source]);
    }
    return selected;
}

bool ObservationLess(const VisualFeatureObservation& left,
                     const VisualFeatureObservation& right) {
    if (left.frame_index >= 0 || right.frame_index >= 0) {
        if (left.frame_index != right.frame_index) {
            return left.frame_index < right.frame_index;
        }
    } else if (left.timestamp != right.timestamp) {
        return left.timestamp < right.timestamp;
    }
    if (left.source_id != right.source_id) {
        return left.source_id < right.source_id;
    }
    if (left.bridge_generation != right.bridge_generation) {
        return left.bridge_generation < right.bridge_generation;
    }
    if (left.segment_id != right.segment_id) {
        return left.segment_id < right.segment_id;
    }
    return left.track_id < right.track_id;
}

struct VoxelBundle {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    SparseRgbVoxelEvidence evidence;
    std::vector<std::size_t> track_indices;
};

using VoxelBundleVector = std::vector<
    VoxelBundle, Eigen::aligned_allocator<VoxelBundle>>;

struct SegmentVoxelAccumulator {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    SparseRgbVoxelKey key;
    Eigen::Vector3f position_sum = Eigen::Vector3f::Zero();
    std::size_t track_count = 0;
};

using SegmentVoxelAccumulatorVector = std::vector<
    SegmentVoxelAccumulator,
    Eigen::aligned_allocator<SegmentVoxelAccumulator>>;

struct SegmentCandidate {
    SegmentKey key;
    std::size_t qualified_tracks = 0;
    int maximum_anchor_age_frames = -1;
    std::size_t missing_anchor_age_observations = 0;
    std::unordered_map<SparseRgbVoxelKey, std::size_t, VoxelKeyHash>
        voxel_indices;
    SegmentVoxelAccumulatorVector voxels;
};

}  // namespace

SparseRgbVoxelEvidenceAccumulator::SparseRgbVoxelEvidenceAccumulator(
    SparseRgbVoxelEvidenceConfig config)
    : mConfig(config) {
    if (!std::isfinite(mConfig.voxel_size_m) ||
        mConfig.voxel_size_m <= 0.0f) {
        mConfig.voxel_size_m = 0.20f;
    }
    mConfig.minimum_track_observation_frames = std::max(
        2, mConfig.minimum_track_observation_frames);
    mConfig.minimum_triangulation_observations = std::max(
        2, mConfig.minimum_triangulation_observations);
    if (!std::isfinite(mConfig.maximum_track_position_rmse_m) ||
        mConfig.maximum_track_position_rmse_m <= 0.0f) {
        mConfig.maximum_track_position_rmse_m = 0.08f;
    }
    mConfig.maximum_track_descriptor_distance = std::max(
        0, std::min(256, mConfig.maximum_track_descriptor_distance));
    if (!std::isfinite(mConfig.maximum_position_uncertainty_m) ||
        mConfig.maximum_position_uncertainty_m <= 0.0f) {
        mConfig.maximum_position_uncertainty_m = 0.25f;
    }
    if (!std::isfinite(mConfig.minimum_camera_baseline_m) ||
        mConfig.minimum_camera_baseline_m < 0.0f) {
        mConfig.minimum_camera_baseline_m = 0.05f;
    }
    if (!std::isfinite(mConfig.minimum_view_angle_deg) ||
        mConfig.minimum_view_angle_deg < 0.0f) {
        mConfig.minimum_view_angle_deg = 0.5f;
    }
    mConfig.view_azimuth_bins = std::max(1, mConfig.view_azimuth_bins);
    mConfig.view_elevation_bins = std::max(1, mConfig.view_elevation_bins);
    mConfig.maximum_observations_per_track = std::max<std::size_t>(
        static_cast<std::size_t>(mConfig.minimum_track_observation_frames),
        mConfig.maximum_observations_per_track);
    mConfig.reference_overlap_radius_voxels = std::max(
        0, mConfig.reference_overlap_radius_voxels);
    if (!std::isfinite(mConfig.maximum_reference_distance_m) ||
        mConfig.maximum_reference_distance_m <= 0.0f) {
        mConfig.maximum_reference_distance_m = 0.30f;
    }
    if (!std::isfinite(mConfig.minimum_reference_overlap_ratio)) {
        mConfig.minimum_reference_overlap_ratio = 0.05f;
    }
    mConfig.minimum_reference_overlap_ratio = std::max(
        0.0f, std::min(1.0f, mConfig.minimum_reference_overlap_ratio));
    mConfig.maximum_segment_anchor_age_frames = std::max(
        0, mConfig.maximum_segment_anchor_age_frames);
    if (!std::isfinite(mConfig.minimum_segment_overlap_ratio)) {
        mConfig.minimum_segment_overlap_ratio = 0.50f;
    }
    mConfig.minimum_segment_overlap_ratio = std::max(
        0.0f, std::min(1.0f, mConfig.minimum_segment_overlap_ratio));
}

bool SparseRgbVoxelEvidenceAccumulator::Audit(
    const VisualFeatureObservationVector& observations,
    const VisualFeatureVector& reference_features,
    VisualFeatureObservationVector* accepted_observations,
    SparseRgbVoxelAuditReport* report,
    std::string* error) {
    if (!accepted_observations) {
        if (error) *error = "null sparse RGB voxel audit output";
        return false;
    }
    accepted_observations->clear();
    mVoxels.clear();
    SparseRgbVoxelAuditReport localReport;
    SparseRgbVoxelAuditReport& result = report ? *report : localReport;
    result = SparseRgbVoxelAuditReport();
    result.input_observations = observations.size();
    result.segment_gate_enabled = mConfig.segment_gate_enabled;

    std::vector<float> positionUncertainties;
    std::vector<float> localPositionUncertainties;
    std::vector<float> bridgeTranslationUncertainties;
    std::vector<float> bridgeRotationUncertainties;
    std::vector<float> trackMaximumUncertainties;
    positionUncertainties.reserve(observations.size());
    localPositionUncertainties.reserve(observations.size());
    bridgeTranslationUncertainties.reserve(observations.size());
    bridgeRotationUncertainties.reserve(observations.size());

    TrackCandidateVector candidates;
    std::unordered_map<TrackKey, std::size_t, TrackKeyHash> candidateIndex;
    candidates.reserve(observations.size() / 3 + 1);
    for (const VisualFeatureObservation& observation : observations) {
        if (!observation.position.allFinite() ||
            !UsableDescriptor(observation.descriptor) ||
            (observation.frame_index < 0 &&
             !std::isfinite(observation.timestamp)) ||
            !ValidOptionalUncertainty(
                observation.local_position_uncertainty_m) ||
            !ValidOptionalUncertainty(
                observation.bridge_translation_uncertainty_m) ||
            !ValidOptionalUncertainty(
                observation.bridge_rotation_uncertainty_m) ||
            !ValidOptionalUncertainty(observation.position_uncertainty_m) ||
            (observation.has_camera_center &&
             !observation.camera_center.allFinite())) {
            ++result.invalid_observations;
            continue;
        }
        SparseRgbVoxelKey observationKey;
        if (!PointToVoxel(observation.position, mConfig.voxel_size_m,
                          &observationKey)) {
            ++result.invalid_observations;
            continue;
        }
        ++result.valid_observations;
        if (observation.track_id == kInvalidVisualTrackId) {
            ++result.missing_track_identity_observations;
            continue;
        }
        const TrackKey key{observation.source_id,
                           observation.bridge_generation,
                           observation.segment_id,
                           observation.track_id};
        auto inserted = candidateIndex.emplace(key, candidates.size());
        if (inserted.second) {
            TrackCandidate candidate;
            candidate.key = key;
            candidates.push_back(std::move(candidate));
        }
        TrackCandidate& candidate = candidates[inserted.first->second];
        const std::pair<int, int64_t> temporalKey = TemporalKey(observation);
        if (!candidate.temporal_keys.insert(temporalKey).second) {
            ++result.duplicate_observations;
            continue;
        }
        VisualFeatureObservation stored = observation;
        stored.descriptor = NormalizedDescriptor(observation.descriptor);
        candidate.observations.push_back(std::move(stored));
        if (observation.position_uncertainty_m >= 0.0f) {
            positionUncertainties.push_back(
                observation.position_uncertainty_m);
        }
        if (observation.local_position_uncertainty_m >= 0.0f) {
            localPositionUncertainties.push_back(
                observation.local_position_uncertainty_m);
        }
        if (observation.bridge_translation_uncertainty_m >= 0.0f) {
            bridgeTranslationUncertainties.push_back(
                observation.bridge_translation_uncertainty_m);
        }
        if (observation.bridge_rotation_uncertainty_m >= 0.0f) {
            bridgeRotationUncertainties.push_back(
                observation.bridge_rotation_uncertainty_m);
        }
    }
    result.candidate_tracks = candidates.size();
    SummarizeUncertainty(std::move(positionUncertainties),
                         &result.position_uncertainty);
    SummarizeUncertainty(std::move(localPositionUncertainties),
                         &result.local_position_uncertainty);
    SummarizeUncertainty(std::move(bridgeTranslationUncertainties),
                         &result.bridge_translation_uncertainty);
    SummarizeUncertainty(std::move(bridgeRotationUncertainties),
                         &result.bridge_rotation_uncertainty);

    AcceptedTrackVector acceptedTracks;
    acceptedTracks.reserve(candidates.size());
    for (TrackCandidate& candidate : candidates) {
        std::sort(candidate.observations.begin(), candidate.observations.end(),
                  ObservationLess);
        if (candidate.observations.size() <
            static_cast<std::size_t>(
                mConfig.minimum_track_observation_frames)) {
            ++result.tracks_rejected_short;
            continue;
        }

        uint32_t triangulationSupport = 0;
        bool triangulated = false;
        for (const VisualFeatureObservation& observation :
             candidate.observations) {
            triangulationSupport = std::max(
                triangulationSupport,
                observation.triangulation_observations);
            triangulated = triangulated ||
                observation.geometry_source ==
                    VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
        }
        if (!triangulated ||
            triangulationSupport < static_cast<uint32_t>(
                mConfig.minimum_triangulation_observations)) {
            ++result.tracks_rejected_geometry;
            continue;
        }

        AcceptedTrack accepted;
        accepted.key = candidate.key;
        accepted.unique_observation_count = candidate.observations.size();
        accepted.maximum_triangulation_observations = triangulationSupport;
        for (const VisualFeatureObservation& observation :
             candidate.observations) {
            accepted.centroid += observation.position;
        }
        accepted.centroid /=
            static_cast<float>(candidate.observations.size());
        float squaredResidualSum = 0.0f;
        float maximumResidual = 0.0f;
        for (const VisualFeatureObservation& observation :
             candidate.observations) {
            const float residual =
                (observation.position - accepted.centroid).norm();
            squaredResidualSum += residual * residual;
            maximumResidual = std::max(maximumResidual, residual);
        }
        accepted.position_rmse_m = std::sqrt(
            squaredResidualSum /
            static_cast<float>(candidate.observations.size()));
        if (!std::isfinite(accepted.position_rmse_m) ||
            accepted.position_rmse_m >
                mConfig.maximum_track_position_rmse_m ||
            maximumResidual >
                2.0f * mConfig.maximum_track_position_rmse_m) {
            ++result.tracks_rejected_residual;
            continue;
        }

        float maximumUncertainty = -1.0f;
        for (const VisualFeatureObservation& observation :
             candidate.observations) {
            if (observation.position_uncertainty_m >= 0.0f) {
                maximumUncertainty = std::max(
                    maximumUncertainty,
                    observation.position_uncertainty_m);
            }
            if (observation.anchor_age_frames < 0) {
                ++accepted.missing_anchor_age_observations;
            } else {
                accepted.maximum_anchor_age_frames = std::max(
                    accepted.maximum_anchor_age_frames,
                    observation.anchor_age_frames);
            }
        }
        if (maximumUncertainty >= 0.0f) {
            trackMaximumUncertainties.push_back(maximumUncertainty);
        }
        accepted.maximum_position_uncertainty_m = maximumUncertainty;
        if (maximumUncertainty > mConfig.maximum_position_uncertainty_m) {
            ++result.tracks_rejected_uncertainty;
            continue;
        }

        const cv::Mat representative = MajorityDescriptor(
            candidate.observations);
        float descriptorSum = 0.0f;
        for (const VisualFeatureObservation& observation :
             candidate.observations) {
            const float distance = static_cast<float>(cv::norm(
                observation.descriptor.reshape(1, 1), representative,
                cv::NORM_HAMMING));
            descriptorSum += distance;
            accepted.maximum_descriptor_distance = std::max(
                accepted.maximum_descriptor_distance, distance);
        }
        accepted.mean_descriptor_distance = descriptorSum /
            static_cast<float>(candidate.observations.size());
        if (!std::isfinite(accepted.mean_descriptor_distance) ||
            accepted.maximum_descriptor_distance >
                static_cast<float>(
                    mConfig.maximum_track_descriptor_distance)) {
            ++result.tracks_rejected_descriptor;
            continue;
        }

        ComputeViewStatistics(
            candidate.observations, accepted.centroid,
            mConfig.view_azimuth_bins, mConfig.view_elevation_bins,
            &accepted.maximum_camera_baseline_m,
            &accepted.maximum_view_angle_deg,
            &accepted.view_bin_count);
        if (accepted.maximum_camera_baseline_m <
                mConfig.minimum_camera_baseline_m ||
            accepted.maximum_view_angle_deg <
                mConfig.minimum_view_angle_deg) {
            ++result.tracks_rejected_view;
            continue;
        }

        accepted.observations = LimitObservations(
            candidate.observations,
            mConfig.maximum_observations_per_track);
        acceptedTracks.push_back(std::move(accepted));
    }
    result.tracks_accepted = acceptedTracks.size();
    SummarizeUncertainty(std::move(trackMaximumUncertainties),
                         &result.track_max_position_uncertainty);

    std::unordered_map<SparseRgbVoxelKey, std::vector<std::size_t>,
                       VoxelKeyHash> voxelTrackIndices;
    for (std::size_t index = 0; index < acceptedTracks.size(); ++index) {
        SparseRgbVoxelKey key;
        if (PointToVoxel(acceptedTracks[index].centroid,
                         mConfig.voxel_size_m, &key)) {
            voxelTrackIndices[key].push_back(index);
        }
    }

    using ReferenceBucket = std::vector<
        Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>;
    std::unordered_map<SparseRgbVoxelKey, ReferenceBucket, VoxelKeyHash>
        referenceIndex;
    for (const VisualFeature& feature : reference_features) {
        if (!feature.position.allFinite() ||
            feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED) {
            continue;
        }
        SparseRgbVoxelKey key;
        if (PointToVoxel(feature.position, mConfig.voxel_size_m, &key)) {
            referenceIndex[key].push_back(feature.position);
        }
    }
    const auto OverlapsReference = [&](const SparseRgbVoxelKey& voxelKey,
                                       const Eigen::Vector3f& position) {
        float nearestReference = std::numeric_limits<float>::infinity();
        const int radius = mConfig.reference_overlap_radius_voxels;
        for (int dx = -radius; dx <= radius; ++dx) {
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dz = -radius; dz <= radius; ++dz) {
                    const SparseRgbVoxelKey key{
                        voxelKey.x + dx, voxelKey.y + dy, voxelKey.z + dz};
                    const auto bucket = referenceIndex.find(key);
                    if (bucket == referenceIndex.end()) continue;
                    for (const Eigen::Vector3f& reference : bucket->second) {
                        nearestReference = std::min(
                            nearestReference, (reference - position).norm());
                    }
                }
            }
        }
        return std::isfinite(nearestReference) &&
            nearestReference <= mConfig.maximum_reference_distance_m;
    };

    VoxelBundleVector bundles;
    bundles.reserve(voxelTrackIndices.size());
    for (const auto& item : voxelTrackIndices) {
        VoxelBundle bundle;
        bundle.evidence.key = item.first;
        bundle.track_indices = item.second;
        bundle.evidence.track_count = item.second.size();
        std::set<std::tuple<uint32_t, uint64_t, uint64_t, int64_t>> frames;
        std::set<uint32_t> sources;
        ObservationVector voxelObservations;
        float trackRmseSum = 0.0f;
        float descriptorMeanSum = 0.0f;
        for (const std::size_t trackIndex : item.second) {
            const AcceptedTrack& track = acceptedTracks[trackIndex];
            bundle.evidence.centroid += track.centroid;
            trackRmseSum += track.position_rmse_m;
            descriptorMeanSum += track.mean_descriptor_distance;
            bundle.evidence.maximum_descriptor_distance = std::max(
                bundle.evidence.maximum_descriptor_distance,
                track.maximum_descriptor_distance);
            sources.insert(track.key.source_id);
            for (const VisualFeatureObservation& observation :
                 track.observations) {
                voxelObservations.push_back(observation);
                const std::pair<int, int64_t> temporal =
                    TemporalKey(observation);
                frames.insert(std::make_tuple(
                    observation.source_id, observation.bridge_generation,
                    observation.segment_id, temporal.second));
            }
        }
        bundle.evidence.centroid /=
            static_cast<float>(item.second.size());
        bundle.evidence.mean_track_position_rmse_m = trackRmseSum /
            static_cast<float>(item.second.size());
        bundle.evidence.mean_descriptor_distance = descriptorMeanSum /
            static_cast<float>(item.second.size());
        bundle.evidence.observation_count = voxelObservations.size();
        bundle.evidence.frame_count = frames.size();
        bundle.evidence.source_count = sources.size();

        float squaredSpread = 0.0f;
        for (const std::size_t trackIndex : item.second) {
            const Eigen::Vector3f difference =
                acceptedTracks[trackIndex].centroid -
                bundle.evidence.centroid;
            bundle.evidence.covariance += difference * difference.transpose();
            squaredSpread += difference.squaredNorm();
        }
        bundle.evidence.covariance /=
            static_cast<float>(item.second.size());
        bundle.evidence.centroid_spread_rmse_m = std::sqrt(
            squaredSpread / static_cast<float>(item.second.size()));
        ComputeViewStatistics(
            voxelObservations, bundle.evidence.centroid,
            mConfig.view_azimuth_bins, mConfig.view_elevation_bins,
            &bundle.evidence.maximum_camera_baseline_m,
            &bundle.evidence.maximum_view_angle_deg,
            &bundle.evidence.view_bin_count);

        bundle.evidence.overlaps_reference = OverlapsReference(
            item.first, bundle.evidence.centroid);
        if (bundle.evidence.overlaps_reference) {
            ++result.reference_overlap_voxels;
        }
        bundles.push_back(std::move(bundle));
    }
    std::sort(bundles.begin(), bundles.end(),
              [](const VoxelBundle& left, const VoxelBundle& right) {
                  return left.evidence.key < right.evidence.key;
              });
    mVoxels.reserve(bundles.size());
    for (const VoxelBundle& bundle : bundles) {
        mVoxels.push_back(bundle.evidence);
    }
    result.qualified_voxels = mVoxels.size();
    if (result.qualified_voxels > 0) {
        result.reference_overlap_ratio =
            static_cast<float>(result.reference_overlap_voxels) /
            static_cast<float>(result.qualified_voxels);
    }
    const bool countPass = result.reference_overlap_voxels >=
        mConfig.minimum_reference_overlap_voxels;
    const bool ratioPass = result.reference_overlap_ratio >=
        mConfig.minimum_reference_overlap_ratio;
    result.reference_overlap_passed =
        result.qualified_voxels > 0 && countPass && ratioPass;

    std::unordered_set<SegmentKey, SegmentKeyHash> acceptedSegments;
    if (mConfig.segment_gate_enabled) {
        std::vector<SegmentCandidate> segments;
        std::unordered_map<SegmentKey, std::size_t, SegmentKeyHash>
            segmentIndices;
        segments.reserve(acceptedTracks.size());
        for (const AcceptedTrack& track : acceptedTracks) {
            const SegmentKey segmentKey{track.key.source_id,
                                        track.key.bridge_generation,
                                        track.key.segment_id};
            auto inserted = segmentIndices.emplace(
                segmentKey, segments.size());
            if (inserted.second) {
                SegmentCandidate segment;
                segment.key = segmentKey;
                segments.push_back(std::move(segment));
            }
            SegmentCandidate& segment = segments[inserted.first->second];
            ++segment.qualified_tracks;
            segment.maximum_anchor_age_frames = std::max(
                segment.maximum_anchor_age_frames,
                track.maximum_anchor_age_frames);
            segment.missing_anchor_age_observations +=
                track.missing_anchor_age_observations;
            SparseRgbVoxelKey voxelKey;
            if (!PointToVoxel(track.centroid, mConfig.voxel_size_m,
                              &voxelKey)) {
                continue;
            }
            auto voxelInserted = segment.voxel_indices.emplace(
                voxelKey, segment.voxels.size());
            if (voxelInserted.second) {
                SegmentVoxelAccumulator voxel;
                voxel.key = voxelKey;
                segment.voxels.push_back(std::move(voxel));
            }
            SegmentVoxelAccumulator& voxel =
                segment.voxels[voxelInserted.first->second];
            voxel.position_sum += track.centroid;
            ++voxel.track_count;
        }

        result.candidate_segments = segments.size();
        result.segments.reserve(segments.size());
        for (const SegmentCandidate& segment : segments) {
            SparseRgbSegmentAudit audit;
            audit.source_id = segment.key.source_id;
            audit.bridge_generation = segment.key.bridge_generation;
            audit.segment_id = segment.key.segment_id;
            audit.qualified_tracks = segment.qualified_tracks;
            audit.qualified_voxels = segment.voxels.size();
            audit.maximum_anchor_age_frames =
                segment.maximum_anchor_age_frames;
            audit.missing_anchor_age_observations =
                segment.missing_anchor_age_observations;
            for (const SegmentVoxelAccumulator& voxel : segment.voxels) {
                if (voxel.track_count == 0) continue;
                const Eigen::Vector3f centroid = voxel.position_sum /
                    static_cast<float>(voxel.track_count);
                if (OverlapsReference(voxel.key, centroid)) {
                    ++audit.reference_overlap_voxels;
                }
            }
            if (audit.qualified_voxels > 0) {
                audit.reference_overlap_ratio =
                    static_cast<float>(audit.reference_overlap_voxels) /
                    static_cast<float>(audit.qualified_voxels);
            }
            audit.anchor_age_passed =
                audit.missing_anchor_age_observations == 0 &&
                audit.maximum_anchor_age_frames >= 0 &&
                audit.maximum_anchor_age_frames <=
                    mConfig.maximum_segment_anchor_age_frames;
            audit.overlap_count_passed =
                audit.reference_overlap_voxels >=
                    mConfig.minimum_segment_overlap_voxels;
            audit.overlap_ratio_passed =
                audit.reference_overlap_ratio >=
                    mConfig.minimum_segment_overlap_ratio;
            audit.accepted = audit.anchor_age_passed &&
                audit.overlap_count_passed && audit.overlap_ratio_passed;
            if (audit.accepted) {
                acceptedSegments.insert(segment.key);
                ++result.accepted_segments;
            } else {
                if (audit.missing_anchor_age_observations > 0) {
                    ++result.segments_rejected_missing_anchor_age;
                } else if (!audit.anchor_age_passed) {
                    ++result.segments_rejected_anchor_age;
                }
                if (!audit.overlap_count_passed) {
                    ++result.segments_rejected_overlap_count;
                }
                if (!audit.overlap_ratio_passed) {
                    ++result.segments_rejected_overlap_ratio;
                }
            }
            result.segments.push_back(audit);
        }
        std::sort(result.segments.begin(), result.segments.end(),
                  [](const SparseRgbSegmentAudit& left,
                     const SparseRgbSegmentAudit& right) {
                      return std::tie(left.source_id,
                                      left.bridge_generation,
                                      left.segment_id) <
                          std::tie(right.source_id,
                                   right.bridge_generation,
                                   right.segment_id);
                  });
        result.segment_gate_passed = result.accepted_segments > 0;
    }

    if (result.reference_overlap_passed) {
        std::size_t outputSize = 0;
        for (const AcceptedTrack& track : acceptedTracks) {
            if (mConfig.segment_gate_enabled &&
                acceptedSegments.count(SegmentKey{
                    track.key.source_id, track.key.bridge_generation,
                    track.key.segment_id}) == 0) {
                continue;
            }
            outputSize += track.observations.size();
        }
        accepted_observations->reserve(outputSize);
        result.admitted_tracks.reserve(acceptedTracks.size());
        for (const AcceptedTrack& track : acceptedTracks) {
            if (mConfig.segment_gate_enabled &&
                acceptedSegments.count(SegmentKey{
                    track.key.source_id, track.key.bridge_generation,
                    track.key.segment_id}) == 0) {
                continue;
            }
            SparseRgbAdmittedTrackEvidence evidence;
            evidence.source_id = track.key.source_id;
            evidence.bridge_generation = track.key.bridge_generation;
            evidence.segment_id = track.key.segment_id;
            evidence.track_id = track.key.track_id;
            evidence.unique_observation_count =
                track.unique_observation_count;
            evidence.emitted_observation_count = track.observations.size();
            evidence.maximum_triangulation_observations =
                track.maximum_triangulation_observations;
            evidence.position_rmse_m = track.position_rmse_m;
            evidence.mean_descriptor_distance =
                track.mean_descriptor_distance;
            evidence.maximum_descriptor_distance =
                track.maximum_descriptor_distance;
            evidence.maximum_position_uncertainty_m =
                track.maximum_position_uncertainty_m;
            evidence.maximum_camera_baseline_m =
                track.maximum_camera_baseline_m;
            evidence.maximum_view_angle_deg =
                track.maximum_view_angle_deg;
            evidence.view_bin_count = track.view_bin_count;
            evidence.maximum_anchor_age_frames =
                track.maximum_anchor_age_frames;
            evidence.missing_anchor_age_observations =
                track.missing_anchor_age_observations;
            result.admitted_tracks.push_back(evidence);
            for (const VisualFeatureObservation& observation :
                 track.observations) {
                VisualFeatureObservation output = observation;
                output.descriptor = observation.descriptor.clone();
                accepted_observations->push_back(std::move(output));
            }
        }
        std::sort(accepted_observations->begin(),
                  accepted_observations->end(), ObservationLess);
        std::sort(result.admitted_tracks.begin(),
                  result.admitted_tracks.end(),
                  [](const SparseRgbAdmittedTrackEvidence& left,
                     const SparseRgbAdmittedTrackEvidence& right) {
                      return std::tie(left.source_id,
                                      left.bridge_generation,
                                      left.segment_id,
                                      left.track_id) <
                          std::tie(right.source_id,
                                   right.bridge_generation,
                                   right.segment_id,
                                   right.track_id);
                  });
    }
    result.accepted_observations = accepted_observations->size();
    result.isolated_observations =
        result.input_observations >= result.accepted_observations
            ? result.input_observations - result.accepted_observations
            : 0;
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
