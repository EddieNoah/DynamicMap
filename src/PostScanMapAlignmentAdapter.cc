#include "PostScanMapAlignmentAdapter.h"

#include "BeliefMap.h"
#include "Map.h"
#include "MapPoint.h"
#include "VisualDescriptorIndex.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <set>
#include <unordered_set>
#include <iostream>
#include <cstring>
#include <utility>
#include <vector>

namespace ORB_SLAM3 {
namespace {

constexpr std::size_t kMaximumLandmarkBudget = 4096;

struct GridCell {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator<(const GridCell& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

struct RegistrationFeature {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    cv::Mat descriptor;
    std::vector<cv::Mat> descriptor_bank;
    uint64_t stable_id = 0;
    uint64_t descriptor_hash = 0;
    float quality_weight = 1.0f;
};

struct TargetCandidateVote {
    int votes = 0;
    int best_distance = std::numeric_limits<int>::max();
    int best_descriptor_row = -1;
};

struct TargetDescriptorEntry {
    int feature_index = -1;
    int bank_index = -1;
};

using RegistrationFeatureVector = std::vector<
    RegistrationFeature, Eigen::aligned_allocator<RegistrationFeature>>;

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

PostScanMapAlignmentAdapter::Config NormalizeConfig(
    PostScanMapAlignmentAdapter::Config config) {
    const PostScanMapAlignmentAdapter::Config defaults;
    config.maximum_source_landmarks = std::min(
        config.maximum_source_landmarks, kMaximumLandmarkBudget);
    config.maximum_target_landmarks = std::min(
        config.maximum_target_landmarks, kMaximumLandmarkBudget);
    if (!std::isfinite(config.sampling_cell_size_m) ||
        config.sampling_cell_size_m <= 0.0f) {
        config.sampling_cell_size_m = defaults.sampling_cell_size_m;
    }
    if (!std::isfinite(config.alignment_voxel_size_m) ||
        config.alignment_voxel_size_m <= 0.0f) {
        config.alignment_voxel_size_m = defaults.alignment_voxel_size_m;
    }
    if (!std::isfinite(config.correspondence_inlier_distance_m) ||
        config.correspondence_inlier_distance_m <= 0.0f) {
        config.correspondence_inlier_distance_m = defaults.correspondence_inlier_distance_m;
    }
    if (!std::isfinite(config.whole_map_icp_max_correspondence_distance_m) ||
        config.whole_map_icp_max_correspondence_distance_m <= 0.0f) {
        config.whole_map_icp_max_correspondence_distance_m =
            defaults.whole_map_icp_max_correspondence_distance_m;
    }
    config.whole_map_icp_max_iterations = std::max(
        1, std::min(200, config.whole_map_icp_max_iterations));
    if (!std::isfinite(config.whole_map_icp_max_correction_translation_m) ||
        config.whole_map_icp_max_correction_translation_m < 0.0f) {
        config.whole_map_icp_max_correction_translation_m =
            defaults.whole_map_icp_max_correction_translation_m;
    }
    if (!std::isfinite(config.whole_map_icp_max_correction_rotation_deg) ||
        config.whole_map_icp_max_correction_rotation_deg < 0.0f ||
        config.whole_map_icp_max_correction_rotation_deg > 180.0f) {
        config.whole_map_icp_max_correction_rotation_deg =
            defaults.whole_map_icp_max_correction_rotation_deg;
    }
    if (config.relaxed_update_profile) {
        config.minimum_independent_support_frames = std::max(
            1, config.minimum_independent_support_frames);
        config.minimum_support_correspondences_per_frame = std::max(
            1, config.minimum_support_correspondences_per_frame);
        config.minimum_support_frame_gap = std::max(
            1, config.minimum_support_frame_gap);
    } else {
        config.minimum_independent_support_frames = std::max(
            defaults.minimum_independent_support_frames,
            config.minimum_independent_support_frames);
        config.minimum_support_correspondences_per_frame = std::max(
            defaults.minimum_support_correspondences_per_frame,
            config.minimum_support_correspondences_per_frame);
        config.minimum_support_frame_gap = std::max(
            defaults.minimum_support_frame_gap, config.minimum_support_frame_gap);
    }
    if (!std::isfinite(config.metric_scale_tolerance) ||
        config.metric_scale_tolerance < 0.0f ||
        config.metric_scale_tolerance > 1.0f) {
        config.metric_scale_tolerance = defaults.metric_scale_tolerance;
    }
    if (!std::isfinite(config.minimum_nonmetric_scale) ||
        config.minimum_nonmetric_scale <= 0.0f ||
        !std::isfinite(config.maximum_nonmetric_scale) ||
        config.maximum_nonmetric_scale < config.minimum_nonmetric_scale) {
        config.minimum_nonmetric_scale = defaults.minimum_nonmetric_scale;
        config.maximum_nonmetric_scale = defaults.maximum_nonmetric_scale;
    }
    if (config.minimum_feature_matches < 3) {
        config.minimum_feature_matches = defaults.minimum_feature_matches;
    }
    if (config.minimum_ransac_inliers < 3) {
        config.minimum_ransac_inliers = defaults.minimum_ransac_inliers;
    }
    if (!std::isfinite(config.minimum_ransac_inlier_ratio) ||
        config.minimum_ransac_inlier_ratio < 0.0f ||
        config.minimum_ransac_inlier_ratio > 1.0f) {
        config.minimum_ransac_inlier_ratio =
            defaults.minimum_ransac_inlier_ratio;
    }
    if (!std::isfinite(config.maximum_icp_fitness_m2) ||
        config.maximum_icp_fitness_m2 < 0.0f) {
        config.maximum_icp_fitness_m2 = defaults.maximum_icp_fitness_m2;
    }
    if (!std::isfinite(config.minimum_voxel_overlap) ||
        config.minimum_voxel_overlap < 0.0f ||
        config.minimum_voxel_overlap > 1.0f) {
        config.minimum_voxel_overlap = defaults.minimum_voxel_overlap;
    }
    if (!std::isfinite(config.maximum_rotation_orthogonality_error) ||
        config.maximum_rotation_orthogonality_error < 0.0f) {
        config.maximum_rotation_orthogonality_error =
            defaults.maximum_rotation_orthogonality_error;
    }
    if (!std::isfinite(config.maximum_homogeneous_row_error) ||
        config.maximum_homogeneous_row_error < 0.0f) {
        config.maximum_homogeneous_row_error =
            defaults.maximum_homogeneous_row_error;
    }
    if (!std::isfinite(config.maximum_pnp_reprojection_error_px) ||
        config.maximum_pnp_reprojection_error_px <= 0)
        config.maximum_pnp_reprojection_error_px = defaults.maximum_pnp_reprojection_error_px;
    if (!std::isfinite(config.maximum_local_reprojection_error_px) ||
        config.maximum_local_reprojection_error_px <= 0)
        config.maximum_local_reprojection_error_px = defaults.maximum_local_reprojection_error_px;
    if (!std::isfinite(config.maximum_descriptor_distance) || config.maximum_descriptor_distance <= 0)
        config.maximum_descriptor_distance = defaults.maximum_descriptor_distance;
    if (!std::isfinite(config.minimum_pnp_inlier_ratio) || config.minimum_pnp_inlier_ratio < 0 ||
        config.minimum_pnp_inlier_ratio > 1)
        config.minimum_pnp_inlier_ratio = defaults.minimum_pnp_inlier_ratio;
    if (!std::isfinite(config.minimum_pnp_spatial_coverage) || config.minimum_pnp_spatial_coverage < 0 ||
        config.minimum_pnp_spatial_coverage > 1)
        config.minimum_pnp_spatial_coverage = defaults.minimum_pnp_spatial_coverage;
    if (!std::isfinite(config.maximum_source_position_sigma_m) ||
        config.maximum_source_position_sigma_m <= 0)
        config.maximum_source_position_sigma_m = defaults.maximum_source_position_sigma_m;
    if (!std::isfinite(config.maximum_fusion_source_position_sigma_m) ||
        config.maximum_fusion_source_position_sigma_m <= 0.0f)
        config.maximum_fusion_source_position_sigma_m =
            defaults.maximum_fusion_source_position_sigma_m;
    if (!std::isfinite(config.maximum_registration_source_position_sigma_m) ||
        config.maximum_registration_source_position_sigma_m <
            config.maximum_fusion_source_position_sigma_m)
        config.maximum_registration_source_position_sigma_m =
            std::max(config.maximum_source_position_sigma_m,
                     defaults.maximum_registration_source_position_sigma_m);
    config.maximum_fusion_source_position_sigma_m = std::min(
        config.maximum_fusion_source_position_sigma_m,
        config.maximum_source_position_sigma_m);
    return config;
}

uint64_t HashDescriptor(const cv::Mat& descriptor) {
    uint64_t hash = 1469598103934665603ull;
    const cv::Mat row = descriptor.reshape(1, 1);
    const unsigned char* bytes = row.ptr<unsigned char>(0);
    for (int index = 0; index < 32; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

std::vector<cv::Mat> UsableDescriptorBank(const VisualFeature& feature) {
    constexpr std::size_t kMaximumBankSize = 8;
    std::vector<cv::Mat> bank;
    bank.reserve(kMaximumBankSize);
    const auto add = [&bank](const cv::Mat& raw) {
        if (bank.size() >= kMaximumBankSize || !UsableDescriptor(raw)) return;
        const cv::Mat descriptor = raw.reshape(1, 1);
        for (const cv::Mat& existing : bank) {
            if (cv::norm(existing, descriptor, cv::NORM_INF) == 0.0) return;
        }
        bank.push_back(descriptor);
    };
    add(feature.descriptor);
    for (const cv::Mat& descriptor : feature.descriptors) add(descriptor);
    return bank;
}

bool MakeGridCell(const Eigen::Vector3f& point, float cell_size,
                  GridCell* cell) {
    if (!cell || !point.allFinite() || !std::isfinite(cell_size) ||
        cell_size <= 0.0f) {
        return false;
    }
    const long double kInt64Min = static_cast<long double>(
        std::numeric_limits<int64_t>::min());
    // Use an exclusive +2^63 upper bound: converting INT64_MAX to double can
    // round it up to that out-of-range value before a float-to-int cast.
    const long double kInt64UpperExclusive = -kInt64Min;
    const long double x = std::floor(
        static_cast<long double>(point.x()) / cell_size);
    const long double y = std::floor(
        static_cast<long double>(point.y()) / cell_size);
    const long double z = std::floor(
        static_cast<long double>(point.z()) / cell_size);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        x < kInt64Min || x >= kInt64UpperExclusive ||
        y < kInt64Min || y >= kInt64UpperExclusive ||
        z < kInt64Min || z >= kInt64UpperExclusive) {
        return false;
    }
    cell->x = static_cast<int64_t>(x);
    cell->y = static_cast<int64_t>(y);
    cell->z = static_cast<int64_t>(z);
    return true;
}

using CandidateBuckets = std::map<GridCell, RegistrationFeatureVector>;

RegistrationFeatureVector SelectSpatiallyDistributed(
    CandidateBuckets* buckets, std::size_t budget) {
    RegistrationFeatureVector selected;
    if (!buckets || budget == 0 || buckets->empty()) return selected;

    for (auto& bucket : *buckets) {
        std::sort(bucket.second.begin(), bucket.second.end(),
                  [](const RegistrationFeature& left,
                     const RegistrationFeature& right) {
                      if (left.quality_weight != right.quality_weight) {
                          return left.quality_weight > right.quality_weight;
                      }
                      if (left.descriptor_hash != right.descriptor_hash) {
                          return left.descriptor_hash < right.descriptor_hash;
                      }
                      return left.stable_id < right.stable_id;
                  });
    }

    const std::size_t cell_count = buckets->size();
    selected.reserve(std::min(budget, cell_count));
    if (cell_count > budget) {
        // Sample evenly through the ordered spatial cells. This keeps the
        // selection deterministic while bounding descriptor comparisons.
        auto cell = buckets->begin();
        std::size_t cell_index = 0;
        for (std::size_t sample = 0; sample < budget; ++sample) {
            const std::size_t wanted = std::min(
                cell_count - 1,
                static_cast<std::size_t>(
                    (static_cast<long double>(sample) + 0.5L) *
                    static_cast<long double>(cell_count) /
                    static_cast<long double>(budget)));
            while (cell_index < wanted && cell != buckets->end()) {
                ++cell;
                ++cell_index;
            }
            if (cell == buckets->end() || cell->second.empty()) continue;
            selected.push_back(cell->second.front());
        }
        return selected;
    }

    // First retain one point per occupied spatial cell, then round-robin
    // additional appearances in dense cells until the explicit budget ends.
    for (const auto& bucket : *buckets) {
        if (selected.size() >= budget) break;
        if (!bucket.second.empty()) selected.push_back(bucket.second.front());
    }
    for (std::size_t depth = 1; selected.size() < budget; ++depth) {
        bool added = false;
        for (const auto& bucket : *buckets) {
            if (selected.size() >= budget) break;
            if (depth < bucket.second.size()) {
                selected.push_back(bucket.second[depth]);
                added = true;
            }
        }
        if (!added) break;
    }
    return selected;
}

void MatchDescriptorBanks(
    const RegistrationFeatureVector& source,
    const RegistrationFeatureVector& target,
    std::vector<Eigen::Vector3f>* pairedSource,
    std::vector<Eigen::Vector3f>* pairedTarget,
    std::vector<uint64_t>* trackIds) {
    std::vector<int> bestTarget(source.size(), -1);
    std::vector<int> first(source.size(), 257), second(source.size(), 257);
    std::vector<int> bestSource(target.size(), -1), reverse(target.size(), 257);
    for (std::size_t sourceIndex = 0; sourceIndex < source.size(); ++sourceIndex) {
        for (std::size_t targetIndex = 0; targetIndex < target.size(); ++targetIndex) {
            int distance = 257;
            for (const cv::Mat& sourceDescriptor : source[sourceIndex].descriptor_bank) {
                for (const cv::Mat& targetDescriptor : target[targetIndex].descriptor_bank) {
                    int candidateDistance = 0;
                    for (int word = 0; word < 4; ++word) {
                        uint64_t left, right;
                        std::memcpy(&left, sourceDescriptor.ptr<unsigned char>() + 8 * word, 8);
                        std::memcpy(&right, targetDescriptor.ptr<unsigned char>() + 8 * word, 8);
                        candidateDistance += __builtin_popcountll(left ^ right);
                    }
                    distance = std::min(distance, candidateDistance);
                }
            }
            if (distance < first[sourceIndex]) {
                second[sourceIndex] = first[sourceIndex];
                first[sourceIndex] = distance;
                bestTarget[sourceIndex] = static_cast<int>(targetIndex);
            } else if (distance < second[sourceIndex]) {
                second[sourceIndex] = distance;
            }
            if (distance < reverse[targetIndex]) {
                reverse[targetIndex] = distance;
                bestSource[targetIndex] = static_cast<int>(sourceIndex);
            }
        }
    }
    for (std::size_t sourceIndex = 0; sourceIndex < source.size(); ++sourceIndex) {
        const int targetIndex = bestTarget[sourceIndex];
        if (targetIndex < 0 || first[sourceIndex] >= 50 ||
            second[sourceIndex] > 256 ||
            first[sourceIndex] >= 0.8f * second[sourceIndex] ||
            bestSource[static_cast<std::size_t>(targetIndex)] !=
                static_cast<int>(sourceIndex)) continue;
        pairedSource->push_back(source[sourceIndex].position);
        pairedTarget->push_back(target[static_cast<std::size_t>(targetIndex)].position);
        trackIds->push_back(source[sourceIndex].stable_id);
    }
}

bool Fail(PostScanMapAlignmentAdapter::Result* result, std::string* error,
          const std::string& reason) {
    if (result) {
        result->map_from_local = Eigen::Matrix4f::Identity();
        result->verified_local_track_ids.clear();
        result->verified_correspondences.clear();
        result->diagnostics.accepted = false;
        result->diagnostics.rejection_reason = reason;
    }
    if (error) *error = reason;
    return false;
}

float TransformScale(const Eigen::Matrix4f& transform) {
    const float determinant = transform.block<3, 3>(0, 0).determinant();
    if (!std::isfinite(determinant) || determinant <= 0.0f) return 0.0f;
    return std::cbrt(determinant);
}

}  // namespace

PostScanMapAlignmentAdapter::PostScanMapAlignmentAdapter()
    : PostScanMapAlignmentAdapter(Config()) {}

PostScanMapAlignmentAdapter::PostScanMapAlignmentAdapter(
    const Config& config)
    : mConfig(NormalizeConfig(config)) {}

bool PostScanMapAlignmentAdapter::Align(
    Map* source_local_map,
    const VisualFeatureMap& prior_map,
    const BeliefMap* prior_belief,
    Result* result,
    std::string* error) const {
    if (!result) return Fail(nullptr, error, "alignment result is null");
    *result = Result();
    if (!source_local_map || source_local_map->IsBad()) {
        return Fail(result, error, "source local map is null or bad");
    }
    VisualFeatureMap snapshot;
    VisualLandmarkGeometryReport geometryReport;
    const std::size_t seen = source_local_map->GetAllMapPoints().size();
    std::string geometryError;
    if (!VisualFeatureMap::FromMap(source_local_map, std::max<std::size_t>(1, seen),
                                  0, mConfig.source_geometry, &snapshot,
                                  &geometryReport, &geometryError)) {
        // FromMap intentionally fails when geometry filtering removes every
        // usable feature. Preserve that completed audit's evidence instead
        // of returning before its rejection counts are copied to Result.
        result->diagnostics.source_landmarks_seen = seen;
        result->diagnostics.source_landmarks_dropped_geometry =
            seen - std::min(seen, geometryReport.accepted_landmarks);
        return Fail(result, error, "failed to audit source landmark geometry: " +
                                  geometryError);
    }
    const bool accepted = Align(snapshot, prior_map, prior_belief,
                                {}, result, error);
    if (result) {
        result->diagnostics.source_landmarks_seen = seen;
        result->diagnostics.source_landmarks_dropped_geometry =
            seen - std::min(seen, geometryReport.accepted_landmarks);
    }
    return accepted;
}

bool PostScanMapAlignmentAdapter::Align(
    const VisualFeatureMap& source_snapshot,
    const VisualFeatureMap& prior_map,
    const BeliefMap* prior_belief,
    const std::vector<LandmarkCorrespondence>& correspondences,
    Result* result, std::string* error) const {
    if (!result) return Fail(nullptr, error, "alignment result is null");
    *result = Result();
    if (mConfig.force_trusted_correspondences || !correspondences.empty()) {
        return AlignTrusted(source_snapshot, prior_map, prior_belief,
                            correspondences, result, error);
    }
    if (mConfig.maximum_source_landmarks == 0 ||
        mConfig.maximum_target_landmarks == 0) {
        return Fail(result, error, "registration landmark budget is zero");
    }

    AlignmentDiagnostics& diagnostics = result->diagnostics;
    CandidateBuckets sourceBuckets;
    const VisualFeatureVector& sourceFeatures = source_snapshot.Features();
    const std::vector<uint64_t>& sourceIds = source_snapshot.TransientMapPointIds();
    diagnostics.source_landmarks_seen = sourceFeatures.size();
    diagnostics.supplied_correspondences = correspondences.size();
    for (std::size_t index = 0; index < sourceFeatures.size(); ++index) {
        const VisualFeature& point = sourceFeatures[index];
        const uint64_t stableId = index < sourceIds.size()
            ? sourceIds[index] : kInvalidVisualTrackId;
        const Eigen::Vector3f position = point.position;
        std::vector<cv::Mat> descriptorBank = UsableDescriptorBank(point);
        GridCell cell;
        if (!position.allFinite() || descriptorBank.empty() ||
            !MakeGridCell(position, mConfig.sampling_cell_size_m, &cell)) {
            ++diagnostics.source_landmarks_dropped_invalid;
            continue;
        }
        RegistrationFeature feature;
        feature.position = position;
        feature.descriptor = descriptorBank.front();
        feature.descriptor_bank = std::move(descriptorBank);
        feature.stable_id = stableId;
        feature.descriptor_hash = HashDescriptor(feature.descriptor);
        sourceBuckets[cell].push_back(std::move(feature));
    }
    RegistrationFeatureVector selectedSource =
        SelectSpatiallyDistributed(&sourceBuckets,
                                   mConfig.maximum_source_landmarks);
    diagnostics.source_landmarks_selected = selectedSource.size();
    std::size_t sourceValid = 0;
    for (const auto& bucket : sourceBuckets) sourceValid += bucket.second.size();
    diagnostics.source_landmarks_dropped_for_budget =
        sourceValid - selectedSource.size();
    if (selectedSource.size() <
        static_cast<std::size_t>(mConfig.minimum_feature_matches)) {
        std::ostringstream message;
        message << "insufficient source landmarks: selected="
                << selectedSource.size() << " minimum="
                << mConfig.minimum_feature_matches;
        return Fail(result, error, message.str());
    }

    RegistrationFeatureVector eligibleTarget;
    eligibleTarget.reserve(prior_map.Size());
    diagnostics.target_landmarks_seen = prior_map.Size();
    const VisualFeatureVector& priorFeatures = prior_map.Features();
    for (std::size_t index = 0; index < priorFeatures.size(); ++index) {
        const VisualFeature& feature = priorFeatures[index];
        if (feature.lifecycle != VisualFeatureLifecycleState::ACTIVE &&
            feature.lifecycle != VisualFeatureLifecycleState::UNCERTAIN) {
            ++diagnostics.target_landmarks_dropped_lifecycle;
            continue;
        }
        GridCell cell;
        std::vector<cv::Mat> descriptorBank =
            UsableDescriptorBank(feature);
        if (!feature.position.allFinite() || descriptorBank.empty() ||
            !MakeGridCell(feature.position, mConfig.sampling_cell_size_m,
                          &cell)) {
            ++diagnostics.target_landmarks_dropped_invalid;
            continue;
        }
        RegistrationFeature registrationFeature;
        registrationFeature.position = feature.position;
        registrationFeature.descriptor_bank = std::move(descriptorBank);
        registrationFeature.descriptor =
            registrationFeature.descriptor_bank.front();
        registrationFeature.stable_id = static_cast<uint64_t>(index);
        registrationFeature.descriptor_hash =
            HashDescriptor(registrationFeature.descriptor);
        eligibleTarget.push_back(std::move(registrationFeature));
    }

    RegistrationFeatureVector selectedTarget;
    const bool hasMultipleTargetDescriptors = std::any_of(
        eligibleTarget.begin(), eligibleTarget.end(),
        [](const RegistrationFeature& feature) {
            return feature.descriptor_bank.size() > 1;
        });
    if (eligibleTarget.size() <= mConfig.maximum_target_landmarks &&
               !hasMultipleTargetDescriptors) {
        selectedTarget = eligibleTarget;
    } else {
        // Restrict the expensive MapUpdater pairwise matcher to prior
        // landmarks that are descriptor neighbours of the sampled source
        // map. The LSH index is only a candidate proposal; ComputeAlignment
        // still performs authoritative mutual/ratio matching and 3-D RANSAC
        // over the bounded snapshots.
        std::size_t targetDescriptorCount = 0;
        for (const RegistrationFeature& feature : eligibleTarget) {
            targetDescriptorCount += feature.descriptor_bank.size();
        }
        cv::Mat targetDescriptors(static_cast<int>(targetDescriptorCount),
                                  32, CV_8U);
        std::vector<TargetDescriptorEntry> targetDescriptorEntries;
        targetDescriptorEntries.reserve(targetDescriptorCount);
        int descriptorRow = 0;
        for (std::size_t featureIndex = 0;
             featureIndex < eligibleTarget.size(); ++featureIndex) {
            const RegistrationFeature& feature = eligibleTarget[featureIndex];
            for (std::size_t bankIndex = 0;
                 bankIndex < feature.descriptor_bank.size(); ++bankIndex) {
                feature.descriptor_bank[bankIndex].copyTo(
                    targetDescriptors.row(descriptorRow++));
                targetDescriptorEntries.push_back(TargetDescriptorEntry{
                    static_cast<int>(featureIndex),
                    static_cast<int>(bankIndex)});
            }
        }
        std::size_t sourceDescriptorCount = 0;
        for (const RegistrationFeature& feature : selectedSource) {
            sourceDescriptorCount += feature.descriptor_bank.size();
        }
        cv::Mat sourceDescriptors(static_cast<int>(sourceDescriptorCount), 32, CV_8U);
        int sourceDescriptorRow = 0;
        for (const RegistrationFeature& feature : selectedSource) {
            for (const cv::Mat& descriptor : feature.descriptor_bank) {
                descriptor.copyTo(sourceDescriptors.row(sourceDescriptorRow++));
            }
        }

        VisualDescriptorIndexConfig indexConfig;
        indexConfig.table_number = 8;
        indexConfig.key_size = 18;
        indexConfig.multi_probe_level = 2;
        indexConfig.minimum_descriptors = 1;
        indexConfig.search_neighbours = 32;
        VisualDescriptorIndex descriptorIndex;
        std::string indexError;
        cv::RNG& rng = cv::theRNG();
        const uint64_t savedRngState = rng.state;
        rng.state = 0x71a3d9c5u;
        const bool indexBuilt = descriptorIndex.Build(
            targetDescriptors, indexConfig, &indexError);
        rng.state = savedRngState;
        if (!indexBuilt) {
            return Fail(result, error,
                        "failed to build prior descriptor candidate index: " +
                            indexError);
        }
        std::vector<std::vector<cv::DMatch>> neighbours;
        std::size_t examined = 0;
        if (!descriptorIndex.KnnMatch(sourceDescriptors, 32, &neighbours,
                                      &examined)) {
            return Fail(result, error,
                        "prior descriptor candidate search failed");
        }
        diagnostics.target_descriptor_index_used = true;
        diagnostics.target_descriptor_index_matches_examined = examined;

        std::unordered_map<int, TargetCandidateVote> votes;
        for (const std::vector<cv::DMatch>& queryMatches : neighbours) {
            std::unordered_map<int, cv::DMatch> bestPerFeature;
            for (const cv::DMatch& match : queryMatches) {
                const int distance = static_cast<int>(match.distance);
                if (distance >= 50 || match.trainIdx < 0 ||
                    static_cast<std::size_t>(match.trainIdx) >=
                        targetDescriptorEntries.size()) {
                    continue;
                }
                const int featureIndex =
                    targetDescriptorEntries[
                        static_cast<std::size_t>(match.trainIdx)].feature_index;
                const auto existing = bestPerFeature.find(featureIndex);
                if (existing == bestPerFeature.end() ||
                    match.distance < existing->second.distance ||
                    (match.distance == existing->second.distance &&
                     match.trainIdx < existing->second.trainIdx)) {
                    bestPerFeature[featureIndex] = match;
                }
            }
            std::vector<std::pair<int, cv::DMatch>> uniqueMatches;
            uniqueMatches.reserve(bestPerFeature.size());
            for (const auto& entry : bestPerFeature) {
                uniqueMatches.push_back(entry);
            }
            std::sort(uniqueMatches.begin(), uniqueMatches.end(),
                      [](const auto& left, const auto& right) {
                          if (left.second.distance != right.second.distance) {
                              return left.second.distance <
                                     right.second.distance;
                          }
                          if (left.first != right.first) {
                              return left.first < right.first;
                          }
                          return left.second.trainIdx < right.second.trainIdx;
                      });
            const std::size_t neighborLimit = std::min<std::size_t>(
                8, uniqueMatches.size());
            for (std::size_t rank = 0; rank < neighborLimit; ++rank) {
                const int featureIndex = uniqueMatches[rank].first;
                const cv::DMatch& match = uniqueMatches[rank].second;
                TargetCandidateVote& vote = votes[featureIndex];
                vote.votes += rank == 0 ? 2 : 1;
                const int distance = static_cast<int>(match.distance);
                if (distance < vote.best_distance ||
                    (distance == vote.best_distance &&
                     match.trainIdx < vote.best_descriptor_row)) {
                    vote.best_distance = distance;
                    vote.best_descriptor_row = match.trainIdx;
                }
            }
        }
        diagnostics.target_descriptor_index_candidates = votes.size();
        std::vector<std::pair<int, TargetCandidateVote>> ranked;
        ranked.reserve(votes.size());
        for (const auto& vote : votes) ranked.push_back(vote);
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& left, const auto& right) {
                      if (left.second.votes != right.second.votes) {
                          return left.second.votes > right.second.votes;
                      }
                      if (left.second.best_distance !=
                          right.second.best_distance) {
                          return left.second.best_distance <
                                 right.second.best_distance;
                      }
                      return left.first < right.first;
                  });
        const std::size_t selectedCount = std::min(
            mConfig.maximum_target_landmarks, ranked.size());
        diagnostics.target_landmarks_dropped_for_candidate_pruning =
            eligibleTarget.size() - ranked.size();
        diagnostics.target_landmarks_dropped_for_budget =
            ranked.size() - selectedCount;
        selectedTarget.reserve(selectedCount);
        for (std::size_t index = 0; index < selectedCount; ++index) {
            RegistrationFeature feature = eligibleTarget[
                static_cast<std::size_t>(ranked[index].first)];
            const int selectedDescriptorRow =
                ranked[index].second.best_descriptor_row;
            if (selectedDescriptorRow >= 0 &&
                static_cast<std::size_t>(selectedDescriptorRow) <
                    targetDescriptorEntries.size()) {
                const TargetDescriptorEntry& descriptorEntry =
                    targetDescriptorEntries[
                        static_cast<std::size_t>(selectedDescriptorRow)];
                if (descriptorEntry.feature_index == ranked[index].first &&
                    descriptorEntry.bank_index >= 0 &&
                    static_cast<std::size_t>(descriptorEntry.bank_index) <
                        feature.descriptor_bank.size()) {
                    feature.descriptor = feature.descriptor_bank[
                        static_cast<std::size_t>(descriptorEntry.bank_index)];
                }
            }
            selectedTarget.push_back(std::move(feature));
        }
    }
    diagnostics.target_landmarks_selected = selectedTarget.size();
    if (!diagnostics.target_descriptor_index_used && correspondences.empty()) {
        diagnostics.target_landmarks_dropped_for_budget =
            eligibleTarget.size() - selectedTarget.size();
    }

    if (selectedTarget.size() <
        static_cast<std::size_t>(mConfig.minimum_feature_matches)) {
        std::ostringstream message;
        message << "insufficient eligible prior landmarks: selected="
                << selectedTarget.size() << " minimum="
                << mConfig.minimum_feature_matches;
        return Fail(result, error, message.str());
    }

    std::vector<Eigen::Vector3f> pairedSource, pairedTarget;
    std::vector<uint64_t> pairedTrackIds;
    MatchDescriptorBanks(selectedSource, selectedTarget,
                         &pairedSource, &pairedTarget, &pairedTrackIds);
    MapUpdater updater;
    updater.SetMetricAlignment(mConfig.metric_alignment);
    float icpFitness = std::numeric_limits<float>::infinity();
    std::vector<int> inlierIndices;
    const Eigen::Matrix4f mapFromLocal = updater.ComputeAlignmentFromCorrespondences(
        pairedSource, pairedTarget, mConfig.correspondence_inlier_distance_m,
        mConfig.alignment_voxel_size_m, &icpFitness, &inlierIndices);
    diagnostics.registration = updater.GetLastAlignmentDiagnostics();
    diagnostics.belief_quality_weights_used = false;
    if (prior_belief && std::abs(prior_belief->VoxelSize() -
                               mConfig.alignment_voxel_size_m) > 1.0e-6f) {
        diagnostics.belief_resolution_mismatch = true;
    }
    std::map<int, std::unordered_set<uint64_t>> tracksPerFrame;
    std::vector<float> residuals;
    for (const int index : inlierIndices) {
        const std::size_t slot = static_cast<std::size_t>(index);
        result->verified_local_track_ids.push_back(pairedTrackIds[slot]);
        residuals.push_back((MapUpdater::TransformPoint(pairedSource[slot], mapFromLocal) -
                             pairedTarget[slot]).norm());
    }
    int lastSupportFrame = -mConfig.minimum_support_frame_gap;
    for (const auto& frame : tracksPerFrame) {
        if (frame.second.size() < static_cast<std::size_t>(
                mConfig.minimum_support_correspondences_per_frame) ||
            frame.first - lastSupportFrame < mConfig.minimum_support_frame_gap) continue;
        ++diagnostics.independent_support_frames;
        lastSupportFrame = frame.first;
    }
    diagnostics.correspondence_rmse_m = std::sqrt(icpFitness);
    if (!residuals.empty()) {
        std::sort(residuals.begin(), residuals.end());
        diagnostics.correspondence_p95_m = residuals[static_cast<std::size_t>(
            0.95 * static_cast<double>(residuals.size() - 1))];
    }
    if (diagnostics.supplied_correspondences_used &&
        diagnostics.independent_support_frames < static_cast<std::size_t>(
            mConfig.minimum_independent_support_frames)) {
        return Fail(result, error, "scan-end geometry lacks three independent support frames");
    }
    if (diagnostics.registration.featureMatches <
        mConfig.minimum_feature_matches) {
        std::ostringstream message;
        message << "insufficient descriptor matches: matches="
                << diagnostics.registration.featureMatches << " minimum="
                << mConfig.minimum_feature_matches;
        return Fail(result, error, message.str());
    }
    if (diagnostics.registration.candidateCount <= 0 ||
        diagnostics.registration.selectedCandidate < 0) {
        return Fail(result, error,
                    "RANSAC produced no accepted alignment candidate");
    }
    if (diagnostics.registration.ransacInliers <
        mConfig.minimum_ransac_inliers) {
        std::ostringstream message;
        message << "insufficient RANSAC inliers: inliers="
                << diagnostics.registration.ransacInliers << " minimum="
                << mConfig.minimum_ransac_inliers;
        return Fail(result, error, message.str());
    }
    if (!std::isfinite(diagnostics.registration.ransacInlierRatio) ||
        diagnostics.registration.ransacInlierRatio <
            mConfig.minimum_ransac_inlier_ratio) {
        std::ostringstream message;
        message << "RANSAC inlier ratio below threshold: ratio="
                << diagnostics.registration.ransacInlierRatio << " minimum="
                << mConfig.minimum_ransac_inlier_ratio;
        return Fail(result, error, message.str());
    }
    if (!mapFromLocal.allFinite()) {
        return Fail(result, error, "alignment transform is non-finite");
    }

    const Eigen::Matrix3f linear = mapFromLocal.block<3, 3>(0, 0);
    const float determinant = linear.determinant();
    const float scale = TransformScale(mapFromLocal);
    const Eigen::Matrix3f rotation = linear / std::max(scale, 1.0e-8f);
    diagnostics.rotation_orthogonality_error =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    diagnostics.rotation_determinant = rotation.determinant();
    diagnostics.transform_scale = scale;
    const Eigen::Vector4f expectedBottomRow(0.0f, 0.0f, 0.0f, 1.0f);
    const float bottomRowError =
        (mapFromLocal.row(3).transpose() - expectedBottomRow).norm();
    if (!std::isfinite(determinant) || determinant <= 0.0f ||
        !std::isfinite(scale) || scale <= 0.0f ||
        !std::isfinite(diagnostics.rotation_orthogonality_error) ||
        diagnostics.rotation_orthogonality_error >
            mConfig.maximum_rotation_orthogonality_error ||
        !std::isfinite(diagnostics.rotation_determinant) ||
        diagnostics.rotation_determinant <= 0.0f ||
        !std::isfinite(bottomRowError) ||
        bottomRowError > mConfig.maximum_homogeneous_row_error) {
        return Fail(result, error,
                    "alignment transform is not a finite rigid/similarity transform");
    }
    if (mConfig.metric_alignment) {
        if (std::abs(scale - 1.0f) > mConfig.metric_scale_tolerance) {
            std::ostringstream message;
            message << "metric alignment scale outside tolerance: scale="
                    << scale << " tolerance="
                    << mConfig.metric_scale_tolerance;
            return Fail(result, error, message.str());
        }
    } else if (scale < mConfig.minimum_nonmetric_scale ||
               scale > mConfig.maximum_nonmetric_scale) {
        std::ostringstream message;
        message << "similarity alignment scale outside configured range: scale="
                << scale << " range=[" << mConfig.minimum_nonmetric_scale
                << "," << mConfig.maximum_nonmetric_scale << "]";
        return Fail(result, error, message.str());
    }

    const float reportedIcpFitness =
        diagnostics.registration.selectedIcpFitness;
    const float fitnessAgreementTolerance = 1.0e-5f *
        std::max(1.0f, std::abs(reportedIcpFitness));
    if (!std::isfinite(icpFitness) || !std::isfinite(reportedIcpFitness) ||
        std::abs(icpFitness - reportedIcpFitness) >
            fitnessAgreementTolerance ||
        icpFitness > mConfig.maximum_icp_fitness_m2 ||
        reportedIcpFitness > mConfig.maximum_icp_fitness_m2) {
        std::ostringstream message;
        message << "ICP fitness is missing, inconsistent, or above threshold: "
                << "output=" << icpFitness << " diagnostic="
                << reportedIcpFitness << " maximum="
                << mConfig.maximum_icp_fitness_m2;
        return Fail(result, error, message.str());
    }
    if (!std::isfinite(diagnostics.registration.selectedVoxelOverlap) ||
        diagnostics.registration.selectedVoxelOverlap <
            mConfig.minimum_voxel_overlap) {
        std::ostringstream message;
        message << "aligned source voxel overlap below threshold: overlap="
                << diagnostics.registration.selectedVoxelOverlap
                << " minimum=" << mConfig.minimum_voxel_overlap;
        return Fail(result, error, message.str());
    }

    result->map_from_local = mapFromLocal;
    diagnostics.accepted = true;
    diagnostics.rejection_reason.clear();
    if (error) error->clear();
    return true;
}

bool PostScanMapAlignmentAdapter::AlignTrusted(
    const VisualFeatureMap& source, const VisualFeatureMap& prior,
    const BeliefMap* priorBelief,
    const std::vector<LandmarkCorrespondence>& correspondences,
    Result* result, std::string* error) const {
    auto& audit = result->diagnostics;
    audit.source_landmarks_seen = source.Size();
    audit.target_landmarks_seen = prior.Size();
    audit.supplied_correspondences = correspondences.size();
    audit.supplied_correspondences_used = true;
    if (correspondences.empty())
        return Fail(result, error, "trusted correspondence input is empty");
    if (!mConfig.maximum_source_landmarks || !mConfig.maximum_target_landmarks)
        return Fail(result, error, "registration landmark budget is zero");
    const auto unknown = std::numeric_limits<uint64_t>::max();
    std::set<uint64_t> maps, revisions, segments, recoveries;
    std::map<uint64_t, std::set<uint64_t>> trackRevisions, trackRecoveries;
    for (const auto& row : correspondences) {
        maps.insert(row.map_id); revisions.insert(row.coordinate_revision);
        segments.insert(row.segment_id); recoveries.insert(row.recovery_epoch);
        trackRevisions[row.local_track_id].insert(row.coordinate_revision);
        trackRecoveries[row.local_track_id].insert(row.recovery_epoch);
        if (row.coordinate_revision == unknown || row.recovery_epoch == unknown ||
            row.map_id == unknown || row.segment_id == unknown)
            ++audit.unversioned_correspondences;
    }
    for (const auto& entry : trackRevisions)
        if (entry.second.size() > 1) ++audit.revision_mixed_tracks;
    for (const auto& entry : trackRecoveries)
        if (entry.second.size() > 1) ++audit.recovery_mixed_tracks;
    // A whole-map fit may combine segment and recovery provenance, but every
    // row must still refer to the same Atlas map and final coordinate revision.
    if (maps.size() != 1 || revisions.size() != 1 ||
        (!mConfig.whole_map_registration &&
         (segments.size() != 1 || recoveries.size() != 1)))
        return Fail(result, error, "trusted correspondence input mixes map, geometry revision, segment or recovery epoch");
    if ((mConfig.expected_map_id != unknown && *maps.begin() != mConfig.expected_map_id) ||
        (mConfig.expected_segment_id != unknown && *segments.begin() != mConfig.expected_segment_id))
        return Fail(result, error, "trusted correspondence provenance differs from requested map or segment");
    if (mConfig.expected_coordinate_revision != unknown &&
        *revisions.begin() != mConfig.expected_coordinate_revision) {
        audit.wrong_coordinate_revision = correspondences.size();
        return Fail(result, error, "trusted correspondence geometry revision differs from source snapshot");
    }
    const auto& sourceIds = source.TransientMapPointIds();
    if (sourceIds.size() != source.Size())
        return Fail(result, error, "trusted source snapshot lacks track identities");
    std::map<uint64_t, std::size_t> sourceIndices;
    for (std::size_t index = 0; index < sourceIds.size(); ++index)
        if (sourceIds[index] == kInvalidVisualTrackId ||
            !sourceIndices.emplace(sourceIds[index], index).second)
            return Fail(result, error, "trusted source snapshot has invalid or duplicated track identities");
    const auto known = [](float value) { return std::isfinite(value) && value >= 0; };
    const auto rowQuality = [&](const LandmarkCorrespondence& row, float sigma) {
        float quality = 1.0f;
        if (known(row.pnp_reprojection_error_px)) quality /= 1.0f + row.pnp_reprojection_error_px;
        if (known(row.local_reprojection_error_px)) quality /= 1.0f + row.local_reprojection_error_px;
        if (known(row.descriptor_distance)) quality /= 1.0f + row.descriptor_distance / 32.0f;
        if (known(row.pnp_inlier_ratio)) quality *= std::max(0.05f, row.pnp_inlier_ratio);
        if (known(row.pnp_spatial_coverage)) quality *= 0.25f + std::min(1.0f, row.pnp_spatial_coverage);
        if (known(sigma)) quality /= 1.0f + sigma / 0.05f;
        return std::max(0.001f, std::min(4.0f, quality));
    };
    using FrameRows = std::map<int, LandmarkCorrespondence>;
    std::map<uint64_t, std::map<std::size_t, FrameRows>> proposals;
    std::map<uint64_t, float> qualityByTrack;
    std::map<std::size_t, float> qualityByTarget;
    for (const auto& row : correspondences) {
        const auto sourceIndex = sourceIndices.find(row.local_track_id);
        if (row.frame_index < 0 || row.prior_feature_index >= prior.Size() ||
            sourceIndex == sourceIndices.end()) continue;
        const auto& point = source.Features()[sourceIndex->second];
        const auto& targetPoint = prior.Features()[row.prior_feature_index];
        if (!point.position.allFinite() || !targetPoint.position.allFinite()) {
            ++audit.source_landmarks_dropped_invalid; continue;
        }
        if (targetPoint.lifecycle != VisualFeatureLifecycleState::ACTIVE &&
            targetPoint.lifecycle != VisualFeatureLifecycleState::UNCERTAIN) {
            ++audit.target_landmarks_dropped_lifecycle; continue;
        }
        if (mConfig.require_correspondence_quality) {
            const bool valid = row.map_id != unknown && row.coordinate_revision != unknown &&
                row.segment_id != unknown && row.recovery_epoch != unknown &&
                row.capture_coordinate_revision != unknown && row.query_feature_index >= 0 &&
                row.octave >= 0 && std::isfinite(row.pixel_x) && row.pixel_x >= 0 &&
                std::isfinite(row.pixel_y) && row.pixel_y >= 0 &&
                known(row.inverse_sigma2) && row.inverse_sigma2 > 0 &&
                known(row.pnp_reprojection_error_px) &&
                row.pnp_reprojection_error_px <= mConfig.maximum_pnp_reprojection_error_px &&
                known(row.local_reprojection_error_px) &&
                row.local_reprojection_error_px <= mConfig.maximum_local_reprojection_error_px &&
                known(row.descriptor_distance) &&
                row.descriptor_distance < mConfig.maximum_descriptor_distance &&
                known(row.pnp_inlier_ratio) && row.pnp_inlier_ratio <= 1.0f &&
                row.pnp_inlier_ratio >= mConfig.minimum_pnp_inlier_ratio &&
                known(row.pnp_spatial_coverage) && row.pnp_spatial_coverage <= 1.0f &&
                row.pnp_spatial_coverage >= mConfig.minimum_pnp_spatial_coverage &&
                known(point.triangulation_position_sigma_m) &&
                point.triangulation_position_sigma_m <=
                    mConfig.maximum_registration_source_position_sigma_m;
            if (!valid) { ++audit.quality_rejected_correspondences; continue; }
        }
        const float quality = rowQuality(row, point.triangulation_position_sigma_m);
        auto& rows = proposals[row.local_track_id][row.prior_feature_index];
        const auto previous = rows.find(row.frame_index);
        if (previous == rows.end() ||
            quality > rowQuality(previous->second, point.triangulation_position_sigma_m) ||
            (quality == rowQuality(previous->second, point.triangulation_position_sigma_m) &&
             row.query_feature_index < previous->second.query_feature_index)) {
            rows[row.frame_index] = row;
        }
        qualityByTrack[row.local_track_id] = std::max(qualityByTrack[row.local_track_id], quality);
        qualityByTarget[row.prior_feature_index] = std::max(qualityByTarget[row.prior_feature_index], quality);
    }
    std::map<std::size_t, std::set<uint64_t>> tracksByTarget;
    CandidateBuckets sourceBuckets;
    for (const auto& track : proposals) {
        if (track.second.size() > 1) ++audit.conflicting_local_tracks;
        for (const auto& edge : track.second) {
            ++audit.unique_candidate_pairs;
            tracksByTarget[edge.first].insert(track.first);
        }
        const auto& point = source.Features()[sourceIndices[track.first]];
        GridCell cell;
        if (!MakeGridCell(point.position, mConfig.sampling_cell_size_m, &cell)) continue;
        RegistrationFeature feature;
        feature.position = point.position; feature.stable_id = track.first;
        feature.quality_weight = qualityByTrack[track.first];
        sourceBuckets[cell].push_back(std::move(feature));
    }
    for (const auto& targetEntry : tracksByTarget)
        if (targetEntry.second.size() > 1) ++audit.conflicting_target_landmarks;
    audit.unique_candidate_tracks = proposals.size();
    audit.unique_candidate_targets = tracksByTarget.size();
    auto selectedSource = SelectSpatiallyDistributed(&sourceBuckets, mConfig.maximum_source_landmarks);
    audit.source_landmarks_selected = selectedSource.size();
    audit.source_landmarks_dropped_for_budget = proposals.size() - selectedSource.size();
    if (selectedSource.size() < static_cast<std::size_t>(mConfig.minimum_feature_matches))
        return Fail(result, error, "insufficient unique trusted source landmarks after quality filtering");
    std::set<std::size_t> requestedTargets;
    for (const auto& feature : selectedSource)
        for (const auto& edge : proposals[feature.stable_id]) requestedTargets.insert(edge.first);
    std::vector<std::size_t> rankedTargets(requestedTargets.begin(), requestedTargets.end());
    std::sort(rankedTargets.begin(), rankedTargets.end(), [&](std::size_t a, std::size_t b) {
        if (qualityByTarget[a] != qualityByTarget[b]) return qualityByTarget[a] > qualityByTarget[b];
        return a < b;
    });
    audit.target_landmarks_dropped_for_candidate_pruning = prior.Size() - rankedTargets.size();
    audit.target_landmarks_dropped_for_budget = rankedTargets.size() > mConfig.maximum_target_landmarks ?
        rankedTargets.size() - mConfig.maximum_target_landmarks : 0;
    if (rankedTargets.size() > mConfig.maximum_target_landmarks)
        rankedTargets.resize(mConfig.maximum_target_landmarks);
    audit.target_landmarks_selected = rankedTargets.size();
    if (rankedTargets.size() < static_cast<std::size_t>(mConfig.minimum_feature_matches))
        return Fail(result, error, "insufficient unique trusted target landmarks after quality filtering");
    std::vector<Eigen::Vector3f> sourcePoints, targetPoints;
    std::map<std::size_t, std::size_t> targetSlots;
    for (const auto index : rankedTargets) {
        targetSlots[index] = targetPoints.size(); targetPoints.push_back(prior.Features()[index].position);
    }
    std::vector<MapUpdater::CorrespondenceCandidate> edges;
    std::vector<std::vector<LandmarkCorrespondence>> edgeRows;
    for (std::size_t s = 0; s < selectedSource.size(); ++s) {
        const auto& feature = selectedSource[s]; sourcePoints.push_back(feature.position);
        for (const auto& proposal : proposals[feature.stable_id]) {
            const auto t = targetSlots.find(proposal.first);
            if (t == targetSlots.end()) continue;
            MapUpdater::CorrespondenceCandidate edge;
            edge.source_index = s; edge.target_index = t->second;
            float sumQuality = 0.0f;
            std::vector<LandmarkCorrespondence> rows;
            int independentFrames = 0, lastFrame = -mConfig.minimum_support_frame_gap;
            const auto sigma = source.Features()[sourceIndices[feature.stable_id]].triangulation_position_sigma_m;
            for (const auto& entry : proposal.second) {
                rows.push_back(entry.second); edge.support_frames.push_back(entry.first);
                sumQuality += rowQuality(entry.second, sigma);
                if (entry.first - lastFrame >= mConfig.minimum_support_frame_gap) {
                    ++independentFrames; lastFrame = entry.first;
                }
            }
            edge.quality_weight = (sumQuality / std::max<std::size_t>(1, rows.size())) *
                (1.0f + std::log1p(static_cast<float>(independentFrames)));
            edges.push_back(std::move(edge)); edgeRows.push_back(std::move(rows));
        }
    }
    audit.usable_supplied_correspondences = edges.size();
    MapUpdater updater;
    updater.SetMetricAlignment(mConfig.metric_alignment);
    MapUpdater::CorrespondenceConsensusConfig config;
    config.inlier_distance_m = mConfig.correspondence_inlier_distance_m;
    config.voxel_size_m = mConfig.alignment_voxel_size_m;
    config.minimum_independent_support_frames = mConfig.minimum_independent_support_frames;
    config.minimum_support_correspondences_per_frame = mConfig.minimum_support_correspondences_per_frame;
    config.minimum_support_frame_gap = mConfig.minimum_support_frame_gap;
    config.minimum_inliers = mConfig.minimum_ransac_inliers;
    config.minimum_inlier_ratio = mConfig.minimum_ransac_inlier_ratio;
    config.maximum_paired_mse_m2 = mConfig.maximum_icp_fitness_m2;
    config.minimum_paired_overlap = mConfig.minimum_voxel_overlap;
    config.minimum_scale = mConfig.metric_alignment ? 1.0f - mConfig.metric_scale_tolerance : mConfig.minimum_nonmetric_scale;
    config.maximum_scale = mConfig.metric_alignment ? 1.0f + mConfig.metric_scale_tolerance : mConfig.maximum_nonmetric_scale;
    if (mConfig.whole_map_full_cloud_icp) {
        if (!mConfig.whole_map_registration || !mConfig.metric_alignment)
            return Fail(result, error,
                        "full-cloud scan-end ICP requires a metric whole-map registration");
        // Permit only numerical drift in the consensus fit. The full-cloud
        // ICP result is checked separately as a unit-scale rigid transform.
        config.minimum_scale = 0.999f;
        config.maximum_scale = 1.001f;
    }
    if (mConfig.validate_disjoint_track_holdout) {
        const std::size_t minimumHeldout = std::max<std::size_t>(6, mConfig.minimum_heldout_tracks);
        if (sourcePoints.size() < minimumHeldout +
                static_cast<std::size_t>(mConfig.minimum_feature_matches))
            return Fail(result, error, "insufficient unique source tracks for disjoint registration holdout");
        std::vector<std::pair<uint64_t, std::size_t>> holdoutOrder;
        for (std::size_t index = 0; index < selectedSource.size(); ++index) {
            uint64_t hash = selectedSource[index].stable_id + 0x9e3779b97f4a7c15ULL;
            hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
            hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
            holdoutOrder.emplace_back(hash ^ (hash >> 31), index);
        }
        std::sort(holdoutOrder.begin(), holdoutOrder.end());
        const std::size_t heldoutCount = std::max(minimumHeldout, sourcePoints.size() / 5);
        for (std::size_t index = 0; index < heldoutCount; ++index)
            config.heldout_source_indices.push_back(holdoutOrder[index].second);
    }
    float fitness = std::numeric_limits<float>::infinity();
    std::vector<int> selectedEdges;
    Eigen::Matrix4f transform = updater.ComputeAlignmentFromCandidateCorrespondences(
        sourcePoints, targetPoints, edges, config, &fitness, &selectedEdges);
    audit.registration = updater.GetLastAlignmentDiagnostics();
    audit.independent_support_frames = audit.registration.independentSupportFrames;
    audit.correspondence_rmse_m = std::sqrt(fitness);
    if (priorBelief && std::abs(priorBelief->VoxelSize() - mConfig.alignment_voxel_size_m) > 1e-6f)
        audit.belief_resolution_mismatch = true;

    if (mConfig.whole_map_full_cloud_icp) {
        audit.whole_map_full_cloud_icp_attempted = true;
        std::vector<Eigen::Vector3f> fullSourcePoints;
        std::vector<Eigen::Vector3f> fullTargetPoints;
        fullSourcePoints.reserve(source.Size());
        fullTargetPoints.reserve(prior.Size());
        for (const VisualFeature& feature : source.Features()) {
            if (feature.position.allFinite())
                fullSourcePoints.push_back(feature.position);
        }
        for (const VisualFeature& feature : prior.Features()) {
            if (feature.position.allFinite() &&
                (feature.lifecycle == VisualFeatureLifecycleState::ACTIVE ||
                 feature.lifecycle == VisualFeatureLifecycleState::UNCERTAIN)) {
                fullTargetPoints.push_back(feature.position);
            }
        }
        audit.whole_map_full_cloud_source_points = fullSourcePoints.size();
        audit.whole_map_full_cloud_target_points = fullTargetPoints.size();
        if (fullSourcePoints.size() < 20 || fullTargetPoints.size() < 20 ||
            selectedEdges.empty() || !transform.allFinite()) {
            return Fail(result, error,
                        "full-cloud scan-end ICP lacks finite source, target or trusted support points");
        }

        float fullCloudFitness = std::numeric_limits<float>::infinity();
        float sourceOverlap = 0.0f;
        float targetOverlap = 0.0f;
        const Eigen::Matrix4f refined = updater.ICPRefinePoints(
            fullSourcePoints, fullTargetPoints, transform,
            mConfig.whole_map_icp_max_correspondence_distance_m,
            mConfig.whole_map_icp_max_iterations, &fullCloudFitness,
            &sourceOverlap, &targetOverlap);
        audit.whole_map_full_cloud_fitness_m2 = fullCloudFitness;
        audit.whole_map_full_cloud_source_overlap = sourceOverlap;
        audit.whole_map_full_cloud_target_overlap = targetOverlap;
        if (!refined.allFinite() || !std::isfinite(fullCloudFitness)) {
            return Fail(result, error,
                        "full-cloud scan-end ICP did not converge to a finite transform");
        }

        const Eigen::Matrix4f correction = refined * transform.inverse();
        const Eigen::Matrix3f correctionRotation = correction.block<3, 3>(0, 0);
        const float cosine = std::max(-1.0f, std::min(1.0f,
            (correctionRotation.trace() - 1.0f) * 0.5f));
        const float correctionTranslation = correction.block<3, 1>(0, 3).norm();
        const float correctionRotationDeg =
            std::acos(cosine) * 180.0f / 3.14159265358979323846f;
        audit.whole_map_full_cloud_correction_translation_m = correctionTranslation;
        audit.whole_map_full_cloud_correction_rotation_deg = correctionRotationDeg;
        if (!correction.allFinite() ||
            correctionTranslation > mConfig.whole_map_icp_max_correction_translation_m ||
            correctionRotationDeg > mConfig.whole_map_icp_max_correction_rotation_deg) {
            audit.icp_correction_rejected = true;
            return Fail(result, error,
                        "full-cloud scan-end ICP correction exceeds configured bounds");
        }
        const Eigen::Matrix3f refinedRotation = refined.block<3, 3>(0, 0);
        const float refinedScale = TransformScale(refined);
        if (!std::isfinite(refinedScale) || std::abs(refinedScale - 1.0f) > 1.0e-3f ||
            (refinedRotation.transpose() * refinedRotation -
             Eigen::Matrix3f::Identity()).norm() >
                mConfig.maximum_rotation_orthogonality_error ||
            refinedRotation.determinant() <= 0.0f) {
            return Fail(result, error,
                        "full-cloud scan-end ICP did not preserve a rigid metric transform");
        }
        if (fullCloudFitness > mConfig.maximum_icp_fitness_m2 ||
            sourceOverlap < mConfig.minimum_voxel_overlap) {
            std::ostringstream message;
            message << "full-cloud scan-end ICP geometry below threshold: fitness_m2="
                    << fullCloudFitness << " source_overlap=" << sourceOverlap;
            return Fail(result, error, message.str());
        }

        const float inlierDistance2 =
            mConfig.correspondence_inlier_distance_m *
            mConfig.correspondence_inlier_distance_m;
        const float overlapDistance2 =
            3.0f * mConfig.alignment_voxel_size_m *
            mConfig.alignment_voxel_size_m;
        std::set<std::size_t> heldoutSources(
            config.heldout_source_indices.begin(),
            config.heldout_source_indices.end());
        std::vector<int> refinedSelectedEdges;
        refinedSelectedEdges.reserve(selectedEdges.size());
        double squaredError = 0.0;
        std::size_t overlapCount = 0;
        double heldoutSquaredError = 0.0;
        std::size_t heldoutOverlapCount = 0;
        std::map<int, std::set<std::size_t>> tracksPerFrame;
        for (const int index : selectedEdges) {
            if (index < 0 || static_cast<std::size_t>(index) >= edges.size()) continue;
            const auto& edge = edges[static_cast<std::size_t>(index)];
            const float residual2 = (MapUpdater::TransformPoint(
                sourcePoints[edge.source_index], refined) -
                targetPoints[edge.target_index]).squaredNorm();
            if (!std::isfinite(residual2) || residual2 > inlierDistance2) continue;
            refinedSelectedEdges.push_back(index);
            squaredError += residual2;
            if (residual2 <= overlapDistance2) ++overlapCount;
            for (const int frame : edge.support_frames) {
                if (frame >= 0) tracksPerFrame[frame].insert(edge.source_index);
            }
            if (heldoutSources.count(edge.source_index)) {
                heldoutSquaredError += residual2;
                if (residual2 <= overlapDistance2) ++heldoutOverlapCount;
            }
        }
        const std::size_t finalInliers = refinedSelectedEdges.size();
        const std::size_t heldoutCount = config.heldout_source_indices.size();
        const float finalInlierRatio = static_cast<float>(finalInliers) /
            static_cast<float>(std::max<std::size_t>(1, sourcePoints.size()));
        const float finalMse = finalInliers
            ? static_cast<float>(squaredError / finalInliers)
            : std::numeric_limits<float>::infinity();
        const float finalOverlap = static_cast<float>(overlapCount) /
            static_cast<float>(std::max<std::size_t>(1, sourcePoints.size()));
        int independentFrames = 0;
        int lastFrame = -std::max(1, mConfig.minimum_support_frame_gap);
        for (const auto& frame : tracksPerFrame) {
            if (frame.second.size() < static_cast<std::size_t>(
                    std::max(1, mConfig.minimum_support_correspondences_per_frame)) ||
                frame.first - lastFrame < mConfig.minimum_support_frame_gap) continue;
            ++independentFrames;
            lastFrame = frame.first;
        }
        audit.registration.ransacInliers = static_cast<int>(finalInliers);
        audit.registration.ransacInlierRatio = finalInlierRatio;
        audit.registration.selectedIcpFitness = finalMse;
        audit.registration.selectedVoxelOverlap = finalOverlap;
        audit.registration.independentSupportFrames = independentFrames;
        if (heldoutCount > 0) {
            audit.registration.heldoutInliers = 0;
            for (const int index : refinedSelectedEdges) {
                const auto& edge = edges[static_cast<std::size_t>(index)];
                if (heldoutSources.count(edge.source_index))
                    ++audit.registration.heldoutInliers;
            }
            audit.registration.heldoutInlierRatio =
                static_cast<float>(audit.registration.heldoutInliers) /
                static_cast<float>(heldoutCount);
            audit.registration.heldoutVoxelOverlap =
                static_cast<float>(heldoutOverlapCount) /
                static_cast<float>(heldoutCount);
            audit.registration.heldoutRmse = audit.registration.heldoutInliers > 0
                ? std::sqrt(static_cast<float>(heldoutSquaredError /
                    audit.registration.heldoutInliers))
                : std::numeric_limits<float>::infinity();
        }
        selectedEdges.swap(refinedSelectedEdges);
        transform = refined;
        fitness = finalMse;
        audit.correspondence_rmse_m = std::sqrt(finalMse);
        audit.whole_map_full_cloud_icp_accepted =
            finalInliers >= static_cast<std::size_t>(mConfig.minimum_ransac_inliers) &&
            finalInlierRatio >= mConfig.minimum_ransac_inlier_ratio &&
            finalMse <= mConfig.maximum_icp_fitness_m2 &&
            finalOverlap >= mConfig.minimum_voxel_overlap &&
            independentFrames >= mConfig.minimum_independent_support_frames &&
            (heldoutCount == 0 ||
             (audit.registration.heldoutInliers >= 3 &&
              audit.registration.heldoutInlierRatio >= mConfig.minimum_ransac_inlier_ratio &&
              audit.registration.heldoutVoxelOverlap >= mConfig.minimum_voxel_overlap &&
              std::isfinite(audit.registration.heldoutRmse) &&
              audit.registration.heldoutRmse * audit.registration.heldoutRmse <=
                  mConfig.maximum_icp_fitness_m2));
        if (!audit.whole_map_full_cloud_icp_accepted)
            return Fail(result, error,
                        "full-cloud scan-end ICP fails trusted correspondence or holdout validation");
    }

    std::vector<float> residuals;
    std::set<uint64_t> fusionTracks;
    const auto fusionEligible = [&](const LandmarkCorrespondence& row,
                                    const VisualFeature& point) {
        if (!mConfig.require_correspondence_quality) return true;
        return std::isfinite(point.triangulation_position_sigma_m) &&
            point.triangulation_position_sigma_m > 0.0f &&
            point.triangulation_position_sigma_m <=
                mConfig.maximum_fusion_source_position_sigma_m;
    };
    for (const int index : selectedEdges) {
        const auto& edge = edges[static_cast<std::size_t>(index)];
        const uint64_t trackId = selectedSource[edge.source_index].stable_id;
        const auto sourceIt = sourceIndices.find(trackId);
        const VisualFeature* sourcePoint = sourceIt == sourceIndices.end()
            ? nullptr : &source.Features()[sourceIt->second];
        bool trackFusionEligible = false;
        for (const LandmarkCorrespondence& row : edgeRows[index]) {
            if (sourcePoint && fusionEligible(row, *sourcePoint)) {
                result->verified_correspondences.push_back(row);
                trackFusionEligible = true;
                ++audit.fusion_eligible_correspondences;
            } else {
                ++audit.fusion_rejected_correspondences;
            }
        }
        if (trackFusionEligible) {
            fusionTracks.insert(trackId);
            result->verified_local_track_ids.push_back(trackId);
        }
        residuals.push_back((MapUpdater::TransformPoint(sourcePoints[edge.source_index], transform) -
                            targetPoints[edge.target_index]).norm());
    }
    audit.fusion_eligible_tracks = fusionTracks.size();
    std::sort(result->verified_local_track_ids.begin(),
              result->verified_local_track_ids.end());
    result->verified_local_track_ids.erase(
        std::unique(result->verified_local_track_ids.begin(),
                    result->verified_local_track_ids.end()),
        result->verified_local_track_ids.end());
    std::sort(result->verified_local_track_ids.begin(), result->verified_local_track_ids.end());
    if (!residuals.empty()) {
        std::sort(residuals.begin(), residuals.end());
        audit.correspondence_p95_m = residuals[static_cast<std::size_t>(0.95 * (residuals.size() - 1))];
    }
    if (audit.independent_support_frames < static_cast<std::size_t>(mConfig.minimum_independent_support_frames))
        return Fail(result, error, "scan-end geometry lacks three independent support frames");
    if (mConfig.validate_disjoint_track_holdout &&
        (audit.registration.heldoutInliers < 3 ||
         audit.registration.heldoutInlierRatio < mConfig.minimum_ransac_inlier_ratio ||
         audit.registration.heldoutVoxelOverlap < mConfig.minimum_voxel_overlap ||
         !std::isfinite(audit.registration.heldoutRmse) ||
         audit.registration.heldoutRmse * audit.registration.heldoutRmse > mConfig.maximum_icp_fitness_m2))
        return Fail(result, error, "disjoint source-track holdout fails independent geometry validation");
    if (audit.registration.candidateCount <= 0 || audit.registration.ransacInliers < mConfig.minimum_ransac_inliers)
        return Fail(result, error, "RANSAC produced insufficient independent one-to-one support");
    if (audit.registration.ransacInlierRatio < mConfig.minimum_ransac_inlier_ratio)
        return Fail(result, error, "RANSAC inlier ratio below threshold");
    if (!std::isfinite(fitness) || fitness > mConfig.maximum_icp_fitness_m2)
        return Fail(result, error, "paired geometry MSE above threshold");
    if (audit.registration.selectedVoxelOverlap < mConfig.minimum_voxel_overlap)
        return Fail(result, error, "paired geometry overlap below threshold");
    const float scale = TransformScale(transform);
    const Eigen::Matrix3f rotation = transform.block<3, 3>(0, 0) / std::max(scale, 1e-8f);
    audit.transform_scale = scale;
    audit.rotation_determinant = rotation.determinant();
    audit.rotation_orthogonality_error = (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    if (!transform.allFinite() || !std::isfinite(scale) || scale <= 0 ||
        !std::isfinite(audit.rotation_determinant) || audit.rotation_determinant <= 0 ||
        !std::isfinite(audit.rotation_orthogonality_error) ||
        audit.rotation_orthogonality_error > mConfig.maximum_rotation_orthogonality_error ||
        (transform.row(3) - Eigen::RowVector4f(0, 0, 0, 1)).norm() > mConfig.maximum_homogeneous_row_error)
        return Fail(result, error, "alignment is not a proper finite rigid/similarity transform");
    if (scale < config.minimum_scale || scale > config.maximum_scale)
        return Fail(result, error, "alignment scale outside configured range");
    result->map_from_local = transform;
    audit.accepted = true;
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
