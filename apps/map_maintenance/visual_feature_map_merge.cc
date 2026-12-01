#include "VisualFeatureMap.h"
#include "VisualKeyframeIndex.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using ORB_SLAM3::VisualCameraModel;
using ORB_SLAM3::VisualFeature;
using ORB_SLAM3::VisualFeatureLifecycleState;
using ORB_SLAM3::VisualFeatureMap;
using ORB_SLAM3::VisualFeatureVector;
using ORB_SLAM3::VisualKeyframeIndex;
using ORB_SLAM3::VisualKeyframeRecord;
using ORB_SLAM3::VisualKeyframeRecordVector;

struct Config {
    float position_tolerance_m = 0.10f;
    int descriptor_tolerance = 32;
    // Feature positions and ORB descriptors are expressed in the shared GT
    // frame, so maps exported by different calibrated eyes can be unioned.
    // Keep the strict metadata check available for callers that require a
    // single-camera input set, but permit cross-camera unions by default.
    bool allow_camera_mismatch = true;
};

struct Input {
    std::string map_path;
    std::string index_path;
    VisualFeatureMap map;
    VisualCameraModel camera;
    VisualKeyframeIndex index;
};

struct GridKey {
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator<(const GridKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

GridKey Cell(const Eigen::Vector3f& point, float cellSize) {
    const float safe = std::max(1e-4f, cellSize);
    return GridKey{
        static_cast<int>(std::floor(point.x() / safe)),
        static_cast<int>(std::floor(point.y() / safe)),
        static_cast<int>(std::floor(point.z() / safe))};
}

bool UsableDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

cv::Mat NormalizeDescriptor(const cv::Mat& descriptor) {
    if (!UsableDescriptor(descriptor)) return cv::Mat();
    return descriptor.reshape(1, 1).clone();
}

int Hamming(const cv::Mat& left, const cv::Mat& right) {
    if (!UsableDescriptor(left) || !UsableDescriptor(right)) return 255;
    return static_cast<int>(cv::norm(left, right, cv::NORM_HAMMING));
}

std::vector<cv::Mat> DescriptorBank(const VisualFeature& feature) {
    std::vector<cv::Mat> output;
    const auto Add = [&output](const cv::Mat& descriptor) {
        cv::Mat normalized = NormalizeDescriptor(descriptor);
        if (normalized.empty()) return;
        for (const cv::Mat& existing : output) {
            if (Hamming(existing, normalized) == 0) return;
        }
        if (output.size() < 8) output.push_back(std::move(normalized));
    };
    Add(feature.descriptor);
    for (const cv::Mat& descriptor : feature.descriptors) Add(descriptor);
    return output;
}

int MinimumDescriptorDistance(const VisualFeature& left,
                              const VisualFeature& right) {
    const std::vector<cv::Mat> leftBank = DescriptorBank(left);
    const std::vector<cv::Mat> rightBank = DescriptorBank(right);
    int best = 255;
    for (const cv::Mat& a : leftBank) {
        for (const cv::Mat& b : rightBank) {
            best = std::min(best, Hamming(a, b));
        }
    }
    return best;
}

bool SameCamera(const VisualCameraModel& left,
                const VisualCameraModel& right,
                std::string* reason) {
    const auto Close = [](float a, float b) {
        return std::isfinite(a) && std::isfinite(b) &&
               std::abs(a - b) <= 1e-4f * std::max(1.0f, std::abs(a));
    };
    if (left.width != right.width || left.height != right.height ||
        !Close(left.fx, right.fx) || !Close(left.fy, right.fy) ||
        !Close(left.cx, right.cx) || !Close(left.cy, right.cy) ||
        left.distortion.size() != right.distortion.size()) {
        if (reason) *reason = "camera intrinsics or image size differ";
        return false;
    }
    for (std::size_t i = 0; i < left.distortion.size(); ++i) {
        if (!Close(left.distortion[i], right.distortion[i])) {
            if (reason) *reason = "camera distortion differs";
            return false;
        }
    }
    return true;
}

template <typename T>
T SaturatingAdd(T left, T right) {
    const T maximum = std::numeric_limits<T>::max();
    if (right > maximum - left) return maximum;
    return static_cast<T>(left + right);
}

void MergeDescriptorBanks(VisualFeature* destination,
                          const VisualFeature& source) {
    if (!destination) return;
    std::vector<cv::Mat> merged = DescriptorBank(*destination);
    const std::vector<cv::Mat> incoming = DescriptorBank(source);
    for (const cv::Mat& descriptor : incoming) {
        bool duplicate = false;
        for (const cv::Mat& existing : merged) {
            if (Hamming(existing, descriptor) == 0) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate && merged.size() < 8) merged.push_back(descriptor.clone());
    }
    destination->descriptors = merged;
    if (!merged.empty()) destination->descriptor = merged.front().clone();
}

void MergeFeatureEvidence(VisualFeature* destination,
                          const VisualFeature& source) {
    if (!destination) return;
    const uint64_t oldWeight = std::max<uint64_t>(1, destination->observations);
    const uint64_t newWeight = std::max<uint64_t>(1, source.observations);
    const uint64_t totalWeight = oldWeight + newWeight;
    destination->position = static_cast<float>(oldWeight) * destination->position +
        static_cast<float>(newWeight) * source.position;
    destination->position /= static_cast<float>(totalWeight);
    destination->observations = SaturatingAdd(destination->observations,
                                               source.observations);
    destination->successful_matches = SaturatingAdd(
        destination->successful_matches, source.successful_matches);
    destination->consecutive_failures = std::max(
        destination->consecutive_failures, source.consecutive_failures);
    destination->consecutive_successes = std::max(
        destination->consecutive_successes, source.consecutive_successes);
    destination->source_count = SaturatingAdd(destination->source_count,
                                               source.source_count);
    destination->trusted_map_validation_count = SaturatingAdd(
        destination->trusted_map_validation_count,
        source.trusted_map_validation_count);
    destination->globally_verified = destination->globally_verified ||
        source.globally_verified;

    const auto WeightedMean = [oldWeight, newWeight, totalWeight](float a,
                                                                    float b) {
        return (static_cast<float>(oldWeight) * a +
                static_cast<float>(newWeight) * b) /
            static_cast<float>(totalWeight);
    };
    destination->mean_reprojection_error_px = WeightedMean(
        destination->mean_reprojection_error_px,
        source.mean_reprojection_error_px);
    destination->mean_position_error_m = WeightedMean(
        destination->mean_position_error_m, source.mean_position_error_m);
    destination->reprojection_error_variance_px2 = std::max(
        destination->reprojection_error_variance_px2,
        source.reprojection_error_variance_px2);
    destination->position_error_variance_m2 = std::max(
        destination->position_error_variance_m2,
        source.position_error_variance_m2);
    if (destination->triangulation_position_sigma_m < 0.0f ||
        (source.triangulation_position_sigma_m >= 0.0f &&
         source.triangulation_position_sigma_m <
             destination->triangulation_position_sigma_m)) {
        destination->triangulation_position_sigma_m =
            source.triangulation_position_sigma_m;
    }
    if (source.last_observation_time > destination->last_observation_time) {
        destination->last_observation_time = source.last_observation_time;
        destination->last_source_id = source.last_source_id;
        destination->last_trusted_validation_source_id =
            source.last_trusted_validation_source_id;
        destination->last_trusted_validation_frame =
            source.last_trusted_validation_frame;
    }
    // An active copy is sufficient to keep a union landmark localizable. If
    // every input copy is retired, preserve the strongest retired state.
    if (destination->lifecycle != VisualFeatureLifecycleState::ACTIVE &&
        source.lifecycle == VisualFeatureLifecycleState::ACTIVE) {
        destination->lifecycle = VisualFeatureLifecycleState::ACTIVE;
    } else if (destination->lifecycle == VisualFeatureLifecycleState::OBSOLETE &&
               source.lifecycle == VisualFeatureLifecycleState::UNCERTAIN) {
        destination->lifecycle = VisualFeatureLifecycleState::UNCERTAIN;
    }
    MergeDescriptorBanks(destination, source);
}

bool LoadInput(const std::string& mapPath,
               const std::string& indexPath,
               Input* output,
               std::string* error) {
    if (!output) {
        if (error) *error = "null input";
        return false;
    }
    output->map_path = mapPath;
    output->index_path = indexPath;
    if (!VisualFeatureMap::Load(mapPath, &output->map, &output->camera, error)) {
        return false;
    }
    if (!VisualKeyframeIndex::Load(indexPath, &output->index, error)) {
        return false;
    }
    if (!output->index.CompatibleWithFeatureMap(output->map)) {
        if (error) *error = "keyframe index is not compatible with feature map";
        return false;
    }
    if (output->index.ReferenceFeatureCount() != output->map.Size()) {
        if (error) {
            *error = "input map has an unverified/appended feature suffix; "
                     "merge only complete trusted maps";
        }
        return false;
    }
    return true;
}

struct MergeReport {
    std::size_t input_features = 0;
    std::size_t output_features = 0;
    std::size_t duplicate_features = 0;
    std::size_t input_records = 0;
    std::size_t output_records = 0;
    std::size_t duplicate_record_rows = 0;
    // Number of inputs after the first whose camera metadata differs from
    // the first map. The output deliberately retains the first map's camera
    // metadata; this field makes that choice visible to callers.
    std::size_t camera_mismatch_inputs = 0;
};

bool Merge(const std::vector<Input>& inputs,
           const Config& config,
           const std::string& outputMapPath,
           const std::string& outputIndexPath,
           MergeReport* report,
           std::string* error) {
    if (inputs.size() < 2) {
        if (error) *error = "at least two input map/index pairs are required";
        return false;
    }
    if (!std::isfinite(config.position_tolerance_m) ||
        config.position_tolerance_m <= 0.0f ||
        config.descriptor_tolerance < 0 || config.descriptor_tolerance > 255) {
        if (error) *error = "invalid merge thresholds";
        return false;
    }
    MergeReport local;
    for (std::size_t i = 1; i < inputs.size(); ++i) {
        std::string reason;
        if (!SameCamera(inputs.front().camera, inputs[i].camera, &reason)) {
            ++local.camera_mismatch_inputs;
            if (!config.allow_camera_mismatch) {
                if (error) *error = "input camera mismatch: " + reason;
                return false;
            }
            std::cerr << "[visual-feature-map-merge] warning: input "
                      << (i + 1) << " uses different camera metadata ("
                      << reason << "); retaining the first input camera "
                      << "metadata in the output and merging its shared-GT "
                      << "features/descriptors" << std::endl;
        }
    }

    VisualFeatureVector mergedFeatures;
    std::vector<std::vector<uint32_t>> remaps(inputs.size());
    std::map<GridKey, std::vector<std::size_t>> grid;
    const float tolerance = config.position_tolerance_m;
    const float toleranceSquared = tolerance * tolerance;
    for (std::size_t source = 0; source < inputs.size(); ++source) {
        const VisualFeatureVector& features = inputs[source].map.Features();
        local.input_features += features.size();
        remaps[source].resize(features.size(), 0);
        for (std::size_t index = 0; index < features.size(); ++index) {
            const VisualFeature& feature = features[index];
            if (!feature.position.allFinite() ||
                DescriptorBank(feature).empty()) {
                if (error) *error = "input contains invalid feature geometry or descriptor";
                return false;
            }
            const GridKey cell = Cell(feature.position, tolerance);
            std::size_t best = std::numeric_limits<std::size_t>::max();
            float bestDistance = std::numeric_limits<float>::infinity();
            int bestDescriptorDistance = 256;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        const GridKey neighbour{cell.x + dx, cell.y + dy,
                                                cell.z + dz};
                        const auto found = grid.find(neighbour);
                        if (found == grid.end()) continue;
                        for (const std::size_t candidate : found->second) {
                            const float distanceSquared =
                                (mergedFeatures[candidate].position -
                                 feature.position).squaredNorm();
                            if (distanceSquared > toleranceSquared) continue;
                            const int descriptorDistance =
                                MinimumDescriptorDistance(mergedFeatures[candidate],
                                                          feature);
                            if (descriptorDistance > config.descriptor_tolerance) continue;
                            if (distanceSquared < bestDistance ||
                                (distanceSquared == bestDistance &&
                                 descriptorDistance < bestDescriptorDistance)) {
                                best = candidate;
                                bestDistance = distanceSquared;
                                bestDescriptorDistance = descriptorDistance;
                            }
                        }
                    }
                }
            }
            if (best == std::numeric_limits<std::size_t>::max()) {
                best = mergedFeatures.size();
                mergedFeatures.push_back(feature);
                grid[cell].push_back(best);
            } else {
                ++local.duplicate_features;
                MergeFeatureEvidence(&mergedFeatures[best], feature);
            }
            remaps[source][index] = static_cast<uint32_t>(best);
        }
    }
    local.output_features = mergedFeatures.size();

    VisualKeyframeRecordVector mergedRecords;
    uint64_t nextKeyframeId = 0;
    for (std::size_t source = 0; source < inputs.size(); ++source) {
        const VisualKeyframeRecordVector& records = inputs[source].index.Records();
        local.input_records += records.size();
        for (const VisualKeyframeRecord& inputRecord : records) {
            std::map<uint32_t, cv::Mat> rows;
            for (int row = 0; row < inputRecord.descriptors.rows; ++row) {
                if (row >= static_cast<int>(inputRecord.feature_indices.size())) continue;
                const uint32_t oldIndex = inputRecord.feature_indices[
                    static_cast<std::size_t>(row)];
                if (oldIndex >= remaps[source].size()) continue;
                const uint32_t newIndex = remaps[source][oldIndex];
                cv::Mat descriptor = inputRecord.descriptors.row(row).clone();
                const auto existing = rows.find(newIndex);
                if (existing == rows.end()) {
                    rows.emplace(newIndex, std::move(descriptor));
                } else {
                    ++local.duplicate_record_rows;
                    const int currentDistance = Hamming(
                        existing->second,
                        mergedFeatures[newIndex].descriptor);
                    const int incomingDistance = Hamming(
                        descriptor, mergedFeatures[newIndex].descriptor);
                    if (incomingDistance < currentDistance) {
                        existing->second = std::move(descriptor);
                    }
                }
            }
            if (rows.empty()) continue;
            VisualKeyframeRecord record;
            record.keyframe_id = nextKeyframeId++;
            record.timestamp = inputRecord.timestamp;
            record.camera_center = inputRecord.camera_center;
            record.descriptors = cv::Mat(static_cast<int>(rows.size()), 32,
                                         CV_8U);
            record.feature_indices.reserve(rows.size());
            int outputRow = 0;
            for (const auto& item : rows) {
                item.second.copyTo(record.descriptors.row(outputRow++));
                record.feature_indices.push_back(item.first);
            }
            mergedRecords.push_back(std::move(record));
        }
    }
    if (mergedFeatures.empty() || mergedRecords.empty()) {
        if (error) *error = "merge produced an empty feature map or keyframe index";
        return false;
    }
    VisualFeatureMap mergedMap;
    if (!mergedMap.SetFeatures(std::move(mergedFeatures), error)) return false;
    VisualKeyframeIndex mergedIndex;
    if (!mergedIndex.SetRecords(
            std::move(mergedRecords), mergedMap.Size(), error,
            mergedMap.PrefixFingerprint(mergedMap.Size()), mergedMap.Size())) {
        return false;
    }
    if (!mergedMap.SaveAtomic(outputMapPath, inputs.front().camera, error)) return false;
    if (!mergedIndex.SaveAtomic(outputIndexPath, error)) return false;
    local.output_records = mergedIndex.Size();
    if (report) *report = local;
    if (error) error->clear();
    return true;
}

void Usage() {
    std::cerr << "Usage: visual_feature_map_merge <output.vmap> <output.kidx> "
                 "<map1.vmap> <map1.kidx> <map2.vmap> <map2.kidx> "
                 "[map3.vmap map3.kidx ...] [options]\n"
                 "Options:\n"
                 "  --position-tolerance <m>  duplicate geometry radius (default 0.10)\n"
                 "  --descriptor-distance <N> maximum duplicate Hamming distance (default 32)\n"
                 "  --allow-camera-mismatch  permit cross-camera inputs (default)\n"
                 "  --reject-camera-mismatch reject inputs with different camera metadata\n";
}

bool ParseFloat(const char* text, float* value) {
    if (!text || !value) return false;
    char* end = nullptr;
    const float parsed = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(parsed)) return false;
    *value = parsed;
    return true;
}

bool ParseInt(const char* text, int* value) {
    if (!text || !value) return false;
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || parsed < 0 || parsed > 255) return false;
    *value = static_cast<int>(parsed);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        Usage();
        return 2;
    }
    Config config;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--position-tolerance" && i + 1 < argc) {
            if (!ParseFloat(argv[++i], &config.position_tolerance_m)) {
                std::cerr << "invalid --position-tolerance\n";
                return 2;
            }
        } else if (argument == "--descriptor-distance" && i + 1 < argc) {
            if (!ParseInt(argv[++i], &config.descriptor_tolerance)) {
                std::cerr << "invalid --descriptor-distance\n";
                return 2;
            }
        } else if (argument == "--allow-camera-mismatch") {
            config.allow_camera_mismatch = true;
        } else if (argument == "--reject-camera-mismatch") {
            config.allow_camera_mismatch = false;
        } else if (argument.rfind("--", 0) == 0) {
            std::cerr << "unknown option: " << argument << "\n";
            return 2;
        } else {
            positional.push_back(argument);
        }
    }
    if (positional.size() < 6 || positional.size() % 2 != 0) {
        Usage();
        return 2;
    }
    const std::string outputMap = positional[0];
    const std::string outputIndex = positional[1];
    std::vector<Input> inputs;
    for (std::size_t i = 2; i < positional.size(); i += 2) {
        Input input;
        std::string error;
        if (!LoadInput(positional[i], positional[i + 1], &input, &error)) {
            std::cerr << "failed to load input " << positional[i] << ": "
                      << error << "\n";
            return 1;
        }
        inputs.push_back(std::move(input));
    }
    MergeReport report;
    std::string error;
    if (!Merge(inputs, config, outputMap, outputIndex, &report, &error)) {
        std::cerr << "map merge failed: " << error << "\n";
        return 1;
    }
    std::cout << "merged_maps=" << inputs.size()
              << " input_features=" << report.input_features
              << " output_features=" << report.output_features
              << " duplicate_features=" << report.duplicate_features
              << " input_records=" << report.input_records
              << " output_records=" << report.output_records
              << " duplicate_record_rows=" << report.duplicate_record_rows
              << " camera_mismatch_inputs=" << report.camera_mismatch_inputs
              << " position_tolerance_m=" << std::setprecision(6)
              << config.position_tolerance_m
              << " descriptor_distance=" << config.descriptor_tolerance
              << " output_map=" << outputMap
              << " output_index=" << outputIndex << "\n";
    return 0;
}
