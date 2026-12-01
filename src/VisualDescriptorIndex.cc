#include "VisualDescriptorIndex.h"

#include <opencv2/features2d.hpp>
#include <opencv2/flann.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ORB_SLAM3 {
namespace {

bool SetError(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

bool ValidDescriptorMatrix(const cv::Mat& descriptors) {
    return !descriptors.empty() && descriptors.type() == CV_8U &&
           descriptors.cols == 32 && descriptors.rows > 0;
}

VisualDescriptorIndexConfig NormalizedConfig(
    const VisualDescriptorIndexConfig& requested) {
    VisualDescriptorIndexConfig config = requested;
    config.table_number = std::max(1, std::min(64, config.table_number));
    config.key_size = std::max(4, std::min(32, config.key_size));
    config.multi_probe_level = std::max(0, std::min(4,
                                                     config.multi_probe_level));
    config.minimum_descriptors = std::max(1, config.minimum_descriptors);
    config.search_neighbours = std::max(1, std::min(256,
                                                      config.search_neighbours));
    return config;
}

}  // namespace

VisualDescriptorIndex::~VisualDescriptorIndex() = default;

bool VisualDescriptorIndex::MatchesConfig(
    const VisualDescriptorIndexConfig& requested) const {
    const VisualDescriptorIndexConfig config = NormalizedConfig(requested);
    return mConfig.enabled == config.enabled &&
           mConfig.table_number == config.table_number &&
           mConfig.key_size == config.key_size &&
           mConfig.multi_probe_level == config.multi_probe_level &&
           mConfig.minimum_descriptors == config.minimum_descriptors &&
           mConfig.search_neighbours == config.search_neighbours;
}

bool VisualDescriptorIndex::Build(
    const cv::Mat& descriptors,
    const VisualDescriptorIndexConfig& requested,
    std::string* error) {
    const VisualDescriptorIndexConfig config = NormalizedConfig(requested);
    mIndex.reset();
    mDescriptors.release();
    mConfig = config;
    if (!config.enabled) {
        if (error) error->clear();
        return true;
    }
    if (!ValidDescriptorMatrix(descriptors)) {
        return SetError(error,
                        "descriptor index requires an Nx32 CV_8U matrix");
    }
    if (descriptors.rows < config.minimum_descriptors) {
        return SetError(error, "descriptor matrix is below LSH size floor");
    }
    // FLANN chooses LSH bit projections through OpenCV's thread-local RNG.
    // Preserve its state so constructing an optional retrieval index cannot
    // perturb the seeded SLAM/PnP experiment that follows in the same thread.
    cv::RNG& rng = cv::theRNG();
    const uint64_t savedRngState = rng.state;
    try {
        mDescriptors = descriptors.clone();
        // LSH uses the binary Hamming distance. Passing the distance type is
        // essential: FLANN otherwise defaults to byte-wise L2 for CV_8U.
        mIndex.reset(new cv::flann::Index(
            mDescriptors,
            cv::flann::LshIndexParams(
                config.table_number, config.key_size,
                config.multi_probe_level),
            cvflann::FLANN_DIST_HAMMING));
        rng.state = savedRngState;
    } catch (const cv::Exception& exception) {
        rng.state = savedRngState;
        mIndex.reset();
        mDescriptors.release();
        return SetError(error, std::string("failed to build LSH index: ") +
                                   exception.what());
    } catch (const std::exception& exception) {
        rng.state = savedRngState;
        mIndex.reset();
        mDescriptors.release();
        return SetError(error, std::string("failed to build LSH index: ") +
                                   exception.what());
    }
    if (!Ready()) return SetError(error, "LSH index was not initialized");
    if (error) error->clear();
    return true;
}

bool VisualDescriptorIndex::KnnMatch(
    const cv::Mat& queryDescriptors,
    int neighbours,
    std::vector<std::vector<cv::DMatch>>* matches,
    std::size_t* examined) const {
    if (matches) matches->clear();
    if (examined) *examined = 0;
    if (!Ready() || !matches || queryDescriptors.empty() ||
        queryDescriptors.type() != CV_8U || queryDescriptors.cols != 32 ||
        queryDescriptors.rows <= 0) {
        return false;
    }
    const int k = std::max(1, std::min(
        std::min(neighbours, mConfig.search_neighbours), mDescriptors.rows));
    cv::Mat indices;
    cv::Mat distances;
    try {
        // SearchParams checks are ignored by FLANN's LSH implementation, but
        // sorted=true keeps the returned approximate neighbours convenient to
        // consume and deterministic for equal distances.
        mIndex->knnSearch(queryDescriptors, indices, distances, k,
                          cv::flann::SearchParams(32, 0.0f, true));
    } catch (const cv::Exception&) {
        return false;
    }
    if (indices.rows != queryDescriptors.rows || indices.cols < k ||
        distances.rows != queryDescriptors.rows || distances.cols < k) {
        return false;
    }

    matches->resize(static_cast<std::size_t>(queryDescriptors.rows));
    std::size_t totalExamined = 0;
    for (int query = 0; query < queryDescriptors.rows; ++query) {
        std::vector<cv::DMatch>& row = (*matches)[static_cast<std::size_t>(query)];
        row.reserve(static_cast<std::size_t>(k));
        for (int rank = 0; rank < k; ++rank) {
            const int train = indices.at<int>(query, rank);
            if (train < 0 || train >= mDescriptors.rows) continue;
            const int distance = distances.at<int>(query, rank);
            if (distance == std::numeric_limits<int>::max()) continue;
            row.emplace_back(query, train, static_cast<float>(distance));
            ++totalExamined;
        }
        // FLANN's result set is sorted, but re-sort to make this contract
        // independent of backend versions and to remove any duplicate row.
        std::sort(row.begin(), row.end(),
                  [](const cv::DMatch& left, const cv::DMatch& right) {
                      if (left.distance != right.distance) {
                          return left.distance < right.distance;
                      }
                      return left.trainIdx < right.trainIdx;
                  });
        row.erase(std::unique(row.begin(), row.end(),
                              [](const cv::DMatch& left,
                                 const cv::DMatch& right) {
                                  return left.trainIdx == right.trainIdx;
                              }),
                  row.end());
    }
    if (examined) *examined = totalExamined;
    return true;
}

}  // namespace ORB_SLAM3
