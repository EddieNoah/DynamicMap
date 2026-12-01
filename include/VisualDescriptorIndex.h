#ifndef ORB_SLAM3_VISUAL_DESCRIPTOR_INDEX_H
#define ORB_SLAM3_VISUAL_DESCRIPTOR_INDEX_H

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/flann/miniflann.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

// Runtime-only approximate inverted index for binary descriptors. The index
// is deliberately rebuilt from the portable descriptor matrix after loading;
// no OpenCV/FLANN implementation details are serialized into map files.
struct VisualDescriptorIndexConfig {
    bool enabled = true;
    // LSH parameters follow the FLANN binary-descriptor implementation.
    int table_number = 4;
    int key_size = 20;
    int multi_probe_level = 0;
    int minimum_descriptors = 512;
    // Number of approximate neighbours requested per query descriptor. The
    // caller may request fewer; the index keeps this as an upper bound.
    int search_neighbours = 32;
};

class VisualDescriptorIndex {
public:
    VisualDescriptorIndex() = default;
    ~VisualDescriptorIndex();

    VisualDescriptorIndex(const VisualDescriptorIndex&) = delete;
    VisualDescriptorIndex& operator=(const VisualDescriptorIndex&) = delete;

    // Build an LSH index over an N x 32 CV_8U descriptor matrix. The matrix is
    // copied so the index remains valid if the caller later reallocates it.
    bool Build(const cv::Mat& descriptors,
               const VisualDescriptorIndexConfig& config,
               std::string* error = nullptr);

    void Clear() {
        mIndex.reset();
        mDescriptors.release();
        mConfig = VisualDescriptorIndexConfig();
    }

    // Search all query rows. Each returned DMatch has queryIdx equal to the
    // query row and trainIdx equal to a row in the matrix passed to Build().
    // Distances are exact Hamming distances for the returned LSH candidates.
    bool KnnMatch(const cv::Mat& queryDescriptors,
                 int neighbours,
                 std::vector<std::vector<cv::DMatch>>* matches,
                 std::size_t* examined = nullptr) const;

    bool Ready() const { return mIndex != nullptr && !mDescriptors.empty(); }
    std::size_t DescriptorCount() const {
        return static_cast<std::size_t>(mDescriptors.rows);
    }
    const VisualDescriptorIndexConfig& Config() const { return mConfig; }
    bool MatchesConfig(const VisualDescriptorIndexConfig& config) const;

private:
    cv::Mat mDescriptors;
    VisualDescriptorIndexConfig mConfig;
    std::unique_ptr<cv::flann::Index> mIndex;
};

}  // namespace ORB_SLAM3

#endif  // ORB_SLAM3_VISUAL_DESCRIPTOR_INDEX_H
