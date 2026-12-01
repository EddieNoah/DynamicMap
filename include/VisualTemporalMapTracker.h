#ifndef DYNAMICMAP_VISUAL_TEMPORAL_MAP_TRACKER_H
#define DYNAMICMAP_VISUAL_TEMPORAL_MAP_TRACKER_H

#include "VisualLocalizer.h"

namespace ORB_SLAM3 {

// Bounded image-to-image association cache for the existing map localizer.
// Every returned association names an actual current ORB row and must still
// pass the normal trusted-map PnP estimator. No geometry or pose is updated.
class VisualTemporalMapTracker {
public:
    struct Config {
        std::size_t maximum_tracks = 256;
        int maximum_age_frames = 10;
        int minimum_observations = 2;
        double maximum_time_gap_s = 0.5;
        float maximum_forward_backward_error_px = 1.0f;
        float maximum_flow_error = 20.0f;
        float association_radius_px = 3.0f;
        int maximum_hamming_distance = 80;
        float descriptor_ratio = 0.80f;
    };
    VisualTemporalMapTracker();
    explicit VisualTemporalMapTracker(const Config& config);
    void Reset();
    // Track first; seed only after a fresh global retrieval on this image.
    std::vector<VisualQueryMapAssociation> TrackFrame(
        const cv::Mat& gray, const VisualQueryFeatures& query,
        const VisualLocalizationResult& metadata,
        const VisualFeatureMap& map, int frame_index, double timestamp);
    void SeedCurrent(const VisualQueryFeatures& query,
        const VisualLocalizationResult& global_result,
        const VisualFeatureMap& map, int frame_index, double timestamp);
    std::vector<VisualQueryMapAssociation> Advance(
        const cv::Mat& gray, const VisualQueryFeatures& query,
        const VisualLocalizationResult& global_result,
        const VisualFeatureMap& map, int frame_index, double timestamp);

private:
    std::vector<VisualQueryMapAssociation> Collect();
    struct Track {
        int feature_index = -1;
        int query_feature_index = -1;
        cv::Point2f pixel;
        int octave = 0;
        int observations = 1;
        int age = 0;
        float descriptor_distance = 0.0f;
    };
    Config mConfig;
    cv::Mat mPreviousGray;
    std::vector<Track> mTracks;
    const VisualFeatureMap* mMap = nullptr;
    std::size_t mMapSize = 0;
    int mBoundary = -1;
    int mFrameIndex = -1;
    double mTimestamp = -1.0;
};

}  // namespace ORB_SLAM3
#endif
