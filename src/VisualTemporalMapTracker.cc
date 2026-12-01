#include "VisualTemporalMapTracker.h"
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace ORB_SLAM3 {
namespace {
bool Usable(const VisualFeatureMap& map, int index, int boundary) {
    if(index < 0 || index >= static_cast<int>(map.Size())) return false;
    const auto& feature = map.Features()[index];
    return feature.position.allFinite() &&
        feature.lifecycle != VisualFeatureLifecycleState::OBSOLETE &&
        feature.lifecycle != VisualFeatureLifecycleState::REPLACED &&
        ((boundary >= 0 && index < boundary) || feature.globally_verified);
}
float Distance(const VisualFeature& feature, const cv::Mat& descriptor) {
    float best = std::numeric_limits<float>::infinity();
    const auto compare = [&](const cv::Mat& candidate) {
        if(candidate.type() == CV_8U && candidate.rows == 1 && candidate.cols == 32)
            best = std::min(best, static_cast<float>(
                cv::norm(candidate, descriptor, cv::NORM_HAMMING)));
    };
    compare(feature.descriptor);
    for(const auto& candidate : feature.descriptors) compare(candidate);
    return best;
}
bool InImage(const cv::Point2f& point, const cv::Mat& image) {
    return std::isfinite(point.x) && std::isfinite(point.y) &&
        point.x >= 0 && point.y >= 0 && point.x < image.cols && point.y < image.rows;
}
}

VisualTemporalMapTracker::VisualTemporalMapTracker() : VisualTemporalMapTracker(Config()) {}
VisualTemporalMapTracker::VisualTemporalMapTracker(const Config& config) : mConfig(config) {
    mConfig.maximum_tracks = std::max<std::size_t>(1, mConfig.maximum_tracks);
    mConfig.maximum_age_frames = std::max(1, mConfig.maximum_age_frames);
    mConfig.minimum_observations = std::max(2, mConfig.minimum_observations);
    const Config defaults;
    if(!std::isfinite(mConfig.maximum_time_gap_s) || mConfig.maximum_time_gap_s <= 0)
        mConfig.maximum_time_gap_s = defaults.maximum_time_gap_s;
    if(!std::isfinite(mConfig.maximum_forward_backward_error_px) ||
       mConfig.maximum_forward_backward_error_px < 0)
        mConfig.maximum_forward_backward_error_px = defaults.maximum_forward_backward_error_px;
    if(!std::isfinite(mConfig.maximum_flow_error) || mConfig.maximum_flow_error < 0)
        mConfig.maximum_flow_error = defaults.maximum_flow_error;
    if(!std::isfinite(mConfig.association_radius_px) || mConfig.association_radius_px <= 0)
        mConfig.association_radius_px = defaults.association_radius_px;
    mConfig.maximum_hamming_distance = std::max(0, std::min(256, mConfig.maximum_hamming_distance));
    if(!std::isfinite(mConfig.descriptor_ratio) ||
       mConfig.descriptor_ratio <= 0 || mConfig.descriptor_ratio >= 1)
        mConfig.descriptor_ratio = defaults.descriptor_ratio;
}
void VisualTemporalMapTracker::Reset() {
    mPreviousGray.release(); mTracks.clear(); mMap = nullptr; mMapSize = 0;
    mBoundary = -1; mFrameIndex = -1; mTimestamp = -1.0;
}

std::vector<VisualQueryMapAssociation> VisualTemporalMapTracker::TrackFrame(
    const cv::Mat& gray, const VisualQueryFeatures& query,
    const VisualLocalizationResult& global_result,
    const VisualFeatureMap& map, int frame_index, double timestamp) {
    std::vector<VisualQueryMapAssociation> associations;
    if(gray.type() != CV_8UC1 || gray.empty() || query.descriptors.type() != CV_8U ||
       query.descriptors.cols != 32 || query.descriptors.rows != static_cast<int>(query.keypoints.size()) ||
       query.image_width != gray.cols || query.image_height != gray.rows ||
       frame_index < 0 || !std::isfinite(timestamp)) {
        Reset(); return associations;
    }
    const int boundary = global_result.appended_landmark_boundary_known &&
        global_result.indexed_feature_count >= 0 &&
        global_result.indexed_feature_count <= static_cast<int>(map.Size())
        ? global_result.indexed_feature_count : -1;
    if(mMap != &map || mMapSize != map.Size() || mBoundary != boundary ||
       frame_index != mFrameIndex + 1 || timestamp <= mTimestamp ||
       timestamp - mTimestamp > mConfig.maximum_time_gap_s ||
       (!mPreviousGray.empty() && mPreviousGray.size() != gray.size())) Reset();

    std::map<int, Track> current;
    if(!mPreviousGray.empty() && !mTracks.empty()) {
        std::vector<cv::Point2f> old, forward, backward;
        for(const auto& track : mTracks) old.push_back(track.pixel);
        std::vector<unsigned char> forward_ok, backward_ok;
        std::vector<float> forward_error, backward_error;
        try {
            const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01);
            cv::calcOpticalFlowPyrLK(mPreviousGray, gray, old, forward,
                forward_ok, forward_error, cv::Size(21, 21), 3, criteria);
            cv::calcOpticalFlowPyrLK(gray, mPreviousGray, forward, backward,
                backward_ok, backward_error, cv::Size(21, 21), 3, criteria);
        } catch(const cv::Exception&) {
            forward_ok.assign(old.size(), 0);
        }
        for(std::size_t i = 0; i < mTracks.size(); ++i) {
            const auto& previous = mTracks[i];
            if(i >= forward_ok.size() || !forward_ok[i] || i >= backward_ok.size() ||
               !backward_ok[i] || i >= forward.size() || i >= backward.size() ||
               i >= forward_error.size() || !InImage(forward[i], gray) ||
               !InImage(backward[i], mPreviousGray) ||
               !std::isfinite(forward_error[i]) || forward_error[i] > mConfig.maximum_flow_error ||
               cv::norm(backward[i] - old[i]) > mConfig.maximum_forward_backward_error_px ||
               previous.age >= mConfig.maximum_age_frames ||
               !Usable(map, previous.feature_index, boundary)) continue;
            int best_index = -1;
            float best = std::numeric_limits<float>::infinity(), second = best;
            const auto& feature = map.Features()[previous.feature_index];
            for(std::size_t k = 0; k < query.keypoints.size(); ++k) {
                const auto& key = query.keypoints[k];
                if(std::abs(key.octave - previous.octave) > 1 || !InImage(key.pt, gray) ||
                   cv::norm(key.pt - forward[i]) > mConfig.association_radius_px) continue;
                const float distance = Distance(feature, query.descriptors.row(k));
                if(distance < best) { second = best; best = distance; best_index = k; }
                else second = std::min(second, distance);
            }
            if(best_index < 0 || best > mConfig.maximum_hamming_distance ||
               (std::isfinite(second) && best >= mConfig.descriptor_ratio * second)) continue;
            Track track = previous;
            track.query_feature_index = best_index;
            track.pixel = query.keypoints[best_index].pt;
            track.octave = query.keypoints[best_index].octave;
            track.descriptor_distance = best;
            ++track.observations; ++track.age;
            current[track.feature_index] = track;
        }
    }
    // Duplicate image identities are ambiguous, even when both tracks flow
    // smoothly. Drop both instead of letting input order choose a map alias.
    std::map<int, int> query_counts;
    for(const auto& entry : current) ++query_counts[entry.second.query_feature_index];
    for(auto entry = current.begin(); entry != current.end();) {
        if(query_counts[entry->second.query_feature_index] != 1) entry = current.erase(entry);
        else ++entry;
    }
    mTracks.clear();
    for(const auto& entry : current) mTracks.push_back(entry.second);
    mPreviousGray = gray.clone(); mMap = &map; mMapSize = map.Size(); mBoundary = boundary;
    mFrameIndex = frame_index; mTimestamp = timestamp;
    return Collect();
}

void VisualTemporalMapTracker::SeedCurrent(
    const VisualQueryFeatures& query, const VisualLocalizationResult& global_result,
    const VisualFeatureMap& map, int frame_index, double timestamp) {
    if(mMap != &map || mMapSize != map.Size() || mPreviousGray.empty() ||
       frame_index != mFrameIndex || timestamp != mTimestamp ||
       query.descriptors.type() != CV_8U || query.descriptors.cols != 32 ||
       query.descriptors.rows != static_cast<int>(query.keypoints.size()) ||
       query.image_width != mPreviousGray.cols || query.image_height != mPreviousGray.rows) return;
    const int boundary = global_result.appended_landmark_boundary_known &&
        global_result.indexed_feature_count >= 0 &&
        global_result.indexed_feature_count <= static_cast<int>(map.Size())
        ? global_result.indexed_feature_count : -1;
    if(boundary != mBoundary) { mTracks.clear(); mBoundary = boundary; }
    const cv::Mat& gray = mPreviousGray;
    std::map<int, Track> current;
    for(const auto& track : mTracks) current.emplace(track.feature_index, track);
    std::map<int, int> query_counts;
    std::map<int, Track> seeds;
    std::map<int, int> seed_feature_counts, seed_query_counts;
    std::set<std::pair<int, int>> seed_pairs;
    for(const auto& match : global_result.pnp_match_diagnostics) {
        if(!match.used_for_pnp || (global_result.solved && !match.inlier) ||
           !Usable(map, match.feature_index, boundary) || match.query_feature_index < 0 ||
           match.query_feature_index >= query.descriptors.rows) continue;
        const auto& key = query.keypoints[match.query_feature_index];
        if(!InImage(key.pt, gray)) continue;
        const float distance = Distance(map.Features()[match.feature_index],
                                        query.descriptors.row(match.query_feature_index));
        if(!std::isfinite(distance) || distance > mConfig.maximum_hamming_distance) continue;
        if(!seed_pairs.emplace(match.feature_index, match.query_feature_index).second) continue;
        ++seed_feature_counts[match.feature_index];
        ++seed_query_counts[match.query_feature_index];
        Track track;
        track.feature_index = match.feature_index;
        track.query_feature_index = match.query_feature_index;
        track.pixel = key.pt; track.octave = key.octave;
        track.descriptor_distance = distance;
        seeds[track.feature_index] = track;
    }
    for(const auto& seed : seeds) {
        const auto& fresh = seed.second;
        if(seed_feature_counts[fresh.feature_index] != 1 ||
           seed_query_counts[fresh.query_feature_index] != 1) continue;
        bool conflicting = false;
        for(auto entry = current.begin(); entry != current.end();) {
            if(entry->second.query_feature_index == fresh.query_feature_index &&
               entry->first != fresh.feature_index) {
                entry = current.erase(entry); conflicting = true;
            } else ++entry;
        }
        if(conflicting && !global_result.solved) continue;
        auto found = current.find(fresh.feature_index);
        Track track = fresh;
        // A different current ORB row is a new seed. It cannot inherit the
        // maturity of a flow track that disagrees with global matching.
        if(found != current.end() &&
           found->second.query_feature_index == fresh.query_feature_index)
            track.observations = found->second.observations;
        current[track.feature_index] = track;
    }
    query_counts.clear();
    for(const auto& entry : current) ++query_counts[entry.second.query_feature_index];
    for(auto entry = current.begin(); entry != current.end();) {
        if(query_counts[entry->second.query_feature_index] != 1) entry = current.erase(entry);
        else ++entry;
    }
    mTracks.clear();
    for(const auto& entry : current) mTracks.push_back(entry.second);
    Collect();
}

std::vector<VisualQueryMapAssociation> VisualTemporalMapTracker::Collect() {
    std::vector<VisualQueryMapAssociation> associations;
    std::sort(mTracks.begin(), mTracks.end(), [](const Track& a, const Track& b) {
        if(a.observations != b.observations) return a.observations > b.observations;
        if(a.age != b.age) return a.age < b.age;
        if(a.descriptor_distance != b.descriptor_distance)
            return a.descriptor_distance < b.descriptor_distance;
        return a.feature_index < b.feature_index;
    });
    if(mTracks.size() > mConfig.maximum_tracks) mTracks.resize(mConfig.maximum_tracks);
    for(const auto& track : mTracks) {
        if(track.observations < mConfig.minimum_observations) continue;
        associations.push_back({track.feature_index, track.query_feature_index,
                                track.descriptor_distance});
    }
    return associations;
}

std::vector<VisualQueryMapAssociation> VisualTemporalMapTracker::Advance(
    const cv::Mat& gray, const VisualQueryFeatures& query,
    const VisualLocalizationResult& global_result,
    const VisualFeatureMap& map, int frame_index, double timestamp) {
    TrackFrame(gray, query, global_result, map, frame_index, timestamp);
    SeedCurrent(query, global_result, map, frame_index, timestamp);
    return Collect();
}
}  // namespace ORB_SLAM3
