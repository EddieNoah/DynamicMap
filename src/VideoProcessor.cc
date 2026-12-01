#include "VideoProcessor.h"
#include "FrameInput.h"
#include "ImuInput.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

namespace ORB_SLAM3 {

VideoProcessor::VideoProcessor(System* pSystem,
                               const std::string& inputPath,
                               const std::string& depthSource,
                               double imageSequenceFps,
                               const std::vector<double>& frameTimestamps,
                               const std::string& imuSource)
    : mpSLAM(pSystem),
      mInputPath(inputPath),
      mDepthSource(depthSource),
      mImageSequenceFps(imageSequenceFps),
      mFrameTimestamps(frameTimestamps),
      mImuSource(imuSource) {}

namespace {

const char* TrackingStateName(int state) {
    switch (state) {
        case -1: return "SYSTEM_NOT_READY";
        case 0: return "NO_IMAGES_YET";
        case 1: return "NOT_INITIALIZED";
        case 2: return "OK";
        case 3: return "RECENTLY_LOST";
        case 4: return "LOST";
        case 5: return "OK_KLT";
        default: return "UNKNOWN";
    }
}

bool EnvFlagEnabled(const char* name) {
    const char* value = std::getenv(name);
    if (!value) return false;
    std::string s(value);
    std::transform(s.begin(), s.end(), s.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

int EnvIntValue(const char* name, int defaultValue) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return defaultValue;
    try { return std::stoi(value); }
    catch (...) { return defaultValue; }
}

bool IsUsableRgb(const cv::Mat& image) {
    return !image.empty() && image.rows > 0 && image.cols > 0 &&
           image.depth() == CV_8U &&
           (image.channels() == 1 || image.channels() == 3 || image.channels() == 4);
}

bool IsUsableDepth(const cv::Mat& depth, const cv::Size& rgbSize) {
    if (depth.empty() || depth.size() != rgbSize || depth.channels() != 1) return false;
    if (depth.type() != CV_8UC1 && depth.type() != CV_16UC1 &&
        depth.type() != CV_32FC1) return false;
    if (depth.type() == CV_8UC1 || depth.type() == CV_16UC1) {
        return cv::countNonZero(depth) > 0;
    }
    cv::Mat positive = depth > 0.0f;
    return cv::countNonZero(positive) > 0;
}

struct AtlasMapDiagnostic {
    Map* map = nullptr;
    bool bad = false;
    bool current = false;
    size_t mapPoints = 0;
    size_t keyframes = 0;
    size_t validKeyframes = 0;
    bool inertial = false;
    bool imuInitialized = false;
    bool imuBa1 = false;
    bool imuBa2 = false;
    long long firstKeyframeId = -1;
    long long lastKeyframeId = -1;
    long long firstFrameId = -1;
    long long lastFrameId = -1;
    double firstTimestamp = std::numeric_limits<double>::quiet_NaN();
    double lastTimestamp = std::numeric_limits<double>::quiet_NaN();
};

AtlasMapDiagnostic DescribeMap(Map* map, Map* currentMap) {
    AtlasMapDiagnostic result;
    result.map = map;
    if (!map) return result;

    result.bad = map->IsBad();
    result.current = map == currentMap;
    result.mapPoints = map->MapPointsInMap();
    const std::vector<KeyFrame*> keyframes = map->GetAllKeyFrames();
    result.keyframes = keyframes.size();
    result.inertial = map->IsInertial();
    result.imuInitialized = map->isImuInitialized();
    result.imuBa1 = map->GetIniertialBA1();
    result.imuBa2 = map->GetIniertialBA2();

    for (KeyFrame* keyframe : keyframes) {
        if (!keyframe || keyframe->isBad()) continue;
        ++result.validKeyframes;
        const long long keyframeId = static_cast<long long>(keyframe->mnId);
        const long long frameId = static_cast<long long>(keyframe->mnFrameId);
        if (result.firstKeyframeId < 0 || keyframeId < result.firstKeyframeId)
            result.firstKeyframeId = keyframeId;
        if (result.lastKeyframeId < 0 || keyframeId > result.lastKeyframeId)
            result.lastKeyframeId = keyframeId;
        if (result.firstFrameId < 0 || frameId < result.firstFrameId)
            result.firstFrameId = frameId;
        if (result.lastFrameId < 0 || frameId > result.lastFrameId)
            result.lastFrameId = frameId;
        if (std::isfinite(keyframe->mTimeStamp)) {
            if (!std::isfinite(result.firstTimestamp) ||
                keyframe->mTimeStamp < result.firstTimestamp) {
                result.firstTimestamp = keyframe->mTimeStamp;
            }
            if (!std::isfinite(result.lastTimestamp) ||
                keyframe->mTimeStamp > result.lastTimestamp) {
                result.lastTimestamp = keyframe->mTimeStamp;
            }
        }
    }
    return result;
}

std::string OptionalMapId(Map* map) {
    return map ? std::to_string(map->GetId()) : std::string("none");
}

std::string OptionalNumber(double value) {
    if (!std::isfinite(value)) return "none";
    std::ostringstream stream;
    stream << std::setprecision(12) << value;
    return stream.str();
}

} // namespace

Map* VideoProcessor::ProcessVideo() {
    FrameInput rgbInput(mInputPath, mImageSequenceFps, cv::IMREAD_COLOR);
    if (!rgbInput.Open()) return nullptr;

    const bool useDepth = !mDepthSource.empty();
    const bool useImu = !mImuSource.empty();
    FrameInput depthInput(mDepthSource, rgbInput.Fps(), cv::IMREAD_UNCHANGED);
    if (useDepth && !depthInput.Open()) return nullptr;

    const int rgbCount = rgbInput.FrameCount();
    const int depthCount = useDepth ? depthInput.FrameCount() : 0;
    std::string pairError;
    if (useDepth && !FrameInput::ValidatePair(rgbInput, depthInput, &pairError)) {
        std::cerr << "[VideoProcessor] RGB-D 输入不匹配：" << pairError
                  << " (rgb_frames=" << rgbCount
                  << ", depth_frames=" << depthCount << ")" << std::endl;
        return nullptr;
    }
    if (!mFrameTimestamps.empty() && rgbCount > 0 &&
        mFrameTimestamps.size() != static_cast<size_t>(rgbCount)) {
        std::cerr << "[VideoProcessor] 时间戳数量与 RGB 帧数不匹配：timestamps="
                  << mFrameTimestamps.size() << " rgb_frames=" << rgbCount
                  << std::endl;
        return nullptr;
    }

    int startFrame = std::max(0, EnvIntValue("ROOM_MAPPING_START_FRAME", 0));
    int endFrame = EnvIntValue("ROOM_MAPPING_END_FRAME", -1);
    if (rgbCount > 0 && (endFrame < 0 || endFrame > rgbCount)) endFrame = rgbCount;
    if (!mFrameTimestamps.empty() &&
        (endFrame < 0 ||
         endFrame > static_cast<int>(mFrameTimestamps.size()))) {
        endFrame = static_cast<int>(mFrameTimestamps.size());
    }
    if (endFrame >= 0 && endFrame <= startFrame) {
        std::cerr << "[VideoProcessor] 无效帧范围：[" << startFrame
                  << ", " << endFrame << ")" << std::endl;
        return nullptr;
    }

    ImuInput imuInput;
    if (useImu) {
        if (mFrameTimestamps.empty()) {
            std::cerr << "[VideoProcessor] IMU 模式必须提供真实图像时间戳"
                      << std::endl;
            return nullptr;
        }
        std::string imuError;
        if (!imuInput.Load(mImuSource, &imuError)) {
            std::cerr << "[VideoProcessor] IMU 输入无效：" << imuError
                      << std::endl;
            return nullptr;
        }
        const int requestedStartFrame = startFrame;
        const int requestedEndFrame = endFrame;
        const double coverageTolerance = 0.01;
        while (startFrame < endFrame &&
               imuInput.FirstTimestamp() >
                   mFrameTimestamps[static_cast<size_t>(startFrame)] +
                       coverageTolerance) {
            ++startFrame;
        }
        while (endFrame > startFrame &&
               imuInput.LastTimestamp() <
                   mFrameTimestamps[static_cast<size_t>(endFrame - 1)] -
                       coverageTolerance) {
            --endFrame;
        }
        if (startFrame != requestedStartFrame || endFrame != requestedEndFrame) {
            std::cout << "[VideoProcessor] IMU 覆盖裁剪：range=["
                      << requestedStartFrame << "," << requestedEndFrame
                      << ") -> [" << startFrame << "," << endFrame << ")"
                      << std::endl;
        }
        if (endFrame <= startFrame ||
            !imuInput.Covers(
                mFrameTimestamps[static_cast<size_t>(startFrame)],
                mFrameTimestamps[static_cast<size_t>(endFrame - 1)],
                coverageTolerance, &imuError)) {
            std::cerr << "[VideoProcessor] IMU 时间范围无效：" << imuError
                      << std::endl;
            return nullptr;
        }
        std::cout << "[VideoProcessor] IMU 打开成功：samples="
                  << imuInput.Size() << " frequency="
                  << imuInput.MedianFrequency() << " Hz range=["
                  << imuInput.FirstTimestamp() << ","
                  << imuInput.LastTimestamp() << "]" << std::endl;
    }

    const double fps = rgbInput.Fps();
    const int frameDelay = std::max(1, static_cast<int>(1000.0 / fps));
    const bool realtime = EnvFlagEnabled("ROOM_MAPPING_REALTIME");
    const bool trackingDiagnostics =
        EnvFlagEnabled("ROOM_MAPPING_TRACKING_DIAGNOSTICS");

    std::cout << "[VideoProcessor] 输入打开成功：type="
              << (rgbInput.IsImageSequence() ? "images" : "video")
              << " sensor="
              << (useImu ? (useDepth ? "RGB-D-inertial"
                                     : "monocular-inertial")
                         : (useDepth ? "RGB-D" : "monocular"))
              << " fps=" << fps << " frames=" << rgbCount
              << " size=" << rgbInput.ImageSize().width << "x"
              << rgbInput.ImageSize().height << " range=[" << startFrame << ","
              << (endFrame >= 0 ? std::to_string(endFrame) : std::string("end"))
              << ") realtime=" << (realtime ? "on" : "off")
              << " tracking_diagnostics="
              << (trackingDiagnostics ? "on" : "off") << std::endl;

    int processed = 0;
    int skippedRgb = 0;
    int skippedDepth = 0;
    size_t imuMeasurementsSent = 0;
    int imuEmptyFrames = 0;
    if (useImu && startFrame > 0) {
        const std::vector<IMU::Point> discarded = imuInput.ConsumeThrough(
            mFrameTimestamps[static_cast<size_t>(startFrame - 1)]);
        std::cout << "[VideoProcessor] IMU 起始游标推进：discarded="
                  << discarded.size() << " through_frame="
                  << (startFrame - 1) << std::endl;
    }
    int sourceFrame = 0;
    // System publishes mTrackingState only after the first Track* call.
    int previousTrackingState = 0;  // Tracking::NO_IMAGES_YET
    Map* previousMap = mpSLAM->GetCurrentMap();
    InputFrame rgb;
    while ((endFrame < 0 || sourceFrame < endFrame) && rgbInput.ReadNext(rgb)) {
        sourceFrame = rgb.index + 1;
        if (rgb.index < startFrame) continue;
        if (!IsUsableRgb(rgb.image)) {
            ++skippedRgb;
            continue;
        }
        const double frameTimestamp = mFrameTimestamps.empty()
            ? rgb.timestamp
            : mFrameTimestamps[static_cast<size_t>(rgb.index)];
        if (!std::isfinite(frameTimestamp)) {
            std::cerr << "[VideoProcessor] 图像时间戳无效，index="
                      << rgb.index << std::endl;
            return nullptr;
        }

        std::vector<IMU::Point> imuMeasurements;
        InputFrame depth;
        if (useDepth) {
            if (!depthInput.ReadAt(rgb.index, depth) ||
                !IsUsableDepth(depth.image, rgb.image.size())) {
                ++skippedDepth;
                if (skippedDepth <= 10) {
                    std::cerr << "[VideoProcessor] 深度帧无效，跳过 index="
                              << rgb.index << std::endl;
                }
                continue;
            }
        }

        // Consume IMU only after all image inputs for this frame have passed
        // validation.  Otherwise a dropped RGB-D frame would silently move
        // the IMU cursor forward and deprive the next valid frame of the
        // measurements spanning the dropped interval.
        if (useImu) {
            imuMeasurements = imuInput.ConsumeThrough(frameTimestamp);
            imuMeasurementsSent += imuMeasurements.size();
            if (imuMeasurements.empty()) ++imuEmptyFrames;
        }

        if (useDepth) {
            // The depth frame was validated above.
            mpSLAM->TrackRGBD(rgb.image, depth.image, frameTimestamp,
                              imuMeasurements, rgb.name);
        } else {
            mpSLAM->TrackMonocular(rgb.image, frameTimestamp,
                                   imuMeasurements, rgb.name);
        }

        ++processed;
        const int trackingState = mpSLAM->GetTrackingState();
        Map* pMap = mpSLAM->GetCurrentMap();
        const bool stateChanged = trackingState != previousTrackingState;
        const bool mapChanged = pMap != previousMap;
        const bool periodicProgress = processed == 1 || processed % 30 == 0;
        const bool needsFrameCounts =
            trackingDiagnostics || stateChanged || mapChanged || periodicProgress;
        size_t trackedMapPointSlots = 0;
        size_t extractedKeypoints = 0;
        if (needsFrameCounts) {
            const std::vector<MapPoint*> tracked = mpSLAM->GetTrackedMapPoints();
            trackedMapPointSlots = static_cast<size_t>(std::count_if(
                tracked.begin(), tracked.end(),
                [](MapPoint* point) { return point != nullptr; }));
            extractedKeypoints = mpSLAM->GetTrackedKeyPointsUn().size();
        }

        if (trackingDiagnostics) {
            std::cout << "[VideoProcessor] tracking_frame=" << processed
                      << " source_frame=" << rgb.index
                      << " t=" << frameTimestamp
                      << " state=" << TrackingStateName(trackingState)
                      << " map_id=" << OptionalMapId(pMap)
                      << " associated_slots=" << trackedMapPointSlots
                      << " keypoints=" << extractedKeypoints
                      << " kfs=" << (pMap ? pMap->KeyFramesInMap() : 0)
                      << " mps=" << (pMap ? pMap->MapPointsInMap() : 0)
                      << " imu_initialized="
                      << (pMap && pMap->isImuInitialized() ? "yes" : "no")
                      << std::endl;
        }
        if (stateChanged || mapChanged) {
            std::cout << "[VideoProcessor] tracking_transition"
                      << " source_frame=" << rgb.index
                      << " t=" << frameTimestamp
                      << " state_from="
                      << TrackingStateName(previousTrackingState)
                      << " state_to=" << TrackingStateName(trackingState)
                      << " map_from=" << OptionalMapId(previousMap)
                      << " map_to=" << OptionalMapId(pMap)
                      << " associated_slots=" << trackedMapPointSlots
                      << " keypoints=" << extractedKeypoints << std::endl;
        }
        if (periodicProgress) {
            std::cout << "[VideoProcessor] frame=" << processed
                      << " source_frame=" << rgb.index;
            if (rgbCount > 0) std::cout << "/" << rgbCount;
            std::cout << " t=" << frameTimestamp
                      << " state=" << TrackingStateName(trackingState)
                      << " map_id=" << OptionalMapId(pMap)
                      << " associated_slots=" << trackedMapPointSlots
                      << " keypoints=" << extractedKeypoints
                      << " kfs=" << (pMap ? pMap->KeyFramesInMap() : 0)
                      << " mps=" << (pMap ? pMap->MapPointsInMap() : 0);
            if (useImu) {
                std::cout << " imu_initialized="
                          << (pMap && pMap->isImuInitialized() ? "yes" : "no");
            }
            std::cout
                      << std::endl;
        }
        previousTrackingState = trackingState;
        previousMap = pMap;
        cv::waitKey(realtime ? frameDelay : 1);
    }

    std::cout << "[VideoProcessor] 输入处理结束：frames=" << processed
              << " skipped_rgb=" << skippedRgb
              << " skipped_depth=" << skippedDepth
              << " final_state=" << TrackingStateName(mpSLAM->GetTrackingState());
    if (useImu) {
        Map* pMap = mpSLAM->GetCurrentMap();
        std::cout << " imu_sent=" << imuMeasurementsSent
                  << " imu_empty_frames=" << imuEmptyFrames
                  << " imu_remaining=" << imuInput.Remaining()
                  << " imu_initialized="
                  << (pMap && pMap->isImuInitialized() ? "yes" : "no");
    }
    std::cout
              << std::endl;

    return SelectBestMap(false);
}

Map* VideoProcessor::SelectBestMap(bool reportDiagnostics) const {
    if (!mpSLAM) return nullptr;

    Map* currentMap = mpSLAM->GetCurrentMap();
    std::vector<Map*> maps = mpSLAM->GetAllMaps();
    std::sort(maps.begin(), maps.end(), [](Map* lhs, Map* rhs) {
        if (!lhs) return false;
        if (!rhs) return true;
        return lhs->GetId() < rhs->GetId();
    });

    std::vector<AtlasMapDiagnostic> diagnostics;
    diagnostics.reserve(maps.size());
    for (Map* map : maps) diagnostics.push_back(DescribeMap(map, currentMap));

    const AtlasMapDiagnostic* best = nullptr;
    size_t eligibleMaps = 0;
    for (const AtlasMapDiagnostic& candidate : diagnostics) {
        if (!candidate.map || candidate.bad) continue;
        ++eligibleMaps;
        if (!best || candidate.mapPoints > best->mapPoints ||
            (candidate.mapPoints == best->mapPoints &&
             candidate.keyframes > best->keyframes)) {
            best = &candidate;
        }
    }

    Map* selectedMap = best ? best->map : currentMap;
    std::string reason = "no_eligible_map";
    if (!best && currentMap) {
        reason = "fallback_current_map";
    } else if (best && eligibleMaps == 1) {
        reason = "only_eligible_map";
    } else if (best) {
        bool pointTie = false;
        bool keyframeTie = false;
        for (const AtlasMapDiagnostic& candidate : diagnostics) {
            if (!candidate.map || candidate.bad || candidate.map == best->map)
                continue;
            if (candidate.mapPoints == best->mapPoints) {
                pointTie = true;
                if (candidate.keyframes == best->keyframes) keyframeTie = true;
            }
        }
        reason = !pointTie ? "max_map_points"
                           : (keyframeTie
                                  ? "map_point_keyframe_tie_lowest_map_id"
                                  : "map_point_tie_max_keyframes");
    }

    if (reportDiagnostics) {
        std::cout << "[VideoProcessor] atlas_summary maps=" << diagnostics.size()
                  << " eligible_maps=" << eligibleMaps
                  << " current_map_id=" << OptionalMapId(currentMap)
                  << std::endl;
        for (const AtlasMapDiagnostic& diagnostic : diagnostics) {
            if (!diagnostic.map) continue;
            const double span =
                std::isfinite(diagnostic.firstTimestamp) &&
                        std::isfinite(diagnostic.lastTimestamp)
                    ? diagnostic.lastTimestamp - diagnostic.firstTimestamp
                    : std::numeric_limits<double>::quiet_NaN();
            std::cout << "[VideoProcessor] atlas_map"
                      << " id=" << diagnostic.map->GetId()
                      << " selected="
                      << (diagnostic.map == selectedMap ? "yes" : "no")
                      << " current=" << (diagnostic.current ? "yes" : "no")
                      << " bad=" << (diagnostic.bad ? "yes" : "no")
                      << " keyframes=" << diagnostic.keyframes
                      << " valid_keyframes=" << diagnostic.validKeyframes
                      << " map_points=" << diagnostic.mapPoints
                      << " first_kf_id=" << diagnostic.firstKeyframeId
                      << " last_kf_id=" << diagnostic.lastKeyframeId
                      << " first_frame_id=" << diagnostic.firstFrameId
                      << " last_frame_id=" << diagnostic.lastFrameId
                      << " first_t="
                      << OptionalNumber(diagnostic.firstTimestamp)
                      << " last_t=" << OptionalNumber(diagnostic.lastTimestamp)
                      << " span_s=" << OptionalNumber(span)
                      << " inertial=" << (diagnostic.inertial ? "yes" : "no")
                      << " imu_initialized="
                      << (diagnostic.imuInitialized ? "yes" : "no")
                      << " imu_ba1=" << (diagnostic.imuBa1 ? "yes" : "no")
                      << " imu_ba2=" << (diagnostic.imuBa2 ? "yes" : "no")
                      << std::endl;
        }
        std::cout << "[VideoProcessor] atlas_selection"
                  << " policy=max_map_points_then_keyframes_then_lowest_map_id"
                  << " selected_map_id=" << OptionalMapId(selectedMap)
                  << " reason=" << reason;
        if (best) {
            std::cout << " map_points=" << best->mapPoints
                      << " keyframes=" << best->keyframes;
        }
        std::cout << std::endl;
    }
    return selectedMap;
}

} // namespace ORB_SLAM3
