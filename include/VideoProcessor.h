#ifndef VIDEOPROCESSOR_H
#define VIDEOPROCESSOR_H

#include <opencv2/opencv.hpp>
#include "System.h"

#include <string>
#include <vector>

namespace ORB_SLAM3 {

class VideoProcessor {
public:
    VideoProcessor(System* pSystem,
                   const std::string& inputPath,
                   const std::string& depthSource = std::string(),
                   double imageSequenceFps = 0.0,
                   const std::vector<double>& frameTimestamps =
                       std::vector<double>(),
                   const std::string& imuSource = std::string());
    
    // 处理视频并返回生成的地图
    Map* ProcessVideo();

    // Select one independently anchored Atlas map for export. Call this after
    // System::Shutdown() when the returned map will be serialized so that
    // LocalMapping cannot change the selection counts in the background.
    Map* SelectBestMap(bool reportDiagnostics = true) const;

private:
    System* mpSLAM;
    std::string mInputPath;
    std::string mDepthSource;
    double mImageSequenceFps;
    std::vector<double> mFrameTimestamps;
    std::string mImuSource;
};

} // namespace ORB_SLAM3

#endif // VIDEOPROCESSOR_H
