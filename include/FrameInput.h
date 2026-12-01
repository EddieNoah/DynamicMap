#ifndef FRAME_INPUT_H
#define FRAME_INPUT_H

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <string>
#include <vector>

namespace ORB_SLAM3 {

struct InputFrame {
    cv::Mat image;
    int index = -1;
    double timestamp = 0.0;
    std::string name;
    std::string path;
};

// Uniform input for an encoded video, one image, or an image directory.
// Image directories use natural filename ordering (frame2 before frame10).
class FrameInput {
public:
    explicit FrameInput(const std::string& sourcePath,
                        double imageSequenceFps = 0.0,
                        int imageReadMode = cv::IMREAD_COLOR);

    bool Open();
    bool IsOpen() const;
    bool IsImageSequence() const { return mIsImageSequence; }

    bool ReadNext(InputFrame& frame);
    bool ReadAt(int sourceIndex, InputFrame& frame);
    void Reset();

    // Image sequences do not carry a reliable decoder FPS.  Call this after
    // loading the camera settings when the dataset provides the rate there.
    void SetImageSequenceFpsHint(double fps);

    double Fps() const { return mFps; }
    int FrameCount() const { return mFrameCount; }
    cv::Size ImageSize() const { return mImageSize; }
    const std::string& SourcePath() const { return mSourcePath; }
    const std::vector<std::string>& ImagePaths() const { return mImagePaths; }

    static bool IsSupportedImagePath(const std::string& path);
    static bool ValidatePair(const FrameInput& rgb,
                             const FrameInput& depth,
                             std::string* error = nullptr);

private:
    bool ReadImageAt(int sourceIndex, InputFrame& frame) const;
    bool FillVideoFrame(int sourceIndex, const cv::Mat& image,
                        InputFrame& frame) const;
    double ResolveImageFps(double hint) const;

    std::string mSourcePath;
    double mImageSequenceFpsHint = 0.0;
    int mImageReadMode = cv::IMREAD_COLOR;
    bool mOpened = false;
    bool mIsImageSequence = false;
    double mFps = 0.0;
    int mFrameCount = 0;
    int mNextIndex = 0;
    cv::Size mImageSize;
    std::vector<std::string> mImagePaths;
    cv::VideoCapture mCapture;
};

} // namespace ORB_SLAM3

#endif // FRAME_INPUT_H
