#include "FrameInput.h"

#include <boost/filesystem.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>

namespace ORB_SLAM3 {
namespace {

namespace fs = boost::filesystem;

std::string Lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool NaturalLess(const std::string& leftPath, const std::string& rightPath) {
    const std::string left = Lower(fs::path(leftPath).filename().string());
    const std::string right = Lower(fs::path(rightPath).filename().string());
    size_t i = 0;
    size_t j = 0;
    while (i < left.size() && j < right.size()) {
        const bool leftDigit = std::isdigit(static_cast<unsigned char>(left[i]));
        const bool rightDigit = std::isdigit(static_cast<unsigned char>(right[j]));
        if (leftDigit && rightDigit) {
            size_t leftEnd = i;
            size_t rightEnd = j;
            while (leftEnd < left.size() &&
                   std::isdigit(static_cast<unsigned char>(left[leftEnd]))) ++leftEnd;
            while (rightEnd < right.size() &&
                   std::isdigit(static_cast<unsigned char>(right[rightEnd]))) ++rightEnd;

            size_t leftSignificant = i;
            size_t rightSignificant = j;
            while (leftSignificant < leftEnd && left[leftSignificant] == '0') ++leftSignificant;
            while (rightSignificant < rightEnd && right[rightSignificant] == '0') ++rightSignificant;
            const size_t leftDigits = leftEnd - leftSignificant;
            const size_t rightDigits = rightEnd - rightSignificant;
            if (leftDigits != rightDigits) return leftDigits < rightDigits;
            const int cmp = left.compare(leftSignificant, leftDigits,
                                         right, rightSignificant, rightDigits);
            if (cmp != 0) return cmp < 0;
            const size_t leftWidth = leftEnd - i;
            const size_t rightWidth = rightEnd - j;
            if (leftWidth != rightWidth) return leftWidth < rightWidth;
            i = leftEnd;
            j = rightEnd;
            continue;
        }
        if (left[i] != right[j]) return left[i] < right[j];
        ++i;
        ++j;
    }
    if (left.size() != right.size()) return left.size() < right.size();
    return leftPath < rightPath;
}

} // namespace

FrameInput::FrameInput(const std::string& sourcePath,
                       double imageSequenceFps,
                       int imageReadMode)
    : mSourcePath(sourcePath),
      mImageSequenceFpsHint(imageSequenceFps),
      mImageReadMode(imageReadMode) {}

bool FrameInput::IsSupportedImagePath(const std::string& path) {
    const std::string extension = Lower(fs::path(path).extension().string());
    return extension == ".png" || extension == ".jpg" ||
           extension == ".jpeg" || extension == ".bmp" ||
           extension == ".tif" || extension == ".tiff" ||
           extension == ".pgm" || extension == ".ppm";
}

bool FrameInput::ValidatePair(const FrameInput& rgb,
                              const FrameInput& depth,
                              std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!rgb.IsOpen() || !depth.IsOpen()) return fail("RGB or depth input is not open");
    if (rgb.FrameCount() > 0 && depth.FrameCount() > 0 &&
        rgb.FrameCount() != depth.FrameCount()) {
        return fail("RGB/depth frame counts differ");
    }
    if (rgb.ImageSize().width <= 0 || rgb.ImageSize().height <= 0 ||
        depth.ImageSize().width <= 0 || depth.ImageSize().height <= 0) {
        return fail("RGB or depth image size is invalid");
    }
    if (rgb.ImageSize() != depth.ImageSize()) return fail("RGB/depth image sizes differ");
    if (error) error->clear();
    return true;
}

double FrameInput::ResolveImageFps(double hint) const {
    const char* environment = std::getenv("ROOM_MAPPING_INPUT_FPS");
    if (environment && environment[0] != '\0') {
        try {
            const double value = std::stod(environment);
            if (std::isfinite(value) && value > 1e-6) return value;
        } catch (...) {
        }
    }
    if (std::isfinite(hint) && hint > 1e-6) return hint;
    return 30.0;
}

bool FrameInput::Open() {
    mCapture.release();
    mImagePaths.clear();
    mOpened = false;
    mIsImageSequence = false;
    mFps = 0.0;
    mFrameCount = 0;
    mNextIndex = 0;
    mImageSize = cv::Size();

    const fs::path source(mSourcePath);
    boost::system::error_code error;
    if (fs::is_directory(source, error) && !error) {
        for (fs::directory_iterator it(source), end; it != end; ++it) {
            const std::string path = it->path().string();
            // Do not call status()/is_regular_file() for every entry here.
            // On vmhgfs-fuse that adds one synchronous metadata round-trip per
            // image and can make opening a sequence take several minutes.
            // The extension filter plus imread() below still rejects unusable
            // entries, while normal dataset directories contain only files.
            if (IsSupportedImagePath(path)) mImagePaths.push_back(path);
        }
        std::sort(mImagePaths.begin(), mImagePaths.end(), NaturalLess);
        mIsImageSequence = true;
    } else if (fs::is_regular_file(source, error) && !error &&
               IsSupportedImagePath(mSourcePath)) {
        mImagePaths.push_back(mSourcePath);
        mIsImageSequence = true;
    }

    if (mIsImageSequence) {
        if (mImagePaths.empty()) {
            std::cerr << "[FrameInput] 图片目录中没有受支持的图像："
                      << mSourcePath << std::endl;
            return false;
        }
        const cv::Mat first = cv::imread(mImagePaths.front(), mImageReadMode);
        if (first.empty()) {
            std::cerr << "[FrameInput] 无法读取首张图片："
                      << mImagePaths.front() << std::endl;
            return false;
        }
        mFps = ResolveImageFps(mImageSequenceFpsHint);
        mFrameCount = static_cast<int>(mImagePaths.size());
        mImageSize = first.size();
        mOpened = true;
        return true;
    }

    mCapture.open(mSourcePath);
    if (!mCapture.isOpened()) {
        std::cerr << "[FrameInput] 无法打开输入：" << mSourcePath << std::endl;
        return false;
    }
    mFps = mCapture.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(mFps) || mFps <= 1e-6) {
        mFps = ResolveImageFps(mImageSequenceFpsHint);
        std::cerr << "[FrameInput] 视频 FPS 无效，使用 " << mFps
                  << " FPS" << std::endl;
    }
    mFrameCount = static_cast<int>(mCapture.get(cv::CAP_PROP_FRAME_COUNT));
    mImageSize = cv::Size(
        static_cast<int>(mCapture.get(cv::CAP_PROP_FRAME_WIDTH)),
        static_cast<int>(mCapture.get(cv::CAP_PROP_FRAME_HEIGHT)));
    mOpened = true;
    return true;
}

bool FrameInput::IsOpen() const {
    return mOpened && (mIsImageSequence || mCapture.isOpened());
}

bool FrameInput::ReadImageAt(int sourceIndex, InputFrame& frame) const {
    frame = InputFrame();
    if (sourceIndex < 0 || sourceIndex >= static_cast<int>(mImagePaths.size())) return false;
    const std::string& path = mImagePaths[static_cast<size_t>(sourceIndex)];
    cv::Mat image = cv::imread(path, mImageReadMode);
    if (image.empty()) return false;
    frame.image = std::move(image);
    frame.index = sourceIndex;
    frame.timestamp = static_cast<double>(sourceIndex) / mFps;
    frame.name = fs::path(path).filename().string();
    frame.path = path;
    return true;
}

bool FrameInput::FillVideoFrame(int sourceIndex, const cv::Mat& image,
                                InputFrame& frame) const {
    frame = InputFrame();
    if (image.empty()) return false;
    frame.image = image;
    frame.index = sourceIndex;
    frame.timestamp = static_cast<double>(sourceIndex) / mFps;
    frame.name = std::string("frame_") + std::to_string(sourceIndex);
    frame.path = mSourcePath;
    return true;
}

bool FrameInput::ReadNext(InputFrame& frame) {
    if (!IsOpen()) return false;
    if (mIsImageSequence) {
        if (!ReadImageAt(mNextIndex, frame)) return false;
        ++mNextIndex;
        return true;
    }
    cv::Mat image;
    if (!mCapture.read(image) || image.empty()) return false;
    return FillVideoFrame(mNextIndex++, image, frame);
}

bool FrameInput::ReadAt(int sourceIndex, InputFrame& frame) {
    if (!IsOpen() || sourceIndex < 0) return false;
    if (mIsImageSequence) return ReadImageAt(sourceIndex, frame);
    const int current = static_cast<int>(
        std::llround(mCapture.get(cv::CAP_PROP_POS_FRAMES)));
    if (current != sourceIndex && !mCapture.set(cv::CAP_PROP_POS_FRAMES, sourceIndex)) {
        return false;
    }
    cv::Mat image;
    if (!mCapture.read(image) || image.empty()) return false;
    mNextIndex = sourceIndex + 1;
    return FillVideoFrame(sourceIndex, image, frame);
}

void FrameInput::Reset() {
    mNextIndex = 0;
    if (!mIsImageSequence && mCapture.isOpened()) {
        mCapture.set(cv::CAP_PROP_POS_FRAMES, 0.0);
    }
}

void FrameInput::SetImageSequenceFpsHint(double fps) {
    if (!std::isfinite(fps) || fps <= 1e-6) return;
    mImageSequenceFpsHint = fps;
    if (mIsImageSequence) mFps = ResolveImageFps(fps);
}

} // namespace ORB_SLAM3
