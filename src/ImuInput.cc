#include "ImuInput.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace ORB_SLAM3 {
namespace {

bool SetError(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

std::string DataPart(const std::string& line) {
    const size_t comment = line.find('#');
    return line.substr(0, comment);
}

double MedianFrequencyFromTimestamps(const std::vector<double>& timestamps) {
    if (timestamps.size() < 2) return 0.0;
    std::vector<double> intervals;
    intervals.reserve(timestamps.size() - 1);
    for (size_t index = 1; index < timestamps.size(); ++index) {
        const double interval = timestamps[index] - timestamps[index - 1];
        if (std::isfinite(interval) && interval > 0.0) {
            intervals.push_back(interval);
        }
    }
    if (intervals.empty()) return 0.0;
    const size_t middle = intervals.size() / 2;
    std::nth_element(intervals.begin(), intervals.begin() + middle,
                     intervals.end());
    double median = intervals[middle];
    if (intervals.size() % 2 == 0) {
        const double lower = *std::max_element(
            intervals.begin(), intervals.begin() + middle);
        median = 0.5 * (lower + median);
    }
    return median > 0.0 ? 1.0 / median : 0.0;
}

} // namespace

bool FrameTimestampSequence::Load(const std::string& path,
                                  int expectedCount,
                                  std::string* error) {
    mValues.clear();
    std::ifstream input(path.c_str());
    if (!input.is_open()) {
        return SetError(error, "cannot open frame timestamp file: " + path);
    }

    std::string line;
    int lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;
        std::istringstream row(DataPart(line));
        double timestamp = 0.0;
        if (!(row >> timestamp)) continue;
        if (!std::isfinite(timestamp)) {
            return SetError(error, "non-finite frame timestamp at line " +
                std::to_string(lineNumber));
        }
        if (!mValues.empty() && timestamp <= mValues.back()) {
            return SetError(error, "frame timestamps are not strictly increasing at line " +
                std::to_string(lineNumber));
        }
        mValues.push_back(timestamp);
    }
    if (mValues.empty()) {
        return SetError(error, "frame timestamp file is empty: " + path);
    }
    if (expectedCount > 0 &&
        mValues.size() != static_cast<size_t>(expectedCount)) {
        return SetError(error, "frame timestamp count " +
            std::to_string(mValues.size()) + " does not match image count " +
            std::to_string(expectedCount));
    }
    if (error) error->clear();
    return true;
}

double FrameTimestampSequence::At(size_t index) const {
    return index < mValues.size()
        ? mValues[index] : std::numeric_limits<double>::quiet_NaN();
}

double FrameTimestampSequence::MedianFrequency() const {
    return MedianFrequencyFromTimestamps(mValues);
}

int FrameTimestampSequence::NearestIndex(const std::vector<double>& values,
                                         double timestamp) {
    if (values.empty() || !std::isfinite(timestamp)) return -1;
    const auto upper = std::lower_bound(values.begin(), values.end(), timestamp);
    if (upper == values.begin()) return 0;
    if (upper == values.end()) return static_cast<int>(values.size() - 1);
    const size_t right = static_cast<size_t>(upper - values.begin());
    const size_t left = right - 1;
    return std::abs(values[right] - timestamp) <
                   std::abs(timestamp - values[left])
        ? static_cast<int>(right) : static_cast<int>(left);
}

bool ImuInput::Load(const std::string& path, std::string* error) {
    mMeasurements.clear();
    mCursor = 0;
    std::ifstream input(path.c_str());
    if (!input.is_open()) {
        return SetError(error, "cannot open IMU file: " + path);
    }

    std::string line;
    int lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;
        std::istringstream row(DataPart(line));
        double timestamp = 0.0;
        float gyroX = 0.0f;
        float gyroY = 0.0f;
        float gyroZ = 0.0f;
        float accX = 0.0f;
        float accY = 0.0f;
        float accZ = 0.0f;
        if (!(row >> timestamp)) continue;
        if (!(row >> gyroX >> gyroY >> gyroZ >> accX >> accY >> accZ)) {
            return SetError(error, "invalid IMU row at line " +
                std::to_string(lineNumber));
        }
        if (!std::isfinite(timestamp) || !std::isfinite(gyroX) ||
            !std::isfinite(gyroY) || !std::isfinite(gyroZ) ||
            !std::isfinite(accX) || !std::isfinite(accY) ||
            !std::isfinite(accZ)) {
            return SetError(error, "non-finite IMU value at line " +
                std::to_string(lineNumber));
        }
        if (!mMeasurements.empty() && timestamp <= mMeasurements.back().t) {
            return SetError(error, "IMU timestamps are not strictly increasing at line " +
                std::to_string(lineNumber));
        }
        mMeasurements.emplace_back(
            accX, accY, accZ, gyroX, gyroY, gyroZ, timestamp);
    }
    if (mMeasurements.empty()) {
        return SetError(error, "IMU file is empty: " + path);
    }
    if (error) error->clear();
    return true;
}

void ImuInput::Reset() {
    mCursor = 0;
}

double ImuInput::FirstTimestamp() const {
    return mMeasurements.empty()
        ? std::numeric_limits<double>::quiet_NaN()
        : mMeasurements.front().t;
}

double ImuInput::LastTimestamp() const {
    return mMeasurements.empty()
        ? std::numeric_limits<double>::quiet_NaN()
        : mMeasurements.back().t;
}

double ImuInput::MedianFrequency() const {
    std::vector<double> timestamps;
    timestamps.reserve(mMeasurements.size());
    for (const IMU::Point& measurement : mMeasurements) {
        timestamps.push_back(measurement.t);
    }
    return MedianFrequencyFromTimestamps(timestamps);
}

bool ImuInput::Covers(double firstFrameTimestamp,
                      double lastFrameTimestamp,
                      double tolerance,
                      std::string* error) const {
    if (mMeasurements.empty()) return SetError(error, "IMU input is empty");
    if (!std::isfinite(firstFrameTimestamp) ||
        !std::isfinite(lastFrameTimestamp) ||
        lastFrameTimestamp < firstFrameTimestamp) {
        return SetError(error, "invalid frame timestamp interval");
    }
    const double margin = std::max(0.0, tolerance);
    if (FirstTimestamp() > firstFrameTimestamp + margin) {
        return SetError(error, "IMU starts after the first frame");
    }
    if (LastTimestamp() < lastFrameTimestamp - margin) {
        return SetError(error, "IMU ends before the last frame");
    }
    if (error) error->clear();
    return true;
}

std::vector<IMU::Point> ImuInput::ConsumeThrough(double timestamp) {
    std::vector<IMU::Point> result;
    if (!std::isfinite(timestamp)) return result;
    while (mCursor < mMeasurements.size()) {
        const IMU::Point& measurement = mMeasurements[mCursor++];
        result.push_back(measurement);
        if (measurement.t >= timestamp) break;
    }
    return result;
}

} // namespace ORB_SLAM3
