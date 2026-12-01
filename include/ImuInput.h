#ifndef IMU_INPUT_H
#define IMU_INPUT_H

#include "ImuTypes.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class FrameTimestampSequence {
public:
    bool Load(const std::string& path,
              int expectedCount = 0,
              std::string* error = nullptr);

    bool Empty() const { return mValues.empty(); }
    size_t Size() const { return mValues.size(); }
    double At(size_t index) const;
    double MedianFrequency() const;
    const std::vector<double>& Values() const { return mValues; }

    static int NearestIndex(const std::vector<double>& values,
                            double timestamp);

private:
    std::vector<double> mValues;
};

// TorWIC rows use: timestamp gyro_x gyro_y gyro_z acc_x acc_y acc_z.
class ImuInput {
public:
    bool Load(const std::string& path, std::string* error = nullptr);
    void Reset();

    bool Empty() const { return mMeasurements.empty(); }
    size_t Size() const { return mMeasurements.size(); }
    size_t Remaining() const { return mMeasurements.size() - mCursor; }
    double FirstTimestamp() const;
    double LastTimestamp() const;
    double MedianFrequency() const;

    bool Covers(double firstFrameTimestamp,
                double lastFrameTimestamp,
                double tolerance,
                std::string* error = nullptr) const;

    // Returns every not-yet-consumed sample through the first sample at or
    // after timestamp. The latter is needed by ORB-SLAM3 boundary interpolation.
    std::vector<IMU::Point> ConsumeThrough(double timestamp);

private:
    std::vector<IMU::Point> mMeasurements;
    size_t mCursor = 0;
};

} // namespace ORB_SLAM3

#endif // IMU_INPUT_H
