#include "Optimizer.h"
#include "KeyFrame.h"
#include "Map.h"
#include <iostream>
#include <limits>

using namespace ORB_SLAM3;
int main() {
    // A fixed, rejected scale with optimizable bias isolates writeback from
    // solver convergence. Even if bias priors move their vertices toward zero,
    // rejection must preserve the live keyframe and the caller's bias state.
    Map map;
    KeyFrame keyframe;
    keyframe.mnId = 0;
    keyframe.bImu = false;
    keyframe.mpCamera = nullptr;
    keyframe.mpCamera2 = nullptr;
    keyframe.mpImuPreintegrated = nullptr;
    keyframe.UpdateMap(&map);
    keyframe.mImuCalib = IMU::Calib(Sophus::SE3f(), 0.01f, 0.1f, 0.001f, 0.01f);
    keyframe.SetPose(Sophus::SE3f());
    const Eigen::Vector3f velocity(1, 2, 3);
    keyframe.SetVelocity(velocity);
    const IMU::Bias initialBias(0.1f, 0.2f, 0.3f, 0.01f, 0.02f, 0.03f);
    keyframe.SetNewBias(initialBias);
    map.AddKeyFrame(&keyframe);
    Eigen::Matrix3d gravity = Eigen::Matrix3d::Identity();
    Eigen::Vector3d gyro = keyframe.GetGyroBias().cast<double>();
    Eigen::Vector3d acc = keyframe.GetAccBias().cast<double>();
    const Eigen::Vector3d initialGyro = gyro, initialAcc = acc;
    double scale = 0.01;
    Eigen::MatrixXd info;
    Optimizer::InertialOptimization(&map, gravity, scale, gyro, acc, false, info);
    const bool preserved = !std::isfinite(scale) &&
        (keyframe.GetVelocity() - velocity).norm() < 1e-6f &&
        (keyframe.GetGyroBias().cast<double>() - initialGyro).norm() < 1e-6 &&
        (keyframe.GetAccBias().cast<double>() - initialAcc).norm() < 1e-6 &&
        (gyro - initialGyro).norm() < 1e-10 &&
        (acc - initialAcc).norm() < 1e-10;
    map.EraseKeyFrame(&keyframe);
    if (!preserved) std::cerr << "Rejected initialization mutated live inertial state\n";
    return preserved ? 0 : 1;
}
