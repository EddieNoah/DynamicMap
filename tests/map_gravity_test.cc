#include "Map.h"
#include "G2oTypes.h"

#include <cmath>
#include <iostream>
#include <limits>

using namespace ORB_SLAM3;

namespace {

bool Check(bool condition, const char* message) {
    if(!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

ImuCamPose MakePose(const Eigen::Matrix3d& rotation,
                    const Eigen::Vector3d& position) {
    ImuCamPose pose;
    pose.Rwb = rotation;
    pose.twb = position;
    pose.Rwb0 = rotation;
    pose.DR.setIdentity();
    pose.bf = 0.0;
    pose.its = 0;
    return pose;
}

void Attach(EdgeInertial& edge, VertexPose& firstPose,
            VertexVelocity& firstVelocity, VertexGyroBias& gyroBias,
            VertexAccBias& accelerationBias, VertexPose& secondPose,
            VertexVelocity& secondVelocity) {
    edge.setVertex(0, &firstPose);
    edge.setVertex(1, &firstVelocity);
    edge.setVertex(2, &gyroBias);
    edge.setVertex(3, &accelerationBias);
    edge.setVertex(4, &secondPose);
    edge.setVertex(5, &secondVelocity);
}

} // namespace

int main() {
    bool ok = true;
    const Eigen::Vector3f upright(0.0f, 0.0f, -IMU::GRAVITY_VALUE);
    const Eigen::Matrix3f visualRotation = Sophus::SO3f::exp(
        Eigen::Vector3f(0.51f, -0.37f, 0.12f)).matrix();
    const Eigen::Vector3f tilted = visualRotation * upright;

    Map map(0);
    ok &= Check((map.GetGravity() - upright).norm() < 1e-6f,
                "fresh map defaults to physical -Z gravity");
    const auto revision = map.GetCoordinateRevisionEpoch();
    ok &= Check(map.SetGravity(tilted), "map accepts metric tilted gravity");
    ok &= Check(map.GetCoordinateRevisionEpoch() == revision &&
                !map.isImuInitialized(),
                "setting gravity alone does not initialize or transform the world");
    Eigen::Vector3f notFinite = tilted;
    notFinite.x() = std::numeric_limits<float>::quiet_NaN();
    ok &= Check(!map.SetGravity(Eigen::Vector3f::Zero()) &&
                !map.SetGravity(0.2f * tilted) && !map.SetGravity(notFinite) &&
                (map.GetGravity() - tilted).norm() < 2e-6f,
                "invalid gravity is rejected without changing the state");

    // A visual similarity fixes monocular geometry scale. Physical gravity
    // follows the world rotation, never the similarity scale or translation.
    const Eigen::Matrix3f secondRotation = Sophus::SO3f::exp(
        Eigen::Vector3f(-0.23f, 0.46f, 0.31f)).matrix();
    const Eigen::Vector3f translation(2.1f, -1.2f, 0.7f);
    {
        std::unique_lock<std::mutex> lock(map.mMutexMapUpdate);
        map.ApplyScaledRotation(Sophus::SE3f(secondRotation, translation),
                                8.0f, true);
    }
    ok &= Check((map.GetGravity() - secondRotation * tilted).norm() < 3e-6f &&
                std::abs(map.GetGravity().norm() - IMU::GRAVITY_VALUE) < 2e-6f,
                "similarity rotates gravity and preserves m/s^2 magnitude");
    {
        std::unique_lock<std::mutex> lock(map.mMutexMapUpdate);
        map.ApplyScaledRotation(Sophus::SE3f(secondRotation.transpose(),
                                    -secondRotation.transpose()*translation/8.0f),
                                0.125f, true);
    }
    ok &= Check((map.GetGravity() - tilted).norm() < 3e-6f,
                "inverse similarity restores map gravity");

    map.SetImuInitialized();
    map.SetIniertialBA1();
    map.SetIniertialBA2();
    map.ResetInertialInitialization();
    ok &= Check(!map.isImuInitialized() && !map.GetIniertialBA1() &&
                !map.GetIniertialBA2() &&
                (map.GetGravity() - tilted).norm() < 3e-6f,
                "reset removes inertial readiness while retaining visual-world gravity");

    const IMU::Calib calibration(Sophus::SE3f(),
                                 0.01f, 0.1f, 0.001f, 0.01f);
    IMU::Preintegrated integration(IMU::Bias(), calibration);
    for(int i = 0; i < 30; ++i)
        integration.IntegrateNewMeasurement(
            Eigen::Vector3f(0.3f, -0.2f + 0.01f*i, 9.6f),
            Eigen::Vector3f(0.02f, -0.03f, 0.04f), 0.01f);

    VertexPose firstPose, secondPose;
    firstPose.setEstimate(MakePose(
        Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.3, 0.1)).matrix(),
        Eigen::Vector3d(-0.5, 0.4, 1.2)));
    secondPose.setEstimate(MakePose(
        Sophus::SO3d::exp(Eigen::Vector3d(0.25, -0.27, 0.16)).matrix(),
        Eigen::Vector3d(0.7, 0.6, 1.3)));
    VertexVelocity firstVelocity, secondVelocity;
    firstVelocity.setEstimate(Eigen::Vector3d(0.6, -0.2, 0.1));
    secondVelocity.setEstimate(Eigen::Vector3d(0.9, 0.3, -0.1));
    VertexGyroBias gyroBias;
    VertexAccBias accelerationBias;
    gyroBias.setEstimate(Eigen::Vector3d(0.003, -0.002, 0.001));
    accelerationBias.setEstimate(Eigen::Vector3d(0.03, -0.02, 0.01));

    EdgeInertial inertial(&integration, tilted.cast<double>());
    Attach(inertial, firstPose, firstVelocity, gyroBias, accelerationBias,
           secondPose, secondVelocity);
    inertial.computeError();
    const auto originalResidual = inertial.error().eval();
    const double originalCost = inertial.chi2();

    // Test the actual residual under a rigid change of world. The IMU samples
    // remain in the same body coordinates; only world states and gravity move.
    const Eigen::Matrix3d worldRotation = secondRotation.cast<double>();
    const Eigen::Vector3d worldTranslation = translation.cast<double>();
    for(VertexPose* vertex : {&firstPose, &secondPose}) {
        const ImuCamPose pose = vertex->estimate();
        vertex->setEstimate(MakePose(worldRotation * pose.Rwb,
                                      worldRotation * pose.twb + worldTranslation));
    }
    firstVelocity.setEstimate(worldRotation * firstVelocity.estimate());
    secondVelocity.setEstimate(worldRotation * secondVelocity.estimate());
    EdgeInertial rotatedInertial(&integration,
                                 worldRotation * tilted.cast<double>());
    Attach(rotatedInertial, firstPose, firstVelocity, gyroBias, accelerationBias,
           secondPose, secondVelocity);
    rotatedInertial.computeError();
    // visualRotation/secondRotation are float SO(3) values, as used by live
    // maps; small orthonormality error should not change the residual/cost.
    ok &= Check((rotatedInertial.error() - originalResidual).norm() < 2e-6 &&
                std::abs(rotatedInertial.chi2() - originalCost) /
                    std::max(1.0, originalCost) < 2e-6,
                "ordinary inertial edge is invariant to a tilted world change");
    EdgeInertial wrongGravity(&integration);
    Attach(wrongGravity, firstPose, firstVelocity, gyroBias, accelerationBias,
           secondPose, secondVelocity);
    wrongGravity.computeError();
    ok &= Check((wrongGravity.error() - rotatedInertial.error()).norm() > 0.5,
                "test distinguishes map gravity from the hard-coded -Z model");

    // Five updates used to zero DR's XZ/YZ entries and silently flatten a
    // tilted world. Exercise several normalization cycles via the real vertex.
    const Eigen::Vector3d yawAxis = -tilted.cast<double>().normalized();
    const Eigen::Matrix3d initialRotation =
        Sophus::SO3d::exp(Eigen::Vector3d(-0.21, 0.35, 0.09)).matrix();
    VertexPose4DoF fourDof;
    fourDof.setEstimate(MakePose(initialRotation, Eigen::Vector3d::Zero()));
    fourDof.SetGravity(tilted.cast<double>());
    const double update[4] = {0.04, 0.01, -0.02, 0.03};
    for(int i = 0; i < 13; ++i)
        fourDof.oplus(update);
    const Eigen::Matrix3d worldCorrection =
        fourDof.estimate().Rwb * initialRotation.transpose();
    ok &= Check((worldCorrection - Sophus::SO3d::exp(0.52 * yawAxis).matrix()).norm()
                    < 1e-10 &&
                (worldCorrection*tilted.cast<double>() - tilted.cast<double>()).norm()
                    < 1e-10 &&
                (fourDof.estimate().twb - Eigen::Vector3d(0.13,-0.26,0.39)).norm()
                    < 1e-10,
                "4DoF uses map gravity yaw through repeated normalization");

    map.clear();
    ok &= Check((map.GetGravity() - upright).norm() < 1e-6f,
                "clearing the map restores default gravity");
    std::cout << (ok ? "map_gravity_test PASS\n" : "map_gravity_test FAIL\n");
    return ok ? 0 : 1;
}
