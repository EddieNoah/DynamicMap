#include "G2oTypes.h"

#include <algorithm>
#include <cmath>
#include <iostream>

using namespace ORB_SLAM3;

namespace {

class InspectableInertialEdge : public EdgeInertialGS {
public:
    explicit InspectableInertialEdge(IMU::Preintegrated* integration)
        : EdgeInertialGS(integration) {}

    Eigen::Matrix<double, 9, 1> ScaleJacobian() const {
        return _jacobianOplus[7];
    }
};

ImuCamPose MakePose(const Eigen::Matrix3d& rotation,
                    const Eigen::Vector3d& translation) {
    ImuCamPose pose;
    pose.Rwb = rotation;
    pose.twb = translation;
    pose.Rwb0 = rotation;
    pose.DR.setIdentity();
    pose.bf = 0.0;
    pose.its = 0;
    return pose;
}

}  // namespace

int main() {
    const IMU::Calib calibration(Sophus::SE3f(),
                                 0.01f, 0.1f, 0.001f, 0.01f);
    IMU::Preintegrated integration(IMU::Bias(), calibration);
    for(int i = 0; i < 20; ++i) {
        integration.IntegrateNewMeasurement(
            Eigen::Vector3f(0.2f + 0.01f * i, -0.15f, 9.7f),
            Eigen::Vector3f(0.03f, -0.02f, 0.04f), 0.01f);
    }

    VertexPose firstPose, secondPose;
    firstPose.setEstimate(MakePose(
        Sophus::SO3d::exp(Eigen::Vector3d(0.2, -0.3, 0.1)).matrix(),
        Eigen::Vector3d(-0.3, 0.4, 1.1)));
    secondPose.setEstimate(MakePose(
        Sophus::SO3d::exp(Eigen::Vector3d(0.24, -0.27, 0.16)).matrix(),
        Eigen::Vector3d(0.7, 0.6, 1.3)));
    VertexVelocity firstVelocity, secondVelocity;
    firstVelocity.setEstimate(Eigen::Vector3d(0.6, -0.2, 0.1));
    secondVelocity.setEstimate(Eigen::Vector3d(1.1, 0.3, -0.1));
    VertexGyroBias gyroBias;
    VertexAccBias accelerationBias;
    gyroBias.setEstimate(Eigen::Vector3d(0.003, -0.002, 0.001));
    accelerationBias.setEstimate(Eigen::Vector3d(0.03, -0.02, 0.01));
    VertexGDir gravity(
        Sophus::SO3d::exp(Eigen::Vector3d(-0.1, 0.15, 0.0)).matrix());
    VertexScale scale;

    InspectableInertialEdge edge(&integration);
    edge.setVertex(0, &firstPose);
    edge.setVertex(1, &firstVelocity);
    edge.setVertex(2, &gyroBias);
    edge.setVertex(3, &accelerationBias);
    edge.setVertex(4, &secondPose);
    edge.setVertex(5, &secondVelocity);
    edge.setVertex(6, &gravity);
    edge.setVertex(7, &scale);

    g2o::JacobianWorkspace workspace;
    workspace.updateSize(&edge);
    if(!workspace.allocate()) {
        std::cerr << "Could not allocate Jacobian workspace\n";
        return 1;
    }

    bool passed = true;
    for(double initialScale : {0.2, 1.0, 2.0, 8.0}) {
        scale.setEstimate(initialScale);
        edge.computeError();
        static_cast<g2o::OptimizableGraph::Edge*>(&edge)->linearizeOplus(workspace);
        const Eigen::Matrix<double, 9, 1> analytic = edge.ScaleJacobian();

        // Differentiate the real residual through the vertex's real manifold
        // update, rather than duplicating either residual or Jacobian formula.
        const double epsilon = 1e-6;
        double delta = epsilon;
        scale.oplus(&delta);
        edge.computeError();
        const Eigen::Matrix<double, 9, 1> plus = edge.error();
        scale.setEstimate(initialScale);
        delta = -epsilon;
        scale.oplus(&delta);
        edge.computeError();
        const Eigen::Matrix<double, 9, 1> minus = edge.error();
        scale.setEstimate(initialScale);
        const Eigen::Matrix<double, 9, 1> numerical =
            (plus - minus) / (2.0 * epsilon);

        const double relativeError = (analytic - numerical).norm() /
            std::max(1.0, numerical.norm());
        // Both translational residual groups must be exercised; stationary
        // states or rotation-only measurements would hide the regression.
        const bool nondegenerate = numerical.segment<3>(3).norm() > 0.05 &&
                                  numerical.tail<3>().norm() > 0.05;
        const bool valid = analytic.allFinite() && numerical.allFinite() &&
                           nondegenerate && relativeError < 2e-8;
        std::cout << "scale=" << initialScale
                  << " relative_jacobian_error=" << relativeError
                  << (valid ? " PASS\n" : " FAIL\n");
        passed = passed && valid;
    }
    return passed ? 0 : 1;
}
