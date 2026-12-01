#define MapVioBackend MapVioTrackPriorTestBackend
#include "../src/MapVioBackend.cc"
#undef MapVioBackend
#include "CameraModels/Pinhole.h"
#include <iostream>

using namespace ORB_SLAM3;

namespace {
bool Check(bool value, const char* message) {
    if(!value) std::cerr << "FAIL: " << message << std::endl;
    return value;
}

Eigen::MatrixXd NumericalJacobian(Edge* edge, Vertex* vertex) {
    Eigen::MatrixXd jacobian(edge->dimension(), vertex->dimension());
    constexpr double step = 2e-6;
    for(int axis = 0; axis < vertex->dimension(); ++axis) {
        Eigen::VectorXd delta = Eigen::VectorXd::Zero(vertex->dimension());
        delta[axis] = step;
        vertex->push(); vertex->oplus(delta.data()); edge->computeError();
        const Eigen::VectorXd positive = Eigen::Map<const Eigen::VectorXd>(
            edge->errorData(), edge->dimension());
        vertex->pop();
        delta[axis] = -step;
        vertex->push(); vertex->oplus(delta.data()); edge->computeError();
        const Eigen::VectorXd negative = Eigen::Map<const Eigen::VectorXd>(
            edge->errorData(), edge->dimension());
        vertex->pop();
        jacobian.col(axis) = (positive - negative) / (2.0 * step);
    }
    edge->computeError();
    return jacobian;
}

bool FrozenTrack(bool rank_two, bool fixed_anchor_alias) {
    Pinhole camera({300.f, 300.f, 320.f, 240.f});
    Backend::Config config;
    config.camera = &camera;
    config.calibration = IMU::Calib(Sophus::SE3f(), 0.002f, 0.02f,
                                    0.0001f, 0.001f);
    Graph graph;
    auto* point = new g2o::VertexSBAPointXYZ;
    point->setEstimate(Eigen::Vector3d(0.5, 0.2, 5.0));
    graph.Add({kPoint, 77}, point);
    std::vector<VertexPose*> poses;
    for(uint64_t frame = 0; frame < 3; ++frame) {
        Backend::State state;
        state.odom_from_body = Sophus::SE3d(
            Sophus::SO3d::exp(Eigen::Vector3d(0.0, 0.0, 0.01 * frame)),
            Eigen::Vector3d(rank_two ? 0.0 : 0.1 * frame, 0.0, 0.0));
        auto* pose = new VertexPose;
        pose->setEstimate(BodyEstimate(state, config));
        pose->setFixed(frame == 0);
        graph.Add({fixed_anchor_alias && frame == 0 ? kAnchor : kPose, frame}, pose);
        if(fixed_anchor_alias && frame == 0)
            graph.vertices.emplace(Key{kPose, frame}, pose);
        poses.push_back(pose);
        auto* pixel = new EdgeMono(0);
        pixel->setVertex(0, point); pixel->setVertex(1, pose);
        pixel->setMeasurement(pose->estimate().Project(point->estimate(), 0) +
            Eigen::Vector2d(0.11 * (frame + 1), -0.07 * frame));
        pixel->setInformation(Eigen::Matrix2d::Identity() * (frame + 1));
        Robust(pixel, config.visual_huber_delta);
        graph.Add(pixel, Source("local_pixel", frame, (frame << 32) | 77));
    }

    // Assemble the independent normal equations at one immutable state,
    // including the fixed first pose's pixel but excluding its gauge tangent.
    Eigen::MatrixXd raw_h = Eigen::MatrixXd::Zero(15, 15);
    Eigen::VectorXd raw_g = Eigen::VectorXd::Zero(15);
    for(std::size_t frame = 0; frame < graph.factors.size(); ++frame) {
        Edge* pixel = graph.factors[frame].edge;
        pixel->computeError();
        const Eigen::Vector2d residual = Eigen::Map<const Eigen::Vector2d>(
            pixel->errorData());
        Eigen::MatrixXd j = Eigen::MatrixXd::Zero(2, 15);
        j.leftCols(3) = NumericalJacobian(pixel, point);
        if(frame > 0) j.middleCols(3 + 6 * (frame - 1), 6) =
            NumericalJacobian(pixel, poses[frame]);
        Eigen::Vector3d rho;
        pixel->robustKernel()->robustify(pixel->chi2(), rho);
        const Eigen::Matrix2d weight = Eigen::Map<const Eigen::Matrix2d>(
            pixel->informationData()) * rho[1];
        raw_h.noalias() += j.transpose() * weight * j;
        raw_g.noalias() += j.transpose() * weight * residual;
    }
    const Eigen::Matrix3d hpp = raw_h.topLeftCorner<3,3>();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(hpp);
    Eigen::Vector3d inverse = eigen.eigenvalues();
    const double inverse_threshold = 1e-10 * inverse.maxCoeff();
    for(int axis = 0; axis < 3; ++axis)
        inverse[axis] = inverse[axis] > inverse_threshold
            ? 1.0 / inverse[axis] : 0.0;
    const Eigen::Matrix3d hpp_inverse = eigen.eigenvectors() *
        inverse.asDiagonal() * eigen.eigenvectors().transpose();
    const Eigen::MatrixXd cross = raw_h.bottomLeftCorner(12, 3);
    const Eigen::MatrixXd expected_h = raw_h.bottomRightCorner(12, 12) -
        cross * hpp_inverse * cross.transpose();
    const Eigen::VectorXd expected_g = raw_g.tail(12) -
        cross * hpp_inverse * raw_g.head(3);
    Prior reduced;
    std::string error;
    bool ok = Check(SchurSelectedFactors(graph, {{kPoint, 77}}, graph.factors,
                                         &reduced, &error, true),
                    "frozen visual-only track must Schur eliminate its point");
    if(!ok) { std::cerr << error << std::endl; return false; }
    ok &= Check(reduced.keys.size() == 2 && reduced.sources.size() == 3 &&
                reduced.keys[0].kind == kPose && reduced.keys[0].id == 1 &&
                reduced.keys[1].kind == kPose && reduced.keys[1].id == 2,
                "fixed anchor alias must condition the first view and preserve all pixel sources");
    const double h_error = (reduced.hessian - expected_h).norm() /
        std::max(1.0, expected_h.norm());
    const double g_error = (reduced.gradient - expected_g).norm() /
        std::max(1.0, expected_g.norm());
    ok &= Check(expected_g.norm() > 1e-3 &&
                expected_h.topRightCorner(6,6).norm() > 1.0 &&
                h_error < 2e-7 && g_error < 2e-7,
                "Schur must retain the real nonzero gradient and every pose cross block");

    DensePriorEdge edge(reduced);
    edge.setVertex(0, poses[1]); edge.setVertex(1, poses[2]);
    edge.computeError();
    const Eigen::VectorXd residual = Eigen::Map<const Eigen::VectorXd>(
        edge.errorData(), edge.dimension());
    Eigen::MatrixXd j(edge.dimension(), 12);
    j.leftCols(6) = NumericalJacobian(&edge, poses[1]);
    j.rightCols(6) = NumericalJacobian(&edge, poses[2]);
    const Eigen::MatrixXd represented_h = j.transpose() * j;
    const Eigen::VectorXd represented_g = j.transpose() * residual;
    const double represented_h_error = (represented_h - expected_h).norm() /
        std::max(1.0, expected_h.norm());
    const double represented_g_error = (represented_g - expected_g).norm() /
        std::max(1.0, expected_g.norm());
    ok &= Check(represented_h_error < 2e-7 && represented_g_error < 2e-7,
                "stored square-root track factor must represent frozen reduced H and g");
    std::cout << "frozen-track rank_two=" << rank_two
              << " alias=" << fixed_anchor_alias
              << " H_error=" << represented_h_error
              << " g_error=" << represented_g_error
              << " gradient=" << expected_g.norm() << std::endl;
    return ok;
}
}

namespace {
class InspectableMapPixel : public MapReprojectionEdge {
public:
    Eigen::Matrix<double,2,12> Jacobian() {
        g2o::JacobianWorkspace workspace;
        workspace.updateSize(this); workspace.allocate();
        static_cast<Edge*>(this)->linearizeOplus(workspace);
        Eigen::Matrix<double,2,12> result;
        result.leftCols<6>() = _jacobianOplusXi;
        result.rightCols<6>() = _jacobianOplusXj;
        return result;
    }
};
bool MapPixelJacobian() {
    Pinhole camera({380, 410, 320, 240});
    Backend::Config config;
    config.camera = &camera;
    config.calibration = IMU::Calib(Sophus::SE3f(
        Sophus::SO3f::exp(Eigen::Vector3f(.1f, -.03f, .02f)),
        Eigen::Vector3f(.15f, -.04f, .06f)), .002f, .02f, .0001f, .001f);
    Backend::State state, alignment;
    state.odom_from_body = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(.04, -.06, .2)),
                                       Eigen::Vector3d(.4, -.3, .2));
    alignment.odom_from_body = Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(-.06, .03, -.15)),
                                           Eigen::Vector3d(-.2, .1, .3));
    VertexPose pose, relation;
    pose.setEstimate(BodyEstimate(state, config)); relation.setEstimate(BodyEstimate(alignment, config));
    InspectableMapPixel edge;
    edge.setVertex(0, &pose); edge.setVertex(1, &relation);
    edge.point_map = Eigen::Vector3d(.6, -.2, 4.5);
    edge.setMeasurement(Eigen::Vector2d(350, 240)); edge.computeError();
    Eigen::Matrix<double,2,12> numeric;
    numeric.leftCols<6>() = NumericalJacobian(&edge, &pose);
    numeric.rightCols<6>() = NumericalJacobian(&edge, &relation);
    const double relative_error = (numeric - edge.Jacobian()).norm() / numeric.norm();
    std::cout << "map_pixel_jacobian_relative_error=" << relative_error << '\n';
    return Check(relative_error < 1e-7, "body/map pixel Jacobians disagree with calibrated right-tangent finite differences");
}
}

int main() {
    const bool ok = FrozenTrack(false, true) && FrozenTrack(true, true) && MapPixelJacobian();
    std::cout << (ok ? "map_vio_track_prior_test: PASS" :
                       "map_vio_track_prior_test: FAIL") << std::endl;
    return ok ? 0 : 1;
}
