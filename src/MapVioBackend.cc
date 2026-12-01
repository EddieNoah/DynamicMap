#include "MapVioBackend.h"
#include "MapReprojectionUtils.h"
#include "G2oTypes.h"
#include "GeometricCamera.h"
#include "third_party/g2o/g2o/core/base_binary_edge.h"
#include "third_party/g2o/g2o/core/base_multi_edge.h"
#include "third_party/g2o/g2o/core/block_solver.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_with_hessian.h"
#include "third_party/g2o/g2o/core/robust_kernel_impl.h"
#include "third_party/g2o/g2o/solvers/linear_solver_eigen.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cctype>
#include <chrono>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace ORB_SLAM3 {
namespace {
using Backend = MapVioBackend;
using Vertex = g2o::OptimizableGraph::Vertex;
using Edge = g2o::OptimizableGraph::Edge;
struct Key {
    int kind = 0; uint64_t id = 0;
    bool operator<(const Key& b) const { return kind != b.kind ? kind < b.kind : id < b.id; }
};
constexpr int kPose = 0, kVelocity = 1, kGyro = 2, kAcc = 3, kPoint = 4, kAnchor = 5, kAlignment = 6;
bool IsPoseKey(int kind) { return kind == kPose || kind == kAnchor || kind == kAlignment; }
bool DebugEnabled() {
    const char* raw = std::getenv("ROOM_MAPPING_ONLINE_MAP_VIO_DEBUG");
    if(!raw) return false;
    std::string value(raw);
    for(char& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value == "1" || value == "true" || value == "on" || value == "yes";
}
Sophus::SO3d FitRotation(const Eigen::Matrix3d& rotation,
                        const char* context) {
    if (!rotation.allFinite())
        throw std::runtime_error(std::string(context) +
                                 " rotation is not finite");
    const Sophus::SO3d fitted = Sophus::SO3d::fitToSO3(rotation);
    const double correction = (fitted.matrix() - rotation).norm();
    if (!std::isfinite(correction) || correction > 1e-3)
        throw std::runtime_error(std::string(context) +
                                 " rotation is too far from SO(3)");
    return fitted;
}
struct Reference {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Sophus::SE3d pose;
    Eigen::Vector3d vector = Eigen::Vector3d::Zero();
};
using References = std::vector<Reference, Eigen::aligned_allocator<Reference>>;
struct Prior {
    std::vector<Key> keys;
    References references;
    Eigen::MatrixXd hessian;
    Eigen::VectorXd gradient;
    // Sources are actual raw factors, not exported pose differences. The prior
    // and its source factors are never active at the same time.
    std::set<std::string> sources;
};
Reference ReadReference(const Key& key, Vertex* vertex) {
    Reference out;
    if(IsPoseKey(key.kind)) {
        const auto& value = static_cast<VertexPose*>(vertex)->estimate();
        out.pose = Sophus::SE3d(FitRotation(value.Rwb, "prior reference"),
                                value.twb);
    } else if(key.kind == kVelocity) out.vector = static_cast<VertexVelocity*>(vertex)->estimate();
    else if(key.kind == kGyro) out.vector = static_cast<VertexGyroBias*>(vertex)->estimate();
    else if(key.kind == kAcc) out.vector = static_cast<VertexAccBias*>(vertex)->estimate();
    else out.vector = static_cast<g2o::VertexSBAPointXYZ*>(vertex)->estimate();
    return out;
}
int KeyDimension(const Key& key) { return IsPoseKey(key.kind) ? 6 : 3; }
Eigen::VectorXd Difference(const Key& key, const Reference& reference, Vertex* vertex) {
    const Reference current = ReadReference(key, vertex);
    if(IsPoseKey(key.kind)) {
        Eigen::Matrix<double, 6, 1> delta;
        delta.head<3>() = LogSO3(reference.pose.rotationMatrix().transpose() * current.pose.rotationMatrix());
        delta.tail<3>() = reference.pose.rotationMatrix().transpose() *
            (current.pose.translation() - reference.pose.translation());
        return delta;
    }
    return current.vector - reference.vector;
}

// Square-root dense Schur prior with the original gradient and every retained
// cross block. It is deliberately not robustified a second time. Retraction
// of an absorbed map measurement requires rebuilding from the raw archive.
class DensePriorEdge : public g2o::BaseMultiEdge<-1, Eigen::VectorXd> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    explicit DensePriorEdge(const Prior& prior) : keys(prior.keys), references(prior.references) {
        _dimension = prior.hessian.rows();
        _error = Eigen::VectorXd::Zero(_dimension);
        setInformation(Eigen::MatrixXd::Identity(_dimension, _dimension));
        resize(keys.size());
        jacobian_storage.resize(keys.size());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(prior.hessian);
        if(eigen.info() != Eigen::Success)
            throw std::runtime_error("failed to factor dense Schur prior");
        const Eigen::VectorXd values = eigen.eigenvalues().cwiseMax(0.0);
        square_root = values.cwiseSqrt().asDiagonal() * eigen.eigenvectors().transpose();
        offset = eigen.eigenvectors().transpose() * prior.gradient;
        for(int i = 0; i < offset.size(); ++i)
            offset[i] = values[i] > 1e-12 ? offset[i] / std::sqrt(values[i]) : 0.0;
    }
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    void computeError() override {
        Eigen::VectorXd delta(_dimension);
        int cursor = 0;
        for(std::size_t i = 0; i < keys.size(); ++i) {
            const int dim = KeyDimension(keys[i]);
            delta.segment(cursor, dim) = Difference(keys[i], references[i],
                static_cast<Vertex*>(_vertices[i]));
            cursor += dim;
        }
        _error = square_root * delta + offset;
    }
    // BaseMultiEdge's workspace overload constructs a Jacobian map with its
    // compile-time dimension. For a dynamic (-1) edge that dimension is -1,
    // so the stock implementation cannot safely map the workspace. Keep our
    // own correctly sized buffers and bind the inherited maps explicitly.
    void linearizeOplus(g2o::JacobianWorkspace&) override { Linearize(); }
    void linearizeOplus() override { Linearize(); }
private:
    void Linearize() {
        for(std::size_t i = 0; i < _vertices.size(); ++i) {
            auto* vertex = static_cast<Vertex*>(_vertices[i]);
            const int vertex_dimension = vertex->dimension();
            auto& storage = jacobian_storage[i];
            storage.resize(_dimension, vertex_dimension);
            storage.setZero();
            // _jacobianOplus entries are Eigen::Map objects; reconstruct each
            // one after resizing its backing matrix so it always refers to
            // live contiguous storage owned by this edge.
            new (&_jacobianOplus[i]) JacobianType(storage.data(), _dimension,
                                                  vertex_dimension);
            if(vertex->fixed()) continue;
            int offset = 0;
            for(std::size_t before = 0; before < i; ++before)
                offset += KeyDimension(keys[before]);
            Eigen::MatrixXd differenceJacobian =
                Eigen::MatrixXd::Identity(vertex_dimension, vertex_dimension);
            if(IsPoseKey(keys[i].kind)) {
                const auto& pose = static_cast<VertexPose*>(vertex)->estimate();
                const Eigen::Vector3d rotationError = LogSO3(
                    references[i].pose.rotationMatrix().transpose() * pose.Rwb);
                differenceJacobian.topLeftCorner<3,3>() =
                    InverseRightJacobianSO3(rotationError);
                differenceJacobian.bottomRightCorner<3,3>() =
                    references[i].pose.rotationMatrix().transpose() * pose.Rwb;
            }
            // This is the same exact tangent as EdgePriorPoseImu. Analytic
            // blocks avoid subtracting large sqrt(H) residuals to recover a
            // weak velocity/bias derivative, and keep window propagation cheap.
            _jacobianOplus[i] = square_root.middleCols(offset, vertex_dimension) *
                differenceJacobian;
        }
    }
    std::vector<Key> keys;
    References references;
    Eigen::MatrixXd square_root;
    Eigen::VectorXd offset;
    std::vector<Eigen::MatrixXd, Eigen::aligned_allocator<Eigen::MatrixXd>>
        jacobian_storage;
};

Sophus::SE3d BodyPose(const VertexPose* vertex) {
    const auto& estimate = vertex->estimate();
    return Sophus::SE3d(FitRotation(estimate.Rwb, "pose factor"),
                        estimate.twb);
}

Eigen::Matrix<double, 6, 1> PoseResidual(const Sophus::SE3d& measured,
                                        const Sophus::SE3d& predicted) {
    // Sophus::SE3::log() returns [translation, rotation]. Map-pose covariance
    // and RelativeInformation use [rotation, translation], so reorder the
    // residual to keep each uncertainty attached to its matching component.
    const Eigen::Matrix<double, 6, 1> tangent =
        (measured.inverse() * predicted).log();
    Eigen::Matrix<double, 6, 1> residual;
    residual.head<3>() = tangent.tail<3>();
    residual.tail<3>() = tangent.head<3>();
    return residual;
}

Eigen::Matrix<double, 6, 6> AdjointRotationTranslation(
    const Sophus::SE3d& transform) {
    Eigen::Matrix<double, 6, 6> adjoint =
        Eigen::Matrix<double, 6, 6>::Zero();
    const Eigen::Matrix3d rotation = transform.rotationMatrix();
    adjoint.topLeftCorner<3, 3>() = rotation;
    adjoint.bottomRightCorner<3, 3>() = rotation;
    adjoint.bottomLeftCorner<3, 3>() =
        Sophus::SO3d::hat(transform.translation()) * rotation;
    return adjoint;
}

class PoseBetweenEdge : public g2o::BaseBinaryEdge<6, Sophus::SE3d,
                                                    VertexPose, VertexPose> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Sophus::SE3d body_from_camera;
    bool camera_frame = false;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    // The inherited g2o finite-difference step is 1e-9.  VertexPose applies
    // updates through ImuCamPose::Update (including rotation fitting and
    // camera-cache refresh), where that step is too small to produce stable
    // differences in the SE(3) logarithm.  Use the same well-scaled
    // perturbation used by the Schur-factor linearizer below.
    void linearizeOplus() override {
        const Eigen::Matrix<double, 6, 1> errorBefore = _error;
        constexpr double epsilon = 1e-6;
        const auto linearize = [&](int vertexIndex, auto& jacobian) {
            auto* vertex = static_cast<VertexPose*>(_vertices[vertexIndex]);
            if (vertex->fixed()) {
                jacobian.setZero();
                return;
            }
            for (int axis = 0; axis < 6; ++axis) {
                Eigen::Matrix<double, 6, 1> update =
                    Eigen::Matrix<double, 6, 1>::Zero();
                update[axis] = epsilon;
                vertex->push();
                vertex->oplus(update.data());
                computeError();
                const Eigen::Matrix<double, 6, 1> positive = _error;
                vertex->pop();

                update[axis] = -epsilon;
                vertex->push();
                vertex->oplus(update.data());
                computeError();
                const Eigen::Matrix<double, 6, 1> negative = _error;
                vertex->pop();

                jacobian.col(axis) = (positive - negative) / (2.0 * epsilon);
            }
        };
        linearize(0, _jacobianOplusXi);
        linearize(1, _jacobianOplusXj);
        _error = errorBefore;
    }
    void computeError() override {
        Sophus::SE3d first = BodyPose(static_cast<const VertexPose*>(_vertices[0]));
        Sophus::SE3d second = BodyPose(static_cast<const VertexPose*>(_vertices[1]));
        if(camera_frame) {
            first = first * body_from_camera;
            second = second * body_from_camera;
        }
        const Sophus::SE3d predicted = first.inverse() * second;
        if(!predicted.matrix().allFinite() ||
           !_measurement.matrix().allFinite()) {
            _error.setConstant(1e4);
            return;
        }
        _error = PoseResidual(_measurement, predicted);
    }
};

// Fixed map XYZ, current body pose, and one shared map-to-odometry relation.
// Both vertices use ImuCamPose's right body tangent [rotation, translation].
class MapReprojectionEdge : public g2o::BaseBinaryEdge<2, Eigen::Vector2d,
                                                       VertexPose, VertexPose> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point_map = Eigen::Vector3d::Zero();
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    Eigen::Vector3d CameraPoint() const {
        const auto& pose = static_cast<const VertexPose*>(_vertices[0])->estimate();
        const auto& alignment = static_cast<const VertexPose*>(_vertices[1])->estimate();
        return pose.Rcw[0] * (alignment.Rwb * point_map + alignment.twb) + pose.tcw[0];
    }
    bool isDepthPositive() const {
        const Eigen::Vector3d point = CameraPoint();
        return point.allFinite() && point.z() > 1e-6;
    }
    void computeError() override {
        const Eigen::Vector3d point = CameraPoint();
        const auto& pose = static_cast<const VertexPose*>(_vertices[0])->estimate();
        if(!point.allFinite() || std::abs(point.z()) < 1e-6) {
            _error.setConstant(1e4); return;
        }
        _error = _measurement - pose.pCamera[0]->project(point);
    }
    void linearizeOplus() override {
        const auto& pose = static_cast<const VertexPose*>(_vertices[0])->estimate();
        const auto& alignment = static_cast<const VertexPose*>(_vertices[1])->estimate();
        const Eigen::Vector3d point = CameraPoint();
        const Eigen::Vector3d body_point = pose.Rbc[0] * point + pose.tbc[0];
        const Eigen::Matrix<double,2,3> projection = pose.pCamera[0]->projectJac(point);
        _jacobianOplusXi.leftCols<3>() = -projection * pose.Rcb[0] * Sophus::SO3d::hat(body_point);
        _jacobianOplusXi.rightCols<3>() = projection * pose.Rcb[0];
        const Eigen::Matrix<double,2,3> mapped = projection * pose.Rcw[0] * alignment.Rwb;
        _jacobianOplusXj.leftCols<3>() = mapped * Sophus::SO3d::hat(point_map);
        _jacobianOplusXj.rightCols<3>() = -mapped;
    }
};

template<class VectorVertex>
class VectorPriorEdge : public g2o::BaseUnaryEdge<3, Eigen::Vector3d,
                                                  VectorVertex> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    void computeError() override {
        const auto* vertex =
            static_cast<const VectorVertex*>(this->_vertices[0]);
        this->_error = vertex->estimate() - this->_measurement;
    }
    void linearizeOplus() override {
        this->_jacobianOplusXi.setIdentity();
    }
};

struct RawFactor {
    Edge* edge = nullptr;
    std::set<std::string> sources;
};
struct MapRelativeFactor { PoseBetweenEdge* edge = nullptr; uint64_t first = 0, second = 0; };
struct LocalFactor { EdgeMono* edge = nullptr; std::size_t frame = 0, observation = 0; };
struct MapPixelFactor { MapReprojectionEdge* edge = nullptr; std::size_t frame = 0, observation = 0; };
// This bundled g2o Eigen solver does not implement solvePattern(). Reuse its
// existing sparse LDLT factorization for the requested covariance columns;
// the live Tracker requests only 15, irrespective of the window size.
template<typename MatrixType>
class LinearSolverEigenWithMarginals : public g2o::LinearSolverEigen<MatrixType> {
public:
    bool solve(const g2o::SparseBlockMatrix<MatrixType>& matrix,
               double* x, double* b) override {
        if(this->_init) this->_sparseMatrix.resize(matrix.rows(), matrix.cols());
        this->fillSparseMatrix(matrix, !this->_init);
        scaling.resize(matrix.rows());
        for(int index = 0; index < matrix.rows(); ++index) {
            const double diagonal = this->_sparseMatrix.coeff(index, index);
            if(!std::isfinite(diagonal) || diagonal <= 0.0) return false;
            scaling[index] = 1.0 / std::sqrt(diagonal);
        }
        for(int column = 0; column < this->_sparseMatrix.outerSize(); ++column)
            for(typename g2o::LinearSolverEigen<MatrixType>::SparseMatrix::
                    InnerIterator entry(this->_sparseMatrix, column); entry; ++entry)
                entry.valueRef() *= scaling[entry.row()] * scaling[entry.col()];
        if(this->_init) this->computeSymbolicDecomposition(matrix);
        this->_init = false;
        this->_cholesky.factorize(this->_sparseMatrix);
        if(this->_cholesky.info() != Eigen::Success) return false;
        const Eigen::VectorXd scaledRight = scaling.asDiagonal() *
            Eigen::Map<const Eigen::VectorXd>(b, matrix.rows());
        const Eigen::VectorXd solution = this->_cholesky.solve(scaledRight);
        Eigen::Map<Eigen::VectorXd>(x, matrix.rows()) =
            scaling.asDiagonal() * solution;
        return this->_cholesky.info() == Eigen::Success && solution.allFinite();
    }
    bool solvePattern(g2o::SparseBlockMatrix<Eigen::MatrixXd>& covariance,
        const std::vector<std::pair<int,int>>& pattern,
        const g2o::SparseBlockMatrix<MatrixType>& matrix) override {
        if(this->_cholesky.info() != Eigen::Success || matrix.rows() == 0)
            return false;
        const auto& rowIndices = matrix.rowBlockIndices();
        const auto& colIndices = matrix.colBlockIndices();
        covariance = g2o::SparseBlockMatrix<Eigen::MatrixXd>(rowIndices.data(),
            colIndices.data(), rowIndices.size(), colIndices.size(), true);
        std::map<int,int> columnOffsets;
        int dimension = 0;
        for(const auto& block : pattern) {
            if(block.first < 0 || block.second < 0 ||
               block.first >= static_cast<int>(rowIndices.size()) ||
               block.second >= static_cast<int>(colIndices.size())) return false;
            if(columnOffsets.emplace(block.second, dimension).second)
                dimension += matrix.colsOfBlock(block.second);
        }
        Eigen::MatrixXd unit = Eigen::MatrixXd::Zero(matrix.rows(), dimension);
        for(const auto& column : columnOffsets) {
            const int size = matrix.colsOfBlock(column.first);
            unit.block(matrix.colBaseOfBlock(column.first), column.second,
                       size, size).setIdentity();
        }
        // Undo the same diagonal equilibration on both covariance sides.
        const Eigen::MatrixXd scaledInverse = this->_cholesky.solve(
            scaling.asDiagonal() * unit);
        const Eigen::MatrixXd inverseColumns = scaling.asDiagonal() * scaledInverse;
        if(this->_cholesky.info() != Eigen::Success || !inverseColumns.allFinite())
            return false;
        for(const auto& block : pattern) {
            Eigen::MatrixXd* destination = covariance.block(block.first,
                                                            block.second, true);
            *destination = inverseColumns.block(matrix.rowBaseOfBlock(block.first),
                columnOffsets.at(block.second), matrix.rowsOfBlock(block.first),
                matrix.colsOfBlock(block.second));
        }
        return true;
    }
private:
    Eigen::VectorXd scaling;
};
struct Graph {
    // Preintegrations must outlive optimizer-owned inertial edges.
    std::map<std::string, std::unique_ptr<IMU::Preintegrated>> integrations;
    g2o::SparseOptimizer optimizer;
    std::map<Key, Vertex*> vertices;
    std::map<Vertex*, Key> keys;
    std::vector<RawFactor> factors;
    std::set<std::string> active_sources;
    std::vector<MapRelativeFactor> map_relative;
    std::vector<LocalFactor> locals;
    std::vector<MapPixelFactor> map_pixels;
    DensePriorEdge* prior_edge = nullptr;
    std::map<uint64_t, DensePriorEdge*> track_prior_edges;
    std::map<Key, Vertex*> cached_vertices;
    std::map<std::string, Edge*> cached_edges;
    std::set<Vertex*> wanted_vertices;
    std::set<Edge*> wanted_edges;
    std::set<std::string> wanted_integrations;
    int next_vertex_id = 0;
    std::size_t reused_vertices = 0, reused_edges = 0;
    Graph() {
        auto* linear = new LinearSolverEigenWithMarginals<g2o::BlockSolverX::PoseMatrixType>();
        auto* blockSolver = new g2o::BlockSolverX(linear);
        blockSolver->setSchur(false);
        auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(blockSolver);
        algorithm->setUserLambdaInit(1e-3);
        optimizer.setAlgorithm(algorithm);
        optimizer.setVerbose(false);
    }
    void Add(const Key& key, Vertex* vertex) {
        vertex->setId(next_vertex_id++);
        vertices.emplace(key, vertex); keys.emplace(vertex, key);
        optimizer.addVertex(vertex);
    }
    void BeginUpdate() {
        vertices.clear(); keys.clear(); factors.clear(); active_sources.clear();
        map_relative.clear(); locals.clear(); map_pixels.clear(); prior_edge = nullptr;
        track_prior_edges.clear(); wanted_vertices.clear(); wanted_edges.clear();
        wanted_integrations.clear(); reused_vertices = reused_edges = 0;
    }
    template<class T> T* GetVertex(const Key& key) {
        Key identity = key;
        if(identity.kind == kAnchor) identity.kind = kPose;
        auto found = cached_vertices.find(identity);
        T* vertex;
        if(found == cached_vertices.end()) {
            vertex = new T;
            cached_vertices.emplace(identity, vertex);
            Add(key, vertex);
        } else {
            vertex = dynamic_cast<T*>(found->second);
            if(!vertex) throw std::runtime_error("cached VIO vertex type changed");
            vertices.emplace(key, vertex); keys.emplace(vertex, key);
            ++reused_vertices;
        }
        vertex->setFixed(false);
        wanted_vertices.insert(vertex);
        return vertex;
    }
    template<class T, class Factory> T* GetEdge(const std::string& identity, Factory create) {
        auto found = cached_edges.find(identity);
        T* edge;
        if(found == cached_edges.end()) {
            edge = create(); cached_edges.emplace(identity, edge);
        } else {
            edge = dynamic_cast<T*>(found->second);
            if(!edge) throw std::runtime_error("cached VIO edge type changed");
            ++reused_edges;
        }
        edge->setLevel(0); wanted_edges.insert(edge);
        return edge;
    }
    template<class T> T* GetEdge(const std::string& identity) {
        return GetEdge<T>(identity, [] { return new T; });
    }
    void Add(Edge* edge, const std::string& source) {
        Add(edge, std::set<std::string>{source});
    }
    void Add(Edge* edge, const std::set<std::string>& sources) {
        for(const auto& source : sources)
            if(!active_sources.insert(source).second)
                throw std::runtime_error("raw measurement source counted twice: " + source);
        if(!optimizer.edges().count(edge)) optimizer.addEdge(edge);
        factors.push_back({edge, sources});
    }
    void EndUpdate() {
        // Remove retired edges before vertices so each g2o edge is freed
        // exactly once and cached pointers never name deleted vertices.
        for(auto it = cached_edges.begin(); it != cached_edges.end();) {
            if(!wanted_edges.count(it->second)) {
                optimizer.removeEdge(it->second); it = cached_edges.erase(it);
            } else ++it;
        }
        for(auto it = cached_vertices.begin(); it != cached_vertices.end();) {
            if(!wanted_vertices.count(it->second)) {
                optimizer.removeVertex(it->second); it = cached_vertices.erase(it);
            } else ++it;
        }
        for(auto it = integrations.begin(); it != integrations.end();) {
            if(!wanted_integrations.count(it->first)) it = integrations.erase(it);
            else ++it;
        }
    }
};

bool MapPixelsFeasible(const Graph& graph, double threshold) {
    for(const auto& factor : graph.map_pixels) {
        if(factor.edge->level() != 0) continue;
        factor.edge->computeError();
        if(!factor.edge->isDepthPositive() || !std::isfinite(factor.edge->chi2()) ||
           factor.edge->chi2() > threshold) return false;
    }
    return true;
}

// A free 3-D point needs measured depth as well as a bearing. Two pixels
// alone do not guarantee that: rejecting one of them, or observing both
// from the same camera center, leaves an unobservable depth direction.
// LM damping can conceal this nullspace; an undamped state marginal cannot.
// Omit those local bearing factors rather than inventing a point-depth prior.
bool FilterUnobservableLocalPoints(Graph& graph, const Prior& prior,
                                  std::set<uint64_t>* omitted,
                                  std::set<uint64_t>* retire_prior_points,
                                  std::string* error) {
    std::set<uint64_t> prior_points;
    std::map<uint64_t, Eigen::Matrix3d> information;
    for(const auto& vertex : graph.vertices)
        if(vertex.first.kind == kPoint)
            information.emplace(vertex.first.id, Eigen::Matrix3d::Zero());
    int prior_offset = 0;
    for(const auto& key : prior.keys) {
        if(key.kind == kPoint) {
            prior_points.insert(key.id);
            // Point coordinates use an additive tangent. Preserve the
            // measured depth/bearing information, even if this old point
            // prior alone is rank two; current views may supply its depth.
            information.at(key.id) += prior.hessian.block<3,3>(
                prior_offset, prior_offset);
        }
        prior_offset += KeyDimension(key);
    }
    for(const auto& factor : graph.locals) {
        if(factor.edge->level() != 0) continue;
        const Key& key = graph.keys.at(
            static_cast<Vertex*>(factor.edge->vertex(0)));
        auto found = information.find(key.id);
        if(found == information.end()) continue;
        factor.edge->computeError();
        if(!std::isfinite(factor.edge->chi2())) {
            if(error) *error = "nonfinite local visual objective";
            return false;
        }
        if(!factor.edge->isDepthPositive()) continue;
        const auto* point_vertex = static_cast<const g2o::VertexSBAPointXYZ*>(
            factor.edge->vertex(0));
        const auto& pose = static_cast<const VertexPose*>(
            factor.edge->vertex(1))->estimate();
        const int camera_index = factor.edge->cam_idx;
        const Eigen::Vector3d camera_point = pose.Rcw[camera_index] *
            point_vertex->estimate() + pose.tcw[camera_index];
        // Match EdgeMono's exact point Jacobian without binding its g2o
        // workspace maps before the optimizer has allocated that workspace.
        const Eigen::Matrix<double,2,3> jacobian =
            -pose.pCamera[camera_index]->projectJac(camera_point) *
                pose.Rcw[camera_index];
        Eigen::Matrix3d point_information =
            jacobian.transpose() * factor.edge->information() * jacobian;
        if(factor.edge->robustKernel()) {
            Eigen::Vector3d rho;
            factor.edge->robustKernel()->robustify(factor.edge->chi2(), rho);
            point_information *= rho[1];
        }
        if(!point_information.allFinite()) {
            if(error) *error = "nonfinite local landmark information";
            return false;
        }
        found->second += point_information;
    }
    for(const auto& point : information) {
        const Eigen::Matrix3d symmetric =
            0.5 * (point.second + point.second.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(symmetric);
        if(eigen.info() != Eigen::Success ||
           !eigen.eigenvalues().allFinite() ||
           eigen.eigenvalues().maxCoeff() <= 0.0 ||
           eigen.eigenvalues().minCoeff() <=
               1e-10 * eigen.eigenvalues().maxCoeff()) {
            if(prior_points.count(point.first))
                retire_prior_points->insert(point.first);
            else omitted->insert(point.first);
        }
    }
    for(const auto& factor : graph.locals) {
        const Key& key = graph.keys.at(
            static_cast<Vertex*>(factor.edge->vertex(0)));
        if(omitted->count(key.id)) factor.edge->setLevel(1);
    }
    return true;
}
std::string Source(const char* type, uint64_t frame, uint64_t measurement) {
    return std::string(type) + ":" + std::to_string(frame) + ":" + std::to_string(measurement);
}
ImuCamPose BodyEstimate(const Backend::State& state, const Backend::Config& config) {
    ImuCamPose value;
    const Sophus::SE3d camera_from_odom = (state.odom_from_body * config.calibration.mTbc.cast<double>()).inverse();
    value.Rwb = state.odom_from_body.rotationMatrix(); value.twb = state.odom_from_body.translation();
    value.Rcw = {camera_from_odom.rotationMatrix()}; value.tcw = {camera_from_odom.translation()};
    value.Rcb = {config.calibration.mTcb.rotationMatrix().cast<double>()};
    value.tcb = {config.calibration.mTcb.translation().cast<double>()};
    value.Rbc = {config.calibration.mTbc.rotationMatrix().cast<double>()};
    value.tbc = {config.calibration.mTbc.translation().cast<double>()};
    value.pCamera = {config.camera}; value.bf = 0.0; value.its = 0;
    value.Rwb0 = value.Rwb; value.DR.setIdentity();
    return value;
}
void RestoreReference(const Key& key, const Reference& reference,
                      Vertex* vertex, const Backend::Config& config) {
    if(IsPoseKey(key.kind)) {
        Backend::State state;
        state.odom_from_body = reference.pose;
        static_cast<VertexPose*>(vertex)->setEstimate(BodyEstimate(state, config));
    } else if(key.kind == kVelocity)
        static_cast<VertexVelocity*>(vertex)->setEstimate(reference.vector);
    else if(key.kind == kGyro)
        static_cast<VertexGyroBias*>(vertex)->setEstimate(reference.vector);
    else if(key.kind == kAcc)
        static_cast<VertexAccBias*>(vertex)->setEstimate(reference.vector);
    else static_cast<g2o::VertexSBAPointXYZ*>(vertex)->setEstimate(reference.vector);
}
bool BiasFinite(const IMU::Bias& bias) {
    return std::isfinite(bias.bax) && std::isfinite(bias.bay) && std::isfinite(bias.baz) &&
        std::isfinite(bias.bwx) && std::isfinite(bias.bwy) && std::isfinite(bias.bwz);
}
bool StateFinite(const Backend::State& state) {
    return state.odom_from_body.matrix().allFinite() && state.velocity_odom.allFinite() && BiasFinite(state.bias);
}
bool PositiveCovariance(const Eigen::MatrixXd& covariance) {
    if(!covariance.allFinite()) return false;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen((covariance + covariance.transpose()) * 0.5);
    // A single IMU sample has a rank-deficient 9-D covariance. Float
    // roundoff can leave tiny positive eigenvalues, so positivity alone lets
    // that singular factor through and C.inverse() fabricates huge weights.
    return eigen.info() == Eigen::Success && eigen.eigenvalues().allFinite() &&
        eigen.eigenvalues().maxCoeff() > 0.0 &&
        eigen.eigenvalues().minCoeff() >
            eigen.eigenvalues().maxCoeff() * 1e-10;
}
void Robust(Edge* edge, double delta) {
    if(edge->robustKernel()) return;
    auto* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(delta); edge->setRobustKernel(kernel);
}

bool SchurSelectedFactors(Graph& graph, const std::set<Key>& remove,
                          const std::vector<RawFactor>& selected,
                          Prior* output, std::string* error,
                          bool verify_nullspace) {
    std::set<Key> involved;
    for(const auto& factor : selected) {
        for(auto* raw_vertex : factor.edge->vertices()) {
            auto* vertex = static_cast<Vertex*>(raw_vertex);
            // A fixed gauge is a conditioned value, not a variable to Schur
            // out. Including its Jacobian here would silently release the
            // odometry origin on the very first window slide.
            if(!vertex->fixed()) involved.insert(graph.keys.at(vertex));
        }
    }
    std::vector<Key> order;
    for(const auto& key : involved) if(remove.count(key)) order.push_back(key);
    const std::size_t removed_keys = order.size();
    for(const auto& key : involved) if(!remove.count(key)) order.push_back(key);
    std::map<Key, int> offsets;
    int dimensions = 0, eliminated = 0;
    for(std::size_t i = 0; i < order.size(); ++i) {
        offsets[order[i]] = dimensions; dimensions += KeyDimension(order[i]);
        if(i + 1 == removed_keys) eliminated = dimensions;
    }
    if(eliminated == 0 || eliminated >= dimensions) {
        if(error) *error = "Schur retirement has no retained state";
        return false;
    }
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(dimensions, dimensions);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimensions);
    constexpr double epsilon = 1e-6;
    for(const auto& factor : selected) {
        Edge* edge = factor.edge;
        edge->computeError();
        const int residual_size = edge->dimension();
        if(residual_size <= 0 || residual_size > 10000) {
            if(error) *error = "invalid retired factor dimension";
            return false;
        }
        const Eigen::VectorXd residual = Eigen::Map<const Eigen::VectorXd>(edge->errorData(), residual_size);
        Eigen::MatrixXd information = Eigen::Map<const Eigen::MatrixXd>(edge->informationData(), residual_size, residual_size);
        if(edge->robustKernel()) {
            Eigen::Vector3d rho; edge->robustKernel()->robustify(edge->chi2(), rho);
            information *= rho[1];
        }
        if(!residual.allFinite() || !information.allFinite()) return false;
        std::vector<std::pair<int, Eigen::MatrixXd>> jacobians;
        for(auto* raw_vertex : edge->vertices()) {
            Vertex* vertex = static_cast<Vertex*>(raw_vertex);
            if(vertex->fixed()) continue;
            const Key key = graph.keys.at(vertex);
            Eigen::MatrixXd jacobian(residual_size, vertex->dimension());
            for(int axis = 0; axis < vertex->dimension(); ++axis) {
                Eigen::VectorXd update = Eigen::VectorXd::Zero(vertex->dimension()); update[axis] = epsilon;
                vertex->push(); vertex->oplus(update.data()); edge->computeError();
                Eigen::VectorXd positive = Eigen::Map<const Eigen::VectorXd>(edge->errorData(), residual_size);
                vertex->pop(); update[axis] = -epsilon;
                vertex->push(); vertex->oplus(update.data()); edge->computeError();
                Eigen::VectorXd negative = Eigen::Map<const Eigen::VectorXd>(edge->errorData(), residual_size);
                vertex->pop(); jacobian.col(axis) = (positive - negative) / (2.0 * epsilon);
            }
            jacobians.emplace_back(offsets.at(key), std::move(jacobian));
        }
        edge->computeError();
        for(const auto& left : jacobians) {
            gradient.segment(left.first, left.second.cols()).noalias() += left.second.transpose() * information * residual;
            for(const auto& right : jacobians)
                hessian.block(left.first, right.first, left.second.cols(), right.second.cols()).noalias() +=
                    left.second.transpose() * information * right.second;
        }
    }
    hessian = ((hessian + hessian.transpose()) * 0.5).eval();
    const Eigen::MatrixXd hh = hessian.topLeftCorner(eliminated, eliminated);
    Eigen::VectorXd eliminatedScale(eliminated);
    for(int index = 0; index < eliminated; ++index)
        eliminatedScale[index] = hh(index,index) > 0.0
            ? 1.0 / std::sqrt(hh(index,index)) : 1.0;
    // Pose, velocity and bias blocks have very different physical units and
    // IMU weights. Rank decisions in an unscaled Hessian can discard a weak
    // but measured direction merely because another block is very strong.
    const Eigen::MatrixXd equilibrated = eliminatedScale.asDiagonal() * hh *
        eliminatedScale.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(equilibrated);
    if(eigen.info() != Eigen::Success) return false;
    const double threshold = std::max(1e-12, eigen.eigenvalues().maxCoeff() * 1e-10);
    Eigen::VectorXd inverse = eigen.eigenvalues();
    for(int i = 0; i < inverse.size(); ++i) inverse[i] = inverse[i] > threshold ? 1.0 / inverse[i] : 0.0;
    const Eigen::MatrixXd pseudoinverse = eliminatedScale.asDiagonal() *
        eigen.eigenvectors() * inverse.asDiagonal() * eigen.eigenvectors().transpose() *
        eliminatedScale.asDiagonal();
    const int retained = dimensions - eliminated;
    const Eigen::MatrixXd cross = hessian.bottomLeftCorner(retained, eliminated);
    if(verify_nullspace) {
        Eigen::VectorXd retainedNormalization(retained);
        for(int index = 0; index < retained; ++index) {
            const double diagonal = hessian(eliminated + index,
                                            eliminated + index);
            retainedNormalization[index] = diagonal > 0.0
                ? 1.0 / std::sqrt(diagonal) : 1.0;
        }
        const Eigen::MatrixXd normalizedCross =
            retainedNormalization.asDiagonal() * cross *
                eliminatedScale.asDiagonal();
        const Eigen::VectorXd normalizedGradient =
            eliminatedScale.asDiagonal() * gradient.head(eliminated);
        for(int index = 0; index < eliminated; ++index) {
            if(eigen.eigenvalues()[index] > threshold) continue;
            const auto direction = eigen.eigenvectors().col(index);
            // A genuine unmeasured depth has neither a retained-state
            // cross term nor a gradient. Discarding a coupled direction
            // would change the original measurement objective.
            if((normalizedCross * direction).norm() >
                   1e-7 * std::max(1.0, normalizedCross.norm()) ||
               std::abs(direction.dot(normalizedGradient)) >
                   1e-7 * std::max(1.0, normalizedGradient.norm())) {
                if(error) *error = "retired landmark nullspace has measured cross information";
                return false;
            }
        }
    }
    output->hessian = hessian.bottomRightCorner(retained, retained) - cross * pseudoinverse * cross.transpose();
    output->gradient = gradient.tail(retained) - cross * pseudoinverse * gradient.head(eliminated);
    output->hessian = ((output->hessian + output->hessian.transpose()) * 0.5).eval();
    if(!output->hessian.allFinite() || !output->gradient.allFinite()) return false;
    Eigen::VectorXd retainedScale(retained);
    for(int index = 0; index < retained; ++index)
        retainedScale[index] = output->hessian(index,index) > 0.0
            ? 1.0 / std::sqrt(output->hessian(index,index)) : 1.0;
    const Eigen::VectorXd unscale = retainedScale.cwiseInverse();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> retained_eigen(
        retainedScale.asDiagonal() * output->hessian * retainedScale.asDiagonal());
    if(retained_eigen.info() != Eigen::Success) return false;
    const Eigen::VectorXd nonnegative = retained_eigen.eigenvalues().cwiseMax(0.0);
    output->hessian = unscale.asDiagonal() * retained_eigen.eigenvectors() *
        nonnegative.asDiagonal() * retained_eigen.eigenvectors().transpose() *
        unscale.asDiagonal();
    Eigen::VectorXd projected = retained_eigen.eigenvectors().transpose() *
        retainedScale.asDiagonal() * output->gradient;
    for(int i = 0; i < projected.size(); ++i) if(nonnegative[i] < 1e-12) projected[i] = 0.0;
    output->gradient = unscale.asDiagonal() * retained_eigen.eigenvectors() * projected;
    for(std::size_t i = removed_keys; i < order.size(); ++i) {
        output->keys.push_back(order[i]);
        output->references.push_back(ReadReference(order[i], graph.vertices.at(order[i])));
    }
    for(const auto& factor : selected)
        output->sources.insert(factor.sources.begin(), factor.sources.end());
    return true;
}

// Retained raw rows and independent track priors stay outside the boundary
// prior. Their original source IDs enter it only when their edge is consumed.
bool Marginalize(Graph& graph, const std::set<Key>& remove, const Prior& previous,
                 Prior* output, std::string* error,
                 bool verify_nullspace = false,
                 const std::set<Edge*>& retired_pixels = {},
                 std::set<uint64_t>* absorbed_track_priors = nullptr) {
    std::vector<RawFactor> selected;
    for(const auto& factor : graph.factors) {
        if(factor.edge->level() != 0) continue;
        bool retire = factor.edge == graph.prior_edge ||
                      retired_pixels.count(factor.edge) != 0;
        for(auto* vertex : factor.edge->vertices()) {
            const Key& key = graph.keys.at(static_cast<Vertex*>(vertex));
            retire = retire || remove.count(key);
        }
        if(!retire) continue;
        selected.push_back(factor);
        if(absorbed_track_priors)
            for(const auto& track : graph.track_prior_edges)
                if(factor.edge == track.second)
                    absorbed_track_priors->insert(track.first);
    }
    if(!SchurSelectedFactors(graph, remove, selected, output, error,
                             verify_nullspace)) return false;
    if(output->sources.size() < previous.sources.size() ||
       !std::includes(output->sources.begin(), output->sources.end(),
                      previous.sources.begin(), previous.sources.end())) {
        if(error) *error = "Schur retirement lost boundary measurement sources";
        return false;
    }
    return true;
}

// Extract only the current 15-D covariance blocks from the sparse graph.
// Inverting a full 360-frame dense Hessian would defeat the online window.
// One undamped linear solve also preserves the remaining finite-iteration
// gradient: delta = -H^-1 g, hence g_current = -H_current * delta_current.
bool CurrentStatePrior(Graph& graph, uint64_t frame_id,
                       Backend::Result* result, std::string* error) {
    const auto reject = [&](const char* reason) {
        if(error) *error = std::string("current 15-D VIO marginal: ") + reason;
        return false;
    };
    if(!result) return false;
    auto* algorithm = dynamic_cast<g2o::OptimizationAlgorithmWithHessian*>(
        graph.optimizer.solver());
    if(!algorithm || !algorithm->solver()) return reject("missing sparse solver");
    g2o::Solver* solver = algorithm->solver();
    const Key state_keys[] = {{kPose, frame_id}, {kVelocity, frame_id},
                              {kGyro, frame_id}, {kAcc, frame_id}};
    Vertex* vertices[4];
    const int offsets[] = {0, 6, 9, 12};
    for(int index = 0; index < 4; ++index) {
        auto found = graph.vertices.find(state_keys[index]);
        if(found == graph.vertices.end() || found->second->fixed())
            return reject("current state is fixed or absent");
        vertices[index] = found->second;
    }
    // A final outlier/rank pass may have removed active point vertices after
    // LM finished. initializeOptimization updates only g2o's index mapping;
    // rebuild the sparse blocks, vertex offsets and symbolic solver cache
    // from that exact active graph before extracting the undamped marginal.
    if(!algorithm->init(false) || !solver->buildStructure())
        return reject("current sparse structure rebuild failed");
    // This bundled BlockSolver::buildSystem() returns 0 after successfully
    // constructing H/b; ORB-SLAM's native optimizers ignore that legacy
    // return value. The actual undamped sparse solve supplies the status.
    solver->buildSystem();
    if(!solver->solve()) {
        if(const char* path = std::getenv("ROOM_MAPPING_MAP_VIO_FAILED_HESSIAN")) {
            solver->saveHessian(path);
            for(auto* vertex : graph.optimizer.indexMapping()) {
                const Key key = graph.keys.at(vertex);
                std::cerr << "[MapVio] Hessian state kind=" << key.kind
                          << " id=" << key.id << " offset="
                          << vertex->colInHessian() << " dim="
                          << vertex->dimension() << std::endl;
            }
        }
        return reject("undamped linear solve failed");
    }
    std::vector<std::pair<int, int>> blocks;
    for(int row = 0; row < 4; ++row)
        for(int col = row; col < 4; ++col)
            blocks.emplace_back(vertices[row]->hessianIndex(),
                                vertices[col]->hessianIndex());
    g2o::SparseBlockMatrix<Eigen::MatrixXd> covariance_blocks;
    if(!graph.optimizer.computeMarginals(covariance_blocks, blocks))
        return reject("sparse covariance extraction failed");
    Eigen::Matrix<double,15,15> covariance =
        Eigen::Matrix<double,15,15>::Zero();
    Eigen::Matrix<double,15,1> increment;
    for(int row = 0; row < 4; ++row) {
        const int row_dim = vertices[row]->dimension();
        increment.segment(offsets[row], row_dim) =
            Eigen::Map<const Eigen::VectorXd>(
                solver->x() + vertices[row]->colInHessian(), row_dim);
        for(int col = row; col < 4; ++col) {
            const int col_dim = vertices[col]->dimension();
            const Eigen::MatrixXd* block = covariance_blocks.block(
                vertices[row]->hessianIndex(), vertices[col]->hessianIndex());
            if(!block || block->rows() != row_dim || block->cols() != col_dim)
                return reject("current covariance block is absent");
            covariance.block(offsets[row], offsets[col], row_dim, col_dim) = *block;
            if(row != col)
                covariance.block(offsets[col], offsets[row], col_dim, row_dim) =
                    block->transpose();
        }
    }
    covariance = (0.5 * (covariance + covariance.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,15,15>> eigen(covariance);
    if(eigen.info() != Eigen::Success || !increment.allFinite() ||
       !eigen.eigenvalues().allFinite() ||
       eigen.eigenvalues().minCoeff() <= 0.0)
        return reject("current covariance is not positive definite");
    result->state_prior_information = eigen.eigenvectors() *
        eigen.eigenvalues().cwiseInverse().asDiagonal() *
        eigen.eigenvectors().transpose();
    result->state_prior_gradient =
        -result->state_prior_information * increment;
    result->state_prior_valid = result->state_prior_information.allFinite() &&
        result->state_prior_gradient.allFinite();
    return result->state_prior_valid;
}
} // namespace

struct MapVioBackend::Impl {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    struct FrameRecord { FrameInput input; State state; };
    struct AnchorRecord {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t frame_id = kInvalidId;
        State state;
        Sophus::SE3d camera_from_map;
        Eigen::Matrix<double, 6, 6> covariance =
            Eigen::Matrix<double, 6, 6>::Identity();
        bool high_quality = false;
        std::string source_id;
        bool gauge_fixed = false;
        bool has_relative_measurement = false;
        uint64_t previous_anchor_frame_id = kInvalidId;
        Sophus::SE3d previous_camera_from_current_camera;
        Eigen::Matrix<double, 6, 6> relative_information =
            Eigen::Matrix<double, 6, 6>::Identity();
    };
    struct ArchivedState {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        State state;
        std::shared_ptr<const ArchivedState> previous;
        ArchivedState(const State& value,
                      std::shared_ptr<const ArchivedState> older)
            : state(value), previous(std::move(older)) {}
    };
    struct CachedPixel {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        uint64_t frame_id = kInvalidId;
        LocalObservation observation;
    };
    struct TrackPrior {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Prior prior;
        uint64_t revision = 0;
        Eigen::Vector3d point_odom = Eigen::Vector3d::Zero();
        std::vector<CachedPixel, Eigen::aligned_allocator<CachedPixel>> pixels;
    };
    using Frames = std::vector<FrameRecord, Eigen::aligned_allocator<FrameRecord>>;
    using Anchors = std::vector<AnchorRecord, Eigen::aligned_allocator<AnchorRecord>>;
    using Points = std::map<uint64_t, Eigen::Vector3d, std::less<uint64_t>,
        Eigen::aligned_allocator<std::pair<const uint64_t, Eigen::Vector3d>>>;
    Config config;
    Frames frames;
    Anchors anchors;
    // Marginalized states are immutable. Sharing this persistent prefix across
    // transactional candidates avoids copying an ever-growing history per
    // input frame; the active suffix remains in `frames` and can still change.
    std::shared_ptr<const ArchivedState> archived_tail;
    std::size_t archived_count = 0;
    Points points;
    bool map_alignment_valid = false;
    Sophus::SE3d odom_from_map;
    std::string map_source_id;
    Prior prior;
    std::map<uint64_t, std::shared_ptr<const TrackPrior>> track_priors;
    std::size_t marginalized_frames = 0;
    std::size_t rejected_map_anchors = 0;
    uint64_t segment_id = 0;
    Result result;
    std::unique_ptr<Graph> live_graph;
    uint64_t prior_revision = 0, next_track_revision = 0;
    std::size_t frames_since_solve = 0;
    explicit Impl(const Config& value, uint64_t segment = 0)
        : config(value), segment_id(segment) {}
    Impl(const Impl& other)
        : config(other.config), frames(other.frames), anchors(other.anchors),
          archived_tail(other.archived_tail), archived_count(other.archived_count),
          points(other.points), map_alignment_valid(other.map_alignment_valid),
          odom_from_map(other.odom_from_map), map_source_id(other.map_source_id), prior(other.prior),
          track_priors(other.track_priors),
          marginalized_frames(other.marginalized_frames),
          rejected_map_anchors(other.rejected_map_anchors),
          segment_id(other.segment_id), prior_revision(other.prior_revision),
          next_track_revision(other.next_track_revision),
          frames_since_solve(other.frames_since_solve) {}

    void ArchiveState(const State& state) {
        archived_tail = std::shared_ptr<const ArchivedState>(
            new ArchivedState(state, archived_tail));
        ++archived_count;
    }

    void ClearHistoryResult(Result* output) const {
        output->history_segment_id = segment_id;
        output->history_states.clear();
        output->history_camera_from_odom.clear();
    }

    void FillHistoryResult(Result* output) const {
        if(!output) return;
        output->history_segment_id = segment_id;
        output->history_states.clear();
        output->history_states.reserve(archived_count + frames.size());
        std::vector<const ArchivedState*> reverseArchive;
        reverseArchive.reserve(archived_count);
        for(auto node = archived_tail; node; node = node->previous)
            reverseArchive.push_back(node.get());
        for(auto it = reverseArchive.rbegin(); it != reverseArchive.rend(); ++it)
            output->history_states.push_back((*it)->state);
        for(const auto& frame : frames)
            output->history_states.push_back(frame.state);
        output->history_camera_from_odom.clear();
        const Sophus::SE3d body_from_camera = config.calibration.mTbc.cast<double>();
        output->history_camera_from_odom.reserve(output->history_states.size());
        for(const State& state : output->history_states) {
            output->history_camera_from_odom.push_back(
                (state.odom_from_body * body_from_camera).inverse());
        }
    }

    bool AnchorCovariance(const MapAnchor& anchor,
                          Eigen::Matrix<double, 6, 6>* covariance) const {
        if (!covariance || !anchor.camera_from_map.matrix().allFinite() ||
            !anchor.covariance.allFinite()) return false;
        *covariance = (anchor.covariance + anchor.covariance.transpose()) * 0.5;
        if (!PositiveCovariance(*covariance)) return false;
        return anchor.inliers >= config.minimum_anchor_inliers &&
            std::isfinite(anchor.reprojection_rmse_px) &&
            anchor.reprojection_rmse_px >= 0.0 &&
            anchor.reprojection_rmse_px <= config.maximum_anchor_rmse_px;
    }

    Eigen::Matrix<double, 6, 6> RelativeInformation(
        const AnchorRecord& previous, const AnchorRecord& current) const {
        Eigen::Matrix<double, 6, 6> covariance =
            AdjointRotationTranslation(current.camera_from_map) *
            (previous.covariance + current.covariance) *
            AdjointRotationTranslation(current.camera_from_map).transpose();
        covariance = (covariance + covariance.transpose()) * 0.5;
        for (int axis = 0; axis < 3; ++axis) {
            covariance(axis, axis) +=
                config.map_rotation_sigma_floor_rad *
                config.map_rotation_sigma_floor_rad;
            covariance(axis + 3, axis + 3) +=
                config.map_translation_sigma_floor_m *
                config.map_translation_sigma_floor_m;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(
            covariance);
        if (solver.info() != Eigen::Success ||
            solver.eigenvalues().minCoeff() <= 0.0 ||
            !solver.eigenvalues().allFinite())
            return Eigen::Matrix<double, 6, 6>::Identity();
        return solver.eigenvectors() *
            solver.eigenvalues().cwiseInverse().asDiagonal() *
            solver.eigenvectors().transpose();
    }

    bool Validate(const FrameInput& input, std::string* error) const {
        const auto reject = [&](const char* reason) { if(error) *error = reason; return false; };
        if(!config.camera || !config.calibration.mbIsSet || !config.calibration.mTbc.matrix().allFinite() ||
           !config.calibration.mTcb.matrix().allFinite() || !config.gravity_odom.allFinite() ||
           std::abs(config.gravity_odom.norm() - IMU::GRAVITY_VALUE) > 0.5 ||
           config.window_size < 2 || config.maximum_active_anchors < 2 ||
           config.maximum_landmarks == 0 || config.iterations < 1 ||
           config.iterations_without_anchor < 0 ||
           config.solve_interval < 1 || config.solve_interval > 8 ||
           (config.control_startup_steps &&
            (!std::isfinite(config.startup_maximum_translation_step_m) ||
             config.startup_maximum_translation_step_m <= 0.0 ||
             !std::isfinite(config.startup_maximum_rotation_step_rad) ||
             config.startup_maximum_rotation_step_rad <= 0.0 ||
             config.startup_minimum_multiview_landmarks == 0 ||
             config.startup_minimum_mature_frames == 0)) ||
           config.minimum_anchor_inliers < 4 ||
           config.minimum_anchor_frame_gap == 0 ||
           !std::isfinite(config.minimum_anchor_translation_m) ||
           config.minimum_anchor_translation_m < 0.0 ||
           !std::isfinite(config.minimum_anchor_rotation_rad) ||
           config.minimum_anchor_rotation_rad < 0.0 ||
           !std::isfinite(config.maximum_anchor_translation_innovation_m) ||
           config.maximum_anchor_translation_innovation_m <= 0.0 ||
           !std::isfinite(config.maximum_anchor_rotation_innovation_rad) ||
           config.maximum_anchor_rotation_innovation_rad <= 0.0 ||
           !std::isfinite(config.maximum_anchor_rmse_px) ||
           config.maximum_anchor_rmse_px <= 0.0 ||
           !std::isfinite(config.map_rotation_sigma_floor_rad) ||
           config.map_rotation_sigma_floor_rad <= 0.0 ||
           !std::isfinite(config.map_translation_sigma_floor_m) ||
           config.map_translation_sigma_floor_m <= 0.0 ||
           !std::isfinite(config.map_relative_huber_delta) ||
           config.map_relative_huber_delta <= 0.0 ||
           !std::isfinite(config.visual_huber_delta) ||
           config.visual_huber_delta <= 0.0 || !std::isfinite(config.visual_outlier_chi2) ||
           config.visual_outlier_chi2 <= 0.0 ||
           !std::isfinite(config.initial_velocity_sigma_mps) ||
           config.initial_velocity_sigma_mps <= 0.0 ||
           !std::isfinite(config.initial_gyro_bias_sigma) ||
           config.initial_gyro_bias_sigma <= 0.0 ||
           !std::isfinite(config.initial_acc_bias_sigma) ||
           config.initial_acc_bias_sigma <= 0.0)
            return reject("invalid metric camera/IMU backend configuration");
        if(!input.metric_ready || input.initial_state.frame_id == kInvalidId ||
           !std::isfinite(input.initial_state.timestamp) || !StateFinite(input.initial_state))
            return reject("input is not a finite metric body state");
        if(!frames.empty()) {
            const double dt = input.initial_state.timestamp - frames.back().state.timestamp;
            if(input.initial_state.frame_id <= frames.back().state.frame_id || dt <= 0.0 ||
               dt > config.maximum_imu_interval_s || !input.imu_from_previous)
                return reject("missing continuous raw IMU frame interval");
            const auto& integration = *input.imu_from_previous;
            if(!std::isfinite(integration.dT) || std::abs(integration.dT - dt) > std::max(1e-5, dt * 1e-4) ||
               !integration.dR.allFinite() || !integration.dV.allFinite() || !integration.dP.allFinite() ||
               !integration.JRg.allFinite() || !integration.JVg.allFinite() || !integration.JPg.allFinite() ||
               !integration.JVa.allFinite() || !integration.JPa.allFinite() ||
               !PositiveCovariance(integration.C.topLeftCorner<9, 9>().cast<double>()) ||
               !PositiveCovariance(integration.C.block<3, 3>(9, 9).cast<double>()) ||
               !PositiveCovariance(integration.C.block<3, 3>(12, 12).cast<double>()))
                return reject("IMU covariance or exact timestamp interval is invalid");
        } else if(input.imu_from_previous) return reject("first backend frame cannot have a preceding IMU factor");
        for(const auto& observation : input.local_observations)
            if(observation.measurement_id == kInvalidId || observation.landmark_id == kInvalidId ||
               !observation.pixel.allFinite() || !observation.initial_point_odom.allFinite() ||
               !std::isfinite(observation.inverse_variance) || observation.inverse_variance <= 0.0)
                return reject("invalid local visual measurement identity/geometry");
        if(input.has_map_anchor && config.map_reprojections)
            for(const auto& observation : input.map_anchor.observations)
                if(!observation.IsFinite() || observation.camera_index != 0 ||
                   observation.query_feature_index < 0 || observation.feature_index < 0)
                    return reject("invalid trusted map pixel identity/geometry");
        return true;
    }

    void RecycleStaleSingleViewSeeds(const FrameInput& input) {
        std::set<uint64_t> incoming;
        std::size_t new_points = 0;
        for(const auto& observation : input.local_observations)
            if(incoming.insert(observation.landmark_id).second &&
               !points.count(observation.landmark_id)) ++new_points;
        if(new_points == 0 || points.size() + new_points <= config.maximum_landmarks)
            return;
        std::set<uint64_t> prior_points;
        for(const auto& key : prior.keys)
            if(key.kind == kPoint) prior_points.insert(key.id);
        struct SeedViews { std::size_t count = 0, last_index = 0; };
        std::map<uint64_t, SeedViews> views;
        for(std::size_t index = 0; index < frames.size(); ++index) {
            std::set<uint64_t> seen;
            for(const auto& observation : frames[index].input.local_observations)
                if(seen.insert(observation.landmark_id).second) {
                    auto& entry = views[observation.landmark_id];
                    ++entry.count;
                    entry.last_index = index;
                }
        }
        std::set<uint64_t> recycled;
        for(const auto& point : points) {
            const auto found = views.find(point.first);
            if(incoming.count(point.first) || prior_points.count(point.first) ||
               found == views.end() || found->second.count != 1 ||
               frames.size() < found->second.last_index + 2) continue;
            recycled.insert(point.first);
        }
        if(recycled.empty()) return;
        std::size_t removed_pixels = 0;
        for(auto& frame : frames) {
            auto& observations = frame.input.local_observations;
            const std::size_t before = observations.size();
            observations.erase(std::remove_if(observations.begin(), observations.end(),
                [&](const LocalObservation& observation) {
                    return recycled.count(observation.landmark_id) != 0;
                }), observations.end());
            removed_pixels += before - observations.size();
        }
        // A free 3-D point seen by only one independent frame contributes no
        // state information after elimination. Retire only this unused seed;
        // multi-view rotation constraints and Schur point keys stay intact.
        for(const uint64_t id : recycled) points.erase(id);
        result.recycled_single_view_landmarks = recycled.size();
        if(DebugEnabled())
            std::cerr << "[MapVio] stale single-view seeds recycled: frame="
                      << input.initial_state.frame_id
                      << " landmarks=" << recycled.size()
                      << " raw_pixels=" << removed_pixels
                      << " point_pool=" << points.size() << std::endl;
    }

    bool RetireStaleMultiviewTracks(const FrameInput& input,
                                   std::string* error) {
        std::set<uint64_t> incoming;
        std::size_t new_points = 0;
        for(const auto& observation : input.local_observations)
            if(incoming.insert(observation.landmark_id).second &&
               !points.count(observation.landmark_id)) ++new_points;
        if(new_points == 0 || points.size() + new_points <= config.maximum_landmarks)
            return true;
        std::set<uint64_t> prior_points;
        for(const auto& key : prior.keys)
            if(key.kind == kPoint) prior_points.insert(key.id);
        struct Views { std::size_t count = 0, last = 0; };
        std::map<uint64_t, Views> views;
        for(std::size_t index = 0; index < frames.size(); ++index) {
            std::set<uint64_t> seen;
            for(const auto& observation : frames[index].input.local_observations)
                if(seen.insert(observation.landmark_id).second) {
                    auto& support = views[observation.landmark_id];
                    ++support.count;
                    support.last = index;
                }
        }
        std::vector<uint64_t> candidates;
        for(const auto& point : points) {
            const auto found = views.find(point.first);
            if(incoming.count(point.first) || prior_points.count(point.first) ||
               found == views.end() || found->second.count < 2 ||
               found->second.count > 16 ||
               frames.size() < found->second.last + 2) continue;
            candidates.push_back(point.first);
        }
        std::sort(candidates.begin(), candidates.end(), [&](uint64_t a, uint64_t b) {
            const Views& left = views.at(a);
            const Views& right = views.at(b);
            if(left.last != right.last) return left.last < right.last;
            if(left.count != right.count) return left.count < right.count;
            return a < b;
        });
        if(candidates.empty()) return true;
        Graph graph;
        Build(graph);
        for(const uint64_t id : candidates) {
            if(points.size() + new_points <= config.maximum_landmarks) break;
            auto cached = std::make_shared<TrackPrior>();
            cached->revision = ++next_track_revision;
            cached->point_odom = points.at(id);
            std::vector<RawFactor> selected;
            std::size_t excluded = 0;
            for(const auto& frame : frames)
                for(const auto& observation : frame.input.local_observations)
                    if(observation.landmark_id == id)
                        cached->pixels.push_back({frame.state.frame_id, observation});
            for(const auto& factor : graph.factors) {
                auto* pixel = dynamic_cast<EdgeMono*>(factor.edge);
                if(!pixel || graph.keys.at(static_cast<Vertex*>(
                       pixel->vertex(0))).id != id) continue;
                factor.edge->computeError();
                // Rank omission is not a pixel outlier. Even a rank-two
                // bearing track has measured pose information after Schur.
                if(!pixel->isDepthPositive() || !std::isfinite(pixel->chi2()) ||
                   pixel->chi2() > config.visual_outlier_chi2) {
                    ++excluded;
                    continue;
                }
                selected.push_back(factor);
            }
            if(selected.size() < 2) continue;
            std::string reason;
            if(!SchurSelectedFactors(graph, {{kPoint, id}}, selected,
                                     &cached->prior, &reason, true)) {
                // Retirement is optional admission work. Its failed audit
                // leaves the complete raw track active and its slot occupied.
                ++result.skipped_retirement_multiview_landmarks;
                if(DebugEnabled())
                    std::cerr << "[MapVio] closed track retirement deferred: landmark="
                              << id << " reason=" << reason << std::endl;
                continue;
            }
            if(cached->prior.keys.size() > 16) continue;
            for(auto& frame : frames) {
                auto& observations = frame.input.local_observations;
                observations.erase(std::remove_if(observations.begin(),
                    observations.end(), [&](const LocalObservation& observation) {
                        return observation.landmark_id == id;
                    }), observations.end());
            }
            track_priors.emplace(id, std::move(cached));
            points.erase(id);
            ++result.retired_multiview_landmarks;
            result.retired_multiview_pixels += selected.size();
            result.excluded_retired_multiview_pixels += excluded;
        }
        return true;
    }

    bool ReopenTrack(uint64_t id) {
        const auto found = track_priors.find(id);
        if(found == track_priors.end()) return true;
        // A consumed factor is absent from this cache and can never replay
        // its old rows. A retained anchor may temporarily outlive a raw frame;
        // defer reopening until its factor is consumed by the boundary prior.
        for(const auto& pixel : found->second->pixels)
            if(std::none_of(frames.begin(), frames.end(),
                [&](const FrameRecord& frame) {
                    return frame.state.frame_id == pixel.frame_id;
                })) return false;
        for(const auto& pixel : found->second->pixels) {
            const auto frame = std::find_if(frames.begin(), frames.end(),
                [&](const FrameRecord& value) {
                    return value.state.frame_id == pixel.frame_id;
                });
            frame->input.local_observations.push_back(pixel.observation);
        }
        points.emplace(id, found->second->point_odom);
        track_priors.erase(found);
        ++result.reopened_multiview_landmarks;
        return true;
    }

    bool Append(const FrameInput& input, std::string* error) {
        RecycleStaleSingleViewSeeds(input);
        if(!RetireStaleMultiviewTracks(input, error)) return false;
        FrameRecord record; record.input = input; record.state = input.initial_state;
        if(!frames.empty()) {
            record.input.imu_from_previous.reset(new IMU::Preintegrated(input.imu_from_previous.get()));
            const State& previous = frames.back().state;
            auto& integration = *record.input.imu_from_previous;
            integration.SetNewBias(previous.bias); integration.Reintegrate();
            const double dt = integration.dT;
            const Eigen::Matrix3d rotation = previous.odom_from_body.rotationMatrix();
            const Eigen::Matrix3d integrated_rotation = rotation *
                integration.GetDeltaRotation(previous.bias).cast<double>();
            record.state.odom_from_body = Sophus::SE3d(
                FitRotation(integrated_rotation, "IMU-propagated"),
                previous.odom_from_body.translation() + previous.velocity_odom * dt +
                0.5 * config.gravity_odom * dt * dt + rotation * integration.GetDeltaPosition(previous.bias).cast<double>());
            record.state.velocity_odom = previous.velocity_odom + config.gravity_odom * dt +
                rotation * integration.GetDeltaVelocity(previous.bias).cast<double>();
            record.state.bias = previous.bias;
        }
        const bool direct_map = config.map_reprojections && input.has_map_anchor &&
            !input.map_anchor.observations.empty();
        record.input.has_map_anchor = false;
        record.input.map_anchor.observations.clear();
        std::map<uint64_t, Eigen::Vector2d> measurements;
        Eigen::Matrix<double,6,6> direct_covariance;
        if(direct_map && AnchorCovariance(input.map_anchor, &direct_covariance) &&
           input.map_anchor.observations.size() >= 6) {
            if(map_alignment_valid && map_source_id != input.map_anchor.source_id) {
                if(error) *error = "trusted map source changed within a VI segment";
                return false;
            }
            std::map<int, const GlobalMapObservation*> map_identities;
            std::set<int> map_points;
            for(const auto& observation : input.map_anchor.observations) {
                const auto found = map_identities.find(observation.query_feature_index);
                if(found != map_identities.end()) {
                    if((found->second->pixel - observation.pixel).norm() > 1e-3f ||
                       (found->second->world_point - observation.world_point).norm() > 1e-4f ||
                       found->second->feature_index != observation.feature_index) {
                        if(error) *error = "one trusted map pixel identity names different measurements";
                        return false;
                    }
                    ++result.duplicate_observations; continue;
                }
                map_identities.emplace(observation.query_feature_index, &observation);
                if(!map_points.insert(observation.feature_index).second) {
                    ++result.duplicate_observations; continue;
                }
                const uint64_t measurement = (record.state.frame_id << 32) |
                    static_cast<uint32_t>(observation.query_feature_index);
                measurements.emplace(measurement, observation.pixel.cast<double>());
                record.input.map_anchor.observations.push_back(observation);
            }
            if(record.input.map_anchor.observations.size() >= 6) {
                if(!map_alignment_valid) {
                    // PnP supplies only the initial coordinate relation. Its
                    // covariance and derived pose are absent from the graph.
                    odom_from_map = record.state.odom_from_body *
                        config.calibration.mTbc.cast<double>() * input.map_anchor.camera_from_map;
                    map_alignment_valid = true;
                    map_source_id = input.map_anchor.source_id;
                }
                record.input.has_map_anchor = true;
                result.map_anchor_accepted = true;
            } else {
                record.input.map_anchor.observations.clear(); measurements.clear();
                ++rejected_map_anchors;
            }
        } else if(direct_map) ++rejected_map_anchors;
        LocalObservations locals;
        std::size_t budget_rejected_pixels = 0;
        for(const auto& observation : input.local_observations) {
            auto found = measurements.find(observation.measurement_id);
            if(found != measurements.end()) {
                if((found->second - observation.pixel).norm() > 1e-3) {
                    if(error) *error = "one local visual measurement identity names different pixels"; return false;
                }
                ++result.duplicate_observations; continue;
            }
            measurements.emplace(observation.measurement_id, observation.pixel);
            // Reopening uses a real point slot, released by admission-pressure
            // retirement above. If none was safely available, keep the closed
            // factor active and explicitly account for the rejected new row.
            if(track_priors.count(observation.landmark_id)) {
                if(points.size() >= config.maximum_landmarks) {
                    ++budget_rejected_pixels;
                    continue;
                }
                if(!ReopenTrack(observation.landmark_id)) {
                    ++result.deferred_reopen_local_observations;
                    continue;
                }
            }
            if(!points.count(observation.landmark_id) &&
               points.size() >= config.maximum_landmarks) {
                ++budget_rejected_pixels;
                continue;
            }
            locals.push_back(observation);
            points.emplace(observation.landmark_id, observation.initial_point_odom);
        }
        if(points.size() > config.maximum_landmarks) {
            if(error) *error = "active landmark budget exceeded"; return false;
        }
        record.input.local_observations.swap(locals);
        result.budget_rejected_local_observations = budget_rejected_pixels;
        if(budget_rejected_pixels > 0 &&
           DebugEnabled())
            std::cerr << "[MapVio] local pixel budget: frame="
                      << record.state.frame_id
                      << " raw_pixels=" << input.local_observations.size()
                      << " kept_pixels=" << record.input.local_observations.size()
                      << " rejected_pixels=" << budget_rejected_pixels
                      << " point_pool=" << points.size() << std::endl;
        Eigen::Matrix<double, 6, 6> anchor_covariance;
        if(!direct_map && input.has_map_anchor &&
           AnchorCovariance(input.map_anchor, &anchor_covariance)) {
            AnchorRecord anchor;
            anchor.frame_id = record.state.frame_id;
            anchor.state = record.state;
            anchor.camera_from_map = input.map_anchor.camera_from_map;
            anchor.covariance = anchor_covariance;
            anchor.high_quality = input.map_anchor.inliers >= 25 &&
                input.map_anchor.reprojection_rmse_px <= 2.5;
            anchor.source_id = input.map_anchor.source_id;
            anchor.gauge_fixed = frames.empty() && prior.keys.empty();
            bool baselineUsable = anchors.empty();
            if(!anchors.empty()) {
                const AnchorRecord& previous = anchors.back();
                if(!previous.source_id.empty() && !anchor.source_id.empty() &&
                   previous.source_id != anchor.source_id) {
                    ++rejected_map_anchors;
                    result.rejected_map_anchors = rejected_map_anchors;
                    frames.push_back(std::move(record));
                    return true;
                }
                const Sophus::SE3d relative = previous.camera_from_map *
                    anchor.camera_from_map.inverse();
                const double translation =
                    (previous.camera_from_map.inverse().translation() -
                     anchor.camera_from_map.inverse().translation()).norm();
                const double rotation = relative.so3().log().norm();
                const uint64_t frameGap = anchor.frame_id - previous.frame_id;
                baselineUsable = frameGap >= config.minimum_anchor_frame_gap ||
                    translation >= config.minimum_anchor_translation_m ||
                    rotation >= config.minimum_anchor_rotation_rad;
                if(baselineUsable) {
                    const Sophus::SE3d body_from_camera =
                        config.calibration.mTbc.cast<double>();
                    const Sophus::SE3d previous_odom_from_camera =
                        previous.state.odom_from_body * body_from_camera;
                    const Sophus::SE3d current_odom_from_camera =
                        anchor.state.odom_from_body * body_from_camera;
                    const Sophus::SE3d predicted =
                        previous_odom_from_camera.inverse() *
                        current_odom_from_camera;
                    const Sophus::SE3d innovation = relative.inverse() * predicted;
                    const double innovationTranslation =
                        innovation.translation().norm();
                    const double innovationRotation = innovation.so3().log().norm();
                    if(!std::isfinite(innovationTranslation) ||
                       !std::isfinite(innovationRotation) ||
                       innovationTranslation >
                           config.maximum_anchor_translation_innovation_m ||
                       innovationRotation >
                           config.maximum_anchor_rotation_innovation_rad) {
                        ++rejected_map_anchors;
                        baselineUsable = false;
                    } else {
                        anchor.has_relative_measurement = true;
                        anchor.previous_anchor_frame_id = previous.frame_id;
                        anchor.previous_camera_from_current_camera = relative;
                        anchor.relative_information =
                            RelativeInformation(previous, anchor);
                    }
                }
            }
            // The first accepted anchor only establishes a local graph node.
            // It contributes no absolute map pose; the next separated anchor
            // supplies the first map-derived relative-motion factor.
            if(baselineUsable) {
                anchors.push_back(anchor);
                result.map_anchor_accepted = true;
            }
        } else if(!direct_map && input.has_map_anchor) {
            ++rejected_map_anchors;
        }
        result.rejected_map_anchors = rejected_map_anchors;
        frames.push_back(std::move(record));
        return true;
    }

    void Build(Graph& graph) {
        graph.BeginUpdate();
        std::set<uint64_t> activeFrameIds;
        std::set<uint64_t> anchorIds;
        for(const auto& anchor : anchors) anchorIds.insert(anchor.frame_id);
        for(const auto& frame : frames) {
            const uint64_t id = frame.state.frame_id;
            activeFrameIds.insert(id);
            auto* pose = graph.GetVertex<VertexPose>({anchorIds.count(id) ? kAnchor : kPose, id});
            pose->setEstimate(BodyEstimate(frame.state, config));
            if(anchorIds.count(id)) {
                // An anchor is the same physical pose state as its live
                // frame. Keep one canonical vertex; a 1e12 pseudo-equality
                // tie destroys LM conditioning and freezes useful updates.

                const auto anchor = std::find_if(anchors.begin(), anchors.end(),
                    [&](const AnchorRecord& candidate) { return candidate.frame_id == id; });
                if(anchor != anchors.end() && anchor->gauge_fixed)
                    pose->setFixed(true);
                graph.vertices.emplace(Key{kPose, id}, pose);
            }
            auto* velocity = graph.GetVertex<VertexVelocity>({kVelocity, id});
            velocity->setEstimate(frame.state.velocity_odom);
            auto* gyro = graph.GetVertex<VertexGyroBias>({kGyro, id});
            gyro->setEstimate(Eigen::Vector3d(frame.state.bias.bwx, frame.state.bias.bwy, frame.state.bias.bwz));
            auto* acc = graph.GetVertex<VertexAccBias>({kAcc, id});
            acc->setEstimate(Eigen::Vector3d(frame.state.bias.bax, frame.state.bias.bay, frame.state.bias.baz));
        }
        for(const auto& anchor : anchors) {
            if(activeFrameIds.count(anchor.frame_id)) continue;
            auto* pose = graph.GetVertex<VertexPose>({kAnchor, anchor.frame_id});
            pose->setEstimate(BodyEstimate(anchor.state, config));
            pose->setFixed(anchor.gauge_fixed);

        }
        if(map_alignment_valid) {
            State alignment;
            alignment.odom_from_body = odom_from_map;
            auto* vertex = graph.GetVertex<VertexPose>({kAlignment, 0});
            vertex->setEstimate(BodyEstimate(alignment, config));
        }
        std::map<uint64_t, int> point_views;
        for(const auto& frame : frames) for(const auto& observation : frame.input.local_observations) ++point_views[observation.landmark_id];
        for(const auto& key : prior.keys) if(key.kind == kPoint) point_views[key.id] = std::max(2, point_views[key.id]);
        for(const auto& point : points) {
            if(point_views[point.first] < 2) continue; // single-view depth is not a measurement.
            auto* vertex = graph.GetVertex<g2o::VertexSBAPointXYZ>({kPoint, point.first});
            vertex->setEstimate(point.second); vertex->setMarginalized(false);
        }
        const uint64_t firstId = frames.front().state.frame_id;
        const bool has_prior = !prior.keys.empty();
        if(has_prior) {
            int expected_dimension = 0;
            for(const Key& key : prior.keys) expected_dimension += KeyDimension(key);
            if(prior.references.size() != prior.keys.size() ||
               prior.hessian.rows() != expected_dimension ||
               prior.hessian.cols() != expected_dimension ||
               prior.gradient.size() != expected_dimension ||
               !prior.hessian.allFinite() || !prior.gradient.allFinite())
                throw std::runtime_error("stored Schur prior has inconsistent dimensions or values");
            auto* edge = graph.GetEdge<DensePriorEdge>("boundary:" + std::to_string(prior_revision),
                [&] { return new DensePriorEdge(prior); });
            for(std::size_t i = 0; i < prior.keys.size(); ++i)
                edge->setVertex(i, graph.vertices.at(prior.keys[i]));
            graph.prior_edge = edge;
            graph.Add(edge, prior.sources);
        } else {
            // Before the first marginalization this is the sole odometry
            // gauge. The initial velocity and IMU biases are measurements
            // with finite uncertainty, not gauge variables: map-relative
            // constraints must be able to refine them to reduce drift.
            graph.vertices.at({kPose, firstId})->setFixed(true);
            // This is one original finite measurement, not the latest
            // optimized state. Moving its mean on each solve would silently
            // replace the same source prior with a new artificial observation.
            const auto& initialState = frames.front().input.initial_state;
            auto* velocityPrior = graph.GetEdge<VectorPriorEdge<VertexVelocity>>(Source("initial_velocity_prior", firstId, firstId));
            velocityPrior->setVertex(0,
                graph.vertices.at({kVelocity, firstId}));
            velocityPrior->setMeasurement(initialState.velocity_odom);
            velocityPrior->setInformation(Eigen::Matrix3d::Identity() /
                (config.initial_velocity_sigma_mps *
                 config.initial_velocity_sigma_mps));
            graph.Add(velocityPrior, Source("initial_velocity_prior", firstId,
                                             firstId));

            auto* gyroPrior = graph.GetEdge<VectorPriorEdge<VertexGyroBias>>(Source("initial_gyro_bias_prior", firstId, firstId));
            gyroPrior->setVertex(0, graph.vertices.at({kGyro, firstId}));
            gyroPrior->setMeasurement(Eigen::Vector3d(
                initialState.bias.bwx, initialState.bias.bwy,
                initialState.bias.bwz));
            gyroPrior->setInformation(Eigen::Matrix3d::Identity() /
                (config.initial_gyro_bias_sigma *
                 config.initial_gyro_bias_sigma));
            graph.Add(gyroPrior, Source("initial_gyro_bias_prior", firstId,
                                        firstId));

            auto* accPrior = graph.GetEdge<VectorPriorEdge<VertexAccBias>>(Source("initial_acc_bias_prior", firstId, firstId));
            accPrior->setVertex(0, graph.vertices.at({kAcc, firstId}));
            accPrior->setMeasurement(Eigen::Vector3d(
                initialState.bias.bax, initialState.bias.bay,
                initialState.bias.baz));
            accPrior->setInformation(Eigen::Matrix3d::Identity() /
                (config.initial_acc_bias_sigma *
                 config.initial_acc_bias_sigma));
            graph.Add(accPrior, Source("initial_acc_bias_prior", firstId,
                                       firstId));
        }
        for(const auto& track : track_priors) {
            auto* edge = graph.GetEdge<DensePriorEdge>(
                "track:" + std::to_string(track.first) + ":" + std::to_string(track.second->revision),
                [&] { return new DensePriorEdge(track.second->prior); });
            for(std::size_t index = 0; index < track.second->prior.keys.size(); ++index)
                edge->setVertex(index,
                    graph.vertices.at(track.second->prior.keys[index]));
            graph.track_prior_edges.emplace(track.first, edge);
            graph.Add(edge, track.second->prior.sources);
        }
        for(std::size_t index = 1; index < frames.size(); ++index) {
            const uint64_t previous = frames[index - 1].state.frame_id, current = frames[index].state.frame_id;
            const std::string imuSource = Source("raw_imu", previous, current);
            graph.wanted_integrations.insert(imuSource);
            auto& ownedIntegration = graph.integrations[imuSource];
            const auto& bias = frames[index - 1].state.bias;
            bool sameBias = false;
            if(ownedIntegration) {
                const auto old = ownedIntegration->GetOriginalBias();
                sameBias = old.bwx == bias.bwx && old.bwy == bias.bwy && old.bwz == bias.bwz &&
                    old.bax == bias.bax && old.bay == bias.bay && old.baz == bias.baz;
            }
            if(!sameBias) {
                // EdgeInertial stores const bias Jacobians. Recreate it when
                // reintegration changes those Jacobians, never just mpInt.
                auto found = graph.cached_edges.find(imuSource);
                if(found != graph.cached_edges.end()) {
                    graph.optimizer.removeEdge(found->second);
                    graph.cached_edges.erase(found);
                }
                ownedIntegration.reset(new IMU::Preintegrated(frames[index].input.imu_from_previous.get()));
                ownedIntegration->SetNewBias(bias); ownedIntegration->Reintegrate();
            }
            auto* integration = ownedIntegration.get();
            auto* inertial = graph.GetEdge<EdgeInertial>(imuSource,
                [&] { return new EdgeInertial(integration, config.gravity_odom); });
            const Key keys[] = {{kPose, previous}, {kVelocity, previous}, {kGyro, previous}, {kAcc, previous}, {kPose, current}, {kVelocity, current}};
            for(int i = 0; i < 6; ++i) inertial->setVertex(i, graph.vertices.at(keys[i]));
            graph.Add(inertial, Source("raw_imu", previous, current));
            auto* gyro = graph.GetEdge<EdgeGyroRW>(Source("gyro_random_walk", previous, current));
            gyro->setVertex(0, graph.vertices.at({kGyro, previous})); gyro->setVertex(1, graph.vertices.at({kGyro, current}));
            gyro->setInformation(integration->C.block<3, 3>(9, 9).cast<double>().inverse()); graph.Add(gyro, Source("gyro_random_walk", previous, current));
            auto* acc = graph.GetEdge<EdgeAccRW>(Source("acc_random_walk", previous, current));
            acc->setVertex(0, graph.vertices.at({kAcc, previous})); acc->setVertex(1, graph.vertices.at({kAcc, current}));
            acc->setInformation(integration->C.block<3, 3>(12, 12).cast<double>().inverse()); graph.Add(acc, Source("acc_random_walk", previous, current));
        }
        for(std::size_t index = 0; index < frames.size(); ++index) {
            const auto& frame = frames[index];
            auto* pose = static_cast<VertexPose*>(graph.vertices.at({kPose, frame.state.frame_id}));
            for(std::size_t slot = 0; slot < frame.input.local_observations.size(); ++slot) {
                const auto& observation = frame.input.local_observations[slot];
                auto point = graph.vertices.find({kPoint, observation.landmark_id}); if(point == graph.vertices.end()) continue;
                auto* edge = graph.GetEdge<EdgeMono>(Source("local_pixel", frame.state.frame_id,
                    observation.measurement_id), [] { return new EdgeMono(0); });
                edge->setVertex(0, point->second); edge->setVertex(1, pose); edge->setMeasurement(observation.pixel);
                edge->setInformation(Eigen::Matrix2d::Identity() * observation.inverse_variance); Robust(edge, config.visual_huber_delta);
                graph.Add(edge, Source("local_pixel", frame.state.frame_id, observation.measurement_id));
                graph.locals.push_back({edge, index, slot});
            }
            for(std::size_t slot = 0; slot < frame.input.map_anchor.observations.size(); ++slot) {
                const auto& observation = frame.input.map_anchor.observations[slot];
                const uint64_t measurement = (frame.state.frame_id << 32) |
                    static_cast<uint32_t>(observation.query_feature_index);
                auto* edge = graph.GetEdge<MapReprojectionEdge>(Source("map_pixel", frame.state.frame_id, measurement));
                edge->setVertex(0, pose);
                edge->setVertex(1, graph.vertices.at({kAlignment, 0}));
                edge->point_map = observation.world_point.cast<double>();
                edge->setMeasurement(observation.pixel.cast<double>());
                edge->setInformation(MapReprojectionInformation(observation, config.camera, edge->CameraPoint()));
                Robust(edge, config.visual_huber_delta);
                graph.Add(edge, Source("map_pixel", frame.state.frame_id, measurement));
                graph.map_pixels.push_back({edge, index, slot});
            }
        }
        for(const auto& anchor : anchors) {
            if(!anchor.has_relative_measurement ||
               !anchorIds.count(anchor.previous_anchor_frame_id)) continue;
            auto* edge = graph.GetEdge<PoseBetweenEdge>(Source("map_relative", anchor.previous_anchor_frame_id, anchor.frame_id));
            edge->camera_frame = true;
            edge->body_from_camera = config.calibration.mTbc.cast<double>();
            edge->setVertex(0, graph.vertices.at(
                {kAnchor, anchor.previous_anchor_frame_id}));
            edge->setVertex(1, graph.vertices.at({kAnchor, anchor.frame_id}));
            edge->setMeasurement(anchor.previous_camera_from_current_camera);
            edge->setInformation(anchor.relative_information);
            const auto previous = std::find_if(anchors.begin(), anchors.end(),
                [&](const AnchorRecord& candidate) {
                    return candidate.frame_id == anchor.previous_anchor_frame_id;
                });
            const bool highQuality = anchor.high_quality &&
                previous != anchors.end() && previous->high_quality;
            if(!config.trust_high_quality_relative_factors || !highQuality)
                Robust(edge, config.map_relative_huber_delta);
            graph.Add(edge, Source("map_relative",
                                   anchor.previous_anchor_frame_id,
                                   anchor.frame_id));
            graph.map_relative.push_back({edge,
                anchor.previous_anchor_frame_id, anchor.frame_id});
        }
        graph.EndUpdate();
    }

    bool CopyGraphEstimates(Graph& graph, const std::set<uint64_t>& omitted,
                            std::string* error) {
        if(map_alignment_valid) {
            odom_from_map = BodyPose(static_cast<VertexPose*>(graph.vertices.at({kAlignment, 0})));
            if(!odom_from_map.matrix().allFinite()) {
                if(error) *error = "nonfinite map-to-odometry alignment";
                return false;
            }
        }
        for(auto& frame : frames) {
            const uint64_t id = frame.state.frame_id;
            const auto& pose = static_cast<VertexPose*>(
                graph.vertices.at({kPose, id}))->estimate();
            frame.state.odom_from_body = Sophus::SE3d(
                FitRotation(pose.Rwb, "optimized VIO"), pose.twb);
            frame.state.velocity_odom = static_cast<VertexVelocity*>(
                graph.vertices.at({kVelocity, id}))->estimate();
            const auto bg = static_cast<VertexGyroBias*>(
                graph.vertices.at({kGyro, id}))->estimate();
            const auto ba = static_cast<VertexAccBias*>(
                graph.vertices.at({kAcc, id}))->estimate();
            frame.state.bias = IMU::Bias(ba[0], ba[1], ba[2], bg[0], bg[1], bg[2]);
            if(!StateFinite(frame.state) || frame.state.velocity_odom.norm() > 100 ||
               bg.norm() > 5 || ba.norm() > 20) {
                if(error) {
                    std::ostringstream details;
                    details << "nonfinite or physically invalid optimized inertial state"
                            << " frame=" << id
                            << " finite=" << StateFinite(frame.state)
                            << " velocity_mps=" << frame.state.velocity_odom.norm()
                            << " gyro_bias_norm=" << bg.norm()
                            << " accel_bias_norm=" << ba.norm();
                    *error = details.str();
                }
                return false;
            }
        }
        for(auto& anchor : anchors) {
            const auto& pose = static_cast<VertexPose*>(graph.vertices.at(
                {kAnchor, anchor.frame_id}))->estimate();
            anchor.state.odom_from_body = Sophus::SE3d(
                FitRotation(pose.Rwb, "optimized map anchor"), pose.twb);
        }
        for(auto& point : points) {
            auto found = graph.vertices.find({kPoint, point.first});
            if(found != graph.vertices.end() && !omitted.count(point.first))
                point.second = static_cast<g2o::VertexSBAPointXYZ*>(
                    found->second)->estimate();
            if(!point.second.allFinite()) {
                if(error) *error = "nonfinite optimized local landmark";
                return false;
            }
        }
        return true;
    }

    bool RetireUnobservablePriorPoints(Graph& graph,
                                      const std::set<uint64_t>& retire,
                                      const std::set<uint64_t>& omitted,
                                      std::string* error) {
        std::set<Key> remove;
        std::set<uint64_t> excluded = omitted;
        for(const uint64_t id : retire) {
            remove.insert({kPoint, id});
            excluded.insert(id);
        }
        if(!CopyGraphEstimates(graph, excluded, error)) return false;
        Prior next;
        // Preserve all old cross blocks and each remaining valid pixel while
        // integrating out the unsupported 3-D nuisance point. Null directions
        // are accepted only when they carry no gradient/cross information.
        std::set<uint64_t> absorbed_tracks;
        if(!Marginalize(graph, remove, prior, &next, error, true, {},
                        &absorbed_tracks)) return false;
        for(const uint64_t id : absorbed_tracks) track_priors.erase(id);
        for(auto& frame : frames) {
            auto& observations = frame.input.local_observations;
            observations.erase(std::remove_if(observations.begin(),
                observations.end(), [&](const LocalObservation& observation) {
                    return retire.count(observation.landmark_id) != 0;
                }), observations.end());
        }
        // Valid retired pixels are archived in next.sources. Erase their raw
        // input rows so the next graph cannot count them a second time. Future
        // pixels of the same Atlas point have new measurement identities and
        // may start a fresh, initially unmeasured depth after a new baseline.
        for(const uint64_t id : retire) points.erase(id);
        prior = std::move(next);
        ++prior_revision;
        if(DebugEnabled())
            std::cerr << "[MapVio] unobservable point prior retired: frame="
                      << frames.back().state.frame_id
                      << " landmarks=" << retire.size()
                      << " archived_sources=" << prior.sources.size()
                      << std::endl;
        return true;
    }

    bool Solve(std::string* error, bool include_history) {
        result.optimization_performed = true;
        if(!config.incremental_graph || !live_graph) live_graph.reset(new Graph);
        Graph& graph = *live_graph;
        const auto buildStart = std::chrono::steady_clock::now();
        Build(graph);
        result.graph_update_time_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - buildStart).count();
        result.graph_reused_vertices += graph.reused_vertices;
        result.graph_reused_factors += graph.reused_edges;
        if(graph.optimizer.edges().empty()) {
            // The first metric frame is a valid gauge initialization but has
            // no factor to optimize yet.  g2o rejects an empty active graph;
            // publish the finite initialized state transactionally instead.
            result.initial_cost = 0.0;
            result.final_cost = 0.0;
            result.imu_factors = 0;
            result.map_relative_factors = 0;
            result.local_visual_factors = 0;
            result.map_relative_rmse_m = std::numeric_limits<double>::quiet_NaN();
            result.window_states.clear();
            for(const auto& frame : frames) result.window_states.push_back(frame.state);
            result.state = frames.back().state;
            result.camera_from_odom =
                (result.state.odom_from_body *
                 config.calibration.mTbc.cast<double>()).inverse();
            result.local_valid = result.camera_from_odom.matrix().allFinite();
            result.marginalized_frames = marginalized_frames;
            result.prior_dimension = 0;
            result.prior_measurements = 0;
            if(include_history) FillHistoryResult(&result);
            else ClearHistoryResult(&result);
            return result.local_valid;
        }
        References initial_estimates;
        initial_estimates.reserve(graph.keys.size());
        for(const auto& entry : graph.keys)
            initial_estimates.push_back(ReadReference(entry.second, entry.first));
        std::set<uint64_t> unobservable_points;
        std::set<uint64_t> prior_points_to_retire;
        const auto retry_after_retirement = [&]() {
            // A late rank/outlier pass can request retirement after an LM
            // proposal. Never copy that unchecked proposal into a new Solve
            // checkpoint or its Schur prior: retire at this Solve's original
            // state, with the selected measurement levels unchanged.
            std::size_t index = 0;
            for(const auto& entry : graph.keys)
                RestoreReference(entry.second, initial_estimates[index++],
                                 entry.first, config);
            // Do not archive an invalid checkpoint pixel in the Schur
            // prior. Preserve the selected mask and reject the transaction
            // rather than hiding a negative-depth/nonfinite equation.
            for(const auto& factor : graph.locals) {
                if(factor.edge->level() != 0) continue;
                factor.edge->computeError();
                if(!factor.edge->isDepthPositive() ||
                   !std::isfinite(factor.edge->chi2())) {
                    if(error) *error = "invalid active pixel at VIO retirement checkpoint";
                    return false;
                }
            }
            if(!MapPixelsFeasible(graph, config.visual_outlier_chi2)) {
                if(error) *error = "invalid active map pixel at VIO retirement checkpoint";
                return false;
            }
            if(!RetireUnobservablePriorPoints(graph, prior_points_to_retire,
                                               unobservable_points, error))
                return false;
            // Free the large old graph before retrying. Each retry removes
            // at least one prior point and all its raw rows, so it terminates.
            live_graph.reset();
            return Solve(error, include_history);
        };
        if(!FilterUnobservableLocalPoints(graph, prior, &unobservable_points,
                                          &prior_points_to_retire,
                                          error)) return false;
        if(!prior_points_to_retire.empty()) return retry_after_retirement();
        if(!graph.optimizer.initializeOptimization()) { if(error) *error = "VIO graph initialization failed"; return false; }
        graph.optimizer.computeActiveErrors();
        if(!std::isfinite(graph.optimizer.activeRobustChi2())) {
            if(error) *error = "nonfinite initial VIO cost";
            return false;
        }
        const int iterations = !result.map_anchor_accepted &&
            config.iterations_without_anchor > 0
                ? config.iterations_without_anchor : config.iterations;
        graph.optimizer.optimize(iterations);
        for(const auto& factor : graph.locals) {
            factor.edge->computeError();
            if(!factor.edge->isDepthPositive() ||
               !std::isfinite(factor.edge->chi2()) ||
               factor.edge->chi2() > config.visual_outlier_chi2)
                factor.edge->setLevel(1);
        }
        for(const auto& factor : graph.map_pixels) {
            factor.edge->computeError();
            if(!factor.edge->isDepthPositive() || !std::isfinite(factor.edge->chi2()) ||
               factor.edge->chi2() > config.visual_outlier_chi2) factor.edge->setLevel(1);
        }
        if(!FilterUnobservableLocalPoints(graph, prior, &unobservable_points,
                                          &prior_points_to_retire,
                                          error)) return false;
        if(!prior_points_to_retire.empty()) return retry_after_retirement();
        if(!graph.optimizer.initializeOptimization(0)) {
            if(error) *error = "VIO classified graph initialization failed";
            return false;
        }
        graph.optimizer.optimize(iterations);
        // Final LM can invalidate a previously accepted pixel or its depth
        // baseline. Tighten the mask monotonically and resolve, with a hard
        // bound; costs and undamped H/g use only this stable final mask.
        bool stable_mask = false;
        constexpr int maximum_final_passes = 4;
        for(int pass = 0; pass < maximum_final_passes; ++pass) {
            ++result.final_reclassification_passes;
            std::size_t active_before = 0;
            for(const auto& factor : graph.map_pixels) {
                if(factor.edge->level() != 0) continue;
                ++active_before;
                factor.edge->computeError();
                if(!factor.edge->isDepthPositive() || !std::isfinite(factor.edge->chi2()) ||
                   factor.edge->chi2() > config.visual_outlier_chi2) factor.edge->setLevel(1);
            }
            for(const auto& factor : graph.locals) {
                if(factor.edge->level() != 0) continue;
                ++active_before;
                factor.edge->computeError();
                if(!factor.edge->isDepthPositive() ||
                   !std::isfinite(factor.edge->chi2()) ||
                   factor.edge->chi2() > config.visual_outlier_chi2) {
                    factor.edge->setLevel(1);
                    ++result.final_reclassified_local_observations;
                }
            }
            if(!FilterUnobservableLocalPoints(graph, prior, &unobservable_points,
                                              &prior_points_to_retire,
                                              error)) return false;
            if(!prior_points_to_retire.empty()) return retry_after_retirement();
            const std::size_t active_after = std::count_if(graph.map_pixels.begin(),
                graph.map_pixels.end(), [](const MapPixelFactor& factor) {
                    return factor.edge->level() == 0;
                }) + std::count_if(graph.locals.begin(),
                graph.locals.end(), [](const LocalFactor& factor) {
                    return factor.edge->level() == 0;
                });
            if(!graph.optimizer.initializeOptimization(0)) {
                if(error) *error = "VIO final classified graph initialization failed";
                return false;
            }
            if(active_before == active_after) {
                stable_mask = true;
                break;
            }
            if(pass + 1 < maximum_final_passes)
                graph.optimizer.optimize(iterations);
        }
        if(!stable_mask) {
            if(error) *error = "VIO final pixel mask did not stabilize within bounded refinement";
            return false;
        }
        result.unobservable_local_landmarks = unobservable_points.size();
        // Use only the final active, observable pixels to decide maturity.
        // Bound the whole window proposal, including old poses/KFs, so a
        // small current-frame correction cannot hide a large historical jump.
        std::map<uint64_t, std::set<uint64_t>> startup_views;
        for(const auto& factor : graph.locals) {
            if(factor.edge->level() != 0) continue;
            const auto& frame = frames[factor.frame];
            const auto& observation = frame.input.local_observations[factor.observation];
            if(!unobservable_points.count(observation.landmark_id))
                startup_views[observation.landmark_id].insert(frame.state.frame_id);
        }
        result.startup_multiview_landmarks = std::count_if(
            startup_views.begin(), startup_views.end(),
            [](const std::pair<const uint64_t, std::set<uint64_t>>& views) {
                return views.second.size() >= 2;
            });
        std::size_t mature_frames = 0;
        for(auto frame = frames.rbegin(); frame != frames.rend() &&
            frame->input.inertial_initialization_complete; ++frame)
            ++mature_frames;
        result.startup_control_active = config.control_startup_steps &&
            (mature_frames < config.startup_minimum_mature_frames ||
             result.startup_multiview_landmarks < config.startup_minimum_multiview_landmarks);
        if(result.startup_control_active) {
            const double support = std::min(1.0,
                static_cast<double>(result.startup_multiview_landmarks) /
                config.startup_minimum_multiview_landmarks);
            const double maturity = frames.back().input.inertial_initialization_complete
                ? std::min(1.0, static_cast<double>(mature_frames) /
                                    config.startup_minimum_mature_frames) : 0.5;
            const double gain = 0.25 + 0.75 * support * maturity;
            result.startup_translation_limit_m =
                gain * config.startup_maximum_translation_step_m;
            result.startup_rotation_limit_rad =
                gain * config.startup_maximum_rotation_step_rad;
        }
        if(!unobservable_points.empty() &&
           DebugEnabled())
            std::cerr << "[MapVio] unobservable local landmarks omitted: frame="
                      << frames.back().state.frame_id
                      << " landmarks=" << unobservable_points.size()
                      << std::endl;
        // Outlier/rank selection changed the active factor set. Compare the
        // very same final measurements at the pre-solve and final estimates;
        // LM minimizes the robust objective, not the raw chi-square diagnostic.
        References final_estimates;
        final_estimates.reserve(graph.keys.size());
        std::size_t estimate_index = 0;
        for(const auto& entry : graph.keys) {
            final_estimates.push_back(ReadReference(entry.second, entry.first));
            RestoreReference(entry.second, initial_estimates[estimate_index++],
                             entry.first, config);
        }
        graph.optimizer.computeActiveErrors();
        result.initial_cost = graph.optimizer.activeRobustChi2();
        result.initial_raw_cost = graph.optimizer.activeChi2();
        estimate_index = 0;
        for(const auto& entry : graph.keys)
            RestoreReference(entry.second, final_estimates[estimate_index++],
                             entry.first, config);
        graph.optimizer.computeActiveErrors();
        result.final_cost = graph.optimizer.activeRobustChi2();
        result.final_raw_cost = graph.optimizer.activeChi2();
        if(!std::isfinite(result.initial_cost) || !std::isfinite(result.final_cost)) {
            if(error) {
                std::ostringstream details;
                details << "VIO solve failed to reduce the finite measurement objective"
                        << " robust_initial=" << result.initial_cost
                        << " robust_final=" << result.final_cost
                        << " raw_initial=" << result.initial_raw_cost
                        << " raw_final=" << result.final_raw_cost;
                *error = details.str();
            }
            return false;
        }
        // Outlier/rank selection can leave a finite-iteration LM proposal
        // uphill on the final active set. Shorten that proposal while keeping
        // the exact measurement set, levels, weights and robust kernels. A
        // feasible alpha=0 retains the checkpoint at this Solve entry,
        // normally this frame's real IMU propagation. A prior-point retirement
        // may have rebuilt Solve with a new measurement-backed checkpoint.
        // The raw interval and active anchor chain stay in this candidate
        // instead of forcing Tracking to Snapshot+Reset. No pose factor is
        // introduced by shortening the optimization proposal.
        const double tolerance = 1e-6 * (1.0 + result.initial_cost);
        double startup_alpha = 1.0;
        if(result.startup_control_active) {
            estimate_index = 0;
            for(const auto& entry : graph.keys) {
                const Reference& initial = initial_estimates[estimate_index];
                const Reference& final = final_estimates[estimate_index++];
                if(entry.first->fixed() ||
                   (entry.second.kind != kPose && entry.second.kind != kAnchor)) continue;
                const double translation =
                    (final.pose.translation() - initial.pose.translation()).norm();
                const double rotation = LogSO3(initial.pose.rotationMatrix().transpose() *
                                               final.pose.rotationMatrix()).norm();
                if(translation > result.startup_translation_limit_m)
                    startup_alpha = std::min(startup_alpha,
                        result.startup_translation_limit_m / translation);
                if(rotation > result.startup_rotation_limit_rad)
                    startup_alpha = std::min(startup_alpha,
                        result.startup_rotation_limit_rad / rotation);
            }
        }
        const bool startup_limited = startup_alpha < 1.0 - 1e-12;
        const bool uphill_proposal = result.final_cost > result.initial_cost + tolerance;
        if(uphill_proposal || startup_limited) {
            const double proposed_cost = result.final_cost;
            std::vector<int> levels;
            for(const auto& factor : graph.locals) levels.push_back(factor.edge->level());
            const auto feasible = [&]() {
                for(const auto& entry : graph.keys) {
                    const Reference value = ReadReference(entry.second, entry.first);
                    const int kind = entry.second.kind;
                    if(IsPoseKey(kind)) {
                        if(!value.pose.matrix().allFinite()) return false;
                    } else if(!value.vector.allFinite() ||
                              (kind == kVelocity && value.vector.norm() > 100) ||
                              (kind == kGyro && value.vector.norm() > 5) ||
                              (kind == kAcc && value.vector.norm() > 20)) return false;
                }
                for(const auto& factor : graph.locals) {
                    if(factor.edge->level() != 0) continue;
                    factor.edge->computeError();
                    if(!factor.edge->isDepthPositive() ||
                       !std::isfinite(factor.edge->chi2()) ||
                       factor.edge->chi2() > config.visual_outlier_chi2)
                        return false;
                }
                if(!MapPixelsFeasible(graph, config.visual_outlier_chi2)) return false;
                // A trial must not gain artificial observability from the
                // previous solution's mask. Audit rank without changing that
                // mask or comparing costs across different factor sets.
                std::set<uint64_t> trial_omitted = unobservable_points;
                std::set<uint64_t> trial_retired;
                std::string trial_error;
                const bool rank_ok = FilterUnobservableLocalPoints(
                    graph, prior, &trial_omitted, &trial_retired, &trial_error);
                for(std::size_t i = 0; i < levels.size(); ++i)
                    graph.locals[i].edge->setLevel(levels[i]);
                return rank_ok && trial_omitted == unobservable_points &&
                       trial_retired.empty();
            };
            bool recovered = false;
            for(int attempt = 0; attempt <= 16 && !recovered; ++attempt) {
                const double first_alpha = std::min(startup_alpha,
                    uphill_proposal ? 0.5 : 1.0);
                const double alpha = attempt == 16 ? 0.0 : std::ldexp(first_alpha, -attempt);
                estimate_index = 0;
                for(const auto& entry : graph.keys) {
                    const Reference& initial = initial_estimates[estimate_index];
                    const Reference& final = final_estimates[estimate_index++];
                    Reference trial = initial;
                    if(alpha != 0.0 && !entry.first->fixed()) {
                        if(IsPoseKey(entry.second.kind)) {
                            const Eigen::Vector3d delta = LogSO3(
                                initial.pose.rotationMatrix().transpose() *
                                final.pose.rotationMatrix());
                            trial.pose = Sophus::SE3d(
                                initial.pose.so3() * Sophus::SO3d::exp(alpha * delta),
                                initial.pose.translation() + alpha *
                                    (final.pose.translation() - initial.pose.translation()));
                        } else trial.vector += alpha * (final.vector - initial.vector);
                    }
                    RestoreReference(entry.second, trial, entry.first, config);
                }
                if(!feasible() || !graph.optimizer.initializeOptimization(0)) continue;
                graph.optimizer.computeActiveErrors();
                const double cost = graph.optimizer.activeRobustChi2();
                const double raw_cost = graph.optimizer.activeChi2();
                if(!std::isfinite(cost) || !std::isfinite(raw_cost) ||
                   cost > result.initial_cost + tolerance) continue;
                // Rebuild undamped H/b at this accepted state. A zero pose
                // update need not have zero gradient; retain the actual g.
                if(config.export_current_state_prior && frames.size() > 1) {
                    std::string marginal_error;
                    if(!CurrentStatePrior(graph, frames.back().state.frame_id,
                                          &result, &marginal_error)) continue;
                }
                result.final_cost = cost;
                result.final_raw_cost = raw_cost;
                result.optimization_fallback = uphill_proposal;
                result.optimization_step_scale = alpha;
                result.startup_step_limited = startup_limited;
                recovered = true;
            }
            if(!recovered) {
                if(error) {
                    std::ostringstream details;
                    details << "VIO solve has no feasible non-increasing measurement step"
                            << " robust_initial=" << result.initial_cost
                            << " robust_proposed=" << proposed_cost
                            << " raw_initial=" << result.initial_raw_cost
                            << " raw_proposed=" << result.final_raw_cost;
                    *error = details.str();
                }
                return false;
            }
            if(DebugEnabled())
                std::cerr << "[MapVio] accepted shortened step:"
                          << " frame=" << frames.back().state.frame_id
                          << " cost_recovery=" << (uphill_proposal ? 1 : 0)
                          << " startup_limited=" << (startup_limited ? 1 : 0)
                          << " step_scale=" << result.optimization_step_scale
                          << " proposed=" << proposed_cost
                          << " robust=" << result.initial_cost << "->"
                          << result.final_cost << std::endl;
        }
        // Enforce the same pixel feasibility at every accepted solution,
        // including ordinary LM proposals. A surviving point can retain rank
        // from other views even if this final iteration moves one active
        // bearing behind its camera. Never archive or commit that equation.
        for(const auto& factor : graph.locals) {
            if(factor.edge->level() != 0) continue;
            factor.edge->computeError();
            if(!factor.edge->isDepthPositive() ||
               !std::isfinite(factor.edge->chi2()) ||
               factor.edge->chi2() > config.visual_outlier_chi2) {
                if(error) *error = "invalid active pixel at accepted VIO solution";
                return false;
            }
        }
        if(!MapPixelsFeasible(graph, config.visual_outlier_chi2)) {
            if(error) *error = "invalid active map pixel at accepted VIO solution";
            return false;
        }
        if(!CopyGraphEstimates(graph, unobservable_points, error)) return false;
        result.map_alignment_valid = map_alignment_valid;
        result.odom_from_map = odom_from_map;
        result.map_source_id = map_source_id;
        result.window_map_observations.clear();
        std::map<uint64_t, std::size_t> map_frame_slots;
        for(const auto& frame : frames) if(!frame.input.map_anchor.observations.empty()) {
            map_frame_slots.emplace(frame.state.frame_id, result.window_map_observations.size());
            Result::FrameMapObservations accepted;
            accepted.frame_id = frame.state.frame_id;
            result.window_map_observations.push_back(std::move(accepted));
        }
        double map_squared_error = 0.0;
        for(const auto& factor : graph.map_pixels) {
            if(factor.edge->level() != 0) { ++result.rejected_map_reprojections; continue; }
            ++result.map_reprojection_factors;
            const auto& frame = frames[factor.frame];
            if(frame.state.frame_id == frames.back().state.frame_id)
                ++result.current_map_reprojection_inliers;
            factor.edge->computeError();
            map_squared_error += factor.edge->error().squaredNorm();
            result.window_map_observations[map_frame_slots.at(frame.state.frame_id)].observations.push_back(
                frame.input.map_anchor.observations[factor.observation]);
        }
        result.map_reprojection_rmse_px = result.map_reprojection_factors
            ? std::sqrt(map_squared_error / result.map_reprojection_factors)
            : std::numeric_limits<double>::quiet_NaN();
        result.map_relative_factors = graph.map_relative.size();
        double squared_translation_error = 0.0;
        for(const auto& factor : graph.map_relative) {
            factor.edge->computeError();
            squared_translation_error += factor.edge->error().tail<3>().squaredNorm();
        }
        result.map_relative_rmse_m = graph.map_relative.empty()
            ? std::numeric_limits<double>::quiet_NaN()
            : std::sqrt(squared_translation_error /
                        static_cast<double>(graph.map_relative.size()));
        result.local_visual_factors = 0;
        for(const auto& factor : graph.locals) if(factor.edge->level() == 0) ++result.local_visual_factors;
        result.imu_factors = frames.size() - 1;
        if(DebugEnabled())
            std::cerr << "[MapVio] local visual support: frame="
                      << frames.back().state.frame_id
                      << " pixel_factors=" << result.local_visual_factors
                      << " current_pixels="
                      << frames.back().input.local_observations.size()
                      << " active_landmarks=" << std::count_if(
                          graph.optimizer.indexMapping().begin(),
                          graph.optimizer.indexMapping().end(),
                          [&](Vertex* vertex) {
                              return graph.keys.at(vertex).kind == kPoint;
                          })
                      << " point_pool=" << points.size()
                      << " omitted=" << unobservable_points.size()
                      << " prior_dimension=" << prior.hessian.rows()
                      << std::endl;

        if(config.export_current_state_prior && frames.size() > 1 &&
           !result.state_prior_valid &&
           !CurrentStatePrior(graph, frames.back().state.frame_id, &result, error)) {
            return false;
        }

        const std::size_t framesToSlide = frames.size() > config.window_size
            ? frames.size() - config.window_size : 0;
        const bool slideWindow = framesToSlide > 0;
        // Keep a sparse chain of independent visual anchors alive while
        // poses/landmarks slide through the shorter active window. Retired
        // anchor factors are folded into the dense Schur prior when the
        // bound is reached, so their information is not discarded.
        const std::size_t anchorBudget =
            std::max<std::size_t>(2, config.maximum_active_anchors);
        std::size_t anchorsToPrune = 0;
        const std::size_t excessAnchors = anchors.size() > anchorBudget
            ? anchors.size() - anchorBudget : 0;
        const uint64_t firstRetainedFrame = slideWindow
            ? frames[framesToSlide].state.frame_id : frames.front().state.frame_id;
        while(anchorsToPrune < excessAnchors &&
              anchors[anchorsToPrune].frame_id < firstRetainedFrame)
            ++anchorsToPrune;
        if(slideWindow || anchorsToPrune > 0) {
            std::set<Key> remove;
            std::set<Edge*> retired_pixels;
            if(slideWindow) {
              for(std::size_t index = 0; index < framesToSlide; ++index) {
                const uint64_t oldest = frames[index].state.frame_id;
                remove.insert({kPose, oldest});
                remove.insert({kVelocity, oldest});
                remove.insert({kGyro, oldest});
                remove.insert({kAcc, oldest});
              }
                // A live frame and its retained map anchor share one pose
                // vertex whose canonical key is kAnchor. Its pixel factors
                // still leave the raw frame window now, even though this
                // anchor pose and its map-relative factors remain active.
                for(const auto& factor : graph.locals)
                    if(factor.frame < framesToSlide) retired_pixels.insert(factor.edge);
                for(const auto& factor : graph.map_pixels)
                    if(factor.frame < framesToSlide) retired_pixels.insert(factor.edge);
            }
            for(std::size_t index = 0; index < anchorsToPrune; ++index)
                remove.insert({kAnchor, anchors[index].frame_id});
            std::set<uint64_t> retained_points;
            if(slideWindow) {
                for(std::size_t index = framesToSlide; index < frames.size(); ++index)
                    for(const auto& observation : frames[index].input.local_observations)
                        retained_points.insert(observation.landmark_id);
                for(const auto& point : points)
                    if(!retained_points.count(point.first) &&
                       graph.vertices.count({kPoint, point.first}))
                        remove.insert({kPoint, point.first});
            }
            Prior next;
            std::set<uint64_t> absorbed_tracks;
            if(!Marginalize(graph, remove, prior, &next, error,
                            false, retired_pixels, &absorbed_tracks)) return false;
            prior = std::move(next);
            ++prior_revision;
            for(const uint64_t id : absorbed_tracks) track_priors.erase(id);
            if(anchorsToPrune > 0)
                anchors.erase(anchors.begin(), anchors.begin() + anchorsToPrune);
            if(slideWindow) {
                // Preserve the oldest state's final solved value before it
                // leaves the window. The persistent archive is immutable.
                for(std::size_t index = 0; index < framesToSlide; ++index)
                    ArchiveState(frames[index].state);
                frames.erase(frames.begin(), frames.begin() + framesToSlide);
                // This interval was folded into Schur; do not reuse it.
                frames.front().input.imu_from_previous.reset();
                marginalized_frames += framesToSlide;
                for(auto it = points.begin(); it != points.end();) {
                    if(!retained_points.count(it->first)) it = points.erase(it);
                    else ++it;
                }
            }
        }
        result.window_states.clear();
        for(const auto& frame : frames) result.window_states.push_back(frame.state);
        result.window_landmarks.clear();
        for(const auto& point : points) {
            if(unobservable_points.count(point.first) ||
               !graph.vertices.count({kPoint, point.first})) continue;
            OptimizedLandmark landmark;
            landmark.landmark_id = point.first;
            landmark.point_odom = point.second;
            result.window_landmarks.push_back(landmark);
        }
        result.state = frames.back().state;
        result.camera_from_odom =
            (result.state.odom_from_body *
             config.calibration.mTbc.cast<double>()).inverse();
        result.local_valid = StateFinite(result.state) &&
            result.camera_from_odom.matrix().allFinite();
        result.rejected_map_anchors = rejected_map_anchors;
        result.marginalized_frames = marginalized_frames;
        result.prior_dimension = prior.hessian.rows(); result.prior_measurements = prior.sources.size();
        result.track_prior_factors = track_priors.size();
        result.track_prior_measurements = 0;
        for(const auto& track : track_priors)
            result.track_prior_measurements += track.second->prior.sources.size();
        if(include_history) FillHistoryResult(&result);
        else ClearHistoryResult(&result);
        return result.local_valid;
    }
};

MapVioBackend::MapVioBackend(const Config& config) : mImpl(new Impl(config)) {}
MapVioBackend::~MapVioBackend() = default;
bool MapVioBackend::Process(const FrameInput& input, Result* output,
                            std::string* error, bool include_history) {
    if(!output) { if(error) *error = "missing VIO output destination"; return false; }
    if(!mImpl->Validate(input, error)) return false;
    std::unique_ptr<Impl> candidate(new Impl(*mImpl));
    candidate->live_graph = std::move(mImpl->live_graph);
    candidate->result = Result();
    try {
        if(!candidate->Append(input, error)) return false;
        ++candidate->frames_since_solve;
        const auto& config = candidate->config;
        const bool startup = !input.inertial_initialization_complete ||
            candidate->frames.size() <= config.startup_minimum_mature_frames ||
            (config.control_startup_steps && (mImpl->result.startup_control_active ||
                input.local_observations.size() < 8));
        if(startup || candidate->result.map_anchor_accepted ||
           candidate->frames_since_solve >= config.solve_interval) {
            const auto start = std::chrono::steady_clock::now();
            if(!candidate->Solve(error, include_history)) return false;
            candidate->result.solve_time_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            candidate->frames_since_solve = 0;
        } else {
            // Native Tracker state is only an initialization here. Its pixels
            // and raw IMU stay queued; no exported state becomes a new factor.
            candidate->frames.back().state = input.initial_state;
            candidate->result.state = input.initial_state;
            candidate->result.camera_from_odom = (input.initial_state.odom_from_body *
                config.calibration.mTbc.cast<double>()).inverse();
            candidate->result.local_valid = true;
            candidate->result.pending_frames = candidate->frames_since_solve;
            candidate->result.marginalized_frames = candidate->marginalized_frames;
            candidate->result.prior_dimension = candidate->prior.hessian.rows();
            candidate->result.prior_measurements = candidate->prior.sources.size();
            candidate->result.map_alignment_valid = candidate->map_alignment_valid;
            candidate->result.odom_from_map = candidate->odom_from_map;
            candidate->result.map_source_id = candidate->map_source_id;
            if(include_history) candidate->FillHistoryResult(&candidate->result);
            else candidate->ClearHistoryResult(&candidate->result);
        }
    } catch(const std::exception& exception) {
        if(error) *error = std::string("VIO candidate rejected: ") + exception.what(); return false;
    }
    *output = candidate->result; mImpl.swap(candidate);
    if(error) error->clear(); return true;
}
bool MapVioBackend::Flush(Result* output, std::string* error, bool include_history) {
    if(!output || mImpl->frames.empty()) {
        if(error) *error = "no queued VIO segment to flush";
        return false;
    }
    if(mImpl->frames_since_solve == 0) {
        if(error) error->clear();
        return Snapshot(output, include_history);
    }
    std::unique_ptr<Impl> candidate(new Impl(*mImpl));
    candidate->live_graph = std::move(mImpl->live_graph);
    try {
        const auto start = std::chrono::steady_clock::now();
        if(!candidate->Solve(error, include_history)) return false;
        candidate->result.solve_time_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    } catch(const std::exception& exception) {
        if(error) *error = std::string("VIO flush rejected: ") + exception.what();
        return false;
    }
    candidate->frames_since_solve = 0;
    *output = candidate->result;
    mImpl.swap(candidate);
    if(error) error->clear();
    return true;
}
bool MapVioBackend::Snapshot(Result* output, bool include_history) const {
    if(!output || mImpl->frames.empty()) return false;
    *output = mImpl->result;
    if(include_history) mImpl->FillHistoryResult(output);
    else mImpl->ClearHistoryResult(output);
    return true;
}
bool MapVioBackend::SetGravity(const Eigen::Vector3d& gravity_odom,
                               std::string* error) {
    if(!mImpl->frames.empty() || mImpl->archived_count != 0) {
        if(error) *error = "gravity can only be set before the segment receives its first frame";
        return false;
    }
    if(!gravity_odom.allFinite() ||
       std::abs(gravity_odom.norm() - IMU::GRAVITY_VALUE) > 0.5) {
        if(error) *error = "gravity must be finite with magnitude within 0.5 m/s^2 of standard gravity";
        return false;
    }
    mImpl->config.gravity_odom = gravity_odom;
    if(error) error->clear();
    return true;
}
bool MapVioBackend::Reseed(const StateVector& states,
    const std::vector<OptimizedLandmark, Eigen::aligned_allocator<OptimizedLandmark>>& landmarks,
    std::string* error) {
    std::unique_ptr<Impl> candidate(new Impl(*mImpl));
    candidate->result = mImpl->result;
    std::set<uint64_t> seen;
    for(const auto& state : states) {
        const auto found = std::find_if(candidate->frames.begin(), candidate->frames.end(),
            [&](const Impl::FrameRecord& frame) { return frame.state.frame_id == state.frame_id; });
        if(!StateFinite(state) || !std::isfinite(state.timestamp) ||
           !seen.insert(state.frame_id).second || found == candidate->frames.end() ||
           std::abs(found->state.timestamp - state.timestamp) > 1e-8) {
            if(error) *error = "invalid same-world VIO re-seed";
            return false;
        }
        found->state = state;
        for(auto& anchor : candidate->anchors)
            if(anchor.frame_id == state.frame_id) anchor.state = state;
    }
    for(const auto& point : landmarks) {
        if(!point.point_odom.allFinite()) {
            if(error) *error = "invalid same-world landmark re-seed";
            return false;
        }
        if(candidate->points.count(point.landmark_id)) candidate->points.at(point.landmark_id) = point.point_odom;
    }
    if(!candidate->frames.empty()) {
        candidate->result.state = candidate->frames.back().state;
        candidate->result.camera_from_odom = (candidate->result.state.odom_from_body *
            candidate->config.calibration.mTbc.cast<double>()).inverse();
        candidate->result.window_states.clear();
        for(const auto& frame : candidate->frames) candidate->result.window_states.push_back(frame.state);
        candidate->result.state_prior_valid = false;
        candidate->frames_since_solve = std::max<std::size_t>(1, candidate->frames_since_solve);
    }
    candidate->live_graph = std::move(mImpl->live_graph);
    mImpl.swap(candidate);
    if(error) error->clear();
    return true;
}
void MapVioBackend::Reset() {
    const Config config = mImpl->config;
    const uint64_t nextSegment = mImpl->segment_id + 1;
    mImpl.reset(new Impl(config, nextSegment));
}
} // namespace ORB_SLAM3
