#include "NativeMapReprojection.h"
#include "MapReprojectionUtils.h"
#include "Map.h"
#include "KeyFrame.h"
#include "third_party/g2o/g2o/core/robust_kernel_impl.h"
#include <cmath>
#include <iostream>

namespace ORB_SLAM3 {
namespace {
Eigen::Matrix<double,3,6> LeftPointJacobian(const Eigen::Vector3d& point) {
    Eigen::Matrix<double,3,6> jacobian;
    jacobian.leftCols<3>() = -Sophus::SO3d::hat(point);
    jacobian.rightCols<3>().setIdentity();
    return jacobian;
}
bool Positive(const Eigen::Vector3d& point) {
    return point.allFinite() && point.z() > 1e-6;
}
template<class Edge>
void SetPixel(Edge* edge, const GlobalMapObservation& observation,
              GeometricCamera* camera, float scale) {
    edge->setMeasurement(observation.pixel.cast<double>());
    GlobalMapObservation represented = observation;
    represented.position_sigma_m = observation.map_position_sigma_m < 0
        ? -1.0f : scale * observation.map_position_sigma_m;
    edge->setInformation(MapReprojectionInformation(represented, camera, edge->CameraPoint()));
    auto* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(std::sqrt(5.991));
    edge->setRobustKernel(kernel);
}
}

Eigen::Vector3d EdgeNativeMapSE3::CameraPoint() const {
    const auto* pose = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    return camera_from_primary * pose->estimate().map(relation->estimate().map(point));
}
bool EdgeNativeMapSE3::isDepthPositive() const { return Positive(CameraPoint()); }
void EdgeNativeMapSE3::computeError() { _error = _measurement - camera->project(CameraPoint()); }
void EdgeNativeMapSE3::linearizeOplus() {
    const auto* pose = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    const Eigen::Vector3d world = relation->estimate().map(point);
    const Eigen::Vector3d primary = pose->estimate().map(world);
    const Eigen::Matrix<double,2,3> J = -camera->projectJac(CameraPoint()) * camera_from_primary.rotationMatrix();
    _jacobianOplusXi = J * LeftPointJacobian(primary);
    _jacobianOplusXj = J * pose->estimate().rotation().toRotationMatrix() * LeftPointJacobian(world);
    if(pose->fixed()) _jacobianOplusXi.setZero();
    if(relation->fixed()) _jacobianOplusXj.setZero();
}

Eigen::Vector3d EdgeNativeMapPose::CameraPoint() const {
    const auto& pose = static_cast<const VertexPose*>(_vertices[0])->estimate();
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    return pose.Rcw[camera_index] * relation->estimate().map(point) + pose.tcw[camera_index];
}
bool EdgeNativeMapPose::isDepthPositive() const { return Positive(CameraPoint()); }
void EdgeNativeMapPose::computeError() {
    const auto& pose = static_cast<const VertexPose*>(_vertices[0])->estimate();
    _error = _measurement - pose.pCamera[camera_index]->project(CameraPoint());
}
void EdgeNativeMapPose::linearizeOplus() {
    const auto* vertex = static_cast<const VertexPose*>(_vertices[0]);
    const auto& pose = vertex->estimate();
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    const Eigen::Vector3d world = relation->estimate().map(point);
    const Eigen::Vector3d body = pose.Rwb.transpose() * (world - pose.twb);
    const Eigen::Matrix<double,2,3> J = -pose.pCamera[camera_index]->projectJac(CameraPoint());
    Eigen::Matrix<double,3,6> bodyJ;
    bodyJ.leftCols<3>() = Sophus::SO3d::hat(body);
    bodyJ.rightCols<3>() = -Eigen::Matrix3d::Identity();
    _jacobianOplusXi = J * pose.Rcb[camera_index] * bodyJ;
    _jacobianOplusXj = J * pose.Rcw[camera_index] * LeftPointJacobian(world);
    if(vertex->fixed()) _jacobianOplusXi.setZero();
    if(relation->fixed()) _jacobianOplusXj.setZero();
}

Eigen::Vector3d EdgeNativeMapSim3::CameraPoint() const {
    const auto* pose = static_cast<const g2o::VertexSim3Expmap*>(_vertices[0]);
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    return camera_from_primary * pose->estimate().map(relation->estimate().map(point));
}
bool EdgeNativeMapSim3::isDepthPositive() const { return Positive(CameraPoint()); }
void EdgeNativeMapSim3::computeError() { _error = _measurement - camera->project(CameraPoint()); }
void EdgeNativeMapSim3::linearizeOplus() {
    const auto* pose = static_cast<const g2o::VertexSim3Expmap*>(_vertices[0]);
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    const Eigen::Vector3d world = relation->estimate().map(point);
    const Eigen::Vector3d primary = pose->estimate().map(world);
    const Eigen::Matrix<double,2,3> J = -camera->projectJac(CameraPoint()) * camera_from_primary.rotationMatrix();
    _jacobianOplusXi.leftCols<6>() = J * LeftPointJacobian(primary);
    _jacobianOplusXi.col(6) = pose->_fix_scale ? Eigen::Vector2d::Zero().eval() : (J * primary).eval();
    _jacobianOplusXj = J * pose->estimate().scale() *
        pose->estimate().rotation().toRotationMatrix() * LeftPointJacobian(world);
    if(pose->fixed()) _jacobianOplusXi.setZero();
    if(relation->fixed()) _jacobianOplusXj.setZero();
}

Eigen::Vector3d EdgeNativeMap4DoF::CameraPoint() const {
    const auto& pose = static_cast<const VertexPose4DoF*>(_vertices[0])->estimate();
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    return pose.Rcw[camera_index] * relation->estimate().map(point) + pose.tcw[camera_index];
}
bool EdgeNativeMap4DoF::isDepthPositive() const { return Positive(CameraPoint()); }
void EdgeNativeMap4DoF::computeError() {
    const auto& pose = static_cast<const VertexPose4DoF*>(_vertices[0])->estimate();
    _error = _measurement - pose.pCamera[camera_index]->project(CameraPoint());
}
void EdgeNativeMap4DoF::linearizeOplus() {
    auto* vertex = static_cast<VertexPose4DoF*>(_vertices[0]);
    const auto* relation = static_cast<const g2o::VertexSE3Expmap*>(_vertices[1]);
    if(vertex->fixed()) _jacobianOplusXi.setZero();
    else for(int axis = 0; axis < 4; ++axis) {
        Eigen::Matrix<double,4,1> delta = Eigen::Matrix<double,4,1>::Zero();
        delta[axis] = 1e-6;
        vertex->push(); vertex->oplus(delta.data()); computeError();
        const Eigen::Vector2d positive = _error; vertex->pop();
        delta[axis] = -1e-6;
        vertex->push(); vertex->oplus(delta.data()); computeError();
        _jacobianOplusXi.col(axis) = (positive - _error) / 2e-6; vertex->pop();
    }
    const auto& pose = vertex->estimate();
    const Eigen::Vector3d world = relation->estimate().map(point);
    _jacobianOplusXj = -pose.pCamera[camera_index]->projectJac(CameraPoint()) *
        pose.Rcw[camera_index] * LeftPointJacobian(world);
    if(relation->fixed()) _jacobianOplusXj.setZero();
    computeError();
}

NativeMapReprojectionGraph::NativeMapReprojectionGraph(g2o::SparseOptimizer& optimizer)
    : optimizer_(optimizer) {}

NativeMapReprojectionGraph::Relation* NativeMapReprojectionGraph::GetRelation(
    KeyFrame* keyframe, const GlobalPosePrior* prior) {
    if(!keyframe || !prior || !prior->HasRawMapObservations()) return nullptr;
    Map* map = keyframe->GetMap();
    // Original monocular IMU initialization owns the metric scale/gravity.
    if(!map || (map->IsInertial() && !map->isImuInitialized())) return nullptr;
    auto found = relations_.find(map);
    if(found != relations_.end())
        return found->second->source == prior->observation_source_id ? found->second.get() : nullptr;
    Sophus::SE3f worldFromMap = prior->observation_world_from_map;
    float scale = prior->observation_world_scale;
    if(!map->GetMapReprojectionAlignment(prior->observation_source_id, &worldFromMap, &scale) &&
       prior->observation_camera_from_map_known) {
        worldFromMap = keyframe->GetPoseInverse() * prior->observation_camera_from_map;
        scale = 1.0f;
    }
    // The persistent XYZ are metric. BA1/BA2 may have rescaled a provisional
    // native world; the joint model must restore a metric SE3 relation rather
    // than preserve that provisional scale as an extra map degree of freedom.
    if(map->IsInertial() && map->isImuInitialized()) scale = 1.0f;
    std::unique_ptr<Relation> relation(new Relation);
    relation->map = map; relation->source = prior->observation_source_id; relation->scale = scale;
    relation->vertex = new g2o::VertexSE3Expmap;
    while(optimizer_.vertex(next_vertex_id_)) --next_vertex_id_;
    relation->vertex->setId(next_vertex_id_--);
    relation->vertex->setEstimate(g2o::SE3Quat(worldFromMap.unit_quaternion().cast<double>(),
                                           worldFromMap.translation().cast<double>()));
    relation->vertex->setFixed(false);
    if(!optimizer_.addVertex(relation->vertex)) { delete relation->vertex; return nullptr; }
    Relation* output = relation.get(); relations_.emplace(map, std::move(relation)); return output;
}

void ConfigureCamera(EdgeNativeMapSE3*, int, GeometricCamera*, KeyFrame*);
void ConfigureCamera(EdgeNativeMapSim3*, int, GeometricCamera*, KeyFrame*);
void ConfigureCamera(EdgeNativeMapPose*, int, GeometricCamera*, KeyFrame*);
void ConfigureCamera(EdgeNativeMap4DoF*, int, GeometricCamera*, KeyFrame*);

template<class Edge, class Pose>
int NativeMapReprojectionGraph::AddPixels(Pose* pose, KeyFrame* keyframe, const GlobalPosePrior* prior) {
    Relation* relation = GetRelation(keyframe, prior);
    if(!pose || !relation) return 0;
    int count = 0;
    for(const auto& observation : prior->observations) {
        GeometricCamera* camera = observation.camera_index == 0 ? keyframe->mpCamera : keyframe->mpCamera2;
        if(!camera || !observation.IsFinite()) continue;
        auto* edge = new Edge;
        edge->point = relation->scale * observation.map_point.cast<double>();
        edge->setVertex(0, pose); edge->setVertex(1, relation->vertex);
        // Pose and 4DoF edges use the IMU camera array; SE3/Sim3 use a camera
        // plus its extrinsic relative to the primary camera.
        ConfigureCamera(edge, observation.camera_index, camera, keyframe);
        SetPixel(edge, observation, camera, relation->scale);
        if(optimizer_.addEdge(edge)) ++count; else delete edge;
    }
    return count;
}

void ConfigureCamera(EdgeNativeMapSE3* edge, int index, GeometricCamera* camera, KeyFrame* keyframe) {
    edge->camera = camera;
    if(index == 1) edge->camera_from_primary = keyframe->GetRelativePoseTrl().cast<double>();
}
void ConfigureCamera(EdgeNativeMapSim3* edge, int index, GeometricCamera* camera, KeyFrame* keyframe) {
    edge->camera = camera;
    if(index == 1) edge->camera_from_primary = keyframe->GetRelativePoseTrl().cast<double>();
}
void ConfigureCamera(EdgeNativeMapPose* edge, int index, GeometricCamera*, KeyFrame*) { edge->camera_index = index; }
void ConfigureCamera(EdgeNativeMap4DoF* edge, int index, GeometricCamera*, KeyFrame*) { edge->camera_index = index; }

int NativeMapReprojectionGraph::Add(g2o::VertexSE3Expmap* pose, KeyFrame* keyframe, const GlobalPosePrior* prior) {
    return AddPixels<EdgeNativeMapSE3>(pose, keyframe, prior);
}
int NativeMapReprojectionGraph::Add(VertexPose* pose, KeyFrame* keyframe, const GlobalPosePrior* prior) {
    return AddPixels<EdgeNativeMapPose>(pose, keyframe, prior);
}
int NativeMapReprojectionGraph::Add(g2o::VertexSim3Expmap* pose, KeyFrame* keyframe, const GlobalPosePrior* prior) {
    return AddPixels<EdgeNativeMapSim3>(pose, keyframe, prior);
}
int NativeMapReprojectionGraph::Add(VertexPose4DoF* pose, KeyFrame* keyframe, const GlobalPosePrior* prior) {
    return AddPixels<EdgeNativeMap4DoF>(pose, keyframe, prior);
}

bool NativeMapReprojectionGraph::Finite() const {
    for(const auto& entry : relations_)
        if(!entry.second->vertex->estimate().to_homogeneous_matrix().allFinite() ||
           !std::isfinite(entry.second->scale) || entry.second->scale <= 0) return false;
    return true;
}
bool NativeMapReprojectionGraph::Commit(unsigned long loop_id, bool delayed) {
    if(!Finite()) return false;
    for(const auto& entry : relations_) {
        const Relation& relation = *entry.second;
        const auto estimate = relation.vertex->estimate();
        const Sophus::SE3f transform(estimate.rotation().cast<float>(), estimate.translation().cast<float>());
        if(delayed) relation.map->StageMapReprojectionAlignment(loop_id, relation.source, transform, relation.scale);
        else if(!relation.map->CommitMapReprojectionAlignment(relation.source, transform, relation.scale)) return false;
    }
    return true;
}
} // namespace ORB_SLAM3
