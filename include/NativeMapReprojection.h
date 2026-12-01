#ifndef DYNAMICMAP_NATIVE_MAP_REPROJECTION_H
#define DYNAMICMAP_NATIVE_MAP_REPROJECTION_H

#include "G2oTypes.h"
#include "GlobalPosePrior.h"
#include "third_party/g2o/g2o/core/sparse_optimizer.h"
#include "third_party/g2o/g2o/types/types_six_dof_expmap.h"
#include "third_party/g2o/g2o/types/types_seven_dof_expmap.h"
#include <map>
#include <memory>

namespace ORB_SLAM3 {
class Map;
class KeyFrame;

// Common physical-mask interface, independent of the native pose parameterization.
class NativeMapPixel {
public:
    virtual ~NativeMapPixel() = default;
    virtual bool isDepthPositive() const = 0;
};

class EdgeNativeMapSE3 final : public g2o::BaseBinaryEdge<2, Eigen::Vector2d,
    g2o::VertexSE3Expmap, g2o::VertexSE3Expmap>, public NativeMapPixel {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point;
    GeometricCamera* camera = nullptr;
    Sophus::SE3d camera_from_primary;
    Eigen::Vector3d CameraPoint() const;
    bool isDepthPositive() const override;
    void computeError() override;
    void linearizeOplus() override;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};

class EdgeNativeMapPose final : public g2o::BaseBinaryEdge<2, Eigen::Vector2d,
    VertexPose, g2o::VertexSE3Expmap>, public NativeMapPixel {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point;
    int camera_index = 0;
    Eigen::Vector3d CameraPoint() const;
    bool isDepthPositive() const override;
    void computeError() override;
    void linearizeOplus() override;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};

class EdgeNativeMapSim3 final : public g2o::BaseBinaryEdge<2, Eigen::Vector2d,
    g2o::VertexSim3Expmap, g2o::VertexSE3Expmap>, public NativeMapPixel {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point;
    GeometricCamera* camera = nullptr;
    Sophus::SE3d camera_from_primary;
    Eigen::Vector3d CameraPoint() const;
    bool isDepthPositive() const override;
    void computeError() override;
    void linearizeOplus() override;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};

class EdgeNativeMap4DoF final : public g2o::BaseBinaryEdge<2, Eigen::Vector2d,
    VertexPose4DoF, g2o::VertexSE3Expmap>, public NativeMapPixel {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point;
    int camera_index = 0;
    Eigen::Vector3d CameraPoint() const;
    bool isDepthPositive() const override;
    void computeError() override;
    void linearizeOplus() override;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};

// Owns no g2o objects: the optimizer owns vertices/edges. Commit only after
// the enclosing native solve validates its stop flag and map snapshot, with
// mMutexMapUpdate held. Delayed GBA stages its relation with the same loop ID.
class NativeMapReprojectionGraph {
public:
    explicit NativeMapReprojectionGraph(g2o::SparseOptimizer& optimizer);
    int Add(g2o::VertexSE3Expmap*, KeyFrame*, const GlobalPosePrior*);
    int Add(VertexPose*, KeyFrame*, const GlobalPosePrior*);
    int Add(g2o::VertexSim3Expmap*, KeyFrame*, const GlobalPosePrior*);
    int Add(VertexPose4DoF*, KeyFrame*, const GlobalPosePrior*);
    bool HasRelations() const { return !relations_.empty(); }
    bool Finite() const;
    bool Commit(unsigned long loop_id = 0, bool delayed = false);
private:
    struct Relation {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Map* map = nullptr;
        std::string source;
        float scale = 1.0f;
        g2o::VertexSE3Expmap* vertex = nullptr;
    };
    Relation* GetRelation(KeyFrame*, const GlobalPosePrior*);
    template<class Edge, class Pose>
    int AddPixels(Pose*, KeyFrame*, const GlobalPosePrior*);
    g2o::SparseOptimizer& optimizer_;
    std::map<Map*, std::unique_ptr<Relation>> relations_;
    int next_vertex_id_ = -1000;
};
} // namespace ORB_SLAM3
#endif
