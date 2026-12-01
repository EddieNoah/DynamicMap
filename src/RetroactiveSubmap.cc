#include "RetroactiveSubmap.h"
#include "VisualLocalizer.h"
#include "VisualKeyframeIndex.h"

#include <opencv2/core.hpp>
#include "sophus/sim3.hpp"

#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>

namespace ORB_SLAM3 {
namespace {

const float kPi = 3.14159265358979323846f;

bool FiniteVector(const Eigen::Vector3f& v) {
    return v.allFinite();
}

bool ValidDescriptor(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() >= 16 && descriptor.rows == 1;
}

cv::Mat PrimaryDescriptor(const VisualFeature& feature) {
    if (ValidDescriptor(feature.descriptor)) return feature.descriptor;
    for (const cv::Mat& descriptor : feature.descriptors) {
        if (ValidDescriptor(descriptor)) return descriptor;
    }
    return cv::Mat();
}

struct PointRecord {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    cv::Mat descriptor;
    uint64_t track_id = kInvalidVisualTrackId;
};
using PointVector = std::vector<PointRecord,
                                Eigen::aligned_allocator<PointRecord>>;

struct Match {
    int source = -1;
    int target = -1;
    int descriptor_distance = 0;
};
using MatchVector = std::vector<Match>;

struct Fit {
    bool valid = false;
    RetroactiveSimilarity transform;
    MatchVector inliers;
    float rmse = std::numeric_limits<float>::infinity();
    float span = 0.0f;
};

struct SegmentData {
    RetroactiveSegmentInfo info;
    PointVector points;
    // A metric initialization still permits a bounded scale correction when
    // independent map measurements pass the stricter metric audit.
    bool metric_ready = false;
};

struct Edge {
    int first = -1;
    int second = -1;
    // Maps first-segment coordinates into second-segment coordinates.
    RetroactiveSimilarity first_to_second;
    std::size_t inliers = 0;
    float rmse = std::numeric_limits<float>::infinity();
    float span = 0.0f;
};

using Sim3d = Sophus::Sim3<double>;
using Vector7d = Eigen::Matrix<double, 7, 1>;

Sim3d ToSim3(const RetroactiveSimilarity& transform) {
    return Sim3d(
        Sophus::RxSO3<double>(static_cast<double>(transform.scale),
                              transform.rotation.cast<double>()),
        transform.translation.cast<double>());
}

RetroactiveSimilarity FromSim3(const Sim3d& transform) {
    RetroactiveSimilarity output;
    output.scale = static_cast<float>(transform.scale());
    output.rotation = transform.rotationMatrix().cast<float>();
    output.translation = transform.translation().cast<float>();
    return output;
}

Vector7d Sim3Residual(const Sim3d& estimate,
                      const Sim3d& measurement) {
    return (measurement.inverse() * estimate).log();
}

struct SegmentAnchorConstraint {
    int segment = -1;
    RetroactiveSimilarity map_from_segment;
    float weight = 1.0f;
};

struct SegmentGraphRefinementResult {
    bool applied = false;
    int iterations = 0;
    std::size_t nodes = 0;
    std::size_t edges = 0;
    std::size_t anchors = 0;
    double residual_before = 0.0;
    double residual_after = 0.0;
    double anchor_residual_before = 0.0;
    double anchor_residual_after = 0.0;
};

// Refine the transforms of every segment that is connected to an absolute
// anchor.  The graph uses Sim(3) residuals so a monocular local segment can
// carry a scale correction, while one anchored node per connected component
// fixes the otherwise unobservable global gauge.  Numeric Jacobians keep the
// implementation independent of g2o's vertex/edge ownership rules; these
// graphs are small because their nodes are coordinate segments rather than
// individual image frames.
SegmentGraphRefinementResult RefineSegmentGraph(
    const RetroactiveSubmapConfig& config,
    const std::vector<Edge>& edges,
    const std::vector<SegmentAnchorConstraint>& anchors,
    const std::vector<bool>& resolved,
    std::vector<RetroactiveSimilarity>* transforms) {
    SegmentGraphRefinementResult result;
    if (!transforms || !config.global_pose_graph_refinement ||
        config.global_pose_graph_iterations <= 0 || transforms->empty()) {
        return result;
    }

    const std::size_t nodeCount = transforms->size();
    std::vector<Sim3d> estimates(nodeCount);
    for (std::size_t i = 0; i < nodeCount; ++i) {
        if (!resolved[i] || !(*transforms)[i].IsFinite()) continue;
        estimates[i] = ToSim3((*transforms)[i]);
    }
    const std::vector<Sim3d> initialEstimates = estimates;

    std::vector<std::size_t> usableEdges;
    usableEdges.reserve(edges.size());
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const Edge& edge = edges[i];
        if (edge.first >= 0 && edge.second >= 0 &&
            edge.first < static_cast<int>(nodeCount) &&
            edge.second < static_cast<int>(nodeCount) &&
            resolved[edge.first] && resolved[edge.second]) {
            usableEdges.push_back(i);
        }
    }

    std::vector<SegmentAnchorConstraint> usableAnchors;
    usableAnchors.reserve(anchors.size());
    for (const SegmentAnchorConstraint& anchor : anchors) {
        if (anchor.segment < 0 ||
            anchor.segment >= static_cast<int>(nodeCount) ||
            !resolved[anchor.segment] ||
            !anchor.map_from_segment.IsFinite()) {
            continue;
        }
        usableAnchors.push_back(anchor);
    }
    if (usableAnchors.empty() ||
        (usableEdges.empty() && usableAnchors.size() < 2)) {
        return result;
    }

    // Union the resolved edge graph so each connected component gets one
    // fixed anchored node. Other anchors remain active constraints and can
    // pull the component into a globally consistent compromise.
    std::vector<int> parent(nodeCount, -1);
    const auto Find = [&](auto&& self, int value) -> int {
        if (parent[value] == value) return value;
        parent[value] = self(self, parent[value]);
        return parent[value];
    };
    const auto Unite = [&](int left, int right) {
        const int a = Find(Find, left);
        const int b = Find(Find, right);
        if (a != b) parent[b] = a;
    };
    for (std::size_t i = 0; i < nodeCount; ++i) {
        if (resolved[i]) parent[i] = static_cast<int>(i);
    }
    for (const std::size_t edgeIndex : usableEdges) {
        Unite(edges[edgeIndex].first, edges[edgeIndex].second);
    }

    std::map<int, int> fixedByComponent;
    for (const SegmentAnchorConstraint& anchor : usableAnchors) {
        const int root = Find(Find, anchor.segment);
        if (fixedByComponent.find(root) == fixedByComponent.end()) {
            fixedByComponent[root] = anchor.segment;
        }
    }
    std::vector<int> variableIndex(nodeCount, -1);
    std::size_t variableCount = 0;
    for (std::size_t i = 0; i < nodeCount; ++i) {
        if (!resolved[i]) continue;
        const int root = Find(Find, static_cast<int>(i));
        const auto fixed = fixedByComponent.find(root);
        if (fixed != fixedByComponent.end() &&
            fixed->second == static_cast<int>(i)) {
            continue;
        }
        variableIndex[i] = static_cast<int>(variableCount++);
    }
    if (variableCount == 0) return result;

    const double huberDelta = std::max(
        0.05, static_cast<double>(config.global_pose_graph_huber_delta));
    const double epsilon = 1e-6;
    const int iterations = std::max(1, std::min(30,
        config.global_pose_graph_iterations));
    const auto EdgeWeight = [&](const Edge& edge) {
        // RANSAC support controls confidence, but it must not turn a single
        // noisy cycle into an effectively hard constraint.  The previous
        // unbounded inlier/rmse ratio could overpower the propagated pose by
        // two orders of magnitude on long TorWIC segments.
        const double support = std::min(3.0, std::sqrt(std::max(
            1.0, static_cast<double>(edge.inliers) / 6.0)));
        const double residual = std::max(0.03,
            static_cast<double>(edge.rmse));
        const double quality = 0.10 / (0.10 + residual);
        return std::max(0.0, static_cast<double>(
            config.global_pose_graph_edge_weight)) * support * quality;
    };
    const auto AnchorWeight = [&](const SegmentAnchorConstraint& anchor) {
        return std::max(0.0, static_cast<double>(
            config.global_pose_graph_anchor_weight)) *
            std::max(0.01, static_cast<double>(anchor.weight));
    };

    const auto RobustWeight = [&](double norm) {
        return norm <= huberDelta || norm <= 1e-12
            ? 1.0 : huberDelta / norm;
    };

    auto AddResidual = [&](const Vector7d& residual,
                           const std::vector<std::pair<int,
                               Eigen::Matrix<double, 7, 7>>>& jacobians,
                           double baseWeight,
                           Eigen::MatrixXd* normal,
                           Eigen::VectorXd* gradient) {
        if (baseWeight <= 0.0 || !residual.allFinite()) return;
        const double weight = baseWeight * RobustWeight(residual.norm());
        for (const auto& left : jacobians) {
            if (left.first < 0) continue;
            const int row = 7 * left.first;
            const Eigen::Matrix<double, 7, 7>& Ji = left.second;
            gradient->segment<7>(row).noalias() +=
                weight * Ji.transpose() * residual;
            for (const auto& right : jacobians) {
                if (right.first < 0) continue;
                const int column = 7 * right.first;
                normal->block<7, 7>(row, column).noalias() +=
                    weight * Ji.transpose() * right.second;
            }
        }
    };

    auto ComputeResidualTotals = [&](double* total,
                                     double* anchorTotal) {
        double edgeSum = 0.0;
        std::size_t edgeCount = 0;
        double anchorSum = 0.0;
        std::size_t anchorCount = 0;
        for (const std::size_t edgeIndex : usableEdges) {
            const Edge& edge = edges[edgeIndex];
            const Sim3d edgeTransform = ToSim3(edge.first_to_second);
            const Sim3d predicted = estimates[edge.first] *
                edgeTransform.inverse();
            const Vector7d residual =
                (estimates[edge.second].inverse() * predicted).log();
            if (!residual.allFinite()) continue;
            edgeSum += residual.squaredNorm();
            ++edgeCount;
        }
        for (const SegmentAnchorConstraint& anchor : usableAnchors) {
            const Vector7d residual = Sim3Residual(
                estimates[anchor.segment], ToSim3(anchor.map_from_segment));
            if (!residual.allFinite()) continue;
            anchorSum += residual.squaredNorm();
            ++anchorCount;
        }
        if (total) *total = edgeCount > 0
            ? std::sqrt(edgeSum / static_cast<double>(edgeCount)) : 0.0;
        if (anchorTotal) *anchorTotal = anchorCount > 0
            ? std::sqrt(anchorSum / static_cast<double>(anchorCount)) : 0.0;
    };

    // Use the same robust objective as the IRLS normal equations for the
    // accept/reject decision.  The diagnostic edge/anchor RMSE above is
    // intentionally kept unweighted, but it is not sufficient to decide
    // whether moving a propagated segment is worthwhile: the optimizer also
    // pays anchor and initial-propagation costs.
    const auto HuberCost = [&](double norm) {
        if (norm <= huberDelta) return 0.5 * norm * norm;
        return huberDelta * (norm - 0.5 * huberDelta);
    };
    const auto ComputeObjective = [&]() {
        double objective = 0.0;
        const auto AddCost = [&](const Vector7d& residual,
                                 double baseWeight) {
            if (baseWeight <= 0.0 || !residual.allFinite()) return;
            objective += baseWeight * HuberCost(residual.norm());
        };
        for (const std::size_t edgeIndex : usableEdges) {
            const Edge& edge = edges[edgeIndex];
            const Sim3d measurement = ToSim3(edge.first_to_second);
            const Sim3d predicted = estimates[edge.first] *
                measurement.inverse();
            AddCost((estimates[edge.second].inverse() * predicted).log(),
                    EdgeWeight(edge));
        }
        for (const SegmentAnchorConstraint& anchor : usableAnchors) {
            AddCost(Sim3Residual(estimates[anchor.segment],
                                 ToSim3(anchor.map_from_segment)),
                    AnchorWeight(anchor));
        }
        const double initialWeight = std::max(0.0, static_cast<double>(
            config.global_pose_graph_initial_weight));
        if (initialWeight > 0.0) {
            for (std::size_t node = 0; node < nodeCount; ++node) {
                if (variableIndex[node] < 0) continue;
                AddCost(Sim3Residual(estimates[node], initialEstimates[node]),
                        initialWeight);
            }
        }
        return objective;
    };

    const double objectiveBefore = ComputeObjective();
    double before = 0.0;
    double anchorBefore = 0.0;
    ComputeResidualTotals(&before, &anchorBefore);
    result.nodes = variableCount + fixedByComponent.size();
    result.edges = usableEdges.size();
    result.anchors = usableAnchors.size();
    result.residual_before = before;
    result.anchor_residual_before = anchorBefore;

    for (int iteration = 0; iteration < iterations; ++iteration) {
        const int dimensions = 7 * static_cast<int>(variableCount);
        Eigen::MatrixXd normal = Eigen::MatrixXd::Zero(dimensions, dimensions);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimensions);

        for (const SegmentAnchorConstraint& anchor : usableAnchors) {
            const int index = variableIndex[anchor.segment];
            if (index < 0) continue;
            const Sim3d measurement = ToSim3(anchor.map_from_segment);
            const Vector7d residual = Sim3Residual(
                estimates[anchor.segment], measurement);
            Eigen::Matrix<double, 7, 7> jacobian;
            for (int axis = 0; axis < 7; ++axis) {
                Vector7d delta = Vector7d::Zero();
                delta(axis) = epsilon;
                const Sim3d perturbed = Sim3d::exp(delta) *
                    estimates[anchor.segment];
                jacobian.col(axis) = (Sim3Residual(perturbed, measurement) -
                                      residual) / epsilon;
            }
            AddResidual(residual, {{index, jacobian}}, AnchorWeight(anchor),
                        &normal, &gradient);
        }

        for (const std::size_t edgeIndex : usableEdges) {
            const Edge& edge = edges[edgeIndex];
            const Sim3d measurement = ToSim3(edge.first_to_second);
            const Sim3d predicted = estimates[edge.first] *
                measurement.inverse();
            const Vector7d residual =
                (estimates[edge.second].inverse() * predicted).log();
            std::vector<std::pair<int, Eigen::Matrix<double, 7, 7>>> jacobians;
            jacobians.reserve(2);
            const int firstIndex = variableIndex[edge.first];
            const int secondIndex = variableIndex[edge.second];
            Eigen::Matrix<double, 7, 7> firstJacobian =
                Eigen::Matrix<double, 7, 7>::Zero();
            Eigen::Matrix<double, 7, 7> secondJacobian =
                Eigen::Matrix<double, 7, 7>::Zero();
            for (int axis = 0; axis < 7; ++axis) {
                Vector7d delta = Vector7d::Zero();
                delta(axis) = epsilon;
                if (firstIndex >= 0) {
                    const Sim3d perturbed = Sim3d::exp(delta) *
                        estimates[edge.first];
                    const Sim3d perturbedPredicted = perturbed *
                        measurement.inverse();
                    firstJacobian.col(axis) = (
                        (estimates[edge.second].inverse() *
                         perturbedPredicted).log() - residual) / epsilon;
                }
                if (secondIndex >= 0) {
                    const Sim3d perturbed = Sim3d::exp(delta) *
                        estimates[edge.second];
                    secondJacobian.col(axis) = (
                        (perturbed.inverse() * predicted).log() - residual) /
                        epsilon;
                }
            }
            if (firstIndex >= 0) jacobians.push_back({firstIndex,
                                                       firstJacobian});
            if (secondIndex >= 0) jacobians.push_back({secondIndex,
                                                        secondJacobian});
            AddResidual(residual, jacobians, EdgeWeight(edge), &normal,
                        &gradient);
        }

        // Retain the already validated path-propagation solution as a soft
        // unary factor on every movable segment. This is the local SLAM/IMU
        // information that is otherwise absent from this compact segment
        // graph, and it keeps a one-anchor component from exploiting noisy
        // visual cycles to change its global placement arbitrarily.
        const double initialWeight = std::max(0.0, static_cast<double>(
            config.global_pose_graph_initial_weight));
        if (initialWeight > 0.0) {
            for (std::size_t node = 0; node < nodeCount; ++node) {
                const int index = variableIndex[node];
                if (index < 0) continue;
                const Vector7d residual = Sim3Residual(
                    estimates[node], initialEstimates[node]);
                Eigen::Matrix<double, 7, 7> jacobian;
                for (int axis = 0; axis < 7; ++axis) {
                    Vector7d delta = Vector7d::Zero();
                    delta(axis) = epsilon;
                    const Sim3d perturbed = Sim3d::exp(delta) *
                        estimates[node];
                    jacobian.col(axis) = (Sim3Residual(
                        perturbed, initialEstimates[node]) - residual) /
                        epsilon;
                }
                AddResidual(residual, {{index, jacobian}}, initialWeight,
                            &normal, &gradient);
            }
        }

        normal.diagonal().array() += 1e-8;
        const Eigen::VectorXd update = -normal.ldlt().solve(gradient);
        if (!update.allFinite()) break;
        double updateNorm = 0.0;
        for (std::size_t node = 0; node < nodeCount; ++node) {
            const int index = variableIndex[node];
            if (index < 0) continue;
            const Vector7d delta = update.segment<7>(7 * index);
            estimates[node] = Sim3d::exp(delta) * estimates[node];
            updateNorm += delta.squaredNorm();
        }
        result.iterations = iteration + 1;
        if (std::sqrt(updateNorm) < 1e-7) break;
    }

    double after = 0.0;
    double anchorAfter = 0.0;
    ComputeResidualTotals(&after, &anchorAfter);
    result.residual_after = after;
    result.anchor_residual_after = anchorAfter;

    // A posterior refinement must improve the complete robust graph objective.
    // If numerical conditioning or a weak edge makes the result worse after
    // accounting for anchors and the validated propagation prior, retain the
    // deterministic anchored propagation result instead.
    const double objectiveAfter = ComputeObjective();
    bool correctionWithinLimits = true;
    const double maxTranslationCorrection = std::max(0.0, static_cast<double>(
        config.global_pose_graph_max_translation_correction_m));
    const double maxRotationCorrectionRad = std::max(0.0,
        static_cast<double>(config.global_pose_graph_max_rotation_correction_deg)) *
        static_cast<double>(kPi) / 180.0;
    const double maxLogScaleCorrection = std::max(0.0, static_cast<double>(
        config.global_pose_graph_max_log_scale_correction));
    for (std::size_t node = 0; node < nodeCount; ++node) {
        if (variableIndex[node] < 0) continue;
        const Sim3d correction = estimates[node] * initialEstimates[node].inverse();
        const Eigen::Matrix3d rotation = correction.rotationMatrix();
        const double cosine = std::max(-1.0, std::min(1.0,
            (rotation.trace() - 1.0) * 0.5));
        const double rotationCorrection = std::acos(cosine);
        const double translationCorrection = correction.translation().norm();
        const double scaleCorrection = std::abs(std::log(std::max(
            1e-12, correction.scale())));
        const double refinedScale = estimates[node].scale();
        if (!std::isfinite(translationCorrection) ||
            !std::isfinite(rotationCorrection) ||
            !std::isfinite(scaleCorrection) ||
            !std::isfinite(refinedScale) ||
            refinedScale < static_cast<double>(config.minimum_scale) ||
            refinedScale > static_cast<double>(config.maximum_scale) ||
            translationCorrection > maxTranslationCorrection ||
            rotationCorrection > maxRotationCorrectionRad ||
            scaleCorrection > maxLogScaleCorrection) {
            correctionWithinLimits = false;
            break;
        }
    }
    const bool improved = correctionWithinLimits &&
        std::isfinite(objectiveAfter) &&
        std::isfinite(objectiveBefore) &&
        objectiveAfter < objectiveBefore - 1e-9;
    if (!improved) {
        result.residual_after = before;
        result.anchor_residual_after = anchorBefore;
        return result;
    }
    for (std::size_t i = 0; i < nodeCount; ++i) {
        if (!resolved[i]) continue;
        const RetroactiveSimilarity refined = FromSim3(estimates[i]);
        if (!refined.IsFinite() || refined.scale < config.minimum_scale ||
            refined.scale > config.maximum_scale) {
            result.residual_after = before;
            result.anchor_residual_after = anchorBefore;
            return result;
        }
        (*transforms)[i] = refined;
    }
    result.applied = true;
    return result;
}

struct FrameMotionGraphRefinementResult {
    bool applied = false;
    int iterations = 0;
    std::size_t nodes = 0;
    std::size_t edges = 0;
    std::size_t anchors = 0;
    std::size_t windows = 0;
    std::size_t windows_applied = 0;
    std::size_t windows_rejected = 0;
    std::size_t supported_nodes = 0;
    double rmse_before = 0.0;
    double rmse_after = 0.0;
};

struct FrameMotionEdge {
    int first = -1;
    int second = -1;
    Sophus::SE3d relative_from_previous;
};

using Vector6d = Eigen::Matrix<double, 6, 1>;

bool IsFiniteTransform(const Sophus::SE3f& transform);

Vector6d FrameAbsoluteResidual(const Sophus::SE3d& estimate,
                               const Sophus::SE3d& measurement) {
    return (measurement.inverse() * estimate).log();
}

Vector6d FrameRelativeResidual(const Sophus::SE3d& previous,
                               const Sophus::SE3d& current,
                               const Sophus::SE3d& measurement) {
    return (measurement.inverse() * current * previous.inverse()).log();
}

double FrameRotationAngle(const Sophus::SE3d& transform) {
    const Eigen::Matrix3d rotation = transform.so3().matrix();
    const double cosine = std::max(-1.0, std::min(1.0,
        (rotation.trace() - 1.0) * 0.5));
    return std::acos(cosine);
}

bool FrameAnchorMeasurement(const ExplorationSubmapFrame& frame,
                            const RetroactiveFramePose& pose) {
    if (pose.stable_anchor) return true;
    // Exact PnP frames remain useful for trajectory recovery, but only the
    // segment-consensus subset is strong enough to constrain this graph.
    return pose.historical_pnp_consensus;
}

bool MapFromLocalForRefinedPose(const ExplorationSubmapFrame& frame,
                                const RetroactiveFramePose& original,
                                const Sophus::SE3f& cameraFromMap,
                                RetroactiveSimilarity* output) {
    if (!output || !frame.pose_valid ||
        !IsFiniteTransform(frame.camera_from_local) ||
        !IsFiniteTransform(cameraFromMap) || !original.map_from_local.IsFinite() ||
        original.map_from_local.scale <= 1e-6f) {
        return false;
    }
    const Eigen::Matrix3f localFromCamera =
        frame.camera_from_local.rotationMatrix();
    const Eigen::Vector3f localCameraTranslation =
        frame.camera_from_local.translation();
    const Eigen::Matrix3f cameraFromMapRotation =
        cameraFromMap.rotationMatrix();
    const Eigen::Vector3f cameraTranslation = cameraFromMap.translation();
    const Eigen::Vector3f localCameraCenter =
        -localFromCamera.transpose() * localCameraTranslation;
    const Eigen::Vector3f mapCameraCenter =
        -cameraFromMapRotation.transpose() * cameraTranslation;
    const Eigen::Matrix3f mapFromLocalRotation =
        cameraFromMapRotation.transpose() * localFromCamera;
    const Eigen::Vector3f mapFromLocalTranslation = mapCameraCenter -
        original.map_from_local.scale * mapFromLocalRotation *
        localCameraCenter;
    if (!mapFromLocalRotation.allFinite() ||
        !mapFromLocalTranslation.allFinite()) {
        return false;
    }
    *output = original.map_from_local;
    output->rotation = mapFromLocalRotation;
    output->translation = mapFromLocalTranslation;
    return output->IsFinite();
}

// Refine resolved metric camera poses using local-frame relative motion. The
// archive does not retain enough calibration/uncertainty information for a
// trustworthy preintegrated IMU factor, so this pass intentionally consumes
// only visual SE(3) motion from consecutive frames. Every reset/generation or
// detected pose-jump boundary is a hard cut. Only anchor-bracketed intervals
// are movable, and a numeric or safety-gate failure rolls back that interval
// without discarding other supported intervals.
FrameMotionGraphRefinementResult RefineFrameMotionGraph(
    const RetroactiveSubmapConfig& config,
    const ExplorationSubmapFrameVector& frames,
    std::vector<RetroactiveFramePose,
                Eigen::aligned_allocator<RetroactiveFramePose>>* poses) {
    FrameMotionGraphRefinementResult result;
    if (!poses || !config.frame_motion_refinement ||
        config.frame_motion_iterations <= 0 || frames.empty() ||
        poses->size() < frames.size()) {
        return result;
    }

    // `poses` are normally emitted in archive order. Build an explicit slot
    // lookup so a future caller cannot accidentally connect different slots
    // if registration output ordering changes.
    std::vector<int> poseBySlot(frames.size(), -1);
    for (std::size_t index = 0; index < poses->size(); ++index) {
        const std::size_t slot = (*poses)[index].frame_slot;
        if (slot < frames.size()) poseBySlot[slot] = static_cast<int>(index);
    }

    std::vector<int> variableBySlot(frames.size(), -1);
    std::vector<std::size_t> slotByVariable;
    std::vector<Sophus::SE3d> estimates;
    std::vector<Sophus::SE3d> initialEstimates;
    std::vector<bool> strongAnchors;
    for (std::size_t slot = 0; slot < frames.size(); ++slot) {
        const int poseIndex = poseBySlot[slot];
        if (poseIndex < 0) continue;
        const RetroactiveFramePose& pose = (*poses)[poseIndex];
        const ExplorationSubmapFrame& frame = frames[slot];
        // Metric readiness and anchor bracketing are required for refinement.
        // A provisional temporal placement may participate between trusted
        // map anchors, but its provenance remains provisional and the map
        // observation builder will still reject it.
        if (!pose.resolved || !frame.metric_ready || !frame.pose_valid ||
            !IsFiniteTransform(frame.camera_from_local) ||
            !IsFiniteTransform(pose.camera_from_map)) {
            continue;
        }
        const Sophus::SE3d estimate = pose.camera_from_map.cast<double>();
        if (!estimate.matrix().allFinite()) continue;
        variableBySlot[slot] = static_cast<int>(estimates.size());
        slotByVariable.push_back(slot);
        estimates.push_back(estimate);
        initialEstimates.push_back(estimate);
        strongAnchors.push_back(FrameAnchorMeasurement(frame, pose));
    }

    result.nodes = estimates.size();
    if (estimates.size() < 2) return result;

    std::vector<FrameMotionEdge> edges;
    edges.reserve(frames.size());
    for (std::size_t slot = 1; slot < frames.size(); ++slot) {
        const std::size_t previousSlot = slot - 1;
        const int previous = variableBySlot[previousSlot];
        const int current = variableBySlot[slot];
        if (previous < 0 || current < 0) continue;
        const int previousPoseIndex = poseBySlot[previousSlot];
        const int currentPoseIndex = poseBySlot[slot];
        if (previousPoseIndex < 0 || currentPoseIndex < 0) continue;
        const ExplorationSubmapFrame& previousFrame = frames[previousSlot];
        const ExplorationSubmapFrame& currentFrame = frames[slot];
        const RetroactiveFramePose& previousPose =
            (*poses)[previousPoseIndex];
        const RetroactiveFramePose& currentPose = (*poses)[currentPoseIndex];

        // Require every coordinate-generation key, including recovery epoch,
        // to match. This remains a hard cut even when segment construction is
        // configured to merge visual recovery epochs.
        if (previousFrame.map_id != currentFrame.map_id ||
            previousFrame.coordinate_revision != currentFrame.coordinate_revision ||
            previousFrame.visual_recovery_epoch != currentFrame.visual_recovery_epoch ||
            previousFrame.bridge_generation != currentFrame.bridge_generation ||
            currentFrame.pose_jump_reset ||
            previousPose.segment_id != currentPose.segment_id ||
            previousFrame.frame_index < 0 || currentFrame.frame_index !=
                previousFrame.frame_index + 1 ||
            !std::isfinite(previousFrame.timestamp) ||
            !std::isfinite(currentFrame.timestamp) ||
            currentFrame.timestamp <= previousFrame.timestamp) {
            continue;
        }
        Sophus::SE3d previousLocal =
            previousFrame.camera_from_local.cast<double>();
        Sophus::SE3d currentLocal = currentFrame.camera_from_local.cast<double>();
        Sophus::SE3d relative = currentLocal * previousLocal.inverse();
        const float previousScale = previousPose.map_from_local.scale;
        const float currentScale = currentPose.map_from_local.scale;
        if (!relative.matrix().allFinite() ||
            !std::isfinite(previousScale) || !std::isfinite(currentScale) ||
            previousScale <= 1e-6f || currentScale <= 1e-6f) {
            continue;
        }
        // Local camera translation is in the current camera frame. Sim(3)
        // scale therefore multiplies this translation directly.
        relative.translation() *= 0.5 *
            (static_cast<double>(previousScale) +
             static_cast<double>(currentScale));
        if (!relative.matrix().allFinite()) continue;
        FrameMotionEdge edge;
        edge.first = previous;
        edge.second = current;
        edge.relative_from_previous = relative;
        edges.push_back(edge);
    }
    result.edges = edges.size();
    for (const bool strongAnchor : strongAnchors) {
        if (strongAnchor) ++result.anchors;
    }
    if (edges.empty()) return result;

    // Build independent optimization windows between adjacent trusted
    // anchors. A single global solve lets an unconstrained tail or one bad
    // correction veto every well-supported interval. Here only the interior
    // nodes of a bracketed interval are movable; anchor poses remain fixed.
    std::vector<int> parent(estimates.size());
    for (std::size_t variable = 0; variable < parent.size(); ++variable) {
        parent[variable] = static_cast<int>(variable);
    }
    const auto FindRoot = [&parent](int node) {
        int root = node;
        while (parent[static_cast<std::size_t>(root)] != root) {
            root = parent[static_cast<std::size_t>(root)];
        }
        while (parent[static_cast<std::size_t>(node)] != node) {
            const int next = parent[static_cast<std::size_t>(node)];
            parent[static_cast<std::size_t>(node)] = root;
            node = next;
        }
        return root;
    };
    for (const FrameMotionEdge& edge : edges) {
        const int firstRoot = FindRoot(edge.first);
        const int secondRoot = FindRoot(edge.second);
        if (firstRoot != secondRoot) {
            parent[static_cast<std::size_t>(secondRoot)] = firstRoot;
        }
    }
    std::vector<std::vector<int>> componentVariables(estimates.size());
    for (const FrameMotionEdge& edge : edges) {
        const int root = FindRoot(edge.first);
        componentVariables[static_cast<std::size_t>(root)].push_back(edge.first);
        componentVariables[static_cast<std::size_t>(root)].push_back(edge.second);
    }
    std::vector<int> windowForVariable(estimates.size(), -1);
    std::vector<int> windowForEdge(edges.size(), -1);
    const int maximumAnchorGap = std::max(1,
        config.frame_motion_max_anchor_gap_frames);
    int nextWindow = 0;
    for (std::vector<int>& component : componentVariables) {
        if (component.empty()) continue;
        std::sort(component.begin(), component.end());
        component.erase(std::unique(component.begin(), component.end()),
                        component.end());
        std::vector<int> anchors;
        for (const int variable : component) {
            if (strongAnchors[static_cast<std::size_t>(variable)]) {
                anchors.push_back(variable);
            }
        }
        for (std::size_t anchorIndex = 1;
             anchorIndex < anchors.size(); ++anchorIndex) {
            const int first = anchors[anchorIndex - 1];
            const int last = anchors[anchorIndex];
            const int firstFrame = frames[slotByVariable[
                static_cast<std::size_t>(first)]].frame_index;
            const int lastFrame = frames[slotByVariable[
                static_cast<std::size_t>(last)]].frame_index;
            if (last <= first + 1 || firstFrame < 0 || lastFrame <= firstFrame ||
                lastFrame - firstFrame > maximumAnchorGap) {
                continue;
            }
            const int window = nextWindow++;
            for (int variable = first + 1; variable < last; ++variable) {
                windowForVariable[static_cast<std::size_t>(variable)] = window;
                ++result.supported_nodes;
            }
            for (std::size_t edgeIndex = 0; edgeIndex < edges.size();
                 ++edgeIndex) {
                const FrameMotionEdge& edge = edges[edgeIndex];
                if (edge.first >= first && edge.second <= last) {
                    windowForEdge[edgeIndex] = window;
                }
            }
        }
    }
    result.windows = static_cast<std::size_t>(nextWindow);
    if (result.supported_nodes == 0) return result;

    const double huberDelta = std::max(0.05,
        static_cast<double>(config.frame_motion_huber_delta));
    const double relativeWeight = std::max(0.0,
        static_cast<double>(config.frame_motion_relative_weight));
    const double absoluteWeight = std::max(0.0,
        static_cast<double>(config.frame_motion_absolute_weight));
    const double anchorWeight = std::max(0.0,
        static_cast<double>(config.frame_motion_anchor_weight));
    const double initialWeight = std::max(0.0,
        static_cast<double>(config.frame_motion_initial_weight));
    if (relativeWeight <= 0.0 && absoluteWeight <= 0.0 &&
        initialWeight <= 0.0) {
        return result;
    }
    const double epsilon = 1e-6;
    const auto RobustWeight = [&](double norm) {
        return norm <= huberDelta || norm <= 1e-12
            ? 1.0 : huberDelta / norm;
    };
    const auto HuberCost = [&](double norm) {
        return norm <= huberDelta ? 0.5 * norm * norm :
            huberDelta * (norm - 0.5 * huberDelta);
    };
    const auto AbsoluteWeight = [&](int variable) {
        const bool anchored = variable >= 0 &&
            variable < static_cast<int>(strongAnchors.size()) &&
            strongAnchors[static_cast<std::size_t>(variable)];
        return anchored ? anchorWeight : absoluteWeight;
    };
    const auto RelativeResidual = [&](const FrameMotionEdge& edge,
                                      const std::vector<Sophus::SE3d>& values) {
        return FrameRelativeResidual(values[edge.first], values[edge.second],
                                     edge.relative_from_previous);
    };
    const auto ComputeWindowObjective = [&](int window,
        const std::vector<Sophus::SE3d>& values) {
        double objective = 0.0;
        for (std::size_t variable = 0; variable < values.size(); ++variable) {
            if (windowForVariable[variable] != window) continue;
            const double weight = AbsoluteWeight(static_cast<int>(variable));
            if (weight > 0.0) {
                objective += weight * HuberCost(
                    FrameAbsoluteResidual(values[variable],
                                         initialEstimates[variable]).norm());
            }
            if (initialWeight > 0.0) {
                objective += initialWeight * HuberCost(
                    FrameAbsoluteResidual(values[variable],
                                         initialEstimates[variable]).norm());
            }
        }
        for (std::size_t edgeIndex = 0; edgeIndex < edges.size(); ++edgeIndex) {
            if (windowForEdge[edgeIndex] != window) continue;
            const FrameMotionEdge& edge = edges[edgeIndex];
            if (relativeWeight > 0.0) {
                objective += relativeWeight * HuberCost(
                    RelativeResidual(edge, values).norm());
            }
        }
        return objective;
    };
    const auto ComputeRmse = [&](const std::vector<Sophus::SE3d>& values) {
        double sum = 0.0;
        std::size_t count = 0;
        for (std::size_t edgeIndex = 0; edgeIndex < edges.size(); ++edgeIndex) {
            if (windowForEdge[edgeIndex] < 0) continue;
            const FrameMotionEdge& edge = edges[edgeIndex];
            const Vector6d residual = RelativeResidual(edge, values);
            if (!residual.allFinite()) continue;
            sum += residual.squaredNorm();
            ++count;
        }
        return count > 0 ? std::sqrt(sum / static_cast<double>(count)) : 0.0;
    };

    result.rmse_before = ComputeRmse(estimates);
    const int iterations = std::max(1, std::min(30,
        config.frame_motion_iterations));
    bool numericalFailure = false;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const int dimensions = 6 * static_cast<int>(estimates.size());
        Eigen::SparseMatrix<double> normal(dimensions, dimensions);
        normal.reserve(Eigen::VectorXi::Constant(dimensions, 48));
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(dimensions);
        const auto Accumulate = [&](const Vector6d& residual,
            const std::vector<std::pair<int, Eigen::Matrix<double, 6, 6>>>&
                jacobians, double baseWeight) {
            if (baseWeight <= 0.0 || !residual.allFinite()) return;
            const double weight = baseWeight * RobustWeight(residual.norm());
            std::vector<std::pair<int, Eigen::Matrix<double, 6, 6>>>
                movableJacobians;
            movableJacobians.reserve(jacobians.size());
            for (const auto& jacobian : jacobians) {
                if (windowForVariable[static_cast<std::size_t>(
                        jacobian.first)] >= 0) {
                    movableJacobians.push_back(jacobian);
                }
            }
            for (const auto& left : movableJacobians) {
                const int row = 6 * left.first;
                gradient.segment<6>(row).noalias() +=
                    weight * left.second.transpose() * residual;
                for (const auto& right : movableJacobians) {
                    const int column = 6 * right.first;
                    const Eigen::Matrix<double, 6, 6> block = weight *
                        left.second.transpose() * right.second;
                    for (int blockRow = 0; blockRow < 6; ++blockRow) {
                        for (int blockColumn = 0; blockColumn < 6;
                             ++blockColumn) {
                            normal.coeffRef(row + blockRow,
                                            column + blockColumn) +=
                                block(blockRow, blockColumn);
                        }
                    }
                }
            }
        };

        for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
            if (windowForVariable[variable] < 0) continue;
            const double weight = AbsoluteWeight(static_cast<int>(variable));
            if (weight > 0.0) {
                const Vector6d residual = FrameAbsoluteResidual(
                    estimates[variable], initialEstimates[variable]);
                Eigen::Matrix<double, 6, 6> jacobian;
                for (int axis = 0; axis < 6; ++axis) {
                    Vector6d delta = Vector6d::Zero();
                    delta(axis) = epsilon;
                    const Sophus::SE3d perturbed = Sophus::SE3d::exp(delta) *
                        estimates[variable];
                    jacobian.col(axis) = (
                        FrameAbsoluteResidual(perturbed,
                                              initialEstimates[variable]) -
                        residual) / epsilon;
                }
                Accumulate(residual, {{static_cast<int>(variable), jacobian}},
                           weight);
            }
            if (initialWeight > 0.0) {
                const Vector6d residual = FrameAbsoluteResidual(
                    estimates[variable], initialEstimates[variable]);
                Eigen::Matrix<double, 6, 6> jacobian;
                for (int axis = 0; axis < 6; ++axis) {
                    Vector6d delta = Vector6d::Zero();
                    delta(axis) = epsilon;
                    const Sophus::SE3d perturbed = Sophus::SE3d::exp(delta) *
                        estimates[variable];
                    jacobian.col(axis) = (
                        FrameAbsoluteResidual(perturbed,
                                              initialEstimates[variable]) -
                        residual) / epsilon;
                }
                Accumulate(residual, {{static_cast<int>(variable), jacobian}},
                           initialWeight);
            }
        }

        for (std::size_t edgeIndex = 0; edgeIndex < edges.size(); ++edgeIndex) {
            if (windowForEdge[edgeIndex] < 0) continue;
            const FrameMotionEdge& edge = edges[edgeIndex];
            if (relativeWeight <= 0.0) continue;
            const Vector6d residual = RelativeResidual(edge, estimates);
            std::vector<std::pair<int, Eigen::Matrix<double, 6, 6>>> jacobians;
            jacobians.reserve(2);
            Eigen::Matrix<double, 6, 6> firstJacobian =
                Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> secondJacobian =
                Eigen::Matrix<double, 6, 6>::Zero();
            for (int axis = 0; axis < 6; ++axis) {
                Vector6d delta = Vector6d::Zero();
                delta(axis) = epsilon;
                const Sophus::SE3d previous = Sophus::SE3d::exp(delta) *
                    estimates[edge.first];
                firstJacobian.col(axis) = (
                    FrameRelativeResidual(previous, estimates[edge.second],
                                          edge.relative_from_previous) -
                    residual) / epsilon;
                const Sophus::SE3d current = Sophus::SE3d::exp(delta) *
                    estimates[edge.second];
                secondJacobian.col(axis) = (
                    FrameRelativeResidual(estimates[edge.first], current,
                                          edge.relative_from_previous) -
                    residual) / epsilon;
            }
            jacobians.push_back({edge.first, firstJacobian});
            jacobians.push_back({edge.second, secondJacobian});
            Accumulate(residual, jacobians, relativeWeight);
        }

        for (int diagonal = 0; diagonal < dimensions; ++diagonal) {
            const std::size_t variable = static_cast<std::size_t>(diagonal / 6);
            normal.coeffRef(diagonal, diagonal) +=
                windowForVariable[variable] >= 0 ? 1e-8 : 1.0;
        }
        normal.makeCompressed();
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
        solver.compute(normal);
        if (solver.info() != Eigen::Success) {
            numericalFailure = true;
            break;
        }
        const Eigen::VectorXd update = -solver.solve(gradient);
        if (solver.info() != Eigen::Success || !update.allFinite()) {
            numericalFailure = true;
            break;
        }
        double updateNorm = 0.0;
        for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
            if (windowForVariable[variable] < 0) continue;
            const Vector6d delta = update.segment<6>(6 * variable);
            estimates[variable] = Sophus::SE3d::exp(delta) * estimates[variable];
            updateNorm += delta.squaredNorm();
        }
        result.iterations = iteration + 1;
        if (std::sqrt(updateNorm) < 1e-7) break;
    }

    if (numericalFailure) {
        result.rmse_after = result.rmse_before;
        result.windows_rejected = result.windows;
        return result;
    }
    const std::vector<Sophus::SE3d> optimizedEstimates = estimates;
    const double maxTranslationCorrection = std::max(0.0,
        static_cast<double>(config.frame_motion_max_translation_correction_m));
    const double maxRotationCorrection = std::max(0.0,
        static_cast<double>(config.frame_motion_max_rotation_correction_deg)) *
        static_cast<double>(kPi) / 180.0;
    std::vector<bool> acceptedWindows(result.windows, false);
    std::vector<bool> acceptedVariables(estimates.size(), false);
    for (std::size_t window = 0; window < result.windows; ++window) {
        const double objectiveBefore = ComputeWindowObjective(
            static_cast<int>(window), initialEstimates);
        const double alphaFloor = 1.0 / 4096.0;
        double alpha = 1.0;
        bool accepted = false;
        while (alpha >= alphaFloor) {
            bool withinLimits = true;
            for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
                if (windowForVariable[variable] != static_cast<int>(window)) {
                    continue;
                }
                const Sophus::SE3d correction = optimizedEstimates[variable] *
                    initialEstimates[variable].inverse();
                if (!correction.matrix().allFinite()) {
                    withinLimits = false;
                    break;
                }
                const Sophus::SE3d candidate = Sophus::SE3d::exp(
                    alpha * correction.log()) * initialEstimates[variable];
                const Sophus::SE3d appliedCorrection = candidate *
                    initialEstimates[variable].inverse();
                const double translationCorrection =
                    appliedCorrection.translation().norm();
                const double rotationCorrection =
                    FrameRotationAngle(appliedCorrection);
                if (!candidate.matrix().allFinite() ||
                    !std::isfinite(translationCorrection) ||
                    !std::isfinite(rotationCorrection) ||
                    translationCorrection > maxTranslationCorrection ||
                    rotationCorrection > maxRotationCorrection) {
                    withinLimits = false;
                    break;
                }
                estimates[variable] = candidate;
            }
            if (withinLimits) {
                const double objectiveAfter = ComputeWindowObjective(
                    static_cast<int>(window), estimates);
                if (std::isfinite(objectiveBefore) &&
                    std::isfinite(objectiveAfter) &&
                    objectiveAfter < objectiveBefore - 1e-9) {
                    accepted = true;
                    break;
                }
            }
            for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
                if (windowForVariable[variable] == static_cast<int>(window)) {
                    estimates[variable] = optimizedEstimates[variable];
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            ++result.windows_rejected;
            for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
                if (windowForVariable[variable] == static_cast<int>(window)) {
                    estimates[variable] = initialEstimates[variable];
                }
            }
            continue;
        }
        acceptedWindows[window] = true;
        ++result.windows_applied;
        for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
            if (windowForVariable[variable] == static_cast<int>(window)) {
                acceptedVariables[variable] = true;
            }
        }
    }

    // Validate each accepted window as a unit. A failed local conversion
    // rolls back only that window; other independently anchored windows can
    // still be committed.
    std::vector<bool> invalidWindows(result.windows, false);
    std::vector<Sophus::SE3f> refinedPoses(estimates.size());
    std::vector<RetroactiveSimilarity> refinedBridges(estimates.size());
    for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
        if (!acceptedVariables[variable]) continue;
        refinedPoses[variable] = estimates[variable].cast<float>();
        const std::size_t slot = slotByVariable[variable];
        const int poseIndex = poseBySlot[slot];
        if (poseIndex < 0 || !MapFromLocalForRefinedPose(
                frames[slot], (*poses)[poseIndex], refinedPoses[variable],
                &refinedBridges[variable])) {
            invalidWindows[static_cast<std::size_t>(
                windowForVariable[variable])] = true;
        }
    }
    for (std::size_t window = 0; window < result.windows; ++window) {
        if (!acceptedWindows[window] || !invalidWindows[window]) continue;
        acceptedWindows[window] = false;
        --result.windows_applied;
        ++result.windows_rejected;
        for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
            if (windowForVariable[variable] != static_cast<int>(window)) continue;
            estimates[variable] = initialEstimates[variable];
            acceptedVariables[variable] = false;
        }
    }
    for (std::size_t variable = 0; variable < estimates.size(); ++variable) {
        if (!acceptedVariables[variable]) continue;
        const std::size_t slot = slotByVariable[variable];
        const int poseIndex = poseBySlot[slot];
        if (poseIndex < 0) continue;
        (*poses)[poseIndex].camera_from_map = refinedPoses[variable];
        (*poses)[poseIndex].map_from_local = refinedBridges[variable];
        (*poses)[poseIndex].reason += ":frame_motion_refinement";
    }
    result.rmse_after = ComputeRmse(estimates);
    result.applied = result.windows_applied > 0;
    return result;
}

bool IsFiniteTransform(const Sophus::SE3f& transform) {
    return transform.translation().allFinite() &&
           transform.so3().matrix().allFinite();
}

float RotationAngleDeg(const Eigen::Matrix3f& a,
                       const Eigen::Matrix3f& b) {
    const Eigen::Matrix3f d = a.transpose() * b;
    const float c = std::max(-1.0f, std::min(1.0f,
        (d.trace() - 1.0f) * 0.5f));
    return std::acos(c) * 180.0f / kPi;
}

float TranslationDifference(const RetroactiveSimilarity& a,
                            const RetroactiveSimilarity& b) {
    return (a.translation - b.translation).norm();
}

bool HistoricalAnchorsSpanSegment(
    const RetroactiveSegmentInfo& segment,
    const std::vector<std::size_t>& candidateIndices,
    const HistoricalAnchorCandidateVector& candidates,
    float minimumSpanRatio) {
    if (candidateIndices.size() < 2 ||
        !std::isfinite(minimumSpanRatio) || minimumSpanRatio < 0.0f) {
        return false;
    }
    int firstAnchorFrame = std::numeric_limits<int>::max();
    int lastAnchorFrame = std::numeric_limits<int>::min();
    for (const std::size_t candidateIndex : candidateIndices) {
        if (candidateIndex >= candidates.size()) continue;
        const int frameIndex = candidates[candidateIndex].frame_index;
        firstAnchorFrame = std::min(firstAnchorFrame, frameIndex);
        lastAnchorFrame = std::max(lastAnchorFrame, frameIndex);
    }
    if (firstAnchorFrame == std::numeric_limits<int>::max() ||
        lastAnchorFrame == std::numeric_limits<int>::min()) {
        return false;
    }
    const int segmentSpan = std::max(
        0, segment.last_frame_index - segment.first_frame_index);
    const int requiredSpan = static_cast<int>(std::ceil(
        static_cast<double>(segmentSpan) * minimumSpanRatio));
    return lastAnchorFrame - firstAnchorFrame >= requiredSpan;
}

bool SimilarityUsable(const RetroactiveSimilarity& s,
                      const RetroactiveSubmapConfig& config) {
    return s.IsFinite() && s.scale >= config.minimum_scale &&
           s.scale <= config.maximum_scale;
}

RetroactiveSubmapConfig MetricFitConfig(
    const RetroactiveSubmapConfig& config, bool metricReady) {
    RetroactiveSubmapConfig audited = config;
    if (metricReady) {
        audited.minimum_scale = std::max(config.minimum_scale,
                                         config.metric_minimum_scale);
        audited.maximum_scale = std::min(config.maximum_scale,
                                         config.metric_maximum_scale);
        audited.maximum_anchor_rmse_m = std::min(
            config.maximum_anchor_rmse_m, config.metric_maximum_rmse_m);
        audited.maximum_final_rmse_m = std::min(
            config.maximum_final_rmse_m, config.metric_maximum_rmse_m);
    }
    return audited;
}

// Deterministic Kabsch/Umeyama fit.  The source and destination vectors are
// intentionally passed as individual records so all RANSAC samples remain
// reproducible across runs and platforms.
bool EstimateSimilarity(const PointVector& source,
                        const PointVector& target,
                        const MatchVector& matches,
                        bool allow_scale,
                        float minimum_triangle_area,
                        RetroactiveSimilarity* output) {
    if (!output || matches.size() < 3) return false;
    Eigen::Vector3f cs = Eigen::Vector3f::Zero();
    Eigen::Vector3f ct = Eigen::Vector3f::Zero();
    for (const Match& m : matches) {
        if (m.source < 0 || m.target < 0 ||
            m.source >= static_cast<int>(source.size()) ||
            m.target >= static_cast<int>(target.size())) return false;
        cs += source[m.source].position;
        ct += target[m.target].position;
    }
    const float inv = 1.0f / static_cast<float>(matches.size());
    cs *= inv;
    ct *= inv;

    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    float source_variance = 0.0f;
    for (const Match& m : matches) {
        const Eigen::Vector3f s = source[m.source].position - cs;
        const Eigen::Vector3f t = target[m.target].position - ct;
        covariance.noalias() += t * s.transpose();
        source_variance += s.squaredNorm();
    }
    if (!(source_variance > 1e-8f) || !covariance.allFinite()) return false;
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (!svd.matrixU().allFinite() || !svd.matrixV().allFinite()) return false;
    Eigen::Matrix3f correction = Eigen::Matrix3f::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0f) {
        correction(2, 2) = -1.0f;
    }
    const Eigen::Matrix3f rotation =
        svd.matrixU() * correction * svd.matrixV().transpose();
    if (rotation.determinant() < 0.0f || !rotation.allFinite()) return false;

    float scale = 1.0f;
    if (allow_scale) {
        float numerator = 0.0f;
        for (const Match& m : matches) {
            const Eigen::Vector3f s = source[m.source].position - cs;
            const Eigen::Vector3f t = target[m.target].position - ct;
            numerator += t.dot(rotation * s);
        }
        scale = numerator / source_variance;
        if (!std::isfinite(scale) || scale <= 1e-5f) return false;
    }
    output->scale = scale;
    output->rotation = rotation;
    output->translation = ct - scale * rotation * cs;
    if (!output->IsFinite()) return false;

    // Reject collinear samples. This check is made on all matches, and thus
    // also protects a large but geometrically one-dimensional edge.
    float max_area = 0.0f;
    for (std::size_t i = 0; i < matches.size(); ++i) {
        for (std::size_t j = i + 1; j < matches.size(); ++j) {
            const Eigen::Vector3f a =
                source[matches[i].source].position - cs;
            const Eigen::Vector3f b =
                source[matches[j].source].position - cs;
            max_area = std::max(max_area, a.cross(b).norm());
        }
    }
    if (max_area < minimum_triangle_area) return false;
    return true;
}

float Residual(const RetroactiveSimilarity& transform,
               const PointVector& source,
               const PointVector& target,
               const Match& match) {
    return (transform.MapPoint(source[match.source].position) -
            target[match.target].position).norm();
}

float InlierSpan(const PointVector& source, const MatchVector& inliers) {
    if (inliers.empty()) return 0.0f;
    Eigen::Vector3f minp = source[inliers.front().source].position;
    Eigen::Vector3f maxp = minp;
    for (const Match& m : inliers) {
        minp = minp.cwiseMin(source[m.source].position);
        maxp = maxp.cwiseMax(source[m.source].position);
    }
    return (maxp - minp).norm();
}

Fit RobustFit(const PointVector& source,
              const PointVector& target,
              const MatchVector& matches,
              const RetroactiveSubmapConfig& config,
              bool anchor_fit) {
    Fit best;
    if (matches.size() < static_cast<std::size_t>(
            std::max(3, config.minimum_shared_features))) return best;
    const int iterations = std::max(1, config.ransac_iterations);
    uint32_t state = 0x9e3779b9u ^ static_cast<uint32_t>(matches.size() * 2654435761u);
    auto next_index = [&state](std::size_t size) -> std::size_t {
        state = state * 1664525u + 1013904223u;
        return size == 0 ? 0 : static_cast<std::size_t>(state) % size;
    };
    for (int iteration = 0; iteration < iterations; ++iteration) {
        MatchVector sample;
        sample.reserve(3);
        while (sample.size() < 3) {
            const Match candidate = matches[next_index(matches.size())];
            bool duplicate = false;
            for (const Match& old : sample) {
                duplicate = duplicate || old.source == candidate.source ||
                    old.target == candidate.target;
            }
            if (!duplicate) sample.push_back(candidate);
            if (sample.size() < 3 && matches.size() < 3) break;
        }
        RetroactiveSimilarity candidate;
        if (!EstimateSimilarity(source, target, sample,
                                config.allow_similarity_scale,
                                config.minimum_triangle_area_m2,
                                &candidate)) continue;
        if (!SimilarityUsable(candidate, config)) continue;
        MatchVector inliers;
        float residual_sum = 0.0f;
        for (const Match& m : matches) {
            const float residual = Residual(candidate, source, target, m);
            if (std::isfinite(residual) &&
                residual <= config.maximum_residual_m) {
                inliers.push_back(m);
                residual_sum += residual * residual;
            }
        }
        if (inliers.size() < static_cast<std::size_t>(
                std::max(3, config.minimum_shared_features))) continue;
        const float ratio = static_cast<float>(inliers.size()) /
            static_cast<float>(matches.size());
        const float rmse = std::sqrt(residual_sum /
            static_cast<float>(std::max<std::size_t>(1, inliers.size())));
        const float span = InlierSpan(source, inliers);
        const bool better = !best.valid || inliers.size() > best.inliers.size() ||
            (inliers.size() == best.inliers.size() && rmse < best.rmse);
        if (better && ratio >= config.minimum_inlier_ratio &&
            span >= config.minimum_spatial_span_m) {
            best.valid = true;
            best.transform = candidate;
            best.inliers = inliers;
            best.rmse = rmse;
            best.span = span;
        }
    }
    if (!best.valid) return best;
    RetroactiveSimilarity refined;
    if (EstimateSimilarity(source, target, best.inliers,
                           config.allow_similarity_scale,
                           config.minimum_triangle_area_m2,
                           &refined) && SimilarityUsable(refined, config)) {
        best.transform = refined;
    }
    float sum = 0.0f;
    MatchVector filtered;
    for (const Match& m : matches) {
        const float residual = Residual(best.transform, source, target, m);
        if (std::isfinite(residual) && residual <= config.maximum_residual_m) {
            filtered.push_back(m);
            sum += residual * residual;
        }
    }
    best.inliers.swap(filtered);
    best.rmse = std::sqrt(sum /
        static_cast<float>(std::max<std::size_t>(1, best.inliers.size())));
    best.span = InlierSpan(source, best.inliers);
    const float ratio = static_cast<float>(best.inliers.size()) /
        static_cast<float>(matches.size());
    if (best.inliers.size() < static_cast<std::size_t>(
            std::max(3, config.minimum_shared_features)) ||
        ratio < config.minimum_inlier_ratio ||
        best.rmse > (anchor_fit ? config.maximum_anchor_rmse_m :
                                   config.maximum_final_rmse_m) ||
        best.span < config.minimum_spatial_span_m) {
        best.valid = false;
    }
    return best;
}

MatchVector BuildMatches(const PointVector& source,
                         const PointVector& target,
                         const RetroactiveSubmapConfig& config) {
    MatchVector matches;
    if (source.empty() || target.empty()) return matches;
    // BFMatcher performs the same Hamming distance calculation in optimized
    // batches.  A naive nested cv::norm loop becomes quadratic in the number
    // of archived tracks (often tens of thousands per segment).
    std::vector<int> source_rows;
    std::vector<int> target_rows;
    int descriptor_bytes = 0;
    for (std::size_t i = 0; i < source.size(); ++i) {
        if (ValidDescriptor(source[i].descriptor)) {
            if (descriptor_bytes == 0) descriptor_bytes =
                static_cast<int>(source[i].descriptor.total());
            if (static_cast<int>(source[i].descriptor.total()) == descriptor_bytes)
                source_rows.push_back(static_cast<int>(i));
        }
    }
    for (std::size_t j = 0; j < target.size(); ++j) {
        if (ValidDescriptor(target[j].descriptor) &&
            static_cast<int>(target[j].descriptor.total()) == descriptor_bytes)
            target_rows.push_back(static_cast<int>(j));
    }
    cv::Mat source_descriptors(static_cast<int>(source_rows.size()),
                               descriptor_bytes, CV_8U);
    cv::Mat target_descriptors(static_cast<int>(target_rows.size()),
                               descriptor_bytes, CV_8U);
    for (std::size_t row = 0; row < source_rows.size(); ++row)
        source[source_rows[row]].descriptor.reshape(1, 1).copyTo(
            source_descriptors.row(static_cast<int>(row)));
    for (std::size_t row = 0; row < target_rows.size(); ++row)
        target[target_rows[row]].descriptor.reshape(1, 1).copyTo(
            target_descriptors.row(static_cast<int>(row)));
    std::vector<int> best_target(source.size(), -1);
    std::vector<int> best_source(target.size(), -1);
    std::vector<int> best_distance_source(source.size(),
                                          std::numeric_limits<int>::max());
    std::vector<int> second_distance_source(source.size(),
                                             std::numeric_limits<int>::max());
    std::vector<int> best_distance_target(target.size(),
                                          std::numeric_limits<int>::max());
    std::vector<std::vector<cv::DMatch>> knn_matches;
    if (!source_descriptors.empty() && !target_descriptors.empty()) {
        cv::BFMatcher matcher(cv::NORM_HAMMING, false);
        matcher.knnMatch(source_descriptors, target_descriptors,
                         knn_matches, 2);
    }
    for (std::size_t row = 0; row < source_rows.size(); ++row) {
        const std::size_t i = static_cast<std::size_t>(source_rows[row]);
        int best = std::numeric_limits<int>::max();
        int second = std::numeric_limits<int>::max();
        int index = -1;
        if (row < knn_matches.size()) {
            if (!knn_matches[row].empty()) {
                best = knn_matches[row][0].distance;
                index = target_rows[knn_matches[row][0].trainIdx];
            }
            if (knn_matches[row].size() > 1)
                second = knn_matches[row][1].distance;
        }
        // Stable MapPoint/track identities are a stronger cue than an
        // appearance tie. Keep the pair if descriptors are compatible.
        int exact_index = -1;
        if (source[i].track_id != kInvalidVisualTrackId) {
            for (std::size_t j = 0; j < target.size(); ++j) {
                if (target[j].track_id == source[i].track_id) {
                    exact_index = static_cast<int>(j);
                    break;
                }
            }
        }
        if (exact_index >= 0 && ValidDescriptor(source[i].descriptor) &&
            ValidDescriptor(target[exact_index].descriptor) &&
            cv::norm(source[i].descriptor, target[exact_index].descriptor,
                     cv::NORM_HAMMING) <= config.maximum_descriptor_distance) {
            index = exact_index;
            best = cv::norm(source[i].descriptor, target[exact_index].descriptor,
                            cv::NORM_HAMMING);
            second = std::numeric_limits<int>::max();
        }
        if (index < 0 || best > config.maximum_descriptor_distance) continue;
        if (second != std::numeric_limits<int>::max() &&
            static_cast<float>(best) > config.descriptor_ratio * second) continue;
        best_target[i] = index;
        best_distance_source[i] = best;
        second_distance_source[i] = second;
        best_distance_target[index] = std::min(best_distance_target[index], best);
    }
    for (std::size_t i = 0; i < source.size(); ++i) {
        const int j = best_target[i];
        if (j < 0) continue;
        if (config.require_mutual_descriptor_match &&
            best_distance_target[j] != best_distance_source[i]) continue;
        if (best_source[j] >= 0 && best_distance_source[best_source[j]] <=
            best_distance_source[i]) continue;
        best_source[j] = static_cast<int>(i);
    }
    std::set<uint64_t> used_source_tracks;
    std::set<uint64_t> used_target_tracks;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const int j = best_target[i];
        if (j < 0 || (config.require_mutual_descriptor_match &&
            best_source[j] != static_cast<int>(i))) continue;
        if (source[i].track_id != kInvalidVisualTrackId &&
            !used_source_tracks.insert(source[i].track_id).second) continue;
        if (target[j].track_id != kInvalidVisualTrackId &&
            !used_target_tracks.insert(target[j].track_id).second) continue;
        matches.push_back(Match{static_cast<int>(i), j,
                                best_distance_source[i]});
    }
    return matches;
}

PointVector GatherSegmentPoints(const ExplorationSubmap& archive,
                                std::size_t first,
                                std::size_t last) {
    PointVector points;
    std::map<uint64_t, std::size_t> by_track;
    for (std::size_t slot = first; slot <= last && slot < archive.Size(); ++slot) {
        for (const ExplorationSubmapFeature& feature :
                 archive.Frames()[slot].features) {
            if (!feature.has_local_position || !FiniteVector(feature.local_position))
                continue;
            PointRecord p;
            p.position = feature.local_position;
            p.descriptor = feature.descriptor;
            p.track_id = feature.track_id;
            if (p.track_id != kInvalidVisualTrackId) {
                const std::map<uint64_t, std::size_t>::const_iterator it =
                    by_track.find(p.track_id);
                if (it != by_track.end()) {
                    // Prefer a descriptor with actual image support and keep
                    // the first deterministic geometry sample.
                    if (!ValidDescriptor(points[it->second].descriptor) &&
                        ValidDescriptor(p.descriptor)) {
                        points[it->second].descriptor = p.descriptor;
                    }
                    continue;
                }
                by_track[p.track_id] = points.size();
            }
            points.push_back(p);
        }
    }
    return points;
}

PointVector GatherFramePoints(const ExplorationSubmapFrame& frame) {
    PointVector points;
    std::map<uint64_t, std::size_t> by_track;
    // The per-frame feature snapshot is the preferred source when it has a
    // valid local MapPoint.  During active-map resets, however, ORB-SLAM can
    // retain descriptors while omitting the landmark geometry.  The delayed
    // observation cache is populated from the same tracking snapshot and
    // preserves the triangulated local point in precisely those frames.  Use
    // both sources so historical relocalization is not silently limited to
    // the few frames that happened to have a complete landmark array.
    points.reserve(frame.features.size() + frame.observations.size());
    const auto AddPoint = [&](const Eigen::Vector3f& position,
                              const cv::Mat& descriptor,
                              uint64_t track_id) {
        if (!FiniteVector(position) || !ValidDescriptor(descriptor)) return;
        PointRecord point;
        point.position = position;
        point.descriptor = descriptor;
        point.track_id = track_id;
        if (point.track_id != kInvalidVisualTrackId) {
            const std::map<uint64_t, std::size_t>::const_iterator existing =
                by_track.find(point.track_id);
            if (existing != by_track.end()) {
                // Keep one deterministic 3-D sample per track while retaining
                // a descriptor if an earlier archived record lacked one.
                if (!ValidDescriptor(points[existing->second].descriptor)) {
                    points[existing->second].descriptor = point.descriptor;
                }
                return;
            }
            by_track[point.track_id] = points.size();
        }
        points.push_back(std::move(point));
    };
    for (const LocalVisualFeatureObservation& observation :
             frame.observations) {
        if (observation.geometry_source !=
                VisualObservationGeometrySource::TRIANGULATED_MAP_POINT ||
            !observation.has_projection_geometry) {
            continue;
        }
        AddPoint(observation.local_position, observation.descriptor,
                 observation.track_id);
    }
    for (const ExplorationSubmapFeature& feature : frame.features) {
        if (!feature.has_local_position) continue;
        AddPoint(feature.local_position, feature.descriptor, feature.track_id);
    }
    return points;
}

bool IsFiniteTransform(const Sophus::SE3f& transform);

RetroactiveSimilarity PnpMapFromLocal(
    const ExplorationSubmapFrame& frame,
    const Sophus::SE3f& camera_from_map,
    float scale) {
    RetroactiveSimilarity output;
    if (!IsFiniteTransform(frame.camera_from_local) ||
        !IsFiniteTransform(camera_from_map) || !std::isfinite(scale) ||
        scale <= 1e-6f) {
        return output;
    }
    const Eigen::Matrix3f local_from_camera =
        frame.camera_from_local.rotationMatrix();
    const Eigen::Vector3f local_camera_center =
        -local_from_camera.transpose() *
        frame.camera_from_local.translation();
    const Eigen::Vector3f map_camera_center =
        -camera_from_map.rotationMatrix().transpose() *
        camera_from_map.translation();
    const Eigen::Matrix3f map_from_local_rotation =
        camera_from_map.rotationMatrix().transpose() *
        frame.camera_from_local.rotationMatrix();
    output.scale = scale;
    output.rotation = map_from_local_rotation;
    output.translation = map_camera_center - scale *
        map_from_local_rotation * local_camera_center;
    return output;
}

float MedianValue(std::vector<float> values) {
    if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 != 0
        ? values[middle]
        : 0.5f * (values[middle - 1] + values[middle]);
}

Eigen::Vector3f CameraCenterInLocal(
    const ExplorationSubmapFrame& frame) {
    const Eigen::Matrix3f local_from_camera =
        frame.camera_from_local.rotationMatrix();
    return -local_from_camera.transpose() *
        frame.camera_from_local.translation();
}

struct HistoricalPnpScaleEstimate {
    bool valid = false;
    float scale = 1.0f;
    std::size_t baseline_pairs = 0;
    float log_mad = 0.0f;
    float median_relative_residual = 0.0f;
};

HistoricalPnpScaleEstimate EstimateHistoricalPnpSegmentScale(
    const ExplorationSubmap& archive,
    const std::vector<std::size_t>& candidateIndices,
    const HistoricalAnchorCandidateVector& candidates,
    const HistoricalRelocalizationConfig& config) {
    struct BaselinePair {
        float ratio = 0.0f;
        float local = 0.0f;
        float map = 0.0f;
    };
    HistoricalPnpScaleEstimate result;
    std::vector<std::size_t> anchors;
    for (const std::size_t index : candidateIndices) {
        if (index < candidates.size() &&
            (candidates[index].accepted ||
             candidates[index].pnp_tentative) &&
            candidates[index].pnp_based &&
            candidates[index].frame_slot < archive.Frames().size() &&
            candidates[index].map_from_local.IsFinite()) {
            anchors.push_back(index);
        }
    }
    // With fewer than three independent camera poses there are not enough
    // baselines to separate a scale estimate from one bad PnP displacement.
    if (anchors.size() < 3) return result;

    std::vector<BaselinePair> pairs;
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const HistoricalAnchorCandidate& left = candidates[anchors[i]];
        const ExplorationSubmapFrame& leftFrame =
            archive.Frames()[left.frame_slot];
        if (!leftFrame.pose_valid ||
            !IsFiniteTransform(leftFrame.camera_from_local)) continue;
        const Eigen::Vector3f leftLocal = CameraCenterInLocal(leftFrame);
        const Eigen::Vector3f leftMap = left.map_from_local.MapPoint(leftLocal);
        if (!leftLocal.allFinite() || !leftMap.allFinite()) continue;
        for (std::size_t j = i + 1; j < anchors.size(); ++j) {
            const HistoricalAnchorCandidate& right = candidates[anchors[j]];
            const ExplorationSubmapFrame& rightFrame =
                archive.Frames()[right.frame_slot];
            if (!rightFrame.pose_valid ||
                !IsFiniteTransform(rightFrame.camera_from_local)) continue;
            const Eigen::Vector3f rightLocal = CameraCenterInLocal(rightFrame);
            const Eigen::Vector3f rightMap =
                right.map_from_local.MapPoint(rightLocal);
            if (!rightLocal.allFinite() || !rightMap.allFinite()) continue;
            const float localBaseline = (rightLocal - leftLocal).norm();
            const float mapBaseline = (rightMap - leftMap).norm();
            if (!std::isfinite(localBaseline) || !std::isfinite(mapBaseline) ||
                localBaseline < config.pnp_scale_minimum_local_baseline_m ||
                mapBaseline < config.pnp_scale_minimum_map_baseline_m) {
                continue;
            }
            const float ratio = mapBaseline / localBaseline;
            if (!std::isfinite(ratio) || ratio <= 1e-6f) continue;
            pairs.push_back(BaselinePair{ratio, localBaseline, mapBaseline});
        }
    }
    result.baseline_pairs = pairs.size();
    if (pairs.size() < 3) return result;

    std::vector<float> logRatios;
    logRatios.reserve(pairs.size());
    for (const BaselinePair& pair : pairs) {
        logRatios.push_back(std::log(pair.ratio));
    }
    const float medianLogRatio = MedianValue(logRatios);
    result.scale = std::exp(medianLogRatio);
    if (!std::isfinite(result.scale) ||
        result.scale < config.minimum_scale ||
        result.scale > config.maximum_scale) {
        return result;
    }

    std::vector<float> absoluteLogResiduals;
    std::vector<float> relativeBaselineResiduals;
    absoluteLogResiduals.reserve(pairs.size());
    relativeBaselineResiduals.reserve(pairs.size());
    std::size_t ratioInliers = 0;
    for (const BaselinePair& pair : pairs) {
        const float logResidual = std::abs(std::log(pair.ratio / result.scale));
        absoluteLogResiduals.push_back(logResidual);
        if (logResidual <= config.pnp_scale_maximum_log_mad) ++ratioInliers;
        const float scaledLocal = result.scale * pair.local;
        relativeBaselineResiduals.push_back(
            std::abs(pair.map - scaledLocal) /
            std::max(pair.map, scaledLocal));
    }
    result.log_mad = MedianValue(absoluteLogResiduals);
    result.median_relative_residual = MedianValue(relativeBaselineResiduals);
    const std::size_t requiredRatioInliers = static_cast<std::size_t>(
        std::ceil(0.67 * static_cast<double>(pairs.size())));
    result.valid = std::isfinite(result.log_mad) &&
        result.log_mad <= config.pnp_scale_maximum_log_mad &&
        ratioInliers >= requiredRatioInliers &&
        std::isfinite(result.median_relative_residual) &&
        result.median_relative_residual <=
            config.pnp_scale_maximum_relative_baseline_residual;
    return result;
}

PointVector GatherReferencePoints(
    const VisualFeatureMap& reference_map,
    const VisualKeyframeIndex* keyframe_index = nullptr) {
    PointVector points;
    points.reserve(reference_map.Size());
    const bool hasTrustedBoundary = keyframe_index &&
        keyframe_index->CompatibleWithFeatureMap(reference_map);
    const std::size_t trustedBoundary = hasTrustedBoundary
        ? keyframe_index->ReferenceFeatureCount() : reference_map.Size();
    for (std::size_t index = 0; index < reference_map.Features().size();
         ++index) {
        const VisualFeature& feature = reference_map.Features()[index];
        if (hasTrustedBoundary && index >= trustedBoundary &&
            !feature.globally_verified) {
            continue;
        }
        if (feature.lifecycle == VisualFeatureLifecycleState::OBSOLETE ||
            feature.lifecycle == VisualFeatureLifecycleState::REPLACED ||
            !FiniteVector(feature.position)) {
            continue;
        }
        const cv::Mat descriptor = PrimaryDescriptor(feature);
        if (!ValidDescriptor(descriptor)) continue;
        PointRecord point;
        point.position = feature.position;
        point.descriptor = descriptor;
        points.push_back(std::move(point));
    }
    return points;
}

RetroactiveSubmapConfig HistoricalFitConfig(
    const HistoricalRelocalizationConfig& config) {
    RetroactiveSubmapConfig fit;
    fit.minimum_shared_features = config.minimum_matches;
    fit.ransac_iterations = config.ransac_iterations;
    fit.descriptor_ratio = config.descriptor_ratio;
    fit.maximum_descriptor_distance = config.maximum_descriptor_distance;
    fit.maximum_residual_m = config.maximum_residual_m;
    fit.maximum_anchor_rmse_m = config.maximum_rmse_m;
    fit.maximum_final_rmse_m = config.maximum_rmse_m;
    fit.minimum_inlier_ratio = config.minimum_inlier_ratio;
    fit.minimum_spatial_span_m = config.minimum_spatial_span_m;
    fit.minimum_triangle_area_m2 = config.minimum_triangle_area_m2;
    fit.minimum_scale = config.minimum_scale;
    fit.maximum_scale = config.maximum_scale;
    fit.allow_similarity_scale = config.allow_similarity_scale;
    fit.metric_minimum_scale = config.metric_minimum_scale;
    fit.metric_maximum_scale = config.metric_maximum_scale;
    fit.metric_maximum_rmse_m = config.metric_maximum_rmse_m;
    fit.require_mutual_descriptor_match = config.require_mutual_descriptor_match;
    return fit;
}

float MedianDescriptorDistance(const MatchVector& matches) {
    if (matches.empty()) return 0.0f;
    std::vector<int> distances;
    distances.reserve(matches.size());
    for (const Match& match : matches) distances.push_back(match.descriptor_distance);
    const std::size_t middle = distances.size() / 2;
    std::nth_element(distances.begin(), distances.begin() + middle,
                     distances.end());
    if (distances.size() % 2 != 0) {
        return static_cast<float>(distances[middle]);
    }
    const int upper = distances[middle];
    std::nth_element(distances.begin(), distances.begin() + middle - 1,
                     distances.end());
    return 0.5f * static_cast<float>(distances[middle - 1] + upper);
}

bool SegmentKeyEqual(const ExplorationSubmapFrame& a,
                     const ExplorationSubmapFrame& b,
                     const RetroactiveSubmapConfig& config) {
    // A detected SLAM pose jump starts a fresh local trajectory segment even
    // when the Atlas map ID and generation counters did not change. This lets
    // independent visual/history anchors recover either side without treating
    // the jump itself as a valid relative-motion measurement.
    return !b.pose_jump_reset && a.map_id == b.map_id &&
        a.coordinate_revision == b.coordinate_revision &&
        a.bridge_generation == b.bridge_generation &&
        (!config.split_on_visual_recovery_epoch ||
         a.visual_recovery_epoch == b.visual_recovery_epoch);
}

RetroactiveSimilarity FrameBridge(const ExplorationSubmapFrame& frame) {
    RetroactiveSimilarity out;
    out.scale = frame.map_from_local_scale;
    out.rotation = frame.map_from_local.so3().matrix();
    out.translation = frame.map_from_local.translation();
    return out;
}

// A high-quality prior-map pose is still useful for retrospective alignment
// before metric VIO/SLAM has completed initialization.  It is provisional:
// the caller keeps it out of permanent-map updates and lets segment-edge
// cycles validate it before propagating the transform.
RetroactiveSimilarity PriorPoseBridge(
    const ExplorationSubmapFrame& frame) {
    RetroactiveSimilarity out;
    if (!frame.has_anchor || !frame.pose_valid ||
        !IsFiniteTransform(frame.camera_from_local) ||
        !frame.prior_camera_from_map.matrix().allFinite()) {
        return out;
    }
    const Sophus::SE3f map_from_camera =
        frame.prior_camera_from_map.inverse();
    const Sophus::SE3f map_from_local =
        map_from_camera * frame.camera_from_local;
    out.rotation = map_from_local.rotationMatrix();
    out.translation = map_from_local.translation();
    out.scale = 1.0f;
    return out;
}

bool PriorPoseUsable(const ExplorationSubmapFrame& frame,
                     const RetroactiveSubmapConfig& config) {
    return frame.has_anchor && frame.pose_valid &&
        frame.anchor_inliers >= config.minimum_anchor_features &&
        std::isfinite(frame.anchor_reprojection_rmse_px) &&
        frame.anchor_reprojection_rmse_px <=
            config.maximum_anchor_rmse_m * 10.0f &&
        IsFiniteTransform(frame.camera_from_local) &&
        IsFiniteTransform(frame.prior_camera_from_map);
}

bool BetterAnchor(const ExplorationSubmapFrame& candidate,
                  const ExplorationSubmapFrame* current) {
    if (!current) return true;
    if (candidate.anchor_inliers != current->anchor_inliers)
        return candidate.anchor_inliers > current->anchor_inliers;
    return candidate.frame_index < current->frame_index;
}

RetroactiveFramePose PoseForFrame(const ExplorationSubmapFrame& frame,
                                  std::size_t slot,
                                  uint64_t segment_id,
                                  const RetroactiveSimilarity& map_from_local,
                                  bool stable_anchor) {
    RetroactiveFramePose output;
    output.frame_slot = slot;
    output.frame_index = frame.frame_index;
    output.segment_id = segment_id;
    output.map_from_local = map_from_local;
    output.stable_anchor = stable_anchor;
    if (!frame.pose_valid || !IsFiniteTransform(frame.camera_from_local) ||
        !map_from_local.IsFinite() || map_from_local.scale <= 1e-6f) {
        output.reason = "invalid_local_pose";
        return output;
    }
    const Eigen::Matrix3f local_from_camera =
        frame.camera_from_local.so3().matrix();
    const Eigen::Vector3f local_camera_translation =
        frame.camera_from_local.translation();
    const Eigen::Matrix3f camera_from_map_rotation =
        local_from_camera * map_from_local.rotation.transpose();
    // A Sim(3) cannot be represented by Sophus::SE3 directly.  Convert its
    // camera centre first, then retain the rigid camera orientation.  This
    // is equivalent to the exact SE(3) result when scale is one and avoids
    // the common (and incorrect) 1/s translation shortcut for monocular
    // retroactive segments.
    const Eigen::Vector3f local_camera_center =
        -local_from_camera.transpose() * local_camera_translation;
    const Eigen::Vector3f map_camera_center =
        map_from_local.MapPoint(local_camera_center);
    const Eigen::Vector3f camera_from_map_translation =
        -camera_from_map_rotation * map_camera_center;
    if (!camera_from_map_rotation.allFinite() ||
        !camera_from_map_translation.allFinite()) {
        output.reason = "nonfinite_mapped_pose";
        return output;
    }
    output.camera_from_map = Sophus::SE3f(camera_from_map_rotation,
                                          camera_from_map_translation);
    output.resolved = true;
    output.reason = stable_anchor ? "stable_anchor" : "retroactive_registration";
    return output;
}

// Return a historical visual-map transform only for the exact frame that
// supplied that measurement. Neighboring frames require a validated
// segment/frame graph result; raw PnP poses and descriptor-only fits are never
// interpolated or extrapolated.
bool HistoricalTransformForFrame(
    std::size_t frameSlot,
    const std::vector<std::size_t>& candidateIndices,
    const HistoricalAnchorCandidateVector& candidates,
    RetroactiveSimilarity* output,
    bool* candidateConsensusAccepted = nullptr,
    bool* pnpBased = nullptr,
    const ExplorationSubmapFrame* resolvedFrame = nullptr,
    float resolvedSegmentScale = std::numeric_limits<float>::quiet_NaN()) {
    if (!output) return false;
    if (candidateConsensusAccepted) *candidateConsensusAccepted = false;
    if (pnpBased) *pnpBased = false;
    const HistoricalAnchorCandidate* best = nullptr;
    for (const std::size_t candidateIndex : candidateIndices) {
        if (candidateIndex >= candidates.size()) continue;
        const HistoricalAnchorCandidate& candidate = candidates[candidateIndex];
        if (!candidate.accepted || candidate.frame_slot != frameSlot ||
            !candidate.map_from_local.IsFinite()) {
            continue;
        }
        const std::size_t candidateInliers = candidate.pnp_based
            ? candidate.pnp_inliers : candidate.inliers;
        const std::size_t bestInliers = best
            ? (best->pnp_based ? best->pnp_inliers : best->inliers) : 0;
        const float candidateError = candidate.pnp_based
            ? candidate.pnp_rmse_px : candidate.rmse_m;
        const float bestError = best
            ? (best->pnp_based ? best->pnp_rmse_px : best->rmse_m) :
              std::numeric_limits<float>::infinity();
        if (!best || candidateInliers > bestInliers ||
            (candidateInliers == bestInliers && candidateError < bestError)) {
            best = &candidate;
        }
    }
    if (!best) return false;
    const bool useSegmentConsensus = best->segment_consensus_accepted &&
        best->segment_map_from_local.IsFinite();
    // Start from the exact frame measurement so its camera centre/orientation
    // are retained. If this segment has a validated placement, express that
    // exact pose at the resolved segment scale. No measurement is copied to a
    // neighboring frame.
    *output = best->map_from_local;
    if (resolvedFrame && std::isfinite(resolvedSegmentScale) &&
        resolvedSegmentScale > 1e-6f &&
        resolvedFrame->pose_valid &&
        IsFiniteTransform(resolvedFrame->camera_from_local)) {
        const Eigen::Vector3f localCameraCenter =
            CameraCenterInLocal(*resolvedFrame);
        const Eigen::Vector3f mapCameraCenter =
            best->map_from_local.MapPoint(localCameraCenter);
        output->scale = resolvedSegmentScale;
        output->translation = mapCameraCenter - resolvedSegmentScale *
            output->rotation * localCameraCenter;
    } else if (useSegmentConsensus) {
        *output = best->segment_map_from_local;
    }
    if (!output->IsFinite()) return false;
    if (candidateConsensusAccepted) {
        *candidateConsensusAccepted = useSegmentConsensus ||
            best->exact_pose_consensus_accepted;
    }
    if (pnpBased) *pnpBased = best->pnp_based;
    return true;
}

struct SegmentPoseAnchor {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    std::size_t frame_slot = 0;
    Eigen::Vector3f local_center = Eigen::Vector3f::Zero();
    Eigen::Vector3f map_center = Eigen::Vector3f::Zero();
    Eigen::Matrix3f map_from_local_rotation = Eigen::Matrix3f::Identity();
    std::size_t inliers = 0;
    bool online_prior = false;
};
using SegmentPoseAnchorVector = std::vector<SegmentPoseAnchor,
    Eigen::aligned_allocator<SegmentPoseAnchor>>;

struct SegmentPoseAlignment {
    bool valid = false;
    RetroactiveSimilarity transform;
    std::vector<std::size_t> anchor_slots;
    std::size_t inliers = 0;
    float rmse = 0.0f;
    bool provisional = false;
};

// Independent map-frame poses constrain both sides of a camera-centre
// baseline. Their orientations retain the otherwise unobservable rotation
// around a straight aisle. A single prior pose never seeds a whole segment.
SegmentPoseAlignment FitSegmentPoseAnchors(
    const ExplorationSubmap& archive,
    const RetroactiveSegmentInfo& segment,
    const SegmentPoseAnchorVector& allAnchors,
    const RetroactiveSubmapConfig& config, bool metricReady) {
    SegmentPoseAlignment result;
    const HistoricalRelocalizationConfig& gates =
        config.historical_relocalization;
    const std::size_t minimumSupport = static_cast<std::size_t>(std::max(
        3, gates.minimum_consistent_pnp_anchors));
    if (allAnchors.size() < minimumSupport) return result;
    // Bound the hypothesis scoring while retaining camera poses throughout
    // the time range rather than just the strongest short-lived cluster.
    SegmentPoseAnchorVector anchors;
    const std::size_t maximumAnchors = 128;
    const std::size_t count = std::min(maximumAnchors, allAnchors.size());
    for (std::size_t i = 0; i < count; ++i) {
        anchors.push_back(allAnchors[i * (allAnchors.size() - 1) /
                                    (count - 1)]);
    }
    const RetroactiveSubmapConfig fitConfig = MetricFitConfig(config,
                                                              metricReady);
    const float maximumRmse = metricReady
        ? fitConfig.maximum_anchor_rmse_m
        : gates.maximum_anchor_translation_disagreement_m;
    const float maximumResidual = std::min(
        gates.maximum_anchor_translation_disagreement_m,
        2.0f * maximumRmse);
    const auto Support = [&](const RetroactiveSimilarity& transform) {
        std::vector<std::size_t> support;
        for (std::size_t i = 0; i < anchors.size(); ++i) {
            if ((transform.MapPoint(anchors[i].local_center) -
                 anchors[i].map_center).norm() <= maximumResidual &&
                RotationAngleDeg(transform.rotation,
                    anchors[i].map_from_local_rotation) <=
                    gates.maximum_anchor_rotation_disagreement_deg) {
                support.push_back(i);
            }
        }
        return support;
    };
    std::vector<RetroactiveSimilarity> hypotheses;
    std::vector<std::size_t> bestSupport;
    float bestSum = std::numeric_limits<float>::infinity();
    uint32_t state = 0x734ea12du;
    const auto Next = [&state](std::size_t size) {
        state = state * 1664525u + 1013904223u;
        return static_cast<std::size_t>(state >> 8) % size;
    };
    for (int iteration = 0; iteration < config.ransac_iterations; ++iteration) {
        const std::size_t first = Next(anchors.size());
        const std::size_t second = Next(anchors.size());
        if (first == second) continue;
        const float localBaseline =
            (anchors[first].local_center - anchors[second].local_center).norm();
        const float mapBaseline =
            (anchors[first].map_center - anchors[second].map_center).norm();
        if (localBaseline < config.pose_anchor_minimum_local_baseline_m ||
            mapBaseline < gates.pnp_scale_minimum_map_baseline_m) continue;
        RetroactiveSimilarity hypothesis;
        hypothesis.scale = fitConfig.allow_similarity_scale
            ? mapBaseline / localBaseline : 1.0f;
        hypothesis.rotation = anchors[first].map_from_local_rotation;
        hypothesis.translation = anchors[first].map_center -
            hypothesis.scale * hypothesis.rotation * anchors[first].local_center;
        if (!SimilarityUsable(hypothesis, fitConfig)) continue;
        hypotheses.push_back(hypothesis);
        const std::vector<std::size_t> support = Support(hypothesis);
        float sum = 0.0f;
        for (const std::size_t index : support) {
            sum += (hypothesis.MapPoint(anchors[index].local_center) -
                    anchors[index].map_center).squaredNorm();
        }
        if (support.size() > bestSupport.size() ||
            (support.size() == bestSupport.size() && sum < bestSum)) {
            bestSupport = support;
            bestSum = sum;
        }
    }
    if (bestSupport.size() < minimumSupport) return result;
    Eigen::Vector3f localMean = Eigen::Vector3f::Zero();
    Eigen::Vector3f mapMean = Eigen::Vector3f::Zero();
    Eigen::Matrix3f rotationSum = Eigen::Matrix3f::Zero();
    for (const std::size_t index : bestSupport) {
        localMean += anchors[index].local_center;
        mapMean += anchors[index].map_center;
        rotationSum += anchors[index].map_from_local_rotation;
    }
    localMean /= static_cast<float>(bestSupport.size());
    mapMean /= static_cast<float>(bestSupport.size());
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(rotationSum,
        Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3f correction = Eigen::Matrix3f::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0f) {
        correction(2, 2) = -1.0f;
    }
    result.transform.rotation = svd.matrixU() * correction *
                                svd.matrixV().transpose();
    float numerator = 0.0f;
    float denominator = 0.0f;
    for (const std::size_t index : bestSupport) {
        const Eigen::Vector3f localDelta = anchors[index].local_center - localMean;
        numerator += (anchors[index].map_center - mapMean).dot(
            result.transform.rotation * localDelta);
        denominator += localDelta.squaredNorm();
    }
    if (denominator < 1e-6f) return result;
    result.transform.scale = fitConfig.allow_similarity_scale
        ? numerator / denominator : 1.0f;
    result.transform.translation = mapMean - result.transform.scale *
        result.transform.rotation * localMean;
    if (!SimilarityUsable(result.transform, fitConfig)) return result;
    bestSupport = Support(result.transform);
    if (bestSupport.size() < minimumSupport ||
        bestSupport.size() * 3 < anchors.size() * 2) return result;
    std::vector<bool> inBest(anchors.size(), false);
    HistoricalAnchorCandidateVector baselineCandidates;
    std::vector<std::size_t> baselineIndices;
    float squaredResidual = 0.0f;
    int firstFrame = std::numeric_limits<int>::max();
    int lastFrame = std::numeric_limits<int>::min();
    std::size_t onlineSupport = 0;
    for (const std::size_t index : bestSupport) {
        inBest[index] = true;
        const SegmentPoseAnchor& anchor = anchors[index];
        const ExplorationSubmapFrame& frame = archive.Frames()[anchor.frame_slot];
        firstFrame = std::min(firstFrame, frame.frame_index);
        lastFrame = std::max(lastFrame, frame.frame_index);
        squaredResidual += (result.transform.MapPoint(anchor.local_center) -
                            anchor.map_center).squaredNorm();
        HistoricalAnchorCandidate candidate;
        candidate.frame_slot = anchor.frame_slot;
        candidate.accepted = candidate.pnp_based = true;
        candidate.map_from_local.rotation = anchor.map_from_local_rotation;
        candidate.map_from_local.translation = anchor.map_center -
            anchor.map_from_local_rotation * anchor.local_center;
        baselineIndices.push_back(baselineCandidates.size());
        baselineCandidates.push_back(candidate);
        result.anchor_slots.push_back(anchor.frame_slot);
        result.inliers += anchor.inliers;
        if (anchor.online_prior) ++onlineSupport;
    }
    const float requiredSpan = static_cast<float>(std::max(
        0, segment.last_frame_index - segment.first_frame_index)) *
        gates.minimum_consistent_anchor_temporal_span_ratio;
    result.rmse = std::sqrt(squaredResidual /
                           static_cast<float>(bestSupport.size()));
    if (result.rmse > maximumRmse) return result;
    if (lastFrame - firstFrame < requiredSpan) {
        if (!metricReady || onlineSupport < minimumSupport) return result;
        // A short, scale-observable cluster supports its local motion only.
        // Preserve a diagnostic full-segment extrapolation without claiming
        // that the distant tail or its MapPoints have passed a global audit.
        result.provisional = true;
    }
    // A second comparable global-pose cluster is ambiguous, even when the
    // largest one alone meets the residual and frame-count gates.
    std::size_t secondSupport = 0;
    for (const RetroactiveSimilarity& hypothesis : hypotheses) {
        std::size_t support = 0;
        for (const std::size_t index : Support(hypothesis)) {
            if (!inBest[index]) ++support;
        }
        secondSupport = std::max(secondSupport, support);
    }
    if (secondSupport > 0 &&
        (bestSupport.size() < secondSupport + 2 ||
         static_cast<float>(bestSupport.size()) /
             static_cast<float>(secondSupport) <
                 gates.pnp_consensus_minimum_dominance_ratio)) return result;
    if (fitConfig.allow_similarity_scale) {
        HistoricalRelocalizationConfig scaleGates = gates;
        scaleGates.minimum_scale = fitConfig.minimum_scale;
        scaleGates.maximum_scale = fitConfig.maximum_scale;
        scaleGates.pnp_scale_minimum_local_baseline_m =
            config.pose_anchor_minimum_local_baseline_m;
        const HistoricalPnpScaleEstimate baselineAudit =
            EstimateHistoricalPnpSegmentScale(archive, baselineIndices,
                                              baselineCandidates, scaleGates);
        if (!baselineAudit.valid || std::abs(std::log(
                baselineAudit.scale / result.transform.scale)) >
                gates.maximum_anchor_log_scale_disagreement) return result;
    }
    result.valid = true;
    return result;
}

}  // namespace

bool RetroactiveSimilarity::IsFinite() const {
    return std::isfinite(scale) && scale > 0.0f && rotation.allFinite() &&
        translation.allFinite() &&
        std::abs(rotation.determinant() - 1.0f) < 1e-2f;
}

Eigen::Vector3f RetroactiveSimilarity::MapPoint(
    const Eigen::Vector3f& point) const {
    return scale * rotation * point + translation;
}

RetroactiveSimilarity RetroactiveSimilarity::Inverse() const {
    RetroactiveSimilarity out;
    out.scale = 1.0f / scale;
    out.rotation = rotation.transpose();
    out.translation = -out.scale * out.rotation * translation;
    return out;
}

RetroactiveSimilarity RetroactiveSimilarity::Compose(
    const RetroactiveSimilarity& right) const {
    RetroactiveSimilarity out;
    out.scale = scale * right.scale;
    out.rotation = rotation * right.rotation;
    out.translation = scale * rotation * right.translation + translation;
    return out;
}

const char* RetroactiveSegmentStatusName(RetroactiveSegmentStatus status) {
    switch (status) {
        case RetroactiveSegmentStatus::ANCHORED: return "anchored";
        case RetroactiveSegmentStatus::PROPAGATED: return "propagated";
        case RetroactiveSegmentStatus::REJECTED: return "rejected";
        case RetroactiveSegmentStatus::UNRESOLVED: return "unresolved";
    }
    return "unresolved";
}

void RetroactiveSubmapResult::Clear() {
    segments.clear();
    transforms.clear();
    poses.clear();
    historical_candidates.clear();
    report = RetroactiveRegistrationReport();
}

bool RetroactiveSubmapRegistration::RelocalizeHistoricalFrames(
    const ExplorationSubmap& archive,
    const VisualFeatureMap& reference_map,
    const HistoricalRelocalizationConfig& config,
    HistoricalAnchorCandidateVector* output,
    HistoricalRelocalizationReport* report,
    std::string* error,
    const VisualCameraModel* camera,
    const VisualKeyframeIndex* keyframe_index) {
    if (!output) {
        if (error) *error = "historical relocalization output is null";
        return false;
    }
    output->clear();
    HistoricalRelocalizationReport localReport;
    if (report) *report = localReport;
    if (!config.enabled) {
        if (error) error->clear();
        return true;
    }
    if (config.maximum_candidates == 0 || config.minimum_matches < 3 ||
        config.ransac_iterations <= 0 ||
        config.pnp_minimum_inliers < 4 ||
        config.pnp_tentative_minimum_inliers < 4 ||
        !std::isfinite(config.pnp_minimum_inlier_ratio) ||
        config.pnp_minimum_inlier_ratio <= 0.0f ||
        config.pnp_minimum_inlier_ratio > 1.0f ||
        !std::isfinite(config.pnp_tentative_minimum_inlier_ratio) ||
        config.pnp_tentative_minimum_inlier_ratio <= 0.0f ||
        config.pnp_tentative_minimum_inlier_ratio > 1.0f ||
        !std::isfinite(config.pnp_maximum_rmse_px) ||
        config.pnp_maximum_rmse_px <= 0.0f ||
        !std::isfinite(config.pnp_minimum_spatial_coverage) ||
        config.pnp_minimum_spatial_coverage < 0.0f ||
        config.pnp_minimum_spatial_coverage > 1.0f ||
        !std::isfinite(config.pnp_tentative_minimum_spatial_coverage) ||
        config.pnp_tentative_minimum_spatial_coverage < 0.0f ||
        config.pnp_tentative_minimum_spatial_coverage > 1.0f ||
        config.pnp_tentative_minimum_inliers > config.pnp_minimum_inliers ||
        config.pnp_tentative_minimum_inlier_ratio >
            config.pnp_minimum_inlier_ratio ||
        config.pnp_tentative_minimum_spatial_coverage >
            config.pnp_minimum_spatial_coverage ||
        config.pnp_ransac_iterations <= 0 ||
        !std::isfinite(config.pnp_ransac_reprojection_error_px) ||
        config.pnp_ransac_reprojection_error_px <= 0.0f ||
        config.maximum_scale < config.minimum_scale ||
        config.minimum_scale <= 0.0f ||
        !std::isfinite(config.descriptor_ratio) ||
        config.descriptor_ratio <= 0.0f || config.descriptor_ratio >= 1.0f ||
        config.maximum_descriptor_distance < 0 ||
        !std::isfinite(config.maximum_residual_m) ||
        config.maximum_residual_m <= 0.0f ||
        !std::isfinite(config.maximum_rmse_m) || config.maximum_rmse_m <= 0.0f ||
        !std::isfinite(config.minimum_inlier_ratio) ||
        config.minimum_inlier_ratio <= 0.0f || config.minimum_inlier_ratio > 1.0f ||
        !std::isfinite(config.minimum_spatial_span_m) ||
        config.minimum_spatial_span_m < 0.0f ||
        !std::isfinite(config.minimum_triangle_area_m2) ||
        config.minimum_triangle_area_m2 < 0.0f) {
        if (error) *error = "invalid historical relocalization configuration";
        return false;
    }
    if (archive.Frames().empty()) {
        if (error) error->clear();
        return true;
    }

    // A calibrated archived PnP result can only be trusted against a map with
    // explicit immutable-prefix provenance. Without a compatible index there
    // is no way to distinguish original landmarks from observations appended
    // by a prior query, so do not let this replay validate the map against
    // itself. Non-camera synthetic/descriptor-only callers retain the legacy
    // 3-D fit path below.
    if (camera && (!keyframe_index ||
                   !keyframe_index->CompatibleWithFeatureMap(reference_map))) {
        if (error) error->clear();
        return true;
    }

    const PointVector reference_points = GatherReferencePoints(
        reference_map, keyframe_index);
    if (reference_points.empty()) {
        if (error) *error = "reference map has no trusted visual features";
        return false;
    }
    const RetroactiveSubmapConfig fitConfig = HistoricalFitConfig(config);
    std::unique_ptr<VisualLocalizer> archivedLocalizer;
    if (camera && config.use_reference_pnp) {
        VisualLocalizationConfig localizationConfig;
        localizationConfig.max_hamming_distance =
            std::max(1, config.maximum_descriptor_distance);
        localizationConfig.descriptor_ratio = config.descriptor_ratio;
        const int pnpMinimumInliers = std::max(4, config.pnp_minimum_inliers);
        localizationConfig.minimum_descriptor_matches =
            std::max(pnpMinimumInliers, config.minimum_matches);
        localizationConfig.minimum_inliers = pnpMinimumInliers;
        localizationConfig.projection_minimum_inliers =
            localizationConfig.minimum_inliers;
        localizationConfig.minimum_inlier_ratio = std::max(
            0.01f, std::min(1.0f, config.pnp_minimum_inlier_ratio));
        // LocalizeArchivedFrame uses LocalizeTrackedPixels, which marks the
        // attempt as projection recovery. Keep both ratio gates aligned so it
        // cannot inherit the normal local-tracking recovery relaxation.
        localizationConfig.projection_minimum_inlier_ratio =
            localizationConfig.minimum_inlier_ratio;
        localizationConfig.maximum_reprojection_rmse = std::max(
            0.1f, std::min(3.0f, config.pnp_maximum_rmse_px));
        localizationConfig.minimum_spatial_coverage = std::max(
            0.0f, std::min(1.0f, config.pnp_minimum_spatial_coverage));
        localizationConfig.minimum_positive_depth_ratio = 0.90f;
        // A compatible sidecar separates the immutable reference prefix from
        // appended candidates. With no compatible provenance, historical
        // replay fails closed instead of allowing an updated map to validate
        // itself through unindexed appended landmarks.
        localizationConfig.allow_unindexed_features_for_pose = false;
        localizationConfig.ransac_iterations = std::max(
            20, config.pnp_ransac_iterations);
        localizationConfig.ransac_reprojection_error = std::max(
            0.5f, std::min(3.0f,
                           config.pnp_ransac_reprojection_error_px));
        localizationConfig.record_lifecycle_evidence = false;
        // Preserve only the final PnP inlier identities for cross-frame
        // consensus diagnostics.  The full rows remain transient to this
        // historical-localization call.
        localizationConfig.record_pnp_match_diagnostics = true;
        archivedLocalizer.reset(new VisualLocalizer(
            reference_map, *camera, localizationConfig, keyframe_index));
    }

    for (std::size_t slot = 0; slot < archive.Frames().size(); ++slot) {
        ++localReport.frames_considered;
        const ExplorationSubmapFrame& frame = archive.Frames()[slot];
        if (config.skip_existing_anchors &&
            (frame.bridge_stable || frame.has_anchor)) {
            ++localReport.skipped_existing_anchors;
            continue;
        }
        if (output->size() >= config.maximum_candidates) {
            ++localReport.truncated_frames;
            continue;
        }

        HistoricalAnchorCandidate candidate;
        candidate.frame_slot = slot;
        candidate.frame_index = frame.frame_index;
        candidate.timestamp = frame.timestamp;
        candidate.map_id = frame.map_id;
        candidate.coordinate_revision = frame.coordinate_revision;
        candidate.visual_recovery_epoch = frame.visual_recovery_epoch;
        candidate.bridge_generation = frame.bridge_generation;

        const PointVector source_points = GatherFramePoints(frame);
        candidate.source_features = source_points.size();
        if (!source_points.empty()) ++localReport.frames_with_geometry;

        // Prefer a direct image-to-reference-map PnP anchor whenever the
        // archive carries a calibrated camera model. It uses every archived
        // pixel/descriptor, including features without a local MapPoint, and
        // therefore remains useful precisely in the SLAM-only intervals that
        // motivated this retrospective pass.
        if (archivedLocalizer && frame.pose_valid &&
            IsFiniteTransform(frame.camera_from_local)) {
            VisualArchivedFrameRelocalizationConfig pnpConfig;
            pnpConfig.maximum_descriptor_distance =
                config.maximum_descriptor_distance;
            pnpConfig.descriptor_ratio = config.descriptor_ratio;
            pnpConfig.minimum_descriptor_matches =
                std::max(std::max(20, config.pnp_minimum_inliers),
                         config.minimum_matches);
            pnpConfig.require_mutual_descriptor_match =
                config.require_mutual_descriptor_match;
            pnpConfig.trusted_map_features_only = true;
            const VisualArchivedFrameRelocalizationResult pnp =
                archivedLocalizer->LocalizeArchivedFrame(frame, pnpConfig);
            candidate.descriptor_matches = static_cast<std::size_t>(
                std::max(0, pnp.localization.descriptor_matches));
            candidate.pnp_inliers = static_cast<std::size_t>(
                std::max(0, pnp.localization.inliers));
            candidate.pnp_rmse_px = pnp.localization.reprojection_rmse;
            candidate.pnp_spatial_coverage = pnp.localization.spatial_coverage;
            candidate.pnp_positive_depth_ratio =
                pnp.localization.positive_depth_ratio;
            candidate.inlier_ratio = pnp.localization.inlier_ratio;
            candidate.pnp_inlier_feature_indices.clear();
            for (const VisualPnPMatchDiagnostic& diagnostic :
                 pnp.localization.pnp_match_diagnostics) {
                if (diagnostic.used_for_pnp && diagnostic.inlier &&
                    diagnostic.feature_index >= 0) {
                    candidate.pnp_inlier_feature_indices.push_back(
                        diagnostic.feature_index);
                }
            }
            std::sort(candidate.pnp_inlier_feature_indices.begin(),
                      candidate.pnp_inlier_feature_indices.end());
            candidate.pnp_inlier_feature_indices.erase(
                std::unique(candidate.pnp_inlier_feature_indices.begin(),
                            candidate.pnp_inlier_feature_indices.end()),
                candidate.pnp_inlier_feature_indices.end());
            candidate.median_descriptor_distance = 0.0f;
            candidate.pnp_rejection_reason =
                pnp.localization.rejection_reason.empty()
                    ? (pnp.localization.accepted ? "none" : "unspecified")
                    : pnp.localization.rejection_reason;
            const bool solvedPnpHypothesis = pnp.localization.solved &&
                pnp.map_from_local_valid &&
                pnp.localization.T_camera_map.matrix().allFinite() &&
                pnp.map_from_local.matrix().allFinite();
            if (solvedPnpHypothesis) {
                candidate.pnp_hypothesis_valid = true;
                candidate.pnp_map_from_local = RetroactiveSimilarity();
                candidate.pnp_map_from_local.rotation =
                    pnp.map_from_local.rotationMatrix();
                candidate.pnp_map_from_local.translation =
                    pnp.map_from_local.translation();
                candidate.pnp_map_from_local.scale = 1.0f;
            }
            if (pnp.localization.accepted && solvedPnpHypothesis) {
                candidate.map_from_local = candidate.pnp_map_from_local;
                candidate.segment_map_from_local = candidate.map_from_local;
                candidate.inliers = candidate.pnp_inliers;
                candidate.rmse_m = 0.0f;
                candidate.spatial_span_m = source_points.empty()
                    ? 0.0f : InlierSpan(source_points, MatchVector());
                candidate.accepted = true;
                candidate.pnp_based = true;
                candidate.reason = "historical_reference_pnp_anchor";
                ++localReport.accepted;
                output->push_back(std::move(candidate));
                continue;
            }
            const bool tentativePnpQuality = solvedPnpHypothesis &&
                pnp.localization.inliers >=
                    config.pnp_tentative_minimum_inliers &&
                std::isfinite(pnp.localization.inlier_ratio) &&
                pnp.localization.inlier_ratio >=
                    config.pnp_tentative_minimum_inlier_ratio &&
                std::isfinite(pnp.localization.reprojection_rmse) &&
                pnp.localization.reprojection_rmse <=
                    config.pnp_maximum_rmse_px &&
                std::isfinite(pnp.localization.spatial_coverage) &&
                pnp.localization.spatial_coverage >=
                    config.pnp_tentative_minimum_spatial_coverage &&
                std::isfinite(pnp.localization.positive_depth_ratio) &&
                pnp.localization.positive_depth_ratio >= 0.90f;
            if (tentativePnpQuality) {
                // Preserve this pose as an unaccepted hypothesis. It cannot
                // resolve its own frame or enter the segment graph until the
                // multi-frame audits below promote it.
                candidate.map_from_local = candidate.pnp_map_from_local;
                candidate.segment_map_from_local = candidate.map_from_local;
                candidate.inliers = candidate.pnp_inliers;
                candidate.rmse_m = 0.0f;
                candidate.pnp_based = true;
                candidate.pnp_tentative = true;
                candidate.reason = "tentative_historical_reference_pnp";
                ++localReport.tentative;
                output->push_back(std::move(candidate));
                continue;
            }
            // Keep the PnP diagnostic in the candidate record when it fails;
            // the descriptor-only fallback below may still recover a useful
            // 3-D similarity from archived MapPoints.
            if (candidate.descriptor_matches < static_cast<std::size_t>(
                    std::max(3, config.minimum_matches))) {
                candidate.reason = pnp.rejection_reason.empty()
                    ? "insufficient_descriptor_matches"
                    : pnp.rejection_reason;
                ++localReport.rejected;
                output->push_back(std::move(candidate));
                continue;
            }
        }
        if (source_points.size() < static_cast<std::size_t>(
                std::max(3, config.minimum_matches))) {
            candidate.reason = "insufficient_historical_features";
            ++localReport.insufficient_features;
            ++localReport.rejected;
            output->push_back(std::move(candidate));
            continue;
        }

        const MatchVector matches = BuildMatches(source_points,
                                                  reference_points,
                                                  fitConfig);
        candidate.descriptor_matches = matches.size();
        candidate.median_descriptor_distance = MedianDescriptorDistance(matches);
        if (matches.size() < static_cast<std::size_t>(
                std::max(3, config.minimum_matches))) {
            candidate.reason = "insufficient_descriptor_matches";
            ++localReport.rejected;
            output->push_back(std::move(candidate));
            continue;
        }

        const RetroactiveSubmapConfig frameFitConfig =
            MetricFitConfig(fitConfig, frame.metric_ready);
        const Fit fit = RobustFit(source_points, reference_points, matches,
                                  frameFitConfig, true);
        candidate.inliers = fit.inliers.size();
        candidate.inlier_ratio = static_cast<float>(candidate.inliers) /
            static_cast<float>(std::max<std::size_t>(1, matches.size()));
        candidate.rmse_m = std::isfinite(fit.rmse) ? fit.rmse : 0.0f;
        candidate.spatial_span_m = fit.span;
        candidate.map_from_local = fit.transform;
        if (!fit.valid) {
            if (candidate.inliers < static_cast<std::size_t>(
                    std::max(3, config.minimum_matches))) {
                candidate.reason = "insufficient_ransac_inliers";
            } else if (candidate.inlier_ratio < config.minimum_inlier_ratio) {
                candidate.reason = "low_historical_inlier_ratio";
            } else if (!std::isfinite(fit.rmse) ||
                       fit.rmse > config.maximum_rmse_m) {
                candidate.reason = "historical_reprojection_rmse_gate";
            } else if (fit.span < config.minimum_spatial_span_m) {
                candidate.reason = "insufficient_historical_spatial_span";
            } else {
                candidate.reason = "historical_similarity_gate";
            }
            ++localReport.rejected;
            output->push_back(std::move(candidate));
            continue;
        }
        if (!candidate.map_from_local.IsFinite()) {
            candidate.reason = "nonfinite_historical_transform";
            ++localReport.rejected;
            output->push_back(std::move(candidate));
            continue;
        }

        candidate.accepted = true;
        candidate.segment_map_from_local = candidate.map_from_local;
        candidate.reason = "historical_reference_map_anchor";
        ++localReport.accepted;
        output->push_back(std::move(candidate));
    }
    localReport.candidates = output->size();
    if (report) *report = localReport;
    if (error) error->clear();
    return true;
}

bool RetroactiveSubmapRegistration::BuildRetroactiveObservations(
    const ExplorationSubmap& archive,
    const RetroactiveSubmapResult& registration,
    VisualFeatureObservationVector* output,
    RetroactiveObservationReport* report,
    bool includeStableFrames,
    std::string* error) {
    if (!output) {
        if (error) *error = "retroactive observation output is null";
        return false;
    }
    output->clear();
    RetroactiveObservationReport localReport;
    localReport.input_frames = archive.Frames().size();
    if (registration.poses.size() < archive.Frames().size()) {
        if (error) {
            *error = "retroactive registration has no pose for every archive frame";
        }
        return false;
    }

    // Historical candidates provide an anchor-age estimate for the optional
    // conservative segment gate.  A frame without a nearby candidate keeps
    // its archived age, which correctly prevents it from passing that gate.
    std::unordered_map<uint64_t, std::vector<std::size_t>> anchorSlots;
    for (const HistoricalAnchorCandidate& candidate :
             registration.historical_candidates) {
        if (!candidate.accepted) continue;
        anchorSlots[candidate.map_id ^
                    (candidate.coordinate_revision * 0x9e3779b97f4a7c15ULL)]
            .push_back(candidate.frame_slot);
    }

    for (std::size_t slot = 0; slot < archive.Frames().size(); ++slot) {
        const ExplorationSubmapFrame& frame = archive.Frames()[slot];
        const RetroactiveFramePose& pose = registration.poses[slot];
        if (!pose.resolved || !pose.map_from_local.IsFinite()) {
            ++localReport.unresolved_frames;
            continue;
        }
        ++localReport.resolved_frames;
        // A temporal bridge (and any visual-edge descendants seeded by it)
        // only gives a provisional coordinate placement. Do not convert its
        // observations into persistent-map evidence, even if an archived
        // frame happened to carry the general update-eligible flag.
        if (pose.reason.find("temporal_") != std::string::npos ||
            pose.reason.find("provisional_") != std::string::npos) {
            ++localReport.skipped_provisional_frames;
            continue;
        }
        if (!includeStableFrames && frame.bridge_stable) {
            ++localReport.skipped_stable_frames;
            continue;
        }
        // Retrospective registration can recover a frame that was not
        // eligible during the online pass.  Admit such a frame only when the
        // posterior registration itself supplied a validated placement:
        // `retroactive_registration` is produced by an anchored/propagated
        // segment whose scale/cycle/pose-graph gates passed, while a
        // historical PnP frame must carry the independent segment consensus
        // flag.  Descriptor-only, temporal and provisional placements remain
        // diagnostic-only.  Stable online frames are still omitted here so
        // the ordinary SessionSubmap path remains the sole source for them.
        const bool posteriorRegistrationAudited =
            pose.reason == "retroactive_registration" ||
            (pose.reason == "historical_pnp_anchor" &&
             pose.historical_pnp_consensus);
        if (!frame.map_update_eligible && !posteriorRegistrationAudited) {
            ++localReport.skipped_ineligible_frames;
            ++localReport.skipped_unreliable_resolved_frames;
            continue;
        }
        if (!frame.map_update_eligible && posteriorRegistrationAudited) {
            ++localReport.retroactive_audited_frames;
        }
        if (!frame.metric_ready) {
            ++localReport.skipped_non_metric_frames;
            continue;
        }

        int nearestAnchorAge = frame.observations.empty()
            ? -1 : frame.observations.front().anchor_age_frames;
        const uint64_t anchorKey =
            frame.map_id ^ (frame.coordinate_revision *
                            0x9e3779b97f4a7c15ULL);
        const auto anchorIt = anchorSlots.find(anchorKey);
        if (anchorIt != anchorSlots.end()) {
            std::size_t nearest = std::numeric_limits<std::size_t>::max();
            for (const std::size_t anchorSlot : anchorIt->second) {
                const std::size_t distance = anchorSlot > slot
                    ? anchorSlot - slot : slot - anchorSlot;
                nearest = std::min(nearest, distance);
            }
            if (nearest != std::numeric_limits<std::size_t>::max()) {
                nearestAnchorAge = static_cast<int>(std::min<std::size_t>(
                    nearest, static_cast<std::size_t>(std::numeric_limits<int>::max())));
            }
        }

        const Eigen::Matrix3f mapFromLocalRotation =
            pose.map_from_local.rotation;
        const float scale = pose.map_from_local.scale;
        if (!mapFromLocalRotation.allFinite() ||
            !std::isfinite(scale) || scale <= 0.0f) {
            ++localReport.skipped_invalid_geometry;
            continue;
        }
        for (const LocalVisualFeatureObservation& cached : frame.observations) {
            ++localReport.input_observations;
            if (cached.track_id == kInvalidVisualTrackId ||
                cached.geometry_source !=
                    VisualObservationGeometrySource::TRIANGULATED_MAP_POINT ||
                !cached.local_position.allFinite() ||
                !cached.local_camera_center.allFinite() ||
                !cached.pixel.allFinite() ||
                !cached.local_from_camera_rotation.allFinite()) {
                ++localReport.skipped_invalid_geometry;
                continue;
            }
            if (!ValidDescriptor(cached.descriptor)) {
                ++localReport.skipped_missing_descriptor;
                continue;
            }
            const Eigen::Vector3f mapPosition =
                pose.map_from_local.MapPoint(cached.local_position);
            const Eigen::Vector3f mapCameraCenter =
                pose.map_from_local.MapPoint(cached.local_camera_center);
            const Eigen::Matrix3f mapFromCameraRotation =
                mapFromLocalRotation * cached.local_from_camera_rotation;
            if (!mapPosition.allFinite() || !mapCameraCenter.allFinite() ||
                !mapFromCameraRotation.allFinite()) {
                ++localReport.skipped_invalid_geometry;
                continue;
            }

            VisualFeatureObservation observation;
            observation.position = mapPosition;
            observation.camera_center = mapCameraCenter;
            observation.pixel = cached.pixel;
            observation.map_from_camera_rotation = mapFromCameraRotation;
            observation.descriptor = cached.descriptor.clone();
            observation.timestamp = cached.timestamp;
            observation.frame_index = cached.frame_index >= 0
                ? cached.frame_index : frame.frame_index;
            observation.source_id = cached.source_id;
            observation.observation_origin = static_cast<uint8_t>(
                VisualObservationOrigin::RETROACTIVE_RELOCALIZATION);
            observation.track_id = cached.track_id;
            observation.bridge_generation = frame.bridge_generation;
            observation.segment_id = pose.segment_id;
            observation.anchor_age_frames = nearestAnchorAge;
            observation.triangulation_observations =
                cached.triangulation_observations;
            observation.local_position_uncertainty_m =
                cached.local_position_uncertainty_m >= 0.0f
                    ? scale * cached.local_position_uncertainty_m : -1.0f;
            observation.position_uncertainty_m =
                observation.local_position_uncertainty_m;
            observation.has_camera_center = true;
            observation.has_projection_geometry = true;
            observation.geometry_source =
                VisualObservationGeometrySource::TRIANGULATED_MAP_POINT;
            output->push_back(std::move(observation));
            ++localReport.output_observations;
        }
    }
    if (report) *report = localReport;
    if (error) error->clear();
    return true;
}

bool RetroactiveSubmapRegistration::Register(
    const ExplorationSubmap& archive,
    const RetroactiveSubmapConfig& config,
    RetroactiveSubmapResult* output,
    const VisualFeatureMap* reference_map,
    std::string* error,
    const VisualCameraModel* reference_camera,
    const VisualKeyframeIndex* reference_keyframe_index) {
    if (!output) {
        if (error) *error = "retroactive output is null";
        return false;
    }
    output->Clear();
    const ExplorationSubmapFrameVector& frames = archive.Frames();
    if (frames.empty()) {
        if (error) *error = "exploration submap is empty";
        return true;
    }
    HistoricalRelocalizationConfig historicalConfig =
        config.historical_relocalization;
    historicalConfig.metric_minimum_scale = std::max(
        historicalConfig.metric_minimum_scale, config.metric_minimum_scale);
    historicalConfig.metric_maximum_scale = std::min(
        historicalConfig.metric_maximum_scale, config.metric_maximum_scale);
    historicalConfig.metric_maximum_rmse_m = std::min(
        historicalConfig.metric_maximum_rmse_m, config.metric_maximum_rmse_m);
    const auto FinitePositive = [](float value) {
        return std::isfinite(value) && value > 0.0f;
    };
    const auto FiniteNonNegative = [](float value) {
        return std::isfinite(value) && value >= 0.0f;
    };
    if (config.minimum_shared_features < 3 || config.ransac_iterations <= 0 ||
        !FiniteNonNegative(config.temporal_bridge_max_local_step_m) ||
        !FinitePositive(config.pose_anchor_minimum_local_baseline_m) ||
        historicalConfig.minimum_consistent_pnp_anchors < 3 ||
        historicalConfig.minimum_consistent_descriptor_anchors < 2 ||
        historicalConfig.strong_single_descriptor_anchor_minimum_inliers < 3 ||
        !std::isfinite(historicalConfig
                           .strong_single_descriptor_anchor_minimum_inlier_ratio) ||
        historicalConfig.strong_single_descriptor_anchor_minimum_inlier_ratio <=
            0.0f ||
        historicalConfig.strong_single_descriptor_anchor_minimum_inlier_ratio >
            1.0f ||
        config.minimum_reference_map_anchor_inliers < 3 ||
        !std::isfinite(config.minimum_reference_map_anchor_inlier_ratio) ||
        config.minimum_reference_map_anchor_inlier_ratio <= 0.0f ||
        config.minimum_reference_map_anchor_inlier_ratio > 1.0f ||
        !FinitePositive(config.minimum_scale) ||
        !FinitePositive(config.maximum_scale) ||
        config.maximum_scale < config.minimum_scale ||
        !FinitePositive(config.metric_minimum_scale) ||
        !FinitePositive(config.metric_maximum_scale) ||
        config.metric_maximum_scale < config.metric_minimum_scale ||
        !FinitePositive(config.metric_maximum_rmse_m) ||
        !FinitePositive(historicalConfig.metric_minimum_scale) ||
        !FinitePositive(historicalConfig.metric_maximum_scale) ||
        historicalConfig.metric_maximum_scale <
            historicalConfig.metric_minimum_scale ||
        !FinitePositive(historicalConfig.metric_maximum_rmse_m) ||
        !FinitePositive(historicalConfig.pnp_scale_minimum_local_baseline_m) ||
        !FinitePositive(historicalConfig.pnp_scale_minimum_map_baseline_m) ||
        !FiniteNonNegative(historicalConfig.pnp_scale_maximum_log_mad) ||
        !FiniteNonNegative(
            historicalConfig.pnp_scale_maximum_relative_baseline_residual) ||
        !std::isfinite(
            historicalConfig.pnp_consensus_minimum_dominance_ratio) ||
        historicalConfig.pnp_consensus_minimum_dominance_ratio < 1.0f ||
        !std::isfinite(historicalConfig
                           .minimum_consistent_anchor_temporal_span_ratio) ||
        historicalConfig.minimum_consistent_anchor_temporal_span_ratio < 0.0f ||
        historicalConfig.minimum_consistent_anchor_temporal_span_ratio > 1.0f ||
        !FiniteNonNegative(
            historicalConfig.maximum_anchor_translation_disagreement_m) ||
        !FiniteNonNegative(
            historicalConfig.maximum_anchor_rotation_disagreement_deg) ||
        !FiniteNonNegative(
            historicalConfig.maximum_anchor_log_scale_disagreement)) {
        if (error) *error = "invalid retroactive registration configuration";
        return false;
    }
    const bool hasTrustedReferenceBoundary = reference_map &&
        reference_keyframe_index &&
        reference_keyframe_index->CompatibleWithFeatureMap(*reference_map);
    const PointVector trustedReferencePoints = reference_map &&
        (!reference_camera || hasTrustedReferenceBoundary)
        ? GatherReferencePoints(*reference_map, reference_keyframe_index)
        : PointVector();

    std::vector<SegmentData> segments;
    std::size_t first = 0;
    for (std::size_t i = 1; i <= frames.size(); ++i) {
        if (i == frames.size() || !SegmentKeyEqual(frames[i - 1], frames[i], config)) {
            SegmentData segment;
            segment.info.segment_id = static_cast<uint64_t>(segments.size() + 1);
            segment.info.map_id = frames[first].map_id;
            segment.info.coordinate_revision = frames[first].coordinate_revision;
            segment.info.visual_recovery_epoch = frames[first].visual_recovery_epoch;
            segment.info.bridge_generation = frames[first].bridge_generation;
            segment.info.first_frame_slot = first;
            segment.info.last_frame_slot = i - 1;
            segment.info.first_frame_index = frames[first].frame_index;
            segment.info.last_frame_index = frames[i - 1].frame_index;
            segment.points = GatherSegmentPoints(archive, first, i - 1);
            for (std::size_t slot = first; slot < i; ++slot) {
                segment.metric_ready = segment.metric_ready ||
                    frames[slot].metric_ready;
            }
            segments.push_back(segment);
            first = i;
        }
    }
    output->report.segments = segments.size();
    output->segments.reserve(segments.size());
    for (const SegmentData& segment : segments) output->segments.push_back(segment.info);
    output->transforms.resize(segments.size());
    std::vector<RetroactiveSimilarity> anchorMeasurements(segments.size());
    std::vector<float> anchorWeights(segments.size(), 0.0f);
    std::vector<bool> hasAnchorMeasurement(segments.size(), false);
    std::vector<std::vector<std::size_t>> historicalBySegment(segments.size());
    for (std::size_t i = 0; i < segments.size(); ++i) {
        output->transforms[i].segment = segments[i].info;
        output->transforms[i].status = RetroactiveSegmentStatus::UNRESOLVED;
        output->transforms[i].reason = "no_stable_anchor";
    }

    // Archived-frame relocalization is deliberately kept separate from the
    // existing segment-wide map fit. It provides several independent unary
    // measurements for the graph, and may recover a segment whose pooled
    // feature set is too sparse. Candidates remain diagnostic until the
    // caller performs the downstream observation audit.
    HistoricalRelocalizationReport historicalReport;
    if (reference_map && !reference_map->Empty() &&
        config.historical_relocalization_enabled &&
        config.historical_relocalization.enabled) {
        HistoricalAnchorCandidateVector historicalCandidates;
        std::string historicalError;
        const bool historicalOk = RelocalizeHistoricalFrames(
            archive, *reference_map, historicalConfig,
            &historicalCandidates, &historicalReport, &historicalError,
            reference_camera, reference_keyframe_index);
        if (historicalOk) {
            output->historical_candidates = historicalCandidates;
        }
        // A missing/empty reference map should not invalidate otherwise
        // usable stable-bridge and segment-edge registration. Keep the
        // diagnostic counters when the optional pass declines to run.
    }
    output->report.historical_frames_considered =
        historicalReport.frames_considered;
    output->report.historical_candidates = historicalReport.candidates;
    output->report.historical_accepted = historicalReport.accepted;
    output->report.historical_rejected = historicalReport.rejected;
    output->report.historical_tentative = historicalReport.tentative;
    output->report.historical_tentative_confirmed =
        historicalReport.tentative_confirmed;
    output->report.historical_tentative_segment_confirmed = 0;

    // Map each accepted frame candidate to its contiguous segment. The
    // segment ranges are disjoint, so this is deterministic and does not
    // require any new coordinate-generation assumptions.
    for (std::size_t candidateIndex = 0;
         candidateIndex < output->historical_candidates.size();
         ++candidateIndex) {
        const HistoricalAnchorCandidate& candidate =
            output->historical_candidates[candidateIndex];
        if ((!candidate.accepted && !candidate.pnp_tentative) ||
            candidate.frame_slot >= frames.size()) continue;
        for (std::size_t segmentIndex = 0; segmentIndex < segments.size();
             ++segmentIndex) {
            if (candidate.frame_slot >= segments[segmentIndex].info.first_frame_slot &&
                candidate.frame_slot <= segments[segmentIndex].info.last_frame_slot) {
                historicalBySegment[segmentIndex].push_back(candidateIndex);
                break;
            }
        }
    }

    // Keep direct PnP acceptance separate from segment acceptance. Exact
    // frame poses survive cluster/scale failures; only one sufficiently
    // supported, clearly dominant and scale-valid cluster can constrain the
    // whole local segment or enter the segment graph.
    for (std::size_t segmentIndex = 0;
         segmentIndex < historicalBySegment.size(); ++segmentIndex) {
        std::vector<std::size_t>& candidateIndices =
            historicalBySegment[segmentIndex];
        std::stable_sort(candidateIndices.begin(), candidateIndices.end(),
                         [&output](std::size_t left, std::size_t right) {
            const HistoricalAnchorCandidate& a =
                output->historical_candidates[left];
            const HistoricalAnchorCandidate& b =
                output->historical_candidates[right];
            if (a.rmse_m != b.rmse_m) return a.rmse_m < b.rmse_m;
            if (a.inliers != b.inliers) return a.inliers > b.inliers;
            return a.frame_slot < b.frame_slot;
        });
        if (candidateIndices.empty()) continue;
        const HistoricalAnchorCandidate* descriptorReference = nullptr;
        for (const std::size_t candidateIndex : candidateIndices) {
            HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            candidate.segment_consensus_accepted = false;
            candidate.segment_consensus_reason = "not_evaluated";
            candidate.segment_map_from_local = candidate.map_from_local;
            candidate.segment_scale = candidate.map_from_local.scale;
            if (!candidate.pnp_based && candidate.accepted &&
                (!descriptorReference ||
                 candidate.inliers > descriptorReference->inliers ||
                 (candidate.inliers == descriptorReference->inliers &&
                  candidate.rmse_m < descriptorReference->rmse_m))) {
                descriptorReference = &candidate;
            }
        }

        // A single descriptor-only 3-D fit can be locally plausible in a
        // repeated scene while the rest of its long SLAM segment has drifted.
        // Count independent frames whose transforms agree with the strongest
        // descriptor reference before promoting any of them to a segment
        // anchor. A lone fit is promoted only when its inlier support is much
        // stronger than the ordinary frame-level fit gate.
        std::vector<std::size_t> descriptorConsensusCandidates;
        if (descriptorReference) {
            for (const std::size_t candidateIndex : candidateIndices) {
                const HistoricalAnchorCandidate& candidate =
                    output->historical_candidates[candidateIndex];
                if (!candidate.accepted || candidate.pnp_based) continue;
                const float translationDisagreement = TranslationDifference(
                    candidate.map_from_local,
                    descriptorReference->map_from_local);
                const float rotationDisagreement = RotationAngleDeg(
                    candidate.map_from_local.rotation,
                    descriptorReference->map_from_local.rotation);
                const float scaleDisagreement = std::abs(std::log(
                    std::max(1e-6f, candidate.map_from_local.scale) /
                    std::max(1e-6f,
                             descriptorReference->map_from_local.scale)));
                if (translationDisagreement <=
                        config.historical_relocalization
                            .maximum_anchor_translation_disagreement_m &&
                    rotationDisagreement <=
                        config.historical_relocalization
                            .maximum_anchor_rotation_disagreement_deg &&
                    scaleDisagreement <=
                        config.historical_relocalization
                            .maximum_anchor_log_scale_disagreement) {
                    descriptorConsensusCandidates.push_back(candidateIndex);
                }
            }
        }
        const bool descriptorTemporalSpanSufficient =
            HistoricalAnchorsSpanSegment(
                segments[segmentIndex].info, descriptorConsensusCandidates,
                output->historical_candidates,
                config.historical_relocalization
                    .minimum_consistent_anchor_temporal_span_ratio);
        const bool descriptorMultiFrameConsensus =
            descriptorConsensusCandidates.size() >= static_cast<std::size_t>(
                config.historical_relocalization
                    .minimum_consistent_descriptor_anchors) &&
            descriptorTemporalSpanSufficient;
        const bool descriptorStrongSingleAnchor =
            descriptorConsensusCandidates.size() == 1 &&
            descriptorReference &&
            descriptorReference->inliers >= static_cast<std::size_t>(
                config.historical_relocalization
                    .strong_single_descriptor_anchor_minimum_inliers) &&
            descriptorReference->inlier_ratio >=
                config.historical_relocalization
                    .strong_single_descriptor_anchor_minimum_inlier_ratio;
        const bool descriptorSegmentConsensusAccepted =
            descriptorMultiFrameConsensus || descriptorStrongSingleAnchor;

        std::vector<std::size_t> surviving;
        surviving.reserve(candidateIndices.size());
        std::vector<std::size_t> pnpCandidates;
        for (const std::size_t candidateIndex : candidateIndices) {
            HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            if (!candidate.accepted && !candidate.pnp_tentative) continue;
            if (candidate.pnp_based) {
                pnpCandidates.push_back(candidateIndex);
                surviving.push_back(candidateIndex);
                continue;
            }

            if (!descriptorReference) {
                candidate.segment_consensus_accepted = true;
                candidate.segment_consensus_reason =
                    "descriptor_anchor_single_measurement";
                candidate.segment_map_from_local = candidate.map_from_local;
                surviving.push_back(candidateIndex);
                continue;
            }
            const float translationDisagreement = TranslationDifference(
                candidate.map_from_local,
                descriptorReference->map_from_local);
            const float rotationDisagreement = RotationAngleDeg(
                candidate.map_from_local.rotation,
                descriptorReference->map_from_local.rotation);
            const float scaleDisagreement = std::abs(std::log(
                std::max(1e-6f, candidate.map_from_local.scale) /
                std::max(1e-6f,
                         descriptorReference->map_from_local.scale)));
            const bool consistentWithReference =
                translationDisagreement <=
                    config.historical_relocalization
                        .maximum_anchor_translation_disagreement_m &&
                rotationDisagreement <=
                    config.historical_relocalization
                        .maximum_anchor_rotation_disagreement_deg &&
                scaleDisagreement <=
                    config.historical_relocalization
                        .maximum_anchor_log_scale_disagreement;
            if (consistentWithReference ||
                &candidate == descriptorReference) {
                candidate.segment_consensus_accepted =
                    descriptorSegmentConsensusAccepted;
                candidate.segment_consensus_reason =
                    descriptorMultiFrameConsensus
                        ? "descriptor_consensus"
                        : (descriptorStrongSingleAnchor
                               ? "descriptor_single_strong_anchor"
                               : "insufficient_descriptor_segment_consensus");
                candidate.segment_map_from_local = candidate.map_from_local;
                surviving.push_back(candidateIndex);
                continue;
            }
            candidate.accepted = false;
            candidate.reason = "historical_anchor_disagreement";
            candidate.segment_consensus_reason =
                "descriptor_transform_disagreement";
            if (output->report.historical_accepted > 0) {
                --output->report.historical_accepted;
            }
            ++output->report.historical_rejected;
        }

        if (pnpCandidates.empty()) {
            candidateIndices.swap(surviving);
            continue;
        }

        const RetroactiveSegmentInfo& segmentInfo =
            segments[segmentIndex].info;
        bool metricReadySegment = false;
        for (std::size_t slot = segmentInfo.first_frame_slot;
             slot <= segmentInfo.last_frame_slot && slot < frames.size();
             ++slot) {
            metricReadySegment = metricReadySegment || frames[slot].metric_ready;
        }
        float pnpSegmentScale = 1.0f;
        std::string scaleFailure;
        const bool estimateSegmentScale = config.allow_similarity_scale &&
            historicalConfig.allow_similarity_scale &&
            historicalConfig.estimate_pnp_scale_from_local_motion;
        if (estimateSegmentScale) {
                HistoricalRelocalizationConfig scaleConfig = historicalConfig;
                if (metricReadySegment) {
                    scaleConfig.minimum_scale = std::max(
                        scaleConfig.minimum_scale,
                        scaleConfig.metric_minimum_scale);
                    scaleConfig.maximum_scale = std::min(
                        scaleConfig.maximum_scale,
                        scaleConfig.metric_maximum_scale);
                }
                const HistoricalPnpScaleEstimate scaleEstimate =
                    EstimateHistoricalPnpSegmentScale(
                        archive, pnpCandidates,
                        output->historical_candidates, scaleConfig);
                if (!scaleEstimate.valid) {
                    scaleFailure = pnpCandidates.size() < 3
                        ? "insufficient_pnp_scale_anchors"
                        : "pnp_scale_unobservable";
                } else {
                    pnpSegmentScale = scaleEstimate.scale;
                }
        } else if (!metricReadySegment) {
            scaleFailure = "pnp_scale_estimation_disabled";
        }

        // A failed scale audit must not discard exact frame-level PnP. Keep
        // those measurements for their own frames, but do not let them
        // promote the whole local segment to a Sim(3) anchor.
        if (scaleFailure.empty()) {
            for (const std::size_t candidateIndex : pnpCandidates) {
                HistoricalAnchorCandidate& candidate =
                    output->historical_candidates[candidateIndex];
                const ExplorationSubmapFrame& frame =
                    frames[candidate.frame_slot];
                const Sophus::SE3f map_from_local(
                    candidate.map_from_local.rotation,
                    candidate.map_from_local.translation);
                const Sophus::SE3f camera_from_map =
                    frame.camera_from_local * map_from_local.inverse();
                const RetroactiveSimilarity segmentTransform = PnpMapFromLocal(
                    frame, camera_from_map, pnpSegmentScale);
                if (!segmentTransform.IsFinite()) {
                    scaleFailure = "pnp_segment_transform_invalid";
                    break;
                }
                candidate.segment_map_from_local = segmentTransform;
                candidate.segment_scale = pnpSegmentScale;
            }
        }
        if (!scaleFailure.empty()) {
            for (const std::size_t candidateIndex : pnpCandidates) {
                HistoricalAnchorCandidate& candidate =
                    output->historical_candidates[candidateIndex];
                candidate.segment_map_from_local = candidate.map_from_local;
                candidate.segment_scale = candidate.map_from_local.scale;
            }
        }

        const auto SimilarSegmentTransform =
            [&config](const HistoricalAnchorCandidate& left,
                      const HistoricalAnchorCandidate& right) {
            const float translation = TranslationDifference(
                left.segment_map_from_local, right.segment_map_from_local);
            const float rotation = RotationAngleDeg(
                left.segment_map_from_local.rotation,
                right.segment_map_from_local.rotation);
            const float logScale = std::abs(std::log(
                std::max(1e-6f, left.segment_map_from_local.scale) /
                std::max(1e-6f, right.segment_map_from_local.scale)));
            return translation <= config.historical_relocalization
                                     .maximum_anchor_translation_disagreement_m &&
                rotation <= config.historical_relocalization
                                .maximum_anchor_rotation_disagreement_deg &&
                logScale <= config.historical_relocalization
                                .maximum_anchor_log_scale_disagreement;
        };
        std::size_t bestPnpConsensus = 0;
        const HistoricalAnchorCandidate* pnpMedoid = nullptr;
        for (const std::size_t candidateIndex : pnpCandidates) {
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            std::size_t support = 0;
            for (const std::size_t otherIndex : pnpCandidates) {
                if (SimilarSegmentTransform(candidate,
                        output->historical_candidates[otherIndex])) {
                    ++support;
                }
            }
            if (!pnpMedoid || support > bestPnpConsensus ||
                (support == bestPnpConsensus &&
                 (candidate.pnp_inliers > pnpMedoid->pnp_inliers ||
                  (candidate.pnp_inliers == pnpMedoid->pnp_inliers &&
                   candidate.pnp_rmse_px < pnpMedoid->pnp_rmse_px)))) {
                pnpMedoid = &candidate;
                bestPnpConsensus = support;
            }
        }
        std::vector<std::size_t> dominantCluster;
        if (pnpMedoid) {
            for (const std::size_t candidateIndex : pnpCandidates) {
                if (SimilarSegmentTransform(
                        *pnpMedoid,
                        output->historical_candidates[candidateIndex])) {
                    dominantCluster.push_back(candidateIndex);
                }
            }
        }
        std::set<int> consensusFeatureUnion;
        const std::set<int> medoidFeatures = pnpMedoid
            ? std::set<int>(pnpMedoid->pnp_inlier_feature_indices.begin(),
                            pnpMedoid->pnp_inlier_feature_indices.end())
            : std::set<int>();
        std::vector<float> featureJaccardToMedoid(
            output->historical_candidates.size(), 0.0f);
        for (const std::size_t candidateIndex : dominantCluster) {
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            for (const int featureIndex : candidate.pnp_inlier_feature_indices) {
                consensusFeatureUnion.insert(featureIndex);
            }
            std::size_t intersection = 0;
            auto medoidFeature = medoidFeatures.begin();
            auto candidateFeature =
                candidate.pnp_inlier_feature_indices.begin();
            while (medoidFeature != medoidFeatures.end() &&
                   candidateFeature !=
                       candidate.pnp_inlier_feature_indices.end()) {
                if (*medoidFeature < *candidateFeature) {
                    ++medoidFeature;
                } else if (*candidateFeature < *medoidFeature) {
                    ++candidateFeature;
                } else {
                    ++intersection;
                    ++medoidFeature;
                    ++candidateFeature;
                }
            }
            const std::size_t unionSize = medoidFeatures.size() +
                candidate.pnp_inlier_feature_indices.size() - intersection;
            featureJaccardToMedoid[candidateIndex] = unionSize == 0
                ? 0.0f
                : static_cast<float>(intersection) /
                      static_cast<float>(unionSize);
        }
        for (const std::size_t candidateIndex : pnpCandidates) {
            HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            candidate.pnp_consensus_support = dominantCluster.size();
            candidate.pnp_consensus_unique_features =
                consensusFeatureUnion.size();
            candidate.pnp_consensus_medoid_feature_jaccard =
                featureJaccardToMedoid[candidateIndex];
        }
        std::vector<unsigned char> inDominantCluster(
            output->historical_candidates.size(), 0);
        for (const std::size_t candidateIndex : dominantCluster) {
            if (candidateIndex < inDominantCluster.size()) {
                inDominantCluster[candidateIndex] = 1;
            }
        }
        std::size_t secondClusterSupport = 0;
        for (const std::size_t candidateIndex : pnpCandidates) {
            if (inDominantCluster[candidateIndex]) continue;
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            std::size_t support = 0;
            for (const std::size_t otherIndex : pnpCandidates) {
                if (inDominantCluster[otherIndex]) continue;
                if (SimilarSegmentTransform(candidate,
                        output->historical_candidates[otherIndex])) {
                    ++support;
                }
            }
            secondClusterSupport = std::max(secondClusterSupport, support);
        }
        const bool enoughSupport = dominantCluster.size() >=
            static_cast<std::size_t>(config.historical_relocalization
                                         .minimum_consistent_pnp_anchors);
        const bool temporalSpanSufficient = HistoricalAnchorsSpanSegment(
            segments[segmentIndex].info, dominantCluster,
            output->historical_candidates,
            config.historical_relocalization
                .minimum_consistent_anchor_temporal_span_ratio);
        const float dominanceRatio = secondClusterSupport == 0
            ? std::numeric_limits<float>::infinity()
            : static_cast<float>(dominantCluster.size()) /
                  static_cast<float>(secondClusterSupport);
        const bool dominant = dominanceRatio >= std::max(
            1.0f, config.historical_relocalization
                      .pnp_consensus_minimum_dominance_ratio) &&
            (secondClusterSupport == 0 ||
             dominantCluster.size() >= secondClusterSupport + 2);
        bool metricPoseResidualAudited = scaleFailure.empty();
        bool metricPoseResidualFitAttempted = false;
        if (metricReadySegment && enoughSupport && dominant &&
            temporalSpanSufficient) {
            metricPoseResidualFitAttempted = true;
            SegmentPoseAnchorVector poseAnchors;
            for (const std::size_t candidateIndex : dominantCluster) {
                const HistoricalAnchorCandidate& candidate =
                    output->historical_candidates[candidateIndex];
                SegmentPoseAnchor anchor;
                anchor.frame_slot = candidate.frame_slot;
                anchor.local_center = CameraCenterInLocal(frames[anchor.frame_slot]);
                anchor.map_center = candidate.map_from_local.MapPoint(anchor.local_center);
                anchor.map_from_local_rotation = candidate.map_from_local.rotation;
                anchor.inliers = candidate.pnp_inliers;
                poseAnchors.push_back(anchor);
            }
            std::sort(poseAnchors.begin(), poseAnchors.end(),
                      [](const SegmentPoseAnchor& left, const SegmentPoseAnchor& right) {
                return left.frame_slot < right.frame_slot;
            });
            RetroactiveSubmapConfig poseConfig = config;
            poseConfig.metric_minimum_scale = historicalConfig.metric_minimum_scale;
            poseConfig.metric_maximum_scale = historicalConfig.metric_maximum_scale;
            poseConfig.metric_maximum_rmse_m = historicalConfig.metric_maximum_rmse_m;
            const SegmentPoseAlignment residualFit = FitSegmentPoseAnchors(
                archive, segmentInfo, poseAnchors, poseConfig, true);
            metricPoseResidualAudited = residualFit.valid && !residualFit.provisional;
        }
        const bool exactPoseConsensus = enoughSupport && dominant &&
            temporalSpanSufficient;
        for (const std::size_t candidateIndex : pnpCandidates) {
            HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            const bool isInDominantCluster =
                inDominantCluster[candidateIndex] != 0;
            candidate.exact_pose_consensus_accepted =
                exactPoseConsensus && isInDominantCluster;
            const bool segmentResidualRequired = candidate.pnp_tentative;
            const bool segmentAuditPassed = metricPoseResidualAudited &&
                (!segmentResidualRequired ||
                 (metricReadySegment && metricPoseResidualFitAttempted));
            candidate.segment_consensus_accepted = enoughSupport && dominant &&
                temporalSpanSufficient && segmentAuditPassed &&
                isInDominantCluster;
            if (!scaleFailure.empty()) {
                candidate.pnp_segment_audit_reason = scaleFailure;
            } else if (!metricReadySegment) {
                candidate.pnp_segment_audit_reason =
                    "non_metric_segment_residual_not_run";
            } else if (!metricPoseResidualFitAttempted) {
                candidate.pnp_segment_audit_reason =
                    "metric_pose_residual_not_run";
            } else {
                candidate.pnp_segment_audit_reason = metricPoseResidualAudited
                    ? "metric_pose_residual_passed"
                    : "metric_pose_residual_failed";
            }
            if (candidate.segment_consensus_accepted) {
                candidate.segment_consensus_reason =
                    candidate.pnp_tentative
                        ? "dominant_pnp_cluster_confirmed_tentative"
                        : "dominant_pnp_cluster";
                if (candidate.pnp_tentative && !candidate.accepted) {
                    candidate.accepted = true;
                    candidate.reason =
                        "historical_reference_pnp_temporal_consensus";
                    ++output->report.historical_accepted;
                    ++output->report.historical_tentative_confirmed;
                    ++output->report.historical_tentative_segment_confirmed;
                }
            } else if (candidate.pnp_tentative &&
                       candidate.exact_pose_consensus_accepted &&
                       !candidate.accepted) {
                candidate.accepted = true;
                candidate.reason =
                    "historical_reference_pnp_frame_consensus";
                candidate.segment_consensus_reason =
                    "pnp_exact_pose_consensus_segment_unverified";
                ++output->report.historical_accepted;
                ++output->report.historical_tentative_confirmed;
            } else if (!enoughSupport) {
                candidate.segment_consensus_reason =
                    "insufficient_pnp_consensus";
            } else if (!dominant) {
                candidate.segment_consensus_reason =
                    "ambiguous_pnp_clusters";
            } else if (!isInDominantCluster) {
                // Keep the outlier diagnosis even when the dominant cluster
                // later fails the independent metric residual audit.
                candidate.segment_consensus_reason = "pnp_consensus_outlier";
            } else if (!temporalSpanSufficient) {
                candidate.segment_consensus_reason =
                    "insufficient_pnp_temporal_span";
            } else if (candidate.pnp_tentative &&
                       candidate.exact_pose_consensus_accepted &&
                       !segmentAuditPassed) {
                candidate.segment_consensus_reason =
                    "pnp_exact_pose_consensus_segment_unverified";
            } else if (!metricPoseResidualAudited) {
                candidate.segment_consensus_reason = "metric_pnp_consensus_residual";
            } else {
                candidate.segment_consensus_reason = "pnp_consensus_outlier";
            }
            if (candidate.pnp_tentative && !candidate.accepted) {
                ++output->report.historical_rejected;
            }
        }
        candidateIndices.swap(surviving);
    }

    std::vector<const ExplorationSubmapFrame*> chosen_anchor(segments.size(), nullptr);
    std::vector<bool> provisionalAlignment(segments.size(), false);
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const SegmentData& segment = segments[i];
        SegmentPoseAnchorVector poseAnchors;
        std::set<std::size_t> priorAnchorSlots;
        for (std::size_t slot = segment.info.first_frame_slot;
             slot <= segment.info.last_frame_slot; ++slot) {
            const ExplorationSubmapFrame& frame = frames[slot];
            // ``bridge_stable`` means this local coordinate revision has a
            // validated map transform.  The frame may be a propagation-only
            // frame without a fresh prior-map match (has_anchor=false); it
            // remains a valid unary anchor for retrospective registration.
            if (frame.bridge_stable && frame.pose_valid &&
                IsFiniteTransform(frame.map_from_local) &&
                frame.map_from_local_scale > 1e-6f &&
                (!chosen_anchor[i] || BetterAnchor(frame, chosen_anchor[i]))) {
                chosen_anchor[i] = &frame;
            }
            if (PriorPoseUsable(frame, config)) {
                SegmentPoseAnchor anchor;
                anchor.frame_slot = slot;
                anchor.local_center = CameraCenterInLocal(frame);
                anchor.map_center = frame.prior_camera_from_map.inverse().translation();
                anchor.map_from_local_rotation =
                    PriorPoseBridge(frame).rotation;
                anchor.inliers = static_cast<std::size_t>(frame.anchor_inliers);
                anchor.online_prior = true;
                poseAnchors.push_back(anchor);
                priorAnchorSlots.insert(slot);
            }
        }
        if (chosen_anchor[i]) {
            RetroactiveSegmentTransform& result = output->transforms[i];
            result.status = RetroactiveSegmentStatus::ANCHORED;
            result.map_from_segment = FrameBridge(*chosen_anchor[i]);
            anchorMeasurements[i] = result.map_from_segment;
            anchorWeights[i] = static_cast<float>(std::max(
                1, chosen_anchor[i]->anchor_inliers));
            hasAnchorMeasurement[i] = anchorMeasurements[i].IsFinite();
            result.anchor_matches = static_cast<std::size_t>(
                std::max(0, chosen_anchor[i]->anchor_inliers));
            result.reason = "stable_bridge_anchor";
        }
        for (const std::size_t candidateIndex : historicalBySegment[i]) {
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            if (!candidate.accepted || !candidate.pnp_based ||
                !candidate.segment_consensus_accepted ||
                !candidate.map_from_local.IsFinite() ||
                candidate.frame_slot >= frames.size() ||
                priorAnchorSlots.count(candidate.frame_slot)) continue;
            SegmentPoseAnchor anchor;
            anchor.frame_slot = candidate.frame_slot;
            anchor.local_center = CameraCenterInLocal(frames[anchor.frame_slot]);
            anchor.map_center = candidate.map_from_local.MapPoint(anchor.local_center);
            anchor.map_from_local_rotation = candidate.map_from_local.rotation;
            anchor.inliers = candidate.pnp_inliers;
            poseAnchors.push_back(anchor);
        }
        std::sort(poseAnchors.begin(), poseAnchors.end(),
                  [](const SegmentPoseAnchor& left, const SegmentPoseAnchor& right) {
            return left.frame_slot < right.frame_slot;
        });
        RetroactiveSubmapConfig poseFitConfig = config;
        poseFitConfig.metric_minimum_scale = historicalConfig.metric_minimum_scale;
        poseFitConfig.metric_maximum_scale = historicalConfig.metric_maximum_scale;
        poseFitConfig.metric_maximum_rmse_m = historicalConfig.metric_maximum_rmse_m;
        const SegmentPoseAlignment poseAlignment = FitSegmentPoseAnchors(
            archive, segment.info, poseAnchors, poseFitConfig, segment.metric_ready);
        if (poseAlignment.valid) {
            RetroactiveSegmentTransform& result = output->transforms[i];
            result.status = RetroactiveSegmentStatus::ANCHORED;
            result.map_from_segment = poseAlignment.transform;
            result.anchor_matches = poseAlignment.inliers;
            result.inliers = poseAlignment.inliers;
            result.rmse_m = poseAlignment.rmse;
            result.reason = poseAlignment.provisional
                ? "provisional_prior_pose_consensus" : "map_pose_anchor_consensus";
            provisionalAlignment[i] = poseAlignment.provisional;
            anchorMeasurements[i] = poseAlignment.transform;
            anchorWeights[i] = static_cast<float>(std::max<std::size_t>(
                1, poseAlignment.inliers));
            hasAnchorMeasurement[i] = true;
            // Historical poses retain exact per-frame measurements. Only a
            // full-span mixed consensus promotes their segment constraints.
            if (!poseAlignment.provisional) {
                for (const std::size_t candidateIndex : historicalBySegment[i]) {
                    HistoricalAnchorCandidate& candidate =
                        output->historical_candidates[candidateIndex];
                    if (!candidate.accepted || !candidate.pnp_based ||
                        std::find(poseAlignment.anchor_slots.begin(),
                                  poseAlignment.anchor_slots.end(),
                                  candidate.frame_slot) ==
                            poseAlignment.anchor_slots.end()) continue;
                    const ExplorationSubmapFrame& frame = frames[candidate.frame_slot];
                    const Sophus::SE3f rigid(candidate.map_from_local.rotation,
                                              candidate.map_from_local.translation);
                    candidate.segment_map_from_local = PnpMapFromLocal(frame,
                        frame.camera_from_local * rigid.inverse(),
                        poseAlignment.transform.scale);
                    candidate.segment_scale = poseAlignment.transform.scale;
                    candidate.segment_consensus_accepted = true;
                    candidate.segment_consensus_reason = "map_pose_anchor_consensus";
                }
            }
        }
        // Optional direct prior-map registration. It is useful for a segment
        // whose online bridge was warming, but remains subject to the same
        // robust geometry and scale gates as a segment-to-segment edge.
        if (!trustedReferencePoints.empty()) {
            const MatchVector matches = BuildMatches(
                segment.points, trustedReferencePoints, config);
            const RetroactiveSubmapConfig fitConfig =
                MetricFitConfig(config, segment.metric_ready);
            Fit fit = RobustFit(segment.points, trustedReferencePoints,
                                matches, fitConfig, true);
            const float referenceMapInlierRatio =
                static_cast<float>(fit.inliers.size()) /
                static_cast<float>(std::max<std::size_t>(1, matches.size()));
            if (fit.valid && fit.inliers.size() >= static_cast<std::size_t>(
                    std::max(config.minimum_anchor_features,
                             config.minimum_reference_map_anchor_inliers)) &&
                referenceMapInlierRatio >=
                    config.minimum_reference_map_anchor_inlier_ratio &&
                !hasAnchorMeasurement[i]) {
                output->transforms[i].status = RetroactiveSegmentStatus::ANCHORED;
                output->transforms[i].map_from_segment = fit.transform;
                output->transforms[i].anchor_matches = fit.inliers.size();
                output->transforms[i].inliers = fit.inliers.size();
                output->transforms[i].inlier_ratio =
                    static_cast<float>(fit.inliers.size()) /
                    static_cast<float>(std::max<std::size_t>(1, matches.size()));
                output->transforms[i].rmse_m = fit.rmse;
                output->transforms[i].spatial_span_m = fit.span;
                output->transforms[i].reason = "reference_map_feature_anchor";
                anchorMeasurements[i] = fit.transform;
                anchorWeights[i] = static_cast<float>(fit.inliers.size());
                hasAnchorMeasurement[i] = anchorMeasurements[i].IsFinite();
            }
        }

        // A descriptor 3-D fit is itself a segment measurement. A frame-level
        // PnP measurement can seed the whole local segment only after the
        // segment-wide scale and consensus checks; a lone PnP pose resolves only
        // its own frame below.
        std::vector<std::size_t> segmentAnchorCandidates;
        std::vector<std::size_t> pnpAnchorCandidates;
        for (const std::size_t candidateIndex : historicalBySegment[i]) {
            if (candidateIndex >= output->historical_candidates.size()) continue;
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            if (!candidate.accepted || !candidate.segment_consensus_accepted ||
                !candidate.segment_map_from_local.IsFinite()) continue;
            (candidate.pnp_based ? pnpAnchorCandidates
                                 : segmentAnchorCandidates)
                .push_back(candidateIndex);
        }
        if (segmentAnchorCandidates.empty() &&
            pnpAnchorCandidates.size() >= static_cast<std::size_t>(
                config.historical_relocalization.minimum_consistent_pnp_anchors)) {
            segmentAnchorCandidates.swap(pnpAnchorCandidates);
        }
        if (!segmentAnchorCandidates.empty()) {
            const std::size_t bestCandidateIndex = *std::min_element(
                segmentAnchorCandidates.begin(), segmentAnchorCandidates.end(),
                [&output](std::size_t left, std::size_t right) {
                    const HistoricalAnchorCandidate& a =
                        output->historical_candidates[left];
                    const HistoricalAnchorCandidate& b =
                        output->historical_candidates[right];
                    if (a.rmse_m != b.rmse_m) return a.rmse_m < b.rmse_m;
                    if (a.inliers != b.inliers) return a.inliers > b.inliers;
                    return a.frame_slot < b.frame_slot;
                });
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[bestCandidateIndex];
            if (!hasAnchorMeasurement[i] &&
                candidate.segment_map_from_local.IsFinite()) {
                output->transforms[i].status =
                    RetroactiveSegmentStatus::ANCHORED;
                output->transforms[i].map_from_segment =
                    candidate.segment_map_from_local;
                output->transforms[i].anchor_matches = candidate.inliers;
                output->transforms[i].inliers = candidate.inliers;
                output->transforms[i].inlier_ratio = candidate.inlier_ratio;
                output->transforms[i].rmse_m = candidate.rmse_m;
                output->transforms[i].spatial_span_m = candidate.spatial_span_m;
                output->transforms[i].reason =
                    "historical_reference_map_anchor";
                anchorMeasurements[i] = candidate.segment_map_from_local;
                anchorWeights[i] = static_cast<float>(candidate.inliers);
                hasAnchorMeasurement[i] = true;
            }
        }
    }

    for (const std::vector<std::size_t>& candidates : historicalBySegment) {
        bool hasSegmentConsensus = false;
        for (const std::size_t candidateIndex : candidates) {
            if (candidateIndex >= output->historical_candidates.size()) continue;
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            if (candidate.accepted && candidate.segment_consensus_accepted &&
                candidate.segment_map_from_local.IsFinite()) {
                hasSegmentConsensus = true;
                break;
            }
        }
        if (hasSegmentConsensus) {
            ++output->report.historical_anchored_segments;
        }
    }

    std::vector<Edge> edges;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        for (std::size_t j = i + 1; j < segments.size(); ++j) {
            const MatchVector matches = BuildMatches(segments[i].points,
                                                      segments[j].points, config);
            ++output->report.edges;
            if (matches.size() < static_cast<std::size_t>(
                    std::max(3, config.minimum_shared_features))) continue;
            const RetroactiveSubmapConfig edgeConfig = MetricFitConfig(
                config, segments[i].metric_ready && segments[j].metric_ready);
            Fit fit = RobustFit(segments[i].points, segments[j].points,
                                matches, edgeConfig, false);
            if (!fit.valid) continue;
            Edge edge;
            edge.first = static_cast<int>(i);
            edge.second = static_cast<int>(j);
            edge.first_to_second = fit.transform;
            edge.inliers = fit.inliers.size();
            edge.rmse = fit.rmse;
            edge.span = fit.span;
            edges.push_back(edge);
            ++output->report.accepted_edges;
            output->transforms[i].edge_matches += edge.inliers;
            output->transforms[j].edge_matches += edge.inliers;
        }
    }

    struct Adjacency { int edge = -1; bool forward = true; };
    std::vector<std::vector<Adjacency>> adjacency(segments.size());
    for (std::size_t e = 0; e < edges.size(); ++e) {
        adjacency[edges[e].first].push_back(Adjacency{static_cast<int>(e), true});
        adjacency[edges[e].second].push_back(Adjacency{static_cast<int>(e), false});
    }

    std::vector<bool> resolved(segments.size(), false);
    std::vector<int> hops(segments.size(), -1);
    std::deque<int> queue;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (output->transforms[i].status == RetroactiveSegmentStatus::ANCHORED) {
            resolved[i] = true;
            hops[i] = 0;
            queue.push_back(static_cast<int>(i));
            ++output->report.anchored_segments;
        }
    }
    while (!queue.empty()) {
        const int current = queue.front();
        queue.pop_front();
        if (hops[current] >= config.maximum_propagation_hops) continue;
        for (const Adjacency& link : adjacency[current]) {
            const Edge& edge = edges[link.edge];
            const int neighbour = link.forward ? edge.second : edge.first;
            RetroactiveSimilarity edge_current_to_neighbour =
                link.forward ? edge.first_to_second : edge.first_to_second.Inverse();
            const RetroactiveSimilarity predicted =
                output->transforms[current].map_from_segment.Compose(
                    edge_current_to_neighbour.Inverse());
            if (!SimilarityUsable(predicted,
                    MetricFitConfig(config, segments[neighbour].metric_ready))) continue;
            if (!resolved[neighbour]) {
                output->transforms[neighbour].map_from_segment = predicted;
                output->transforms[neighbour].status =
                    RetroactiveSegmentStatus::PROPAGATED;
                output->transforms[neighbour].inliers = edge.inliers;
                output->transforms[neighbour].rmse_m = edge.rmse;
                output->transforms[neighbour].spatial_span_m = edge.span;
                output->transforms[neighbour].propagation_hops = hops[current] + 1;
                provisionalAlignment[neighbour] = provisionalAlignment[current];
                output->transforms[neighbour].reason = provisionalAlignment[neighbour]
                    ? "provisional_segment_edge_propagation"
                    : "segment_edge_propagation";
                resolved[neighbour] = true;
                hops[neighbour] = hops[current] + 1;
                queue.push_back(neighbour);
            } else {
                const RetroactiveSimilarity actual =
                    output->transforms[neighbour].map_from_segment;
                output->transforms[neighbour].cycle_error_m =
                    std::max(output->transforms[neighbour].cycle_error_m,
                             TranslationDifference(predicted, actual));
                output->transforms[neighbour].cycle_rotation_deg =
                    std::max(output->transforms[neighbour].cycle_rotation_deg,
                             RotationAngleDeg(predicted.rotation, actual.rotation));
                if (output->transforms[neighbour].cycle_error_m <=
                        config.maximum_cycle_error_m &&
                    output->transforms[neighbour].cycle_rotation_deg <=
                        config.maximum_cycle_rotation_deg &&
                    output->transforms[neighbour].status ==
                        RetroactiveSegmentStatus::PROPAGATED &&
                    !provisionalAlignment[neighbour]) {
                    // Keep the first path deterministic. A second path only
                    // validates it; it never overrides an anchored transform.
                    output->transforms[neighbour].reason =
                        "segment_edges_cycle_validated";
                }
            }
        }
    }

    // Once a short temporal bridge resolves a coordinate segment, resume
    // propagation through any independent segment-to-segment geometry. This
    // lets a robust visual edge carry the placement across the component
    // rather than stacking another one-frame pose coincidence. Every such
    // descendant remains provisional because its global placement still
    // depends on the temporal bridge.
    std::vector<bool> temporalBridgeDerived(segments.size(), false);
    std::vector<int> temporalBridgeDepth(segments.size(), 0);
    const auto PropagateDescriptorEdges = [&](int seed) {
        if (seed < 0 || seed >= static_cast<int>(segments.size())) return;
        std::deque<int> edgeQueue;
        edgeQueue.push_back(seed);
        while (!edgeQueue.empty()) {
            const int current = edgeQueue.front();
            edgeQueue.pop_front();
            if (hops[current] >= config.maximum_propagation_hops) continue;
            for (const Adjacency& link : adjacency[current]) {
                const Edge& edge = edges[link.edge];
                const int neighbour = link.forward ? edge.second : edge.first;
                const RetroactiveSimilarity edgeCurrentToNeighbour =
                    link.forward ? edge.first_to_second
                                  : edge.first_to_second.Inverse();
                const RetroactiveSimilarity predicted =
                    output->transforms[current].map_from_segment.Compose(
                        edgeCurrentToNeighbour.Inverse());
                if (!SimilarityUsable(predicted,
                        MetricFitConfig(config, segments[neighbour].metric_ready))) continue;
                if (!resolved[neighbour]) {
                    output->transforms[neighbour].map_from_segment = predicted;
                    output->transforms[neighbour].status =
                        RetroactiveSegmentStatus::PROPAGATED;
                    output->transforms[neighbour].inliers = edge.inliers;
                    output->transforms[neighbour].rmse_m = edge.rmse;
                    output->transforms[neighbour].spatial_span_m = edge.span;
                    output->transforms[neighbour].propagation_hops =
                        hops[current] + 1;
                    provisionalAlignment[neighbour] = provisionalAlignment[current];
                    output->transforms[neighbour].reason =
                        temporalBridgeDerived[current]
                            ? "temporal_edge_propagation"
                            : (provisionalAlignment[neighbour]
                                   ? "provisional_segment_edge_propagation"
                                   : "segment_edge_propagation");
                    resolved[neighbour] = true;
                    hops[neighbour] = hops[current] + 1;
                    temporalBridgeDerived[neighbour] =
                        temporalBridgeDerived[current];
                    temporalBridgeDepth[neighbour] =
                        temporalBridgeDepth[current];
                    edgeQueue.push_back(neighbour);
                } else {
                    const RetroactiveSimilarity actual =
                        output->transforms[neighbour].map_from_segment;
                    output->transforms[neighbour].cycle_error_m =
                        std::max(output->transforms[neighbour].cycle_error_m,
                                 TranslationDifference(predicted, actual));
                    output->transforms[neighbour].cycle_rotation_deg =
                        std::max(output->transforms[neighbour].cycle_rotation_deg,
                                 RotationAngleDeg(predicted.rotation,
                                                  actual.rotation));
                    if (output->transforms[neighbour].cycle_error_m <=
                            config.maximum_cycle_error_m &&
                        output->transforms[neighbour].cycle_rotation_deg <=
                            config.maximum_cycle_rotation_deg &&
                        output->transforms[neighbour].status ==
                            RetroactiveSegmentStatus::PROPAGATED &&
                        !temporalBridgeDerived[neighbour] &&
                        !provisionalAlignment[neighbour]) {
                        output->transforms[neighbour].reason =
                            "segment_edges_cycle_validated";
                    }
                }
            }
        }
    };

    // A map/coordinate reset or detected same-Atlas pose jump can split two
    // consecutive camera frames into different local segments. Such a boundary
    // has no shared descriptor geometry, so the segment graph above cannot
    // connect it. A temporal bridge may help a coordinate reset, but never a
    // detected pose jump: that transition is the suspected discontinuity. Any
    // bridge that is allowed carries only an SE(3) transform (scale one); no
    // temporal bridge is an absolute map anchor and its observations still
    // have to pass the later reliability audit.
    if (config.temporal_bridge_enabled &&
        config.temporal_bridge_max_frame_gap >= 0 &&
        config.temporal_bridge_max_hops > 0) {
        const auto FindBoundaryFrame = [&frames, &segments](
            std::size_t segmentIndex, bool fromEnd) -> int {
            if (segmentIndex >= segments.size()) return -1;
            const RetroactiveSegmentInfo& info = segments[segmentIndex].info;
            if (fromEnd) {
                for (std::size_t slot = info.last_frame_slot + 1;
                     slot > info.first_frame_slot; --slot) {
                    const std::size_t candidate = slot - 1;
                    if (candidate < frames.size() &&
                        frames[candidate].pose_valid &&
                        IsFiniteTransform(frames[candidate].camera_from_local)) {
                        return static_cast<int>(candidate);
                    }
                }
            } else {
                for (std::size_t slot = info.first_frame_slot;
                     slot <= info.last_frame_slot && slot < frames.size();
                     ++slot) {
                    if (frames[slot].pose_valid &&
                        IsFiniteTransform(frames[slot].camera_from_local)) {
                        return static_cast<int>(slot);
                    }
                }
            }
            return -1;
        };
        const auto FindInteriorFrame = [&frames, &segments](
            std::size_t segmentIndex, int boundarySlot,
            bool boundaryAtEnd) -> int {
            if (segmentIndex >= segments.size() || boundarySlot < 0 ||
                boundarySlot >= static_cast<int>(frames.size())) return -1;
            const RetroactiveSegmentInfo& info = segments[segmentIndex].info;
            if (boundaryAtEnd) {
                for (int slot = boundarySlot - 1;
                     slot >= static_cast<int>(info.first_frame_slot); --slot) {
                    const ExplorationSubmapFrame& candidate =
                        frames[static_cast<std::size_t>(slot)];
                    if (candidate.pose_valid &&
                        IsFiniteTransform(candidate.camera_from_local)) {
                        return slot;
                    }
                }
            } else {
                for (int slot = boundarySlot + 1;
                     slot <= static_cast<int>(info.last_frame_slot); ++slot) {
                    const ExplorationSubmapFrame& candidate =
                        frames[static_cast<std::size_t>(slot)];
                    if (candidate.pose_valid &&
                        IsFiniteTransform(candidate.camera_from_local)) {
                        return slot;
                    }
                }
            }
            return -1;
        };
        const auto BuildBoundaryTransform =
            [&frames, &segments, &FindBoundaryFrame, &FindInteriorFrame,
             &config, output](
                std::size_t source, std::size_t target,
                bool sourceAtEnd, RetroactiveSimilarity* result) -> bool {
            if (!result || source >= segments.size() ||
                target >= segments.size()) return false;
            const int sourceSlot = FindBoundaryFrame(source, sourceAtEnd);
            const int targetSlot = FindBoundaryFrame(target, !sourceAtEnd);
            if (sourceSlot < 0 || targetSlot < 0 ||
                sourceSlot >= static_cast<int>(frames.size()) ||
                targetSlot >= static_cast<int>(frames.size())) return false;
            const ExplorationSubmapFrame& sourceFrame =
                frames[static_cast<std::size_t>(sourceSlot)];
            const ExplorationSubmapFrame& targetFrame =
                frames[static_cast<std::size_t>(targetSlot)];
            const int frameGap = std::abs(
                sourceFrame.frame_index - targetFrame.frame_index);
            if (frameGap > config.temporal_bridge_max_frame_gap) return false;
            const std::size_t firstCrossedSlot =
                static_cast<std::size_t>(std::min(sourceSlot, targetSlot) + 1);
            const std::size_t lastCrossedSlot =
                static_cast<std::size_t>(std::max(sourceSlot, targetSlot));
            for (std::size_t slot = firstCrossedSlot;
                 slot <= lastCrossedSlot && slot < frames.size(); ++slot) {
                if (frames[slot].pose_jump_reset) return false;
            }
            if (!sourceFrame.camera_from_local.matrix().allFinite() ||
                !targetFrame.camera_from_local.matrix().allFinite()) return false;
            if (config.temporal_bridge_require_metric &&
                (!sourceFrame.metric_ready || !targetFrame.metric_ready)) {
                return false;
            }
            const auto LocalBoundaryStepUsable =
                [&frames, &FindInteriorFrame, &config](
                    std::size_t segmentIndex, int boundarySlot,
                    bool boundaryAtEnd) -> bool {
                const ExplorationSubmapFrame& boundary =
                    frames[static_cast<std::size_t>(boundarySlot)];
                const int interiorSlot = FindInteriorFrame(
                    segmentIndex, boundarySlot, boundaryAtEnd);
                // A one-frame segment has no local step to audit. Its bridge
                // remains limited by the cross-boundary frame-gap and metric
                // gates above, and is still provisional downstream.
                if (interiorSlot < 0 || !boundary.metric_ready ||
                    !frames[static_cast<std::size_t>(interiorSlot)].metric_ready) {
                    return true;
                }
                const ExplorationSubmapFrame& interior =
                    frames[static_cast<std::size_t>(interiorSlot)];
                const int localFrameGap = std::abs(
                    boundary.frame_index - interior.frame_index);
                if (localFrameGap <= 0 || localFrameGap >
                        std::max(1, config.temporal_bridge_max_frame_gap)) {
                    return false;
                }
                const Eigen::Vector3f boundaryCenter =
                    boundary.camera_from_local.inverse().translation();
                const Eigen::Vector3f interiorCenter =
                    interior.camera_from_local.inverse().translation();
                if (!boundaryCenter.allFinite() || !interiorCenter.allFinite()) {
                    return false;
                }
                const float localStep = (boundaryCenter - interiorCenter).norm();
                return std::isfinite(localStep) &&
                    localStep <= config.temporal_bridge_max_local_step_m;
            };
            if (!LocalBoundaryStepUsable(source,
                                         sourceSlot,
                                         sourceAtEnd) ||
                !LocalBoundaryStepUsable(target,
                                         targetSlot,
                                         !sourceAtEnd)) {
                return false;
            }
            const RetroactiveFramePose sourcePose = PoseForFrame(
                sourceFrame, static_cast<std::size_t>(sourceSlot),
                segments[source].info.segment_id,
                output->transforms[source].map_from_segment, false);
            if (!sourcePose.resolved ||
                !sourcePose.camera_from_map.matrix().allFinite()) return false;
            const Sophus::SE3f mapFromCamera = sourcePose.camera_from_map.inverse();
            const Sophus::SE3f mapFromLocal =
                mapFromCamera * targetFrame.camera_from_local;
            if (!mapFromLocal.matrix().allFinite()) return false;
            result->scale = 1.0f;
            result->rotation = mapFromLocal.rotationMatrix();
            result->translation = mapFromLocal.translation();
            return SimilarityUsable(*result, config);
        };

        for (int hop = 0; hop < config.temporal_bridge_max_hops; ++hop) {
            bool changed = false;
            for (std::size_t i = 0; i + 1 < segments.size(); ++i) {
                if (resolved[i] == resolved[i + 1]) continue;
                const std::size_t source = resolved[i] ? i : i + 1;
                const std::size_t target = resolved[i] ? i + 1 : i;
                // Bound the number of temporal reset boundaries in a chain.
                // Descriptor-propagated descendants inherit the same depth,
                // so visual edges do not silently reset this safety budget.
                if (temporalBridgeDepth[source] >=
                    config.temporal_bridge_max_hops) continue;
                RetroactiveSimilarity bridged;
                const bool sourceAtEnd = resolved[i];
                if (!BuildBoundaryTransform(source, target, sourceAtEnd,
                                             &bridged)) {
                    ++output->report.temporal_bridge_rejected;
                    continue;
                }
                output->transforms[target].map_from_segment = bridged;
                output->transforms[target].status =
                    RetroactiveSegmentStatus::PROPAGATED;
                output->transforms[target].propagation_hops = hops[source] + 1;
                output->transforms[target].reason =
                    "temporal_boundary_bridge";
                resolved[target] = true;
                temporalBridgeDerived[target] = true;
                temporalBridgeDepth[target] = temporalBridgeDepth[source] + 1;
                hops[target] = hops[source] + 1;
                ++output->report.temporal_bridged_segments;
                PropagateDescriptorEdges(static_cast<int>(target));
                changed = true;
            }
            if (!changed) break;
        }
    }

    // A contradictory loop means the component's propagated placement is
    // ambiguous. Keep independent unary anchors and exact per-frame
    // measurements, but do not publish any segment-edge descendants from
    // that component as resolved global poses. The cycle thresholds must be
    // a gate, not only a diagnostic label; otherwise a first, bad graph path
    // survives even after an independent path disproves it.
    std::vector<bool> cycleRejectedComponent(segments.size(), false);
    std::vector<bool> cycleVisited(segments.size(), false);
    for (std::size_t seed = 0; seed < segments.size(); ++seed) {
        const RetroactiveSegmentTransform& transform = output->transforms[seed];
        const bool cycleFailed =
            transform.status == RetroactiveSegmentStatus::PROPAGATED &&
            (!std::isfinite(transform.cycle_error_m) ||
             !std::isfinite(transform.cycle_rotation_deg) ||
             transform.cycle_error_m > config.maximum_cycle_error_m ||
             transform.cycle_rotation_deg > config.maximum_cycle_rotation_deg);
        if (!cycleFailed || cycleVisited[seed]) continue;

        std::deque<int> componentQueue;
        componentQueue.push_back(static_cast<int>(seed));
        cycleVisited[seed] = true;
        while (!componentQueue.empty()) {
            const int current = componentQueue.front();
            componentQueue.pop_front();
            cycleRejectedComponent[static_cast<std::size_t>(current)] = true;
            for (const Adjacency& link : adjacency[static_cast<std::size_t>(current)]) {
                const Edge& edge = edges[link.edge];
                const int neighbour = link.forward ? edge.second : edge.first;
                if (neighbour < 0 ||
                    neighbour >= static_cast<int>(segments.size()) ||
                    cycleVisited[static_cast<std::size_t>(neighbour)]) {
                    continue;
                }
                cycleVisited[static_cast<std::size_t>(neighbour)] = true;
                componentQueue.push_back(neighbour);
            }
        }
    }
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (!cycleRejectedComponent[i] ||
            output->transforms[i].status !=
                RetroactiveSegmentStatus::PROPAGATED) {
            continue;
        }
        resolved[i] = false;
        output->transforms[i].status = RetroactiveSegmentStatus::REJECTED;
        output->transforms[i].reason = "cycle_inconsistent_component";
        ++output->report.cycle_rejected_segments;
    }

    std::vector<SegmentAnchorConstraint> graphAnchors;
    graphAnchors.reserve(segments.size() + output->historical_candidates.size());
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (!resolved[i] || !hasAnchorMeasurement[i]) continue;
        SegmentAnchorConstraint constraint;
        constraint.segment = static_cast<int>(i);
        constraint.map_from_segment = anchorMeasurements[i];
        // Anchor inlier counts are converted to a mild relative weight. This
        // keeps a 60-inlier prior from overwhelming all segment edges while
        // still preferring a well-supported anchor over a six-point one.
        constraint.weight = std::sqrt(std::max(
            1.0f, anchorWeights[i] / 6.0f));
        graphAnchors.push_back(constraint);
    }
    // Add only historical measurements that passed segment-wide consensus.
    // Raw PnP candidates can still recover their exact frames below, but an
    // ambiguous or unscaled set must not pull the segment graph.
    for (std::size_t segmentIndex = 0; segmentIndex < segments.size();
         ++segmentIndex) {
        if (!resolved[segmentIndex]) continue;
        for (const std::size_t candidateIndex : historicalBySegment[segmentIndex]) {
            if (candidateIndex >= output->historical_candidates.size()) continue;
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            if (!candidate.accepted || !candidate.segment_consensus_accepted ||
                !candidate.segment_map_from_local.IsFinite()) continue;
            SegmentAnchorConstraint constraint;
            constraint.segment = static_cast<int>(segmentIndex);
            constraint.map_from_segment = candidate.segment_map_from_local;
            constraint.weight = std::sqrt(std::max(
                1.0f, static_cast<float>(candidate.inliers) / 6.0f));
            graphAnchors.push_back(constraint);
        }
    }
    // A temporal boundary bridge has no geometric or absolute-map evidence;
    // its SE(3) placement is deliberately provisional.  Letting the compact
    // Sim(3) graph optimize such a node from a single noisy edge can invent a
    // large scale correction and make the whole posterior graph fail its
    // safety gate.  Keep those trajectory-only nodes at their validated
    // bridge transform and optimize the anchored/geometry-supported subset.
    std::vector<bool> resolvedBeforeOptimization = resolved;
    for (std::size_t i = 0; i < resolvedBeforeOptimization.size(); ++i) {
        if (resolvedBeforeOptimization[i] &&
            output->transforms[i].reason.find("temporal_") == 0) {
            resolvedBeforeOptimization[i] = false;
        }
    }
    std::vector<RetroactiveSimilarity> graphTransforms(segments.size());
    for (std::size_t i = 0; i < segments.size(); ++i) {
        graphTransforms[i] = output->transforms[i].map_from_segment;
    }
    const SegmentGraphRefinementResult graphResult = RefineSegmentGraph(
        config, edges, graphAnchors, resolvedBeforeOptimization,
        &graphTransforms);
    bool graphScaleAudited = graphResult.applied;
    for (std::size_t i = 0; i < segments.size() && graphScaleAudited; ++i) {
        if (resolvedBeforeOptimization[i] &&
            !SimilarityUsable(graphTransforms[i],
                MetricFitConfig(config, segments[i].metric_ready))) {
            graphScaleAudited = false;
        }
    }
    output->report.global_pose_graph_applied = graphScaleAudited;
    output->report.global_pose_graph_iterations = graphResult.iterations;
    output->report.global_pose_graph_nodes = graphResult.nodes;
    output->report.global_pose_graph_edges = graphResult.edges;
    output->report.global_pose_graph_anchors = graphResult.anchors;
    output->report.global_pose_graph_rmse_before = static_cast<float>(
        graphResult.residual_before);
    output->report.global_pose_graph_rmse_after = static_cast<float>(
        graphResult.residual_after);
    output->report.global_pose_graph_anchor_rmse_before = static_cast<float>(
        graphResult.anchor_residual_before);
    output->report.global_pose_graph_anchor_rmse_after = static_cast<float>(
        graphResult.anchor_residual_after);
    if (graphScaleAudited) {
        for (std::size_t i = 0; i < segments.size(); ++i) {
            if (resolvedBeforeOptimization[i] &&
                graphTransforms[i].IsFinite()) {
                output->transforms[i].map_from_segment = graphTransforms[i];
                output->transforms[i].reason += ":global_pose_graph";
            }
        }
    }

    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (!resolved[i]) {
            if (output->transforms[i].status !=
                RetroactiveSegmentStatus::REJECTED) {
                output->transforms[i].status =
                    RetroactiveSegmentStatus::UNRESOLVED;
            }
            output->transforms[i].propagation_hops = -1;
            ++output->report.unresolved_segments;
        } else if (output->transforms[i].status ==
                   RetroactiveSegmentStatus::PROPAGATED) {
            ++output->report.propagated_segments;
        }
        output->transforms[i].inlier_ratio = output->transforms[i].edge_matches > 0
            ? static_cast<float>(output->transforms[i].inliers) /
              static_cast<float>(output->transforms[i].edge_matches) :
              output->transforms[i].inlier_ratio;
        std::vector<std::size_t> historicalCandidateIndices;
        for (const std::size_t candidateIndex : historicalBySegment[i]) {
            if (candidateIndex >= output->historical_candidates.size()) continue;
            const HistoricalAnchorCandidate& candidate =
                output->historical_candidates[candidateIndex];
            if (candidate.accepted && candidate.map_from_local.IsFinite()) {
                historicalCandidateIndices.push_back(candidateIndex);
            }
        }
        for (std::size_t slot = segments[i].info.first_frame_slot;
             slot <= segments[i].info.last_frame_slot; ++slot) {
            RetroactiveFramePose pose;
            if (resolved[i]) {
                RetroactiveSimilarity frameMapFromLocal =
                    output->transforms[i].map_from_segment;
                const float resolvedSegmentScale = frameMapFromLocal.scale;
                const bool stableBridge = frames[slot].bridge_stable &&
                    FrameBridge(frames[slot]).IsFinite();
                const bool priorPoseAnchor = !stableBridge &&
                    PriorPoseUsable(frames[slot], config);
                bool historicalCandidateConsensusAccepted = false;
                bool historicalCandidatePnpBased = false;
                const bool hasHistoricalCandidateTransform = !stableBridge &&
                    !priorPoseAnchor &&
                    HistoricalTransformForFrame(
                        slot, historicalCandidateIndices,
                        output->historical_candidates, &frameMapFromLocal,
                        &historicalCandidateConsensusAccepted,
                        &historicalCandidatePnpBased, &frames[slot],
                        resolvedSegmentScale);
                if (stableBridge) {
                    // Published, stable online poses remain exactly at their
                    // own archived transform even when the segment graph
                    // estimates a different placement for its drifting tail.
                    frameMapFromLocal = FrameBridge(frames[slot]);
                } else if (priorPoseAnchor) {
                    frameMapFromLocal = PnpMapFromLocal(frames[slot],
                        frames[slot].prior_camera_from_map, resolvedSegmentScale);
                }
                const bool stableAnchor = stableBridge || priorPoseAnchor;
                pose = PoseForFrame(frames[slot], slot, segments[i].info.segment_id,
                                    frameMapFromLocal, stableAnchor);
                pose.historical_pnp_consensus =
                    hasHistoricalCandidateTransform &&
                    historicalCandidatePnpBased &&
                    historicalCandidateConsensusAccepted;
                if (priorPoseAnchor && pose.resolved) {
                    pose.reason = "prior_pose_anchor";
                } else if (hasHistoricalCandidateTransform && !stableAnchor &&
                    pose.resolved) {
                    if (historicalCandidatePnpBased) {
                        pose.reason = "historical_pnp_anchor";
                    } else {
                        pose.reason = historicalCandidateConsensusAccepted
                            ? "historical_descriptor_consensus_anchor"
                            : "provisional_historical_descriptor_anchor";
                    }
                } else if (!stableAnchor &&
                    (output->transforms[i].reason.find("temporal_") == 0 ||
                     output->transforms[i].reason.find("provisional_") == 0)) {
                    pose.reason = output->transforms[i].reason;
                }
            } else {
                RetroactiveSimilarity exactHistoricalTransform;
                bool historicalCandidateConsensusAccepted = false;
                bool historicalCandidatePnpBased = false;
                if (PriorPoseUsable(frames[slot], config)) {
                    pose = PoseForFrame(frames[slot], slot,
                        segments[i].info.segment_id,
                        PriorPoseBridge(frames[slot]), true);
                    if (pose.resolved) pose.reason = "prior_pose_anchor";
                } else if (HistoricalTransformForFrame(
                        slot, historicalCandidateIndices,
                        output->historical_candidates,
                        &exactHistoricalTransform,
                        &historicalCandidateConsensusAccepted,
                        &historicalCandidatePnpBased)) {
                    pose = PoseForFrame(frames[slot], slot,
                        segments[i].info.segment_id,
                        exactHistoricalTransform, false);
                    pose.historical_pnp_consensus =
                        historicalCandidatePnpBased &&
                        historicalCandidateConsensusAccepted;
                    if (pose.resolved) {
                        if (historicalCandidatePnpBased) {
                            pose.reason = "historical_pnp_anchor";
                        } else {
                            // A single-frame 3-D fit can locate only the frame
                            // that supplied it. Keep it diagnostic and exclude
                            // its observations from persistent-map updates.
                            pose.reason = historicalCandidateConsensusAccepted
                                ? "historical_descriptor_consensus_anchor"
                                : "provisional_historical_descriptor_anchor";
                        }
                    }
                } else {
                    pose.frame_slot = slot;
                    pose.frame_index = frames[slot].frame_index;
                    pose.segment_id = segments[i].info.segment_id;
                    pose.map_from_local = output->transforms[i].map_from_segment;
                    pose.reason = "segment_unresolved";
                }
            }
            if (pose.resolved) ++output->report.resolved_frames;
            else ++output->report.unresolved_frames;
            output->poses.push_back(pose);
        }
    }

    // Refine anchor-bracketed parts of the resolved metric trajectory only
    // after segment registration has produced validated map-frame poses. The
    // frame pass is separate from the segment Sim(3) graph and leaves temporal
    // bridge-only frames and unsupported tails unchanged.
    const FrameMotionGraphRefinementResult frameMotionResult =
        RefineFrameMotionGraph(config, frames, &output->poses);
    output->report.frame_motion_refinement_applied =
        frameMotionResult.applied;
    output->report.frame_motion_refinement_iterations =
        frameMotionResult.iterations;
    output->report.frame_motion_refinement_nodes = frameMotionResult.nodes;
    output->report.frame_motion_refinement_edges = frameMotionResult.edges;
    output->report.frame_motion_refinement_anchors = frameMotionResult.anchors;
    output->report.frame_motion_rmse_before = static_cast<float>(
        frameMotionResult.rmse_before);
    output->report.frame_motion_rmse_after = static_cast<float>(
        frameMotionResult.rmse_after);
    output->report.frame_motion_refinement_windows =
        frameMotionResult.windows;
    output->report.frame_motion_refinement_windows_applied =
        frameMotionResult.windows_applied;
    output->report.frame_motion_refinement_windows_rejected =
        frameMotionResult.windows_rejected;
    output->report.frame_motion_refinement_supported_nodes =
        frameMotionResult.supported_nodes;
    return true;
}

bool RetroactiveSubmapRegistration::RefineFrameMotion(
    const ExplorationSubmap& archive,
    const RetroactiveSubmapConfig& config,
    RetroactiveSubmapResult* result,
    std::string* error) {
    if (!result) {
        if (error) *error = "frame motion refinement result is null";
        return false;
    }
    if (result->poses.size() < archive.Frames().size()) {
        if (error) *error = "frame motion refinement has no pose for every archive frame";
        return false;
    }
    const FrameMotionGraphRefinementResult refinement =
        RefineFrameMotionGraph(config, archive.Frames(), &result->poses);
    result->report.frame_motion_refinement_applied = refinement.applied;
    result->report.frame_motion_refinement_iterations = refinement.iterations;
    result->report.frame_motion_refinement_nodes = refinement.nodes;
    result->report.frame_motion_refinement_edges = refinement.edges;
    result->report.frame_motion_refinement_anchors = refinement.anchors;
    result->report.frame_motion_rmse_before = static_cast<float>(
        refinement.rmse_before);
    result->report.frame_motion_rmse_after = static_cast<float>(
        refinement.rmse_after);
    result->report.frame_motion_refinement_windows = refinement.windows;
    result->report.frame_motion_refinement_windows_applied =
        refinement.windows_applied;
    result->report.frame_motion_refinement_windows_rejected =
        refinement.windows_rejected;
    result->report.frame_motion_refinement_supported_nodes =
        refinement.supported_nodes;
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
