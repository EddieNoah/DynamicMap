#include "PostScanMonoGeometryRefiner.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {
namespace {

using Landmark = PostScanLocalMapSnapshot::Landmark;
using LandmarkVector = PostScanLocalMapSnapshot::LandmarkVector;
using Observation = PostScanLocalMapSnapshot::Observation;

constexpr float kPi = 3.14159265358979323846f;

bool Fail(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

struct PoseState {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    uint64_t id = 0;
    double timestamp = 0.0;
    Eigen::Matrix4f initial = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f current = Eigen::Matrix4f::Identity();
    bool fixed = false;
    std::size_t observations = 0;
};
using PoseStateVector = std::vector<PoseState, Eigen::aligned_allocator<PoseState>>;

struct Pair {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3f source = Eigen::Vector3f::Zero();
    Eigen::Vector3f target = Eigen::Vector3f::Zero();
    uint64_t id = kInvalidVisualTrackId;
};
using PairVector = std::vector<Pair, Eigen::aligned_allocator<Pair>>;

bool FiniteTransform(const Eigen::Matrix4f& transform) {
    if (!transform.allFinite()) return false;
    const Eigen::Matrix3f rotation = transform.block<3,3>(0,0);
    return (rotation.transpose()*rotation-Eigen::Matrix3f::Identity()).norm() < 2e-3f &&
        std::abs(rotation.determinant()-1.0f) < 2e-3f &&
        (transform.row(3)-Eigen::RowVector4f(0,0,0,1)).norm() < 2e-4f;
}

Eigen::Vector3f Apply(const Eigen::Matrix4f& transform,
                      const Eigen::Vector3f& point) {
    const Eigen::Vector4f value = transform*Eigen::Vector4f(point.x(),point.y(),point.z(),1.0f);
    if (!value.allFinite() || std::abs(value.w()) < 1e-8f)
        return Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN());
    return value.head<3>()/value.w();
}

Eigen::Matrix3f Skew(const Eigen::Vector3f& value) {
    Eigen::Matrix3f result;
    result << 0.0f,-value.z(),value.y(),
              value.z(),0.0f,-value.x(),
              -value.y(),value.x(),0.0f;
    return result;
}

Eigen::Matrix3f ProjectRotation(const Eigen::Matrix3f& value) {
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(value,Eigen::ComputeFullU|Eigen::ComputeFullV);
    Eigen::Matrix3f rotation = svd.matrixU()*svd.matrixV().transpose();
    if (rotation.determinant() < 0.0f) {
        Eigen::Matrix3f u = svd.matrixU();
        u.col(2) *= -1.0f;
        rotation = u*svd.matrixV().transpose();
    }
    return rotation;
}

Eigen::Vector3f RotationVector(const Eigen::Matrix3f& value) {
    const Eigen::AngleAxisf angleAxis(ProjectRotation(value));
    if (!std::isfinite(angleAxis.angle()) || angleAxis.angle() < 1e-8f)
        return Eigen::Vector3f::Zero();
    return angleAxis.axis()*angleAxis.angle();
}

Eigen::Matrix4f ExpPose(const Eigen::Matrix<float,6,1>& delta) {
    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    const float angle = delta.head<3>().norm();
    result.block<3,3>(0,0) = angle > 1e-8f
        ? Eigen::AngleAxisf(angle,delta.head<3>()/angle).toRotationMatrix()
        : Eigen::Matrix3f::Identity();
    result.block<3,1>(0,3) = delta.tail<3>();
    return result;
}

Eigen::Matrix<float,6,1> PoseCorrection(const PoseState& state) {
    const Eigen::Matrix4f correction = state.current*state.initial.inverse();
    Eigen::Matrix<float,6,1> value;
    value.head<3>() = RotationVector(correction.block<3,3>(0,0));
    value.tail<3>() = correction.block<3,1>(0,3);
    return value;
}

bool Project(const Observation& observation, const Eigen::Vector3f& point,
             Eigen::Vector2f* residual,
             Eigen::Matrix<float,2,6>* poseJacobian = nullptr,
             Eigen::Matrix<float,2,3>* pointJacobian = nullptr) {
    const Eigen::Matrix3f rotation = observation.camera_from_local.block<3,3>(0,0);
    const Eigen::Vector3f cameraPoint = rotation*point+
        observation.camera_from_local.block<3,1>(0,3);
    if (!cameraPoint.allFinite() || cameraPoint.z() <= 1e-5f) return false;
    const float inverseZ = 1.0f/cameraPoint.z();
    const Eigen::Vector2f projected(
        observation.fx*cameraPoint.x()*inverseZ+observation.cx,
        observation.fy*cameraPoint.y()*inverseZ+observation.cy);
    if (!projected.allFinite()) return false;
    *residual = projected-observation.pixel;
    if (poseJacobian || pointJacobian) {
        Eigen::Matrix<float,2,3> projection;
        projection << observation.fx*inverseZ,0.0f,
            -observation.fx*cameraPoint.x()*inverseZ*inverseZ,
            0.0f,observation.fy*inverseZ,
            -observation.fy*cameraPoint.y()*inverseZ*inverseZ;
        if (pointJacobian) *pointJacobian = projection*rotation;
        if (poseJacobian) {
            Eigen::Matrix<float,3,6> motion;
            motion.block<3,3>(0,0) = -Skew(cameraPoint);
            motion.block<3,3>(0,3) = Eigen::Matrix3f::Identity();
            *poseJacobian = projection*motion;
        }
    }
    return true;
}

Eigen::Matrix4f EstimateRigid(const PairVector& pairs) {
    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    if (pairs.size() < 3) return result;
    Eigen::Vector3d sourceMean = Eigen::Vector3d::Zero();
    Eigen::Vector3d targetMean = Eigen::Vector3d::Zero();
    for (const Pair& pair : pairs) {
        sourceMean += pair.source.cast<double>();
        targetMean += pair.target.cast<double>();
    }
    sourceMean /= static_cast<double>(pairs.size());
    targetMean /= static_cast<double>(pairs.size());
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const Pair& pair : pairs)
        covariance += (pair.target.cast<double>()-targetMean) *
            (pair.source.cast<double>()-sourceMean).transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance,
        Eigen::ComputeFullU|Eigen::ComputeFullV);
    Eigen::Matrix3d rotation = svd.matrixU()*svd.matrixV().transpose();
    if (rotation.determinant() < 0.0) {
        Eigen::Matrix3d u = svd.matrixU();
        u.col(2) *= -1.0;
        rotation = u*svd.matrixV().transpose();
    }
    result.block<3,3>(0,0) = rotation.cast<float>();
    result.block<3,1>(0,3) = (targetMean-rotation*sourceMean).cast<float>();
    return result;
}

Eigen::Matrix4f EstimateRobustRigid(const PairVector& pairs, float threshold) {
    if (pairs.size() < 3) return Eigen::Matrix4f::Identity();
    Eigen::Matrix4f best = Eigen::Matrix4f::Identity();
    std::size_t bestInliers = 0;
    float bestError = std::numeric_limits<float>::infinity();
    std::size_t trials = 0;
    for (std::size_t i = 0; i + 2 < pairs.size() && trials < 128; ++i) {
        for (std::size_t j = i + 1; j + 1 < pairs.size() && trials < 128; ++j) {
            for (std::size_t k = j + 1; k < pairs.size() && trials < 128; ++k) {
                ++trials;
                PairVector seed{pairs[i],pairs[j],pairs[k]};
                const Eigen::Vector3f sourceA = seed[1].source-seed[0].source;
                const Eigen::Vector3f sourceB = seed[2].source-seed[0].source;
                const Eigen::Vector3f targetA = seed[1].target-seed[0].target;
                const Eigen::Vector3f targetB = seed[2].target-seed[0].target;
                if (sourceA.cross(sourceB).squaredNorm() < 1e-8f ||
                    targetA.cross(targetB).squaredNorm() < 1e-8f) continue;
                const Eigen::Matrix4f candidate = EstimateRigid(seed);
                std::size_t inliers = 0;
                float error = 0.0f;
                for (const Pair& pair : pairs) {
                    const float distance =
                        (Apply(candidate,pair.source)-pair.target).norm();
                    if (std::isfinite(distance) && distance <= threshold) {
                        ++inliers;
                        error += distance*distance;
                    }
                }
                if (inliers > bestInliers ||
                    (inliers == bestInliers && error < bestError)) {
                    best = candidate;
                    bestInliers = inliers;
                    bestError = error;
                }
            }
        }
    }
    // Do not fit all correspondences when RANSAC has no valid 3-point
    // consensus. In a monocular scan this fallback can turn unrelated prior
    // tracks into a plausible-looking but wrong gauge seed.
    if (bestInliers < 3) return Eigen::Matrix4f::Identity();
    PairVector inliers;
    inliers.reserve(bestInliers);
    for (const Pair& pair : pairs) {
        if ((Apply(best,pair.source)-pair.target).norm() <= threshold)
            inliers.push_back(pair);
    }
    return inliers.size() >= 3 ? EstimateRigid(inliers) : best;
}

float HuberWeight(float norm, float threshold) {
    if (!std::isfinite(norm) || norm <= 0.0f) return 1.0f;
    return norm <= threshold ? 1.0f : threshold/norm;
}

float Cost(const LandmarkVector& landmarks, const Eigen::Matrix4f& targetFromLocal,
           const std::unordered_map<uint64_t,std::size_t>& poseIndex,
           const PoseStateVector& poses, const PairVector& anchors,
           const PostScanMonoGeometryRefiner::Config& config,
           std::vector<float>* reprojectionResiduals = nullptr,
           std::size_t* supported = nullptr) {
    double cost = 0.0;
    const float threshold = std::max(0.1f,config.huber_pixel_error);
    // A failed projection is evidence that the candidate has become
    // geometrically invalid.  Silently dropping it lets a pose update reduce
    // the objective by moving points behind a camera.
    constexpr double kInvalidProjectionCost = 1.0e8;
    if (reprojectionResiduals) reprojectionResiduals->clear();
    if (supported) *supported = 0;
    for (const Landmark& landmark : landmarks) {
        for (const Observation& original : landmark.observations) {
            const auto poseIt = poseIndex.find(original.keyframe_id);
            if (poseIt == poseIndex.end()) continue;
            Observation observation = original;
            if (observation.camera_side == 0)
                observation.camera_from_local = poses[poseIt->second].current;
            Eigen::Vector2f residual;
            if (!Project(observation,landmark.position,&residual)) {
                cost += kInvalidProjectionCost;
                continue;
            }
            const float norm = residual.norm();
            if (reprojectionResiduals) reprojectionResiduals->push_back(norm);
            if (norm <= config.maximum_normalized_reprojection_error && supported)
                ++*supported;
            const float weight = HuberWeight(norm,threshold);
            cost += static_cast<double>(weight)*residual.squaredNorm();
        }
    }
    const float anchorWeight = std::max(0.0f,config.anchor_weight);
    for (const Pair& pair : anchors) {
        const Eigen::Vector3f transformed = Apply(targetFromLocal,pair.source);
        if (!transformed.allFinite()) {
            cost += kInvalidProjectionCost;
            continue;
        }
        const float norm = (transformed-pair.target).norm();
        const float weight = HuberWeight(norm,std::max(0.05f,config.minimum_anchor_inlier_distance_m));
        cost += static_cast<double>(anchorWeight*weight)*std::pow(norm,2.0f);
    }
    for (std::size_t index = 0; index < poses.size(); ++index) {
        if (poses[index].fixed) continue;
        const Eigen::Matrix<float,6,1> correction = PoseCorrection(poses[index]);
        cost += static_cast<double>(config.pose_prior_weight)*correction.squaredNorm();
    }
    return static_cast<float>(cost);
}

float Percentile95(std::vector<float> values) {
    if (values.empty()) return -1.0f;
    std::sort(values.begin(),values.end());
    const std::size_t index = static_cast<std::size_t>(0.95*(values.size()-1));
    return values[index];
}

// Keep anchor source coordinates synchronized with the value-only point
// states.  Pair::source is intentionally cached for the initial rigid gauge,
// but point refinement must update it before evaluating anchor residuals.
void RefreshAnchorSources(const LandmarkVector& landmarks,
                          PairVector* anchors) {
    if (!anchors || anchors->empty()) return;
    std::unordered_map<uint64_t, const Eigen::Vector3f*> positions;
    positions.reserve(landmarks.size());
    for (const Landmark& landmark : landmarks)
        if (landmark.position.allFinite())
            positions.emplace(landmark.id, &landmark.position);
    for (Pair& anchor : *anchors) {
        const auto found = positions.find(anchor.id);
        if (found != positions.end() && found->second->allFinite())
            anchor.source = *found->second;
    }
}

bool ValidConfig(const PostScanMonoGeometryRefiner::Config& config) {
    return config.maximum_iterations >= 1 && config.maximum_iterations <= 50 &&
        config.point_iterations >= 0 && config.point_iterations <= 20 &&
        config.minimum_pose_observations >= 1 &&
        std::isfinite(config.maximum_normalized_reprojection_error) &&
        config.maximum_normalized_reprojection_error > 0.0f &&
        std::isfinite(config.huber_pixel_error) && config.huber_pixel_error > 0.0f &&
        std::isfinite(config.pose_prior_weight) && config.pose_prior_weight >= 0.0f &&
        std::isfinite(config.imu_motion_regularization) && config.imu_motion_regularization >= 0.0f &&
        std::isfinite(config.anchor_weight) && config.anchor_weight >= 0.0f &&
        std::isfinite(config.maximum_pose_translation_correction_m) &&
        config.maximum_pose_translation_correction_m > 0.0f &&
        std::isfinite(config.maximum_pose_rotation_correction_deg) &&
        config.maximum_pose_rotation_correction_deg > 0.0f &&
        std::isfinite(config.minimum_cost_improvement_ratio) &&
        config.minimum_cost_improvement_ratio >= 0.0f &&
        config.maximum_anchor_count > 0;
}

bool HasNondegenerateAnchorTriplet(const PairVector& anchors) {
    if (anchors.size() < 3) return false;
    for (std::size_t i = 0; i + 2 < anchors.size(); ++i) {
        for (std::size_t j = i + 1; j + 1 < anchors.size(); ++j) {
            const Eigen::Vector3f sourceA = anchors[j].source - anchors[i].source;
            const Eigen::Vector3f targetA = anchors[j].target - anchors[i].target;
            for (std::size_t k = j + 1; k < anchors.size(); ++k) {
                const Eigen::Vector3f sourceB = anchors[k].source - anchors[i].source;
                const Eigen::Vector3f targetB = anchors[k].target - anchors[i].target;
                if (sourceA.cross(sourceB).squaredNorm() >= 1e-8f &&
                    targetA.cross(targetB).squaredNorm() >= 1e-8f) {
                    return true;
                }
            }
        }
    }
    return false;
}

void LimitPoseCorrection(PoseState* state, float maximumTranslation,
                         float maximumRotation) {
    if (!state) return;
    Eigen::Matrix<float,6,1> correction = PoseCorrection(*state);
    if (!correction.allFinite()) return;
    const float translation = correction.tail<3>().norm();
    if (translation > maximumTranslation && translation > 1e-8f)
        correction.tail<3>() *= maximumTranslation/translation;
    const float rotation = correction.head<3>().norm();
    if (rotation > maximumRotation && rotation > 1e-8f)
        correction.head<3>() *= maximumRotation/rotation;
    state->current = ExpPose(correction)*state->initial;
}

}  // namespace

bool PostScanMonoGeometryRefiner::Refine(
    LandmarkVector* landmarks, const AnchorVector& requestedAnchors,
    const Config& config, Report* report, std::string* error) {
    Report audit;
    if (!landmarks || !ValidConfig(config))
        return Fail(error,"invalid mono geometry refinement input");
    const LandmarkVector inputBeforeRefinement = *landmarks;
    audit.input_landmarks = landmarks->size();
    std::unordered_map<uint64_t,std::size_t> poseIndex;
    PoseStateVector poses;
    for (Landmark& landmark : *landmarks) {
        if (!landmark.position.allFinite()) continue;
        for (const Observation& observation : landmark.observations) {
            if (observation.camera_side != 0) continue;
            if (observation.keyframe_id == kInvalidVisualTrackId ||
                !std::isfinite(observation.timestamp)) continue;
            ++audit.input_observations;
            if (!FiniteTransform(observation.camera_from_local)) continue;
            auto inserted = poseIndex.emplace(observation.keyframe_id,poses.size());
            if (inserted.second) {
                PoseState state;
                state.id = observation.keyframe_id;
                state.timestamp = observation.timestamp;
                state.initial = observation.camera_from_local;
                state.current = observation.camera_from_local;
                poses.push_back(state);
            }
            ++poses[inserted.first->second].observations;
        }
    }
    // The first temporally ordered pose is the local gauge.  A zero ID is
    // valid, so initialization above uses the observation count as identity.
    std::sort(poses.begin(),poses.end(),[](const PoseState& left,
                                           const PoseState& right) {
        if (left.timestamp != right.timestamp) return left.timestamp < right.timestamp;
        return left.id < right.id;
    });
    poseIndex.clear();
    for (std::size_t index = 0; index < poses.size(); ++index) {
        poses[index].fixed = index == 0;
        poseIndex[poses[index].id] = index;
    }
    audit.pose_nodes = poses.size();
    audit.attempted = config.enabled && poses.size() > 0;
    if (!config.enabled) {
        audit.rejection_reason = "mono geometry refinement disabled";
        if (report) *report = audit;
        if (error) error->clear();
        return true;
    }
    if (poses.size() < 2) {
        audit.rejection_reason = "fewer than two temporary keyframe poses";
        if (report) *report = audit;
        if (error) error->clear();
        return true;
    }

    std::unordered_map<uint64_t,const Eigen::Vector3f*> sourcePositions;
    sourcePositions.reserve(landmarks->size());
    for (const Landmark& landmark : *landmarks)
        sourcePositions.emplace(landmark.id,&landmark.position);
    PairVector anchors;
    std::set<uint64_t> seenAnchorIds;
    audit.anchor_candidates = requestedAnchors.size();
    for (const Anchor& requested : requestedAnchors) {
        if (anchors.size() >= config.maximum_anchor_count ||
            requested.local_track_id == kInvalidVisualTrackId ||
            !requested.target_position.allFinite() ||
            !seenAnchorIds.insert(requested.local_track_id).second) continue;
        const auto source = sourcePositions.find(requested.local_track_id);
        if (source == sourcePositions.end() || !source->second->allFinite()) continue;
        anchors.push_back({*source->second,requested.target_position,requested.local_track_id});
    }
    Eigen::Matrix4f targetFromLocal = EstimateRobustRigid(
        anchors,config.minimum_anchor_inlier_distance_m);
    if (!FiniteTransform(targetFromLocal)) targetFromLocal = Eigen::Matrix4f::Identity();
    bool anchorsGeometricallySupported = false;
    if (HasNondegenerateAnchorTriplet(anchors)) {
        PairVector inliers;
        for (const Pair& pair : anchors) {
            if ((Apply(targetFromLocal,pair.source)-pair.target).norm() <=
                config.minimum_anchor_inlier_distance_m) inliers.push_back(pair);
        }
        if (inliers.size() >= 3 && HasNondegenerateAnchorTriplet(inliers)) {
            anchors = inliers;
            targetFromLocal = EstimateRigid(anchors);
            anchorsGeometricallySupported = FiniteTransform(targetFromLocal);
        }
    }
    // Score the captured gauge before applying any prior-supported coarse
    // seed.  The seed preserves all pixels, so its benefit is visible through
    // the anchor residual rather than a misleading post-seed baseline.
    RefreshAnchorSources(*landmarks,&anchors);
    std::vector<float> initialResiduals;
    std::size_t initialSupported = 0;
    const float initialCost = Cost(
        *landmarks,Eigen::Matrix4f::Identity(),poseIndex,poses,anchors,
        config,&initialResiduals,&initialSupported);
    audit.initial_cost = initialCost;
    audit.reprojection_p95_before_px = Percentile95(initialResiduals);
    audit.supported_observations = initialSupported;
    if (!std::isfinite(initialCost) || initialCost <= 0.0f) {
        audit.rejection_reason = "no finite mono reprojection cost";
        if (report) *report = audit;
        if (error) error->clear();
        return true;
    }

    // Use prior-supported correspondences only as a coarse seed.  Re-express
    // the value-only scan in that temporary gauge, then let the pixel/IMU
    // refinement and the unchanged scan-end registration gates verify it.
    Eigen::Matrix4f coarseTransform = Eigen::Matrix4f::Identity();
    bool coarseSeedApplied = false;
    if (anchorsGeometricallySupported && FiniteTransform(targetFromLocal)) {
        coarseTransform = targetFromLocal;
        const Eigen::Matrix4f coarseInverse = targetFromLocal.inverse();
        if (!coarseInverse.allFinite())
            return Fail(error,"coarse mono anchor transform is non-invertible");
        for (Landmark& landmark : *landmarks) {
            landmark.position = Apply(targetFromLocal,landmark.position);
            if (!landmark.position.allFinite())
                return Fail(error,"coarse mono anchor transform produced non-finite point");
            for (Observation& observation : landmark.observations) {
                const Eigen::Matrix4f updated =
                    observation.camera_from_local * coarseInverse;
                if (!FiniteTransform(updated))
                    return Fail(error,"coarse mono anchor transform produced invalid pose");
                observation.camera_from_local = updated;
            }
        }
        for (PoseState& state : poses) {
            // Keep the pose override in the same temporary gauge as the
            // transformed points. The exported left correction is then an
            // incremental pose update; the caller applies coarseInverse to
            // the original finalized pose copy exactly once.
            state.initial = state.initial * coarseInverse;
            state.current = state.current * coarseInverse;
        }
        for (Pair& pair : anchors) pair.source = Apply(targetFromLocal,pair.source);
        targetFromLocal = Eigen::Matrix4f::Identity();
        coarseSeedApplied = true;
    }
    audit.anchor_inliers = anchors.size();
    RefreshAnchorSources(*landmarks,&anchors);
    std::vector<float> residuals;
    std::size_t supported = 0;

    LandmarkVector original = *landmarks;
    PoseStateVector originalPoses = poses;
    // The coarse anchor seed changes the pose-prior term while preserving
    // pixel reprojection. Start optimization from its actual post-seed cost;
    // otherwise the seed's regularization penalty is misclassified as a
    // refinement improvement or rejection.
    const float seedCost = Cost(*landmarks,targetFromLocal,poseIndex,poses,
                                anchors,config,nullptr,nullptr);
    float acceptedCost = std::isfinite(seedCost) ? seedCost : initialCost;
    const float maxRotation = config.maximum_pose_rotation_correction_deg*kPi/180.0f;
    for (int iteration = 0; iteration < config.maximum_iterations; ++iteration) {
        ++audit.iterations;
        // Update points against the currently corrected temporary camera poses.
        for (Landmark& landmark : *landmarks) {
            if (landmark.observations.size() < 2) continue;
            PostScanLocalMapSnapshot::Landmark candidate = landmark;
            for (Observation& observation : candidate.observations) {
                const auto poseIt = poseIndex.find(observation.keyframe_id);
                if (observation.camera_side == 0 && poseIt != poseIndex.end())
                    observation.camera_from_local = poses[poseIt->second].current;
            }
            PostScanLocalMapSnapshot::Config pointConfig;
            pointConfig.maximum_normalized_reprojection_error = config.maximum_normalized_reprojection_error;
            pointConfig.minimum_inlier_ratio = 0.55f;
            pointConfig.refinement_iterations = config.point_iterations;
            Eigen::Vector3f position;
            std::string pointError;
            if (PostScanLocalMapSnapshot::RefineLandmark(candidate,pointConfig,&position,&pointError) &&
                position.allFinite() && (position-landmark.position).norm() < 0.5f) {
                landmark.position = position;
                ++audit.point_updates;
            }
            // Prior-map correspondences provide the metric/gauge constraint
            // that reprojection alone cannot supply. Pull anchored points
            // toward the robust initial Sim(3)/SE(3) gauge target on the
            // temporary copy; the next pose step then sees this constrained
            // point through its pixel residuals.
            for (const Pair& anchor : anchors) {
                if (!coarseSeedApplied) break;
                if (anchor.id != landmark.id) continue;
                const Eigen::Vector3f targetLocal =
                    Apply(targetFromLocal.inverse(),anchor.target);
                if (!targetLocal.allFinite()) break;
                const float distance = (targetLocal-landmark.position).norm();
                if (!std::isfinite(distance) || distance >
                        4.0f*std::max(0.05f,
                            config.minimum_anchor_inlier_distance_m)) break;
                const float weight = std::max(0.0f,config.anchor_weight);
                const float alpha = weight > 0.0f ? weight/(1.0f+weight) : 0.0f;
                if (alpha > 0.0f) {
                    landmark.position += alpha*(targetLocal-landmark.position);
                    ++audit.point_updates;
                }
                break;
            }
        }
        RefreshAnchorSources(*landmarks,&anchors);
        PoseStateVector proposal = poses;
        for (std::size_t poseIndexValue = 0; poseIndexValue < poses.size(); ++poseIndexValue) {
            // Without a non-degenerate prior-map gauge, reprojection alone
            // cannot safely move a monocular/IMU pose chain. Point-only
            // conditioning above remains allowed on the temporary copy.
            if (!coarseSeedApplied) continue;
            PoseState& state = poses[poseIndexValue];
            if (state.fixed || state.observations < static_cast<std::size_t>(config.minimum_pose_observations)) continue;
            Eigen::Matrix<float,6,6> hessian = Eigen::Matrix<float,6,6>::Zero();
            Eigen::Matrix<float,6,1> gradient = Eigen::Matrix<float,6,1>::Zero();
            for (const Landmark& landmark : *landmarks) {
                for (const Observation& originalObservation : landmark.observations) {
                    if (originalObservation.keyframe_id != state.id) continue;
                    if (originalObservation.camera_side != 0) continue;
                    Observation observation = originalObservation;
                    observation.camera_from_local = state.current;
                    Eigen::Vector2f residual;
                    Eigen::Matrix<float,2,6> jacobian;
                    if (!Project(observation,landmark.position,&residual,&jacobian,nullptr)) continue;
                    const float weight = HuberWeight(residual.norm(),config.huber_pixel_error) *
                        std::max(0.1f,std::sqrt(observation.inverse_sigma2));
                    hessian += weight*jacobian.transpose()*jacobian;
                    gradient += weight*jacobian.transpose()*residual;
                }
            }
            const Eigen::Matrix<float,6,1> correction = PoseCorrection(state);
            hessian.diagonal().array() += config.pose_prior_weight;
            gradient += config.pose_prior_weight*correction;
            if (poseIndexValue > 0) {
                const Eigen::Matrix<float,6,1> previous = PoseCorrection(poses[poseIndexValue-1]);
                hessian.diagonal().array() += config.imu_motion_regularization;
                gradient += config.imu_motion_regularization*(correction-previous);
            }
            if (poseIndexValue+1 < poses.size()) {
                const Eigen::Matrix<float,6,1> next = PoseCorrection(poses[poseIndexValue+1]);
                hessian.diagonal().array() += config.imu_motion_regularization;
                gradient += config.imu_motion_regularization*(correction-next);
            }
            hessian.diagonal().array() += 1e-4f;
            const Eigen::Matrix<float,6,1> step = -hessian.ldlt().solve(gradient);
            if (!step.allFinite()) continue;
            Eigen::Matrix<float,6,1> bounded = step;
            const float translation = bounded.tail<3>().norm();
            if (translation > config.maximum_pose_translation_correction_m)
                bounded.tail<3>() *= config.maximum_pose_translation_correction_m/translation;
            const float rotation = bounded.head<3>().norm();
            if (rotation > maxRotation) bounded.head<3>() *= maxRotation/rotation;
            proposal[poseIndexValue].current = ExpPose(bounded)*state.current;
            // The per-step clamp above is insufficient over multiple
            // iterations. Clamp the correction relative to the immutable
            // temporary initial pose as well.
            LimitPoseCorrection(&proposal[poseIndexValue],
                                config.maximum_pose_translation_correction_m,
                                maxRotation);
            ++audit.pose_updates;
        }
        const float proposalCost = Cost(*landmarks,targetFromLocal,poseIndex,proposal,anchors,config,nullptr,nullptr);
        const float improvement = acceptedCost > 1e-6f ? (acceptedCost-proposalCost)/acceptedCost : 0.0f;
        if (!std::isfinite(proposalCost) || proposalCost >= acceptedCost ||
            improvement < config.minimum_cost_improvement_ratio) {
            *landmarks = original;
            poses = originalPoses;
            audit.rolled_back = true;
            break;
        }
        poses = proposal;
        acceptedCost = proposalCost;
        original = *landmarks;
        originalPoses = poses;
    }
    for (Landmark& landmark : *landmarks)
        for (Observation& observation : landmark.observations) {
            const auto poseIt = poseIndex.find(observation.keyframe_id);
            if (observation.camera_side == 0 && poseIt != poseIndex.end())
                observation.camera_from_local = poses[poseIt->second].current;
        }
    RefreshAnchorSources(*landmarks,&anchors);
    residuals.clear();
    const float finalCost = Cost(*landmarks,targetFromLocal,poseIndex,poses,anchors,config,&residuals,&supported);
    audit.final_cost = finalCost;
    audit.reprojection_p95_after_px = Percentile95(residuals);
    audit.supported_observations = supported;
    for (const PoseState& state : poses) {
        const Eigen::Matrix<float,6,1> correction = PoseCorrection(state);
        audit.maximum_pose_translation_correction_m = std::max(
            audit.maximum_pose_translation_correction_m,correction.tail<3>().norm());
        audit.maximum_pose_rotation_correction_deg = std::max(
            audit.maximum_pose_rotation_correction_deg,
            correction.head<3>().norm()*180.0f/kPi);
    }
    const float acceptanceBaseline = std::isfinite(seedCost)
        ? seedCost : initialCost;
    const float relativeImprovement = acceptanceBaseline > 1e-6f
        ? (acceptanceBaseline-finalCost)/acceptanceBaseline : 0.0f;
    // A rigid anchor seed can solve the gauge without changing pixel
    // reprojection at all.  Count that seed as the improvement when it lowers
    // the pre-seed robust cost; subsequent refinement must still not worsen
    // the seeded state.  Without a seed, require the usual cost decrease.
    const float seedImprovement = initialCost > 1e-6f
        ? (initialCost-acceptanceBaseline)/initialCost : 0.0f;
    const bool seededImprovement = coarseSeedApplied &&
        std::isfinite(seedCost) && seedCost <= initialCost &&
        seedImprovement >= config.minimum_cost_improvement_ratio;
    const bool refinementImprovement = !coarseSeedApplied &&
        relativeImprovement >= config.minimum_cost_improvement_ratio;
    const bool seededStatePreserved = coarseSeedApplied &&
        std::isfinite(finalCost) && finalCost <= acceptanceBaseline + 1e-5f;
    const bool poseCorrectionWithinLimits =
        audit.maximum_pose_translation_correction_m <=
            config.maximum_pose_translation_correction_m + 1e-4f &&
        audit.maximum_pose_rotation_correction_deg <=
            config.maximum_pose_rotation_correction_deg + 1e-3f;
    audit.accepted = std::isfinite(finalCost) &&
        ((seededImprovement && seededStatePreserved) ||
         (refinementImprovement && finalCost < acceptanceBaseline)) &&
        poseCorrectionWithinLimits;
    audit.coarse_transform_applied =
        !coarseTransform.isApprox(Eigen::Matrix4f::Identity(),1e-6f);
    audit.coarse_map_from_local = coarseTransform;
    if (!audit.accepted) {
        *landmarks = inputBeforeRefinement;
        audit.rolled_back = true;
        audit.rejection_reason = poseCorrectionWithinLimits
            ? "temporary mono refinement did not reduce robust cost"
            : "temporary mono refinement exceeded pose correction limit";
    }
    audit.pose_overrides.clear();
    audit.pose_overrides.reserve(poses.size());
    for (const PoseState& state : poses) {
        PostScanMonoGeometryRefiner::Report::PoseOverride override;
        override.keyframe_id = state.id;
        override.timestamp = state.timestamp;
        override.initial_camera_from_local = state.initial;
        override.camera_from_local = state.current;
        audit.pose_overrides.push_back(std::move(override));
    }
    if (report) *report = audit;
    if (error) error->clear();
    return true;
}

}  // namespace ORB_SLAM3
