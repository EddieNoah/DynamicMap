/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#include "Optimizer.h"
#include "MapReprojectionUtils.h"
#include "NativeMapReprojection.h"


#include <algorithm>
#include <complex>
#include <cstdlib>
#include <limits>
#include <string>
#include <cctype>

#include <Eigen/StdVector>
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>

#include "third_party/g2o/g2o/core/sparse_block_matrix.h"
#include "third_party/g2o/g2o/core/block_solver.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_gauss_newton.h"
#include "third_party/g2o/g2o/solvers/linear_solver_eigen.h"
#include "third_party/g2o/g2o/types/types_six_dof_expmap.h"
#include "third_party/g2o/g2o/core/robust_kernel_impl.h"
#include "third_party/g2o/g2o/solvers/linear_solver_dense.h"
#include "G2oTypes.h"
#include "Converter.h"

#include<mutex>

#include "OptimizableTypes.h"


namespace ORB_SLAM3
{

namespace
{

bool KeyFrameIdLess(const KeyFrame* left, const KeyFrame* right)
{
    return left->mnId < right->mnId;
}

bool MapPointIdLess(const MapPoint* left, const MapPoint* right)
{
    return left->mnId < right->mnId;
}

using OrderedObservation =
    std::pair<KeyFrame*, std::tuple<int, int>>;

std::vector<OrderedObservation> ObservationsByKeyFrameId(
    const std::map<KeyFrame*, std::tuple<int, int>>& observations)
{
    std::vector<OrderedObservation> ordered(
        observations.begin(), observations.end());
    std::sort(ordered.begin(), ordered.end(),
              [](const OrderedObservation& left,
                 const OrderedObservation& right) {
                  return left.first->mnId < right.first->mnId;
              });
    return ordered;
}

bool OptimizerEnvFlag(const char* name, const bool defaultValue)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    std::string value(raw);
    for(char& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if(value == "0" || value == "false" || value == "off" ||
       value == "no")
        return false;
    if(value == "1" || value == "true" || value == "on" ||
       value == "yes")
        return true;
    return defaultValue;
}

// A finite g2o state is not necessarily a physically usable inertial state.
// In particular, a nearly singular Schur system can produce a finite but
// enormous velocity which then turns the next IMU prediction into a pose
// jump.  Keep the same broad limits used by FullInertialBA at the frame-level
// optimizer boundary, before the state is copied back into Frame.
bool ValidInertialRotation(const Eigen::Matrix3d& rotation)
{
    if(!rotation.allFinite()) return false;
    const double orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm();
    const double determinant = rotation.determinant();
    return std::isfinite(orthogonality) && orthogonality < 1e-3 &&
           std::isfinite(determinant) && determinant > 0.9 &&
           determinant < 1.1;
}

bool ValidInertialBiasVectors(const Eigen::Vector3d& gyro,
                             const Eigen::Vector3d& acceleration)
{
    return gyro.allFinite() && acceleration.allFinite() &&
           gyro.norm() < 5.0 && acceleration.norm() < 20.0;
}

bool ValidInertialBias(const IMU::Bias& bias)
{
    const Eigen::Vector3d gyro(bias.bwx, bias.bwy, bias.bwz);
    const Eigen::Vector3d acceleration(bias.bax, bias.bay, bias.baz);
    return ValidInertialBiasVectors(gyro, acceleration);
}

bool ValidInertialConstraint(const ConstraintPoseImu* constraint)
{
    return constraint && ValidInertialRotation(constraint->Rwb) &&
           constraint->twb.allFinite() && constraint->vwb.allFinite() &&
           constraint->vwb.norm() < 100.0 && constraint->bg.allFinite() &&
           constraint->ba.allFinite() && constraint->bg.norm() < 5.0 &&
           constraint->ba.norm() < 20.0 && constraint->H.allFinite() &&
           constraint->gradient.allFinite();
}

// Opt-in diagnosis only. Do not change the estimator or consume evaluation
// ground truth; expose both the predicted and candidate inertial states.
void TraceInertialCandidate(const Frame* frame, const char* anchor,
                            bool accepted, const Eigen::Vector3f& predictedVelocity,
                            const ConstraintPoseImu* candidate, double poseStep)
{
    if(!OptimizerEnvFlag("ROOM_MAPPING_TRACE_INERTIAL_STATE", false)) return;
    Eigen::SelfAdjointEigenSolver<Matrix15d> spectrum(candidate->H);
    std::cout << "[InertialState] t=" << frame->mTimeStamp
              << " frame=" << frame->mnId << " anchor=" << anchor
              << " accepted=" << accepted
              << " predicted_speed=" << predictedVelocity.norm()
              << " candidate_speed=" << candidate->vwb.norm()
              << " gyro_norm=" << candidate->bg.norm()
              << " accel_norm=" << candidate->ba.norm()
              << " pose_step=" << poseStep
              << " H_min=" << spectrum.eigenvalues().minCoeff()
              << " H_max=" << spectrum.eigenvalues().maxCoeff()
              << " gradient_norm=" << candidate->gradient.norm()
              << " keyframe=" << (frame->mpLastKeyFrame
                   ? frame->mpLastKeyFrame->mnId : 0)
              << " keyframe_speed=" << (frame->mpLastKeyFrame
                   ? frame->mpLastKeyFrame->GetVelocity().norm() : 0)
              << std::endl;
}

// A g2o inertial solve can remain finite while leaving the local basin of the
// frame seed.  In particular, a weak/ill-conditioned visual--inertial system
// may trade a very large pose displacement against an invalid inertial
// residual.  The state must be checked in the same body/world convention as
// VertexPose before it is copied back into Frame.
bool ValidInertialPoseStep(const Sophus::SE3f& seedTwb,
                           const Sophus::SE3f& candidateTwb,
                           double* translationStep,
                           double* rotationStepRad)
{
    if(!seedTwb.matrix().allFinite() || !candidateTwb.matrix().allFinite())
        return false;

    const double translation =
        (candidateTwb.translation() - seedTwb.translation()).norm();
    const double rotation =
        (seedTwb.so3().inverse() * candidateTwb.so3()).log().norm();
    if(translationStep) *translationStep = translation;
    if(rotationStepRad) *rotationStepRad = rotation;
    if(!std::isfinite(translation) || !std::isfinite(rotation))
        return false;

    const char* translationRaw = std::getenv(
        "ROOM_MAPPING_INERTIAL_MAX_POSE_STEP_M");
    const char* rotationRaw = std::getenv(
        "ROOM_MAPPING_INERTIAL_MAX_POSE_STEP_DEG");
    double maximumTranslation = 0.5;
    double maximumRotationDeg = 20.0;
    if(translationRaw)
    {
        char* end = nullptr;
        const double value = std::strtod(translationRaw, &end);
        if(end != translationRaw && std::isfinite(value) && value > 0.0)
            maximumTranslation = value;
    }
    if(rotationRaw)
    {
        char* end = nullptr;
        const double value = std::strtod(rotationRaw, &end);
        if(end != rotationRaw && std::isfinite(value) && value > 0.0)
            maximumRotationDeg = value;
    }
    return translation <= maximumTranslation &&
           rotation <= maximumRotationDeg * M_PI / 180.0;
}

void RestoreFrameInertialState(
    Frame* frame, const bool hadPose, const Sophus::SE3f& pose,
    const bool hadVelocity, const Eigen::Vector3f& velocity,
    const IMU::Bias& bias, const IMU::Bias& predictedBias,
    ConstraintPoseImu* prior)
{
    if(hadPose)
        frame->SetPose(pose);
    else
        frame->ClearPose();
    if(hadVelocity)
        frame->SetVelocity(velocity);
    else
        frame->ClearVelocity();
    frame->mImuBias = bias;
    frame->mPredBias = predictedBias;
    frame->mpcpi = prior;
}

int FallbackFromInvalidInertialCandidate(
    Frame* frame, const bool hadPose, const Sophus::SE3f& pose,
    const bool hadVelocity, const Eigen::Vector3f& velocity,
    const IMU::Bias& bias, const IMU::Bias& predictedBias,
    ConstraintPoseImu* prior, const GlobalPosePrior* globalPrior,
    bool* priorEdgeAdded, const RelativeMapConstraint* relative,
    bool* relativeEdgeAdded)
{
    RestoreFrameInertialState(frame, hadPose, pose, hadVelocity, velocity,
                              bias, predictedBias, prior);

    // The visual optimizer does not produce a compatible 15D marginal prior.
    // Detach the stale/current-frame prior so that the next frame cannot reuse
    // it as if the rejected VI candidate had been committed.  The previous
    // frame owns any shared allocation and will clean it up at its normal
    // transaction boundary.
    frame->mpcpi = nullptr;
    // If the map seed was already outside the trusted reprojection basin,
    // passing the same global prior into the visual fallback simply reseeds
    // the frame at the bad pose and can re-accept the discontinuity that made
    // the VI candidate invalid.  Keep this fallback local in that case.  The
    // caller still reports the independent map match; this branch only keeps
    // the SLAM/IMU state continuous for the next prediction.
    const bool hasGlobalMapObservations =
        globalPrior && globalPrior->IsFinite() &&
        !globalPrior->observations.empty();
    const double seedResidual =
        frame->global_map_optimization.reprojection_before_px;
    const bool globalMapSeedUsable =
        !hasGlobalMapObservations ||
        (std::isfinite(seedResidual) && seedResidual <= 50.0);
    const GlobalPosePrior* visualFallbackPrior =
        globalMapSeedUsable ? globalPrior : nullptr;
    if(!globalMapSeedUsable)
    {
        std::cerr << "[Optimizer] inertial fallback ignores invalid global "
                     "map seed; using local visual optimization"
                  << " map_rmse_before_px="
                  << frame->global_map_optimization.reprojection_before_px
                  << std::endl;
        // Injected persistent points live in the same Frame association array
        // as ordinary SLAM points.  Passing a null global prior alone is not
        // sufficient: PoseOptimization would otherwise consume these points
        // as ordinary local edges and pull the fallback back to the rejected
        // map pose.  Detach only the temporary persistent associations; the
        // persistent map itself remains untouched for the next independent
        // global match.
        for(MapPoint*& point : frame->mvpMapPoints)
        {
            if(point && point->IsPersistentMapPoint())
                point = nullptr;
        }
    }
    const int inliers = Optimizer::PoseOptimization(
        frame, visualFallbackPrior, priorEdgeAdded, relative,
        relativeEdgeAdded);

    // The local visual fallback is deliberately independent of an invalid
    // global seed, but a weak local association set can still converge to a
    // distant finite basin.  Treat that as a tracking failure and restore the
    // original motion-model state; letting it through would create the same
    // discontinuity one level later in the fallback chain.
    if(hadPose && frame->isSet() && frame->mImuCalib.mbIsSet &&
       frame->GetPose().matrix().allFinite() &&
       pose.matrix().allFinite())
    {
        const Sophus::SE3f seedTwb =
            pose.inverse() * frame->mImuCalib.mTcb;
        const Sophus::SE3f fallbackTwb =
            frame->GetPose().inverse() * frame->mImuCalib.mTcb;
        double fallbackTranslationStep = std::numeric_limits<double>::quiet_NaN();
        double fallbackRotationStep = std::numeric_limits<double>::quiet_NaN();
        if(!ValidInertialPoseStep(seedTwb, fallbackTwb,
                                  &fallbackTranslationStep,
                                  &fallbackRotationStep))
        {
            std::cerr << "[Optimizer] rejected discontinuous local visual "
                         "fallback; restoring motion-model pose"
                      << " pose_step_m=" << fallbackTranslationStep
                      << " pose_step_deg=" << fallbackRotationStep *
                             180.0 / 3.14159265358979323846 << std::endl;
            RestoreFrameInertialState(
                frame, hadPose, pose, hadVelocity, velocity, bias,
                predictedBias, prior);
            frame->mpcpi = nullptr;
            // The flags above describe the rejected visual candidate, not
            // the restored prediction. Tracking recounts them independently
            // of this return value, so invalidate its visual evidence too.
            std::fill(frame->mvbOutlier.begin(), frame->mvbOutlier.end(), true);
            if(priorEdgeAdded) *priorEdgeAdded = false;
            if(relativeEdgeAdded) *relativeEdgeAdded = false;
            return 0;
        }
    }

    // PoseOptimization updates Tcw only. Re-express that accepted visual pose
    // as a safe IMU state while retaining the last bounded velocity; this
    // keeps the exporter and the next prediction finite without fabricating a
    // new inertial uncertainty prior.
    if(frame->isSet() && frame->mImuCalib.mbIsSet &&
       frame->GetPose().matrix().allFinite())
    {
        const Sophus::SE3f Twb = frame->GetPose().inverse() *
            frame->mImuCalib.mTcb;
        const Eigen::Vector3f safeVelocity =
            hadVelocity && velocity.allFinite() && velocity.norm() < 100.0f
                ? velocity : Eigen::Vector3f::Zero();
        if(Twb.matrix().allFinite())
            frame->SetImuPoseVelocity(Twb.rotationMatrix(), Twb.translation(),
                                      safeVelocity);
    }
    if(!ValidInertialBias(frame->mImuBias))
        frame->mImuBias = IMU::Bias();
    frame->mPredBias = frame->mImuBias;
    frame->mpcpi = nullptr;
    return inliers;
}

// Pure monocular BA with one fixed camera still has a scale gauge. Preserve
// its incoming local-unit baseline; this is not a metric pose measurement.
struct PreImuMonocularScaleGauge
{
    bool enabled = false;
    int fixed_id = -1;
    g2o::VertexSE3Expmap* baseline_camera = nullptr;
    Eigen::Vector3d fixed_center = Eigen::Vector3d::Zero();
    double baseline_before = 0.0;
    double baseline_raw = std::numeric_limits<double>::quiet_NaN();
    double baseline_normalized = std::numeric_limits<double>::quiet_NaN();
    double scale = std::numeric_limits<double>::quiet_NaN();
    double cost_raw = std::numeric_limits<double>::quiet_NaN();
    double cost_normalized = std::numeric_limits<double>::quiet_NaN();
    std::vector<g2o::VertexSE3Expmap*> cameras;
    std::vector<g2o::VertexSBAPointXYZ*> points;
};

PreImuMonocularScaleGauge CapturePreImuMonocularScaleGauge(
    g2o::SparseOptimizer& optimizer, const bool eligible)
{
    PreImuMonocularScaleGauge gauge;
    if(!eligible || !OptimizerEnvFlag("ROOM_MAPPING_PREIMU_SCALE_GAUGE", true))
        return gauge;
    g2o::VertexSE3Expmap* fixedCamera = nullptr;
    for(const auto& entry : optimizer.vertices())
    {
        if(auto* camera = dynamic_cast<g2o::VertexSE3Expmap*>(entry.second))
        {
            gauge.cameras.push_back(camera);
            if(camera->fixed())
            {
                if(fixedCamera) return PreImuMonocularScaleGauge();
                fixedCamera = camera;
            }
        }
        else if(auto* point = dynamic_cast<g2o::VertexSBAPointXYZ*>(entry.second))
        {
            // A fixed landmark already observes scale and must never move.
            if(point->fixed()) return PreImuMonocularScaleGauge();
            gauge.points.push_back(point);
        }
    }
    if(!fixedCamera || gauge.cameras.size() < 2 || gauge.points.empty())
        return PreImuMonocularScaleGauge();
    gauge.enabled = true;
    gauge.fixed_id = fixedCamera->id();
    gauge.fixed_center = fixedCamera->estimate().inverse().translation();
    for(auto* camera : gauge.cameras)
    {
        if(camera->fixed()) continue;
        const double baseline = (camera->estimate().inverse().translation() -
                                 gauge.fixed_center).norm();
        if(std::isfinite(baseline) &&
           (baseline > gauge.baseline_before ||
            (baseline == gauge.baseline_before && gauge.baseline_camera &&
             camera->id() < gauge.baseline_camera->id())))
        {
            gauge.baseline_before = baseline;
            gauge.baseline_camera = camera;
        }
    }
    return gauge;
}

bool NormalizePreImuMonocularScaleGauge(
    g2o::SparseOptimizer& optimizer, PreImuMonocularScaleGauge* gauge,
    std::string* rejection)
{
    const auto reject = [rejection](const char* reason) {
        if(rejection) *rejection = reason;
        return false;
    };
    if(!gauge->fixed_center.allFinite() || !gauge->baseline_camera ||
       !std::isfinite(gauge->baseline_before) || gauge->baseline_before <= 1e-8)
        return reject("degenerate_input_baseline");
    gauge->baseline_raw =
        (gauge->baseline_camera->estimate().inverse().translation() -
         gauge->fixed_center).norm();
    gauge->scale = gauge->baseline_before / gauge->baseline_raw;
    // A collapsed/overflowing candidate is discarded, not partly committed.
    // These broad numeric guards do not encode a physical scale or GT fit.
    if(!std::isfinite(gauge->baseline_raw) || gauge->baseline_raw <= 1e-8 ||
       !std::isfinite(gauge->scale) || gauge->scale < 1e-3 ||
       gauge->scale > 1e3)
        return reject("degenerate_solved_baseline");
    optimizer.computeActiveErrors();
    gauge->cost_raw = optimizer.activeRobustChi2();
    if(!std::isfinite(gauge->cost_raw)) return reject("nonfinite_pixel_cost");

    const auto normalize = [gauge](const Eigen::Vector3d& position) {
        return Eigen::Vector3d(gauge->fixed_center + gauge->scale *
                              (position - gauge->fixed_center));
    };
    for(auto* camera : gauge->cameras)
    {
        const auto& pose = camera->estimate();
        const Eigen::Vector3d center = normalize(pose.inverse().translation());
        const Eigen::Vector3d translation = -(pose.rotation() * center);
        if(!pose.rotation().coeffs().allFinite() || !center.allFinite() ||
           !translation.allFinite() || !translation.cast<float>().allFinite())
            return reject("nonfinite_normalized_camera");
    }
    for(auto* point : gauge->points)
    {
        const Eigen::Vector3d position = normalize(point->estimate());
        if(!position.allFinite() || !position.cast<float>().allFinite())
            return reject("nonfinite_normalized_point");
    }
    for(auto* camera : gauge->cameras)
    {
        if(camera->fixed()) continue;
        const auto pose = camera->estimate();
        const Eigen::Vector3d center = normalize(pose.inverse().translation());
        camera->setEstimate(g2o::SE3Quat(pose.rotation(),
                                       -(pose.rotation() * center)));
    }
    for(auto* point : gauge->points)
        point->setEstimate(normalize(point->estimate()));
    optimizer.computeActiveErrors();
    gauge->cost_normalized = optimizer.activeRobustChi2();
    gauge->baseline_normalized =
        (gauge->baseline_camera->estimate().inverse().translation() -
         gauge->fixed_center).norm();
    if(!std::isfinite(gauge->cost_normalized) ||
       std::abs(gauge->cost_normalized - gauge->cost_raw) >
           1e-5 * (1.0 + std::abs(gauge->cost_raw)) ||
       std::abs(gauge->baseline_normalized - gauge->baseline_before) >
           1e-8 * (1.0 + gauge->baseline_before))
        return reject("normalization_changed_pixel_objective");
    return true;
}

void TracePreImuMonocularScaleGauge(const PreImuMonocularScaleGauge& gauge,
                                   const KeyFrame* current,
                                   const std::string& rejection)
{
    if(rejection.empty() &&
       !OptimizerEnvFlag("ROOM_MAPPING_PREIMU_SCALE_GAUGE_DEBUG", false) &&
       std::isfinite(gauge.scale) && std::abs(std::log(gauge.scale)) < 0.05)
        return;
    std::cout << "[PreImuScaleGauge] current_kf=" << current->mnId
              << " current_frame=" << current->mnFrameId
              << " fixed_kf=" << gauge.fixed_id
              << " gauge_kf=" << (gauge.baseline_camera
                    ? gauge.baseline_camera->id() : -1)
              << " baseline_before=" << gauge.baseline_before
              << " baseline_after_raw=" << gauge.baseline_raw
              << " baseline_after_normalized=" << gauge.baseline_normalized
              << " normalization_scale=" << gauge.scale
              << " pixel_cost_raw=" << gauge.cost_raw
              << " pixel_cost_normalized=" << gauge.cost_normalized
              << " action=" << (rejection.empty() ? "normalized" : "rejected")
              << " reason=" << (rejection.empty() ? "none" : rejection)
              << std::endl;
}

std::string OptimizerFactorAblationMode()
{
    const char* raw = std::getenv("ROOM_MAPPING_FACTOR_ABLATION");
    if(!raw)
        return "full";

    std::string mode(raw);
    for(char& c : mode)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if(mode == "map_only" || mode == "map_imu" ||
       mode == "map_history" || mode == "full")
        return mode;
    return "full";
}

bool DisableHistoryPriorForAblation(bool hasGlobalMapObservations)
{
    if(OptimizerEnvFlag("ROOM_MAPPING_ABLATION_DISABLE_HISTORY_PRIOR", false))
        return true;
    const std::string mode = OptimizerFactorAblationMode();
    if(mode == "map_imu")
        return true;
    // A marginalized prior is linearized in the previous SLAM coordinate
    // state.  Once fixed-map observations are available, that prior can be
    // stale or expressed by a different local deformation and pull a good
    // map pose away from its reprojection minimum.  Keep the explicit
    // map_history arm for controlled experiments, while making the safe
    // default use the map plus the current IMU factors only.
    return hasGlobalMapObservations && mode != "map_history";
}

} // namespace

namespace
{
std::mutex gMergeInertialBAStatsMutex;
Optimizer::MergeInertialBAStats gLastMergeInertialBAStats;
}

Optimizer::MergeInertialBAStats Optimizer::GetLastMergeInertialBAStats()
{
    std::lock_guard<std::mutex> lock(gMergeInertialBAStatsMutex);
    return gLastMergeInertialBAStats;
}

void Optimizer::ResetLastMergeInertialBAStats()
{
    std::lock_guard<std::mutex> lock(gMergeInertialBAStatsMutex);
    gLastMergeInertialBAStats = Optimizer::MergeInertialBAStats();
}

static bool HasGlobalMapObservations(const GlobalPosePrior* prior)
{
    return prior && prior->IsFinite() && !prior->observations.empty();
}

static int CountUsableGlobalMapObservations(
    const Frame* frame, const GlobalPosePrior* prior)
{
    if(!frame || !HasGlobalMapObservations(prior)) return 0;
    int count = 0;
    for(const GlobalMapObservation& observation : prior->observations)
    {
        if(!observation.IsFinite()) continue;
        if(observation.camera_index == 0 && frame->mpCamera)
            ++count;
        else if(observation.camera_index == 1 && frame->mpCamera2)
            ++count;
    }
    return count;
}

// A frame may have many more local SLAM tracks than persistent-map matches.
// Compare the actual information in both visual sources, not only their edge
// counts, and limit the correction so a small map set cannot dominate.
static double GlobalMapInformationScale(double localInformation,
                                        double globalMapInformation)
{
    if(!std::isfinite(localInformation) ||
       !std::isfinite(globalMapInformation) ||
       localInformation <= 0.0 || globalMapInformation <= 0.0)
        return 1.0;
    constexpr double maximumScale = 5.0;
    const double balance = std::max(1.0, std::min(maximumScale,
                                                   localInformation /
                                                       globalMapInformation));
    // A visual prior with a large reprojection residual is useful for
    // relocalization, but it must not overpower a good local SLAM track.
    // Weight it continuously instead of treating all accepted PnP frames as
    // equally accurate.
    return balance;
}

static double GlobalMapResidualWeight(const GlobalPosePrior* prior)
{
    if(!prior || prior->observations.empty()) return 1.0;
    const double limit = 2.0;
    const double residual = prior->map_reprojection_rmse_px;
    if(!std::isfinite(residual) || residual <= 0.0)
        return 1.0;
    const double weight = std::min(1.0, (limit * limit) /
        std::max(limit * limit, residual * residual));
    return std::max(0.10, weight);
}

template<typename EdgeType>
static double SumVisualInformation(
    const std::vector<EdgeType*>& edges)
{
    double information = 0.0;
    for(const EdgeType* edge : edges)
        if(edge)
            information += edge->information().trace();
    return information;
}

template<typename EdgeType>
static void ScaleVisualInformation(
    std::vector<EdgeType*>& edges, double scale)
{
    if(!std::isfinite(scale) || scale <= 1.0)
        return;
    const double robustScale = std::sqrt(scale);
    for(EdgeType* edge : edges)
    {
        edge->setInformation(edge->information() * scale);
        // Scaling information alone also tightens Huber's pixel threshold.
        // Scaling delta by sqrt(scale) keeps the robust loss shape unchanged
        // and multiplies only this source's total objective contribution.
        if(g2o::RobustKernel* kernel = edge->robustKernel())
            kernel->setDelta(kernel->delta() * robustScale);
    }
}

// A fixed-map reprojection is an absolute camera measurement.  Inertial
// factors are still useful for updating velocity and bias, but they can be
// badly inconsistent with a map pose immediately after a coordinate handoff
// or during monocular-VI scale transients.  Keep this diagnostic switch off
// by default so existing ablations are unchanged; it lets short experiments
// test whether the current pose itself, rather than the auxiliary inertial
// state, is what gets pulled away from PnP.
static bool LockPoseToGlobalMap(const GlobalPosePrior* prior)
{
    return HasGlobalMapObservations(prior) &&
           OptimizerEnvFlag("ROOM_MAPPING_LOCK_GLOBAL_MAP_POSE", false);
}

// The localizer extracts ORB independently, so its query IDs are NOT Frame
// indices. Only an identical camera/pyramid pixel is the same measurement.
static bool GlobalPixelAlreadyObserved(const GlobalPosePrior* prior,
                                       int cameraIndex, int octave,
                                       const Eigen::Vector2d& pixel)
{
    if(!prior || prior->observations.empty() || !pixel.allFinite()) return false;
    for(const GlobalMapObservation& observation : prior->observations)
    {
        if(observation.camera_index != cameraIndex ||
           observation.octave < 0 || observation.octave != octave) continue;
        if((observation.pixel.cast<double>() - pixel).squaredNorm() <= 1e-4)
            return true;
    }
    return false;
}

// Recover the camera, keypoint, octave and pixel for one ORB-SLAM frame index.
static bool GetFrameObservation(const Frame* frame, int index,
                                int* cameraIndex, cv::KeyPoint* keypoint)
{
    if(!frame || !cameraIndex || !keypoint || index < 0 || index >= frame->N)
        return false;
    if(frame->mpCamera2 && frame->Nleft >= 0 && index >= frame->Nleft)
    {
        const int rightIndex = index - frame->Nleft;
        if(rightIndex < 0 || rightIndex >= static_cast<int>(frame->mvKeysRight.size()))
            return false;
        *cameraIndex = 1;
        *keypoint = frame->mvKeysRight[rightIndex];
        return true;
    }
    *cameraIndex = 0;
    if(frame->mpCamera2 && frame->Nleft >= 0)
    {
        if(index >= static_cast<int>(frame->mvKeys.size())) return false;
        *keypoint = frame->mvKeys[index];
    }
    else
    {
        if(index >= static_cast<int>(frame->mvKeysUn.size())) return false;
        *keypoint = frame->mvKeysUn[index];
    }
    return true;
}

// A local SLAM MapPoint can be used together with a persistent-map
// observation when both measurements refer to different image features.  The
// only local edge that must be removed is the exact duplicate of a persistent
// observation; keeping every other local edge is what makes the map and SLAM
// constraints cooperate in one pose optimization.
static bool IsDuplicateGlobalObservation(const Frame* frame,
                                         const GlobalPosePrior* prior,
                                         int index)
{
    int cameraIndex = 0;
    cv::KeyPoint keypoint;
    if(!GetFrameObservation(frame, index, &cameraIndex, &keypoint))
        return false;
    const Eigen::Vector2d pixel(keypoint.pt.x, keypoint.pt.y);
    // The local Frame feature index and the visual-localizer query feature
    // index come from different extractors and are not interchangeable. Use
    // the image measurement itself to identify a duplicate edge.
    return GlobalPixelAlreadyObserved(prior, cameraIndex, keypoint.octave,
                                      pixel);
}

static void RegisterSkippedLocalObservation(
    Frame* frame, const GlobalPosePrior* prior, int index,
    int& initialCorrespondences, std::vector<int>& duplicateIndices,
    std::vector<int>& skippedLocalIndices)
{
    int cameraIndex = 0;
    cv::KeyPoint keypoint;
    if(!GetFrameObservation(frame, index, &cameraIndex, &keypoint))
        return;
    if(index < static_cast<int>(frame->mvbOutlier.size()))
        frame->mvbOutlier[index] = false;
    const Eigen::Vector2d pixel(keypoint.pt.x, keypoint.pt.y);
    // The active Frame feature index and the visual-localizer query index
    // belong to different extractors.  Duplicate measurements are therefore
    // identified by the actual camera/pyramid/pixel observation only.
    if(GlobalPixelAlreadyObserved(prior, cameraIndex, keypoint.octave,
                                  pixel))
        duplicateIndices.push_back(index);
    else
    {
        ++initialCorrespondences;
        skippedLocalIndices.push_back(index);
    }
}

static void SeedFrameFromGlobalMapPrior(Frame* frame,
                                        const GlobalPosePrior* prior)
{
    if(!frame || !HasGlobalMapObservations(prior) || prior->observations_only) return;
    // GetImuPose derives Twb from Tcw and Tcb. Do not read an uninitialized
    // velocity. A seed is only a proposal; the tracker marks the frame as
    // map-valid after the complete tracking decision accepts it.
    frame->SetPose(prior->Tcw);
}

// A visual map match replaces the camera pose in the persistent-map world.
// Keep the inertial state at the same pose before the next VI prediction.
// An absolute pose correction is not physical motion: retain an existing VI
// velocity, and only estimate a missing velocity from two consecutive direct
// observations in exactly the same map coordinate generation.
static void SynchronizeFrameImuStateWithMapPose(
    Frame* frame, const GlobalPosePrior* prior)
{
    if(!frame || !frame->HasPose() || !frame->mImuCalib.mbIsSet)
        return;

    // A standalone motion-only frame has no temporal IMU chain.  Updating its
    // camera pose must not invent or clear the velocity supplied by the
    // caller; real tracker frames always carry a previous frame or keyframe
    // anchor and are handled below.
    if(!frame->mpPrevFrame && !frame->mpLastKeyFrame)
        return;

    Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
    bool velocityValid = frame->HasVelocity() &&
                         frame->GetVelocity().allFinite();
    if(velocityValid)
        velocity = frame->GetVelocity();

    Frame* previous = frame->mpPrevFrame;
    const bool boundDirectPair = !velocityValid && prior &&
        prior->HasMapBinding() && prior->HasRevisionBinding() &&
        previous && previous->global_map_pose_valid && previous->HasPose() &&
        previous->global_map_id == prior->map_id &&
        previous->global_map_revision == prior->coordinate_revision;
    if(boundDirectPair)
    {
        const double dt = frame->mTimeStamp - previous->mTimeStamp;
        if(std::isfinite(dt) && dt > 1e-4 && dt < 2.0)
        {
            const Eigen::Vector3f candidate =
                (frame->GetImuPosition() - previous->GetImuPosition()) /
                static_cast<float>(dt);
            if(candidate.allFinite())
            {
                velocity = candidate;
                velocityValid = true;
            }
        }
    }

    const Sophus::SE3f Twb = frame->GetImuPose();
    if(!Twb.matrix().allFinite())
        return;
    frame->SetImuPoseVelocity(Twb.rotationMatrix(), Twb.translation(),
                             velocity);
    frame->mPredBias = frame->mImuBias;
}

// A fixed-map reprojection is the actual visual measurement.  A backend
// optimization that moves farther from that measurement than its PnP seed is
// unsafe to publish, because its auxiliary factors may be stale at a map
// handoff.  Keep this guard deliberately small and deterministic; it is only
// a rollback to the already verified seed, not another tracking gate.
static double GlobalMapReprojectionRmseForPose(
    Frame* frame, const GlobalPosePrior* prior, const Sophus::SE3f& cameraPose)
{
    if(!frame || !prior || !cameraPose.matrix().allFinite())
        return std::numeric_limits<double>::quiet_NaN();
    double sum = 0.0;
    int count = 0;
    for(const auto& observation : prior->observations)
    {
        GeometricCamera* camera = observation.camera_index == 0
            ? frame->mpCamera : frame->mpCamera2;
        if(!camera) continue;
        Sophus::SE3f pose = cameraPose;
        if(observation.camera_index == 1)
            pose = frame->GetRelativePoseTrl() * pose;
        const Eigen::Vector3d point = (pose * observation.world_point).cast<double>();
        if(!point.allFinite() || point.z() <= 0.0)
            return std::numeric_limits<double>::infinity();
        sum += (camera->project(point) - observation.pixel.cast<double>()).squaredNorm();
        ++count;
    }
    return count ? std::sqrt(sum / count) : std::numeric_limits<double>::quiet_NaN();
}

static double GlobalMapReprojectionRmse(Frame* frame, const GlobalPosePrior* prior)
{
    if(!frame || !frame->isSet())
        return std::numeric_limits<double>::quiet_NaN();
    return GlobalMapReprojectionRmseForPose(frame, prior, frame->GetPose());
}

static bool GlobalMapReprojectionWorsened(double before, double after)
{
    if(!std::isfinite(before)) return false;
    if(!std::isfinite(after)) return true;
    const double allowed = std::max(before + 0.5, before * 1.25);
    return after > allowed;
}

// The frame-level inertial guard must reject numerical divergence, but a
// small increase in pixel RMSE is not by itself a failed VI update: local
// landmarks and the inertial factor can legitimately trade residuals.  Use a
// much wider bound here and reserve this check for a genuinely catastrophic
// candidate (or a non-finite reprojection).
static bool GlobalMapReprojectionCatastrophicallyWorsened(
    double before, double after)
{
    if(!std::isfinite(before)) return false;
    if(!std::isfinite(after)) return true;
    return after > std::max(50.0, before * 10.0);
}

static bool GlobalMapSeedResidualUsable(double residual)
{
    // An accepted map prior should initialize the VI solve inside the same
    // reprojection basin.  If the current local prediction is already far
    // outside that basin, continuing with it lets robust kernels down-weight
    // every map pixel and can publish a large but finite pose jump.
    return std::isfinite(residual) && residual <= 50.0;
}

static bool RestoreGlobalMapSeedIfWorsened(
    Frame* frame, const GlobalPosePrior* prior, bool preserveImuState = false)
{
    if(!frame || !HasGlobalMapObservations(prior) || prior->observations_only) return false;
    const double before = frame->global_map_optimization.reprojection_before_px;
    const double after = GlobalMapReprojectionRmse(frame, prior);
    if(!GlobalMapReprojectionWorsened(before, after)) return false;

    if(preserveImuState && frame->HasVelocity())
    {
        const Sophus::SE3f Twb =
            prior->Tcw.inverse() * frame->mImuCalib.mTcb;
        frame->SetImuPoseVelocity(Twb.rotationMatrix(), Twb.translation(),
                                  frame->GetVelocity());
    }
    else
        frame->SetPose(prior->Tcw);
    return true;
}

static void BeginGlobalMapOptimization(Frame* frame, const GlobalPosePrior* prior,
                                       int path, bool relativeConstraintAdded)
{
    const bool hasGlobalMapObservations = HasGlobalMapObservations(prior);
    if(!hasGlobalMapObservations && !relativeConstraintAdded) return;
    frame->global_map_optimization = GlobalMapOptimizationStats();
    frame->global_map_optimization.path = path;
    if(hasGlobalMapObservations)
        frame->global_map_optimization.reprojection_before_px =
            GlobalMapReprojectionRmse(frame, prior);
}

static void FinishGlobalMapOptimization(Frame* frame, const GlobalPosePrior* prior,
                                        int observations,
                                        const std::vector<int>& duplicateIndices,
                                        const std::vector<int>& skippedLocalIndices = {})
{
    if(!HasGlobalMapObservations(prior)) return;
    auto& stats = frame->global_map_optimization;
    stats.observations = observations;
    stats.duplicate_slam_observations = duplicateIndices.size();
    stats.reprojection_after_px = GlobalMapReprojectionRmse(frame, prior);
    const Sophus::SE3f seed = prior->Tcw.inverse();
    const Sophus::SE3f optimized = frame->GetPose().inverse();
    stats.translation_delta_m = (seed.translation() - optimized.translation()).norm();
    stats.rotation_delta_rad = (seed.so3().inverse() * optimized.so3()).log().norm();

    // Excluded local edges still need geometric validation. Otherwise their
    // untouched outlier flags falsely count stale MapPoints as tracked support.
    // Duplicate observations are tracked separately for diagnostics, while
    // every skipped local observation is checked against the final map pose.
    std::vector<int> localIndicesToValidate = duplicateIndices;
    localIndicesToValidate.insert(localIndicesToValidate.end(),
                                  skippedLocalIndices.begin(),
                                  skippedLocalIndices.end());
    for(int index : localIndicesToValidate)
    {
        const bool right = frame->mpCamera2 && index >= frame->Nleft;
        const cv::KeyPoint& keypoint = right
            ? frame->mvKeysRight[index - frame->Nleft]
            : (frame->mpCamera2 ? frame->mvKeys[index] : frame->mvKeysUn[index]);
        GeometricCamera* camera = right ? frame->mpCamera2 : frame->mpCamera;
        const Sophus::SE3f pose = right
            ? frame->GetRelativePoseTrl() * frame->GetPose() : frame->GetPose();
        const Eigen::Vector3d point =
            (pose * frame->mvpMapPoints[index]->GetWorldPos()).cast<double>();
        bool inlier = point.allFinite() && point.z() > 0.0;
        if(inlier)
        {
            const Eigen::Vector2d pixel(keypoint.pt.x, keypoint.pt.y);
            const double chi2 = (camera->project(point) - pixel).squaredNorm() *
                frame->mvInvLevelSigma2[keypoint.octave] /
                std::max(1e-3f, camera->uncertainty2(pixel));
            inlier = std::isfinite(chi2) && chi2 <= 5.991;
        }
        frame->mvbOutlier[index] = !inlier;
    }
}

static void SummarizeTrackingFactorEdges(
    const std::vector<g2o::OptimizableGraph::Edge*>& edges,
    const std::vector<g2o::OptimizableGraph::Vertex*>& gradientVertices,
    g2o::JacobianWorkspace& workspace,
    bool pixelResidual,
    TrackingFactorSnapshot* snapshot)
{
    if(!snapshot) return;

    *snapshot = TrackingFactorSnapshot();
    snapshot->edges = 0;
    int auxiliaryDimension = 0;
    for(size_t i = 1; i < gradientVertices.size(); ++i)
        auxiliaryDimension += gradientVertices[i]->dimension();
    Eigen::VectorXd auxiliaryGradient =
        Eigen::VectorXd::Zero(auxiliaryDimension);
    Eigen::Matrix<double, 6, 1> poseGradient =
        Eigen::Matrix<double, 6, 1>::Zero();
    double chi2Sum = 0.0;
    double robustCostSum = 0.0;
    double pixelSquaredError = 0.0;
    int pixelDimensions = 0;
    int gradientEdges = 0;

    for(g2o::OptimizableGraph::Edge* edge : edges)
    {
        if(!edge) continue;
        ++snapshot->edges;
        edge->computeError();
        // Residual/cost statistics should describe the graph that can affect
        // the solution. Before the first solve all created edges are active;
        // afterward, rejected outliers remain counted in `edges` but do not
        // inflate the reported objective or pixel error.
        if(edge->level() != 0)
            continue;
        ++snapshot->active_edges;
        const int dimension = edge->dimension();
        const double chi2 = edge->chi2();
        if(std::isfinite(chi2))
        {
            chi2Sum += chi2;
            Eigen::Vector3d rho(chi2, 1.0, 0.0);
            if(edge->robustKernel())
                edge->robustKernel()->robustify(chi2, rho);
            robustCostSum += rho[0];
        }
        snapshot->degrees_of_freedom += dimension;

        if(pixelResidual && dimension >= 2)
        {
            const double* error = edge->errorData();
            pixelSquaredError += error[0] * error[0] + error[1] * error[1];
            pixelDimensions += 2;
        }

        edge->linearizeOplus(workspace);
        Eigen::VectorXd weightedError(dimension);
        const Eigen::Map<const Eigen::MatrixXd> information(
            edge->informationData(), dimension, dimension);
        const Eigen::Map<const Eigen::VectorXd> error(
            edge->errorData(), dimension);
        weightedError.noalias() = information * error;
        if(edge->robustKernel())
        {
            Eigen::Vector3d rho;
            edge->robustKernel()->robustify(chi2, rho);
            weightedError *= rho[1];
        }

        int auxiliaryOffset = 0;
        bool contributes = false;
        for(size_t vertexIndex = 0;
            vertexIndex < edge->vertices().size(); ++vertexIndex)
        {
            g2o::OptimizableGraph::Vertex* edgeVertex =
                static_cast<g2o::OptimizableGraph::Vertex*>(
                    edge->vertex(vertexIndex));
            for(size_t stateIndex = 0;
                stateIndex < gradientVertices.size(); ++stateIndex)
            {
                g2o::OptimizableGraph::Vertex* state =
                    gradientVertices[stateIndex];
                if(edgeVertex == state && !state->fixed())
                {
                    const int stateDimension = state->dimension();
                    const Eigen::Map<const Eigen::MatrixXd> jacobian(
                        workspace.workspaceForVertex(
                            static_cast<int>(vertexIndex)),
                        dimension, stateDimension);
                    const Eigen::VectorXd blockGradient =
                        jacobian.transpose() * weightedError;
                    if(stateIndex == 0 && stateDimension == 6)
                        poseGradient += blockGradient;
                    else if(stateIndex > 0)
                        auxiliaryGradient.segment(auxiliaryOffset,
                                                  stateDimension) +=
                            blockGradient;
                    contributes = true;
                }
                if(stateIndex > 0)
                    auxiliaryOffset += state->dimension();
            }
            auxiliaryOffset = 0;
        }
        if(contributes)
            ++gradientEdges;
    }

    const int dof = snapshot->degrees_of_freedom;
    if(dof > 0)
    {
        snapshot->chi2_per_dof = chi2Sum / dof;
        snapshot->robust_cost_per_dof = robustCostSum / dof;
    }
    if(pixelDimensions > 0)
        snapshot->pixel_rmse = std::sqrt(pixelSquaredError / pixelDimensions);
    if(gradientEdges > 0)
    {
        snapshot->pose_gradient_norm = poseGradient.norm();
        snapshot->auxiliary_gradient_norm = auxiliaryGradient.norm();
        for(int i = 0; i < 6; ++i)
            snapshot->pose_gradient[static_cast<size_t>(i)] = poseGradient[i];
    }
}

// Attribute the residual of factors that actually remain in the final solve
// without re-linearizing Jacobians. The initial snapshot has all newly added
// edges active; the final snapshot excludes edges rejected as outliers.
static void SummarizeVisualSourceEdges(
    const std::vector<g2o::OptimizableGraph::Edge*>& edges,
    TrackingFactorSnapshot* snapshot)
{
    if(!snapshot) return;
    *snapshot = TrackingFactorSnapshot();
    double chi2Sum = 0.0;
    double pixelSquaredError = 0.0;
    int pixelDimensions = 0;
    for(g2o::OptimizableGraph::Edge* edge : edges)
    {
        if(!edge) continue;
        ++snapshot->edges;
        edge->computeError();
        const int dimension = edge->dimension();
        snapshot->degrees_of_freedom += dimension;
        if(edge->level() == 0)
            ++snapshot->active_edges;
        const double chi2 = edge->chi2();
        if(std::isfinite(chi2))
            chi2Sum += chi2;
        if(edge->level() == 0 && dimension >= 2)
        {
            const double* error = edge->errorData();
            pixelSquaredError += error[0] * error[0] +
                                 error[1] * error[1];
            pixelDimensions += 2;
        }
    }
    if(snapshot->degrees_of_freedom > 0)
        snapshot->chi2_per_dof = chi2Sum / snapshot->degrees_of_freedom;
    if(pixelDimensions > 0)
        snapshot->pixel_rmse = std::sqrt(pixelSquaredError / pixelDimensions);
}

static double GradientCosine(const TrackingFactorSnapshot& left,
                             const TrackingFactorSnapshot& right)
{
    const Eigen::Map<const Eigen::Matrix<double, 6, 1>> leftGradient(
        left.pose_gradient.data());
    const Eigen::Map<const Eigen::Matrix<double, 6, 1>> rightGradient(
        right.pose_gradient.data());
    const double denominator = leftGradient.norm() * rightGradient.norm();
    return denominator > 1e-12
        ? leftGradient.dot(rightGradient) / denominator
        : std::numeric_limits<double>::quiet_NaN();
}

template<typename EdgeType>
static void AppendDiagnosticEdges(
    const std::vector<EdgeType*>& source,
    std::vector<g2o::OptimizableGraph::Edge*>& destination)
{
    destination.reserve(destination.size() + source.size());
    for(EdgeType* edge : source)
        destination.push_back(edge);
}

template<typename EdgeType>
static void AppendDiagnosticMapPointEdges(
    const std::vector<EdgeType*>& edges,
    const std::vector<size_t>& featureIndices,
    const Frame* frame,
    std::vector<g2o::OptimizableGraph::Edge*>& ordinarySlamEdges,
    std::vector<g2o::OptimizableGraph::Edge*>& persistentMapPointEdges)
{
    const size_t count = std::min(edges.size(), featureIndices.size());
    ordinarySlamEdges.reserve(ordinarySlamEdges.size() + count);
    persistentMapPointEdges.reserve(persistentMapPointEdges.size() + count);
    for(size_t i = 0; i < count; ++i)
    {
        EdgeType* edge = edges[i];
        const size_t featureIndex = featureIndices[i];
        if(!edge || !frame || featureIndex >= frame->mvpMapPoints.size())
            continue;
        MapPoint* point = frame->mvpMapPoints[featureIndex];
        if(point && point->IsPersistentMapPoint())
            persistentMapPointEdges.push_back(edge);
        else
            ordinarySlamEdges.push_back(edge);
    }
}

static void CaptureTrackingFactorDiagnostics(
    const std::vector<g2o::OptimizableGraph::Edge*>& mapEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& localEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& ordinarySlamPointEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& persistentMapPointEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& externalPosePriorEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& inertialEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& biasRandomWalkEdges,
    const std::vector<g2o::OptimizableGraph::Edge*>& marginalizedPriorEdges,
    const std::vector<g2o::OptimizableGraph::Vertex*>& currentStates,
    const std::vector<g2o::OptimizableGraph::Vertex*>& previousStates,
    g2o::JacobianWorkspace& workspace,
    bool before,
    GlobalMapOptimizationStats* stats)
{
    if(!stats || currentStates.empty()) return;
    const auto capture = [&](const std::vector<g2o::OptimizableGraph::Edge*>& edges,
                             const std::vector<g2o::OptimizableGraph::Vertex*>& states,
                             bool pixels,
                             TrackingFactorDiagnostics& diagnostics) {
        TrackingFactorSnapshot& snapshot = before
            ? diagnostics.before : diagnostics.after;
        SummarizeTrackingFactorEdges(edges, states, workspace, pixels,
                                     &snapshot);
    };
    capture(mapEdges, currentStates, true, stats->map_visual_factors);
    capture(localEdges, currentStates, true, stats->local_visual_factors);
    TrackingFactorSnapshot& ordinarySlamSnapshot = before
        ? stats->ordinary_slam_point_visual_factors.before
        : stats->ordinary_slam_point_visual_factors.after;
    SummarizeVisualSourceEdges(ordinarySlamPointEdges,
                               &ordinarySlamSnapshot);
    TrackingFactorSnapshot& persistentPointSnapshot = before
        ? stats->persistent_map_point_visual_factors.before
        : stats->persistent_map_point_visual_factors.after;
    SummarizeVisualSourceEdges(persistentMapPointEdges,
                               &persistentPointSnapshot);
    capture(externalPosePriorEdges, currentStates, false,
            stats->external_pose_prior_factors);
    capture(inertialEdges, currentStates, false, stats->inertial_factors);
    capture(biasRandomWalkEdges, currentStates, false,
            stats->bias_random_walk_factors);
    if(!previousStates.empty())
        capture(marginalizedPriorEdges, previousStates, false,
                stats->marginalized_prior_factors);

    const TrackingFactorSnapshot& map = before
        ? stats->map_visual_factors.before
        : stats->map_visual_factors.after;
    const TrackingFactorSnapshot& local = before
        ? stats->local_visual_factors.before
        : stats->local_visual_factors.after;
    const TrackingFactorSnapshot& inertial = before
        ? stats->inertial_factors.before
        : stats->inertial_factors.after;
    if(before)
    {
        stats->map_local_gradient_cosine_before =
            GradientCosine(map, local);
        stats->map_inertial_gradient_cosine_before =
            GradientCosine(map, inertial);
    }
    else
    {
        stats->map_local_gradient_cosine_after =
            GradientCosine(map, local);
        stats->map_inertial_gradient_cosine_after =
            GradientCosine(map, inertial);
    }
}

static bool GetGlobalPosePriorInformation(
    const GlobalPosePrior* pPrior,
    Eigen::Matrix<double,6,6>* information)
{
    if(!pPrior || !information || !pPrior->IsFinite() || pPrior->observations_only)
        return false;

    // g2o assumes a symmetric positive definite information matrix.  The
    // matcher supplies a full tangent-space matrix. Validate every caller
    // here so visual and inertial optimizers use identical rules.
    *information =
        0.5 * (pPrior->information + pPrior->information.transpose());
    if(!information->allFinite())
        return false;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eig(*information);
    return eig.info() == Eigen::Success &&
           eig.eigenvalues().minCoeff() > 1e-9;
}

// Essential-graph vertices use Sim(3) or gravity-aligned 4-DoF updates,
// whereas the stored absolute measurement is a camera Tcw in SE(3).
// Numerical Jacobians follow the vertices' own update rules.
class EdgeEssentialGlobalPoseSim3 final :
    public g2o::BaseUnaryEdge<7, g2o::Sim3, g2o::VertexSim3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    void computeError() override
    {
        const auto* vertex =
            static_cast<const g2o::VertexSim3Expmap*>(_vertices[0]);
        _error = (_measurement.inverse() * vertex->estimate()).log();
    }
};

class EdgeEssentialGlobalPose4DoF final :
    public g2o::BaseUnaryEdge<6, g2o::SE3Quat, VertexPose4DoF>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    void computeError() override
    {
        const auto* vertex =
            static_cast<const VertexPose4DoF*>(_vertices[0]);
        const ImuCamPose& pose = vertex->estimate();
        const g2o::SE3Quat current(pose.Rcw[0], pose.tcw[0]);
        _error = (_measurement.inverse() * current).log();
    }
};

class EdgeEssentialMapPixelSim3 final :
    public g2o::BaseUnaryEdge<2, Eigen::Vector2d, g2o::VertexSim3Expmap>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point;
    GeometricCamera* camera = nullptr;
    Sophus::SE3d camera_from_primary;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    Eigen::Vector3d CameraPoint() const {
        return camera_from_primary * static_cast<const g2o::VertexSim3Expmap*>(_vertices[0])->estimate().map(point);
    }
    void computeError() override { _error = _measurement - camera->project(CameraPoint()); }
    void linearizeOplus() override {
        auto* vertex = static_cast<g2o::VertexSim3Expmap*>(_vertices[0]);
        if(vertex->fixed()) { _jacobianOplusXi.setZero(); return; }
        for(int axis = 0; axis < 7; ++axis) {
            Eigen::Matrix<double,7,1> delta = Eigen::Matrix<double,7,1>::Zero();
            delta[axis] = 1e-6;
            vertex->push(); vertex->oplus(delta.data()); computeError();
            const Eigen::Vector2d positive = _error; vertex->pop();
            delta[axis] = -1e-6;
            vertex->push(); vertex->oplus(delta.data()); computeError();
            _jacobianOplusXi.col(axis) = (positive - _error) / 2e-6; vertex->pop();
        }
        computeError();
    }
};

class EdgeEssentialMapPixel4DoF final :
    public g2o::BaseUnaryEdge<2, Eigen::Vector2d, VertexPose4DoF>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d point;
    int camera_index = 0;
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
    bool isDepthPositive() const {
        const auto& pose = static_cast<const VertexPose4DoF*>(_vertices[0])->estimate();
        const Eigen::Vector3d value = pose.Rcw[camera_index] * point + pose.tcw[camera_index];
        return value.allFinite() && value.z() > 1e-6;
    }
    void computeError() override {
        _error = _measurement - static_cast<const VertexPose4DoF*>(_vertices[0])->estimate().Project(point, camera_index);
    }
    void linearizeOplus() override {
        auto* vertex = static_cast<VertexPose4DoF*>(_vertices[0]);
        if(vertex->fixed()) { _jacobianOplusXi.setZero(); return; }
        for(int axis = 0; axis < 4; ++axis) {
            Eigen::Matrix<double,4,1> delta = Eigen::Matrix<double,4,1>::Zero();
            delta[axis] = 1e-6;
            vertex->push(); vertex->oplus(delta.data()); computeError();
            const Eigen::Vector2d positive = _error; vertex->pop();
            delta[axis] = -1e-6;
            vertex->push(); vertex->oplus(delta.data()); computeError();
            _jacobianOplusXi.col(axis) = (positive - _error) / 2e-6; vertex->pop();
        }
        computeError();
    }
};

using KeyFrameGlobalPriorMap = std::map<KeyFrame*, GlobalPosePrior>;

static bool AddEssentialGlobalPosePrior(
    g2o::SparseOptimizer& optimizer, g2o::VertexSim3Expmap* vertex,
    const GlobalPosePrior* prior, KeyFrame* keyframe,
    NativeMapReprojectionGraph* jointMap = nullptr)
{
    if(prior && prior->HasRawMapObservations())
        return jointMap && jointMap->Add(vertex, keyframe, prior) > 0;
    if(!vertex || vertex->fixed()) return false;
    if(prior && prior->IsFinite() && keyframe && !prior->observations.empty()) {
        int added = 0;
        for(const auto& observation : prior->observations) {
            GeometricCamera* camera = observation.camera_index == 0 ? keyframe->mpCamera : keyframe->mpCamera2;
            if(!camera || !observation.IsFinite()) continue;
            auto* pixel = new EdgeEssentialMapPixelSim3;
            pixel->point = observation.world_point.cast<double>();
            pixel->camera = camera;
            if(observation.camera_index == 1) pixel->camera_from_primary = keyframe->GetRelativePoseTrl().cast<double>();
            pixel->setVertex(0, vertex);
            pixel->setMeasurement(observation.pixel.cast<double>());
            if(!pixel->CameraPoint().allFinite() || pixel->CameraPoint().z() <= 1e-6) { delete pixel; continue; }
            pixel->setInformation(MapReprojectionInformation(observation, camera, pixel->CameraPoint()));
            auto* kernel = new g2o::RobustKernelHuber;
            kernel->setDelta(std::sqrt(5.991)); pixel->setRobustKernel(kernel);
            optimizer.addEdge(pixel); ++added;
        }
        return added > 0;
    }
    Eigen::Matrix<double,6,6> information;
    if(!GetGlobalPosePriorInformation(prior, &information)) return false;
    auto* edge = new EdgeEssentialGlobalPoseSim3();
    edge->setVertex(0, vertex);
    edge->setMeasurement(g2o::Sim3(
        prior->Tcw.unit_quaternion().cast<double>(),
        prior->Tcw.translation().cast<double>(), 1.0));
    Eigen::Matrix<double,7,7> sim3Information =
        Eigen::Matrix<double,7,7>::Zero();
    sim3Information.topLeftCorner<6,6>() = information;
    // The metric reference also fixes the Sim(3) scale gauge.  Keep that
    // term weak; the camera-pose information only describes six dimensions.
    sim3Information(6,6) = 1.0;
    edge->setInformation(sim3Information);
    auto* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(std::sqrt(14.067));
    edge->setRobustKernel(kernel);
    return optimizer.addEdge(edge);
}

static bool AddEssentialGlobalPosePrior(
    g2o::SparseOptimizer& optimizer, VertexPose4DoF* vertex,
    const GlobalPosePrior* prior, KeyFrame* keyframe,
    NativeMapReprojectionGraph* jointMap = nullptr)
{
    if(prior && prior->HasRawMapObservations())
        return jointMap && jointMap->Add(vertex, keyframe, prior) > 0;
    if(!vertex || vertex->fixed()) return false;
    if(prior && prior->IsFinite() && keyframe && !prior->observations.empty()) {
        int added = 0;
        for(const auto& observation : prior->observations) {
            GeometricCamera* camera = observation.camera_index == 0 ? keyframe->mpCamera : keyframe->mpCamera2;
            if(!camera || !observation.IsFinite()) continue;
            const auto& pose = vertex->estimate();
            const Eigen::Vector3d point = pose.Rcw[observation.camera_index] *
                observation.world_point.cast<double>() + pose.tcw[observation.camera_index];
            if(!point.allFinite() || point.z() <= 1e-6) continue;
            auto* pixel = new EdgeEssentialMapPixel4DoF;
            pixel->point = observation.world_point.cast<double>();
            pixel->camera_index = observation.camera_index;
            pixel->setVertex(0, vertex);
            pixel->setMeasurement(observation.pixel.cast<double>());
            pixel->setInformation(MapReprojectionInformation(observation, camera, point));
            auto* kernel = new g2o::RobustKernelHuber;
            kernel->setDelta(std::sqrt(5.991)); pixel->setRobustKernel(kernel);
            optimizer.addEdge(pixel); ++added;
        }
        return added > 0;
    }
    Eigen::Matrix<double,6,6> information;
    if(!GetGlobalPosePriorInformation(prior, &information)) return false;
    auto* edge = new EdgeEssentialGlobalPose4DoF();
    edge->setVertex(0, vertex);
    edge->setMeasurement(g2o::SE3Quat(
        prior->Tcw.unit_quaternion().cast<double>(),
        prior->Tcw.translation().cast<double>()));
    edge->setInformation(information);
    auto* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(std::sqrt(12.592));
    edge->setRobustKernel(kernel);
    return optimizer.addEdge(edge);
}

static bool GetKeyFrameGlobalPosePrior(
    KeyFrame* pKF, Map* pMap, uint64_t coordinateRevision,
    GlobalPosePrior* prior)
{
    if(!pKF || !pMap || !prior || pKF->GetMap() != pMap ||
       !pKF->GetGlobalPosePrior(prior) || !prior->IsFinite())
        return false;
    if(prior->HasMapBinding() && prior->map_id != pMap->GetId())
        return false;
    if(prior->HasRevisionBinding() &&
       prior->coordinate_revision != coordinateRevision)
        return false;
    return true;
}

static uint64_t SnapshotKeyFrameGlobalPriors(
    const std::vector<KeyFrame*>& keyframes, Map* map,
    KeyFrameGlobalPriorMap* priors, uint64_t* mapId = nullptr,
    bool mapUpdateLockHeld = false)
{
    if(!map || !priors) return 0;
    std::unique_lock<std::mutex> coordinateLock(
        map->mMutexMapUpdate, std::defer_lock);
    if(!mapUpdateLockHeld)
        coordinateLock.lock();
    if(mapId)
        *mapId = map->GetId();
    const uint64_t coordinateRevision = map->GetCoordinateRevisionEpoch();
    for(KeyFrame* keyframe : keyframes)
    {
        GlobalPosePrior prior;
        if(GetKeyFrameGlobalPosePrior(
               keyframe, map, coordinateRevision, &prior))
            priors->emplace(keyframe, std::move(prior));
    }
    return coordinateRevision;
}

// The caller must hold Map::mMutexMapUpdate while checking and committing an
// optimizer result. Coordinate transforms use the same lock, so a successful
// check guarantees that the solved state and its map observations still use
// the current world frame.
static bool IsCurrentMapCoordinateSnapshot(
    Map* map, uint64_t mapId, uint64_t coordinateRevision)
{
    return map && !map->IsBad() && map->GetId() == mapId &&
           map->GetCoordinateRevisionEpoch() == coordinateRevision;
}

static const GlobalPosePrior* FindKeyFrameGlobalPrior(
    const KeyFrameGlobalPriorMap& priors, KeyFrame* keyframe)
{
    const auto it = priors.find(keyframe);
    return it == priors.end() ? nullptr : &it->second;
}

static bool IsGlobalMapObservationPixel(
    const KeyFrameGlobalPriorMap& priors, KeyFrame* keyframe,
    int cameraIndex, const cv::KeyPoint& keypoint)
{
    return GlobalPixelAlreadyObserved(
        FindKeyFrameGlobalPrior(priors, keyframe), cameraIndex,
        keypoint.octave, Eigen::Vector2d(keypoint.pt.x, keypoint.pt.y));
}

static bool IsGlobalMapObservationFeature(
    const KeyFrameGlobalPriorMap& priors, KeyFrame* keyframe,
    int cameraIndex, int featureIndex, const cv::KeyPoint& keypoint)
{
    const GlobalPosePrior* prior = FindKeyFrameGlobalPrior(priors, keyframe);
    if(!prior) return false;
    // Localizer query indices do not identify the native KF feature array.
    // Raw observations replace only the same measured pixel/pyramid level.
    if(prior->HasRawMapObservations())
        return IsGlobalMapObservationPixel(priors, keyframe, cameraIndex, keypoint);
    for(const GlobalMapObservation& observation : prior->observations)
    {
        if(observation.camera_index == cameraIndex &&
           featureIndex >= 0 &&
           observation.query_feature_index == featureIndex)
            return true;
    }
    return IsGlobalMapObservationPixel(priors, keyframe, cameraIndex,
                                       keypoint);
}

static int AddKeyFrameGlobalMapObservationEdges(
    g2o::SparseOptimizer& optimizer, g2o::VertexSE3Expmap* poseVertex,
    KeyFrame* keyframe, const GlobalPosePrior* prior,
    NativeMapReprojectionGraph* jointMap = nullptr)
{
    if(prior && prior->HasRawMapObservations())
        return jointMap ? jointMap->Add(poseVertex, keyframe, prior) : 0;
    if(!poseVertex || poseVertex->fixed() || !keyframe || !prior)
        return 0;
    int added = 0;
    for(const GlobalMapObservation& observation : prior->observations)
    {
        if(!observation.IsFinite()) continue;
        const Eigen::Vector2d pixel = observation.pixel.cast<double>();
        if(observation.camera_index == 0 && keyframe->mpCamera)
        {
            auto* edge = new EdgeSE3ProjectXYZOnlyPose();
            edge->setVertex(0, poseVertex);
            edge->setMeasurement(pixel);
            edge->setInformation(MapReprojectionInformation(observation, keyframe->mpCamera,
                poseVertex->estimate().map(observation.world_point.cast<double>())));
            auto* kernel = new g2o::RobustKernelHuber;
            kernel->setDelta(std::sqrt(5.991));
            edge->setRobustKernel(kernel);
            edge->pCamera = keyframe->mpCamera;
            edge->Xw = observation.world_point.cast<double>();
            optimizer.addEdge(edge);
            ++added;
        }
        else if(observation.camera_index == 1 && keyframe->mpCamera2)
        {
            auto* edge = new EdgeSE3ProjectXYZOnlyPoseToBody();
            edge->setVertex(0, poseVertex);
            edge->setMeasurement(pixel);
            auto* kernel = new g2o::RobustKernelHuber;
            kernel->setDelta(std::sqrt(5.991));
            edge->setRobustKernel(kernel);
            edge->pCamera = keyframe->mpCamera2;
            edge->Xw = observation.world_point.cast<double>();
            const Sophus::SE3f trl = keyframe->GetRelativePoseTrl();
            edge->mTrl = g2o::SE3Quat(
                trl.unit_quaternion().cast<double>(),
                trl.translation().cast<double>());
            edge->setInformation(MapReprojectionInformation(observation, keyframe->mpCamera2,
                edge->mTrl.map(poseVertex->estimate().map(observation.world_point.cast<double>()))));
            optimizer.addEdge(edge);
            ++added;
        }
    }
    return added;
}

// Native BA and loop graphs also use a stable final fixed-map pixel mask.
// The stored observations remain raw archive; no local MapPoint is deleted
// because an independent reference-map pixel was rejected in this solve.
static bool RefineFixedMapReprojections(g2o::SparseOptimizer& optimizer, int iterations)
{
    // Every changed mask permanently removes at least one active edge.
    // Continue to a fixed mask; four re-solves can be insufficient when
    // removing one group of outliers exposes another in a real scan.
    const std::size_t maximumMaskPasses = optimizer.edges().size() + 1;
    for(std::size_t pass = 0; pass < maximumMaskPasses; ++pass) {
        bool changed = false;
        std::size_t mapPixels = 0, activeMapPixels = 0;
        for(g2o::HyperGraph::Edge* raw : optimizer.edges()) {
            auto* edge = static_cast<g2o::OptimizableGraph::Edge*>(raw);
            bool isMapPixel = false, depth = true;
            if(auto* pixel = dynamic_cast<NativeMapPixel*>(edge)) { isMapPixel = true; depth = pixel->isDepthPositive(); }
            else if(auto* pixel = dynamic_cast<EdgeMonoOnlyPose*>(edge)) { isMapPixel = true; depth = pixel->isDepthPositive(); }
            else if(auto* pixel = dynamic_cast<EdgeSE3ProjectXYZOnlyPose*>(edge)) { isMapPixel = true; depth = pixel->isDepthPositive(); }
            else if(auto* pixel = dynamic_cast<EdgeSE3ProjectXYZOnlyPoseToBody*>(edge)) { isMapPixel = true; depth = pixel->isDepthPositive(); }
            else if(auto* pixel = dynamic_cast<EdgeEssentialMapPixelSim3*>(edge)) { isMapPixel = true; depth = pixel->CameraPoint().allFinite() && pixel->CameraPoint().z() > 1e-6; }
            else if(auto* pixel = dynamic_cast<EdgeEssentialMapPixel4DoF*>(edge)) { isMapPixel = true; depth = pixel->isDepthPositive(); }
            if(!isMapPixel) continue;
            ++mapPixels;
            if(edge->level() != 0) continue;
            edge->computeError();
            if(!depth || !std::isfinite(edge->chi2()) || edge->chi2() > 9.21034037198) {
                edge->setLevel(1); changed = true;
            } else ++activeMapPixels;
        }
        if(mapPixels > 0 && activeMapPixels == 0) {
            std::cerr << "[Optimizer] fixed-map reprojections rejected: no active pixels; total="
                      << mapPixels << " mask_pass=" << pass << std::endl;
            return false;
        }
        if(!changed) {
            if(pass >= 4)
                std::cout << "[Optimizer] fixed-map pixel mask stabilized: re_solves="
                          << pass << " active=" << activeMapPixels
                          << " total=" << mapPixels << std::endl;
            return true;
        }
        if(!optimizer.initializeOptimization(0)) {
            std::cerr << "[Optimizer] fixed-map reprojections rejected: cannot initialize active graph; active="
                      << activeMapPixels << " mask_pass=" << pass << std::endl;
            return false;
        }
        optimizer.optimize(iterations);
    }
    return false;
}

static int AddKeyFrameGlobalMapObservationEdges(
    g2o::SparseOptimizer& optimizer, VertexPose* poseVertex,
    KeyFrame* keyframe, const GlobalPosePrior* prior,
    NativeMapReprojectionGraph* jointMap = nullptr)
{
    if(prior && prior->HasRawMapObservations())
        return jointMap ? jointMap->Add(poseVertex, keyframe, prior) : 0;
    if(!poseVertex || poseVertex->fixed() || !keyframe || !prior)
        return 0;
    int added = 0;
    for(const GlobalMapObservation& observation : prior->observations)
    {
        if(!observation.IsFinite()) continue;
        GeometricCamera* camera = observation.camera_index == 0
            ? keyframe->mpCamera : keyframe->mpCamera2;
        if(!camera) continue;
        auto* edge = new EdgeMonoOnlyPose(
            observation.world_point, observation.camera_index);
        edge->setVertex(0, poseVertex);
        const Eigen::Vector2d pixel = observation.pixel.cast<double>();
        edge->setMeasurement(pixel);
        const auto& pose = poseVertex->estimate();
        edge->setInformation(MapReprojectionInformation(observation, camera,
            pose.Rcw[observation.camera_index] * observation.world_point.cast<double>() +
            pose.tcw[observation.camera_index]));
        auto* kernel = new g2o::RobustKernelHuber;
        kernel->setDelta(std::sqrt(5.991));
        edge->setRobustKernel(kernel);
        optimizer.addEdge(edge);
        ++added;
    }
    return added;
}

// Add an absolute camera-pose measurement to an inertial pose graph.  The
// external visual-localization result must already be expressed in the
// active SLAM world and use the Tcw convention.  Returning nullptr for an
// invalid prior keeps the optimizer usable when a caller has no measurement
// for the current frame.
static EdgeGlobalPosePriorPose* AddGlobalPosePriorEdge(
    g2o::SparseOptimizer& optimizer,
    VertexPose* poseVertex,
    const GlobalPosePrior* pPrior)
{
    if(!poseVertex)
        return nullptr;

    Eigen::Matrix<double,6,6> information;
    if(!GetGlobalPosePriorInformation(pPrior, &information))
        return nullptr;

    const Sophus::SE3f& priorTcw = pPrior->Tcw;
    EdgeGlobalPosePriorPose* edge = new EdgeGlobalPosePriorPose();
    edge->setVertex(0, poseVertex);
    edge->setMeasurement(g2o::SE3Quat(
        priorTcw.unit_quaternion().cast<double>(),
        priorTcw.translation().cast<double>()));
    edge->setInformation(information);

    // A visual-map match can still be an occasional outlier.  Keep the
    // constraint strong enough to pull the SLAM state into the map frame, but
    // prevent one bad match from producing a discontinuous pose jump.
    g2o::RobustKernelHuber* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(std::sqrt(12.592));
    edge->setRobustKernel(kernel);
    optimizer.addEdge(edge);
    return edge;
}

static EdgeGlobalPosePriorSE3* AddGlobalPosePriorEdge(
    g2o::SparseOptimizer& optimizer,
    g2o::VertexSE3Expmap* poseVertex,
    const GlobalPosePrior* pPrior)
{
    if(!poseVertex)
        return nullptr;

    Eigen::Matrix<double,6,6> information;
    if(!GetGlobalPosePriorInformation(pPrior, &information))
        return nullptr;

    const Sophus::SE3f& priorTcw = pPrior->Tcw;
    EdgeGlobalPosePriorSE3* edge = new EdgeGlobalPosePriorSE3();
    edge->setVertex(0, poseVertex);
    edge->setMeasurement(g2o::SE3Quat(
        priorTcw.unit_quaternion().cast<double>(),
        priorTcw.translation().cast<double>()));
    edge->setInformation(information);
    g2o::RobustKernelHuber* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(std::sqrt(12.592));
    edge->setRobustKernel(kernel);
    optimizer.addEdge(edge);
    return edge;
}

// g2o's SE3Quat::log() orders its tangent as [rotation, translation].  This
// is the corresponding Adjoint matrix for that ordering.  It is used when a
// binary relative-pose uncertainty is re-expressed as a unary current-pose
// uncertainty below; omitting this transport makes the translational weight
// depend on the arbitrary local-world origin.
static Eigen::Matrix<double, 6, 6> RelativePoseAdjoint(
    const Sophus::SE3f& transform)
{
    Eigen::Matrix<double, 6, 6> adjoint =
        Eigen::Matrix<double, 6, 6>::Zero();
    const Eigen::Matrix3d rotation =
        transform.rotationMatrix().cast<double>();
    const Eigen::Vector3d translation =
        transform.translation().cast<double>();
    adjoint.topLeftCorner<3, 3>() = rotation;
    adjoint.bottomRightCorner<3, 3>() = rotation;
    adjoint.bottomLeftCorner<3, 3>() =
        Sophus::SO3d::hat(translation) * rotation;
    return adjoint;
}

// Convert a relative map-match factor into the equivalent local Tcw
// measurement for the current frame.  This is only a change of expression in
// the SLAM coordinate system:
//
//   Z = T_Cprevious_M * inverse(T_Ccurrent_M)
//   T_Ccurrent_L = inverse(Z) * T_Cprevious_L
//
// No map-to-local transform is estimated or stored.  The resulting unary
// edge is still tagged and reported as a relative constraint by Tracking.
template<typename EdgeType, typename VertexType>
static EdgeType* AddRelativePoseConstraintEdge(
    g2o::SparseOptimizer& optimizer, VertexType* poseVertex,
    const RelativeMapConstraint* constraint)
{
    if(!poseVertex || !constraint || !constraint->IsFinite())
        return nullptr;

    Eigen::Matrix<double,6,6> information =
        0.5 * (constraint->information +
               constraint->information.transpose());
    if(!information.allFinite())
        return nullptr;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eig(information);
    if(eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() <= 1e-9)
        return nullptr;

    const Sophus::SE3f currentFromLocal =
        constraint->previous_camera_from_current_camera.inverse() *
        constraint->previous_camera_from_local;
    if(!currentFromLocal.matrix().allFinite())
        return nullptr;

    // The queued information describes the direct relative residual
    //   log(Z^{-1} * T_previous_local * T_current_local^{-1}).
    // We implement the same factor as a unary edge on T_current_local with
    // measurement M = Z^{-1} * T_previous_local.  Around the solution the
    // two residuals satisfy d_relative ~= -Ad(M) d_unary, so transport the
    // information into the unary residual tangent before adding the edge.
    // Without this step, a non-zero anchor translation introduces a spurious
    // rotation/translation weighting and can over-constrain the local pose.
    const Eigen::Matrix<double, 6, 6> unaryAdjoint =
        RelativePoseAdjoint(currentFromLocal);
    information = unaryAdjoint.transpose() * information * unaryAdjoint;
    information = 0.5 * (information + information.transpose());
    if(!information.allFinite())
        return nullptr;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> unaryEig(
        information);
    if(unaryEig.info() != Eigen::Success ||
       !unaryEig.eigenvalues().allFinite() ||
       unaryEig.eigenvalues().minCoeff() <= 1e-9)
        return nullptr;

    auto* edge = new EdgeType();
    edge->setVertex(0, poseVertex);
    edge->setMeasurement(g2o::SE3Quat(
        currentFromLocal.unit_quaternion().cast<double>(),
        currentFromLocal.translation().cast<double>()));
    edge->setInformation(information);
    if(constraint->robust_kernel_enabled)
    {
        auto* kernel = new g2o::RobustKernelHuber;
        kernel->setDelta(std::sqrt(12.592));
        edge->setRobustKernel(kernel);
    }
    optimizer.addEdge(edge);
    return edge;
}

// Add an absolute pose observation to a visual BA pose vertex.  A KeyFrame
// can outlive the frame that produced the observation, therefore the stored
// prior is checked against the active map generation every time BA is built.
// An unbound prior remains supported for compatibility with old callers; a
// bound prior must match both map id and coordinate revision.
static EdgeGlobalPosePriorSE3* AddKeyFrameGlobalPosePriorEdge(
    g2o::SparseOptimizer& optimizer,
    g2o::VertexSE3Expmap* poseVertex,
    KeyFrame* pKF,
    Map* pMap,
    uint64_t coordinateRevision)
{
    if(!poseVertex || poseVertex->fixed() || !pKF || !pMap)
        return nullptr;

    GlobalPosePrior prior;
    if(!pKF->GetGlobalPosePrior(&prior) || !prior.IsFinite())
        return nullptr;
    if(prior.HasMapBinding() && prior.map_id != pMap->GetId())
        return nullptr;
    if(prior.HasRevisionBinding() &&
       prior.coordinate_revision != coordinateRevision)
        return nullptr;

    return AddGlobalPosePriorEdge(optimizer, poseVertex, &prior);
}

static EdgeGlobalPosePriorPose* AddKeyFrameGlobalPosePriorPoseEdge(
    g2o::SparseOptimizer& optimizer,
    VertexPose* poseVertex,
    KeyFrame* pKF,
    Map* pMap,
    uint64_t coordinateRevision)
{
    if(!poseVertex || poseVertex->fixed() || !pKF || !pMap)
        return nullptr;

    GlobalPosePrior prior;
    if(!pKF->GetGlobalPosePrior(&prior) || !prior.IsFinite())
        return nullptr;
    if(prior.HasMapBinding() && prior.map_id != pMap->GetId())
        return nullptr;
    if(prior.HasRevisionBinding() &&
       prior.coordinate_revision != coordinateRevision)
        return nullptr;

    return AddGlobalPosePriorEdge(optimizer, poseVertex, &prior);
}

// Build the normal equations in the vertices' actual update coordinates.
// Reuse g2o's Jacobian workspace so camera/IMU extrinsics, manifold updates,
// and robust weighting are identical to those used by the optimizer.
static void AccumulateFrameNormalEquations(
    g2o::OptimizableGraph::Edge* edge,
    g2o::JacobianWorkspace& workspace,
    const std::vector<g2o::OptimizableGraph::Vertex*>& states,
    Eigen::MatrixXd& H, Eigen::VectorXd& gradient)
{
    if(!edge)
        return;
    edge->computeError();
    edge->linearizeOplus(workspace);
    const int dimension = edge->dimension();
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(dimension, H.cols());
    int offset = 0;
    for(g2o::OptimizableGraph::Vertex* state : states)
    {
        for(size_t i=0; i<edge->vertices().size(); ++i)
            if(edge->vertex(i) == state && !state->fixed())
                J.middleCols(offset, state->dimension()) =
                    Eigen::Map<const Eigen::MatrixXd>(
                        workspace.workspaceForVertex(i), dimension,
                        state->dimension());
        offset += state->dimension();
    }
    double weight = 1.0;
    if(edge->robustKernel())
    {
        Eigen::Vector3d rho;
        edge->robustKernel()->robustify(edge->chi2(), rho);
        weight = rho[1];
    }
    const Eigen::Map<const Eigen::MatrixXd> information(
        edge->informationData(), dimension, dimension);
    const Eigen::Map<const Eigen::VectorXd> error(edge->errorData(), dimension);
    const Eigen::MatrixXd JtW = weight * J.transpose() * information;
    H.noalias() += JtW * J;
    gradient.noalias() += JtW * error;
}


bool sortByVal(const pair<MapPoint*, int> &a, const pair<MapPoint*, int> &b)
{
    return (a.second < b.second);
}

void Optimizer::GlobalBundleAdjustemnt(Map* pMap, int nIterations,
                                       std::atomic_bool* pbStopFlag,
                                       const unsigned long nLoopKF,
                                       const bool bRobust,
                                       const bool mapUpdateLockHeld)
{
    vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    vector<MapPoint*> vpMP = pMap->GetAllMapPoints();
    BundleAdjustment(vpKFs,vpMP,nIterations,pbStopFlag, nLoopKF, bRobust,
                     mapUpdateLockHeld);
}


void Optimizer::BundleAdjustment(const vector<KeyFrame *> &vpKFs, const vector<MapPoint *> &vpMP,
                                 int nIterations, std::atomic_bool* pbStopFlag,
                                 const unsigned long nLoopKF, const bool bRobust,
                                 const bool mapUpdateLockHeld)
{
    vector<bool> vbNotIncludedMP;
    vbNotIncludedMP.resize(vpMP.size());

    if(vpKFs.empty())
        return;
    Map* pMap = vpKFs[0]->GetMap();
    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        vpKFs, pMap, &globalPriors, &coordinateMapId,
        mapUpdateLockHeld);

    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    g2o::BlockSolver_6_3::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();

    g2o::BlockSolver_6_3 * solver_ptr = new g2o::BlockSolver_6_3(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(false);

    if(pbStopFlag)
        optimizer.setForceStopFlag(pbStopFlag);

    long unsigned int maxKFid = 0;

    const int nExpectedSize = (vpKFs.size())*vpMP.size();

    vector<ORB_SLAM3::EdgeSE3ProjectXYZ*> vpEdgesMono;
    vpEdgesMono.reserve(nExpectedSize);

    vector<ORB_SLAM3::EdgeSE3ProjectXYZToBody*> vpEdgesBody;
    vpEdgesBody.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFMono;
    vpEdgeKFMono.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFBody;
    vpEdgeKFBody.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeMono;
    vpMapPointEdgeMono.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeBody;
    vpMapPointEdgeBody.reserve(nExpectedSize);

    vector<g2o::EdgeStereoSE3ProjectXYZ*> vpEdgesStereo;
    vpEdgesStereo.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFStereo;
    vpEdgeKFStereo.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeStereo;
    vpMapPointEdgeStereo.reserve(nExpectedSize);


    // Set KeyFrame vertices

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];
        if(pKF->isBad())
            continue;
        g2o::VertexSE3Expmap * vSE3 = new g2o::VertexSE3Expmap();
        Sophus::SE3<float> Tcw = pKF->GetPose();
        vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(),Tcw.translation().cast<double>()));
        vSE3->setId(pKF->mnId);
        // Defer the gauge anchor until absolute observations have been added.
        vSE3->setFixed(false);
        optimizer.addVertex(vSE3);
        if(pKF->mnId>maxKFid)
            maxKFid=pKF->mnId;
    }

    int nGlobalPosePriorEdges = 0;
    for(KeyFrame* pKF : vpKFs)
    {
        if(pKF->isBad())
            continue;
        g2o::VertexSE3Expmap* poseVertex =
            static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(pKF->mnId));
        const int mapEdges = AddKeyFrameGlobalMapObservationEdges(
            optimizer, poseVertex, pKF,
            FindKeyFrameGlobalPrior(globalPriors, pKF), &jointMap);
        if(mapEdges > 0)
            nGlobalPosePriorEdges += mapEdges;
        else if(AddKeyFrameGlobalPosePriorEdge(
                    optimizer, poseVertex, pKF, pMap,
                    coordinateRevision))
            ++nGlobalPosePriorEdges;
        else
            globalPriors.erase(pKF);
    }
    // An absolute observation defines the pose gauge, including when the
    // only matched keyframe is the map origin. Hard-fixing that frame would
    // silently discard its measurement. Without one, keep ORB-SLAM's anchor.
    if(nGlobalPosePriorEdges == 0 || jointMap.HasRelations())
    {
        g2o::OptimizableGraph::Vertex* origin =
            optimizer.vertex(pMap->GetInitKFid());
        if(origin)
            origin->setFixed(true);
    }

    const float thHuber2D = sqrt(5.99);
    const float thHuber3D = sqrt(7.815);

    // Set MapPoint vertices
    for(size_t i=0; i<vpMP.size(); i++)
    {
        MapPoint* pMP = vpMP[i];
        if(pMP->isBad())
            continue;
        g2o::VertexSBAPointXYZ* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMP->GetWorldPos().cast<double>());
        const int id = pMP->mnId+maxKFid+1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        if(pMP->IsPersistentMapPoint())
            vPoint->setFixed(true);
        optimizer.addVertex(vPoint);

        const vector<OrderedObservation> observations =
            ObservationsByKeyFrameId(pMP->GetObservations());

        int nEdges = 0;
        //SET EDGES
        for(vector<OrderedObservation>::const_iterator mit=observations.begin(); mit!=observations.end(); mit++)
        {
            KeyFrame* pKF = mit->first;
            if(pKF->isBad() || pKF->mnId>maxKFid)
                continue;
            if(optimizer.vertex(id) == NULL || optimizer.vertex(pKF->mnId) == NULL)
                continue;
            const int leftIndex = get<0>(mit->second);

            if(leftIndex != -1 && pKF->mvuRight[leftIndex]<0 &&
               !IsGlobalMapObservationFeature(
                   globalPriors, pKF, 0, leftIndex,
                   pKF->mvKeysUn[leftIndex]))
            {
                const cv::KeyPoint &kpUn = pKF->mvKeysUn[leftIndex];

                Eigen::Matrix<double,2,1> obs;
                obs << kpUn.pt.x, kpUn.pt.y;

                ORB_SLAM3::EdgeSE3ProjectXYZ* e = new ORB_SLAM3::EdgeSE3ProjectXYZ();

                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                e->setMeasurement(obs);
                const float &invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
                e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                if(bRobust)
                {
                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuber2D);
                }

                e->pCamera = pKF->mpCamera;

                optimizer.addEdge(e);

                vpEdgesMono.push_back(e);
                vpEdgeKFMono.push_back(pKF);
                vpMapPointEdgeMono.push_back(pMP);
                ++nEdges;
            }
            else if(leftIndex != -1 && pKF->mvuRight[leftIndex] >= 0 &&
                    !IsGlobalMapObservationFeature(
                        globalPriors, pKF, 0, leftIndex,
                        pKF->mvKeysUn[leftIndex])) //Stereo observation
            {
                const cv::KeyPoint &kpUn = pKF->mvKeysUn[leftIndex];

                Eigen::Matrix<double,3,1> obs;
                const float kp_ur = pKF->mvuRight[get<0>(mit->second)];
                obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                g2o::EdgeStereoSE3ProjectXYZ* e = new g2o::EdgeStereoSE3ProjectXYZ();

                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                e->setMeasurement(obs);
                const float &invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
                Eigen::Matrix3d Info = Eigen::Matrix3d::Identity()*invSigma2;
                e->setInformation(Info);

                if(bRobust)
                {
                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuber3D);
                }

                e->fx = pKF->fx;
                e->fy = pKF->fy;
                e->cx = pKF->cx;
                e->cy = pKF->cy;
                e->bf = pKF->mbf;

                optimizer.addEdge(e);

                vpEdgesStereo.push_back(e);
                vpEdgeKFStereo.push_back(pKF);
                vpMapPointEdgeStereo.push_back(pMP);
                ++nEdges;
            }

            if(pKF->mpCamera2){
                int rightIndex = get<1>(mit->second);

                if(rightIndex != -1){
                    rightIndex -= pKF->NLeft;
                    if(rightIndex < 0 || rightIndex >=
                       static_cast<int>(pKF->mvKeysRight.size()) ||
                       IsGlobalMapObservationFeature(
                           globalPriors, pKF, 1, rightIndex,
                           pKF->mvKeysRight[rightIndex]))
                        continue;

                    Eigen::Matrix<double,2,1> obs;
                    cv::KeyPoint kp = pKF->mvKeysRight[rightIndex];
                    obs << kp.pt.x, kp.pt.y;

                    ORB_SLAM3::EdgeSE3ProjectXYZToBody *e = new ORB_SLAM3::EdgeSE3ProjectXYZToBody();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                    e->setMeasurement(obs);
                    const float &invSigma2 = pKF->mvInvLevelSigma2[kp.octave];
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuber2D);

                    Sophus::SE3f Trl = pKF-> GetRelativePoseTrl();
                    e->mTrl = g2o::SE3Quat(Trl.unit_quaternion().cast<double>(), Trl.translation().cast<double>());

                    e->pCamera = pKF->mpCamera2;

                    optimizer.addEdge(e);
                    vpEdgesBody.push_back(e);
                    vpEdgeKFBody.push_back(pKF);
                    vpMapPointEdgeBody.push_back(pMP);
                    ++nEdges;
                }
            }
        }



        if(nEdges==0)
        {
            optimizer.removeVertex(vPoint);
            vbNotIncludedMP[i]=true;
        }
        else
        {
            vbNotIncludedMP[i]=false;
        }
    }

    // Optimize!
    optimizer.setVerbose(false);
    optimizer.initializeOptimization();
    optimizer.optimize(nIterations);
    if(!RefineFixedMapReprojections(optimizer, nIterations)) return;
    Verbose::PrintMess("BA: End of the optimization", Verbose::VERBOSITY_NORMAL);

    if(pbStopFlag && pbStopFlag->load(std::memory_order_acquire))
        return;
    std::unique_lock<std::mutex> coordinateCommitLock(
        pMap->mMutexMapUpdate, std::defer_lock);
    if(!mapUpdateLockHeld)
        coordinateCommitLock.lock();
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
    {
        Verbose::PrintMess(
            "BA: Discarding result because the map coordinate frame changed",
            Verbose::VERBOSITY_NORMAL);
        return;
    }

    if(!jointMap.Commit(nLoopKF, nLoopKF != pMap->GetOriginKF()->mnId)) return;

    // Recover optimized data
    //Keyframes
    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];
        if(pKF->isBad())
            continue;
        g2o::VertexSE3Expmap* vSE3 = static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(pKF->mnId));

        g2o::SE3Quat SE3quat = vSE3->estimate();
        if(nLoopKF==pMap->GetOriginKF()->mnId)
        {
            pKF->SetPose(Sophus::SE3f(SE3quat.rotation().cast<float>(), SE3quat.translation().cast<float>()));
        }
        else
        {
            pKF->mTcwGBA = Sophus::SE3d(SE3quat.rotation(),SE3quat.translation()).cast<float>();
            pKF->mnBAGlobalForKF = nLoopKF;

            Sophus::SE3f mTwc = pKF->GetPoseInverse();
            Sophus::SE3f mTcGBA_c = pKF->mTcwGBA * mTwc;
            Eigen::Vector3f vector_dist =  mTcGBA_c.translation();
            double dist = vector_dist.norm();
            if(dist > 1)
            {
                int numMonoBadPoints = 0, numMonoOptPoints = 0;
                int numStereoBadPoints = 0, numStereoOptPoints = 0;
                vector<MapPoint*> vpMonoMPsOpt, vpStereoMPsOpt;

                for(size_t i2=0, iend=vpEdgesMono.size(); i2<iend;i2++)
                {
                    ORB_SLAM3::EdgeSE3ProjectXYZ* e = vpEdgesMono[i2];
                    MapPoint* pMP = vpMapPointEdgeMono[i2];
                    KeyFrame* pKFedge = vpEdgeKFMono[i2];

                    if(pKF != pKFedge)
                    {
                        continue;
                    }

                    if(pMP->isBad())
                        continue;

                    if(e->chi2()>5.991 || !e->isDepthPositive())
                    {
                        numMonoBadPoints++;

                    }
                    else
                    {
                        numMonoOptPoints++;
                        vpMonoMPsOpt.push_back(pMP);
                    }

                }

                for(size_t i2=0, iend=vpEdgesStereo.size(); i2<iend;i2++)
                {
                    g2o::EdgeStereoSE3ProjectXYZ* e = vpEdgesStereo[i2];
                    MapPoint* pMP = vpMapPointEdgeStereo[i2];
                    KeyFrame* pKFedge = vpEdgeKFMono[i2];

                    if(pKF != pKFedge)
                    {
                        continue;
                    }

                    if(pMP->isBad())
                        continue;

                    if(e->chi2()>7.815 || !e->isDepthPositive())
                    {
                        numStereoBadPoints++;
                    }
                    else
                    {
                        numStereoOptPoints++;
                        vpStereoMPsOpt.push_back(pMP);
                    }
                }
            }
        }
    }

    //Points
    for(size_t i=0; i<vpMP.size(); i++)
    {
        if(vbNotIncludedMP[i])
            continue;

        MapPoint* pMP = vpMP[i];

        if(pMP->isBad())
            continue;
        g2o::VertexSBAPointXYZ* vPoint = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMP->mnId+maxKFid+1));

        if(nLoopKF==pMap->GetOriginKF()->mnId)
        {
            pMP->SetWorldPos(vPoint->estimate().cast<float>());
            pMP->UpdateNormalAndDepth();
        }
        else
        {
            pMP->mPosGBA = vPoint->estimate().cast<float>();
            pMP->mnBAGlobalForKF = nLoopKF;
        }
    }
}

void Optimizer::FullInertialBA(Map *pMap, int its, const bool bFixLocal, const long unsigned int nLoopId, std::atomic_bool *pbStopFlag, bool bInit, float priorG, float priorA, Eigen::VectorXd *vSingVal, bool *bHess)
{
    long unsigned int maxKFid = pMap->GetMaxKFid();
    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    const vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();
    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        vpKFs, pMap, &globalPriors, &coordinateMapId);

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    solver->setUserLambdaInit(1e-5);
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(false);

    if(pbStopFlag)
        optimizer.setForceStopFlag(pbStopFlag);

    int nNonFixed = 0;

    // Set KeyFrame vertices
    KeyFrame* pIncKF;
    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        pIncKF=pKFi;
        bool bFixed = false;
        if(bFixLocal)
        {
            bFixed = (pKFi->mnBALocalForKF>=(maxKFid-1)) || (pKFi->mnBAFixedForKF>=(maxKFid-1));
            if(!bFixed)
                nNonFixed++;
            VP->setFixed(bFixed);
        }
        optimizer.addVertex(VP);

        if(pKFi->bImu)
        {
            VertexVelocity* VV = new VertexVelocity(pKFi);
            VV->setId(maxKFid+3*(pKFi->mnId)+1);
            VV->setFixed(bFixed);
            optimizer.addVertex(VV);
            if (!bInit)
            {
                VertexGyroBias* VG = new VertexGyroBias(pKFi);
                VG->setId(maxKFid+3*(pKFi->mnId)+2);
                VG->setFixed(bFixed);
                optimizer.addVertex(VG);
                VertexAccBias* VA = new VertexAccBias(pKFi);
                VA->setId(maxKFid+3*(pKFi->mnId)+3);
                VA->setFixed(bFixed);
                optimizer.addVertex(VA);
            }
        }
    }

    if (bInit)
    {
        VertexGyroBias* VG = new VertexGyroBias(pIncKF);
        VG->setId(4*maxKFid+2);
        VG->setFixed(false);
        optimizer.addVertex(VG);
        VertexAccBias* VA = new VertexAccBias(pIncKF);
        VA->setId(4*maxKFid+3);
        VA->setFixed(false);
        optimizer.addVertex(VA);
    }

    if(bFixLocal)
    {
        if(nNonFixed<3)
            return;
    }

    // Keep absolute map observations in full BA as in local BA. Explicit
    // bFixLocal boundary vertices remain fixed and already constrain the graph.
    for(KeyFrame* pKF : vpKFs)
    {
        if(pKF->isBad() || pKF->mnId > maxKFid)
            continue;
        VertexPose* poseVertex =
            static_cast<VertexPose*>(optimizer.vertex(pKF->mnId));
        const int mapEdges = AddKeyFrameGlobalMapObservationEdges(
            optimizer, poseVertex, pKF,
            FindKeyFrameGlobalPrior(globalPriors, pKF), &jointMap);
        if(mapEdges == 0)
        {
            if(!AddKeyFrameGlobalPosePriorPoseEdge(
                   optimizer, poseVertex, pKF, pMap, coordinateRevision))
                globalPriors.erase(pKF);
        }
    }

    // The shared relation preserves the native world gauge. A fixed
    // origin still contributes its pixel observations to this relation.
    if(jointMap.HasRelations() && !bFixLocal)
        if(auto* origin = optimizer.vertex(pMap->GetInitKFid())) origin->setFixed(true);

    // IMU links
    for(size_t i=0;i<vpKFs.size();i++)
    {
        KeyFrame* pKFi = vpKFs[i];

        if(!pKFi->mPrevKF)
        {
            Verbose::PrintMess("NOT INERTIAL LINK TO PREVIOUS FRAME!", Verbose::VERBOSITY_NORMAL);
            continue;
        }

        if(pKFi->mPrevKF && pKFi->mnId<=maxKFid)
        {
            if(pKFi->isBad() || pKFi->mPrevKF->mnId>maxKFid)
                continue;
            if(pKFi->bImu && pKFi->mPrevKF->bImu)
            {
                // A frame can be promoted to an inertial keyframe even when
                // the preceding image interval did not contain enough IMU
                // samples.  Such a link cannot contribute an inertial edge.
                if(!pKFi->mpImuPreintegrated)
                {
                    Verbose::PrintMess("Skipping inertial link without preintegrated measurement: " +
                                       to_string(pKFi->mnId), Verbose::VERBOSITY_NORMAL);
                    continue;
                }
                pKFi->mpImuPreintegrated->SetNewBias(pKFi->mPrevKF->GetImuBias());
                g2o::HyperGraph::Vertex* VP1 = optimizer.vertex(pKFi->mPrevKF->mnId);
                g2o::HyperGraph::Vertex* VV1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+1);

                g2o::HyperGraph::Vertex* VG1;
                g2o::HyperGraph::Vertex* VA1;
                g2o::HyperGraph::Vertex* VG2;
                g2o::HyperGraph::Vertex* VA2;
                if (!bInit)
                {
                    VG1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+2);
                    VA1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+3);
                    VG2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+2);
                    VA2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+3);
                }
                else
                {
                    VG1 = optimizer.vertex(4*maxKFid+2);
                    VA1 = optimizer.vertex(4*maxKFid+3);
                }

                g2o::HyperGraph::Vertex* VP2 =  optimizer.vertex(pKFi->mnId);
                g2o::HyperGraph::Vertex* VV2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+1);

                if (!bInit)
                {
                    if(!VP1 || !VV1 || !VG1 || !VA1 || !VP2 || !VV2 || !VG2 || !VA2)
                    {
                        cout << "Error" << VP1 << ", "<< VV1 << ", "<< VG1 << ", "<< VA1 << ", " << VP2 << ", " << VV2 <<  ", "<< VG2 << ", "<< VA2 <<endl;
                        continue;
                    }
                }
                else
                {
                    if(!VP1 || !VV1 || !VG1 || !VA1 || !VP2 || !VV2)
                    {
                        cout << "Error" << VP1 << ", "<< VV1 << ", "<< VG1 << ", "<< VA1 << ", " << VP2 << ", " << VV2 <<endl;
                        continue;
                    }
                }

                EdgeInertial* ei = new EdgeInertial(
                    pKFi->mpImuPreintegrated, pMap->GetGravity().cast<double>());
                ei->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP1));
                ei->setVertex(1,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV1));
                ei->setVertex(2,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG1));
                ei->setVertex(3,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA1));
                ei->setVertex(4,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP2));
                ei->setVertex(5,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV2));

                g2o::RobustKernelHuber* rki = new g2o::RobustKernelHuber;
                ei->setRobustKernel(rki);
                rki->setDelta(sqrt(16.92));

                optimizer.addEdge(ei);

                if (!bInit)
                {
                    EdgeGyroRW* egr= new EdgeGyroRW();
                    egr->setVertex(0,VG1);
                    egr->setVertex(1,VG2);
                    Eigen::Matrix3d InfoG = pKFi->mpImuPreintegrated->C.block<3,3>(9,9).cast<double>().inverse();
                    egr->setInformation(InfoG);
                    egr->computeError();
                    optimizer.addEdge(egr);

                    EdgeAccRW* ear = new EdgeAccRW();
                    ear->setVertex(0,VA1);
                    ear->setVertex(1,VA2);
                    Eigen::Matrix3d InfoA = pKFi->mpImuPreintegrated->C.block<3,3>(12,12).cast<double>().inverse();
                    ear->setInformation(InfoA);
                    ear->computeError();
                    optimizer.addEdge(ear);
                }
            }
            else
                cout << pKFi->mnId << " or " << pKFi->mPrevKF->mnId << " no imu" << endl;
        }
    }

    if (bInit)
    {
        g2o::HyperGraph::Vertex* VG = optimizer.vertex(4*maxKFid+2);
        g2o::HyperGraph::Vertex* VA = optimizer.vertex(4*maxKFid+3);

        // Add prior to comon biases
        Eigen::Vector3f bprior;
        bprior.setZero();

        EdgePriorAcc* epa = new EdgePriorAcc(bprior);
        epa->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA));
        double infoPriorA = priorA; //
        epa->setInformation(infoPriorA*Eigen::Matrix3d::Identity());
        optimizer.addEdge(epa);

        EdgePriorGyro* epg = new EdgePriorGyro(bprior);
        epg->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG));
        double infoPriorG = priorG; //
        epg->setInformation(infoPriorG*Eigen::Matrix3d::Identity());
        optimizer.addEdge(epg);
    }

    const float thHuberMono = sqrt(5.991);
    const float thHuberStereo = sqrt(7.815);

    // Inertial state vertices use IDs
    //   maxKFid + 3 * keyframe_id + {1,2,3}.
    // The stock maxKFid*5 offset is only safe once the map has several
    // keyframes.  A prior-map handoff can run local inertial BA with just
    // two or three keyframes; in that case the first MapPoint vertex can
    // collide with an accelerometer/bias vertex (for example ID 11).
    // Keep the historical offset for normal-sized maps, but move points
    // above the complete inertial-state ID range for small maps as well.
    const unsigned long iniMPid = std::max(
        maxKFid * 5UL, maxKFid * 4UL + 4UL);

    vector<bool> vbNotIncludedMP(vpMPs.size(),false);

    for(size_t i=0; i<vpMPs.size(); i++)
    {
        MapPoint* pMP = vpMPs[i];
        g2o::VertexSBAPointXYZ* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMP->GetWorldPos().cast<double>());
        unsigned long id = pMP->mnId+iniMPid+1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        if(pMP->IsPersistentMapPoint()) vPoint->setFixed(true);
        optimizer.addVertex(vPoint);

        const vector<OrderedObservation> observations =
            ObservationsByKeyFrameId(pMP->GetObservations());


        bool bAllFixed = true;

        //Set edges
        for(vector<OrderedObservation>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if(pKFi->mnId>maxKFid)
                continue;

            if(!pKFi->isBad())
            {
                const int leftIndex = get<0>(mit->second);
                cv::KeyPoint kpUn;

                if(leftIndex != -1 && pKFi->mvuRight[leftIndex]<0 &&
                   !IsGlobalMapObservationFeature(
                       globalPriors, pKFi, 0, leftIndex,
                       pKFi->mvKeysUn[leftIndex])) // Monocular observation
                {
                    kpUn = pKFi->mvKeysUn[leftIndex];
                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;

                    EdgeMono* e = new EdgeMono(0);

                    g2o::OptimizableGraph::Vertex* VP = dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId));
                    if(bAllFixed)
                        if(!VP->fixed())
                            bAllFixed=false;

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, VP);
                    e->setMeasurement(obs);
                    const float invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];

                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    optimizer.addEdge(e);
                }
                else if(leftIndex != -1 && pKFi->mvuRight[leftIndex] >= 0 &&
                        !IsGlobalMapObservationFeature(
                            globalPriors, pKFi, 0, leftIndex,
                            pKFi->mvKeysUn[leftIndex])) // stereo observation
                {
                    kpUn = pKFi->mvKeysUn[leftIndex];
                    const float kp_ur = pKFi->mvuRight[leftIndex];
                    Eigen::Matrix<double,3,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    EdgeStereo* e = new EdgeStereo(0);

                    g2o::OptimizableGraph::Vertex* VP = dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId));
                    if(bAllFixed)
                        if(!VP->fixed())
                            bAllFixed=false;

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, VP);
                    e->setMeasurement(obs);
                    const float invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];

                    e->setInformation(Eigen::Matrix3d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberStereo);

                    optimizer.addEdge(e);
                }

                if(pKFi->mpCamera2){ // Monocular right observation
                    int rightIndex = get<1>(mit->second);

                    if(rightIndex != -1){
                        rightIndex -= pKFi->NLeft;
                        if(rightIndex < 0 || rightIndex >=
                           static_cast<int>(pKFi->mvKeysRight.size()) ||
                           IsGlobalMapObservationFeature(
                               globalPriors, pKFi, 1, rightIndex,
                               pKFi->mvKeysRight[rightIndex]))
                            continue;

                        Eigen::Matrix<double,2,1> obs;
                        kpUn = pKFi->mvKeysRight[rightIndex];
                        obs << kpUn.pt.x, kpUn.pt.y;

                        EdgeMono *e = new EdgeMono(1);

                        g2o::OptimizableGraph::Vertex* VP = dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId));
                        if(bAllFixed)
                            if(!VP->fixed())
                                bAllFixed=false;

                        e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                        e->setVertex(1, VP);
                        e->setMeasurement(obs);
                        const float invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
                        e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                        g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                        e->setRobustKernel(rk);
                        rk->setDelta(thHuberMono);

                        optimizer.addEdge(e);
                    }
                }
            }
        }

        if(bAllFixed)
        {
            optimizer.removeVertex(vPoint);
            vbNotIncludedMP[i]=true;
        }
    }

    if(pbStopFlag)
        if(pbStopFlag->load(std::memory_order_acquire))
            return;


    optimizer.initializeOptimization();
    optimizer.optimize(its);
    if(!RefineFixedMapReprojections(optimizer, its)) return;

    // Validate the entire candidate before any keyframe/point is installed.
    // A failed final BA must not partially corrupt the scan-end map/export.
    for(const auto& entry : optimizer.vertices()) {
        bool finite = true;
        if(auto* pose = dynamic_cast<VertexPose*>(entry.second)) {
            finite = pose->estimate().Rwb.allFinite() && pose->estimate().twb.allFinite() &&
                (pose->estimate().Rwb.transpose() * pose->estimate().Rwb - Eigen::Matrix3d::Identity()).norm() < 1e-3;
        } else if(auto* velocity = dynamic_cast<VertexVelocity*>(entry.second))
            finite = velocity->estimate().allFinite() && velocity->estimate().norm() < 100;
        else if(auto* gyro = dynamic_cast<VertexGyroBias*>(entry.second))
            finite = gyro->estimate().allFinite() && gyro->estimate().norm() < 5;
        else if(auto* acceleration = dynamic_cast<VertexAccBias*>(entry.second))
            finite = acceleration->estimate().allFinite() && acceleration->estimate().norm() < 20;
        else if(auto* point = dynamic_cast<g2o::VertexSBAPointXYZ*>(entry.second))
            finite = point->estimate().allFinite();
        if(!finite) {
            std::cerr << "[Optimizer] full inertial BA rejected nonfinite or invalid candidate vertex="
                      << entry.first << std::endl;
            return;
        }
    }

    if(pbStopFlag && pbStopFlag->load(std::memory_order_acquire))
        return;
    std::unique_lock<std::mutex> coordinateCommitLock(pMap->mMutexMapUpdate);
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
    {
        Verbose::PrintMess(
            "Full inertial BA: Discarding result because the map coordinate frame changed",
            Verbose::VERBOSITY_NORMAL);
        return;
    }

    if(!jointMap.Commit(nLoopId, nLoopId != 0)) return;

    // Recover optimized data
    //Keyframes
    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;
        VertexPose* VP = static_cast<VertexPose*>(optimizer.vertex(pKFi->mnId));
        if(nLoopId==0)
        {
            Sophus::SE3f Tcw(VP->estimate().Rcw[0].cast<float>(), VP->estimate().tcw[0].cast<float>());
            pKFi->SetPose(Tcw);
        }
        else
        {
            pKFi->mTcwGBA = Sophus::SE3f(VP->estimate().Rcw[0].cast<float>(),VP->estimate().tcw[0].cast<float>());
            pKFi->mnBAGlobalForKF = nLoopId;

        }
        if(pKFi->bImu)
        {
            VertexVelocity* VV = static_cast<VertexVelocity*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+1));
            if(nLoopId==0)
            {
                pKFi->SetVelocity(VV->estimate().cast<float>());
            }
            else
            {
                pKFi->mVwbGBA = VV->estimate().cast<float>();
            }

            VertexGyroBias* VG;
            VertexAccBias* VA;
            if (!bInit)
            {
                VG = static_cast<VertexGyroBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+2));
                VA = static_cast<VertexAccBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+3));
            }
            else
            {
                VG = static_cast<VertexGyroBias*>(optimizer.vertex(4*maxKFid+2));
                VA = static_cast<VertexAccBias*>(optimizer.vertex(4*maxKFid+3));
            }

            Vector6d vb;
            vb << VG->estimate(), VA->estimate();
            IMU::Bias b (vb[3],vb[4],vb[5],vb[0],vb[1],vb[2]);
            if(nLoopId==0)
            {
                pKFi->SetNewBias(b);
            }
            else
            {
                pKFi->mBiasGBA = b;
            }
        }
    }

    //Points
    for(size_t i=0; i<vpMPs.size(); i++)
    {
        if(vbNotIncludedMP[i])
            continue;

        MapPoint* pMP = vpMPs[i];
        g2o::VertexSBAPointXYZ* vPoint = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMP->mnId+iniMPid+1));

        if(nLoopId==0)
        {
            pMP->SetWorldPos(vPoint->estimate().cast<float>());
            pMP->UpdateNormalAndDepth();
        }
        else
        {
            pMP->mPosGBA = vPoint->estimate().cast<float>();
            pMP->mnBAGlobalForKF = nLoopId;
        }

    }

    pMap->IncreaseChangeIndex();
}


int Optimizer::PoseOptimization(Frame *pFrame,
                                const GlobalPosePrior* pPrior,
                                bool* priorEdgeAdded,
                                const RelativeMapConstraint* pRelative,
                                bool* relativeEdgeAdded)
{
    if(priorEdgeAdded)
        *priorEdgeAdded = false;
    if(relativeEdgeAdded)
        *relativeEdgeAdded = false;

    g2o::SparseOptimizer optimizer;
    g2o::BlockSolver_6_3::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverDense<g2o::BlockSolver_6_3::PoseMatrixType>();

    g2o::BlockSolver_6_3 * solver_ptr = new g2o::BlockSolver_6_3(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    optimizer.setAlgorithm(solver);

    int nInitialCorrespondences=0;

    // Persistent map observations provide the actual visual measurements.
    // Use their PnP pose only as the optimizer initial state; the unary
    // reprojection edges below determine the final pose.
    const bool hasGlobalMapObservations = HasGlobalMapObservations(pPrior);
    if(OptimizerEnvFlag("ROOM_MAPPING_DEBUG_GLOBAL_PRIOR", false) && pPrior)
    {
        std::cout << "[Optimizer] PoseOptimization frame="
                  << (pFrame ? pFrame->mnId : -1)
                  << " observations=" << pPrior->observations.size()
                  << " has_global_observations="
                  << (hasGlobalMapObservations ? 1 : 0) << std::endl;
    }
    std::vector<int> duplicateSlamIndices;
    std::vector<int> skippedLocalIndices;
    if(hasGlobalMapObservations)
    {
        SeedFrameFromGlobalMapPrior(pFrame, pPrior);
    }
    // Set Frame vertex
    g2o::VertexSE3Expmap * vSE3 = new g2o::VertexSE3Expmap();
    Sophus::SE3<float> Tcw = pFrame->GetPose();
    vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(),Tcw.translation().cast<double>()));
    vSE3->setId(0);
    vSE3->setFixed(LockPoseToGlobalMap(pPrior));
    optimizer.addVertex(vSE3);

    EdgeRelativePosePriorSE3* relativePoseEdge =
        AddRelativePoseConstraintEdge<EdgeRelativePosePriorSE3>(
            optimizer, vSE3, pRelative);
    if(relativeEdgeAdded)
        *relativeEdgeAdded = relativePoseEdge != nullptr;
    const bool captureTrackingFactors = hasGlobalMapObservations ||
        relativePoseEdge != nullptr;
    BeginGlobalMapOptimization(pFrame, pPrior, 1,
                               relativePoseEdge != nullptr);

    // A caller may leave the map/revision unbound, but an invalid transform
    // or information matrix must never enter the optimizer.
    // The fixed map observations below are the visual measurement. Do not add
    // the PnP pose as a second independent constraint when they are present.
    EdgeGlobalPosePriorSE3* globalPosePriorEdge =
        hasGlobalMapObservations ? nullptr : AddGlobalPosePriorEdge(
            optimizer, vSE3, pPrior);
    const bool useGlobalPosePrior = globalPosePriorEdge != nullptr;
    if(priorEdgeAdded)
        *priorEdgeAdded = useGlobalPosePrior;

    // Set MapPoint vertices
    const int N = pFrame->N;

    vector<ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose*> vpEdgesMono;
    vector<ORB_SLAM3::EdgeSE3ProjectXYZOnlyPoseToBody *> vpEdgesMono_FHR;
    vector<size_t> vnIndexEdgeMono, vnIndexEdgeRight;
    vector<ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose*> vpEdgesGlobalMono;
    vector<ORB_SLAM3::EdgeSE3ProjectXYZOnlyPoseToBody*> vpEdgesGlobalRight;
    vpEdgesGlobalMono.reserve(hasGlobalMapObservations ? pPrior->observations.size() : 0);
    vpEdgesGlobalRight.reserve(hasGlobalMapObservations ? pPrior->observations.size() : 0);
    vpEdgesMono.reserve(N);
    vpEdgesMono_FHR.reserve(N);
    vnIndexEdgeMono.reserve(N);
    vnIndexEdgeRight.reserve(N);

    vector<g2o::EdgeStereoSE3ProjectXYZOnlyPose*> vpEdgesStereo;
    vector<size_t> vnIndexEdgeStereo;
    vpEdgesStereo.reserve(N);
    vnIndexEdgeStereo.reserve(N);

    const float deltaMono = sqrt(5.991);
    const float deltaStereo = sqrt(7.815);

    {
    unique_lock<mutex> lock(MapPoint::mGlobalMutex);

    for(int i=0; i<N; i++)
    {
        MapPoint* pMP = pFrame->mvpMapPoints[i];
        if(pMP)
        {
            // Persistent-map reprojections and active SLAM MapPoints are
            // joint measurements once the prior has been rebound to the
            // current Atlas map/revision.  Remove only the exact duplicate
            // feature; keeping the remaining local edges preserves ordinary
            // SLAM geometry in the same pose optimization.
            if(hasGlobalMapObservations &&
               IsDuplicateGlobalObservation(pFrame, pPrior, i))
            {
                RegisterSkippedLocalObservation(
                    pFrame, pPrior, i, nInitialCorrespondences,
                    duplicateSlamIndices, skippedLocalIndices);
                continue;
            }
            //Conventional SLAM
            if(!pFrame->mpCamera2){
                // Monocular observation
                if(pFrame->mvuRight[i]<0)
                {
                    pFrame->mvbOutlier[i] = false;

                    Eigen::Matrix<double,2,1> obs;
                    const cv::KeyPoint &kpUn = pFrame->mvKeysUn[i];
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 0, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        continue;
                    }
                    nInitialCorrespondences++;

                    ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose* e = new ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
                    e->setMeasurement(obs);
                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave];
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(deltaMono);

                    e->pCamera = pFrame->mpCamera;
                    e->Xw = pMP->GetWorldPos().cast<double>();

                    optimizer.addEdge(e);

                    vpEdgesMono.push_back(e);
                    vnIndexEdgeMono.push_back(i);
                }
                else  // Stereo observation
                {
                    nInitialCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    Eigen::Matrix<double,3,1> obs;
                    const cv::KeyPoint &kpUn = pFrame->mvKeysUn[i];
                    const float &kp_ur = pFrame->mvuRight[i];
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    g2o::EdgeStereoSE3ProjectXYZOnlyPose* e = new g2o::EdgeStereoSE3ProjectXYZOnlyPose();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
                    e->setMeasurement(obs);
                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave];
                    Eigen::Matrix3d Info = Eigen::Matrix3d::Identity()*invSigma2;
                    e->setInformation(Info);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(deltaStereo);

                    e->fx = pFrame->fx;
                    e->fy = pFrame->fy;
                    e->cx = pFrame->cx;
                    e->cy = pFrame->cy;
                    e->bf = pFrame->mbf;
                    e->Xw = pMP->GetWorldPos().cast<double>();

                    optimizer.addEdge(e);

                    vpEdgesStereo.push_back(e);
                    vnIndexEdgeStereo.push_back(i);
                }
            }
            //SLAM with respect a rigid body
            else{
                cv::KeyPoint kpUn;

                if (i < pFrame->Nleft) {    //Left camera observation
                    kpUn = pFrame->mvKeys[i];

                    pFrame->mvbOutlier[i] = false;

                    Eigen::Matrix<double, 2, 1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 0, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        continue;
                    }
                    nInitialCorrespondences++;

                    ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose *e = new ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex *>(optimizer.vertex(0)));
                    e->setMeasurement(obs);
                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave];
                    e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);

                    g2o::RobustKernelHuber *rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(deltaMono);

                    e->pCamera = pFrame->mpCamera;
                    e->Xw = pMP->GetWorldPos().cast<double>();

                    optimizer.addEdge(e);

                    vpEdgesMono.push_back(e);
                    vnIndexEdgeMono.push_back(i);
                }
                else {
                    kpUn = pFrame->mvKeysRight[i - pFrame->Nleft];

                    Eigen::Matrix<double, 2, 1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 1, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        continue;
                    }
                    nInitialCorrespondences++;

                    pFrame->mvbOutlier[i] = false;

                    ORB_SLAM3::EdgeSE3ProjectXYZOnlyPoseToBody *e = new ORB_SLAM3::EdgeSE3ProjectXYZOnlyPoseToBody();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex *>(optimizer.vertex(0)));
                    e->setMeasurement(obs);
                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave];
                    e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);

                    g2o::RobustKernelHuber *rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(deltaMono);

                    e->pCamera = pFrame->mpCamera2;
                    e->Xw = pMP->GetWorldPos().cast<double>();

                    e->mTrl = g2o::SE3Quat(pFrame->GetRelativePoseTrl().unit_quaternion().cast<double>(), pFrame->GetRelativePoseTrl().translation().cast<double>());

                    optimizer.addEdge(e);

                    vpEdgesMono_FHR.push_back(e);
                    vnIndexEdgeRight.push_back(i);
                }
            }
        }
    }
    }

    int nGlobalMapCorrespondences = 0;
    if(hasGlobalMapObservations)
    {
        for(const GlobalMapObservation& observation : pPrior->observations)
        {
            if(!observation.IsFinite()) continue;
            const Eigen::Vector2d measurement =
                observation.pixel.cast<double>();
            if(observation.camera_index == 1 && pFrame->mpCamera2)
            {
                auto* edge = new ORB_SLAM3::EdgeSE3ProjectXYZOnlyPoseToBody();
                edge->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
                edge->setMeasurement(measurement);
                edge->setInformation(Eigen::Matrix2d::Identity() *
                                      observation.information_weight);
                auto* rk = new g2o::RobustKernelHuber;
                edge->setRobustKernel(rk);
                rk->setDelta(std::sqrt(5.991));
                edge->pCamera = pFrame->mpCamera2;
                edge->Xw = observation.world_point.cast<double>();
                const Sophus::SE3f trl = pFrame->GetRelativePoseTrl();
                edge->mTrl = g2o::SE3Quat(trl.unit_quaternion().cast<double>(),
                                         trl.translation().cast<double>());
                optimizer.addEdge(edge);
                vpEdgesGlobalRight.push_back(edge);
                ++nGlobalMapCorrespondences;
            }
            else if(observation.camera_index == 0 && pFrame->mpCamera)
            {
                auto* edge = new ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose();
                edge->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
                edge->setMeasurement(measurement);
                edge->setInformation(Eigen::Matrix2d::Identity() *
                                      observation.information_weight);
                auto* rk = new g2o::RobustKernelHuber;
                edge->setRobustKernel(rk);
                rk->setDelta(std::sqrt(5.991));
                edge->pCamera = pFrame->mpCamera;
                edge->Xw = observation.world_point.cast<double>();
                optimizer.addEdge(edge);
                vpEdgesGlobalMono.push_back(edge);
                ++nGlobalMapCorrespondences;
            }
        }
    }
    const double mapInformationScale = GlobalMapInformationScale(
        SumVisualInformation(vpEdgesMono) +
        SumVisualInformation(vpEdgesMono_FHR) +
        SumVisualInformation(vpEdgesStereo),
        SumVisualInformation(vpEdgesGlobalMono) +
        SumVisualInformation(vpEdgesGlobalRight));
    ScaleVisualInformation(vpEdgesGlobalMono, mapInformationScale);
    ScaleVisualInformation(vpEdgesGlobalRight, mapInformationScale);
    if(priorEdgeAdded && nGlobalMapCorrespondences > 0)
        *priorEdgeAdded = true;
    const bool hasGlobalConstraint = useGlobalPosePrior ||
        nGlobalMapCorrespondences > 0;
    const bool hasRelativeConstraint = relativePoseEdge != nullptr;
    const bool hasAuxiliaryConstraint = hasGlobalConstraint ||
        hasRelativeConstraint;
    if(nInitialCorrespondences<3 && !hasAuxiliaryConstraint)
        return 0;

    // We perform 4 optimizations, after each optimization we classify observation as inlier/outlier
    // At the next optimization, outliers are not included, but at the end they can be classified as inliers again.
    const float chi2Mono[4]={5.991,5.991,5.991,5.991};
    const float chi2Stereo[4]={7.815,7.815,7.815, 7.815};
    const int its[4]={10,10,10,10};    

    std::vector<g2o::OptimizableGraph::Edge*> diagnosticMapEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticLocalEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticOrdinarySlamPointEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticPersistentMapPointEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticPosePriorEdges;
    AppendDiagnosticEdges(vpEdgesGlobalMono, diagnosticMapEdges);
    AppendDiagnosticEdges(vpEdgesGlobalRight, diagnosticMapEdges);
    AppendDiagnosticEdges(vpEdgesMono, diagnosticLocalEdges);
    AppendDiagnosticEdges(vpEdgesMono_FHR, diagnosticLocalEdges);
    AppendDiagnosticEdges(vpEdgesStereo, diagnosticLocalEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesMono, vnIndexEdgeMono, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesMono_FHR, vnIndexEdgeRight, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesStereo, vnIndexEdgeStereo, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    if(globalPosePriorEdge)
        diagnosticPosePriorEdges.push_back(globalPosePriorEdge);
    if(relativePoseEdge)
        diagnosticPosePriorEdges.push_back(relativePoseEdge);
    const std::vector<g2o::OptimizableGraph::Vertex*> diagnosticStates =
        {vSE3};

    int nBad=0;
    for(size_t it=0; it<4; it++)
    {
        // Keep the optimized estimate between robustification rounds when an
        // absolute prior is active.  Resetting it to the unoptimized frame
        // pose on every round would repeatedly discard the prior correction.
        if(!hasAuxiliaryConstraint || it == 0)
        {
            Tcw = pFrame->GetPose();
            vSE3->setEstimate(g2o::SE3Quat(
                Tcw.unit_quaternion().cast<double>(),
                Tcw.translation().cast<double>()));
        }

        optimizer.initializeOptimization(0);
        if(captureTrackingFactors && it == 0)
            CaptureTrackingFactorDiagnostics(
                diagnosticMapEdges, diagnosticLocalEdges,
                diagnosticOrdinarySlamPointEdges,
                diagnosticPersistentMapPointEdges,
                diagnosticPosePriorEdges, {}, {}, {}, diagnosticStates, {},
                optimizer.jacobianWorkspace(), true,
                &pFrame->global_map_optimization);
        optimizer.optimize(its[it]);

        nBad=0;
        for(size_t i=0, iend=vpEdgesMono.size(); i<iend; i++)
        {
            ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose* e = vpEdgesMono[i];

            const size_t idx = vnIndexEdgeMono[i];

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();

            if(chi2>chi2Mono[it])
            {                
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1);
                nBad++;
            }
            else
            {
                pFrame->mvbOutlier[idx]=false;
                e->setLevel(0);
            }

            if(it==2)
                e->setRobustKernel(0);
        }

        for(size_t i=0, iend=vpEdgesMono_FHR.size(); i<iend; i++)
        {
            ORB_SLAM3::EdgeSE3ProjectXYZOnlyPoseToBody* e = vpEdgesMono_FHR[i];

            const size_t idx = vnIndexEdgeRight[i];

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();

            if(chi2>chi2Mono[it])
            {
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1);
                nBad++;
            }
            else
            {
                pFrame->mvbOutlier[idx]=false;
                e->setLevel(0);
            }

            if(it==2)
                e->setRobustKernel(0);
        }

        for(size_t i=0, iend=vpEdgesStereo.size(); i<iend; i++)
        {
            g2o::EdgeStereoSE3ProjectXYZOnlyPose* e = vpEdgesStereo[i];

            const size_t idx = vnIndexEdgeStereo[i];

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();

            if(chi2>chi2Stereo[it])
            {
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1);
                nBad++;
            }
            else
            {                
                e->setLevel(0);
                pFrame->mvbOutlier[idx]=false;
            }

            if(it==2)
                e->setRobustKernel(0);
        }

        // These fixed-map observations are not reclassified like local
        // edges. Keep their robust loss through the final iteration.

        if(optimizer.edges().size()<10)
            break;
    }
    if(captureTrackingFactors)
        CaptureTrackingFactorDiagnostics(
            diagnosticMapEdges, diagnosticLocalEdges,
            diagnosticOrdinarySlamPointEdges,
            diagnosticPersistentMapPointEdges,
            diagnosticPosePriorEdges, {}, {}, {}, diagnosticStates, {},
            optimizer.jacobianWorkspace(), false,
            &pFrame->global_map_optimization);

    // Recover optimized pose and return number of inliers
    g2o::VertexSE3Expmap* vSE3_recov = static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(0));
    g2o::SE3Quat SE3quat_recov = vSE3_recov->estimate();
    Sophus::SE3<float> pose(SE3quat_recov.rotation().cast<float>(),
            SE3quat_recov.translation().cast<float>());
    pFrame->SetPose(pose);

    // Do not publish a backend result that is measurably worse than the
    // externally verified map pose.  The map observations remain the source
    // of truth when stale local factors pull the estimate away.
    RestoreGlobalMapSeedIfWorsened(pFrame, pPrior);
    if(hasGlobalMapObservations)
        SynchronizeFrameImuStateWithMapPose(pFrame, pPrior);

    FinishGlobalMapOptimization(pFrame, pPrior, nGlobalMapCorrespondences,
                                duplicateSlamIndices, skippedLocalIndices);
    return nInitialCorrespondences + nGlobalMapCorrespondences - nBad;
}

void Optimizer::LocalBundleAdjustment(KeyFrame *pKF, std::atomic_bool* pbStopFlag, Map* pMap, int& num_fixedKF, int& num_OptKF, int& num_MPs, int& num_edges)
{
    // Local KeyFrames: First Breath Search from Current Keyframe
    list<KeyFrame*> lLocalKeyFrames;

    lLocalKeyFrames.push_back(pKF);
    pKF->mnBALocalForKF = pKF->mnId;
    Map* pCurrentMap = pKF->GetMap();

    vector<KeyFrame*> vNeighKFs = pKF->GetVectorCovisibleKeyFrames();
    sort(vNeighKFs.begin(), vNeighKFs.end(), KeyFrameIdLess);
    for(int i=0, iend=vNeighKFs.size(); i<iend; i++)
    {
        KeyFrame* pKFi = vNeighKFs[i];
        pKFi->mnBALocalForKF = pKF->mnId;
        if(!pKFi->isBad() && pKFi->GetMap() == pCurrentMap)
            lLocalKeyFrames.push_back(pKFi);
    }

    // Local MapPoints seen in Local KeyFrames
    num_fixedKF = 0;
    list<MapPoint*> lLocalMapPoints;
    set<MapPoint*> sNumObsMP;
    for(list<KeyFrame*>::iterator lit=lLocalKeyFrames.begin() , lend=lLocalKeyFrames.end(); lit!=lend; lit++)
    {
        KeyFrame* pKFi = *lit;
        if(pKFi->mnId==pMap->GetInitKFid())
        {
            num_fixedKF = 1;
        }
        vector<MapPoint*> vpMPs = pKFi->GetMapPointMatches();
        for(vector<MapPoint*>::iterator vit=vpMPs.begin(), vend=vpMPs.end(); vit!=vend; vit++)
        {
            MapPoint* pMP = *vit;
            if(pMP)
                if(!pMP->isBad() && pMP->GetMap() == pCurrentMap)
                {

                    if(pMP->mnBALocalForKF!=pKF->mnId)
                    {
                        lLocalMapPoints.push_back(pMP);
                        pMP->mnBALocalForKF=pKF->mnId;
                    }
                }
        }
    }
    lLocalMapPoints.sort(MapPointIdLess);

    // Fixed Keyframes. Keyframes that see Local MapPoints but that are not Local Keyframes
    list<KeyFrame*> lFixedCameras;
    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        const vector<OrderedObservation> observations =
            ObservationsByKeyFrameId((*lit)->GetObservations());
        for(vector<OrderedObservation>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if(pKFi->mnBALocalForKF!=pKF->mnId && pKFi->mnBAFixedForKF!=pKF->mnId )
            {                
                pKFi->mnBAFixedForKF=pKF->mnId;
                if(!pKFi->isBad() && pKFi->GetMap() == pCurrentMap)
                    lFixedCameras.push_back(pKFi);
            }
        }
    }
    lFixedCameras.sort(KeyFrameIdLess);
    num_fixedKF = lFixedCameras.size() + num_fixedKF;


    if(num_fixedKF == 0)
    {
        Verbose::PrintMess("LM-LBA: There are 0 fixed KF in the optimizations, LBA aborted", Verbose::VERBOSITY_NORMAL);
        return;
    }

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    g2o::BlockSolver_6_3::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();

    g2o::BlockSolver_6_3 * solver_ptr = new g2o::BlockSolver_6_3(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    if (pMap->IsInertial())
        solver->setUserLambdaInit(100.0);

    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(false);

    if(pbStopFlag)
        optimizer.setForceStopFlag(pbStopFlag);

    unsigned long maxKFid = 0;

    // DEBUG LBA
    pCurrentMap->msOptKFs.clear();
    pCurrentMap->msFixedKFs.clear();

    // Set Local KeyFrame vertices
    for(list<KeyFrame*>::iterator lit=lLocalKeyFrames.begin(), lend=lLocalKeyFrames.end(); lit!=lend; lit++)
    {
        KeyFrame* pKFi = *lit;
        g2o::VertexSE3Expmap * vSE3 = new g2o::VertexSE3Expmap();
        Sophus::SE3<float> Tcw = pKFi->GetPose();
        vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(), Tcw.translation().cast<double>()));
        vSE3->setId(pKFi->mnId);
        vSE3->setFixed(pKFi->mnId==pMap->GetInitKFid());
        optimizer.addVertex(vSE3);
        if(pKFi->mnId>maxKFid)
            maxKFid=pKFi->mnId;
        // DEBUG LBA
        pCurrentMap->msOptKFs.insert(pKFi->mnId);
    }
    num_OptKF = lLocalKeyFrames.size();

    // Set Fixed KeyFrame vertices
    for(list<KeyFrame*>::iterator lit=lFixedCameras.begin(), lend=lFixedCameras.end(); lit!=lend; lit++)
    {
        KeyFrame* pKFi = *lit;
        g2o::VertexSE3Expmap * vSE3 = new g2o::VertexSE3Expmap();
        Sophus::SE3<float> Tcw = pKFi->GetPose();
        vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(),Tcw.translation().cast<double>()));
        vSE3->setId(pKFi->mnId);
        vSE3->setFixed(true);
        optimizer.addVertex(vSE3);
        if(pKFi->mnId>maxKFid)
            maxKFid=pKFi->mnId;
        // DEBUG LBA
        pCurrentMap->msFixedKFs.insert(pKFi->mnId);
    }

    // Use stored 2D-3D measurements in BA, preserving their map/revision
    // binding. The pose prior remains a compatibility fallback only.
    vector<KeyFrame*> localKeyFrames(
        lLocalKeyFrames.begin(), lLocalKeyFrames.end());
    localKeyFrames.insert(localKeyFrames.end(), lFixedCameras.begin(), lFixedCameras.end());
    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        localKeyFrames, pCurrentMap, &globalPriors, &coordinateMapId);
    int nGlobalPosePriorEdges = 0;
    for(KeyFrame* pKFi : localKeyFrames)
    {
        g2o::VertexSE3Expmap* poseVertex =
            static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(pKFi->mnId));
        const int mapEdges = AddKeyFrameGlobalMapObservationEdges(
            optimizer, poseVertex, pKFi,
            FindKeyFrameGlobalPrior(globalPriors, pKFi), &jointMap);
        if(mapEdges > 0)
            nGlobalPosePriorEdges += mapEdges;
        else if(AddKeyFrameGlobalPosePriorEdge(
                    optimizer, poseVertex, pKFi, pCurrentMap,
                    coordinateRevision))
            ++nGlobalPosePriorEdges;
        else
            globalPriors.erase(pKFi);
    }

    // Set MapPoint vertices
    const int nExpectedSize = (lLocalKeyFrames.size()+lFixedCameras.size())*lLocalMapPoints.size();

    vector<ORB_SLAM3::EdgeSE3ProjectXYZ*> vpEdgesMono;
    vpEdgesMono.reserve(nExpectedSize);

    vector<ORB_SLAM3::EdgeSE3ProjectXYZToBody*> vpEdgesBody;
    vpEdgesBody.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFMono;
    vpEdgeKFMono.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFBody;
    vpEdgeKFBody.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeMono;
    vpMapPointEdgeMono.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeBody;
    vpMapPointEdgeBody.reserve(nExpectedSize);

    vector<g2o::EdgeStereoSE3ProjectXYZ*> vpEdgesStereo;
    vpEdgesStereo.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFStereo;
    vpEdgeKFStereo.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeStereo;
    vpMapPointEdgeStereo.reserve(nExpectedSize);

    const float thHuberMono = sqrt(5.991);
    const float thHuberStereo = sqrt(7.815);

    int nPoints = 0;

    int nEdges = 0;

    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        MapPoint* pMP = *lit;
        g2o::VertexSBAPointXYZ* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMP->GetWorldPos().cast<double>());
        int id = pMP->mnId+maxKFid+1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        if(pMP->IsPersistentMapPoint()) vPoint->setFixed(true);
        optimizer.addVertex(vPoint);
        nPoints++;

        const vector<OrderedObservation> observations =
            ObservationsByKeyFrameId(pMP->GetObservations());

        //Set edges
        for(vector<OrderedObservation>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if(!pKFi->isBad() && pKFi->GetMap() == pCurrentMap)
            {
                const int leftIndex = get<0>(mit->second);

                // Monocular observation
                if(leftIndex != -1 && pKFi->mvuRight[leftIndex]<0 &&
                   !IsGlobalMapObservationFeature(
                       globalPriors, pKFi, 0, leftIndex,
                       pKFi->mvKeysUn[leftIndex]))
                {
                    const cv::KeyPoint &kpUn = pKFi->mvKeysUn[leftIndex];
                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;

                    ORB_SLAM3::EdgeSE3ProjectXYZ* e = new ORB_SLAM3::EdgeSE3ProjectXYZ();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                    e->setMeasurement(obs);
                    const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    e->pCamera = pKFi->mpCamera;

                    optimizer.addEdge(e);
                    vpEdgesMono.push_back(e);
                    vpEdgeKFMono.push_back(pKFi);
                    vpMapPointEdgeMono.push_back(pMP);

                    nEdges++;
                }
                else if(leftIndex != -1 && pKFi->mvuRight[leftIndex]>=0 &&
                        !IsGlobalMapObservationFeature(
                            globalPriors, pKFi, 0, leftIndex,
                            pKFi->mvKeysUn[leftIndex]))// Stereo observation
                {
                    const cv::KeyPoint &kpUn = pKFi->mvKeysUn[leftIndex];
                    Eigen::Matrix<double,3,1> obs;
                    const float kp_ur = pKFi->mvuRight[get<0>(mit->second)];
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    g2o::EdgeStereoSE3ProjectXYZ* e = new g2o::EdgeStereoSE3ProjectXYZ();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                    e->setMeasurement(obs);
                    const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
                    Eigen::Matrix3d Info = Eigen::Matrix3d::Identity()*invSigma2;
                    e->setInformation(Info);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberStereo);

                    e->fx = pKFi->fx;
                    e->fy = pKFi->fy;
                    e->cx = pKFi->cx;
                    e->cy = pKFi->cy;
                    e->bf = pKFi->mbf;

                    optimizer.addEdge(e);
                    vpEdgesStereo.push_back(e);
                    vpEdgeKFStereo.push_back(pKFi);
                    vpMapPointEdgeStereo.push_back(pMP);

                    nEdges++;
                }

                if(pKFi->mpCamera2){
                    int rightIndex = get<1>(mit->second);

                    if(rightIndex != -1 ){
                        rightIndex -= pKFi->NLeft;
                        if(rightIndex < 0 || rightIndex >=
                           static_cast<int>(pKFi->mvKeysRight.size()) ||
                           IsGlobalMapObservationFeature(
                               globalPriors, pKFi, 1, rightIndex,
                               pKFi->mvKeysRight[rightIndex]))
                            continue;

                        Eigen::Matrix<double,2,1> obs;
                        cv::KeyPoint kp = pKFi->mvKeysRight[rightIndex];
                        obs << kp.pt.x, kp.pt.y;

                        ORB_SLAM3::EdgeSE3ProjectXYZToBody *e = new ORB_SLAM3::EdgeSE3ProjectXYZToBody();

                        e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                        e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                        e->setMeasurement(obs);
                        const float &invSigma2 = pKFi->mvInvLevelSigma2[kp.octave];
                        e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                        g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                        e->setRobustKernel(rk);
                        rk->setDelta(thHuberMono);

                        Sophus::SE3f Trl = pKFi-> GetRelativePoseTrl();
                        e->mTrl = g2o::SE3Quat(Trl.unit_quaternion().cast<double>(), Trl.translation().cast<double>());

                        e->pCamera = pKFi->mpCamera2;

                        optimizer.addEdge(e);
                        vpEdgesBody.push_back(e);
                        vpEdgeKFBody.push_back(pKFi);
                        vpMapPointEdgeBody.push_back(pMP);

                        nEdges++;
                    }
                }
            }
        }
    }
    num_edges = nEdges + nGlobalPosePriorEdges;

    PreImuMonocularScaleGauge preImuScaleGauge =
        CapturePreImuMonocularScaleGauge(optimizer,
            pMap->IsInertial() && !pMap->isImuInitialized() &&
            nGlobalPosePriorEdges == 0 && !vpEdgesMono.empty() &&
            vpEdgesStereo.empty() && vpEdgesBody.empty());

    if(pbStopFlag)
        if(pbStopFlag->load(std::memory_order_acquire))
            return;

    optimizer.initializeOptimization();
    optimizer.optimize(10);
    if(!RefineFixedMapReprojections(optimizer, 10)) return;

    vector<pair<KeyFrame*,MapPoint*> > vToErase;
    vToErase.reserve(vpEdgesMono.size()+vpEdgesBody.size()+vpEdgesStereo.size());

    // Check inlier observations       
    for(size_t i=0, iend=vpEdgesMono.size(); i<iend;i++)
    {
        ORB_SLAM3::EdgeSE3ProjectXYZ* e = vpEdgesMono[i];
        MapPoint* pMP = vpMapPointEdgeMono[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>5.991 || !e->isDepthPositive())
        {
            KeyFrame* pKFi = vpEdgeKFMono[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }

    for(size_t i=0, iend=vpEdgesBody.size(); i<iend;i++)
    {
        ORB_SLAM3::EdgeSE3ProjectXYZToBody* e = vpEdgesBody[i];
        MapPoint* pMP = vpMapPointEdgeBody[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>5.991 || !e->isDepthPositive())
        {
            KeyFrame* pKFi = vpEdgeKFBody[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }

    for(size_t i=0, iend=vpEdgesStereo.size(); i<iend;i++)
    {
        g2o::EdgeStereoSE3ProjectXYZ* e = vpEdgesStereo[i];
        MapPoint* pMP = vpMapPointEdgeStereo[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>7.815 || !e->isDepthPositive())
        {
            KeyFrame* pKFi = vpEdgeKFStereo[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }


    // Get Map Mutex
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
    {
        Verbose::PrintMess(
            "Local BA: Discarding result because the map coordinate frame changed",
            Verbose::VERBOSITY_NORMAL);
        return;
    }

    if(preImuScaleGauge.enabled)
    {
        std::string rejection;
        bool normalizationAccepted = false;
        if(pMap->isImuInitialized())
            rejection = "imu_initialized_during_visual_ba";
        else
            normalizationAccepted = NormalizePreImuMonocularScaleGauge(
                optimizer, &preImuScaleGauge, &rejection);
        TracePreImuMonocularScaleGauge(preImuScaleGauge, pKF, rejection);
        // All changes so far are private graph vertices. Reject before
        // erasing observations or installing any keyframe/point state.
        if(!normalizationAccepted) return;
    }

    if(!jointMap.Commit()) return;

    if(!vToErase.empty())
    {
        for(size_t i=0;i<vToErase.size();i++)
        {
            KeyFrame* pKFi = vToErase[i].first;
            MapPoint* pMPi = vToErase[i].second;
            pKFi->EraseMapPointMatch(pMPi);
            pMPi->EraseObservation(pKFi);
        }
    }

    // Recover optimized data
    //Keyframes
    for(list<KeyFrame*>::iterator lit=lLocalKeyFrames.begin(), lend=lLocalKeyFrames.end(); lit!=lend; lit++)
    {
        KeyFrame* pKFi = *lit;
        g2o::VertexSE3Expmap* vSE3 = static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(pKFi->mnId));
        g2o::SE3Quat SE3quat = vSE3->estimate();
        Sophus::SE3f Tiw(SE3quat.rotation().cast<float>(), SE3quat.translation().cast<float>());
        pKFi->SetPose(Tiw);
    }

    //Points
    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        MapPoint* pMP = *lit;
        g2o::VertexSBAPointXYZ* vPoint = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMP->mnId+maxKFid+1));
        pMP->SetWorldPos(vPoint->estimate().cast<float>());
        pMP->UpdateNormalAndDepth();
    }

    pMap->IncreaseChangeIndex();
}


void Optimizer::OptimizeEssentialGraph(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
                                       const LoopClosing::KeyFrameAndPose &NonCorrectedSim3,
                                       const LoopClosing::KeyFrameAndPose &CorrectedSim3,
                                       const map<KeyFrame *, set<KeyFrame *> > &LoopConnections, const bool &bFixScale)
{   
    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    optimizer.setVerbose(false);
    g2o::BlockSolverX::LinearSolverType * linearSolver =
           new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();
    g2o::BlockSolverX * solver_ptr= new g2o::BlockSolverX(linearSolver);
    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);

    solver->setUserLambdaInit(1e-16);
    optimizer.setAlgorithm(solver);

    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    const vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();

    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        vpKFs, pMap, &globalPriors, &coordinateMapId);
    const unsigned int nMaxKFid = pMap->GetMaxKFid();

    vector<g2o::Sim3,Eigen::aligned_allocator<g2o::Sim3> > vScw(nMaxKFid+1);
    vector<g2o::Sim3,Eigen::aligned_allocator<g2o::Sim3> > vCorrectedSwc(nMaxKFid+1);
    vector<g2o::VertexSim3Expmap*> vpVertices(nMaxKFid+1);

    vector<Eigen::Vector3d> vZvectors(nMaxKFid+1); // For debugging
    Eigen::Vector3d z_vec;
    z_vec << 0.0, 0.0, 1.0;

    const int minFeat = 100;

    // Set KeyFrame vertices
    for(size_t i=0, iend=vpKFs.size(); i<iend;i++)
    {
        KeyFrame* pKF = vpKFs[i];
        if(pKF->isBad())
            continue;
        g2o::VertexSim3Expmap* VSim3 = new g2o::VertexSim3Expmap();

        const int nIDi = pKF->mnId;

        LoopClosing::KeyFrameAndPose::const_iterator it = CorrectedSim3.find(pKF);

        if(it!=CorrectedSim3.end())
        {
            vScw[nIDi] = it->second;
            VSim3->setEstimate(it->second);
        }
        else
        {
            Sophus::SE3d Tcw = pKF->GetPose().cast<double>();
            g2o::Sim3 Siw(Tcw.unit_quaternion(),Tcw.translation(),1.0);
            vScw[nIDi] = Siw;
            VSim3->setEstimate(Siw);
        }

        // Defer the gauge anchor until the absolute edges have actually been
        // accepted by g2o. A stored prior alone is not an active constraint.
        VSim3->setFixed(false);

        VSim3->setId(nIDi);
        VSim3->setMarginalized(false);
        VSim3->_fix_scale = bFixScale;

        optimizer.addVertex(VSim3);
        vZvectors[nIDi]=vScw[nIDi].rotation()*z_vec; // For debugging

        vpVertices[nIDi]=VSim3;
    }

    int nGlobalPosePriorEdges = 0;
    for(KeyFrame* pKF : vpKFs)
    {
        if(!pKF || pKF->isBad()) continue;
        const auto it = globalPriors.find(pKF);
        if(it != globalPriors.end() && AddEssentialGlobalPosePrior(
               optimizer, vpVertices[pKF->mnId], &it->second, pKF, &jointMap))
            ++nGlobalPosePriorEdges;
    }
    if(nGlobalPosePriorEdges == 0 || jointMap.HasRelations())
    {
        g2o::OptimizableGraph::Vertex* origin =
            optimizer.vertex(pMap->GetInitKFid());
        if(origin)
            origin->setFixed(true);
    }


    set<pair<long unsigned int,long unsigned int> > sInsertedEdges;

    const Eigen::Matrix<double,7,7> matLambda = Eigen::Matrix<double,7,7>::Identity();

    // Set Loop edges
    int count_loop = 0;
    for(map<KeyFrame *, set<KeyFrame *> >::const_iterator mit = LoopConnections.begin(), mend=LoopConnections.end(); mit!=mend; mit++)
    {
        KeyFrame* pKF = mit->first;
        const long unsigned int nIDi = pKF->mnId;
        const set<KeyFrame*> &spConnections = mit->second;
        const g2o::Sim3 Siw = vScw[nIDi];
        const g2o::Sim3 Swi = Siw.inverse();

        for(set<KeyFrame*>::const_iterator sit=spConnections.begin(), send=spConnections.end(); sit!=send; sit++)
        {
            const long unsigned int nIDj = (*sit)->mnId;
            if((nIDi!=pCurKF->mnId || nIDj!=pLoopKF->mnId) && pKF->GetWeight(*sit)<minFeat)
                continue;

            const g2o::Sim3 Sjw = vScw[nIDj];
            const g2o::Sim3 Sji = Sjw * Swi;

            g2o::EdgeSim3* e = new g2o::EdgeSim3();
            e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
            e->setMeasurement(Sji);

            e->information() = matLambda;

            optimizer.addEdge(e);
            count_loop++;
            sInsertedEdges.insert(make_pair(min(nIDi,nIDj),max(nIDi,nIDj)));
        }
    }

    // Set normal edges
    for(size_t i=0, iend=vpKFs.size(); i<iend; i++)
    {
        KeyFrame* pKF = vpKFs[i];

        const int nIDi = pKF->mnId;

        g2o::Sim3 Swi;

        LoopClosing::KeyFrameAndPose::const_iterator iti = NonCorrectedSim3.find(pKF);

        if(iti!=NonCorrectedSim3.end())
            Swi = (iti->second).inverse();
        else
            Swi = vScw[nIDi].inverse();

        KeyFrame* pParentKF = pKF->GetParent();

        // Spanning tree edge
        if(pParentKF)
        {
            int nIDj = pParentKF->mnId;

            g2o::Sim3 Sjw;

            LoopClosing::KeyFrameAndPose::const_iterator itj = NonCorrectedSim3.find(pParentKF);

            if(itj!=NonCorrectedSim3.end())
                Sjw = itj->second;
            else
                Sjw = vScw[nIDj];

            g2o::Sim3 Sji = Sjw * Swi;

            g2o::EdgeSim3* e = new g2o::EdgeSim3();
            e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
            e->setMeasurement(Sji);
            e->information() = matLambda;
            optimizer.addEdge(e);
        }

        // Loop edges
        const set<KeyFrame*> sLoopEdges = pKF->GetLoopEdges();
        for(set<KeyFrame*>::const_iterator sit=sLoopEdges.begin(), send=sLoopEdges.end(); sit!=send; sit++)
        {
            KeyFrame* pLKF = *sit;
            if(pLKF->mnId<pKF->mnId)
            {
                g2o::Sim3 Slw;

                LoopClosing::KeyFrameAndPose::const_iterator itl = NonCorrectedSim3.find(pLKF);

                if(itl!=NonCorrectedSim3.end())
                    Slw = itl->second;
                else
                    Slw = vScw[pLKF->mnId];

                g2o::Sim3 Sli = Slw * Swi;
                g2o::EdgeSim3* el = new g2o::EdgeSim3();
                el->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pLKF->mnId)));
                el->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                el->setMeasurement(Sli);
                el->information() = matLambda;
                optimizer.addEdge(el);
            }
        }

        // Covisibility graph edges
        const vector<KeyFrame*> vpConnectedKFs = pKF->GetCovisiblesByWeight(minFeat);
        for(vector<KeyFrame*>::const_iterator vit=vpConnectedKFs.begin(); vit!=vpConnectedKFs.end(); vit++)
        {
            KeyFrame* pKFn = *vit;
            if(pKFn && pKFn!=pParentKF && !pKF->hasChild(pKFn) /*&& !sLoopEdges.count(pKFn)*/)
            {
                if(!pKFn->isBad() && pKFn->mnId<pKF->mnId)
                {
                    if(sInsertedEdges.count(make_pair(min(pKF->mnId,pKFn->mnId),max(pKF->mnId,pKFn->mnId))))
                        continue;

                    g2o::Sim3 Snw;

                    LoopClosing::KeyFrameAndPose::const_iterator itn = NonCorrectedSim3.find(pKFn);

                    if(itn!=NonCorrectedSim3.end())
                        Snw = itn->second;
                    else
                        Snw = vScw[pKFn->mnId];

                    g2o::Sim3 Sni = Snw * Swi;

                    g2o::EdgeSim3* en = new g2o::EdgeSim3();
                    en->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFn->mnId)));
                    en->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                    en->setMeasurement(Sni);
                    en->information() = matLambda;
                    optimizer.addEdge(en);
                }
            }
        }

        // Inertial edges if inertial
        if(pKF->bImu && pKF->mPrevKF)
        {
            g2o::Sim3 Spw;
            LoopClosing::KeyFrameAndPose::const_iterator itp = NonCorrectedSim3.find(pKF->mPrevKF);
            if(itp!=NonCorrectedSim3.end())
                Spw = itp->second;
            else
                Spw = vScw[pKF->mPrevKF->mnId];

            g2o::Sim3 Spi = Spw * Swi;
            g2o::EdgeSim3* ep = new g2o::EdgeSim3();
            ep->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mPrevKF->mnId)));
            ep->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
            ep->setMeasurement(Spi);
            ep->information() = matLambda;
            optimizer.addEdge(ep);
        }
    }


    optimizer.initializeOptimization();
    optimizer.computeActiveErrors();
    optimizer.optimize(20);
    if(!RefineFixedMapReprojections(optimizer, 20)) return;
    optimizer.computeActiveErrors();
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
        return;

    if(!jointMap.Commit()) return;

    // SE3 Pose Recovering. Sim3:[sR t;0 1] -> SE3:[R t/s;0 1]
    for(size_t i=0;i<vpKFs.size();i++)
    {
        KeyFrame* pKFi = vpKFs[i];

        const int nIDi = pKFi->mnId;

        g2o::VertexSim3Expmap* VSim3 = static_cast<g2o::VertexSim3Expmap*>(optimizer.vertex(nIDi));
        g2o::Sim3 CorrectedSiw =  VSim3->estimate();
        vCorrectedSwc[nIDi]=CorrectedSiw.inverse();
        double s = CorrectedSiw.scale();

        Sophus::SE3f Tiw(CorrectedSiw.rotation().cast<float>(), CorrectedSiw.translation().cast<float>() / s);
        pKFi->SetPose(Tiw);
    }

    // Correct points. Transform to "non-optimized" reference keyframe pose and transform back with optimized pose
    for(size_t i=0, iend=vpMPs.size(); i<iend; i++)
    {
        MapPoint* pMP = vpMPs[i];

        if(pMP->isBad())
            continue;

        int nIDr;
        if(pMP->mnCorrectedByKF==pCurKF->mnId)
        {
            nIDr = pMP->mnCorrectedReference;
        }
        else
        {
            KeyFrame* pRefKF = pMP->GetReferenceKeyFrame();
            nIDr = pRefKF->mnId;
        }


        g2o::Sim3 Srw = vScw[nIDr];
        g2o::Sim3 correctedSwr = vCorrectedSwc[nIDr];

        Eigen::Matrix<double,3,1> eigP3Dw = pMP->GetWorldPos().cast<double>();
        Eigen::Matrix<double,3,1> eigCorrectedP3Dw = correctedSwr.map(Srw.map(eigP3Dw));
        pMP->SetWorldPos(eigCorrectedP3Dw.cast<float>());

        pMP->UpdateNormalAndDepth();
    }

    // TODO Check this changeindex
    pMap->IncreaseChangeIndex();
    // Coordinate installation and generation publication must be atomic with
    // respect to tracking and external snapshot readers.
    pMap->InformCoordinateRevision();
}

void Optimizer::OptimizeEssentialGraph(KeyFrame* pCurKF, vector<KeyFrame*> &vpFixedKFs, vector<KeyFrame*> &vpFixedCorrectedKFs,
                                       vector<KeyFrame*> &vpNonFixedKFs, vector<MapPoint*> &vpNonCorrectedMPs)
{
    Verbose::PrintMess("Opt_Essential: There are " + to_string(vpFixedKFs.size()) + " KFs fixed in the merged map", Verbose::VERBOSITY_DEBUG);
    Verbose::PrintMess("Opt_Essential: There are " + to_string(vpFixedCorrectedKFs.size()) + " KFs fixed in the old map", Verbose::VERBOSITY_DEBUG);
    Verbose::PrintMess("Opt_Essential: There are " + to_string(vpNonFixedKFs.size()) + " KFs non-fixed in the merged map", Verbose::VERBOSITY_DEBUG);
    Verbose::PrintMess("Opt_Essential: There are " + to_string(vpNonCorrectedMPs.size()) + " MPs non-corrected in the merged map", Verbose::VERBOSITY_DEBUG);

    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    optimizer.setVerbose(false);
    g2o::BlockSolverX::LinearSolverType * linearSolver =
           new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();
    g2o::BlockSolverX * solver_ptr= new g2o::BlockSolverX(linearSolver);
    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);

    solver->setUserLambdaInit(1e-16);
    optimizer.setAlgorithm(solver);

    Map* pMap = pCurKF->GetMap();
    vector<KeyFrame*> priorKeyFrames;
    priorKeyFrames.reserve(vpFixedKFs.size() +
                           vpFixedCorrectedKFs.size() +
                           vpNonFixedKFs.size());
    priorKeyFrames.insert(priorKeyFrames.end(),
                          vpFixedKFs.begin(), vpFixedKFs.end());
    priorKeyFrames.insert(priorKeyFrames.end(),
                          vpFixedCorrectedKFs.begin(),
                          vpFixedCorrectedKFs.end());
    priorKeyFrames.insert(priorKeyFrames.end(),
                          vpNonFixedKFs.begin(), vpNonFixedKFs.end());
    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        priorKeyFrames, pMap, &globalPriors, &coordinateMapId);
    const unsigned int nMaxKFid = pMap->GetMaxKFid();

    vector<g2o::Sim3,Eigen::aligned_allocator<g2o::Sim3> > vScw(nMaxKFid+1);
    vector<g2o::Sim3,Eigen::aligned_allocator<g2o::Sim3> > vCorrectedSwc(nMaxKFid+1);
    vector<g2o::VertexSim3Expmap*> vpVertices(nMaxKFid+1);

    vector<bool> vpGoodPose(nMaxKFid+1);
    vector<bool> vpBadPose(nMaxKFid+1);

    const int minFeat = 100;

    for(KeyFrame* pKFi : vpFixedKFs)
    {
        if(pKFi->isBad())
            continue;

        g2o::VertexSim3Expmap* VSim3 = new g2o::VertexSim3Expmap();

        const int nIDi = pKFi->mnId;

        Sophus::SE3d Tcw = pKFi->GetPose().cast<double>();
        g2o::Sim3 Siw(Tcw.unit_quaternion(),Tcw.translation(),1.0);

        vCorrectedSwc[nIDi]=Siw.inverse();
        VSim3->setEstimate(Siw);

        VSim3->setFixed(true);

        VSim3->setId(nIDi);
        VSim3->setMarginalized(false);
        VSim3->_fix_scale = true;

        optimizer.addVertex(VSim3);

        vpVertices[nIDi]=VSim3;

        vpGoodPose[nIDi] = true;
        vpBadPose[nIDi] = false;
    }
    Verbose::PrintMess("Opt_Essential: vpFixedKFs loaded", Verbose::VERBOSITY_DEBUG);

    set<unsigned long> sIdKF;
    for(KeyFrame* pKFi : vpFixedCorrectedKFs)
    {
        if(pKFi->isBad())
            continue;

        g2o::VertexSim3Expmap* VSim3 = new g2o::VertexSim3Expmap();

        const int nIDi = pKFi->mnId;

        Sophus::SE3d Tcw = pKFi->GetPose().cast<double>();
        g2o::Sim3 Siw(Tcw.unit_quaternion(),Tcw.translation(),1.0);

        vCorrectedSwc[nIDi]=Siw.inverse();
        VSim3->setEstimate(Siw);

        Sophus::SE3d Tcw_bef = pKFi->mTcwBefMerge.cast<double>();
        vScw[nIDi] = g2o::Sim3(Tcw_bef.unit_quaternion(),Tcw_bef.translation(),1.0);

        VSim3->setFixed(true);

        VSim3->setId(nIDi);
        VSim3->setMarginalized(false);

        optimizer.addVertex(VSim3);

        vpVertices[nIDi]=VSim3;

        sIdKF.insert(nIDi);

        vpGoodPose[nIDi] = true;
        vpBadPose[nIDi] = true;
    }

    for(KeyFrame* pKFi : vpNonFixedKFs)
    {
        if(pKFi->isBad())
            continue;

        const int nIDi = pKFi->mnId;

        if(sIdKF.count(nIDi)) // It has already added in the corrected merge KFs
            continue;

        g2o::VertexSim3Expmap* VSim3 = new g2o::VertexSim3Expmap();

        Sophus::SE3d Tcw = pKFi->GetPose().cast<double>();
        g2o::Sim3 Siw(Tcw.unit_quaternion(),Tcw.translation(),1.0);

        vScw[nIDi] = Siw;
        VSim3->setEstimate(Siw);

        VSim3->setFixed(false);

        VSim3->setId(nIDi);
        VSim3->setMarginalized(false);

        optimizer.addVertex(VSim3);

        vpVertices[nIDi]=VSim3;

        sIdKF.insert(nIDi);

        vpGoodPose[nIDi] = false;
        vpBadPose[nIDi] = true;
    }

    vector<KeyFrame*> vpKFs;
    vpKFs.reserve(vpFixedKFs.size() + vpFixedCorrectedKFs.size() + vpNonFixedKFs.size());
    vpKFs.insert(vpKFs.end(),vpFixedKFs.begin(),vpFixedKFs.end());
    vpKFs.insert(vpKFs.end(),vpFixedCorrectedKFs.begin(),vpFixedCorrectedKFs.end());
    vpKFs.insert(vpKFs.end(),vpNonFixedKFs.begin(),vpNonFixedKFs.end());
    set<KeyFrame*> spKFs(vpKFs.begin(), vpKFs.end());

    // Fixed merge-window vertices define the weld.  Absolute map
    // observations constrain only the movable vertices, so those fixed
    // vertices keep their existing role.
    for(KeyFrame* pKF : vpNonFixedKFs)
    {
        if(!pKF || pKF->isBad()) continue;
        const auto it = globalPriors.find(pKF);
        if(it != globalPriors.end())
            AddEssentialGlobalPosePrior(
                optimizer, vpVertices[pKF->mnId], &it->second, pKF, &jointMap);
    }

    const Eigen::Matrix<double,7,7> matLambda = Eigen::Matrix<double,7,7>::Identity();

    for(KeyFrame* pKFi : vpKFs)
    {
        int num_connections = 0;
        const int nIDi = pKFi->mnId;

        g2o::Sim3 correctedSwi;
        g2o::Sim3 Swi;

        if(vpGoodPose[nIDi])
            correctedSwi = vCorrectedSwc[nIDi];
        if(vpBadPose[nIDi])
            Swi = vScw[nIDi].inverse();

        KeyFrame* pParentKFi = pKFi->GetParent();

        // Spanning tree edge
        if(pParentKFi && spKFs.find(pParentKFi) != spKFs.end())
        {
            int nIDj = pParentKFi->mnId;

            g2o::Sim3 Sjw;
            bool bHasRelation = false;

            if(vpGoodPose[nIDi] && vpGoodPose[nIDj])
            {
                Sjw = vCorrectedSwc[nIDj].inverse();
                bHasRelation = true;
            }
            else if(vpBadPose[nIDi] && vpBadPose[nIDj])
            {
                Sjw = vScw[nIDj];
                bHasRelation = true;
            }

            if(bHasRelation)
            {
                g2o::Sim3 Sji = Sjw * Swi;

                g2o::EdgeSim3* e = new g2o::EdgeSim3();
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                e->setMeasurement(Sji);

                e->information() = matLambda;
                optimizer.addEdge(e);
                num_connections++;
            }

        }

        // Loop edges
        const set<KeyFrame*> sLoopEdges = pKFi->GetLoopEdges();
        for(set<KeyFrame*>::const_iterator sit=sLoopEdges.begin(), send=sLoopEdges.end(); sit!=send; sit++)
        {
            KeyFrame* pLKF = *sit;
            if(spKFs.find(pLKF) != spKFs.end() && pLKF->mnId<pKFi->mnId)
            {
                g2o::Sim3 Slw;
                bool bHasRelation = false;

                if(vpGoodPose[nIDi] && vpGoodPose[pLKF->mnId])
                {
                    Slw = vCorrectedSwc[pLKF->mnId].inverse();
                    bHasRelation = true;
                }
                else if(vpBadPose[nIDi] && vpBadPose[pLKF->mnId])
                {
                    Slw = vScw[pLKF->mnId];
                    bHasRelation = true;
                }


                if(bHasRelation)
                {
                    g2o::Sim3 Sli = Slw * Swi;
                    g2o::EdgeSim3* el = new g2o::EdgeSim3();
                    el->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pLKF->mnId)));
                    el->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                    el->setMeasurement(Sli);
                    el->information() = matLambda;
                    optimizer.addEdge(el);
                    num_connections++;
                }
            }
        }

        // Covisibility graph edges
        const vector<KeyFrame*> vpConnectedKFs = pKFi->GetCovisiblesByWeight(minFeat);
        for(vector<KeyFrame*>::const_iterator vit=vpConnectedKFs.begin(); vit!=vpConnectedKFs.end(); vit++)
        {
            KeyFrame* pKFn = *vit;
            if(pKFn && pKFn!=pParentKFi && !pKFi->hasChild(pKFn) && !sLoopEdges.count(pKFn) && spKFs.find(pKFn) != spKFs.end())
            {
                if(!pKFn->isBad() && pKFn->mnId<pKFi->mnId)
                {

                    g2o::Sim3 Snw =  vScw[pKFn->mnId];
                    bool bHasRelation = false;

                    if(vpGoodPose[nIDi] && vpGoodPose[pKFn->mnId])
                    {
                        Snw = vCorrectedSwc[pKFn->mnId].inverse();
                        bHasRelation = true;
                    }
                    else if(vpBadPose[nIDi] && vpBadPose[pKFn->mnId])
                    {
                        Snw = vScw[pKFn->mnId];
                        bHasRelation = true;
                    }

                    if(bHasRelation)
                    {
                        g2o::Sim3 Sni = Snw * Swi;

                        g2o::EdgeSim3* en = new g2o::EdgeSim3();
                        en->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFn->mnId)));
                        en->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                        en->setMeasurement(Sni);
                        en->information() = matLambda;
                        optimizer.addEdge(en);
                        num_connections++;
                    }
                }
            }
        }

        if(num_connections == 0 )
        {
            Verbose::PrintMess("Opt_Essential: KF " + to_string(pKFi->mnId) + " has 0 connections", Verbose::VERBOSITY_DEBUG);
        }
    }

    // Optimize!
    optimizer.initializeOptimization();
    optimizer.optimize(20);
    if(!RefineFixedMapReprojections(optimizer, 20)) return;

    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
        return;

    if(!jointMap.Commit()) return;

    // SE3 Pose Recovering. Sim3:[sR t;0 1] -> SE3:[R t/s;0 1]
    for(KeyFrame* pKFi : vpNonFixedKFs)
    {
        if(pKFi->isBad())
            continue;

        const int nIDi = pKFi->mnId;

        g2o::VertexSim3Expmap* VSim3 = static_cast<g2o::VertexSim3Expmap*>(optimizer.vertex(nIDi));
        g2o::Sim3 CorrectedSiw =  VSim3->estimate();
        vCorrectedSwc[nIDi]=CorrectedSiw.inverse();
        double s = CorrectedSiw.scale();
        Sophus::SE3d Tiw(CorrectedSiw.rotation(),CorrectedSiw.translation() / s);

        pKFi->mTcwBefMerge = pKFi->GetPose();
        pKFi->mTwcBefMerge = pKFi->GetPoseInverse();
        pKFi->SetPose(Tiw.cast<float>());
    }

    // Correct points. Transform to "non-optimized" reference keyframe pose and transform back with optimized pose
    for(MapPoint* pMPi : vpNonCorrectedMPs)
    {
        if(pMPi->isBad())
            continue;

        KeyFrame* pRefKF = pMPi->GetReferenceKeyFrame();
        while(pRefKF->isBad())
        {
            if(!pRefKF)
            {
                Verbose::PrintMess("MP " + to_string(pMPi->mnId) + " without a valid reference KF", Verbose::VERBOSITY_DEBUG);
                break;
            }

            pMPi->EraseObservation(pRefKF);
            pRefKF = pMPi->GetReferenceKeyFrame();
        }

        if(vpBadPose[pRefKF->mnId])
        {
            Sophus::SE3f TNonCorrectedwr = pRefKF->mTwcBefMerge;
            Sophus::SE3f Twr = pRefKF->GetPoseInverse();

            Eigen::Vector3f eigCorrectedP3Dw = Twr * TNonCorrectedwr.inverse() * pMPi->GetWorldPos();
            pMPi->SetWorldPos(eigCorrectedP3Dw);

            pMPi->UpdateNormalAndDepth();
        }
        else
        {
            cout << "ERROR: MapPoint has a reference KF from another map" << endl;
        }

    }
    pMap->IncreaseChangeIndex();
    // This overload installs the remaining map after a merge.  Publish that
    // coordinate generation before releasing the map-update lock.
    pMap->InformCoordinateRevision();
}

int Optimizer::OptimizeSim3(KeyFrame *pKF1, KeyFrame *pKF2, vector<MapPoint *> &vpMatches1, g2o::Sim3 &g2oS12, const float th2,
                            const bool bFixScale, Eigen::Matrix<double,7,7> &mAcumHessian, const bool bAllPoints)
{
    g2o::SparseOptimizer optimizer;
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverDense<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    optimizer.setAlgorithm(solver);

    // Camera poses
    const Eigen::Matrix3f R1w = pKF1->GetRotation();
    const Eigen::Vector3f t1w = pKF1->GetTranslation();
    const Eigen::Matrix3f R2w = pKF2->GetRotation();
    const Eigen::Vector3f t2w = pKF2->GetTranslation();

    // Set Sim3 vertex
    ORB_SLAM3::VertexSim3Expmap * vSim3 = new ORB_SLAM3::VertexSim3Expmap();
    vSim3->_fix_scale=bFixScale;
    vSim3->setEstimate(g2oS12);
    vSim3->setId(0);
    vSim3->setFixed(false);
    vSim3->pCamera1 = pKF1->mpCamera;
    vSim3->pCamera2 = pKF2->mpCamera;
    optimizer.addVertex(vSim3);

    // Set MapPoint vertices
    const int N = vpMatches1.size();
    const vector<MapPoint*> vpMapPoints1 = pKF1->GetMapPointMatches();
    vector<ORB_SLAM3::EdgeSim3ProjectXYZ*> vpEdges12;
    vector<ORB_SLAM3::EdgeInverseSim3ProjectXYZ*> vpEdges21;
    vector<size_t> vnIndexEdge;
    vector<bool> vbIsInKF2;

    vnIndexEdge.reserve(2*N);
    vpEdges12.reserve(2*N);
    vpEdges21.reserve(2*N);
    vbIsInKF2.reserve(2*N);

    const float deltaHuber = sqrt(th2);

    int nCorrespondences = 0;
    int nBadMPs = 0;
    int nInKF2 = 0;
    int nOutKF2 = 0;
    int nMatchWithoutMP = 0;

    vector<int> vIdsOnlyInKF2;

    for(int i=0; i<N; i++)
    {
        if(!vpMatches1[i])
            continue;

        MapPoint* pMP1 = vpMapPoints1[i];
        MapPoint* pMP2 = vpMatches1[i];

        const int id1 = 2*i+1;
        const int id2 = 2*(i+1);

        const int i2 = get<0>(pMP2->GetIndexInKeyFrame(pKF2));

        Eigen::Vector3f P3D1c;
        Eigen::Vector3f P3D2c;

        if(pMP1 && pMP2)
        {
            if(!pMP1->isBad() && !pMP2->isBad())
            {
                g2o::VertexSBAPointXYZ* vPoint1 = new g2o::VertexSBAPointXYZ();
                Eigen::Vector3f P3D1w = pMP1->GetWorldPos();
                P3D1c = R1w*P3D1w + t1w;
                vPoint1->setEstimate(P3D1c.cast<double>());
                vPoint1->setId(id1);
                vPoint1->setFixed(true);
                optimizer.addVertex(vPoint1);

                g2o::VertexSBAPointXYZ* vPoint2 = new g2o::VertexSBAPointXYZ();
                Eigen::Vector3f P3D2w = pMP2->GetWorldPos();
                P3D2c = R2w*P3D2w + t2w;
                vPoint2->setEstimate(P3D2c.cast<double>());
                vPoint2->setId(id2);
                vPoint2->setFixed(true);
                optimizer.addVertex(vPoint2);
            }
            else
            {
                nBadMPs++;
                continue;
            }
        }
        else
        {
            nMatchWithoutMP++;

            //TODO The 3D position in KF1 doesn't exist
            if(!pMP2->isBad())
            {
                g2o::VertexSBAPointXYZ* vPoint2 = new g2o::VertexSBAPointXYZ();
                Eigen::Vector3f P3D2w = pMP2->GetWorldPos();
                P3D2c = R2w*P3D2w + t2w;
                vPoint2->setEstimate(P3D2c.cast<double>());
                vPoint2->setId(id2);
                vPoint2->setFixed(true);
                optimizer.addVertex(vPoint2);

                vIdsOnlyInKF2.push_back(id2);
            }
            continue;
        }

        if(i2<0 && !bAllPoints)
        {
            Verbose::PrintMess("    Remove point -> i2: " + to_string(i2) + "; bAllPoints: " + to_string(bAllPoints), Verbose::VERBOSITY_DEBUG);
            continue;
        }

        if(P3D2c(2) < 0)
        {
            Verbose::PrintMess("Sim3: Z coordinate is negative", Verbose::VERBOSITY_DEBUG);
            continue;
        }

        nCorrespondences++;

        // Set edge x1 = S12*X2
        Eigen::Matrix<double,2,1> obs1;
        const cv::KeyPoint &kpUn1 = pKF1->mvKeysUn[i];
        obs1 << kpUn1.pt.x, kpUn1.pt.y;

        ORB_SLAM3::EdgeSim3ProjectXYZ* e12 = new ORB_SLAM3::EdgeSim3ProjectXYZ();

        e12->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id2)));
        e12->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
        e12->setMeasurement(obs1);
        const float &invSigmaSquare1 = pKF1->mvInvLevelSigma2[kpUn1.octave];
        e12->setInformation(Eigen::Matrix2d::Identity()*invSigmaSquare1);

        g2o::RobustKernelHuber* rk1 = new g2o::RobustKernelHuber;
        e12->setRobustKernel(rk1);
        rk1->setDelta(deltaHuber);
        optimizer.addEdge(e12);

        // Set edge x2 = S21*X1
        Eigen::Matrix<double,2,1> obs2;
        cv::KeyPoint kpUn2;
        bool inKF2;
        if(i2 >= 0)
        {
            kpUn2 = pKF2->mvKeysUn[i2];
            obs2 << kpUn2.pt.x, kpUn2.pt.y;
            inKF2 = true;

            nInKF2++;
        }
        else
        {
            float invz = 1/P3D2c(2);
            float x = P3D2c(0)*invz;
            float y = P3D2c(1)*invz;

            obs2 << x, y;
            kpUn2 = cv::KeyPoint(cv::Point2f(x, y), pMP2->mnTrackScaleLevel);

            inKF2 = false;
            nOutKF2++;
        }

        ORB_SLAM3::EdgeInverseSim3ProjectXYZ* e21 = new ORB_SLAM3::EdgeInverseSim3ProjectXYZ();

        e21->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id1)));
        e21->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
        e21->setMeasurement(obs2);
        float invSigmaSquare2 = pKF2->mvInvLevelSigma2[kpUn2.octave];
        e21->setInformation(Eigen::Matrix2d::Identity()*invSigmaSquare2);

        g2o::RobustKernelHuber* rk2 = new g2o::RobustKernelHuber;
        e21->setRobustKernel(rk2);
        rk2->setDelta(deltaHuber);
        optimizer.addEdge(e21);

        vpEdges12.push_back(e12);
        vpEdges21.push_back(e21);
        vnIndexEdge.push_back(i);

        vbIsInKF2.push_back(inKF2);
    }

    // Optimize!
    optimizer.initializeOptimization();
    optimizer.optimize(5);

    // Check inliers
    int nBad=0;
    int nBadOutKF2 = 0;
    for(size_t i=0; i<vpEdges12.size();i++)
    {
        ORB_SLAM3::EdgeSim3ProjectXYZ* e12 = vpEdges12[i];
        ORB_SLAM3::EdgeInverseSim3ProjectXYZ* e21 = vpEdges21[i];
        if(!e12 || !e21)
            continue;

        if(e12->chi2()>th2 || e21->chi2()>th2)
        {
            size_t idx = vnIndexEdge[i];
            vpMatches1[idx]=static_cast<MapPoint*>(NULL);
            optimizer.removeEdge(e12);
            optimizer.removeEdge(e21);
            vpEdges12[i]=static_cast<ORB_SLAM3::EdgeSim3ProjectXYZ*>(NULL);
            vpEdges21[i]=static_cast<ORB_SLAM3::EdgeInverseSim3ProjectXYZ*>(NULL);
            nBad++;

            if(!vbIsInKF2[i])
            {
                nBadOutKF2++;
            }
            continue;
        }

        //Check if remove the robust adjustment improve the result
        e12->setRobustKernel(0);
        e21->setRobustKernel(0);
    }

    int nMoreIterations;
    if(nBad>0)
        nMoreIterations=10;
    else
        nMoreIterations=5;

    if(nCorrespondences-nBad<10)
        return 0;

    // Optimize again only with inliers
    optimizer.initializeOptimization();
    optimizer.optimize(nMoreIterations);

    int nIn = 0;
    mAcumHessian = Eigen::MatrixXd::Zero(7, 7);
    for(size_t i=0; i<vpEdges12.size();i++)
    {
        ORB_SLAM3::EdgeSim3ProjectXYZ* e12 = vpEdges12[i];
        ORB_SLAM3::EdgeInverseSim3ProjectXYZ* e21 = vpEdges21[i];
        if(!e12 || !e21)
            continue;

        e12->computeError();
        e21->computeError();

        if(e12->chi2()>th2 || e21->chi2()>th2){
            size_t idx = vnIndexEdge[i];
            vpMatches1[idx]=static_cast<MapPoint*>(NULL);
        }
        else{
            nIn++;
        }
    }

    // Recover optimized Sim3
    g2o::VertexSim3Expmap* vSim3_recov = static_cast<g2o::VertexSim3Expmap*>(optimizer.vertex(0));
    g2oS12= vSim3_recov->estimate();

    return nIn;
}

void Optimizer::LocalInertialBA(KeyFrame *pKF, std::atomic_bool *pbStopFlag, Map *pMap, int& num_fixedKF, int& num_OptKF, int& num_MPs, int& num_edges, bool bLarge, bool bRecInit)
{
    Map* pCurrentMap = pKF->GetMap();

    int maxOpt=10;
    int opt_it=10;
    if(bLarge)
    {
        maxOpt=25;
        opt_it=4;
    }
    const int Nd = std::min((int)pCurrentMap->KeyFramesInMap()-2,maxOpt);
    const unsigned long maxKFid = pKF->mnId;

    vector<KeyFrame*> vpOptimizableKFs;
    vector<KeyFrame*> vpNeighsKFs = pKF->GetVectorCovisibleKeyFrames();
    sort(vpNeighsKFs.begin(), vpNeighsKFs.end(), KeyFrameIdLess);
    list<KeyFrame*> lpOptVisKFs;

    vpOptimizableKFs.reserve(Nd);
    vpOptimizableKFs.push_back(pKF);
    pKF->mnBALocalForKF = pKF->mnId;
    for(int i=1; i<Nd; i++)
    {
        if(vpOptimizableKFs.back()->mPrevKF)
        {
            vpOptimizableKFs.push_back(vpOptimizableKFs.back()->mPrevKF);
            vpOptimizableKFs.back()->mnBALocalForKF = pKF->mnId;
        }
        else
            break;
    }

    int N = vpOptimizableKFs.size();

    // Optimizable points seen by temporal optimizable keyframes
    list<MapPoint*> lLocalMapPoints;
    for(int i=0; i<N; i++)
    {
        vector<MapPoint*> vpMPs = vpOptimizableKFs[i]->GetMapPointMatches();
        for(vector<MapPoint*>::iterator vit=vpMPs.begin(), vend=vpMPs.end(); vit!=vend; vit++)
        {
            MapPoint* pMP = *vit;
            if(pMP)
                if(!pMP->isBad())
                    if(pMP->mnBALocalForKF!=pKF->mnId)
                    {
                        lLocalMapPoints.push_back(pMP);
                        pMP->mnBALocalForKF=pKF->mnId;
                    }
        }
    }
    lLocalMapPoints.sort(MapPointIdLess);

    // Fixed Keyframe: First frame previous KF to optimization window)
    list<KeyFrame*> lFixedKeyFrames;
    if(vpOptimizableKFs.back()->mPrevKF)
    {
        lFixedKeyFrames.push_back(vpOptimizableKFs.back()->mPrevKF);
        vpOptimizableKFs.back()->mPrevKF->mnBAFixedForKF=pKF->mnId;
    }
    else
    {
        vpOptimizableKFs.back()->mnBALocalForKF=0;
        vpOptimizableKFs.back()->mnBAFixedForKF=pKF->mnId;
        lFixedKeyFrames.push_back(vpOptimizableKFs.back());
        vpOptimizableKFs.pop_back();
    }

    // Optimizable visual KFs
    const int maxCovKF = 0;
    for(int i=0, iend=vpNeighsKFs.size(); i<iend; i++)
    {
        if(lpOptVisKFs.size() >= maxCovKF)
            break;

        KeyFrame* pKFi = vpNeighsKFs[i];
        if(pKFi->mnBALocalForKF == pKF->mnId || pKFi->mnBAFixedForKF == pKF->mnId)
            continue;
        pKFi->mnBALocalForKF = pKF->mnId;
        if(!pKFi->isBad() && pKFi->GetMap() == pCurrentMap)
        {
            lpOptVisKFs.push_back(pKFi);

            vector<MapPoint*> vpMPs = pKFi->GetMapPointMatches();
            for(vector<MapPoint*>::iterator vit=vpMPs.begin(), vend=vpMPs.end(); vit!=vend; vit++)
            {
                MapPoint* pMP = *vit;
                if(pMP)
                    if(!pMP->isBad())
                        if(pMP->mnBALocalForKF!=pKF->mnId)
                        {
                            lLocalMapPoints.push_back(pMP);
                            pMP->mnBALocalForKF=pKF->mnId;
                        }
            }
        }
    }

    // Fixed KFs which are not covisible optimizable
    const int maxFixKF = 200;

    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        const vector<OrderedObservation> observations =
            ObservationsByKeyFrameId((*lit)->GetObservations());
        for(vector<OrderedObservation>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if(pKFi->mnBALocalForKF!=pKF->mnId && pKFi->mnBAFixedForKF!=pKF->mnId)
            {
                pKFi->mnBAFixedForKF=pKF->mnId;
                if(!pKFi->isBad())
                {
                    lFixedKeyFrames.push_back(pKFi);
                    break;
                }
            }
        }
        if(lFixedKeyFrames.size()>=maxFixKF)
            break;
    }
    lFixedKeyFrames.sort(KeyFrameIdLess);

    bool bNonFixed = (lFixedKeyFrames.size() == 0);

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    g2o::BlockSolverX::LinearSolverType * linearSolver;
    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    if(bLarge)
    {
        g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
        solver->setUserLambdaInit(1e-2); // to avoid iterating for finding optimal lambda
        optimizer.setAlgorithm(solver);
    }
    else
    {
        g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
        solver->setUserLambdaInit(1e0);
        optimizer.setAlgorithm(solver);
    }

    if(pbStopFlag)
        optimizer.setForceStopFlag(pbStopFlag);


    // Set Local temporal KeyFrame vertices
    N=vpOptimizableKFs.size();
    for(int i=0; i<N; i++)
    {
        KeyFrame* pKFi = vpOptimizableKFs[i];

        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(false);
        optimizer.addVertex(VP);

        if(pKFi->bImu)
        {
            VertexVelocity* VV = new VertexVelocity(pKFi);
            VV->setId(maxKFid+3*(pKFi->mnId)+1);
            VV->setFixed(false);
            optimizer.addVertex(VV);
            VertexGyroBias* VG = new VertexGyroBias(pKFi);
            VG->setId(maxKFid+3*(pKFi->mnId)+2);
            VG->setFixed(false);
            optimizer.addVertex(VG);
            VertexAccBias* VA = new VertexAccBias(pKFi);
            VA->setId(maxKFid+3*(pKFi->mnId)+3);
            VA->setFixed(false);
            optimizer.addVertex(VA);
        }
    }

    // Set Local visual KeyFrame vertices
    for(list<KeyFrame*>::iterator it=lpOptVisKFs.begin(), itEnd = lpOptVisKFs.end(); it!=itEnd; it++)
    {
        KeyFrame* pKFi = *it;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(false);
        optimizer.addVertex(VP);
    }

    // Set Fixed KeyFrame vertices
    for(list<KeyFrame*>::iterator lit=lFixedKeyFrames.begin(), lend=lFixedKeyFrames.end(); lit!=lend; lit++)
    {
        KeyFrame* pKFi = *lit;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(true);
        optimizer.addVertex(VP);

        if(pKFi->bImu) // This should be done only for keyframe just before temporal window
        {
            VertexVelocity* VV = new VertexVelocity(pKFi);
            VV->setId(maxKFid+3*(pKFi->mnId)+1);
            VV->setFixed(true);
            optimizer.addVertex(VV);
            VertexGyroBias* VG = new VertexGyroBias(pKFi);
            VG->setId(maxKFid+3*(pKFi->mnId)+2);
            VG->setFixed(true);
            optimizer.addVertex(VG);
            VertexAccBias* VA = new VertexAccBias(pKFi);
            VA->setId(maxKFid+3*(pKFi->mnId)+3);
            VA->setFixed(true);
            optimizer.addVertex(VA);
        }
    }

    // Feed the saved fixed-map pixels into the same VI BA state. The PnP
    // pose is only a fallback for old priors without image observations.
    vector<KeyFrame*> optimizableKeyFrames(
        vpOptimizableKFs.begin(), vpOptimizableKFs.end());
    optimizableKeyFrames.insert(optimizableKeyFrames.end(),
                                lpOptVisKFs.begin(), lpOptVisKFs.end());
    optimizableKeyFrames.insert(optimizableKeyFrames.end(),
                                lFixedKeyFrames.begin(), lFixedKeyFrames.end());
    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        optimizableKeyFrames, pCurrentMap, &globalPriors, &coordinateMapId);
    int nGlobalPosePriorEdges = 0;
    for(KeyFrame* pKFi : optimizableKeyFrames)
    {
        VertexPose* poseVertex =
            static_cast<VertexPose*>(optimizer.vertex(pKFi->mnId));
        const int mapEdges = AddKeyFrameGlobalMapObservationEdges(
            optimizer, poseVertex, pKFi,
            FindKeyFrameGlobalPrior(globalPriors, pKFi), &jointMap);
        if(mapEdges > 0)
            nGlobalPosePriorEdges += mapEdges;
        else if(AddKeyFrameGlobalPosePriorPoseEdge(
                    optimizer, poseVertex, pKFi, pCurrentMap,
                    coordinateRevision))
            ++nGlobalPosePriorEdges;
        else
            globalPriors.erase(pKFi);
    }

    // Create intertial constraints
    vector<EdgeInertial*> vei(N,(EdgeInertial*)NULL);
    vector<EdgeGyroRW*> vegr(N,(EdgeGyroRW*)NULL);
    vector<EdgeAccRW*> vear(N,(EdgeAccRW*)NULL);

    for(int i=0;i<N;i++)
    {
        KeyFrame* pKFi = vpOptimizableKFs[i];

        if(!pKFi->mPrevKF)
        {
            cout << "NOT INERTIAL LINK TO PREVIOUS FRAME!!!!" << endl;
            continue;
        }
        if(pKFi->bImu && pKFi->mPrevKF->bImu && pKFi->mpImuPreintegrated)
        {
            pKFi->mpImuPreintegrated->SetNewBias(pKFi->mPrevKF->GetImuBias());
            g2o::HyperGraph::Vertex* VP1 = optimizer.vertex(pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VV1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+1);
            g2o::HyperGraph::Vertex* VG1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+2);
            g2o::HyperGraph::Vertex* VA1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+3);
            g2o::HyperGraph::Vertex* VP2 =  optimizer.vertex(pKFi->mnId);
            g2o::HyperGraph::Vertex* VV2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+1);
            g2o::HyperGraph::Vertex* VG2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+2);
            g2o::HyperGraph::Vertex* VA2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+3);

            if(!VP1 || !VV1 || !VG1 || !VA1 || !VP2 || !VV2 || !VG2 || !VA2)
            {
                cerr << "Error " << VP1 << ", "<< VV1 << ", "<< VG1 << ", "<< VA1 << ", " << VP2 << ", " << VV2 <<  ", "<< VG2 << ", "<< VA2 <<endl;
                continue;
            }

            vei[i] = new EdgeInertial(
                pKFi->mpImuPreintegrated, pMap->GetGravity().cast<double>());

            vei[i]->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP1));
            vei[i]->setVertex(1,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV1));
            vei[i]->setVertex(2,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG1));
            vei[i]->setVertex(3,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA1));
            vei[i]->setVertex(4,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP2));
            vei[i]->setVertex(5,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV2));

            if(i==N-1 || bRecInit)
            {
                // All inertial residuals are included without robust cost function, but not that one linking the
                // last optimizable keyframe inside of the local window and the first fixed keyframe out. The
                // information matrix for this measurement is also downweighted. This is done to avoid accumulating
                // error due to fixing variables.
                g2o::RobustKernelHuber* rki = new g2o::RobustKernelHuber;
                vei[i]->setRobustKernel(rki);
                if(i==N-1)
                    vei[i]->setInformation(vei[i]->information()*1e-2);
                rki->setDelta(sqrt(16.92));
            }
            optimizer.addEdge(vei[i]);

            vegr[i] = new EdgeGyroRW();
            vegr[i]->setVertex(0,VG1);
            vegr[i]->setVertex(1,VG2);
            Eigen::Matrix3d InfoG = pKFi->mpImuPreintegrated->C.block<3,3>(9,9).cast<double>().inverse();
            vegr[i]->setInformation(InfoG);
            optimizer.addEdge(vegr[i]);

            vear[i] = new EdgeAccRW();
            vear[i]->setVertex(0,VA1);
            vear[i]->setVertex(1,VA2);
            Eigen::Matrix3d InfoA = pKFi->mpImuPreintegrated->C.block<3,3>(12,12).cast<double>().inverse();
            vear[i]->setInformation(InfoA);           

            optimizer.addEdge(vear[i]);
        }
        else
            cout << "ERROR building inertial edge" << endl;
    }

    // Set MapPoint vertices
    const int nExpectedSize = (N+lFixedKeyFrames.size())*lLocalMapPoints.size();

    // Mono
    vector<EdgeMono*> vpEdgesMono;
    vpEdgesMono.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFMono;
    vpEdgeKFMono.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeMono;
    vpMapPointEdgeMono.reserve(nExpectedSize);

    // Stereo
    vector<EdgeStereo*> vpEdgesStereo;
    vpEdgesStereo.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFStereo;
    vpEdgeKFStereo.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeStereo;
    vpMapPointEdgeStereo.reserve(nExpectedSize);



    const float thHuberMono = sqrt(5.991);
    const float chi2Mono2 = 5.991;
    const float thHuberStereo = sqrt(7.815);
    const float chi2Stereo2 = 7.815;

    // MapPoint ids normally grow well beyond keyframe ids, so the stock
    // `maxKFid * 5` offset is usually sufficient.  A prior-map anchor is a
    // special case: it can create MapPoints 0, 1, ... at the same time as
    // the first inertial keyframes.  In that case a point vertex can collide
    // with a velocity/bias vertex (for example point 0 -> id 11 while the
    // keyframe-2 accelerometer bias also uses id 11).  Keep point vertices
    // above every inertial state vertex in this local graph.
    const unsigned long inertialVertexUpperBound =
        4UL * maxKFid + 3UL;
    const unsigned long iniMPid = std::max(
        maxKFid * 5UL, inertialVertexUpperBound);

    map<int,int> mVisEdges;
    for(int i=0;i<N;i++)
    {
        KeyFrame* pKFi = vpOptimizableKFs[i];
        mVisEdges[pKFi->mnId] = 0;
    }
    for(list<KeyFrame*>::iterator lit=lFixedKeyFrames.begin(), lend=lFixedKeyFrames.end(); lit!=lend; lit++)
    {
        mVisEdges[(*lit)->mnId] = 0;
    }

    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        MapPoint* pMP = *lit;
        g2o::VertexSBAPointXYZ* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMP->GetWorldPos().cast<double>());

        unsigned long id = pMP->mnId+iniMPid+1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        if(pMP->IsPersistentMapPoint()) vPoint->setFixed(true);
        optimizer.addVertex(vPoint);
        const vector<OrderedObservation> observations =
            ObservationsByKeyFrameId(pMP->GetObservations());

        // Create visual constraints
        for(vector<OrderedObservation>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if(pKFi->mnBALocalForKF!=pKF->mnId && pKFi->mnBAFixedForKF!=pKF->mnId)
                continue;

            if(!pKFi->isBad() && pKFi->GetMap() == pCurrentMap)
            {
                const int leftIndex = get<0>(mit->second);

                cv::KeyPoint kpUn;

                // Monocular left observation
                if(leftIndex != -1 && pKFi->mvuRight[leftIndex]<0 &&
                   !IsGlobalMapObservationFeature(
                       globalPriors, pKFi, 0, leftIndex,
                       pKFi->mvKeysUn[leftIndex]))
                {
                    mVisEdges[pKFi->mnId]++;

                    kpUn = pKFi->mvKeysUn[leftIndex];
                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;

                    EdgeMono* e = new EdgeMono(0);

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pKFi->mpCamera->uncertainty2(obs);

                    const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    optimizer.addEdge(e);
                    vpEdgesMono.push_back(e);
                    vpEdgeKFMono.push_back(pKFi);
                    vpMapPointEdgeMono.push_back(pMP);
                }
                // Stereo-observation
                else if(leftIndex != -1 &&
                        !IsGlobalMapObservationFeature(
                            globalPriors, pKFi, 0, leftIndex,
                            pKFi->mvKeysUn[leftIndex]))// Stereo observation
                {
                    kpUn = pKFi->mvKeysUn[leftIndex];
                    mVisEdges[pKFi->mnId]++;

                    const float kp_ur = pKFi->mvuRight[leftIndex];
                    Eigen::Matrix<double,3,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    EdgeStereo* e = new EdgeStereo(0);

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pKFi->mpCamera->uncertainty2(obs.head(2));

                    const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix3d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberStereo);

                    optimizer.addEdge(e);
                    vpEdgesStereo.push_back(e);
                    vpEdgeKFStereo.push_back(pKFi);
                    vpMapPointEdgeStereo.push_back(pMP);
                }

                // Monocular right observation
                if(pKFi->mpCamera2){
                    int rightIndex = get<1>(mit->second);

                    if(rightIndex != -1 ){
                        rightIndex -= pKFi->NLeft;
                        if(rightIndex < 0 || rightIndex >=
                           static_cast<int>(pKFi->mvKeysRight.size()) ||
                           IsGlobalMapObservationFeature(
                               globalPriors, pKFi, 1, rightIndex,
                               pKFi->mvKeysRight[rightIndex]))
                            continue;
                        mVisEdges[pKFi->mnId]++;

                        Eigen::Matrix<double,2,1> obs;
                        cv::KeyPoint kp = pKFi->mvKeysRight[rightIndex];
                        obs << kp.pt.x, kp.pt.y;

                        EdgeMono* e = new EdgeMono(1);

                        e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                        e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                        e->setMeasurement(obs);

                        // Add here uncerteinty
                        const float unc2 = pKFi->mpCamera->uncertainty2(obs);

                        const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave]/unc2;
                        e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                        g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                        e->setRobustKernel(rk);
                        rk->setDelta(thHuberMono);

                        optimizer.addEdge(e);
                        vpEdgesMono.push_back(e);
                        vpEdgeKFMono.push_back(pKFi);
                        vpMapPointEdgeMono.push_back(pMP);
                    }
                }
            }
        }
    }

    //cout << "Total map points: " << lLocalMapPoints.size() << endl;
    // An inertial keyframe can legitimately have fewer than three visual
    // edges while it remains constrained by the temporal IMU chain. This is
    // common for RGB-D frames close to turns or partial occlusions. The old
    // debug assertion aborted an otherwise valid optimization in that case.
    int weakVisualKeyframes = 0;
    int minimumVisualEdges = std::numeric_limits<int>::max();
    for(map<int,int>::iterator mit=mVisEdges.begin(), mend=mVisEdges.end();
        mit!=mend; mit++)
    {
        minimumVisualEdges = std::min(minimumVisualEdges, mit->second);
        if(mit->second < 3) ++weakVisualKeyframes;
    }
    if(weakVisualKeyframes > 0)
    {
        Verbose::PrintMess(
            "Local inertial BA: " + std::to_string(weakVisualKeyframes) +
            " keyframes rely primarily on IMU constraints (minimum visual edges=" +
            std::to_string(minimumVisualEdges) + ")",
            Verbose::VERBOSITY_NORMAL);
    }

    num_edges = static_cast<int>(vpEdgesMono.size() +
                                 vpEdgesStereo.size()) +
                nGlobalPosePriorEdges;

    optimizer.initializeOptimization();
    optimizer.computeActiveErrors();
    float err = optimizer.activeRobustChi2();
    optimizer.optimize(opt_it); // Originally to 2
    if(!RefineFixedMapReprojections(optimizer, opt_it)) return;
    float err_end = optimizer.activeRobustChi2();

    vector<pair<KeyFrame*,MapPoint*> > vToErase;
    vToErase.reserve(vpEdgesMono.size()+vpEdgesStereo.size());

    // Check inlier observations
    // Mono
    for(size_t i=0, iend=vpEdgesMono.size(); i<iend;i++)
    {
        EdgeMono* e = vpEdgesMono[i];
        MapPoint* pMP = vpMapPointEdgeMono[i];
        bool bClose = pMP->mTrackDepth<10.f;

        if(pMP->isBad())
            continue;

        if((e->chi2()>chi2Mono2 && !bClose) || (e->chi2()>1.5f*chi2Mono2 && bClose) || !e->isDepthPositive())
        {
            KeyFrame* pKFi = vpEdgeKFMono[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }


    // Stereo
    for(size_t i=0, iend=vpEdgesStereo.size(); i<iend;i++)
    {
        EdgeStereo* e = vpEdgesStereo[i];
        MapPoint* pMP = vpMapPointEdgeStereo[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>chi2Stereo2)
        {
            KeyFrame* pKFi = vpEdgeKFStereo[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }

    // Get Map Mutex and erase outliers
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);

    if(pbStopFlag && pbStopFlag->load(std::memory_order_acquire))
        return;
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
    {
        Verbose::PrintMess(
            "Local inertial BA: Discarding result because the map coordinate frame changed",
            Verbose::VERBOSITY_NORMAL);
        return;
    }

    // TODO: Some convergence problems have been detected here
    if((2*err < err_end || isnan(err) || isnan(err_end)) && !bLarge) //bGN)
    {
        cout << "FAIL LOCAL-INERTIAL BA!!!!" << endl;
        return;
    }



    if(!jointMap.Commit()) return;

    if(!vToErase.empty())
    {
        for(size_t i=0;i<vToErase.size();i++)
        {
            KeyFrame* pKFi = vToErase[i].first;
            MapPoint* pMPi = vToErase[i].second;
            pKFi->EraseMapPointMatch(pMPi);
            pMPi->EraseObservation(pKFi);
        }
    }

    for(list<KeyFrame*>::iterator lit=lFixedKeyFrames.begin(), lend=lFixedKeyFrames.end(); lit!=lend; lit++)
        (*lit)->mnBAFixedForKF = 0;

    // Recover optimized data
    // Local temporal Keyframes
    N=vpOptimizableKFs.size();
    for(int i=0; i<N; i++)
    {
        KeyFrame* pKFi = vpOptimizableKFs[i];

        VertexPose* VP = static_cast<VertexPose*>(optimizer.vertex(pKFi->mnId));
        Sophus::SE3f Tcw(VP->estimate().Rcw[0].cast<float>(), VP->estimate().tcw[0].cast<float>());
        pKFi->SetPose(Tcw);
        pKFi->mnBALocalForKF=0;

        if(pKFi->bImu)
        {
            VertexVelocity* VV = static_cast<VertexVelocity*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+1));
            pKFi->SetVelocity(VV->estimate().cast<float>());
            VertexGyroBias* VG = static_cast<VertexGyroBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+2));
            VertexAccBias* VA = static_cast<VertexAccBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+3));
            Vector6d b;
            b << VG->estimate(), VA->estimate();
            pKFi->SetNewBias(IMU::Bias(b[3],b[4],b[5],b[0],b[1],b[2]));

        }
    }

    // Local visual KeyFrame
    for(list<KeyFrame*>::iterator it=lpOptVisKFs.begin(), itEnd = lpOptVisKFs.end(); it!=itEnd; it++)
    {
        KeyFrame* pKFi = *it;
        VertexPose* VP = static_cast<VertexPose*>(optimizer.vertex(pKFi->mnId));
        Sophus::SE3f Tcw(VP->estimate().Rcw[0].cast<float>(), VP->estimate().tcw[0].cast<float>());
        pKFi->SetPose(Tcw);
        pKFi->mnBALocalForKF=0;
    }

    //Points
    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        MapPoint* pMP = *lit;
        g2o::VertexSBAPointXYZ* vPoint = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMP->mnId+iniMPid+1));
        pMP->SetWorldPos(vPoint->estimate().cast<float>());
        pMP->UpdateNormalAndDepth();
    }

    pMap->IncreaseChangeIndex();
}

Eigen::MatrixXd Optimizer::Marginalize(const Eigen::MatrixXd &H, const int &start, const int &end)
{
    // Goal
    // a  | ab | ac       a*  | 0 | ac*
    // ba | b  | bc  -->  0   | 0 | 0
    // ca | cb | c        ca* | 0 | c*

    // Size of block before block to marginalize
    const int a = start;
    // Size of block to marginalize
    const int b = end-start+1;
    // Size of block after block to marginalize
    const int c = H.cols() - (end+1);

    // Reorder as follows:
    // a  | ab | ac       a  | ac | ab
    // ba | b  | bc  -->  ca | c  | cb
    // ca | cb | c        ba | bc | b

    Eigen::MatrixXd Hn = Eigen::MatrixXd::Zero(H.rows(),H.cols());
    if(a>0)
    {
        Hn.block(0,0,a,a) = H.block(0,0,a,a);
        Hn.block(0,a+c,a,b) = H.block(0,a,a,b);
        Hn.block(a+c,0,b,a) = H.block(a,0,b,a);
    }
    if(a>0 && c>0)
    {
        Hn.block(0,a,a,c) = H.block(0,a+b,a,c);
        Hn.block(a,0,c,a) = H.block(a+b,0,c,a);
    }
    if(c>0)
    {
        Hn.block(a,a,c,c) = H.block(a+b,a+b,c,c);
        Hn.block(a,a+c,c,b) = H.block(a+b,a,c,b);
        Hn.block(a+c,a,b,c) = H.block(a,a+b,b,c);
    }
    Hn.block(a+c,a+c,b,b) = H.block(a,a,b,b);

    // Perform marginalization (Schur complement)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Hn.block(a+c,a+c,b,b),Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::JacobiSVD<Eigen::MatrixXd>::SingularValuesType singularValues_inv=svd.singularValues();
    for (int i=0; i<b; ++i)
    {
        if (singularValues_inv(i)>1e-6)
            singularValues_inv(i)=1.0/singularValues_inv(i);
        else singularValues_inv(i)=0;
    }
    Eigen::MatrixXd invHb = svd.matrixV()*singularValues_inv.asDiagonal()*svd.matrixU().transpose();
    Hn.block(0,0,a+c,a+c) = Hn.block(0,0,a+c,a+c) - Hn.block(0,a+c,a+c,b)*invHb*Hn.block(a+c,0,b,a+c);
    Hn.block(a+c,a+c,b,b) = Eigen::MatrixXd::Zero(b,b);
    Hn.block(0,a+c,a+c,b) = Eigen::MatrixXd::Zero(a+c,b);
    Hn.block(a+c,0,b,a+c) = Eigen::MatrixXd::Zero(b,a+c);

    // Inverse reorder
    // a*  | ac* | 0       a*  | 0 | ac*
    // ca* | c*  | 0  -->  0   | 0 | 0
    // 0   | 0   | 0       ca* | 0 | c*
    Eigen::MatrixXd res = Eigen::MatrixXd::Zero(H.rows(),H.cols());
    if(a>0)
    {
        res.block(0,0,a,a) = Hn.block(0,0,a,a);
        res.block(0,a,a,b) = Hn.block(0,a+c,a,b);
        res.block(a,0,b,a) = Hn.block(a+c,0,b,a);
    }
    if(a>0 && c>0)
    {
        res.block(0,a+b,a,c) = Hn.block(0,a,a,c);
        res.block(a+b,0,c,a) = Hn.block(a,0,c,a);
    }
    if(c>0)
    {
        res.block(a+b,a+b,c,c) = Hn.block(a,a,c,c);
        res.block(a+b,a,c,b) = Hn.block(a,a+c,c,b);
        res.block(a,a+b,b,c) = Hn.block(a+c,a,b,c);
    }

    res.block(a,a,b,b) = Hn.block(a+c,a+c,b,b);

    return res;
}

void Optimizer::InertialOptimization(Map *pMap, Eigen::Matrix3d &Rwg, double &scale, Eigen::Vector3d &bg, Eigen::Vector3d &ba, bool bMono, Eigen::MatrixXd  &covInertial, bool bFixedVel, bool bGauss, float priorG, float priorA)
{
    Verbose::PrintMess("inertial optimization", Verbose::VERBOSITY_NORMAL);
    int its = 200;
    long unsigned int maxKFid = pMap->GetMaxKFid();
    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);

    if (priorG!=0.f)
        solver->setUserLambdaInit(1e3);

    optimizer.setAlgorithm(solver);

    // Set KeyFrame vertices (fixed poses and optimizable velocities)
    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(true);
        optimizer.addVertex(VP);

        VertexVelocity* VV = new VertexVelocity(pKFi);
        VV->setId(maxKFid+(pKFi->mnId)+1);
        if (bFixedVel)
            VV->setFixed(true);
        else
            VV->setFixed(false);

        optimizer.addVertex(VV);
    }

    // Biases
    VertexGyroBias* VG = new VertexGyroBias(vpKFs.front());
    VG->setId(maxKFid*2+2);
    if (bFixedVel)
        VG->setFixed(true);
    else
        VG->setFixed(false);
    optimizer.addVertex(VG);
    VertexAccBias* VA = new VertexAccBias(vpKFs.front());
    VA->setId(maxKFid*2+3);
    if (bFixedVel)
        VA->setFixed(true);
    else
        VA->setFixed(false);

    optimizer.addVertex(VA);
    // prior acc bias
    Eigen::Vector3f bprior;
    bprior.setZero();

    EdgePriorAcc* epa = new EdgePriorAcc(bprior);
    epa->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA));
    double infoPriorA = priorA;
    epa->setInformation(infoPriorA*Eigen::Matrix3d::Identity());
    optimizer.addEdge(epa);
    EdgePriorGyro* epg = new EdgePriorGyro(bprior);
    epg->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG));
    double infoPriorG = priorG;
    epg->setInformation(infoPriorG*Eigen::Matrix3d::Identity());
    optimizer.addEdge(epg);

    // Gravity and scale
    VertexGDir* VGDir = new VertexGDir(Rwg);
    VGDir->setId(maxKFid*2+4);
    VGDir->setFixed(false);
    optimizer.addVertex(VGDir);
    VertexScale* VS = new VertexScale(scale);
    VS->setId(maxKFid*2+5);
    VS->setFixed(!bMono); // Fixed for stereo case
    optimizer.addVertex(VS);

    // Graph edges
    // IMU links with gravity and scale
    vector<EdgeInertialGS*> vpei;
    vpei.reserve(vpKFs.size());
    vector<pair<KeyFrame*,KeyFrame*> > vppUsedKF;
    vppUsedKF.reserve(vpKFs.size());
    //std::cout << "build optimization graph" << std::endl;

    for(size_t i=0;i<vpKFs.size();i++)
    {
        KeyFrame* pKFi = vpKFs[i];

        if(pKFi->mPrevKF && pKFi->mnId<=maxKFid)
        {
            if(pKFi->isBad() || pKFi->mPrevKF->mnId>maxKFid)
                continue;
            if(!pKFi->mpImuPreintegrated)
            {
                std::cout << "Skipping inertial link without preintegrated measurement: "
                          << pKFi->mnId << std::endl;
                continue;
            }

            pKFi->mpImuPreintegrated->SetNewBias(pKFi->mPrevKF->GetImuBias());
            g2o::HyperGraph::Vertex* VP1 = optimizer.vertex(pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VV1 = optimizer.vertex(maxKFid+(pKFi->mPrevKF->mnId)+1);
            g2o::HyperGraph::Vertex* VP2 =  optimizer.vertex(pKFi->mnId);
            g2o::HyperGraph::Vertex* VV2 = optimizer.vertex(maxKFid+(pKFi->mnId)+1);
            g2o::HyperGraph::Vertex* VG = optimizer.vertex(maxKFid*2+2);
            g2o::HyperGraph::Vertex* VA = optimizer.vertex(maxKFid*2+3);
            g2o::HyperGraph::Vertex* VGDir = optimizer.vertex(maxKFid*2+4);
            g2o::HyperGraph::Vertex* VS = optimizer.vertex(maxKFid*2+5);
            if(!VP1 || !VV1 || !VG || !VA || !VP2 || !VV2 || !VGDir || !VS)
            {
                cout << "Error" << VP1 << ", "<< VV1 << ", "<< VG << ", "<< VA << ", " << VP2 << ", " << VV2 <<  ", "<< VGDir << ", "<< VS <<endl;

                continue;
            }
            EdgeInertialGS* ei = new EdgeInertialGS(pKFi->mpImuPreintegrated);
            ei->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP1));
            ei->setVertex(1,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV1));
            ei->setVertex(2,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG));
            ei->setVertex(3,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA));
            ei->setVertex(4,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP2));
            ei->setVertex(5,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV2));
            ei->setVertex(6,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VGDir));
            ei->setVertex(7,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VS));

            vpei.push_back(ei);

            vppUsedKF.push_back(make_pair(pKFi->mPrevKF,pKFi));
            optimizer.addEdge(ei);

        }
    }

    // Compute error for different scales
    std::set<g2o::HyperGraph::Edge*> setEdges = optimizer.edges();

    optimizer.setVerbose(false);
    optimizer.initializeOptimization();
    optimizer.optimize(its);

    scale = VS->estimate();

    // Validate the complete result before changing any keyframe state. The
    // caller rejects an initialization below scale 0.1; committing its bias
    // and velocity first used to leave a rejected solve in the live tracker.
    bool validResult = std::isfinite(scale) && scale >= 0.1 &&
        VGDir->estimate().Rwg.allFinite() &&
        VG->estimate().allFinite() && VA->estimate().allFinite();
    bool velocitiesFinite = true;
    for (KeyFrame* keyframe : vpKFs) {
        if (keyframe->mnId > maxKFid) continue;
        const auto* velocity = static_cast<VertexVelocity*>(
            optimizer.vertex(maxKFid + keyframe->mnId + 1));
        const bool velocityFinite = velocity &&
            velocity->estimate().allFinite() &&
            velocity->estimate().cast<float>().allFinite();
        velocitiesFinite = velocityFinite && velocitiesFinite;
    }
    validResult = validResult && velocitiesFinite;
    if (!validResult) {
        std::cout << "[InertialInitialization] rejected_candidate VS_scale="
                  << VS->estimate()
                  << " gyroFinite=" << VG->estimate().allFinite()
                  << " accFinite=" << VA->estimate().allFinite()
                  << " gravFinite=" << VGDir->estimate().Rwg.allFinite()
                  << " links=" << vpei.size()
                  << " velFinite=" << velocitiesFinite << std::endl;
        scale = std::numeric_limits<double>::quiet_NaN();
        Verbose::PrintMess("Discarding invalid inertial initialization before state writeback",
                           Verbose::VERBOSITY_NORMAL);
        return;
    }

    // Recover optimized data
    // Biases
    VG = static_cast<VertexGyroBias*>(optimizer.vertex(maxKFid*2+2));
    VA = static_cast<VertexAccBias*>(optimizer.vertex(maxKFid*2+3));
    Vector6d vb;
    vb << VG->estimate(), VA->estimate();
    bg << VG->estimate();
    ba << VA->estimate();
    scale = VS->estimate();


    IMU::Bias b (vb[3],vb[4],vb[5],vb[0],vb[1],vb[2]);
    Rwg = VGDir->estimate().Rwg;

    //Keyframes velocities and biases
    const int N = vpKFs.size();
    for(size_t i=0; i<N; i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;

        VertexVelocity* VV = static_cast<VertexVelocity*>(optimizer.vertex(maxKFid+(pKFi->mnId)+1));
        Eigen::Vector3d Vw = VV->estimate(); // Velocity is scaled after
        pKFi->SetVelocity(Vw.cast<float>());

        if ((pKFi->GetGyroBias() - bg.cast<float>()).norm() > 0.01)
        {
            pKFi->SetNewBias(b);
            if (pKFi->mpImuPreintegrated)
                pKFi->mpImuPreintegrated->Reintegrate();
        }
        else
            pKFi->SetNewBias(b);


    }
}


void Optimizer::InertialOptimization(Map *pMap, Eigen::Vector3d &bg, Eigen::Vector3d &ba, float priorG, float priorA)
{
    int its = 200; // Check number of iterations
    long unsigned int maxKFid = pMap->GetMaxKFid();
    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    solver->setUserLambdaInit(1e3);

    optimizer.setAlgorithm(solver);

    // Set KeyFrame vertices (fixed poses and optimizable velocities)
    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(true);
        optimizer.addVertex(VP);

        VertexVelocity* VV = new VertexVelocity(pKFi);
        VV->setId(maxKFid+(pKFi->mnId)+1);
        VV->setFixed(false);

        optimizer.addVertex(VV);
    }

    // Biases
    VertexGyroBias* VG = new VertexGyroBias(vpKFs.front());
    VG->setId(maxKFid*2+2);
    VG->setFixed(false);
    optimizer.addVertex(VG);

    VertexAccBias* VA = new VertexAccBias(vpKFs.front());
    VA->setId(maxKFid*2+3);
    VA->setFixed(false);

    optimizer.addVertex(VA);
    // prior acc bias
    Eigen::Vector3f bprior;
    bprior.setZero();

    EdgePriorAcc* epa = new EdgePriorAcc(bprior);
    epa->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA));
    double infoPriorA = priorA;
    epa->setInformation(infoPriorA*Eigen::Matrix3d::Identity());
    optimizer.addEdge(epa);
    EdgePriorGyro* epg = new EdgePriorGyro(bprior);
    epg->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG));
    double infoPriorG = priorG;
    epg->setInformation(infoPriorG*Eigen::Matrix3d::Identity());
    optimizer.addEdge(epg);

    // Gravity and scale
    const Eigen::Matrix3d mapGravityRotation =
        Eigen::Quaterniond::FromTwoVectors(
            Eigen::Vector3d(0.0, 0.0, -1.0),
            pMap->GetGravity().cast<double>().normalized()).toRotationMatrix();
    VertexGDir* VGDir = new VertexGDir(mapGravityRotation);
    VGDir->setId(maxKFid*2+4);
    VGDir->setFixed(true);
    optimizer.addVertex(VGDir);
    VertexScale* VS = new VertexScale(1.0);
    VS->setId(maxKFid*2+5);
    VS->setFixed(true); // Fixed since scale is obtained from already well initialized map
    optimizer.addVertex(VS);

    // Graph edges
    // IMU links with gravity and scale
    vector<EdgeInertialGS*> vpei;
    vpei.reserve(vpKFs.size());
    vector<pair<KeyFrame*,KeyFrame*> > vppUsedKF;
    vppUsedKF.reserve(vpKFs.size());

    for(size_t i=0;i<vpKFs.size();i++)
    {
        KeyFrame* pKFi = vpKFs[i];

        if(pKFi->mPrevKF && pKFi->mnId<=maxKFid)
        {
            if(pKFi->isBad() || pKFi->mPrevKF->mnId>maxKFid)
                continue;

            if(!pKFi->mpImuPreintegrated)
            {
                std::cout << "Skipping inertial link without preintegrated measurement: "
                          << pKFi->mnId << std::endl;
                continue;
            }

            pKFi->mpImuPreintegrated->SetNewBias(pKFi->mPrevKF->GetImuBias());
            g2o::HyperGraph::Vertex* VP1 = optimizer.vertex(pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VV1 = optimizer.vertex(maxKFid+(pKFi->mPrevKF->mnId)+1);
            g2o::HyperGraph::Vertex* VP2 =  optimizer.vertex(pKFi->mnId);
            g2o::HyperGraph::Vertex* VV2 = optimizer.vertex(maxKFid+(pKFi->mnId)+1);
            g2o::HyperGraph::Vertex* VG = optimizer.vertex(maxKFid*2+2);
            g2o::HyperGraph::Vertex* VA = optimizer.vertex(maxKFid*2+3);
            g2o::HyperGraph::Vertex* VGDir = optimizer.vertex(maxKFid*2+4);
            g2o::HyperGraph::Vertex* VS = optimizer.vertex(maxKFid*2+5);
            if(!VP1 || !VV1 || !VG || !VA || !VP2 || !VV2 || !VGDir || !VS)
            {
                cout << "Error" << VP1 << ", "<< VV1 << ", "<< VG << ", "<< VA << ", " << VP2 << ", " << VV2 <<  ", "<< VGDir << ", "<< VS <<endl;

                continue;
            }
            EdgeInertialGS* ei = new EdgeInertialGS(pKFi->mpImuPreintegrated);
            ei->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP1));
            ei->setVertex(1,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV1));
            ei->setVertex(2,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG));
            ei->setVertex(3,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA));
            ei->setVertex(4,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP2));
            ei->setVertex(5,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV2));
            ei->setVertex(6,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VGDir));
            ei->setVertex(7,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VS));

            vpei.push_back(ei);

            vppUsedKF.push_back(make_pair(pKFi->mPrevKF,pKFi));
            optimizer.addEdge(ei);

        }
    }

    // Compute error for different scales
    optimizer.setVerbose(false);
    optimizer.initializeOptimization();
    optimizer.optimize(its);


    // Recover optimized data
    // Biases
    VG = static_cast<VertexGyroBias*>(optimizer.vertex(maxKFid*2+2));
    VA = static_cast<VertexAccBias*>(optimizer.vertex(maxKFid*2+3));
    Vector6d vb;
    vb << VG->estimate(), VA->estimate();
    bg << VG->estimate();
    ba << VA->estimate();

    IMU::Bias b (vb[3],vb[4],vb[5],vb[0],vb[1],vb[2]);

    //Keyframes velocities and biases
    const int N = vpKFs.size();
    for(size_t i=0; i<N; i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;

        VertexVelocity* VV = static_cast<VertexVelocity*>(optimizer.vertex(maxKFid+(pKFi->mnId)+1));
        Eigen::Vector3d Vw = VV->estimate();
        pKFi->SetVelocity(Vw.cast<float>());

        if ((pKFi->GetGyroBias() - bg.cast<float>()).norm() > 0.01)
        {
            pKFi->SetNewBias(b);
            if (pKFi->mpImuPreintegrated)
                pKFi->mpImuPreintegrated->Reintegrate();
        }
        else
            pKFi->SetNewBias(b);
    }
}

void Optimizer::InertialOptimization(Map *pMap, Eigen::Matrix3d &Rwg, double &scale)
{
    int its = 10;
    long unsigned int maxKFid = pMap->GetMaxKFid();
    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmGaussNewton* solver = new g2o::OptimizationAlgorithmGaussNewton(solver_ptr);
    optimizer.setAlgorithm(solver);

    // Set KeyFrame vertices (all variables are fixed)
    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKFi = vpKFs[i];
        if(pKFi->mnId>maxKFid)
            continue;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(true);
        optimizer.addVertex(VP);

        VertexVelocity* VV = new VertexVelocity(pKFi);
        VV->setId(maxKFid+1+(pKFi->mnId));
        VV->setFixed(true);
        optimizer.addVertex(VV);

        // Vertex of fixed biases
        VertexGyroBias* VG = new VertexGyroBias(vpKFs.front());
        VG->setId(2*(maxKFid+1)+(pKFi->mnId));
        VG->setFixed(true);
        optimizer.addVertex(VG);
        VertexAccBias* VA = new VertexAccBias(vpKFs.front());
        VA->setId(3*(maxKFid+1)+(pKFi->mnId));
        VA->setFixed(true);
        optimizer.addVertex(VA);
    }

    // Gravity and scale
    VertexGDir* VGDir = new VertexGDir(Rwg);
    VGDir->setId(4*(maxKFid+1));
    VGDir->setFixed(false);
    optimizer.addVertex(VGDir);
    VertexScale* VS = new VertexScale(scale);
    VS->setId(4*(maxKFid+1)+1);
    VS->setFixed(false);
    optimizer.addVertex(VS);

    // Graph edges
    int count_edges = 0;
    for(size_t i=0;i<vpKFs.size();i++)
    {
        KeyFrame* pKFi = vpKFs[i];

        if(pKFi->mPrevKF && pKFi->mnId<=maxKFid)
        {
            if(pKFi->isBad() || pKFi->mPrevKF->mnId>maxKFid)
                continue;

            if(!pKFi->mpImuPreintegrated)
            {
                std::cout << "Skipping inertial link without preintegrated measurement: "
                          << pKFi->mnId << std::endl;
                continue;
            }
                
            g2o::HyperGraph::Vertex* VP1 = optimizer.vertex(pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VV1 = optimizer.vertex((maxKFid+1)+pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VP2 =  optimizer.vertex(pKFi->mnId);
            g2o::HyperGraph::Vertex* VV2 = optimizer.vertex((maxKFid+1)+pKFi->mnId);
            g2o::HyperGraph::Vertex* VG = optimizer.vertex(2*(maxKFid+1)+pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VA = optimizer.vertex(3*(maxKFid+1)+pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VGDir = optimizer.vertex(4*(maxKFid+1));
            g2o::HyperGraph::Vertex* VS = optimizer.vertex(4*(maxKFid+1)+1);
            if(!VP1 || !VV1 || !VG || !VA || !VP2 || !VV2 || !VGDir || !VS)
            {
                Verbose::PrintMess("Error building inertial vertices for keyframe " +
                                   to_string(pKFi->mnId), Verbose::VERBOSITY_NORMAL);

                continue;
            }
            count_edges++;
            EdgeInertialGS* ei = new EdgeInertialGS(pKFi->mpImuPreintegrated);
            ei->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP1));
            ei->setVertex(1,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV1));
            ei->setVertex(2,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG));
            ei->setVertex(3,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA));
            ei->setVertex(4,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP2));
            ei->setVertex(5,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV2));
            ei->setVertex(6,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VGDir));
            ei->setVertex(7,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VS));
            g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
            ei->setRobustKernel(rk);
            rk->setDelta(1.f);
            optimizer.addEdge(ei);
        }
    }

    // Compute error for different scales
    optimizer.setVerbose(false);
    optimizer.initializeOptimization();
    optimizer.computeActiveErrors();
    float err = optimizer.activeRobustChi2();
    optimizer.optimize(its);
    optimizer.computeActiveErrors();
    float err_end = optimizer.activeRobustChi2();
    // Recover optimized data
    scale = VS->estimate();
    Rwg = VGDir->estimate().Rwg;
}

void Optimizer::LocalBundleAdjustment(KeyFrame* pMainKF,vector<KeyFrame*> vpAdjustKF, vector<KeyFrame*> vpFixedKF, bool *pbStopFlag)
{
    bool bShowImages = false;

    vector<MapPoint*> vpMPs;

    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    g2o::BlockSolver_6_3::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();

    g2o::BlockSolver_6_3 * solver_ptr = new g2o::BlockSolver_6_3(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);
    optimizer.setAlgorithm(solver);

    optimizer.setVerbose(false);

    if(pbStopFlag)
        optimizer.setForceStopFlag(pbStopFlag);

    long unsigned int maxKFid = 0;
    set<KeyFrame*> spKeyFrameBA;

    Map* pCurrentMap = pMainKF->GetMap();

    // Set fixed KeyFrame vertices
    int numInsertedPoints = 0;
    for(KeyFrame* pKFi : vpFixedKF)
    {
        if(pKFi->isBad() || pKFi->GetMap() != pCurrentMap)
        {
            Verbose::PrintMess("ERROR LBA: KF is bad or is not in the current map", Verbose::VERBOSITY_NORMAL);
            continue;
        }

        pKFi->mnBALocalForMerge = pMainKF->mnId;

        g2o::VertexSE3Expmap * vSE3 = new g2o::VertexSE3Expmap();
        Sophus::SE3<float> Tcw = pKFi->GetPose();
        vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(),Tcw.translation().cast<double>()));
        vSE3->setId(pKFi->mnId);
        vSE3->setFixed(true);
        optimizer.addVertex(vSE3);
        if(pKFi->mnId>maxKFid)
            maxKFid=pKFi->mnId;

        set<MapPoint*> spViewMPs = pKFi->GetMapPoints();
        for(MapPoint* pMPi : spViewMPs)
        {
            if(pMPi)
                if(!pMPi->isBad() && pMPi->GetMap() == pCurrentMap)

                    if(pMPi->mnBALocalForMerge!=pMainKF->mnId)
                    {
                        vpMPs.push_back(pMPi);
                        pMPi->mnBALocalForMerge=pMainKF->mnId;
                        numInsertedPoints++;
                    }
        }

        spKeyFrameBA.insert(pKFi);
    }

    // Set non fixed Keyframe vertices
    set<KeyFrame*> spAdjustKF(vpAdjustKF.begin(), vpAdjustKF.end());
    numInsertedPoints = 0;
    for(KeyFrame* pKFi : vpAdjustKF)
    {
        if(pKFi->isBad() || pKFi->GetMap() != pCurrentMap)
            continue;

        pKFi->mnBALocalForMerge = pMainKF->mnId;

        g2o::VertexSE3Expmap * vSE3 = new g2o::VertexSE3Expmap();
        Sophus::SE3<float> Tcw = pKFi->GetPose();
        vSE3->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(),Tcw.translation().cast<double>()));
        vSE3->setId(pKFi->mnId);
        optimizer.addVertex(vSE3);
        if(pKFi->mnId>maxKFid)
            maxKFid=pKFi->mnId;

        set<MapPoint*> spViewMPs = pKFi->GetMapPoints();
        for(MapPoint* pMPi : spViewMPs)
        {
            if(pMPi)
            {
                if(!pMPi->isBad() && pMPi->GetMap() == pCurrentMap)
                {
                    if(pMPi->mnBALocalForMerge != pMainKF->mnId)
                    {
                        vpMPs.push_back(pMPi);
                        pMPi->mnBALocalForMerge = pMainKF->mnId;
                        numInsertedPoints++;
                    }
                }
            }
        }

        spKeyFrameBA.insert(pKFi);
    }

    const int nExpectedSize = (vpAdjustKF.size()+vpFixedKF.size())*vpMPs.size();

    vector<ORB_SLAM3::EdgeSE3ProjectXYZ*> vpEdgesMono;
    vpEdgesMono.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFMono;
    vpEdgeKFMono.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeMono;
    vpMapPointEdgeMono.reserve(nExpectedSize);

    vector<g2o::EdgeStereoSE3ProjectXYZ*> vpEdgesStereo;
    vpEdgesStereo.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFStereo;
    vpEdgeKFStereo.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeStereo;
    vpMapPointEdgeStereo.reserve(nExpectedSize);

    const float thHuber2D = sqrt(5.99);
    const float thHuber3D = sqrt(7.815);

    // Set MapPoint vertices
    map<KeyFrame*, int> mpObsKFs;
    map<KeyFrame*, int> mpObsFinalKFs;
    map<MapPoint*, int> mpObsMPs;
    for(unsigned int i=0; i < vpMPs.size(); ++i)
    {
        MapPoint* pMPi = vpMPs[i];
        if(pMPi->isBad())
            continue;

        g2o::VertexSBAPointXYZ* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMPi->GetWorldPos().cast<double>());
        const int id = pMPi->mnId+maxKFid+1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        if(pMPi->IsPersistentMapPoint()) vPoint->setFixed(true);
        optimizer.addVertex(vPoint);


        const map<KeyFrame*,tuple<int,int>> observations = pMPi->GetObservations();
        int nEdges = 0;
        //SET EDGES
        for(map<KeyFrame*,tuple<int,int>>::const_iterator mit=observations.begin(); mit!=observations.end(); mit++)
        {
            KeyFrame* pKF = mit->first;
            if(pKF->isBad() || pKF->mnId>maxKFid || pKF->mnBALocalForMerge != pMainKF->mnId || !pKF->GetMapPoint(get<0>(mit->second)))
                continue;

            nEdges++;

            const cv::KeyPoint &kpUn = pKF->mvKeysUn[get<0>(mit->second)];

            if(pKF->mvuRight[get<0>(mit->second)]<0) //Monocular
            {
                mpObsMPs[pMPi]++;
                Eigen::Matrix<double,2,1> obs;
                obs << kpUn.pt.x, kpUn.pt.y;

                ORB_SLAM3::EdgeSE3ProjectXYZ* e = new ORB_SLAM3::EdgeSE3ProjectXYZ();

                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                e->setMeasurement(obs);
                const float &invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
                e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                e->setRobustKernel(rk);
                rk->setDelta(thHuber2D);

                e->pCamera = pKF->mpCamera;

                optimizer.addEdge(e);

                vpEdgesMono.push_back(e);
                vpEdgeKFMono.push_back(pKF);
                vpMapPointEdgeMono.push_back(pMPi);

                mpObsKFs[pKF]++;
            }
            else // RGBD or Stereo
            {
                mpObsMPs[pMPi]+=2;
                Eigen::Matrix<double,3,1> obs;
                const float kp_ur = pKF->mvuRight[get<0>(mit->second)];
                obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                g2o::EdgeStereoSE3ProjectXYZ* e = new g2o::EdgeStereoSE3ProjectXYZ();

                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
                e->setMeasurement(obs);
                const float &invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
                Eigen::Matrix3d Info = Eigen::Matrix3d::Identity()*invSigma2;
                e->setInformation(Info);

                g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                e->setRobustKernel(rk);
                rk->setDelta(thHuber3D);

                e->fx = pKF->fx;
                e->fy = pKF->fy;
                e->cx = pKF->cx;
                e->cy = pKF->cy;
                e->bf = pKF->mbf;

                optimizer.addEdge(e);

                vpEdgesStereo.push_back(e);
                vpEdgeKFStereo.push_back(pKF);
                vpMapPointEdgeStereo.push_back(pMPi);

                mpObsKFs[pKF]++;
            }
        }
    }

    if(pbStopFlag)
        if(*pbStopFlag)
            return;

    optimizer.initializeOptimization();
    optimizer.optimize(5);

    bool bDoMore= true;

    if(pbStopFlag)
        if(*pbStopFlag)
            bDoMore = false;

    map<unsigned long int, int> mWrongObsKF;
    if(bDoMore)
    {
        // Check inlier observations
        int badMonoMP = 0, badStereoMP = 0;
        for(size_t i=0, iend=vpEdgesMono.size(); i<iend;i++)
        {
            ORB_SLAM3::EdgeSE3ProjectXYZ* e = vpEdgesMono[i];
            MapPoint* pMP = vpMapPointEdgeMono[i];

            if(pMP->isBad())
                continue;

            if(e->chi2()>5.991 || !e->isDepthPositive())
            {
                e->setLevel(1);
                badMonoMP++;
            }
            e->setRobustKernel(0);
        }

        for(size_t i=0, iend=vpEdgesStereo.size(); i<iend;i++)
        {
            g2o::EdgeStereoSE3ProjectXYZ* e = vpEdgesStereo[i];
            MapPoint* pMP = vpMapPointEdgeStereo[i];

            if(pMP->isBad())
                continue;

            if(e->chi2()>7.815 || !e->isDepthPositive())
            {
                e->setLevel(1);
                badStereoMP++;
            }

            e->setRobustKernel(0);
        }
        Verbose::PrintMess("[BA]: First optimization(Huber), there are " + to_string(badMonoMP) + " monocular and " + to_string(badStereoMP) + " stereo bad edges", Verbose::VERBOSITY_DEBUG);

    optimizer.initializeOptimization(0);
    optimizer.optimize(10);
    }

    vector<pair<KeyFrame*,MapPoint*> > vToErase;
    vToErase.reserve(vpEdgesMono.size()+vpEdgesStereo.size());
    set<MapPoint*> spErasedMPs;
    set<KeyFrame*> spErasedKFs;

    // Check inlier observations
    int badMonoMP = 0, badStereoMP = 0;
    for(size_t i=0, iend=vpEdgesMono.size(); i<iend;i++)
    {
        ORB_SLAM3::EdgeSE3ProjectXYZ* e = vpEdgesMono[i];
        MapPoint* pMP = vpMapPointEdgeMono[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>5.991 || !e->isDepthPositive())
        {
            KeyFrame* pKFi = vpEdgeKFMono[i];
            vToErase.push_back(make_pair(pKFi,pMP));
            mWrongObsKF[pKFi->mnId]++;
            badMonoMP++;

            spErasedMPs.insert(pMP);
            spErasedKFs.insert(pKFi);
        }
    }

    for(size_t i=0, iend=vpEdgesStereo.size(); i<iend;i++)
    {
        g2o::EdgeStereoSE3ProjectXYZ* e = vpEdgesStereo[i];
        MapPoint* pMP = vpMapPointEdgeStereo[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>7.815 || !e->isDepthPositive())
        {
            KeyFrame* pKFi = vpEdgeKFStereo[i];
            vToErase.push_back(make_pair(pKFi,pMP));
            mWrongObsKF[pKFi->mnId]++;
            badStereoMP++;

            spErasedMPs.insert(pMP);
            spErasedKFs.insert(pKFi);
        }
    }

    Verbose::PrintMess("[BA]: Second optimization, there are " + to_string(badMonoMP) + " monocular and " + to_string(badStereoMP) + " sterero bad edges", Verbose::VERBOSITY_DEBUG);

    // Get Map Mutex
    unique_lock<mutex> lock(pMainKF->GetMap()->mMutexMapUpdate);

    if(!jointMap.Commit()) return;

    if(!vToErase.empty())
    {
        for(size_t i=0;i<vToErase.size();i++)
        {
            KeyFrame* pKFi = vToErase[i].first;
            MapPoint* pMPi = vToErase[i].second;
            pKFi->EraseMapPointMatch(pMPi);
            pMPi->EraseObservation(pKFi);
        }
    }
    for(unsigned int i=0; i < vpMPs.size(); ++i)
    {
        MapPoint* pMPi = vpMPs[i];
        if(pMPi->isBad())
            continue;

        const map<KeyFrame*,tuple<int,int>> observations = pMPi->GetObservations();
        for(map<KeyFrame*,tuple<int,int>>::const_iterator mit=observations.begin(); mit!=observations.end(); mit++)
        {
            KeyFrame* pKF = mit->first;
            if(pKF->isBad() || pKF->mnId>maxKFid || pKF->mnBALocalForKF != pMainKF->mnId || !pKF->GetMapPoint(get<0>(mit->second)))
                continue;

            if(pKF->mvuRight[get<0>(mit->second)]<0) //Monocular
            {
                mpObsFinalKFs[pKF]++;
            }
            else // RGBD or Stereo
            {
                mpObsFinalKFs[pKF]++;
            }
        }
    }

    // Recover optimized data
    // Keyframes
    for(KeyFrame* pKFi : vpAdjustKF)
    {
        if(pKFi->isBad())
            continue;

        g2o::VertexSE3Expmap* vSE3 = static_cast<g2o::VertexSE3Expmap*>(optimizer.vertex(pKFi->mnId));
        g2o::SE3Quat SE3quat = vSE3->estimate();
        Sophus::SE3f Tiw(SE3quat.rotation().cast<float>(), SE3quat.translation().cast<float>());

        int numMonoBadPoints = 0, numMonoOptPoints = 0;
        int numStereoBadPoints = 0, numStereoOptPoints = 0;
        vector<MapPoint*> vpMonoMPsOpt, vpStereoMPsOpt;
        vector<MapPoint*> vpMonoMPsBad, vpStereoMPsBad;

        for(size_t i=0, iend=vpEdgesMono.size(); i<iend;i++)
        {
            ORB_SLAM3::EdgeSE3ProjectXYZ* e = vpEdgesMono[i];
            MapPoint* pMP = vpMapPointEdgeMono[i];
            KeyFrame* pKFedge = vpEdgeKFMono[i];

            if(pKFi != pKFedge)
            {
                continue;
            }

            if(pMP->isBad())
                continue;

            if(e->chi2()>5.991 || !e->isDepthPositive())
            {
                numMonoBadPoints++;
                vpMonoMPsBad.push_back(pMP);

            }
            else
            {
                numMonoOptPoints++;
                vpMonoMPsOpt.push_back(pMP);
            }

        }

        for(size_t i=0, iend=vpEdgesStereo.size(); i<iend;i++)
        {
            g2o::EdgeStereoSE3ProjectXYZ* e = vpEdgesStereo[i];
            MapPoint* pMP = vpMapPointEdgeStereo[i];
            KeyFrame* pKFedge = vpEdgeKFMono[i];

            if(pKFi != pKFedge)
            {
                continue;
            }

            if(pMP->isBad())
                continue;

            if(e->chi2()>7.815 || !e->isDepthPositive())
            {
                numStereoBadPoints++;
                vpStereoMPsBad.push_back(pMP);
            }
            else
            {
                numStereoOptPoints++;
                vpStereoMPsOpt.push_back(pMP);
            }
        }

        pKFi->SetPose(Tiw);
    }

    //Points
    for(MapPoint* pMPi : vpMPs)
    {
        if(pMPi->isBad())
            continue;

        g2o::VertexSBAPointXYZ* vPoint = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMPi->mnId+maxKFid+1));
        pMPi->SetWorldPos(vPoint->estimate().cast<float>());
        pMPi->UpdateNormalAndDepth();

    }
}


void Optimizer::MergeInertialBA(KeyFrame* pCurrKF, KeyFrame* pMergeKF, bool *pbStopFlag, Map *pMap, LoopClosing::KeyFrameAndPose &corrPoses)
{
    ResetLastMergeInertialBAStats();
    const int Nd = 6;
    const unsigned long maxKFid = pCurrKF->mnId;

    vector<KeyFrame*> vpOptimizableKFs;
    vpOptimizableKFs.reserve(2*Nd);

    // For cov KFS, inertial parameters are not optimized
    const int maxCovKF = 30;
    vector<KeyFrame*> vpOptimizableCovKFs;
    vpOptimizableCovKFs.reserve(maxCovKF);

    // Add sliding window for current KF
    vpOptimizableKFs.push_back(pCurrKF);
    pCurrKF->mnBALocalForKF = pCurrKF->mnId;
    for(int i=1; i<Nd; i++)
    {
        if(vpOptimizableKFs.back()->mPrevKF)
        {
            vpOptimizableKFs.push_back(vpOptimizableKFs.back()->mPrevKF);
            vpOptimizableKFs.back()->mnBALocalForKF = pCurrKF->mnId;
        }
        else
            break;
    }

    list<KeyFrame*> lFixedKeyFrames;
    if(vpOptimizableKFs.back()->mPrevKF)
    {
        vpOptimizableCovKFs.push_back(vpOptimizableKFs.back()->mPrevKF);
        vpOptimizableKFs.back()->mPrevKF->mnBALocalForKF=pCurrKF->mnId;
    }
    else
    {
        vpOptimizableCovKFs.push_back(vpOptimizableKFs.back());
        vpOptimizableKFs.pop_back();
    }

    // Add temporal neighbours to merge KF (previous and next KFs)
    vpOptimizableKFs.push_back(pMergeKF);
    pMergeKF->mnBALocalForKF = pCurrKF->mnId;

    // Previous KFs
    for(int i=1; i<(Nd/2); i++)
    {
        if(vpOptimizableKFs.back()->mPrevKF)
        {
            vpOptimizableKFs.push_back(vpOptimizableKFs.back()->mPrevKF);
            vpOptimizableKFs.back()->mnBALocalForKF = pCurrKF->mnId;
        }
        else
            break;
    }

    // We fix just once the old map
    if(vpOptimizableKFs.back()->mPrevKF)
    {
        lFixedKeyFrames.push_back(vpOptimizableKFs.back()->mPrevKF);
        vpOptimizableKFs.back()->mPrevKF->mnBAFixedForKF=pCurrKF->mnId;
    }
    else
    {
        vpOptimizableKFs.back()->mnBALocalForKF=0;
        vpOptimizableKFs.back()->mnBAFixedForKF=pCurrKF->mnId;
        lFixedKeyFrames.push_back(vpOptimizableKFs.back());
        vpOptimizableKFs.pop_back();
    }

    // Next KFs
    if(pMergeKF->mNextKF)
    {
        vpOptimizableKFs.push_back(pMergeKF->mNextKF);
        vpOptimizableKFs.back()->mnBALocalForKF = pCurrKF->mnId;
    }

    while(vpOptimizableKFs.size()<(2*Nd))
    {
        if(vpOptimizableKFs.back()->mNextKF)
        {
            vpOptimizableKFs.push_back(vpOptimizableKFs.back()->mNextKF);
            vpOptimizableKFs.back()->mnBALocalForKF = pCurrKF->mnId;
        }
        else
            break;
    }

    int N = vpOptimizableKFs.size();

    // The covariance/fixed-keyframe set is extended below from the local
    // MapPoint observations.  Snapshot all prior-bearing vertices only after
    // that expansion, otherwise welding BA silently misses valid map edges
    // on the added covariance keyframes.
    std::vector<KeyFrame*> mergePriorKeyframes;
    uint64_t mergeCoordinateMapId = std::numeric_limits<uint64_t>::max();
    KeyFrameGlobalPriorMap mergeGlobalPriors;
    uint64_t mergeCoordinateRevision = 0;

    // Optimizable points seen by optimizable keyframes
    list<MapPoint*> lLocalMapPoints;
    map<MapPoint*,int> mLocalObs;
    for(int i=0; i<N; i++)
    {
        vector<MapPoint*> vpMPs = vpOptimizableKFs[i]->GetMapPointMatches();
        for(vector<MapPoint*>::iterator vit=vpMPs.begin(), vend=vpMPs.end(); vit!=vend; vit++)
        {
            // Using mnBALocalForKF we avoid redundance here, one MP can not be added several times to lLocalMapPoints
            MapPoint* pMP = *vit;
            if(pMP)
                if(!pMP->isBad())
                    if(pMP->mnBALocalForKF!=pCurrKF->mnId)
                    {
                        mLocalObs[pMP]=1;
                        lLocalMapPoints.push_back(pMP);
                        pMP->mnBALocalForKF=pCurrKF->mnId;
                    }
                    else {
                        mLocalObs[pMP]++;
                    }
        }
    }

    std::vector<std::pair<MapPoint*, int>> pairs;
    pairs.reserve(mLocalObs.size());
    for (auto itr = mLocalObs.begin(); itr != mLocalObs.end(); ++itr)
        pairs.push_back(*itr);
    sort(pairs.begin(), pairs.end(),sortByVal);

    // Fixed Keyframes. Keyframes that see Local MapPoints but that are not Local Keyframes
    int i=0;
    for(vector<pair<MapPoint*,int>>::iterator lit=pairs.begin(), lend=pairs.end(); lit!=lend; lit++, i++)
    {
        map<KeyFrame*,tuple<int,int>> observations = lit->first->GetObservations();
        if(i>=maxCovKF)
            break;
        for(map<KeyFrame*,tuple<int,int>>::iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if(pKFi->mnBALocalForKF!=pCurrKF->mnId && pKFi->mnBAFixedForKF!=pCurrKF->mnId) // If optimizable or already included...
            {
                pKFi->mnBALocalForKF=pCurrKF->mnId;
                if(!pKFi->isBad())
                {
                    vpOptimizableCovKFs.push_back(pKFi);
                    break;
                }
            }
        }
    }

    mergePriorKeyframes = vpOptimizableKFs;
    mergePriorKeyframes.insert(mergePriorKeyframes.end(),
                               vpOptimizableCovKFs.begin(),
                               vpOptimizableCovKFs.end());
    mergePriorKeyframes.insert(mergePriorKeyframes.end(),
                               lFixedKeyFrames.begin(),
                               lFixedKeyFrames.end());
    std::sort(mergePriorKeyframes.begin(), mergePriorKeyframes.end());
    mergePriorKeyframes.erase(std::unique(mergePriorKeyframes.begin(),
                                          mergePriorKeyframes.end()),
                              mergePriorKeyframes.end());
    mergeCoordinateRevision = SnapshotKeyFrameGlobalPriors(
        mergePriorKeyframes, pMap, &mergeGlobalPriors,
        &mergeCoordinateMapId);

    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    g2o::BlockSolverX::LinearSolverType * linearSolver;
    linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);

    solver->setUserLambdaInit(1e3);

    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(false);

    // Set Local KeyFrame vertices
    N=vpOptimizableKFs.size();
    for(int i=0; i<N; i++)
    {
        KeyFrame* pKFi = vpOptimizableKFs[i];

        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(false);
        optimizer.addVertex(VP);

        if(pKFi->bImu)
        {
            VertexVelocity* VV = new VertexVelocity(pKFi);
            VV->setId(maxKFid+3*(pKFi->mnId)+1);
            VV->setFixed(false);
            optimizer.addVertex(VV);
            VertexGyroBias* VG = new VertexGyroBias(pKFi);
            VG->setId(maxKFid+3*(pKFi->mnId)+2);
            VG->setFixed(false);
            optimizer.addVertex(VG);
            VertexAccBias* VA = new VertexAccBias(pKFi);
            VA->setId(maxKFid+3*(pKFi->mnId)+3);
            VA->setFixed(false);
            optimizer.addVertex(VA);
        }
    }

    // Set Local cov keyframes vertices
    int Ncov=vpOptimizableCovKFs.size();
    for(int i=0; i<Ncov; i++)
    {
        KeyFrame* pKFi = vpOptimizableCovKFs[i];

        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(false);
        optimizer.addVertex(VP);

        if(pKFi->bImu)
        {
            VertexVelocity* VV = new VertexVelocity(pKFi);
            VV->setId(maxKFid+3*(pKFi->mnId)+1);
            VV->setFixed(false);
            optimizer.addVertex(VV);
            VertexGyroBias* VG = new VertexGyroBias(pKFi);
            VG->setId(maxKFid+3*(pKFi->mnId)+2);
            VG->setFixed(false);
            optimizer.addVertex(VG);
            VertexAccBias* VA = new VertexAccBias(pKFi);
            VA->setId(maxKFid+3*(pKFi->mnId)+3);
            VA->setFixed(false);
            optimizer.addVertex(VA);
        }
    }

    // Set Fixed KeyFrame vertices
    for(list<KeyFrame*>::iterator lit=lFixedKeyFrames.begin(), lend=lFixedKeyFrames.end(); lit!=lend; lit++)
    {
        KeyFrame* pKFi = *lit;
        VertexPose * VP = new VertexPose(pKFi);
        VP->setId(pKFi->mnId);
        VP->setFixed(true);
        optimizer.addVertex(VP);

        if(pKFi->bImu)
        {
            VertexVelocity* VV = new VertexVelocity(pKFi);
            VV->setId(maxKFid+3*(pKFi->mnId)+1);
            VV->setFixed(true);
            optimizer.addVertex(VV);
            VertexGyroBias* VG = new VertexGyroBias(pKFi);
            VG->setId(maxKFid+3*(pKFi->mnId)+2);
            VG->setFixed(true);
            optimizer.addVertex(VG);
            VertexAccBias* VA = new VertexAccBias(pKFi);
            VA->setId(maxKFid+3*(pKFi->mnId)+3);
            VA->setFixed(true);
            optimizer.addVertex(VA);
        }
    }

    // Keep valid priors that are already expressed in the active merged map
    // as fixed-landmark reprojection edges. Imported keyframes are cleared by
    // LoopClosing before this function when their world transform is unknown.
    int mergePriorKeyframeCount = 0;
    int mergeGlobalMapEdgeCount = 0;
    for(KeyFrame* pKFi : mergePriorKeyframes)
    {
        const GlobalPosePrior* prior =
            FindKeyFrameGlobalPrior(mergeGlobalPriors, pKFi);
        if(!prior) continue;
        ++mergePriorKeyframeCount;
        VertexPose* poseVertex = static_cast<VertexPose*>(
            optimizer.vertex(pKFi->mnId));
        mergeGlobalMapEdgeCount += AddKeyFrameGlobalMapObservationEdges(
            optimizer, poseVertex, pKFi, prior, &jointMap);
    }
    std::cout << "[MergeInertialBA] map_prior_keyframes="
              << mergePriorKeyframeCount
              << " map_prior_edges=" << mergeGlobalMapEdgeCount
              << " map_id=" << mergeCoordinateMapId
              << " coordinate_revision=" << mergeCoordinateRevision
              << std::endl;
    {
        std::lock_guard<std::mutex> lock(gMergeInertialBAStatsMutex);
        gLastMergeInertialBAStats.map_prior_keyframes =
            mergePriorKeyframeCount;
        gLastMergeInertialBAStats.map_prior_edges =
            mergeGlobalMapEdgeCount;
        gLastMergeInertialBAStats.map_id = mergeCoordinateMapId;
        gLastMergeInertialBAStats.coordinate_revision =
            mergeCoordinateRevision;
    }

    // Create intertial constraints
    vector<EdgeInertial*> vei(N,(EdgeInertial*)NULL);
    vector<EdgeGyroRW*> vegr(N,(EdgeGyroRW*)NULL);
    vector<EdgeAccRW*> vear(N,(EdgeAccRW*)NULL);
    for(int i=0;i<N;i++)
    {
        //cout << "inserting inertial edge " << i << endl;
        KeyFrame* pKFi = vpOptimizableKFs[i];

        if(!pKFi->mPrevKF)
        {
            Verbose::PrintMess("NOT INERTIAL LINK TO PREVIOUS FRAME!!!!", Verbose::VERBOSITY_NORMAL);
            continue;
        }
        if(pKFi->bImu && pKFi->mPrevKF->bImu && pKFi->mpImuPreintegrated)
        {
            pKFi->mpImuPreintegrated->SetNewBias(pKFi->mPrevKF->GetImuBias());
            g2o::HyperGraph::Vertex* VP1 = optimizer.vertex(pKFi->mPrevKF->mnId);
            g2o::HyperGraph::Vertex* VV1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+1);
            g2o::HyperGraph::Vertex* VG1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+2);
            g2o::HyperGraph::Vertex* VA1 = optimizer.vertex(maxKFid+3*(pKFi->mPrevKF->mnId)+3);
            g2o::HyperGraph::Vertex* VP2 = optimizer.vertex(pKFi->mnId);
            g2o::HyperGraph::Vertex* VV2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+1);
            g2o::HyperGraph::Vertex* VG2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+2);
            g2o::HyperGraph::Vertex* VA2 = optimizer.vertex(maxKFid+3*(pKFi->mnId)+3);

            if(!VP1 || !VV1 || !VG1 || !VA1 || !VP2 || !VV2 || !VG2 || !VA2)
            {
                cerr << "Error " << VP1 << ", "<< VV1 << ", "<< VG1 << ", "<< VA1 << ", " << VP2 << ", " << VV2 <<  ", "<< VG2 << ", "<< VA2 <<endl;
                continue;
            }

            vei[i] = new EdgeInertial(
                pKFi->mpImuPreintegrated, pMap->GetGravity().cast<double>());

            vei[i]->setVertex(0,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP1));
            vei[i]->setVertex(1,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV1));
            vei[i]->setVertex(2,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VG1));
            vei[i]->setVertex(3,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VA1));
            vei[i]->setVertex(4,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VP2));
            vei[i]->setVertex(5,dynamic_cast<g2o::OptimizableGraph::Vertex*>(VV2));

            // TODO Uncomment
            g2o::RobustKernelHuber* rki = new g2o::RobustKernelHuber;
            vei[i]->setRobustKernel(rki);
            rki->setDelta(sqrt(16.92));
            optimizer.addEdge(vei[i]);

            vegr[i] = new EdgeGyroRW();
            vegr[i]->setVertex(0,VG1);
            vegr[i]->setVertex(1,VG2);
            Eigen::Matrix3d InfoG = pKFi->mpImuPreintegrated->C.block<3,3>(9,9).cast<double>().inverse();
            vegr[i]->setInformation(InfoG);
            optimizer.addEdge(vegr[i]);

            vear[i] = new EdgeAccRW();
            vear[i]->setVertex(0,VA1);
            vear[i]->setVertex(1,VA2);
            Eigen::Matrix3d InfoA = pKFi->mpImuPreintegrated->C.block<3,3>(12,12).cast<double>().inverse();
            vear[i]->setInformation(InfoA);
            optimizer.addEdge(vear[i]);
        }
        else
            Verbose::PrintMess("ERROR building inertial edge", Verbose::VERBOSITY_NORMAL);
    }

    Verbose::PrintMess("end inserting inertial edges", Verbose::VERBOSITY_NORMAL);


    // Set MapPoint vertices
    const int nExpectedSize = (N+Ncov+lFixedKeyFrames.size())*lLocalMapPoints.size();

    // Mono
    vector<EdgeMono*> vpEdgesMono;
    vpEdgesMono.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFMono;
    vpEdgeKFMono.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeMono;
    vpMapPointEdgeMono.reserve(nExpectedSize);

    // Stereo
    vector<EdgeStereo*> vpEdgesStereo;
    vpEdgesStereo.reserve(nExpectedSize);

    vector<KeyFrame*> vpEdgeKFStereo;
    vpEdgeKFStereo.reserve(nExpectedSize);

    vector<MapPoint*> vpMapPointEdgeStereo;
    vpMapPointEdgeStereo.reserve(nExpectedSize);

    const float thHuberMono = sqrt(5.991);
    const float chi2Mono2 = 5.991;
    const float thHuberStereo = sqrt(7.815);
    const float chi2Stereo2 = 7.815;

    const unsigned long iniMPid = maxKFid*5;

    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        MapPoint* pMP = *lit;
        if (!pMP)
            continue;

        g2o::VertexSBAPointXYZ* vPoint = new g2o::VertexSBAPointXYZ();
        vPoint->setEstimate(pMP->GetWorldPos().cast<double>());

        unsigned long id = pMP->mnId+iniMPid+1;
        vPoint->setId(id);
        vPoint->setMarginalized(true);
        if(pMP->IsPersistentMapPoint()) vPoint->setFixed(true);
        optimizer.addVertex(vPoint);

        const map<KeyFrame*,tuple<int,int>> observations = pMP->GetObservations();

        // Create visual constraints
        for(map<KeyFrame*,tuple<int,int>>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
        {
            KeyFrame* pKFi = mit->first;

            if (!pKFi)
                continue;

            if ((pKFi->mnBALocalForKF!=pCurrKF->mnId) && (pKFi->mnBAFixedForKF!=pCurrKF->mnId))
                continue;

            if (pKFi->mnId>maxKFid){
                continue;
            }


            if(optimizer.vertex(id)==NULL || optimizer.vertex(pKFi->mnId)==NULL)
                continue;

            if(!pKFi->isBad())
            {
                const int leftIndex = get<0>(mit->second);
                if(leftIndex < 0 ||
                   leftIndex >= static_cast<int>(pKFi->mvKeysUn.size()) ||
                   leftIndex >= static_cast<int>(pKFi->mvuRight.size()))
                    continue;
                const cv::KeyPoint &kpUn = pKFi->mvKeysUn[leftIndex];
                const bool leftGlobalObservation =
                    IsGlobalMapObservationFeature(
                        mergeGlobalPriors, pKFi, 0, leftIndex, kpUn);

                if(pKFi->mvuRight[leftIndex]<0) // Monocular observation
                {
                    if(leftGlobalObservation)
                        continue;
                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;

                    EdgeMono* e = new EdgeMono();
                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                    e->setMeasurement(obs);
                    const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);
                    optimizer.addEdge(e);
                    vpEdgesMono.push_back(e);
                    vpEdgeKFMono.push_back(pKFi);
                    vpMapPointEdgeMono.push_back(pMP);
                }
                else if(!leftGlobalObservation) // stereo observation
                {
                    const float kp_ur = pKFi->mvuRight[leftIndex];
                    Eigen::Matrix<double,3,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    EdgeStereo* e = new EdgeStereo();

                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
                    e->setMeasurement(obs);
                    const float &invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
                    e->setInformation(Eigen::Matrix3d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberStereo);

                    optimizer.addEdge(e);
                    vpEdgesStereo.push_back(e);
                    vpEdgeKFStereo.push_back(pKFi);
                    vpMapPointEdgeStereo.push_back(pMP);
                }
            }
        }
    }

    if(pbStopFlag)
        optimizer.setForceStopFlag(pbStopFlag);

    if(pbStopFlag)
        if(*pbStopFlag)
            return;

    optimizer.initializeOptimization();
    optimizer.optimize(8);
    if(!RefineFixedMapReprojections(optimizer, 8)) return;

    vector<pair<KeyFrame*,MapPoint*> > vToErase;
    vToErase.reserve(vpEdgesMono.size()+vpEdgesStereo.size());

    // Check inlier observations
    // Mono
    for(size_t i=0, iend=vpEdgesMono.size(); i<iend;i++)
    {
        EdgeMono* e = vpEdgesMono[i];
        MapPoint* pMP = vpMapPointEdgeMono[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>chi2Mono2)
        {
            KeyFrame* pKFi = vpEdgeKFMono[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }

    // Stereo
    for(size_t i=0, iend=vpEdgesStereo.size(); i<iend;i++)
    {
        EdgeStereo* e = vpEdgesStereo[i];
        MapPoint* pMP = vpMapPointEdgeStereo[i];

        if(pMP->isBad())
            continue;

        if(e->chi2()>chi2Stereo2)
        {
            KeyFrame* pKFi = vpEdgeKFStereo[i];
            vToErase.push_back(make_pair(pKFi,pMP));
        }
    }

    // Get Map Mutex and erase outliers. A merge or coordinate reset while the
    // optimizer was running invalidates all solved poses and fixed points.
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, mergeCoordinateMapId, mergeCoordinateRevision))
        return;
    if(!jointMap.Commit()) return;

    if(!vToErase.empty())
    {
        for(size_t i=0;i<vToErase.size();i++)
        {
            KeyFrame* pKFi = vToErase[i].first;
            MapPoint* pMPi = vToErase[i].second;
            pKFi->EraseMapPointMatch(pMPi);
            pMPi->EraseObservation(pKFi);
        }
    }


    // Recover optimized data
    //Keyframes
    for(int i=0; i<N; i++)
    {
        KeyFrame* pKFi = vpOptimizableKFs[i];

        VertexPose* VP = static_cast<VertexPose*>(optimizer.vertex(pKFi->mnId));
        Sophus::SE3f Tcw(VP->estimate().Rcw[0].cast<float>(), VP->estimate().tcw[0].cast<float>());
        pKFi->SetPose(Tcw);

        Sophus::SE3d Tiw = pKFi->GetPose().cast<double>();
        g2o::Sim3 g2oSiw(Tiw.unit_quaternion(),Tiw.translation(),1.0);
        corrPoses[pKFi] = g2oSiw;

        if(pKFi->bImu)
        {
            VertexVelocity* VV = static_cast<VertexVelocity*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+1));
            pKFi->SetVelocity(VV->estimate().cast<float>());
            VertexGyroBias* VG = static_cast<VertexGyroBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+2));
            VertexAccBias* VA = static_cast<VertexAccBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+3));
            Vector6d b;
            b << VG->estimate(), VA->estimate();
            pKFi->SetNewBias(IMU::Bias(b[3],b[4],b[5],b[0],b[1],b[2]));
        }
    }

    for(int i=0; i<Ncov; i++)
    {
        KeyFrame* pKFi = vpOptimizableCovKFs[i];

        VertexPose* VP = static_cast<VertexPose*>(optimizer.vertex(pKFi->mnId));
        Sophus::SE3f Tcw(VP->estimate().Rcw[0].cast<float>(), VP->estimate().tcw[0].cast<float>());
        pKFi->SetPose(Tcw);

        Sophus::SE3d Tiw = pKFi->GetPose().cast<double>();
        g2o::Sim3 g2oSiw(Tiw.unit_quaternion(),Tiw.translation(),1.0);
        corrPoses[pKFi] = g2oSiw;

        if(pKFi->bImu)
        {
            VertexVelocity* VV = static_cast<VertexVelocity*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+1));
            pKFi->SetVelocity(VV->estimate().cast<float>());
            VertexGyroBias* VG = static_cast<VertexGyroBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+2));
            VertexAccBias* VA = static_cast<VertexAccBias*>(optimizer.vertex(maxKFid+3*(pKFi->mnId)+3));
            Vector6d b;
            b << VG->estimate(), VA->estimate();
            pKFi->SetNewBias(IMU::Bias(b[3],b[4],b[5],b[0],b[1],b[2]));
        }
    }

    //Points
    for(list<MapPoint*>::iterator lit=lLocalMapPoints.begin(), lend=lLocalMapPoints.end(); lit!=lend; lit++)
    {
        MapPoint* pMP = *lit;
        g2o::VertexSBAPointXYZ* vPoint = static_cast<g2o::VertexSBAPointXYZ*>(optimizer.vertex(pMP->mnId+iniMPid+1));
        pMP->SetWorldPos(vPoint->estimate().cast<float>());
        pMP->UpdateNormalAndDepth();
    }

    pMap->IncreaseChangeIndex();
}

int Optimizer::PoseInertialOptimizationLastKeyFrame(
    Frame *pFrame, bool bRecInit, const GlobalPosePrior* pPrior,
    bool* priorEdgeAdded, const RelativeMapConstraint* pRelative,
    bool* relativeEdgeAdded)
{
    if(priorEdgeAdded)
        *priorEdgeAdded = false;
    if(relativeEdgeAdded)
        *relativeEdgeAdded = false;

    if(!pFrame)
        return 0;

    // Keep the caller's state untouched until the optimized VI candidate has
    // passed the physical sanity checks below.  The map prior can reseed the
    // frame before g2o starts, so a failed candidate must restore that seed
    // before falling back to the visual/map-pixel optimizer.
    const bool savedPoseValid = pFrame->isSet();
    const Sophus::SE3f savedPose = savedPoseValid
        ? pFrame->GetPose() : Sophus::SE3f();
    const bool savedVelocityValid = pFrame->HasVelocity();
    const Eigen::Vector3f savedVelocity = savedVelocityValid
        ? pFrame->GetVelocity() : Eigen::Vector3f::Zero();
    const IMU::Bias savedBias = pFrame->mImuBias;
    const IMU::Bias savedPredBias = pFrame->mPredBias;
    ConstraintPoseImu* const savedPrior = pFrame->mpcpi;

    // Tracking can briefly cross a map reset/reinitialization boundary
    // without an inertial keyframe anchor. The original implementation
    // dereferenced the null anchor while constructing VertexPose, which
    // manifested as an intermittent crash inside pthread_mutex_lock().
    if(!pFrame->mpLastKeyFrame || pFrame->mpLastKeyFrame->isBad() ||
       !pFrame->mpImuPreintegrated)
    {
        std::cerr << "[Optimizer] missing inertial keyframe anchor; "
                     "falling back to visual pose optimization" << std::endl;
        return PoseOptimization(pFrame, pPrior, priorEdgeAdded,
                                pRelative, relativeEdgeAdded);
    }

    g2o::SparseOptimizer optimizer;
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverDense<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmGaussNewton* solver = new g2o::OptimizationAlgorithmGaussNewton(solver_ptr);
    optimizer.setVerbose(false);
    optimizer.setAlgorithm(solver);

    int nInitialMonoCorrespondences=0;
    int nInitialStereoCorrespondences=0;
    int nInitialCorrespondences=0;

    const bool hasGlobalMapObservations = HasGlobalMapObservations(pPrior);
    std::vector<int> duplicateSlamIndices;
    std::vector<int> skippedLocalIndices;
    if(hasGlobalMapObservations)
    {
        SeedFrameFromGlobalMapPrior(pFrame, pPrior);
        SynchronizeFrameImuStateWithMapPose(pFrame, pPrior);
    }
    // Set Frame vertex
    VertexPose* VP = new VertexPose(pFrame);
    VP->setId(0);
    VP->setFixed(LockPoseToGlobalMap(pPrior));
    optimizer.addVertex(VP);
    VertexVelocity* VV = new VertexVelocity(pFrame);
    VV->setId(1);
    VV->setFixed(false);
    optimizer.addVertex(VV);
    VertexGyroBias* VG = new VertexGyroBias(pFrame);
    VG->setId(2);
    VG->setFixed(false);
    optimizer.addVertex(VG);
    VertexAccBias* VA = new VertexAccBias(pFrame);
    VA->setId(3);
    VA->setFixed(false);
    optimizer.addVertex(VA);

    EdgeRelativePosePriorPose* relativePoseEdge =
        AddRelativePoseConstraintEdge<EdgeRelativePosePriorPose>(
            optimizer, VP, pRelative);
    if(relativeEdgeAdded)
        *relativeEdgeAdded = relativePoseEdge != nullptr;
    const bool captureTrackingFactors = hasGlobalMapObservations ||
        relativePoseEdge != nullptr;
    BeginGlobalMapOptimization(pFrame, pPrior, 2,
                               relativePoseEdge != nullptr);

    // Couple the externally matched camera pose to the same VertexPose that
    // carries the IMU state.  This lets visual matching correct the SLAM pose
    // without breaking the inertial prediction chain.
    // Persistent map reprojections are the visual measurement; avoid adding
    // the PnP pose as a duplicate factor when they are available.
    EdgeGlobalPosePriorPose* globalPosePriorEdge =
        hasGlobalMapObservations ? nullptr : AddGlobalPosePriorEdge(
            optimizer, VP, pPrior);
    if(priorEdgeAdded)
        *priorEdgeAdded = globalPosePriorEdge != nullptr;

    // Set MapPoint vertices
    const int N = pFrame->N;
    const int Nleft = pFrame->Nleft;
    const bool bRight = (Nleft!=-1);

    vector<EdgeMonoOnlyPose*> vpEdgesMono;
    vector<EdgeStereoOnlyPose*> vpEdgesStereo;
    vector<EdgeMonoOnlyPose*> vpEdgesGlobal;
    vector<size_t> vnIndexEdgeMono;
    vector<size_t> vnIndexEdgeStereo;
    vpEdgesGlobal.reserve(hasGlobalMapObservations ? pPrior->observations.size() : 0);
    vpEdgesMono.reserve(N);
    vpEdgesStereo.reserve(N);
    vnIndexEdgeMono.reserve(N);
    vnIndexEdgeStereo.reserve(N);

    const float thHuberMono = sqrt(5.991);
    const float thHuberStereo = sqrt(7.815);

    {
        unique_lock<mutex> lock(MapPoint::mGlobalMutex);

        for(int i=0; i<N; i++)
        {
            MapPoint* pMP = pFrame->mvpMapPoints[i];
            if(pMP)
            {
                if(hasGlobalMapObservations &&
                   IsDuplicateGlobalObservation(pFrame, pPrior, i))
                {
                    RegisterSkippedLocalObservation(
                        pFrame, pPrior, i, nInitialMonoCorrespondences,
                        duplicateSlamIndices, skippedLocalIndices);
                    continue;
                }
                cv::KeyPoint kpUn;

                // Left monocular observation
                if((!bRight && pFrame->mvuRight[i]<0) || i < Nleft)
                {
                    if(i < Nleft) // pair left-right
                        kpUn = pFrame->mvKeys[i];
                    else
                        kpUn = pFrame->mvKeysUn[i];

                    nInitialMonoCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 0, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        --nInitialMonoCorrespondences;
                        continue;
                    }

                    EdgeMonoOnlyPose* e = new EdgeMonoOnlyPose(pMP->GetWorldPos(),0);

                    e->setVertex(0,VP);
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pFrame->mpCamera->uncertainty2(obs);

                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    optimizer.addEdge(e);

                    vpEdgesMono.push_back(e);
                    vnIndexEdgeMono.push_back(i);
                }
                // Stereo observation
                else if(!bRight)
                {
                    nInitialStereoCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    kpUn = pFrame->mvKeysUn[i];
                    const float kp_ur = pFrame->mvuRight[i];
                    Eigen::Matrix<double,3,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    EdgeStereoOnlyPose* e = new EdgeStereoOnlyPose(pMP->GetWorldPos());

                    e->setVertex(0, VP);
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pFrame->mpCamera->uncertainty2(obs.head(2));

                    const float &invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix3d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberStereo);

                    optimizer.addEdge(e);

                    vpEdgesStereo.push_back(e);
                    vnIndexEdgeStereo.push_back(i);
                }

                // Right monocular observation
                if(bRight && i >= Nleft)
                {
                    nInitialMonoCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    kpUn = pFrame->mvKeysRight[i - Nleft];
                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 1, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        --nInitialMonoCorrespondences;
                        continue;
                    }

                    EdgeMonoOnlyPose* e = new EdgeMonoOnlyPose(pMP->GetWorldPos(),1);

                    e->setVertex(0,VP);
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pFrame->mpCamera->uncertainty2(obs);

                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    optimizer.addEdge(e);

                    vpEdgesMono.push_back(e);
                    vnIndexEdgeMono.push_back(i);
                }
            }
        }
    }
    nInitialCorrespondences = nInitialMonoCorrespondences + nInitialStereoCorrespondences;

    int nGlobalMapCorrespondences = 0;
    if(hasGlobalMapObservations)
    {
        for(const GlobalMapObservation& observation : pPrior->observations)
        {
            if(!observation.IsFinite()) continue;
            if(observation.camera_index < 0 || observation.camera_index > 1)
                continue;
            if(observation.camera_index == 1 && !pFrame->mpCamera2)
                continue;
            auto* edge = new EdgeMonoOnlyPose(
                observation.world_point, observation.camera_index);
            edge->setVertex(0, VP);
            edge->setMeasurement(observation.pixel.cast<double>());
            const float unc2 = (observation.camera_index == 0
                ? pFrame->mpCamera : pFrame->mpCamera2)->uncertainty2(
                    observation.pixel.cast<double>());
            edge->setInformation(Eigen::Matrix2d::Identity() *
                                  observation.information_weight /
                                 std::max(1e-3f, unc2));
            auto* rk = new g2o::RobustKernelHuber;
            edge->setRobustKernel(rk);
            rk->setDelta(std::sqrt(5.991));
            optimizer.addEdge(edge);
            vpEdgesGlobal.push_back(edge);
            ++nGlobalMapCorrespondences;
        }
    }
    const double mapInformationScale = GlobalMapInformationScale(
        SumVisualInformation(vpEdgesMono) +
        SumVisualInformation(vpEdgesStereo),
        SumVisualInformation(vpEdgesGlobal));
    ScaleVisualInformation(vpEdgesGlobal, mapInformationScale *
                           GlobalMapResidualWeight(pPrior));
    if(priorEdgeAdded && nGlobalMapCorrespondences > 0)
        *priorEdgeAdded = true;
    // Let the persistent-map, local-SLAM and inertial factors jointly refine
    // the camera pose. The optimizer falls back to the verified map seed if
    // the resulting map reprojection is materially worse.
    const bool fixMapPose = hasGlobalMapObservations &&
        nGlobalMapCorrespondences >= 6 &&
        OptimizerEnvFlag("ROOM_MAPPING_FIX_MAP_POSE_IN_INERTIAL", false);
    if(fixMapPose)
        VP->setFixed(true);
    KeyFrame* pKF = pFrame->mpLastKeyFrame;
    VertexPose* VPk = new VertexPose(pKF);
    VPk->setId(4);
    VPk->setFixed(true);
    optimizer.addVertex(VPk);
    VertexVelocity* VVk = new VertexVelocity(pKF);
    VVk->setId(5);
    VVk->setFixed(true);
    optimizer.addVertex(VVk);
    VertexGyroBias* VGk = new VertexGyroBias(pKF);
    VGk->setId(6);
    VGk->setFixed(true);
    optimizer.addVertex(VGk);
    VertexAccBias* VAk = new VertexAccBias(pKF);
    VAk->setId(7);
    VAk->setFixed(true);
    optimizer.addVertex(VAk);

    // Lightweight callers and initialization tests may use a temporary
    // keyframe that is not attached to a Map yet.  Real Atlas keyframes carry
    // the map gravity; keep the physical -Z default for this pre-map path
    // instead of dereferencing a null map.
    const Eigen::Vector3d frameGravity = pKF && pKF->GetMap()
        ? pKF->GetMap()->GetGravity().cast<double>().eval()
        : Eigen::Vector3d(0.0, 0.0, -IMU::GRAVITY_VALUE);
    EdgeInertial* ei = new EdgeInertial(
        pFrame->mpImuPreintegrated, frameGravity);

    ei->setVertex(0, VPk);
    ei->setVertex(1, VVk);
    ei->setVertex(2, VGk);
    ei->setVertex(3, VAk);
    ei->setVertex(4, VP);
    ei->setVertex(5, VV);
    optimizer.addEdge(ei);

    EdgeGyroRW* egr = new EdgeGyroRW();
    egr->setVertex(0,VGk);
    egr->setVertex(1,VG);
    Eigen::Matrix3d InfoG = pFrame->mpImuPreintegrated->C.block<3,3>(9,9).cast<double>().inverse();
    egr->setInformation(InfoG);
    optimizer.addEdge(egr);

    EdgeAccRW* ear = new EdgeAccRW();
    ear->setVertex(0,VAk);
    ear->setVertex(1,VA);
    Eigen::Matrix3d InfoA = pFrame->mpImuPreintegrated->C.block<3,3>(12,12).cast<double>().inverse();
    ear->setInformation(InfoA);
    optimizer.addEdge(ear);

    std::vector<g2o::OptimizableGraph::Edge*> diagnosticMapEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticLocalEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticOrdinarySlamPointEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticPersistentMapPointEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticPosePriorEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticInertialEdges{ei};
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticBiasEdges{egr, ear};
    AppendDiagnosticEdges(vpEdgesGlobal, diagnosticMapEdges);
    AppendDiagnosticEdges(vpEdgesMono, diagnosticLocalEdges);
    AppendDiagnosticEdges(vpEdgesStereo, diagnosticLocalEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesMono, vnIndexEdgeMono, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesStereo, vnIndexEdgeStereo, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    if(globalPosePriorEdge)
        diagnosticPosePriorEdges.push_back(globalPosePriorEdge);
    if(relativePoseEdge)
        diagnosticPosePriorEdges.push_back(relativePoseEdge);
    const std::vector<g2o::OptimizableGraph::Vertex*> diagnosticStates =
        {VP, VV, VG, VA};

    // We perform 4 optimizations, after each optimization we classify observation as inlier/outlier
    // At the next optimization, outliers are not included, but at the end they can be classified as inliers again.
    float chi2Mono[4]={12,7.5,5.991,5.991};
    float chi2Stereo[4]={15.6,9.8,7.815,7.815};

    int its[4]={10,10,10,10};

    int nBad = 0;
    int nBadMono = 0;
    int nBadStereo = 0;
    int nInliersMono = 0;
    int nInliersStereo = 0;
    int nInliers = 0;
    for(size_t it=0; it<4; it++)
    {
        optimizer.initializeOptimization(0);
        if(captureTrackingFactors && it == 0)
            CaptureTrackingFactorDiagnostics(
                diagnosticMapEdges, diagnosticLocalEdges,
                diagnosticOrdinarySlamPointEdges,
                diagnosticPersistentMapPointEdges,
                diagnosticPosePriorEdges, diagnosticInertialEdges,
                diagnosticBiasEdges, {}, diagnosticStates, {},
                optimizer.jacobianWorkspace(), true,
                &pFrame->global_map_optimization);
        optimizer.optimize(its[it]);

        nBad = 0;
        nBadMono = 0;
        nBadStereo = 0;
        nInliers = 0;
        nInliersMono = 0;
        nInliersStereo = 0;
        float chi2close = 1.5*chi2Mono[it];

        // For monocular observations
        for(size_t i=0, iend=vpEdgesMono.size(); i<iend; i++)
        {
            EdgeMonoOnlyPose* e = vpEdgesMono[i];

            const size_t idx = vnIndexEdgeMono[i];

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();
            bool bClose = pFrame->mvpMapPoints[idx]->mTrackDepth<10.f;

            if((chi2>chi2Mono[it]&&!bClose)||(bClose && chi2>chi2close)||!e->isDepthPositive())
            {
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1);
                nBadMono++;
            }
            else
            {
                pFrame->mvbOutlier[idx]=false;
                e->setLevel(0);
                nInliersMono++;
            }

            if (it==2)
                e->setRobustKernel(0);
        }

        // For stereo observations
        for(size_t i=0, iend=vpEdgesStereo.size(); i<iend; i++)
        {
            EdgeStereoOnlyPose* e = vpEdgesStereo[i];

            const size_t idx = vnIndexEdgeStereo[i];

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();

            if(chi2>chi2Stereo[it])
            {
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1); // not included in next optimization
                nBadStereo++;
            }
            else
            {
                pFrame->mvbOutlier[idx]=false;
                e->setLevel(0);
                nInliersStereo++;
            }

            if(it==2)
                e->setRobustKernel(0);
        }

        nInliers = nInliersMono + nInliersStereo;
        nBad = nBadMono + nBadStereo;

        // Keep the fixed-map robust loss, including in marginalization.

        if(optimizer.edges().size()<10)
        {
            break;
        }

    }

    if(captureTrackingFactors)
        CaptureTrackingFactorDiagnostics(
            diagnosticMapEdges, diagnosticLocalEdges,
            diagnosticOrdinarySlamPointEdges,
            diagnosticPersistentMapPointEdges,
            diagnosticPosePriorEdges, diagnosticInertialEdges,
            diagnosticBiasEdges, {}, diagnosticStates, {},
            optimizer.jacobianWorkspace(), false,
            &pFrame->global_map_optimization);

    // If not too much tracks, recover not too bad points
    if ((nInliers<30) && !bRecInit)
    {
        nBad=0;
        const float chi2MonoOut = 18.f;
        const float chi2StereoOut = 24.f;
        EdgeMonoOnlyPose* e1;
        EdgeStereoOnlyPose* e2;
        for(size_t i=0, iend=vnIndexEdgeMono.size(); i<iend; i++)
        {
            const size_t idx = vnIndexEdgeMono[i];
            e1 = vpEdgesMono[i];
            e1->computeError();
            if (e1->chi2()<chi2MonoOut)
                pFrame->mvbOutlier[idx]=false;
            else
                nBad++;
        }
        for(size_t i=0, iend=vnIndexEdgeStereo.size(); i<iend; i++)
        {
            const size_t idx = vnIndexEdgeStereo[i];
            e2 = vpEdgesStereo[i];
            e2->computeError();
            if (e2->chi2()<chi2StereoOut)
                pFrame->mvbOutlier[idx]=false;
            else
                nBad++;
        }
    }

    // Build and validate the candidate before installing any state in Frame.
    // A finite but divergent velocity is especially dangerous: the next IMU
    // prediction integrates it into a large pose jump.
    Vector6d b;
    b << VG->estimate(), VA->estimate();
    const IMU::Bias candidateBias(b[3],b[4],b[5],b[0],b[1],b[2]);

    // Carry all current measurements, including the absolute pose, forward
    // exactly once. The keyframe is fixed here, so no Schur step is needed.
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(15, 15);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(15);
    const std::vector<g2o::OptimizableGraph::Vertex*> states = {VP, VV, VG, VA};
    g2o::JacobianWorkspace& workspace = optimizer.jacobianWorkspace();
    AccumulateFrameNormalEquations(ei, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(egr, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(ear, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(globalPosePriorEdge, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(relativePoseEdge, workspace, states, H, gradient);
    for(size_t i=0; i<vpEdgesMono.size(); ++i)
        if(!pFrame->mvbOutlier[vnIndexEdgeMono[i]])
            AccumulateFrameNormalEquations(vpEdgesMono[i], workspace, states, H, gradient);
    for(size_t i=0; i<vpEdgesStereo.size(); ++i)
        if(!pFrame->mvbOutlier[vnIndexEdgeStereo[i]])
            AccumulateFrameNormalEquations(vpEdgesStereo[i], workspace, states, H, gradient);
    for(auto* edge : vpEdgesGlobal)
        AccumulateFrameNormalEquations(edge, workspace, states, H, gradient);

    ConstraintPoseImu* candidatePrior = new ConstraintPoseImu(
        VP->estimate().Rwb, VP->estimate().twb, VV->estimate(),
        VG->estimate(), VA->estimate(), H, gradient);

    const Sophus::SE3f candidateTwb(
        VP->estimate().Rwb.cast<float>(), VP->estimate().twb.cast<float>());
    const Sophus::SE3f candidateTcw =
        pFrame->mImuCalib.mTcb * candidateTwb.inverse();
    double poseTranslationStep = std::numeric_limits<double>::quiet_NaN();
    double poseRotationStep = std::numeric_limits<double>::quiet_NaN();
    const bool poseStepValid = !savedPoseValid ||
        ValidInertialPoseStep(
            savedPose.inverse() * pFrame->mImuCalib.mTcb,
            candidateTwb, &poseTranslationStep, &poseRotationStep);
    const double candidateMapReprojection =
        HasGlobalMapObservations(pPrior)
            ? GlobalMapReprojectionRmseForPose(
                  pFrame, pPrior, candidateTcw)
            : std::numeric_limits<double>::quiet_NaN();
    const bool mapSeedValid = !HasGlobalMapObservations(pPrior) ||
        GlobalMapSeedResidualUsable(
            pFrame->global_map_optimization.reprojection_before_px);
    const bool mapResidualValid = !HasGlobalMapObservations(pPrior) ||
        !GlobalMapReprojectionCatastrophicallyWorsened(
            pFrame->global_map_optimization.reprojection_before_px,
            candidateMapReprojection);

    const bool candidateValid =
        ValidInertialRotation(VP->estimate().Rwb) &&
        VP->estimate().twb.allFinite() && VV->estimate().allFinite() &&
        VV->estimate().norm() < 100.0 &&
        ValidInertialBiasVectors(VG->estimate(), VA->estimate()) &&
        ValidInertialBias(candidateBias) &&
        ValidInertialConstraint(candidatePrior) && poseStepValid &&
        candidateTcw.matrix().allFinite() && mapSeedValid && mapResidualValid;
    TraceInertialCandidate(pFrame, "keyframe", candidateValid,
                             savedVelocity, candidatePrior, poseTranslationStep);
    if(!candidateValid)
    {
        std::cerr << "[Optimizer] rejected invalid last-keyframe inertial "
                     "candidate; falling back to visual/map optimization"
                  << " velocity_norm=" << VV->estimate().norm()
                  << " gyro_bias_norm=" << VG->estimate().norm()
                  << " accel_bias_norm=" << VA->estimate().norm()
                  << " pose_step_m=" << poseTranslationStep
                  << " pose_step_deg=" << poseRotationStep *
                         180.0 / 3.14159265358979323846
                  << " map_rmse_px=" << candidateMapReprojection
                  << " map_rmse_before_px="
                  << pFrame->global_map_optimization.reprojection_before_px
                  << " map_seed_valid=" << (mapSeedValid ? 1 : 0)
                  << std::endl;
        delete candidatePrior;
        return FallbackFromInvalidInertialCandidate(
            pFrame, savedPoseValid, savedPose, savedVelocityValid,
            savedVelocity, savedBias, savedPredBias, savedPrior, pPrior,
            priorEdgeAdded, pRelative, relativeEdgeAdded);
    }

    pFrame->SetImuPoseVelocity(VP->estimate().Rwb.cast<float>(),
                               VP->estimate().twb.cast<float>(),
                               VV->estimate().cast<float>());
    pFrame->mImuBias = candidateBias;
    pFrame->mpcpi = candidatePrior;

    FinishGlobalMapOptimization(pFrame, pPrior, nGlobalMapCorrespondences,
                                duplicateSlamIndices, skippedLocalIndices);
    return nInitialCorrespondences + nGlobalMapCorrespondences - nBad;
}

int Optimizer::PoseInertialOptimizationLastFrame(
    Frame *pFrame, bool bRecInit, const GlobalPosePrior* pPrior,
    bool* priorEdgeAdded, const RelativeMapConstraint* pRelative,
    bool* relativeEdgeAdded)
{
    if(priorEdgeAdded)
        *priorEdgeAdded = false;
    if(relativeEdgeAdded)
        *relativeEdgeAdded = false;

    if(!pFrame)
        return 0;

    // Do not publish a frame-level VI state until the complete candidate has
    // been checked.  This snapshot also lets the visual/map-pixel path take
    // over if the inertial Schur solve becomes numerically unstable.
    const bool savedPoseValid = pFrame->isSet();
    const Sophus::SE3f savedPose = savedPoseValid
        ? pFrame->GetPose() : Sophus::SE3f();
    const bool savedVelocityValid = pFrame->HasVelocity();
    const Eigen::Vector3f savedVelocity = savedVelocityValid
        ? pFrame->GetVelocity() : Eigen::Vector3f::Zero();
    const IMU::Bias savedBias = pFrame->mImuBias;
    const IMU::Bias savedPredBias = pFrame->mPredBias;
    ConstraintPoseImu* const savedPrior = pFrame->mpcpi;

    // Coordinate changes / IMU repropagation can invalidate the previous
    // frame's linearization. Rebuild from the keyframe instead of dereferencing
    // a cleared prior or carrying stale information across coordinate systems.
    if(OptimizerEnvFlag("ROOM_MAPPING_INERTIAL_KEYFRAME_ONLY", false) ||
       !pFrame->mpPrevFrame || !pFrame->mpPrevFrame->mpcpi)
        return PoseInertialOptimizationLastKeyFrame(pFrame, bRecInit,
                                                     pPrior, priorEdgeAdded,
                                                     pRelative,
                                                     relativeEdgeAdded);

    if(!pFrame->mpPrevFrame || !pFrame->mpImuPreintegratedFrame ||
       !pFrame->mpImuPreintegrated || !pFrame->mpPrevFrame->mpcpi)
    {
        std::cerr << "[Optimizer] missing inertial previous-frame anchor; "
                     "falling back to visual pose optimization" << std::endl;
        return PoseOptimization(pFrame, pPrior, priorEdgeAdded,
                                pRelative, relativeEdgeAdded);
    }

    g2o::SparseOptimizer optimizer;
    g2o::BlockSolverX::LinearSolverType * linearSolver;

    linearSolver = new g2o::LinearSolverDense<g2o::BlockSolverX::PoseMatrixType>();

    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmGaussNewton* solver = new g2o::OptimizationAlgorithmGaussNewton(solver_ptr);
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(false);

    int nInitialMonoCorrespondences=0;
    int nInitialStereoCorrespondences=0;
    int nInitialCorrespondences=0;

    const bool hasGlobalMapObservations = HasGlobalMapObservations(pPrior);
    std::vector<int> duplicateSlamIndices;
    std::vector<int> skippedLocalIndices;
    if(hasGlobalMapObservations)
    {
        SeedFrameFromGlobalMapPrior(pFrame, pPrior);
        SynchronizeFrameImuStateWithMapPose(pFrame, pPrior);
    }
    // Set Current Frame vertex
    VertexPose* VP = new VertexPose(pFrame);
    VP->setId(0);
    VP->setFixed(LockPoseToGlobalMap(pPrior));
    optimizer.addVertex(VP);
    VertexVelocity* VV = new VertexVelocity(pFrame);
    VV->setId(1);
    VV->setFixed(false);
    optimizer.addVertex(VV);
    VertexGyroBias* VG = new VertexGyroBias(pFrame);
    VG->setId(2);
    VG->setFixed(false);
    optimizer.addVertex(VG);
    VertexAccBias* VA = new VertexAccBias(pFrame);
    VA->setId(3);
    VA->setFixed(false);
    optimizer.addVertex(VA);

    EdgeRelativePosePriorPose* relativePoseEdge =
        AddRelativePoseConstraintEdge<EdgeRelativePosePriorPose>(
            optimizer, VP, pRelative);
    if(relativeEdgeAdded)
        *relativeEdgeAdded = relativePoseEdge != nullptr;
    const bool captureTrackingFactors = hasGlobalMapObservations ||
        relativePoseEdge != nullptr;
    BeginGlobalMapOptimization(pFrame, pPrior, 3,
                               relativePoseEdge != nullptr);

    // Use the camera-pose prior in the inertial graph itself so the optimized
    // body pose, velocity, and subsequent prediction all remain in the map
    // coordinate system.
    // Persistent map reprojections are the visual measurement; avoid adding
    // the PnP pose as a duplicate factor when they are available.
    EdgeGlobalPosePriorPose* globalPosePriorEdge =
        hasGlobalMapObservations ? nullptr : AddGlobalPosePriorEdge(
            optimizer, VP, pPrior);
    if(priorEdgeAdded)
        *priorEdgeAdded = globalPosePriorEdge != nullptr;

    // Set MapPoint vertices
    const int N = pFrame->N;
    const int Nleft = pFrame->Nleft;
    const bool bRight = (Nleft!=-1);

    vector<EdgeMonoOnlyPose*> vpEdgesMono;
    vector<EdgeStereoOnlyPose*> vpEdgesStereo;
    vector<EdgeMonoOnlyPose*> vpEdgesGlobal;
    vector<size_t> vnIndexEdgeMono;
    vector<size_t> vnIndexEdgeStereo;
    vpEdgesGlobal.reserve(hasGlobalMapObservations ? pPrior->observations.size() : 0);
    vpEdgesMono.reserve(N);
    vpEdgesStereo.reserve(N);
    vnIndexEdgeMono.reserve(N);
    vnIndexEdgeStereo.reserve(N);

    const float thHuberMono = sqrt(5.991);
    const float thHuberStereo = sqrt(7.815);

    {
        unique_lock<mutex> lock(MapPoint::mGlobalMutex);

        for(int i=0; i<N; i++)
        {
            MapPoint* pMP = pFrame->mvpMapPoints[i];
            if(pMP)
            {
                if(hasGlobalMapObservations &&
                   IsDuplicateGlobalObservation(pFrame, pPrior, i))
                {
                    RegisterSkippedLocalObservation(
                        pFrame, pPrior, i, nInitialMonoCorrespondences,
                        duplicateSlamIndices, skippedLocalIndices);
                    continue;
                }
                cv::KeyPoint kpUn;
                // Left monocular observation
                if((!bRight && pFrame->mvuRight[i]<0) || i < Nleft)
                {
                    if(i < Nleft) // pair left-right
                        kpUn = pFrame->mvKeys[i];
                    else
                        kpUn = pFrame->mvKeysUn[i];

                    nInitialMonoCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 0, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        --nInitialMonoCorrespondences;
                        continue;
                    }

                    EdgeMonoOnlyPose* e = new EdgeMonoOnlyPose(pMP->GetWorldPos(),0);

                    e->setVertex(0,VP);
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pFrame->mpCamera->uncertainty2(obs);

                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    optimizer.addEdge(e);

                    vpEdgesMono.push_back(e);
                    vnIndexEdgeMono.push_back(i);
                }
                // Stereo observation
                else if(!bRight)
                {
                    nInitialStereoCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    kpUn = pFrame->mvKeysUn[i];
                    const float kp_ur = pFrame->mvuRight[i];
                    Eigen::Matrix<double,3,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

                    EdgeStereoOnlyPose* e = new EdgeStereoOnlyPose(pMP->GetWorldPos());

                    e->setVertex(0, VP);
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pFrame->mpCamera->uncertainty2(obs.head(2));

                    const float &invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix3d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberStereo);

                    optimizer.addEdge(e);

                    vpEdgesStereo.push_back(e);
                    vnIndexEdgeStereo.push_back(i);
                }

                // Right monocular observation
                if(bRight && i >= Nleft)
                {
                    nInitialMonoCorrespondences++;
                    pFrame->mvbOutlier[i] = false;

                    kpUn = pFrame->mvKeysRight[i - Nleft];
                    Eigen::Matrix<double,2,1> obs;
                    obs << kpUn.pt.x, kpUn.pt.y;
                    if(hasGlobalMapObservations &&
                       GlobalPixelAlreadyObserved(pPrior, 1, kpUn.octave, obs))
                    {
                        duplicateSlamIndices.push_back(i);
                        --nInitialMonoCorrespondences;
                        continue;
                    }

                    EdgeMonoOnlyPose* e = new EdgeMonoOnlyPose(pMP->GetWorldPos(),1);

                    e->setVertex(0,VP);
                    e->setMeasurement(obs);

                    // Add here uncerteinty
                    const float unc2 = pFrame->mpCamera->uncertainty2(obs);

                    const float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave]/unc2;
                    e->setInformation(Eigen::Matrix2d::Identity()*invSigma2);

                    g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
                    e->setRobustKernel(rk);
                    rk->setDelta(thHuberMono);

                    optimizer.addEdge(e);

                    vpEdgesMono.push_back(e);
                    vnIndexEdgeMono.push_back(i);
                }
            }
        }
    }

    nInitialCorrespondences = nInitialMonoCorrespondences + nInitialStereoCorrespondences;

    int nGlobalMapCorrespondences = 0;
    if(hasGlobalMapObservations)
    {
        for(const GlobalMapObservation& observation : pPrior->observations)
        {
            if(!observation.IsFinite()) continue;
            if(observation.camera_index == 1 && !pFrame->mpCamera2) continue;
            auto* edge = new EdgeMonoOnlyPose(
                observation.world_point, observation.camera_index);
            edge->setVertex(0, VP);
            edge->setMeasurement(observation.pixel.cast<double>());
            const float unc2 = (observation.camera_index == 0
                ? pFrame->mpCamera : pFrame->mpCamera2)->uncertainty2(
                    observation.pixel.cast<double>());
            edge->setInformation(Eigen::Matrix2d::Identity() *
                                  observation.information_weight /
                                 std::max(1e-3f, unc2));
            auto* rk = new g2o::RobustKernelHuber;
            edge->setRobustKernel(rk);
            rk->setDelta(std::sqrt(5.991));
            optimizer.addEdge(edge);
            vpEdgesGlobal.push_back(edge);
            ++nGlobalMapCorrespondences;
        }
    }
    const double mapInformationScale = GlobalMapInformationScale(
        SumVisualInformation(vpEdgesMono) +
        SumVisualInformation(vpEdgesStereo),
        SumVisualInformation(vpEdgesGlobal));
    ScaleVisualInformation(vpEdgesGlobal, mapInformationScale *
                           GlobalMapResidualWeight(pPrior));
    if(priorEdgeAdded && nGlobalMapCorrespondences > 0)
        *priorEdgeAdded = true;
    const bool fixMapPose = hasGlobalMapObservations &&
        nGlobalMapCorrespondences >= 6 &&
        OptimizerEnvFlag("ROOM_MAPPING_FIX_MAP_POSE_IN_INERTIAL", false);
    if(fixMapPose)
        VP->setFixed(true);
    // Set Previous Frame Vertex
    Frame* pFp = pFrame->mpPrevFrame;

    VertexPose* VPk = new VertexPose(pFp);
    VPk->setId(4);
    VPk->setFixed(false);
    optimizer.addVertex(VPk);
    VertexVelocity* VVk = new VertexVelocity(pFp);
    VVk->setId(5);
    VVk->setFixed(false);
    optimizer.addVertex(VVk);
    VertexGyroBias* VGk = new VertexGyroBias(pFp);
    VGk->setId(6);
    VGk->setFixed(false);
    optimizer.addVertex(VGk);
    VertexAccBias* VAk = new VertexAccBias(pFp);
    VAk->setId(7);
    VAk->setFixed(false);
    optimizer.addVertex(VAk);

    KeyFrame* gravityReference = pFrame->mpLastKeyFrame
        ? pFrame->mpLastKeyFrame : pFp->mpLastKeyFrame;
    Map* gravityMap = gravityReference ? gravityReference->GetMap() : nullptr;
    const Eigen::Vector3d frameGravity = gravityMap
        ? gravityMap->GetGravity().cast<double>().eval()
        : Eigen::Vector3d(0.0, 0.0, -IMU::GRAVITY_VALUE);
    EdgeInertial* ei = new EdgeInertial(
        pFrame->mpImuPreintegratedFrame, frameGravity);

    ei->setVertex(0, VPk);
    ei->setVertex(1, VVk);
    ei->setVertex(2, VGk);
    ei->setVertex(3, VAk);
    ei->setVertex(4, VP);
    ei->setVertex(5, VV);
    optimizer.addEdge(ei);

    EdgeGyroRW* egr = new EdgeGyroRW();
    egr->setVertex(0,VGk);
    egr->setVertex(1,VG);
    // Both random-walk edges connect the same previous/current frame
    // pair as ei; the keyframe accumulator spans a different interval.
    Eigen::Matrix3d InfoG = pFrame->mpImuPreintegratedFrame->C.block<3,3>(9,9).cast<double>().inverse();
    egr->setInformation(InfoG);
    optimizer.addEdge(egr);

    EdgeAccRW* ear = new EdgeAccRW();
    ear->setVertex(0,VAk);
    ear->setVertex(1,VA);
    Eigen::Matrix3d InfoA = pFrame->mpImuPreintegratedFrame->C.block<3,3>(12,12).cast<double>().inverse();
    ear->setInformation(InfoA);
    optimizer.addEdge(ear);

    EdgePriorPoseImu* ep = nullptr;
    if(!DisableHistoryPriorForAblation(hasGlobalMapObservations))
    {
        ep = new EdgePriorPoseImu(pFp->mpcpi);
        ep->setVertex(0,VPk);
        ep->setVertex(1,VVk);
        ep->setVertex(2,VGk);
        ep->setVertex(3,VAk);
        // This Gaussian already contains the original factors' robust weights.
        // Do not robustify it a second time as if it were a fresh measurement.
        optimizer.addEdge(ep);
    }

    std::vector<g2o::OptimizableGraph::Edge*> diagnosticMapEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticLocalEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticOrdinarySlamPointEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticPersistentMapPointEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticPosePriorEdges;
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticInertialEdges{ei};
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticBiasEdges{egr, ear};
    std::vector<g2o::OptimizableGraph::Edge*> diagnosticHistoryEdges;
    if(ep)
        diagnosticHistoryEdges.push_back(ep);
    AppendDiagnosticEdges(vpEdgesGlobal, diagnosticMapEdges);
    AppendDiagnosticEdges(vpEdgesMono, diagnosticLocalEdges);
    AppendDiagnosticEdges(vpEdgesStereo, diagnosticLocalEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesMono, vnIndexEdgeMono, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    AppendDiagnosticMapPointEdges(
        vpEdgesStereo, vnIndexEdgeStereo, pFrame,
        diagnosticOrdinarySlamPointEdges,
        diagnosticPersistentMapPointEdges);
    if(globalPosePriorEdge)
        diagnosticPosePriorEdges.push_back(globalPosePriorEdge);
    if(relativePoseEdge)
        diagnosticPosePriorEdges.push_back(relativePoseEdge);
    const std::vector<g2o::OptimizableGraph::Vertex*> diagnosticCurrentStates =
        {VP, VV, VG, VA};
    const std::vector<g2o::OptimizableGraph::Vertex*> diagnosticPreviousStates =
        {VPk, VVk, VGk, VAk};

    // We perform 4 optimizations, after each optimization we classify observation as inlier/outlier
    // At the next optimization, outliers are not included, but at the end they can be classified as inliers again.
    const float chi2Mono[4]={5.991,5.991,5.991,5.991};
    const float chi2Stereo[4]={15.6f,9.8f,7.815f,7.815f};
    const int its[4]={10,10,10,10};

    int nBad=0;
    int nBadMono = 0;
    int nBadStereo = 0;
    int nInliersMono = 0;
    int nInliersStereo = 0;
    int nInliers=0;
    for(size_t it=0; it<4; it++)
    {
        optimizer.initializeOptimization(0);
        if(captureTrackingFactors && it == 0)
            CaptureTrackingFactorDiagnostics(
                diagnosticMapEdges, diagnosticLocalEdges,
                diagnosticOrdinarySlamPointEdges,
                diagnosticPersistentMapPointEdges,
                diagnosticPosePriorEdges, diagnosticInertialEdges,
                diagnosticBiasEdges, diagnosticHistoryEdges,
                diagnosticCurrentStates, diagnosticPreviousStates,
                optimizer.jacobianWorkspace(), true,
                &pFrame->global_map_optimization);
        optimizer.optimize(its[it]);

        nBad=0;
        nBadMono = 0;
        nBadStereo = 0;
        nInliers=0;
        nInliersMono=0;
        nInliersStereo=0;
        float chi2close = 1.5*chi2Mono[it];

        for(size_t i=0, iend=vpEdgesMono.size(); i<iend; i++)
        {
            EdgeMonoOnlyPose* e = vpEdgesMono[i];

            const size_t idx = vnIndexEdgeMono[i];
            bool bClose = pFrame->mvpMapPoints[idx]->mTrackDepth<10.f;

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();

            if((chi2>chi2Mono[it]&&!bClose)||(bClose && chi2>chi2close)||!e->isDepthPositive())
            {
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1);
                nBadMono++;
            }
            else
            {
                pFrame->mvbOutlier[idx]=false;
                e->setLevel(0);
                nInliersMono++;
            }

            if (it==2)
                e->setRobustKernel(0);

        }

        for(size_t i=0, iend=vpEdgesStereo.size(); i<iend; i++)
        {
            EdgeStereoOnlyPose* e = vpEdgesStereo[i];

            const size_t idx = vnIndexEdgeStereo[i];

            if(pFrame->mvbOutlier[idx])
            {
                e->computeError();
            }

            const float chi2 = e->chi2();

            if(chi2>chi2Stereo[it])
            {
                pFrame->mvbOutlier[idx]=true;
                e->setLevel(1);
                nBadStereo++;
            }
            else
            {
                pFrame->mvbOutlier[idx]=false;
                e->setLevel(0);
                nInliersStereo++;
            }

            if(it==2)
                e->setRobustKernel(0);
        }

        nInliers = nInliersMono + nInliersStereo;
        nBad = nBadMono + nBadStereo;

        // Keep the fixed-map robust loss, including in marginalization.

        if(optimizer.edges().size()<10)
        {
            break;
        }
    }


    if(captureTrackingFactors)
        CaptureTrackingFactorDiagnostics(
            diagnosticMapEdges, diagnosticLocalEdges,
            diagnosticOrdinarySlamPointEdges,
            diagnosticPersistentMapPointEdges,
            diagnosticPosePriorEdges, diagnosticInertialEdges,
            diagnosticBiasEdges, diagnosticHistoryEdges,
            diagnosticCurrentStates, diagnosticPreviousStates,
            optimizer.jacobianWorkspace(), false,
            &pFrame->global_map_optimization);

    if ((nInliers<30) && !bRecInit)
    {
        nBad=0;
        const float chi2MonoOut = 18.f;
        const float chi2StereoOut = 24.f;
        EdgeMonoOnlyPose* e1;
        EdgeStereoOnlyPose* e2;
        for(size_t i=0, iend=vnIndexEdgeMono.size(); i<iend; i++)
        {
            const size_t idx = vnIndexEdgeMono[i];
            e1 = vpEdgesMono[i];
            e1->computeError();
            if (e1->chi2()<chi2MonoOut)
                pFrame->mvbOutlier[idx]=false;
            else
                nBad++;

        }
        for(size_t i=0, iend=vnIndexEdgeStereo.size(); i<iend; i++)
        {
            const size_t idx = vnIndexEdgeStereo[i];
            e2 = vpEdgesStereo[i];
            e2->computeError();
            if (e2->chi2()<chi2StereoOut)
                pFrame->mvbOutlier[idx]=false;
            else
                nBad++;
        }
    }

    nInliers = nInliersMono + nInliersStereo;


    // Build and validate the candidate before installing any state in Frame.
    // A finite but divergent velocity is especially dangerous: the next IMU
    // prediction integrates it into a large pose jump.
    Vector6d b;
    b << VG->estimate(), VA->estimate();
    const IMU::Bias candidateBias(b[3],b[4],b[5],b[0],b[1],b[2]);

    // Re-linearize the selected factors at their final state. The previous
    // frame contributes only through ep; its original absolute observation is
    // not inserted again. The current observation is added exactly once.
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(30, 30);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(30);
    const std::vector<g2o::OptimizableGraph::Vertex*> states =
        {VPk, VVk, VGk, VAk, VP, VV, VG, VA};
    g2o::JacobianWorkspace& workspace = optimizer.jacobianWorkspace();
    AccumulateFrameNormalEquations(ei, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(egr, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(ear, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(ep, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(globalPosePriorEdge, workspace, states, H, gradient);
    AccumulateFrameNormalEquations(relativePoseEdge, workspace, states, H, gradient);
    for(size_t i=0; i<vpEdgesMono.size(); ++i)
        if(!pFrame->mvbOutlier[vnIndexEdgeMono[i]])
            AccumulateFrameNormalEquations(vpEdgesMono[i], workspace, states, H, gradient);
    for(size_t i=0; i<vpEdgesStereo.size(); ++i)
        if(!pFrame->mvbOutlier[vnIndexEdgeStereo[i]])
            AccumulateFrameNormalEquations(vpEdgesStereo[i], workspace, states, H, gradient);
    for(auto* edge : vpEdgesGlobal)
        AccumulateFrameNormalEquations(edge, workspace, states, H, gradient);

    // Schur-complement the previous frame's Hessian AND linear term. Keeping
    // only H would discard the remaining correction after finite iterations.
    Eigen::SelfAdjointEigenSolver<Matrix15d> eig(
        0.5 * (H.topLeftCorner<15,15>() + H.topLeftCorner<15,15>().transpose()));
    Vector15d inverse = eig.eigenvalues();
    for(int i=0; i<15; ++i)
        inverse[i] = inverse[i] > 1e-6 ? 1.0 / inverse[i] : 0.0;
    const Matrix15d HaaInverse =
        eig.eigenvectors() * inverse.asDiagonal() * eig.eigenvectors().transpose();
    const Matrix15d marginalH = H.bottomRightCorner<15,15>() -
        H.bottomLeftCorner<15,15>() * HaaInverse * H.topRightCorner<15,15>();
    const Vector15d marginalGradient = gradient.tail<15>() -
        H.bottomLeftCorner<15,15>() * HaaInverse * gradient.head<15>();
    ConstraintPoseImu* candidatePrior = new ConstraintPoseImu(
        VP->estimate().Rwb, VP->estimate().twb, VV->estimate(),
        VG->estimate(), VA->estimate(), marginalH, marginalGradient);

    const Sophus::SE3f candidateTwb(
        VP->estimate().Rwb.cast<float>(), VP->estimate().twb.cast<float>());
    const Sophus::SE3f candidateTcw =
        pFrame->mImuCalib.mTcb * candidateTwb.inverse();
    double poseTranslationStep = std::numeric_limits<double>::quiet_NaN();
    double poseRotationStep = std::numeric_limits<double>::quiet_NaN();
    const bool poseStepValid = !savedPoseValid ||
        ValidInertialPoseStep(
            savedPose.inverse() * pFrame->mImuCalib.mTcb,
            candidateTwb, &poseTranslationStep, &poseRotationStep);
    const double candidateMapReprojection =
        HasGlobalMapObservations(pPrior)
            ? GlobalMapReprojectionRmseForPose(
                  pFrame, pPrior, candidateTcw)
            : std::numeric_limits<double>::quiet_NaN();
    const bool mapSeedValid = !HasGlobalMapObservations(pPrior) ||
        GlobalMapSeedResidualUsable(
            pFrame->global_map_optimization.reprojection_before_px);
    const bool mapResidualValid = !HasGlobalMapObservations(pPrior) ||
        !GlobalMapReprojectionCatastrophicallyWorsened(
            pFrame->global_map_optimization.reprojection_before_px,
            candidateMapReprojection);

    const bool candidateValid =
        ValidInertialRotation(VP->estimate().Rwb) &&
        VP->estimate().twb.allFinite() && VV->estimate().allFinite() &&
        VV->estimate().norm() < 100.0 &&
        ValidInertialBiasVectors(VG->estimate(), VA->estimate()) &&
        ValidInertialBias(candidateBias) &&
        ValidInertialConstraint(candidatePrior) && poseStepValid &&
        candidateTcw.matrix().allFinite() && mapSeedValid && mapResidualValid;
    TraceInertialCandidate(pFrame, "previous", candidateValid,
                             savedVelocity, candidatePrior, poseTranslationStep);
    if(!candidateValid)
    {
        std::cerr << "[Optimizer] rejected invalid last-frame inertial "
                     "candidate; falling back to visual/map optimization"
                  << " velocity_norm=" << VV->estimate().norm()
                  << " gyro_bias_norm=" << VG->estimate().norm()
                  << " accel_bias_norm=" << VA->estimate().norm()
                  << " pose_step_m=" << poseTranslationStep
                  << " pose_step_deg=" << poseRotationStep *
                         180.0 / 3.14159265358979323846
                  << " map_rmse_px=" << candidateMapReprojection
                  << " map_rmse_before_px="
                  << pFrame->global_map_optimization.reprojection_before_px
                  << " map_seed_valid=" << (mapSeedValid ? 1 : 0)
                  << std::endl;
        delete candidatePrior;
        return FallbackFromInvalidInertialCandidate(
            pFrame, savedPoseValid, savedPose, savedVelocityValid,
            savedVelocity, savedBias, savedPredBias, savedPrior, pPrior,
            priorEdgeAdded, pRelative, relativeEdgeAdded);
    }

    pFrame->SetImuPoseVelocity(VP->estimate().Rwb.cast<float>(),
                               VP->estimate().twb.cast<float>(),
                               VV->estimate().cast<float>());
    pFrame->mImuBias = candidateBias;
    pFrame->mpcpi = candidatePrior;
    delete pFp->mpcpi;
    pFp->mpcpi = NULL;

    FinishGlobalMapOptimization(pFrame, pPrior, nGlobalMapCorrespondences,
                                duplicateSlamIndices, skippedLocalIndices);
    return nInitialCorrespondences + nGlobalMapCorrespondences - nBad;
}

void Optimizer::OptimizeEssentialGraph4DoF(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
                                       const LoopClosing::KeyFrameAndPose &NonCorrectedSim3,
                                       const LoopClosing::KeyFrameAndPose &CorrectedSim3,
                                       const map<KeyFrame *, set<KeyFrame *> > &LoopConnections)
{
    typedef g2o::BlockSolver< g2o::BlockSolverTraits<4, 4> > BlockSolver_4_4;

    // Setup optimizer
    g2o::SparseOptimizer optimizer;
    NativeMapReprojectionGraph jointMap(optimizer);
    optimizer.setVerbose(false);
    g2o::BlockSolverX::LinearSolverType * linearSolver =
            new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();
    g2o::BlockSolverX * solver_ptr = new g2o::BlockSolverX(linearSolver);

    g2o::OptimizationAlgorithmLevenberg* solver = new g2o::OptimizationAlgorithmLevenberg(solver_ptr);

    optimizer.setAlgorithm(solver);

    const vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    const vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();

    KeyFrameGlobalPriorMap globalPriors;
    uint64_t coordinateMapId = std::numeric_limits<uint64_t>::max();
    const uint64_t coordinateRevision = SnapshotKeyFrameGlobalPriors(
        vpKFs, pMap, &globalPriors, &coordinateMapId);
    const unsigned int nMaxKFid = pMap->GetMaxKFid();

    vector<g2o::Sim3,Eigen::aligned_allocator<g2o::Sim3> > vScw(nMaxKFid+1);
    vector<g2o::Sim3,Eigen::aligned_allocator<g2o::Sim3> > vCorrectedSwc(nMaxKFid+1);

    vector<VertexPose4DoF*> vpVertices(nMaxKFid+1);

    const int minFeat = 100;
    // Set KeyFrame vertices
    for(size_t i=0, iend=vpKFs.size(); i<iend;i++)
    {
        KeyFrame* pKF = vpKFs[i];
        if(pKF->isBad())
            continue;

        VertexPose4DoF* V4DoF;

        const int nIDi = pKF->mnId;

        LoopClosing::KeyFrameAndPose::const_iterator it = CorrectedSim3.find(pKF);

        if(it!=CorrectedSim3.end())
        {
            vScw[nIDi] = it->second;
            const g2o::Sim3 Swc = it->second.inverse();
            Eigen::Matrix3d Rwc = Swc.rotation().toRotationMatrix();
            Eigen::Vector3d twc = Swc.translation();
            V4DoF = new VertexPose4DoF(Rwc, twc, pKF);
        }
        else
        {
            Sophus::SE3d Tcw = pKF->GetPose().cast<double>();
            g2o::Sim3 Siw(Tcw.unit_quaternion(),Tcw.translation(),1.0);

            vScw[nIDi] = Siw;
            V4DoF = new VertexPose4DoF(pKF);
        }

        V4DoF->SetGravity(pMap->GetGravity().cast<double>());
        // Defer the gauge anchor until an absolute edge is really in the graph.
        V4DoF->setFixed(false);

        V4DoF->setId(nIDi);
        V4DoF->setMarginalized(false);

        optimizer.addVertex(V4DoF);
        vpVertices[nIDi]=V4DoF;
    }
    int nGlobalPosePriorEdges = 0;
    for(KeyFrame* pKF : vpKFs)
    {
        if(!pKF || pKF->isBad()) continue;
        const auto it = globalPriors.find(pKF);
        if(it != globalPriors.end() && AddEssentialGlobalPosePrior(
               optimizer, vpVertices[pKF->mnId], &it->second, pKF, &jointMap))
            ++nGlobalPosePriorEdges;
    }
    if((nGlobalPosePriorEdges == 0 || jointMap.HasRelations()) && pLoopKF)
    {
        g2o::OptimizableGraph::Vertex* loopVertex =
            optimizer.vertex(pLoopKF->mnId);
        if(loopVertex)
            loopVertex->setFixed(true);
    }
    set<pair<long unsigned int,long unsigned int> > sInsertedEdges;

    // Edge used in posegraph has still 6Dof, even if updates of camera poses are just in 4DoF
    Eigen::Matrix<double,6,6> matLambda = Eigen::Matrix<double,6,6>::Identity();
    matLambda(0,0) = 1e3;
    matLambda(1,1) = 1e3;
    matLambda(0,0) = 1e3;

    // Set Loop edges
    Edge4DoF* e_loop;
    for(map<KeyFrame *, set<KeyFrame *> >::const_iterator mit = LoopConnections.begin(), mend=LoopConnections.end(); mit!=mend; mit++)
    {
        KeyFrame* pKF = mit->first;
        const long unsigned int nIDi = pKF->mnId;
        const set<KeyFrame*> &spConnections = mit->second;
        const g2o::Sim3 Siw = vScw[nIDi];

        for(set<KeyFrame*>::const_iterator sit=spConnections.begin(), send=spConnections.end(); sit!=send; sit++)
        {
            const long unsigned int nIDj = (*sit)->mnId;
            if((nIDi!=pCurKF->mnId || nIDj!=pLoopKF->mnId) && pKF->GetWeight(*sit)<minFeat)
                continue;

            const g2o::Sim3 Sjw = vScw[nIDj];
            const g2o::Sim3 Sij = Siw * Sjw.inverse();
            Eigen::Matrix4d Tij;
            Tij.block<3,3>(0,0) = Sij.rotation().toRotationMatrix();
            Tij.block<3,1>(0,3) = Sij.translation();
            Tij(3,3) = 1.;

            Edge4DoF* e = new Edge4DoF(Tij);
            e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));

            e->information() = matLambda;
            e_loop = e;
            optimizer.addEdge(e);

            sInsertedEdges.insert(make_pair(min(nIDi,nIDj),max(nIDi,nIDj)));
        }
    }

    // 1. Set normal edges
    for(size_t i=0, iend=vpKFs.size(); i<iend; i++)
    {
        KeyFrame* pKF = vpKFs[i];

        const int nIDi = pKF->mnId;

        g2o::Sim3 Siw;

        // Use noncorrected poses for posegraph edges
        LoopClosing::KeyFrameAndPose::const_iterator iti = NonCorrectedSim3.find(pKF);

        if(iti!=NonCorrectedSim3.end())
            Siw = iti->second;
        else
            Siw = vScw[nIDi];

        // 1.1.0 Spanning tree edge
        KeyFrame* pParentKF = static_cast<KeyFrame*>(NULL);
        if(pParentKF)
        {
            int nIDj = pParentKF->mnId;

            g2o::Sim3 Swj;

            LoopClosing::KeyFrameAndPose::const_iterator itj = NonCorrectedSim3.find(pParentKF);

            if(itj!=NonCorrectedSim3.end())
                Swj = (itj->second).inverse();
            else
                Swj =  vScw[nIDj].inverse();

            g2o::Sim3 Sij = Siw * Swj;
            Eigen::Matrix4d Tij;
            Tij.block<3,3>(0,0) = Sij.rotation().toRotationMatrix();
            Tij.block<3,1>(0,3) = Sij.translation();
            Tij(3,3)=1.;

            Edge4DoF* e = new Edge4DoF(Tij);
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
            e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
            e->information() = matLambda;
            optimizer.addEdge(e);
        }

        // 1.1.1 Inertial edges
        KeyFrame* prevKF = pKF->mPrevKF;
        if(prevKF)
        {
            int nIDj = prevKF->mnId;

            g2o::Sim3 Swj;

            LoopClosing::KeyFrameAndPose::const_iterator itj = NonCorrectedSim3.find(prevKF);

            if(itj!=NonCorrectedSim3.end())
                Swj = (itj->second).inverse();
            else
                Swj =  vScw[nIDj].inverse();

            g2o::Sim3 Sij = Siw * Swj;
            Eigen::Matrix4d Tij;
            Tij.block<3,3>(0,0) = Sij.rotation().toRotationMatrix();
            Tij.block<3,1>(0,3) = Sij.translation();
            Tij(3,3)=1.;

            Edge4DoF* e = new Edge4DoF(Tij);
            e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
            e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
            e->information() = matLambda;
            optimizer.addEdge(e);
        }

        // 1.2 Loop edges
        const set<KeyFrame*> sLoopEdges = pKF->GetLoopEdges();
        for(set<KeyFrame*>::const_iterator sit=sLoopEdges.begin(), send=sLoopEdges.end(); sit!=send; sit++)
        {
            KeyFrame* pLKF = *sit;
            if(pLKF->mnId<pKF->mnId)
            {
                g2o::Sim3 Swl;

                LoopClosing::KeyFrameAndPose::const_iterator itl = NonCorrectedSim3.find(pLKF);

                if(itl!=NonCorrectedSim3.end())
                    Swl = itl->second.inverse();
                else
                    Swl = vScw[pLKF->mnId].inverse();

                g2o::Sim3 Sil = Siw * Swl;
                Eigen::Matrix4d Til;
                Til.block<3,3>(0,0) = Sil.rotation().toRotationMatrix();
                Til.block<3,1>(0,3) = Sil.translation();
                Til(3,3) = 1.;

                Edge4DoF* e = new Edge4DoF(Til);
                e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pLKF->mnId)));
                e->information() = matLambda;
                optimizer.addEdge(e);
            }
        }

        // 1.3 Covisibility graph edges
        const vector<KeyFrame*> vpConnectedKFs = pKF->GetCovisiblesByWeight(minFeat);
        for(vector<KeyFrame*>::const_iterator vit=vpConnectedKFs.begin(); vit!=vpConnectedKFs.end(); vit++)
        {
            KeyFrame* pKFn = *vit;
            if(pKFn && pKFn!=pParentKF && pKFn!=prevKF && pKFn!=pKF->mNextKF && !pKF->hasChild(pKFn) && !sLoopEdges.count(pKFn))
            {
                if(!pKFn->isBad() && pKFn->mnId<pKF->mnId)
                {
                    if(sInsertedEdges.count(make_pair(min(pKF->mnId,pKFn->mnId),max(pKF->mnId,pKFn->mnId))))
                        continue;

                    g2o::Sim3 Swn;

                    LoopClosing::KeyFrameAndPose::const_iterator itn = NonCorrectedSim3.find(pKFn);

                    if(itn!=NonCorrectedSim3.end())
                        Swn = itn->second.inverse();
                    else
                        Swn = vScw[pKFn->mnId].inverse();

                    g2o::Sim3 Sin = Siw * Swn;
                    Eigen::Matrix4d Tin;
                    Tin.block<3,3>(0,0) = Sin.rotation().toRotationMatrix();
                    Tin.block<3,1>(0,3) = Sin.translation();
                    Tin(3,3) = 1.;
                    Edge4DoF* e = new Edge4DoF(Tin);
                    e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
                    e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFn->mnId)));
                    e->information() = matLambda;
                    optimizer.addEdge(e);
                }
            }
        }
    }

    optimizer.initializeOptimization();
    optimizer.computeActiveErrors();
    optimizer.optimize(20);
    if(!RefineFixedMapReprojections(optimizer, 20)) return;

    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    if(!IsCurrentMapCoordinateSnapshot(
           pMap, coordinateMapId, coordinateRevision))
        return;

    if(!jointMap.Commit()) return;

    // SE3 Pose Recovering. Sim3:[sR t;0 1] -> SE3:[R t/s;0 1]
    for(size_t i=0;i<vpKFs.size();i++)
    {
        KeyFrame* pKFi = vpKFs[i];

        const int nIDi = pKFi->mnId;

        VertexPose4DoF* Vi = static_cast<VertexPose4DoF*>(optimizer.vertex(nIDi));
        Eigen::Matrix3d Ri = Vi->estimate().Rcw[0];
        Eigen::Vector3d ti = Vi->estimate().tcw[0];

        g2o::Sim3 CorrectedSiw = g2o::Sim3(Ri,ti,1.);
        vCorrectedSwc[nIDi]=CorrectedSiw.inverse();

        Sophus::SE3d Tiw(CorrectedSiw.rotation(),CorrectedSiw.translation());
        pKFi->SetPose(Tiw.cast<float>());
    }

    // Correct points. Transform to "non-optimized" reference keyframe pose and transform back with optimized pose
    for(size_t i=0, iend=vpMPs.size(); i<iend; i++)
    {
        MapPoint* pMP = vpMPs[i];

        if(pMP->isBad())
            continue;

        int nIDr;

        KeyFrame* pRefKF = pMP->GetReferenceKeyFrame();
        nIDr = pRefKF->mnId;

        g2o::Sim3 Srw = vScw[nIDr];
        g2o::Sim3 correctedSwr = vCorrectedSwc[nIDr];

        Eigen::Matrix<double,3,1> eigP3Dw = pMP->GetWorldPos().cast<double>();
        Eigen::Matrix<double,3,1> eigCorrectedP3Dw = correctedSwr.map(Srw.map(eigP3Dw));
        pMP->SetWorldPos(eigCorrectedP3Dw.cast<float>());

        pMP->UpdateNormalAndDepth();
    }
    pMap->IncreaseChangeIndex();
    // Keep the coordinate revision in the same update-lock critical section
    // as the 4-DoF pose-graph result installation.
    pMap->InformCoordinateRevision();
}

} //namespace ORB_SLAM
