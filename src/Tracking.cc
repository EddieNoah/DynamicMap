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


#include "Tracking.h"
#include "LocalizationRecoveryPolicy.h"

#include "ORBmatcher.h"
#include "FrameDrawer.h"
#include "Converter.h"
#include "G2oTypes.h"
#include "Optimizer.h"
#include "Pinhole.h"
#include "KannalaBrandt8.h"
#include "MLPnPsolver.h"
#include "GeometricTools.h"
#include "TrajectoryScaleCorrection.h"
#include "VisualMetricImuReset.h"
#include "FixedScaleImuCommit.h"
#include "PostScanLocalMapSnapshot.h"

#include <opencv2/rgbd.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <functional>
#include <memory>
#include <set>

#include <Eigen/SVD>
#include <Eigen/Geometry>

#include <mutex>
#include <chrono>
#include <cstdlib>
#include <cctype>


using namespace std;

namespace ORB_SLAM3
{

namespace
{

class ScopeExit
{
public:
    explicit ScopeExit(std::function<void()> action)
        : action_(std::move(action)) {}
    ~ScopeExit() { if(action_) action_(); }
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;

private:
    std::function<void()> action_;
};

bool TrackingEnvFlag(const char* name, const bool defaultValue)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    std::string value(raw);
    for(char& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if(value == "0" || value == "false" || value == "off" || value == "no")
        return false;
    if(value == "1" || value == "true" || value == "on" || value == "yes")
        return true;
    return defaultValue;
}

bool FiniteInertialBias(const IMU::Bias& bias)
{
    return std::isfinite(bias.bax) && std::isfinite(bias.bay) &&
           std::isfinite(bias.baz) && std::isfinite(bias.bwx) &&
           std::isfinite(bias.bwy) && std::isfinite(bias.bwz);
}

bool FiniteMarginalPrior(const ConstraintPoseImu* prior)
{
    return prior && prior->Rwb.allFinite() && prior->twb.allFinite() &&
           prior->vwb.allFinite() && prior->bg.allFinite() &&
           prior->ba.allFinite() && prior->H.allFinite() &&
           prior->gradient.allFinite();
}

RelativeMapConstraint RelativeConstraintForOptimization(
    const RelativeMapConstraint& input)
{
    RelativeMapConstraint result = input;
    // Both endpoint matches have already passed the localizer's acceptance
    // gates. Apply the same stricter quality rule to the first optimization
    // and to a recovery that actually needs a fresh optimization.
    const bool highQualityMatches = input.previous_inliers >= 25 &&
        input.current_inliers >= 25 &&
        std::isfinite(input.previous_reprojection_rmse_px) &&
        std::isfinite(input.current_reprojection_rmse_px) &&
        input.previous_reprojection_rmse_px <= 2.5 &&
        input.current_reprojection_rmse_px <= 2.5;
    result.robust_kernel_enabled = !highQualityMatches;
    return result;
}

std::vector<Frame*> LiveFrameAliases(std::vector<Frame*> pendingFrames)
{
    std::vector<Frame*> frames;
    std::set<Frame*> seen;
    while(!pendingFrames.empty())
    {
        Frame* frame = pendingFrames.back();
        pendingFrames.pop_back();
        if(!frame || !seen.insert(frame).second)
            continue;
        frames.push_back(frame);
        if(frame->mpPrevFrame)
            pendingFrames.push_back(frame->mpPrevFrame);
    }
    return frames;
}

bool RelativeMapConstraintResidual(
    const RelativeMapConstraint& constraint,
    const Sophus::SE3f& cameraFromLocal,
    double* translationResidualM,
    double* rotationResidualRad)
{
    if(!translationResidualM || !rotationResidualRad ||
       !constraint.IsFinite() || !cameraFromLocal.matrix().allFinite())
        return false;

    const Sophus::SE3f predictedPreviousFromCurrent =
        constraint.previous_camera_from_local * cameraFromLocal.inverse();
    const Sophus::SE3f error =
        constraint.previous_camera_from_current_camera.inverse() *
        predictedPreviousFromCurrent;
    if(!error.matrix().allFinite())
        return false;
    const double translation = error.translation().norm();
    const double rotation = error.so3().log().norm();
    if(!std::isfinite(translation) || !std::isfinite(rotation))
        return false;
    *translationResidualM = translation;
    *rotationResidualRad = rotation;
    return true;
}

// Factor ablation is deliberately an environment-only experiment switch.
// Keeping it out of the normal runtime configuration makes the default path
// identical to the regular tracker while allowing same-frame comparisons.
std::string TrackingFactorAblationMode()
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

int TrackingEnvInt(const char* name, const int defaultValue,
                   const int minimum, const int maximum)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if(end == raw || *end != '\0')
        return defaultValue;
    return static_cast<int>(std::max<long>(minimum,
        std::min<long>(maximum, parsed)));
}

double TrackingEnvDouble(const char* name, const double defaultValue,
                         const double minimum, const double maximum)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    char* end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if(end == raw || *end != '\0' || !std::isfinite(parsed))
        return defaultValue;
    return std::max(minimum, std::min(maximum, parsed));
}

// Count fixed-map observations that remain geometrically consistent with the
// optimized frame pose.  These observations are not stored in
// Frame::mvpMapPoints, so TrackLocalMap() must validate them separately
// before using them as ordinary tracking support.
int CountGlobalMapInliers(Frame& frame,
                          const GlobalPosePrior* prior)
{
    if(!prior || !prior->IsFinite() || prior->observations.empty() ||
       !frame.isSet())
        return 0;

    const Sophus::SE3f leftPose = frame.GetPose();
    if(!leftPose.matrix().allFinite())
        return 0;

    int inliers = 0;
    for(const GlobalMapObservation& observation : prior->observations)
    {
        GeometricCamera* camera = nullptr;
        Sophus::SE3f cameraPose = leftPose;
        if(observation.camera_index == 0)
        {
            camera = frame.mpCamera;
        }
        else if(observation.camera_index == 1 && frame.mpCamera2)
        {
            camera = frame.mpCamera2;
            cameraPose = frame.GetRelativePoseTrl() * leftPose;
        }
        if(!camera || !cameraPose.matrix().allFinite())
            continue;

        const Eigen::Vector3d cameraPoint =
            (cameraPose * observation.world_point).cast<double>();
        if(!cameraPoint.allFinite() || cameraPoint.z() <= 0.0)
            continue;

        const Eigen::Vector2d residual =
            camera->project(cameraPoint) - observation.pixel.cast<double>();
        const double chi2 = residual.squaredNorm() *
            static_cast<double>(observation.information_weight);
        if(std::isfinite(chi2) && chi2 <= 5.991)
            ++inliers;
    }
    return inliers;
}

bool IsInertialSensor(const int sensor)
{
    return sensor == System::IMU_MONOCULAR ||
           sensor == System::IMU_STEREO ||
           sensor == System::IMU_RGBD;
}

float TrackingMatrixValue(const cv::Mat& matrix, const int row, const int col)
{
    if(matrix.type() == CV_32F)
        return matrix.at<float>(row, col);
    if(matrix.type() == CV_64F)
        return static_cast<float>(matrix.at<double>(row, col));
    return std::numeric_limits<float>::quiet_NaN();
}

Eigen::Matrix4f TrackingCvToEigen(const cv::Mat& matrix)
{
    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    if(matrix.rows != 4 || matrix.cols != 4 ||
       (matrix.type() != CV_32F && matrix.type() != CV_64F))
        return Eigen::Matrix4f::Constant(
            std::numeric_limits<float>::quiet_NaN());

    for(int row = 0; row < 4; ++row)
        for(int col = 0; col < 4; ++col)
            result(row, col) = TrackingMatrixValue(matrix, row, col);
    return result;
}

cv::Mat TrackingEigenToCv(const Eigen::Matrix4f& matrix)
{
    cv::Mat result(4, 4, CV_64F);
    for(int row = 0; row < 4; ++row)
        for(int col = 0; col < 4; ++col)
            result.at<double>(row, col) =
                static_cast<double>(matrix(row, col));
    return result;
}

float TrackingRotationDegrees(const Eigen::Matrix4f& transform)
{
    if(!transform.allFinite())
        return std::numeric_limits<float>::infinity();
    const Eigen::Matrix3f rotation = transform.block<3, 3>(0, 0);
    if(!rotation.allFinite())
        return std::numeric_limits<float>::infinity();
    const float cosine = std::max(-1.0f, std::min(1.0f,
        (rotation.trace() - 1.0f) * 0.5f));
    return std::acos(cosine) * 180.0f /
        3.14159265358979323846f;
}

bool TrackingIsRigidTransform(const Eigen::Matrix4f& transform)
{
    if(!transform.allFinite()) return false;
    const Eigen::Matrix3f rotation = transform.block<3, 3>(0, 0);
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    return std::isfinite(orthogonality) &&
           orthogonality < 0.15f &&
           std::isfinite(rotation.determinant()) &&
           rotation.determinant() > 0.75f &&
           rotation.determinant() < 1.25f &&
           std::abs(transform(3, 0)) < 1e-3f &&
           std::abs(transform(3, 1)) < 1e-3f &&
           std::abs(transform(3, 2)) < 1e-3f &&
           std::abs(transform(3, 3) - 1.0f) < 1e-3f;
}

// Depth odometry can return a matrix that is numerically close to SE(3), but
// not exactly orthogonal. Sophus rejects that input, so project accepted
// estimates back to the nearest proper rotation before using them as poses.
bool TrackingOrthonormalizeTransform(Eigen::Matrix4f& transform)
{
    if(!TrackingIsRigidTransform(transform))
        return false;

    const Eigen::Matrix3f rotation = transform.block<3, 3>(0, 0);
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        rotation, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if(!svd.matrixU().allFinite() || !svd.matrixV().allFinite())
        return false;

    Eigen::Matrix3f projected = svd.matrixU() * svd.matrixV().transpose();
    if(projected.determinant() < 0.0f)
    {
        Eigen::Matrix3f u = svd.matrixU();
        u.col(2) *= -1.0f;
        projected = u * svd.matrixV().transpose();
    }
    if(!projected.allFinite() || projected.determinant() <= 0.0f)
        return false;

    transform.block<3, 3>(0, 0) = projected;
    transform(3, 0) = 0.0f;
    transform(3, 1) = 0.0f;
    transform(3, 2) = 0.0f;
    transform(3, 3) = 1.0f;
    return TrackingIsRigidTransform(transform);
}

// Interpolate two short SE(3) increments without relying on a particular
// Sophus logarithm implementation.  Recovery runs while the visual tracker
// has no reliable correspondences, so a bounded blend is preferable to
// accepting an isolated ICP jump verbatim.
Eigen::Matrix4f TrackingInterpolateTransform(
    const Eigen::Matrix4f& from,
    const Eigen::Matrix4f& to,
    const float alpha)
{
    if(!TrackingIsRigidTransform(from) || !TrackingIsRigidTransform(to))
        return Eigen::Matrix4f::Constant(
            std::numeric_limits<float>::quiet_NaN());

    const float boundedAlpha = std::max(0.0f, std::min(1.0f, alpha));
    Eigen::Quaternionf fromQuaternion(from.block<3, 3>(0, 0));
    Eigen::Quaternionf toQuaternion(to.block<3, 3>(0, 0));
    if(!fromQuaternion.coeffs().allFinite() ||
       !toQuaternion.coeffs().allFinite())
        return Eigen::Matrix4f::Constant(
            std::numeric_limits<float>::quiet_NaN());

    fromQuaternion.normalize();
    toQuaternion.normalize();
    if(fromQuaternion.dot(toQuaternion) < 0.0f)
        toQuaternion.coeffs() *= -1.0f;

    const Eigen::Quaternionf blended =
        fromQuaternion.slerp(boundedAlpha, toQuaternion).normalized();
    Eigen::Matrix4f result = Eigen::Matrix4f::Identity();
    result.block<3, 3>(0, 0) = blended.toRotationMatrix();
    result.block<3, 1>(0, 3) =
        (1.0f - boundedAlpha) * from.block<3, 1>(0, 3) +
        boundedAlpha * to.block<3, 1>(0, 3);
    return result;
}

float TrackingTransformTranslationDifference(
    const Eigen::Matrix4f& first,
    const Eigen::Matrix4f& second)
{
    if(!TrackingIsRigidTransform(first) ||
       !TrackingIsRigidTransform(second))
        return std::numeric_limits<float>::infinity();
    return (first.block<3, 1>(0, 3) -
            second.block<3, 1>(0, 3)).norm();
}

float TrackingTransformRotationDifferenceDegrees(
    const Eigen::Matrix4f& first,
    const Eigen::Matrix4f& second)
{
    if(!TrackingIsRigidTransform(first) ||
       !TrackingIsRigidTransform(second))
        return std::numeric_limits<float>::infinity();
    const Eigen::Matrix3f relative =
        first.block<3, 3>(0, 0) *
        second.block<3, 3>(0, 0).transpose();
    Eigen::Matrix4f rotationOnly = Eigen::Matrix4f::Identity();
    rotationOnly.block<3, 3>(0, 0) = relative;
    return TrackingRotationDegrees(rotationOnly);
}

// Opt-in, bounded diagnostics for locating pose changes inside Tracking.
// This is deliberately stdout-only so normal runs pay no file-I/O cost and
// retain exactly the same tracking path when the switch is unset.
void TraceTrackingStage(const char* stage, const Frame& frame,
                        const Frame* previous, const int state,
                        const bool accepted, const int matches,
                        const int secondaryMatches)
{
    static const bool enabled = TrackingEnvFlag(
        "ROOM_MAPPING_TRACKING_STAGE_TRACE", false);
    if(!enabled)
        return;
    static const int firstFrame = TrackingEnvInt(
        "ROOM_MAPPING_TRACKING_STAGE_TRACE_START", 0, 0,
        std::numeric_limits<int>::max());
    static const int lastFrame = TrackingEnvInt(
        "ROOM_MAPPING_TRACKING_STAGE_TRACE_END",
        std::numeric_limits<int>::max(), 0,
        std::numeric_limits<int>::max());
    if(frame.mnId < static_cast<unsigned long>(firstFrame) ||
       frame.mnId > static_cast<unsigned long>(lastFrame))
        return;

    Eigen::Vector3f position = Eigen::Vector3f::Constant(
        std::numeric_limits<float>::quiet_NaN());
    Eigen::Vector3f previousPosition = position;
    float translationStep = std::numeric_limits<float>::quiet_NaN();
    float rotationStep = std::numeric_limits<float>::quiet_NaN();
    if(frame.isSet() && frame.GetPose().matrix().allFinite())
        position = frame.GetPose().inverse().translation();
    if(previous && previous->isSet() &&
       previous->GetPose().matrix().allFinite())
    {
        previousPosition = previous->GetPose().inverse().translation();
        if(position.allFinite())
            translationStep = (position - previousPosition).norm();
        const Eigen::Matrix3f relativeRotation =
            frame.GetPose().rotationMatrix() *
            previous->GetPose().rotationMatrix().transpose();
        const float cosine = std::max(-1.0f, std::min(1.0f,
            (relativeRotation.trace() - 1.0f) * 0.5f));
        rotationStep = std::acos(cosine) * 180.0f /
            3.14159265358979323846f;
    }

    Eigen::Vector3f velocity = Eigen::Vector3f::Constant(
        std::numeric_limits<float>::quiet_NaN());
    if(frame.HasVelocity())
        velocity = frame.GetVelocity();
    const float framePreintegrationDt = frame.mpImuPreintegratedFrame
        ? frame.mpImuPreintegratedFrame->dT
        : std::numeric_limits<float>::quiet_NaN();
    const float keyframePreintegrationDt = frame.mpImuPreintegrated
        ? frame.mpImuPreintegrated->dT
        : std::numeric_limits<float>::quiet_NaN();

    std::cout << "[TrackingStage] frame=" << frame.mnId
              << " stage=" << stage
              << " state=" << state
              << " accepted=" << accepted
              << " matches=" << matches
              << " secondary=" << secondaryMatches
              << " pose=" << frame.isSet()
              << " p=" << position.transpose()
              << " step_m=" << translationStep
              << " step_deg=" << rotationStep
              << " velocity=" << velocity.transpose()
              << " speed=" << (velocity.allFinite()
                    ? velocity.norm()
                    : std::numeric_limits<float>::quiet_NaN())
              << " frame_dt=" << framePreintegrationDt
              << " keyframe_dt=" << keyframePreintegrationDt
              << " mpcpi=" << (frame.mpcpi != nullptr)
              << " prev_mpcpi="
              << (frame.mpPrevFrame && frame.mpPrevFrame->mpcpi)
              << " direct_map=" << frame.global_map_pose_valid
              << " persistent_map=" << frame.persistent_map_pose_valid
              << " map_id=" << frame.persistent_map_id
              << " revision=" << frame.persistent_map_revision
              << std::endl;
}

Sophus::SE3f TrackingEigenToSophus(const Eigen::Matrix4f& transform)
{
    return Sophus::SE3f(transform.block<3, 3>(0, 0),
                        transform.block<3, 1>(0, 3));
}

float TrackingDepthValue(const cv::Mat& depth, const int row, const int col)
{
    if(depth.type() == CV_32F)
        return depth.at<float>(row, col);
    if(depth.type() == CV_64F)
        return static_cast<float>(depth.at<double>(row, col));
    if(depth.type() == CV_16U)
        return static_cast<float>(depth.at<uint16_t>(row, col));
    return -1.0f;
}

float TrackingQuantile(std::vector<float> values, const float quantile)
{
    values.erase(std::remove_if(values.begin(), values.end(),
        [](const float value) { return !std::isfinite(value); }),
        values.end());
    if(values.empty())
        return std::numeric_limits<float>::infinity();
    const float bounded = std::max(0.0f, std::min(1.0f, quantile));
    const size_t index = static_cast<size_t>(std::lround(
        bounded * static_cast<float>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

struct TrackingRgbdDepthAgreement
{
    int source_valid = 0;
    int projected_valid = 0;
    int consistent = 0;
    std::vector<float> residuals;
};

TrackingRgbdDepthAgreement EvaluateTrackingRgbdMotion(
    const cv::Mat& sourceDepth,
    const cv::Mat& targetDepth,
    const Eigen::Matrix4f& sourceToTarget,
    const cv::Mat& cameraMatrix,
    const float minimumDepth,
    const float maximumDepth,
    const float maximumResidual,
    const float relativeResidual,
    const int sampleStep)
{
    TrackingRgbdDepthAgreement result;
    if(sourceDepth.empty() || targetDepth.empty() ||
       sourceDepth.size() != targetDepth.size() ||
       cameraMatrix.rows != 3 || cameraMatrix.cols != 3 ||
       !TrackingIsRigidTransform(sourceToTarget))
        return result;

    const float fx = TrackingMatrixValue(cameraMatrix, 0, 0);
    const float fy = TrackingMatrixValue(cameraMatrix, 1, 1);
    const float cx = TrackingMatrixValue(cameraMatrix, 0, 2);
    const float cy = TrackingMatrixValue(cameraMatrix, 1, 2);
    if(!std::isfinite(fx) || !std::isfinite(fy) ||
       !std::isfinite(cx) || !std::isfinite(cy) ||
       fx <= 0.0f || fy <= 0.0f)
        return result;

    const int step = std::max(2, sampleStep);
    result.residuals.reserve(static_cast<size_t>(
        sourceDepth.rows / step * sourceDepth.cols / step));
    for(int row = step / 2; row < sourceDepth.rows; row += step)
    {
        for(int col = step / 2; col < sourceDepth.cols; col += step)
        {
            const float sourceZ = TrackingDepthValue(sourceDepth, row, col);
            if(!std::isfinite(sourceZ) || sourceZ < minimumDepth ||
               sourceZ > maximumDepth)
                continue;
            ++result.source_valid;

            const Eigen::Vector4f sourcePoint(
                (static_cast<float>(col) - cx) * sourceZ / fx,
                (static_cast<float>(row) - cy) * sourceZ / fy,
                sourceZ, 1.0f);
            const Eigen::Vector4f targetPoint = sourceToTarget * sourcePoint;
            if(!targetPoint.allFinite() || targetPoint.z() <= minimumDepth)
                continue;
            const float pixelX = fx * targetPoint.x() / targetPoint.z() + cx;
            const float pixelY = fy * targetPoint.y() / targetPoint.z() + cy;
            const int centerX = static_cast<int>(std::lround(pixelX));
            const int centerY = static_cast<int>(std::lround(pixelY));
            if(centerX < 1 || centerY < 1 ||
               centerX + 1 >= targetDepth.cols ||
               centerY + 1 >= targetDepth.rows)
                continue;

            float bestResidual = std::numeric_limits<float>::infinity();
            for(int dy = -1; dy <= 1; ++dy)
            {
                for(int dx = -1; dx <= 1; ++dx)
                {
                    const float measured = TrackingDepthValue(
                        targetDepth, centerY + dy, centerX + dx);
                    if(!std::isfinite(measured) || measured < minimumDepth ||
                       measured > maximumDepth)
                        continue;
                    bestResidual = std::min(bestResidual,
                        std::abs(measured - targetPoint.z()));
                }
            }
            if(!std::isfinite(bestResidual)) continue;
            ++result.projected_valid;
            result.residuals.push_back(bestResidual);
            const float allowed = std::max(maximumResidual,
                relativeResidual * targetPoint.z());
            if(bestResidual <= allowed) ++result.consistent;
        }
    }
    return result;
}

} // namespace

bool Tracking::CanReuseRelativeMapInertialState(
    const Frame& frame, const RelativeMapConstraint& constraint,
    bool relativeOptimized, bool relativeApplied,
    uint64_t activeMapId, uint64_t activeRevision,
    uint64_t activeGeneration)
{
    const int path = frame.global_map_optimization.path;
    return relativeOptimized && relativeApplied &&
        (path == 2 || path == 3) &&
        frame.global_map_optimization.external_pose_prior_factors.before.edges > 0 &&
        constraint.IsFinite() &&
        activeMapId != RelativeMapConstraint::kInvalidMapVersion &&
        activeRevision != RelativeMapConstraint::kInvalidMapVersion &&
        constraint.local_map_id == activeMapId &&
        constraint.local_coordinate_revision == activeRevision &&
        constraint.source_generation == activeGeneration &&
        frame.isSet() && frame.GetPose().matrix().allFinite() &&
        frame.HasVelocity() && frame.GetVelocity().allFinite() &&
        FiniteInertialBias(frame.mImuBias) &&
        FiniteInertialBias(frame.mPredBias) &&
        FiniteMarginalPrior(frame.mpcpi);
}

bool Tracking::CanRetainRecentlyLostInertialState(
    const Frame& frame, bool hasGlobalPosePrior,
    bool hasRelativeConstraint, bool relativeOptimized,
    bool relativeApplied, bool keyframeInActiveMap)
{
    const int path = frame.global_map_optimization.path;
    return !hasGlobalPosePrior && !hasRelativeConstraint &&
        !relativeOptimized && !relativeApplied && keyframeInActiveMap &&
        (path == 2 || path == 3) &&
        frame.global_map_optimization.external_pose_prior_factors.before.edges == 0 &&
        frame.isSet() && frame.GetPose().matrix().allFinite() &&
        frame.HasVelocity() && frame.GetVelocity().allFinite() &&
        FiniteInertialBias(frame.mImuBias) &&
        FiniteInertialBias(frame.mPredBias) &&
        FiniteMarginalPrior(frame.mpcpi);
}


Tracking::Tracking(System *pSys, ORBVocabulary* pVoc, FrameDrawer *pFrameDrawer, MapDrawer *pMapDrawer, Atlas *pAtlas, KeyFrameDatabase* pKFDB, const string &strSettingPath, const int sensor, Settings* settings, const string &_nameSeq):
    mState(NO_IMAGES_YET), mSensor(sensor), mTrackedFr(0), mbStep(false),
    mbOnlyTracking(false), mbMapUpdated(false), mbVO(false), mpORBVocabulary(pVoc), mpKeyFrameDB(pKFDB),
    mbReadyToInitializate(false), mpSystem(pSys), mpViewer(NULL), bStepByStep(false),
    mpFrameDrawer(pFrameDrawer), mpMapDrawer(pMapDrawer), mpAtlas(pAtlas), mnLastRelocFrameId(0),
    time_recently_lost(TrackingEnvDouble("ROOM_MAPPING_IMU_RECOVERY_TIMEOUT", 10.0, 1.0, 60.0)),
    mnInitialFrameId(0), mbCreatedMap(false), mnFirstFrameId(0), mpCamera2(nullptr), mpLastKeyFrame(static_cast<KeyFrame*>(NULL))
{
    // Load camera parameters from settings file
    if(settings){
        newParameterLoader(settings);
    }
    else{
        cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);

        bool b_parse_cam = ParseCamParamFile(fSettings);
        if(!b_parse_cam)
        {
            std::cout << "*Error with the camera parameters in the config file*" << std::endl;
        }

        // Load ORB parameters
        bool b_parse_orb = ParseORBParamFile(fSettings);
        if(!b_parse_orb)
        {
            std::cout << "*Error with the ORB parameters in the config file*" << std::endl;
        }

        bool b_parse_imu = true;
        if(sensor==System::IMU_MONOCULAR || sensor==System::IMU_STEREO || sensor==System::IMU_RGBD)
        {
            b_parse_imu = ParseIMUParamFile(fSettings);
            if(!b_parse_imu)
            {
                std::cout << "*Error with the IMU parameters in the config file*" << std::endl;
            }

            mnFramesToResetIMU = mMaxFrames;
        }

        if(!b_parse_cam || !b_parse_orb || !b_parse_imu)
        {
            std::cerr << "**ERROR in the config file, the format is not correct**" << std::endl;
            try
            {
                throw -1;
            }
            catch(exception &e)
            {

            }
        }
    }

    // The Settings-based loader is used by File.version 1.0 configurations
    // and previously left this value uninitialized.  Keep both configuration
    // paths identical: one camera-rate interval follows a relocalization.
    if(sensor==System::IMU_MONOCULAR || sensor==System::IMU_STEREO ||
       sensor==System::IMU_RGBD)
        mnFramesToResetIMU = mMaxFrames;

    initID = 0; lastID = 0;
    mbInitWith3KFs = false;
    mnNumDataset = 0;

    vector<GeometricCamera*> vpCams = mpAtlas->GetAllCameras();
    std::cout << "There are " << vpCams.size() << " cameras in the atlas" << std::endl;
    for(GeometricCamera* pCam : vpCams)
    {
        std::cout << "Camera " << pCam->GetId();
        if(pCam->GetType() == GeometricCamera::CAM_PINHOLE)
        {
            std::cout << " is pinhole" << std::endl;
        }
        else if(pCam->GetType() == GeometricCamera::CAM_FISHEYE)
        {
            std::cout << " is fisheye" << std::endl;
        }
        else
        {
            std::cout << " is unknown" << std::endl;
        }
    }

#ifdef REGISTER_TIMES
    vdRectStereo_ms.clear();
    vdResizeImage_ms.clear();
    vdORBExtract_ms.clear();
    vdStereoMatch_ms.clear();
    vdIMUInteg_ms.clear();
    vdPosePred_ms.clear();
    vdLMTrack_ms.clear();
    vdNewKF_ms.clear();
    vdTrackTotal_ms.clear();
#endif
}

#ifdef REGISTER_TIMES
double calcAverage(vector<double> v_times)
{
    double accum = 0;
    for(double value : v_times)
    {
        accum += value;
    }

    return accum / v_times.size();
}

double calcDeviation(vector<double> v_times, double average)
{
    double accum = 0;
    for(double value : v_times)
    {
        accum += pow(value - average, 2);
    }
    return sqrt(accum / v_times.size());
}

double calcAverage(vector<int> v_values)
{
    double accum = 0;
    int total = 0;
    for(double value : v_values)
    {
        if(value == 0)
            continue;
        accum += value;
        total++;
    }

    return accum / total;
}

double calcDeviation(vector<int> v_values, double average)
{
    double accum = 0;
    int total = 0;
    for(double value : v_values)
    {
        if(value == 0)
            continue;
        accum += pow(value - average, 2);
        total++;
    }
    return sqrt(accum / total);
}

void Tracking::LocalMapStats2File()
{
    ofstream f;
    f.open("LocalMapTimeStats.txt");
    f << fixed << setprecision(6);
    f << "#Stereo rect[ms], MP culling[ms], MP creation[ms], LBA[ms], KF culling[ms], Total[ms]" << endl;
    for(int i=0; i<mpLocalMapper->vdLMTotal_ms.size(); ++i)
    {
        f << mpLocalMapper->vdKFInsert_ms[i] << "," << mpLocalMapper->vdMPCulling_ms[i] << ","
          << mpLocalMapper->vdMPCreation_ms[i] << "," << mpLocalMapper->vdLBASync_ms[i] << ","
          << mpLocalMapper->vdKFCullingSync_ms[i] <<  "," << mpLocalMapper->vdLMTotal_ms[i] << endl;
    }

    f.close();

    f.open("LBA_Stats.txt");
    f << fixed << setprecision(6);
    f << "#LBA time[ms], KF opt[#], KF fixed[#], MP[#], Edges[#]" << endl;
    for(int i=0; i<mpLocalMapper->vdLBASync_ms.size(); ++i)
    {
        f << mpLocalMapper->vdLBASync_ms[i] << "," << mpLocalMapper->vnLBA_KFopt[i] << ","
          << mpLocalMapper->vnLBA_KFfixed[i] << "," << mpLocalMapper->vnLBA_MPs[i] << ","
          << mpLocalMapper->vnLBA_edges[i] << endl;
    }


    f.close();
}

void Tracking::TrackStats2File()
{
    ofstream f;
    f.open("SessionInfo.txt");
    f << fixed;
    f << "Number of KFs: " << mpAtlas->GetAllKeyFrames().size() << endl;
    f << "Number of MPs: " << mpAtlas->GetAllMapPoints().size() << endl;

    f << "OpenCV version: " << CV_VERSION << endl;

    f.close();

    f.open("TrackingTimeStats.txt");
    f << fixed << setprecision(6);

    f << "#Image Rect[ms], Image Resize[ms], ORB ext[ms], Stereo match[ms], IMU preint[ms], Pose pred[ms], LM track[ms], KF dec[ms], Total[ms]" << endl;

    for(int i=0; i<vdTrackTotal_ms.size(); ++i)
    {
        double stereo_rect = 0.0;
        if(!vdRectStereo_ms.empty())
        {
            stereo_rect = vdRectStereo_ms[i];
        }

        double resize_image = 0.0;
        if(!vdResizeImage_ms.empty())
        {
            resize_image = vdResizeImage_ms[i];
        }

        double stereo_match = 0.0;
        if(!vdStereoMatch_ms.empty())
        {
            stereo_match = vdStereoMatch_ms[i];
        }

        double imu_preint = 0.0;
        if(!vdIMUInteg_ms.empty())
        {
            imu_preint = vdIMUInteg_ms[i];
        }

        f << stereo_rect << "," << resize_image << "," << vdORBExtract_ms[i] << "," << stereo_match << "," << imu_preint << ","
          << vdPosePred_ms[i] <<  "," << vdLMTrack_ms[i] << "," << vdNewKF_ms[i] << "," << vdTrackTotal_ms[i] << endl;
    }

    f.close();
}

void Tracking::PrintTimeStats()
{
    // Save data in files
    TrackStats2File();
    LocalMapStats2File();


    ofstream f;
    f.open("ExecMean.txt");
    f << fixed;
    //Report the mean and std of each one
    std::cout << std::endl << " TIME STATS in ms (mean$\\pm$std)" << std::endl;
    f << " TIME STATS in ms (mean$\\pm$std)" << std::endl;
    cout << "OpenCV version: " << CV_VERSION << endl;
    f << "OpenCV version: " << CV_VERSION << endl;
    std::cout << "---------------------------" << std::endl;
    std::cout << "Tracking" << std::setprecision(5) << std::endl << std::endl;
    f << "---------------------------" << std::endl;
    f << "Tracking" << std::setprecision(5) << std::endl << std::endl;
    double average, deviation;
    if(!vdRectStereo_ms.empty())
    {
        average = calcAverage(vdRectStereo_ms);
        deviation = calcDeviation(vdRectStereo_ms, average);
        std::cout << "Stereo Rectification: " << average << "$\\pm$" << deviation << std::endl;
        f << "Stereo Rectification: " << average << "$\\pm$" << deviation << std::endl;
    }

    if(!vdResizeImage_ms.empty())
    {
        average = calcAverage(vdResizeImage_ms);
        deviation = calcDeviation(vdResizeImage_ms, average);
        std::cout << "Image Resize: " << average << "$\\pm$" << deviation << std::endl;
        f << "Image Resize: " << average << "$\\pm$" << deviation << std::endl;
    }

    average = calcAverage(vdORBExtract_ms);
    deviation = calcDeviation(vdORBExtract_ms, average);
    std::cout << "ORB Extraction: " << average << "$\\pm$" << deviation << std::endl;
    f << "ORB Extraction: " << average << "$\\pm$" << deviation << std::endl;

    if(!vdStereoMatch_ms.empty())
    {
        average = calcAverage(vdStereoMatch_ms);
        deviation = calcDeviation(vdStereoMatch_ms, average);
        std::cout << "Stereo Matching: " << average << "$\\pm$" << deviation << std::endl;
        f << "Stereo Matching: " << average << "$\\pm$" << deviation << std::endl;
    }

    if(!vdIMUInteg_ms.empty())
    {
        average = calcAverage(vdIMUInteg_ms);
        deviation = calcDeviation(vdIMUInteg_ms, average);
        std::cout << "IMU Preintegration: " << average << "$\\pm$" << deviation << std::endl;
        f << "IMU Preintegration: " << average << "$\\pm$" << deviation << std::endl;
    }

    average = calcAverage(vdPosePred_ms);
    deviation = calcDeviation(vdPosePred_ms, average);
    std::cout << "Pose Prediction: " << average << "$\\pm$" << deviation << std::endl;
    f << "Pose Prediction: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(vdLMTrack_ms);
    deviation = calcDeviation(vdLMTrack_ms, average);
    std::cout << "LM Track: " << average << "$\\pm$" << deviation << std::endl;
    f << "LM Track: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(vdNewKF_ms);
    deviation = calcDeviation(vdNewKF_ms, average);
    std::cout << "New KF decision: " << average << "$\\pm$" << deviation << std::endl;
    f << "New KF decision: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(vdTrackTotal_ms);
    deviation = calcDeviation(vdTrackTotal_ms, average);
    std::cout << "Total Tracking: " << average << "$\\pm$" << deviation << std::endl;
    f << "Total Tracking: " << average << "$\\pm$" << deviation << std::endl;

    // Local Mapping time stats
    std::cout << std::endl << std::endl << std::endl;
    std::cout << "Local Mapping" << std::endl << std::endl;
    f << std::endl << "Local Mapping" << std::endl << std::endl;

    average = calcAverage(mpLocalMapper->vdKFInsert_ms);
    deviation = calcDeviation(mpLocalMapper->vdKFInsert_ms, average);
    std::cout << "KF Insertion: " << average << "$\\pm$" << deviation << std::endl;
    f << "KF Insertion: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdMPCulling_ms);
    deviation = calcDeviation(mpLocalMapper->vdMPCulling_ms, average);
    std::cout << "MP Culling: " << average << "$\\pm$" << deviation << std::endl;
    f << "MP Culling: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdMPCreation_ms);
    deviation = calcDeviation(mpLocalMapper->vdMPCreation_ms, average);
    std::cout << "MP Creation: " << average << "$\\pm$" << deviation << std::endl;
    f << "MP Creation: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdLBA_ms);
    deviation = calcDeviation(mpLocalMapper->vdLBA_ms, average);
    std::cout << "LBA: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdKFCulling_ms);
    deviation = calcDeviation(mpLocalMapper->vdKFCulling_ms, average);
    std::cout << "KF Culling: " << average << "$\\pm$" << deviation << std::endl;
    f << "KF Culling: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vdLMTotal_ms);
    deviation = calcDeviation(mpLocalMapper->vdLMTotal_ms, average);
    std::cout << "Total Local Mapping: " << average << "$\\pm$" << deviation << std::endl;
    f << "Total Local Mapping: " << average << "$\\pm$" << deviation << std::endl;

    // Local Mapping LBA complexity
    std::cout << "---------------------------" << std::endl;
    std::cout << std::endl << "LBA complexity (mean$\\pm$std)" << std::endl;
    f << "---------------------------" << std::endl;
    f << std::endl << "LBA complexity (mean$\\pm$std)" << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_edges);
    deviation = calcDeviation(mpLocalMapper->vnLBA_edges, average);
    std::cout << "LBA Edges: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA Edges: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_KFopt);
    deviation = calcDeviation(mpLocalMapper->vnLBA_KFopt, average);
    std::cout << "LBA KF optimized: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA KF optimized: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_KFfixed);
    deviation = calcDeviation(mpLocalMapper->vnLBA_KFfixed, average);
    std::cout << "LBA KF fixed: " << average << "$\\pm$" << deviation << std::endl;
    f << "LBA KF fixed: " << average << "$\\pm$" << deviation << std::endl;

    average = calcAverage(mpLocalMapper->vnLBA_MPs);
    deviation = calcDeviation(mpLocalMapper->vnLBA_MPs, average);
    std::cout << "LBA MP: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    f << "LBA MP: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    std::cout << "LBA executions: " << mpLocalMapper->nLBA_exec << std::endl;
    std::cout << "LBA aborts: " << mpLocalMapper->nLBA_abort << std::endl;
    f << "LBA executions: " << mpLocalMapper->nLBA_exec << std::endl;
    f << "LBA aborts: " << mpLocalMapper->nLBA_abort << std::endl;

    // Map complexity
    std::cout << "---------------------------" << std::endl;
    std::cout << std::endl << "Map complexity" << std::endl;
    std::cout << "KFs in map: " << mpAtlas->GetAllKeyFrames().size() << std::endl;
    std::cout << "MPs in map: " << mpAtlas->GetAllMapPoints().size() << std::endl;
    f << "---------------------------" << std::endl;
    f << std::endl << "Map complexity" << std::endl;
    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBestMap = vpMaps[0];
    for(int i=1; i<vpMaps.size(); ++i)
    {
        if(pBestMap->GetAllKeyFrames().size() < vpMaps[i]->GetAllKeyFrames().size())
        {
            pBestMap = vpMaps[i];
        }
    }

    f << "KFs in map: " << pBestMap->GetAllKeyFrames().size() << std::endl;
    f << "MPs in map: " << pBestMap->GetAllMapPoints().size() << std::endl;

    f << "---------------------------" << std::endl;
    f << std::endl << "Place Recognition (mean$\\pm$std)" << std::endl;
    std::cout << "---------------------------" << std::endl;
    std::cout << std::endl << "Place Recognition (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdDataQuery_ms);
    deviation = calcDeviation(mpLoopClosing->vdDataQuery_ms, average);
    f << "Database Query: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Database Query: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdEstSim3_ms);
    deviation = calcDeviation(mpLoopClosing->vdEstSim3_ms, average);
    f << "SE3 estimation: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "SE3 estimation: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdPRTotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdPRTotal_ms, average);
    f << "Total Place Recognition: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Place Recognition: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << std::endl << "Loop Closing (mean$\\pm$std)" << std::endl;
    std::cout << std::endl << "Loop Closing (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdLoopFusion_ms);
    deviation = calcDeviation(mpLoopClosing->vdLoopFusion_ms, average);
    f << "Loop Fusion: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Loop Fusion: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdLoopOptEss_ms);
    deviation = calcDeviation(mpLoopClosing->vdLoopOptEss_ms, average);
    f << "Essential Graph: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Essential Graph: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdLoopTotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdLoopTotal_ms, average);
    f << "Total Loop Closing: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Loop Closing: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << "Numb exec: " << mpLoopClosing->nLoop << std::endl;
    std::cout << "Num exec: " << mpLoopClosing->nLoop << std::endl;
    average = calcAverage(mpLoopClosing->vnLoopKFs);
    deviation = calcDeviation(mpLoopClosing->vnLoopKFs, average);
    f << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;

    f << std::endl << "Map Merging (mean$\\pm$std)" << std::endl;
    std::cout << std::endl << "Map Merging (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdMergeMaps_ms);
    deviation = calcDeviation(mpLoopClosing->vdMergeMaps_ms, average);
    f << "Merge Maps: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Merge Maps: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdWeldingBA_ms);
    deviation = calcDeviation(mpLoopClosing->vdWeldingBA_ms, average);
    f << "Welding BA: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Welding BA: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdMergeOptEss_ms);
    deviation = calcDeviation(mpLoopClosing->vdMergeOptEss_ms, average);
    f << "Optimization Ess.: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Optimization Ess.: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdMergeTotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdMergeTotal_ms, average);
    f << "Total Map Merging: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Map Merging: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << "Numb exec: " << mpLoopClosing->nMerges << std::endl;
    std::cout << "Num exec: " << mpLoopClosing->nMerges << std::endl;
    average = calcAverage(mpLoopClosing->vnMergeKFs);
    deviation = calcDeviation(mpLoopClosing->vnMergeKFs, average);
    f << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vnMergeMPs);
    deviation = calcDeviation(mpLoopClosing->vnMergeMPs, average);
    f << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;

    f << std::endl << "Full GBA (mean$\\pm$std)" << std::endl;
    std::cout << std::endl << "Full GBA (mean$\\pm$std)" << std::endl;
    average = calcAverage(mpLoopClosing->vdGBA_ms);
    deviation = calcDeviation(mpLoopClosing->vdGBA_ms, average);
    f << "GBA: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "GBA: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdUpdateMap_ms);
    deviation = calcDeviation(mpLoopClosing->vdUpdateMap_ms, average);
    f << "Map Update: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Map Update: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vdFGBATotal_ms);
    deviation = calcDeviation(mpLoopClosing->vdFGBATotal_ms, average);
    f << "Total Full GBA: " << average << "$\\pm$" << deviation << std::endl << std::endl;
    std::cout << "Total Full GBA: " << average << "$\\pm$" << deviation << std::endl << std::endl;

    f << "Numb exec: " << mpLoopClosing->nFGBA_exec << std::endl;
    std::cout << "Num exec: " << mpLoopClosing->nFGBA_exec << std::endl;
    f << "Numb abort: " << mpLoopClosing->nFGBA_abort << std::endl;
    std::cout << "Num abort: " << mpLoopClosing->nFGBA_abort << std::endl;
    average = calcAverage(mpLoopClosing->vnGBAKFs);
    deviation = calcDeviation(mpLoopClosing->vnGBAKFs, average);
    f << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of KFs: " << average << "$\\pm$" << deviation << std::endl;
    average = calcAverage(mpLoopClosing->vnGBAMPs);
    deviation = calcDeviation(mpLoopClosing->vnGBAMPs, average);
    f << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;
    std::cout << "Number of MPs: " << average << "$\\pm$" << deviation << std::endl;

    f.close();

}

#endif

Tracking::~Tracking()
{
    //f_track_stats.close();

}

void Tracking::newParameterLoader(Settings *settings) {
    mpCamera = settings->camera1();
    mpCamera = mpAtlas->AddCamera(mpCamera);

    if(settings->needToUndistort()){
        // The matrix returned by Settings is a view over its internal
        // vector.  Keep an owned copy because every Frame and KeyFrame
        // retains this calibration for later RGB-D projection.
        mDistCoef = settings->camera1DistortionCoef().clone();
    }
    else{
        mDistCoef = cv::Mat::zeros(4,1,CV_32F);
    }

    std::cout << "[Tracking] effective camera distortion: "
              << mDistCoef.t() << std::endl;

    //TODO: missing image scaling and rectification
    mImageScale = 1.0f;

    mK = cv::Mat::eye(3,3,CV_32F);
    mK.at<float>(0,0) = mpCamera->getParameter(0);
    mK.at<float>(1,1) = mpCamera->getParameter(1);
    mK.at<float>(0,2) = mpCamera->getParameter(2);
    mK.at<float>(1,2) = mpCamera->getParameter(3);

    mK_.setIdentity();
    mK_(0,0) = mpCamera->getParameter(0);
    mK_(1,1) = mpCamera->getParameter(1);
    mK_(0,2) = mpCamera->getParameter(2);
    mK_(1,2) = mpCamera->getParameter(3);

    if((mSensor==System::STEREO || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD) &&
        settings->cameraType() == Settings::KannalaBrandt){
        mpCamera2 = settings->camera2();
        mpCamera2 = mpAtlas->AddCamera(mpCamera2);

        mTlr = settings->Tlr();

        mpFrameDrawer->both = true;
    }

    if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD ){
        mbf = settings->bf();
        mThDepth = settings->b() * settings->thDepth();
    }

    if(mSensor==System::RGBD || mSensor==System::IMU_RGBD){
        mDepthMapFactor = settings->depthMapFactor();
        if(fabs(mDepthMapFactor)<1e-5)
            mDepthMapFactor=1;
        else
            mDepthMapFactor = 1.0f/mDepthMapFactor;
    }

    mMinFrames = 0;
    mMaxFrames = settings->fps();
    mbRGB = settings->rgb();

    //ORB parameters
    int nFeatures = settings->nFeatures();
    int nLevels = settings->nLevels();
    int fIniThFAST = settings->initThFAST();
    int fMinThFAST = settings->minThFAST();
    float fScaleFactor = settings->scaleFactor();

    mpORBextractorLeft = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::STEREO || mSensor==System::IMU_STEREO)
        mpORBextractorRight = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR)
        mpIniORBextractor = new ORBextractor(5*nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    //IMU parameters
    Sophus::SE3f Tbc = settings->Tbc();
    mInsertKFsLost = settings->insertKFsWhenLost();
    mImuFreq = settings->imuFrequency();
    const double nominalImuPeriod = mImuFreq > 1e-6f
        ? 1.0 / static_cast<double>(mImuFreq) : 0.001;
    mImuPer = TrackingEnvDouble(
        "ROOM_MAPPING_IMU_BOUNDARY_TOLERANCE",
        std::min(0.001, 0.25 * nominalImuPeriod), 1e-6, 0.05);
    float Ng = settings->noiseGyro();
    float Na = settings->noiseAcc();
    float Ngw = settings->gyroWalk();
    float Naw = settings->accWalk();

    const float sf = sqrt(mImuFreq);
    mpImuCalib = new IMU::Calib(Tbc,Ng*sf,Na*sf,Ngw/sf,Naw/sf);

    mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
}

bool Tracking::ParseCamParamFile(cv::FileStorage &fSettings)
{
    mDistCoef = cv::Mat::zeros(4,1,CV_32F);
    cout << endl << "Camera Parameters: " << endl;
    bool b_miss_params = false;

    string sCameraName = fSettings["Camera.type"];
    if(sCameraName == "PinHole")
    {
        float fx, fy, cx, cy;
        mImageScale = 1.f;

        // Camera calibration parameters
        cv::FileNode node = fSettings["Camera.fx"];
        if(!node.empty() && node.isReal())
        {
            fx = node.real();
        }
        else
        {
            std::cerr << "*Camera.fx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.fy"];
        if(!node.empty() && node.isReal())
        {
            fy = node.real();
        }
        else
        {
            std::cerr << "*Camera.fy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cx"];
        if(!node.empty() && node.isReal())
        {
            cx = node.real();
        }
        else
        {
            std::cerr << "*Camera.cx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cy"];
        if(!node.empty() && node.isReal())
        {
            cy = node.real();
        }
        else
        {
            std::cerr << "*Camera.cy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        // Distortion parameters
        node = fSettings["Camera.k1"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(0) = node.real();
        }
        else
        {
            std::cerr << "*Camera.k1 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k2"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(1) = node.real();
        }
        else
        {
            std::cerr << "*Camera.k2 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.p1"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(2) = node.real();
        }
        else
        {
            std::cerr << "*Camera.p1 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.p2"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.at<float>(3) = node.real();
        }
        else
        {
            std::cerr << "*Camera.p2 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k3"];
        if(!node.empty() && node.isReal())
        {
            mDistCoef.resize(5);
            mDistCoef.at<float>(4) = node.real();
        }

        node = fSettings["Camera.imageScale"];
        if(!node.empty() && node.isReal())
        {
            mImageScale = node.real();
        }

        if(b_miss_params)
        {
            return false;
        }

        if(mImageScale != 1.f)
        {
            // K matrix parameters must be scaled.
            fx = fx * mImageScale;
            fy = fy * mImageScale;
            cx = cx * mImageScale;
            cy = cy * mImageScale;
        }

        vector<float> vCamCalib{fx,fy,cx,cy};

        mpCamera = new Pinhole(vCamCalib);

        mpCamera = mpAtlas->AddCamera(mpCamera);

        std::cout << "- Camera: Pinhole" << std::endl;
        std::cout << "- Image scale: " << mImageScale << std::endl;
        std::cout << "- fx: " << fx << std::endl;
        std::cout << "- fy: " << fy << std::endl;
        std::cout << "- cx: " << cx << std::endl;
        std::cout << "- cy: " << cy << std::endl;
        std::cout << "- k1: " << mDistCoef.at<float>(0) << std::endl;
        std::cout << "- k2: " << mDistCoef.at<float>(1) << std::endl;


        std::cout << "- p1: " << mDistCoef.at<float>(2) << std::endl;
        std::cout << "- p2: " << mDistCoef.at<float>(3) << std::endl;

        if(mDistCoef.rows==5)
            std::cout << "- k3: " << mDistCoef.at<float>(4) << std::endl;

        mK = cv::Mat::eye(3,3,CV_32F);
        mK.at<float>(0,0) = fx;
        mK.at<float>(1,1) = fy;
        mK.at<float>(0,2) = cx;
        mK.at<float>(1,2) = cy;

        mK_.setIdentity();
        mK_(0,0) = fx;
        mK_(1,1) = fy;
        mK_(0,2) = cx;
        mK_(1,2) = cy;
    }
    else if(sCameraName == "KannalaBrandt8")
    {
        float fx, fy, cx, cy;
        float k1, k2, k3, k4;
        mImageScale = 1.f;

        // Camera calibration parameters
        cv::FileNode node = fSettings["Camera.fx"];
        if(!node.empty() && node.isReal())
        {
            fx = node.real();
        }
        else
        {
            std::cerr << "*Camera.fx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }
        node = fSettings["Camera.fy"];
        if(!node.empty() && node.isReal())
        {
            fy = node.real();
        }
        else
        {
            std::cerr << "*Camera.fy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cx"];
        if(!node.empty() && node.isReal())
        {
            cx = node.real();
        }
        else
        {
            std::cerr << "*Camera.cx parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.cy"];
        if(!node.empty() && node.isReal())
        {
            cy = node.real();
        }
        else
        {
            std::cerr << "*Camera.cy parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        // Distortion parameters
        node = fSettings["Camera.k1"];
        if(!node.empty() && node.isReal())
        {
            k1 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k1 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }
        node = fSettings["Camera.k2"];
        if(!node.empty() && node.isReal())
        {
            k2 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k2 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k3"];
        if(!node.empty() && node.isReal())
        {
            k3 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k3 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.k4"];
        if(!node.empty() && node.isReal())
        {
            k4 = node.real();
        }
        else
        {
            std::cerr << "*Camera.k4 parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

        node = fSettings["Camera.imageScale"];
        if(!node.empty() && node.isReal())
        {
            mImageScale = node.real();
        }

        if(!b_miss_params)
        {
            if(mImageScale != 1.f)
            {
                // K matrix parameters must be scaled.
                fx = fx * mImageScale;
                fy = fy * mImageScale;
                cx = cx * mImageScale;
                cy = cy * mImageScale;
            }

            vector<float> vCamCalib{fx,fy,cx,cy,k1,k2,k3,k4};
            mpCamera = new KannalaBrandt8(vCamCalib);
            mpCamera = mpAtlas->AddCamera(mpCamera);
            std::cout << "- Camera: Fisheye" << std::endl;
            std::cout << "- Image scale: " << mImageScale << std::endl;
            std::cout << "- fx: " << fx << std::endl;
            std::cout << "- fy: " << fy << std::endl;
            std::cout << "- cx: " << cx << std::endl;
            std::cout << "- cy: " << cy << std::endl;
            std::cout << "- k1: " << k1 << std::endl;
            std::cout << "- k2: " << k2 << std::endl;
            std::cout << "- k3: " << k3 << std::endl;
            std::cout << "- k4: " << k4 << std::endl;

            mK = cv::Mat::eye(3,3,CV_32F);
            mK.at<float>(0,0) = fx;
            mK.at<float>(1,1) = fy;
            mK.at<float>(0,2) = cx;
            mK.at<float>(1,2) = cy;

            mK_.setIdentity();
            mK_(0,0) = fx;
            mK_(1,1) = fy;
            mK_(0,2) = cx;
            mK_(1,2) = cy;
        }

        if(mSensor==System::STEREO || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD){
            // Right camera
            // Camera calibration parameters
            cv::FileNode node = fSettings["Camera2.fx"];
            if(!node.empty() && node.isReal())
            {
                fx = node.real();
            }
            else
            {
                std::cerr << "*Camera2.fx parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }
            node = fSettings["Camera2.fy"];
            if(!node.empty() && node.isReal())
            {
                fy = node.real();
            }
            else
            {
                std::cerr << "*Camera2.fy parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.cx"];
            if(!node.empty() && node.isReal())
            {
                cx = node.real();
            }
            else
            {
                std::cerr << "*Camera2.cx parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.cy"];
            if(!node.empty() && node.isReal())
            {
                cy = node.real();
            }
            else
            {
                std::cerr << "*Camera2.cy parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            // Distortion parameters
            node = fSettings["Camera2.k1"];
            if(!node.empty() && node.isReal())
            {
                k1 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k1 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }
            node = fSettings["Camera2.k2"];
            if(!node.empty() && node.isReal())
            {
                k2 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k2 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.k3"];
            if(!node.empty() && node.isReal())
            {
                k3 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k3 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }

            node = fSettings["Camera2.k4"];
            if(!node.empty() && node.isReal())
            {
                k4 = node.real();
            }
            else
            {
                std::cerr << "*Camera2.k4 parameter doesn't exist or is not a real number*" << std::endl;
                b_miss_params = true;
            }


            int leftLappingBegin = -1;
            int leftLappingEnd = -1;

            int rightLappingBegin = -1;
            int rightLappingEnd = -1;

            node = fSettings["Camera.lappingBegin"];
            if(!node.empty() && node.isInt())
            {
                leftLappingBegin = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera.lappingBegin not correctly defined" << std::endl;
            }
            node = fSettings["Camera.lappingEnd"];
            if(!node.empty() && node.isInt())
            {
                leftLappingEnd = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera.lappingEnd not correctly defined" << std::endl;
            }
            node = fSettings["Camera2.lappingBegin"];
            if(!node.empty() && node.isInt())
            {
                rightLappingBegin = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera2.lappingBegin not correctly defined" << std::endl;
            }
            node = fSettings["Camera2.lappingEnd"];
            if(!node.empty() && node.isInt())
            {
                rightLappingEnd = node.operator int();
            }
            else
            {
                std::cout << "WARNING: Camera2.lappingEnd not correctly defined" << std::endl;
            }

            node = fSettings["Tlr"];
            cv::Mat cvTlr;
            if(!node.empty())
            {
                cvTlr = node.mat();
                if(cvTlr.rows != 3 || cvTlr.cols != 4)
                {
                    std::cerr << "*Tlr matrix have to be a 3x4 transformation matrix*" << std::endl;
                    b_miss_params = true;
                }
            }
            else
            {
                std::cerr << "*Tlr matrix doesn't exist*" << std::endl;
                b_miss_params = true;
            }

            if(!b_miss_params)
            {
                if(mImageScale != 1.f)
                {
                    // K matrix parameters must be scaled.
                    fx = fx * mImageScale;
                    fy = fy * mImageScale;
                    cx = cx * mImageScale;
                    cy = cy * mImageScale;

                    leftLappingBegin = leftLappingBegin * mImageScale;
                    leftLappingEnd = leftLappingEnd * mImageScale;
                    rightLappingBegin = rightLappingBegin * mImageScale;
                    rightLappingEnd = rightLappingEnd * mImageScale;
                }

                static_cast<KannalaBrandt8*>(mpCamera)->mvLappingArea[0] = leftLappingBegin;
                static_cast<KannalaBrandt8*>(mpCamera)->mvLappingArea[1] = leftLappingEnd;

                mpFrameDrawer->both = true;

                vector<float> vCamCalib2{fx,fy,cx,cy,k1,k2,k3,k4};
                mpCamera2 = new KannalaBrandt8(vCamCalib2);
                mpCamera2 = mpAtlas->AddCamera(mpCamera2);

                mTlr = Converter::toSophus(cvTlr);

                static_cast<KannalaBrandt8*>(mpCamera2)->mvLappingArea[0] = rightLappingBegin;
                static_cast<KannalaBrandt8*>(mpCamera2)->mvLappingArea[1] = rightLappingEnd;

                std::cout << "- Camera1 Lapping: " << leftLappingBegin << ", " << leftLappingEnd << std::endl;

                std::cout << std::endl << "Camera2 Parameters:" << std::endl;
                std::cout << "- Camera: Fisheye" << std::endl;
                std::cout << "- Image scale: " << mImageScale << std::endl;
                std::cout << "- fx: " << fx << std::endl;
                std::cout << "- fy: " << fy << std::endl;
                std::cout << "- cx: " << cx << std::endl;
                std::cout << "- cy: " << cy << std::endl;
                std::cout << "- k1: " << k1 << std::endl;
                std::cout << "- k2: " << k2 << std::endl;
                std::cout << "- k3: " << k3 << std::endl;
                std::cout << "- k4: " << k4 << std::endl;

                std::cout << "- mTlr: \n" << cvTlr << std::endl;

                std::cout << "- Camera2 Lapping: " << rightLappingBegin << ", " << rightLappingEnd << std::endl;
            }
        }

        if(b_miss_params)
        {
            return false;
        }

    }
    else
    {
        std::cerr << "*Not Supported Camera Sensor*" << std::endl;
        std::cerr << "Check an example configuration file with the desired sensor" << std::endl;
    }

    if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD )
    {
        cv::FileNode node = fSettings["Camera.bf"];
        if(!node.empty() && node.isReal())
        {
            mbf = node.real();
            if(mImageScale != 1.f)
            {
                mbf *= mImageScale;
            }
        }
        else
        {
            std::cerr << "*Camera.bf parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

    }

    float fps = fSettings["Camera.fps"];
    if(fps==0)
        fps=30;

    // Max/Min Frames to insert keyframes and to check relocalisation
    mMinFrames = 0;
    mMaxFrames = fps;

    cout << "- fps: " << fps << endl;


    int nRGB = fSettings["Camera.RGB"];
    mbRGB = nRGB;

    if(mbRGB)
        cout << "- color order: RGB (ignored if grayscale)" << endl;
    else
        cout << "- color order: BGR (ignored if grayscale)" << endl;

    if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD)
    {
        float fx = mpCamera->getParameter(0);
        cv::FileNode node = fSettings["ThDepth"];
        if(!node.empty()  && node.isReal())
        {
            mThDepth = node.real();
            mThDepth = mbf*mThDepth/fx;
            cout << endl << "Depth Threshold (Close/Far Points): " << mThDepth << endl;
        }
        else
        {
            std::cerr << "*ThDepth parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }


    }

    if(mSensor==System::RGBD || mSensor==System::IMU_RGBD)
    {
        cv::FileNode node = fSettings["DepthMapFactor"];
        if(!node.empty() && node.isReal())
        {
            mDepthMapFactor = node.real();
            if(fabs(mDepthMapFactor)<1e-5)
                mDepthMapFactor=1;
            else
                mDepthMapFactor = 1.0f/mDepthMapFactor;
        }
        else
        {
            std::cerr << "*DepthMapFactor parameter doesn't exist or is not a real number*" << std::endl;
            b_miss_params = true;
        }

    }

    if(b_miss_params)
    {
        return false;
    }

    return true;
}

bool Tracking::ParseORBParamFile(cv::FileStorage &fSettings)
{
    bool b_miss_params = false;
    int nFeatures, nLevels, fIniThFAST, fMinThFAST;
    float fScaleFactor;

    cv::FileNode node = fSettings["ORBextractor.nFeatures"];
    if(!node.empty() && node.isInt())
    {
        nFeatures = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.nFeatures parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.scaleFactor"];
    if(!node.empty() && node.isReal())
    {
        fScaleFactor = node.real();
    }
    else
    {
        std::cerr << "*ORBextractor.scaleFactor parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.nLevels"];
    if(!node.empty() && node.isInt())
    {
        nLevels = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.nLevels parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.iniThFAST"];
    if(!node.empty() && node.isInt())
    {
        fIniThFAST = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.iniThFAST parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["ORBextractor.minThFAST"];
    if(!node.empty() && node.isInt())
    {
        fMinThFAST = node.operator int();
    }
    else
    {
        std::cerr << "*ORBextractor.minThFAST parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    if(b_miss_params)
    {
        return false;
    }

    mpORBextractorLeft = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::STEREO || mSensor==System::IMU_STEREO)
        mpORBextractorRight = new ORBextractor(nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    if(mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR)
        mpIniORBextractor = new ORBextractor(5*nFeatures,fScaleFactor,nLevels,fIniThFAST,fMinThFAST);

    cout << endl << "ORB Extractor Parameters: " << endl;
    cout << "- Number of Features: " << nFeatures << endl;
    cout << "- Scale Levels: " << nLevels << endl;
    cout << "- Scale Factor: " << fScaleFactor << endl;
    cout << "- Initial Fast Threshold: " << fIniThFAST << endl;
    cout << "- Minimum Fast Threshold: " << fMinThFAST << endl;

    return true;
}

bool Tracking::ParseIMUParamFile(cv::FileStorage &fSettings)
{
    bool b_miss_params = false;

    cv::Mat cvTbc;
    cv::FileNode node = fSettings["Tbc"];
    if(!node.empty())
    {
        cvTbc = node.mat();
        if(cvTbc.rows != 4 || cvTbc.cols != 4)
        {
            std::cerr << "*Tbc matrix have to be a 4x4 transformation matrix*" << std::endl;
            b_miss_params = true;
        }
    }
    else
    {
        std::cerr << "*Tbc matrix doesn't exist*" << std::endl;
        b_miss_params = true;
    }
    cout << endl;
    cout << "Left camera to Imu Transform (Tbc): " << endl << cvTbc << endl;
    Eigen::Matrix<float,4,4,Eigen::RowMajor> eigTbc(cvTbc.ptr<float>(0));
    Sophus::SE3f Tbc(eigTbc);

    node = fSettings["InsertKFsWhenLost"];
    mInsertKFsLost = true;
    if(!node.empty() && node.isInt())
    {
        mInsertKFsLost = (bool) node.operator int();
    }

    if(!mInsertKFsLost)
        cout << "Do not insert keyframes when lost visual tracking " << endl;



    float Ng, Na, Ngw, Naw;

    node = fSettings["IMU.Frequency"];
    if(!node.empty() && node.isInt())
    {
        mImuFreq = node.operator int();
        const double nominalImuPeriod = mImuFreq > 1e-6f
            ? 1.0 / static_cast<double>(mImuFreq) : 0.001;
        mImuPer = TrackingEnvDouble(
            "ROOM_MAPPING_IMU_BOUNDARY_TOLERANCE",
            std::min(0.001, 0.25 * nominalImuPeriod), 1e-6, 0.05);
    }
    else
    {
        std::cerr << "*IMU.Frequency parameter doesn't exist or is not an integer*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.NoiseGyro"];
    if(!node.empty() && node.isReal())
    {
        Ng = node.real();
    }
    else
    {
        std::cerr << "*IMU.NoiseGyro parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.NoiseAcc"];
    if(!node.empty() && node.isReal())
    {
        Na = node.real();
    }
    else
    {
        std::cerr << "*IMU.NoiseAcc parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.GyroWalk"];
    if(!node.empty() && node.isReal())
    {
        Ngw = node.real();
    }
    else
    {
        std::cerr << "*IMU.GyroWalk parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.AccWalk"];
    if(!node.empty() && node.isReal())
    {
        Naw = node.real();
    }
    else
    {
        std::cerr << "*IMU.AccWalk parameter doesn't exist or is not a real number*" << std::endl;
        b_miss_params = true;
    }

    node = fSettings["IMU.fastInit"];
    mFastInit = false;
    if(!node.empty())
    {
        mFastInit = static_cast<int>(fSettings["IMU.fastInit"]) != 0;
    }

    if(mFastInit)
        cout << "Fast IMU initialization. Acceleration is not checked \n";

    if(b_miss_params)
    {
        return false;
    }

    const float sf = sqrt(mImuFreq);
    cout << endl;
    cout << "IMU frequency: " << mImuFreq << " Hz" << endl;
    cout << "IMU gyro noise: " << Ng << " rad/s/sqrt(Hz)" << endl;
    cout << "IMU gyro walk: " << Ngw << " rad/s^2/sqrt(Hz)" << endl;
    cout << "IMU accelerometer noise: " << Na << " m/s^2/sqrt(Hz)" << endl;
    cout << "IMU accelerometer walk: " << Naw << " m/s^3/sqrt(Hz)" << endl;

    mpImuCalib = new IMU::Calib(Tbc,Ng*sf,Na*sf,Ngw/sf,Naw/sf);

    mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);


    return true;
}

void Tracking::SetLocalMapper(LocalMapping *pLocalMapper)
{
    mpLocalMapper=pLocalMapper;
}

void Tracking::SetLoopClosing(LoopClosing *pLoopClosing)
{
    mpLoopClosing=pLoopClosing;
}

void Tracking::SetViewer(Viewer *pViewer)
{
    mpViewer=pViewer;
}

void Tracking::SetStepByStep(bool bSet)
{
    bStepByStep = bSet;
}

bool Tracking::GetStepByStep()
{
    return bStepByStep;
}



Sophus::SE3f Tracking::GrabImageStereo(const cv::Mat &imRectLeft, const cv::Mat &imRectRight, const double &timestamp, string filename)
{
    //cout << "GrabImageStereo" << endl;

    mImGray = imRectLeft;
    cv::Mat imGrayRight = imRectRight;
    mImRight = imRectRight;

    if(mImGray.channels()==3)
    {
        //cout << "Image with 3 channels" << endl;
        if(mbRGB)
        {
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_RGB2GRAY);
        }
        else
        {
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_BGR2GRAY);
        }
    }
    else if(mImGray.channels()==4)
    {
        //cout << "Image with 4 channels" << endl;
        if(mbRGB)
        {
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_RGBA2GRAY);
        }
        else
        {
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
            cvtColor(imGrayRight,imGrayRight,cv::COLOR_BGRA2GRAY);
        }
    }

    //cout << "Incoming frame creation" << endl;

    if (mSensor == System::STEREO && !mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera);
    else if(mSensor == System::STEREO && mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,mpCamera2,mTlr);
    else if(mSensor == System::IMU_STEREO && !mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,&mLastFrame,*mpImuCalib);
    else if(mSensor == System::IMU_STEREO && mpCamera2)
        mCurrentFrame = Frame(mImGray,imGrayRight,timestamp,mpORBextractorLeft,mpORBextractorRight,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,mpCamera2,mTlr,&mLastFrame,*mpImuCalib);

    //cout << "Incoming frame ended" << endl;

    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
    vdStereoMatch_ms.push_back(mCurrentFrame.mTimeStereoMatch);
#endif

    //cout << "Tracking start" << endl;
    Track();
    //cout << "Tracking end" << endl;

    return mCurrentFrame.GetPose();
}


Sophus::SE3f Tracking::GrabImageRGBD(const cv::Mat &imRGB,const cv::Mat &imD, const double &timestamp, string filename)
{
    mImGray = imRGB;
    cv::Mat imDepth = imD;

    if(mImGray.channels()==3)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
    }
    else if(mImGray.channels()==4)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
    }

    if((fabs(mDepthMapFactor-1.0f)>1e-5) || imDepth.type()!=CV_32F)
        imDepth.convertTo(imDepth,CV_32F,mDepthMapFactor);

    if(!imDepth.empty() && imDepth.type() == CV_32F)
        mCurrentDepthImage = imDepth.clone();
    else
        mCurrentDepthImage.release();

    if (mSensor == System::RGBD)
        mCurrentFrame = Frame(mImGray,imDepth,timestamp,mpORBextractorLeft,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera);
    else if(mSensor == System::IMU_RGBD)
        mCurrentFrame = Frame(mImGray,imDepth,timestamp,mpORBextractorLeft,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,&mLastFrame,*mpImuCalib);






    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
#endif

    Track();

    // Keep the metric depth pair in tracking resolution.  The Frame class
    // only retains depth at ORB keypoints; geometric recovery needs the full
    // consecutive images when visual correspondences temporarily disappear.
    if(mbRgbdHistoryInvalidated)
    {
        mCurrentDepthImage.release();
        mLastDepthImage.release();
        mbRgbdHistoryInvalidated = false;
    }
    else
    {
        mLastDepthImage = mCurrentDepthImage.clone();
    }

    return mCurrentFrame.GetPose();
}


bool Tracking::PrepareMonocularFeatures(const cv::Mat& im,
                                        const double& timestamp,
                                        MonocularFrameFeatures* output)
{
    if(!output || im.empty() ||
       (mSensor != System::MONOCULAR && mSensor != System::IMU_MONOCULAR))
        return false;

    *output = MonocularFrameFeatures();
    output->timestamp = timestamp;

    cv::Mat gray = im;
    if(gray.channels() == 3)
    {
        if(mbRGB)
            cvtColor(gray, gray, cv::COLOR_RGB2GRAY);
        else
            cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    }
    else if(gray.channels() == 4)
    {
        if(mbRGB)
            cvtColor(gray, gray, cv::COLOR_RGBA2GRAY);
        else
            cvtColor(gray, gray, cv::COLOR_BGRA2GRAY);
    }
    if(gray.empty() || gray.type() != CV_8UC1)
        return false;
    output->image_width = gray.cols;
    output->image_height = gray.rows;

    const bool useInitialExtractor = mSensor == System::MONOCULAR
        ? (mState == NOT_INITIALIZED || mState == NO_IMAGES_YET ||
           (lastID - initID) < mMaxFrames)
        : (mState == NOT_INITIALIZED || mState == NO_IMAGES_YET);
    ORBextractor* extractor = useInitialExtractor
        ? mpIniORBextractor : mpORBextractorLeft;
    if(!extractor)
        return false;

    std::vector<int> lappingArea = {0, 1000};
    (*extractor)(gray, cv::Mat(), output->keypoints,
                 output->descriptors, lappingArea);
    if(output->keypoints.empty() || output->descriptors.empty() ||
       output->descriptors.type() != CV_8U ||
       output->descriptors.cols != 32 ||
       output->descriptors.rows !=
           static_cast<int>(output->keypoints.size()))
    {
        *output = MonocularFrameFeatures();
        output->timestamp = timestamp;
        return false;
    }

    output->uses_initial_extractor = useInitialExtractor;
    output->valid = true;
    return true;
}

Sophus::SE3f Tracking::GrabImageMonocular(
    const cv::Mat &im, const double &timestamp, string filename,
    const MonocularFrameFeatures* preparedFeatures)
{
    mImGray = im;
    if(mImGray.channels()==3)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
    }
    else if(mImGray.channels()==4)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
    }

    const bool useInitialExtractor = mSensor == System::MONOCULAR
        ? (mState == NOT_INITIALIZED || mState == NO_IMAGES_YET ||
           (lastID - initID) < mMaxFrames)
        : (mState == NOT_INITIALIZED || mState == NO_IMAGES_YET);
    const bool preparedMatches = preparedFeatures && preparedFeatures->valid &&
        std::isfinite(preparedFeatures->timestamp) &&
        preparedFeatures->timestamp == timestamp &&
        preparedFeatures->uses_initial_extractor == useInitialExtractor &&
        preparedFeatures->descriptors.type() == CV_8U &&
        preparedFeatures->descriptors.cols == 32 &&
        preparedFeatures->descriptors.rows ==
            static_cast<int>(preparedFeatures->keypoints.size()) &&
        !preparedFeatures->keypoints.empty();
    const std::vector<cv::KeyPoint>* preparedKeypoints = preparedMatches
        ? &preparedFeatures->keypoints : nullptr;
    const cv::Mat* preparedDescriptors = preparedMatches
        ? &preparedFeatures->descriptors : nullptr;

    if (mSensor == System::MONOCULAR)
    {
        if(useInitialExtractor)
            mCurrentFrame = Frame(mImGray,timestamp,mpIniORBextractor,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,nullptr,IMU::Calib(),preparedKeypoints,preparedDescriptors);
        else
            mCurrentFrame = Frame(mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,nullptr,IMU::Calib(),preparedKeypoints,preparedDescriptors);
    }
    else if(mSensor == System::IMU_MONOCULAR)
    {
        if(useInitialExtractor)
        {
            mCurrentFrame = Frame(mImGray,timestamp,mpIniORBextractor,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,&mLastFrame,*mpImuCalib,preparedKeypoints,preparedDescriptors);
        }
        else
            mCurrentFrame = Frame(mImGray,timestamp,mpORBextractorLeft,mpORBVocabulary,mpCamera,mDistCoef,mbf,mThDepth,&mLastFrame,*mpImuCalib,preparedKeypoints,preparedDescriptors);
    }

    if (mState==NO_IMAGES_YET)
        t0=timestamp;

    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
#endif

    lastID = mCurrentFrame.mnId;
    Track();

    return mCurrentFrame.GetPose();
}


void Tracking::GrabImuData(const IMU::Point &imuMeasurement)
{
    unique_lock<mutex> lock(mMutexImuQueue);
    mlQueueImuData.push_back(imuMeasurement);
}

void Tracking::PreintegrateIMU(const bool bFirstFrame)
{

    ++mnImuPreintegrationCalls;
    const bool diagnostics = TrackingEnvFlag(
        "ROOM_MAPPING_IMU_PREINTEGRATION_DEBUG", false);
    const auto reportFailure = [&](const std::string& reason,
                                   const size_t samples) {
        if(diagnostics || mCurrentFrame.mnId < 3 ||
           mCurrentFrame.mnId % 30 == 0)
        {
            std::cout << "[IMU preintegration] rejected frame="
                      << mCurrentFrame.mnId << " reason=" << reason
                      << " samples=" << samples << std::endl;
        }
        mCurrentFrame.setIntegrated();
    };

    const double currentTimestamp = mCurrentFrame.mTimeStamp;
    if(!std::isfinite(currentTimestamp))
    {
        reportFailure("invalid_current_timestamp", 0);
        return;
    }

    // A cropped input sequence can start at a non-zero dataset timestamp.
    // The default mLastFrame then has timestamp zero, which must not be
    // interpreted as a real camera interval.  Keep an empty per-frame
    // preintegration so the next frame can still pass the normal inertial
    // initialization checks.
    if(bFirstFrame)
    {
        mvImuFromLastFrame.clear();
        {
            std::unique_lock<std::mutex> lock(mMutexImuQueue);
            // Keep the last sample before the first camera timestamp in the
            // per-frame buffer.  It is the left bracket for the next camera
            // interval when the IMU stream has a gap at the sequence start.
            IMU::Point* lastBeforeFrame = nullptr;
            for(auto it = mlQueueImuData.begin();
                it != mlQueueImuData.end(); ++it)
            {
                if(std::isfinite(it->t) && it->t <= currentTimestamp)
                    lastBeforeFrame = &(*it);
                if(std::isfinite(it->t) && it->t >= currentTimestamp)
                    break;
            }
            if(lastBeforeFrame)
                mvImuFromLastFrame.push_back(*lastBeforeFrame);

            while(!mlQueueImuData.empty())
            {
                const double timestamp = mlQueueImuData.front().t;
                if(!std::isfinite(timestamp) ||
                   timestamp < currentTimestamp - mImuPer)
                    mlQueueImuData.pop_front();
                else
                    break;
            }
        }

        if(!mpImuCalib || !mpImuPreintegratedFromLastKF)
        {
            reportFailure("no_imu_calibration_for_first_frame", 0);
            return;
        }

        mCurrentFrame.mpImuPreintegratedFrame =
            new IMU::Preintegrated(IMU::Bias(), *mpImuCalib);
        mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;
        mCurrentFrame.mpLastKeyFrame = mpLastKeyFrame;
        mCurrentFrame.setIntegrated();

        if(diagnostics)
        {
            std::cout << "[IMU preintegration] first frame="
                      << mCurrentFrame.mnId << " t=" << currentTimestamp
                      << " initialized empty interval" << std::endl;
        }
        return;
    }

    if(!mCurrentFrame.mpPrevFrame)
    {
        reportFailure("no_previous_frame", 0);
        return;
    }

    const double previousTimestamp = mCurrentFrame.mpPrevFrame->mTimeStamp;
    const double frameDelta = currentTimestamp - previousTimestamp;
    if(!std::isfinite(previousTimestamp) || !std::isfinite(currentTimestamp) ||
       !std::isfinite(frameDelta) || frameDelta <= 0.0)
    {
        reportFailure("invalid_frame_interval", 0);
        return;
    }

    std::vector<IMU::Point> carriedLeftBoundary;
    // The previous call may have consumed the last sample before the current
    // frame from the queue.  Carry that sample into this call so an IMU gap
    // cannot force an unnecessarily long one-sided extrapolation.
    for(auto it = mvImuFromLastFrame.rbegin();
        it != mvImuFromLastFrame.rend(); ++it)
    {
        if(std::isfinite(it->t) && it->t <= previousTimestamp &&
           it->a.allFinite() && it->w.allFinite())
        {
            carriedLeftBoundary.push_back(*it);
            break;
        }
    }
    mvImuFromLastFrame.clear();

    std::vector<IMU::Point> queuedMeasurements;
    {
        std::unique_lock<std::mutex> lock(mMutexImuQueue);
        queuedMeasurements.reserve(mlQueueImuData.size());
        while(!mlQueueImuData.empty())
        {
            IMU::Point* measurement = &mlQueueImuData.front();
            if(measurement->t < previousTimestamp - mImuPer)
            {
                mlQueueImuData.pop_front();
            }
            else if(measurement->t < currentTimestamp - mImuPer)
            {
                queuedMeasurements.push_back(*measurement);
                mlQueueImuData.pop_front();
            }
            else
            {
                // Keep the first sample at/after the current frame in the
                // queue.  It is the right-hand bracket for the next frame.
                queuedMeasurements.push_back(*measurement);
                break;
            }
        }
    }

    // Merge the carried left bracket with the newly collected queue without
    // duplicating a sample that is still present at the queue boundary.
    mvImuFromLastFrame = std::move(queuedMeasurements);
    if(!carriedLeftBoundary.empty())
    {
        const IMU::Point& carried = carriedLeftBoundary.front();
        auto insertion = std::lower_bound(
            mvImuFromLastFrame.begin(), mvImuFromLastFrame.end(), carried.t,
            [](const IMU::Point& sample, const double timestamp) {
                return sample.t < timestamp;
            });
        const bool duplicate = insertion != mvImuFromLastFrame.end() &&
            std::abs(insertion->t - carried.t) <= 1e-9;
        if(!duplicate)
            mvImuFromLastFrame.insert(insertion, carried);
    }

    const size_t nMeasurements = mvImuFromLastFrame.size();
    if(nMeasurements == 0)
    {
        reportFailure("no_samples_in_queue", nMeasurements);
        return;
    }
    if(!mpImuPreintegratedFromLastKF)
    {
        reportFailure("no_keyframe_preintegrator", nMeasurements);
        return;
    }

    for(size_t index = 0; index < nMeasurements; ++index)
    {
        const IMU::Point& measurement = mvImuFromLastFrame[index];
        if(!std::isfinite(measurement.t) || !measurement.a.allFinite() ||
           !measurement.w.allFinite() ||
           (index > 0 && measurement.t <=
               mvImuFromLastFrame[index - 1].t))
        {
            reportFailure("non_monotonic_or_non_finite_sample",
                          nMeasurements);
            return;
        }
    }

    // Interpolate (or, only at a small missing boundary, extrapolate) the raw
    // measurement at an arbitrary time.  Building the interval with explicit
    // endpoints removes the old n==2 special case and makes the integrated
    // duration exactly the camera-frame interval.
    const double defaultMaxExtrapolation = mImuFreq > 1e-6f
        ? std::max(0.01, 3.0 / static_cast<double>(mImuFreq))
        : 0.02;
    const double maxBoundaryExtrapolation = TrackingEnvDouble(
        "ROOM_MAPPING_IMU_MAX_BOUNDARY_EXTRAPOLATION",
        defaultMaxExtrapolation, 1e-4, 0.5);

    const auto interpolateMeasurement = [&](const double timestamp,
                                             Eigen::Vector3f& acceleration,
                                             Eigen::Vector3f& angularVelocity) {
        if(nMeasurements == 1)
        {
            acceleration = mvImuFromLastFrame.front().a;
            angularVelocity = mvImuFromLastFrame.front().w;
            return true;
        }

        size_t right = 0;
        while(right < nMeasurements &&
              mvImuFromLastFrame[right].t < timestamp)
            ++right;

        size_t left = 0;
        if(right == 0)
        {
            left = 0;
            right = 1;
        }
        else if(right >= nMeasurements)
        {
            right = nMeasurements - 1;
            left = right - 1;
        }
        else
        {
            left = right - 1;
        }

        const double t0 = mvImuFromLastFrame[left].t;
        const double t1 = mvImuFromLastFrame[right].t;
        const double denominator = t1 - t0;
        if(!std::isfinite(denominator) || denominator <= 0.0)
            return false;
        const double alphaDouble = (timestamp - t0) / denominator;
        if(!std::isfinite(alphaDouble))
            return false;
        if(alphaDouble < 0.0 || alphaDouble > 1.0)
        {
            const double extrapolation = alphaDouble < 0.0
                ? -alphaDouble * denominator
                : (alphaDouble - 1.0) * denominator;
            if(!std::isfinite(extrapolation) ||
               extrapolation > maxBoundaryExtrapolation)
                return false;
        }
        const float alpha = static_cast<float>(alphaDouble);
        if(!std::isfinite(alpha))
            return false;
        acceleration = mvImuFromLastFrame[left].a +
            alpha * (mvImuFromLastFrame[right].a -
                     mvImuFromLastFrame[left].a);
        angularVelocity = mvImuFromLastFrame[left].w +
            alpha * (mvImuFromLastFrame[right].w -
                     mvImuFromLastFrame[left].w);
        return acceleration.allFinite() && angularVelocity.allFinite();
    };

    std::vector<double> integrationTimes;
    integrationTimes.reserve(nMeasurements + 2);
    integrationTimes.push_back(previousTimestamp);
    for(const IMU::Point& measurement : mvImuFromLastFrame)
    {
        if(measurement.t > previousTimestamp &&
           measurement.t < currentTimestamp)
            integrationTimes.push_back(measurement.t);
    }
    integrationTimes.push_back(currentTimestamp);

    for(size_t index = 0; index + 1 < integrationTimes.size(); ++index)
    {
        const double dt = integrationTimes[index + 1] -
                          integrationTimes[index];
        Eigen::Vector3f a0, a1, w0, w1;
        if(!std::isfinite(dt) || dt <= 0.0 ||
           !interpolateMeasurement(integrationTimes[index], a0, w0) ||
           !interpolateMeasurement(integrationTimes[index + 1], a1, w1))
        {
            reportFailure("invalid_interpolated_interval", nMeasurements);
            return;
        }
    }

    IMU::Preintegrated* preintegratedFromLastFrame =
        new IMU::Preintegrated(mLastFrame.mImuBias, mCurrentFrame.mImuCalib);
    // Keep the persistent keyframe accumulator transactional.  A malformed
    // interval must not leave a partially integrated state for later frames.
    IMU::Preintegrated* preintegratedFromLastKF =
        new IMU::Preintegrated(mpImuPreintegratedFromLastKF);
    for(size_t index = 0; index + 1 < integrationTimes.size(); ++index)
    {
        const float dt = static_cast<float>(integrationTimes[index + 1] -
                                             integrationTimes[index]);
        Eigen::Vector3f a0, a1, w0, w1;
        interpolateMeasurement(integrationTimes[index], a0, w0);
        interpolateMeasurement(integrationTimes[index + 1], a1, w1);
        const Eigen::Vector3f acceleration = 0.5f * (a0 + a1);
        const Eigen::Vector3f angularVelocity = 0.5f * (w0 + w1);
        preintegratedFromLastKF->IntegrateNewMeasurement(
            acceleration, angularVelocity, dt);
        preintegratedFromLastFrame->IntegrateNewMeasurement(
            acceleration, angularVelocity, dt);
    }

    const auto isFinitePreintegratedState =
        [](const IMU::Preintegrated* preintegrated) {
        return preintegrated &&
               std::isfinite(preintegrated->dT) &&
               preintegrated->dT >= 0.0f &&
               preintegrated->C.allFinite() &&
               preintegrated->Info.allFinite() &&
               preintegrated->dR.allFinite() &&
               preintegrated->dV.allFinite() &&
               preintegrated->dP.allFinite() &&
               preintegrated->JRg.allFinite() &&
               preintegrated->JVg.allFinite() &&
               preintegrated->JVa.allFinite() &&
               preintegrated->JPg.allFinite() &&
               preintegrated->JPa.allFinite() &&
               preintegrated->avgA.allFinite() &&
               preintegrated->avgW.allFinite();
    };

    const bool frameStateValid =
        isFinitePreintegratedState(preintegratedFromLastFrame);
    const bool frameDurationValid =
        frameStateValid &&
        std::abs(static_cast<double>(preintegratedFromLastFrame->dT) -
                 frameDelta) <= std::max(0.002, 0.02 * frameDelta);
    const bool keyframeStateValid =
        isFinitePreintegratedState(preintegratedFromLastKF);

    if(!frameDurationValid || !keyframeStateValid)
    {
        delete preintegratedFromLastFrame;
        delete preintegratedFromLastKF;
        reportFailure(!frameStateValid || !frameDurationValid
                          ? "invalid_integrated_state"
                          : "invalid_keyframe_integrated_state",
                      nMeasurements);
        return;
    }

    mpImuPreintegratedFromLastKF->CopyFrom(preintegratedFromLastKF);
    delete preintegratedFromLastKF;

    mCurrentFrame.mpImuPreintegratedFrame = preintegratedFromLastFrame;
    mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;
    mCurrentFrame.mpLastKeyFrame = mpLastKeyFrame;
    mCurrentFrame.setIntegrated();
    ++mnImuPreintegrationValid;

    if(diagnostics && (mnImuPreintegrationValid <= 3 ||
                       mCurrentFrame.mnId % 30 == 0))
    {
        const double firstTimestamp = mvImuFromLastFrame.front().t;
        const double lastTimestamp = mvImuFromLastFrame.back().t;
        Eigen::Matrix4f rotationTransform = Eigen::Matrix4f::Identity();
        rotationTransform.block<3, 3>(0, 0) =
            preintegratedFromLastFrame->dR;
        const float rotation = TrackingRotationDegrees(rotationTransform);
        std::cout << "[IMU preintegration] accepted frame="
                  << mCurrentFrame.mnId << " samples=" << nMeasurements
                  << " t=[" << previousTimestamp << "," << currentTimestamp
                  << "] sample=[" << firstTimestamp << ","
                  << lastTimestamp << "] dT="
                  << preintegratedFromLastFrame->dT
                  << " intervals=" << (integrationTimes.size() - 1)
                  << " avgA=" << preintegratedFromLastFrame->avgA.norm()
                  << " avgW=" << preintegratedFromLastFrame->avgW.norm()
                  << " dR=" << rotation << "deg dV="
                  << preintegratedFromLastFrame->dV.norm() << " dP="
                  << preintegratedFromLastFrame->dP.norm() << std::endl;
    }
}


bool Tracking::PredictStateIMU()
{
    const auto captureRgbdPrediction = [this]() {
        if(mSensor != System::IMU_RGBD || !mCurrentFrame.isSet())
            return;
        mRgbdImuPredictedPose = mCurrentFrame.GetPose().matrix();
        mbRgbdImuPredictionValid =
            TrackingIsRigidTransform(mRgbdImuPredictedPose);
    };

    if(!mCurrentFrame.mpPrevFrame)
    {
        Verbose::PrintMess("No last frame", Verbose::VERBOSITY_NORMAL);
        return false;
    }

    if(mbMapUpdated && mpLastKeyFrame && mpImuPreintegratedFromLastKF)
    {
        const Eigen::Vector3f twb1 = mpLastKeyFrame->GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mpLastKeyFrame->GetImuRotation();
        const Eigen::Vector3f Vwb1 = mpLastKeyFrame->GetVelocity();

        const Eigen::Vector3f Gz = mpLastKeyFrame->GetMap()->GetGravity();
        const float t12 = mpImuPreintegratedFromLastKF->dT;

        Eigen::Matrix3f Rwb2 = IMU::NormalizeRotation(Rwb1 * mpImuPreintegratedFromLastKF->GetDeltaRotation(mpLastKeyFrame->GetImuBias()));
        Eigen::Vector3f twb2 = twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz+ Rwb1*mpImuPreintegratedFromLastKF->GetDeltaPosition(mpLastKeyFrame->GetImuBias());
        Eigen::Vector3f Vwb2 = Vwb1 + t12*Gz + Rwb1 * mpImuPreintegratedFromLastKF->GetDeltaVelocity(mpLastKeyFrame->GetImuBias());
        mCurrentFrame.SetImuPoseVelocity(Rwb2,twb2,Vwb2);

        mCurrentFrame.mImuBias = mpLastKeyFrame->GetImuBias();
        mCurrentFrame.mPredBias = mCurrentFrame.mImuBias;
        captureRgbdPrediction();
        return true;
    }
    else if((!mbMapUpdated || !mpLastKeyFrame) &&
            mCurrentFrame.mpImuPreintegratedFrame && mLastFrame.isSet())
    {
        if(mbMapUpdated && !mpLastKeyFrame)
            Verbose::PrintMess("IMU anchor KF unavailable after map change; using previous-frame prediction", Verbose::VERBOSITY_NORMAL);
        const Eigen::Vector3f twb1 = mLastFrame.GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mLastFrame.GetImuRotation();
        const Eigen::Vector3f Vwb1 = mLastFrame.GetVelocity();
        Map* predictionMap = mLastFrame.mpLastKeyFrame
            ? mLastFrame.mpLastKeyFrame->GetMap() : mpAtlas->GetCurrentMap();
        const Eigen::Vector3f Gz = predictionMap->GetGravity();
        const float t12 = mCurrentFrame.mpImuPreintegratedFrame->dT;

        Eigen::Matrix3f Rwb2 = IMU::NormalizeRotation(Rwb1 * mCurrentFrame.mpImuPreintegratedFrame->GetDeltaRotation(mLastFrame.mImuBias));
        Eigen::Vector3f twb2 = twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz+ Rwb1 * mCurrentFrame.mpImuPreintegratedFrame->GetDeltaPosition(mLastFrame.mImuBias);
        Eigen::Vector3f Vwb2 = Vwb1 + t12*Gz + Rwb1 * mCurrentFrame.mpImuPreintegratedFrame->GetDeltaVelocity(mLastFrame.mImuBias);

        mCurrentFrame.SetImuPoseVelocity(Rwb2,twb2,Vwb2);

        mCurrentFrame.mImuBias = mLastFrame.mImuBias;
        mCurrentFrame.mPredBias = mCurrentFrame.mImuBias;
        captureRgbdPrediction();
        return true;
    }
    else
    {
        Verbose::PrintMess("IMU prediction skipped: no valid keyframe or previous-frame anchor", Verbose::VERBOSITY_NORMAL);
        return false;
    }

    return false;
}

void Tracking::ResetFrameIMU()
{
    // A relocalized frame can carry marginalized inertial constraints from
    // the SLAM world that existed before the map pose was accepted.  Frame
    // copies shallow-copy mpcpi, so collect every alias first, clear all
    // references, and only then release each allocation once.  The next
    // inertial optimization will rebuild a fresh constraint from the
    // keyframe anchor.
    if(!IsInertialSensor(mSensor))
        return;

    std::set<ConstraintPoseImu*> staleConstraints;
    std::vector<Frame*> aliasedFrames =
        {&mCurrentFrame, &mLastFrame, &mInitialFrame};
    if(mCurrentFrame.mpPrevFrame)
        aliasedFrames.push_back(mCurrentFrame.mpPrevFrame);
    for(Frame* frame : aliasedFrames)
    {
        if(!frame)
            continue;
        if(frame->mpcpi)
            staleConstraints.insert(frame->mpcpi);
        frame->mpcpi = nullptr;
    }
    for(ConstraintPoseImu* constraint : staleConstraints)
        delete constraint;

    if(!mCurrentFrame.isSet())
        return;

    KeyFrame* anchor = mCurrentFrame.mpLastKeyFrame;
    if(!anchor || anchor->isBad())
        anchor = mpLastKeyFrame;

    // Keep the pose accepted by the visual/map matcher.  Only its inertial
    // state is re-anchored here, so a reset cannot move the map pose back to
    // the old local SLAM coordinate system.
    const Sophus::SE3f Twb = mCurrentFrame.GetImuPose();
    Eigen::Vector3f velocity = Eigen::Vector3f::Zero();

    // Preserve the live VI velocity. An accepted absolute pose correction is
    // not motion and must never be divided by the frame interval.
    bool velocityValid = false;
    if(mCurrentFrame.HasVelocity() &&
       mCurrentFrame.GetVelocity().allFinite())
    {
        velocity = mCurrentFrame.GetVelocity();
        velocityValid = true;
    }

    if(!velocityValid && anchor && !anchor->isBad() &&
       anchor->isVelocitySet())
    {
        const Eigen::Vector3f candidate = anchor->GetVelocity();
        if(candidate.allFinite())
        {
            velocity = candidate;
            velocityValid = true;
        }
    }

    // Pose differencing is only meaningful for two direct observations in
    // exactly the same bound map coordinate generation. A persistent fallback
    // pose is propagated state, not another absolute measurement.
    Frame* previous = mCurrentFrame.mpPrevFrame;
    const bool boundDirectPair = !velocityValid &&
        mCurrentFrame.global_map_pose_valid && previous &&
        previous->isSet() && previous->global_map_pose_valid &&
        mCurrentFrame.global_map_id !=
            std::numeric_limits<unsigned long>::max() &&
        mCurrentFrame.global_map_revision !=
            std::numeric_limits<uint64_t>::max() &&
        mCurrentFrame.global_map_id == previous->global_map_id &&
        mCurrentFrame.global_map_revision == previous->global_map_revision;
    if(boundDirectPair)
    {
        const double dt = mCurrentFrame.mTimeStamp - previous->mTimeStamp;
        if(std::isfinite(dt) && dt > 1e-4 && dt < 2.0)
        {
            const Eigen::Vector3f candidate =
                (mCurrentFrame.GetImuPosition() - previous->GetImuPosition()) /
                static_cast<float>(dt);
            if(candidate.allFinite())
                velocity = candidate;
        }
    }

    auto finiteBias = [](const IMU::Bias& bias) {
        return std::isfinite(bias.bax) && std::isfinite(bias.bay) &&
               std::isfinite(bias.baz) && std::isfinite(bias.bwx) &&
               std::isfinite(bias.bwy) && std::isfinite(bias.bwz);
    };
    IMU::Bias bias = mCurrentFrame.mImuBias;
    if(!finiteBias(bias) && anchor && !anchor->isBad())
        bias = anchor->GetImuBias();

    mCurrentFrame.SetImuPoseVelocity(Twb.rotationMatrix(), Twb.translation(),
                                     velocity);
    mCurrentFrame.mImuBias = bias;
    mCurrentFrame.mPredBias = bias;
    mLastBias = bias;
    if(anchor)
        mCurrentFrame.mpLastKeyFrame = anchor;

    // The keyframe accumulator contains valid raw measurements and remains
    // the proper anchor for the next frame.  Apply the accepted bias without
    // resetting its interval; resetting it to zero would make the next
    // prediction jump back to the keyframe pose.
    if(mpImuPreintegratedFromLastKF)
    {
        mpImuPreintegratedFromLastKF->SetNewBias(bias);
        mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;
    }

    std::cout << "[Tracking] IMU state re-anchored after map recovery at frame "
              << mCurrentFrame.mnId << std::endl;
}

void Tracking::InvalidatePersistentMapPoseState(
    bool invalidate_installed_world)
{
    mbPersistentMapPoseStateValid = false;
    mnPersistentMapId = std::numeric_limits<unsigned long>::max();
    mnPersistentMapRevision = std::numeric_limits<uint64_t>::max();
    mCurrentFrame.persistent_map_pose_valid = false;
    mCurrentFrame.persistent_map_id =
        std::numeric_limits<unsigned long>::max();
    mCurrentFrame.persistent_map_revision =
        std::numeric_limits<uint64_t>::max();
    mLastFrame.persistent_map_pose_valid = false;
    mLastFrame.persistent_map_id =
        std::numeric_limits<unsigned long>::max();
    mLastFrame.persistent_map_revision =
        std::numeric_limits<uint64_t>::max();
    if(invalidate_installed_world)
        mbPersistentMapWorldInstalled = false;
}

void Tracking::UpdatePersistentMapPoseState(bool direct_map_observation)
{
    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!map || !mCurrentFrame.isSet() ||
       !mbPersistentMapWorldInstalled)
    {
        mCurrentFrame.persistent_map_pose_valid = false;
        mbPersistentMapPoseStateValid = false;
        return;
    }

    const unsigned long mapId = map->GetId();
    const uint64_t revision = map->GetCoordinateRevisionEpoch();
    if(mnPersistentMapId != std::numeric_limits<unsigned long>::max() &&
       mnPersistentMapId != mapId)
    {
        InvalidatePersistentMapPoseState(true);
        return;
    }

    // InformCoordinateRevision changes the representation generation but not
    // the physical world. Rebind the frame markers instead of dropping a
    // valid persistent trajectory at every backend correction.
    if(mLastFrame.persistent_map_pose_valid &&
       mLastFrame.persistent_map_id == mapId)
        mLastFrame.persistent_map_revision = revision;

    const bool direct = direct_map_observation &&
        mCurrentFrame.global_map_pose_valid &&
        (mCurrentFrame.global_map_id ==
             std::numeric_limits<unsigned long>::max() ||
         mCurrentFrame.global_map_id == mapId) &&
        (mCurrentFrame.global_map_revision ==
             std::numeric_limits<uint64_t>::max() ||
         mCurrentFrame.global_map_revision == revision);
    const bool inherited = mbPersistentMapPoseStateValid &&
        mLastFrame.persistent_map_pose_valid &&
        mLastFrame.persistent_map_id == mapId &&
        mCurrentFrame.GetPose().matrix().allFinite();
    mCurrentFrame.persistent_map_pose_valid = direct || inherited;
    if(mCurrentFrame.persistent_map_pose_valid)
    {
        mCurrentFrame.persistent_map_id = mapId;
        mCurrentFrame.persistent_map_revision = revision;
        mbPersistentMapPoseStateValid = true;
        mnPersistentMapId = mapId;
        mnPersistentMapRevision = revision;
    }
    else
    {
        mCurrentFrame.persistent_map_id =
            std::numeric_limits<unsigned long>::max();
        mCurrentFrame.persistent_map_revision =
            std::numeric_limits<uint64_t>::max();
        mbPersistentMapPoseStateValid = false;
    }
}

void Tracking::AdoptGlobalMapPoseState()
{
    if(!mCurrentFrame.isSet())
        return;
    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!map)
        return;

    // The optimizer has already verified the absolute camera pose.  Rebuild
    // only the inertial state once at the handoff; this prevents a pre-map
    // local velocity/preintegrated marginal prior from being reused after the
    // coordinate change.
    if(IsInertialSensor(mSensor))
    {
        const Sophus::SE3f Twb = mCurrentFrame.GetImuPose();
        Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
        // The optimizer has already synchronized the IMU velocity with this
        // accepted map pose. A displacement from a fallback frame can include
        // the global pose correction and must not be divided by a short dt.
        if(mCurrentFrame.HasVelocity() &&
           mCurrentFrame.GetVelocity().allFinite())
            velocity = mCurrentFrame.GetVelocity();
        mCurrentFrame.SetImuPoseVelocity(
            Twb.rotationMatrix(), Twb.translation(), velocity);
        mCurrentFrame.mPredBias = mCurrentFrame.mImuBias;
        mLastBias = mCurrentFrame.mImuBias;
        // Frame copies shallow-copy mpcpi.  The current, previous and
        // initial frames can therefore all refer to the same marginalized
        // constraint.  Clear every alias before deleting the allocation;
        // deleting only the current pointer leaves a dangling alias that
        // can be reused or freed a second time by the next IMU update.
        std::set<ConstraintPoseImu*> staleConstraints;
        std::vector<Frame*> aliasedFrames =
            {&mCurrentFrame, &mLastFrame, &mInitialFrame};
        if(mCurrentFrame.mpPrevFrame)
            aliasedFrames.push_back(mCurrentFrame.mpPrevFrame);
        for(Frame* frame : aliasedFrames)
        {
            if(!frame)
                continue;
            if(frame->mpcpi)
                staleConstraints.insert(frame->mpcpi);
            frame->mpcpi = nullptr;
        }
        for(ConstraintPoseImu* constraint : staleConstraints)
            delete constraint;
    }
    mbPersistentMapWorldInstalled = true;
    mCurrentFrame.persistent_map_pose_valid = true;
    mCurrentFrame.persistent_map_id = map->GetId();
    mCurrentFrame.persistent_map_revision =
        map->GetCoordinateRevisionEpoch();
    mbPersistentMapPoseStateValid = true;
    mnPersistentMapId = map->GetId();
    mnPersistentMapRevision = map->GetCoordinateRevisionEpoch();
}

bool Tracking::TryRelativeMapConstraintRecovery()
{
    const bool debugRecovery = TrackingEnvFlag(
        "ROOM_MAPPING_DEBUG_RELATIVE_RECOVERY", false);
    const auto reject = [this, debugRecovery](const char* reason) {
        if(debugRecovery)
        {
            std::cerr << "[Tracking] relative recovery skipped: "
                      << reason << " frame=" << mCurrentFrame.mnId
                      << " consumed="
                      << (mbRelativeMapConstraintConsumedThisFrame ? 1 : 0)
                      << " accepted="
                      << (mbRelativeMapConstraintAcceptedThisFrame ? 1 : 0)
                      << " state=" << static_cast<int>(mState)
                      << std::endl;
        }
        return false;
    };

    // A relative factor is a local odometry measurement. It is safe to use
    // it after ordinary local-map tracking fails even when no IMU prediction
    // was available, provided the current frame still has a finite pose.
    // Keep this attempt one-shot per frame so the same factor cannot be
    // repeatedly optimized after a rejected transaction.
    if(mbRelativeMapConstraintRecoveryAttemptedThisFrame ||
       !mbCurrentRelativeMapConstraint)
        return reject(mbRelativeMapConstraintRecoveryAttemptedThisFrame
                          ? "already_attempted" : "no_current_factor");

    if(!mCurrentRelativeMapConstraint.IsFinite())
        return reject("invalid_factor");

    Map* recoveryMap = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(IsInertialSensor(mSensor) && mpAtlas &&
       mpAtlas->isImuInitialized() && recoveryMap &&
       CanReuseRelativeMapInertialState(
           mCurrentFrame, mCurrentRelativeMapConstraint,
           mbRelativeMapConstraintOptimizedThisFrame,
           mbRelativeMapConstraintAppliedThisFrame,
           recoveryMap->GetId(),
           recoveryMap->GetCoordinateRevisionEpoch(),
           mnVisualRecoveryEpoch))
    {
        // TrackLocalMap already used this relative measurement jointly with
        // the IMU state. Its visual-inlier gate can still reject tracking,
        // but rerunning the same factor from a fixed KF would discard the
        // just-generated state/prior after consuming the previous prior.
        // RECENTLY_LOST rollback restores these markers to false, so a
        // reverted or previous-frame optimization cannot take this branch.
        mbRelativeMapConstraintRecoveryAttemptedThisFrame = true;
        mbRelativeMapConstraintRecoveryAppliedThisFrame = true;
        mnLastRelativeInertialRecoveryFrameId = mCurrentFrame.mnId;
        mnMatchesInliers = 0;
        if(debugRecovery)
        {
            std::cerr << "[Tracking] relative recovery applied frame="
                      << mCurrentFrame.mnId << " optimizer="
                      << (mCurrentFrame.global_map_optimization.path == 3
                              ? "reuse_last_frame_vi" : "reuse_keyframe_vi")
                      << " translation_residual_m="
                      << mRelativeMapConstraintTranslationResidualBeforeMThisFrame
                      << "->"
                      << mRelativeMapConstraintTranslationResidualAfterMThisFrame
                      << " rotation_residual_rad="
                      << mRelativeMapConstraintRotationResidualBeforeRadThisFrame
                      << "->"
                      << mRelativeMapConstraintRotationResidualAfterRadThisFrame
                      << " velocity_mps=" << mCurrentFrame.GetVelocity().norm()
                      << " marginal_prior=1 reused_state=1" << std::endl;
        }
        return true;
    }

    // The normal OK/RECENTLY_LOST paths usually provide a motion-model or
    // IMU pose before this function is reached.  The LOST path does not run
    // either predictor, however, so a valid relative factor would otherwise
    // be discarded solely because mCurrentFrame has no pose bit set.  The
    // factor itself contains the complete local-coordinate pose measurement
    // implied by the previous matched frame; use it as a local seed.  This
    // does not install or publish any persistent-map transform.
    double translationResidualBeforeM =
        std::numeric_limits<double>::quiet_NaN();
    double rotationResidualBeforeRad =
        std::numeric_limits<double>::quiet_NaN();
    const bool hadPoseBeforeRecovery = mCurrentFrame.isSet() &&
        mCurrentFrame.GetPose().matrix().allFinite();
    if(hadPoseBeforeRecovery) {
        RelativeMapConstraintResidual(
            mCurrentRelativeMapConstraint, mCurrentFrame.GetPose(),
            &translationResidualBeforeM, &rotationResidualBeforeRad);
    }
    bool seededCurrentPose = false;
    if(!mCurrentFrame.isSet() ||
       !mCurrentFrame.GetPose().matrix().allFinite())
    {
        const Sophus::SE3f currentFromLocal =
            mCurrentRelativeMapConstraint.previous_camera_from_current_camera
                .inverse() *
            mCurrentRelativeMapConstraint.previous_camera_from_local;
        if(!currentFromLocal.matrix().allFinite())
            return reject("invalid_local_seed");
        mCurrentFrame.SetPose(currentFromLocal);
        seededCurrentPose = true;
    }

    const RelativeMapConstraint recoveryConstraint =
        RelativeConstraintForOptimization(mCurrentRelativeMapConstraint);

    mbRelativeMapConstraintRecoveryAttemptedThisFrame = true;
    bool relativeEdgeAdded = false;
    bool usedInertialRecovery = false;
    bool usedLastFrameRecovery = false;
    KeyFrame* inertialAnchor = mCurrentFrame.mpLastKeyFrame;
    if(!inertialAnchor || inertialAnchor->isBad())
        inertialAnchor = mpLastKeyFrame;
    IMU::Preintegrated* inertialRecoveryIntegration =
        mpImuPreintegratedFromLastKF
            ? mpImuPreintegratedFromLastKF
            : mCurrentFrame.mpImuPreintegrated;
    Eigen::Matrix3d gyroCovariance = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d accelCovariance = Eigen::Matrix3d::Zero();
    if(inertialRecoveryIntegration)
    {
        gyroCovariance =
            inertialRecoveryIntegration->C.block<3,3>(9,9).cast<double>();
        accelCovariance =
            inertialRecoveryIntegration->C.block<3,3>(12,12).cast<double>();
    }
    Map* activeMap = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    const bool inertialIntegrationFinite =
        inertialRecoveryIntegration &&
        std::isfinite(inertialRecoveryIntegration->dT) &&
        inertialRecoveryIntegration->dT > 0.0f &&
        inertialRecoveryIntegration->C.allFinite() &&
        inertialRecoveryIntegration->Info.allFinite() &&
        inertialRecoveryIntegration->dR.allFinite() &&
        inertialRecoveryIntegration->dV.allFinite() &&
        inertialRecoveryIntegration->dP.allFinite() &&
        gyroCovariance.inverse().allFinite() &&
        accelCovariance.inverse().allFinite();
    const bool hasInertialRecoveryAnchor =
        IsInertialSensor(mSensor) && mpAtlas &&
        mpAtlas->isImuInitialized() && inertialAnchor &&
        !inertialAnchor->isBad() && activeMap &&
        inertialAnchor->GetMap() == activeMap &&
        inertialAnchor->GetImuPosition().allFinite() &&
        inertialAnchor->GetImuRotation().allFinite() &&
        inertialAnchor->GetVelocity().allFinite() &&
        inertialIntegrationFinite;
    const IMU::Preintegrated* frameIntegration =
        mCurrentFrame.mpImuPreintegratedFrame;
    const double frameInterval =
        mCurrentFrame.mTimeStamp - mLastFrame.mTimeStamp;
    const bool hasLastFrameRecoveryAnchor = hasInertialRecoveryAnchor &&
        !mbMapUpdated && mCurrentFrame.mpPrevFrame == &mLastFrame &&
        mCurrentFrame.mnId == mLastFrame.mnId + 1 &&
        mnLastFrameImuPriorFrameId ==
            static_cast<long long>(mLastFrame.mnId) &&
        mnLastFrameImuPriorMapId ==
            static_cast<uint64_t>(activeMap->GetId()) &&
        mnLastFrameImuPriorMapRevision ==
            activeMap->GetCoordinateRevisionEpoch() &&
        mLastFrame.isSet() &&
        mLastFrame.GetPose().matrix().allFinite() &&
        mLastFrame.HasVelocity() && mLastFrame.GetVelocity().allFinite() &&
        FiniteInertialBias(mLastFrame.mImuBias) &&
        FiniteInertialBias(mLastFrame.mPredBias) &&
        FiniteMarginalPrior(mLastFrame.mpcpi) &&
        mCurrentFrame.HasVelocity() &&
        mCurrentFrame.GetVelocity().allFinite() &&
        FiniteInertialBias(mCurrentFrame.mImuBias) &&
        FiniteInertialBias(mCurrentFrame.mPredBias) &&
        frameIntegration && std::isfinite(frameInterval) &&
        frameInterval > 0.0 && frameInterval <= 1.0 &&
        std::isfinite(frameIntegration->dT) &&
        frameIntegration->dT > 0.0f &&
        std::abs(frameIntegration->dT - frameInterval) <=
            std::max(1e-4, 0.01 * frameInterval) &&
        frameIntegration->C.allFinite() &&
        frameIntegration->Info.allFinite() &&
        frameIntegration->dR.allFinite() &&
        frameIntegration->dV.allFinite() &&
        frameIntegration->dP.allFinite();
    const Sophus::SE3f recoverySeedPose = mCurrentFrame.GetPose();
    const bool recoverySeedVelocityValid = mCurrentFrame.HasVelocity() &&
        mCurrentFrame.GetVelocity().allFinite();
    const Eigen::Vector3f recoverySeedVelocity = recoverySeedVelocityValid
        ? mCurrentFrame.GetVelocity() : Eigen::Vector3f::Zero();
    const IMU::Bias recoverySeedBias = mCurrentFrame.mImuBias;
    const IMU::Bias recoverySeedPredBias = mCurrentFrame.mPredBias;
    const vector<MapPoint*> recoverySeedMapPoints =
        mCurrentFrame.mvpMapPoints;
    const vector<bool> recoverySeedOutliers = mCurrentFrame.mvbOutlier;
    const GlobalMapOptimizationStats recoverySeedMapStats =
        mCurrentFrame.global_map_optimization;
    struct SavedRecoveryPrior {
        Frame* frame;
        ConstraintPoseImu* original;
        ConstraintPoseImu* backup;
    };
    std::vector<SavedRecoveryPrior> savedRecoveryPriors;
    ConstraintPoseImu* discardedCurrentPrior = nullptr;
    ConstraintPoseImu* consumedPreviousPrior = nullptr;
    if(hasLastFrameRecoveryAnchor)
    {
        // Preserve the actual previous-state uncertainty. ResetFrameIMU()
        // would discard it and fix all four keyframe state vertices instead.
        // Snapshot values, not raw aliases: the last-frame optimizer consumes
        // the previous allocation even if the recovered state is rejected.
        std::set<Frame*> liveFrameSet;
        std::vector<Frame*> pendingFrames =
            {&mCurrentFrame, &mLastFrame, &mInitialFrame,
             mCurrentFrame.mpPrevFrame};
        while(!pendingFrames.empty())
        {
            Frame* frame = pendingFrames.back();
            pendingFrames.pop_back();
            if(!frame || !liveFrameSet.insert(frame).second)
                continue;
            ConstraintPoseImu* original = frame->mpcpi;
            savedRecoveryPriors.push_back({frame, original,
                original ? new ConstraintPoseImu(*original) : nullptr});
            if(frame->mpPrevFrame)
                pendingFrames.push_back(frame->mpPrevFrame);
        }

        ConstraintPoseImu* previousPrior = mLastFrame.mpcpi;
        if(mCurrentFrame.mpcpi && mCurrentFrame.mpcpi != previousPrior)
        {
            // A rejected earlier optimizer may have already attached a
            // current-frame prior. The optimizer overwrites it, so release
            // that allocation once after detaching all shallow aliases.
            discardedCurrentPrior = mCurrentFrame.mpcpi;
            for(const SavedRecoveryPrior& saved : savedRecoveryPriors)
                if(saved.frame->mpcpi == discardedCurrentPrior)
                    saved.frame->mpcpi = nullptr;
            delete discardedCurrentPrior;
        }
        mCurrentFrame.mpcpi = nullptr;
        mCurrentFrame.mpLastKeyFrame = inertialAnchor;
        mCurrentFrame.mpImuPreintegrated = inertialRecoveryIntegration;
        Optimizer::PoseInertialOptimizationLastFrame(
            &mCurrentFrame, false, nullptr, nullptr,
            &recoveryConstraint, &relativeEdgeAdded);
        usedInertialRecovery = true;
        usedLastFrameRecovery = true;
        if(mLastFrame.mpcpi == nullptr)
        {
            consumedPreviousPrior = previousPrior;
            // Only the optimizer's previous frame is cleared after delete.
            // Detach every other alias before any later reset can free it.
            for(const SavedRecoveryPrior& saved : savedRecoveryPriors)
                if(saved.frame != &mCurrentFrame &&
                   saved.original == consumedPreviousPrior &&
                   saved.frame->mpcpi == consumedPreviousPrior)
                    saved.frame->mpcpi = nullptr;
        }
    }
    else if(hasInertialRecoveryAnchor)
    {
        // PoseOptimization changes only Tcw.  On a recovered frame that
        // leaves velocity, bias, and the marginalized IMU prior attached to
        // the pre-correction state; the next frame can then be pulled back
        // toward the old trajectory.  Rebuild the current state in the same
        // inertial graph as the relative factor, using the accumulated
        // keyframe-to-current IMU measurements.  Clearing aliased frame
        // priors first makes the keyframe edge the sole temporal anchor and
        // lets this optimizer produce a fresh mpcpi for the next frame.
        mCurrentFrame.mpLastKeyFrame = inertialAnchor;
        ResetFrameIMU();
        if(mCurrentFrame.mpImuPreintegrated)
        {
            Optimizer::PoseInertialOptimizationLastKeyFrame(
                &mCurrentFrame, false, nullptr, nullptr,
                &recoveryConstraint, &relativeEdgeAdded);
            usedInertialRecovery = true;
        }
    }
    if(!usedInertialRecovery)
    {
        Optimizer::PoseOptimization(
            &mCurrentFrame, nullptr, nullptr,
            &recoveryConstraint, &relativeEdgeAdded);
    }
    const ConstraintPoseImu* freshMarginalPrior = mCurrentFrame.mpcpi;
    const bool inertialStateFinite = !usedInertialRecovery ||
        (mCurrentFrame.HasVelocity() &&
         mCurrentFrame.GetVelocity().allFinite() &&
         FiniteInertialBias(mCurrentFrame.mImuBias) &&
         FiniteInertialBias(mCurrentFrame.mPredBias) &&
         FiniteMarginalPrior(freshMarginalPrior));
    if(!relativeEdgeAdded || !mCurrentFrame.isSet() ||
       !mCurrentFrame.GetPose().matrix().allFinite() ||
       !inertialStateFinite)
    {
        if(usedInertialRecovery)
        {
            ConstraintPoseImu* attemptedPrior = mCurrentFrame.mpcpi;
            if(usedLastFrameRecovery)
            {
                std::set<ConstraintPoseImu*> originalsToDelete;
                for(const SavedRecoveryPrior& saved : savedRecoveryPriors)
                {
                    saved.frame->mpcpi = nullptr;
                    if(saved.original &&
                       saved.original != discardedCurrentPrior &&
                       saved.original != consumedPreviousPrior)
                        originalsToDelete.insert(saved.original);
                }
                delete attemptedPrior;
                for(ConstraintPoseImu* prior : originalsToDelete)
                    delete prior;
                for(const SavedRecoveryPrior& saved : savedRecoveryPriors)
                    saved.frame->mpcpi = saved.backup;
            }
            else
            {
                delete attemptedPrior;
                mCurrentFrame.mpcpi = nullptr;
            }
            mCurrentFrame.SetPose(recoverySeedPose);
            if(recoverySeedVelocityValid)
                mCurrentFrame.SetVelocity(recoverySeedVelocity);
            else
                mCurrentFrame.ClearVelocity();
            mCurrentFrame.mImuBias = recoverySeedBias;
            mCurrentFrame.mPredBias = recoverySeedPredBias;
            mCurrentFrame.mvpMapPoints = recoverySeedMapPoints;
            mCurrentFrame.mvbOutlier = recoverySeedOutliers;
            mCurrentFrame.global_map_optimization = recoverySeedMapStats;
        }
        if(seededCurrentPose)
            mCurrentFrame.ClearPose();
        return reject(!relativeEdgeAdded ? "relative_edge_not_added" :
                      !inertialStateFinite ? "inertial_state_invalid" :
                      "optimizer_invalid_pose");
    }
    for(const SavedRecoveryPrior& saved : savedRecoveryPriors)
        delete saved.backup;
    if(usedInertialRecovery)
        mnLastRelativeInertialRecoveryFrameId = mCurrentFrame.mnId;

    mbRelativeMapConstraintOptimizedThisFrame = true;
    mbRelativeMapConstraintAppliedThisFrame = true;
    mbRelativeMapConstraintRecoveryAppliedThisFrame = true;
    mRelativeMapConstraintTranslationResidualBeforeMThisFrame =
        translationResidualBeforeM;
    mRelativeMapConstraintRotationResidualBeforeRadThisFrame =
        rotationResidualBeforeRad;
    RelativeMapConstraintResidual(
        mCurrentRelativeMapConstraint, mCurrentFrame.GetPose(),
        &mRelativeMapConstraintTranslationResidualAfterMThisFrame,
        &mRelativeMapConstraintRotationResidualAfterRadThisFrame);
    // The factor supplies continuity but no local MapPoint inliers. Keep the
    // frame out of keyframe/map-evidence promotion while still allowing its
    // finite local pose to be exported as part of the SLAM trajectory.
    mnMatchesInliers = 0;
    if(debugRecovery)
    {
        std::cerr << "[Tracking] relative recovery applied frame="
                  << mCurrentFrame.mnId
                  << " optimizer="
                  << (usedLastFrameRecovery ? "last_frame_vi" :
                      usedInertialRecovery ? "keyframe_vi" : "pose_only")
                  << " robust_kernel="
                  << (recoveryConstraint.robust_kernel_enabled ? 1 : 0)
                  << " translation_residual_m="
                  << mRelativeMapConstraintTranslationResidualBeforeMThisFrame
                  << "->"
                  << mRelativeMapConstraintTranslationResidualAfterMThisFrame
                  << " rotation_residual_rad="
                  << mRelativeMapConstraintRotationResidualBeforeRadThisFrame
                  << "->"
                  << mRelativeMapConstraintRotationResidualAfterRadThisFrame
                  << " velocity_mps="
                  << (mCurrentFrame.HasVelocity()
                          ? mCurrentFrame.GetVelocity().norm() : -1.0f)
                  << " marginal_prior="
                  << (mCurrentFrame.mpcpi ? 1 : 0) << std::endl;
    }
    return true;
}


void Tracking::Track()
{

    mbCurrentPoseHeldThisFrame = false;
    const auto holdLastFiniteLocalPose = [this]() {
        if(mCurrentFrame.isSet() &&
           mCurrentFrame.GetPose().matrix().allFinite())
            return false;
        if(!mLastFrame.isSet() ||
           !mLastFrame.GetPose().matrix().allFinite())
            return false;

        // This is only a continuity placeholder. It carries no visual/IMU
        // evidence and is explicitly marked so exporters can retain the row
        // without treating it as a map update or a trusted pose.
        mCurrentFrame.SetPose(mLastFrame.GetPose());
        if(mLastFrame.HasVelocity() &&
           mLastFrame.GetVelocity().allFinite())
            mCurrentFrame.SetVelocity(mLastFrame.GetVelocity());
        else
            mCurrentFrame.ClearVelocity();
        mCurrentFrame.mImuBias = mLastFrame.mImuBias;
        mCurrentFrame.mPredBias = mLastFrame.mImuBias;
        mCurrentFrame.global_map_pose_valid = false;
        mCurrentFrame.persistent_map_pose_valid = false;
        mCurrentFrame.global_map_optimization = GlobalMapOptimizationStats();
        fill(mCurrentFrame.mvpMapPoints.begin(),
             mCurrentFrame.mvpMapPoints.end(),
             static_cast<MapPoint*>(NULL));
        fill(mCurrentFrame.mvbOutlier.begin(),
             mCurrentFrame.mvbOutlier.end(), false);
        mnMatchesInliers = 0;
        mCurrentFrame.mpReferenceKF = mpReferenceKF;
        mbCurrentPoseHeldThisFrame = true;
        return true;
    };

    // Temporary persistent points belong to this frame's prior transaction.
    // A committed frame clears the list below; clearing here also prevents a
    // stale transaction from being reused after an early-return path.
    mPersistentGlobalMapPointsCreatedThisFrame.clear();

    // Consume the external pose measurement once for this input frame.  The
    // map/revision binding is checked again under mMutexMapUpdate below, so a
    // prior cannot be applied across an Atlas reset or coordinate install.
    mbCurrentGlobalPosePrior = false;
    mbGlobalPosePriorConsumedThisFrame = false;
    mbGlobalPosePriorAcceptedThisFrame = false;
    mbGlobalPosePriorOptimizedThisFrame = false;
    mbGlobalPosePriorAppliedThisFrame = false;
    mbGlobalPosePriorDeltaTestedThisFrame = false;
    mbGlobalPosePriorDeltaWithinLimitThisFrame = false;
    mbGlobalPriorInitializationWaitingThisFrame = false;
    mGlobalPosePriorTranslationDeltaMThisFrame =
        std::numeric_limits<double>::quiet_NaN();
    mGlobalPosePriorRotationDeltaRadThisFrame =
        std::numeric_limits<double>::quiet_NaN();
    mnGlobalPosePriorFrameIdThisFrame = -1;
    GlobalPosePrior consumedGlobalPosePrior;
    const bool hasConsumedGlobalPosePrior =
        ConsumeGlobalPosePrior(&consumedGlobalPosePrior);
    if(hasConsumedGlobalPosePrior)
    {
        mbGlobalPosePriorConsumedThisFrame = true;
        mnGlobalPosePriorFrameIdThisFrame =
            consumedGlobalPosePrior.frame_id;
    }

    // Relative map constraints are local odometry factors.  Consume one at
    // the same frame boundary as the legacy absolute prior, but keep all
    // state and acknowledgements separate so this path can never install or
    // inherit persistent-map coordinates.
    mbCurrentRelativeMapConstraint = false;
    mbRelativeMapConstraintConsumedThisFrame = false;
    mbRelativeMapConstraintAcceptedThisFrame = false;
    mbRelativeMapConstraintOptimizedThisFrame = false;
    mbRelativeMapConstraintAppliedThisFrame = false;
    mbRelativeMapConstraintRecoveryAttemptedThisFrame = false;
    mbRelativeMapConstraintRecoveryAppliedThisFrame = false;
    mRelativeMapConstraintTranslationResidualBeforeMThisFrame =
        std::numeric_limits<double>::quiet_NaN();
    mRelativeMapConstraintTranslationResidualAfterMThisFrame =
        std::numeric_limits<double>::quiet_NaN();
    mRelativeMapConstraintRotationResidualBeforeRadThisFrame =
        std::numeric_limits<double>::quiet_NaN();
    mRelativeMapConstraintRotationResidualAfterRadThisFrame =
        std::numeric_limits<double>::quiet_NaN();
    mnRelativeMapConstraintPreviousFrameId = -1;
    mnRelativeMapConstraintCurrentFrameId = -1;
    RelativeMapConstraint consumedRelativeMapConstraint;
    if(ConsumeRelativeMapConstraint(&consumedRelativeMapConstraint))
    {
        const bool debugRelativeRecovery = TrackingEnvFlag(
            "ROOM_MAPPING_DEBUG_RELATIVE_RECOVERY", false);
        mbRelativeMapConstraintConsumedThisFrame = true;
        mnRelativeMapConstraintPreviousFrameId =
            consumedRelativeMapConstraint.previous_frame_id;
        mnRelativeMapConstraintCurrentFrameId =
            consumedRelativeMapConstraint.current_frame_id;
        // The local anchor is valid only inside the visual-recovery
        // generation in which it was captured.  A stale factor would tie a
        // newly reinitialized local map to an old coordinate chain even
        // though both endpoint transforms are individually finite.
        const bool relativeConstraintGenerationMatches =
            consumedRelativeMapConstraint.source_generation ==
            mnVisualRecoveryEpoch;
        const bool relativeConstraintFinite =
            consumedRelativeMapConstraint.IsFinite();
        if(relativeConstraintFinite && relativeConstraintGenerationMatches)
        {
            mCurrentRelativeMapConstraint =
                consumedRelativeMapConstraint;
            mbCurrentRelativeMapConstraint = true;
            mbRelativeMapConstraintAcceptedThisFrame = true;
        }
        else if(debugRelativeRecovery)
        {
            std::cerr << "[Tracking] relative factor rejected at consume: "
                      << (!relativeConstraintFinite ? "invalid_factor" :
                          "stale_generation")
                      << " frame=" << mCurrentFrame.mnId
                      << " source_generation="
                      << consumedRelativeMapConstraint.source_generation
                      << " tracker_generation=" << mnVisualRecoveryEpoch
                      << std::endl;
        }
    }

    {
        std::lock_guard<std::mutex> lock(mMutexOnlineMapVio);
        mbCurrentMapRelativeObservation = mbPendingMapRelativeObservation;
        if(mbPendingMapRelativeObservation) {
            mCurrentMapRelativeObservation = mPendingMapRelativeObservation;
            mnCurrentMapRelativeObservationGeneration =
                mnPendingMapRelativeObservationGeneration;
        }
        mbPendingMapRelativeObservation = false;
    }

    // This is a per-frame marker.  A geometric recovery pose may be used to
    // bridge a feature-poor interval, but it must never be mistaken for a
    // map-supported frame when deciding keyframe insertion or state recovery.
    mbRgbdRecoveryFrame = false;
    // TrackWithMotionModel() and the RECENTLY_LOST branch may call
    // PredictStateIMU() before depth recovery.  Capture only this frame's
    // prediction; never reuse the previous frame's prediction after a visual
    // attempt has failed.
    mbRgbdImuPredictionValid = false;

    if (bStepByStep)
    {
        std::cout << "Tracking: Waiting to the next step" << std::endl;
        while(!mbStep && bStepByStep)
            usleep(500);
        mbStep = false;
    }

    if(mpLocalMapper->mbBadImu)
    {
        cout << "TRACK: Reset map because local mapper set the bad imu flag " << endl;
        mpSystem->ResetActiveMap();
        return;
    }

    Map* pCurrentMap = mpAtlas->GetCurrentMap();
    if(!pCurrentMap)
    {
        cout << "ERROR: There is not an active map in the atlas" << endl;
    }
    // A relative factor stores only the anchor pose value, never a
    // map-to-local transform.  Reject it when the Atlas generation that
    // produced that value has already changed (map replacement, BA
    // coordinate revision, or a reset).  This prevents an old local pose
    // snapshot from pulling a new coordinate chain toward stale geometry.
    if(mbCurrentRelativeMapConstraint && pCurrentMap &&
       mCurrentRelativeMapConstraint.local_map_id !=
           RelativeMapConstraint::kInvalidMapVersion &&
       mCurrentRelativeMapConstraint.local_coordinate_revision !=
           RelativeMapConstraint::kInvalidMapVersion &&
       (mCurrentRelativeMapConstraint.local_map_id !=
            static_cast<uint64_t>(pCurrentMap->GetId()) ||
        mCurrentRelativeMapConstraint.local_coordinate_revision !=
            pCurrentMap->GetCoordinateRevisionEpoch()))
    {
        if(TrackingEnvFlag("ROOM_MAPPING_DEBUG_RELATIVE_RECOVERY", false))
        {
            std::cerr << "[Tracking] relative factor rejected at map check: "
                      << "frame=" << mCurrentFrame.mnId
                      << " factor_map="
                      << mCurrentRelativeMapConstraint.local_map_id
                      << " active_map=" << pCurrentMap->GetId()
                      << " factor_revision="
                      << mCurrentRelativeMapConstraint.local_coordinate_revision
                      << " active_revision="
                      << pCurrentMap->GetCoordinateRevisionEpoch()
                      << std::endl;
        }
        mbCurrentRelativeMapConstraint = false;
        mbRelativeMapConstraintAcceptedThisFrame = false;
    }

    if(mState!=NO_IMAGES_YET)
    {
        if(mLastFrame.mTimeStamp>mCurrentFrame.mTimeStamp)
        {
            cerr << "ERROR: Frame with a timestamp older than previous frame detected!" << endl;
            unique_lock<mutex> lock(mMutexImuQueue);
            mlQueueImuData.clear();
            CreateMapInAtlas();
            return;
        }
        else if(mCurrentFrame.mTimeStamp>mLastFrame.mTimeStamp+1.0)
        {
            // cout << mCurrentFrame.mTimeStamp << ", " << mLastFrame.mTimeStamp << endl;
            // cout << "id last: " << mLastFrame.mnId << "    id curr: " << mCurrentFrame.mnId << endl;
            if(mpAtlas->isInertial())
            {

                if(mpAtlas->isImuInitialized())
                {
                    cout << "Timestamp jump detected. State set to LOST. Reseting IMU integration..." << endl;
                    if(!pCurrentMap->GetIniertialBA2())
                    {
                        mpSystem->ResetActiveMap();
                    }
                    else
                    {
                        CreateMapInAtlas();
                    }
                }
                else
                {
                    cout << "Timestamp jump detected, before IMU initialization. Reseting..." << endl;
                    mpSystem->ResetActiveMap();
                }
                return;
            }

        }
    }


    if ((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && mpLastKeyFrame)
        mCurrentFrame.SetNewBias(mpLastKeyFrame->GetImuBias());

    const bool bFirstFrameOfMap = (mState == NO_IMAGES_YET);
    if(bFirstFrameOfMap)
    {
        mState = NOT_INITIALIZED;
    }

    mLastProcessedState=mState;

    if ((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) &&
        (!mbCreatedMap || bFirstFrameOfMap))
    {
#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_StartPreIMU = std::chrono::steady_clock::now();
#endif
        PreintegrateIMU(bFirstFrameOfMap);
#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_EndPreIMU = std::chrono::steady_clock::now();

        double timePreImu = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndPreIMU - time_StartPreIMU).count();
        vdIMUInteg_ms.push_back(timePreImu);
#endif

    }
    mbCreatedMap = false;

    // Get Map Mutex -> Map cannot be changed
    unique_lock<mutex> lock(pCurrentMap->mMutexMapUpdate);

    // The first relative-factor generation check above is only an early
    // rejection. Local mapping can finish a coordinate-changing BA while this
    // tracker waits for mMutexMapUpdate, so validate the anchor again after
    // acquiring the same lock that protects the map revision. Otherwise the
    // factor can be accepted against one revision and optimized against the
    // next one.
    if(mbCurrentRelativeMapConstraint &&
       mCurrentRelativeMapConstraint.local_map_id !=
           RelativeMapConstraint::kInvalidMapVersion &&
       mCurrentRelativeMapConstraint.local_coordinate_revision !=
           RelativeMapConstraint::kInvalidMapVersion &&
       (mCurrentRelativeMapConstraint.local_map_id !=
            static_cast<uint64_t>(pCurrentMap->GetId()) ||
        mCurrentRelativeMapConstraint.local_coordinate_revision !=
            pCurrentMap->GetCoordinateRevisionEpoch()))
    {
        if(TrackingEnvFlag("ROOM_MAPPING_DEBUG_RELATIVE_RECOVERY", false))
        {
            std::cerr << "[Tracking] relative factor rejected after map lock: "
                      << "frame=" << mCurrentFrame.mnId
                      << " factor_map="
                      << mCurrentRelativeMapConstraint.local_map_id
                      << " active_map=" << pCurrentMap->GetId()
                      << " factor_revision="
                      << mCurrentRelativeMapConstraint.local_coordinate_revision
                      << " active_revision="
                      << pCurrentMap->GetCoordinateRevisionEpoch()
                      << std::endl;
        }
        mbCurrentRelativeMapConstraint = false;
        mbRelativeMapConstraintAcceptedThisFrame = false;
    }

    if(hasConsumedGlobalPosePrior && consumedGlobalPosePrior.IsFinite())
    {
        if(pCurrentMap->RebindQueuedGlobalPosePrior(
               &consumedGlobalPosePrior))
        {
            // The application converts both the pose and its 3-D observations
            // through the current local-to-reference bridge before queuing
            // them. They are therefore in this Atlas world even before the
            // Atlas is physically transformed into the reference frame.
            mCurrentGlobalPosePrior = consumedGlobalPosePrior;
            mbCurrentGlobalPosePrior = true;
            mbExternalPosePriorSeen = true;
            mbGlobalPosePriorAcceptedThisFrame = true;
        }
        else
        {
            Verbose::PrintMess(
                "TRACK: discarded global pose prior bound to an old map/revision",
                Verbose::VERBOSITY_DEBUG);
        }
    }
    // Declared after the lock so it publishes first during stack unwinding,
    // including every early return below.
    ScopeExit publishFrameSnapshot([this, pCurrentMap]() {
        if(mpAtlas && mpAtlas->GetCurrentMap() == pCurrentMap &&
           mLastFrame.mnId == mCurrentFrame.mnId)
        {
            // All exits that copied this input into mLastFrame are covered,
            // including initialization. The map lock is still held here.
            const bool freshRelativeRecoveryPrior =
                mbRelativeMapConstraintRecoveryAppliedThisFrame &&
                mnLastRelativeInertialRecoveryFrameId ==
                    static_cast<long long>(mCurrentFrame.mnId) &&
                mLastFrame.mpcpi == mCurrentFrame.mpcpi &&
                CanReuseRelativeMapInertialState(
                    mCurrentFrame, mCurrentRelativeMapConstraint,
                    mbRelativeMapConstraintOptimizedThisFrame,
                    mbRelativeMapConstraintAppliedThisFrame,
                    pCurrentMap->GetId(),
                    pCurrentMap->GetCoordinateRevisionEpoch(),
                    mnVisualRecoveryEpoch);
            // A finite relative VI recovery was optimized under this map
            // lock after the update, so its new current prior is bound to
            // this revision even when the old history prior was invalidated.
            const bool canBindPrior = mLastFrame.mpcpi &&
                (!mbMapUpdated || freshRelativeRecoveryPrior);
            mnLastFrameImuPriorFrameId = canBindPrior
                ? static_cast<long long>(mLastFrame.mnId) : -1;
            mnLastFrameImuPriorMapId = canBindPrior
                ? static_cast<uint64_t>(pCurrentMap->GetId())
                : std::numeric_limits<uint64_t>::max();
            mnLastFrameImuPriorMapRevision = canBindPrior
                ? pCurrentMap->GetCoordinateRevisionEpoch()
                : std::numeric_limits<uint64_t>::max();
        }
        if(mpSystem)
            mpSystem->PublishTrackingFrameSnapshotLocked(pCurrentMap);
    });

    mbMapUpdated = false;

    int nCurMapChangeIndex = pCurrentMap->GetMapChangeIndex();
    int nMapChangeIndex = pCurrentMap->GetLastMapChange();
    if(nCurMapChangeIndex>nMapChangeIndex)
    {
        pCurrentMap->SetLastMapChange(nCurMapChangeIndex);
        mbMapUpdated = true;
    }


    if(mState==NOT_INITIALIZED)
    {
        const bool initializedFromGlobalPrior =
            TryInitializeFromGlobalPosePrior();

        // A valid first prior is held for one more frame so that the
        // initializer is based on two consecutive scene matches. Do not let
        // the ordinary two-view initializer consume this waiting interval.
        if(!initializedFromGlobalPrior &&
           mbGlobalPriorInitializationWaitingThisFrame)
        {
            mbReadyToInitializate = false;
            mLastFrame = Frame(mCurrentFrame);
            return;
        }

        if(initializedFromGlobalPrior)
        {
            // The helper has installed a complete map-supported pose and
            // keyframe. Continue through the common post-tracking snapshot
            // path below.
        }
        else if(mSensor==System::STEREO || mSensor==System::RGBD || mSensor==System::IMU_STEREO || mSensor==System::IMU_RGBD)
        {
            StereoInitialization();
        }
        else
        {
            MonocularInitialization();
        }

        //mpFrameDrawer->Update(this);

        if(mState!=OK) // If rightly initialized, mState=OK
        {
            mLastFrame = Frame(mCurrentFrame);
            return;
        }

        if(mpAtlas->GetAllMaps().size() == 1)
        {
            mnFirstFrameId = mCurrentFrame.mnId;
        }
    }
    else
    {
        // System is initialized. Track Frame.
        bool bOK = false;
        bool bVisualRecoveredThisFrame = false;
        bool bGlobalPosePriorRecoveredThisFrame = false;
        bool bRelocalizedThisFrame = false;
        bool bRgbdRecoveredThisFrame = false;
        bool bImuRecoveryBridgeThisFrame = false;
        bool bRgbdVisualResumedThisFrame = false;
        bool bRelativeMapConstraintRecoveredThisFrame = false;
        // When a short visual outage enters RECENTLY_LOST, keep using the
        // active local map with the IMU prediction as its initial pose.  The
        // old branch only used the prediction as a relocalization seed and
        // therefore let long fallback intervals become pure dead reckoning.
        // This flag prevents the common post-prediction block from running
        // TrackLocalMap a second time on the same frame.
        bool bLocalMapTrackedThisFrame = false;
        // A failed RECENTLY_LOST local-map optimization is rolled back above.
        // Do not publish that rejected prediction as a persistent-map pose.
        bool bLocalMapTrackingRejectedThisFrame = false;

#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_StartPosePred = std::chrono::steady_clock::now();
#endif

        // Initial camera pose estimation using motion model or relocalization (if tracking is lost)
        if(!mbOnlyTracking)
        {

            // State OK
            // Local Mapping is activated. This is the normal behaviour, unless
            // you explicitly activate the "only tracking" mode.
            if(mState==OK)
            {

                // Local Mapping might have changed some MapPoints tracked in last frame
                CheckReplacedInLastFrame();

                if((!mbVelocity && !pCurrentMap->isImuInitialized()) || mCurrentFrame.mnId<mnLastRelocFrameId+2)
                {
                    Verbose::PrintMess("TRACK: Track with respect to the reference KF ", Verbose::VERBOSITY_DEBUG);
                    bOK = TrackReferenceKeyFrame();
                }
                else
                {
                    Verbose::PrintMess("TRACK: Track with motion model", Verbose::VERBOSITY_DEBUG);
                    bOK = TrackWithMotionModel();
                    if(!bOK)
                        bOK = TrackReferenceKeyFrame();
                }

                if(!bOK && (mSensor == System::RGBD ||
                            mSensor == System::IMU_RGBD))
                {
                    bRgbdRecoveredThisFrame = TryRgbdGeometricRecovery();
                    bOK = bRgbdRecoveredThisFrame;
                }

                // If ordinary motion/reference-keyframe tracking failed,
                // use the externally supplied camera pose only as a seed for
                // local-map matching.  The recovery function requires real
                // reprojection inliers; it never forces bOK to true.
                if(!bOK && mbCurrentGlobalPosePrior)
                {
                    bGlobalPosePriorRecoveredThisFrame =
                        TryGlobalPosePriorRecovery();
                    bOK = bGlobalPosePriorRecoveredThisFrame;
                }

                if (!bOK)
                {
                    if ( mCurrentFrame.mnId<=(mnLastRelocFrameId+mnFramesToResetIMU) &&
                         (mSensor==System::IMU_MONOCULAR || mSensor==System::IMU_STEREO || mSensor == System::IMU_RGBD))
                    {
                        mState = LOST;
                    }
                    else if(pCurrentMap->KeyFramesInMap()>10)
                    {
                        // cout << "KF in map: " << pCurrentMap->KeyFramesInMap() << endl;
                        mState = RECENTLY_LOST;
                        mTimeStampLost = mCurrentFrame.mTimeStamp;
                    }
                    else
                    {
                        mState = LOST;
                    }
                }
            }
            else
            {

                if (mState == RECENTLY_LOST)
                {
                    Verbose::PrintMess("Lost for a short time", Verbose::VERBOSITY_NORMAL);

                    bOK = false;
                    if(IsInertialSensor(mSensor))
                    {
                        bool bImuPrediction = false;
                        if(pCurrentMap->isImuInitialized())
                            bImuPrediction = PredictStateIMU();

                        // An IMU prediction is a valid initial estimate for
                        // local-map tracking, even though it is not by itself
                        // enough evidence to leave RECENTLY_LOST.  Running
                        // the normal VI pose optimizer here lets local
                        // MapPoints correct velocity/bias drift throughout a
                        // global-match outage instead of accumulating an
        // unconstrained stitched trajectory.
        if(bImuPrediction)
        {
            // TrackLocalMap() may change the predicted pose, IMU state,
            // associations and marginalized constraint before its inlier
            // test rejects the frame.  Run this RECENTLY_LOST attempt as a
            // transaction so a failed optimization cannot be published as a
            // persistent-map fallback pose.
            const bool savedPoseValid = mCurrentFrame.isSet();
            const Sophus::SE3f savedPose = savedPoseValid
                ? mCurrentFrame.GetPose() : Sophus::SE3f();
            const bool savedImuState =
                IsInertialSensor(mSensor) && savedPoseValid;
            const Sophus::SE3f savedImuPose = savedImuState
                ? mCurrentFrame.GetImuPose() : Sophus::SE3f();
            const bool savedVelocityValid = mCurrentFrame.HasVelocity();
            const Eigen::Vector3f savedVelocity = savedVelocityValid
                ? mCurrentFrame.GetVelocity() : Eigen::Vector3f::Zero();
            const IMU::Bias savedImuBias = mCurrentFrame.mImuBias;
            const IMU::Bias savedPredBias = mCurrentFrame.mPredBias;
            // Frame's copy constructor intentionally keeps the marginalized
            // IMU constraint pointer shallow.  During this retry the
            // inertial optimizer is allowed to replace/delete the previous
            // frame's constraint, so saving only the raw current pointer can
            // restore a dangling address on failure.  Snapshot every alias
            // independently; rollback installs private copies and therefore
            // cannot recreate the alias that the optimizer just invalidated.
            struct SavedConstraint {
                Frame* frame = nullptr;
                ConstraintPoseImu* original = nullptr;
                ConstraintPoseImu* backup = nullptr;
            };
            std::vector<SavedConstraint> savedConstraints;
            std::vector<Frame*> transactionFrames;
            std::set<Frame*> transactionFrameSet;
            std::vector<Frame*> pendingFrames =
                {&mCurrentFrame, &mLastFrame, &mInitialFrame,
                 mCurrentFrame.mpPrevFrame};
            while(!pendingFrames.empty())
            {
                Frame* frame = pendingFrames.back();
                pendingFrames.pop_back();
                if(!frame || !transactionFrameSet.insert(frame).second)
                    continue;
                transactionFrames.push_back(frame);
                if(frame->mpPrevFrame)
                    pendingFrames.push_back(frame->mpPrevFrame);
            }
            for(Frame* frame : transactionFrames)
            {
                SavedConstraint saved;
                saved.frame = frame;
                saved.original = frame->mpcpi;
                if(saved.original)
                    saved.backup = new ConstraintPoseImu(*saved.original);
                savedConstraints.push_back(saved);
            }
            const vector<MapPoint*> savedMapPoints =
                mCurrentFrame.mvpMapPoints;
            const vector<bool> savedOutliers = mCurrentFrame.mvbOutlier;
            KeyFrame* const savedFrameReference = mCurrentFrame.mpReferenceKF;
            const bool savedGlobalMapPoseValid =
                mCurrentFrame.global_map_pose_valid;
            const unsigned long savedGlobalMapId = mCurrentFrame.global_map_id;
            const uint64_t savedGlobalMapRevision =
                mCurrentFrame.global_map_revision;
            const bool savedPersistentMapPoseValid =
                mCurrentFrame.persistent_map_pose_valid;
            const unsigned long savedPersistentMapId =
                mCurrentFrame.persistent_map_id;
            const uint64_t savedPersistentMapRevision =
                mCurrentFrame.persistent_map_revision;
            const GlobalMapOptimizationStats savedMapStats =
                mCurrentFrame.global_map_optimization;
            const int savedMatchesInliers = mnMatchesInliers;
            const int savedLocalMapperMatches =
                mpLocalMapper->mnMatchesInliers;
            KeyFrame* const savedTrackingReference = mpReferenceKF;
            const vector<KeyFrame*> savedLocalKeyFrames = mvpLocalKeyFrames;
            const vector<MapPoint*> savedLocalMapPoints = mvpLocalMapPoints;
            const vector<MapPoint*> savedAtlasReferenceMapPoints =
                mpAtlas->GetReferenceMapPoints();
            const auto savedPersistentGlobalMapPoints =
                mPersistentGlobalMapPoints;
            const bool savedPriorOptimized =
                mbGlobalPosePriorOptimizedThisFrame;
            const bool savedPriorApplied = mbGlobalPosePriorAppliedThisFrame;
            const bool savedRelativeConstraintOptimized =
                mbRelativeMapConstraintOptimizedThisFrame;
            const bool savedRelativeConstraintApplied =
                mbRelativeMapConstraintAppliedThisFrame;
            const bool savedPriorDeltaTested =
                mbGlobalPosePriorDeltaTestedThisFrame;
            const bool savedPriorDeltaWithinLimit =
                mbGlobalPosePriorDeltaWithinLimitThisFrame;
            const double savedPriorTranslationDelta =
                mGlobalPosePriorTranslationDeltaMThisFrame;
            const double savedPriorRotationDelta =
                mGlobalPosePriorRotationDeltaRadThisFrame;

            bOK = TrackLocalMap();
            const bool retainedRelativeJointVI =
                CanReuseRelativeMapInertialState(
                    mCurrentFrame, mCurrentRelativeMapConstraint,
                    mbRelativeMapConstraintOptimizedThisFrame,
                    mbRelativeMapConstraintAppliedThisFrame,
                    static_cast<uint64_t>(pCurrentMap->GetId()),
                    pCurrentMap->GetCoordinateRevisionEpoch(),
                    mnVisualRecoveryEpoch);
            // A pure IMU/VIO optimization is still the SLAM fallback state
            // requested by the independent-coordinate pipeline. Keep its
            // real marginal prior across a visual outage so the next frame
            // can use LastFrame VI. It remains RECENTLY_LOST and therefore
            // cannot qualify map evidence or persistent updates.
            const bool retainedPureInertialVI =
                !mbCurrentGlobalPosePrior &&
                !mbCurrentRelativeMapConstraint &&
                bImuPrediction && !mbMapUpdated &&
                mCurrentFrame.mpPrevFrame == &mLastFrame &&
                mCurrentFrame.mnId == mLastFrame.mnId + 1 &&
                mCurrentFrame.mpLastKeyFrame &&
                mCurrentFrame.mpLastKeyFrame->GetMap() == pCurrentMap &&
                mCurrentFrame.mpImuPreintegrated &&
                mCurrentFrame.mpImuPreintegratedFrame &&
                std::isfinite(mCurrentFrame.mpImuPreintegrated->dT) &&
                mCurrentFrame.mpImuPreintegrated->dT > 0.0f &&
                std::isfinite(mCurrentFrame.mpImuPreintegratedFrame->dT) &&
                mCurrentFrame.mpImuPreintegratedFrame->dT > 0.0f &&
                mCurrentFrame.isSet() &&
                mCurrentFrame.GetPose().matrix().allFinite() &&
                mCurrentFrame.HasVelocity() &&
                mCurrentFrame.GetVelocity().allFinite() &&
                FiniteInertialBias(mCurrentFrame.mImuBias) &&
                FiniteInertialBias(mCurrentFrame.mPredBias) &&
                FiniteMarginalPrior(mCurrentFrame.mpcpi);
            bool retainedProvisionalVI = false;
            if(!bOK && mState == RECENTLY_LOST &&
               (retainedRelativeJointVI || retainedPureInertialVI))
            {
                // TrackLocalMap has already consumed the previous prior and
                // generated this current joint VI state. Keep that state as
                // a provisional RECENTLY_LOST pose even though its ordinary
                // local-map inlier gate rejected the frame. It is never
                // promoted to map evidence or an OK tracking state here.
                retainedProvisionalVI = true;
                bLocalMapTrackingRejectedThisFrame = true;
                bLocalMapTrackedThisFrame = true;
                if(retainedRelativeJointVI)
                {
                    mbRelativeMapConstraintRecoveryAttemptedThisFrame = true;
                    mbRelativeMapConstraintRecoveryAppliedThisFrame = true;
                    mnLastRelativeInertialRecoveryFrameId = mCurrentFrame.mnId;
                }
                mnMatchesInliers = 0;
                fill(mCurrentFrame.mvpMapPoints.begin(),
                     mCurrentFrame.mvpMapPoints.end(),
                     static_cast<MapPoint*>(nullptr));
                fill(mCurrentFrame.mvbOutlier.begin(),
                     mCurrentFrame.mvbOutlier.end(), false);
                mpLocalMapper->mnMatchesInliers = 0;
                mpReferenceKF = savedTrackingReference;
                mvpLocalKeyFrames = savedLocalKeyFrames;
                mvpLocalMapPoints = savedLocalMapPoints;
                mpAtlas->SetReferenceMapPoints(savedAtlasReferenceMapPoints);
                mCurrentFrame.global_map_pose_valid =
                    savedGlobalMapPoseValid;
                mCurrentFrame.global_map_id = savedGlobalMapId;
                mCurrentFrame.global_map_revision = savedGlobalMapRevision;
                mCurrentFrame.persistent_map_pose_valid =
                    savedPersistentMapPoseValid;
                mCurrentFrame.persistent_map_id = savedPersistentMapId;
                mCurrentFrame.persistent_map_revision =
                    savedPersistentMapRevision;
                mbGlobalPosePriorOptimizedThisFrame = savedPriorOptimized;
                mbGlobalPosePriorAppliedThisFrame = savedPriorApplied;
                mbGlobalPosePriorDeltaTestedThisFrame = savedPriorDeltaTested;
                mbGlobalPosePriorDeltaWithinLimitThisFrame =
                    savedPriorDeltaWithinLimit;
                mGlobalPosePriorTranslationDeltaMThisFrame =
                    savedPriorTranslationDelta;
                mGlobalPosePriorRotationDeltaRadThisFrame =
                    savedPriorRotationDelta;

                // Remove temporary persistent points created during the
                // rejected local-map attempt. Keep only the finite VI state
                // and its diagnostics; all aliases to the consumed previous
                // prior must be detached before backup copies are released.
                for(auto it = mPersistentGlobalMapPoints.begin();
                    it != mPersistentGlobalMapPoints.end();) {
                    const auto saved = savedPersistentGlobalMapPoints.find(
                        it->first);
                    if(saved != savedPersistentGlobalMapPoints.end() &&
                       saved->second == it->second) {
                        ++it;
                        continue;
                    }
                    MapPoint* point = it->second;
                    if(point && !point->isBad())
                        point->SetBadFlag();
                    it = mPersistentGlobalMapPoints.erase(it);
                }
                mPersistentGlobalMapPoints = savedPersistentGlobalMapPoints;

                std::set<ConstraintPoseImu*> deletedOriginals;
                for(const SavedConstraint& saved : savedConstraints)
                {
                    if(saved.original && saved.frame &&
                       saved.frame->mpcpi == nullptr)
                        deletedOriginals.insert(saved.original);
                }
                for(Frame* frame : transactionFrames)
                {
                    if(!frame || frame == &mCurrentFrame || !frame->mpcpi)
                        continue;
                    if(deletedOriginals.find(frame->mpcpi) !=
                       deletedOriginals.end())
                        frame->mpcpi = nullptr;
                }
                // LastFrame VI normally starts with a null current prior.
                // If a stale independent current allocation was present,
                // the optimizer overwrote it without owning that old
                // allocation. Detach and release it here; never release a
                // prior already consumed through the previous-frame edge.
                std::set<ConstraintPoseImu*> staleCurrentPriors;
                for(const SavedConstraint& saved : savedConstraints)
                    if(saved.frame == &mCurrentFrame && saved.original &&
                       deletedOriginals.find(saved.original) ==
                           deletedOriginals.end())
                        staleCurrentPriors.insert(saved.original);
                for(ConstraintPoseImu* stale : staleCurrentPriors)
                {
                    for(Frame* frame : transactionFrames)
                        if(frame && frame->mpcpi == stale)
                            frame->mpcpi = nullptr;
                    delete stale;
                }
                for(const SavedConstraint& saved : savedConstraints)
                    delete saved.backup;
                if(TrackingEnvFlag("ROOM_MAPPING_DEBUG_RELATIVE_RECOVERY", false) &&
                   retainedRelativeJointVI)
                {
                    std::cerr << "[Tracking] relative recovery applied frame="
                              << mCurrentFrame.mnId << " optimizer="
                              << (mCurrentFrame.global_map_optimization.path == 3
                                      ? "reuse_last_frame_vi"
                                      : "reuse_keyframe_vi")
                              << " translation_residual_m="
                              << mRelativeMapConstraintTranslationResidualBeforeMThisFrame
                              << "->"
                              << mRelativeMapConstraintTranslationResidualAfterMThisFrame
                              << " rotation_residual_rad="
                              << mRelativeMapConstraintRotationResidualBeforeRadThisFrame
                              << "->"
                              << mRelativeMapConstraintRotationResidualAfterRadThisFrame
                              << " velocity_mps="
                              << (mCurrentFrame.HasVelocity()
                                      ? mCurrentFrame.GetVelocity().norm() : -1.0f)
                              << " marginal_prior="
                              << (mCurrentFrame.mpcpi ? 1 : 0)
                              << " reused_state=1 provisional=1" << std::endl;
                }
            }
            if(!bOK)
            {
                if(retainedProvisionalVI)
                {
                    // The retained branch completed the ownership cleanup
                    // above and intentionally leaves bOK=false so the state
                    // remains RECENTLY_LOST and map-update ineligible.
                    bLocalMapTrackingRejectedThisFrame = true;
                }
                else
                {
                bLocalMapTrackingRejectedThisFrame = true;
                // A rejected frame must not leave newly materialized
                // persistent points in the Atlas. They were created from a
                // prior that failed the complete SLAM tracking test and can
                // otherwise contaminate later projection searches.
                for(auto it = mPersistentGlobalMapPoints.begin();
                    it != mPersistentGlobalMapPoints.end();) {
                    const auto saved = savedPersistentGlobalMapPoints.find(
                        it->first);
                    if(saved != savedPersistentGlobalMapPoints.end() &&
                       saved->second == it->second) {
                        ++it;
                        continue;
                    }
                    MapPoint* point = it->second;
                    if(point && !point->isBad())
                        point->SetBadFlag();
                    it = mPersistentGlobalMapPoints.erase(it);
                }
                mPersistentGlobalMapPoints = savedPersistentGlobalMapPoints;
                // TrackLocalMap may have replaced the current constraint and
                // may have deleted the previous-frame allocation.  Delete
                // only allocations that were not part of the saved set; the
                // latter may already be freed, so touching them here would
                // be a double-free.  Clear every alias before restoring the
                // independent snapshots below.
                std::set<ConstraintPoseImu*> savedOriginals;
                for(const SavedConstraint& saved : savedConstraints)
                    if(saved.original) savedOriginals.insert(saved.original);
                std::set<ConstraintPoseImu*> deletedOriginals;
                for(const SavedConstraint& saved : savedConstraints)
                {
                    if(!saved.original || !saved.frame)
                        continue;
                    // Optimizer::PoseInertialOptimizationLastFrame clears
                    // pFp->mpcpi immediately after deleting it.  Seeing a
                    // saved frame cleared is therefore the only reliable
                    // indication available at this layer that the shared
                    // allocation is already gone.
                    if(saved.frame->mpcpi == nullptr)
                        deletedOriginals.insert(saved.original);
                }
                std::set<ConstraintPoseImu*> attemptedConstraints;
                for(Frame* frame : transactionFrames)
                {
                    if(!frame || !frame->mpcpi) continue;
                    if(savedOriginals.find(frame->mpcpi) ==
                       savedOriginals.end())
                        attemptedConstraints.insert(frame->mpcpi);
                    frame->mpcpi = nullptr;
                }
                for(ConstraintPoseImu* constraint : attemptedConstraints)
                    delete constraint;
                std::set<ConstraintPoseImu*> originalsToDelete;
                for(const SavedConstraint& saved : savedConstraints)
                    if(saved.original &&
                       deletedOriginals.find(saved.original) ==
                           deletedOriginals.end())
                        originalsToDelete.insert(saved.original);
                for(ConstraintPoseImu* original : originalsToDelete)
                    delete original;

                if(savedImuState)
                {
                    mCurrentFrame.SetImuPoseVelocity(
                        savedImuPose.rotationMatrix(),
                        savedImuPose.translation(),
                        savedVelocityValid ? savedVelocity
                                           : Eigen::Vector3f::Zero());
                    if(!savedVelocityValid)
                        mCurrentFrame.ClearVelocity();
                }
                else if(savedPoseValid)
                    mCurrentFrame.SetPose(savedPose);
                else
                    mCurrentFrame.ClearPose();
                if(!savedImuState && savedVelocityValid)
                    mCurrentFrame.SetVelocity(savedVelocity);
                else if(!savedImuState && !savedVelocityValid)
                    mCurrentFrame.ClearVelocity();
                mCurrentFrame.mImuBias = savedImuBias;
                mCurrentFrame.mPredBias = savedPredBias;
                for(const SavedConstraint& saved : savedConstraints)
                    if(saved.frame)
                        saved.frame->mpcpi = saved.backup;
                mCurrentFrame.mvpMapPoints = savedMapPoints;
                mCurrentFrame.mvbOutlier = savedOutliers;
                mCurrentFrame.mpReferenceKF = savedFrameReference;
                mCurrentFrame.global_map_pose_valid = savedGlobalMapPoseValid;
                mCurrentFrame.global_map_id = savedGlobalMapId;
                mCurrentFrame.global_map_revision = savedGlobalMapRevision;
                mCurrentFrame.persistent_map_pose_valid =
                    savedPersistentMapPoseValid;
                mCurrentFrame.persistent_map_id = savedPersistentMapId;
                mCurrentFrame.persistent_map_revision =
                    savedPersistentMapRevision;
                mCurrentFrame.global_map_optimization = savedMapStats;
                mnMatchesInliers = savedMatchesInliers;
                mpLocalMapper->mnMatchesInliers = savedLocalMapperMatches;
                mpReferenceKF = savedTrackingReference;
                mvpLocalKeyFrames = savedLocalKeyFrames;
                mvpLocalMapPoints = savedLocalMapPoints;
                mpAtlas->SetReferenceMapPoints(savedAtlasReferenceMapPoints);
                mbGlobalPosePriorOptimizedThisFrame = savedPriorOptimized;
                mbGlobalPosePriorAppliedThisFrame = savedPriorApplied;
                mbRelativeMapConstraintOptimizedThisFrame =
                    savedRelativeConstraintOptimized;
                mbRelativeMapConstraintAppliedThisFrame =
                    savedRelativeConstraintApplied;
                mbGlobalPosePriorDeltaTestedThisFrame = savedPriorDeltaTested;
                mbGlobalPosePriorDeltaWithinLimitThisFrame =
                    savedPriorDeltaWithinLimit;
                mGlobalPosePriorTranslationDeltaMThisFrame =
                    savedPriorTranslationDelta;
                mGlobalPosePriorRotationDeltaRadThisFrame =
                    savedPriorRotationDelta;
            }
            }
            else
            {
                // PoseInertialOptimizationLastFrame() deletes the previous
                // frame's marginalized prior and clears that frame only.
                // Older Frame copies can still contain the same raw pointer.
                // Remove those aliases before releasing our rollback copies;
                // otherwise the next inertial step may dereference the freed
                // allocation through mInitialFrame or an older mpPrevFrame.
                std::set<ConstraintPoseImu*> deletedOriginals;
                for(const SavedConstraint& saved : savedConstraints)
                {
                    if(saved.original && saved.frame &&
                       saved.frame->mpcpi == nullptr)
                        deletedOriginals.insert(saved.original);
                }
                for(Frame* frame : transactionFrames)
                {
                    if(!frame || !frame->mpcpi) continue;
                    if(deletedOriginals.find(frame->mpcpi) !=
                       deletedOriginals.end())
                        frame->mpcpi = nullptr;
                }
                for(const SavedConstraint& saved : savedConstraints)
                    delete saved.backup;
            }
            bLocalMapTrackedThisFrame = true;
        }

        // A scene match can remain valid even when the local map has too few
        // projected points for TrackLocalMap() to pass its ordinary inlier
        // gate. In independent-coordinate mode the relative factor already
        // contains a complete local-frame pose measurement: it maps the
        // current camera to the previously matched camera using only the two
        // scene-match poses. Give that unary factor one recovery attempt
        // before declaring the tracker lost. This keeps Tracker in its own
        // coordinate system and avoids creating a new Atlas map merely
        // because the local visual map temporarily disappeared.
        if(!bOK && TryRelativeMapConstraintRecovery())
        {
            bOK = true;
            // The relative factor has already supplied this frame's pose.
            // Do not run TrackLocalMap a second time with the same unary edge
            // in the common post-prediction block below.
            bLocalMapTrackedThisFrame = true;
        }

                        // IMU propagation is a prior, not evidence that the
                        // camera is still on the map. Try visual recovery
                        // before allowing the track to age into a new map if
                        // local-map tracking did not recover it.
                        if(!bOK && mbCurrentGlobalPosePrior)
                        {
                            bGlobalPosePriorRecoveredThisFrame =
                                TryGlobalPosePriorRecovery();
                        }
                        if(!bOK && !bGlobalPosePriorRecoveredThisFrame)
                            bVisualRecoveredThisFrame = TryVisualRecovery();
                        if(!bOK && !bVisualRecoveredThisFrame)
                            bRgbdRecoveredThisFrame =
                                TryRgbdGeometricRecovery();
                        if(!bOK && !bVisualRecoveredThisFrame &&
                           !bRgbdRecoveredThisFrame && bImuPrediction)
                        {
                            bImuRecoveryBridgeThisFrame =
                                TryImuRgbdRecoveryBridge();
                        }
                        // An inertial prediction alone is never sufficient to
                        // leave RECENTLY_LOST. It remains only the prior for
                        // the visual/depth recovery tests above.
                        bOK = bOK || bGlobalPosePriorRecoveredThisFrame ||
                              bVisualRecoveredThisFrame ||
                              bRgbdRecoveredThisFrame ||
                              bImuRecoveryBridgeThisFrame;

                        const double recoveryDuration = TrackingEnvDouble(
                            "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_DURATION",
                            120.0, 2.0, 300.0);
                        const double bridgeDuration = TrackingEnvDouble(
                            "ROOM_MAPPING_RGBD_IMU_BRIDGE_MAX_DURATION",
                            20.0, 1.0, 120.0);
                        const bool rgbdRecoveryGrace =
                            mbRgbdRecoveryActive &&
                            mRgbdRecoveryStartTimestamp >= 0.0 &&
                            std::isfinite(mCurrentFrame.mTimeStamp) &&
                            mCurrentFrame.mTimeStamp -
                                mRgbdRecoveryStartTimestamp <=
                                std::max(recoveryDuration, bridgeDuration);

                        if (!mbKeepLocalTrackAfterLoss &&
                            mCurrentFrame.mTimeStamp-mTimeStampLost>time_recently_lost &&
                            !bGlobalPosePriorRecoveredThisFrame &&
                            !bVisualRecoveredThisFrame &&
                            !bRgbdRecoveredThisFrame &&
                            !bImuRecoveryBridgeThisFrame &&
                            !rgbdRecoveryGrace)
                        {
                            mState = LOST;
                            Verbose::PrintMess("Track Lost...", Verbose::VERBOSITY_NORMAL);
                            bOK=false;
                        }
                    }
                    else
                    {
                        // Relocalization
                        bRelocalizedThisFrame = Relocalization();
                        bOK = bRelocalizedThisFrame;
                        //std::cout << "mCurrentFrame.mTimeStamp:" << to_string(mCurrentFrame.mTimeStamp) << std::endl;
                        //std::cout << "mTimeStampLost:" << to_string(mTimeStampLost) << std::endl;
                        if(mCurrentFrame.mTimeStamp-mTimeStampLost>3.0f && !bOK)
                        {
                            mState = LOST;
                            Verbose::PrintMess("Track Lost...", Verbose::VERBOSITY_NORMAL);
                            bOK=false;
                        }
                    }
                }
                else if (mState == LOST)
                {
                    // A reliable external pose can recover a lost frame
                    // before the default LOST policy starts a new Atlas map.
                    // It is still gated by map-point reprojection support in
                    // TryGlobalPosePriorRecovery().
                    if(mbCurrentGlobalPosePrior)
                    {
                        bGlobalPosePriorRecoveredThisFrame =
                            TryGlobalPosePriorRecovery();
                        if(bGlobalPosePriorRecoveredThisFrame)
                        {
                            bOK = true;
                            mState = OK;
                        }
                    }

                    if(!bGlobalPosePriorRecoveredThisFrame)
                    {
                        // A queued relative scene-match factor is already
                        // expressed in the current local SLAM coordinates.
                        // Let it recover a LOST frame before the destructive
                        // new-map fallback; this path never installs a
                        // persistent-map/world transform.
                        bRelativeMapConstraintRecoveredThisFrame =
                            TryRelativeMapConstraintRecovery();
                        if(bRelativeMapConstraintRecoveredThisFrame)
                        {
                            bOK = true;
                            mState = OK;
                            // The relative factor has already supplied the
                            // local pose for this frame. Skip the common
                            // TrackLocalMap pass below so the same factor is
                            // not optimized a second time.
                            bLocalMapTrackedThisFrame = true;
                        }
                    }

                    if(!bGlobalPosePriorRecoveredThisFrame &&
                       !bRelativeMapConstraintRecoveredThisFrame &&
                       mbKeepLocalTrackAfterLoss)
                    {
                        // Preserve this Atlas/local coordinate chain and keep
                        // executing the RECENTLY_LOST recovery path on later
                        // frames. The pose is filled from the latest finite
                        // local state below only if IMU prediction failed.
                        mState = RECENTLY_LOST;
                        bOK = false;
                    }

                    if(!bGlobalPosePriorRecoveredThisFrame &&
                       !bRelativeMapConstraintRecoveredThisFrame &&
                       !mbKeepLocalTrackAfterLoss)
                    {
                        Verbose::PrintMess("A new map is started...", Verbose::VERBOSITY_NORMAL);

                        if (pCurrentMap->KeyFramesInMap()<10)
                        {
                            mpSystem->ResetActiveMap();
                            Verbose::PrintMess("Reseting current map...", Verbose::VERBOSITY_NORMAL);
                        }else
                            CreateMapInAtlas();

                        if(mpLastKeyFrame)
                            mpLastKeyFrame = static_cast<KeyFrame*>(NULL);

                        Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

                        return;
                    }
                }
            }

        }
        else
        {
            // Localization Mode: Local Mapping is deactivated (TODO Not available in inertial mode)
            if(mState==LOST)
            {
                if(mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
                    Verbose::PrintMess("IMU. State LOST", Verbose::VERBOSITY_NORMAL);
                if(mbCurrentGlobalPosePrior)
                {
                    bGlobalPosePriorRecoveredThisFrame =
                        TryGlobalPosePriorRecovery();
                    bOK = bGlobalPosePriorRecoveredThisFrame;
                    if(bOK)
                        mState = OK;
                }
                if(!bOK)
                {
                    bRelocalizedThisFrame = Relocalization();
                    bOK = bRelocalizedThisFrame;
                }
                if(bRelocalizedThisFrame)
                    mbVO = false;
            }
            else
            {
                if(!mbVO)
                {
                    // In last frame we tracked enough MapPoints in the map
                    if(mbVelocity)
                    {
                        bOK = TrackWithMotionModel();
                    }
                    else
                    {
                        bOK = TrackReferenceKeyFrame();
                    }
                }
                else
                {
                    // In last frame we tracked mainly "visual odometry" points.

                    // We compute two camera poses, one from motion model and one doing relocalization.
                    // If relocalization is sucessfull we choose that solution, otherwise we retain
                    // the "visual odometry" solution.

                    bool bOKMM = false;
                    bool bOKReloc = false;
                    vector<MapPoint*> vpMPsMM;
                    vector<bool> vbOutMM;
                    Sophus::SE3f TcwMM;
                    if(mbVelocity)
                    {
                        bOKMM = TrackWithMotionModel();
                        vpMPsMM = mCurrentFrame.mvpMapPoints;
                        vbOutMM = mCurrentFrame.mvbOutlier;
                        TcwMM = mCurrentFrame.GetPose();
                    }
                    bOKReloc = Relocalization();
                    bRelocalizedThisFrame = bOKReloc;

                    if(bOKMM && !bOKReloc)
                    {
                        mCurrentFrame.SetPose(TcwMM);
                        mCurrentFrame.mvpMapPoints = vpMPsMM;
                        mCurrentFrame.mvbOutlier = vbOutMM;

                        if(mbVO)
                        {
                            for(int i =0; i<mCurrentFrame.N; i++)
                            {
                                if(mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i])
                                {
                                    mCurrentFrame.mvpMapPoints[i]->IncreaseFound();
                                }
                            }
                        }
                    }
                    else if(bOKReloc)
                    {
                        mbVO = false;
                    }

                    bOK = bOKReloc || bOKMM;
                }
            }
        }

        if(!mCurrentFrame.mpReferenceKF)
            mCurrentFrame.mpReferenceKF = mpReferenceKF;

        TraceTrackingStage("initial_tracking", mCurrentFrame, &mLastFrame,
                           mState, bOK, -1, -1);

#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_EndPosePred = std::chrono::steady_clock::now();

        double timePosePred = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndPosePred - time_StartPosePred).count();
        vdPosePred_ms.push_back(timePosePred);
#endif


#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_StartLMTrack = std::chrono::steady_clock::now();
#endif
        // If we have an initial estimation of the camera pose and matching. Track the local map.
        // Relative map factors are valid only in the local coordinate
        // generation in which their anchor was captured. A recovery can
        // install a new local pose before this frame's recovery epoch is
        // committed below, so reject the queued factor at that boundary.
        const bool coordinateRecoveryThisFrame =
            bRelocalizedThisFrame || bVisualRecoveredThisFrame ||
            (bGlobalPosePriorRecoveredThisFrame &&
             !mbPersistentMapWorldInstalled);
        if(coordinateRecoveryThisFrame)
        {
            mbCurrentRelativeMapConstraint = false;
            mbRelativeMapConstraintAcceptedThisFrame = false;
        }

        if(!mbOnlyTracking)
        {
            if(bOK && !bLocalMapTrackedThisFrame &&
               !bGlobalPosePriorRecoveredThisFrame &&
               !mbRgbdRecoveryFrame && !bRgbdVisualResumedThisFrame)
            {
                TraceTrackingStage("before_local_map", mCurrentFrame,
                                   &mLastFrame, mState, bOK, -1, -1);
                bOK = TrackLocalMap();
                TraceTrackingStage("after_local_map", mCurrentFrame,
                                   &mLastFrame, mState, bOK,
                                   mnMatchesInliers, -1);

            }
            // Local-map tracking can fail after the motion/reference-keyframe
            // stage accepted a stale prediction. Retry the external pose
            // before entering RECENTLY_LOST.
            if(!bOK && mbCurrentGlobalPosePrior &&
               !bGlobalPosePriorRecoveredThisFrame)
            {
                bGlobalPosePriorRecoveredThisFrame =
                    TryGlobalPosePriorRecovery();
                bOK = bGlobalPosePriorRecoveredThisFrame;
            }
            if(!bOK)
                cout << "Fail to track local map!" << endl;
        }
        else
        {
            // mbVO true means that there are few matches to MapPoints in the map. We cannot retrieve
            // a local map and therefore we do not perform TrackLocalMap(). Once the system relocalizes
            // the camera we will use the local map again.
            if(bOK && !bLocalMapTrackedThisFrame &&
               !bGlobalPosePriorRecoveredThisFrame && !mbVO &&
               !mbRgbdRecoveryFrame &&
               !bRgbdVisualResumedThisFrame)
                bOK = TrackLocalMap();

            if(!bOK && mbCurrentGlobalPosePrior &&
               !bGlobalPosePriorRecoveredThisFrame)
            {
                bGlobalPosePriorRecoveredThisFrame =
                    TryGlobalPosePriorRecovery();
                bOK = bGlobalPosePriorRecoveredThisFrame;
            }
        }

        // A relative scene-match factor is usable even when the ordinary
        // motion/reference-keyframe stage did not produce enough local-map
        // inliers.  Try it before depth/IMU recovery so the same local SLAM
        // coordinate stream remains alive on both the normal and lost paths.
        if(!bOK && TryRelativeMapConstraintRecovery())
        {
            bOK = true;
            bLocalMapTrackedThisFrame = true;
        }

        // An IMU prediction may keep bOK=true even when the local visual map
        // has no usable correspondences.  Give dense depth odometry one
        // chance before declaring the frame lost.
        if(!bOK && !mbRgbdRecoveryFrame &&
           (mSensor == System::RGBD || mSensor == System::IMU_RGBD))
        {
            bRgbdRecoveredThisFrame = TryRgbdGeometricRecovery();
            bOK = bRgbdRecoveredThisFrame;
        }

        // A consecutive depth bridge is useful for preserving the active map,
        // but it does not by itself provide a map-supported pose. Once the
        // bridge is stable, try to recover visual map evidence from the
        // depth-seeded pose before keeping the frame in RECENTLY_LOST.
        if(bOK && bRgbdRecoveredThisFrame && mbRgbdRecoveryFrame)
        {
            bRgbdVisualResumedThisFrame =
                TryRgbdRecoveryVisualResume();
            if(bRgbdVisualResumedThisFrame)
            {
                mbRgbdRecoveryFrame = false;
                mbRgbdRecoveryActive = false;
                mRgbdRecoveryStartTimestamp = -1.0;
                mnRgbdRecoveryConsecutiveFrames = 0;
                mnLastRgbdRecoveryKeyFrameId = -1;
                ResetRgbdRecoveryMotionState();
                mState = OK;
                if(mCurrentFrame.isSet())
                {
                    mRgbdTrustedPose = mCurrentFrame.GetPose();
                    mbRgbdTrustedPoseValid = true;
                }
            }
        }

        if(bOK)
        {
            if(mbRgbdRecoveryFrame)
            {
                // Keep the tracker in the recovery state so every following
                // frame is checked against the active map before normal
                // mapping resumes.
                mState = RECENTLY_LOST;
                if(mRgbdRecoveryStartTimestamp < 0.0)
                    mRgbdRecoveryStartTimestamp = mCurrentFrame.mTimeStamp;

                if(bRgbdRecoveredThisFrame)
                {
                    ++mnRgbdRecoveryConsecutiveFrames;
                    CreateRgbdRecoveryKeyFrame();
                }
            }
            else
            {
                // A relocalization proposal is only a completed recovery
                // after the rest of this frame's tracking checks have also
                // passed.  Publishing earlier can invalidate an otherwise
                // valid external coordinate bridge for a proposal that is
                // subsequently rejected by TrackLocalMap().
                // A global-prior recovery after the persistent world has
                // already been installed is an absolute measurement inside
                // the same Atlas coordinate frame.  It does not change the
                // SLAM coordinate system and must not advance the visual
                // recovery epoch (which is consumed by the application as a
                // coordinate-reset signal).  Ordinary visual relocalization
                // still advances the epoch, as does a prior recovery before
                // the persistent world exists.
                const bool priorRecoveryChangedCoordinateFrame =
                    bGlobalPosePriorRecoveredThisFrame &&
                    !mbPersistentMapWorldInstalled;
                if(priorRecoveryChangedCoordinateFrame ||
                   bVisualRecoveredThisFrame || bRelocalizedThisFrame)
                    ++mnVisualRecoveryEpoch;
                mState = OK;
                mbRgbdRecoveryActive = false;
                mRgbdRecoveryStartTimestamp = -1.0;
                mnRgbdRecoveryConsecutiveFrames = 0;
                mnLastRgbdRecoveryKeyFrameId = -1;
                ResetRgbdRecoveryMotionState();
                if(mCurrentFrame.isSet())
                {
                    mRgbdTrustedPose = mCurrentFrame.GetPose();
                    mbRgbdTrustedPoseValid = true;
                }
            }
        }
        else if (mState == OK)
        {
            mnRgbdRecoveryConsecutiveFrames = 0;
            if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
            {
                Verbose::PrintMess("Track lost for less than one second...", Verbose::VERBOSITY_NORMAL);
                const bool preserveMapForExternalPrior =
                    mbExternalPosePriorSeen ||
                    mbCurrentGlobalPosePrior ||
                    pCurrentMap->KeyFramesInMap() >= 2;
                if((!pCurrentMap->isImuInitialized() ||
                    !pCurrentMap->GetIniertialBA2()) &&
                   !preserveMapForExternalPrior)
                {
                    cout << "IMU is not or recently initialized. Reseting active map..." << endl;
                    mpSystem->ResetActiveMap();
                }

                mState=RECENTLY_LOST;
            }
            else
                mState=RECENTLY_LOST; // visual to lost

            /*if(mCurrentFrame.mnId>mnLastRelocFrameId+mMaxFrames)
            {*/
                mTimeStampLost = mCurrentFrame.mTimeStamp;
            //}
        }
        else if(!bImuRecoveryBridgeThisFrame)
        {
            // A failed RGB-D recovery frame breaks the consecutive-stability
            // requirement, but does not immediately discard the active map.
            mnRgbdRecoveryConsecutiveFrames = 0;
        }

        // Independent-coordinate mode must preserve one local pose row for
        // every input frame. The RECENTLY_LOST path above already attempts
        // IMU, local-map, scene-match and relative-factor recovery; only when
        // it produced no finite pose do we repeat the last finite local
        // pose. This hold is explicitly provisional and has no map evidence.
        if(mbKeepLocalTrackAfterLoss && mState == RECENTLY_LOST && !bOK)
            holdLastFiniteLocalPose();

        // Once the Atlas has been installed in the persistent world, a frame
        // without a direct scene match still belongs to that world as long as
        // normal tracking produced a valid pose.  Perform the map handoff
        // once; later frames only inherit the generation marker.
        // RECENTLY_LOST still has a valid motion-model/IMU prediction in
        // the current frame.  Keep that prediction in the installed map
        // world so a temporary visual failure does not create a second local
        // trajectory.  It remains ineligible for permanent map updates; the
        // update path below still requires bOK and stable visual support.
        if((bOK || (mState == RECENTLY_LOST &&
                    !mbCurrentPoseHeldThisFrame &&
                    !bLocalMapTrackingRejectedThisFrame)) &&
           mCurrentFrame.isSet() &&
           mCurrentFrame.GetPose().matrix().allFinite() &&
           mbPersistentMapWorldInstalled)
        {
            if(mCurrentFrame.global_map_pose_valid &&
               !mbPersistentMapPoseStateValid)
                AdoptGlobalMapPoseState();
            else
                UpdatePersistentMapPoseState(
                    mCurrentFrame.global_map_pose_valid);
        }

        // A short RECENTLY_LOST interval still has an IMU/motion prediction.
        // Keep the frame available to the trajectory publisher even when the
        // local-map retry was rejected. It remains provisional and is not
        // eligible for permanent map updates.
        if(mState == RECENTLY_LOST &&
           bLocalMapTrackingRejectedThisFrame &&
           mCurrentFrame.isSet() &&
           mCurrentFrame.GetPose().matrix().allFinite() &&
           mLastFrame.isSet())
        {
            mCurrentFrame.mpReferenceKF = mpReferenceKF;
        }

        if(pCurrentMap->isImuInitialized())
        {
            if(bOK)
            {
                if(mCurrentFrame.mnId==(mnLastRelocFrameId+mnFramesToResetIMU) &&
                   !mbRelativeMapConstraintRecoveryAppliedThisFrame &&
                   mnLastRelativeInertialRecoveryFrameId <
                       static_cast<long long>(mnLastRelocFrameId))
                {
                    cout << "RESETING FRAME!!!" << endl;
                    ResetFrameIMU();
                }
                else if(mCurrentFrame.mnId>(mnLastRelocFrameId+30))
                    mLastBias = mCurrentFrame.mImuBias;
            }
        }

#ifdef REGISTER_TIMES
        std::chrono::steady_clock::time_point time_EndLMTrack = std::chrono::steady_clock::now();

        double timeLMTrack = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndLMTrack - time_StartLMTrack).count();
        vdLMTrack_ms.push_back(timeLMTrack);
#endif

        // Update drawer
        mpFrameDrawer->Update(this);
        if(mCurrentFrame.isSet())
            mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());

        // A rejected RGB-D recovery estimate must not become the next
        // frame's pose/velocity prior.  Keep the depth pair advancing (so
        // the next ICP call still uses consecutive images), but hold the
        // camera pose at the last map-supported estimate.
        const bool rejectedRgbdPose =
            !bOK && mState == RECENTLY_LOST &&
            (mSensor == System::RGBD || mSensor == System::IMU_RGBD) &&
            mbRgbdTrustedPoseValid;
        if(rejectedRgbdPose)
        {
            mCurrentFrame.SetPose(mRgbdTrustedPose);
            fill(mCurrentFrame.mvpMapPoints.begin(),
                 mCurrentFrame.mvpMapPoints.end(),
                 static_cast<MapPoint*>(NULL));
            fill(mCurrentFrame.mvbOutlier.begin(),
                 mCurrentFrame.mvbOutlier.end(), false);
            mCurrentFrame.mpReferenceKF = mpReferenceKF;
        }

        // A motion-model increment is useful only when this frame was
        // accepted with real visual/map evidence.  In particular, an IMU
        // prediction can keep bOK=true while the camera is already in
        // RECENTLY_LOST; publishing the difference of that prediction (or
        // of a failed visual optimization) as mVelocity poisons the next
        // fallback interval.  A direct global-map prior is also an absolute
        // correction, not a physical frame-to-frame motion.
        const bool priorOptimizationRejected =
            mbCurrentGlobalPosePrior &&
            mbGlobalPosePriorOptimizedThisFrame &&
            !mbGlobalPosePriorAppliedThisFrame;
        const int minimumVisualMotionInliers =
            IsInertialSensor(mSensor) ? 15 : 10;
        // Every recovery path installs an absolute pose (even when its
        // optimizer did not add a separate prior edge).  Do not turn the
        // difference to the previous local pose into a motion-model factor.
        // The same applies to a prior that was merely accepted/consumed but
        // then could not be used as a stable map constraint.
        const bool absolutePoseThisFrame =
            ((!mbCurrentGlobalPosePrior || !mCurrentGlobalPosePrior.observations_only) &&
             (mbGlobalPosePriorAcceptedThisFrame || mbGlobalPosePriorAppliedThisFrame)) ||
            bGlobalPosePriorRecoveredThisFrame ||
            bVisualRecoveredThisFrame ||
            bRelocalizedThisFrame ||
            bRgbdVisualResumedThisFrame;
        const bool reliableMotionEvidence =
            bOK && !priorOptimizationRejected && !absolutePoseThisFrame &&
            mnMatchesInliers >= minimumVisualMotionInliers;

        if(bOK || mState==RECENTLY_LOST)
        {
            // Update motion model.  A frame accepted from the persistent
            // map carries an absolute pose correction.  Differencing that
            // pose against the previous local pose would inject the global
            // correction into mVelocity; if the next frame cannot use its
            // IMU prediction, the motion model would then replay the
            // correction as a physical jump.  Keep the preceding relative
            // motion instead.  Rigid world-frame changes do not alter it,
            // and the inertial state has already been synchronized with the
            // accepted map pose above.
            if(reliableMotionEvidence && !rejectedRgbdPose &&
               mLastFrame.isSet() && mCurrentFrame.isSet())
            {
                Sophus::SE3f LastTwc = mLastFrame.GetPose().inverse();
                mVelocity = mCurrentFrame.GetPose() * LastTwc;
                mbVelocity = true;
            }
            else {
                mbVelocity = false;
                // Do not leave a stale local-world transform around for the
                // guarded fallback in TrackWithMotionModel().
                mVelocity = Sophus::SE3f();
            }

            if(mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
                mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());

            // Clean VO matches
            for(int i=0; i<mCurrentFrame.N; i++)
            {
                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
                if(pMP)
                    if(pMP->Observations()<1)
                    {
                        mCurrentFrame.mvbOutlier[i] = false;
                        mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                    }
            }

            // Delete temporal MapPoints
            for(list<MapPoint*>::iterator lit = mlpTemporalPoints.begin(), lend =  mlpTemporalPoints.end(); lit!=lend; lit++)
            {
                MapPoint* pMP = *lit;
                delete pMP;
            }
            mlpTemporalPoints.clear();

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_StartNewKF = std::chrono::steady_clock::now();
#endif
            bool bNeedKF = !mbRgbdRecoveryFrame &&
                           !mbRgbdRecoveryActive && NeedNewKeyFrame();

            // Check if we need to insert a new keyframe
            // if(bNeedKF && bOK)
            if(bNeedKF && !mbCurrentPoseHeldThisFrame &&
               (bOK || (mInsertKFsLost && mState==RECENTLY_LOST &&
                                   (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD))))
                // Only a frame that passed the complete tracking pass may
                // carry its scene-matching prior into the backend.  The
                // RECENTLY_LOST insertion path is retained for inertial
                // continuity, but its prior is deliberately discarded.
                CreateNewKeyFrame(bOK);

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndNewKF = std::chrono::steady_clock::now();

            double timeNewKF = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndNewKF - time_StartNewKF).count();
            vdNewKF_ms.push_back(timeNewKF);
#endif

            // We allow points with high innovation (considererd outliers by the Huber Function)
            // pass to the new keyframe, so that bundle adjustment will finally decide
            // if they are outliers or not. We don't want next frame to estimate its position
            // with those points so we discard them in the frame. Only has effect if lastframe is tracked
            for(int i=0; i<mCurrentFrame.N;i++)
            {
                if(mCurrentFrame.mvpMapPoints[i] && mCurrentFrame.mvbOutlier[i])
                    mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
            }
        }

        // Before metric initialization there is no usable inertial recovery
        // chain to preserve indefinitely. Archive this failed visual map and
        // let the next frame initialize a fresh map, using the existing
        // ownership-safe map transition. No prior/GT pose initializes it.
        const double preImuRecoveryTimeout = TrackingEnvDouble(
            "ROOM_MAPPING_PREIMU_RECOVERY_RESTART_SECONDS", 3.0, 0.0, 60.0);
        // Motion/reference tracking can enter LOST directly for a small map,
        // bypassing the RECENTLY_LOST branch that normally sets this clock.
        // Measure this outage from its first failed frame, not time zero or
        // a previous map's outage. Later failed frames must retain the clock.
        if(mbKeepLocalTrackAfterLoss &&
           BeginLocalizationRecoveryLoss(mLastProcessedState, mState, bOK))
            mTimeStampLost = mCurrentFrame.mTimeStamp;
        if(RestartStalledPreImuMap(
               mbKeepLocalTrackAfterLoss, mSensor == System::IMU_MONOCULAR,
               pCurrentMap->isImuInitialized(),
               pCurrentMap->IsExternalWorldInstalled() || mbPersistentMapWorldInstalled,
               bOK, static_cast<int>(mState), mCurrentFrame.mTimeStamp,
               mTimeStampLost, preImuRecoveryTimeout))
        {
            std::cout << "[Tracking] pre-IMU recovery restart: map="
                      << pCurrentMap->GetId() << " frame=" << mCurrentFrame.mnId
                      << " timestamp=" << mCurrentFrame.mTimeStamp
                      << " lost_duration_s="
                      << mCurrentFrame.mTimeStamp - mTimeStampLost
                      << " action=archive_and_start_new_map" << std::endl;
            CreateMapInAtlas();
            return;
        }

        // Independent-coordinate mode must not replace its local Atlas just
        // because the stock tracker entered LOST. Retain the active map and
        // resume the recovery loop on the next frame.
        if(mState==LOST && mbKeepLocalTrackAfterLoss)
        {
            mState = RECENTLY_LOST;
            if(!std::isfinite(mTimeStampLost) || mTimeStampLost < 0.0)
                mTimeStampLost = mCurrentFrame.mTimeStamp;
            holdLastFiniteLocalPose();
        }

        // Reset if the camera get lost soon after initialization
        if(mState==LOST)
        {
            // An externally anchored Atlas is the persistent reference map.
            // Clearing it or creating a replacement local map on a short
            // tracking outage destroys the very coordinate frame that the
            // next visual prior is meant to recover. Keep the map alive and
            // wait for the next prior/IMU recovery attempt instead.
            if(pCurrentMap->IsExternalWorldInstalled())
            {
                mState = RECENTLY_LOST;
                mTimeStampLost = mCurrentFrame.mTimeStamp;
                return;
            }
            const size_t totalKeyframes = pCurrentMap->KeyFramesInMap();
            const size_t recoveryKeyframes = static_cast<size_t>(
                std::max(0, mnRgbdRecoveryKeyframes));
            const size_t sparseKeyframes = totalKeyframes > recoveryKeyframes
                ? totalKeyframes - recoveryKeyframes : 0;
            if(sparseKeyframes<=10)
            {
                mpSystem->ResetActiveMap();
                return;
            }
            if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
                if (!pCurrentMap->isImuInitialized())
                {
                    Verbose::PrintMess("Track lost before IMU initialisation, reseting...", Verbose::VERBOSITY_QUIET);
                    mpSystem->ResetActiveMap();
                    return;
                }

            CreateMapInAtlas();

            return;
        }

        if(!mCurrentFrame.mpReferenceKF)
            mCurrentFrame.mpReferenceKF = mpReferenceKF;

        OptimizeOnlineMapVioState();

        mLastFrame = Frame(mCurrentFrame);
    }




    if(mState==OK || mState==RECENTLY_LOST)
    {
        // Store frame pose information to retrieve the complete camera trajectory afterwards.
        if(mCurrentFrame.isSet())
        {
            KeyFrame* archivedReference = mCurrentFrame.mpReferenceKF;
            Sophus::SE3f Tcr_;
            const bool historyValid = BindTrajectoryFramePose(
                Tcr_, archivedReference, pCurrentMap, mCurrentFrame.GetPose());
            if(!historyValid) {
                archivedReference = nullptr;
                Tcr_.translation().setConstant(
                    std::numeric_limits<float>::quiet_NaN());
            }
            mlRelativeFramePoses.push_back(Tcr_);
            mlpReferences.push_back(archivedReference);
            mlFrameTimes.push_back(mCurrentFrame.mTimeStamp);
            mlbLost.push_back(mState==LOST || !historyValid);
        }
        else
        {
            // This can happen if tracking is lost
            Sophus::SE3f unavailable;
            unavailable.translation().setConstant(
                std::numeric_limits<float>::quiet_NaN());
            mlRelativeFramePoses.push_back(unavailable);
            mlpReferences.push_back(nullptr);
            mlFrameTimes.push_back(mCurrentFrame.mTimeStamp);
            mlbLost.push_back(true);
        }

    }

#ifdef REGISTER_LOOP
    if (Stop()) {

        // Safe area to stop
        while(isStopped())
        {
            usleep(3000);
        }
    }
#endif
}


void Tracking::StereoInitialization()
{
    if(mCurrentFrame.N>500)
    {
        if (mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
        {
            if (!mCurrentFrame.mpImuPreintegrated || !mLastFrame.mpImuPreintegrated ||
                !mCurrentFrame.mpImuPreintegratedFrame || !mLastFrame.mpImuPreintegratedFrame)
            {
                cout << "not IMU meas" << endl;
                return;
            }

            if (!mFastInit && (mCurrentFrame.mpImuPreintegratedFrame->avgA-mLastFrame.mpImuPreintegratedFrame->avgA).norm()<0.5)
            {
                cout << "not enough acceleration" << endl;
                return;
            }

            if(mpImuPreintegratedFromLastKF)
                delete mpImuPreintegratedFromLastKF;

            mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
            mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;
        }

        // Set Frame pose to the origin (In case of inertial SLAM to imu)
        if (mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
        {
            Eigen::Matrix3f Rwb0 = mCurrentFrame.mImuCalib.mTcb.rotationMatrix();
            Eigen::Vector3f twb0 = mCurrentFrame.mImuCalib.mTcb.translation();
            Eigen::Vector3f Vwb0;
            Vwb0.setZero();
            mCurrentFrame.SetImuPoseVelocity(Rwb0, twb0, Vwb0);
        }
        else
            mCurrentFrame.SetPose(Sophus::SE3f());

        // Create KeyFrame.  Initialization establishes a new local map
        // frame; a one-shot external prior must not be attached here because
        // this path does not yet run the normal prior-constrained tracking
        // update (and monocular initialization subsequently rescales poses
        // and points directly).
        KeyFrame* pKFini = new KeyFrame(mCurrentFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);

        // Insert KeyFrame in the map
        mpAtlas->AddKeyFrame(pKFini);

        // Create MapPoints and asscoiate to KeyFrame
        if(!mpCamera2){
            for(int i=0; i<mCurrentFrame.N;i++)
            {
                float z = mCurrentFrame.mvDepth[i];
                if(z>0)
                {
                    Eigen::Vector3f x3D;
                    mCurrentFrame.UnprojectStereo(i, x3D);
                    MapPoint* pNewMP = new MapPoint(x3D, pKFini, mpAtlas->GetCurrentMap());
                    pNewMP->AddObservation(pKFini,i);
                    pKFini->AddMapPoint(pNewMP,i);
                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpAtlas->AddMapPoint(pNewMP);

                    mCurrentFrame.mvpMapPoints[i]=pNewMP;
                }
            }
        } else{
            for(int i = 0; i < mCurrentFrame.Nleft; i++){
                int rightIndex = mCurrentFrame.mvLeftToRightMatch[i];
                if(rightIndex != -1){
                    Eigen::Vector3f x3D = mCurrentFrame.mvStereo3Dpoints[i];

                    MapPoint* pNewMP = new MapPoint(x3D, pKFini, mpAtlas->GetCurrentMap());

                    pNewMP->AddObservation(pKFini,i);
                    pNewMP->AddObservation(pKFini,rightIndex + mCurrentFrame.Nleft);

                    pKFini->AddMapPoint(pNewMP,i);
                    pKFini->AddMapPoint(pNewMP,rightIndex + mCurrentFrame.Nleft);

                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpAtlas->AddMapPoint(pNewMP);

                    mCurrentFrame.mvpMapPoints[i]=pNewMP;
                    mCurrentFrame.mvpMapPoints[rightIndex + mCurrentFrame.Nleft]=pNewMP;
                }
            }
        }

        Verbose::PrintMess("New Map created with " + to_string(mpAtlas->MapPointsInMap()) + " points", Verbose::VERBOSITY_QUIET);

        //cout << "Active map: " << mpAtlas->GetCurrentMap()->GetId() << endl;

        mpLocalMapper->InsertKeyFrame(pKFini);

        mLastFrame = Frame(mCurrentFrame);
        mnLastKeyFrameId = mCurrentFrame.mnId;
        mpLastKeyFrame = pKFini;
        //mnLastRelocFrameId = mCurrentFrame.mnId;

        mvpLocalKeyFrames.push_back(pKFini);
        mvpLocalMapPoints=mpAtlas->GetAllMapPoints();
        mpReferenceKF = pKFini;
        mCurrentFrame.mpReferenceKF = pKFini;

        mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);

        mpAtlas->GetCurrentMap()->mvpKeyFrameOrigins.push_back(pKFini);

        mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());

        mState=OK;
        if(mCurrentFrame.isSet())
        {
            mRgbdTrustedPose = mCurrentFrame.GetPose();
            mbRgbdTrustedPoseValid = true;
        }
    }
}


void Tracking::MonocularInitialization()
{

    if(!mbReadyToInitializate)
    {
        // Set Reference Frame
        if(mCurrentFrame.mvKeys.size()>100)
        {

            mInitialFrame = Frame(mCurrentFrame);
            mLastFrame = Frame(mCurrentFrame);
            mvbPrevMatched.resize(mCurrentFrame.mvKeysUn.size());
            for(size_t i=0; i<mCurrentFrame.mvKeysUn.size(); i++)
                mvbPrevMatched[i]=mCurrentFrame.mvKeysUn[i].pt;

            fill(mvIniMatches.begin(),mvIniMatches.end(),-1);

            if (mSensor == System::IMU_MONOCULAR)
            {
                if(mpImuPreintegratedFromLastKF)
                {
                    delete mpImuPreintegratedFromLastKF;
                }
                mpImuPreintegratedFromLastKF = new IMU::Preintegrated(IMU::Bias(),*mpImuCalib);
                mCurrentFrame.mpImuPreintegrated = mpImuPreintegratedFromLastKF;

            }

            mbReadyToInitializate = true;

            return;
        }
    }
    else
    {
        if (((int)mCurrentFrame.mvKeys.size()<=100)||((mSensor == System::IMU_MONOCULAR)&&(mLastFrame.mTimeStamp-mInitialFrame.mTimeStamp>1.0)))
        {
            mbReadyToInitializate = false;

            return;
        }

        // Find correspondences
        ORBmatcher matcher(0.9,true);
        int nmatches = matcher.SearchForInitialization(mInitialFrame,mCurrentFrame,mvbPrevMatched,mvIniMatches,100);

        // Check if there are enough correspondences
        if(nmatches<100)
        {
            mbReadyToInitializate = false;
            return;
        }

        Sophus::SE3f Tcw;
        vector<bool> vbTriangulated; // Triangulated Correspondences (mvIniMatches)

        if(mpCamera->ReconstructWithTwoViews(mInitialFrame.mvKeysUn,mCurrentFrame.mvKeysUn,mvIniMatches,Tcw,mvIniP3D,vbTriangulated))
        {
            for(size_t i=0, iend=mvIniMatches.size(); i<iend;i++)
            {
                if(mvIniMatches[i]>=0 && !vbTriangulated[i])
                {
                    mvIniMatches[i]=-1;
                    nmatches--;
                }
            }

            // Set Frame Poses
            mInitialFrame.SetPose(Sophus::SE3f());
            mCurrentFrame.SetPose(Tcw);

            CreateInitialMapMonocular();
        }
    }
}



void Tracking::CreateInitialMapMonocular()
{
    // Create KeyFrames
    KeyFrame* pKFini = new KeyFrame(mInitialFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);
    KeyFrame* pKFcur = new KeyFrame(mCurrentFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);

    if(mSensor == System::IMU_MONOCULAR)
        pKFini->mpImuPreintegrated = (IMU::Preintegrated*)(NULL);


    pKFini->ComputeBoW();
    pKFcur->ComputeBoW();

    // Insert KFs in the map
    mpAtlas->AddKeyFrame(pKFini);
    mpAtlas->AddKeyFrame(pKFcur);

    for(size_t i=0; i<mvIniMatches.size();i++)
    {
        if(mvIniMatches[i]<0)
            continue;

        //Create MapPoint.
        Eigen::Vector3f worldPos;
        worldPos << mvIniP3D[i].x, mvIniP3D[i].y, mvIniP3D[i].z;
        MapPoint* pMP = new MapPoint(worldPos,pKFcur,mpAtlas->GetCurrentMap());

        pKFini->AddMapPoint(pMP,i);
        pKFcur->AddMapPoint(pMP,mvIniMatches[i]);

        pMP->AddObservation(pKFini,i);
        pMP->AddObservation(pKFcur,mvIniMatches[i]);

        pMP->ComputeDistinctiveDescriptors();
        pMP->UpdateNormalAndDepth();

        //Fill Current Frame structure
        mCurrentFrame.mvpMapPoints[mvIniMatches[i]] = pMP;
        mCurrentFrame.mvbOutlier[mvIniMatches[i]] = false;

        //Add to Map
        mpAtlas->AddMapPoint(pMP);
    }


    // Update Connections
    pKFini->UpdateConnections();
    pKFcur->UpdateConnections();

    std::set<MapPoint*> sMPs;
    sMPs = pKFini->GetMapPoints();

    // Bundle Adjustment
    Verbose::PrintMess("New Map created with " + to_string(mpAtlas->MapPointsInMap()) + " points", Verbose::VERBOSITY_QUIET);
    // Track() already holds this map's update mutex while initialization is
    // being installed. Global BA must reuse that lock instead of recursively
    // acquiring it for its prior snapshot or result commit.
    Optimizer::GlobalBundleAdjustemnt(
        mpAtlas->GetCurrentMap(), 20, nullptr, 0, true, true);

    float medianDepth = pKFini->ComputeSceneMedianDepth(2);
    float invMedianDepth;
    if(mSensor == System::IMU_MONOCULAR)
        invMedianDepth = 4.0f/medianDepth; // 4.0f
    else
        invMedianDepth = 1.0f/medianDepth;

    if(medianDepth<0 || pKFcur->TrackedMapPoints(1)<50) // TODO Check, originally 100 tracks
    {
        Verbose::PrintMess("Wrong initialization, reseting...", Verbose::VERBOSITY_QUIET);
        mpSystem->ResetActiveMap();
        return;
    }

    // Scale initial baseline
    Sophus::SE3f Tc2w = pKFcur->GetPose();
    Tc2w.translation() *= invMedianDepth;
    pKFcur->SetPose(Tc2w);

    // Scale points
    vector<MapPoint*> vpAllMapPoints = pKFini->GetMapPointMatches();
    for(size_t iMP=0; iMP<vpAllMapPoints.size(); iMP++)
    {
        if(vpAllMapPoints[iMP])
        {
            MapPoint* pMP = vpAllMapPoints[iMP];
            pMP->SetWorldPos(pMP->GetWorldPos()*invMedianDepth);
            pMP->UpdateNormalAndDepth();
        }
    }

    if (mSensor == System::IMU_MONOCULAR)
    {
        pKFcur->mPrevKF = pKFini;
        pKFini->mNextKF = pKFcur;
        pKFcur->mpImuPreintegrated = mpImuPreintegratedFromLastKF;

        mpImuPreintegratedFromLastKF = new IMU::Preintegrated(pKFcur->mpImuPreintegrated->GetUpdatedBias(),pKFcur->mImuCalib);
    }


    mpLocalMapper->InsertKeyFrame(pKFini);
    mpLocalMapper->InsertKeyFrame(pKFcur);
    mpLocalMapper->mFirstTs=pKFcur->mTimeStamp;

    mCurrentFrame.SetPose(pKFcur->GetPose());
    mnLastKeyFrameId=mCurrentFrame.mnId;
    mpLastKeyFrame = pKFcur;
    //mnLastRelocFrameId = mInitialFrame.mnId;

    mvpLocalKeyFrames.push_back(pKFcur);
    mvpLocalKeyFrames.push_back(pKFini);
    mvpLocalMapPoints=mpAtlas->GetAllMapPoints();
    mpReferenceKF = pKFcur;
    mCurrentFrame.mpReferenceKF = pKFcur;

    // Compute here initial velocity
    vector<KeyFrame*> vKFs = mpAtlas->GetAllKeyFrames();

    Sophus::SE3f deltaT = vKFs.back()->GetPose() * vKFs.front()->GetPoseInverse();
    mbVelocity = false;
    Eigen::Vector3f phi = deltaT.so3().log();

    double aux = (mCurrentFrame.mTimeStamp-mLastFrame.mTimeStamp)/(mCurrentFrame.mTimeStamp-mInitialFrame.mTimeStamp);
    phi *= aux;

    mLastFrame = Frame(mCurrentFrame);

    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);

    mpMapDrawer->SetCurrentCameraPose(pKFcur->GetPose());

    mpAtlas->GetCurrentMap()->mvpKeyFrameOrigins.push_back(pKFini);

    mState=OK;

    initID = pKFcur->mnId;
}


void DetachLiveFramesForNewMap(
    const std::vector<Frame*>& roots,
    const std::vector<KeyFrame*>& retained_keyframes,
    IMU::Preintegrated*& keyframe_accumulator)
{
    std::set<Frame*> frames;
    std::set<KeyFrame*> owners(retained_keyframes.begin(), retained_keyframes.end());
    std::set<ConstraintPoseImu*> constraints;
    std::vector<Frame*> pending = roots;
    while(!pending.empty())
    {
        Frame* frame = pending.back();
        pending.pop_back();
        if(!frame || !frames.insert(frame).second)
            continue;
        if(frame->mpPrevFrame)
            pending.push_back(frame->mpPrevFrame);
        if(frame->mpcpi)
            constraints.insert(frame->mpcpi);
        if(frame->mpReferenceKF)
            owners.insert(frame->mpReferenceKF);
    }
    bool retainedAccumulator = false;
    for(KeyFrame* keyframe : owners)
        if(keyframe && keyframe->mpImuPreintegrated == keyframe_accumulator)
            retainedAccumulator = true;

    // A stale initial Frame can already contain an obsolete integration
    // pointer. Never dereference these aliases while detaching them.
    for(Frame* frame : frames)
    {
        frame->mpcpi = nullptr;
        frame->mpImuPreintegrated = nullptr;
        frame->mpImuPreintegratedFrame = nullptr;
        frame->mpPrevFrame = nullptr;
        frame->mpLastKeyFrame = nullptr;
        frame->mpReferenceKF = nullptr;
        frame->ClearVelocity();
        frame->ClearPose();
        frame->mImuBias = IMU::Bias();
        frame->mPredBias = IMU::Bias();
    }
    for(ConstraintPoseImu* constraint : constraints)
        delete constraint;
    if(!retainedAccumulator)
        delete keyframe_accumulator;
    keyframe_accumulator = nullptr;
}

void Tracking::CreateMapInAtlas()
{
    mnLastRelativeInertialRecoveryFrameId = -1;
    mnLastFrameImuPriorFrameId = -1;
    mnLastFrameImuPriorMapId = std::numeric_limits<uint64_t>::max();
    mnLastFrameImuPriorMapRevision = std::numeric_limits<uint64_t>::max();
    mnGlobalPriorInitializationStreak = 0;
    mnLastGlobalPriorInitializationFrameId = -1;
    mbGlobalPriorInitializationWaitingThisFrame = false;
    mPersistentGlobalMapPoints.clear();
    mpPersistentGlobalMap = nullptr;
    InvalidatePersistentMapPoseState(true);
    mCurrentDepthImage.release();
    mLastDepthImage.release();
    ResetRgbdRecoveryMotionState();
    mbRgbdTrustedPoseValid = false;
    mbRgbdRecoveryActive = false;
    mbRgbdRecoveryFrame = false;
    mRgbdRecoveryStartTimestamp = -1.0;
    mbRgbdHistoryInvalidated = true;
    mnRgbdRecoveryConsecutiveFrames = 0;
    mnRgbdRecoveryKeyframes = 0;
    mnLastRgbdRecoveryKeyFrameId = -1;

    mnLastInitFrameId = mCurrentFrame.mnId;
    mpAtlas->CreateNewMap();
    if (mSensor==System::IMU_STEREO || mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_RGBD)
        mpAtlas->SetInertialSensor();
    mbSetInit=false;

    mnInitialFrameId = mCurrentFrame.mnId+1;
    mState = NO_IMAGES_YET;

    // Restart the variable with information about the last KF
    mbVelocity = false;
    //mnLastRelocFrameId = mnLastInitFrameId; // The last relocation KF_id is the current id, because it is the new starting point for new map
    Verbose::PrintMess("First frame id in map: " + to_string(mnLastInitFrameId+1), Verbose::VERBOSITY_NORMAL);
    mbVO = false; // Init value for know if there are enough MapPoints in the last KF
    if(mSensor == System::MONOCULAR || mSensor == System::IMU_MONOCULAR)
    {
        mbReadyToInitializate = false;
    }

    // Frame and KeyFrame copies share raw integration/constraint pointers.
    // Detach every live frame alias, including the old monocular initial
    // frame, before deleting a tracker-only accumulator. The archived maps
    // retain all keyframe-owned integration intervals and inertial states.
    std::vector<KeyFrame*> retainedKeyframes;
    for(Map* map : mpAtlas->GetAllMaps())
    {
        if(!map) continue;
        const auto keyframes = map->GetAllKeyFrames();
        retainedKeyframes.insert(retainedKeyframes.end(), keyframes.begin(), keyframes.end());
    }
    retainedKeyframes.insert(retainedKeyframes.end(), mvpLocalKeyFrames.begin(), mvpLocalKeyFrames.end());
    retainedKeyframes.insert(retainedKeyframes.end(), mlpReferences.begin(), mlpReferences.end());
    retainedKeyframes.push_back(mpLastKeyFrame);
    retainedKeyframes.push_back(mpReferenceKF);
    std::unique_ptr<IMU::Preintegrated> freshAccumulator;
    if(IsInertialSensor(mSensor))
        freshAccumulator.reset(new IMU::Preintegrated(IMU::Bias(), *mpImuCalib));
    IMU::Preintegrated* oldAccumulator = IsInertialSensor(mSensor)
        ? mpImuPreintegratedFromLastKF : nullptr;
    DetachLiveFramesForNewMap({&mCurrentFrame, &mLastFrame, &mInitialFrame},
                              retainedKeyframes, oldAccumulator);
    if(IsInertialSensor(mSensor))
        mpImuPreintegratedFromLastKF = freshAccumulator.release();
    mLastBias = IMU::Bias();
    mbRgbdImuPredictionValid = false;
    mRgbdImuPredictedPose = Eigen::Matrix4f::Identity();

    if(mpLastKeyFrame)
        mpLastKeyFrame = static_cast<KeyFrame*>(NULL);

    if(mpReferenceKF)
        mpReferenceKF = static_cast<KeyFrame*>(NULL);

    mLastFrame = Frame();
    mCurrentFrame = Frame();
    mInitialFrame = Frame();
    mCurrentFrame.mpLastKeyFrame = mLastFrame.mpLastKeyFrame =
        mInitialFrame.mpLastKeyFrame = nullptr;
    mvpLocalKeyFrames.clear();
    mvpLocalMapPoints.clear();
    mvIniMatches.clear();

    mbCreatedMap = true;
}

void Tracking::CheckReplacedInLastFrame()
{
    for(int i =0; i<mLastFrame.N; i++)
    {
        MapPoint* pMP = mLastFrame.mvpMapPoints[i];

        if(pMP)
        {
            MapPoint* pRep = pMP->GetReplaced();
            if(pRep)
            {
                mLastFrame.mvpMapPoints[i] = pRep;
            }
        }
    }
}


bool Tracking::TrackReferenceKeyFrame()
{
    // Compute Bag of Words vector
    mCurrentFrame.ComputeBoW();

    // We perform first an ORB matching with the reference keyframe
    // If enough matches are found we setup a PnP solver
    ORBmatcher matcher(0.7,true);
    vector<MapPoint*> vpMapPointMatches;

    int nmatches = matcher.SearchByBoW(mpReferenceKF,mCurrentFrame,vpMapPointMatches);

    if(nmatches<15)
    {
        cout << "TRACK_REF_KF: Less than 15 matches!!\n";
        return false;
    }

    mCurrentFrame.mvpMapPoints = vpMapPointMatches;
    mCurrentFrame.SetPose(mLastFrame.GetPose());
    TraceTrackingStage("reference_seed", mCurrentFrame, &mLastFrame,
                       mState, false, nmatches, -1);

    //mCurrentFrame.PrintPointDistribution();


    // cout << " TrackReferenceKeyFrame mLastFrame.mTcw:  " << mLastFrame.mTcw << endl;
    Optimizer::PoseOptimization(&mCurrentFrame);
    TraceTrackingStage("reference_visual_optimized", mCurrentFrame,
                       &mLastFrame, mState, false, nmatches, -1);

    // Discard outliers
    int nmatchesMap = 0;
    for(int i =0; i<mCurrentFrame.N; i++)
    {
        //if(i >= mCurrentFrame.Nleft) break;
        if(mCurrentFrame.mvpMapPoints[i])
        {
            if(mCurrentFrame.mvbOutlier[i])
            {
                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];

                mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                mCurrentFrame.mvbOutlier[i]=false;
                if(i < mCurrentFrame.Nleft){
                    pMP->mbTrackInView = false;
                }
                else{
                    pMP->mbTrackInViewR = false;
                }
                pMP->mbTrackInView = false;
                pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                nmatches--;
            }
            else if(mCurrentFrame.mvpMapPoints[i]->Observations()>0)
                nmatchesMap++;
        }
    }

    if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
        return true;
    else
        return nmatchesMap>=10;
}

void Tracking::UpdateLastFrame()
{
    // Update pose according to reference keyframe
    if(mlRelativeFramePoses.empty() || mlpReferences.empty()) return;
    KeyFrame* pRef = mlpReferences.back();
    Sophus::SE3f referenceFromWorld;
    KeyFrame* survivingReference = nullptr;
    if(!ResolveTrajectoryReferencePose(pRef, mpAtlas->GetCurrentMap(),
                                      &referenceFromWorld, &survivingReference) ||
       !mlRelativeFramePoses.back().matrix().allFinite()) return;
    const Sophus::SE3f cameraFromWorld =
        mlRelativeFramePoses.back() * referenceFromWorld;
    // A frame that was accepted against the persistent map already carries a
    // pose in the active map world. Reconstructing it from the old local
    // relative-pose history here silently moves the next IMU prediction back
    // to the pre-alignment SLAM world and causes a jump when tracking falls
    // back from map matching. Keep the verified map pose for that frame.
    if(!mLastFrame.global_map_pose_valid &&
       !mLastFrame.persistent_map_pose_valid)
        mLastFrame.SetPose(cameraFromWorld);
    mLastFrame.mpReferenceKF = survivingReference;

    if(mnLastKeyFrameId==mLastFrame.mnId || mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR || !mbOnlyTracking)
        return;

    // Create "visual odometry" MapPoints
    // We sort points according to their measured depth by the stereo/RGB-D sensor
    vector<pair<float,int> > vDepthIdx;
    const int Nfeat = mLastFrame.Nleft == -1? mLastFrame.N : mLastFrame.Nleft;
    vDepthIdx.reserve(Nfeat);
    for(int i=0; i<Nfeat;i++)
    {
        float z = mLastFrame.mvDepth[i];
        if(z>0)
        {
            vDepthIdx.push_back(make_pair(z,i));
        }
    }

    if(vDepthIdx.empty())
        return;

    sort(vDepthIdx.begin(),vDepthIdx.end());

    // We insert all close points (depth<mThDepth)
    // If less than 100 close points, we insert the 100 closest ones.
    int nPoints = 0;
    for(size_t j=0; j<vDepthIdx.size();j++)
    {
        int i = vDepthIdx[j].second;

        bool bCreateNew = false;

        MapPoint* pMP = mLastFrame.mvpMapPoints[i];

        if(!pMP)
            bCreateNew = true;
        else if(pMP->Observations()<1)
            bCreateNew = true;

        if(bCreateNew)
        {
            Eigen::Vector3f x3D;

            if(mLastFrame.Nleft == -1){
                mLastFrame.UnprojectStereo(i, x3D);
            }
            else{
                x3D = mLastFrame.UnprojectStereoFishEye(i);
            }

            MapPoint* pNewMP = new MapPoint(x3D,mpAtlas->GetCurrentMap(),&mLastFrame,i);
            mLastFrame.mvpMapPoints[i]=pNewMP;

            mlpTemporalPoints.push_back(pNewMP);
            nPoints++;
        }
        else
        {
            nPoints++;
        }

        if(vDepthIdx[j].first>mThDepth && nPoints>100)
            break;

    }
}

bool Tracking::TrackWithMotionModel()
{
    ORBmatcher matcher(0.9,true);

    // Update last frame pose according to its reference keyframe
    // Create "visual odometry" points if in Localization Mode
    UpdateLastFrame();

    const bool inertialSensor = IsInertialSensor(mSensor);
    bool imuPredictionOK = false;
    if (mpAtlas->isImuInitialized() && (mCurrentFrame.mnId>mnLastRelocFrameId+mnFramesToResetIMU))
    {
        // Predict state with IMU if it is initialized and it doesnt need reset
        imuPredictionOK = PredictStateIMU();
        if(!imuPredictionOK && mLastFrame.isSet())
        {
            // A stale motion model can contain a correction from a previous
            // map handoff.  Replaying it after IMU prediction failed creates
            // a synthetic jump, so only use it when it is explicitly marked
            // valid and is a finite rigid transform.  A stationary seed is
            // safer than an unbounded old local-world displacement; visual
            // matching below can still refine it or reject the frame.
            if(mbVelocity && TrackingIsRigidTransform(mVelocity.matrix()))
                mCurrentFrame.SetPose(mVelocity * mLastFrame.GetPose());
            else
                mCurrentFrame.SetPose(mLastFrame.GetPose());
        }
    }
    else
    {
        // The non-IMU path has no independent prediction to fall back to.
        // Never apply an invalid or explicitly disabled motion model.
        if(mLastFrame.isSet())
        {
            if(mbVelocity && TrackingIsRigidTransform(mVelocity.matrix()))
                mCurrentFrame.SetPose(mVelocity * mLastFrame.GetPose());
            else
                mCurrentFrame.SetPose(mLastFrame.GetPose());
        }
    }

    TraceTrackingStage("motion_prediction", mCurrentFrame, &mLastFrame,
                       mState, imuPredictionOK, -1, -1);

    if(!mCurrentFrame.isSet())
        return false;



    fill(mCurrentFrame.mvpMapPoints.begin(),mCurrentFrame.mvpMapPoints.end(),static_cast<MapPoint*>(NULL));

    // Project points seen in previous frame
    int th;

    if(mSensor==System::STEREO)
        th=7;
    else
        th=15;

    int nmatches = matcher.SearchByProjection(mCurrentFrame,mLastFrame,th,mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR);

    // If few matches, uses a wider window search
    if(nmatches<20)
    {
        Verbose::PrintMess("Not enough matches, wider window search!!", Verbose::VERBOSITY_NORMAL);
        fill(mCurrentFrame.mvpMapPoints.begin(),mCurrentFrame.mvpMapPoints.end(),static_cast<MapPoint*>(NULL));

        nmatches = matcher.SearchByProjection(mCurrentFrame,mLastFrame,2*th,mSensor==System::MONOCULAR || mSensor==System::IMU_MONOCULAR);
        Verbose::PrintMess("Matches with wider search: " + to_string(nmatches), Verbose::VERBOSITY_NORMAL);

    }

    if(nmatches<20)
    {
        Verbose::PrintMess("Not enough matches!!", Verbose::VERBOSITY_NORMAL);
        TraceTrackingStage("motion_low_matches", mCurrentFrame, &mLastFrame,
                           mState, imuPredictionOK, nmatches, -1);
        if (inertialSensor)
            return imuPredictionOK;
        else
            return false;
    }

    // Optimize frame pose with all matches
    Optimizer::PoseOptimization(&mCurrentFrame);
    TraceTrackingStage("motion_visual_optimized", mCurrentFrame,
                       &mLastFrame, mState, imuPredictionOK, nmatches, -1);

    // Discard outliers
    int nmatchesMap = 0;
    for(int i =0; i<mCurrentFrame.N; i++)
    {
        if(mCurrentFrame.mvpMapPoints[i])
        {
            if(mCurrentFrame.mvbOutlier[i])
            {
                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];

                mCurrentFrame.mvpMapPoints[i]=static_cast<MapPoint*>(NULL);
                mCurrentFrame.mvbOutlier[i]=false;
                if(i < mCurrentFrame.Nleft){
                    pMP->mbTrackInView = false;
                }
                else{
                    pMP->mbTrackInViewR = false;
                }
                pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                nmatches--;
            }
            else if(mCurrentFrame.mvpMapPoints[i]->Observations()>0)
                nmatchesMap++;
        }
    }

    TraceTrackingStage("motion_result", mCurrentFrame, &mLastFrame,
                       mState,
                       inertialSensor ? (imuPredictionOK || nmatchesMap >= 10)
                                      : (nmatchesMap >= 10),
                       nmatches, nmatchesMap);

    if(mbOnlyTracking)
    {
        mbVO = nmatchesMap<10;
        return nmatches>20;
    }

    if (inertialSensor)
        return imuPredictionOK || nmatchesMap >= 10;
    else
        return nmatchesMap>=10;
}

bool Tracking::TrackLocalMap()
{
    PrepareNativeMapReprojections(mpAtlas ? mpAtlas->GetCurrentMap() : nullptr, true);

    // Keep the current motion-model associations long enough to select a
    // nearby local-map pool. The pose used for the next projection search may
    // then be replaced by a consistent absolute map measurement.
    mTrackedFr++;
    UpdateLocalMap();

    int inliers = 0;
    const GlobalPosePrior* currentGlobalPosePrior =
        mbCurrentGlobalPosePrior ? &mCurrentGlobalPosePrior : nullptr;
    const RelativeMapConstraint optimizationRelativeConstraint =
        mbCurrentRelativeMapConstraint
            ? RelativeConstraintForOptimization(mCurrentRelativeMapConstraint)
            : RelativeMapConstraint();
    const RelativeMapConstraint* currentRelativeMapConstraint =
        mbCurrentRelativeMapConstraint
            ? &optimizationRelativeConstraint : nullptr;
    bool relativeMapConstraintEdgeAdded = false;
    bool seededFromGlobalPosePrior = false;
    // The prior is now a joint-optimization measurement. Keep the IMU/local
    // SLAM prediction as the initial state whenever it is already usable;
    // the prior reprojection edges will pull the same pose toward the map.
    const bool preservePredictedPoseForJointFusion =
        TrackingEnvFlag("ROOM_MAPPING_JOINT_PRIOR_INITIALIZATION", true);
    if(currentGlobalPosePrior || currentRelativeMapConstraint)
    {
        if(currentGlobalPosePrior && mCurrentFrame.isSet())
        {
            const double defaultMaximumTranslationCorrection = TrackingEnvDouble(
                "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MAX_TRANSLATION_CORRECTION",
                5.0, 0.01, 1000.0);
            const double defaultMaximumRotationCorrection = TrackingEnvDouble(
                "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MAX_ROTATION_CORRECTION",
                0.8, 0.01, 3.2);
            const double maximumTranslationCorrection =
                std::isfinite(currentGlobalPosePrior->maximum_tracking_translation_delta_m) &&
                        currentGlobalPosePrior->maximum_tracking_translation_delta_m > 0.0
                    ? currentGlobalPosePrior->maximum_tracking_translation_delta_m
                    : defaultMaximumTranslationCorrection;
            const double maximumRotationCorrection =
                std::isfinite(currentGlobalPosePrior->maximum_tracking_rotation_delta_rad) &&
                        currentGlobalPosePrior->maximum_tracking_rotation_delta_rad > 0.0
                    ? currentGlobalPosePrior->maximum_tracking_rotation_delta_rad
                    : defaultMaximumRotationCorrection;
            mbGlobalPosePriorDeltaTestedThisFrame = true;
            mbGlobalPosePriorDeltaWithinLimitThisFrame =
                GlobalPosePriorWithinPoseDelta(
                    *currentGlobalPosePrior, mCurrentFrame.GetPose(),
                    maximumTranslationCorrection,
                    maximumRotationCorrection,
                    &mGlobalPosePriorTranslationDeltaMThisFrame,
                    &mGlobalPosePriorRotationDeltaRadThisFrame);
            if(!mbGlobalPosePriorDeltaWithinLimitThisFrame)
            {
                // A large discontinuity is handled by the explicit recovery
                // path, which seeds from the absolute pose and requires local
                // map-point support before accepting it.
                currentGlobalPosePrior = nullptr;
            }
        }

        if(currentGlobalPosePrior && !currentGlobalPosePrior->observations_only)
        {
            // Search local SLAM points from the same pose that initializes
            // the joint optimizer. Previously these matches were selected
            // around the motion-model pose, then the optimizer moved the
            // frame to this prior while retaining the old associations.
            if(!preservePredictedPoseForJointFusion ||
               !mCurrentFrame.isSet())
                mCurrentFrame.SetPose(currentGlobalPosePrior->Tcw);
            seededFromGlobalPosePrior = true;
        }
    }

    if(seededFromGlobalPosePrior)
    {
        // Rebuild associations at the corrected pose. The prior observations
        // are restored immediately below; ordinary SLAM tracks are projected
        // again from the updated pose by SearchLocalPoints().
        fill(mCurrentFrame.mvpMapPoints.begin(),
             mCurrentFrame.mvpMapPoints.end(),
             static_cast<MapPoint*>(NULL));
        fill(mCurrentFrame.mvbOutlier.begin(),
             mCurrentFrame.mvbOutlier.end(), false);
    }
    // Materialize fixed-map observations only after the prior passed the
    // pose-delta gate and actually seeded this frame.  A rejected prior must
    // remain a standalone optimizer measurement and must not create Atlas
    // landmarks around the unrelated motion-model pose.
    if(seededFromGlobalPosePrior)
        InjectPersistentGlobalMapPoints();
    SearchLocalPoints();

    // TOO check outliers before PO
    int aux1 = 0, aux2=0;
    for(int i=0; i<mCurrentFrame.N; i++)
        if( mCurrentFrame.mvpMapPoints[i])
        {
            aux1++;
            if(mCurrentFrame.mvbOutlier[i])
                aux2++;
        }

    TraceTrackingStage("local_map_matches", mCurrentFrame, &mLastFrame,
                       mState, false, aux1, aux2);

    bool globalPosePriorEdgeAdded = false;
    Sophus::SE3f relativeConstraintPoseBeforeOptimization;
    const bool relativeConstraintPoseBeforeOptimizationValid =
        currentRelativeMapConstraint && mCurrentFrame.isSet() &&
        mCurrentFrame.GetPose().matrix().allFinite();
    if(relativeConstraintPoseBeforeOptimizationValid)
        relativeConstraintPoseBeforeOptimization = mCurrentFrame.GetPose();
    if(relativeConstraintPoseBeforeOptimizationValid) {
        RelativeMapConstraintResidual(
            *currentRelativeMapConstraint,
            relativeConstraintPoseBeforeOptimization,
            &mRelativeMapConstraintTranslationResidualBeforeMThisFrame,
            &mRelativeMapConstraintRotationResidualBeforeRadThisFrame);
    }
    Frame* const previousInertialFrame = mCurrentFrame.mpPrevFrame;
    ConstraintPoseImu* const previousInertialPrior = previousInertialFrame
        ? previousInertialFrame->mpcpi : nullptr;
    const std::vector<Frame*> inertialFrameAliases = previousInertialPrior
        ? LiveFrameAliases({&mCurrentFrame, &mLastFrame, &mInitialFrame,
                            previousInertialFrame})
        : std::vector<Frame*>();
    if(currentGlobalPosePrior || currentRelativeMapConstraint)
    {
        const std::string factorAblationMode =
            TrackingFactorAblationMode();
        const bool mapOnlyAblation = factorAblationMode == "map_only";
        const bool mapImuAblation = factorAblationMode == "map_imu";
        const bool mapHistoryAblation =
            factorAblationMode == "map_history";

        // A map match already measures the current pose. Keep the normal
        // matched-frame optimization visual-only until the inertial state is
        // consistent with that map pose; use the two inertial arms only for
        // controlled comparisons. Unmatched frames retain normal VI tracking.
        const bool useInertialMapPrior =
            // A trusted persistent-map observation must enter the same VI
            // optimizer as the ordinary frame-to-map and IMU factors.  The
            // previous default disabled this path, leaving map matching and
            // SLAM as two separate pose streams.  Keep the environment flag
            // as an explicit opt-out/ablation switch, but make cooperation
            // the normal behavior for initialized IMU maps.
            TrackingEnvFlag("ROOM_MAPPING_MAP_PRIOR_INERTIAL", true) ||
            mapImuAblation || mapHistoryAblation;
        if(mapOnlyAblation || !useInertialMapPrior ||
           !mpAtlas->isImuInitialized())
        {
            inliers = Optimizer::PoseOptimization(&mCurrentFrame,
                                                  currentGlobalPosePrior,
                                                  &globalPosePriorEdgeAdded,
                                                  currentRelativeMapConstraint,
                                                  &relativeMapConstraintEdgeAdded);
        }
        else if(mCurrentFrame.mnId<=mnLastRelocFrameId+mnFramesToResetIMU)
        {
            inliers = Optimizer::PoseOptimization(&mCurrentFrame,
                                                  currentGlobalPosePrior,
                                                  &globalPosePriorEdgeAdded,
                                                  currentRelativeMapConstraint,
                                                  &relativeMapConstraintEdgeAdded);
        }
        else
        {
            const bool hasLastKeyFrameAnchor =
                (mCurrentFrame.mpLastKeyFrame != nullptr &&
                 mCurrentFrame.mpImuPreintegrated != nullptr);
            const bool hasPreviousFrameAnchor =
                (mCurrentFrame.mpPrevFrame != nullptr &&
                 mCurrentFrame.mpImuPreintegratedFrame != nullptr &&
                 mCurrentFrame.mpPrevFrame->mpcpi != nullptr);

            // Last-frame marginalization is valid only while the active map
            // stayed unchanged.  Respect the same boundary as the normal
            // tracker; after a map update both ablation arms use the safer
            // keyframe anchor path.
            if((mapImuAblation || mapHistoryAblation) &&
               !mbMapUpdated && hasPreviousFrameAnchor)
            {
                inliers = Optimizer::PoseInertialOptimizationLastFrame(
                    &mCurrentFrame, false, currentGlobalPosePrior,
                    &globalPosePriorEdgeAdded,
                    currentRelativeMapConstraint,
                    &relativeMapConstraintEdgeAdded);
            }
            else if(hasLastKeyFrameAnchor &&
                    (mbMapUpdated || !hasPreviousFrameAnchor))
            {
                inliers = Optimizer::PoseInertialOptimizationLastKeyFrame(
                    &mCurrentFrame, false, currentGlobalPosePrior,
                    &globalPosePriorEdgeAdded,
                    currentRelativeMapConstraint,
                    &relativeMapConstraintEdgeAdded);
            }
            else if(!mbMapUpdated && hasPreviousFrameAnchor)
            {
                inliers = Optimizer::PoseInertialOptimizationLastFrame(
                    &mCurrentFrame, false, currentGlobalPosePrior,
                    &globalPosePriorEdgeAdded,
                    currentRelativeMapConstraint,
                    &relativeMapConstraintEdgeAdded);
            }
            else
            {
                // A reset or recovered track can temporarily lack an IMU
                // anchor.  The visual optimizer still applies the prior, and
                // the next anchored frame will re-enter the inertial graph.
                inliers = Optimizer::PoseOptimization(&mCurrentFrame,
                                                      currentGlobalPosePrior,
                                                      &globalPosePriorEdgeAdded,
                                                      currentRelativeMapConstraint,
                                                      &relativeMapConstraintEdgeAdded);
            }
        }
    }
    else if (!mpAtlas->isImuInitialized())
        inliers = Optimizer::PoseOptimization(&mCurrentFrame);
    else
    {
        if(mCurrentFrame.mnId<=mnLastRelocFrameId+mnFramesToResetIMU)
        {
            Verbose::PrintMess("TLM: PoseOptimization ", Verbose::VERBOSITY_DEBUG);
            Optimizer::PoseOptimization(&mCurrentFrame);
        }
        else
        {
            const bool hasLastKeyFrameAnchor =
                (mCurrentFrame.mpLastKeyFrame != nullptr &&
                 mCurrentFrame.mpImuPreintegrated != nullptr);
            const bool hasPreviousFrameAnchor =
                (mCurrentFrame.mpPrevFrame != nullptr &&
                 mCurrentFrame.mpImuPreintegratedFrame != nullptr &&
                 mCurrentFrame.mpPrevFrame->mpcpi != nullptr);

            if(hasLastKeyFrameAnchor && (mbMapUpdated || !hasPreviousFrameAnchor))
            {
                Verbose::PrintMess("TLM: PoseInertialOptimizationLastKeyFrame ", Verbose::VERBOSITY_DEBUG);
                inliers = Optimizer::PoseInertialOptimizationLastKeyFrame(&mCurrentFrame);
            }
            else if(!mbMapUpdated && hasPreviousFrameAnchor)
            {
                Verbose::PrintMess("TLM: PoseInertialOptimizationLastFrame ", Verbose::VERBOSITY_DEBUG);
                inliers = Optimizer::PoseInertialOptimizationLastFrame(&mCurrentFrame);
            }
            else
            {
                // A reset or a recovered track can leave the frame without a
                // valid inertial anchor. Fall back to visual optimization.
                Verbose::PrintMess("TLM: missing inertial anchor; fallback PoseOptimization", Verbose::VERBOSITY_NORMAL);
                inliers = Optimizer::PoseOptimization(&mCurrentFrame);
            }
        }
    }

    if(previousInertialPrior && previousInertialFrame &&
       previousInertialFrame->mpcpi == nullptr)
    {
        // LastFrame VI consumes the previous allocation but clears only
        // that Frame. Other shallow copies must not retain freed aliases.
        // The freshly produced current prior is always preserved by frame
        // identity, regardless of allocator address reuse.
        for(Frame* frame : inertialFrameAliases)
            if(frame != &mCurrentFrame &&
               frame->mpcpi == previousInertialPrior)
                frame->mpcpi = nullptr;
    }

    mbRelativeMapConstraintOptimizedThisFrame =
        mbRelativeMapConstraintOptimizedThisFrame ||
        relativeMapConstraintEdgeAdded;
    mbRelativeMapConstraintAppliedThisFrame =
        relativeMapConstraintEdgeAdded && mCurrentFrame.isSet() &&
        mCurrentFrame.GetPose().matrix().allFinite();
    if(mbRelativeMapConstraintAppliedThisFrame &&
       currentRelativeMapConstraint) {
        RelativeMapConstraintResidual(
            *currentRelativeMapConstraint, mCurrentFrame.GetPose(),
            &mRelativeMapConstraintTranslationResidualAfterMThisFrame,
            &mRelativeMapConstraintRotationResidualAfterRadThisFrame);
    }

    TraceTrackingStage("local_map_optimized", mCurrentFrame, &mLastFrame,
                       mState, false, inliers,
                       mCurrentFrame.global_map_optimization.path);

    mbGlobalPosePriorOptimizedThisFrame =
        mbGlobalPosePriorOptimizedThisFrame || globalPosePriorEdgeAdded;

    aux1 = 0, aux2 = 0;
    for(int i=0; i<mCurrentFrame.N; i++)
        if( mCurrentFrame.mvpMapPoints[i])
        {
            aux1++;
            if(mCurrentFrame.mvbOutlier[i])
                aux2++;
        }

    mnMatchesInliers = 0;

    // Update MapPoints Statistics
    for(int i=0; i<mCurrentFrame.N; i++)
    {
        if(mCurrentFrame.mvpMapPoints[i])
        {
            if(!mCurrentFrame.mvbOutlier[i])
            {
                mCurrentFrame.mvpMapPoints[i]->IncreaseFound();
                if(!mbOnlyTracking)
                {
                    if(mCurrentFrame.mvpMapPoints[i]->Observations()>0 ||
                       mCurrentFrame.mvpMapPoints[i]->IsPersistentMapPoint())
                        mnMatchesInliers++;
                }
                else
                    mnMatchesInliers++;
            }
            else if(mSensor==System::STEREO)
                mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint*>(NULL);
        }
    }

    // Fixed-map observations are the trusted visual measurements used by the
    // optimizer, but they are not represented by mvpMapPoints. Count only
    // observations that still pass the final reprojection check, and only
    // when this frame actually added a map edge to the optimizer. Keep the
    // local count separate so recovery decisions remain based on independent
    // active-Atlas MapPoint geometry.
    const int localMapInliers = mnMatchesInliers;
    int globalMapInliers = 0;
    if(currentGlobalPosePrior && globalPosePriorEdgeAdded && inliers > 0)
        globalMapInliers = CountGlobalMapInliers(
            mCurrentFrame, currentGlobalPosePrior);
    if(globalMapInliers > 0)
        mnMatchesInliers = std::max(mnMatchesInliers, globalMapInliers);

    // Decide if the tracking was succesful
    // More restrictive if there was a relocalization recently
    mpLocalMapper->mnMatchesInliers=mnMatchesInliers;
    const auto finishTracking =
        [this, globalPosePriorEdgeAdded](bool accepted) {
            if(accepted)
                mPersistentGlobalMapPointsCreatedThisFrame.clear();
            else
                DiscardPersistentGlobalMapPointsCreatedThisFrame();
            if(globalPosePriorEdgeAdded)
            {
                if(accepted)
                {
                    mCurrentFrame.global_map_pose_valid =
                        !mCurrentGlobalPosePrior.observations_only;
                    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
                    if(map)
                    {
                        mCurrentFrame.global_map_id = map->GetId();
                        mCurrentFrame.global_map_revision =
                            map->GetCoordinateRevisionEpoch();
                    }
                    mbGlobalPosePriorAppliedThisFrame = true;
                    // This pose is an absolute map measurement.  Any
                    // relative transform accumulated before the handoff is
                    // expressed in the old local chain and must not be
                    // replayed if the next frame has no usable IMU
                    // prediction.  Keep the inertial state itself intact;
                    // only invalidate the separate visual motion model.
                    if(!mCurrentGlobalPosePrior.observations_only) {
                        mbVelocity = false;
                        mVelocity = Sophus::SE3f();
                    }
                }
                else
                    mCurrentFrame.global_map_pose_valid = false;
            }
            return accepted;
        };
    if(mCurrentFrame.mnId<mnLastRelocFrameId+mMaxFrames && localMapInliers<50)
        return finishTracking(false);

    if((localMapInliers>10)&&(mState==RECENTLY_LOST))
        return finishTracking(true);


    if (mSensor == System::IMU_MONOCULAR)
    {
        if((mnMatchesInliers<15 && mpAtlas->isImuInitialized())||(mnMatchesInliers<50 && !mpAtlas->isImuInitialized()))
        {
            return finishTracking(false);
        }
        else
            return finishTracking(true);
    }
    else if (mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
    {
        if(mnMatchesInliers<15)
        {
            return finishTracking(false);
        }
        else
            return finishTracking(true);
    }
    else
    {
        if(mnMatchesInliers<30)
            return finishTracking(false);
        else
            return finishTracking(true);
    }
}

bool Tracking::NeedNewKeyFrame()
{
    if((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && !mpAtlas->GetCurrentMap()->isImuInitialized())
    {
        if (mSensor == System::IMU_MONOCULAR && (mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.25)
            return true;
        else if ((mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) && (mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.25)
            return true;
        else
            return false;
    }

    if(mbOnlyTracking)
        return false;

    // If Local Mapping is freezed by a Loop Closure do not insert keyframes
    if(mpLocalMapper->isStopped() || mpLocalMapper->stopRequested()) {
        /*if(mSensor == System::MONOCULAR)
        {
            std::cout << "NeedNewKeyFrame: localmap stopped" << std::endl;
        }*/
        return false;
    }

    const int nKFs = mpAtlas->KeyFramesInMap();

    // Do not insert keyframes if not enough frames have passed from last relocalisation
    if(mCurrentFrame.mnId<mnLastRelocFrameId+mMaxFrames && nKFs>mMaxFrames)
    {
        return false;
    }

    // Tracked MapPoints in the reference keyframe
    int nMinObs = 3;
    if(nKFs<=2)
        nMinObs=2;
    int nRefMatches = mpReferenceKF->TrackedMapPoints(nMinObs);

    // Local Mapping accept keyframes?
    bool bLocalMappingIdle = mpLocalMapper->AcceptKeyFrames();

    // Check how many "close" points are being tracked and how many could be potentially created.
    int nNonTrackedClose = 0;
    int nTrackedClose= 0;

    if(mSensor!=System::MONOCULAR && mSensor!=System::IMU_MONOCULAR)
    {
        int N = (mCurrentFrame.Nleft == -1) ? mCurrentFrame.N : mCurrentFrame.Nleft;
        for(int i =0; i<N; i++)
        {
            if(mCurrentFrame.mvDepth[i]>0 && mCurrentFrame.mvDepth[i]<mThDepth)
            {
                if(mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i])
                    nTrackedClose++;
                else
                    nNonTrackedClose++;

            }
        }
        //Verbose::PrintMess("[NEEDNEWKF]-> closed points: " + to_string(nTrackedClose) + "; non tracked closed points: " + to_string(nNonTrackedClose), Verbose::VERBOSITY_NORMAL);// Verbose::VERBOSITY_DEBUG);
    }

    bool bNeedToInsertClose;
    bNeedToInsertClose = (nTrackedClose<100) && (nNonTrackedClose>70);

    // Thresholds
    float thRefRatio = 0.75f;
    if(nKFs<2)
        thRefRatio = 0.4f;

    /*int nClosedPoints = nTrackedClose + nNonTrackedClose;
    const int thStereoClosedPoints = 15;
    if(nClosedPoints < thStereoClosedPoints && (mSensor==System::STEREO || mSensor==System::IMU_STEREO))
    {
        //Pseudo-monocular, there are not enough close points to be confident about the stereo observations.
        thRefRatio = 0.9f;
    }*/

    if(mSensor==System::MONOCULAR)
        thRefRatio = 0.9f;

    if(mpCamera2) thRefRatio = 0.75f;

    if(mSensor==System::IMU_MONOCULAR)
    {
        if(mnMatchesInliers>350) // Points tracked from the local map
            thRefRatio = 0.75f;
        else
            thRefRatio = 0.90f;
    }

    // Condition 1a: More than "MaxFrames" have passed from last keyframe insertion
    const bool c1a = mCurrentFrame.mnId>=mnLastKeyFrameId+mMaxFrames;
    // Condition 1b: More than "MinFrames" have passed and Local Mapping is idle
    const bool c1b = ((mCurrentFrame.mnId>=mnLastKeyFrameId+mMinFrames) && bLocalMappingIdle); //mpLocalMapper->KeyframesInQueue() < 2);
    //Condition 1c: tracking is weak
    const bool c1c = mSensor!=System::MONOCULAR && mSensor!=System::IMU_MONOCULAR && mSensor!=System::IMU_STEREO && mSensor!=System::IMU_RGBD && (mnMatchesInliers<nRefMatches*0.25 || bNeedToInsertClose) ;
    // Condition 2: Few tracked points compared to reference keyframe. Lots of visual odometry compared to map matches.
    const bool c2 = (((mnMatchesInliers<nRefMatches*thRefRatio || bNeedToInsertClose)) && mnMatchesInliers>15);

    //std::cout << "NeedNewKF: c1a=" << c1a << "; c1b=" << c1b << "; c1c=" << c1c << "; c2=" << c2 << std::endl;
    // Temporal condition for Inertial cases
    bool c3 = false;
    if(mpLastKeyFrame)
    {
        if (mSensor==System::IMU_MONOCULAR)
        {
            if ((mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.5)
                c3 = true;
        }
        else if (mSensor==System::IMU_STEREO || mSensor == System::IMU_RGBD)
        {
            if ((mCurrentFrame.mTimeStamp-mpLastKeyFrame->mTimeStamp)>=0.5)
                c3 = true;
        }
    }

    bool c4 = false;
    if ((((mnMatchesInliers<75) && (mnMatchesInliers>15)) || mState==RECENTLY_LOST) && (mSensor == System::IMU_MONOCULAR)) // MODIFICATION_2, originally ((((mnMatchesInliers<75) && (mnMatchesInliers>15)) || mState==RECENTLY_LOST) && ((mSensor == System::IMU_MONOCULAR)))
        c4=true;
    else
        c4=false;

    if(((c1a||c1b||c1c) && c2)||c3 ||c4)
    {
        // If the mapping accepts keyframes, insert keyframe.
        // Otherwise send a signal to interrupt BA
        if(bLocalMappingIdle || mpLocalMapper->IsInitializing())
        {
            return true;
        }
        else
        {
            mpLocalMapper->InterruptBA();
            if(mSensor!=System::MONOCULAR  && mSensor!=System::IMU_MONOCULAR)
            {
                if(mpLocalMapper->KeyframesInQueue()<3)
                    return true;
                else
                    return false;
            }
            else
            {
                //std::cout << "NeedNewKeyFrame: localmap is busy" << std::endl;
                return false;
            }
        }
    }
    else
        return false;
}

void Tracking::CreateNewKeyFrame(bool bTrackingAccepted)
{
    if(mpLocalMapper->IsInitializing() && !mpAtlas->isImuInitialized())
        return;

    if(!mpLocalMapper->SetNotStop(true))
        return;

    if(bTrackingAccepted)
        PrepareNativeMapReprojections(mpAtlas->GetCurrentMap(), false);
    KeyFrame* pKF = new KeyFrame(mCurrentFrame,mpAtlas->GetCurrentMap(),mpKeyFrameDB);

    // The current frame's visual-localization result is already validated
    // against the active map and coordinate revision in Track().  Preserve
    // that observation on the keyframe so later local/global BA can keep the
    // SLAM state tied to the persistent map coordinate system.  This is a
    // measurement only; the keyframe pose above remains the optimized frame
    // pose and the prior is consumed by the optimizer as a separate edge.
    if(bTrackingAccepted && (mbGlobalPosePriorAppliedThisFrame ||
                            mCurrentGlobalPosePrior.HasRawMapObservations()) &&
       mbCurrentGlobalPosePrior &&
       mCurrentGlobalPosePrior.IsFinite())
        pKF->SetGlobalPosePrior(mCurrentGlobalPosePrior);

    if(mpAtlas->isImuInitialized()) //  || mpLocalMapper->IsInitializing())
        pKF->bImu = (mCurrentFrame.mpImuPreintegrated != nullptr);

    pKF->SetNewBias(mCurrentFrame.mImuBias);
    mpReferenceKF = pKF;
    mCurrentFrame.mpReferenceKF = pKF;

    if(mpLastKeyFrame)
    {
        pKF->mPrevKF = mpLastKeyFrame;
        mpLastKeyFrame->mNextKF = pKF;
    }
    else
        Verbose::PrintMess("No last KF in KF creation!!", Verbose::VERBOSITY_NORMAL);

    // Reset preintegration from last KF (Create new object)
    if (mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
    {
        mpImuPreintegratedFromLastKF = new IMU::Preintegrated(pKF->GetImuBias(),pKF->mImuCalib);
    }

    if(mSensor!=System::MONOCULAR && mSensor != System::IMU_MONOCULAR) // TODO check if incluide imu_stereo
    {
        mCurrentFrame.UpdatePoseMatrices();
        // cout << "create new MPs" << endl;
        // We sort points by the measured depth by the stereo/RGBD sensor.
        // We create all those MapPoints whose depth < mThDepth.
        // If there are less than 100 close points we create the 100 closest.
        int maxPoint = 100;
        if(mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD)
            maxPoint = 100;

        vector<pair<float,int> > vDepthIdx;
        int N = (mCurrentFrame.Nleft != -1) ? mCurrentFrame.Nleft : mCurrentFrame.N;
        vDepthIdx.reserve(mCurrentFrame.N);
        for(int i=0; i<N; i++)
        {
            float z = mCurrentFrame.mvDepth[i];
            if(z>0)
            {
                vDepthIdx.push_back(make_pair(z,i));
            }
        }

        if(!vDepthIdx.empty())
        {
            sort(vDepthIdx.begin(),vDepthIdx.end());

            int nPoints = 0;
            for(size_t j=0; j<vDepthIdx.size();j++)
            {
                int i = vDepthIdx[j].second;

                bool bCreateNew = false;

                MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
                if(!pMP)
                    bCreateNew = true;
                else if(pMP->Observations()<1)
                {
                    bCreateNew = true;
                    mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint*>(NULL);
                }

                if(bCreateNew)
                {
                    Eigen::Vector3f x3D;

                    if(mCurrentFrame.Nleft == -1){
                        mCurrentFrame.UnprojectStereo(i, x3D);
                    }
                    else{
                        x3D = mCurrentFrame.UnprojectStereoFishEye(i);
                    }

                    MapPoint* pNewMP = new MapPoint(x3D,pKF,mpAtlas->GetCurrentMap());
                    pNewMP->AddObservation(pKF,i);

                    //Check if it is a stereo observation in order to not
                    //duplicate mappoints
                    if(mCurrentFrame.Nleft != -1 && mCurrentFrame.mvLeftToRightMatch[i] >= 0){
                        mCurrentFrame.mvpMapPoints[mCurrentFrame.Nleft + mCurrentFrame.mvLeftToRightMatch[i]]=pNewMP;
                        pNewMP->AddObservation(pKF,mCurrentFrame.Nleft + mCurrentFrame.mvLeftToRightMatch[i]);
                        pKF->AddMapPoint(pNewMP,mCurrentFrame.Nleft + mCurrentFrame.mvLeftToRightMatch[i]);
                    }

                    pKF->AddMapPoint(pNewMP,i);
                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpAtlas->AddMapPoint(pNewMP);

                    mCurrentFrame.mvpMapPoints[i]=pNewMP;
                    nPoints++;
                }
                else
                {
                    nPoints++;
                }

                if(vDepthIdx[j].first>mThDepth && nPoints>maxPoint)
                {
                    break;
                }
            }
            //Verbose::PrintMess("new mps for stereo KF: " + to_string(nPoints), Verbose::VERBOSITY_NORMAL);
        }
    }


    mpLocalMapper->InsertKeyFrame(pKF);

    mpLocalMapper->SetNotStop(false);

    mnLastKeyFrameId = mCurrentFrame.mnId;
    mpLastKeyFrame = pKF;
}

void Tracking::SearchLocalPoints()
{
    // Do not search map points already matched
    for(vector<MapPoint*>::iterator vit=mCurrentFrame.mvpMapPoints.begin(), vend=mCurrentFrame.mvpMapPoints.end(); vit!=vend; vit++)
    {
        MapPoint* pMP = *vit;
        if(pMP)
        {
            if(pMP->isBad())
            {
                *vit = static_cast<MapPoint*>(NULL);
            }
            else
            {
                pMP->IncreaseVisible();
                pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                pMP->mbTrackInView = false;
                pMP->mbTrackInViewR = false;
            }
        }
    }

    int nToMatch=0;

    // Project points in frame and check its visibility
    for(vector<MapPoint*>::iterator vit=mvpLocalMapPoints.begin(), vend=mvpLocalMapPoints.end(); vit!=vend; vit++)
    {
        MapPoint* pMP = *vit;

        if(pMP->mnLastFrameSeen == mCurrentFrame.mnId)
            continue;
        if(pMP->isBad())
            continue;
        // Project (this fills MapPoint variables for matching)
        if(mCurrentFrame.isInFrustum(pMP,0.5))
        {
            pMP->IncreaseVisible();
            nToMatch++;
        }
        if(pMP->mbTrackInView)
        {
            mCurrentFrame.mmProjectPoints[pMP->mnId] = cv::Point2f(pMP->mTrackProjX, pMP->mTrackProjY);
        }
    }

    if(nToMatch>0)
    {
        ORBmatcher matcher(0.8);
        int th = 1;
        if(mSensor==System::RGBD || mSensor==System::IMU_RGBD)
            th=3;
        if(mpAtlas->isImuInitialized())
        {
            if(mpAtlas->GetCurrentMap()->GetIniertialBA2())
                th=2;
            else
                th=6;
        }
        else if(!mpAtlas->isImuInitialized() && (mSensor==System::IMU_MONOCULAR || mSensor==System::IMU_STEREO || mSensor == System::IMU_RGBD))
        {
            th=10;
        }

        // If the camera has been relocalised recently, perform a coarser search
        if(mCurrentFrame.mnId<mnLastRelocFrameId+2)
            th=5;

        if(mState==LOST || mState==RECENTLY_LOST) // Lost for less than 1 second
            th=15; // 15

        int matches = matcher.SearchByProjection(mCurrentFrame, mvpLocalMapPoints, th, mpLocalMapper->mbFarPoints, mpLocalMapper->mThFarPoints);
    }
}

void Tracking::UpdateLocalMap()
{
    // This is for visualization
    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);

    // Update
    UpdateLocalKeyFrames();
    UpdateLocalPoints();
}

void Tracking::UpdateLocalPoints()
{
    mvpLocalMapPoints.clear();

    int count_pts = 0;

    for(vector<KeyFrame*>::const_reverse_iterator itKF=mvpLocalKeyFrames.rbegin(), itEndKF=mvpLocalKeyFrames.rend(); itKF!=itEndKF; ++itKF)
    {
        KeyFrame* pKF = *itKF;
        const vector<MapPoint*> vpMPs = pKF->GetMapPointMatches();

        for(vector<MapPoint*>::const_iterator itMP=vpMPs.begin(), itEndMP=vpMPs.end(); itMP!=itEndMP; itMP++)
        {

            MapPoint* pMP = *itMP;
            if(!pMP)
                continue;
            if(pMP->mnTrackReferenceForFrame==mCurrentFrame.mnId)
                continue;
            if(!pMP->isBad())
            {
                count_pts++;
                mvpLocalMapPoints.push_back(pMP);
                pMP->mnTrackReferenceForFrame=mCurrentFrame.mnId;
            }
        }
    }

    // Persistent reference-map points are kept in a side table because a
    // .vmap has no KeyFrame graph.  Include them directly until normal
    // keyframe insertion has recorded observations for them.
    for(const auto& item : mPersistentGlobalMapPoints)
    {
        MapPoint* pMP = item.second;
        if(!pMP || pMP->isBad() ||
           pMP->mnTrackReferenceForFrame == mCurrentFrame.mnId)
            continue;
        pMP->mnTrackReferenceForFrame = mCurrentFrame.mnId;
        mvpLocalMapPoints.push_back(pMP);
    }
}


void Tracking::UpdateLocalKeyFrames()
{
    // Each map point vote for the keyframes in which it has been observed
    map<KeyFrame*,int> keyframeCounter;
    if(!mpAtlas->isImuInitialized() || (mCurrentFrame.mnId<mnLastRelocFrameId+2))
    {
        for(int i=0; i<mCurrentFrame.N; i++)
        {
            MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
            if(pMP)
            {
                if(!pMP->isBad())
                {
                    const map<KeyFrame*,tuple<int,int>> observations = pMP->GetObservations();
                    for(map<KeyFrame*,tuple<int,int>>::const_iterator it=observations.begin(), itend=observations.end(); it!=itend; it++)
                        keyframeCounter[it->first]++;
                }
                else
                {
                    mCurrentFrame.mvpMapPoints[i]=NULL;
                }
            }
        }
    }
    else
    {
        for(int i=0; i<mLastFrame.N; i++)
        {
            // Using lastframe since current frame has not matches yet
            if(mLastFrame.mvpMapPoints[i])
            {
                MapPoint* pMP = mLastFrame.mvpMapPoints[i];
                if(!pMP)
                    continue;
                if(!pMP->isBad())
                {
                    const map<KeyFrame*,tuple<int,int>> observations = pMP->GetObservations();
                    for(map<KeyFrame*,tuple<int,int>>::const_iterator it=observations.begin(), itend=observations.end(); it!=itend; it++)
                        keyframeCounter[it->first]++;
                }
                else
                {
                    // MODIFICATION
                    mLastFrame.mvpMapPoints[i]=NULL;
                }
            }
        }
    }


    int max=0;
    KeyFrame* pKFmax= static_cast<KeyFrame*>(NULL);

    mvpLocalKeyFrames.clear();
    mvpLocalKeyFrames.reserve(3*keyframeCounter.size());

    vector<pair<KeyFrame*,int>> orderedKeyframeCounts(
        keyframeCounter.begin(), keyframeCounter.end());
    sort(orderedKeyframeCounts.begin(), orderedKeyframeCounts.end(),
         [](const pair<KeyFrame*,int>& lhs,
            const pair<KeyFrame*,int>& rhs)
         {
             return lhs.first->mnId < rhs.first->mnId;
         });

    // All keyframes that observe a map point are included in the local map. Also check which keyframe shares most points
    for(const pair<KeyFrame*,int>& keyframeCount : orderedKeyframeCounts)
    {
        KeyFrame* pKF = keyframeCount.first;

        if(pKF->isBad())
            continue;

        if(keyframeCount.second>max ||
           (keyframeCount.second==max &&
            (!pKFmax || pKF->mnId<pKFmax->mnId)))
        {
            max=keyframeCount.second;
            pKFmax=pKF;
        }

        mvpLocalKeyFrames.push_back(pKF);
        pKF->mnTrackReferenceForFrame = mCurrentFrame.mnId;
    }

    // Include also some not-already-included keyframes that are neighbors to already-included keyframes
    for(vector<KeyFrame*>::const_iterator itKF=mvpLocalKeyFrames.begin(), itEndKF=mvpLocalKeyFrames.end(); itKF!=itEndKF; itKF++)
    {
        // Limit the number of keyframes
        if(mvpLocalKeyFrames.size()>80) // 80
            break;

        KeyFrame* pKF = *itKF;

        const vector<KeyFrame*> vNeighs = pKF->GetBestCovisibilityKeyFrames(10);


        for(vector<KeyFrame*>::const_iterator itNeighKF=vNeighs.begin(), itEndNeighKF=vNeighs.end(); itNeighKF!=itEndNeighKF; itNeighKF++)
        {
            KeyFrame* pNeighKF = *itNeighKF;
            if(!pNeighKF->isBad())
            {
                if(pNeighKF->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
                {
                    mvpLocalKeyFrames.push_back(pNeighKF);
                    pNeighKF->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                    break;
                }
            }
        }

        const set<KeyFrame*> spChilds = pKF->GetChilds();
        vector<KeyFrame*> orderedChilds(spChilds.begin(), spChilds.end());
        sort(orderedChilds.begin(), orderedChilds.end(), KeyFrame::lId);
        for(KeyFrame* pChildKF : orderedChilds)
        {
            if(!pChildKF->isBad())
            {
                if(pChildKF->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
                {
                    mvpLocalKeyFrames.push_back(pChildKF);
                    pChildKF->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                    break;
                }
            }
        }

        KeyFrame* pParent = pKF->GetParent();
        if(pParent)
        {
            if(pParent->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
            {
                mvpLocalKeyFrames.push_back(pParent);
                pParent->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                break;
            }
        }
    }

    // Add 10 last temporal KFs (mainly for IMU)
    if((mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_STEREO || mSensor == System::IMU_RGBD) &&mvpLocalKeyFrames.size()<80)
    {
        KeyFrame* tempKeyFrame = mCurrentFrame.mpLastKeyFrame;

        const int Nd = 20;
        for(int i=0; i<Nd; i++){
            if (!tempKeyFrame)
                break;
            if(tempKeyFrame->mnTrackReferenceForFrame!=mCurrentFrame.mnId)
            {
                mvpLocalKeyFrames.push_back(tempKeyFrame);
                tempKeyFrame->mnTrackReferenceForFrame=mCurrentFrame.mnId;
                tempKeyFrame=tempKeyFrame->mPrevKF;
            }
        }
    }

    if(pKFmax)
    {
        mpReferenceKF = pKFmax;
        mCurrentFrame.mpReferenceKF = mpReferenceKF;
    }
}

bool Tracking::Relocalization()
{
    Verbose::PrintMess("Starting relocalization", Verbose::VERBOSITY_NORMAL);
    // Compute Bag of Words Vector
    mCurrentFrame.ComputeBoW();

    // Relocalization is performed when tracking is lost
    // Track Lost: Query KeyFrame Database for keyframe candidates for relocalisation
    vector<KeyFrame*> vpCandidateKFs = mpKeyFrameDB->DetectRelocalizationCandidates(&mCurrentFrame, mpAtlas->GetCurrentMap());

    if(vpCandidateKFs.empty()) {
        Verbose::PrintMess("There are not candidates", Verbose::VERBOSITY_NORMAL);
        return false;
    }

    const int nKFs = vpCandidateKFs.size();

    // We perform first an ORB matching with each candidate
    // If enough matches are found we setup a PnP solver
    ORBmatcher matcher(0.75,true);

    vector<MLPnPsolver*> vpMLPnPsolvers;
    vpMLPnPsolvers.resize(nKFs);

    vector<vector<MapPoint*> > vvpMapPointMatches;
    vvpMapPointMatches.resize(nKFs);

    vector<bool> vbDiscarded;
    vbDiscarded.resize(nKFs);

    int nCandidates=0;

    for(int i=0; i<nKFs; i++)
    {
        KeyFrame* pKF = vpCandidateKFs[i];
        if(pKF->isBad())
            vbDiscarded[i] = true;
        else
        {
            int nmatches = matcher.SearchByBoW(pKF,mCurrentFrame,vvpMapPointMatches[i]);
            if(nmatches<15)
            {
                vbDiscarded[i] = true;
                continue;
            }
            else
            {
                MLPnPsolver* pSolver = new MLPnPsolver(mCurrentFrame,vvpMapPointMatches[i]);
                pSolver->SetRansacParameters(0.99,10,300,6,0.5,5.991);  //This solver needs at least 6 points
                vpMLPnPsolvers[i] = pSolver;
                nCandidates++;
            }
        }
    }

    // Alternatively perform some iterations of P4P RANSAC
    // Until we found a camera pose supported by enough inliers
    bool bMatch = false;
    ORBmatcher matcher2(0.9,true);

    while(nCandidates>0 && !bMatch)
    {
        for(int i=0; i<nKFs; i++)
        {
            if(vbDiscarded[i])
                continue;

            // Perform 5 Ransac Iterations
            vector<bool> vbInliers;
            int nInliers;
            bool bNoMore;

            MLPnPsolver* pSolver = vpMLPnPsolvers[i];
            Eigen::Matrix4f eigTcw;
            bool bTcw = pSolver->iterate(5,bNoMore,vbInliers,nInliers, eigTcw);

            // If Ransac reachs max. iterations discard keyframe
            if(bNoMore)
            {
                vbDiscarded[i]=true;
                nCandidates--;
            }

            // If a Camera Pose is computed, optimize
            if(bTcw)
            {
                Sophus::SE3f Tcw(eigTcw);
                mCurrentFrame.SetPose(Tcw);
                // Tcw.copyTo(mCurrentFrame.mTcw);

                set<MapPoint*> sFound;

                const int np = vbInliers.size();

                for(int j=0; j<np; j++)
                {
                    if(vbInliers[j])
                    {
                        mCurrentFrame.mvpMapPoints[j]=vvpMapPointMatches[i][j];
                        sFound.insert(vvpMapPointMatches[i][j]);
                    }
                    else
                        mCurrentFrame.mvpMapPoints[j]=NULL;
                }

                int nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                if(nGood<10)
                    continue;

                for(int io =0; io<mCurrentFrame.N; io++)
                    if(mCurrentFrame.mvbOutlier[io])
                        mCurrentFrame.mvpMapPoints[io]=static_cast<MapPoint*>(NULL);

                // If few inliers, search by projection in a coarse window and optimize again
                if(nGood<50)
                {
                    int nadditional =matcher2.SearchByProjection(mCurrentFrame,vpCandidateKFs[i],sFound,10,100);

                    if(nadditional+nGood>=50)
                    {
                        nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                        // If many inliers but still not enough, search by projection again in a narrower window
                        // the camera has been already optimized with many points
                        if(nGood>30 && nGood<50)
                        {
                            sFound.clear();
                            for(int ip =0; ip<mCurrentFrame.N; ip++)
                                if(mCurrentFrame.mvpMapPoints[ip])
                                    sFound.insert(mCurrentFrame.mvpMapPoints[ip]);
                            nadditional =matcher2.SearchByProjection(mCurrentFrame,vpCandidateKFs[i],sFound,3,64);

                            // Final optimization
                            if(nGood+nadditional>=50)
                            {
                                nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                                for(int io =0; io<mCurrentFrame.N; io++)
                                    if(mCurrentFrame.mvbOutlier[io])
                                        mCurrentFrame.mvpMapPoints[io]=NULL;
                            }
                        }
                    }
                }


                // If the pose is supported by enough inliers stop ransacs and continue
                if(nGood>=50)
                {
                    bMatch = true;
                    break;
                }
            }
        }
    }

    if(!bMatch)
    {
        return false;
    }
    else
    {
        mnLastRelocFrameId = mCurrentFrame.mnId;
        cout << "Relocalized!!" << endl;
        return true;
    }

}

void Tracking::InjectPersistentGlobalMapPoints()
{
    if(!mbCurrentGlobalPosePrior || mCurrentGlobalPosePrior.observations_only ||
       !mCurrentGlobalPosePrior.IsFinite() ||
       mCurrentGlobalPosePrior.observations.empty() || !mCurrentFrame.isSet())
        return;
    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!map) return;
    if(mpPersistentGlobalMap != map)
    {
        mPersistentGlobalMapPoints.clear();
        mpPersistentGlobalMap = map;
    }

    // The query index belongs to VisualLocalizer's independent ORB extractor;
    // it is not an index into Frame::mvKeys*.  Associate observations with
    // the actual ORB-SLAM frame feature by pixel/octave proximity instead.
    // This prevents a valid landmark from being attached to an unrelated
    // feature merely because two extractors returned the same ordinal index.
    const float maxPixelError = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_GLOBAL_PRIOR_FEATURE_ASSOCIATION_MAX_PIXEL_ERROR",
        5.0, 0.5, 50.0));
    const float maxPixelError2 = maxPixelError * maxPixelError;
    std::unordered_set<int> occupiedFeatureIndices;
    for(size_t i = 0; i < mCurrentFrame.mvpMapPoints.size(); ++i)
        if(mCurrentFrame.mvpMapPoints[i])
            occupiedFeatureIndices.insert(static_cast<int>(i));

    const bool monocularFrame = mCurrentFrame.Nleft == -1;
    const int featureCount = std::min(
        mCurrentFrame.N,
        monocularFrame
            ? static_cast<int>(mCurrentFrame.mvKeysUn.size())
            : static_cast<int>(mCurrentFrame.mvKeys.size()));

    for(const GlobalMapObservation& observation :
        mCurrentGlobalPosePrior.observations)
    {
        if(!observation.IsFinite() || observation.camera_index != 0 ||
           observation.feature_index < 0 || featureCount <= 0)
            continue;

        int bestFeatureIndex = -1;
        float bestScore = std::numeric_limits<float>::infinity();
        for(int featureIndex = 0; featureIndex < featureCount;
            ++featureIndex)
        {
            if(occupiedFeatureIndices.count(featureIndex))
                continue;
            const cv::KeyPoint& keypoint = monocularFrame
                ? mCurrentFrame.mvKeysUn[featureIndex]
                : mCurrentFrame.mvKeys[featureIndex];
            const int octaveDelta = observation.octave >= 0
                ? std::abs(keypoint.octave - observation.octave) : 0;
            if(observation.octave >= 0 && octaveDelta > 1)
                continue;
            const float dx = keypoint.pt.x - observation.pixel.x();
            const float dy = keypoint.pt.y - observation.pixel.y();
            const float distance2 = dx * dx + dy * dy;
            if(!std::isfinite(distance2) || distance2 > maxPixelError2)
                continue;
            const float score = distance2 +
                static_cast<float>(octaveDelta) * maxPixelError2 * 0.05f;
            if(score < bestScore)
            {
                bestScore = score;
                bestFeatureIndex = featureIndex;
            }
        }
        if(bestFeatureIndex < 0)
            continue;

        MapPoint* point = nullptr;
        auto found = mPersistentGlobalMapPoints.find(
            observation.feature_index);
        if(found != mPersistentGlobalMapPoints.end() && found->second &&
           !found->second->isBad())
            point = found->second;

        if(!point)
        {
            point = new MapPoint(observation.world_point, map,
                                 &mCurrentFrame,
                                 bestFeatureIndex);
            point->SetPersistentMapPoint(true);
            point->SetPersistentFeatureIndex(observation.feature_index);
            // The constructor copies the current descriptor and computes a
            // usable viewing interval from this frame.
            map->AddMapPoint(point);
            mPersistentGlobalMapPoints[observation.feature_index] = point;
            mPersistentGlobalMapPointsCreatedThisFrame.push_back(point);
        }
        else
        {
            // Persistent geometry is authoritative.  Do not let an ordinary
            // SLAM backend update move the point away from the reference map.
            point->SetWorldPos(observation.world_point);
            point->UpdateNormalAndDepth();
        }

        mCurrentFrame.mvpMapPoints[bestFeatureIndex] = point;
        occupiedFeatureIndices.insert(bestFeatureIndex);
        if(bestFeatureIndex < static_cast<int>(mCurrentFrame.mvbOutlier.size()))
            mCurrentFrame.mvbOutlier[bestFeatureIndex] = false;
    }
}

void Tracking::DiscardPersistentGlobalMapPointsCreatedThisFrame()
{
    if(mPersistentGlobalMapPointsCreatedThisFrame.empty())
        return;

    for(MapPoint* point : mPersistentGlobalMapPointsCreatedThisFrame)
    {
        if(!point || point->isBad())
            continue;

        for(auto it = mPersistentGlobalMapPoints.begin();
            it != mPersistentGlobalMapPoints.end();)
        {
            if(it->second == point)
                it = mPersistentGlobalMapPoints.erase(it);
            else
                ++it;
        }
        for(MapPoint*& attached : mCurrentFrame.mvpMapPoints)
            if(attached == point)
                attached = nullptr;
        // These points have no KeyFrame observations yet. SetBadFlag removes
        // them from the Atlas point set; ownership follows the existing
        // MapPoint lifetime rules used by ORB-SLAM3.
        point->SetBadFlag();
    }
    mPersistentGlobalMapPointsCreatedThisFrame.clear();
}

bool Tracking::TryInitializeFromGlobalPosePrior()
{
    mbGlobalPriorInitializationWaitingThisFrame = false;

    // This path is only for an empty Atlas. Once a keyframe exists, the
    // ordinary tracking and recovery code is the correct owner of the prior.
    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!map || map->KeyFramesInMap() != 0 ||
       !mbCurrentGlobalPosePrior || !mCurrentGlobalPosePrior.IsFinite() ||
       mCurrentGlobalPosePrior.observations_only ||
       !mCurrentFrame.mpCamera || mCurrentGlobalPosePrior.observations.empty())
    {
        mnGlobalPriorInitializationStreak = 0;
        mnLastGlobalPriorInitializationFrameId = -1;
        return false;
    }

    const int minimumObservations = TrackingEnvInt(
        "ROOM_MAPPING_GLOBAL_PRIOR_INITIALIZATION_MIN_OBSERVATIONS",
        30, 8, 1000);
    const int requiredConsecutiveFrames = TrackingEnvInt(
        "ROOM_MAPPING_GLOBAL_PRIOR_INITIALIZATION_CONSECUTIVE_FRAMES",
        2, 1, 10);
    const float maximumReprojectionError = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_GLOBAL_PRIOR_INITIALIZATION_MAX_REPROJECTION_ERROR",
        4.0, 0.5, 50.0));
    const float maximumFeatureAssociationError = static_cast<float>(
        TrackingEnvDouble(
            "ROOM_MAPPING_GLOBAL_PRIOR_FEATURE_ASSOCIATION_MAX_PIXEL_ERROR",
            5.0, 0.5, 50.0));

    const int featureCount = std::min(
        mCurrentFrame.N,
        static_cast<int>(mCurrentFrame.mvKeysUn.size()));
    if(featureCount <= 0 || mCurrentFrame.mDescriptors.rows < featureCount)
    {
        mnGlobalPriorInitializationStreak = 0;
        mnLastGlobalPriorInitializationFrameId = -1;
        return false;
    }

    struct Association
    {
        int observation = -1;
        int feature = -1;
    };
    std::vector<Association> associations;
    associations.reserve(mCurrentGlobalPosePrior.observations.size());
    std::unordered_set<int> usedFeatures;
    std::unordered_set<int> usedMapFeatures;

    for(size_t observationIndex = 0;
        observationIndex < mCurrentGlobalPosePrior.observations.size();
        ++observationIndex)
    {
        const GlobalMapObservation& observation =
            mCurrentGlobalPosePrior.observations[observationIndex];
        if(!observation.IsFinite() || observation.camera_index != 0 ||
           observation.feature_index < 0 ||
           !usedMapFeatures.insert(observation.feature_index).second)
            continue;

        const Eigen::Vector3f cameraPoint =
            mCurrentGlobalPosePrior.Tcw * observation.world_point;
        if(!cameraPoint.allFinite() || cameraPoint.z() <= 1e-5f)
            continue;
        const Eigen::Vector2f projected =
            mCurrentFrame.mpCamera->project(cameraPoint);
        if(!projected.allFinite())
            continue;
        const Eigen::Vector2f reprojection = projected - observation.pixel;
        if(!reprojection.allFinite() ||
           reprojection.norm() > maximumReprojectionError)
            continue;

        int bestFeature = -1;
        float bestDistance2 = std::numeric_limits<float>::infinity();
        for(int featureIndex = 0; featureIndex < featureCount;
            ++featureIndex)
        {
            if(usedFeatures.count(featureIndex))
                continue;
            const cv::KeyPoint& keypoint =
                mCurrentFrame.mvKeysUn[featureIndex];
            if(observation.octave >= 0 &&
               std::abs(keypoint.octave - observation.octave) > 1)
                continue;
            const float dx = keypoint.pt.x - observation.pixel.x();
            const float dy = keypoint.pt.y - observation.pixel.y();
            const float distance2 = dx * dx + dy * dy;
            if(!std::isfinite(distance2) ||
               distance2 > maximumFeatureAssociationError *
                                maximumFeatureAssociationError)
                continue;
            if(distance2 < bestDistance2)
            {
                bestDistance2 = distance2;
                bestFeature = featureIndex;
            }
        }
        if(bestFeature < 0)
            continue;

        usedFeatures.insert(bestFeature);
        associations.push_back({static_cast<int>(observationIndex),
                                bestFeature});
    }

    if(static_cast<int>(associations.size()) < minimumObservations)
    {
        mnGlobalPriorInitializationStreak = 0;
        mnLastGlobalPriorInitializationFrameId = -1;
        return false;
    }

    const long long frameId = static_cast<long long>(mCurrentFrame.mnId);
    if(mnLastGlobalPriorInitializationFrameId == frameId - 1)
        ++mnGlobalPriorInitializationStreak;
    else
        mnGlobalPriorInitializationStreak = 1;
    mnLastGlobalPriorInitializationFrameId = frameId;

    if(mnGlobalPriorInitializationStreak < requiredConsecutiveFrames)
    {
        // Do not let the normal two-view initializer consume a frame that has
        // already passed the external map test. Wait for the next matching
        // frame so the first keyframe is created only after temporal
        // consistency has been checked.
        mbGlobalPriorInitializationWaitingThisFrame = true;
        return false;
    }

    // Seed the frame from the absolute map pose. For VI, convert the camera
    // pose to a body pose using the calibrated camera-to-body transform while
    // preserving any already available velocity estimate.
    if(IsInertialSensor(mSensor))
    {
        const Sophus::SE3f Twb =
            mCurrentGlobalPosePrior.Tcw.inverse() * mCurrentFrame.mImuCalib.mTcb;
        Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
        if(mCurrentFrame.HasVelocity() &&
           mCurrentFrame.GetVelocity().allFinite())
            velocity = mCurrentFrame.GetVelocity();
        mCurrentFrame.SetImuPoseVelocity(
            Twb.rotationMatrix(), Twb.translation(), velocity);
    }
    else
    {
        mCurrentFrame.SetPose(mCurrentGlobalPosePrior.Tcw);
    }

    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(), static_cast<MapPoint*>(NULL));
    fill(mCurrentFrame.mvbOutlier.begin(),
         mCurrentFrame.mvbOutlier.end(), false);

    // Create one keyframe whose pose is already in the persistent map world.
    // The fixed map observations become real Atlas MapPoints with a formal
    // keyframe observation, so ordinary projection tracking can take over on
    // the next frame.
    KeyFrame* pKF = new KeyFrame(mCurrentFrame, map, mpKeyFrameDB);
    // This is the first keyframe in the new Atlas map.  Its frame-level IMU
    // preintegration may cover the sensor samples collected while waiting for
    // the visual prior, but there is no preceding keyframe to which that
    // interval can be attached.  Installing it as pKF->mpImuPreintegrated
    // creates a self/phantom inertial edge and makes the later stock VI
    // initializer solve an ill-conditioned scale problem.  The next keyframe
    // will receive the correctly accumulated interval from this anchor.
    pKF->mpImuPreintegrated = nullptr;
    pKF->ComputeBoW();
    mpAtlas->AddKeyFrame(pKF);

    mPersistentGlobalMapPoints.clear();
    mpPersistentGlobalMap = map;
    int installedPoints = 0;
    for(const Association& association : associations)
    {
        const GlobalMapObservation& observation =
            mCurrentGlobalPosePrior.observations[
                static_cast<size_t>(association.observation)];
        if(association.feature < 0 ||
           association.feature >= mCurrentFrame.mDescriptors.rows)
            continue;

        MapPoint* point = new MapPoint(observation.world_point, pKF, map);
        point->SetPersistentMapPoint(true);
        point->SetPersistentFeatureIndex(observation.feature_index);
        point->SetDescriptor(mCurrentFrame.mDescriptors.row(
            association.feature));
        point->AddObservation(pKF, association.feature);
        point->UpdateNormalAndDepth();
        pKF->AddMapPoint(point, association.feature);
        mCurrentFrame.mvpMapPoints[association.feature] = point;
        mCurrentFrame.mvbOutlier[association.feature] = false;
        map->AddMapPoint(point);
        mPersistentGlobalMapPoints[observation.feature_index] = point;
        ++installedPoints;
    }

    if(installedPoints < minimumObservations)
    {
        for(MapPoint* point : map->GetAllMapPoints())
            if(point && point->GetReferenceKeyFrame() == pKF)
                point->SetBadFlag();
        pKF->SetBadFlag();
        mPersistentGlobalMapPoints.clear();
        mpPersistentGlobalMap = nullptr;
        return false;
    }

    pKF->UpdateConnections();
    map->mvpKeyFrameOrigins.push_back(pKF);
    map->SetReferenceMapPoints(map->GetAllMapPoints());
    mvpLocalKeyFrames.clear();
    mvpLocalKeyFrames.push_back(pKF);
    mvpLocalMapPoints = map->GetAllMapPoints();
    mpReferenceKF = pKF;
    mCurrentFrame.mpReferenceKF = pKF;
    mpLastKeyFrame = pKF;
    mnLastKeyFrameId = mCurrentFrame.mnId;
    mnLastRelocFrameId = mCurrentFrame.mnId;
    mCurrentFrame.mpLastKeyFrame = pKF;
    mpLocalMapper->mFirstTs = pKF->mTimeStamp;

    if(IsInertialSensor(mSensor) && mpImuPreintegratedFromLastKF)
    {
        mpImuPreintegratedFromLastKF =
            new IMU::Preintegrated(pKF->GetImuBias(), pKF->mImuCalib);
    }

    map->MarkExternalWorldInstalled();

    // Visual metric geometry does not measure gravity, velocity or IMU bias.
    // Keep inertial tracking disabled until the fixed-world initializer has
    // solved and validated those states from actual IMU measurements.
    if(IsInertialSensor(mSensor))
    {
        map->ResetInertialInitialization();
        ResetImuForVisualMetricWorld();
    }
    // Publish only after the external-world and uninitialized-inertial
    // markers are visible to LocalMapping.
    mpLocalMapper->InsertKeyFrame(pKF);
    mCurrentFrame.global_map_pose_valid = true;
    mCurrentFrame.global_map_id = map->GetId();
    mCurrentFrame.global_map_revision = map->GetCoordinateRevisionEpoch();
    mbGlobalPosePriorAppliedThisFrame = true;
    mbExternalPosePriorSeen = true;
    AdoptGlobalMapPoseState();
    mPersistentGlobalMapPointsCreatedThisFrame.clear();
    mnMatchesInliers = installedPoints;
    mpLocalMapper->mnMatchesInliers = installedPoints;
    mbVelocity = false;
    mVelocity = Sophus::SE3f();
    mbReadyToInitializate = false;
    mState = OK;
    mLastFrame = Frame(mCurrentFrame);
    mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());

    std::cout << "[Tracking] initialized Atlas from global pose prior: frame="
              << mCurrentFrame.mnId << " observations=" << installedPoints
              << " streak=" << mnGlobalPriorInitializationStreak
              << std::endl;
    return true;
}

bool Tracking::TryGlobalPosePriorRecovery()
{
    // This path is deliberately conservative.  A GlobalPosePrior is a
    // measurement, not proof that the current image belongs to this Atlas.
    // Require a valid, map-bound prior and verify it against local map points
    // before reporting recovery to the main tracking state machine.
    if(!mbCurrentGlobalPosePrior || mCurrentGlobalPosePrior.observations_only ||
       !mCurrentGlobalPosePrior.IsFinite())
        return false;
    Map* currentMap = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!currentMap)
        return false;

    if(TrackingEnvFlag("ROOM_MAPPING_DEBUG_GLOBAL_PRIOR", false))
    {
        std::cout << "[Tracking] global-prior recovery enter frame="
                  << mCurrentFrame.mnId << " observations="
                  << mCurrentGlobalPosePrior.observations.size()
                  << " frame_pose=" << (mCurrentFrame.isSet() ? 1 : 0)
                  << " state=" << static_cast<int>(mState) << std::endl;
    }

    const bool inertial = IsInertialSensor(mSensor);
    const int defaultMinimumInliers = inertial ? 15 : 50;
    const int minimumInliers = TrackingEnvInt(
        "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MIN_INLIERS",
        defaultMinimumInliers, 6, 1000);
    const int minimumCandidates = TrackingEnvInt(
        "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MIN_CANDIDATES",
        std::max(20, minimumInliers), 6, 5000);
    const double minimumInlierRatio = TrackingEnvDouble(
        "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MIN_INLIER_RATIO",
        0.35, 0.05, 1.0);
    // An application may attach per-prior consistency bounds when it has a
    // motion prediction for this particular frame.  Recovery must honour
    // those bounds as well; otherwise a prior rejected by ordinary tracking
    // could be accepted here through the wider environment defaults.
    const double maximumTranslationCorrection =
        std::isfinite(mCurrentGlobalPosePrior
                          .maximum_tracking_translation_delta_m) &&
                mCurrentGlobalPosePrior
                    .maximum_tracking_translation_delta_m > 0.0
            ? mCurrentGlobalPosePrior.maximum_tracking_translation_delta_m
            : TrackingEnvDouble(
                  "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MAX_TRANSLATION_CORRECTION",
                  5.0, 0.01, 1000.0);
    const double maximumRotationCorrection =
        std::isfinite(mCurrentGlobalPosePrior
                          .maximum_tracking_rotation_delta_rad) &&
                mCurrentGlobalPosePrior
                    .maximum_tracking_rotation_delta_rad > 0.0
            ? mCurrentGlobalPosePrior.maximum_tracking_rotation_delta_rad
            : TrackingEnvDouble(
                  "ROOM_MAPPING_GLOBAL_PRIOR_RECOVERY_MAX_ROTATION_CORRECTION",
                  0.8, 0.01, 3.2);

    const bool hadPose = mCurrentFrame.isSet();
    Sophus::SE3f savedPose;
    if(hadPose)
        savedPose = mCurrentFrame.GetPose();
    const bool hadImuPose = inertial && hadPose;
    Sophus::SE3f savedImuPose;
    if(hadImuPose)
        savedImuPose = mCurrentFrame.GetImuPose();
    const bool hadVelocity = mCurrentFrame.HasVelocity();
    const Eigen::Vector3f savedVelocity = hadVelocity
        ? mCurrentFrame.GetVelocity() : Eigen::Vector3f::Zero();
    const IMU::Bias savedImuBias = mCurrentFrame.mImuBias;
    const IMU::Bias savedPredBias = mCurrentFrame.mPredBias;
    ConstraintPoseImu* const savedMpcpi = mCurrentFrame.mpcpi;
    const bool savedGlobalMapPoseValid =
        mCurrentFrame.global_map_pose_valid;
    const vector<MapPoint*> savedMapPoints = mCurrentFrame.mvpMapPoints;
    const vector<bool> savedOutliers = mCurrentFrame.mvbOutlier;
    KeyFrame* const savedReference = mCurrentFrame.mpReferenceKF;
    KeyFrame* const savedTrackingReference = mpReferenceKF;
    const GlobalMapOptimizationStats savedGlobalMapOptimization =
        mCurrentFrame.global_map_optimization;
    const int savedMatchesInliers = mnMatchesInliers;
    const int savedLocalMapperMatches = mpLocalMapper->mnMatchesInliers;
    const bool savedPriorOptimized = mbGlobalPosePriorOptimizedThisFrame;
    const bool savedPriorApplied = mbGlobalPosePriorAppliedThisFrame;
    const vector<KeyFrame*> savedLocalKeyFrames = mvpLocalKeyFrames;
    const vector<MapPoint*> savedLocalMapPoints = mvpLocalMapPoints;
    const vector<MapPoint*> savedReferenceMapPoints =
        mpAtlas->GetReferenceMapPoints();
    const auto savedPersistentGlobalMapPoints =
        mPersistentGlobalMapPoints;

    // Seed the current frame with the external pose in the active Atlas
    // world.  This is the only place where the prior directly initializes a
    // frame; success still depends on local-map reprojection evidence below.
    mCurrentFrame.SetPose(mCurrentGlobalPosePrior.Tcw);

    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(),
         static_cast<MapPoint*>(NULL));
    fill(mCurrentFrame.mvbOutlier.begin(),
         mCurrentFrame.mvbOutlier.end(), false);

    UpdateLocalMap();
    // Recovery is only attempted after normal tracking has failed, so use
    // every active map point as the projection pool.  This gives the
    // externally supplied pose a chance to recover even when the previous
    // local-keyframe neighbourhood is stale.
    if(Map* pMap = mpAtlas->GetCurrentMap())
        mvpLocalMapPoints = pMap->GetAllMapPoints();
    SearchLocalPoints();
    // SearchLocalPoints() skips persistent points that were materialized for
    // the current frame earlier in the tracking cycle.  Re-inject the
    // external observations after that search so recovery can use the
    // prior-backed 2D-3D edges in motion-only pose optimization.
    InjectPersistentGlobalMapPoints();

    int candidateMatches = 0;
    for(size_t i = 0; i < mCurrentFrame.mvpMapPoints.size(); ++i)
    {
        MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
        if(pMP && !pMP->isBad())
            ++candidateMatches;
    }

    // When the tracker is RECENTLY_LOST, projection matching against the
    // active SLAM map can legitimately return no candidates even though the
    // external visual localizer supplied a verified set of fixed-map
    // observations.  Those observations are already the geometric evidence
    // used to compute the absolute pose, so excluding them here prevented
    // the pose optimizer from ever running and made every accepted prior a
    // no-op. Count valid fixed-map observations as recovery candidates too.
    int globalObservationCandidates = 0;
    for(const GlobalMapObservation& observation :
        mCurrentGlobalPosePrior.observations)
    {
        if(observation.IsFinite() && observation.camera_index == 0)
            ++globalObservationCandidates;
    }
    candidateMatches = std::max(candidateMatches,
                                globalObservationCandidates);

    int inliers = 0;
    bool globalPosePriorEdgeAdded = false;
    // A trusted visual localizer result can arrive while the active Atlas is
    // still empty (for example before VI initialization has produced any
    // usable local MapPoints).  In that case there are no ordinary point
    // correspondences to satisfy the old recovery threshold, but the
    // absolute pose prior itself is still a valid optimization factor.  Do
    // not discard it just because the local map has not caught up yet.
    const bool poseOnlyRecovery =
        mCurrentGlobalPosePrior.observations.empty();
    if(TrackingEnvFlag("ROOM_MAPPING_DEBUG_GLOBAL_PRIOR", false))
    {
        std::cout << "[Tracking] global-prior recovery candidates="
                  << candidateMatches << " global_observations="
                  << globalObservationCandidates << " pose_only="
                  << (poseOnlyRecovery ? 1 : 0) << " call_optimizer="
                  << ((candidateMatches >= 3 || poseOnlyRecovery) ? 1 : 0)
                  << std::endl;
    }
    if(candidateMatches >= 3 || poseOnlyRecovery)
    {
        // The same robust prior edge used by normal local-map tracking keeps
        // the visual pose close to the external measurement while allowing
        // image/map reprojection residuals to reject a bad match.
        Optimizer::PoseOptimization(
            &mCurrentFrame, &mCurrentGlobalPosePrior,
            &globalPosePriorEdgeAdded);
        mbGlobalPosePriorOptimizedThisFrame =
            mbGlobalPosePriorOptimizedThisFrame ||
            globalPosePriorEdgeAdded;

        // The optimizer also counts fixed persistent-map observations.
        // Recovery requires independently verified local Atlas support, so
        // count only the same local candidates used by the denominator.
        for(size_t i = 0; i < mCurrentFrame.mvpMapPoints.size() &&
                          i < mCurrentFrame.mvbOutlier.size(); ++i)
        {
            MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
            if(pMP && !pMP->isBad() && !mCurrentFrame.mvbOutlier[i])
                ++inliers;
        }

        // Pose-only recovery has no point inlier count.  The caller only
        // queues this prior after the visual localizer has already verified
        // its PnP geometry, so use the optimizer's accepted pose factor as
        // the recovery evidence while retaining the normal thresholds for
        // point-backed recovery.
        if(poseOnlyRecovery && globalPosePriorEdgeAdded)
        {
            candidateMatches = std::max(candidateMatches,
                                        minimumCandidates);
            inliers = std::max(inliers, minimumInliers);
        }
    }

    // The optimizer reports active fixed-map reprojection edges separately
    // from ordinary SLAM MapPoints.  Use those edges as recovery inliers when
    // the local SLAM map had no usable projection matches.
    const int globalMapInliers =
        mCurrentFrame.global_map_optimization.map_visual_factors
            .after.active_edges;
    if(globalMapInliers > 0)
        inliers = std::max(inliers, globalMapInliers);

    const double inlierRatio = candidateMatches > 0
        ? static_cast<double>(inliers) /
              static_cast<double>(candidateMatches)
        : 0.0;
    const bool correctionWithinLimits = GlobalPosePriorWithinPoseDelta(
        mCurrentGlobalPosePrior, mCurrentFrame.GetPose(),
        maximumTranslationCorrection, maximumRotationCorrection);

    if(candidateMatches >= minimumCandidates &&
       inliers >= minimumInliers &&
       inlierRatio >= minimumInlierRatio &&
       correctionWithinLimits)
    {
        // Keep the inertial state consistent with the corrected camera pose.
        // SetImuPoseVelocity() derives the body pose using the calibrated
        // camera/IMU extrinsics and preserves the current velocity estimate.
        // No IMU reset is claimed here; the following inertial optimization
        // still has to validate the frame in TrackLocalMap().
        if(inertial)
        {
            const Sophus::SE3f Twb = mCurrentFrame.GetImuPose();
            Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
            if(mCurrentFrame.HasVelocity())
                velocity = mCurrentFrame.GetVelocity();
            if(!velocity.allFinite())
                velocity.setZero();
            mCurrentFrame.SetImuPoseVelocity(
                Twb.rotationMatrix(), Twb.translation(), velocity);
        }

        mCurrentFrame.mpReferenceKF = mpReferenceKF;
        mnMatchesInliers = inliers;
        mpLocalMapper->mnMatchesInliers = mnMatchesInliers;
        // Treat this as a genuine map-supported recovery.  The normal IMU
        // reset/relocation grace logic and motion-model initialization must
        // start from this frame, otherwise the next frame can still use the
        // stale pre-loss velocity chain.
        mnLastRelocFrameId = mCurrentFrame.mnId;
        mbVO = false;
        mCurrentFrame.global_map_pose_valid = true;
        if(Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr)
        {
            mCurrentFrame.global_map_id = map->GetId();
            mCurrentFrame.global_map_revision =
                map->GetCoordinateRevisionEpoch();
        }
        if(globalPosePriorEdgeAdded)
            mbGlobalPosePriorAppliedThisFrame = true;
        // Recovery installs an absolute map pose.  Invalidate the old
        // frame-to-frame visual motion model so a subsequent IMU failure
        // cannot replay a transform from the pre-recovery local world.
        mbVelocity = false;
        mVelocity = Sophus::SE3f();
        mPersistentGlobalMapPointsCreatedThisFrame.clear();
        std::cout << "[Tracking] global-pose-prior recovery: candidates="
                  << candidateMatches << " inliers=" << inliers << std::endl;
        return true;
    }

    // A prior without sufficient map support is discarded for this frame;
    // restore the prediction and associations so the caller can continue
    // with the normal lost/recovery policy.
    for(auto it = mPersistentGlobalMapPoints.begin();
        it != mPersistentGlobalMapPoints.end();) {
        const auto saved = savedPersistentGlobalMapPoints.find(it->first);
        if(saved != savedPersistentGlobalMapPoints.end() &&
           saved->second == it->second) {
            ++it;
            continue;
        }
        MapPoint* point = it->second;
        if(point && !point->isBad())
            point->SetBadFlag();
        it = mPersistentGlobalMapPoints.erase(it);
    }
    mPersistentGlobalMapPoints = savedPersistentGlobalMapPoints;
    if(hadPose)
    {
        if(hadImuPose && hadVelocity)
            mCurrentFrame.SetImuPoseVelocity(
                savedImuPose.rotationMatrix(), savedImuPose.translation(),
                savedVelocity);
        else
            mCurrentFrame.SetPose(savedPose);
    }
    else
        mCurrentFrame.ClearPose();
    if(hadVelocity)
        mCurrentFrame.SetVelocity(savedVelocity);
    else
        mCurrentFrame.ClearVelocity();
    mCurrentFrame.mImuBias = savedImuBias;
    mCurrentFrame.mPredBias = savedPredBias;
    mCurrentFrame.mpcpi = savedMpcpi;
    mCurrentFrame.global_map_pose_valid = savedGlobalMapPoseValid;
    mCurrentFrame.mvpMapPoints = savedMapPoints;
    mCurrentFrame.mvbOutlier = savedOutliers;
    mCurrentFrame.mpReferenceKF = savedReference;
    mCurrentFrame.global_map_optimization = savedGlobalMapOptimization;
    mnMatchesInliers = savedMatchesInliers;
    mpLocalMapper->mnMatchesInliers = savedLocalMapperMatches;
    mpReferenceKF = savedTrackingReference;
    mbGlobalPosePriorOptimizedThisFrame = savedPriorOptimized;
    mbGlobalPosePriorAppliedThisFrame = savedPriorApplied;
    mvpLocalKeyFrames = savedLocalKeyFrames;
    mvpLocalMapPoints = savedLocalMapPoints;
    mpAtlas->SetReferenceMapPoints(savedReferenceMapPoints);
    DiscardPersistentGlobalMapPointsCreatedThisFrame();
    return false;
}

bool Tracking::TryVisualRecovery()
{
    if(!TrackingEnvFlag("ROOM_MAPPING_IMU_VISUAL_RECOVERY", true))
        return false;

    const long long frameId = static_cast<long long>(mCurrentFrame.mnId);
    const int referenceInterval = TrackingEnvInt(
        "ROOM_MAPPING_IMU_RECOVERY_REFERENCE_INTERVAL", 1, 1, 1000);
    const int relocalizationInterval = TrackingEnvInt(
        "ROOM_MAPPING_IMU_RECOVERY_RELOCALIZATION_INTERVAL", 5, 1, 1000);
    const int minimumInliers = TrackingEnvInt(
        "ROOM_MAPPING_IMU_RECOVERY_MIN_INLIERS", 50, 15, 1000);

    const bool referenceDue =
        frameId - mnLastVisualRecoveryAttemptFrameId >= referenceInterval;
    const bool relocalizationDue =
        frameId - mnLastRelocalizationAttemptFrameId >= relocalizationInterval;
    if(!referenceDue && !relocalizationDue)
        return false;

    const bool hadPose = mCurrentFrame.isSet();
    Sophus::SE3f savedPose;
    if(hadPose)
        savedPose = mCurrentFrame.GetPose();
    else if(mLastFrame.isSet())
        savedPose = mLastFrame.GetPose();

    const vector<MapPoint*> savedMapPoints = mCurrentFrame.mvpMapPoints;
    const vector<bool> savedOutliers = mCurrentFrame.mvbOutlier;

    const auto clearAssociations = [this]() {
        fill(mCurrentFrame.mvpMapPoints.begin(),
             mCurrentFrame.mvpMapPoints.end(),
             static_cast<MapPoint*>(NULL));
        fill(mCurrentFrame.mvbOutlier.begin(),
             mCurrentFrame.mvbOutlier.end(), false);
    };

    const auto countInliers = [this]() {
        int count = 0;
        for(int i = 0; i < mCurrentFrame.N; ++i)
        {
            if(i < static_cast<int>(mCurrentFrame.mvpMapPoints.size()) &&
               mCurrentFrame.mvpMapPoints[i] &&
               i < static_cast<int>(mCurrentFrame.mvbOutlier.size()) &&
               !mCurrentFrame.mvbOutlier[i] &&
               mCurrentFrame.mvpMapPoints[i]->Observations() > 0)
                ++count;
        }
        return count;
    };

    const auto restorePrediction = [&]() {
        if(hadPose || mLastFrame.isSet())
            mCurrentFrame.SetPose(savedPose);
        mCurrentFrame.mvpMapPoints = savedMapPoints;
        mCurrentFrame.mvbOutlier = savedOutliers;
    };

    if(referenceDue)
    {
        mnLastVisualRecoveryAttemptFrameId = frameId;
        if(mpReferenceKF && !mpReferenceKF->isBad())
        {
            clearAssociations();
            if(TrackReferenceKeyFrame())
            {
                const int inliers = countInliers();
                if(inliers >= minimumInliers)
                {
                    // Give the corrected visual pose a short interval before
                    // inertial propagation is trusted again.
                    mnLastRelocFrameId = mCurrentFrame.mnId;
                    mCurrentFrame.mpReferenceKF = mpReferenceKF;
                    mbRgbdRecoveryActive = false;
                    mRgbdRecoveryStartTimestamp = -1.0;
                    mnRgbdRecoveryConsecutiveFrames = 0;
                    mnLastRgbdRecoveryKeyFrameId = -1;
                    ResetRgbdRecoveryMotionState();
                    mRgbdTrustedPose = mCurrentFrame.GetPose();
                    mbRgbdTrustedPoseValid = true;
                    std::cout << "[Tracking] visual recovery via reference KF: "
                              << "inliers=" << inliers << std::endl;
                    return true;
                }
            }
        }
    }

    if(relocalizationDue)
    {
        mnLastRelocalizationAttemptFrameId = frameId;
        clearAssociations();
        if(Relocalization())
        {
            const int inliers = countInliers();
            if(inliers >= minimumInliers)
            {
                mbRgbdRecoveryActive = false;
                mRgbdRecoveryStartTimestamp = -1.0;
                mnRgbdRecoveryConsecutiveFrames = 0;
                mnLastRgbdRecoveryKeyFrameId = -1;
                ResetRgbdRecoveryMotionState();
                mRgbdTrustedPose = mCurrentFrame.GetPose();
                mbRgbdTrustedPoseValid = true;
                std::cout << "[Tracking] visual recovery via relocalization: "
                          << "inliers=" << inliers << std::endl;
                return true;
            }
        }
    }

    restorePrediction();
    return false;
}

void Tracking::ResetRgbdRecoveryMotionState()
{
    mbRgbdImuPredictionValid = false;
    mRgbdImuPredictedPose = Eigen::Matrix4f::Identity();
    mbRgbdRecoveryMotionValid = false;
    mRgbdRecoveryLastRelative = Eigen::Matrix4f::Identity();
    mqRgbdRecoveryTranslationNorms.clear();
    mqRgbdRecoveryMedianResiduals.clear();
    mqRgbdRecoveryP90Residuals.clear();
    mqRgbdRecoveryConsistencyRatios.clear();
    mnRgbdRecoveryAcceptedMotions = 0;
    mRgbdRecoveryLastMedianResidual = 0.0f;
    mRgbdRecoveryLastP90Residual = 0.0f;
    mRgbdRecoveryLastConsistencyRatio = 0.0f;
}

bool Tracking::TryImuRgbdRecoveryBridge()
{
    if(!TrackingEnvFlag("ROOM_MAPPING_RGBD_IMU_BRIDGE", true) ||
       mSensor != System::IMU_RGBD || !mbRgbdRecoveryActive ||
       !mCurrentFrame.isSet() || !mLastFrame.isSet() ||
       mRgbdRecoveryStartTimestamp < 0.0)
        return false;

    const double maximumDuration = TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_IMU_BRIDGE_MAX_DURATION", 20.0, 1.0, 120.0);
    const double elapsed = mCurrentFrame.mTimeStamp -
        mRgbdRecoveryStartTimestamp;
    if(!std::isfinite(elapsed) || elapsed < 0.0 ||
       elapsed > maximumDuration)
        return false;

    const double maximumGap = TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_IMU_BRIDGE_MAX_GAP", 0.50, 0.05, 3.0);
    const double gap = mCurrentFrame.mTimeStamp - mLastFrame.mTimeStamp;
    if(!std::isfinite(gap) || gap <= 0.0 || gap > maximumGap)
        return false;

    const float maximumTranslation = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_IMU_BRIDGE_MAX_TRANSLATION", 0.60,
        0.05, 5.0));
    const float maximumRotation = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_IMU_BRIDGE_MAX_ROTATION_DEG", 12.0,
        1.0, 60.0));
    const Eigen::Matrix4f lastPose = mLastFrame.GetPose().matrix();
    const Eigen::Matrix4f currentPose = mCurrentFrame.GetPose().matrix();
    const Eigen::Matrix4f relative = currentPose * lastPose.inverse();
    const float translation = relative.block<3, 1>(0, 3).norm();
    const float rotation = TrackingRotationDegrees(relative);
    if(!TrackingIsRigidTransform(currentPose) ||
       !TrackingIsRigidTransform(relative) ||
       !std::isfinite(translation) || translation > maximumTranslation ||
       !std::isfinite(rotation) || rotation > maximumRotation)
        return false;

    // An IMU bridge is a pose continuity aid only.  In particular, stale
    // visual associations must not make the caller treat it as map evidence.
    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(), static_cast<MapPoint*>(NULL));
    fill(mCurrentFrame.mvbOutlier.begin(),
         mCurrentFrame.mvbOutlier.end(), false);
    mCurrentFrame.mpReferenceKF = mpReferenceKF;
    mbRgbdRecoveryFrame = true;

    if(mCurrentFrame.mnId % 30 == 0)
    {
        std::cout << "[Tracking] IMU RGB-D recovery bridge accepted: frame="
                  << mCurrentFrame.mnId << " elapsed=" << elapsed
                  << " dt=" << gap << " motion=" << translation
                  << "m/" << rotation << "deg" << std::endl;
    }
    return true;
}

bool Tracking::CreateRgbdRecoveryKeyFrame()
{
    if(!TrackingEnvFlag("ROOM_MAPPING_RGBD_RECOVERY_KEYFRAMES", true) ||
       !mbRgbdRecoveryFrame || !mbRgbdRecoveryActive ||
       !mCurrentFrame.isSet())
        return false;

    const int minimumFrames = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_KEYFRAME_MIN_FRAMES", 6, 1, 1000);
    const int interval = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_KEYFRAME_INTERVAL", 6, 1, 1000);
    const int maximumKeyframes = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_KEYFRAME_MAX", 0, 0, 100000);

    if(mnRgbdRecoveryConsecutiveFrames < minimumFrames)
        return false;
    if(maximumKeyframes > 0 &&
       mnRgbdRecoveryKeyframes >= maximumKeyframes)
        return false;

    const long long frameId = static_cast<long long>(mCurrentFrame.mnId);
    if(mnLastRgbdRecoveryKeyFrameId >= 0 &&
       frameId - mnLastRgbdRecoveryKeyFrameId < interval)
        return false;

    Map* map = mpAtlas->GetCurrentMap();
    if(!map || !mpReferenceKF || mpReferenceKF->isBad())
        return false;

    KeyFrame* keyframe = new KeyFrame(
        mCurrentFrame, map, mpKeyFrameDB);
    keyframe->mbRgbdRecoveryKeyFrame = true;

    // This keyframe is consumed only by RgbdDenseMapper.  Do not let copied
    // visual associations become fake observations in the sparse map.
    const std::vector<MapPoint*> matches =
        keyframe->GetMapPointMatches();
    for(size_t index = 0; index < matches.size(); ++index)
    {
        if(matches[index])
            keyframe->EraseMapPointMatch(static_cast<int>(index));
    }

    // Keep this object outside the normal temporal and IMU chains.  Local
    // mapping and inertial optimization must never consume this auxiliary KF.
    keyframe->bImu = false;
    keyframe->mpImuPreintegrated = nullptr;
    keyframe->mPrevKF = nullptr;
    keyframe->mNextKF = nullptr;
    keyframe->SetPose(mCurrentFrame.GetPose());
    keyframe->SetNewBias(mCurrentFrame.mImuBias);

    mpAtlas->AddKeyFrame(keyframe);

    ++mnRgbdRecoveryKeyframes;
    mnLastRgbdRecoveryKeyFrameId = frameId;

    // A committed auxiliary KF proves that the recovery session is still
    // usable, so its duration is measured from the latest stable anchor.
    mRgbdRecoveryStartTimestamp = mCurrentFrame.mTimeStamp;

    if(mnRgbdRecoveryKeyframes <= 3 ||
       mnRgbdRecoveryKeyframes % 10 == 0)
    {
        std::cout << "[Tracking] RGB-D recovery keyframe stored: frame="
                  << frameId << " total="
                  << mnRgbdRecoveryKeyframes << std::endl;
    }
    return true;
}

bool Tracking::TryRgbdRecoveryVisualResume()
{
    if(!TrackingEnvFlag("ROOM_MAPPING_RGBD_RECOVERY_VISUAL_RESUME", true) ||
       (mSensor != System::RGBD && mSensor != System::IMU_RGBD) ||
       !mbRgbdRecoveryActive || !mbRgbdRecoveryFrame ||
       !mCurrentFrame.isSet())
        return false;

    const int minimumFrames = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MIN_FRAMES", 8, 2, 100);
    const int attemptInterval = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_INTERVAL", 6, 1, 100);
    const bool verboseResume = TrackingEnvFlag(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_VERBOSE", false);
    const long long frameId = static_cast<long long>(mCurrentFrame.mnId);
    if(mnRgbdRecoveryConsecutiveFrames < minimumFrames ||
       (mnLastRgbdVisualResumeAttemptFrameId >= 0 &&
        frameId - mnLastRgbdVisualResumeAttemptFrameId < attemptInterval))
        return false;

    mnLastRgbdVisualResumeAttemptFrameId = frameId;

    const float minimumConsistency = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MIN_CONSISTENCY", 0.60,
        0.05, 1.0));
    const float maximumMedianResidual = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MAX_MEDIAN_RESIDUAL", 0.08,
        0.005, 1.0));
    const float maximumP90Residual = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MAX_P90_RESIDUAL", 0.20,
        0.01, 2.0));
    const int availableQuality = static_cast<int>(std::min(
        mqRgbdRecoveryMedianResiduals.size(),
        std::min(mqRgbdRecoveryP90Residuals.size(),
                 mqRgbdRecoveryConsistencyRatios.size())));
    const int qualityWindow = std::min(minimumFrames, availableQuality);

    // Require the whole recent window to be geometrically healthy.  This is
    // deliberately independent of the number of ORB matches: the latter is
    // exactly what is missing during the interval this function addresses.
    if(qualityWindow < 2)
    {
        if(verboseResume)
            std::cout << "[Tracking] RGB-D visual resume deferred: frame="
                      << frameId << " quality_window=" << qualityWindow
                      << " need_at_least=2" << std::endl;
        return false;
    }
    auto medianBegin = mqRgbdRecoveryMedianResiduals.end() - qualityWindow;
    auto p90Begin = mqRgbdRecoveryP90Residuals.end() - qualityWindow;
    auto consistencyBegin = mqRgbdRecoveryConsistencyRatios.end() - qualityWindow;
    int failedQualityIndex = -1;
    for(int index = 0; index < qualityWindow; ++index)
    {
        const float median = *(medianBegin + index);
        const float p90 = *(p90Begin + index);
        const float consistency = *(consistencyBegin + index);
        if(!std::isfinite(median) || !std::isfinite(p90) ||
           !std::isfinite(consistency) ||
           median > maximumMedianResidual ||
           p90 > maximumP90Residual || consistency < minimumConsistency)
        {
            failedQualityIndex = index;
            break;
        }
    }
    if(failedQualityIndex >= 0)
    {
        if(verboseResume)
        {
            const float median = *(medianBegin + failedQualityIndex);
            const float p90 = *(p90Begin + failedQualityIndex);
            const float consistency = *(consistencyBegin + failedQualityIndex);
            std::cout << "[Tracking] RGB-D visual resume deferred: frame="
                      << frameId << " quality=" << median << "/" << p90
                      << "/" << consistency << " thresholds="
                      << maximumMedianResidual << "/" << maximumP90Residual
                      << "/" << minimumConsistency << std::endl;
        }
        return false;
    }

    const int minimumCandidates = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MIN_CANDIDATES", 25, 5, 2000);
    const int minimumInliers = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MIN_INLIERS", 20, 5, 2000);
    const float minimumInlierRatio = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MIN_INLIER_RATIO", 0.45,
        0.05, 1.0));
    const float maximumPoseCorrection = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MAX_POSE_CORRECTION", 0.50,
        0.05, 5.0));
    const float maximumPoseRotation = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MAX_POSE_ROTATION_DEG", 10.0,
        1.0, 90.0));
    const int maximumMapPoints = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_RESUME_MAX_MAP_POINTS", 120000,
        1000, 1000000);

    const Sophus::SE3f savedPose = mCurrentFrame.GetPose();
    const std::vector<MapPoint*> savedMapPoints =
        mCurrentFrame.mvpMapPoints;
    const std::vector<bool> savedOutliers = mCurrentFrame.mvbOutlier;
    KeyFrame* const savedReference = mCurrentFrame.mpReferenceKF;
    const int savedMatchesInliers = mnMatchesInliers;
    const std::vector<KeyFrame*> savedLocalKeyFrames = mvpLocalKeyFrames;
    const std::vector<MapPoint*> savedLocalMapPoints = mvpLocalMapPoints;

    const auto restore = [&]() {
        mCurrentFrame.SetPose(savedPose);
        mCurrentFrame.mvpMapPoints = savedMapPoints;
        mCurrentFrame.mvbOutlier = savedOutliers;
        mCurrentFrame.mpReferenceKF = savedReference;
        mnMatchesInliers = savedMatchesInliers;
        mvpLocalKeyFrames = savedLocalKeyFrames;
        mvpLocalMapPoints = savedLocalMapPoints;
    };

    Map* currentMap = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!currentMap)
        return false;

    // During a depth-only bridge there are no current-frame MapPoint
    // associations, so the normal covisibility-based local-map selection can
    // return an empty set.  Use the active sparse map as the recovery search
    // pool; the frustum, scale-invariance and descriptor checks below still
    // reject points that cannot explain this frame.
    const std::vector<MapPoint*> allMapPoints =
        currentMap->GetAllMapPoints();
    mvpLocalMapPoints.clear();
    mvpLocalMapPoints.reserve(std::min(
        allMapPoints.size(), static_cast<size_t>(maximumMapPoints)));
    for(MapPoint* mapPoint : allMapPoints)
    {
        if(!mapPoint || mapPoint->isBad() || mapPoint->Observations() < 1 ||
           !mapPoint->GetWorldPos().allFinite())
            continue;
        mvpLocalMapPoints.push_back(mapPoint);
        if(static_cast<int>(mvpLocalMapPoints.size()) >= maximumMapPoints)
            break;
    }

    if(mvpLocalMapPoints.empty())
    {
        restore();
        return false;
    }

    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(), static_cast<MapPoint*>(NULL));
    fill(mCurrentFrame.mvbOutlier.begin(),
         mCurrentFrame.mvbOutlier.end(), false);
    mpAtlas->SetReferenceMapPoints(mvpLocalMapPoints);
    SearchLocalPoints();

    const auto countAssociations = [&](const bool inliersOnly) {
        int count = 0;
        for(size_t index = 0; index < mCurrentFrame.mvpMapPoints.size();
            ++index)
        {
            MapPoint* mapPoint = mCurrentFrame.mvpMapPoints[index];
            if(!mapPoint || mapPoint->isBad() || mapPoint->Observations() < 1)
                continue;
            if(inliersOnly &&
               (index >= mCurrentFrame.mvbOutlier.size() ||
                mCurrentFrame.mvbOutlier[index]))
                continue;
            ++count;
        }
        return count;
    };

    const int candidateCount = countAssociations(false);
    if(candidateCount < minimumCandidates)
    {
        if(verboseResume || frameId % 30 == 0)
            std::cout << "[Tracking] RGB-D visual resume: candidates="
                      << candidateCount << " (need " << minimumCandidates
                      << ")" << std::endl;
        restore();
        return false;
    }

    int optimizerInliers = 0;
    try
    {
        // Use a pure visual pose solve here.  An inertial optimizer may still
        // reference the pre-recovery temporal chain, whereas the purpose of
        // this gate is to validate the depth-seeded pose against map points.
        optimizerInliers = Optimizer::PoseOptimization(&mCurrentFrame);
    }
    catch(const std::exception& exception)
    {
        if(verboseResume || frameId % 30 == 0)
            std::cerr << "[Tracking] RGB-D visual resume exception: "
                      << exception.what() << std::endl;
        restore();
        return false;
    }

    const int inlierCount = countAssociations(true);
    const Eigen::Matrix4f optimizedPose = mCurrentFrame.GetPose().matrix();
    const Eigen::Matrix4f depthSeed = savedPose.matrix();
    const bool poseFinite = TrackingIsRigidTransform(optimizedPose) &&
        TrackingIsRigidTransform(depthSeed);
    Eigen::Matrix4f poseCorrection = Eigen::Matrix4f::Constant(
        std::numeric_limits<float>::quiet_NaN());
    if(poseFinite)
        poseCorrection = optimizedPose * depthSeed.inverse();
    const float correctionTranslation =
        poseCorrection.block<3, 1>(0, 3).norm();
    const float correctionRotation = TrackingRotationDegrees(poseCorrection);
    const float inlierRatio = static_cast<float>(inlierCount) /
        static_cast<float>(std::max(1, candidateCount));
    const bool accepted = optimizerInliers >= minimumInliers &&
        inlierCount >= minimumInliers &&
        inlierRatio >= minimumInlierRatio &&
        std::isfinite(correctionTranslation) &&
        correctionTranslation <= maximumPoseCorrection &&
        std::isfinite(correctionRotation) &&
        correctionRotation <= maximumPoseRotation &&
        poseFinite && TrackingIsRigidTransform(poseCorrection);

    if(!accepted)
    {
        if(verboseResume || frameId % 30 == 0)
            std::cout << "[Tracking] RGB-D visual resume rejected: "
                      << "candidates=" << candidateCount
                      << " optimizer_inliers=" << optimizerInliers
                      << " inliers=" << inlierCount
                      << " ratio=" << inlierRatio
                      << " correction=" << correctionTranslation << "m/"
                      << correctionRotation << "deg" << std::endl;
        restore();
        return false;
    }

    for(size_t index = 0; index < mCurrentFrame.mvpMapPoints.size();
        ++index)
    {
        if(index < mCurrentFrame.mvbOutlier.size() &&
           mCurrentFrame.mvbOutlier[index])
            mCurrentFrame.mvpMapPoints[index] =
                static_cast<MapPoint*>(NULL);
    }
    mnMatchesInliers = inlierCount;
    mpLocalMapper->mnMatchesInliers = mnMatchesInliers;
    mbVO = false;
    if(mpReferenceKF && !mpReferenceKF->isBad())
        mCurrentFrame.mpReferenceKF = mpReferenceKF;

    std::cout << "[Tracking] RGB-D visual resume accepted: frame="
              << frameId << " candidates=" << candidateCount
              << " inliers=" << inlierCount
              << " ratio=" << inlierRatio
              << " correction=" << correctionTranslation << "m/"
              << correctionRotation << "deg" << std::endl;
    return true;
}

bool Tracking::TryRgbdGeometricRecovery()
{
    if(!TrackingEnvFlag("ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY", true) ||
       (mSensor != System::RGBD && mSensor != System::IMU_RGBD))
        return false;

    if(!mLastFrame.isSet() || mLastDepthImage.empty() ||
       mCurrentDepthImage.empty() ||
       mLastDepthImage.size() != mCurrentDepthImage.size() ||
       mLastDepthImage.type() != CV_32FC1 ||
       mCurrentDepthImage.type() != CV_32FC1)
        return false;

    const double deltaTime = mCurrentFrame.mTimeStamp -
        mLastFrame.mTimeStamp;
    const double maximumGap = TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_GAP", 0.60, 0.05, 3.0);
    if(!std::isfinite(deltaTime) || deltaTime <= 0.0 ||
       deltaTime > maximumGap)
        return false;

    const double maximumRecoveryDuration = TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_DURATION", 120.0,
        2.0, 300.0);
    if(mbRgbdRecoveryActive && mRgbdRecoveryStartTimestamp >= 0.0 &&
       mCurrentFrame.mTimeStamp - mRgbdRecoveryStartTimestamp >
           maximumRecoveryDuration)
    {
        if(mCurrentFrame.mnId % 30 == 0)
            std::cout << "[Tracking] RGB-D geometric recovery duration limit "
                      << "reached" << std::endl;
        return false;
    }

    const float minimumDepth = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MIN_DEPTH", 0.20, 0.05, 5.0));
    const float maximumDepth = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_DEPTH", 15.0, 1.0, 50.0));
    const float maximumDepthDifference = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_DEPTH_DIFF", 0.20,
        0.01, 2.0));
    const float maximumResidual = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_RESIDUAL", 0.10,
        0.01, 1.0));
    const float relativeResidual = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_RELATIVE_RESIDUAL", 0.025,
        0.001, 0.25));
    const float minimumConsistentRatio = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MIN_CONSISTENCY", 0.45,
        0.05, 1.0));
    const float minimumProjectedRatio = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MIN_PROJECTED_RATIO", 0.25,
        0.05, 1.0));
    const float maximumP90Residual = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_P90", 0.22, 0.02, 2.0));
    const int minimumSourcePoints = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MIN_SOURCE_POINTS", 250,
        30, 20000);
    const int minimumProjectedPoints = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MIN_PROJECTED_POINTS", 120,
        20, 20000);
    const int odometryMaxDimension = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_DIMENSION", 640,
        160, 2000);
    const float maxPointsPart = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_POINTS_PART", 0.20,
        0.01, 1.0));
    const float maximumRotation = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_ROTATION_DEG", 12.0,
        1.0, 60.0));
    const float maximumTranslation = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_TRANSLATION", 0.60,
        0.05, 5.0));
    const float maximumPriorDisplacement = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_PRIOR_DISCREPANCY", 0.45,
        0.05, 5.0));
    const float maximumPriorRotation = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_MAX_PRIOR_ROTATION_DEG", 12.0,
        1.0, 90.0));
    const bool enableFusion = TrackingEnvFlag(
        "ROOM_MAPPING_RGBD_RECOVERY_FUSION", true);
    const float recoveryPriorWeight = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_PRIOR_WEIGHT", 0.55, 0.0, 0.95));
    const float imuRotationWeight = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_IMU_ROTATION_WEIGHT", 0.70,
        0.0, 0.98));
    const float temporalOutlierRatio = static_cast<float>(TrackingEnvDouble(
        "ROOM_MAPPING_RGBD_RECOVERY_TEMPORAL_OUTLIER_RATIO", 1.80,
        1.05, 10.0));
    const float temporalOutlierTranslation = static_cast<float>(
        TrackingEnvDouble(
            "ROOM_MAPPING_RGBD_RECOVERY_TEMPORAL_OUTLIER_TRANSLATION", 0.12,
            0.01, 5.0));
    const float temporalOutlierRotation = static_cast<float>(
        TrackingEnvDouble(
            "ROOM_MAPPING_RGBD_RECOVERY_TEMPORAL_OUTLIER_ROTATION_DEG", 8.0,
            1.0, 90.0));
    const int temporalWarmup = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_RECOVERY_TEMPORAL_WARMUP", 3, 1, 100);
    const int sampleStep = TrackingEnvInt(
        "ROOM_MAPPING_RGBD_GEOMETRIC_RECOVERY_CHECK_STEP", 8, 2, 64);

    cv::Mat sourceDepth = mLastDepthImage;
    cv::Mat targetDepth = mCurrentDepthImage;
    cv::Mat cameraMatrix = mK.clone();
    if(cameraMatrix.empty() || cameraMatrix.type() != CV_32FC1 ||
       cameraMatrix.rows != 3 || cameraMatrix.cols != 3)
        return false;

    // Depth ICP is run at a bounded resolution.  This keeps recovery cheap
    // enough to invoke on consecutive lost frames while preserving the
    // metric camera model by scaling the intrinsics with the images.
    const int largestDimension = std::max(sourceDepth.cols,
                                          sourceDepth.rows);
    if(largestDimension > odometryMaxDimension)
    {
        const float scale = static_cast<float>(odometryMaxDimension) /
            static_cast<float>(largestDimension);
        const cv::Size reducedSize(
            std::max(1, static_cast<int>(std::lround(
                sourceDepth.cols * scale))),
            std::max(1, static_cast<int>(std::lround(
                sourceDepth.rows * scale))));
        cv::resize(sourceDepth, sourceDepth, reducedSize, 0.0, 0.0,
                   cv::INTER_NEAREST);
        cv::resize(targetDepth, targetDepth, reducedSize, 0.0, 0.0,
                   cv::INTER_NEAREST);
        cameraMatrix.at<float>(0, 0) *= scale;
        cameraMatrix.at<float>(1, 1) *= scale;
        cameraMatrix.at<float>(0, 2) *= scale;
        cameraMatrix.at<float>(1, 2) *= scale;
    }

    cv::patchNaNs(sourceDepth, 0.0);
    cv::patchNaNs(targetDepth, 0.0);
    cv::Mat sourceMask, targetMask;
    cv::inRange(sourceDepth, cv::Scalar(minimumDepth),
                cv::Scalar(maximumDepth), sourceMask);
    cv::inRange(targetDepth, cv::Scalar(minimumDepth),
                cv::Scalar(maximumDepth), targetMask);

    const Eigen::Matrix4f lastPose = mLastFrame.GetPose().matrix();
    if(!TrackingIsRigidTransform(lastPose))
        return false;

    // Build the prior from state that predates the failed visual update.  In
    // particular, mCurrentFrame.GetPose() is intentionally not consulted
    // here: TrackReferenceKeyFrame()/TrackLocalMap() may leave a numerically
    // valid but geometrically wrong pose after returning false.
    Eigen::Matrix4f translationPrior = Eigen::Matrix4f::Identity();
    bool hasTranslationPrior = false;
    const char* priorSource = "none";
    if(mbRgbdRecoveryMotionValid &&
       TrackingIsRigidTransform(mRgbdRecoveryLastRelative))
    {
        translationPrior = mRgbdRecoveryLastRelative;
        hasTranslationPrior = true;
        priorSource = "recovery";
    }
    else if(mbVelocity && TrackingIsRigidTransform(mVelocity.matrix()))
    {
        translationPrior = mVelocity.matrix();
        hasTranslationPrior = true;
        priorSource = "motion";
    }
    else if(mbRgbdImuPredictionValid &&
            TrackingIsRigidTransform(mRgbdImuPredictedPose))
    {
        translationPrior = mRgbdImuPredictedPose * lastPose.inverse();
        hasTranslationPrior = TrackingIsRigidTransform(translationPrior);
        if(hasTranslationPrior)
            priorSource = "imu";
    }

    Eigen::Matrix3f imuRotationPrior = Eigen::Matrix3f::Identity();
    bool hasImuRotationPrior = false;
    if(mbRgbdImuPredictionValid &&
       TrackingIsRigidTransform(mRgbdImuPredictedPose))
    {
        const Eigen::Matrix4f predictedRelative =
            mRgbdImuPredictedPose * lastPose.inverse();
        if(TrackingIsRigidTransform(predictedRelative))
        {
            imuRotationPrior = predictedRelative.block<3, 3>(0, 0);
            hasImuRotationPrior = true;
            if(std::string(priorSource) == "none")
                priorSource = "imu";
        }
    }

    // Before inertial initialization there is no metric IMU translation,
    // but the integrated gyro still gives a useful short-term orientation
    // constraint.  Convert the body-frame delta back to the camera frame.
    if(!hasImuRotationPrior && mSensor == System::IMU_RGBD &&
       mCurrentFrame.mpImuPreintegratedFrame && mLastFrame.isSet())
    {
        try
        {
            const Eigen::Matrix3f deltaBody =
                mCurrentFrame.mpImuPreintegratedFrame->GetDeltaRotation(
                    mLastFrame.mImuBias);
            const Eigen::Matrix3f Rcb =
                mLastFrame.mImuCalib.mTcb.rotationMatrix();
            const Eigen::Matrix3f Rbc =
                mLastFrame.mImuCalib.mTbc.rotationMatrix();
            imuRotationPrior = Rcb * deltaBody.transpose() * Rbc;
            Eigen::Matrix4f rotationOnly = Eigen::Matrix4f::Identity();
            rotationOnly.block<3, 3>(0, 0) = imuRotationPrior;
            hasImuRotationPrior =
                TrackingOrthonormalizeTransform(rotationOnly);
            if(hasImuRotationPrior)
            {
                imuRotationPrior = rotationOnly.block<3, 3>(0, 0);
                if(std::string(priorSource) == "none")
                    priorSource = "gyro";
            }
        }
        catch(const std::exception& exception)
        {
            if(mCurrentFrame.mnId % 30 == 0)
                std::cerr << "[Tracking] RGB-D gyro prior unavailable: "
                          << exception.what() << std::endl;
        }
    }

    Eigen::Matrix4f priorRelative = translationPrior;
    if(hasImuRotationPrior)
        priorRelative.block<3, 3>(0, 0) = imuRotationPrior;
    bool hasPrior = hasTranslationPrior || hasImuRotationPrior;
    if(hasPrior)
        hasPrior = TrackingOrthonormalizeTransform(priorRelative);

    cv::Mat initialRt = hasPrior
        ? TrackingEigenToCv(priorRelative) : cv::Mat();
    cv::Mat estimatedRt;
    bool computed = false;
    try
    {
        const std::vector<int> iterations{10, 7, 5, 3};
        cv::Ptr<cv::rgbd::ICPOdometry> odometry =
            cv::rgbd::ICPOdometry::create(
                cameraMatrix, minimumDepth, maximumDepth,
                maximumDepthDifference, maxPointsPart, iterations);
        odometry->setMaxTranslation(maximumTranslation);
        odometry->setMaxRotation(maximumRotation);
        computed = odometry->compute(
            cv::Mat(), sourceDepth, sourceMask,
            cv::Mat(), targetDepth, targetMask,
            estimatedRt, initialRt);
    }
    catch(const cv::Exception& exception)
    {
        if(mCurrentFrame.mnId % 30 == 0)
            std::cerr << "[Tracking] RGB-D geometric recovery exception: "
                      << exception.what() << std::endl;
        return false;
    }
    catch(const std::exception& exception)
    {
        if(mCurrentFrame.mnId % 30 == 0)
            std::cerr << "[Tracking] RGB-D geometric recovery exception: "
                      << exception.what() << std::endl;
        return false;
    }

    if(!computed)
    {
        if(mCurrentFrame.mnId % 30 == 0)
            std::cout << "[Tracking] RGB-D geometric recovery rejected by "
                      << "dense odometry" << std::endl;
        return false;
    }

    Eigen::Matrix4f relative = TrackingCvToEigen(estimatedRt);
    if(!TrackingOrthonormalizeTransform(relative)) return false;

    TrackingRgbdDepthAgreement agreement =
        EvaluateTrackingRgbdMotion(
            sourceDepth, targetDepth, relative, cameraMatrix,
            minimumDepth, maximumDepth, maximumResidual,
            relativeResidual, sampleStep);

    // OpenCV documents source-to-destination output.  Evaluating the inverse
    // as well costs little and prevents a convention mismatch from turning a
    // valid depth track into a backwards trajectory.  When a motion prior is
    // available, prefer the convention that is also temporally plausible.
    Eigen::Matrix4f inverseRelative = relative.inverse();
    TrackingRgbdDepthAgreement inverseAgreement =
        EvaluateTrackingRgbdMotion(
            sourceDepth, targetDepth, inverseRelative, cameraMatrix,
            minimumDepth, maximumDepth, maximumResidual,
            relativeResidual, sampleStep);
    const auto agreementScore = [](const TrackingRgbdDepthAgreement& value) {
        if(value.projected_valid <= 0)
            return -std::numeric_limits<float>::infinity();
        const float ratio = static_cast<float>(value.consistent) /
            static_cast<float>(value.projected_valid);
        const float median = TrackingQuantile(value.residuals, 0.50f);
        return ratio - (std::isfinite(median) ? 0.25f * median : 1.0f);
    };
    const auto priorAwareScore = [&](const Eigen::Matrix4f& candidate,
                                     const TrackingRgbdDepthAgreement& value) {
        float score = agreementScore(value);
        if(hasPrior && std::isfinite(score))
        {
            const float displacement =
                TrackingTransformTranslationDifference(candidate, priorRelative);
            const float rotationDifference =
                TrackingTransformRotationDifferenceDegrees(candidate, priorRelative);
            score -= 0.10f * std::min(1.0f,
                displacement / std::max(0.05f, maximumPriorDisplacement));
            score -= 0.05f * std::min(1.0f,
                rotationDifference / std::max(1.0f, maximumPriorRotation));
        }
        return score;
    };
    if(priorAwareScore(inverseRelative, inverseAgreement) >
       priorAwareScore(relative, agreement) + 0.02f)
    {
        relative = inverseRelative;
        agreement = inverseAgreement;
    }

    const float rawTranslation = relative.block<3, 1>(0, 3).norm();
    const float rawRotation = TrackingRotationDegrees(relative);

    // A repeated warehouse structure can produce two locally valid ICP
    // solutions with different step lengths.  Use a short robust history to
    // suppress that ambiguity before fusing the current estimate with the
    // motion prior.  The direction is retained unless it disagrees strongly
    // with the previous accepted increment, in which case the previous
    // direction is the safer continuation.
    float robustTranslation = std::numeric_limits<float>::infinity();
    if(static_cast<int>(mqRgbdRecoveryTranslationNorms.size()) >=
       temporalWarmup)
    {
        const std::vector<float> history(
            mqRgbdRecoveryTranslationNorms.begin(),
            mqRgbdRecoveryTranslationNorms.end());
        robustTranslation = TrackingQuantile(history, 0.50f);
    }

    const float priorTranslation = hasTranslationPrior
        ? translationPrior.block<3, 1>(0, 3).norm() : 0.0f;
    const float temporalReference = std::isfinite(robustTranslation)
        ? robustTranslation : priorTranslation;
    bool temporalOutlier = false;
    if(hasTranslationPrior && std::isfinite(rawTranslation) &&
       std::isfinite(temporalReference) && temporalReference > 0.02f &&
       rawTranslation > 0.005f)
    {
        const float ratio = std::max(
            rawTranslation / temporalReference,
            temporalReference / rawTranslation);
        temporalOutlier = ratio >= temporalOutlierRatio ||
            std::abs(rawTranslation - temporalReference) >=
                temporalOutlierTranslation;
    }
    if(hasPrior)
    {
        const float priorRotationDifference =
            TrackingTransformRotationDifferenceDegrees(relative, priorRelative);
        if(std::isfinite(priorRotationDifference) &&
           priorRotationDifference >= temporalOutlierRotation &&
           mnRgbdRecoveryAcceptedMotions >= temporalWarmup)
            temporalOutlier = true;
    }

    Eigen::Matrix4f stabilizedRaw = relative;
    if(temporalOutlier && std::isfinite(robustTranslation) &&
       robustTranslation > 0.005f && rawTranslation > 0.005f)
    {
        Eigen::Vector3f direction = relative.block<3, 1>(0, 3) /
            rawTranslation;
        const Eigen::Vector3f priorVector = hasTranslationPrior
            ? translationPrior.block<3, 1>(0, 3).eval()
            : Eigen::Vector3f::Zero();
        if(priorVector.norm() > 0.005f && direction.dot(
                priorVector.normalized()) < 0.35f)
            direction = priorVector.normalized();
        stabilizedRaw.block<3, 1>(0, 3) = direction * robustTranslation;
    }

    Eigen::Matrix4f fusedRelative = stabilizedRaw;
    float appliedPriorWeight = 0.0f;
    if(enableFusion && hasTranslationPrior)
    {
        appliedPriorWeight = recoveryPriorWeight;
        if(mnRgbdRecoveryAcceptedMotions < temporalWarmup)
            appliedPriorWeight *= 0.65f;
        if(temporalOutlier)
            appliedPriorWeight = std::max(appliedPriorWeight, 0.82f);
        fusedRelative = TrackingInterpolateTransform(
            priorRelative, stabilizedRaw, 1.0f - appliedPriorWeight);
    }

    // Gyro orientation remains useful even when inertial scale/gravity have
    // not been initialized.  Apply it independently of translation so a bad
    // accelerometer prior cannot distort the metric RGB-D step.
    if(enableFusion && hasImuRotationPrior &&
       TrackingIsRigidTransform(fusedRelative))
    {
        Eigen::Matrix4f gyroReference = fusedRelative;
        gyroReference.block<3, 3>(0, 0) = imuRotationPrior;
        const Eigen::Matrix4f rotationBlend = TrackingInterpolateTransform(
            gyroReference, fusedRelative, 1.0f - imuRotationWeight);
        if(TrackingIsRigidTransform(rotationBlend))
            fusedRelative.block<3, 3>(0, 0) =
                rotationBlend.block<3, 3>(0, 0);
    }
    if(!TrackingOrthonormalizeTransform(fusedRelative))
        return false;

    TrackingRgbdDepthAgreement fusedAgreement =
        EvaluateTrackingRgbdMotion(
            sourceDepth, targetDepth, fusedRelative, cameraMatrix,
            minimumDepth, maximumDepth, maximumResidual,
            relativeResidual, sampleStep);

    const auto passesGeometry = [&](const TrackingRgbdDepthAgreement& value) {
        const float projectedRatio = static_cast<float>(value.projected_valid) /
            static_cast<float>(std::max(1, value.source_valid));
        const float consistentRatio = static_cast<float>(value.consistent) /
            static_cast<float>(std::max(1, value.projected_valid));
        const float median = TrackingQuantile(value.residuals, 0.50f);
        const float p90 = TrackingQuantile(value.residuals, 0.90f);
        return value.source_valid >= minimumSourcePoints &&
            value.projected_valid >= minimumProjectedPoints &&
            projectedRatio >= minimumProjectedRatio &&
            consistentRatio >= minimumConsistentRatio &&
            std::isfinite(median) && median <= maximumResidual &&
            std::isfinite(p90) && p90 <= maximumP90Residual;
    };

    // If the prior has little weight and the blended estimate fails only
    // because of a sparse/invalid depth sample, preserve the geometrically
    // supported ICP result.  Strong temporal outliers never receive this
    // fallback.
    const bool rawGeometryOK = passesGeometry(agreement);
    const bool fusedGeometryOK = passesGeometry(fusedAgreement);
    if(!fusedGeometryOK && rawGeometryOK && !temporalOutlier &&
       (!enableFusion || appliedPriorWeight < 0.50f))
    {
        fusedRelative = relative;
        fusedAgreement = agreement;
    }

    const float medianResidual = TrackingQuantile(
        fusedAgreement.residuals, 0.50f);
    const float p90Residual = TrackingQuantile(
        fusedAgreement.residuals, 0.90f);
    const float projectedRatio = static_cast<float>(
        fusedAgreement.projected_valid) /
        static_cast<float>(std::max(1, fusedAgreement.source_valid));
    const float consistentRatio = static_cast<float>(
        fusedAgreement.consistent) /
        static_cast<float>(std::max(1, fusedAgreement.projected_valid));
    const float translation = fusedRelative.block<3, 1>(0, 3).norm();
    const float rotation = TrackingRotationDegrees(fusedRelative);

    Eigen::Matrix4f candidatePose = fusedRelative * lastPose;
    if(!TrackingOrthonormalizeTransform(candidatePose))
        return false;
    const float priorDisplacement = hasPrior
        ? TrackingTransformTranslationDifference(fusedRelative, priorRelative)
        : 0.0f;
    const float priorRotation = hasPrior
        ? TrackingTransformRotationDifferenceDegrees(fusedRelative, priorRelative)
        : 0.0f;

    const bool enoughGeometry = passesGeometry(fusedAgreement);
    const bool boundedMotion = std::isfinite(translation) &&
        translation <= maximumTranslation && std::isfinite(rotation) &&
        rotation <= maximumRotation;
    const bool agreesWithPrior = !hasPrior ||
        (std::isfinite(priorDisplacement) &&
         priorDisplacement <= maximumPriorDisplacement &&
         std::isfinite(priorRotation) && priorRotation <= maximumPriorRotation);
    if(!enoughGeometry || !boundedMotion || !agreesWithPrior ||
       !TrackingIsRigidTransform(candidatePose))
    {
        if(mCurrentFrame.mnId % 30 == 0)
        {
            std::cout << "[Tracking] RGB-D geometric recovery rejected: "
                      << "prior=" << priorSource
                      << " raw_motion=" << rawTranslation << "m/"
                      << rawRotation << "deg"
                      << " fused_motion=" << translation << "m/"
                      << rotation << "deg"
                      << " valid=" << fusedAgreement.source_valid
                      << " projected=" << fusedAgreement.projected_valid
                      << " projected_ratio=" << projectedRatio
                      << " consistency=" << consistentRatio
                      << " median=" << medianResidual
                      << " p90=" << p90Residual
                      << " prior_delta=" << priorDisplacement << "m/"
                      << priorRotation << "deg"
                      << " temporal_outlier=" << (temporalOutlier ? 1 : 0)
                      << std::endl;
        }
        return false;
    }

    // Keep a short quality history for the later visual-resume gate.  A
    // single successful ICP iteration is not enough to justify returning to
    // map-supported tracking, especially in repetitive aisle geometry.
    mRgbdRecoveryLastMedianResidual = medianResidual;
    mRgbdRecoveryLastP90Residual = p90Residual;
    mRgbdRecoveryLastConsistencyRatio = consistentRatio;
    mqRgbdRecoveryMedianResiduals.push_back(medianResidual);
    mqRgbdRecoveryP90Residuals.push_back(p90Residual);
    mqRgbdRecoveryConsistencyRatios.push_back(consistentRatio);
    while(mqRgbdRecoveryMedianResiduals.size() > 9)
        mqRgbdRecoveryMedianResiduals.pop_front();
    while(mqRgbdRecoveryP90Residuals.size() > 9)
        mqRgbdRecoveryP90Residuals.pop_front();
    while(mqRgbdRecoveryConsistencyRatios.size() > 9)
        mqRgbdRecoveryConsistencyRatios.pop_front();

    // A recovered pose carries no map-point observations.  It is therefore a
    // temporary bridge only: local-map optimization and keyframe insertion
    // remain disabled until a later visual frame is accepted.
    mCurrentFrame.SetPose(TrackingEigenToSophus(candidatePose));
    fill(mCurrentFrame.mvpMapPoints.begin(),
         mCurrentFrame.mvpMapPoints.end(), static_cast<MapPoint*>(NULL));
    fill(mCurrentFrame.mvbOutlier.begin(),
         mCurrentFrame.mvbOutlier.end(), false);
    mCurrentFrame.mpReferenceKF = mpReferenceKF;
    mRgbdRecoveryLastRelative = fusedRelative;
    mbRgbdRecoveryMotionValid = true;
    ++mnRgbdRecoveryAcceptedMotions;
    mqRgbdRecoveryTranslationNorms.push_back(translation);
    while(mqRgbdRecoveryTranslationNorms.size() > 9)
        mqRgbdRecoveryTranslationNorms.pop_front();
    mRgbdTrustedPose = mCurrentFrame.GetPose();
    mbRgbdTrustedPoseValid = true;
    mbRgbdRecoveryFrame = true;
    mbRgbdRecoveryActive = true;
    if(mRgbdRecoveryStartTimestamp < 0.0)
        mRgbdRecoveryStartTimestamp = mCurrentFrame.mTimeStamp;

    std::cout << "[Tracking] RGB-D geometric recovery accepted: frame="
              << mCurrentFrame.mnId << " dt=" << deltaTime
              << " prior=" << priorSource
              << " raw_motion=" << rawTranslation << "m/"
              << rawRotation << "deg"
              << " fused_motion=" << translation << "m/"
              << rotation << "deg"
              << " valid=" << fusedAgreement.source_valid
              << " projected=" << fusedAgreement.projected_valid
              << " consistency=" << consistentRatio
              << " residual=" << medianResidual << "/" << p90Residual
              << " prior_delta=" << priorDisplacement << "m/"
              << priorRotation << "deg"
              << " temporal_outlier=" << (temporalOutlier ? 1 : 0)
              << std::endl;
    return true;
}

void Tracking::Reset(bool bLocMap)
{
    ResetOnlineMapVioState();
    mnLastRelativeInertialRecoveryFrameId = -1;
    mnLastFrameImuPriorFrameId = -1;
    mnLastFrameImuPriorMapId = std::numeric_limits<uint64_t>::max();
    mnLastFrameImuPriorMapRevision = std::numeric_limits<uint64_t>::max();
    mnGlobalPriorInitializationStreak = 0;
    mnLastGlobalPriorInitializationFrameId = -1;
    mbGlobalPriorInitializationWaitingThisFrame = false;
    mPersistentGlobalMapPoints.clear();
    mpPersistentGlobalMap = nullptr;
    InvalidatePersistentMapPoseState(true);
    ClearGlobalPosePrior();
    ClearRelativeMapConstraints();
    mbCurrentGlobalPosePrior = false;
    mbExternalPosePriorSeen = false;
    mCurrentDepthImage.release();
    mLastDepthImage.release();
    ResetRgbdRecoveryMotionState();
    mbRgbdTrustedPoseValid = false;
    mbRgbdRecoveryActive = false;
    mbRgbdRecoveryFrame = false;
    mRgbdRecoveryStartTimestamp = -1.0;
    mbRgbdHistoryInvalidated = true;
    mnRgbdRecoveryConsecutiveFrames = 0;
    mnRgbdRecoveryKeyframes = 0;
    mnLastRgbdRecoveryKeyFrameId = -1;

    Verbose::PrintMess("System Reseting", Verbose::VERBOSITY_NORMAL);

    if(mpViewer)
    {
        mpViewer->RequestStop();
        while(!mpViewer->isStopped())
            usleep(3000);
    }

    // Reset Local Mapping
    if (!bLocMap)
    {
        Verbose::PrintMess("Reseting Local Mapper...", Verbose::VERBOSITY_NORMAL);
        mpLocalMapper->RequestReset();
        Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);
    }


    // Reset Loop Closing
    Verbose::PrintMess("Reseting Loop Closing...", Verbose::VERBOSITY_NORMAL);
    mpLoopClosing->RequestReset();
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear BoW Database
    Verbose::PrintMess("Reseting Database...", Verbose::VERBOSITY_NORMAL);
    mpKeyFrameDB->clear();
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear Map (this erase MapPoints and KeyFrames)
    mpAtlas->clearAtlas();
    mpAtlas->CreateNewMap();
    if (mSensor==System::IMU_STEREO || mSensor == System::IMU_MONOCULAR || mSensor == System::IMU_RGBD)
        mpAtlas->SetInertialSensor();
    mnInitialFrameId = 0;

    KeyFrame::nNextId = 0;
    Frame::nNextId = 0;
    mState = NO_IMAGES_YET;

    mbReadyToInitializate = false;
    mbSetInit=false;

    mlRelativeFramePoses.clear();
    mlpReferences.clear();
    mlFrameTimes.clear();
    mlbLost.clear();
    mCurrentFrame = Frame();
    mnLastRelocFrameId = 0;
    mnLastVisualRecoveryAttemptFrameId = -1;
    mnLastRelocalizationAttemptFrameId = -1;
    mLastFrame = Frame();
    mpReferenceKF = static_cast<KeyFrame*>(NULL);
    mpLastKeyFrame = static_cast<KeyFrame*>(NULL);
    mvIniMatches.clear();

    if(mpViewer)
        mpViewer->Release();

    Verbose::PrintMess("   End reseting! ", Verbose::VERBOSITY_NORMAL);
}

void Tracking::ResetActiveMap(bool bLocMap)
{
    ResetOnlineMapVioState();
    mnLastRelativeInertialRecoveryFrameId = -1;
    mnLastFrameImuPriorFrameId = -1;
    mnLastFrameImuPriorMapId = std::numeric_limits<uint64_t>::max();
    mnLastFrameImuPriorMapRevision = std::numeric_limits<uint64_t>::max();
    mnGlobalPriorInitializationStreak = 0;
    mnLastGlobalPriorInitializationFrameId = -1;
    mbGlobalPriorInitializationWaitingThisFrame = false;
    mPersistentGlobalMapPoints.clear();
    mpPersistentGlobalMap = nullptr;
    InvalidatePersistentMapPoseState(true);
    ClearGlobalPosePrior();
    ClearRelativeMapConstraints();
    mbCurrentGlobalPosePrior = false;
    mbExternalPosePriorSeen = false;
    mCurrentDepthImage.release();
    mLastDepthImage.release();
    ResetRgbdRecoveryMotionState();
    mbRgbdTrustedPoseValid = false;
    mbRgbdRecoveryActive = false;
    mbRgbdRecoveryFrame = false;
    mRgbdRecoveryStartTimestamp = -1.0;
    mbRgbdHistoryInvalidated = true;
    mnRgbdRecoveryConsecutiveFrames = 0;
    mnRgbdRecoveryKeyframes = 0;
    mnLastRgbdRecoveryKeyFrameId = -1;

    Verbose::PrintMess("Active map Reseting", Verbose::VERBOSITY_NORMAL);
    if(mpViewer)
    {
        mpViewer->RequestStop();
        while(!mpViewer->isStopped())
            usleep(3000);
    }

    Map* pMap = mpAtlas->GetCurrentMap();

    if (!bLocMap)
    {
        Verbose::PrintMess("Reseting Local Mapper...", Verbose::VERBOSITY_VERY_VERBOSE);
        mpLocalMapper->RequestResetActiveMap(pMap);
        Verbose::PrintMess("done", Verbose::VERBOSITY_VERY_VERBOSE);
    }

    // Reset Loop Closing
    Verbose::PrintMess("Reseting Loop Closing...", Verbose::VERBOSITY_NORMAL);
    mpLoopClosing->RequestResetActiveMap(pMap);
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear BoW Database
    Verbose::PrintMess("Reseting Database", Verbose::VERBOSITY_NORMAL);
    mpKeyFrameDB->clearMap(pMap); // Only clear the active map references
    Verbose::PrintMess("done", Verbose::VERBOSITY_NORMAL);

    // Clear Map (this erase MapPoints and KeyFrames)
    mpAtlas->clearMap();


    //KeyFrame::nNextId = mpAtlas->GetLastInitKFid();
    //Frame::nNextId = mnLastInitFrameId;
    mnLastInitFrameId = Frame::nNextId;
    //mnLastRelocFrameId = mnLastInitFrameId;
    mState = NO_IMAGES_YET; //NOT_INITIALIZED;

    mbReadyToInitializate = false;

    list<bool> lbLost;
    // lbLost.reserve(mlbLost.size());
    unsigned int index = mnFirstFrameId;
    cout << "mnFirstFrameId = " << mnFirstFrameId << endl;
    for(Map* pMap : mpAtlas->GetAllMaps())
    {
        if(pMap->GetAllKeyFrames().size() > 0)
        {
            if(index > pMap->GetLowerKFID())
                index = pMap->GetLowerKFID();
        }
    }

    //cout << "First Frame id: " << index << endl;
    int num_lost = 0;
    cout << "mnInitialFrameId = " << mnInitialFrameId << endl;

    for(list<bool>::iterator ilbL = mlbLost.begin(); ilbL != mlbLost.end(); ilbL++)
    {
        if(index < mnInitialFrameId)
            lbLost.push_back(*ilbL);
        else
        {
            lbLost.push_back(true);
            num_lost += 1;
        }

        index++;
    }
    cout << num_lost << " Frames set to lost" << endl;

    mlbLost = lbLost;

    mnInitialFrameId = mCurrentFrame.mnId;
    mnLastRelocFrameId = mCurrentFrame.mnId;
    mnLastVisualRecoveryAttemptFrameId = -1;
    mnLastRelocalizationAttemptFrameId = -1;

    mCurrentFrame = Frame();
    mLastFrame = Frame();
    mpReferenceKF = static_cast<KeyFrame*>(NULL);
    mpLastKeyFrame = static_cast<KeyFrame*>(NULL);
    mvIniMatches.clear();

    mbVelocity = false;

    if(mpViewer)
        mpViewer->Release();

    Verbose::PrintMess("   End reseting! ", Verbose::VERBOSITY_NORMAL);
}

vector<MapPoint*> Tracking::GetLocalMapMPS()
{
    return mvpLocalMapPoints;
}

void Tracking::ChangeCalibration(const string &strSettingPath)
{
    cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);
    float fx = fSettings["Camera.fx"];
    float fy = fSettings["Camera.fy"];
    float cx = fSettings["Camera.cx"];
    float cy = fSettings["Camera.cy"];

    mK_.setIdentity();
    mK_(0,0) = fx;
    mK_(1,1) = fy;
    mK_(0,2) = cx;
    mK_(1,2) = cy;

    cv::Mat K = cv::Mat::eye(3,3,CV_32F);
    K.at<float>(0,0) = fx;
    K.at<float>(1,1) = fy;
    K.at<float>(0,2) = cx;
    K.at<float>(1,2) = cy;
    K.copyTo(mK);

    cv::Mat DistCoef(4,1,CV_32F);
    DistCoef.at<float>(0) = fSettings["Camera.k1"];
    DistCoef.at<float>(1) = fSettings["Camera.k2"];
    DistCoef.at<float>(2) = fSettings["Camera.p1"];
    DistCoef.at<float>(3) = fSettings["Camera.p2"];
    const float k3 = fSettings["Camera.k3"];
    if(k3!=0)
    {
        DistCoef.resize(5);
        DistCoef.at<float>(4) = k3;
    }
    DistCoef.copyTo(mDistCoef);

    mbf = fSettings["Camera.bf"];

    Frame::mbInitialComputations = true;
}

void Tracking::InformOnlyTracking(const bool &flag)
{
    mbOnlyTracking = flag;
}

void Tracking::UpdateFrameIMU(const float s, const IMU::Bias &b, KeyFrame* pCurrentKeyFrame)
{
    if(!pCurrentKeyFrame)
    {
        std::cerr << "[Tracking] cannot update IMU state without a keyframe\n";
        return;
    }

    // This path repropagates states from corrected keyframes (possibly after
    // scale/bias initialization). Its old marginalized frame constraint is
    // expressed at the previous states and cannot be carried over unchanged.
    // Frame copies alias this pointer; delete each allocation only once.
    std::set<ConstraintPoseImu*> oldConstraints;
    for(Frame* frame : {&mCurrentFrame, &mLastFrame, &mInitialFrame})
    {
        if(frame->mpcpi)
            oldConstraints.insert(frame->mpcpi);
        frame->mpcpi = nullptr;
    }
    for(ConstraintPoseImu* constraint : oldConstraints)
        delete constraint;

    ScaleTrajectoryHistory(mlRelativeFramePoses, mlpReferences, mlbLost,
                           pCurrentKeyFrame->GetMap(), s);

    mLastBias = b;

    mpLastKeyFrame = pCurrentKeyFrame;

    mLastFrame.SetNewBias(mLastBias);
    mCurrentFrame.SetNewBias(mLastBias);

    constexpr int kMaxImuSyncWait = 4000;
    int imuSyncWait = 0;
    while(!mCurrentFrame.imuIsPreintegrated() && imuSyncWait++ < kMaxImuSyncWait)
    {
        usleep(500);
    }


    if(!mCurrentFrame.imuIsPreintegrated())
    {
        std::cerr << "[Tracking] IMU frame synchronization timed out; "
                     "leaving inertial state unchanged\n";
        return;
    }

    KeyFrame* lastFrameAnchor = mLastFrame.mpLastKeyFrame;
    if(!lastFrameAnchor)
    {
        std::cerr << "[Tracking] previous frame has no IMU keyframe anchor; "
                     "skipping inertial pose propagation\n";
    }
    else if(mLastFrame.mnId == lastFrameAnchor->mnFrameId)
    {
        mLastFrame.SetImuPoseVelocity(lastFrameAnchor->GetImuRotation(),
                                      lastFrameAnchor->GetImuPosition(),
                                      lastFrameAnchor->GetVelocity());
    }
    else if(mLastFrame.mpImuPreintegrated)
    {
        const Eigen::Vector3f Gz = lastFrameAnchor->GetMap()->GetGravity();
        const Eigen::Vector3f twb1 = lastFrameAnchor->GetImuPosition();
        const Eigen::Matrix3f Rwb1 = lastFrameAnchor->GetImuRotation();
        const Eigen::Vector3f Vwb1 = lastFrameAnchor->GetVelocity();
        const float t12 = mLastFrame.mpImuPreintegrated->dT;

        if(std::isfinite(t12) && t12 > 0.0f)
        {
            mLastFrame.SetImuPoseVelocity(
                IMU::NormalizeRotation(Rwb1*mLastFrame.mpImuPreintegrated->GetUpdatedDeltaRotation()),
                twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz +
                    Rwb1*mLastFrame.mpImuPreintegrated->GetUpdatedDeltaPosition(),
                Vwb1 + Gz*t12 +
                    Rwb1*mLastFrame.mpImuPreintegrated->GetUpdatedDeltaVelocity());
        }
    }

    if (mCurrentFrame.mpImuPreintegrated && mCurrentFrame.mpLastKeyFrame)
    {
        const Eigen::Vector3f Gz =
            mCurrentFrame.mpLastKeyFrame->GetMap()->GetGravity();

        const Eigen::Vector3f twb1 = mCurrentFrame.mpLastKeyFrame->GetImuPosition();
        const Eigen::Matrix3f Rwb1 = mCurrentFrame.mpLastKeyFrame->GetImuRotation();
        const Eigen::Vector3f Vwb1 = mCurrentFrame.mpLastKeyFrame->GetVelocity();
        const float t12 = mCurrentFrame.mpImuPreintegrated->dT;

        if(std::isfinite(t12) && t12 > 0.0f)
        {
            mCurrentFrame.SetImuPoseVelocity(
                IMU::NormalizeRotation(Rwb1*mCurrentFrame.mpImuPreintegrated->GetUpdatedDeltaRotation()),
                twb1 + Vwb1*t12 + 0.5f*t12*t12*Gz +
                    Rwb1*mCurrentFrame.mpImuPreintegrated->GetUpdatedDeltaPosition(),
                Vwb1 + Gz*t12 +
                    Rwb1*mCurrentFrame.mpImuPreintegrated->GetUpdatedDeltaVelocity());
        }
    }

    mnFirstImuFrameId = mCurrentFrame.mnId;
}

void Tracking::ApplyWorldSimilarity(const Sophus::SE3f& map_from_local,
                                     float scale)
{
    const Eigen::Matrix3f rotation = map_from_local.rotationMatrix();
    const Eigen::Vector3f translation = map_from_local.translation();
    if(!rotation.allFinite() || !translation.allFinite() ||
       !std::isfinite(scale) || scale <= 0.0f)
        return;

    // From this operation onward the active Atlas and the live tracker share
    // the persistent reference-map world.  Keep this ownership separately
    // from the one-shot prior flag so later SLAM/VIO frames can inherit it.
    mbPersistentMapWorldInstalled = true;

    std::set<ConstraintPoseImu*> transformedConstraints;
    std::set<Frame*> transformedFrames;
    std::vector<Frame*> aliasedFrames =
        {&mCurrentFrame, &mLastFrame, &mInitialFrame};
    if(mCurrentFrame.mpPrevFrame)
        aliasedFrames.push_back(mCurrentFrame.mpPrevFrame);
    for(Frame* frame : aliasedFrames)
    {
        if(!frame || !transformedFrames.insert(frame).second)
            continue;
        const bool transformConstraint = !frame->mpcpi ||
            transformedConstraints.insert(frame->mpcpi).second;
        if(!transformConstraint && std::abs(scale - 1.0f) > 1e-6f)
            frame->mpcpi = nullptr;
        frame->ApplyWorldSimilarity(rotation, translation, scale,
                                    transformConstraint);
    }

    // The map has published its new epoch before entering this method.
    // Keep pending/current measurements in the same world, but never revive
    // an observation already bound to a different map or older revision.
    Map* map = mpAtlas->GetCurrentMap();
    const uint64_t revision = map->GetCoordinateRevisionEpoch();
    auto transformPrior = [&](GlobalPosePrior& prior, bool& present) {
        if(!present)
            return;
        if((prior.HasMapBinding() && prior.map_id != map->GetId()) ||
           (prior.HasRevisionBinding() &&
            (revision == 0 || prior.coordinate_revision != revision - 1)) ||
           !prior.ApplyWorldSimilarity(map_from_local, scale))
        {
            present = false;
            return;
        }
        prior.coordinate_revision = revision;
    };
    transformPrior(mCurrentGlobalPosePrior, mbCurrentGlobalPosePrior);
    {
        std::lock_guard<std::mutex> lock(mMutexGlobalPosePrior);
        transformPrior(mPendingGlobalPosePrior, mbPendingGlobalPosePrior);
    }

    // mVelocity is the relative camera motion used by the motion model.  A
    // rigid world-frame change cancels from the relative transform; a global
    // scale changes only its translation component.
    if(std::isfinite(scale) && std::abs(scale - 1.0f) > 1e-6f)
        mVelocity.translation() *= scale;

    // Use the same correction as inertial initialization/refinement. Besides
    // each frame's offset, culled keyframes retain parent offsets outside the
    // Map's active-keyframe set and must follow this rescaling exactly once.
    ScaleTrajectoryHistory(mlRelativeFramePoses, mlpReferences, mlbLost,
                           map, scale);

    if(mbRgbdTrustedPoseValid)
    {
        // Keep the trusted pose in the same camera convention as the frame
        // helper without constructing a synthetic image frame.
        const Sophus::SE3f oldTwc = mRgbdTrustedPose.inverse();
        const Eigen::Matrix3f newRwc = rotation * oldTwc.rotationMatrix();
        const Eigen::Vector3f newOw =
            scale * rotation * oldTwc.translation() + translation;
        mRgbdTrustedPose = Sophus::SE3f(newRwc, newOw).inverse();
    }

    if(mbRgbdImuPredictionValid)
    {
        Eigen::Matrix4f& pose = mRgbdImuPredictedPose;
        if(pose.allFinite())
        {
            Sophus::SE3f oldTcw(pose.block<3,3>(0,0),
                                pose.block<3,1>(0,3));
            const Sophus::SE3f oldTwc = oldTcw.inverse();
            const Eigen::Matrix3f newRwc = rotation * oldTwc.rotationMatrix();
            const Eigen::Vector3f newOw =
                scale * rotation * oldTwc.translation() + translation;
            pose = Sophus::SE3f(newRwc, newOw).inverse().matrix();
        }
    }

    if(mbRgbdRecoveryMotionValid && std::abs(scale - 1.0f) > 1e-6f)
        mRgbdRecoveryLastRelative.block<3,1>(0,3) *= scale;

    Map* transformedMap = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(transformedMap && mCurrentFrame.isSet())
    {
        const unsigned long mapId = transformedMap->GetId();
        const uint64_t revision = transformedMap->GetCoordinateRevisionEpoch();
        mCurrentFrame.persistent_map_pose_valid = true;
        mCurrentFrame.persistent_map_id = mapId;
        mCurrentFrame.persistent_map_revision = revision;
        mbPersistentMapPoseStateValid = true;
        mnPersistentMapId = mapId;
        mnPersistentMapRevision = revision;
    }
    if(transformedMap && mLastFrame.isSet())
    {
        mLastFrame.persistent_map_pose_valid = true;
        mLastFrame.persistent_map_id = transformedMap->GetId();
        mLastFrame.persistent_map_revision =
            transformedMap->GetCoordinateRevisionEpoch();
    }
}

void ResetVisualMetricImuState(
    const std::vector<Frame*>& frames,
    const std::vector<KeyFrame*>& keyframes,
    IMU::Preintegrated* keyframe_accumulator)
{
    const IMU::Bias neutralBias;
    std::set<ConstraintPoseImu*> constraints;
    std::set<IMU::Preintegrated*> integrations;
    std::set<Frame*> uniqueFrames;
    std::set<KeyFrame*> uniqueKeyframes;
    if(keyframe_accumulator)
        integrations.insert(keyframe_accumulator);
    for(Frame* frame : frames)
    {
        if(!frame || !uniqueFrames.insert(frame).second)
            continue;
        if(frame->mpcpi)
            constraints.insert(frame->mpcpi);
        frame->mpcpi = nullptr;
        frame->ClearVelocity();
        frame->mImuBias = neutralBias;
        frame->mPredBias = neutralBias;
        if(frame->mpImuPreintegrated)
            integrations.insert(frame->mpImuPreintegrated);
        if(frame->mpImuPreintegratedFrame)
            integrations.insert(frame->mpImuPreintegratedFrame);
    }
    for(KeyFrame* keyframe : keyframes)
    {
        if(!keyframe || !uniqueKeyframes.insert(keyframe).second)
            continue;
        keyframe->bImu = false;
        keyframe->ClearVelocity();
        keyframe->SetNewBias(neutralBias);
        if(keyframe->mpImuPreintegrated)
            integrations.insert(keyframe->mpImuPreintegrated);
    }
    // Clear every shallow Frame alias before freeing marginalized priors.
    for(ConstraintPoseImu* constraint : constraints)
        delete constraint;
    // Reintegrate retained raw samples at one neutral candidate bias. Never
    // replace an existing keyframe interval with an empty accumulator.
    for(IMU::Preintegrated* integration : integrations)
    {
        integration->SetNewBias(neutralBias);
        integration->Reintegrate();
    }
}

void Tracking::ResetImuForVisualMetricWorld()
{
    if(!IsInertialSensor(mSensor) || !mpAtlas)
        return;
    Map* map = mpAtlas->PeekCurrentMap();
    if(!map)
        return;
    std::vector<Frame*> frames = {&mCurrentFrame, &mLastFrame, &mInitialFrame};
    if(mCurrentFrame.mpPrevFrame)
        frames.push_back(mCurrentFrame.mpPrevFrame);
    ResetVisualMetricImuState(frames, map->GetAllKeyFrames(),
                             mpImuPreintegratedFromLastKF);
    mLastBias = IMU::Bias();
    mbRgbdImuPredictionValid = false;
    mRgbdImuPredictedPose = Eigen::Matrix4f::Identity();
    // mVelocity is visual relative motion, already scaled by the world
    // handoff. Keep it and both camera poses so visual tracking can continue.
    mnFirstImuFrameId = mCurrentFrame.mnId;
}

bool Tracking::CommitFixedScaleImuInitialization(
    const FixedScaleImuInitializer::Result& candidate, std::string* error)
{
    if(!IsInertialSensor(mSensor) || !mpAtlas ||
       !mpAtlas->IsCurrentMap(candidate.map))
    {
        if(error) *error = "fixed-scale candidate no longer belongs to the active inertial map";
        return false;
    }
    FixedScaleImuCommit::Context context;
    context.current = &mCurrentFrame;
    context.last = &mLastFrame;
    context.frames = {&mCurrentFrame, &mLastFrame, &mInitialFrame};
    if(mCurrentFrame.mpPrevFrame)
        context.frames.push_back(mCurrentFrame.mpPrevFrame);
    context.keyframe_accumulator = mpImuPreintegratedFromLastKF;
    context.accumulator_anchor = mpLastKeyFrame;
    if(!FixedScaleImuCommit::Apply(candidate, context, error))
        return false;
    mLastBias = mCurrentFrame.mImuBias;
    t0IMU = mCurrentFrame.mTimeStamp;
    mnFirstImuFrameId = mCurrentFrame.mnId;
    mbRgbdImuPredictionValid = false;
    mRgbdImuPredictedPose = Eigen::Matrix4f::Identity();
    return true;
}

bool Tracking::SetGlobalPosePrior(const GlobalPosePrior& prior)
{
    if(!prior.IsFinite())
        return false;

    // Reject a clearly unusable information matrix here so a malformed
    // external result cannot reach g2o.  Full covariance modelling can be
    // added later; for now positive diagonal entries are required.
    for(int i = 0; i < 6; ++i)
    {
        if(!std::isfinite(prior.information(i, i)) ||
           prior.information(i, i) <= 0.0)
            return false;
    }

    std::lock_guard<std::mutex> lock(mMutexGlobalPosePrior);
    mPendingGlobalPosePrior = prior;
    mbPendingGlobalPosePrior = true;
    return true;
}

void Tracking::SetKeepLocalTrackAfterLoss(bool enabled)
{
    mbKeepLocalTrackAfterLoss = enabled;
    if(!enabled)
        mbCurrentPoseHeldThisFrame = false;
}

bool Tracking::UsesOnlineRelativeMapVio() const
{
    return mbKeepLocalTrackAfterLoss.load() && IsInertialSensor(mSensor) &&
        !UsesNativeMapReprojectionBackend() &&
        TrackingEnvFlag("ROOM_MAPPING_ONLINE_MAP_VIO", true);
}

bool Tracking::UsesNativeMapReprojectionBackend() const
{
    return mbKeepLocalTrackAfterLoss.load() && IsInertialSensor(mSensor) &&
        TrackingEnvFlag("ROOM_MAPPING_NATIVE_MAP_BACKEND", true);
}

void Tracking::PrepareNativeMapReprojections(Map* map, bool tracking_only)
{
    // Called under mMutexMapUpdate. Pixel-only priors never initialize or
    // recover the Atlas from a PnP pose and never seed/lock the frame state.
    if(!UsesNativeMapReprojectionBackend() || !map ||
       !mbCurrentMapRelativeObservation ||
       mnCurrentMapRelativeObservationGeneration != mnVisualRecoveryEpoch ||
       mCurrentMapRelativeObservation.source_id.empty() ||
       mCurrentMapRelativeObservation.observations.empty() ||
       !mCurrentFrame.isSet() || !mCurrentFrame.GetPose().matrix().allFinite() ||
       (tracking_only && !map->isImuInitialized())) return;
    GlobalPosePrior prior;
    prior.observations_only = true;
    prior.observation_source_id = mCurrentMapRelativeObservation.source_id;
    prior.observation_camera_from_map = mCurrentMapRelativeObservation.camera_from_map.cast<float>();
    prior.observation_camera_from_map_known = true;
    prior.observations = mCurrentMapRelativeObservation.observations;
    prior.map_id = map->GetId();
    prior.coordinate_revision = map->GetCoordinateRevisionEpoch();
    prior.frame_id = static_cast<long long>(mCurrentFrame.mnId);
    prior.map_reprojection_rmse_px = mCurrentMapRelativeObservation.reprojection_rmse_px;
    Sophus::SE3f worldFromMap;
    float worldScale = 1.0f;
    if(map->isImuInitialized()) {
        if(!map->GetMapReprojectionAlignment(prior.observation_source_id, &worldFromMap, &worldScale) ||
           std::abs(worldScale - 1.0f) > 1e-6f) {
            // PnP initializes only the six-DoF relation. Native IMU already
            // established metric scale/gravity; no pose factor is duplicated.
            worldFromMap = mCurrentFrame.GetPose().inverse() *
                mCurrentMapRelativeObservation.camera_from_map.cast<float>();
            if(!map->CommitMapReprojectionAlignment(prior.observation_source_id, worldFromMap)) return;
            worldScale = 1.0f;
            std::cout << "[Tracking] native map relation initialized frame=" << mCurrentFrame.mnId
                      << " source=" << prior.observation_source_id << std::endl;
        }
        if(!prior.ExpressMapObservations(worldFromMap, worldScale)) return;
    }
    // Before metric initialization this raw archive is stored on successful
    // keyframes only. Native BA postpones these factors until IMU is ready.
    prior.Tcw = mCurrentFrame.GetPose();
    mCurrentGlobalPosePrior = std::move(prior);
    mbCurrentGlobalPosePrior = true;
    if(map->isImuInitialized()) mbGlobalPosePriorAcceptedThisFrame = true;
}

void Tracking::ClearGlobalPosePrior()
{
    std::lock_guard<std::mutex> lock(mMutexGlobalPosePrior);
    mbPendingGlobalPosePrior = false;
    mPendingGlobalPosePrior = GlobalPosePrior();
}

bool Tracking::ConsumeGlobalPosePrior(GlobalPosePrior* prior)
{
    if(!prior)
        return false;

    std::lock_guard<std::mutex> lock(mMutexGlobalPosePrior);
    if(!mbPendingGlobalPosePrior)
        return false;

    *prior = mPendingGlobalPosePrior;
    mbPendingGlobalPosePrior = false;
    mPendingGlobalPosePrior = GlobalPosePrior();
    return true;
}

bool Tracking::QueueRelativeMapConstraint(
    const RelativeMapConstraint& constraint)
{
    if(!constraint.IsFinite())
        return false;

    std::lock_guard<std::mutex> lock(mMutexRelativeMapConstraints);
    mPendingRelativeMapConstraint = constraint;
    mbPendingRelativeMapConstraint = true;
    return true;
}

void Tracking::ClearRelativeMapConstraints()
{
    std::lock_guard<std::mutex> lock(mMutexRelativeMapConstraints);
    mbPendingRelativeMapConstraint = false;
    mPendingRelativeMapConstraint = RelativeMapConstraint();
}

bool Tracking::ConsumeRelativeMapConstraint(
    RelativeMapConstraint* constraint)
{
    if(!constraint)
        return false;

    std::lock_guard<std::mutex> lock(mMutexRelativeMapConstraints);
    if(!mbPendingRelativeMapConstraint)
        return false;

    *constraint = mPendingRelativeMapConstraint;
    mbPendingRelativeMapConstraint = false;
    mPendingRelativeMapConstraint = RelativeMapConstraint();
    return true;
}

bool Tracking::QueueMapRelativeObservation(
    const MapVioBackend::MapAnchor& observation, uint64_t source_generation)
{
    if(!observation.camera_from_map.matrix().allFinite() ||
       !observation.covariance.allFinite() || observation.inliers < 0 ||
       !std::isfinite(observation.reprojection_rmse_px) ||
       observation.reprojection_rmse_px < 0.0) return false;
    const Eigen::Matrix<double,6,6> covariance =
        0.5 * (observation.covariance + observation.covariance.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eigen(covariance);
    if(eigen.info() != Eigen::Success ||
       eigen.eigenvalues().minCoeff() <= 0.0) return false;
    for(const auto& pixel : observation.observations)
        if(!pixel.IsFinite() || pixel.camera_index != 0 ||
           pixel.query_feature_index < 0 || pixel.feature_index < 0) return false;
    std::lock_guard<std::mutex> lock(mMutexOnlineMapVio);
    mPendingMapRelativeObservation = observation;
    if(UsesNativeMapReprojectionBackend())
        for(auto& pixel : mPendingMapRelativeObservation.observations) {
            pixel.map_point = pixel.world_point;
            pixel.map_position_sigma_m = pixel.position_sigma_m;
            pixel.map_point_known = true;
        }
    mPendingMapRelativeObservation.covariance = covariance;
    mnPendingMapRelativeObservationGeneration = source_generation;
    mbPendingMapRelativeObservation = true;
    return true;
}

bool Tracking::GetOnlineMapVioSnapshot(MapVioBackend::Result* output,
                                      bool include_history) const
{
    std::lock_guard<std::mutex> lock(mMutexOnlineMapVio);
    if(!output || !mOnlineMapVio ||
       !mOnlineMapVio->Snapshot(output, include_history)) return false;
    output->tracker_state_applied =
        output->state.frame_id == mnOnlineMapVioAppliedFrameId;
    return true;
}

bool Tracking::PopCompletedOnlineMapVioSnapshot(MapVioBackend::Result* output)
{
    if(!output) return false;
    std::lock_guard<std::mutex> lock(mMutexOnlineMapVio);
    if(mCompletedOnlineMapVio.empty()) return false;
    *output = std::move(mCompletedOnlineMapVio.front());
    mCompletedOnlineMapVio.pop_front();
    return true;
}

void Tracking::ResetOnlineMapVioState()
{
    std::lock_guard<std::mutex> lock(mMutexOnlineMapVio);
    if(mOnlineMapVio) {
        MapVioBackend::Result completed;
        if(mOnlineMapVio->Snapshot(&completed, true)) {
            completed.tracker_state_applied =
                completed.state.frame_id == mnOnlineMapVioAppliedFrameId;
            mCompletedOnlineMapVio.push_back(std::move(completed));
        }
        mOnlineMapVio->Reset();
    }
    mnOnlineMapVioMapId = std::numeric_limits<uint64_t>::max();
    mnOnlineMapVioCoordinateRevision = std::numeric_limits<uint64_t>::max();
    mnOnlineMapVioRecoveryEpoch = std::numeric_limits<uint64_t>::max();
    mOnlineMapVioSourceId.clear();
    mnOnlineMapVioAppliedFrameId = MapVioBackend::kInvalidId;
    mbPendingMapRelativeObservation = false;
    mbCurrentMapRelativeObservation = false;
}

void Tracking::OptimizeOnlineMapVioState()
{
    // Tracking owns the active Map update lock here. The graph uses raw
    // measurements only; Tracker's existing pose/prior is its initialization,
    // never a second exported-pose factor.
    if(!UsesOnlineRelativeMapVio()) return;
    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!map || !map->isImuInitialized() || !mpImuCalib ||
       !mCurrentFrame.isSet() || !mCurrentFrame.GetPose().matrix().allFinite() ||
       !mCurrentFrame.HasVelocity() || !mCurrentFrame.GetVelocity().allFinite() ||
       !FiniteInertialBias(mCurrentFrame.mImuBias)) return;

    std::lock_guard<std::mutex> lock(mMutexOnlineMapVio);
    if(!mOnlineMapVio) {
        MapVioBackend::Config config;
        config.calibration = *mpImuCalib;
        config.camera = mpCamera;
        config.gravity_odom = map->GetGravity().cast<double>();
        config.window_size = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_WINDOW", 360, 8, 600));
        config.maximum_active_anchors = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_MAX_ANCHORS", 8, 2, 24));
        config.maximum_landmarks = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_MAX_LANDMARKS", 512, 32, 2048));
        config.iterations = TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_ANCHOR_ITERATIONS", 8, 1, 30);
        config.iterations_without_anchor = TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_PROPAGATION_ITERATIONS", 2, 1, 10);
        config.incremental_graph = TrackingEnvFlag(
            "ROOM_MAPPING_ONLINE_MAP_VIO_INCREMENTAL_GRAPH", true);
        config.solve_interval = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_SOLVE_INTERVAL", 1, 1, 8));
        config.minimum_anchor_inliers = TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_MIN_INLIERS", 20, 4, 100);
        config.minimum_anchor_frame_gap = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_MIN_ANCHOR_GAP", 8, 1, 120));
        // An already audited independent map measurement must be allowed to
        // repair a long IMU outage. A drift-sized innovation is diagnostic,
        // not grounds to reject the same measurement needed to correct it.
        config.maximum_anchor_translation_innovation_m = 10000.0;
        config.maximum_anchor_rotation_innovation_rad = 3.141592653589793;
        config.trust_high_quality_relative_factors = false;
        config.map_reprojections = TrackingEnvFlag(
            "ROOM_MAPPING_ONLINE_MAP_VIO_MAP_REPROJECTIONS", true);
        config.export_current_state_prior = true;
        config.control_startup_steps = TrackingEnvFlag(
            "ROOM_MAPPING_ONLINE_MAP_VIO_STARTUP_CONTROL", true);
        config.startup_maximum_translation_step_m = TrackingEnvDouble(
            "ROOM_MAPPING_ONLINE_MAP_VIO_STARTUP_MAX_TRANSLATION_M", 0.15, 0.01, 1.0);
        config.startup_maximum_rotation_step_rad = TrackingEnvDouble(
            "ROOM_MAPPING_ONLINE_MAP_VIO_STARTUP_MAX_ROTATION_DEG", 3.0, 0.1, 15.0) *
            0.01745329251994329577;
        config.startup_minimum_multiview_landmarks = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_STARTUP_MIN_LANDMARKS", 20, 4, 256));
        config.startup_minimum_mature_frames = static_cast<std::size_t>(TrackingEnvInt(
            "ROOM_MAPPING_ONLINE_MAP_VIO_STARTUP_MATURE_FRAMES", 5, 2, 30));
        mOnlineMapVio.reset(new MapVioBackend(config));
        std::cout << "[Tracking] online map VIO window="
                  << config.window_size << " anchors="
                  << config.maximum_active_anchors << " landmarks="
                  << config.maximum_landmarks << " map_reprojections=" << config.map_reprojections
                  << " solve_interval=" << config.solve_interval
                  << " incremental_graph=" << config.incremental_graph
                  << std::endl;
    }

    const uint64_t mapId = map->GetId();
    const uint64_t revision = map->GetCoordinateRevisionEpoch();
    const bool mapSourceBoundary = mbCurrentMapRelativeObservation &&
        !mCurrentMapRelativeObservation.source_id.empty() &&
        !mOnlineMapVioSourceId.empty() &&
        mCurrentMapRelativeObservation.source_id != mOnlineMapVioSourceId;
    const bool coordinateBoundary = mnOnlineMapVioMapId != mapId ||
        !map->IsSameWorldRevision(mnOnlineMapVioCoordinateRevision) ||
        mnOnlineMapVioRecoveryEpoch != mnVisualRecoveryEpoch || mapSourceBoundary;
    if(coordinateBoundary) {
        MapVioBackend::Result completed;
        if(mOnlineMapVio->Snapshot(&completed, true)) {
            completed.tracker_state_applied =
                completed.state.frame_id == mnOnlineMapVioAppliedFrameId;
            mCompletedOnlineMapVio.push_back(std::move(completed));
            mOnlineMapVio->Reset();
        }
        mnOnlineMapVioMapId = mapId;
        mnOnlineMapVioCoordinateRevision = revision;
        mnOnlineMapVioRecoveryEpoch = mnVisualRecoveryEpoch;
        mOnlineMapVioSourceId.clear();
        mnOnlineMapVioAppliedFrameId = MapVioBackend::kInvalidId;
        std::string gravityError;
        if(!mOnlineMapVio->SetGravity(map->GetGravity().cast<double>(),
                                     &gravityError)) return;
    }
    else if(mnOnlineMapVioCoordinateRevision != revision) {
        // Ordinary loop/GBA corrections keep the same measurement world.
        // Use the corrected native history as a starting point, retaining
        // map pixels, raw IMU and the existing Schur prior/source ledger.
        MapVioBackend::Result previousWindow;
        if(mOnlineMapVio->Snapshot(&previousWindow, false)) {
            std::unordered_map<double, Sophus::SE3f> correctedPoses;
            auto reference = mlpReferences.begin();
            auto timestamp = mlFrameTimes.begin();
            auto lost = mlbLost.begin();
            for(auto offset = mlRelativeFramePoses.begin();
                offset != mlRelativeFramePoses.end() && reference != mlpReferences.end() &&
                    timestamp != mlFrameTimes.end() && lost != mlbLost.end();
                ++offset, ++reference, ++timestamp, ++lost) {
                Sophus::SE3f cameraFromWorld;
                if(!*lost && ResolveTrajectoryReferencePose(*reference, map, &cameraFromWorld))
                    correctedPoses.emplace(*timestamp, *offset * cameraFromWorld);
            }
            MapVioBackend::StateVector correctedStates;
            for(auto state : previousWindow.window_states) {
                const auto pose = correctedPoses.find(state.timestamp);
                if(pose == correctedPoses.end()) continue;
                const Sophus::SE3d corrected = pose->second.inverse().cast<double>() *
                    mpImuCalib->mTcb.cast<double>();
                const Eigen::Matrix3d rotation = corrected.rotationMatrix() *
                    state.odom_from_body.rotationMatrix().transpose();
                state.velocity_odom = rotation * state.velocity_odom;
                state.odom_from_body = corrected;
                correctedStates.push_back(state);
            }
            std::vector<MapVioBackend::OptimizedLandmark,
                        Eigen::aligned_allocator<MapVioBackend::OptimizedLandmark>> correctedPoints;
            std::unordered_set<uint64_t> activePointIds;
            for(const auto& point : previousWindow.window_landmarks) activePointIds.insert(point.landmark_id);
            for(MapPoint* point : map->GetAllMapPoints())
                if(point && !point->isBad() && activePointIds.count(point->mnId)) {
                    MapVioBackend::OptimizedLandmark corrected;
                    corrected.landmark_id = point->mnId;
                    corrected.point_odom = point->GetWorldPos().cast<double>();
                    correctedPoints.push_back(corrected);
                }
            std::string reseedError;
            if(!mOnlineMapVio->Reseed(correctedStates, correctedPoints, &reseedError)) {
                std::cerr << "[Tracking] same-world VIO reseed rejected: " << reseedError << std::endl;
                return;
            }
        }
        mnOnlineMapVioCoordinateRevision = revision;
    }

    MapVioBackend::Result previous;
    const bool hasPrevious = mOnlineMapVio->Snapshot(&previous, false);
    MapVioBackend::FrameInput input;
    input.metric_ready = true;
    input.inertial_initialization_complete = map->GetIniertialBA2();
    input.initial_state.frame_id = mCurrentFrame.mnId;
    input.initial_state.timestamp = mCurrentFrame.mTimeStamp;
    input.initial_state.odom_from_body = mCurrentFrame.GetImuPose().cast<double>();
    input.initial_state.velocity_odom = mCurrentFrame.GetVelocity().cast<double>();
    input.initial_state.bias = mCurrentFrame.mImuBias;
    if(hasPrevious) {
        if(previous.state.frame_id + 1 != mCurrentFrame.mnId ||
           !mCurrentFrame.mpImuPreintegratedFrame) {
            MapVioBackend::Result completed;
            if(mOnlineMapVio->Snapshot(&completed, true)) {
                completed.tracker_state_applied =
                    completed.state.frame_id == mnOnlineMapVioAppliedFrameId;
                mCompletedOnlineMapVio.push_back(std::move(completed));
            }
            mOnlineMapVio->Reset();
            std::string gravityError;
            mOnlineMapVio->SetGravity(map->GetGravity().cast<double>(), &gravityError);
        } else {
            input.imu_from_previous.reset(new IMU::Preintegrated(
                mCurrentFrame.mpImuPreintegratedFrame));
        }
    }
    const int maximumPixels = TrackingEnvInt(
        "ROOM_MAPPING_ONLINE_MAP_VIO_PIXELS_PER_FRAME", 64, 8, 256);
    // Deterministic feature order preserves stable measurement identities.
    for(int index = 0; index < mCurrentFrame.N &&
        input.local_observations.size() < static_cast<std::size_t>(maximumPixels);
        ++index) {
        MapPoint* point = mCurrentFrame.mvpMapPoints[index];
        if(!point || point->isBad() || point->IsPersistentMapPoint() ||
           point->GetMap() != map || mCurrentFrame.mvbOutlier[index] ||
           (mCurrentFrame.Nleft >= 0 && index >= mCurrentFrame.Nleft)) continue;
        const Eigen::Vector3f position = point->GetWorldPos();
        if(!position.allFinite()) continue;
        const cv::KeyPoint& key = mCurrentFrame.Nleft >= 0
            ? mCurrentFrame.mvKeys[index] : mCurrentFrame.mvKeysUn[index];
        if(key.octave < 0 || key.octave >= static_cast<int>(
               mCurrentFrame.mvInvLevelSigma2.size())) continue;
        MapVioBackend::LocalObservation observation;
        observation.measurement_id = (static_cast<uint64_t>(mCurrentFrame.mnId)
            << 32) | static_cast<uint32_t>(index);
        observation.landmark_id = point->mnId;
        observation.pixel = Eigen::Vector2d(key.pt.x, key.pt.y);
        observation.initial_point_odom = position.cast<double>();
        const double uncertainty = mpCamera->uncertainty2(observation.pixel);
        observation.inverse_variance = mCurrentFrame.mvInvLevelSigma2[key.octave] /
            std::max(1e-3, uncertainty);
        input.local_observations.push_back(observation);
    }
    if(mbCurrentMapRelativeObservation &&
       mnCurrentMapRelativeObservationGeneration == mnVisualRecoveryEpoch) {
        input.has_map_anchor = true;
        input.map_anchor = mCurrentMapRelativeObservation;
        mOnlineMapVioSourceId = input.map_anchor.source_id;
    }
    MapVioBackend::Result result;
    std::string error;
    if(!mOnlineMapVio->Process(input, &result, &error, false)) {
        if(TrackingEnvFlag("ROOM_MAPPING_ONLINE_MAP_VIO_DEBUG", false))
            std::cerr << "[Tracking] online VIO rejected frame="
                      << mCurrentFrame.mnId << " reason=" << error << std::endl;
        // Preserve Tracker on rejection and retain the finished segment.
        // A missing/invalid raw interval cannot be silently skipped by the
        // next frame, so restart from its finite local state next time.
        MapVioBackend::Result completed;
        if(mOnlineMapVio->Snapshot(&completed, true)) {
            completed.tracker_state_applied =
                completed.state.frame_id == mnOnlineMapVioAppliedFrameId;
            mCompletedOnlineMapVio.push_back(std::move(completed));
        }
        mOnlineMapVio->Reset();
        mnOnlineMapVioAppliedFrameId = MapVioBackend::kInvalidId;
        return;
    }
    if(!result.optimization_performed) return;
    ApplyOnlineMapVioResult(result, map, input.imu_from_previous != nullptr);
}

bool Tracking::FlushOnlineMapVio(std::string* error)
{
    Map* map = mpAtlas ? mpAtlas->GetCurrentMap() : nullptr;
    if(!map || !UsesOnlineRelativeMapVio()) return true;
    std::unique_lock<std::mutex> mapLock(map->mMutexMapUpdate);
    std::lock_guard<std::mutex> backendLock(mMutexOnlineMapVio);
    MapVioBackend::Result snapshot;
    if(!mOnlineMapVio || !mOnlineMapVio->Snapshot(&snapshot, false)) return true;
    const bool compatible = mnOnlineMapVioMapId == map->GetId() &&
        map->IsSameWorldRevision(mnOnlineMapVioCoordinateRevision) &&
        mnOnlineMapVioRecoveryEpoch == mnVisualRecoveryEpoch &&
        snapshot.state.frame_id == mCurrentFrame.mnId;
    if(snapshot.pending_frames == 0) {
        // An already solved interval needs no flush, including when scanning
        // ended on a lost frame. Only synchronize its alignment while the
        // current map, world and frame still belong to that interval.
        if(compatible) PersistOnlineMapReprojections(snapshot, map, true);
        return true;
    }
    if(!compatible) {
        if(error) *error = "pending VIO segment changed coordinate/frame before flush";
        return false;
    }
    MapVioBackend::Result result;
    if(!mOnlineMapVio->Flush(&result, error, false)) return false;
    ApplyOnlineMapVioResult(result, map, true);
    PersistOnlineMapReprojections(result, map, true);
    // At scan end mLastFrame aliases the final input frame.
    if(mLastFrame.mnId == mCurrentFrame.mnId) mLastFrame = Frame(mCurrentFrame);
    return true;
}

void Tracking::ApplyOnlineMapVioResult(const MapVioBackend::Result& result,
                                      Map* map, bool has_imu)
{
    PersistOnlineMapReprojections(result, map);
    const uint64_t mapId = map->GetId();
    const uint64_t revision = map->GetCoordinateRevisionEpoch();
    mnOnlineMapVioCoordinateRevision = revision;
    if(!result.state_prior_valid) {
        // The first gauge frame is exactly the existing finite Tracker state.
        mnOnlineMapVioAppliedFrameId = result.state.frame_id;
        return;
    }

    // Release shallow aliases of the replaced Tracker prior exactly once.
    ConstraintPoseImu* stalePrior = mCurrentFrame.mpcpi;
    if(stalePrior) {
        for(Frame* frame : LiveFrameAliases(
                {&mCurrentFrame, &mLastFrame, &mInitialFrame}))
            if(frame->mpcpi == stalePrior) frame->mpcpi = nullptr;
        delete stalePrior;
    }
    const auto applyFrameState = [](Frame* frame, const MapVioBackend::State& state) {
        frame->SetImuPoseVelocity(state.odom_from_body.rotationMatrix().cast<float>(),
            state.odom_from_body.translation().cast<float>(),
            state.velocity_odom.cast<float>());
        frame->mImuBias = state.bias;
        frame->mPredBias = state.bias;
    };
    applyFrameState(&mCurrentFrame, result.state);
    mnOnlineMapVioAppliedFrameId = result.state.frame_id;
    if(has_imu) mbCurrentPoseHeldThisFrame = false;
    mLastBias = result.state.bias;
    mCurrentFrame.mpcpi = new ConstraintPoseImu(
        result.state.odom_from_body.rotationMatrix(),
        result.state.odom_from_body.translation(), result.state.velocity_odom,
        Eigen::Vector3d(result.state.bias.bwx, result.state.bias.bwy,
                        result.state.bias.bwz),
        Eigen::Vector3d(result.state.bias.bax, result.state.bias.bay,
                        result.state.bias.baz),
        result.state_prior_information, result.state_prior_gradient);
    mnLastFrameImuPriorFrameId = mCurrentFrame.mnId;
    mnLastFrameImuPriorMapId = mapId;
    mnLastFrameImuPriorMapRevision = revision;
    std::unordered_map<uint64_t, const MapVioBackend::State*> states;
    for(const auto& state : result.window_states) states.emplace(state.frame_id, &state);
    const auto last = states.find(mLastFrame.mnId);
    if(last != states.end()) applyFrameState(&mLastFrame, *last->second);
    // Window keyframes and their landmarks share the same local world. Keep
    // projection tracking and scan-end mapping consistent with corrected VI.
    std::unordered_map<KeyFrame*,Sophus::SE3f> correctedKeyframes;
    std::vector<KeyFrame*> windowKeyframes = map->GetAllKeyFrames();
    const std::size_t installedKeyframes = windowKeyframes.size();
    std::unordered_set<KeyFrame*> knownKeyframes(windowKeyframes.begin(),
                                                windowKeyframes.end());
    // CreateNewKeyFrame() runs before this correction. Its newest keyframe
    // can still be in LocalMapping's queue and absent from Map's set. Include
    // those references and their pending temporal chain without taking the
    // queue mutex while holding the map-update lock. Otherwise the current
    // Frame is corrected but the keyframe copied from it keeps stale pose,
    // velocity and bias, and later mapping starts from a different state.
    for(KeyFrame* reference : {mpLastKeyFrame, mpReferenceKF,
                             mCurrentFrame.mpReferenceKF,
                             mLastFrame.mpReferenceKF}) {
        for(KeyFrame* pending = reference;
            pending && pending->GetMap() == map &&
                knownKeyframes.insert(pending).second;
            pending = pending->mPrevKF)
            windowKeyframes.push_back(pending);
    }
    std::size_t correctedPendingKeyframes = 0;
    for(std::size_t keyframeIndex = 0;
        keyframeIndex < windowKeyframes.size(); ++keyframeIndex) {
        KeyFrame* keyframe = windowKeyframes[keyframeIndex];
        if(!keyframe || keyframe->isBad() || keyframe->GetMap() != map) continue;
        const auto found = states.find(keyframe->mnFrameId);
        if(found == states.end()) continue;
        const auto& state = *found->second;
        const Sophus::SE3d cameraFromLocal = (state.odom_from_body *
            mpImuCalib->mTbc.cast<double>()).inverse();
        const Sophus::SE3f correctedPose = cameraFromLocal.cast<float>();
        const Sophus::SE3f oldPose = keyframe->GetPose();
        // A numerically unchanged pose does not require scanning its points.
        // Velocity and bias still receive every accepted backend revision.
        if((oldPose.matrix()-correctedPose.matrix()).norm() > 1e-7f)
            correctedKeyframes.emplace(keyframe,correctedPose.inverse()*oldPose);
        keyframe->SetPose(correctedPose);
        keyframe->SetVelocity(state.velocity_odom.cast<float>());
        keyframe->SetNewBias(state.bias);
        if(keyframeIndex >= installedKeyframes) ++correctedPendingKeyframes;
    }
    // Final export reconstructs old rows from these offsets and the latest
    // reference KF. Store each accepted window state relative to its now
    // corrected reference, so a later BA/revision does not silently restore
    // the frame's older, pre-window solution. Only this local Map's history
    // is rewritten; timestamps and tracking reliability remain unchanged.
    std::unordered_map<double, const MapVioBackend::State*> historicalStates;
    for(const auto& state : result.window_states)
        historicalStates.emplace(state.timestamp, &state);
    std::size_t correctedHistoryRows = 0;
    auto referenceIt = mlpReferences.begin();
    auto timestampIt = mlFrameTimes.begin();
    auto lostIt = mlbLost.begin();
    for(auto offsetIt = mlRelativeFramePoses.begin();
        offsetIt != mlRelativeFramePoses.end() &&
            referenceIt != mlpReferences.end() &&
            timestampIt != mlFrameTimes.end() && lostIt != mlbLost.end();
        ++offsetIt, ++referenceIt, ++timestampIt, ++lostIt) {
        if(*lostIt) continue;
        const auto found = historicalStates.find(*timestampIt);
        if(found == historicalStates.end()) continue;
        const Sophus::SE3f cameraFromLocal =
            (found->second->odom_from_body *
             mpImuCalib->mTbc.cast<double>()).inverse().cast<float>();
        if(BindTrajectoryFramePose(*offsetIt, *referenceIt, map,
                                   cameraFromLocal))
            ++correctedHistoryRows;
    }
    std::unordered_map<uint64_t, Eigen::Vector3d> landmarks;
    for(const auto& landmark : result.window_landmarks)
        landmarks.emplace(landmark.landmark_id, landmark.point_odom);
    std::size_t correctedGraphPoints = 0;
    for(MapPoint* point : map->GetAllMapPoints()) {
        if(!point || point->isBad() || point->IsPersistentMapPoint() ||
           point->GetMap() != map) continue;
        const auto found = landmarks.find(point->mnId);
        if(found != landmarks.end()) {
            point->SetWorldPos(found->second.cast<float>());
            point->UpdateNormalAndDepth();
            ++correctedGraphPoints;
        }
    }
    // Any revised observing KF can invalidate a point, even when its chosen
    // reference KF is outside the window. Use all actual, valid observations
    // at their latest poses; a single-reference relocation cannot preserve
    // multiview geometry after different pose corrections.
    std::unordered_set<MapPoint*> affectedPoints;
    for(const auto& entry : correctedKeyframes)
        for(MapPoint* point : entry.first->GetMapPointMatches())
            if(point) affectedPoints.insert(point);
    PostScanLocalMapSnapshot::Config correctionConfig;
    correctionConfig.refine_only_inconsistent_points = true;
    std::size_t auditedExternalPoints = 0;
    std::size_t refinedExternalPoints = 0;
    std::size_t unsupportedExternalPoints = 0;
    std::size_t relocatedSingleViewSeeds = 0;
    for(MapPoint* point : affectedPoints) {
        if(point->isBad() || point->IsPersistentMapPoint() ||
           point->GetMap() != map) continue;
        const auto optimized = landmarks.find(point->mnId);
        if(optimized != landmarks.end()) {
            // A queued KF can own a point not yet installed in Map's set.
            // The backend landmark remains authoritative in that case too.
            point->SetWorldPos(optimized->second.cast<float>());
            point->UpdateNormalAndDepth();
            continue;
        }
        ++auditedExternalPoints;
        PostScanLocalMapSnapshot::Landmark captured;
        Eigen::Vector3f corrected;
        if(!PostScanLocalMapSnapshot::CaptureLandmark(point,&captured,false) ||
           !PostScanLocalMapSnapshot::RefineLandmark(captured,correctionConfig,
                                                    &corrected)) {
            // Keep unsupported tracking geometry available for later genuine
            // observations. The identical scan snapshot audit excludes it
            // from fusion until multiview pixel/depth support is restored.
            ++unsupportedExternalPoints;
            KeyFrame* soleObserver = nullptr;
            std::size_t validObservers = 0;
            for(const auto& observation : point->GetObservations()) {
                KeyFrame* keyframe = observation.first;
                if(!keyframe || keyframe->isBad() || keyframe->GetMap() != map) continue;
                soleObserver = keyframe;
                if(++validObservers > 1) break;
            }
            const auto correction = correctedKeyframes.find(soleObserver);
            if(validObservers == 1 && correction != correctedKeyframes.end()) {
                // A true single-view seed has no measured multiview depth.
                // Preserve its sole camera coordinates for tracking only;
                // the final snapshot still requires independent KF support.
                const Eigen::Vector3f seed = correction->second*point->GetWorldPos();
                if(seed.allFinite()) {
                    point->SetWorldPos(seed);
                    point->UpdateNormalAndDepth();
                    ++relocatedSingleViewSeeds;
                }
            }
            continue;
        }
        if((corrected-captured.position).norm() > 1e-7f) {
            point->SetWorldPos(corrected);
            ++refinedExternalPoints;
        }
        point->UpdateNormalAndDepth();
    }
    // Pose correction is not physical motion. The next frame predicts from
    // the revised velocity/bias and the current 15-D prior, never mVelocity.
    mbVelocity = false;
    mVelocity = Sophus::SE3f();
    mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.GetPose());
    if(TrackingEnvFlag("ROOM_MAPPING_ONLINE_MAP_VIO_DEBUG", false))
        std::cerr << "[Tracking] online VIO applied frame=" << mCurrentFrame.mnId
                  << " window=" << result.window_states.size()
                  << " pending_keyframes=" << correctedPendingKeyframes
                  << " graph_points=" << correctedGraphPoints
                  << " external_point_audits=" << auditedExternalPoints
                  << " external_point_refits=" << refinedExternalPoints
                  << " external_point_unsupported=" << unsupportedExternalPoints
                  << " single_view_point_seeds=" << relocatedSingleViewSeeds
                  << " history_rows=" << correctedHistoryRows
                  << " anchor=" << (result.map_anchor_accepted ? 1 : 0)
                      << " relative_factors=" << result.map_relative_factors
                      << " optimization_fallback="
                      << (result.optimization_fallback ? 1 : 0)
                      << " optimization_step_scale=" << result.optimization_step_scale
                      << " velocity_mps=" << result.state.velocity_odom.norm()
                  << " relative_rmse_m=" << result.map_relative_rmse_m
                  << " current_prior=1" << std::endl;
}

void Tracking::PersistOnlineMapReprojections(const MapVioBackend::Result& result,
                                            Map* map, bool force_alignment)
{
    if(!map || !result.map_alignment_valid || !result.odom_from_map.matrix().allFinite()) return;
    std::vector<KeyFrame*> keyframes = map->GetAllKeyFrames();
    std::unordered_set<KeyFrame*> known(keyframes.begin(), keyframes.end());
    for(KeyFrame* reference : {mpLastKeyFrame, mpReferenceKF,
                              mCurrentFrame.mpReferenceKF, mLastFrame.mpReferenceKF})
        for(KeyFrame* pending = reference;
            pending && pending->GetMap() == map && known.insert(pending).second;
            pending = pending->mPrevKF) keyframes.push_back(pending);
    map->UpdateMapReprojectionAlignment(result.map_source_id,
        result.odom_from_map.cast<float>(), keyframes, force_alignment);
    Sophus::SE3f worldFromMap;
    float worldScale = 1.0f;
    if(!map->GetMapReprojectionAlignment(result.map_source_id, &worldFromMap, &worldScale)) return;
    const uint64_t revision = map->GetCoordinateRevisionEpoch();
    std::unordered_map<uint64_t, const MapVioBackend::Result::FrameMapObservations*> observations;
    for(const auto& frame : result.window_map_observations) observations.emplace(frame.frame_id, &frame);
    for(KeyFrame* keyframe : keyframes) {
        if(!keyframe || keyframe->isBad() || keyframe->GetMap() != map) continue;
        const auto found = observations.find(keyframe->mnFrameId);
        if(found == observations.end()) continue;
        if(found->second->observations.empty()) {
            GlobalPosePrior previous;
            if(keyframe->GetGlobalPosePrior(&previous) && previous.observations_only &&
               previous.observation_source_id == result.map_source_id) keyframe->ClearGlobalPosePrior();
            continue;
        }
        GlobalPosePrior prior;
        prior.observations_only = true;
        prior.observation_source_id = result.map_source_id;
        prior.Tcw = keyframe->GetPose(); // No pose edge consumes this value.
        prior.map_id = map->GetId();
        prior.coordinate_revision = revision;
        prior.frame_id = static_cast<long long>(keyframe->mnFrameId);
        prior.observations = found->second->observations;
        // One coordinate relation for every keyframe; absolute PnP poses
        // never replace native poses or enter native BA as another factor.
        prior.ApplyWorldSimilarity(worldFromMap, worldScale);
        // Tcw is bookkeeping already expressed in the native world.
        prior.Tcw = keyframe->GetPose();
        keyframe->SetGlobalPosePrior(prior);
    }
    mnOnlineMapVioCoordinateRevision = revision;
}

void Tracking::NewDataset()
{
    mnNumDataset++;
}

int Tracking::GetNumberDataset()
{
    return mnNumDataset;
}

int Tracking::GetMatchesInliers()
{
    return mnMatchesInliers;
}

bool Tracking::IsRgbdRecoveryActive() const
{
    return mbRgbdRecoveryActive || mbRgbdRecoveryFrame;
}

void Tracking::SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, string strFolder)
{
    mpSystem->SaveTrajectoryEuRoC(strFolder + strNameFile_frames);
    //mpSystem->SaveKeyFrameTrajectoryEuRoC(strFolder + strNameFile_kf);
}

void Tracking::SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, Map* pMap)
{
    mpSystem->SaveTrajectoryEuRoC(strNameFile_frames, pMap);
    if(!strNameFile_kf.empty())
        mpSystem->SaveKeyFrameTrajectoryEuRoC(strNameFile_kf, pMap);
}

float Tracking::GetImageScale()
{
    return mImageScale;
}

#ifdef REGISTER_LOOP
void Tracking::RequestStop()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopRequested = true;
}

bool Tracking::Stop()
{
    unique_lock<mutex> lock(mMutexStop);
    if(mbStopRequested && !mbNotStop)
    {
        mbStopped = true;
        cout << "Tracking STOP" << endl;
        return true;
    }

    return false;
}

bool Tracking::stopRequested()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopRequested;
}

bool Tracking::isStopped()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopped;
}

void Tracking::Release()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopped = false;
    mbStopRequested = false;
}
#endif

} //namespace ORB_SLAM
