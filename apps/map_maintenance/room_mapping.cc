#include <iostream>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <Eigen/Eigenvalues>
#include <opencv2/opencv.hpp>

#include "System.h"
#include "FrameInput.h"
#include "ImuInput.h"
#include "VideoProcessor.h"
#include "RgbdDenseMapper.h"
#include "RgbdLocalPoseRefiner.h"
#include "RgbdPriorRouteFusion.h"
#include "MapUpdater.h"
#include "MapUpdateViewer.h"
#include "Converter.h"

#include "BeliefMap.h"
#include "BeliefMapMerger.h"
#include "DeltaBuilder.h"

#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"

#include <boost/filesystem.hpp>

namespace fs_main = boost::filesystem;

static bool FileExists(const std::string& path) {
    std::ifstream f(path.c_str());
    return f.good();
}

static bool InputExists(const std::string& path) {
    boost::system::error_code error;
    return fs_main::exists(path, error) && !error;
}

static double ReadNumericSetting(const std::string& settingsPath,
                                 const std::string& key,
                                 double defaultValue) {
    cv::FileStorage settings(settingsPath, cv::FileStorage::READ);
    if (!settings.isOpened()) return defaultValue;
    cv::FileNode node = settings[key];
    if (node.empty() && key == "RGBD.DepthMapFactor") node = settings["DepthMapFactor"];
    if (node.empty() || (!node.isInt() && !node.isReal())) return defaultValue;
    const double value = node.real();
    return std::isfinite(value) ? value : defaultValue;
}

static bool ValidateImuSettings(const std::string& settingsPath,
                                std::string* error) {
    cv::FileStorage settings(settingsPath, cv::FileStorage::READ);
    const auto fail = [error](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!settings.isOpened()) return fail("cannot open settings file");

    const char* numericKeys[] = {
        "IMU.NoiseGyro", "IMU.NoiseAcc", "IMU.GyroWalk",
        "IMU.AccWalk", "IMU.Frequency"
    };
    for (const char* key : numericKeys) {
        const cv::FileNode node = settings[key];
        if (node.empty() || (!node.isInt() && !node.isReal()) ||
            !std::isfinite(node.real()) || node.real() <= 0.0) {
            return fail(std::string("missing or invalid ") + key);
        }
    }

    const cv::FileNode transformNode = settings["IMU.T_b_c1"];
    if (transformNode.empty()) return fail("missing IMU.T_b_c1");
    cv::Mat transform = transformNode.mat();
    if (transform.rows != 4 || transform.cols != 4) {
        return fail("IMU.T_b_c1 must be a 4x4 matrix");
    }
    transform.convertTo(transform, CV_64F);
    if (!cv::checkRange(transform)) {
        return fail("IMU.T_b_c1 contains non-finite values");
    }
    const cv::Mat rotation = transform(cv::Rect(0, 0, 3, 3));
    const double determinant = cv::determinant(rotation);
    if (!std::isfinite(determinant) || std::abs(determinant - 1.0) > 0.02) {
        return fail("IMU.T_b_c1 rotation is not a valid SO(3) matrix");
    }
    if (error) error->clear();
    return true;
}

static bool EnvFlagEnabled(const char* name, bool defaultValue) {
    const char* value = std::getenv(name);
    if (!value) return defaultValue;
    std::string s(value);
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    return defaultValue;
}

static int EnvIntValue(const char* name, int defaultValue, int minimum, int maximum) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return defaultValue;
    try { return std::max(minimum, std::min(maximum, std::stoi(value))); }
    catch (...) { return defaultValue; }
}

static float EnvFloatValue(const char* name, float defaultValue,
                           float minimum, float maximum) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return defaultValue;
    try {
        const float parsed = std::stof(value);
        if (!std::isfinite(parsed)) return defaultValue;
        return std::max(minimum, std::min(maximum, parsed));
    } catch (...) { return defaultValue; }
}

static std::string EnvStringValue(const char* name) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

static bool LoadRigidTransform(const std::string& path,
                               Eigen::Matrix4f* transform,
                               std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!transform) return fail("null output transform");

    std::ifstream input(path.c_str());
    if (!input.is_open()) return fail("cannot open transform file");

    Eigen::Matrix4f value;
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            if (!(input >> value(row, column))) {
                return fail("expected 16 numeric matrix entries");
            }
        }
    }
    if (!value.allFinite()) return fail("matrix contains non-finite values");

    const Eigen::Vector4f expectedLastRow(0.0f, 0.0f, 0.0f, 1.0f);
    if ((value.row(3).transpose() - expectedLastRow).norm() > 1e-4f) {
        return fail("last row must be [0 0 0 1]");
    }

    const Eigen::Matrix3f rotation = value.block<3, 3>(0, 0);
    const float determinant = rotation.determinant();
    const float orthogonalityError =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    if (!std::isfinite(determinant) ||
        std::abs(determinant - 1.0f) > 0.02f ||
        orthogonalityError > 0.03f) {
        std::ostringstream message;
        message << "rotation is not a valid SO(3): det=" << determinant
                << ", orthogonality_error=" << orthogonalityError;
        return fail(message.str());
    }

    *transform = value;
    if (error) error->clear();
    return true;
}

// Declared here because the optional GT-pose path is implemented before the
// general point-cloud helper's definition below.
static Eigen::Vector3f TransformHomogeneous(const Eigen::Matrix4f& T,
                                            const Eigen::Vector3f& p);

// TorWIC's released camera trajectories are stored as
//   frame_index tx ty tz qx qy qz qw
// where the pose is T_world_camera.  Keep this path optional so the normal
// online SLAM experiment remains unchanged; it is used for an oracle-pose
// upper-bound experiment only.
struct GroundTruthCameraPose {
    double key = 0.0;
    int frame_index = -1;
    Eigen::Matrix4f T_world_camera = Eigen::Matrix4f::Identity();
};

struct GroundTruthPoseMatch {
    ORB_SLAM3::KeyFrame* keyframe = nullptr;
    GroundTruthCameraPose pose;
    Eigen::Matrix4f original_T_world_camera = Eigen::Matrix4f::Identity();
};

struct GroundTruthPoseReport {
    size_t keyframes_total = 0;
    size_t keyframes_matched = 0;
    size_t map_points_transformed = 0;
    float map_transform_translation_m = 0.0f;
    float map_transform_rotation_deg = 0.0f;
    float camera_alignment_translation_p90_m = 0.0f;
    float camera_alignment_rotation_p90_deg = 0.0f;
};

static float PoseRotationDifferenceDegrees(const Eigen::Matrix4f& left,
                                           const Eigen::Matrix4f& right) {
    const Eigen::Matrix3f relative =
        left.block<3, 3>(0, 0) * right.block<3, 3>(0, 0).transpose();
    Eigen::Quaternionf q(relative);
    if (!q.coeffs().allFinite() || q.norm() <= 1e-6f) {
        return std::numeric_limits<float>::infinity();
    }
    q.normalize();
    const float cosine = std::max(-1.0f, std::min(1.0f,
        std::abs(q.w())));
    return 2.0f * std::acos(cosine) * 57.2957795131f;
}

static float Percentile(std::vector<float> values, float fraction) {
    values.erase(std::remove_if(values.begin(), values.end(),
        [](float value) { return !std::isfinite(value); }), values.end());
    if (values.empty()) return std::numeric_limits<float>::infinity();
    std::sort(values.begin(), values.end());
    const float bounded = std::max(0.0f, std::min(1.0f, fraction));
    const size_t index = static_cast<size_t>(std::lround(
        bounded * static_cast<float>(values.size() - 1)));
    return values[index];
}

static float Median(std::vector<float> values) {
    return Percentile(std::move(values), 0.5f);
}

static bool LoadGroundTruthCameraPoses(
    const std::string& path,
    std::vector<GroundTruthCameraPose>* poses,
    bool* indexBased,
    std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!poses || !indexBased) return fail("null output");
    std::ifstream input(path.c_str());
    if (!input.is_open()) return fail("cannot open GT pose file");

    poses->clear();
    std::string line;
    while (std::getline(input, line)) {
        const size_t comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        std::istringstream stream(line);
        double key = 0.0;
        double tx = 0.0, ty = 0.0, tz = 0.0;
        double qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
        if (!(stream >> key >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
            continue;
        }
        if (!std::isfinite(key) || !std::isfinite(tx) ||
            !std::isfinite(ty) || !std::isfinite(tz) ||
            !std::isfinite(qx) || !std::isfinite(qy) ||
            !std::isfinite(qz) || !std::isfinite(qw)) {
            return fail("GT pose file contains non-finite values");
        }
        Eigen::Quaternionf quaternion(
            static_cast<float>(qw), static_cast<float>(qx),
            static_cast<float>(qy), static_cast<float>(qz));
        if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
            return fail("GT pose file contains an invalid quaternion");
        }
        quaternion.normalize();
        GroundTruthCameraPose pose;
        pose.key = key;
        pose.frame_index = static_cast<int>(std::lround(key));
        pose.T_world_camera.setIdentity();
        pose.T_world_camera.block<3, 3>(0, 0) =
            quaternion.toRotationMatrix();
        pose.T_world_camera.block<3, 1>(0, 3) = Eigen::Vector3f(
            static_cast<float>(tx), static_cast<float>(ty),
            static_cast<float>(tz));
        poses->push_back(pose);
    }
    if (poses->empty()) return fail("GT pose file has no valid poses");

    *indexBased = true;
    for (const auto& pose : *poses) {
        if (std::abs(pose.key - std::round(pose.key)) > 1e-4) {
            *indexBased = false;
            break;
        }
    }
    std::sort(poses->begin(), poses->end(),
        [](const GroundTruthCameraPose& left,
           const GroundTruthCameraPose& right) {
            return left.key < right.key;
        });
    if (error) error->clear();
    return true;
}

static int NearestSourceFrameIndex(const std::vector<double>& timestamps,
                                   double timestamp,
                                   double sourceFps) {
    if (!timestamps.empty() && std::isfinite(timestamp)) {
        const auto upper = std::lower_bound(
            timestamps.begin(), timestamps.end(), timestamp);
        if (upper == timestamps.begin()) return 0;
        if (upper == timestamps.end()) {
            return static_cast<int>(timestamps.size() - 1);
        }
        const size_t right = static_cast<size_t>(upper - timestamps.begin());
        const size_t left = right - 1;
        return std::abs(timestamps[right] - timestamp) <
                   std::abs(timestamps[left] - timestamp)
            ? static_cast<int>(right) : static_cast<int>(left);
    }
    if (!std::isfinite(timestamp) || !std::isfinite(sourceFps) ||
        sourceFps <= 0.0) return -1;
    return static_cast<int>(std::lround(timestamp * sourceFps));
}

static const GroundTruthCameraPose* FindGroundTruthPose(
    const std::vector<GroundTruthCameraPose>& poses,
    bool indexBased,
    int sourceFrameIndex,
    double timestamp) {
    if (poses.empty()) return nullptr;
    if (indexBased && sourceFrameIndex >= 0) {
        const GroundTruthCameraPose* best = nullptr;
        int bestDistance = std::numeric_limits<int>::max();
        for (const auto& pose : poses) {
            const int distance = std::abs(pose.frame_index - sourceFrameIndex);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = &pose;
            }
        }
        // A keyframe can be a few frames away from the nearest retained
        // source frame, but a large gap indicates a route/range mismatch.
        return best && bestDistance <= 2 ? best : nullptr;
    }

    const GroundTruthCameraPose* best = nullptr;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const auto& pose : poses) {
        const double distance = std::abs(pose.key - timestamp);
        if (distance < bestDistance) {
            bestDistance = distance;
            best = &pose;
        }
    }
    return best && bestDistance <= 0.03 ? best : nullptr;
}

static bool ApplyGroundTruthCameraPoses(
    ORB_SLAM3::Map* map,
    const std::vector<GroundTruthCameraPose>& poses,
    bool indexBased,
    const std::vector<double>& sourceTimestamps,
    double sourceFps,
    GroundTruthPoseReport* report,
    std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    if (!map) return fail("null map");

    std::vector<ORB_SLAM3::KeyFrame*> keyframes;
    for (auto* keyframe : map->GetAllKeyFrames()) {
        if (keyframe && !keyframe->isBad()) keyframes.push_back(keyframe);
    }
    std::sort(keyframes.begin(), keyframes.end(),
        [](const ORB_SLAM3::KeyFrame* left,
           const ORB_SLAM3::KeyFrame* right) {
            if (left->mTimeStamp != right->mTimeStamp) {
                return left->mTimeStamp < right->mTimeStamp;
            }
            return left->mnId < right->mnId;
        });

    std::vector<GroundTruthPoseMatch> matches;
    matches.reserve(keyframes.size());
    for (auto* keyframe : keyframes) {
        const int sourceIndex = NearestSourceFrameIndex(
            sourceTimestamps, keyframe->mTimeStamp, sourceFps);
        const GroundTruthCameraPose* pose = FindGroundTruthPose(
            poses, indexBased, sourceIndex, keyframe->mTimeStamp);
        if (!pose) continue;
        GroundTruthPoseMatch match;
        match.keyframe = keyframe;
        match.pose = *pose;
        match.original_T_world_camera = keyframe->GetPoseInverse().matrix();
        matches.push_back(std::move(match));
    }
    if (report) {
        report->keyframes_total = keyframes.size();
        report->keyframes_matched = matches.size();
    }
    if (matches.empty()) return fail("no keyframes matched GT poses");
    const size_t minimumMatches = std::max<size_t>(
        1, static_cast<size_t>(std::ceil(0.80 * keyframes.size())));
    if (matches.size() < minimumMatches) {
        std::ostringstream message;
        message << "only " << matches.size() << "/" << keyframes.size()
                << " keyframes matched GT poses";
        return fail(message.str());
    }

    // Estimate the rigid change from the SLAM atlas frame to the released GT
    // frame from all camera-pose correspondences.  The GT poses themselves
    // are then installed exactly; this transform is only needed to keep the
    // sparse MapPoints/registration sidecar in the same metric frame.
    Eigen::Quaternionf accumulated(0.f, 0.f, 0.f, 0.f);
    bool haveQuaternion = false;
    std::vector<float> tx, ty, tz;
    tx.reserve(matches.size());
    ty.reserve(matches.size());
    tz.reserve(matches.size());
    Eigen::Quaternionf referenceQuaternion;
    for (const auto& match : matches) {
        const Eigen::Matrix3f deltaRotation =
            match.pose.T_world_camera.block<3, 3>(0, 0) *
            match.original_T_world_camera.block<3, 3>(0, 0).transpose();
        Eigen::Quaternionf candidate(deltaRotation);
        if (!candidate.coeffs().allFinite() || candidate.norm() <= 1e-6f) {
            continue;
        }
        candidate.normalize();
        if (!haveQuaternion) {
            referenceQuaternion = candidate;
            haveQuaternion = true;
        } else if (referenceQuaternion.dot(candidate) < 0.f) {
            candidate.coeffs() *= -1.f;
        }
        accumulated.coeffs() += candidate.coeffs();
    }
    if (!haveQuaternion || accumulated.norm() <= 1e-6f) {
        return fail("could not estimate SLAM-to-GT rotation");
    }
    accumulated.normalize();
    const Eigen::Matrix3f mapRotation = accumulated.toRotationMatrix();
    for (const auto& match : matches) {
        const Eigen::Vector3f sourceCenter =
            match.original_T_world_camera.block<3, 1>(0, 3);
        const Eigen::Vector3f targetCenter =
            match.pose.T_world_camera.block<3, 1>(0, 3);
        const Eigen::Vector3f translation =
            targetCenter - mapRotation * sourceCenter;
        tx.push_back(translation.x());
        ty.push_back(translation.y());
        tz.push_back(translation.z());
    }
    Eigen::Matrix4f mapTransform = Eigen::Matrix4f::Identity();
    mapTransform.block<3, 3>(0, 0) = mapRotation;
    mapTransform.block<3, 1>(0, 3) = Eigen::Vector3f(
        Median(tx), Median(ty), Median(tz));

    for (auto* mapPoint : map->GetAllMapPoints()) {
        if (!mapPoint || mapPoint->isBad()) continue;
        const Eigen::Vector3f oldPosition = mapPoint->GetWorldPos();
        const Eigen::Vector3f newPosition =
            TransformHomogeneous(mapTransform, oldPosition);
        if (!newPosition.allFinite()) continue;
        mapPoint->SetWorldPos(newPosition);
        const Eigen::Vector3f oldNormal = mapPoint->GetNormal();
        if (oldNormal.allFinite() && oldNormal.norm() > 1e-6f) {
            mapPoint->SetNormalVector(mapRotation * oldNormal);
        }
        if (report) ++(report->map_points_transformed);
    }

    std::vector<float> translationResiduals;
    std::vector<float> rotationResiduals;
    translationResiduals.reserve(matches.size());
    rotationResiduals.reserve(matches.size());
    for (const auto& match : matches) {
        const Eigen::Matrix4f predicted =
            mapTransform * match.original_T_world_camera;
        translationResiduals.push_back(
            (predicted.block<3, 1>(0, 3) -
             match.pose.T_world_camera.block<3, 1>(0, 3)).norm());
        rotationResiduals.push_back(PoseRotationDifferenceDegrees(
            predicted, match.pose.T_world_camera));
    }

    // Install exact camera poses only after the atlas-to-GT transform has been
    // computed.  No SLAM worker is active when this function is called.
    for (const auto& match : matches) {
        const Eigen::Matrix4f T_camera_world =
            match.pose.T_world_camera.inverse();
        match.keyframe->SetPose(Sophus::SE3f(
            T_camera_world.block<3, 3>(0, 0),
            T_camera_world.block<3, 1>(0, 3)));
    }
    for (auto* mapPoint : map->GetAllMapPoints()) {
        if (mapPoint && !mapPoint->isBad()) mapPoint->UpdateNormalAndDepth();
    }

    if (report) {
        report->map_transform_translation_m =
            mapTransform.block<3, 1>(0, 3).norm();
        report->map_transform_rotation_deg = PoseRotationDifferenceDegrees(
            mapTransform, Eigen::Matrix4f::Identity());
        report->camera_alignment_translation_p90_m =
            Percentile(std::move(translationResiduals), 0.90f);
        report->camera_alignment_rotation_p90_deg =
            Percentile(std::move(rotationResiduals), 0.90f);
    }
    if (error) error->clear();
    return true;
}

static bool ExportGroundTruthKeyframeTrajectory(
    const std::string& path,
    ORB_SLAM3::Map* map,
    const std::vector<GroundTruthCameraPose>& poses,
    bool indexBased,
    const std::vector<double>& sourceTimestamps,
    double sourceFps,
    std::string* error) {
    if (!map) {
        if (error) *error = "null map";
        return false;
    }
    std::vector<ORB_SLAM3::KeyFrame*> keyframes;
    for (auto* keyframe : map->GetAllKeyFrames()) {
        if (keyframe && !keyframe->isBad()) keyframes.push_back(keyframe);
    }
    std::sort(keyframes.begin(), keyframes.end(),
        [](const ORB_SLAM3::KeyFrame* left,
           const ORB_SLAM3::KeyFrame* right) {
            return left->mTimeStamp < right->mTimeStamp;
        });
    fs_main::path output(path);
    if (!output.parent_path().empty()) fs_main::create_directories(output.parent_path());
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open trajectory output";
        return false;
    }
    size_t written = 0;
    stream << std::fixed;
    for (auto* keyframe : keyframes) {
        const int sourceIndex = NearestSourceFrameIndex(
            sourceTimestamps, keyframe->mTimeStamp, sourceFps);
        const GroundTruthCameraPose* pose = FindGroundTruthPose(
            poses, indexBased, sourceIndex, keyframe->mTimeStamp);
        if (!pose) continue;
        const Eigen::Matrix4f& transform = pose->T_world_camera;
        Eigen::Quaternionf quaternion(transform.block<3, 3>(0, 0));
        quaternion.normalize();
        const Eigen::Vector3f translation = transform.block<3, 1>(0, 3);
        stream << std::setprecision(9) << keyframe->mTimeStamp << " "
               << translation.x() << " " << translation.y() << " "
               << translation.z() << " " << quaternion.x() << " "
               << quaternion.y() << " " << quaternion.z() << " "
               << quaternion.w() << "\n";
        ++written;
    }
    if (written == 0) {
        if (error) *error = "no matched keyframes written";
        return false;
    }
    if (error) error->clear();
    return true;
}

static ORB_SLAM3::RgbdKeyframeCorrectionVector
BuildTransientRouteCorrections(
    const ORB_SLAM3::RgbdPriorRoute& route) {
    ORB_SLAM3::RgbdKeyframeCorrectionVector corrections;
    corrections.reserve(route.frames.size());
    for (const auto& frame : route.frames) {
        if (!frame.keyframe || !frame.source_correction.allFinite()) continue;
        ORB_SLAM3::RgbdKeyframeCorrection correction;
        correction.keyframe = frame.keyframe;
        correction.correction = frame.source_correction;
        correction.support_windows = 1;
        corrections.push_back(std::move(correction));
    }
    return corrections;
}

static bool ExportDenseKeyframeTrajectory(
    const std::string& path,
    ORB_SLAM3::Map* map,
    const Eigen::Matrix4f& TClientToGlobal,
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& corrections,
    bool includeRecoveryKeyframes,
    std::string* error) {
    if (!map || !TClientToGlobal.allFinite()) {
        if (error) *error = "invalid map or client-to-global transform";
        return false;
    }

    std::unordered_map<const ORB_SLAM3::KeyFrame*, const Eigen::Matrix4f*>
        correctionByKeyframe;
    correctionByKeyframe.reserve(corrections.size());
    for (const auto& item : corrections) {
        if (item.keyframe && item.support_windows > 0 &&
            item.correction.allFinite()) {
            correctionByKeyframe[item.keyframe] = &item.correction;
        }
    }

    std::vector<ORB_SLAM3::KeyFrame*> keyframes;
    for (auto* keyframe : map->GetAllKeyFrames()) {
        if (!keyframe || keyframe->isBad()) continue;
        if (!includeRecoveryKeyframes && keyframe->mbRgbdRecoveryKeyFrame) {
            continue;
        }
        keyframes.push_back(keyframe);
    }
    std::sort(keyframes.begin(), keyframes.end(),
        [](const ORB_SLAM3::KeyFrame* left,
           const ORB_SLAM3::KeyFrame* right) {
            if (left->mTimeStamp != right->mTimeStamp) {
                return left->mTimeStamp < right->mTimeStamp;
            }
            return left->mnId < right->mnId;
        });

    fs_main::path output(path);
    if (!output.parent_path().empty()) {
        fs_main::create_directories(output.parent_path());
    }
    std::ofstream stream(path.c_str());
    if (!stream.is_open()) {
        if (error) *error = "cannot open dense trajectory output";
        return false;
    }

    size_t written = 0;
    size_t corrected = 0;
    stream << std::fixed;
    for (auto* keyframe : keyframes) {
        Eigen::Matrix4f TWorldCamera = TClientToGlobal *
            keyframe->GetPoseInverse().matrix();
        const auto found = correctionByKeyframe.find(keyframe);
        if (found != correctionByKeyframe.end()) {
            TWorldCamera = ORB_SLAM3::RgbdDenseMapper::ApplyPoseCorrection(
                TWorldCamera, *found->second);
            ++corrected;
        }
        if (!TWorldCamera.allFinite()) continue;
        Eigen::Quaternionf quaternion(TWorldCamera.block<3, 3>(0, 0));
        if (!quaternion.coeffs().allFinite() || quaternion.norm() <= 1e-6f) {
            continue;
        }
        quaternion.normalize();
        const Eigen::Vector3f translation = TWorldCamera.block<3, 1>(0, 3);
        stream << std::setprecision(9) << keyframe->mTimeStamp << " "
               << translation.x() << " " << translation.y() << " "
               << translation.z() << " " << quaternion.x() << " "
               << quaternion.y() << " " << quaternion.z() << " "
               << quaternion.w() << "\n";
        ++written;
    }
    if (written == 0) {
        if (error) *error = "no valid keyframe poses written";
        return false;
    }
    std::cout << "[RGB-D dense trajectory] keyframes=" << written
              << " corrected=" << corrected << "/" << keyframes.size()
              << " client_to_global_applied=1" << std::endl;
    if (error) error->clear();
    return true;
}

static std::string SanitizeRouteId(const std::string& value) {
    std::string output;
    output.reserve(value.size());
    bool previousSeparator = false;
    for (unsigned char character : value) {
        const bool allowed =
            (character >= 'a' && character <= 'z') ||
            (character >= 'A' && character <= 'Z') ||
            (character >= '0' && character <= '9') || character == '-';
        if (allowed) {
            output.push_back(static_cast<char>(character));
            previousSeparator = false;
        } else if (!previousSeparator && !output.empty()) {
            output.push_back('_');
            previousSeparator = true;
        }
    }
    while (!output.empty() && output.back() == '_') output.pop_back();
    return output.empty() ? std::string("route") : output;
}

static std::string ResolvePriorRouteId(const std::string& inputPath,
                                       const std::string& prefix) {
    const std::string configured = EnvStringValue("ROOM_MAPPING_RGBD_ROUTE_ID");
    if (!configured.empty()) return SanitizeRouteId(configured);

    fs_main::path path(inputPath);
    std::vector<std::string> components;
    for (int count = 0; count < 3 && !path.empty(); ++count) {
        const std::string component = path.filename().string();
        if (!component.empty()) components.push_back(component);
        path = path.parent_path();
    }
    std::reverse(components.begin(), components.end());
    std::string routeId = prefix;
    for (const std::string& component : components) {
        if (!routeId.empty()) routeId += "_";
        routeId += component;
    }
    return SanitizeRouteId(routeId);
}

static float RotationAngleDegrees(const Eigen::Matrix4f& transform) {
    const Eigen::Matrix3f block = transform.block<3, 3>(0, 0);
    const float scale = std::cbrt(std::abs(block.determinant()));
    if (!std::isfinite(scale) || scale <= 1e-6f) {
        return std::numeric_limits<float>::infinity();
    }
    const Eigen::Matrix3f rotation = block / scale;
    const float cosine = std::max(-1.0f, std::min(1.0f,
        0.5f * (rotation.trace() - 1.0f)));
    return std::acos(cosine) * 57.2957795131f;
}

static std::string DefaultRepoFor(const std::string& mapPcdPath) {
    fs_main::path p(mapPcdPath);
    fs_main::path dir = p.parent_path();
    std::string stem = p.stem().string();
    if (dir.empty()) dir = ".";
    return (dir / (stem + "_belief_repo")).string();
}

static std::string AlignmentMapFor(const std::string& mapPcdPath) {
    fs_main::path path(mapPcdPath);
    fs_main::path directory = path.parent_path();
    if (directory.empty()) directory = ".";
    return (directory / (path.stem().string() + "_alignment.pcd")).string();
}

static std::string CurrentObservedMapFor(const std::string& mapPcdPath) {
    fs_main::path path(mapPcdPath);
    fs_main::path directory = path.parent_path();
    if (directory.empty()) directory = ".";
    return (directory / (path.stem().string() + "_current.pcd")).string();
}

static std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>>
MakeSeedVoxels(const std::vector<ORB_SLAM3::ObservationDelta::Hit>& hits) {
    std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>> seeds;
    seeds.reserve(hits.size());
    for (const auto& hit : hits) {
        seeds.emplace_back(hit.key, hit.centroid, hit.descriptor);
    }
    return seeds;
}

static Eigen::Vector3f TransformHomogeneous(const Eigen::Matrix4f& T, const Eigen::Vector3f& p) {
    Eigen::Vector4f h(p.x(), p.y(), p.z(), 1.f);
    Eigen::Vector4f r = T * h;
    float w = (std::abs(r.w()) < 1e-9f) ? 1.f : r.w();
    return Eigen::Vector3f(r.x()/w, r.y()/w, r.z()/w);
}

static std::vector<ORB_SLAM3::MapUpdateViewer::CameraFrustum>
MakeViewerFrustums(const ORB_SLAM3::ObservationDelta& delta) {
    std::vector<ORB_SLAM3::MapUpdateViewer::CameraFrustum> out;
    out.reserve(delta.keyframe_views.size());
    for (const auto& view : delta.keyframe_views) {
        if (!view.has_pinhole_bounds ||
            std::abs(view.fx) < 1e-6f ||
            std::abs(view.fy) < 1e-6f) {
            continue;
        }
        const float depth = (view.max_depth > 0.f) ? view.max_depth : delta.observable_radius;
        if (depth <= 0.f) continue;

        const Eigen::Matrix4f T_camera_to_global = view.T_global_to_camera.inverse();
        ORB_SLAM3::MapUpdateViewer::CameraFrustum f;
        f.origin = view.position_in_global;

        const float xs[4] = {view.min_x, view.max_x, view.max_x, view.min_x};
        const float ys[4] = {view.min_y, view.min_y, view.max_y, view.max_y};
        for (int i = 0; i < 4; ++i) {
            Eigen::Vector3f pc(
                (xs[i] - view.cx) / view.fx * depth,
                (ys[i] - view.cy) / view.fy * depth,
                depth);
            f.corners[i] = TransformHomogeneous(T_camera_to_global, pc);
        }
        out.push_back(f);
    }
    return out;
}

// 把一个完整的 Map 按 voxel 量化，构造 SeedVoxels 输入。
// 每个体素挑桶内第一个有效描述符作为代表。
static std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>>
MakeSeedVoxels(ORB_SLAM3::Map* pMap, float voxelSize,
               const Eigen::Matrix4f& T = Eigen::Matrix4f::Identity()) {
    struct Acc { Eigen::Vector3f sum = Eigen::Vector3f::Zero(); int n = 0; cv::Mat desc; };
    std::unordered_map<ORB_SLAM3::VoxelKey, Acc, ORB_SLAM3::VoxelKeyHash> buckets;
    if (!pMap) return {};
    for (auto* mp : pMap->GetAllMapPoints()) {
        if (!mp || mp->isBad()) continue;
        Eigen::Vector3f g = ORB_SLAM3::MapUpdater::TransformPoint(mp->GetWorldPos(), T);
        auto k = ORB_SLAM3::MapUpdater::PointToVoxel(g, voxelSize);
        auto& a = buckets[k];
        a.sum += g; ++a.n;
        if (a.desc.empty()) {
            cv::Mat d = mp->GetDescriptor();
            if (!d.empty() && d.type() == CV_8U && d.total() == 32) a.desc = d.clone();
        }
    }
    std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>> out;
    out.reserve(buckets.size());
    for (auto& kv : buckets) {
        out.emplace_back(kv.first, kv.second.sum / static_cast<float>(kv.second.n), kv.second.desc);
    }
    return out;
}

struct VoxelResampleReport {
    size_t points_before = 0;
    size_t points_after = 0;
    size_t points_removed = 0;
    size_t voxels_total = 0;
    size_t voxels_resampled = 0;
    size_t voxels_protected = 0;
    size_t voxels_planar = 0;
    size_t voxels_linear = 0;
    size_t voxels_complex = 0;
    size_t voxels_scored = 0;
    size_t voxels_stable = 0;
    size_t voxels_suspect = 0;
    size_t voxels_immature = 0;
    double sum_belief = 0.0;
    double sum_precision = 0.0;
    double sum_view_coverage = 0.0;
    double sum_desc_consistency = 0.0;
    double sum_miss_ratio = 0.0;
    double sum_quality = 0.0;
    double sum_complexity = 0.0;
    double sum_target_points = 0.0;
    int adaptive_cap = 0;
    int min_target_points = 0;
    int max_target_points = 0;
};

static Eigen::Vector3f MeanPosition(const std::vector<ORB_SLAM3::MapPoint*>& points) {
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    int n = 0;
    for (auto* mp : points) {
        if (!mp || mp->isBad()) continue;
        sum += mp->GetWorldPos();
        ++n;
    }
    if (n <= 0) return Eigen::Vector3f::Zero();
    return sum / static_cast<float>(n);
}

static float ClampFloat(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

static int CountBits(uint32_t v) {
    return __builtin_popcount(v);
}

static float MissRatio(const ORB_SLAM3::BeliefVoxel& v) {
    const int obs = std::max(1, v.n_positive + v.n_negative);
    return static_cast<float>(v.n_negative) / static_cast<float>(obs);
}

struct VoxelShapeStats {
    bool valid = false;
    float linearity = 0.f;   // 线状/边缘结构倾向
    float planarity = 0.f;   // 平面结构倾向
    float scattering = 0.f;  // 三维散布/复杂结构倾向
    float detail = 0.f;      // 保留更多点的复杂度指标
};

static VoxelShapeStats EstimateVoxelShape(const std::vector<ORB_SLAM3::MapPoint*>& points,
                                          const Eigen::Vector3f& mean) {
    VoxelShapeStats stats;
    int n = 0;
    Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
    for (auto* mp : points) {
        if (!mp || mp->isBad()) continue;
        const Eigen::Vector3f d = mp->GetWorldPos() - mean;
        cov += d * d.transpose();
        ++n;
    }
    if (n < 3) return stats;
    cov /= static_cast<float>(n);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov);
    if (solver.info() != Eigen::Success) return stats;

    const Eigen::Vector3f eval = solver.eigenvalues().cwiseMax(0.f);
    const float l0 = eval.x();
    const float l1 = eval.y();
    const float l2 = eval.z();
    if (l2 < 1e-12f) return stats;

    stats.valid = true;
    stats.linearity  = ClampFloat((l2 - l1) / l2, 0.f, 1.f);
    stats.planarity  = ClampFloat((l1 - l0) / l2, 0.f, 1.f);
    stats.scattering = ClampFloat(l0 / l2, 0.f, 1.f);
    // 平面体素通常可适度压缩；线状边缘和三维散布更可能承载细节。
    stats.detail = ClampFloat(std::max(stats.linearity, 2.0f * stats.scattering)
                              + 0.35f * stats.planarity, 0.f, 1.f);
    return stats;
}

static bool ShouldProtectVoxelFromResampling(const ORB_SLAM3::BeliefVoxel& v) {
    const float belief = v.Belief();
    const int positiveRobots = CountBits(v.positive_contributor_mask);
    const int viewBins = CountBits(v.view_bins);
    const float missRatio = MissRatio(v);

    if (!v.committed) return true;
    if (belief < 0.65f) return true;                 // 疑似变化或刚被削弱
    if (v.n_negative >= 2 && missRatio > 0.35f) return true;
    if (positiveRobots < 2 && viewBins < 2) return true; // 证据仍偏单薄
    if (v.w_sum < 3.0) return true;
    return false;
}

static int AdaptiveTargetPointsForVoxel(size_t currentCount,
                                        const ORB_SLAM3::BeliefVoxel& v,
                                        const VoxelShapeStats& shape,
                                        int adaptiveCap) {
    if (adaptiveCap <= 0) return static_cast<int>(currentCount);
    if (ShouldProtectVoxelFromResampling(v)) return static_cast<int>(currentCount);

    const int minTarget = std::min(adaptiveCap, 6);
    if (adaptiveCap <= minTarget) return adaptiveCap;

    const float quality = ClampFloat(v.Quality(/*sigma_ref=*/0.05f), 0.f, 1.f);
    const float detail = shape.valid ? shape.detail : 0.55f;

    // 高质量、低复杂度的稳定平面更适合压缩；复杂/低质量区域保留更多候选点。
    float t = 0.15f + 0.70f * detail + 0.35f * (1.0f - quality);
    t = ClampFloat(t, 0.f, 1.f);
    int target = minTarget + static_cast<int>(
        std::round(t * static_cast<float>(adaptiveCap - minTarget)));

    // 多视角稳定体素可以略微降采样；复杂体素保持 cap 附近。
    if (CountBits(v.view_bins) >= 8 && quality > 0.65f && detail < 0.35f) {
        target = std::max(minTarget, target - 2);
    }
    if (detail > 0.75f) {
        target = std::max(target, static_cast<int>(std::round(0.75f * adaptiveCap)));
    }
    return std::max(minTarget, std::min(adaptiveCap, target));
}

static VoxelResampleReport ResampleVoxelPointDistribution(
        ORB_SLAM3::Map* pMap,
        const ORB_SLAM3::BeliefMap& bmap,
        float voxelSize,
        int adaptiveCap) {
    VoxelResampleReport report;
    report.adaptive_cap = adaptiveCap;
    if (!pMap || voxelSize <= 0.f || adaptiveCap <= 0) return report;

    std::unordered_map<ORB_SLAM3::VoxelKey,
                       std::vector<ORB_SLAM3::MapPoint*>,
                       ORB_SLAM3::VoxelKeyHash> buckets;

    const auto mapPoints = pMap->GetAllMapPoints();
    buckets.reserve(mapPoints.size());
    for (auto* mp : mapPoints) {
        if (!mp || mp->isBad()) continue;
        ++report.points_before;
        const auto k = ORB_SLAM3::MapUpdater::PointToVoxel(mp->GetWorldPos(), voxelSize);
        buckets[k].push_back(mp);
    }
    report.voxels_total = buckets.size();

    for (auto& kv : buckets) {
        auto& pts = kv.second;
        ORB_SLAM3::BeliefVoxel bv;
        const bool hasBelief = bmap.GetVoxel(kv.first, bv);
        if (!hasBelief) {
            ++report.voxels_protected;
            continue;
        }

        Eigen::Vector3f anchor = (bv.w_sum > 0.0) ? bv.centroid : MeanPosition(pts);
        const Eigen::Vector3f localMean = MeanPosition(pts);
        const VoxelShapeStats shape = EstimateVoxelShape(pts, localMean);
        const int targetPoints = AdaptiveTargetPointsForVoxel(pts.size(), bv, shape, adaptiveCap);

        const float quality = ClampFloat(bv.Quality(/*sigma_ref=*/0.05f), 0.f, 1.f);
        const bool suspect = (bv.Belief() < 0.65f) ||
                             (bv.n_negative >= 2 && MissRatio(bv) > 0.35f);
        const bool immature = (!bv.committed) ||
                              (CountBits(bv.positive_contributor_mask) < 2 &&
                               CountBits(bv.view_bins) < 2) ||
                              (bv.w_sum < 3.0);
        if (suspect) ++report.voxels_suspect;
        else if (immature) ++report.voxels_immature;
        else ++report.voxels_stable;

        ++report.voxels_scored;
        report.sum_belief += bv.Belief();
        report.sum_precision += bv.Precision(/*sigma_ref=*/0.05f);
        report.sum_view_coverage += bv.ViewCoverage();
        report.sum_desc_consistency += bv.DescConsistency();
        report.sum_miss_ratio += MissRatio(bv);
        report.sum_quality += quality;
        report.sum_complexity += shape.valid ? shape.detail : 0.0f;
        report.sum_target_points += targetPoints;
        if (report.min_target_points == 0 || targetPoints < report.min_target_points) {
            report.min_target_points = targetPoints;
        }
        if (targetPoints > report.max_target_points) {
            report.max_target_points = targetPoints;
        }
        if (shape.valid) {
            if (shape.scattering > 0.22f) ++report.voxels_complex;
            else if (shape.linearity > shape.planarity) ++report.voxels_linear;
            else ++report.voxels_planar;
        }

        if (targetPoints >= static_cast<int>(pts.size())) {
            if (ShouldProtectVoxelFromResampling(bv)) ++report.voxels_protected;
            continue;
        }

        std::vector<char> keep(pts.size(), 0);
        int kept = 0;

        int first = -1;
        float bestAnchorDist = std::numeric_limits<float>::max();
        for (size_t i = 0; i < pts.size(); ++i) {
            if (!pts[i] || pts[i]->isBad()) continue;
            const float d2 = (pts[i]->GetWorldPos() - anchor).squaredNorm();
            if (d2 < bestAnchorDist) {
                bestAnchorDist = d2;
                first = static_cast<int>(i);
            }
        }
        if (first >= 0) {
            keep[first] = 1;
            kept = 1;
        }

        std::vector<float> minDistToKeep(pts.size(), std::numeric_limits<float>::max());
        if (first >= 0) {
            const Eigen::Vector3f pFirst = pts[first]->GetWorldPos();
            for (size_t i = 0; i < pts.size(); ++i) {
                if (!pts[i] || pts[i]->isBad()) continue;
                minDistToKeep[i] = (pts[i]->GetWorldPos() - pFirst).squaredNorm();
            }
        }

        while (kept < targetPoints) {
            int bestIdx = -1;
            float bestMinDist = -1.f;
            for (size_t i = 0; i < pts.size(); ++i) {
                if (keep[i] || !pts[i] || pts[i]->isBad()) continue;
                if (minDistToKeep[i] > bestMinDist) {
                    bestMinDist = minDistToKeep[i];
                    bestIdx = static_cast<int>(i);
                }
            }
            if (bestIdx < 0) break;
            keep[bestIdx] = 1;
            ++kept;

            const Eigen::Vector3f pBest = pts[bestIdx]->GetWorldPos();
            for (size_t i = 0; i < pts.size(); ++i) {
                if (keep[i] || !pts[i] || pts[i]->isBad()) continue;
                minDistToKeep[i] = std::min(
                    minDistToKeep[i],
                    (pts[i]->GetWorldPos() - pBest).squaredNorm());
            }
        }

        bool removedInVoxel = false;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (keep[i] || !pts[i] || pts[i]->isBad()) continue;
            pts[i]->SetBadFlag();
            ++report.points_removed;
            removedInVoxel = true;
        }
        if (removedInVoxel) ++report.voxels_resampled;
    }

    report.points_after = report.points_before - report.points_removed;
    return report;
}

struct RgbdLocalPosePipelineConfig {
    ORB_SLAM3::RgbdLocalPoseRefinementConfig refinement;
    float sampling_voxel_m = 0.12f;
    int sampling_pixel_step = 8;
    int max_samples_per_keyframe = 6000;
    int max_points_per_window = 18000;
    int max_reference_points = 400000;
    float minimum_reference_belief = 0.65f;
    float maximum_reference_miss_ratio = 0.35f;
};

static ORB_SLAM3::RgbdPlanarPoseConfig MakeRgbdPlanarPoseConfig(
    bool defaultEnabled) {
    ORB_SLAM3::RgbdPlanarPoseConfig config;
    config.enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_PLANAR_POSE", defaultEnabled);
    config.stabilize_tilt = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_PLANAR_STABILIZE_TILT", true);
    config.minimum_keyframes = EnvIntValue(
        "ROOM_MAPPING_RGBD_PLANAR_MIN_KEYFRAMES", 10, 3, 1000);
    config.include_recovery_keyframes = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_INCLUDE_RECOVERY_KEYFRAMES", false);
    config.maximum_height_correction_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_PLANAR_MAX_HEIGHT_CORRECTION", 1.5f,
        0.01f, 5.0f);
    config.maximum_tilt_correction_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_PLANAR_MAX_TILT_CORRECTION", 4.0f,
        0.0f, 20.0f);
    return config;
}

static RgbdLocalPosePipelineConfig MakeRgbdLocalPoseConfig(float voxelSize) {
    RgbdLocalPosePipelineConfig output;
    auto& config = output.refinement;
    config.enabled = EnvFlagEnabled("ROOM_MAPPING_RGBD_LOCAL_POSE", true);
    config.window_keyframes = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_WINDOW", 24, 4, 100);
    config.window_step = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_WINDOW_STEP", 12, 2, 50);
    config.minimum_matches = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_MATCHES", 100, 20, 5000);
    config.maximum_iterations = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_ITERATIONS", 15, 1, 50);
    config.maximum_correspondence_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_DISTANCE",
        std::max(0.25f, 4.0f * voxelSize), 0.05f, 1.0f);
    config.huber_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_HUBER", 0.08f, 0.005f, 0.5f);
    config.minimum_inlier_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_INLIER_RATIO", 0.15f, 0.01f, 1.0f);
    config.maximum_correction_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_TRANSLATION", 0.25f, 0.01f, 1.0f);
    config.maximum_rotation_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_ROTATION", 1.5f, 0.1f, 10.0f);
    config.minimum_improvement_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_IMPROVEMENT", 0.004f, 0.0f, 0.2f);
    config.accepted_residual_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ACCEPTED_RESIDUAL", 0.12f, 0.01f, 0.5f);
    config.trim_quantile = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_TRIM", 0.75f, 0.3f, 1.0f);
    config.temporal_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_TEMPORAL_REG", 0.35f, 0.0f, 10.0f);
    config.use_point_to_plane = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_LOCAL_POINT_TO_PLANE", true);
    config.normal_neighbors = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_NORMAL_NEIGHBORS", 12, 6, 50);
    config.maximum_normal_curvature = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_NORMAL_CURVATURE", 0.12f, 0.005f, 0.5f);
    config.minimum_normal_match_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_NORMAL_RATIO", 0.55f, 0.1f, 1.0f);
    config.point_to_plane_damping = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_DAMPING", 1e-4f, 1e-8f, 0.1f);
    config.minimum_point_to_plane_rank = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_PLANE_RANK", 3, 1, 6);
    config.point_to_plane_min_eigen_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_EIGEN_RATIO", 1e-5f, 1e-8f, 0.1f);
    config.trajectory_smoothing_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_TRAJECTORY_SMOOTHING", true);
    config.trajectory_velocity_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_TRAJECTORY_VELOCITY_REG", 1.0f, 0.0f, 100.0f);
    config.trajectory_acceleration_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_TRAJECTORY_ACCELERATION_REG", 3.0f, 0.0f, 100.0f);
    config.trajectory_max_interpolation_gap_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_TRAJECTORY_MAX_GAP", 24, 0, 500);
    config.frame_pose_graph_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH", true);
    config.frame_pose_graph_iterations = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_ITERATIONS", 4, 1, 12);
    config.frame_pose_graph_min_matches = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MIN_MATCHES", 40, 12, 1000);
    config.frame_pose_graph_max_correspondence_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_DISTANCE", 0.20f, 0.03f, 0.50f);
    config.frame_pose_graph_huber_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_HUBER", 0.05f, 0.003f, 0.20f);
    config.frame_pose_graph_trim_quantile = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_TRIM", 0.75f, 0.30f, 1.0f);
    config.frame_pose_graph_identity_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_IDENTITY_REG", 0.08f, 0.0f, 10.0f);
    config.frame_pose_graph_odometry_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_ODOM_REG", 0.80f, 0.0f, 20.0f);
    config.frame_pose_graph_acceleration_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_ACCEL_REG", 2.0f, 0.0f, 50.0f);
    config.frame_pose_graph_rotation_smoothness_scale = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_ROTATION_SMOOTHNESS", 6.0f,
        1.0f, 50.0f);
    config.frame_pose_graph_pairwise_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIRWISE", true);
    config.frame_pose_graph_pairwise_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIR_WEIGHT", 0.80f, 0.0f, 20.0f);
    config.frame_pose_graph_pairwise_min_matches = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIR_MIN_MATCHES", 30, 12, 1000);
    config.frame_pose_graph_pairwise_max_correspondence_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIR_DISTANCE", 0.18f,
        0.03f, 0.50f);
    config.frame_pose_graph_pairwise_huber_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIR_HUBER", 0.04f,
        0.003f, 0.20f);
    config.frame_pose_graph_pairwise_trim_quantile = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIR_TRIM", 0.70f, 0.30f, 1.0f);
    config.frame_pose_graph_pairwise_max_median_residual_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_PAIR_MAX_RESIDUAL", 0.06f,
        0.005f, 0.25f);
    config.frame_pose_graph_loop_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP", true);
    config.frame_pose_graph_loop_regularization = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_WEIGHT", 1.20f,
        0.0f, 20.0f);
    config.frame_pose_graph_loop_min_temporal_separation = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_MIN_GAP", 18, 3, 1000);
    config.frame_pose_graph_loop_max_edges_per_frame = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_MAX_EDGES", 2, 1, 12);
    config.frame_pose_graph_loop_search_radius_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_RADIUS", 1.50f,
        0.10f, 10.0f);
    config.frame_pose_graph_loop_submap_radius_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_SUBMAP_RADIUS", 3, 0, 12);
    config.frame_pose_graph_loop_submap_voxel_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_SUBMAP_VOXEL", 0.08f,
        0.02f, 0.30f);
    config.frame_pose_graph_loop_submap_max_points = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_SUBMAP_MAX_POINTS", 4000,
        200, 20000);
    config.frame_pose_graph_loop_min_matches = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_MIN_MATCHES", 150, 20, 4000);
    config.frame_pose_graph_loop_max_correspondence_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_DISTANCE", 0.20f,
        0.03f, 0.50f);
    config.frame_pose_graph_loop_huber_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_HUBER", 0.03f,
        0.003f, 0.20f);
    config.frame_pose_graph_loop_trim_quantile = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_TRIM", 0.65f,
        0.30f, 1.0f);
    config.frame_pose_graph_loop_max_median_residual_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_MAX_RESIDUAL", 0.08f,
        0.005f, 0.20f);
    config.frame_pose_graph_loop_min_symmetric_overlap = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_MIN_OVERLAP", 0.12f,
        0.01f, 1.0f);
    config.frame_pose_graph_loop_supported_rotation_p90_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ROTATION_P90", 2.0f,
        0.1f, 5.0f);
    config.frame_pose_graph_loop_supported_displacement_p90_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_DISPLACEMENT_P90", 0.28f,
        0.01f, 0.75f);
    config.frame_pose_graph_loop_min_supported_edge_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_MIN_EDGE_RATIO", 0.25f,
        0.0f, 1.0f);
    config.frame_pose_graph_loop_endpoint_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ENDPOINT", false);
    config.frame_pose_graph_loop_endpoint_band_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ENDPOINT_BAND", 6, 1, 30);
    config.frame_pose_graph_loop_endpoint_search_radius_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ENDPOINT_RADIUS", 4.0f,
        0.20f, 10.0f);
    config.frame_pose_graph_loop_endpoint_max_yaw_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ENDPOINT_MAX_YAW", 20.0f,
        0.0f, 45.0f);
    config.frame_pose_graph_loop_endpoint_displacement_p90_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ENDPOINT_DISPLACEMENT_P90",
        2.50f, 0.10f, 5.0f);
    config.frame_pose_graph_loop_endpoint_rotation_p90_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_LOOP_ENDPOINT_ROTATION_P90", 8.0f,
        0.1f, 20.0f);
    config.frame_pose_graph_max_step_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MAX_STEP", 0.04f, 0.001f, 0.20f);
    config.frame_pose_graph_max_step_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MAX_STEP_ROTATION", 0.35f,
        0.01f, 2.0f);
    config.frame_pose_graph_min_supported_frame_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MIN_FRAME_RATIO", 0.25f,
        0.0f, 1.0f);
    config.frame_pose_graph_min_improvement_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MIN_GAIN", 0.0005f, 0.0f, 0.05f);
    config.frame_pose_graph_min_improvement_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MIN_GAIN_RATIO", 0.02f,
        0.0f, 1.0f);
    config.frame_pose_graph_max_displacement_p90_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MAX_P90", 0.18f, 0.01f, 0.50f);
    config.frame_pose_graph_max_rotation_p90_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MAX_ROTATION_P90", 1.0f,
        0.05f, 5.0f);
    config.frame_pose_graph_max_transition_p90_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MAX_TRANSITION", 0.04f,
        0.001f, 0.20f);
    config.frame_pose_graph_max_transition_p90_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FRAME_GRAPH_MAX_TRANSITION_ROTATION", 0.30f,
        0.01f, 2.0f);
    config.route_guard_enabled = true;
    config.route_min_improvement_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ROUTE_MIN_GAIN", 0.002f, 0.0f, 0.2f);
    config.route_min_improvement_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ROUTE_MIN_GAIN_RATIO", 0.05f, 0.0f, 1.0f);
    config.route_min_accepted_window_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ROUTE_MIN_WINDOW_RATIO", 0.35f, 0.0f, 1.0f);
    config.route_min_supported_frame_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ROUTE_MIN_FRAME_RATIO", 0.30f, 0.0f, 1.0f);
    config.route_max_displacement_p90_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ROUTE_MAX_P90", 0.20f, 0.01f, 1.0f);
    config.route_max_rotation_p90_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_ROUTE_MAX_ROTATION_P90", 1.20f, 0.1f, 10.0f);
    config.segmented_guard_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENTS", true);
    config.segment_min_windows = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MIN_WINDOWS", 2, 1, 10);
    config.segment_taper_keyframes = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_TAPER", 8, 1, 40);
    config.segment_min_improvement_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MIN_GAIN", 0.002f, 0.0f, 0.2f);
    config.segment_min_improvement_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MIN_GAIN_RATIO", 0.05f, 0.0f, 1.0f);
    config.segment_max_displacement_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MAX_TRANSLATION", 0.18f, 0.01f, 1.0f);
    config.segment_max_rotation_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MAX_ROTATION", 1.10f, 0.1f, 10.0f);
    config.segment_max_transition_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MAX_TRANSITION", 0.08f, 0.005f, 0.5f);
    config.segment_max_transition_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_SEGMENT_MAX_TRANSITION_ROTATION", 0.60f, 0.05f, 5.0f);

    config.bootstrap_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_POSE", true);
    config.bootstrap_block_keyframes = EnvIntValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_BLOCK", 12, 4, 50);
    config.bootstrap_history_blocks = EnvIntValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_HISTORY", 3, 1, 8);
    config.bootstrap_max_points_per_block = EnvIntValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_MAX_POINTS", 12000, 1000, 100000);
    config.bootstrap_voxel_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_VOXEL", 0.12f, 0.03f, 0.5f);
    config.bootstrap_max_correspondence_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_DISTANCE", 0.30f, 0.05f, 1.0f);
    config.bootstrap_max_transition_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_MAX_TRANSITION", 0.14f, 0.01f, 0.5f);
    config.bootstrap_max_transition_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_MAX_ROTATION", 1.0f, 0.1f, 5.0f);
    config.bootstrap_max_edge_disagreement_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_EDGE_DISAGREEMENT", 0.06f, 0.005f, 0.3f);
    config.bootstrap_max_edge_disagreement_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_BOOTSTRAP_EDGE_ROTATION", 0.50f, 0.05f, 3.0f);
    config.bootstrap_min_route_improvement_m = 0.004f;
    config.bootstrap_min_route_improvement_ratio = 0.12f;
    config.bootstrap_min_consensus_edge_ratio = 0.55f;
    config.bootstrap_max_route_displacement_p90_m = 0.20f;
    config.bootstrap_max_route_rotation_p90_deg = 1.20f;
    config.bootstrap_identity_regularization = 0.35f;

    output.sampling_voxel_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_VOXEL", 0.12f, 0.03f, 0.5f);
    output.sampling_pixel_step = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_PIXEL_STEP", 8, 2, 32);
    output.max_samples_per_keyframe = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_SAMPLES", 6000, 500, 50000);
    output.max_points_per_window = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_WINDOW_POINTS", 18000, 1000, 100000);
    output.max_reference_points = EnvIntValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_REFERENCE", 400000, 1000, 2000000);
    output.minimum_reference_belief = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MIN_REFERENCE_BELIEF", 0.65f, 0.5f, 1.0f);
    output.maximum_reference_miss_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LOCAL_MAX_REFERENCE_MISS_RATIO", 0.35f, 0.0f, 1.0f);
    return output;
}

static ORB_SLAM3::RgbdPriorFusionConfig MakeRgbdPriorFusionConfig(
    float voxelSize) {
    ORB_SLAM3::RgbdPriorFusionConfig config;
    config.enabled = EnvFlagEnabled("ROOM_MAPPING_RGBD_PRIOR_FUSION", false);
    config.optimization_iterations = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_ITERATIONS", 2, 1, 5);
    config.correction_fraction = EnvFloatValue(
        "ROOM_MAPPING_RGBD_PRIOR_CORRECTION_FRACTION", 0.35f, 0.05f, 0.50f);
    config.optimization_voxel_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_PRIOR_OPT_VOXEL",
        std::max(0.10f, 2.0f * voxelSize), 0.05f, 0.40f);
    config.max_points_per_frame = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_MAX_FRAME_POINTS", 6000, 500, 50000);
    config.max_points_per_window = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_MAX_WINDOW_POINTS", 18000, 1000, 100000);
    config.max_target_points = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_MAX_TARGET_POINTS", 400000, 10000, 2000000);
    return config;
}

static ORB_SLAM3::RgbdManhattanYawConfig MakeRgbdManhattanYawConfig() {
    ORB_SLAM3::RgbdManhattanYawConfig config;
    config.enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_MANHATTAN_YAW", false);
    config.minimum_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MIN_FRAMES", 20, 4, 10000);
    config.minimum_normals_per_frame = EnvIntValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MIN_NORMALS", 40, 10, 10000);
    config.normal_neighbors = EnvIntValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_NORMAL_NEIGHBORS", 12, 6, 50);
    config.maximum_points_per_frame = EnvIntValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MAX_POINTS", 1400, 100, 20000);
    config.normal_voxel_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_VOXEL", 0.10f, 0.03f, 0.50f);
    config.maximum_normal_curvature = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MAX_CURVATURE", 0.06f,
        0.001f, 0.50f);
    config.maximum_vertical_normal_z = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MAX_NORMAL_Z", 0.35f,
        0.05f, 0.95f);
    config.minimum_frame_strength = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MIN_STRENGTH", 0.20f,
        0.0f, 1.0f);
    config.temporal_radius_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_TEMPORAL_RADIUS", 4, 0, 50);
    config.maximum_yaw_correction_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MAX_CORRECTION", 8.0f,
        0.1f, 30.0f);
    config.maximum_yaw_transition_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_MAX_TRANSITION", 0.75f,
        0.01f, 10.0f);
    config.correction_fraction = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MANHATTAN_FRACTION", 1.0f,
        0.05f, 1.0f);
    return config;
}

static ORB_SLAM3::RgbdManhattanLateralConfig
MakeRgbdManhattanLateralConfig() {
    ORB_SLAM3::RgbdManhattanLateralConfig config;
    config.enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_MANHATTAN_LATERAL", false);
    config.minimum_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_FRAMES", 12, 4, 10000);
    config.minimum_segment_length_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_LENGTH", 2.0f, 0.25f, 100.0f);
    config.tangent_radius_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_LATERAL_TANGENT_RADIUS", 5, 1, 100);
    config.maximum_heading_residual_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MAX_HEADING", 20.0f, 1.0f, 44.0f);
    config.endpoint_taper_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_LATERAL_TAPER_FRAMES", 4, 0, 100);
    config.maximum_lateral_correction_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MAX_CORRECTION", 0.40f, 0.01f, 2.0f);
    config.maximum_lateral_transition_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MAX_TRANSITION", 0.05f,
        0.001f, 0.50f);
    config.correction_fraction = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_FRACTION", 0.75f, 0.05f, 1.0f);
    config.minimum_surface_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_SURFACE_FRAMES", 8, 4, 10000);
    config.maximum_surface_distance_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MAX_SURFACE_DISTANCE", 6.0f,
        0.50f, 20.0f);
    config.minimum_surface_residual_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_SURFACE_RESIDUAL", 0.06f,
        0.005f, 1.0f);
    config.minimum_surface_improvement_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_SURFACE_IMPROVEMENT", 0.10f,
        0.0f, 0.90f);
    config.maximum_surface_tilt_increase_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MAX_SURFACE_TILT_INCREASE", 0.25f,
        0.0f, 10.0f);
    config.surface_tilt_pass_enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_LATERAL_TILT_PASS", false);
    config.maximum_surface_tilt_correction_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_TILT_MAX_CORRECTION", 0.20f,
        0.01f, 2.0f);
    config.surface_tilt_correction_fraction = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_TILT_FRACTION", 1.0f,
        0.05f, 1.0f);
    config.minimum_surface_tilt_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_SURFACE_TILT", 1.0f,
        0.05f, 20.0f);
    config.minimum_surface_tilt_length_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_TILT_LENGTH", 4.0f,
        1.0f, 100.0f);
    config.minimum_surface_tilt_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_TILT_FRAMES", 30,
        8, 10000);
    config.minimum_surface_tilt_improvement_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MIN_TILT_IMPROVEMENT", 0.10f,
        0.01f, 10.0f);
    config.maximum_surface_scatter_increase_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_LATERAL_MAX_SCATTER_INCREASE", 0.02f,
        0.0f, 0.50f);
    return config;
}

static ORB_SLAM3::RgbdRackPlaneConfig MakeRgbdRackPlaneConfig() {
    ORB_SLAM3::RgbdRackPlaneConfig config;
    // The pass is deliberately enabled by default for RGB-D warehouse
    // routes, but every segment still has to pass its geometric guards.
    config.enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_RACK_PLANE", true);
    config.minimum_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_FRAMES", 24, 4, 10000);
    config.minimum_segment_length_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_LENGTH", 5.0f, 0.50f, 100.0f);
    config.tangent_radius_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_RACK_TANGENT_RADIUS", 5, 1, 100);
    config.maximum_heading_residual_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_HEADING", 20.0f, 1.0f, 44.0f);
    config.endpoint_taper_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_RACK_TAPER_FRAMES", 8, 0, 200);
    config.minimum_surface_frames = EnvIntValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_SURFACE_FRAMES", 18, 3, 10000);
    config.minimum_samples_per_frame = EnvIntValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_SAMPLES_FRAME", 20, 6, 10000);
    config.maximum_points_per_frame = EnvIntValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_POINTS_FRAME", 1800, 100, 20000);
    config.maximum_surface_distance_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_SURFACE_DISTANCE", 6.0f,
        0.50f, 30.0f);
    config.surface_band_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_SURFACE_BAND", 0.30f, 0.05f, 2.0f);
    config.minimum_surface_span_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_SURFACE_SPAN", 4.0f,
        0.50f, 100.0f);
    config.maximum_lateral_correction_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_LATERAL", 0.50f, 0.01f, 3.0f);
    config.maximum_yaw_correction_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_YAW", 2.0f, 0.05f, 15.0f);
    config.maximum_lateral_transition_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_LATERAL_TRANSITION", 0.05f,
        0.001f, 0.50f);
    config.maximum_yaw_transition_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_YAW_TRANSITION", 0.25f,
        0.01f, 5.0f);
    config.correction_fraction = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_FRACTION", 0.75f, 0.05f, 1.0f);
    config.minimum_residual_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_RESIDUAL", 0.06f,
        0.0f, 2.0f);
    config.minimum_improvement_ratio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_IMPROVEMENT", 0.10f,
        0.0f, 0.90f);
    config.minimum_tilt_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_TILT", 0.75f,
        0.0f, 30.0f);
    config.minimum_tilt_improvement_deg = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MIN_TILT_IMPROVEMENT", 0.15f,
        0.0f, 10.0f);
    config.maximum_scatter_increase_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_RACK_MAX_SCATTER_INCREASE", 0.02f,
        0.0f, 1.0f);
    return config;
}

static void PrintRgbdManhattanYawReport(
    const ORB_SLAM3::RgbdManhattanYawReport& report,
    const std::string& context) {
    std::cout << "[RGB-D Manhattan yaw] " << context
              << " routes=" << report.routes
              << " frames=" << report.frames_with_evidence << "/"
              << report.frames_total
              << " normals=" << report.vertical_normals
              << " axis=" << report.reference_axis_deg << " deg"
              << " yaw_p90=" << report.yaw_p90_before_deg << " -> "
              << report.yaw_p90_after_deg << " deg"
              << " corrected=" << report.frames_corrected
              << " max=" << report.maximum_yaw_correction_deg << " deg"
              << (report.applied ? " => applied" : " => skipped")
              << std::endl;
}

static void PrintRgbdManhattanLateralReport(
    const ORB_SLAM3::RgbdManhattanLateralReport& report,
    const std::string& context) {
    std::cout << "[RGB-D Manhattan lateral] " << context
              << " routes=" << report.routes
              << " segments=" << report.segments_corrected << "/"
              << report.segments_detected
              << " surface_supported=" << report.segments_surface_supported
              << " rejected=" << report.segments_rejected
              << " tilt_guarded=" << report.segments_tilt_guarded
              << " frames=" << report.frames_corrected << "/"
              << report.frames_total
              << " surface_frames=" << report.surface_frames
              << " axis=" << report.reference_axis_deg << " deg"
              << " lateral_p90=" << report.lateral_p90_before_m << " -> "
              << report.lateral_p90_after_m << " m"
              << " surface_p90=" << report.surface_p90_before_m << " -> "
              << report.surface_p90_after_m << " m"
              << " surface_tilt_p90="
              << report.surface_tilt_p90_before_deg << " -> "
              << report.surface_tilt_p90_after_deg << " deg"
              << " max=" << report.maximum_lateral_correction_m << " m"
              << " gauge=" << report.maximum_route_gauge_shift_m << " m"
              << (report.applied ? " => applied" : " => skipped")
              << std::endl;
    for (const ORB_SLAM3::RgbdManhattanLateralSegmentReport& segment :
         report.segment_reports) {
        std::cout << "  [lateral segment] route=" << segment.route_id
                  << " frames=" << segment.begin_frame << "-"
                  << segment.end_frame
                  << " surface_frames=" << segment.surface_frames
                  << " path_p90=" << segment.path_p90_before_m << " -> "
                  << segment.path_p90_after_m << " m"
                  << " surface_p90=" << segment.surface_p90_before_m << " -> "
                  << segment.surface_p90_after_m << " m"
                  << " surface_tilt="
                  << segment.surface_tilt_before_deg << " -> "
                  << segment.surface_tilt_after_deg << " deg"
                  << " max_tilt_increase="
                  << segment.maximum_surface_tilt_increase_deg << " deg"
                  << " candidate_max="
                  << segment.maximum_candidate_correction_m << " m"
                  << " => " << segment.decision << std::endl;
    }
}

static void PrintRgbdRackPlaneReport(
    const ORB_SLAM3::RgbdRackPlaneReport& report,
    const std::string& context) {
    std::cout << "[RGB-D rack plane] " << context
              << " routes=" << report.routes
              << " segments=" << report.segments_corrected << "/"
              << report.segments_detected
              << " rejected=" << report.segments_rejected
              << " frames=" << report.frames_corrected << "/"
              << report.frames_total
              << " surface_frames=" << report.surface_frames
              << " samples=" << report.surface_samples
              << " axis=" << report.reference_axis_deg << " deg"
              << " residual_p90=" << report.residual_p90_before_m << " -> "
              << report.residual_p90_after_m << " m"
              << " tilt_p90=" << report.tilt_p90_before_deg << " -> "
              << report.tilt_p90_after_deg << " deg"
              << " max=" << report.maximum_lateral_correction_m << " m/"
              << report.maximum_yaw_correction_deg << " deg"
              << " gauge=" << report.maximum_route_gauge_shift_m << " m"
              << (report.applied ? " => applied" : " => skipped")
              << std::endl;
    for (const ORB_SLAM3::RgbdRackPlaneSegmentReport& segment :
         report.segment_reports) {
        std::cout << "  [rack segment] route=" << segment.route_id
                  << " frames=" << segment.begin_frame << "-"
                  << segment.end_frame
                  << " surface_frames=" << segment.surface_frames
                  << " samples=" << segment.surface_samples
                  << " residual=" << segment.residual_p90_before_m << " -> "
                  << segment.residual_p90_after_m << " m"
                  << " tilt=" << segment.tilt_before_deg << " -> "
                  << segment.tilt_after_deg << " deg"
                  << " correction=" << segment.maximum_lateral_correction_m
                  << " m/" << segment.maximum_yaw_correction_deg << " deg"
                  << " => " << segment.decision << std::endl;
    }
}

static ORB_SLAM3::LocalPosePointVector DownsampleLocalPosePoints(
    const ORB_SLAM3::LocalPosePointVector& points,
    float voxelSize,
    int maximumPoints = 0) {
    struct Accumulator {
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        int count = 0;
    };
    std::unordered_map<ORB_SLAM3::VoxelKey, Accumulator,
                       ORB_SLAM3::VoxelKeyHash> buckets;
    buckets.reserve(points.size());
    for (const Eigen::Vector3f& point : points) {
        if (!point.allFinite()) continue;
        auto& accumulator = buckets[
            ORB_SLAM3::MapUpdater::PointToVoxel(point, voxelSize)];
        accumulator.sum += point;
        ++accumulator.count;
    }
    ORB_SLAM3::LocalPosePointVector output;
    output.reserve(buckets.size());
    for (const auto& item : buckets) {
        if (item.second.count > 0) {
            output.push_back(item.second.sum /
                static_cast<float>(item.second.count));
        }
    }
    if (maximumPoints <= 0 ||
        output.size() <= static_cast<size_t>(maximumPoints)) {
        return output;
    }
    ORB_SLAM3::LocalPosePointVector limited;
    limited.reserve(static_cast<size_t>(maximumPoints));
    const double stride = static_cast<double>(output.size()) /
                          static_cast<double>(maximumPoints);
    for (int index = 0; index < maximumPoints; ++index) {
        const size_t selected = std::min(
            output.size() - 1,
            static_cast<size_t>(std::floor(index * stride)));
        limited.push_back(output[selected]);
    }
    return limited;
}

static std::vector<Eigen::Vector3f> DownsampleRegistrationPoints(
    const std::vector<Eigen::Vector3f>& points,
    float voxelSize,
    int maximumPoints) {
    struct Accumulator {
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        int count = 0;
    };
    if (!std::isfinite(voxelSize) || voxelSize <= 0.0f) return {};

    std::unordered_map<ORB_SLAM3::VoxelKey, Accumulator,
                       ORB_SLAM3::VoxelKeyHash> buckets;
    buckets.reserve(points.size() / 4 + 1);
    for (const Eigen::Vector3f& point : points) {
        if (!point.allFinite()) continue;
        Accumulator& accumulator = buckets[
            ORB_SLAM3::MapUpdater::PointToVoxel(point, voxelSize)];
        accumulator.sum += point;
        ++accumulator.count;
    }

    using KeyedPoint = std::pair<ORB_SLAM3::VoxelKey, Eigen::Vector3f>;
    std::vector<KeyedPoint> keyedPoints;
    keyedPoints.reserve(buckets.size());
    for (const auto& item : buckets) {
        if (item.second.count <= 0) continue;
        keyedPoints.emplace_back(
            item.first,
            item.second.sum / static_cast<float>(item.second.count));
    }
    std::sort(keyedPoints.begin(), keyedPoints.end(),
        [](const KeyedPoint& left, const KeyedPoint& right) {
            if (left.first.x != right.first.x) {
                return left.first.x < right.first.x;
            }
            if (left.first.y != right.first.y) {
                return left.first.y < right.first.y;
            }
            return left.first.z < right.first.z;
        });

    const size_t outputSize = maximumPoints > 0
        ? std::min(keyedPoints.size(), static_cast<size_t>(maximumPoints))
        : keyedPoints.size();
    std::vector<Eigen::Vector3f> output;
    output.reserve(outputSize);
    if (outputSize == 0) return output;
    const double stride = static_cast<double>(keyedPoints.size()) /
                          static_cast<double>(outputSize);
    for (size_t index = 0; index < outputSize; ++index) {
        const size_t selected = std::min(
            keyedPoints.size() - 1,
            static_cast<size_t>(std::floor(
                static_cast<double>(index) * stride)));
        output.push_back(keyedPoints[selected].second);
    }
    return output;
}

template <typename T>
static std::vector<T> LimitViewerItems(const std::vector<T>& items,
                                       size_t maximumItems) {
    if (maximumItems == 0 || items.size() <= maximumItems) return items;
    std::vector<T> output;
    output.reserve(maximumItems);
    const double stride = static_cast<double>(items.size()) /
                          static_cast<double>(maximumItems);
    for (size_t index = 0; index < maximumItems; ++index) {
        const size_t selected = std::min(
            items.size() - 1,
            static_cast<size_t>(std::floor(
                static_cast<double>(index) * stride)));
        output.push_back(items[selected]);
    }
    return output;
}

static Eigen::Vector3f VoxelCenter(const ORB_SLAM3::VoxelKey& key,
                                   float voxelSize) {
    return voxelSize * Eigen::Vector3f(
        static_cast<float>(key.x) + 0.5f,
        static_cast<float>(key.y) + 0.5f,
        static_cast<float>(key.z) + 0.5f);
}

static ORB_SLAM3::RgbdKeyframeCorrectionVector MakeKeyframeCorrections(
    const ORB_SLAM3::RgbdSurfaceFrameVector& frames,
    const ORB_SLAM3::LocalPoseMatrixVector& corrections,
    const std::vector<int>& support) {
    ORB_SLAM3::RgbdKeyframeCorrectionVector output;
    if (frames.size() != corrections.size() || frames.size() != support.size()) {
        return output;
    }
    output.reserve(frames.size());
    for (size_t index = 0; index < frames.size(); ++index) {
        if (!frames[index].keyframe || support[index] <= 0 ||
            !corrections[index].allFinite()) {
            continue;
        }
        ORB_SLAM3::RgbdKeyframeCorrection item;
        item.keyframe = frames[index].keyframe;
        item.correction = corrections[index];
        item.support_windows = support[index];
        output.push_back(std::move(item));
    }
    return output;
}

static ORB_SLAM3::RgbdKeyframeCorrectionVector ComposeKeyframeCorrections(
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& first,
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& second) {
    ORB_SLAM3::RgbdKeyframeCorrectionVector output = first;
    std::unordered_map<const ORB_SLAM3::KeyFrame*, size_t> byKeyframe;
    byKeyframe.reserve(output.size() + second.size());
    for (size_t index = 0; index < output.size(); ++index) {
        if (output[index].keyframe) byKeyframe[output[index].keyframe] = index;
    }
    for (const auto& item : second) {
        if (!item.keyframe || item.support_windows <= 0 ||
            !item.correction.allFinite()) {
            continue;
        }
        const auto found = byKeyframe.find(item.keyframe);
        if (found == byKeyframe.end()) {
            byKeyframe[item.keyframe] = output.size();
            output.push_back(item);
            continue;
        }
        auto& combined = output[found->second];
        // `second` is estimated on geometry already corrected by `first`.
        combined.correction = item.correction * combined.correction;
        combined.support_windows = std::max(
            1, combined.support_windows + item.support_windows);
    }
    return output;
}

struct CorrectedSparseSidecarStats {
    size_t points_seen = 0;
    size_t points_with_correction = 0;
    size_t points_without_correction = 0;
    size_t correction_samples = 0;
    size_t correction_samples_rejected = 0;
    size_t points_rejected_by_correction_guard = 0;
    size_t points_rejected_by_envelope = 0;
    float maximum_displacement_m = 0.0f;
    float maximum_rejected_displacement_m = 0.0f;
};

static float MedianCoordinate(std::vector<float> values) {
    values.erase(std::remove_if(values.begin(), values.end(),
        [](float value) { return !std::isfinite(value); }), values.end());
    if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
    const size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    float result = values[middle];
    if ((values.size() % 2u) == 0u) {
        const auto lower = std::max_element(values.begin(),
                                            values.begin() + middle);
        if (lower != values.begin() + middle) {
            result = 0.5f * (result + *lower);
        }
    }
    return result;
}

static float SidecarMaximumPointCorrectionM() {
    // This bounds only the correction relative to T_client_to_global; a
    // legitimate global registration translation is not limited here.
    return EnvFloatValue(
        "ROOM_MAPPING_RGBD_SIDECAR_MAX_POINT_CORRECTION", 1.0f,
        0.05f, 10.0f);
}

// A MapPoint can be observed by keyframes carrying slightly different dense
// pose corrections.  Use the robust centre of all available corrected
// positions instead of arbitrarily choosing the first observation.  This
// keeps the ORB sidecar close to the dense map without mutating MapPoints.
static Eigen::Vector3f CorrectedSparseMapPointPosition(
    ORB_SLAM3::MapPoint* mapPoint,
    const Eigen::Matrix4f& clientToGlobal,
    const std::unordered_map<
        const ORB_SLAM3::KeyFrame*, const Eigen::Matrix4f*>& corrections,
    float maximumCorrectionM,
    CorrectedSparseSidecarStats* stats) {
    if (!mapPoint) return Eigen::Vector3f::Constant(
        std::numeric_limits<float>::quiet_NaN());

    const Eigen::Vector3f raw = mapPoint->GetWorldPos();
    const Eigen::Vector3f base = ORB_SLAM3::MapUpdater::TransformPoint(
        raw, clientToGlobal);
    if (!base.allFinite()) return base;
    if (stats) ++stats->points_seen;

    std::vector<Eigen::Vector3f> candidates;
    const auto observations = mapPoint->GetObservations();
    candidates.reserve(observations.size() + 1u);
    std::unordered_set<const ORB_SLAM3::KeyFrame*> visited;
    visited.reserve(observations.size() + 1u);
    for (const auto& observation : observations) {
        const ORB_SLAM3::KeyFrame* keyframe = observation.first;
        if (!keyframe || !visited.insert(keyframe).second) continue;
        const auto found = corrections.find(keyframe);
        if (found == corrections.end() || !found->second) continue;
        const Eigen::Matrix4f correctedPose =
            ORB_SLAM3::RgbdDenseMapper::ApplyPoseCorrection(
                clientToGlobal, *found->second);
        const Eigen::Vector3f corrected =
            ORB_SLAM3::MapUpdater::TransformPoint(raw, correctedPose);
        if (corrected.allFinite()) candidates.push_back(corrected);
    }

    const ORB_SLAM3::KeyFrame* reference =
        mapPoint->GetReferenceKeyFrame();
    if (reference && visited.insert(reference).second) {
        const auto found = corrections.find(reference);
        if (found != corrections.end() && found->second) {
            const Eigen::Matrix4f correctedPose =
                ORB_SLAM3::RgbdDenseMapper::ApplyPoseCorrection(
                    clientToGlobal, *found->second);
            const Eigen::Vector3f corrected =
                ORB_SLAM3::MapUpdater::TransformPoint(raw, correctedPose);
            if (corrected.allFinite()) candidates.push_back(corrected);
        }
    }

    if (candidates.empty()) {
        if (stats) ++stats->points_without_correction;
        return base;
    }

    // A bad/relocalized keyframe can carry a finite but nonsensical pose
    // correction. Reject that observation before it can move the robust
    // centre; use the uncorrected point when every observation is rejected.
    std::vector<Eigen::Vector3f> guardedCandidates;
    guardedCandidates.reserve(candidates.size());
    for (const Eigen::Vector3f& candidate : candidates) {
        const float displacement = (candidate - base).norm();
        if (!std::isfinite(displacement) ||
            (maximumCorrectionM > 0.0f &&
             displacement > maximumCorrectionM)) {
            if (stats) {
                ++stats->correction_samples_rejected;
                stats->maximum_rejected_displacement_m = std::max(
                    stats->maximum_rejected_displacement_m,
                    std::isfinite(displacement) ? displacement : 0.0f);
            }
            continue;
        }
        guardedCandidates.push_back(candidate);
    }
    if (guardedCandidates.empty()) {
        if (stats) {
            ++stats->points_rejected_by_correction_guard;
            ++stats->points_without_correction;
        }
        return base;
    }
    candidates.swap(guardedCandidates);
    if (stats) {
        ++stats->points_with_correction;
        stats->correction_samples += candidates.size();
    }

    Eigen::Vector3f robustCentre(
        MedianCoordinate([&]() {
            std::vector<float> values;
            values.reserve(candidates.size());
            for (const auto& point : candidates) values.push_back(point.x());
            return values;
        }()),
        MedianCoordinate([&]() {
            std::vector<float> values;
            values.reserve(candidates.size());
            for (const auto& point : candidates) values.push_back(point.y());
            return values;
        }()),
        MedianCoordinate([&]() {
            std::vector<float> values;
            values.reserve(candidates.size());
            for (const auto& point : candidates) values.push_back(point.z());
            return values;
        }()));
    if (!robustCentre.allFinite()) return base;

    // Discard only grossly inconsistent observation estimates.  For normal
    // one-observation points this leaves the estimate unchanged.
    std::vector<float> distances;
    distances.reserve(candidates.size());
    for (const auto& point : candidates) {
        distances.push_back((point - robustCentre).norm());
    }
    const float medianDistance = MedianCoordinate(distances);
    const float cutoff = std::max(0.03f,
        2.5f * (std::isfinite(medianDistance) ? medianDistance : 0.0f));
    Eigen::Vector3f sum = Eigen::Vector3f::Zero();
    int retained = 0;
    for (size_t index = 0; index < candidates.size(); ++index) {
        if (!std::isfinite(distances[index]) || distances[index] > cutoff) {
            continue;
        }
        sum += candidates[index];
        ++retained;
    }
    const Eigen::Vector3f result = retained > 0
        ? sum / static_cast<float>(retained) : robustCentre;
    if (maximumCorrectionM > 0.0f) {
        const float displacement = (result - base).norm();
        if (!std::isfinite(displacement) || displacement > maximumCorrectionM) {
            if (stats) {
                ++stats->points_rejected_by_correction_guard;
                stats->maximum_rejected_displacement_m = std::max(
                    stats->maximum_rejected_displacement_m,
                    std::isfinite(displacement) ? displacement : 0.0f);
            }
            return base;
        }
    }
    if (stats) {
        stats->maximum_displacement_m = std::max(
            stats->maximum_displacement_m, (result - base).norm());
    }
    return result.allFinite() ? result : base;
}

// A failed/relocalized ORB track can leave a handful of sidecar points far
// outside the dense RGB-D route.  They are especially harmful because the
// sidecar is used as the next route's registration seed.  Keep a robust
// envelope derived from committed dense geometry and discard only gross
// outliers; this is intentionally much looser than a point-to-surface filter.
struct SparseSidecarEnvelope {
    bool enabled = false;
    bool valid = false;
    Eigen::Vector3f lower = Eigen::Vector3f::Zero();
    Eigen::Vector3f upper = Eigen::Vector3f::Zero();
    float quantile = 0.005f;
    float margin_m = 0.75f;

    bool Contains(const Eigen::Vector3f& point) const {
        if (!point.allFinite()) return false;
        if (!enabled || !valid) return true;
        return (point.array() >= lower.array()).all() &&
               (point.array() <= upper.array()).all();
    }
};

static SparseSidecarEnvelope BuildSparseSidecarEnvelopeFromCoordinates(
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z,
    float voxelSize) {
    SparseSidecarEnvelope envelope;
    envelope.enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_SIDECAR_OUTLIER_FILTER", true);
    if (!envelope.enabled || x.size() < 128 ||
        x.size() != y.size() || x.size() != z.size()) {
        return envelope;
    }

    envelope.quantile = EnvFloatValue(
        "ROOM_MAPPING_RGBD_SIDECAR_OUTLIER_QUANTILE", 0.005f,
        0.0001f, 0.20f);
    const float defaultMargin = std::max(
        0.5f, std::min(1.0f, 8.0f * std::max(0.001f, voxelSize)));
    envelope.margin_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_SIDECAR_OUTLIER_MARGIN", defaultMargin,
        0.05f, 5.0f);

    const float xLow = Percentile(x, envelope.quantile);
    const float yLow = Percentile(y, envelope.quantile);
    const float zLow = Percentile(z, envelope.quantile);
    const float xHigh = Percentile(x, 1.0f - envelope.quantile);
    const float yHigh = Percentile(y, 1.0f - envelope.quantile);
    const float zHigh = Percentile(z, 1.0f - envelope.quantile);
    envelope.lower = Eigen::Vector3f(xLow, yLow, zLow) -
                     Eigen::Vector3f::Constant(envelope.margin_m);
    envelope.upper = Eigen::Vector3f(xHigh, yHigh, zHigh) +
                     Eigen::Vector3f::Constant(envelope.margin_m);
    envelope.valid = envelope.lower.allFinite() && envelope.upper.allFinite() &&
                     (envelope.lower.array() <= envelope.upper.array()).all();
    return envelope;
}

static SparseSidecarEnvelope BuildSparseSidecarEnvelopeFromSeeds(
    const std::vector<std::tuple<ORB_SLAM3::VoxelKey,
                                 Eigen::Vector3f, cv::Mat>>& seeds,
    float voxelSize) {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    const size_t maximumSamples = 500000;
    const size_t stride = std::max<size_t>(
        1, (seeds.size() + maximumSamples - 1) / maximumSamples);
    const size_t reserveCount = std::min(
        maximumSamples, (seeds.size() + stride - 1) / stride);
    x.reserve(reserveCount);
    y.reserve(reserveCount);
    z.reserve(reserveCount);
    for (size_t index = 0; index < seeds.size(); index += stride) {
        const Eigen::Vector3f& point = std::get<1>(seeds[index]);
        if (!point.allFinite()) continue;
        x.push_back(point.x());
        y.push_back(point.y());
        z.push_back(point.z());
    }
    return BuildSparseSidecarEnvelopeFromCoordinates(x, y, z, voxelSize);
}

static SparseSidecarEnvelope BuildSparseSidecarEnvelopeFromBelief(
    const ORB_SLAM3::BeliefMap& beliefMap, float voxelSize) {
    const auto geometry = beliefMap.CommittedGeometry();
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> z;
    const size_t maximumSamples = 500000;
    const size_t stride = std::max<size_t>(
        1, (geometry.size() + maximumSamples - 1) / maximumSamples);
    const size_t reserveCount = std::min(
        maximumSamples, (geometry.size() + stride - 1) / stride);
    x.reserve(reserveCount);
    y.reserve(reserveCount);
    z.reserve(reserveCount);
    for (size_t index = 0; index < geometry.size(); index += stride) {
        const Eigen::Vector3f& point = geometry[index].centroid;
        if (!point.allFinite()) continue;
        x.push_back(point.x());
        y.push_back(point.y());
        z.push_back(point.z());
    }
    return BuildSparseSidecarEnvelopeFromCoordinates(x, y, z, voxelSize);
}

static size_t FilterMapPointsByEnvelope(
    ORB_SLAM3::Map* map, const SparseSidecarEnvelope& envelope) {
    if (!map || !envelope.enabled || !envelope.valid) return 0;
    size_t removed = 0;
    for (ORB_SLAM3::MapPoint* mapPoint : map->GetAllMapPoints()) {
        if (!mapPoint || mapPoint->isBad()) continue;
        if (envelope.Contains(mapPoint->GetWorldPos())) continue;
        mapPoint->SetBadFlag();
        ++removed;
    }
    return removed;
}

// Keep the visibility model in the same frame as the dense surface.  The
// dense mapper already consumes these per-keyframe corrections, but the
// delta's camera views are also used by the merger for free-space evidence.
static size_t ApplyPoseCorrectionsToDelta(
    ORB_SLAM3::ObservationDelta& delta,
    const std::vector<ORB_SLAM3::KeyFrame*>& keyframes,
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& corrections,
    const Eigen::Matrix4f& TClientToGlobal) {
    if (delta.keyframe_views.empty() || keyframes.empty() ||
        !TClientToGlobal.allFinite()) {
        return 0;
    }

    std::unordered_map<const ORB_SLAM3::KeyFrame*, const Eigen::Matrix4f*>
        correctionByKeyframe;
    correctionByKeyframe.reserve(corrections.size());
    for (const auto& item : corrections) {
        if (item.keyframe && item.support_windows > 0 &&
            item.correction.allFinite()) {
            correctionByKeyframe[item.keyframe] = &item.correction;
        }
    }

    size_t viewIndex = 0;
    size_t corrected = 0;
    for (ORB_SLAM3::KeyFrame* keyframe : keyframes) {
        if (!keyframe || keyframe->isBad()) continue;
        if (viewIndex >= delta.keyframe_views.size()) break;

        Eigen::Matrix4f TCameraToGlobal =
            TClientToGlobal * keyframe->GetPoseInverse().matrix();
        const auto found = correctionByKeyframe.find(keyframe);
        if (found != correctionByKeyframe.end()) {
            TCameraToGlobal = ORB_SLAM3::RgbdDenseMapper::ApplyPoseCorrection(
                TCameraToGlobal, *found->second);
            ++corrected;
        }
        if (TCameraToGlobal.allFinite()) {
            auto& view = delta.keyframe_views[viewIndex];
            view.T_global_to_camera = TCameraToGlobal.inverse();
            view.position_in_global = TransformHomogeneous(
                TCameraToGlobal, Eigen::Vector3f::Zero());
            if (viewIndex < delta.kf_positions_in_global.size()) {
                delta.kf_positions_in_global[viewIndex] =
                    view.position_in_global;
            }
        }
        ++viewIndex;
    }
    return corrected;
}

static ORB_SLAM3::RgbdKeyframeCorrectionVector BuildPlanarPoseCorrections(
    ORB_SLAM3::Map* map,
    const Eigen::Matrix4f& TClientToGlobal,
    const ORB_SLAM3::RgbdPlanarPoseConfig& config,
    const std::string& context) {
    ORB_SLAM3::RgbdPlanarPoseReport report;
    auto corrections =
        ORB_SLAM3::RgbdDenseMapper::BuildPlanarPoseCorrections(
            map, TClientToGlobal, config, &report);
    if (config.enabled) {
        std::cout << "[RGB-D planar pose] " << context
                  << " keyframes=" << report.keyframes_corrected << "/"
                  << report.keyframes_total
                  << " height_span=" << report.height_span_before_m
                  << " -> " << report.height_span_after_m << " m"
                  << " reference_z=" << report.reference_height_m
                  << " tilt_p90=" << report.tilt_p90_before_deg
                  << " -> " << report.tilt_p90_after_deg << " deg"
                  << " max_correction="
                  << report.maximum_height_correction_m << " m/"
                  << report.maximum_tilt_correction_deg << " deg"
                  << (report.applied ? " => applied" : " => skipped")
                  << std::endl;
    }
    return corrections;
}

static std::vector<ORB_SLAM3::KeyFrame*> CollectGeometryKeyframes(
    ORB_SLAM3::Map* map,
    bool includeRecoveryKeyframes,
    size_t* recoverySkipped = nullptr) {
    std::vector<ORB_SLAM3::KeyFrame*> keyframes;
    if (recoverySkipped) *recoverySkipped = 0;
    if (!map) return keyframes;
    for (ORB_SLAM3::KeyFrame* keyframe : map->GetAllKeyFrames()) {
        if (!keyframe || keyframe->isBad()) continue;
        if (!includeRecoveryKeyframes && keyframe->mbRgbdRecoveryKeyFrame) {
            if (recoverySkipped) ++(*recoverySkipped);
            continue;
        }
        keyframes.push_back(keyframe);
    }
    std::sort(keyframes.begin(), keyframes.end(),
        [](const ORB_SLAM3::KeyFrame* left,
           const ORB_SLAM3::KeyFrame* right) {
            if (left->mTimeStamp != right->mTimeStamp) {
                return left->mTimeStamp < right->mTimeStamp;
            }
            return left->mnId < right->mnId;
        });
    return keyframes;
}

static ORB_SLAM3::RgbdDensePointVector BuildCorrectedCameraPath(
    ORB_SLAM3::Map* map,
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& corrections,
    bool includeRecoveryKeyframes) {
    ORB_SLAM3::RgbdDensePointVector positions;
    if (!map) return positions;

    std::unordered_map<const ORB_SLAM3::KeyFrame*, const Eigen::Matrix4f*>
        byKeyframe;
    byKeyframe.reserve(corrections.size());
    for (const auto& item : corrections) {
        if (item.keyframe && item.support_windows > 0 &&
            item.correction.allFinite()) {
            byKeyframe[item.keyframe] = &item.correction;
        }
    }

    const std::vector<ORB_SLAM3::KeyFrame*> keyframes =
        CollectGeometryKeyframes(map, includeRecoveryKeyframes);
    positions.reserve(keyframes.size());
    for (ORB_SLAM3::KeyFrame* keyframe : keyframes) {
        Eigen::Matrix4f pose = keyframe->GetPoseInverse().matrix();
        const auto found = byKeyframe.find(keyframe);
        if (found != byKeyframe.end()) {
            pose = ORB_SLAM3::RgbdDenseMapper::ApplyPoseCorrection(
                pose, *found->second);
        }
        const Eigen::Vector3f position =
            TransformHomogeneous(pose, Eigen::Vector3f::Zero());
        if (position.allFinite()) positions.push_back(position);
    }
    return positions;
}

struct RgbdDensePoseDiagnostics {
    bool frame_graph_available = false;
    ORB_SLAM3::RgbdFramePoseGraphReport frame_graph;
};

struct RgbdGeometryGateDecision {
    bool enabled = false;
    bool trusted = true;
    std::string reason = "disabled";
};

static RgbdGeometryGateDecision EvaluateRgbdGeometryGate(
    const RgbdDensePoseDiagnostics& diagnostics) {
    RgbdGeometryGateDecision decision;
    decision.enabled = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_GEOMETRY_GATE", false);
    if (!decision.enabled) return decision;

    decision.trusted = false;
    if (!diagnostics.frame_graph_available) {
        decision.reason = "frame graph report unavailable";
        return decision;
    }
    const auto& graph = diagnostics.frame_graph;
    if (!graph.attempted || !graph.accepted) {
        decision.reason = "frame graph was not accepted";
        return decision;
    }

    const int minimumLoops = EnvIntValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_LOOPS", 8, 1, 10000);
    const float minimumLoopRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_LOOP_RATIO", 0.35f, 0.0f, 1.0f);
    const float minimumFrameRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_FRAME_RATIO", 0.60f, 0.0f, 1.0f);
    const float maximumLoopResidual = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MAX_LOOP_RESIDUAL", 0.04f,
        0.001f, 0.50f);
    const float minimumLoopGainRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_LOOP_GAIN_RATIO", 0.10f,
        0.0f, 1.0f);

    // A route does not need to revisit the same place to be geometrically
    // useful.  For cross-route updates, frozen-map anchors provide the global
    // constraint while adjacent RGB-D edges verify local continuity.  The
    // old gate treated non-adjacent loop edges as mandatory, which rejected
    // valid one-pass aisle traversals even when both stronger signals agreed.
    const int minimumAnchorFrames = EnvIntValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_ANCHOR_FRAMES", 12, 1, 10000);
    const float minimumAnchorRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_ANCHOR_RATIO", 0.35f,
        0.0f, 1.0f);
    const float maximumAnchorResidual = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MAX_ANCHOR_RESIDUAL", 0.05f,
        0.001f, 0.50f);
    const float minimumAnchorGainRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_ANCHOR_GAIN_RATIO", 0.02f,
        -1.0f, 1.0f);
    const int minimumPairEdges = EnvIntValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_PAIR_EDGES", 12, 1, 10000);
    const float minimumPairRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MIN_PAIR_RATIO", 0.80f,
        0.0f, 1.0f);
    const float maximumPairResidual = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MAX_PAIR_RESIDUAL", 0.06f,
        0.001f, 0.50f);
    const float maximumPairRegressionRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MAX_PAIR_REGRESSION_RATIO", 0.25f,
        0.0f, 2.0f);
    const bool anchorPairFallback = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_PAIR_FALLBACK", true);
    const float maximumLoopRegressionRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_MAX_LOOP_REGRESSION_RATIO", 0.10f,
        0.0f, 2.0f);
    // When the pre/post loop residual is already close to zero, a tiny
    // floating-point or correspondence-selection change can produce a large
    // relative ratio.  Compare the regression against a small metric floor as
    // well, so sub-millimetre changes are not mistaken for a contradiction.
    const float loopRegressionResidualFloor = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_LOOP_REGRESSION_FLOOR", 0.01f,
        0.001f, 0.50f);

    // A route can legitimately extend beyond the part of the prior map that
    // it revisits.  In that case the number of frames with frozen-map
    // anchors is not a good proxy for the quality of the whole route.  Keep
    // the strict anchor ratio as the normal path, but permit a constrained
    // anchor-light path only when the remaining route is supported by dense
    // adjacent and loop geometry.  The latter prevents a handful of sparse
    // anchors from authorising an otherwise unconstrained trajectory.
    const bool anchorLightFallback = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_FALLBACK", true);
    const int minimumAnchorLightFrames = EnvIntValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_FRAMES",
        std::max(24, minimumAnchorFrames), 1, 10000);
    const float minimumAnchorLightRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_RATIO",
        std::max(0.20f, 0.60f * minimumAnchorRatio), 0.0f, 1.0f);
    const float minimumAnchorLightFrameRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_FRAME_RATIO",
        std::max(0.85f, minimumFrameRatio), 0.0f, 1.0f);
    const float minimumAnchorLightGainRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_GAIN_RATIO",
        std::max(0.10f, minimumAnchorGainRatio), -1.0f, 1.0f);
    const int minimumPairLightEdges = EnvIntValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_PAIR_EDGES",
        std::max(12, minimumPairEdges), 1, 10000);
    const float minimumPairLightRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_PAIR_RATIO",
        std::max(0.70f, minimumPairRatio - 0.10f), 0.0f, 1.0f);
    const float maximumPairLightResidual = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MAX_PAIR_RESIDUAL",
        std::min(0.045f, 0.75f * maximumPairResidual), 0.001f, 0.50f);
    const int minimumLoopLightEdges = EnvIntValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_LOOP_EDGES", 2,
        1, 10000);
    const float minimumLoopLightRatio = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MIN_LOOP_RATIO",
        std::max(0.25f, minimumLoopRatio), 0.0f, 1.0f);
    const float maximumLoopLightResidual = EnvFloatValue(
        "ROOM_MAPPING_RGBD_GEOMETRY_ANCHOR_LIGHT_MAX_LOOP_RESIDUAL",
        maximumLoopResidual, 0.001f, 0.50f);

    if (graph.frames_anchored <= 0 ||
        graph.supported_frame_ratio < minimumFrameRatio) {
        decision.reason = "insufficient frozen-map frame support";
        return decision;
    }

    const float anchorRatio = static_cast<float>(graph.frames_anchored) /
        static_cast<float>(std::max(1, graph.frames_total));
    const bool validAnchorResidual =
        std::isfinite(graph.median_before_m) &&
        std::isfinite(graph.median_after_m) &&
        graph.median_before_m > 1e-6f &&
        graph.median_after_m <= maximumAnchorResidual;
    const float anchorGain = validAnchorResidual
        ? (graph.median_before_m - graph.median_after_m) /
              graph.median_before_m
        : -std::numeric_limits<float>::infinity();
    const bool anchorEvidence =
        graph.frames_anchored >= minimumAnchorFrames &&
        anchorRatio >= minimumAnchorRatio &&
        validAnchorResidual && std::isfinite(anchorGain) &&
        anchorGain >= minimumAnchorGainRatio;
    const float pairRatio = static_cast<float>(
        graph.pair_edges_supported) / static_cast<float>(
            std::max(1, graph.pair_edges_total));
    bool pairEvidence =
        graph.pair_edges_supported >= minimumPairEdges &&
        graph.pair_edges_total > 0 &&
        pairRatio >= minimumPairRatio &&
        std::isfinite(graph.pair_median_after_m) &&
        graph.pair_median_after_m <= maximumPairResidual;
    if (pairEvidence && std::isfinite(graph.pair_median_before_m) &&
        graph.pair_median_before_m > 1e-6f) {
        pairEvidence = graph.pair_median_after_m <=
            graph.pair_median_before_m *
                (1.0f + maximumPairRegressionRatio);
    }
    bool pairEvidenceRelaxed =
        graph.pair_edges_supported >= minimumPairLightEdges &&
        graph.pair_edges_total > 0 &&
        pairRatio >= minimumPairLightRatio &&
        std::isfinite(graph.pair_median_after_m) &&
        graph.pair_median_after_m <= maximumPairLightResidual;
    if (pairEvidenceRelaxed && std::isfinite(graph.pair_median_before_m) &&
        graph.pair_median_before_m > 1e-6f) {
        pairEvidenceRelaxed = graph.pair_median_after_m <=
            graph.pair_median_before_m *
                (1.0f + maximumPairRegressionRatio);
    }

    const bool loopCoverageStrong =
        graph.loop_edges_supported >= minimumLoopLightEdges &&
        graph.loop_edges_candidates > 0 &&
        graph.loop_supported_edge_ratio >= minimumLoopLightRatio &&
        std::isfinite(graph.loop_median_after_m) &&
        graph.loop_median_after_m <= maximumLoopLightResidual;
    const bool anchorLightEvidence = anchorLightFallback &&
        !anchorEvidence &&
        graph.frames_anchored >= minimumAnchorLightFrames &&
        anchorRatio >= minimumAnchorLightRatio &&
        graph.supported_frame_ratio >= minimumAnchorLightFrameRatio &&
        validAnchorResidual && std::isfinite(anchorGain) &&
        anchorGain >= minimumAnchorLightGainRatio &&
        pairEvidenceRelaxed && loopCoverageStrong;
    const bool anchorCoverageAccepted = anchorEvidence || anchorLightEvidence;

    // A slightly relaxed pair ratio is safe only with the stronger
    // anchor-light evidence above.  This covers occasional rejected frame
    // pairs during RGB-D recovery without turning pairwise geometry into a
    // standalone acceptance signal.
    const bool pairEvidenceForGate = pairEvidence ||
        (anchorLightEvidence && pairEvidenceRelaxed &&
         graph.supported_frame_ratio >= minimumAnchorLightFrameRatio &&
         loopCoverageStrong);
    if (!anchorCoverageAccepted) {
        decision.reason = "insufficient validated cross-route anchors";
        return decision;
    }
    if (!pairEvidenceForGate) {
        decision.reason = "insufficient validated adjacent RGB-D geometry";
        return decision;
    }

    // The absolute loop count is useful for long routes, but it is too rigid
    // for short or highly repetitive routes: a few independently validated
    // loops can be stronger evidence than many ambiguous proposals.  Permit
    // that case only when the loop ratio, residual reduction, and frame
    // coverage all provide stronger-than-baseline evidence.
    bool adaptiveLoopCount = false;
    const bool adaptiveLoops = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_GEOMETRY_ADAPTIVE_LOOPS", true);
    if (graph.loop_edges_supported < minimumLoops && adaptiveLoops) {
        const float strongLoopRatio = std::max(minimumLoopRatio, 0.20f);
        const float strongFrameRatio = std::max(minimumFrameRatio, 0.80f);
        const float strongResidual = std::min(
            maximumLoopResidual * 0.50f, 0.02f);
        const float strongGain = std::max(minimumLoopGainRatio, 0.20f);
        const bool validResidual =
            std::isfinite(graph.loop_median_before_m) &&
            std::isfinite(graph.loop_median_after_m) &&
            graph.loop_median_before_m > 1e-6f;
        const float strongLoopGain = validResidual
            ? (graph.loop_median_before_m - graph.loop_median_after_m) /
                  graph.loop_median_before_m
            : -std::numeric_limits<float>::infinity();
        if (graph.loop_edges_supported >= 2 &&
            graph.loop_edges_candidates > 0 &&
            graph.loop_supported_edge_ratio >= strongLoopRatio &&
            graph.supported_frame_ratio >= strongFrameRatio &&
            validResidual && graph.loop_median_after_m <= strongResidual &&
            std::isfinite(strongLoopGain) && strongLoopGain >= strongGain) {
            adaptiveLoopCount = true;
        }
    }
    const bool enoughLoops = graph.loop_edges_supported >= minimumLoops;
    const bool loopRatioAccepted =
        graph.loop_supported_edge_ratio >= minimumLoopRatio;
    const bool validLoopResidual =
        std::isfinite(graph.loop_median_before_m) &&
        std::isfinite(graph.loop_median_after_m) &&
        graph.loop_median_before_m > 1e-6f &&
        graph.loop_median_after_m <= maximumLoopResidual;
    const float loopGain = validLoopResidual
        ? (graph.loop_median_before_m - graph.loop_median_after_m) /
              graph.loop_median_before_m
        : -std::numeric_limits<float>::infinity();
    const bool strictLoopEvidence =
        enoughLoops && loopRatioAccepted && validLoopResidual &&
        std::isfinite(loopGain) && loopGain >= minimumLoopGainRatio;

    if (strictLoopEvidence || adaptiveLoopCount) {
        decision.trusted = true;
        if (adaptiveLoopCount) {
            decision.reason = anchorLightEvidence
                ? "validated loop geometry with anchor-light coverage "
                  "(adaptive loop count)"
                : "validated loop geometry (adaptive loop count)";
        } else {
            decision.reason = anchorLightEvidence
                ? "validated loop geometry with anchor-light coverage"
                : "validated loop geometry";
        }
        return decision;
    }

    // Loops are optional for an aisle traversal.  If some loop candidates
    // survived, they must at least remain compatible with the anchor/pair
    // solution; a large residual or a substantial regression still quarantines
    // the route instead of silently treating contradictory evidence as absent.
    bool loopEvidenceCompatible = true;
    float loopRegression = 0.0f;
    float normalizedLoopRegression = 0.0f;
    if (graph.loop_edges_supported > 0) {
        loopRegression = graph.loop_median_after_m -
            graph.loop_median_before_m;
        const float regressionDenominator = std::max(
            graph.loop_median_before_m, loopRegressionResidualFloor);
        normalizedLoopRegression = std::isfinite(loopRegression) &&
            regressionDenominator > 1e-6f
            ? loopRegression / regressionDenominator
            : std::numeric_limits<float>::infinity();
        loopEvidenceCompatible = validLoopResidual &&
            std::isfinite(loopRegression) &&
            std::isfinite(normalizedLoopRegression) &&
            normalizedLoopRegression <= maximumLoopRegressionRatio;
    }
    if (anchorPairFallback && pairEvidenceForGate &&
        loopEvidenceCompatible) {
        decision.trusted = true;
        if (anchorLightEvidence) {
            decision.reason = graph.loop_edges_supported > 0
                ? "validated anchor-light coverage, adjacent RGB-D geometry "
                  "and loops (loop-compatible)"
                : "validated anchor-light coverage and adjacent RGB-D geometry";
        } else {
            decision.reason = graph.loop_edges_supported > 0
                ? "validated cross-route anchors and adjacent RGB-D geometry "
                  "(loop-compatible)"
                : "validated cross-route anchors and adjacent RGB-D geometry";
        }
        return decision;
    }

    if (graph.loop_edges_supported > 0 && !loopEvidenceCompatible) {
        std::ostringstream reason;
        reason << "loop geometry contradicts anchors or adjacent edges"
               << " (residual=" << graph.loop_median_before_m << " -> "
               << graph.loop_median_after_m << " m, delta="
               << loopRegression << " m, normalized_delta="
               << normalizedLoopRegression << ", limit="
               << maximumLoopRegressionRatio << ")";
        decision.reason = reason.str();
    } else if (graph.loop_edges_supported < minimumLoops) {
        decision.reason = "insufficient validated loop edges and no safe fallback";
    } else if (!loopRatioAccepted) {
        decision.reason = "loop support ratio below threshold and no safe fallback";
    } else {
        decision.reason = "loop residual did not improve sufficiently and no safe fallback";
    }
    return decision;
}

// Ordinary RGB-D updates do not enter the multi-route prior archive path.
// Still use the same guarded rack evidence on those routes, otherwise the
// dense points added by an update can be tilted even when the initial prior
// was regularized.  `frames` are sampled after the planar correction, so the
// temporary route stores only the residual (local/frame-graph) correction;
// the original planar correction is composed back when the route is exported.
static ORB_SLAM3::RgbdKeyframeCorrectionVector
RegularizeSingleRgbdUpdateRoute(
    const ORB_SLAM3::RgbdSurfaceFrameVector& frames,
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& planarCorrections,
    const ORB_SLAM3::RgbdKeyframeCorrectionVector& currentCorrections,
    const ORB_SLAM3::RgbdManhattanYawConfig& yawConfig,
    const ORB_SLAM3::RgbdManhattanLateralConfig& lateralConfig,
    const ORB_SLAM3::RgbdRackPlaneConfig& rackPlaneConfig,
    bool* applied) {
    if (applied) *applied = false;
    if (frames.empty()) return currentCorrections;

    std::unordered_map<const ORB_SLAM3::KeyFrame*,
                       const ORB_SLAM3::RgbdKeyframeCorrection*>
        planarByKeyframe;
    planarByKeyframe.reserve(planarCorrections.size());
    for (const auto& item : planarCorrections) {
        if (item.keyframe && item.support_windows > 0 &&
            item.correction.allFinite()) {
            planarByKeyframe[item.keyframe] = &item;
        }
    }

    // Recover the correction relative to the already-planarized samples.
    // ComposeKeyframeCorrections stores final = residual * planar.
    ORB_SLAM3::RgbdKeyframeCorrectionVector residualCorrections;
    residualCorrections.reserve(currentCorrections.size());
    for (const auto& item : currentCorrections) {
        if (!item.keyframe || item.support_windows <= 0 ||
            !item.correction.allFinite()) {
            continue;
        }
        Eigen::Matrix4f residual = item.correction;
        const auto base = planarByKeyframe.find(item.keyframe);
        if (base != planarByKeyframe.end() && base->second) {
            const Eigen::Matrix4f inverse =
                base->second->correction.inverse();
            if (!inverse.allFinite()) continue;
            residual = item.correction * inverse;
        }
        if (!residual.allFinite()) continue;
        ORB_SLAM3::RgbdKeyframeCorrection value = item;
        value.correction = residual;
        residualCorrections.push_back(std::move(value));
    }

    ORB_SLAM3::RgbdPriorRoute route =
        ORB_SLAM3::RgbdPriorRouteFusion::BuildRoute(
            "single_update_route", frames, residualCorrections);
    if (route.frames.empty()) return currentCorrections;

    ORB_SLAM3::RgbdPriorRouteVector routes;
    routes.push_back(std::move(route));
    bool changed = false;
    if (yawConfig.enabled) {
        const auto report = ORB_SLAM3::RgbdPriorRouteFusion::
            RegularizeManhattanYaw(routes, yawConfig);
        PrintRgbdManhattanYawReport(report, "single update route");
        changed = changed || report.applied;
    }
    if (rackPlaneConfig.enabled) {
        const auto report = ORB_SLAM3::RgbdPriorRouteFusion::
            RegularizeManhattanRackPlanes(
                routes, yawConfig, rackPlaneConfig);
        PrintRgbdRackPlaneReport(report, "single update route");
        changed = changed || report.applied;
    }
    if (lateralConfig.enabled) {
        const auto report = ORB_SLAM3::RgbdPriorRouteFusion::
            RegularizeManhattanLateralDrift(
                routes, yawConfig, lateralConfig);
        PrintRgbdManhattanLateralReport(report, "single update route");
        changed = changed || report.applied;
        if (lateralConfig.surface_tilt_pass_enabled) {
            ORB_SLAM3::RgbdManhattanLateralConfig tiltConfig =
                lateralConfig;
            tiltConfig.linear_surface_tilt_only = true;
            const auto tiltReport = ORB_SLAM3::RgbdPriorRouteFusion::
                RegularizeManhattanLateralDrift(
                    routes, yawConfig, tiltConfig);
            PrintRgbdManhattanLateralReport(
                tiltReport, "single update route surface tilt");
            changed = changed || tiltReport.applied;
        }
    }
    if (!changed) return currentCorrections;

    // Preserve corrections for keyframes with no valid sampled depth, then
    // overwrite the sampled portion with the final route correction composed
    // back into the original raw-pose frame.
    ORB_SLAM3::RgbdKeyframeCorrectionVector output = currentCorrections;
    std::unordered_map<const ORB_SLAM3::KeyFrame*, size_t> outputIndex;
    outputIndex.reserve(output.size() + routes.front().frames.size());
    for (size_t index = 0; index < output.size(); ++index) {
        if (output[index].keyframe) outputIndex[output[index].keyframe] = index;
    }
    for (const auto& frame : routes.front().frames) {
        if (!frame.keyframe || !frame.source_correction.allFinite()) continue;
        Eigen::Matrix4f fullCorrection = frame.source_correction;
        const auto base = planarByKeyframe.find(frame.keyframe);
        if (base != planarByKeyframe.end() && base->second) {
            fullCorrection = frame.source_correction *
                              base->second->correction;
        }
        if (!fullCorrection.allFinite()) continue;
        ORB_SLAM3::RgbdKeyframeCorrection value;
        value.keyframe = frame.keyframe;
        value.correction = fullCorrection;
        value.support_windows = 1;
        const auto found = outputIndex.find(frame.keyframe);
        if (found == outputIndex.end()) {
            outputIndex[frame.keyframe] = output.size();
            output.push_back(std::move(value));
        } else {
            value.support_windows = std::max(
                value.support_windows,
                output[found->second].support_windows);
            output[found->second] = std::move(value);
        }
    }
    if (applied) *applied = true;
    return output;
}

static ORB_SLAM3::RgbdKeyframeCorrectionVector RefineRgbdDensePoses(
    ORB_SLAM3::Map* map,
    const std::string& depthSource,
    double sourceFps,
    const Eigen::Matrix4f& TClientToGlobal,
    const ORB_SLAM3::RgbdDenseMapper& denseMapper,
    const ORB_SLAM3::BeliefMap* referenceBeliefMap,
    float voxelSize,
    const ORB_SLAM3::RgbdPlanarPoseConfig& planarConfig,
    RgbdDensePoseDiagnostics* diagnostics = nullptr) {
    if (diagnostics) *diagnostics = RgbdDensePoseDiagnostics();
    if (!map) return {};
    const auto planarCorrections = BuildPlanarPoseCorrections(
        map, TClientToGlobal, planarConfig,
        referenceBeliefMap ? "map update" : "initial route");
    const RgbdLocalPosePipelineConfig pipeline =
        MakeRgbdLocalPoseConfig(voxelSize);
    if (!pipeline.refinement.enabled) return planarCorrections;

    const auto frames = denseMapper.SampleSurfaceFrames(
        map, depthSource, sourceFps, TClientToGlobal,
        pipeline.sampling_pixel_step,
        pipeline.max_samples_per_keyframe,
        &planarCorrections);
    if (frames.size() < 4) {
        std::cout << "[RGB-D local pose] skipped: usable keyframes="
                  << frames.size() << std::endl;
        return planarCorrections;
    }

    std::vector<ORB_SLAM3::LocalPosePointVector> framePoints(frames.size());
    ORB_SLAM3::LocalPosePointVector framePivots;
    framePivots.reserve(frames.size());
    for (size_t index = 0; index < frames.size(); ++index) {
        ORB_SLAM3::LocalPosePointVector raw(
            frames[index].points.begin(), frames[index].points.end());
        framePoints[index] = DownsampleLocalPosePoints(
            raw, pipeline.sampling_voxel_m,
            pipeline.max_samples_per_keyframe);
        framePivots.push_back(frames[index].camera_position);
    }

    if (!referenceBeliefMap) {
        ORB_SLAM3::LocalPoseMatrixVector bootstrapCorrections(
            frames.size(), Eigen::Matrix4f::Identity());
        std::vector<int> bootstrapSupport(frames.size(), 0);
        if (pipeline.refinement.bootstrap_enabled) {
            ORB_SLAM3::RgbdBootstrapPoseReport report;
            bootstrapCorrections =
                ORB_SLAM3::RgbdBootstrapPoseRefiner::Refine(
                    framePoints, framePivots, pipeline.refinement,
                    &bootstrapSupport, &report);
            std::cout << "[RGB-D bootstrap pose] blocks=" << report.blocks_total
                      << " accepted(fwd/back)="
                      << report.forward_blocks_accepted << "/"
                      << report.backward_blocks_accepted
                      << " consensus_edges="
                      << report.bidirectional_edges_accepted
                      << " route="
                      << (report.route_accepted ? "accepted" : "fallback")
                      << " residual=" << report.median_before_m << " -> "
                      << report.median_after_m << " m"
                      << " p90=" << report.correction_p90_m << " m/"
                      << report.rotation_p90_deg << " deg" << std::endl;
        }

        const ORB_SLAM3::LocalPosePointVector emptyTarget;
        ORB_SLAM3::RgbdLocalPoseRefiner selfConsistencyRefiner(
            emptyTarget, pipeline.refinement);
        std::vector<int> graphSupport;
        ORB_SLAM3::RgbdFramePoseGraphReport graphReport;
        const auto corrections = selfConsistencyRefiner.RefineFramePoseGraph(
            framePoints, framePivots, bootstrapCorrections,
            bootstrapSupport, &graphSupport, &graphReport);
        if (diagnostics) {
            diagnostics->frame_graph_available = true;
            diagnostics->frame_graph = graphReport;
        }
        if (pipeline.refinement.frame_pose_graph_enabled) {
            std::cout << "[RGB-D bootstrap frame graph] relative_frames="
                      << graphReport.frames_relative_supported << "/"
                      << graphReport.frames_total
                      << " pairs=" << graphReport.pair_edges_supported << "/"
                      << graphReport.pair_edges_total
                      << " loops=" << graphReport.loop_edges_supported << "/"
                      << graphReport.loop_edges_candidates
                      << " residual=" << graphReport.median_before_m << " -> "
                      << graphReport.median_after_m << " m"
                      << " pair_residual="
                      << graphReport.pair_median_before_m << " -> "
                      << graphReport.pair_median_after_m << " m"
                      << " loop_residual="
                      << graphReport.loop_median_before_m << " -> "
                      << graphReport.loop_median_after_m << " m"
                      << " p90=" << graphReport.correction_p90_m << " m/"
                      << graphReport.rotation_p90_deg << " deg"
                      << (graphReport.accepted
                              ? " => accepted" : " => fallback")
                      << std::endl;
        }
        auto finalCorrections = ComposeKeyframeCorrections(
            planarCorrections,
            MakeKeyframeCorrections(frames, corrections, graphSupport));
        if (referenceBeliefMap && EnvFlagEnabled(
                "ROOM_MAPPING_RGBD_SINGLE_ROUTE_GEOMETRY", true)) {
            bool geometryApplied = false;
            finalCorrections = RegularizeSingleRgbdUpdateRoute(
                frames, planarCorrections, finalCorrections,
                MakeRgbdManhattanYawConfig(),
                MakeRgbdManhattanLateralConfig(),
                MakeRgbdRackPlaneConfig(), &geometryApplied);
            if (geometryApplied) {
                std::cout << "[RGB-D single-route geometry] final pose "
                             "corrections updated from guarded rack evidence"
                          << std::endl;
            }
        }
        return finalCorrections;
    }

    ORB_SLAM3::LocalPosePointVector reference;
    const auto snapshot = referenceBeliefMap->Snapshot();
    reference.reserve(snapshot.size());
    for (const auto& voxel : snapshot) {
        const int observations = std::max(1, voxel.n_positive + voxel.n_negative);
        const float missRatio = static_cast<float>(voxel.n_negative) /
                                static_cast<float>(observations);
        if (!voxel.committed || !voxel.centroid.allFinite() ||
            voxel.Belief() < pipeline.minimum_reference_belief ||
            missRatio > pipeline.maximum_reference_miss_ratio) {
            continue;
        }
        reference.push_back(voxel.centroid);
    }
    reference = DownsampleLocalPosePoints(
        reference, pipeline.sampling_voxel_m,
        pipeline.max_reference_points);
    ORB_SLAM3::RgbdLocalPoseRefiner refiner(
        reference, pipeline.refinement);
    if (!refiner.IsReady()) {
        std::cout << "[RGB-D local pose] skipped: stable reference="
                  << reference.size() << std::endl;
        return planarCorrections;
    }

    const int window = std::max(4, pipeline.refinement.window_keyframes);
    const int step = std::max(2, pipeline.refinement.window_step);
    const int half = window / 2;
    std::vector<int> centers;
    for (int center = 0; center < static_cast<int>(frames.size()); center += step) {
        centers.push_back(center);
    }
    if (centers.empty() || centers.back() != static_cast<int>(frames.size()) - 1) {
        centers.push_back(static_cast<int>(frames.size()) - 1);
    }

    ORB_SLAM3::RgbdLocalPoseWindowVector windows;
    windows.reserve(centers.size());
    for (int center : centers) {
        const int begin = std::max(0, center - half);
        const int end = std::min(
            static_cast<int>(frames.size()), center + half + 1);
        ORB_SLAM3::LocalPosePointVector combined;
        size_t pointCount = 0;
        for (int index = begin; index < end; ++index) {
            pointCount += framePoints[static_cast<size_t>(index)].size();
        }
        combined.reserve(pointCount);
        for (int index = begin; index < end; ++index) {
            const auto& points = framePoints[static_cast<size_t>(index)];
            combined.insert(combined.end(), points.begin(), points.end());
        }
        combined = DownsampleLocalPosePoints(
            combined, pipeline.sampling_voxel_m,
            pipeline.max_points_per_window);
        windows.push_back(refiner.RefineWindow(
            combined, center, begin, end));
    }

    std::vector<int> support;
    const auto proposed = refiner.BlendCorrections(
        framePivots, windows, &support);
    ORB_SLAM3::RgbdLocalPoseRouteReport report;
    const auto guardedCorrections = refiner.GuardRouteCorrections(
        framePivots, windows, proposed, &support, &report);
    std::cout << "[RGB-D local pose] reference=" << reference.size()
              << " windows=" << report.windows_accepted << "/"
              << report.windows_total
              << " route=" << (report.route_accepted
                    ? "accepted"
                    : (report.segmented_fallback_accepted
                        ? "segmented" : "fallback"))
              << " segments=" << report.segments_accepted
              << " segment_windows=" << report.segment_windows_accepted
              << " segment_frames=" << report.segment_frames_supported
              << " frame_support=" << 100.0f * report.supported_frame_ratio
              << "%"
              << " gain=" << 100.0f * report.residual_improvement_ratio << "%"
              << " residual=" << report.median_before_m << " -> "
              << report.median_after_m << " m"
              << " p90=" << report.correction_p90_m << " m/"
              << report.rotation_p90_deg << " deg" << std::endl;
    std::vector<int> graphSupport;
    ORB_SLAM3::RgbdFramePoseGraphReport graphReport;
    const auto corrections = refiner.RefineFramePoseGraph(
        framePoints, framePivots, guardedCorrections, support,
        &graphSupport, &graphReport);
    if (diagnostics) {
        diagnostics->frame_graph_available = true;
        diagnostics->frame_graph = graphReport;
    }
    if (pipeline.refinement.frame_pose_graph_enabled) {
        std::cout << "[RGB-D frame graph] anchors="
                  << graphReport.frames_anchored << "/"
                  << graphReport.frames_total
                  << " matches=" << graphReport.anchor_matches
                  << " pairs=" << graphReport.pair_edges_supported << "/"
                  << graphReport.pair_edges_total
                  << " pair_matches=" << graphReport.pair_matches
                  << " loops=" << graphReport.loop_edges_supported << "/"
                  << graphReport.loop_edges_candidates
                  << " loop_matches=" << graphReport.loop_matches
                  << " loop_reject="
                  << graphReport.loop_rejected_matches << "/"
                  << graphReport.loop_rejected_overlap << "/"
                  << graphReport.loop_rejected_residual << "/"
                  << graphReport.loop_rejected_rank
                  << " loop_envelope="
                  << (graphReport.loop_envelope_relaxed
                        ? "relaxed" : "base")
                  << " iterations=" << graphReport.iterations
                  << " support="
                  << 100.0f * graphReport.supported_frame_ratio << "%"
                  << " residual=" << graphReport.median_before_m << " -> "
                  << graphReport.median_after_m << " m"
                  << " pair_residual="
                  << graphReport.pair_median_before_m << " -> "
                  << graphReport.pair_median_after_m << " m"
                  << " loop_residual="
                  << graphReport.loop_median_before_m << " -> "
                  << graphReport.loop_median_after_m << " m"
                  << " gain="
                  << 100.0f * graphReport.residual_improvement_ratio << "%"
                  << " p90=" << graphReport.correction_p90_m << " m/"
                  << graphReport.rotation_p90_deg << " deg"
                  << " transition_p90="
                  << graphReport.transition_p90_m << " m/"
                  << graphReport.transition_p90_deg << " deg"
                  << (graphReport.accepted
                        ? " => accepted" : " => fallback")
                  << std::endl;
    }
    auto finalCorrections = ComposeKeyframeCorrections(
        planarCorrections,
        MakeKeyframeCorrections(frames, corrections, graphSupport));
    if (referenceBeliefMap && EnvFlagEnabled(
            "ROOM_MAPPING_RGBD_SINGLE_ROUTE_GEOMETRY", true)) {
        bool geometryApplied = false;
        finalCorrections = RegularizeSingleRgbdUpdateRoute(
            frames, planarCorrections, finalCorrections,
            MakeRgbdManhattanYawConfig(),
            MakeRgbdManhattanLateralConfig(),
            MakeRgbdRackPlaneConfig(), &geometryApplied);
        if (geometryApplied) {
            std::cout << "[RGB-D single-route geometry] final pose "
                         "corrections updated from guarded rack evidence"
                      << std::endl;
        }
    }
    return finalCorrections;
}

static void PrintUsage() {
    std::cerr << "\n===== 用法 =====\n";
    std::cerr << "【单目初始建图】：\n"
              << "  ./room_mapping <vocab> <settings> <rgb_input> <map_pcd> [voxel_size]\n";
    std::cerr << "【RGB-D 初始建图】：\n"
              << "  ./room_mapping <vocab> <settings> <rgb_input> <map_pcd> --rgbd <depth_input> [voxel_size]\n";
    std::cerr << "【RGB-D + IMU 初始建图】：\n"
              << "  ./room_mapping <vocab> <settings> <rgb_input> <map_pcd> --rgbd <depth_input> --timestamps <frame_times.txt> --imu <imu.txt> [voxel_size]\n";
    std::cerr << "【增量更新（众包 belief 通道）】：\n"
              << "  ./room_mapping <vocab> <settings> <rgb_input> <map_pcd> [--rgbd <depth_input>] [--timestamps <times.txt> --imu <imu.txt>] --update [voxel_size] [robot_id] [observable_radius] [decay_alpha] [min_contributors] [max_points_per_voxel]\n";
    std::cerr << "  rgb_input/depth_input 均可为视频、单张图片或图片目录；目录按文件名自然排序\n";
    std::cerr << "  默认体素：单目 0.3m，RGB-D 0.05m；RGB-D 深度必须已配准到 RGB\n";
    std::cerr << "  其他默认：robot=robot01, radius=5.0m, decay=1.0, min_contrib=1, adaptive_cap=24\n";
    std::cerr << "  max_points_per_voxel 是自适应重采样上限；0 可关闭 PCD 体素内点分布重采样\n";
    std::cerr << "  图片序列 FPS 默认读取 Camera.fps，可用 ROOM_MAPPING_INPUT_FPS 覆盖\n";
    std::cerr << "  IMU 文件格式：timestamp gx gy gz ax ay az；必须与真实图像时间戳共用时间轴\n";
    std::cerr << "  变化前 RGB-D 多路线联合重融需显式设置 ROOM_MAPPING_RGBD_PRIOR_FUSION=1\n";
    std::cerr << "  belief 状态目录默认在 <map_pcd 目录>/<map名>_belief_repo/\n" << std::endl;
}

int main(int argc, char** argv) {
    if (argc < 5) { PrintUsage(); return 1; }

    std::string vocPath      = argv[1];
    std::string settingsPath = argv[2];
    std::string inputPath    = argv[3];
    std::string mapPath      = argv[4];

    const double imageSequenceFps = ReadNumericSetting(
        settingsPath, "Camera.fps", 30.0);
    float depthMapFactor = static_cast<float>(ReadNumericSetting(
        settingsPath, "RGBD.DepthMapFactor", 1.0));
    if (!std::isfinite(depthMapFactor) || depthMapFactor <= 1e-6f) depthMapFactor = 1.0f;

    bool        isRgbdMode        = false;
    std::string depthSource;
    std::string timestampSource;
    std::string imuSource;
    bool        isUpdateMode      = false;
    float       voxelSize         = 0.3f;
    bool        voxelWasSpecified = false;
    std::string robotId           = "robot01";
    float       observable_radius = 5.0f;
    float       decay_alpha       = 1.0f;
    int         min_contributors  = 1;
    int         max_points_per_voxel = 24;

    int argIndex = 5;
    while (argIndex < argc) {
        const std::string option = argv[argIndex];
        if (option != "--rgbd" && option != "--timestamps" &&
            option != "--imu") {
            break;
        }
        if (argIndex + 1 >= argc) {
            std::cerr << option << " 后必须给出输入路径" << std::endl;
            PrintUsage();
            return 1;
        }
        const std::string value = argv[argIndex + 1];
        if (option == "--rgbd") {
            if (isRgbdMode) {
                std::cerr << "--rgbd 不能重复指定" << std::endl;
                return 1;
            }
            isRgbdMode = true;
            depthSource = value;
            voxelSize = 0.05f;
        } else if (option == "--timestamps") {
            if (!timestampSource.empty()) {
                std::cerr << "--timestamps 不能重复指定" << std::endl;
                return 1;
            }
            timestampSource = value;
        } else {
            if (!imuSource.empty()) {
                std::cerr << "--imu 不能重复指定" << std::endl;
                return 1;
            }
            imuSource = value;
        }
        argIndex += 2;
    }

    if (argIndex < argc) {
        std::string flag = argv[argIndex];
        if (flag == "--update") {
            isUpdateMode = true;
            ++argIndex;
            if (argc - argIndex > 6) { PrintUsage(); return 1; }
            if (argIndex < argc) {
                try { voxelSize = std::stof(argv[argIndex]); voxelWasSpecified = true; }
                catch (...) { std::cerr << "voxel_size 解析失败：" << argv[argIndex] << std::endl; return 1; }
                ++argIndex;
            }
            if (argIndex < argc) robotId = argv[argIndex++];
            if (argIndex < argc) {
                try { observable_radius = std::stof(argv[argIndex]); }
                catch (...) { std::cerr << "observable_radius 解析失败：" << argv[argIndex] << std::endl; return 1; }
                ++argIndex;
            }
            if (argIndex < argc) {
                try { decay_alpha = std::stof(argv[argIndex]); }
                catch (...) { std::cerr << "decay_alpha 解析失败：" << argv[argIndex] << std::endl; return 1; }
                ++argIndex;
            }
            if (argIndex < argc) {
                try { min_contributors = std::stoi(argv[argIndex]); }
                catch (...) { std::cerr << "min_contributors 解析失败：" << argv[argIndex] << std::endl; return 1; }
                ++argIndex;
            }
            if (argIndex < argc) {
                try { max_points_per_voxel = std::stoi(argv[argIndex]); }
                catch (...) { std::cerr << "max_points_per_voxel 解析失败：" << argv[argIndex] << std::endl; return 1; }
                ++argIndex;
            }
            if (max_points_per_voxel < 0) {
                std::cerr << "max_points_per_voxel 不能为负数；填 0 表示关闭重采样" << std::endl;
                return 1;
            }
        } else {
            if (argc - argIndex != 1) { PrintUsage(); return 1; }
            try { voxelSize = std::stof(argv[argIndex]); voxelWasSpecified = true; }
            catch (...) { std::cerr << "voxel_size 解析失败：" << argv[argIndex] << std::endl; return 1; }
            ++argIndex;
        }
    }

    if (!std::isfinite(voxelSize) || voxelSize <= 0.0f) {
        std::cerr << "voxel_size 必须是正数" << std::endl;
        return 1;
    }
    const bool isImuMode = !imuSource.empty();
    if (isImuMode && !isRgbdMode) {
        std::cerr << "当前 IMU 输入仅支持与 --rgbd 一起使用" << std::endl;
        return 1;
    }
    if (isImuMode && timestampSource.empty()) {
        std::cerr << "IMU 模式必须同时提供 --timestamps" << std::endl;
        return 1;
    }
    if (!InputExists(inputPath)) {
        std::cerr << "错误：RGB 输入不存在：" << inputPath << std::endl;
        return 1;
    }
    if (isRgbdMode && !InputExists(depthSource)) {
        std::cerr << "错误：深度输入不存在：" << depthSource << std::endl;
        return 1;
    }
    if (!timestampSource.empty() && !FileExists(timestampSource)) {
        std::cerr << "错误：图像时间戳文件不存在：" << timestampSource
                  << std::endl;
        return 1;
    }
    if (isImuMode && !FileExists(imuSource)) {
        std::cerr << "错误：IMU 文件不存在：" << imuSource << std::endl;
        return 1;
    }
    if (isImuMode) {
        std::string settingsError;
        if (!ValidateImuSettings(settingsPath, &settingsError)) {
            std::cerr << "错误：惯性配置无效：" << settingsError << std::endl;
            return 1;
        }
    }
    if (isUpdateMode && !FileExists(mapPath)) {
        std::cerr << "错误：更新模式下地图文件必须存在：" << mapPath << std::endl;
        return 1;
    }

    ORB_SLAM3::FrameInput sourceInfo(inputPath, imageSequenceFps, cv::IMREAD_COLOR);
    if (!sourceInfo.Open()) return 1;
    const double sourceFps = sourceInfo.Fps();
    std::vector<double> frameTimestamps;
    if (!timestampSource.empty()) {
        ORB_SLAM3::FrameTimestampSequence timestamps;
        std::string timestampError;
        if (!timestamps.Load(timestampSource, sourceInfo.FrameCount(),
                             &timestampError)) {
            std::cerr << "错误：图像时间戳无效：" << timestampError
                      << std::endl;
            return 1;
        }
        frameTimestamps = timestamps.Values();
        std::cout << "[main] timestamps=" << frameTimestamps.size()
                  << " measured_fps=" << timestamps.MedianFrequency()
                  << " range=[" << frameTimestamps.front() << ","
                  << frameTimestamps.back() << "]" << std::endl;
    }

    const std::string configuredGroundTruthPosePath =
        EnvStringValue("ROOM_MAPPING_GT_POSE_FILE").empty()
            ? EnvStringValue("ROOM_MAPPING_GT_POSES")
            : EnvStringValue("ROOM_MAPPING_GT_POSE_FILE");
    const bool useGroundTruthPoses = !configuredGroundTruthPosePath.empty();
    std::vector<GroundTruthCameraPose> groundTruthPoses;
    bool groundTruthPosesAreIndexBased = false;
    if (useGroundTruthPoses) {
        if (!isRgbdMode) {
            std::cerr << "错误：GT 位姿模式当前要求 RGB-D 输入" << std::endl;
            return 1;
        }
        std::string groundTruthError;
        if (!LoadGroundTruthCameraPoses(
                configuredGroundTruthPosePath, &groundTruthPoses,
                &groundTruthPosesAreIndexBased, &groundTruthError)) {
            std::cerr << "错误：GT 位姿文件无效："
                      << configuredGroundTruthPosePath << " ("
                      << groundTruthError << ")" << std::endl;
            return 1;
        }
        std::cout << "[main] oracle GT pose file="
                  << configuredGroundTruthPosePath
                  << " poses=" << groundTruthPoses.size()
                  << " key=" << (groundTruthPosesAreIndexBased
                                       ? "source-frame-index"
                                       : "timestamp")
                  << std::endl;
    }

    const bool useViewer = EnvFlagEnabled("ROOM_MAPPING_VIEWER", false);
    const ORB_SLAM3::System::eSensor sensor = isImuMode
        ? ORB_SLAM3::System::IMU_RGBD
        : (isRgbdMode ? ORB_SLAM3::System::RGBD
                      : ORB_SLAM3::System::MONOCULAR);
    std::cout << "[main] mode=" << (isImuMode ? "RGB-D-inertial"
                                      : (isRgbdMode ? "RGB-D" : "monocular"))
              << " input=" << (sourceInfo.IsImageSequence() ? "images" : "video")
              << " fps=" << sourceFps << " voxel=" << voxelSize
              << (voxelWasSpecified ? " (explicit)" : " (default)")
              << (useGroundTruthPoses ? " pose=GT-oracle" : " pose=SLAM")
              << std::endl;

    ORB_SLAM3::System SLAM(vocPath, settingsPath, sensor, useViewer);
    std::cout << "ORB-SLAM3 初始化完成，开始处理输入..." << std::endl;

    ORB_SLAM3::VideoProcessor processor(
        &SLAM, inputPath, isRgbdMode ? depthSource : std::string(),
        imageSequenceFps, frameTimestamps, imuSource);
    processor.ProcessVideo();

    // Freeze LocalMapping / LoopClosing before selecting an Atlas submap and
    // reading its keyframe poses.
    SLAM.Shutdown();
    ORB_SLAM3::Map* pNewMap = processor.SelectBestMap();
    if (!pNewMap || pNewMap->GetAllMapPoints().empty()) {
        std::cerr << "地图生成失败！" << std::endl;
        return 1;
    }
    if (isRgbdMode) {
        std::cout << "[RGB-D 当前路线] SLAM 跟踪完成，ORB MapPoint="
                  << pNewMap->GetAllMapPoints().size()
                  << "（仅用于位姿与配准；稠密表面随后由深度图生成）"
                  << std::endl;
    } else {
        std::cout << "[单目当前路线] SLAM 地图点="
                  << pNewMap->GetAllMapPoints().size() << std::endl;
    }

    GroundTruthPoseReport groundTruthReport;
    if (useGroundTruthPoses) {
        std::string groundTruthError;
        if (!ApplyGroundTruthCameraPoses(
                pNewMap, groundTruthPoses, groundTruthPosesAreIndexBased,
                frameTimestamps, sourceFps, &groundTruthReport,
                &groundTruthError)) {
            std::cerr << "[GT pose] 注入失败：" << groundTruthError << std::endl;
            return 1;
        }
        std::cout << "[GT pose] matched keyframes="
                  << groundTruthReport.keyframes_matched << "/"
                  << groundTruthReport.keyframes_total
                  << " transformed MapPoints="
                  << groundTruthReport.map_points_transformed
                  << " atlas_to_gt_translation="
                  << groundTruthReport.map_transform_translation_m << " m"
                  << " atlas_to_gt_rotation="
                  << groundTruthReport.map_transform_rotation_deg << " deg"
                  << " pose_residual_p90="
                  << groundTruthReport.camera_alignment_translation_p90_m
                  << " m/"
                  << groundTruthReport.camera_alignment_rotation_p90_deg
                  << " deg (diagnostic only)" << std::endl;
    }

    ORB_SLAM3::MapUpdater updater;
    updater.SetSpatialDistanceThresh(0.5f);
    updater.SetVoxelSize(voxelSize);
    updater.SetMetricAlignment(isRgbdMode);

    ORB_SLAM3::RgbdDenseConfig denseConfig;
    denseConfig.voxel_size = voxelSize;
    denseConfig.depth_map_factor = depthMapFactor;
    denseConfig.min_depth_m = EnvFloatValue("ROOM_MAPPING_RGBD_MIN_DEPTH", 0.15f, 0.01f, 5.0f);
    denseConfig.max_depth_m = EnvFloatValue("ROOM_MAPPING_RGBD_MAX_DEPTH", 12.0f,
                                             denseConfig.min_depth_m + 0.01f, 100.0f);
    denseConfig.surface_pixel_step = EnvIntValue("ROOM_MAPPING_RGBD_STEP", 3, 1, 32);
    denseConfig.free_pixel_step = EnvIntValue("ROOM_MAPPING_RGBD_FREE_STEP", 18, 2, 64);
    denseConfig.max_surface_samples_per_keyframe =
        EnvIntValue("ROOM_MAPPING_RGBD_MAX_SAMPLES", 60000, 1000, 500000);
    denseConfig.edge_absolute_m = EnvFloatValue("ROOM_MAPPING_RGBD_EDGE_ABS", 0.08f, 0.0f, 1.0f);
    denseConfig.edge_relative = EnvFloatValue("ROOM_MAPPING_RGBD_EDGE_RATIO", 0.025f, 0.0f, 0.5f);
    denseConfig.free_surface_margin_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FREE_MARGIN", 1.5f * voxelSize, 0.0f, 2.0f);
    denseConfig.incidence_weighting = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_INCIDENCE_WEIGHTING", true);
    denseConfig.minimum_incidence_cosine = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MIN_INCIDENCE_COS", 0.12f, 0.0f, 0.95f);
    denseConfig.full_weight_incidence_cosine = EnvFloatValue(
        "ROOM_MAPPING_RGBD_FULL_INCIDENCE_COS", 0.55f,
        denseConfig.minimum_incidence_cosine + 0.01f, 1.0f);
    denseConfig.minimum_incidence_weight = EnvFloatValue(
        "ROOM_MAPPING_RGBD_MIN_INCIDENCE_WEIGHT", 0.15f, 0.0f, 1.0f);
    denseConfig.include_recovery_keyframes = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_INCLUDE_RECOVERY_KEYFRAMES", false);
    denseConfig.enable_prior_depth_probe = EnvFlagEnabled(
        "ROOM_MAPPING_RGBD_PRIOR_DEPTH_PROBE", true);
    denseConfig.prior_probe_nearest_views = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_PROBE_NEAREST_VIEWS", 16, 1, 64);
    denseConfig.prior_probe_max_valid_views = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_PROBE_MAX_VIEWS", 8, 1,
        denseConfig.prior_probe_nearest_views);
    denseConfig.prior_probe_patch_radius_px = EnvIntValue(
        "ROOM_MAPPING_RGBD_PRIOR_PROBE_PATCH_RADIUS", 1, 0, 3);
    denseConfig.prior_probe_free_margin_m = EnvFloatValue(
        "ROOM_MAPPING_RGBD_PRIOR_PROBE_MARGIN",
        std::max(0.10f, 2.0f * voxelSize), voxelSize, 1.0f);
    denseConfig.prior_probe_relative_margin = EnvFloatValue(
        "ROOM_MAPPING_RGBD_PRIOR_PROBE_REL_MARGIN", 0.02f, 0.0f, 0.20f);
    const int configuredWidth = static_cast<int>(std::lround(ReadNumericSetting(
        settingsPath, "Camera.width", sourceInfo.ImageSize().width)));
    const int configuredHeight = static_cast<int>(std::lround(ReadNumericSetting(
        settingsPath, "Camera.height", sourceInfo.ImageSize().height)));
    const int resizedWidth = static_cast<int>(std::lround(ReadNumericSetting(
        settingsPath, "Camera.newWidth", -1.0)));
    const int resizedHeight = static_cast<int>(std::lround(ReadNumericSetting(
        settingsPath, "Camera.newHeight", -1.0)));
    denseConfig.tracking_image_width =
        resizedWidth > 0 && resizedHeight > 0 ? resizedWidth : configuredWidth;
    denseConfig.tracking_image_height =
        resizedWidth > 0 && resizedHeight > 0 ? resizedHeight : configuredHeight;
    denseConfig.source_frame_timestamps = frameTimestamps;
    ORB_SLAM3::RgbdDenseMapper denseMapper(denseConfig);
    const ORB_SLAM3::RgbdPlanarPoseConfig planarPoseConfig =
        MakeRgbdPlanarPoseConfig(isImuMode);
    const ORB_SLAM3::RgbdManhattanYawConfig manhattanYawConfig =
        MakeRgbdManhattanYawConfig();
    const ORB_SLAM3::RgbdManhattanLateralConfig manhattanLateralConfig =
        MakeRgbdManhattanLateralConfig();
    const ORB_SLAM3::RgbdRackPlaneConfig rackPlaneConfig =
        MakeRgbdRackPlaneConfig();

    // The dense map is materialized from these effective poses rather than
    // from the raw ORB trajectory. Keep them alive until trajectory export.
    ORB_SLAM3::RgbdKeyframeCorrectionVector denseTrajectoryCorrections;
    Eigen::Matrix4f denseTrajectoryClientToGlobal =
        Eigen::Matrix4f::Identity();
    bool denseTrajectoryAvailable = false;

    if (!isUpdateMode) {
        // 初始 belief 仓库：把首次地图全部体素以"权威种子"状态注入，
        // 使后续任何 min_contributors 阈值都不会把它们打成 pending。
        const std::string repoDir = DefaultRepoFor(mapPath);
        ORB_SLAM3::BeliefMap bmap(voxelSize);
        std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>> seeds;
        ORB_SLAM3::RgbdPriorRouteVector initialPriorRoutes;
        ORB_SLAM3::RgbdKeyframeCorrectionVector initialPoseCorrections;
        const std::string alignmentPath = AlignmentMapFor(mapPath);

        if (isRgbdMode) {
            const std::vector<ORB_SLAM3::KeyFrame*> keyframes =
                CollectGeometryKeyframes(
                    pNewMap, denseConfig.include_recovery_keyframes);
            if (!useGroundTruthPoses) {
                initialPoseCorrections = RefineRgbdDensePoses(
                    pNewMap, depthSource, sourceFps,
                    Eigen::Matrix4f::Identity(), denseMapper,
                    nullptr, voxelSize, planarPoseConfig);
            } else {
                std::cout << "[GT pose] 初始稠密融合跳过局部位姿修正，"
                             "直接使用 GT 相机位姿" << std::endl;
            }
            ORB_SLAM3::DeltaBuilder builder("initial_rgbd", voxelSize);
            ORB_SLAM3::ObservationDelta baseline = builder.Build(
                pNewMap, Eigen::Matrix4f::Identity(), keyframes, observable_radius);
            const auto dense = denseMapper.Build(
                pNewMap, depthSource, sourceFps, Eigen::Matrix4f::Identity(),
                &initialPoseCorrections);
            ORB_SLAM3::RgbdDenseMapper::MergeIntoDelta(dense, baseline);
            if (baseline.hits.empty()) {
                std::cerr << "首次 RGB-D 建图失败：没有生成有效深度表面体素" << std::endl;
                return 1;
            }
            seeds = MakeSeedVoxels(baseline.hits);

            bmap.SetMeta("map.representation", "rgbd_voxel_dense_v1");
            bmap.SetMeta("map.alignment_sidecar", alignmentPath);
            bmap.SetMeta("rgbd.depth_map_factor", std::to_string(depthMapFactor));

            if (EnvFlagEnabled("ROOM_MAPPING_RGBD_PRIOR_ARCHIVE", true)) {
                const auto archiveFrames = denseMapper.SampleSurfaceFrames(
                    pNewMap, depthSource, sourceFps,
                    Eigen::Matrix4f::Identity(),
                    denseConfig.surface_pixel_step,
                    denseConfig.max_surface_samples_per_keyframe);
                auto route = ORB_SLAM3::RgbdPriorRouteFusion::BuildRoute(
                    ResolvePriorRouteId(inputPath, "initial"),
                    archiveFrames, initialPoseCorrections);
                if (route.frames.empty()) {
                    std::cerr << "[RGB-D prior fusion] 初始路线观测为空，"
                                 "不会建立联合重融档案" << std::endl;
                } else {
                    ORB_SLAM3::RgbdPriorRouteFusion::AddOrReplace(
                        std::move(route), initialPriorRoutes);
                }
            }
        } else {
            if (!updater.SaveMapToPCD(pNewMap, mapPath)) {
                std::cerr << "首次建图失败：无法保存地图文件" << std::endl;
                return 1;
            }
            seeds = MakeSeedVoxels(pNewMap, voxelSize);
            bmap.SetMeta("map.representation", "sparse_orb_v1");
        }

        bool initialPriorRegularized = false;
        if (isRgbdMode && manhattanYawConfig.enabled &&
            !initialPriorRoutes.empty()) {
            const ORB_SLAM3::RgbdManhattanYawReport manhattanReport =
                ORB_SLAM3::RgbdPriorRouteFusion::RegularizeManhattanYaw(
                    initialPriorRoutes, manhattanYawConfig);
            PrintRgbdManhattanYawReport(manhattanReport, "initial prior");
            if (manhattanReport.applied) {
                initialPriorRegularized = true;
                bmap.SetMeta("rgbd.manhattan_yaw", "1");
            }
        }
        // Rack-plane fitting uses the least-modified surface evidence. Run it
        // before the legacy lateral/tilt fallback to avoid fitting a second
        // correction to geometry already warped by the fallback pass.
        if (isRgbdMode && rackPlaneConfig.enabled &&
            !initialPriorRoutes.empty()) {
            const ORB_SLAM3::RgbdRackPlaneReport rackReport =
                ORB_SLAM3::RgbdPriorRouteFusion::
                    RegularizeManhattanRackPlanes(
                        initialPriorRoutes, manhattanYawConfig,
                        rackPlaneConfig);
            PrintRgbdRackPlaneReport(rackReport, "initial prior");
            if (rackReport.applied) {
                initialPriorRegularized = true;
                bmap.SetMeta("rgbd.manhattan_rack_plane", "1");
            }
        }
        if (isRgbdMode && manhattanLateralConfig.enabled &&
            !initialPriorRoutes.empty()) {
            const ORB_SLAM3::RgbdManhattanLateralReport lateralReport =
                ORB_SLAM3::RgbdPriorRouteFusion::
                    RegularizeManhattanLateralDrift(
                        initialPriorRoutes, manhattanYawConfig,
                        manhattanLateralConfig);
            PrintRgbdManhattanLateralReport(lateralReport, "initial prior");
            if (lateralReport.applied) {
                initialPriorRegularized = true;
                bmap.SetMeta("rgbd.manhattan_lateral", "1");
            }
            if (manhattanLateralConfig.surface_tilt_pass_enabled) {
                ORB_SLAM3::RgbdManhattanLateralConfig tiltConfig =
                    manhattanLateralConfig;
                tiltConfig.linear_surface_tilt_only = true;
                const ORB_SLAM3::RgbdManhattanLateralReport tiltReport =
                    ORB_SLAM3::RgbdPriorRouteFusion::
                        RegularizeManhattanLateralDrift(
                            initialPriorRoutes, manhattanYawConfig,
                            tiltConfig);
                PrintRgbdManhattanLateralReport(
                    tiltReport, "initial prior surface tilt");
                if (tiltReport.applied) {
                    initialPriorRegularized = true;
                    bmap.SetMeta("rgbd.manhattan_surface_tilt", "1");
                }
            }
        }
        if (initialPriorRegularized) {
            auto regularizedSeeds =
                ORB_SLAM3::RgbdPriorRouteFusion::BuildSeedVoxels(
                    initialPriorRoutes, voxelSize);
            if (!regularizedSeeds.empty()) {
                seeds = std::move(regularizedSeeds);
            }
        }
        if (isRgbdMode) {
            denseTrajectoryClientToGlobal = Eigen::Matrix4f::Identity();
            denseTrajectoryCorrections = initialPoseCorrections;
            if (!initialPriorRoutes.empty()) {
                const auto routeCorrections = BuildTransientRouteCorrections(
                    initialPriorRoutes.front());
                if (!routeCorrections.empty()) {
                    denseTrajectoryCorrections = routeCorrections;
                }
            }
            denseTrajectoryAvailable = true;

            // The dense map below is built from the effective route poses,
            // which may include planar, frame-graph, and Manhattan
            // corrections.  Export the sparse descriptor sidecar in that
            // same frame; saving raw MapPoints here would make the next
            // route register against a different geometry.
            std::unordered_map<
                const ORB_SLAM3::KeyFrame*, const Eigen::Matrix4f*>
                sidecarCorrections;
            sidecarCorrections.reserve(denseTrajectoryCorrections.size());
            for (const auto& item : denseTrajectoryCorrections) {
                if (item.keyframe && item.support_windows > 0 &&
                    item.correction.allFinite()) {
                    sidecarCorrections[item.keyframe] = &item.correction;
                }
            }
            const SparseSidecarEnvelope sidecarEnvelope =
                BuildSparseSidecarEnvelopeFromSeeds(seeds, voxelSize);
            const float maximumSidecarPointCorrectionM =
                SidecarMaximumPointCorrectionM();
            CorrectedSparseSidecarStats sidecarStats;
            const auto sidecarPointTransform =
                [&](ORB_SLAM3::MapPoint* mapPoint) -> Eigen::Vector3f {
                    const Eigen::Vector3f point = CorrectedSparseMapPointPosition(
                        mapPoint, denseTrajectoryClientToGlobal,
                        sidecarCorrections, maximumSidecarPointCorrectionM,
                        &sidecarStats);
                    if (!sidecarEnvelope.Contains(point)) {
                        ++sidecarStats.points_rejected_by_envelope;
                        return Eigen::Vector3f::Constant(
                            std::numeric_limits<float>::quiet_NaN()).eval();
                    }
                    return point;
                };
            if (!updater.SaveMapToPCD(
                    pNewMap, alignmentPath, sidecarPointTransform)) {
                std::cerr << "首次 RGB-D 建图失败：无法保存已校正的稀疏配准侧车地图"
                          << std::endl;
                return 1;
            }
            bmap.SetMeta("map.alignment_sidecar_corrected", "1");
            std::cout << "[RGB-D corrected sidecar] points_seen="
                      << sidecarStats.points_seen
                      << " corrected=" << sidecarStats.points_with_correction
                      << " fallback=" << sidecarStats.points_without_correction
                      << " correction_samples=" << sidecarStats.correction_samples
                      << " rejected_correction_samples="
                      << sidecarStats.correction_samples_rejected
                      << " points_guarded="
                      << sidecarStats.points_rejected_by_correction_guard
                      << " envelope_rejected="
                      << sidecarStats.points_rejected_by_envelope
                      << " max_displacement="
                      << sidecarStats.maximum_displacement_m << " m"
                      << " max_rejected_displacement="
                      << sidecarStats.maximum_rejected_displacement_m << " m"
                      << std::endl;
        }
        bmap.SeedVoxels(seeds);
        if (!initialPriorRoutes.empty()) {
            const std::string archivePath =
                ORB_SLAM3::RgbdPriorRouteFusion::ArchivePath(repoDir);
            if (ORB_SLAM3::RgbdPriorRouteFusion::Save(
                    archivePath, initialPriorRoutes)) {
                bmap.SetMeta("rgbd.prior_route_archive", archivePath);
                bmap.SetMeta("rgbd.prior_route_count", "1");
            } else {
                std::cerr << "[RGB-D prior fusion] 初始路线档案写入失败；"
                             "本次地图仍会保存，但不能执行跨路线重融"
                          << std::endl;
            }
        }
        const bool mapSaved = isRgbdMode
            ? bmap.ExportCommittedPCD(mapPath) : true;
        if (!mapSaved || !bmap.Save(repoDir)) {
            std::cerr << "首次建图失败：稠密地图或 belief 仓库写盘失败" << std::endl;
            return 1;
        }

        std::cout << "首次建图成功"
                  << (isRgbdMode
                        ? "\n  RGB-D 最终稠密地图（查看/评价）："
                        : "\n  单目最终地图（查看/评价）：")
                  << mapPath
                  << "\n  Belief 状态仓库（不可直接作为点云评价）：" << repoDir
                  << (isRgbdMode
                        ? "\n  ORB 稀疏配准侧车（仅配准）：" +
                              AlignmentMapFor(mapPath)
                        : std::string())
                  << "\n  种子体素数=" << seeds.size() << std::endl;
    } else {
        const std::string repoDir = DefaultRepoFor(mapPath);
        const ORB_SLAM3::RgbdPriorFusionConfig priorFusionConfig =
            MakeRgbdPriorFusionConfig(voxelSize);
        // Oracle-pose experiments still need the same multi-route prior
        // reconstruction as the online protocol.  Keep it opt-in so that a
        // GT pose file alone cannot silently change the normal update path.
        const bool allowGroundTruthPriorFusion =
            useGroundTruthPoses && EnvFlagEnabled(
                "ROOM_MAPPING_GT_POSE_PRIOR_FUSION", false);
        const bool lockGroundTruthPriorRoutes =
            allowGroundTruthPriorFusion && EnvFlagEnabled(
                "ROOM_MAPPING_GT_POSE_LOCK_PRIOR_ROUTES", true);
        const bool priorFusionRequested =
            isRgbdMode && priorFusionConfig.enabled &&
            (!useGroundTruthPoses || allowGroundTruthPriorFusion);
        if (priorFusionRequested && useGroundTruthPoses) {
            std::cout << "[GT pose] multi-route prior fusion enabled for "
                         "this oracle experiment" << std::endl;
            if (lockGroundTruthPriorRoutes) {
                std::cout << "[GT pose] prior-route geometry locked; "
                             "GT camera poses will not be re-optimized"
                          << std::endl;
            }
        }
        const bool showUpdateViewer = EnvFlagEnabled(
            "ROOM_MAPPING_UPDATE_VIEWER", useViewer);
        const size_t viewerMaximumPoints = static_cast<size_t>(EnvIntValue(
            "ROOM_MAPPING_UPDATE_VIEWER_MAX_POINTS", 400000,
            10000, 5000000));
        const size_t viewerMaximumVoxels = static_cast<size_t>(EnvIntValue(
            "ROOM_MAPPING_UPDATE_VIEWER_MAX_VOXELS", 100000,
            1000, 1000000));

        ORB_SLAM3::BeliefMap bmap(voxelSize);
        if (!bmap.Load(repoDir)) {
            std::cerr << "[main] belief 仓库不存在，使用 PCD 兜底初始化" << std::endl;
            ORB_SLAM3::Map* pSeed = updater.LoadMapFromPCD(mapPath);
            if (pSeed) {
                bmap.SeedVoxels(MakeSeedVoxels(pSeed, voxelSize));
                delete pSeed;
            }
        }

        std::unordered_set<ORB_SLAM3::VoxelKey,
                           ORB_SLAM3::VoxelKeyHash>
            rgbdCommittedBeforeUpdate;
        std::vector<Eigen::Vector3f> rgbdOldPointsForViewer;
        std::vector<Eigen::Vector3i> rgbdOldVoxelsForViewer;
        size_t rgbdOldCommittedCount = 0;
        if (showUpdateViewer && isRgbdMode) {
            const auto snapshot = bmap.Snapshot();
            rgbdCommittedBeforeUpdate.reserve(snapshot.size());
            rgbdOldPointsForViewer.reserve(
                std::min(snapshot.size(), viewerMaximumPoints));
            rgbdOldVoxelsForViewer.reserve(
                std::min(snapshot.size(), viewerMaximumVoxels));
            for (const auto& voxel : snapshot) {
                if (!voxel.committed || !voxel.centroid.allFinite()) continue;
                ++rgbdOldCommittedCount;
                rgbdCommittedBeforeUpdate.insert(voxel.key);
                if (rgbdOldPointsForViewer.size() < viewerMaximumPoints) {
                    rgbdOldPointsForViewer.push_back(voxel.centroid);
                }
                if (rgbdOldVoxelsForViewer.size() < viewerMaximumVoxels) {
                    rgbdOldVoxelsForViewer.emplace_back(
                        voxel.key.x, voxel.key.y, voxel.key.z);
                }
            }
        }

        SparseSidecarEnvelope sidecarEnvelope;
        if (isRgbdMode) {
            sidecarEnvelope = BuildSparseSidecarEnvelopeFromBelief(
                bmap, voxelSize);
        }

        std::string alignmentPath = mapPath;
        if (isRgbdMode) {
            alignmentPath = bmap.GetMeta("map.alignment_sidecar", AlignmentMapFor(mapPath));
            if (!FileExists(alignmentPath)) {
                std::cerr << "[main] RGB-D 配准侧车不存在，临时回退主 PCD；"
                             "若主 PCD 没有 ORB 描述符，本轮配准会被拒收："
                          << alignmentPath << std::endl;
                alignmentPath = mapPath;
            }
        }
        ORB_SLAM3::Map* pOldMap = updater.LoadMapFromPCD(alignmentPath);
        if (!pOldMap || pOldMap->GetAllMapPoints().empty()) {
            std::cerr << "旧配准地图加载失败！路径：" << alignmentPath << std::endl;
            SLAM.Shutdown(); return 1;
        }
        if (isRgbdMode && sidecarEnvelope.enabled && sidecarEnvelope.valid) {
            const size_t filteredSidecarPoints = FilterMapPointsByEnvelope(
                pOldMap, sidecarEnvelope);
            if (filteredSidecarPoints > 0) {
                std::cout << "[RGB-D sidecar envelope] 已从配准输入剔除明显离群"
                          << " MapPoint=" << filteredSidecarPoints << std::endl;
            }
            size_t validSidecarPoints = 0;
            for (ORB_SLAM3::MapPoint* mapPoint :
                 pOldMap->GetAllMapPoints()) {
                if (mapPoint && !mapPoint->isBad()) ++validSidecarPoints;
            }
            if (validSidecarPoints == 0) {
                std::cerr << "[RGB-D sidecar envelope] 过滤后没有可用配准点，"
                             "保留本轮地图不变" << std::endl;
                delete pOldMap;
                SLAM.Shutdown();
                return 1;
            }
        }
        if (isRgbdMode) {
            std::cout << "[RGB-D 更新输入] ORB 稀疏配准侧车 MapPoint="
                      << pOldMap->GetAllMapPoints().size()
                      << "；Belief 跟踪体素=" << bmap.Size()
                      << "（二者不是同一种地图表示）" << std::endl;
        } else {
            std::cout << "[单目更新输入] 地图点="
                      << pOldMap->GetAllMapPoints().size()
                      << "；Belief 跟踪体素=" << bmap.Size() << std::endl;
        }

        ORB_SLAM3::MapUpdateViewer viewer;
        if (showUpdateViewer) {
            viewer.Start("Crowdsourced Map Update");
            if (isRgbdMode) {
                viewer.SetInitialPoints(rgbdOldPointsForViewer);
                viewer.SetOldVoxels(rgbdOldVoxelsForViewer, voxelSize);
                std::cout << "[RGB-D Update Viewer] 更新前已提交体素="
                          << rgbdOldCommittedCount
                          << "，白色点显示="
                          << rgbdOldPointsForViewer.size()
                          << "，旧体素线框显示="
                          << rgbdOldVoxelsForViewer.size() << std::endl;
            }
        }

        float icpFitness = std::numeric_limits<float>::infinity();
        Eigen::Matrix4f T_final = Eigen::Matrix4f::Identity();
        ORB_SLAM3::MapUpdater::AlignmentDiagnostics alignDiag;
        if (!useGroundTruthPoses) {
            T_final = updater.ComputeAlignment(
                pNewMap, pOldMap, voxelSize, &bmap, &icpFitness);
            alignDiag = updater.GetLastAlignmentDiagnostics();
        } else {
            std::cout << "[GT pose] 跳过跨路线 ORB/ICP 配准，"
                         "所有路线已位于同一 TorWIC GT 世界坐标系"
                      << std::endl;
        }
        std::cout << "[main] T_client_to_global (粗+ICP) =\n" << T_final << std::endl;

        const std::string alignmentSeedPath =
            EnvStringValue("ROOM_MAPPING_ALIGNMENT_SEED_FILE");
        if (!alignmentSeedPath.empty()) {
            Eigen::Matrix4f alignmentSeed = Eigen::Matrix4f::Identity();
            std::string seedError;
            if (!LoadRigidTransform(
                    alignmentSeedPath, &alignmentSeed, &seedError)) {
                std::cerr << "[main] 外部配准初值无效："
                          << alignmentSeedPath << " (" << seedError << ")"
                          << std::endl;
                SLAM.Shutdown();
                delete pOldMap;
                return 1;
            }
            T_final = alignmentSeed;
            std::cout << "[main] 使用外部配准初值（仍需通过稠密几何验证）："
                      << alignmentSeedPath << "\n" << T_final << std::endl;
        }

        const bool denseAlignmentRequested =
            isRgbdMode && !useGroundTruthPoses &&
            EnvFlagEnabled("ROOM_MAPPING_RGBD_DENSE_ICP", true);
        bool denseAlignmentAttempted = false;
        bool denseGlobalEvidence = false;
        bool denseCoarseAccepted = false;
        bool denseAlignmentAccepted = !denseAlignmentRequested;
        int selectedRegistrationCandidate = -1;
        float denseFitness = std::numeric_limits<float>::infinity();
        float denseOverlap = 0.0f;
        ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics denseGlobalDiag;
        std::vector<Eigen::Vector3f> denseSource;
        std::vector<Eigen::Vector3f> denseTarget;
        ORB_SLAM3::RgbdKeyframeCorrectionVector preAlignmentPoseCorrections;
        struct DenseRegistrationCandidate {
            Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
            float global_score = -std::numeric_limits<float>::infinity();
            int hypothesis_index = -1;
            bool occupancy_corrected = false;
            ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics diagnostics;
        };
        // Keep every candidate that passes the global coarse/fine checks.
        // The best global score is only a seed: the route-level frame graph
        // below may reject it, while another valid aisle hypothesis remains
        // geometrically consistent.
        std::vector<DenseRegistrationCandidate> denseRegistrationCandidates;

        // Descriptor matches only provide a seed in repetitive warehouses.
        // First resolve the aisle on a gravity-aligned multi-height occupancy
        // grid, then use a deliberately broad metric ICP for coarse refinement.
        if (denseAlignmentRequested) {
            ORB_SLAM3::RgbdDenseConfig alignmentDenseConfig = denseConfig;
            alignmentDenseConfig.generate_free_space = false;
            ORB_SLAM3::RgbdDenseMapper alignmentDenseMapper(alignmentDenseConfig);
            // A depth-only recovery bridge can keep producing geometrically
            // plausible frames after sparse ORB tracking has been lost, but
            // its accumulated pose may drift far enough to put the recovered
            // surfaces in a different aisle.  Correct the route against its
            // own adjacent RGB-D geometry before asking the global registrar
            // to find the prior-map transform.  This is deliberately enabled
            // by default only when recovery keyframes are part of the dense
            // source; ordinary routes retain the established path.
            const bool preAlignmentRefinement = EnvFlagEnabled(
                "ROOM_MAPPING_RGBD_PREALIGN_POSE_REFINEMENT",
                denseConfig.include_recovery_keyframes);
            if (preAlignmentRefinement) {
                ORB_SLAM3::RgbdPlanarPoseConfig preAlignmentPlanarConfig =
                    planarPoseConfig;
                preAlignmentPlanarConfig.include_recovery_keyframes =
                    denseConfig.include_recovery_keyframes;
                RgbdDensePoseDiagnostics preAlignmentDiagnostics;
                preAlignmentPoseCorrections = RefineRgbdDensePoses(
                    pNewMap, depthSource, sourceFps,
                    Eigen::Matrix4f::Identity(), alignmentDenseMapper,
                    nullptr, voxelSize, preAlignmentPlanarConfig,
                    &preAlignmentDiagnostics);
                int supportedCorrections = 0;
                for (const auto& correction : preAlignmentPoseCorrections) {
                    if (correction.keyframe && correction.support_windows > 0 &&
                        correction.correction.allFinite()) {
                        ++supportedCorrections;
                    }
                }
                std::cout << "[RGB-D pre-align pose] route self-consistency "
                          << (preAlignmentRefinement ? "enabled" : "disabled")
                          << " corrections=" << supportedCorrections
                          << " frame_graph="
                          << (preAlignmentDiagnostics.frame_graph_available
                                  ? "available" : "unavailable")
                          << std::endl;
            }
            const auto alignmentPoseCorrections =
                preAlignmentPoseCorrections.empty()
                    ? BuildPlanarPoseCorrections(
                          pNewMap, Eigen::Matrix4f::Identity(),
                          planarPoseConfig, "dense alignment source")
                    : preAlignmentPoseCorrections;
            const auto denseSourceCameraPath = BuildCorrectedCameraPath(
                pNewMap, alignmentPoseCorrections,
                denseConfig.include_recovery_keyframes);
            const auto localDense = alignmentDenseMapper.Build(
                pNewMap, depthSource, sourceFps,
                Eigen::Matrix4f::Identity(),
                &alignmentPoseCorrections);

            denseSource.reserve(localDense.hits.size());
            for (const auto& hit : localDense.hits) denseSource.push_back(hit.centroid);
            for (const auto& voxel : bmap.Snapshot()) {
                if (voxel.committed && voxel.centroid.allFinite()) {
                    denseTarget.push_back(voxel.centroid);
                }
            }

            const size_t rawDenseSourceSize = denseSource.size();
            const size_t rawDenseTargetSize = denseTarget.size();
            const float registrationVoxel = EnvFloatValue(
                "ROOM_MAPPING_RGBD_REGISTRATION_VOXEL",
                std::max(0.10f, 2.0f * voxelSize), 0.05f, 0.50f);
            const int registrationMaximumPoints = EnvIntValue(
                "ROOM_MAPPING_RGBD_REGISTRATION_MAX_POINTS",
                120000, 10000, 1000000);
            denseSource = DownsampleRegistrationPoints(
                denseSource, registrationVoxel, registrationMaximumPoints);
            denseTarget = DownsampleRegistrationPoints(
                denseTarget, registrationVoxel, registrationMaximumPoints);
            std::cout << "[RGB-D registration cloud] voxel="
                      << registrationVoxel
                      << " max_points=" << registrationMaximumPoints
                      << " source=" << rawDenseSourceSize << " -> "
                      << denseSource.size()
                      << " target=" << rawDenseTargetSize << " -> "
                      << denseTarget.size() << std::endl;

            denseAlignmentAttempted =
                denseSource.size() >= 100 && denseTarget.size() >= 100;
            if (denseAlignmentAttempted) {
                const float gridResolution = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_GRID", 0.20f, 0.05f, 0.50f);
                const float maxTranslation = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_MAX_TRANSLATION", 6.0f, 0.5f, 20.0f);
                const float maxVerticalTranslation = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_MAX_VERTICAL_TRANSLATION",
                    1.5f, 0.0f, 5.0f);
                const float maxYaw = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_MAX_YAW", 8.0f, 0.0f, 30.0f);
                const float yawStep = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_YAW_STEP", 0.5f, 0.1f, 5.0f);
                const float minimumGlobalOverlap = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_MIN_OVERLAP", 0.25f, 0.0f, 1.0f);
                const float minimumGlobalGain = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_MIN_GAIN", 0.05f, 0.0f, 1.0f);
                const int maximumHypotheses = EnvIntValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_HYPOTHESES", 10, 1, 16);
                const float translationPenalty = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_TRANSLATION_PENALTY",
                    0.003f, 0.0f, 0.05f);
                const float rotationPenalty = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_GLOBAL_ROTATION_PENALTY",
                    0.001f, 0.0f, 0.02f);
                const float routePathDistance = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_DISTANCE",
                    1.0f, 0.10f, 5.0f);
                const float routePathLocalRadius = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_LOCAL_RADIUS",
                    std::max(2.0f * routePathDistance,
                             routePathDistance + 0.5f),
                    routePathDistance, 10.0f);
                const float minimumRoutePathOverlap = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_MIN_OVERLAP",
                    0.55f, 0.0f, 1.0f);
                const float routePathWeight = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_WEIGHT",
                    0.50f, 0.0f, 2.0f);
                const bool routePathSeedRequested = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_SEED", true);
                const float routePathSeedGrid = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_SEED_GRID",
                    0.25f, 0.05f, 1.0f);
                const float routePathSeedMaxTranslation = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_SEED_MAX_TRANSLATION",
                    40.0f, 2.0f, 50.0f);
                const float routePathSeedMaxYaw = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_SEED_MAX_YAW",
                    180.0f, 0.0f, 180.0f);
                const float routePathSeedYawStep = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_SEED_YAW_STEP",
                    3.0f, 0.5f, 15.0f);
                const float routePathSeedMinOverlap = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_SEED_MIN_OVERLAP",
                    0.15f, 0.0f, 1.0f);

                ORB_SLAM3::RgbdPriorRouteVector registrationReferenceRoutes;
                const bool routePathRequested = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_ROUTE_PATH_REGISTRATION", true);
                const std::string registrationRouteArchive = bmap.GetMeta(
                    "rgbd.prior_route_archive",
                    ORB_SLAM3::RgbdPriorRouteFusion::ArchivePath(repoDir));
                const bool routeArchiveLoaded = routePathRequested &&
                    denseSourceCameraPath.size() >= 4 &&
                    ORB_SLAM3::RgbdPriorRouteFusion::Load(
                        registrationRouteArchive,
                        registrationReferenceRoutes);
                const bool routePathConstraint = routeArchiveLoaded &&
                    !registrationReferenceRoutes.empty();
                std::cout << "[RGB-D route path] "
                          << (routePathConstraint ? "enabled" : "disabled")
                          << " requested=" << routePathRequested
                          << " archive_loaded=" << routeArchiveLoaded
                          << " source=" << denseSourceCameraPath.size()
                          << " references=" << registrationReferenceRoutes.size()
                          << " radius=" << routePathDistance
                          << " local_radius=" << routePathLocalRadius
                          << " min_overlap=" << minimumRoutePathOverlap
                          << std::endl;

                std::vector<Eigen::Matrix4f> sparseHypotheses;
                std::vector<std::string> sparseHypothesisLabels;
                auto appendHypothesis = [&](const Eigen::Matrix4f& transform,
                                            const std::string& label) {
                    if (!transform.allFinite() ||
                        static_cast<int>(sparseHypotheses.size()) >=
                            maximumHypotheses) {
                        return;
                    }
                    for (const Eigen::Matrix4f& existing : sparseHypotheses) {
                        const Eigen::Matrix4f difference =
                            transform * existing.inverse();
                        if (difference.block<3, 1>(0, 3).norm() < 0.10f &&
                            RotationAngleDegrees(difference) < 0.5f) {
                            return;
                        }
                    }
                    sparseHypotheses.push_back(transform);
                    sparseHypothesisLabels.push_back(label);
                };

                // A camera path is an appearance-independent cue for
                // selecting among repeated aisles. Search it against each
                // archived route over the full 2-D yaw range, then let the
                // dense surface verifier make the final decision. This is
                // useful when descriptor RANSAC has a weak or ambiguous seed.
                if (routePathConstraint && routePathSeedRequested) {
                    const std::vector<Eigen::Vector3f> sourcePathForSeed(
                        denseSourceCameraPath.begin(),
                        denseSourceCameraPath.end());
                    for (const auto& referenceRoute :
                         registrationReferenceRoutes) {
                        std::vector<Eigen::Vector3f> referencePath;
                        referencePath.reserve(referenceRoute.frames.size());
                        for (const auto& frame : referenceRoute.frames) {
                            if (frame.camera_position.allFinite()) {
                                referencePath.push_back(frame.camera_position);
                            }
                        }
                        if (referencePath.size() < 4) continue;
                        ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics
                            pathDiagnostics;
                        const Eigen::Matrix4f pathSeed =
                            updater.SearchCameraPathCorrection(
                                sourcePathForSeed, referencePath,
                                Eigen::Matrix4f::Identity(),
                                routePathSeedGrid,
                                routePathSeedMaxTranslation,
                                routePathSeedMaxYaw,
                                routePathSeedYawStep,
                                routePathDistance,
                                routePathLocalRadius,
                                &pathDiagnostics);
                        const bool usablePathSeed = pathDiagnostics.valid &&
                            pathDiagnostics.bestOverlap >=
                                routePathSeedMinOverlap;
                        std::cout << "[RGB-D route path seed] route="
                                  << referenceRoute.route_id
                                  << " cells=" << pathDiagnostics.sourceCells
                                  << "/" << pathDiagnostics.targetCells
                                  << " overlap="
                                  << pathDiagnostics.bestOverlap
                                  << " correction=" << pathDiagnostics.correctionX
                                  << "," << pathDiagnostics.correctionY << ","
                                  << pathDiagnostics.correctionZ << " m, "
                                  << pathDiagnostics.correctionYawDeg << " deg"
                                  << (usablePathSeed
                                          ? " => candidate" : " => skipped")
                                  << std::endl;
                        if (usablePathSeed) {
                            appendHypothesis(
                                pathSeed,
                                "route_path:" + referenceRoute.route_id);
                        }
                    }
                }

                appendHypothesis(T_final, "orb_best");
                for (const Eigen::Matrix4f& transform :
                     updater.GetLastAlignmentCandidateTransforms()) {
                    appendHypothesis(transform, "orb_candidate");
                }

                std::vector<Eigen::Matrix4f> denseHypothesisTransforms;
                std::vector<float> denseHypothesisScores;
                std::vector<float> denseHypothesisOverlaps;
                std::vector<float> denseHypothesisPathOverlaps;
                std::vector<int> denseHypothesisIndices;
                std::vector<bool> denseHypothesisOccupancyCorrected;
                std::vector<ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics>
                    denseHypothesisDiagnostics;
                for (size_t hypothesisIndex = 0;
                     hypothesisIndex < sparseHypotheses.size();
                     ++hypothesisIndex) {
                    ORB_SLAM3::MapUpdater::DenseGlobalAlignmentDiagnostics
                        hypothesisDiag;
                    const Eigen::Matrix4f& sparseSeed =
                        sparseHypotheses[hypothesisIndex];
                    std::cout << "[RGB-D global hypothesis "
                              << hypothesisIndex << "/"
                              << sparseHypothesisLabels[hypothesisIndex]
                              << "] search start ("
                              << denseSource.size() << "/"
                              << denseTarget.size() << " points)"
                              << std::endl;
                    const Eigen::Matrix4f corrected =
                        updater.SearchGravityAlignedDenseCorrection(
                            denseSource, denseTarget, sparseSeed,
                            gridResolution, maxTranslation,
                            maxVerticalTranslation, maxYaw, yawStep,
                            &hypothesisDiag);
                    std::cout << "[RGB-D global hypothesis "
                              << hypothesisIndex << "] cells="
                              << hypothesisDiag.sourceCells << "/"
                              << hypothesisDiag.targetCells
                              << " overlap=" << hypothesisDiag.initialOverlap
                              << " -> " << hypothesisDiag.bestOverlap
                              << " correction=" << hypothesisDiag.correctionX
                              << "," << hypothesisDiag.correctionY
                              << "," << hypothesisDiag.correctionZ << " m, "
                              << hypothesisDiag.correctionYawDeg << " deg"
                              << std::endl;

                    const auto variants =
                        ORB_SLAM3::MapUpdater::BuildDenseSeedVariants(
                            sparseSeed, corrected, hypothesisDiag,
                            minimumGlobalOverlap, minimumGlobalGain);
                    for (const auto& variant : variants) {
                        if (!variant.transform.allFinite()) continue;
                        const Eigen::Matrix4f correction =
                            variant.transform * sparseSeed.inverse();
                        const float correctionTranslation =
                            correction.block<3, 1>(0, 3).norm();
                        const float correctionRotation =
                            RotationAngleDegrees(correction);
                        ORB_SLAM3::RgbdCameraPathOverlapReport pathReport;
                        if (routePathConstraint) {
                            pathReport = ORB_SLAM3::RgbdPriorRouteFusion::
                                EvaluateCameraPathOverlap(
                                    denseSourceCameraPath,
                                    registrationReferenceRoutes,
                                    variant.transform,
                                    routePathDistance,
                                    routePathLocalRadius);
                        }
                        const float pathOverlap = pathReport.valid
                            ? pathReport.symmetric_overlap : 0.0f;
                        const float score = variant.occupancyOverlap -
                            translationPenalty * correctionTranslation -
                            rotationPenalty * correctionRotation +
                            (routePathConstraint
                                 ? routePathWeight * pathOverlap : 0.0f);

                        std::cout << "  [variant "
                                  << (variant.occupancyCorrected
                                          ? "occupancy" : "sparse-seed")
                                  << "] occupancy="
                                  << variant.occupancyOverlap
                                  << " path=" << pathOverlap
                                  << " (raw_reverse="
                                  << pathReport.reverse_overlap
                                  << " local_reverse="
                                  << pathReport.local_reverse_overlap
                                  << " local_ref="
                                  << pathReport.local_reference_positions << ")"
                                  << " correction=" << correctionTranslation
                                  << " m/" << correctionRotation
                                  << " deg score=" << score << std::endl;
                        denseHypothesisTransforms.push_back(variant.transform);
                        denseHypothesisScores.push_back(score);
                        denseHypothesisOverlaps.push_back(
                            variant.occupancyOverlap);
                        denseHypothesisPathOverlaps.push_back(pathOverlap);
                        denseHypothesisIndices.push_back(
                            static_cast<int>(hypothesisIndex));
                        denseHypothesisOccupancyCorrected.push_back(
                            variant.occupancyCorrected);
                        denseHypothesisDiagnostics.push_back(hypothesisDiag);
                    }
                }
                denseGlobalEvidence = !denseHypothesisTransforms.empty();

                std::vector<size_t> rankedCandidates(
                    denseHypothesisTransforms.size());
                std::iota(rankedCandidates.begin(), rankedCandidates.end(), 0u);
                std::sort(rankedCandidates.begin(), rankedCandidates.end(),
                    [&](size_t left, size_t right) {
                        return denseHypothesisScores[left] >
                               denseHypothesisScores[right];
                    });
                const int icpHypothesisLimit = EnvIntValue(
                    "ROOM_MAPPING_RGBD_ICP_HYPOTHESES",
                    std::min(24, 2 * maximumHypotheses), 1, 24);

                const float coarseDistance = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_COARSE_ICP_DISTANCE", 0.60f, 0.10f, 2.0f);
                const float coarseMaxCorrection = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_COARSE_ICP_MAX_TRANSLATION", 1.75f,
                    0.05f, 3.0f);
                const float coarseMaxRotation = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_COARSE_ICP_MAX_ROTATION", 6.0f, 0.0f, 30.0f);
                const float preFineDistance = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_DENSE_ICP_DISTANCE", 0.20f,
                    std::max(0.05f, voxelSize), 1.0f);
                const float preFineMinOverlap = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_DENSE_ICP_MIN_OVERLAP",
                    0.20f, 0.0f, 1.0f);
                const float preFineMaxCorrection = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_PRE_FINE_MAX_TRANSLATION",
                    0.60f, 0.0f, 2.0f);
                const float preFineMaxRotation = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_PRE_FINE_MAX_ROTATION",
                    5.0f, 0.0f, 30.0f);

                float selectedGeometryScore =
                    -std::numeric_limits<float>::infinity();
                int selectedHypothesis = -1;
                bool selectedOccupancyCorrected = false;
                int testedHypotheses = 0;
                for (size_t rank = 0;
                     rank < rankedCandidates.size() &&
                     testedHypotheses < icpHypothesisLimit;
                     ++rank, ++testedHypotheses) {
                    const size_t slot = rankedCandidates[rank];
                    const Eigen::Matrix4f coarseSeed =
                        denseHypothesisTransforms[slot];
                    std::cout << "[RGB-D hypothesis ICP "
                              << denseHypothesisIndices[slot] << "/"
                              << (denseHypothesisOccupancyCorrected[slot]
                                      ? "occupancy" : "sparse-seed")
                              << "] start rank=" << rank
                              << " points=" << denseSource.size() << "/"
                              << denseTarget.size() << std::endl;
                    float coarseFitness =
                        std::numeric_limits<float>::infinity();
                    float coarseOverlap = 0.0f;
                    float coarseReverseOverlap = 0.0f;
                    const Eigen::Matrix4f coarseRefined =
                        updater.ICPRefinePoints(
                            denseSource, denseTarget, coarseSeed,
                            coarseDistance, 50, &coarseFitness,
                            &coarseOverlap, &coarseReverseOverlap);
                    const Eigen::Matrix4f coarseCorrection =
                        coarseRefined * coarseSeed.inverse();
                    const float coarseCorrectionTranslation =
                        coarseCorrection.block<3, 1>(0, 3).norm();
                    const float coarseCorrectionRotation =
                        RotationAngleDegrees(coarseCorrection);
                    const bool coarseAccepted =
                        coarseRefined.allFinite() &&
                        std::isfinite(coarseFitness) &&
                        coarseOverlap >= 0.10f &&
                        coarseCorrectionTranslation <= coarseMaxCorrection &&
                        coarseCorrectionRotation <= coarseMaxRotation;

                    float preFineFitness =
                        std::numeric_limits<float>::infinity();
                    float preFineOverlap = 0.0f;
                    float preFineReverseOverlap = 0.0f;
                    Eigen::Matrix4f preFineRefined = coarseRefined;
                    float preFineCorrectionTranslation =
                        std::numeric_limits<float>::infinity();
                    float preFineCorrectionRotation =
                        std::numeric_limits<float>::infinity();
                    bool preFineAccepted = false;
                    if (coarseAccepted) {
                        preFineRefined = updater.ICPRefinePoints(
                            denseSource, denseTarget, coarseRefined,
                            preFineDistance, 50, &preFineFitness,
                            &preFineOverlap, &preFineReverseOverlap);
                        const Eigen::Matrix4f preFineCorrection =
                            preFineRefined * coarseRefined.inverse();
                        preFineCorrectionTranslation =
                            preFineCorrection.block<3, 1>(0, 3).norm();
                        preFineCorrectionRotation =
                            RotationAngleDegrees(preFineCorrection);
                        preFineAccepted = preFineRefined.allFinite() &&
                            std::isfinite(preFineFitness) &&
                            preFineOverlap >= preFineMinOverlap &&
                            preFineCorrectionTranslation <=
                                preFineMaxCorrection &&
                            preFineCorrectionRotation <= preFineMaxRotation;
                    }

                    const auto symmetricOverlap = [](float forward,
                                                     float reverse) {
                        const float denominator = forward + reverse;
                        return denominator > 1e-6f
                            ? 2.0f * forward * reverse / denominator
                            : 0.0f;
                    };
                    const float coarseSymmetric = symmetricOverlap(
                        coarseOverlap, coarseReverseOverlap);
                    const float fineSymmetric = symmetricOverlap(
                        preFineOverlap, preFineReverseOverlap);
                    ORB_SLAM3::RgbdCameraPathOverlapReport refinedPathReport;
                    if (routePathConstraint && preFineAccepted) {
                        refinedPathReport = ORB_SLAM3::RgbdPriorRouteFusion::
                            EvaluateCameraPathOverlap(
                                denseSourceCameraPath,
                                registrationReferenceRoutes,
                                preFineRefined,
                                routePathDistance,
                                routePathLocalRadius);
                    }
                    const float refinedPathOverlap = refinedPathReport.valid
                        ? refinedPathReport.symmetric_overlap : 0.0f;
                    const bool routePathAccepted = !routePathConstraint ||
                        (refinedPathReport.valid &&
                         refinedPathOverlap >= minimumRoutePathOverlap);
                    const bool candidateAccepted =
                        preFineAccepted && routePathAccepted;
                    const float geometryScore = candidateAccepted
                        ? fineSymmetric + 0.30f * coarseSymmetric +
                              0.10f * denseHypothesisOverlaps[slot] -
                              0.005f * (coarseCorrectionTranslation +
                                        preFineCorrectionTranslation) -
                              0.001f * (coarseCorrectionRotation +
                                        preFineCorrectionRotation) +
                              (routePathConstraint
                                   ? routePathWeight * refinedPathOverlap
                                   : 0.0f)
                        : -std::numeric_limits<float>::infinity();

                    std::cout << "[RGB-D hypothesis ICP "
                              << denseHypothesisIndices[slot]
                              << "/"
                              << sparseHypothesisLabels[static_cast<size_t>(
                                     denseHypothesisIndices[slot])]
                              << "/"
                              << (denseHypothesisOccupancyCorrected[slot]
                                      ? "occupancy" : "sparse-seed")
                              << "] occupancy="
                              << denseHypothesisOverlaps[slot]
                              << " path="
                              << denseHypothesisPathOverlaps[slot]
                              << "->" << refinedPathOverlap
                              << " (raw_reverse="
                              << refinedPathReport.reverse_overlap
                              << " local_reverse="
                              << refinedPathReport.local_reverse_overlap
                              << " local_ref="
                              << refinedPathReport.local_reference_positions
                              << ")"
                              << " coarse_overlap=" << coarseOverlap << "/"
                              << coarseReverseOverlap
                              << " fine_overlap=" << preFineOverlap << "/"
                              << preFineReverseOverlap
                              << " correction=" << coarseCorrectionTranslation
                              << "+" << preFineCorrectionTranslation << " m, "
                              << coarseCorrectionRotation << "+"
                              << preFineCorrectionRotation
                              << " deg score=" << geometryScore << " => "
                              << (candidateAccepted
                                      ? "accepted"
                                      : (preFineAccepted
                                             ? "route-rejected"
                                             : "geometry-rejected"))
                              << std::endl;

                    if (!candidateAccepted) {
                        continue;
                    }
                    DenseRegistrationCandidate registrationCandidate;
                    registrationCandidate.transform = preFineRefined;
                    registrationCandidate.global_score = geometryScore;
                    registrationCandidate.hypothesis_index =
                        denseHypothesisIndices[slot];
                    registrationCandidate.occupancy_corrected =
                        denseHypothesisOccupancyCorrected[slot];
                    registrationCandidate.diagnostics =
                        denseHypothesisDiagnostics[slot];
                    denseRegistrationCandidates.push_back(
                        std::move(registrationCandidate));
                    const int registrationCandidateIndex =
                        static_cast<int>(denseRegistrationCandidates.size()) - 1;
                    if (geometryScore <= selectedGeometryScore) {
                        continue;
                    }
                    selectedGeometryScore = geometryScore;
                    selectedHypothesis = denseHypothesisIndices[slot];
                    selectedRegistrationCandidate = registrationCandidateIndex;
                    selectedOccupancyCorrected =
                        denseHypothesisOccupancyCorrected[slot];
                    denseGlobalDiag = denseHypothesisDiagnostics[slot];
                    T_final = preFineRefined;
                    denseCoarseAccepted = true;
                }
                std::cout << "[RGB-D global registration] sparse="
                          << sparseHypotheses.size()
                          << " occupancy_valid="
                          << denseHypothesisTransforms.size()
                          << " icp_tested=" << testedHypotheses
                          << " selected=" << selectedHypothesis
                          << "/"
                          << (selectedOccupancyCorrected
                                  ? "occupancy" : "sparse-seed")
                          << " geometry_score=" << selectedGeometryScore
                          << " => "
                          << (denseCoarseAccepted ? "accepted" : "rejected")
                          << std::endl;
            } else {
                std::cout << "[RGB-D global registration] insufficient dense points: "
                          << denseSource.size() << "/" << denseTarget.size()
                          << std::endl;
            }
        }

        // Consensus refinement is now allowed only after dense geometry has
        // selected a plausible aisle. Its correction is bounded in metric mode.
        const int kBA_MinContrib = std::max(1, min_contributors);
        float baRMSE = std::numeric_limits<float>::infinity();
        int baAnchors = 0;
        if (!useGroundTruthPoses &&
            (!denseAlignmentRequested || denseCoarseAccepted)) {
            const Eigen::Matrix4f beforeBA = T_final;
            const Eigen::Matrix4f baCandidate =
                updater.RefineAlignmentWithConsensusVoxels(
                    pNewMap, bmap, beforeBA,
                    /*minContributors=*/kBA_MinContrib,
                    /*maxIter=*/5,
                    /*convergenceEps=*/1e-4f,
                    /*minAnchors=*/30,
                    /*huberThresh=*/0.10f,
                    &baRMSE,
                    &baAnchors);
            const Eigen::Matrix4f baCorrection = baCandidate * beforeBA.inverse();
            const float baCorrectionTranslation =
                baCorrection.block<3, 1>(0, 3).norm();
            const float baCorrectionRotation = RotationAngleDegrees(baCorrection);
            const float maxBaCorrection = EnvFloatValue(
                "ROOM_MAPPING_RGBD_BA_MAX_TRANSLATION", 0.35f, 0.0f, 2.0f);
            const float maxBaRotation = EnvFloatValue(
                "ROOM_MAPPING_RGBD_BA_MAX_ROTATION", 3.0f, 0.0f, 20.0f);
            const bool acceptBA = !isRgbdMode ||
                (baCandidate.allFinite() &&
                 baCorrectionTranslation <= maxBaCorrection &&
                 baCorrectionRotation <= maxBaRotation);
            if (acceptBA) T_final = baCandidate;
            std::cout << "[main] consensus BA correction="
                      << baCorrectionTranslation << " m, "
                      << baCorrectionRotation << " deg => "
                      << (acceptBA ? "accepted" : "rejected") << std::endl;
        } else if (useGroundTruthPoses) {
            // The injected camera poses already share the released metric
            // world frame.  A consensus BA correction here would turn an
            // oracle-pose experiment into another registration experiment.
            std::cout << "[GT pose] 跳过共识 BA，保持 T_client_to_global=I"
                      << std::endl;
        }

        // Fine ICP is the final geometric verifier. In RGB-D mode a failed
        // dense verification rejects the whole update, regardless of BA anchors.
        if (denseAlignmentRequested && denseCoarseAccepted) {
            const float fineDistance = EnvFloatValue(
                "ROOM_MAPPING_RGBD_DENSE_ICP_DISTANCE", 0.20f,
                std::max(0.05f, voxelSize), 1.0f);
            const float minOverlap = EnvFloatValue(
                "ROOM_MAPPING_RGBD_DENSE_ICP_MIN_OVERLAP", 0.20f, 0.0f, 1.0f);
            const float maxCorrection = EnvFloatValue(
                "ROOM_MAPPING_RGBD_DENSE_ICP_MAX_TRANSLATION", 0.30f, 0.0f, 2.0f);
            const float maxRotation = EnvFloatValue(
                "ROOM_MAPPING_RGBD_DENSE_ICP_MAX_ROTATION", 5.0f, 0.0f, 30.0f);
            const Eigen::Matrix4f fineSeed = T_final;
            const Eigen::Matrix4f denseRefined = updater.ICPRefinePoints(
                denseSource, denseTarget, fineSeed, fineDistance, 50,
                &denseFitness, &denseOverlap);
            const Eigen::Matrix4f correction = denseRefined * fineSeed.inverse();
            const float correctionTranslation =
                correction.block<3, 1>(0, 3).norm();
            const float correctionRotation = RotationAngleDegrees(correction);
            denseAlignmentAccepted = denseRefined.allFinite() &&
                std::isfinite(denseFitness) && denseOverlap >= minOverlap &&
                correctionTranslation <= maxCorrection &&
                correctionRotation <= maxRotation;
            std::cout << "[RGB-D fine ICP] fitness=" << denseFitness
                      << " overlap=" << denseOverlap
                      << " correction=" << correctionTranslation << " m, "
                      << correctionRotation << " deg => "
                      << (denseAlignmentAccepted ? "accepted" : "rejected")
                      << std::endl;
            if (denseAlignmentAccepted) T_final = denseRefined;
        }
        std::cout << "[main] T_client_to_global (dense verified) =\n"
                  << T_final << std::endl;

        // ---- 配准守门员 ----
        // RGB-D requires final dense acceptance. Sparse RANSAC/BA cannot
        // overrule a geometric rejection in a repeated warehouse aisle.
        float scaleNow = 0.f;
        {
            Eigen::Matrix3f R = T_final.block<3,3>(0,0);
            scaleNow = std::cbrt(std::abs(R.determinant()));
        }
        const float kScaleMinAccept = isRgbdMode ? 0.98f : 0.25f;
        const float kScaleMaxAccept = isRgbdMode ? 1.02f : 4.0f;
        const int   kMinRansacInliers = 12;
        const float kBaRMSEReject     = 0.5f;   // 共识区域平均偏差 50cm 以上必拒
        const float kFitnessReject    = 0.5f;   // ICP 兜底
        const float kMinVoxelOverlap  = 0.02f;  // 异路线局部重叠：至少有少量变换后体素落在旧图上
        const int   kBaTrustAnchors   = 30;     // BA 信号充足门槛

        bool rejectAlign = false;
        std::string rejectReason;
        if (useGroundTruthPoses) {
            rejectAlign = false;
            T_final = Eigen::Matrix4f::Identity();
        } else if (denseAlignmentRequested && !denseAlignmentAccepted) {
            rejectAlign = true;
            std::ostringstream oss;
            oss << "dense registration rejected: attempted="
                << denseAlignmentAttempted
                << ", globalEvidence=" << denseGlobalEvidence
                << ", coarseAccepted=" << denseCoarseAccepted
                << ", fineFitness=" << denseFitness
                << ", fineOverlap=" << denseOverlap;
            rejectReason = oss.str();
        } else if (!std::isfinite(scaleNow) || scaleNow < kScaleMinAccept || scaleNow > kScaleMaxAccept) {
            rejectAlign = true;
            std::ostringstream oss;
            oss << "scale=" << scaleNow
                << " outside [" << kScaleMinAccept << ", " << kScaleMaxAccept << "]";
            rejectReason = oss.str();
        } else if (!denseAlignmentRequested) {
            if (alignDiag.ransacInliers < kMinRansacInliers) {
                rejectAlign = true;
                std::ostringstream oss;
                oss << "RANSAC inliers=" << alignDiag.ransacInliers
                    << "/" << alignDiag.featureMatches
                    << " ratio=" << alignDiag.ransacInlierRatio
                    << " below " << kMinRansacInliers;
                rejectReason = oss.str();
            } else if (baAnchors >= kBaTrustAnchors &&
                       std::isfinite(baRMSE)) {
                if (baRMSE > kBaRMSEReject) {
                    rejectAlign = true;
                    std::ostringstream oss;
                    oss << "BA RMSE=" << baRMSE
                        << " m > " << kBaRMSEReject
                        << " (anchors=" << baAnchors << ")";
                    rejectReason = oss.str();
                }
            } else if (icpFitness > kFitnessReject ||
                       alignDiag.selectedVoxelOverlap < kMinVoxelOverlap) {
                rejectAlign = true;
                std::ostringstream oss;
                oss << "ICP/overlap gate failed: fitness=" << icpFitness
                    << " (max " << kFitnessReject << ")"
                    << ", voxelOverlap=" << alignDiag.selectedVoxelOverlap
                    << " (min " << kMinVoxelOverlap << ")"
                    << ", BA anchors=" << baAnchors;
                rejectReason = oss.str();
            }
        }

        const std::vector<ORB_SLAM3::KeyFrame*> keyframesForDelta =
            CollectGeometryKeyframes(
                pNewMap, denseConfig.include_recovery_keyframes);

        ORB_SLAM3::RgbdKeyframeCorrectionVector densePoseCorrections;
        RgbdDensePoseDiagnostics densePoseDiagnostics;
        RgbdGeometryGateDecision geometryGate;
        if (isRgbdMode && !rejectAlign) {
            if (useGroundTruthPoses) {
                std::cout << "[GT pose] 跳过局部 RGB-D 位姿修正和几何守门"
                          << std::endl;
            } else if (priorFusionRequested) {
                std::cout << "[RGB-D local pose] deferred: unchanged-prior "
                             "routes will be refined symmetrically"
                          << std::endl;
                densePoseCorrections = BuildPlanarPoseCorrections(
                    pNewMap, T_final, planarPoseConfig,
                    "unchanged-prior route");
            } else {
                densePoseCorrections = RefineRgbdDensePoses(
                    pNewMap, depthSource, sourceFps, T_final,
                    denseMapper, &bmap, voxelSize, planarPoseConfig,
                    &densePoseDiagnostics);
                geometryGate = EvaluateRgbdGeometryGate(
                    densePoseDiagnostics);
                std::cout << "[RGB-D geometry gate] "
                          << (geometryGate.enabled ? "enabled" : "disabled")
                          << " candidate=global_best"
                          << " decision="
                          << (geometryGate.trusted ? "trusted" : "quarantined")
                          << " reason=" << geometryGate.reason << std::endl;

                bool localCandidateAccepted =
                    !geometryGate.enabled || geometryGate.trusted;
                if (!localCandidateAccepted &&
                    EnvFlagEnabled(
                        "ROOM_MAPPING_RGBD_RETRY_ALIGNMENT_CANDIDATES", true) &&
                    denseRegistrationCandidates.size() > 1u) {
                    std::vector<size_t> retryOrder(
                        denseRegistrationCandidates.size());
                    std::iota(retryOrder.begin(), retryOrder.end(), 0u);
                    std::sort(retryOrder.begin(), retryOrder.end(),
                        [&](size_t left, size_t right) {
                            return denseRegistrationCandidates[left].global_score >
                                   denseRegistrationCandidates[right].global_score;
                        });
                    const int retryLimit = EnvIntValue(
                        "ROOM_MAPPING_RGBD_RETRY_ALIGNMENT_MAX", 8, 1, 24);
                    int retries = 0;
                    const float retryFineDistance = EnvFloatValue(
                        "ROOM_MAPPING_RGBD_DENSE_ICP_DISTANCE", 0.20f,
                        std::max(0.05f, voxelSize), 1.0f);
                    const float retryMinOverlap = EnvFloatValue(
                        "ROOM_MAPPING_RGBD_DENSE_ICP_MIN_OVERLAP",
                        0.20f, 0.0f, 1.0f);
                    const float retryMaxCorrection = EnvFloatValue(
                        "ROOM_MAPPING_RGBD_DENSE_ICP_MAX_TRANSLATION",
                        0.30f, 0.0f, 2.0f);
                    const float retryMaxRotation = EnvFloatValue(
                        "ROOM_MAPPING_RGBD_DENSE_ICP_MAX_ROTATION",
                        5.0f, 0.0f, 30.0f);
                    std::cout << "[RGB-D geometry gate] global-best candidate "
                                 "quarantined; retrying "
                              << std::min(
                                     retryLimit,
                                     static_cast<int>(retryOrder.size()) - 1)
                              << " alternative candidate(s)" << std::endl;
                    for (const size_t candidateIndex : retryOrder) {
                        if (retries >= retryLimit) break;
                        if (static_cast<int>(candidateIndex) ==
                            selectedRegistrationCandidate) {
                            continue;
                        }
                        ++retries;
                        const DenseRegistrationCandidate& candidate =
                            denseRegistrationCandidates[candidateIndex];
                        const Eigen::Matrix4f candidateSeed =
                            candidate.transform;
                        float retryFitness =
                            std::numeric_limits<float>::infinity();
                        float retryOverlap = 0.0f;
                        const Eigen::Matrix4f retryRefined =
                            updater.ICPRefinePoints(
                                denseSource, denseTarget, candidateSeed,
                                retryFineDistance, 50, &retryFitness,
                                &retryOverlap);
                        const Eigen::Matrix4f retryCorrection =
                            retryRefined * candidateSeed.inverse();
                        const float retryTranslation =
                            retryCorrection.block<3, 1>(0, 3).norm();
                        const float retryRotation =
                            RotationAngleDegrees(retryCorrection);
                        const bool retryGeometryAccepted =
                            retryRefined.allFinite() &&
                            std::isfinite(retryFitness) &&
                            retryOverlap >= retryMinOverlap &&
                            retryTranslation <= retryMaxCorrection &&
                            retryRotation <= retryMaxRotation;
                        std::cout << "[RGB-D geometry retry " << retries
                                  << "] global_score="
                                  << candidate.global_score
                                  << " fine_overlap=" << retryOverlap
                                  << " correction=" << retryTranslation
                                  << " m/" << retryRotation << " deg => "
                                  << (retryGeometryAccepted
                                          ? "ICP-accepted"
                                          : "ICP-rejected") << std::endl;
                        if (!retryGeometryAccepted) continue;

                        RgbdDensePoseDiagnostics retryDiagnostics;
                        auto retryCorrections = RefineRgbdDensePoses(
                            pNewMap, depthSource, sourceFps, retryRefined,
                            denseMapper, &bmap, voxelSize, planarPoseConfig,
                            &retryDiagnostics);
                        const RgbdGeometryGateDecision retryGate =
                            EvaluateRgbdGeometryGate(retryDiagnostics);
                        std::cout << "[RGB-D geometry retry " << retries
                                  << "] gate="
                                  << (retryGate.trusted ? "trusted" :
                                      "quarantined")
                                  << " reason=" << retryGate.reason
                                  << std::endl;
                        if (retryGate.enabled && !retryGate.trusted) {
                            continue;
                        }

                        T_final = retryRefined;
                        denseFitness = retryFitness;
                        denseOverlap = retryOverlap;
                        densePoseCorrections = std::move(retryCorrections);
                        densePoseDiagnostics = retryDiagnostics;
                        geometryGate = retryGate;
                        denseGlobalDiag = candidate.diagnostics;
                        selectedRegistrationCandidate =
                            static_cast<int>(candidateIndex);
                        localCandidateAccepted = true;
                        std::cout << "[RGB-D geometry gate] selected fallback "
                                     "candidate index="
                                  << candidateIndex << std::endl;
                        break;
                    }
                }
                if (!localCandidateAccepted) {
                    rejectAlign = true;
                    rejectReason = "RGB-D geometry gate quarantined route: " +
                                   geometryGate.reason;
                }
            }
        }

        ORB_SLAM3::BeliefMapMerger::MergeReport rep;
        bool priorFusionApplied = false;
        std::string priorArchivePath;
        std::string currentPriorRouteId;
        ORB_SLAM3::RgbdPriorRouteVector priorRoutes;
        std::vector<std::tuple<ORB_SLAM3::VoxelKey, Eigen::Vector3f, cv::Mat>>
            priorRebuiltSeeds;
        if (priorFusionRequested && !rejectAlign) {
            priorArchivePath = bmap.GetMeta(
                "rgbd.prior_route_archive",
                ORB_SLAM3::RgbdPriorRouteFusion::ArchivePath(repoDir));
            if (!ORB_SLAM3::RgbdPriorRouteFusion::Load(
                    priorArchivePath, priorRoutes)) {
                rejectAlign = true;
                rejectReason = "prior-route archive is missing or invalid: " +
                               priorArchivePath;
            } else {
                // BuildRoute applies the frame corrections exactly once. The
                // sampled frames therefore stay at T_final here; passing the
                // same corrections to SampleSurfaceFrames would double-warp
                // the route before joint optimization.
                const auto archiveFrames = denseMapper.SampleSurfaceFrames(
                    pNewMap, depthSource, sourceFps, T_final,
                    denseConfig.surface_pixel_step,
                    denseConfig.max_surface_samples_per_keyframe);
                currentPriorRouteId = ResolvePriorRouteId(inputPath, robotId);
                auto currentRoute =
                    ORB_SLAM3::RgbdPriorRouteFusion::BuildRoute(
                        currentPriorRouteId,
                        archiveFrames, densePoseCorrections);
                if (currentRoute.frames.empty()) {
                    rejectAlign = true;
                    rejectReason =
                        "current prior route produced no reusable RGB-D frames";
                } else {
                    ORB_SLAM3::RgbdPriorRouteFusion::AddOrReplace(
                        std::move(currentRoute), priorRoutes);
                    ORB_SLAM3::RgbdPriorFusionReport fusionReport;
                    if (!lockGroundTruthPriorRoutes) {
                        const RgbdLocalPosePipelineConfig localPipeline =
                            MakeRgbdLocalPoseConfig(voxelSize);
                        fusionReport =
                            ORB_SLAM3::RgbdPriorRouteFusion::Optimize(
                                priorRoutes, localPipeline.refinement,
                                priorFusionConfig);
                    }
                    if (!lockGroundTruthPriorRoutes &&
                        manhattanYawConfig.enabled) {
                        const ORB_SLAM3::RgbdManhattanYawReport
                            manhattanReport = ORB_SLAM3::RgbdPriorRouteFusion::
                                RegularizeManhattanYaw(
                                    priorRoutes, manhattanYawConfig);
                        PrintRgbdManhattanYawReport(
                            manhattanReport, "joint prior");
                        if (manhattanReport.applied) {
                            bmap.SetMeta("rgbd.manhattan_yaw", "1");
                        }
                    }
                    // Apply the rack-plane joint model before the older
                    // lateral/tilt fallback so the latter cannot bias its
                    // evidence or apply a second correction to the same span.
                    if (!lockGroundTruthPriorRoutes &&
                        rackPlaneConfig.enabled) {
                        const ORB_SLAM3::RgbdRackPlaneReport rackReport =
                            ORB_SLAM3::RgbdPriorRouteFusion::
                                RegularizeManhattanRackPlanes(
                                    priorRoutes, manhattanYawConfig,
                                    rackPlaneConfig);
                        PrintRgbdRackPlaneReport(
                            rackReport, "joint prior");
                        if (rackReport.applied) {
                            bmap.SetMeta(
                                "rgbd.manhattan_rack_plane", "1");
                        }
                    }
                    if (!lockGroundTruthPriorRoutes &&
                        manhattanLateralConfig.enabled) {
                        const ORB_SLAM3::RgbdManhattanLateralReport
                            lateralReport = ORB_SLAM3::RgbdPriorRouteFusion::
                                RegularizeManhattanLateralDrift(
                                    priorRoutes, manhattanYawConfig,
                                    manhattanLateralConfig);
                        PrintRgbdManhattanLateralReport(
                            lateralReport, "joint prior");
                        if (lateralReport.applied) {
                            bmap.SetMeta("rgbd.manhattan_lateral", "1");
                        }
                        if (manhattanLateralConfig.
                                surface_tilt_pass_enabled) {
                            ORB_SLAM3::RgbdManhattanLateralConfig tiltConfig =
                                manhattanLateralConfig;
                            tiltConfig.linear_surface_tilt_only = true;
                            const ORB_SLAM3::RgbdManhattanLateralReport
                                tiltReport = ORB_SLAM3::
                                    RgbdPriorRouteFusion::
                                        RegularizeManhattanLateralDrift(
                                            priorRoutes,
                                            manhattanYawConfig,
                                            tiltConfig);
                            PrintRgbdManhattanLateralReport(
                                tiltReport, "joint prior surface tilt");
                            if (tiltReport.applied) {
                                bmap.SetMeta(
                                    "rgbd.manhattan_surface_tilt", "1");
                            }
                        }
                    }
                    priorRebuiltSeeds =
                        ORB_SLAM3::RgbdPriorRouteFusion::BuildSeedVoxels(
                            priorRoutes, voxelSize);
                    fusionReport.rebuilt_voxels = priorRebuiltSeeds.size();
                    if (priorRoutes.size() < 2 || priorRebuiltSeeds.empty()) {
                        rejectAlign = true;
                        rejectReason =
                            "joint prior fusion requires two non-empty routes";
                    } else {
                        bmap.ClearVoxels();
                        bmap.SeedVoxels(priorRebuiltSeeds);
                        bmap.SetMeta("rgbd.prior_route_archive", priorArchivePath);
                        bmap.SetMeta("rgbd.prior_route_count",
                                     std::to_string(priorRoutes.size()));
                        priorFusionApplied = true;
                        rep.voxels_observed = priorRebuiltSeeds.size();
                        rep.voxels_added_to_map = priorRebuiltSeeds.size();
                        std::cout
                            << "[RGB-D prior fusion] rebuilt authoritative prior: routes="
                            << priorRoutes.size()
                            << " iterations=" << fusionReport.iterations_run
                            << " accepted_updates="
                            << fusionReport.route_updates_accepted
                            << " segmented="
                            << fusionReport.segmented_updates_accepted
                            << " corrected_frames="
                            << fusionReport.frames_corrected
                            << " max_correction="
                            << fusionReport.maximum_applied_translation_m
                            << " m/"
                            << fusionReport.maximum_applied_rotation_deg
                            << " deg voxels=" << priorRebuiltSeeds.size()
                            << std::endl;
                    }
                }
            }
        }

        bool currentRoutePoseCorrectionsApplied = false;
        if (isRgbdMode) {
            denseTrajectoryClientToGlobal = T_final;
            denseTrajectoryCorrections = densePoseCorrections;
            if (priorFusionApplied && !currentPriorRouteId.empty()) {
                for (const auto& route : priorRoutes) {
                    if (route.route_id != currentPriorRouteId) continue;
                    const auto routeCorrections = BuildTransientRouteCorrections(
                        route);
                    if (!routeCorrections.empty()) {
                        denseTrajectoryCorrections = routeCorrections;
                        // Joint prior fusion may have corrected the current
                        // route after the first dense pass (for example with
                        // the rack-plane model).  Use that same effective
                        // pose field for this update's occupied surfaces and
                        // visibility rays; otherwise the rebuilt prior and
                        // the newly merged observations are written in two
                        // slightly different geometries.
                        densePoseCorrections = routeCorrections;
                        currentRoutePoseCorrectionsApplied = true;
                    }
                    break;
                }
            }
            denseTrajectoryAvailable = true;
        }

        if (currentRoutePoseCorrectionsApplied) {
            std::cout << "[RGB-D final pose] current route corrections from "
                         "joint prior fusion will be used for dense surfaces "
                         "and visibility" << std::endl;
        }

        // Keep sparse descriptor points in the same effective frame as the
        // dense observation.  This is especially important after local pose
        // refinement or prior-route fusion: using T_final alone would put
        // newly inserted sidecar points back on the uncorrected trajectory.
        std::unordered_map<
            const ORB_SLAM3::KeyFrame*, const Eigen::Matrix4f*>
            sidecarCorrections;
        if (isRgbdMode) {
            sidecarCorrections.reserve(denseTrajectoryCorrections.size());
            for (const auto& item : denseTrajectoryCorrections) {
                if (item.keyframe && item.support_windows > 0 &&
                    item.correction.allFinite()) {
                    sidecarCorrections[item.keyframe] = &item.correction;
                }
            }
        }
        CorrectedSparseSidecarStats sidecarStats;
        const float maximumSidecarPointCorrectionM =
            SidecarMaximumPointCorrectionM();
        const auto effectiveSparsePoint =
            [&](ORB_SLAM3::MapPoint* mapPoint) {
                if (!isRgbdMode) {
                    return mapPoint
                        ? mapPoint->GetWorldPos()
                        : Eigen::Vector3f::Constant(
                            std::numeric_limits<float>::quiet_NaN());
                }
                return CorrectedSparseMapPointPosition(
                    mapPoint, T_final, sidecarCorrections,
                    maximumSidecarPointCorrectionM, &sidecarStats);
            };

        // This is the only dense observation materialization for an update.
        // It deliberately happens after global registration, local/frame-graph
        // refinement, and optional prior-route fusion have made their final
        // decisions, so no intermediate pose estimate can leak into the map.
        ORB_SLAM3::DeltaBuilder builder(robotId, voxelSize);
        auto delta = builder.Build(
            pNewMap, T_final, keyframesForDelta, observable_radius);
        const size_t correctedDeltaViews = isRgbdMode
            ? ApplyPoseCorrectionsToDelta(
                delta, keyframesForDelta, densePoseCorrections, T_final)
            : 0;
        if (isRgbdMode && !rejectAlign) {
            const auto dense = denseMapper.Build(
                pNewMap, depthSource, sourceFps, T_final,
                &densePoseCorrections,
                priorFusionRequested ? nullptr : &bmap);
            ORB_SLAM3::RgbdDenseMapper::MergeIntoDelta(dense, delta);
            if (delta.hits.empty()) {
                rejectAlign = true;
                rejectReason = "RGB-D dense mapper produced no occupied voxels";
            }
        }
        if (correctedDeltaViews > 0) {
            std::cout << "[RGB-D final pose] visibility views corrected="
                      << correctedDeltaViews << "/"
                      << delta.keyframe_views.size()
                      << " (dense surface and free-space share the same poses)"
                      << std::endl;
        }
        std::vector<Eigen::Vector3f> alignedObservationForViewer;
        size_t alignedObservationCount = 0;
        if (isRgbdMode && rejectAlign && !denseSource.empty()) {
            alignedObservationCount = denseSource.size();
            alignedObservationForViewer.reserve(
                std::min(denseSource.size(), viewerMaximumPoints));
            for (const Eigen::Vector3f& point : denseSource) {
                if (alignedObservationForViewer.size() >= viewerMaximumPoints) {
                    break;
                }
                const Eigen::Vector3f global =
                    ORB_SLAM3::MapUpdater::TransformPoint(point, T_final);
                if (global.allFinite()) {
                    alignedObservationForViewer.push_back(global);
                }
            }
        } else {
            alignedObservationCount = delta.hits.size();
            alignedObservationForViewer.reserve(
                std::min(delta.hits.size(), viewerMaximumPoints));
            for (const auto& hit : delta.hits) {
                if (alignedObservationForViewer.size() >= viewerMaximumPoints) {
                    break;
                }
                if (hit.centroid.allFinite()) {
                    alignedObservationForViewer.push_back(hit.centroid);
                }
            }
        }
        std::vector<ORB_SLAM3::MapUpdateViewer::CameraFrustum> frustumsForViewer =
            MakeViewerFrustums(delta);
        if (rejectAlign) {
            std::cerr << "[main] 拒收本轮配准：" << rejectReason
                      << "\n          不会执行 Merge，也不写盘。"
                      << "\n          仅在 viewer 中展示新地图（蓝色）以便排查。"
                      << std::endl;
        } else if (priorFusionApplied) {
            std::cout << "[Merge] skipped Bayesian change update: "
                         "this run rebuilt the unchanged RGB-D prior"
                      << std::endl;
        } else {
            ORB_SLAM3::BeliefMapMerger::Config mcfg;
            mcfg.decayAlpha      = decay_alpha;
            mcfg.minContributors = min_contributors;
            if (isRgbdMode) {
                if (geometryGate.enabled && geometryGate.trusted) {
                    mcfg.minContributors = EnvIntValue(
                        "ROOM_MAPPING_RGBD_TRUSTED_ROUTE_MIN_CONTRIBUTORS",
                        1, 1, 32);
                    std::cout << "[RGB-D geometry gate] trusted route may "
                                 "promote coherent depth surfaces with "
                              << mcfg.minContributors
                              << " contributor(s)" << std::endl;
                }
                // RGB-D 删除只接受实测射线自由空间，不再把“没提到 ORB
                // 特征”误当成物体消失。
                mcfg.enableViewBasedMisses = false;
                mcfg.enableProjectionProbe = false;
                mcfg.enableRayFreeSpace = true;
                mcfg.minRayFreeViews = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MIN_FREE_VIEWS", 2, 1, 20);
                mcfg.maxRayFreeObservations = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MAX_FREE_EVIDENCE", 3, 1, 10);
                mcfg.L_RAY_FREE = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_L_FREE", -0.75f, -3.0f, -0.05f);
                mcfg.enableProjectedDepthFreeSpace = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_PROJECTED_FREE", true);
                mcfg.minProjectedFreeViews = EnvIntValue(
                    "ROOM_MAPPING_RGBD_PROJECTED_MIN_VIEWS", 3, 1, 20);
                mcfg.projectedFreeConsensusMargin = EnvIntValue(
                    "ROOM_MAPPING_RGBD_PROJECTED_CONSENSUS_MARGIN", 2, 0, 20);
                mcfg.maxProjectedFreeObservations = EnvIntValue(
                    "ROOM_MAPPING_RGBD_PROJECTED_MAX_EVIDENCE", 4, 1, 10);
                mcfg.projectedHitProtectionRadiusVoxels = EnvIntValue(
                    "ROOM_MAPPING_RGBD_PROJECTED_HIT_PROTECTION_RADIUS",
                    0, 0, 3);
                mcfg.L_PROJECTED_FREE = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_L_PROJECTED_FREE",
                    -1.0f, -3.0f, -0.05f);
                mcfg.minDemoteMisses = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MIN_DEMOTE_MISSES", 4, 1, 50);
                mcfg.minDemoteFreeSpaceContributors = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MIN_FREE_CONTRIBUTORS", 1, 1, 32);
                mcfg.minCandidatePositive = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MIN_CANDIDATE_POSITIVE", 1, 1, 20);
                mcfg.minCandidateClusterSize = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MIN_CANDIDATE_CLUSTER", 2, 1, 1000);
                mcfg.minCandidateWeight = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_MIN_CANDIDATE_WEIGHT", 1.0f,
                    0.0f, 100.0f);
                mcfg.minCandidateViews = EnvIntValue(
                    "ROOM_MAPPING_RGBD_MIN_CANDIDATE_VIEWS", 2, 1, 1000);
                mcfg.enableCoherentFreeSpace = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_COHERENT_FREE", true);
                mcfg.coherentFreeRadiusVoxels = EnvIntValue(
                    "ROOM_MAPPING_RGBD_COHERENT_RADIUS", 2, 1, 6);
                mcfg.coherentMinFreeNeighbors = EnvIntValue(
                    "ROOM_MAPPING_RGBD_COHERENT_MIN_NEIGHBORS", 4, 1, 64);
                mcfg.coherentMinComponentSize = EnvIntValue(
                    "ROOM_MAPPING_RGBD_COHERENT_MIN_COMPONENT", 4, 1, 1000);
                mcfg.coherentHitProtectionRadiusVoxels = EnvIntValue(
                    "ROOM_MAPPING_RGBD_HIT_PROTECTION_RADIUS", 2, 0, 6);
                mcfg.coherentFreeObservations = EnvIntValue(
                    "ROOM_MAPPING_RGBD_COHERENT_EVIDENCE", 3, 1, 10);
                // Reversible neighbourhood deletion: only RGB-D runs enable
                // it by default.  The six-connected radius-1 setting is a
                // conservative 5 cm band for the usual 0.05 m update voxel.
                mcfg.enableSoftDelete = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_SOFT_DELETE", true);
                mcfg.enableTombstoneRecovery = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_TOMBSTONE_RECOVERY", true);
                mcfg.minTombstoneRestoreViews = EnvIntValue(
                    "ROOM_MAPPING_RGBD_RESTORE_MIN_VIEWS", 2, 1, 100);
                mcfg.tombstoneRestoreBelief = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_RESTORE_BELIEF", 0.50f,
                    0.21f, 0.95f);
                mcfg.enableNeighborhoodCarving = EnvFlagEnabled(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE", true);
                mcfg.neighborhoodCarveRadiusVoxels = EnvIntValue(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE_RADIUS", 1, 1, 4);
                mcfg.neighborhoodCarveMinFreeViews = EnvIntValue(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE_MIN_VIEWS", 2, 1, 20);
                mcfg.neighborhoodCarveMinFreeNeighbors = EnvIntValue(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE_MIN_NEIGHBORS", 2, 1, 26);
                mcfg.neighborhoodCarveEvidenceObservations = EnvIntValue(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE_EVIDENCE", 2, 1, 10);
                mcfg.neighborhoodCarveHitProtectionRadiusVoxels = EnvIntValue(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE_HIT_RADIUS", 1, 0, 4);
                mcfg.L_NEIGHBOR_CARVE = EnvFloatValue(
                    "ROOM_MAPPING_RGBD_NEIGHBOR_CARVE_L_FREE", -0.75f,
                    -3.0f, -0.05f);
            }
            ORB_SLAM3::BeliefMapMerger merger(&bmap, mcfg);
            // 恢复上次的 robot_id → bit 分配（关键：保证跨进程一致性）
            merger.LoadAssignments(bmap);
            rep = merger.Merge(delta);

            std::cout << "[Merge] observed=" << rep.voxels_observed
                      << " added=" << rep.voxels_added_to_map
                      << " removed=" << rep.voxels_removed_from_map
                      << " pending=" << rep.voxels_pending
                      << " blockers(belief/contrib/view/positive/weight/not_current/cluster)="
                      << rep.commit.pending_low_belief << "/"
                      << rep.commit.pending_contributors << "/"
                      << rep.commit.pending_view_bins << "/"
                      << rep.commit.pending_positive_count << "/"
                      << rep.commit.pending_weight << "/"
                      << rep.commit.pending_not_current << "/"
                      << rep.commit.pending_cluster
                      << " proj(confirm/miss/unknown)="
                      << rep.projected_confirmed << "/"
                      << rep.projected_missed << "/"
                      << rep.projected_unknown
                      << " ray_free=" << rep.raycast_missed
                      << " projected_depth_free="
                      << rep.projected_depth_missed
                      << " projected_conflict="
                      << rep.projected_depth_conflicted
                      << " coherent_free=" << rep.coherent_raycast_missed
                      << " components=" << rep.coherent_components
                      << " candidate_views(eligible/rejected)="
                      << rep.candidate_views_eligible << "/"
                      << rep.candidate_views_rejected
                      << " tombstone(restored/retained)="
                      << rep.tombstones_restored << "/"
                      << rep.commit.tombstones_retained
                      << " neighbor_carve(candidates/updates/protected/removed)="
                      << rep.neighborhood_carve_candidates << "/"
                      << rep.neighborhood_carve_updates << "/"
                      << rep.neighborhood_carve_protected << "/"
                      << rep.neighborhood_carve_removed
                      << std::endl;

            // 保存 robot_id → bit 分配
            merger.SaveAssignments(bmap);
        }

        // promoted / demoted 体素集合：viewer 与 PCD 同步共用
        std::unordered_set<ORB_SLAM3::VoxelKey, ORB_SLAM3::VoxelKeyHash> demotedSet, promotedSet;
        demotedSet.reserve(rep.commit.demoted.size());
        promotedSet.reserve(rep.commit.promoted.size() +
                            rep.commit.restored.size() +
                            priorRebuiltSeeds.size());
        for (const auto& e : rep.commit.demoted)  demotedSet.insert(e.key);
        for (const auto& e : rep.commit.promoted) promotedSet.insert(e.key);
        for (const auto& e : rep.commit.restored) promotedSet.insert(e.key);
        if (priorFusionApplied) {
            for (const auto& seed : priorRebuiltSeeds) {
                promotedSet.insert(std::get<0>(seed));
            }
        }

        // 稀疏侧车只负责后续描述符地图同步；RGB-D Viewer 不再从这里取点。
        std::unordered_set<ORB_SLAM3::VoxelKey, ORB_SLAM3::VoxelKeyHash> oldExistingKeys;
        std::vector<ORB_SLAM3::MapPoint*> toErase;
        for (auto* mp : pOldMap->GetAllMapPoints()) {
            if (!mp || mp->isBad()) continue;
            Eigen::Vector3f p = mp->GetWorldPos();
            auto k = ORB_SLAM3::MapUpdater::PointToVoxel(p, voxelSize);
            if (demotedSet.count(k)) {
                toErase.push_back(mp);
            } else {
                oldExistingKeys.insert(k);
            }
        }

        // Viewer 只在启用时组装数据。RGB-D 模式严格比较更新前/后的
        // committed Belief 体素，不再混用稀疏 ORB 配准侧车。
        if (showUpdateViewer) {
            std::vector<Eigen::Vector3f> previousPoints;
            std::vector<Eigen::Vector3f> addedPoints;
            std::vector<Eigen::Vector3f> removedPoints;
            std::vector<Eigen::Vector3f> beliefPoints;
            std::vector<float> beliefValues;
            std::vector<Eigen::Vector3i> oldVoxelKeys;
            std::vector<Eigen::Vector3i> observedVoxelKeys;
            std::vector<Eigen::Vector3i> candidateVoxelKeys;

            size_t postCommittedCount = 0;
            size_t candidateCount = 0;
            size_t addedCount = 0;
            size_t removedCount = 0;
            const auto postUpdateSnapshot = bmap.Snapshot();
            beliefPoints.reserve(std::min(
                postUpdateSnapshot.size(), viewerMaximumPoints));
            beliefValues.reserve(beliefPoints.capacity());
            candidateVoxelKeys.reserve(std::min(
                postUpdateSnapshot.size(), viewerMaximumVoxels));

            if (isRgbdMode) {
                previousPoints = rgbdOldPointsForViewer;
                oldVoxelKeys = rgbdOldVoxelsForViewer;
                addedPoints.reserve(std::min(
                    postUpdateSnapshot.size(), viewerMaximumPoints));

                for (const auto& voxel : postUpdateSnapshot) {
                    if (!voxel.tombstoned && voxel.centroid.allFinite() &&
                        beliefPoints.size() < viewerMaximumPoints) {
                        beliefPoints.push_back(voxel.centroid);
                        beliefValues.push_back(voxel.Belief());
                    }
                    if (voxel.committed && voxel.centroid.allFinite()) {
                        ++postCommittedCount;
                        if (rgbdCommittedBeforeUpdate.erase(voxel.key) == 0) {
                            ++addedCount;
                            if (addedPoints.size() < viewerMaximumPoints) {
                                addedPoints.push_back(voxel.centroid);
                            }
                        }
                    } else if (!voxel.committed && !voxel.tombstoned) {
                        ++candidateCount;
                        if (candidateVoxelKeys.size() < viewerMaximumVoxels) {
                            candidateVoxelKeys.emplace_back(
                                voxel.key.x, voxel.key.y, voxel.key.z);
                        }
                    }
                }

                removedCount = rgbdCommittedBeforeUpdate.size();
                removedPoints.reserve(std::min(
                    removedCount, viewerMaximumPoints));
                for (const auto& key : rgbdCommittedBeforeUpdate) {
                    if (removedPoints.size() >= viewerMaximumPoints) break;
                    removedPoints.push_back(VoxelCenter(key, voxelSize));
                }
                rgbdCommittedBeforeUpdate.clear();
                rgbdCommittedBeforeUpdate.rehash(0);
            } else {
                std::unordered_set<ORB_SLAM3::VoxelKey,
                                   ORB_SLAM3::VoxelKeyHash> previousVoxelSet;
                previousVoxelSet.reserve(pOldMap->GetAllMapPoints().size());
                std::vector<Eigen::Vector3f> allPreviousPoints;
                allPreviousPoints.reserve(pOldMap->GetAllMapPoints().size());
                for (auto* point : pOldMap->GetAllMapPoints()) {
                    if (!point || point->isBad()) continue;
                    const Eigen::Vector3f position = point->GetWorldPos();
                    allPreviousPoints.push_back(position);
                    previousVoxelSet.insert(
                        ORB_SLAM3::MapUpdater::PointToVoxel(
                            position, voxelSize));
                }
                previousPoints = LimitViewerItems(
                    allPreviousPoints, viewerMaximumPoints);
                for (const auto& key : previousVoxelSet) {
                    if (oldVoxelKeys.size() >= viewerMaximumVoxels) break;
                    oldVoxelKeys.emplace_back(key.x, key.y, key.z);
                }
                addedCount = rep.commit.promoted.size();
                removedCount = rep.commit.demoted.size();
                for (const auto& entry : rep.commit.promoted) {
                    if (addedPoints.size() >= viewerMaximumPoints) break;
                    if (entry.centroid.allFinite()) {
                        addedPoints.push_back(entry.centroid);
                    }
                }
                for (const auto& entry : rep.commit.demoted) {
                    if (removedPoints.size() >= viewerMaximumPoints) break;
                    if (entry.centroid.allFinite()) {
                        removedPoints.push_back(entry.centroid);
                    }
                }
                for (const auto& voxel : postUpdateSnapshot) {
                    if (voxel.committed) ++postCommittedCount;
                    else if (!voxel.tombstoned) ++candidateCount;
                    if (!voxel.tombstoned && voxel.centroid.allFinite() &&
                        beliefPoints.size() < viewerMaximumPoints) {
                        beliefPoints.push_back(voxel.centroid);
                        beliefValues.push_back(voxel.Belief());
                    }
                    if (!voxel.committed && !voxel.tombstoned &&
                        candidateVoxelKeys.size() < viewerMaximumVoxels) {
                        candidateVoxelKeys.emplace_back(
                            voxel.key.x, voxel.key.y, voxel.key.z);
                    }
                }
            }

            std::unordered_set<ORB_SLAM3::VoxelKey,
                               ORB_SLAM3::VoxelKeyHash> observedVoxelSet;
            observedVoxelSet.reserve(std::min(
                alignedObservationForViewer.size(), viewerMaximumVoxels));
            for (const Eigen::Vector3f& point : alignedObservationForViewer) {
                if (!point.allFinite()) continue;
                const auto key = ORB_SLAM3::MapUpdater::PointToVoxel(
                    point, voxelSize);
                if (!observedVoxelSet.insert(key).second) continue;
                if (observedVoxelKeys.size() < viewerMaximumVoxels) {
                    observedVoxelKeys.emplace_back(key.x, key.y, key.z);
                }
            }

            viewer.SetInitialPoints(previousPoints);
            viewer.SetAlignedNewPoints(alignedObservationForViewer);
            viewer.AddAddedPoints(addedPoints);
            viewer.AddRemovedPoints(removedPoints);
            viewer.SetOldVoxels(oldVoxelKeys, voxelSize);
            viewer.SetNewVoxels(observedVoxelKeys, voxelSize);
            viewer.SetBeliefField(beliefPoints, beliefValues);
            viewer.SetCandidateVoxels(candidateVoxelKeys, voxelSize);
            viewer.SetCameraFrustums(frustumsForViewer);

            std::cout << "[Update Viewer 数据] representation="
                      << (isRgbdMode ? "RGB-D dense belief" : "monocular sparse")
                      << " previous="
                      << (isRgbdMode ? rgbdOldCommittedCount
                                     : previousPoints.size())
                      << " observation=" << alignedObservationCount
                      << " post_committed=" << postCommittedCount
                      << " added=" << addedCount
                      << " removed=" << removedCount
                      << " candidates=" << candidateCount
                      << " shown(old/observation/added/removed/belief)="
                      << previousPoints.size() << "/"
                      << alignedObservationForViewer.size() << "/"
                      << addedPoints.size() << "/"
                      << removedPoints.size() << "/"
                      << beliefPoints.size() << std::endl;
        }

        // A diagnostic run executes tracking, registration and Merge in memory
        // but must not mutate any of the persistent map representations.
        const bool updateDryRun = EnvFlagEnabled(
            "ROOM_MAPPING_UPDATE_DRY_RUN", false);

        // 用 belief 的 commit/demote 结果同步到完整 PCD（与上面 viewer 数据共用集合）
        if (!rejectAlign && !updateDryRun) {
            for (auto* mp : toErase) {
                mp->SetBadFlag();
            }

            size_t addedPts = 0;
            for (auto* mp : pNewMap->GetAllMapPoints()) {
                if (!mp || mp->isBad()) continue;
                Eigen::Vector3f g = isRgbdMode
                    ? effectiveSparsePoint(mp)
                    : ORB_SLAM3::MapUpdater::TransformPoint(
                        mp->GetWorldPos(), T_final);
                auto k = ORB_SLAM3::MapUpdater::PointToVoxel(g, voxelSize);
                if (!promotedSet.count(k)) continue;
                if (oldExistingKeys.count(k)) continue;
                auto* pNew = new ORB_SLAM3::MapPoint(g, nullptr, pOldMap);
                cv::Mat desc = mp->GetDescriptor();
                if (!desc.empty() && desc.type() == CV_8U && desc.total() == 32) {
                    pNew->SetDescriptor(desc.clone());
                }
                pOldMap->AddMapPoint(pNew);
                ++addedPts;
            }

            VoxelResampleReport rsReport;
            const bool resampleSparseMap = !isRgbdMode && max_points_per_voxel > 0;
            if (resampleSparseMap) {
                rsReport = ResampleVoxelPointDistribution(
                    pOldMap, bmap, voxelSize, max_points_per_voxel);
            } else {
                rsReport.points_before = pOldMap->GetAllMapPoints().size();
                rsReport.points_after = rsReport.points_before;
                std::cout << "[体素内重采样] 已关闭"
                          << (isRgbdMode ? "（RGB-D 配准侧车保留描述符）" : "")
                          << std::endl;
            }

            std::cout << (isRgbdMode
                    ? "[ORB 稀疏配准侧车同步] "
                    : "[单目主地图同步] ")
                      << "擦除 MapPoint=" << toErase.size()
                      << "，新增 MapPoint=" << addedPts
                      << "，重采样删除 MapPoint="
                      << rsReport.points_removed
                      << "，同步后 ORB MapPoint="
                      << pOldMap->GetAllMapPoints().size();
            if (isRgbdMode) {
                std::cout << "（不是最终稠密地图点数）";
            }
            std::cout << std::endl;
            if (resampleSparseMap) {
                const double denom = std::max<size_t>(1, rsReport.voxels_scored);
                std::cout << "[体素内重采样] voxels=" << rsReport.voxels_total
                          << " resampled=" << rsReport.voxels_resampled
                          << " protected=" << rsReport.voxels_protected
                          << " adaptive_cap=" << rsReport.adaptive_cap
                          << " state(stable/suspect/immature)=" << rsReport.voxels_stable
                          << "/" << rsReport.voxels_suspect
                          << "/" << rsReport.voxels_immature
                          << " target_range=[" << rsReport.min_target_points
                          << "," << rsReport.max_target_points << "]"
                          << " target_mean=" << (rsReport.sum_target_points / denom)
                          << " belief_mean=" << (rsReport.sum_belief / denom)
                          << " precision_mean=" << (rsReport.sum_precision / denom)
                          << " view_mean=" << (rsReport.sum_view_coverage / denom)
                          << " desc_mean=" << (rsReport.sum_desc_consistency / denom)
                          << " miss_mean=" << (rsReport.sum_miss_ratio / denom)
                          << " quality_mean=" << (rsReport.sum_quality / denom)
                          << " complexity_mean=" << (rsReport.sum_complexity / denom)
                          << " shape(planar/linear/complex)=" << rsReport.voxels_planar
                          << "/" << rsReport.voxels_linear
                          << "/" << rsReport.voxels_complex
                          << " points " << rsReport.points_before
                          << " -> " << rsReport.points_after << std::endl;
            }
            bool pcdSaved = false;
            std::string currentObservedPath;
            const bool priorArchiveSaved = !priorFusionApplied ||
                ORB_SLAM3::RgbdPriorRouteFusion::Save(
                    priorArchivePath, priorRoutes);
            if (!priorArchiveSaved) {
                std::cerr << "[RGB-D prior fusion] 联合路线档案写入失败；"
                             "为避免地图与档案不一致，本轮不写回地图"
                          << std::endl;
            } else if (isRgbdMode) {
                bmap.SetMeta("map.representation", "rgbd_voxel_dense_v1");
                bmap.SetMeta("map.alignment_sidecar", alignmentPath);
                bmap.SetMeta("map.alignment_sidecar_corrected", "1");
                CorrectedSparseSidecarStats savedSidecarStats;
                const auto sidecarPointTransform =
                    [&](ORB_SLAM3::MapPoint* mapPoint) -> Eigen::Vector3f {
                        if (!mapPoint) {
                            return Eigen::Vector3f::Constant(
                                std::numeric_limits<float>::quiet_NaN()).eval();
                        }
                        const Eigen::Vector3f point = mapPoint->GetWorldPos();
                        if (!sidecarEnvelope.Contains(point)) {
                            ++savedSidecarStats.points_rejected_by_envelope;
                            return Eigen::Vector3f::Constant(
                                std::numeric_limits<float>::quiet_NaN()).eval();
                        }
                        return point;
                    };
                const bool sidecarSaved = updater.SaveMapToPCD(
                    pOldMap, alignmentPath, sidecarPointTransform);
                const bool denseSaved = bmap.ExportCommittedPCD(mapPath);
                bool currentObservedSaved = true;
                if (EnvFlagEnabled(
                        "ROOM_MAPPING_RGBD_CURRENT_EPOCH_EXPORT", false)) {
                    currentObservedPath = CurrentObservedMapFor(mapPath);
                    const int minimumLiveHits = EnvIntValue(
                        "ROOM_MAPPING_RGBD_CURRENT_MIN_HITS", 1, 1, 1000);
                    const int minimumLiveContributors = EnvIntValue(
                        "ROOM_MAPPING_RGBD_CURRENT_MIN_CONTRIBUTORS",
                        1, 1, 32);
                    bmap.SetMeta(
                        "map.current_observed", currentObservedPath);
                    currentObservedSaved = bmap.ExportCurrentObservedPCD(
                        currentObservedPath, minimumLiveHits,
                        minimumLiveContributors);
                }
                pcdSaved = sidecarSaved && denseSaved &&
                           currentObservedSaved;
                std::cout << "[RGB-D corrected sidecar] new_points_seen="
                          << sidecarStats.points_seen
                          << " corrected=" << sidecarStats.points_with_correction
                          << " fallback=" << sidecarStats.points_without_correction
                          << " correction_samples=" << sidecarStats.correction_samples
                          << " rejected_correction_samples="
                          << sidecarStats.correction_samples_rejected
                          << " points_guarded="
                          << sidecarStats.points_rejected_by_correction_guard
                          << " envelope_rejected="
                          << savedSidecarStats.points_rejected_by_envelope
                          << " max_displacement="
                          << sidecarStats.maximum_displacement_m << " m"
                          << " max_rejected_displacement="
                          << sidecarStats.maximum_rejected_displacement_m << " m"
                          << " (existing sidecar points kept in global frame)"
                          << std::endl;
            } else {
                pcdSaved = updater.SaveMapToPCD(pOldMap, mapPath);
            }
            if (pcdSaved && bmap.Save(repoDir)) {
                std::cout << "[本轮输出汇总]"
                          << (isRgbdMode
                                ? "\n  RGB-D 最终稠密地图（查看/评价）："
                                : "\n  单目最终地图（查看/评价）：")
                          << mapPath
                          << "\n  Belief 状态仓库：" << repoDir;
                if (isRgbdMode) {
                    std::cout << "\n  ORB 稀疏配准侧车（仅配准）："
                              << alignmentPath;
                }
                if (!currentObservedPath.empty()) {
                    std::cout << "\n当前观测地图："
                              << currentObservedPath;
                }
                std::cout << std::endl;
            } else {
                std::cerr << "[地图持久化] 点云写盘失败，已跳过 Belief 状态仓库保存，避免状态不一致。"
                          << std::endl;
            }
        } else if (!rejectAlign) {
            std::cout << "[地图写回] 只读诊断模式：已完成配准和 Merge 统计；"
                         "RGB-D 稠密地图、ORB 稀疏配准侧车和 Belief "
                         "状态仓库均未修改。"
                      << std::endl;
        } else {
            std::cout << "[地图写回] 已跳过（配准被拒收）；RGB-D 稠密地图、"
                         "ORB 稀疏配准侧车和 Belief 状态仓库均保持原样。"
                      << std::endl;
        }

        if (showUpdateViewer) {
            viewer.SetFinished();
            std::cout << "请关闭可视化窗口以退出程序..." << std::endl;
            viewer.WaitUntilClosed();
        }

        delete pOldMap;
    }

    SLAM.Shutdown();

    // Export the RGB-D camera trajectory when an experiment needs an
    // independently estimated SLAM-to-ground-truth alignment.
    const char* trajectoryOutput = std::getenv("ROOM_MAPPING_TRAJECTORY");
    if (trajectoryOutput && trajectoryOutput[0] != '\0') {
        fs_main::path trajectoryPath(trajectoryOutput);
        const fs_main::path trajectoryDir = trajectoryPath.parent_path();
        if (!trajectoryDir.empty()) fs_main::create_directories(trajectoryDir);
        if (useGroundTruthPoses) {
            std::string trajectoryError;
            if (!ExportGroundTruthKeyframeTrajectory(
                    trajectoryPath.string(), pNewMap, groundTruthPoses,
                    groundTruthPosesAreIndexBased, frameTimestamps, sourceFps,
                    &trajectoryError)) {
                std::cerr << "[GT pose] 轨迹导出失败："
                          << trajectoryError << std::endl;
            }
        } else if (isRgbdMode) {
            // Preserve the raw ORB trajectory for diagnostics, but make the
            // requested trajectory match the poses used by dense fusion.
            const fs_main::path rawTrajectoryPath =
                trajectoryPath.parent_path() /
                (trajectoryPath.stem().string() + "_orb_raw" +
                 trajectoryPath.extension().string());
            SLAM.SaveTrajectoryTUM(rawTrajectoryPath.string(), false);
            std::string trajectoryError;
            const bool denseTrajectorySaved = denseTrajectoryAvailable &&
                ExportDenseKeyframeTrajectory(
                    trajectoryPath.string(), pNewMap,
                    denseTrajectoryClientToGlobal,
                    denseTrajectoryCorrections,
                    denseConfig.include_recovery_keyframes,
                    &trajectoryError);
            if (!denseTrajectorySaved) {
                std::cerr << "[RGB-D dense trajectory] 导出失败："
                          << trajectoryError
                          << "；请求路径回退为原始 ORB 轨迹" << std::endl;
                SLAM.SaveTrajectoryTUM(trajectoryPath.string(), false);
            } else {
                std::cout << "[RGB-D dense trajectory] 已写入："
                          << trajectoryPath.string()
                          << "；原始 ORB 轨迹："
                          << rawTrajectoryPath.string() << std::endl;
            }
        } else {
            SLAM.SaveKeyFrameTrajectoryTUM(trajectoryPath.string());
        }
        std::cout << "轨迹已保存：" << trajectoryPath.string() << std::endl;
    }
    std::cout << "程序正常退出" << std::endl;
    return 0;
}
