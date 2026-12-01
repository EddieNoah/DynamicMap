#include "PostScanLocalMapSnapshot.h"

#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <tuple>
#include <utility>

namespace ORB_SLAM3 {
namespace {
using Observation = PostScanLocalMapSnapshot::Observation;
using ObservationVector = PostScanLocalMapSnapshot::ObservationVector;
using Landmark = PostScanLocalMapSnapshot::Landmark;

bool Fail(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

bool DescriptorUsable(const cv::Mat& descriptor) {
    return !descriptor.empty() && descriptor.type() == CV_8U &&
           descriptor.total() == 32;
}

bool DescriptorHex(const cv::Mat& descriptor, std::string* hex) {
    hex->clear();
    if (descriptor.empty()) return true;
    if (!DescriptorUsable(descriptor) || descriptor.dims != 2) return false;
    constexpr char digits[] = "0123456789abcdef";
    for (int row = 0; row < descriptor.rows; ++row)
        for (int column = 0; column < descriptor.cols; ++column) {
            const unsigned char byte = descriptor.at<unsigned char>(row,column);
            hex->push_back(digits[byte >> 4]);
            hex->push_back(digits[byte & 15]);
        }
    return true;
}

bool ObservationUsable(const Observation& observation, bool requireDescriptor = true) {
    if (!observation.camera_from_local.allFinite() ||
        !observation.pixel.allFinite() ||
        !std::isfinite(observation.fx) || observation.fx <= 0.0f ||
        !std::isfinite(observation.fy) || observation.fy <= 0.0f ||
        !std::isfinite(observation.cx) || !std::isfinite(observation.cy) ||
        !std::isfinite(observation.inverse_sigma2) ||
        observation.inverse_sigma2 <= 0.0f ||
        (requireDescriptor && !DescriptorUsable(observation.descriptor))) return false;
    const Eigen::Matrix3f rotation = observation.camera_from_local.block<3,3>(0,0);
    return (rotation.transpose()*rotation-Eigen::Matrix3f::Identity()).norm() < 1e-3f &&
        std::abs(rotation.determinant()-1.0f) < 1e-3f &&
        (observation.camera_from_local.row(3)-Eigen::RowVector4f(0,0,0,1)).norm() < 1e-4f;
}

Eigen::Vector3f CameraCenter(const Observation& observation) {
    return -observation.camera_from_local.block<3,3>(0,0).transpose() *
        observation.camera_from_local.block<3,1>(0,3);
}

bool Residual(const Observation& observation, const Eigen::Vector3d& point,
              Eigen::Vector2d* residual, Eigen::Matrix<double,2,3>* jacobian = nullptr) {
    const Eigen::Matrix3d rotation = observation.camera_from_local.block<3,3>(0,0).cast<double>();
    const Eigen::Vector3d cameraPoint = rotation*point +
        observation.camera_from_local.block<3,1>(0,3).cast<double>();
    if (!cameraPoint.allFinite() || cameraPoint.z() <= 1e-8) return false;
    const double inverseZ = 1.0/cameraPoint.z();
    const double weight = std::sqrt(observation.inverse_sigma2);
    *residual = weight * (Eigen::Vector2d(
        observation.fx*cameraPoint.x()*inverseZ+observation.cx,
        observation.fy*cameraPoint.y()*inverseZ+observation.cy)-
        observation.pixel.cast<double>());
    if (jacobian) {
        Eigen::Matrix<double,2,3> projectionJacobian;
        projectionJacobian << observation.fx*inverseZ, 0,
            -observation.fx*cameraPoint.x()*inverseZ*inverseZ,
            0, observation.fy*inverseZ,
            -observation.fy*cameraPoint.y()*inverseZ*inverseZ;
        *jacobian = weight*projectionJacobian*rotation;
    }
    return residual->allFinite();
}

double Cost(const ObservationVector& observations, const Eigen::Vector3d& point,
            double threshold) {
    double cost = 0.0;
    for (const Observation& observation : observations) {
        Eigen::Vector2d residual;
        if (!Residual(observation, point, &residual)) { cost += 1e8; continue; }
        const double n = residual.norm();
        cost += n <= threshold ? n*n : 2*threshold*n-threshold*threshold;
    }
    return cost;
}

Eigen::Vector3d Refine(const ObservationVector& observations,
                      Eigen::Vector3d point, double threshold, int iterations) {
    double cost = Cost(observations, point, threshold);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
        Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
        for (const Observation& observation : observations) {
            Eigen::Vector2d residual;
            Eigen::Matrix<double,2,3> jacobian;
            if (!Residual(observation, point, &residual, &jacobian)) continue;
            const double weight = std::min(1.0, threshold/std::max(1e-12, residual.norm()));
            hessian += weight*jacobian.transpose()*jacobian;
            gradient += weight*jacobian.transpose()*residual;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(hessian);
        if (spectrum.info() != Eigen::Success ||
            spectrum.eigenvalues().minCoeff() <=
                1e-12*std::max(1.0, spectrum.eigenvalues().maxCoeff())) break;
        const Eigen::Vector3d step = -hessian.ldlt().solve(gradient);
        if (!step.allFinite()) break;
        bool accepted = false;
        double fraction = 1.0;
        for (int trial = 0; trial < 8; ++trial, fraction *= 0.5) {
            const Eigen::Vector3d candidate = point+fraction*step;
            const double candidateCost = Cost(observations, candidate, threshold);
            if (candidate.allFinite() && candidateCost < cost) {
                point = candidate;
                cost = candidateCost;
                accepted = true;
                break;
            }
        }
        if (!accepted || fraction*step.norm() < 1e-7) break;
    }
    return point;
}

bool Triangulate(const ObservationVector& observations, Eigen::Vector3d* point) {
    if (!point || observations.size() < 2) return false;
    Eigen::MatrixXd equations(2*observations.size(),4);
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const Observation& observation = observations[i];
        const Eigen::Matrix<double,3,4> pose =
            observation.camera_from_local.block<3,4>(0,0).cast<double>();
        const double weight = std::sqrt(observation.inverse_sigma2);
        const double x = (observation.pixel.x()-observation.cx)/observation.fx;
        const double y = (observation.pixel.y()-observation.cy)/observation.fy;
        equations.row(2*i) = weight*observation.fx*(pose.row(0)-x*pose.row(2));
        equations.row(2*i+1) = weight*observation.fy*(pose.row(1)-y*pose.row(2));
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(equations,Eigen::ComputeFullV);
    const Eigen::Vector4d homogeneous = svd.matrixV().col(3);
    if (!homogeneous.allFinite() || std::abs(homogeneous.w()) < 1e-10) return false;
    *point = homogeneous.head<3>()/homogeneous.w();
    return point->allFinite();
}

std::set<uint64_t> IndependentKeyframes(const ObservationVector& observations) {
    std::set<uint64_t> ids;
    for (const Observation& observation : observations) ids.insert(observation.keyframe_id);
    return ids;
}

struct Consensus {
    std::size_t rows = 0;
    std::size_t keyframes = 0;
    double truncated_cost = 0.0;
    bool qualified = false;
};

Consensus ScoreConsensus(const ObservationVector& observations,
                         const Eigen::Vector3d& point, double threshold,
                         std::size_t minimumKeyframes, double minimumRatio) {
    Consensus score;
    std::set<uint64_t> keyframes;
    const double maximumCost = threshold*threshold;
    for (const Observation& observation : observations) {
        Eigen::Vector2d residual;
        if (!Residual(observation,point,&residual)) {
            score.truncated_cost += maximumCost;
            continue;
        }
        const double cost = residual.squaredNorm();
        score.truncated_cost += std::min(maximumCost,cost);
        if (cost <= maximumCost) {
            ++score.rows;
            keyframes.insert(observation.keyframe_id);
        }
    }
    score.keyframes = keyframes.size();
    score.qualified = score.keyframes >= minimumKeyframes &&
        static_cast<double>(score.rows)/observations.size() >= minimumRatio;
    return score;
}

bool BetterConsensus(const Consensus& candidate, const Consensus& previous) {
    if (candidate.qualified != previous.qualified) return candidate.qualified;
    if (candidate.keyframes != previous.keyframes)
        return candidate.keyframes > previous.keyframes;
    if (candidate.rows != previous.rows) return candidate.rows > previous.rows;
    return candidate.truncated_cost < previous.truncated_cost;
}

// Uniform indices in the canonical upper triangle avoid an O(n^2) pair
// list. Seeds use actual pixels and distinct KFs; the final audit still uses
// every original row. This bounded fallback does not promise exhaustive
// consensus search when a track contains many observations.
template<typename Consider>
void ConsiderPairSeeds(const ObservationVector& observations, const Consider& consider) {
    constexpr std::size_t maximumTrials = 64;
    const std::size_t count = observations.size();
    const std::size_t pairCount = count*(count-1)/2;
    const std::size_t trials = std::min(maximumTrials,pairCount);
    std::size_t first = 0;
    std::size_t rowStart = 0;
    for (std::size_t trial = 0; trial < trials; ++trial) {
        const std::size_t pairIndex = trials == 1 ? 0 :
            static_cast<std::size_t>((static_cast<long double>(trial)*(pairCount-1))/(trials-1));
        while (pairIndex-rowStart >= count-first-1) {
            rowStart += count-first-1;
            ++first;
        }
        const std::size_t second = first+1+pairIndex-rowStart;
        if (observations[first].keyframe_id == observations[second].keyframe_id) continue;
        Eigen::Vector3d point;
        if (Triangulate({observations[first],observations[second]},&point)) consider(point);
    }
}

bool PointSigma(const ObservationVector& observations,
                const Eigen::Vector3d& point, float* sigma) {
    Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
    double squaredResidual = 0.0;
    for (const Observation& observation : observations) {
        Eigen::Vector2d residual;
        Eigen::Matrix<double,2,3> jacobian;
        if (!Residual(observation,point,&residual,&jacobian)) return false;
        hessian += jacobian.transpose()*jacobian;
        squaredResidual += residual.squaredNorm();
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(hessian);
    if (spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite() ||
        spectrum.eigenvalues().minCoeff() <=
            1e-12*std::max(1.0,spectrum.eigenvalues().maxCoeff())) return false;
    // Largest conditional 1-sigma position axis. Fixed KF poses are an
    // explicit conditioning assumption; this is not full trajectory covariance.
    // Preserve at least the supplied octave noise when residuals happen to vanish.
    const double residualScale = std::max(1.0,squaredResidual/
        std::max(1.0,2.0*observations.size()-3.0));
    const double result = std::sqrt(residualScale/spectrum.eigenvalues().minCoeff());
    if (!std::isfinite(result) || result <= 0.0 ||
        result > std::numeric_limits<float>::max()) return false;
    *sigma = static_cast<float>(result);
    return true;
}

void AddDescriptor(const cv::Mat& descriptor, VisualFeature* feature) {
    if (!DescriptorUsable(descriptor) || feature->descriptors.size() >= 8) return;
    const cv::Mat row = descriptor.reshape(1,1);
    for (const cv::Mat& previous : feature->descriptors)
        if (cv::norm(previous,row,cv::NORM_INF) == 0.0) return;
    feature->descriptors.push_back(row.clone());
}

float Percentile(std::vector<float> values, double quantile) {
    if (values.empty()) return -1.0f;
    std::sort(values.begin(),values.end());
    const double index = quantile*(values.size()-1);
    const std::size_t lower = static_cast<std::size_t>(index);
    const std::size_t upper = std::min(lower+1,values.size()-1);
    return values[lower]+static_cast<float>(index-lower)*(values[upper]-values[lower]);
}

struct Candidate {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    VisualFeature feature;
    uint64_t id;
    VisualLandmarkGeometrySample geometry;
    std::vector<float> residuals;
};
using CandidateVector = std::vector<Candidate,Eigen::aligned_allocator<Candidate>>;

bool RefinementConfigUsable(const PostScanLocalMapSnapshot::Config& config) {
    return std::isfinite(config.maximum_normalized_reprojection_error) &&
        config.maximum_normalized_reprojection_error > 0.0f &&
        std::isfinite(config.minimum_inlier_ratio) &&
        config.minimum_inlier_ratio > 0.0f && config.minimum_inlier_ratio <= 1.0f &&
        config.refinement_iterations >= 0 && config.refinement_iterations <= 100;
}

bool SolveLandmark(const Landmark& landmark, const ObservationVector& observations,
                   const PostScanLocalMapSnapshot::Config& config,
                   Candidate* candidate, PostScanLocalMapSnapshot::Report* audit,
                   std::vector<float>* inputResiduals) {
    const std::size_t minimumKeyframes = std::max<std::size_t>(
        2,config.geometry.minimum_keyframe_observations);
    const double threshold = config.maximum_normalized_reprojection_error;
    if (IndependentKeyframes(observations).size() < minimumKeyframes) {
        ++audit->rejected_insufficient_observations;
        return false;
    }
    const Eigen::Vector3d original = landmark.position.cast<double>();
    std::size_t originalInliers = 0;
    for (const Observation& observation : observations) {
        Eigen::Vector2d residual;
        if (!Residual(observation,original,&residual)) continue;
        if (inputResiduals) inputResiduals->push_back(residual.norm());
        if (residual.norm() <= threshold) ++originalInliers;
    }
    if (static_cast<double>(originalInliers)/observations.size() < config.minimum_inlier_ratio)
        ++audit->initially_inconsistent_landmarks;
    Eigen::Vector3d best = original;
    Consensus bestConsensus = ScoreConsensus(observations,best,threshold,
        minimumKeyframes,config.minimum_inlier_ratio);
    const auto consider = [&](const Eigen::Vector3d& point) {
        if (!point.allFinite()) return;
        const Consensus score = ScoreConsensus(observations,point,threshold,
            minimumKeyframes,config.minimum_inlier_ratio);
        if (BetterConsensus(score,bestConsensus)) { best = point; bestConsensus = score; }
    };
    const bool refine = config.refine_points &&
        (!config.refine_only_inconsistent_points || originalInliers != observations.size());
    if (refine) {
        consider(Refine(observations,original,threshold,config.refinement_iterations));
        Eigen::Vector3d triangulated;
        if (Triangulate(observations,&triangulated)) {
            consider(triangulated);
            consider(Refine(observations,triangulated,threshold,config.refinement_iterations));
        }
        // The bounded pair fallback is needed only when current/all-view
        // starts cannot establish an independently supported consensus.
        if (!bestConsensus.qualified) ConsiderPairSeeds(observations,consider);
    }
    ObservationVector supported;
    std::vector<float> residuals;
    for (const Observation& observation : observations) {
        Eigen::Vector2d residual;
        if (!Residual(observation,best,&residual) || residual.norm() > threshold) continue;
        supported.push_back(observation);
        residuals.push_back(residual.norm());
    }
    // Refit a fixed consensus without granting rejected rows extra support.
    if (refine && IndependentKeyframes(supported).size() >= minimumKeyframes &&
        static_cast<double>(supported.size())/observations.size() >= config.minimum_inlier_ratio) {
        const Eigen::Vector3d refined = Refine(supported,best,threshold,config.refinement_iterations);
        const Consensus refinedConsensus = ScoreConsensus(observations,refined,threshold,
            minimumKeyframes,config.minimum_inlier_ratio);
        if (!BetterConsensus(bestConsensus,refinedConsensus)) {
            best = refined;
            bestConsensus = refinedConsensus;
            supported.clear();
            residuals.clear();
            for (const Observation& observation : observations) {
                Eigen::Vector2d residual;
                if (!Residual(observation,best,&residual) || residual.norm() > threshold) continue;
                supported.push_back(observation);
                residuals.push_back(residual.norm());
            }
        }
    }
    if (IndependentKeyframes(supported).size() < minimumKeyframes ||
        static_cast<double>(supported.size())/observations.size() < config.minimum_inlier_ratio) {
        ++audit->rejected_reprojection;
        return false;
    }
    candidate->id = landmark.id;
    candidate->feature.position = best.cast<float>();
    candidate->feature.observations = static_cast<uint32_t>(IndependentKeyframes(supported).size());
    if (!PointSigma(supported,best,&candidate->feature.triangulation_position_sigma_m)) {
        ++audit->rejected_unobservable_depth;
        return false;
    }
    AddDescriptor(landmark.descriptor,&candidate->feature);
    for (const Observation& observation : supported) {
        AddDescriptor(observation.descriptor,&candidate->feature);
        candidate->geometry.camera_centers.push_back(CameraCenter(observation));
        candidate->geometry.camera_group_ids.push_back(observation.keyframe_id);
    }
    if (!candidate->feature.descriptors.empty())
        candidate->feature.descriptor = candidate->feature.descriptors.front().clone();
    candidate->geometry.position = candidate->feature.position;
    candidate->residuals = std::move(residuals);
    if ((best-original).norm() > 1e-6*std::max(1.0,original.norm())) ++audit->refined_landmarks;
    return true;
}
} // namespace

bool PostScanLocalMapSnapshot::Capture(Map* map, LandmarkVector* landmarks,
                                      std::string* error) {
    if (!map || map->IsBad() || !landmarks) return Fail(error,"invalid local map snapshot input");
    LandmarkVector captured;
    for (MapPoint* point : map->GetAllMapPoints()) {
        if (!point || point->isBad() || point->GetMap() != map) continue;
        Landmark landmark;
        if (!CaptureLandmark(point,&landmark,true,error)) return false;
        captured.push_back(std::move(landmark));
    }
    std::sort(captured.begin(),captured.end(),
        [](const Landmark& a,const Landmark& b){return a.id < b.id;});
    *landmarks = std::move(captured);
    if (error) error->clear();
    return true;
}

bool PostScanLocalMapSnapshot::CaptureLandmark(MapPoint* point, Landmark* landmark,
                                              bool includeDescriptors,
                                              std::string* error) {
    Map* map = point ? point->GetMap() : nullptr;
    if (!landmark || !point || point->isBad() || !map || map->IsBad())
        return Fail(error,"invalid local landmark capture input");
    Landmark captured;
    captured.id = point->mnId;
    captured.position = point->GetWorldPos();
    if (includeDescriptors) captured.descriptor = point->GetDescriptor().clone();
    for (const auto& entry : point->GetObservations()) {
        KeyFrame* keyframe = entry.first;
        if (!keyframe || keyframe->isBad() || keyframe->GetMap() != map) continue;
        const int indices[] = {std::get<0>(entry.second),std::get<1>(entry.second)};
        for (int side = 0; side < 2; ++side) {
            const int index = indices[side];
            if (index < 0 || (includeDescriptors && index >= keyframe->mDescriptors.rows)) continue;
            GeometricCamera* camera = side == 0 ? keyframe->mpCamera : keyframe->mpCamera2;
            if (!camera || camera->GetType() != GeometricCamera::CAM_PINHOLE || camera->size() < 4) continue;
            const int keyIndex = side == 0 ? index : index-keyframe->NLeft;
            const auto& keys = side == 0 ? keyframe->mvKeysUn : keyframe->mvKeysRight;
            if (keyIndex < 0 || static_cast<std::size_t>(keyIndex) >= keys.size()) continue;
            const cv::KeyPoint& key = keys[keyIndex];
            if (key.octave < 0 || static_cast<std::size_t>(key.octave) >= keyframe->mvInvLevelSigma2.size()) continue;
            Observation observation;
            observation.keyframe_id = keyframe->mnId;
            observation.frame_id = keyframe->mnFrameId;
            observation.timestamp = keyframe->mTimeStamp;
            observation.feature_index = index;
            observation.camera_side = side;
            observation.camera_from_local = side == 0 ? keyframe->GetPose().matrix() : keyframe->GetRightPose().matrix();
            observation.pixel = Eigen::Vector2f(key.pt.x,key.pt.y);
            observation.fx = camera->getParameter(0);
            observation.fy = camera->getParameter(1);
            observation.cx = camera->getParameter(2);
            observation.cy = camera->getParameter(3);
            observation.inverse_sigma2 = keyframe->mvInvLevelSigma2[key.octave];
            if (includeDescriptors) observation.descriptor = keyframe->mDescriptors.row(index).clone();
            captured.observations.push_back(std::move(observation));
        }
    }
    std::sort(captured.observations.begin(),captured.observations.end(),
        [](const Observation& a,const Observation& b){return a.keyframe_id < b.keyframe_id;});
    *landmark = std::move(captured);
    if (error) error->clear();
    return true;
}

bool PostScanLocalMapSnapshot::RefineLandmark(const Landmark& landmark,
                                             const Config& config,
                                             Eigen::Vector3f* position,
                                             std::string* error) {
    if (!position || !landmark.position.allFinite() || !RefinementConfigUsable(config))
        return Fail(error,"invalid local landmark refinement input");
    ObservationVector observations;
    for (const Observation& observation : landmark.observations)
        if (ObservationUsable(observation,false)) observations.push_back(observation);
    Candidate candidate;
    Report audit;
    if (!SolveLandmark(landmark,observations,config,&candidate,&audit,nullptr))
        return Fail(error,"local landmark has insufficient multiview pixel or depth support");
    std::vector<VisualLandmarkGeometryDecision> decisions;
    if (!VisualFeatureMap::EvaluateLandmarkGeometry({candidate.geometry},config.geometry,
                                                    &decisions,nullptr,error)) return false;
    if (!decisions.front().accepted)
        return Fail(error,"local landmark has insufficient multiview geometry");
    *position = candidate.feature.position;
    if (error) error->clear();
    return true;
}

bool PostScanLocalMapSnapshot::SaveMeasurementsAtomic(
    const LandmarkVector& landmarks, const std::string& path, std::string* error) {
    if (path.empty()) return Fail(error,"local KF measurement path is empty");
    static std::atomic<unsigned long long> serial{0};
    const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const std::string temporary = path+".tmp."+std::to_string(now)+"."+
        std::to_string(++serial);
    std::ofstream stream(temporary,std::ios::out | std::ios::trunc);
    const auto abort = [&](const std::string& message) {
        stream.close();
        std::remove(temporary.c_str());
        return Fail(error,message);
    };
    if (!stream.is_open()) return abort("cannot open local KF measurement output: "+path);
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    stream << "landmark_id,original_x,original_y,original_z,primary_descriptor_hex,has_observation,"
              "keyframe_id,frame_id,timestamp,feature_index,camera_side,pixel_x,pixel_y,"
              "fx,fy,cx,cy,inverse_sigma2,observation_descriptor_hex";
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            stream << ",camera_from_local_" << row << column;
    stream << '\n';
    for (const Landmark& landmark : landmarks) {
        std::string primaryDescriptor;
        if (!DescriptorHex(landmark.descriptor,&primaryDescriptor))
            return abort("cannot encode raw landmark ORB descriptor");
        const auto prefix = [&]() {
            stream << landmark.id << ',' << landmark.position.x() << ','
                   << landmark.position.y() << ',' << landmark.position.z() << ','
                   << primaryDescriptor;
        };
        if (landmark.observations.empty()) {
            prefix();
            stream << ",0";
            for (int column = 6; column < 35; ++column) stream << ',';
            stream << '\n';
        }
        for (const Observation& observation : landmark.observations) {
            std::string descriptor;
            if (!DescriptorHex(observation.descriptor,&descriptor))
                return abort("cannot encode raw KF observation ORB descriptor");
            prefix();
            stream << ",1," << observation.keyframe_id << ',' << observation.frame_id << ','
                   << observation.timestamp << ',' << observation.feature_index << ','
                   << observation.camera_side << ',' << observation.pixel.x() << ','
                   << observation.pixel.y() << ',' << observation.fx << ',' << observation.fy << ','
                   << observation.cx << ',' << observation.cy << ',' << observation.inverse_sigma2 << ','
                   << descriptor;
            for (int row = 0; row < 4; ++row)
                for (int column = 0; column < 4; ++column)
                    stream << ',' << observation.camera_from_local(row,column);
            stream << '\n';
        }
        if (!stream.good()) return abort("failed while writing raw local KF measurements");
    }
    stream.flush();
    if (!stream.good()) return abort("failed while flushing raw local KF measurements");
    stream.close();
    if (!stream.good()) return abort("failed while closing raw local KF measurements");
    if (std::rename(temporary.c_str(),path.c_str()) != 0)
        return abort("cannot atomically commit local KF measurements: "+path);
    if (error) error->clear();
    return true;
}

bool PostScanLocalMapSnapshot::Build(Map* map, const Config& config,
                                    VisualFeatureMap* output, Report* report,
                                    std::string* error) {
    LandmarkVector landmarks;
    if (!Capture(map,&landmarks,error)) return false;
    return Build(landmarks,config,output,report,error);
}

bool PostScanLocalMapSnapshot::Build(const LandmarkVector& landmarks,
                                    const Config& config, VisualFeatureMap* output,
                                    Report* report, std::string* error) {
    if (!output || config.maximum_features == 0 || !RefinementConfigUsable(config))
        return Fail(error,"invalid local map snapshot configuration");
    Report audit;
    audit.input_landmarks = landmarks.size();
    std::set<uint64_t> seenIds;
    std::vector<float> inputResiduals;
    CandidateVector candidates;
    for (const Landmark& landmark : landmarks) {
        if (landmark.id == kInvalidVisualTrackId || !landmark.position.allFinite() ||
            !DescriptorUsable(landmark.descriptor) || !seenIds.insert(landmark.id).second) {
            ++audit.invalid_landmarks;
            continue;
        }
        ObservationVector observations;
        for (const Observation& observation : landmark.observations) {
            if (!ObservationUsable(observation)) { ++audit.invalid_observations; continue; }
            observations.push_back(observation);
        }
        audit.usable_keyframe_observations += observations.size();
        Candidate candidate;
        if (!SolveLandmark(landmark,observations,config,&candidate,&audit,&inputResiduals)) continue;
        candidates.push_back(std::move(candidate));
    }
    VisualLandmarkGeometrySampleVector samples;
    for (const Candidate& candidate : candidates) samples.push_back(candidate.geometry);
    std::vector<VisualLandmarkGeometryDecision> decisions;
    if (!VisualFeatureMap::EvaluateLandmarkGeometry(samples,config.geometry,&decisions,&audit.geometry,error)) return false;
    CandidateVector qualified;
    for (std::size_t index = 0; index < candidates.size(); ++index)
        if (decisions[index].accepted) qualified.push_back(std::move(candidates[index]));
    audit.geometry_accepted_landmarks = qualified.size();
    std::sort(qualified.begin(),qualified.end(),[](const Candidate& a,const Candidate& b) {
        if (a.feature.observations != b.feature.observations) return a.feature.observations > b.feature.observations;
        return a.id < b.id;
    });
    VisualFeatureVector features;
    std::vector<uint64_t> ids;
    std::vector<float> outputResiduals;
    std::vector<float> outputSigmas;
    for (const Candidate& candidate : qualified) {
        if (features.size() >= config.maximum_features) break;
        features.push_back(candidate.feature);
        ids.push_back(candidate.id);
        outputResiduals.insert(outputResiduals.end(),candidate.residuals.begin(),candidate.residuals.end());
        outputSigmas.push_back(candidate.feature.triangulation_position_sigma_m);
    }
    audit.output_landmarks = features.size();
    audit.dropped_for_budget = qualified.size()-features.size();
    audit.input_normalized_reprojection_p50 = Percentile(inputResiduals,0.5);
    audit.input_normalized_reprojection_p95 = Percentile(inputResiduals,0.95);
    audit.output_normalized_reprojection_p50 = Percentile(outputResiduals,0.5);
    audit.output_normalized_reprojection_p95 = Percentile(outputResiduals,0.95);
    audit.output_position_sigma_p50_m = Percentile(outputSigmas,0.5);
    audit.output_position_sigma_p95_m = Percentile(outputSigmas,0.95);
    if (report) *report = audit;
    if (features.empty()) return Fail(error,"no locally consistent landmarks in final map snapshot");
    VisualFeatureMap snapshot;
    if (!snapshot.SetFeatures(std::move(features),std::move(ids),error)) return false;
    *output = std::move(snapshot);
    if (error) error->clear();
    return true;
}

} // namespace ORB_SLAM3
