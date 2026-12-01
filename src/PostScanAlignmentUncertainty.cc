#include "PostScanAlignmentUncertainty.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace ORB_SLAM3 {
namespace {
Eigen::Matrix3d Skew(const Eigen::Vector3d& vector) {
    Eigen::Matrix3d result;
    result << 0,-vector.z(),vector.y(), vector.z(),0,-vector.x(),
        -vector.y(),vector.x(),0;
    return result;
}

bool Fail(PostScanAlignmentUncertainty::Result* result, std::string* error,
          const std::string& message) {
    if (result) *result = PostScanAlignmentUncertainty::Result();
    if (error) *error = message;
    return false;
}

double Sigma(const VisualFeature& feature, double fallback, std::size_t* missing) {
    const double sigma = feature.triangulation_position_sigma_m;
    if (std::isfinite(sigma) && sigma >= 0) return sigma;
    ++*missing;
    return fallback;
}

struct Pair {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d mapped_source;
    Eigen::Vector3d target;
    double measurement_variance;
};
using PairVector = std::vector<Pair,Eigen::aligned_allocator<Pair>>;
} // namespace

double PostScanAlignmentUncertainty::Result::PositionSigma(
    const Eigen::Vector3d& mappedPosition) const {
    if (!valid || !mappedPosition.allFinite() || !map_centroid.allFinite() ||
        !covariance.allFinite()) return std::numeric_limits<double>::infinity();
    Eigen::Matrix<double,3,6> jacobian;
    jacobian.block<3,3>(0,0) = Eigen::Matrix3d::Identity();
    jacobian.block<3,3>(0,3) = -Skew(mappedPosition-map_centroid);
    const Eigen::Matrix3d positionCovariance = jacobian*covariance*jacobian.transpose();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(
        0.5*(positionCovariance+positionCovariance.transpose()));
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite() ||
        eigen.eigenvalues().minCoeff() < -1e-10 ||
        eigen.eigenvalues().maxCoeff() < 0) return std::numeric_limits<double>::infinity();
    return std::sqrt(eigen.eigenvalues().maxCoeff());
}

bool PostScanAlignmentUncertainty::Estimate(
    const VisualFeatureMap& source, const VisualFeatureMap& prior,
    const std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence>& correspondences,
    const std::vector<uint64_t>& verifiedIds,
    const Eigen::Matrix4f& mapFromLocal, Result* result, std::string* error) {
    if (!result) return Fail(nullptr,error,"null scan-end alignment uncertainty output");
    *result = Result();
    if (!mapFromLocal.allFinite()) return Fail(result,error,"non-finite scan-end alignment transform");
    const Eigen::Matrix3d linear = mapFromLocal.block<3,3>(0,0).cast<double>();
    const double determinant = linear.determinant();
    if (!std::isfinite(determinant) || determinant <= 0)
        return Fail(result,error,"alignment uncertainty requires a proper Sim3 transform");
    const double scale = std::cbrt(determinant);
    const Eigen::Matrix3d rotation = linear/scale;
    if ((rotation.transpose()*rotation-Eigen::Matrix3d::Identity()).norm() > 1e-3 ||
        (mapFromLocal.row(3)-Eigen::RowVector4f(0,0,0,1)).norm() > 1e-4f)
        return Fail(result,error,"alignment uncertainty transform is not rigid/similarity");
    const auto& sourceIds = source.TransientMapPointIds();
    if (sourceIds.size() != source.Size())
        return Fail(result,error,"alignment uncertainty source identities are missing");
    std::unordered_map<uint64_t,std::size_t> sourceIndices;
    for (std::size_t index = 0; index < sourceIds.size(); ++index) {
        const uint64_t id = sourceIds[index];
        if (id == kInvalidVisualTrackId || !sourceIndices.emplace(id,index).second)
            return Fail(result,error,"alignment uncertainty source identity is invalid or duplicated");
    }
    std::set<uint64_t> verified;
    for (const uint64_t id : verifiedIds) {
        if (id == kInvalidVisualTrackId || !sourceIndices.count(id) ||
            !verified.insert(id).second)
            return Fail(result,error,"alignment uncertainty verified identity is missing, invalid or duplicated");
    }
    // The caller supplies the final selected edges, never the proposal graph.
    // Repeated support frames are allowed, but every identity and provenance
    // value must agree; silently dropping ambiguous rows would change support.
    std::map<uint64_t,std::size_t> targetsBySource;
    std::map<std::size_t,uint64_t> sourcesByTarget;
    using Provenance = std::pair<uint64_t,uint64_t>;
    std::set<Provenance> provenance;
    for (const auto& correspondence : correspondences) {
        if (verified.count(correspondence.local_track_id) == 0 ||
            correspondence.prior_feature_index >= prior.Size() ||
            correspondence.frame_index < 0)
            return Fail(result,error,"alignment uncertainty requires complete selected identity edges");
        const auto target = targetsBySource.emplace(
            correspondence.local_track_id,correspondence.prior_feature_index);
        const auto source = sourcesByTarget.emplace(
            correspondence.prior_feature_index,correspondence.local_track_id);
        if ((!target.second && target.first->second != correspondence.prior_feature_index) ||
            (!source.second && source.first->second != correspondence.local_track_id))
            return Fail(result,error,"alignment uncertainty selected identities are not one-to-one");
        provenance.emplace(correspondence.map_id,correspondence.coordinate_revision);
    }
    if (provenance.size() > 1)
        return Fail(result,error,"alignment uncertainty selected edges mix map or coordinate revision");
    if (targetsBySource.size() != verified.size())
        return Fail(result,error,"alignment uncertainty selected edges do not cover every verified identity");
    PairVector pairs;
    Result estimate;
    for (const auto& targetEntry : targetsBySource) {
        const auto sourceIndex = sourceIndices.find(targetEntry.first);
        const std::size_t targetIndex = targetEntry.second;
        const VisualFeature& localFeature = source.Features()[sourceIndex->second];
        const VisualFeature& priorFeature = prior.Features()[targetIndex];
        Pair pair;
        pair.mapped_source = linear*localFeature.position.cast<double>()+
            mapFromLocal.block<3,1>(0,3).cast<double>();
        pair.target = priorFeature.position.cast<double>();
        if (!pair.mapped_source.allFinite() || !pair.target.allFinite())
            return Fail(result,error,"non-finite verified point in uncertainty estimate");
        // Unknown-error fallback is a 5-cm map-frame noise assumption, so an
        // arbitrary source gauge change must not change that fallback.
        const double sourceSigma = scale*Sigma(localFeature,estimate.unknown_point_sigma_m/scale,
                                               &estimate.unknown_source_sigmas);
        const double targetSigma = Sigma(priorFeature,estimate.unknown_point_sigma_m,
                                         &estimate.unknown_target_sigmas);
        pair.measurement_variance = sourceSigma*sourceSigma+targetSigma*targetSigma;
        if (!std::isfinite(pair.measurement_variance))
            return Fail(result,error,"non-finite point measurement uncertainty");
        estimate.map_centroid += pair.mapped_source;
        pairs.push_back(std::move(pair));
    }
    estimate.paired_landmarks = pairs.size();
    if (pairs.size() < 3) return Fail(result,error,"insufficient unique verified 3-D identities for uncertainty");
    estimate.map_centroid /= static_cast<double>(pairs.size());
    for (const Pair& pair : pairs) {
        const Eigen::Vector3d residual = pair.mapped_source-pair.target;
        estimate.residual_scatter_m2.noalias() += residual*residual.transpose();
    }
    // Six fitted rigid parameters remove two effective 3-D observations.
    // Add the observed residual scatter conservatively to measurement noise;
    // it captures residual map deformation, not only numerical fitting error.
    estimate.residual_scatter_m2 /= std::max(1.0,static_cast<double>(pairs.size())-2.0);
    Eigen::Matrix<double,6,6> information = Eigen::Matrix<double,6,6>::Zero();
    for (const Pair& pair : pairs) {
        const Eigen::Matrix3d noise = pair.measurement_variance*Eigen::Matrix3d::Identity()+
            estimate.residual_scatter_m2;
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> noiseEigen(noise);
        if (noiseEigen.info() != Eigen::Success ||
            !noiseEigen.eigenvalues().allFinite() || noiseEigen.eigenvalues().minCoeff() <= 0)
            return Fail(result,error,"verified point noise is singular or non-finite");
        Eigen::Matrix<double,3,6> jacobian;
        jacobian.block<3,3>(0,0) = Eigen::Matrix3d::Identity();
        jacobian.block<3,3>(0,3) = -Skew(pair.mapped_source-estimate.map_centroid);
        information.noalias() += jacobian.transpose()*noise.ldlt().solve(jacobian);
    }
    if (!information.allFinite() || information.diagonal().minCoeff() <= 0)
        return Fail(result,error,"scan-end transform uncertainty has an unobservable axis");
    const Eigen::Matrix<double,6,1> inverseUnits = information.diagonal().array().sqrt().inverse();
    const Eigen::Matrix<double,6,6> units = inverseUnits.asDiagonal();
    const Eigen::Matrix<double,6,6> normalized = units*information*units;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> eigen(
        0.5*(normalized+normalized.transpose()));
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite() ||
        eigen.eigenvalues().minCoeff() <= 1e-10*eigen.eigenvalues().maxCoeff())
        return Fail(result,error,"scan-end rigid alignment is rank deficient");
    estimate.covariance = units*eigen.eigenvectors()*
        eigen.eigenvalues().cwiseInverse().asDiagonal()*eigen.eigenvectors().transpose()*units;
    estimate.covariance = 0.5*(estimate.covariance+estimate.covariance.transpose()).eval();
    if (!estimate.covariance.allFinite()) return Fail(result,error,"non-finite scan-end transform covariance");
    estimate.valid = true;
    *result = std::move(estimate);
    if (error) error->clear();
    return true;
}

} // namespace ORB_SLAM3
