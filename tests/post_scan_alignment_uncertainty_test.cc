#include "PostScanAlignmentUncertainty.h"

#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

using namespace ORB_SLAM3;

namespace {
bool Check(bool condition,const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

struct Fixture {
    VisualFeatureMap source,prior;
    std::vector<PostScanMapAlignmentAdapter::LandmarkCorrespondence> pairs;
    std::vector<uint64_t> ids;
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
};

Fixture MakeFixture(float sourceSigma=0.02f,float targetSigma=0.03f,
                    float scale=1,bool collinear=false,bool scatter=false) {
    Fixture fixture;
    fixture.transform.block<3,3>(0,0) *= scale;
    VisualFeatureVector source,prior;
    for (int index = 0; index < 32; ++index) {
        Eigen::Vector3f point(-0.9f+0.6f*(index%4),-0.7f+0.45f*((index/4)%4),
                              3.0f+0.4f*(index/16));
        if (collinear) point = Eigen::Vector3f(0.1f*index,0,0);
        VisualFeature a,b;
        a.position = point;
        a.descriptor = cv::Mat(1,32,CV_8U,cv::Scalar(index)).clone();
        a.triangulation_position_sigma_m = sourceSigma;
        b = a;
        b.position *= scale;
        b.triangulation_position_sigma_m = targetSigma;
        if (scatter) b.position += Eigen::Vector3f(
            0.04f*(index%3-1),0.05f*(index%5-2),0.03f*(index%7-3));
        source.push_back(a);
        prior.push_back(b);
        fixture.ids.push_back(index+100);
        for (int repeat = 0; repeat < 3; ++repeat)
            fixture.pairs.push_back({static_cast<uint64_t>(index+100),
                                      static_cast<std::size_t>(index),10+repeat*10});
    }
    std::string error;
    fixture.source.SetFeatures(std::move(source),fixture.ids,&error);
    fixture.prior.SetFeatures(std::move(prior),&error);
    return fixture;
}

bool Estimate(const Fixture& fixture,PostScanAlignmentUncertainty::Result* result) {
    std::string error;
    const bool ok = PostScanAlignmentUncertainty::Estimate(
        fixture.source,fixture.prior,fixture.pairs,fixture.ids,fixture.transform,result,&error);
    if (!ok) std::cerr << "estimate diagnostic: " << error << '\n';
    return ok;
}

bool TestMeasurementFloorAndFarPoints() {
    const Fixture fixture = MakeFixture();
    PostScanAlignmentUncertainty::Result result;
    if (!Check(Estimate(fixture,&result),"full-rank exact correspondences estimate uncertainty")) return false;
    const double centerSigma = result.PositionSigma(result.map_centroid);
    const double farSigma = result.PositionSigma(result.map_centroid+Eigen::Vector3d(10,0,0));
    const double expected = std::sqrt((0.02*0.02+0.03*0.03)/32);
    return Check(result.valid && result.paired_landmarks == 32 &&
                     result.residual_scatter_m2.norm() < 1e-12 &&
                     std::abs(centerSigma-expected) < 1e-7,
                 "zero fitting residual retains measurement uncertainty and counts each pair once") &&
        Check(farSigma > 5*centerSigma,
              "rotation uncertainty increases the uncertainty of far new points");
}

bool TestUnknownAndMeasuredScatter() {
    const Fixture unknown = MakeFixture(-1,-1);
    const Fixture clean = MakeFixture();
    const Fixture noisy = MakeFixture(0.02f,0.03f,1,false,true);
    PostScanAlignmentUncertainty::Result ru,rc,rn;
    if (!Check(Estimate(unknown,&ru) && Estimate(clean,&rc) && Estimate(noisy,&rn),
               "unknown sigma fallback and residual scatter estimate")) return false;
    return Check(ru.unknown_source_sigmas == 32 && ru.unknown_target_sigmas == 32 &&
                     std::abs(ru.PositionSigma(ru.map_centroid)-std::sqrt(0.005/32)) < 1e-7,
                 "legacy points use an explicit 5-cm uncertainty assumption") &&
        Check(rn.residual_scatter_m2.norm() > 0.001 &&
                  rn.PositionSigma(rn.map_centroid) > rc.PositionSigma(rc.map_centroid),
              "observed map residual scatter raises covariance beyond measurement noise");
}

bool TestRigidWorldGaugeInvariance() {
    Fixture base = MakeFixture(0.02f,0.03f,1,false,true);
    Fixture changed = base;
    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(
        0.45f,Eigen::Vector3f(1,2,-1).normalized()).toRotationMatrix();
    const Eigen::Vector3f translation(2,-1,0.4f);
    std::string error;
    changed.prior.TransformPositions(1,rotation,translation,&error);
    changed.transform.block<3,3>(0,0) = rotation;
    changed.transform.block<3,1>(0,3) = translation;
    PostScanAlignmentUncertainty::Result a,b;
    if (!Check(Estimate(base,&a) && Estimate(changed,&b),"world gauge transformed estimates succeed")) return false;
    const Eigen::Vector3d p = a.map_centroid+Eigen::Vector3d(3,-2,1);
    const Eigen::Vector3d q = rotation.cast<double>()*p+translation.cast<double>();
    return Check(std::abs(a.PositionSigma(p)-b.PositionSigma(q)) < 2e-7,
                 "position uncertainty is invariant to arbitrary rigid map coordinates") &&
        Check((b.map_centroid-(rotation.cast<double>()*a.map_centroid+
                               translation.cast<double>())).norm() < 1e-6,
              "covariance rotation lever arm follows the map-frame centroid");
}

bool TestScaleAndSourceGauge() {
    Fixture base = MakeFixture(0.02f,0.0f);
    Fixture scaled = MakeFixture(0.02f,0.0f,2.5f);
    PostScanAlignmentUncertainty::Result a,b;
    if (!Check(Estimate(base,&a) && Estimate(scaled,&b),"source Sim3 noise estimates succeed")) return false;
    if (!Check(std::abs(b.PositionSigma(b.map_centroid)/
                       a.PositionSigma(a.map_centroid)-2.5) < 1e-6,
               "source point sigma is multiplied by the source-to-map scale")) return false;
    Fixture regauged = MakeFixture(-1,-1);
    Fixture original = regauged;
    std::string error;
    regauged.source.TransformPositions(0.4f,Eigen::Matrix3f::Identity(),Eigen::Vector3f::Zero(),&error);
    regauged.transform.block<3,3>(0,0) *= 2.5f;
    PostScanAlignmentUncertainty::Result c,d;
    return Check(Estimate(original,&c) && Estimate(regauged,&d) &&
                     std::abs(c.PositionSigma(c.map_centroid)-d.PositionSigma(d.map_centroid)) < 1e-7,
                 "unknown-source fallback is in map metres and invariant to a local gauge rescaling");
}

bool TestDegenerateAndInvalidFailClosed() {
    const Fixture line = MakeFixture(0.02f,0.03f,1,true);
    PostScanAlignmentUncertainty::Result result;
    std::string error;
    const bool lineAccepted = PostScanAlignmentUncertainty::Estimate(
        line.source,line.prior,line.pairs,line.ids,line.transform,&result,&error);
    if (!Check(!lineAccepted && !result.valid &&
                   !std::isfinite(result.PositionSigma(Eigen::Vector3d::Zero())),
               "collinear point support cannot promise finite transform covariance")) return false;
    Fixture invalid = MakeFixture();
    invalid.transform(0,0) = std::numeric_limits<float>::quiet_NaN();
    return Check(!PostScanAlignmentUncertainty::Estimate(
                     invalid.source,invalid.prior,invalid.pairs,invalid.ids,
                     invalid.transform,&result,&error) && !result.valid,
                 "non-finite transforms clear a previously valid uncertainty result");
}

bool TestSelectedIdentityEdgesFailClosed() {
    const Fixture clean = MakeFixture();
    PostScanAlignmentUncertainty::Result result;
    std::string error;
    const auto reject = [&](const Fixture& fixture,const char* message) {
        result.valid = true;
        return Check(!PostScanAlignmentUncertainty::Estimate(
            fixture.source,fixture.prior,fixture.pairs,fixture.ids,
            fixture.transform,&result,&error) && !result.valid && !error.empty(),message);
    };
    Fixture ambiguous = clean;
    ambiguous.pairs.front().prior_feature_index = 1;
    if (!reject(ambiguous,"raw one-to-many proposals cannot substitute for selected edges")) return false;
    Fixture reusedTarget = clean;
    for (auto& pair : reusedTarget.pairs)
        if (pair.local_track_id == 101) pair.prior_feature_index = 0;
    if (!reject(reusedTarget,"two selected tracks cannot share one target identity")) return false;
    Fixture missing = clean;
    missing.pairs.erase(missing.pairs.begin(),missing.pairs.begin()+3);
    if (!reject(missing,"all verified track identities require an exact selected edge")) return false;
    Fixture unexpected = clean;
    unexpected.ids.pop_back();
    if (!reject(unexpected,"unverified selected edge is rejected instead of skipped")) return false;
    Fixture duplicate = clean;
    duplicate.ids.push_back(duplicate.ids.front());
    if (!reject(duplicate,"duplicated verified identity cannot increase evidence")) return false;
    Fixture invalid = clean;
    invalid.pairs.front().frame_index = -1;
    if (!reject(invalid,"malformed selected support rows fail closed")) return false;
    for (const int dimension : {0,1}) {
        Fixture mixed = clean;
        for (auto& pair : mixed.pairs) {
            pair.map_id = 2;
            pair.coordinate_revision = 7;
            pair.segment_id = 3;
            pair.recovery_epoch = 1;
        }
        auto& changed = mixed.pairs.front();
        if (dimension == 0) changed.map_id = 4;
        if (dimension == 1) changed.coordinate_revision = 8;
        if (!reject(mixed,"selected edges must share map and coordinate revision")) return false;
    }
    Fixture wholeMap = clean;
    for (auto& pair : wholeMap.pairs) {
        pair.map_id = 2;
        pair.coordinate_revision = 7;
        pair.segment_id = pair.frame_index == 10 ? 3 : 5;
        pair.recovery_epoch = pair.frame_index == 20 ? 1 : 6;
    }
    if (!Check(Estimate(wholeMap,&result) && result.paired_landmarks == 32,
               "one global transform uncertainty accepts support from multiple track segments and recovery epochs")) return false;
    Fixture versioned = clean;
    for (auto& pair : versioned.pairs) {
        pair.map_id = 2;
        pair.coordinate_revision = 7;
        pair.segment_id = 3;
        pair.recovery_epoch = 1;
    }
    return Check(Estimate(versioned,&result) && result.paired_landmarks == 32,
                 "one-to-one selected edges with consistent provenance retain duplicate-frame invariance");
}
} // namespace

int main() {
    bool ok = true;
    ok &= TestMeasurementFloorAndFarPoints();
    ok &= TestUnknownAndMeasuredScatter();
    ok &= TestRigidWorldGaugeInvariance();
    ok &= TestScaleAndSourceGauge();
    ok &= TestDegenerateAndInvalidFailClosed();
    ok &= TestSelectedIdentityEdgesFailClosed();
    if (ok) std::cout << "post-scan alignment uncertainty tests passed\n";
    return ok ? 0 : 1;
}
