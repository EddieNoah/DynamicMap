#include "PostScanLocalMapSnapshot.h"
#include "CameraModels/Pinhole.h"
#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"

#include <Eigen/Geometry>
#include <boost/filesystem.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <string>

using namespace ORB_SLAM3;

namespace {
bool Check(bool condition,const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

cv::Mat Descriptor(unsigned char value) {
    cv::Mat descriptor(1,32,CV_8U,cv::Scalar(value));
    return descriptor.clone();
}

PostScanLocalMapSnapshot::Landmark MakeTrack(uint64_t id,
    const Eigen::Vector3f& truePoint,int views=6,bool rotationOnly=false) {
    PostScanLocalMapSnapshot::Landmark track;
    track.id = id;
    track.position = truePoint;
    track.descriptor = Descriptor(19);
    for (int index = 0; index < views; ++index) {
        PostScanLocalMapSnapshot::Observation observation;
        observation.keyframe_id = index+1;
        observation.fx = 500;
        observation.fy = 510;
        observation.cx = 320;
        observation.cy = 240;
        observation.descriptor = Descriptor(index+30);
        if (rotationOnly)
            observation.camera_from_local.block<3,3>(0,0) =
                Eigen::AngleAxisf(0.03f*index,Eigen::Vector3f::UnitY()).toRotationMatrix();
        else observation.camera_from_local(0,3) = -0.2f*index;
        const Eigen::Vector3f p = observation.camera_from_local.block<3,3>(0,0)*truePoint+
            observation.camera_from_local.block<3,1>(0,3);
        observation.pixel = Eigen::Vector2f(observation.fx*p.x()/p.z()+observation.cx,
                                          observation.fy*p.y()/p.z()+observation.cy);
        track.observations.push_back(std::move(observation));
    }
    return track;
}

PostScanLocalMapSnapshot::Landmark MakeGrossOutlierTrack(uint64_t id,
    int goodViews=7,int totalViews=10,bool rotationOnly=false) {
    auto track = MakeTrack(id,Eigen::Vector3f(0.1f,0.2f,4),totalViews,rotationOnly);
    // A majority of real consistent pixels remains, but the stale initial
    // point and all-view least squares initialization are both misleading.
    track.position = Eigen::Vector3f(0.9f,-0.5f,6.0f);
    for (int index = goodViews; index < totalViews; ++index)
        track.observations[index].pixel.x() += 1000;
    return track;
}

bool TestFinalPoseRefitIsReadOnly() {
    const Eigen::Vector3f truth(0.1f,0.2f,4.0f);
    auto track = MakeTrack(42,truth);
    track.position = Eigen::Vector3f(0.9f,-0.5f,6.0f);
    const Eigen::Vector3f original = track.position;
    PostScanLocalMapSnapshot::LandmarkVector inputs{track};
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::Build(inputs,{},&snapshot,&report,&error),
               "final KF pixels recover inconsistent old point")) return false;
    return Check((snapshot.Features()[0].position-truth).norm() < 1e-4f,
                 "snapshot refit recovers the known multi-view point") &&
        Check((inputs[0].position-original).norm() == 0.0f,
              "refit never mutates the original local map value") &&
        Check(snapshot.TransientMapPointIds() == std::vector<uint64_t>{42},
              "refit preserves original MapPoint identity") &&
        Check(snapshot.Features()[0].descriptors.size() == 7,
              "snapshot preserves distinct observed descriptor appearances") &&
        Check(report.initially_inconsistent_landmarks == 1 &&
                  report.refined_landmarks == 1 && report.output_landmarks == 1 &&
                  report.output_normalized_reprojection_p95 < 1e-3f,
              "audit exposes original pose-point inconsistency and final residual") &&
        Check(snapshot.Features()[0].triangulation_position_sigma_m > 0 &&
                  snapshot.Features()[0].triangulation_position_sigma_m < 0.1f,
              "fixed-pose point posterior provides finite position uncertainty");
}

bool TestOnlineCorrectionUsesActualNonReferenceViews() {
    const Eigen::Vector3f truth(0.1f,0.2f,4.0f);
    const auto geometry = MakeTrack(42,truth);
    Map map;
    Pinhole camera({500.f,510.f,320.f,240.f});
    std::vector<std::unique_ptr<KeyFrame>> keyframes;
    for (std::size_t index = 0; index < geometry.observations.size(); ++index) {
        const auto& observation = geometry.observations[index];
        Frame frame;
        frame.mnId = observation.keyframe_id;
        frame.mTimeStamp = 0.1*index;
        frame.N = 1;
        frame.Nleft = frame.Nright = -1;
        frame.mbf = frame.mb = frame.mThDepth = 0;
        frame.mpCamera = &camera;
        frame.mpCamera2 = nullptr;
        frame.mpORBvocabulary = nullptr;
        frame.mnScaleLevels = 1;
        frame.mfScaleFactor = 1;
        frame.mfLogScaleFactor = 0;
        frame.mvScaleFactors = frame.mvLevelSigma2 = frame.mvInvLevelSigma2 = {1};
        frame.mnDataset = 0;
        frame.mK_.setIdentity();
        frame.mvKeysUn.emplace_back(observation.pixel.x(),observation.pixel.y(),1);
        frame.mvKeys = frame.mvKeysUn;
        frame.mvuRight = frame.mvDepth = {-1};
        frame.mDescriptors = Descriptor(19+index);
        frame.mvpMapPoints.resize(1,nullptr);
        Eigen::Vector3f oldTranslation = observation.camera_from_local.block<3,1>(0,3);
        oldTranslation *= 2;
        frame.SetPose(Sophus::SE3f(Eigen::Matrix3f::Identity(),oldTranslation));
        keyframes.emplace_back(new KeyFrame(frame,&map,nullptr));
    }
    // The old point/poses shared a doubled depth and baseline. Backend KF
    // correction keeps the reference pose fixed but repairs every other pose.
    MapPoint point(2*truth,keyframes.front().get(),&map);
    point.SetDescriptor(Descriptor(19));
    for (std::size_t index = 0; index < keyframes.size(); ++index) {
        point.AddObservation(keyframes[index].get(),0);
        keyframes[index]->AddMapPoint(&point,0);
        keyframes[index]->SetPose(Sophus::SE3f(Eigen::Matrix3f::Identity(),
            geometry.observations[index].camera_from_local.block<3,1>(0,3)));
    }
    PostScanLocalMapSnapshot::Landmark captured;
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::CaptureLandmark(&point,&captured,false,&error),
               "geometry-only capture reads actual observing keyframes")) return false;
    if (!Check(captured.descriptor.empty() && captured.observations.size() == keyframes.size() &&
                   captured.observations.front().descriptor.empty() &&
                   point.GetReferenceKeyFrame()->GetPose().matrix().isApprox(Eigen::Matrix4f::Identity()),
               "online capture needs no descriptor clones or corrected reference pose")) return false;
    PostScanLocalMapSnapshot::Config online;
    online.refine_only_inconsistent_points = true;
    Eigen::Vector3f corrected = point.GetWorldPos();
    if (!Check(PostScanLocalMapSnapshot::RefineLandmark(captured,online,&corrected,&error) &&
                   (corrected-truth).norm() < 1e-4f,
               "non-reference KF correction recovers multiview-consistent depth")) return false;
    if (!Check((point.GetWorldPos()-2*truth).norm() == 0 &&
                   (captured.position-2*truth).norm() == 0,
               "geometry helper never changes MapPoint or captured input")) return false;
    captured.descriptor = Descriptor(19);
    for (auto& observation : captured.observations) observation.descriptor = Descriptor(20);
    VisualFeatureMap snapshot;
    return Check(PostScanLocalMapSnapshot::Build({captured},{},&snapshot,nullptr,&error) &&
                     (snapshot.Features().front().position-corrected).norm() < 1e-6f,
                 "online correction and final snapshot share the same multiview solution");
}

bool TestOnlineCorrectionFastPathAndRejectedOutput() {
    const Eigen::Vector3f truth(0.1f,0.2f,4.0f);
    auto consistent = MakeTrack(9,truth);
    consistent.descriptor.release();
    for (auto& observation : consistent.observations) {
        observation.descriptor.release();
        observation.pixel.x() += 0.2f;
    }
    PostScanLocalMapSnapshot::Config online;
    online.refine_only_inconsistent_points = true;
    Eigen::Vector3f output(-1,-2,-3);
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::RefineLandmark(consistent,online,&output,&error) &&
                   (output-truth).norm() == 0,
               "all-view consistent online point uses the unchanged-position fast path")) return false;
    const Eigen::Vector3f previous = output;
    for (auto track : {MakeTrack(10,truth,1),MakeTrack(11,truth,6,true),
                       MakeGrossOutlierTrack(12,6,10)}) {
        if (!Check(!PostScanLocalMapSnapshot::RefineLandmark(track,online,&output,&error) &&
                       (output-previous).norm() == 0,
                   "unsupported single-view, rotation or minority consensus leaves output intact")) return false;
        VisualFeatureMap snapshot;
        if (!Check(!PostScanLocalMapSnapshot::Build({track},{},&snapshot,nullptr,&error),
                   "unsupported online geometry remains excluded from the fusion snapshot")) return false;
    }
    online.maximum_normalized_reprojection_error = std::numeric_limits<float>::quiet_NaN();
    return Check(!PostScanLocalMapSnapshot::RefineLandmark(consistent,online,&output,&error) &&
                     (output-previous).norm() == 0,
                 "invalid online geometry config is transactional");
}

bool TestGeometryRejectsSingleViewAndRotationOnly() {
    PostScanLocalMapSnapshot::LandmarkVector inputs{
        MakeTrack(1,Eigen::Vector3f(0.1f,0.2f,4),1),
        MakeTrack(2,Eigen::Vector3f(0.1f,0.2f,4),6,true)};
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    const bool built = PostScanLocalMapSnapshot::Build(inputs,{},&snapshot,&report,&error);
    return Check(!built && report.output_landmarks == 0,
                 "single-view and pure-rotation points cannot seed map alignment") &&
        Check(report.rejected_insufficient_observations == 1 &&
                  report.rejected_unobservable_depth == 1,
              "geometry rejection distinguishes unsupported depth from rotation-only depth");
}

bool TestRepeatedRowsCannotInventIndependentKeyframes() {
    auto repeated = MakeTrack(97,Eigen::Vector3f(0.1f,0.2f,4),10);
    for (auto& observation : repeated.observations) observation.keyframe_id = 1;
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    if (!Check(!PostScanLocalMapSnapshot::Build({repeated},{},&snapshot,&report,&error) &&
                   report.rejected_insufficient_observations == 1,
               "many pixel rows from one claimed KF cannot invent independent views")) return false;
    for (std::size_t index = 0; index < repeated.observations.size(); ++index)
        repeated.observations[index].keyframe_id = 1+index%2;
    PostScanLocalMapSnapshot::Config threeKeyframes;
    threeKeyframes.geometry.minimum_keyframe_observations = 3;
    return Check(!PostScanLocalMapSnapshot::Build({repeated},threeKeyframes,&snapshot,&report,&error) &&
                     report.rejected_insufficient_observations == 1,
                 "ten rows from two KFs do not satisfy a three-KF policy");
}

bool TestGaugeAndScaleEquivariance() {
    auto base = MakeGrossOutlierTrack(77);
    auto transformed = base;
    const float scale = 2.5f;
    const Eigen::Matrix3f R = Eigen::AngleAxisf(0.4f,Eigen::Vector3f(1,2,-1).normalized()).toRotationMatrix();
    const Eigen::Vector3f t(1,-0.4f,0.8f);
    transformed.position = scale*R*base.position+t;
    for (std::size_t i = 0; i < transformed.observations.size(); ++i) {
        const auto& old = base.observations[i];
        auto& current = transformed.observations[i];
        const Eigen::Matrix3f newRotation = old.camera_from_local.block<3,3>(0,0)*R.transpose();
        const Eigen::Vector3f oldCenter =
            -old.camera_from_local.block<3,3>(0,0).transpose()*old.camera_from_local.block<3,1>(0,3);
        const Eigen::Vector3f newCenter = scale*R*oldCenter+t;
        current.camera_from_local.block<3,3>(0,0) = newRotation;
        current.camera_from_local.block<3,1>(0,3) = -newRotation*newCenter;
    }
    VisualFeatureMap a,b;
    PostScanLocalMapSnapshot::Report ra,rb;
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::Build({base},{},&a,&ra,&error) &&
                   PostScanLocalMapSnapshot::Build({transformed},{},&b,&rb,&error),
               "both arbitrary local coordinate gauges build")) return false;
    const auto& fa = a.Features()[0];
    const auto& fb = b.Features()[0];
    return Check((fb.position-(scale*R*fa.position+t)).norm() < 1e-4f,
                 "point reconstruction commutes with local Sim3 gauge") &&
        Check(std::abs(fb.triangulation_position_sigma_m/
                       fa.triangulation_position_sigma_m-scale) < 1e-4f,
              "point position uncertainty scales with local map units") &&
        Check(ra.output_landmarks == rb.output_landmarks &&
                  ra.geometry_accepted_landmarks == rb.geometry_accepted_landmarks,
              "coordinate gauge does not change reliability decisions");
}

bool TestGrossOutlierConsensusAndRejectedOutputTransaction() {
    const Eigen::Vector3f truth(0.1f,0.2f,4);
    const auto track = MakeGrossOutlierTrack(91);
    const Eigen::Vector3f original = track.position;
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::Build({track},{},&snapshot,&report,&error),
               "seven valid views recover despite three gross pixel errors and wrong old point")) return false;
    if (!Check(snapshot.Size() == 1 && snapshot.Features()[0].observations == 7 &&
                   (snapshot.Features()[0].position-truth).norm() < 1e-4f &&
                   report.initially_inconsistent_landmarks == 1 &&
                   report.output_normalized_reprojection_p95 < 1e-3f &&
                   (track.position-original).norm() == 0,
               "consensus retains only actual supported pixels and never changes the native point")) return false;
    VisualFeatureMap repeated;
    if (!Check(PostScanLocalMapSnapshot::Build({track},{},&repeated,nullptr,&error) &&
                   (repeated.Features()[0].position-snapshot.Features()[0].position).norm() == 0,
               "bounded pixel seeding is deterministic")) return false;
    const auto longer = MakeGrossOutlierTrack(94,14,20);
    VisualFeatureMap sampled;
    if (!Check(PostScanLocalMapSnapshot::Build({longer},{},&sampled,nullptr,&error) &&
                   sampled.Features()[0].observations == 14 &&
                   (sampled.Features()[0].position-truth).norm() < 1e-4f,
               "uniform bounded pair sampling recovers a longer independently supported track")) return false;
    const Eigen::Vector3f accepted = snapshot.Features()[0].position;
    const auto unchanged = [&]() {
        return snapshot.Size() == 1 && snapshot.TransientMapPointIds() == std::vector<uint64_t>{91} &&
            (snapshot.Features()[0].position-accepted).norm() == 0;
    };
    PostScanLocalMapSnapshot::Config allViews;
    allViews.minimum_inlier_ratio = 1.0f;
    if (!Check(!PostScanLocalMapSnapshot::Build({track},allViews,&snapshot,&report,&error) &&
                   report.rejected_reprojection == 1 && unchanged(),
               "a recovered majority cannot bypass strict full support or replace a previous snapshot")) return false;
    const auto insufficient = MakeGrossOutlierTrack(92,6);
    if (!Check(!PostScanLocalMapSnapshot::Build({insufficient},{},&snapshot,&report,&error) &&
                   report.rejected_reprojection == 1 && unchanged(),
               "six-of-ten consensus fails the unchanged seventy percent policy transactionally")) return false;
    // Correct directions under pure rotation still cannot measure depth;
    // changing the initial value is not permission to add a fake depth.
    auto rotationOnly = MakeGrossOutlierTrack(93,7,10,true);
    rotationOnly.position = truth;
    return Check(!PostScanLocalMapSnapshot::Build({rotationOnly},{},&snapshot,&report,&error) &&
                     report.rejected_unobservable_depth == 1 && unchanged(),
                 "robust consensus cannot turn rotation-only bearings into valid finite-depth geometry");
}

bool TestNoisyNonlinearStartsRemainAvailable() {
    auto track = MakeTrack(95,Eigen::Vector3f(0.1f,0.2f,4),10);
    track.position = Eigen::Vector3f(0.9f,-0.5f,6.0f);
    // Fixed noisy image measurements: none of the raw old/all-view/pair
    // seeds has seven threshold inliers, while the old nonlinear starts
    // recover seven independently supported views. Keep that capability.
    const float pixels[][2] = {
        {332.6502380371094f,267.56304931640625f},
        {307.0650634765625f,267.8538818359375f},
        {283.1405334472656f,265.44354248046875f},
        {264.3407287597656f,278.0712585449219f},
        {232.3109893798828f,265.39642333984375f},
        {208.85379028320312f,266.409423828125f},
        {188.08700561523438f,285.66082763671875f},
        {132.43460083007812f,265.6080322265625f},
        {132.1454315185547f,265.06475830078125f},
        {110.76884460449219f,266.010498046875f}
    };
    for (std::size_t index = 0; index < track.observations.size(); ++index)
        track.observations[index].pixel = Eigen::Vector2f(pixels[index][0],pixels[index][1]);
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    return Check(PostScanLocalMapSnapshot::Build({track},{},&snapshot,&report,&error),
                 "noisy measurements retain the old nonlinear consensus recovery") &&
        Check(snapshot.Features()[0].observations == 7 &&
                  (snapshot.Features()[0].position-Eigen::Vector3f(0.1f,0.2f,4)).norm() < 0.05f &&
                  report.output_normalized_reprojection_p95 <= 2.4477468f,
              "all accepted noisy support remains independently audited at the original threshold");
}

bool TestFixedSupportRefitCannotDiscardQualifiedSeed() {
    const Eigen::Vector3f initial(0.1f,0.2f,4);
    auto track = MakeTrack(96,initial,10);
    // Seven initial residuals are inside the unchanged gate. Optimizing
    // their fixed-support sum reduces that sum but pushes two rows beyond
    // the gate; accepting that proposal would discard a valid 7/10 seed.
    const float pixels[][2] = {
        {334.4796142578125f,264.3629455566406f},
        {307.92547607421875f,267.75543212890625f},
        {280.1706848144531f,265.4983215332031f},
        {258.242919921875f,263.3226318359375f},
        {231.07150268554688f,263.6158447265625f},
        {205.61895751953125f,264.2671203613281f},
        {181.56011962890625f,263.2799987792969f},
        {1157.5f,265.5f}, {1132.5f,265.5f}, {1107.5f,265.5f}
    };
    for (std::size_t index = 0; index < track.observations.size(); ++index)
        track.observations[index].pixel = Eigen::Vector2f(pixels[index][0],pixels[index][1]);
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    return Check(PostScanLocalMapSnapshot::Build({track},{},&snapshot,&report,&error),
                 "a lower-cost fixed-support proposal cannot erase a qualified consensus seed") &&
        Check(snapshot.Features()[0].observations == 7 &&
                  (snapshot.Features()[0].position-initial).norm() < 1e-4f &&
                  report.output_normalized_reprojection_p95 <= 2.4477468f,
              "the retained seed passes the original all-view support audit");
}

bool TestPixelOutliersAndNoRefinementPolicy() {
    auto good = MakeTrack(9,Eigen::Vector3f(0.1f,0.2f,4));
    good.observations.back().pixel.x() += 100;
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::Build({good},{},&snapshot,&report,&error),
               "one corrupt KF pixel does not discard an independently supported point")) return false;
    if (!Check(snapshot.Features()[0].observations == 5,
               "the corrupt KF observation is excluded from support")) return false;
    auto inconsistent = MakeTrack(10,Eigen::Vector3f(0.1f,0.2f,4));
    inconsistent.position.x() += 1.0f;
    PostScanLocalMapSnapshot::Config frozen;
    frozen.refine_points = false;
    if (!Check(!PostScanLocalMapSnapshot::Build({inconsistent},frozen,&snapshot,&report,&error) &&
                   report.rejected_reprojection == 1,
               "unrefined point inconsistent with final poses is rejected")) return false;
    PostScanLocalMapSnapshot::Config allViews;
    allViews.minimum_inlier_ratio = 1.0f;
    return Check(!PostScanLocalMapSnapshot::Build({good},allViews,&snapshot,&report,&error) &&
                     report.rejected_reprojection == 1,
                 "strict support cannot be silently bypassed by robust refitting");
}

bool TestBudgetIdsAndTransactions() {
    auto a = MakeTrack(12,Eigen::Vector3f(0.1f,0.2f,4));
    auto b = MakeTrack(4,Eigen::Vector3f(0.5f,0.1f,5));
    PostScanLocalMapSnapshot::Config config;
    config.maximum_features = 1;
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    if (!Check(PostScanLocalMapSnapshot::Build({a,b,b},config,&snapshot,&report,&error),
               "deterministic capped snapshot builds")) return false;
    if (!Check(snapshot.TransientMapPointIds() == std::vector<uint64_t>{4} &&
                   report.invalid_landmarks == 1 && report.dropped_for_budget == 1,
               "duplicate IDs and budget cannot alias or reorder correspondence identity")) return false;
    const Eigen::Vector3f previous = snapshot.Features()[0].position;
    config.maximum_normalized_reprojection_error = std::numeric_limits<float>::quiet_NaN();
    return Check(!PostScanLocalMapSnapshot::Build({a},config,&snapshot,&report,&error) &&
                     snapshot.Size() == 1 &&
                     (snapshot.Features()[0].position-previous).norm() == 0,
                 "invalid configuration leaves an existing snapshot intact");
}

std::vector<std::string> CsvFields(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream,field,',')) fields.push_back(field);
    if (!line.empty() && line.back() == ',') fields.emplace_back();
    return fields;
}

cv::Mat DecodeDescriptor(const std::string& hex) {
    if (hex.empty()) return {};
    cv::Mat descriptor(1,32,CV_8U);
    for (int index = 0; index < 32; ++index)
        descriptor.at<unsigned char>(0,index) = static_cast<unsigned char>(
            std::stoul(hex.substr(2*index,2),nullptr,16));
    return descriptor;
}

std::string FileContents(const std::string& path) {
    std::ifstream stream(path,std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream),std::istreambuf_iterator<char>());
}

bool TestRawMeasurementCsvRoundTripAndAtomicFailure() {
    namespace fs = boost::filesystem;
    const fs::path directory = fs::temp_directory_path()/fs::unique_path("dm8-kf-measurements-%%%%-%%%%");
    fs::create_directories(directory);
    const std::string path = (directory/"measurements.csv").string();
    auto track = MakeTrack(0xfedcba9876543210ULL,Eigen::Vector3f(0.123456789f,0.234567891f,4.01234567f));
    const Eigen::Vector3f original = track.position;
    for (std::size_t index = 0; index < track.observations.size(); ++index) {
        auto& observation = track.observations[index];
        observation.keyframe_id = 9007199254740993ULL+index;
        observation.frame_id = 800000000000000003ULL+index;
        observation.timestamp = 12345.678901234567+0.1*index;
        observation.feature_index = 143+index;
        observation.camera_side = index%2;
        observation.fx = 500.01234567f;
        observation.fy = 510.12345678f;
        observation.cx = 320.01234567f;
        observation.cy = 240.23456789f;
        observation.inverse_sigma2 = 0.987654321f;
        const Eigen::Vector3f p = observation.camera_from_local.block<3,3>(0,0)*original+
            observation.camera_from_local.block<3,1>(0,3);
        observation.pixel = Eigen::Vector2f(observation.fx*p.x()/p.z()+observation.cx,
                                          observation.fy*p.y()/p.z()+observation.cy);
        for (int byte = 0; byte < 32; ++byte)
            observation.descriptor.at<unsigned char>(0,byte) = static_cast<unsigned char>(index*31+byte);
    }
    track.observations.back().pixel.x() += 1000; // retain the rejected raw row
    auto unobserved = MakeTrack(99,Eigen::Vector3f(-0.34567891f,0.45678912f,5.67891234f),0);
    PostScanLocalMapSnapshot::LandmarkVector inputs{track,unobserved};
    std::string error;
    bool ok = Check(PostScanLocalMapSnapshot::SaveMeasurementsAtomic(inputs,path,&error),
                    "raw final KF measurements save atomically");
    const std::string acceptedBytes = FileContents(path);
    std::ifstream stream(path);
    std::string line;
    std::getline(stream,line);
    const auto header = CsvFields(line);
    ok &= Check(header.size() == 35 && header[6] == "keyframe_id" &&
                header[7] == "frame_id" && header[8] == "timestamp" &&
                header[9] == "feature_index" && header[10] == "camera_side" &&
                header[19] == "camera_from_local_00" && header[34] == "camera_from_local_33",
                "CSV schema explicitly identifies native KF rows and matrix order");
    PostScanLocalMapSnapshot::LandmarkVector roundTrip;
    std::size_t observationIndex = 0;
    while (std::getline(stream,line)) {
        const auto fields = CsvFields(line);
        if (!Check(fields.size() == 35,"every raw measurement row has the same CSV schema")) {
            ok = false;
            break;
        }
        const uint64_t id = std::stoull(fields[0]);
        if (roundTrip.empty() || roundTrip.back().id != id) {
            PostScanLocalMapSnapshot::Landmark landmark;
            landmark.id = id;
            landmark.position = Eigen::Vector3f(std::stof(fields[1]),std::stof(fields[2]),std::stof(fields[3]));
            landmark.descriptor = DecodeDescriptor(fields[4]);
            roundTrip.push_back(std::move(landmark));
        }
        if (fields[5] == "0") continue;
        PostScanLocalMapSnapshot::Observation observation;
        observation.keyframe_id = std::stoull(fields[6]);
        observation.frame_id = std::stoull(fields[7]);
        observation.timestamp = std::stod(fields[8]);
        observation.feature_index = std::stoi(fields[9]);
        observation.camera_side = std::stoi(fields[10]);
        observation.pixel = Eigen::Vector2f(std::stof(fields[11]),std::stof(fields[12]));
        observation.fx = std::stof(fields[13]);
        observation.fy = std::stof(fields[14]);
        observation.cx = std::stof(fields[15]);
        observation.cy = std::stof(fields[16]);
        observation.inverse_sigma2 = std::stof(fields[17]);
        observation.descriptor = DecodeDescriptor(fields[18]);
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 4; ++column)
                observation.camera_from_local(row,column) = std::stof(fields[19+4*row+column]);
        if (observationIndex >= track.observations.size()) { ok = false; break; }
        const auto& expected = track.observations[observationIndex++];
        ok &= Check(observation.keyframe_id == expected.keyframe_id &&
                    observation.frame_id == expected.frame_id && observation.timestamp == expected.timestamp &&
                    observation.feature_index == expected.feature_index && observation.camera_side == expected.camera_side &&
                    (observation.pixel-expected.pixel).norm() == 0 &&
                    (observation.camera_from_local-expected.camera_from_local).norm() == 0 &&
                    observation.fx == expected.fx && observation.fy == expected.fy &&
                    observation.cx == expected.cx && observation.cy == expected.cy &&
                    observation.inverse_sigma2 == expected.inverse_sigma2 &&
                    cv::norm(observation.descriptor,expected.descriptor,cv::NORM_INF) == 0,
                    "CSV preserves exact float/double values, integer IDs and actual descriptor bytes");
        roundTrip.back().observations.push_back(std::move(observation));
    }
    ok &= Check(observationIndex == track.observations.size() && roundTrip.size() == 2 &&
                roundTrip.back().observations.empty() &&
                roundTrip[0].id == track.id && (roundTrip[0].position-original).norm() == 0 &&
                cv::norm(roundTrip[0].descriptor,track.descriptor,cv::NORM_INF) == 0 &&
                (roundTrip.back().position-unobserved.position).norm() == 0,
                "serialization preserves outlier rows and zero-observation native landmarks");
    VisualFeatureMap direct,replayed;
    if (ok) {
        ok &= Check(PostScanLocalMapSnapshot::Build(inputs,{},&direct,nullptr,&error) &&
                    PostScanLocalMapSnapshot::Build(roundTrip,{},&replayed,nullptr,&error) &&
                    direct.Size() == replayed.Size() &&
                    (direct.Features()[0].position-replayed.Features()[0].position).norm() == 0 &&
                    direct.Features()[0].observations == 5,
                    "reconstruction from saved raw evidence reproduces the exact accepted snapshot");
    }
    auto invalid = inputs;
    invalid.back().descriptor = cv::Mat(1,31,CV_8U,cv::Scalar(19));
    ok &= Check(!PostScanLocalMapSnapshot::SaveMeasurementsAtomic(invalid,path,&error) &&
                FileContents(path) == acceptedBytes,
                "failure after writing early rows cannot truncate a previously committed measurement file");
    fs::create_directory(directory/"occupied");
    ok &= Check(!PostScanLocalMapSnapshot::SaveMeasurementsAtomic(inputs,(directory/"occupied").string(),&error) &&
                fs::is_directory(directory/"occupied") && FileContents(path) == acceptedBytes,
                "failed final rename cannot delete an existing destination or unrelated evidence");
    ok &= Check(static_cast<std::size_t>(std::distance(fs::directory_iterator(directory),fs::directory_iterator())) == 2,
                "failed measurement saves clean their temporary files");
    fs::remove_all(directory);
    return ok;
}

bool TestRobustDistancePolicyRemainsEnabled() {
    PostScanLocalMapSnapshot::LandmarkVector inputs;
    for (int index = 0; index < 12; ++index)
        inputs.push_back(MakeTrack(index+1,Eigen::Vector3f(0.1f*index,0.2f,4+0.1f*index)));
    inputs.push_back(MakeTrack(100,Eigen::Vector3f(0.1f,0.2f,1000)));
    PostScanLocalMapSnapshot::Config config;
    config.geometry.minimum_parallax_deg = 0;
    config.refine_points = false;
    VisualFeatureMap snapshot;
    PostScanLocalMapSnapshot::Report report;
    std::string error;
    return Check(PostScanLocalMapSnapshot::Build(inputs,config,&snapshot,&report,&error),
                 "robust distance fixture builds supported local points") &&
        Check(snapshot.Size() == 12 && report.geometry.rejected_distance_outlier == 1,
              "a geometrically distant point remains excluded before spatial sampling");
}
} // namespace

int main() {
    bool ok = true;
    ok &= TestFinalPoseRefitIsReadOnly();
    ok &= TestOnlineCorrectionUsesActualNonReferenceViews();
    ok &= TestOnlineCorrectionFastPathAndRejectedOutput();
    ok &= TestGeometryRejectsSingleViewAndRotationOnly();
    ok &= TestRepeatedRowsCannotInventIndependentKeyframes();
    ok &= TestPixelOutliersAndNoRefinementPolicy();
    ok &= TestBudgetIdsAndTransactions();
    ok &= TestRobustDistancePolicyRemainsEnabled();
    ok &= TestGaugeAndScaleEquivariance();
    ok &= TestGrossOutlierConsensusAndRejectedOutputTransaction();
    ok &= TestNoisyNonlinearStartsRemainAvailable();
    ok &= TestFixedSupportRefitCannotDiscardQualifiedSeed();
    ok &= TestRawMeasurementCsvRoundTripAndAtomicFailure();
    if (ok) std::cout << "post-scan local map snapshot tests passed\n";
    return ok ? 0 : 1;
}
