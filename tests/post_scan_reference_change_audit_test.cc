#include "PostScanReferenceChangeAudit.h"
#include "FeatureMapBeliefAdapter.h"
#include "VisualLocalizer.h"

#include <boost/filesystem.hpp>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace ORB_SLAM3;
namespace {
using Audit = PostScanReferenceChangeAudit;

bool Check(bool condition, const char* message) {
    if (!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

cv::Mat Descriptor(int identity) {
    cv::Mat descriptor = cv::Mat::zeros(1, 32, CV_8U);
    if (identity < 0) return descriptor;
    uint32_t state = 271828183u + 7919u * static_cast<uint32_t>(identity + 1);
    for (int i = 0; i < 32; ++i) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        descriptor.at<unsigned char>(0, i) = static_cast<unsigned char>(state);
    }
    return descriptor;
}

struct Fixture {
    static constexpr std::size_t target = 24;
    VisualFeatureMap map;
    VisualKeyframeIndex index;
    VisualCameraModel camera;
    Audit::FrameVector frames;
    Fixture() {
        camera.fx = camera.fy = 450;
        camera.cx = 320; camera.cy = 240; camera.width = 640; camera.height = 480;
        // All test pixels are ideal; distortion must not be applied again.
        camera.distortion = {-0.2f, 0.04f, 0.001f, 0.0f};
        VisualFeatureVector features;
        for (int i = 0; i < 24; ++i) {
            VisualFeature feature;
            if (i < 3) feature.position = Eigen::Vector3f(i == 1 ? 0.18f : -0.18f,
                                                       i == 2 ? 0.18f : -0.18f, 3.0f);
            else feature.position = Eigen::Vector3f((i % 6 - 2.5f) * 0.43f,
                (i / 6 - 1.5f) * 0.52f, 3.0f + 0.15f * (i % 4));
            feature.descriptor = Descriptor(i); feature.observations = 8;
            features.push_back(feature);
        }
        VisualFeature old;
        old.position = Eigen::Vector3f(0, 0, 3); old.descriptor = Descriptor(-1);
        old.observations = 8; features.push_back(old);
        std::string error;
        if (!map.SetFeatures(std::move(features), &error)) std::cerr << error << '\n';
        RebuildIndex(Eigen::Vector3f::Zero());
        for (int i = 0; i < 3; ++i) {
            Audit::Frame frame;
            auto& f = frame.matched_inliers;
            f.source_id = 21; f.frame_index = 5 * i; f.timestamp = 1.0 + i;
            f.camera_from_map = Sophus::SE3f(Sophus::SO3f(), Eigen::Vector3f(-0.03f * i, 0, 0));
            for (std::size_t id = 0; id < target; ++id) {
                PostScanAppearanceUpdate::Match match;
                match.feature_index = id; match.pixel = Pixel(frame, map.Features()[id].position);
                match.descriptor = map.Features()[id].descriptor.clone(); match.octave = 0;
                AddQuery(&frame, match.pixel, match.descriptor);
                f.matches.push_back(match);
            }
            const Eigen::Vector2f pixel = Pixel(frame, old.position);
            for (int q = 0; q < 4; ++q) {
                cv::Mat descriptor = Descriptor(-1);
                descriptor.at<unsigned char>(0, 0) = static_cast<unsigned char>(1 << q);
                AddQuery(&frame, pixel + Eigen::Vector2f(q % 2 ? 6.f : -6.f,
                                                       q / 2 ? 6.f : -6.f), descriptor);
            }
            frames.push_back(std::move(frame));
        }
    }
    Eigen::Vector2f Pixel(const Audit::Frame& frame, const Eigen::Vector3f& point) const {
        const Eigen::Vector3f p = frame.matched_inliers.camera_from_map * point;
        return Eigen::Vector2f(camera.fx * p.x() / p.z() + camera.cx,
                              camera.fy * p.y() / p.z() + camera.cy);
    }
    static void AddQuery(Audit::Frame* frame, const Eigen::Vector2f& pixel, const cv::Mat& descriptor) {
        frame->keypoints.emplace_back(pixel.x(), pixel.y(), 10.0f, -1.0f, 1.0f, 0);
        frame->descriptors.push_back(descriptor.reshape(1, 1));
    }
    void RebuildIndex(const Eigen::Vector3f& center, std::size_t boundary = target + 1) {
        VisualKeyframeRecord record;
        record.keyframe_id = 1; record.timestamp = 0; record.camera_center = center;
        for (std::size_t i = 0; i < map.Size(); ++i) {
            record.feature_indices.push_back(static_cast<uint32_t>(i));
            record.descriptors.push_back(map.Features()[i].descriptor);
        }
        std::string error;
        if (!index.SetRecords(VisualKeyframeRecordVector{record}, map.Size(), &error,
                             map.PrefixFingerprint(map.Size()), boundary)) std::cerr << error << '\n';
    }
    void SetLifecycle(VisualFeatureLifecycleState lifecycle) {
        VisualFeatureVector features = map.Features(); features[target].lifecycle = lifecycle;
        std::string error;
        map.SetFeatures(std::move(features), &error); RebuildIndex(Eigen::Vector3f::Zero());
    }
    void AddTarget(bool acceptedMatch) {
        for (auto& frame : frames) {
            PostScanAppearanceUpdate::Match match;
            match.feature_index = target; match.pixel = Pixel(frame, map.Features()[target].position);
            match.descriptor = map.Features()[target].descriptor.clone();
            AddQuery(&frame, match.pixel, match.descriptor);
            if (acceptedMatch) frame.matched_inliers.matches.push_back(match);
        }
    }
    bool Run(Audit::Result* result, const VisualKeyframeIndex* supplied = nullptr,
             const PostScanAppearanceUpdate::Result* cached = nullptr,
             std::size_t boundary = target + 1) const {
        std::string error;
        const bool ok = Audit::Audit(map, boundary, frames, camera, Audit::Config(), result,
                                     &error, supplied ? supplied : &index, cached);
        if (!ok) std::cerr << "audit error: " << error << '\n';
        return ok;
    }
};

constexpr std::size_t Fixture::target;

std::size_t TargetEvidence(const Audit::Result& result, bool matched) {
    return static_cast<std::size_t>(std::count_if(result.evidence.begin(), result.evidence.end(),
        [matched](const VisualFeatureLifecycleEvidence& item) {
            return item.feature_index == Fixture::target && item.matched == matched;
        }));
}

bool TargetReason(const Audit::Result& result, Audit::Reason reason) {
    return std::any_of(result.rows.begin(), result.rows.end(), [reason](const Audit::Row& row) {
        return row.evidence.feature_index == Fixture::target && row.reason == reason;
    });
}

bool TestIndependentWeakMissAndUnknown() {
    Fixture fixture;
    Audit::Result result;
    const uint64_t fingerprint = fixture.map.PrefixFingerprint(fixture.map.Size());
    bool ok = Check(fixture.Run(&result) && TargetEvidence(result, false) == 3 &&
                    result.report.physical_disappearances == 0 && result.report.geometry_updates == 0,
                    "repeatable textured mismatch yields only weak RGB misses");
    for (const auto& row : result.rows) if (row.emitted && row.evidence.feature_index == Fixture::target) {
        const auto& pose = result.poses[row.pose_support_index];
        ok &= Check(row.reference_viewpoint_verified && row.context_landmarks >= 3 &&
                        row.context_quadrants >= 3 && pose.independent_support_indices.size() == 24 &&
                        std::find(pose.independent_support_indices.begin(), pose.independent_support_indices.end(),
                                  Fixture::target) == pose.independent_support_indices.end(),
                    "miss pose excludes target and records verified stable context plus viewpoint");
    }
    ok &= Check(fixture.map.PrefixFingerprint(fixture.map.Size()) == fingerprint,
                "audit never mutates input feature geometry or descriptors");
    Fixture noTexture;
    for (auto& frame : noTexture.frames) {
        frame.keypoints.resize(24); frame.descriptors = frame.descriptors.rowRange(0, 24).clone();
    }
    ok &= Check(noTexture.Run(&result) && TargetEvidence(result, false) == 0 &&
                    TargetReason(result, Audit::Reason::INSUFFICIENT_LOCAL_TEXTURE),
                "projection without target-local texture remains unknown");
    Fixture unrelated;
    for (auto& frame : unrelated.frames) for (int row = 24; row < frame.descriptors.rows; ++row)
        Descriptor(100 + row).copyTo(frame.descriptors.row(row));
    ok &= Check(unrelated.Run(&result) && TargetEvidence(result, false) == 0 &&
                    TargetReason(result, Audit::Reason::NO_COMPATIBLE_LOCAL_DESCRIPTOR),
                "unrelated nearby corners alone cannot provide visibility");
    Audit::Config absenceConfig;
    absenceConfig.allow_descriptor_absence_misses = true;
    std::string absenceError;
    ok &= Check(Audit::Audit(unrelated.map,unrelated.map.Size(),unrelated.frames,unrelated.camera,
        absenceConfig,&result,&absenceError,&unrelated.index) && TargetEvidence(result,false) == 3 &&
        result.report.physical_disappearances == 0,
        "repeated descriptor absence with held-out pose, viewpoint and stable context is visual negative evidence");
    Fixture noContext;
    Audit::Config config;
    config.context_radius_px = 13.0f;
    std::string error;
    ok &= Check(Audit::Audit(noContext.map, noContext.map.Size(), noContext.frames, noContext.camera,
        config, &result, &error, &noContext.index) && TargetEvidence(result, false) == 0 &&
        TargetReason(result, Audit::Reason::INSUFFICIENT_CONTEXT_SUPPORT),
        "locally textured patch without independently matched surrounding geometry remains unknown");
    Fixture wrongView;
    wrongView.RebuildIndex(Eigen::Vector3f(0, 0, 6));
    ok &= Check(wrongView.Run(&result) && TargetEvidence(result, false) == 0 &&
                    TargetReason(result, Audit::Reason::INCOMPATIBLE_VIEWPOINT),
                "opposite viewing ray cannot age a reference feature");
    ok &= Check(Audit::Audit(fixture.map, fixture.map.Size(), fixture.frames, fixture.camera,
        Audit::Config(), &result, &error) && TargetEvidence(result, false) == 0 &&
        TargetReason(result, Audit::Reason::MISSING_REFERENCE_VIEWPOINT),
        "missing sidecar reference viewpoint cannot provide negative evidence");
    return ok;
}

bool TestTemporalFrameAndIdentityGates() {
    Audit::Result result;
    Fixture adjacent;
    for (std::size_t i = 0; i < adjacent.frames.size(); ++i)
        adjacent.frames[i].matched_inliers.frame_index = static_cast<int>(i);
    bool ok = Check(adjacent.Run(&result) && result.evidence.empty(),
                    "adjacent views cannot manufacture repeated independent support");
    Fixture duplicates;
    duplicates.frames.assign(6, duplicates.frames.front());
    ok &= Check(duplicates.Run(&result) && result.evidence.empty() && result.report.duplicate_frames == 5,
                "duplicate source/frame copies count once");
    Fixture conflicting;
    Audit::Frame altered = conflicting.frames.front();
    altered.descriptors = altered.descriptors.clone();
    altered.descriptors.at<unsigned char>(27, 0) ^= 1;
    conflicting.frames.push_back(altered);
    ok &= Check(conflicting.Run(&result) && result.evidence.empty() && result.report.conflicting_frames == 1,
                "full image descriptor conflict invalidates the frame identity");
    Fixture insufficient;
    for (auto& frame : insufficient.frames) frame.matched_inliers.matches.resize(19);
    ok &= Check(insufficient.Run(&result) && result.evidence.empty() &&
                    result.report.frames_rejected_support == 3,
                "nineteen pose landmarks cannot audit unmatched targets");
    Fixture mismatchedOctaves;
    for (auto& frame : mismatchedOctaves.frames)
        for (auto& match : frame.matched_inliers.matches) match.octave = 1;
    ok &= Check(mismatchedOctaves.Run(&result) && result.evidence.empty() &&
                    result.report.frames_rejected_support == 3,
                "an inlier from a different extractor octave cannot become raw-image pose support");
    Fixture suffix;
    suffix.RebuildIndex(Eigen::Vector3f::Zero(), 5);
    ok &= Check(suffix.Run(&result, &suffix.index, nullptr, 5) && result.evidence.empty(),
                "unverified appended points cannot supply pose support");
    VisualFeatureVector verified = suffix.map.Features();
    for (auto& feature : verified) feature.globally_verified = true;
    std::string error;
    suffix.map.SetFeatures(std::move(verified), &error);
    suffix.RebuildIndex(Eigen::Vector3f::Zero(), 5);
    ok &= Check(suffix.Run(&result, &suffix.index, nullptr, 5) && TargetEvidence(result, false) == 3,
                "previously verified frozen suffix can support independent reference auditing");
    return ok;
}

bool TestLeaveoutSelfSupportAndCachedPositives() {
    Fixture matched;
    matched.AddTarget(true);
    PostScanAppearanceUpdate::FrameVector appearanceFrames;
    for (const auto& frame : matched.frames) appearanceFrames.push_back(frame.matched_inliers);
    PostScanAppearanceUpdate::Result positive;
    std::string error;
    bool ok = Check(PostScanAppearanceUpdate::Audit(matched.map, matched.map.Size(), appearanceFrames,
        matched.camera, PostScanAppearanceUpdate::Config(), &positive, &error), "produce existing independent positive audit");
    Audit::Result result;
    ok &= Check(matched.Run(&result, &matched.index, &positive) &&
                    TargetEvidence(result, true) == 3 && result.report.reused_leaveout_solutions == 75,
                "reuse exact source/frame/feature leaveout positives without duplicate lifecycle rows");
    for (const auto& row : result.rows) if (row.emitted) {
        const auto& support = result.poses[row.pose_support_index].independent_support_indices;
        ok &= Check(support.size() == 24 && std::find(support.begin(), support.end(), row.evidence.feature_index) == support.end(),
                    "every positive excludes its tested feature from pose objective");
    }
    Fixture selfSupported;
    selfSupported.AddTarget(true);
    for (auto& frame : selfSupported.frames) {
        frame.matched_inliers.camera_from_map.translation().x() += 0.006f;
        // Keep the all-landmark fit within 3 px, while the target-excluding
        // fit exposes the target's independent 3.1 px residual.
        frame.matched_inliers.matches.back().pixel.x() += 3.1f;
        frame.keypoints.back().pt.x += 3.1f;
    }
    ok &= Check(selfSupported.Run(&result) && TargetEvidence(result, true) == 0 &&
                    TargetEvidence(result, false) == 0 &&
                    TargetReason(result, Audit::Reason::UNVERIFIED_TARGET_MATCH),
                "target accepted by biased input pose cannot validate itself or become a negative");
    positive.evidence.front().independent_feature_indices.push_back(positive.associations.front());
    ok &= Check(matched.Run(&result, &matched.index, &positive) &&
                    result.report.reused_leaveout_solutions < 75,
                "corrupted cached self-support is independently re-solved, never trusted");
    positive.associations.pop_back();
    ok &= Check(!Audit::Audit(matched.map, matched.map.Size(), matched.frames, matched.camera,
        Audit::Config(), &result, &error, &matched.index, &positive) && result.evidence.empty(),
        "malformed parallel positive table fails closed");
    return ok;
}

bool TestConservativeSoftRecoveryAndAmbiguity() {
    Fixture obsolete;
    obsolete.SetLifecycle(VisualFeatureLifecycleState::OBSOLETE);
    obsolete.AddTarget(false);
    Audit::Result result;
    bool ok = Check(obsolete.Run(&result) && TargetEvidence(result, true) == 3 &&
                    result.report.restored_feature_evidence == 3,
                    "soft-disabled target recovers through independent active landmarks only");
    for (const auto& row : result.rows) if (row.emitted && row.evidence.feature_index == Fixture::target) {
        const auto& support = result.poses[row.pose_support_index].independent_support_indices;
        ok &= Check(support.size() == 24 && std::find(support.begin(), support.end(), Fixture::target) == support.end(),
                    "obsolete feature never enters its recovery pose objective");
    }
    Fixture replaced;
    replaced.SetLifecycle(VisualFeatureLifecycleState::REPLACED); replaced.AddTarget(false);
    ok &= Check(replaced.Run(&result) && TargetEvidence(result, true) == 0 &&
                    TargetReason(result, Audit::Reason::REPLACED_FEATURE),
                "replaced feature cannot be reactivated by descriptor lookup");
    Fixture ambiguous;
    ambiguous.SetLifecycle(VisualFeatureLifecycleState::OBSOLETE); ambiguous.AddTarget(false);
    for (auto& frame : ambiguous.frames) {
        const Eigen::Vector2f pixel = ambiguous.Pixel(frame, ambiguous.map.Features()[Fixture::target].position);
        Fixture::AddQuery(&frame, pixel + Eigen::Vector2f(0.5f, 0.5f), Descriptor(-1));
    }
    ok &= Check(ambiguous.Run(&result) && TargetEvidence(result, true) == 0 &&
                    TargetReason(result, Audit::Reason::AMBIGUOUS_LOCAL_ASSOCIATION),
                "equally compatible image rows cannot restore an obsolete feature");
    Fixture foreground;
    VisualFeatureVector features = foreground.map.Features();
    features[3].position = Eigen::Vector3f(0.025f, 0.025f, 2.0f);
    std::string error;
    foreground.map.SetFeatures(std::move(features), &error); foreground.RebuildIndex(Eigen::Vector3f::Zero());
    for (auto& frame : foreground.frames) {
        const Eigen::Vector2f pixel = foreground.Pixel(frame, foreground.map.Features()[3].position);
        frame.matched_inliers.matches[3].pixel = pixel;
        frame.keypoints[3].pt = cv::Point2f(pixel.x(), pixel.y());
    }
    ok &= Check(foreground.Run(&result) && TargetEvidence(result, false) == 0 &&
                    TargetReason(result, Audit::Reason::OCCLUSION_UNCERTAIN),
                "nearby independently matched foreground makes target visibility uncertain");
    Fixture aliased;
    VisualFeatureVector aliasFeatures = aliased.map.Features();
    aliasFeatures.push_back(aliasFeatures[Fixture::target]);
    aliased.map.SetFeatures(std::move(aliasFeatures), &error);
    aliased.RebuildIndex(Eigen::Vector3f::Zero(), aliased.map.Size());
    for (auto& frame : aliased.frames) {
        PostScanAppearanceUpdate::Match match;
        match.feature_index = Fixture::target + 1;
        match.pixel = aliased.Pixel(frame, aliased.map.Features().back().position);
        match.descriptor = aliased.map.Features().back().descriptor.clone();
        Fixture::AddQuery(&frame,match.pixel,match.descriptor);
        frame.matched_inliers.matches.push_back(match);
    }
    ok &= Check(aliased.Run(&result, &aliased.index, nullptr, aliased.map.Size()) &&
                    TargetEvidence(result, true) == 0,
                "a coincident reference alias cannot validate an unmatched target with its own image row");
    for (const auto& row : result.rows) if (row.evidence.feature_index == Fixture::target &&
                                           row.pose_support_index < result.poses.size()) {
        const auto& support = result.poses[row.pose_support_index].independent_support_indices;
        ok &= Check(std::find(support.begin(),support.end(),Fixture::target + 1) == support.end(),
                    "target and coincident reference aliases are excluded from target pose evidence");
    }
    return ok;
}

bool TestInheritedCandidateCrossScanActivation() {
    Fixture fixture;
    fixture.AddTarget(false);
    fixture.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    Audit::Config auditConfig;
    auditConfig.validate_unverified_candidates = true;
    VisualFeatureLifecycleConfig lifecycle;
    lifecycle.allow_unverified_candidate_validation = true;
    lifecycle.allow_verified_revalidation = true;
    lifecycle.minimum_trusted_validation_count = 3;
    const boost::filesystem::path temp = boost::filesystem::temp_directory_path() /
        boost::filesystem::unique_path("dm8-candidate-cross-scan-%%%%-%%%%");
    boost::filesystem::create_directory(temp);
    FeatureMapBeliefAdapter adapter;
    VisualFeatureMap current = fixture.map;
    std::string error;
    bool ok = Check(adapter.Load((temp / "seed").string(), current, &error), "seed candidate evidence repository");
    Audit::Result lastAudit;
    for (int scan = 0; scan < 3; ++scan) {
        Audit::Frame frame = fixture.frames.front();
        frame.matched_inliers.source_id = 100 + scan;
        // Each scan observes only one independent view. Frame numbering and
        // relative timestamps intentionally restart at zero/one each scan.
        ok &= Check(Audit::Audit(current, Fixture::target, {frame}, fixture.camera,
            auditConfig, &lastAudit, &error, &fixture.index) &&
            TargetEvidence(lastAudit, true) == 1 &&
            lastAudit.report.candidate_matched_evidence == 1,
            "one frozen trusted image supplies an inherited candidate observation");
        for (const auto& row : lastAudit.rows) if (row.emitted && row.evidence.feature_index == Fixture::target) {
            const auto& support = lastAudit.poses[row.pose_support_index].independent_support_indices;
            ok &= Check(row.evidence.trusted_map_validation && support.size() == Fixture::target &&
                std::find(support.begin(), support.end(), Fixture::target) == support.end(),
                "candidate never supplies any factor to its validation pose");
        }
        FeatureMapBeliefAdapter::Report report;
        if (scan == 0) {
            ok &= Check(!adapter.UpdateReferenceEvidence(&current, Fixture::target, lastAudit.evidence,
                VisualFeatureLifecycleConfig(), &report, &error) &&
                current.Features()[Fixture::target].trusted_map_validation_count == 0,
                "historical policy cannot silently activate a candidate");
        }
        ok &= Check(adapter.UpdateReferenceEvidence(&current, Fixture::target, lastAudit.evidence,
                lifecycle, &report, &error) &&
            current.Features()[Fixture::target].trusted_map_validation_count == static_cast<uint32_t>(scan + 1) &&
            current.Features()[Fixture::target].globally_verified == (scan == 2) &&
            report.reference_lifecycle.newly_verified == static_cast<std::size_t>(scan == 2),
            "independent evidence accumulates across scans; only the third releases quarantine");
        const std::string mapPath = (temp / "map.vmap").string();
        const std::string repository = FeatureMapBeliefAdapter::RepositoryPath(mapPath);
        ok &= Check(current.SaveAtomic(mapPath, fixture.camera, &error) &&
            fixture.index.SaveAtomic(mapPath + ".kidx", &error) &&
            adapter.Save(repository, current, &error), "save candidate map/index/evidence together");
        VisualFeatureMap reloaded;
        VisualCameraModel camera;
        ok &= Check(VisualFeatureMap::Load(mapPath, &reloaded, &camera, &error) &&
            adapter.Load(repository, reloaded, &error), "reload candidate evidence in a new generation");
        current = std::move(reloaded);
        ok &= Check(adapter.UpdateReferenceEvidence(&current, Fixture::target, lastAudit.evidence,
            lifecycle, &report, &error) && report.valid_observations == 0 &&
            current.Features()[Fixture::target].trusted_map_validation_count == static_cast<uint32_t>(scan + 1),
            "reopening the same image archive never supplies another validation");
    }
    VisualQueryFeatures query;
    query.keypoints = fixture.frames.front().keypoints;
    query.descriptors = fixture.frames.front().descriptors.clone();
    query.image_width = fixture.camera.width; query.image_height = fixture.camera.height;
    VisualCameraModel ideal = fixture.camera; ideal.distortion.clear();
    VisualLocalizationConfig localization;
    localization.retrieval.enabled = false;
    localization.exclude_unverified_appended_descriptors = true;
    localization.record_lifecycle_evidence = false;
    VisualLocalizer before(fixture.map, ideal, localization, &fixture.index);
    VisualLocalizer after(current, ideal, localization, &fixture.index);
    const auto original = before.LocalizePrepared(query);
    const auto activated = after.LocalizePrepared(query);
    ok &= Check(original.accepted && activated.accepted &&
        original.verified_appended_landmark_inliers == 0 &&
        activated.verified_appended_landmark_inliers == 1,
        "saved activation exposes the candidate to the next query's normal matcher and PnP");
    ok &= Check(current.Size() == fixture.map.Size() &&
        current.Features()[Fixture::target].position == fixture.map.Features()[Fixture::target].position &&
        cv::norm(current.Features()[Fixture::target].descriptor,
                 fixture.map.Features()[Fixture::target].descriptor, cv::NORM_HAMMING) == 0,
        "candidate activation preserves geometry, canonical appearance and feature identity");
    boost::filesystem::remove_all(temp);
    return ok;
}

bool TestCandidateProjectionSafety() {
    Audit::Config config;
    config.validate_unverified_candidates = true;
    config.allow_descriptor_absence_misses = true;
    std::string error;
    Audit::Result result;
    const auto run = [&](const Fixture& fixture) {
        return Audit::Audit(fixture.map, Fixture::target, fixture.frames, fixture.camera,
                            config, &result, &error, &fixture.index);
    };
    Fixture missed;
    missed.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    bool ok = Check(run(missed) && TargetEvidence(result, false) == 0 &&
        TargetEvidence(result, true) == 0, "unverified candidates cannot age from descriptor absence");
    Fixture weak;
    weak.AddTarget(false);
    weak.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    for (auto& frame : weak.frames) frame.matched_inliers.matches.resize(19);
    ok &= Check(run(weak) && result.report.frames_supported == 0 &&
        TargetEvidence(result, true) == 0, "candidates cannot rescue insufficient trusted pose support");
    Fixture biased;
    biased.AddTarget(true);
    biased.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    for (auto& frame : biased.frames) {
        frame.matched_inliers.camera_from_map.translation().x() += 0.006f;
        frame.matched_inliers.matches.back().pixel.x() += 3.1f;
        frame.keypoints.back().pt.x += 3.1f;
    }
    ok &= Check(run(biased) && TargetEvidence(result, true) == 0,
        "biased raw candidate matches cannot enter the independent pose or validate themselves");
    Fixture adjacent;
    adjacent.AddTarget(false);
    adjacent.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    for (std::size_t i = 0; i < adjacent.frames.size(); ++i)
        adjacent.frames[i].matched_inliers.frame_index = static_cast<int>(i);
    ok &= Check(run(adjacent) && TargetEvidence(result, true) == 1,
        "adjacent frames supply only one candidate validation observation");
    Fixture duplicate;
    duplicate.AddTarget(false);
    duplicate.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    duplicate.frames.assign(6, duplicate.frames.front());
    ok &= Check(run(duplicate) && TargetEvidence(result, true) == 1 && result.report.duplicate_frames == 5,
        "duplicate archived images cannot supply independent candidate views");
    Fixture ambiguous;
    ambiguous.AddTarget(false);
    VisualFeatureVector features = ambiguous.map.Features();
    features.push_back(features[Fixture::target]);
    ambiguous.map.SetFeatures(std::move(features), &error);
    ambiguous.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    ok &= Check(run(ambiguous) && TargetEvidence(result, true) == 0 &&
        TargetReason(result, Audit::Reason::AMBIGUOUS_LOCAL_ASSOCIATION),
        "one query feature cannot promote two competing candidate identities");
    return ok;
}

std::string ShellQuote(const std::string& value) {
    std::string result = "'";
    for (char c : value) result += c == '\'' ? "'\\''" : std::string(1,c);
    return result + "'";
}

bool TestReplayAuditor(const std::string& replayTool, bool candidatePolicy = false) {
    Fixture fixture;
    if (candidatePolicy) {
        fixture.AddTarget(false);
        fixture.RebuildIndex(Eigen::Vector3f::Zero(), Fixture::target);
    }
    const std::size_t boundary = fixture.index.ReferenceFeatureCount();
    Audit::Config auditConfig;
    auditConfig.allow_descriptor_absence_misses = candidatePolicy;
    auditConfig.validate_unverified_candidates = candidatePolicy;
    VisualFeatureLifecycleConfig lifecycleConfig;
    lifecycleConfig.allow_verified_revalidation = candidatePolicy;
    lifecycleConfig.allow_unverified_candidate_validation = candidatePolicy;
    lifecycleConfig.minimum_trusted_validation_count = candidatePolicy ? 3 : 2;
    const boost::filesystem::path temp = boost::filesystem::temp_directory_path() /
        boost::filesystem::unique_path("dm8-reference-replay-test-%%%%-%%%%");
    boost::filesystem::create_directory(temp);
    const auto path = [&](const char* name) { return (temp/name).string(); };
    const std::string parentPath = path("parent.vmap"), candidatePath = path("candidate.vmap");
    const std::string parentRepo = FeatureMapBeliefAdapter::RepositoryPath(parentPath);
    const std::string candidateRepo = FeatureMapBeliefAdapter::RepositoryPath(candidatePath);
    std::string error;
    FeatureMapBeliefAdapter::Config config;
    config.robot_id = candidatePolicy ? "replay_changed_right_robot" : "replay_changed_left_robot";
    config.enable_view_based_misses = false;
    FeatureMapBeliefAdapter adapter(config);
    bool ok = Check(fixture.map.SaveAtomic(parentPath,fixture.camera,&error) &&
                    fixture.index.SaveAtomic(path("parent.kidx"),&error) &&
                    adapter.Load(parentRepo,fixture.map,&error) &&
                    adapter.Save(parentRepo,fixture.map,&error),
                    "prepare frozen parent map/index/belief for replay auditor");
    PostScanAppearanceUpdate::FrameVector appearanceFrames;
    for (const auto& frame : fixture.frames) appearanceFrames.push_back(frame.matched_inliers);
    PostScanAppearanceUpdate::Result appearance;
    Audit::Result reference;
    VisualFeatureMap candidate = fixture.map;
    FeatureMapBeliefAdapter::Report lifecycle,merge;
    VisualFeatureObservationAssociationVector accepted;
    const auto produceMaintenance = [&](bool jointGeometry) {
        candidate = fixture.map;
        return adapter.Load(parentRepo,fixture.map,&error) &&
                PostScanAppearanceUpdate::Audit(fixture.map,boundary,appearanceFrames,
                    fixture.camera,PostScanAppearanceUpdate::Config(),&appearance,&error) &&
                Audit::Audit(fixture.map,boundary,fixture.frames,fixture.camera,auditConfig,
                    &reference,&error,&fixture.index,&appearance) &&
                adapter.UpdateReferenceEvidence(&candidate,boundary,reference.evidence,
                    lifecycleConfig,&lifecycle,&error) &&
                adapter.UpdateAppearances(&candidate,appearance.observations,appearance.associations,
                    VisualFeatureAppearanceUpdateConfig(),&accepted,&merge,&error,
                    !candidatePolicy || !jointGeometry) &&
                candidate.SaveAtomic(candidatePath,fixture.camera,&error) &&
                fixture.index.SaveAtomic(path("candidate.kidx"),&error) &&
                adapter.Save(candidateRepo,candidate,&error) &&
                Audit::SaveFramesAtomic(path("frames.yml"),fixture.frames,&error) &&
                Audit::SaveReportAtomic(path("reference.csv"),reference,&error);
    };
    ok &= Check(produceMaintenance(false),
                "produce independent maintenance candidate in production evidence order");
    if (candidatePolicy) ok &= Check(candidate.Features()[Fixture::target].globally_verified &&
        candidate.Features()[Fixture::target].trusted_map_validation_count == 3 &&
        reference.report.candidate_features_considered == 1 &&
        reference.report.candidate_matched_evidence == 3 &&
        lifecycle.reference_lifecycle.newly_verified == 1,
        "maintenance stage activates exactly one independently observed inherited candidate");
    if (!ok) { std::cerr << error << '\n'; boost::filesystem::remove_all(temp); return false; }
    {
        std::ofstream settings(path("settings.yml"));
        settings << "%YAML:1.0\nCamera.type: PinHole\nCamera.fx: " << fixture.camera.fx
                 << "\nCamera.fy: " << fixture.camera.fy << "\nCamera.cx: " << fixture.camera.cx
                 << "\nCamera.cy: " << fixture.camera.cy << "\nCamera.width: " << fixture.camera.width
                 << "\nCamera.height: " << fixture.camera.height << '\n';
    }
    const auto writeSummary = [&](bool jointGeometry) {
        std::ofstream summary(path("query.log"));
        // Historical production logs already declare the actual writer ID;
        // they need no new summary field to be replayed correctly.
        summary << "[visual-localization] belief robot_id=" << config.robot_id << '\n'
                << "[visual-localization] query finished: map_update_type="
                << (jointGeometry ? "geometry" : "reference_maintenance");
        if (jointGeometry) summary << " maintenance_stage_map=" << candidatePath;
        if (candidatePolicy) summary << " reference_change_schema_revision=3"
                << " candidate_features_considered=" << reference.report.candidate_features_considered
                << " candidate_matched_evidence=" << reference.report.candidate_matched_evidence
                << " candidate_weak_miss_evidence=" << reference.report.candidate_weak_miss_evidence
                << " candidate_newly_verified=" << lifecycle.reference_lifecycle.newly_verified;
        summary << " reference_change_audit_passed=1 reference_change_evidence=" << lifecycle.valid_observations
                << " reference_change_uncertain=" << lifecycle.reference_lifecycle.became_uncertain
                << " reference_change_obsolete=" << lifecycle.reference_lifecycle.became_obsolete
                << " reference_change_reactivated=" << lifecycle.reference_lifecycle.reactivated
                << " appearance_features_updated=" << merge.appearance_update.features_refreshed
                << " appearance_descriptors_added=" << merge.appearance_update.descriptor_rows_added +
                    merge.appearance_update.descriptor_rows_replaced
                << " appearance_validated_observations=" << appearance.observations.size()
                << " appearance_accepted_observations=" << merge.appearance_update.accepted_observations
                << " appearance_geometry_changes=0 reference_change_failures_to_uncertain=3"
                << " reference_change_failures_to_obsolete=8 reference_change_successes_to_reactivate=2"
                << " reference_change_minimum_frame_gap=5 reference_change_viewpoint_angle_deg=60\n";
    };
    writeSummary(false);
    std::string command = "ROOM_MAPPING_ROBOT_ID=unrelated_replay_environment " + ShellQuote(replayTool);
    for (const auto& option : std::vector<std::pair<const char*,const char*>>{
            {"--parent-map","parent.vmap"},{"--parent-index","parent.kidx"},
            {"--candidate-map","candidate.vmap"},{"--candidate-index","candidate.kidx"},
            {"--frames","frames.yml"},{"--settings","settings.yml"},{"--query-log","query.log"},
            {"--reference-change-audit-report","reference.csv"},{"--output","result.json"}})
        command += " " + std::string(option.first) + " " + ShellQuote(path(option.second));
    command += " > " + ShellQuote(path("replay.log")) + " 2>&1";
    const auto run = [&]() { return std::system(command.c_str()); };
    ok &= Check(run() == 0,
        "standalone auditor recovers distinct nondefault writer IDs from historical logs despite an unrelated environment");
    if (ok) {
        std::ifstream savedLog(path("query.log"));
        std::ostringstream content; content << savedLog.rdbuf();
        const std::string originalLog = content.str();
        const auto writeLog = [&](const std::string& text) {
            std::ofstream log(path("query.log")); log << text;
        };
        // New summaries can redundantly declare the identity, but they must
        // agree with the writer rather than supplying a silent fallback.
        writeLog(originalLog.substr(0,originalLog.size()-1)+
                 " belief_robot_id="+config.robot_id+"\n");
        ok &= Check(run() == 0,"matching summary and writer robot identities replay successfully");
        writeLog(originalLog.substr(0,originalLog.size()-1)+
                 " belief_robot_id=forged_summary_robot\n");
        ok &= Check(run() != 0,"conflicting summary and writer robot identities are rejected");
        writeLog(originalLog.substr(originalLog.find('\n')+1)+
                 "[visual-localization] belief robot_id=\n");
        ok &= Check(run() != 0,"empty writer robot identity cannot use the replay environment or default");
        writeLog(originalLog.substr(originalLog.find('\n')+1));
        ok &= Check(run() != 0,"missing writer robot identity cannot silently default");
        writeLog(originalLog+"[visual-localization] belief robot_id=conflicting_writer_robot\n");
        ok &= Check(run() != 0,"conflicting writer robot declarations are rejected");
        writeLog(originalLog);
        ok &= Check(run() == 0,"restoring the genuine writer identity restores replay acceptance");
    }
    if (candidatePolicy && ok) {
        for (int mutation = 0; mutation < 2; ++mutation) {
            VisualFeatureMap forged;
            auto features = candidate.Features();
            if (mutation == 0) ++features[Fixture::target].trusted_map_validation_count;
            else features[Fixture::target].globally_verified = false;
            ok &= Check(forged.SetFeatures(std::move(features),&error) &&
                forged.SaveAtomic(candidatePath,fixture.camera,&error) && run() != 0,
                "standalone auditor rejects a forged candidate counter or activation flag");
            ok &= Check(candidate.SaveAtomic(candidatePath,fixture.camera,&error),
                "restore candidate map after forged activation");
        }
        Audit::FrameVector missingWitness = fixture.frames;
        for (auto& frame : missingWitness) {
            frame.keypoints.pop_back();
            frame.descriptors = frame.descriptors.rowRange(0,frame.descriptors.rows-1).clone();
        }
        ok &= Check(Audit::SaveFramesAtomic(path("frames.yml"),missingWitness,&error) && run() != 0,
            "standalone auditor rejects activation without archived candidate image measurements");
        ok &= Check(Audit::SaveFramesAtomic(path("frames.yml"),fixture.frames,&error),
            "restore frozen candidate witnesses");
        {
            std::ifstream originalLog(path("query.log"));
            std::ostringstream content; content << originalLog.rdbuf();
            std::string forgedSummary = content.str();
            const auto count = forgedSummary.find("candidate_newly_verified=1");
            forgedSummary.replace(count,std::string("candidate_newly_verified=1").size(),
                                  "candidate_newly_verified=2");
            std::ofstream summary(path("query.log")); summary << forgedSummary;
        }
        ok &= Check(run() != 0,"standalone auditor rejects a forged candidate summary count");
        writeSummary(false);
        ok &= Check(run() == 0,"restoring all candidate evidence recovers exact replay acceptance");
    }
    const auto restore = [&]() { return adapter.Save(candidateRepo,candidate,&error); };
    FeatureMapBeliefAdapter tampered(config);
    ok &= Check(tampered.Load(candidateRepo,candidate,&error),"load candidate before metadata tampering");
    if (ok) {
        auto* belief = const_cast<BeliefMap*>(tampered.Belief());
        ok &= Check(belief->GetMeta("merger.robotbit.0") == config.robot_id+":1",
                    "appearance merge persists the actual nondefault contributor identity");
        belief->SetMeta("merger.robotbit.0","forged_contributor_robot:1");
        ok &= Check(tampered.Save(candidateRepo,candidate,&error) && run() != 0,
                    "integrity-valid but falsified contributor metadata is rejected");
        ok &= Check(restore() && tampered.Load(candidateRepo,candidate,&error),
                    "restore candidate contributor before watermark tampering");
        belief = const_cast<BeliefMap*>(tampered.Belief());
        belief->SetMeta("reference_evidence_21_24","0 1");
        ok &= Check(tampered.Save(candidateRepo,candidate,&error) && run() != 0,
                    "integrity-valid but wrong persistent evidence watermark is rejected");
        ok &= Check(restore() && tampered.Load(candidateRepo,candidate,&error),
                    "restore candidate before voxel tampering");
        belief = const_cast<BeliefMap*>(tampered.Belief());
        belief->DecayAll(0.8f);
        ok &= Check(tampered.Save(candidateRepo,candidate,&error) && run() != 0,
                    "integrity-valid but changed Bayesian voxel state is rejected");
        ok &= Check(restore(),"restore valid candidate repository");
        boost::filesystem::remove_all(candidateRepo);
        ok &= Check(run() != 0,"missing candidate belief cannot be silently reseeded and accepted");
        ok &= Check(restore(),"restore maintenance stage for joint geometry verification");
        // Schema 3 follows production's geometry path: appearance descriptors
        // are refreshed in the stage, while geometry updates the belief once.
        if (candidatePolicy) ok &= Check(produceMaintenance(true),
            "regenerate candidate activation stage with production joint belief policy");
        FeatureMapBeliefAdapter jointAdapter(config);
        VisualFeatureMap joint = candidate;
        VisualFeatureObservationVector geometry;
        for (int view=0;view<3;++view) {
            VisualFeatureObservation observation;
            observation.position=Eigen::Vector3f(10.f,0.f,4.f);
            observation.pixel=Eigen::Vector2f(200.f,200.f);
            observation.descriptor=Descriptor(200);
            observation.source_id=99;
            observation.frame_index=100+5*view;
            observation.timestamp=20.+view;
            observation.has_camera_center=true;
            observation.camera_center=Eigen::Vector3f(.1f*view,0.f,0.f);
            observation.track_id=123;
            geometry.push_back(observation);
        }
        VisualFeatureMapUpdateConfig updateConfig;
        updateConfig.preserve_existing_records=true;
        updateConfig.refine_existing_geometry=false;
        VisualFeatureObservationAssociationVector geometryIds;
        FeatureMapBeliefAdapter::Report geometryReport;
        VisualKeyframeRecordVector jointRecords=fixture.index.Records();
        ok &= Check(jointAdapter.Load(candidateRepo,joint,&error) &&
            jointAdapter.Update(&joint,geometry,updateConfig,&geometryIds,&geometryReport,&error) &&
            joint.Size()==candidate.Size()+1,
            "geometry appends a new point after independently audited maintenance");
        if (joint.Size()==candidate.Size()+1) {
            VisualKeyframeRecord record;
            record.keyframe_id=jointRecords.back().keyframe_id+1;
            record.timestamp=20.; record.camera_center=Eigen::Vector3f::Zero();
            record.feature_indices.push_back(static_cast<uint32_t>(candidate.Size()));
            record.descriptors=joint.Features().back().descriptor.clone();
            jointRecords.push_back(record);
            VisualKeyframeIndex jointIndex;
            ok &= Check(jointIndex.SetRecords(std::move(jointRecords),joint.Size(),&error,
                joint.PrefixFingerprint(joint.Size()),fixture.index.ReferenceFeatureCount()) &&
                joint.SaveAtomic(path("joint.vmap"),fixture.camera,&error) &&
                jointIndex.SaveAtomic(path("joint.kidx"),&error) &&
                jointAdapter.Save(FeatureMapBeliefAdapter::RepositoryPath(path("joint.vmap")),joint,&error),
                "save joint bundle with full new-feature index coverage");
            writeSummary(true);
            const auto redirect=command.find(" > ");
            const std::string jointCommand=command.substr(0,redirect)+" --joint-map "+ShellQuote(path("joint.vmap"))+
                " --joint-index "+ShellQuote(path("joint.kidx"))+command.substr(redirect);
            ok &= Check(std::system(jointCommand.c_str())==0,
                "independent auditor accepts joint geometry with byte-identical maintained prefix and watermarks");
            auto tamperedFeatures=joint.Features();
            ++tamperedFeatures.front().observations;
            ok &= Check(joint.SetFeatures(std::move(tamperedFeatures),&error) &&
                joint.SaveAtomic(path("joint.vmap"),fixture.camera,&error) &&
                jointAdapter.Save(FeatureMapBeliefAdapter::RepositoryPath(path("joint.vmap")),joint,&error) &&
                std::system(jointCommand.c_str())!=0,
                "joint geometry cannot overwrite independently audited old-feature metadata");
        }
    }
    if (!ok) {
        std::ifstream log(path("replay.log"));
        std::cerr << log.rdbuf() << error << '\n';
    }
    boost::filesystem::remove_all(temp);
    return ok;
}

bool TestFrameArchiveAndReport() {
    Fixture fixture;
    fixture.AddTarget(true);
    for (std::size_t i=0;i<fixture.frames.size();++i) {
        auto& frame = fixture.frames[i];
        frame.matched_inliers.camera_from_map.so3() =
            Sophus::SO3f::exp(Eigen::Vector3f(0.013f,-0.017f,0.009f*(i+1)));
        for (auto& match : frame.matched_inliers.matches) {
            match.pixel = fixture.Pixel(frame,fixture.map.Features()[match.feature_index].position);
            frame.keypoints[match.feature_index].pt = cv::Point2f(match.pixel.x(),match.pixel.y());
        }
    }
    for (auto& frame : fixture.frames) frame.matched_inliers.source_id = std::numeric_limits<uint32_t>::max();
    const boost::filesystem::path temp = boost::filesystem::temp_directory_path() /
        boost::filesystem::unique_path("dm8-reference-audit-%%%%-%%%%");
    boost::filesystem::create_directory(temp);
    std::string error;
    bool ok = Check(Audit::SaveFramesAtomic((temp / "frames.yml").string(), fixture.frames, &error),
                    "archive full frozen input frames atomically");
    Audit::FrameVector loaded;
    ok &= Check(Audit::LoadFrames((temp / "frames.yml").string(), &loaded, &error) && loaded.size() == 3,
                "load complete ideal-camera archived frames");
    if (loaded.size() == fixture.frames.size()) for (std::size_t i = 0; i < loaded.size(); ++i) {
        const auto& before = fixture.frames[i]; const auto& after = loaded[i];
        ok &= Check(after.matched_inliers.source_id == std::numeric_limits<uint32_t>::max() &&
                        after.matched_inliers.matches.size() == before.matched_inliers.matches.size() &&
                        after.keypoints.size() == before.keypoints.size() &&
                        cv::norm(after.descriptors, before.descriptors, cv::NORM_HAMMING) == 0 &&
                        (after.matched_inliers.camera_from_map.matrix() - before.matched_inliers.camera_from_map.matrix()).norm() == 0,
                    "archive roundtrip preserves exact descriptor bytes, source identity and pose");
    }
    Audit::Result original, replay;
    ok &= Check(fixture.Run(&original), "original reference audit");
    ok &= Check(Audit::Audit(fixture.map, fixture.map.Size(), loaded, fixture.camera,
        Audit::Config(), &replay, &error, &fixture.index) && original.evidence.size() == replay.evidence.size(),
        "archived input independently reproduces evidence count");
    ok &= Check(Audit::SaveReportAtomic((temp / "original.csv").string(), original, &error) &&
        Audit::SaveReportAtomic((temp / "replay.csv").string(), replay, &error), "save complete per-feature audit rows");
    const auto contents = [](const boost::filesystem::path& path) {
        std::ifstream stream(path.string()); std::ostringstream text; text << stream.rdbuf(); return text.str();
    };
    ok &= Check(contents(temp / "original.csv") == contents(temp / "replay.csv"),
                "structured input roundtrip produces byte-identical deterministic audit report");
    ok &= Check(!Audit::LoadFrames((temp / "original.csv").string(), &loaded, &error) && loaded.empty(),
                "non-archive content cannot be interpreted as evidence");
    boost::filesystem::remove_all(temp);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool ok = true;
    ok &= TestIndependentWeakMissAndUnknown();
    ok &= TestTemporalFrameAndIdentityGates();
    ok &= TestLeaveoutSelfSupportAndCachedPositives();
    ok &= TestConservativeSoftRecoveryAndAmbiguity();
    ok &= TestInheritedCandidateCrossScanActivation();
    ok &= TestCandidateProjectionSafety();
    ok &= TestFrameArchiveAndReport();
    if (argc == 2) {
        ok &= TestReplayAuditor(argv[1]);
        ok &= TestReplayAuditor(argv[1], true);
    }
    return ok ? 0 : 1;
}
