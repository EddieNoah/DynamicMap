#include "SlamCoordinateReset.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

bool Check(bool condition, const std::string& message) {
    if (!condition) std::cerr << "FAIL: " << message << std::endl;
    return condition;
}

}  // namespace

int main() {
    using ORB_SLAM3::SlamCoordinateResetCause;
    using ORB_SLAM3::SlamCoordinateResetState;

    bool ok = true;

    // A new local revision may first see successful scene matches while
    // Tracker is still RECENTLY_LOST. Requiring OK here prevents the first
    // relative pair from ever being formed, and therefore prevents recovery.
    ok &= Check(ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    true, 3, true, false, true, true),
                "finite inertial prediction can seed recovery after an anchor reset");
    ok &= Check(!ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    true, 3, true, true, true, true),
                "an unverified pose hold cannot seed a relative anchor");
    ok &= Check(!ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    true, 3, true, false, false, true),
                "uninitialized IMU prediction cannot seed a relative anchor");
    ok &= Check(!ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    true, 3, true, false, true, false),
                "invalid inertial state cannot seed a relative anchor");
    ok &= Check(!ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    true, 3, false, false, true, true),
                "missing local pose cannot seed a relative anchor");
    ok &= Check(!ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    false, 3, true, false, true, true),
                "prediction anchoring is limited to independent coordinates");
    ok &= Check(!ORB_SLAM3::SlamRelativeAnchorCanUsePrediction(
                    true, 4, true, false, true, true),
                "fully lost Tracker cannot seed an anchor from a stale pose");

    SlamCoordinateResetState clean;
    ok &= Check(!clean.ResetBridge(), "clean frame keeps the bridge");
    ok &= Check(!clean.InvalidateAtlasReference(),
                "clean frame keeps the installed Atlas relationship");
    ok &= Check(std::string(clean.PrimaryReason()) == "none",
                "clean frame reports no reset reason");

    SlamCoordinateResetState poseJump;
    poseJump.Observe(SlamCoordinateResetCause::POSE_JUMP);
    ok &= Check(poseJump.ResetBridge(),
                "one-frame pose jump resets short-term propagation");
    ok &= Check(!poseJump.InvalidateAtlasReference(),
                "one-frame pose jump keeps the installed Atlas relationship");
    ok &= Check(ORB_SLAM3::SlamAtlasPoseIsInReferenceFrame(
                    true, true, true),
                "a bridge-only reset keeps Atlas poses in the reference frame");
    ok &= Check(std::string(poseJump.PrimaryReason()) == "slam_pose_jump",
                "pose jump keeps its report label");
    ok &= Check(poseJump.Observed(SlamCoordinateResetCause::POSE_JUMP),
                "pose jump remains queryable after aggregation");
    ok &= Check(!poseJump.Observed(SlamCoordinateResetCause::MAP_CHANGED),
                "unobserved map change is not reported");
    ok &= Check(
        !ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            poseJump, true, true, true, 4, 7, 4, 7),
        "independent relative anchor survives a pose jump in the same map revision");
    ok &= Check(
        ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            poseJump, false, true, true, 4, 7, 4, 7),
        "legacy coordinates still clear the anchor on a pose jump");
    ok &= Check(
        ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            poseJump, true, true, true, 4, 7, 5, 7),
        "relative anchor is cleared when the active map changes");
    ok &= Check(
        ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            poseJump, true, true, true, 4, 7, 4, 8),
        "relative anchor is cleared when the coordinate revision changes");
    ok &= Check(
        !ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            clean, true, true, true, 4, 7, 4, 7),
        "short tracking loss without a coordinate reset keeps the anchor");
    ok &= Check(
        ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            clean, true, true, true, 4, 7, 4, 8),
        "map/revision mismatch clears a stale anchor even without a reset event");
    ok &= Check(
        ORB_SLAM3::SlamRelativeMapConstraintExplainsPoseJump(true, true, true),
        "an accepted and applied independent relative factor explains its correction step");
    ok &= Check(
        !ORB_SLAM3::SlamRelativeMapConstraintExplainsPoseJump(true, true, false),
        "an unapplied relative factor cannot suppress pose-jump detection");
    ok &= Check(
        !ORB_SLAM3::SlamRelativeMapConstraintExplainsPoseJump(false, true, true),
        "relative-factor pose-jump suppression is limited to independent mode");
    ok &= Check(ORB_SLAM3::SlamCoordinateResetPreservesPoseContinuity(
                    SlamCoordinateResetCause::POSE_JUMP),
                "pose jump can restart relative propagation continuously");
    ok &= Check(ORB_SLAM3::SlamCoordinateResetPreservesPoseContinuity(
                    SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED),
                "same-map coordinate revision can preserve output continuity");
    ok &= Check(ORB_SLAM3::SlamCoordinateResetPreservesPoseContinuity(
                    SlamCoordinateResetCause::IMU_BA2_COMPLETED),
                "inertial BA correction can preserve output continuity");
    ok &= Check(!ORB_SLAM3::SlamCoordinateResetPreservesPoseContinuity(
                    SlamCoordinateResetCause::MAP_CHANGED),
                "a new map cannot inherit the old relative-motion chain");
    ok &= Check(!ORB_SLAM3::SlamCoordinateResetPreservesPoseContinuity(
                    SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED),
                "map reinitialization cannot inherit the old chain");

    SlamCoordinateResetState visualRecovery;
    visualRecovery.Observe(SlamCoordinateResetCause::VISUAL_RECOVERY);
    ok &= Check(visualRecovery.ResetBridge(),
                "visual recovery resets short-term propagation");
    ok &= Check(!visualRecovery.InvalidateAtlasReference(),
                "visual recovery alone keeps the installed Atlas relationship");
    ok &= Check(!ORB_SLAM3::SlamAtlasPoseIsInReferenceFrame(
                    false, true, true),
                "an invalidated Atlas relationship cannot produce map poses");
    ok &= Check(!ORB_SLAM3::SlamAtlasPoseIsInReferenceFrame(
                    true, false, true),
                "a different active map cannot reuse the installed relation");

    const std::vector<SlamCoordinateResetCause> coordinateChanges = {
        SlamCoordinateResetCause::SNAPSHOT_MISSING,
        SlamCoordinateResetCause::MAP_CHANGED,
        SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED,
        SlamCoordinateResetCause::INITIAL_KEYFRAME_CHANGED,
        SlamCoordinateResetCause::METRIC_SCALE_LOST,
        SlamCoordinateResetCause::IMU_BA2_COMPLETED,
        SlamCoordinateResetCause::SNAPSHOT_INVALIDATED
    };
    for (const SlamCoordinateResetCause cause : coordinateChanges) {
        SlamCoordinateResetState state;
        state.Observe(cause);
        ok &= Check(state.ResetBridge(),
                    "coordinate change resets the short-term bridge");
        ok &= Check(state.InvalidateAtlasReference(),
                    "coordinate change invalidates the Atlas relationship");
        ok &= Check(
            ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
                state, true, true, true, 4, 7, 4, 7),
            "coordinate-invalidating events clear independent relative anchors");
    }

    SlamCoordinateResetState poseJumpAndVisualRecovery;
    poseJumpAndVisualRecovery.Observe(SlamCoordinateResetCause::POSE_JUMP);
    poseJumpAndVisualRecovery.Observe(
        SlamCoordinateResetCause::VISUAL_RECOVERY);
    ok &= Check(
        ORB_SLAM3::SlamRelativeAnchorShouldBeCleared(
            poseJumpAndVisualRecovery, true, true, true, 4, 7, 4, 7),
        "a recovery event combined with a pose jump clears the old anchor");

    SlamCoordinateResetState combined;
    combined.Observe(SlamCoordinateResetCause::POSE_JUMP);
    combined.Observe(SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED);
    ok &= Check(combined.InvalidateAtlasReference(),
                "later coordinate change cannot be hidden by an earlier jump");
    ok &= Check(combined.PrimaryCause() == SlamCoordinateResetCause::POSE_JUMP &&
                    combined.InvalidateAtlasReference(),
                "a pose jump followed by a map-coordinate change is not a "
                "continuity-only event");
    ok &= Check(combined.PrimaryCause() == SlamCoordinateResetCause::POSE_JUMP,
                "the first reset cause remains the reported reason");
    ok &= Check(combined.Observed(SlamCoordinateResetCause::POSE_JUMP) &&
                    combined.Observed(
                        SlamCoordinateResetCause::COORDINATE_REVISION_CHANGED),
                "aggregation retains every observed reset cause");
    ok &= Check(
        ORB_SLAM3::SlamInstalledAtlasCorrectionPreservesReference(
            combined, true),
        "same-Atlas pose and coordinate corrections preserve the installed "
        "reference frame");
    ok &= Check(
        !ORB_SLAM3::SlamInstalledAtlasCorrectionPreservesReference(
            combined, false),
        "an uninstalled or different Atlas cannot preserve the relationship");

    SlamCoordinateResetState coordinateChangeFirst;
    coordinateChangeFirst.Observe(SlamCoordinateResetCause::MAP_CHANGED);
    coordinateChangeFirst.Observe(SlamCoordinateResetCause::POSE_JUMP);
    ok &= Check(coordinateChangeFirst.InvalidateAtlasReference(),
                "later pose jump cannot weaken a coordinate reset");
    ok &= Check(coordinateChangeFirst.PrimaryCause() ==
                    SlamCoordinateResetCause::MAP_CHANGED,
                "the first coordinate reset remains the reported reason");
    ok &= Check(
        !ORB_SLAM3::SlamInstalledAtlasCorrectionPreservesReference(
            coordinateChangeFirst, true),
        "a map change still invalidates an installed relationship");

    SlamCoordinateResetState ba2Correction;
    ba2Correction.Observe(SlamCoordinateResetCause::POSE_JUMP);
    ba2Correction.Observe(SlamCoordinateResetCause::IMU_BA2_COMPLETED);
    ok &= Check(
        !ORB_SLAM3::SlamInstalledAtlasCorrectionPreservesReference(
            ba2Correction, true),
        "VIBA2 rescaling still invalidates an installed relationship");

    return ok ? 0 : 1;
}
