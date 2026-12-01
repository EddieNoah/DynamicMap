#include "TrajectoryScaleCorrection.h"
#include "KeyFrame.h"
#include "KeyFrameDatabase.h"
#include "LocalSlamTrajectoryFinalization.h"
#include "Map.h"

#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <vector>

using namespace ORB_SLAM3;

namespace {

class TestKeyFrame : public KeyFrame {
public:
    TestKeyFrame(unsigned long id, Map* map, KeyFrameDatabase* database,
                 const Sophus::SE3f& world_from_camera) {
        mnId = id;
        mnOriginMapId = map->GetId();
        bImu = false;
        mpCamera = nullptr;
        mpCamera2 = nullptr;
        mpImuPreintegrated = nullptr;
        mpKeyFrameDB = database;
        mImuCalib = IMU::Calib(Sophus::SE3f(), 0.01f, 0.1f, 0.001f, 0.01f);
        UpdateMap(map);
        SetPose(world_from_camera.inverse());
        SetVelocity(Eigen::Vector3f::Zero());
        map->AddKeyFrame(this);
    }

    // Only malformed-chain cases use this. Normal cases below invoke the
    // actual keyframe culling operation, including storing mTcp and erasure.
    void SetParentForCorruptionTest(KeyFrame* parent) { mpParent = parent; }
};

Sophus::SE3f Pose(float x, float y, float z, float angle) {
    return Sophus::SE3f(
        Sophus::SO3f::exp(Eigen::Vector3f(0.2f * angle, -0.3f * angle, angle)),
        Eigen::Vector3f(x, y, z));
}

bool Check(bool condition, const char* message) {
    if(!condition) std::cerr << "FAIL: " << message << '\n';
    return condition;
}

bool Near(const Sophus::SE3f& actual, const Sophus::SE3f& expected) {
    return actual.matrix().allFinite() &&
           (actual.matrix() - expected.matrix()).norm() < 2e-5f;
}

Sophus::SE3f Reconstruct(const Sophus::SE3f& frame_from_reference,
                        KeyFrame* reference) {
    Sophus::SE3f reference_from_world;
    while(reference->isBad()) {
        reference_from_world = reference_from_world * reference->mTcp;
        reference = reference->GetParent();
    }
    return frame_from_reference * reference_from_world * reference->GetPose();
}

Sophus::SE3f TransformCamera(const Sophus::SE3f& camera_from_world,
                            const Sophus::SE3f& new_from_old, float scale) {
    const Sophus::SE3f world_from_camera = camera_from_world.inverse();
    return Sophus::SE3f(
        new_from_old.rotationMatrix() * world_from_camera.rotationMatrix(),
        scale * new_from_old.rotationMatrix() * world_from_camera.translation() +
            new_from_old.translation()).inverse();
}

}  // namespace

int main() {
    bool passed = true;
    KeyFrameDatabase database;
    Map target, foreign;
    // Identity is the Map pointer, not a reused numeric map ID.
    foreign.ChangeId(target.GetId());
    TestKeyFrame root(10, &target, &database, Pose(1, -2, 0.5f, 0.3f));
    TestKeyFrame middle(11, &target, &database, Pose(2, -1, 0.8f, -0.4f));
    TestKeyFrame leaf(12, &target, &database, Pose(3, -0.7f, 1.2f, 0.6f));
    TestKeyFrame sibling(13, &target, &database, Pose(4, 0.5f, 1.0f, -0.2f));
    TestKeyFrame migrated(14, &target, &database, Pose(2, 1, 0.8f, 0.2f));
    TestKeyFrame foreignRoot(20, &foreign, &database, Pose(8, 9, 1, 0.5f));
    TestKeyFrame foreignLeaf(21, &foreign, &database, Pose(8, 10, 2, 0.8f));
    TestKeyFrame orphan(22, &target, &database, Pose(1, 1, 1, 0.1f));
    TestKeyFrame cycleA(23, &target, &database, Pose(2, 1, 1, 0.2f));
    TestKeyFrame cycleB(24, &target, &database, Pose(3, 1, 1, 0.3f));

    middle.ChangeParent(&root);
    leaf.ChangeParent(&middle);
    sibling.ChangeParent(&middle);
    migrated.ChangeParent(&root);
    foreignLeaf.ChangeParent(&foreignRoot);
    orphan.ChangeParent(&root);
    cycleA.ChangeParent(&root);
    cycleB.ChangeParent(&root);
    // Cull the descendants first so their archived parent chain survives
    // when their parent is later culled, as in real trajectory history.
    leaf.SetBadFlag();
    sibling.SetBadFlag();
    middle.SetBadFlag();
    migrated.SetBadFlag();
    foreignLeaf.SetBadFlag();
    orphan.SetBadFlag();
    cycleA.SetBadFlag();
    cycleB.SetBadFlag();
    migrated.UpdateMap(&foreign);  // stale bookkeeping after surviving parent moved
    orphan.SetParentForCorruptionTest(nullptr);
    cycleA.SetParentForCorruptionTest(&cycleB);
    cycleB.SetParentForCorruptionTest(&cycleA);
    passed &= Check(target.KeyFramesInMap() == 1 && leaf.isBad() && middle.isBad(),
                    "Culled keyframes are absent from the active Map");

    std::list<KeyFrame*> references = {
        &leaf, &leaf, &sibling, &middle, &root, &migrated,
        &foreignLeaf, &foreignRoot, &root, nullptr, &orphan, &cycleA};
    std::list<bool> lost(references.size(), false);
    *std::next(lost.begin(), 8) = true;
    std::list<Sophus::SE3f> offsets;
    for(std::size_t i = 0; i < references.size(); ++i)
        offsets.push_back(Pose(0.1f * (i + 1), -0.2f, 0.05f, 0.025f * i));
    const std::vector<Sophus::SE3f> originalOffsets(offsets.begin(), offsets.end());
    std::vector<Sophus::SE3f> originalCameras;
    auto reference = references.begin();
    auto offset = offsets.begin();
    for(int i = 0; i < 8; ++i, ++reference, ++offset)
        originalCameras.push_back(Reconstruct(*offset, *reference));
    const Sophus::SE3f originalMiddle = middle.mTcp;
    const Sophus::SE3f originalLeaf = leaf.mTcp;
    const Sophus::SE3f originalSibling = sibling.mTcp;
    const Sophus::SE3f originalMigrated = migrated.mTcp;
    const Sophus::SE3f originalForeign = foreignLeaf.mTcp;
    const Sophus::SE3f originalOrphan = orphan.mTcp;
    const Sophus::SE3f originalCycleA = cycleA.mTcp;
    const Sophus::SE3f originalCycleB = cycleB.mTcp;
    const uint64_t capturedRevision = target.GetCoordinateRevisionEpoch();

    const Sophus::SE3f worldTransform = Pose(-4, 3, 0.7f, 0.45f);
    const float scale = 0.2f;
    {
        std::unique_lock<std::mutex> lock(target.mMutexMapUpdate);
        target.ApplyScaledRotation(worldTransform, scale, true);
        // Reproduce the former implementation before correcting the chain:
        // surviving KFs and the frame offset scale, but culled mTcp does not.
        Sophus::SE3f legacyOffset = offsets.front();
        legacyOffset.translation() *= scale;
        const Sophus::SE3f legacyCamera = Reconstruct(legacyOffset, &leaf);
        const Sophus::SE3f expectedCamera = TransformCamera(
            originalCameras.front(), worldTransform, scale);
        const float legacyPositionError =
            (legacyCamera.inverse().translation() -
             expectedCamera.inverse().translation()).norm();
        const float legacyRotationError =
            (legacyCamera.rotationMatrix() - expectedCamera.rotationMatrix()).norm();
        passed &= Check(legacyPositionError > 0.5f && legacyRotationError < 1e-5f,
                        "Old frame-only correction corrupts position while rotation stays correct");
        std::cout << "Legacy frame-only correction: position_error="
                  << legacyPositionError << " rotation_error="
                  << legacyRotationError << '\n';
        ScaleTrajectoryHistory(offsets, references, lost, &target, scale);
    }
    reference = references.begin();
    offset = offsets.begin();
    for(int i = 0; i < 8; ++i, ++reference, ++offset) {
        const Sophus::SE3f expected = i < 6
            ? TransformCamera(originalCameras[i], worldTransform, scale)
            : originalCameras[i];
        passed &= Check(Near(Reconstruct(*offset, *reference), expected),
                        "Exported camera follows the exact world similarity");
    }
    for(const auto& pair : std::vector<std::pair<KeyFrame*, Sophus::SE3f>>{
             {&middle, originalMiddle}, {&leaf, originalLeaf},
             {&sibling, originalSibling}, {&migrated, originalMigrated}}) {
        Sophus::SE3f expected = pair.second;
        expected.translation() *= scale;
        passed &= Check(Near(pair.first->mTcp, expected),
                        "Shared culled transforms scale exactly once; rotation stays fixed");
    }
    for(std::size_t i = 6; i < offsets.size(); ++i)
        passed &= Check(Near(*std::next(offsets.begin(), i), originalOffsets[i]),
                        "Foreign, lost and malformed history offsets are untouched");
    passed &= Check(Near(foreignLeaf.mTcp, originalForeign) &&
                    Near(orphan.mTcp, originalOrphan) &&
                    Near(cycleA.mTcp, originalCycleA) &&
                    Near(cycleB.mTcp, originalCycleB),
                    "Foreign and malformed parent chains are untouched");

    // Independent export must resolve an early online pose in the final
    // local SLAM world after its own scale/gravity correction. The frame's
    // capture revision remains diagnostic metadata rather than the geometry
    // revision, and tracking reliability must never improve by exporting.
    LocalSlamTrajectoryRow captured;
    captured.frame_index = 42;
    captured.timestamp = 12.75;
    captured.tracking_state = 2;
    captured.map_id = target.GetId();
    captured.coordinate_revision = capturedRevision;
    captured.pose_valid = true;
    captured.camera_from_local = originalCameras.front();
    FinalizedFramePose finalized;
    finalized.timestamp = captured.timestamp;
    finalized.map_id = target.GetId();
    finalized.coordinate_revision = target.GetCoordinateRevisionEpoch();
    finalized.pose_valid = true;
    finalized.lost = false;
    finalized.camera_from_world = Reconstruct(offsets.front(), &leaf);
    const LocalSlamTrajectoryRow resolved =
        FinalizeLocalSlamTrajectoryRow(captured, &finalized);
    passed &= Check(
        resolved.pose_is_finalized &&
        Near(resolved.camera_from_local,
             TransformCamera(originalCameras.front(), worldTransform, scale)) &&
        resolved.coordinate_revision == finalized.coordinate_revision &&
        resolved.capture_coordinate_revision == capturedRevision &&
        resolved.frame_index == captured.frame_index &&
        resolved.tracking_state == captured.tracking_state,
        "Independent history export follows the final local world without changing frame reliability");

    LocalSlamTrajectoryRow lostCaptured = captured;
    lostCaptured.tracking_state = 3;
    lostCaptured.pose_is_unverified_hold = true;
    finalized.lost = true;
    const LocalSlamTrajectoryRow lostResolved =
        FinalizeLocalSlamTrajectoryRow(lostCaptured, &finalized);
    passed &= Check(
        lostResolved.pose_is_finalized && lostResolved.tracking_state == 3 &&
        lostResolved.pose_is_unverified_hold &&
        Near(lostResolved.camera_from_local, finalized.camera_from_world),
        "Reconstructed geometry keeps lost/hold qualification unchanged");

    LocalSlamTrajectoryRow noPoseCaptured = captured;
    noPoseCaptured.pose_valid = false;
    passed &= Check(
        !FinalizeLocalSlamTrajectoryRow(noPoseCaptured, &finalized).pose_valid,
        "Finalization does not create a pose for an unavailable input frame");
    FinalizedFramePose foreignFinalized = finalized;
    ++foreignFinalized.map_id;
    const LocalSlamTrajectoryRow foreignResolved =
        FinalizeLocalSlamTrajectoryRow(captured, &foreignFinalized);
    passed &= Check(
        !foreignResolved.pose_is_finalized &&
        foreignResolved.coordinate_revision == capturedRevision &&
        Near(foreignResolved.camera_from_local, captured.camera_from_local),
        "A different Atlas map cannot relabel captured geometry as finalized");
    FinalizedFramePose wrongTimeFinalized = finalized;
    wrongTimeFinalized.timestamp += 0.01;
    passed &= Check(
        !FinalizeLocalSlamTrajectoryRow(captured, &wrongTimeFinalized)
             .pose_is_finalized,
        "Missing exact-frame history leaves its captured revision explicit");
    FinalizedFramePose detachedFinalized = finalized;
    detachedFinalized.coordinate_revision =
        std::numeric_limits<uint64_t>::max();
    passed &= Check(
        !FinalizeLocalSlamTrajectoryRow(captured, &detachedFinalized)
             .pose_is_finalized,
        "A detached reference without a final generation cannot claim final coordinates");

    // A later independent similarity must scale the same objects once again.
    // This also catches accidental application of global rotation/translation
    // to the relative parent transforms.
    const Sophus::SE3f inverseTransform(
        worldTransform.rotationMatrix().transpose(),
        -worldTransform.rotationMatrix().transpose() * worldTransform.translation() / scale);
    {
        std::unique_lock<std::mutex> lock(target.mMutexMapUpdate);
        target.ApplyScaledRotation(inverseTransform, 1.0f / scale, true);
        ScaleTrajectoryHistory(offsets, references, lost, &target, 1.0f / scale);
    }
    reference = references.begin();
    offset = offsets.begin();
    for(int i = 0; i < 8; ++i, ++reference, ++offset)
        passed &= Check(Near(Reconstruct(*offset, *reference), originalCameras[i]),
                        "Inverse world similarity restores archived cameras");

    // Reproduce the capture/online-restore mismatch: a culled reference's
    // frozen absolute pose differs from its parent-chain pose after BA.
    // Recording a fresh frame relative to GetPoseInverse() then finalizing
    // through mTcp introduces an artificial multi-metre displacement.
    {
        std::unique_lock<std::mutex> lock(target.mMutexMapUpdate);
        const Sophus::SE3f originalRoot = root.GetPose();
        root.SetPose(Pose(-4.f, 3.f, 0.7f, .4f).inverse());
        const Sophus::SE3f currentCamera = Pose(1.f, -1.f, .8f, -.1f).inverse();
        const Sophus::SE3f legacyCapture = currentCamera * leaf.GetPoseInverse();
        passed &= Check(!Near(Reconstruct(legacyCapture, &leaf), currentCamera),
                        "A frozen culled absolute pose reproduces the historical jump");
        KeyFrame* boundReference = &leaf;
        Sophus::SE3f boundOffset;
        passed &= Check(BindTrajectoryFramePose(boundOffset, boundReference,
                                               &target, currentCamera) &&
                        boundReference == &root &&
                        Near(Reconstruct(boundOffset, boundReference), currentCamera),
                        "Fresh frames bind directly to the surviving KF after BA");
        Sophus::SE3f resolved;
        KeyFrame* surviving = nullptr;
        std::size_t hops = 0;
        passed &= Check(ResolveTrajectoryReferencePose(&leaf, &target, &resolved,
                                                        &surviving, &hops) &&
                        surviving == &root && hops == 2 &&
                        Near(legacyCapture * resolved, Reconstruct(legacyCapture, &leaf)),
                        "Online restoration and final export resolve identical parent chains");
        KeyFrame* badReference = &foreignLeaf;
        const Sophus::SE3f before = boundOffset;
        passed &= Check(!BindTrajectoryFramePose(boundOffset, badReference,
                                                &target, currentCamera) &&
                        badReference == &foreignLeaf && Near(boundOffset, before),
                        "Failed rebinding preserves both reference and offset");
        root.SetPose(originalRoot);
    }

    const std::vector<Sophus::SE3f> beforeInvalid(offsets.begin(), offsets.end());
    for(float invalidScale : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN()})
        ScaleTrajectoryHistory(offsets, references, lost, &target, invalidScale);
    for(std::size_t i = 0; i < offsets.size(); ++i)
        passed &= Check(Near(*std::next(offsets.begin(), i), beforeInvalid[i]),
                        "Invalid scale cannot corrupt archived offsets");

    // A window correction must survive the normal final-export fallback,
    // including culled references. Repeated writes are absolute refreshes,
    // not an extra correction each time.
    const Sophus::SE3f optimizedCamera = Pose(-2, 4, .8f, -.2f).inverse();
    const Sophus::SE3f unchangedMiddle = middle.mTcp;
    const Sophus::SE3f unchangedLeaf = leaf.mTcp;
    std::list<KeyFrame*> correctedReferences{&root, &leaf, &leaf, &migrated};
    std::list<Sophus::SE3f> correctedOffsets(
        correctedReferences.size(), Pose(.1f, -.2f, .3f, .1f));
    std::list<bool> correctedLost(correctedReferences.size(), false);
    {
        std::unique_lock<std::mutex> lock(target.mMutexMapUpdate);
        auto correctedReference = correctedReferences.begin();
        for(auto& correctedOffset : correctedOffsets) {
            passed &= Check(UpdateTrajectoryFrameOffset(
                correctedOffset, *correctedReference, &target, optimizedCamera),
                "Window correction resolves live and culled references");
            const Sophus::SE3f firstRefresh = correctedOffset;
            passed &= Check(UpdateTrajectoryFrameOffset(
                correctedOffset, *correctedReference, &target, optimizedCamera) &&
                Near(correctedOffset, firstRefresh) &&
                Near(Reconstruct(correctedOffset, *correctedReference), optimizedCamera),
                "History refresh is idempotent and export retains the window pose");
            ++correctedReference;
        }
        passed &= Check(Near(middle.mTcp, unchangedMiddle) &&
                        Near(leaf.mTcp, unchangedLeaf),
                        "Refreshing shared culled references leaves parent offsets unchanged");
        for(KeyFrame* invalidReference : std::vector<KeyFrame*>{
                &foreignRoot, &foreignLeaf, &cycleA, &orphan, nullptr}) {
            Sophus::SE3f preservedOffset = Pose(.1f, -.2f, .3f, .1f);
            const Sophus::SE3f original = preservedOffset;
            passed &= Check(!UpdateTrajectoryFrameOffset(preservedOffset,
                invalidReference, &target, optimizedCamera) &&
                Near(preservedOffset, original),
                "Foreign and malformed history reject without partial changes");
        }
        Sophus::SE3f invalidPose = optimizedCamera;
        invalidPose.translation().x() = std::numeric_limits<float>::quiet_NaN();
        Sophus::SE3f preservedOffset;
        passed &= Check(!UpdateTrajectoryFrameOffset(preservedOffset, &root,
                                                    &target, invalidPose) &&
                        Near(preservedOffset, Sophus::SE3f()),
                        "Nonfinite optimized pose cannot alter history");
        target.ApplyScaledRotation(Sophus::SE3f(), 2.f, true);
        ScaleTrajectoryHistory(correctedOffsets, correctedReferences,
                               correctedLost, &target, 2.f);
        correctedReference = correctedReferences.begin();
        for(const auto& correctedOffset : correctedOffsets)
            passed &= Check(Near(Reconstruct(correctedOffset, *correctedReference++),
                TransformCamera(optimizedCamera, Sophus::SE3f(), 2.f)),
                "A later world scale consistently transforms refreshed history");
        target.ApplyScaledRotation(Sophus::SE3f(), .5f, true);
        ScaleTrajectoryHistory(correctedOffsets, correctedReferences,
                               correctedLost, &target, .5f);
        correctedReference = correctedReferences.begin();
        for(const auto& correctedOffset : correctedOffsets)
            passed &= Check(Near(Reconstruct(correctedOffset, *correctedReference++),
                                 optimizedCamera),
                "Inverse world scale restores the accepted window correction");
    }

    target.EraseKeyFrame(&root);
    foreign.EraseKeyFrame(&foreignRoot);
    if(passed) std::cout << "Trajectory scale correction tests passed\n";
    return passed ? 0 : 1;
}
