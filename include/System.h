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


#ifndef SYSTEM_H
#define SYSTEM_H


#include<unistd.h>
#include<stdio.h>
#include<stdlib.h>
#include<limits>
#include<string>
#include<thread>
#include<memory>
#include<Eigen/StdVector>
#include<opencv2/core/core.hpp>

namespace ORB_SLAM3 { struct MonocularFrameFeatures; }

#include "Tracking.h"
#include "FrameDrawer.h"
#include "MapDrawer.h"
#include "Atlas.h"
#include "LocalMapping.h"
#include "LoopClosing.h"
#include "KeyFrameDatabase.h"
#include "ORBVocabulary.h"
#include "Viewer.h"
#include "ImuTypes.h"
#include "Settings.h"
#include "GlobalPosePrior.h"
#include "RelativeMapConstraint.h"
#include "MapVioBackend.h"
#include "FixedScaleImuInitializer.h"


namespace ORB_SLAM3
{

class Verbose
{
public:
    enum eLevel
    {
        VERBOSITY_QUIET=0,
        VERBOSITY_NORMAL=1,
        VERBOSITY_VERBOSE=2,
        VERBOSITY_VERY_VERBOSE=3,
        VERBOSITY_DEBUG=4
    };

    static eLevel th;

public:
    static void PrintMess(std::string str, eLevel lev)
    {
        if(lev <= th)
            cout << str << endl;
    }

    static void SetTh(eLevel _th)
    {
        th = _th;
    }
};

class Viewer;
class FrameDrawer;
class MapDrawer;
class Atlas;
class Tracking;
class LocalMapping;
class LoopClosing;
class Settings;

// ORB-SLAM stores every tracked frame relative to a reference keyframe so
// bundle adjustment can revise the absolute trajectory later.  This is the
// resolved form after applying the reference keyframe's latest pose.
struct FinalizedFramePose
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    double timestamp = -1.0;
    Sophus::SE3f camera_from_world = Sophus::SE3f();
    unsigned long map_id = std::numeric_limits<unsigned long>::max();
    uint64_t coordinate_revision = std::numeric_limits<uint64_t>::max();
    uint64_t reference_keyframe_id = std::numeric_limits<uint64_t>::max();
    uint64_t resolved_reference_keyframe_id = std::numeric_limits<uint64_t>::max();
    std::size_t reference_parent_hops = 0;
    float frame_reference_translation_m = std::numeric_limits<float>::quiet_NaN();
    // Geometry validity is separate from tracking reliability so a local
    // trajectory can follow a backend coordinate change without promoting a
    // lost/held frame to a reliable pose.
    bool pose_valid = false;
    bool lost = true;
};

using FinalizedFramePoseVector = std::vector<
    FinalizedFramePose, Eigen::aligned_allocator<FinalizedFramePose>>;

// ORB observations prepared by Tracking for one monocular input. The same
// packet can be used by the visual localizer and then passed to TrackMonocular
// so their feature rows have identical identities, including during the
// 5x-feature monocular initialization phase.
struct MonocularFrameFeatures
{
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    double timestamp = std::numeric_limits<double>::quiet_NaN();
    int image_width = 0;
    int image_height = 0;
    bool uses_initial_extractor = false;
    bool valid = false;
};

// Value-only copy of the geometry attached to one tracked image feature.
// Keeping this data outside MapPoint/KeyFrame objects lets a caller process a
// frame without dereferencing map objects that background optimization may
// change concurrently.
struct TrackedLandmarkSnapshot
{
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool present = false;
    bool valid = false;
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    uint64_t id = std::numeric_limits<uint64_t>::max();
    int observations = 0;
    std::vector<Eigen::Vector3f,
                Eigen::aligned_allocator<Eigen::Vector3f>> camera_centers;
    std::vector<uint64_t> camera_group_ids;
};

using TrackedLandmarkSnapshotVector = std::vector<
    TrackedLandmarkSnapshot,
    Eigen::aligned_allocator<TrackedLandmarkSnapshot>>;

// One publication unit for Track*(). All fields are captured while the
// active map's update mutex is held and are then copied under mMutexState.
struct TrackingFrameSnapshot
{
    unsigned long frame_id = std::numeric_limits<unsigned long>::max();
    uint64_t last_keyframe_id = std::numeric_limits<uint64_t>::max();
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool valid = false;
    bool pose_valid = false;
    // True when Tracking had no accepted measurement/prediction and copied
    // the previous finite local pose solely to keep the trajectory continuous.
    bool pose_is_unverified_hold = false;
    Sophus::SE3f camera_from_local = Sophus::SE3f();
    int tracking_state = 0;
    uint64_t visual_recovery_epoch = 0;
    Map* map = nullptr;  // identity only; callers must not dereference it
    unsigned long map_id = std::numeric_limits<unsigned long>::max();
    uint64_t coordinate_revision = 0;
    unsigned long initial_keyframe_id =
        std::numeric_limits<unsigned long>::max();
    bool map_has_keyframes = false;
    bool imu_initialized = false;
    bool imu_ba1 = false;
    bool imu_ba2 = false;
    bool external_world_installed = false;
    // Gravity is usable for inertial propagation only when imu_initialized.
    Eigen::Vector3f gravity_world = Eigen::Vector3f(0.0f, 0.0f, -IMU::GRAVITY_VALUE);
    // Value copies used by the exploration-submap sidecar.  These are
    // captured while the map update lock is held; callers never retain a
    // Frame pointer or an IMU object owned by Tracking.
    Eigen::Vector3f velocity = Eigen::Vector3f::Zero();
    IMU::Bias imu_bias;
    bool velocity_valid = false;
    bool imu_bias_valid = false;
    // Exact raw preintegration from the previous tracked frame to this one.
    // This is a value copy so an external backend never observes a tracker
    // object while Tracking or a worker thread is mutating it.
    std::shared_ptr<IMU::Preintegrated> imu_from_previous;
    // Current Tracker coordinate ownership.  This remains true for ordinary
    // propagated frames after the last direct map match, provided the Atlas
    // map and coordinate revision did not change.
    bool persistent_map_pose_valid = false;
    unsigned long persistent_map_id =
        std::numeric_limits<unsigned long>::max();
    uint64_t persistent_map_revision =
        std::numeric_limits<uint64_t>::max();
    // Per-frame acknowledgement for an externally queued absolute pose.
    // "consumed" means Tracking dequeued the measurement, "accepted" means
    // its map/revision binding matched the active Atlas, and "optimized"
    // means the measurement was actually submitted to a pose optimizer.
    // "applied" additionally requires that the prior-supported result was
    // retained as the final tracked pose for this frame.
    bool global_pose_prior_consumed = false;
    bool global_pose_prior_accepted = false;
    bool global_pose_prior_optimized = false;
    bool global_pose_prior_applied = false;
    bool global_pose_prior_delta_tested = false;
    bool global_pose_prior_delta_within_limit = false;
    double global_pose_prior_translation_delta_m =
        std::numeric_limits<double>::quiet_NaN();
    double global_pose_prior_rotation_delta_rad =
        std::numeric_limits<double>::quiet_NaN();
    long long global_pose_prior_frame_id = -1;
    // Per-frame acknowledgement for local relative map constraints. These
    // flags never imply ownership of the persistent-map coordinate frame.
    bool relative_map_constraint_consumed = false;
    bool relative_map_constraint_accepted = false;
    bool relative_map_constraint_optimized = false;
    bool relative_map_constraint_applied = false;
    // Explicit fallback diagnostics. These flags are separate from
    // relative_map_constraint_* because ordinary local-map optimization can
    // set those acknowledgements without entering the recovery branch.
    bool relative_map_constraint_recovery_attempted = false;
    bool relative_map_constraint_recovery_applied = false;
    double relative_map_constraint_translation_residual_before_m =
        std::numeric_limits<double>::quiet_NaN();
    double relative_map_constraint_translation_residual_after_m =
        std::numeric_limits<double>::quiet_NaN();
    double relative_map_constraint_rotation_residual_before_rad =
        std::numeric_limits<double>::quiet_NaN();
    double relative_map_constraint_rotation_residual_after_rad =
        std::numeric_limits<double>::quiet_NaN();
    long long relative_map_constraint_previous_frame_id = -1;
    long long relative_map_constraint_current_frame_id = -1;
    GlobalMapOptimizationStats global_map_optimization;
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    TrackedLandmarkSnapshotVector landmarks;
};

class System
{
public:
    // Input sensor
    enum eSensor{
        MONOCULAR=0,
        STEREO=1,
        RGBD=2,
        IMU_MONOCULAR=3,
        IMU_STEREO=4,
        IMU_RGBD=5,
    };

    // File type
    enum FileType{
        TEXT_FILE=0,
        BINARY_FILE=1,
    };
     Map* GetCurrentMap();
     std::vector<Map*> GetAllMaps();

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    // Initialize the SLAM system. It launches the Local Mapping, Loop Closing and Viewer threads.
    System(const string &strVocFile, const string &strSettingsFile, const eSensor sensor, const bool bUseViewer = true, const int initFr = 0, const string &strSequence = std::string(), const string &strAtlasLoadFile = std::string());

    // Proccess the given stereo frame. Images must be synchronized and rectified.
    // Input images: RGB (CV_8UC3) or grayscale (CV_8U). RGB is converted to grayscale.
    // Returns the camera pose (empty if tracking fails).
    Sophus::SE3f TrackStereo(const cv::Mat &imLeft, const cv::Mat &imRight, const double &timestamp, const vector<IMU::Point>& vImuMeas = vector<IMU::Point>(), string filename="");

    // Process the given rgbd frame. Depthmap must be registered to the RGB frame.
    // Input image: RGB (CV_8UC3) or grayscale (CV_8U). RGB is converted to grayscale.
    // Input depthmap: Float (CV_32F).
    // Returns the camera pose (empty if tracking fails).
    Sophus::SE3f TrackRGBD(const cv::Mat &im, const cv::Mat &depthmap, const double &timestamp, const vector<IMU::Point>& vImuMeas = vector<IMU::Point>(), string filename="");

    // Proccess the given monocular frame and optionally imu data
    // Input images: RGB (CV_8UC3) or grayscale (CV_8U). RGB is converted to grayscale.
    // Returns the camera pose (empty if tracking fails).
    Sophus::SE3f TrackMonocular(const cv::Mat &im, const double &timestamp, const vector<IMU::Point>& vImuMeas = vector<IMU::Point>(), string filename="", const MonocularFrameFeatures* preparedFeatures = nullptr);

    // Extract with the same ORB extractor that the next monocular tracking
    // call would use. Pass the returned packet to TrackMonocular immediately.
    bool PrepareMonocularFeatures(const cv::Mat& im, const double& timestamp,
                                  MonocularFrameFeatures* output);

    // Queue one absolute camera-pose measurement for the next input frame.
    // The pose must be Tcw in the active SLAM world.  Tracking consumes it
    // once; map/revision bindings are checked at consumption time.
    bool SetGlobalPosePrior(const GlobalPosePrior& prior);
    void ClearGlobalPosePrior();
    bool ConsumeGlobalPosePrior(GlobalPosePrior* prior);

    // Preserve Tracker's local Atlas and finite local trajectory through
    // prolonged loss. Held poses remain provisional and are not map evidence.
    void SetKeepLocalTrackAfterLoss(bool enabled);

    // Queue relative camera-motion constraints generated by two accepted
    // prior-map observations.  Unlike GlobalPosePrior, this API carries no
    // absolute pose and therefore never binds the tracker to map coordinates.
    // Constraints are consumed by Tracking at the next frame boundary.
    bool QueueRelativeMapConstraint(const RelativeMapConstraint& constraint);
    void ClearRelativeMapConstraints();
    bool ConsumeRelativeMapConstraint(RelativeMapConstraint* constraint);

    // Trusted raw map pixels join Tracker's VI window through one shared
    // metric SE(3) relation. Pose-only input retains the relative ablation.
    bool QueueMapRelativeObservation(const MapVioBackend::MapAnchor& observation,
                                     uint64_t source_generation);
    bool GetOnlineMapVioSnapshot(MapVioBackend::Result* output,
                                bool include_history = true) const;
    bool FlushOnlineMapVio(std::string* error = nullptr);
    // After Shutdown: propagate stored map reprojections through full native
    // RGB+IMU BA before final trajectory and whole-scan map export.
    bool OptimizeFinalMapReprojections(int iterations = 10, std::string* error = nullptr);
    bool PopCompletedOnlineMapVioSnapshot(MapVioBackend::Result* output);


    // This stops local mapping thread (map building) and performs only camera tracking.
    void ActivateLocalizationMode();
    // This resumes local mapping thread and performs SLAM again.
    void DeactivateLocalizationMode();

    // Returns true if there have been a big map change (loop closure, global BA)
    // since last call to this function
    bool MapChanged();

    // Reset the system (clear Atlas or the active map)
    void Reset();
    void ResetActiveMap();

    // All threads will be requested to finish.
    // It waits until all threads have finished.
    // This function must be called before saving the trajectory.
    void Shutdown();
    bool isShutDown();

    // Save the current Atlas to an explicit path.  The .osa suffix is added
    // when the caller supplies a prefix, matching System.LoadAtlasFromFile.
    // This is useful for keeping a complete prior Atlas (keyframes,
    // observations and BoW data) alongside the lightweight visual map.
    bool SaveAtlasToFile(const string &path);

    // Save camera trajectory in the TUM RGB-D dataset format.
    // Only for stereo and RGB-D. This method does not work for monocular.
    // Call first Shutdown()
    // See format details at: http://vision.in.tum.de/data/datasets/rgbd-dataset
    void SaveTrajectoryTUM(const string &filename,
                           bool normalizeToFirstKeyframe = true);

    // Save keyframe poses in the TUM RGB-D dataset format.
    // This method works for all sensor input.
    // Call first Shutdown()
    // See format details at: http://vision.in.tum.de/data/datasets/rgbd-dataset
    void SaveKeyFrameTrajectoryTUM(const string &filename);

    void SaveTrajectoryEuRoC(const string &filename);
    void SaveKeyFrameTrajectoryEuRoC(const string &filename);

    void SaveTrajectoryEuRoC(const string &filename, Map* pMap);
    void SaveKeyFrameTrajectoryEuRoC(const string &filename, Map* pMap);

    // Save data used for initialization debug
    void SaveDebugData(const int &iniIdx);

    // Save camera trajectory in the KITTI dataset format.
    // Only for stereo and RGB-D. This method does not work for monocular.
    // Call first Shutdown()
    // See format details at: http://www.cvlibs.net/datasets/kitti/eval_odometry.php
    void SaveTrajectoryKITTI(const string &filename);

    // TODO: Save/Load functions
    // SaveMap(const string &filename);
    // LoadMap(const string &filename);

    // Information from most recent processed frame
    // You can call this right after TrackMonocular (or stereo or RGBD)
    int GetTrackingState();
    // Increments whenever Tracking accepts a visual recovery or
    // relocalization pose. Read this immediately after Track*().
    uint64_t GetVisualRecoveryEpoch();
    // Value copy of the calibration used by the live inertial tracker.  The
    // copy lets external backends build private preintegrations without
    // touching Tracking-owned state.
    IMU::Calib GetImuCalibration() const;
    GeometricCamera* GetTrackingCamera() const;
    std::vector<MapPoint*> GetTrackedMapPoints();
    std::vector<cv::KeyPoint> GetTrackedKeyPointsUn();
    cv::Mat GetTrackedDescriptors();
    TrackingFrameSnapshot GetTrackingFrameSnapshot();
    // Rechecks the map identity and coordinate generation while taking the
    // same map-update mutex used by optimizers. On success ownership of that
    // mutex is returned to the caller, which keeps all coordinate-dependent
    // work in the same revision.
    bool LockTrackingFrameSnapshotIfCurrent(
        const TrackingFrameSnapshot& snapshot,
        std::unique_lock<std::mutex>* map_lock);

    // Atomically install a world-coordinate similarity on the active Atlas
    // and the Tracking state.  The transform maps the current SLAM world into
    // the persistent reference-map frame: x_new = s R x_old + t.
    // When an expected map identity/revision is supplied, returns false if
    // the active map changed while the operation was being prepared.  This
    // prevents a bridge estimated from one snapshot from moving a newer map
    // generation.
    bool ApplyGlobalMapTransform(const Sophus::SE3f& map_from_local,
                                 float scale = 1.0f,
                                 Map* expected_map = nullptr,
                                 unsigned long expected_map_id =
                                     std::numeric_limits<unsigned long>::max(),
                                 uint64_t expected_coordinate_revision =
                                     std::numeric_limits<uint64_t>::max(),
                                 bool loop_closing_already_paused = false,
                                 bool local_mapping_already_paused = false,
                                 bool reinitialize_inertial = false);

    // Call between Track* invocations, without a held snapshot/map lock.
    // Park backend workers, solve at fixed visual scale, and atomically
    // install audited inertial states while preserving camera/map geometry.
    bool TryInitializeFixedScaleIMU(
        Map* expected_map, unsigned long expected_map_id,
        uint64_t expected_coordinate_revision,
        FixedScaleImuInitializer::Report* report = nullptr,
        std::string* error = nullptr,
        // Populated only after the candidate is committed successfully. On
        // failure this output is reset to an empty Result. Kept last so the
        // existing report/error call sites remain source-compatible.
        FixedScaleImuInitializer::Result* initialized_state = nullptr);

    // A lost, unanchored local map can be retained in Atlas while a new
    // empty segment waits for independently verified prior-map observations.
    // Call between input frames; this does not move/clear the old map.
    bool StartVisualMetricRecoveryMap(
        Map* expected_map, unsigned long expected_map_id,
        uint64_t expected_coordinate_revision);

    // The explicit visual-metric installation can change scale and tilt only
    // with an exact map identity/revision binding, and invalidates IMU state
    // for a fresh fixed-world initialization. Ordinary calls retain their
    // conservative gravity/scale policy. This validates request structure;
    // ApplyGlobalMapTransform checks live identity again under the map lock.
    static bool IsGlobalMapTransformRequestValid(
        const Sophus::SE3f& map_from_local, float scale,
        bool inertial_sensor, bool reinitialize_inertial,
        const Map* expected_map, unsigned long expected_map_id,
        uint64_t expected_coordinate_revision);

    // Conservative compatibility policy for ordinary handoffs. Arbitrary
    // visual-world scale/tilt requires the explicit inertial-reset path;
    // runtime inertial factors themselves use each Map's gravity vector.
    static bool IsGravityCompatibleMapTransform(
        const Sophus::SE3f& map_from_local,
        float maximum_tilt_deg = 5.0f);

    // Wait until LocalMapping has consumed its input queue and completed the
    // current keyframe. Call this after the final input frame and before
    // Shutdown when final map coordinates will be used by an offline update.
    bool WaitForLocalMappingIdle(int timeoutMs,
                                 int* remainingKeyframes = nullptr);

    // Drain LocalMapping, then LoopClosing and any global bundle adjustment,
    // and finally re-check LocalMapping before a scan-end map update consumes
    // the finalized Atlas. Workers are resumed before this method returns.
    bool WaitForMappingBackendsIdle(
        int timeoutMs,
        int* remainingLocalKeyframes = nullptr,
        int* remainingLoopKeyframes = nullptr);

    // Wait until LoopClosing has finished its current operation (including
    // any asynchronous global BA) and has reached a safe boundary.  This is
    // intended for deterministic, frame-by-frame experiments; the default
    // real-time path never calls it.
    bool WaitForLoopClosingIdle(int timeoutMs);

    // Park both mapping workers at a stable boundary. Tracking can enqueue a
    // keyframe while they remain parked. SynchronizeDeterministicStep then
    // drains LocalMapping followed by LoopClosing and republishes the current
    // frame snapshot from the resulting map state. End releases both workers.
    bool BeginDeterministicStep(int timeoutMs);
    bool SynchronizeDeterministicStep(
        int timeoutMs,
        bool* local_mapping_idle = nullptr,
        bool* loop_closing_idle = nullptr,
        int* remaining_local_keyframes = nullptr,
        int* remaining_loop_keyframes = nullptr);
    void EndDeterministicStep();

    // Resolve the stored frame-to-keyframe trajectory with the latest
    // keyframe poses. Call after Shutdown so no optimizer can mutate poses
    // while the trajectory is being reconstructed.
    // include_lost reconstructs finite geometry for lost history entries;
    // their lost flag stays set. The default retains update consumers' gate.
    FinalizedFramePoseVector GetFinalizedFramePoses(bool include_lost = false);

    // For debugging
    double GetTimeFromIMUInit();
    bool isLost();
    bool isFinished();

    void ChangeDataset();

    float GetImageScale();

#ifdef REGISTER_TIMES
    void InsertRectTime(double& time);
    void InsertResizeTime(double& time);
    void InsertTrackTime(double& time);
#endif

private:

    friend class Tracking;

    void ClearTrackingFrameSnapshot();
    // Tracking calls this while it still owns map->mMutexMapUpdate. A
    // backend-resolved pose can be supplied after LocalMapping/LoopClosing.
    void PublishTrackingFrameSnapshotLocked(
        Map* map,
        const Sophus::SE3f* backend_pose = nullptr);
    bool RefreshTrackingFrameSnapshotAfterBackend();

    void SaveAtlas(int type);
    bool LoadAtlas(int type);

    string CalculateCheckSum(string filename, int type);

    // Input sensor
    eSensor mSensor;

    // ORB vocabulary used for place recognition and feature matching.
    ORBVocabulary* mpVocabulary;

    // KeyFrame database for place recognition (relocalization and loop detection).
    KeyFrameDatabase* mpKeyFrameDatabase;

    // Map structure that stores the pointers to all KeyFrames and MapPoints.
    //Map* mpMap;
    Atlas* mpAtlas;

    // Tracker. It receives a frame and computes the associated camera pose.
    // It also decides when to insert a new keyframe, create some new MapPoints and
    // performs relocalization if tracking fails.
    Tracking* mpTracker;

    // Local Mapper. It manages the local map and performs local bundle adjustment.
    LocalMapping* mpLocalMapper;

    // Loop Closer. It searches loops with every new keyframe. If there is a loop it performs
    // a pose graph optimization and full bundle adjustment (in a new thread) afterwards.
    LoopClosing* mpLoopCloser;

    // The viewer draws the map and the current camera pose. It uses Pangolin.
    Viewer* mpViewer;

    FrameDrawer* mpFrameDrawer;
    MapDrawer* mpMapDrawer;

    // System threads: Local Mapping, Loop Closing, Viewer.
    // The Tracking thread "lives" in the main execution thread that creates the System object.
    std::thread* mptLocalMapping;
    std::thread* mptLoopClosing;
    std::thread* mptViewer;
    bool mbDeterministicStepLoopClosingPaused = false;
    bool mbDeterministicStepLocalMappingPaused = false;

    // Reset flag
    std::mutex mMutexReset;
    bool mbReset;
    bool mbResetActiveMap;

    // Change mode flags
    std::mutex mMutexMode;
    bool mbActivateLocalizationMode;
    bool mbDeactivateLocalizationMode;

    // Shutdown flag
    bool mbShutDown;
    // Serialize Atlas-wide coordinate installation with shutdown and with
    // any other external installation request.
    std::mutex mMutexWorldTransform;

    // Tracking state
    int mTrackingState;
    uint64_t mVisualRecoveryEpoch{0};
    std::vector<MapPoint*> mTrackedMapPoints;
    std::vector<cv::KeyPoint> mTrackedKeyPointsUn;
    cv::Mat mTrackedDescriptors;
    TrackingFrameSnapshot mTrackingFrameSnapshot;
    std::mutex mMutexState;

    //
    string mStrLoadAtlasFromFile;
    string mStrSaveAtlasToFile;

    string mStrVocabularyFilePath;

    Settings* settings_;
};

}// namespace ORB_SLAM

#endif // SYSTEM_H
