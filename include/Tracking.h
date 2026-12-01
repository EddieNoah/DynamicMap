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


#ifndef TRACKING_H
#define TRACKING_H

#include <atomic>

#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>

#include "Viewer.h"
#include "FrameDrawer.h"
#include "Atlas.h"
#include "LocalMapping.h"
#include "LoopClosing.h"
#include "Frame.h"
#include "ORBVocabulary.h"
#include "KeyFrameDatabase.h"
#include "ORBextractor.h"
#include "MapDrawer.h"
#include "System.h"
#include "ImuTypes.h"
#include "Settings.h"
#include "GlobalPosePrior.h"
#include "RelativeMapConstraint.h"
#include "MapVioBackend.h"
#include "FixedScaleImuInitializer.h"

#include "GeometricCamera.h"

#include <mutex>
#include <deque>
#include <limits>
#include <unordered_set>
#include <unordered_map>

namespace ORB_SLAM3
{

class Viewer;
class FrameDrawer;
class Atlas;
class LocalMapping;
class LoopClosing;
class System;
class Settings;

class Tracking
{  
    friend class System;

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Tracking(System* pSys, ORBVocabulary* pVoc, FrameDrawer* pFrameDrawer, MapDrawer* pMapDrawer, Atlas* pAtlas,
             KeyFrameDatabase* pKFDB, const string &strSettingPath, const int sensor, Settings* settings, const string &_nameSeq=std::string());

    ~Tracking();

    // Parse the config file
    bool ParseCamParamFile(cv::FileStorage &fSettings);
    bool ParseORBParamFile(cv::FileStorage &fSettings);
    bool ParseIMUParamFile(cv::FileStorage &fSettings);

    // Preprocess the input and call Track(). Extract features and performs stereo matching.
    Sophus::SE3f GrabImageStereo(const cv::Mat &imRectLeft,const cv::Mat &imRectRight, const double &timestamp, string filename);
    Sophus::SE3f GrabImageRGBD(const cv::Mat &imRGB,const cv::Mat &imD, const double &timestamp, string filename);
    Sophus::SE3f GrabImageMonocular(const cv::Mat &im, const double &timestamp,
                                    string filename,
                                    const MonocularFrameFeatures* preparedFeatures = nullptr);

    bool PrepareMonocularFeatures(const cv::Mat& im, const double& timestamp,
                                  MonocularFrameFeatures* output);

    void GrabImuData(const IMU::Point &imuMeasurement);

    void SetLocalMapper(LocalMapping* pLocalMapper);
    void SetLoopClosing(LoopClosing* pLoopClosing);
    void SetViewer(Viewer* pViewer);
    void SetStepByStep(bool bSet);
    bool GetStepByStep();

    // Load new settings
    // The focal lenght should be similar or scale prediction will fail when projecting points
    void ChangeCalibration(const string &strSettingPath);

    // Use this function if you have deactivated local mapping and you only want to localize the camera.
    void InformOnlyTracking(const bool &flag);

    void UpdateFrameIMU(const float s, const IMU::Bias &b, KeyFrame* pCurrentKeyFrame);

    // Install a persistent world-coordinate similarity in the tracker state.
    // The caller must hold the active Map's mMutexMapUpdate while changing
    // the Atlas itself.  This keeps the current/last frame and motion priors
    // in the same coordinates as the transformed KeyFrames/MapPoints.
    void ApplyWorldSimilarity(const Sophus::SE3f& map_from_local,
                              float scale);

    // Called at a frame boundary while mapping/loop closing are paused and
    // the active map update lock is held. Preserve visual poses/measurements,
    // discard the previous inertial solution, and retain raw IMU intervals.
    void ResetImuForVisualMetricWorld();

    // Caller holds the candidate map update lock continuously from Solve,
    // at a tracking frame boundary with no concurrent Frame construction.
    // Installs only inertial states; every visual pose remains unchanged.
    bool CommitFixedScaleImuInitialization(
        const FixedScaleImuInitializer::Result& candidate,
        std::string* error = nullptr);

    // Supply one absolute camera-pose measurement for the next input frame.
    // The prior is consumed exactly once by Track().  Its pose must already
    // be expressed in the active SLAM world coordinate system.
    bool SetGlobalPosePrior(const GlobalPosePrior& prior);
    void ClearGlobalPosePrior();
    bool ConsumeGlobalPosePrior(GlobalPosePrior* prior);

    // Independent-coordinate localization keeps the local Atlas alive during
    // visual outages. Tracking still tries normal visual, IMU and relative
    // recovery, but does not replace the map after a timeout. If prediction
    // is unavailable, the last finite local pose is carried forward and
    // marked as an unverified hold for downstream trajectory consumers.
    void SetKeepLocalTrackAfterLoss(bool enabled);
    // The online measurement window owns metric state corrections. Native
    // scale-only refinement omits its map-relative factors and must not
    // rescale the same initialized local world independently.
    bool UsesOnlineRelativeMapVio() const;
    bool UsesNativeMapReprojectionBackend() const;

    // Queue relative camera-motion constraints from two prior-map matches.
    // They are consumed at a frame boundary and never install a
    // prior-map/SLAM coordinate transform.
    bool QueueRelativeMapConstraint(const RelativeMapConstraint& constraint);
    void ClearRelativeMapConstraints();
    // Pure eligibility check shared by recovery and its regression test.
    // Per-frame applied/optimized markers must belong to this exact factor
    // generation; rollback clears them before a retry can reuse the state.
    static bool CanReuseRelativeMapInertialState(
        const Frame& frame, const RelativeMapConstraint& constraint,
        bool relativeOptimized, bool relativeApplied,
        uint64_t activeMapId, uint64_t activeRevision,
        uint64_t activeGeneration);
    // Eligibility for retaining a pure SLAM VI result after a
    // RECENTLY_LOST local-map inlier rejection. No external map or relative
    // factor may have contributed to this state.
    static bool CanRetainRecentlyLostInertialState(
        const Frame& frame, bool hasGlobalPosePrior,
        bool hasRelativeConstraint, bool relativeOptimized,
        bool relativeApplied, bool keyframeInActiveMap);
    bool ConsumeRelativeMapConstraint(RelativeMapConstraint* constraint);
    bool QueueMapRelativeObservation(const MapVioBackend::MapAnchor& observation,
                                     uint64_t source_generation);
    bool GetOnlineMapVioSnapshot(MapVioBackend::Result* output,
                                bool include_history = true) const;
    bool FlushOnlineMapVio(std::string* error = nullptr);
    bool PopCompletedOnlineMapVioSnapshot(MapVioBackend::Result* output);
    KeyFrame* GetLastKeyFrame()
    {
        return mpLastKeyFrame;
    }

    void CreateMapInAtlas();
    //std::mutex mMutexTracks;

    //--
    void NewDataset();
    int GetNumberDataset();
    int GetMatchesInliers();

    // Local mapping runs on a separate thread.  It must not interpret an
    // RGB-D recovery-only interval as an inertial-initialization failure.
    bool IsRgbdRecoveryActive() const;

    // Monotonically increasing marker for accepted visual recovery or
    // relocalization poses.  Consumers use it to invalidate transforms that
    // were estimated in the preceding local-pose continuity interval.
    uint64_t GetVisualRecoveryEpoch() const {
        return mnVisualRecoveryEpoch;
    }

    //DEBUG
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, string strFolder="");
    void SaveSubTrajectory(string strNameFile_frames, string strNameFile_kf, Map* pMap);

    float GetImageScale();

#ifdef REGISTER_LOOP
    void RequestStop();
    bool isStopped();
    void Release();
    bool stopRequested();
#endif

public:

    // Tracking states
    enum eTrackingState{
        SYSTEM_NOT_READY=-1,
        NO_IMAGES_YET=0,
        NOT_INITIALIZED=1,
        OK=2,
        RECENTLY_LOST=3,
        LOST=4,
        OK_KLT=5
    };

    eTrackingState mState;
    eTrackingState mLastProcessedState;

    // Input sensor
    int mSensor;

    // Current Frame
    Frame mCurrentFrame;
    Frame mLastFrame;

    cv::Mat mImGray;

    // Initialization Variables (Monocular)
    std::vector<int> mvIniLastMatches;
    std::vector<int> mvIniMatches;
    std::vector<cv::Point2f> mvbPrevMatched;
    std::vector<cv::Point3f> mvIniP3D;
    Frame mInitialFrame;

    // Lists used to recover the full camera trajectory at the end of the execution.
    // Basically we store the reference keyframe for each frame and its relative transformation
    list<Sophus::SE3f> mlRelativeFramePoses;
    list<KeyFrame*> mlpReferences;
    list<double> mlFrameTimes;
    list<bool> mlbLost;

    // frames with estimated pose
    int mTrackedFr;
    bool mbStep;

    // True if local mapping is deactivated and we are performing only localization
    bool mbOnlyTracking;

    void Reset(bool bLocMap = false);
    void ResetActiveMap(bool bLocMap = false);

    float mMeanTrack;
    bool mbInitWith3KFs;
    double t0; // time-stamp of first read frame
    double t0vis; // time-stamp of first inserted keyframe
    double t0IMU; // time-stamp of IMU initialization
    bool mFastInit = false;


    vector<MapPoint*> GetLocalMapMPS();

    bool mbWriteStats;

#ifdef REGISTER_TIMES
    void LocalMapStats2File();
    void TrackStats2File();
    void PrintTimeStats();

    vector<double> vdRectStereo_ms;
    vector<double> vdResizeImage_ms;
    vector<double> vdORBExtract_ms;
    vector<double> vdStereoMatch_ms;
    vector<double> vdIMUInteg_ms;
    vector<double> vdPosePred_ms;
    vector<double> vdLMTrack_ms;
    vector<double> vdNewKF_ms;
    vector<double> vdTrackTotal_ms;
#endif

protected:

    // Main tracking function. It is independent of the input sensor.
    void Track();

    // Map initialization for stereo and RGB-D
    void StereoInitialization();

    // Map initialization for monocular
    void MonocularInitialization();
    //void CreateNewMapPoints();
    void CreateInitialMapMonocular();

    void CheckReplacedInLastFrame();
    bool TrackReferenceKeyFrame();
    void UpdateLastFrame();
    bool TrackWithMotionModel();
    bool PredictStateIMU();

    // The caller publishes a recovery event only after the complete frame,
    // including local-map tracking, has accepted this pose.
    bool Relocalization();
    // Use the externally supplied absolute camera pose as a seed for local
    // map matching when the ordinary motion-model tracker has failed.  This
    // is a recovery entry point, not a second pose output: the recovered
    // frame still has to pass map-point matching and pose optimization before
    // normal tracking continues.
    bool TryGlobalPosePriorRecovery();
    // Initialize an empty monocular Atlas directly from consecutive,
    // geometrically verified prior-map poses. This keeps the first SLAM
    // keyframe in the persistent map coordinate system.
    bool TryInitializeFromGlobalPosePrior();
    // Materialize the 2-D/3-D observations from the visual localizer as
    // persistent Atlas MapPoints.  Once one of these points is attached to a
    // keyframe it remains available to ordinary projection tracking when a
    // later global match is temporarily unavailable.
    void InjectPersistentGlobalMapPoints();
    // Remove persistent points created by a rejected prior attempt.  Fixed
    // reprojection edges do not depend on these temporary Atlas points.
    void DiscardPersistentGlobalMapPointsCreatedThisFrame();
    // Recover an inertial track with visual map evidence before creating a
    // new atlas map. This is deliberately gated by map-point inliers.
    bool TryVisualRecovery();
    // Apply one queued prior-map relative factor as a local-coordinate
    // recovery when ordinary local-map tracking has no usable inliers.  This
    // never installs a persistent-map transform and is valid for both the
    // normal OK path and the RECENTLY_LOST/IMU path.
    bool TryRelativeMapConstraintRecovery();
    // Recover short-term motion from consecutive RGB-D frames when visual
    // features are temporarily unavailable. The recovered frames are kept
    // out of keyframe insertion until visual map evidence returns.
    bool TryRgbdGeometricRecovery();
    // Keep a geometrically recovered RGB-D session alive across an occasional
    // depth-odometry failure using the inertial prediction only. These frames
    // never become map evidence or keyframes.
    bool TryImuRgbdRecoveryBridge();
    // Store a stable RGB-D recovery pose as a dense-mapping-only keyframe.
    // These keyframes are inserted directly into the map, but are deliberately
    // kept out of local mapping, loop closing, and sparse MapPoint creation.
    bool CreateRgbdRecoveryKeyFrame();
    // Re-enter map-supported tracking after a stable RGB-D-only bridge.  The
    // recovered pose is used as the seed for projection matching; only a
    // sufficiently strong visual solution can promote the frame back to the
    // normal tracking path.
    bool TryRgbdRecoveryVisualResume();
    void ResetRgbdRecoveryMotionState();

    void UpdateLocalMap();
    void UpdateLocalPoints();
    void UpdateLocalKeyFrames();

    bool TrackLocalMap();
    void SearchLocalPoints();

    bool NeedNewKeyFrame();
    // bTrackingAccepted is the result of this frame's complete tracking
    // pass.  A keyframe may still be inserted while RECENTLY_LOST when the
    // inertial configuration allows it, but an unverified frame must not
    // persist an external global-pose prior.
    void CreateNewKeyFrame(bool bTrackingAccepted = false);

    // Perform preintegration from last frame.  The first frame of a map has
    // no preceding camera interval and therefore only initializes the IMU
    // bookkeeping state.
    void PreintegrateIMU(bool bFirstFrame = false);

    // Reset IMU biases and compute frame velocity
    void ResetFrameIMU();

    // Keep the live VI state in the Atlas coordinate system after a verified
    // map pose is adopted.  This is separate from the one-frame prior flag:
    // frames without a direct match may inherit the persistent coordinate
    // state through normal IMU/SLAM propagation.
    void UpdatePersistentMapPoseState(bool direct_map_observation = false);
    void AdoptGlobalMapPoseState();
    void InvalidatePersistentMapPoseState(bool invalidate_installed_world = false);
    // Called with the active map update lock at the final frame boundary.
    // Solves raw local/map pixels and raw IMU jointly,
    // then revises live state and historical window poses in local coordinates.
    void OptimizeOnlineMapVioState();
    void PrepareNativeMapReprojections(Map* map, bool tracking_only);
    void ApplyOnlineMapVioResult(const MapVioBackend::Result& result,
                                 Map* map, bool has_imu);
    void PersistOnlineMapReprojections(const MapVioBackend::Result& result,
                                      Map* map, bool force_alignment = false);
    void ResetOnlineMapVioState();

    bool mbMapUpdated;

    // Imu preintegration from last frame
    IMU::Preintegrated *mpImuPreintegratedFromLastKF;

    // Queue of IMU measurements between frames
    std::list<IMU::Point> mlQueueImuData;

    // Vector of IMU measurements from previous to current frame (to be filled by PreintegrateIMU)
    std::vector<IMU::Point> mvImuFromLastFrame;
    std::mutex mMutexImuQueue;

    // Imu calibration parameters
    IMU::Calib *mpImuCalib;

    // Last Bias Estimation (at keyframe creation)
    IMU::Bias mLastBias;

    // In case of performing only localization, this flag is true when there are no matches to
    // points in the map. Still tracking will continue if there are enough matches with temporal points.
    // In that case we are doing visual odometry. The system will try to do relocalization to recover
    // "zero-drift" localization to the map.
    bool mbVO;

    //Other Thread Pointers
    LocalMapping* mpLocalMapper;
    LoopClosing* mpLoopClosing;

    //ORB
    ORBextractor* mpORBextractorLeft, *mpORBextractorRight;
    ORBextractor* mpIniORBextractor;

    //BoW
    ORBVocabulary* mpORBVocabulary;
    KeyFrameDatabase* mpKeyFrameDB;

    // Initalization (only for monocular)
    bool mbReadyToInitializate;
    bool mbSetInit;

    //Local Map
    KeyFrame* mpReferenceKF;
    std::vector<KeyFrame*> mvpLocalKeyFrames;
    std::vector<MapPoint*> mvpLocalMapPoints;
    
    // System
    System* mpSystem;
    
    //Drawers
    Viewer* mpViewer;
    FrameDrawer* mpFrameDrawer;
    MapDrawer* mpMapDrawer;
    bool bStepByStep;

    //Atlas
    Atlas* mpAtlas;

    //Calibration matrix
    cv::Mat mK;
    Eigen::Matrix3f mK_;
    cv::Mat mDistCoef;
    float mbf;
    float mImageScale;

    float mImuFreq;
    double mImuPer;
    bool mInsertKFsLost;
    // Diagnostics for the externally fed IMU stream.  These counters are
    // intentionally kept in Tracking so a single run can report whether
    // recovery frames actually received valid metric integration windows.
    long long mnImuPreintegrationCalls{0};
    long long mnImuPreintegrationValid{0};

    //New KeyFrame rules (according to fps)
    int mMinFrames;
    int mMaxFrames;

    int mnFirstImuFrameId;
    int mnFramesToResetIMU{0};

    // Threshold close/far points
    // Points seen as close by the stereo/RGBD sensor are considered reliable
    // and inserted from just one frame. Far points requiere a match in two keyframes.
    float mThDepth;

    // For RGB-D inputs only. For some datasets (e.g. TUM) the depthmap values are scaled.
    float mDepthMapFactor;

    //Current matches in frame
    int mnMatchesInliers;

    //Last Frame, KeyFrame and Relocalisation Info
    KeyFrame* mpLastKeyFrame;
    unsigned int mnLastKeyFrameId;
    unsigned int mnLastRelocFrameId;
    double mTimeStampLost = -1.0;
    double time_recently_lost;
    long long mnLastVisualRecoveryAttemptFrameId{-1};
    long long mnLastRelocalizationAttemptFrameId{-1};
    uint64_t mnVisualRecoveryEpoch{0};

    bool mbPersistentMapWorldInstalled{false};
    bool mbPersistentMapPoseStateValid{false};
    unsigned long mnPersistentMapId{
        std::numeric_limits<unsigned long>::max()};
    uint64_t mnPersistentMapRevision{
        std::numeric_limits<uint64_t>::max()};

    // State used while waiting for a second consecutive prior-map frame
    // during empty-Atlas initialization.
    int mnGlobalPriorInitializationStreak{0};
    long long mnLastGlobalPriorInitializationFrameId{-1};
    bool mbGlobalPriorInitializationWaitingThisFrame{false};

    // Depth-only recovery state. It preserves the active atlas through a
    // temporary texture/feature failure without treating depth odometry as
    // a substitute for map-supported tracking.
    bool mbRgbdRecoveryFrame{false};
    bool mbRgbdRecoveryActive{false};
    double mRgbdRecoveryStartTimestamp{-1.0};
    bool mbRgbdHistoryInvalidated{false};
    // The pose produced by PredictStateIMU is captured before any visual
    // recovery attempt can overwrite the current frame with a failed
    // optimization result.
    bool mbRgbdImuPredictionValid{false};
    Eigen::Matrix4f mRgbdImuPredictedPose = Eigen::Matrix4f::Identity();

    // Consecutive RGB-D recovery increments are filtered in SE(3).  Keeping
    // this state separate from mVelocity prevents an untrusted frame from
    // becoming the motion prior for the next frame.
    bool mbRgbdRecoveryMotionValid{false};
    Eigen::Matrix4f mRgbdRecoveryLastRelative =
        Eigen::Matrix4f::Identity();
    std::deque<float> mqRgbdRecoveryTranslationNorms;
    std::deque<float> mqRgbdRecoveryMedianResiduals;
    std::deque<float> mqRgbdRecoveryP90Residuals;
    std::deque<float> mqRgbdRecoveryConsistencyRatios;
    int mnRgbdRecoveryAcceptedMotions{0};
    long long mnLastRgbdVisualResumeAttemptFrameId{-1};
    float mRgbdRecoveryLastMedianResidual{0.0f};
    float mRgbdRecoveryLastP90Residual{0.0f};
    float mRgbdRecoveryLastConsistencyRatio{0.0f};

    // A prior consumed at the beginning of Track() remains attached to the
    // current frame until TrackLocalMap() performs the pose optimization.
    bool mbCurrentGlobalPosePrior{false};
    GlobalPosePrior mCurrentGlobalPosePrior;
    // Once an absolute visual pose has entered this active map, preserve the
    // map while inertial initialization is still provisional. Resetting it
    // on the next short tracking loss destroys the local-to-map bridge before
    // its scale estimate has enough baseline to become usable.
    bool mbExternalPosePriorSeen{false};
    // These markers are reset at the start of every Track() call and copied
    // into TrackingFrameSnapshot at the end of that call.  They let the
    // application distinguish queueing from a map-bound measurement that
    // actually entered optimization.
    bool mbGlobalPosePriorConsumedThisFrame{false};
    bool mbGlobalPosePriorAcceptedThisFrame{false};
    bool mbGlobalPosePriorOptimizedThisFrame{false};
    bool mbGlobalPosePriorAppliedThisFrame{false};
    bool mbGlobalPosePriorDeltaTestedThisFrame{false};
    bool mbGlobalPosePriorDeltaWithinLimitThisFrame{false};
    double mGlobalPosePriorTranslationDeltaMThisFrame{
        std::numeric_limits<double>::quiet_NaN()};
    double mGlobalPosePriorRotationDeltaRadThisFrame{
        std::numeric_limits<double>::quiet_NaN()};
    long long mnGlobalPosePriorFrameIdThisFrame{-1};

    // Last pose supported by either visual map observations or an accepted
    // depth-recovery increment.  It is used when a single depth/visual frame
    // must be skipped, so that the failed pose cannot poison the next prior.
    bool mbRgbdTrustedPoseValid{false};
    Sophus::SE3f mRgbdTrustedPose;

    int mnRgbdRecoveryConsecutiveFrames{0};
    int mnRgbdRecoveryKeyframes{0};
    long long mnLastRgbdRecoveryKeyFrameId{-1};
    cv::Mat mCurrentDepthImage;
    cv::Mat mLastDepthImage;

    unsigned int mnFirstFrameId;
    unsigned int mnInitialFrameId;
    unsigned int mnLastInitFrameId;

    bool mbCreatedMap;

    //Motion Model
    bool mbVelocity{false};
    Sophus::SE3f mVelocity;

    std::atomic_bool mbKeepLocalTrackAfterLoss{false};
    bool mbCurrentPoseHeldThisFrame{false};

    //Color order (true RGB, false BGR, ignored if grayscale)
    bool mbRGB;

    list<MapPoint*> mlpTemporalPoints;

    //int nMapChangeIndex;

    int mnNumDataset;

    ofstream f_track_stats;

    ofstream f_track_times;
    double mTime_PreIntIMU;
    double mTime_PosePred;
    double mTime_LocalMapTrack;
    double mTime_NewKF_Dec;

    GeometricCamera* mpCamera, *mpCamera2;

    int initID, lastID;

    Sophus::SE3f mTlr;

    void newParameterLoader(Settings* settings);

#ifdef REGISTER_LOOP
    bool Stop();

    bool mbStopped;
    bool mbStopRequested;
    bool mbNotStop;
    std::mutex mMutexStop;
#endif

    // Set/Clear may be called by the application thread immediately before
    // TrackMonocular().  Tracking itself consumes the value on that same
    // thread; the mutex keeps a reset or a concurrent clear from racing it.
    std::mutex mMutexGlobalPosePrior;
    bool mbPendingGlobalPosePrior{false};
    GlobalPosePrior mPendingGlobalPosePrior;

    // Relative factors are queued by the application thread immediately
    // before TrackMonocular(). A single slot prevents a delayed factor from
    // being replayed against a newer Tracker frame.
    std::mutex mMutexRelativeMapConstraints;
    RelativeMapConstraint mPendingRelativeMapConstraint;
    bool mbPendingRelativeMapConstraint{false};

    // Constraint consumed for the current frame.  It is intentionally kept
    // separate from mCurrentGlobalPosePrior so relative map matches cannot
    // trigger absolute-map recovery or persistent-world bookkeeping.
    bool mbCurrentRelativeMapConstraint{false};
    bool mbRelativeMapConstraintConsumedThisFrame{false};
    bool mbRelativeMapConstraintAcceptedThisFrame{false};
    bool mbRelativeMapConstraintOptimizedThisFrame{false};
    bool mbRelativeMapConstraintAppliedThisFrame{false};
    // Distinguish the explicit lost-local-map recovery fallback from the
    // ordinary TrackLocalMap() path.  The latter also consumes/applies a
    // relative factor, so its generic acknowledgement cannot prove that the
    // recovery branch actually ran.
    bool mbRelativeMapConstraintRecoveryAttemptedThisFrame{false};
    bool mbRelativeMapConstraintRecoveryAppliedThisFrame{false};
    // A successful VI recovery supersedes only the older relocalization's
    // scheduled IMU reset. A later relocalization still gets its own reset.
    long long mnLastRelativeInertialRecoveryFrameId{-1};
    // Bind the previous frame's marginalized state to the exact local map
    // revision in which it was produced; independent SLAM coordinates do
    // not populate Frame's persistent/global-map pose fields.
    long long mnLastFrameImuPriorFrameId{-1};
    uint64_t mnLastFrameImuPriorMapId{
        std::numeric_limits<uint64_t>::max()};
    uint64_t mnLastFrameImuPriorMapRevision{
        std::numeric_limits<uint64_t>::max()};
    double mRelativeMapConstraintTranslationResidualBeforeMThisFrame{
        std::numeric_limits<double>::quiet_NaN()};
    double mRelativeMapConstraintTranslationResidualAfterMThisFrame{
        std::numeric_limits<double>::quiet_NaN()};
    double mRelativeMapConstraintRotationResidualBeforeRadThisFrame{
        std::numeric_limits<double>::quiet_NaN()};
    double mRelativeMapConstraintRotationResidualAfterRadThisFrame{
        std::numeric_limits<double>::quiet_NaN()};
    long long mnRelativeMapConstraintPreviousFrameId{-1};
    long long mnRelativeMapConstraintCurrentFrameId{-1};
    RelativeMapConstraint mCurrentRelativeMapConstraint;

    mutable std::mutex mMutexOnlineMapVio;
    std::unique_ptr<MapVioBackend> mOnlineMapVio;
    bool mbPendingMapRelativeObservation{false};
    MapVioBackend::MapAnchor mPendingMapRelativeObservation;
    uint64_t mnPendingMapRelativeObservationGeneration{0};
    bool mbCurrentMapRelativeObservation{false};
    MapVioBackend::MapAnchor mCurrentMapRelativeObservation;
    uint64_t mnCurrentMapRelativeObservationGeneration{0};
    uint64_t mnOnlineMapVioMapId{std::numeric_limits<uint64_t>::max()};
    uint64_t mnOnlineMapVioCoordinateRevision{std::numeric_limits<uint64_t>::max()};
    uint64_t mnOnlineMapVioRecoveryEpoch{std::numeric_limits<uint64_t>::max()};
    std::string mOnlineMapVioSourceId;
    uint64_t mnOnlineMapVioAppliedFrameId{MapVioBackend::kInvalidId};
    std::deque<MapVioBackend::Result> mCompletedOnlineMapVio;

    // feature_index -> MapPoint in the current Atlas map.  The map is
    // cleared whenever the active map is reset; coordinates are transformed
    // together with the Atlas by ApplyGlobalMapTransform.
    std::unordered_map<int, MapPoint*> mPersistentGlobalMapPoints;
    std::vector<MapPoint*> mPersistentGlobalMapPointsCreatedThisFrame;
    Map* mpPersistentGlobalMap{nullptr};

public:
    cv::Mat mImRight;
};

} //namespace ORB_SLAM

#endif // TRACKING_H
