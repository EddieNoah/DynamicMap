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


#include "LocalMapping.h"
#include "LoopClosing.h"
#include "ORBmatcher.h"
#include "Optimizer.h"
#include "Converter.h"
#include "GeometricTools.h"

#include<mutex>
#include<chrono>
#include<algorithm>
#include<cmath>
#include<cstdlib>
#include<cctype>
#include<vector>

namespace ORB_SLAM3
{

namespace
{

bool LocalMappingEnvFlag(const char* name, const bool defaultValue)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    std::string value(raw);
    for(char& character : value)
        character = static_cast<char>(std::tolower(
            static_cast<unsigned char>(character)));

    if(value == "0" || value == "false" || value == "off" ||
       value == "no")
        return false;
    if(value == "1" || value == "true" || value == "on" ||
       value == "yes")
        return true;
    return defaultValue;
}

double LocalMappingEnvDouble(const char* name, const double defaultValue,
                             const double minimum, const double maximum)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    char* end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if(end == raw || *end != '\0' || !std::isfinite(parsed))
        return defaultValue;
    return std::max(minimum, std::min(maximum, parsed));
}

int LocalMappingEnvInt(const char* name, const int defaultValue,
                       const int minimum, const int maximum)
{
    const char* raw = std::getenv(name);
    if(!raw)
        return defaultValue;

    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if(end == raw || *end != '\0')
        return defaultValue;
    return static_cast<int>(std::max<long>(minimum,
        std::min<long>(maximum, parsed)));
}

struct RgbdImuExcitationReport
{
    int frames = 0;
    float time_span_s = 0.0f;
    float path_m = 0.0f;
    float displacement_m = 0.0f;
    // Match ORB-SLAM3's low-motion check: the current and preceding
    // keyframe increments must together show real motion before inertial
    // initialization is allowed to take ownership of the map.
    float recent_motion_m = 0.0f;
    float angular_path_deg = 0.0f;
    float net_rotation_deg = 0.0f;
    bool valid = false;
};

// RGB-D already supplies metric translation.  During the first seconds of a
// warehouse route the platform can remain almost stationary while the normal
// ORB-SLAM inertial initializer is nevertheless invoked.  Measuring actual
// camera motion before starting that initializer prevents a valid RGB-D map
// from being repeatedly discarded by the stock "not enough motion" check.
RgbdImuExcitationReport MeasureRgbdImuExcitation(
    KeyFrame* currentKeyFrame, const int windowSize)
{
    RgbdImuExcitationReport report;
    if(!currentKeyFrame || windowSize < 2)
        return report;

    std::vector<KeyFrame*> reverseFrames;
    reverseFrames.reserve(static_cast<size_t>(windowSize));
    for(KeyFrame* keyFrame = currentKeyFrame;
        keyFrame && static_cast<int>(reverseFrames.size()) < windowSize;
        keyFrame = keyFrame->mPrevKF)
    {
        if(!keyFrame->isBad())
            reverseFrames.push_back(keyFrame);
    }
    if(reverseFrames.size() < 2)
        return report;

    std::reverse(reverseFrames.begin(), reverseFrames.end());
    report.frames = static_cast<int>(reverseFrames.size());

    Eigen::Vector3f firstCenter = reverseFrames.front()->GetCameraCenter();
    Eigen::Vector3f previousCenter = firstCenter;
    float previousStep = 0.0f;
    float lastStep = 0.0f;
    Sophus::SO3f firstRotation = reverseFrames.front()->GetPose().so3();
    Sophus::SO3f previousRotation = firstRotation;
    if(!firstCenter.allFinite())
        return report;

    for(size_t index = 1; index < reverseFrames.size(); ++index)
    {
        const Eigen::Vector3f center =
            reverseFrames[index]->GetCameraCenter();
        const Sophus::SO3f rotation =
            reverseFrames[index]->GetPose().so3();
        if(!center.allFinite())
            return report;

        const float step = (center - previousCenter).norm();
        report.path_m += step;
        previousStep = lastStep;
        lastStep = step;
        const Sophus::SO3f incremental = rotation * previousRotation.inverse();
        const Eigen::Vector3f incrementLog = incremental.log();
        if(!incrementLog.allFinite())
            return report;
        report.angular_path_deg += incrementLog.norm() * 180.0f /
            static_cast<float>(M_PI);
        previousCenter = center;
        previousRotation = rotation;
    }

    report.displacement_m = (previousCenter - firstCenter).norm();
    report.recent_motion_m = previousStep + lastStep;
    const double firstTimestamp = reverseFrames.front()->mTimeStamp;
    const double lastTimestamp = reverseFrames.back()->mTimeStamp;
    report.time_span_s = std::isfinite(firstTimestamp) &&
        std::isfinite(lastTimestamp) && lastTimestamp >= firstTimestamp
        ? static_cast<float>(lastTimestamp - firstTimestamp) : 0.0f;
    const Eigen::Vector3f netRotationLog =
        (previousRotation * firstRotation.inverse()).log();
    if(!netRotationLog.allFinite())
        return report;
    report.net_rotation_deg = netRotationLog.norm() * 180.0f /
        static_cast<float>(M_PI);
    report.valid = std::isfinite(report.path_m) &&
        std::isfinite(report.displacement_m) &&
        std::isfinite(report.recent_motion_m) &&
        std::isfinite(report.time_span_s) &&
        std::isfinite(report.angular_path_deg) &&
        std::isfinite(report.net_rotation_deg);
    return report;
}

} // namespace

LocalMapping::LocalMapping(System* pSys, Atlas *pAtlas, const float bMonocular, bool bInertial, const string &_strSeqName):
    mpSystem(pSys), mbMonocular(bMonocular), mbInertial(bInertial), mbResetRequested(false), mbResetRequestedActiveMap(false), mbFinishRequested(false), mbFinished(false), mpAtlas(pAtlas), bInitializing(false),
    mbAbortBA(false), mbStopped(false), mbStopRequested(false), mbNotStop(false), mbAcceptKeyFrames(true),
    mbPauseRequested(false), mbPaused(false), mbProcessingKeyFrame(false),
    mIdxInit(0), mScale(1.0), mInitSect(0), mbNotBA1(true), mbNotBA2(true), mIdxIteration(0), infoInertial(Eigen::MatrixXd::Zero(9,9))
{
    mnMatchesInliers = 0;

    // A rejected initializer leaves its bias output arguments untouched.
    // Keep diagnostics and the next initialization attempt deterministic.
    mRwg.setIdentity();
    mbg.setZero();
    mba.setZero();
    mInitTime = 0.0;
    mCostTime = 0.0;

    mbBadImu = false;

    mTinit = 0.f;

    mNumLM = 0;
    mNumKFCulling=0;

#ifdef REGISTER_TIMES
    nLBA_exec = 0;
    nLBA_abort = 0;
#endif

}

void LocalMapping::SetLoopCloser(LoopClosing* pLoopCloser)
{
    mpLoopCloser = pLoopCloser;
}

void LocalMapping::SetTracker(Tracking *pTracker)
{
    mpTracker=pTracker;
}

void LocalMapping::Run()
{
    {
        unique_lock<mutex> lock(mMutexFinish);
        mbFinished = false;
    }

    while(1)
    {
        // Check if there are keyframes in the queue
        if(CheckNewKeyFrames() && !mbBadImu)
        {
            // Keep this state stable while idle. Sampling a short false pulse
            // from an empty polling iteration used to make keyframe creation
            // depend on thread scheduling.
            SetAcceptKeyFrames(false);
            {
                unique_lock<mutex> lock(mMutexPause);
                mbProcessingKeyFrame = true;
            }
#ifdef REGISTER_TIMES
            double timeLBA_ms = 0;
            double timeKFCulling_ms = 0;

            std::chrono::steady_clock::time_point time_StartProcessKF = std::chrono::steady_clock::now();
#endif
            // BoW conversion and insertion in Map
            ProcessNewKeyFrame();
#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndProcessKF = std::chrono::steady_clock::now();

            double timeProcessKF = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndProcessKF - time_StartProcessKF).count();
            vdKFInsert_ms.push_back(timeProcessKF);
#endif

            // Check recent MapPoints
            MapPointCulling();
#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndMPCulling = std::chrono::steady_clock::now();

            double timeMPCulling = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndMPCulling - time_EndProcessKF).count();
            vdMPCulling_ms.push_back(timeMPCulling);
#endif

            // Triangulate new MapPoints
            CreateNewMapPoints();

            mbAbortBA.store(false, std::memory_order_release);

            if(!CheckNewKeyFrames())
            {
                // Find more matches in neighbor keyframes and fuse point duplications
                SearchInNeighbors();
            }

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndMPCreation = std::chrono::steady_clock::now();

            double timeMPCreation = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndMPCreation - time_EndMPCulling).count();
            vdMPCreation_ms.push_back(timeMPCreation);
#endif

            bool b_doneLBA = false;
            int num_FixedKF_BA = 0;
            int num_OptKF_BA = 0;
            int num_MPs_BA = 0;
            int num_edges_BA = 0;

            if(!CheckNewKeyFrames() && !stopRequested())
            {
                if(mpAtlas->KeyFramesInMap()>2)
                {

                    if(mbInertial && mpCurrentKeyFrame->GetMap()->isImuInitialized())
                    {
                        float dist = (mpCurrentKeyFrame->mPrevKF->GetCameraCenter() - mpCurrentKeyFrame->GetCameraCenter()).norm() +
                                (mpCurrentKeyFrame->mPrevKF->mPrevKF->GetCameraCenter() - mpCurrentKeyFrame->mPrevKF->GetCameraCenter()).norm();

                        // The visual camera centres are still arbitrarily
                        // scaled before inertial BA2.  Using `dist` here to
                        // decide that the robot did not move creates a loop:
                        // a small provisional scale triggers a map reset,
                        // which clears mTinit and prevents BA2 from ever
                        // finishing.  Let the IMU initialization use its
                        // preintegrated measurements instead.  A timestamp
                        // interval is enough to advance the staged BA1/BA2
                        // schedule; the optimizer itself validates the
                        // inertial excitation.
                        const double dt = mpCurrentKeyFrame->mTimeStamp -
                            mpCurrentKeyFrame->mPrevKF->mTimeStamp;
                        if(std::isfinite(dt) && dt > 0.0)
                            mTinit += static_cast<float>(dt);
                        mbBadImu = false;

                        bool bLarge = ((mpTracker->GetMatchesInliers()>75)&&mbMonocular)||((mpTracker->GetMatchesInliers()>100)&&!mbMonocular);
                        Optimizer::LocalInertialBA(mpCurrentKeyFrame, &mbAbortBA, mpCurrentKeyFrame->GetMap(),num_FixedKF_BA,num_OptKF_BA,num_MPs_BA,num_edges_BA, bLarge, !mpCurrentKeyFrame->GetMap()->GetIniertialBA2());
                        b_doneLBA = true;
                    }
                    else
                    {
                        Optimizer::LocalBundleAdjustment(mpCurrentKeyFrame,&mbAbortBA, mpCurrentKeyFrame->GetMap(),num_FixedKF_BA,num_OptKF_BA,num_MPs_BA,num_edges_BA);
                        b_doneLBA = true;
                    }

                }
#ifdef REGISTER_TIMES
                std::chrono::steady_clock::time_point time_EndLBA = std::chrono::steady_clock::now();

                if(b_doneLBA)
                {
                    timeLBA_ms = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndLBA - time_EndMPCreation).count();
                    vdLBA_ms.push_back(timeLBA_ms);

                    nLBA_exec += 1;
                    if(mbAbortBA.load(std::memory_order_acquire))
                    {
                        nLBA_abort += 1;
                    }
                    vnLBA_edges.push_back(num_edges_BA);
                    vnLBA_KFopt.push_back(num_OptKF_BA);
                    vnLBA_KFfixed.push_back(num_FixedKF_BA);
                    vnLBA_MPs.push_back(num_MPs_BA);
                }

#endif

                // Initialize IMU here.  RGB-D has metric depth, so it can
                // continue building a valid map while the platform is still
                // or moving too little for a well-conditioned inertial
                // initializer.  The stock ORB-SLAM3 path initializes as soon
                // as ten keyframes are available and may then reset the map
                // repeatedly when it detects this lack of excitation.  Defer
                // only the RGB-D inertial initialization until measured
                // camera motion is sufficient; monocular/stereo behaviour is
                // unchanged.
                if(!mpCurrentKeyFrame->GetMap()->isImuInitialized() &&
                   mbInertial)
                {
                    bool deferRgbdInitialization = false;
                    if(mpTracker && mpTracker->mSensor == System::IMU_RGBD &&
                       LocalMappingEnvFlag(
                           "ROOM_MAPPING_RGBD_DEFER_IMU_INIT", true))
                    {
                        const int windowSize = LocalMappingEnvInt(
                            "ROOM_MAPPING_RGBD_IMU_INIT_WINDOW", 24, 4, 200);
                        const float minimumTime = static_cast<float>(
                            LocalMappingEnvDouble(
                                // RGB-D provides metric translation, so a
                                // short but measurable excitation window is
                                // sufficient.  Waiting 10 s/3 deg can leave
                                // recovery-only routes uninitialized for the
                                // whole aisle and lets depth-odometry drift
                                // accumulate before the inertial backend can
                                // constrain it.
                                "ROOM_MAPPING_RGBD_IMU_INIT_MIN_TIME", 4.0,
                                0.0, 600.0));
                        const float minimumPath = static_cast<float>(
                            LocalMappingEnvDouble(
                                "ROOM_MAPPING_RGBD_IMU_INIT_MIN_PATH", 0.15,
                                0.0, 20.0));
                        const float minimumTranslation = static_cast<float>(
                            LocalMappingEnvDouble(
                                "ROOM_MAPPING_RGBD_IMU_INIT_MIN_TRANSLATION",
                                0.08, 0.0, 20.0));
                        const float minimumRotation = static_cast<float>(
                            LocalMappingEnvDouble(
                                "ROOM_MAPPING_RGBD_IMU_INIT_MIN_ROTATION_DEG",
                                1.0, 0.0, 180.0));
                        const float minimumRecentMotion = static_cast<float>(
                            LocalMappingEnvDouble(
                                "ROOM_MAPPING_RGBD_IMU_INIT_MIN_RECENT_MOTION",
                                0.02, 0.0, 20.0));
                        const RgbdImuExcitationReport excitation =
                            MeasureRgbdImuExcitation(
                                mpCurrentKeyFrame, windowSize);
                        const bool sufficientExcitation =
                            excitation.valid &&
                            excitation.time_span_s >= minimumTime &&
                            excitation.path_m >= minimumPath &&
                            excitation.recent_motion_m >=
                                minimumRecentMotion &&
                            (excitation.displacement_m >= minimumTranslation ||
                             excitation.angular_path_deg >= minimumRotation);
                        deferRgbdInitialization = !sufficientExcitation;

                        if(deferRgbdInitialization &&
                           (mpCurrentKeyFrame->mnId < 3 ||
                            mpCurrentKeyFrame->mnId % 20 == 0))
                        {
                            std::cout << "[RGB-D IMU init] deferred: frames="
                                      << excitation.frames
                                      << " time=" << excitation.time_span_s
                                      << "s"
                                      << " path=" << excitation.path_m
                                      << "m displacement="
                                      << excitation.displacement_m
                                      << "m recent_motion="
                                      << excitation.recent_motion_m
                                      << "m angular_path="
                                      << excitation.angular_path_deg
                                      << "deg thresholds=" << minimumTime << "s/"
                                      << minimumPath << "m/"
                                      << minimumTranslation << "m/"
                                      << minimumRecentMotion << "m/"
                                      << minimumRotation << "deg"
                                      << std::endl;
                        }
                    }

                    if(!deferRgbdInitialization)
                    {
                        if (mbMonocular)
                            InitializeIMU(1e2, 1e10, true);
                        else
                            InitializeIMU(1e2, 1e5, true);
                    }
                }


                // Check redundant local Keyframes
                KeyFrameCulling();

#ifdef REGISTER_TIMES
                std::chrono::steady_clock::time_point time_EndKFCulling = std::chrono::steady_clock::now();

                timeKFCulling_ms = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndKFCulling - time_EndLBA).count();
                vdKFCulling_ms.push_back(timeKFCulling_ms);
#endif

                if ((mTinit<50.0f) && mbInertial &&
                    !mpCurrentKeyFrame->GetMap()->IsExternalWorldInstalled())
                {
                    if(mpCurrentKeyFrame->GetMap()->isImuInitialized() && mpTracker->mState==Tracking::OK) // Enter here everytime local-mapping is called
                    {
                        if(!mpCurrentKeyFrame->GetMap()->GetIniertialBA1()){
                            if (mTinit>5.0f)
                            {
                                cout << "start VIBA 1" << endl;
                                Map* const pMap = mpCurrentKeyFrame->GetMap();
                                const bool completed =
                                    InitializeIMU(1.f, 1e5, true);
                                if (completed)
                                    pMap->SetIniertialBA1();
                                cout << (completed ? "end VIBA 1"
                                                   : "VIBA 1 incomplete")
                                     << endl;
                            }
                        }
                        else if(!mpCurrentKeyFrame->GetMap()->GetIniertialBA2()){
                            if (mTinit>15.0f){
                                cout << "start VIBA 2" << endl;
                                Map* const pMap = mpCurrentKeyFrame->GetMap();
                                const bool completed =
                                    InitializeIMU(0.f, 0.f, true);
                                if (completed)
                                    pMap->SetIniertialBA2();
                                cout << (completed ? "end VIBA 2"
                                                   : "VIBA 2 incomplete")
                                     << endl;
                            }
                        }

                        // scale refinement
                        if (((mpAtlas->KeyFramesInMap())<=200) &&
                                ((mTinit>25.0f && mTinit<25.5f)||
                                (mTinit>35.0f && mTinit<35.5f)||
                                (mTinit>45.0f && mTinit<45.5f)||
                                (mTinit>55.0f && mTinit<55.5f)||
                                (mTinit>65.0f && mTinit<65.5f)||
                                (mTinit>75.0f && mTinit<75.5f))){
                            if (mbMonocular)
                                ScaleRefinement();
                        }
                    }
                }
            }

#ifdef REGISTER_TIMES
            vdLBASync_ms.push_back(timeKFCulling_ms);
            vdKFCullingSync_ms.push_back(timeKFCulling_ms);
#endif

            mpLoopCloser->InsertKeyFrame(mpCurrentKeyFrame);

#ifdef REGISTER_TIMES
            std::chrono::steady_clock::time_point time_EndLocalMap = std::chrono::steady_clock::now();

            double timeLocalMap = std::chrono::duration_cast<std::chrono::duration<double,std::milli> >(time_EndLocalMap - time_StartProcessKF).count();
            vdLMTotal_ms.push_back(timeLocalMap);
#endif
        }
        else if(stopRequested() && !mbBadImu)
        {
            SetAcceptKeyFrames(false);
            if(Stop())
            {
                // Safe area to stop
                while(isStopped() && !CheckFinish())
                {
                    usleep(3000);
                }
                if(CheckFinish())
                    break;
            }
        }

        ResetIfRequested();

        // Tracking will see that Local Mapping is busy
        SetAcceptKeyFrames(true);

        bool pauseAtIdleBoundary = false;
        if(!CheckNewKeyFrames())
        {
            unique_lock<mutex> lock(mMutexPause);
            mbProcessingKeyFrame = false;
            if(mbPauseRequested)
            {
                mbPaused = true;
                pauseAtIdleBoundary = true;
            }
        }
        else
        {
            unique_lock<mutex> lock(mMutexPause);
            mbProcessingKeyFrame = false;
        }

        if(pauseAtIdleBoundary)
        {
            while(true)
            {
                {
                    unique_lock<mutex> lock(mMutexPause);
                    if(!mbPauseRequested)
                    {
                        mbPaused = false;
                        break;
                    }
                }
                if(CheckFinish())
                {
                    unique_lock<mutex> lock(mMutexPause);
                    mbPauseRequested = false;
                    mbPaused = false;
                    break;
                }
                // Tracking performs resets synchronously. Service the request
                // while parked so deterministic mode cannot deadlock inside
                // TrackMonocular() before the next backend barrier.
                ResetIfRequested();
                if(stopRequested())
                {
                    // LoopClosing, global BA, and Atlas installation use the
                    // regular stop handshake. Leave this pause temporarily;
                    // its request stays set and parks the worker again after
                    // LocalMapping is released.
                    unique_lock<mutex> lock(mMutexPause);
                    mbPaused = false;
                    break;
                }
                usleep(1000);
            }
        }

        if(CheckFinish())
            break;

        usleep(3000);
    }

    SetFinish();
}

void LocalMapping::InsertKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexNewKFs);
    mlNewKeyFrames.push_back(pKF);
    mbAbortBA.store(true, std::memory_order_release);
}


bool LocalMapping::CheckNewKeyFrames()
{
    unique_lock<mutex> lock(mMutexNewKFs);
    return(!mlNewKeyFrames.empty());
}

void LocalMapping::ProcessNewKeyFrame()
{
    {
        unique_lock<mutex> lock(mMutexNewKFs);
        mpCurrentKeyFrame = mlNewKeyFrames.front();
        mlNewKeyFrames.pop_front();
    }

    // Compute Bags of Words structures
    mpCurrentKeyFrame->ComputeBoW();

    // Associate MapPoints to the new keyframe and update normal and descriptor
    const vector<MapPoint*> vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();

    for(size_t i=0; i<vpMapPointMatches.size(); i++)
    {
        MapPoint* pMP = vpMapPointMatches[i];
        if(pMP)
        {
            if(!pMP->isBad())
            {
                if(!pMP->IsInKeyFrame(mpCurrentKeyFrame))
                {
                    pMP->AddObservation(mpCurrentKeyFrame, i);
                    pMP->UpdateNormalAndDepth();
                    pMP->ComputeDistinctiveDescriptors();
                }
                else // this can only happen for new stereo points inserted by the Tracking
                {
                    mlpRecentAddedMapPoints.push_back(pMP);
                }
            }
        }
    }

    // Update links in the Covisibility Graph
    mpCurrentKeyFrame->UpdateConnections();

    // Insert Keyframe in Map
    mpAtlas->AddKeyFrame(mpCurrentKeyFrame);
}

void LocalMapping::EmptyQueue()
{
    while(CheckNewKeyFrames())
        ProcessNewKeyFrame();
}

void LocalMapping::MapPointCulling()
{
    // Check Recent Added MapPoints
    list<MapPoint*>::iterator lit = mlpRecentAddedMapPoints.begin();
    const unsigned long int nCurrentKFid = mpCurrentKeyFrame->mnId;

    int nThObs;
    if(mbMonocular)
        nThObs = 2;
    else
        nThObs = 3;
    const int cnThObs = nThObs;

    int borrar = mlpRecentAddedMapPoints.size();

    while(lit!=mlpRecentAddedMapPoints.end())
    {
        MapPoint* pMP = *lit;

        if(pMP->isBad())
            lit = mlpRecentAddedMapPoints.erase(lit);
        else if(pMP->IsPersistentMapPoint())
        {
            // Reference-map landmarks are fixed external geometry. They may
            // have only one observation when first injected, so the normal
            // recent-point culling rule must never delete them.
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(pMP->GetFoundRatio()<0.25f)
        {
            pMP->SetBadFlag();
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(((int)nCurrentKFid-(int)pMP->mnFirstKFid)>=2 && pMP->Observations()<=cnThObs)
        {
            pMP->SetBadFlag();
            lit = mlpRecentAddedMapPoints.erase(lit);
        }
        else if(((int)nCurrentKFid-(int)pMP->mnFirstKFid)>=3)
            lit = mlpRecentAddedMapPoints.erase(lit);
        else
        {
            lit++;
            borrar--;
        }
    }
}


void LocalMapping::CreateNewMapPoints()
{
    // Retrieve neighbor keyframes in covisibility graph
    int nn = 10;
    // For stereo inertial case
    if(mbMonocular)
        nn=30;
    vector<KeyFrame*> vpNeighKFs = mpCurrentKeyFrame->GetBestCovisibilityKeyFrames(nn);

    if (mbInertial)
    {
        KeyFrame* pKF = mpCurrentKeyFrame;
        int count=0;
        while((vpNeighKFs.size()<=nn)&&(pKF->mPrevKF)&&(count++<nn))
        {
            vector<KeyFrame*>::iterator it = std::find(vpNeighKFs.begin(), vpNeighKFs.end(), pKF->mPrevKF);
            if(it==vpNeighKFs.end())
                vpNeighKFs.push_back(pKF->mPrevKF);
            pKF = pKF->mPrevKF;
        }
    }

    float th = 0.6f;

    ORBmatcher matcher(th,false);

    Sophus::SE3<float> sophTcw1 = mpCurrentKeyFrame->GetPose();
    Eigen::Matrix<float,3,4> eigTcw1 = sophTcw1.matrix3x4();
    Eigen::Matrix<float,3,3> Rcw1 = eigTcw1.block<3,3>(0,0);
    Eigen::Matrix<float,3,3> Rwc1 = Rcw1.transpose();
    Eigen::Vector3f tcw1 = sophTcw1.translation();
    Eigen::Vector3f Ow1 = mpCurrentKeyFrame->GetCameraCenter();

    const float &fx1 = mpCurrentKeyFrame->fx;
    const float &fy1 = mpCurrentKeyFrame->fy;
    const float &cx1 = mpCurrentKeyFrame->cx;
    const float &cy1 = mpCurrentKeyFrame->cy;
    const float &invfx1 = mpCurrentKeyFrame->invfx;
    const float &invfy1 = mpCurrentKeyFrame->invfy;

    const float ratioFactor = 1.5f*mpCurrentKeyFrame->mfScaleFactor;
    int countStereo = 0;
    int countStereoGoodProj = 0;
    int countStereoAttempt = 0;
    int totalStereoPts = 0;
    // Search matches with epipolar restriction and triangulate
    for(size_t i=0; i<vpNeighKFs.size(); i++)
    {
        if(i>0 && CheckNewKeyFrames())
            return;

        KeyFrame* pKF2 = vpNeighKFs[i];

        GeometricCamera* pCamera1 = mpCurrentKeyFrame->mpCamera, *pCamera2 = pKF2->mpCamera;

        // Check first that baseline is not too short
        Eigen::Vector3f Ow2 = pKF2->GetCameraCenter();
        Eigen::Vector3f vBaseline = Ow2-Ow1;
        const float baseline = vBaseline.norm();

        if(!mbMonocular)
        {
            if(baseline<pKF2->mb)
                continue;
        }
        else
        {
            const float medianDepthKF2 = pKF2->ComputeSceneMedianDepth(2);
            const float ratioBaselineDepth = baseline/medianDepthKF2;

            if(ratioBaselineDepth<0.01)
                continue;
        }

        // Search matches that fullfil epipolar constraint
        vector<pair<size_t,size_t> > vMatchedIndices;
        bool bCoarse = mbInertial && mpTracker->mState==Tracking::RECENTLY_LOST && mpCurrentKeyFrame->GetMap()->GetIniertialBA2();

        matcher.SearchForTriangulation(mpCurrentKeyFrame,pKF2,vMatchedIndices,false,bCoarse);

        Sophus::SE3<float> sophTcw2 = pKF2->GetPose();
        Eigen::Matrix<float,3,4> eigTcw2 = sophTcw2.matrix3x4();
        Eigen::Matrix<float,3,3> Rcw2 = eigTcw2.block<3,3>(0,0);
        Eigen::Matrix<float,3,3> Rwc2 = Rcw2.transpose();
        Eigen::Vector3f tcw2 = sophTcw2.translation();

        const float &fx2 = pKF2->fx;
        const float &fy2 = pKF2->fy;
        const float &cx2 = pKF2->cx;
        const float &cy2 = pKF2->cy;
        const float &invfx2 = pKF2->invfx;
        const float &invfy2 = pKF2->invfy;

        // Triangulate each match
        const int nmatches = vMatchedIndices.size();
        for(int ikp=0; ikp<nmatches; ikp++)
        {
            const int &idx1 = vMatchedIndices[ikp].first;
            const int &idx2 = vMatchedIndices[ikp].second;

            const cv::KeyPoint &kp1 = (mpCurrentKeyFrame -> NLeft == -1) ? mpCurrentKeyFrame->mvKeysUn[idx1]
                                                                         : (idx1 < mpCurrentKeyFrame -> NLeft) ? mpCurrentKeyFrame -> mvKeys[idx1]
                                                                                                               : mpCurrentKeyFrame -> mvKeysRight[idx1 - mpCurrentKeyFrame -> NLeft];
            const float kp1_ur=mpCurrentKeyFrame->mvuRight[idx1];
            bool bStereo1 = (!mpCurrentKeyFrame->mpCamera2 && kp1_ur>=0);
            const bool bRight1 = (mpCurrentKeyFrame -> NLeft == -1 || idx1 < mpCurrentKeyFrame -> NLeft) ? false
                                                                                                         : true;

            const cv::KeyPoint &kp2 = (pKF2 -> NLeft == -1) ? pKF2->mvKeysUn[idx2]
                                                            : (idx2 < pKF2 -> NLeft) ? pKF2 -> mvKeys[idx2]
                                                                                     : pKF2 -> mvKeysRight[idx2 - pKF2 -> NLeft];

            const float kp2_ur = pKF2->mvuRight[idx2];
            bool bStereo2 = (!pKF2->mpCamera2 && kp2_ur>=0);
            const bool bRight2 = (pKF2 -> NLeft == -1 || idx2 < pKF2 -> NLeft) ? false
                                                                               : true;

            if(mpCurrentKeyFrame->mpCamera2 && pKF2->mpCamera2){
                if(bRight1 && bRight2){
                    sophTcw1 = mpCurrentKeyFrame->GetRightPose();
                    Ow1 = mpCurrentKeyFrame->GetRightCameraCenter();

                    sophTcw2 = pKF2->GetRightPose();
                    Ow2 = pKF2->GetRightCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera2;
                    pCamera2 = pKF2->mpCamera2;
                }
                else if(bRight1 && !bRight2){
                    sophTcw1 = mpCurrentKeyFrame->GetRightPose();
                    Ow1 = mpCurrentKeyFrame->GetRightCameraCenter();

                    sophTcw2 = pKF2->GetPose();
                    Ow2 = pKF2->GetCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera2;
                    pCamera2 = pKF2->mpCamera;
                }
                else if(!bRight1 && bRight2){
                    sophTcw1 = mpCurrentKeyFrame->GetPose();
                    Ow1 = mpCurrentKeyFrame->GetCameraCenter();

                    sophTcw2 = pKF2->GetRightPose();
                    Ow2 = pKF2->GetRightCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera;
                    pCamera2 = pKF2->mpCamera2;
                }
                else{
                    sophTcw1 = mpCurrentKeyFrame->GetPose();
                    Ow1 = mpCurrentKeyFrame->GetCameraCenter();

                    sophTcw2 = pKF2->GetPose();
                    Ow2 = pKF2->GetCameraCenter();

                    pCamera1 = mpCurrentKeyFrame->mpCamera;
                    pCamera2 = pKF2->mpCamera;
                }
                eigTcw1 = sophTcw1.matrix3x4();
                Rcw1 = eigTcw1.block<3,3>(0,0);
                Rwc1 = Rcw1.transpose();
                tcw1 = sophTcw1.translation();

                eigTcw2 = sophTcw2.matrix3x4();
                Rcw2 = eigTcw2.block<3,3>(0,0);
                Rwc2 = Rcw2.transpose();
                tcw2 = sophTcw2.translation();
            }

            // Check parallax between rays
            Eigen::Vector3f xn1 = pCamera1->unprojectEig(kp1.pt);
            Eigen::Vector3f xn2 = pCamera2->unprojectEig(kp2.pt);

            Eigen::Vector3f ray1 = Rwc1 * xn1;
            Eigen::Vector3f ray2 = Rwc2 * xn2;
            const float cosParallaxRays = ray1.dot(ray2)/(ray1.norm() * ray2.norm());

            float cosParallaxStereo = cosParallaxRays+1;
            float cosParallaxStereo1 = cosParallaxStereo;
            float cosParallaxStereo2 = cosParallaxStereo;

            if(bStereo1)
                cosParallaxStereo1 = cos(2*atan2(mpCurrentKeyFrame->mb/2,mpCurrentKeyFrame->mvDepth[idx1]));
            else if(bStereo2)
                cosParallaxStereo2 = cos(2*atan2(pKF2->mb/2,pKF2->mvDepth[idx2]));

            if (bStereo1 || bStereo2) totalStereoPts++;
            
            cosParallaxStereo = min(cosParallaxStereo1,cosParallaxStereo2);

            Eigen::Vector3f x3D;

            bool goodProj = false;
            bool bPointStereo = false;
            if(cosParallaxRays<cosParallaxStereo && cosParallaxRays>0 && (bStereo1 || bStereo2 ||
                                                                          (cosParallaxRays<0.9996 && mbInertial) || (cosParallaxRays<0.9998 && !mbInertial)))
            {
                goodProj = GeometricTools::Triangulate(xn1, xn2, eigTcw1, eigTcw2, x3D);
                if(!goodProj)
                    continue;
            }
            else if(bStereo1 && cosParallaxStereo1<cosParallaxStereo2)
            {
                countStereoAttempt++;
                bPointStereo = true;
                goodProj = mpCurrentKeyFrame->UnprojectStereo(idx1, x3D);
            }
            else if(bStereo2 && cosParallaxStereo2<cosParallaxStereo1)
            {
                countStereoAttempt++;
                bPointStereo = true;
                goodProj = pKF2->UnprojectStereo(idx2, x3D);
            }
            else
            {
                continue; //No stereo and very low parallax
            }

            if(goodProj && bPointStereo)
                countStereoGoodProj++;

            if(!goodProj)
                continue;

            //Check triangulation in front of cameras
            float z1 = Rcw1.row(2).dot(x3D) + tcw1(2);
            if(z1<=0)
                continue;

            float z2 = Rcw2.row(2).dot(x3D) + tcw2(2);
            if(z2<=0)
                continue;

            //Check reprojection error in first keyframe
            const float &sigmaSquare1 = mpCurrentKeyFrame->mvLevelSigma2[kp1.octave];
            const float x1 = Rcw1.row(0).dot(x3D)+tcw1(0);
            const float y1 = Rcw1.row(1).dot(x3D)+tcw1(1);
            const float invz1 = 1.0/z1;

            if(!bStereo1)
            {
                cv::Point2f uv1 = pCamera1->project(cv::Point3f(x1,y1,z1));
                float errX1 = uv1.x - kp1.pt.x;
                float errY1 = uv1.y - kp1.pt.y;

                if((errX1*errX1+errY1*errY1)>5.991*sigmaSquare1)
                    continue;

            }
            else
            {
                float u1 = fx1*x1*invz1+cx1;
                float u1_r = u1 - mpCurrentKeyFrame->mbf*invz1;
                float v1 = fy1*y1*invz1+cy1;
                float errX1 = u1 - kp1.pt.x;
                float errY1 = v1 - kp1.pt.y;
                float errX1_r = u1_r - kp1_ur;
                if((errX1*errX1+errY1*errY1+errX1_r*errX1_r)>7.8*sigmaSquare1)
                    continue;
            }

            //Check reprojection error in second keyframe
            const float sigmaSquare2 = pKF2->mvLevelSigma2[kp2.octave];
            const float x2 = Rcw2.row(0).dot(x3D)+tcw2(0);
            const float y2 = Rcw2.row(1).dot(x3D)+tcw2(1);
            const float invz2 = 1.0/z2;
            if(!bStereo2)
            {
                cv::Point2f uv2 = pCamera2->project(cv::Point3f(x2,y2,z2));
                float errX2 = uv2.x - kp2.pt.x;
                float errY2 = uv2.y - kp2.pt.y;
                if((errX2*errX2+errY2*errY2)>5.991*sigmaSquare2)
                    continue;
            }
            else
            {
                float u2 = fx2*x2*invz2+cx2;
                float u2_r = u2 - mpCurrentKeyFrame->mbf*invz2;
                float v2 = fy2*y2*invz2+cy2;
                float errX2 = u2 - kp2.pt.x;
                float errY2 = v2 - kp2.pt.y;
                float errX2_r = u2_r - kp2_ur;
                if((errX2*errX2+errY2*errY2+errX2_r*errX2_r)>7.8*sigmaSquare2)
                    continue;
            }

            //Check scale consistency
            Eigen::Vector3f normal1 = x3D - Ow1;
            float dist1 = normal1.norm();

            Eigen::Vector3f normal2 = x3D - Ow2;
            float dist2 = normal2.norm();

            if(dist1==0 || dist2==0)
                continue;

            if(mbFarPoints && (dist1>=mThFarPoints||dist2>=mThFarPoints)) // MODIFICATION
                continue;

            const float ratioDist = dist2/dist1;
            const float ratioOctave = mpCurrentKeyFrame->mvScaleFactors[kp1.octave]/pKF2->mvScaleFactors[kp2.octave];

            if(ratioDist*ratioFactor<ratioOctave || ratioDist>ratioOctave*ratioFactor)
                continue;

            // Triangulation is succesfull
            MapPoint* pMP = new MapPoint(x3D, mpCurrentKeyFrame, mpAtlas->GetCurrentMap());
            if (bPointStereo)
                countStereo++;
            
            pMP->AddObservation(mpCurrentKeyFrame,idx1);
            pMP->AddObservation(pKF2,idx2);

            mpCurrentKeyFrame->AddMapPoint(pMP,idx1);
            pKF2->AddMapPoint(pMP,idx2);

            pMP->ComputeDistinctiveDescriptors();

            pMP->UpdateNormalAndDepth();

            mpAtlas->AddMapPoint(pMP);
            mlpRecentAddedMapPoints.push_back(pMP);
        }
    }    
}

void LocalMapping::SearchInNeighbors()
{
    // Retrieve neighbor keyframes
    int nn = 10;
    if(mbMonocular)
        nn=30;
    const vector<KeyFrame*> vpNeighKFs = mpCurrentKeyFrame->GetBestCovisibilityKeyFrames(nn);
    vector<KeyFrame*> vpTargetKFs;
    for(vector<KeyFrame*>::const_iterator vit=vpNeighKFs.begin(), vend=vpNeighKFs.end(); vit!=vend; vit++)
    {
        KeyFrame* pKFi = *vit;
        if(pKFi->isBad() || pKFi->mnFuseTargetForKF == mpCurrentKeyFrame->mnId)
            continue;
        vpTargetKFs.push_back(pKFi);
        pKFi->mnFuseTargetForKF = mpCurrentKeyFrame->mnId;
    }

    // Add some covisible of covisible
    // Extend to some second neighbors if abort is not requested
    for(int i=0, imax=vpTargetKFs.size(); i<imax; i++)
    {
        const vector<KeyFrame*> vpSecondNeighKFs = vpTargetKFs[i]->GetBestCovisibilityKeyFrames(20);
        for(vector<KeyFrame*>::const_iterator vit2=vpSecondNeighKFs.begin(), vend2=vpSecondNeighKFs.end(); vit2!=vend2; vit2++)
        {
            KeyFrame* pKFi2 = *vit2;
            if(pKFi2->isBad() || pKFi2->mnFuseTargetForKF==mpCurrentKeyFrame->mnId || pKFi2->mnId==mpCurrentKeyFrame->mnId)
                continue;
            vpTargetKFs.push_back(pKFi2);
            pKFi2->mnFuseTargetForKF=mpCurrentKeyFrame->mnId;
        }
        if (mbAbortBA.load(std::memory_order_acquire))
            break;
    }

    // Extend to temporal neighbors
    if(mbInertial)
    {
        KeyFrame* pKFi = mpCurrentKeyFrame->mPrevKF;
        while(vpTargetKFs.size()<20 && pKFi)
        {
            if(pKFi->isBad() || pKFi->mnFuseTargetForKF==mpCurrentKeyFrame->mnId)
            {
                pKFi = pKFi->mPrevKF;
                continue;
            }
            vpTargetKFs.push_back(pKFi);
            pKFi->mnFuseTargetForKF=mpCurrentKeyFrame->mnId;
            pKFi = pKFi->mPrevKF;
        }
    }

    // Search matches by projection from current KF in target KFs
    ORBmatcher matcher;
    vector<MapPoint*> vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();
    for(vector<KeyFrame*>::iterator vit=vpTargetKFs.begin(), vend=vpTargetKFs.end(); vit!=vend; vit++)
    {
        KeyFrame* pKFi = *vit;

        matcher.Fuse(pKFi,vpMapPointMatches);
        if(pKFi->NLeft != -1) matcher.Fuse(pKFi,vpMapPointMatches,true);
    }


    if (mbAbortBA.load(std::memory_order_acquire))
        return;

    // Search matches by projection from target KFs in current KF
    vector<MapPoint*> vpFuseCandidates;
    vpFuseCandidates.reserve(vpTargetKFs.size()*vpMapPointMatches.size());

    for(vector<KeyFrame*>::iterator vitKF=vpTargetKFs.begin(), vendKF=vpTargetKFs.end(); vitKF!=vendKF; vitKF++)
    {
        KeyFrame* pKFi = *vitKF;

        vector<MapPoint*> vpMapPointsKFi = pKFi->GetMapPointMatches();

        for(vector<MapPoint*>::iterator vitMP=vpMapPointsKFi.begin(), vendMP=vpMapPointsKFi.end(); vitMP!=vendMP; vitMP++)
        {
            MapPoint* pMP = *vitMP;
            if(!pMP)
                continue;
            if(pMP->isBad() || pMP->mnFuseCandidateForKF == mpCurrentKeyFrame->mnId)
                continue;
            pMP->mnFuseCandidateForKF = mpCurrentKeyFrame->mnId;
            vpFuseCandidates.push_back(pMP);
        }
    }

    matcher.Fuse(mpCurrentKeyFrame,vpFuseCandidates);
    if(mpCurrentKeyFrame->NLeft != -1) matcher.Fuse(mpCurrentKeyFrame,vpFuseCandidates,true);


    // Update points
    vpMapPointMatches = mpCurrentKeyFrame->GetMapPointMatches();
    for(size_t i=0, iend=vpMapPointMatches.size(); i<iend; i++)
    {
        MapPoint* pMP=vpMapPointMatches[i];
        if(pMP)
        {
            if(!pMP->isBad())
            {
                pMP->ComputeDistinctiveDescriptors();
                pMP->UpdateNormalAndDepth();
            }
        }
    }

    // Update connections in covisibility graph
    mpCurrentKeyFrame->UpdateConnections();
}

void LocalMapping::RequestStop()
{
    unique_lock<mutex> lock(mMutexStop);
    mbStopRequested = true;
    unique_lock<mutex> lock2(mMutexNewKFs);
    mbAbortBA.store(true, std::memory_order_release);
}

bool LocalMapping::Stop()
{
    unique_lock<mutex> lock(mMutexStop);
    if(mbStopRequested && !mbNotStop)
    {
        mbStopped = true;
        cout << "Local Mapping STOP" << endl;
        return true;
    }

    return false;
}

bool LocalMapping::isStopped()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopped;
}

bool LocalMapping::stopRequested()
{
    unique_lock<mutex> lock(mMutexStop);
    return mbStopRequested;
}

void LocalMapping::Release()
{
    unique_lock<mutex> stopLock(mMutexStop, defer_lock);
    unique_lock<mutex> finishLock(mMutexFinish, defer_lock);
    unique_lock<mutex> newKeyFramesLock(mMutexNewKFs, defer_lock);
    lock(stopLock, finishLock, newKeyFramesLock);
    if(mbFinished)
        return;
    mbStopped = false;
    mbStopRequested = false;
    for(list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin(), lend=mlNewKeyFrames.end(); lit!=lend; lit++)
        delete *lit;
    mlNewKeyFrames.clear();

    cout << "Local Mapping RELEASE" << endl;
}

bool LocalMapping::AcceptKeyFrames()
{
    unique_lock<mutex> lock(mMutexAccept);
    return mbAcceptKeyFrames;
}

void LocalMapping::SetAcceptKeyFrames(bool flag)
{
    unique_lock<mutex> lock(mMutexAccept);
    mbAcceptKeyFrames=flag;
}

bool LocalMapping::SetNotStop(bool flag)
{
    unique_lock<mutex> lock(mMutexStop);

    if(flag && mbStopped)
        return false;

    mbNotStop = flag;

    return true;
}

void LocalMapping::InterruptBA()
{
    mbAbortBA.store(true, std::memory_order_release);
}

bool LocalMapping::RequestDrainAndPause(
    int timeoutMs, int* remainingKeyframes)
{
    if(remainingKeyframes)
        *remainingKeyframes = KeyframesInQueue();
    {
        unique_lock<mutex> lock(mMutexPause);
        mbPauseRequested = true;
    }

    timeoutMs = std::max(0, timeoutMs);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMs);
    while(true)
    {
        const int queued = KeyframesInQueue();
        if(remainingKeyframes)
            *remainingKeyframes = queued;
        {
            unique_lock<mutex> lock(mMutexPause);
            if(mbPaused && !mbProcessingKeyFrame && queued == 0)
                return true;
        }
        if(isFinished())
            return true;
        if(std::chrono::steady_clock::now() >= deadline)
        {
            unique_lock<mutex> lock(mMutexPause);
            mbPauseRequested = false;
            return false;
        }
        usleep(1000);
    }
}

void LocalMapping::ReleasePause()
{
    {
        unique_lock<mutex> lock(mMutexPause);
        mbPauseRequested = false;
    }

    while(true)
    {
        {
            unique_lock<mutex> lock(mMutexPause);
            if(!mbPaused)
                return;
        }
        if(isFinished())
            return;
        usleep(1000);
    }
}

void LocalMapping::KeyFrameCulling()
{
    // Check redundant keyframes (only local keyframes)
    // A keyframe is considered redundant if the 90% of the MapPoints it sees, are seen
    // in at least other 3 keyframes (in the same or finer scale)
    // We only consider close stereo points
    const int Nd = 21;
    mpCurrentKeyFrame->UpdateBestCovisibles();
    vector<KeyFrame*> vpLocalKeyFrames = mpCurrentKeyFrame->GetVectorCovisibleKeyFrames();

    float redundant_th;
    if(!mbInertial)
        redundant_th = 0.9;
    else if (mbMonocular)
        redundant_th = 0.9;
    else
        redundant_th = 0.5;

    const bool bInitImu = mpAtlas->isImuInitialized();
    int count=0;

    // Compoute last KF from optimizable window:
    unsigned int last_ID;
    if (mbInertial)
    {
        int count = 0;
        KeyFrame* aux_KF = mpCurrentKeyFrame;
        while(count<Nd && aux_KF->mPrevKF)
        {
            aux_KF = aux_KF->mPrevKF;
            count++;
        }
        last_ID = aux_KF->mnId;
    }



    for(vector<KeyFrame*>::iterator vit=vpLocalKeyFrames.begin(), vend=vpLocalKeyFrames.end(); vit!=vend; vit++)
    {
        count++;
        KeyFrame* pKF = *vit;

        if((pKF->mnId==pKF->GetMap()->GetInitKFid()) || pKF->isBad())
            continue;
        const vector<MapPoint*> vpMapPoints = pKF->GetMapPointMatches();

        int nObs = 3;
        const int thObs=nObs;
        int nRedundantObservations=0;
        int nMPs=0;
        for(size_t i=0, iend=vpMapPoints.size(); i<iend; i++)
        {
            MapPoint* pMP = vpMapPoints[i];
            if(pMP)
            {
                if(!pMP->isBad())
                {
                    if(!mbMonocular)
                    {
                        if(pKF->mvDepth[i]>pKF->mThDepth || pKF->mvDepth[i]<0)
                            continue;
                    }

                    nMPs++;
                    if(pMP->Observations()>thObs)
                    {
                        const int &scaleLevel = (pKF -> NLeft == -1) ? pKF->mvKeysUn[i].octave
                                                                     : (i < pKF -> NLeft) ? pKF -> mvKeys[i].octave
                                                                                          : pKF -> mvKeysRight[i].octave;
                        const map<KeyFrame*, tuple<int,int>> observations = pMP->GetObservations();
                        int nObs=0;
                        for(map<KeyFrame*, tuple<int,int>>::const_iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
                        {
                            KeyFrame* pKFi = mit->first;
                            if(pKFi==pKF)
                                continue;
                            tuple<int,int> indexes = mit->second;
                            int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);
                            int scaleLeveli = -1;
                            if(pKFi -> NLeft == -1)
                                scaleLeveli = pKFi->mvKeysUn[leftIndex].octave;
                            else {
                                if (leftIndex != -1) {
                                    scaleLeveli = pKFi->mvKeys[leftIndex].octave;
                                }
                                if (rightIndex != -1) {
                                    int rightLevel = pKFi->mvKeysRight[rightIndex - pKFi->NLeft].octave;
                                    scaleLeveli = (scaleLeveli == -1 || scaleLeveli > rightLevel) ? rightLevel
                                                                                                  : scaleLeveli;
                                }
                            }

                            if(scaleLeveli<=scaleLevel+1)
                            {
                                nObs++;
                                if(nObs>thObs)
                                    break;
                            }
                        }
                        if(nObs>thObs)
                        {
                            nRedundantObservations++;
                        }
                    }
                }
            }
        }

        if(nRedundantObservations>redundant_th*nMPs)
        {
            if (mbInertial)
            {
                if (mpAtlas->KeyFramesInMap()<=Nd)
                    continue;

                if(pKF->mnId>(mpCurrentKeyFrame->mnId-2))
                    continue;

                if(pKF->mPrevKF && pKF->mNextKF)
                {
                    const float t = pKF->mNextKF->mTimeStamp-pKF->mPrevKF->mTimeStamp;
                    const bool canMergeImu = pKF->mpImuPreintegrated &&
                                             pKF->mNextKF->mpImuPreintegrated;

                    if(canMergeImu && ((bInitImu && (pKF->mnId<last_ID) && t<3.) || (t<0.5)))
                    {
                        pKF->mNextKF->mpImuPreintegrated->MergePrevious(pKF->mpImuPreintegrated);
                        pKF->mNextKF->mPrevKF = pKF->mPrevKF;
                        pKF->mPrevKF->mNextKF = pKF->mNextKF;
                        pKF->mNextKF = NULL;
                        pKF->mPrevKF = NULL;
                        pKF->SetBadFlag();
                    }
                    else if(canMergeImu && !mpCurrentKeyFrame->GetMap()->GetIniertialBA2() && ((pKF->GetImuPosition()-pKF->mPrevKF->GetImuPosition()).norm()<0.02) && (t<3))
                    {
                        pKF->mNextKF->mpImuPreintegrated->MergePrevious(pKF->mpImuPreintegrated);
                        pKF->mNextKF->mPrevKF = pKF->mPrevKF;
                        pKF->mPrevKF->mNextKF = pKF->mNextKF;
                        pKF->mNextKF = NULL;
                        pKF->mPrevKF = NULL;
                        pKF->SetBadFlag();
                    }
                }
            }
            else
            {
                pKF->SetBadFlag();
            }
        }
        if((count > 20 && mbAbortBA.load(std::memory_order_acquire)) || count>100)
        {
            break;
        }
    }
}

void LocalMapping::RequestReset()
{
    {
        unique_lock<mutex> lock(mMutexReset);
        cout << "LM: Map reset recieved" << endl;
        mbResetRequested = true;
    }
    cout << "LM: Map reset, waiting..." << endl;

    while(1)
    {
        {
            unique_lock<mutex> lock2(mMutexReset);
            if(!mbResetRequested)
                break;
        }
        usleep(3000);
    }
    cout << "LM: Map reset, Done!!!" << endl;
}

void LocalMapping::RequestResetActiveMap(Map* pMap)
{
    {
        unique_lock<mutex> lock(mMutexReset);
        cout << "LM: Active map reset recieved" << endl;
        mbResetRequestedActiveMap = true;
        mpMapToReset = pMap;
    }
    cout << "LM: Active map reset, waiting..." << endl;

    while(1)
    {
        {
            unique_lock<mutex> lock2(mMutexReset);
            if(!mbResetRequestedActiveMap)
                break;
        }
        usleep(3000);
    }
    cout << "LM: Active map reset, Done!!!" << endl;
}

void LocalMapping::ResetIfRequested()
{
    bool executed_reset = false;
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbResetRequested)
        {
            executed_reset = true;

            cout << "LM: Reseting Atlas in Local Mapping..." << endl;
            {
                unique_lock<mutex> queueLock(mMutexNewKFs);
                mlNewKeyFrames.clear();
            }
            mlpRecentAddedMapPoints.clear();
            mbResetRequested = false;
            mbResetRequestedActiveMap = false;

            // Inertial parameters
            mTinit = 0.f;
            mbNotBA2 = true;
            mbNotBA1 = true;
            mbBadImu=false;

            mIdxInit=0;

            cout << "LM: End reseting Local Mapping..." << endl;
        }

        if(mbResetRequestedActiveMap) {
            executed_reset = true;
            cout << "LM: Reseting current map in Local Mapping..." << endl;
            {
                unique_lock<mutex> queueLock(mMutexNewKFs);
                mlNewKeyFrames.clear();
            }
            mlpRecentAddedMapPoints.clear();

            // Inertial parameters
            mTinit = 0.f;
            mbNotBA2 = true;
            mbNotBA1 = true;
            mbBadImu=false;

            mbResetRequested = false;
            mbResetRequestedActiveMap = false;
            cout << "LM: End reseting Local Mapping..." << endl;
        }
    }
    if(executed_reset)
        cout << "LM: Reset free the mutex" << endl;

}

void LocalMapping::RequestFinish()
{
    {
        unique_lock<mutex> lock(mMutexFinish);
        mbFinishRequested = true;
    }
    unique_lock<mutex> pauseLock(mMutexPause);
    mbPauseRequested = false;
}

bool LocalMapping::CheckFinish()
{
    unique_lock<mutex> lock(mMutexFinish);
    return mbFinishRequested;
}

void LocalMapping::SetFinish()
{
    unique_lock<mutex> stopLock(mMutexStop, defer_lock);
    unique_lock<mutex> finishLock(mMutexFinish, defer_lock);
    lock(stopLock, finishLock);
    mbFinished = true;
    mbStopped = true;
}

bool LocalMapping::isFinished()
{
    unique_lock<mutex> lock(mMutexFinish);
    return mbFinished;
}

bool LocalMapping::InitializeIMU(float priorG, float priorA, bool bFIBA)
{
    if (mbResetRequested)
        return false;

    // Keep one map identity throughout optimization and installation.  The
    // atlas current-map pointer may change on another thread during a merge;
    // mixing two maps here would make the installed coordinates and revision
    // marker refer to different objects.
    Map* const pInitMap = mpCurrentKeyFrame
        ? mpCurrentKeyFrame->GetMap() : static_cast<Map*>(NULL);
    if(!pInitMap)
        return false;

    // The externally measured metric world is fixed. Its IMU initialization
    // estimates gravity, velocities and biases, with scale exactly one.
    if(pInitMap->IsExternalWorldInstalled())
        // Frame construction/preintegration precedes Tracking's map lock.
        // System performs the fixed-scale solve/commit at a frame boundary.
        return false;

    float minTime;
    int nMinKF;
    if (mbMonocular)
    {
        minTime = 2.0;
        nMinKF = 10;
    }
    else
    {
        minTime = 1.0;
        nMinKF = 10;
    }


    if(pInitMap->KeyFramesInMap()<nMinKF)
        return false;

    // Retrieve all keyframe in temporal order
    list<KeyFrame*> lpKF;
    KeyFrame* pKF = mpCurrentKeyFrame;
    while(pKF->mPrevKF)
    {
        lpKF.push_front(pKF);
        pKF = pKF->mPrevKF;
    }
    lpKF.push_front(pKF);
    vector<KeyFrame*> vpKF(lpKF.begin(),lpKF.end());

    if(vpKF.size()<nMinKF)
        return false;

    mFirstTs=vpKF.front()->mTimeStamp;
    if(mpCurrentKeyFrame->mTimeStamp-mFirstTs<minTime)
        return false;

    bInitializing = true;

    while(CheckNewKeyFrames())
    {
        ProcessNewKeyFrame();
        vpKF.push_back(mpCurrentKeyFrame);
        lpKF.push_back(mpCurrentKeyFrame);
    }

    const int N = vpKF.size();
    const float visualSpanBeforeInitialization =
        (vpKF.back()->GetCameraCenter() - vpKF.front()->GetCameraCenter()).norm();
    IMU::Bias b(0,0,0,0,0,0);

    // The provisional finite-difference velocities below only seed the
    // initializer. Restore them if the solve is rejected.
    std::vector<std::pair<KeyFrame*, Eigen::Vector3f>> initialVelocities;
    initialVelocities.reserve(vpKF.size());
    for (KeyFrame* keyframe : vpKF)
        initialVelocities.emplace_back(keyframe, keyframe->GetVelocity());

    // Compute and KF velocities mRwg estimation
    if (!pInitMap->isImuInitialized())
    {
        Eigen::Matrix3f Rwg;
        Eigen::Vector3f dirG;
        dirG.setZero();
        for(vector<KeyFrame*>::iterator itKF = vpKF.begin(); itKF!=vpKF.end(); itKF++)
        {
            if (!(*itKF)->mpImuPreintegrated)
                continue;
            if (!(*itKF)->mPrevKF)
                continue;

            dirG -= (*itKF)->mPrevKF->GetImuRotation() * (*itKF)->mpImuPreintegrated->GetUpdatedDeltaVelocity();
            const float dT = (*itKF)->mpImuPreintegrated->dT;
            if(!std::isfinite(dT) || dT <= 0.0f)
                continue;
            Eigen::Vector3f _vel = ((*itKF)->GetImuPosition() - (*itKF)->mPrevKF->GetImuPosition())/dT;
            (*itKF)->SetVelocity(_vel);
            (*itKF)->mPrevKF->SetVelocity(_vel);
        }

        const float dirGNorm = dirG.norm();
        if(!std::isfinite(dirGNorm) || dirGNorm < 1e-8f)
        {
            Rwg = Eigen::Matrix3f::Identity();
        }
        else
        {
            dirG = dirG/dirGNorm;
            Eigen::Vector3f gI(0.0f, 0.0f, -1.0f);
            Eigen::Vector3f v = gI.cross(dirG);
            const float nv = v.norm();
            const float cosg = std::max(-1.0f, std::min(1.0f, gI.dot(dirG)));
            const float ang = std::acos(cosg);
            if(!std::isfinite(nv) || nv < 1e-8f || !std::isfinite(ang))
            {
                Rwg = Eigen::Matrix3f::Identity();
            }
            else
            {
                Eigen::Vector3f vzg = v*ang/nv;
                Rwg = vzg.allFinite() ? Sophus::SO3f::exp(vzg).matrix() : Eigen::Matrix3f::Identity();
            }
        }
        mRwg = Rwg.cast<double>();
        mTinit = mpCurrentKeyFrame->mTimeStamp-mFirstTs;
    }
    else
    {
        mRwg = Eigen::Matrix3d::Identity();
        mbg = mpCurrentKeyFrame->GetGyroBias().cast<double>();
        mba = mpCurrentKeyFrame->GetAccBias().cast<double>();
    }

    mScale=1.0;

    mInitTime = mpTracker->mLastFrame.mTimeStamp-vpKF.front()->mTimeStamp;

    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    Optimizer::InertialOptimization(pInitMap, mRwg, mScale, mbg, mba, mbMonocular, infoInertial, false, false, priorG, priorA);

    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    std::cout << "[LocalMapping] inertial initialization candidate: map="
              << pInitMap->GetId() << " keyframes=" << vpKF.size()
              << " duration_s=" << mInitTime << " scale=" << mScale
              << " visual_span=" << visualSpanBeforeInitialization
              << " gyro_bias=" << mbg.transpose()
              << " accel_bias=" << mba.transpose()
              << " initialized=" << pInitMap->isImuInitialized()
              << std::endl;

    if (!std::isfinite(mScale) || mScale < 1e-1 ||
        !mRwg.allFinite() || !mbg.allFinite() || !mba.allFinite())
    {
        for (const auto& state : initialVelocities)
            state.first->SetVelocity(state.second);
        cout << "IMU initialization rejected: invalid scale or state" << endl;
        bInitializing=false;
        return false;
    }

    // Before this line we are not changing the map
    {
        unique_lock<mutex> lock(pInitMap->mMutexMapUpdate);
        // Rwg is the physical gravity direction in the pre-install world.
        // ApplyScaledRotation will rotate this vector along with the map.
        pInitMap->SetGravity((mRwg * Eigen::Vector3d(
            0.0, 0.0, -IMU::GRAVITY_VALUE)).cast<float>());
        if ((fabs(mScale - 1.f) > 0.00001) || !mbMonocular) {
            Sophus::SE3f Twg(mRwg.cast<float>().transpose(), Eigen::Vector3f::Zero());
            pInitMap->ApplyScaledRotation(Twg, mScale, true);
            mpTracker->UpdateFrameIMU(mScale, vpKF[0]->GetImuBias(), mpCurrentKeyFrame);
        }

        // Check if initialization OK
        if (!pInitMap->isImuInitialized())
            for (int i = 0; i < N; i++) {
                KeyFrame *pKF2 = vpKF[i];
                pKF2->bImu = true;
            }
    }

    {
        // UpdateFrameIMU invalidates the marginalized frame constraint.
        // Serialize with tracking's use of that shared constraint just as in
        // the scale-installation block above, including when scale is one.
        unique_lock<mutex> lock(pInitMap->mMutexMapUpdate);
        mpTracker->UpdateFrameIMU(1.0,vpKF[0]->GetImuBias(),mpCurrentKeyFrame);
    }
    if (!pInitMap->isImuInitialized())
    {
        pInitMap->SetImuInitialized();
        mpTracker->t0IMU = mpTracker->mCurrentFrame.mTimeStamp;
        mpCurrentKeyFrame->bImu = true;
    }

    std::chrono::steady_clock::time_point t4 = std::chrono::steady_clock::now();
    if (bFIBA)
    {
        if (priorA!=0.f)
            Optimizer::FullInertialBA(pInitMap, 100, false, mpCurrentKeyFrame->mnId, NULL, true, priorG, priorA);
        else
            Optimizer::FullInertialBA(pInitMap, 100, false, mpCurrentKeyFrame->mnId, NULL, false);
    }

    std::chrono::steady_clock::time_point t5 = std::chrono::steady_clock::now();

    Verbose::PrintMess("Global Bundle Adjustment finished\nUpdating map ...", Verbose::VERBOSITY_NORMAL);

    // Get Map Mutex
    unique_lock<mutex> lock(pInitMap->mMutexMapUpdate);

    unsigned long GBAid = mpCurrentKeyFrame->mnId;

    if(bFIBA && !pInitMap->CommitStagedMapReprojectionAlignment(GBAid)) {
        bInitializing = false;
        Verbose::PrintMess("Discarding inertial initialization BA with a stale map relation",
                           Verbose::VERBOSITY_NORMAL);
        return false;
    }

    // Process keyframes in the queue
    while(CheckNewKeyFrames())
    {
        ProcessNewKeyFrame();
        vpKF.push_back(mpCurrentKeyFrame);
        lpKF.push_back(mpCurrentKeyFrame);
    }

    // Correct keyframes starting at map first keyframe
    list<KeyFrame*> lpKFtoCheck(pInitMap->mvpKeyFrameOrigins.begin(),pInitMap->mvpKeyFrameOrigins.end());

    while(!lpKFtoCheck.empty())
    {
        KeyFrame* pKF = lpKFtoCheck.front();
        const set<KeyFrame*> sChilds = pKF->GetChilds();
        Sophus::SE3f Twc = pKF->GetPoseInverse();
        for(set<KeyFrame*>::const_iterator sit=sChilds.begin();sit!=sChilds.end();sit++)
        {
            KeyFrame* pChild = *sit;
            if(!pChild || pChild->isBad())
                continue;

            if(pChild->mnBAGlobalForKF!=GBAid)
            {
                Sophus::SE3f Tchildc = pChild->GetPose() * Twc;
                pChild->mTcwGBA = Tchildc * pKF->mTcwGBA;

                Sophus::SO3f Rcor = pChild->mTcwGBA.so3().inverse() * pChild->GetPose().so3();
                if(pChild->isVelocitySet()){
                    pChild->mVwbGBA = Rcor * pChild->GetVelocity();
                }
                else {
                    Verbose::PrintMess("Child velocity empty!! ", Verbose::VERBOSITY_NORMAL);
                }

                pChild->mBiasGBA = pChild->GetImuBias();
                pChild->mnBAGlobalForKF = GBAid;

            }
            lpKFtoCheck.push_back(pChild);
        }

        pKF->mTcwBefGBA = pKF->GetPose();
        pKF->SetPose(pKF->mTcwGBA);

        if(pKF->bImu)
        {
            pKF->mVwbBefGBA = pKF->GetVelocity();
            pKF->SetVelocity(pKF->mVwbGBA);
            pKF->SetNewBias(pKF->mBiasGBA);
        } else {
            cout << "KF " << pKF->mnId << " not set to inertial!! \n";
        }

        lpKFtoCheck.pop_front();
    }

    // Correct MapPoints
    const vector<MapPoint*> vpMPs = pInitMap->GetAllMapPoints();

    for(size_t i=0; i<vpMPs.size(); i++)
    {
        MapPoint* pMP = vpMPs[i];

        if(pMP->isBad())
            continue;

        if(pMP->mnBAGlobalForKF==GBAid)
        {
            // If optimized by Global BA, just update
            pMP->SetWorldPos(pMP->mPosGBA);
        }
        else
        {
            // Update according to the correction of its reference keyframe
            KeyFrame* pRefKF = pMP->GetReferenceKeyFrame();

            // Frame-backed persistent landmarks can be present in the Atlas
            // before the first keyframe that observes them has been processed
            // by LocalMapping. They are still valid fixed geometry, but there
            // is no reference keyframe from which to propagate a deferred GBA
            // correction. Leave their world position untouched until an
            // observation is attached.
            if(!pRefKF)
                continue;

            if(pRefKF->mnBAGlobalForKF!=GBAid)
                continue;

            // Map to non-corrected camera
            Eigen::Vector3f Xc = pRefKF->mTcwBefGBA * pMP->GetWorldPos();

            // Backproject using corrected camera
            pMP->SetWorldPos(pRefKF->GetPoseInverse() * Xc);
        }
    }

    Verbose::PrintMess("Map updated!", Verbose::VERBOSITY_NORMAL);

    mnKFs=vpKF.size();
    mIdxInit++;

    for(list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin(), lend=mlNewKeyFrames.end(); lit!=lend; lit++)
    {
        (*lit)->SetBadFlag();
        delete *lit;
    }
    mlNewKeyFrames.clear();

    mpTracker->mState=Tracking::OK;
    bInitializing = false;

    pInitMap->IncreaseChangeIndex();
    // Refresh consumers after FullInertialBA installs new estimates.  The
    // world frame is unchanged, so InformCoordinateRevision preserves the
    // absolute measurements. ApplyScaledRotation above handles real changes
    // of scale or gravity frame separately.
    if(bFIBA)
        pInitMap->InformCoordinateRevision();

    std::cout << "[LocalMapping] inertial initialization committed: map="
              << pInitMap->GetId() << " scale=" << mScale
              << " visual_span_before=" << visualSpanBeforeInitialization
              << " span_after="
              << (vpKF.back()->GetCameraCenter() -
                  vpKF.front()->GetCameraCenter()).norm()
              << " revision=" << pInitMap->GetCoordinateRevisionEpoch()
              << std::endl;

    return true;
}

void LocalMapping::ScaleRefinement()
{
    // Minimum number of keyframes to compute a solution
    // Minimum time (seconds) between first and last keyframe to compute a solution. Make the difference between monocular and stereo
    // unique_lock<mutex> lock0(mMutexImuInit);
    if (mbResetRequested)
        return;

    Map* const pRefinementMap = mpAtlas->PeekCurrentMap();
    if(!pRefinementMap || pRefinementMap->IsExternalWorldInstalled())
    {
        if(pRefinementMap)
            cout << "Scale refinement skipped: external world already installed" << endl;
        return;
    }

    // This legacy solve fixes every pose/velocity and one shared bias while
    // optimizing only gravity and scale. Those states are now corrected by
    // the online raw-measurement window, with distinct per-frame biases and
    // metric map-relative factors. A scale-only solve that omits these
    // factors can collapse the entire initialized Atlas and all its history.
    // Keep the initial monocular IMU bootstrap and joint VI optimization;
    // do not run this independent scale-only rewrite in that mode.
    if(pRefinementMap->isImuInitialized() && mpTracker &&
       (mpTracker->UsesOnlineRelativeMapVio() ||
        (mpTracker->UsesNativeMapReprojectionBackend() &&
         mpAtlas->GetCurrentMap()->HasMapReprojectionAlignment())))
    {
        cout << "[LocalMapping] scale-only refinement skipped: online "
                "relative-map VIO owns metric state; map="
             << pRefinementMap->GetId() << " revision="
             << pRefinementMap->GetCoordinateRevisionEpoch() << endl;
        return;
    }

    // Retrieve all keyframes in temporal order
    list<KeyFrame*> lpKF;
    KeyFrame* pKF = mpCurrentKeyFrame;
    while(pKF->mPrevKF)
    {
        lpKF.push_front(pKF);
        pKF = pKF->mPrevKF;
    }
    lpKF.push_front(pKF);
    vector<KeyFrame*> vpKF(lpKF.begin(),lpKF.end());

    while(CheckNewKeyFrames())
    {
        ProcessNewKeyFrame();
        vpKF.push_back(mpCurrentKeyFrame);
        lpKF.push_back(mpCurrentKeyFrame);
    }

    const int N = vpKF.size();

    mRwg = Eigen::Matrix3d::Identity();
    mScale=1.0;

    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    Optimizer::InertialOptimization(pRefinementMap, mRwg, mScale);
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    if (!std::isfinite(mScale) || mScale < 1e-1 || !mRwg.allFinite())
    {
        cout << "IMU scale refinement rejected: invalid scale or gravity" << endl;
        bInitializing=false;
        return;
    }
    
    Sophus::SO3d so3wg(mRwg);
    // Before this line we are not changing the map
    unique_lock<mutex> lock(pRefinementMap->mMutexMapUpdate);
    if(!mpAtlas->IsCurrentMap(pRefinementMap) ||
       pRefinementMap->IsExternalWorldInstalled() ||
       (pRefinementMap->isImuInitialized() && mpTracker &&
        (mpTracker->UsesOnlineRelativeMapVio() ||
         (mpTracker->UsesNativeMapReprojectionBackend() &&
          pRefinementMap->HasMapReprojectionAlignment()))))
    {
        cout << "Scale refinement discarded: map world changed during optimization" << endl;
        return;
    }
    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    if ((fabs(mScale-1.f)>0.002)||!mbMonocular)
    {
        pRefinementMap->SetGravity((mRwg * Eigen::Vector3d(
            0.0, 0.0, -IMU::GRAVITY_VALUE)).cast<float>());
        Sophus::SE3f Tgw(mRwg.cast<float>().transpose(),Eigen::Vector3f::Zero());
        if(!pRefinementMap->TryApplyInertialScaleRefinement(
                Tgw, mScale, true))
        {
            cout << "Scale refinement discarded: external world installed "
                    "before commit" << endl;
            return;
        }
        mpTracker->UpdateFrameIMU(mScale,mpCurrentKeyFrame->GetImuBias(),mpCurrentKeyFrame);
        cout << "[LocalMapping] scale-only refinement committed: map="
             << pRefinementMap->GetId() << " scale=" << mScale
             << " revision=" << pRefinementMap->GetCoordinateRevisionEpoch()
             << endl;
    }
    std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();

    for(list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin(), lend=mlNewKeyFrames.end(); lit!=lend; lit++)
    {
        (*lit)->SetBadFlag();
        delete *lit;
    }
    mlNewKeyFrames.clear();

    double t_inertial_only = std::chrono::duration_cast<std::chrono::duration<double> >(t1 - t0).count();

    // To perform pose-inertial opt w.r.t. last keyframe
    pRefinementMap->IncreaseChangeIndex();

    return;
}



bool LocalMapping::IsInitializing()
{
    return bInitializing;
}


double LocalMapping::GetCurrKFTime()
{

    if (mpCurrentKeyFrame)
    {
        return mpCurrentKeyFrame->mTimeStamp;
    }
    else
        return 0.0;
}

KeyFrame* LocalMapping::GetCurrKF()
{
    return mpCurrentKeyFrame;
}

} //namespace ORB_SLAM
