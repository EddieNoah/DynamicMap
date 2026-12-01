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



#include "System.h"
#include "Optimizer.h"
#include "Converter.h"
#include "TrajectoryScaleCorrection.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <pangolin/pangolin.h>
#include <iomanip>
#include <openssl/md5.h>
#include <boost/serialization/base_object.hpp>
#include <boost/serialization/string.hpp>
#include <boost/archive/text_iarchive.hpp>
#include <boost/archive/text_oarchive.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/xml_iarchive.hpp>
#include <boost/archive/xml_oarchive.hpp>

namespace ORB_SLAM3
{

Verbose::eLevel Verbose::th = Verbose::VERBOSITY_NORMAL;

System::System(const string &strVocFile, const string &strSettingsFile, const eSensor sensor,
               const bool bUseViewer, const int initFr, const string &strSequence,
               const string &strAtlasLoadFile):
    mSensor(sensor), mpViewer(static_cast<Viewer*>(NULL)),
    mptLocalMapping(nullptr), mptLoopClosing(nullptr), mptViewer(nullptr),
    mbReset(false), mbResetActiveMap(false),
    mbActivateLocalizationMode(false), mbDeactivateLocalizationMode(false), mbShutDown(false)
{
    // Output welcome message
    cout << endl <<
    "ORB-SLAM3 Copyright (C) 2017-2020 Carlos Campos, Richard Elvira, Juan J. Gómez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza." << endl <<
    "ORB-SLAM2 Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza." << endl <<
    "This program comes with ABSOLUTELY NO WARRANTY;" << endl  <<
    "This is free software, and you are welcome to redistribute it" << endl <<
    "under certain conditions. See LICENSE.txt." << endl << endl;

    cout << "Input sensor was set to: ";

    if(mSensor==MONOCULAR)
        cout << "Monocular" << endl;
    else if(mSensor==STEREO)
        cout << "Stereo" << endl;
    else if(mSensor==RGBD)
        cout << "RGB-D" << endl;
    else if(mSensor==IMU_MONOCULAR)
        cout << "Monocular-Inertial" << endl;
    else if(mSensor==IMU_STEREO)
        cout << "Stereo-Inertial" << endl;
    else if(mSensor==IMU_RGBD)
        cout << "RGB-D-Inertial" << endl;

    //Check settings file
    cv::FileStorage fsSettings(strSettingsFile.c_str(), cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
       cerr << "Failed to open settings file at: " << strSettingsFile << endl;
       exit(-1);
    }

    cv::FileNode node = fsSettings["File.version"];
    if(!node.empty() && node.isString() && node.string() == "1.0"){
        settings_ = new Settings(strSettingsFile,mSensor);

        mStrLoadAtlasFromFile = settings_->atlasLoadFile();
        mStrSaveAtlasToFile = settings_->atlasSaveFile();

        cout << (*settings_) << endl;
    }
    else{
        settings_ = nullptr;
        cv::FileNode node = fsSettings["System.LoadAtlasFromFile"];
        if(!node.empty() && node.isString())
        {
            mStrLoadAtlasFromFile = (string)node;
        }

        node = fsSettings["System.SaveAtlasToFile"];
        if(!node.empty() && node.isString())
        {
            mStrSaveAtlasToFile = (string)node;
        }
    }

    // An explicit constructor argument is useful to applications that keep
    // the lightweight visual map and the complete ORB-SLAM Atlas as separate
    // artifacts.  It intentionally overrides the settings-file value.
    if(!strAtlasLoadFile.empty())
        mStrLoadAtlasFromFile = strAtlasLoadFile;

    node = fsSettings["loopClosing"];
    bool activeLC = true;
    if(!node.empty())
    {
        activeLC = static_cast<int>(fsSettings["loopClosing"]) != 0;
    }

    mStrVocabularyFilePath = strVocFile;

    bool loadedAtlas = false;

    if(mStrLoadAtlasFromFile.empty())
    {
        //Load ORB Vocabulary
        cout << endl << "Loading ORB Vocabulary. This could take a while..." << endl;

        mpVocabulary = new ORBVocabulary();
        bool bVocLoad = mpVocabulary->loadFromTextFile(strVocFile);
        if(!bVocLoad)
        {
            cerr << "Wrong path to vocabulary. " << endl;
            cerr << "Falied to open at: " << strVocFile << endl;
            exit(-1);
        }
        cout << "Vocabulary loaded!" << endl << endl;

        //Create KeyFrame Database
        mpKeyFrameDatabase = new KeyFrameDatabase(*mpVocabulary);

        //Create the Atlas
        cout << "Initialization of Atlas from scratch " << endl;
        mpAtlas = new Atlas(0);
    }
    else
    {
        //Load ORB Vocabulary
        cout << endl << "Loading ORB Vocabulary. This could take a while..." << endl;

        mpVocabulary = new ORBVocabulary();
        bool bVocLoad = mpVocabulary->loadFromTextFile(strVocFile);
        if(!bVocLoad)
        {
            cerr << "Wrong path to vocabulary. " << endl;
            cerr << "Falied to open at: " << strVocFile << endl;
            exit(-1);
        }
        cout << "Vocabulary loaded!" << endl << endl;

        //Create KeyFrame Database
        mpKeyFrameDatabase = new KeyFrameDatabase(*mpVocabulary);

        cout << "Load File" << endl;

        // Load the file with an earlier session
        //clock_t start = clock();
        cout << "Initialization of Atlas from file: " << mStrLoadAtlasFromFile << endl;
        bool isRead = LoadAtlas(FileType::BINARY_FILE);

        if(!isRead)
        {
            cout << "Error to load the file, please try with other session file or vocabulary file" << endl;
            exit(-1);
        }
        //mpKeyFrameDatabase = new KeyFrameDatabase(*mpVocabulary);


        //cout << "KF in DB: " << mpKeyFrameDatabase->mnNumKFs << "; words: " << mpKeyFrameDatabase->mnNumWords << endl;

        loadedAtlas = true;

        mpAtlas->CreateNewMap();

        //clock_t timeElapsed = clock() - start;
        //unsigned msElapsed = timeElapsed / (CLOCKS_PER_SEC / 1000);
        //cout << "Binary file read in " << msElapsed << " ms" << endl;

        //usleep(10*1000*1000);
    }


    if (mSensor==IMU_STEREO || mSensor==IMU_MONOCULAR || mSensor==IMU_RGBD)
        mpAtlas->SetInertialSensor();

    //Create Drawers. These are used by the Viewer
    mpFrameDrawer = new FrameDrawer(mpAtlas);
    mpMapDrawer = new MapDrawer(mpAtlas, strSettingsFile, settings_);

    //Initialize the Tracking thread
    //(it will live in the main thread of execution, the one that called this constructor)
    cout << "Seq. Name: " << strSequence << endl;
    mpTracker = new Tracking(this, mpVocabulary, mpFrameDrawer, mpMapDrawer,
                             mpAtlas, mpKeyFrameDatabase, strSettingsFile, mSensor, settings_, strSequence);

    //Initialize the Local Mapping thread and launch
    mpLocalMapper = new LocalMapping(this, mpAtlas, mSensor==MONOCULAR || mSensor==IMU_MONOCULAR,
                                     mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD, strSequence);
    mptLocalMapping = new thread(&ORB_SLAM3::LocalMapping::Run,mpLocalMapper);
    mpLocalMapper->mInitFr = initFr;
    if(settings_)
        mpLocalMapper->mThFarPoints = settings_->thFarPoints();
    else
        mpLocalMapper->mThFarPoints = fsSettings["thFarPoints"];
    if(mpLocalMapper->mThFarPoints!=0)
    {
        cout << "Discard points further than " << mpLocalMapper->mThFarPoints << " m from current camera" << endl;
        mpLocalMapper->mbFarPoints = true;
    }
    else
        mpLocalMapper->mbFarPoints = false;

    //Initialize the Loop Closing thread and launch
    // mSensor!=MONOCULAR && mSensor!=IMU_MONOCULAR
    mpLoopCloser = new LoopClosing(mpAtlas, mpKeyFrameDatabase, mpVocabulary, mSensor!=MONOCULAR, activeLC); // mSensor!=MONOCULAR);
    mptLoopClosing = new thread(&ORB_SLAM3::LoopClosing::Run, mpLoopCloser);

    //Set pointers between threads
    mpTracker->SetLocalMapper(mpLocalMapper);
    mpTracker->SetLoopClosing(mpLoopCloser);

    mpLocalMapper->SetTracker(mpTracker);
    mpLocalMapper->SetLoopCloser(mpLoopCloser);

    mpLoopCloser->SetTracker(mpTracker);
    mpLoopCloser->SetLocalMapper(mpLocalMapper);

    //usleep(10*1000*1000);

    //Initialize the Viewer thread and launch
    if(bUseViewer)
    //if(false) // TODO
    {
        mpViewer = new Viewer(this, mpFrameDrawer,mpMapDrawer,mpTracker,strSettingsFile,settings_);
        mptViewer = new thread(&Viewer::Run, mpViewer);
        mpTracker->SetViewer(mpViewer);
        mpLoopCloser->mpViewer = mpViewer;
        mpViewer->both = mpFrameDrawer->both;
    }

    // Fix verbosity
    Verbose::SetTh(Verbose::VERBOSITY_QUIET);

}

Sophus::SE3f System::TrackStereo(const cv::Mat &imLeft, const cv::Mat &imRight, const double &timestamp, const vector<IMU::Point>& vImuMeas, string filename)
{
    ClearTrackingFrameSnapshot();
    if(mSensor!=STEREO && mSensor!=IMU_STEREO)
    {
        cerr << "ERROR: you called TrackStereo but input sensor was not set to Stereo nor Stereo-Inertial." << endl;
        exit(-1);
    }

    cv::Mat imLeftToFeed, imRightToFeed;
    if(settings_ && settings_->needToRectify()){
        cv::Mat M1l = settings_->M1l();
        cv::Mat M2l = settings_->M2l();
        cv::Mat M1r = settings_->M1r();
        cv::Mat M2r = settings_->M2r();

        cv::remap(imLeft, imLeftToFeed, M1l, M2l, cv::INTER_LINEAR);
        cv::remap(imRight, imRightToFeed, M1r, M2r, cv::INTER_LINEAR);
    }
    else if(settings_ && settings_->needToResize()){
        cv::resize(imLeft,imLeftToFeed,settings_->newImSize());
        cv::resize(imRight,imRightToFeed,settings_->newImSize());
    }
    else{
        imLeftToFeed = imLeft.clone();
        imRightToFeed = imRight.clone();
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_STEREO)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    // std::cout << "start GrabImageStereo" << std::endl;
    Sophus::SE3f Tcw = mpTracker->GrabImageStereo(imLeftToFeed,imRightToFeed,timestamp,filename);

    // std::cout << "out grabber" << std::endl;

    return Tcw;
}

Sophus::SE3f System::TrackRGBD(const cv::Mat &im, const cv::Mat &depthmap, const double &timestamp, const vector<IMU::Point>& vImuMeas, string filename)
{
    ClearTrackingFrameSnapshot();
    if(mSensor!=RGBD  && mSensor!=IMU_RGBD)
    {
        cerr << "ERROR: you called TrackRGBD but input sensor was not set to RGBD." << endl;
        exit(-1);
    }

    cv::Mat imToFeed = im.clone();
    cv::Mat imDepthToFeed = depthmap.clone();
    if(settings_ && settings_->needToResize()){
        cv::Mat resizedIm;
        cv::resize(im,resizedIm,settings_->newImSize());
        imToFeed = resizedIm;

        // Depth values are measurements, not image colors.  Nearest-neighbor
        // resizing avoids inventing values across object boundaries.
        cv::resize(depthmap,imDepthToFeed,settings_->newImSize(),
                   0.0, 0.0, cv::INTER_NEAREST);
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_RGBD)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    Sophus::SE3f Tcw = mpTracker->GrabImageRGBD(imToFeed,imDepthToFeed,timestamp,filename);

    return Tcw;
}

bool System::PrepareMonocularFeatures(const cv::Mat& im,
                                      const double& timestamp,
                                      MonocularFrameFeatures* output)
{
    if(!output || !mpTracker ||
       (mSensor != MONOCULAR && mSensor != IMU_MONOCULAR))
        return false;

    cv::Mat imToFeed = im.clone();
    if(settings_ && settings_->needToResize())
    {
        cv::Mat resizedIm;
        cv::resize(im, resizedIm, settings_->newImSize());
        imToFeed = resizedIm;
    }
    return mpTracker->PrepareMonocularFeatures(imToFeed, timestamp, output);
}

Sophus::SE3f System::TrackMonocular(const cv::Mat &im, const double &timestamp, const vector<IMU::Point>& vImuMeas, string filename, const MonocularFrameFeatures* preparedFeatures)
{

    ClearTrackingFrameSnapshot();

    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbShutDown)
            return Sophus::SE3f();
    }

    if(mSensor!=MONOCULAR && mSensor!=IMU_MONOCULAR)
    {
        cerr << "ERROR: you called TrackMonocular but input sensor was not set to Monocular nor Monocular-Inertial." << endl;
        exit(-1);
    }

    cv::Mat imToFeed = im.clone();
    if(settings_ && settings_->needToResize()){
        cv::Mat resizedIm;
        cv::resize(im,resizedIm,settings_->newImSize());
        imToFeed = resizedIm;
    }

    // Check mode change
    {
        unique_lock<mutex> lock(mMutexMode);
        if(mbActivateLocalizationMode)
        {
            mpLocalMapper->RequestStop();

            // Wait until Local Mapping has effectively stopped
            while(!mpLocalMapper->isStopped())
            {
                usleep(1000);
            }

            mpTracker->InformOnlyTracking(true);
            mbActivateLocalizationMode = false;
        }
        if(mbDeactivateLocalizationMode)
        {
            mpTracker->InformOnlyTracking(false);
            mpLocalMapper->Release();
            mbDeactivateLocalizationMode = false;
        }
    }

    // Check reset
    {
        unique_lock<mutex> lock(mMutexReset);
        if(mbReset)
        {
            mpTracker->Reset();
            mbReset = false;
            mbResetActiveMap = false;
        }
        else if(mbResetActiveMap)
        {
            cout << "SYSTEM-> Reseting active map in monocular case" << endl;
            mpTracker->ResetActiveMap();
            mbResetActiveMap = false;
        }
    }

    if (mSensor == System::IMU_MONOCULAR)
        for(size_t i_imu = 0; i_imu < vImuMeas.size(); i_imu++)
            mpTracker->GrabImuData(vImuMeas[i_imu]);

    Sophus::SE3f Tcw = mpTracker->GrabImageMonocular(
        imToFeed,timestamp,filename,preparedFeatures);

    return Tcw;
}

bool System::SetGlobalPosePrior(const GlobalPosePrior& prior)
{
    return mpTracker && mpTracker->SetGlobalPosePrior(prior);
}

void System::SetKeepLocalTrackAfterLoss(bool enabled)
{
    if(mpTracker)
        mpTracker->SetKeepLocalTrackAfterLoss(enabled);
}

void System::ClearGlobalPosePrior()
{
    if(mpTracker)
        mpTracker->ClearGlobalPosePrior();
}

bool System::ConsumeGlobalPosePrior(GlobalPosePrior* prior)
{
    return mpTracker && mpTracker->ConsumeGlobalPosePrior(prior);
}

bool System::QueueRelativeMapConstraint(
    const RelativeMapConstraint& constraint)
{
    return mpTracker && mpTracker->QueueRelativeMapConstraint(constraint);
}

void System::ClearRelativeMapConstraints()
{
    if(mpTracker)
        mpTracker->ClearRelativeMapConstraints();
}

bool System::ConsumeRelativeMapConstraint(
    RelativeMapConstraint* constraint)
{
    return mpTracker &&
           mpTracker->ConsumeRelativeMapConstraint(constraint);
}

bool System::QueueMapRelativeObservation(
    const MapVioBackend::MapAnchor& observation, uint64_t source_generation)
{
    return mpTracker && mpTracker->QueueMapRelativeObservation(
        observation, source_generation);
}

bool System::GetOnlineMapVioSnapshot(MapVioBackend::Result* output,
                                   bool include_history) const
{
    return mpTracker && mpTracker->GetOnlineMapVioSnapshot(output, include_history);
}

bool System::PopCompletedOnlineMapVioSnapshot(MapVioBackend::Result* output)
{
    return mpTracker && mpTracker->PopCompletedOnlineMapVioSnapshot(output);
}

bool System::FlushOnlineMapVio(std::string* error)
{
    return !mpTracker || mpTracker->FlushOnlineMapVio(error);
}

bool System::OptimizeFinalMapReprojections(int iterations, std::string* error)
{
    if(!isShutDown() || (mpLocalMapper && !mpLocalMapper->isFinished()) ||
       (mpLoopCloser && !mpLoopCloser->isFinished()) || iterations < 1) {
        if(error) *error = "final map reprojection BA requires stopped mapping workers";
        return false;
    }
    for(Map* map : mpAtlas->GetAllMaps()) {
        if(!map || map->IsBad() || !map->isImuInitialized()) continue;
        std::size_t keyframes = 0, pixels = 0;
        for(KeyFrame* keyframe : map->GetAllKeyFrames()) {
            GlobalPosePrior prior;
            if(!keyframe || keyframe->isBad() || !keyframe->GetGlobalPosePrior(&prior) ||
               !prior.observations_only || prior.map_id != map->GetId() ||
               prior.coordinate_revision != map->GetCoordinateRevisionEpoch()) continue;
            ++keyframes; pixels += prior.observations.size();
        }
        if(keyframes < 2 || pixels < 12) continue;
        const auto start = std::chrono::steady_clock::now();
        const int changeBefore = map->GetMapChangeIndex();
        Optimizer::FullInertialBA(map, iterations);
        if(map->GetMapChangeIndex() == changeBefore) {
            if(error) *error = "final map reprojection BA rejected its final measurement/state checks";
            return false;
        }
        {
            unique_lock<mutex> mapLock(map->mMutexMapUpdate);
            map->InformCoordinateRevision();
        }
        std::cout << "[System] final map reprojection BA: map=" << map->GetId()
                  << " keyframes=" << keyframes << " map_pixels=" << pixels
                  << " iterations=" << iterations << " elapsed_ms="
                  << std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start).count() << std::endl;
    }
    if(error) error->clear();
    return true;
}



void System::ActivateLocalizationMode()
{
    unique_lock<mutex> lock(mMutexMode);
    mbActivateLocalizationMode = true;
}

void System::DeactivateLocalizationMode()
{
    unique_lock<mutex> lock(mMutexMode);
    mbDeactivateLocalizationMode = true;
}

bool System::MapChanged()
{
    static int n=0;
    int curn = mpAtlas->GetLastBigChangeIdx();
    if(n<curn)
    {
        n=curn;
        return true;
    }
    else
        return false;
}

void System::Reset()
{
    unique_lock<mutex> lock(mMutexReset);
    mbReset = true;
}

void System::ResetActiveMap()
{
    unique_lock<mutex> lock(mMutexReset);
    mbResetActiveMap = true;
}

void System::Shutdown()
{
    unique_lock<mutex> worldTransformLock(mMutexWorldTransform);
    bool bAlreadyShutdown = false;
    {
        unique_lock<mutex> lock(mMutexReset);
        bAlreadyShutdown = mbShutDown;
        mbShutDown = true;
    }

    if(!bAlreadyShutdown)
        cout << "Shutdown" << endl;

    if(mpLocalMapper)
        mpLocalMapper->RequestFinish();
    if(mpLoopCloser)
        mpLoopCloser->RequestFinish();

    const bool bCalledFromViewer =
        mptViewer && mptViewer->joinable() &&
        std::this_thread::get_id() == mptViewer->get_id();
    if(mpViewer)
    {
        mpViewer->RequestFinish();
    }

    // Wait until all thread have effectively stopped
    while((mpLocalMapper && !mpLocalMapper->isFinished()) ||
          (mpLoopCloser && !mpLoopCloser->isFinished()) ||
          (mpViewer && !bCalledFromViewer && !mpViewer->isFinished()))
    {
        usleep(5000);
    }

    const std::thread::id currentThread = std::this_thread::get_id();
    if(mptLocalMapping && mptLocalMapping->joinable() &&
       currentThread != mptLocalMapping->get_id())
        mptLocalMapping->join();
    if(mptLoopClosing && mptLoopClosing->joinable() &&
       currentThread != mptLoopClosing->get_id())
        mptLoopClosing->join();
    if(mptViewer && mptViewer->joinable() &&
       currentThread != mptViewer->get_id())
        mptViewer->join();

    if(!mStrSaveAtlasToFile.empty())
    {
        Verbose::PrintMess("Atlas saving to file " + mStrSaveAtlasToFile, Verbose::VERBOSITY_NORMAL);
        SaveAtlas(FileType::BINARY_FILE);
    }

#ifdef REGISTER_TIMES
    mpTracker->PrintTimeStats();
#endif


}

bool System::isShutDown() {
    unique_lock<mutex> lock(mMutexReset);
    return mbShutDown;
}

void System::SaveTrajectoryTUM(const string &filename,
                               bool normalizeToFirstKeyframe)
{
    cout << endl << "Saving camera trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryTUM cannot be used for monocular." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Standard exports put the first keyframe at the origin. Dense maps stay
    // in the atlas world frame, so map-evaluation exports can retain that
    // native frame instead.
    const Sophus::SE3f Two = normalizeToFirstKeyframe
        ? vpKFs[0]->GetPoseInverse() : Sophus::SE3f();

    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();
    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        if(*lbL)
            continue;

        KeyFrame* pKF = *lRit;

        Sophus::SE3f Trw;

        if(!(*lit).matrix().allFinite() ||
           !ResolveTrajectoryReferencePose(pKF, nullptr, &Trw))
            continue;
        Trw = Trw * Two;

        Sophus::SE3f Tcw = (*lit) * Trw;
        Sophus::SE3f Twc = Tcw.inverse();

        Eigen::Vector3f twc = Twc.translation();
        Eigen::Quaternionf q = Twc.unit_quaternion();

        f << setprecision(6) << *lT << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
    }
    f.close();
    // cout << endl << "trajectory saved!" << endl;
}

void System::SaveKeyFrameTrajectoryTUM(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

       // pKF->SetPose(pKF->GetPose()*Two);

        if(pKF->isBad())
            continue;

        Sophus::SE3f Twc = pKF->GetPoseInverse();
        Eigen::Quaternionf q = Twc.unit_quaternion();
        Eigen::Vector3f t = Twc.translation();
        f << setprecision(6) << pKF->mTimeStamp << setprecision(7) << " " << t(0) << " " << t(1) << " " << t(2)
          << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

    }

    f.close();
}

void System::SaveTrajectoryEuRoC(const string &filename)
{

    cout << endl << "Saving trajectory to " << filename << " ..." << endl;
    /*if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryEuRoC cannot be used for monocular." << endl;
        return;
    }*/

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    int numMaxKFs = 0;
    Map* pBiggerMap;
    std::cout << "There are " << std::to_string(vpMaps.size()) << " maps in the atlas" << std::endl;
    for(Map* pMap :vpMaps)
    {
        std::cout << "  Map " << std::to_string(pMap->GetId()) << " has " << std::to_string(pMap->GetAllKeyFrames().size()) << " KFs" << std::endl;
        if(pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Twb; // Can be word to cam0 or world to b depending on IMU or not.
    if (mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD)
        Twb = vpKFs[0]->GetImuPose();
    else
        Twb = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    // cout << "file open" << endl;
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();

    //cout << "size mlpReferences: " << mpTracker->mlpReferences.size() << endl;
    //cout << "size mlRelativeFramePoses: " << mpTracker->mlRelativeFramePoses.size() << endl;
    //cout << "size mpTracker->mlFrameTimes: " << mpTracker->mlFrameTimes.size() << endl;
    //cout << "size mpTracker->mlbLost: " << mpTracker->mlbLost.size() << endl;


    for(auto lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        //cout << "1" << endl;
        if(*lbL)
            continue;


        KeyFrame* pKF = *lRit;
        //cout << "KF: " << pKF->mnId << endl;

        Sophus::SE3f Trw;

        if(!(*lit).matrix().allFinite() ||
           !ResolveTrajectoryReferencePose(pKF, pBiggerMap, &Trw, &pKF))
            continue;
        Trw = Trw * Twb; // camera-from-first-body reference

        // cout << "4" << endl;

        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = (pKF->mImuCalib.mTbc * (*lit) * Trw).inverse();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
        else
        {
            Sophus::SE3f Twc = ((*lit)*Trw).inverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f twc = Twc.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }

        // cout << "5" << endl;
    }
    //cout << "end saving trajectory" << endl;
    f.close();
    cout << endl << "End of saving trajectory to " << filename << " ..." << endl;
}

void System::SaveTrajectoryEuRoC(const string &filename, Map* pMap)
{

    cout << endl << "Saving trajectory of map " << pMap->GetId() << " to " << filename << " ..." << endl;
    /*if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryEuRoC cannot be used for monocular." << endl;
        return;
    }*/

    int numMaxKFs = 0;

    vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Twb; // Can be word to cam0 or world to b dependingo on IMU or not.
    if (mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD)
        Twb = vpKFs[0]->GetImuPose();
    else
        Twb = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    // cout << "file open" << endl;
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();

    //cout << "size mlpReferences: " << mpTracker->mlpReferences.size() << endl;
    //cout << "size mlRelativeFramePoses: " << mpTracker->mlRelativeFramePoses.size() << endl;
    //cout << "size mpTracker->mlFrameTimes: " << mpTracker->mlFrameTimes.size() << endl;
    //cout << "size mpTracker->mlbLost: " << mpTracker->mlbLost.size() << endl;


    for(auto lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        //cout << "1" << endl;
        if(*lbL)
            continue;


        KeyFrame* pKF = *lRit;
        //cout << "KF: " << pKF->mnId << endl;

        Sophus::SE3f Trw;

        if(!(*lit).matrix().allFinite() ||
           !ResolveTrajectoryReferencePose(pKF, pMap, &Trw, &pKF))
            continue;
        Trw = Trw * Twb; // camera-from-first-body reference

        // cout << "4" << endl;

        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = (pKF->mImuCalib.mTbc * (*lit) * Trw).inverse();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
        else
        {
            Sophus::SE3f Twc = ((*lit)*Trw).inverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f twc = Twc.translation();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }

        // cout << "5" << endl;
    }
    //cout << "end saving trajectory" << endl;
    f.close();
    cout << endl << "End of saving trajectory to " << filename << " ..." << endl;
}

/*void System::SaveTrajectoryEuRoC(const string &filename)
{

    cout << endl << "Saving trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryEuRoC cannot be used for monocular." << endl;
        return;
    }

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap;
    int numMaxKFs = 0;
    for(Map* pMap :vpMaps)
    {
        if(pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Twb; // Can be word to cam0 or world to b dependingo on IMU or not.
    if (mSensor==IMU_MONOCULAR || mSensor==IMU_STEREO || mSensor==IMU_RGBD)
        Twb = vpKFs[0]->GetImuPose_();
    else
        Twb = vpKFs[0]->GetPoseInverse_();

    ofstream f;
    f.open(filename.c_str());
    // cout << "file open" << endl;
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    list<bool>::iterator lbL = mpTracker->mlbLost.begin();

    //cout << "size mlpReferences: " << mpTracker->mlpReferences.size() << endl;
    //cout << "size mlRelativeFramePoses: " << mpTracker->mlRelativeFramePoses.size() << endl;
    //cout << "size mpTracker->mlFrameTimes: " << mpTracker->mlFrameTimes.size() << endl;
    //cout << "size mpTracker->mlbLost: " << mpTracker->mlbLost.size() << endl;


    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++, lbL++)
    {
        //cout << "1" << endl;
        if(*lbL)
            continue;


        KeyFrame* pKF = *lRit;
        //cout << "KF: " << pKF->mnId << endl;

        Sophus::SE3f Trw;

        // If the reference keyframe was culled, traverse the spanning tree to get a suitable keyframe.
        if (!pKF)
            continue;

        //cout << "2.5" << endl;

        while(pKF->isBad())
        {
            //cout << " 2.bad" << endl;
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
            //cout << "--Parent KF: " << pKF->mnId << endl;
        }

        if(!pKF || pKF->GetMap() != pBiggerMap)
        {
            //cout << "--Parent KF is from another map" << endl;
            continue;
        }

        //cout << "3" << endl;

        Trw = Trw * pKF->GetPose()*Twb; // Tcp*Tpw*Twb0=Tcb0 where b0 is the new world reference

        // cout << "4" << endl;


        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Tbw = pKF->mImuCalib.Tbc_ * (*lit) * Trw;
            Sophus::SE3f Twb = Tbw.inverse();

            Eigen::Vector3f twb = Twb.translation();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
        else
        {
            Sophus::SE3f Tcw = (*lit) * Trw;
            Sophus::SE3f Twc = Tcw.inverse();

            Eigen::Vector3f twc = Twc.translation();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            f << setprecision(6) << 1e9*(*lT) << " " <<  setprecision(9) << twc(0) << " " << twc(1) << " " << twc(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }

        // cout << "5" << endl;
    }
    //cout << "end saving trajectory" << endl;
    f.close();
    cout << endl << "End of saving trajectory to " << filename << " ..." << endl;
}*/


/*void System::SaveKeyFrameTrajectoryEuRoC_old(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap;
    int numMaxKFs = 0;
    for(Map* pMap :vpMaps)
    {
        if(pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

       // pKF->SetPose(pKF->GetPose()*Two);

        if(pKF->isBad())
            continue;
        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            cv::Mat R = pKF->GetImuRotation().t();
            vector<float> q = Converter::toQuaternion(R);
            cv::Mat twb = pKF->GetImuPosition();
            f << setprecision(6) << 1e9*pKF->mTimeStamp  << " " <<  setprecision(9) << twb.at<float>(0) << " " << twb.at<float>(1) << " " << twb.at<float>(2) << " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << endl;

        }
        else
        {
            cv::Mat R = pKF->GetRotation();
            vector<float> q = Converter::toQuaternion(R);
            cv::Mat t = pKF->GetCameraCenter();
            f << setprecision(6) << 1e9*pKF->mTimeStamp << " " <<  setprecision(9) << t.at<float>(0) << " " << t.at<float>(1) << " " << t.at<float>(2) << " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << endl;
        }
    }
    f.close();
}*/

void System::SaveKeyFrameTrajectoryEuRoC(const string &filename)
{
    cout << endl << "Saving keyframe trajectory to " << filename << " ..." << endl;

    vector<Map*> vpMaps = mpAtlas->GetAllMaps();
    Map* pBiggerMap;
    int numMaxKFs = 0;
    for(Map* pMap :vpMaps)
    {
        if(pMap && pMap->GetAllKeyFrames().size() > numMaxKFs)
        {
            numMaxKFs = pMap->GetAllKeyFrames().size();
            pBiggerMap = pMap;
        }
    }

    if(!pBiggerMap)
    {
        std::cout << "There is not a map!!" << std::endl;
        return;
    }

    vector<KeyFrame*> vpKFs = pBiggerMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

       // pKF->SetPose(pKF->GetPose()*Two);

        if(!pKF || pKF->isBad())
            continue;
        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = pKF->GetImuPose();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp  << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

        }
        else
        {
            Sophus::SE3f Twc = pKF->GetPoseInverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f t = Twc.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp << " " <<  setprecision(9) << t(0) << " " << t(1) << " " << t(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
    }
    f.close();
}

void System::SaveKeyFrameTrajectoryEuRoC(const string &filename, Map* pMap)
{
    cout << endl << "Saving keyframe trajectory of map " << pMap->GetId() << " to " << filename << " ..." << endl;

    vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    for(size_t i=0; i<vpKFs.size(); i++)
    {
        KeyFrame* pKF = vpKFs[i];

        if(!pKF || pKF->isBad())
            continue;
        if (mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO || mSensor==IMU_RGBD)
        {
            Sophus::SE3f Twb = pKF->GetImuPose();
            Eigen::Quaternionf q = Twb.unit_quaternion();
            Eigen::Vector3f twb = Twb.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp  << " " <<  setprecision(9) << twb(0) << " " << twb(1) << " " << twb(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

        }
        else
        {
            Sophus::SE3f Twc = pKF->GetPoseInverse();
            Eigen::Quaternionf q = Twc.unit_quaternion();
            Eigen::Vector3f t = Twc.translation();
            f << setprecision(6) << 1e9*pKF->mTimeStamp << " " <<  setprecision(9) << t(0) << " " << t(1) << " " << t(2) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;
        }
    }
    f.close();
}

/*void System::SaveTrajectoryKITTI(const string &filename)
{
    cout << endl << "Saving camera trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryKITTI cannot be used for monocular." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    cv::Mat Two = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    for(list<cv::Mat>::iterator lit=mpTracker->mlRelativeFramePoses.begin(), lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++)
    {
        ORB_SLAM3::KeyFrame* pKF = *lRit;

        cv::Mat Trw = cv::Mat::eye(4,4,CV_32F);

        while(pKF->isBad())
        {
            Trw = Trw * Converter::toCvMat(pKF->mTcp.matrix());
            pKF = pKF->GetParent();
        }

        Trw = Trw * pKF->GetPoseCv() * Two;

        cv::Mat Tcw = (*lit)*Trw;
        cv::Mat Rwc = Tcw.rowRange(0,3).colRange(0,3).t();
        cv::Mat twc = -Rwc*Tcw.rowRange(0,3).col(3);

        f << setprecision(9) << Rwc.at<float>(0,0) << " " << Rwc.at<float>(0,1)  << " " << Rwc.at<float>(0,2) << " "  << twc.at<float>(0) << " " <<
             Rwc.at<float>(1,0) << " " << Rwc.at<float>(1,1)  << " " << Rwc.at<float>(1,2) << " "  << twc.at<float>(1) << " " <<
             Rwc.at<float>(2,0) << " " << Rwc.at<float>(2,1)  << " " << Rwc.at<float>(2,2) << " "  << twc.at<float>(2) << endl;
    }
    f.close();
}*/

void System::SaveTrajectoryKITTI(const string &filename)
{
    cout << endl << "Saving camera trajectory to " << filename << " ..." << endl;
    if(mSensor==MONOCULAR)
    {
        cerr << "ERROR: SaveTrajectoryKITTI cannot be used for monocular." << endl;
        return;
    }

    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();
    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    // After a loop closure the first keyframe might not be at the origin.
    Sophus::SE3f Tow = vpKFs[0]->GetPoseInverse();

    ofstream f;
    f.open(filename.c_str());
    f << fixed;

    // Frame pose is stored relative to its reference keyframe (which is optimized by BA and pose graph).
    // We need to get first the keyframe pose and then concatenate the relative transformation.
    // Frames not localized (tracking failure) are not saved.

    // For each frame we have a reference keyframe (lRit), the timestamp (lT) and a flag
    // which is true when tracking failed (lbL).
    list<ORB_SLAM3::KeyFrame*>::iterator lRit = mpTracker->mlpReferences.begin();
    list<double>::iterator lT = mpTracker->mlFrameTimes.begin();
    for(list<Sophus::SE3f>::iterator lit=mpTracker->mlRelativeFramePoses.begin(),
        lend=mpTracker->mlRelativeFramePoses.end();lit!=lend;lit++, lRit++, lT++)
    {
        ORB_SLAM3::KeyFrame* pKF = *lRit;

        Sophus::SE3f Trw;

        if(!(*lit).matrix().allFinite() ||
           !ResolveTrajectoryReferencePose(pKF, nullptr, &Trw))
            continue;
        Trw = Trw * Tow;

        Sophus::SE3f Tcw = (*lit) * Trw;
        Sophus::SE3f Twc = Tcw.inverse();
        Eigen::Matrix3f Rwc = Twc.rotationMatrix();
        Eigen::Vector3f twc = Twc.translation();

        f << setprecision(9) << Rwc(0,0) << " " << Rwc(0,1)  << " " << Rwc(0,2) << " "  << twc(0) << " " <<
             Rwc(1,0) << " " << Rwc(1,1)  << " " << Rwc(1,2) << " "  << twc(1) << " " <<
             Rwc(2,0) << " " << Rwc(2,1)  << " " << Rwc(2,2) << " "  << twc(2) << endl;
    }
    f.close();
}


void System::SaveDebugData(const int &initIdx)
{
    // 0. Save initialization trajectory
    SaveTrajectoryEuRoC("init_FrameTrajectoy_" +to_string(mpLocalMapper->mInitSect)+ "_" + to_string(initIdx)+".txt");

    // 1. Save scale
    ofstream f;
    f.open("init_Scale_" + to_string(mpLocalMapper->mInitSect) + ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mScale << endl;
    f.close();

    // 2. Save gravity direction
    f.open("init_GDir_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mRwg(0,0) << "," << mpLocalMapper->mRwg(0,1) << "," << mpLocalMapper->mRwg(0,2) << endl;
    f << mpLocalMapper->mRwg(1,0) << "," << mpLocalMapper->mRwg(1,1) << "," << mpLocalMapper->mRwg(1,2) << endl;
    f << mpLocalMapper->mRwg(2,0) << "," << mpLocalMapper->mRwg(2,1) << "," << mpLocalMapper->mRwg(2,2) << endl;
    f.close();

    // 3. Save computational cost
    f.open("init_CompCost_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mCostTime << endl;
    f.close();

    // 4. Save biases
    f.open("init_Biases_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mbg(0) << "," << mpLocalMapper->mbg(1) << "," << mpLocalMapper->mbg(2) << endl;
    f << mpLocalMapper->mba(0) << "," << mpLocalMapper->mba(1) << "," << mpLocalMapper->mba(2) << endl;
    f.close();

    // 5. Save covariance matrix
    f.open("init_CovMatrix_" +to_string(mpLocalMapper->mInitSect)+ "_" +to_string(initIdx)+".txt", ios_base::app);
    f << fixed;
    for(int i=0; i<mpLocalMapper->mcovInertial.rows(); i++)
    {
        for(int j=0; j<mpLocalMapper->mcovInertial.cols(); j++)
        {
            if(j!=0)
                f << ",";
            f << setprecision(15) << mpLocalMapper->mcovInertial(i,j);
        }
        f << endl;
    }
    f.close();

    // 6. Save initialization time
    f.open("init_Time_" +to_string(mpLocalMapper->mInitSect)+ ".txt", ios_base::app);
    f << fixed;
    f << mpLocalMapper->mInitTime << endl;
    f.close();
}


int System::GetTrackingState()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackingState;
}

uint64_t System::GetVisualRecoveryEpoch()
{
    unique_lock<mutex> lock(mMutexState);
    return mVisualRecoveryEpoch;
}

IMU::Calib System::GetImuCalibration() const
{
    if(!mpTracker || !mpTracker->mpImuCalib)
        return IMU::Calib();
    return *mpTracker->mpImuCalib;
}

GeometricCamera* System::GetTrackingCamera() const
{
    return mpTracker ? mpTracker->mpCamera : nullptr;
}

vector<MapPoint*> System::GetTrackedMapPoints()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackedMapPoints;
}

vector<cv::KeyPoint> System::GetTrackedKeyPointsUn()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackedKeyPointsUn;
}

cv::Mat System::GetTrackedDescriptors()
{
    unique_lock<mutex> lock(mMutexState);
    return mTrackedDescriptors.clone();
}

void System::ClearTrackingFrameSnapshot()
{
    unique_lock<mutex> stateLock(mMutexState);
    mTrackingFrameSnapshot = TrackingFrameSnapshot();
    mTrackingState = 0;
    mTrackedMapPoints.clear();
    mTrackedKeyPointsUn.clear();
    mTrackedDescriptors.release();
}

void System::PublishTrackingFrameSnapshotLocked(
    Map* map, const Sophus::SE3f* backendPose)
{
    TrackingFrameSnapshot snapshot;
    snapshot.frame_id = mpTracker->mCurrentFrame.mnId;
    if(KeyFrame* keyframe = mpTracker->GetLastKeyFrame())
        snapshot.last_keyframe_id = keyframe->mnId;
    if(!map || !mpAtlas || !mpAtlas->IsCurrentMap(map))
        return;

    // The caller holds map->mMutexMapUpdate. Publish takes mMutexState only
    // after every map-backed value has been copied.
    // Once Tracking has adopted the Atlas into the persistent reference
    // world, its current frame is the authoritative pose.  The finalized
    // relative-pose lists are intentionally kept for backend diagnostics,
    // but rebuilding a pose from those lists here can reintroduce the old
    // local coordinate chain after an Atlas correction.
    const bool trackerPersistentPose =
        mpTracker->mCurrentFrame.persistent_map_pose_valid &&
        mpTracker->mCurrentFrame.isSet() &&
        mpTracker->mCurrentFrame.GetPose().matrix().allFinite();
    snapshot.pose_valid = trackerPersistentPose || backendPose != nullptr ||
                          mpTracker->mCurrentFrame.isSet();
    snapshot.pose_is_unverified_hold =
        snapshot.pose_valid && mpTracker->mbCurrentPoseHeldThisFrame;
    if(snapshot.pose_valid)
    {
        snapshot.camera_from_local = trackerPersistentPose
            ? mpTracker->mCurrentFrame.GetPose()
            : (backendPose ? *backendPose : mpTracker->mCurrentFrame.GetPose());
        snapshot.pose_valid =
            snapshot.camera_from_local.matrix().allFinite();
    }
    snapshot.tracking_state = mpTracker->mState;
    snapshot.visual_recovery_epoch = mpTracker->GetVisualRecoveryEpoch();
    snapshot.map = map;
    snapshot.map_id = map->GetId();
    snapshot.coordinate_revision = map->GetCoordinateRevisionEpoch();
    snapshot.map_has_keyframes = map->KeyFramesInMap() > 0;
    if(snapshot.map_has_keyframes)
        snapshot.initial_keyframe_id = map->GetInitKFid();
    snapshot.imu_initialized = map->isImuInitialized();
    snapshot.imu_ba1 = map->GetIniertialBA1();
    snapshot.imu_ba2 = map->GetIniertialBA2();
    snapshot.external_world_installed = map->IsExternalWorldInstalled();
    snapshot.gravity_world = map->GetGravity();
    snapshot.velocity_valid = mpTracker->mCurrentFrame.HasVelocity();
    if(snapshot.velocity_valid)
        snapshot.velocity = mpTracker->mCurrentFrame.GetVelocity();
    snapshot.velocity_valid = snapshot.velocity_valid && snapshot.velocity.allFinite();
    snapshot.imu_bias = mpTracker->mCurrentFrame.mImuBias;
    snapshot.imu_bias_valid =
        std::isfinite(snapshot.imu_bias.bax) &&
        std::isfinite(snapshot.imu_bias.bay) &&
        std::isfinite(snapshot.imu_bias.baz) &&
        std::isfinite(snapshot.imu_bias.bwx) &&
        std::isfinite(snapshot.imu_bias.bwy) &&
        std::isfinite(snapshot.imu_bias.bwz);
    if(mpTracker->mCurrentFrame.mpImuPreintegratedFrame)
        snapshot.imu_from_previous.reset(
            new IMU::Preintegrated(
                mpTracker->mCurrentFrame.mpImuPreintegratedFrame));
    snapshot.persistent_map_pose_valid =
        mpTracker->mCurrentFrame.persistent_map_pose_valid;
    snapshot.persistent_map_id =
        mpTracker->mCurrentFrame.persistent_map_id;
    snapshot.persistent_map_revision =
        mpTracker->mCurrentFrame.persistent_map_revision;
    snapshot.global_pose_prior_consumed =
        mpTracker->mbGlobalPosePriorConsumedThisFrame;
    snapshot.global_pose_prior_accepted =
        mpTracker->mbGlobalPosePriorAcceptedThisFrame;
    snapshot.global_pose_prior_optimized =
        mpTracker->mbGlobalPosePriorOptimizedThisFrame;
    snapshot.global_pose_prior_applied =
        mpTracker->mbGlobalPosePriorAppliedThisFrame;
    snapshot.global_pose_prior_delta_tested =
        mpTracker->mbGlobalPosePriorDeltaTestedThisFrame;
    snapshot.global_pose_prior_delta_within_limit =
        mpTracker->mbGlobalPosePriorDeltaWithinLimitThisFrame;
    snapshot.global_pose_prior_translation_delta_m =
        mpTracker->mGlobalPosePriorTranslationDeltaMThisFrame;
    snapshot.global_pose_prior_rotation_delta_rad =
        mpTracker->mGlobalPosePriorRotationDeltaRadThisFrame;
    snapshot.global_pose_prior_frame_id =
        mpTracker->mnGlobalPosePriorFrameIdThisFrame;
    snapshot.relative_map_constraint_consumed =
        mpTracker->mbRelativeMapConstraintConsumedThisFrame;
    snapshot.relative_map_constraint_accepted =
        mpTracker->mbRelativeMapConstraintAcceptedThisFrame;
    snapshot.relative_map_constraint_optimized =
        mpTracker->mbRelativeMapConstraintOptimizedThisFrame;
    snapshot.relative_map_constraint_applied =
        mpTracker->mbRelativeMapConstraintAppliedThisFrame;
    snapshot.relative_map_constraint_recovery_attempted =
        mpTracker->mbRelativeMapConstraintRecoveryAttemptedThisFrame;
    snapshot.relative_map_constraint_recovery_applied =
        mpTracker->mbRelativeMapConstraintRecoveryAppliedThisFrame;
    snapshot.relative_map_constraint_translation_residual_before_m =
        mpTracker->mRelativeMapConstraintTranslationResidualBeforeMThisFrame;
    snapshot.relative_map_constraint_translation_residual_after_m =
        mpTracker->mRelativeMapConstraintTranslationResidualAfterMThisFrame;
    snapshot.relative_map_constraint_rotation_residual_before_rad =
        mpTracker->mRelativeMapConstraintRotationResidualBeforeRadThisFrame;
    snapshot.relative_map_constraint_rotation_residual_after_rad =
        mpTracker->mRelativeMapConstraintRotationResidualAfterRadThisFrame;
    snapshot.relative_map_constraint_previous_frame_id =
        mpTracker->mnRelativeMapConstraintPreviousFrameId;
    snapshot.relative_map_constraint_current_frame_id =
        mpTracker->mnRelativeMapConstraintCurrentFrameId;
    snapshot.global_map_optimization =
        mpTracker->mCurrentFrame.global_map_optimization;
    snapshot.keypoints = mpTracker->mCurrentFrame.mvKeysUn;
    snapshot.descriptors = mpTracker->mCurrentFrame.mDescriptors.clone();

    const vector<MapPoint*>& mapPoints =
        mpTracker->mCurrentFrame.mvpMapPoints;
    snapshot.landmarks.resize(mapPoints.size());
    for(size_t index = 0; index < mapPoints.size(); ++index)
    {
        MapPoint* point = mapPoints[index];
        TrackedLandmarkSnapshot& landmark = snapshot.landmarks[index];
        landmark.present = point != nullptr;
        if(!point || point->GetMap() != map || point->isBad())
            continue;

        landmark.position = point->GetWorldPos();
        if(!landmark.position.allFinite())
            continue;
        landmark.id = static_cast<uint64_t>(point->mnId);
        landmark.observations = point->Observations();
        const std::map<KeyFrame*, std::tuple<int, int>> observations =
            point->GetObservations();
        landmark.camera_centers.reserve(observations.size());
        landmark.camera_group_ids.reserve(observations.size());
        for(const auto& observation : observations)
        {
            KeyFrame* keyFrame = observation.first;
            if(!keyFrame || keyFrame->GetMap() != map || keyFrame->isBad())
                continue;
            const Eigen::Vector3f center = keyFrame->GetCameraCenter();
            if(!center.allFinite())
                continue;
            landmark.camera_centers.push_back(center);
            landmark.camera_group_ids.push_back(
                static_cast<uint64_t>(keyFrame->mnId));
        }
        landmark.valid = point->GetMap() == map;
    }

    // A coordinate revision can only change while holding mapLock. These
    // checks also reject a map ID mutation or an Atlas switch during capture.
    if(!mpAtlas->IsCurrentMap(map) ||
       map->GetId() != snapshot.map_id ||
       map->GetCoordinateRevisionEpoch() != snapshot.coordinate_revision)
        return;

    snapshot.valid = true;
    unique_lock<mutex> stateLock(mMutexState);
    mTrackingState = snapshot.tracking_state;
    mTrackedMapPoints = mapPoints;
    mTrackedKeyPointsUn = snapshot.keypoints;
    mTrackedDescriptors = snapshot.descriptors.clone();
    mVisualRecoveryEpoch = snapshot.visual_recovery_epoch;
    mTrackingFrameSnapshot = std::move(snapshot);
}

TrackingFrameSnapshot System::GetTrackingFrameSnapshot()
{
    unique_lock<mutex> stateLock(mMutexState);
    TrackingFrameSnapshot snapshot = mTrackingFrameSnapshot;
    snapshot.descriptors = mTrackingFrameSnapshot.descriptors.clone();
    return snapshot;
}

bool System::LockTrackingFrameSnapshotIfCurrent(
    const TrackingFrameSnapshot& snapshot,
    std::unique_lock<std::mutex>* mapLock)
{
    if(!mapLock || mapLock->owns_lock() || !snapshot.valid ||
       !snapshot.map || !mpAtlas)
        return false;
    Map* map = snapshot.map;
    // Never hold mMutexState here. The global order is map update -> state.
    unique_lock<mutex> candidateLock(map->mMutexMapUpdate);
    const bool current = mpAtlas->IsCurrentMap(map) &&
                         map->GetId() == snapshot.map_id &&
                         map->GetCoordinateRevisionEpoch() ==
                             snapshot.coordinate_revision;
    if(current)
        *mapLock = std::move(candidateLock);
    return current;
}

bool System::ApplyGlobalMapTransform(
    const Sophus::SE3f& map_from_local,
    float scale,
    Map* expected_map,
    unsigned long expected_map_id,
    uint64_t expected_coordinate_revision,
    bool loop_closing_already_paused,
    bool local_mapping_already_paused,
    bool reinitialize_inertial)
{
    unique_lock<mutex> worldTransformLock(mMutexWorldTransform);
    {
        unique_lock<mutex> resetLock(mMutexReset);
        if(mbShutDown)
            return false;
    }

    const bool inertialSensor =
        mSensor == IMU_MONOCULAR || mSensor == IMU_STEREO ||
        mSensor == IMU_RGBD;
    if(!mpAtlas || !mpTracker ||
       !IsGlobalMapTransformRequestValid(
           map_from_local, scale, inertialSensor, reinitialize_inertial,
           expected_map, expected_map_id, expected_coordinate_revision))
        return false;

    Map* map = expected_map ? expected_map : mpAtlas->PeekCurrentMap();
    if(!map)
        return false;

    // Loop closing may spend substantial time computing a correction before
    // it takes the map mutex. Pause it at an operation boundary and join any
    // asynchronous global BA, otherwise an old-generation result could be
    // published after this transform. Local Mapping is stopped separately so
    // it cannot insert a keyframe while the Atlas is being moved.
    const bool pauseLoopClosing = mpLoopCloser != nullptr &&
                                  !loop_closing_already_paused;
    if(pauseLoopClosing)
    {
        mpLoopCloser->RequestPause();
        mpLoopCloser->AbortGlobalBundleAdjustment();
    }

    const bool hadLocalMappingStopped = local_mapping_already_paused ||
        !mpLocalMapper || mpLocalMapper->isStopped() ||
        mpLocalMapper->isFinished();
    if(mpLocalMapper && !hadLocalMappingStopped)
    {
        mpLocalMapper->RequestStop();
        while(!mpLocalMapper->isStopped() && !mpLocalMapper->isFinished())
            usleep(1000);
    }

    bool applied = false;
    {
        unique_lock<mutex> updateLock(map->mMutexMapUpdate);
        const bool mapIdMatches =
            expected_map_id == std::numeric_limits<unsigned long>::max() ||
            map->GetId() == expected_map_id;
        const bool coordinateRevisionMatches =
            expected_coordinate_revision ==
                std::numeric_limits<uint64_t>::max() ||
            map->GetCoordinateRevisionEpoch() ==
                expected_coordinate_revision;
        if(mpAtlas->IsCurrentMap(map) && mapIdMatches &&
           coordinateRevisionMatches)
        {
            map->ApplyScaledRotation(map_from_local, scale,
                                     std::abs(scale - 1.0f) > 1e-6f);
            mpTracker->ApplyWorldSimilarity(map_from_local, scale);
            map->MarkExternalWorldInstalled();
            if(inertialSensor && reinitialize_inertial)
            {
                map->ResetInertialInitialization();
                mpTracker->ResetImuForVisualMetricWorld();
            }
            PublishTrackingFrameSnapshotLocked(map);
            applied = true;
        }
    }

    if(mpLocalMapper && !hadLocalMappingStopped &&
       !mpLocalMapper->isFinished())
        mpLocalMapper->Release();
    if(pauseLoopClosing)
        mpLoopCloser->ReleasePause();
    return applied;
}

bool System::StartVisualMetricRecoveryMap(
    Map* expected_map, unsigned long expected_map_id,
    uint64_t expected_coordinate_revision)
{
    unique_lock<mutex> worldLock(mMutexWorldTransform);
    {
        unique_lock<mutex> resetLock(mMutexReset);
        if(mbShutDown || mbReset || mbResetActiveMap) return false;
    }
    if(!mpAtlas || !mpTracker || !expected_map || mSensor != IMU_MONOCULAR ||
       expected_map_id == std::numeric_limits<unsigned long>::max() ||
       expected_coordinate_revision == std::numeric_limits<uint64_t>::max())
        return false;
    const bool pauseLoop = mpLoopCloser && !mbDeterministicStepLoopClosingPaused;
    const bool pauseMapping = mpLocalMapper && !mbDeterministicStepLocalMappingPaused;
    if(pauseLoop && !mpLoopCloser->RequestPause(5000)) return false;
    if(mpLoopCloser) mpLoopCloser->AbortGlobalBundleAdjustment();
    if(pauseMapping && !mpLocalMapper->RequestDrainAndPause(5000))
    {
        if(pauseLoop) mpLoopCloser->ReleasePause();
        return false;
    }
    Map* newMap = nullptr;
    {
        unique_lock<mutex> mapLock(expected_map->mMutexMapUpdate);
        if(mpAtlas->IsCurrentMap(expected_map) && !expected_map->IsBad() &&
           expected_map->GetId() == expected_map_id &&
           expected_map->GetCoordinateRevisionEpoch() == expected_coordinate_revision &&
           !expected_map->IsExternalWorldInstalled() &&
           expected_map->KeyFramesInMap() > 0 &&
           (mpTracker->mState == Tracking::RECENTLY_LOST ||
            mpTracker->mState == Tracking::LOST))
        {
            // CreateMapInAtlas stores the old map and its keyframes; it does
            // not reinterpret its arbitrary coordinates as metric geometry.
            mpTracker->ClearGlobalPosePrior();
            mpTracker->CreateMapInAtlas();
            newMap = mpAtlas->PeekCurrentMap();
        }
    }
    if(newMap)
    {
        unique_lock<mutex> mapLock(newMap->mMutexMapUpdate);
        PublishTrackingFrameSnapshotLocked(newMap);
        cout << "[visual-localization] retained unanchored map " << expected_map_id
             << "; started empty visual recovery map " << newMap->GetId()
             << " (IMU uninitialized)" << endl;
    }
    if(pauseMapping) mpLocalMapper->ReleasePause();
    if(pauseLoop) mpLoopCloser->ReleasePause();
    return newMap != nullptr;
}

bool System::TryInitializeFixedScaleIMU(
    Map* expected_map, unsigned long expected_map_id,
    uint64_t expected_coordinate_revision,
    FixedScaleImuInitializer::Report* report, std::string* error,
    FixedScaleImuInitializer::Result* initialized_state)
{
    if(initialized_state)
        *initialized_state = FixedScaleImuInitializer::Result();
    unique_lock<mutex> worldLock(mMutexWorldTransform);
    const auto reject = [&](const std::string& reason) {
        if(error) *error = reason;
        if(report) { *report = FixedScaleImuInitializer::Report(); report->reason = reason; }
        return false;
    };
    {
        unique_lock<mutex> resetLock(mMutexReset);
        if(mbShutDown || mbReset || mbResetActiveMap)
            return reject("system shutdown/reset pending");
    }
    if(!mpAtlas || !mpTracker || !expected_map ||
       expected_map_id == std::numeric_limits<unsigned long>::max() ||
       expected_coordinate_revision == std::numeric_limits<uint64_t>::max() ||
       (mSensor != IMU_MONOCULAR && mSensor != IMU_STEREO && mSensor != IMU_RGBD))
        return reject("invalid fixed-scale initialization request");

    // Do not hold mMutexMapUpdate while waiting for workers that need it.
    const bool pauseLoop = mpLoopCloser && !mbDeterministicStepLoopClosingPaused;
    const bool pauseMapping = mpLocalMapper && !mbDeterministicStepLocalMappingPaused;
    if(pauseLoop && !mpLoopCloser->RequestPause(5000))
        return reject("loop closing did not reach frame boundary");
    if(mpLoopCloser) mpLoopCloser->AbortGlobalBundleAdjustment();
    if(pauseMapping && !mpLocalMapper->RequestDrainAndPause(5000))
    {
        if(pauseLoop) mpLoopCloser->ReleasePause();
        return reject("local mapping did not drain at frame boundary");
    }

    FixedScaleImuInitializer::Result candidate;
    FixedScaleImuInitializer::Report status;
    std::string reason;
    bool committed = false;
    {
        unique_lock<mutex> mapLock(expected_map->mMutexMapUpdate);
        if(!mpAtlas->IsCurrentMap(expected_map) || expected_map->IsBad() ||
           expected_map->GetId() != expected_map_id ||
           expected_map->GetCoordinateRevisionEpoch() != expected_coordinate_revision ||
           !expected_map->IsExternalWorldInstalled())
            reason = "visual metric map generation changed";
        else if(expected_map->isImuInitialized())
            reason = "fixed-scale inertial state is already initialized";
        else if(FixedScaleImuInitializer::Solve(expected_map,
                    FixedScaleImuInitializer::Config(), &candidate, &status, &reason))
        {
            committed = mpTracker->CommitFixedScaleImuInitialization(candidate, &reason);
            if(committed)
            {
                expected_map->IncreaseChangeIndex();
                PublishTrackingFrameSnapshotLocked(expected_map);
            }
        }
    }
    // Preserve a deterministic caller's independently owned pauses.
    if(pauseMapping) mpLocalMapper->ReleasePause();
    if(pauseLoop) mpLoopCloser->ReleasePause();
    status.accepted = committed;
    status.reason = reason;
    if(report) *report = status;
    if(error) *error = reason;
    cout << "[FixedScaleIMU] map=" << expected_map_id
         << " revision=" << expected_coordinate_revision
         << " map_kf=" << status.map_keyframes
         << " usable_kf=" << status.usable_keyframes
         << " chain_kf=" << status.chain_keyframes
         << " chain_links=" << status.chain_imu_links
         << " newest_kf_id=" << status.newest_keyframe_id
         << " chain_end=" << status.chain_end_reason
         << " kf=" << status.keyframes << " links=" << status.imu_links
         << " duration=" << status.duration << " scale=1"
         << " data_rank=" << status.data_rank
         << " data_gravity_std=" << status.data_gravity_angle_std
         << " whitened_rms=" << status.whitened_rms
         << " raw_rms=" << status.reintegrated_whitened_rms
         << " accepted=" << committed << " reason=" << reason << endl;
    if(committed)
        cout << "[FixedScaleIMU] committed gravity=" << candidate.gravity_map.transpose()
             << " bg=" << candidate.gyro_bias.transpose()
             << " ba=" << candidate.acc_bias.transpose()
             << " BA1=0 BA2=0" << endl;
    if(committed && initialized_state)
        *initialized_state = std::move(candidate);
    return committed;
}

bool System::IsGlobalMapTransformRequestValid(
    const Sophus::SE3f& map_from_local, float scale,
    bool inertial_sensor, bool reinitialize_inertial,
    const Map* expected_map, unsigned long expected_map_id,
    uint64_t expected_coordinate_revision)
{
    if(!map_from_local.matrix().allFinite() ||
       !std::isfinite(scale) || scale <= 0.0f)
        return false;
    const Eigen::Matrix3f rotation = map_from_local.rotationMatrix();
    const float determinant = rotation.determinant();
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    if(!std::isfinite(determinant) || std::abs(determinant - 1.0f) > 1e-3f ||
       !std::isfinite(orthogonality) || orthogonality > 1e-3f)
        return false;
    if(reinitialize_inertial)
    {
        // No wildcard binding can authorize resetting the live inertial
        // solution. The exact generation is rechecked after thread pauses.
        return inertial_sensor && expected_map &&
            expected_map_id != std::numeric_limits<unsigned long>::max() &&
            expected_coordinate_revision != std::numeric_limits<uint64_t>::max();
    }
    return !inertial_sensor ||
        (std::abs(scale - 1.0f) <= 1e-4f &&
         IsGravityCompatibleMapTransform(map_from_local));
}

bool System::IsGravityCompatibleMapTransform(
    const Sophus::SE3f& map_from_local,
    float maximum_tilt_deg)
{
    if (!map_from_local.matrix().allFinite() ||
        !std::isfinite(maximum_tilt_deg) || maximum_tilt_deg < 0.0f)
        return false;

    const Eigen::Matrix3f rotation = map_from_local.rotationMatrix();
    if (!rotation.allFinite())
        return false;

    // Keep this check independent of Sophus' constructor normalization.  A
    // malformed transform must not be accepted merely because its third
    // column happens to point up.
    const float determinant = rotation.determinant();
    const float orthogonality =
        (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).norm();
    if (!std::isfinite(determinant) ||
        std::abs(determinant - 1.0f) > 1e-3f ||
        !std::isfinite(orthogonality) || orthogonality > 1e-3f)
        return false;

    const Eigen::Vector3f gravity = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
    const Eigen::Vector3f transformedGravity = rotation * gravity;
    if (!transformedGravity.allFinite() ||
        transformedGravity.squaredNorm() <= 1e-8f)
        return false;

    const float cosine = std::max(
        -1.0f, std::min(1.0f,
                        transformedGravity.normalized().dot(gravity)));
    constexpr float kPi = 3.14159265358979323846f;
    const float tiltDeg = std::acos(cosine) * 180.0f / kPi;
    return std::isfinite(tiltDeg) && tiltDeg <= maximum_tilt_deg;
}

bool System::WaitForLocalMappingIdle(int timeoutMs, int* remainingKeyframes)
{
    if(remainingKeyframes)
        *remainingKeyframes = 0;
    if(!mpLocalMapper)
        return true;

    timeoutMs = std::max(0, timeoutMs);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMs);
    while(true)
    {
        const int queued = mpLocalMapper->KeyframesInQueue();
        if(remainingKeyframes)
            *remainingKeyframes = queued;
        if(queued == 0 && mpLocalMapper->AcceptKeyFrames())
            return true;
        if(std::chrono::steady_clock::now() >= deadline)
            return false;
        usleep(1000);
    }
}

bool System::WaitForMappingBackendsIdle(
    int timeoutMs,
    int* remainingLocalKeyframes,
    int* remainingLoopKeyframes)
{
    if(remainingLocalKeyframes)
        *remainingLocalKeyframes = 0;
    if(remainingLoopKeyframes)
        *remainingLoopKeyframes = 0;

    timeoutMs = std::max(0, timeoutMs);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMs);
    const auto remainingMs = [&deadline]() {
        const auto now = std::chrono::steady_clock::now();
        if(now >= deadline)
            return 0;
        return static_cast<int>(std::chrono::duration_cast<
            std::chrono::milliseconds>(deadline - now).count());
    };

    bool localMappingPaused = false;
    bool loopClosingPaused = false;
    const auto releaseWorkers = [this, &localMappingPaused,
                                 &loopClosingPaused]() {
        if(loopClosingPaused && mpLoopCloser)
            mpLoopCloser->ReleasePause();
        if(localMappingPaused && mpLocalMapper)
            mpLocalMapper->ReleasePause();
    };

    if(mpLocalMapper)
    {
        localMappingPaused = mpLocalMapper->RequestDrainAndPause(
            remainingMs(), remainingLocalKeyframes);
        if(!localMappingPaused)
        {
            releaseWorkers();
            return false;
        }
    }

    if(mpLoopCloser)
    {
        loopClosingPaused = mpLoopCloser->RequestDrainAndPause(
            remainingMs(), remainingLoopKeyframes);
        if(!loopClosingPaused)
        {
            releaseWorkers();
            return false;
        }
        if(!mpLoopCloser->WaitForGlobalBundleAdjustment(remainingMs()))
        {
            releaseWorkers();
            return false;
        }
    }

    // Global BA can briefly stop and release LocalMapping. Re-establish the
    // drained boundary so no queued keyframe races the finalized snapshot.
    if(mpLocalMapper)
    {
        localMappingPaused = mpLocalMapper->RequestDrainAndPause(
            remainingMs(), remainingLocalKeyframes);
        if(!localMappingPaused)
        {
            releaseWorkers();
            return false;
        }
    }

    releaseWorkers();
    return true;
}

bool System::WaitForLoopClosingIdle(int timeoutMs)
{
    if(!mpLoopCloser)
        return true;

    timeoutMs = std::max(0, timeoutMs);
    if(!mpLoopCloser->RequestPause(timeoutMs))
        return false;

    // RequestPause stops the worker at an operation boundary.  Global BA is
    // independent of that worker, so join it before releasing the pause.
    mpLoopCloser->AbortGlobalBundleAdjustment();
    mpLoopCloser->ReleasePause();
    return true;
}

bool System::BeginDeterministicStep(int timeoutMs)
{
    mbDeterministicStepLoopClosingPaused = false;
    mbDeterministicStepLocalMappingPaused = false;

    timeoutMs = std::max(0, timeoutMs);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMs);
    if(mpLoopCloser)
    {
        if(!mpLoopCloser->RequestPause(timeoutMs))
            return false;
        mbDeterministicStepLoopClosingPaused = true;
    }

    const auto now = std::chrono::steady_clock::now();
    const int localTimeout = now >= deadline ? 0 : static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - now).count());
    if(mpLocalMapper &&
       !mpLocalMapper->RequestDrainAndPause(localTimeout))
    {
        EndDeterministicStep();
        return false;
    }
    mbDeterministicStepLocalMappingPaused = mpLocalMapper != nullptr;
    return true;
}

bool System::SynchronizeDeterministicStep(
    int timeoutMs,
    bool* localMappingIdle,
    bool* loopClosingIdle,
    int* remainingLocalKeyframes,
    int* remainingLoopKeyframes)
{
    if(localMappingIdle) *localMappingIdle = mpLocalMapper == nullptr;
    if(loopClosingIdle) *loopClosingIdle = mpLoopCloser == nullptr;
    if(remainingLocalKeyframes) *remainingLocalKeyframes = 0;
    if(remainingLoopKeyframes) *remainingLoopKeyframes = 0;

    timeoutMs = std::max(0, timeoutMs);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMs);
    const auto remainingMs = [&deadline]() {
        const auto now = std::chrono::steady_clock::now();
        return now >= deadline ? 0 : static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - now).count());
    };

    // Tracking ran while both workers were parked. Let LocalMapping consume
    // exactly this frame's submissions while LoopClosing remains parked.
    if(mpLocalMapper)
    {
        if(mbDeterministicStepLocalMappingPaused)
            mpLocalMapper->ReleasePause();
        mbDeterministicStepLocalMappingPaused = false;
        const bool idle = mpLocalMapper->RequestDrainAndPause(
            remainingMs(), remainingLocalKeyframes);
        if(localMappingIdle) *localMappingIdle = idle;
        mbDeterministicStepLocalMappingPaused = idle;
        if(!idle)
        {
            EndDeterministicStep();
            return false;
        }
    }

    // LocalMapping can no longer enqueue loop candidates. Drain precisely
    // that closed set before parking LoopClosing again.
    if(mpLoopCloser)
    {
        if(mbDeterministicStepLoopClosingPaused)
            mpLoopCloser->ReleasePause();
        mbDeterministicStepLoopClosingPaused = false;
        const bool idle = mpLoopCloser->RequestDrainAndPause(
            remainingMs(), remainingLoopKeyframes);
        if(loopClosingIdle) *loopClosingIdle = idle;
        mbDeterministicStepLoopClosingPaused = idle;
        if(!idle)
        {
            EndDeterministicStep();
            return false;
        }

        // A correction can launch global BA after consuming its keyframe.
        // Wait for the result instead of cancelling at a timing-dependent
        // point. A timeout still aborts it so no writer escapes the barrier.
        if(!mpLoopCloser->WaitForGlobalBundleAdjustment(remainingMs()))
        {
            mpLoopCloser->AbortGlobalBundleAdjustment();
            EndDeterministicStep();
            return false;
        }
    }

    // Global BA temporarily uses LocalMapping's normal stop handshake. Make
    // sure the deterministic pause has been re-established before snapshot.
    if(mpLocalMapper)
    {
        const bool idle = mpLocalMapper->RequestDrainAndPause(
            remainingMs(), remainingLocalKeyframes);
        if(localMappingIdle) *localMappingIdle = idle;
        mbDeterministicStepLocalMappingPaused = idle;
        if(!idle)
        {
            EndDeterministicStep();
            return false;
        }
    }

    return RefreshTrackingFrameSnapshotAfterBackend();
}

void System::EndDeterministicStep()
{
    if(mbDeterministicStepLoopClosingPaused && mpLoopCloser)
        mpLoopCloser->ReleasePause();
    mbDeterministicStepLoopClosingPaused = false;
    if(mbDeterministicStepLocalMappingPaused && mpLocalMapper)
        mpLocalMapper->ReleasePause();
    mbDeterministicStepLocalMappingPaused = false;
}

bool System::RefreshTrackingFrameSnapshotAfterBackend()
{
    if(!mpTracker || !mpAtlas)
        return false;
    Map* map = mpAtlas->PeekCurrentMap();
    if(!map)
        return false;

    unique_lock<mutex> updateLock(map->mMutexMapUpdate);
    Sophus::SE3f backendPose;
    const Sophus::SE3f* backendPosePointer = nullptr;
    if(!mpTracker->mlRelativeFramePoses.empty() &&
       !mpTracker->mlpReferences.empty() &&
       !mpTracker->mlFrameTimes.empty() &&
       !mpTracker->mlbLost.empty() &&
       !mpTracker->mlbLost.back() &&
       std::abs(mpTracker->mlFrameTimes.back() -
                mpTracker->mCurrentFrame.mTimeStamp) <= 1e-6)
    {
        KeyFrame* reference = mpTracker->mlpReferences.back();
        Sophus::SE3f referenceFromWorld;
        if(ResolveTrajectoryReferencePose(reference, map, &referenceFromWorld))
        {
            backendPose = mpTracker->mlRelativeFramePoses.back() *
                          referenceFromWorld;
            if(backendPose.matrix().allFinite())
                backendPosePointer = &backendPose;
        }
    }
    PublishTrackingFrameSnapshotLocked(map, backendPosePointer);
    unique_lock<mutex> stateLock(mMutexState);
    return mTrackingFrameSnapshot.valid;
}

FinalizedFramePoseVector System::GetFinalizedFramePoses(bool include_lost)
{
    FinalizedFramePoseVector poses;
    if(!mpTracker)
        return poses;

    auto relativeIt = mpTracker->mlRelativeFramePoses.begin();
    auto referenceIt = mpTracker->mlpReferences.begin();
    auto timestampIt = mpTracker->mlFrameTimes.begin();
    auto lostIt = mpTracker->mlbLost.begin();
    const auto relativeEnd = mpTracker->mlRelativeFramePoses.end();
    const auto referenceEnd = mpTracker->mlpReferences.end();
    const auto timestampEnd = mpTracker->mlFrameTimes.end();
    const auto lostEnd = mpTracker->mlbLost.end();
    for(; relativeIt != relativeEnd && referenceIt != referenceEnd &&
          timestampIt != timestampEnd && lostIt != lostEnd;
        ++relativeIt, ++referenceIt, ++timestampIt, ++lostIt)
    {
        FinalizedFramePose pose;
        pose.timestamp = *timestampIt;
        pose.lost = *lostIt;
        KeyFrame* reference = *referenceIt;
        if(!reference || !std::isfinite(pose.timestamp))
        {
            poses.push_back(pose);
            continue;
        }

        pose.reference_keyframe_id = reference->mnId;
        pose.frame_reference_translation_m = relativeIt->translation().norm();
        Sophus::SE3f referenceFromWorld;
        KeyFrame* survivingReference = nullptr;
        if(!ResolveTrajectoryReferencePose(reference, nullptr, &referenceFromWorld,
                                          &survivingReference,
                                          &pose.reference_parent_hops))
        {
            pose.lost = true;
            poses.push_back(pose);
            continue;
        }

        reference = survivingReference;
        pose.resolved_reference_keyframe_id = reference->mnId;
        Map* map = reference->GetMap();
        // ResetActiveMap marks every frame backed by the erased map as lost,
        // even if it had a valid estimate when it was processed. Map::clear
        // deliberately keeps KeyFrame objects alive but detaches them from the
        // Map, so their final pose is still usable for a complete trajectory.
        // A lost entry whose reference still belongs to a live map remains a
        // genuine tracking failure. Update consumers skip its geometry by
        // default; independent export may reconstruct it while retaining the
        // lost flag separately from finite-pose validity.
        const bool lostInLiveMap = pose.lost && map;
        if(lostInLiveMap && !include_lost)
        {
            poses.push_back(pose);
            continue;
        }

        pose.camera_from_world = (*relativeIt) * referenceFromWorld;
        if(map)
        {
            pose.map_id = map->GetId();
            pose.coordinate_revision = map->GetCoordinateRevisionEpoch();
        }
        else
            pose.map_id = reference->mnOriginMapId;
        pose.pose_valid = pose.camera_from_world.matrix().allFinite();
        pose.lost = !pose.pose_valid || (include_lost && lostInLiveMap);
        poses.push_back(pose);
    }
    return poses;
}

double System::GetTimeFromIMUInit()
{
    double aux = mpLocalMapper->GetCurrKFTime()-mpLocalMapper->mFirstTs;
    if ((aux>0.) && mpAtlas->isImuInitialized())
        return mpLocalMapper->GetCurrKFTime()-mpLocalMapper->mFirstTs;
    else
        return 0.f;
}

bool System::isLost()
{
    if (!mpAtlas->isImuInitialized())
        return false;
    else
    {
        if ((mpTracker->mState==Tracking::LOST)) //||(mpTracker->mState==Tracking::RECENTLY_LOST))
            return true;
        else
            return false;
    }
}


bool System::isFinished()
{
    return (GetTimeFromIMUInit()>0.1);
}

void System::ChangeDataset()
{
    if(mpAtlas->GetCurrentMap()->KeyFramesInMap() < 12)
    {
        mpTracker->ResetActiveMap();
    }
    else
    {
        mpTracker->CreateMapInAtlas();
    }

    mpTracker->NewDataset();
}

float System::GetImageScale()
{
    return mpTracker->GetImageScale();
}

#ifdef REGISTER_TIMES
void System::InsertRectTime(double& time)
{
    mpTracker->vdRectStereo_ms.push_back(time);
}

void System::InsertResizeTime(double& time)
{
    mpTracker->vdResizeImage_ms.push_back(time);
}

void System::InsertTrackTime(double& time)
{
    mpTracker->vdTrackTotal_ms.push_back(time);
}
#endif

void System::SaveAtlas(int type){
    if(!mStrSaveAtlasToFile.empty())
    {
        //clock_t start = clock();

        // Save the current session
        mpAtlas->PreSave();

        string pathSaveFileName = mStrSaveAtlasToFile;
        if(pathSaveFileName.size() < 4 ||
           pathSaveFileName.substr(pathSaveFileName.size()-4) != ".osa")
            pathSaveFileName.append(".osa");

        string strVocabularyChecksum = CalculateCheckSum(mStrVocabularyFilePath,TEXT_FILE);
        std::size_t found = mStrVocabularyFilePath.find_last_of("/\\");
        string strVocabularyName = mStrVocabularyFilePath.substr(found+1);

        if(type == TEXT_FILE) // File text
        {
            cout << "Starting to write the save text file " << endl;
            std::remove(pathSaveFileName.c_str());
            std::ofstream ofs(pathSaveFileName, std::ios::binary);
            boost::archive::text_oarchive oa(ofs);

            oa << strVocabularyName;
            oa << strVocabularyChecksum;
            oa << mpAtlas;
            cout << "End to write the save text file" << endl;
        }
        else if(type == BINARY_FILE) // File binary
        {
            cout << "Starting to write the save binary file" << endl;
            std::remove(pathSaveFileName.c_str());
            std::ofstream ofs(pathSaveFileName, std::ios::binary);
            boost::archive::binary_oarchive oa(ofs);
            oa << strVocabularyName;
            oa << strVocabularyChecksum;
            oa << mpAtlas;
            cout << "End to write save binary file" << endl;
        }
    }
}

bool System::SaveAtlasToFile(const string &path)
{
    if(path.empty() || !mpAtlas)
        return false;

    string pathSaveFileName = path;
    if(pathSaveFileName.size() < 4 ||
       pathSaveFileName.substr(pathSaveFileName.size()-4) != ".osa")
        pathSaveFileName.append(".osa");

    mpAtlas->PreSave();
    string strVocabularyChecksum = CalculateCheckSum(mStrVocabularyFilePath,TEXT_FILE);
    std::size_t found = mStrVocabularyFilePath.find_last_of("/\\");
    string strVocabularyName = mStrVocabularyFilePath.substr(found+1);

    std::ofstream ofs(pathSaveFileName, std::ios::binary);
    if(!ofs.good())
        return false;
    boost::archive::binary_oarchive oa(ofs);
    oa << strVocabularyName;
    oa << strVocabularyChecksum;
    oa << mpAtlas;
    return ofs.good();
}

bool System::LoadAtlas(int type)
{
    string strFileVoc, strVocChecksum;
    bool isRead = false;

    string pathLoadFileName = mStrLoadAtlasFromFile;
    if(pathLoadFileName.size() < 4 ||
       pathLoadFileName.substr(pathLoadFileName.size()-4) != ".osa")
        pathLoadFileName.append(".osa");

    if(type == TEXT_FILE) // File text
    {
        cout << "Starting to read the save text file " << endl;
        std::ifstream ifs(pathLoadFileName, std::ios::binary);
        if(!ifs.good())
        {
            cout << "Load file not found" << endl;
            return false;
        }
        boost::archive::text_iarchive ia(ifs);
        ia >> strFileVoc;
        ia >> strVocChecksum;
        ia >> mpAtlas;
        cout << "End to load the save text file " << endl;
        isRead = true;
    }
    else if(type == BINARY_FILE) // File binary
    {
        cout << "Starting to read the save binary file"  << endl;
        std::ifstream ifs(pathLoadFileName, std::ios::binary);
        if(!ifs.good())
        {
            cout << "Load file not found" << endl;
            return false;
        }
        boost::archive::binary_iarchive ia(ifs);
        ia >> strFileVoc;
        ia >> strVocChecksum;
        ia >> mpAtlas;
        cout << "End to load the save binary file" << endl;
        isRead = true;
    }

    if(isRead)
    {
        //Check if the vocabulary is the same
        string strInputVocabularyChecksum = CalculateCheckSum(mStrVocabularyFilePath,TEXT_FILE);

        if(strInputVocabularyChecksum.compare(strVocChecksum) != 0)
        {
            cout << "The vocabulary load isn't the same which the load session was created " << endl;
            cout << "-Vocabulary name: " << strFileVoc << endl;
            return false; // Both are differents
        }

        mpAtlas->SetKeyFrameDababase(mpKeyFrameDatabase);
        mpAtlas->SetORBVocabulary(mpVocabulary);
        mpAtlas->PostLoad();

        return true;
    }
    return false;
}

string System::CalculateCheckSum(string filename, int type)
{
    string checksum = "";

    unsigned char c[MD5_DIGEST_LENGTH];

    std::ios_base::openmode flags = std::ios::in;
    if(type == BINARY_FILE) // Binary file
        flags = std::ios::in | std::ios::binary;

    ifstream f(filename.c_str(), flags);
    if ( !f.is_open() )
    {
        cout << "[E] Unable to open the in file " << filename << " for Md5 hash." << endl;
        return checksum;
    }

    MD5_CTX md5Context;
    char buffer[1024];

    MD5_Init (&md5Context);
    while ( int count = f.readsome(buffer, sizeof(buffer)))
    {
        MD5_Update(&md5Context, buffer, count);
    }

    f.close();

    MD5_Final(c, &md5Context );

    for(int i = 0; i < MD5_DIGEST_LENGTH; i++)
    {
        char aux[10];
        sprintf(aux,"%02x", c[i]);
        checksum = checksum + aux;
    }

    return checksum;
}

Map* System::GetCurrentMap() {
    if (mpAtlas) {
        return mpAtlas->GetCurrentMap();  // 调用Atlas的接口获取当前地图
    }
    return nullptr;  // 若Atlas未初始化，返回空
}

std::vector<Map*> System::GetAllMaps() {
    if (mpAtlas) {
        return mpAtlas->GetAllMaps();
    }
    return {};
}


} //namespace ORB_SLAM
