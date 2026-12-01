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


#include "Map.h"

#include<algorithm>
#include<mutex>

namespace ORB_SLAM3
{

long unsigned int Map::nNextId=0;

Map::Map():mnMaxKFid(0),mnBigChangeIdx(0), mbImuInitialized(false), mnMapChange(0), mpFirstRegionKF(static_cast<KeyFrame*>(NULL)),
mbFail(false), mIsInUse(false), mHasTumbnail(false), mbBad(false), mnMapChangeNotified(0), mbIsInertial(false), mbIMU_BA1(false), mbIMU_BA2(false)
{
    mnId=nNextId++;
    mThumbnail = static_cast<GLubyte*>(NULL);
}

Map::Map(int initKFid):mnInitKFid(initKFid), mnMaxKFid(initKFid),/*mnLastLoopKFid(initKFid),*/ mnBigChangeIdx(0), mIsInUse(false),
                       mHasTumbnail(false), mbBad(false), mbImuInitialized(false), mpFirstRegionKF(static_cast<KeyFrame*>(NULL)),
                       mnMapChange(0), mbFail(false), mnMapChangeNotified(0), mbIsInertial(false), mbIMU_BA1(false), mbIMU_BA2(false)
{
    mnId=nNextId++;
    mThumbnail = static_cast<GLubyte*>(NULL);
}

Map::~Map()
{
    //TODO: erase all points from memory
    mspMapPoints.clear();

    //TODO: erase all keyframes from memory
    mspKeyFrames.clear();

    if(mThumbnail)
        delete mThumbnail;
    mThumbnail = static_cast<GLubyte*>(NULL);

    mvpReferenceMapPoints.clear();
    mvpKeyFrameOrigins.clear();
}

void Map::AddKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexMap);
    if(mspKeyFrames.empty()){
        cout << "First KF:" << pKF->mnId << "; Map init KF:" << mnInitKFid << endl;
        mnInitKFid = pKF->mnId;
        mpKFinitial = pKF;
        mpKFlowerID = pKF;
    }
    mspKeyFrames.insert(pKF);
    if(pKF->mnId>mnMaxKFid)
    {
        mnMaxKFid=pKF->mnId;
    }
    if(pKF->mnId<mpKFlowerID->mnId)
    {
        mpKFlowerID = pKF;
    }
}

void Map::AddMapPoint(MapPoint *pMP)
{
    unique_lock<mutex> lock(mMutexMap);
    mspMapPoints.insert(pMP);
}

void Map::SetImuInitialized()
{
    unique_lock<mutex> lock(mMutexMap);
    mbImuInitialized = true;
}

bool Map::isImuInitialized()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbImuInitialized;
}

void Map::ResetInertialInitialization()
{
    unique_lock<mutex> lock(mMutexMap);
    mbImuInitialized = false;
    mbIMU_BA1 = false;
    mbIMU_BA2 = false;
}

Eigen::Vector3f Map::GetGravity() const
{
    unique_lock<mutex> lock(mMutexMap);
    return mGravity;
}

bool Map::SetGravity(const Eigen::Vector3f& gravity)
{
    if(!gravity.allFinite() ||
       std::abs(gravity.norm() - IMU::GRAVITY_VALUE) > 1e-3f)
        return false;
    unique_lock<mutex> lock(mMutexMap);
    mGravity = gravity.normalized() * IMU::GRAVITY_VALUE;
    return true;
}

void Map::EraseMapPoint(MapPoint *pMP)
{
    unique_lock<mutex> lock(mMutexMap);
    mspMapPoints.erase(pMP);

    // TODO: This only erase the pointer.
    // Delete the MapPoint
}

void Map::EraseKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexMap);
    mspKeyFrames.erase(pKF);
    if(mspKeyFrames.size()>0)
    {
        if(pKF->mnId == mpKFlowerID->mnId)
        {
            vector<KeyFrame*> vpKFs = vector<KeyFrame*>(mspKeyFrames.begin(),mspKeyFrames.end());
            sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);
            mpKFlowerID = vpKFs[0];
        }
    }
    else
    {
        mpKFlowerID = 0;
    }

    // TODO: This only erase the pointer.
    // Delete the MapPoint
}

void Map::SetReferenceMapPoints(const vector<MapPoint *> &vpMPs)
{
    unique_lock<mutex> lock(mMutexMap);
    mvpReferenceMapPoints = vpMPs;
}

void Map::InformNewBigChange()
{
    unique_lock<mutex> lock(mMutexMap);
    mnBigChangeIdx++;
}

int Map::GetLastBigChangeIdx()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnBigChangeIdx;
}

void Map::InformCoordinateRevision()
{
    unique_lock<mutex> lock(mMutexMap);
    const uint64_t oldRevision = mnCoordinateRevisionEpoch;
    const uint64_t newRevision = oldRevision + 1;
    // Backend optimization changes estimates, not the world in which an
    // absolute observation was measured.  Preserve the observation and only
    // advance priors already bound to this map and generation.  In particular,
    // do not revive a stale prior or silently adopt one from a merged map.
    // Lock order is mMutexMapUpdate (caller), mMutexMap, then the keyframe's
    // prior mutex; RebindGlobalPosePriorRevision must not acquire a map lock.
    for(KeyFrame* pKF : mspKeyFrames)
        pKF->RebindGlobalPosePriorRevision(mnId, oldRevision, newRevision);
    mnCoordinateRevisionEpoch = newRevision;
}

uint64_t Map::GetCoordinateRevisionEpoch()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnCoordinateRevisionEpoch;
}

bool Map::IsSameWorldRevision(uint64_t revision) const
{
    unique_lock<mutex> lock(mMutexMap);
    return revision >= mnWorldRevisionBarrier && revision <= mnCoordinateRevisionEpoch;
}

bool Map::GetMapReprojectionAlignment(const std::string& source,
    Sophus::SE3f* world_from_map, float* scale) const
{
    unique_lock<mutex> lock(mMutexMap);
    if(!world_from_map || !mbMapReprojectionAlignment || source != mMapReprojectionSource) return false;
    *world_from_map = mWorldFromPriorMap;
    if(scale) *scale = mfPriorMapWorldScale;
    return true;
}

bool Map::UpdateMapReprojectionAlignment(const std::string& source,
    const Sophus::SE3f& world_from_map, const std::vector<KeyFrame*>& pending, bool force)
{
    if(!world_from_map.matrix().allFinite()) return false;
    unique_lock<mutex> lock(mMutexMap);
    if(mbMapReprojectionAlignment && mMapReprojectionSource == source && !force &&
       std::abs(mfPriorMapWorldScale - 1.0f) < 1e-6f &&
       (mWorldFromPriorMap.translation() - world_from_map.translation()).norm() < 0.01f &&
       (mWorldFromPriorMap.so3().inverse() * world_from_map.so3()).log().norm() < 0.0017453293f)
        return false;
    const uint64_t oldRevision = mnCoordinateRevisionEpoch;
    const uint64_t newRevision = oldRevision + 1;
    std::set<KeyFrame*> keyframes = mspKeyFrames;
    keyframes.insert(pending.begin(), pending.end());
    for(KeyFrame* keyframe : keyframes) {
        if(!keyframe) continue;
        GlobalPosePrior prior;
        if(!keyframe->GetGlobalPosePrior(&prior) ||
           (prior.HasMapBinding() && prior.map_id != mnId) ||
           (prior.HasRevisionBinding() && prior.coordinate_revision != oldRevision)) continue;
        if(prior.observations_only) {
            if(prior.observation_source_id != source) {
                keyframe->ClearGlobalPosePrior(); continue;
            }
            const float relativeScale = 1.0f / prior.observation_world_scale;
            const Eigen::Matrix3f rotation = world_from_map.rotationMatrix() *
                prior.observation_world_from_map.rotationMatrix().transpose();
            const Sophus::SE3f delta(rotation, world_from_map.translation() -
                relativeScale * rotation * prior.observation_world_from_map.translation());
            if(!prior.ApplyWorldSimilarity(delta, relativeScale)) {
                keyframe->ClearGlobalPosePrior(); continue;
            }
            prior.observation_world_from_map = world_from_map;
            prior.observation_world_scale = 1.0f;
        }
        prior.coordinate_revision = newRevision;
        keyframe->SetGlobalPosePrior(prior);
    }
    mbMapReprojectionAlignment = true;
    mMapReprojectionSource = source;
    mWorldFromPriorMap = world_from_map;
    mfPriorMapWorldScale = 1.0f;
    mnCoordinateRevisionEpoch = newRevision;
    return true;
}

bool Map::HasMapReprojectionAlignment() const
{
    unique_lock<mutex> lock(mMutexMap);
    return mbMapReprojectionAlignment;
}

bool Map::CommitMapReprojectionAlignment(const std::string& source,
    const Sophus::SE3f& world_from_map, float scale)
{
    if(source.empty() || !world_from_map.matrix().allFinite() ||
       !std::isfinite(scale) || scale <= 0) return false;
    unique_lock<mutex> lock(mMutexMap);
    if(mbMapReprojectionAlignment && source != mMapReprojectionSource) return false;
    for(KeyFrame* keyframe : mspKeyFrames) {
        if(!keyframe || keyframe->isBad()) continue;
        GlobalPosePrior prior;
        if(!keyframe->GetGlobalPosePrior(&prior) || !prior.HasRawMapObservations() ||
           prior.observation_source_id != source ||
           (prior.HasMapBinding() && prior.map_id != mnId) ||
           (prior.HasRevisionBinding() && prior.coordinate_revision != mnCoordinateRevisionEpoch)) continue;
        if(prior.ExpressMapObservations(world_from_map, scale)) keyframe->SetGlobalPosePrior(prior);
    }
    mbMapReprojectionAlignment = true;
    mMapReprojectionSource = source;
    mWorldFromPriorMap = world_from_map;
    mfPriorMapWorldScale = scale;
    return true;
}

void Map::StageMapReprojectionAlignment(unsigned long loop_id,
    const std::string& source, const Sophus::SE3f& world_from_map, float scale)
{
    unique_lock<mutex> lock(mMutexMap);
    mnMapAlignmentGlobalBA = loop_id;
    mnStagedMapAlignmentRevision = mnCoordinateRevisionEpoch;
    mStagedMapAlignmentSource = source;
    mStagedWorldFromPriorMap = world_from_map;
    mfStagedPriorMapWorldScale = scale;
}

bool Map::CommitStagedMapReprojectionAlignment(unsigned long loop_id)
{
    std::string source;
    Sophus::SE3f relation;
    float scale;
    {
        unique_lock<mutex> lock(mMutexMap);
        if(mnMapAlignmentGlobalBA != loop_id) return true; // legacy GBA has no shared relation
        if(mnStagedMapAlignmentRevision != mnCoordinateRevisionEpoch) return false;
        source = mStagedMapAlignmentSource;
        relation = mStagedWorldFromPriorMap;
        scale = mfStagedPriorMapWorldScale;
        mnMapAlignmentGlobalBA = std::numeric_limits<unsigned long>::max();
    }
    return CommitMapReprojectionAlignment(source, relation, scale);
}

void Map::MarkExternalWorldInstalled()
{
    mbExternalWorldInstalled.store(true, std::memory_order_release);
}

bool Map::IsExternalWorldInstalled() const
{
    return mbExternalWorldInstalled.load(std::memory_order_acquire);
}

bool Map::TryApplyInertialScaleRefinement(const Sophus::SE3f &T,
                                          float scale,
                                          bool scale_velocity)
{
    if(IsExternalWorldInstalled())
        return false;
    ApplyScaledRotation(T, scale, scale_velocity);
    return true;
}

bool Map::RebindQueuedGlobalPosePrior(GlobalPosePrior* prior)
{
    if(!prior || !prior->IsFinite())
        return false;
    unique_lock<mutex> lock(mMutexMap);
    if((prior->map_instance && prior->map_instance != this) ||
       (prior->HasMapBinding() && prior->map_id != mnId) ||
       (prior->HasRevisionBinding() &&
        (prior->coordinate_revision < mnWorldRevisionBarrier ||
         prior->coordinate_revision > mnCoordinateRevisionEpoch)))
        return false;
    if(prior->HasRevisionBinding())
        prior->coordinate_revision = mnCoordinateRevisionEpoch;
    return true;
}

vector<KeyFrame*> Map::GetAllKeyFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    vector<KeyFrame*> keyframes(mspKeyFrames.begin(),mspKeyFrames.end());
    sort(keyframes.begin(), keyframes.end(), KeyFrame::lId);
    return keyframes;
}

vector<MapPoint*> Map::GetAllMapPoints()
{
    unique_lock<mutex> lock(mMutexMap);
    vector<MapPoint*> mapPoints(mspMapPoints.begin(),mspMapPoints.end());
    sort(mapPoints.begin(), mapPoints.end(),
         [](const MapPoint* lhs, const MapPoint* rhs)
         {
             return lhs->mnId < rhs->mnId;
         });
    return mapPoints;
}

long unsigned int Map::MapPointsInMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspMapPoints.size();
}

long unsigned int Map::KeyFramesInMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspKeyFrames.size();
}

vector<MapPoint*> Map::GetReferenceMapPoints()
{
    unique_lock<mutex> lock(mMutexMap);
    return mvpReferenceMapPoints;
}

long unsigned int Map::GetId()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnId;
}
long unsigned int Map::GetInitKFid()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnInitKFid;
}

void Map::SetInitKFid(long unsigned int initKFif)
{
    unique_lock<mutex> lock(mMutexMap);
    mnInitKFid = initKFif;
}

long unsigned int Map::GetMaxKFid()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMaxKFid;
}

KeyFrame* Map::GetOriginKF()
{
    return mpKFinitial;
}

void Map::SetCurrentMap()
{
    mIsInUse = true;
}

void Map::SetStoredMap()
{
    mIsInUse = false;
}

void Map::clear()
{
    // A reset reuses this Map object and its numeric ID.  Serialize the clear
    // with tracking/optimization and publish a new coordinate generation so
    // consumers cannot retain a transform estimated for the erased map.
    unique_lock<mutex> updateLock(mMutexMapUpdate);
    unique_lock<mutex> mapLock(mMutexMap);
    mbMapReprojectionAlignment = false;
    mMapReprojectionSource.clear();
    mnMapAlignmentGlobalBA = std::numeric_limits<unsigned long>::max();
    mStagedMapAlignmentSource.clear();
    mfPriorMapWorldScale = 1.0f;
//    for(set<MapPoint*>::iterator sit=mspMapPoints.begin(), send=mspMapPoints.end(); sit!=send; sit++)
//        delete *sit;

    for(set<KeyFrame*>::iterator sit=mspKeyFrames.begin(), send=mspKeyFrames.end(); sit!=send; sit++)
    {
        KeyFrame* pKF = *sit;
        pKF->UpdateMap(static_cast<Map*>(NULL));
//        delete *sit;
    }

    mspMapPoints.clear();
    mspKeyFrames.clear();
    mnMaxKFid = mnInitKFid;
    mbImuInitialized = false;
    mvpReferenceMapPoints.clear();
    mvpKeyFrameOrigins.clear();
    mbIMU_BA1 = false;
    mbIMU_BA2 = false;
    mGravity = Eigen::Vector3f(0.0f, 0.0f, -IMU::GRAVITY_VALUE);
    mbExternalWorldInstalled.store(false, std::memory_order_release);
    ++mnMapChange;
    ++mnCoordinateRevisionEpoch;
    mnWorldRevisionBarrier = mnCoordinateRevisionEpoch;
}

bool Map::IsInUse()
{
    return mIsInUse;
}

void Map::SetBad()
{
    mbBad.store(true, std::memory_order_release);
}

bool Map::IsBad()
{
    return mbBad.load(std::memory_order_acquire);
}


void Map::ApplyScaledRotation(const Sophus::SE3f &T, const float s, const bool bScaledVel)
{
    unique_lock<mutex> lock(mMutexMap);

    // Body position (IMU) of first keyframe is fixed to (0,0,0)
    Sophus::SE3f Tyw = T;
    Eigen::Matrix3f Ryw = Tyw.rotationMatrix();
    Eigen::Vector3f tyw = Tyw.translation();

    // The world may be aligned to a persistent visual map rather than to
    // gravity. Its direction follows rotation; its physical magnitude never
    // follows a monocular similarity scale or translation.
    mGravity = (Ryw * mGravity).normalized() * IMU::GRAVITY_VALUE;

    // The coordinate revision identifies the world in which runtime visual
    // localization priors are expressed.  Re-express every stored prior at
    // the same time as its keyframe pose, then publish the new revision once
    // the complete similarity has been installed.
    const uint64_t newCoordinateRevision = mnCoordinateRevisionEpoch + 1;
    if(mbMapReprojectionAlignment) {
        mWorldFromPriorMap = Sophus::SE3f(Tyw.so3() * mWorldFromPriorMap.so3(),
            s * Ryw * mWorldFromPriorMap.translation() + tyw);
        mfPriorMapWorldScale *= s;
    }

    for(set<KeyFrame*>::iterator sit=mspKeyFrames.begin(); sit!=mspKeyFrames.end(); sit++)
    {
        KeyFrame* pKF = *sit;
        Sophus::SE3f Twc = pKF->GetPoseInverse();
        Twc.translation() *= s;
        Sophus::SE3f Tyc = Tyw*Twc;
        Sophus::SE3f Tcy = Tyc.inverse();
        pKF->SetPose(Tcy);
        // Only measurements in the old world can follow this transform.
        // Keep foreign or already-stale observations rejected; a coordinate
        // change must never make them valid again by rebinding their revision.
        GlobalPosePrior prior;
        if(pKF->GetGlobalPosePrior(&prior) &&
           (!prior.HasMapBinding() || prior.map_id == mnId) &&
           (!prior.HasRevisionBinding() ||
            prior.coordinate_revision == mnCoordinateRevisionEpoch))
        {
            pKF->TransformGlobalPosePrior(Tyw, s, newCoordinateRevision);
        }
        Eigen::Vector3f Vw = pKF->GetVelocity();
        if(!bScaledVel)
            pKF->SetVelocity(Ryw*Vw);
        else
            pKF->SetVelocity(Ryw*Vw*s);

    }
    for(set<MapPoint*>::iterator sit=mspMapPoints.begin(); sit!=mspMapPoints.end(); sit++)
    {
        MapPoint* pMP = *sit;
        pMP->SetWorldPos(s * Ryw * pMP->GetWorldPos() + tyw);
        pMP->UpdateNormalAndDepth();
    }
    mnMapChange++;
    mnCoordinateRevisionEpoch = newCoordinateRevision;
    mnWorldRevisionBarrier = newCoordinateRevision;
}

void Map::SetInertialSensor()
{
    unique_lock<mutex> lock(mMutexMap);
    mbIsInertial = true;
}

bool Map::IsInertial()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbIsInertial;
}

void Map::SetIniertialBA1()
{
    unique_lock<mutex> lock(mMutexMap);
    mbIMU_BA1 = true;
}

void Map::SetIniertialBA2()
{
    unique_lock<mutex> lock(mMutexMap);
    mbIMU_BA2 = true;
}

bool Map::GetIniertialBA1()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbIMU_BA1;
}

bool Map::GetIniertialBA2()
{
    unique_lock<mutex> lock(mMutexMap);
    return mbIMU_BA2;
}

void Map::ChangeId(long unsigned int nId)
{
    unique_lock<mutex> lock(mMutexMap);
    mnId = nId;
}

unsigned int Map::GetLowerKFID()
{
    unique_lock<mutex> lock(mMutexMap);
    if (mpKFlowerID) {
        return mpKFlowerID->mnId;
    }
    return 0;
}

int Map::GetMapChangeIndex()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMapChange;
}

void Map::IncreaseChangeIndex()
{
    unique_lock<mutex> lock(mMutexMap);
    mnMapChange++;
}

int Map::GetLastMapChange()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMapChangeNotified;
}

void Map::SetLastMapChange(int currentChangeId)
{
    unique_lock<mutex> lock(mMutexMap);
    mnMapChangeNotified = currentChangeId;
}

void Map::PreSave(std::set<GeometricCamera*> &spCams)
{
    int nMPWithoutObs = 0;
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        if(pMPi->GetObservations().size() == 0)
        {
            nMPWithoutObs++;
        }
        map<KeyFrame*, std::tuple<int,int>> mpObs = pMPi->GetObservations();
        for(map<KeyFrame*, std::tuple<int,int>>::iterator it= mpObs.begin(), end=mpObs.end(); it!=end; ++it)
        {
            if(it->first->GetMap() != this || it->first->isBad())
            {
                pMPi->EraseObservation(it->first);
            }

        }
    }

    // Saves the id of KF origins
    mvBackupKeyFrameOriginsId.clear();
    mvBackupKeyFrameOriginsId.reserve(mvpKeyFrameOrigins.size());
    for(int i = 0, numEl = mvpKeyFrameOrigins.size(); i < numEl; ++i)
    {
        mvBackupKeyFrameOriginsId.push_back(mvpKeyFrameOrigins[i]->mnId);
    }


    // Backup of MapPoints
    mvpBackupMapPoints.clear();
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        mvpBackupMapPoints.push_back(pMPi);
        pMPi->PreSave(mspKeyFrames,mspMapPoints);
    }

    // Backup of KeyFrames
    mvpBackupKeyFrames.clear();
    for(KeyFrame* pKFi : mspKeyFrames)
    {
        if(!pKFi || pKFi->isBad())
            continue;

        mvpBackupKeyFrames.push_back(pKFi);
        pKFi->PreSave(mspKeyFrames,mspMapPoints, spCams);
    }

    mnBackupKFinitialID = -1;
    if(mpKFinitial)
    {
        mnBackupKFinitialID = mpKFinitial->mnId;
    }

    mnBackupKFlowerID = -1;
    if(mpKFlowerID)
    {
        mnBackupKFlowerID = mpKFlowerID->mnId;
    }

}

void Map::PostLoad(KeyFrameDatabase* pKFDB, ORBVocabulary* pORBVoc/*, map<long unsigned int, KeyFrame*>& mpKeyFrameId*/, map<unsigned int, GeometricCamera*> &mpCams)
{
    std::copy(mvpBackupMapPoints.begin(), mvpBackupMapPoints.end(), std::inserter(mspMapPoints, mspMapPoints.begin()));
    std::copy(mvpBackupKeyFrames.begin(), mvpBackupKeyFrames.end(), std::inserter(mspKeyFrames, mspKeyFrames.begin()));

    map<long unsigned int,MapPoint*> mpMapPointId;
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        pMPi->UpdateMap(this);
        mpMapPointId[pMPi->mnId] = pMPi;
    }

    map<long unsigned int, KeyFrame*> mpKeyFrameId;
    for(KeyFrame* pKFi : mspKeyFrames)
    {
        if(!pKFi || pKFi->isBad())
            continue;

        pKFi->UpdateMap(this);
        pKFi->SetORBVocabulary(pORBVoc);
        pKFi->SetKeyFrameDatabase(pKFDB);
        mpKeyFrameId[pKFi->mnId] = pKFi;
    }

    // References reconstruction between different instances
    for(MapPoint* pMPi : mspMapPoints)
    {
        if(!pMPi || pMPi->isBad())
            continue;

        pMPi->PostLoad(mpKeyFrameId, mpMapPointId);
    }

    for(KeyFrame* pKFi : mspKeyFrames)
    {
        if(!pKFi || pKFi->isBad())
            continue;

        pKFi->PostLoad(mpKeyFrameId, mpMapPointId, mpCams);
        pKFDB->add(pKFi);
    }


    if(mnBackupKFinitialID != -1)
    {
        mpKFinitial = mpKeyFrameId[mnBackupKFinitialID];
    }

    if(mnBackupKFlowerID != -1)
    {
        mpKFlowerID = mpKeyFrameId[mnBackupKFlowerID];
    }

    mvpKeyFrameOrigins.clear();
    mvpKeyFrameOrigins.reserve(mvBackupKeyFrameOriginsId.size());
    for(int i = 0; i < mvBackupKeyFrameOriginsId.size(); ++i)
    {
        mvpKeyFrameOrigins.push_back(mpKeyFrameId[mvBackupKeyFrameOriginsId[i]]);
    }

    mvpBackupMapPoints.clear();
}


} //namespace ORB_SLAM3
