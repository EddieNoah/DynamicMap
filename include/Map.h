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


#ifndef MAP_H
#define MAP_H

#include "MapPoint.h"
#include "KeyFrame.h"

#include <set>
#include <pangolin/pangolin.h>
#include <atomic>
#include <mutex>
#include <limits>
#include <stdexcept>

#include <boost/serialization/base_object.hpp>
#include <boost/serialization/version.hpp>


namespace ORB_SLAM3
{

class MapPoint;
class KeyFrame;
class Atlas;
class KeyFrameDatabase;

class Map
{
    friend class boost::serialization::access;

    template<class Archive>
    void serialize(Archive &ar, const unsigned int version)
    {
        ar & mnId;
        ar & mnInitKFid;
        ar & mnMaxKFid;
        ar & mnBigChangeIdx;
        // mnCoordinateRevisionEpoch is runtime-only.  It protects consumers
        // from coordinate changes during the current process and does not
        // alter the existing Atlas serialization format.

        // Save/load a set structure, the set structure is broken in libboost 1.58 for ubuntu 16.04, a vector is serializated
        //ar & mspKeyFrames;
        //ar & mspMapPoints;
        ar & mvpBackupKeyFrames;
        ar & mvpBackupMapPoints;

        ar & mvBackupKeyFrameOriginsId;

        ar & mnBackupKFinitialID;
        ar & mnBackupKFlowerID;

        ar & mbImuInitialized;
        ar & mbIsInertial;
        ar & mbIMU_BA1;
        ar & mbIMU_BA2;
        // Version 0 atlases used a gravity-aligned world implicitly. Keep
        // loading them as -Z; version 1 persists arbitrary metric worlds.
        if(version >= 1)
        {
            ar & mGravity.x();
            ar & mGravity.y();
            ar & mGravity.z();
            if(Archive::is_loading::value &&
               (!mGravity.allFinite() ||
                std::abs(mGravity.norm() - IMU::GRAVITY_VALUE) > 1e-3f))
                throw std::runtime_error("Invalid gravity in Map archive");
        }
        else if(Archive::is_loading::value)
            mGravity = Eigen::Vector3f(0.0f, 0.0f, -IMU::GRAVITY_VALUE);
    }

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Map();
    Map(int initKFid);
    ~Map();

    void AddKeyFrame(KeyFrame* pKF);
    void AddMapPoint(MapPoint* pMP);
    void EraseMapPoint(MapPoint* pMP);
    void EraseKeyFrame(KeyFrame* pKF);
    void SetReferenceMapPoints(const std::vector<MapPoint*> &vpMPs);
    void InformNewBigChange();
    int GetLastBigChangeIdx();
    // Notify installation of a backend correction in the existing world
    // frame (loop/essential-graph correction or GBA).  External snapshots and
    // bridges must refresh, but absolute keyframe measurements remain in the
    // same world: only their revision binding changes, not their values.
    // Call with mMutexMapUpdate held.  An actual world-frame change must use
    // ApplyScaledRotation instead.  Ordinary local BA does not publish one.
    void InformCoordinateRevision();
    uint64_t GetCoordinateRevisionEpoch();
    bool IsSameWorldRevision(uint64_t revision) const;
    // Caller holds mMutexMapUpdate. Refresh stored pixel-only observations
    // through one shared relation, including KFs still in the mapping queue.
    // Tiny alignment changes are batched; scan end forces exact synchronization.
    bool UpdateMapReprojectionAlignment(const std::string& source,
        const Sophus::SE3f& world_from_map,
        const std::vector<KeyFrame*>& pending = {}, bool force = false);
    bool GetMapReprojectionAlignment(const std::string& source,
        Sophus::SE3f* world_from_map, float* scale = nullptr) const;
    bool HasMapReprojectionAlignment() const;
    // Estimate changes are distinct from world-coordinate changes. Caller
    // holds mMutexMapUpdate. Native BA commits the relation with its states;
    // original map XYZ/pixels and the coordinate revision remain unchanged.
    bool CommitMapReprojectionAlignment(const std::string& source,
        const Sophus::SE3f& world_from_map, float scale = 1.0f);
    void StageMapReprojectionAlignment(unsigned long loop_id,
        const std::string& source, const Sophus::SE3f& world_from_map, float scale);
    bool CommitStagedMapReprojectionAlignment(unsigned long loop_id);
    // Once an external persistent-map world has been installed, periodic
    // monocular VI scale refinement must not re-scale or tilt that world.
    // Runtime-only: a freshly created or loaded Map starts unanchored.
    void MarkExternalWorldInstalled();
    bool IsExternalWorldInstalled() const;
    // Commit the world-changing part of periodic monocular VI scale
    // refinement. The caller holds mMutexMapUpdate. Once an external world
    // is installed this becomes a no-op, so the persistent-map coordinates
    // cannot be silently replaced by a later inertial-only estimate.
    bool TryApplyInertialScaleRefinement(const Sophus::SE3f &T,
                                         float scale,
                                         bool scale_velocity = true);
    // The caller holds mMutexMapUpdate. Backend-only revisions may rebind a
    // queued measurement; reset/world transforms cannot.
    bool RebindQueuedGlobalPosePrior(GlobalPosePrior* prior);

    std::vector<KeyFrame*> GetAllKeyFrames();
    std::vector<MapPoint*> GetAllMapPoints();
    std::vector<MapPoint*> GetReferenceMapPoints();

    long unsigned int MapPointsInMap();
    long unsigned  KeyFramesInMap();

    long unsigned int GetId();

    long unsigned int GetInitKFid();
    void SetInitKFid(long unsigned int initKFif);
    long unsigned int GetMaxKFid();

    KeyFrame* GetOriginKF();

    void SetCurrentMap();
    void SetStoredMap();

    bool HasThumbnail();
    bool IsInUse();

    void SetBad();
    bool IsBad();

    void clear();

    int GetMapChangeIndex();
    void IncreaseChangeIndex();
    int GetLastMapChange();
    void SetLastMapChange(int currentChangeId);

    void SetImuInitialized();
    bool isImuInitialized();
    void ResetInertialInitialization();
    // Physical acceleration in this Map's world, in m/s^2. Setting it does
    // not initialize IMU states or change the map's coordinate revision.
    Eigen::Vector3f GetGravity() const;
    bool SetGravity(const Eigen::Vector3f& gravity);

    // Re-express the complete world, including valid absolute observations,
    // by x_new = s * R * x_old + t.  Call with mMutexMapUpdate held.
    void ApplyScaledRotation(const Sophus::SE3f &T, const float s, const bool bScaledVel=false);

    void SetInertialSensor();
    bool IsInertial();
    void SetIniertialBA1();
    void SetIniertialBA2();
    bool GetIniertialBA1();
    bool GetIniertialBA2();

    void PrintEssentialGraph();
    bool CheckEssentialGraph();
    void ChangeId(long unsigned int nId);

    unsigned int GetLowerKFID();

    void PreSave(std::set<GeometricCamera*> &spCams);
    void PostLoad(KeyFrameDatabase* pKFDB, ORBVocabulary* pORBVoc/*, map<long unsigned int, KeyFrame*>& mpKeyFrameId*/, map<unsigned int, GeometricCamera*> &mpCams);

    void printReprojectionError(list<KeyFrame*> &lpLocalWindowKFs, KeyFrame* mpCurrentKF, string &name, string &name_folder);

    vector<KeyFrame*> mvpKeyFrameOrigins;
    vector<unsigned long int> mvBackupKeyFrameOriginsId;
    KeyFrame* mpFirstRegionKF;
    std::mutex mMutexMapUpdate;

    // This avoid that two points are created simultaneously in separate threads (id conflict)
    std::mutex mMutexPointCreation;

    bool mbFail;

    // Size of the thumbnail (always in power of 2)
    static const int THUMB_WIDTH = 512;
    static const int THUMB_HEIGHT = 512;

    static long unsigned int nNextId;

    // DEBUG: show KFs which are used in LBA
    std::set<long unsigned int> msOptKFs;
    std::set<long unsigned int> msFixedKFs;

protected:

    long unsigned int mnId;

    std::set<MapPoint*> mspMapPoints;
    std::set<KeyFrame*> mspKeyFrames;

    // Save/load, the set structure is broken in libboost 1.58 for ubuntu 16.04, a vector is serializated
    std::vector<MapPoint*> mvpBackupMapPoints;
    std::vector<KeyFrame*> mvpBackupKeyFrames;

    KeyFrame* mpKFinitial;
    KeyFrame* mpKFlowerID;

    unsigned long int mnBackupKFinitialID;
    unsigned long int mnBackupKFlowerID;

    std::vector<MapPoint*> mvpReferenceMapPoints;

    bool mbImuInitialized;
    Eigen::Vector3f mGravity{0.0f, 0.0f, -IMU::GRAVITY_VALUE};

    int mnMapChange;
    int mnMapChangeNotified;

    long unsigned int mnInitKFid;
    long unsigned int mnMaxKFid;
    //long unsigned int mnLastLoopKFid;

    // Index related to a big change in the map (loop closure, global BA)
    int mnBigChangeIdx;
    uint64_t mnCoordinateRevisionEpoch{0};
    uint64_t mnWorldRevisionBarrier{0};
    std::atomic<bool> mbExternalWorldInstalled{false};
    bool mbMapReprojectionAlignment{false};
    std::string mMapReprojectionSource;
    Sophus::SE3f mWorldFromPriorMap;
    unsigned long mnMapAlignmentGlobalBA{std::numeric_limits<unsigned long>::max()};
    uint64_t mnStagedMapAlignmentRevision{0};
    std::string mStagedMapAlignmentSource;
    Sophus::SE3f mStagedWorldFromPriorMap;
    float mfStagedPriorMapWorldScale{1.0f};
    float mfPriorMapWorldScale{1.0f};


    // View of the map in aerial sight (for the AtlasViewer)
    GLubyte* mThumbnail;

    bool mIsInUse;
    bool mHasTumbnail;
    std::atomic<bool> mbBad{false};

    bool mbIsInertial;
    bool mbIMU_BA1;
    bool mbIMU_BA2;

    // Mutex
    mutable std::mutex mMutexMap;

};

} //namespace ORB_SLAM3

BOOST_CLASS_VERSION(ORB_SLAM3::Map, 1)

#endif // MAP_H
