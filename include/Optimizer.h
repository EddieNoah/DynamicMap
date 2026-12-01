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


#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "Map.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "LoopClosing.h"
#include "Frame.h"
#include "GlobalPosePrior.h"
#include "RelativeMapConstraint.h"

#include <cstdint>

#include <atomic>
#include <math.h>

#include "third_party/g2o/g2o/types/types_seven_dof_expmap.h"
#include "third_party/g2o/g2o/core/sparse_block_matrix.h"
#include "third_party/g2o/g2o/core/block_solver.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "third_party/g2o/g2o/core/optimization_algorithm_gauss_newton.h"
#include "third_party/g2o/g2o/solvers/linear_solver_eigen.h"
#include "third_party/g2o/g2o/types/types_six_dof_expmap.h"
#include "third_party/g2o/g2o/core/robust_kernel_impl.h"
#include "third_party/g2o/g2o/solvers/linear_solver_dense.h"

namespace ORB_SLAM3
{

class LoopClosing;

class Optimizer
{
public:

    void static BundleAdjustment(const std::vector<KeyFrame*> &vpKF, const std::vector<MapPoint*> &vpMP,
                                 int nIterations = 5, std::atomic_bool *pbStopFlag=NULL, const unsigned long nLoopKF=0,
                                 const bool bRobust = true,
                                 const bool mapUpdateLockHeld = false);
    void static GlobalBundleAdjustemnt(Map* pMap, int nIterations=5, std::atomic_bool *pbStopFlag=NULL,
                                       const unsigned long nLoopKF=0, const bool bRobust = true,
                                       const bool mapUpdateLockHeld = false);
    void static FullInertialBA(Map *pMap, int its, const bool bFixLocal=false, const unsigned long nLoopKF=0, std::atomic_bool *pbStopFlag=NULL, bool bInit=false, float priorG = 1e2, float priorA=1e6, Eigen::VectorXd *vSingVal = NULL, bool *bHess=NULL);

    void static LocalBundleAdjustment(KeyFrame* pKF, std::atomic_bool *pbStopFlag, Map *pMap, int& num_fixedKF, int& num_OptKF, int& num_MPs, int& num_edges);

    // Optimize a frame against its tracked MapPoints.  When supplied, the
    // optional absolute prior is added as a robust unary SE(3) constraint;
    // the prior must already be expressed in the active SLAM world frame.
    int static PoseOptimization(Frame* pFrame,
                                const GlobalPosePrior* pPrior = nullptr,
                                bool* priorEdgeAdded = nullptr,
                                const RelativeMapConstraint* pRelative = nullptr,
                                bool* relativeEdgeAdded = nullptr);
    int static PoseInertialOptimizationLastKeyFrame(
        Frame* pFrame, bool bRecInit = false,
        const GlobalPosePrior* pPrior = nullptr,
        bool* priorEdgeAdded = nullptr,
        const RelativeMapConstraint* pRelative = nullptr,
        bool* relativeEdgeAdded = nullptr);
    int static PoseInertialOptimizationLastFrame(
        Frame *pFrame, bool bRecInit = false,
        const GlobalPosePrior* pPrior = nullptr,
        bool* priorEdgeAdded = nullptr,
        const RelativeMapConstraint* pRelative = nullptr,
        bool* relativeEdgeAdded = nullptr);

    // if bFixScale is true, 6DoF optimization (stereo,rgbd), 7DoF otherwise (mono)
    void static OptimizeEssentialGraph(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
                                       const LoopClosing::KeyFrameAndPose &NonCorrectedSim3,
                                       const LoopClosing::KeyFrameAndPose &CorrectedSim3,
                                       const map<KeyFrame *, set<KeyFrame *> > &LoopConnections,
                                       const bool &bFixScale);
    void static OptimizeEssentialGraph(KeyFrame* pCurKF, vector<KeyFrame*> &vpFixedKFs, vector<KeyFrame*> &vpFixedCorrectedKFs,
                                       vector<KeyFrame*> &vpNonFixedKFs, vector<MapPoint*> &vpNonCorrectedMPs);

    // For inertial loopclosing
    void static OptimizeEssentialGraph4DoF(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
                                       const LoopClosing::KeyFrameAndPose &NonCorrectedSim3,
                                       const LoopClosing::KeyFrameAndPose &CorrectedSim3,
                                       const map<KeyFrame *, set<KeyFrame *> > &LoopConnections);


    // if bFixScale is true, optimize SE3 (stereo,rgbd), Sim3 otherwise (mono) (NEW)
    static int OptimizeSim3(KeyFrame* pKF1, KeyFrame* pKF2, std::vector<MapPoint *> &vpMatches1,
                            g2o::Sim3 &g2oS12, const float th2, const bool bFixScale,
                            Eigen::Matrix<double,7,7> &mAcumHessian, const bool bAllPoints=false);

    // For inertial systems

    // Runtime diagnostics for the latest merge BA.  These counters are
    // intentionally read-only from callers; they make it possible to verify
    // that fixed-map observations were actually inserted into the welding
    // optimizer instead of merely logging that a prior existed.
    struct MergeInertialBAStats
    {
        int map_prior_keyframes = 0;
        int map_prior_edges = 0;
        uint64_t map_id = 0;
        uint64_t coordinate_revision = 0;
    };

    static MergeInertialBAStats GetLastMergeInertialBAStats();
    static void ResetLastMergeInertialBAStats();

    void static LocalInertialBA(KeyFrame* pKF, std::atomic_bool *pbStopFlag, Map *pMap, int& num_fixedKF, int& num_OptKF, int& num_MPs, int& num_edges, bool bLarge = false, bool bRecInit = false);
    void static MergeInertialBA(KeyFrame* pCurrKF, KeyFrame* pMergeKF, bool *pbStopFlag, Map *pMap, LoopClosing::KeyFrameAndPose &corrPoses);

    // Local BA in welding area when two maps are merged
    void static LocalBundleAdjustment(KeyFrame* pMainKF,vector<KeyFrame*> vpAdjustKF, vector<KeyFrame*> vpFixedKF, bool *pbStopFlag);

    // Marginalize block element (start:end,start:end). Perform Schur complement.
    // Marginalized elements are filled with zeros.
    static Eigen::MatrixXd Marginalize(const Eigen::MatrixXd &H, const int &start, const int &end);

    // Inertial pose-graph
    void static InertialOptimization(Map *pMap, Eigen::Matrix3d &Rwg, double &scale, Eigen::Vector3d &bg, Eigen::Vector3d &ba, bool bMono, Eigen::MatrixXd  &covInertial, bool bFixedVel=false, bool bGauss=false, float priorG = 1e2, float priorA = 1e6);
    void static InertialOptimization(Map *pMap, Eigen::Vector3d &bg, Eigen::Vector3d &ba, float priorG = 1e2, float priorA = 1e6);
    void static InertialOptimization(Map *pMap, Eigen::Matrix3d &Rwg, double &scale);

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
};

} //namespace ORB_SLAM3

#endif // OPTIMIZER_H
