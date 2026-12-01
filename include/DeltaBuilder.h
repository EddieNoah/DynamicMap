#ifndef DELTA_BUILDER_H
#define DELTA_BUILDER_H

#include "ObservationDelta.h"
#include "MapUpdater.h"

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace ORB_SLAM3 {

class Map;
class KeyFrame;

class DeltaBuilder {
public:
    DeltaBuilder(std::string robot_id, float voxelSize);

    // 输入：本次跑图得到的新地图 + 已经求出的 T_client_to_global（粗+ICP）
    //       + 关键帧位姿（客户端坐标系下）
    //       + 本次相机的可视半径（米）
    ObservationDelta Build(
        Map* pNewMap,
        const Eigen::Matrix4f& T_client_to_global,
        const std::vector<Eigen::Vector3f>& kf_positions_client,
        float observable_radius);

    ObservationDelta Build(
        Map* pNewMap,
        const Eigen::Matrix4f& T_client_to_global,
        const std::vector<KeyFrame*>& keyframes_client,
        float observable_radius);

private:
    std::string mRobotId;
    float       mVoxelSize;
};

} // namespace ORB_SLAM3

#endif // DELTA_BUILDER_H
