#include "MapUpdateViewer.h"

#include <pangolin/pangolin.h>
#include <chrono>
#include <iostream>

namespace ORB_SLAM3 {

MapUpdateViewer::MapUpdateViewer()
    : mbRunning(false), mbFinishRequested(false), mbFinishedFlag(false) {}

MapUpdateViewer::~MapUpdateViewer() {
    Shutdown();
}

void MapUpdateViewer::Start(const std::string& windowName) {
    if (mbRunning.load()) return;
    mbFinishRequested.store(false);
    mbFinishedFlag.store(false);
    mbRunning.store(true);
    mThread = std::thread(&MapUpdateViewer::Run, this, windowName);
}

void MapUpdateViewer::SetInitialPoints(const std::vector<Eigen::Vector3f>& points) {
    std::lock_guard<std::mutex> lock(mMutex);
    mInitialPoints = points;
}

void MapUpdateViewer::SetAlignedNewPoints(const std::vector<Eigen::Vector3f>& points) {
    std::lock_guard<std::mutex> lock(mMutex);
    mAlignedNewPoints = points;
}

void MapUpdateViewer::SetOldVoxels(const std::vector<Eigen::Vector3i>& keys, float voxelSize) {
    std::lock_guard<std::mutex> lock(mMutex);
    mOldVoxelKeys = keys;
    mOldVoxelSize = voxelSize;
}

void MapUpdateViewer::SetNewVoxels(const std::vector<Eigen::Vector3i>& keys, float voxelSize) {
    std::lock_guard<std::mutex> lock(mMutex);
    mNewVoxelKeys = keys;
    mNewVoxelSize = voxelSize;
}

void MapUpdateViewer::SetBeliefField(const std::vector<Eigen::Vector3f>& centroids,
                                     const std::vector<float>& beliefs) {
    std::lock_guard<std::mutex> lock(mMutex);
    mBeliefCentroids = centroids;
    mBeliefValues    = beliefs;
}

void MapUpdateViewer::SetCandidateVoxels(const std::vector<Eigen::Vector3i>& keys, float voxelSize) {
    std::lock_guard<std::mutex> lock(mMutex);
    mCandidateVoxelKeys = keys;
    mCandidateVoxelSize = voxelSize;
}

void MapUpdateViewer::SetCameraFrustums(const std::vector<CameraFrustum>& frustums) {
    std::lock_guard<std::mutex> lock(mMutex);
    mCameraFrustums = frustums;
}

void MapUpdateViewer::AddRemovedPoints(const std::vector<Eigen::Vector3f>& points) {
    if (points.empty()) return;
    std::lock_guard<std::mutex> lock(mMutex);
    mRemovedPoints.insert(mRemovedPoints.end(), points.begin(), points.end());
}

void MapUpdateViewer::AddAddedPoints(const std::vector<Eigen::Vector3f>& points) {
    if (points.empty()) return;
    std::lock_guard<std::mutex> lock(mMutex);
    mAddedPoints.insert(mAddedPoints.end(), points.begin(), points.end());
}

void MapUpdateViewer::SetFinished() {
    mbFinishedFlag.store(true);
}

void MapUpdateViewer::WaitUntilClosed() {
    if (mThread.joinable()) {
        mThread.join();
    }
    mbRunning.store(false);
}

void MapUpdateViewer::Shutdown() {
    mbFinishRequested.store(true);
    if (mThread.joinable()) {
        mThread.join();
    }
    mbRunning.store(false);
}

static void DrawPointSet(const std::vector<Eigen::Vector3f>& pts,
                         float r, float g, float b, float size) {
    if (pts.empty()) return;
    glPointSize(size);
    glColor3f(r, g, b);
    glBegin(GL_POINTS);
    for (const auto& p : pts) {
        glVertex3f(p.x(), p.y(), p.z());
    }
    glEnd();
}

static void DrawVoxelGrid(const std::vector<Eigen::Vector3i>& keys,
                          float voxelSize,
                          float r, float g, float b, float a) {
    if (keys.empty() || voxelSize <= 0.0f) return;
    glLineWidth(1.0f);
    glColor4f(r, g, b, a);
    glBegin(GL_LINES);
    for (const auto& k : keys) {
        float x0 = k.x() * voxelSize;
        float y0 = k.y() * voxelSize;
        float z0 = k.z() * voxelSize;
        float x1 = x0 + voxelSize;
        float y1 = y0 + voxelSize;
        float z1 = z0 + voxelSize;
        glVertex3f(x0, y0, z0); glVertex3f(x1, y0, z0);
        glVertex3f(x1, y0, z0); glVertex3f(x1, y1, z0);
        glVertex3f(x1, y1, z0); glVertex3f(x0, y1, z0);
        glVertex3f(x0, y1, z0); glVertex3f(x0, y0, z0);
        glVertex3f(x0, y0, z1); glVertex3f(x1, y0, z1);
        glVertex3f(x1, y0, z1); glVertex3f(x1, y1, z1);
        glVertex3f(x1, y1, z1); glVertex3f(x0, y1, z1);
        glVertex3f(x0, y1, z1); glVertex3f(x0, y0, z1);
        glVertex3f(x0, y0, z0); glVertex3f(x0, y0, z1);
        glVertex3f(x1, y0, z0); glVertex3f(x1, y0, z1);
        glVertex3f(x1, y1, z0); glVertex3f(x1, y1, z1);
        glVertex3f(x0, y1, z0); glVertex3f(x0, y1, z1);
    }
    glEnd();
}

// belief ∈ [0,1] → RGB：0=蓝、0.5=灰、1=红
static void BeliefToColor(float b, float& r, float& g, float& bl) {
    b = std::max(0.0f, std::min(1.0f, b));
    if (b < 0.5f) {
        float t = b / 0.5f;        // 0..1
        r  = t * 0.5f;
        g  = t * 0.5f;
        bl = 1.0f - t * 0.5f;
    } else {
        float t = (b - 0.5f) / 0.5f; // 0..1
        r  = 0.5f + t * 0.5f;
        g  = 0.5f * (1.0f - t);
        bl = 0.5f * (1.0f - t);
    }
}

static void DrawBeliefField(const std::vector<Eigen::Vector3f>& pts,
                            const std::vector<float>& bs, float size) {
    if (pts.empty() || pts.size() != bs.size()) return;
    glPointSize(size);
    glBegin(GL_POINTS);
    for (size_t i = 0; i < pts.size(); ++i) {
        float r, g, b;
        BeliefToColor(bs[i], r, g, b);
        glColor3f(r, g, b);
        glVertex3f(pts[i].x(), pts[i].y(), pts[i].z());
    }
    glEnd();
}

static void DrawCameraFrustums(const std::vector<MapUpdateViewer::CameraFrustum>& frustums) {
    if (frustums.empty()) return;
    glLineWidth(1.5f);
    glColor4f(0.75f, 0.35f, 1.0f, 0.75f);
    glBegin(GL_LINES);
    for (const auto& f : frustums) {
        for (int i = 0; i < 4; ++i) {
            glVertex3f(f.origin.x(), f.origin.y(), f.origin.z());
            glVertex3f(f.corners[i].x(), f.corners[i].y(), f.corners[i].z());
        }
        for (int i = 0; i < 4; ++i) {
            const auto& a = f.corners[i];
            const auto& b = f.corners[(i + 1) % 4];
            glVertex3f(a.x(), a.y(), a.z());
            glVertex3f(b.x(), b.y(), b.z());
        }
    }
    glEnd();

    glPointSize(4.0f);
    glColor3f(0.95f, 0.65f, 1.0f);
    glBegin(GL_POINTS);
    for (const auto& f : frustums) {
        glVertex3f(f.origin.x(), f.origin.y(), f.origin.z());
    }
    glEnd();
}

void MapUpdateViewer::Run(std::string windowName) {
    pangolin::CreateWindowAndBind(windowName, 1024, 768);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    constexpr int kMenuWidth = 270;
    pangolin::CreatePanel("menu").SetBounds(
        0.0, 1.0, 0.0, pangolin::Attach::Pix(kMenuWidth));
    pangolin::Var<bool> menuShowInitial("menu.Previous Map (white)", true, true);
    pangolin::Var<bool> menuShowAligned("menu.Current Observation (blue)", false, true);
    pangolin::Var<bool> menuShowAdded("menu.Committed Additions (green)", true, true);
    pangolin::Var<bool> menuShowRemoved("menu.Committed Removals (red)", true, true);
    pangolin::Var<bool> menuShowOldVoxels("menu.Previous Occupied Voxels", false, true);
    pangolin::Var<bool> menuShowNewVoxels("menu.Current Observed Voxels", false, true);
    pangolin::Var<bool> menuShowBelief("menu.Show Belief Heatmap", false, true);
    pangolin::Var<bool> menuShowCandidate("menu.Show Candidate Voxels", false, true);
    pangolin::Var<bool> menuShowFrustums("menu.Show Frustums (purple)", false, true);
    pangolin::Var<float> menuPointSize("menu.Point Size", 2.0f, 1.0f, 6.0f);
    pangolin::Var<std::string> menuStatus("menu.Status", std::string("Diffing..."));
    pangolin::Var<int> menuNumInitial("menu.# Previous shown", 0);
    pangolin::Var<int> menuNumAligned("menu.# Observation shown", 0);
    pangolin::Var<int> menuNumAdded("menu.# Additions shown", 0);
    pangolin::Var<int> menuNumRemoved("menu.# Removals shown", 0);
    pangolin::Var<int> menuNumOldVox("menu.# Previous vox shown", 0);
    pangolin::Var<int> menuNumNewVox("menu.# Observed vox shown", 0);
    pangolin::Var<int> menuNumBelief("menu.# Belief shown", 0);
    pangolin::Var<int> menuNumCandidate("menu.# Candidates shown", 0);
    pangolin::Var<int> menuNumFrustums("menu.# Frustums", 0);

    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, 500, 500, 512, 389, 0.1, 1000),
        pangolin::ModelViewLookAt(0, -5, -10, 0, 0, 0, 0.0, -1.0, 0.0));

    pangolin::View& d_cam = pangolin::CreateDisplay()
        .SetBounds(0.0, 1.0, pangolin::Attach::Pix(kMenuWidth), 1.0,
                   -(1024.0f - static_cast<float>(kMenuWidth)) / 768.0f)
        .SetHandler(new pangolin::Handler3D(s_cam));

    while (!mbFinishRequested.load() && !pangolin::ShouldQuit()) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);

        d_cam.Activate(s_cam);

        std::vector<Eigen::Vector3f> initialCopy, alignedCopy, removedCopy, addedCopy;
        std::vector<Eigen::Vector3i> oldVoxCopy, newVoxCopy, candVoxCopy;
        std::vector<Eigen::Vector3f> beliefPts;
        std::vector<float> beliefVals;
        std::vector<CameraFrustum> frustumsCopy;
        float oldVoxSize = 0.0f, newVoxSize = 0.0f, candVoxSize = 0.0f;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            initialCopy = mInitialPoints;
            alignedCopy = mAlignedNewPoints;
            removedCopy = mRemovedPoints;
            addedCopy = mAddedPoints;
            oldVoxCopy = mOldVoxelKeys;
            newVoxCopy = mNewVoxelKeys;
            oldVoxSize = mOldVoxelSize;
            newVoxSize = mNewVoxelSize;
            beliefPts  = mBeliefCentroids;
            beliefVals = mBeliefValues;
            candVoxCopy = mCandidateVoxelKeys;
            candVoxSize = mCandidateVoxelSize;
            frustumsCopy = mCameraFrustums;
        }

        menuNumInitial = static_cast<int>(initialCopy.size());
        menuNumAligned = static_cast<int>(alignedCopy.size());
        menuNumAdded = static_cast<int>(addedCopy.size());
        menuNumRemoved = static_cast<int>(removedCopy.size());
        menuNumOldVox = static_cast<int>(oldVoxCopy.size());
        menuNumNewVox = static_cast<int>(newVoxCopy.size());
        menuNumBelief = static_cast<int>(beliefPts.size());
        menuNumCandidate = static_cast<int>(candVoxCopy.size());
        menuNumFrustums = static_cast<int>(frustumsCopy.size());
        menuStatus = mbFinishedFlag.load() ? std::string("Done")
                                           : std::string("Diffing...");

        float ps = menuPointSize.Get();
        if (menuShowInitial) DrawPointSet(initialCopy, 1.0f, 1.0f, 1.0f, ps);
        if (menuShowAligned) DrawPointSet(alignedCopy, 0.2f, 0.4f, 1.0f, ps);
        if (menuShowRemoved) DrawPointSet(removedCopy, 1.0f, 0.0f, 0.0f, ps + 1.0f);
        if (menuShowAdded)   DrawPointSet(addedCopy,   0.0f, 1.0f, 0.0f, ps + 1.0f);
        if (menuShowOldVoxels) DrawVoxelGrid(oldVoxCopy, oldVoxSize, 0.7f, 0.7f, 0.7f, 0.4f);
        if (menuShowNewVoxels) DrawVoxelGrid(newVoxCopy, newVoxSize, 0.0f, 1.0f, 1.0f, 0.4f);
        if (menuShowBelief) DrawBeliefField(beliefPts, beliefVals, ps + 1.0f);
        if (menuShowCandidate) DrawVoxelGrid(candVoxCopy, candVoxSize, 1.0f, 1.0f, 0.0f, 0.6f);
        if (menuShowFrustums) DrawCameraFrustums(frustumsCopy);

        pangolin::FinishFrame();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }

    pangolin::DestroyWindow(windowName);
    mbRunning.store(false);
}

} // namespace ORB_SLAM3
