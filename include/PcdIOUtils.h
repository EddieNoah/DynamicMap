#ifndef PCD_IO_UTILS_H
#define PCD_IO_UTILS_H

#include <boost/filesystem.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>

#include <exception>
#include <fstream>
#include <iostream>
#include <string>

namespace ORB_SLAM3 {

// PCL's binary writer calls posix_fallocate(), which fails on common shared
// folders such as HGFS. Write locally first, then stream the finished file to
// a staging path and replace the destination only after the copy succeeds.
template <typename PointT>
bool SavePCDBinaryPortable(const std::string& outputPath,
                           const pcl::PointCloud<PointT>& cloud,
                           const char* owner) {
    namespace fs = boost::filesystem;
    const std::string prefix = owner ? owner : "PCD";
    const fs::path destination(outputPath);
    const fs::path directory = destination.parent_path();
    boost::system::error_code error;
    if (!directory.empty() && !fs::exists(directory, error)) {
        error.clear();
        fs::create_directories(directory, error);
        if (error) {
            std::cerr << "[" << prefix << "] cannot create output directory: "
                      << directory.string() << " (" << error.message() << ")"
                      << std::endl;
            return false;
        }
    }

    const fs::path localTemporary = fs::temp_directory_path() /
        fs::unique_path("dynamicmap-pcd-%%%%-%%%%-%%%%.pcd");
    const fs::path staging(outputPath + ".writing");
    const fs::path backup(outputPath + ".previous");

    try {
        if (pcl::io::savePCDFileBinary(localTemporary.string(), cloud) < 0) {
            std::cerr << "[" << prefix << "] cannot write local temporary PCD: "
                      << localTemporary.string() << std::endl;
            fs::remove(localTemporary, error);
            return false;
        }
    } catch (const std::exception& exception) {
        std::cerr << "[" << prefix << "] local PCD write failed: "
                  << exception.what() << std::endl;
        fs::remove(localTemporary, error);
        return false;
    }

    bool copied = false;
    {
        std::ifstream input(localTemporary.string().c_str(), std::ios::binary);
        std::ofstream output(staging.string().c_str(),
                             std::ios::binary | std::ios::trunc);
        if (input && output) {
            output << input.rdbuf();
            output.flush();
            copied = (input.good() || input.eof()) && output.good();
        }
    }
    error.clear();
    fs::remove(localTemporary, error);
    if (!copied) {
        error.clear();
        fs::remove(staging, error);
        std::cerr << "[" << prefix << "] cannot copy PCD to staging path: "
                  << staging.string() << std::endl;
        return false;
    }

    error.clear();
    fs::remove(backup, error);
    error.clear();
    if (fs::exists(destination, error) && !error) {
        fs::rename(destination, backup, error);
        if (error) {
            boost::system::error_code cleanupError;
            fs::remove(staging, cleanupError);
            std::cerr << "[" << prefix << "] cannot stage previous PCD: "
                      << outputPath << " (" << error.message() << ")" << std::endl;
            return false;
        }
    }

    error.clear();
    fs::rename(staging, destination, error);
    if (error) {
        boost::system::error_code rollbackError;
        if (fs::exists(backup, rollbackError)) {
            rollbackError.clear();
            fs::rename(backup, destination, rollbackError);
        }
        rollbackError.clear();
        fs::remove(staging, rollbackError);
        std::cerr << "[" << prefix << "] cannot commit PCD: "
                  << outputPath << " (" << error.message() << ")" << std::endl;
        return false;
    }

    error.clear();
    fs::remove(backup, error);
    return true;
}

} // namespace ORB_SLAM3

#endif // PCD_IO_UTILS_H
