#include "BeliefMap.h"

#include <boost/filesystem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = boost::filesystem;

namespace {

struct Options {
    std::string repository;
    std::string output;
    int seed_observers = 32;
    int minimum_live_positive = 0;
    int minimum_total_negative = 0;
    float minimum_belief = 0.0f;
    float maximum_sigma_m = std::numeric_limits<float>::infinity();
    bool committed_only = true;
};

void Usage(const char* program) {
    std::cerr
        << "Usage: " << program << " REPOSITORY OUTPUT.pcd [options]\n"
        << "  --seed-observers N\n"
        << "  --min-live-positive N\n"
        << "  --min-total-negative N\n"
        << "  --min-belief P\n"
        << "  --max-sigma M\n"
        << "  --include-pending\n";
}

bool ParseInt(const char* value, int& output) {
    try {
        size_t consumed = 0;
        const int parsed = std::stoi(value, &consumed);
        if (consumed != std::string(value).size()) return false;
        output = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseFloat(const char* value, float& output) {
    try {
        size_t consumed = 0;
        const float parsed = std::stof(value, &consumed);
        if (consumed != std::string(value).size() ||
            !std::isfinite(parsed)) {
            return false;
        }
        output = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseOptions(int argc, char** argv, Options& options) {
    if (argc < 3) return false;
    options.repository = argv[1];
    options.output = argv[2];
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--include-pending") {
            options.committed_only = false;
            continue;
        }
        if (index + 1 >= argc) return false;
        if (argument == "--seed-observers") {
            if (!ParseInt(argv[++index], options.seed_observers)) return false;
        } else if (argument == "--min-live-positive") {
            if (!ParseInt(argv[++index], options.minimum_live_positive)) {
                return false;
            }
        } else if (argument == "--min-total-negative") {
            if (!ParseInt(argv[++index], options.minimum_total_negative)) {
                return false;
            }
        } else if (argument == "--min-belief") {
            if (!ParseFloat(argv[++index], options.minimum_belief)) return false;
        } else if (argument == "--max-sigma") {
            if (!ParseFloat(argv[++index], options.maximum_sigma_m)) {
                return false;
            }
        } else {
            return false;
        }
    }
    return options.seed_observers >= 0 &&
        options.minimum_live_positive >= 0 &&
        options.minimum_total_negative >= 0 &&
        options.minimum_belief >= 0.0f && options.minimum_belief <= 1.0f &&
        options.maximum_sigma_m >= 0.0f;
}

float SigmaNorm(const ORB_SLAM3::BeliefVoxel& voxel) {
    return voxel.Sigma().norm();
}

bool WriteAsciiPcd(
    const std::string& path,
    const std::vector<Eigen::Vector3f,
        Eigen::aligned_allocator<Eigen::Vector3f>>& points) {
    const fs::path output(path);
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    const fs::path temporary = output.string() + ".tmp";
    std::ofstream stream(temporary.string());
    if (!stream) return false;
    stream << "# .PCD v0.7 - Point Cloud Data file format\n"
           << "VERSION 0.7\n"
           << "FIELDS x y z\n"
           << "SIZE 4 4 4\n"
           << "TYPE F F F\n"
           << "COUNT 1 1 1\n"
           << "WIDTH " << points.size() << "\n"
           << "HEIGHT 1\n"
           << "VIEWPOINT 0 0 0 1 0 0 0\n"
           << "POINTS " << points.size() << "\n"
           << "DATA ascii\n";
    stream.precision(9);
    for (const Eigen::Vector3f& point : points) {
        stream << point.x() << ' ' << point.y() << ' ' << point.z() << '\n';
    }
    stream.close();
    if (!stream) return false;
    if (fs::exists(output)) fs::remove(output);
    fs::rename(temporary, output);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    if (!ParseOptions(argc, argv, options)) {
        Usage(argv[0]);
        return 2;
    }

    ORB_SLAM3::BeliefMap map(0.05f);
    if (!map.Load(options.repository)) return 1;
    const std::vector<ORB_SLAM3::BeliefVoxel> voxels = map.Snapshot();
    std::vector<Eigen::Vector3f,
        Eigen::aligned_allocator<Eigen::Vector3f>> points;
    points.reserve(voxels.size());
    size_t committed = 0;
    size_t seedLike = 0;
    size_t seedObserved = 0;
    size_t nonSeed = 0;
    for (const ORB_SLAM3::BeliefVoxel& voxel : voxels) {
        if (voxel.tombstoned) continue;
        if (voxel.committed) ++committed;
        if (options.committed_only && !voxel.committed) continue;
        if (!voxel.centroid.allFinite()) continue;
        const bool seeded = voxel.prior_seed;
        const int livePositive = std::max(0, voxel.live_positive);
        if (seeded) {
            ++seedLike;
            if (livePositive > 0) ++seedObserved;
        } else {
            ++nonSeed;
        }
        if (livePositive < options.minimum_live_positive ||
            voxel.n_negative < options.minimum_total_negative ||
            voxel.Belief() < options.minimum_belief ||
            SigmaNorm(voxel) > options.maximum_sigma_m) {
            continue;
        }
        points.push_back(voxel.centroid);
    }
    if (points.empty() || !WriteAsciiPcd(options.output, points)) {
        std::cerr << "[belief-export] failed to write "
                  << options.output << std::endl;
        return 1;
    }
    std::cout << "[belief-export] voxels=" << voxels.size()
              << " committed=" << committed
              << " seed_like=" << seedLike
              << " seed_live_observed=" << seedObserved
              << " non_seed=" << nonSeed
              << " exported=" << points.size()
              << " output=" << options.output << std::endl;
    return 0;
}
