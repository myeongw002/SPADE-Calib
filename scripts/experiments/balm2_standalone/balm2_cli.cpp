// Standalone ROS-free CLI wrapper around official hku-mars/BALM2 (bavoxel.hpp).
// Reads a manifest of KITTI .bin scans + initial 4x4 SE(3) poses, runs BALM2,
// and writes refined 4x4 SE(3) poses + summary metrics.
#include <chrono>
namespace ros {
struct Time {
  double s;
  static Time now() {
    using clk = std::chrono::steady_clock;
    return Time{std::chrono::duration<double>(clk::now().time_since_epoch()).count()};
  }
  double toSec() const { return s; }
};
}  // namespace ros

#include "tools.hpp"
#include "bavoxel.hpp"

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool load_kitti_bin(
    const std::string &path,
    pcl::PointCloud<PointType>::Ptr &cloud,
    float min_range,
    float max_range,
    double downsample_leaf) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    std::cerr << "Failed to open bin: " << path << "\n";
    return false;
  }
  ifs.seekg(0, std::ios::end);
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  if (bytes <= 0 || bytes % 16 != 0) {
    std::cerr << "Invalid KITTI bin size: " << path << "\n";
    return false;
  }
  const size_t n = static_cast<size_t>(bytes) / 16;
  std::vector<float> buf(n * 4);
  ifs.read(reinterpret_cast<char *>(buf.data()), bytes);
  cloud->clear();
  cloud->reserve(n);
  const float min_sq = min_range * min_range;
  const float max_sq = max_range * max_range;
  for (size_t i = 0; i < n; ++i) {
    const float x = buf[4 * i + 0];
    const float y = buf[4 * i + 1];
    const float z = buf[4 * i + 2];
    const float inten = buf[4 * i + 3];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    const float r2 = x * x + y * y + z * z;
    if (r2 < min_sq || r2 > max_sq) continue;
    PointType pt;
    pt.x = x;
    pt.y = y;
    pt.z = z;
    pt.intensity = inten;
    cloud->push_back(pt);
  }
  if (downsample_leaf > 0.0) {
    down_sampling_voxel(*cloud, downsample_leaf);
  }
  return true;
}

bool load_manifest(
    const std::string &manifest_path,
    std::vector<std::string> &scan_paths,
    std::vector<IMUST> &x_buf) {
  std::ifstream ifs(manifest_path);
  if (!ifs.is_open()) {
    std::cerr << "Failed to open manifest: " << manifest_path << "\n";
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string bin_path;
    double m[12];
    if (!(iss >> bin_path)) continue;
    for (int i = 0; i < 12; ++i) {
      if (!(iss >> m[i])) {
        std::cerr << "Malformed manifest line: " << line << "\n";
        return false;
      }
    }
    IMUST st;
    st.R << m[0], m[1], m[2],
            m[4], m[5], m[6],
            m[8], m[9], m[10];
    st.p << m[3], m[7], m[11];
    st.t = static_cast<double>(scan_paths.size());
    scan_paths.push_back(bin_path);
    x_buf.push_back(st);
  }
  return !scan_paths.empty();
}

}  // namespace

int main(int argc, char **argv) {
  std::string manifest_path;
  std::string out_poses_path;
  std::string out_meta_path;
  std::string out_planes_path;
  double vox_size = 2.0;
  int outer_iters = 2;
  float min_range = 0.5f;
  float max_range = 65.0f;
  double downsample_leaf = 0.0;
  double eigen_ratio = 1.0 / 16.0;
  bool final_revoxel = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
    else if (arg == "--out-poses" && i + 1 < argc) out_poses_path = argv[++i];
    else if (arg == "--out-meta" && i + 1 < argc) out_meta_path = argv[++i];
    else if (arg == "--out-planes" && i + 1 < argc) out_planes_path = argv[++i];
    else if (arg == "--voxel-size" && i + 1 < argc) vox_size = std::stod(argv[++i]);
    else if (arg == "--outer-iters" && i + 1 < argc) outer_iters = std::stoi(argv[++i]);
    else if (arg == "--min-range" && i + 1 < argc) min_range = std::stof(argv[++i]);
    else if (arg == "--final-revoxel") final_revoxel = true;
    else if (arg == "--max-range" && i + 1 < argc) max_range = std::stof(argv[++i]);
    else if (arg == "--downsample" && i + 1 < argc) downsample_leaf = std::stod(argv[++i]);
    else if (arg == "--eigen-ratio" && i + 1 < argc) eigen_ratio = std::stod(argv[++i]);
    else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 1;
    }
  }

  if (manifest_path.empty() || out_poses_path.empty()) {
    std::cerr << "Usage: balm2_cli --manifest PATH --out-poses PATH [--out-meta PATH] "
                 "[--voxel-size 2.0] [--outer-iters 2] [--min-range 0.5] [--max-range 65.0] "
                 "[--downsample 0.0] [--eigen-ratio 0.0625]\n";
    return 1;
  }

  auto t_start = std::chrono::steady_clock::now();

  std::vector<std::string> scan_paths;
  std::vector<IMUST> x_buf;
  if (!load_manifest(manifest_path, scan_paths, x_buf)) return 1;

  std::vector<pcl::PointCloud<PointType>::Ptr> pl_fulls;
  pl_fulls.reserve(scan_paths.size());
  size_t total_points = 0;
  for (const auto &p : scan_paths) {
    pcl::PointCloud<PointType>::Ptr cloud(new pcl::PointCloud<PointType>());
    if (!load_kitti_bin(p, cloud, min_range, max_range, downsample_leaf)) return 1;
    total_points += cloud->size();
    pl_fulls.push_back(cloud);
  }

  // Normalize poses relative to frame 0 (same as official benchmark_realworld.cpp)
  const IMUST es0 = x_buf[0];
  for (size_t i = 0; i < x_buf.size(); ++i) {
    x_buf[i].p = es0.R.transpose() * (x_buf[i].p - es0.p);
    x_buf[i].R = es0.R.transpose() * x_buf[i].R;
  }

  win_size = static_cast<int>(x_buf.size());
  voxel_size = vox_size;
  eigen_value_array[0] = static_cast<float>(eigen_ratio);
  eigen_value_array[1] = static_cast<float>(eigen_ratio);
  eigen_value_array[2] = static_cast<float>(std::max(eigen_ratio, 1.0 / 9.0));
  eigen_value_array[3] = static_cast<float>(std::max(eigen_ratio, 1.0 / 9.0));

  auto export_planes = [&](const VOX_HESS &vh) -> bool {
    std::ofstream pfs(out_planes_path);
    if (!pfs.is_open()) {
      std::cerr << "Failed to write planes: " << out_planes_path << "\n";
      return false;
    }
    pfs.precision(10);
    pfs << "voxel_id,cx,cy,cz,nx,ny,nz,d,l0,l1,l2,thickness_m,planarity,n_points,n_scans\n";
    for (size_t a = 0; a < vh.plvec_voxels.size(); ++a) {
      const auto &sig_orig = *vh.plvec_voxels[a];
      PointCluster sig = *vh.sig_vecs[a];
      int n_scans = 0;
      for (int i = 0; i < win_size; ++i) {
        if (sig_orig[i].N != 0) {
          PointCluster tran;
          tran.transform(sig_orig[i], x_buf[i]);
          sig += tran;
          n_scans++;
        }
      }
      if (sig.N < 3) continue;
      const Eigen::Vector3d vbar = sig.v / static_cast<double>(sig.N);
      const Eigen::Matrix3d cov = sig.P / static_cast<double>(sig.N) - vbar * vbar.transpose();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(cov);
      const Eigen::Vector3d lmbd = saes.eigenvalues();
      const Eigen::Vector3d u0 = saes.eigenvectors().col(0);

      // Transform centroid & normal back to original input world frame
      const Eigen::Vector3d c_w = es0.R * vbar + es0.p;
      Eigen::Vector3d n_w = (es0.R * u0).normalized();
      const double d_w = -n_w.dot(c_w);
      const double l0 = std::max(0.0, lmbd(0));
      const double l1 = std::max(1e-12, lmbd(1));
      const double l2 = std::max(1e-12, lmbd(2));
      const double thickness = std::sqrt(l0);
      const double planarity = l0 / l1;
      pfs << a << ","
          << c_w(0) << "," << c_w(1) << "," << c_w(2) << ","
          << n_w(0) << "," << n_w(1) << "," << n_w(2) << ","
          << d_w << ","
          << l0 << "," << l1 << "," << l2 << ","
          << thickness << "," << planarity << ","
          << sig.N << "," << n_scans << "\n";
    }
    return true;
  };

  std::vector<size_t> vox_counts;
  for (int iter = 0; iter < outer_iters; ++iter) {
    std::unordered_map<VOXEL_LOC, OCTO_TREE_ROOT *> surf_map;
    for (int i = 0; i < win_size; ++i) {
      cut_voxel(surf_map, *pl_fulls[i], x_buf[i], i);
    }
    VOX_HESS voxhess;
    for (auto it = surf_map.begin(); it != surf_map.end(); ++it) {
      it->second->recut(win_size);
      it->second->tras_opt(voxhess, win_size);
    }
    vox_counts.push_back(voxhess.plvec_voxels.size());
    std::printf("[BALM2] outer_iter=%d/%d scans=%d plane_voxels=%zu\n",
                iter + 1, outer_iters, win_size, voxhess.plvec_voxels.size());
    std::fflush(stdout);

    if (voxhess.plvec_voxels.size() < static_cast<size_t>(3 * win_size)) {
      std::cerr << "[BALM2] Too few plane voxels (" << voxhess.plvec_voxels.size()
                << " < " << (3 * win_size) << ")\n";
      return 2;
    }

    BALM2 opt_lsv;
    opt_lsv.damping_iter(x_buf, voxhess);

    // Default behavior: export plane surfels using T(final) statistics on T(final-1) octree
    if (!final_revoxel && iter == outer_iters - 1 && !out_planes_path.empty()) {
      if (!export_planes(voxhess)) return 1;
    }

    for (auto it = surf_map.begin(); it != surf_map.end();) {
      delete it->second;
      surf_map.erase(it++);
    }
    surf_map.clear();
    malloc_trim(0);
  }

  // Optional: full re-voxelization + adaptive octree subdivision with final optimized poses T(final)
  if (final_revoxel && !out_planes_path.empty()) {
    std::unordered_map<VOXEL_LOC, OCTO_TREE_ROOT *> surf_map_final;
    for (int i = 0; i < win_size; ++i) {
      cut_voxel(surf_map_final, *pl_fulls[i], x_buf[i], i);
    }
    VOX_HESS voxhess_final;
    for (auto it = surf_map_final.begin(); it != surf_map_final.end(); ++it) {
      it->second->recut(win_size);
      it->second->tras_opt(voxhess_final, win_size);
    }
    vox_counts.push_back(voxhess_final.plvec_voxels.size());
    std::printf("[BALM2] final_revoxel scans=%d plane_voxels=%zu\n",
                win_size, voxhess_final.plvec_voxels.size());
    std::fflush(stdout);
    if (!export_planes(voxhess_final)) return 1;
    for (auto it = surf_map_final.begin(); it != surf_map_final.end();) {
      delete it->second;
      surf_map_final.erase(it++);
    }
    surf_map_final.clear();
    malloc_trim(0);
  }

  // Transform back to original input world frame
  for (size_t i = 0; i < x_buf.size(); ++i) {
    x_buf[i].p = es0.R * x_buf[i].p + es0.p;
    x_buf[i].R = es0.R * x_buf[i].R;
  }

  std::ofstream ofs(out_poses_path);
  if (!ofs.is_open()) {
    std::cerr << "Failed to write poses: " << out_poses_path << "\n";
    return 1;
  }
  ofs.precision(12);
  for (size_t i = 0; i < x_buf.size(); ++i) {
    const auto &R = x_buf[i].R;
    const auto &p = x_buf[i].p;
    ofs << R(0, 0) << " " << R(0, 1) << " " << R(0, 2) << " " << p(0) << " "
        << R(1, 0) << " " << R(1, 1) << " " << R(1, 2) << " " << p(1) << " "
        << R(2, 0) << " " << R(2, 1) << " " << R(2, 2) << " " << p(2) << "\n";
  }

  auto t_end = std::chrono::steady_clock::now();
  const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

  if (!out_meta_path.empty()) {
    std::ofstream mfs(out_meta_path);
    mfs << "{\n"
        << "  \"n_scans\": " << win_size << ",\n"
        << "  \"total_points\": " << total_points << ",\n"
        << "  \"voxel_size\": " << vox_size << ",\n"
        << "  \"outer_iters\": " << outer_iters << ",\n"
        << "  \"downsample_leaf\": " << downsample_leaf << ",\n"
        << "  \"eigen_ratio\": " << eigen_ratio << ",\n"
        << "  \"elapsed_s\": " << elapsed_s << ",\n"
        << "  \"plane_voxels_per_iter\": [";
    for (size_t i = 0; i < vox_counts.size(); ++i) {
      if (i) mfs << ", ";
      mfs << vox_counts[i];
    }
    mfs << "]\n}\n";
  }
  return 0;
}
