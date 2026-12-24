// Streaming 3-layer adaptive octree fixed-pose plane extractor matching
// hku-mars/BALM2 (bavoxel.hpp) in O(N_voxels) memory (< 300 MB even on 500 scans).
//
// Input manifest format (same as balm2_cli):
//   <abs_bin_path> r00 r01 r02 tx r10 r11 r12 ty r20 r21 r22 tz
// Strictly deduplicates by canonical bin path/order check (caller passes unique frame IDs).
//
// Supports optional held-out scan residual evaluation:
//   --heldout-mod 5 --heldout-rem 2 --out-heldout-stats stats.json
// Fits planes on scans with (idx % mod != rem) and measures unsigned point-to-plane
// residuals on held-out scans (idx % mod == rem) inside fitted planar voxels
// satisfying the downstream filter (n_scans>=4, n_points>=60, thickness<=0.08, l1>=0.04).
// Also writes optional per-plane heldout CSV (--out-heldout-per-plane) if needed.

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct VoxKey {
  int64_t x, y, z;
  bool operator==(const VoxKey &o) const noexcept {
    return x == o.x && y == o.y && z == o.z;
  }
};

struct VoxKeyHash {
  size_t operator()(const VoxKey &k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL;
    h ^= static_cast<uint64_t>(k.y) * 19349663ULL;
    h ^= static_cast<uint64_t>(k.z) * 83492791ULL;
    return static_cast<size_t>(h);
  }
};

struct PointCluster {
  Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
  Eigen::Vector3d v = Eigen::Vector3d::Zero();
  int64_t N = 0;
  int32_t last_scan = -1;
  int32_t n_scans = 0;

  inline void push(const Eigen::Vector3d &p, int32_t scan_idx) noexcept {
    P.noalias() += p * p.transpose();
    v += p;
    ++N;
    if (scan_idx != last_scan) {
      last_scan = scan_idx;
      ++n_scans;
    }
  }
};

struct Pose {
  Eigen::Matrix3d R;
  Eigen::Vector3d p;
};

struct PlaneRecord {
  int64_t voxel_id;
  int layer;
  VoxKey key;
  Eigen::Vector3d c_w, n_w;
  double d_w, l0, l1, l2, thickness_m, planarity;
  int64_t n_points, n_scans;
  // Relative-frame params for held-out lookup
  Eigen::Vector3d c_rel, n_rel;
};

inline int64_t vox_coord(double val, double inv_size) noexcept {
  double q = val * inv_size;
  if (q < 0.0) q -= 1.0;
  return static_cast<int64_t>(q);
}

bool load_manifest(const std::string &path, std::vector<std::string> &bins, std::vector<Pose> &poses) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    std::cerr << "Failed to open manifest: " << path << "\n";
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string bp;
    double m[12];
    if (!(iss >> bp)) continue;
    for (int i = 0; i < 12; ++i) {
      if (!(iss >> m[i])) {
        std::cerr << "Malformed manifest line: " << line << "\n";
        return false;
      }
    }
    Pose P;
    P.R << m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10];
    P.p << m[3], m[7], m[11];
    bins.push_back(bp);
    poses.push_back(P);
  }
  return !bins.empty();
}

bool load_kitti_bin_filtered(
    const std::string &path,
    std::vector<Eigen::Vector3d> &pts,
    float min_range,
    float max_range) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    std::cerr << "Failed to open bin: " << path << "\n";
    return false;
  }
  ifs.seekg(0, std::ios::end);
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  if (bytes <= 0 || bytes % 16 != 0) {
    std::cerr << "Invalid bin size: " << path << "\n";
    return false;
  }
  const size_t n = static_cast<size_t>(bytes) / 16;
  std::vector<float> buf(n * 4);
  ifs.read(reinterpret_cast<char *>(buf.data()), bytes);
  pts.clear();
  pts.reserve(n);
  const float min_sq = min_range * min_range;
  const float max_sq = max_range * max_range;
  for (size_t i = 0; i < n; ++i) {
    const float x = buf[4 * i + 0];
    const float y = buf[4 * i + 1];
    const float z = buf[4 * i + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    const float r2 = x * x + y * y + z * z;
    if (r2 < min_sq || r2 > max_sq) continue;
    pts.emplace_back(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z));
  }
  return true;
}

bool evaluate_cluster(
    const PointCluster &pc,
    double eigen_thresh,
    double &l0, double &l1, double &l2,
    Eigen::Vector3d &c, Eigen::Vector3d &u0, double &ratio) {
  if (pc.N < 3) return false;
  const double invN = 1.0 / static_cast<double>(pc.N);
  c = pc.v * invN;
  const Eigen::Matrix3d cov = pc.P * invN - c * c.transpose();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(cov);
  const Eigen::Vector3d ev = saes.eigenvalues();
  l0 = std::max(0.0, ev(0));
  l1 = std::max(1e-12, ev(1));
  l2 = std::max(1e-12, ev(2));
  u0 = saes.eigenvectors().col(0);
  ratio = l0 / l1;
  return ratio < eigen_thresh;
}

}  // namespace

int main(int argc, char **argv) {
  std::string manifest_path;
  std::string out_planes_path;
  std::string out_meta_path;
  std::string out_heldout_stats;
  std::string out_heldout_planes;
  double vox_size = 2.0;
  float min_range = 0.5f;
  float max_range = 65.0f;
  double eigen_ratio = 1.0 / 16.0;
  int min_ps = 15;
  int heldout_mod = 0;
  int heldout_rem = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
    else if (arg == "--out-planes" && i + 1 < argc) out_planes_path = argv[++i];
    else if (arg == "--out-meta" && i + 1 < argc) out_meta_path = argv[++i];
    else if (arg == "--voxel-size" && i + 1 < argc) vox_size = std::stod(argv[++i]);
    else if (arg == "--min-range" && i + 1 < argc) min_range = std::stof(argv[++i]);
    else if (arg == "--max-range" && i + 1 < argc) max_range = std::stof(argv[++i]);
    else if (arg == "--eigen-ratio" && i + 1 < argc) eigen_ratio = std::stod(argv[++i]);
    else if (arg == "--min-ps" && i + 1 < argc) min_ps = std::stoi(argv[++i]);
    else if (arg == "--heldout-mod" && i + 1 < argc) heldout_mod = std::stoi(argv[++i]);
    else if (arg == "--heldout-rem" && i + 1 < argc) heldout_rem = std::stoi(argv[++i]);
    else if (arg == "--out-heldout-stats" && i + 1 < argc) out_heldout_stats = argv[++i];
    else if (arg == "--out-heldout-planes" && i + 1 < argc) out_heldout_planes = argv[++i];
    else {
      std::cerr << "Unknown arg: " << arg << "\n";
      return 1;
    }
  }

  if (manifest_path.empty() || out_planes_path.empty()) {
    std::cerr << "Usage: exp104_plane_extract_cli --manifest PATH --out-planes PATH [...]\n";
    return 1;
  }

  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::string> bins;
  std::vector<Pose> poses;
  if (!load_manifest(manifest_path, bins, poses)) return 1;

  // Strict scan deduplication check by bin path
  {
    std::unordered_set<std::string> seen;
    for (const auto &b : bins) {
      if (!seen.insert(b).second) {
        std::cerr << "ERROR: Duplicate scan in manifest: " << b << "\n";
        return 2;
      }
    }
  }

  const Pose es0 = poses[0];
  const Eigen::Matrix3d es0_Rt = es0.R.transpose();
  std::vector<Pose> rel(poses.size());
  for (size_t i = 0; i < poses.size(); ++i) {
    rel[i].p = es0_Rt * (poses[i].p - es0.p);
    rel[i].R = es0_Rt * poses[i].R;
  }

  const double er_arr[3] = {
      eigen_ratio,
      eigen_ratio,
      std::max(eigen_ratio, 1.0 / 9.0),
  };
  const double sizes[3] = {vox_size, vox_size * 0.5, vox_size * 0.25};
  const double inv_sizes[3] = {1.0 / sizes[0], 1.0 / sizes[1], 1.0 / sizes[2]};

  auto is_heldout = [&](size_t idx) -> bool {
    return heldout_mod > 0 && (static_cast<int>(idx) % heldout_mod == heldout_rem);
  };

  std::vector<PlaneRecord> exported;
  std::unordered_set<VoxKey, VoxKeyHash> split_parents[2];
  std::vector<Eigen::Vector3d> pts;
  size_t total_fit_pts = 0;
  size_t n_fit_scans = 0;
  size_t n_ho_scans = 0;

  for (int layer = 0; layer < 3; ++layer) {
    if (layer > 0 && split_parents[layer - 1].empty()) break;
    std::unordered_map<VoxKey, PointCluster, VoxKeyHash> vmap;
    const double inv_s = inv_sizes[layer];

    for (size_t si = 0; si < bins.size(); ++si) {
      if (is_heldout(si)) {
        if (layer == 0) ++n_ho_scans;
        continue;
      }
      if (layer == 0) ++n_fit_scans;
      if (!load_kitti_bin_filtered(bins[si], pts, min_range, max_range)) return 1;
      if (layer == 0) total_fit_pts += pts.size();
      const auto &R = rel[si].R;
      const auto &t = rel[si].p;
      for (const auto &pl : pts) {
        const Eigen::Vector3d pw = R * pl + t;
        if (layer > 0) {
          VoxKey pk{vox_coord(pw.x(), inv_sizes[layer - 1]),
                    vox_coord(pw.y(), inv_sizes[layer - 1]),
                    vox_coord(pw.z(), inv_sizes[layer - 1])};
          if (split_parents[layer - 1].find(pk) == split_parents[layer - 1].end()) continue;
        }
        VoxKey k{vox_coord(pw.x(), inv_s),
                 vox_coord(pw.y(), inv_s),
                 vox_coord(pw.z(), inv_s)};
        vmap[k].push(pw, static_cast<int32_t>(si));
      }
    }

    for (const auto &kv : vmap) {
      const PointCluster &pc = kv.second;
      if (pc.N <= min_ps) continue;
      double l0, l1, l2, ratio;
      Eigen::Vector3d c_rel, u0_rel;
      bool planar = evaluate_cluster(pc, er_arr[layer], l0, l1, l2, c_rel, u0_rel, ratio);
      if (planar) {
        if (pc.n_scans >= 2) {
          const Eigen::Vector3d c_w = es0.R * c_rel + es0.p;
          const Eigen::Vector3d n_w = (es0.R * u0_rel).normalized();
          const double d_w = -n_w.dot(c_w);
          PlaneRecord rec;
          rec.voxel_id = static_cast<int64_t>(exported.size());
          rec.layer = layer;
          rec.key = kv.first;
          rec.c_w = c_w;
          rec.n_w = n_w;
          rec.d_w = d_w;
          rec.l0 = l0;
          rec.l1 = l1;
          rec.l2 = l2;
          rec.thickness_m = std::sqrt(l0);
          rec.planarity = ratio;
          rec.n_points = pc.N;
          rec.n_scans = pc.n_scans;
          rec.c_rel = c_rel;
          rec.n_rel = u0_rel.normalized();
          exported.push_back(rec);
        }
      } else if (layer < 2) {
        split_parents[layer].insert(kv.first);
      }
    }
  }

  // Write planes CSV matching balm2_cli format
  {
    std::ofstream pfs(out_planes_path);
    if (!pfs.is_open()) {
      std::cerr << "Failed to write planes: " << out_planes_path << "\n";
      return 1;
    }
    pfs << std::setprecision(10);
    pfs << "voxel_id,cx,cy,cz,nx,ny,nz,d,l0,l1,l2,thickness_m,planarity,n_points,n_scans\n";
    for (const auto &r : exported) {
      pfs << r.voxel_id << ","
          << r.c_w.x() << "," << r.c_w.y() << "," << r.c_w.z() << ","
          << r.n_w.x() << "," << r.n_w.y() << "," << r.n_w.z() << ","
          << r.d_w << ","
          << r.l0 << "," << r.l1 << "," << r.l2 << ","
          << r.thickness_m << "," << r.planarity << ","
          << r.n_points << "," << r.n_scans << "\n";
    }
  }

  // Optional held-out residual evaluation on skipped scans
  if (heldout_mod > 0 && (!out_heldout_stats.empty() || !out_heldout_planes.empty())) {
    std::unordered_map<VoxKey, size_t, VoxKeyHash> lut[3];
    for (size_t i = 0; i < exported.size(); ++i) {
      const auto &r = exported[i];
      if (r.n_scans >= 4 && r.n_points >= 60 && r.thickness_m <= 0.08 && r.l1 >= 0.04) {
        lut[r.layer][r.key] = i;
      }
    }
    std::vector<float> ho_res;
    std::vector<std::vector<float>> per_plane_res(exported.size());
    ho_res.reserve(200000);
    for (size_t si = 0; si < bins.size(); ++si) {
      if (!is_heldout(si)) continue;
      if (!load_kitti_bin_filtered(bins[si], pts, min_range, max_range)) return 1;
      const auto &R = rel[si].R;
      const auto &t = rel[si].p;
      for (const auto &pl : pts) {
        const Eigen::Vector3d pw = R * pl + t;
        for (int layer = 0; layer < 3; ++layer) {
          VoxKey k{vox_coord(pw.x(), inv_sizes[layer]),
                   vox_coord(pw.y(), inv_sizes[layer]),
                   vox_coord(pw.z(), inv_sizes[layer])};
          auto it = lut[layer].find(k);
          if (it != lut[layer].end()) {
            const auto &rec = exported[it->second];
            double dist = std::fabs(rec.n_rel.dot(pw - rec.c_rel));
            if (dist <= 0.50) {  // clip dynamic-object outliers (>50cm)
              ho_res.push_back(static_cast<float>(dist));
              if (!out_heldout_planes.empty()) {
                per_plane_res[it->second].push_back(static_cast<float>(dist));
              }
            }
            break;
          }
        }
      }
    }
    double med = NAN, p90 = NAN, mean = NAN;
    if (!ho_res.empty()) {
      std::sort(ho_res.begin(), ho_res.end());
      med = ho_res[ho_res.size() / 2];
      p90 = ho_res[static_cast<size_t>(0.90 * (ho_res.size() - 1))];
      double s = 0.0;
      for (float v : ho_res) s += v;
      mean = s / static_cast<double>(ho_res.size());
    }
    if (!out_heldout_stats.empty()) {
      std::ofstream jfs(out_heldout_stats);
      jfs << "{\n"
          << "  \"n_fit_scans\": " << n_fit_scans << ",\n"
          << "  \"n_heldout_scans\": " << n_ho_scans << ",\n"
          << "  \"n_heldout_pts\": " << ho_res.size() << ",\n"
          << "  \"heldout_med_m\": " << (std::isfinite(med) ? std::to_string(med) : "null") << ",\n"
          << "  \"heldout_p90_m\": " << (std::isfinite(p90) ? std::to_string(p90) : "null") << ",\n"
          << "  \"heldout_mean_m\": " << (std::isfinite(mean) ? std::to_string(mean) : "null") << "\n"
          << "}\n";
    }
    if (!out_heldout_planes.empty()) {
      std::ofstream pfs(out_heldout_planes);
      pfs << "voxel_id,n_ho,ho_med_m\n";
      for (size_t i = 0; i < exported.size(); ++i) {
        auto &v = per_plane_res[i];
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        pfs << exported[i].voxel_id << "," << v.size() << "," << v[v.size() / 2] << "\n";
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
  if (!out_meta_path.empty()) {
    std::ofstream mfs(out_meta_path);
    mfs << "{\n"
        << "  \"n_scans\": " << bins.size() << ",\n"
        << "  \"n_fit_scans\": " << n_fit_scans << ",\n"
        << "  \"n_heldout_scans\": " << n_ho_scans << ",\n"
        << "  \"total_fit_points\": " << total_fit_pts << ",\n"
        << "  \"n_planes\": " << exported.size() << ",\n"
        << "  \"voxel_size\": " << vox_size << ",\n"
        << "  \"elapsed_s\": " << elapsed_s << "\n"
        << "}\n";
  }
  return 0;
}
