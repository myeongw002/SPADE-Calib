// SPADE-EXP-110 finite plane patch hull & raw sensor-side orientation extractor.
// Cloned from exp106_plane_extract_cli.cpp with BIT-IDENTICAL 3-layer adaptive
// octree plane geometry and voxel_id ordering.
//
// Pass 1: exact EXP-106 3-layer octree extraction (producing identical c_w, n_w,
//         d_w, eigenvalues, n_points, n_scans, and voxel_id).
// Pass 2: single scan pass over fit scans restricted to the mutually exclusive
//         lut[0]/lut[1]/lut[2] exported planes. Projects each fitting inlier
//         directly onto (e1_rel, e2_rel) in double precision and accumulates
//         sensor-side ray dot-product orientation stats. Zero 3D point buffers
//         are held in RAM, keeping peak RSS small even on large segments.
//
// Strictly read-only on exp106_plane_extract_cli.cpp and src/.

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
  int32_t first_scan = -1;
  int32_t max_scan = -1;
  Eigen::Vector3d bmin = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d bmax = Eigen::Vector3d::Constant(-std::numeric_limits<double>::infinity());

  inline void push(const Eigen::Vector3d &p, int32_t scan_idx) noexcept {
    P.noalias() += p * p.transpose();
    v += p;
    ++N;
    if (scan_idx != last_scan) {
      last_scan = scan_idx;
      ++n_scans;
    }
    if (first_scan < 0 || scan_idx < first_scan) first_scan = scan_idx;
    if (scan_idx > max_scan) max_scan = scan_idx;
    bmin = bmin.cwiseMin(p);
    bmax = bmax.cwiseMax(p);
  }
};

struct Pose {
  Eigen::Matrix3d R;
  Eigen::Vector3d p;
};

struct Vec2d {
  double u;
  double v;
};

struct PlaneRecord {
  int64_t voxel_id;
  int layer;
  VoxKey key;
  Eigen::Vector3d c_w, n_w;
  Eigen::Vector3d e1_w, e2_w;
  Eigen::Vector3d n_phys_w;
  double d_w, l0, l1, l2, thickness_m, planarity;
  int64_t n_points, n_scans;
  Eigen::Vector3d c_rel, n_rel, e1_rel, e2_rel;
  double sensor_side_frac = 0.5;
  int hull_valid = 0;
  double hull_area = 0.0;
  double extent_u = 0.0;
  double extent_v = 0.0;
  std::vector<Vec2d> hull_uv;
  // Pass 2 accumulators
  int64_t n_collected = 0;
  int64_t n_ray_pos = 0;
  int64_t n_ray_valid = 0;
};

inline int64_t vox_coord(double val, double inv_size) noexcept {
  double q = val * inv_size;
  if (q < 0.0) q -= 1.0;
  return static_cast<int64_t>(q);
}

inline double cross2d(const Vec2d &o, const Vec2d &a, const Vec2d &b) noexcept {
  return (a.u - o.u) * (b.v - o.v) - (a.v - o.v) * (b.u - o.u);
}

void compute_ccw_convex_hull(
    std::vector<Vec2d> &pts,
    std::vector<Vec2d> &hull,
    double &hull_area,
    double &extent_u,
    double &extent_v,
    int &hull_valid) {
  hull.clear();
  hull_area = 0.0;
  extent_u = 0.0;
  extent_v = 0.0;
  hull_valid = 0;
  if (pts.empty()) return;

  double umin = pts[0].u, umax = pts[0].u;
  double vmin = pts[0].v, vmax = pts[0].v;
  for (const auto &p : pts) {
    if (p.u < umin) umin = p.u;
    if (p.u > umax) umax = p.u;
    if (p.v < vmin) vmin = p.v;
    if (p.v > vmax) vmax = p.v;
  }
  extent_u = umax - umin;
  extent_v = vmax - vmin;

  // Sort lexicographically by (u, v) and deduplicate exact points.
  std::sort(pts.begin(), pts.end(), [](const Vec2d &a, const Vec2d &b) {
    if (a.u != b.u) return a.u < b.u;
    return a.v < b.v;
  });
  pts.erase(
      std::unique(pts.begin(), pts.end(), [](const Vec2d &a, const Vec2d &b) {
        return a.u == b.u && a.v == b.v;
      }),
      pts.end());

  const size_t n = pts.size();
  if (n < 3) {
    hull = pts;
    return;
  }

  // Andrew's monotone chain (CCW, strictly drops collinear interior points).
  std::vector<Vec2d> lower;
  std::vector<Vec2d> upper;
  lower.reserve(n);
  upper.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    while (lower.size() >= 2 && cross2d(lower[lower.size() - 2], lower[lower.size() - 1], pts[i]) <= 0.0) {
      lower.pop_back();
    }
    lower.push_back(pts[i]);
  }
  for (size_t i = n; i-- > 0;) {
    while (upper.size() >= 2 && cross2d(upper[upper.size() - 2], upper[upper.size() - 1], pts[i]) <= 0.0) {
      upper.pop_back();
    }
    upper.push_back(pts[i]);
  }
  if (!lower.empty()) lower.pop_back();
  if (!upper.empty()) upper.pop_back();

  hull.reserve(lower.size() + upper.size());
  hull.insert(hull.end(), lower.begin(), lower.end());
  hull.insert(hull.end(), upper.begin(), upper.end());

  const size_t m = hull.size();
  if (m < 3) return;

  // Shoelace area (positive for CCW polygon).
  double area2 = 0.0;
  for (size_t i = 0; i < m; ++i) {
    const size_t j = (i + 1) % m;
    area2 += hull[i].u * hull[j].v - hull[j].u * hull[i].v;
  }
  hull_area = 0.5 * std::fabs(area2);
  if (hull_area > 1e-8) {
    hull_valid = 1;
  }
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
    Eigen::Vector3d &c,
    Eigen::Vector3d &u0,
    Eigen::Vector3d &u1,
    Eigen::Vector3d &u2,
    double &ratio) {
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
  u1 = saes.eigenvectors().col(1);
  u2 = saes.eigenvectors().col(2);
  ratio = l0 / l1;
  return ratio < eigen_thresh;
}

}  // namespace

int main(int argc, char **argv) {
  std::string manifest_path;
  std::string out_planes_hull_path;
  std::string out_hulls_path;
  std::string out_meta_path;
  double vox_size = 2.0;
  float min_range = 0.5f;
  float max_range = 65.0f;
  double eigen_ratio = 1.0 / 16.0;
  int min_ps = 15;
  int heldout_mod = 5;
  int heldout_rem = 2;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
    else if (arg == "--out-planes-hull" && i + 1 < argc) out_planes_hull_path = argv[++i];
    else if (arg == "--out-hulls" && i + 1 < argc) out_hulls_path = argv[++i];
    else if (arg == "--out-meta" && i + 1 < argc) out_meta_path = argv[++i];
    else if (arg == "--voxel-size" && i + 1 < argc) vox_size = std::stod(argv[++i]);
    else if (arg == "--min-range" && i + 1 < argc) min_range = std::stof(argv[++i]);
    else if (arg == "--max-range" && i + 1 < argc) max_range = std::stof(argv[++i]);
    else if (arg == "--eigen-ratio" && i + 1 < argc) eigen_ratio = std::stod(argv[++i]);
    else if (arg == "--min-ps" && i + 1 < argc) min_ps = std::stoi(argv[++i]);
    else if (arg == "--heldout-mod" && i + 1 < argc) heldout_mod = std::stoi(argv[++i]);
    else if (arg == "--heldout-rem" && i + 1 < argc) heldout_rem = std::stoi(argv[++i]);
    else {
      std::cerr << "Unknown arg: " << arg << "\n";
      return 1;
    }
  }

  if (manifest_path.empty() || out_planes_hull_path.empty() || out_hulls_path.empty()) {
    std::cerr << "Usage: exp110_patch_hull_cli --manifest PATH --out-planes-hull PATH --out-hulls PATH [...]\n";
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

  // Pass 1: bit-identical EXP-106 3-layer adaptive octree plane extraction.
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
      Eigen::Vector3d c_rel, u0_rel, u1_rel, u2_rel;
      bool planar = evaluate_cluster(pc, er_arr[layer], l0, l1, l2, c_rel, u0_rel, u1_rel, u2_rel, ratio);
      if (planar) {
        if (pc.n_scans >= 2) {
          const Eigen::Vector3d c_w = es0.R * c_rel + es0.p;
          const Eigen::Vector3d n_w = (es0.R * u0_rel).normalized();
          const double d_w = -n_w.dot(c_w);
          // Deterministic right-handed orthonormal tangent basis U_w = [e1_w, e2_w].
          Eigen::Vector3d e1_w = (es0.R * u1_rel).normalized();
          Eigen::Vector3d e2_w = (es0.R * u2_rel).normalized();
          if (e1_w.cross(e2_w).dot(n_w) < 0.0) {
            e2_w = -e2_w;
          }
          const Eigen::Vector3d n_rel_unit = u0_rel.normalized();
          const Eigen::Vector3d e1_rel = (es0_Rt * e1_w).normalized();
          const Eigen::Vector3d e2_rel = (es0_Rt * e2_w).normalized();

          PlaneRecord rec;
          rec.voxel_id = static_cast<int64_t>(exported.size());
          rec.layer = layer;
          rec.key = kv.first;
          rec.c_w = c_w;
          rec.n_w = n_w;
          rec.e1_w = e1_w;
          rec.e2_w = e2_w;
          rec.n_phys_w = n_w;
          rec.d_w = d_w;
          rec.l0 = l0;
          rec.l1 = l1;
          rec.l2 = l2;
          rec.thickness_m = std::sqrt(l0);
          rec.planarity = ratio;
          rec.n_points = pc.N;
          rec.n_scans = pc.n_scans;
          rec.c_rel = c_rel;
          rec.n_rel = n_rel_unit;
          rec.e1_rel = e1_rel;
          rec.e2_rel = e2_rel;
          exported.push_back(std::move(rec));
        }
      } else if (layer < 2) {
        split_parents[layer].insert(kv.first);
      }
    }
  }

  // Pass 2: collect exact 2D projected inliers & raw LiDAR sensor-side orientation
  // stats for all passing planes (n_scans >= 4 && n_points >= 60 && th <= 0.08 && l1 >= 0.04).
  // Because layer-0/1/2 exported voxels form a strictly disjoint partition, a single
  // scan pass assigns every fitting inlier to its exact owning cluster.
  std::unordered_map<VoxKey, size_t, VoxKeyHash> lut[3];
  std::vector<size_t> passing_indices;
  passing_indices.reserve(exported.size());
  for (size_t i = 0; i < exported.size(); ++i) {
    const auto &r = exported[i];
    if (r.n_scans >= 4 && r.n_points >= 60 && r.thickness_m <= 0.08 && r.l1 >= 0.04) {
      lut[r.layer][r.key] = i;
      passing_indices.push_back(i);
    }
  }

  std::vector<std::vector<Vec2d>> uv_pts(exported.size());
  for (size_t idx : passing_indices) {
    uv_pts[idx].reserve(static_cast<size_t>(exported[idx].n_points));
  }

  if (!passing_indices.empty()) {
    for (size_t si = 0; si < bins.size(); ++si) {
      if (is_heldout(si)) continue;
      if (!load_kitti_bin_filtered(bins[si], pts, min_range, max_range)) return 1;
      const auto &R = rel[si].R;
      const auto &t = rel[si].p;
      for (const auto &pl : pts) {
        const Eigen::Vector3d pw = R * pl + t;
        for (int layer = 0; layer < 3; ++layer) {
          if (lut[layer].empty()) continue;
          VoxKey k{vox_coord(pw.x(), inv_sizes[layer]),
                   vox_coord(pw.y(), inv_sizes[layer]),
                   vox_coord(pw.z(), inv_sizes[layer])};
          auto it = lut[layer].find(k);
          if (it != lut[layer].end()) {
            PlaneRecord &rec = exported[it->second];
            const Eigen::Vector3d d = pw - rec.c_rel;
            uv_pts[it->second].push_back(Vec2d{rec.e1_rel.dot(d), rec.e2_rel.dot(d)});
            ++rec.n_collected;
            const Eigen::Vector3d dir = t - pw;
            const double dnorm = dir.norm();
            if (dnorm >= 1e-9) {
              const double dot_m = rec.n_rel.dot(dir / dnorm);
              if (dot_m > 0.0) ++rec.n_ray_pos;
              ++rec.n_ray_valid;
            }
            break;
          }
        }
      }
    }
  }

  // Finalize exact CCW 2D convex hull & sensor-side orientation per passing plane.
  size_t n_hull_valid = 0;
  size_t n_mismatch_count = 0;
  for (size_t idx : passing_indices) {
    PlaneRecord &rec = exported[idx];
    if (rec.n_collected != rec.n_points) {
      ++n_mismatch_count;
    }
    compute_ccw_convex_hull(
        uv_pts[idx], rec.hull_uv, rec.hull_area, rec.extent_u, rec.extent_v, rec.hull_valid);
    // Free raw 2D point buffer immediately.
    std::vector<Vec2d>().swap(uv_pts[idx]);
    if (rec.hull_valid) ++n_hull_valid;
    if (rec.n_ray_valid > 0) {
      const double frac_pos = static_cast<double>(rec.n_ray_pos) / static_cast<double>(rec.n_ray_valid);
      rec.n_phys_w = (frac_pos >= 0.5) ? rec.n_w : -rec.n_w;
      rec.sensor_side_frac = std::max(frac_pos, 1.0 - frac_pos);
    } else {
      rec.n_phys_w = rec.n_w;
      rec.sensor_side_frac = 0.5;
    }
  }

  if (n_mismatch_count > 0) {
    std::cerr << "ERROR: Pass 2 inlier count mismatch on " << n_mismatch_count << " planes!\n";
    return 3;
  }

  // Write planes_hull.csv
  {
    std::ofstream pfs(out_planes_hull_path);
    if (!pfs.is_open()) {
      std::cerr << "Failed to write planes hull csv: " << out_planes_hull_path << "\n";
      return 1;
    }
    pfs << std::setprecision(15);
    pfs << "voxel_id,cx,cy,cz,nx,ny,nz,e1x,e1y,e1z,e2x,e2y,e2z,"
           "n_phys_x,n_phys_y,n_phys_z,sensor_side_frac,hull_valid,"
           "hull_area,extent_u,extent_v,n_verts\n";
    for (const auto &r : exported) {
      pfs << r.voxel_id << ","
          << r.c_w.x() << "," << r.c_w.y() << "," << r.c_w.z() << ","
          << r.n_w.x() << "," << r.n_w.y() << "," << r.n_w.z() << ","
          << r.e1_w.x() << "," << r.e1_w.y() << "," << r.e1_w.z() << ","
          << r.e2_w.x() << "," << r.e2_w.y() << "," << r.e2_w.z() << ","
          << r.n_phys_w.x() << "," << r.n_phys_w.y() << "," << r.n_phys_w.z() << ","
          << r.sensor_side_frac << "," << r.hull_valid << ","
          << r.hull_area << "," << r.extent_u << "," << r.extent_v << ","
          << r.hull_uv.size() << "\n";
    }
  }

  // Write hulls.txt: one line per exported plane: voxel_id n_verts u0 v0 u1 v1 ...
  {
    std::ofstream hfs(out_hulls_path);
    if (!hfs.is_open()) {
      std::cerr << "Failed to write hulls file: " << out_hulls_path << "\n";
      return 1;
    }
    hfs << std::setprecision(15);
    for (const auto &r : exported) {
      hfs << r.voxel_id << " " << r.hull_uv.size();
      for (const auto &v : r.hull_uv) {
        hfs << " " << v.u << " " << v.v;
      }
      hfs << "\n";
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
        << "  \"n_passing_planes\": " << passing_indices.size() << ",\n"
        << "  \"n_hull_valid\": " << n_hull_valid << ",\n"
        << "  \"voxel_size\": " << vox_size << ",\n"
        << "  \"elapsed_s\": " << elapsed_s << "\n"
        << "}\n";
  }
  return 0;
}
