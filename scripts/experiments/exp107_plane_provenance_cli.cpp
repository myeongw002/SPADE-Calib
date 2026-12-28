// SPADE-EXP-107 Exact Raw-LiDAR-Point Provenance & Cross-Window Overlap CLI.
// Clones exp106_plane_extract_cli.cpp's BIT-IDENTICAL 3-layer adaptive octree
// (voxel_size=2.0, layer_limit=2, min_ps=15, eigen_ratio=1/16, min_range=0.5,
//  max_range=65.0, heldout_mod=5, heldout_rem=2, filter: n_scans>=4, n_points>=60,
//  thickness_m<=0.08, l1>=0.04).
//
// Modes:
//   --mode segment-overlap --seg-manifest PATH --out-summary JSON --out-pairs CSV --out-planes CSV
//   --mode dump-pair       --seg-manifest PATH --win-a A --vid-a VA --win-b B --vid-b VB --out-pts CSV
//
// Raw point ID is (frame_id << 32) | raw_bin_index_before_range_filter.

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
  std::vector<uint64_t> raw_ids;

  inline void push(const Eigen::Vector3d &p, int32_t scan_idx, uint64_t rid) noexcept {
    P.noalias() += p * p.transpose();
    v += p;
    ++N;
    if (scan_idx != last_scan) {
      last_scan = scan_idx;
      ++n_scans;
    }
    raw_ids.push_back(rid);
  }
};

struct Pose {
  Eigen::Matrix3d R;
  Eigen::Vector3d p;
};

struct WinEntry {
  int win_id;
  int frame_id;
  std::string bin_path;
  Pose pose;
};

struct PlaneOut {
  int win_id;
  int64_t voxel_id;
  int layer;
  Eigen::Vector3d c_w, n_w;
  double d_w, l0, l1, l2, thickness_m, planarity;
  int64_t n_points, n_scans;
  std::vector<int> fit_frame_ids;
  std::vector<uint64_t> raw_ids;
};

inline int64_t vox_coord(double val, double inv_size) noexcept {
  double q = val * inv_size;
  if (q < 0.0) q -= 1.0;
  return static_cast<int64_t>(q);
}

inline uint64_t pack_raw_id(int frame_id, uint32_t raw_idx) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(frame_id)) << 32) | static_cast<uint64_t>(raw_idx);
}

bool load_seg_manifest(const std::string &path, std::vector<WinEntry> &entries) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    std::cerr << "Failed to open seg manifest: " << path << "\n";
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    WinEntry e;
    double m[12];
    if (!(iss >> e.win_id >> e.frame_id >> e.bin_path)) continue;
    for (int i = 0; i < 12; ++i) {
      if (!(iss >> m[i])) {
        std::cerr << "Malformed manifest line: " << line << "\n";
        return false;
      }
    }
    e.pose.R << m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10];
    e.pose.p << m[3], m[7], m[11];
    entries.push_back(e);
  }
  return !entries.empty();
}

struct RawPt {
  Eigen::Vector3d p;
  uint32_t raw_idx;
};

bool load_kitti_bin_with_idx(
    const std::string &path,
    std::vector<RawPt> &pts,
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
    pts.push_back({Eigen::Vector3d(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)), static_cast<uint32_t>(i)});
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

void fit_window_planes_with_provenance(
    const std::vector<WinEntry> &win_entries,
    double vox_size,
    float min_range,
    float max_range,
    double eigen_ratio,
    int min_ps,
    int heldout_mod,
    int heldout_rem,
    bool keep_only_filtered,
    std::vector<PlaneOut> &out_planes,
    size_t &n_fit_scans_out,
    size_t &n_total_fit_pts_out,
    std::unordered_map<uint64_t, Eigen::Vector3d> *world_pt_cache = nullptr) {
  if (win_entries.empty()) return;
  const int win_id = win_entries[0].win_id;
  const Pose es0 = win_entries[0].pose;
  const Eigen::Matrix3d es0_Rt = es0.R.transpose();
  std::vector<Pose> rel(win_entries.size());
  for (size_t i = 0; i < win_entries.size(); ++i) {
    rel[i].p = es0_Rt * (win_entries[i].pose.p - es0.p);
    rel[i].R = es0_Rt * win_entries[i].pose.R;
  }

  const double er_arr[3] = {eigen_ratio, eigen_ratio, std::max(eigen_ratio, 1.0 / 9.0)};
  const double sizes[3] = {vox_size, vox_size * 0.5, vox_size * 0.25};
  const double inv_sizes[3] = {1.0 / sizes[0], 1.0 / sizes[1], 1.0 / sizes[2]};

  auto is_heldout = [&](size_t idx) -> bool {
    return heldout_mod > 0 && (static_cast<int>(idx) % heldout_mod == heldout_rem);
  };

  std::unordered_set<VoxKey, VoxKeyHash> split_parents[2];
  std::vector<RawPt> pts;
  int64_t exported_vid = 0;
  n_fit_scans_out = 0;
  n_total_fit_pts_out = 0;

  for (int layer = 0; layer < 3; ++layer) {
    if (layer > 0 && split_parents[layer - 1].empty()) break;
    std::unordered_map<VoxKey, PointCluster, VoxKeyHash> vmap;
    const double inv_s = inv_sizes[layer];

    for (size_t si = 0; si < win_entries.size(); ++si) {
      if (is_heldout(si)) continue;
      if (layer == 0) ++n_fit_scans_out;
      if (!load_kitti_bin_with_idx(win_entries[si].bin_path, pts, min_range, max_range)) {
        std::exit(1);
      }
      if (layer == 0) n_total_fit_pts_out += pts.size();
      const auto &R = rel[si].R;
      const auto &t = rel[si].p;
      const int fid = win_entries[si].frame_id;
      for (const auto &rp : pts) {
        const Eigen::Vector3d pw = R * rp.p + t;
        if (layer > 0) {
          VoxKey pk{vox_coord(pw.x(), inv_sizes[layer - 1]),
                    vox_coord(pw.y(), inv_sizes[layer - 1]),
                    vox_coord(pw.z(), inv_sizes[layer - 1])};
          if (split_parents[layer - 1].find(pk) == split_parents[layer - 1].end()) continue;
        }
        VoxKey k{vox_coord(pw.x(), inv_s),
                 vox_coord(pw.y(), inv_s),
                 vox_coord(pw.z(), inv_s)};
        uint64_t rid = pack_raw_id(fid, rp.raw_idx);
        vmap[k].push(pw, static_cast<int32_t>(si), rid);
        if (world_pt_cache && layer == 0) {
          (*world_pt_cache)[rid] = es0.R * pw + es0.p;
        }
      }
    }

    for (auto &kv : vmap) {
      PointCluster &pc = kv.second;
      if (pc.N <= min_ps) continue;
      double l0, l1, l2, ratio;
      Eigen::Vector3d c_rel, u0_rel;
      bool planar = evaluate_cluster(pc, er_arr[layer], l0, l1, l2, c_rel, u0_rel, ratio);
      if (planar) {
        if (pc.n_scans >= 2) {
          const int64_t cur_vid = exported_vid++;
          const double th = std::sqrt(l0);
          bool pass_filter = (pc.n_scans >= 4 && pc.N >= 60 && th <= 0.08 && l1 >= 0.04);
          if (!keep_only_filtered || pass_filter) {
            const Eigen::Vector3d c_w = es0.R * c_rel + es0.p;
            const Eigen::Vector3d n_w = (es0.R * u0_rel).normalized();
            PlaneOut rec;
            rec.win_id = win_id;
            rec.voxel_id = cur_vid;
            rec.layer = layer;
            rec.c_w = c_w;
            rec.n_w = n_w;
            rec.d_w = -n_w.dot(c_w);
            rec.l0 = l0; rec.l1 = l1; rec.l2 = l2;
            rec.thickness_m = th;
            rec.planarity = ratio;
            rec.n_points = pc.N;
            rec.n_scans = pc.n_scans;
            // Extract sorted unique fit frame IDs from raw_ids
            std::vector<int> fids;
            fids.reserve(pc.raw_ids.size());
            int prev_f = -1;
            for (uint64_t rid : pc.raw_ids) {
              int f = static_cast<int>(rid >> 32);
              if (f != prev_f) { fids.push_back(f); prev_f = f; }
            }
            std::sort(fids.begin(), fids.end());
            fids.erase(std::unique(fids.begin(), fids.end()), fids.end());
            rec.fit_frame_ids = std::move(fids);
            rec.raw_ids = std::move(pc.raw_ids);
            out_planes.push_back(std::move(rec));
          }
        }
      } else if (layer < 2) {
        split_parents[layer].insert(kv.first);
      }
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::string mode = "segment-overlap";
  std::string seg_manifest;
  std::string out_summary, out_pairs, out_planes, out_pts;
  int win_a = -1, win_b = -1;
  int64_t vid_a = -1, vid_b = -1;
  double vox_size = 2.0;
  float min_range = 0.5f, max_range = 65.0f;
  double eigen_ratio = 1.0 / 16.0;
  int min_ps = 15, heldout_mod = 5, heldout_rem = 2;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--seg-manifest" && i + 1 < argc) seg_manifest = argv[++i];
    else if (a == "--out-summary" && i + 1 < argc) out_summary = argv[++i];
    else if (a == "--out-pairs" && i + 1 < argc) out_pairs = argv[++i];
    else if (a == "--out-planes" && i + 1 < argc) out_planes = argv[++i];
    else if (a == "--out-pts" && i + 1 < argc) out_pts = argv[++i];
    else if (a == "--win-a" && i + 1 < argc) win_a = std::stoi(argv[++i]);
    else if (a == "--win-b" && i + 1 < argc) win_b = std::stoi(argv[++i]);
    else if (a == "--vid-a" && i + 1 < argc) vid_a = std::stoll(argv[++i]);
    else if (a == "--vid-b" && i + 1 < argc) vid_b = std::stoll(argv[++i]);
    else if (a == "--voxel-size" && i + 1 < argc) vox_size = std::stod(argv[++i]);
    else if (a == "--heldout-mod" && i + 1 < argc) heldout_mod = std::stoi(argv[++i]);
    else if (a == "--heldout-rem" && i + 1 < argc) heldout_rem = std::stoi(argv[++i]);
    else {
      std::cerr << "Unknown arg: " << a << "\n";
      return 1;
    }
  }

  auto t0 = std::chrono::steady_clock::now();
  std::vector<WinEntry> all_entries;
  if (!load_seg_manifest(seg_manifest, all_entries)) return 1;

  // Group by win_id preserving order
  std::vector<int> win_order;
  std::unordered_map<int, std::vector<WinEntry>> by_win;
  for (const auto &e : all_entries) {
    if (by_win.find(e.win_id) == by_win.end()) win_order.push_back(e.win_id);
    by_win[e.win_id].push_back(e);
  }

  if (mode == "dump-pair") {
    std::vector<PlaneOut> pa, pb;
    size_t nf = 0, np = 0;
    std::unordered_map<uint64_t, Eigen::Vector3d> wpts;
    fit_window_planes_with_provenance(by_win[win_a], vox_size, min_range, max_range, eigen_ratio, min_ps, heldout_mod, heldout_rem, true, pa, nf, np, &wpts);
    fit_window_planes_with_provenance(by_win[win_b], vox_size, min_range, max_range, eigen_ratio, min_ps, heldout_mod, heldout_rem, true, pb, nf, np, &wpts);

    const PlaneOut *recA = nullptr, *recB = nullptr;
    for (const auto &r : pa) if (r.voxel_id == vid_a) recA = &r;
    for (const auto &r : pb) if (r.voxel_id == vid_b) recB = &r;
    if (!recA || !recB) {
      std::cerr << "Requested plane not found in filtered outputs!\n";
      return 2;
    }
    std::unordered_set<uint64_t> setA(recA->raw_ids.begin(), recA->raw_ids.end());
    std::unordered_set<uint64_t> setB(recB->raw_ids.begin(), recB->raw_ids.end());
    std::ofstream ofs(out_pts);
    ofs << std::setprecision(8) << "x_w,y_w,z_w,frame_id,raw_idx,owner\n";
    for (uint64_t rid : setA) {
      int ow = setB.count(rid) ? 3 : 1;
      const auto &p = wpts[rid];
      ofs << p.x() << "," << p.y() << "," << p.z() << "," << (rid >> 32) << "," << (rid & 0xFFFFFFFFULL) << "," << ow << "\n";
    }
    for (uint64_t rid : setB) {
      if (setA.count(rid)) continue;
      const auto &p = wpts[rid];
      ofs << p.x() << "," << p.y() << "," << p.z() << "," << (rid >> 32) << "," << (rid & 0xFFFFFFFFULL) << ",2\n";
    }
    return 0;
  }

  // mode == segment-overlap
  std::vector<PlaneOut> planes;
  size_t tot_fit_slots = 0, tot_fit_pts = 0;
  for (int wid : win_order) {
    size_t nf = 0, np = 0;
    fit_window_planes_with_provenance(
        by_win[wid], vox_size, min_range, max_range, eigen_ratio, min_ps,
        heldout_mod, heldout_rem, true, planes, nf, np, nullptr);
    tot_fit_slots += nf;
    tot_fit_pts += np;
  }

  // Inverted index: raw_point_id -> list of global plane indices
  std::unordered_map<uint64_t, std::vector<int32_t>> inv_idx;
  inv_idx.reserve(tot_fit_pts / 2 + 1024);
  int64_t tot_plane_inlier_pts = 0;
  for (size_t gi = 0; gi < planes.size(); ++gi) {
    tot_plane_inlier_pts += static_cast<int64_t>(planes[gi].raw_ids.size());
    for (uint64_t rid : planes[gi].raw_ids) {
      inv_idx[rid].push_back(static_cast<int32_t>(gi));
    }
  }

  int64_t reuse_1 = 0, reuse_2 = 0, reuse_3p = 0;
  int64_t unique_inlier_raw_pts = static_cast<int64_t>(inv_idx.size());
  // Pairwise shared raw point counts (packed key: (min_gi << 32) | max_gi)
  std::unordered_map<uint64_t, int32_t> pair_shared;
  for (const auto &kv : inv_idx) {
    const auto &v = kv.second;
    if (v.size() == 1) ++reuse_1;
    else if (v.size() == 2) ++reuse_2;
    else ++reuse_3p;
    for (size_t i = 0; i < v.size(); ++i) {
      for (size_t j = i + 1; j < v.size(); ++j) {
        int32_t a = v[i], b = v[j];
        if (planes[a].win_id == planes[b].win_id) continue;
        if (a > b) std::swap(a, b);
        uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
        pair_shared[pkey] += 1;
      }
    }
  }

  if (!out_planes.empty()) {
    std::ofstream pfs(out_planes);
    pfs << std::setprecision(10) << "win_id,voxel_id,layer,cx,cy,cz,nx,ny,nz,thickness_m,n_points,n_scans,fit_frames\n";
    for (const auto &r : planes) {
      pfs << r.win_id << "," << r.voxel_id << "," << r.layer << ","
          << r.c_w.x() << "," << r.c_w.y() << "," << r.c_w.z() << ","
          << r.n_w.x() << "," << r.n_w.y() << "," << r.n_w.z() << ","
          << r.thickness_m << "," << r.n_points << "," << r.n_scans << ",";
      for (size_t k = 0; k < r.fit_frame_ids.size(); ++k) {
        if (k) pfs << ";";
        pfs << r.fit_frame_ids[k];
      }
      pfs << "\n";
    }
  }

  if (!out_pairs.empty()) {
    std::ofstream ofs(out_pairs);
    ofs << "win_a,vid_a,win_b,vid_b,n_pts_a,n_pts_b,n_shared_pts,n_scans_a,n_scans_b,n_shared_scans\n";
    for (const auto &kv : pair_shared) {
      int32_t a = static_cast<int32_t>(kv.first >> 32);
      int32_t b = static_cast<int32_t>(kv.first & 0xFFFFFFFFULL);
      const auto &pa = planes[a];
      const auto &pb = planes[b];
      // Count shared fit scans (sorted merge)
      int n_sh_sc = 0;
      size_t ia = 0, ib = 0;
      while (ia < pa.fit_frame_ids.size() && ib < pb.fit_frame_ids.size()) {
        if (pa.fit_frame_ids[ia] == pb.fit_frame_ids[ib]) { ++n_sh_sc; ++ia; ++ib; }
        else if (pa.fit_frame_ids[ia] < pb.fit_frame_ids[ib]) ++ia;
        else ++ib;
      }
      ofs << pa.win_id << "," << pa.voxel_id << "," << pb.win_id << "," << pb.voxel_id << ","
          << pa.n_points << "," << pb.n_points << "," << kv.second << ","
          << pa.n_scans << "," << pb.n_scans << "," << n_sh_sc << "\n";
    }
  }

  double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!out_summary.empty()) {
    std::ofstream jfs(out_summary);
    jfs << "{\n"
        << "  \"n_windows\": " << win_order.size() << ",\n"
        << "  \"n_filtered_planes\": " << planes.size() << ",\n"
        << "  \"total_fit_scan_slots\": " << tot_fit_slots << ",\n"
        << "  \"total_fit_candidate_pts\": " << tot_fit_pts << ",\n"
        << "  \"total_plane_inlier_pts\": " << tot_plane_inlier_pts << ",\n"
        << "  \"unique_inlier_raw_pts\": " << unique_inlier_raw_pts << ",\n"
        << "  \"reuse_1_pts\": " << reuse_1 << ",\n"
        << "  \"reuse_2_pts\": " << reuse_2 << ",\n"
        << "  \"reuse_3plus_pts\": " << reuse_3p << ",\n"
        << "  \"n_shared_plane_pairs\": " << pair_shared.size() << ",\n"
        << "  \"elapsed_s\": " << elapsed << "\n"
        << "}\n";
  }
  return 0;
}
