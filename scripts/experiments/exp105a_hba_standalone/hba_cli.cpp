// Standalone ROS-free C++17 CLI for official hku-mars/HBA (SPADE-EXP-105A).
// Preserves official HBA commit a0cdd474996fd9bb76888c8d1839b49b70aa0818
// math, constants, octree voxelization, FULL_HESS extraction, and ISAM2 PGO
// verbatim. Only I/O, ROS-free timing, non-intrusive diagnostics, and explicit
// crash guards (counted in diag.json) are added.

#include "ros_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <malloc.h>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/StdVector>

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include "mypcl.hpp"
#include "tools.hpp"

namespace fs = std::filesystem;
using namespace std;
using namespace Eigen;

// ===========================================================================
// Official HBA constants & globals (verbatim from include/ba.hpp)
// ===========================================================================
#define WIN_SIZE 10
#define GAP 5
#define AVG_THR
#define FULL_HESS
// #define ENABLE_RVIZ
// #define ENABLE_FILTER

const double one_three = (1.0 / 3.0);

int layer_limit = 2;
int MIN_PT = 15;
int thd_num = 16;
int pcd_name_fill_num = 5;

// ===========================================================================
// [DIAG] Non-intrusive diagnostic structures (never modify HBA math)
// ===========================================================================
struct WindowDiag {
  int win_idx = 0;
  int win_len = 0;
  int is_tail = 0;
  int outer_iters = 0;
  int inner_iters_sum = 0;
  size_t plane_voxels_init = 0;
  size_t plane_voxels_final = 0;
  size_t rejected_voxels_last = 0;
  double residual_init = 0.0;
  double residual_final = 0.0;
  int empty_voxel_iters = 0;
  int ldlt_non_success = 0;
  int eig_div_zero_risk = 0;
  int num_all_zero_risk = 0;
  int residual1_zero_risk = 0;
  int hess_nonfinite_cnt = 0;
  int hess_zero_norm_cnt = 0;
  int hess_tiny_comp_cnt = 0;
  double runtime_s = 0.0;
};

struct GlobalIterDiag {
  int loop = 0;
  size_t plane_voxels_before_rej = 0;
  size_t rejected_voxels = 0;
  int inner_iters = 0;
  double residual_pre = 0.0;
  double residual_cur = 0.0;
  double rel_change = 0.0;
  int ldlt_non_success = 0;
  int eig_div_zero_risk = 0;
  int residual1_zero_risk = 0;
};

struct GlobalDiag {
  int window_size = 0;
  int jac_leng = 0;
  int outer_iters = 0;
  int empty_voxel_iters = 0;
  double downsample_s = 0.0;
  double cut_s = 0.0;
  double recut_s = 0.0;
  double tras_s = 0.0;
  double sol_s = 0.0;
  double total_s = 0.0;
  int hess_nonfinite_cnt = 0;
  int hess_zero_norm_cnt = 0;
  int hess_tiny_comp_cnt = 0;
  int num_all_zero_risk = 0;
  std::vector<GlobalIterDiag> iters;
};

struct PgoDiag {
  size_t vertex_size = 0;
  size_t prior_factors = 0;
  size_t layer0_total_pairs = 0;
  size_t layer0_factors_added = 0;
  size_t layer0_skipped_zero_norm = 0;
  size_t layer0_nonfinite_var = 0;
  size_t layer0_tiny_cov_comp = 0;
  size_t upper_total_pairs = 0;
  size_t upper_factors_added = 0;
  size_t upper_skipped_zero_norm = 0;
  size_t upper_nonfinite_var = 0;
  size_t upper_tiny_cov_comp = 0;
  double pgo_min_var = std::numeric_limits<double>::infinity();
  double pgo_max_var = 0.0;
  double pgo_runtime_s = 0.0;
  bool pgo_ok = true;
  std::string pgo_error;
};

static size_t get_peak_rss_kib() {
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    return static_cast<size_t>(ru.ru_maxrss);
  }
  return 0;
}

static size_t get_current_rss_kib() {
  FILE* file = fopen("/proc/self/status", "r");
  if (!file) return 0;
  size_t result = 0;
  char line[128];
  while (fgets(line, sizeof(line), file) != nullptr) {
    if (strncmp(line, "VmRSS:", 6) == 0) {
      const char* p = line;
      while (*p && !std::isdigit(static_cast<unsigned char>(*p))) ++p;
      result = static_cast<size_t>(std::strtoull(p, nullptr, 10));
      break;
    }
  }
  fclose(file);
  return result;
}

// ===========================================================================
// [IO] Direct KITTI .bin reader (matches pcl::PointXYZ in official mypcl.hpp)
// ===========================================================================
static bool load_kitti_bin(const std::string& path, pcl::PointCloud<PointType>::Ptr& pc,
                           size_t* out_raw_cnt = nullptr, size_t* out_nonfinite_cnt = nullptr) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    std::cerr << "[hba_cli] Failed to open bin: " << path << "\n";
    return false;
  }
  ifs.seekg(0, std::ios::end);
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  if (bytes <= 0 || (bytes % 16) != 0) {
    std::cerr << "[hba_cli] Invalid KITTI bin size (" << bytes << "): " << path << "\n";
    return false;
  }
  const size_t n = static_cast<size_t>(bytes) / 16;
  std::vector<float> buf(n * 4);
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), bytes)) {
    std::cerr << "[hba_cli] Failed to read bin: " << path << "\n";
    return false;
  }
  pc->clear();
  pc->reserve(n);
  size_t nonfinite = 0;
  for (size_t i = 0; i < n; ++i) {
    const float x = buf[4 * i + 0];
    const float y = buf[4 * i + 1];
    const float z = buf[4 * i + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      ++nonfinite;
      continue;
    }
    PointType pt;
    pt.x = x;
    pt.y = y;
    pt.z = z;
    pc->push_back(pt);
  }
  pc->width = static_cast<uint32_t>(pc->size());
  pc->height = 1;
  pc->is_dense = true;
  if (out_raw_cnt) *out_raw_cnt = n;
  if (out_nonfinite_cnt) *out_nonfinite_cnt = nonfinite;
  return true;
}

static bool load_manifest(const std::string& manifest_path,
                          std::vector<std::string>& scan_paths,
                          std::vector<mypcl::pose>& poses) {
  std::ifstream ifs(manifest_path);
  if (!ifs.is_open()) {
    std::cerr << "[hba_cli] Failed to open manifest: " << manifest_path << "\n";
    return false;
  }
  scan_paths.clear();
  poses.clear();
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string path;
    double tx, ty, tz, qw, qx, qy, qz;
    if (!(iss >> path >> tx >> ty >> tz >> qw >> qx >> qy >> qz)) {
      std::cerr << "[hba_cli] Malformed manifest line: " << line << "\n";
      return false;
    }
    Eigen::Quaterniond q(qw, qx, qy, qz);
    Eigen::Vector3d t(tx, ty, tz);
    scan_paths.push_back(path);
    poses.push_back(mypcl::pose(q, t));
  }
  return !poses.empty();
}

static bool read_pose_safe(const std::string& filename, std::vector<mypcl::pose>& poses) {
  std::ifstream ifs(filename);
  if (!ifs.is_open()) {
    std::cerr << "[hba_cli] Failed to open pose file: " << filename << "\n";
    return false;
  }
  poses.clear();
  double tx, ty, tz, qw, qx, qy, qz;
  while (ifs >> tx >> ty >> tz >> qw >> qx >> qy >> qz) {
    poses.push_back(mypcl::pose(Eigen::Quaterniond(qw, qx, qy, qz),
                                Eigen::Vector3d(tx, ty, tz)));
  }
  return !poses.empty();
}

// ===========================================================================
// Official HBA core (verbatim from include/ba.hpp with [DIAG]/[COMPAT] only)
// ===========================================================================
class VOX_HESS {
 public:
  vector<const vector<VOX_FACTOR>*> plvec_voxels;
  vector<PLV(3)> origin_points;
  int win_size;
  int eig_div_zero_risk = 0;  // [DIAG]

  VOX_HESS(int _win_size = WIN_SIZE) : win_size(_win_size) { origin_points.resize(win_size); }

  ~VOX_HESS() { vector<const vector<VOX_FACTOR>*>().swap(plvec_voxels); }

  void push_voxel(const vector<VOX_FACTOR>* sig_orig, const vector<PLV(3)>* /*vec_orig*/) {
    int process_size = 0;
    for (int i = 0; i < win_size; i++)
      if ((*sig_orig)[i].N != 0) process_size++;
    if (process_size < 2) return;
    plvec_voxels.push_back(sig_orig);
  }

  void acc_evaluate2(const vector<IMUST>& xs, int head, int end,
                     Eigen::MatrixXd& Hess, Eigen::VectorXd& JacT, double& residual,
                     int* local_eig_risk = nullptr) {
    Hess.setZero();
    JacT.setZero();
    residual = 0;
    vector<VOX_FACTOR> sig_tran(win_size);
    const int kk = 0;

    PLV(3) viRiTuk(win_size);
    PLM(3) viRiTukukT(win_size);

    vector<Eigen::Matrix<double, 3, 6>, Eigen::aligned_allocator<Eigen::Matrix<double, 3, 6>>> Auk(win_size);
    Eigen::Matrix3d umumT;

    for (int a = head; a < end; a++) {
      const vector<VOX_FACTOR>& sig_orig = *plvec_voxels[a];

      VOX_FACTOR sig;
      for (int i = 0; i < win_size; i++)
        if (sig_orig[i].N != 0) {
          sig_tran[i].transform(sig_orig[i], xs[i]);
          sig += sig_tran[i];
        }

      const Eigen::Vector3d& vBar = sig.v / sig.N;
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(sig.P / sig.N - vBar * vBar.transpose());
      const Eigen::Vector3d& lmbd = saes.eigenvalues();
      const Eigen::Matrix3d& U = saes.eigenvectors();
      int NN = sig.N;

      Eigen::Vector3d u[3] = {U.col(0), U.col(1), U.col(2)};

      const Eigen::Vector3d& uk = u[kk];
      Eigen::Matrix3d ukukT = uk * uk.transpose();
      umumT.setZero();
      for (int i = 0; i < 3; i++)
        if (i != kk) {
          double diff = lmbd[kk] - lmbd[i];
          if (std::fabs(diff) < 1e-12 && local_eig_risk) ++(*local_eig_risk);  // [DIAG]
          umumT += 2.0 / (lmbd[kk] - lmbd[i]) * u[i] * u[i].transpose();
        }

      for (int i = 0; i < win_size; i++)
        if (sig_orig[i].N != 0) {
          Eigen::Matrix3d Pi = sig_orig[i].P;
          Eigen::Vector3d vi = sig_orig[i].v;
          Eigen::Matrix3d Ri = xs[i].R;
          double ni = sig_orig[i].N;

          Eigen::Matrix3d vihat;
          vihat << SKEW_SYM_MATRX(vi);
          Eigen::Vector3d RiTuk = Ri.transpose() * uk;
          Eigen::Matrix3d RiTukhat;
          RiTukhat << SKEW_SYM_MATRX(RiTuk);

          Eigen::Vector3d PiRiTuk = Pi * RiTuk;
          viRiTuk[i] = vihat * RiTuk;
          viRiTukukT[i] = viRiTuk[i] * uk.transpose();

          Eigen::Vector3d ti_v = xs[i].p - vBar;
          double ukTti_v = uk.dot(ti_v);

          Eigen::Matrix3d combo1 = hat(PiRiTuk) + vihat * ukTti_v;
          Eigen::Vector3d combo2 = Ri * vi + ni * ti_v;
          Auk[i].block<3, 3>(0, 0) = (Ri * Pi + ti_v * vi.transpose()) * RiTukhat - Ri * combo1;
          Auk[i].block<3, 3>(0, 3) = combo2 * uk.transpose() + combo2.dot(uk) * I33;
          Auk[i] /= NN;

          const Eigen::Matrix<double, 6, 1>& jjt = Auk[i].transpose() * uk;
          JacT.block<6, 1>(6 * i, 0) += jjt;

          const Eigen::Matrix3d& HRt = 2.0 / NN * (1.0 - ni / NN) * viRiTukukT[i];
          Eigen::Matrix<double, 6, 6> Hb = Auk[i].transpose() * umumT * Auk[i];
          Hb.block<3, 3>(0, 0) +=
              2.0 / NN * (combo1 - RiTukhat * Pi) * RiTukhat -
              2.0 / NN / NN * viRiTuk[i] * viRiTuk[i].transpose() -
              0.5 * hat(jjt.block<3, 1>(0, 0));
          Hb.block<3, 3>(0, 3) += HRt;
          Hb.block<3, 3>(3, 0) += HRt.transpose();
          Hb.block<3, 3>(3, 3) += 2.0 / NN * (ni - ni * ni / NN) * ukukT;

          Hess.block<6, 6>(6 * i, 6 * i) += Hb;
        }

      for (int i = 0; i < win_size - 1; i++)
        if (sig_orig[i].N != 0) {
          double ni = sig_orig[i].N;
          for (int j = i + 1; j < win_size; j++)
            if (sig_orig[j].N != 0) {
              double nj = sig_orig[j].N;
              Eigen::Matrix<double, 6, 6> Hb = Auk[i].transpose() * umumT * Auk[j];
              Hb.block<3, 3>(0, 0) += -2.0 / NN / NN * viRiTuk[i] * viRiTuk[j].transpose();
              Hb.block<3, 3>(0, 3) += -2.0 * nj / NN / NN * viRiTukukT[i];
              Hb.block<3, 3>(3, 0) += -2.0 * ni / NN / NN * viRiTukukT[j].transpose();
              Hb.block<3, 3>(3, 3) += -2.0 * ni * nj / NN / NN * ukukT;

              Hess.block<6, 6>(6 * i, 6 * j) += Hb;
            }
        }

      residual += lmbd[kk];
    }

    for (int i = 1; i < win_size; i++)
      for (int j = 0; j < i; j++)
        Hess.block<6, 6>(6 * i, 6 * j) = Hess.block<6, 6>(6 * j, 6 * i).transpose();
  }

  void evaluate_only_residual(const vector<IMUST>& xs, double& residual) {
    residual = 0;
    vector<VOX_FACTOR> sig_tran(win_size);
    int kk = 0;
    int gps_size = static_cast<int>(plvec_voxels.size());

    for (int a = 0; a < gps_size; a++) {
      const vector<VOX_FACTOR>& sig_orig = *plvec_voxels[a];
      VOX_FACTOR sig;
      for (int i = 0; i < win_size; i++) {
        sig_tran[i].transform(sig_orig[i], xs[i]);
        sig += sig_tran[i];
      }
      Eigen::Vector3d vBar = sig.v / sig.N;
      Eigen::Matrix3d cmt = sig.P / sig.N - vBar * vBar.transpose();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(cmt);
      Eigen::Vector3d lmbd = saes.eigenvalues();
      residual += lmbd[kk];
    }
  }

  std::vector<double> evaluate_residual(const vector<IMUST>& xs) {
    std::vector<double> residuals;
    vector<VOX_FACTOR> sig_tran(win_size);
    int kk = 0;
    int gps_size = static_cast<int>(plvec_voxels.size());
    residuals.reserve(gps_size);

    for (int a = 0; a < gps_size; a++) {
      const vector<VOX_FACTOR>& sig_orig = *plvec_voxels[a];
      VOX_FACTOR sig;
      for (int i = 0; i < win_size; i++) {
        sig_tran[i].transform(sig_orig[i], xs[i]);
        sig += sig_tran[i];
      }
      Eigen::Vector3d vBar = sig.v / sig.N;
      Eigen::Matrix3d cmt = sig.P / sig.N - vBar * vBar.transpose();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(cmt);
      Eigen::Vector3d lmbd = saes.eigenvalues();
      residuals.push_back(lmbd[kk]);
    }
    return residuals;
  }

  void remove_residual(const vector<IMUST>& xs, double threshold, double reject_num) {
    vector<VOX_FACTOR> sig_tran(win_size);
    int kk = 0;
    int rej_cnt = 0;
    size_t i = 0;
    for (; i < plvec_voxels.size();) {
      const vector<VOX_FACTOR>& sig_orig = *plvec_voxels[i];
      VOX_FACTOR sig;
      for (int j = 0; j < win_size; j++) {
        sig_tran[j].transform(sig_orig[j], xs[j]);
        sig += sig_tran[j];
      }
      Eigen::Vector3d vBar = sig.v / sig.N;
      Eigen::Matrix3d cmt = sig.P / sig.N - vBar * vBar.transpose();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(cmt);
      Eigen::Vector3d lmbd = saes.eigenvalues();
      if (lmbd[kk] >= threshold) {
        plvec_voxels.erase(plvec_voxels.begin() + i);
        rej_cnt++;
        continue;
      }
      i++;
      if (rej_cnt == reject_num) break;
    }
  }
};

enum OCTO_STATE { UNKNOWN, MID_NODE, PLANE };
class OCTO_TREE_NODE {
 public:
  OCTO_STATE octo_state;
  int layer, win_size;
  vector<PLV(3)> vec_orig, vec_tran;
  vector<VOX_FACTOR> sig_orig, sig_tran;

  OCTO_TREE_NODE* leaves[8];
  float voxel_center[3];
  float quater_length;
  float eigen_thr;

  Eigen::Vector3d center, direct, value_vector;
  double eigen_ratio;

  OCTO_TREE_NODE(int _win_size = WIN_SIZE, float _eigen_thr = 1.0f / 10)
      : win_size(_win_size), eigen_thr(_eigen_thr) {
    octo_state = UNKNOWN;
    layer = 0;
    vec_orig.resize(win_size);
    vec_tran.resize(win_size);
    sig_orig.resize(win_size);
    sig_tran.resize(win_size);
    for (int i = 0; i < 8; i++) leaves[i] = nullptr;
  }

  virtual ~OCTO_TREE_NODE() {
    for (int i = 0; i < 8; i++)
      if (leaves[i] != nullptr) delete leaves[i];
  }

  bool judge_eigen(int* num_all_zero_risk = nullptr) {
    VOX_FACTOR covMat;
    for (int i = 0; i < win_size; i++)
      if (sig_tran[i].N > 0) covMat += sig_tran[i];

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes(covMat.cov());
    value_vector = saes.eigenvalues();
    center = covMat.v / covMat.N;
    direct = saes.eigenvectors().col(0);

    eigen_ratio = saes.eigenvalues()[0] / saes.eigenvalues()[2];
    if (eigen_ratio > eigen_thr) return 0;

    double eva0 = saes.eigenvalues()[0];
    double sqr_eva0 = sqrt(eva0);
    Eigen::Vector3d center_turb = center + 5 * sqr_eva0 * direct;
    vector<VOX_FACTOR> covMats(8);
    for (int i = 0; i < win_size; i++) {
      for (Eigen::Vector3d ap : vec_tran[i]) {
        int xyz[3] = {0, 0, 0};
        for (int k = 0; k < 3; k++)
          if (ap(k) > center_turb[k]) xyz[k] = 1;
        Eigen::Vector3d pvec(ap(0), ap(1), ap(2));
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        covMats[leafnum].push(pvec);
      }
    }

    double ratios[2] = {1.0 / (3.0 * 3.0), 2.0 * 2.0};
    int num_all = 0, num_qua = 0;
    for (int i = 0; i < 8; i++)
      if (covMats[i].N > 10) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> saes_c(covMats[i].cov());
        double child_eva0 = saes_c.eigenvalues()[0];
        if (child_eva0 > ratios[0] * eva0 && child_eva0 < ratios[1] * eva0)
          num_qua++;
        num_all++;
      }

    // [COMPAT] Guard against 0/0 when no octant has >10 points
    if (num_all == 0) {
      if (num_all_zero_risk) ++(*num_all_zero_risk);
      return 0;
    }

    double prop = 1.0 * num_qua / num_all;
    if (prop < 0.5) return 0;
    return 1;
  }

  void cut_func(int ci) {
    PLV(3)& pvec_orig = vec_orig[ci];
    PLV(3)& pvec_tran = vec_tran[ci];

    uint a_size = pvec_tran.size();
    for (uint j = 0; j < a_size; j++) {
      int xyz[3] = {0, 0, 0};
      for (uint k = 0; k < 3; k++)
        if (pvec_tran[j][k] > voxel_center[k]) xyz[k] = 1;
      int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
      if (leaves[leafnum] == nullptr) {
        leaves[leafnum] = new OCTO_TREE_NODE(win_size, eigen_thr);
        leaves[leafnum]->voxel_center[0] = voxel_center[0] + (2 * xyz[0] - 1) * quater_length;
        leaves[leafnum]->voxel_center[1] = voxel_center[1] + (2 * xyz[1] - 1) * quater_length;
        leaves[leafnum]->voxel_center[2] = voxel_center[2] + (2 * xyz[2] - 1) * quater_length;
        leaves[leafnum]->quater_length = quater_length / 2.0f;
        leaves[leafnum]->layer = layer + 1;
      }

      leaves[leafnum]->vec_orig[ci].push_back(pvec_orig[j]);
      leaves[leafnum]->vec_tran[ci].push_back(pvec_tran[j]);
      leaves[leafnum]->sig_orig[ci].push(pvec_orig[j]);
      leaves[leafnum]->sig_tran[ci].push(pvec_tran[j]);
    }

    PLV(3)().swap(pvec_orig);
    PLV(3)().swap(pvec_tran);
  }

  void recut(int* num_all_zero_risk = nullptr) {
    if (octo_state == UNKNOWN) {
      int point_size = 0;
      for (int i = 0; i < win_size; i++) point_size += sig_orig[i].N;

      if (point_size < MIN_PT) {
        octo_state = MID_NODE;
        vector<PLV(3)>().swap(vec_orig);
        vector<PLV(3)>().swap(vec_tran);
        vector<VOX_FACTOR>().swap(sig_orig);
        vector<VOX_FACTOR>().swap(sig_tran);
        return;
      }

      if (judge_eigen(num_all_zero_risk)) {
        octo_state = PLANE;
#ifndef ENABLE_FILTER
#ifndef ENABLE_RVIZ
        vector<PLV(3)>().swap(vec_orig);
        vector<PLV(3)>().swap(vec_tran);
#endif
#endif
        return;
      } else {
        if (layer == layer_limit) {
          octo_state = MID_NODE;
          vector<PLV(3)>().swap(vec_orig);
          vector<PLV(3)>().swap(vec_tran);
          vector<VOX_FACTOR>().swap(sig_orig);
          vector<VOX_FACTOR>().swap(sig_tran);
          return;
        }
        vector<VOX_FACTOR>().swap(sig_orig);
        vector<VOX_FACTOR>().swap(sig_tran);
        for (int i = 0; i < win_size; i++) cut_func(i);
      }
    }

    for (int i = 0; i < 8; i++)
      if (leaves[i] != nullptr) leaves[i]->recut(num_all_zero_risk);
  }

  void tras_opt(VOX_HESS& vox_opt) {
    if (octo_state == PLANE)
      vox_opt.push_voxel(&sig_orig, &vec_orig);
    else
      for (int i = 0; i < 8; i++)
        if (leaves[i] != nullptr) leaves[i]->tras_opt(vox_opt);
  }
};

class OCTO_TREE_ROOT : public OCTO_TREE_NODE {
 public:
  OCTO_TREE_ROOT(int _winsize, float _eigen_thr) : OCTO_TREE_NODE(_winsize, _eigen_thr) {}
};

class VOX_OPTIMIZER {
 public:
  int win_size, jac_leng, imu_leng;
  int last_inner_iters = 0;        // [DIAG]
  int last_ldlt_non_success = 0;   // [DIAG]
  int last_eig_div_zero_risk = 0;  // [DIAG]
  int last_residual1_zero = 0;     // [DIAG]
  size_t last_rejected = 0;        // [DIAG]

  VOX_OPTIMIZER(int _win_size = WIN_SIZE) : win_size(_win_size) {
    jac_leng = DVEL * win_size;
    imu_leng = DIM * win_size;
  }

  double divide_thread(vector<IMUST>& x_stats, VOX_HESS& voxhess, vector<IMUST>& /*x_ab*/,
                       Eigen::MatrixXd& Hess, Eigen::VectorXd& JacT) {
    double residual = 0;
    Hess.setZero();
    JacT.setZero();
    PLM(-1) hessians(thd_num);
    PLV(-1) jacobins(thd_num);

    for (int i = 0; i < thd_num; i++) {
      hessians[i].resize(jac_leng, jac_leng);
      jacobins[i].resize(jac_leng);
    }

    int tthd_num = thd_num;
    vector<double> resis(tthd_num, 0);
    vector<int> eig_risks(tthd_num, 0);
    int g_size = static_cast<int>(voxhess.plvec_voxels.size());
    if (g_size < tthd_num) tthd_num = 1;

    vector<thread*> mthreads(tthd_num);
    double part = 1.0 * g_size / tthd_num;
    for (int i = 0; i < tthd_num; i++)
      mthreads[i] = new thread(&VOX_HESS::acc_evaluate2, &voxhess, ref(x_stats),
                               static_cast<int>(part * i), static_cast<int>(part * (i + 1)),
                               ref(hessians[i]), ref(jacobins[i]), ref(resis[i]),
                               &eig_risks[i]);

    for (int i = 0; i < tthd_num; i++) {
      mthreads[i]->join();
      Hess += hessians[i];
      JacT += jacobins[i];
      residual += resis[i];
      last_eig_div_zero_risk += eig_risks[i];
      delete mthreads[i];
    }
#ifdef AVG_THR
    return residual / g_size;
#else
    return residual;
#endif
  }

  double only_residual(vector<IMUST>& x_stats, VOX_HESS& voxhess, vector<IMUST>& /*x_ab*/,
                       bool is_avg = false) {
    double residual2 = 0;
    voxhess.evaluate_only_residual(x_stats, residual2);
    if (is_avg) return residual2 / voxhess.plvec_voxels.size();
    return residual2;
  }

  void remove_outlier(vector<IMUST>& x_stats, VOX_HESS& voxhess, double ratio) {
    last_rejected = 0;
    if (voxhess.plvec_voxels.empty()) return;  // [COMPAT]
    std::vector<double> residuals = voxhess.evaluate_residual(x_stats);
    std::sort(residuals.begin(), residuals.end());
    int idx = static_cast<int>(std::floor((1 - ratio) * voxhess.plvec_voxels.size())) - 1;
    if (idx < 0) idx = 0;  // [COMPAT]
    double threshold = residuals[idx];
    int reject_num = static_cast<int>(std::floor(ratio * voxhess.plvec_voxels.size()));
    size_t before = voxhess.plvec_voxels.size();
    voxhess.remove_residual(x_stats, threshold, reject_num);
    last_rejected = before - voxhess.plvec_voxels.size();
  }

  void damping_iter(vector<IMUST>& x_stats, VOX_HESS& voxhess, double& residual,
                    PLV(6)& hess_vec, size_t& mem_cost) {
    last_inner_iters = 0;
    last_ldlt_non_success = 0;
    last_eig_div_zero_risk = 0;
    last_residual1_zero = 0;
    if (voxhess.plvec_voxels.empty()) {  // [COMPAT]
      hess_vec.assign(win_size * (win_size - 1) / 2, VEC(6)::Zero());
      return;
    }

    double u = 0.01, v = 2;
    Eigen::MatrixXd D(jac_leng, jac_leng), Hess(jac_leng, jac_leng),
        HessuD(jac_leng, jac_leng);
    Eigen::VectorXd JacT(jac_leng), dxi(jac_leng), new_dxi(jac_leng);

    D.setIdentity();
    double residual1 = 0, residual2 = 0, q = 0;
    bool is_calc_hess = true;
    vector<IMUST> x_stats_temp;

    vector<IMUST> x_ab(win_size);
    x_ab[0] = x_stats[0];
    for (int i = 1; i < win_size; i++) {
      x_ab[i].p = x_stats[i - 1].R.transpose() * (x_stats[i].p - x_stats[i - 1].p);
      x_ab[i].R = x_stats[i - 1].R.transpose() * x_stats[i].R;
    }

    size_t max_mem = 0;
    for (int i = 0; i < 10; i++) {
      if (is_calc_hess) {
        residual1 = divide_thread(x_stats, voxhess, x_ab, Hess, JacT);
      }

      D.diagonal() = Hess.diagonal();
      HessuD = Hess + u * D;
      Eigen::SparseMatrix<double> A1_sparse(jac_leng, jac_leng);
      std::vector<Eigen::Triplet<double>> tripletlist;
      tripletlist.reserve(jac_leng * jac_leng / 2);
      for (int a = 0; a < jac_leng; a++)
        for (int b = 0; b < jac_leng; b++)
          if (HessuD(a, b) != 0) {
            tripletlist.push_back(Eigen::Triplet<double>(a, b, HessuD(a, b)));
          }
      A1_sparse.setFromTriplets(tripletlist.begin(), tripletlist.end());
      A1_sparse.makeCompressed();
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> Solver_sparse;
      Solver_sparse.compute(A1_sparse);
      if (Solver_sparse.info() != Eigen::Success) ++last_ldlt_non_success;  // [DIAG]
      size_t temp_mem = check_mem();
      if (temp_mem > max_mem) max_mem = temp_mem;
      dxi = Solver_sparse.solve(-JacT);
      temp_mem = check_mem();
      if (temp_mem > max_mem) max_mem = temp_mem;

      x_stats_temp = x_stats;
      for (int j = 0; j < win_size; j++) {
        x_stats_temp[j].R = x_stats[j].R * Exp(dxi.block<3, 1>(DVEL * j, 0));
        x_stats_temp[j].p = x_stats[j].p + dxi.block<3, 1>(DVEL * j + 3, 0);
      }

      double q1 = 0.5 * dxi.dot(u * D * dxi - JacT);
#ifdef AVG_THR
      residual2 = only_residual(x_stats_temp, voxhess, x_ab, true);
      q1 /= voxhess.plvec_voxels.size();
#else
      residual2 = only_residual(x_stats_temp, voxhess, x_ab);
#endif
      residual = residual2;
      q = (residual1 - residual2);
      last_inner_iters = i + 1;

      if (q > 0) {
        x_stats = x_stats_temp;
        q = q / q1;
        v = 2;
        q = 1 - pow(2 * q - 1, 3);
        u *= (q < one_three ? one_three : q);
        is_calc_hess = true;
      } else {
        u = u * v;
        v = 2 * v;
        is_calc_hess = false;
      }
#ifdef AVG_THR
      if (residual1 == 0.0) ++last_residual1_zero;  // [DIAG]
      if ((fabs(residual1 - residual2) / residual1) < 0.05 || i == 9) {
        if (mem_cost < max_mem) mem_cost = max_mem;
        for (int j = 0; j < win_size - 1; j++)
          for (int k = j + 1; k < win_size; k++)
            hess_vec.push_back(Hess.block<DVEL, DVEL>(DVEL * j, DVEL * k).diagonal().segment<DVEL>(0));
        break;
      }
#else
      if (fabs(residual1 - residual2) < 1e-9) break;
#endif
    }
  }

  size_t check_mem() { return get_current_rss_kib(); }
};

// ===========================================================================
// Official HBA LAYER & HBA classes (verbatim from include/hba.hpp)
// ===========================================================================
class LAYER {
 public:
  int pose_size, layer_num, max_iter, part_length, left_size, left_h_size, j_upper, tail, thread_num,
      gap_num, last_win_size, left_gap_num;
  double downsample_size, voxel_size, eigen_ratio, reject_ratio;

  std::string data_path;
  bool use_bin_manifest = false;                 // [IO]
  const std::vector<std::string>* scan_paths = nullptr;  // [IO]

  vector<mypcl::pose> pose_vec;
  std::vector<thread*> mthreads;
  std::vector<double> mem_costs;

  std::vector<VEC(6)> hessians;
  std::vector<pcl::PointCloud<PointType>::Ptr> pcds;
  std::vector<int> pcds_ref_rem;                                   // [MEM] remaining window readers
  std::shared_ptr<std::mutex> pcds_mu = std::make_shared<std::mutex>();  // [MEM] guards ref+reset

  std::vector<WindowDiag> win_diags;  // [DIAG]
  double layer_runtime_s = 0.0;       // [DIAG]

  LAYER() {
    pose_size = 0;
    layer_num = 1;
    max_iter = 10;
    downsample_size = 0.1;
    voxel_size = 4.0;
    eigen_ratio = 0.1;
    reject_ratio = 0.05;
    pose_vec.clear();
    mthreads.clear();
    pcds.clear();
    hessians.clear();
    mem_costs.clear();
  }

  void init_storage(int total_layer_num_) {
    mthreads.resize(thread_num);
    mem_costs.resize(thread_num);

    pcds.resize(pose_size);
    pose_vec.resize(pose_size);
    pcds_ref_rem.assign(pose_size, 0);

#ifdef FULL_HESS
    if (layer_num < total_layer_num_) {
      int hessian_size = (thread_num - 1) * (WIN_SIZE - 1) * WIN_SIZE / 2 * part_length;
      hessian_size += (WIN_SIZE - 1) * WIN_SIZE / 2 * left_gap_num;
      if (tail > 0) hessian_size += (last_win_size - 1) * last_win_size / 2;
      hessians.resize(hessian_size);
      printf("hessian_size: %d\n", hessian_size);
      int n_wins = (thread_num - 1) * part_length + left_gap_num + (tail > 0 ? 1 : 0);
      win_diags.resize(n_wins);
    } else {
      int hessian_size = pose_size * (pose_size - 1) / 2;
      hessians.resize(hessian_size);
      printf("hessian_size: %d\n", hessian_size);
    }
#endif

    for (int i = 0; i < thread_num; i++) mem_costs.push_back(0);
  }

  void init_parameter(int pose_size_ = 0) {
    if (layer_num == 1)
      pose_size = static_cast<int>(pose_vec.size());
    else
      pose_size = pose_size_;
    tail = (pose_size - WIN_SIZE) % GAP;
    gap_num = (pose_size - WIN_SIZE) / GAP;
    last_win_size = pose_size - GAP * (gap_num + 1);
    if (thread_num < 1) thread_num = 1;  // [COMPAT]
    part_length = static_cast<int>(std::ceil((gap_num + 1) / double(thread_num)));

    if (gap_num - (thread_num - 1) * part_length < 0)
      part_length = static_cast<int>(std::floor((gap_num + 1) / double(thread_num)));

    while (thread_num > 1 &&
           (part_length == 0 ||
            (gap_num - (thread_num - 1) * part_length + 1) / double(part_length) > 2)) {
      thread_num -= 1;
      part_length = static_cast<int>(std::ceil((gap_num + 1) / double(thread_num)));
      if (gap_num - (thread_num - 1) * part_length < 0)
        part_length = static_cast<int>(std::floor((gap_num + 1) / double(thread_num)));
    }
    if (part_length < 1) part_length = 1;  // [COMPAT]
    left_gap_num = gap_num - (thread_num - 1) * part_length + 1;

    if (tail == 0) {
      left_size = (gap_num - (thread_num - 1) * part_length + 1) * WIN_SIZE;
      left_h_size = (gap_num - (thread_num - 1) * part_length) * GAP + WIN_SIZE - 1;
      j_upper = gap_num - (thread_num - 1) * part_length + 1;
    } else {
      left_size = (gap_num - (thread_num - 1) * part_length + 1) * WIN_SIZE + GAP + tail;
      left_h_size = (gap_num - (thread_num - 1) * part_length + 1) * GAP + last_win_size - 1;
      j_upper = gap_num - (thread_num - 1) * part_length + 2;
    }

    printf("init parameter:\n");
    printf(
        "layer_num %d | thread_num %d | pose_size %d | max_iter %d | part_length %d | gap_num %d | "
        "last_win_size %d | left_gap_num %d | tail %d | left_size %d | left_h_size %d | j_upper %d | "
        "downsample_size %f | voxel_size %f | eigen_ratio %f | reject_ratio %f\n",
        layer_num, thread_num, pose_size, max_iter, part_length, gap_num, last_win_size,
        left_gap_num, tail, left_size, left_h_size, j_upper, downsample_size, voxel_size,
        eigen_ratio, reject_ratio);
    fflush(stdout);
  }
};

static bool load_layer0_scan(const LAYER& layer, pcl::PointCloud<PointType>::Ptr& pc, int j) {
  if (layer.use_bin_manifest) {
    return load_kitti_bin((*layer.scan_paths)[j], pc);
  } else {
    mypcl::loadPCD(layer.data_path, pcd_name_fill_num, pc, j, "pcd/");
    return !pc->empty();
  }
}

void cut_voxel(unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*>& feat_map,
               pcl::PointCloud<PointType>& feat_pt,
               Eigen::Quaterniond q, Eigen::Vector3d t, int fnum,
               double voxel_size, int window_size, float eigen_ratio) {
  float loc_xyz[3];
  for (PointType& p_c : feat_pt.points) {
    Eigen::Vector3d pvec_orig(p_c.x, p_c.y, p_c.z);
    Eigen::Vector3d pvec_tran = q * pvec_orig + t;

    for (int j = 0; j < 3; j++) {
      loc_xyz[j] = pvec_tran[j] / voxel_size;
      if (loc_xyz[j] < 0) loc_xyz[j] -= 1.0f;
    }

    VOXEL_LOC position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = feat_map.find(position);
    if (iter != feat_map.end()) {
      iter->second->vec_orig[fnum].push_back(pvec_orig);
      iter->second->vec_tran[fnum].push_back(pvec_tran);
      iter->second->sig_orig[fnum].push(pvec_orig);
      iter->second->sig_tran[fnum].push(pvec_tran);
    } else {
      OCTO_TREE_ROOT* ot = new OCTO_TREE_ROOT(window_size, eigen_ratio);
      ot->vec_orig[fnum].push_back(pvec_orig);
      ot->vec_tran[fnum].push_back(pvec_tran);
      ot->sig_orig[fnum].push(pvec_orig);
      ot->sig_tran[fnum].push(pvec_tran);

      ot->voxel_center[0] = (0.5f + position.x) * voxel_size;
      ot->voxel_center[1] = (0.5f + position.y) * voxel_size;
      ot->voxel_center[2] = (0.5f + position.z) * voxel_size;
      ot->quater_length = voxel_size / 4.0f;
      ot->layer = 0;
      feat_map[position] = ot;
    }
  }
}

static void record_hess_diag(const PLV(6)& hess_vec, WindowDiag& wd) {
  for (const auto& hv : hess_vec) {
    if (!hv.allFinite()) {
      ++wd.hess_nonfinite_cnt;
    } else if (hv.norm() < 1e-20) {
      ++wd.hess_zero_norm_cnt;
    } else {
      for (int d = 0; d < 6; ++d) {
        if (std::fabs(hv(d)) < 1e-12) ++wd.hess_tiny_comp_cnt;
      }
    }
  }
}

static void process_one_window(LAYER& layer, int thread_id, LAYER& next_layer,
                               int i, int cur_win_size, int is_tail) {
  double t_begin = ros::Time::now().toSec();
  WindowDiag& wd = layer.win_diags[i];
  wd.win_idx = i;
  wd.win_len = cur_win_size;
  wd.is_tail = is_tail;

  vector<pcl::PointCloud<PointType>::Ptr> src_pc, raw_pc;
  src_pc.resize(cur_win_size);
  raw_pc.resize(cur_win_size);

  double residual_cur = 0, residual_pre = 0;
  vector<IMUST> x_buf(cur_win_size);
  for (int j = 0; j < cur_win_size; j++) {
    x_buf[j].R = layer.pose_vec[i * GAP + j].q.toRotationMatrix();
    x_buf[j].p = layer.pose_vec[i * GAP + j].t;
  }

  if (layer.layer_num != 1)
    for (int j = i * GAP; j < i * GAP + cur_win_size; j++) {
      // [MEM] Take shared_ptr ref and release slot once all windows have referenced it
      pcl::PointCloud<PointType>::Ptr base_pc;
      {
        std::lock_guard<std::mutex> lk(*layer.pcds_mu);
        base_pc = layer.pcds[j];
        if (--layer.pcds_ref_rem[j] == 0) layer.pcds[j].reset();
      }
      src_pc[j - i * GAP] = (*base_pc).makeShared();
    }

  size_t mem_cost = 0;
  for (int loop = 0; loop < layer.max_iter; loop++) {
    if (layer.layer_num == 1)
      for (int j = i * GAP; j < i * GAP + cur_win_size; j++) {
        if (loop == 0) {
          pcl::PointCloud<PointType>::Ptr pc(new pcl::PointCloud<PointType>);
          if (!load_layer0_scan(layer, pc, j)) {
            std::cerr << "[hba_cli] Failed loading scan " << j << "\n";
            std::exit(2);
          }
          raw_pc[j - i * GAP] = pc;
        }
        src_pc[j - i * GAP] = (*raw_pc[j - i * GAP]).makeShared();
      }

    unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*> surf_map;
    for (size_t j = 0; j < static_cast<size_t>(cur_win_size); j++) {
      if (layer.downsample_size > 0) downsample_voxel(*src_pc[j], layer.downsample_size);
      cut_voxel(surf_map, *src_pc[j], Eigen::Quaterniond(x_buf[j].R), x_buf[j].p,
                static_cast<int>(j), layer.voxel_size, cur_win_size, layer.eigen_ratio);
    }
    for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      iter->second->recut(&wd.num_all_zero_risk);

    VOX_HESS voxhess(cur_win_size);
    for (auto iter = surf_map.begin(); iter != surf_map.end(); iter++)
      iter->second->tras_opt(voxhess);

    if (loop == 0) wd.plane_voxels_init = voxhess.plvec_voxels.size();
    wd.plane_voxels_final = voxhess.plvec_voxels.size();
    if (voxhess.plvec_voxels.empty()) ++wd.empty_voxel_iters;

    VOX_OPTIMIZER opt_lsv(cur_win_size);
    opt_lsv.remove_outlier(x_buf, voxhess, layer.reject_ratio);
    wd.rejected_voxels_last = opt_lsv.last_rejected;
    PLV(6) hess_vec;
    opt_lsv.damping_iter(x_buf, voxhess, residual_cur, hess_vec, mem_cost);

    wd.inner_iters_sum += opt_lsv.last_inner_iters;
    wd.ldlt_non_success += opt_lsv.last_ldlt_non_success;
    wd.eig_div_zero_risk += opt_lsv.last_eig_div_zero_risk;
    wd.residual1_zero_risk += opt_lsv.last_residual1_zero;
    if (loop == 0) wd.residual_init = residual_cur;
    wd.residual_final = residual_cur;
    wd.outer_iters = loop + 1;

    for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      delete iter->second;

    if ((loop > 0 && std::abs(residual_pre - residual_cur) / std::abs(residual_cur) < 0.05) ||
        loop == layer.max_iter - 1) {
      if (layer.mem_costs[thread_id] < mem_cost) layer.mem_costs[thread_id] = mem_cost;
      record_hess_diag(hess_vec, wd);
      for (int j = 0; j < cur_win_size * (cur_win_size - 1) / 2; j++)
        layer.hessians[i * (WIN_SIZE - 1) * WIN_SIZE / 2 + j] = hess_vec[j];
      break;
    }
    residual_pre = residual_cur;
  }

  pcl::PointCloud<PointType>::Ptr pc_keyframe(new pcl::PointCloud<PointType>);
  for (size_t j = 0; j < static_cast<size_t>(cur_win_size); j++) {
    Eigen::Quaterniond q_tmp;
    Eigen::Vector3d t_tmp;
    assign_qt(q_tmp, t_tmp, Quaterniond(x_buf[0].R.inverse() * x_buf[j].R),
              x_buf[0].R.inverse() * (x_buf[j].p - x_buf[0].p));

    pcl::PointCloud<PointType>::Ptr pc_oneframe(new pcl::PointCloud<PointType>);
    mypcl::transform_pointcloud(*src_pc[j], *pc_oneframe, t_tmp, q_tmp);
    pc_keyframe = mypcl::append_cloud(pc_keyframe, *pc_oneframe);
  }
  downsample_voxel(*pc_keyframe, 0.05);
  pc_keyframe->points.shrink_to_fit();  // [MEM] release pre-downsample vector capacity
  next_layer.pcds[i] = pc_keyframe;
  wd.runtime_s = ros::Time::now().toSec() - t_begin;
}

void parallel_comp(LAYER& layer, int thread_id, LAYER& next_layer) {
  int& part_length = layer.part_length;
  for (int i = thread_id * part_length; i < (thread_id + 1) * part_length; i++) {
    process_one_window(layer, thread_id, next_layer, i, WIN_SIZE, 0);
  }
}

void parallel_tail(LAYER& layer, int thread_id, LAYER& next_layer) {
  int& part_length = layer.part_length;
  int& left_gap_num = layer.left_gap_num;
  if (layer.gap_num - (layer.thread_num - 1) * part_length + 1 != left_gap_num)
    printf("THIS IS WRONG!\n");

  for (int i = thread_id * part_length; i < thread_id * part_length + left_gap_num; i++) {
    printf("[L%d] parallel_tail window %d/%d\n", layer.layer_num, i,
           thread_id * part_length + left_gap_num + (layer.tail > 0 ? 1 : 0) - 1);
    fflush(stdout);
    process_one_window(layer, thread_id, next_layer, i, WIN_SIZE, 0);
  }
  if (layer.tail > 0) {
    int i = thread_id * part_length + left_gap_num;
    printf("[L%d] parallel_tail remainder window %d (len=%d)\n", layer.layer_num, i,
           layer.last_win_size);
    fflush(stdout);
    process_one_window(layer, thread_id, next_layer, i, layer.last_win_size, 1);
  }
}

void global_ba(LAYER& layer, GlobalDiag& gdiag) {
  double t_all = ros::Time::now().toSec();
  int window_size = static_cast<int>(layer.pose_vec.size());
  gdiag.window_size = window_size;
  gdiag.jac_leng = DVEL * window_size;

  vector<IMUST> x_buf(window_size);
  for (int i = 0; i < window_size; i++) {
    x_buf[i].R = layer.pose_vec[i].q.toRotationMatrix();
    x_buf[i].p = layer.pose_vec[i].t;
  }

  vector<pcl::PointCloud<PointType>::Ptr> src_pc;
  src_pc.resize(window_size);
  for (int i = 0; i < window_size; i++) {
    // [MEM] Move ownership out of layers[last].pcds (never read again after global_ba)
    src_pc[i] = layer.pcds[i];
    layer.pcds[i].reset();
  }
  malloc_trim(0);

  double residual_cur = 0, residual_pre = 0;
  size_t mem_cost = 0;
  double dsp_t = 0, cut_t = 0, recut_t = 0, tran_t = 0, sol_t = 0, t0;
  for (int loop = 0; loop < layer.max_iter; loop++) {
    printf("---------------------\n[global_ba] Iteration %d (win=%d)\n", loop, window_size);
    fflush(stdout);

    unordered_map<VOXEL_LOC, OCTO_TREE_ROOT*> surf_map;
    for (int i = 0; i < window_size; i++) {
      t0 = ros::Time::now().toSec();
      if (layer.downsample_size > 0) {
        downsample_voxel(*src_pc[i], layer.downsample_size);
        if (loop == 0) src_pc[i]->points.shrink_to_fit();  // [MEM]
      }
      dsp_t += ros::Time::now().toSec() - t0;
      t0 = ros::Time::now().toSec();
      cut_voxel(surf_map, *src_pc[i], Quaterniond(x_buf[i].R), x_buf[i].p, i,
                layer.voxel_size, window_size, layer.eigen_ratio * 2);
      cut_t += ros::Time::now().toSec() - t0;
    }
    t0 = ros::Time::now().toSec();
    for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      iter->second->recut(&gdiag.num_all_zero_risk);
    recut_t += ros::Time::now().toSec() - t0;

    t0 = ros::Time::now().toSec();
    VOX_HESS voxhess(window_size);
    for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      iter->second->tras_opt(voxhess);
    tran_t += ros::Time::now().toSec() - t0;

    size_t vox_before = voxhess.plvec_voxels.size();
    if (voxhess.plvec_voxels.empty()) ++gdiag.empty_voxel_iters;

    t0 = ros::Time::now().toSec();
    VOX_OPTIMIZER opt_lsv(window_size);
    opt_lsv.remove_outlier(x_buf, voxhess, layer.reject_ratio);
    PLV(6) hess_vec;
    opt_lsv.damping_iter(x_buf, voxhess, residual_cur, hess_vec, mem_cost);
    sol_t += ros::Time::now().toSec() - t0;

    for (auto iter = surf_map.begin(); iter != surf_map.end(); ++iter)
      delete iter->second;

    double rel = (std::abs(residual_cur) > 0.0)
                     ? std::abs(residual_pre - residual_cur) / std::abs(residual_cur)
                     : std::numeric_limits<double>::quiet_NaN();
    printf("[global_ba] vox=%zu rej=%zu inner=%d res_abs=%.6g rel=%.6g rss=%.1f MiB\n",
           vox_before, opt_lsv.last_rejected, opt_lsv.last_inner_iters,
           std::abs(residual_pre - residual_cur), rel,
           get_current_rss_kib() / 1024.0);
    fflush(stdout);

    GlobalIterDiag id;
    id.loop = loop;
    id.plane_voxels_before_rej = vox_before;
    id.rejected_voxels = opt_lsv.last_rejected;
    id.inner_iters = opt_lsv.last_inner_iters;
    id.residual_pre = residual_pre;
    id.residual_cur = residual_cur;
    id.rel_change = rel;
    id.ldlt_non_success = opt_lsv.last_ldlt_non_success;
    id.eig_div_zero_risk = opt_lsv.last_eig_div_zero_risk;
    id.residual1_zero_risk = opt_lsv.last_residual1_zero;
    gdiag.iters.push_back(id);
    gdiag.outer_iters = loop + 1;

    if ((loop > 0 && std::abs(residual_pre - residual_cur) / std::abs(residual_cur) < 0.05) ||
        loop == layer.max_iter - 1) {
#ifdef FULL_HESS
      for (const auto& hv : hess_vec) {
        if (!hv.allFinite()) {
          ++gdiag.hess_nonfinite_cnt;
        } else if (hv.norm() < 1e-20) {
          ++gdiag.hess_zero_norm_cnt;
        } else {
          for (int d = 0; d < 6; ++d)
            if (std::fabs(hv(d)) < 1e-12) ++gdiag.hess_tiny_comp_cnt;
        }
      }
      for (int i = 0; i < window_size * (window_size - 1) / 2; i++)
        layer.hessians[i] = hess_vec[i];
#endif
      break;
    }
    residual_pre = residual_cur;
  }
  for (int i = 0; i < window_size; i++) {
    layer.pose_vec[i].q = Quaterniond(x_buf[i].R);
    layer.pose_vec[i].t = x_buf[i].p;
  }
  gdiag.downsample_s = dsp_t;
  gdiag.cut_s = cut_t;
  gdiag.recut_s = recut_t;
  gdiag.tras_s = tran_t;
  gdiag.sol_s = sol_t;
  gdiag.total_s = ros::Time::now().toSec() - t_all;
  printf("Downsample: %.3f, Cut: %.3f, Recut: %.3f, Tras: %.3f, Sol: %.3f, Total: %.3f\n",
         dsp_t, cut_t, recut_t, tran_t, sol_t, gdiag.total_s);
  fflush(stdout);
}

void distribute_thread(LAYER& layer, LAYER& next_layer) {
  double t0 = ros::Time::now().toSec();
  if (layer.layer_num != 1) {
    // [MEM] Precompute exact reader count per frame j across all windows in this layer
    std::fill(layer.pcds_ref_rem.begin(), layer.pcds_ref_rem.end(), 0);
    int n_full = (layer.thread_num - 1) * layer.part_length + layer.left_gap_num;
    for (int w = 0; w < n_full; ++w)
      for (int j = w * GAP; j < w * GAP + WIN_SIZE; ++j)
        layer.pcds_ref_rem[j]++;
    if (layer.tail > 0) {
      int w = n_full;
      for (int j = w * GAP; j < w * GAP + layer.last_win_size; ++j)
        layer.pcds_ref_rem[j]++;
    }
  }
  int& thread_num = layer.thread_num;
  for (int i = 0; i < thread_num; i++)
    if (i < thread_num - 1)
      layer.mthreads[i] = new thread(parallel_comp, ref(layer), i, ref(next_layer));
    else
      layer.mthreads[i] = new thread(parallel_tail, ref(layer), i, ref(next_layer));

  for (int i = 0; i < thread_num; i++) {
    layer.mthreads[i]->join();
    delete layer.mthreads[i];
  }
  layer.layer_runtime_s = ros::Time::now().toSec() - t0;
}

class HBA {
 public:
  int thread_num, total_layer_num;
  std::vector<LAYER> layers;
  std::string data_path;

  HBA(int total_layer_num_, std::string data_path_, int thread_num_,
      const std::vector<mypcl::pose>& init_poses,
      bool use_bin_manifest,
      const std::vector<std::string>* scan_paths) {
    total_layer_num = total_layer_num_;
    thread_num = thread_num_;
    data_path = data_path_;

    layers.resize(total_layer_num);
    for (int i = 0; i < total_layer_num; i++) {
      layers[i].layer_num = i + 1;
      layers[i].thread_num = thread_num;
    }
    layers[0].data_path = data_path;
    layers[0].use_bin_manifest = use_bin_manifest;
    layers[0].scan_paths = scan_paths;
    layers[0].pose_vec = init_poses;
    layers[0].init_parameter();
    layers[0].init_storage(total_layer_num);

    for (int i = 1; i < total_layer_num; i++) {
      int pose_size_ = (layers[i - 1].thread_num - 1) * layers[i - 1].part_length;
      pose_size_ += layers[i - 1].tail == 0 ? layers[i - 1].left_gap_num
                                            : (layers[i - 1].left_gap_num + 1);
      layers[i].init_parameter(pose_size_);
      layers[i].init_storage(total_layer_num);
      layers[i].data_path = layers[i - 1].data_path + "process1/";
    }
    printf("HBA init done!\n");
    fflush(stdout);
  }

  void update_next_layer_state(int cur_layer_num) {
    for (int i = 0; i < layers[cur_layer_num].thread_num; i++)
      if (i < layers[cur_layer_num].thread_num - 1)
        for (int j = 0; j < layers[cur_layer_num].part_length; j++) {
          int index = (i * layers[cur_layer_num].part_length + j) * GAP;
          layers[cur_layer_num + 1].pose_vec[i * layers[cur_layer_num].part_length + j] =
              layers[cur_layer_num].pose_vec[index];
        }
      else
        for (int j = 0; j < layers[cur_layer_num].j_upper; j++) {
          int index = (i * layers[cur_layer_num].part_length + j) * GAP;
          layers[cur_layer_num + 1].pose_vec[i * layers[cur_layer_num].part_length + j] =
              layers[cur_layer_num].pose_vec[index];
        }
  }

  std::vector<mypcl::pose> pose_graph_optimization(PgoDiag& pdiag) {
    double t0 = ros::Time::now().toSec();
    std::vector<mypcl::pose> upper_pose, init_pose;
    upper_pose = layers[total_layer_num - 1].pose_vec;
    init_pose = layers[0].pose_vec;
    std::vector<VEC(6)> upper_cov, init_cov;
    upper_cov = layers[total_layer_num - 1].hessians;
    init_cov = layers[0].hessians;

    int cnt = 0;
    gtsam::Values initial;
    gtsam::NonlinearFactorGraph graph;
    gtsam::Vector Vector6(6);
    Vector6 << 1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8;
    gtsam::noiseModel::Diagonal::shared_ptr priorModel =
        gtsam::noiseModel::Diagonal::Variances(Vector6);
    initial.insert(0, gtsam::Pose3(gtsam::Rot3(init_pose[0].q.toRotationMatrix()),
                                   gtsam::Point3(init_pose[0].t)));
    graph.add(gtsam::PriorFactor<gtsam::Pose3>(
        0,
        gtsam::Pose3(gtsam::Rot3(init_pose[0].q.toRotationMatrix()),
                     gtsam::Point3(init_pose[0].t)),
        priorModel));
    pdiag.prior_factors = 1;

    for (uint i = 0; i < init_pose.size(); i++) {
      if (i > 0)
        initial.insert(i, gtsam::Pose3(gtsam::Rot3(init_pose[i].q.toRotationMatrix()),
                                       gtsam::Point3(init_pose[i].t)));

      if (i % GAP == 0 && static_cast<size_t>(cnt) < init_cov.size())
        for (int j = 0; j < WIN_SIZE - 1; j++)
          for (int k = j + 1; k < WIN_SIZE; k++) {
            if (i + j + 1 >= init_pose.size() || i + k >= init_pose.size()) break;

            cnt++;
            pdiag.layer0_total_pairs++;
            if (!init_cov[cnt - 1].allFinite() || init_cov[cnt - 1].norm() < 1e-20) {
              if (!init_cov[cnt - 1].allFinite())
                pdiag.layer0_nonfinite_var++;
              else
                pdiag.layer0_skipped_zero_norm++;
              continue;
            }

            bool bad = false;
            for (int d = 0; d < 6; ++d) {
              if (std::fabs(init_cov[cnt - 1](d)) < 1e-12) pdiag.layer0_tiny_cov_comp++;
              double var = std::fabs(1.0 / init_cov[cnt - 1](d));
              if (!std::isfinite(var)) bad = true;
            }
            if (bad) {
              pdiag.layer0_nonfinite_var++;
              continue;
            }

            Eigen::Vector3d t_ab = init_pose[i + j].t;
            Eigen::Matrix3d R_ab = init_pose[i + j].q.toRotationMatrix();
            t_ab = R_ab.transpose() * (init_pose[i + k].t - t_ab);
            R_ab = R_ab.transpose() * init_pose[i + k].q.toRotationMatrix();
            gtsam::Rot3 R_sam(R_ab);
            gtsam::Point3 t_sam(t_ab);

            Vector6 << fabs(1.0 / init_cov[cnt - 1](0)), fabs(1.0 / init_cov[cnt - 1](1)),
                fabs(1.0 / init_cov[cnt - 1](2)), fabs(1.0 / init_cov[cnt - 1](3)),
                fabs(1.0 / init_cov[cnt - 1](4)), fabs(1.0 / init_cov[cnt - 1](5));
            for (int d = 0; d < 6; ++d) {
              pdiag.pgo_min_var = std::min(pdiag.pgo_min_var, Vector6(d));
              pdiag.pgo_max_var = std::max(pdiag.pgo_max_var, Vector6(d));
            }
            gtsam::noiseModel::Diagonal::shared_ptr odometryNoise =
                gtsam::noiseModel::Diagonal::Variances(Vector6);
            gtsam::NonlinearFactor::shared_ptr factor(new gtsam::BetweenFactor<gtsam::Pose3>(
                i + j, i + k, gtsam::Pose3(R_sam, t_sam), odometryNoise));
            graph.push_back(factor);
            pdiag.layer0_factors_added++;
          }
    }

    int pose_size = static_cast<int>(upper_pose.size());
    cnt = 0;
    for (int i = 0; i < pose_size - 1; i++)
      for (int j = i + 1; j < pose_size; j++) {
        cnt++;
        pdiag.upper_total_pairs++;
        if (!upper_cov[cnt - 1].allFinite() || upper_cov[cnt - 1].norm() < 1e-20) {
          if (!upper_cov[cnt - 1].allFinite())
            pdiag.upper_nonfinite_var++;
          else
            pdiag.upper_skipped_zero_norm++;
          continue;
        }

        bool bad = false;
        for (int d = 0; d < 6; ++d) {
          if (std::fabs(upper_cov[cnt - 1](d)) < 1e-12) pdiag.upper_tiny_cov_comp++;
          double var = std::fabs(1.0 / upper_cov[cnt - 1](d));
          if (!std::isfinite(var)) bad = true;
        }
        if (bad) {
          pdiag.upper_nonfinite_var++;
          continue;
        }

        Eigen::Vector3d t_ab = upper_pose[i].t;
        Eigen::Matrix3d R_ab = upper_pose[i].q.toRotationMatrix();
        t_ab = R_ab.transpose() * (upper_pose[j].t - t_ab);
        R_ab = R_ab.transpose() * upper_pose[j].q.toRotationMatrix();
        gtsam::Rot3 R_sam(R_ab);
        gtsam::Point3 t_sam(t_ab);

        Vector6 << fabs(1.0 / upper_cov[cnt - 1](0)), fabs(1.0 / upper_cov[cnt - 1](1)),
            fabs(1.0 / upper_cov[cnt - 1](2)), fabs(1.0 / upper_cov[cnt - 1](3)),
            fabs(1.0 / upper_cov[cnt - 1](4)), fabs(1.0 / upper_cov[cnt - 1](5));
        for (int d = 0; d < 6; ++d) {
          pdiag.pgo_min_var = std::min(pdiag.pgo_min_var, Vector6(d));
          pdiag.pgo_max_var = std::max(pdiag.pgo_max_var, Vector6(d));
        }
        gtsam::noiseModel::Diagonal::shared_ptr odometryNoise =
            gtsam::noiseModel::Diagonal::Variances(Vector6);
        int step_mult = static_cast<int>(std::pow(GAP, total_layer_num - 1));
        gtsam::NonlinearFactor::shared_ptr factor(new gtsam::BetweenFactor<gtsam::Pose3>(
            i * step_mult, j * step_mult, gtsam::Pose3(R_sam, t_sam), odometryNoise));
        graph.push_back(factor);
        pdiag.upper_factors_added++;
      }

    try {
      gtsam::ISAM2Params parameters;
      parameters.relinearizeThreshold = 0.01;
      parameters.relinearizeSkip = 1;
      gtsam::ISAM2 isam(parameters);
      isam.update(graph, initial);
      isam.update();
      gtsam::Values results = isam.calculateEstimate();
      pdiag.vertex_size = results.size();
      cout << "vertex size " << results.size() << endl;
      for (uint i = 0; i < results.size(); i++) {
        gtsam::Pose3 pose = results.at(i).cast<gtsam::Pose3>();
        assign_qt(init_pose[i].q, init_pose[i].t,
                  Eigen::Quaterniond(pose.rotation().matrix()), pose.translation());
      }
    } catch (const std::exception& e) {
      pdiag.pgo_ok = false;
      pdiag.pgo_error = e.what();
      std::cerr << "[hba_cli] PGO exception: " << e.what() << "\n";
    }
    pdiag.pgo_runtime_s = ros::Time::now().toSec() - t0;
    printf("pgo complete (%.3fs, l0=%zu, upper=%zu, ok=%d)\n",
           pdiag.pgo_runtime_s, pdiag.layer0_factors_added, pdiag.upper_factors_added,
           pdiag.pgo_ok ? 1 : 0);
    fflush(stdout);
    return init_pose;
  }
};

// ===========================================================================
// [IO] Safe pose writers (never overwrite input pose file)
// ===========================================================================
static void write_pose_json_local(const std::vector<mypcl::pose>& poses_in,
                                  const std::string& out_path) {
  std::ofstream ofs(out_path, std::ofstream::trunc);
  if (!ofs.is_open()) throw std::runtime_error("Cannot write " + out_path);
  Eigen::Quaterniond q0 = poses_in[0].q;
  Eigen::Vector3d t0 = poses_in[0].t;
  ofs << std::setprecision(10);
  for (size_t i = 0; i < poses_in.size(); ++i) {
    Eigen::Vector3d ti = q0.inverse() * (poses_in[i].t - t0);
    Eigen::Quaterniond qi = q0.inverse() * poses_in[i].q;
    ofs << ti(0) << " " << ti(1) << " " << ti(2) << " "
        << qi.w() << " " << qi.x() << " " << qi.y() << " " << qi.z();
    if (i + 1 < poses_in.size()) ofs << "\n";
  }
}

static void write_poses_world_xyzw(const std::vector<mypcl::pose>& poses_world,
                                   const std::string& out_path) {
  std::ofstream ofs(out_path, std::ofstream::trunc);
  if (!ofs.is_open()) throw std::runtime_error("Cannot write " + out_path);
  ofs << std::setprecision(12);
  for (size_t i = 0; i < poses_world.size(); ++i) {
    const auto& p = poses_world[i];
    ofs << p.t(0) << " " << p.t(1) << " " << p.t(2) << " "
        << p.q.x() << " " << p.q.y() << " " << p.q.z() << " " << p.q.w();
    if (i + 1 < poses_world.size()) ofs << "\n";
  }
}

static std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else out += c;
  }
  return out;
}

static double safe_json_double(double v) {
  return std::isfinite(v) ? v : 0.0;
}

static int run_parity_check(const std::string& bin_path, const std::string& tmp_pcd) {
  pcl::PointCloud<PointType>::Ptr pc_bin(new pcl::PointCloud<PointType>);
  size_t raw_cnt = 0, nonfinite_cnt = 0;
  if (!load_kitti_bin(bin_path, pc_bin, &raw_cnt, &nonfinite_cnt)) return 1;
  pcl::io::savePCDFileBinary(tmp_pcd, *pc_bin);

  pcl::PointCloud<PointType>::Ptr pc_pcd(new pcl::PointCloud<PointType>);
  pcl::io::loadPCDFile(tmp_pcd, *pc_pcd);

  double max_abs_diff = 0.0;
  if (pc_bin->size() == pc_pcd->size()) {
    for (size_t i = 0; i < pc_bin->size(); ++i) {
      max_abs_diff = std::max(max_abs_diff, static_cast<double>(std::fabs(pc_bin->points[i].x - pc_pcd->points[i].x)));
      max_abs_diff = std::max(max_abs_diff, static_cast<double>(std::fabs(pc_bin->points[i].y - pc_pcd->points[i].y)));
      max_abs_diff = std::max(max_abs_diff, static_cast<double>(std::fabs(pc_bin->points[i].z - pc_pcd->points[i].z)));
    }
  } else {
    max_abs_diff = -1.0;
  }
  // Check downsample_voxel parity too
  pcl::PointCloud<PointType> ds_bin = *pc_bin;
  pcl::PointCloud<PointType> ds_pcd = *pc_pcd;
  downsample_voxel(ds_bin, 0.1);
  downsample_voxel(ds_pcd, 0.1);
  printf("PARITY bin=%s raw=%zu nonfinite=%zu n_bin=%zu n_pcd=%zu max_abs_diff=%.9g ds_bin=%zu ds_pcd=%zu\n",
         bin_path.c_str(), raw_cnt, nonfinite_cnt, pc_bin->size(), pc_pcd->size(),
         max_abs_diff, ds_bin.size(), ds_pcd.size());
  return (pc_bin->size() == pc_pcd->size() && max_abs_diff == 0.0 && ds_bin.size() == ds_pcd.size()) ? 0 : 2;
}

int main(int argc, char** argv) {
  std::string manifest_path;
  std::string data_path;
  std::string out_dir;
  std::string raw_out_dir;
  std::string out_meta;
  std::string parity_bin;
  std::string parity_tmp_pcd = "/tmp/hba_parity_check.pcd";
  int total_layer_num = 3;
  int thread_num = 16;
  bool use_pcd_mode = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
    else if (arg == "--data-path" && i + 1 < argc) data_path = argv[++i];
    else if (arg == "--mode" && i + 1 < argc) use_pcd_mode = (std::string(argv[++i]) == "pcd");
    else if (arg == "--pcd-fill-num" && i + 1 < argc) pcd_name_fill_num = std::stoi(argv[++i]);
    else if (arg == "--total-layer-num" && i + 1 < argc) total_layer_num = std::stoi(argv[++i]);
    else if (arg == "--thread-num" && i + 1 < argc) thread_num = std::stoi(argv[++i]);
    else if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    else if (arg == "--raw-out-dir" && i + 1 < argc) raw_out_dir = argv[++i];
    else if (arg == "--out-meta" && i + 1 < argc) out_meta = argv[++i];
    else if (arg == "--parity-check" && i + 1 < argc) parity_bin = argv[++i];
    else if (arg == "--parity-tmp-pcd" && i + 1 < argc) parity_tmp_pcd = argv[++i];
    else {
      std::cerr << "[hba_cli] Unknown argument: " << arg << "\n";
      return 1;
    }
  }

  if (!parity_bin.empty()) {
    return run_parity_check(parity_bin, parity_tmp_pcd);
  }

  if ((manifest_path.empty() && data_path.empty()) || out_dir.empty()) {
    std::cerr << "Usage: hba_cli (--manifest PATH | --data-path DIR --mode pcd) "
                 "--out-dir DIR [--raw-out-dir DIR] [--out-meta diag.json] "
                 "[--total-layer-num 3] [--thread-num 16] [--pcd-fill-num 5]\n";
    return 1;
  }
  if (raw_out_dir.empty()) raw_out_dir = out_dir;
  if (out_meta.empty()) out_meta = out_dir + "/diag.json";
  fs::create_directories(out_dir);
  fs::create_directories(raw_out_dir);

  thd_num = std::max(1, thread_num);
  double t_total_start = ros::Time::now().toSec();

  std::vector<std::string> scan_paths;
  std::vector<mypcl::pose> init_poses;
  bool use_bin_manifest = !use_pcd_mode && !manifest_path.empty();
  if (use_bin_manifest) {
    if (!load_manifest(manifest_path, scan_paths, init_poses)) return 1;
  } else {
    if (!data_path.empty() && data_path.back() != '/') data_path.push_back('/');
    if (!read_pose_safe(data_path + "pose.json", init_poses)) return 1;
  }

  printf("[hba_cli] Loaded %zu poses (mode=%s, total_layer_num=%d, thread_num=%d)\n",
         init_poses.size(), use_bin_manifest ? "bin_manifest" : "pcd", total_layer_num, thd_num);
  fflush(stdout);

  // Save initial frame-0 world transform T_world_init0 to restore world frame
  const Eigen::Quaterniond q_init0 = init_poses[0].q.normalized();
  const Eigen::Vector3d t_init0 = init_poses[0].t;

  HBA hba(total_layer_num, data_path, thd_num, init_poses, use_bin_manifest, &scan_paths);
  for (int i = 0; i < total_layer_num - 1; i++) {
    printf("---------------------\n[hba_cli] Running layer %d -> %d (rss=%.1f MiB)\n",
           i + 1, i + 2, get_current_rss_kib() / 1024.0);
    fflush(stdout);
    distribute_thread(hba.layers[i], hba.layers[i + 1]);
    hba.update_next_layer_state(i);
    // [MEM] Release dead point clouds from layer i immediately
    std::vector<pcl::PointCloud<PointType>::Ptr>().swap(hba.layers[i].pcds);
    malloc_trim(0);
    printf("[hba_cli] Layer %d done in %.2fs (rss=%.1f MiB, peak_rss=%.1f MiB)\n",
           i + 1, hba.layers[i].layer_runtime_s, get_current_rss_kib() / 1024.0,
           get_peak_rss_kib() / 1024.0);
    fflush(stdout);
  }

  GlobalDiag gdiag;
  printf("---------------------\n[hba_cli] Running global_ba on layer %d (rss=%.1f MiB)\n",
         total_layer_num, get_current_rss_kib() / 1024.0);
  fflush(stdout);
  global_ba(hba.layers[total_layer_num - 1], gdiag);

  PgoDiag pdiag;
  std::vector<mypcl::pose> opt_poses_hba = hba.pose_graph_optimization(pdiag);

  // Official write_pose writes frame-0 local coordinates (q0^-1 (t - t0), q0^-1 q)
  write_pose_json_local(opt_poses_hba, raw_out_dir + "/pose.json");

  // Restore original GLIM64 frame-0 world convention: T_world_opt = T_world_init0 * T_hba_local
  std::vector<mypcl::pose> poses_world(opt_poses_hba.size());
  size_t nan_inf_pose_cnt = 0;
  size_t non_ortho_cnt = 0;
  size_t bad_det_cnt = 0;
  double max_corr_t_m = 0.0;
  double max_corr_r_deg = 0.0;
  const Eigen::Quaterniond q_opt0 = opt_poses_hba[0].q.normalized();
  const Eigen::Vector3d t_opt0 = opt_poses_hba[0].t;
  for (size_t i = 0; i < opt_poses_hba.size(); ++i) {
    Eigen::Vector3d t_loc = q_opt0.inverse() * (opt_poses_hba[i].t - t_opt0);
    Eigen::Quaterniond q_loc = q_opt0.inverse() * opt_poses_hba[i].q;
    Eigen::Vector3d t_w = q_init0 * t_loc + t_init0;
    Eigen::Quaterniond q_w = (q_init0 * q_loc).normalized();
    poses_world[i] = mypcl::pose(q_w, t_w);
    if (!t_w.allFinite() || !std::isfinite(q_w.w()) || !std::isfinite(q_w.x()) ||
        !std::isfinite(q_w.y()) || !std::isfinite(q_w.z())) {
      ++nan_inf_pose_cnt;
    } else {
      Eigen::Matrix3d R = q_w.toRotationMatrix();
      double ortho_err = (R.transpose() * R - Eigen::Matrix3d::Identity()).norm();
      if (ortho_err > 1e-6) ++non_ortho_cnt;
      if (std::fabs(R.determinant() - 1.0) > 1e-6) ++bad_det_cnt;
      double dt = (t_w - init_poses[i].t).norm();
      Eigen::Quaterniond dq = init_poses[i].q.normalized().inverse() * q_w;
      double angle_rad = 2.0 * std::atan2(dq.vec().norm(), std::fabs(dq.w()));
      max_corr_t_m = std::max(max_corr_t_m, dt);
      max_corr_r_deg = std::max(max_corr_r_deg, angle_rad * 180.0 / M_PI);
    }
  }
  write_poses_world_xyzw(poses_world, out_dir + "/poses_world.txt");

  double total_runtime_s = ros::Time::now().toSec() - t_total_start;
  size_t peak_rss_kib = get_peak_rss_kib();

  // Emit diag.json
  std::ofstream jfs(out_meta, std::ofstream::trunc);
  jfs << std::setprecision(10);
  jfs << "{\n";
  jfs << "  \"mode\": \"" << (use_bin_manifest ? "bin_manifest" : "pcd") << "\",\n";
  jfs << "  \"n_poses\": " << init_poses.size() << ",\n";
  jfs << "  \"total_layer_num\": " << total_layer_num << ",\n";
  jfs << "  \"requested_thread_num\": " << thread_num << ",\n";
  jfs << "  \"constants\": {\n";
  jfs << "    \"WIN_SIZE\": " << WIN_SIZE << ", \"GAP\": " << GAP
      << ", \"layer_limit\": " << layer_limit << ", \"MIN_PT\": " << MIN_PT
      << ", \"downsample_size\": 0.1, \"voxel_size\": 4.0"
      << ", \"local_eigen_ratio\": 0.1, \"global_eigen_ratio\": 0.2"
      << ", \"reject_ratio\": 0.05, \"max_iter\": 10"
      << ", \"keyframe_downsample_size\": 0.05, \"FULL_HESS\": true, \"ENABLE_FILTER\": false\n";
  jfs << "  },\n";
  jfs << "  \"total_runtime_s\": " << total_runtime_s << ",\n";
  jfs << "  \"peak_rss_kib\": " << peak_rss_kib << ",\n";
  jfs << "  \"peak_rss_mib\": " << (peak_rss_kib / 1024.0) << ",\n";
  jfs << "  \"validity\": {\n";
  jfs << "    \"nan_inf_pose_cnt\": " << nan_inf_pose_cnt << ",\n";
  jfs << "    \"non_ortho_cnt\": " << non_ortho_cnt << ",\n";
  jfs << "    \"bad_det_cnt\": " << bad_det_cnt << ",\n";
  jfs << "    \"max_corr_t_m\": " << safe_json_double(max_corr_t_m) << ",\n";
  jfs << "    \"max_corr_r_deg\": " << safe_json_double(max_corr_r_deg) << "\n";
  jfs << "  },\n";
  jfs << "  \"layers\": [\n";
  for (int li = 0; li < total_layer_num - 1; ++li) {
    const auto& L = hba.layers[li];
    int n_wins = static_cast<int>(L.win_diags.size());
    int n_full = 0, n_tail = 0, sum_outer = 0, sum_inner = 0;
    size_t sum_pv_init = 0, sum_pv_final = 0, min_pv_final = std::numeric_limits<size_t>::max();
    size_t sum_rej = 0;
    int empty_vox = 0, ldlt_fail = 0, eig_risk = 0, num_all_zero = 0, res1_zero = 0;
    int h_nf = 0, h_zn = 0, h_tc = 0;
    for (const auto& wd : L.win_diags) {
      if (wd.is_tail) ++n_tail; else ++n_full;
      sum_outer += wd.outer_iters;
      sum_inner += wd.inner_iters_sum;
      sum_pv_init += wd.plane_voxels_init;
      sum_pv_final += wd.plane_voxels_final;
      min_pv_final = std::min(min_pv_final, wd.plane_voxels_final);
      sum_rej += wd.rejected_voxels_last;
      empty_vox += wd.empty_voxel_iters;
      ldlt_fail += wd.ldlt_non_success;
      eig_risk += wd.eig_div_zero_risk;
      num_all_zero += wd.num_all_zero_risk;
      res1_zero += wd.residual1_zero_risk;
      h_nf += wd.hess_nonfinite_cnt;
      h_zn += wd.hess_zero_norm_cnt;
      h_tc += wd.hess_tiny_comp_cnt;
    }
    if (n_wins == 0) min_pv_final = 0;
    jfs << "    {\n";
    jfs << "      \"layer_num\": " << L.layer_num << ", \"thread_num\": " << L.thread_num
        << ", \"pose_size\": " << L.pose_size << ", \"part_length\": " << L.part_length
        << ", \"gap_num\": " << L.gap_num << ", \"left_gap_num\": " << L.left_gap_num
        << ", \"tail\": " << L.tail << ", \"last_win_size\": " << L.last_win_size
        << ", \"next_pose_size\": " << hba.layers[li + 1].pose_size
        << ", \"hessian_size\": " << L.hessians.size()
        << ", \"n_windows\": " << n_wins << ", \"n_full_windows\": " << n_full
        << ", \"n_tail_windows\": " << n_tail
        << ", \"outer_iters_mean\": " << (n_wins ? double(sum_outer) / n_wins : 0.0)
        << ", \"inner_iters_sum\": " << sum_inner
        << ", \"plane_voxels_init_mean\": " << (n_wins ? double(sum_pv_init) / n_wins : 0.0)
        << ", \"plane_voxels_final_mean\": " << (n_wins ? double(sum_pv_final) / n_wins : 0.0)
        << ", \"plane_voxels_final_min\": " << min_pv_final
        << ", \"rejected_voxels_last_mean\": " << (n_wins ? double(sum_rej) / n_wins : 0.0)
        << ", \"empty_voxel_iters\": " << empty_vox
        << ", \"ldlt_non_success\": " << ldlt_fail
        << ", \"eig_div_zero_risk\": " << eig_risk
        << ", \"num_all_zero_risk\": " << num_all_zero
        << ", \"residual1_zero_risk\": " << res1_zero
        << ", \"hess_nonfinite_cnt\": " << h_nf
        << ", \"hess_zero_norm_cnt\": " << h_zn
        << ", \"hess_tiny_comp_cnt\": " << h_tc
        << ", \"runtime_s\": " << L.layer_runtime_s << "\n";
    jfs << "    }" << (li + 1 < total_layer_num - 1 ? "," : "") << "\n";
  }
  jfs << "  ],\n";
  jfs << "  \"global_ba\": {\n";
  jfs << "    \"window_size\": " << gdiag.window_size << ", \"jac_leng\": " << gdiag.jac_leng
      << ", \"outer_iters\": " << gdiag.outer_iters
      << ", \"hessian_size\": " << hba.layers[total_layer_num - 1].hessians.size()
      << ", \"empty_voxel_iters\": " << gdiag.empty_voxel_iters
      << ", \"num_all_zero_risk\": " << gdiag.num_all_zero_risk
      << ", \"hess_nonfinite_cnt\": " << gdiag.hess_nonfinite_cnt
      << ", \"hess_zero_norm_cnt\": " << gdiag.hess_zero_norm_cnt
      << ", \"hess_tiny_comp_cnt\": " << gdiag.hess_tiny_comp_cnt
      << ", \"downsample_s\": " << gdiag.downsample_s
      << ", \"cut_s\": " << gdiag.cut_s
      << ", \"recut_s\": " << gdiag.recut_s
      << ", \"tras_s\": " << gdiag.tras_s
      << ", \"sol_s\": " << gdiag.sol_s
      << ", \"total_s\": " << gdiag.total_s << ",\n";
  jfs << "    \"iters\": [\n";
  for (size_t k = 0; k < gdiag.iters.size(); ++k) {
    const auto& it = gdiag.iters[k];
    jfs << "      {\"loop\": " << it.loop
        << ", \"plane_voxels\": " << it.plane_voxels_before_rej
        << ", \"rejected\": " << it.rejected_voxels
        << ", \"inner_iters\": " << it.inner_iters
        << ", \"residual_pre\": " << safe_json_double(it.residual_pre)
        << ", \"residual_cur\": " << safe_json_double(it.residual_cur)
        << ", \"rel_change\": " << safe_json_double(it.rel_change)
        << ", \"ldlt_non_success\": " << it.ldlt_non_success
        << ", \"eig_div_zero_risk\": " << it.eig_div_zero_risk
        << ", \"residual1_zero_risk\": " << it.residual1_zero_risk << "}"
        << (k + 1 < gdiag.iters.size() ? "," : "") << "\n";
  }
  jfs << "    ]\n";
  jfs << "  },\n";
  jfs << "  \"pgo\": {\n";
  jfs << "    \"pgo_ok\": " << (pdiag.pgo_ok ? "true" : "false")
      << ", \"pgo_error\": \"" << json_escape(pdiag.pgo_error) << "\""
      << ", \"vertex_size\": " << pdiag.vertex_size
      << ", \"prior_factors\": " << pdiag.prior_factors
      << ", \"layer0_total_pairs\": " << pdiag.layer0_total_pairs
      << ", \"layer0_factors_added\": " << pdiag.layer0_factors_added
      << ", \"layer0_skipped_zero_norm\": " << pdiag.layer0_skipped_zero_norm
      << ", \"layer0_nonfinite_var\": " << pdiag.layer0_nonfinite_var
      << ", \"layer0_tiny_cov_comp\": " << pdiag.layer0_tiny_cov_comp
      << ", \"upper_total_pairs\": " << pdiag.upper_total_pairs
      << ", \"upper_factors_added\": " << pdiag.upper_factors_added
      << ", \"upper_skipped_zero_norm\": " << pdiag.upper_skipped_zero_norm
      << ", \"upper_nonfinite_var\": " << pdiag.upper_nonfinite_var
      << ", \"upper_tiny_cov_comp\": " << pdiag.upper_tiny_cov_comp
      << ", \"pgo_min_var\": " << safe_json_double(std::isfinite(pdiag.pgo_min_var) ? pdiag.pgo_min_var : 0.0)
      << ", \"pgo_max_var\": " << safe_json_double(pdiag.pgo_max_var)
      << ", \"pgo_runtime_s\": " << pdiag.pgo_runtime_s << "\n";
  jfs << "  }\n";
  jfs << "}\n";
  jfs.close();

  printf("iteration complete (total=%.2fs, peak_rss=%.1f MiB, nan_inf=%zu, max_dt=%.4fm, max_dr=%.4fdeg)\n",
         total_runtime_s, peak_rss_kib / 1024.0, nan_inf_pose_cnt, max_corr_t_m, max_corr_r_deg);
  if (!pdiag.pgo_ok || nan_inf_pose_cnt > 0) return 3;
  return 0;
}
