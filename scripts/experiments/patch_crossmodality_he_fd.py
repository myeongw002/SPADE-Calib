#!/usr/bin/env python3
"""H1: only replace EdgeHE's incorrect Jacobian with central differences."""
import argparse
import subprocess
from pathlib import Path

def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Unexpected upstream source: {old[:100]!r}")
    return s.replace(old, new, 1)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    a = p.parse_args()
    repo = a.repo.resolve()
    header = "include/NLHECalib.hpp"
    original = subprocess.check_output(
        ["git", "-C", str(repo), "show", "HEAD:" + header], text=True)
    path = repo / header
    s = path.read_text()
    if s != original:
        raise ValueError("NLHECalib.hpp must be unmodified before H1 patch")
    s = replace_once(s,
        """    virtual void computeError() override {
        const VertexSim3 *v = static_cast<VertexSim3 *> (_vertices[0]);
        Eigen::Matrix3d Rab;""",
        """    virtual void computeError() override {
        const VertexSim3 *v = static_cast<VertexSim3 *> (_vertices[0]);
        _error = residualAt(v->estimate());
    }

    // Evaluate the identical residual without mutating the shared vertex.
    Eigen::Vector3d residualAt(const g2o::Vector7& x) const {
        Eigen::Matrix3d Rab;""")
    # Only the first instance belongs to residualAt; the second belongs
    # to the original analytic Jacobian, preserved for diagnostics.
    old = "std::tie(Rab, tab, s) = Sim3Exp<double>(v->estimate().data());"
    if s.count(old) != 2:
        raise ValueError("Unexpected Sim3Exp calls")
    s = s.replace(old, "std::tie(Rab, tab, s) = Sim3Exp<double>(x.data());", 1)
    s = replace_once(s, "_error << _weight * (errRotVec + errTran);",
                     "return _weight * (errRotVec + errTran);")
    s = replace_once(s,
        "        _jacobianOplusXi << _weight * JacobianRotVec, _weight * JacobianTran;  // (3,3) (3,4) -> concat -> (3,7)",
        """        Eigen::Matrix<double, 3, 7> analytic;
        analytic << _weight * JacobianRotVec, _weight * JacobianTran;
        const g2o::Vector7 x = v->estimate();
        Eigen::Matrix<double, 3, 7> numeric, fine;
        for (int j=0; j<7; ++j) {
            // VertexSim3::oplusImpl is additive in these coordinates.
            const double h = 1e-6 * std::max(1.0, std::abs(x[j]));
            g2o::Vector7 xp = x, xm = x;
            xp[j] += h; xm[j] -= h;
            numeric.col(j) = (residualAt(xp) - residualAt(xm))/(2*h);
            if (!_auditPrinted && id() % 100 == 0) {
                xp = x; xm = x;
                xp[j] += h/2; xm[j] -= h/2;
                fine.col(j) = (residualAt(xp) - residualAt(xm))/h;
            }
        }
        // A per-edge audit, once per optimizer instance. No vertex mutation.
        if (!_auditPrinted && id() % 100 == 0) {
            const double denom = std::max(1e-12, numeric.norm());
            #pragma omp critical (he_fd_audit)
            {
                std::cout << "[HE_FD_AUDIT] edge=" << id()
                          << " analytic_norm=" << analytic.norm()
                          << " fd_norm=" << numeric.norm()
                          << " relative_diff=" << (analytic-numeric).norm()/denom
                          << " step_halving_diff=" << (numeric-fine).norm()/denom
                          << std::endl;
            }
            _auditPrinted = true;
        }
        _jacobianOplusXi = numeric;""")
    s = replace_once(s, "    double _weight;\n};",
                     "    double _weight;\n    bool _auditPrinted = false;\n};")
    path.write_text(s)
    subprocess.run(["git", "-C", str(repo), "diff", "--check"], check=True)
    print("H1: EdgeHE central differences in additive 7D coordinates.")
    print("Residual, EdgeRegulation, robust kernels, solvers and runtime config unchanged.")

if __name__ == "__main__":
    main()
