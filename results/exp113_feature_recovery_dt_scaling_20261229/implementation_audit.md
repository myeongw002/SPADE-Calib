# SPADE-EXP-113 구현 및 무결성 감사 보고서 (Implementation Audit)

- 작성일: 2026-12-29
- 저장소: `/home/myungw00/PROJECT/SPADE-Calib` (브랜치 `feat/cmsc-multiscale-07`, 기준 커밋 `08c98e6`)
- 출력 디렉터리: `results/exp113_feature_recovery_dt_scaling_20261229/`
- 캐시 디렉터리(저장소 외부, Git 제외): `/home/myungw00/.gemini/antigravity/brain/56005a5d-bfd3-4c27-a743-c8738eb46310/scratch/exp113_cache/`

---

## 1. Phase 0 — PyCOLMAP DB 및 Sparse Model 일관성 검증

- **[코드에서 확인된 사실]** KITTI 00~10 전체 11개 시퀀스의 `/home/myungw00/PROJECT/pycolmap/output_kitti{00..10}_ov5/{database.db, sparse/0/{cameras,images,points3D}.bin}`가 모두 존재함을 확인하고 SQLite를 `mode=ro` (read-only)로 열었다.
- **[코드에서 확인된 사실]** 기존 유틸 `read_colmap_images_with_2d`는 `point3D_id == -1`인 2D 관측을 제거하여 `database.db`의 `keypoint_idx`와 인덱스가 어긋난다. 이에 Agent A(`scripts/experiments/exp113_agent_a_colmap_db.py`)에서는 모든 `n_pts2d` 행을 보존하는 raw `images.bin` 파서를 별도로 구현해 이미지명 기반 매핑을 수행했다.
- **[실험에서 측정된 결과]** 11개 시퀀스 전체 등록 이미지 `23,174 / 23,201`장(Seq 01만 `1,074 / 1,101` 등록, 나머지 10개는 100% 등록)에서 `database.db` keypoint와 `images.bin` point2D 간 픽셀 좌표 오차 최댓값 **`max_abs_diff_px = 0.0`**, `points3D.bin` 역참조 불일치 **`0`건**, `model_consistent = True`를 확인했다.
- **[코드에서 확인된 사실]** 카메라 모델은 전 시퀀스 `PINHOLE`(camera_id 1개, KITTI rectified Camera2)이다.

## 2. 평면 좌표계 및 PGO Pose 정책 감사

- **[코드에서 확인된 사실]** `exp106_cache/planes_seq_{seq}.npz`와 `exp110_cache/patch_hull_seq_{seq}_E2_PGO_WIN.npz`의 `E2_PGO_WIN` 평면 및 2D convex hull(`U_w`, `n_phys_w`, `hull_uv`)은 anchor 프레임이 아닌 **WORLD 좌표계**에 저장되어 있음을 확인했다(`exp113_common.py`, `planes_frame="world"`).
- **[코드에서 확인된 사실]** `exp106_cache/pgo_seq_{seq}.npz`의 `frame_ids`는 **stride-2 짝수 프레임(`0, 2, 4, ...`)**만 포함한다.
- **[코드에서 확인된 사실]** 실험 규칙("근거 없이 GLIM pose와 BALM2/PGO pose를 혼합하지 않는다")을 엄격히 준수하여 `pose_policy = "pgo_only_no_glim_fallback"`을 적용했다. 홀수 프레임은 `pose_source = "missing"`으로 태그하고 교점 계산에서 제외했다.
- **[실험에서 측정된 결과]** 이 엄격한 정책 때문에 `T2(G4)` 트랙의 `76.6%`를 차지하는 길이-2 연속 프레임 트랙 중 상당수가 양끝 프레임의 PGO pose를 동시에 갖지 못해 `held-out` 평가 가능 모수가 줄어들었다(표본 `G4` `22,000`개 → 소스 PGO pose 보유 `20,225`개 → 양쪽 프레임 PGO pose + 유효 교점 보유 held-out 평가 `1,865`개). 이는 알고리즘 실패가 아닌 현재 캐시의 stride-2 저장 해상도 한계다.

## 3. EXP-112 `dt_meta` Frame-ID 오류 확인 및 수정

- **[코드에서 확인된 사실]** EXP-112 캐시의 `dt_meta`에는 실제 KITTI 프레임 번호 대신 루프/샘플 인덱스 혼용 위험이 있었다.
- **[코드에서 확인된 사실]** `scripts/experiments/exp113_agent_d_dt_scaling.py`에서는 `reconstruct_legacy_dt_fids(n_total_frames, target)`로 복원한 실제 KITTI 파일명 기반 `fid` (`{fid:06d}.bin`, `{fid:06d}.png`)를 모든 `frame_inventory.csv`, `dt_scaling_per_seq.csv`, `critical_sequence_analysis.csv` 및 `fid_004234` 추적에 직접 기록했다.

## 4. 전체 해석적 야코비안(Exact Total Jacobian) 및 단위 테스트

- **[수학적으로 확인된 성질]** 레이-평면 교점 $P_i^L(X)$는 현재 Extrinsic $X = T_{C,L}$에 의존하므로, 재투영 잔차 $r_{ij}(X) = \pi_K(X A_{ji} P_i^L(X)) - u_j$의 정확한 전체 미분은 다음과 같다.
  $$\frac{dr_{ij}}{d\xi} = \frac{\partial r_{ij}}{\partial \xi} + \frac{\partial r_{ij}}{\partial P_i^L}\frac{\partial P_i^L}{\partial \xi}$$
- **[코드에서 확인된 사실]** Agent B(`exp113_agent_b_plane_geom.py`)와 Agent C(`exp113_agent_c_multiview_info.py`)는 좌섭동 규칙($R' = \exp([\xi_r]_\times)R$, $t' = t + \xi_t$)으로 위 전체 야코비안과 교점 민감도($\partial\lambda/\partial u, \partial v, \partial b, \partial n, \partial\xi_r, \partial\xi_t$)를 구현했다.
- **[실험에서 측정된 결과]** 검증 결과는 다음과 같다.
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_exp113_unit.py -v`: **22 passed in 0.56s** (Section 9.2의 10가지 극한 사례 전체 통과: 동일 프레임 $i=j$, $A_{ji}=I$, 순수 병진/회전, 저시차, 스침각, 법선 부호 반전 불변성, 좌표계 강체 변환 불변성, 스케일 일관성, 좌섭동 규약 + 통계 엔진 + 통합기 테스트).
  - Agent C `--self-test` (25개 무작위 조건, central FD 대비): `max_fd_err_25_random = 2.018e-07` (`< 1e-6` 통과), `i_eq_j_r_err = 5.68e-14`, `i_eq_j_J_total_err = 1.14e-13`, `normal_sign_flip_err = 0.0`, `A_ji_identity_info_norm = 2.48e-26`, Agent B↔C `dlam/dxi` 교차 오차 **`1.776e-15`**.
  - Agent B `--self-test` (`dlam` central FD 대비): `max_abs = 3.242e-08`, `max_rel = 3.046e-09`.
  - 실측 11개 시퀀스 전체에서 `J_total` vs `J_fixed_P` 상대 노름 차이 중앙값 평균은 **`2.918` (p90 평균 `7.578`)**로, 교점 미분항을 생략한 근사 야코비안은 수 배 수준의 오차를 유발함을 실증했다.

## 5. EXP-113C `F24` 솔버 동등성(Parity) 감사

- **[코드에서 확인된 사실]** `exp113_agent_d_dt_scaling.py`는 기존 `eval_p1_ablation_all11.solve_dt_refine_v2`와 동일한 알고리즘(600 pts/frame, 15 px gate, Cauchy `f_scale=3 px`, 2-point Forward FD, `max_nfev=45`, `oob_penalty=True`, `x_scale="jac"`)을 사용하되, 대규모 `FALL` 예산을 메모리 안전하게 처리하기 위해 `os.pread` 기반 디스크 스트리밍 캐시(`StreamingDTFrameCache`)와 SciPy `_dense_difference`와 동일한 Fortran-contiguous(`J_transposed.T`) 메모리 레이아웃을 사용했다.
- **[실험에서 측정된 결과]** 동일 프로세스(`OPENBLAS_NUM_THREADS=1`), 동일 입력(`all11_cache/seq_{seq}_base.npz`) 비교 결과:
  - Seq 01: `max|X_113_stream - X_solve_dt_refine_v2| = 0.000e+00` (`7.115212 cm / 0.283967°` 비트 단위 일치).
  - Seq 04: `max|X_113_stream - X_solve_dt_refine_v2| = 0.000e+00` (`1.521100 cm / 0.358653°` 비트 단위 일치).
- **[실험에서 측정된 결과]** 반면 `task-463`의 신규 프레임 추출본(`fresh_extract`)과 과거 `seq_{seq}_base.npz`를 직접 비교하면:
  - Seq 04 (`shape_diff=0`, `max_dt_diff=6.714e-04`, `max_pts_diff=35.83`): `I1 = 3.119727 cm` vs EXP-112 `3.119715 cm` (`Δ=1.2e-5 cm`), `I2 = 1.734021 cm / 0.361005°` vs EXP-112 `1.521460 cm / 0.358657°` (`Δ=0.2126 cm`, `Δn_dt=0`).
  - Seq 01 (`shape_diff=9`, `max_dt_diff=6.561e-04`): `I1 = 5.975563 cm` vs EXP-112 `5.974892 cm` (`Δ=0.00067 cm`), `I2 = 7.092636 cm / 0.282926°` vs EXP-112 `7.114139 cm / 0.284060°` (`Δ=0.0215 cm`, `Δn_dt=1`).
  - 전 시퀀스 `F24 I1` 평균은 **`3.1606 cm / 0.1573°`**(EXP-112 기준 `3.1606 cm / 0.1572°`와 완벽 일치), `F24 I2` 평균은 **`3.1375 cm / 0.1821°`**(EXP-112 기준 `3.1181 cm / 0.1821°`, 차이 `0.0194 cm`).
- **[원인에 대한 추론]** 동일 입력에서 솔버 행렬 차이가 정확히 `0.0`이므로 알고리즘 차이는 존재하지 않는다. `seq_base.npz` 대비 신규 추출 시 `max_dt_diff ≈ 6.7e-4 px` 및 OpenCV/LiDAR 동률 포인트 정렬(top-600 selection) 차이, 그리고 Seq 04의 알려진 비매끄러운 쌍선형 DT 꺾임점(`optimality ≈ 2790`, `status=3 xtol`)에서의 민감도가 `I2`의 `0.21 cm` 변동을 설명한다.

## 6. 자원, 병렬 실행 및 저장소 위생 감사

- **[실험에서 측정된 결과]** 실행 환경: Ryzen 7 9700X (8C/16T), 30 GiB RAM, NVMe 여유 공간 215+ GiB. 단일 스레드 BLAS(`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB=1`), 전체 worker budget ≤ 4를 준수했다.
  - Part A (11/11): `sum_wall = 753.82s`, `max_wall = 171.36s`, `max_rss = 6,838.1 MiB` (대형 DB Seq 02 로딩).
  - Part B (11/11): `sum_wall = 113.66s`, `max_wall = 13.55s`, `max_rss = 736.0 MiB` (보조 P0–P4 전 시퀀스 감사 167.65s).
  - Part C (11/11): `sum_wall = 922.29s`, `max_wall = 210.23s` (Seq 00), `cold_preprocess_s` 합계 `299.49s`, **`max_rss = 1,252.5 MiB`**. 임시 `dt_maps.bin` 최대 `8.75 GB` (Seq 02) 생성 후 **전 시퀀스 `cleaned=True`** 확인.
- **[코드에서 확인된 사실]** `src/` 무변경, 기존 `results/*` 무변경, PNG/PDF/플로팅 스크립트 없음, 대용량 캐시 저장소 외부 유지, GT는 평가 및 사후 `oracle/gradient bias` 진단에 한정(후보 생성·평면 선택·프레임 선택·하이퍼파라미터 튜닝에 미사용).
- **[코드에서 확인된 사실]** Agent E 통합기(`exp113_agent_e_eval_tests.py`)의 `_emit_info_row`에서 `by_track_group`/`by_plane_group`의 평탄 스키마를 놓친 결함을 발견·수정 후 재실행하여 19개 CSV + 4개 JSON 전체가 빈 테이블 없이 채워짐을 확인했다.
- **[코드에서 확인된 사실]** `scripts/experiments/run_exp113_all.sh`의 스크립트명(`exp113_agent_a_colmap_db.py`), `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, Agent C `--seq 00,...,10`, `--resume` 인자 및 기본 `PYTHON_BIN=.venv/bin/python`을 정비했다.
