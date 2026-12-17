# KITTI 07 고정 대응점 진단

기존 audit을 실행했던 SPADE-Calib 루트에서 압축을 해제한다. 기존 로컬 Docker 이미지 crossmodality-calib:jammy-multiscale, Python 3.10 이상, numpy, scipy, Docker와 기존 native G2 환경이 필요하다. 원본 경로의 HARD_T 요약, segmented_handeye.json, calib.txt, RAW64 scans, G2의 manifest.json, FrameId.yml, colmap_map.txt, slam_res 및 config/global.yml을 사용한다. 저장소의 기존 파일이나 이미지를 덮어쓰지 않는다. 별도 이미지 crossmodality-calib:fixed07을 빌드한다.

    python3 fixed07/test_fixed.py
    python3 fixed07/audit_fixed.py

G2가 여러 개라면 --base 뒤에 해당 manifest.json이 있는 디렉터리를 지정한다. 재실행 시 --out 뒤에 새 경로를 지정한다. 기존 26개 기준 행과 support, feasibility, loss를 대조하고 GT에서 각 항이 재현되는지 검사한다. 불일치 시 로그는 각 case의 logs/run.log에 남는다.

## 결과

- outputs/ms07_fixed/paired.csv 에 M2와 M3 각각 x0와 6축 양방향 4단계의 49개 평가가 기록된다. 접미사 _1, _2, _4, _8은 0.05 m 또는 0.1도를 나누는 수다. 회전은 왼쪽에서 곱하며 이동은 유지한다.
- dyn은 기존 재매칭, fix는 각 모델의 GT에서 유효했던 관측으로 계산한다. CA는 카메라 지도점과 LiDAR 최근접점 및 평면을 유지한다. CBA는 LiDAR 점, 상대 자세와 타깃 픽셀을 유지한다. HE는 GT에서 채택된 모션 쌍을 유지한다. 각 모델의 표본은 서로 다를 수 있다.
- loss는 원래 가중치로 계산한 CA와 CBA의 합이다. HE는 제약값이다. feasible은 기존 동적 평가에만 해당한다. 고정 평가에서는 시야 및 잔차 임계값을 다시 적용하지 않는다. outside와 behind는 타깃 화면 밖 및 깊이 0 이하 개수다. ca_over, cba_over는 각 임계값 이상 개수다. 뒤쪽 투영, 화면 이탈, 큰 잔차가 있는 경우 해당 점의 해석에 유의한다. 깊이가 0에 매우 가까우면 중단한다.
- delta는 해당 모드 x0 대비 변화량이다. selection_delta는 동적 변화량에서 고정 변화량을 뺀 값으로 재매칭, 가시성, 임계값, 평면 재선택 등의 영향이 섞인다.
- slopes.csv는 축과 간격별 중앙차분 기울기를 기록한다. 회전은 도당, 이동은 m당 변화량이다. 작은 간격에서 기울기의 부호와 크기를 함께 비교한다. 고정 시에도 기울기가 유지되면 고정 잔차 자체의 영향이 남는다. GT로 표본을 선택했기 때문에 고정 시 감소가 사라져도 GT가 참 최적점이라는 증명은 되지 않는다.
- test_fixed.py는 합성 로그로 검증기만 테스트한다. baseline.csv만 이전 실측이다. 이 배포본의 C++ 빌드와 실제 G2 실행은 미검증이다.
