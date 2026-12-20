# 로보틱스 상태 추정을 위한 마이크로 리 이론 & 4주 SLAM 기초 워크북

Joan Solà, Jeremie Deray, Dinesh Atchuthan의 명문서 [*A micro Lie theory for state estimation in robotics*](https://arxiv.org/abs/1812.01537) (`arXiv:1812.01537v9`, **CC BY-NC-SA 4.0**) 한국어 전문 번역과, `books/slam_in_autonomous_driving` 진입을 위한 **4주 SLAM 기초 울트라 러닝 워크북(실행·검증 가능한 Python 드릴 코드 포함)**을 한 권으로 묶은 도서입니다.

## 구성

- **1부: 로보틱스 상태 추정을 위한 마이크로 리 이론 (1~6장)** — 원문 번역 (`arXiv:1812.01537v9`)
- **2부: 4주 SLAM 기초 울트라 러닝 워크북 (7~10장)**
  - 1주차: 선형대수·SVD·야코비안·가우시안 곱 (`examples/week1_linalg_gaussian.py`)
  - 2주차: 1D 베이즈 필터 → 선형 KF → 2D 로봇 EKF (`examples/week2_ekf_2d.py`)
  - 3주차: `SO(2)`, `SO(3)`, `SE(2)`, `SE(3)` `exp`/`log`·수반·야코비안 수치 검증 (`examples/week3_lie_groups.py`)
  - 4주차: 2D Gauss-Newton ICP 백지 구현 (`examples/week4_icp_2d.py`) & `slam_in_autonomous_driving` 연결 로드맵
- **부록 A–E: 리 군 공식 치트시트 (`SO(2)`, `SO(3)`, `SE(2)`, `SE(3)`, `ℝⁿ`)** — 원문 부록 번역

## Python 드릴 실행 및 검증

```bash
uv run --with numpy python3 examples/run_all_drills.py
```

## PDF 빌드

상위 워크스페이스에서 다음 명령으로 빌드하고 검증합니다.

```bash
make render-one BOOK=micro_lie_theory_for_slam
make verify
```

## 라이선스

- **1부 및 부록 A–E**: 원저와 동일한 **CC BY-NC-SA 4.0** (Joan Solà, Jeremie Deray, Dinesh Atchuthan, `arXiv:1812.01537v9`)
- **2부 워크북 및 Python 예제 코드**: **CC BY-NC-SA 4.0** (본문) / **MIT** (`examples/`)
