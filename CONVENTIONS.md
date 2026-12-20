# 『마이크로 리 이론 & 4주 SLAM 기초 워크북』 작성 가이드

이 문서는 다음 두 부분을 결합한 한국어 AsciiDoc(`.adoc`) 도서의 작성 기준입니다.

- **1부 & 부록 A–E**: Joan Solà, Jeremie Deray, Dinesh Atchuthan의 *A micro Lie theory for state estimation in robotics* (`arXiv:1812.01537v9`, **CC BY-NC-SA 4.0**) 한국어 전문 번역.
- **2부 (7~10장)**: `books/slam_in_autonomous_driving` 진입을 위한 **4주 SLAM 기초 울트라 러닝 워크북** (`examples/`의 실행·검증 가능한 Python 드릴 코드 포함).

## 1. 문체와 용어

- **기본 문체**: 명확하고 정확한 기술서 **하십시오체(`~합니다`, `~습니다`, `~살펴보겠습니다`)**를 사용합니다.
- **핵심 용어집**:
  - Lie group / Lie algebra → 리 군(Lie group) / 리 대수(Lie algebra)
  - manifold → 다양체(manifold)
  - tangent space → 접공간(tangent space)
  - exponential / logarithm map → 지수 사상(`Exp`/`exp`) / 로그 사상(`Log`/`log`)
  - hat / vee operator → 햇(hat, `^\wedge`) / 브이(vee, `^\vee`) 연산자
  - adjoint action / adjoint matrix → 수반 작용 / 수반 행렬(`\mathbf{Ad}`)
  - right / left Jacobian → 우 야코비안(`\mathbf{J}_r`) / 좌 야코비안(`\mathbf{J}_l`)
  - right-plus / left-plus (`\oplus`), right-minus / left-minus (`\ominus`) → 우/좌 플러스(`⊕`), 우/좌 마이너스(`⊖`)
  - perturbation → 섭동(perturbation)
  - state estimation / covariance → 상태 추정 / 공분산
  - composite manifold → 복합 다양체(composite manifold)
  - Bayesian filter / Kalman filter / EKF / ESKF → 베이즈 필터 / 칼만 필터 / 확장 칼만 필터(EKF) / 오차 상태 칼만 필터(ESKF)

## 2. 한국어 AsciiDoc 작성 규칙

1. **파일 상단 속성**:
   ```asciidoc
   ifndef::imagesdir[:imagesdir: images]
   ifndef::stem[:stem: latexmath]
   ifndef::xrefstyle[:xrefstyle: short]
   ```
2. **비제약 강조**: 한글 조사 앞에서는 반드시 `**굵게**은`, `__기울임__을`, ```` ``코드`` ````를 사용합니다.
3. **수식 (Typst/`mitex` 호환 필수)**:
   - 모든 커스텀 LaTeX 매크로(`\bfR`, `\bftheta`, `\op`, `\om`, `\tr`, `\inv`, `\hatx`, `\Ad`, `\jac`, `\dpar` 등)는 **표준 LaTeX**으로 풀어 씁니다!
     - `\bfR` → `\mathbf{R}`, `\bftheta` → `\boldsymbol{\theta}`, `\bfomega` → `\boldsymbol{\omega}`, `\bfphi` → `\boldsymbol{\phi}`, `\bftau` → `\boldsymbol{\tau}`, `\bfrho` → `\boldsymbol{\rho}`
     - `\op` → `\oplus`, `\om` → `\ominus`, `\od` → `\odot`, `\ot` → `\otimes`, `\te` → `\triangleq`
     - `\tr` / `\trans` → `^\top`, `\inv` → `^{-1}`, `\invtrans` → `^{-\top}`
     - `\hatx{x}` → `[x]_\times`, `\norm{x}` → `\|x\|`, `\abs{x}` → `|x|`, `\deter{x}` → `|x|`
     - `\Ad{\mathcal{X}}` → `\mathbf{Ad}_{\mathcal{X}}`
     - `\so` → `\mathfrak{so}`, `\se` → `\mathfrak{se}`, `\SO` → `SO`, `\SE` → `SE`
     - `\dpar{f}{x}` → `\frac{\partial f}{\partial x}`, `\ndpar{f}{x}` → `\frac{Df}{Dx}`
     - `\label{...}`, `\tag{...}`, `\eqbox{...}` 제거 (`\boxed{...}` → 생략 또는 그대로)
   - 인라인 `latexmath:[...]` 안의 닫는 대괄호 `]`는 반드시 `\]`로 이스케이프합니다.
   - 디스플레이 수식은 `[stem]` + `++++` 블록을 사용합니다 (`aligned`, `bmatrix`, `pmatrix`, `cases` 사용).
4. **이미지**: `images/<name>.png` (13개: `SAM.png`, `adjoint.png`, `covariance.png`, `exponential.png`, `jacobian.png`, `jacobians_adjoints.png`, `lie_algebra.png`, `lie_algebra_S1.png`, `manifold_int.png`, `manifold_q.png`, `manifold_tg.png`, `manifold_z.png`, `maps.png`).
5. **인용**: `<<key>>` 형태로 `references.adoc` 키와 매칭합니다.
6. **헤더 계층**: `==` 장, `===` 절, `====` 소절, `=====` 세부 절.
7. **이스케이프**: 일반 텍스트의 `<<`는 `pass:[<<]`로 처리하고, 블록 앞뒤 빈 줄을 유지합니다.
