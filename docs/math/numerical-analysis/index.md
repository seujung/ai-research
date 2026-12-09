---
title: 수치해석과 컴퓨터 산술
tags:
  - math
  - numerical-analysis
---

# 수치해석과 컴퓨터 산술

IEEE 754 부동소수점, 반올림 오차, 조건수, LU/QR/SVD 수치 선형대수, 뉴턴법과 LLM 양자화의 수치적 원리를 정리합니다.

종이 위의 실수 $\mathbb{R}$ 는 무한히 조밀하고 정밀하지만, 유한한 비트로 동작하는 컴퓨터는 실수를 **유한 정밀도(finite precision)** 로 근사해서 저장하고 연산합니다. 이 작은 근사의 차이가 겉보기에는 사소해 보이지만, 연쇄적인 덧셈·뺄셈에서 유효숫자가 통째로 사라지는 **치명적 상쇄(catastrophic cancellation)** 를 일으키기도 하고, 병렬 학습 중인 트랜스포머의 소프트맥스나 그래디언트를 `NaN` 또는 `Inf` 로 폭발시키기도 합니다. 반대로 수치 선형대수의 **조건수(condition number)** 와 **직교 분해(QR, SVD)**, 그리고 현대 LLM의 **저정밀도 연산(BF16, FP8)과 양자화(INT8/INT4)** 는 유한 정밀도의 한계를 정밀하게 통제하면서 계산 비용과 메모리를 극적으로 줄이는 핵심 기술입니다.

이 노트는 Cleve Moler의 *Numerical Computing with MATLAB* 과 David Goldberg의 고전 논문 *What Every Computer Scientist Should Know About Floating-Point Arithmetic* 의 핵심 내용을 바탕으로, IEEE 754 부동소수점의 비트 구조에서 출발해 반올림 오차와 수치 안정성, 조건수, 선형대수 분해(LU·QR·고윳값·SVD), 비선형 방정식과 뉴턴법, 그리고 현대 딥러닝·LLM 양자화의 수치해석까지 하나의 일관된 흐름으로 정리합니다.

!!! info "원문과 자료"

    - 주 교재 1: Cleve Moler, *Numerical Computing with MATLAB* (SIAM / MathWorks) — 공식 무료 PDF 장별 배포: <https://www.mathworks.com/moler/chapters/>
    - 주 교재 2: David Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic* (ACM Computing Surveys, Vol. 23, No. 1, 1991)

## 목차

| 장 | 다루는 내용 | 핵심 개념 |
| --- | --- | --- |
| [1. 부동소수점 표현과 IEEE 754](01-floating-point.md) | 부호-지수-가수 구조, 정규수·비정규수와 점진적 언더플로, 기계 엡실론과 ULP, FP32·FP16·BF16·FP8 포맷을 다룹니다. | $\mathrm{fl}(x)$, $\epsilon_{\mathrm{mach}}$, $u$, subnormal, BF16/FP8 |
| [2. 반올림 오차와 상쇄, 안정화 트릭](02-rounding-cancellation.md) | IEEE 754 표준 모델, 치명적 상쇄, Kahan 합산, 로그-합-지수(Log-Sum-Exp)와 소프트맥스·온라인 안정화 기법을 다룹니다. | $\mathrm{fl}(x \circ y) = (x \circ y)(1+\delta)$, 상쇄, Log-Sum-Exp |
| [3. 조건수와 수치적 안정성](03-condition-number.md) | 문제의 고유 민감도(조건수)와 알고리즘의 후방 안정성(backward stability), 윌킨슨 다항식과 정규화(regularization)를 다룹니다. | $\kappa(A)$, $\kappa_f(x)$, 전방/후방 오차, $A^\top A + \lambda I$ |
| [4. 선형 연립방정식: LU와 QR 분해](04-linear-systems-lu-qr.md) | 가우스 소거법과 부분 피벗팅 LU 분해, 최소제곱법과 정규방정식의 함정, 하우스홀더·기븐스 QR 분해를 다룹니다. | $PA = LU$, $A = QR$, 하우스홀더 반사 |
| [5. 고윳값, SVD와 반복 직교화](05-eigen-svd-iterative.md) | 멱법과 QR 알고리즘, 특잇값 분해(SVD)와 수치 랭크, 켤레 기울기법(CG) 및 그람-슈미트·뉴턴-슐츠 직교화를 다룹니다. | $A = U\Sigma V^\top$, MGS, CG, 뉴턴-슐츠 |
| [6. 비선형 방정식과 뉴턴법](06-nonlinear-roots-newton.md) | 이분법, 고정점 반복과 바나흐 수축 정리, 뉴턴법의 2차 수렴과 할선법·브로이덴법, 감쇠 뉴턴법과 준뉴턴법(BFGS)을 다룹니다. | $x_{k+1} = x_k - J^{-1}F(x_k)$, 2차 수렴, BFGS |
| [7. 딥러닝과 LLM 양자화의 수치해석](07-quantization-numerical-ai.md) | 혼합 정밀도 학습과 손실 스케일링, 아핀/대칭 균일 양자화, 이상치와 AWQ·SmoothQuant, 역전파의 STE와 그래디언트 클리핑을 다룹니다. | $\Delta$, $z$, PTQ/QAT, STE, RMSNorm/Adam 안정성 |

## 주요 기호

이 노트 전반에서 컴퓨터 산술, 오차 해석, 수치 선형대수, 양자화 수식을 표기할 때 사용하는 기본 기호는 다음과 같습니다.

| 기호 | 의미 | 비고·성격 |
| --- | --- | --- |
| $\beta, p$ | 부동소수점 기수(base, 이진수에서는 $\beta=2$)와 유효숫자 자릿수(precision) | FP32: $\beta=2, p=24$ |
| $e, E$ | 저장된 지수 코드(biased exponent)와 실제 지수 $E = e - \mathrm{bias}$ | FP32 bias $= 127$ |
| $\mathrm{fl}(x)$ | 실수 $x$ 를 가장 가까운 부동소수점 수로 반올림한 값 | $\mathrm{fl}(x) = x(1 + \delta)$, $\lvert \delta \rvert \le u$ |
| $\epsilon_{\mathrm{mach}}$ | 기계 엡실론(machine epsilon): $1$ 과 그다음으로 큰 부동소수점 수 사이의 간격 | $2^{-(p-1)}$ (IEEE 754 이진 기준) |
| $u$ | 단위 반올림(unit roundoff): 최근접 반올림 시 상대 반올림 오차의 상계 | $u = \frac{1}{2}\epsilon_{\mathrm{mach}} = 2^{-p}$ |
| $\mathrm{ulp}(x)$ | $x$ 위치에서의 마지막 자리 단위(Unit in the Last Place) | 인접 두 부동소수점 수의 간격 |
| $\|x\|, \|A\|$ | 벡터 노름($\|\cdot\|_2, \|\cdot\|_1, \|\cdot\|_\infty$) 및 유도 행렬 노름 | $\|A\|_2 = \sigma_{\max}(A)$ |
| $\kappa(A)$ | 행렬 $A$ 의 조건수(condition number) | $\kappa(A) = \|A\| \|A^{-1}\| = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$ |
| $P A = L U$ | 부분 피벗팅을 포함한 LU 분해 | $P$: 치환 행렬, $L$: 하삼각, $U$: 상삼각 |
| $A = Q R$ | QR 분해 | $Q$: 직교 행렬($Q^\top Q = I$), $R$: 상삼각 |
| $A = U \Sigma V^\top$ | 특잇값 분해(SVD) | $\Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$ |
| $\mathbf{J}_F(\mathbf{x})$ | 다변수 비선형 함수 $F(\mathbf{x}) = \mathbf{0}$ 의 야코비안 행렬 | $(\mathbf{J}_F)_{ij} = \frac{\partial F_i}{\partial x_j}$ |
| $\Delta, z$ | 균일 양자화의 스케일(step size)과 영점(zero-point) | $x \approx \Delta (q - z)$ |

## 기존 노트와의 연결

수치해석과 컴퓨터 산술은 순수 수학의 해석학·선형대수가 실제 하드웨어 위에서 오차 없이(또는 통제된 오차 안에서) 동작하도록 잇는 다리이며, 현대 LLM의 학습 안정성과 추론 가속의 직접적인 기반입니다.

| 연결 영역 | 관련 노트 | 연결되는 핵심 내용 |
| --- | --- | --- |
| 기초 수학 | [선형대수](../linear-algebra/index.md) | 행렬 분해(LU, QR, 고윳값, SVD)와 노름, 직교성의 대수적 토대를 제공합니다. |
| 기초 수학 | [실해석학](../real-analysis/index.md), [볼록 최적화](../convex-optimization/index.md) | 극한과 수렴 속도, 수축 사상 정리, 경사 하강과 뉴턴법의 수렴 보장을 연결합니다. |
| 기초 수학 | [다변수 미적분과 행렬 미분](../matrix-calculus/index.md) | 야코비안, 헤시안, 테일러 근사가 뉴턴법·준뉴턴법 및 역전파 수치 안정성의 기초가 됩니다. |
| 기초 수학 | [미분방정식](../differential-equations/index.md), [푸리에 해석](../fourier-analysis/index.md) | 수치 적분(오일러·룽게-쿠타)의 안정성과 이산 푸리에 변환(FFT)의 부동소수점 정밀도를 연결합니다. |
| 정규화·어텐션 안정성 | [정규화 기법](../../ai/llm-techniques/03-normalization.md), [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md) | RMSNorm의 $\varepsilon$ 선택, $\sqrt{d_k}$ 스케일링, 온라인 안전 소프트맥스(FlashAttention)의 상쇄 방지 원리를 다룹니다. |
| 장문맥·위치 인코딩 | [RoPE](../../ai/llm-techniques/01-rope.md), [장문맥 기법](../../ai/llm-techniques/02-long-context.md) | 장문맥에서의 회전 주파수 정밀도 저하와 지수 보간·외삽 시의 수치 범위를 다룹니다. |
| 최적화 기법 | [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam](../../ai/llm-techniques/optimizer/01-adam.md), [Muon](../../ai/llm-techniques/optimizer/03-muon.md) | Adam의 $\epsilon$ 과 $\sqrt{v_t}$ 수치 안정성, Muon의 뉴턴-슐츠(Newton-Schulz) 반복 직교화가 직접 연결됩니다. |
| 양자화·효율화 | [양자화](../../ai/llm-techniques/09-quantization.md), [프리필과 디코딩](../../ai/llm-techniques/07-prefill-decode.md) | FP16/BF16/FP8 혼합 정밀도 연산, KV 캐시 양자화, INT8/INT4 오차 분석과 직결됩니다. |
| 선형 어텐션·SSM | [Linear Attention](../../ai/attention/07-linear-attention.md), [KDA](../../ai/attention/09-kda.md), [Mamba](../../llm-models/nvidia-mamba.md) | 순환 상태 누적 시의 부동소수점 발산 억제, 로그 공간 게이팅과 상태 행렬 직교화를 연결합니다. |
