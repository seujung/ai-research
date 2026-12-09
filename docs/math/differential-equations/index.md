---
title: 미분방정식과 상태 공간 모델
tags: [math, differential-equations]
---

# 미분방정식과 상태 공간 모델

1계·고계 선형 상미분방정식, 행렬 지수, 영차 유지(ZOH) 이산화, 라플라스 변환과 Mamba/상태 공간 모델(SSM)의 수학적 기초를 정리합니다.

물리계의 운동, 회로의 충·방전, 제어 시스템의 동역학부터 최신 시퀀스 모델인 **상태 공간 모델(State Space Model, SSM)** 과 **Mamba** 에 이르기까지, 시간에 따라 연속적으로 변하는 시스템의 언어가 바로 **상미분방정식(Ordinary Differential Equation, ODE)** 입니다. 딥러닝에서 트랜스포머의 어텐션은 모든 과거 토큰을 매번 다시 조회하는 데 $O(L^2)$ 비용을 쓰지만, 연속시간 상태 공간 모델은 과거의 문맥을 유한 차원의 연속 상태 $\mathbf{h}(t) \in \mathbb{R}^N$ 에 압축하고 선형 미분방정식 $\dot{\mathbf{h}}(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ 에 따라 진화시킵니다. 이 방정식을 이산화하면 GPU에서 병렬 스캔(parallel scan)이나 합성곱(convolution)으로 학습하고, 추론 시에는 $O(1)$ 상태 갱신으로 생성하는 현대 SSM 아키텍처가 탄생합니다.

이 노트는 공학도와 연구자를 위한 명쾌한 공개 교재인 Jiří Lebl 교수의 *Notes on Diffy Qs: Differential Equations for Engineers* 를 토대로 구성하되, 행렬 지수, 이산화, 제어 이론의 상태 공간 표현을 거쳐 현대 AI의 SSM과 Mamba까지 한 흐름으로 잇습니다. 1장에서 1계 ODE와 지수 감쇠·시정수의 직관을 세우고, 2~3장에서 선형 ODE 시스템의 고유모드와 행렬 지수 $e^{\mathbf{A}t}$ 를 다룬 뒤, 4장에서 연속 시스템을 컴퓨터와 신경망이 다루는 이산 재귀식으로 바꾸는 ZOH와 쌍선형 변환을 유도합니다. 이어서 5장에서 라플라스 변환과 전달 함수로 주파수·합성곱 관점을 연결하고, 6장에서 비선형 계의 평형점과 리아푸노프 안정성을 다진 다음, 마지막 7장에서 S4·HiPPO·Mamba의 수학을 종합합니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers*
    - 공식 웹페이지 및 무료 PDF: <https://www.jirka.org/diffyqs/>

## 목차

| 장 | 다루는 내용 | 핵심 개념 |
| --- | --- | --- |
| [1. 1계 상미분방정식과 적분 인자](01-first-order-ode.md) | 분리형 방정식, 선형 1계 ODE의 적분 인자 해법, 상수 입력 응답과 지수 감쇠·시정수($\tau$)를 다룹니다. | 분리형 ODE, 적분 인자 $\mu(t)$, 시정수 $\tau$, 지수 감쇠 |
| [2. 선형 미분방정식 계와 고유모드](02-linear-ode-systems.md) | 2계·고계 선형 ODE의 1계 연립계 변환, 고유값·고유벡터에 의한 고유모드 분해, 실수·복소수·중근 해를 다룹니다. | 상태 벡터 $\mathbf{x}(t)$, 고유값 $\lambda_i$, 고유모드 $e^{\lambda_i t}\mathbf{v}_i$ |
| [3. 행렬 지수와 상태 천이 행렬](03-matrix-exponential.md) | 행렬 지수 $e^{\mathbf{A}t}$ 의 급수 정의와 성질, 대각화·조르당 분해를 이용한 계산, 상수 변화법과 상태 천이 행렬을 다룹니다. | 행렬 지수 $e^{\mathbf{A}t}$, 상태 천이 행렬 $\Phi(t, t_0)$, 두아멜(Duhamel) 적분 |
| [4. 연속 시스템의 이산화: ZOH와 쌍선형 변환](04-discretization-zoh.md) | 연속시간 선형 시불변(LTI) 상태 방정식의 영차 유지(ZOH) 정확 이산화, 오일러 근사와 쌍선형(Tustin) 변환을 비교합니다. | 스텝 크기 $\Delta$, $\bar{\mathbf{A}} = e^{\Delta \mathbf{A}}$, ZOH, 쌍선형 변환 |
| [5. 라플라스 변환과 전달 함수](05-laplace-transfer.md) | 라플라스 변환의 정의와 미분·합성곱 성질, 전달 함수 $H(s) = \mathbf{C}(s\mathbf{I} - \mathbf{A})^{-1}\mathbf{B} + \mathbf{D}$, 극점과 안정성을 다룹니다. | 라플라스 변환 $\mathcal{L}\{f\}(s)$, 전달 함수 $H(s)$, 임펄스 응답 |
| [6. 비선형 계, 평형점과 리아푸노프 안정성](06-nonlinear-stability.md) | 비선형 자율계의 평형점과 자코비안 선형화, 위상 평면 해석, 리아푸노프 직접법과 경사 흐름의 수렴을 다룹니다. | 평형점, 자코비안 선형화, 리아푸노프 함수 $V(\mathbf{x})$ |
| [7. 상태 공간 모델(SSM)과 Mamba의 수학](07-ssm-mamba-ai.md) | 연속-이산 SSM, 합성곱-순환 이중성, HiPPO 직교 다항식 기억 투영, Mamba의 입력 의존 선택적 스캔(S6)을 정리합니다. | S4, HiPPO 행렬, 합성곱 커널 $\overline{\mathbf{K}}$, 선택적 상태 공간(S6) |

## 주요 기호

이 노트에서는 Lebl 교재의 미분방정식 표기와 현대 제어·SSM 문헌의 상태 공간 표기를 함께 사용합니다.

| 기호 | 의미 | 비고·정의 |
| --- | --- | --- |
| $t$ | 연속 시간(또는 독립 변수) | $t \in \mathbb{R}$, 이산화 스텝 인덱스 $k$ 에 대해 $t_k = k\Delta$ |
| $y(t),\; y'(t),\; \dot{y}$ | 스칼라 상태 함수와 시간 미분 | $y'(t) = \dot{y}(t) = \frac{dy}{dt}$ |
| $\mu(t)$ | 선형 1계 ODE의 적분 인자(integrating factor) | $y' + p(t)y = q(t)$ 에 대해 $\mu(t) = \exp\!\left(\int p(t)\,dt\right)$ |
| $\tau$ | 시정수(time constant) | $\tau\dot{y} + y = u$ 에서 초기 오차가 $e^{-1}$ 로 줄어드는 데 걸리는 시간 |
| $\mathbf{h}(t),\; \mathbf{x}(t)$ | $N$ 차원 상태 벡터(state vector) | 제어 문헌은 $\mathbf{x}(t)$, SSM/AI 문헌은 주로 $\mathbf{h}(t) \in \mathbb{R}^N$ |
| $u(t),\; y(t)$ | 연속시간 스칼라/벡터 입력과 출력 | SSM에서 토큰 임베딩의 각 채널 신호와 출력 신호 |
| $\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D}$ | 연속시간 상태 공간 행렬 | $\dot{\mathbf{h}}(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}u(t)$, $y(t) = \mathbf{C}\mathbf{h}(t) + \mathbf{D}u(t)$ |
| $e^{\mathbf{A}t}$ | 행렬 지수(matrix exponential) | $\sum_{k=0}^{\infty} \frac{(\mathbf{A}t)^k}{k!}$, 동차 계 $\dot{\mathbf{h}} = \mathbf{A}\mathbf{h}$ 의 기본 해 행렬 |
| $\Delta$ | 이산화 시간 간격(step size / timescale) | Mamba에서는 입력 의존 파라미터 $\Delta_k = \operatorname{softplus}(\cdot)$ |
| $\overline{\mathbf{A}}, \overline{\mathbf{B}}$ | 이산화된 상태 전이·입력 행렬 | ZOH 기준 $\overline{\mathbf{A}} = e^{\Delta \mathbf{A}}$, $\overline{\mathbf{B}} = \mathbf{A}^{-1}(e^{\Delta \mathbf{A}} - \mathbf{I})\mathbf{B}$ |
| $\mathcal{L}\{f\}(s),\; H(s)$ | 라플라스 변환과 전달 함수 | $\mathcal{L}\{f\}(s) = \int_0^\infty f(t)e^{-st}\,dt$, $H(s) = \mathbf{C}(s\mathbf{I}-\mathbf{A})^{-1}\mathbf{B}+\mathbf{D}$ |
| $V(\mathbf{x})$ | 리아푸노프 함수(Lyapunov function) | 평형점 주위에서 $V(\mathbf{x}) > 0$, $\dot{V}(\mathbf{x}) \le 0$ 인 에너지 유사 함수 |

## 기존 노트와의 연결

미분방정식과 상태 공간 모델은 선형대수·실해석·푸리에 해석·수치해석의 도구를 종합하며, 현대 딥러닝의 순환 구조·선형 어텐션·Mamba·최적화 이론과 직접 이어집니다.

| 연결 영역 | 관련 노트 | 연결되는 핵심 내용 |
| --- | --- | --- |
| 기초 수학 | [선형대수](../linear-algebra/index.md) | 고유값 분해, 대각화와 조르당 표준형, 행렬 곱의 스펙트럼 성질이 연립 선형 ODE와 $e^{\mathbf{A}t}$ 계산의 핵심입니다. |
| 기초 수학 | [실해석학](../real-analysis/index.md) | 립시츠 연속성과 바나흐 고정점 정리를 이용한 피카르-린델뢰프 ODE 해의 존재·유일성 증명으로 이어집니다. |
| 기초 수학 | [푸리에 해석과 회전 기하](../fourier-analysis/index.md) | 오일러 공식 $e^{i\omega t}$, LTI 시스템의 합성곱과 주파수 응답이 라플라스 변환과 복소 고유모드 해석으로 일반화됩니다. |
| 기초 수학 | [수치 해석](../numerical-analysis/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md) | 오일러법·룽게-쿠타법·쌍선형 변환의 이산화 오차 및 수치 안정성, 자코비안 선형화를 다룹니다. |
| 기초 수학 | [확률론](../probability/index.md), [볼록 최적화](../convex-optimization/index.md) | 연속시간 경사 흐름 $\dot{\mathbf{w}} = -\nabla f(\mathbf{w})$ 의 리아푸노프 안정성과 확률 미분방정식(SDE)의 기초가 됩니다. |
| SSM·Mamba | [NVIDIA Nemotron-H / Mamba](../../llm-models/nvidia-mamba.md) | 연속 상태 방정식의 ZOH 이산화, 선택적 스캔(S6), 하이브리드 Mamba-Transformer 아키텍처의 수학적 바탕입니다. |
| 어텐션·순환 모델 | [RNN](../../ai/d2l/06-rnn.md), [선형 어텐션](../../ai/attention/07-linear-attention.md), [KDA](../../ai/attention/09-kda.md) | 고정 크기 은닉 상태 갱신 $\mathbf{h}_t = \overline{\mathbf{A}}_t \mathbf{h}_{t-1} + \overline{\mathbf{B}}_t x_t$ 와 망각 게이트의 연속시간 감쇠 해석을 연결합니다. |
| 어텐션·문맥 처리 | [어텐션과 트랜스포머](../../ai/d2l/08-attention-transformer.md), [긴 문맥 확장](../../ai/llm-techniques/02-long-context.md) | $O(L^2)$ 어텐션과 $O(L)$ SSM 상태 공간 압축의 메모리·시간 복잡도 대비 및 장거리 기억 용량을 비교합니다. |
| 최적화와 동역학 | [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam](../../ai/llm-techniques/optimizer/01-adam.md) | 지수 이동 평균(EMA)과 모멘텀이 시정수 $\tau$ 를 갖는 1계 선형 저역 통과 필터의 이산화로 해석됨을 봅니다. |
| 강화 학습·제어 | [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md), [정책 경사](../../ai/rl/11-policy-gradient.md), [응용과 최신 동향](../../ai/rl/13-applications-frontiers.md) | 연속시간 제어 문제의 상태 천이, HJB 방정식과 벨만 방정식의 대응, 물리 시스템 제어 응용과 맞닿아 있습니다. |
