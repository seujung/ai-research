---
title: 7. 상태 공간 모델(SSM)과 Mamba의 수학
tags: [math, differential-equations]
---

# 7. 상태 공간 모델(SSM)과 Mamba의 수학

[1장](01-first-order-ode.md)–[3장](03-matrix-exponential.md)에서 우리는 선형 상미분방정식 계 $\dot{\mathbf{h}}(t) = A\mathbf{h}(t) + B x(t)$ 의 해가 행렬 지수 $e^{At}$ 로 주어짐을 보았고, [4장](04-discretization-zoh.md)에서 영차 유지(ZOH)와 쌍선형 변환으로 연속 계를 이산 점화식 $(\bar{A}, \bar{B})$ 로 바꾸었으며, [5장](05-laplace-transfer.md)에서 라플라스 변환과 합성곱·전달 함수를, [6장](06-nonlinear-stability.md)에서 고유값 실수부가 $\operatorname{Re}(\lambda(A)) < 0$ 일 때의 안정성을 배웠습니다.

현대 시퀀스 AI의 주축 중 하나인 **구조적 상태 공간 모델(S4)** 과 **Mamba** 는 트랜스포머의 $O(L^2)$ 어텐션 병목을 넘기 위해 바로 이 1–6장의 미분방정식 이론을 신경망 블록으로 구현한 모델입니다. 이 장에서는 연속 SSM이 어떻게 **학습 시 병렬 합성곱(또는 스캔)** 과 **추론 시 $O(1)$ 재귀** 라는 두 얼굴을 갖게 되는지, 왜 기억 행렬 $A$ 를 무작위가 아닌 **HiPPO** 로 설계하는지, 그리고 **Mamba의 선택적 스캔(Selective Scan)** 과 **선형 어텐션(Linear Attention)** 이 어떻게 하나의 수학적 틀로 통일되는지 정리합니다.

!!! info "원문과 자료"
    - 교재 기반: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers* ([공식 무료 PDF](https://www.jirka.org/diffyqs/)), Chapter 3 (Systems of ODEs) · Chapter 6 (The Laplace Transform)
    - AI 원논문: Gu et al., *HiPPO: Recurrent Memory with Optimal Polynomial Projections* (NeurIPS 2020) · Gu et al., *Efficiently Modeling Long Sequences with Structured State Spaces (S4)* (ICLR 2022) · Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023) · Dao & Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)* (ICML 2024)
    - 실전 AI 노트 연결: [NVIDIA Mamba (Nemotron) 계열](../../llm-models/nvidia-mamba.md), [7. 선형 어텐션과 Gated DeltaNet](../../ai/attention/07-linear-attention.md), [9. KDA: Kimi Delta Attention](../../ai/attention/09-kda.md), [6. 순환 신경망(RNN)](../../ai/d2l/06-rnn.md)

---

## 1. 연속 SSM에서 이산 재귀와 합성곱 커널로의 이중성

### 연속 상태 공간 방정식과 ZOH 이산화

1차원 연속 신호 $x(t) \in \mathbb{R}$ 을 받아 $N$ 차원 잠재 상태 $\mathbf{h}(t) \in \mathbb{R}^N$ 를 거쳐 출력 $y(t) \in \mathbb{R}$ 을 내보내는 **선형 시불변(LTI, Linear Time-Invariant) 상태 공간 모델** 은 다음과 같이 정의됩니다(실제 다채널 신경망에서는 각 채널 $d$ 마다 독립적 또는 블록 구조로 적용됩니다).

$$
\mathbf{h}'(t) = A\mathbf{h}(t) + B x(t), \qquad y(t) = C\mathbf{h}(t) + D x(t)
$$

여기서 $A \in \mathbb{R}^{N \times N}$ 은 상태 천이 행렬, $B \in \mathbb{R}^{N \times 1}$ 은 입력 투영, $C \in \mathbb{R}^{1 \times N}$ 은 출력 투영, $D \in \mathbb{R}$ 은 직결(skip connection) 스칼라입니다(이하 $D=0$ 으로 두고 핵심 구조를 봅니다).

컴퓨터에서 이산 토큰 시퀀스 $(x_0, x_1, \dots, x_{L-1})$ 를 처리하려면 간격 $\Delta > 0$ 으로 이산화해야 합니다. [4장](04-discretization-zoh.md)의 **영차 유지(ZOH)** 공식을 적용하면 연속 파라미터 $(A, B)$ 가 이산 파라미터 $(\bar{A}, \bar{B})$ 로 변환됩니다.

$$
\bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}\big(\exp(\Delta A) - I\big) \cdot \Delta B
$$

(만약 $\Delta$ 가 매우 작다면 1차 테일러 근사로 $\bar{A} \approx I + \Delta A$, $\bar{B} \approx \Delta B$ 가 됩니다.) 이제 연속 미분방정식은 두 가지 완전히 동치인 이산 형태로 표현됩니다.

### 이중성(Duality): 재귀 관점 vs 합성곱 관점

1. **재귀 표현(Recurrent view — 추론/생성 최적화)**:
   $\mathbf{h}_{-1} = \mathbf{0}$ 에서 시작해 토큰 $x_k$ 가 들어올 때마다 고정 크기 상태 $\mathbf{h}_k \in \mathbb{R}^N$ 만 갱신합니다([6. RNN](../../ai/d2l/06-rnn.md)).

$$
\mathbf{h}_k = \bar{A}\mathbf{h}_{k-1} + \bar{B} x_k, \qquad y_k = C\mathbf{h}_k
$$

   한 토큰을 생성할 때 이전 전체 토큰을 다시 볼 필요가 없으므로 토큰당 계산량과 메모리가 문맥 길이 $L$ 과 무관하게 **$O(1)$** 입니다.

2. **합성곱 표현(Convolutional view — 학습 최적화)**:
   재귀식을 $k=0$ 부터 전개하면(아래 접힌 박스 참조), 출력 시퀀스 $\mathbf{y} = (y_0, \dots, y_{L-1})$ 은 입력 $\mathbf{x}$ 와 고정된 **SSM 합성곱 커널(convolution kernel)** $\bar{\mathbf{K}}$ 의 인과 합성곱(causal convolution)으로 쓸 수 있습니다.

$$
\mathbf{y} = \bar{\mathbf{K}} * \mathbf{x}, \qquad \bar{\mathbf{K}} = \big(C\bar{B},\; C\bar{A}\bar{B},\; C\bar{A}^2\bar{B},\; \dots,\; C\bar{A}^{L-1}\bar{B}\big)
$$

   학습 때는 전체 시퀀스 $\mathbf{x}$ 를 이미 알고 있으므로, 순차 루프 없이 [푸리에 해석](../fourier-analysis/index.md)의 고속 푸리에 변환(FFT)을 이용해 길이 $L$ 합성곱을 **$O(L \log L)$** 시간에 한꺼번에 병렬 계산할 수 있습니다.

??? note "수식 배경과 전개: 이산 재귀 전개와 합성곱 커널·전달 함수의 동치성"
    왜 순차 재귀 $\mathbf{h}_k = \bar{A}\mathbf{h}_{k-1} + \bar{B}x_k$ 가 정확히 합성곱 $\sum_{j=0}^k \bar{K}_{k-j} x_j$ 와 같은지 수학적 귀납법으로 확인합니다.

    - **기호 설명**:
      - $\mathbf{h}_k \in \mathbb{R}^N$: 시점 $k$ 의 이산 은닉 상태 ($\mathbf{h}_{-1} = \mathbf{0}$).
      - $\bar{A} \in \mathbb{R}^{N\times N}$, $\bar{B} \in \mathbb{R}^{N\times 1}$, $C \in \mathbb{R}^{1\times N}$: 시간에 따라 변하지 않는(LTI) 이산 상태 공간 행렬들.
      - $\bar{K}_m = C\bar{A}^m\bar{B} \in \mathbb{R}$: 지연(lag) $m = k - j$ 에 대한 임펄스 응답 계수.

    1. **처음 몇 항 직접 대입**:
       - $k = 0$: $\mathbf{h}_0 = \bar{A}\mathbf{0} + \bar{B}x_0 = \bar{B}x_0$
       - $k = 1$: $\mathbf{h}_1 = \bar{A}(\bar{B}x_0) + \bar{B}x_1 = \bar{A}\bar{B}x_0 + \bar{B}x_1$
       - $k = 2$: $\mathbf{h}_2 = \bar{A}(\bar{A}\bar{B}x_0 + \bar{B}x_1) + \bar{B}x_2 = \bar{A}^2\bar{B}x_0 + \bar{A}\bar{B}x_1 + \bar{B}x_2$

    2. **일반항과 출력식**: 귀납적으로 임의의 $k \ge 0$ 에 대해 다음이 성립합니다.

    $$
    \mathbf{h}_k = \sum_{j=0}^{k} \bar{A}^{k-j} \bar{B}\, x_j
    $$

    여기에 선형 출력 행렬 $C$ 를 왼쪽에 곱하면 시점 $k$ 의 출력 $y_k$ 를 얻습니다.

    $$
    y_k = C\mathbf{h}_k = \sum_{j=0}^{k} \big(C\bar{A}^{k-j}\bar{B}\big)\, x_j = \sum_{j=0}^{k} \bar{K}_{k-j}\, x_j
    $$

    3. **전달 함수([5장](05-laplace-transfer.md))와의 연결**: 커널 $\bar{K}_m$ 은 단위 임펄스 입력 $x = (1, 0, 0, \dots)$ 을 넣었을 때의 출력입니다. 이산 Z-변환 $H(z) = \sum_{m=0}^\infty \bar{K}_m z^{-m}$ 을 계산하면 뉴만 급수 $\sum_{m=0}^\infty (\bar{A}z^{-1})^m = (I - z^{-1}\bar{A})^{-1}$ 에 의해 유리 함수 형태의 전달 함수 $H(z) = C(zI - \bar{A})^{-1}\bar{B} z$ 를 얻습니다.

### 수치 예제 1: $2$-상태 LTI SSM의 ZOH 이산화와 이중성 검증

대각 상태 행렬을 갖는 2차원 연속 SSM과 입력 시퀀스 $\mathbf{x} = (1,\; 2,\; 0,\; -1)$ 을 생각해 봅시다.

$$
A = \begin{bmatrix} -1 & 0 \\ 0 & -2 \end{bmatrix}, \qquad
B = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \qquad
C = \begin{bmatrix} 1 & -1 \end{bmatrix}, \qquad
\Delta = \ln 2 \approx 0.693147
$$

1. **ZOH 이산화 계산**: $A$ 가 대각 행렬이므로 각 대각 성분별로 지수 함수가 계산됩니다([3장](03-matrix-exponential.md)).

$$
\bar{A} = \exp(\Delta A) = \begin{bmatrix} e^{-\ln 2} & 0 \\ 0 & e^{-2\ln 2} \end{bmatrix} = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.25 \end{bmatrix}
$$

$$
\bar{B} = \begin{bmatrix} \dfrac{e^{-\ln 2}-1}{-1}(1) \\[8pt] \dfrac{e^{-2\ln 2}-1}{-2}(1) \end{bmatrix} = \begin{bmatrix} \dfrac{0.5 - 1}{-1} \\[8pt] \dfrac{0.25 - 1}{-2} \end{bmatrix} = \begin{bmatrix} 0.5 \\ 0.375 \end{bmatrix}
$$

2. **방법 A — 순차 재귀로 출력 $\mathbf{y}$ 계산** ($\mathbf{h}_{-1} = (0, 0)^\top$):
   - $k=0$ ($x_0 = 1$): $\mathbf{h}_0 = (0.5,\; 0.375)^\top$, $\quad y_0 = 0.5 - 0.375 = \mathbf{0.125}$
   - $k=1$ ($x_1 = 2$): $\mathbf{h}_1 = (0.5\cdot 0.5 + 0.5\cdot 2,\;\; 0.25\cdot 0.375 + 0.375\cdot 2)^\top = (1.25,\; 0.84375)^\top$, $\quad y_1 = 1.25 - 0.84375 = \mathbf{0.40625}$
   - $k=2$ ($x_2 = 0$): $\mathbf{h}_2 = (0.5\cdot 1.25,\;\; 0.25\cdot 0.84375)^\top = (0.625,\; 0.2109375)^\top$, $\quad y_2 = \mathbf{0.4140625}$
   - $k=3$ ($x_3 = -1$): $\mathbf{h}_3 = (0.5\cdot 0.625 - 0.5,\;\; 0.25\cdot 0.2109375 - 0.375)^\top = (-0.1875,\; -0.322265625)^\top$, $\quad y_3 = \mathbf{0.134765625}$

3. **방법 B — 합성곱 커널 $\bar{\mathbf{K}}$ 로 계산**:
   커널 계수 $\bar{K}_m = C\bar{A}^m\bar{B} = (0.5)^{m+1} - 0.375\cdot(0.25)^m$ 을 구하면 다음과 같습니다.

$$
\bar{\mathbf{K}} = (\bar{K}_0,\; \bar{K}_1,\; \bar{K}_2,\; \bar{K}_3) = (0.125,\; 0.15625,\; 0.1015625,\; 0.056640625)
$$

이제 $\mathbf{x} = (1, 2, 0, -1)$ 과 합성곱을 계산합니다.
- $y_0 = \bar{K}_0 x_0 = 0.125 \cdot 1 = \mathbf{0.125}$
- $y_1 = \bar{K}_1 x_0 + \bar{K}_0 x_1 = 0.15625(1) + 0.125(2) = \mathbf{0.40625}$
- $y_2 = \bar{K}_2 x_0 + \bar{K}_1 x_1 + \bar{K}_0 x_2 = 0.1015625(1) + 0.15625(2) + 0.125(0) = \mathbf{0.4140625}$
- $y_3 = \bar{K}_3 x_0 + \bar{K}_2 x_1 + \bar{K}_1 x_2 + \bar{K}_0 x_3 = 0.056640625(1) + 0.1015625(2) + 0 - 0.125 = \mathbf{0.134765625}$

두 계산 경로의 결과가 소수점 아래 마지막 자리까지 완전히 일치함을 확인할 수 있습니다.

<figure markdown>
![ZOH 로 이어지는 연속 상태와 합성곱 커널의 기여](images/07-zoh-duality.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 재귀 관점과 합성곱 관점</span>

왼쪽은 구간마다 입력을 상수로 두고 푼 연속 상태입니다. 각 구간 끝의 점이 $\mathbf{h}_0, \dots, \mathbf{h}_3$ 입니다. 오른쪽은 같은 출력을 과거 입력의 기여 $\bar{K}_{k-j}\,x_j$ 로 쌓은 것입니다. 막대의 합(검은 마름모)은 재귀로 구한 $y_k$ 와 같습니다.
</figcaption>
</figure>

---

## 2. HiPPO 직관: 직교 다항식 투영으로 기억 행렬 $A$ 설계하기

### 무작위 $A$ 행렬이 장거리 기억에 실패하는 이유

일반적인 [RNN](../../ai/d2l/06-rnn.md) 이나 무작위로 초기화한 선형 상태 공간 모델 $\mathbf{h}'(t) = A\mathbf{h}(t) + Bx(t)$ 에 수천~수만 길이의 시퀀스를 넣으면, 행렬 $A$ 의 고유값 실수부가 너무 작거나($\ll 0$) 양수($> 0$)인 모드들이 섞여 과거 정보가 순식간에 지수적으로 소멸하거나 폭발합니다([2장](02-linear-ode-systems.md), [6장](06-nonlinear-stability.md)). 그렇다면 **단순히 학습에 맡기기 전에, "과거 신호 전체 $x(s)$ ($s \le t$) 를 가장 손실 없이 압축해 기억하는 최적의 행렬 $(A, B)$" 를 수학적으로 직접 설계할 수 없을까요?**

### 과거 함수의 다항식 투영으로서의 상태 벡터 $\mathbf{h}(t)$

**HiPPO(High-Order Polynomial Projection Operators)** 의 핵심 아이디어는 상태 벡터 $\mathbf{h}(t) \in \mathbb{R}^N$ 의 각 성분을 추상적인 은닉 뉴런으로 보지 않고, **"시점 $t$ 까지 들어온 과거 입력 함수 $x(s)$ ($s \le t$) 를 $N$ 개의 직교 다항식 기저로 근사한 계수 벡터 $\mathbf{c}(t)$"** 로 정의하는 것입니다([선형대수학](../linear-algebra/index.md)의 내적 투영).

$$
x_{\le t}(s) \approx \sum_{n=0}^{N-1} c_n(t)\, \phi_n^{(t)}(s), \qquad \mathbf{h}(t) = \mathbf{c}(t) \in \mathbb{R}^N
$$

놀라운 사실은, 시간 $t$ 가 흘러 새로운 입력 $x(t)$ 가 추가될 때 이 **최적 투영 계수 $\mathbf{c}(t)$ 의 시간 도함수 $\frac{d}{dt}\mathbf{c}(t)$ 를 미적분으로 계산하면 정확히 선형 상미분방정식 형태가 튀어나온다**는 점입니다!

??? note "수식 배경과 전개: 직교 다항식 투영의 시간 미분에서 HiPPO 상미분방정식 도출"
    과거 신호를 지수 가중치 $e^{-(t-s)}$ 와 라게르(Laguerre) 직교 다항식 $L_n(u)$ 로 근사할 때(HiPPO-LagT), 미분방정식 계수 행렬 $A, B$ 가 어떻게 닫힌 식으로 유도되는지 라이프니츠 적분 미분법으로 확인합니다.

    - **기호 설명**:
      - $x(s)$: 과거 시점 $s \in (-\infty, t]$ 의 입력 스칼라 함수.
      - $e^{-(t-s)}$: 최근 입력에 더 큰 비중을 두는 지수 감쇠 가중치(측도).
      - $L_n(u)$: $[0, \infty)$ 에서 가중치 $e^{-u}$ 에 대해 정규직교하는 $n$ 차 라게르 다항식 ($\int_0^\infty L_m(u)L_n(u)e^{-u}\,du = \delta_{mn}$).

    1. **투영 계수 $c_n(t)$ 의 정의**: $u = t - s$ (현재로부터 얼마나 과거인지)로 놓으면, 최적 근사 계수는 내적 적분으로 주어집니다.

    $$
    c_n(t) = \int_{-\infty}^{t} x(s)\, L_n(t - s)\, e^{-(t - s)}\, ds
    $$

    2. **시간 $t$ 에 대한 미분(라이프니츠 적분 규칙)**: 상한 $s = t$ 가 $t$ 에 의존하고 피적분 함수에도 $t$ 가 있으므로 세 항이 나옵니다.

    $$
    \frac{d}{dt}c_n(t)
    = \underbrace{x(t)\, L_n(0)\, e^{0}}_{\text{상한 미분 (새 입력)}}
    \;-\; \underbrace{\int_{-\infty}^t x(s)\, L_n(t-s)\, e^{-(t-s)}\, ds}_{\text{지수 가중치 미분 } = -c_n(t)}
    \;+\; \underbrace{\int_{-\infty}^t x(s)\, L_n'(t-s)\, e^{-(t-s)}\, ds}_{\text{다항식 도함수 항}}
    $$

    3. **라게르 다항식의 두 항등식 대입**: 모든 $n \ge 0$ 에 대해 $L_n(0) = 1$ 이고, 도함수는 자신보다 낮은 차수 다항식의 합 $L_n'(u) = -\sum_{k=0}^{n-1} L_k(u)$ 를 만족합니다. 이를 대입하면 세 번째 적분은 $-\sum_{k=0}^{n-1} c_k(t)$ 가 됩니다!

    $$
    \frac{d}{dt}c_n(t) = x(t) - c_n(t) - \sum_{k=0}^{n-1} c_k(t) = -\sum_{k=0}^{n} c_k(t) + x(t)
    $$

    4. **행렬 형태 정리**: 모든 $n = 0, \dots, N-1$ 을 모으면 다음과 같은 하삼각 행렬 $A$ 와 벡터 $B$ 를 얻습니다.

    $$
    \dot{\mathbf{c}}(t) = A_{\text{LagT}}\,\mathbf{c}(t) + B_{\text{LagT}}\,x(t), \qquad
    (A_{\text{LagT}})_{nk} = \begin{cases} -1 & (n \ge k) \\ 0 & (n < k) \end{cases}, \qquad
    (B_{\text{LagT}})_n = 1
    $$

    만약 지수 가중치 대신 $[0, t]$ 구간 전체를 균일하게 기억하는 **르장드르(Legendre) 다항식(HiPPO-LegS)** 을 쓰면, 구간 길이가 $t$ 로 늘어나므로 $\dot{\mathbf{c}}(t) = -\frac{1}{t}A_{\text{LegS}}\,\mathbf{c}(t) + \frac{1}{t}B_{\text{LegS}}\,x(t)$ 형태의 스케일 불변 기억 ODE를 얻습니다.

### S4와 대각 근사(S4D)의 계산 혁신

HiPPO-LegS 행렬 $A_{\text{LegS}}$ 는 꽉 찬 하삼각 행렬이므로 그대로 $\bar{A}^m$ 을 계산하면 $O(N^2 L)$ 비용이 듭니다. **S4(Structured State Spaces)** 는 이 HiPPO 행렬이 **정규 행렬 + 저랭크 행렬(NPLR, Normal Plus Low-Rank)** 로 분해됨을 증명하여([선형대수학](../linear-algebra/index.md)), 커널 $\bar{\mathbf{K}}$ 를 코시 커널(Cauchy kernel) 형태로 $O((N+L)\log^2(N+L))$ 만에 계산했습니다.

후속 연구인 **S4D** 와 **Mamba** 에서는 한 걸음 더 나아가, 저랭크 보정항을 떼어내도 복소 또는 음의 실수 **대각 행렬(Diagonal $A$)** 만으로 HiPPO와 대등한 장거리 기억력을 유지할 수 있음을 보였습니다. 대각 행렬 $A = \operatorname{diag}(a_1, \dots, a_N)$ ($\operatorname{Re}(a_n) < 0$) 을 쓰면 행렬 지수 $e^{\Delta A}$ 와 거듭제곱 $\bar{A}^m$ 이 단순한 원소별(elementwise) 곱셈으로 바뀝니다.

---

## 3. 선택적 상태 공간 모델(Mamba)과 병렬 결합 스캔

### LTI의 한계: 왜 입력 내용을 보고 골라 기억하지 못하는가?

S4까지의 LTI SSM은 $(\bar{A}, \bar{B}, C)$ 가 모든 시점 $k$ 에서 똑같습니다. 즉, 1,000번째 토큰이 "핵심 비밀번호"이든 "아무 의미 없는 공백/잡음"이든 **똑같은 비율 $\bar{A}$ 로 과거를 지우고 똑같은 비율 $\bar{B}$ 로 입력을 받아들입니다**. 이 때문에 LTI SSM은 특정 단서 뒤에 나온 값만 골라 기억하는 **선택적 복사(Selective Copying)** 나 **유도 헤드(Induction Heads)** 과제에서 트랜스포머에 크게 뒤처졌습니다.

### Mamba(S6): 시간 가변(LTV) 선택 메커니즘

**Mamba(Selective SSM, S6)** 는 파라미터 $\Delta, B, C$ 를 고정 상수가 아니라 **현재 입력 $\mathbf{x}_k$ 의 선형 사영 함수**로 만듭니다.

$$
B_k = \text{Linear}_B(\mathbf{x}_k), \qquad
C_k = \text{Linear}_C(\mathbf{x}_k), \qquad
\Delta_k = \operatorname{softplus}\!\big(\text{Parameter} + \text{Linear}_\Delta(\mathbf{x}_k)\big)
$$

$$
\bar{A}_k = \exp(\Delta_k A), \qquad \bar{B}_k = (\Delta_k A)^{-1}\big(\exp(\Delta_k A) - I\big)\Delta_k B_k \approx \Delta_k B_k
$$

여기서 $A$ 는 음의 대각 행렬(예: $a_n < 0$, S4D 초기화)로 고정해 안정성을 보장하되, **이산화 간격 $\Delta_k$ 가 토큰마다 동적으로 바뀝니다**. 이로써 $\Delta_k$ 는 [1장](01-first-order-ode.md)과 [4장](04-discretization-zoh.md)의 연속-이산 연결에서 유래한 **연속 시간 게이트(continuous-time gate)** 역할을 합니다.

- **$\Delta_k \to \infty$ (큰 스텝)**: $A < 0$ 이므로 $\bar{A}_k = e^{\Delta_k A} \to 0$ 이 되고 $\bar{B}_k \to -A^{-1}B_k$ 가 됩니다. 즉, **과거 상태를 초기화하고 현재 입력 $\mathbf{x}_k$ 를 강하게 저장**합니다.
- **$\Delta_k \to 0$ (아주 작은 스텝)**: $\bar{A}_k \to I$ 이 되고 $\bar{B}_k \to 0$ 이 됩니다. 즉, **현재 입력 $\mathbf{x}_k$ 를 무시하고 기존 상태 $\mathbf{h}_{k-1}$ 을 그대로 보존**합니다.

### 선형 시변(LTV) 전환과 병렬 결합 스캔(Parallel Associative Scan)

$\bar{A}_k, \bar{B}_k, C_k$ 가 시점 $k$ 마다 달라지면 시스템은 **선형 시변(LTV, Linear Time-Varying)** 이 되며, 더 이상 시불변 합성곱 $\bar{\mathbf{K}} * \mathbf{x}$ 와 FFT를 쓸 수 없습니다. 그렇다면 학습 때도 RNN처럼 $k = 0, \dots, L-1$ 을 순차 계산해야 할까요?

아닙니다! 점화식 $\mathbf{h}_k = \bar{A}_k \mathbf{h}_{k-1} + \mathbf{u}_k$ ($\mathbf{u}_k = \bar{B}_k x_k$) 은 각 시점이 상태에 가하는 **아핀 사상(affine map)** $\mathbf{h} \mapsto \bar{A}_k \mathbf{h} + \mathbf{u}_k$ 의 합성이며, 아핀 사상의 합성은 **결합 법칙(associativity)** 을 만족합니다! 따라서 시점 쌍 $(\bar{A}_k, \mathbf{u}_k)$ 들에 대해 이항 연산 $\bullet$ 을 정의하면, GPU에서 트리 형태의 **병렬 결합 스캔(parallel associative scan, Blelloch scan)** 으로 전체 $L$ 스텝을 **$O(\log L)$ 병렬 깊이**와 **$O(L)$ 총 연산량** 만에 계산할 수 있습니다.

$$
(a_1, b_1) \bullet (a_2, b_2) = (a_2 a_1,\;\; a_2 b_1 + b_2)
$$

??? note "수식 배경과 전개: 아핀 스캔 연산자의 결합 법칙 증명과 Mamba-2 SSD 이중성"
    왜 $\bullet$ 연산이 괄호 묶는 순서에 무관한지, 그리고 Mamba-2가 이를 어떻게 행렬 곱(어텐션 형태)으로 한 번 더 통합했는지 확인합니다.

    - **기호 설명**:
      - $a_k = \bar{A}_k$, $b_k = \bar{B}_k x_k$: 시점 $k$ 의 이산 감쇠 계수와 입력 항.
      - $(a_1, b_1) \bullet (a_2, b_2)$: 시점 $1$ 변환을 먼저 적용한 뒤 시점 $2$ 변환을 합성한 결과.

    1. **결합 법칙 증명**: 세 시점 $(a_1, b_1), (a_2, b_2), (a_3, b_3)$ 에 대해 왼쪽부터 묶은 결과와 오른쪽부터 묶은 결과를 비교합니다.

    $$
    \big((a_1, b_1) \bullet (a_2, b_2)\big) \bullet (a_3, b_3)
    = (a_2 a_1,\; a_2 b_1 + b_2) \bullet (a_3, b_3)
    = \big(a_3 a_2 a_1,\;\; a_3(a_2 b_1 + b_2) + b_3\big)
    = \big(a_3 a_2 a_1,\;\; a_3 a_2 b_1 + a_3 b_2 + b_3\big)
    $$

    $$
    (a_1, b_1) \bullet \big((a_2, b_2) \bullet (a_3, b_3)\big)
    = (a_1, b_1) \bullet (a_3 a_2,\; a_3 b_2 + b_3)
    = \big(a_3 a_2 a_1,\;\; a_3 a_2 b_1 + a_3 b_2 + b_3\big)
    $$

    두 결과가 정확히 일치합니다! 따라서 인접한 쌍 $(1, 2), (3, 4), (5, 6), \dots$ 을 병렬로 먼저 합친 뒤 반씩 줄여 나가는 $O(\log L)$ 트리 알고리즘이 가능합니다.

    2. **Mamba-2의 구조적 상태 공간 이중성(SSD, State Space Duality)**: 만약 대각 행렬 $\bar{A}_k$ 를 스칼라-항등식 $\bar{A}_k = a_k I$ 로 단순화하고 $\mathbf{u}_k = B_k x_k$ 로 쓰면, $y_i = C_i^\top \mathbf{h}_i$ 는 $L \times L$ 하삼각 행렬 곱으로 펼쳐집니다.

    $$
    y_i = \sum_{j=0}^{i} \left(\prod_{m=j+1}^{i} a_m\right) \big(C_i^\top B_j\big) x_j \implies \mathbf{y} = \big(M_{\text{mask}} \odot (C B^\top)\big)\mathbf{x}, \qquad (M_{\text{mask}})_{ij} = \prod_{m=j+1}^{i} a_m \;(i \ge j)
    $$

    여기서 $C$ 를 쿼리 $Q$, $B$ 를 키 $K$, $\mathbf{x}$ 를 밸류 $V$ 로 읽으면 **인과 마스크가 걸린 선형 어텐션(Gated Linear Attention)** 과 수학적으로 완전히 동일한 식이 됩니다! 이를 이용해 Mamba-2는 청크(chunk) 단위로 텐서 코어 행렬 곱(GEMM)을 활용해 속도를 크게 높였습니다([7. 선형 어텐션과 Gated DeltaNet](../../ai/attention/07-linear-attention.md), [9. KDA](../../ai/attention/09-kda.md)).

### 수치 예제 2: 선택적 게이팅 $\Delta_k$ 와 병렬 결합 스캔 추적

스칼라 상태 공간 모델($A = -1,\; B_k = 1,\; C_k = 1$)에 세 토큰 $\mathbf{x} = (2,\; 0.5,\; 3)$ 이 순서대로 들어온다고 합시다.
- $k=1$: 중요한 핵심 토큰 $\to$ $\Delta_1 = \ln 2 \approx 0.693147$
- $k=2$: 무시해야 할 잡음 토큰 $\to$ $\Delta_2 = 0.01$ (매우 작음)
- $k=3$: 새 문맥으로 전환하는 토큰 $\to$ $\Delta_3 = \ln 4 \approx 1.386294$ (매우 큼)

ZOH 공식 $\bar{A}_k = e^{-\Delta_k}$, $\bar{B}_k = \frac{e^{-\Delta_k}-1}{-1}(1) = 1 - e^{-\Delta_k}$, $u_k = \bar{B}_k x_k$ 를 계산하면 다음과 같습니다.

| 시점 $k$ | 입력 $x_k$ | 선택적 $\Delta_k$ | 망각률 $\bar{A}_k = e^{-\Delta_k}$ | 입력 수용률 $\bar{B}_k = 1 - \bar{A}_k$ | 입력 항 $u_k = \bar{B}_k x_k$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $1$ | $2.0$ | $\ln 2$ | $0.5$ | $0.5$ | $1.0$ |
| $2$ | $0.5$ | $0.01$ | $\approx 0.990050$ | $\approx 0.009950$ | $\approx 0.004975$ |
| $3$ | $3.0$ | $\ln 4$ | $0.25$ | $0.75$ | $2.25$ |

1. **순차 재귀 계산** ($h_0 = 0$):
   - $h_1 = 0.5(0) + 1.0 = \mathbf{1.0}$
   - $h_2 = 0.990050(1.0) + 0.004975 = \mathbf{0.995025}$ (잡음 토큰 $x_2=0.5$ 를 거의 무시하고 $h_1 \approx 1.0$ 을 보존!)
   - $h_3 = 0.25(0.995025) + 2.25 = 0.248756 + 2.25 = \mathbf{2.498756}$ (과거를 $1/4$ 로 강하게 감쇠시키고 새 입력 $x_3=3$ 을 크게 반영!)

2. **결합 스캔 연산자 $\bullet$ 검증**:
   먼저 $(1, 2)$ 를 합칩니다.

$$
(a_1, u_1) \bullet (a_2, u_2) = (0.990050 \times 0.5,\;\; 0.990050 \times 1.0 + 0.004975) = (0.495025,\;\; 0.995025)
$$

   두 번째 성분이 $h_2 = 0.995025$ 와 일치합니다. 이제 여기에 $(a_3, u_3) = (0.25, 2.25)$ 를 합성합니다.

$$
(0.495025,\; 0.995025) \bullet (0.25,\; 2.25) = (0.25 \times 0.495025,\;\; 0.25 \times 0.995025 + 2.25) = (0.123756,\;\; 2.498756)
$$

   마찬가지로 순차 계산의 $h_3 = 2.498756$ 과 정확히 일치합니다.

<figure markdown>
![선택적 스텝 크기가 상태 갱신에 주는 효과](images/07-selective-delta.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 선택적 스텝 크기 $\Delta_k$ 의 효과</span>

왼쪽에서 상태는 토큰마다 목표 $x_k$ 를 향해 $\Delta_k$ 만큼만 움직입니다. $\Delta_2 = 0.01$ 인 둘째 토큰은 회색 띠만큼만 진행해 $h$ 가 $1.0$ 에서 $0.995025$ 로 거의 변하지 않습니다. 오른쪽은 $\Delta$ 에 따른 $\bar{A}$ 와 $\bar{B}$ 이고, 점은 세 토큰의 값입니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **트랜스포머 KV 캐시 vs SSM 고정 상태 캐시**: 표준 셀프 어텐션([스케일드 닷 프로덕트 어텐션](../../ai/attention/01-scaled-dot-product.md), [트랜스포머](../../ai/d2l/08-attention-transformer.md))은 토큰이 늘어날수록 모든 과거 키·밸류를 저장하는 KV 캐시가 문맥 길이 $L$ 에 비례($O(L)$)해 폭증합니다([2. 긴 문맥 확장](../../ai/llm-techniques/02-long-context.md), [7. 프리필과 디코드](../../ai/llm-techniques/07-prefill-decode.md)). 반면 SSM/Mamba는 연속 미분방정식의 상태 벡터 $\mathbf{h}_k \in \mathbb{R}^{N \times d}$ 만 유지하므로 생성 시 메모리와 토큰당 FLOPs가 **$O(1)$ 상수**입니다.
2. **선형 어텐션·GDN·KDA와의 통합**: Mamba-2의 SSD 이중성이 보여 주었듯, 지수 감쇠 $a_k = e^{\Delta_k a}$ 를 갖는 대각 SSM은 망각 게이트가 달린 선형 어텐션과 본질적으로 같습니다. [7. 선형 어텐션과 Gated DeltaNet](../../ai/attention/07-linear-attention.md)의 스칼라 망각 게이트 $\alpha_t$ 는 Mamba-2의 스칼라 $a_k$ 에 해당하며, [9. KDA: Kimi Delta Attention](../../ai/attention/09-kda.md)의 채널별 망각 게이트 $\operatorname{Diag}(\alpha_t)$ 는 Mamba의 대각 $\bar{A}_k = \exp(\Delta_k A)$ 와 델타 규칙(rank-1 보정)을 결합한 일반화입니다.
3. **하이브리드 LLM 아키텍처 (Nemotron-H, Kimi Linear)**: 상태 크기 $N$ 이 고정되어 있다는 것은 아무리 HiPPO로 잘 압축해도 $N$ 차원 이상의 **무손실 정확한 문자열 회상(verbatim needle-in-a-haystack recall)** 에는 한계가 있음을 뜻합니다. 이를 해결하기 위해 [NVIDIA Mamba (Nemotron) 계열](../../llm-models/nvidia-mamba.md) 의 Nemotron-H·Nemotron 3는 대부분의 층에 Mamba-2를 배치해 $O(1)$ 캐시 효율을 얻고 소수의 층만 표준 어텐션(또는 [MLA](../../ai/attention/05-mla.md))을 섞는 **하이브리드 구조**를 채택합니다.

---

## 정리

| 모델 패러다임 | 수식 핵심 | 학습 복잡도 | 추론(토큰당) | 기억 및 선택성 |
| :--- | :--- | :---: | :---: | :--- |
| 고전 비선형 RNN | $\mathbf{h}_k = \phi(W_h\mathbf{h}_{k-1} + W_x\mathbf{x}_k)$ | $O(L)$ 순차 | $O(1)$ | 비선형성 때문에 병렬 스캔 불가, 기울기 소실·폭발 취약 |
| LTI SSM (S4 / S4D) | $\mathbf{h}' = A\mathbf{h} + Bx$ (상수 $A, B, C$, HiPPO 초기화) | $O(L\log L)$ (FFT) | $O(1)$ | 장거리 연속 기억 우수하나 **입력 의존적 선택 불가** |
| LTV 선택적 SSM (Mamba) | $\Delta_k, B_k, C_k$ 가 $\mathbf{x}_k$ 의 함수 | $O(L)$ / 깊이 $O(\log L)$ (스캔·SSD) | $O(1)$ | $\Delta_k$ 게이트로 동적 망각·기억 조절 가능 |
| 트랜스포머 어텐션 | $\operatorname{softmax}(QK^\top / \sqrt{d})V$ | $O(L^2)$ | $O(L)$ (KV 캐시) | 임의 위치의 정확한 회상 가능, 긴 문맥 비용 증가 |

이것으로 [1장](01-first-order-ode.md)의 1계 미분방정식과 적분 인자부터 [2장](02-linear-ode-systems.md)–[3장](03-matrix-exponential.md)의 고유모드·행렬 지수, [4장](04-discretization-zoh.md)의 ZOH/쌍선형 이산화, [5장](05-laplace-transfer.md)의 라플라스 전달 함수, [6장](06-nonlinear-stability.md)의 리아푸노프 안정성을 거쳐 [7장](07-ssm-mamba-ai.md)의 **Mamba와 현대 시퀀스 AI** 까지 하나의 수학적 궤적으로 연결했습니다. ([미분방정식 책 목차](index.md))
