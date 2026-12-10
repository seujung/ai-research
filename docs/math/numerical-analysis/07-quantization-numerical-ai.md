---
title: 7. 딥러닝과 LLM 양자화의 수치해석
tags:
  - math
  - numerical-analysis
---

# 7. 딥러닝과 LLM 양자화의 수치해석

1장부터 6장까지 우리는 IEEE 754 부동소수점 표현, 반올림과 상쇄, 조건수, 행렬 분해, 반복법이라는 고전 수치해석의 기둥을 세웠습니다. 오늘날 수백억~수천억 개 파라미터를 가진 거대 언어 모델(LLM)의 학습과 추론은 이 고전 수치해석이 가장 치열하게 부딪히는 최전선입니다. 학습에서는 메모리와 연산 속도를 높이기 위해 32비트 단정밀도(`FP32`) 대신 16비트(`FP16`·`BF16`)와 8비트(`FP8`)를 섞어 쓰는 **혼합 정밀도 학습(mixed-precision training)** 이 표준이 되었고, 추론에서는 가중치와 활성값을 `INT8` 이나 `INT4` 정수 격자로 압축하는 **양자화(quantization)** 없이는 거대 모델을 GPU 메모리에 올리거나 빠르게 디코딩하기 어렵습니다. 이 장에서는 양자화의 **아핀·대칭 격자 사상**, **스케일과 영점 반올림 오차**, **이상치(outlier)로 인한 동적 범위 붕괴**, 그리고 **혼합 정밀도 학습의 언더플로우·흡수(swamping) 방지 원리**를 수치해석의 언어로 정밀하게 해부합니다.

!!! info "원문과 자료"
    - 교재: Cleve Moler, *Numerical Computing with MATLAB* ([공식 챕터 PDF 모음](https://www.mathworks.com/moler/chapters/)), Chapter 1 (*Introduction to MATLAB* — 부동소수점 연산과 정밀도)
    - 참고: David Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, ACM Computing Surveys, Vol. 23, No. 1, 1991 (반올림 오차 모델, 유효 숫자 상쇄 및 흡수)
    - LLM 응용 연결: [양자화(LLM 기법)](../../ai/llm-techniques/09-quantization.md)의 PTQ·QAT·SmoothQuant·GPTQ·FP8/FP4 시스템을 1–6장의 수치해석 이론으로 분석

---

## 1. 균일 양자화의 수치 모델: 대칭 vs. 아핀(비대칭)

실수 $x \in \mathbb{R}$ (실제로는 `FP32` 또는 `BF16` 텐서 원소)를 $b$ 비트 정수 격자($b = 8$ 또는 $b = 4$)로 매핑하는 **균일 양자화(uniform quantization)** 는 [1장](01-floating-point.md)에서 다룬 부동소수점 반올림의 특수한 형태입니다. 다만 부동소수점이 지수에 따라 간격이 2배씩 넓어지는 **로그 간격(logarithmic spacing)** 격자인 반면, 정수 양자화는 전체 구간 $[x_{\min}, x_{\max}]$ 에 걸쳐 간격(스텝 크기, step size) $s > 0$ 이 일정한 **등간격(uniform spacing)** 격자를 사용합니다.

### 대칭 양자화 (Symmetric Quantization)

**대칭 양자화**는 실수 $0$ 을 정수 $0$ 에 고정하고, 음수와 양수 범위를 좌우 대칭으로 자릅니다. $b$ 비트 부호 있는 정수(signed integer)의 표현 범위는 $[-2^{b-1}, 2^{b-1}-1]$ 이지만, 완벽한 대칭을 위해 주로 $q_{\max} = 2^{b-1} - 1$ 을 써서 $[-q_{\max}, q_{\max}]$ 구간(`INT8`: $[-127, 127]$, `INT4`: $[-7, 7]$)을 사용합니다.

$$
s = \frac{\max |x|}{q_{\max}}, \qquad
q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right),\, -q_{\max},\, q_{\max}\right), \qquad
\hat{x} = s \cdot q
$$

- **장점**: 영점(zero-point) 오프셋이 $z = 0$ 이므로 메타데이터가 스케일 $s$ 하나뿐이며, 행렬곱 커널에서 영점 보정 항이 사라져 연산이 매우 빠릅니다.
- **단점**: ReLU/SiLU 이후 활성값이나 비대칭 분포처럼 한쪽 부호에 값이 몰려 있으면 반대쪽 절반($[-q_{\max}, 0)$)의 비트 표현력이 그대로 버려집니다.

### 아핀(비대칭) 양자화 (Affine / Asymmetric Quantization)

**아핀 양자화**는 구간의 최솟값 $x_{\min}$ 과 최댓값 $x_{\max}$ 를 모두 이용해 부호 없는 정수(unsigned integer) 격자 $[0, 2^b - 1]$ (`UINT8`: $[0, 255]$, `UINT4`: $[0, 15]$) 또는 부호 있는 격자 $[-2^{b-1}, 2^{b-1}-1]$ 전체를 낭비 없이 채웁니다. 실수 $0$ 이 매핑되는 정수 위치를 **영점(zero-point)** $z \in \mathbb{Z}$ 라 합니다.

$$
s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \qquad
z = \operatorname{clamp}\!\left(\operatorname{round}\!\left(-\frac{x_{\min}}{s}\right),\, 0,\, 2^b - 1\right)
$$

$$
q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\, 0,\, 2^b - 1\right), \qquad
\hat{x} = s \cdot (q - z)
$$

| 구분 | 정수 격자 (`INT8` / `INT4`) | 스케일 $s$ | 영점 $z$ | 적합한 대상 |
| :--- | :--- | :--- | :--- | :--- |
| **대칭 양자화** | $[-127, 127]$ / $[-7, 7]$ | $\frac{\max |x|}{2^{b-1}-1}$ | $0$ (저장 불필요) | $0$ 중심 대칭 가중치 |
| **아핀 양자화** | $[0, 255]$ / $[0, 15]$ | $\frac{x_{\max} - x_{\min}}{2^b - 1}$ | 정수 $1$ 개 추가 | ReLU·GeLU 활성값, 치우친 블록 가중치 |

---

## 2. 양자화 오차의 분해, 스케일·영점 오차, 정수 행렬곱

### 반올림(입자) 오차 vs. 절단(포화) 오차

임의의 스칼라 $x$ 를 양자화-역양자화한 $\hat{x}$ 의 오차 $\epsilon_q = \hat{x} - x$ 는 **구간 안과 밖**에서 성질이 완전히 다릅니다.

- **절단 오차 (Clipping / Saturation Error)**: $|x| > s \cdot q_{\max}$ (또는 $x \notin [x_{\min}, x_{\max}]$) 인 값은 경계로 잘립니다. 이 영역의 오차는 제한 없이 커질 수 있습니다.
- **반올림/입자 오차 (Rounding / Granularity Error)**: 값이 양자화 구간 안에 있을 때, 가장 가까운 격자점으로 반올림(round-to-nearest)하므로 오차 크기는 항상 절반 간격 이하입니다.

$$
|\hat{x} - x| \le \frac{s}{2} \qquad \text{(구간 내부)}
$$

이 식은 부동소수점 반올림의 절대 오차 상계 $\frac{1}{2}\operatorname{ulp}(x)$ 와 정확히 대응합니다([1장](01-floating-point.md)). 입력이 격자 간격 $s$ 에 비해 충분히 넓게 분포하면 반올림 오차 $\epsilon_q$ 는 $[-s/2, s/2]$ 위의 균등분포로 근사할 수 있으며, 여기서 **비트당 약 $6.02\text{ dB}$ 의 신호 대 양자화 잡음비(SQNR)** 법칙이 나옵니다.

??? note "수식 배경과 전개: 균일 양자화 잡음의 분산 $s^2/12$ 과 1비트당 $6.02\text{ dB}$ SQNR 유도"
    1. **양자화 오차 분산**: 구간 내부에서 반올림 오차 $\epsilon_q = \hat{x} - x$ 가 $[-s/2, s/2]$ 위의 균등분포 $\mathcal{U}(-s/2, s/2)$ 를 따른다고 모형화합시다([확률론 개요](../probability/index.md)). 평균이 $\mathbb{E}[\epsilon_q] = 0$ 이므로 분산(평균 제곱 오차, MSE)은 적분으로 바로 구해집니다.

    $$
    \sigma_q^2 = \mathbb{E}[\epsilon_q^2] = \int_{-s/2}^{s/2} \epsilon^2 \cdot \frac{1}{s} \, d\epsilon = \frac{1}{s} \left[\frac{\epsilon^3}{3}\right]_{-s/2}^{s/2} = \frac{1}{s} \cdot \frac{2 (s/2)^3}{3} = \frac{s^2}{12}
    $$

    2. **신호 대 양자화 잡음비(SQNR)와 비트 수 $b$ 의 관계**: 신호 $x$ 가 구간 $[-M, M]$ 에 균등 분포($\sigma_x^2 = \frac{(2M)^2}{12} = \frac{M^2}{3}$)이거나 피크 대 평균비(crest factor)가 일정하고, $b$ 비트 양자화의 간격이 $s = \frac{2M}{2^b}$ 일 때 잡음 분산은 다음과 같습니다.

    $$
    \sigma_q^2 = \frac{s^2}{12} = \frac{4M^2}{12 \cdot 2^{2b}} = \frac{M^2}{3 \cdot 2^{2b}}
    $$

    따라서 데시벨($\text{dB}$) 단위의 SQNR 은 $10 \log_{10}(\sigma_x^2 / \sigma_q^2)$ 로 계산됩니다.

    $$
    \mathrm{SQNR}_{\mathrm{dB}} = 10 \log_{10}\!\left(\frac{M^2 / 3}{M^2 / (3 \cdot 2^{2b})}\right) = 10 \log_{10}(2^{2b}) = (20 \log_{10} 2)\, b \approx 6.0206 \, b \text{ dB}
    $$

    즉, **양자화 비트를 1비트 줄일 때마다 신호 대 잡음비가 약 $6.02\text{ dB}$ (잡음 에너지 4배 증가)씩 나빠집니다.** 이것이 `INT8`($\approx 48\text{ dB}$) 은 거의 무손실로 작동하지만 `INT4`($\approx 24\text{ dB}$) 로 내려가면 오차가 급격히 민감해지는 근본 이유입니다.

### 영점 반올림 오차와 구간 미세 조정 (Nudging)

아핀 양자화에서 미묘하지만 중요한 수치 문제가 바로 **영점 $z$ 의 반올림 오차**입니다. 합성곱 패딩(zero-padding), ReLU 출력, 어텐션 마스크처럼 **실수 $0.0$ 은 양자화 후에도 반드시 정확한 $0.0$ 으로 복원**되어야 합니다($q(0) = z \implies \hat{x} = s(z - z) = 0$).

그런데 실제 값 $x_{\min}, x_{\max}$ 로 계산한 이상적인 영점 $z_{\mathrm{exact}} = -x_{\min}/s$ 는 대개 정수가 아닙니다. 이를 정수 $z = \operatorname{round}(-x_{\min}/s)$ 로 반올림하고 $\hat{x} = s(q - z)$ 공식을 그대로 유지하면 어떤 일이 벌어질까요?

- 원래 의도했던 표현 가능 범위는 $[x_{\min}, x_{\max}] = [-s z_{\mathrm{exact}},\, s(2^b - 1 - z_{\mathrm{exact}})]$ 였습니다.
- 정수로 반올림된 $z$ 를 고정하면 실제 복원 가능한 범위는 다음과 같이 **어긋나 버립니다.**

$$
[\hat{x}_{\min}, \hat{x}_{\max}] = \left[-s z,\; s(2^b - 1 - z)\right]
$$

- 만약 $z > z_{\mathrm{exact}}$ 방향으로 반올림되면 $\hat{x}_{\max} < x_{\max}$ 가 되어 **최댓값 $x_{\max}$ 부근이 의도치 않게 잘려 나가는(clipping) 현상**이 발생합니다. 반대로 $z < z_{\mathrm{exact}}$ 이면 $\hat{x}_{\min} > x_{\min}$ 이 되어 최솟값 쪽이 잘립니다.
- 이를 막기 위해 실전 라이브러리(PyTorch, TensorRT 등)에서는 $0$ 이 구간 안에 포함되도록 $[x_{\min}, x_{\max}]$ 를 먼저 $\min(0, x_{\min}), \max(0, x_{\max})$ 로 확장한 뒤, $z$ 를 정수로 반올림하고 나면 양 끝점 중 잘리는 쪽을 없애도록 $x_{\min}, x_{\max}$ 를 살짝 넓히는 **구간 미세 조정(nudging)** 을 수행합니다.

### 양자화 행렬곱 전개와 누산기 비트 폭 (INT32)

신경망 추론에서 아핀 양자화된 가중치 $W \in \mathbb{R}^{M \times K}$ 와 활성값 $X \in \mathbb{R}^{K \times N}$ 의 행렬곱 $Y = W X$ 를 실제 하드웨어 정수 연산으로 어떻게 실행하는지 살펴봅시다. 한 출력 원소 $Y_{ij} = \sum_{k=1}^{K} W_{ik} X_{kj}$ 의 양자화 근사 $\hat{Y}_{ij}$ 를 전개하면 네 개의 항으로 갈라집니다.

$$
\hat{Y}_{ij} = \sum_{k=1}^{K} s_W (q_{W, ik} - z_W) \cdot s_X (q_{X, kj} - z_X)
= s_W s_X \left( \sum_{k=1}^{K} q_{W, ik} q_{X, kj} - z_X \sum_{k=1}^{K} q_{W, ik} - z_W \sum_{k=1}^{K} q_{X, kj} + K z_W z_X \right)
$$

??? note "수식 배경과 전개: 아핀 양자화 행렬곱 4항 분해와 INT32 누산기 오버플로우 방지"
    1. **네 항의 계산 비용 분해**: 위 식의 괄호 안 네 항을 각각 봅시다.
       - **항 1** $\sum_{k=1}^{K} q_{W, ik} q_{X, kj}$: 유일한 $O(MNK)$ 행렬곱이지만, 오직 `INT8`/`INT4` 정수 곱셈과 정수 덧셈만으로 수행됩니다.
       - **항 2** $-z_X \sum_{k=1}^{K} q_{W, ik}$: 가중치 행별 합 $\sum_k q_{W, ik}$ 은 추론 전에 **오프라인으로 미리 계산해 둘 수 있는 상수**입니다.
       - **항 3** $-z_W \sum_{k=1}^{K} q_{X, kj}$: 입력 $X$ 가 바뀔 때마다 매번 열별 합 $\sum_k q_{X, kj}$ 를 구해야 하는 **런타임 오버헤드**입니다. 바로 이 항을 없애기 위해 실무에서는 가중치만 대칭 양자화($z_W = 0$)하고 활성값에는 아핀 양자화($z_X \ne 0$)를 쓰는 혼합 조합을 매우 자주 채택합니다!
       - **항 4** $+K z_W z_X$: 스칼라 상수이므로 오프라인 합산이 가능합니다.

    2. **누산기(Accumulator)가 왜 INT32 여야 하는가?**: `INT8` 두 수를 곱하면 최댓값이 $(-128) \times (-128) = 16{,}384$ 이므로 이미 8비트($[-128, 127]$)와 16비트 부호 있는 정수($[-32{,}768, 32{,}767]$)의 절반을 차지합니다. LLM의 은닉 차원 $K = 4096$ 인 내적을 합산하면 최악의 경우 크기가 다음 값에 달합니다.

    $$
    K \cdot 128^2 = 4096 \times 16{,}384 = 2^{12} \times 2^{14} = 2^{26} \approx 6.71 \times 10^7
    $$

    이는 `INT16` 을 완전히 넘어서므로 오버플로우가 발생합니다. 반면 `INT32` 의 최댓값은 $2^{31} - 1 \approx 2.14 \times 10^9$ 이므로 $K$ 가 약 $13$만($K < 2^{31}/2^{14} = 2^{17}$)까지 커져도 정수 덧셈이 **단 1비트의 반올림 오차도 없이 정확히(exact)** 누산됩니다. (이후 마지막에 단 한 번 $s_W s_X$ 를 `FP32` 로 곱해 역양자화합니다.)

### 수치 예제 1: 아핀 vs. 대칭 INT4 양자화와 영점 오차

ReLU 활성값 벡터 $\mathbf{x} = [0.00,\, 0.18,\, 0.58,\, 0.95,\, 1.38,\, 2.80]$ 와 대칭 가중치 벡터 $\mathbf{w} = [-0.60,\, -0.22,\, 0.15,\, 0.48,\, -0.35,\, 0.70]$ 의 내적 $y = \mathbf{w}^\top \mathbf{x} = 1.98040$ 을 4비트 양자화로 계산해 봅시다.

1. **가중치 $\mathbf{w}$ 의 대칭 INT4 양자화 ($q \in [-7, 7]$)**:
   - $s_W = \frac{0.70}{7} = 0.1000$, $z_W = 0$
   - $\mathbf{q}_W = [-6,\, -2,\, 2,\, 5,\, -4,\, 7]$, 복원값 $\hat{\mathbf{w}} = [-0.60,\, -0.20,\, 0.20,\, 0.50,\, -0.40,\, 0.70]$

2. **활성값 $\mathbf{x}$ 의 대칭 INT4 vs. 아핀 UINT4 비교**:
   - **대칭 INT4 ($q \in [-7, 7]$)**: $s_X^{\mathrm{sym}} = \frac{2.80}{7} = 0.4000$. 음수 영역 $[-7, -1]$ 을 전혀 쓰지 못해 간격이 너무 큽니다.
     - $\mathbf{q}_X^{\mathrm{sym}} = [0,\, 0,\, 1,\, 2,\, 3,\, 7]$, 복원값 $\hat{\mathbf{x}}_{\mathrm{sym}} = [0.00,\, 0.00,\, 0.40,\, 0.80,\, 1.20,\, 2.80]$
     - 양자화 MSE: $\mathbf{0.019950}$, 내적 결과 $\hat{y}_{\mathrm{sym}} = 1.96000$ (오차 $0.02040$)
   - **아핀 UINT4 ($q \in [0, 15]$)**: $x_{\min} = 0$, $x_{\max} = 2.80 \implies s_X^{\mathrm{aff}} = \frac{2.80 - 0}{15} \approx 0.1867$, $z_X = 0$.
     - $\mathbf{q}_X^{\mathrm{aff}} = [0,\, 1,\, 3,\, 5,\, 7,\, 15]$, 복원값 $\hat{\mathbf{x}}_{\mathrm{aff}} = [0.00,\, 0.1867,\, 0.5600,\, 0.9333,\, 1.3067,\, 2.8000]$
     - 양자화 MSE: $\mathbf{0.001017}$ (대칭 대비 **19.6배 감소!**)
     - 내적 결과: 정수 곱 합 $\sum q_{W,k} q_{X,k} = 0 + (-2) + 6 + 25 + (-28) + 105 = 106$, $\hat{y}_{\mathrm{aff}} = 0.1000 \times \frac{2.80}{15} \times 106 = 1.97867$ (오차 $\mathbf{0.00173}$, 대칭 대비 약 **11.8배 정확**!)

3. **영점 반올림 오차 확인**: 만약 구간이 $[-0.25, 2.75]$ 라면 $s = \frac{3.00}{15} = 0.20$ 이고 이상적인 영점은 $z_{\mathrm{exact}} = \frac{0.25}{0.20} = 1.25$ 입니다. 이를 정수 $z = \operatorname{round}(1.25) = 1$ 로 반올림하면 실제 복원 격자는 $[-0.20, 2.80]$ 으로 $0.05$ 만큼 오른쪽으로 밀립니다. 따라서 최솟값 $-0.25$ 는 $q = \operatorname{round}(-1.25) + 1 = 0 \implies \hat{x} = -0.20$ 으로 왼쪽 끝에서 절단 오차가 발생하며, 최댓값 쪽 $[2.75, 2.80]$ 영역의 해상도는 낭비됩니다.

<figure markdown>
![대칭 INT4와 아핀 UINT4 양자화의 계단 함수와 오차](images/07-quantization-staircase.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 대칭 INT4와 아핀 UINT4 양자화의 계단 함수와 오차</span>

왼쪽은 원래 값과 복원 값의 관계입니다. 대칭 INT4는 스케일 $s = 0.4$ 로 양수 쪽에 8단계만 쓰고, 아핀 UINT4는 $s \approx 0.1867$ 로 16단계를 모두 씁니다. 오른쪽은 양자화 오차입니다. 반올림 오차는 $\pm s/2$ 안에 머뭅니다. 범위 밖에서는 절단 오차가 선형으로 커집니다. 본문 활성값 6개의 MSE는 대칭이 $0.019950$, 아핀이 $0.001017$ 입니다.
</figcaption>
</figure>

---

## 3. 이상치(Outliers)의 수치적 파괴력과 완화 기법

### 왜 단 하나의 이상치가 모든 비트를 무너뜨리는가?

트랜스포머 기반 LLM이 수십억 파라미터를 넘어서면, 활성값의 특정 은닉 채널 몇 개에서 나머지 값의 수십~수백 배에 달하는 거대한 **이상치(outliers)** 가 일관되게 출현합니다([양자화](../../ai/llm-techniques/09-quantization.md)). 이 현상을 수치해석의 스케일 $s$ 와 실효 비트 관점에서 해석해 봅시다.

정상 값들의 표준편차가 $\sigma$ 인 텐서에 크기 $M = k \sigma$ ($k \gg 1$) 인 이상치가 딱 하나 섞이면, $b$ 비트 대칭 양자화의 스케일은 $s = \frac{k \sigma}{2^{b-1}-1}$ 로 $k$ 배 커집니다. 이때 정상 값들이 실제로 밟게 되는 정수 격자 수준 수는 전체 $2^b$ 개가 아니라 $\frac{2^b}{k}$ 개로 축소됩니다. 즉, **잃어버리는 실효 비트(effective bit loss)** 는 다음과 같습니다.

$$
\Delta b_{\mathrm{loss}} \approx \log_2\!\left(\frac{M}{M_{\mathrm{normal}}}\right) \text{ bits}
$$

예를 들어 `INT8`($8$ 비트) 양자화에서 정상 범위가 $[-1, 1]$ 인데 이상치 $M = 64$ 가 하나 등장하면 $\log_2 64 = 6$ 비트를 잃어, **나머지 $99.9\%$ 의 정상 원소들은 사실상 `INT2`(2비트) 수준의 조악한 해상도로 양자화**됩니다.

??? note "수식 배경과 전개: 이상치의 실효 비트 손실과 SmoothQuant 대각 스케일링 동치성"
    1. **양자화 MSE 의 2차 폭발**: 정상 값 $x \in [-M_0, M_0]$ 만 있을 때의 스케일은 $s_0 = M_0 / q_{\max}$ 이고 반올림 MSE 는 $\sigma_{q,0}^2 = s_0^2 / 12$ 입니다. 이상치 $M = \alpha M_0$ ($\alpha > 1$) 가 들어가면 스케일이 $s = \alpha s_0$ 가 되므로 정상 원소들의 양자화 분산은 제곱으로 폭증합니다.

    $$
    \sigma_q^2 = \frac{(\alpha s_0)^2}{12} = \alpha^2 \sigma_{q,0}^2
    $$

    즉, 이상치가 범위를 $10$ 배 늘리면 정상 원소의 MSE 는 **$100$ 배** 커지고 SQNR 은 $20 \log_{10} 10 = 20\text{ dB}$ 하락합니다.

    2. **SmoothQuant의 대각 스케일링(Diagonal Preconditioning)**: 선형층 연산 $Y = X W$ ($X \in \mathbb{R}^{T \times K}$, $W \in \mathbb{R}^{K \times D}$) 에서 대각행렬 $\Lambda = \operatorname{diag}(s_1, \dots, s_K)$ ($s_j > 0$) 를 중간에 끼워 넣어도 행렬곱의 수학적 결과는 정확히 같습니다.

    $$
    Y = X W = (X \Lambda^{-1})(\Lambda W) = \tilde{X} \tilde{W}
    $$

    여기서 열 단위 스케일 $s_j = \frac{(\max_i |X_{ij}|)^\alpha}{(\max_m |W_{jm}|)^{1-\alpha}}$ ($\alpha \in [0, 1]$, 보통 $\alpha = 0.5$) 를 택하면, $X$ 의 $j$ 번째 채널에 있던 큰 이상치는 $s_j$ 로 나뉘어 작아지고, 상대적으로 평탄했던 $W$ 의 $j$ 번째 행은 $s_j$ 가 곱해져 커집니다. 즉 **선형대수의 대각 전처리(diagonal equilibration)** 로 양자화 난이도를 $X$ 와 $W$ 양쪽에 균등하게 배분하여 두 행렬의 동적 범위(condition)를 동시에 안정화하는 기법입니다.

<figure markdown>
![이상치 하나가 정상 범위의 격자점 수를 줄이는 모습](images/07-outlier-effective-bits.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 이상치 하나가 정상 값의 격자점을 없애는 과정</span>

위쪽은 이상치가 없을 때입니다. 스케일이 $s = 1/127$ 이어서 정상 범위 $[-1, 1]$ 안에 격자점이 255개 있습니다. 아래쪽은 크기 $M = 64$ 인 이상치가 하나 있을 때입니다. 스케일이 $s = 64/127 \approx 0.504$ 로 커져 정상 범위 안의 격자점이 3개만 남습니다.
</figcaption>
</figure>

### 주요 완화 기법의 수치해석적 분류

| 기법 | 핵심 수치 아이디어 | 수학적 근거 |
| :--- | :--- | :--- |
| **그룹별 스케일링 (Per-group)** | 크기 $g$ (예: $g=128$) 블록마다 독립 스케일 $s$ 부여 | 이상치 영향 범위를 $g$ 개 원소로 국소화 ($b_{\mathrm{eff}} = b + b_{\mathrm{meta}}/g$) |
| **혼합 정밀도 분해 (LLM.int8())** | $X W = X_{\mathrm{norm}} W_{\mathrm{norm}} + X_{\mathrm{out}} W_{\mathrm{out}}$ | 행렬곱 분배법칙으로 이상치 열($\sim 0.1\%$)만 FP16 분리 |
| **스케일 이주 (SmoothQuant)** | $Y = (X \Lambda^{-1})(\Lambda W)$ | 가역 대각행렬 변환으로 활성값 동적 범위 압축 |
| **헤시안 가중 양자화 (GPTQ)** | $\min_{\hat{W}} \|W X - \hat{W} X\|_F^2$ | [4장](04-linear-systems-lu-qr.md)의 촐레스키 분해 기반 역헤시안 $H^{-1} = (2XX^\top)^{-1}$ 로 남은 가중치 오차 보상 |

### 수치 예제 2: SmoothQuant 대각 스케일링이 INT4 행렬곱 오차를 줄이는 과정

두 토큰, 두 채널을 가진 입력 $X$ 와 가중치 $W$ 의 행렬곱 $Y = X W$ 를 봅시다. 첫 번째 채널은 활성값에 이상치($10.0, -8.0$)가 있고, 두 번째 채널은 가중치 쪽이 더 큽니다.

$$
X = \begin{bmatrix} 10.0 & 0.2 \\ -8.0 & -0.3 \end{bmatrix}, \qquad
W = \begin{bmatrix} 0.1 & -0.2 \\ 2.0 & 1.5 \end{bmatrix}
\quad \Longrightarrow \quad
Y_{\mathrm{exact}} = \begin{bmatrix} 1.40 & -1.70 \\ -1.40 & 1.15 \end{bmatrix}
$$

1. **단순 텐서 단위 대칭 INT4 양자화 ($q \in [-7, 7]$)**:
   - $s_X = \frac{10.0}{7} \approx 1.4286$, $s_W = \frac{2.0}{7} \approx 0.2857$
   - 2번 채널의 $0.2, -0.3$ 이 $s_X = 1.4286$ 앞에서 모두 $0$ 으로 뭉개지고, 1번 채널 가중치 $0.1$ 도 $0$ 이 됩니다.
   - $\hat{Y}_{\mathrm{naive}} \approx \begin{bmatrix} 0.000 & -2.857 \\ 0.000 & 2.449 \end{bmatrix}$, 프로베니우스 노름 오차 $\|\hat{Y}_{\mathrm{naive}} - Y_{\mathrm{exact}}\|_F = \mathbf{2.6356}$

2. **SmoothQuant ($\alpha = 0.5$) 적용 후 동일 텐서 단위 대칭 INT4**:
   - 채널별 스케일 인자: $s_1 = \sqrt{\frac{10.0}{0.2}} = \sqrt{50} \approx 7.0711$, $s_2 = \sqrt{\frac{0.3}{2.0}} = \sqrt{0.15} \approx 0.3873$
   - 변환된 행렬 $\tilde{X} = X \Lambda^{-1}$ 와 $\tilde{W} = \Lambda W$ 는 최대 절댓값이 모두 $\sqrt{2} \approx 1.4142$ 로 균형을 이룹니다($s_{\tilde{X}} = s_{\tilde{W}} \approx 0.2020$).
   - 그 결과 $\hat{Y}_{\mathrm{smooth}} \approx \begin{bmatrix} 1.633 & -1.633 \\ -1.633 & 1.225 \end{bmatrix}$, 프로베니우스 오차가 **$\mathbf{0.3440}$** 으로 약 **7.7배 감소**합니다!

---

## 4. 혼합 정밀도 학습(Mixed-Precision Training)의 수치해석

추론이 아닌 **학습(training)** 에서는 가중치·활성값·기울기·옵티마이저 상태가 매 스텝 조금씩 변하므로, `INT4` 같은 균일 정수 대신 지수로 동적 범위를 넓게 잡는 **저정밀도 부동소수점(`FP16`, `BF16`, `FP8`)** 과 `FP32` 를 섞어 씁니다([1장](01-floating-point.md)). 이때 부동소수점 산술의 세 가지 고전적 병리 현상을 반드시 제어해야 합니다.

### FP16 vs. BF16 vs. FP8 의 동적 범위와 정밀도

| 형식 | 비트 (부호/지수/가수) | 단위 반올림 $u = 2^{-p}$ | 최솟값(정규수) ~ 최댓값 | 학습 시 주요 수치 이슈 |
| :--- | :---: | :---: | :---: | :--- |
| **`FP32`** | 1 / 8 / 23 | $2^{-24} \approx 5.96 \times 10^{-8}$ | $1.18 \times 10^{-38} \sim 3.40 \times 10^{38}$ | 기준 정밀도 (마스터 가중치·누산기) |
| **`FP16`** | 1 / 5 / 10 | $2^{-11} \approx 4.88 \times 10^{-4}$ | $6.10 \times 10^{-5} \sim 65{,}504$ | 좁은 지수 범위 $\to$ **기울기 언더플로우 / 오버플로우** |
| **`BF16`** | 1 / 8 / 7 | $2^{-8} \approx 3.91 \times 10^{-3}$ | $1.18 \times 10^{-38} \sim 3.39 \times 10^{38}$ | 긴 지수로 언더플로우 회피, **짧은 가수 $\to$ 갱신 흡수** |
| **`FP8 (E4M3)`** | 1 / 4 / 3 | $2^{-4} = 6.25 \times 10^{-2}$ | $2^{-6} \sim 448$ | 매우 좁은 범위 $\to$ 텐서/블록별 스케일링 필수 |

### 문제 1: FP16 기울기 언더플로우와 손실 스케일링 (Loss Scaling)

`FP16` 은 지수가 5비트뿐이라 가장 작은 양의 정규수가 $2^{-14} \approx 6.10 \times 10^{-5}$, 가장 작은 비정규수(subnormal)가 $2^{-24} \approx 5.96 \times 10^{-8}$ 입니다. 딥러닝 역전파에서는 층을 거슬러 올라갈수록 기울기 크기가 $10^{-6} \sim 10^{-9}$ 이하로 작아지는 일이 흔하므로, `FP16` 에서는 기울기가 모두 `0.0` 으로 언더플로우하여 학습이 멈춥니다.

해법은 간단하면서도 우아합니다. 역전파 직전에 손실 함수에 큰 스케일 상수 $S$ (예: $S = 2^{10} \sim 2^{16}$) 를 곱하는 **손실 스케일링(loss scaling)** 입니다. 연쇄 법칙의 선형성에 의해 모든 기울기가 $S$ 배 증폭되어 `FP16` 의 표현 가능한 정규수 구간으로 올라옵니다. 이후 옵티마이저가 가중치를 갱신하기 직전에 `FP32` 에서 $1/S$ 로 다시 나누어 정확히 원래 기울기를 복원합니다(동적 손실 스케일링은 `inf`/`NaN` 오버플로우가 감지되면 $S$ 를 절반으로 줄이고, 일정 스텝 동안 안전하면 $2$ 배씩 키웁니다).

### 문제 2: 가중치 갱신의 흡수(Swamping)와 FP32 마스터 가중치

`BF16` 은 지수가 8비트여서 `FP32` 와 동적 범위가 같으므로 손실 스케일링 없이도 기울기 언더플로우를 겪지 않습니다. 하지만 가수 비트가 7비트($u = 2^{-8} \approx 3.91 \times 10^{-3}$) 로 매우 짧아 [2장](02-rounding-cancellation.md)에서 다룬 **큰 수와 작은 수의 덧셈 흡수(swamping)** 가 치명적으로 나타납니다.

경사하강법 갱신 $w_{t+1} = w_t - \eta g_t$ 에서 $|w_t| \sim 1$ 이고 학습률과 기울기의 곱 $|\eta g_t| \sim 10^{-4} \sim 10^{-3}$ 이면, 두 수의 크기 차이가 너무 커서 반올림 후 $w_t$ 가 아예 변하지 않습니다!

$$
|\eta g_t| < \frac{1}{2} \operatorname{ulp}_{\mathrm{BF16}}(w_t) \quad \Longrightarrow \quad \operatorname{fl}_{\mathrm{BF16}}(w_t - \eta g_t) = w_t
$$

이를 막기 위해 혼합 정밀도 학습에서는 반드시 다음 **세 가지 수치 규칙**을 지킵니다.
1. **FP32 마스터 가중치(Master Weights)**: 순전파·역전파 행렬곱만 `BF16`/`FP16` 으로 빠르게 수행하고, 옵티마이저의 가중치 갱신과 모멘트($m_t, v_t$) 저장은 `FP32` 에서 수행한 뒤 다음 스텝을 위해 `BF16` 으로 캐스팅합니다.
2. **FP32 행렬곱 누산(FP32 Accumulation)**: 텐서 코어에서 $K$ 차원 내적을 합산할 때 중간 누산기는 반드시 `FP32` 를 써서 긴 차원 $K$ 에서의 반올림 오차 누적을 막습니다.
3. **긴 합산과 정규화**: 소프트맥스($\max$ 빼기)와 LayerNorm/RMSNorm 분산 계산은 `FP32` 로 올려 계산하여 유효 숫자 상쇄를 방지합니다([2장](02-rounding-cancellation.md), [정규화 기법](../../ai/llm-techniques/03-normalization.md)).

??? note "수식 배경과 전개: BF16 가중치 갱신에서의 흡수(Swamping) 임계치 계산"
    가중치 $w_t = 1.5$ 가 구간 $[1, 2)$ 에 속할 때 `BF16` 과 `FP32` 의 최소 간격 $\operatorname{ulp}$ 와 흡수 임계치를 비교해 봅시다.

    1. **`BF16` 의 $\operatorname{ulp}(1.5)$**: `BF16` 은 가수 비트가 $7$ 개($p = 8$) 이므로 구간 $[1, 2)$ 에서 인접한 두 부동소수점 수 사이의 간격은 다음과 같습니다.

    $$
    \operatorname{ulp}_{\mathrm{BF16}}(1.5) = 2^{-7} = \frac{1}{128} = 0.0078125
    $$

    가장 가까운 짝수로 반올림(round-to-nearest-even)을 적용할 때 $1.5$ 에서 값이 바뀌려면 적어도 절반 간격 이상 움직여야 합니다.

    $$
    \Delta_{\mathrm{thresh}} = \frac{1}{2} \operatorname{ulp}_{\mathrm{BF16}}(1.5) = 2^{-8} = 0.00390625
    $$

    2. **수치 검증 (수치 예제 3)**: 가중치 $w_0 = 1.5$ 에서 매 스텝 일정한 업데이트 $\eta g = 0.0020$ ($< 0.00390625$) 를 $100$ 번 빼 봅시다.
       - **이론값 / `FP32` 마스터 가중치**: $\operatorname{ulp}_{\mathrm{FP32}}(1.5) = 2^{-23} \approx 1.19 \times 10^{-7}$ 이므로 $0.0020$ 을 거의 손실 없이 누적하여 $100$ 스텝 후 이론값 $w_{100} = 1.5 - 100 \times 0.0020 = 1.3$ 에 매우 가까운 $\mathbf{1.3000026}$ (오차 약 $2.6 \times 10^{-6}$)에 도달합니다.
       - **순수 `BF16` 갱신**: 첫 스텝 $1.5 - 0.0020 = 1.4980$ 은 $1.5$ 와 $1.5 - 2^{-7} = 1.4921875$ 중 $1.5$ 에 더 가까우므로 반올림되어 도로 **$1.5$** 가 됩니다. 다음 스텝도, 100번째 스텝도 여전히 **$1.5$** 에 갇혀 모델이 영원히 학습되지 않습니다!

    3. **함께 확인하는 `FP16` 손실 스케일링 수치**: 만약 역전파 기울기가 $g = 2^{-25} \approx 2.98 \times 10^{-8}$ 이라면 `FP16` 의 최소 비정규수($2^{-24} \approx 5.96 \times 10^{-8}$) 보다 작아 곧바로 `0.0` 으로 사라집니다. 여기에 손실 스케일 $S = 2048 = 2^{11}$ 을 곱하면 $S g = 2^{-14} \approx 6.10 \times 10^{-5}$ 이 되어 `FP16` 의 정규수 구간에 안전하게 안착하며, 갱신 직전 `FP32` 에서 $2048$ 로 나누면 오차 없이 $g = 2^{-25}$ 를 되살릴 수 있습니다.

<figure markdown>
![BF16 가중치 갱신의 흡수와 FP32 마스터 가중치](images/07-bf16-swamping.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> BF16 가중치 갱신의 흡수</span>

가로 회색선은 $[1, 2)$ 구간의 BF16 격자이고 간격은 $2^{-7} = 0.0078125$ 입니다. 갱신량 $\eta g = 0.0020$ 이 간격의 절반 $0.0039$ 보다 작아서 BF16 가중치는 매번 $1.5$ 로 되돌아갑니다. FP32 마스터 가중치는 같은 갱신을 100회 누적해 $1.3000026$ 에 도달합니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **LLM 추론 양자화 파이프라인**: [양자화(LLM 기법)](../../ai/llm-techniques/09-quantization.md)와 [프리필과 디코드](../../ai/llm-techniques/07-prefill-decode.md)에서 다루는 `W4A16`, `W8A8`, `KV 캐시 압축`, `NF4(QLoRA)` 는 모두 본 장의 **아핀/대칭 격자 오차, $6.02\text{ dB/bit}$ SQNR 한계, 그리고 이상치 채널 분리·대각 스케일링**을 실제 GPU 텐서 코어 및 메모리 대역폭 제약에 맞춰 구현한 것입니다.
- **LLM 학습의 안정화 장치들**: [트랜스포머와 어텐션](../../ai/d2l/08-attention-transformer.md) 및 [정규화(RMSNorm/LayerNorm)](../../ai/llm-techniques/03-normalization.md) 에서 `BF16` 순전파 중에도 Softmax 지수 계산과 분산·표준편차 계산만은 `FP32` 로 승격해 계산하는 이유는 [2장](02-rounding-cancellation.md)의 유효 숫자 상쇄와 본 장의 반올림 오차 누적을 막기 위함입니다.
- **옵티마이저와 정밀도**: [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 은 2차 모멘트 $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ 에 제곱항과 매우 작은 $\epsilon = 10^{-8}$ 을 포함하므로, 기울기가 작을 때 `FP16` 에서는 $g_t^2$ 이 즉시 `0` 으로 언더플로우합니다. 따라서 `BF16` 학습이나 `FP8` 학습에서도 옵티마이저 상태와 마스터 가중치는 거의 예외 없이 `FP32` (또는 분산 메모리 절약을 위한 8비트 블록 상태)로 유지합니다.
- **수치해석 7부작의 완결**: [1장](01-floating-point.md)의 IEEE 754 비트 구조, [2장](02-rounding-cancellation.md)의 반올림과 상쇄, [3장](03-condition-number.md)의 조건수, [4장](04-linear-systems-lu-qr.md)의 행렬 분해(GPTQ 헤시안), [5장](05-eigen-svd-iterative.md)의 SVD·직교화, [6장](06-nonlinear-roots-newton.md)의 뉴턴법과 최적화까지 모든 고전 수치해석 원리가 오늘날 LLM 양자화와 혼합 정밀도 학습이라는 단일 공학 문제 안에서 하나로 결합됩니다.

---

## 정리

| 주제 | 핵심 수식 / 수치 기준 | 실전 의미 |
| :--- | :--- | :--- |
| **대칭 vs. 아핀 양자화** | 대칭 $s = \frac{\max|x|}{2^{b-1}-1}$ / 아핀 $s = \frac{x_{\max}-x_{\min}}{2^b-1}, z \in \mathbb{Z}$ | $0$ 중심 가중치는 대칭, 치우친 활성값은 아핀이 비트 활용률 우수 |
| **양자화 잡음과 SQNR** | $\sigma_q^2 \approx \frac{s^2}{12}$, $\mathrm{SQNR} \approx 6.02 b \text{ dB}$ | 1비트 줄일수록 MSE 4배 증가; `INT4` 에선 그룹 스케일링 필수 |
| **이상치와 전처리** | $Y = (X \Lambda^{-1})(\Lambda W)$, $\Delta b_{\mathrm{loss}} \approx \log_2(M/M_0)$ | 이상치 1개가 스케일을 키우면 정상값 해상도 붕괴 $\to$ SmoothQuant·그룹 양자화 |
| **혼합 정밀도 학습** | `FP16` 손실 스케일링 $S \cdot \mathcal{L}$, `BF16` 마스터 `FP32` | 기울기 언더플로우($< 2^{-24}$)와 작은 스텝 흡수($< \frac{1}{2}\operatorname{ulp}$) 방지 |

- 본 책의 기초인 부동소수점과 반올림 오차, 조건수 이론은 [1. 부동소수점 표현과 IEEE 754](01-floating-point.md), [2. 반올림 오차와 상쇄, 안정화 트릭](02-rounding-cancellation.md), [3. 조건수와 수치적 안정성](03-condition-number.md)에서 다시 확인할 수 있습니다.
- GPTQ 의 역헤시안 보정 및 직교화의 수치적 배경은 [4. 선형 연립방정식: LU와 QR 분해](04-linear-systems-lu-qr.md), [5. 고윳값, SVD와 반복 직교화](05-eigen-svd-iterative.md), [6. 비선형 방정식과 뉴턴법](06-nonlinear-roots-newton.md)과 연결됩니다.
- LLM 양자화 기법(GPTQ, AWQ, NF4, FP8, FP4)의 시스템 구현 상세는 [9. 양자화](../../ai/llm-techniques/09-quantization.md)에서, 책 전체 목차는 [수치해석 개요](index.md)에서 이어서 볼 수 있습니다.
