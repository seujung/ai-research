---
title: 9. 양자화
tags:
  - llm
  - quantization
  - ptq
  - qat
  - fp8
  - fp4
---

# 9. 양자화

대형 언어 모델(LLM)의 가중치와 활성값은 기본적으로 16비트 부동소수점(FP16 또는 BF16)으로 저장됩니다.
<strong>양자화(Quantization)</strong>는 이 수를 8비트나 4비트처럼 더 적은 비트의 정수 또는 저정밀도 부동소수점으로 표현해 모델 크기와 메모리 전송량을 줄이는 기법입니다.
품질 손실을 작게 유지하면서 더 작은 GPU에 모델을 올립니다.
동시에 토큰 생성 속도도 높입니다.
이 장은 양자화의 원리와 이상치 문제, PTQ·QAT·QLoRA의 차이를 설명합니다.
이어서 주요 양자화 기법(GPTQ, AWQ, LLM.int8(), SmoothQuant, NF4, FP8, FP4)을 수식과 수치 예시로 다룹니다.

!!! info "이 장에서 쓰는 자료"
    - Dettmers et al., [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339), NeurIPS 2022.
    - Frantar et al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323), ICLR 2023.
    - Xiao et al., [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438), ICML 2023.
    - Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314), NeurIPS 2023.
    - Lin et al., [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978), MLSys 2024.
    - DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), 2024.
    - Open Compute Project, [OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), 2023.
    - `@techwith_ram`, *LLM Quantization in five pages* (2026. 12. 4.).

## 1. 왜 양자화를 쓰는가: 메모리, 대역폭, 수 표현

### 메모리 용량과 디코드 대역폭 병목

모델 매개변수 수를 $N$, 매개변수당 비트 수를 $b$라고 하면 가중치만 저장하는 데 필요한 메모리는 다음과 같습니다.

$$
\text{Memory (Bytes)} = \frac{N \times b}{8}
$$

매개변수 70B(700억 개) 모델을 FP16(16비트, 2바이트)으로 저장하면 가중치만 약 140 GB가 필요합니다.
같은 가중치를 4비트(0.5바이트)로 줄이면 약 35 GB로 줄어 단일 서버 GPU에도 들어갑니다.

양자화는 메모리 용량뿐 아니라 추론 속도도 바꿉니다.
LLM 추론의 디코드 단계는 토큰을 하나씩 만들 때마다 가중치 전체를 HBM에서 읽어 들여야 하는 **메모리 대역폭 한계(memory-bandwidth bound)** 영역입니다([7. Prefill과 Decode](07-prefill-decode.md)).
따라서 가중치 바이트 수가 절반이나 4분의 1로 줄면 HBM 전송량도 함께 줄어 토큰 생성 속도가 빨라집니다.

### 수 표현 형식과 비트 배치

학습과 추론에서 자주 쓰이는 수 표현 형식은 부호(sign), 지수(exponent), 가수(mantissa) 또는 정수(integer) 비트 구성이 다릅니다.

<figure markdown>
![수 표현 형식별 비트 배치와 7B 모델 가중치 메모리](images/t09-bit-layout.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 수 표현 형식별 비트 배치와 7B 모델 가중치 크기</span>

BF16은 FP32와 같은 8비트 지수를 유지해 표현 범위(dynamic range)를 보존하므로 대부분 LLM 학습의 기본 형식으로 쓰입니다.
</figcaption>
</figure>

| 형식 | 비트 구성 (부호/지수/가수) | 7B 가중치 크기 | 주요 용도 |
| --- | --- | --- | --- |
| `FP32` | 1 / 8 / 23 | 28 GB | 마스터 가중치, 옵티마이저 상태 |
| `FP16` | 1 / 5 / 10 | 14 GB | 혼합 정밀도 학습·추론 |
| `BF16` | 1 / 8 / 7 | 14 GB | LLM 기본 사전학습·사후학습 |
| `FP8 (E4M3)` | 1 / 4 / 3 | 7 GB | Hopper 이후 GPU 저정밀도 학습·서빙 |
| `INT8` | 정수 8비트 | 7 GB | W8A8 추론, 드롭인 양자화 |
| `INT4` | 정수 4비트 | 3.5 GB | GPU·로컬 W4A16 추론, QLoRA |

### 무엇을 양자화하는가와 표기법

양자화 대상은 크게 세 가지입니다.

1. **가중치(Weights)**: 학습 후 고정되므로 서빙 전에 한 번만 양자화하면 됩니다. 가장 흔한 대상입니다.
2. **활성값(Activations)**: 입력 토큰마다 값이 달라지므로 동적으로 스케일을 잡거나 보정해야 합니다. 가중치보다 양자화가 어렵습니다.
3. **KV 캐시(KV Cache)**: 긴 문맥과 큰 배치에서 VRAM을 크게 차지하므로 FP8이나 INT8·INT4로 압축해 메모리 한계를 넓힙니다.

양자화 표기는 `W4A16`이나 `W8A8`처럼 가중치(W)와 활성값(A)의 비트 수를 나란히 적습니다.
`W4A16`은 4비트 가중치와 16비트 활성값을 뜻합니다.
`W8A8`은 가중치와 활성값을 모두 8비트로 처리합니다.

## 2. 양자화의 원리: 균일 양자화, 입도, 이상치 문제

### 대칭 양자화와 비대칭 양자화

균일 양자화(uniform quantization)는 연속적인 부동소수점 구간을 일정 간격의 정수 격자에 사상합니다.
<strong>대칭 양자화(symmetric quantization)</strong>는 0을 격자 중심에 두고 블록마다 스케일 $s$ 하나만 둡니다.
$b$비트 부호 있는 정수 범위 $[-2^{b-1}+1,\, 2^{b-1}-1]$를 쓰면 양자화와 역양자화(dequantization)는 다음과 같습니다.

$$
s = \frac{\max |x|}{2^{b-1} - 1}, \qquad
q = \text{clamp}\!\left(\text{round}\!\left(\frac{x}{s}\right),\, -q_{\max},\, q_{\max}\right), \qquad
\hat{x} = s \cdot q
$$

여기서 $q_{\max} = 2^{b-1}-1$이며, 4비트이면 $q_{\max}=7$입니다.

??? note "수식 배경과 전개: 대칭 양자화의 오차 상한 $s/2$"
    **기호와 배경**: 양자화는 $x$ 를 격자 간격 $s$ 로 나누고, 가장 가까운 정수로 반올림하고, 다시 $s$ 를 곱합니다. 오차는 반올림 단계에서만 생깁니다.

    - $s$: 이웃한 두 격자점 사이의 간격(스케일)입니다.
    - $\text{round}(u)$: $u$ 에 가장 가까운 정수입니다. $|\text{round}(u) - u| \le 1/2$ 입니다.
    - $\text{clamp}(u, -q_{\max}, q_{\max})$: $u$ 를 구간 $[-q_{\max}, q_{\max}]$ 안으로 자릅니다.

    **단계별 전개**:

    1. 크기가 가장 큰 원소를 $s$ 로 나누면 정확히 $q_{\max}$ 입니다. 따라서 블록 안의 어떤 값도 clamp에 잘리지 않습니다.

    $$
    \frac{\max|x|}{s} = \max|x|\cdot\frac{2^{b-1} - 1}{\max|x|} = q_{\max}
    $$

    2. clamp가 작동하지 않으므로 $\hat{x} = s\cdot\text{round}(x/s)$ 입니다. 원래 값과의 차이에서 $s$ 를 묶어 냅니다.

    $$
    |\hat{x} - x| = s\left|\text{round}\!\left(\frac{x}{s}\right) - \frac{x}{s}\right| \le \frac{s}{2}
    $$

    3. 아래 수치 예시의 정상 벡터($s = 0.13$)에서 $x = -0.45$ 를 따라갑니다. 오차 $0.06$ 은 상한 $0.065$ 안에 있습니다.

    $$
    \frac{-0.45}{0.13} = -3.46 \ \to\ q = -3 \ \to\ \hat{x} = 0.13 \times (-3) = -0.39
    $$

    4. 상한 $s/2$ 는 $\max|x|$ 에 비례합니다. 이상치가 $\max|x|$ 를 $6.30$ 으로 키우면 $s = 0.9$ 가 되고 상한은 $0.45$ 로 커집니다.

    **직관**: 오차의 크기는 격자 간격의 절반으로 묶입니다. 격자 간격은 가장 큰 값 하나가 정하므로, 이상치가 있으면 모든 원소의 오차 상한이 함께 커집니다.

    - **관련 기초 문서**: [7. 딥러닝과 LLM 양자화의 수치해석](../../math/numerical-analysis/07-quantization-numerical-ai.md), [2. 반올림 오차와 상쇄, 안정화 트릭](../../math/numerical-analysis/02-rounding-cancellation.md)

<strong>비대칭 양자화(asymmetric quantization)</strong>는 영점(zero-point) $z$를 더해 분포가 한쪽으로 치우친 구간(예: ReLU 출력 $[0, 6]$)도 낭비 없이 채웁니다.

$$
s = \frac{x_{\max} - x_{\min}}{2^{b} - 1}, \qquad
z = -\text{round}\!\left(\frac{x_{\min}}{s}\right), \qquad
q = \text{clamp}\!\left(\text{round}\!\left(\frac{x}{s}\right) + z,\, 0,\, 2^{b}-1\right), \qquad
\hat{x} = s \cdot (q - z)
$$

??? note "수식 배경과 전개: 영점 $z$ 가 치우친 구간을 격자에 맞추는 과정"
    **기호와 배경**: 비대칭 양자화는 구간 $[x_{\min}, x_{\max}]$ 를 부호 없는 정수 $0, 1, \ldots, 2^b - 1$ 에 사상합니다. 영점 $z$ 는 실수 0이 대응하는 정수입니다. 구간 $[-1, 3]$ 을 4비트로 양자화해 봅니다.

    - $s$: 격자 간격입니다. 구간 길이를 간격 수 $2^b - 1$ 로 나눕니다.
    - $z$: 영점입니다. $x = 0$ 을 넣으면 $q = z$ 가 나옵니다.
    - 4비트이면 정수 범위는 $0 \sim 15$ 입니다.

    **단계별 전개**:

    1. 스케일을 구합니다. 구간 길이 4를 15칸으로 나눕니다.

    $$
    s = \frac{3 - (-1)}{2^4 - 1} = \frac{4}{15} = 0.2667
    $$

    2. 영점을 구합니다. $x_{\min}/s = -3.75$ 를 반올림하면 $-4$ 입니다.

    $$
    z = -\text{round}\!\left(\frac{-1}{0.2667}\right) = -(-4) = 4
    $$

    3. 구간의 두 끝을 양자화합니다. 가장 작은 값은 0, 가장 큰 값은 15가 되어 16개 수준을 모두 씁니다.

    $$
    x = -1:\ \text{round}(-3.75) + 4 = 0,\qquad x = 3:\ \text{round}(11.25) + 4 = 15
    $$

    4. 중간값 $x = 0.5$ 를 양자화하고 복원합니다. 오차 $0.033$ 은 $s/2 = 0.133$ 보다 작습니다.

    $$
    q = \text{round}(1.875) + 4 = 6,\qquad \hat{x} = 0.2667 \times (6 - 4) = 0.533
    $$

    5. 같은 구간을 대칭 양자화하면 $s = 3/7 = 0.4286$ 입니다. $x = -1$ 은 $q = -2$ 가 되므로 $-7 \sim -3$ 의 다섯 수준은 쓰이지 않습니다.

    **직관**: 영점은 정수 격자를 옆으로 밀어 데이터 구간에 맞춥니다. 버리는 수준이 없으므로 같은 비트 수에서 격자 간격이 더 좁습니다.

    - **관련 기초 문서**: [7. 딥러닝과 LLM 양자화의 수치해석](../../math/numerical-analysis/07-quantization-numerical-ai.md), [1. 부동소수점 표현과 IEEE 754](../../math/numerical-analysis/01-floating-point.md)

### 수치 예시: 이상치 하나가 4비트 격자를 망가뜨리는 과정

8개 원소를 4비트 대칭 양자화($q \in [-7, 7]$, 총 15개 수준)하는 경우를 비교합니다.
정상 벡터 $\mathbf{x}_{\text{norm}}$의 마지막 원소만 `0.91`에서 이상치 `6.30`으로 바꾼 벡터 $\mathbf{x}_{\text{out}}$을 만듭니다.

- **정상 벡터**: $\mathbf{x}_{\text{norm}} = [-0.82,\, -0.45,\, -0.18,\, 0.05,\, 0.21,\, 0.48,\, 0.74,\, 0.91]$
  - 스케일 $s = 0.91 / 7 = 0.1300$
  - 정수 $q = [-6,\, -3,\, -1,\, 0,\, 2,\, 4,\, 6,\, 7]$ (15개 수준 중 8개 사용)
  - 복원값 $\hat{\mathbf{x}} = [-0.78,\, -0.39,\, -0.13,\, 0.00,\, 0.26,\, 0.52,\, 0.78,\, 0.91]$
  - 앞 7개 원소의 평균 제곱 오차(MSE)는 `0.0023`입니다.
- **이상치 포함 벡터**: $\mathbf{x}_{\text{out}} = [-0.82,\, -0.45,\, -0.18,\, 0.05,\, 0.21,\, 0.48,\, 0.74,\, 6.30]$
  - 스케일 $s = 6.30 / 7 = 0.9000$ (정상 대비 6.9배 증가)
  - 정수 $q = [-1,\, 0,\, 0,\, 0,\, 0,\, 1,\, 1,\, 7]$ (15개 수준 중 4개만 사용)
  - 복원값 $\hat{\mathbf{x}} = [-0.90,\, 0.00,\, 0.00,\, 0.00,\, 0.00,\, 0.90,\, 0.90,\, 6.30]$
  - 앞 7개 원소의 MSE는 `0.0700`으로, 정상 분포보다 약 30.8배 커집니다.

<figure markdown>
![4비트 대칭 격자 매핑에서 이상치 영향](images/t09-outlier-collapse.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 4비트 대칭 격자에서 이상치 1개가 유발하는 해상도 붕괴</span>

단 하나의 이상치가 스케일 $s$를 키우면 나머지 값 대부분이 0과 $\pm 1$ 몇 개 수준으로 몰려 원래 정보가 사라집니다.
</figcaption>
</figure>

### 양자화 입도(Granularity)

이상치의 전파 범위를 좁히려면 스케일 $s$를 더 작은 단위로 나누어 계산해야 합니다.

- **텐서 단위(Per-tensor)**: 행렬 전체에 스케일 1개만 둡니다. 구현이 단순하지만 이상치 하나가 행렬 전체 해상도를 떨어뜨립니다.
- **채널 단위(Per-channel)**: 행 또는 열마다 스케일 1개를 둡니다. W8A8이나 INT8 가중치에서 흔히 씁니다.
- **그룹 단위(Per-group)**: 연속된 $g$개(예: $g = 128$) 가중치 블록마다 스케일을 둡니다. 4비트 양자화의 표준 방식입니다.

그룹 크기 $g = 128$일 때 INT4 가중치에 FP16 스케일(16비트)을 붙이면 원소당 유효 비트 수는 $4 + 16/128 = 4.125$비트입니다.
여기에 FP16 영점까지 함께 저장하는 비대칭 양자화에서는 $4 + 32/128 = 4.25$비트가 됩니다.

### 활성값 이상치 문제

가중치 분포는 비교적 고릅니다.
반면 LLM이 일정 규모(약 6.7B)를 넘으면 활성값(activation)의 특정 은닉 채널 몇 개에서 나머지보다 수십 배 큰 값이 일관되게 나타납니다.
어텐션 싱크처럼 특정 위치나 채널에 큰 에너지가 집중되는 현상도 양자화 난이도를 높입니다([8. 어텐션 싱크와 게이트 어텐션](../attention/08-attention-sink-gating.md)).
LLM.int8(), SmoothQuant, AWQ 같은 주요 기법은 대부분 이 활성값 이상치를 다루기 위해 고안되었습니다.

## 3. PTQ, QAT, QLoRA

양자화 모델을 얻는 경로는 두 가지입니다.
학습이 끝난 뒤 변환하는 <strong>사후 양자화(PTQ)</strong>와 학습 과정에 오차를 반영하는 <strong>양자화 인식 학습(QAT)</strong>입니다.

<figure markdown>
![PTQ와 QAT의 양자화 절차 비교](images/t09-ptq-vs-qat.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 사후 양자화(PTQ)와 양자화 인식 학습(QAT)의 흐름 비교</span>

PTQ는 소량의 보정 데이터로 스케일을 맞추고 끝냅니다.
반면 QAT는 순전파에 가짜 양자화를 넣고, 역전파로 가중치를 재적응시킵니다.
</figcaption>
</figure>

### 사후 양자화 (PTQ: Post-Training Quantization)

PTQ는 이미 학습된 모델의 가중치만 변환하므로 재학습이 필요 없습니다.
수백 개 정도의 보정(calibration) 샘플을 통과시켜 활성값 통계나 헤시안을 수집합니다.
이 통계로 그룹별 스케일을 정합니다.
단일 GPU에서도 수 분에서 수 시간 안에 끝나므로 LLM 양자화의 기본 출발점으로 쓰입니다.

### 양자화 인식 학습 (QAT: Quantization-Aware Training)

QAT는 학습 또는 미세조정 중 순전파에서 가중치와 활성값을 둥글게 반올림했다가 다시 푸는 <strong>가짜 양자화(fake quantization)</strong>를 적용합니다.
반올림 함수 $\text{round}(\cdot)$는 계단 함수이므로 거의 모든 지점에서 미분값이 0이어서 역전파 기울기가 끊어집니다.
이를 우회하기 위해 역전파에서는 기울기를 항등 함수처럼 통과시키는 <strong>직통 추정기(STE: Straight-Through Estimator)</strong>를 씁니다.

$$
\hat{w} = s \cdot \text{clamp}\!\left(\text{round}\!\left(\frac{w}{s}\right),\, -q_{\max},\, q_{\max}\right)
$$

$$
\frac{\partial \mathcal{L}}{\partial w} \approx \frac{\partial \mathcal{L}}{\partial \hat{w}} \cdot \mathbf{1}_{\left|\frac{w}{s}\right| \le q_{\max}}
$$

??? note "수식 배경과 전개: 직통 추정기(STE)의 기울기 식이 나오는 과정"
    **기호와 배경**: 손실 $\mathcal{L}$ 은 양자화된 가중치 $\hat{w}$ 로 계산합니다. 학습은 원래 가중치 $w$ 를 갱신해야 하므로, $\hat{w}$ 에서 $w$ 로 기울기를 넘겨야 합니다. 여기서는 스케일 $s$ 를 상수로 둡니다.

    - $\partial\mathcal{L}/\partial\hat{w}$: 역전파로 구한, 양자화된 가중치의 기울기입니다.
    - $\mathbf{1}_{A}$: 조건 $A$ 가 참이면 1, 거짓이면 0인 지시 함수입니다.
    - $u = w/s$: 격자 간격 단위로 잰 가중치입니다.

    **단계별 전개**:

    1. 연쇄 법칙으로 기울기를 두 인자의 곱으로 씁니다.

    $$
    \frac{\partial\mathcal{L}}{\partial w} = \frac{\partial\mathcal{L}}{\partial\hat{w}}\cdot\frac{\partial\hat{w}}{\partial w}
    $$

    2. $\text{round}(u)$ 는 계단 함수입니다. $u$ 를 조금 바꿔도 값이 그대로이므로 도함수가 0입니다. 그대로 계산하면 기울기가 모두 0이 됩니다.

    $$
    \frac{d}{du}\,\text{round}(u) = 0 \quad(\text{거의 모든 } u)
    $$

    3. STE는 역전파에서만 $\text{round}(u)$ 를 $u$ 로 바꿔 계산합니다. 도함수를 1로 두는 것과 같습니다.

    $$
    \hat{w} \approx s\cdot\text{clamp}\!\left(\frac{w}{s},\ -q_{\max},\ q_{\max}\right)
    $$

    4. 이 근사식을 $w$ 로 미분합니다. 범위 안에서는 $s \cdot (1/s) = 1$ 이고, 범위 밖에서는 clamp가 상수이므로 0입니다.

    $$
    \frac{\partial\hat{w}}{\partial w} \approx \mathbf{1}_{\left|\frac{w}{s}\right| \le q_{\max}}
    $$

    5. 1단계 식에 넣으면 본문의 식이 됩니다.

    **직관**: 순전파는 반올림한 값을 쓰고, 역전파는 반올림이 없었던 것처럼 기울기를 그대로 통과시킵니다. 범위를 벗어나 잘린 가중치만 기울기를 받지 않습니다.

    - **관련 기초 문서**: [3. 다변수 연쇄 법칙과 역전파](../../math/matrix-calculus/03-chain-rule-backprop.md), [7. 자동 미분과 딥러닝 적용](../../math/matrix-calculus/07-autodiff-deep-learning.md), [7. 딥러닝과 LLM 양자화의 수치해석](../../math/numerical-analysis/07-quantization-numerical-ai.md)

QAT는 한 번의 학습 비용이 듭니다.
하지만 PTQ로 품질이 크게 떨어지는 3비트 이하 초저비트나 네이티브 저정밀도 모델에서 높은 정확도를 유지합니다.

| 구분 | PTQ | QAT |
| --- | --- | --- |
| 추가 학습 | 없음 | 필요 (미세조정 또는 사전학습) |
| 필요 데이터 | 소량 보정 세트 (수백 샘플) | 대규모 학습 데이터 |
| 소요 시간 | 수 분 ~ 수 시간 (단일 GPU 가능) | 수 시간 ~ 수 일 (학습 클러스터) |
| 적합한 비트 | 8비트, 4비트 | 4비트 고품질, 3비트 이하, 네이티브 FP4 |

### QLoRA: 양자화된 기반 모델 위의 파인튜닝

**QLoRA**(Dettmers et al., 2023)는 기반 모델 가중치를 4비트 <strong>NF4(NormalFloat 4)</strong>로 동결하고, 그 위에 16비트(BF16) LoRA 어댑터만 붙여 학습합니다.
순전파 때 4비트 가중치를 즉석에서 BF16으로 역양자화해 LoRA 출력과 더합니다.

$$
Y = \text{dequantize}(W_{\text{NF4}}) X + B A X
$$

NF4는 사전학습된 신경망 가중치가 0 중심 정규분포 $\mathcal{N}(0, \sigma^2)$를 따른다는 점에 착안한 비균일 4비트 자료형입니다.
균일 격자 대신 표준정규분포의 분위수 함수 $Q_X$를 씁니다.
16개 구간이 같은 확률 질량을 갖도록 격자점을 배치합니다.
또한 QLoRA는 블록 크기 64의 FP32 스케일 상수($c_1$, 원소당 0.5비트 오버헤드)를 다시 8비트로 양자화하는 <strong>이중 양자화(Double Quantization)</strong>를 도입했습니다.
256블록마다 32비트 2차 스케일을 두어 스케일 오버헤드를 원소당 $8/64 + 32/(64 \times 256) \approx 0.127$비트로 줄였습니다.
이 조합으로 65B 모델의 파인튜닝을 단일 48 GB GPU에서 수행할 수 있게 되었습니다.

### 양자화 후 추가 학습이 필요한가

8비트(`FP8`, `INT8`)와 4비트(`AWQ`, `GPTQ`, `GGUF Q4_K_M`) PTQ는 대부분 추가 학습 없이 바로 서빙합니다.
소량 보정 데이터로 스케일만 맞추면 실무 과제에서 품질 손실이 작기 때문입니다.

추가 학습이 필요한 경우는 크게 세 가지입니다.

1. **3비트 이하 초저비트**: PTQ만으로 품질이 크게 떨어지므로 QAT로 가중치를 재적응시킵니다.
2. **4비트에서 16비트 수준 품질 유지**: Gemma 3, GLM-5, Kimi K2 Thinking처럼 사후 학습 단계에 INT4 QAT를 적용해 손실을 줄입니다.
3. **특정 도메인 성능 회복**: PTQ 후 코딩이나 수학 같은 목표 과제 정확도가 허용치 아래로 떨어지면 회복 학습으로 보완합니다.

정수로 바뀐 가중치 자체를 직접 미분해 업데이트하지는 않습니다.
추가 학습은 두 가지 방식 중 하나를 씁니다.
하나는 16비트 마스터 가중치에 STE를 적용하는 **QAT**입니다.
다른 하나는 4비트 기반 모델을 동결한 뒤 16비트 LoRA 어댑터만 짧게 학습하는 **QLoRA 회복 학습**입니다.

실무에서는 먼저 PTQ로 변환해 목표 과제 정확도를 측정합니다.
품질 하락이 허용 범위를 넘을 때만 회복 학습이나 QAT를 적용하는 순서가 비용 면에서 유리합니다.

## 4. 주요 양자화 기법과 배포 형식

실무에서 만나는 대표 기법 6가지의 핵심 아이디어와 적용 대상을 비교합니다.

| 기법 | 비트 폭 | 보정 데이터 | 핵심 아이디어 | 주된 용도 |
| --- | --- | --- | --- | --- |
| `LLM.int8()` | 8비트 | 불필요 | 이상치 특성 채널을 분리해 16비트로 유지 | 드롭인 8비트 추론 |
| `GPTQ` | 3~4비트 | 필요 | 열 단위 반올림 오차를 헤시안 역행렬로 보상 | GPU 서빙 (W4A16) |
| `AWQ` | 4비트 | 필요 | 활성값 크기로 상위 ~1% 중요 가중치 보호 스케일링 | GPU 서빙 (W4A16) |
| `SmoothQuant` | W8A8 | 필요 | 활성값 이상치 난이도를 가중치로 이전 | 빠른 INT8 텐서 코어 커널 |
| `NF4` | 4비트 | 불필요 | 정규분포 분위수에 맞춘 16단계 비균일 격자 | QLoRA 파인튜닝 |
| `GGUF k-quants` | 2~8비트 | 선택적 | 블록별 혼합 비트 폭 (`Q4_K_M` 등) | CPU, 노트북, Mac 로컬 추론 |

### 가중치 전용 양자화: GPTQ와 AWQ

**GPTQ**(Frantar et al., 2022)는 Optimal Brain Surgeon(OBS) 이론에 기반한 2차 근사 PTQ입니다.
층의 출력 오차 $\|WX - \tilde{W}X\|_2^2$를 최소화하기 위해 입력 활성값의 헤시안 $H = 2XX^T$를 구합니다.
그다음 가중치를 열 단위로 양자화할 때 생긴 오차를 아직 양자화하지 않은 나머지 열에 분배해 상쇄합니다.

$$
\delta_F = -\frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}} \cdot H^{-1}_{:, q}
$$

??? note "수식 배경과 전개: 헤시안 $2XX^T$ 와 보상 벡터 $\delta_F$ 읽는 법"
    **기호와 배경**: GPTQ는 가중치 행렬의 행 하나씩을 따로 다룹니다. 행 $w$ 를 $w + \delta$ 로 바꿀 때 출력 오차가 $\delta$ 의 어떤 함수인지 먼저 구합니다.

    - $w$: 가중치 행렬의 한 행(가로 벡터)입니다. $\delta$: 그 행에 더하는 변화량입니다.
    - $X$: 보정 데이터의 입력 활성값을 모은 행렬입니다.
    - $w_q$: 지금 양자화하는 $q$ 번째 가중치입니다. $\text{quant}(w_q)$: 가장 가까운 격자점입니다.
    - $[H^{-1}]_{qq}$, $H^{-1}_{:,q}$: 역헤시안의 $q$ 번째 대각 원소와 $q$ 번째 열입니다.

    **단계별 전개**:

    1. 행 하나의 출력 오차를 $\delta$ 로 씁니다. 원래 출력 $wX$ 가 지워집니다.

    $$
    \|wX - (w + \delta)X\|_2^2 = \|\delta X\|_2^2 = \delta\,XX^T\,\delta^T
    $$

    2. 이 식은 $\delta$ 의 2차식입니다. 두 번 미분하면 헤시안이 나옵니다.

    $$
    H = 2XX^T
    $$

    3. $\delta_F$ 의 $q$ 번째 성분을 봅니다. 열 $H^{-1}_{:,q}$ 의 $q$ 번째 원소는 $[H^{-1}]_{qq}$ 이므로 분모와 약분됩니다.

    $$
    [\delta_F]_q = -\frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}}\cdot[H^{-1}]_{qq} = \text{quant}(w_q) - w_q
    $$

    4. 따라서 갱신한 $q$ 번째 가중치는 정확히 격자점이 됩니다.

    $$
    w_q + [\delta_F]_q = \text{quant}(w_q)
    $$

    5. 다른 성분 $j \ne q$ 는 $[H^{-1}]_{jq}$ 에 비례해 움직입니다. 이 이동이 $q$ 번째 열의 반올림 오차를 상쇄하는 보상입니다.

    $$
    [\delta_F]_j = -\big(w_q - \text{quant}(w_q)\big)\cdot\frac{[H^{-1}]_{jq}}{[H^{-1}]_{qq}}
    $$

    6. $H$ 가 대각 행렬이면 $[H^{-1}]_{jq} = 0$ 입니다. 보상이 없으므로 단순 반올림과 같아집니다.

    **직관**: 입력 채널끼리 상관이 있으면, 한 가중치의 반올림 오차를 상관된 다른 가중치를 조금 움직여 메울 수 있습니다. 역헤시안의 비대각 원소가 그 비율을 알려 줍니다.

    - **관련 기초 문서**: [5. 헤시안 행렬과 2차 테일러 근사](../../math/matrix-calculus/05-hessian-taylor.md), [4. 선형 연립방정식: LU와 QR 분해](../../math/numerical-analysis/04-linear-systems-lu-qr.md), [7. 딥러닝과 LLM 양자화의 수치해석](../../math/numerical-analysis/07-quantization-numerical-ai.md)

**AWQ**(Lin et al., 2023)는 일부 핵심 가중치만 출력 품질에 결정적이라는 관찰에서 출발합니다.
입력 활성값이 큰 채널에 연결된 상위 약 1% 가중치(salient weights)의 양자화 오차를 줄이면 전체 품질을 크게 지킬 수 있습니다.
AWQ는 중요 가중치를 별도 FP16으로 분리하지 않습니다.
대신 채널별 스케일 $s$로 가중치를 키우고, 입력 활성값을 같은 비율로 나눕니다.

$$
Y = XW = (X \oslash s)(s \odot W), \qquad s = \bar{x}^{\alpha}\quad (\alpha \in [0, 1])
$$

가중치에 $s > 1$을 곱하면 해당 채널 가중치의 상대적 반올림 오차가 줄어들고, $\alpha$는 소량 보정 데이터에서 그리드 탐색으로 찾습니다.

작은 4×4 가중치 행렬과 16샘플 입력(채널 0 평균 크기 1.901, 나머지 채널 0.319~0.432)으로 3비트 대칭 양자화를 비교합니다.
출력 제곱 오차 $\|WX - \tilde{W}X\|_2^2$는 다음과 같습니다.

| 기법 | 출력 제곱 오차 ($\|WX - \tilde{W}X\|_2^2$) | 비고 |
| --- | --- | --- |
| 단순 반올림 (`RTN`) | `1.1705` | 오차 보상 없음 |
| `GPTQ` (열 단위 OBS 보상) | `0.8921` | 단순 반올림 대비 23.8% 감소 |
| `AWQ` ($\alpha = 0.15$) | `0.3967` | 핵심 채널 보호로 66.1% 감소 |

### 활성값 처리: LLM.int8()과 SmoothQuant

활성값까지 8비트로 줄이려면(W8A8) 특정 채널에 몰린 이상치를 해결해야 합니다.

**LLM.int8()**(Dettmers et al., 2022)은 활성값 열의 최댓값이 임계값(예: $|X_{:, i}| > 6$)을 넘는 이상치 차원 집합 $\mathcal{I}_{\text{out}}$을 분리해 FP16으로 계산합니다.
나머지 99.9% 일반 차원만 INT8 행렬 곱으로 처리한 뒤 합칩니다.

$$
Y = XW = X_{\text{out}} W_{\text{out}} + \text{dequantize}(X_{\text{int8}}\, W_{\text{int8}})
$$

별도 보정 없이 바로 쓸 수 있지만, 분해 연산 오버헤드 때문에 추론 속도는 FP16보다 느릴 수 있습니다.

**SmoothQuant**(Xiao et al., 2022)는 정적 분포를 가진 가중치가 동적인 활성값보다 양자화하기 훨씬 쉽다는 점에 주목합니다.
채널별 스케일 $s_j$로 활성값을 나누고 가중치에 곱해 양자화 난이도를 가중치 쪽으로 옮깁니다.

$$
\hat{X} = X \operatorname{diag}(s)^{-1}, \qquad \hat{W} = \operatorname{diag}(s) W, \qquad
s_j = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}}
$$

기본값 $\alpha = 0.5$를 쓰면 활성값과 가중치가 난이도를 절반씩 나누어 갖습니다.
두 행렬 모두 순수 INT8 텐서 코어 커널로 빠르게 곱할 수 있습니다.

??? note "수식 배경과 전개: 스케일을 옮겨도 출력이 같고, $\alpha = 0.5$ 에서 범위가 같아지는 이유"
    **기호와 배경**: SmoothQuant는 채널 $j$ 의 활성값을 $s_j$ 로 나누고, 그 채널에 곱해지는 가중치에 $s_j$ 를 곱합니다. 출력이 그대로인지와, 두 쪽의 최댓값이 어떻게 바뀌는지 확인합니다.

    - $X_j$: 활성값 행렬의 $j$ 번째 열(입력 채널 $j$)입니다. $W_j$: 가중치 행렬의 $j$ 번째 행입니다.
    - $\operatorname{diag}(s)$: 대각선에 $s_1, s_2, \ldots$ 를 둔 대각 행렬입니다.
    - $\max(|X_j|)$, $\max(|W_j|)$: 채널 $j$ 에서 크기가 가장 큰 원소입니다. 양자화 스케일을 정하는 값입니다.

    **단계별 전개**:

    1. 변환한 두 행렬을 곱합니다. 가운데의 $\operatorname{diag}(s)^{-1}\operatorname{diag}(s)$ 가 단위 행렬이 됩니다.

    $$
    \hat{X}\hat{W} = X\operatorname{diag}(s)^{-1}\operatorname{diag}(s)\,W = XW
    $$

    2. 채널 $j$ 의 최댓값은 활성값 쪽에서 $s_j$ 로 나뉘고, 가중치 쪽에서 $s_j$ 배가 됩니다.

    $$
    \max(|\hat{X}_j|) = \frac{\max(|X_j|)}{s_j},\qquad \max(|\hat{W}_j|) = s_j\cdot\max(|W_j|)
    $$

    3. $\alpha = 0.5$ 이면 $s_j = \sqrt{\max(|X_j|)/\max(|W_j|)}$ 입니다. 2단계 식에 넣으면 두 최댓값이 같아집니다.

    $$
    \max(|\hat{X}_j|) = \max(|\hat{W}_j|) = \sqrt{\max(|X_j|)\cdot\max(|W_j|)}
    $$

    4. 이상치 채널을 $\max(|X_j|) = 16$, $\max(|W_j|) = 0.25$ 로 두고 계산합니다. 64배 차이 나던 두 범위가 모두 2가 됩니다.

    $$
    s_j = \frac{\sqrt{16}}{\sqrt{0.25}} = 8,\qquad \max(|\hat{X}_j|) = \frac{16}{8} = 2,\qquad \max(|\hat{W}_j|) = 8 \times 0.25 = 2
    $$

    **직관**: 곱은 그대로 두고 크기만 한쪽에서 다른 쪽으로 옮깁니다. AWQ의 식 $(X \oslash s)(s \odot W)$ 도 같은 항등식을 씁니다.

    - **관련 기초 문서**: [7. 딥러닝과 LLM 양자화의 수치해석](../../math/numerical-analysis/07-quantization-numerical-ai.md), [4. 노름과 거리 공간, 완비성](../../math/real-analysis/04-norms-metric-spaces.md)

### 배포 형식과 최신 하드웨어 저정밀도 (GGUF, FP8, MXFP4, NVFP4)

- **GGUF k-quants**: `llama.cpp` 생태계의 파일 형식으로, CPU·노트북·Mac(Apple Silicon) 통합 메모리 환경에 맞춰 설계되었습니다. `Q4_K_M`은 어텐션·출력 투영 등 민감한 텐서에 5~6비트를, 나머지 FFN 가중치에 4비트를 배정하는 혼합 비트 폭 형식입니다.
- **FP8 블록 양자화 (DeepSeek-V3)**: Hopper GPU부터 FP8 텐서 코어가 내장되면서 671B MoE 모델의 네이티브 FP8(E4M3) 사전학습에 쓰였습니다. DeepSeek-V3는 이상치 영향을 막기 위해 활성값은 `1×128` 타일로, 가중치는 `128×128` 블록으로 묶어 각각 스케일을 두었습니다.
- **MXFP4와 NVFP4**: 4비트 부동소수점(E2M1: 부호 1, 지수 2, 가수 1)은 정수 균일 격자보다 0 근처 해상도가 높고 넓은 범위를 표현합니다. OCP 표준 **MXFP4**는 32원소 블록마다 8비트 지수 스케일(E8M0)을 공유합니다. NVIDIA Blackwell의 **NVFP4**는 16원소 블록에 FP8 E4M3 스케일을 붙여 더 촘촘하게 정밀도를 유지합니다.

## 5. 트레이드오프와 선택 기준

비트 수를 낮출수록 가중치 메모리는 직선으로 줄어들지만, 품질 손실은 약 4비트 지점까지 완만하다가 3비트 이하부터 급격히 커집니다.

<figure markdown>
![비트 수에 따른 7B 가중치 메모리와 품질 손실 추세](images/t09-tradeoff-curve.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 4.</b> 비트 폭에 따른 7B 모델 메모리(GB)와 품질 손실 추세</span>

4~5비트 구간이 메모리 절감과 품질 보존 사이의 균형점(sweet spot)입니다.
</figcaption>
</figure>

### 비트 폭별 경험 법칙

- **8비트 (FP8, INT8)**: 대부분 모델에서 16비트 대비 품질 손실이 거의 없습니다.
- **4비트 (GPTQ, AWQ, NF4, Q4_K_M)**: 작은 품질 하락이 있으나 실무 과제에서는 차이를 구별하기 어려운 경우가 많습니다.
- **3비트 이하**: 뚜렷한 품질 저하가 나타나며, 특히 매개변수 수가 작은 모델일수록 타격이 큽니다.

### 환경별 선택 기준

| 실행 환경 | 권장 기법·형식 | 이유 |
| --- | --- | --- |
| 데이터센터 GPU (Hopper 이전 / 일반) | `AWQ` 또는 `GPTQ` (4비트) | W4A16 고속 디코드 커널, VRAM 4배 절감 |
| 최신 GPU (Hopper / Blackwell) | `FP8` (E4M3), `NVFP4` | 하드웨어 네이티브 텐서 코어 가속 |
| CPU, 노트북, Mac 로컬 실행 | `GGUF` (`Q4_K_M`, `Q5_K_M`) | 메모리 대역폭 효율, 혼합 정밀도 안정성 |
| 단일 GPU 파인튜닝 | `QLoRA` (`NF4` + 16비트 LoRA) | 4비트 기반 모델 동결로 VRAM 대폭 절감 |

### 측정 시 주의점

퍼플렉서티(perplexity)는 빠른 1차 점검 지표일 뿐입니다.
양자화는 코딩, 수학 추론, 긴 문맥 검색처럼 민감한 과제에서 먼저 흔들릴 수 있으므로 실제 목표 과제 정확도를 함께 재야 합니다.
또한 메모리 크기만 줄어든 형식이라도 대상 하드웨어에 최적화된 역양자화·행렬곱 커널(예: Marlin, CUTLASS)이 없으면 추론 속도가 느려집니다.
따라서 **정확도·초당 토큰 수(TPS)·메모리 사용량** 세 가지를 함께 측정해야 합니다.

## 6. 코드로 보기

그룹 단위 양자화, SmoothQuant 채널 스케일링, QAT용 직통 추정기(STE) 가짜 양자화의 핵심 연산을 PyTorch로 나타냅니다.

```python
import torch
import torch.nn as nn


def quantize_groupwise(
    w: torch.Tensor, bits: int = 4, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """가중치 텐서를 group_size 단위로 대칭 정수 양자화합니다."""
    orig_shape = w.shape
    w_flat = w.reshape(-1, group_size)
    qmax = 2 ** (bits - 1) - 1
    scale = w_flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(w_flat / scale), -qmax, qmax).to(torch.int8)
    return q, scale, orig_shape


def dequantize_groupwise(
    q: torch.Tensor, scale: torch.Tensor, orig_shape: tuple[int, ...]
) -> torch.Tensor:
    """정수 가중치와 그룹 스케일로 부동소수점 텐서를 복원합니다."""
    return (q.float() * scale).reshape(orig_shape)


def smoothquant_scale(
    x: torch.Tensor, w: torch.Tensor, alpha: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """활성값 이상치 난이도를 가중치로 옮기는 채널별 스케일을 계산합니다."""
    # x: (N, C_in), w: (C_out, C_in)
    x_max = x.abs().amax(dim=0).clamp(min=1e-5)
    w_max = w.abs().amax(dim=0).clamp(min=1e-5)
    s = x_max.pow(alpha) / w_max.pow(1.0 - alpha)
    return x / s.unsqueeze(0), w * s.unsqueeze(0), s


class FakeQuantSTE(torch.autograd.Function):
    """순전파에서는 반올림 오차를 모사하고 역전파에서는 기울기를 직통 전달합니다."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, bits: int = 4) -> torch.Tensor:
        qmax = 2 ** (bits - 1) - 1
        scale = w.abs().amax().clamp(min=1e-8) / qmax
        ctx.save_for_backward(w, scale)
        ctx.qmax = qmax
        q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        w, scale = ctx.saved_tensors
        # 표현 범위를 벗어난 가중치는 기울기를 0으로 막아 클리핑을 반영합니다.
        mask = (w.abs() <= ctx.qmax * scale).to(grad_output.dtype)
        return grad_output * mask, None
```

## 7. 주요 모델 계열의 양자화 적용

주요 오픈 모델 계열이 학습과 배포에 채택한 양자화·저정밀도 전략은 다음과 같습니다.

| 모델 계열 | 학습 정밀도 | 배포·QAT 전략 | 특징 |
| --- | --- | --- | --- |
| **Gemma** | BF16 | QAT INT4 공식 배포 (Gemma 3) | 27B 모델 VRAM을 54 GB에서 약 14.1 GB로 축소 |
| **DeepSeek** | FP8 E4M3 (V3) | 블록 단위 FP8 (`1×128`, `128×128`), V4 전문가 FP4 | 초대형 671B MoE 네이티브 FP8 사전학습 완료 |
| **Qwen** | BF16 | GPTQ·AWQ·GGUF·FP8 공식 체크포인트 제공 | 소형부터 대형까지 다양한 배포 형식 지원 |
| **GLM** | BF16 / FP8 | SFT 단계 INT4 QAT 적용 (GLM-5), 인덱서 FP8 캐시 | 긴 문맥 인덱서 키 FP8 저장으로 캐시 절감 |
| **Kimi** | BF16 / FP8 | MoE INT4 QAT (K2 Thinking·K2.5), MXFP4·MXFP8 QAT (K3) | INT4 QAT로 생성 속도 약 2배 향상 보고 |
| **NVIDIA Mamba** | FP8 (Nemotron-H), NVFP4 (Nemotron 3) | 네이티브 NVFP4 사전학습 (Super·Ultra) | 첫 그래디언트 갱신부터 4비트 부동소수점 학습 |
