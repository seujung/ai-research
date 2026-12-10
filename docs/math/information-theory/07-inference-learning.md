---
title: 7. 정보 이론과 머신러닝·LLM
tags:
  - math
  - information-theory
---

# 7. 정보 이론과 머신러닝·LLM

MacKay 교재의 제목인 *Information Theory, Inference, and Learning Algorithms* 가 말해 주듯, **데이터 압축(정보 이론), 확률 추론(통계), 신경망 학습(머신러닝)** 은 서로 다른 세 분야가 아니라 같은 수학적 원리의 세 가지 얼굴입니다. 오늘날의 거대 언어 모델(LLM) 역시 첫 토큰부터 마지막 토큰까지 정보 이론으로 움직입니다. 사전 학습(pretraining)은 훈련 데이터의 **교차 엔트로피**를 줄여 가장 짧은 코드 길이로 압축하는 과정이고, 모델 품질을 재는 **퍼플렉서티(perplexity)** 는 그 코드 길이의 지수 함수이며, 추론 가속을 위한 **양자화(quantization)** 는 비트율(bit-rate)과 왜곡의 균형을 맞추고, 사후 학습(RLHF·RLVR)의 **KL 제어**는 앞 장에서 배운 변분 자유 에너지 최소화를 정책 공간에 그대로 적용한 결과입니다.

!!! info "원문과 자료"
    - 교재: David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003, [공식 무료 PDF](http://www.inference.phy.cam.ac.uk/mackay/itila/)), Chapter 5–6 (*Source Coding*, *Stream Codes*), Chapter 28 (*Occam's Razor and Model Comparison*), Chapter 39–41 (*Single Neuron*, *Neural Networks*)
    - 핵심 연결: 1장–6장에서 다룬 엔트로피, 크래프트·소스 부호화 정리, 교차 엔트로피, KL 발산, 변분 자유 에너지를 현대 머신러닝과 LLM 파이프라인으로 통합

---

## 1. 교차 엔트로피 손실과 MLE 동치성

### 최대우도추정(MLE)에서 교차 엔트로피 손실로

유한 데이터셋 $\mathcal{D} = \{x^{(1)}, \dots, x^{(N)}\}$ 이 미지의 참 분포 $p_{\mathrm{data}}(x)$ 에서 독립 항등 분포(i.i.d.)로 추출되었다고 합시다. 파라미터 $\theta$ 를 가진 모델 $p_\theta(x)$ 를 데이터에 맞추는 **최대우도추정(Maximum Likelihood Estimation, MLE)** 은 데이터의 전체 로그 우도를 최대화합니다([통계적 추론 4장](../statistical-inference/index.md)).

$$
\hat{\theta}_{\mathrm{MLE}} = \arg\max_\theta \sum_{i=1}^{N} \log p_\theta(x^{(i)}) = \arg\min_\theta \left(-\frac{1}{N} \sum_{i=1}^{N} \log p_\theta(x^{(i)})\right)
$$

이제 데이터의 경험적 분포(empirical distribution)를 $\hat{p}(x) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}[x = x^{(i)}]$ 로 쓰면, 평균 음의 로그 우도(Negative Log-Likelihood, NLL)는 [3장](03-cross-entropy-kl.md)에서 정의한 **교차 엔트로피(cross-entropy)** $H(\hat{p}, p_\theta)$ 와 정확히 일치합니다.

$$
\mathcal{L}_{\mathrm{CE}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(x^{(i)}) = -\sum_x \hat{p}(x) \log p_\theta(x) = H(\hat{p}, p_\theta)
$$

여기에 [3장](03-cross-entropy-kl.md)의 분해 항등식 $H(\hat{p}, p_\theta) = H(\hat{p}) + D_{\mathrm{KL}}(\hat{p} \| p_\theta)$ 를 적용하면 결정적인 등가 관계가 드러납니다.

$$
\arg\min_\theta \mathcal{L}_{\mathrm{CE}}(\theta) = \arg\min_\theta \left[H(\hat{p}) + D_{\mathrm{KL}}(\hat{p} \,\|\, p_\theta)\right] = \arg\min_\theta D_{\mathrm{KL}}(\hat{p} \,\|\, p_\theta)
$$

경험적 엔트로피 $H(\hat{p})$ 는 모델 파라미터 $\theta$ 에 의존하지 않는 상수이므로, **MLE로 모델 우도를 최대화하는 것은 경험적 데이터 분포 $\hat{p}$ 와 모델 분포 $p_\theta$ 사이의 순방향 KL 발산을 최소화하는 것과 완전히 동치**입니다.

### 자기회귀 언어 모델의 다음 토큰 예측과 데이터 압축

길이 $T$ 인 토큰 시퀀스 $\mathbf{x} = (x_1, \dots, x_T)$ 에 대해 자기회귀(autoregressive) 언어 모델은 확률의 연쇄 법칙에 따라 결합 분포를 조건부 분포의 곱으로 분해합니다.

$$
p_\theta(\mathbf{x}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
$$

따라서 토큰당 평균 교차 엔트로피 손실은 다음과 같습니다.

$$
\mathcal{L}_{\mathrm{CE}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
$$

[2장](02-source-coding.md)의 소스 부호화 정리와 산술 부호화(arithmetic coding) 관점에서 보면, 시점 $t$ 의 분포 $p_\theta(\cdot \mid x_{<t})$ 를 이용해 실제 다음 토큰 $x_t$ 를 무손실 부호화할 때 필요한 평균 비트 수는 정확히 $-\log_2 p_\theta(x_t \mid x_{<t})$ 입니다. 즉, **언어 모델의 사전 학습 손실을 줄이는 일은 텍스트 말뭉치를 가장 적은 비트 수로 무손실 압축하는 최적 부호기를 학습하는 일과 수학적으로 동일**합니다.

??? note "수식 배경과 전개: 다중 분류·언어 모델에서 MLE, 교차 엔트로피, KL 최소화 동치성"
    단일 시점 $t$ 에서 어휘 집합 $\mathcal{V} = \{1, \dots, V\}$ 위의 정답 원-핫 벡터 $\mathbf{y}_t \in \{0, 1\}^V$ ($y_{t, v} = 1$ if $v = x_t$, else $0$) 와 모델의 소프트맥스 출력 확률 $p_{\theta, t}(v) = p_\theta(v \mid x_{<t})$ 를 두고 세 관점이 같음을 확인해 봅시다.

    1. **MLE(음의 로그 우도)**: 정답 토큰 $x_t$ 에 부여된 확률의 음의 로그입니다.

    $$
    \mathrm{NLL}_t(\theta) = -\log p_\theta(x_t \mid x_{<t})
    $$

    2. **교차 엔트로피 $H(\mathbf{y}_t, \mathbf{p}_{\theta, t})$**: 원-핫 분포 $\mathbf{y}_t$ 는 $v = x_t$ 에서만 $1$ 이고 나머지에서 $0$ 이므로 합이 단 하나의 항만 남습니다.

    $$
    H(\mathbf{y}_t, \mathbf{p}_{\theta, t}) = -\sum_{v=1}^{V} y_{t, v} \log p_{\theta, t}(v) = -\log p_{\theta, t}(x_t) = \mathrm{NLL}_t(\theta)
    $$

    3. **KL 발산 $D_{\mathrm{KL}}(\mathbf{y}_t \| \mathbf{p}_{\theta, t})$**: 원-핫 분포의 엔트로피는 $H(\mathbf{y}_t) = -1 \log 1 - \sum_{v \ne x_t} 0 = 0$ 입니다.

    $$
    D_{\mathrm{KL}}(\mathbf{y}_t \,\|\, \mathbf{p}_{\theta, t}) = \sum_{v=1}^{V} y_{t, v} \log \frac{y_{t, v}}{p_{\theta, t}(v)} = 1 \cdot \log \frac{1}{p_{\theta, t}(x_t)} = -\log p_{\theta, t}(x_t) = \mathcal{L}_{\mathrm{CE}, t}(\theta)
    $$

    전체 말뭉치에 대해 평균을 취하면 $H(\hat{p}) = -\sum_x \hat{p}(x) \log \hat{p}(x) \ge 0$ 이 상수 항으로 추가될 뿐, $\theta$ 에 대한 기울기 $\nabla_\theta \mathcal{L}_{\mathrm{CE}}(\theta) = \nabla_\theta D_{\mathrm{KL}}(\hat{p} \| p_\theta)$ 는 완전히 같습니다.

---

## 2. 퍼플렉서티 $\exp(H)$

언어 모델 평가에서 교차 엔트로피 손실만큼 자주 등장하는 지표가 **퍼플렉서티(perplexity, PPL)** 입니다. 토큰당 평균 교차 엔트로피(자연로그 단위, nats)가 $H = \mathcal{L}_{\mathrm{CE}}$ 일 때 퍼플렉서티는 그 지수 함수로 정의됩니다.

$$
\mathrm{PPL}(p_\theta) \triangleq \exp\!\left(H(\hat{p}, p_\theta)\right) = \exp\!\left(-\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})\right) = \left(\prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})\right)^{-1/T}
$$

만약 로그 밑을 $2$ 로 써서 비트 단위 교차 엔트로피 $H_2$ 를 계산했다면 밑이 $2$ 인 지수로 변환합니다. 밑 변환 공식 $\ln p = (\ln 2) \log_2 p$ 에 의해 두 정의는 **완전히 동일한 숫자**를 내놓습니다.

$$
\mathrm{PPL} = e^{H_{\mathrm{nats}}} = 2^{H_{\mathrm{bits}}}
$$

### 퍼플렉서티의 직관: 등가 분기 계수(Effective Branching Factor)

퍼플렉서티 $\mathrm{PPL} = K$ 는 모델이 매 토큰을 예측할 때 **평균적으로 $K$ 개의 후보 중 하나를 균등하게 찍는 것만큼 헷갈린다(perplexed)** 는 뜻입니다. 실제로 매 시점 모델이 어휘 $K$ 개에 똑같이 $1/K$ 확률을 부여한다면, 교차 엔트로피는 $\log K$ 이고 퍼플렉서티는 $\exp(\log K) = K$ 가 됩니다.

- **완벽한 예측기**: 매번 정답 토큰에 확률 $1$ 을 주면 $H = 0$, $\mathrm{PPL} = 1$.
- **무작위 균등 추측(어휘 크기 $V = 50{,}000$)**: $p_\theta = 1/50{,}000$ 이면 $\mathrm{PPL} = 50{,}000$.
- **좋은 언어 모델**: $\mathrm{PPL} = 10$ 이라면 매 위치에서 실질적으로 약 $10$ 개의 그럴듯한 다음 토큰 사이에서 고민한다는 의미입니다.

### 토크나이저와 비교 시 주의점: BPC / BPB

퍼플렉서티는 토큰 하나당 평균 분기 계수이므로 **서로 다른 토크나이저(어휘 크기 $V$ 나 평균 토큰 길이)를 쓰는 모델끼리는 PPL을 직접 비교할 수 없습니다.** 예를 들어 단어를 더 잘게 쪼개는 토크나이저는 한 토큰이 예측하기 쉬워져 토큰당 PPL이 인위적으로 낮아 보입니다. 이를 공정하게 비교하려면 원문 바이트(byte)나 문자(character) 수 $B$ 로 나눈 **BPB(Bits Per Byte)** 또는 **BPC(Bits Per Character)** 를 사용합니다([2장](02-source-coding.md)).

$$
\mathrm{BPB} = \frac{1}{B \ln 2} \sum_{t=1}^{T} \left(-\ln p_\theta(x_t \mid x_{<t})\right) = \frac{T}{B} \cdot \frac{\mathcal{L}_{\mathrm{CE}}}{\ln 2}
$$

### 수치 예제 1: 4-토큰 시퀀스의 교차 엔트로피, 비트율, 퍼플렉서티

어떤 언어 모델이 4개 토큰으로 이루어진 문장 $(x_1, x_2, x_3, x_4)$ 의 각 정답 토큰에 부여한 예측 확률이 다음과 같다고 합시다(원문 텍스트 길이는 총 $10$ 바이트라고 가정합니다).

$$
p_\theta(x_1) = 0.50, \qquad p_\theta(x_2 \mid x_1) = 0.25, \qquad p_\theta(x_3 \mid x_{<3}) = 0.80, \qquad p_\theta(x_4 \mid x_{<4}) = 0.40
$$

**1단계: 토큰별 음의 로그 우도와 평균 교차 엔트로피**

자연로그($\ln$)로 계산한 각 토큰의 손실은 다음과 같습니다.

- $t=1$: $-\ln(0.50) \approx 0.6931\text{ nats}$ ($= 1.0000\text{ bits}$)
- $t=2$: $-\ln(0.25) \approx 1.3863\text{ nats}$ ($= 2.0000\text{ bits}$)
- $t=3$: $-\ln(0.80) \approx 0.2231\text{ nats}$ ($= 0.3219\text{ bits}$)
- $t=4$: $-\ln(0.40) \approx 0.9163\text{ nats}$ ($= 1.3219\text{ bits}$)

총 NLL 합계는 $0.6931 + 1.3863 + 0.2231 + 0.9163 = 3.2189\text{ nats}$ ($= 4.6439\text{ bits}$) 이므로, 토큰당 평균 교차 엔트로피는 다음과 같습니다.

$$
\mathcal{L}_{\mathrm{CE}} = \frac{3.2189}{4} \approx 0.8047\text{ nats/token}, \qquad H_2 = \frac{4.6439}{4} \approx 1.1610\text{ bits/token}
$$

**2단계: 퍼플렉서티와 BPB 계산**

퍼플렉서티는 지수 함수 $\exp(0.8047)$ 로 구하거나 네 확률의 곱 $(0.50 \times 0.25 \times 0.80 \times 0.40) = 0.04 = \frac{1}{25}$ 의 $-1/4$ 제곱으로 구할 수 있습니다.

$$
\mathrm{PPL} = \exp(0.8047) = 2^{1.1610} = \left(\frac{1}{25}\right)^{-1/4} = 25^{1/4} = \sqrt{5} \approx 2.2361
$$

즉, 이 문장에서 모델의 예측 불확실성은 매 토큰마다 약 $2.24$ 개 후보 중 하나를 고르는 수준입니다. 원문 $10$ 바이트 기준의 압축률은 $\mathrm{BPB} = \frac{4.6439}{10} \approx 0.4644\text{ bits/byte}$ 로, 표준 ASCII(8 bits/byte) 대비 약 $17.2$ 배 압축에 해당하는 정보량을 담고 있습니다.

---

## 3. 양자화 비트율

사전 학습이 **데이터를 몇 비트로 표현하는가**의 문제라면, **양자화(quantization)** 는 **모델의 가중치와 활성화·KV 캐시를 몇 비트로 표현할 것인가**의 문제입니다. [2장](02-source-coding.md)의 소스 부호화에서 연속적인 실수를 유한한 비트 수 $b$ 로 둥글리는 순간 정보 손실(왜곡, distortion)이 불가피하며, 이는 섀넌의 **비트율-왜곡 이론(rate-distortion theory)** 으로 정량화됩니다.

### 균등 양자화와 비트당 $6.02\text{ dB}$ 법칙

구간 $[-A, A]$ 에 놓인 실수 가중치 $w$ 를 $b$ 비트 균등 양자화기(uniform quantizer, 총 $2^b$ 개 구간)로 표현하면 양자화 간격(step size)은 $\Delta \approx \frac{2A}{2^b} = \frac{A}{2^{b-1}}$ 입니다. 가중치가 각 구간 안에서 균등하게 퍼져 있다고 가정할 때 양자화 오차 $e = \hat{w} - w$ 는 $[-\Delta/2, \Delta/2]$ 의 균등 분포를 따르므로 평균 제곱 오차(왜곡)는 다음과 같습니다.

$$
D = \mathbb{E}[e^2] = \frac{\Delta^2}{12}
$$

비트 수 $b$ 를 $1$ 비트 늘릴 때마다 간격 $\Delta$ 가 절반이 되므로 오차 분산 $D$ 는 $1/4$ 로 줄어들고, 신호 대 양자화 잡음비(SQNR)는 약 **$6.02\text{ dB}$** 씩 향상됩니다.

$$
\mathrm{SQNR}_{\mathrm{dB}} = 10 \log_{10}\!\left(\frac{\mathbb{E}[w^2]}{\mathbb{E}[e^2]}\right) \approx 6.02\, b\text{ dB} \quad (\text{균등 분포 기준})
$$

<figure markdown>
![3비트 균등 양자화의 계단 함수, 양자화 오차, 비트 수에 따른 SQNR](images/07-quantization-sqnr.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 균등 양자화와 비트당 6 dB 법칙</span>

왼쪽은 구간 $[-1, 1]$ 을 $3$ 비트로 양자화한 계단 함수이고 간격은 $\Delta=0.25$ 입니다. 가운데는 오차이며 $\pm\Delta/2$ 사이를 오가고 평균 제곱이 $\Delta^2/12 \approx 0.00521$ 입니다. 오른쪽은 표본 $40$만 개로 잰 SQNR 입니다. 균등 분포 가중치는 $6.02\,b$ dB 선 위에 놓입니다. 가우시안 가중치는 $A=\max|w|$ 가 커서 약 $8.6$ dB 낮습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 양자화 잡음 분산 $\Delta^2 / 12$ 와 $6.02 b\text{ dB}$ 유도"
    양자화 오차 $e = \hat{w} - w$ 가 구간 $[-\Delta/2, \Delta/2]$ 위의 균등 분포 $U(-\Delta/2, \Delta/2)$ 를 따른다고 가정합니다(고해상도 근사, high-rate approximation). 확률 밀도 함수는 $p(e) = \frac{1}{\Delta}$ 이고 평균은 $0$ 이므로 분산(MSE)은 적분으로 바로 구할 수 있습니다.

    $$
    \sigma_q^2 = \mathbb{E}[e^2] = \int_{-\Delta/2}^{\Delta/2} e^2 \cdot \frac{1}{\Delta}\, de = \frac{1}{\Delta} \left[\frac{e^3}{3}\right]_{-\Delta/2}^{\Delta/2} = \frac{1}{\Delta} \cdot \frac{2(\Delta/2)^3}{3} = \frac{\Delta^2}{12}
    $$

    이제 원신호 $w$ 도 구간 $[-A, A]$ 의 균등 분포 $U(-A, A)$ 를 따른다고 가정하면 신호 전력은 $\sigma_w^2 = \frac{(2A)^2}{12} = \frac{A^2}{3}$ 입니다. 한편 $b$ 비트 균등 양자화기는 길이 $2A$ 구간을 $2^b$ 개로 나누므로 $\Delta = \frac{2A}{2^b}$ 입니다. 두 식을 대입해 SQNR을 계산합니다.

    $$
    \mathrm{SQNR} = \frac{\sigma_w^2}{\sigma_q^2} = \frac{(2A)^2 / 12}{\Delta^2 / 12} = \left(\frac{2A}{\Delta}\right)^2 = \left(2^b\right)^2 = 2^{2b}
    $$

    데시벨($10\log_{10}$) 단위로 바꾸면 널리 알려진 $6.02 b$ 법칙이 나옵니다.

    $$
    \mathrm{SQNR}_{\mathrm{dB}} = 10 \log_{10}(2^{2b}) = 20 b \log_{10}(2) \approx 20 \times 0.30103\, b \approx 6.02\, b\text{ dB}
    $$

    실제 신경망 가중치는 균등 분포보다 0 근처에 몰린 종형(가우시안·라플라스) 분포에 가깝고 소수의 이상치(outlier) 때문에 최댓값 $A = \max |w|$ 가 커지기 쉽습니다. 이를 해결하기 위해 가중치를 작은 블록으로 나누어 스케일을 따로 잡는 **그룹 양자화**나 분포 분위수에 맞춘 **비균등 양자화(NF4 등)** 를 사용해 유효 비트당 SQNR을 극대화합니다.

### 실효 비트율과 LLM 추론 병목

LLM의 디코드(decode) 단계는 매 토큰 생성마다 수십~수백 GB의 모델 가중치와 KV 캐시를 HBM에서 연산 유닛으로 읽어 들여야 하는 **메모리 대역폭 병목(memory-bandwidth bound)** 작업입니다([프리필·디코드와 서빙](../../ai/llm-techniques/07-prefill-decode.md), [양자화](../../ai/llm-techniques/09-quantization.md)). 따라서 가중치당 **실효 비트율(effective bits per weight)** 을 낮추면 메모리 사용량과 읽기 지연 시간이 비례해 줄어듭니다.

크기 $g$ 인 가중치 그룹마다 $b$ 비트 정수 가중치와 $b_{\mathrm{scale}}$ 비트의 스케일 상수(비대칭 양자화라면 $b_{\mathrm{zp}}$ 비트 영점 포함)를 함께 저장할 때, 가중치 1개당 실효 비트율은 다음과 같습니다.

$$
b_{\mathrm{eff}} = b + \frac{b_{\mathrm{meta}}}{g}
$$

### 수치 예제 2: 70B LLM의 양자화 비트율, 메모리, SQNR 비교

파라미터 수 $N = 70 \times 10^9$ 인 70B 모델 가중치를 BF16(16비트), INT8(8비트), 대칭 그룹 INT4(4비트, 그룹 크기 $g = 128$, 그룹당 FP16 스케일 $b_{\mathrm{meta}} = 16$ 비트)로 저장할 때의 실효 비트율과 메모리 용량을 비교해 봅시다.

1. **BF16 (기준)**: $b_{\mathrm{eff}} = 16\text{ bits/weight}$
   - 메모리: $70 \times 10^9 \times 16 / 8 = 140.0\text{ GB}$
   - 이론 SQNR: $6.02 \times 16 \approx 96.3\text{ dB}$
2. **INT8 (그룹 $g=128$, FP16 스케일)**: $b_{\mathrm{eff}} = 8 + \frac{16}{128} = 8.125\text{ bits/weight}$
   - 메모리: $70 \times 10^9 \times 8.125 / 8 \approx 71.09\text{ GB}$ (약 $1.97$ 배 절감)
   - 이론 SQNR: $6.02 \times 8 \approx 48.2\text{ dB}$
3. **INT4 (그룹 $g=128$, FP16 스케일)**: $b_{\mathrm{eff}} = 4 + \frac{16}{128} = 4.125\text{ bits/weight}$
   - 메모리: $70 \times 10^9 \times 4.125 / 8 \approx 36.09\text{ GB}$ (약 $3.88$ 배 절감, 단일 48GB GPU 적재 가능)
   - 이론 SQNR: $6.02 \times 4 \approx 24.1\text{ dB}$

만약 INT4에서 스케일 메타데이터를 무시하고 텐서 전체에 단 하나의 스케일을 쓰면 $b_{\mathrm{eff}} = 4.000$ 으로 약간 줄지만, 이상치 하나 때문에 전체 구간의 $\Delta$ 가 커져 실제 SQNR과 퍼플렉서티가 크게 망가집니다. 반대로 그룹당 단 $0.125\text{ bits/weight}$ 만 추가 투자하면 각 소그룹의 $\Delta$ 를 타이트하게 유지해 퍼플렉서티 열화를 최소로 억제할 수 있습니다.

---

## 4. RLHF/RLVR KL 제어

사전 학습과 지도 미세 조정(SFT)을 마친 언어 모델 $\pi_{\mathrm{ref}}(y \mid x)$ 을 인간의 선호 보상이나 검증 가능한 보상(RLHF, RLVR)에 맞춰 정렬(alignment)할 때, 단순히 보상 $r(x, y)$ 의 기댓값만 최대화하면 심각한 문제가 발생합니다.

- **보상 해킹(reward hacking)**: 보상 모델의 허점을 파고들어 비정상적인 반복 구문이나 편향된 문장만 생성하며 점수를 뻥튀기합니다.
- **엔트로피 붕괴(mode collapse)**: 보상이 가장 큰 단 하나의 응답 패턴에만 확률을 $1$ 로 몰아 언어 다양성과 일반화 능력을 잃어버립니다.

이를 막기 위해 현대 사후 학습(PPO, DPO, GRPO)은 참조 정책 $\pi_{\mathrm{ref}}(y \mid x)$ 에서 너무 멀리 벗어나지 않도록 **역방향 KL 발산 페널티**를 추가합니다([선호 학습과 RLHF](../../ai/rl/14-preference-rlhf.md), [RLVR과 GRPO](../../ai/rl/15-rlvr-grpo.md)).

$$
\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(\cdot \mid x)}\!\left[r(x, y)\right] - \beta\, D_{\mathrm{KL}}\!\left(\pi(y \mid x) \,\|\, \pi_{\mathrm{ref}}(y \mid x)\right)
$$

여기서 하이퍼파라미터 $\beta > 0$ 는 보상 추구와 참조 모델 보존 사이의 균형을 조절하는 온도(temperature) 계수입니다.

### 변분 자유 에너지로 푸는 닫힌 형식 최적 정책

놀랍게도 이 목적 함수는 [6장](06-variational-free-energy.md)에서 다룬 **변분 자유 에너지 최소화**와 완전히 같은 형태입니다. $\beta$ 로 양변을 나누고 부호를 뒤집으면 정확히 참조 분포 $\pi_{\mathrm{ref}}$ 를 사전 분포로, $-r(x, y)/\beta$ 를 에너지로 갖는 변분 자유 에너지가 됩니다. 따라서 비모수 최적 정책 $\pi^*(y \mid x)$ 는 닫힌 형식으로 바로 풀립니다.

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\mathrm{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right), \qquad Z(x) = \sum_{y} \pi_{\mathrm{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)
$$

이 단일 공식이 RLHF와 RLVR 알고리즘 전체를 관통합니다.

- **PPO / RLVR(GRPO)**: 위 목적 함수를 그래디언트로 직접 최적화하며, 매 스텝 $\pi_\theta$ 와 $\pi_{\mathrm{ref}}$ 사이의 KL 발산을 모니터링하고 제어합니다([정책 그래디언트](../../ai/rl/11-policy-gradient.md)).
- **DPO(Direct Preference Optimization)**: 위 식을 보상 $r(x, y)$ 에 대해 거꾸로 풀면 $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$ 가 됩니다. 선호 쌍 $(y_w, y_l)$ 의 보상 차이 $r(x, y_w) - r(x, y_l)$ 를 취하면 계산 불가능한 분배 함수 $\beta \log Z(x)$ 가 정확히 소거되어, 별도의 보상 모델 없이 정책만으로 선호 학습을 수행할 수 있습니다.

??? note "수식 배경과 전개: KL 제어 RL 목적 함수의 최적 해 $\pi^*(y \mid x)$ 유도"
    고정된 프롬프트 $x$ 에 대해 목적 함수 $J(\pi)$ 를 다음과 같이 씁니다.

    $$
    J(\pi) = \sum_y \pi(y \mid x)\, r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}
    $$

    양변을 $-\beta < 0$ 으로 나누어 최소화 문제로 바꿉니다.

    $$
    -\frac{1}{\beta} J(\pi) = \sum_y \pi(y \mid x) \left[\log \frac{\pi(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} - \frac{r(x, y)}{\beta}\right] = \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)\, e^{r(x, y)/\beta}}
    $$

    이제 분모의 비정규화 밀도를 확률 분포로 만들기 위해 분배 함수 $Z(x) = \sum_y \pi_{\mathrm{ref}}(y \mid x) e^{r(x, y)/\beta}$ 와 정규화된 목표 분포 $\pi^*(y \mid x) \triangleq \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) e^{r(x, y)/\beta}$ 를 도입합니다. 그러면 $\pi_{\mathrm{ref}}(y \mid x) e^{r(x, y)/\beta} = Z(x)\,\pi^*(y \mid x)$ 이므로 식이 깔끔하게 갈라집니다.

    $$
    -\frac{1}{\beta} J(\pi) = \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{Z(x)\, \pi^*(y \mid x)} = \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} - \log Z(x) \sum_y \pi(y \mid x)
    $$

    $\sum_y \pi(y \mid x) = 1$ 이므로 최종적으로 다음 항등식을 얻습니다.

    $$
    J(\pi) = \beta \log Z(x) - \beta\, D_{\mathrm{KL}}\!\left(\pi(\cdot \mid x) \,\|\, \pi^*(\cdot \mid x)\right)
    $$

    $\beta \log Z(x)$ 는 $\pi$ 에 무관한 상수이고 [3장](03-cross-entropy-kl.md)의 깁스 부등식에 의해 $D_{\mathrm{KL}}(\pi \| \pi^*) \ge 0$ 이므로, $J(\pi)$ 는 오직 $\pi = \pi^*$ 일 때만 최댓값 $\beta \log Z(x)$ 에 도달합니다. [6장](06-variational-free-energy.md)의 $\operatorname{ELBO}(q) = \log p(x) - D_{\mathrm{KL}}(q \| p)$ 와 완벽히 1:1 대응하는 구조입니다.

### 수치 예제 3: KL 계수 $\beta$ 에 따른 최적 정책 $\pi^*$ 변화

프롬프트 $x$ 에 대해 가능한 두 응답 $y_1, y_2$ 가 있고, 참조 모델의 확률과 보상 모델의 점수가 다음과 같다고 합시다.

- 참조 정책: $\pi_{\mathrm{ref}}(y_1) = 0.80$, $\pi_{\mathrm{ref}}(y_2) = 0.20$ (엔트로피 $H(\pi_{\mathrm{ref}}) \approx 0.5004\text{ nats}$)
- 보상 점수: $r(y_1) = 1.0$, $r(y_2) = 3.0$

1. **$\beta \to 0$ (KL 제어 없음)**: 보상이 큰 $y_2$ 에 확률 $1.0$ 을 몰아줍니다. $\pi^*(y_1) = 0$, $\pi^*(y_2) = 1.0$ 이 되어 엔트로피는 $0$ 으로 붕괴하고, 참조 모델과의 발산은 $D_{\mathrm{KL}}(\pi^* \| \pi_{\mathrm{ref}}) = -\ln(0.20) \approx 1.6094\text{ nats}$ 로 치솟습니다.
2. **$\beta = 1.0$ (적절한 KL 제어)**:
   - 비정규화 가중치: $\tilde{w}_1 = 0.80\, e^{1.0} \approx 2.1746$, $\tilde{w}_2 = 0.20\, e^{3.0} \approx 4.0171$
   - 분배 함수: $Z = 2.1746 + 4.0171 = 6.1917$
   - 최적 정책: $\pi^*(y_1) \approx 0.3512$, $\pi^*(y_2) \approx 0.6488$
   - KL 발산과 엔트로피:

$$
D_{\mathrm{KL}}(\pi^* \| \pi_{\mathrm{ref}}) = 0.3512 \ln\frac{0.3512}{0.80} + 0.6488 \ln\frac{0.6488}{0.20} \approx 0.4744\text{ nats}, \qquad H(\pi^*) \approx 0.6482\text{ nats}
$$

   보상이 높은 $y_2$ 의 비중을 $0.20 \to 0.6488$ 로 크게 높이면서도 $y_1$ 의 가능성을 완전히 버리지 않고 엔트로피를 유지합니다.
3. **$\beta = 4.0$ (보수적 KL 제어)**:
   - 비정규화 가중치: $\tilde{w}_1 = 0.80\, e^{0.25} \approx 1.0272$, $\tilde{w}_2 = 0.20\, e^{0.75} \approx 0.4234$
   - 분배 함수: $Z = 1.4506$
   - 최적 정책: $\pi^*(y_1) \approx 0.7081$, $\pi^*(y_2) \approx 0.2919$
   - KL 발산: $D_{\mathrm{KL}}(\pi^* \| \pi_{\mathrm{ref}}) \approx 0.0239\text{ nats}$
   보상 이득을 조금 취하는 선에서 참조 정책 $\pi_{\mathrm{ref}} = (0.80, 0.20)$ 근처에 머무릅니다.

<figure markdown>
![KL 계수에 따른 최적 정책과 KL 발산, 엔트로피의 변화](images/07-kl-control.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> KL 계수 $\beta$ 에 따른 최적 정책</span>

수치 예제 3의 최적 정책을 $\beta$ 전 구간에서 그렸습니다. 왼쪽에서 $\pi^*(y_2)$ 는 $\beta \to 0$ 일 때 $1$ 로, $\beta$ 가 커지면 참조 정책의 $0.20$ 으로 갑니다. $\beta=1$ 에서 $0.6488$, $\beta=4$ 에서 $0.2919$ 입니다. 오른쪽에서 KL 발산은 $\beta=1$ 에서 $0.4744$, $\beta=4$ 에서 $0.0239$ nat 이고, $\beta \to 0$ 이면 엔트로피가 $0$ 으로 무너집니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **분류 및 트랜스포머 사전 학습**: [선형 분류와 소프트맥스 회귀](../../ai/d2l/02-linear-classification.md)와 [어텐션과 트랜스포머](../../ai/d2l/08-attention-transformer.md)에서 학습하는 교차 엔트로피 손실은 곧 모델 파라미터의 최대우도추정(MLE)이자 데이터 분포와의 순방향 KL 발산 최소화이며, 로그-합-지수 기울기와 결합해 $\mathbf{p} - \mathbf{y}$ 라는 깔끔한 역전파 신호를 만듭니다([미적분 개요](../matrix-calculus/index.md)).
- **추론 최적화와 양자화 서빙**: [양자화](../../ai/llm-techniques/09-quantization.md)와 [프리필·디코드와 서빙](../../ai/llm-techniques/07-prefill-decode.md)에서 다루는 W4A16·INT8·FP8·KV 캐시 압축 기법은 모두 비트당 $\approx 6\text{ dB}$ SQNR 감소를 그룹별 스케일링과 이상치 분리로 방어하면서 메모리 대역폭당 토큰 생성 속도를 극대화하는 정보 이론적 공학입니다.
- **RLHF와 RLVR(GRPO) 사후 학습**: [선호 학습과 RLHF](../../ai/rl/14-preference-rlhf.md)의 PPO·DPO, 그리고 [검증 가능한 보상의 강화 학습(RLVR/GRPO)](../../ai/rl/15-rlvr-grpo.md)은 모두 역방향 KL 발산 $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ 를 제어 항으로 두어 보상 해킹을 막고 탐색 다양성을 보존합니다. 특히 GRPO는 별도 가치 망 없이 그룹 내 상대 보상으로 분산을 줄이면서도 동일한 KL 페널티 원리를 따릅니다.
- **정보 이론 전권의 통합**: 1장에서 출발한 섀넌 엔트로피 $H(X)$ 는 2장에서 압축 한계(BPC/BPB)로, 3장에서 교차 엔트로피와 KL 발산($\mathcal{L}_{\mathrm{CE}}$, RLHF 제어)으로, 4–5장에서 채널 용량과 표현 학습으로, 6장에서 변분 자유 에너지($\operatorname{ELBO}$, $\pi^*$)로 이어져 현대 머신러닝과 LLM의 전 주기를 하나의 수학 언어로 묶어 줍니다.

---

## 정리

| 영역 | 정보 이론 개념 | 머신러닝·LLM 수식 및 의의 |
| :--- | :--- | :--- |
| 사전 학습 / 분류 | 교차 엔트로피와 순방향 KL | $\mathcal{L}_{\mathrm{CE}} = H(\hat{p}, p_\theta) = H(\hat{p}) + D_{\mathrm{KL}}(\hat{p} \| p_\theta)$, MLE 및 무손실 압축과 동치 |
| 언어 모델 평가 | 지수화된 엔트로피(퍼플렉서티) | $\mathrm{PPL} = \exp(H_{\mathrm{nats}}) = 2^{H_{\mathrm{bits}}}$, 토크나이저가 다르면 $\mathrm{BPB}$ 로 비교 |
| 모델 경량화 | 비트율-왜곡과 양자화 잡음 | $\sigma_q^2 \approx \Delta^2/12$, $\mathrm{SQNR} \approx 6.02 b\text{ dB}$, 실효 비트율 $b_{\mathrm{eff}} = b + b_{\mathrm{meta}}/g$ |
| 사후 학습(RLHF·RLVR) | 변분 자유 에너지와 역방향 KL | $\pi^*(y \mid x) \propto \pi_{\mathrm{ref}}(y \mid x)\exp(r(x,y)/\beta)$, 보상 해킹 및 붕괴 방지 |

- 앞 장의 젠센 부등식과 변분 자유 에너지 분해는 [6. 변분 자유 에너지와 ELBO](06-variational-free-energy.md)에서 확인할 수 있습니다.
- 기초 개념인 엔트로피와 소스 부호화, 교차 엔트로피와 KL 발산은 각각 [1. 정보량과 섀넌 엔트로피](01-information-entropy.md), [2. 소스 부호화 정리와 데이터 압축](02-source-coding.md), [3. 교차 엔트로피와 KL 발산](03-cross-entropy-kl.md)에서 복습할 수 있습니다.
- 책 전체 목차와 다른 수학 과목과의 연결은 [정보 이론 개요](index.md) 및 [확률론 개요](../probability/index.md), [통계적 추론 개요](../statistical-inference/index.md)에서 이어서 살펴볼 수 있습니다.
