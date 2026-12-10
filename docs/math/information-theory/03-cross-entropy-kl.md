---
title: 3. 교차 엔트로피와 KL 발산
tags:
  - math
  - information-theory
---

# 3. 교차 엔트로피와 KL 발산

[2장](02-source-coding.md)에서 데이터의 실제 확률 분포 $p$ 에 맞춰 최적 부호를 설계하면 심볼당 평균 길이가 엔트로피 $H(p)$ 에 도달한다는 것을 보았습니다. 하지만 현실에서는 진짜 분포 $p$ 를 정확히 알지 못한 채 우리가 추정한 모델 분포 $q$ 를 바탕으로 부호를 설계해야 합니다. 만약 실제 데이터가 $p$ 를 따르는데 $q$ 에 맞춰 부호를 짜면 평균 비트 길이가 얼마나 늘어날까요? 바로 이 **실제 평균 부호 길이**가 **교차 엔트로피(cross-entropy)** $H(p, q)$ 이며, 진짜 분포를 몰랐기 때문에 **추가로 치르는 비트 벌금**이 **쿨백-라이블러 발산(KL divergence)** $D_{\mathrm{KL}}(p \| q)$ 입니다. 오늘날 딥러닝 분류 모델이 손실 함수로 교차 엔트로피를 최소화하고, RLHF·GRPO 같은 LLM 정렬 알고리즘이 KL 페널티로 모델의 폭주를 막는 이유가 모두 이 두 개념의 수학적 성질 위에 세워져 있습니다.

!!! info "원문과 자료"
    - 교재: David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003, 공식 무료 PDF: [inference.phy.cam.ac.uk/mackay/itila](http://www.inference.phy.cam.ac.uk/mackay/itila/))
    - 주요 범위: Chapter 2 (Probability, Entropy, and Inference — Section 2.6), Chapter 5 (Symbol Codes), Chapter 33 (Variational Methods)

---

## 1. 교차 엔트로피 $H(p, q)$

같은 표본 공간 $\mathcal{X}$ 위에 정의된 두 확률 분포 $p$ (진짜 분포)와 $q$ (모델 분포)가 있을 때, **교차 엔트로피(cross-entropy)** $H(p, q)$ 는 다음과 같이 정의합니다.

$$
H(p, q) = -\sum_{x \in \mathcal{X}} p(x) \log q(x) = \mathbb{E}_{x \sim p}\!\left[-\log q(x)\right]
$$

연속 확률 변수라면 합 $\sum$ 을 적분 $\int$ 로 바꿉니다.

$$
H(p, q) = -\int p(x) \log q(x)\, dx
$$

### 부호화 해석과 엔트로피-KL 분해

정보 이론의 관점에서 $-\log_2 q(x)$ 는 모델 $q$ 를 기준으로 심볼 $x$ 에 배정한 이상적 부호 길이입니다. 그런데 실제 심볼은 모델 $q$ 가 아니라 진짜 분포 $p$ 의 빈도로 등장하므로, 우리가 실제로 전송하게 되는 심볼당 평균 비트 길이는 $p(x)$ 로 가중 평균한 $\sum_x p(x) (-\log_2 q(x)) = H_2(p, q)$ 가 됩니다.

이 식 안에 $p(x)$ 를 더하고 빼면 교차 엔트로피가 두 부분으로 깔끔하게 갈라집니다.

$$
H(p, q) = H(p) + D_{\mathrm{KL}}(p \| q)
$$

- $H(p) = -\sum_x p(x)\log p(x)$: 데이터 자체의 내재적 불확실성(아무리 완벽한 모델을 가져와도 줄일 수 없는 바닥).
- $D_{\mathrm{KL}}(p \| q) = \sum_x p(x)\log \frac{p(x)}{q(x)}$: 모델 $q$ 가 진짜 분포 $p$ 와 다르기 때문에 발생하는 **초과 부호 길이(excess code length)**.

딥러닝 지도 학습에서 데이터 분포 $p$ 는 고정되어 있으므로 $H(p)$ 는 파라미터 $\theta$ 에 무관한 상수입니다. 따라서 모델 $q_\theta$ 에 대해 **교차 엔트로피 $H(p, q_\theta)$ 를 최소화하는 것은 KL 발산 $D_{\mathrm{KL}}(p \| q_\theta)$ 를 최소화하는 것과 완전히 같습니다.**

??? note "수식 배경과 전개: 교차 엔트로피 분해와 로그 밑(bit vs nat) 변환"
    이산 확률 분포 $p(x), q(x)$ 에 대해 $p(x) > 0$ 인 모든 원소에서 $q(x) > 0$ 이라고 가정합시다(만약 $p(x) > 0$ 인데 $q(x) = 0$ 이면 $-\log q(x) = +\infty$ 가 되어 $H(p, q) = +\infty$ 로 발산합니다). 교차 엔트로피 정의식에서 분자·분모에 $p(x)$ 를 곱해 항을 분리합니다.

    $$
    H(p, q) = -\sum_{x} p(x) \log q(x) = -\sum_{x} p(x) \log\!\left( p(x) \cdot \frac{q(x)}{p(x)} \right)
    $$

    로그의 곱셈 법칙 $\log(AB) = \log A + \log B$ 를 적용하고 괄호를 풉니다.

    $$
    H(p, q) = -\sum_{x} p(x) \log p(x) - \sum_{x} p(x) \log \frac{q(x)}{p(x)}
    $$

    두 번째 항의 마이너스 부호를 로그 안으로 넣어 역수를 취하면($-\log(q/p) = \log(p/q)$) 원하는 분해식을 얻습니다.

    $$
    H(p, q) = \underbrace{-\sum_{x} p(x) \log p(x)}_{H(p)} + \underbrace{\sum_{x} p(x) \log \frac{p(x)}{q(x)}}_{D_{\mathrm{KL}}(p \| q)}
    $$

    한편 로그의 밑(base)은 단위의 차이만 만듭니다. 정보 이론에서는 주로 밑이 $2$ 인 $\log_2$ 를 써서 **비트(bit)** 단위로 해석하고, 미적분과 딥러닝 최적화에서는 자연로그 $\ln$ ($\log_e$) 을 써서 **내트(nat)** 단위로 계산합니다. 밑 변환 공식에 의해 두 단위는 상수 배 $\ln 2 \approx 0.6931$ 로 비례합니다.

    $$
    H_{\text{nat}}(p, q) = (\ln 2)\, H_{\text{bit}}(p, q), \qquad D_{\mathrm{KL, nat}}(p \| q) = (\ln 2)\, D_{\mathrm{KL, bit}}(p \| q)
    $$

    따라서 $0$ 이상이라는 부호, 최소점 위치, 비대칭성 등 모든 성질은 밑이 $2$ 이든 $e$ 이든 동일하게 유지됩니다.

---

## 2. KL 발산 $D_{\mathrm{KL}}(p \| q)$ 와 기브스 부등식

**쿨백-라이블러 발산(Kullback–Leibler divergence)** 또는 **상대 엔트로피(relative entropy)** 는 두 확률 분포 $p$ 와 $q$ 사이의 차이를 재는 방향성 있는 척도로, 다음과 같이 정의합니다.

$$
D_{\mathrm{KL}}(p \| q) = \sum_{x \in \mathcal{X}} p(x) \log \frac{p(x)}{q(x)} = \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right]
$$

연속 분포에서는 확률 밀도 함수 $p(x), q(x)$ 에 대해 적분으로 정의합니다.

$$
D_{\mathrm{KL}}(p \| q) = \int_{-\infty}^{\infty} p(x) \log \frac{p(x)}{q(x)}\, dx
$$

관례상 $0 \log \frac{0}{q} = 0$ 으로 두며, 만약 $p(x) > 0$ 인 지점에서 $q(x) = 0$ 이면 $D_{\mathrm{KL}}(p \| q) = +\infty$ 로 정의합니다.

### 기브스 부등식 (Gibbs' Inequality)

가장 기본적이면서도 강력한 성질은 **기브스 부등식**입니다. 임의의 두 확률 분포 $p, q$ 에 대해 KL 발산은 절대로 음수가 될 수 없습니다.

$$
D_{\mathrm{KL}}(p \| q) \ge 0
$$

그리고 등호 $D_{\mathrm{KL}}(p \| q) = 0$ 은 **모든 $x$ 에 대해 $p(x) = q(x)$ 일 때, 그리고 오직 그때만** 성립합니다(연속 분포에서는 거의 모든 곳에서 같을 때).

이 결과로부터 교차 엔트로피는 항상 실제 엔트로피보다 크거나 같다는 사실($H(p, q) \ge H(p)$)이 곧바로 따라 나오며, [2장](02-source-coding.md)의 소스 부호화 정리 하한 증명도 사실 이 기브스 부등식의 직접적인 응용이었습니다.

??? note "수식 배경과 전개: 기브스 부등식 $D_{\mathrm{KL}}(p \| q) \ge 0$ 의 단계별 증명"
    자연로그 밑($\ln$)으로 $D_{\mathrm{KL}}(p \| q) \ge 0$ 을 증명하면 밑 $2$ 에 대해서도 $\ln 2 > 0$ 으로 나누어 동일하게 성립합니다. 핵심 도구는 모든 양수 $t > 0$ 에 대해 성립하는 볼록성 부등식입니다.

    $$
    \ln t \le t - 1 \qquad (t > 0)
    $$

    여기서 등호는 오직 $t = 1$ 일 때만 성립합니다. ($\ln t$ 는 엄격 오목 함수이므로 $t=1$ 에서의 접선 $y = t - 1$ 보다 항상 아래에 놓입니다.)

    이제 $p(x) > 0$ 인 원소들의 집합을 $S = \{x \in \mathcal{X} : p(x) > 0\}$ 로 둡시다. $p(x) = 0$ 인 원소들은 $0 \ln(0/q(x)) = 0$ 이므로 합에 기여하지 않습니다. 만약 $x \in S$ 중 하나라도 $q(x) = 0$ 이면 $D_{\mathrm{KL}}(p \| q) = +\infty \ge 0$ 이 되어 자명하게 성립하므로, 모든 $x \in S$ 에 대해 $q(x) > 0$ 인 경우만 살피면 됩니다.

    $-D_{\mathrm{KL}}(p \| q)$ 에 마이너스 부호를 로그 안으로 넣어 각 항에 $t = q(x) / p(x) > 0$ 을 적용합니다.

    $$
    -D_{\mathrm{KL}}(p \| q) = -\sum_{x \in S} p(x) \ln \frac{p(x)}{q(x)} = \sum_{x \in S} p(x) \ln \frac{q(x)}{p(x)}
    $$

    모든 $x \in S$ 에 대해 $p(x) > 0$ 이므로 부등식 $\ln \frac{q(x)}{p(x)} \le \frac{q(x)}{p(x)} - 1$ 을 항마다 적용하고 양변의 부호를 유지한 채 합산합니다.

    $$
    -D_{\mathrm{KL}}(p \| q) \le \sum_{x \in S} p(x) \left( \frac{q(x)}{p(x)} - 1 \right) = \sum_{x \in S} \big(q(x) - p(x)\big) = \sum_{x \in S} q(x) - \sum_{x \in S} p(x)
    $$

    여기서 $\sum_{x \in S} p(x) = 1$ (전체 확률이 $S$ 위에 있으므로) 이고, $q$ 는 $S$ 바깥에서도 음이 아닌 확률을 가질 수 있으므로 $\sum_{x \in S} q(x) \le \sum_{x \in \mathcal{X}} q(x) = 1$ 입니다. 따라서 다음을 얻습니다.

    $$
    -D_{\mathrm{KL}}(p \| q) \le 1 - 1 = 0 \implies D_{\mathrm{KL}}(p \| q) \ge 0
    $$

    등호 조건을 봅시다. $D_{\mathrm{KL}}(p \| q) = 0$ 이 되려면 두 부등식이 모두 등호여야 합니다.
    1. 모든 $x \in S$ 에서 $\ln(q(x)/p(x)) = q(x)/p(x) - 1$ 이므로 $q(x)/p(x) = 1$, 즉 $q(x) = p(x)$ 여야 합니다.
    2. $\sum_{x \in S} q(x) = 1$ 이어야 하므로 $S$ 바깥에서는 $q(x) = 0 = p(x)$ 여야 합니다.
    결론적으로 모든 $x \in \mathcal{X}$ 에서 $p(x) = q(x)$ 일 때, 그리고 오직 그때만 $D_{\mathrm{KL}}(p \| q) = 0$ 입니다. ([볼록 최적화](../convex-optimization/index.md)의 젠센 부등식 $\mathbb{E}[f(Y)] \ge f(\mathbb{E}[Y])$ 에 볼록 함수 $f(t) = -\ln t$ 를 대입해도 동일한 한 줄 증명을 얻을 수 있습니다.)

### KL 발산은 거리(Metric)가 아니다

KL 발산을 흔히 "두 분포 사이의 거리"라고 비유하지만, 수학적인 **거리 함수(metric)** 가 되려면 만족해야 하는 두 가지 조건을 모두 어깁니다.

1. **비대칭성**: 일반적으로 $D_{\mathrm{KL}}(p \| q) \neq D_{\mathrm{KL}}(q \| p)$ 입니다.
2. **삼각부등식 불만족**: $D_{\mathrm{KL}}(p \| r) \le D_{\mathrm{KL}}(p \| q) + D_{\mathrm{KL}}(q \| r)$ 이 일반적으로 성립하지 않습니다.

그렇기 때문에 이름부터 거리가 아니라 **발산(divergence)** 이라고 부르며, $p$ 와 $q$ 중 어느 쪽을 앞(기준 분포)에 두느냐에 따라 전혀 다른 성질의 최적화가 일어납니다.

---

## 3. 순방향 KL vs 역방향 KL의 비대칭성

실제 타깃 분포 $p(x)$ 가 복잡하고 다봉형(multimodal, 봉우리가 여러 개)인데, 우리가 다룰 수 있는 근사 모델 $q_\theta(x)$ 는 단순한 단봉형(unimodal, 예: 단일 가우시안)이라고 가정해 봅시다. 이때 $D_{\mathrm{KL}}(p \| q_\theta)$ 를 최소화할지, $D_{\mathrm{KL}}(q_\theta \| p)$ 를 최소화할지에 따라 모델 $q_\theta$ 의 모양이 극적으로 달라집니다.

| 구분 | 수식 | 기댓값의 주체 | 극단적 벌금 조건 | 근사 성향 | 대표 응용 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **순방향 KL (Forward KL)** | $D_{\mathrm{KL}}(p \| q) = \mathbb{E}_{p}[\log \frac{p}{q}]$ | 진짜 분포 $p$ | $p(x) > 0$ 인데 $q(x) \to 0$ 이면 $+\infty$ | **Zero-avoiding** / **Mode-covering** (평균 지향, 넓게 덮음) | 최대우도추정(MLE), 교차 엔트로피 분류 학습, 지도 미세조정(SFT) |
| **역방향 KL (Reverse KL)** | $D_{\mathrm{KL}}(q \| p) = \mathbb{E}_{q}[\log \frac{q}{p}]$ | 근사 분포 $q$ | $q(x) > 0$ 인데 $p(x) \to 0$ 이면 $+\infty$ | **Zero-forcing** / **Mode-seeking** (모드 지향, 한 봉우리 집중) | 변분 추론(VI), ELBO 최대화, RLHF / GRPO 정책 페널티 |

직관을 짚어 봅시다.

- **순방향 KL ($D_{\mathrm{KL}}(p \| q)$) — "진짜가 있는 곳엔 절대 $0$을 주지 마라"**:
  적분(합)이 $p(x)$ 로 가중됩니다. 따라서 $p(x) > 0$ 인 모든 영역에서 $\log(p(x)/q(x))$ 가 폭발하지 않도록 $q(x)$ 도 양수의 확률을 배정해야 합니다. 봉우리가 두 개인 분포 $p$ 를 단일 가우시안 $q$ 로 근사할 때, 두 봉우리를 모두 덮으려다 보니 $q$ 는 두 봉우리 사이의 골짜기(실제 $p \approx 0$ 인 곳)에 평균을 두고 넓게 퍼진 분포가 됩니다(**평균 지향, mean-seeking**).

- **역방향 KL ($D_{\mathrm{KL}}(q \| p)$) — "진짜가 없는 곳엔 절대 발을 딛지 마라"**:
  적분(합)이 $q(x)$ 로 가중됩니다. 만약 $p(x) \approx 0$ 인 골짜기 영역에 $q(x)$ 가 조금이라도 확률을 할당하면 $q(x)\log(q(x)/p(x))$ 가 엄청나게 커집니다. 반대로 $p(x) > 0$ 인 다른 봉우리 하나를 포기하고 $q(x) = 0$ 으로 두면 $0 \log(0/p) = 0$ 이 되어 벌금을 전혀 내지 않습니다! 따라서 $q$ 는 안전한 한쪽 봉우리($p$ 의 최빈값 중 하나)에 꼭 맞게 웅크리는 **모드 지향(mode-seeking)** 행동을 보입니다.

<figure markdown>
![이봉 분포를 단일 가우시안으로 근사할 때 순방향 KL과 역방향 KL의 차이](images/03-forward-reverse-kl.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 순방향 KL과 역방향 KL이 고르는 근사 분포</span>

목표 분포 $p$ 는 평균 $\pm 2$, 표준편차 $0.7$ 인 가우시안 두 개를 절반씩 섞은 것입니다. 순방향 KL 을 최소화한 가우시안은 평균 $0$, 표준편차 $2.12$ 로 두 봉우리를 모두 덮습니다. 역방향 KL 을 최소화한 가우시안은 평균 $1.98$, 표준편차 $0.73$ 으로 한 봉우리에만 맞습니다. 대칭이므로 왼쪽 봉우리를 골라도 값이 같습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 순방향 KL과 MLE의 동치성, 역방향 KL과 모드 탐색의 미분 구조"
    데이터 집합 $\mathcal{D} = \{x_1, \dots, x_N\}$ 이 미지의 진짜 분포 $p_{\text{data}}$ 에서 독립 추출되었다고 합시다. 경험적 분포 $\hat{p}(x) = \frac{1}{N}\sum_{n=1}^N \delta(x - x_n)$ 에 대해 순방향 KL 을 전개하면 다음과 같습니다.

    $$
    D_{\mathrm{KL}}(\hat{p} \| q_\theta) = \mathbb{E}_{x \sim \hat{p}}[\log \hat{p}(x)] - \mathbb{E}_{x \sim \hat{p}}[\log q_\theta(x)] = -H(\hat{p}) - \frac{1}{N} \sum_{n=1}^{N} \log q_\theta(x_n)
    $$

    여기서 $-H(\hat{p})$ 는 $\theta$ 에 의존하지 않는 상수이므로, 순방향 KL 을 최소화하는 $\theta^*$ 는 데이터 로그 우도의 합 $\sum_{n=1}^N \log q_\theta(x_n)$ 을 최대화하는 **최대우도추정(MLE)** 해와 정확히 일치합니다. 특히 $q_\theta$ 가 지수족(예: 가우시안 $\mathcal{N}(\mu, \sigma^2)$)일 때 $\nabla_\theta D_{\mathrm{KL}}(p \| q_\theta) = 0$ 을 풀면 $q_\theta$ 의 평균과 분산이 $p$ 의 평균과 분산에 맞춰지는 **적률 정합(moment matching)** 이 일어납니다.

    반면 역방향 KL $D_{\mathrm{KL}}(q_\theta \| p)$ 는 두 항의 대립으로 이해할 수 있습니다.

    $$
    D_{\mathrm{KL}}(q_\theta \| p) = \underbrace{\mathbb{E}_{x \sim q_\theta}[-\log p(x)]}_{\text{크로스 엔트로피 항: } p \text{ 가 큰 곳에 } q_\theta \text{ 집중}} - \underbrace{H(q_\theta)}_{\text{엔트로피 항: } q_\theta \text{ 퍼짐 유도}}
    $$

    첫 번째 항 $\mathbb{E}_{q_\theta}[-\log p(x)]$ 은 $q_\theta$ 가 $p$ 의 최댓값(모드) 한 점에만 델타 함수처럼 몰릴수록 작아지고, 두 번째 항 $-H(q_\theta)$ 는 $q_\theta$ 가 너무 뾰족해지지 않도록 막아 줍니다. 그 균형점으로서 $q_\theta$ 는 여러 모드 중 하나(또는 폭이 넓고 확률 질량이 큰 모드)를 선택해 그 주변 폭만큼 퍼지게 됩니다. 또한 역방향 KL 에서는 $q_\theta$ 에서 직접 샘플링하여 기댓값을 추정할 수 있어, 정규화 상수 $Z$ 를 모르는 비정규화 확률 $p(x) = \tilde{p}(x) / Z$ 를 다룰 때도($\log Z$ 가 상수로 빠져나가므로) 최적화가 가능합니다. 이것이 [6장](06-variational-free-energy.md)에서 다룰 **변분 추론(ELBO)** 의 핵심 이유입니다.

---

### 수치 예제 1: 3-상태 분포에서 $H(p)$, $H(p, q)$, $D_{\mathrm{KL}}(p \| q)$, $D_{\mathrm{KL}}(q \| p)$ 계산

세 상태 $\{x_1, x_2, x_3\}$ 위에 진짜 분포 $p = (0.7, 0.2, 0.1)$ 과 모델 분포 $q = (0.4, 0.4, 0.2)$ 가 주어졌다고 합시다. (밑이 $2$ 인 $\log_2$, 즉 **비트(bit)** 단위로 계산합니다.)

**1단계: 진짜 분포의 엔트로피 $H_2(p)$**

$$
H_2(p) = -\big(0.7 \log_2 0.7 + 0.2 \log_2 0.2 + 0.1 \log_2 0.1\big) \approx 0.3602 + 0.4644 + 0.3322 = 1.1568\text{ bits}
$$

**2단계: 교차 엔트로피 $H_2(p, q)$**

$$
H_2(p, q) = -\big(0.7 \log_2 0.4 + 0.2 \log_2 0.4 + 0.1 \log_2 0.2\big) \approx 0.9254 + 0.2644 + 0.2322 = 1.4219\text{ bits}
$$

**3단계: 순방향 KL 발산 $D_{\mathrm{KL}}(p \| q)$ 와 항등식 검증**

각 상태별 $p(x_i) \log_2 \frac{p(x_i)}{q(x_i)}$ 를 계산합니다.
- $x_1$: $0.7 \log_2(0.7 / 0.4) = 0.7 \log_2(1.75) \approx +0.5651$
- $x_2$: $0.2 \log_2(0.2 / 0.4) = 0.2 \log_2(0.5) = -0.2000$
- $x_3$: $0.1 \log_2(0.1 / 0.2) = 0.1 \log_2(0.5) = -0.1000$

개별 항은 음수가 나올 수도 있지만(예: $x_2, x_3$), 모두 더하면 기브스 부등식대로 반드시 $0$ 이상이 됩니다.

$$
D_{\mathrm{KL}}(p \| q) = 0.5651 - 0.2000 - 0.1000 = 0.2651\text{ bits} \ge 0
$$

분해 항등식 $H_2(p, q) = H_2(p) + D_{\mathrm{KL}}(p \| q)$ 도 $1.1568 + 0.2651 = 1.4219$ 로 정확히 일치합니다. 즉 잘못된 분포 $q$ 를 썼기 때문에 심볼당 평균 $0.2651$비트를 낭비한 셈입니다.

**4단계: 역방향 KL 발산 $D_{\mathrm{KL}}(q \| p)$ 와 비대칭성 확인**

순서를 뒤집어 $q(x_i) \log_2 \frac{q(x_i)}{p(x_i)}$ 를 계산합니다.
- $x_1$: $0.4 \log_2(0.4 / 0.7) \approx -0.3229$
- $x_2$: $0.4 \log_2(0.4 / 0.2) = 0.4 \log_2 2 = +0.4000$
- $x_3$: $0.2 \log_2(0.2 / 0.1) = 0.2 \log_2 2 = +0.2000$

$$
D_{\mathrm{KL}}(q \| p) = -0.3229 + 0.4000 + 0.2000 = 0.2771\text{ bits} \neq 0.2651\text{ bits}
$$

분명히 $D_{\mathrm{KL}}(p \| q) \neq D_{\mathrm{KL}}(q \| p)$ 이며, 자연로그(nat) 단위로 환산해도 $\ln 2 \approx 0.6931$ 을 곱해 $0.1838\text{ nats} \neq 0.1920\text{ nats}$ 로 비대칭성이 확인됩니다.

---

### 수치 예제 2: 이봉 분포 근사에서의 순방향 KL(평균 지향) vs 역방향 KL(모드 지향)

이번에는 양 끝 $x_1, x_3$ 에 두 개의 높은 봉우리가 있고 가운데 $x_2$ 는 깊은 골짜기인 **이봉 분포** $p = (0.49, 0.02, 0.49)$ 를 생각해 봅시다. 이 분포를 두 가지 단순 후보 모델로 근사하고 순방향/역방향 KL 을 비교합니다.

1. **평균 지향 모델** $q_{\text{center}} = (0.25, 0.50, 0.25)$: 대칭을 유지하고 두 모드를 모두 덮기 위해 가운데 $x_2$ 에 큰 질량을 둠
2. **모드 지향 모델** $q_{\text{mode}} = (0.96, 0.02, 0.02)$: 오른쪽 모드 $x_3$ 은 포기하고 왼쪽 모드 $x_1$ 하나에만 집중함

| 후보 모델 | 순방향 KL $D_{\mathrm{KL}}(p \| q)$ | 역방향 KL $D_{\mathrm{KL}}(q \| p)$ | 해석 |
| :--- | :---: | :---: | :--- |
| $q_{\text{center}} = (0.25, 0.50, 0.25)$ | **$0.8586\text{ bits}$** | $1.8365\text{ bits}$ | 순방향 KL 에서는 승리(양쪽 모드를 다 0.25 이상 덮음), 역방향 KL 에서는 골짜기 $p(x_2)=0.02$ 에 $0.50$ 을 실어 큰 벌금 |
| $q_{\text{mode}} = (0.96, 0.02, 0.02)$ | $1.7858\text{ bits}$ | **$0.8391\text{ bits}$** | 순방향 KL 에서는 $p(x_3)=0.49$ 를 놓쳐 큰 벌금, 역방향 KL 에서는 골짜기를 피해 **승리** |

이 짧은 숫자가 보여 주는 교훈은 명확합니다. 같은 분포 $p$ 를 근사하더라도 **순방향 KL을 쓰면 두 모드를 아우르는 $q_{\text{center}}$ 를 고르고, 역방향 KL을 쓰면 한쪽 모드에 정밀하게 집중하는 $q_{\text{mode}}$ 를 고릅니다.**

---

## AI·딥러닝과의 연결

- **다중 분류 손실과 소프트맥스 기울기**: [선형 분류와 소프트맥스 회귀](../../ai/d2l/02-linear-classification.md)에서 사용하는 다중 분류 손실이 바로 원-핫 정답 분포 $\mathbf{y}$ 와 소프트맥스 예측 분포 $\mathbf{p}$ 사이의 교차 엔트로피 $H(\mathbf{y}, \mathbf{p}) = -\sum_k y_k \log p_k$ 입니다. [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)에서 확인하듯 이를 로짓 $\mathbf{z}$ 로 미분하면 $\mathbf{p} - \mathbf{y}$ 라는 깔끔한 기울기가 나오며, 원-핫 분포에서 $H(\mathbf{y}) = 0$ 이므로 교차 엔트로피 손실은 곧 순방향 KL $D_{\mathrm{KL}}(\mathbf{y} \| \mathbf{p})$ 과 같습니다.
- **최대우도추정(MLE)과 언어 모델 사전학습**: [확률론](../probability/index.md)과 [통계적 추론](../statistical-inference/index.md)의 최대우도추정(MLE)은 데이터 분포에 대한 **순방향 KL 최소화**입니다. LLM의 다음 토큰 예측(Next-Token Prediction) 학습 역시 매 위치에서 경험 분포(정답 토큰)와 모델 예측 분포 사이의 교차 엔트로피를 최소화하므로, 모델이 데이터의 다양한 표현(모드)을 빠뜨리지 않고 폭넓게 커버(zero-avoiding)하도록 강제합니다.
- **RLHF와 GRPO의 KL 페널티 (역방향 vs 순방향의 실전 선택)**: [선호 학습과 RLHF](../../ai/rl/14-preference-rlhf.md)와 [검증 가능한 보상의 강화 학습(RLVR/GRPO)](../../ai/rl/15-rlvr-grpo.md)에서는 보상만 높이다가 언어 모델 $\pi_\theta$ 가 이상한 문장을 뱉는 **보상 해킹(reward hacking)** 을 막기 위해 기준 모델 $\pi_{\text{ref}}$ 와의 KL 발산 페널티를 목적 함수에 넣습니다. 이때 주로 $\pi_\theta$ 에서 생성한 응답으로 추정하기 쉬운 역방향 KL $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 를 쓰며, 덕분에 정책 $\pi_\theta$ 가 기준 모델의 여러 안전한 응답 모드 중 보상이 높은 특정 모드로 자연스럽게 날카로워지는(mode-seeking) 특성을 보입니다.
- **변분 자유 에너지와 ELBO로의 연결**: 사후 분포를 근사할 때 역방향 KL $D_{\mathrm{KL}}(q_\phi(z|x) \| p(z|x))$ 을 최소화하는 문제를 풀면 정규화 상수 없이도 최적화할 수 있는 **ELBO(Evidence Lower Bound)** 가 등장합니다. 이는 [6. 변분 자유 에너지와 ELBO](06-variational-free-energy.md)에서 본격적으로 다룹니다.

---

## 정리

| 개념 | 핵심 수식 | 성질과 실무 의의 |
| :--- | :--- | :--- |
| 교차 엔트로피 | $H(p, q) = -\sum_x p(x)\log q(x) = H(p) + D_{\mathrm{KL}}(p \| q)$ | $q$ 로 부호화할 때의 평균 길이; $p$ 고정 시 최소화는 $D_{\mathrm{KL}}$ 최소화와 동치 |
| KL 발산 | $D_{\mathrm{KL}}(p \| q) = \sum_x p(x)\log \frac{p(x)}{q(x)}$ | 잘못된 분포 $q$ 사용의 초과 비트 비용; 비대칭이며 거리 함수가 아님 |
| 기브스 부등식 | $D_{\mathrm{KL}}(p \| q) \ge 0$ (등호 $\iff p = q$) | 교차 엔트로피 하한 $H(p, q) \ge H(p)$ 보장 |
| 순방향 KL | $D_{\mathrm{KL}}(p \| q)$ | Zero-avoiding / 평균 지향(mode-covering), MLE·사전학습과 동치 |
| 역방향 KL | $D_{\mathrm{KL}}(q \| p)$ | Zero-forcing / 모드 지향(mode-seeking), 변분 추론(ELBO)·RLHF 페널티 |

- 앞 장의 무손실 압축 한계와 부호 길이 이론은 [2. 소스 부호화 정리와 데이터 압축](02-source-coding.md)에서 확인할 수 있습니다.
- 다음 장인 [4. 결합 엔트로피, 조건부 엔트로피, 상호정보량](04-mutual-information.md)에서는 두 확률 변수 사이에 정보가 얼마나 겹치고 공유되는지를 KL 발산의 특수한 형태로 정의하는 상호정보량(mutual information)을 배웁니다.
- 책 전체 목차는 [정보 이론 개요](index.md)로 돌아가 확인할 수 있습니다.
