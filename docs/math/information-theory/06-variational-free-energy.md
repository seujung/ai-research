---
title: 6. 변분 자유 에너지와 ELBO
tags:
  - math
  - information-theory
---

# 6. 변분 자유 에너지와 ELBO

데이터 $x$ 를 설명하는 잠재 변수(latent variable) $z$ 가 있을 때, 베이즈 추론의 목표는 사후 확률 $p(z \mid x) = \frac{p(x, z)}{p(x)}$ 를 구하는 것입니다. 그러나 실제 모델에서는 분모에 있는 주변 우도(marginal likelihood) $p(x) = \int p(x, z)\, dz$ 가 고차원 적분이나 지수적으로 많은 이산 합의 조합 때문에 계산 불가능(intractable)한 경우가 대부분입니다. <strong>변분 추론(variational inference)</strong>은 풀 수 없는 사후 분포 $p(z \mid x)$ 를 직접 계산하는 대신, 다루기 쉬운 분포족(family)에서 근사 분포 $q(z)$ 를 골라 **증거 하한(ELBO, Evidence Lower Bound)** 을 최대화하거나, 같은 식의 부호만 뒤집은 **변분 자유 에너지(variational free energy) $F(q)$** 를 최소화하여 $q(z)$ 를 $p(z \mid x)$ 에 최대한 가깝게 맞추는 최적화 기법입니다.

!!! info "원문과 자료"
    - 교재: David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003, [공식 무료 PDF](http://www.inference.phy.cam.ac.uk/mackay/itila/)), Chapter 33 (*Variational Methods*), Chapter 2 (*Probability, Entropy, and Inference*)
    - 관련 절: 33.1–33.3절(Gibbs' inequality, Variational Free Energy $\tilde{F}(Q)$), 28장(Occam's Razor and Model Comparison)

---

## 1. 사후 분포 계산의 난점과 변분 아이디어

관측 데이터 $x$ 와 관측되지 않은 잠재 변수 $z$ 로 이루어진 생성 모델 $p(x, z) = p(z)\, p(x \mid z)$ 를 생각해 봅시다. [4장](04-mutual-information.md)의 조건부 확률과 베이즈 정리에 따라 사후 분포는 다음과 같습니다.

$$
p(z \mid x) = \frac{p(x, z)}{p(x)}, \qquad p(x) = \sum_{z} p(x, z) \quad \text{또는} \quad \int p(x, z)\, dz
$$

여기서 $p(x)$ 는 데이터 $x$ 가 모델 아래에서 관측될 전체 확률이므로 **모델 증거(model evidence)** 또는 **주변 우도(marginal likelihood)** 라고 부릅니다. 모델 파라미터 $\theta$ 를 학습할 때도 $\log p_\theta(x)$ 를 최대화해야 하지만, 잠재 변수 $z$ 의 차원이 크면 $p(x)$ 의 합·적분 자체가 병목이 됩니다.

핵심 발상은 적분을 **최적화 문제**로 바꾸는 것입니다. 임의의 다루기 쉬운 확률 분포 $q(z)$ 를 도입한 뒤, $\log p(x)$ 를 직접 구하는 대신 항상 $\log p(x)$ 보다 작거나 같은 **하한(lower bound)** 을 만들고, 그 하한을 최대화하도록 $q(z)$ 를 조정합니다.

---

## 2. 젠센 부등식으로 ELBO 유도하기

### 오목 함수와 젠센 부등식

볼록 최적화([볼록 최적화 개요](../convex-optimization/index.md))에서 함수 $f$ 가 **볼록(convex)** 이라는 것은 그래프 위의 두 점을 이은 직선(현)이 항상 함수 그래프 위쪽에 놓인다는 뜻입니다. 반대로 $\log u$ 는 위로 볼록한 **강한 오목 함수(strictly concave function)** 이므로 임의의 양의 확률 변수 $U > 0$ 에 대해 **젠센 부등식(Jensen's inequality)** 이 성립합니다.

$$
\log \mathbb{E}[U] \ge \mathbb{E}[\log U]
$$

등호는 $U$ 가 확률 $1$ 로 상수일 때만 성립합니다. (이 식의 부호를 뒤집은 $-\log \mathbb{E}[U] \le \mathbb{E}[-\log U]$ 는 [3장](03-cross-entropy-kl.md)에서 다룬 깁스 부등식 $D_{\mathrm{KL}}(p \| q) \ge 0$ 의 토대이기도 합니다.)

### $\log p(x)$ 에 젠센 부등식 적용

$q(z) > 0$ 인 임의의 분포 $q(z)$ 를 $\log p(x)$ 내부에 곱하고 나누어 $q(z)$ 에 대한 기댓값 꼴로 바꿉니다.

$$
\log p(x) = \log \int p(x, z)\, dz = \log \int q(z) \frac{p(x, z)}{q(z)}\, dz = \log \mathbb{E}_{z \sim q(z)}\!\left[\frac{p(x, z)}{q(z)}\right]
$$

여기에 오목 함수 $\log(\cdot)$ 에 대한 젠센 부등식을 적용하면 바로 **ELBO(Evidence Lower Bound)** 가 도출됩니다.

$$
\log p(x) \ge \mathbb{E}_{z \sim q(z)}\!\left[\log \frac{p(x, z)}{q(z)}\right] \triangleq \operatorname{ELBO}(q)
$$

이 부등식은 **어떤 분포 $q(z)$ 를 고르더라도** $\operatorname{ELBO}(q)$ 가 항상 모델 증거 $\log p(x)$ 의 하한임을 보장합니다.

<figure markdown>
![로그 함수의 오목성으로 본 젠센 부등식과 ELBO](images/06-jensen-elbo.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 젠센 부등식으로 본 ELBO</span>

4절 수치 예제의 $q_1=(0.5, 0.5)$ 를 그렸습니다. 비율 $U=p(x,z)/q_1(z)$ 는 $0.14$ 와 $0.48$ 두 값을 가집니다. 평균 $0.31$ 에서 곡선의 높이가 $\ln p(x)=-1.1712$ 이고, 현의 높이가 $\operatorname{ELBO}(q_1)=-1.3500$ 입니다. 둘의 간격 $0.1789$ 는 3절에서 다룰 KL 발산과 같습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 젠센 부등식과 등호 조건($q = p(\cdot \mid x)$) 확인"
    이산 잠재 변수 $z \in \mathcal{Z}$ 를 기준으로 단계별로 전개해 봅시다(연속 변수에서는 $\sum_z$ 를 $\int \cdot\, dz$ 로 바꾸면 동일합니다). 여기서 $\log$ 는 자연로그($\ln$)를 뜻하며, $q(z) > 0$ 이라고 가정합니다.

    1. **기댓값 형태로 변형**: 분모와 분자에 $q(z)$ 를 동시에 넣어도 적분값은 변하지 않습니다.

    $$
    \log p(x) = \log \sum_{z \in \mathcal{Z}} p(x, z) = \log \sum_{z \in \mathcal{Z}} q(z) \frac{p(x, z)}{q(z)}
    $$

    2. **젠센 부등식 적용**: 확률 가중치 $q(z) \ge 0$ ($\sum_z q(z) = 1$) 에 대해 $\log$ 는 오목 함수이므로, 합의 로그가 로그의 합보다 크거나 같습니다.

    $$
    \log \sum_{z \in \mathcal{Z}} q(z) \frac{p(x, z)}{q(z)} \ge \sum_{z \in \mathcal{Z}} q(z) \log \frac{p(x, z)}{q(z)} = \mathbb{E}_{q}[\log p(x, z) - \log q(z)]
    $$

    3. **언제 등호가 성립하는가?**: 젠센 부등식의 등호는 로그 안의 비율 $U(z) = \frac{p(x, z)}{q(z)}$ 가 모든 $z$ 에 대해 동일한 상수 $c$ 일 때 성립합니다. 즉, $p(x, z) = c\, q(z)$ 입니다. 양변을 $z$ 에 대해 합하면 다음을 얻습니다.

    $$
    p(x) = \sum_{z \in \mathcal{Z}} p(x, z) = c \sum_{z \in \mathcal{Z}} q(z) = c \cdot 1 = c
    $$

    따라서 $c = p(x)$ 이며, 등호 조건은 정확히 다음과 같습니다.

    $$
    q(z) = \frac{p(x, z)}{p(x)} = p(z \mid x)
    $$

    즉, 근사 분포 $q(z)$ 가 진짜 사후 분포 $p(z \mid x)$ 와 일치할 때만 하한이 타이트해져 $\operatorname{ELBO}(q) = \log p(x)$ 가 됩니다.

---

## 3. 변분 자유 에너지 $F(q)$ 분해

### 정확한 항등식: $\log p(x) = \operatorname{ELBO}(q) + D_{\mathrm{KL}}(q \| p)$

젠센 부등식은 $\log p(x) - \operatorname{ELBO}(q) \ge 0$ 이라는 사실만 알려주지만, 대수적으로 직접 전개하면 **부등식의 간극(gap)이 정확히 무엇인지** 까지 드러납니다. 결합 확률을 $p(x, z) = p(z \mid x)\, p(x)$ 로 인수분해해 $\operatorname{ELBO}(q)$ 에 대입하면 다음 핵심 항등식을 얻습니다.

$$
\log p(x) = \operatorname{ELBO}(q) + D_{\mathrm{KL}}\!\left(q(z) \,\|\, p(z \mid x)\right)
$$

이 항등식 하나가 변분 추론 전체를 지배합니다. 좌변 $\log p(x)$ 는 관측 데이터 $x$ 와 모델에만 의존하므로 **$q$ 에 대해 상수**입니다. 따라서 $q$ 를 바꾸어 $\operatorname{ELBO}(q)$ 를 키우는 것은 정확히 $D_{\mathrm{KL}}(q(z) \| p(z \mid x))$ 를 줄이는 것과 같습니다.

### 통계역학 관점의 변분 자유 에너지 $F(q)$

MacKay(33장)는 이 식을 통계물리학의 **헬름홀츠 자유 에너지(Helmholtz free energy)** 언어로 깔끔하게 정리합니다. 결합 확률을 에너지 함수 $E(z)$ 와 분배 함수(partition function) $Z = p(x)$ 로 쓰면 볼츠만 분포 꼴이 됩니다.

$$
p(z \mid x) = \frac{1}{Z} e^{-E(z)}, \qquad E(z) \triangleq -\log p(x, z), \qquad Z \triangleq \sum_z e^{-E(z)} = p(x)
$$

이때 **변분 자유 에너지(variational free energy)** $F(q)$ 를 $\operatorname{ELBO}(q)$ 에 음수를 붙인 값으로 정의하면, 두 가지 동치 분해를 얻습니다.

$$
F(q) \triangleq -\operatorname{ELBO}(q) = \underbrace{\mathbb{E}_{q}[E(z)]}_{\text{평균 에너지}} - \underbrace{H(q)}_{\text{엔트로피}} = \underbrace{F_{\text{exact}}}_{\text{참 자유 에너지 } (-\log Z)} + \underbrace{D_{\mathrm{KL}}\!\left(q(z) \,\|\, p(z \mid x)\right)}_{\ge 0}
$$

이 식을 뜯어보면 변분 자유 에너지가 어떤 균형을 맞추는지 직관적으로 보입니다.

1. **평균 에너지 항 $\mathbb{E}_q[E(z)] = -\mathbb{E}_q[\log p(x, z)]$**: 데이터를 가장 잘 설명하고 사전 확률도 높은 잠재 상태 $z$ (즉 $E(z)$ 가 작은 상태)에 확률 질량을 집중시키려 합니다. 이 항만 최소화하면 $q(z)$ 는 최대 사후 확률점(MAP) 하나에 뾰족하게 뭉치는 델타 함수로 붕괴합니다.
2. **엔트로피 보너스 항 $-H(q) = \mathbb{E}_q[\log q(z)]$**: [1장](01-information-entropy.md)의 엔트로피 $H(q) = -\mathbb{E}_q[\log q(z)]$ 를 키우려 합니다. 즉, 사후 불확실성을 무시하고 한 점에 과신(overconfidence)하지 않도록 $q(z)$ 를 가능한 한 넓게 퍼뜨립니다.
3. **자유 에너지 원리**: 두 힘의 균형점에서 $F(q)$ 가 최소화되며, $D_{\mathrm{KL}}(q \| p) \ge 0$ 이므로 $F(q) \ge F_{\text{exact}} = -\log p(x)$ 가 항상 성립합니다.

### ELBO의 또 다른 분해: 재구성 vs 사전 정규화

머신러닝(특히 VAE)에서는 $\log p(x, z) = \log p(x \mid z) + \log p(z)$ 를 써서 ELBO를 다른 두 항으로 쪼개어 읽습니다.

$$
\operatorname{ELBO}(q) = \mathbb{E}_{z \sim q(z)}[\log p(x \mid z)] - D_{\mathrm{KL}}\!\left(q(z) \,\|\, p(z)\right)
$$

- **첫째 항 $\mathbb{E}_q[\log p(x \mid z)]$ (재구성 항, reconstruction)**: 근사 사후 분포에서 뽑은 잠재 코드 $z$ 가 원본 데이터 $x$ 를 얼마나 잘 복원하는지 측정합니다.
- **둘째 항 $-D_{\mathrm{KL}}(q(z) \| p(z))$ (정규화 항, regularization)**: 근사 사후 분포 $q(z)$ 가 사전 분포 $p(z)$ 에서 너무 멀어지지 않도록 제약을 걸어 잠재 공간의 구조를 정돈합니다.

??? note "수식 배경과 전개: $\operatorname{ELBO}(q)$ 의 두 가지 분해 유도"
    $\operatorname{ELBO}(q) = \mathbb{E}_{q}[\log p(x, z) - \log q(z)]$ 에서 출발하여 두 가지 핵심 항등식을 유도합니다.

    **(1) $\log p(x) - D_{\mathrm{KL}}(q \| p)$ 형태 유도**

    곱의 법칙 $p(x, z) = p(z \mid x)\, p(x)$ 에 로그를 취하면 $\log p(x, z) = \log p(z \mid x) + \log p(x)$ 입니다. 이를 ELBO 정의에 대입합니다.

    $$
    \operatorname{ELBO}(q) = \mathbb{E}_{q}\!\left[\log p(z \mid x) + \log p(x) - \log q(z)\right]
    $$

    $\log p(x)$ 는 $z$ 에 의존하지 않는 상수이므로 기댓값 밖으로 그대로 나오고, 나머지 항은 부호를 묶으면 [3장](03-cross-entropy-kl.md)의 KL 발산 정의가 됩니다.

    $$
    \operatorname{ELBO}(q) = \log p(x) - \mathbb{E}_{q}\!\left[\log \frac{q(z)}{p(z \mid x)}\right] = \log p(x) - D_{\mathrm{KL}}\!\left(q(z) \,\|\, p(z \mid x)\right)
    $$

    양변을 정리하면 $\log p(x) = \operatorname{ELBO}(q) + D_{\mathrm{KL}}(q(z) \| p(z \mid x))$ 이며, 양변에 $-1$ 을 곱하면 $F(q) = -\log p(x) + D_{\mathrm{KL}}(q(z) \| p(z \mid x))$ 를 얻습니다.

    **(2) 재구성 항 + 사전 KL 항 형태 유도**

    이번에는 반대로 $p(x, z) = p(x \mid z)\, p(z)$ 로 분해해 대입합니다.

    $$
    \operatorname{ELBO}(q) = \mathbb{E}_{q}\!\left[\log p(x \mid z) + \log p(z) - \log q(z)\right]
    $$

    기댓값의 선형성을 이용해 두 항으로 나눕니다.

    $$
    \operatorname{ELBO}(q) = \mathbb{E}_{q}[\log p(x \mid z)] - \mathbb{E}_{q}\!\left[\log \frac{q(z)}{p(z)}\right] = \mathbb{E}_{q}[\log p(x \mid z)] - D_{\mathrm{KL}}\!\left(q(z) \,\|\, p(z)\right)
    $$

    이 식은 모델이 $x$ 를 잘 설명하도록(첫째 항) 하면서도 잠재 표현 $q(z)$ 가 사전 분포 $p(z)$ 와 크게 어긋나지 않게(둘째 항) 균형을 잡는다는 점을 명확히 보여 줍니다.

---

## 4. KL 최소화와 변분 추론

변분 추론은 허용된 분포족 $\mathcal{Q}$ 안에서 변분 자유 에너지 $F(q)$ 를 최소화(즉 ELBO를 최대화)하는 분포 $q^*$ 를 찾는 문제입니다.

$$
q^*(z) = \arg\min_{q \in \mathcal{Q}} F(q) = \arg\max_{q \in \mathcal{Q}} \operatorname{ELBO}(q) = \arg\min_{q \in \mathcal{Q}} D_{\mathrm{KL}}\!\left(q(z) \,\|\, p(z \mid x)\right)
$$

여기서 **KL 발산의 방향**이 매우 중요합니다.

### 왜 $D_{\mathrm{KL}}(q \| p)$ (Reverse KL) 를 쓰는가?

- **계산 가능성**: 순방향 KL $D_{\mathrm{KL}}(p(z \mid x) \| q(z))$ 는 참 사후 분포 $p(z \mid x)$ 에 대한 기댓값 $\mathbb{E}_{p(z \mid x)}[\cdot]$ 을 요구하므로, 사후 분포에서 샘플링하거나 적분할 수 없으면 계산 자체가 불가능합니다. 반면 역방향 KL $D_{\mathrm{KL}}(q(z) \| p(z \mid x))$ 를 최소화하는 것은 $\log p(x)$ 만 모를 뿐 기댓값이 우리가 고른 $q$ 에 대해 취해지므로, $F(q) = \mathbb{E}_q[\log q(z) - \log p(x, z)]$ 를 직접 최적화할 수 있습니다.
- **질적 특성(Mode-seeking vs Mass-covering)**:
  - **역방향 KL ($D_{\mathrm{KL}}(q \| p)$)**: $p(z \mid x) \approx 0$ 인 영역에서 $q(z) > 0$ 이면 $\log \frac{q}{p} \to +\infty$ 의 엄청난 페널티를 받습니다. 따라서 $q$ 는 $p$ 가 $0$ 인 곳을 철저히 피하고(zero-forcing), 다봉(multimodal) 분포 $p$ 의 **주요 봉우리 하나에 집중(mode-seeking)** 하는 경향이 있습니다.
  - **순방향 KL ($D_{\mathrm{KL}}(p \| q)$)**: $p(z \mid x) > 0$ 인 모든 곳에서 $q(z) \approx 0$ 이면 페널티가 폭발하므로, 모든 봉우리를 다 덮도록 **넓게 퍼지는(mass-covering, zero-avoiding)** 근사를 만듭니다.

### 평균장 근사 (Mean-Field Approximation) 와 좌표 상승

실무에서 가장 널리 쓰이는 분포족 $\mathcal{Q}$ 는 잠재 변수 $z = (z_1, \dots, z_d)$ 가 서로 독립이라고 가정하는 **평균장(mean-field)** 가족입니다.

$$
q(z_1, \dots, z_d) = \prod_{j=1}^{d} q_j(z_j)
$$

이 가정 아래에서 다른 인수 $q_{-j} = \prod_{k \ne j} q_k(z_k)$ 를 고정하고 $q_j(z_j)$ 하나만 최적화하면 닫힌 형식의 갱신식(**좌표 상승 변분 추론, CAVI**)을 얻습니다.

$$
\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}[\log p(x, z)] + \text{const}
$$

각 좌표 $j = 1, \dots, d$ 를 번갈아 갱신할 때마다 $F(q)$ 는 단조 감소(ELBO는 단조 증가)하며 국소 최솟값으로 수렴합니다. 또한 매개변수 $\theta$ 까지 함께 추정할 때는 **EM(Expectation-Maximization) 알고리즘**이 바로 이 변분 프레임워크의 특수한 경우로 해석됩니다. E-단계에서는 $\theta$ 를 고정하고 $q(z) = p_\theta(z \mid x)$ 로 두어 KL 간극을 $0$ 으로 만들고, M-단계에서는 $q$ 를 고정하고 $\operatorname{ELBO}(q, \theta)$ 를 $\theta$ 에 대해 최대화합니다([통계적 추론 9장](../statistical-inference/index.md)).

??? note "수식 배경과 전개: 평균장 최적 조건 $\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}[\log p(x, z)] + \mathrm{const}$ 유도"
    평균장 분포 $q(z) = \prod_{k=1}^d q_k(z_k)$ 를 $\operatorname{ELBO}(q)$ 에 대입한 뒤, $j$ 번째 인수 $q_j(z_j)$ 에 의존하는 항과 의존하지 않는 항을 분리해 봅시다. 여기서 $\text{const}$ 는 $q_j$ 에 무관한 항들을 모은 상수입니다.

    $$
    \operatorname{ELBO}(q) = \int \left(\prod_{k=1}^d q_k(z_k)\right) \left[\log p(x, z) - \sum_{k=1}^d \log q_k(z_k)\right] dz_1 \cdots dz_d
    $$

    $q_j(z_j)$ 에 대해 적분을 바깥으로 빼내고, 나머지 변수 $z_{-j}$ 에 대한 적분은 기댓값 $\mathbb{E}_{q_{-j}}[\cdot]$ 로 묶습니다.

    $$
    \operatorname{ELBO}(q) = \int q_j(z_j) \, \mathbb{E}_{q_{-j}}[\log p(x, z)]\, dz_j - \int q_j(z_j) \log q_j(z_j)\, dz_j + \text{const}
    $$

    이제 $f(z_j) \triangleq \mathbb{E}_{q_{-j}}[\log p(x, z)]$ 라고 두고, 정규화 상수 $\tilde{Z}_j = \int e^{f(z_j)}\, dz_j$ 로 정의한 목표 분포 $\tilde{p}_j(z_j) \triangleq \frac{1}{\tilde{Z}_j} e^{f(z_j)}$ 를 도입합니다. 그러면 $\mathbb{E}_{q_{-j}}[\log p(x, z)] = \log \tilde{p}_j(z_j) + \log \tilde{Z}_j$ 이므로 ELBO는 정확히 하나의 음의 KL 발산으로 바뀝니다.

    $$
    \operatorname{ELBO}(q) = \int q_j(z_j) \log \frac{\tilde{p}_j(z_j)}{q_j(z_j)}\, dz_j + \log \tilde{Z}_j + \text{const} = -D_{\mathrm{KL}}\!\left(q_j(z_j) \,\|\, \tilde{p}_j(z_j)\right) + \text{const}'
    $$

    [3장](03-cross-entropy-kl.md)의 깁스 부등식에 의해 $-D_{\mathrm{KL}}(q_j \| \tilde{p}_j) \le 0$ 이며, 최댓값 $0$ 은 오직 $q_j^*(z_j) = \tilde{p}_j(z_j)$ 일 때만 달성됩니다. 양변에 로그를 취하면 좌표 상승 갱신식을 얻습니다.

    $$
    q_j^*(z_j) \propto \exp\!\left(\mathbb{E}_{q_{-j}}[\log p(x, z)]\right) \quad \Longleftrightarrow \quad \log q_j^*(z_j) = \mathbb{E}_{q_{-j}}[\log p(x, z)] + \text{const}
    $$

### 수치 예제: 이진 잠재 변수 모델에서 ELBO, $F(q)$, KL 분해 검증

이진 잠재 변수 $z \in \{0, 1\}$ 와 관측값 $x$ 에 대해 사전 확률과 우도가 다음과 같이 주어졌다고 합시다.

- 사전 확률: $p(z = 0) = 0.7$, $p(z = 1) = 0.3$
- 우도: $p(x \mid z = 0) = 0.1$, $p(x \mid z = 1) = 0.8$

**1단계: 참 주변 우도 $\log p(x)$ 와 참 사후 분포 $p(z \mid x)$ 계산**

결합 확률은 $p(x, 0) = 0.7 \times 0.1 = 0.07$, $p(x, 1) = 0.3 \times 0.8 = 0.24$ 입니다. 따라서 정확한 모델 증거와 에너지 $E(z) = -\ln p(x, z)$ 는 다음과 같습니다.

$$
p(x) = 0.07 + 0.24 = 0.31, \qquad \ln p(x) = \ln(0.31) \approx -1.1712 \quad (F_{\text{exact}} = -\ln p(x) \approx 1.1712)
$$

$$
E(0) = -\ln(0.07) \approx 2.6593, \qquad E(1) = -\ln(0.24) \approx 1.4271
$$

참 사후 분포는 $p(z = 0 \mid x) = \frac{0.07}{0.31} \approx 0.2258$, $p(z = 1 \mid x) = \frac{0.24}{0.31} \approx 0.7742$ 입니다.

**2단계: 균등 근사 분포 $q_1 = (0.5, 0.5)$ 평가**

- 평균 에너지: $\mathbb{E}_{q_1}[E(z)] = 0.5(2.6593) + 0.5(1.4271) = 2.0432$
- 엔트로피: $H(q_1) = -0.5 \ln(0.5) - 0.5 \ln(0.5) = \ln 2 \approx 0.6931$
- 변분 자유 에너지와 ELBO:

$$
F(q_1) = \mathbb{E}_{q_1}[E(z)] - H(q_1) = 2.0432 - 0.6931 = 1.3500, \qquad \operatorname{ELBO}(q_1) = -1.3500
$$

- 사후 KL 발산:

$$
D_{\mathrm{KL}}(q_1 \| p(\cdot \mid x)) = 0.5 \ln \frac{0.5}{0.2258} + 0.5 \ln \frac{0.5}{0.7742} \approx 0.5(0.7949) + 0.5(-0.4372) = 0.1789
$$

두 값을 더하면 $\operatorname{ELBO}(q_1) + D_{\mathrm{KL}}(q_1 \| p) = -1.3500 + 0.1789 = -1.1712 = \ln p(x)$ 이며, $F(q_1) = 1.3500 = 1.1712 + 0.1789 > F_{\text{exact}}$ 가 정확히 성립함을 볼 수 있습니다.

**3단계: 개선된 근사 분포 $q_2 = (0.2, 0.8)$ 평가**

이번에는 참 사후 분포 $(0.2258, 0.7742)$ 에 훨씬 가까운 $q_2 = (0.2, 0.8)$ 을 대입합니다.

- 평균 에너지: $\mathbb{E}_{q_2}[E(z)] = 0.2(2.6593) + 0.8(1.4271) \approx 1.6735$
- 엔트로피: $H(q_2) = -0.2 \ln(0.2) - 0.8 \ln(0.8) \approx 0.5004$
- 변분 자유 에너지와 ELBO:

$$
F(q_2) = 1.6735 - 0.5004 = 1.1731, \qquad \operatorname{ELBO}(q_2) = -1.1731
$$

- 사후 KL 발산:

$$
D_{\mathrm{KL}}(q_2 \| p(\cdot \mid x)) = 0.2 \ln \frac{0.2}{0.2258} + 0.8 \ln \frac{0.8}{0.7742} \approx 0.0020
$$

확인해 보면 $-1.1731 + 0.0020 = -1.1712 = \ln p(x)$ 입니다. $q_1 \to q_2$ 로 이동하면서 $F(q)$ 가 $1.3500 \to 1.1731$ 로 내려왔고, 그만큼 ELBO가 올라가며 사후 KL 오차가 $0.1789 \to 0.0020$ 으로 줄어들었습니다.

<figure markdown>
![근사 분포에 따른 ELBO와 로그 증거의 간격, 자유 에너지의 분해](images/06-elbo-gap.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> ELBO 와 로그 증거의 간격</span>

가로축은 근사 분포의 $q(z=1)$ 입니다. 왼쪽에서 $\operatorname{ELBO}(q)$ 곡선은 $\ln p(x)=-1.1712$ 를 넘지 못하고, 둘의 간격이 KL 발산입니다. 간격은 $q_1$ 에서 $0.1789$, $q_2$ 에서 $0.0020$ 이며 $q(z=1)=0.7742$ 에서 $0$ 이 됩니다. 오른쪽은 $F(q)$ 를 평균 에너지와 엔트로피로 나눈 것입니다. $F(q)$ 는 같은 점에서 최솟값 $1.1712$ 를 가집니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **변분 오토인코더(VAE)와 재매개변수화 트릭**: 딥러닝에서는 각 데이터 $x^{(i)}$ 마다 CAVI를 돌리는 대신, 인코더 신경망 $q_\phi(z \mid x)$ 가 근사 사후 분포의 파라미터(예: 평균 $\mu_\phi(x)$ 와 분산 $\sigma_\phi^2(x)$)를 한 번에 예측하는 **상각 변분 추론(amortized variational inference)** 을 사용합니다. 이때 $\operatorname{ELBO}(\theta, \phi) = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - D_{\mathrm{KL}}(q_\phi(z \mid x) \| p(z))$ 를 경사 상승법으로 최적화할 때, [미적분 6장](../matrix-calculus/index.md)의 로그-미분 트릭 대신 $z = \mu_\phi + \sigma_\phi \odot \epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$) 로 샘플링을 분리하는 재매개변수화 트릭(reparameterization trick)으로 저분산 기울기를 얻습니다.
- **최적화 관점과 볼록성**: 젠센 부등식은 [볼록 최적화](../convex-optimization/index.md)의 가장 기초적인 도구이며, 평균장 변분 추론의 좌표 상승은 각 좌표에 대해 볼록(KL 최소화)한 부분 문제를 푸는 블록 좌표 하강법(block coordinate descent)입니다.
- **강화 학습·RLHF의 KL 제어 정책**: [7장](07-inference-learning.md)과 [선호 학습과 RLHF](../../ai/rl/14-preference-rlhf.md)에서 볼 수 있듯이, 보상 $r(y)$ 를 최대화하면서 참조 정책 $\pi_{\mathrm{ref}}(y)$ 와의 KL 페널티 $\beta D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{ref}})$ 를 빼는 목적 함수는 에너지 $E(y) = -r(y)/\beta$ 를 갖는 분포에 대한 **변분 자유 에너지 최소화**와 수학적으로 완전히 동일한 구조입니다.

---

## 정리

| 개념 | 핵심 수식 | 직관과 역할 |
| :--- | :--- | :--- |
| 젠센 부등식(ELBO) | $\log p(x) \ge \mathbb{E}_q\!\left[\log \frac{p(x, z)}{q(z)}\right]$ | 적분 불가능한 모델 증거의 계산 가능한 하한 |
| 증거-KL 항등식 | $\log p(x) = \operatorname{ELBO}(q) + D_{\mathrm{KL}}(q(z) \| p(z \mid x))$ | ELBO 최대화 $\Longleftrightarrow$ 사후 분포 KL 최소화 |
| 변분 자유 에너지 | $F(q) = \mathbb{E}_q[E(z)] - H(q) = -\log Z + D_{\mathrm{KL}}(q \| p)$ | 낮은 에너지(적합)와 높은 엔트로피(불확실성 보존)의 균형 |
| 재구성-정규화 분해 | $\operatorname{ELBO}(q) = \mathbb{E}_q[\log p(x \mid z)] - D_{\mathrm{KL}}(q(z) \| p(z))$ | 데이터 복원력과 사전 분포 정규화의 트레이드오프(VAE) |
| 평균장 CAVI 갱신 | $\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}[\log p(x, z)] + \text{const}$ | 인수분해된 근사 분포의 좌표별 닫힌 형식 최적화 |

- 앞 장의 채널 용량과 잡음 있는 통신 정리는 [5. 잡음 채널 부호화 정리](05-noisy-channel.md)에서, KL 발산의 기본 성질과 깁스 부등식은 [3. 교차 엔트로피와 KL 발산](03-cross-entropy-kl.md)에서 확인할 수 있습니다.
- 다음 장인 [7. 정보 이론과 머신러닝·LLM](07-inference-learning.md)에서는 이 책의 개념들을 교차 엔트로피 손실과 MLE, 퍼플렉서티, 양자화 비트율, 그리고 RLHF/RLVR의 KL 제어까지 현대 머신러닝과 LLM 학습 파이프라인으로 통합합니다.
- 책 전체 목차는 [정보 이론 개요](index.md)로 돌아가 확인할 수 있습니다.
