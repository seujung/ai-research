---
title: 객관적 베이즈 추론과 MCMC
tags:
  - math
  - statistical-inference
  - objective-bayes
  - bic
  - mcmc
  - gibbs-sampling
---

# 13. 객관적 베이즈 추론과 MCMC

베이즈 추론은 확률 규칙만으로 가정에서 결론까지 일관되게 도달하는 매력적인 틀을 제공합니다.
그러나 200년 동안 두 가지 장벽이 실용화를 가로막았습니다.
첫째는 사전 경험이 없을 때 사전 분포를 고르는 과정에서 **주관성**이 개입한다는 추론적 장벽이고, 둘째는 고차원 사후 분포의 **적분 계산**이 어렵다는 알고리즘적 장벽입니다.
20세기 후반 **객관적 베이즈**(objective Bayes) 사전 분포와 **MCMC**(마르코프 연쇄 몬테카를로) 계산 기법이 결합하면서, 베이즈 추론은 과학 데이터 분석의 주류 도구로 자리 잡았습니다(2014년 12월 *Annals of Applied Statistics* 논문 24편 중 8편이 주로 객관적 사전 분포 기반 베이즈 분석을 사용했습니다).

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 13: Objective Bayes Inference and Markov Chain Monte Carlo (p. 233–263)

## 13.1 객관적 사전 분포

라플라스(Laplace) 이래 가장 단순한 무정보 사전 분포는 모수 공간 전체에 균등한 **평탄 사전 분포**(flat prior) $g_{\mathrm{flat}}(\theta) = \text{상수}$ 입니다.
비록 적분값이 무한대인 부적절 사전 분포(improper prior)이지만, 주변 밀도 $f(x) = \int f_\theta(x)\,g_{\mathrm{flat}}(\theta)\,d\theta$ 가 유한하면 베이즈 정리가 작동합니다.
그러나 평탄 사전 분포는 **변환 불변성**이 없습니다.
예를 들어 포아송 모형 $x \sim \mathrm{Poi}(\theta)$ 에서 $x = 10$ 을 관측하면 $g_{\mathrm{flat}}(\theta \mid x)$ 는 11장의 신뢰 밀도보다 오른쪽으로 약 $0.5$ 단위 치우칩니다.
반면 **제프리스 사전 분포**(Jeffreys' prior) $g_{\mathrm{Jeff}}(\theta) = \theta^{-1/2}$ 를 쓰면 사후 밀도가 신뢰 밀도와 거의 일치합니다.

다차원 모수 $\theta \in \mathbb{R}^p$ 에서 관심 스칼라 모수 $\tau = t(\theta)$ 에 대한 **피복 매칭 사전 분포**(coverage matching prior)를 구성하려면, 피셔 정보 행렬이 대각 행렬 $\mathrm{diag}(I_\tau, I_{\lambda\lambda})$ 가 되도록 직교 재매개화 $\theta \leftrightarrow (\tau, \lambda)$ 를 수행한 뒤 $g(\tau, \lambda) = I_\tau^{1/2} h(\lambda)$ 를 사용합니다.
핵심 한계는 어떤 단일 사전 분포 $g(\theta)$ 도 모든 관심 함수 $\tau = t(\theta)$ 에 대해 동시에 무정보적일 수 없다는 사실입니다.

??? note "수식 배경과 전개: 제프리스 사전 분포가 변환 불변성을 갖는 이유"

    - **기호와 배경**: $\theta$ 는 우리가 알고 싶은 모수, $\phi = h(\theta)$ 는 $\theta$ 를 다른 단위로 바꾼 모수(예: 표준편차 $\sigma$ 대신 분산 $\sigma^2$ 를 쓰는 재매개화)입니다. $f_\theta(x)$ 는 모수가 $\theta$ 일 때 데이터 $x$ 가 나올 확률(우도), $\log$ 는 자연로그, $\frac{d}{d\theta}$ 는 $\theta$ 에 대한 미분(변화율), $\mathbb{E}_\theta[\cdot]$ 는 모수가 $\theta$ 일 때의 기댓값(평균), $\propto$ 는 '비례한다'는 기호입니다. 모수를 어떤 단위로 표현하든 사후 추론 결과가 달라지지 않도록(변환 불변성) 하려면, 밀도가 좌표 변환 시 늘어나는 비율을 상쇄하는 사전 분포가 필요합니다.

    - **단계별 전개**:

    1. **피셔 정보량 정의**: 데이터 하나가 모수 $\theta$ 에 대해 얼마나 민감한 정보를 담고 있는지 나타내는 피셔 정보량 $I(\theta)$ 는 로그우도의 이계 도함수 기댓값으로 정의합니다.

    $$
    I(\theta) = -\mathbb{E}_\theta\!\left[\frac{d^2}{d\theta^2}\log f_\theta(x)\right] = \mathbb{E}_\theta\!\left[\left(\frac{d}{d\theta}\log f_\theta(x)\right)^2\right]
    $$

    2. **좌표 변환과 피셔 정보량의 변화**: 새로운 모수 $\phi = h(\theta)$ (역변환 $\theta = h^{-1}(\phi)$)로 바꾸면 연쇄 법칙(chain rule)에 의해 $\frac{d}{d\phi}\log f_{\theta(\phi)}(x) = \frac{d}{d\theta}\log f_\theta(x) \cdot \frac{d\theta}{d\phi}$ 가 됩니다. 이를 제곱해 기댓값을 취하면 새로운 모수의 피셔 정보량 $I_\phi(\phi)$ 를 얻습니다.

    $$
    I_\phi(\phi) = \mathbb{E}\!\left[\left(\frac{d}{d\theta}\log f_\theta(x)\right)^2 \left(\frac{d\theta}{d\phi}\right)^2\right] = I(\theta)\left(\frac{d\theta}{d\phi}\right)^2
    $$

    3. **제곱근과 확률밀도 변수 변환의 일치**: 양변에 양의 제곱근을 취하면 $I_\phi(\phi)^{1/2} = I(\theta)^{1/2}\left|\frac{d\theta}{d\phi}\right|$ 가 됩니다. 확률밀도 함수 $g(\theta)$ 를 $\phi$ 의 밀도 $\tilde{g}(\phi)$ 로 바꿀 때는 구간 폭의 비율인 야코비안 $\left|\frac{d\theta}{d\phi}\right|$ 를 곱해 $\tilde{g}(\phi) = g(\theta)\left|\frac{d\theta}{d\phi}\right|$ 가 되어야 합니다. 따라서 $g_{\mathrm{Jeff}}(\theta) \propto I(\theta)^{1/2}$ 로 잡으면 변환 뒤에도 $\tilde{g}_{\mathrm{Jeff}}(\phi) \propto I_\phi(\phi)^{1/2}$ 로 형태가 완전히 보존됩니다.

    4. **포아송 분포에서의 $g_{\mathrm{Jeff}}(\theta) = \theta^{-1/2}$ 유도**: 포아송 확률질량함수 $f_\theta(x) = \frac{e^{-\theta}\theta^x}{x!}$ 에 로그를 취하고 두 번 미분하면 다음과 같습니다.

    $$
    \log f_\theta(x) = -\theta + x\log\theta - \log(x!) \;\Longrightarrow\; \frac{d}{d\theta}\log f_\theta(x) = -1 + \frac{x}{\theta} \;\Longrightarrow\; \frac{d^2}{d\theta^2}\log f_\theta(x) = -\frac{x}{\theta^2}
    $$

    포아송 분포의 기댓값은 $\mathbb{E}_\theta[x] = \theta$ 이므로 $I(\theta) = -\mathbb{E}_\theta[-x/\theta^2] = \frac{\theta}{\theta^2} = \frac{1}{\theta}$ 가 되고, 제곱근을 취하면 $g_{\mathrm{Jeff}}(\theta) \propto I(\theta)^{1/2} = \theta^{-1/2}$ 를 얻습니다.

    직관적으로, 피셔 정보량의 제곱근을 사전 밀도로 쓰면 측정 단위를 바꾸어 공간이 늘어나거나 줄어들어도 그 비율만큼 사전 밀도가 자동으로 보정되어 추론 결과가 일관됩니다.

    - **관련 기초 문서**: [3. 베이즈 추론](03-bayesian-inference.md), [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [확률론](../probability/index.md)

## 13.2 켤레 사전 분포

실무에서는 계산이 편한 **켤레 사전 분포**(conjugate prior)를 자주 사용합니다.
기댓값 모수 $\mu = E_\alpha\{x\}$ 로 색인된 1-모수 지수족 $f_\mu(x) = e^{\alpha x - \psi(\alpha)} f_0(x)$ 에서 표본 $x = (x_1, \ldots, x_n)$ 의 충분 통계량은 표본 평균 $\bar{x}$ 입니다.
켤레 사전 분포는 두 초모수 $(n_0, x_0)$ 를 갖는 다음 밀도족입니다.

$$
g_{n_0, x_0}(\mu) = \frac{c\, e^{n_0 [x_0 \alpha - \psi(\alpha)]}}{V(\mu)}, \qquad V(\mu) = \mathrm{var}_\mu(x)
$$

정리 13.1에 따라 사후 분포는 같은 족 $g_{n_+, \bar{x}_+}(\mu)$ 가 되며, 사후 기댓값은 가중 평균입니다.

$$
n_+ = n_0 + n, \qquad \bar{x}_+ = \frac{n_0}{n_+}\, x_0 + \frac{n}{n_+}\, \bar{x} = E\{\mu \mid x\}
$$

??? note "수식 배경과 전개: 1-모수 지수족 켤레 사전 분포와 사후 기댓값 가중 평균"

    - **기호와 배경**: $\alpha$ 는 지수족의 자연 모수(natural parameter), $\mu = E_\alpha\{x\}$ 는 데이터의 기댓값 모수, $\psi(\alpha)$ 는 확률 합이 $1$ 이 되도록 맞추는 로그 정규화 상수입니다. $V(\mu) = \mathrm{var}_\mu(x)$ 는 분산(데이터의 퍼짐 정도), $\sum_{i=1}^n$ 은 $1$ 번부터 $n$ 번까지 모두 더하라는 기호, $\prod_{i=1}^n$ 은 모두 곱하라는 기호, $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ 는 표본 평균입니다. 켤레 사전 분포를 쓰면 사후 분포를 구할 때 복잡한 적분 없이 모수 숫자만 덧셈으로 갱신할 수 있습니다.

    - **단계별 전개**:

    1. **표본 $n$ 개의 결합 우도 계산**: 표본 $x_1, \ldots, x_n$ 이 서로 독립이므로 결합 확률(우도)은 각 확률밀도의 곱($\prod$)으로 씁니다. 지수 함수 $e^A e^B = e^{A+B}$ 성질을 이용해 지수 부분을 하나로 모읍니다.

    $$
    f_\mu(x_1, \ldots, x_n) = \prod_{i=1}^n e^{\alpha x_i - \psi(\alpha)} f_0(x_i) = \exp\!\left(\alpha \sum_{i=1}^n x_i - n\psi(\alpha)\right) \prod_{i=1}^n f_0(x_i) = e^{n[\bar{x}\alpha - \psi(\alpha)]} \prod_{i=1}^n f_0(x_i)
    $$

    2. **사전 분포와 우도의 곱(베이즈 정리)**: 사후 밀도 $g(\mu \mid x)$ 는 사전 밀도 $g_{n_0, x_0}(\mu)$ 와 우도의 곱에 비례($\propto$)합니다. $\mu$ 에 의존하지 않는 상수항 $c$ 와 $\prod_{i=1}^n f_0(x_i)$ 는 비례 상수에 흡수됩니다.

    $$
    g(\mu \mid x) \propto g_{n_0, x_0}(\mu) \cdot f_\mu(x_1, \ldots, x_n) \propto \frac{e^{n_0[x_0\alpha - \psi(\alpha)]}}{V(\mu)} \cdot e^{n[\bar{x}\alpha - \psi(\alpha)]}
    $$

    3. **지수의 덧셈으로 모수 갱신**: 두 지수항을 합치고, $\alpha$ 와 $\psi(\alpha)$ 의 계수를 정리합니다.

    $$
    n_0[x_0\alpha - \psi(\alpha)] + n[\bar{x}\alpha - \psi(\alpha)] = (n_0 + n)\left[\left(\frac{n_0 x_0 + n\bar{x}}{n_0 + n}\right)\alpha - \psi(\alpha)\right] = n_+[\bar{x}_+\alpha - \psi(\alpha)]
    $$

    따라서 사후 밀도는 $g(\mu \mid x) \propto e^{n_+[\bar{x}_+\alpha - \psi(\alpha)]}/V(\mu)$ 가 되어, 사전 분포와 완전히 같은 함수 꼴인 $g_{n_+, \bar{x}_+}(\mu)$ 를 따릅니다.

    4. **사후 기댓값과 이항 분포 예시 확인**: 켤레 밀도식의 $\alpha$ 에 대한 정규화 적분 $\int \frac{d}{d\alpha} e^{n_+[\bar{x}_+\alpha - \psi(\alpha)]} \dots$ 에서 $\psi'(\alpha) = \mu$ 성질과 부분적분을 이용하면 사후 평균 $E\{\mu \mid x\} = \bar{x}_+$ 가 성립합니다. 특히 성공 횟수 $s = n\bar{x}$ 인 이항 분포에서 $(n_0, x_0) = (2, 1/2)$ 를 대입하면 다음과 같습니다.

    $$
    \bar{x}_+ = \frac{2 \cdot \frac{1}{2} + n \cdot \frac{s}{n}}{2 + n} = \frac{s + 1}{n + 2}
    $$

    직관적으로, 켤레 사전 분포는 실제 데이터를 모으기 전에 크기 $n_0$, 평균 $x_0$ 인 가상의 예비 표본을 미리 관측해 둔 것과 같아서 사후 평균이 두 평균의 가중 평균이 됩니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [3. 베이즈 추론](03-bayesian-inference.md)

이는 크기 $n_0$, 평균 $x_0$ 인 가상의 사전 표본을 관측 데이터에 합친 것과 같습니다.
이항 분포($n$ 회 중 $s$ 회 성공)에서 $(n_0, x_0) = (2, 1/2)$ 를 두면 사후 기댓값이 $(s + 1)/(n + 2)$ 가 됩니다.
객관적 베이즈에서는 사전 분포가 데이터에 미치는 영향을 줄이면서도 적분 가능한(proper) 분포를 유지하기 위해 $n_0 = 1$ 처럼 작은 값을 선호합니다.

| 분포 ($x_i$) | 켤레 사전 분포 $g_{n_0, x_0}(\mu)$ | 사후 분포 $g(\mu \mid x)$ |
| --- | --- | --- |
| 정규 $\mathcal{N}(\mu, \sigma_1^2)$ ($\sigma_1^2$ 기지) | $\mathcal{N}(x_0, \sigma_1^2 / n_0)$ | $\mathcal{N}(\bar{x}_+, \sigma_1^2 / n_+)$ |
| 포아송 $\mathrm{Poi}(\mu)$ | $\mathrm{Gam}(n_0 x_0, 1/n_0)$ | $\mathrm{Gam}(n_+ \bar{x}_+, 1/n_+)$ |
| 이항 $\mathrm{Bi}(1, \pi)$ | $\mathrm{Be}(n_0 x_0, n_0(1 - x_0))$ | $\mathrm{Be}(n_+ \bar{x}_+, n_+(1 - \bar{x}_+))$ |
| 감마 $G_\gamma / \gamma$ ($\gamma$ 기지) | $n_0 x_0 \gamma / G_{n_0\gamma + 1}$ | $n_+ \bar{x}_+ \gamma / G_{n_+\gamma + 1}$ |

혈관수축(vasoconstriction) 데이터($n = 39$, 비수축 $19$ 명, 수축 $20$ 명)에 로지스틱 회귀 $\log(\pi_i/(1-\pi_i)) = \alpha_0 + \alpha_1 x_i$ 를 적합하면 평탄 사전, 제프리스 사전, 켤레 사전 $g_{1,0}(\alpha)$ 는 비슷한 사후 등고선을 그립니다.
반면 $B = 8000$ 모수적 부트스트랩 분포는 왼쪽 꼬리가 더 두드러지며, 첫째 좌표 $\gamma_1$ 에 대한 BCa 신뢰 밀도($(z_0, a) = (0.123, 0.053)$)는 제프리스 사후 밀도보다 오른쪽으로 이동합니다.
객관적 베이즈는 주관적 베이즈의 사전 정보 도출 작업을 생략하고도 빈도주의 정확도 검증(예: 선택적 추론, 중단 규칙)을 우회한다는 비판을 받습니다.

## 13.3 모형 선택과 베이즈 정보 기준 (BIC)

두 모형 $M_0$ 과 $M_1$ 을 비교할 때 베이즈 모형 선택은 사후 오즈비를 계산합니다.

$$
\frac{\pi_1(x)}{\pi_0(x)} = \frac{\pi_1}{\pi_0}\, B(x), \qquad B(x) = \frac{f_1(x)}{f_0(x)} = \frac{\int_{M_1} f_\theta(x)\, g_1(\theta)\, d\theta}{\int_{M_0} f_\theta(x)\, g_0(\theta)\, d\theta}
$$

여기서 $B(x)$ 를 **베이즈 인자**(Bayes factor)라고 합니다.
제프리스의 증거 척도에서 $B(x)$ 가 $1\text{–}3$ 이면 미약함, $3\text{–}20$ 이면 긍정적(positive), $20\text{–}50$ 이면 강함, $150$ 초과면 매우 강함으로 해석합니다.

사전 분포 $g_0, g_1$ 을 직접 지정하지 않고 $B(x)$ 를 근사하는 도구가 **베이즈 정보 기준(BIC)** 입니다.
자유도 $p$, 표본 크기 $n$, MLE $\hat{\theta}$ 에 대해 $\mathrm{BIC}(M) = \log f_{\hat{\theta}}(x) - \frac{p}{2}\log n$ 으로 정의하면, 윌크스(Wilks) 우도비 통계량 $W(x) = 2\log\{f_{\hat{\theta}_1}(x)/f_{\hat{\theta}_0}(x)\}$ 와 모수 차원 차이 $d = p_1 - p_0$ 로 다음 근사가 성립합니다.

$$
\log B_{\mathrm{BIC}}(x) = \mathrm{BIC}(M_1) - \mathrm{BIC}(M_0) = \frac{1}{2}\big\{W(x) - d\log n\big\}
$$

??? note "수식 배경과 전개: 베이즈 인자(Bayes factor)에서 BIC 근사 유도 (라플라스 근사)"

    - **기호와 배경**: 모형 $M_k$ ($k \in \{0, 1\}$)는 $p_k$ 개의 자유 모수 $\theta \in \mathbb{R}^{p_k}$ 를 가집니다. $\int_{M_k} (\cdots)\,d\theta$ 는 모수 공간 전체에 대한 다차원 적분, $\hat{\theta}_k$ 는 데이터를 가장 잘 설명하는 최대우도추정량(MLE), $\nabla$ 는 기울기(일계 미분 벡터), $\top$ 는 행렬이나 벡터의 행과 열을 뒤집는 전치 기호, $\det(\cdot)$ 는 행렬식(공간 부피가 늘어나는 배율)입니다. 모형 주변 밀도 $f_k(x) = \int_{M_k} f_\theta(x) g_k(\theta)\,d\theta$ 는 직접 적분하기 어렵기 때문에, 정점 $\hat{\theta}_k$ 근처에서 종 모양(정규 분포)으로 근사해 계산 가능한 BIC 공식을 얻습니다.

    - **단계별 전개**:

    1. **로그우도의 2차 테일러 근사**: 표본 크기 $n$ 이 크면 우도 $f_\theta(x)$ 는 최대우도추정량 $\hat{\theta}_k$ 근처에 날카롭게 모입니다. 최대점 $\hat{\theta}_k$ 에서는 일계 미분(기울기)이 $\mathbf{0}$ 이므로 로그우도 $\ell(\theta) = \log f_\theta(x)$ 를 2차까지만 전개할 수 있습니다. 여기서 $H_n = -\nabla^2 \ell(\hat{\theta}_k) = n \hat{I}_k$ 는 관측 피셔 정보 행렬입니다.

    $$
    \log f_\theta(x) \approx \log f_{\hat{\theta}_k}(x) - \frac{1}{2}(\theta - \hat{\theta}_k)^\top (n\hat{I}_k)(\theta - \hat{\theta}_k)
    $$

    2. **가우시안 적분으로 주변 우도 근사 (라플라스 근사)**: $\hat{\theta}_k$ 주변에서 사전 밀도 $g_k(\theta)$ 는 거의 상수 $g_k(\hat{\theta}_k)$ 로 취급해 적분 밖으로 빼냅니다. $p_k$ 차원 다변량 정규 밀도의 적분 공식 $\int_{\mathbb{R}^{p_k}} \exp\!\left(-\frac{1}{2} u^\top A u\right) du = (2\pi)^{p_k/2} (\det A)^{-1/2}$ 에 $A = n\hat{I}_k$ 를 대입합니다.

    $$
    f_k(x) \approx f_{\hat{\theta}_k}(x)\, g_k(\hat{\theta}_k) \int_{\mathbb{R}^{p_k}} \exp\!\left(-\frac{n}{2}(\theta - \hat{\theta}_k)^\top \hat{I}_k (\theta - \hat{\theta}_k)\right) d\theta = f_{\hat{\theta}_k}(x)\, g_k(\hat{\theta}_k) \cdot (2\pi)^{p_k/2} \det(n\hat{I}_k)^{-1/2}
    $$

    3. **로그 변환과 $\log n$ 항 분리**: $p_k \times p_k$ 행렬에 스칼라 $n$ 을 곱하면 행렬식은 $\det(n\hat{I}_k) = n^{p_k} \det(\hat{I}_k)$ 이 됩니다. 양변에 자연로그를 취하고 $n$ 에 따라 커지는 항과 상수 크기 항($O(1)$)을 분리합니다.

    $$
    \log f_k(x) \approx \log f_{\hat{\theta}_k}(x) - \frac{p_k}{2}\log n + \underbrace{\log g_k(\hat{\theta}_k) + \frac{p_k}{2}\log(2\pi) - \frac{1}{2}\log\det(\hat{I}_k)}_{O(1)\text{ 상수 오차}}
    $$

    4. **두 모형의 차이로 BIC 공식 완성**: $O(1)$ 항을 무시한 값이 $\mathrm{BIC}(M_k) = \log f_{\hat{\theta}_k}(x) - \frac{p_k}{2}\log n$ 입니다. 두 모형의 로그 베이즈 인자 $\log B(x) = \log f_1(x) - \log f_0(x)$ 를 근사하고, $W(x) = 2\log\{f_{\hat{\theta}_1}(x)/f_{\hat{\theta}_0}(x)\}$ 와 $d = p_1 - p_0$ 을 대입하면 최종식을 얻습니다.

    $$
    \log B_{\mathrm{BIC}}(x) = \left(\log f_{\hat{\theta}_1}(x) - \log f_{\hat{\theta}_0}(x)\right) - \frac{p_1 - p_0}{2}\log n = \frac{1}{2}\big\{W(x) - d\log n\big\}
    $$

    직관적으로, 모수 하나를 늘릴 때마다 데이터 적합도($\log f_{\hat{\theta}}$)는 올라가지만 우도가 집중되는 폭이 그 모수 방향으로 $1/\sqrt{n}$ 배로 좁아져 사전 확률 가운데 그만큼만 주변 우도에 기여하기 때문에 모수당 $\frac{1}{2}\log n$ 만큼의 벌점이 자동으로 붙습니다.

    - **관련 기초 문서**: [12. 교차 검증과 Cp 예측 오차 추정](12-cross-validation-cp.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [선형대수](../linear-algebra/index.md)

AIC의 페널티 $2d$ 와 달리 BIC의 페널티 $d\log n$ 은 표본 크기 $n$ 이 커질수록 커져 작은 모형 $M_0$ 를 강하게 선호합니다.
혈관수축 데이터($d = 1$)에서 $W = 7.07$ 일 때 $B_{\mathrm{BIC}} = 5.49$ 로 제프리스 척도에서는 긍정적이지만 강하지 않은 증거인 반면, 빈도주의 $z = 2.36$(유의 수준 약 $0.018$)은 피셔 척도에서 상당한 증거입니다.

이 차이는 표본 크기가 클 때 극대화됩니다.
$x_i \sim \mathcal{N}(\mu, 1)$ 에서 베이즈 일관성(sample size coherency)은 $g_1^{(n)}(\mu) = g_1^{(1)}(\mu/\sqrt{n})/\sqrt{n}$ 을 요구하므로 고정된 $z$ 통계량에서 $B(x^{(n)})$ 이 $1/\sqrt{n}$ 속도로 감소합니다.
예컨대 $z = 3.29$ ($p = 0.001$, 피셔 척도에서 압도적 증거)라도 $n = 10{,}000$ 이면 $B_{\mathrm{BIC}} = 2.24$ 로 내려갑니다.
한편 전립선암 유전자 데이터($N = 6033$ 개 유전자, 히스토그램 구간 $49$ 개)에 로그 다항 포아송 GLM을 적합하면 AIC, BIC($n = 49$), BIC($n = 6033$), GIC($c_n = 1.92$) 네 기준 모두 4차 다항 모형을 최적 모형으로 선택합니다.

## 13.4 깁스 표집과 MCMC

고차원 사후 분포 $g(\theta \mid x) = g(\theta)f_\theta(x)/f(x)$ 의 분모 $f(x)$ 를 직접 적분하는 대신, 사후 분포에서 표본 $\theta^{(1)}, \ldots, \theta^{(B)}$ 를 추출하면 사후 확률과 적률을 부트스트랩처럼 근사할 수 있습니다.
**MCMC** 는 목표 사후 분포 $p$ 를 정상 분포(equilibrium distribution)로 갖는 마르코프 연쇄를 구성합니다.

**깁스 표집**(Gibbs sampling)은 $K$ 차원 벡터 $\theta = (\theta_1, \ldots, \theta_K)$ 를 한 번에 추출하는 대신, 나머지 성분이 주어졌을 때의 1차원 **완전 조건부 분포**(full conditional distribution)에서 차례로 추출합니다.

$$
\theta_k^{(b)} \sim g_{(k)}\!\left(\theta_k \;\middle|\; \theta_{(k)}^{(b-1)}, x\right), \qquad k = 1, 2, \ldots, K
$$

혈관수축 데이터 $y = 1$ 집단($n = 20$)의 정규 분포 모형 $x_i \sim \mathcal{N}(\mu, \tau)$ 에 켤레 사전 분포를 두고 $B = 10{,}000$ 회 깁스 표집을 수행하면, 약한 사전 정보($k_1 = 1$)에서도 분산 $\tau$ 의 사후 분포가 무정보 모수적 부트스트랩보다 좁아지는 정규화 효과를 확인할 수 있습니다.
또한 $y = 1$ 과 $y = 0$ 집단의 독립 깁스 표본을 결합한 베이즈 $t$-통계량 $\delta^{(b)} = (\mu_1^{(b)} - \mu_0^{(b)})/\sqrt{\tau_1^{(b)}/n_1 + \tau_0^{(b)}/n_0}$ 에서 $\Pr(\delta < 0 \mid \text{data}) = 0.0028$ 을 얻습니다(고전적 단측 $t$-검정은 $p = 0.0047$).

완전 조건부 분포를 직접 뽑기 어려울 때는 더 일반적인 **메트로폴리스–헤이스팅스**(Metropolis–Hastings) MCMC를 씁니다.
현재 상태 $\theta^{(b)} = \theta(i)$ 에서 제안 분포 $q(i, j)$ 로 후보 $\theta(j)$ 를 뽑은 뒤 다음 확률로 이동을 수락합니다.

$$
Q(i, j) = q(i, j)\,\min\!\left(\frac{p(j)\,q(j, i)}{p(i)\,q(i, j)},\, 1\right), \qquad j \neq i
$$

이 전이 확률은 세부 균형 조건 $p(i)Q(i, j) = p(j)Q(j, i)$ 를 만족하므로 목표 분포 $p$ 로 수렴합니다.
핵심 장점은 비율 $p(j)/p(i)$ 에서 계산 불가능한 정규화 상수 $f(x)$ 가 약분된다는 점입니다.

??? note "수식 배경과 전개: 메트로폴리스-헤이스팅스 수락 확률과 세부 균형 조건 증명"

    - **기호와 배경**: $p(i) = g(\theta(i) \mid x) = \frac{g(\theta(i))f_{\theta(i)}(x)}{f(x)}$ 는 우리가 표본을 뽑고 싶은 목표 사후 확률 분포입니다. $q(i, j)$ 는 현재 상태 $i$ 에서 다음 후보 $j$ 를 제안하는 확률, $\min(a, 1)$ 은 $a$ 와 $1$ 중 더 작은 값을 고르는 함수(확률이 $1$ 을 넘지 않도록 자름), $Q(i, j)$ 는 실제로 상태 $i$ 에서 $j$ 로 이동할 최종 전이 확률입니다. 분모 $f(x)$ 를 계산하지 않고도 $p$ 에 맞는 표본을 생성하는 것이 이 알고리즘의 핵심입니다.

    - **단계별 전개**:

    1. **정규화 상수 $f(x)$ 의 약분**: 목표 분포의 비율 $\frac{p(j)}{p(i)}$ 를 쓰면 분자와 분모 모두에 똑같이 들어 있는 주변 밀도 $f(x)$ 가 그대로 지워집니다.

    $$
    \frac{p(j)}{p(i)} = \frac{g(\theta(j)) f_{\theta(j)}(x) / f(x)}{g(\theta(i)) f_{\theta(i)}(x) / f(x)} = \frac{g(\theta(j)) f_{\theta(j)}(x)}{g(\theta(i)) f_{\theta(i)}(x)}
    $$

    따라서 계산 불가능한 고차원 적분 $f(x)$ 를 전혀 몰라도 수락 확률 $\alpha(i, j) = \min\!\left(\frac{p(j)q(j, i)}{p(i)q(i, j)},\, 1\right)$ 을 정확히 계산할 수 있습니다.

    2. **세부 균형 조건(Detailed Balance) 증명**: 서로 다른 두 상태 $i \neq j$ 를 잡을 때, $\frac{p(j)q(j,i)}{p(i)q(i,j)}$ 이 $1$ 이상인 경우와 $1$ 미만인 경우 중 하나가 성립합니다. 일반성을 잃지 않고 $p(i)q(i, j) \le p(j)q(j, i)$ 라고 가정하면 $\frac{p(j)q(j,i)}{p(i)q(i,j)} \ge 1$ 이고 역수인 $\frac{p(i)q(i,j)}{p(j)q(j,i)} \le 1$ 입니다. 양방향 유량을 계산해 비교합니다.

    $$
    p(i)Q(i, j) = p(i)q(i, j) \cdot \min\!\left(\frac{p(j)q(j, i)}{p(i)q(i, j)},\, 1\right) = p(i)q(i, j) \cdot 1 = p(i)q(i, j)
    $$

    $$
    p(j)Q(j, i) = p(j)q(j, i) \cdot \min\!\left(\frac{p(i)q(i, j)}{p(j)q(j, i)},\, 1\right) = p(j)q(j, i) \cdot \frac{p(i)q(i, j)}{p(j)q(j, i)} = p(i)q(i, j)
    $$

    두 결과가 정확히 같으므로 $p(i)Q(i, j) = p(j)Q(j, i)$ 가 성립합니다($i = j$ 일 때는 자명하게 성립).

    3. **정상 분포(Stationary Distribution) 확인**: 위 등식의 양변을 모든 출발 상태 $i$ 에 대해 더하고($\sum_i$), 상태 $j$ 에서 어딘가로 갈 확률의 총합 $\sum_i Q(j, i) = 1$ 임을 이용합니다.

    $$
    \sum_i p(i) Q(i, j) = \sum_i p(j) Q(j, i) = p(j) \sum_i Q(j, i) = p(j)
    $$

    즉, 한 번 분포 $p$ 에 도달하면 다음 단계에서도 분포가 그대로 $p$ 로 유지됩니다. (깁스 표집은 제안 분포로 완전 조건부 분포를 쓰므로 수락 비율이 항상 $1$ 이 되는 특수한 경우입니다.)

    직관적으로, 두 상태 $i$ 와 $j$ 사이를 오가는 확률 흐름의 양을 정확히 똑같이 맞춰 주면 시간이 지날수록 연쇄 전체의 비율이 목표 사후 분포 $p$ 에 안착합니다.

    - **관련 기초 문서**: [3. 베이즈 추론](03-bayesian-inference.md), [확률론](../probability/index.md)

<figure markdown>
![깁스 표집과 유전자 집단 혼합 삼각도](images/ch13-mcmc-and-admixture.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 깁스 표집의 축 방향 이동과 집단 혼합 모형</span>

왼쪽은 고차원 사후 분포 $p(\theta \mid x)$ 에서 좌표축을 따라 조건부 추출을 번갈아 수행하는 깁스 표집의 경로를 보여 줍니다.
오른쪽은 3개 조상 집단의 혼합 비율 사후 평균을 삼각 단체의 무게중심 좌표로 시각화한 결과입니다.
</figcaption>
</figure>

## 13.5 응용 예시: 집단 혼합 모형 (Population Admixture)

집단 유전학에서는 개인의 유전체가 $J$ 개 조상 집단에서 어떤 비율로 섞였는지 추정합니다.
$n = 197$ 명(일본인, 유럽인, 아프리카인, 아프리카계 미국인)에 대해 $M = 100$ 개 SNP 유전자좌의 유전자형 $G_{im} \in \{0, 1, 2\}$ 를 관측하고, 각 개인의 $J = 3$ 개 조상 비율 $Q_i \in \mathcal{S}_3$ 와 집단별 대립유전자 빈도 $P_{jm}$ 을 추정합니다.

잠재 조상 지시 변수 $Z_{im} = (Z_{im}^{(1)}, Z_{im}^{(2)})$ 를 도입하고, 평탄 디리클레 사전 분포 $Q_i \sim \mathrm{D}(\alpha, \alpha, \alpha)$ ($\alpha = 1$)와 베타 사전 분포 $P_{jm} \sim \mathrm{D}(\beta, \beta)$ ($\beta = 1$)를 둡니다.
깁스 표집은 초기 $1000$ 회 버린(burn-in) 후 $2000$ 회 반복하며 다음 두 단계를 번갈아 수행합니다.

1. 현재 $P, Q$ 가 주어졌을 때 각 염색체 사본의 조상 $Z_{im}^{(c)}$ 를 조건부 확률 $\Pr(Z_{im}^{(c)} = j \mid X, P, Q) \propto Q_{ij}\Pr(X_{im}^{(c)} \mid P, Z_{im}^{(c)} = j)$ 에서 추출합니다.
2. 현재 $Z$ 가 주어졌을 때 켤레성을 이용해 $P_{jm} \mid X, Z \sim \mathrm{D}(\beta + n_{jm}^{(0)}, \beta + n_{jm}^{(1)})$ 과 $Q_i \mid X, Z \sim \mathrm{D}(\alpha + m_{i1}, \alpha + m_{i2}, \alpha + m_{i3})$ 을 추출합니다.

??? note "수식 배경과 전개: 디리클레-다항 켤레성과 집단 혼합 깁스 업데이트"

    - **기호와 배경**: $\mathcal{S}_3 = \{(q_1, q_2, q_3) : q_j \ge 0,\; q_1 + q_2 + q_3 = 1\}$ 은 합이 $1$ 인 $3$ 개 비율 벡터의 집합(삼각 단체), $\mathrm{D}(\alpha_1, \alpha_2, \alpha_3)$ 는 이러한 비율 벡터에 대한 디리클레(Dirichlet) 확률분포입니다. $\sim$ 는 '이 분포에서 표본을 뽑는다(따른다)', $\mid$ 는 '조건하에(주어졌을 때)', $Z_{im}^{(c)} \in \{1, 2, 3\}$ 은 $i$ 번째 사람의 $m$ 번째 유전자좌의 $c$ 번째 염색체 사본($c \in \{1, 2\}$)이 어느 조상 집단에서 왔는지 나타내는 잠재 지시 변수, $m_{ij}$ 는 $i$ 번째 개인에서 조상 $j$ 로 배정된 유전자좌 사본 수입니다. 잠재 변수 $Z$ 를 알면 관측 유전자형과 조상 비율이 단순한 횟수 세기 문제로 분해됩니다.

    - **단계별 전개**:

    1. **1단계: 각 염색체 사본의 조상 배정 ($Z \mid X, P, Q$)**: $i$ 번째 사람의 조상 비율 $Q_i = (Q_{i1}, Q_{i2}, Q_{i3})$ 가 주어졌을 때, 특정 사본이 조상 $j$ 에서 유래할 사전 확률은 $Q_{ij}$ 입니다. 조상 $j$ 에서 왔을 때 관측 대립유전자 $X_{im}^{(c)} \in \{0, 1\}$ 이 나올 우도는 $P_{jm}^{X_{im}^{(c)}}(1 - P_{jm})^{1 - X_{im}^{(c)}}$ 이므로 베이즈 정리에 의해 사후 확률은 다음과 같습니다.

    $$
    \Pr(Z_{im}^{(c)} = j \mid X, P, Q) = \frac{Q_{ij}\, \Pr(X_{im}^{(c)} \mid P_{jm}, Z_{im}^{(c)} = j)}{\sum_{k=1}^3 Q_{ik}\, \Pr(X_{im}^{(c)} \mid P_{km}, Z_{im}^{(c)} = k)}
    $$

    분모는 $j = 1, 2, 3$ 에 대해 분자를 모두 더한 값으로, 세 확률의 합을 $1$ 로 만들어 주는 정규화 역할을 합니다.

    2. **2단계: 조상 비율의 디리클레-다항 켤레 업데이트 ($Q_i \mid X, Z$)**: $Z$ 가 고정되면, $i$ 번째 사람의 유전자 사본들이 각 조상 $1, 2, 3$ 에 배정된 횟수를 $m_{i1}, m_{i2}, m_{i3}$ 라 할 수 있습니다. 이에 따른 다항 분포 우도는 $\prod_{j=1}^3 Q_{ij}^{m_{ij}}$ 이며, 디리클레 사전 밀도 $\mathrm{D}(\alpha, \alpha, \alpha)$ 는 $\prod_{j=1}^3 Q_{ij}^{\alpha - 1}$ 에 비례합니다. 두 식을 곱하면 지수끼리 더해집니다.

    $$
    p(Q_i \mid X, Z) \propto \left(\prod_{j=1}^3 Q_{ij}^{\alpha - 1}\right) \left(\prod_{j=1}^3 Q_{ij}^{m_{ij}}\right) = \prod_{j=1}^3 Q_{ij}^{(\alpha + m_{ij}) - 1}
    $$

    이는 정확히 모수가 $(\alpha + m_{i1}, \alpha + m_{i2}, \alpha + m_{i3})$ 인 디리클레 분포의 밀도 꼴입니다. 대립유전자 빈도 $P_{jm}$ 역시 $0$ 과 $1$ 의 개수 $n_{jm}^{(0)}, n_{jm}^{(1)}$ 만 세면 2차원 디리클레(즉, 베타 분포) $\mathrm{D}(\beta + n_{jm}^{(0)}, \beta + n_{jm}^{(1)})$ 로 똑같이 업데이트됩니다.

    직관적으로, 1단계에서는 현재 비율과 빈도를 보고 각 유전자 조각의 출처를 추측하고, 2단계에서는 그 출처별 개수를 단순히 세어 사전 매개변수($\alpha, \beta$)에 더해 주면 됩니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [9. 생존 분석과 EM 알고리즘](09-survival-em.md)

비지도 학습임에도 사후 평균 $\hat{Q}_i$ 를 삼각 좌표계에 찍으면 유럽인, 일본인, 아프리카인이 각 꼭짓점에 모이고, 아프리카계 미국인은 아프리카와 유럽 꼭짓점 사이에 분포합니다.
MCMC는 계산 가능성의 한계를 크게 넓혔지만, 보편적 레시피가 아니며 연쇄 표본 간의 높은 자기상관으로 수렴 속도가 느리고 버린 구간($B_0$)과 표본 수($B$) 선택 기준이 모호하다는 한계가 남습니다.

## 이 장의 요약

| 개념 | 핵심 수식 또는 알고리즘 | 특징과 한계 |
| --- | --- | --- |
| 객관적 사전 분포 | 평탄 사전 $g_{\mathrm{flat}}$, 제프리스 $I_\theta^{1/2}$ | 모든 관심 모수에 동시에 무정보적일 수 없습니다 |
| 켤레 사전 분포 | $n_+ = n_0 + n$, $\bar{x}_+ = \frac{n_0}{n_+}x_0 + \frac{n}{n_+}\bar{x}$ | 사후 분포가 해석적이며 $n_0$ 로 정보량을 조절합니다 |
| BIC | $\mathrm{BIC}(M) = \log f_{\hat{\theta}}(x) - \frac{p}{2}\log n$ | 베이즈 인자의 근사치로, $n$ 이 크면 작은 모형을 선호합니다 |
| 깁스 표집 | 완전 조건부 분포 $g_{(k)}(\theta_k \mid \theta_{(k)}, x)$ 순차 추출 | 고차원 문제를 1차원 추출로 분해합니다 |
| 메트로폴리스–헤이스팅스 | 수락 확률 $\min\big(\frac{p(j)q(j,i)}{p(i)q(i,j)}, 1\big)$ | 주변 밀도 $f(x)$ 계산 없이 사후 표본을 생성합니다 |

## 다음 장

이 장까지 전후(1950~1990년대) 통계 추론을 대표하는 주요 방법론을 모두 살펴보았습니다.
[다음 장](14-postwar-inference-summary.md)에서는 2부의 마지막 장으로서, 이 방법론들이 **베이즈–빈도주의–피셔 추론의 삼각형** 위에서 어디에 위치하며 전자 계산이 통계학의 지형을 어떻게 바꾸었는지 종합적으로 정리합니다.
