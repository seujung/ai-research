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
