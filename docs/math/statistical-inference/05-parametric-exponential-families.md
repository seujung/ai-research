---
title: 5. 모수 모형과 지수족
tags:
  - math
  - statistics
  - statistical-inference
  - exponential-families
  - multivariate-normal
---

# 5. 모수 모형과 지수족

빈도주의, 베이즈, 피셔 추론은 철학적 차이는 크지만 한 가지 공통된 방법론을 선호했습니다.
모수 $\theta$ 의 차원이 5, 10, 20 이하인 저차원 **모수 모형**(parametric model) $\mathcal{F} = \{f_\theta(x) : x \in \mathcal{X}, \theta \in \Omega\}$ 입니다.

그 이유는 **수학적 다루기 쉬움**(mathematical tractability) 때문입니다.
계산자와 느린 기계식 계산기밖에 없던 시절에는 수식으로 풀 수 있는 모형이 곧 계산 가능한 모형이었습니다.
전자 계산기가 보급된 뒤에도 고전 모수 모형, 특히 이들을 하나로 묶는 **지수족**(exponential families)은 일반화 선형 모형(8장)과 현대 통계 알고리즘의 핵심 부품으로 쓰입니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron, Trevor Hastie, *Computer Age Statistical Inference*, 5장 Parametric Models and Exponential Families (p. 53–72)
    - 대표 예시: 단변량 분포족 5종, 궤양 수술 분할표($L=4$, $n=45$), `gfr` 데이터($n=211$) 7-모수 지수족 적합

## 5.1 단변량 분포족

표본 공간 $\mathcal{X} \subset \mathbb{R}^1$ 위의 가장 대표적인 다섯 가지 단변량 모수 분포족은 다음과 같습니다.
자유도 $n$ 인 카이제곱 분포 $\chi_n^2$ 는 감마 분포 $\mathrm{Gam}(n/2, 1)$ 의 특수한 경우입니다.

| 분포 이름, 기호 | 밀도 함수 | 표본 공간 $\mathcal{X}$ | 모수 공간 $\Omega$ | 기댓값, 분산 |
| --- | --- | --- | --- | --- |
| 정규 $\mathrm{N}(\mu, \sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mathbb{R}^1$ | $\mu \in \mathbb{R}^1,\; \sigma^2 > 0$ | $\mu,\; \sigma^2$ |
| 포아송 $\mathrm{Poi}(\lambda)$ | $\frac{e^{-\lambda}\lambda^x}{x!}$ | $\{0, 1, 2, \dots\}$ | $\lambda > 0$ | $\lambda,\; \lambda$ |
| 이항 $\mathrm{Bi}(n, \pi)$ | $\binom{n}{x}\pi^x(1-\pi)^{n-x}$ | $\{0, 1, \dots, n\}$ | $0 < \pi < 1$ | $n\pi,\; n\pi(1-\pi)$ |
| 감마 $\mathrm{Gam}(\nu, \sigma)$ | $\frac{x^{\nu-1} e^{-x/\sigma}}{\sigma^\nu \Gamma(\nu)}$ | $x \ge 0$ | $\nu > 0,\; \sigma > 0$ | $\nu\sigma,\; \nu\sigma^2$ |
| 베타 $\mathrm{Be}(\nu_1, \nu_2)$ | $\frac{\Gamma(\nu_1+\nu_2)}{\Gamma(\nu_1)\Gamma(\nu_2)} x^{\nu_1-1}(1-x)^{\nu_2-1}$ | $0 \le x \le 1$ | $\nu_1 > 0,\; \nu_2 > 0$ | $\frac{\nu_1}{\nu_1+\nu_2},\; \frac{\nu_1\nu_2}{(\nu_1+\nu_2)^2(\nu_1+\nu_2+1)}$ |

이 분포족들은 서로 밀접하게 연결되어 있습니다.
독립인 감마 변수 $\mathrm{Gam}(\nu_1, \sigma)$ 와 $\mathrm{Gam}(\nu_2, \sigma)$ 의 비율 $\frac{\mathrm{Gam}(\nu_1, \sigma)}{\mathrm{Gam}(\nu_1, \sigma) + \mathrm{Gam}(\nu_2, \sigma)}$ 는 베타 분포 $\mathrm{Be}(\nu_1, \nu_2)$ 를 따릅니다.
또한 이항 분포 $\mathrm{Bi}(n, \pi)$ 는 $n$ 이 크고 $\pi$ 가 작을 때 포아송 분포 $\mathrm{Poi}(n\pi)$ 에 가까워집니다.
원서의 예시인 $n = 30, \pi = 0.2$ 에서는 두 분포 모두 평균이 $6$ 이고, 표준 편차는 각각 $2.19$(이항)와 $2.45$(포아송)로 이미 잘 근사됩니다.

## 5.2 다변량 정규 분포

다변량 표본 공간 $\mathcal{X} \subset \mathbb{R}^p$ ($p > 1$)에서 고전 통계학이 가장 깊이 연구한 모형은 **다변량 정규 분포**(multivariate normal distribution)입니다.
표준 정규 벡터 $\mathbf{z} = (z_1, \dots, z_p)'$ ($z_i \stackrel{\mathrm{iid}}{\sim} N(0, 1)$)에 벡터 $\boldsymbol{\mu}$ 와 가역 행렬 $T$ 로 선형 변환 $\mathbf{x} = \boldsymbol{\mu} + T\mathbf{z}$ 를 취하면, 공분산 행렬 $\Sigma = TT'$ 인 다변량 정규 분포 $\mathbf{x} \sim N_p(\boldsymbol{\mu}, \Sigma)$ 를 얻습니다.

$$
f_{\boldsymbol{\mu}, \Sigma}(\mathbf{x}) = \frac{(2\pi)^{-p/2}}{|\Sigma|^{1/2}} \exp\!\left( -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})'\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu}) \right)
$$

등고선 $(\mathbf{x} - \boldsymbol{\mu})'\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu}) = \text{상수}$ 는 $\mathbb{R}^p$ 에서 동심 타원체를 이룹니다.

### 분할과 조건부 분포

$\mathbf{x}$ 를 $\mathbf{x}_{(1)}$ ($p_1$ 차원)과 $\mathbf{x}_{(2)}$ ($p_2$ 차원)로 분할하고 $\boldsymbol{\mu}$ 와 $\Sigma$ 도 블록 분할하면, $\mathbf{x}_{(1)}$ 이 주어졌을 때 $\mathbf{x}_{(2)}$ 의 조건부 분포 역시 정규 분포입니다.

$$
\mathbf{x}_{(2)} \mid \mathbf{x}_{(1)} \sim N_{p_2}\!\left( \boldsymbol{\mu}_{(2)} + \Sigma_{21}\Sigma_{11}^{-1}(\mathbf{x}_{(1)} - \boldsymbol{\mu}_{(1)}),\; \Sigma_{22} - \Sigma_{21}\Sigma_{11}^{-1}\Sigma_{12} \right)
$$

$p_1 = p_2 = 1$ 이면 조건부 평균의 기울기 $\Sigma_{12}/\Sigma_{11}$ 은 선형 회귀 계수가 되고, 조건부 분산은 설명되지 않은 분산 $\Sigma_{22}(1 - R^2)$ 가 됩니다.

### 베이즈 정규-정규 켤레 모형

모수 자체가 정규 사전 분포 $\theta \sim N(M, A)$ 를 따르고 $x \mid \theta \sim N(\theta, \sigma^2)$ 일 때, 사후 분포는 다시 정규 분포가 됩니다.

$$
\theta \mid x \sim N\!\left( M + \frac{A}{A + \sigma^2}(x - M),\; \frac{A\sigma^2}{A + \sigma^2} \right)
$$

사후 기댓값 $\hat{\theta}_{\mathrm{Bayes}}$ 는 불편 추정량 $\hat{\theta} = x$ 를 사전 평균 $M$ 쪽으로 당기는 **축소 추정량**(shrinkage estimator)입니다.
예를 들어 $A = \sigma^2$ 이면 $\hat{\theta}_{\mathrm{Bayes}} = M + \frac{1}{2}(x - M)$ 로 절반만큼 축소되고 사후 분산도 $\sigma^2/2$ 로 절반이 됩니다.
$p$ 차원 버전($\boldsymbol{\theta} \sim N_p(\mathbf{M}, A)$, $\mathbf{x} \mid \boldsymbol{\theta} \sim N_p(\boldsymbol{\theta}, \Sigma)$)의 사후 분포도 같은 꼴입니다.

$$
\boldsymbol{\theta} \mid \mathbf{x} \sim N_p\!\left( \mathbf{M} + (A^{-1} + \Sigma^{-1})^{-1}\Sigma^{-1}(\mathbf{x} - \mathbf{M}),\; (A^{-1} + \Sigma^{-1})^{-1} \right)
$$

## 5.3 다모수 모형의 피셔 정보 하한

$p$ 차원 모수 벡터 $\boldsymbol{\theta} \in \mathbb{R}^p$ 를 갖는 매끄러운 밀도족 $f_{\boldsymbol{\theta}}(\mathbf{x})$ 에서 점수 벡터와 피셔 정보 행렬은 다음과 같습니다.

$$
\dot{l}_{\mathbf{x}}(\boldsymbol{\theta}) = \nabla \log f_{\boldsymbol{\theta}}(\mathbf{x}), \qquad \mathcal{I}_{\boldsymbol{\theta}} = E_{\boldsymbol{\theta}}\!\left[ \dot{l}_{\mathbf{x}}(\boldsymbol{\theta})\dot{l}_{\mathbf{x}}(\boldsymbol{\theta})' \right]
$$

대표본에서 MLE $\hat{\boldsymbol{\theta}}$ 는 점근적으로 다변량 정규 분포 $\hat{\boldsymbol{\theta}} \overset{\cdot}{\sim} N_p(\boldsymbol{\theta}, \mathcal{I}_{\boldsymbol{\theta}}^{-1})$ 를 따릅니다.

이제 첫 번째 좌표 $\theta_1$ 에만 관심이 있고 나머지 $\theta_{(2)} = (\theta_2, \dots, \theta_p)$ 가 **성가신 모수**(nuisance parameters)인 상황을 봅니다.
정보 행렬 $\mathcal{I}$ 를 분할해 역행렬의 $(1, 1)$ 성분을 구하면 다음과 같습니다.

$$
(\mathcal{I}^{-1})_{11} = \left( \mathcal{I}_{11} - \mathcal{I}_{1(2)}\mathcal{I}_{(22)}^{-1}\mathcal{I}_{(2)1} \right)^{-1} \ge \mathcal{I}_{11}^{-1}
$$

빼는 항이 음이 아니므로, 성가신 모수 $\theta_{(2)}$ 를 함께 추정해야 할 때 $\hat{\theta}_1$ 의 분산은 이를 미리 알았을 때의 분산 $\mathcal{I}_{11}^{-1}$ 보다 항상 크거나 같습니다($\mathcal{I}_{1(2)} = \mathbf{0}$ 인 경우 제외).
즉 MLE와 불편 추정량은 다른 모수의 존재 때문에 **"성가신 모수 세금"**(nuisance tax)을 치릅니다.
반면 경험 베이즈(6장)나 $L_1$ 정칙화 회귀(16장) 같은 편향 추정법은 오히려 다른 모수들의 정보를 빌려 목표 모수의 추정을 개선합니다.

## 5.4 다항 분포

범주가 $L$ 개인 이산 데이터를 다루는 모형이 **다항 분포**(multinomial distribution)입니다.
4장의 궤양 수술 데이터($n = 45$)는 4개 칸 $\mathbf{x} = (9, 12, 7, 17)'$ 을 갖는 $L = 4$ 다항 모형입니다.
각 범주의 확률 벡터가 $\boldsymbol{\pi} = (\pi_1, \dots, \pi_L)'$ 일 때 확률 함수는 다음과 같습니다.

$$
f_{\boldsymbol{\pi}}(\mathbf{x}) = \frac{n!}{x_1! x_2! \cdots x_L!} \prod_{l=1}^L \pi_l^{x_l}, \qquad \mathbf{x} \sim \mathrm{Mult}_L(n, \boldsymbol{\pi})
$$

모수 공간은 $L$-차원 단체(simplex) $\mathcal{S}_L = \{\boldsymbol{\pi} : \pi_l \ge 0,\; \sum_{l=1}^L \pi_l = 1\}$ 입니다.
평균 벡터는 $n\boldsymbol{\pi}$, 공분산 행렬은 $n(\mathrm{diag}(\boldsymbol{\pi}) - \boldsymbol{\pi}\boldsymbol{\pi}')$ 입니다.

다항 분포는 독립 포아송 분포 $S_l \stackrel{\mathrm{ind}}{\sim} \mathrm{Poi}(\lambda_l)$ 와도 연결됩니다.
총합 $S_+ = \sum_{l=1}^L S_l$ 이 주어지면 조건부 분포 $S \mid S_+$ 는 $\mathrm{Mult}_L(S_+, \boldsymbol{\lambda}/\lambda_+)$ 가 됩니다.
또한 다항 분포는 $L$ 개 이산 점 위의 모든 확률 분포를 포함하므로, 10장의 비모수 부트스트랩에서 **비모수 추론**의 수학적 틀로 쓰입니다.

## 5.5 지수족

고전 통계학의 정규, 포아송, 이항, 감마, 베타, 다항 분포는 모두 **지수족**(exponential families)이라는 하나의 일반 구조에 속합니다.

포아송 분포를 예로 들면, 기준 분포 $f_{\lambda_0}(x)$ 에 지수 요인 $e^{\alpha x}$ 를 곱해 기울인(tilting) 뒤 정규화하여 모든 포아송 분포를 만들 수 있습니다.

$$
f_\lambda(x) = e^{\alpha x - \psi(\alpha)} f_{\lambda_0}(x), \qquad \alpha = \log(\lambda / \lambda_0), \qquad \psi(\alpha) = \lambda_0(e^\alpha - 1)
$$

일반적인 $p$-모수 지수족의 밀도 함수는 다음과 같습니다.

$$
f_\alpha(x) = e^{\alpha' y - \psi(\alpha)} f_0(x), \qquad \alpha \in \mathcal{A} \subset \mathbb{R}^p
$$

- $\alpha$: **정준(자연) 모수**(canonical/natural parameter) 벡터입니다. 자연 모수 공간 $\mathcal{A}$ 는 볼록 집합입니다.
- $y = t(x)$: $p$-차원 **충분 통계량**(sufficient statistic) 벡터입니다.
- $\psi(\alpha)$: **누적 생성 함수**(cumulant generating function, CGF)이자 로그 정규화 상수로, $e^{\psi(\alpha)} = \int_{\mathcal{X}} e^{\alpha' y} f_0(x)\, dx$ 를 만족합니다.

피트먼-다르무아-쿠프만스(Pitman–Darmois–Koopmans) 정리에 따르면, i.i.d. 표본 크기 $n$ 이 아무리 커져도 모든 추론 정보를 고정된 $p$ 차원 충분 통계량 $\bar{y} = \frac{1}{n}\sum_{i=1}^n y_i$ 로 압축할 수 있는 분포족은 오직 지수족뿐입니다.

### 누적 생성 함수의 미분과 MLE

$\psi(\alpha)$ 를 $\alpha$ 로 미분하면 $y$ 의 적률을 바로 얻습니다.

$$
\dot{\psi}(\alpha) = E_\alpha\{y\} = \beta, \qquad \ddot{\psi}(\alpha) = \mathrm{cov}_\alpha(y) = V_\alpha, \qquad \frac{d\beta}{d\alpha} = V_\alpha
$$

여기서 $\beta = E_\alpha\{y\}$ 는 **기댓값 모수**(expectation parameter)입니다.
지수족의 로그 우도 기울기 $\nabla_\alpha (\alpha' y - \psi(\alpha)) = y - E_\alpha\{y\}$ 를 $0$ 으로 놓으면, 기댓값 모수의 MLE는 단순히 $\hat{\beta} = y$ (반복 표본에서는 $\bar{y}$)가 됩니다.
자연 모수의 MLE는 역변환 $\hat{\alpha} = \dot{\psi}^{-1}(y)$ 로 구하며, 일반 지수족에서는 수치 최적화로 계산합니다.

<figure markdown>
![5장 다항 단체 S_3와 지수족의 정준 구조](images/ch05-simplex-exp-family.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 다항 단체 $S_3$ 와 지수족의 정준 구조</span>

왼쪽은 3-범주 다항 분포의 모수 공간인 정삼각형 단체 $S_3$ 와 중심 $(1/3, 1/3, 1/3)$ 을 나타냅니다. 오른쪽은 정준 모수 $\alpha$, 누적 생성 함수 $\psi(\alpha)$, 1차 미분 $\beta = E[y]$, 2차 미분 $V_\alpha = \mathrm{Var}(y)$ 의 연결 구조를 보여 줍니다.
</figcaption>
</figure>

현대 컴퓨터 환경에서는 고전 분포처럼 $\psi(\alpha)$ 가 닫힌 식으로 나오지 않아도 지수족을 자유롭게 설계합니다.
예를 들어 4장에서 정규와 감마 모형이 잘 맞지 않았던 `gfr` 데이터($n=211$)에 충분 통계량 $y(x) = (x, x^2, \dots, x^7)'$ 인 **7-모수 지수족**을 적합하면 히스토그램의 미세한 굴곡까지 정밀하게 따라갑니다.
또한 고정된 노드 $N$ 개 위의 랜덤 그래프에서 간선 수 $E$ 와 삼각형 수 $T$ 를 충분 통계량 $y = (E, T)$ 로 두는 2-모수 지수족 모형도 널리 쓰입니다.

## 이 장의 요약

| 개념 | 핵심 내용 |
| --- | --- |
| 단변량 모형 5종 | 정규, 포아송, 이항, 감마, 베타 분포족과 이들 사이의 극한·변환 관계입니다. |
| 다변량 정규 분포 | 조건부 분포도 정규이며, 정규 사전 분포와 결합하면 축소 추정량을 주는 켤레 구조를 가집니다. |
| 성가신 모수 세금 | 미지의 성가신 모수가 있으면 관심 모수 MLE의 점근 분산 $(\mathcal{I}^{-1})_{11}$ 이 $\mathcal{I}_{11}^{-1}$ 이상으로 커집니다. |
| 다항 분포 | 단체 $\mathcal{S}_L$ 위에서 정의되며, 이산 표본 공간의 비모수 추론(부트스트랩) 토대가 됩니다. |
| 지수족 | $f_\alpha(x) = e^{\alpha' y - \psi(\alpha)} f_0(x)$, 고정 차원 충분 통계량을 갖는 유일한 분포족이며 $\dot{\psi}(\alpha) = E_\alpha[y]$, $\ddot{\psi}(\alpha) = \mathrm{cov}_\alpha(y)$ 가 성립합니다. |

## 다음 장

여기까지 1부의 고전적 통계 추론(1–5장)을 마쳤습니다.
이어지는 2부(6장 경험 베이즈)부터는 1950년대 이후 컴퓨터 시대가 열리면서 등장한 새로운 추론 방법론을 다룹니다.
먼저 6장에서는 여러 유사 문제의 간접 증거를 결합해 추정 성능을 높이는 로빈스(Robbins)의 경험 베이즈 공식을 살펴봅니다.
