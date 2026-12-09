---
title: 7. 제임스–스타인 추정과 리지 회귀 (James–Stein Estimation and Ridge Regression)
tags:
  - math
  - statistics
  - statistical-inference
  - james-stein
  - ridge-regression
---

# 7. 제임스–스타인 추정과 리지 회귀

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 7 (p. 91–107)
    - 핵심 주제: 제임스–스타인(James–Stein) 추정량, 비허용성(inadmissibility), 수축(shrinkage), 리지 회귀(ridge regression), 제한 평행이동 추정량

1956년 찰스 스타인(Charles Stein)은 3개 이상의 평균을 동시에 추정할 때 표본평균(최대우도추정량)보다 총 제곱오차가 항상 작은 추정량이 존재함을 증명했습니다. 1961년 윌리엄 제임스(William James)와 스타인이 구체적 공식을 제시한 이후, 이 수축 원리는 경험적 베이즈와 다중회귀의 리지 정규화로 이어졌습니다.

<figure markdown>
![7장: 제임스–스타인 추정량과 수축 효과](images/ch07-james-stein-shrinkage.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 제임스–스타인 추정량의 수축 효과(야구 18명 타율 예시).</span>

개별 최대우도추정량(MLE)이 전체 평균 $\bar{z}$ 쪽으로 일정 비율만큼 수축하여 제임스–스타인 추정량(JS)이 됩니다. $N \ge 4$일 때 전체 제곱오차 위험에서 MLE는 비허용적입니다.
</figcaption>
</figure>

---

## 7.1 제임스–스타인 추정량 (The James–Stein Estimator)

$N$개의 모수 $\mu_i$가 공통의 정규 사전분포를 따르고 관측치 $x_i$가 단위 분산으로 생성되는 정규 베이즈 모형을 둡니다.

$$
\mu_i \sim \mathcal{N}(M, A), \qquad x_i \mid \mu_i \sim \mathcal{N}(\mu_i, 1) \qquad (i = 1, \dots, N)
$$

베이즈 정리에 따른 사후분포는 $\mu_i \mid x_i \sim \mathcal{N}(M + B(x_i - M), B)$이며, 여기서 수축 계수는 $B = A / (A + 1)$입니다. 총 제곱오차 위험 $E\{\|\hat{\boldsymbol{\mu}} - \boldsymbol{\mu}\|^2\}$을 비교하면 최대우도추정량 $\hat{\boldsymbol{\mu}}^{\text{MLE}} = \boldsymbol{x}$의 위험은 $N$이지만, 베이즈 추정량의 위험은 $NB$로 줄어듭니다.

??? note "수식 배경과 전개: 정규 베이즈 수축 공식과 총 제곱오차 위험 비교"

    - **기호와 배경**: $\mu_i$ 는 $i$ 번째 대상의 참 평균, $x_i$ 는 관측값, $\mathcal{N}(m, v)$ 는 평균 $m$·분산 $v$ 인 정규분포입니다. 표기 $x_i \mid \mu_i$ 는 "$\mu_i$ 가 주어졌을 때 $x_i$ 의 조건부 분포"를 뜻합니다. 굵은 글씨 $\boldsymbol{\mu} = (\mu_1, \dots, \mu_N)$ 와 $\hat{\boldsymbol{\mu}}$ 는 $N$ 개 값을 묶은 벡터이며, $\|\hat{\boldsymbol{\mu}} - \boldsymbol{\mu}\|^2 = \sum_{i=1}^N (\hat{\mu}_i - \mu_i)^2$ 는 모든 성분 오차의 제곱합(유클리드 노름의 제곱)입니다. $E\{\cdot\}$ 는 기댓값(평균) 연산자입니다. 이 유도는 "왜 사후평균이 관측치 $x_i$ 를 전체 평균 $M$ 쪽으로 당기는지"와 "오차 위험이 왜 $N$ 에서 $NB$ 로 줄어드는지"를 확인하기 위해 필요합니다.

    - **단계별 전개**:

    1. **사후밀도의 지수부 정리**: 베이즈 정리 $p(\mu_i \mid x_i) \propto p(x_i \mid \mu_i)\,p(\mu_i)$ 에 두 정규분포의 지수 부분을 대입합니다($\propto$ 는 비례 기호).

    $$
    \log p(\mu_i \mid x_i) = -\frac{(x_i - \mu_i)^2}{2} - \frac{(\mu_i - M)^2}{2A} + \text{상수}
    $$

    2. **$\mu_i$ 에 대한 완전제곱식 묶기**: $\mu_i^2$ 항과 $\mu_i$ 항을 모읍니다.

    $$
    -\frac{1}{2}\left[\left(1 + \frac{1}{A}\right)\mu_i^2 - 2\left(x_i + \frac{M}{A}\right)\mu_i\right] + \text{상수}
    $$

    여기서 $\mu_i^2$ 계수의 역수인 사후분산은 $\left(1 + \frac{1}{A}\right)^{-1} = \frac{A}{A + 1} = B$ 가 됩니다.

    3. **사후평균 구하기**: $\mu_i$ 의 일차항 계수 $\left(x_i + \frac{M}{A}\right)$ 에 사후분산 $B = \frac{A}{A+1}$ 를 곱하면 사후평균을 얻습니다.

    $$
    E\{\mu_i \mid x_i\} = \frac{A}{A + 1}\left(x_i + \frac{M}{A}\right) = \frac{A}{A + 1}x_i + \frac{1}{A + 1}M = M + B(x_i - M)
    $$

    4. **총 제곱오차 위험 비교**: MLE $\hat{\mu}_i^{\text{MLE}} = x_i$ 는 오차 $x_i - \mu_i \sim \mathcal{N}(0, 1)$ 이므로 $E\{(x_i - \mu_i)^2\} = 1$ 이고, $N$ 개를 합하면 $E\{\|\hat{\boldsymbol{\mu}}^{\text{MLE}} - \boldsymbol{\mu}\|^2\} = \sum_{i=1}^N 1 = N$ 입니다. 반면 베이즈 추정량 $\hat{\mu}_i^{\text{Bayes}} = E\{\mu_i \mid x_i\}$ 은 조건부 분산 정의상 $E\{(\hat{\mu}_i^{\text{Bayes}} - \mu_i)^2 \mid x_i\} = \mathrm{Var}(\mu_i \mid x_i) = B$ 이므로, 바깥 기댓값을 취해 $N$ 개를 합하면 위험이 $NB$ 로 줄어듭니다.

    5. **한 줄 직관**: 관측 오차(분산 $1$)가 섞인 개별 수치 $x_i$ 를 사전분포의 중심 $M$ 쪽으로 $1 - B = \frac{1}{A+1}$ 비율만큼 당겨 주면, 조금의 편향을 감수하는 대신 분산을 크게 줄여 전체 오차 제곱합이 $B$ 배로 작아집니다.

    - **관련 기초 문서**: [3. 베이즈 추론](03-bayesian-inference.md), [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [확률론](../probability/index.md)

사전분포의 모수 $(M, A)$를 모를 때는 주변분포 $x_i \sim \mathcal{N}(M, A + 1)$에서 이를 추정합니다. 표본평균 $\hat{M} = \bar{x}$를 쓰고, 제곱합 $S = \sum_{i=1}^N (x_i - \bar{x})^2 \sim (A + 1)\chi^2_{N-1}$의 성질을 이용하면 $N > 3$일 때 $B$의 비편향 추정량 $\hat{B} = 1 - (N - 3) / S$를 얻습니다. 이를 결합한 식이 **제임스–스타인 추정량**입니다.

$$
\hat{\mu}_i^{\text{JS}} = \bar{x} + \left(1 - \frac{N - 3}{S}\right)(x_i - \bar{x}), \qquad S = \sum_{i=1}^N (x_i - \bar{x})^2
$$

정규 베이즈 모형 아래서 제임스–스타인 추정량의 총 제곱오차 위험은 다음과 같습니다.

$$
E\left\{\|\hat{\boldsymbol{\mu}}^{\text{JS}} - \boldsymbol{\mu}\|^2\right\} = NB + 3(1 - B)
$$

??? note "수식 배경과 전개: 제임스–스타인 추정량의 수축 계수 추정과 위험 공식 유도"

    - **기호와 배경**: $\sum_{i=1}^N$ 은 $i=1$ 부터 $N$ 까지 모두 더한다는 뜻이고, $\bar{x} = \frac{1}{N}\sum_{i=1}^N x_i$ 는 표본평균입니다. $S = \sum_{i=1}^N (x_i - \bar{x})^2$ 는 관측치들이 평균에서 흩어진 정도를 잰 제곱합이며, $\chi^2_{N-1}$ 은 자유도가 $N-1$ 인 카이제곱 분포(표준정규변수 $N-1$ 개를 제곱해 더한 분포)입니다. $\hat{B}$ 처럼 모자($\hat{\cdot}$)가 붙은 기호는 데이터로 추정한 값입니다. 사전 모수 $M, A$ 를 모를 때 왜 $(N-3)/S$ 를 쓰면 비편향 추정이 되는지, 그리고 미지의 모수를 추정하는 대가가 왜 정확히 $3(1-B)$ 로 나타나는지 유도합니다.

    - **단계별 전개**:

    1. **$\hat{B}$ 의 비편향성 확인**: $x_i = \mu_i + \epsilon_i$ ($\mu_i \sim \mathcal{N}(M, A)$, $\epsilon_i \sim \mathcal{N}(0,1)$ 독립)이므로 주변분포는 $x_i \sim \mathcal{N}(M, A+1)$ 입니다. 따라서 표준화된 제곱합 $S / (A+1)$ 은 자유도 $\nu = N-1$ 인 카이제곱 분포 $\chi^2_{N-1}$ 을 따릅니다. 자유도 $\nu > 2$ 인 카이제곱 분포의 역수 기댓값 공식 $E\{1/\chi^2_\nu\} = \frac{1}{\nu - 2}$ 를 적용하면($N - 1 > 2$, 즉 $N > 3$ 필요):

    $$
    E\left\{\frac{N - 3}{S}\right\} = \frac{N - 3}{A + 1}\,E\left\{\frac{1}{\chi^2_{N-1}}\right\} = \frac{N - 3}{A + 1} \cdot \frac{1}{(N - 1) - 2} = \frac{1}{A + 1} = 1 - B
    $$

    따라서 $E\{\hat{B}\} = E\left\{1 - \frac{N - 3}{S}\right\} = 1 - (1 - B) = B$ 로 불편추정량입니다.

    2. **제임스–스타인 추정량과 베이즈 추정량의 차이 분해**: $\hat{\mu}_i^{\text{JS}} = \bar{x} + \hat{B}(x_i - \bar{x})$ 와 $\hat{\mu}_i^{\text{Bayes}} = M + B(x_i - M) = M + B(\bar{x} - M) + B(x_i - \bar{x})$ 의 차이를 구합니다.

    $$
    \hat{\mu}_i^{\text{JS}} - \hat{\mu}_i^{\text{Bayes}} = (1 - B)(\bar{x} - M) + (\hat{B} - B)(x_i - \bar{x})
    $$

    3. **오차 제곱합의 직교 분해**: $\sum_{i=1}^N (x_i - \bar{x}) = 0$ 이므로 두 항의 교차곱은 합하면 $0$ 이 됩니다. 또한 조건부 기댓값 성질에 의해 $\hat{\boldsymbol{\mu}}^{\text{JS}} - \hat{\boldsymbol{\mu}}^{\text{Bayes}}$ 와 $\hat{\boldsymbol{\mu}}^{\text{Bayes}} - \boldsymbol{\mu}$ 의 내적 기댓값도 $0$ 입니다.

    $$
    E\left\{\|\hat{\boldsymbol{\mu}}^{\text{JS}} - \boldsymbol{\mu}\|^2\right\} = \underbrace{E\left\{\|\hat{\boldsymbol{\mu}}^{\text{Bayes}} - \boldsymbol{\mu}\|^2\right\}}_{NB} + N(1 - B)^2 E\left\{(\bar{x} - M)^2\right\} + E\left\{(\hat{B} - B)^2 S\right\}
    $$

    4. **추가 위험 두 항의 계산**: $\bar{x} \sim \mathcal{N}(M, \frac{A+1}{N})$ 이고 $A + 1 = \frac{1}{1 - B}$ 이므로 첫 번째 추가 항은 $N(1-B)^2 \cdot \frac{1}{N(1-B)} = 1 - B$ 입니다. 두 번째 추가 항은 $\hat{B} - B = (1 - B) - \frac{N-3}{S}$ 를 제곱하고 $E\{S\} = \frac{N-1}{1-B}$, $E\{1/S\} = \frac{1-B}{N-3}$ 을 대입해 정리합니다.

    $$
    E\left\{(\hat{B} - B)^2 S\right\} = (1 - B)^2 E\{S\} - 2(1 - B)(N - 3) + (N - 3)^2 E\left\{\frac{1}{S}\right\} = (1 - B)[(N - 1) - 2(N - 3) + (N - 3)] = 2(1 - B)
    $$

    따라서 총 위험은 $NB + (1 - B) + 2(1 - B) = NB + 3(1 - B)$ 가 됩니다.

    5. **한 줄 직관**: 모수 $M$ 을 $\bar{x}$ 로 추정하느라 $1(1-B)$, 모수 $B$ 를 $\hat{B}$ 로 추정하느라 $2(1-B)$ 만큼의 비용이 들지만, $N \ge 4$ 이면 $NB + 3(1-B) < N$ 이 되어 여전히 MLE보다 유리합니다.

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [확률론](../probability/index.md)

예를 들어 $N = 20, A = 1$($B = 0.5$)이면 MLE 위험은 $20$, 베이즈 위험은 $10$, 제임스–스타인 위험은 $11.5$가 됩니다. **제임스–스타인 정리**에 따르면 사전분포 가정이 없더라도 $x_i \mid \mu_i \sim \mathcal{N}(\mu_i, 1)$이 독립이고 $N \ge 4$이면, *모든* $\boldsymbol{\mu} \in \mathbb{R}^N$에 대해 다음 부등식이 성립합니다.

$$
E\left\{\|\hat{\boldsymbol{\mu}}^{\text{JS}} - \boldsymbol{\mu}\|^2\right\} < N = E\left\{\|\hat{\boldsymbol{\mu}}^{\text{MLE}} - \boldsymbol{\mu}\|^2\right\}
$$

즉, $4$차원 이상에서 표본평균 벡터는 총 제곱오차 기준으로 **비허용적(inadmissible)** 추정량입니다.

---

## 7.2 야구 선수 타율 사례 (The Baseball Players)

1970년 메이저리그 야구 선수 $N = 18$명의 초반 $n = 90$타수 타율 $p_i$(`MLE`, 전체 평균 $\bar{p} = 0.254$)로 남은 시즌(약 $370$타수)의 실제 타율 $P_i$(`TRUTH`)를 예측하는 사례입니다. 이항분포 $p_i \sim \mathrm{Bi}(90, P_i)/90$을 분산 $\sigma_0^2 = \bar{p}(1-\bar{p})/90$으로 정규근사하거나, 분산 안정화 역사인(arcsine) 변환을 적용합니다.

$$
x_i = 2(n + 0.5)^{1/2}\sin^{-1}\left[\left(\frac{n p_i + 0.375}{n + 0.75}\right)^{1/2}\right] \;\dot{\sim}\; \mathcal{N}(\mu_i, 1)
$$

??? note "수식 배경과 전개: 이항 비율의 분산 안정화 역사인(arcsine) 변환 유도"

    - **기호와 배경**: $n$ 은 타수(시행 횟수), $p_i$ 는 관측 타율(성공 비율), $P_i$ 는 참 타율입니다. $\sin^{-1}$ 은 사인($\sin$) 함수의 역함수인 아크사인($\arcsin$)을 뜻하며, $u^{1/2}$ 는 제곱근 $\sqrt{u}$ 입니다. 기호 $\dot{\sim}$ 은 "표본이 클 때 근사적으로 해당 분포를 따른다"는 뜻입니다. 제임스–스타인 공식은 모든 관측치의 분산이 $1$ 로 같을 때 성립하는데, 이항 비율 $p_i$ 는 참값 $P_i$ 에 따라 분산 $P_i(1-P_i)/n$ 이 달라지므로 이를 상수 $1$ 로 고르게 만드는 변환이 필요합니다.

    - **단계별 전개**:

    1. **델타 방법(Delta method)으로 변환 후 분산 근사**: 비율 $p_i$ 의 평균은 $P_i$, 분산은 $\mathrm{Var}(p_i) = \frac{P_i(1 - P_i)}{n}$ 입니다. 매끄러운 함수 $g(p_i)$ 를 $P_i$ 주변에서 1차 테일러 근사하면 $g(p_i) \approx g(P_i) + g'(P_i)(p_i - P_i)$ 가 되므로 분산은 다음과 같이 근사됩니다.

    $$
    \mathrm{Var}(g(p_i)) \approx [g'(P_i)]^2 \,\mathrm{Var}(p_i) = [g'(P_i)]^2 \frac{P_i(1 - P_i)}{n}
    $$

    2. **분산을 $1$ 로 만드는 미분방정식**: 우변이 $P_i$ 에 무관하게 $1$ 이 되려면 도함수 $g'(P)$ 가 다음 식을 만족해야 합니다.

    $$
    g'(P) = \sqrt{\frac{n}{P(1 - P)}}
    $$

    3. **치환적분으로 $g(P)$ 구하기**: $u = \sqrt{P}$ 로 치환하면 $P = u^2$, $dP = 2u\,du$ 이므로 적분이 간단해집니다.

    $$
    g(P) = \sqrt{n} \int \frac{1}{\sqrt{P(1 - P)}}\,dP = \sqrt{n} \int \frac{2u}{u\sqrt{1 - u^2}}\,du = 2\sqrt{n} \int \frac{du}{\sqrt{1 - u^2}} = 2\sqrt{n}\sin^{-1}\!\left(\sqrt{P}\right)
    $$

    4. **소표본 연속성 보정(Anscombe 변환)**: $n$ 이 유한할 때 정규근사와 분산 일정성을 더 정교하게 맞추기 위해 $n \to n + 0.5$, $p_i \to \frac{n p_i + 0.375}{n + 0.75}$ 를 대입하면 본문의 식 $x_i$ 를 얻습니다.

    5. **한 줄 직관**: 확률이 $0$ 이나 $1$ 근처로 갈수록 원래 이항 분산이 작아지고 $0.5$ 근처에서 커지는데, 역사인 함수가 양 끝을 늘려 주면서 모든 타율 구간에서 관측 분산이 똑같이 $1$ 이 되도록 평탄화합니다.

    - **관련 기초 문서**: [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [확률론](../probability/index.md)

변환된 값에 제임스–스타인 추정량을 적용하면 수축 계수 $\hat{B} = 0.34$를 얻습니다. 예측 결과를 남은 시즌 실제 타율과 비교한 총 제곱예측오차는 다음과 같습니다.

- 최대우도추정량(MLE): $0.0425$
- 전체 평균 예측($\hat{\mu}_i^{\text{NULL}} = \bar{x}$): $0.0266$
- 제임스–스타인 추정량(JS): $0.0218$

제임스–스타인 추정량은 MLE에 비해 총 제곱예측오차를 약 절반으로 줄였습니다. 수축이 작동하는 이유는 MLE가 실제 모수보다 과분산되어 있기 때문입니다. $E\{\sum x_i^2\} = N(A + 1)$은 실제 $E\{\sum \mu_i^2\} = NA$보다 큽니다. 반면 베이즈 및 JS 추정량은 $E\{\sum (\hat{\mu}_i^{\text{Bayes}})^2\} = NA \cdot \frac{A}{A+1}$로 의도적인 <strong>과수축(overshrinkage)</strong>을 수행하여 제곱오차를 최소화합니다.

---

## 7.3 리지 회귀 (Ridge Regression)

선형 회귀 모형 $\boldsymbol{y} = \boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$($\boldsymbol{\epsilon} \sim (\boldsymbol{0}, \sigma^2 \boldsymbol{I})$)에서 예측변수 행렬 $\boldsymbol{X}$를 표준화($S_{ii} = (\boldsymbol{X}'\boldsymbol{X})_{ii} = 1$, $\bar{y} = 0$)하면 최소제곱 추정량은 $\hat{\boldsymbol{\beta}} = \boldsymbol{S}^{-1}\boldsymbol{X}'\boldsymbol{y} \sim (\boldsymbol{\beta}, \sigma^2\boldsymbol{S}^{-1})$입니다. 공선성이 심하면 $\boldsymbol{S} = \boldsymbol{X}'\boldsymbol{X}$의 고윳값이 작아져 $\hat{\boldsymbol{\beta}}$의 분산이 폭증합니다.

호얼과 케너드(Hoerl & Kennard 1970)가 제안한 **리지 회귀(ridge regression)** 추정량은 대각선에 벌점 상수 $\lambda \ge 0$을 더하여 행렬 역연산을 안정화합니다.

$$
\hat{\boldsymbol{\beta}}(\lambda) = (\boldsymbol{S} + \lambda \boldsymbol{I})^{-1}\boldsymbol{X}'\boldsymbol{y} = (\boldsymbol{S} + \lambda \boldsymbol{I})^{-1}\boldsymbol{S}\hat{\boldsymbol{\beta}}
$$

이 추정량은 $\ell_2$ 벌점 최소제곱 문제의 해와 같으며, 가우시안 사전분포 $\boldsymbol{\beta} \sim \mathcal{N}_p(\boldsymbol{0}, (\sigma^2/\lambda)\boldsymbol{I})$ 아래서의 최대사후확률(MAP) 추정치와도 같습니다. 라쏘(Lasso)는 여기서 $\ell_2$ 벌점 $\|\boldsymbol{\beta}\|^2$ 대신 $\ell_1$ 벌점 $\|\boldsymbol{\beta}\|_1$을 사용합니다.

$$
\hat{\boldsymbol{\beta}}(\lambda) = \arg\min_{\boldsymbol{\beta}} \left\{ \|\boldsymbol{y} - \boldsymbol{X}\boldsymbol{\beta}\|^2 + \lambda \|\boldsymbol{\beta}\|^2 \right\}
$$

??? note "수식 배경과 전개: 리지 회귀의 미분 해와 가우시안 MAP 동치성 유도"

    - **기호와 배경**: $\boldsymbol{y}$ 는 $n$ 차원 반응값 벡터, $\boldsymbol{X}$ 는 $n \times p$ 예측변수 행렬, $\boldsymbol{\beta}$ 는 구하려는 $p$ 차원 회귀계수 벡터입니다. 위첨자 $'$ (예: $\boldsymbol{X}'$)는 행과 열을 바꾼 전치행렬($\boldsymbol{X}^\top$)을 뜻하며, $\boldsymbol{S} = \boldsymbol{X}'\boldsymbol{X}$ 는 $p \times p$ 공분산 형태 행렬, $\boldsymbol{I}$ 는 대각선만 $1$ 이고 나머지는 $0$ 인 단위행렬입니다. $\|\boldsymbol{v}\|^2 = \boldsymbol{v}'\boldsymbol{v} = \sum_j v_j^2$ 는 벡터 길이의 제곱이고, $\arg\min_{\boldsymbol{\beta}}$ 는 중괄호 안의 값을 최소로 만드는 $\boldsymbol{\beta}$ 를 찾으라는 기호입니다. $\lambda \ge 0$ 은 계수 크기에 매기는 벌점 강도(정규화 상수)입니다. 공선성이 있을 때 왜 대각선에 $\lambda$ 를 더하면 해가 안정되는지, 그리고 왜 베이즈 사후최빈값(MAP)과 같은지 유도합니다.

    - **단계별 전개**:

    1. **목적함수 전개**: $L(\boldsymbol{\beta}) = \|\boldsymbol{y} - \boldsymbol{X}\boldsymbol{\beta}\|^2 + \lambda\|\boldsymbol{\beta}\|^2$ 를 행렬 곱으로 풀어씁니다. $\boldsymbol{y}'\boldsymbol{X}\boldsymbol{\beta}$ 와 $\boldsymbol{\beta}'\boldsymbol{X}'\boldsymbol{y}$ 는 같은 스칼라 값이므로 하나로 합쳐집니다.

    $$
    L(\boldsymbol{\beta}) = (\boldsymbol{y} - \boldsymbol{X}\boldsymbol{\beta})'(\boldsymbol{y} - \boldsymbol{X}\boldsymbol{\beta}) + \lambda\boldsymbol{\beta}'\boldsymbol{\beta} = \boldsymbol{y}'\boldsymbol{y} - 2\boldsymbol{y}'\boldsymbol{X}\boldsymbol{\beta} + \boldsymbol{\beta}'(\boldsymbol{X}'\boldsymbol{X} + \lambda\boldsymbol{I})\boldsymbol{\beta}
    $$

    2. **벡터 미분(그래디언트 $\nabla_{\boldsymbol{\beta}}$)으로 최솟값 찾기**: $\nabla_{\boldsymbol{\beta}}(\boldsymbol{a}'\boldsymbol{\beta}) = \boldsymbol{a}$ 와 대칭행렬 $\boldsymbol{A}$ 에 대한 $\nabla_{\boldsymbol{\beta}}(\boldsymbol{\beta}'\boldsymbol{A}\boldsymbol{\beta}) = 2\boldsymbol{A}\boldsymbol{\beta}$ 공식으로 미분한 뒤 $0$ 으로 둡니다.

    $$
    \nabla_{\boldsymbol{\beta}} L(\boldsymbol{\beta}) = -2\boldsymbol{X}'\boldsymbol{y} + 2(\boldsymbol{S} + \lambda\boldsymbol{I})\boldsymbol{\beta} = \boldsymbol{0} \implies (\boldsymbol{S} + \lambda\boldsymbol{I})\boldsymbol{\beta} = \boldsymbol{X}'\boldsymbol{y}
    $$

    3. **역행렬의 존재성과 최소제곱해와의 관계**: $\boldsymbol{S} = \boldsymbol{X}'\boldsymbol{X}$ 의 고윳값이 $d_j \ge 0$ 일 때 $\boldsymbol{S} + \lambda\boldsymbol{I}$ 의 고윳값은 $d_j + \lambda > 0$ ($\lambda > 0$)이므로 역행렬이 항상 존재합니다. 양변에 $(\boldsymbol{S} + \lambda\boldsymbol{I})^{-1}$ 을 곱하고 $\boldsymbol{X}'\boldsymbol{y} = \boldsymbol{S}\hat{\boldsymbol{\beta}}$ 를 대입하면 본문 공식을 얻습니다.

    $$
    \hat{\boldsymbol{\beta}}(\lambda) = (\boldsymbol{S} + \lambda\boldsymbol{I})^{-1}\boldsymbol{X}'\boldsymbol{y} = (\boldsymbol{S} + \lambda\boldsymbol{I})^{-1}\boldsymbol{S}\hat{\boldsymbol{\beta}}
    $$

    4. **베이즈 MAP 추정과의 동치성**: $\boldsymbol{y} \mid \boldsymbol{\beta} \sim \mathcal{N}_n(\boldsymbol{X}\boldsymbol{\beta}, \sigma^2\boldsymbol{I})$ 와 사전분포 $\boldsymbol{\beta} \sim \mathcal{N}_p(\boldsymbol{0}, (\sigma^2/\lambda)\boldsymbol{I})$ 를 두면, 음의 로그 사후확률 $-\log p(\boldsymbol{\beta} \mid \boldsymbol{y})$ 는 다음과 같습니다.

    $$
    -\log p(\boldsymbol{\beta} \mid \boldsymbol{y}) = \frac{1}{2\sigma^2}\|\boldsymbol{y} - \boldsymbol{X}\boldsymbol{\beta}\|^2 + \frac{1}{2(\sigma^2/\lambda)}\|\boldsymbol{\beta}\|^2 + \text{상수} = \frac{1}{2\sigma^2}\left(\|\boldsymbol{y} - \boldsymbol{X}\boldsymbol{\beta}\|^2 + \lambda\|\boldsymbol{\beta}\|^2\right) + \text{상수}
    $$

    양의 상수 $2\sigma^2$ 를 곱해도 최솟값 위치 $\arg\min_{\boldsymbol{\beta}}$ 는 같으므로, 리지 회귀는 가우시안 사전분포 아래의 최대사후확률(MAP) 추정치와 정확히 일치합니다.

    5. **한 줄 직관**: 변수들이 겹쳐 $\boldsymbol{S}$ 의 일부 고윳값 $d_j$ 가 $0$ 에 가까워져도, 분모에 $\lambda$ 를 더하면 $\frac{d_j}{d_j + \lambda}$ 비율로 불안정한 방향의 계수를 강하게 $0$ 쪽으로 수축시켜 폭주를 막아 줍니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

당뇨병 진행도 데이터($n = 442$명, $p = 10$개 예측변수, $\hat{\sigma} = 54.1$)에서 최소제곱 추정량은 변수 간 강한 상관관계 때문에 불안정합니다. $\lambda = 0.1$로 리지 회귀를 적용하면 회귀계수와 표준편차가 크게 안정됩니다.

| 변수 | 최소제곱 $\hat{\beta}_j$ ($\lambda = 0$) | 최소제곱 표준편차 | 리지 $\hat{\beta}_j(0.1)$ | 리지 표준편차 |
| :--- | :---: | :---: | :---: | :---: |
| `tc` (총콜레스테롤) | $-792.2$ | $416.2$ | $-83.5$ | $43.6$ |
| `ldl` (저밀도 지단백) | $+476.7$ | $338.6$ | $-70.8$ | $52.4$ |

한편 제임스–스타인 규칙을 회귀 추정 벡터에 그대로 적용할 수도 있습니다.

$$
\tilde{\boldsymbol{\beta}}^{\text{JS}} = \left[1 - \frac{(p - 2)\sigma^2}{\hat{\boldsymbol{\beta}}'\boldsymbol{S}\hat{\boldsymbol{\beta}}}\right]\hat{\boldsymbol{\beta}}
$$

이 식은 $p \ge 3$일 때 예측 벡터 $\boldsymbol{\mu} = \boldsymbol{X}\boldsymbol{\beta}$의 총 제곱오차 위험을 $p\sigma^2$ 미만으로 보장하지만, 리지 회귀처럼 공선성이 있는 개별 회귀계수의 분산을 선택적으로 줄여 주지는 못합니다.

??? note "수식 배경과 전개: 회귀 계수에 대한 제임스–스타인 규칙의 좌표 변환 유도"

    - **기호와 배경**: $p$ 는 예측변수의 개수(차원), $\sigma^2$ 은 오차항 $\boldsymbol{\epsilon}$ 의 분산, $\hat{\boldsymbol{\beta}}'\boldsymbol{S}\hat{\boldsymbol{\beta}}$ 는 행렬 $\boldsymbol{S}$ 로 가중한 계수 크기의 제곱($\|\boldsymbol{X}\hat{\boldsymbol{\beta}}\|^2$ 과 같음)입니다. 기본 제임스–스타인 공식은 각 좌표가 서로 독립이고 분산이 $1$ 인 경우를 가정하지만, 최소제곱 회귀계수 $\hat{\boldsymbol{\beta}} \sim \mathcal{N}_p(\boldsymbol{\beta}, \sigma^2\boldsymbol{S}^{-1})$ 는 성분 간 상관관계가 있고 분산도 다릅니다. 이 유도는 좌표 변환(백색화)을 통해 회귀 문제를 표준 제임스–스타인 문제로 바꾸는 과정을 보여 줍니다.

    - **단계별 전개**:

    1. **예측 공간으로의 표준화 변환**: 대칭 양의 정부호 행렬 $\boldsymbol{S}$ 의 제곱근 행렬 $\boldsymbol{S}^{1/2}$ 를 이용해 새 벡터 $\boldsymbol{z} = \frac{1}{\sigma}\boldsymbol{S}^{1/2}\hat{\boldsymbol{\beta}}$ 와 참 모수 벡터 $\boldsymbol{\nu} = \frac{1}{\sigma}\boldsymbol{S}^{1/2}\boldsymbol{\beta}$ 를 정의합니다.

    2. **$\boldsymbol{z}$ 의 분포와 유클리드 거리 확인**: $\mathrm{Cov}(\boldsymbol{z}) = \frac{1}{\sigma^2}\boldsymbol{S}^{1/2}(\sigma^2\boldsymbol{S}^{-1})\boldsymbol{S}^{1/2} = \boldsymbol{I}$ 이므로 $\boldsymbol{z} \sim \mathcal{N}_p(\boldsymbol{\nu}, \boldsymbol{I})$ 인 독립 표준정규 벡터가 됩니다. 또한 $\|\boldsymbol{z}\|^2 = \frac{1}{\sigma^2}\hat{\boldsymbol{\beta}}'\boldsymbol{S}\hat{\boldsymbol{\beta}} = \frac{1}{\sigma^2}\|\boldsymbol{X}\hat{\boldsymbol{\beta}}\|^2$ 이고, $\|\tilde{\boldsymbol{\nu}} - \boldsymbol{\nu}\|^2 = \frac{1}{\sigma^2}\|\boldsymbol{X}\tilde{\boldsymbol{\beta}} - \boldsymbol{X}\boldsymbol{\beta}\|^2$ 입니다.

    3. **원점($\boldsymbol{0}$) 방향 제임스–스타인 공식 적용**: 7.1절에서는 표본평균 $\bar{x}$ (1차원)를 추정하느라 분자가 $N - 3$ 이었지만, 여기서는 고정된 원점 $\boldsymbol{0}$ 으로 수축하므로 분자가 $p - 2$ 가 됩니다($p \ge 3$ 필요).

    $$
    \tilde{\boldsymbol{\nu}}^{\text{JS}} = \left(1 - \frac{p - 2}{\|\boldsymbol{z}\|^2}\right)\boldsymbol{z} = \left(1 - \frac{(p - 2)\sigma^2}{\hat{\boldsymbol{\beta}}'\boldsymbol{S}\hat{\boldsymbol{\beta}}}\right)\boldsymbol{z}
    $$

    4. **원래 $\boldsymbol{\beta}$ 좌표로 되돌리기**: 양변 왼쪽에 $\sigma\boldsymbol{S}^{-1/2}$ 를 곱하면 모든 성분에 동일한 스칼라 수축 배수가 곱해진 $\tilde{\boldsymbol{\beta}}^{\text{JS}}$ 식을 얻으며, 예측값 오차 $E\{\|\boldsymbol{X}\tilde{\boldsymbol{\beta}}^{\text{JS}} - \boldsymbol{X}\boldsymbol{\beta}\|^2\} < p\sigma^2$ 가 보장됩니다.

    5. **한 줄 직관**: 제임스–스타인 회귀 규칙은 모든 회귀계수를 같은 비율로 줄이기 때문에 전체 예측 오차는 줄이지만, 공선성이 심한 특정 방향만 골라 강하게 눌러 주는 리지 회귀와 달리 개별 계수의 불안정성은 해결하지 못합니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [16장. 희소 모형과 라쏘](16-sparse-modeling-lasso.md)

---

## 7.4 간접 증거 2 (Indirect Evidence 2)

야구 데이터 모의실험($1{,}000$회 반복)에서 평균 제곱근 오차(RMSE) 합계는 MLE가 $0.0384$, JS가 $0.0235$입니다. 제임스–스타인 추정량은 18명 중 14명에서 우세하지만, 실제 타율이 가장 높거나 낮은 극단 4명에서는 오히려 손해를 봅니다. 특히 실제 타율이 가장 높은 로베르토 클레멘테(Roberto Clemente, `TRUTH` $= 0.346$)의 경우 MLE의 RMSE는 $0.049$인 반면 JS의 RMSE는 $0.077$로 악화됩니다.

극단 사례의 과도한 왜곡을 막기 위해 수축 이동 폭을 $\sigma_0$ 이내로 제한하는 **제한 평행이동 추정량(limited translation estimator)**(Efron & Morris 1972)을 쓸 수 있습니다.

$$
\hat{p}_i^{\text{JS1}} = \min\left\{\max\left(\hat{p}_i^{\text{JS}},\, \hat{p}_i - \sigma_0\right),\, \hat{p}_i + \sigma_0\right\}
$$

이 보정을 적용하면 클레멘테의 RMSE는 $0.056$으로 개선되면서도 전체 예측 성능 우위를 유지합니다. 결국 경험적 베이즈와 수축 추정은 "어느 집단을 '다른 사례들'로 묶어 간접 증거를 빌릴 것인가"라는 근본 질문을 남깁니다.

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **제임스–스타인 추정** | $N \ge 4$일 때 전체 평균 쪽으로 수축하여 MLE보다 낮은 위험 달성 | $\hat{\mu}_i^{\text{JS}} = \bar{x} + \left(1 - \frac{N-3}{S}\right)(x_i - \bar{x})$ |
| **야구 타율 예측** | 18명 타율 예측에서 총 제곱예측오차를 절반 수준으로 감소 | MLE $0.0425$ vs JS $0.0218$ ($\hat{B}=0.34$) |
| **리지 회귀** | 공선성 완화를 위해 대각 벌점 $\lambda$ 추가 ($\ell_2$ 정규화) | $\hat{\boldsymbol{\beta}}(\lambda) = (\boldsymbol{S} + \lambda\boldsymbol{I})^{-1}\boldsymbol{X}'\boldsymbol{y}$ (당뇨병 $\lambda=0.1$) |
| **제한 평행이동** | 극단치(클레멘테)의 수축 왜곡을 $\pm \sigma_0$로 제한 | 클레멘테 RMSE: JS $0.077 \to \text{JS1 } 0.056$ |

7장에서는 모든 사례를 동등하게 묶어 평균으로 수축하는 방법을 다루었습니다. 8장에서는 공변량(설명변수)을 통해 "어떤 다른 사례가 현재 사례와 가까운지"를 구조화하는 <strong>일반화 선형 모형(GLM)</strong>과 **회귀 트리**로 나아갑니다.
