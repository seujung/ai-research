---
title: 전후 통계 추론과 방법론의 지도
tags:
  - math
  - statistical-inference
  - frequentist
  - bayesian
  - fisherian
---

# 14. 전후 통계 추론과 방법론의 지도

20세기 전반기에 통계 추론의 세 기둥인 **빈도주의**(frequentist), **베이즈**(Bayesian), **피셔주의**(Fisherian)의 토대가 완성되었습니다.
이어진 전후 시대(1950~1990년대)는 현대 과학 기술의 데이터 폭증에 부응하여 새로운 통계 방법론이 폭발적으로 확장한 시기입니다.
동시에 연산 속도가 수천 배씩 빨라지면서 통계학이라는 대륙에 새로운 다리가 놓였습니다.

이 장은 2부(6~13장)에서 다룬 15가지 주요 방법론을 추론 철학의 삼각형(베이즈–빈도주의–피셔주의) 위에 배치하고, 각 방법론의 발전에서 **전자 계산**이 수행한 역할을 정리합니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 14: Statistical Inference and Methodology in the Postwar Era (p. 264–270)

## 14.1 세 추론 철학과 전후 방법론 15선

6장부터 13장까지 등장한 15가지 핵심 기법은 세 철학의 어느 한쪽에만 머무르지 않고 서로의 아이디어를 빌려 결합합니다.
또한 전자 계산이 필수적이었던 기법과 계산 없이도 태동한 기법이 공존합니다.

??? note "수식 배경과 전개: 세 추론 철학(빈도주의·베이즈·피셔주의)의 수식적 차이"

    - **기호와 배경**: 관측 데이터 벡터를 $x$, 우리가 알고 싶은 미지의 모수를 $\theta$, 모수가 $\theta$ 일 때 데이터 $x$ 가 관측될 확률 밀도를 $f_\theta(x)$ 라고 씁니다. $\arg\max_\theta$ 는 함수를 가장 크게 만드는 $\theta$ 의 값을 찾으라는 뜻이고, $\nabla_\theta$ 는 $\theta$ 에 대한 기울기(편미분 벡터), $\mathbb{E}_\theta[\cdot]$ 는 모수 $\theta$ 아래에서 데이터를 반복 추출했을 때의 평균(기댓값)입니다. 세 철학은 같은 데이터 $x$ 와 모형 $f_\theta(x)$ 를 보고도 무엇을 확률 변수(무작위로 변하는 값)로 보는지에 따라 다른 수식을 풉니다.

    - **단계별 전개**:

    1. **빈도주의(Frequentist)**: $\theta$ 는 고정된 상수이고 데이터 $x$ 만 반복 표집에 따라 변한다고 봅니다. 추정량 $\hat{\theta}(x)$ 의 품질은 모든 가능한 표본에 걸친 평균 오차(위험 함수, 예: 평균제곱오차 $\mathrm{MSE}$)로 평가합니다.

    $$
    \mathrm{MSE}_\theta(\hat{\theta}) = \mathbb{E}_\theta\big[\|\hat{\theta}(x) - \theta\|^2\big] = \big\|\mathbb{E}_\theta[\hat{\theta}(x)] - \theta\big\|^2 + \mathbb{E}_\theta\big[\|\hat{\theta}(x) - \mathbb{E}_\theta[\hat{\theta}(x)]\|^2\big]
    $$

    여기서 $\|\mathbf{v}\|^2 = \sum_j v_j^2$ 는 벡터의 유클리드 길이 제곱(모든 성분의 제곱합)이며, 첫 항은 편향의 제곱, 둘째 항은 분산입니다.

    2. **베이즈(Bayesian)**: 데이터가 관측된 뒤에는 $x$ 가 고정되고 $\theta$ 자체가 사전 확률 밀도 $g(\theta)$ 를 따르는 확률 변수라고 봅니다. 베이즈 정리에 따라 사후 분포를 계산합니다.

    $$
    g(\theta \mid x) = \frac{g(\theta)\, f_\theta(x)}{\int g(\theta')\, f_{\theta'}(x)\, d\theta'}
    $$

    여기서 $\int (\cdots)\,d\theta'$ 는 가능한 모든 $\theta'$ 에 대해 면적을 합산하는 적분이며, 사후 평균이나 사후 분산은 이 사후 분포 위에서의 기댓값으로 정의됩니다.

    3. **피셔주의(Fisherian)**: 사전 분포 $g(\theta)$ 없이 관측된 데이터 $x$ 에 대해 로그우도 $\ell(\theta) = \log f_\theta(x)$ 를 최대로 만드는 $\hat{\theta}_{\mathrm{MLE}} = \arg\max_\theta \ell(\theta)$ 를 찾고, 정점의 곡률인 피셔 정보량 $I(\theta) = -\mathbb{E}_\theta[\nabla^2 \ell(\theta)]$ 의 역수 $I(\hat{\theta})^{-1}$ 로 분산(표준오차)을 구합니다.

    직관적으로, 빈도주의는 "알고리즘을 여러 번 돌렸을 때의 평균 성적"을, 베이즈는 "이번 데이터 이후 남은 불확실성의 확률 분포"를, 피셔주의는 "이번 데이터의 우도 봉우리 위치와 뾰족한 정도"를 봅니다.

    - **관련 기초 문서**: [1. 알고리즘과 추론](01-algorithms-inference.md), [2. 빈도주의 추론](02-frequentist-inference.md), [3. 베이즈 추론](03-bayesian-inference.md)

1. **경험적 베이즈 (Empirical Bayes, 6장)**: 로빈스(Robbins)의 초기 정식화는 빈도주의적 비편향 추정에 뿌리를 두지만 구조는 베이즈적입니다. 초기 이론 발전에서 전자 계산의 역할은 미미했습니다.
2. **제임스–스타인 추정과 리지 회귀 (7장)**: 제임스–스타인 정리는 명백한 빈도주의 결과이며 경험적 베이즈 해석을 곁들입니다. 컴퓨터 없이 도출되었지만, 행렬 역산이 필요한 **리지 회귀**는 계산 부담이 컸으며 빈도주의 정리 대신 베이즈 정당화에 더 의존합니다.
3. **일반화 선형 모형 (GLM, 8장)**: 피셔주의의 우도(유사 우도) 모형화에서 출발해 빈도주의 회귀 이론으로 안착했습니다. 저차원 충분 통계량 덕분에 계산량이 제한적이었지만 컴퓨터 없이는 발전할 수 없었습니다.
4. **회귀 트리 (Regression Trees, 8장)**: 점근적 빈도주의 성질로 정당화되는 대표적인 계산 집약적 모형 구축 기법입니다.
5. **생존 분석 (9장)**: 카플란–마이어 추정량, 로그순위 검정, 비례 위험 모형 순서로 빈도주의 극점에서 피셔주의 조건부 추론(부분 우도) 쪽으로 이동합니다. 계산 의존도 역시 수계산이 가능한 카플란–마이어에서 컴퓨터가 필수인 비례 위험 모형으로 높아집니다.
6. **결측 자료와 EM 알고리즘 (9장)**: 결측치 대치에는 베이즈적 간접 증거의 색채가 있으나, 가짜 자료 원리는 피셔주의에 뿌리를 둡니다. EM 알고리즘은 빠른 연산을 중요하게 활용합니다.
7. **잭나이프와 부트스트랩 (10~11장)**: 잭나이프는 빈도주의 표준 오차와 편향 계산을 목표로 하며 계산 비중이 작았습니다. 반면 **부트스트랩**은 빈도주의 정확도 추정과 피셔주의 플러그인·정확성 논증을 결합한 컴퓨터 집약적 추론의 전형입니다.
8. **교차 검증 (Cross-Validation, 12장)**: 표본 데이터 $d$ 가 변할 때 알고리즘의 평균 예측 오차를 추정하므로 빈도주의 성격이 뚜렷하며, 현대 예측 알고리즘을 평가하려면 빠른 계산이 필수입니다.
9. **BIC, AIC, $C_p$ (12~13장)**: 세 기준 모두 무거운 반복 계산을 **피하기 위해** 고안되었습니다. BIC는 베이즈 모형 선택에, AIC와 $C_p$ 는 빈도주의 비편향 예측 오차 추정에 속합니다.
10. **객관적 베이즈와 MCMC (11, 13장)**: 베이즈 틀에서 출발했지만 피두셜 추론, 부트스트랩, 그리고 왈드(Wald)의 최소 유리 사전 분포와 맞닿아 있습니다. 깁스 표집과 MCMC는 현대 계산 집약적 추론을 대표합니다.

??? note "수식 배경과 전개: 제임스–스타인 수축 추정량과 리지 회귀의 베이즈-빈도주의 연결"

    - **기호와 배경**: 관측 벡터 $\mathbf{y} \in \mathbb{R}^p$ (모수 $\boldsymbol{\mu} \in \mathbb{R}^p$, 차원 $p \ge 3$)에서 각 성분은 $y_j \sim \mathcal{N}(\mu_j, 1)$ 를 따릅니다. $\|\mathbf{y}\|^2 = \sum_{j=1}^p y_j^2$ 는 벡터 길이의 제곱(각 성분을 제곱해 모두 더한 값), $X$ 는 $n \times p$ 입력 행렬, $\top$ 는 행과 열을 바꾼 전치 행렬, $I$ 는 대각선만 $1$ 이고 나머지는 $0$ 인 단위행렬, $(\cdot)^{-1}$ 는 역행렬, $\lambda > 0$ 은 규제(벌점) 세기 상수, $\sigma^2$ 과 $\tau^2$ 은 각각 오차와 사전 분포의 분산입니다. 개별 추정치에 수축(shrinkage)을 걸면 왜 빈도주의 오차가 줄고 베이즈 사전 분포와 정확히 같은 식이 나오는지 확인합니다.

    - **단계별 전개**:

    1. **제임스–스타인 추정량의 경험적 베이즈 도출**: 모수 $\mu_j$ 가 평균 $0$, 분산 $A$ 인 정규 사전 분포 $\mu_j \sim \mathcal{N}(0, A)$ 에서 나왔다고 가정하면 관측값 $y_j = \mu_j + \varepsilon_j$ ($\varepsilon_j \sim \mathcal{N}(0, 1)$) 의 주변 분포는 $\mathcal{N}(0, A + 1)$ 이 됩니다. 베이즈 정리로 구한 사후 평균은 다음과 같습니다.

    $$
    \mathbb{E}[\mu_j \mid y_j] = \frac{A}{A + 1} y_j = \left(1 - \frac{1}{A + 1}\right) y_j
    $$

    여기서 $\mathbb{E}[\|\mathbf{y}\|^2] = p(A + 1)$ 이므로, 역수 카이제곱 분포 성질을 반영한 $\frac{1}{A+1}$ 의 비편향 추정치 $\frac{p - 2}{\|\mathbf{y}\|^2}$ 를 대입하면 제임스–스타인 추정량 $\hat{\boldsymbol{\mu}}_{\mathrm{JS}} = \left(1 - \frac{p - 2}{\|\mathbf{y}\|^2}\right)\mathbf{y}$ 를 얻습니다.

    2. **리지 회귀(Ridge Regression)의 최적화 문제와 해**: 선형 모형 $\mathbf{y} = X\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ ($\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$) 에서 리지 회귀는 오차 제곱합에 계수 크기 벌점 $\lambda \|\boldsymbol{\beta}\|^2 = \lambda \boldsymbol{\beta}^\top \boldsymbol{\beta}$ 를 더해 최소화합니다.

    $$
    L_{\mathrm{ridge}}(\boldsymbol{\beta}) = \|\mathbf{y} - X\boldsymbol{\beta}\|^2 + \lambda \|\boldsymbol{\beta}\|^2 = (\mathbf{y} - X\boldsymbol{\beta})^\top (\mathbf{y} - X\boldsymbol{\beta}) + \lambda \boldsymbol{\beta}^\top \boldsymbol{\beta}
    $$

    이를 $\boldsymbol{\beta}$ 에 대해 기울기($\nabla_{\boldsymbol{\beta}}$)를 구해 $\mathbf{0}$ 으로 놓습니다.

    $$
    \nabla_{\boldsymbol{\beta}} L_{\mathrm{ridge}}(\boldsymbol{\beta}) = -2 X^\top (\mathbf{y} - X\boldsymbol{\beta}) + 2\lambda \boldsymbol{\beta} = \mathbf{0} \;\Longrightarrow\; (X^\top X + \lambda I)\hat{\boldsymbol{\beta}}_{\mathrm{ridge}} = X^\top \mathbf{y}
    $$

    양변 왼쪽에 역행렬 $(X^\top X + \lambda I)^{-1}$ 을 곱하면 $\hat{\boldsymbol{\beta}}_{\mathrm{ridge}} = (X^\top X + \lambda I)^{-1} X^\top \mathbf{y}$ 가 됩니다.

    3. **베이즈 사후 평균과의 일치**: 사전 분포 $\boldsymbol{\beta} \sim \mathcal{N}(\mathbf{0}, \tau^2 I)$ 를 두면 사후 밀도의 로그에 비례하는 식은 $-\frac{1}{2\sigma^2}\|\mathbf{y} - X\boldsymbol{\beta}\|^2 - \frac{1}{2\tau^2}\|\boldsymbol{\beta}\|^2$ 입니다. 양변에 $-2\sigma^2$ 를 곱하면 정확히 $L_{\mathrm{ridge}}(\boldsymbol{\beta})$ 에서 $\lambda = \sigma^2 / \tau^2$ 인 식과 일치하므로, 리지 해가 곧 베이즈 사후 평균(및 최빈값)입니다.

    직관적으로, 추정에 벌점 $\lambda$ 를 주어 계수를 $0$ 쪽으로 살짝 끌어당기면(수축) 편향은 조금 늘지만 분산이 크게 줄어 전체 예측 오차가 감소하며, 이는 "계수가 너무 크지 않을 것"이라는 정규 사전 분포와 수학적으로 동일합니다.

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md), [선형대수](../linear-algebra/index.md)

??? note "수식 배경과 전개: EM 알고리즘의 기댓값-최대화 부등식과 로그우도 증가 증명"

    - **기호와 배경**: 관측된 데이터를 $x$, 관측되지 않은 결측치(또는 잠재 변수)를 $z$, 모수를 $\theta$ 라고 둡니다. $f_\theta(x, z)$ 는 완전 데이터의 결합 확률, $f_\theta(x) = \sum_z f_\theta(x, z)$ 는 관측 데이터의 주변 우도, $q(z)$ 는 잠재 변수 $z$ 에 대한 임의의 보조 확률분포($\sum_z q(z) = 1$)입니다. $\mathbb{D}_{KL}(q \,\|\, p) = \sum_z q(z)\log\frac{q(z)}{p(z)}$ 는 두 확률분포 $q$ 와 $p$ 가 얼마나 다른지 재는 쿨백-라이블러 발산(항상 $0$ 이상)이고, $\arg\max_\theta$ 는 식을 최대로 만드는 $\theta$ 를 찾는 연산입니다. 관측 우도 $\log f_\theta(x)$ 를 직접 최대화하기 어려울 때 왜 E-단계와 M-단계를 번갈아 실행하면 로그우도가 항상 올라가거나 유지되는지 유도합니다.

    - **단계별 전개**:

    1. **로그우도의 분해 항등식**: 조건부 확률 정의 $f_\theta(x, z) = f_\theta(x)\, p_\theta(z \mid x)$ 에서 $f_\theta(x) = \frac{f_\theta(x, z)}{p_\theta(z \mid x)}$ 입니다. 임의의 분포 $q(z)$ 에 대해 $\sum_z q(z) = 1$ 이므로 $\log f_\theta(x) = \sum_z q(z)\log f_\theta(x)$ 로 쓰고 분수 안에 $q(z)$ 를 곱하고 나눕니다.

    $$
    \log f_\theta(x) = \sum_z q(z)\log\!\left(\frac{f_\theta(x, z)}{q(z)} \cdot \frac{q(z)}{p_\theta(z \mid x)}\right) = \underbrace{\sum_z q(z)\log\frac{f_\theta(x, z)}{q(z)}}_{\mathcal{L}(q, \theta)\text{ (하한, ELBO)}} + \underbrace{\sum_z q(z)\log\frac{q(z)}{p_\theta(z \mid x)}}_{\mathbb{D}_{KL}(q \,\|\, p_\theta(\cdot \mid x)) \ge 0}
    $$

    2. **E-단계 (기댓값 단계)**: 현재 모수 $\theta^{(t)}$ 를 고정하고 하한 $\mathcal{L}(q, \theta^{(t)})$ 를 최대로 만들려면 $\mathbb{D}_{KL} \ge 0$ 을 $0$ 으로 만들어야 합니다. 두 분포가 같을 때 발산이 $0$ 이므로 $q^{(t)}(z) = p_{\theta^{(t)}}(z \mid x)$ 로 설정합니다. 이때 $\mathcal{L}(q^{(t)}, \theta^{(t)}) = \log f_{\theta^{(t)}}(x)$ 가 정확히 성립합니다.

    3. **M-단계 (최대화 단계)**: $q^{(t)}(z)$ 를 고정한 채 $\theta$ 에 대해 $\mathcal{L}(q^{(t)}, \theta)$ 를 최대화합니다. $\sum_z q^{(t)}(z)\log q^{(t)}(z)$ 는 $\theta$ 와 무관한 상수이므로 다음을 푸는 것과 같습니다.

    $$
    \theta^{(t+1)} = \arg\max_\theta \sum_z p_{\theta^{(t)}}(z \mid x)\log f_\theta(x, z) = \arg\max_\theta\, \mathbb{E}_{z \sim p_{\theta^{(t)}}(\cdot \mid x)}\big[\log f_\theta(x, z)\big]
    $$

    4. **단조 증가 증명**: M-단계 정의상 $\mathcal{L}(q^{(t)}, \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t)})$ 이며, 발산 $\mathbb{D}_{KL} \ge 0$ 을 더하면 다음 부등식이 항상 성립합니다.

    $$
    \log f_{\theta^{(t+1)}}(x) = \mathcal{L}(q^{(t)}, \theta^{(t+1)}) + \mathbb{D}_{KL}\big(q^{(t)} \,\|\, p_{\theta^{(t+1)}}(\cdot \mid x)\big) \ge \mathcal{L}(q^{(t)}, \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t)}) = \log f_{\theta^{(t)}}(x)
    $$

    직관적으로, 결측치가 채워진 가상의 평균 로그우도(하한)를 현재 점에서 원함수와 딱 맞닿게 들어 올린 뒤(E-단계), 그 쉬운 하한의 꼭대기로 이동하면(M-단계) 원래의 어려운 로그우도도 반드시 같거나 더 높아집니다.

    - **관련 기초 문서**: [9. 생존 분석과 EM 알고리즘](09-survival-em.md), [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [정보 이론](../information-theory/index.md)

<figure markdown>
![전후 통계 추론의 세 기둥](images/ch14-inference-triangle.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 4.</b> 베이즈–빈도주의–피셔 추론 삼각형과 전후 방법론</span>

1950~1990년대의 핵심 통계 방법론들이 베이즈, 빈도주의, 피셔주의 세 꼭짓점 사이에서 차지하는 상대적 위치를 보여 줍니다.
전후 방법론들은 주로 삼각형의 세 변을 따라 분포하며, 21세기로 넘어가면서 계산 집약도가 높은 기계학습 기법들이 본격적으로 등장합니다.
</figcaption>
</figure>

## 14.2 전후 통계학에서 21세기 데이터 과학으로

전후 통계학의 지도를 보면 삼각형의 정중앙보다 세 변을 따라 철학적·계산적 전략이 조화를 이루며 발전해 왔음을 알 수 있습니다.
1990년대까지의 발전이 고전 추론 철학의 확장판이었다면, 3부에서 다루는 21세기 방법론은 모든 점이 **컴퓨터 집약적(red)** 영역으로 이동합니다.
특히 대규모 가설 검정, 고차원 희소 모형, 그리고 추론 철학에 구애받지 않는(philosophically atheistic) **기계학습** 알고리즘(랜덤 포레스트, 부스팅, 신경망, 서포트 벡터 머신)이 통계학의 새로운 지평을 엽니다.

??? note "수식 배경과 전개: $C_p$ · AIC · BIC의 모형 복잡도 페널티 비교"

    - **기호와 배경**: 관측값 $y_i$ ($i = 1, \ldots, n$) 에 대한 모형의 예측값을 $\hat{y}_i$, 오차 분산을 $\sigma^2$, 모형의 유효 자유도(모수 개수)를 $p$, 잔차 제곱합을 $\mathrm{RSS} = \sum_{i=1}^n (y_i - \hat{y}_i)^2$, 최대우도추정량에서의 로그우도를 $\log f_{\hat{\theta}}(x)$ 라고 씁니다. $\mathbb{E}[\cdot]$ 는 기댓값, $\mathrm{cov}(\hat{y}_i, y_i)$ 는 예측값과 관측값 사이의 공분산(함께 움직이는 정도)입니다. 교차 검증처럼 데이터를 여러 번 나누어 재학습하지 않고도, 학습 오차에 '복잡도 벌점'을 더해 미래 예측 오차를 근사하는 원리를 유도합니다.

    - **단계별 전개**:

    1. **훈련 오차의 낙관성과 공분산 벌점 ($C_p$ 유도)**: 진짜 평균 $\mu_i = \mathbb{E}[y_i]$ 와 새로운 독립 테스트 관측값 $y_i^* = \mu_i + \varepsilon_i^*$ ($\mathrm{var}(\varepsilon_i^*) = \sigma^2$) 를 생각합니다. 훈련 데이터에 적합시킨 $\hat{y}_i$ 는 $y_i$ 와 같은 데이터를 써서 과적합되어 있으므로, 테스트 오차 $\mathrm{Err} = \mathbb{E}\big[\sum_{i=1}^n (y_i^* - \hat{y}_i)^2\big]$ 와 훈련 오차 $\mathrm{RSS} = \sum_{i=1}^n (y_i - \hat{y}_i)^2$ 의 차이를 전개합니다.

    $$
    \mathbb{E}[\mathrm{Err}] - \mathbb{E}[\mathrm{RSS}] = \mathbb{E}\!\left[\sum_{i=1}^n \big((y_i^* - \hat{y}_i)^2 - (y_i - \hat{y}_i)^2\big)\right] = 2 \sum_{i=1}^n \mathrm{cov}(\hat{y}_i, y_i)
    $$

    (이는 $y_i^*$ 가 $\hat{y}_i$ 와 독립이므로 $\mathrm{cov}(\hat{y}_i, y_i^*) = 0$ 이지만 $\mathrm{cov}(\hat{y}_i, y_i)$ 는 일반적으로 $0$ 이 아니기 때문입니다.) 선형 회귀에서 $\hat{\mathbf{y}} = H\mathbf{y}$ (사영 행렬 $H$ 의 대각합 $\mathrm{tr}(H) = p$) 일 때 $\sum_{i=1}^n \mathrm{cov}(\hat{y}_i, y_i) = p\sigma^2$ 이므로 맬로우즈의 $C_p$ 추정량을 얻습니다.

    $$
    C_p = \mathrm{RSS} + 2p\sigma^2
    $$

    2. **AIC와 BIC의 형태 및 차이**: 정규 오차 선형 모형에서 로그우도는 $\log f_{\hat{\theta}}(y) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{\mathrm{RSS}}{2\sigma^2}$ 입니다. 따라서 $C_p / \sigma^2$ 은 상수항을 제외하면 $-2\log f_{\hat{\theta}}(y) + 2p$ 와 일치하며, 일반 모형으로 확장한 것이 **AIC**(아카이케 정보 기준)입니다. 반면 13장에서 본 **BIC**는 베이즈 주변 우도 $\log \int f_\theta(x)g(\theta)\,d\theta$ 를 라플라스 근사한 것으로, 벌점이 $2p$ 대신 $p\log n$ (또는 $1/2$ 척도에서는 $\frac{p}{2}\log n$)입니다.

    $$
    \mathrm{AIC} = -2\log f_{\hat{\theta}}(x) + 2p, \qquad \mathrm{BIC} = -2\log f_{\hat{\theta}}(x) + p\log n
    $$

    표본 수 $n \ge 8$ 이면 $\log n > 2$ 이므로 BIC가 AIC 및 $C_p$ 보다 모수 추가에 더 큰 벌점을 매겨 간결한 모형을 선호합니다.

    직관적으로, $C_p$ 와 AIC는 "예측 오차가 가장 작은 모형"을 고르기 위해 훈련 오차가 줄어드는 낙관량($2p$)만큼 보정하고, BIC는 "진짜 모형일 사후 확률이 가장 높은 모형"을 고르기 위해 표본 수 $n$ 에 따라 커지는 차원 부피($p\log n$)를 차감합니다.

    - **관련 기초 문서**: [12. 교차 검증과 Cp 예측 오차 추정](12-cross-validation-cp.md), [13. 객관적 베이즈 추론과 MCMC](13-objective-bayes-mcmc.md), [2. 빈도주의 추론](02-frequentist-inference.md)

## 이 장의 요약

| 분야 / 방법론 | 주된 추론 철학 | 전자 계산의 역할 |
| --- | --- | --- |
| 경험적 베이즈, 제임스–스타인 | 빈도주의 + 베이즈 | 초기 이론에서는 미미함 |
| 리지 회귀, BIC, AIC, $C_p$ | 빈도주의 / 베이즈 (모형 선택·오차 추정) | 작거나 계산 회피 목적 |
| GLM, EM 알고리즘 | 피셔주의 우도 + 빈도주의 | 중요함 (반복 최적화) |
| 카플란–마이어, 로그순위, 잭나이프 | 빈도주의 | 작음 ~ 보통 |
| 비례 위험(부분 우도), 객관적 베이즈·MCMC | 피셔주의 / 베이즈 | 매우 중요함 ~ 결정적 |
| 회귀 트리, 부트스트랩, 교차 검증 | 빈도주의 (부트스트랩은 피셔주의 결합) | 결정적 (컴퓨터 집약적 추론) |

## 다음 장

이 장으로 2부(초기 컴퓨터 시대의 방법론)를 마칩니다.
3부(21세기 주제)에서는 수천·수만 개의 가설을 동시에 검정하는 **대규모 가설 검정과 위발견율(FDR)** 을 시작으로, 라쏘, 앙상블, 딥러닝 등 현대 통계·기계학습의 핵심 알고리즘과 그 추론적 정당화를 살펴봅니다.
