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

??? note "수식 배경과 전개: 다변량 정규 분포 밀도와 마할라노비스 거리"

    - **기호와 배경**: $\mathbf{x}$ 와 $\boldsymbol{\mu}$ 는 숫자 $p$ 개를 세로로 쌓은 $p$-차원 벡터이고, 작은따옴표 $'$ (또는 $\top$)는 행과 열을 뒤바꾸는 **전치**(transpose) 기호여서 $(\mathbf{x} - \boldsymbol{\mu})'$ 는 가로 행 벡터가 됩니다. $\Sigma$ 는 변수들 사이의 분산과 공분산을 담은 $p \times p$ **공분산 행렬**이며, $\Sigma^{-1}$ 은 그 역행렬, $|\Sigma|$ 는 행렬이 부피를 얼마나 늘리는지 재는 **행렬식**(determinant)입니다. $\exp(u)$ 는 $e^u$ 를 뜻합니다. 1차원 정규 분포의 $\frac{(x-\mu)^2}{\sigma^2}$ 를 다차원 타원체로 일반화하기 위해 행렬 $\Sigma$ 와 역행렬 $\Sigma^{-1}$ 를 씁니다.
    - **단계별 전개**:

    1. 서로 독립인 표준 정규 변수 $z_1, \dots, z_p \sim N(0, 1)$ 를 모은 벡터 $\mathbf{z}$ 의 결합 밀도는 각 1차원 밀도를 모두 곱한 것입니다. 여기서 $\mathbf{z}'\mathbf{z} = \sum_{i=1}^p z_i^2$ 입니다.

    $$
    f_{\mathbf{z}}(\mathbf{z}) = \prod_{i=1}^p \frac{1}{\sqrt{2\pi}} e^{-z_i^2 / 2} = (2\pi)^{-p/2} \exp\!\left( -\frac{1}{2}\mathbf{z}'\mathbf{z} \right)
    $$

    2. 가역 행렬 $T$ 와 평균 벡터 $\boldsymbol{\mu}$ 로 $\mathbf{x} = \boldsymbol{\mu} + T\mathbf{z}$ 라고 변환하면, 역변환은 $\mathbf{z} = T^{-1}(\mathbf{x} - \boldsymbol{\mu})$ 이고 공분산 행렬은 $\Sigma = E[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})'] = T E[\mathbf{z}\mathbf{z}'] T' = TT'$ 가 됩니다.

    3. 역행렬 성질 $(AB)^{-1} = B^{-1}A^{-1}$ 과 전치 성질 $(AB)' = B'A'$ 을 써서 $\mathbf{z}'\mathbf{z}$ 를 $\mathbf{x}$ 로 다시 씁니다.

    $$
    \mathbf{z}'\mathbf{z} = \big(T^{-1}(\mathbf{x} - \boldsymbol{\mu})\big)' \big(T^{-1}(\mathbf{x} - \boldsymbol{\mu})\big) = (\mathbf{x} - \boldsymbol{\mu})' (T^{-1})' T^{-1} (\mathbf{x} - \boldsymbol{\mu}) = (\mathbf{x} - \boldsymbol{\mu})' \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})
    $$

    4. 행렬 $T$ 가 공간의 부피를 $|T|$ 배로 늘리므로 변수 변환 야코비안(면적·부피 보정 계수)은 $\frac{1}{|T|}$ 입니다. 행렬식 성질 $|\Sigma| = |TT'| = |T|\cdot|T'| = |T|^2$ 에서 $|T| = |\Sigma|^{1/2}$ 이므로 앞 계수는 $\frac{(2\pi)^{-p/2}}{|\Sigma|^{1/2}}$ 가 됩니다.
    5. **직관 한 줄**: 다변량 정규 분포는 서로 독립인 $p$ 개의 표준 정규 구(sphere)를 행렬 $T$ 로 늘리고 기울여 만든 타원체이며, 지수 안의 $(\mathbf{x}-\boldsymbol{\mu})'\Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu})$ 는 퍼짐 정도를 고려한 거리(마할라노비스 거리 제곱)입니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [확률론](../probability/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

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

??? note "수식 배경과 전개: 정규-정규 켤레 모형의 사후 분포 완전제곱식 유도"

    - **기호와 배경**: $\theta \sim N(M, A)$ 는 관측 전에 모수 $\theta$ 가 평균 $M$, 분산 $A$ 인 정규 분포를 따른다는 **사전 분포**이고, $x \mid \theta \sim N(\theta, \sigma^2)$ 는 참값 $\theta$ 일 때 관측값 $x$ 가 분산 $\sigma^2$ 의 오차를 안고 나온다는 **우도**입니다. $\theta \mid x$ 는 데이터 $x$ 를 본 뒤 갱신된 $\theta$ 의 **사후 분포**이며, 기호 $\propto$ 는 $\theta$ 와 무관한 상수 배수를 빼고 비례한다는 뜻입니다. 사전과 사후가 같은 분포족(정규)으로 유지되므로 **켤레(conjugate) 구조**라고 부릅니다.
    - **단계별 전개**:

    1. 베이즈 정리 $g(\theta \mid x) \propto g(\theta)\,f_\theta(x)$ 에 두 정규 분포 밀도를 대입하고 $\theta$ 에 의존하지 않는 상수 인자들은 모두 $\propto$ 기호 뒤로 넘깁니다.

    $$
    g(\theta \mid x) \propto \exp\!\left( -\frac{(\theta - M)^2}{2A} \right) \cdot \exp\!\left( -\frac{(x - \theta)^2}{2\sigma^2} \right) = \exp\!\left( -\frac{1}{2}\left[ \frac{(\theta - M)^2}{A} + \frac{(\theta - x)^2}{\sigma^2} \right] \right)
    $$

    2. 지수 안의 대괄호를 $\theta^2$ 항과 $\theta$ 항으로 묶어 전개합니다($\theta$ 가 없는 상수항 $M^2/A + x^2/\sigma^2$ 도 비례 상수로 흡수합니다).

    $$
    \frac{(\theta - M)^2}{A} + \frac{(\theta - x)^2}{\sigma^2} = \left(\frac{1}{A} + \frac{1}{\sigma^2}\right)\theta^2 - 2\left(\frac{M}{A} + \frac{x}{\sigma^2}\right)\theta + \text{상수}
    $$

    3. 정규 분포 $\exp\!\left(-\frac{(\theta - \mu_{\text{post}})^2}{2 V_{\text{post}}}\right)$ 꼴과 비교하기 위해, $\theta^2$ 의 계수 역수를 사후 분산 $V_{\text{post}}$ 로 놓습니다.

    $$
    \frac{1}{V_{\text{post}}} = \frac{1}{A} + \frac{1}{\sigma^2} = \frac{A + \sigma^2}{A\sigma^2} \quad \Longrightarrow \quad V_{\text{post}} = \frac{A\sigma^2}{A + \sigma^2}
    $$

    4. 완전제곱식 $a\theta^2 - 2b\theta = a(\theta - b/a)^2 + \text{상수}$ 를 적용하면 사후 평균 $\mu_{\text{post}} = b/a$ 가 나옵니다. 이를 $M$ 과 $(x - M)$ 꼴로 정리하면 축소 형태가 됩니다.

    $$
    \mu_{\text{post}} = V_{\text{post}}\left(\frac{M}{A} + \frac{x}{\sigma^2}\right) = \frac{\sigma^2 M + A x}{A + \sigma^2} = \frac{(A + \sigma^2)M + A(x - M)}{A + \sigma^2} = M + \frac{A}{A + \sigma^2}(x - M)
    $$

    5. $p$ 차원에서는 분산의 역수(정밀도) $1/A$ 와 $1/\sigma^2$ 자리에 각각 역행렬 $A^{-1}$ 과 $\Sigma^{-1}$ 이 그대로 들어가 사후 공분산 $(A^{-1} + \Sigma^{-1})^{-1}$ 을 만듭니다.
    6. **직관 한 줄**: 사후 정밀도(분산의 역수)는 사전 정밀도와 데이터 정밀도의 합이며, 사후 평균은 사전 평균 $M$ 과 관측값 $x$ 를 각 정밀도 비율대로 가중 평균한 값입니다.

    - **관련 기초 문서**: [3. 베이즈 추론](03-bayesian-inference.md), [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md), [확률론](../probability/index.md)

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

??? note "수식 배경과 전개: 슈어 여인수와 성가신 모수 세금"

    - **기호와 배경**: $\nabla \log f_{\boldsymbol{\theta}}(\mathbf{x})$ 는 모수 $\theta_1, \dots, \theta_p$ 각각에 대한 편미분을 묶은 $p \times 1$ 기울기 벡터입니다. 정보 행렬 $\mathcal{I}$ 를 첫 번째 관심 모수 $\theta_1$ 과 나머지 $p-1$ 개 성가신 모수 $\theta_{(2)}$ 로 쪼개면 블록 행렬 $\mathcal{I} = \begin{pmatrix} \mathcal{I}_{11} & \mathcal{I}_{1(2)} \\ \mathcal{I}_{(2)1} & \mathcal{I}_{(22)} \end{pmatrix}$ 가 됩니다. 여기서 $\mathcal{I}_{11}$ 은 숫자(스칼라), $\mathcal{I}_{1(2)}$ 는 $1 \times (p-1)$ 행 벡터, $\mathcal{I}_{(2)1} = \mathcal{I}_{1(2)}'$ 는 $(p-1) \times 1$ 열 벡터, $\mathcal{I}_{(22)}$ 는 $(p-1) \times (p-1)$ 행렬입니다. $\mathcal{I}^{-1}$ 의 $(1,1)$ 성분 $(\mathcal{I}^{-1})_{11}$ 이 바로 $\hat{\theta}_1$ 의 점근 분산(표준 오차 제곱)입니다.
    - **단계별 전개**:

    1. $\mathcal{I}^{-1}$ 의 첫 번째 열을 $\begin{pmatrix} u_1 \\ \mathbf{u}_2 \end{pmatrix}$ 라 두면, 역행렬의 정의 $\mathcal{I} \cdot \mathcal{I}^{-1} = I_p$ 의 첫 번째 열은 다음 연립방정식을 만족합니다($u_1$ 이 구하려는 $(\mathcal{I}^{-1})_{11}$ 입니다).

    $$
    \begin{pmatrix} \mathcal{I}_{11} & \mathcal{I}_{1(2)} \\ \mathcal{I}_{(2)1} & \mathcal{I}_{(22)} \end{pmatrix} \begin{pmatrix} u_1 \\ \mathbf{u}_2 \end{pmatrix} = \begin{pmatrix} 1 \\ \mathbf{0} \end{pmatrix}
    $$

    2. 아래쪽 블록 행을 풀면 $\mathcal{I}_{(2)1} u_1 + \mathcal{I}_{(22)} \mathbf{u}_2 = \mathbf{0}$ 이므로 $\mathbf{u}_2 = -\mathcal{I}_{(22)}^{-1}\mathcal{I}_{(2)1} u_1$ 을 얻습니다.

    3. 이 $\mathbf{u}_2$ 를 위쪽 블록 행 $\mathcal{I}_{11} u_1 + \mathcal{I}_{1(2)} \mathbf{u}_2 = 1$ 에 대입해 $u_1$ 으로 묶습니다.

    $$
    \left( \mathcal{I}_{11} - \mathcal{I}_{1(2)} \mathcal{I}_{(22)}^{-1} \mathcal{I}_{(2)1} \right) u_1 = 1 \quad \Longrightarrow \quad (\mathcal{I}^{-1})_{11} = u_1 = \left( \mathcal{I}_{11} - \mathcal{I}_{1(2)} \mathcal{I}_{(22)}^{-1} \mathcal{I}_{(2)1} \right)^{-1}
    $$

    4. 괄호 안의 식 $\mathcal{I}_{11} - \mathcal{I}_{1(2)} \mathcal{I}_{(22)}^{-1} \mathcal{I}_{(2)1}$ 을 행렬 $\mathcal{I}$ 의 **슈어 여인수**(Schur complement)라 부릅니다. 공분산/정보 행렬 $\mathcal{I}_{(22)}$ 와 그 역행렬 $\mathcal{I}_{(22)}^{-1}$ 은 항상 양의 정부호(이차형식 $\mathbf{v}'\mathcal{I}_{(22)}^{-1}\mathbf{v} \ge 0$)이므로, 빼는 항 $\mathcal{I}_{1(2)} \mathcal{I}_{(22)}^{-1} \mathcal{I}_{(2)1}$ 은 항상 $0$ 이상입니다.

    5. 따라서 분모(또는 괄호 안의 유효 정보량)는 $\mathcal{I}_{11}$ 보다 작거나 같아지고, 역수를 취하면 분산은 반대로 $\mathcal{I}_{11}^{-1}$ 보다 크거나 같아집니다.
    6. **직관 한 줄**: $\theta_1$ 과 다른 모수 $\theta_{(2)}$ 의 추정 오차가 서로 얽혀($\mathcal{I}_{1(2)} \neq \mathbf{0}$) 있으면, 모르는 $\theta_{(2)}$ 를 같이 추정하느라 $\theta_1$ 에 대한 정보량 일부를 빼앗겨 분산이 커집니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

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

??? note "수식 배경과 전개: 지수족 정준형과 포아송 분포의 지수 기울이기"

    - **기호와 배경**: $\alpha = (\alpha_1, \dots, \alpha_p)'$ 와 $y = (y_1, \dots, y_p)'$ 는 $p$ 차원 벡터이며, $\alpha' y = \sum_{j=1}^p \alpha_j y_j$ 는 두 벡터의 각 성분을 곱해 모두 더한 **내적**(dot product)입니다. $f_0(x)$ 는 기준이 되는 분포(예: $\lambda_0$ 인 포아송 분포)이고, 거기에 가중치 $e^{\alpha' y}$ 를 곱해 분포의 무게중심을 한쪽으로 밀어 주는 것을 **지수 기울이기**(exponential tilting)라고 부릅니다. 곱한 뒤 전체 확률 합(또는 적분)이 여전히 $1$ 이 되도록 맞추어 주는 분모 역할이 바로 $e^{\psi(\alpha)}$ 입니다.
    - **단계별 전개**:

    1. 밀도 함수 $f_\alpha(x) = e^{\alpha' y - \psi(\alpha)} f_0(x) = \frac{e^{\alpha' y} f_0(x)}{e^{\psi(\alpha)}}$ 의 전체 적분이 $1$ 이어야 하므로 다음 식이 성립합니다.

    $$
    1 = \int_{\mathcal{X}} e^{\alpha' y - \psi(\alpha)} f_0(x)\,dx = e^{-\psi(\alpha)} \int_{\mathcal{X}} e^{\alpha' y} f_0(x)\,dx \quad \Longrightarrow \quad \psi(\alpha) = \log \int_{\mathcal{X}} e^{\alpha' y} f_0(x)\,dx
    $$

    2. 이제 포아송 분포 $f_\lambda(x) = \frac{e^{-\lambda}\lambda^x}{x!}$ 를 기준 분포 $f_{\lambda_0}(x) = \frac{e^{-\lambda_0}\lambda_0^x}{x!}$ 에 대한 지수족 형태로 바꿔 봅니다. 두 식의 비율을 구하면 $x!$ 이 약분됩니다.

    $$
    \frac{f_\lambda(x)}{f_{\lambda_0}(x)} = \frac{e^{-\lambda}\lambda^x / x!}{e^{-\lambda_0}\lambda_0^x / x!} = e^{-(\lambda - \lambda_0)} \left(\frac{\lambda}{\lambda_0}\right)^x
    $$

    3. 어떤 양수 $a$ 든 $a^x = e^{x \log a}$ 로 쓸 수 있으므로, $\alpha = \log(\lambda / \lambda_0)$ 라고 정의하면 $\frac{\lambda}{\lambda_0} = e^\alpha$, 즉 $\lambda = \lambda_0 e^\alpha$ 가 됩니다. 이를 위 식에 대입합니다.

    $$
    \frac{f_\lambda(x)}{f_{\lambda_0}(x)} = \exp\!\left( x \log(\lambda/\lambda_0) - (\lambda - \lambda_0) \right) = \exp\!\left( \alpha x - \lambda_0(e^\alpha - 1) \right)
    $$

    4. 따라서 $f_\lambda(x) = e^{\alpha x - \psi(\alpha)} f_{\lambda_0}(x)$ 가 되며, 충분 통계량은 $y = x$, 누적 생성 함수는 $\psi(\alpha) = \lambda_0(e^\alpha - 1)$ 로 정확히 맞아떨어집니다.
    5. **직관 한 줄**: 지수족은 기준 분포에 지수 기울기 $e^{\alpha' y}$ 를 곱해 분포 모양을 조절하고, $\psi(\alpha)$ 로 전체 면적을 $1$ 로 맞추어 만든 통일된 분포 설계도입니다.

    - **관련 기초 문서**: [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md), [정보 이론](../information-theory/index.md)

피트먼-다르무아-쿠프만스(Pitman–Darmois–Koopmans) 정리에 따르면, i.i.d. 표본 크기 $n$ 이 아무리 커져도 모든 추론 정보를 고정된 $p$ 차원 충분 통계량 $\bar{y} = \frac{1}{n}\sum_{i=1}^n y_i$ 로 압축할 수 있는 분포족은 오직 지수족뿐입니다.

### 누적 생성 함수의 미분과 MLE

$\psi(\alpha)$ 를 $\alpha$ 로 미분하면 $y$ 의 적률을 바로 얻습니다.

$$
\dot{\psi}(\alpha) = E_\alpha\{y\} = \beta, \qquad \ddot{\psi}(\alpha) = \mathrm{cov}_\alpha(y) = V_\alpha, \qquad \frac{d\beta}{d\alpha} = V_\alpha
$$

??? note "수식 배경과 전개: 누적 생성 함수의 미분으로 적률 구하기"

    - **기호와 배경**: $\dot{\psi}(\alpha) = \nabla_\alpha \psi(\alpha)$ 는 $\psi(\alpha)$ 를 벡터 $\alpha$ 의 각 성분 $\alpha_j$ 로 편미분한 1차 도함수 벡터이고, $\ddot{\psi}(\alpha)$ 는 모든 성분 쌍 $(\alpha_j, \alpha_k)$ 에 대해 두 번 미분한 $p \times p$ **헤시안 행렬**입니다. $E_\alpha\{y\}$ 는 모수 $\alpha$ 일 때 충분 통계량 $y$ 의 기댓값 벡터이고, $\mathrm{cov}_\alpha(y) = E_\alpha[(y - \beta)(y - \beta)']$ 는 그 공분산 행렬입니다. $\psi(\alpha)$ 를 미분하기만 하면 복잡한 적분 없이 평균과 분산을 공짜로 얻을 수 있어서 **누적 생성 함수**라고 부릅니다.
    - **단계별 전개**:

    1. $\psi(\alpha) = \log \int_{\mathcal{X}} e^{\alpha' y} f_0(x)\,dx$ 의 양변을 $\alpha$ 로 미분합니다. 로그 미분 법칙($\nabla \log Z = \frac{\nabla Z}{Z}$)과 $\nabla_\alpha (\alpha' y) = y$ 를 적용합니다.

    $$
    \dot{\psi}(\alpha) = \frac{\int_{\mathcal{X}} y\, e^{\alpha' y} f_0(x)\,dx}{\int_{\mathcal{X}} e^{\alpha' y} f_0(x)\,dx} = \int_{\mathcal{X}} y\, e^{\alpha' y - \psi(\alpha)} f_0(x)\,dx = \int_{\mathcal{X}} y\, f_\alpha(x)\,dx = E_\alpha\{y\} = \beta
    $$

    2. 이제 $\dot{\psi}(\alpha) = \int_{\mathcal{X}} y\, e^{\alpha' y - \psi(\alpha)} f_0(x)\,dx$ 를 $\alpha'$ 에 대해 한 번 더 미분합니다. 지수 함수 미분과 연쇄 법칙에 따라 $\nabla_\alpha' e^{\alpha' y - \psi(\alpha)} = e^{\alpha' y - \psi(\alpha)} (y - \dot{\psi}(\alpha))' = f_\alpha(x)(y - \beta)'$ 가 됩니다.

    $$
    \ddot{\psi}(\alpha) = \int_{\mathcal{X}} y (y - \beta)' f_\alpha(x)\,dx = E_\alpha\!\left[y(y - \beta)'\right]
    $$

    3. 여기서 $E_\alpha[\beta(y - \beta)'] = \beta E_\alpha[y - \beta]' = \beta \cdot \mathbf{0}' = \mathbf{0}$ 이므로, 위 식에서 $\beta(y - \beta)'$ 의 기댓값을 빼도 값이 변하지 않습니다.

    $$
    \ddot{\psi}(\alpha) = E_\alpha\!\left[(y - \beta)(y - \beta)'\right] = \mathrm{cov}_\alpha(y) = V_\alpha
    $$

    4. 포아송 예시 $\psi(\alpha) = \lambda_0(e^\alpha - 1)$ 로 검산하면 $\dot{\psi}(\alpha) = \lambda_0 e^\alpha = \lambda$ (평균)이고 $\ddot{\psi}(\alpha) = \lambda_0 e^\alpha = \lambda$ (분산)가 되어 정확히 일치합니다.
    5. 또한 로그 우도 $l_x(\alpha) = \alpha' y - \psi(\alpha) + \log f_0(x)$ 를 $\alpha$ 로 미분해 $0$ 으로 두면 $y - \dot{\psi}(\alpha) = 0$, 즉 $E_{\hat{\alpha}}\{y\} = y$ 가 되어 MLE가 곧 **표본 적률과 모형 기댓값을 일치시키는 점**이 됩니다.
    6. **직관 한 줄**: $\psi(\alpha)$ 는 지수족의 모든 통계적 모멘트 정보를 압축해 담은 함수여서, 한 번 미분하면 평균이 나오고 두 번 미분하면 분산(공분산)이 나옵니다.

    - **관련 기초 문서**: [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [볼록 최적화](../convex-optimization/index.md), [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md)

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
