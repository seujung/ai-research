---
title: 8. 일반화 선형 모형과 회귀 트리 (Generalized Linear Models and Regression Trees)
tags:
  - math
  - statistics
  - statistical-inference
  - glm
  - logistic-regression
  - regression-trees
---

# 8. 일반화 선형 모형과 회귀 트리

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 8 (p. 108–130)
    - 핵심 주제: 로지스틱 회귀, 일반화 선형 모형(GLM), 호프딩 보조정리(Hoeffding's lemma)와 이탈도(deviance), 푸아송 회귀, 회귀 트리(CART)

회귀분석은 빈도주의 틀에서 공변량 정보를 활용해 간접 증거를 모으는 대표적 도구입니다. 예를 들어 신장 기능 데이터($n = 157$)에서 나이 $55$세인 지원자의 직접 관측치는 $\text{tot} = -0.01$이지만, 전체 연령 데이터를 적합해 얻은 선형 회귀 직선은 $\widehat{\text{tot}} = -1.46$을 제시합니다. 8장은 정규분포 최소제곱을 넘어 지수족 전반을 다루는 일반화 선형 모형과 비모수적 분할 기법인 회귀 트리를 다룹니다.

<figure markdown>
![8장: 일반화 선형 모형(GLM) 3단계와 회귀 트리 분할](images/ch08-glm-and-tree.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 일반화 선형 모형(GLM)의 3단계 발전과 회귀 트리 공간 분할.</span>

왼쪽은 최소제곱 회귀에서 지수족 기반 GLM, 비모수 가법 모형(GAM)으로의 확장을 보여 줍니다. 오른쪽은 입력 공간을 직교 분할하여 영역 $R_1 \sim R_4$마다 상수 예측값을 부여하는 회귀 트리를 나타냅니다.
</figcaption>
</figure>

---

## 8.1 로지스틱 회귀 (Logistic Regression)

자일라톤(Xilathon) 생물검정 실험은 투여량 $x_i = 1, \dots, 11$별로 각 $n_i = 10$마리의 쥐를 배정하고 사망 수 $y_i \sim \mathrm{Bi}(n_i, \pi_i)$를 기록합니다. 성공 확률 $\pi$를 로그 오즈(로짓) $\lambda = \log\{\pi / (1 - \pi)\}$로 변환하면 선형 모형 $\lambda_i = \alpha_0 + \alpha_1 x_i$를 세울 수 있으며, 역변환은 $\pi = (1 + e^{-\lambda})^{-1}$입니다.

이항 밀도는 지수족 형태로 $\binom{n}{y}\pi^y(1-\pi)^{n-y} = e^{\lambda y - n\psi(\lambda)}\binom{n}{y}$($\psi(\lambda) = \log(1 + e^\lambda)$)처럼 쓰이므로, 충분통계량은 $(S_0, S_1) = (\sum y_i, \sum x_i y_i)$뿐입니다. 최대우도추정량으로 구한 반수치사량($\pi = 0.5$가 되는 투여량)은 $\mathrm{LD}_{50} = 5.69$입니다. 모형을 적합하면 인접 투여량 그룹의 정보를 빌려 추정의 표준편차가 크게 줄어듭니다(예: $x = 6$에서 개별 비율의 $\mathrm{sd}(p_6) = 0.157$, 로지스틱 모형의 $\mathrm{sd}(\hat{\pi}(6)) = 0.072$).

??? note "수식 배경과 전개: 로지스틱 회귀의 시그모이드 역변환과 지수족 충분통계량 유도"

    - **기호와 배경**: $\pi$ 는 사건 발생(사망) 확률($0 < \pi < 1$), $\lambda = \log\{\pi/(1-\pi)\}$ 는 성공 확률과 실패 확률의 비율(오즈, odds)에 자연로그($\log = \ln$)를 취한 로그 오즈(로짓)입니다. $\binom{n}{y} = \frac{n!}{y!(n-y)!}$ 는 $n$ 개 중 $y$ 개를 고르는 조합, $\psi(\lambda)$ 는 로그 정규화 상수(누적생성함수), $\sum$ 은 모든 관측치에 대한 합, $\prod$ 는 곱입니다. 확률 $\pi$ 를 직선 $\alpha_0 + \alpha_1 x$ 로 직접 모형화하면 $0$ 과 $1$ 범위를 벗어날 수 있으므로, 실수 전체 $(-\infty, \infty)$ 에 대응하는 $\lambda$ 를 먼저 선형으로 놓고 역변환하여 항상 유효한 확률을 얻습니다.

    - **단계별 전개**:

    1. **로짓에서 시그모이드 역변환 구하기**: $\lambda = \log\frac{\pi}{1 - \pi}$ 의 양변에 지수($e^{\cdot}$)를 취해 $\pi$ 에 대해 풉니다.

    $$
    e^\lambda = \frac{\pi}{1 - \pi} \implies (1 - \pi)e^\lambda = \pi \implies e^\lambda = \pi(1 + e^\lambda) \implies \pi = \frac{e^\lambda}{1 + e^\lambda} = \frac{1}{1 + e^{-\lambda}}
    $$

    마지막 등식은 분자와 분모를 $e^\lambda$ 로 나눈 결과이며, 실패 확률은 $1 - \pi = \frac{1}{1 + e^\lambda}$ 가 됩니다.

    2. **이항 확률함수를 지수족 꼴로 바꾸기**: $\pi^y (1 - \pi)^{n - y}$ 를 $\left(\frac{\pi}{1-\pi}\right)^y (1-\pi)^n$ 으로 묶은 뒤 $e^\lambda = \frac{\pi}{1-\pi}$ 와 $1-\pi = (1+e^\lambda)^{-1}$ 을 대입합니다.

    $$
    \binom{n}{y}\pi^y(1-\pi)^{n-y} = \binom{n}{y}\left(\frac{\pi}{1-\pi}\right)^y (1-\pi)^n = \binom{n}{y}\left(e^\lambda\right)^y \left(1 + e^\lambda\right)^{-n} = \binom{n}{y}\exp\left\{\lambda y - n\log(1 + e^\lambda)\right\}
    $$

    여기서 $\psi(\lambda) = \log(1 + e^\lambda)$ 를 쓰면 지수족 꼴 $e^{\lambda y - n\psi(\lambda)}\binom{n}{y}$ 가 완성됩니다.

    3. **전체 표본의 충분통계량 $(S_0, S_1)$ 도출**: 투여량 그룹 $i = 1, \dots, m$ 이 서로 독립이고 $\lambda_i = \alpha_0 + \alpha_1 x_i$ 일 때, 전체 우도함수는 각 그룹 확률을 곱($\prod$)한 값입니다.

    $$
    \prod_{i=1}^m \binom{n_i}{y_i}\exp\left\{\lambda_i y_i - n_i \psi(\lambda_i)\right\} = \left(\prod_{i=1}^m \binom{n_i}{y_i}\right)\exp\left\{\alpha_0 \sum_{i=1}^m y_i + \alpha_1 \sum_{i=1}^m x_i y_i - \sum_{i=1}^m n_i\psi(\alpha_0 + \alpha_1 x_i)\right\}
    $$

    데이터 $y_i$ 가 모수 $(\alpha_0, \alpha_1)$ 와 곱해지는 항이 오직 $S_0 = \sum y_i$ 와 $S_1 = \sum x_i y_i$ 뿐이므로, $(S_0, S_1)$ 만 알면 모수 추정에 필요한 모든 정보를 얻습니다.

    4. **한 줄 직관**: 로짓 변환은 $0$ 과 $1$ 사이에 갇힌 확률을 직선 위 실수로 펴 주며, 그 결과 모형 추정에 필요한 전체 데이터가 단 두 개의 합계 $(S_0, S_1)$ 로 압축됩니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [2. 선형 분류와 소프트맥스 회귀](../../ai/d2l/02-linear-classification.md)

관측 비율 $p_i = y_i / n_i$와 적합 확률 $\hat{\pi}_i$ 사이의 거리는 이항 <strong>이탈도(deviance)</strong>로 잽니다.

$$
D(p_i, \hat{\pi}_i) = 2n_i\left[p_i \log\left(\frac{p_i}{\hat{\pi}_i}\right) + (1 - p_i)\log\left(\frac{1 - p_i}{1 - \hat{\pi}_i}\right)\right]
$$

로지스틱 회귀의 최대우도추정은 총 이탈도 $\sum D(p_i, \hat{\pi}_i)$를 최소화하는 작업과 같습니다. 고차원 데이터인 스팸(spam) 분류 데이터($N = 4{,}601$개 이메일, 스팸 비율 $40\%$, 예측변수 $p = 57$개)에 로지스틱 회귀를 적용하면 변수가 많아 계수 추정치가 크게 불안정해지는 현상도 나타납니다(예: `george` 계수 $-39.62$, $\mathrm{se} = 7.12$).

??? note "수식 배경과 전개: 이항 이탈도(Deviance)와 KL 발산·최대우도의 동치성"

    - **기호와 배경**: $n_i$ 는 $i$ 번째 그룹의 시행 수, $p_i = y_i / n_i$ 는 실제 관측된 성공 비율, $\hat{\pi}_i$ 는 로지스틱 모형이 예측한 확률입니다. $D(p_i, \hat{\pi}_i)$ 는 두 분포 사이의 거리를 재는 이항 이탈도이며, $\mathbb{D}_{\mathrm{KL}}(P \,\|\, Q)$ 는 두 확률분포 $P, Q$ 의 차이를 재는 쿨백–라이블러(KL) 발산입니다. $\ell$ 은 로그우도(우도함수에 자연로그를 취한 값)입니다. 정규분포에서 예측 오차를 $(y_i - \hat{y}_i)^2$ 으로 재듯, $0$ 과 $1$ 사이의 비율 데이터에서는 제곱오차 대신 우도 비율에 기반한 이탈도로 적합도를 잽니다.

    - **단계별 전개**:

    1. **모형의 로그우도 쓰기**: $y_i = n_i p_i$ 를 대입하고 모수와 무관한 상수항 $\log\binom{n_i}{y_i}$ 를 빼면, 모형 확률 $\hat{\pi}_i$ 의 로그우도는 다음과 같습니다.

    $$
    \ell(\hat{\pi}_i) = y_i \log\hat{\pi}_i + (n_i - y_i)\log(1 - \hat{\pi}_i) = n_i\left[p_i \log\hat{\pi}_i + (1 - p_i)\log(1 - \hat{\pi}_i)\right]
    $$

    2. **포화 모형(Saturated model)의 로그우도**: 각 그룹에 모수를 자유롭게 하나씩 배정해 관측 비율 $p_i$ 를 그대로 예측값으로 쓰는 완벽 적합 모형의 로그우도는 $\ell_{\text{sat}}(p_i) = n_i[p_i \log p_i + (1 - p_i)\log(1 - p_i)]$ 입니다.

    3. **로그우도 차이의 2배로 이탈도 정의**: $\ell_{\text{sat}}(p_i) - \ell(\hat{\pi}_i)$ 의 $2$ 배를 취하고 로그 성질 $\log a - \log b = \log(a/b)$ 를 적용합니다.

    $$
    D(p_i, \hat{\pi}_i) = 2\left[\ell_{\text{sat}}(p_i) - \ell(\hat{\pi}_i)\right] = 2n_i\left[p_i\log\left(\frac{p_i}{\hat{\pi}_i}\right) + (1 - p_i)\log\left(\frac{1 - p_i}{1 - \hat{\pi}_i}\right)\right]
    $$

    4. **KL 발산 및 최대우도와의 연결**: 베르누이 분포 $\mathrm{Bern}(p_i)$ 와 $\mathrm{Bern}(\hat{\pi}_i)$ 사이의 KL 발산이 정확히 $p_i\log\frac{p_i}{\hat{\pi}_i} + (1-p_i)\log\frac{1-p_i}{1-\hat{\pi}_i} \ge 0$ 이므로, $D(p_i, \hat{\pi}_i) = 2n_i\,\mathbb{D}_{\mathrm{KL}}(\mathrm{Bern}(p_i)\,\|\,\mathrm{Bern}(\hat{\pi}_i))$ 입니다. 또한 $\ell_{\text{sat}}(p_i)$ 는 모형 모수에 의존하지 않는 상수이므로, $\sum_i D(p_i, \hat{\pi}_i)$ 를 최소화하는 것은 $\sum_i \ell(\hat{\pi}_i)$ 를 최대화하는 것과 완전히 같습니다.

    5. **한 줄 직관**: 이항 이탈도는 "가장 잘 맞춘 가상의 모형 대비 현재 모형이 얼마나 우도를 손해 보았는가"를 $0$ 이상의 거리($\approx$ 표본 수 $\times$ KL 발산의 $2$ 배)로 나타낸 오차 지표입니다.

    - **관련 기초 문서**: [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [정보 이론](../information-theory/index.md)

---

## 8.2 일반화 선형 모형 (Generalized Linear Models)

넬더와 웨더번(Nelder & Wedderburn 1972)이 정립한 <strong>일반화 선형 모형(GLM)</strong>은 정규, 푸아송, 이항, 감마 분포를 하나의 단일 모수 지수족으로 통합합니다.

$$
f_\lambda(y) = e^{\lambda y - \gamma(\lambda)} f_0(y)
$$

선형 예측자 $\boldsymbol{\lambda} = \boldsymbol{X}\boldsymbol{\alpha}$($\boldsymbol{X}$는 $N \times p$ 구조 행렬)를 설정하면 전체 표본의 결합 밀도 역시 지수족이 되며, $p$차원 충분통계량은 $\boldsymbol{z} = \boldsymbol{X}'\boldsymbol{y}$입니다.

$$
f_{\boldsymbol{\alpha}}(\boldsymbol{y}) = e^{\boldsymbol{\alpha}'\boldsymbol{z} - \psi(\boldsymbol{\alpha})} f_0(\boldsymbol{y})
$$

로그우도 함수는 오목(concave)하므로 다음 점수 방정식(score equation)을 푸는 수치 최적화(반복 가중 최소제곱)로 유일한 최대우도추정량 $\hat{\boldsymbol{\alpha}}$를 구합니다.

$$
\boldsymbol{X}'\left[\boldsymbol{y} - \boldsymbol{\mu}(\hat{\boldsymbol{\alpha}})\right] = \boldsymbol{0}, \qquad \hat{\boldsymbol{\alpha}} \;\dot{\sim}\; \left(\boldsymbol{\alpha},\, \left(\boldsymbol{X}'\boldsymbol{\Sigma}(\boldsymbol{\alpha})\boldsymbol{X}\right)^{-1}\right)
$$

??? note "수식 배경과 전개: GLM 점수 방정식과 반복 가중 최소제곱(IRLS) 유도"

    - **기호와 배경**: $\boldsymbol{X}$ 는 $N$ 개 표본과 $p$ 개 설명변수를 담은 $N \times p$ 행렬($i$ 번째 행이 $\boldsymbol{x}_i'$), $\boldsymbol{\alpha}$ 는 $p$ 차원 회귀계수 벡터, $\boldsymbol{\lambda} = \boldsymbol{X}\boldsymbol{\alpha}$ 는 선형 예측자입니다. 위첨자 $'$ 는 전치행렬($\top$)을, $\dot{\gamma}(\lambda)$ 와 $\ddot{\gamma}(\lambda)$ 는 함수 $\gamma(\lambda)$ 의 1차·2차 도함수를 뜻합니다. $\nabla_{\boldsymbol{\alpha}}$ 는 벡터 $\boldsymbol{\alpha}$ 에 대한 편미분(그래디언트)이며, $\boldsymbol{\Sigma}(\boldsymbol{\alpha})$ 는 각 관측치의 분산 $\sigma_i^2$ 를 대각선에 놓은 $N \times N$ 대각행렬입니다. 정규분포를 넘어 포아송·이항·감마 분포까지 모두 같은 형태의 연립방정식으로 최대우도추정량을 푸는 이유를 보여 줍니다.

    - **단계별 전개**:

    1. **전체 표본의 로그우도 쓰기**: $N$ 개 관측치가 독립이므로 지수족 밀도 $f_{\lambda_i}(y_i) = e^{\lambda_i y_i - \gamma(\lambda_i)}f_0(y_i)$ 의 곱에 로그를 취하면 합이 됩니다($\lambda_i = \boldsymbol{x}_i'\boldsymbol{\alpha}$).

    $$
    \ell(\boldsymbol{\alpha}) = \sum_{i=1}^N \left[\lambda_i y_i - \gamma(\lambda_i) + \log f_0(y_i)\right]
    $$

    2. **지수족 누적생성함수의 미분 성질 대입**: 5장에서 확인했듯 지수족에서는 1차 도함수 $\dot{\gamma}(\lambda_i) = E[y_i] = \mu_i$ 가 평균이고, 2차 도함수 $\ddot{\gamma}(\lambda_i) = \mathrm{Var}(y_i) = \sigma_i^2$ 가 분산입니다.

    3. **1차 미분(점수 방정식) 구하기**: 연쇄법칙(chain rule)으로 $\ell(\boldsymbol{\alpha})$ 를 각 성분 $\alpha_j$ 로 미분하면 $\frac{\partial \lambda_i}{\partial \alpha_j} = x_{ij}$ 입니다.

    $$
    \frac{\partial \ell(\boldsymbol{\alpha})}{\partial \alpha_j} = \sum_{i=1}^N \left[y_i - \dot{\gamma}(\lambda_i)\right]x_{ij} = \sum_{i=1}^N (y_i - \mu_i)x_{ij} = 0
    $$

    이를 모든 $j = 1, \dots, p$ 에 대해 벡터로 묶으면 $\nabla_{\boldsymbol{\alpha}}\ell(\boldsymbol{\alpha}) = \boldsymbol{X}'[\boldsymbol{y} - \boldsymbol{\mu}(\boldsymbol{\alpha})] = \boldsymbol{0}$ 이 됩니다.

    4. **2차 미분(헤시안)과 오목성·IRLS·점근 분산**: 한 번 더 $\boldsymbol{\alpha}$ 로 미분하면 $\frac{\partial \mu_i}{\partial \boldsymbol{\alpha}} = \ddot{\gamma}(\lambda_i)\boldsymbol{x}_i = \sigma_i^2 \boldsymbol{x}_i$ 이므로, 헤시안(및 피셔 정보행렬 $\mathcal{I} = -H$)을 얻습니다.

    $$
    H(\boldsymbol{\alpha}) = \frac{\partial^2 \ell}{\partial \boldsymbol{\alpha}\,\partial \boldsymbol{\alpha}'} = -\sum_{i=1}^N \sigma_i^2 \boldsymbol{x}_i \boldsymbol{x}_i' = -\boldsymbol{X}'\boldsymbol{\Sigma}(\boldsymbol{\alpha})\boldsymbol{X}
    $$

    분산 $\sigma_i^2 \ge 0$ 이므로 $H(\boldsymbol{\alpha})$ 는 항상 음의 준정부호(로그우도가 오목함수)이며, $\sigma_i^2 > 0$ 이고 $\boldsymbol{X}$ 의 열들이 선형 독립이면 음의 정부호가 되어 최댓값이 존재할 때 유일합니다. 뉴턴–랩슨 갱신식 $\boldsymbol{\alpha}^{\text{new}} = \boldsymbol{\alpha} - H^{-1}\nabla\ell = \boldsymbol{\alpha} + (\boldsymbol{X}'\boldsymbol{\Sigma}\boldsymbol{X})^{-1}\boldsymbol{X}'(\boldsymbol{y} - \boldsymbol{\mu})$ 는 가중치 $\boldsymbol{\Sigma}$ 를 바꿔 가며 푸는 <strong>반복 가중 최소제곱(IRLS)</strong>이며, 역정보행렬 $\mathcal{I}^{-1} = (\boldsymbol{X}'\boldsymbol{\Sigma}\boldsymbol{X})^{-1}$ 이 $\hat{\boldsymbol{\alpha}}$ 의 점근 공분산이 됩니다.

    5. **한 줄 직관**: GLM의 우도 방정식은 "예측 오차 $\boldsymbol{y} - \boldsymbol{\mu}$ 가 설명변수 $\boldsymbol{X}$ 와 직교한다"는 최소제곱의 기하학을 지수족 전체로 확장하며, 분산 $\boldsymbol{\Sigma}$ 로 가중치를 조절해 반복 계산으로 해를 찾습니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [볼록 최적화](../convex-optimization/index.md)

기댓값 $\mu = \dot{\gamma}(\lambda)$로 지수족 밀도를 다시 쓰면 <strong>호프딩 보조정리(Hoeffding's lemma)</strong>가 성립합니다.

$$
f_\mu(y) = f_y(y)\,e^{-D(y, \mu)/2}
$$

??? note "수식 배경과 전개: 지수족에서의 호프딩 보조정리와 이탈도 표현 유도"

    - **기호와 배경**: $\mu = \dot{\gamma}(\lambda)$ 는 모형 평균, $\lambda(\mu)$ 는 평균이 $\mu$ 가 되도록 만드는 자연 모수(역함수 $\dot{\gamma}^{-1}(\mu)$), $f_\mu(y)$ 는 기댓값 $\mu$ 로 매개변수화한 지수족 밀도입니다. 특히 $f_y(y)$ 는 평균 자리에 관측값 $y$ 자체를 넣은(즉 $\mu = y$, 포화 모형) 밀도 값이며, $D(y, \mu)$ 는 관측치 $y$ 와 모형 평균 $\mu$ 사이의 이탈도입니다. $e^{a} = \exp(a)$ 는 지수함수입니다. 이 항등식은 모든 지수족 분포의 밀도를 "최대 밀도 $\times$ 이탈도 감쇠 항"으로 통일해 줍니다.

    - **단계별 전개**:

    1. **자연 모수 $\lambda(\mu)$ 로 밀도 표현**: 지수족 밀도를 평균 $\mu$ 의 함수로 다시 씁니다.

    $$
    f_\mu(y) = \exp\left\{\lambda(\mu) y - \gamma(\lambda(\mu))\right\} f_0(y)
    $$

    2. **포화 밀도 $f_y(y)$ 의 최댓값 성질**: 고정된 $y$ 에 대해 $\log f_\mu(y)$ 를 $\lambda$ 로 미분하면 $y - \dot{\gamma}(\lambda) = y - \mu$ 입니다. 따라서 $\mu = y$, 즉 $\lambda = \lambda(y)$ 일 때 밀도 $f_\mu(y)$ 가 최대가 되며, 그 최댓값이 $f_y(y) = \exp\{\lambda(y)y - \gamma(\lambda(y))\}f_0(y)$ 입니다.

    3. **이탈도 $D(y, \mu)$ 정의와 대입**: 이탈도는 포화 로그밀도와 모형 로그밀도 차이의 $2$ 배로 정의합니다.

    $$
    D(y, \mu) = 2\log\frac{f_y(y)}{f_\mu(y)} = 2\left[\left(\lambda(y) - \lambda(\mu)\right)y - \left(\gamma(\lambda(y)) - \gamma(\lambda(\mu))\right)\right] \ge 0
    $$

    4. **양변 정리 및 지수 취하기**: 위 식을 $-\frac{1}{2}D(y, \mu) = \log f_\mu(y) - \log f_y(y)$ 로 고쳐 쓴 뒤, 양변에 지수함수($\exp$)를 취하면 본문 항등식이 나옵니다.

    $$
    \log f_\mu(y) = \log f_y(y) - \frac{D(y, \mu)}{2} \implies f_\mu(y) = f_y(y)\,e^{-D(y, \mu)/2}
    $$

    예를 들어 표준정규분포 $\mathcal{N}(\mu, 1)$ 에서는 $f_\mu(y)/f_y(y) = e^{-(y-\mu)^2/2}$ 이므로 $D(y, \mu) = (y - \mu)^2$ 이 되어 친숙한 제곱오차와 정확히 일치합니다.

    5. **한 줄 직관**: 호프딩 보조정리 덕분에 어떤 지수족 GLM을 쓰든 "우도를 최대화하는 문제"가 곧 "이탈도의 합 $\sum D(y_i, \mu_i)$ 를 최소화하는 문제"로 바뀌어 정규분포의 최소제곱과 똑같은 직관으로 다룰 수 있습니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [정보 이론](../information-theory/index.md)

따라서 모든 GLM에서 최대우도추정량을 구하는 일은 총 이탈도 $\sum_{i=1}^N D(y_i, \mu_i(\boldsymbol{\alpha}))$를 최소화하는 일과 동치입니다. 통계 모형화는 정확한 계산이 가능한 정규 이론에서 시작해 부분적으로 정확한 지수족(GLM)을 거쳐 점근 이론에 의존하는 일반 모형으로 넓어집니다.

---

## 8.3 푸아송 회귀 (Poisson Regression)

도수 데이터 $y_i \sim \mathrm{Poi}(\mu_i)$에는 로그 연결함수 $\lambda_i = \log \mu_i = \boldsymbol{x}_i'\boldsymbol{\alpha}$를 결합한 **푸아송 회귀**를 적용합니다. 로와 스필라(Loh & Spillar 1988)의 은하수 관측 데이터는 486개 은하를 적색편이 로그값 $r$($1.22 \le r \le 3.32$)과 겉보기 등급 $m$($17.2 \le m \le 21.5$)의 $18 \times 15 = 270$개 격자에 담았습니다.

기하학적 절단(spatial truncation) 효과를 반영하기 위해 $\boldsymbol{X} = [\boldsymbol{r}, \boldsymbol{m}, \boldsymbol{r}^2, \boldsymbol{r}\boldsymbol{m}, \boldsymbol{m}^2]$의 2차 다항식 구조 행렬로 절단 이변량 정규분포를 적합할 수 있습니다. 적합도는 이탈도 잔차 $Z_{jk} = \mathrm{sign}(y_{jk} - \hat{\mu}_{jk}) D(y_{jk}, \hat{\mu}_{jk})^{1/2}$의 제곱합으로 점검합니다. 관측된 총합은 $\sum Z_{jk}^2 = 610$으로, 모형이 맞을 때 기대되는 자유도 기준값 $270$보다 훨씬 커서 고차항이 더 필요함을 시사합니다.

---

## 8.4 회귀 트리 (Regression Trees)

회귀 규칙 $r_{\boldsymbol{d}}(x)$는 크게 예측(prediction), 기댓값 곡면 $S = \{E(y \mid x)\}$ 추정(estimation), 그리고 설명(explanation)의 세 가지 목적으로 쓰입니다. 브레이먼 등(Breiman et al. 1984)의 <strong>회귀 트리(CART)</strong>는 변수의 구간을 반복적으로 이진 분할(recursive partitioning)합니다.

노드 $k$의 관측치 $N_k$개를 특정 변수 임계값으로 왼쪽($N_{kl}$, 평균 $m_{kl}$)과 오른쪽($N_{kr}$, 평균 $m_{kr}$)으로 나눌 때, 두 하위 노드의 잔차 제곱합 합계 $s_{k,\text{left}}^2 + s_{k,\text{right}}^2$를 최소화하는 분할을 택합니다. 이는 다음 분산 감소량을 최대화하는 것과 같습니다.

$$
\frac{N_{kl} N_{kr}}{N_k}(m_{kl} - m_{kr})^2
$$

??? note "수식 배경과 전개: 회귀 트리(CART) 분할 기준과 분산 감소량 항등식 유도"

    - **기호와 배경**: $N_k$ 는 현재 노드 $k$ 에 들어 있는 전체 데이터 수, $N_{kl}$ 과 $N_{kr}$ 은 분할 후 왼쪽($L$)·오른쪽($R$) 하위 노드에 배정된 데이터 수($N_k = N_{kl} + N_{kr}$)입니다. $m_k, m_{kl}, m_{kr}$ 은 각각 부모·왼쪽·오른쪽 노드 반응값 $y_i$ 의 평균이고, $s_k^2, s_{k,\text{left}}^2, s_{k,\text{right}}^2$ 는 각 노드 내부의 잔차 제곱합($\sum (y_i - \text{평균})^2$)입니다. 회귀 트리가 모든 후보 분할점마다 제곱합을 처음부터 다시 계산하지 않고, 왜 두 하위 노드의 평균 차이 제곱만으로 최적 분할을 빠르게 찾을 수 있는지 대수적으로 확인합니다.

    - **단계별 전개**:

    1. **부모 노드의 전체 제곱합과 평균 관계**: 부모 노드 평균 $m_k$ 는 두 하위 노드 평균의 가중평균 $m_k = \frac{N_{kl}m_{kl} + N_{kr}m_{kr}}{N_k}$ 이며, 분할 전 잔차 제곱합은 $s_k^2 = \sum_{i \in L}(y_i - m_k)^2 + \sum_{i \in R}(y_i - m_k)^2$ 입니다.

    2. **왼쪽 노드 제곱합 분해(ANOVA 항등식)**: $y_i - m_k = (y_i - m_{kl}) + (m_{kl} - m_k)$ 로 쪼개 제곱합니다.

    $$
    \sum_{i \in L}(y_i - m_k)^2 = \sum_{i \in L}(y_i - m_{kl})^2 + 2(m_{kl} - m_k)\underbrace{\sum_{i \in L}(y_i - m_{kl})}_{=\,0} + N_{kl}(m_{kl} - m_k)^2 = s_{k,\text{left}}^2 + N_{kl}(m_{kl} - m_k)^2
    $$

    편차의 합 $\sum_{i \in L}(y_i - m_{kl})$ 은 평균 정의상 $0$ 이므로 교차항이 사라집니다. 오른쪽 노드 $R$ 에 대해서도 똑같이 $\sum_{i \in R}(y_i - m_k)^2 = s_{k,\text{right}}^2 + N_{kr}(m_{kr} - m_k)^2$ 이 성립합니다.

    3. **하위 평균과 부모 평균의 차이를 $m_{kl} - m_{kr}$ 로 표현**: $m_k = \frac{N_{kl}m_{kl} + N_{kr}m_{kr}}{N_k}$ 와 $N_k = N_{kl} + N_{kr}$ 를 대입해 정리합니다.

    $$
    m_{kl} - m_k = \frac{(N_{kl} + N_{kr})m_{kl} - (N_{kl}m_{kl} + N_{kr}m_{kr})}{N_k} = \frac{N_{kr}}{N_k}(m_{kl} - m_{kr})
    $$

    마찬가지로 $m_{kr} - m_k = -\frac{N_{kl}}{N_k}(m_{kl} - m_{kr})$ 입니다.

    4. **분산 감소량 공식 완성**: 두 노드의 결과를 더하고 $s_k^2 - (s_{k,\text{left}}^2 + s_{k,\text{right}}^2)$ 을 구합니다.

    $$
    s_k^2 - \left(s_{k,\text{left}}^2 + s_{k,\text{right}}^2\right) = N_{kl}\left(\frac{N_{kr}}{N_k}\right)^2 (m_{kl} - m_{kr})^2 + N_{kr}\left(\frac{N_{kl}}{N_k}\right)^2 (m_{kl} - m_{kr})^2 = \frac{N_{kl}N_{kr}(N_{kr} + N_{kl})}{N_k^2}(m_{kl} - m_{kr})^2 = \frac{N_{kl}N_{kr}}{N_k}(m_{kl} - m_{kr})^2
    $$

    부모 노드의 $s_k^2$ 는 분할 후보와 무관한 상수이므로, 하위 제곱합의 합 $s_{k,\text{left}}^2 + s_{k,\text{right}}^2$ 을 최소화하는 일은 곧 위 분산 감소량을 최대화하는 일과 동치입니다.

    5. **한 줄 직관**: 분할로 줄어드는 오차 크기는 "두 집단의 크기가 비슷할수록($N_{kl}N_{kr}/N_k$ 가 클수록), 그리고 두 집단의 평균 차이가 클수록($(m_{kl} - m_{kr})^2$ 이 클수록)" 커집니다.

    - **관련 기초 문서**: [17장. 랜덤 포레스트와 부스팅](17-random-forests-boosting.md), [확률론](../probability/index.md)

스팸 데이터에 7개의 말단 노드를 가진 분류 트리를 적합하면, 정상 메일(`ham`)의 오분류율은 $5.2\%$, 스팸 메일(`spam`)의 오분류율은 $17.4\%$로 나타납니다. 트리는 비모수적이며 규칙을 직관적으로 설명하기 쉽다는 장점이 있습니다. 반면 예측 곡면 $\hat{S}$가 계단형 불연속 함수가 되어 매끄러운 추정에 불리하고, 데이터의 작은 변화에도 트리 구조가 크게 흔들려 분산이 높다는 한계가 있습니다. 이 약점은 17장의 배깅, 랜덤 포레스트, 부스팅으로 해결됩니다.

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **로지스틱 회귀** | 이항 반응변수에 로짓 연결함수 $\lambda = \log\{\pi/(1-\pi)\}$ 적용 | Xilathon $\mathrm{LD}_{50} = 5.69$, `spam` $N=4{,}601$ |
| **GLM과 이탈도** | 지수족 분포와 선형 예측자 결합, 총 이탈도 최소화 | $f_\mu(y) = f_y(y)e^{-D(y,\mu)/2}$ |
| **푸아송 회귀** | 로그 연결함수로 빈도·도수 모형화 | 은하 $486$개($270$격자), $\sum Z_{jk}^2 = 610$ |
| **회귀 트리(CART)** | 재귀적 이진 분할로 영역별 상수 적합 | `spam` 7노드: `ham` $5.2\%$, `spam` $17.4\%$ 오차 |

8장에서는 완전하게 관측된 반응변수를 다루는 회귀 모형을 살펴보았습니다. 9장에서는 추적 관찰 도중 이탈하여 일부 정보가 가려진 **중도절단 데이터**를 다루는 생존 분석과 불완전 데이터 최대우도추정 알고리즘인 **EM 알고리즘**을 공부합니다.
