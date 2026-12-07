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

사전분포의 모수 $(M, A)$를 모를 때는 주변분포 $x_i \sim \mathcal{N}(M, A + 1)$에서 이를 추정합니다. 표본평균 $\hat{M} = \bar{x}$를 쓰고, 제곱합 $S = \sum_{i=1}^N (x_i - \bar{x})^2 \sim (A + 1)\chi^2_{N-1}$의 성질을 이용하면 $N > 3$일 때 $B$의 비편향 추정량 $\hat{B} = 1 - (N - 3) / S$를 얻습니다. 이를 결합한 식이 **제임스–스타인 추정량**입니다.

$$
\hat{\mu}_i^{\text{JS}} = \bar{x} + \left(1 - \frac{N - 3}{S}\right)(x_i - \bar{x}), \qquad S = \sum_{i=1}^N (x_i - \bar{x})^2
$$

정규 베이즈 모형 아래서 제임스–스타인 추정량의 총 제곱오차 위험은 다음과 같습니다.

$$
E\left\{\|\hat{\boldsymbol{\mu}}^{\text{JS}} - \boldsymbol{\mu}\|^2\right\} = NB + 3(1 - B)
$$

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

변환된 값에 제임스–스타인 추정량을 적용하면 수축 계수 $\hat{B} = 0.34$를 얻습니다. 예측 결과를 남은 시즌 실제 타율과 비교한 총 제곱예측오차는 다음과 같습니다.

- 최대우도추정량(MLE): $0.0425$
- 전체 평균 예측($\hat{\mu}_i^{\text{NULL}} = \bar{x}$): $0.0266$
- 제임스–스타인 추정량(JS): $0.0218$

제임스–스타인 추정량은 MLE에 비해 총 제곱예측오차를 약 절반으로 줄였습니다. 수축이 작동하는 이유는 MLE가 실제 모수보다 과분산되어 있기 때문입니다. $E\{\sum x_i^2\} = N(A + 1)$은 실제 $E\{\sum \mu_i^2\} = NA$보다 큽니다. 반면 베이즈 및 JS 추정량은 $E\{\sum (\hat{\mu}_i^{\text{Bayes}})^2\} = NA \cdot \frac{A}{A+1}$로 의도적인 **과수축(overshrinkage)**을 수행하여 제곱오차를 최소화합니다.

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

7장에서는 모든 사례를 동등하게 묶어 평균으로 수축하는 방법을 다루었습니다. 8장에서는 공변량(설명변수)을 통해 "어떤 다른 사례가 현재 사례와 가까운지"를 구조화하는 **일반화 선형 모형(GLM)**과 **회귀 트리**로 나아갑니다.
