---
title: 교차 검증과 Cp 예측 오차 추정
tags:
  - math
  - statistical-inference
  - cross-validation
  - cp
  - prediction-error
---

# 12. 교차 검증과 Cp 예측 오차 추정

예측은 21세기 데이터 과학의 핵심 과제입니다.
예측 문제에는 두 가지 질문이 따릅니다.
하나는 효과적인 **예측 규칙**(prediction rule)을 만드는 알고리즘적 질문이고, 다른 하나는 그 규칙의 **예측 정확도**를 추정하는 추론적 질문입니다.
이 장은 1970년대에 정립된 두 가지 예측 오차 추정 체계, 즉 비모수적인 **교차 검증**(cross-validation)과 모형 기반의 **공분산 페널티**(covariance penalty, $C_p$, AIC, SURE)를 다룹니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 12: Cross-Validation and $C_p$ Estimates of Prediction Error (p. 208–232)

## 12.1 예측 규칙과 실제 예측 오차

훈련 집합 $d = \{(x_i, y_i),\, i = 1, 2, \ldots, N\}$ 이 미지의 분포 $F$ 에서 독립 항등 추출되었다고 가정합니다.
훈련 집합으로 만든 예측 규칙 $r_d(x)$ 는 새로운 입력 $x$ 에 대해 예측값 $\hat{y} = r_d(x)$ 를 출력합니다.
예측과 실제 반응 사이의 불일치 $D(y, \hat{y})$ 로는 회귀의 제곱 오차 $(y - \hat{y})^2$ 나 분류의 $0\text{–}1$ 오차 $\mathbb{I}(y \neq \hat{y})$ 를 주로 씁니다.

고정된 규칙 $r_d$ 의 **실제 예측 오차**(true error rate) $\mathrm{Err}_d$ 는 $d$ 와 독립인 새 표본 $(x_0, y_0) \sim F$ 에 대한 기댓값으로 정의합니다.

$$
\mathrm{Err}_d = E_F\big\{D(y_0,\, r_d(x_0))\big\}
$$

초신성(supernova) 데이터는 $N = 39$ 개의 Ia형 초신성에 대해 스펙트럼 에너지 $p = 10$ 개($x_i$)와 절대 등급($y_i \sim \mathcal{N}(\mu_i, 1)$)을 관측한 자료입니다.
라쏘(lasso) 회귀로 예측 규칙 $\hat{y}_0 = x_0^\top \tilde{\beta}(\lambda)$ 를 적합하면(7개 변수 선택), 훈련 집합의 **겉보기 오차**(apparent error)는 $\mathrm{err} = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2 = 0.720$ 이고 $R^2 = 1 - 0.720/3.91 = 0.816$ 입니다.
그러나 $r_d$ 가 $y_i$ 에 맞추어 선택되었기 때문에 $\mathrm{err}$ 는 $\mathrm{Err}_d$ 를 과소평가합니다.

한편 예측과 모수 추정은 비슷하지만 같지 않습니다.
베이즈 모형 $\mu_i \sim \mathcal{N}(0, A)$, $x_i \mid \mu_i \sim \mathcal{N}(\mu_i, 1)$ 에서 수축 추정량 $\hat{\mu}_i = B x_i$ ($B = A/(A+1)$)는 추정뿐 아니라 새로운 관측치 $y_i \sim \mathcal{N}(\mu_i, 1)$ 의 예측에서도 최적 오차 $B + 1$ 을 달성합니다(MLE는 $2$).
또한 $x_i \sim \mathcal{N}(\mu, 1)$ ($i = 1, \ldots, 25$)에서 표본 평균 $\bar{x}$ 와 중앙값 $\tilde{x}$ 의 추정 분산 비는 $\mathrm{var}(\tilde{x})/\mathrm{var}(\bar{x}) = 1.57$ 이지만, 새 관측치 1개($N_0 = 1$)를 예측할 때 제곱 오차 비는 $1.02$ 에 불과합니다.
단일 관측치의 노이즈가 오차를 지배하기 때문이며, 미래 표본 수 $N_0$ 가 $10, 100, 1000, \infty$ 로 커질수록 비가 $1.16, 1.46, 1.56, 1.57$ 로 올라 추정 문제에 가까워집니다.

??? note "수식 배경과 전개: 예측 오차 분해($B+1$ vs $2$)와 미래 표본 수 $N_0$ 의 영향"

    **기호와 배경**

    모수 $\mu$ 를 추정하는 오차와 미래 관측치 $y_0$ 를 예측하는 오차는 비슷해 보이지만, 예측에는 피할 수 없는 새 데이터의 무작위 잡음(irreducible noise)이 한 겹 더 얹힙니다.

    - $\mu_i$: 관측치 뒤에 숨어 있는 참 평균(신호)입니다.
    - $x_i,\, y_i$: 각각 과거에 관측한 훈련 값과 미래에 맞혀야 할 새 값입니다.
    - $\mathcal{N}(m, v)$: 평균이 $m$ 이고 분산이 $v$ 인 정규분포입니다.
    - $B = \frac{A}{A + 1}$: 사전 분산 $A$ 와 관측 잡음 분산 $1$ 의 비율로 결정되는 베이즈 수축 계수($0 < B < 1$)입니다.
    - $N_0$: 미래에 예측해야 할 새 관측치들의 평균 표본 수입니다.
    - $E\{\cdot\},\, \mathrm{var}(\cdot)$: 각각 확률변수의 기댓값(평균)과 분산입니다.

    **단계별 전개**

    **1) 예측 오차의 기본 분해: 추정 오차 + 새 잡음**

    새 관측치를 $y_i = \mu_i + \varepsilon_i$ (여기서 새 잡음 $\varepsilon_i \sim \mathcal{N}(0, 1)$ 은 훈련 데이터 $x_i$ 와 독립)로 씁니다. 추정치 $\hat{\mu}_i$ 가 $x_i$ 만 사용해 계산되었다면 $(\mu_i - \hat{\mu}_i)$ 와 $\varepsilon_i$ 는 독립이고 $E\{\varepsilon_i\} = 0$ 이므로 교차항이 $0$ 이 됩니다.

    $$
    E\big\{(y_i - \hat{\mu}_i)^2\big\} = E\big\{((\mu_i - \hat{\mu}_i) + \varepsilon_i)^2\big\} = E\big\{(\mu_i - \hat{\mu}_i)^2\big\} + 2\,E\big\{(\mu_i - \hat{\mu}_i)\varepsilon_i\big\} + E\{\varepsilon_i^2\} = E\big\{(\mu_i - \hat{\mu}_i)^2\big\} + 1
    $$

    **2) 수축 추정량($B + 1$) 대 최대우도추정량($2$)**

    베이즈 모형 $\mu_i \sim \mathcal{N}(0, A)$, $x_i \mid \mu_i \sim \mathcal{N}(\mu_i, 1)$ 에서 $x_i$ 를 본 뒤 $\mu_i$ 의 사후분포는 $\mu_i \mid x_i \sim \mathcal{N}(B x_i, B)$ 입니다(사후 정밀도 $\frac{1}{A} + 1 = \frac{A+1}{A} = \frac{1}{B}$ 의 역수가 사후분산 $B$). 따라서 수축 추정량 $\hat{\mu}_i = B x_i$ 의 추정 오차는 $E\{(\mu_i - B x_i)^2\} = B$ 이고, 여기에 새 잡음 $1$ 을 더하면 예측 오차 $B + 1$ 을 얻습니다. 반면 MLE $\hat{\mu}_i = x_i$ 는 $\mu_i - x_i \sim \mathcal{N}(0, 1)$ 이므로 추정 오차가 $1$, 예측 오차는 $1 + 1 = 2$ 가 됩니다.

    **3) 미래 표본 수 $N_0$ 에 따른 평균 vs 중앙값의 제곱 오차 비**

    $n = 25$ 표본에서 $\mathrm{var}(\bar{x}) = 1/25 = 0.04$, 중앙값 분산은 $\mathrm{var}(\tilde{x}) \approx 1.57 \times 0.04 = 0.0628$ 입니다. 미래 관측치 $N_0$ 개의 평균 $\bar{y}_0 \sim \mathcal{N}(\mu, 1/N_0)$ 을 예측할 때의 제곱 오차는 $\frac{1}{N_0} + \mathrm{var}(\hat{\mu})$ 이므로 두 추정량의 오차 비는 다음과 같습니다.

    $$
    \frac{E\{(\bar{y}_0 - \tilde{x})^2\}}{E\{(\bar{y}_0 - \bar{x})^2\}} = \frac{1/N_0 + 0.0628}{1/N_0 + 0.04}
    $$

    $N_0 = 1$ 일 때는 $\frac{1.0628}{1.04} \approx 1.022$ 로 차이가 거의 없지만, $N_0 \to \infty$ 가 되면 $1/N_0 \to 0$ 이 되어 순수 추정 분산 비 $0.0628 / 0.04 = 1.57$ 에 수렴합니다.

    한 줄 직관: **미래 $1$ 개를 맞힐 때는 미래 자체의 무작위 잡음($1$)이 커서 추정 방법 차이가 가려지지만, 평균을 여러 개 예측할수록 추정 정확도의 차이가 그대로 드러납니다.**

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md), [확률론](../probability/index.md)

## 12.2 교차 검증

독립 검증 집합 $d_{\mathrm{val}}$ 이 없을 때, **교차 검증**은 훈련 표본의 일부를 떼어 내어 검증 집합 역할을 대신하게 합니다.
전체 데이터를 $J$ 개 그룹으로 무작위 분할한 뒤 그룹 $j$ 를 제외한 $d_{(j)}$ 로 규칙 $r_{d_{(j)}}$ 를 적합해 그룹 $j$ 의 오차를 계산하는 $J$-겹 교차 검증 추정량은 다음과 같습니다(한 개씩 빼기 leave-one-out는 $J = N$ 인 특수한 경우입니다).

$$
\widehat{\mathrm{Err}}_{\mathrm{cv}} = \frac{1}{N}\sum_{i=1}^{N} D\big(y_i,\, \hat{y}_{(i)}\big), \qquad \hat{y}_{(i)} = r_{d_{(i)}}(x_i)
$$

??? note "수식 배경과 전개: 교차 검증 추정량 $\widehat{\mathrm{Err}}_{\mathrm{cv}}$ 가 평균 예측 오차의 거의 비편향 추정량인 이유"

    **기호와 배경**

    같은 데이터로 모형을 만들고 채점하면 시험지를 미리 보고 푸는 꼴이어서 점수가 부풀려집니다(과소평가된 겉보기 오차). 교차 검증은 채점할 문제 $(x_i, y_i)$ 를 아예 가린 채 모형을 훈련시켜 이 편향을 없앱니다.

    - $N$: 전체 훈련 데이터의 개수입니다.
    - $d_{(i)}$: $i$ 번째 점이 속한 검증 그룹을 제외한 나머지 훈련 데이터 집합입니다.
    - $r_{d_{(i)}}(x_i)$: $i$ 번째 점을 보지 않고 만든 예측 규칙으로 $x_i$ 를 예측한 값 $\hat{y}_{(i)}$ 입니다.
    - $D(y_i, \hat{y}_{(i)})$: 실제값 $y_i$ 와 교차 검증 예측값 $\hat{y}_{(i)}$ 사이의 불일치(제곱 오차 또는 $0\text{–}1$ 오차)입니다.
    - $E\{\cdot \mid d_{(i)}\}$: 훈련 부분 집합 $d_{(i)}$ 가 고정되었을 때의 조건부 기댓값입니다.

    **단계별 전개**

    전체 데이터를 크기 $m = N/J$ 인 $J$ 개 그룹으로 나누었다고 합시다. 각 관측치 $(x_i, y_i)$ 는 자신이 속한 그룹을 뺀 나머지 $N - m$ 개 표본 $d_{(i)}$ 와 **서로 독립**이며 동일한 모집단 분포 $F$ 에서 뽑혔습니다. 따라서 $d_{(i)}$ 를 고정한 채 $(x_i, y_i) \sim F$ 에 대해 기댓값을 취하면, 정의에 따라 크기 $N - m$ 인 훈련 집합이 만드는 규칙 $r_{d_{(i)}}$ 의 실제 예측 오차가 됩니다.

    $$
    E_{(x_i, y_i)}\Big\{D\big(y_i,\, r_{d_{(i)}}(x_i)\big) \;\Big|\; d_{(i)}\Big\} = E_F\Big\{D\big(y_0,\, r_{d_{(i)}}(x_0)\big)\Big\} = \mathrm{Err}_{d_{(i)}}
    $$

    이제 $d_{(i)}$ 의 무작위성까지 포함해 전체 기댓값(반복 기댓값 법칙)을 취하고 $i = 1, \dots, N$ 에 대해 평균을 내면 다음과 같습니다.

    $$
    E\big\{\widehat{\mathrm{Err}}_{\mathrm{cv}}\big\} = \frac{1}{N}\sum_{i=1}^N E\Big\{D\big(y_i,\, r_{d_{(i)}}(x_i)\big)\Big\} = \frac{1}{N}\sum_{i=1}^N E\big\{\mathrm{Err}_{d_{(i)}}\big\} = E\big\{\mathrm{Err}_{d_{\mathrm{sub}}}\big\}
    $$

    여기서 $d_{\mathrm{sub}}$ 는 표본 크기 $N(1 - 1/J)$ 인 무작위 훈련 집합입니다. $J$ 가 크면(예: $J = 10$ 또는 $J = N$) $N(1 - 1/J)$ 가 $N$ 과 거의 같으므로 $E\{\widehat{\mathrm{Err}}_{\mathrm{cv}}\} \approx E\{\mathrm{Err}_d\}$ 가 됩니다. 다만 우변은 특정 데이터 $d$ 가 고정된 $\mathrm{Err}_d$ 가 아니라 모든 가능한 훈련 집합에 대한 **평균** $E\{\mathrm{Err}_d\}$ 이므로, 주어진 한 데이터 $d$ 안에서는 $\mathrm{Err}_d$ 와 상관관계가 낮거나 음수($-0.175$)일 수도 있습니다.

    한 줄 직관: **교차 검증은 '내 손에 있는 이 특정 모형'의 오차보다 '이 학습 알고리즘이 크기 $N(1-1/J)$ 데이터에서 평균적으로 내는 오차'를 편향 없이 추정합니다.**

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

초신성 데이터($N = 39$)에 13-겹(그룹 크기 3) 교차 검증을 적용하면 $\widehat{\mathrm{Err}}_{\mathrm{cv}} = 1.17$ 로 $\mathrm{err} = 0.72$ 보다 $62\%$ 크며, $R^2$ 는 $0.701$ 로 내려갑니다.
스팸 데이터($N = 4061, p = 57$)의 로지스틱 회귀에서는 $\mathrm{err} = 0.064$(오분류 295건)가 10-겹 교차 검증 후 $\widehat{\mathrm{Err}}_{\mathrm{cv}} = 0.069$ 로 $8\%$ 증가합니다.
`glmnet` 으로 라쏘 경로를 따라 모형을 선택하면 47개 변수를 쓸 때 최소 교차 검증 오차 $0.067$ 을 얻습니다.

다만 교차 검증에는 중요한 이론적 성질이 있습니다.
초신성 데이터에서 500회 부트스트랩 모의실험을 수행하면 평균적으로 $\mathrm{Err}^*$ 는 $1.02$, $\widehat{\mathrm{Err}}_{\mathrm{cv}}^*$ 는 $1.07$ 로 겉보기 오차 $\mathrm{err}^*$ 평균 $0.57$ 의 편향을 잘 보정합니다.
그러나 $\mathrm{Err}^*$ 와 $\widehat{\mathrm{Err}}_{\mathrm{cv}}^*$ 사이의 표본 상관계수는 $-0.175$ 로 음수입니다.
이는 $\widehat{\mathrm{Err}}_{\mathrm{cv}}$ 가 주어진 데이터 $d$ 로 만든 특정 규칙 $r_d$ 의 조건부 오차 $\mathrm{Err}_d$ 를 추적하기보다, **훈련 데이터 $d$ 까지 무작위로 변할 때 규칙 생성 알고리즘이 내는 평균 예측 오차**를 추정하는 빈도주의 추정량이기 때문입니다.

<figure markdown>
![겉보기 오차, 교차 검증, 공분산 페널티](images/ch12-cv-and-cp.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 모형 복잡도에 따른 훈련 오차와 예측 오차</span>

모형의 유효 자유도 $\mathrm{df}$ 가 커질수록 겉보기 오차 $\mathrm{err}$ 는 단조 감소하지만, 실제 예측 오차 $\mathrm{Err}$ 와 $C_p$, 교차 검증 추정치는 U자형으로 증가합니다.
두 곡선의 차이 $2\,\mathrm{cov}(\hat{\mu}, y)$ 가 겉보기 오차의 낙관성(optimism)입니다.
</figcaption>
</figure>

## 12.3 공분산 페널티: $C_p$, SURE, AIC

**공분산 페널티** 방법은 설명 변수 $x_i$ 를 고정된 값으로 보고, 반응 벡터가 모형 $y \sim (\mu, \sigma^2 I)$ 에서 생성된다고 가정합니다.
회귀 규칙 $\hat{\mu} = r(y)$ 로 새 관측치 $y_0 \sim (\mu, \sigma^2 I)$ 를 예측할 때, 표본 내(in-sample) 예측 오차 $\mathrm{Err}_i = E_0\{(y_{0i} - \hat{\mu}_i)^2\}$ 와 겉보기 오차 $\mathrm{err}_i = (y_i - \hat{\mu}_i)^2$ 사이에는 다음 핵심 보조정리가 성립합니다.

$$
E\{\mathrm{Err}_i\} = E\{\mathrm{err}_i\} + 2\,\mathrm{cov}(\hat{\mu}_i, y_i)
$$

즉, 겉보기 오차는 평균적으로 $2\,\mathrm{cov}(\hat{\mu}_i, y_i)$ 만큼 실제 예측 오차를 과소평가합니다.
여기서 $\mathrm{cov}(\hat{\mu}_i, y_i)$ 는 $y_i$ 가 자기 자신의 예측값 $\hat{\mu}_i$ 에 미치는 영향력을 측정합니다.
전체 오차 추정량은 다음과 같이 겉보기 오차에 공분산 페널티를 더한 형태입니다.

$$
\widehat{\mathrm{Err}} = \mathrm{err} + \frac{2}{N}\sum_{i=1}^{N}\widehat{\mathrm{cov}}(\hat{\mu}_i, y_i)
$$

??? note "수식 배경과 전개: 낙관성 정리 $E\{\mathrm{Err}_i\} = E\{\mathrm{err}_i\} + 2\,\mathrm{cov}(\hat{\mu}_i, y_i)$ 증명"

    **기호와 배경**

    모형이 훈련 반응값 $y_i$ 에 너무 민감하게 맞추어지면 $y_i$ 에 섞인 우연한 잡음까지 따라가게 되어 훈련 오차 $\mathrm{err}_i$ 가 인위적으로 줄어듭니다. 얼마나 줄어들었는지는 $y_i$ 와 자기 자신의 예측값 $\hat{\mu}_i$ 가 얼마나 같이 움직이는지(공분산)로 정확히 측정할 수 있습니다.

    - $\mu_i = E\{y_i\}$: $i$ 번째 지점의 잡음 없는 참 평균값입니다.
    - $y_i$: 평균이 $\mu_i$, 분산이 $\sigma^2$ 인 훈련 반응값입니다($E\{y_i - \mu_i\} = 0$, $E\{(y_i - \mu_i)^2\} = \sigma^2$).
    - $y_{0i}$: 같은 지점에서 새로 관측한 독립 검증 반응값으로, 역시 평균 $\mu_i$, 분산 $\sigma^2$ 을 갖지만 훈련 데이터 $y$ 와는 독립입니다.
    - $\hat{\mu}_i$: 훈련 데이터 $y$ 로 계산한 $i$ 번째 지점의 예측값입니다.
    - $\mathrm{cov}(\hat{\mu}_i, y_i) = E\{(\hat{\mu}_i - E\{\hat{\mu}_i\})(y_i - \mu_i)\}$: 훈련값 $y_i$ 가 바뀔 때 예측값 $\hat{\mu}_i$ 가 얼마나 함께 변하는지를 재는 공분산입니다.

    **단계별 전개**

    **1) 실제 예측 오차의 기댓값 $E\{\mathrm{Err}_i\}$ 전개**

    $(y_{0i} - \hat{\mu}_i)$ 안에 참 평균 $\mu_i$ 를 빼고 더해 두 덩어리로 나눈 뒤 제곱합니다.

    $$
    (y_{0i} - \hat{\mu}_i)^2 = \big((y_{0i} - \mu_i) - (\hat{\mu}_i - \mu_i)\big)^2 = (y_{0i} - \mu_i)^2 - 2(y_{0i} - \mu_i)(\hat{\mu}_i - \mu_i) + (\hat{\mu}_i - \mu_i)^2
    $$

    $y_{0i}$ 는 훈련 데이터와 독립이고 $E_0\{y_{0i} - \mu_i\} = 0$ 이므로 가운데 교차항의 기댓값은 $0$ 으로 사라집니다. 따라서 다음을 얻습니다.

    $$
    E\{\mathrm{Err}_i\} = E\big\{(y_{0i} - \hat{\mu}_i)^2\big\} = \sigma^2 + E\big\{(\hat{\mu}_i - \mu_i)^2\big\}
    $$

    **2) 겉보기 오차의 기댓값 $E\{\mathrm{err}_i\}$ 전개**

    같은 방식으로 $(y_i - \hat{\mu}_i)^2$ 에도 $\mu_i$ 를 빼고 더해 전개합니다.

    $$
    (y_i - \hat{\mu}_i)^2 = (y_i - \mu_i)^2 - 2(y_i - \mu_i)(\hat{\mu}_i - \mu_i) + (\hat{\mu}_i - \mu_i)^2
    $$

    이번에는 $\hat{\mu}_i$ 가 $y_i$ 를 보고 만들어졌으므로 가운데 교차항이 $0$ 이 되지 않습니다. $E\{y_i - \mu_i\} = 0$ 이므로 상수 $E\{\hat{\mu}_i\} - \mu_i$ 를 빼도 곱의 기댓값은 변하지 않아 교차항은 정확히 공분산이 됩니다.

    $$
    E\big\{(y_i - \mu_i)(\hat{\mu}_i - \mu_i)\big\} = E\big\{(y_i - \mu_i)(\hat{\mu}_i - E\{\hat{\mu}_i\})\big\} + \underbrace{(E\{\hat{\mu}_i\} - \mu_i)E\{y_i - \mu_i\}}_{=\,0} = \mathrm{cov}(\hat{\mu}_i, y_i)
    $$

    그러므로 겉보기 오차의 기댓값은 다음과 같습니다.

    $$
    E\{\mathrm{err}_i\} = \sigma^2 - 2\,\mathrm{cov}(\hat{\mu}_i, y_i) + E\big\{(\hat{\mu}_i - \mu_i)^2\big\}
    $$

    **3) 두 식 빼기**

    첫째 식 $E\{\mathrm{Err}_i\}$ 에서 둘째 식 $E\{\mathrm{err}_i\}$ 를 빼면 $\sigma^2$ 와 $E\{(\hat{\mu}_i - \mu_i)^2\}$ 가 모두 똑같이 소거됩니다.

    $$
    E\{\mathrm{Err}_i\} - E\{\mathrm{err}_i\} = 2\,\mathrm{cov}(\hat{\mu}_i, y_i) \implies E\{\mathrm{Err}_i\} = E\{\mathrm{err}_i\} + 2\,\mathrm{cov}(\hat{\mu}_i, y_i)
    $$

    $i = 1, \dots, N$ 에 대해 평균을 취하면 공분산 페널티 추정량 $\widehat{\mathrm{Err}} = \mathrm{err} + \frac{2}{N}\sum_{i=1}^N \widehat{\mathrm{cov}}(\hat{\mu}_i, y_i)$ 이 됩니다.

    한 줄 직관: **예측값이 자기 데이터 $y_i$ 와 닮아지는 만큼($\mathrm{cov}$) 훈련 오차는 줄어들고, 정확히 그 $2$ 배만큼 겉보기 오차가 실제 예측 오차보다 낙관적으로 작아집니다.**

    - **관련 기초 문서**: [확률론](../probability/index.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

이 틀에서 주요 고전·현대 기법들이 통일됩니다.

1. **맬로스 $C_p$ (선형 예측기)**: $\hat{\mu} = c + My$ 일 때 $\mathrm{cov}(\hat{\mu}, y) = \sigma^2 M$ 이므로 $\widehat{\mathrm{Err}} = \mathrm{err} + \frac{2\sigma^2}{N}\mathrm{tr}(M)$ 입니다.
   최소제곱 회귀(OLS)에서는 $\mathrm{tr}(M) = p$ 이며, 초신성 데이터($N = 39, \sigma^2 = 1, p = 10$)에서 $\widehat{\mathrm{Err}} = 0.719 + 0.513 = 1.23$ 입니다.
   라쏘($p = 7$)에서는 비영 계수 개수가 유효 자유도의 좋은 근사가 되어 $\widehat{\mathrm{Err}} = 0.720 + 0.359 = 1.08$ 을 얻습니다.
2. **일반 자유도 정의**: 임의의 회귀 규칙 $r(y)$ 의 유효 **자유도**(degrees of freedom)는 $\mathrm{df} = \frac{1}{\sigma^2}\sum_{i=1}^N \widehat{\mathrm{cov}}(\hat{\mu}_i, y_i)$ 로 정의합니다.
3. **SURE (스타인의 비편향 위험 추정량)**: 정규 모형 $y \sim \mathcal{N}_N(\mu, \sigma^2 I)$ 에서 미분 가능한 규칙 $r(y)$ 에 대해 부분적분으로 $\mathrm{cov}(\hat{\mu}_i, y_i) = \sigma^2 E\{\partial \hat{\mu}_i / \partial y_i\}$ 가 성립합니다.
   신장 기능 데이터($N = 157$)의 `lowess(x, y, 1/3)` 평활에 SURE를 적용하면 $\mathrm{df} = \sum \partial \hat{\mu}_i / \partial y_i = 6.67$ 입니다.
4. **모수적 부트스트랩 공분산 페널티**: 미분 불가능하거나 적응적인 규칙에도 $\hat{f} \to y^* \to \hat{\mu}^* = r(y^*)$ 를 $B$ 회 반복해 $\widehat{\mathrm{cov}}(\hat{\mu}_i, y_i)$ 를 직접 구할 수 있습니다.
   신장 데이터($B = 1000$)에서는 $\mathrm{df} = 6.81$(페널티 $0.284$, $\mathrm{err} = 3.15$ 대비 $9\%$ 증가)을 얻습니다.
   초신성 라쏘($B = 1000$)에서는 $p = 7$ 고정 시 $\mathrm{df} = 6.85$ 이지만, 데이터 기반으로 $p$ 를 매번 적응 선택하면 $\mathrm{df} = 7.48$ 로 약 $0.6$ 자유도가 추가됩니다.
5. **분류 오차와 AIC**: $0\text{–}1$ 분류 오차에도 동일한 보조정리가 성립합니다.
   이탈도(deviance)를 손실로 쓰는 일반화 선형 모형(GLM, 자유도 $p$)에서는 공분산 페널티가 $2p/N$ 이 되어 $\widehat{\mathrm{Err}} \doteq -\frac{2}{N}\{\log f_{\hat{\mu}}(y) - p\} + \text{상수}$ 를 얻습니다.
   대괄호 안의 식을 최대화하는 기준이 **아카이케 정보 기준(AIC)** 입니다.

??? note "수식 배경과 전개: 맬로스 $C_p$ ($\mathrm{tr}(M)=p$) 와 스타인의 보조정리(SURE) 유도"

    **기호와 배경**

    일반적인 공분산 $\mathrm{cov}(\hat{\mu}_i, y_i)$ 를 실제로 계산하려면, 선형 예측기에서는 행렬 대각합 $\mathrm{tr}(M)$ 으로, 정규분포 모형의 미분 가능한 예측기에서는 편미분 $\partial \hat{\mu}_i / \partial y_i$ 로 바꿀 수 있습니다.

    - $M$: $N \times N$ 크기 행렬로, 입력 벡터 $y$ 를 예측 벡터 $\hat{\mu} = c + My$ 로 바꾸는 선형 변환입니다($M_{ik}$ 는 $i$ 행 $k$ 열 성분).
    - $\mathrm{tr}(M) = \sum_{i=1}^N M_{ii}$: 정방행렬 $M$ 의 주대각선 성분들을 모두 더한 대각합(trace)입니다.
    - $X$: 크기 $N \times p$ 인 설명변수 행렬이고, $X^\top$ 는 행과 열을 뒤집은 전치행렬(transpose)입니다.
    - $\partial \hat{\mu}_i / \partial y_i$: 다른 모든 관측치 $y_j$ ($j \neq i$) 는 가만히 두고 $y_i$ 만 아주 조금 바꿀 때 예측값 $\hat{\mu}_i$ 가 변하는 순간 변화율(편미분)입니다.

    **단계별 전개**

    **1) 맬로스 $C_p$: 선형 예측기 $\hat{\mu} = c + My$ 와 최소제곱법($\mathrm{tr}(M) = p$)**

    $i$ 번째 예측값은 $\hat{\mu}_i = c_i + \sum_{k=1}^N M_{ik} y_k$ 입니다. $y_1, \dots, y_N$ 은 서로 상관관계가 없고 각 분산이 $\sigma^2$ 이므로, $k = i$ 일 때만 $\mathrm{cov}(y_k, y_i) = \sigma^2$ 이고 $k \neq i$ 이면 $0$ 입니다.

    $$
    \mathrm{cov}(\hat{\mu}_i, y_i) = \sum_{k=1}^N M_{ik}\,\mathrm{cov}(y_k, y_i) = M_{ii}\sigma^2
    $$

    모두 더하면 $\sum_{i=1}^N \mathrm{cov}(\hat{\mu}_i, y_i) = \sigma^2 \sum_{i=1}^N M_{ii} = \sigma^2 \mathrm{tr}(M)$ 이 되어 $\widehat{\mathrm{Err}} = \mathrm{err} + \frac{2\sigma^2}{N}\mathrm{tr}(M)$ 을 얻습니다. 특히 최소제곱 회귀(OLS)에서는 $\hat{\mu} = X(X^\top X)^{-1}X^\top y = My$ 인데, 대각합의 순환 성질 $\mathrm{tr}(AB) = \mathrm{tr}(BA)$ 를 쓰면 자유도가 곧 변수 개수 $p$ 임이 나옵니다.

    $$
    \mathrm{tr}(M) = \mathrm{tr}\big(X(X^\top X)^{-1}X^\top\big) = \mathrm{tr}\big((X^\top X)^{-1}(X^\top X)\big) = \mathrm{tr}(I_p) = p
    $$

    **2) 스타인의 보조정리(SURE): 정규 모형에서 $\mathrm{cov}(\hat{\mu}_i, y_i) = \sigma^2 E\{\partial \hat{\mu}_i / \partial y_i\}$**

    $y_i \sim \mathcal{N}(\mu_i, \sigma^2)$ 의 확률밀도함수 $\phi_\sigma(y_i - \mu_i) = \frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{(y_i - \mu_i)^2}{2\sigma^2}\right)$ 를 $y_i$ 로 미분하면 핵심 항등식 $(y_i - \mu_i)\phi_\sigma(y_i - \mu_i) = -\sigma^2 \frac{\partial \phi_\sigma(y_i - \mu_i)}{\partial y_i}$ 가 성립합니다. 이를 공분산 적분에 넣고 부분적분을 적용합니다($y_{-i}$ 고정).

    $$
    \mathrm{cov}(\hat{\mu}_i, y_i \mid y_{-i}) = \int_{-\infty}^{\infty} \hat{\mu}_i(y)\,(y_i - \mu_i)\,\phi_\sigma(y_i - \mu_i)\,dy_i = -\sigma^2 \int_{-\infty}^{\infty} \hat{\mu}_i(y)\,\frac{\partial \phi_\sigma(y_i - \mu_i)}{\partial y_i}\,dy_i
    $$

    부분적분 $\int u\,v'\,dy_i = [uv]_{-\infty}^{\infty} - \int u'\,v\,dy_i$ 를 쓰면, 양 끝 $\pm\infty$ 에서 정규밀도 $\phi_\sigma$ 가 $0$ 으로 급격히 사라져 경계항이 $0$ 이 되고 마이너스 부호 두 개가 상쇄됩니다.

    $$
    \mathrm{cov}(\hat{\mu}_i, y_i \mid y_{-i}) = \sigma^2 \int_{-\infty}^{\infty} \frac{\partial \hat{\mu}_i(y)}{\partial y_i}\,\phi_\sigma(y_i - \mu_i)\,dy_i = \sigma^2 E\left\{\frac{\partial \hat{\mu}_i}{\partial y_i} \;\middle|\; y_{-i}\right\}
    $$

    $y_{-i}$ 에 대해 한 번 더 기댓값을 취하면 $\mathrm{cov}(\hat{\mu}_i, y_i) = \sigma^2 E\{\partial \hat{\mu}_i / \partial y_i\}$ 가 완성됩니다.

    한 줄 직관: **선형 모형의 자유도는 행렬 대각합 $\mathrm{tr}(M)$ 이고, 비선형 모형에서는 내 값 $y_i$ 가 내 예측값 $\hat{\mu}_i$ 를 끌어당기는 민감도 $\partial \hat{\mu}_i / \partial y_i$ 의 합이 곧 유효 자유도입니다.**

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

??? note "수식 배경과 전개: 공분산 페널티가 어떻게 아카이케 정보 기준(AIC)과 같아질까?"

    **기호와 배경**

    회귀 문제의 제곱 오차 페널티($C_p$)와 분류·카운트 문제의 로그우도 페널티(AIC)는 겉보기에는 전혀 다른 공식 같지만, 겉보기 오차를 로그우도로 바꾸어 쓰면 완전히 같은 식이 됩니다.

    - $f_{\hat{\mu}}(y)$: 적합된 모형 $\hat{\mu}$ 아래에서 관측 데이터 $y$ 가 나올 확률(우도, likelihood)입니다.
    - $\log f_{\hat{\mu}}(y)$: 우도에 자연로그를 취한 로그우도입니다.
    - $\mathrm{err}$: 훈련 데이터에서의 평균 제곱 오차 또는 평균 이탈도(deviance) 손실입니다.
    - $\doteq$: 상수나 고차 미소항을 제외하고 근사적으로 같다는 기호입니다.

    **단계별 전개**

    먼저 분산 $\sigma^2$ 이 알려진 정규 선형 모형 $y \sim \mathcal{N}_N(\mu, \sigma^2 I)$ 을 살펴봅시다. 적합값 $\hat{\mu}$ 에서의 로그우도는 다음과 같습니다.

    $$
    \log f_{\hat{\mu}}(y) = -\frac{N}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^N (y_i - \hat{\mu}_i)^2 = \text{상수} - \frac{N}{2\sigma^2}\,\mathrm{err}
    $$

    이 식을 $\mathrm{err}$ 에 대해 풀면 $\mathrm{err} = -\frac{2\sigma^2}{N}\log f_{\hat{\mu}}(y) + \text{상수}$ 가 됩니다. 이를 자유도 $p$ 인 맬로스 $C_p$ 식 $\widehat{\mathrm{Err}} = \mathrm{err} + \frac{2\sigma^2}{N}p$ 에 그대로 대입하고 공통 인수 $-\frac{2\sigma^2}{N}$ 으로 묶습니다.

    $$
    \widehat{\mathrm{Err}} = -\frac{2\sigma^2}{N}\log f_{\hat{\mu}}(y) + \frac{2\sigma^2}{N}p + \text{상수} = -\frac{2\sigma^2}{N}\big\{\log f_{\hat{\mu}}(y) - p\big\} + \text{상수}
    $$

    이제 로지스틱 회귀나 푸아송 회귀 같은 일반화 선형 모형(GLM, 산포 모수 $1$)으로 확장해 봅시다. 제곱 오차 대신 **이탈도(deviance)** 손실 $\mathrm{err} = \frac{2}{N}\{\log f_{\tilde{\mu}}(y) - \log f_{\hat{\mu}}(y)\} = -\frac{2}{N}\log f_{\hat{\mu}}(y) + \text{상수}$ 를 쓰고(여기서 $\tilde{\mu}$ 는 포화 모형으로 데이터에만 의존하는 상수), 자유도 $p$ 인 GLM의 공분산 페널티 $2p/N$ 을 더하면 동일한 구조의 식이 나옵니다.

    $$
    \widehat{\mathrm{Err}} \doteq -\frac{2}{N}\log f_{\hat{\mu}}(y) + \frac{2p}{N} + \text{상수} = -\frac{2}{N}\big\{\log f_{\hat{\mu}}(y) - p\big\} + \text{상수}
    $$

    앞에 마이너스 부호($-$)가 붙어 있으므로, 예측 오차 추정치 $\widehat{\mathrm{Err}}$ 를 **최소화**하는 모형을 고르는 일은 대괄호 안의 $\log f_{\hat{\mu}}(y) - p$ 를 **최대화**하는 모형(즉 $\mathrm{AIC} = -2\log f_{\hat{\mu}}(y) + 2p$ 를 최소화하는 모형)을 고르는 일과 정확히 일치합니다.

    한 줄 직관: **AIC의 모수 페널티 $+2p$ 는 공분산 페널티의 낙관성 보정항 $2\,\mathrm{cov}(\hat{\mu}_i, y_i)$ 를 로그우도 척도로 옮겨 적은 것입니다.**

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md), [정보 이론](../information-theory/index.md)

모형 가정이 타당하다면 모수적 부트스트랩으로 $\widehat{\mathrm{Err}}_{\mathrm{cv}}$ 의 노이즈를 평균 낸 부트스트랩 평활(라오-블랙웰화)이 공분산 페널티 추정량과 가까워지며, 교차 검증보다 분산이 작습니다.

## 12.4 훈련, 검증, 그리고 일시적 예측 변수

데이터가 충분하면 훈련 집합 $d$ 로 규칙을 만들고 금고에 둔 독립 검증 집합 $d_{\mathrm{val}}$ 로 $\widehat{\mathrm{Err}}_{\mathrm{val}}$ 을 계산하는 편이 이상적입니다.
그러나 시간이 지나면 예측력이 사라지는 **일시적 예측 변수**(ephemeral predictors)가 존재하면 검증 집합도 오차를 과소평가할 수 있습니다.

이를 확인하는 가상의 유전자 마이크로어레이 연구를 살펴봅니다.
360일 동안 환자 180명($y_i = 1$)과 대조군 180명($y_i = 0$)을 하루에 한 명씩 번갈아 측정하고, 각 유전자($p = 100$)는 약 30일 길이의 일시적 발현 구간(평균 2회)에서만 $y_i$ 와 상관을 갖습니다.
랜덤 포레스트(Random Forests)를 적용했을 때 결과는 다음과 같습니다.

- **무작위 분할**(무작위 300일 훈련, 60일 검증): 교차 검증 훈련 오차와 검증 오차 모두 $15\%$ 로 수렴합니다.
- **시간적 분할**(1~300일 훈련, 301~360일 검증): 교차 검증 훈련 오차는 여전히 $15\%$ 이지만, 실제 검증 오차 $\widehat{\mathrm{Err}}_{\mathrm{val}}$ 은 $27\%$ 로 거의 두 배가 됩니다.

시간적으로 인접한 검증 표본은 일시적 에피소드의 효과를 물려받기 때문입니다.
2008년 검색어 빈도로 독감 유행을 예측하다가 4년 뒤 유행을 크게 과대평가하며 실패한 구글 플루 트렌드(Google Flu Trends)는 일시적 상관에 의존한 예측 모형의 위험을 보여 주는 대표적 사례입니다.

## 이 장의 요약

| 방법 / 개념 | 핵심 수식 또는 원리 | 특징과 적용 조건 |
| --- | --- | --- |
| 겉보기 오차 $\mathrm{err}$ | $\frac{1}{N}\sum D(y_i, \hat{y}_i)$ | 같은 데이터로 적합하고 평가하므로 실제 오차를 과소평가합니다 |
| 교차 검증 $\widehat{\mathrm{Err}}_{\mathrm{cv}}$ | $J$-겹 분할로 표본 외 예측 오차 계산 | 모형 가정이 필요 없지만 분산이 크며 알고리즘의 평균 오차를 추정합니다 |
| 공분산 페널티 | $E\{\mathrm{Err}_i\} = E\{\mathrm{err}_i\} + 2\,\mathrm{cov}(\hat{\mu}_i, y_i)$ | 모형 기반 오차 추정으로 분산이 작고 $C_p$, SURE, AIC를 포괄합니다 |
| 맬로스 $C_p$ / SURE | $\mathrm{err} + \frac{2\sigma^2}{N}\mathrm{df}$ | 선형 모형($\mathrm{tr}(M)$) 또는 정규 모형($\sum \partial \hat{\mu}_i/\partial y_i$)에 적용합니다 |
| AIC | $\log f_{\hat{\mu}^{(j)}}(y) - p^{(j)}$ | 이탈도 손실을 쓰는 GLM에서 공분산 페널티 오차 최소화와 같습니다 |
| 일시적 예측 변수 | 시간에 따라 상관 구조가 소멸 | 검증 집합을 훈련 집합에서 시간적·공간적으로 분리해야 합니다 |

## 다음 장

이 장에서는 예측 규칙의 일반화 오차를 빈도주의 및 모형 기반 관점에서 추정하는 방법을 살펴보았습니다.
[다음 장](13-objective-bayes-mcmc.md)에서는 베이즈 추론의 현대적 부활을 이끈 **객관적 베이즈 사전 분포**와 고차원 사후 분포 계산을 가능하게 한 **MCMC(마르코프 연쇄 몬테카를로)** 알고리즘을 다룹니다.
