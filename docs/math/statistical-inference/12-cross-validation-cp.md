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

## 12.2 교차 검증

독립 검증 집합 $d_{\mathrm{val}}$ 이 없을 때, **교차 검증**은 훈련 표본의 일부를 떼어 내어 검증 집합 역할을 대신하게 합니다.
전체 데이터를 $J$ 개 그룹으로 무작위 분할한 뒤 그룹 $j$ 를 제외한 $d_{(j)}$ 로 규칙 $r_{d_{(j)}}$ 를 적합해 그룹 $j$ 의 오차를 계산하는 $J$-겹 교차 검증 추정량은 다음과 같습니다(한 개씩 빼기 leave-one-out는 $J = N$ 인 특수한 경우입니다).

$$
\widehat{\mathrm{Err}}_{\mathrm{cv}} = \frac{1}{N}\sum_{i=1}^{N} D\big(y_i,\, \hat{y}_{(i)}\big), \qquad \hat{y}_{(i)} = r_{d_{(i)}}(x_i)
$$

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
