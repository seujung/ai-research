---
title: 10. 잭나이프와 부트스트랩 (The Jackknife and the Bootstrap)
tags:
  - math
  - statistics
  - statistical-inference
  - jackknife
  - bootstrap
  - resampling
  - influence-function
---

# 10. 잭나이프와 부트스트랩

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 10 (p. 155–180)
    - 핵심 주제: 잭나이프(jackknife), 비모수 부트스트랩(플러그인 원리), 재표집 단체(resampling simplex), 모수적 부트스트랩, 영향 함수(influence function)

전통 통계학은 표본평균처럼 공식을 알 수 있는 통계량에 대해 해석적 표준오차를 유도했습니다. 그러나 중앙값이나 고유값 비율처럼 복잡한 통계량에는 닫힌 형태의 분산 공식을 구하기 어렵습니다. 컴퓨터 시대의 **재표집(resampling)** 기법인 잭나이프와 부트스트랩은 관측 데이터 자체를 반복 재구성하여 수학적 유도 없이도 표준오차와 불확실성을 자동으로 계산합니다.

<figure markdown>
![10장: 비모수 부트스트랩과 리샘플링 단체](images/ch10-resampling-simplex.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 비모수 부트스트랩의 플러그인 원리와 $n=3$ 재표집 단체($\mathcal{S}_3$).</span>

왼쪽은 현실 세계의 모분포 $F$를 경험분포 $\hat{F}$로 대체해 부트스트랩 표본 $\boldsymbol{x}^*$를 생성하는 플러그인 원리를 나타냅니다. 오른쪽은 $n=3$일 때 잭나이프 점(녹색)과 부트스트랩 격자점 $\boldsymbol{P}^*$(파란색)이 중심 $\boldsymbol{P}_0$ 주위에 분포하는 기하학적 구조를 보여 줍니다.
</figcaption>
</figure>

---

## 10.1 잭나이프 표준오차 추정 (The Jackknife Estimate of Standard Error)

케누이유(Quenouille 1956)가 편향 보정을 위해 도입하고 투키(Tukey 1958)가 표준오차 추정으로 확장한 **잭나이프**는 표본 크기 $n$의 데이터 $\boldsymbol{x} = (x_1, \dots, x_n)$에서 $i$번째 관측치를 하나씩 제외한 부분 표본 $\boldsymbol{x}_{(i)}$를 만듭니다. 각 부분 표본에서 계산한 통계량을 $\hat{\theta}_{(i)} = s(\boldsymbol{x}_{(i)})$, 그 평균을 $\hat{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \hat{\theta}_{(i)}$라 할 때 잭나이프 표준오차는 다음과 같습니다.

$$
\widehat{\mathrm{se}}_{\mathrm{jack}} = \left[\frac{n - 1}{n}\sum_{i=1}^n \left(\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)}\right)^2\right]^{1/2}
$$

표본평균 $\hat{\theta} = \bar{x}$에 이 식을 대입하면 고전적 표준오차 공식과 정확히 일치합니다. 신장 기능 데이터($n = 157$)의 상관계수 $\hat{\theta} = -0.572$에 적용하면 $\widehat{\mathrm{se}}_{\mathrm{jack}} = 0.058$을 얻어 테일러 근사($0.057$) 및 부트스트랩($0.058$)과 거의 같습니다.

잭나이프는 비모수적이며 자동화된 분산 상한 추정(Efron & Stein 1981)을 제공합니다. 다만 방향도함수 근사에 기반하므로 중앙값이나 국소 회귀 평활(`lowess`)의 꺾이는 지점(`age = 25`)처럼 매끄럽지 않은(unsmooth) 통계량에서는 일관성을 잃습니다.

---

## 10.2 비모수 부트스트랩 (The Nonparametric Bootstrap)

1979년 에프론(Bradley Efron)이 제안한 **비모수 부트스트랩**은 미지의 모집단 분포 $F$를 각 관측치에 $1/n$의 확률 질량을 부여한 **경험분포 $\hat{F}$**로 대체하는 플러그인(plug-in) 원리를 따릅니다. $\hat{F}$에서 크기 $n$의 부트스트랩 표본 $\boldsymbol{x}^{*b} = (x_1^{*b}, \dots, x_n^{*b})$를 복원추출로 $B$번 생성한 뒤, 각 표본의 통계량 $\hat{\theta}^{*b} = s(\boldsymbol{x}^{*b})$를 계산하여 표준오차를 얻습니다.

$$
\widehat{\mathrm{se}}_{\mathrm{boot}} = \left[\frac{1}{B - 1}\sum_{b=1}^B \left(\hat{\theta}^{*b} - \hat{\theta}^{*\cdot}\right)^2\right]^{1/2}, \qquad \hat{\theta}^{*\cdot} = \frac{1}{B}\sum_{b=1}^B \hat{\theta}^{*b}
$$

표준오차 계산에는 보통 $B = 200$회면 충분하고, 신뢰구간이나 분포 꼬리 추정에는 $B = 1{,}000 \sim 2{,}000$회를 씁니다.

학생 $n = 22$명의 5과목 시험 점수 데이터에서 상관행렬의 고윳값은 $3.463, 0.660, 0.447, 0.234, 0.197$이고 첫 번째 고윳값의 비율 통계량은 $\hat{\theta} = \lambda_1 / \sum \lambda_k = 0.693$입니다. $B = 2{,}000$회 부트스트랩을 수행하면 $\widehat{\mathrm{se}}_{\mathrm{boot}} = 0.075$를 얻습니다($\widehat{\mathrm{se}}_{\mathrm{jack}} = 0.083$). 부트스트랩 히스토그램은 왼쪽으로 강하게 치우쳐 있어 정규분포 가정이 맞지 않음을 드러내며, 부트스트랩 이후 잭나이프(jackknife-after-bootstrap)로 구한 $0.075$ 자체의 표준오차는 $0.022$입니다.

---

## 10.3 재표집 계획과 변형 기법 (Resampling Plans)

각 관측치에 부여하는 가중치 벡터 $\boldsymbol{P} = (P_1, \dots, P_n)'$($P_i \ge 0$, $\sum P_i = 1$)들의 집합을 재표집 단체(simplex) $\mathcal{S}_n$이라 하면, 원 표본은 중심 $\boldsymbol{P}_0 = (1/n, \dots, 1/n)'$에 놓입니다.

- **잭나이프**: $\boldsymbol{P}_{(i)} = (1,\dots,0,\dots,1)'/(n-1)$에 대응하며 중심에서 거리 $\|\boldsymbol{P}_{(i)} - \boldsymbol{P}_0\| = 1/\sqrt{n(n-1)}$에 위치합니다.
- **부트스트랩**: $\boldsymbol{N} \sim \mathrm{Mult}_n(n, \boldsymbol{P}_0)$에서 $\boldsymbol{P}^* = \boldsymbol{N}/n$을 뽑으며, 중심에서 잰 제곱근 평균 거리가 $\sqrt{(n-1)/n^2}$으로 잭나이프보다 $\sqrt{n}$배 멉니다. 서로 다른 부트스트랩 표본의 총 개수는 $\binom{2n-1}{n}$개($n=20$일 때 $6.9 \times 10^{10}$개)입니다.

재표집 단체 위에서는 다양한 변형이 가능합니다.
- **무한소 잭나이프(Infinitesimal jackknife)**: 중심에서 $\boldsymbol{P}_{(i)}$ 방향으로 $\epsilon \to 0$의 극한 기울기 $\tilde{D}_i$를 구해 $\widehat{\mathrm{se}}_{\mathrm{IJ}} = (\sum \tilde{D}_i^2 / n^2)^{1/2}$를 계산합니다.
- **다표본 부트스트랩**: 급성 골수성 백혈병(`AML`, $n=25$)과 급성 림프구성 백혈병(`ALL`, $n=47$) 유전자 발현 중앙값 차이 $\mathrm{mediff} = 0.968 - 0.733 = 0.235$를 각 군별 독립 재표집($B = 500$)으로 평가하면 $\widehat{\mathrm{se}}_{\mathrm{boot}} = 0.074$($0$에서 $3.18$ 표준오차 거리)를 얻습니다.
- **이동 블록 부트스트랩**: 시계열 데이터에서 시간 의존성을 보존하기 위해 길이 $m$의 연속 블록을 재표집합니다.
- **베이즈 부트스트랩**: 루빈(Rubin 1981)의 방법으로 $G_i \stackrel{\mathrm{iid}}{\sim} \mathrm{Gam}(1, 1)$을 이용해 $P_i^* = G_i / \sum G_j$를 생성하며, 공분산은 일반 부트스트랩($1/n$ 인자)보다 약간 작은 $1/(n+1)$ 인자를 갖습니다.

---

## 10.4 모수적 부트스트랩 (The Parametric Bootstrap)

완전 비모수적 $\hat{F}$ 대신 데이터에서 추정한 모수적 밀도 $f_{\hat{\mu}}$에서 표본을 재추출하는 방식을 **모수적 부트스트랩**이라 합니다.

신장 기능 데이터(`gfr`, $32$개 구간)에 린지 방법(푸아송 다항 회귀)으로 분포를 적합하고 $B = 200$회 모수적 부트스트랩을 수행하면, 자유도 $\mathrm{df} = 3, 4$가 편향과 분산의 균형을 이룹니다(예: `gfr` $= 56.5$, $\mathrm{df} = 4$에서 모수적 표준편차 $1.79$ vs 비모수 이항 표준편차 $4.35$). 앞서 본 학생 점수 고윳값 비율에서도 다변량 정규분포 $\mathcal{N}_5(\bar{\boldsymbol{x}}, \hat{\boldsymbol{\Sigma}})$에서 모수적 부트스트랩($B = 2{,}000$)을 수행하면 $\widehat{\mathrm{se}}_{\mathrm{boot}} = 0.070$으로 비모수($0.075$)보다 작게 나와 정규화 효과를 보입니다.

---

## 10.5 영향 함수와 로버스트 추정 (Influence Functions and Robust Estimation)

통계량 $T(F)$에 점 $x$의 질량을 아주 조금($\epsilon$) 섞었을 때의 민감도를 **영향 함수(influence function)**라 합니다.

$$
\mathrm{IF}(x) = \lim_{\epsilon \to 0} \frac{T((1 - \epsilon)F + \epsilon \delta_x) - T(F)}{\epsilon}
$$

매끄러운 통계량은 $\hat{\theta} \;\dot{\approx}\; \theta + \frac{1}{n}\sum_{i=1}^n \mathrm{IF}(x_i)$로 근사되므로, 점근 분산은 $\mathrm{var}\{\hat{\theta}\} \;\dot{\approx}\; \frac{1}{n}\mathrm{var}\{\mathrm{IF}(x)\}$입니다. 표본평균은 $\mathrm{IF}(x) = x - \theta$로 유계가 아니어서 이상치에 취약합니다. 반면 양쪽 $\alpha$ 비율을 잘라 내는 절사평균(trimmed mean)은 유계인 영향 함수 $\mathrm{IF}_\alpha(x) = (W(x) - \theta_{\mathrm{wins}}(\alpha)) / (1 - 2\alpha)$($W(x)$는 윈저화 값)를 갖습니다.

`ALL` 백혈병 데이터($n = 47$)에 대해 절사 비율 $\alpha$별로 $B = 1{,}000$회 부트스트랩을 수행하면 $\alpha = 0$(평균)에서 $0.752$($\mathrm{sd} = 0.040$), $\alpha = 0.2$에서 $0.720$($\mathrm{sd} = 0.035$), $\alpha = 0.5$(중앙값)에서 $0.733$($\mathrm{sd} = 0.053$)을 얻어 $\alpha = 0.2$ 절사평균이 가장 낮은 분산을 보입니다. 경험적 영향 함수(무한소 잭나이프) 표준오차는 매끄러운 절사 구간($\alpha \le 0.3$)에서 부트스트랩과 일치하지만, 영향 함수가 불연속인 중앙값($\alpha = 0.5$)에서는 잘 맞지 않습니다.

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **잭나이프** | 하나씩 제외한 부분 표본으로 비모수 표준오차 계산 | $\widehat{\mathrm{se}}_{\mathrm{jack}} = \left[\frac{n-1}{n}\sum(\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)})^2\right]^{1/2}$ |
| **비모수 부트스트랩** | 경험분포 $\hat{F}$에서 복원추출하는 플러그인 원리 | 시험 고윳값 비율 $\hat{\theta}=0.693$, $\widehat{\mathrm{se}}_{\mathrm{boot}}=0.075$ |
| **재표집 변형** | 단체 $\mathcal{S}_n$ 위에서 무한소 잭나이프, 블록, 베이즈 변형 | `AML` vs `ALL` $\mathrm{mediff}=0.235 \pm 0.074$ |
| **모수적 부트스트랩** | 적합 모형 $f_{\hat{\mu}}$에서 표본을 생성해 분산 정규화 | `gfr` $\mathrm{df}=4$: 모수 $1.79$ vs 비모수 $4.35$ |
| **영향 함수** | 이상치 민감도 측정 및 로버스트 절사평균 평가 | `ALL` $\alpha=0.2$ 절사평균 $\mathrm{sd}=0.035$ (최소) |

10장에서는 재표집으로 표준오차를 구하는 방법을 살펴보았습니다. 11장에서는 부트스트랩 분포를 한 걸음 더 밀고 나가 정확한 비모수 **신뢰구간(BCa 등)**을 구성하는 기법을 다룹니다.
