---
title: 9. 생존 분석과 EM 알고리즘 (Survival Analysis and the EM Algorithm)
tags:
  - math
  - statistics
  - statistical-inference
  - survival-analysis
  - kaplan-meier
  - cox-model
  - em-algorithm
---

# 9. 생존 분석과 EM 알고리즘

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 9 (p. 131–154)
    - 핵심 주제: 위험률(hazard rate), 카플란–마이어(Kaplan–Meier) 추정량, 로그순위 검정(log-rank test), 콕스 비례위험 모형(Cox model), EM 알고리즘

의학 임상시험이나 보험 수리 데이터에서는 연구 종료나 중도 이탈 때문에 사건 발생 시점을 끝까지 보지 못하는 **중도절단(censoring)**이 빈번합니다. 생존 분석은 이 불완전한 시간 데이터를 편향 없이 다루는 방법론입니다. 9장 후반부에서는 생존 분석을 포함한 결측 데이터 문제 전반을 해결하는 일반 알고리즘인 EM 알고리즘을 다룹니다.

<figure markdown>
![9장: 카플란–마이어 생존 곡선과 EM 알고리즘](images/ch09-km-and-em.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 카플란–마이어 생존 곡선과 EM 알고리즘의 반복 구조.</span>

왼쪽은 두 치료군(`Arm A`, `Arm B`)의 계단형 생존 곡선과 중도절단 시점(`+`)을 보여 줍니다. 오른쪽은 E-단계와 M-단계를 번갈아 수행하며 관측 우도를 단조 증가시키는 EM 알고리즘의 순환 구조입니다.
</figcaption>
</figure>

---

## 9.1 생명표와 위험률 (Life Tables and Hazard Rates)

2010년 미국 남성 생명표에서 나이 $i$에 해당하는 가입자 $n_i$명 중 사망자 수 $y_i$의 비율 $\hat{h}_i = y_i / n_i$를 조건부 사망 확률인 **위험률(hazard rate)**이라 합니다. $30$세 남성이 $j$세를 넘겨 생존할 확률은 각 나이 구간의 조건부 생존 확률을 곱해 얻습니다($\hat{S}_{30, 59} = 0.893$, $\hat{S}_{30, 80} = 0.506$).

$$
\hat{S}_{30, j} = \prod_{k=30}^j \left(1 - \hat{h}_k\right)
$$

연속 시간 $T$에서 생존 함수 $S(t) = \Pr\{T \ge t\} = \int_t^\infty f(x)\,dx$와 위험률 함수 $h(t) = f(t) / S(t)$ 사이에는 다음 항등식이 성립합니다.

$$
S(t) = \exp\left\{-\int_0^t h(x)\,dx\right\}
$$

지수분포 $f(t) = (1/c)e^{-t/c}$는 위험률 $h(t) = 1/c$가 시간에 무관하게 일정한 무기억(memoryless) 분포입니다.

---

## 9.2 중도절단 데이터와 카플란–마이어 추정량

북부캘리포니아 암학회(NCOG)의 두경부암 임상시험은 항암화학요법 단독군(`Arm A`, $n = 51$)과 화학요법·방사선 병용군(`Arm B`, $n = 45$)의 생존 일수를 비교합니다. 연구 기간 내 사망이 관측되면 $d_i = 1$, 추적 소실이나 종료로 중도절단(`+`)되면 $d_i = 0$으로 기록해 $z_i = (t_i, d_i)$로 나타냅니다.

시간 순서로 정렬한 관측치 $(t_{(k)}, d_{(k)})$에 대해 **카플란–마이어(Kaplan–Meier) 추정량**(1958)은 사망 사건이 발생한 시점에만 생존 확률을 갱신합니다.

$$
\hat{S}_{(j)} = \prod_{k \le j} \left(\frac{n - k}{n - k + 1}\right)^{d_{(k)}}
$$

NCOG 데이터에서 중앙 생존 기간은 `Arm A`가 $182$일, `Arm B`가 $324$일로 나타납니다. 추정량의 표준편차는 그린우드(Greenwood) 공식으로 계산합니다.

$$
\mathrm{sd}\left(\hat{S}_{(j)}\right) = \hat{S}_{(j)}\left[\sum_{k \le j} \frac{y_k}{n_k(n_k - y_k)}\right]^{1/2}
$$

로지스틱 회귀와 스플라인을 결합한 모수적 생명표 위험률 분석(Efron 1988, 절점 $k = 11$개월)을 수행하면 두 군 모두 5개월 차에 위험률이 정점을 찍고, 1년 이후에는 `Arm A`의 위험률이 `Arm B`의 약 $2.5$배 수준을 유지함을 알 수 있습니다.

---

## 9.3 로그순위 검정 (The Log-Rank Test)

두 생존 곡선의 차이를 검정하는 **로그순위 검정(log-rank test)**은 매 기간 $i$마다 위험 집합 $(n_{Ai}, n_{Bi})$과 사망자 수 $n_{di}$, 생존자 수 $n_{si}$를 고정한 $2 \times 2$ 분할표에 맨텔–핸젤(Mantel–Haenszel) 검정을 적용합니다. 초기하분포 아래에서 `Arm A` 사망자 수 $y_i$의 조건부 기댓값과 분산은 다음과 같습니다.

$$
E_i = \frac{n_{Ai} n_{di}}{n_i}, \qquad V_i = \frac{n_{Ai} n_{Bi} n_{di} n_{si}}{n_i^2(n_i - 1)}
$$

예를 들어 6개월 차 표에서는 $y_6 = 7$, $E_6 = 5.42$, $V_6 = 2.28$이 됩니다. 전체 $N$개 기간을 합산한 로그순위 검정 통계량은 점근적으로 표준정규분포를 따릅니다.

$$
Z = \frac{\sum_{i=1}^N (y_i - E_i)}{\left(\sum_{i=1}^N V_i\right)^{1/2}} \;\dot{\sim}\; \mathcal{N}(0, 1)
$$

NCOG 데이터($N = 47$개월)에서 $\sum y_i = 42$, $\sum E_i = 32.9$, $\sum V_i = 16.0$이므로 $Z = 2.27$(단측 $p = 0.012$)을 얻어 두 치료군 간 유의한 차이가 확인됩니다.

---

## 9.4 비례위험 모형 (The Proportional Hazards Model)

콕스(David Cox 1972, 1975)의 **비례위험 모형**은 공변량 벡터 $\boldsymbol{c}_i$가 생존 시간에 미치는 영향을 모형화합니다. 기저 위험률 $h_0(t)$를 모수화하지 않고 남겨 두는 준모수 모형입니다.

$$
h_i(t) = h_0(t)\,e^{\boldsymbol{c}_i'\boldsymbol{\beta}} \quad \Longleftrightarrow \quad S_i(t) = S_0(t)^{\theta_i} \quad (\theta_i = e^{\boldsymbol{c}_i'\boldsymbol{\beta}})
$$

$J$개의 사망 시점 $T_{(1)} < \dots < T_{(J)}$에서 사망 당시 생존해 있던 위험 집합 $\mathcal{R}_j = \{i : t_i \ge T_{(j)}\}$을 이용해 기저 위험률 $h_0(t)$가 소거된 **부분우도(partial likelihood)**를 구성합니다.

$$
L(\boldsymbol{\beta}) = \prod_{j=1}^J \frac{e^{\boldsymbol{c}_{i_j}'\boldsymbol{\beta}}}{\sum_{k \in \mathcal{R}_j} e^{\boldsymbol{c}_k'\boldsymbol{\beta}}}
$$

소아암 데이터($n = 1{,}620$명, 사망 $J = 160$건)에 적용하면 연령(`age`, $\hat{\beta} = -0.235$, $p = 0.008$), 진단 시기(`entry`, $\hat{\beta} = -0.460$, $p = 0.000$), 원격 전이 거리(`far`, $\hat{\beta} = 0.296$, $p = 0.000$, 위험비 $\exp(\hat{\beta}) = 1.34$)가 생존에 유의한 변수로 나타납니다.

---

## 9.5 결측 데이터와 EM 알고리즘 (Missing Data and the EM Algorithm)

뎀프스터, 레어드, 루빈(Dempster, Laird, Rubin 1977)이 체계화한 **EM 알고리즘**은 관측 데이터 $\boldsymbol{o}$와 미관측 데이터 $\boldsymbol{u}$가 결합된 완전 데이터 $\boldsymbol{x} = (\boldsymbol{o}, \boldsymbol{u})$를 가정하여 최대우도추정량을 반복 계산합니다.

이변량 정규분포 표본 $n = 40$개 중 뒤쪽 $20$개에서 $x_2$ 값이 결측된 사례를 둡니다.
1. **E-단계(Expectation)**: 현재 모수 추정치 $\hat{\theta}^{(j)}$로 결측값 $x_{2i}$를 조건부 기댓값 $\hat{\mu}_2^{(j)} + \hat{\rho}^{(j)}\frac{\hat{\sigma}_2^{(j)}}{\hat{\sigma}_1^{(j)}}(x_{1i} - \hat{\mu}_1^{(j)})$으로 채웁니다.
2. **M-단계(Maximization)**: 채워진 완전 데이터에서 표본평균, 분산, 상관계수의 최대우도추정량을 다시 계산합니다.

$20$회 반복 후 추정치는 $\hat{\mu}_1 = 1.86$, $\hat{\mu}_2 = 1.064$, $\hat{\sigma}_1 = 1.08$, $\hat{\sigma}_2 = 0.769$, $\hat{\rho} = 0.823$으로 수렴합니다. 매 반복마다 관측 데이터의 우도 $f_{\theta^{(j)}}(\boldsymbol{o})$는 단조 증가하며, 수렴 지점은 **자기 일관성(self-consistency)** 조건을 만족합니다. 1967년 에프론이 보였듯 카플란–마이어 추정량 역시 중도절단 가중치를 재분배하는 자기 일관성 조건의 해이자 비모수 최대우도추정량입니다. 다만 중도절단은 관측 이후의 이탈만 허용하는 개념이며, 처음부터 표본 포함 여부가 제한되는 절단(truncation)과는 구별해야 합니다.

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **생존과 위험률** | 조건부 사망률 $h(t)$의 누적 적분으로 생존 함수 표현 | $S(t) = \exp\{-\int_0^t h(x)\,dx\}$ |
| **카플란–마이어** | 중도절단을 반영한 비모수 생존 곡선 및 분산 추정 | NCOG 중앙 생존: `Arm A` $182$일 vs `Arm B` $324$일 |
| **로그순위 검정** | 각 시점 위험 집합의 초기하 기댓값 차이 합산 | NCOG $Z = 2.27$ ($p = 0.012$) |
| **콕스 비례위험** | 기저 위험률 없이 부분우도로 공변량 효과 추정 | 소아암 $n=1{,}620$: `far` 위험비 $1.34$ |
| **EM 알고리즘** | E-단계(조건부 기댓값)와 M-단계(완전 데이터 MLE) 반복 | 관측 우도 단조 증가, 자기 일관성 달성 |

9장까지 다룬 추정량들은 대체로 해석적 근사나 점근 공식으로 표준오차를 구했습니다. 10장에서는 복잡한 수식 유도 없이 컴퓨터 재표집으로 어떤 통계량의 표준오차와 분포도 자동 계산하는 **잭나이프**와 **부트스트랩**을 배웁니다.
