---
title: 15장. 대규모 가설 검정과 FDR
tags:
  - math
  - statistics
  - statistical-inference
  - fdr
  - empirical-bayes
---

# 15장. 대규모 가설 검정과 FDR

고전적 가설 검정은 단일 가설이나 소수의 가설을 다뤘습니다. 현대 유전체학, 뇌 영상, 웹 실험은 수천에서 수만 개의 가설을 동시에 검정합니다. 이 장은 다중 검정에서 거짓 발견을 제어하는 벤자미니-호흐베르크(Benjamini-Hochberg) 절차와 경험적 베이즈(Empirical Bayes) 기반의 국소 거짓 발견율(local FDR)을 다룹니다.

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 15: Large-Scale Hypothesis Testing and False-Discovery Rates (pp. 271–297)
    - 핵심 데이터 예시: `prostate` (전립선암 마이크로어레이, $N = 6033$), `police` (뉴욕 경찰 불심검문, $N = 2749$), `DTI` (난독증 뇌 영상, $N = 15,443$)

---

## 15.1 대규모 검정과 FWER의 한계

$N$개의 귀무가설 $H_{01}, H_{02}, \dots, H_{0N}$을 동시에 검정하는 상황을 생각합니다. 전립선암 마이크로어레이 데이터(`prostate`)는 정상인 $50$명과 전립선암 환자 $52$명($n = 102$)에게서 측정한 $N = 6033$개 유전자의 발현량($6033 \times 102$ 행렬)으로 구성됩니다.

각 유전자 $i$에 대한 이표본 $t$-통계량 $t_i$는 귀무가설 $H_{0i}$ 아래에서 자유도 $100$인 $t$-분포($t_{100}$)를 따릅니다. 이를 표준정규분포로 변환하면 해석이 쉬워집니다.

$$
z_i = \Phi^{-1}(F_{100}(t_i)), \qquad H_{0i}: z_i \sim \mathcal{N}(0, 1)
$$

일반 모형으로 $z_i \sim \mathcal{N}(\mu_i, 1)$을 두면 귀무 유전자는 $\mu_i = 0$입니다. 우측 단측 $p$-값은 $p_i = 1 - F_0(z_i)$입니다.

고전적 다중 검정 기준인 가족별 오류율(Family-Wise Error Rate, FWER)은 참인 귀무가설을 하나라도 기각할 확률입니다.

$$
\text{FWER} = \Pr\{\text{참인 } H_{0i} \text{ 중 적어도 하나를 기각}\}
$$

본페로니(Bonferroni) 절차는 $p_i \le \alpha / N$일 때 $H_{0i}$를 기각합니다. 참인 귀무가설 수를 $N_0$이라 하면 $\text{FWER} \le N_0 \alpha / N \le \alpha$가 성립합니다. 하지만 `prostate` 데이터에서 $\alpha = 0.05$, $N = 6033$을 적용하면 단측 임계값은 $-\Phi^{-1}(0.05 / 6033) = 4.31$($p_i \le 8.3 \times 10^{-6}$)입니다. 이 기준을 통과하는 유전자는 $4$개뿐입니다. 홀름(Holm)의 순차 절차는 $p_{(1)} \le \dots \le p_{(N)}$에 대해 $p_{(i)} > \alpha / (N - i + 1)$인 최소 $i_0$을 찾아 $i < i_0$만 기각하지만, 대규모 탐색에서는 여전히 너무 보수적입니다.

---

## 15.2 거짓 발견율(FDR)과 벤자미니-호흐베르크 절차

탐색적 연구에서는 단 하나의 거짓 양성도 허용하지 않는 FWER 대신, 기각한 가설 가운데 거짓 발견이 차지하는 비율을 제어하는 편이 실용적입니다. 결정 규칙 $\mathcal{D}$가 총 $R$개의 가설을 기각했고 그중 $a$개가 참인 귀무가설, $b$개가 실제 대립가설이라고 합시다($R = a + b$).

거짓 발견 비율(False-Discovery Proportion, Fdp)과 거짓 발견율(False-Discovery Rate, FDR)은 다음과 같습니다.

$$
\text{Fdp}(\mathcal{D}) = \begin{cases} a / R & (R > 0) \\ 0 & (R = 0) \end{cases}, \qquad \text{FDR}(\mathcal{D}) = E\{\text{Fdp}(\mathcal{D})\}
$$

벤자미니-호흐베르크(Benjamini-Hochberg) 절차 $\mathcal{D}_q$는 정렬된 $p$-값 $p_{(1)} \le p_{(2)} \le \dots \le p_{(N)}$에 대해 다음 경계를 계산합니다.

$$
i_{\max} = \max\left\{i : p_{(i)} \le \frac{i}{N} q\right\}
$$

그다음 $i \le i_{\max}$인 모든 $H_{0(i)}$를 기각합니다. 귀무 $p$-값들이 서로 독립이면 다음 정리가 성립합니다.

$$
\text{FDR}(\mathcal{D}_q) = \pi_0 q \le q \qquad \left(\pi_0 = \frac{N_0}{N}\right)
$$

통상 $q = 0.1$을 사용합니다. `prostate` 데이터에 $\alpha = q = 0.1$을 적용하면 홀름 절차는 $7$개($z_{(i)} \ge 4.14$)만 기각하지만, $\mathcal{D}_q$는 상위 $28$개 유전자($z_{(i)} \ge 3.33$)를 기각합니다.

---

## 15.3 경험적 베이즈와 두 집단 모형

대규모 검정은 경험적 베이즈(Empirical Bayes) 관점에서 자연스럽게 해석됩니다. 각 사례 $i$가 귀무 집단 또는 비귀무 집단에 속한다는 두 집단 모형(two-groups model)을 가정합니다.

- 사전 확률: $\pi_0 = \Pr\{\text{귀무}\}$, $\pi_1 = 1 - \pi_0 = \Pr\{\text{비귀무}\}$
- 밀도 함수: 귀무 $f_0(z)$, 비귀무 $f_1(z)$
- 생존 함수: $S_0(z) = 1 - F_0(z)$, $S_1(z) = 1 - F_1(z)$

관측된 $z_i$의 주변 밀도와 주변 생존 함수는 두 집단의 혼합 분포입니다.

$$
f(z) = \pi_0 f_0(z) + \pi_1 f_1(z), \qquad S(z) = \pi_0 S_0(z) + \pi_1 S_1(z)
$$

베이즈 정리를 적용하면 임계값 $z_0$ 이상 영역에서의 사후 귀무 확률인 베이즈 거짓 발견율을 얻습니다.

$$
\text{Fdr}(z_0) = \Pr\{\text{사례 } i\text{가 귀무} \mid z_i \ge z_0\} = \frac{\pi_0 S_0(z_0)}{S(z_0)}
$$

$N$개의 관측값으로 $\hat{S}(z_0) = N(z_0)/N$($N(z_0) = \#\{z_i \ge z_0\}$)을 추정하면 경험적 베이즈 추정량 $\widehat{\text{Fdr}}(z_0) = \pi_0 S_0(z_0) / \hat{S}(z_0)$을 얻습니다. 순서통계량 $z_{(i)}$와 $p_{(i)} = S_0(z_{(i)})$를 대입하면 $\mathcal{D}_q$ 규칙은 경험적 베이즈 규칙과 정확히 동치입니다.

$$
p_{(i)} \le \frac{i}{N} q \iff \widehat{\text{Fdr}}(z_{(i)}) \le \pi_0 q
$$

---

## 15.4 국소 거짓 발견율(Local FDR)

꼬리 영역 $z_i \ge z_0$ 전체의 평균 오류율인 $\text{Fdr}(z_0)$는 $z_0$ 근처 경계 사례의 오류율을 과소평가할 수 있습니다. 특정 지점 $z_0$에서의 사후 귀무 확률을 **국소 거짓 발견율(local false-discovery rate)**로 정의합니다.

$$
\text{fdr}(z_0) = \Pr\{\text{사례 } i\text{가 귀무} \mid z_i = z_0\} = \frac{\pi_0 f_0(z_0)}{f(z_0)}
$$

반대 개념인 참 발견율(true-discovery rate)은 $\text{tdr}(z_0) = 1 - \text{fdr}(z_0) = \pi_1 f_1(z_0)/f(z_0)$입니다.

<figure markdown>
![15장: 대규모 검정의 두 집단 모형과 국소 FDR](images/ch15-two-groups-fdr.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 15.1.</b> 두 집단 혼합 분포에서 꼬리 Fdr(z)와 국소 fdr(z)의 관계</span>

관측 밀도 $f(z) = \pi_0 f_0(z) + \pi_1 f_1(z)$(파란 실선)와 가중 귀무 밀도 $\pi_0 f_0(z)$(붉은 점선)를 비교합니다. 꼬리 거짓 발견율 $\text{Fdr}(z_0)$는 $z \ge z_0$ 구간의 면적 비율이며, 국소 거짓 발견율 $\text{fdr}(z_0)$는 지점 $z_0 = 2.6$에서의 높이 비율 $\pi_0 f_0(z_0) / f(z_0)$입니다.
</figcaption>
</figure>

실제 추정량 $\widehat{\text{fdr}}(z_0) = \pi_0 f_0(z_0) / \hat{f}(z_0)$에서 분모 $\hat{f}(z)$는 히스토그램 구간 빈도에 푸아송 로그-다항 회귀(Lindsey's method)를 적합하여 매끄럽게 추정합니다. `prostate` 데이터에서는 $4$차 로그-다항식이 $3$차 모형의 잔차 이탈도(residual deviance) $137.1$을 $65.3$까지 낮추며 안정적으로 적합됩니다.

경험적 기준선 $\widehat{\text{fdr}}(z) \le 0.2$는 베이즈 인자(Bayes factor) $f_1(z) / f_0(z) \ge 4 \pi_0 / \pi_1$에 해당하며, $\pi_0 \ge 0.9$일 때 $f_1(z)/f_0(z) \ge 36$을 뜻합니다. 두 기준은 평균 관계 $\text{Fdr}(z_0) = E\{\text{fdr}(z) \mid z \ge z_0\}$로 이어집니다. 레만 대립가설(Lehmann alternative) $\log S_1(z) = \gamma \log S_0(z)$($\gamma = 1/2$) 아래에서 $\text{fdr}(z) \doteq \text{Fdr}(z) / \gamma \approx 2\,\text{Fdr}(z)$가 성립하므로, $\widehat{\text{fdr}} \le 0.2$ 기준이 $\widehat{\text{Fdr}} \le 0.1$ 기준과 일관됩니다. `prostate` 데이터에서 $\widehat{\text{fdr}}(z_i) \le 0.2$를 만족하는 유전자는 우측 꼬리 $z_i \ge 3.34$에서 $27$개, 좌측 꼬리 $z_i \le -3.40$에서 $25$개입니다.

---

## 15.5 영분포(Null Distribution)의 선택

이론적 영분포 $\mathcal{N}(0, 1)$은 실제 대규모 데이터에서 너무 좁은 경우가 많습니다. 2006년 뉴욕시 경찰관 $N = 2749$명의 불심검문 인종 편향 데이터(`police`)가 대표적 사례입니다.

이 데이터에 이론적 영분포 $\mathcal{N}(0, 1)$을 적용하면 $\widehat{\text{fdr}}(z_i) \le 0.2$를 만족하는 경찰관이 우측 꼬리($z_i \ge 2.50$)에서 $125$명, 좌측 꼬리에서 $91$명으로 총 $216$명이나 지목됩니다. 하지만 중앙 구간 $\mathcal{A}_0 = [-1.8, 2.0]$에서 비귀무 성분이 없다고 가정하고(`locfdr` 방법) 경험적 영분포(empirical null) $\mathcal{N}(\delta_0, \sigma_0^2)$을 추정하면 결과가 크게 달라집니다.

$$
(\hat{\delta}_0, \hat{\sigma}_0, \hat{\pi}_0) = (0.10, 1.40, 0.989)
$$

즉 실제 귀무 분포의 표준편차가 $1$이 아니라 $1.40$입니다. 이 경험적 영분포를 기준으로 $\widehat{\text{fdr}}(z_i) \le 0.2$를 적용하면 $4$명의 경찰관만 지목됩니다($5$번째 사례는 $\widehat{\text{fdr}} = 0.38$).

이론적 영분포가 어긋나는 네 가지 주요 원인은 다음과 같습니다.

1. **점근 근사의 실패**: 소표본이나 비정규 분포로 인해 극단 꼬리 근사가 부정확합니다.
2. **사례 간 상관관계**: 유전자나 픽셀이 서로 상관되면 히스토그램 구간 빈도의 분산이 $\text{var}(y_k) \doteq \mu_k + \alpha^2 c_k$ 형태로 커집니다(`prostate` 데이터의 제곱근 평균 상관 $\hat{\alpha} \approx 0.016$).
3. **미관측 공변량**: 실험 배치, 나이, 지역 등 교란 요인이 영분포 분산을 키웁니다.
4. **효과 크기 모형**: 미세한 배경 효과가 귀무 집단 자체의 분산을 넓힙니다.

순열 영분포(permutation null)는 첫 번째 원인인 점근 근사 오류만 교정할 뿐, 관측 데이터 내 상관관계나 미관측 공변량 문제를 해결하지 못합니다.

---

## 15.6 관련성 문제: "어느 집단과 비교할 것인가"

난독증 아동 $6$명과 대조군 아동 $6$명의 뇌 확산텐서영상(`DTI`) 데이터는 $N = 15,443$개 복셀(voxel)을 포함합니다. 전체 복셀에 대해 경험적 영분포를 추정하면 $(\hat{\delta}_0, \hat{\sigma}_0, \hat{\pi}_0) = (-0.12, 1.06, 0.984)$이고, $\widehat{\text{fdr}} \le 0.20$ 기준($z_i \ge 3.17$)으로 $149$개 복셀이 선택됩니다(이론적 영분포 기준은 $z_i \ge 3.07$에서 $177$개).

그러나 $z_i$를 뇌의 앞뒤 위치 좌표 $x_i$에 따라 그리면 $50 \le x_i \le 70$ 구간($4653$개 복셀)에서 배경 값이 전반적으로 상승하는 파동이 관찰됩니다. 비교 대상을 이 핵심 구간 $x \in [50, 70]$으로 한정해 경험적 영분포를 다시 추정하면 $(0.23, 1.18, 0.970)$을 얻고, 유의 복셀은 $66$개($z_i \ge 3.57$)로 줄어듭니다. 이는 대규모 검정에서 어떤 참조 집단(reference class)을 함께 묶어 경험적 영분포를 추정할지 결정해야 하는 관련성(relevance) 문제를 보여줍니다.

---

## 이 장의 요약

| 개념 / 방법 | 핵심 수식 또는 기준 | 특징과 용도 |
| :--- | :--- | :--- |
| FWER (본페로니) | $p_i \le \alpha / N$ | 단 하나의 거짓 양성도 허용하지 않아 대규모 검정에서 검정력이 낮음 |
| 벤자미니-호흐베르크 ($\mathcal{D}_q$) | $i_{\max} = \max\{i : p_{(i)} \le \frac{i}{N} q\}$ | 기대 거짓 발견 비율 $\text{FDR} = \pi_0 q \le q$를 제어 |
| 베이즈 꼬리 Fdr | $\text{Fdr}(z_0) = \pi_0 S_0(z_0) / S(z_0)$ | $z_i \ge z_0$ 영역의 사후 귀무 확률 ($\mathcal{D}_q$와 동치) |
| 국소 fdr | $\text{fdr}(z_0) = \pi_0 f_0(z_0) / f(z_0)$ | 지점 $z_0$에서의 사후 귀무 확률, 통상 $\widehat{\text{fdr}} \le 0.2$ 적용 |
| 경험적 영분포 | $\mathcal{N}(\hat{\delta}_0, \hat{\sigma}_0^2)$ | 상관관계와 미관측 교란 요인으로 넓어진 실제 귀무 분포를 추정 |

다음 장인 [16장. 희소 모형과 라쏘](16-sparse-modeling-lasso.md)에서는 변수가 표본 수보다 훨씬 많은 고차원 데이터($p \gg n$)에서 $\ell_1$ 벌점을 이용해 변수 선택과 추정을 동시에 수행하는 방법을 살펴봅니다.
