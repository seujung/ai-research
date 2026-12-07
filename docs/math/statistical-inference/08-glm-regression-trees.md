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

관측 비율 $p_i = y_i / n_i$와 적합 확률 $\hat{\pi}_i$ 사이의 거리는 이항 **이탈도(deviance)**로 잽니다.

$$
D(p_i, \hat{\pi}_i) = 2n_i\left[p_i \log\left(\frac{p_i}{\hat{\pi}_i}\right) + (1 - p_i)\log\left(\frac{1 - p_i}{1 - \hat{\pi}_i}\right)\right]
$$

로지스틱 회귀의 최대우도추정은 총 이탈도 $\sum D(p_i, \hat{\pi}_i)$를 최소화하는 작업과 같습니다. 고차원 데이터인 스팸(spam) 분류 데이터($N = 4{,}601$개 이메일, 스팸 비율 $40\%$, 예측변수 $p = 57$개)에 로지스틱 회귀를 적용하면 변수가 많아 계수 추정치가 크게 불안정해지는 현상도 나타납니다(예: `george` 계수 $-39.62$, $\mathrm{se} = 7.12$).

---

## 8.2 일반화 선형 모형 (Generalized Linear Models)

넬더와 웨더번(Nelder & Wedderburn 1972)이 정립한 **일반화 선형 모형(GLM)**은 정규, 푸아송, 이항, 감마 분포를 하나의 단일 모수 지수족으로 통합합니다.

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

기댓값 $\mu = \dot{\gamma}(\lambda)$로 지수족 밀도를 다시 쓰면 **호프딩 보조정리(Hoeffding's lemma)**가 성립합니다.

$$
f_\mu(y) = f_y(y)\,e^{-D(y, \mu)/2}
$$

따라서 모든 GLM에서 최대우도추정량을 구하는 일은 총 이탈도 $\sum_{i=1}^N D(y_i, \mu_i(\boldsymbol{\alpha}))$를 최소화하는 일과 동치입니다. 통계 모형화는 정확한 계산이 가능한 정규 이론에서 시작해 부분적으로 정확한 지수족(GLM)을 거쳐 점근 이론에 의존하는 일반 모형으로 넓어집니다.

---

## 8.3 푸아송 회귀 (Poisson Regression)

도수 데이터 $y_i \sim \mathrm{Poi}(\mu_i)$에는 로그 연결함수 $\lambda_i = \log \mu_i = \boldsymbol{x}_i'\boldsymbol{\alpha}$를 결합한 **푸아송 회귀**를 적용합니다. 로와 스필라(Loh & Spillar 1988)의 은하수 관측 데이터는 486개 은하를 적색편이 로그값 $r$($1.22 \le r \le 3.32$)과 겉보기 등급 $m$($17.2 \le m \le 21.5$)의 $18 \times 15 = 270$개 격자에 담았습니다.

기하학적 절단(spatial truncation) 효과를 반영하기 위해 $\boldsymbol{X} = [\boldsymbol{r}, \boldsymbol{m}, \boldsymbol{r}^2, \boldsymbol{r}\boldsymbol{m}, \boldsymbol{m}^2]$의 2차 다항식 구조 행렬로 절단 이변량 정규분포를 적합할 수 있습니다. 적합도는 이탈도 잔차 $Z_{jk} = \mathrm{sign}(y_{jk} - \hat{\mu}_{jk}) D(y_{jk}, \hat{\mu}_{jk})^{1/2}$의 제곱합으로 점검합니다. 관측된 총합은 $\sum Z_{jk}^2 = 610$으로, 모형이 맞을 때 기대되는 자유도 기준값 $270$보다 훨씬 커서 고차항이 더 필요함을 시사합니다.

---

## 8.4 회귀 트리 (Regression Trees)

회귀 규칙 $r_{\boldsymbol{d}}(x)$는 크게 예측(prediction), 기댓값 곡면 $S = \{E(y \mid x)\}$ 추정(estimation), 그리고 설명(explanation)의 세 가지 목적으로 쓰입니다. 브레이먼 등(Breiman et al. 1984)의 **회귀 트리(CART)**는 변수의 구간을 반복적으로 이진 분할(recursive partitioning)합니다.

노드 $k$의 관측치 $N_k$개를 특정 변수 임계값으로 왼쪽($N_{kl}$, 평균 $m_{kl}$)과 오른쪽($N_{kr}$, 평균 $m_{kr}$)으로 나눌 때, 두 하위 노드의 잔차 제곱합 합계 $s_{k,\text{left}}^2 + s_{k,\text{right}}^2$를 최소화하는 분할을 택합니다. 이는 다음 분산 감소량을 최대화하는 것과 같습니다.

$$
\frac{N_{kl} N_{kr}}{N_k}(m_{kl} - m_{kr})^2
$$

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
