---
title: 17장. 랜덤 포레스트와 부스팅
tags:
  - math
  - statistics
  - statistical-inference
  - random-forests
  - boosting
---

# 17장. 랜덤 포레스트와 부스팅

단일 회귀·분류 트리는 변수를 자동 선택하고 혼합형 변수나 결측치를 자연스럽게 다루지만, 분지 깊이가 커지면 분산이 급증해 예측력이 떨어집니다. 랜덤 포레스트(Random Forests)와 부스팅(Boosting)은 여러 트리를 결합해 약한 학습기를 고성능 예측기로 바꿉니다. 두 기법은 정반대 원리로 작동합니다. 랜덤 포레스트는 깊은 트리 여러 개를 무작위 데이터에 적합해 평균함으로써 **분산을 줄이고**, 부스팅은 얕은 트리를 잔차에 순차 누적해 **편향을 줄입니다**.

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 17: Random Forests and Boosting (pp. 324–350)
    - 핵심 데이터 예시: `spam` (스팸 메일 분류), `ALS` (루게릭병 진행 예측, 훈련 $n = 1197, p = 369$, 검증 $625$)

---

## 17.1 랜덤 포레스트

`spam` 데이터에서 가지치기한 단일 트리의 검증 오차는 $9.3\%$입니다(주효과 라쏘 $7.1\%$, 상호작용 라쏘 $5.7\%$). 랜덤 포레스트(Breiman, 2001)는 두 가지 무작위화를 결합해 단일 트리의 높은 분산을 억제합니다.

1. **부트스트랩 표본추출**: 훈련 데이터에서 복원 추출로 $n$개 크기의 부트스트랩 표본 $\mathbf{d}_b^*$를 생성합니다($b = 1, \dots, B$).
2. **분할 변수 무작위화**: 트리의 각 마디를 분할할 때 전체 $p$개 변수 중 무작위로 $m \le p$개만 후보로 고릅니다. 기본값은 분류 $m = \sqrt{p}$, 회귀 $m = p/3$입니다($m = p$이면 배깅, bagging).

$B$개의 깊은 트리를 적합해 얻은 최종 예측은 평균입니다.

$$
\hat{r}_{\text{rf}}(x_0) = \frac{1}{B} \sum_{b=1}^B \hat{r}_b(x_0)
$$

`spam` 데이터에서 $m = 7$ 랜덤 포레스트(검증 오차 약 $5\%$)와 배깅($m = 57$)은 모두 라쏘와 단일 트리를 앞지르며, $B = 500$ 부근에서 오차가 안정됩니다. 트리 수 $B$를 키워도 평균에 의한 분산 감소만 일어나므로 과적합이 발생하지 않습니다. 또한 랜덤 포레스트는 질의점 $x_0$와 같은 리프에 속한 훈련 표본에 가중치를 부여하는 적응형 최근접 이웃(adaptive nearest-neighbor) 추정량으로도 해석됩니다.

??? note "수식 배경과 전개: 트리 평균의 분산 공식과 무작위 변수 선택($m < p$)의 역할"

    **기호와 배경**: $\hat{r}_b(x_0)$는 $b$번째 트리가 입력 $x_0$에 대해 내놓은 예측값이고, $\frac{1}{B}\sum_{b=1}^B$는 $B$개 트리의 예측값을 모두 더해 $B$로 나눈 산술 평균입니다. $\text{Var}(\cdot)$는 예측값이 데이터 표본에 따라 얼마나 들쭉날쭉 변하는지 재는 분산이고, $\text{Cov}(\hat{r}_b, \hat{r}_{b'})$는 두 트리가 얼마나 같은 방향으로 함께 흔들리는지 재는 공분산입니다. 각 트리의 분산이 $\sigma^2$로 같고, 서로 다른 두 트리의 상관계수가 $\rho$($0 \le \rho \le 1$)라고 두면 배깅과 랜덤 포레스트의 차이가 한눈에 보입니다.

    **단계별 전개**:

    1. 합의 분산 공식을 이용해 $B$개 트리 평균의 분산을 펼칩니다. 총 $B \times B = B^2$개의 쌍 $(b, b')$ 중 자기 자신과의 쌍($b = b'$)이 $B$개, 서로 다른 쌍($b \ne b'$)이 $B(B-1)$개 있습니다.

    $$
    \text{Var}\left(\frac{1}{B}\sum_{b=1}^B \hat{r}_b(x_0)\right) = \frac{1}{B^2}\left(\sum_{b=1}^B \text{Var}(\hat{r}_b(x_0)) + \sum_{b \ne b'} \text{Cov}(\hat{r}_b(x_0), \hat{r}_{b'}(x_0))\right)
    $$

    2. 각 대각항 $\text{Var}(\hat{r}_b) = \sigma^2$와 비대각항 $\text{Cov}(\hat{r}_b, \hat{r}_{b'}) = \rho \sigma^2$를 대입해 정리합니다.

    $$
    = \frac{1}{B^2}\left(B\sigma^2 + B(B-1)\rho\sigma^2\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2
    $$

    3. 트리 수 $B$를 크게 늘리면($B \to \infty$) 두 번째 항 $\frac{1-\rho}{B}\sigma^2$는 $0$으로 사라지지만, 첫 번째 항 $\rho\sigma^2$는 남습니다.
    4. 배깅($m = p$)에서는 모든 트리가 매 마디에서 가장 강력한 변수 몇 개를 반복해서 고르므로 트리 모양이 비슷해져 상관계수 $\rho$가 커집니다. 반면 랜덤 포레스트는 후보 변수를 $m < p$개로 무작위 제한해 트리끼리 서로 다른 변수를 쓰게 만드므로 $\rho$를 크게 낮출 수 있습니다(단, $m$이 너무 작으면 개별 트리 분산 $\sigma^2$가 커지므로 교차검증이나 OOB로 균형을 잡습니다).

    즉, 랜덤 포레스트는 개별 트리를 조금 약하게 만들더라도 트리 사이의 닮은 정도($\rho$)를 떨어뜨려 평균의 최종 분산을 낮추는 전략입니다.

    - **관련 기초 문서**: [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md), [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md), [확률론](../probability/index.md)

### Out-of-Bag(OOB) 오차와 표준오차

각 부트스트랩 표본 $\mathbf{d}_b^*$에 관측치 $i$가 포함되지 않을 확률($w_{bi}^* = 0$)은 약 $e^{-1} \approx 0.37$입니다. $i$번째 표본을 쓰지 않은 $B_i \approx 0.37B$개 트리만의 평균 예측 $\hat{r}_{\text{rf}}^{(i)}(x_i)$로 **OOB 오차**를 계산하면 별도 교차검증 없이 LOOCV와 동등한 오차 추정치를 얻습니다.

$$
\text{err}_{\text{OOB}} = \frac{1}{n} \sum_{i=1}^n L\left[y_i, \hat{r}_{\text{rf}}^{(i)}(x_i)\right]
$$

예측치 $\hat{r}_{\text{rf}}(x_0)$의 표준오차는 잭나이프(jackknife) 또는 무한소 잭나이프(infinitesimal jackknife)로 추정합니다.

$$
\hat{V}_{\text{jack}}(\hat{r}_{\text{rf}}(x_0)) = \frac{n - 1}{n} \sum_{i=1}^n \left(\hat{r}_{\text{rf}}^{(i)}(x_0) - \hat{r}_{\text{rf}}(x_0)\right)^2, \qquad \hat{V}_{\text{jack}}^u = \hat{V}_{\text{jack}} - (e - 1)\frac{n}{B}\hat{v}(x_0)
$$

여기서 $\hat{v}(x_0) = \frac{1}{B}\sum_{b=1}^B (\hat{r}_b(x_0) - \hat{r}_{\text{rf}}(x_0))^2$는 몬테카를로 분산 교정항입니다. 무한소 잭나이프 분산은 $\hat{V}_{\text{IJ}} = \sum_{i=1}^n \widehat{\text{cov}}_i^2 - \frac{n}{B}\hat{v}(x_0)$로 주어집니다. 변수 중요도 그림에서 $m = 7$ 랜덤 포레스트는 리지 회귀처럼 상관된 변수들에 중요도를 고르게 배분하는 반면, 배깅($m = 57$)은 소수 변수에 중요도를 집중시킵니다.

??? note "수식 배경과 전개: OOB 비율 $e^{-1} \approx 0.37$ 유도와 잭나이프 분산 교정항"

    **기호와 배경**: $n$은 훈련 데이터 개수, $w_{bi}^*$는 $b$번째 부트스트랩 표본에 $i$번째 관측치가 뽑힌 횟수입니다. $e \approx 2.718$은 자연상수이고, $\hat{r}_{\text{rf}}^{(i)}$는 $i$번 데이터가 한 번도 안 들어간($w_{bi}^* = 0$) 약 $B_i$개의 트리만 모아서 낸 평균 예측입니다. $\hat{V}_{\text{jack}}$는 표본을 하나씩 빼 보며 예측의 흔들림을 재는 잭나이프 분산 추정치이고, $\hat{v}(x_0)$는 부트스트랩을 유한 번($B$번)만 돌려서 생기는 시뮬레이션 분산입니다.

    **단계별 전개**:

    1. 먼저 OOB 확률을 구합니다. $n$개의 데이터에서 한 번 무작위로 뽑을 때 특정 데이터 $i$가 선택될 확률은 $\frac{1}{n}$이므로, 선택되지 않을 확률은 $1 - \frac{1}{n}$입니다.
    2. 복원 추출로 독립적으로 $n$번 뽑을 때 $i$번 데이터가 단 한 번도 뽑히지 않을 확률은 곱셈 법칙으로 다음과 같습니다.

    $$
    \Pr(w_{bi}^* = 0) = \left(1 - \frac{1}{n}\right)^n \xrightarrow{\;n \to \infty\;} e^{-1} \approx 0.3679
    $$

    3. 따라서 $B$개 트리 중 평균 $B_i \approx B e^{-1} \approx 0.37 B$개의 트리는 $i$번 데이터를 전혀 보지 못하므로, 추가 검증 세트 없이도 $i$번 표본의 정직한 예측 오차(OOB 오차)를 잴 수 있습니다.
    4. 이제 잭나이프 분산 교정항을 봅니다. 원래 이상적인 무한 부트스트랩($B \to \infty$) 잭나이프 분산이 $V_{\text{jack}}^{\infty}$라고 할 때, 유한한 $B$번만 뽑은 몬테카를로 평균에는 트리 자체의 분산 $\hat{v}(x_0)$에 의한 추가 잡음이 섞입니다.
    5. $B_i \approx B/e$개 평균 $\hat{r}_{\text{rf}}^{(i)}$와 $B$개 평균 $\hat{r}_{\text{rf}}$의 차이에 들어가는 추가 몬테카를로 분산은 $\frac{\hat{v}(x_0)}{B_i} - \frac{\hat{v}(x_0)}{B}$(두 평균이 겹치는 $B_i$개 트리 때문)입니다.

    $$
    \frac{\hat{v}(x_0)}{B / e} - \frac{\hat{v}(x_0)}{B} = \frac{e - 1}{B}\hat{v}(x_0)
    $$

    6. 이를 $i = 1, \dots, n$까지 합산하면 약 $(e - 1)\frac{n}{B}\hat{v}(x_0)$만큼 분산이 부풀려지므로, 원래 $\hat{V}_{\text{jack}}$에서 이 항을 빼 주어야 편향 없는 분산 추정치 $\hat{V}_{\text{jack}}^u$를 얻습니다.

    즉, 부트스트랩마다 약 $37\%$의 데이터가 남아 OOB 검증표 역할을 해 주며, 트리 수 $B$가 유한해서 생기는 거품 분산을 빼야 정확한 표준오차가 나옵니다.

    - **관련 기초 문서**: [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md), [11. 부트스트랩 신뢰 구간](11-bootstrap-confidence-intervals.md), [확률론](../probability/index.md)

---

## 17.2 제곱오차 손실 부스팅

부스팅은 초기에 $\hat{G}_0 \equiv 0$, 잔차 $r = y$로 둔 뒤 $b = 1, \dots, B$까지 다음 과정을 반복합니다.

1. 현재 잔차 $(X, r)$에 깊이 $d$(분할 수 $d$)인 작은 트리 $\tilde{g}_b$를 최우선 탐색(best-first)으로 적합합니다.
2. 수축 계수(learning rate) $\epsilon > 0$을 곱해 모형을 갱신합니다: $\hat{G}_b = \hat{G}_{b-1} + \epsilon \tilde{g}_b$.
3. 잔차를 갱신합니다: $r_i \leftarrow r_i - \epsilon \tilde{g}_b(x_i)$.

부스팅은 세 개의 조율 모수를 가집니다.

- **트리 수 $B$**: 랜덤 포레스트와 달리 $B$가 너무 크면 과적합이 일어납니다.
- **트리 깊이 $d$**: 변수 상호작용 차수를 결정합니다. $d = 1$(stump)이면 상호작용 없는 가법 모형 $\sum_j f_j(x_j)$을 적합하고, $d = k$이면 최대 $k$-차 상호작용까지 허용합니다.
- **수축 계수 $\epsilon$**: 작게 잡을수록 학습은 느려지지만 일반화 성능이 좋아지고 $B$ 선택에 덜 민감해집니다.

`ALS` 데이터(훈련 $n = 1197, p = 369$, 검증 $625$)에서 깊이 $d = 4$, 수축 계수 $\epsilon = 0.02$인 부스팅은 검증 MSE에서 랜덤 포레스트와 라쏘를 모두 앞섭니다($d = 4$는 약 $300$트리, $d = 7$은 약 $200$트리 이후 과적합). 최고 중요 변수는 `Onset.Delta`(상대 중요도 $100$)이며, 그다음 `last.slope.weight`와 `alsfrs.score.slope`(약 $40$)가 뒤따릅니다. `gbm` 구현처럼 매 단계 훈련 데이터의 $50\%$만 비복원 추출하는 확률적 부스팅은 배깅과 유사한 분산 감소 효과를 더합니다.

---

## 17.3 경사 부스팅(Gradient Boosting)

제곱오차 외의 일반 손실 함수 $L(y_i, \lambda_i)$에서는 자연 모수 $\lambda(x) = G_B(x) = \sum_{b=1}^B g_b(x; \gamma_b)$에 대해 함수 공간의 경사 하강법을 적용합니다. 이진 로지스틱 모형에서는 로그 오즈 $\lambda(x) = \log \frac{\Pr(Y=1 \mid X=x)}{\Pr(Y=0 \mid X=x)}$가 자연 모수입니다.

매 단계 $b$에서 현재 추정치 $\hat{G}_{b-1}(x_i)$에서의 점별 음의 경사(유사 잔차)를 계산합니다.

$$
r_i = -\left.\frac{\partial L(y_i, \lambda_i)}{\partial \lambda_i}\right|_{\lambda_i = \hat{G}_{b-1}(x_i)}
$$

그다음 $(x_i, r_i)$에 깊이 $d$인 회귀 트리 $g(x; \gamma)$를 제곱오차로 적합합니다. 프리드먼(Friedman)의 `gbm` 절차는 분할 영역이 정해진 뒤 각 터미널 노드의 상수값 $\gamma_t$를 원래 손실 함수 $L$ 기준으로 다시 최적화합니다. 마지막으로 $\hat{G}_b = \hat{G}_{b-1} + \epsilon g(x; \hat{\gamma}_b)$로 갱신합니다. `spam` 데이터에서 깊이 $4$ 경사 부스팅은 랜덤 포레스트보다 근소하게 낮은 오차를 보였으나(맥니마 검정상 통계적 유의차는 없음), 둘 다 배깅보다 우수했습니다.

??? note "수식 배경과 전개: 함수 공간 경사 하강법과 유사 잔차(Pseudo-residual)"

    **기호와 배경**: $L(y_i, \lambda_i)$는 정답 $y_i$와 현재 모형의 예측 점수 $\lambda_i = \hat{G}_{b-1}(x_i)$ 사이의 오차를 재는 임의의 미분 가능한 손실 함수입니다. $\frac{\partial L}{\partial \lambda_i}$는 예측 점수를 아주 조금 올렸을 때 손실이 얼마나 변하는지 나타내는 편미분 기울기입니다. 여기에 마이너스($-$)를 붙인 $r_i = -\frac{\partial L}{\partial \lambda_i}$는 손실을 가장 빠르게 줄이는 방향이라는 뜻에서 <strong>유사 잔차(pseudo-residual)</strong>라고 부릅니다.

    **단계별 전개**:

    1. 보통의 경사 하강법은 모수 벡터 $\theta$를 $\theta_{\text{new}} = \theta_{\text{old}} - \epsilon \nabla_\theta L$로 고칩니다. 경사 부스팅은 훈련 데이터 $x_1, \dots, x_n$에서의 예측값 벡터 $\boldsymbol{\lambda} = (G(x_1), \dots, G(x_n))^\top$ 자체를 모수처럼 취급해 총손실 $\sum_{i=1}^n L(y_i, \lambda_i)$를 줄입니다.
    2. 먼저 17.2절의 제곱오차 손실 $L(y_i, \lambda_i) = \frac{1}{2}(y_i - \lambda_i)^2$에 공식을 넣어 봅니다. 연쇄 법칙으로 $\lambda_i$에 대해 미분하면 다음과 같습니다.

    $$
    \frac{\partial L(y_i, \lambda_i)}{\partial \lambda_i} = -(y_i - \lambda_i) \implies r_i = -\left.\frac{\partial L}{\partial \lambda_i}\right|_{\lambda_i = \hat{G}_{b-1}(x_i)} = y_i - \hat{G}_{b-1}(x_i)
    $$

    3. 즉, 제곱오차에서는 음의 경사 $r_i$가 우리가 아는 보통의 잔차 $(y_i - \hat{y}_i)$와 정확히 같습니다.
    4. 이번에는 이진 분류($y_i \in \{0, 1\}$)의 로지스틱 손실(음의 로그우도)을 봅니다. 로그 오즈 $\lambda_i = \log \frac{p_i}{1 - p_i}$에 대해 확률 $p_i = \frac{e^{\lambda_i}}{1 + e^{\lambda_i}}$이고, 손실은 $L(y_i, \lambda_i) = -y_i \lambda_i + \log(1 + e^{\lambda_i})$입니다. 이를 $\lambda_i$로 미분합니다.

    $$
    \frac{\partial L(y_i, \lambda_i)}{\partial \lambda_i} = -y_i + \frac{e^{\lambda_i}}{1 + e^{\lambda_i}} = -(y_i - p_i) \implies r_i = y_i - p_i
    $$

    5. 분류에서도 유사 잔차는 "정답 레이블과 현재 예측 확률의 차이"가 되며, 새 트리 $g(x; \gamma)$가 이 음의 경사 벡터 $r = (r_1, \dots, r_n)^\top$을 최대한 닮도록 제곱오차로 적합하면 함수 공간에서 손실이 가장 가파르게 내려가는 방향으로 모형이 한 걸음 이동합니다.

    즉, 경사 부스팅은 어떤 손실 함수를 쓰든 "현재 손실을 가장 크게 줄이는 방향(음의 경사)"을 얕은 트리로 근사해 한 단계씩 더해 가는 방식입니다.

    - **관련 기초 문서**: [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md), [2. 선형 분류와 소프트맥스 회귀](../../ai/d2l/02-linear-classification.md), [볼록 최적화](../convex-optimization/index.md)

<figure markdown>
![17장: 랜덤 포레스트·부스팅과 분류 손실 함수](images/ch17-rf-boosting-loss.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 17.1.</b> 랜덤 포레스트 대 경사 부스팅의 앙상블 전략과 마진 손실 함수 비교</span>

왼쪽은 병렬 평균으로 분산을 줄이는 랜덤 포레스트와 순차 잔차 적합으로 편향을 줄이는 경사 부스팅을 대비합니다. 오른쪽은 마진 $m = yf(x)$에 따른 분류 손실 곡선을 보여줍니다. 지수 손실(AdaBoost)은 음의 마진에서 지수적으로 커지는 반면, 이항 편차(로지스틱)와 힌지 손실(SVM)은 선형으로 증가합니다.
</figcaption>
</figure>

---

## 17.4 에이다부스트(AdaBoost)와 지수 손실

반응변수 $y \in \{-1, +1\}$인 이진 분류에서 에이다부스트(AdaBoost)는 초기 가중치 $w_i = 1/n$에서 시작해 가중 분류 오차 $\text{err}_b$를 계산하고, $\alpha_b = \log[(1 - \text{err}_b) / \text{err}_b]$로 오분류 표본의 가중치를 $w_i \leftarrow w_i \exp(\alpha_b I[y_i \ne \hat{c}_b(x_i)])$만큼 키웁니다. 최종 분류기는 $\hat{C}_b(x) = \text{sign}[\sum_{\ell=1}^b \alpha_\ell \hat{c}_\ell(x)]$입니다.

에이다부스트는 **지수 손실(exponential loss)** $L_E(y, f(x)) = e^{-y f(x)}$을 사용하는 전진 단계적 가법 모형과 수학적으로 동치입니다. 지수 손실의 모집단 최소화 함수는 로지스틱 로그 오즈의 절반입니다.

$$
f^*(x) = \frac{1}{2} \log \frac{\Pr(y = +1 \mid x)}{\Pr(y = -1 \mid x)}
$$

이항 편차(binomial deviance) $L_B(y, f(x)) = \log(1 + e^{-2y f(x)})$도 같은 모집단 해를 갖습니다. 두 손실을 마진 $m = y f(x)$ 함수로 비교하면 우측 꼬리($m > 0$)에서는 똑같이 $0$으로 수렴하지만, 오분류 영역($m < 0$)에서 지수 손실은 지수적으로 폭증하고 이항 편차는 선형으로 증가합니다. 이 때문에 에이다부스트는 이상치나 레이블 잡음에 더 민감합니다.

??? note "수식 배경과 전개: 지수 손실과 이항 편차가 같은 로그 오즈의 절반을 찾는 이유"

    **기호와 배경**: 정답 레이블 $y$가 $+1$ 또는 $-1$일 때, 마진 $m = y f(x)$는 분류기가 정답과 같은 부호를 맞히면 양수($m > 0$), 틀리면 음수($m < 0$)가 되는 점수입니다. $p(x) = \Pr(y = +1 \mid x)$는 입력 $x$에서 정답이 $+1$일 실제 확률이며, 모집단 손실 최소화 함수 $f^*(x)$는 조건부 기댓값 $\mathbb{E}_{Y \mid x}[L(Y, f(x))]$를 가장 작게 만드는 이상적인 점수 함수입니다.

    **단계별 전개**:

    1. 먼저 지수 손실 $L_E(y, f) = e^{-yf}$의 조건부 기댓값을 $y = +1$(확률 $p(x)$)과 $y = -1$(확률 $1 - p(x)$)로 나누어 적습니다.

    $$
    \mathbb{E}_{Y \mid x}\left[e^{-Y f(x)}\right] = p(x) e^{-f(x)} + (1 - p(x)) e^{f(x)}
    $$

    2. 값 $f = f(x)$에 대해 미분해서 $0$으로 놓습니다($e^{-f}$의 미분은 $-e^{-f}$, $e^f$의 미분은 $e^f$).

    $$
    -p(x) e^{-f} + (1 - p(x)) e^{f} = 0 \implies \frac{p(x)}{1 - p(x)} = e^{2f} \implies f^*(x) = \frac{1}{2}\log \frac{p(x)}{1 - p(x)}
    $$

    3. 같은 방법으로 이항 편차 $L_B(y, f) = \log(1 + e^{-2yf})$의 조건부 기댓값을 써서 $f$로 미분합니다.

    $$
    \frac{\partial}{\partial f}\left[p(x)\log(1 + e^{-2f}) + (1 - p(x))\log(1 + e^{2f})\right] = p(x)\frac{-2e^{-2f}}{1 + e^{-2f}} + (1 - p(x))\frac{2e^{2f}}{1 + e^{2f}} = 0
    $$

    4. 분수를 간단히 정리하면 $\frac{e^{2f}}{1 + e^{2f}} = p(x)$가 되므로, 역시 $e^{2f} = \frac{p(x)}{1 - p(x)}$가 되어 완전히 같은 해 $f^*(x) = \frac{1}{2}\log\frac{p(x)}{1-p(x)}$를 얻습니다.
    5. 그러나 마진 $m = yf(x)$가 큰 음수($m \ll 0$, 즉 확신 있게 틀린 이상치)일 때 두 함수의 크기는 극명하게 갈립니다. $L_E(m) = e^{-m}$은 $m = -5$만 되어도 $e^5 \approx 148.4$로 폭발하는 반면, $L_B(m) = \log(1 + e^{-2m}) \approx \log(e^{-2m}) = -2m$은 $m = -5$에서 약 $10$ 정도로 선형 증가에 그칩니다.

    즉, 에이다부스트와 로지스틱 부스팅은 이상적인 목표 함수는 같지만, 에이다부스트는 틀린 표본에 지수적으로 큰 벌점을 매겨 잡음이 많은 데이터에서 흔들리기 쉽습니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [확률론](../probability/index.md), [2. 선형 분류와 소프트맥스 회귀](../../ai/d2l/02-linear-classification.md)

---

## 17.5 가법 모형과 라쏘 후처리

깊이 $1$ 스텀프를 쓰는 부스팅은 각 변수의 비선형 효과를 더하는 일반화 가법 모형(GAM, $\lambda(x) = \sum_{j=1}^p f_j(x_j)$)과 밀접합니다. 전통적 GAM은 역적합(backfitting) $\hat{f}_j \leftarrow \mathcal{S}_j(y - \sum_{\ell \ne j} \hat{f}_\ell)$으로 적합하는 반면, 부스팅은 한 번에 한 변수씩 작은 단계로 전진 갱신합니다.

또한 부스팅으로 생성한 트리 기저 함수 $\{\hat{g}_b(x)\}_{b=1}^B$에 음이 아닌 제약($\beta_b \ge 0$)을 둔 라쏘 후처리를 적용할 수 있습니다.

$$
\min_{\{\beta_b \ge 0\}} \sum_{i=1}^n L\left[y_i, \sum_{b=1}^B \hat{g}_b(x_i)\beta_b\right] + \lambda \sum_{b=1}^B |\beta_b|
$$

`ALS` 데이터에 이 후처리를 적용하면 원래 부스팅 트리 수의 $1/3$만 남기고도 대등한 검증 MSE를 유지합니다.

---

## 이 장의 요약

| 기법 | 기본 학습기와 결합 방식 | 주된 통계적 효과 | 핵심 조율 요소 |
| :--- | :--- | :--- | :--- |
| 배깅 ($m = p$) | 부트스트랩 표본 + 전체 변수 분할 평균 | 분산 감소 | 트리 수 $B$ (과적합 없음) |
| 랜덤 포레스트 | 부트스트랩 + $m < p$ 무작위 변수 분할 평균 | 트리 간 상관 감소로 추가 분산 감소 | $m$ ($\sqrt{p}$ 또는 $p/3$), $B$ |
| 경사 부스팅 | 얕은 트리($d$)를 음의 경사에 순차 누적 | 편향 감소, 상호작용 차수 제어 | 트리 수 $B$, 깊이 $d$, 수축률 $\epsilon$ |
| 에이다부스트 | 가중 오분류 재조정(지수 손실 동치) | 마진 최대화 분류 | 반복 횟수 $B$, 약분류기 복잡도 |

다음 장인 [18장. 신경망과 딥러닝](18-neural-networks-deep-learning.md)에서는 다층 비선형 표현을 역전파와 확률적 경사 하강법으로 학습해 이미지와 대규모 패턴 인식에서 두각을 나타낸 신경망과 합성곱 신경망(CNN)을 다룹니다.
