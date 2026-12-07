---
title: 16장. 희소 모형과 라쏘
tags:
  - math
  - statistics
  - statistical-inference
  - lasso
  - sparse-modeling
---

# 16장. 희소 모형과 라쏘

유전체 데이터나 문서 분류처럼 설명 변수 수 $p$가 표본 수 $n$보다 훨씬 큰 넓은 데이터(wide data, $p \gg n$)에서는 고전적 최소제곱추정(OLS)이 유일해를 갖지 못하고 과적합됩니다. 이 장은 모형의 해석 가능성과 예측 성능을 동시에 확보하는 희소 모형(sparse modeling)과 $\ell_1$ 정규화 기법인 라쏘(Lasso), 최소각 회귀(LAR), 좌표 하강법, 선택 후 추론을 다룹니다.

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 16: Sparse Modeling and the Lasso (pp. 298–323)
    - 핵심 데이터 예시: `spam` (스팸 메일 분류, $p = 57$ 및 상호작용 $p = 3061$), `HIV` (약물 내성 돌연변이, $p = 30$)

---

## 16.1 전진 단계적 회귀와 스팸 데이터

가장 직접적인 희소 모형은 크기 $k$인 모든 부분집합 중 잔차제곱합(RSS)을 최소화하는 **최적 부분집합 선택(best-subset selection)**입니다. 하지만 후보 부분집합 수가 $2^p$개이므로 $p > 40$이면 계산이 NP-완전 문제로 치닫습니다.

실용적 대안인 **전진 단계적 회귀(forward stepwise regression)**는 공집합에서 출발해 매 단계 잔차 상관이 가장 큰 변수 하나를 탐욕적으로 추가하여 중첩된 활성 집합 열 $\emptyset \subset \mathcal{A}_1 \subset \mathcal{A}_2 \subset \dots$을 만듭니다. 모형 크기는 $K$-겹 교차검증(통상 $K = 10$)으로 고릅니다. 선형 회귀($n > p$)에서는 QR 분해 갱신으로 전체 경로를 OLS $1$회 비용 수준으로 계산합니다. 로지스틱 회귀에서는 반복 재가중 최소제곱(IRLS) 이차 근사 기반 스코어 검정을 써서 단계당 $O((p - r)rn)$ 비용으로 처리합니다.

스팸 분류 데이터(`spam`, $p = 57$개 예측 변수, 훈련 $3065$건, 검증 $1536$건, 반응 $+1/-1$)에 전진 단계적 회귀를 적용하면 검증 오차가 약 $25$단계 부근에서 평탄해지며, 로지스틱 회귀가 선형 회귀보다 낮은 오차율을 기록합니다.

---

## 16.2 라쏘($\ell_1$ 정규화)의 정의와 기하학

티비시라니(Tibshirani, 1996)가 제안한 라쏘(Lasso)는 계수 벡터의 $\ell_1$-노름 $\|\beta\|_1 = \sum_{j=1}^p |\beta_j|$을 제약하면서 제곱오차를 최소화합니다.

$$
\min_{\beta_0 \in \mathbb{R},\, \beta \in \mathbb{R}^p} \frac{1}{n} \sum_{i=1}^n (y_i - \beta_0 - x_i' \beta)^2 \qquad \text{subject to } \|\beta\|_1 \le t
$$

예산 $t = 0$이면 상수 평균 모형이 되고, $n > p$일 때 $t = \|\hat{\beta}_{\text{OLS}}\|_1$이면 비제약 OLS 해와 일치합니다. $p > n$인 경우 $t$를 크게 늘리면 최소 $\ell_1$-노름 보간 해(minimum-$\ell_1$-norm interpolant)로 수렴합니다. 제곱오차를 음의 로그우도 $L(y_i, \beta_0 + \beta' x_i)$로 바꾸면 일반화 라쏘(로지스틱 회귀 등)로 확장됩니다.

<figure markdown>
![16장: 라쏘(L1) 대 리지(L2)의 기하학과 LAR 정규화 경로](images/ch16-lasso-geometry-lar.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 16.1.</b> 라쏘($\ell_1$)와 리지($\ell_2$) 제약의 기하학 및 구간 선형 정규화 경로</span>

왼쪽은 잔차제곱합 등고선과 제약 영역의 접점을 비교합니다. $\ell_1$ 마름모는 축 위의 뾰족한 모서리에서 등고선과 만나 희소해($\beta_1 = 0$)를 내는 반면, $\ell_2$ 원은 축과 무관한 지점에서 접합니다. 오른쪽은 $\ell_1$ 예산 $\|\beta\|_1$이 증가함에 따라 활성 변수가 순차적으로 진입하는 구간 선형(piecewise linear) 정규화 경로를 나타냅니다.
</figcaption>
</figure>

---

## 16.3 라그랑주 형식과 KKT 조건

반응변수 $y$와 표준화된 예측 행렬 $X$를 중심화(centering)하면 절편 $\beta_0$을 소거하고 라그랑주(Lagrange) 형식으로 쓸 수 있습니다.

$$
\min_{\beta \in \mathbb{R}^p} \left\{ \frac{1}{2n} \|y - X\beta\|_2^2 + \lambda \|\beta\|_1 \right\}
$$

볼록 최적화의 부미분(subgradient) KKT 조건은 다음과 같습니다.

$$
-\frac{1}{n} \langle x_j, y - X\hat{\beta} \rangle + \lambda s_j = 0, \qquad s_j \in \text{sign}(\hat{\beta}_j)
$$

여기서 $s_j$는 $\hat{\beta}_j \ne 0$일 때 $\text{sign}(\hat{\beta}_j)$이고, $\hat{\beta}_j = 0$일 때 구간 $[-1, 1]$의 값입니다. 따라서 활성 집합 $\mathcal{A} = \{j : \hat{\beta}_j \ne 0\}$에 속한 변수는 잔차와의 내적 크기가 정확히 $\lambda$로 같고, 비활성 변수는 $\lambda$ 이하입니다.

$$
\left|\frac{1}{n}\langle x_j, y - X\hat{\beta} \rangle\right| = \lambda \quad (j \in \mathcal{A}), \qquad \left|\frac{1}{n}\langle x_j, y - X\hat{\beta} \rangle\right| \le \lambda \quad (j \notin \mathcal{A})
$$

모든 계수가 $0$이 되는 최소 벌점값은 $\lambda_{\max} = \max_j \frac{1}{n} |\langle x_j, y \rangle|$입니다. 활성 집합 $\mathcal{A}$와 부호 벡터 $s_{\mathcal{A}}$가 바뀌지 않는 두 매듭점(knot) $\lambda_1 > \lambda_2$ 사이에서 해는 선형적으로 변합니다.

$$
\hat{\beta}_{\mathcal{A}}(\lambda_2) - \hat{\beta}_{\mathcal{A}}(\lambda_1) = (\lambda_1 - \lambda_2)(X_{\mathcal{A}}' X_{\mathcal{A}})^{-1} s_{\mathcal{A}}
$$

즉 라쏘 해 경로 $\hat{\beta}(\lambda)$는 $\lambda$에 대한 **구간 선형(piecewise linear)** 함수입니다.

---

## 16.4 최소각 회귀(LAR)와 자유도

최소각 회귀(Least-Angle Regression, LAR)는 전진 단계적 회귀의 민주적 버전입니다. 현재 활성 집합 $\mathcal{A}$의 잔차 내적 크기를 모두 $\lambda$로 동일하게 유지하는 방향 $\delta = \frac{1}{\lambda_{k-1}}(X_{\mathcal{A}}' X_{\mathcal{A}})^{-1} X_{\mathcal{A}}' r_{k-1}$을 따라 $\beta$를 이동시킵니다. 그러다 비활성 변수 $x_\ell$의 잔차 내적이 $|\langle x_\ell, r(\lambda) \rangle| = \lambda$로 따라잡히면 $\ell$을 $\mathcal{A}$에 추가합니다.

LAR 경로에서 0이 아닌 계수가 다음 변수가 진입하기 전에 $0$을 교차하면 그 변수를 $\mathcal{A}$에서 제거하고 방향을 다시 계산하는 수정 규칙(3(c)+)을 적용하면, LAR 경로는 정확히 라쏘 해 경로와 일치합니다.

모형의 유효 자유도(degrees of freedom)는 $\text{df} = \frac{1}{\sigma^2} \sum_{i=1}^n \text{cov}(y_i, \hat{y}_i)$로 정의됩니다. LAR과 라쏘는 변수 선택 탐색 비용과 수축(shrinkage) 효과가 상쇄되어, 일반 조건 아래에서 매 단계 자유도를 정확히 $1$씩 소모합니다.

$$
\text{df}(\lambda) = E\left[|\mathcal{A}(\lambda)|\right]
$$

반면 수축 없는 전진 단계적 회귀는 탐색 비용 때문에 변수 하나를 고를 때마다 자유도를 $1$보다 크게 소모합니다.

---

## 16.5 좌표 하강법과 일래스틱 넷

로지스틱 회귀 같은 일반화 선형 모형에서는 라쏘 경로가 구간 선형이 아닙니다. 로지스틱 라쏘 목적함수는 다음과 같습니다.

$$
\min_{\beta_0, \beta} \left\{ -\frac{1}{n} \sum_{i=1}^n \left[y_i \log \mu_i + (1 - y_i)\log(1 - \mu_i)\right] + \lambda \|\beta\|_1 \right\}
$$

이를 빠르고 안정적으로 푸는 표준 알고리즘이 경로 기반 **좌표 하강법(path-wise coordinate descent, `glmnet`)**입니다.

1. $\lambda_{\max}$부터 $\epsilon \lambda_{\max}$($\epsilon = 0.001$)까지 로그 스케일 격자 $100$개를 만듭니다.
2. 이전 $\lambda_k$의 해를 다음 $\lambda_{k+1}$의 초기값(warm start)으로 넘깁니다.
3. 강한 규칙(strong rules) $|\langle x_j, r \rangle_w| \ge \lambda_{k+1} - (\lambda_k - \lambda_{k+1})$으로 후보 변수를 걸러 활성 집합 위주로 반복합니다.
4. 가중 표준화 좌표 $j$에 대한 1차원 갱신은 연성 임계값(soft-thresholding) 연산자로 닫힌 해를 가집니다.

$$
\tilde{\beta}_j = \sum_{i=1}^n w_i x_{ij} r_i, \qquad \hat{\beta}_j = \text{sign}(\tilde{\beta}_j)(|\tilde{\beta}_j| - \lambda)_+
$$

상관관계가 높은 변수 집단에서 라쏘는 하나만 임의로 고르는 경향이 있습니다. **일래스틱 넷(elastic net)**은 $\ell_1$과 $\ell_2$ 벌점을 결합해 상관 변수들을 함께 선택하거나 탈락시킵니다.

$$
P_\alpha(\beta) = \frac{1}{2}(1 - \alpha)\|\beta\|_2^2 + \alpha \|\beta\|_1, \qquad \hat{\beta}_j = \frac{\text{sign}(\tilde{\beta}_j)(|\tilde{\beta}_j| - \alpha\lambda)_+}{1 + (1 - \alpha)\lambda}
$$

`spam` 데이터에 모든 쌍별 상호작용 항을 추가하면 예측 변수가 $p = 3061$개로 늘어납니다. 주효과만 넣은 라쏘의 검증 오차는 $0.071$이었습니다. 상호작용 항을 포함한 라쏘는 최대 활성 변수 $682$개를 거치며 $6$초 만에 적합되고 검증 오차를 $0.057$까지 낮춥니다. 반면 전진 단계적 로지스틱 회귀는 $134$개 변수에서 수렴 문제로 중단되었고 검증 오차는 $0.064$에 머물렀습니다.

---

## 16.6 선택 후 추론(Post-Selection Inference)

데이터를 보고 변수 집합 $\mathcal{A}$를 선택한 뒤 그 집합 위에서 고전적 $p$-값이나 신뢰구간을 계산하면 선택 편향 때문에 거짓 양성이 급증합니다. 이를 해결하는 두 가지 접근이 있습니다.

1. **편향 제거(Debiasing)**: 라쏘 추정량의 바이어스를 보정해 전체 $p$차원 모수 벡터의 점근 신뢰구간을 구합니다.
2. **조건부 선택 후 추론(Conditional Post-Selection Inference)**: 특정 활성 집합 $\mathcal{A}$와 부호 $s_{\mathcal{A}}$가 선택되는 사건 $\{y \in \mathbb{R}^n : \hat{\mathcal{A}}(y) = \mathcal{A},\, \hat{s}_{\mathcal{A}}(y) = s_{\mathcal{A}}\}$이 $y$ 공간에서 볼록 다면체(convex polytope)를 이룬다는 사실을 이용합니다. 이 다면체 조건부 분포는 절단 정규분포 또는 절단 $t$-분포로 유도됩니다(`selectiveInference`).

`HIV` 약물 내성 데이터($30$개 돌연변이 후보 위치)에서 $10$-겹 교차검증($\lambda = 0.003$)으로 라쏘를 적합하면 $7$개 위치(`s5, s8, s9, s16, s25, s26, s28`)가 선택됩니다. 선택을 무시한 단순 $95\%$ 신뢰구간에서는 $3$개가 유의하고 $2$개가 경계에 걸칩니다. 그러나 선택 조건을 반영한 신뢰구간은 폭이 훨씬 넓어지며, `s25` 한 위치만 통계적으로 유의하게 남습니다.

---

## 16.7 연결점과 확장

$\ell_1$ 로지스틱 회귀와 $\ell_1$ 서포트 벡터 머신(SVM)은 분리 가능한 데이터에서 벌점이 $0$으로 갈 때 모두 $\ell_\infty$ 최대 마진 분리 초평면으로 수렴합니다. 또한 미소 전진 단계적 부스팅($i$FS)의 학습률 $\epsilon$을 매우 작게 잡으면 트리 공간에서의 단조 라쏘 경로와 유사해집니다.

이 밖에도 변수 그룹 단위로 희소성을 주는 그룹 라쏘($\sum \|\theta_k\|_2$), 역공분산 행렬을 추정하는 그래픽 라쏘(graphical lasso), 희소 주성분 분석(Sparse PCA), 행렬 완성을 위한 핵 노름(nuclear norm) 정규화로 확장됩니다.

---

## 이 장의 요약

| 기법 / 개념 | 핵심 수식 또는 메커니즘 | 주요 성질 |
| :--- | :--- | :--- |
| 전진 단계적 회귀 | 탐욕적 변수 추가 ($\emptyset \subset \mathcal{A}_1 \subset \dots$) | 비볼록 이산 탐색, 자유도가 단계당 $1$보다 큼 |
| 라쏘 (Lasso) | $\frac{1}{2n}\|y - X\beta\|_2^2 + \lambda\|\beta\|_1$ | $\ell_1$ 마름모 모서리로 희소해 생성, 구간 선형 경로 |
| 최소각 회귀 (LAR) | 활성 내적을 동일하게 유지하며 이동 | $3\text{(c)}+$ 수정 시 라쏘 경로와 일치, 단계당 $\text{df} = 1$ |
| 좌표 하강법 (`glmnet`) | 연성 임계값 $\text{sign}(\tilde{\beta}_j)(|\tilde{\beta}_j| - \lambda)_+$ | warm start와 강한 규칙으로 $p \gg n$에서도 고속 계산 |
| 선택 후 추론 | 볼록 다면체 조건부 절단 분포 | 변수 선택 편향을 제거해 타당한 신뢰구간 제공 |

다음 장인 [17장. 랜덤 포레스트와 부스팅](17-random-forests-boosting.md)에서는 약한 결정 트리를 병렬 평균하거나 순차 누적하여 높은 예측 성능을 달성하는 앙상블 기법을 살펴봅니다.
