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

가장 직접적인 희소 모형은 크기 $k$인 모든 부분집합 중 잔차제곱합(RSS)을 최소화하는 <strong>최적 부분집합 선택(best-subset selection)</strong>입니다. 하지만 후보 부분집합 수가 $2^p$개이므로 $p > 40$이면 계산이 NP-완전 문제로 치닫습니다.

실용적 대안인 <strong>전진 단계적 회귀(forward stepwise regression)</strong>는 공집합에서 출발해 매 단계 잔차 상관이 가장 큰 변수 하나를 탐욕적으로 추가하여 중첩된 활성 집합 열 $\emptyset \subset \mathcal{A}_1 \subset \mathcal{A}_2 \subset \dots$을 만듭니다. 모형 크기는 $K$-겹 교차검증(통상 $K = 10$)으로 고릅니다. 선형 회귀($n > p$)에서는 QR 분해 갱신으로 전체 경로를 OLS $1$회 비용 수준으로 계산합니다. 로지스틱 회귀에서는 반복 재가중 최소제곱(IRLS) 이차 근사 기반 스코어 검정을 써서 단계당 $O((p - r)rn)$ 비용으로 처리합니다.

스팸 분류 데이터(`spam`, $p = 57$개 예측 변수, 훈련 $3065$건, 검증 $1536$건, 반응 $+1/-1$)에 전진 단계적 회귀를 적용하면 검증 오차가 약 $25$단계 부근에서 평탄해지며, 로지스틱 회귀가 선형 회귀보다 낮은 오차율을 기록합니다.

---

## 16.2 라쏘($\ell_1$ 정규화)의 정의와 기하학

티비시라니(Tibshirani, 1996)가 제안한 라쏘(Lasso)는 계수 벡터의 $\ell_1$-노름 $\|\beta\|_1 = \sum_{j=1}^p |\beta_j|$을 제약하면서 제곱오차를 최소화합니다.

$$
\min_{\beta_0 \in \mathbb{R},\, \beta \in \mathbb{R}^p} \frac{1}{n} \sum_{i=1}^n (y_i - \beta_0 - x_i' \beta)^2 \qquad \text{subject to } \|\beta\|_1 \le t
$$

예산 $t = 0$이면 상수 평균 모형이 되고, $n > p$일 때 $t = \|\hat{\beta}_{\text{OLS}}\|_1$이면 비제약 OLS 해와 일치합니다. $p > n$인 경우 $t$를 크게 늘리면 최소 $\ell_1$-노름 보간 해(minimum-$\ell_1$-norm interpolant)로 수렴합니다. 제곱오차를 음의 로그우도 $L(y_i, \beta_0 + \beta' x_i)$로 바꾸면 일반화 라쏘(로지스틱 회귀 등)로 확장됩니다.

??? note "수식 배경과 전개: 라쏘(Lasso) 목적함수와 뾰족한 $\ell_1$ 마름모가 계수를 0으로 만드는 이유"

    **기호와 배경**: $\min_{\beta_0 \in \mathbb{R},\, \beta \in \mathbb{R}^p}$는 실수 절편 $\beta_0$과 $p$개의 기울기 계수 묶음 $\beta = (\beta_1, \dots, \beta_p)^\top$를 조절해 식의 값을 가장 작게 만들라는 뜻입니다. $\frac{1}{n}\sum_{i=1}^n$은 $1$번부터 $n$번까지 모든 데이터의 오차를 더해 평균을 낸다는 기호이고, $x_i' \beta = \sum_{j=1}^p x_{ij}\beta_j$는 입력 변수와 계수를 각각 곱해 더한 선형 예측값입니다($'$는 벡터를 눕혀 곱하는 전치 기호). 제약식 $\|\beta\|_1 = \sum_{j=1}^p |\beta_j| \le t$는 모든 계수의 절댓값 합($\ell_1$-노름)이 예산 $t$를 넘지 못하게 막는 장치입니다. 불필요한 변수의 계수를 정확히 $0$으로 만들어 모형을 가볍게 해석하기 위해 이 제약을 씁니다.

    **단계별 전개**:

    1. 변수가 두 개($p = 2$)인 경우를 그려 봅니다. 절편을 뺀 평균 제곱오차 함수 $f(\beta_1, \beta_2) = \frac{1}{n}\sum_{i=1}^n (y_i - x_{i1}\beta_1 - x_{i2}\beta_2)^2$는 이차함수이므로 값이 같은 점들을 이으면 OLS 해 $\hat{\beta}_{\text{OLS}}$를 중심으로 퍼지는 타원 등고선이 됩니다.
    2. 리지(Ridge) 제약인 $\ell_2$-노름 제곱 $\beta_1^2 + \beta_2^2 \le t^2$는 반지름이 $t$인 둥근 원입니다. 중심에서 타원 등고선을 점점 키워 처음으로 원과 닿는 접점은 원의 경계가 매끄럽기 때문에 거의 항상 $\beta_1 \ne 0, \beta_2 \ne 0$인 지점에 놓입니다.
    3. 반면 라쏘의 제약 $|\beta_1| + |\beta_2| \le t$는 좌표축 위에 꼭짓점 $(\pm t, 0)$과 $(0, \pm t)$가 있는 마름모입니다.
    4. 타원이 마름모와 처음 만날 때 기울기 조건이 작동합니다. 마름모의 변에서는 기울기가 $\pm 1$로 고정되어 있어, 변의 중간에서 만나려면 그 접점에서 타원의 접선 기울기가 정확히 $\pm 1$이어야 합니다. 반면 꼭짓점에서는 접선 기울기가 한 값으로 정해질 필요 없이 일정 범위 안에만 들면 되므로, OLS 해가 넓은 영역 어디에 있든 타원이 마름모의 뾰족한 축 위 꼭짓점에 먼저 부딪힙니다(원에서는 이런 영역의 넓이가 $0$입니다).

    $$
    \text{꼭짓점 접촉:} \quad (\hat{\beta}_1, \hat{\beta}_2) = (0, \pm t) \quad \text{또는} \quad (\pm t, 0)
    $$

    5. 고차원($p > 2$)에서도 $\ell_1$ 영역은 좌표축과 좌표평면 위에 날카로운 모서리를 가진 정팔면체(cross-polytope) 형태이므로, 등고선 타원체가 모서리에 걸릴 때마다 해당 좌표 $\beta_j$가 정확히 $0$으로 떨어집니다.

    즉, 라쏘의 $\ell_1$ 제약은 좌표축 위에 뾰족한 꼭짓점을 만들어 오차 등고선이 닿을 때 일부 계수를 자연스럽게 $0$에 걸리게 합니다.

    - **관련 기초 문서**: [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md), [볼록 최적화](../convex-optimization/index.md), [선형대수](../linear-algebra/index.md)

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

??? note "수식 배경과 전개: 부미분(Subgradient) KKT 조건과 구간 선형 경로 유도"

    **기호와 배경**: $\lambda \ge 0$은 계수 크기에 매기는 벌점 강도(클수록 계수가 $0$에 가까워짐)이고, $\|y - X\beta\|_2^2 = \sum_{i=1}^n (y_i - (X\beta)_i)^2$는 예측 오차의 제곱합입니다. $\langle x_j, r \rangle = x_j' r = \sum_{i=1}^n x_{ij} r_i$는 $j$번째 변수 열벡터와 잔차 벡터 $r = y - X\hat{\beta}$의 내적(유사도)입니다. 절댓값 함수 $|\beta_j|$는 $\beta_j = 0$에서 뾰족하게 꺾여 일반 미분값이 없기 때문에, 그 지점의 가능한 기울기 범위를 $[-1, 1]$로 넓혀 잡은 부미분(subgradient) $s_j \in \text{sign}(\hat{\beta}_j)$를 도입해 최적해 판별식(KKT 조건)을 세웁니다.

    **단계별 전개**:

    1. 목적함수 $J(\beta) = \frac{1}{2n}\|y - X\beta\|_2^2 + \lambda \sum_{j=1}^p |\beta_j|$를 $j$번째 계수 $\beta_j$에 대해 편미분(또는 부미분)합니다. 앞의 $\frac{1}{2}$은 제곱 미분 시 나오는 $2$를 약분하기 위한 상수입니다.

    $$
    \frac{\partial}{\partial \beta_j}\left(\frac{1}{2n}(y - X\beta)'(y - X\beta)\right) = -\frac{1}{n} x_j'(y - X\beta) = -\frac{1}{n}\langle x_j, y - X\beta \rangle
    $$

    2. 뒷항 $\lambda |\beta_j|$의 부미분은 $\beta_j > 0$이면 $+\lambda$, $\beta_j < 0$이면 $-\lambda$, $\beta_j = 0$이면 구간 $[-\lambda, +\lambda]$ 안의 어떤 값 $\lambda s_j$($|s_j| \le 1$)든 가능합니다. 최솟값에서는 전체 부미분이 $0$을 포함해야 하므로 다음 KKT 조건을 얻습니다.

    $$
    -\frac{1}{n}\langle x_j, y - X\hat{\beta} \rangle + \lambda s_j = 0 \implies \frac{1}{n}\langle x_j, y - X\hat{\beta} \rangle = \lambda s_j
    $$

    3. 따라서 선택된 활성 변수($\hat{\beta}_j \ne 0$, 즉 $|s_j| = 1$)는 내적 크기가 정확히 $\lambda$이고, 탈락한 변수($\hat{\beta}_j = 0$, 즉 $|s_j| \le 1$)는 내적 크기가 $\lambda$ 이하입니다. 특히 모든 계수가 $0$($\hat{\beta} = 0$)이 되려면 모든 $j$에서 $|\frac{1}{n}\langle x_j, y \rangle| \le \lambda$여야 하므로, 첫 변수가 살아나는 임계값은 $\lambda_{\max} = \max_j \frac{1}{n}|\langle x_j, y \rangle|$입니다.
    4. 두 매듭점 $\lambda_1 > \lambda_2$ 사이에서 활성 집합 $\mathcal{A}$와 부호 벡터 $s_{\mathcal{A}}$가 변하지 않는다고 하면, $\mathcal{A}$에 속한 열만 모은 행렬 $X_{\mathcal{A}}$에 대해 두 시점의 KKT 방정식이 각각 성립합니다.

    $$
    \frac{1}{n}X_{\mathcal{A}}'(y - X_{\mathcal{A}}\hat{\beta}_{\mathcal{A}}(\lambda_1)) = \lambda_1 s_{\mathcal{A}}, \qquad \frac{1}{n}X_{\mathcal{A}}'(y - X_{\mathcal{A}}\hat{\beta}_{\mathcal{A}}(\lambda_2)) = \lambda_2 s_{\mathcal{A}}
    $$

    5. 두 식을 변끼리 빼면 데이터 $y$ 항이 사라지고 계수 변화량만 남습니다(단, KKT 조건의 $1/n$을 행렬 $X$ 정규화에 흡수하거나 $\lambda$ 스케일을 맞추어 정리합니다).

    $$
    X_{\mathcal{A}}' X_{\mathcal{A}}\left(\hat{\beta}_{\mathcal{A}}(\lambda_2) - \hat{\beta}_{\mathcal{A}}(\lambda_1)\right) = n(\lambda_1 - \lambda_2) s_{\mathcal{A}}
    $$

    6. 양변 왼쪽에 역행렬 $(X_{\mathcal{A}}' X_{\mathcal{A}})^{-1}$을 곱하면($n$은 $\lambda$ 정의에 따라 흡수), 변화량이 $(\lambda_1 - \lambda_2)$에 정확히 비례하는 직선 식을 얻습니다.

    즉, 활성 변수 목록과 부호가 유지되는 구간 동안 라쏘의 해는 $\lambda$가 변함에 따라 똑바른 직선을 그리며 움직입니다.

    - **관련 기초 문서**: [볼록 최적화](../convex-optimization/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [선형대수](../linear-algebra/index.md)

---

## 16.4 최소각 회귀(LAR)와 자유도

최소각 회귀(Least-Angle Regression, LAR)는 전진 단계적 회귀의 민주적 버전입니다. 현재 활성 집합 $\mathcal{A}$의 잔차 내적 크기를 모두 $\lambda$로 동일하게 유지하는 방향 $\delta = \frac{1}{\lambda_{k-1}}(X_{\mathcal{A}}' X_{\mathcal{A}})^{-1} X_{\mathcal{A}}' r_{k-1}$을 따라 $\beta$를 이동시킵니다. 그러다 비활성 변수 $x_\ell$의 잔차 내적이 $|\langle x_\ell, r(\lambda) \rangle| = \lambda$로 따라잡히면 $\ell$을 $\mathcal{A}$에 추가합니다.

LAR 경로에서 0이 아닌 계수가 다음 변수가 진입하기 전에 $0$을 교차하면 그 변수를 $\mathcal{A}$에서 제거하고 방향을 다시 계산하는 수정 규칙(3(c)+)을 적용하면, LAR 경로는 정확히 라쏘 해 경로와 일치합니다.

모형의 유효 자유도(degrees of freedom)는 $\text{df} = \frac{1}{\sigma^2} \sum_{i=1}^n \text{cov}(y_i, \hat{y}_i)$로 정의됩니다. LAR과 라쏘는 변수 선택 탐색 비용과 수축(shrinkage) 효과가 상쇄되어, 일반 조건 아래에서 매 단계 자유도를 정확히 $1$씩 소모합니다.

$$
\text{df}(\lambda) = E\left[|\mathcal{A}(\lambda)|\right]
$$

??? note "수식 배경과 전개: 최소각 회귀(LAR)의 등각 방향과 라쏘 자유도 공식"

    **기호와 배경**: $r_{k-1} = y - \hat{y}_{k-1}$은 직전 단계까지의 잔차 벡터이고, $\delta$는 활성 변수 계수를 움직일 단위 방향 벡터입니다. $\text{df}$(degrees of freedom)는 모형이 데이터를 따라가기 위해 얼마나 유연하게 움직였는지 재는 척도입니다. $\sigma^2$는 관측 오차의 분산, $\text{cov}(y_i, \hat{y}_i)$는 실제 값 $y_i$가 흔들릴 때 예측값 $\hat{y}_i$가 얼마나 같이 따라 움직이는지 재는 공분산이며, $E[\cdot]$는 기댓값, $|\mathcal{A}(\lambda)|$는 $0$이 아닌 활성 변수의 개수입니다.

    **단계별 전개**:

    1. LAR이 왜 방향 $\delta = \frac{1}{\lambda_{k-1}}(X_{\mathcal{A}}' X_{\mathcal{A}})^{-1} X_{\mathcal{A}}' r_{k-1}$을 따르는지 확인합니다. 현재 활성 집합 $\mathcal{A}$의 모든 변수는 잔차와의 내적 크기가 $\lambda_{k-1}$로 같으므로, 부호를 맞춰 $X_{\mathcal{A}}' r_{k-1} = \lambda_{k-1} s_{\mathcal{A}}$라고 쓸 수 있습니다.
    2. 이 방향으로 거리 $\gamma > 0$만큼 이동하면 새 예측 변화는 $\gamma X_{\mathcal{A}}\delta$이고, 새 잔차는 $r(\gamma) = r_{k-1} - \gamma X_{\mathcal{A}}\delta$가 됩니다. 여기에 $X_{\mathcal{A}}'$을 곱해 활성 변수들과의 새 내적을 계산합니다.

    $$
    X_{\mathcal{A}}' r(\gamma) = X_{\mathcal{A}}' r_{k-1} - \gamma X_{\mathcal{A}}' X_{\mathcal{A}} \delta = X_{\mathcal{A}}' r_{k-1} - \frac{\gamma}{\lambda_{k-1}} X_{\mathcal{A}}' r_{k-1} = \left(1 - \frac{\gamma}{\lambda_{k-1}}\right) X_{\mathcal{A}}' r_{k-1}
    $$

    3. 모든 활성 좌표의 내적이 똑같은 비율 $(1 - \gamma/\lambda_{k-1})$로 줄어들므로, 활성 변수들은 잔차와 이루는 각도가 항상 똑같이 유지됩니다(최소각 회귀라는 이름의 유래).
    4. 이제 자유도 공식 $\text{df} = \frac{1}{\sigma^2}\sum_{i=1}^n \text{cov}(y_i, \hat{y}_i)$를 봅니다. $y \sim N(\mu, \sigma^2 I)$일 때 스타인(Stein)의 보조정리에 의해 공분산의 합은 예측값의 편미분 합(발산, divergence)의 기댓값과 같습니다.

    $$
    \text{df} = E\left[\sum_{i=1}^n \frac{\partial \hat{y}_i}{\partial y_i}\right]
    $$

    5. 라쏘 예측값 $\hat{y} = X_{\mathcal{A}}\hat{\beta}_{\mathcal{A}}$는 $\mathcal{A}$가 고정된 구간에서 $\hat{\beta}_{\mathcal{A}} = (X_{\mathcal{A}}'X_{\mathcal{A}})^{-1}(X_{\mathcal{A}}'y - n\lambda s_{\mathcal{A}})$로 $y$에 대한 선형 변환입니다. 따라서 야코비안 행렬은 투영 행렬 $H_{\mathcal{A}} = X_{\mathcal{A}}(X_{\mathcal{A}}'X_{\mathcal{A}})^{-1}X_{\mathcal{A}}'$가 되고, 대각 원소 합(trace)은 활성 변수 수 $|\mathcal{A}(\lambda)|$와 같아집니다.

    $$
    \sum_{i=1}^n \frac{\partial \hat{y}_i}{\partial y_i} = \text{tr}\left(X_{\mathcal{A}}(X_{\mathcal{A}}'X_{\mathcal{A}})^{-1}X_{\mathcal{A}}'\right) = |\mathcal{A}(\lambda)| \implies \text{df}(\lambda) = E\left[|\mathcal{A}(\lambda)|\right]
    $$

    즉, 라쏘는 변수를 고르는 탐색 비용과 계수 크기를 깎는 수축 효과가 정확히 상쇄되어 선택된 변수 수만큼만 자유도를 씁니다.

    - **관련 기초 문서**: [12. 교차 검증과 Cp 예측 오차 추정](12-cross-validation-cp.md), [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md), [확률론](../probability/index.md)

반면 수축 없는 전진 단계적 회귀는 탐색 비용 때문에 변수 하나를 고를 때마다 자유도를 $1$보다 크게 소모합니다.

---

## 16.5 좌표 하강법과 일래스틱 넷

로지스틱 회귀 같은 일반화 선형 모형에서는 라쏘 경로가 구간 선형이 아닙니다. 로지스틱 라쏘 목적함수는 다음과 같습니다.

$$
\min_{\beta_0, \beta} \left\{ -\frac{1}{n} \sum_{i=1}^n \left[y_i \log \mu_i + (1 - y_i)\log(1 - \mu_i)\right] + \lambda \|\beta\|_1 \right\}
$$

이를 빠르고 안정적으로 푸는 표준 알고리즘이 경로 기반 <strong>좌표 하강법(path-wise coordinate descent, `glmnet`)</strong>입니다.

1. $\lambda_{\max}$부터 $\epsilon \lambda_{\max}$($\epsilon = 0.001$)까지 로그 스케일 격자 $100$개를 만듭니다.
2. 이전 $\lambda_k$의 해를 다음 $\lambda_{k+1}$의 초기값(warm start)으로 넘깁니다.
3. 강한 규칙(strong rules) $|\langle x_j, r \rangle_w| \ge \lambda_{k+1} - (\lambda_k - \lambda_{k+1})$으로 후보 변수를 걸러 활성 집합 위주로 반복합니다.
4. 가중 표준화 좌표 $j$에 대한 1차원 갱신은 연성 임계값(soft-thresholding) 연산자로 닫힌 해를 가집니다.

$$
\tilde{\beta}_j = \sum_{i=1}^n w_i x_{ij} r_i, \qquad \hat{\beta}_j = \text{sign}(\tilde{\beta}_j)(|\tilde{\beta}_j| - \lambda)_+
$$

상관관계가 높은 변수 집단에서 라쏘는 하나만 임의로 고르는 경향이 있습니다. <strong>일래스틱 넷(elastic net)</strong>은 $\ell_1$과 $\ell_2$ 벌점을 결합해 상관 변수들을 함께 선택하거나 탈락시킵니다.

$$
P_\alpha(\beta) = \frac{1}{2}(1 - \alpha)\|\beta\|_2^2 + \alpha \|\beta\|_1, \qquad \hat{\beta}_j = \frac{\text{sign}(\tilde{\beta}_j)(|\tilde{\beta}_j| - \alpha\lambda)_+}{1 + (1 - \alpha)\lambda}
$$

??? note "수식 배경과 전개: 연성 임계값 연산자와 일래스틱 넷 1차원 닫힌 해 유도"

    **기호와 배경**: $w_i \ge 0$는 각 데이터 $i$의 가중치, $r_i = y_i - \beta_0 - \sum_{k \ne j} x_{ik}\beta_k$는 $j$번째 변수를 뺀 나머지 부분 잔차입니다. $\tilde{\beta}_j = \sum_{i=1}^n w_i x_{ij} r_i$는 벌점 없이 $j$번 변수 하나만 맞췄을 때의 단순 회귀계수이고, $(u)_+ = \max(u, 0)$는 음수면 $0$으로 자르는 연산자입니다. 일래스틱 넷의 $\alpha \in [0, 1]$은 $\ell_1$ 벌점과 $\ell_2$ 벌점의 섞는 비율입니다($\alpha=1$이면 라쏘, $\alpha=0$이면 리지).

    **단계별 전개**:

    1. 가중 표준화 조건 $\sum_{i=1}^n w_i x_{ij}^2 = 1$ 아래에서 $\beta_j$ 하나만 변수로 둔 1차원 라쏘 목적함수를 씁니다.

    $$
    L_j(\beta_j) = \frac{1}{2}\sum_{i=1}^n w_i (r_i - x_{ij}\beta_j)^2 + \lambda |\beta_j| = \frac{1}{2}\sum_{i=1}^n w_i r_i^2 - \tilde{\beta}_j \beta_j + \frac{1}{2}\beta_j^2 + \lambda |\beta_j|
    $$

    2. 앞의 상수항을 빼고 $\beta_j$로 부미분해 $0$으로 놓으면 $\beta_j - \tilde{\beta}_j + \lambda s_j = 0$ ($s_j \in \text{sign}(\beta_j)$)를 얻습니다.
    3. 세 가지 경우로 나누어 풉니다. $\tilde{\beta}_j > \lambda$이면 $\beta_j > 0$($s_j = 1$)에서 $\hat{\beta}_j = \tilde{\beta}_j - \lambda$가 해가 됩니다. $\tilde{\beta}_j < -\lambda$이면 $\beta_j < 0$($s_j = -1$)에서 $\hat{\beta}_j = \tilde{\beta}_j + \lambda$가 됩니다. $|\tilde{\beta}_j| \le \lambda$이면 $\beta_j = 0$에서 $s_j = \tilde{\beta}_j/\lambda \in [-1, 1]$로 조건이 만족됩니다. 이를 한 줄로 합친 식이 연성 임계값 $\text{sign}(\tilde{\beta}_j)(|\tilde{\beta}_j| - \lambda)_+$입니다.
    4. 이제 일래스틱 넷 벌점 $\lambda\left(\frac{1}{2}(1-\alpha)\beta_j^2 + \alpha|\beta_j|\right)$를 더한 목적함수를 부미분합니다.

    $$
    \beta_j - \tilde{\beta}_j + (1 - \alpha)\lambda \beta_j + \alpha\lambda s_j = 0 \implies \left(1 + (1-\alpha)\lambda\right)\beta_j = \tilde{\beta}_j - \alpha\lambda s_j
    $$

    5. 방금 푼 라쏘 식에서 $\lambda$ 대신 $\alpha\lambda$로 연성 임계값을 먼저 적용한 뒤, 양변을 $1 + (1-\alpha)\lambda$로 나누면 일래스틱 넷의 닫힌 해가 바로 완성됩니다.

    즉, 좌표 하강법은 한 번에 한 변수만 떼어내 크기가 문턱값보다 작으면 $0$으로 잘라내고 크면 그만큼 줄여서 전체 문제를 아주 빠르게 풉니다.

    - **관련 기초 문서**: [볼록 최적화](../convex-optimization/index.md), [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

`spam` 데이터에 모든 쌍별 상호작용 항을 추가하면 예측 변수가 $p = 3061$개로 늘어납니다. 주효과만 넣은 라쏘의 검증 오차는 $0.071$이었습니다. 상호작용 항을 포함한 라쏘는 최대 활성 변수 $682$개를 거치며 $6$초 만에 적합되고 검증 오차를 $0.057$까지 낮춥니다. 반면 전진 단계적 로지스틱 회귀는 $134$개 변수에서 수렴 문제로 중단되었고 검증 오차는 $0.064$에 머물렀습니다.

---

## 16.6 선택 후 추론(Post-Selection Inference)

데이터를 보고 변수 집합 $\mathcal{A}$를 선택한 뒤 그 집합 위에서 고전적 $p$-값이나 신뢰구간을 계산하면 선택 편향 때문에 거짓 양성이 급증합니다. 이를 해결하는 두 가지 접근이 있습니다.

1. **편향 제거(Debiasing)**: 라쏘 추정량의 바이어스를 보정해 전체 $p$차원 모수 벡터의 점근 신뢰구간을 구합니다.
2. **조건부 선택 후 추론(Conditional Post-Selection Inference)**: 특정 활성 집합 $\mathcal{A}$와 부호 $s_{\mathcal{A}}$가 선택되는 사건 $\{y \in \mathbb{R}^n : \hat{\mathcal{A}}(y) = \mathcal{A},\, \hat{s}_{\mathcal{A}}(y) = s_{\mathcal{A}}\}$이 $y$ 공간에서 볼록 다면체(convex polytope)를 이룬다는 사실을 이용합니다. 이 다면체 조건부 분포는 절단 정규분포 또는 절단 $t$-분포로 유도됩니다(`selectiveInference`).

??? note "수식 배경과 전개: 선택 사건이 볼록 다면체 $\{Ay \le b\}$가 되는 이유와 절단 정규분포"

    **기호와 배경**: $\hat{\mathcal{A}}(y)$와 $\hat{s}_{\mathcal{A}}(y)$는 관측 데이터 $y$에 라쏘를 돌렸을 때 뽑힌 변수 목록과 그 계수의 부호 벡터입니다. $\{y \in \mathbb{R}^n : \dots\}$는 그 결과가 똑같이 나오게 만드는 모든 가능한 데이터 벡터 $y$의 집합을 뜻합니다. 볼록 다면체(convex polytope)는 $Ay \le b$처럼 1차 선형 부등식 여러 개가 동시에 깎아 만든 볼록한 다각형/입체를 말하며, 절단 정규분포는 종 모양 정규분포의 양끝을 특정 구간 밖에서 잘라낸 조건부 분포입니다.

    **단계별 전개**:

    1. 16.3절의 KKT 조건을 보면, 주어진 $(\mathcal{A}, s_{\mathcal{A}})$가 선택될 필요충분조건은 두 가지입니다.
    2. 첫째, 선택된 변수들의 계수 부호가 $s_{\mathcal{A}}$와 일치해야 하므로 $\text{diag}(s_{\mathcal{A}})\hat{\beta}_{\mathcal{A}} > 0$입니다. 여기서 $\hat{\beta}_{\mathcal{A}} = (X_{\mathcal{A}}'X_{\mathcal{A}})^{-1}(X_{\mathcal{A}}'y - n\lambda s_{\mathcal{A}})$를 대입하면 데이터 $y$에 대한 1차 선형 부등식 묶음이 됩니다.
    3. 둘째, 선택되지 않은 변수 $j \notin \mathcal{A}$들은 잔차와의 내적이 $\lambda$ 이하여야 합니다. 잔차 $y - X_{\mathcal{A}}\hat{\beta}_{\mathcal{A}}$는 투영 행렬 $P_{\mathcal{A}} = X_{\mathcal{A}}(X_{\mathcal{A}}'X_{\mathcal{A}})^{-1}X_{\mathcal{A}}'$를 써서 $(I - P_{\mathcal{A}})y + n\lambda X_{\mathcal{A}}(X_{\mathcal{A}}'X_{\mathcal{A}})^{-1}s_{\mathcal{A}}$로 쓸 수 있어 역시 $y$의 1차 함수입니다.

    $$
    -\lambda \le \frac{1}{n} x_j'\left(y - X_{\mathcal{A}}\hat{\beta}_{\mathcal{A}}\right) \le +\lambda \qquad (j \notin \mathcal{A})
    $$

    4. 이 모든 부등식이 $y$에 대해 1차식이므로 행렬 하나로 묶어 $\{y : Ay \le b\}$ 꼴의 볼록 다면체로 표현됩니다.
    5. 이제 관심 계수에 대응하는 방향 벡터 $\eta \in \mathbb{R}^n$을 잡아 검정 통계량 $\eta^\top y$를 떼어 내고, 이와 직교하는 나머지 성분 $z = y - \frac{\eta \eta^\top}{\|\eta\|_2^2} y$를 고정합니다. 그러면 다면체 조건 $Ay \le b$는 스칼라 값 $\eta^\top y$에 대한 단순 구간 조건으로 바뀝니다.

    $$
    V^-(z) \le \eta^\top y \le V^+(z)
    $$

    6. 원래 $y \sim N(\mu, \sigma^2 I)$라면 $\eta^\top y$는 정규분포를 따르므로, 선택 구간 $[V^-(z), V^+(z)]$ 안으로 제한된 조건부 분포는 정확히 이 구간 밖을 잘라낸 절단 정규분포가 됩니다.

    즉, 라쏘가 특정 변수를 고른 사건은 데이터 공간의 선형 부등식 울타리 안에 들어온 것이므로, 그 울타리 안쪽만 남겨 재조정해야 거짓 양성 없는 $p$-값을 구할 수 있습니다.

    - **관련 기초 문서**: [20. 모형 선택 이후의 추론](20-post-selection-inference.md), [확률론](../probability/index.md), [선형대수](../linear-algebra/index.md)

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
