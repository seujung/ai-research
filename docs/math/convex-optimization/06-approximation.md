---
title: 6. 근사와 피팅
tags:
  - math
  - optimization
  - convex-optimization
---

# 6. 근사와 피팅

1~5장은 볼록 최적화의 이론을 다뤘습니다. 6장부터는 그 이론을 실제 문제에 적용합니다.
첫 번째 응용은 **근사(approximation)와 피팅(fitting)** 입니다. 질문은 단순합니다.
$Ax \approx b$ 를 만족하는 $x$ 를 고를 때, "가깝다"를 어떻게 재야 할까요?
결론적으로 **거리의 정의가 해의 모양을 결정합니다**. 제곱 오차를 쓰면 잔차가 고르게 퍼지고,
절댓값을 쓰면 많은 잔차가 정확히 0이 됩니다. 머신러닝의 MSE, MAE, Huber 손실, ridge와 lasso
정규화가 모두 이 장의 특수한 경우입니다.

!!! info "원문과 자료"
    - 교재: 6장 Approximation and fitting, p.291~
    - 슬라이드: [p.193–217](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf#page=193)
    - 함께 읽기: [신경망 기초 1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

## 1. 노름 근사

### 문제의 정의

$A \in \mathbf{R}^{m \times n}$ ($m \ge n$), $b \in \mathbf{R}^m$ 이 주어졌을 때 다음 문제를 **노름 근사(norm approximation)** 라고 합니다.

$$
\text{minimize} \quad \|Ax - b\|
$$

$r = Ax - b$ 를 **잔차(residual)** 라고 부릅니다. 노름은 볼록 함수이고 $Ax - b$ 는 아핀 함수이므로,
어떤 노름을 고르든 이 문제는 볼록 문제입니다([3장](03-convex-functions.md)).

같은 식을 세 가지로 읽을 수 있습니다.

| 해석 | $Ax^\star$ 의 의미 |
| --- | --- |
| 기하 | $A$ 의 열공간 $\mathcal{R}(A)$ 에서 $b$ 와 가장 가까운 점 |
| 추정 | 측정 모델 $y = Ax + v$ 에서 잡음 $v$ 가 가장 그럴듯한 $x$ |
| 설계 | 입력 $x$ 로 만들 수 있는 출력 중 목표 $b$ 에 가장 가까운 출력 |

### 세 가지 대표 노름

**$\ell_2$ 노름** 을 쓰면 최소 제곱 문제가 됩니다. 해는 정규 방정식 $A^\top A x = A^\top b$ 에서 나옵니다.

$$
x^\star = (A^\top A)^{-1} A^\top b = A^\dagger b
$$

??? note "수식 배경과 전개: 최소 제곱 해 $x^\star = (A^\top A)^{-1} A^\top b$ 의 정규 방정식 유도"

    **기호와 배경**

    데이터의 방정식 개수 $m$ 이 미지수 개수 $n$ 보다 많아($m \ge n$) $Ax = b$ 를 정확히 만족하는 해가 없을 때, 오차 벡터 $Ax - b$ 의 길이를 가장 짧게 만드는 $x$ 를 찾는 공식입니다. 왜 행렬 역연산에 $A^\top A$ 가 튀어나오는지 행렬 미분으로 확인합니다.

    - $\lVert Ax - b \rVert_2$: 유클리드($\ell_2$) 노름으로, 잔차 벡터 $r = Ax - b$ 의 각 성분을 제곱해 모두 더한 뒤 루트를 씌운 값($\sqrt{\sum_i r_i^2}$)입니다.
    - $\top$: 행렬이나 벡터의 행과 열을 뒤바꾸는 전치(transpose) 기호입니다.
    - $\nabla_x$: 스칼라 함수를 벡터 $x$ 의 각 성분 $x_1, \dots, x_n$ 으로 편미분해 모아 놓은 기울기(그래디언트) 벡터입니다.
    - $(A^\top A)^{-1}$: 정사각 행렬 $A^\top A$ 의 역행렬입니다. $A$ 의 열들이 서로 독립이면 $A^\top A$ 는 항상 역행렬을 가집니다.

    **단계별 전개**

    1단계로, 제곱근 계산을 없애기 위해 $\lVert Ax - b \rVert_2$ 대신 그 제곱 $\lVert Ax - b \rVert_2^2$ 을 최소화합니다. 길이는 항상 $0$ 이상이고 제곱 함수는 $0$ 이상에서 계속 증가하므로 최솟값의 위치 $x^\star$ 는 똑같습니다. 이를 내적으로 풀면 다음과 같습니다.

    $$
    f(x) = \lVert Ax - b \rVert_2^2 = (Ax - b)^\top (Ax - b)
    $$

    2단계로, 전치 법칙 $(u - v)^\top = u^\top - v^\top$ 과 $(Ax)^\top = x^\top A^\top$ 을 써서 괄호를 전개합니다. ($b^\top A x$ 와 $x^\top A^\top b$ 는 둘 다 $1 \times 1$ 스칼라여서 전치해도 값이 같으므로 하나로 합칩니다.)

    $$
    \begin{aligned}
    f(x) &= (x^\top A^\top - b^\top)(Ax - b) \\
    &= x^\top A^\top A x - x^\top A^\top b - b^\top A x + b^\top b \\
    &= x^\top (A^\top A) x - 2 (A^\top b)^\top x + b^\top b
    \end{aligned}
    $$

    3단계로, 벡터 미분 공식 $\nabla_x (x^\top Q x) = 2Qx$ ($Q$ 가 대칭 행렬일 때; 여기서 $Q = A^\top A$ 는 대칭입니다)와 $\nabla_x (c^\top x) = c$ 를 적용하고 기울기를 $0$ 으로 놓습니다.

    $$
    \nabla_x f(x) = 2 A^\top A x - 2 A^\top b = 0 \implies A^\top A x = A^\top b
    $$

    이 식을 **정규 방정식(normal equation)** 이라고 부릅니다. 마지막으로 양변 왼쪽에 $(A^\top A)^{-1}$ 를 곱하면 최소 제곱 해가 나옵니다.

    $$
    x^\star = (A^\top A)^{-1} A^\top b
    $$

    한 줄 직관: **잔차 $Ax - b$ 를 $A$ 의 모든 열벡터와 수직이 되게 만들면($A^\top(Ax - b) = 0$) $b$ 에서 $A$ 의 열공간으로 수선의 발을 내린 최단 거리가 됩니다.**

    - **관련 기초 문서**: [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [선형대수](../linear-algebra/index.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

**$\ell_\infty$ 노름** 을 쓰면 가장 큰 잔차를 최소화합니다. 이 문제를 **Chebyshev 근사**
또는 미니맥스 근사라고 합니다. 보조 변수 $t$ 를 두면 선형 계획(LP)이 됩니다.

$$
\text{minimize} \quad t \qquad \text{subject to} \quad -t\mathbf{1} \preceq Ax - b \preceq t\mathbf{1}
$$

**$\ell_1$ 노름** 을 쓰면 잔차 절댓값의 합을 최소화합니다. 이것도 LP입니다.

$$
\text{minimize} \quad \mathbf{1}^\top y \qquad \text{subject to} \quad -y \preceq Ax - b \preceq y
$$

### 작은 예: 상수 하나로 데이터 맞추기

$A = \mathbf{1} \in \mathbf{R}^4$, $b = (0, 1, 2, 10)$ 이라고 가정합니다. 상수 $x$ 하나로 네 값을 근사하는 문제입니다.

- $\ell_2$: $\sum (x - b_i)^2$ 를 미분하면 $x^\star = \bar{b} = 3.25$ 입니다. **평균**입니다.
- $\ell_1$: $\sum |x - b_i|$ 는 $x$ 의 양쪽에 같은 수의 점이 있을 때 최소입니다. $[1, 2]$ 의 모든 점이 해입니다. **중앙값**입니다.
- $\ell_\infty$: $\max |x - b_i|$ 는 양 끝점의 가운데에서 최소입니다. $x^\star = (0 + 10)/2 = 5$ 입니다. **범위의 중점**입니다.

이상치 10에 대한 민감도가 노름마다 다릅니다. $\ell_\infty$ 가 가장 크게 끌려가고, $\ell_1$ 은 전혀 끌려가지 않습니다.
이 차이는 다음 절에서 페널티 함수의 모양으로 설명합니다.

## 2. 페널티 함수 근사

### 정의

노름을 일반화해 잔차마다 **페널티 함수(penalty function)** $\phi: \mathbf{R} \to \mathbf{R}$ 를 적용하고 합합니다.

$$
\text{minimize} \quad \phi(r_1) + \cdots + \phi(r_m) \qquad \text{subject to} \quad r = Ax - b
$$

$\phi$ 가 볼록이면 이 문제도 볼록입니다. $\phi(u) = u^2$ 이면 $\ell_2$, $\phi(u) = |u|$ 이면 $\ell_1$ 근사입니다.
자주 쓰는 다른 페널티는 다음과 같습니다.

| 이름 | $\phi(u)$ | 특징 |
| --- | --- | --- |
| deadzone 선형 | $\max\{0, \lvert u \rvert - a\}$ | 폭 $a$ 안의 잔차는 공짜입니다. |
| log barrier | $-a^2 \log(1 - (u/a)^2)$, $\lvert u \rvert < a$ | $\lvert u \rvert \ge a$ 인 잔차를 허용하지 않습니다. |
| Huber | 아래 정의 | 작은 잔차는 제곱, 큰 잔차는 선형으로 셉니다. |

### 페널티 모양이 잔차 분포를 정합니다

페널티 함수 근사에서 핵심은 **$\phi$ 의 모양이 최적 잔차의 분포를 결정한다**는 사실입니다.
판단 기준은 두 영역에서 $\phi$ 가 얼마나 빠르게 커지는지입니다.

- **0 근처**: $|u|$ 는 0 근처에서도 기울기가 1입니다. 작은 잔차를 0으로 만드는 이득이 계속 남습니다.
  반면 $u^2$ 는 0 근처에서 기울기가 0에 가깝습니다. 이미 작은 잔차를 더 줄일 이유가 거의 없습니다.
- **큰 값 쪽**: $u^2$ 는 큰 잔차에 매우 큰 값을 매깁니다. 따라서 큰 잔차를 없애려고 다른 잔차를 희생합니다.
  $|u|$ 는 큰 잔차를 선형으로만 세므로 몇 개의 큰 잔차를 허용합니다.

<figure markdown>
![페널티 함수와 잔차 분포](images/06-penalty-histograms.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 페널티 함수와 잔차 분포</span>

같은 문제를 네 페널티로 푼 잔차 분포입니다. 절댓값 페널티는 잔차 30개(변수 개수 n)를 정확히 0으로 만듭니다.
</figcaption>
</figure>

### Huber 페널티

**Huber 페널티** 는 경계 $M$ 안에서는 제곱, 밖에서는 선형입니다.

$$
\phi_{\text{hub}}(u) =
\begin{cases}
u^2 & |u| \le M \\
M(2|u| - M) & |u| > M
\end{cases}
$$

$|u| = M$ 에서 값($M^2$)과 기울기($2M$)가 모두 이어지므로 미분 가능한 볼록 함수입니다.
큰 잔차를 선형으로 세므로 이상치 하나가 해 전체를 끌어당기지 못합니다. 이런 페널티를
**강건 페널티(robust penalty)** 라고 합니다. 딥러닝에서 쓰는 smooth L1 손실은 Huber 손실의 척도를 바꾼 형태입니다.

<figure markdown>
![Huber 피팅과 최소 제곱 피팅](images/06-huber-fit.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> Huber 피팅과 최소 제곱 피팅</span>

이상치 두 개 때문에 최소 제곱 기울기는 0.27 로 줄지만, Huber 기울기는 0.49 로 참값 0.50 에 가깝습니다.
</figcaption>
</figure>

## 3. 최소 노름 문제

방정식의 개수가 변수보다 적으면($m \le n$) $Ax = b$ 의 해가 무수히 많습니다.
그중 가장 작은 해를 고르는 문제를 **최소 노름 문제(least-norm problem)** 라고 합니다.

$$
\text{minimize} \quad \|x\| \qquad \text{subject to} \quad Ax = b
$$

$\ell_2$ 노름이면 해가 닫힌 형태로 나옵니다. Lagrangian $x^\top x + \nu^\top (Ax - b)$ 를 $x$ 로 미분하면
$x = -A^\top \nu / 2$ 입니다. 이를 $Ax = b$ 에 대입하면 다음을 얻습니다($A$ 의 행이 일차독립일 때).

$$
x^\star = A^\top (A A^\top)^{-1} b
$$

??? note "수식 배경과 전개: 최소 $\ell_2$ 노름 해 $x^\star = A^\top (A A^\top)^{-1} b$ 유도"

    **기호와 배경**

    방정식 개수 $m$ 보다 미지수 개수 $n$ 이 더 많으면($m \le n$) $Ax = b$ 를 만족하는 해가 무수히 많습니다. 그중 원점에서 가장 가까운 해(최소 에너지 해)를 찾기 위해 라그랑주 승수법을 쓰는 과정입니다. 앞선 최소 제곱 해 $(A^\top A)^{-1} A^\top b$ 와 $A$ 와 $A^\top$ 의 위치가 정확히 뒤집혀 있는 이유도 계산에서 드러납니다.

    - $x^\top x$: 벡터 $x$ 의 길이 제곱 $\lVert x \rVert_2^2 = x_1^2 + \cdots + x_n^2$ 입니다.
    - $\nu \in \mathbb{R}^m$: 등식 제약 $Ax - b = 0$ 에 붙이는 라그랑주 승수 벡터입니다.
    - $A^\top$: $m \times n$ 행렬 $A$ 를 전치한 $n \times m$ 행렬입니다.
    - $(AA^\top)^{-1}$: $m \times m$ 정사각 행렬 $AA^\top$ 의 역행렬입니다. $A$ 의 행들이 일차독립이면 항상 존재합니다.

    **단계별 전개**

    1단계로, 목적 함수 $x^\top x$ 에 등식 제약 $Ax - b = 0$ 을 묶어 Lagrangian 함수를 만듭니다.

    $$
    L(x, \nu) = x^\top x + \nu^\top (Ax - b) = x^\top x + (A^\top \nu)^\top x - \nu^\top b
    $$

    2단계로, $x$ 에 대해 미분해 기울기가 $0$ 이 되는 점을 찾습니다. ($\nabla_x (x^\top x) = 2x$ 이고 $\nabla_x ((A^\top \nu)^\top x) = A^\top \nu$ 입니다.)

    $$
    \nabla_x L(x, \nu) = 2x + A^\top \nu = 0 \implies x = -\frac{1}{2} A^\top \nu
    $$

    3단계로, 아직 모르는 승수 $\nu$ 를 구하기 위해 이 $x$ 를 원래의 등식 제약 $Ax = b$ 에 그대로 대입합니다.

    $$
    A \left(-\frac{1}{2} A^\top \nu\right) = b \implies -\frac{1}{2} (AA^\top) \nu = b
    $$

    양변에 $-2(AA^\top)^{-1}$ 를 곱해 $\nu$ 를 구합니다.

    $$
    \nu^\star = -2 (AA^\top)^{-1} b
    $$

    4단계로, 구한 $\nu^\star$ 를 2단계의 $x = -\frac{1}{2} A^\top \nu$ 에 다시 집어넣으면 계수 $-\frac{1}{2}$ 과 $-2$ 가 상쇄되어 최종 공식이 완성됩니다.

    $$
    x^\star = -\frac{1}{2} A^\top \big(-2 (AA^\top)^{-1} b\big) = A^\top (AA^\top)^{-1} b
    $$

    한 줄 직관: **제약 $Ax = b$ 와 수직인 방향(행공간 $A^\top \nu$)으로만 움직여서 원점에서 해 평면까지 최단 수직선으로 도달하는 해가 $A^\top(AA^\top)^{-1}b$ 입니다.**

    - **관련 기초 문서**: [5. 쌍대성](05-duality.md), [선형대수](../linear-algebra/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

$\ell_1$ 노름이면 LP가 되고, 해는 대부분의 성분이 0인 **희소(sparse)** 벡터가 되는 경향이 있습니다.
이유는 1절의 꼭짓점 논리와 같습니다. $\ell_1$ 공은 좌표축 위에 꼭짓점이 있는 다면체입니다.
해 집합 $\{x \mid Ax = b\}$ 는 대개 이 꼭짓점이나 낮은 차원의 면에서 공과 처음 만납니다.
compressed sensing과 basis pursuit가 이 성질을 이용합니다.

## 4. 정규화

### 이중 목적 문제

근사 오차와 해의 크기를 동시에 작게 만들고 싶을 때가 많습니다. 이는 두 목적을 가진 벡터 최적화 문제입니다([4장](04-convex-problems.md)).

$$
\text{minimize (w.r.t. } \mathbf{R}^2_+) \quad \big(\|Ax - b\|,\ \|x\|\big)
$$

$\|x\|$ 를 작게 두는 이유는 여러 가지입니다. 추정에서는 "$x$ 가 작다"는 사전 지식을 반영합니다.
설계에서는 작은 입력이 비용이 적습니다. 모델 $y = Ax$ 가 작은 $x$ 에서만 정확한 경우도 있습니다.

### 스칼라화와 trade-off 곡선

가중치 $\gamma > 0$ 로 두 목적을 더하면 일반 최적화 문제가 됩니다.

$$
\text{minimize} \quad \|Ax - b\| + \gamma \|x\|
$$

$\gamma$ 를 0부터 무한대까지 바꾸면 해가 Pareto 최적 해의 곡선, 즉 **trade-off 곡선** 을 따라 움직입니다.
$\gamma$ 가 작으면 근사가 좋고 $x$ 가 큽니다. $\gamma$ 가 크면 그 반대입니다.

### Tikhonov 정규화 (ridge 회귀)

두 노름을 제곱한 $\ell_2$ 형태가 가장 흔합니다.

$$
\text{minimize} \quad \|Ax - b\|_2^2 + \delta \|x\|_2^2
$$

이것을 **Tikhonov 정규화** 또는 **ridge 회귀** 라고 합니다.
두 항을 행렬 하나로 쌓으면 최소 제곱 문제가 됩니다.

$$
\left\| \begin{bmatrix} A \\ \sqrt{\delta} I \end{bmatrix} x - \begin{bmatrix} b \\ 0 \end{bmatrix} \right\|_2^2
\quad \Longrightarrow \quad x^\star = (A^\top A + \delta I)^{-1} A^\top b
$$

$\delta > 0$ 이면 $A^\top A + \delta I$ 는 항상 양의 정부호입니다. 따라서 $A$ 의 열이 일차종속이어도 해가 유일합니다.
딥러닝의 가중치 감쇠(weight decay)가 같은 항을 손실에 더합니다.

??? note "수식 배경과 전개: Ridge 회귀의 블록 행렬 변환과 닫힌 형태 해 유도"

    **기호와 배경**

    데이터 오차 $\lVert Ax - b \rVert_2^2$ 에 해의 크기 벌점 $\delta \lVert x \rVert_2^2$ 을 더한 Ridge 회귀 문제는 새로운 문제가 아니라, 아래쪽에 가짜 데이터 행을 몇 줄 더 붙인 **보통의 최소 제곱 문제**와 완벽히 같습니다. 덕분에 기존 최소 제곱 공식을 그대로 재사용해 닫힌 형태 해를 얻습니다.

    - $\delta > 0$: 해 $x$ 가 커지는 것을 얼마나 강하게 막을지 정하는 정규화 하이퍼파라미터입니다.
    - $\sqrt{\delta} I$: 대각 성분만 모두 $\sqrt{\delta}$ 이고 나머지는 $0$ 인 $n \times n$ 크기 행렬입니다. ($I$ 는 단위 행렬입니다.)
    - $\begin{bmatrix} A \\ \sqrt{\delta} I \end{bmatrix}$: $m \times n$ 행렬 $A$ 바로 아래에 $n \times n$ 행렬 $\sqrt{\delta} I$ 를 세로로 이어 붙인 $(m+n) \times n$ 블록 행렬입니다.

    **단계별 전개**

    1단계로, 확장된 블록 행렬에 $x$ 를 곱하고 목표 벡터 $\begin{bmatrix} b \\ 0 \end{bmatrix}$ 를 뺀 뒤, 제곱 노름을 위쪽 블록과 아래쪽 블록으로 쪼개 봅니다.

    $$
    \begin{bmatrix} A \\ \sqrt{\delta} I \end{bmatrix} x - \begin{bmatrix} b \\ 0 \end{bmatrix} = \begin{bmatrix} Ax - b \\ \sqrt{\delta} x \end{bmatrix}
    $$

    유클리드 노름의 제곱은 모든 성분의 제곱합이므로, 위쪽 $m$ 개 성분의 제곱합과 아래쪽 $n$ 개 성분의 제곱합을 따로 구해 더한 것과 같습니다.

    $$
    \left\lVert \begin{bmatrix} Ax - b \\ \sqrt{\delta} x \end{bmatrix} \right\rVert_2^2 = \lVert Ax - b \rVert_2^2 + \lVert \sqrt{\delta} x \rVert_2^2 = \lVert Ax - b \rVert_2^2 + \delta \lVert x \rVert_2^2
    $$

    2단계로, $\tilde{A} = \begin{bmatrix} A \\ \sqrt{\delta} I \end{bmatrix}$, $\tilde{b} = \begin{bmatrix} b \\ 0 \end{bmatrix}$ 로 치환하고 일반 최소 제곱 해 공식 $(\tilde{A}^\top \tilde{A})^{-1} \tilde{A}^\top \tilde{b}$ 에 대입합니다. 블록 행렬의 전치는 각 블록을 전치한 뒤 가로로 눕히는 것입니다.

    $$
    \tilde{A}^\top \tilde{A} = \begin{bmatrix} A^\top & \sqrt{\delta} I \end{bmatrix} \begin{bmatrix} A \\ \sqrt{\delta} I \end{bmatrix} = A^\top A + (\sqrt{\delta} I)(\sqrt{\delta} I) = A^\top A + \delta I
    $$

    $$
    \tilde{A}^\top \tilde{b} = \begin{bmatrix} A^\top & \sqrt{\delta} I \end{bmatrix} \begin{bmatrix} b \\ 0 \end{bmatrix} = A^\top b + \sqrt{\delta} I \cdot 0 = A^\top b
    $$

    3단계로, 두 결과를 합치면 $x^\star = (A^\top A + \delta I)^{-1} A^\top b$ 를 얻습니다. 또한 $0$ 이 아닌 임의의 벡터 $v$ 에 대해 $v^\top (A^\top A + \delta I) v = \lVert Av \rVert_2^2 + \delta \lVert v \rVert_2^2 \ge \delta \lVert v \rVert_2^2 > 0$ 이므로, $A$ 의 열들이 서로 종속이어서 $A^\top A$ 에 역행렬이 없더라도 $\delta I$ 를 더한 행렬은 언제나 역행렬이 존재합니다.

    한 줄 직관: **Ridge 회귀는 목표값 $0$ 을 향한 가상의 데이터 $\sqrt{\delta} I x \approx 0$ 를 추가한 최소 제곱 문제이며, $\delta I$ 가 0인 고윳값을 끌어올려 해를 언제나 유일하게 만듭니다.**

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [4. 볼록 최적화 문제](04-convex-problems.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md)

### $\ell_1$ 정규화와 희소성

$\ell_2$ 대신 $\ell_1$ 을 쓰면 **lasso** 가 됩니다. 두 정규화의 차이는 스칼라 문제 하나로 확인할 수 있습니다.

$$
\text{minimize} \quad \tfrac{1}{2}(x - b)^2 + \lambda\, \psi(x)
$$

| 정규화 | $\psi(x)$ | 최적 해 | $b$ 가 작을 때 |
| --- | --- | --- | --- |
| ridge | $\tfrac{1}{2} x^2$ | $x^\star = \dfrac{b}{1 + \lambda}$ | 비율로 줄어들 뿐 0이 되지 않습니다. |
| lasso | $\lvert x \rvert$ | $x^\star = \operatorname{sign}(b)\max\{\lvert b \rvert - \lambda, 0\}$ | $\lvert b \rvert \le \lambda$ 이면 정확히 0입니다. |

lasso의 해는 0에서 미분 불가능한 $|x|$ 의 최적성 조건 $0 \in x - b + \lambda\, \partial|x|$ 에서 나옵니다.
$x = 0$ 에서 $\partial |x| = [-1, 1]$ 이므로 $|b| \le \lambda$ 인 모든 $b$ 에서 $x = 0$ 이 조건을 만족합니다.
이 연산을 **soft thresholding** 이라고 합니다. 2절에서 본 "0 근처의 기울기"가 같은 현상을 만듭니다.

??? note "수식 배경과 전개: 스칼라 Ridge와 Lasso(Soft Thresholding) 해의 단계별 유도"

    **기호와 배경**

    왜 $\ell_2$ 정규화(ridge)는 계수를 $0$ 으로 깎아 내지 못하고, $\ell_1$ 정규화(lasso)는 작은 계수를 정확히 $0$ 으로 만들어 버리는지 1차원 스칼라 식 하나를 직접 풀어서 눈으로 확인합니다.

    - $b$: 정규화가 없을 때의 원래 관측값(또는 최소 제곱 추정치)입니다.
    - $\lambda > 0$: 정규화(벌점) 세기를 조절하는 양의 상수입니다.
    - $\partial |x|$: 꺾인 점 $x = 0$ 에서 정의되는 $|x|$ 의 부분 미분(subdifferential)입니다. $x = 0$ 에서 기울기 구간 $[-1, 1]$ 을 가집니다.
    - $\operatorname{sign}(b)$: $b > 0$ 이면 $+1$, $b < 0$ 이면 $-1$, $b = 0$ 이면 $0$ 인 부호 함수입니다.
    - $\max\{|b| - \lambda, 0\}$: $|b|$ 에서 $\lambda$ 를 빼되, 음수가 되면 $0$ 으로 자르는 연산입니다.

    **단계별 전개**

    먼저 **Ridge ($\psi(x) = \tfrac{1}{2}x^2$)** 는 전 구간에서 미분 가능하므로 목적 함수 $f(x) = \tfrac{1}{2}(x - b)^2 + \tfrac{1}{2}\lambda x^2$ 을 미분해 $0$ 으로 놓기만 하면 끝납니다.

    $$
    f'(x) = (x - b) + \lambda x = (1 + \lambda)x - b = 0 \implies x^\star = \frac{b}{1 + \lambda}
    $$

    분모 $1 + \lambda > 1$ 로 나눌 뿐이므로 $b \neq 0$ 이면 $x^\star$ 도 절대 $0$ 이 되지 않습니다.

    이제 **Lasso ($\psi(x) = |x|$)** 목적 함수 $g(x) = \tfrac{1}{2}(x - b)^2 + \lambda |x|$ 를 세 구간으로 나누어 풉니다.

    1. **$x > 0$ 구간**: $|x| = x$ 이므로 미분하면 $g'(x) = x - b + \lambda = 0$, 즉 $x = b - \lambda$ 입니다. 이 해가 실제로 $x > 0$ 구간 안에 있으려면 $b > \lambda$ 여야 합니다.

    2. **$x < 0$ 구간**: $|x| = -x$ 이므로 미분하면 $g'(x) = x - b - \lambda = 0$, 즉 $x = b + \lambda$ 입니다. 이 해가 실제로 $x < 0$ 구간 안에 있으려면 $b < -\lambda$ 여야 합니다.

    3. **$x = 0$ 인 경우 ($|b| \le \lambda$)**: $x = 0$ 에서 $|x|$ 는 왼쪽 기울기 $-1$ 과 오른쪽 기울기 $+1$ 사이의 모든 값 $[-1, 1]$ 을 부분 기울기(subgradient)로 가집니다. 따라서 $0$ 이 최솟값이 될 조건 $0 \in 0 - b + \lambda [-1, 1]$ 은 다음과 같습니다.

    $$
    b \in [-\lambda, \lambda] \iff |b| \le \lambda
    $$

    (직접 제곱식으로 확인해도, $|b| \le \lambda$ 일 때 $g(x) - g(0) = \tfrac{1}{2}x^2 - bx + \lambda |x| \ge \tfrac{1}{2}x^2 + (\lambda - |b|)|x| \ge 0$ 이므로 $x = 0$ 이 유일한 최솟값입니다.)

    세 경우($b > \lambda$ 이면 $b - \lambda$, $b < -\lambda$ 이면 $b + \lambda$, $|b| \le \lambda$ 이면 $0$)를 하나의 식으로 묶어 쓰면 다음과 같습니다.

    $$
    x^\star = \operatorname{sign}(b)\max\{|b| - \lambda, 0\}
    $$

    한 줄 직관: **$\ell_1$ 벌점 $\lambda |x|$ 는 원점 $x = 0$ 에서 기울기 폭이 $\pm \lambda$ 만큼 버티고 있어서, 끌어당기는 힘 $|b|$ 가 문턱 $\lambda$ 를 넘지 못하면 해가 원점에서 한 발짝도 움직이지 못합니다.**

    - **관련 기초 문서**: [3. 볼록 함수](03-convex-functions.md), [4. 볼록 최적화 문제](04-convex-problems.md)

### 신호 복원과 total variation

잡음 섞인 신호 $x_{\text{cor}} = x + v$ 에서 원래 신호를 복원하는 문제도 정규화 문제입니다.

$$
\text{minimize} \quad \|\hat{x} - x_{\text{cor}}\|_2^2 + \lambda\, \phi(\hat{x})
$$

**이차 평활화** $\phi_{\text{quad}}(\hat{x}) = \sum_i (\hat{x}_{i+1} - \hat{x}_i)^2$ 는 이웃한 값의 차이를 제곱으로 셉니다.
큰 점프에 큰 비용을 매기므로 잡음과 함께 급격한 변화도 뭉갭니다.
**total variation(TV) 평활화** $\phi_{\text{tv}}(\hat{x}) = \sum_i |\hat{x}_{i+1} - \hat{x}_i|$ 는 차이를 $\ell_1$ 으로 셉니다.
따라서 차이 벡터가 희소해집니다. 대부분의 구간에서 $\hat{x}$ 가 일정하고, 소수의 지점에서만 점프합니다.

<figure markdown>
![이차 평활화와 total variation 평활화](images/06-smoothing.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 이차 평활화와 total variation 평활화</span>

이차 평활화는 계단을 경사로 뭉갭니다. total variation 평활화는 계단을 보존하지만 완만한 구간을 작은 계단으로 근사합니다.
</figcaption>
</figure>

## 5. 강건 근사

### 불확실한 행렬

지금까지는 $A$ 를 정확히 안다고 가정했습니다. 실제로는 $A$ 에도 오차가 있습니다.
불확실성을 다루는 방법은 두 가지입니다.

- **확률적 강건 근사**: $A$ 를 확률 변수로 보고 $\mathbf{E}\|Ax - b\|$ 를 최소화합니다.
- **최악 경우 강건 근사**: $A$ 가 집합 $\mathcal{A}$ 안에 있다고 보고 $\sup_{A \in \mathcal{A}} \|Ax - b\|$ 를 최소화합니다.

두 문제 모두 볼록이지만, 계산이 쉬운 경우는 일부 노름, 분포, 집합에 한정됩니다.

### 확률적 강건 최소 제곱은 Tikhonov 정규화입니다

$A = \bar{A} + U$ 이고 $\mathbf{E}\,U = 0$, $\mathbf{E}\,U^\top U = P$ 라고 가정합니다. 목적 함수를 전개합니다.

$$
\begin{aligned}
\mathbf{E}\|(\bar{A} + U)x - b\|_2^2
&= \|\bar{A}x - b\|_2^2 + 2(\bar{A}x - b)^\top \mathbf{E}[U]\, x + \mathbf{E}[x^\top U^\top U x] \\
&= \|\bar{A}x - b\|_2^2 + x^\top P x
\end{aligned}
$$

가운데 항은 $\mathbf{E}\,U = 0$ 이라 사라집니다. $P = \delta I$ 이면 정확히 Tikhonov 정규화입니다.
**$A$ 의 불확실성이 클수록 $x$ 를 작게 유지해야 한다**는 뜻입니다. 큰 $x$ 는 $A$ 의 오차를 크게 증폭하기 때문입니다.

??? note "수식 배경과 전개: 확률적 강건 최소 제곱의 기댓값 전개와 Tikhonov 정규화 일치 유도"

    **기호와 배경**

    데이터 행렬 $A$ 가 정확히 고정된 값이 아니라 평균 $\bar{A}$ 주변에서 무작위 잡음 $U$ 만큼 흔들릴 때, 평균적인 제곱 오차 $\mathbf{E}\lVert (\bar{A} + U)x - b \rVert_2^2$ 를 최소화하면 신기하게도 Ridge(Tikhonov) 정규화 항 $x^\top P x$ 가 자연스럽게 생겨납니다. 기댓값 기호 $\mathbf{E}$ 안에서 상수와 확률 변수를 분리하는 계산입니다.

    - $\mathbf{E}[\cdot]$: 무작위 변수(여기서는 오차 행렬 $U$)의 가능한 모든 실현에 대한 평균(기댓값)입니다.
    - $\bar{A}$: 무작위가 아닌 고정된 평균 행렬입니다. $x$ 와 $b$ 도 결정된(상수) 벡터입니다.
    - $U$: 평균이 영행렬($\mathbf{E}\, U = 0$)인 무작위 오차 행렬입니다.
    - $P = \mathbf{E}[U^\top U]$: 오차 행렬의 제곱 평균(공분산 행렬과 비례)으로, 오차가 어느 방향으로 얼마나 큰지 담고 있습니다.

    **단계별 전개**

    1단계로, 노름 안쪽을 확정 부분 $r_0 = \bar{A}x - b$ 와 무작위 부분 $Ux$ 의 합으로 묶은 뒤, 내적 $\lVert r_0 + Ux \rVert_2^2 = (r_0 + Ux)^\top (r_0 + Ux)$ 을 전개합니다.

    $$
    \begin{aligned}
    \lVert (\bar{A} + U)x - b \rVert_2^2 &= \lVert r_0 + Ux \rVert_2^2 \\
    &= r_0^\top r_0 + r_0^\top (Ux) + (Ux)^\top r_0 + (Ux)^\top (Ux) \\
    &= \lVert \bar{A}x - b \rVert_2^2 + 2(\bar{A}x - b)^\top U x + x^\top U^\top U x
    \end{aligned}
    $$

    (가운데 두 항 $r_0^\top (Ux)$ 와 $(Ux)^\top r_0$ 은 서로 전치 관계인 스칼라여서 값이 같으므로 $2 r_0^\top U x$ 로 합쳐집니다.)

    2단계로, 양변에 기댓값 $\mathbf{E}[\cdot]$ 을 취합니다. 기댓값의 선형성에 의해 덧셈 항마다 $\mathbf{E}$ 를 따로 붙일 수 있고, 무작위가 아닌 $\bar{A}, x, b$ 는 상수처럼 $\mathbf{E}$ 밖으로 그대로 꺼낼 수 있습니다.

    $$
    \mathbf{E}\lVert (\bar{A} + U)x - b \rVert_2^2 = \lVert \bar{A}x - b \rVert_2^2 + 2(\bar{A}x - b)^\top \mathbf{E}[U]\, x + x^\top \mathbf{E}[U^\top U]\, x
    $$

    3단계로, 가정 $\mathbf{E}[U] = 0$ 과 $\mathbf{E}[U^\top U] = P$ 를 대입하면 가운데 교차항이 깔끔하게 사라지고 두 항만 남습니다.

    $$
    \mathbf{E}\lVert (\bar{A} + U)x - b \rVert_2^2 = \lVert \bar{A}x - b \rVert_2^2 + 0 + x^\top P x = \lVert \bar{A}x - b \rVert_2^2 + x^\top P x
    $$

    만약 $U$ 의 각 열이 서로 상관없고 열마다 원소 제곱의 기댓값 합이 $\delta$ 로 같아서 $P = \delta I$ 가 되면, 마지막 항은 $x^\top (\delta I) x = \delta \lVert x \rVert_2^2$ 이 되어 Tikhonov 정규화와 토씨 하나 틀리지 않고 같아집니다.

    한 줄 직관: **정규화 항 $\delta \lVert x \rVert_2^2$ 은 단순한 경험적 트릭이 아니라, 입력 행렬 $A$ 에 섞인 평균 $0$ 의 무작위 잡음이 오차를 부풀리는 평균 분산 효과입니다.**

    - **관련 기초 문서**: [확률론](../probability/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

### 최악 경우: 노름 정규화

불확실성 집합이 $\mathcal{A} = \{\bar{A} + U \mid \|U\|_2 \le \rho\}$ ($\|U\|_2$ 는 최대 특잇값)이면 최악 잔차를 직접 계산할 수 있습니다.

$$
\sup_{\|U\|_2 \le \rho} \|(\bar{A} + U)x - b\|_2 = \|\bar{A}x - b\|_2 + \rho \|x\|_2
$$

삼각 부등식으로 좌변이 우변보다 크지 않습니다. 반대 방향은 $Ux$ 가 $\bar{A}x - b$ 와 같은 방향을 향하는
랭크 1 행렬 $U = \rho\, \dfrac{(\bar{A}x - b)}{\|\bar{A}x - b\|_2} \dfrac{x^\top}{\|x\|_2}$ 로 확인합니다.
결과는 **제곱하지 않은 노름의 정규화 문제**입니다. 이 문제는 이차 원뿔 계획(SOCP)으로 풉니다.
불확실성 집합이 타원체이면 최악 경우 강건 최소 제곱은 반정부호 계획(SDP)이 됩니다(교재 6.4.2절).

??? note "수식 배경과 전개: 최악 경우 강건 최소 제곱의 상계·등호 달성($\sup_{\lVert U \rVert_2 \le \rho} \lVert (\bar{A} + U)x - b \rVert_2$) 유도"

    **기호와 배경**

    행렬 오차 $U$ 의 크기(최대 특잇값)가 $\rho$ 이하라는 것만 알고 분포는 모를 때, 가능한 모든 오차 $U$ 중 잔차를 가장 크게 키우는 최악의 시나리오를 계산하는 식입니다. 왜 확률적 평균일 때는 제곱 노름 $\delta \lVert x \rVert_2^2$ 이 붙고, 최악 경우일 때는 제곱하지 않은 노름 $\rho \lVert x \rVert_2$ 가 붙는지 두 방향 부등식으로 확인합니다.

    - $\sup_{\lVert U \rVert_2 \le \rho}$: 행렬 노름이 $\rho$ 이하인 모든 오차 행렬 $U$ 를 다 시도해 보았을 때의 상한(최댓값)입니다.
    - $\lVert U \rVert_2$: 행렬 $U$ 의 스펙트럴 노름(최대 특잇값)으로, 임의의 벡터 $z$ 에 $U$ 를 곱했을 때 길이가 최대 몇 배까지 늘어나는지($\max_{z \neq 0} \lVert Uz \rVert_2 / \lVert z \rVert_2$)를 뜻합니다.
    - $\dfrac{r}{\lVert r \rVert_2} \dfrac{x^\top}{\lVert x \rVert_2}$: 두 단위 벡터의 외적(outer product)으로 만든 랭크 1 행렬입니다. 오른쪽에서 벡터 $x$ 를 받으면 방향을 $r$ 쪽으로 돌려줍니다.

    **단계별 전개**

    등식 $A = B$ 를 증명하기 위해 "좌변 $\le$ 우변" 과 "등호가 실제로 달성됨(좌변 $\ge$ 우변)" 두 가지를 보입니다.

    1단계(상계 보이기, $\le$): 삼각 부등식 $\lVert v + w \rVert_2 \le \lVert v \rVert_2 + \lVert w \rVert_2$ 와 행렬 노름 성질 $\lVert Ux \rVert_2 \le \lVert U \rVert_2 \lVert x \rVert_2$ 를 차례로 적용합니다.

    $$
    \lVert (\bar{A} + U)x - b \rVert_2 = \lVert (\bar{A}x - b) + Ux \rVert_2 \le \lVert \bar{A}x - b \rVert_2 + \lVert Ux \rVert_2 \le \lVert \bar{A}x - b \rVert_2 + \lVert U \rVert_2 \lVert x \rVert_2
    $$

    조건 $\lVert U \rVert_2 \le \rho$ 를 대입하면 어떤 $U$ 를 가져와도 우변 $\lVert \bar{A}x - b \rVert_2 + \rho \lVert x \rVert_2$ 를 넘을 수 없습니다.

    2단계(등호 달성 확인): 이제 이 상한값에 실제로 닿는 최악의 행렬 $U^\star$ 를 하나 직접 만듭니다. $r = \bar{A}x - b$ 라고 줄여 쓰겠습니다. (만약 $x = 0$ 이면 양변이 $\lVert b \rVert_2$ 로 자명하게 같고, $r = 0$ 이면 아무 단위 벡터 $q$ 와 $U^\star = \rho q x^\top / \lVert x \rVert_2$ 를 잡으면 됩니다.) $r \neq 0$ 이고 $x \neq 0$ 일 때, 다음 행렬을 생각합니다.

    $$
    U^\star = \rho \, \frac{r}{\lVert r \rVert_2} \frac{x^\top}{\lVert x \rVert_2}
    $$

    먼저 $\lVert U^\star \rVert_2 \le \rho$ 인지 확인합니다. 길이가 $1$ 인 임의의 벡터 $z$ 에 $U^\star$ 를 곱하면 코시-슈바르츠 부등식에 의해 $|x^\top z| \le \lVert x \rVert_2 \lVert z \rVert_2 = \lVert x \rVert_2$ 이므로 다음과 같습니다.

    $$
    \lVert U^\star z \rVert_2 = \rho \, \left\lVert \frac{r}{\lVert r \rVert_2} \right\rVert_2 \frac{|x^\top z|}{\lVert x \rVert_2} = \rho \cdot 1 \cdot \frac{|x^\top z|}{\lVert x \rVert_2} \le \rho
    $$

    따라서 $\lVert U^\star \rVert_2 = \rho$ 로 허용 범위 안에 들어옵니다. 이제 $U^\star x$ 를 계산하면 $x^\top x = \lVert x \rVert_2^2$ 이 되어 약분됩니다.

    $$
    U^\star x = \rho \, \frac{r}{\lVert r \rVert_2} \frac{x^\top x}{\lVert x \rVert_2} = \rho \, \frac{r}{\lVert r \rVert_2} \lVert x \rVert_2 = \left(\frac{\rho \lVert x \rVert_2}{\lVert r \rVert_2}\right) r
    $$

    $U^\star x$ 가 기존 잔차 $r$ 과 완전히 같은 방향을 가리키므로, 두 벡터를 더할 때 상쇄 없이 길이가 그대로 합쳐집니다.

    $$
    \lVert r + U^\star x \rVert_2 = \left\lVert \left(1 + \frac{\rho \lVert x \rVert_2}{\lVert r \rVert_2}\right) r \right\rVert_2 = \left(1 + \frac{\rho \lVert x \rVert_2}{\lVert r \rVert_2}\right) \lVert r \rVert_2 = \lVert \bar{A}x - b \rVert_2 + \rho \lVert x \rVert_2
    $$

    한 줄 직관: **최악의 행렬 오차 $U^\star$ 는 입력 벡터 $x$ 를 받아 정확히 기존 잔차 $\bar{A}x - b$ 와 같은 방향으로 오차를 덧붙여, 삼각 부등식이 등호가 되게 만듭니다.**

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [4. 볼록 최적화 문제](04-convex-problems.md)

## 6. 함수 피팅과 보간

### 기저 함수로 함수 공간을 매개화합니다

데이터 $(u_i, y_i)$ 에 함수를 맞추는 문제도 근사 문제입니다. 기저 함수 $f_1, \dots, f_n$ 의 선형 결합을 씁니다.

$$
f(u) = x_1 f_1(u) + \cdots + x_n f_n(u)
$$

$f(u_i)$ 는 $x$ 에 대해 선형입니다. 따라서 $\sum_i \phi(f(u_i) - y_i)$ 를 최소화하는 문제는 1~2절의 근사 문제와 같습니다.
기저로는 다항식, 스플라인, 삼각 함수를 씁니다. $f$ 에 대한 다음 조건도 $x$ 에 대해 볼록입니다.

- 특정 점에서의 값이나 미분 값의 범위: $x$ 에 대한 선형 부등식입니다.
- 구간 위 최댓값의 상한: 선형 부등식 무한 개의 교집합이므로 볼록입니다.
- 계수의 희소성: $\|x\|_1$ 정규화로 적은 기저만 쓰는 **희소 표현(sparse description)** 을 얻습니다.

### 볼록 함수로 보간하기

데이터 $(u_i, y_i)$ 를 지나는 볼록 함수가 존재할까요? 교재 6.5.5절의 답은 다음 조건입니다.

$$
\exists\, g_1, \dots, g_m \quad \text{such that} \quad y_j \ge y_i + g_i^\top (u_j - u_i) \quad \text{for all } i, j
$$

필요성은 볼록 함수의 1차 조건([3장](03-convex-functions.md))에서 나옵니다. $g_i$ 를 $u_i$ 에서의 기울기로 두면 됩니다.
충분성은 $f(z) = \max_i \big(y_i + g_i^\top (z - u_i)\big)$ 를 만들면 확인됩니다. 이 함수는 아핀 함수의 최댓값이라 볼록이고,
조건 덕분에 $f(u_i) = y_i$ 입니다. 조건이 $(g_i)$ 에 대한 선형 부등식이므로 존재 여부를 LP로 판정합니다.
같은 아이디어로 "볼록 함수로 맞추는 최소 제곱 피팅"도 QP로 풀립니다.

## 핵심 정리

| 개념 | 핵심 식 | 기억할 점 |
| --- | --- | --- |
| 노름 근사 | $\min \lVert Ax - b \rVert$ | $\ell_2$ 는 평균, $\ell_1$ 은 중앙값, $\ell_\infty$ 는 범위의 중점처럼 동작합니다. |
| 페널티 근사 | $\min \sum \phi(r_i)$ | 0 근처와 큰 값 쪽의 증가 속도가 잔차 분포를 정합니다. |
| Huber | 제곱 + 선형 | 이상치에 강건하고 미분 가능합니다. |
| 최소 노름 | $\min \lVert x \rVert$ s.t. $Ax = b$ | $\ell_2$ 해는 $A^\top(AA^\top)^{-1}b$, $\ell_1$ 해는 희소합니다. |
| ridge | $(A^\top A + \delta I)^{-1} A^\top b$ | 확률적 강건 최소 제곱과 같습니다. |
| lasso | soft thresholding | $\lvert b \rvert \le \lambda$ 이면 정확히 0입니다. |
| total variation | $\sum \lvert \hat{x}_{i+1} - \hat{x}_i \rvert$ | 급격한 변화를 보존합니다. |
| 최악 경우 강건 | $\lVert \bar{A}x - b \rVert_2 + \rho \lVert x \rVert_2$ | 제곱하지 않은 정규화이며 SOCP입니다. |

## 다음 장

6장에서는 페널티 함수를 "가깝다"의 정의로 골랐습니다. [다음 장](07-statistical-estimation.md)에서는 같은 페널티가
**잡음의 확률 분포**에서 자연스럽게 나온다는 것을 최대우도 추정으로 보입니다.
