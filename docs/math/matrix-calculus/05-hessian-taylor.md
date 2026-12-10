---
title: 5. 헤시안 행렬과 2차 테일러 근사
tags:
  - math
  - matrix-calculus
---

# 5. 헤시안 행렬과 2차 테일러 근사

그래디언트 $\nabla f(\mathbf{x})$ 는 현재 위치에서 함수가 어느 방향으로 가파르게 올라가는지 알려 주는 **일차 정보(기울기)** 입니다. 하지만 경사 하강법으로 $\nabla f(\mathbf{x}^*) = \mathbf{0}$ 인 정류점에 도달했을 때, 그곳이 우리가 찾던 골짜기 바닥(극솟점)인지, 산꼭대기(극댓점)인지, 아니면 한쪽으로는 올라가고 다른 쪽으로는 내려가는 **안장점(saddle point)** 인지 기울기만으로는 구별할 수 없습니다. 이를 판별하고 최적의 보폭을 가늠하려면 함수가 어떻게 휘어 있는지를 나타내는 **이차 정보(곡률)**, 즉 **헤시안 행렬(Hessian matrix)** 이 필요합니다.

!!! info "원문과 자료"
    - 교재 1: Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* ([arXiv:1802.01528](https://arxiv.org/pdf/1802.01528)), Section 2–3 (Review & Vector Calculus)
    - 교재 2: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning* ([mml-book.github.io](https://mml-book.github.io/)), Chapter 5 Vector Calculus (5.4–5.6절)

## 1. 이계 편미분과 대칭 헤시안 행렬

스칼라 함수 $f : \mathbb{R}^n \to \mathbb{R}$ 가 두 번 미분 가능할 때, $x_j$ 로 먼저 편미분한 뒤 그 결과를 다시 $x_i$ 로 편미분한 값을 **이계 편미분(second-order partial derivative)** 이라고 합니다.

$$
\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial}{\partial x_i}\left(\frac{\partial f}{\partial x_j}\right)
$$

이 모든 이계 편미분 $n^2$ 개를 모아 만든 $n \times n$ 정방행렬이 **헤시안 행렬(Hessian matrix)** $H_f(\mathbf{x})$ 또는 $\nabla^2 f(\mathbf{x})$ 입니다.

$$
H_f(\mathbf{x}) = \nabla^2 f(\mathbf{x}) = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1^2} & \frac{\partial^2 f}{\partial x_1 \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\ \frac{\partial^2 f}{\partial x_2 \partial x_1} & \frac{\partial^2 f}{\partial x_2^2} & \cdots & \frac{\partial^2 f}{\partial x_2 \partial x_n} \\ \vdots & \vdots & \ddots & \vdots \\ \frac{\partial^2 f}{\partial x_n \partial x_1} & \frac{\partial^2 f}{\partial x_n \partial x_2} & \cdots & \frac{\partial^2 f}{\partial x_n^2} \end{bmatrix} \in \mathbb{R}^{n \times n}
$$

### 슈바르츠 정리와 대칭성

미적분학의 **슈바르츠 정리(Schwarz's theorem, 또는 클레로 정리)** 에 따르면, $f$ 의 모든 이계 편미분이 연속($f \in C^2$)이면 편미분 순서를 바꾸어도 결과가 같습니다.

$$
\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i} \quad (\forall\, i, j)
$$

따라서 우리가 머신러닝에서 다루는 매끄러운 손실 함수 대부분의 헤시안은 **대칭 행렬(symmetric matrix)** 입니다.

$$
H_f(\mathbf{x})^\top = H_f(\mathbf{x})
$$

대칭 행렬은 선형대수의 **스펙트럼 정리(spectral theorem)** 에 따라 모든 고윳값이 실수이고, 서로 직교하는 단위 고유벡터들로 공간 전체의 정규직교 기저를 이룰 수 있습니다. 이 성질 덕분에 헤시안의 고윳값 부호만으로 다차원 공간의 곡률을 깔끔하게 분석할 수 있습니다.

??? note "수식 배경과 전개: 그래디언트의 야코비안으로서의 헤시안"
    [2장](02-vector-jacobian.md)에서 벡터 함수 $\mathbf{g}(\mathbf{x}) \in \mathbb{R}^m$ 의 야코비안 $J_{\mathbf{g}}(\mathbf{x})$ 은 $(i, j)$ 성분이 $\frac{\partial g_i}{\partial x_j}$ 인 $m \times n$ 행렬로 정의했습니다.

    이제 $\mathbf{g}(\mathbf{x})$ 자리에 스칼라 함수 $f$ 의 열벡터 그래디언트 $\nabla f(\mathbf{x}) \in \mathbb{R}^n$ 을 넣어 봅시다. 즉 $g_i(\mathbf{x}) = \frac{\partial f}{\partial x_i}$ 입니다. 그러면 그래디언트 벡터 함수의 야코비안은 $n \times n$ 행렬이 되며 그 $(i, j)$ 성분은 다음과 같습니다.

    $$
    \left(J_{\nabla f}(\mathbf{x})\right)_{ij} = \frac{\partial (\nabla f(\mathbf{x}))_i}{\partial x_j} = \frac{\partial}{\partial x_j}\left(\frac{\partial f}{\partial x_i}\right) = \frac{\partial^2 f}{\partial x_j \partial x_i}
    $$

    슈바르츠 정리에 의해 $\frac{\partial^2 f}{\partial x_j \partial x_i} = \frac{\partial^2 f}{\partial x_i \partial x_j}$ 이므로, 대칭인 경우에는 행과 열 인덱스를 바꾸어도 똑같습니다.

    $$
    H_f(\mathbf{x}) = J_{\nabla f}(\mathbf{x}) = \left(J_{\nabla f}(\mathbf{x})\right)^\top
    $$

    정리하면 **헤시안 행렬은 그래디언트 벡터장의 야코비안** 입니다. 이는 뒤에서 자동 미분으로 헤시안-벡터 곱(HVP)을 계산할 때 일차 미분을 두 번 중첩 적용할 수 있는 이론적 근거가 됩니다.

---

## 2. 다변수 2차 테일러 전개

1변수 함수 $f(x)$ 를 점 $x$ 근방에서 작은 변위 $\Delta x$ 에 대해 2차 다항식으로 근사하면 다음과 같습니다.

$$
f(x + \Delta x) \approx f(x) + f'(x)\Delta x + \frac{1}{2} f''(x) (\Delta x)^2
$$

이를 $n$차원 공간의 점 $\mathbf{x} \in \mathbb{R}^n$ 과 변위 벡터 $\mathbf{v} \in \mathbb{R}^n$ 로 일반화한 것이 **다변수 2차 테일러 근사(second-order Taylor expansion)** 입니다.

$$
f(\mathbf{x} + \mathbf{v}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{v} + \frac{1}{2} \mathbf{v}^\top H_f(\mathbf{x}) \mathbf{v}
$$

각 항이 담당하는 기하학적 역할은 분명합니다.

- **$0$차항** $f(\mathbf{x})$: 기준점에서의 높이입니다.
- **$1$차항** $\nabla f(\mathbf{x})^\top \mathbf{v}$: 점 $\mathbf{x}$ 에 접하는 평면(접초평면)을 따라 이동했을 때의 선형 변화량입니다.
- **$2$차항** $\frac{1}{2} \mathbf{v}^\top H_f(\mathbf{x}) \mathbf{v}$: 접평면에서 함수가 위나 아래로 휘어지는 정도를 보정하는 이차 곡률 항입니다.

단위 방향 벡터 $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$) 를 따라 $\mathbf{v} = t\mathbf{u}$ 만큼 움직일 때, 이 방향의 **이계 방향 도함수(directional curvature)** 는 $\mathbf{u}^\top H_f(\mathbf{x}) \mathbf{u}$ 입니다. 즉 이차 형식 $\mathbf{v}^\top H_f(\mathbf{x}) \mathbf{v}$ 의 부호와 크기가 바로 그 방향의 곡률입니다.

??? note "수식 배경과 전개: 1변수 연쇄 법칙으로 다변수 2차 테일러 전개 유도하기"
    $n$차원 함수 $f(\mathbf{x} + \mathbf{v})$ 를 직접 다루는 대신, 기준점 $\mathbf{x}$ 에서 변위 $\mathbf{v}$ 방향으로 뻗어 나가는 직선 위에서의 $1$변수 함수 $g(t)$ 를 정의합시다.

    $$
    g(t) = f(\mathbf{x} + t\mathbf{v}) \quad (t \in [0, 1])
    $$

    그러면 $g(0) = f(\mathbf{x})$ 이고 $g(1) = f(\mathbf{x} + \mathbf{v})$ 입니다. $1$변수 함수 $g(t)$ 에 $t = 0$ 근방의 맥클로린(테일러) 전개를 적용하고 $t = 1$ 을 대입하면 다음과 같습니다.

    $$
    g(1) \approx g(0) + g'(0) + \frac{1}{2} g''(0)
    $$

    이제 [3장](03-chain-rule-backprop.md)의 연쇄 법칙으로 $g'(t)$ 와 $g''(t)$ 를 구해 봅시다. 중간 변수 $\mathbf{z}(t) = \mathbf{x} + t\mathbf{v}$ 로 두면 $\frac{dz_i}{dt} = v_i$ 입니다. 따라서 일차 도함수는 다음과 같습니다.

    $$
    g'(t) = \sum_{i=1}^{n} \frac{\partial f(\mathbf{z})}{\partial z_i} \frac{dz_i}{dt} = \sum_{i=1}^{n} \frac{\partial f(\mathbf{z})}{\partial z_i} v_i = \nabla f(\mathbf{z})^\top \mathbf{v}
    $$

    여기에 $t = 0$ 을 대입하면 $\mathbf{z}(0) = \mathbf{x}$ 이므로 $g'(0) = \nabla f(\mathbf{x})^\top \mathbf{v}$ 입니다. 이제 $g'(t)$ 를 $t$ 에 대해 한 번 더 미분합니다. 각 항의 $\frac{\partial f(\mathbf{z})}{\partial z_i}$ 도 $\mathbf{z}(t)$ 의 함수이므로 다시 연쇄 법칙을 씁니다.

    $$
    g''(t) = \sum_{i=1}^{n} \left( \sum_{j=1}^{n} \frac{\partial^2 f(\mathbf{z})}{\partial z_j \partial z_i} \frac{dz_j}{dt} \right) v_i = \sum_{i=1}^{n} \sum_{j=1}^{n} \frac{\partial^2 f(\mathbf{z})}{\partial z_j \partial z_i} v_i v_j
    $$

    여기에 $t = 0$ 을 대입하고 $(H_f)_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$ (대칭성으로 $\frac{\partial^2 f}{\partial x_j \partial x_i}$ 와 동일)로 쓰면 이차 형식 행렬 곱을 얻습니다.

    $$
    g''(0) = \sum_{i=1}^{n} \sum_{j=1}^{n} v_i \left(H_f(\mathbf{x})\right)_{ij} v_j = \mathbf{v}^\top H_f(\mathbf{x}) \mathbf{v}
    $$

    세 항 $g(0), g'(0), \frac{1}{2}g''(0)$ 을 모으면 다변수 2차 테일러 근사식이 완성됩니다.

    $$
    f(\mathbf{x} + \mathbf{v}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{v} + \frac{1}{2}\mathbf{v}^\top H_f(\mathbf{x}) \mathbf{v}
    $$

---

## 3. 볼록성·안장점·곡률 판정

정류점 $\mathbf{x}^*$ ($\nabla f(\mathbf{x}^*) = \mathbf{0}$) 에서는 테일러 전개의 일차항이 사라집니다.

$$
f(\mathbf{x}^* + \mathbf{v}) - f(\mathbf{x}^*) \approx \frac{1}{2} \mathbf{v}^\top H_f(\mathbf{x}^*) \mathbf{v}
$$

따라서 정류점 주변에서 함수 값이 증가하는지 감소하는지는 전적으로 대칭 행렬 $H = H_f(\mathbf{x}^*)$ 의 **정부호성(definiteness)**, 곧 고윳값 $\lambda_1, \dots, \lambda_n$ 의 부호에 달려 있습니다.

### 이차 판정법 (Second Derivative Test)

| 헤시안 $H$ 의 성질 | 기호 | 고윳값 $\lambda_i$ 조건 | 기하학적 모양과 정류점 판정 |
| :--- | :--- | :--- | :--- |
| **양의 정부호 (PD)** | $H \succ 0$ | 모든 $\lambda_i > 0$ | 모든 방향으로 아래로 볼록 $\implies$ **엄격한 지역 최솟점** |
| **음의 정부호 (ND)** | $H \prec 0$ | 모든 $\lambda_i < 0$ | 모든 방향으로 위로 볼록 $\implies$ **엄격한 지역 최댓점** |
| **부정호 (Indefinite)** | — | $\lambda_i > 0$ 과 $\lambda_j < 0$ 공존 | 일부 방향은 증가, 일부 방향은 감소 $\implies$ **안장점(saddle point)** |
| **양의 준정부호 (PSD)** | $H \succeq 0$ | 모든 $\lambda_i \ge 0$ ($\lambda_k = 0$ 존재) | $0$인 방향으로 곡률 불명확 $\implies$ **이차 판정만으로는 불확정** (최솟점 또는 변곡 가능) |

$H \succeq 0$ 일 때 2차 판정이 불확정인 대표적인 예는 $(0, 0)$ 에서 $f_1(x, y) = x^2 + y^4$ (최솟점)과 $f_2(x, y) = x^2 - y^4$ (안장점)입니다. 두 함수 모두 원점에서 헤시안이 $\operatorname{diag}(2, 0)$ 이지만 $y$ 축 방향의 $4$차항 부호가 달라 성질이 갈립니다.

### 전역 볼록성 판정과 조건수

한 점에서의 극값 판정을 넘어, 볼록 정의역 위의 모든 점 $\mathbf{x}$ 에서 헤시안이 양의 준정부호라면 함수 전체가 **볼록 함수(convex function)** 입니다.

$$
f \text{ 가 볼록 함수} \iff \nabla^2 f(\mathbf{x}) \succeq 0 \quad (\forall\, \mathbf{x} \in \operatorname{dom} f)
$$

볼록 함수에서는 모든 정류점이 곧 **전역 최솟점** 이며 안장점이 존재하지 않습니다.

한편 정류점이 양의 정부호($H \succ 0$)일 때도, 가장 큰 고윳값 $\lambda_{\max}$ 와 가장 작은 고윳값 $\lambda_{\min}$ 의 비율인 **조건수(condition number)** $\kappa(H) = \frac{\lambda_{\max}}{\lambda_{\min}}$ 가 크면 등고선이 한쪽으로 길게 찌그러진 좁은 협곡 형태가 됩니다. 이런 지형에서는 경사 하강법이 가파른 벽을 따라 지그재그로 진동하며 느리게 수렴하고, 반대로 역헤시안을 곱해 보폭과 방향을 보정하는 **뉴턴 방법(Newton's method)** $\mathbf{x}_{k+1} = \mathbf{x}_k - H(\mathbf{x}_k)^{-1} \nabla f(\mathbf{x}_k)$ 은 $2$차 함수에 대해 단 한 번에 최솟점으로 수렴합니다.

<figure markdown>
![찌그러진 등고선 위에서 경사 하강법의 지그재그 경로와 뉴턴 방법의 한 걸음](images/05-gd-vs-newton.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 조건수가 큰 2차 함수에서의 경사 하강법과 뉴턴 방법</span>

4절 예제의 극솟점 $\mathbf{p}_1 = (1, 1)$ 에서 헤시안으로 만든 2차 모형입니다. 조건수는 약 $5.83$ 이고 등고선은 긴 타원입니다. 경사 하강법은 $\eta = 0.27$ 로 $14$걸음을 걸으며 좌우로 흔들립니다. 뉴턴 방법은 같은 출발점에서 한 걸음에 $\mathbf{p}_1$ 에 닿습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 고윳값 분해로 이차 형식이 주축(principal axes)으로 분리되는 이유"
    대칭 행렬 $H \in \mathbb{R}^{n \times n}$ 은 스펙트럼 정리에 의해 직교 행렬 $Q = [\mathbf{q}_1, \dots, \mathbf{q}_n]$ ($Q^\top Q = I$)과 대각 고윳값 행렬 $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ 으로 분해됩니다.

    $$
    H = Q \Lambda Q^\top
    $$

    이 식을 이차 형식 $\mathbf{v}^\top H \mathbf{v}$ 에 대입해 봅시다.

    $$
    \mathbf{v}^\top H \mathbf{v} = \mathbf{v}^\top Q \Lambda Q^\top \mathbf{v} = (Q^\top \mathbf{v})^\top \Lambda (Q^\top \mathbf{v})
    $$

    여기서 고유벡터 기저로 회전한 새 좌표 벡터 $\tilde{\mathbf{v}} = Q^\top \mathbf{v}$ (각 성분 $\tilde{v}_i = \mathbf{q}_i^\top \mathbf{v}$)를 도입하면, 교차항 $v_i v_j$ ($i \ne j$)가 완전히 사라지고 제곱항의 합만 남습니다.

    $$
    \mathbf{v}^\top H \mathbf{v} = \tilde{\mathbf{v}}^\top \Lambda \tilde{\mathbf{v}} = \sum_{i=1}^{n} \lambda_i \tilde{v}_i^2
    $$

    이 결과는 왜 고윳값 부호가 정류점을 결정하는지 직관적으로 설명합니다. $\tilde{v}_i^2 \ge 0$ 이므로, 모든 $\lambda_i > 0$ 이면 $0$ 이 아닌 어떤 변위 $\mathbf{v}$ 를 택해도 $\sum \lambda_i \tilde{v}_i^2 > 0$ 이 되어 사방으로 값이 커집니다(지역 최솟점). 반대로 $\lambda_1 > 0, \lambda_2 < 0$ 이면 $\mathbf{q}_1$ 방향으로 갈 때는 값이 올라가고 $\mathbf{q}_2$ 방향으로 갈 때는 값이 내려가는 말 안장 모양이 됩니다.

---

## 4. 수치 예제: 정류점 판정과 2차 테일러 근사 계산

비선형 함수 $f(x, y) = x^3 + y^2 + 2xy - 5x - 4y$ 의 정류점을 찾고, 헤시안으로 극솟점과 안장점을 판정한 뒤 2차 테일러 근사의 정확도를 확인해 봅시다.

### 1단계: 그래디언트와 헤시안 계산

일계 편미분을 구해 그래디언트를 적습니다.

$$
\nabla f(x, y) = \begin{bmatrix} \frac{\partial f}{\partial x} \\ \frac{\partial f}{\partial y} \end{bmatrix} = \begin{bmatrix} 3x^2 + 2y - 5 \\ 2y + 2x - 4 \end{bmatrix}
$$

각 성분을 다시 $x, y$ 로 편미분해 헤시안 행렬을 구합니다.

$$
H_f(x, y) = \begin{bmatrix} 6x & 2 \\ 2 & 2 \end{bmatrix}
$$

예상대로 비대각 성분 $\frac{\partial^2 f}{\partial x \partial y} = \frac{\partial^2 f}{\partial y \partial x} = 2$ 가 일치해 대칭 행렬입니다.

### 2단계: 정류점 찾기와 곡률 판정

$\nabla f(x, y) = \mathbf{0}$ 을 풀면 두 번째 식에서 $y = 2 - x$ 를 얻고, 첫 번째 식에 대입하면 $3x^2 + 2(2 - x) - 5 = 3x^2 - 2x - 1 = (3x + 1)(x - 1) = 0$ 이 됩니다. 따라서 정류점은 두 개입니다.

1. **첫 번째 정류점 $\mathbf{p}_1 = (1, 1)$**:

$$
H_f(1, 1) = \begin{bmatrix} 6 & 2 \\ 2 & 2 \end{bmatrix}
$$

$2 \times 2$ 대칭 행렬에서 행렬식 $\det(H) = \lambda_1 \lambda_2 = 6(2) - 2(2) = 8 > 0$ 이고 대각합 $\operatorname{tr}(H) = \lambda_1 + \lambda_2 = 8 > 0$ 입니다. 실제로 고윳값을 구하면 $\lambda = 4 \pm 2\sqrt{2} \approx 6.828,\; 1.172$ 로 **모두 양수** 입니다. 따라서 $\mathbf{p}_1 = (1, 1)$ 은 **엄격한 지역 최솟점** 이며, 조건수는 $\kappa = \frac{4 + 2\sqrt{2}}{4 - 2\sqrt{2}} \approx 5.83$ 입니다.

2. **두 번째 정류점 $\mathbf{p}_2 = \left(-\frac{1}{3}, \frac{7}{3}\right)$**:

$$
H_f\!\left(-\frac{1}{3}, \frac{7}{3}\right) = \begin{bmatrix} -2 & 2 \\ 2 & 2 \end{bmatrix}
$$

행렬식이 $\det(H) = (-2)(2) - (2)(2) = -8 < 0$ 이므로 두 고윳값의 부호가 서로 반대($\lambda = \pm 2\sqrt{2} \approx \pm 2.828$)입니다. 따라서 $\mathbf{p}_2$ 는 **안장점** 입니다.

<figure markdown>
![예제 함수의 등고선과 극솟점, 안장점의 고유 방향](images/05-stationary-points-contour.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 극솟점과 안장점 둘레의 등고선</span>

$\mathbf{p}_1$ 둘레의 등고선은 닫힌 타원이고, 두 고유 방향 모두 곡률이 양수입니다. $\mathbf{p}_2$ 에서는 등고선 $f \approx -3.815$ 가 자기 자신과 교차합니다. 초록 방향으로는 값이 커지고 빨간 방향으로는 값이 작아집니다.
</figcaption>
</figure>

### 3단계: $\mathbf{p}_1 = (1, 1)$ 에서의 2차 테일러 근사 비교

최솟점 $\mathbf{p}_1 = (1, 1)$ 에서 함숫값은 $f(1, 1) = 1 + 1 + 2 - 5 - 4 = -5$ 입니다. 이제 작은 변위 $\mathbf{v} = \begin{bmatrix} 0.1 \\ -0.2 \end{bmatrix}$ 만큼 이동한 점 $(1.1, 0.8)$ 의 함숫값을 2차 테일러 전개로 근사해 봅시다. $\nabla f(1, 1) = \mathbf{0}$ 이므로 일차항은 $0$ 입니다.

$$
\hat{f}_2(1.1, 0.8) = f(1, 1) + \frac{1}{2} \begin{bmatrix} 0.1 & -0.2 \end{bmatrix} \begin{bmatrix} 6 & 2 \\ 2 & 2 \end{bmatrix} \begin{bmatrix} 0.1 \\ -0.2 \end{bmatrix}
$$

먼저 행렬-벡터 곱 $H\mathbf{v}$ 를 계산합니다.

$$
\begin{bmatrix} 6 & 2 \\ 2 & 2 \end{bmatrix} \begin{bmatrix} 0.1 \\ -0.2 \end{bmatrix} = \begin{bmatrix} 0.6 - 0.4 \\ 0.2 - 0.4 \end{bmatrix} = \begin{bmatrix} 0.2 \\ -0.2 \end{bmatrix}
$$

이제 $\mathbf{v}^\top (H\mathbf{v})$ 를 구해 테일러 식에 대입합니다.

$$
\hat{f}_2(1.1, 0.8) = -5 + \frac{1}{2}\big((0.1)(0.2) + (-0.2)(-0.2)\big) = -5 + \frac{1}{2}(0.02 + 0.04) = -4.970
$$

실제 함숫값을 직접 계산하면 다음과 같습니다.

$$
f(1.1, 0.8) = (1.1)^3 + (0.8)^2 + 2(1.1)(0.8) - 5(1.1) - 4(0.8) = 1.331 + 0.64 + 1.76 - 5.5 - 3.2 = -4.969
$$

$1$차 근사만 썼다면 $-5$ 로 예측해 오차가 $0.031$ 이었겠지만, 헤시안을 반영한 $2$차 테일러 근사는 $-4.970$ 으로 실제 값과의 오차가 단 $0.001$ (누락된 $3$차항 $(0.1)^3 = 0.001$)에 불과합니다.

<figure markdown>
![변위 방향 직선 위에서 실제 함수 값과 1차, 2차 테일러 근사](images/05-taylor-along-line.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 직선 $\mathbf{p}_1 + t\mathbf{v}$ 위의 1차·2차 테일러 근사</span>

변위를 $t\mathbf{v}$ 로 늘려 가며 세 값을 비교했습니다. 본문의 점은 $t = 1$ 이고 2차 근사와 실제 값의 차이는 $0.001$ 입니다. 1차 근사는 수평선 $-5$ 에 머뭅니다. $t = \pm 6$ 에서는 빠진 3차항이 $\pm 0.216$ 까지 커집니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **고차원 손실 지형과 안장점**: 매개변수가 수십억 개인 딥러닝 손실 함수에서는 모든 방향의 고윳값이 양수인 지역 최댓점·최솟점보다 양수와 음수 고윳값이 섞인 **안장점** 이 압도적으로 많이 등장합니다. 확률적 경사 하강법(SGD)과 [모멘텀·적응형 최적화](../../ai/d2l/09-optimization.md)는 미니배치 잡음과 관성을 통해 곡률이 음수인 탈출 방향을 찾아 안장점을 빠져나옵니다.
- **적응형 학습률과 대각 헤시안 직관**: 매개변수가 $N$ 개인 신경망에서 $N \times N$ 헤시안 전체를 구하고 역행렬을 계산하는 것은 불가능($O(N^2)$ 메모리, $O(N^3)$ 연산)합니다. 그래서 [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 같은 일차 옵티마이저는 기울기 제곱의 지수이동평균으로 곡률의 대각 성분 크기를 간접 추정해 축별 보폭을 조절하고, K-FAC이나 자연 경사법(Natural Gradient)은 피셔 정보 행렬의 블록 대각 근사를 통해 효율적으로 이차 곡률 정보를 활용합니다.
- **대규모 언어 모델 양자화(PTQ)**: [양자화 기법](../../ai/llm-techniques/09-quantization.md) 중 GPTQ와 같은 방법은 가중치 $W$ 를 반올림할 때 층 출력 오차 $\Delta L \approx \frac{1}{2} \Delta \mathbf{w}^\top H \Delta \mathbf{w}$ 를 최소화합니다. 이때 선형층 제곱 오차의 헤시안이 입력 공분산 $H = 2XX^\top$ 로 주어진다는 점을 이용해, 민감도가 큰(고윳값이 큰 방향) 가중치의 양자화 오차를 나머지 가중치에 보정합니다.
- **자동 미분과 헤시안-벡터 곱(HVP)**: 실제 프레임워크에서는 거대한 $H$ 행렬을 만들지 않고도 임의의 벡터 $\mathbf{v}$ 에 대한 곱 $H\mathbf{v}$ 를 $O(N)$ 비용으로 정확히 구할 수 있습니다. $\mathbf{v}$ 가 $\mathbf{x}$ 와 무관한 상수 벡터일 때 $\nabla_{\mathbf{x}} \left(\nabla f(\mathbf{x})^\top \mathbf{v}\right) = H_f(\mathbf{x})\mathbf{v}$ 가 성립하기 때문입니다. 자세한 구현 원리는 [7. 자동 미분과 딥러닝 적용](07-autodiff-deep-learning.md)에서 다룹니다.

---

## 정리

- 스칼라 함수 $f(\mathbf{x})$ 의 이계 편미분을 모은 $n \times n$ **헤시안 행렬** $H_f(\mathbf{x})$ 는 그래디언트 벡터장의 야코비안이며, $f \in C^2$ 일 때 슈바르츠 정리에 의해 대칭 행렬입니다.
- **2차 테일러 근사** $f(\mathbf{x} + \mathbf{v}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{v} + \frac{1}{2}\mathbf{v}^\top H_f(\mathbf{x}) \mathbf{v}$ 는 접평면에 이차 곡률 보정을 더합니다.
- 정류점에서는 헤시안의 모든 고윳값이 양수이면 극솟점($H \succ 0$), 모두 음수이면 극댓점($H \prec 0$), 부호가 섞여 있으면 안장점입니다. 모든 점에서 $H \succeq 0$ 이면 함수가 전역적으로 볼록합니다.
- 고유벡터·고윳값과 대칭 행렬의 스펙트럼 정리는 [선형대수](../linear-algebra/index.md)에서, 헤시안을 이용한 볼록성 판정과 뉴턴 최적화는 [볼록 최적화](../convex-optimization/index.md)에서 더 깊게 배울 수 있습니다.
- 이어지는 [6. 로그-미분 트릭과 소프트맥스 미분](06-log-derivative-softmax.md)에서는 확률 모델과 강화학습의 핵심인 로그 우도 미분과 소프트맥스 야코비안을 다룹니다.
