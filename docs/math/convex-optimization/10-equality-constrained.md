---
title: 등식 제약 최소화
tags:
  - math
  - optimization
  - convex-optimization
---

# 10. 등식 제약 최소화

9장의 뉴턴법에 등식 제약 $Ax = b$ 를 더합니다. 결론부터 말하면 뉴턴법의 구조는 거의 바뀌지 않습니다.
뉴턴 단계를 구할 때 푸는 선형 방정식이 헤시안 하나에서 **KKT 시스템**으로 커질 뿐입니다.
이 장은 등식 제약을 다루는 세 가지 방법(제거, 쌍대, 뉴턴)을 비교합니다. 시작점이 제약을 만족하지 않아도
쓸 수 있는 **infeasible start 뉴턴법**도 유도합니다. 이 방법은 11장 원시-쌍대 내부점법의 원형입니다.

!!! info "원문과 자료"
    - 교재: Boyd & Vandenberghe, *Convex Optimization*, 10장 Equality constrained minimization (p.521–560)
    - 슬라이드: [EE364a 강의 슬라이드 p.327–352](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf#page=327)
    - 선수 내용: [9. 제약 없는 최소화](09-unconstrained.md)의 뉴턴법, [5. 쌍대성](05-duality.md)의 KKT 조건

## 1. 문제와 최적 조건

$$
\begin{aligned}
\text{minimize} \quad & f(x) \\
\text{subject to} \quad & Ax = b
\end{aligned}
$$

$f : \mathbf{R}^n \to \mathbf{R}$ 은 볼록이고 두 번 연속 미분 가능합니다. $A \in \mathbf{R}^{p \times n}$ 이고 $\operatorname{rank} A = p < n$ 이라고 가정합니다.
즉 제약의 개수가 변수보다 적고, 중복된 제약이 없습니다.

5장의 KKT 조건에 따르면 $x^\star$ 가 최적일 필요충분조건은 다음을 만족하는 $\nu^\star \in \mathbf{R}^p$ 의 존재입니다.

$$
A x^\star = b, \qquad \nabla f(x^\star) + A^\top \nu^\star = 0
$$

첫 식은 **원시 가능성**(primal feasibility), 둘째 식은 **쌍대 가능성**(dual feasibility) 조건입니다.
미지수는 $n + p$ 개이고 방정식도 $n + p$ 개입니다. 둘째 식은 기하학적으로 다음을 뜻합니다.
최적점에서 그래디언트는 $A$ 의 행 공간 $\mathcal{R}(A^\top)$ 에 있습니다. 즉 그래디언트는 가능 집합에 수직입니다.

### 등식 제약 이차 문제

$f(x) = \frac{1}{2} x^\top P x + q^\top x + r$ ($P \succeq 0$)이면 최적 조건이 선형 방정식이 됩니다.

$$
\begin{bmatrix} P & A^\top \\ A & 0 \end{bmatrix}
\begin{bmatrix} x^\star \\ \nu^\star \end{bmatrix}
=
\begin{bmatrix} -q \\ b \end{bmatrix}
$$

왼쪽의 $(n+p) \times (n+p)$ 행렬을 **KKT 행렬**이라고 합니다. KKT 행렬이 정칙일 필요충분조건은 다음과 같습니다.

$$
\mathcal{N}(P) \cap \mathcal{N}(A) = \{0\} \quad \Longleftrightarrow \quad P + A^\top A \succ 0
$$

$P$ 가 특이 행렬이어도 됩니다. $P$ 가 곡률을 주지 않는 방향을 제약이 막아 주면 해가 하나로 정해집니다.
이 장의 모든 알고리즘은 결국 이 형태의 선형 방정식을 반복해서 풉니다.

??? note "수식 배경과 전개: KKT 행렬과 정칙성 조건($\mathcal{N}(P) \cap \mathcal{N}(A) = \{0\} \iff P + A^\top A \succ 0$)"

    **기호와 배경**

    등식 제약 이차 문제를 KKT 연립방정식으로 바꿨을 때, 해 $(x^\star, \nu^\star)$ 가 유일하게 존재하려면 왼쪽의 $(n+p) \times (n+p)$ 블록 행렬이 가역(정칙)이어야 합니다.

    - $P \in \mathbf{R}^{n \times n}$: 2차 항의 계수 행렬로, 대칭이며 $P \succeq 0$ (양의 준정부호: 모든 벡터 $v$ 에 대해 $v^\top P v \ge 0$) 입니다.
    - $A \in \mathbf{R}^{p \times n}$: $p$ 개의 등식 제약을 모은 행렬이며, $\operatorname{rank} A = p$ 는 $p$ 개의 행(제약식)이 서로 일차 독립이라는 뜻입니다.
    - $\top$ (전치, transpose): 행과 열을 뒤바꾸는 기호입니다. $A^\top$ 는 $n \times p$ 행렬이 됩니다.
    - $\mathcal{N}(M)$ (영공간, null space): 행렬 $M$ 을 곱했을 때 영벡터가 되는 모든 벡터들의 집합 $\{v \mid Mv = 0\}$ 입니다.
    - $\cap$ (교집합): 두 조건을 동시에 만족하는 원소들의 모임입니다. $\mathcal{N}(P) \cap \mathcal{N}(A) = \{0\}$ 은 $Pv = 0$ 과 $Av = 0$ 을 동시에 만족하는 벡터가 영벡터 $0$ 뿐이라는 뜻입니다.
    - $\succ 0$ (양의 정부호): 영이 아닌 모든 벡터 $v \ne 0$ 에 대해 $v^\top M v > 0$ 이 성립한다는 뜻입니다.

    **단계별 전개**

    먼저 이차 문제 $f(x) = \frac{1}{2}x^\top P x + q^\top x + r$ 의 그래디언트를 구하면 $\nabla f(x) = Px + q$ 입니다. 이를 KKT 조건 $Ax^\star = b$, $\nabla f(x^\star) + A^\top \nu^\star = 0$ 에 대입해 정리하면 다음과 같습니다.

    $$
    P x^\star + A^\top \nu^\star = -q, \qquad A x^\star = b
    $$

    이 두 식을 위아래로 쌓아 행렬곱으로 적으면 본문의 $(n+p) \times (n+p)$ KKT 시스템이 됩니다. 정사각 행렬이 정칙(가역)일 필요충분조건은 동차 방정식의 해가 영벡터뿐인 것이므로, KKT 행렬에 벡터 $(v, w)$ 를 곱해 $0$ 이 된다고 가정해 봅시다.

    $$
    P v + A^\top w = 0, \qquad A v = 0
    $$

    첫째 식의 왼쪽에 $v^\top$ 를 곱하면 $v^\top P v + v^\top A^\top w = 0$ 이 됩니다. 이때 전치 성질에 의해 $v^\top A^\top = (Av)^\top$ 이고, 둘째 식에서 $Av = 0$ 이므로 $v^\top A^\top w = (Av)^\top w = 0$ 으로 사라집니다. 따라서 $v^\top P v = 0$ 만 남습니다.

    $P \succeq 0$ 이면 고윳값이 모두 $0$ 이상이므로 $v^\top P v = 0 \iff Pv = 0$ 이 성립합니다. 즉 $v \in \mathcal{N}(P)$ 이며, 원래 조건 $Av = 0$ 과 합치면 $v \in \mathcal{N}(P) \cap \mathcal{N}(A)$ 입니다. 만약 $\mathcal{N}(P) \cap \mathcal{N}(A) = \{0\}$ 이면 반드시 $v = 0$ 이 되고, 이를 $Pv + A^\top w = 0$ 에 넣으면 $A^\top w = 0$ 을 얻습니다. $\operatorname{rank} A = p$ 로 $A^\top$ 의 열들이 일차 독립이므로 $w = 0$ 까지 강제되어 KKT 행렬은 정칙이 됩니다. 반대로 $0$ 이 아닌 $v \in \mathcal{N}(P) \cap \mathcal{N}(A)$ 가 있으면 $(v, 0) \ne 0$ 이 KKT 행렬의 영공간에 들어가므로 정칙이 아닙니다.

    마지막으로 $P + A^\top A \succ 0$ 과의 동치성을 보이기 위해 임의의 $v \ne 0$ 에 대해 이차형식을 전개합니다.

    $$
    v^\top (P + A^\top A) v = v^\top P v + (Av)^\top (Av) = v^\top P v + \lVert Av \rVert_2^2
    $$

    두 항 모두 $0$ 이상이므로 합이 모든 $v \ne 0$ 에서 $0$ 보다 크려면 두 항이 동시에 $0$ 이 되는 $v \ne 0$ 가 없어야 합니다. 즉 $Pv = 0$ 이고 $Av = 0$ 인 벡터가 $v = 0$ 뿐이어야 하므로 $\mathcal{N}(P) \cap \mathcal{N}(A) = \{0\}$ 과 정확히 동치입니다.

    한 줄 직관: **목적 함수의 곡률이 없는 평평한 방향($\mathcal{N}(P)$)이라 하더라도, 제약 조건이 그 방향의 이동을 막아 준다면($\mathcal{N}(A)$ 에 속하지 않는다면) KKT 연립방정식은 유일한 해를 가집니다.**

    - **관련 기초 문서**: [5. 쌍대성](05-duality.md), [선형대수](../linear-algebra/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

## 2. 등식 제약을 다루는 세 가지 방법

### 방법 1: 제약 제거

$Ax = b$ 의 해 집합을 매개변수로 표현합니다.

$$
\{x \mid Ax = b\} = \{Fz + \hat{x} \mid z \in \mathbf{R}^{n-p}\}
$$

$\hat{x}$ 는 특수해이고, $F \in \mathbf{R}^{n \times (n-p)}$ 는 열이 $\mathcal{N}(A)$ 의 기저인 행렬입니다($AF = 0$, $\operatorname{rank} F = n - p$).
그러면 원래 문제는 제약 없는 문제가 됩니다.

$$
\text{minimize} \quad \tilde{f}(z) = f(Fz + \hat{x})
$$

이 문제를 9장의 방법으로 풀고 $x^\star = Fz^\star + \hat{x}$ 로 되돌립니다. 쌍대 변수는 $\nu^\star = -(AA^\top)^{-1} A \nabla f(x^\star)$ 로 복원합니다.

예를 들어 자원 배분 문제 $\min \sum_i f_i(x_i)$ s.t. $\sum_i x_i = b$ 는 $x_n = b - x_1 - \cdots - x_{n-1}$ 로 바꿔 제거할 수 있습니다.
신경망에서 확률 벡터를 직접 학습하지 않고 softmax 로 매개변수화하는 것도 같은 발상입니다.
다만 softmax 는 $\mathbf{1}^\top x = 1$ 과 $x \succ 0$ 을 함께 처리하는 비선형 매개변수화입니다.

제거의 단점은 구조 손실입니다. $\nabla^2 f$ 가 희소하거나 대각이어도 $F^\top \nabla^2 f F$ 는 대개 밀집 행렬입니다.
$F$ 의 선택에도 자유가 있습니다. $\tilde{F} = FT$ ($T$ 정칙)도 기저 행렬이고, 이 선택은 축소 문제의 좌표 변환에 해당합니다.

### 방법 2: 쌍대 문제 풀기

Lagrange 쌍대 함수는 켤레 함수 $f^*$ 로 표현됩니다.

$$
g(\nu) = -b^\top \nu + \inf_x \big(f(x) + \nu^\top A x\big) = -b^\top \nu - f^*(-A^\top \nu)
$$

쌍대 문제는 제약이 없는 최대화 문제입니다. Slater 조건이 성립하므로 강쌍대성이 성립합니다.
$g$ 가 두 번 미분 가능하면 9장의 방법으로 $\nu^\star$ 를 구합니다. 그다음 $\nabla f(x) + A^\top \nu^\star = 0$ 을 풀어 $x^\star$ 를 복원합니다.
$p \ll n$ 이면 쌍대 변수가 훨씬 적으므로 유리합니다.

### 방법 3: 등식 제약 뉴턴법

제약을 없애지 않고 원래 공간에서 뉴턴법을 확장합니다. 3절에서 유도합니다. 실제 솔버는 대부분 이 방법을 씁니다.

## 3. feasible start 뉴턴법

### 뉴턴 단계

현재 점 $x$ 가 가능점($Ax = b$)이라고 둡니다. 9장처럼 2차 근사를 최소화하되, 이동 후에도 제약을 만족하도록 $A\,\Delta x = 0$ 을 요구합니다.

$$
\begin{aligned}
\text{minimize} \quad & \hat{f}(x + v) = f(x) + \nabla f(x)^\top v + \tfrac{1}{2} v^\top \nabla^2 f(x) v \\
\text{subject to} \quad & A(x + v) = b
\end{aligned}
$$

이것은 1절의 등식 제약 이차 문제입니다. 최적 조건을 쓰면 뉴턴 단계 $\Delta x_{\text{nt}}$ 를 정의하는 KKT 시스템이 나옵니다.

$$
\begin{bmatrix} \nabla^2 f(x) & A^\top \\ A & 0 \end{bmatrix}
\begin{bmatrix} \Delta x_{\text{nt}} \\ w \end{bmatrix}
=
\begin{bmatrix} -\nabla f(x) \\ 0 \end{bmatrix}
$$

$w$ 는 이차 근사 문제의 쌍대 변수이고, $\nu^\star$ 의 추정값이 됩니다. 제약이 없으면($p = 0$) 이 식은 9장의 $\nabla^2 f \,\Delta x = -\nabla f$ 로 돌아갑니다.

**최적 조건의 선형화**로도 같은 식을 얻습니다. $x + \Delta x$ 와 $w$ 를 최적 조건에 대입하고 $\nabla f(x + \Delta x) \approx \nabla f(x) + \nabla^2 f(x) \Delta x$ 로 근사하면 다음과 같습니다.

$$
A(x + \Delta x) = b, \qquad \nabla f(x) + \nabla^2 f(x) \Delta x + A^\top w = 0
$$

$Ax = b$ 이므로 첫 식은 $A \Delta x = 0$ 입니다. 두 식을 모으면 위의 KKT 시스템입니다.

??? note "수식 배경과 전개: 2차 근사와 최적 조건 선형화에서 등식 제약 뉴턴 단계 유도"

    **기호와 배경**

    일반 비선형 함수 $f(x)$ 를 한 번에 최소화하기 어려우므로, 현재 위치에서 함수를 2차 그릇으로 근사하거나 비선형 KKT 조건을 접선으로 선형화해 선형 방정식 한 번으로 다음 이동 방향을 구합니다.

    - $\nabla f(x)$ (그래디언트): 각 변수 $x_1, \dots, x_n$ 에 대한 1차 편미분을 모은 길이 $n$ 의 열벡터로, 함수가 가장 가파르게 올라가는 방향입니다.
    - $\nabla^2 f(x)$ (헤시안 행렬): $f$ 의 2차 편미분을 모은 $n \times n$ 대칭 행렬로, 현재 점 주변의 곡률(휘어진 정도)을 나타냅니다.
    - $\Delta x_{\text{nt}}$ (뉴턴 단계): 현재 점 $x$ 에서 한 번에 이동하려는 크기 $n$ 의 변위 벡터입니다.
    - $w \in \mathbf{R}^p$: 이동 후의 최적 쌍대 변수 $\nu^\star$ 를 근사하는 크기 $p$ 의 보조 벡터입니다.

    **단계별 전개**

    첫 번째 접근은 2차 테일러 근사의 최소화입니다. 현재 가능점 $x$ ($Ax = b$) 에서 변위 $v$ 만큼 움직였을 때의 함수값을 2차까지 전개합니다.

    $$
    \hat{f}(x + v) = f(x) + \nabla f(x)^\top v + \frac{1}{2} v^\top \nabla^2 f(x) v
    $$

    이는 1절의 이차 문제에서 $P = \nabla^2 f(x)$, $q = \nabla f(x)$ 로 둔 형태입니다. 이동 후에도 등식 제약을 만족해야 하므로 $A(x + v) = b$ 를 요구하며, $Ax = b$ 를 빼면 제약 조건은 $Av = 0$ 으로 단순해집니다. 따라서 1절의 KKT 행렬 공식에 $P = \nabla^2 f(x)$, $q = \nabla f(x)$, 우변 제약 항 $0$ 을 대입하면 해 $(v, w) = (\Delta x_{\text{nt}}, w)$ 의 방정식을 얻습니다.

    $$
    \begin{bmatrix} \nabla^2 f(x) & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} \Delta x_{\text{nt}} \\ w \end{bmatrix} = \begin{bmatrix} -\nabla f(x) \\ 0 \end{bmatrix}
    $$

    두 번째 접근은 원래 문제의 KKT 최적 조건을 직접 선형화하는 것입니다. 최적 조건 $Ax^\star = b$ 와 $\nabla f(x^\star) + A^\top \nu^\star = 0$ 에 $(x + \Delta x, w)$ 를 대입하고, 비선형 항 $\nabla f(x + \Delta x)$ 를 1차 테일러 근사 $\nabla f(x) + \nabla^2 f(x)\Delta x$ 로 바꿉니다.

    $$
    A(x + \Delta x) = b, \qquad \nabla f(x) + \nabla^2 f(x)\Delta x + A^\top w = 0
    $$

    첫 식에서 $Ax = b$ 를 소거하면 $A\Delta x = 0$ 이 되고, 둘째 식에서 $\nabla f(x)$ 를 우변으로 넘기면 $\nabla^2 f(x)\Delta x + A^\top w = -\nabla f(x)$ 가 되어 위의 KKT 시스템과 정확히 같은 식을 얻습니다.

    한 줄 직관: **곡면을 2차 그릇으로 근사해 제약 평면 위에서 바닥을 찾는 것과, 비선형 KKT 방정식을 1차로 선형화해 0이 되는 점을 찾는 것은 수학적으로 완전히 같은 KKT 시스템을 줍니다.**

    - **관련 기초 문서**: [9. 제약 없는 최소화](09-unconstrained.md), [5. 쌍대성](05-duality.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

### Newton decrement

9장과 같은 식으로 정의합니다.

$$
\lambda(x) = \left(\Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}}\right)^{1/2}
$$

성질도 그대로 유지됩니다. $f(x) - \inf\{\hat{f}(x + v) \mid A(x+v) = b\} = \lambda(x)^2/2$ 이고,
방향 미분은 $\frac{d}{dt} f(x + t\Delta x_{\text{nt}}) \big|_{t=0} = -\lambda(x)^2$ 입니다.
단, $\lambda(x)^2 = \nabla f(x)^\top \nabla^2 f(x)^{-1} \nabla f(x)$ 라는 식은 더 이상 성립하지 않습니다. 그래디언트 전체가 아니라 가능 방향 성분만 의미가 있기 때문입니다.

### 알고리즘

1. 가능점 $x \in \operatorname{dom} f$, $Ax = b$ 에서 시작합니다.
2. KKT 시스템을 풀어 $\Delta x_{\text{nt}}$ 와 $\lambda(x)^2$ 를 계산합니다.
3. $\lambda(x)^2 / 2 \le \epsilon$ 이면 멈춥니다.
4. backtracking line search로 $t$ 를 고르고 $x := x + t \Delta x_{\text{nt}}$ 로 갱신한 뒤 2단계로 돌아갑니다.

$A \Delta x_{\text{nt}} = 0$ 이므로 모든 반복점이 가능점으로 남습니다. 이런 방법을 **가능 하강법**(feasible descent method)이라고 합니다.

### 제거와의 관계

축소 문제 $\tilde{f}(z) = f(Fz + \hat{x})$ 에 9장의 뉴턴법을 쓴 결과를 생각합니다. 축소 문제의 뉴턴 단계 $\Delta z_{\text{nt}}$ 와
원래 공간의 뉴턴 단계는 $\Delta x_{\text{nt}} = F \Delta z_{\text{nt}}$ 로 정확히 대응합니다. Newton decrement도 같습니다.
**두 방법은 같은 반복점을 만듭니다.** 따라서 9장의 수렴 분석(감쇠 단계 후 이차 수렴, self-concordant일 때 문제와 무관한 반복 횟수 한계)이 그대로 적용됩니다.
차이는 계산 비용뿐이고, 원래 공간에서 풀면 $\nabla^2 f$ 의 희소 구조를 살릴 수 있습니다.

### 비교: 아핀 공간 위의 경사 하강법

헤시안 대신 단위 행렬을 넣으면($\nabla^2 f \to I$) KKT 시스템의 해는 그래디언트를 $\mathcal{N}(A)$ 로 사영한 방향입니다.

$$
\Delta x = -\left(I - A^\top (AA^\top)^{-1} A\right) \nabla f(x)
$$

이것이 **사영 경사 하강법**의 방향입니다. 9장과 같은 이유로 조건수에 비례하는 반복 횟수가 필요합니다.

??? note "수식 배경과 전개: Newton decrement 성질과 사영 경사 하강법 방향 유도"

    **기호와 배경**

    알고리즘이 멈추는 기준인 $\lambda(x)$ 가 왜 2차 근사 감소량과 직결되는지 확인하고, 곡률 정보($\nabla^2 f$)를 뺐을 때 왜 단순한 사영 경사 하강법이 나오는지 유도합니다.

    - $\lambda(x)$ (Newton decrement): 헤시안 행렬이 재는 거리(내적)를 기준으로 뉴턴 단계 $\Delta x_{\text{nt}}$ 의 길이를 잰 값입니다.
    - $\inf S$: 집합 $S$ 에서 가장 작은 경계값(하한, infimum)으로, 여기서는 제약 평면 위에서 2차 근사식 $\hat{f}$ 가 갖는 최솟값을 뜻합니다.
    - $\frac{d}{dt} f(x + t\Delta x_{\text{nt}})\big|_{t=0}$: 점 $x$ 에서 $\Delta x_{\text{nt}}$ 방향으로 보폭 $t$ 만큼 움직일 때 $t = 0$ 에서의 순간 변화율(방향 미분)입니다.
    - $I$: 대각 성분이 모두 $1$ 이고 나머지가 $0$ 인 $n \times n$ 단위 행렬입니다.

    **단계별 전개**

    먼저 KKT 시스템의 첫째 줄 $\nabla^2 f(x)\Delta x_{\text{nt}} + A^\top w = -\nabla f(x)$ 왼쪽에 $\Delta x_{\text{nt}}^\top$ 를 곱해 보겠습니다.

    $$
    \Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} + \Delta x_{\text{nt}}^\top A^\top w = -\Delta x_{\text{nt}}^\top \nabla f(x)
    $$

    둘째 줄에 의해 $A\Delta x_{\text{nt}} = 0$ 이므로 $\Delta x_{\text{nt}}^\top A^\top = (A\Delta x_{\text{nt}})^\top = 0$ 이 되어 가운데 항이 사라집니다. 따라서 방향 미분과 $\lambda(x)$ 의 관계가 바로 나옵니다.

    $$
    \frac{d}{dt} f(x + t\Delta x_{\text{nt}})\Big|_{t=0} = \nabla f(x)^\top \Delta x_{\text{nt}} = -\Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} = -\lambda(x)^2
    $$

    이 식을 2차 근사식의 최솟값 $\hat{f}(x + \Delta x_{\text{nt}})$ 에 대입하면 현재 점 $f(x)$ 와의 차이(감소량)를 얻을 수 있습니다.

    $$
    f(x) - \hat{f}(x + \Delta x_{\text{nt}}) = -\nabla f(x)^\top \Delta x_{\text{nt}} - \frac{1}{2}\Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} = \lambda(x)^2 - \frac{1}{2}\lambda(x)^2 = \frac{1}{2}\lambda(x)^2
    $$

    따라서 $\lambda(x)^2/2 \le \epsilon$ 이면 2차 근사상 더 줄일 수 있는 여지가 $\epsilon$ 이하라는 뜻이므로 알고리즘을 종료합니다.

    이제 KKT 시스템에서 헤시안 $\nabla^2 f(x)$ 대신 단위 행렬 $I$ 를 넣어 보겠습니다.

    $$
    I \Delta x + A^\top w = -\nabla f(x), \qquad A \Delta x = 0
    $$

    첫째 식에서 $\Delta x = -\nabla f(x) - A^\top w$ 로 정리한 뒤 둘째 식 $A\Delta x = 0$ 에 대입해 $w$ 에 대해 풉니다.

    $$
    A\big(-\nabla f(x) - A^\top w\big) = 0 \implies -A\nabla f(x) - (AA^\top)w = 0 \implies w = -(AA^\top)^{-1} A\nabla f(x)
    $$

    여기서 $\operatorname{rank} A = p$ 이므로 $AA^\top$ 는 가역입니다. 구한 $w$ 를 다시 $\Delta x$ 식에 대입하면 사영 경사 방향이 완성됩니다.

    $$
    \Delta x = -\nabla f(x) + A^\top (AA^\top)^{-1} A\nabla f(x) = -\left(I - A^\top (AA^\top)^{-1} A\right)\nabla f(x)
    $$

    한 줄 직관: **$\lambda(x)^2 / 2$ 는 2차 그릇 모델에서 현재 위치와 바닥 사이의 높이 차이이고, 곡률($\nabla^2 f$)을 단위 행렬로 치환하면 그래디언트에서 제약 평면과 수직인 성분만 빼 버린 사영 경사 방향이 됩니다.**

    - **관련 기초 문서**: [9. 제약 없는 최소화](09-unconstrained.md), [선형대수](../linear-algebra/index.md)

<figure markdown>
![등식 제약 아래의 뉴턴법](images/10-newton-2d.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 등식 제약 아래의 뉴턴법</span>

두 뉴턴법 모두 제약 없는 최소점(+)이 아니라 직선 위의 최소점(★)으로 수렴합니다.
</figcaption>
</figure>

## 4. infeasible start 뉴턴법

### 왜 필요한가

3절의 방법은 $Ax = b$ 와 $x \in \operatorname{dom} f$ 를 함께 만족하는 시작점이 필요합니다.
$Ax = b$ 의 해는 쉽게 구하지만, $\operatorname{dom} f$ 조건(예: $x \succ 0$)까지 만족하는 점을 찾는 것은 그 자체로 하나의 문제입니다.
infeasible start 뉴턴법은 $x \in \operatorname{dom} f$ 만 요구합니다.

### 뉴턴 단계

$x$ 가 $Ax = b$ 를 만족하지 않을 때, 3절의 선형화를 그대로 반복합니다. 이번에는 $Ax - b \ne 0$ 이 오른쪽에 남습니다.

$$
\begin{bmatrix} \nabla^2 f(x) & A^\top \\ A & 0 \end{bmatrix}
\begin{bmatrix} \Delta x_{\text{nt}} \\ w \end{bmatrix}
=
-\begin{bmatrix} \nabla f(x) \\ Ax - b \end{bmatrix}
$$

$x$ 가 가능점이면 3절의 뉴턴 단계와 같습니다.

### 원시-쌍대 해석

최적 조건을 잔차 함수 $r(x, \nu) = 0$ 으로 씁니다.

$$
r(x, \nu) = \big(r_{\text{dual}}(x, \nu),\; r_{\text{pri}}(x, \nu)\big), \qquad
r_{\text{dual}} = \nabla f(x) + A^\top \nu, \quad r_{\text{pri}} = Ax - b
$$

$y = (x, \nu)$ 로 두고 $r(y + z) \approx r(y) + Dr(y) z = 0$ 을 풀면 원시-쌍대 뉴턴 단계 $\Delta y_{\text{pd}} = (\Delta x_{\text{pd}}, \Delta \nu_{\text{pd}})$ 를 얻습니다.

$$
\begin{bmatrix} \nabla^2 f(x) & A^\top \\ A & 0 \end{bmatrix}
\begin{bmatrix} \Delta x_{\text{pd}} \\ \Delta \nu_{\text{pd}} \end{bmatrix}
=
-\begin{bmatrix} \nabla f(x) + A^\top \nu \\ Ax - b \end{bmatrix}
$$

위 식과 비교하면 $\Delta x_{\text{pd}} = \Delta x_{\text{nt}}$, $\nu + \Delta \nu_{\text{pd}} = w$ 입니다. **infeasible start 뉴턴 단계는 원시 변수와 쌍대 변수를 함께 갱신하는 뉴턴법입니다.**

### 잔차 노름이 줄어듭니다

비가능점에서 $\Delta x_{\text{nt}}$ 는 $f$ 의 하강 방향이 아닐 수 있습니다. 방향 미분이 다음과 같기 때문입니다.

$$
\nabla f(x)^\top \Delta x_{\text{nt}} = -\Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} + (Ax - b)^\top w
$$

둘째 항의 부호는 정해져 있지 않습니다. 대신 잔차 노름은 항상 줄어듭니다.

$$
\frac{d}{dt} \lVert r(y + t\Delta y_{\text{pd}}) \rVert_2 \Big|_{t=0} = -\lVert r(y) \rVert_2
$$

따라서 선 탐색 기준을 $f$ 가 아니라 $\lVert r \rVert_2$ 로 바꿉니다.

1. $x \in \operatorname{dom} f$ 와 임의의 $\nu$ 에서 시작합니다.
2. $\Delta x_{\text{nt}}$, $\Delta \nu_{\text{nt}}$ 를 계산합니다.
3. $t := 1$ 에서 시작해 $\lVert r(x + t\Delta x, \nu + t\Delta \nu) \rVert_2 > (1 - \alpha t) \lVert r(x, \nu) \rVert_2$ 이면 $t := \beta t$ 로 줄입니다.
4. $x := x + t\Delta x_{\text{nt}}$, $\nu := \nu + t\Delta \nu_{\text{nt}}$ 로 갱신합니다.
5. $Ax = b$ 이고 $\lVert r \rVert_2 \le \epsilon$ 이면 멈추고, 아니면 2단계로 돌아갑니다.

선 탐색은 $x + t\Delta x \in \operatorname{dom} f$ 가 되도록 먼저 $t$ 를 줄여야 합니다.

### 원시 잔차는 한 번에 사라집니다

KKT 시스템의 둘째 행 $A \Delta x_{\text{nt}} = -(Ax - b)$ 에서 다음을 얻습니다.

$$
r_{\text{pri}}(x + t\Delta x_{\text{nt}}) = A(x + t\Delta x_{\text{nt}}) - b = (1 - t)\, r_{\text{pri}}(x)
$$

원시 잔차는 매 반복 $(1 - t)$ 배가 됩니다. **보폭 $t = 1$ 을 한 번이라도 받으면 그 뒤로 모든 반복점이 가능점입니다.**
그 시점부터 이 방법은 3절의 feasible start 뉴턴법과 같아집니다. 위 그림의 빨간 궤적이 이 성질을 보여 줍니다.

??? note "수식 배경과 전개: 잔차 노름의 감소율($-\lVert r(y) \rVert_2$)과 보폭 $t=1$ 의 원시 가능성 성질"

    **기호와 배경**

    시작점이 $Ax = b$ 를 만족하지 않을 때는 $f(x)$ 값 자체가 오히려 증가할 수 있습니다. 따라서 $f(x)$ 대신 KKT 잔차 벡터의 길이 $\lVert r \rVert_2$ 가 항상 감소함을 보장해야 선 탐색 기준으로 쓸 수 있습니다.

    - $y = (x, \nu)$: 원시 변수 $x$ 와 쌍대 변수 $\nu$ 를 하나로 묶은 $n + p$ 차원 벡터입니다.
    - $r(y) = (r_{\text{dual}}, r_{\text{pri}})$: KKT 최적 조건이 얼마나 어긋나 있는지를 재는 잔차 벡터로, $r(y) = 0$ 이면 최적점입니다.
    - $Dr(y)$ (야코비안 행렬): 벡터 함수 $r(y)$ 의 모든 성분을 변수 $y$ 의 각 성분으로 1차 편미분해 모은 $(n+p) \times (n+p)$ 행렬입니다.
    - $\lVert r \rVert_2 = \sqrt{r^\top r}$ (유클리드 노름 또는 $\ell_2$ 노름): 벡터의 크기(원점으로부터의 직선 거리)입니다.

    **단계별 전개**

    비선형 방정식 $r(y) = 0$ 의 원시-쌍대 뉴턴 단계 $\Delta y_{\text{pd}}$ 는 야코비안 선형 방정식 $r(y) + Dr(y)\Delta y_{\text{pd}} = 0$, 즉 $Dr(y)\Delta y_{\text{pd}} = -r(y)$ 로 정의됩니다. 이제 보폭 $t$ 에 따른 잔차 노름 제곱 $h(t) = \lVert r(y + t\Delta y_{\text{pd}}) \rVert_2^2 = r(y + t\Delta y_{\text{pd}})^\top r(y + t\Delta y_{\text{pd}})$ 를 $t$ 에 대해 미분해 봅시다.

    $$
    h'(0) = \frac{d}{dt} \lVert r(y + t\Delta y_{\text{pd}}) \rVert_2^2 \Big|_{t=0} = 2\, r(y)^\top \left( Dr(y)\Delta y_{\text{pd}} \right) = 2\, r(y)^\top (-r(y)) = -2\lVert r(y) \rVert_2^2
    $$

    제곱이 아닌 노름 자체 $\lVert r(y + t\Delta y_{\text{pd}}) \rVert_2 = \sqrt{h(t)}$ 의 미분은 연쇄 법칙에 의해 $\frac{h'(0)}{2\sqrt{h(0)}}$ 입니다($r(y) \ne 0$ 가정). 위 결과를 대입하면 다음을 얻습니다.

    $$
    \frac{d}{dt} \lVert r(y + t\Delta y_{\text{pd}}) \rVert_2 \Big|_{t=0} = \frac{-2\lVert r(y) \rVert_2^2}{2\lVert r(y) \rVert_2} = -\lVert r(y) \rVert_2 < 0
    $$

    즉 $\Delta y_{\text{pd}}$ 는 언제나 잔차 노름 $\lVert r \rVert_2$ 를 줄이는 하강 방향입니다. 다음으로 원시 잔차의 변화를 확인합니다. KKT 시스템의 둘째 행에서 $A\Delta x_{\text{nt}} = -(Ax - b) = -r_{\text{pri}}(x)$ 이므로, 새 점 $x + t\Delta x_{\text{nt}}$ 의 원시 잔차를 직접 전개합니다.

    $$
    r_{\text{pri}}(x + t\Delta x_{\text{nt}}) = A(x + t\Delta x_{\text{nt}}) - b = (Ax - b) + t(A\Delta x_{\text{nt}}) = r_{\text{pri}}(x) - t\, r_{\text{pri}}(x) = (1 - t)\, r_{\text{pri}}(x)
    $$

    등식 제약 $Ax = b$ 가 선형이기 때문에 테일러 근사 오차가 전혀 없으며, $t = 1$ 을 한 번이라도 택하면 $1 - t = 0$ 이 되어 원시 잔차가 정확히 $0$ 으로 사라집니다. 그 뒤로는 $A\Delta x_{\text{nt}} = 0$ 이 되므로 모든 반복점이 계속 가능점으로 남습니다.

    한 줄 직관: **원시-쌍대 뉴턴 방향은 KKT 오차의 크기를 현재 오차 크기와 같은 속도로 줄여 주며, 선형 제약 덕분에 보폭 $t=1$ 을 한 번만 밟아도 등식 제약 위반이 즉시 0이 됩니다.**

    - **관련 기초 문서**: [9. 제약 없는 최소화](09-unconstrained.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [수치해석과 컴퓨터 산술](../numerical-analysis/index.md)

## 5. 예제: analytic center

$$
\begin{aligned}
\text{minimize} \quad & f(x) = -\sum_{i=1}^n \log x_i \\
\text{subject to} \quad & Ax = b
\end{aligned}
$$

정의역이 $x \succ 0$ 입니다. 이 문제의 해를 다면체 $\{x \mid Ax = b, x \succeq 0\}$ 의 **analytic center**라고 합니다.
11장의 barrier method가 매 단계 푸는 문제가 이 형태입니다. 헤시안은 대각 행렬 $\nabla^2 f(x) = \operatorname{diag}(1/x_1^2, \dots, 1/x_n^2)$ 입니다.

세 방법을 모두 쓸 수 있습니다.

| 방법 | 시작점 조건 | 매 반복 푸는 시스템 |
| --- | --- | --- |
| feasible start 뉴턴법 | $Ax^{(0)} = b$, $x^{(0)} \succ 0$ | KKT 시스템($n + p$ 차원) |
| infeasible start 뉴턴법 | $x^{(0)} \succ 0$ | KKT 시스템($n + p$ 차원) |
| 쌍대 뉴턴법 | $A^\top \nu^{(0)} \succ 0$ | $p \times p$ 시스템 |

쌍대 문제는 $\max_\nu\; -b^\top \nu + n + \sum_i \log (A^\top \nu)_i$ 이고, 원시 해는 $x_i = 1/(A^\top \nu)_i$ 로 복원합니다.

$n = 100$, $p = 50$ 인 무작위 문제를 풀었습니다. feasible start는 가능점 $\hat{x}$ 에서, infeasible start는 $x^{(0)} = \mathbf{1}$ 에서 출발했습니다.
두 방법 모두 6회 이내에 기계 정밀도에 도달합니다. infeasible start 뉴턴법은 첫 반복부터 보폭 1을 받았으므로
첫 반복 뒤 원시 잔차가 0이 되었습니다. 잔차 노름은 $49.4 \to 1.7 \to 0.18 \to 5.1 \times 10^{-3} \to 8.8 \times 10^{-6} \to 3.5 \times 10^{-11}$ 로 줄었습니다.

<figure markdown>
![analytic center 문제의 수렴](images/10-analytic-centering.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> analytic center 문제의 수렴</span>

두 방법 모두 처음 몇 번은 완만하다가, 이차 수렴 단계에 들어서면 아래로 꺾입니다.
</figcaption>
</figure>

## 6. 구현: KKT 시스템 풀기

매 반복의 비용은 다음 형태의 시스템을 푸는 데 듭니다($H = \nabla^2 f(x)$).

$$
\begin{bmatrix} H & A^\top \\ A & 0 \end{bmatrix}
\begin{bmatrix} v \\ w \end{bmatrix}
= -\begin{bmatrix} g \\ h \end{bmatrix}
$$

KKT 행렬은 대칭이지만 양의 정부호가 아닙니다. 따라서 촐레스키 분해를 바로 쓸 수 없습니다. 세 가지 방법이 있습니다.

| 방법 | 내용 | 적합한 경우 |
| --- | --- | --- |
| $LDL^\top$ 분해 | 대칭 부정부호 행렬용 분해 | 일반적인 밀집·희소 문제 |
| block elimination | 아래 식처럼 $v$ 를 먼저 소거 | $H$ 를 싸게 풀 수 있을 때(대각, 띠) |
| 제거 | $F^\top H F$ 시스템을 풂 | $F$ 가 단순하고 $n - p$ 가 작을 때 |

**block elimination.** 첫 행에서 $v = -H^{-1}(g + A^\top w)$ 를 얻고, 둘째 행 $Av = -h$ 에 대입합니다.

$$
\left(A H^{-1} A^\top\right) w = h - A H^{-1} g, \qquad v = -H^{-1}(g + A^\top w)
$$

$S = -AH^{-1}A^\top$ 를 $H$ 의 **Schur complement**라고 합니다. $H$ 가 양의 정부호이고 $A$ 가 행 최대 랭크이면
$AH^{-1}A^\top$ 는 양의 정부호입니다. 따라서 촐레스키 분해로 풉니다. analytic center 문제는 $H$ 가 대각이므로
$H^{-1}$ 계산이 $O(n)$ 이고, 전체 비용은 $AH^{-1}A^\top$ 를 만드는 $O(p^2 n)$ 과 분해하는 $O(p^3)$ 입니다.
위 예제의 그림도 이 방법으로 계산했습니다.

??? note "수식 배경과 전개: Block elimination 과 Schur complement 양의 정부호성 증명"

    **기호와 배경**

    KKT 행렬 전체는 양의 정부호가 아니어서 가장 빠르고 안정적인 촐레스키 분해를 바로 쓸 수 없습니다. 변수 $v$ 를 먼저 치환해 소거하면 크기가 작은 $p \times p$ 양의 정부호 시스템을 얻을 수 있습니다.

    - $H = \nabla^2 f(x) \in \mathbf{R}^{n \times n}$: 현재 점의 헤시안 행렬이며, 여기서는 $H \succ 0$ (양의 정부호)라고 가정합니다.
    - $H^{-1}$ (역행렬): $H H^{-1} = I$ 를 만족하는 행렬입니다. $H$ 가 대각 행렬이면 각 대각 원소의 역수만 취하면 되므로 $O(n)$ 에 구합니다.
    - $S = -A H^{-1} A^\top$ (Schur complement): 큰 블록 행렬에서 한 블록 변수($v$)를 소거했을 때 남은 블록($w$) 앞에 남는 $p \times p$ 행렬입니다.
    - 촐레스키 분해(Cholesky factorization): 대칭 양의 정부호 행렬 $M$ 을 하삼각 행렬 $L$ 과 그 전치의 곱 $M = L L^\top$ 으로 쪼개어 연립방정식을 푸는 고속 해법입니다.

    **단계별 전개**

    먼저 KKT 행렬이 양의 정부호가 아닌 이유를 확인합시다. 영이 아닌 벡터 $(0, w)$ 로 이차형식을 계산하면 다음과 같이 $0$ 이 나오며(실제로는 양의 고윳값 $n$ 개와 음의 고윳값 $p$ 개를 갖는 부정부호 행렬입니다), 따라서 촐레스키 분해를 적용할 수 없습니다.

    $$
    \begin{bmatrix} 0^\top & w^\top \end{bmatrix} \begin{bmatrix} H & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} 0 \\ w \end{bmatrix} = w^\top (0) = 0
    $$

    이제 KKT 시스템의 두 블록 방정식을 따로 적습니다.

    $$
    H v + A^\top w = -g, \qquad A v = -h
    $$

    $H \succ 0$ 이므로 역행렬 $H^{-1}$ 이 존재합니다. 첫째 식에서 $A^\top w$ 를 우변으로 옮기고 양변 왼쪽에 $H^{-1}$ 을 곱해 $v$ 를 $w$ 의 식으로 표현합니다.

    $$
    H v = -(g + A^\top w) \implies v = -H^{-1}(g + A^\top w)
    $$

    이 식을 둘째 식 $Av = -h$ 에 대입해 괄호를 풀고 정리합니다.

    $$
    A \big(-H^{-1}(g + A^\top w)\big) = -h \implies -A H^{-1} g - (A H^{-1} A^\top) w = -h
    $$

    양변에 $-1$ 을 곱하고 $A H^{-1} g$ 를 우변으로 넘기면 $w$ 에 대한 $p \times p$ 시스템 $(A H^{-1} A^\top) w = h - A H^{-1} g$ 를 얻습니다.

    이제 행렬 $M = A H^{-1} A^\top$ 이 양의 정부호인지 확인합시다. 임의의 $u \in \mathbf{R}^p$ ($u \ne 0$) 에 대해 $u^\top M u$ 를 계산하면 다음과 같습니다.

    $$
    u^\top (A H^{-1} A^\top) u = (A^\top u)^\top H^{-1} (A^\top u)
    $$

    $A$ 가 행 최대 랭크($\operatorname{rank} A = p$)이므로 $A^\top$ 의 열들이 일차 독립이어서 $u \ne 0$ 이면 반드시 $A^\top u \ne 0$ 입니다. 또한 $H \succ 0$ 이면 역행렬 $H^{-1} \succ 0$ 이므로 $0$ 이 아닌 벡터 $A^\top u$ 에 대해 $(A^\top u)^\top H^{-1} (A^\top u) > 0$ 이 성립합니다. 따라서 $A H^{-1} A^\top \succ 0$ 이며 촐레스키 분해를 안전하게 사용할 수 있습니다.

    한 줄 직관: **변수 $v$ 를 먼저 치환해 없애면 부정부호였던 큰 KKT 시스템이 작고 양의 정부호인 $p \times p$ 시스템으로 바뀌어 가장 빠른 촐레스키 분해를 쓸 수 있습니다.**

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [수치해석과 컴퓨터 산술](../numerical-analysis/index.md)

## 핵심 정리

| 개념 | 핵심 내용 |
| --- | --- |
| 최적 조건 | $Ax^\star = b$, $\nabla f(x^\star) + A^\top \nu^\star = 0$ |
| KKT 행렬 | $\begin{bmatrix} H & A^\top \\ A & 0 \end{bmatrix}$, 정칙 $\Leftrightarrow$ $\mathcal{N}(H) \cap \mathcal{N}(A) = \{0\}$ |
| 제약 제거 | $x = Fz + \hat{x}$ 로 제약 없는 문제로 바꿈, 희소 구조를 잃을 수 있음 |
| 쌍대 해법 | $\max\; -b^\top \nu - f^*(-A^\top \nu)$, $p \ll n$ 일 때 유리 |
| feasible start 뉴턴법 | KKT 시스템으로 $\Delta x_{\text{nt}}$ 계산, 제거한 문제의 뉴턴법과 같은 반복점 |
| infeasible start 뉴턴법 | 원시-쌍대 뉴턴법, $\lVert r \rVert_2$ 로 선 탐색, $t = 1$ 한 번이면 가능점 |
| block elimination | $(AH^{-1}A^\top) w = h - AH^{-1}g$, $H$ 가 단순할 때 효율적 |

## 다음 장

[11. 내부점법](11-interior-point.md)은 부등식 제약을 log barrier로 바꿉니다. 그다음 이 장의 뉴턴법을 반복해서 써서 일반 볼록 문제를 풉니다.
