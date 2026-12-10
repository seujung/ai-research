---
title: 2. 선형 미분방정식 계와 고유모드
tags:
  - math
  - differential-equations
---

# 2. 선형 미분방정식 계와 고유모드

[1장](01-first-order-ode.md)에서는 스칼라 변수 하나의 시간 변화 $x'(t) = a x(t)$ 를 풀었습니다. 하지만 용수철로 연결된 여러 물체, 전기 회로의 전류와 전압, 화학 반응 네트워크, 그리고 딥러닝 상태 공간 모델(SSM)의 다차원 은닉 상태는 여러 변수가 서로 얽혀 동시에 변합니다.

이처럼 상태 벡터 $\mathbf{x}(t) \in \mathbb{R}^n$ 의 변화율이 자기 자신의 선형 결합으로 주어지는 **상수 계수 선형 연립 미분방정식 계(linear system of ODEs)** $\mathbf{x}'(t) = A\mathbf{x}(t)$ 는 행렬 $A$ 의 **고윳값(eigenvalue)** 과 **고유벡터(eigenvector)** 라는 좌표축을 잡으면 서로 독립인 $n$ 개의 1계 스칼라 방정식으로 깨끗하게 풀립니다. 이번 장에서는 연립 계의 구조와 고윳값 해법, 대각화를 통한 모드 분리, 그리고 2차원 위상 평면(phase plane)에서의 기하학적 해석을 다룹니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers* — Chapter 3: Systems of ODEs (공식 무료 PDF 및 웹북: <https://www.jirka.org/diffyqs/>)

---

## 1. 연립 선형 미분방정식과 상태 공간 표현

### 1.1 동차 계와 비동차 계의 정의

시간 $t \in \mathbb{R}$ 에 따라 변하는 $n$ 차원 상태 벡터 $\mathbf{x}(t) = \begin{pmatrix} x_1(t) \\ \vdots \\ x_n(t) \end{pmatrix} \in \mathbb{R}^n$ 에 대해, 1계 선형 상미분방정식 계는 행렬 형태로 다음과 같이 씁니다.

$$
\mathbf{x}'(t) = A(t)\mathbf{x}(t) + \mathbf{f}(t)
$$

여기서 $A(t) \in \mathbb{R}^{n \times n}$ 은 계수 행렬이고 $\mathbf{f}(t) \in \mathbb{R}^n$ 은 외부 입력(forcing term)입니다. 특히 다음 두 조건이 핵심적입니다.

- **동차 계(homogeneous system)**: $\mathbf{f}(t) \equiv \mathbf{0}$ 인 경우로, $\mathbf{x}'(t) = A(t)\mathbf{x}(t)$ 를 뜻합니다.
- **자율·상수 계수 계(LTI, linear time-invariant system)**: $A(t) \equiv A$ 가 시간에 무관한 상수 행렬인 경우로, 동차 계는 다음과 같이 간결하게 적습니다.

$$
\frac{d\mathbf{x}}{dt} = A\mathbf{x}, \qquad \mathbf{x}(0) = \mathbf{x}_0
$$

### 1.2 고계 스칼라 방정식의 1계 계 변환

하나의 변수 $y(t)$ 에 대한 $n$ 계 선형 상미분방정식도 새로운 상태 변수를 도입하면 항상 1계 연립 계로 바꿀 수 있습니다. 예를 들어, 상수 계수 $n$ 계 동차 방정식

$$
y^{(n)} + a_{n-1} y^{(n-1)} + \cdots + a_1 y' + a_0 y = 0
$$

에서 $x_1 = y,\, x_2 = y',\, \dots,\, x_n = y^{(n-1)}$ 로 상태 벡터 $\mathbf{x}(t)$ 를 정의하면 $x_k' = x_{k+1}$ ($1 \le k \le n-1$) 이고 $x_n' = -a_0 x_1 - a_1 x_2 - \cdots - a_{n-1} x_n$ 이므로 다음과 같은 **동반 행렬(companion matrix)** 계를 얻습니다.

$$
\mathbf{x}'(t) = \begin{pmatrix}
0 & 1 & 0 & \cdots & 0 \\
0 & 0 & 1 & \cdots & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
0 & 0 & 0 & \cdots & 1 \\
-a_0 & -a_1 & -a_2 & \cdots & -a_{n-1}
\end{pmatrix} \mathbf{x}(t)
$$

즉, 고계 미분방정식 이론과 1계 행렬 미분방정식 계는 표현 방식만 다를 뿐 본질적으로 같은 대상입니다.

### 1.3 중첩 원리와 기본 해 행렬

동차 계 $\mathbf{x}' = A\mathbf{x}$ 의 해집합은 벡터 공간을 이룹니다(**중첩 원리, superposition principle**). $\mathbf{x}_1(t), \dots, \mathbf{x}_n(t)$ 가 동차 계의 해이고 임의의 상수 $c_1, \dots, c_n$ 이 주어지면 선형 결합

$$
\mathbf{x}(t) = c_1 \mathbf{x}_1(t) + c_2 \mathbf{x}_2(t) + \cdots + c_n \mathbf{x}_n(t) = \Psi(t)\mathbf{c}
$$

도 항상 해가 됩니다. 여기서 각 해 벡터를 열로 나열한 행렬 $\Psi(t) = \begin{bmatrix} \mathbf{x}_1(t) & \cdots & \mathbf{x}_n(t) \end{bmatrix} \in \mathbb{R}^{n \times n}$ 의 행렬식(브론스키안, Wronskian) $W(t) = \det \Psi(t)$ 가 어떤 한 시점(예: $t = 0$)에서 $0$ 이 아니면, 이 $n$ 개의 해는 모든 $t$ 에서 선형 독립이며 $\Psi(t)$ 를 **기본 해 행렬(fundamental matrix)** 이라 부릅니다. 이때 $\mathbf{x}(0) = \mathbf{x}_0$ 인 초기값 문제의 유일한 해는 $\mathbf{c} = \Psi(0)^{-1}\mathbf{x}_0$ 으로 결정됩니다.

---

## 2. 고윳값·고유벡터를 이용한 일반해 (고유모드)

상수 행렬 $A \in \mathbb{R}^{n \times n}$ 에 대해 동차 계 $\mathbf{x}' = A\mathbf{x}$ 를 푸는 가장 직접적인 방법은 1계 스칼라 해 $e^{\lambda t}$ 를 벡터로 확장한 가설 해 $\mathbf{x}(t) = e^{\lambda t}\mathbf{v}$ 를 대입하는 것입니다.

### 2.1 서로 다른 실수 고윳값

행렬 $A$ 가 $n$ 개의 서로 다른 실수 고윳값 $\lambda_1, \dots, \lambda_n$ 과 이에 대응하는 선형 독립인 고유벡터 $\mathbf{v}_1, \dots, \mathbf{v}_n \in \mathbb{R}^n$ 을 갖는다면, 일반해는 $n$ 개의 **고유모드(eigenmode)** $e^{\lambda_i t}\mathbf{v}_i$ 의 선형 결합으로 주어집니다.

$$
\mathbf{x}(t) = \sum_{i=1}^{n} c_i\, e^{\lambda_i t}\,\mathbf{v}_i
$$

각 고유모드 $e^{\lambda_i t}\mathbf{v}_i$ 는 시간이 흘러도 **방향 $\mathbf{v}_i$ 는 바뀌지 않고 크기만 $e^{\lambda_i t}$ 배로 신축**되는 가장 단순한 불변 궤적입니다.

??? note "수식 배경과 전개: 지수 가설 해에서 고유모드 분해까지"

    스칼라 1계 방정식 $x' = ax$ 의 해가 $e^{at}$ 였다는 점에 착안하여, $\mathbf{x}' = A\mathbf{x}$ 에도 방향은 상수 벡터 $\mathbf{v} \neq \mathbf{0}$ 로 고정되고 시간에 따른 크기만 지수 함수 $e^{\lambda t}$ 로 변하는 해를 가정해 봅시다.

    $$
    \mathbf{x}(t) = e^{\lambda t}\mathbf{v}
    $$

    여기서 $\lambda \in \mathbb{C}$ 는 아직 결정되지 않은 스칼라(성장·감쇠율)이고, $\mathbf{v} \in \mathbb{C}^n$ 은 $0$ 이 아닌 상수 벡터입니다.

    **1단계: 미분방정식에 대입하기**

    좌변을 시간 $t$ 에 대해 미분하고, 우변에 $A$ 를 곱합니다. $A$ 와 $\mathbf{v}$ 는 $t$ 에 무관하고 $e^{\lambda t}$ 는 스칼라이므로 행렬 곱셈과 자리를 바꿀 수 있습니다.

    $$
    \frac{d}{dt}\big(e^{\lambda t}\mathbf{v}\big) = \lambda e^{\lambda t}\mathbf{v}, \qquad A\big(e^{\lambda t}\mathbf{v}\big) = e^{\lambda t}A\mathbf{v}
    $$

    따라서 $\mathbf{x}' = A\mathbf{x}$ 가 성립하려면 다음 등식이 모든 $t$ 에서 만족되어야 합니다.

    $$
    \lambda e^{\lambda t}\mathbf{v} = e^{\lambda t}A\mathbf{v}
    $$

    **2단계: 고유값 방정식과 특성다항식 도출**

    모든 실수 $t$ 에 대해 $e^{\lambda t} \neq 0$ 이므로 양변을 $e^{\lambda t}$ 로 나눌 수 있습니다.

    $$
    A\mathbf{v} = \lambda \mathbf{v} \qquad \Longleftrightarrow \qquad (A - \lambda I)\mathbf{v} = \mathbf{0}
    $$

    여기서 $I$ 는 $n \times n$ 단위행렬입니다. 자명하지 않은 해 $\mathbf{v} \neq \mathbf{0}$ 이 존재하려면 행렬 $A - \lambda I$ 가 비가역(singular)이어야 하므로, **특성방정식(characteristic equation)** 을 얻습니다.

    $$
    p(\lambda) = \det(A - \lambda I) = 0
    $$

    **3단계: 선형 독립성과 초기 조건 결정**

    [선형대수학](../linear-algebra/index.md)의 정리에 따라, 서로 다른 고윳값 $\lambda_1, \dots, \lambda_n$ 에 대응하는 고유벡터 $\mathbf{v}_1, \dots, \mathbf{v}_n$ 은 항상 선형 독립입니다. 따라서 행렬 $P = \begin{bmatrix} \mathbf{v}_1 & \cdots & \mathbf{v}_n \end{bmatrix}$ 는 가역이며, $t = 0$ 에서 기본 해 행렬 $\Psi(0) = P$ 의 행렬식이 $\det P \neq 0$ 입니다. 임의의 초기 상태 $\mathbf{x}_0$ 에 대해 계수 벡터 $\mathbf{c} = (c_1, \dots, c_n)^\top$ 는 선형 연립방정식

    $$
    \mathbf{x}(0) = \sum_{i=1}^{n} c_i \mathbf{v}_i = P\mathbf{c} = \mathbf{x}_0 \qquad \Longrightarrow \qquad \mathbf{c} = P^{-1}\mathbf{x}_0
    $$

    으로 유일하게 결정됩니다.

### 2.2 켤레 복소수 고윳값과 실수 해 추출

실수 행렬 $A$ 라도 특성방정식 $\det(A - \lambda I) = 0$ 은 켤레 복소수 근 $\lambda = \alpha \pm i\beta$ ($\alpha, \beta \in \mathbb{R},\, \beta \neq 0$) 를 가질 수 있습니다. 복소 고윳값 $\lambda = \alpha + i\beta$ 에 대응하는 복소 고유벡터를 실수부와 허수부로 나누어 $\mathbf{v} = \mathbf{a} + i\mathbf{b}$ ($\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$) 라 하면, 복소 해 $\mathbf{z}(t) = e^{(\alpha + i\beta)t}(\mathbf{a} + i\mathbf{b})$ 의 실수부와 허수부가 각각 독립된 실수 해가 됩니다.

$$
\mathbf{x}_1(t) = e^{\alpha t}\big(\mathbf{a}\cos\beta t - \mathbf{b}\sin\beta t\big), \qquad \mathbf{x}_2(t) = e^{\alpha t}\big(\mathbf{a}\sin\beta t + \mathbf{b}\cos\beta t\big)
$$

따라서 일반해에서 이 켤레 쌍에 해당하는 부분은 $c_1 \mathbf{x}_1(t) + c_2 \mathbf{x}_2(t)$ 가 됩니다. 실수부 $\alpha$ 는 진폭의 지수적 성장($\alpha > 0$) 또는 감쇠($\alpha < 0$)를 결정하고, 허수부 $\beta$ 는 각진동수(회전 속도)를 결정합니다.

??? note "수식 배경과 전개: 오일러 공식을 이용한 복소 고윳값의 실수 해 추출"

    실수 행렬 $A$ 와 실수 상태 벡터 $\mathbf{x}(t)$ 를 다루는 물리·공학 문제에서는 복소수 $i$ 가 남지 않는 실수 해가 필요합니다. 복소 해 하나에서 실수 해 두 개가 왜 동시에 나오는지 전개해 봅시다.

    **1단계: 복소 해의 실수부·허수부 분리**

    복소 함수 $\mathbf{z}(t) = \mathbf{u}(t) + i\mathbf{w}(t)$ ($\mathbf{u}, \mathbf{w} \in \mathbb{R}^n$) 가 미분방정식 $\mathbf{z}'(t) = A\mathbf{z}(t)$ 를 만족한다고 합시다. $A$ 가 실수 행렬이므로 좌우변을 실수부와 허수부로 나누어 적을 수 있습니다.

    $$
    \mathbf{u}'(t) + i\mathbf{w}'(t) = A\mathbf{u}(t) + i A\mathbf{w}(t)
    $$

    복소수의 상등 조건에 의해 실수부끼리, 허수부끼리 각각 같아야 하므로 $\mathbf{u}'(t) = A\mathbf{u}(t)$ 와 $\mathbf{w}'(t) = A\mathbf{w}(t)$ 가 **모두** 성립합니다. 즉, 하나의 복소 고유모드 $\mathbf{z}(t) = e^{\lambda t}\mathbf{v}$ 만 계산해도 실수 해 두 개 $\mathbf{x}_1 = \operatorname{Re}(\mathbf{z})$ 와 $\mathbf{x}_2 = \operatorname{Im}(\mathbf{z})$ 를 한꺼번에 얻으며, 켤레 근 $\overline{\lambda} = \alpha - i\beta$ 를 따로 풀면 부호만 바뀐 같은 두 벡터가 나와 중복됩니다.

    **2단계: 오일러 공식 대입 및 전개**

    $\lambda = \alpha + i\beta$ 와 $\mathbf{v} = \mathbf{a} + i\mathbf{b}$ 에 오일러 공식 $e^{i\beta t} = \cos\beta t + i\sin\beta t$ 를 적용합니다.

    $$
    e^{(\alpha + i\beta)t}(\mathbf{a} + i\mathbf{b}) = e^{\alpha t}(\cos\beta t + i\sin\beta t)(\mathbf{a} + i\mathbf{b})
    $$

    괄호를 전개하여 $i^2 = -1$ 을 적용하고 실수항과 $i$ 항을 모읍니다.

    $$
    \mathbf{z}(t) = e^{\alpha t}\Big[\big(\mathbf{a}\cos\beta t - \mathbf{b}\sin\beta t\big) + i\big(\mathbf{a}\sin\beta t + \mathbf{b}\cos\beta t\big)\Big]
    $$

    따라서 $\mathbf{x}_1(t) = \operatorname{Re}(\mathbf{z}(t)) = e^{\alpha t}(\mathbf{a}\cos\beta t - \mathbf{b}\sin\beta t)$ 와 $\mathbf{x}_2(t) = \operatorname{Im}(\mathbf{z}(t)) = e^{\alpha t}(\mathbf{a}\sin\beta t + \mathbf{b}\cos\beta t)$ 가 실수 일반해의 기저를 이룹니다. ($\mathbf{v} \neq \mathbf{0}$ 이고 $\beta \neq 0$ 인 켤레 고윳값의 경우 $\mathbf{a}, \mathbf{b}$ 는 선형 독립이므로 $\mathbf{x}_1(0) = \mathbf{a}$ 와 $\mathbf{x}_2(0) = \mathbf{b}$ 역시 선형 독립입니다.)

### 2.3 중근 고윳값과 일반화 고유벡터

고윳값 $\lambda$ 가 특성다항식의 $m$ 중근(대수적 중복도 $m \ge 2$)일 때는 두 가지 경우가 나뉩니다.

1. **완전(비결함) 중근**: $(A - \lambda I)\mathbf{v} = \mathbf{0}$ 의 해 공간 차원(기하적 중복도)이 $m$ 과 같으면, 서로 선형 독립인 고유벡터 $\mathbf{v}_1, \dots, \mathbf{v}_m$ 을 찾을 수 있으므로 여전히 $e^{\lambda t}\mathbf{v}_1, \dots, e^{\lambda t}\mathbf{v}_m$ 을 쓰면 됩니다.
2. **결함 행렬(defective matrix)**: 고유벡터가 $m$ 개보다 적다면(예: $2 \times 2$ 행렬에서 중복 고윳값 $\lambda$ 에 고유벡터 $\mathbf{v}$ 가 하나뿐인 경우), **일반화 고유벡터(generalized eigenvector)** $\mathbf{w}$ 를 다음 사슬 방정식으로 구합니다.

$$
(A - \lambda I)\mathbf{v} = \mathbf{0}, \qquad (A - \lambda I)\mathbf{w} = \mathbf{v}
$$

그러면 두 번째 선형 독립 해는 단순한 $t e^{\lambda t}\mathbf{v}$ 가 아니라 $\mathbf{w}$ 가 보정된 다음 형태가 됩니다.

$$
\mathbf{x}_2(t) = e^{\lambda t}\big(t\mathbf{v} + \mathbf{w}\big)
$$

실제로 미분하면 $\mathbf{x}_2'(t) = \lambda e^{\lambda t}(t\mathbf{v} + \mathbf{w}) + e^{\lambda t}\mathbf{v} = e^{\lambda t}\big(t(\lambda\mathbf{v}) + (\lambda\mathbf{w} + \mathbf{v})\big) = e^{\lambda t}\big(t A\mathbf{v} + A\mathbf{w}\big) = A\mathbf{x}_2(t)$ 가 되어 정확히 방정식을 만족합니다. 이러한 구조의 체계적인 일반화(조르당 표준형과 멱영 행렬)는 [3장 행렬 지수](03-matrix-exponential.md)에서 더욱 우아하게 다룹니다.

---

## 3. 대각화와 모드 분리 (Modal Decoupling)

행렬 $A$ 가 $n$ 개의 선형 독립인 고유벡터 $\mathbf{v}_1, \dots, \mathbf{v}_n$ 을 가지면, 이 벡터들을 열로 모은 가역 행렬 $P = \begin{bmatrix} \mathbf{v}_1 & \cdots & \mathbf{v}_n \end{bmatrix}$ 와 대각 행렬 $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ 을 이용해 $A$ 를 **대각화(diagonalization)** 할 수 있습니다.

$$
A = P \Lambda P^{-1} \qquad \Longleftrightarrow \qquad P^{-1} A P = \Lambda
$$

이 관계에 따라 상태 벡터를 고유벡터 기저 좌표 $\mathbf{z}(t) = P^{-1}\mathbf{x}(t)$ ($\mathbf{x}(t) = P\mathbf{z}(t)$) 로 변환하면, 서로 얽혀 있던 연립 계 $\mathbf{x}' = A\mathbf{x}$ 가 완전히 분리된 $n$ 개의 독립 스칼라 방정식으로 바뀝니다.

$$
\mathbf{z}'(t) = \Lambda \mathbf{z}(t) \qquad \Longleftrightarrow \qquad z_i'(t) = \lambda_i z_i(t) \quad (i = 1, \dots, n)
$$

각 성분은 [1장](01-first-order-ode.md)의 가장 기본적인 지수 해 $z_i(t) = e^{\lambda_i t} z_i(0)$ 으로 풀리므로, 원래 좌표계에서의 해는 다음과 같이 표현됩니다.

$$
\mathbf{x}(t) = P \begin{pmatrix} e^{\lambda_1 t} & & 0 \\ & \ddots & \\ 0 & & e^{\lambda_n t} \end{pmatrix} P^{-1}\mathbf{x}(0)
$$

가운데 대각 행렬 $\operatorname{diag}(e^{\lambda_1 t}, \dots, e^{\lambda_n t})$ 이 바로 뒤에서 배울 행렬 지수 $e^{\Lambda t}$ 이며, $P e^{\Lambda t} P^{-1}$ 이 곧 [3장](03-matrix-exponential.md)의 핵심인 $e^{At}$ 입니다.

??? note "수식 배경과 전개: 대각화 좌표 변환과 좌고유벡터 투영"

    고유벡터 기저로 좌표를 바꾸면 왜 변수 간의 결합(coupling)이 사라지는지, 그리고 초기 상태 $\mathbf{x}(0)$ 이 각 모드의 진폭 $c_i$ 로 어떻게 분해되는지 확인합니다.

    **1단계: 좌표 변환을 미분방정식에 대입**

    $P$ 는 시간에 무관한 상수 가역 행렬입니다. $\mathbf{x}(t) = P\mathbf{z}(t)$ 를 $\mathbf{x}'(t) = A\mathbf{x}(t)$ 에 대입합니다.

    $$
    P\mathbf{z}'(t) = A P\mathbf{z}(t)
    $$

    양변 왼쪽에 $P^{-1}$ 을 곱하고 $P^{-1}AP = \Lambda$ 를 대입합니다.

    $$
    \mathbf{z}'(t) = \big(P^{-1}AP\big)\mathbf{z}(t) = \Lambda \mathbf{z}(t)
    $$

    대각 행렬 $\Lambda$ 와의 곱은 각 성분별로 $z_i'(t) = \lambda_i z_i(t)$ 가 되어 $i$ 번 모드가 $j \neq i$ 번 모드에 전혀 영향을 받지 않습니다.

    **2단계: 스칼라 해를 원래 좌표로 복원 및 외적 분해**

    각 성분을 풀면 $z_i(t) = e^{\lambda_i t} z_i(0)$ 입니다. 여기서 $\mathbf{z}(0) = P^{-1}\mathbf{x}(0)$ 이므로, $P^{-1}$ 의 $i$ 번째 행벡터를 $\mathbf{w}_i^\top$ (행렬 $A$ 의 **좌고유벡터(left eigenvector)**, 즉 $\mathbf{w}_i^\top A = \lambda_i \mathbf{w}_i^\top$ 및 쌍직교 조건 $\mathbf{w}_i^\top \mathbf{v}_j = \delta_{ij}$ 만족) 로 쓰면 $z_i(0) = \mathbf{w}_i^\top \mathbf{x}(0)$ 가 됩니다. 따라서 $\mathbf{x}(t) = P\mathbf{z}(t) = \sum_{i=1}^n z_i(t)\mathbf{v}_i$ 는 다음과 같이 계수 $1$ 의 투영합으로 정리됩니다.

    $$
    \mathbf{x}(t) = \sum_{i=1}^{n} e^{\lambda_i t} \big(\mathbf{w}_i^\top \mathbf{x}(0)\big)\mathbf{v}_i = \left(\sum_{i=1}^{n} e^{\lambda_i t}\,\mathbf{v}_i \mathbf{w}_i^\top\right)\mathbf{x}(0)
    $$

    특히 $A$ 가 실수 대칭 행렬($A^\top = A$)이면 정규직교 고유벡터를 택할 수 있어 $P^{-1} = P^\top$, 즉 $\mathbf{w}_i = \mathbf{v}_i$ 가 되므로 각 모드의 초기 계수는 단순한 내적 $\mathbf{v}_i^\top \mathbf{x}(0)$ 이 됩니다.

---

## 4. 2차원 위상 평면과 계의 분류

2차원 자율 계 $\mathbf{x}' = A\mathbf{x}$ ($A \in \mathbb{R}^{2 \times 2}$) 의 해 $\mathbf{x}(t) = (x_1(t), x_2(t))^\top$ 는 시간 $t$ 를 매개변수로 하는 평면 위의 곡선 **궤적(trajectory)** 을 그립니다. $(x_1, x_2)$ 평면 위에 주요 궤적들과 속도 벡터장 $A\mathbf{x}$ 의 방향을 함께 그린 그림을 **위상 도표(phase portrait)** 또는 **위상 평면(phase plane)** 이라 부릅니다.

### 4.1 대각합-행렬식($\tau$-$\Delta$) 평면을 이용한 완전 분류

$2 \times 2$ 행렬 $A$ 의 특성방정식은 행렬의 **대각합(trace)** $\tau = \operatorname{tr}(A) = a_{11} + a_{22} = \lambda_1 + \lambda_2$ 와 **행렬식(determinant)** $\Delta = \det(A) = a_{11}a_{22} - a_{12}a_{21} = \lambda_1\lambda_2$ 만으로 결정됩니다.

$$
\det(A - \lambda I) = \lambda^2 - \tau\lambda + \Delta = 0 \qquad \Longrightarrow \qquad \lambda = \frac{\tau \pm \sqrt{\tau^2 - 4\Delta}}{2}
$$

따라서 판별식 $\tau^2 - 4\Delta$ 와 $\tau, \Delta$ 의 부호만으로 원점 $\mathbf{x} = \mathbf{0}$ (평형점, equilibrium point) 주변의 궤적 형태와 안정성을 완전히 분류할 수 있습니다.

| 계의 유형 (한글 / 영문) | $(\tau, \Delta)$ 조건 | 고윳값 $\lambda_1, \lambda_2$ | 궤적의 기하학적 거동 및 안정성 |
| :--- | :--- | :--- | :--- |
| **안정 결절점 (Stable node / Sink)** | $\Delta > 0,\; \tau < 0,\; \tau^2 - 4\Delta > 0$ | $\lambda_2 < \lambda_1 < 0$ (실수, 모두 음수) | 모든 궤적이 원점으로 수렴. $t \to \infty$ 에서 느리게 감쇠하는 고유방향 $\mathbf{v}_1$ 에 접하며 접근 (점근 안정) |
| **불안정 결절점 (Unstable node / Source)** | $\Delta > 0,\; \tau > 0,\; \tau^2 - 4\Delta > 0$ | $0 < \lambda_1 < \lambda_2$ (실수, 모두 양수) | 모든 비영 궤적이 원점에서 멀어지며 발산. $t \to \infty$ 에서 빠르게 자라는 고유방향 $\mathbf{v}_2$ 에 평행해짐 (불안정) |
| **안장점 (Saddle point)** | $\Delta < 0$ | $\lambda_1 < 0 < \lambda_2$ (실수, 반대 부호) | $\mathbf{v}_1$ 직선 위 궤적만 원점으로 수렴하고(안정 다양체), 나머지 모든 궤적은 쌍곡선 모양으로 $\mathbf{v}_2$ 를 따라 발산 (불안정) |
| **안정 나선점 (Stable spiral)** | $\Delta > 0,\; \tau < 0,\; \tau^2 - 4\Delta < 0$ | $\alpha \pm i\beta$ ($\alpha < 0,\, \beta \neq 0$) | 원점 주위를 회전하면서 지수적으로 감쇠해 안으로 말려 들어감 (점근 안정) |
| **불안정 나선점 (Unstable spiral)** | $\Delta > 0,\; \tau > 0,\; \tau^2 - 4\Delta < 0$ | $\alpha \pm i\beta$ ($\alpha > 0,\, \beta \neq 0$) | 원점 주위를 회전하면서 지수적으로 바깥으로 퍼져 나감 (불안정) |
| **중심점 (Center)** | $\Delta > 0,\; \tau = 0$ | $\pm i\beta$ ($\alpha = 0,\, \beta \neq 0$) | 감쇠 없이 원점 주위를 타원형 폐곡선으로 영원히 주기 공전 (리아푸노프 안정이지만 점근 안정은 아닌 중립 안정) |
| **퇴화·성상 결절점 (Degenerate / Star node)** | $\Delta > 0,\; \tau^2 - 4\Delta = 0$ | $\lambda_1 = \lambda_2 \neq 0$ (중근) | 고유벡터가 $2$ 개면 방사형 직선(성상점), $1$ 개면 $e^{\lambda t}(t\mathbf{v}+\mathbf{w})$ 의 S자형 굽은 궤적으로 $\tau$ 부호에 따라 수렴·발산 |

<figure markdown>
![대각합-행렬식 평면의 분류 영역](images/02-trace-det-plane.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 대각합-행렬식 평면의 분류</span>

가로축은 대각합 $\tau$, 세로축은 행렬식 $\Delta$ 입니다. 포물선 $\Delta = \tau^2/4$ 가 결절점과 나선점을 가르고, $\Delta < 0$ 인 아래쪽은 모두 안장점입니다. 5절의 예제 1은 $(-4, 3)$ 으로 안정 결절점 영역에, 예제 2는 $(-2, 5)$ 로 안정 나선점 영역에 놓입니다.
</figcaption>
</figure>

안정성 판단의 핵심 기준을 요약하면 **모든 고윳값의 실수부가 엄격히 음수($\operatorname{Re}(\lambda_i) < 0$)일 때만 계가 점근적으로 안정(asymptotically stable)** 하여 임의의 초기 상태가 결국 원점으로 돌아옵니다. 2차원에서는 이 조건이 $\tau < 0$ 이고 $\Delta > 0$ 인 제2사분면 전체에 해당합니다. 이러한 선형 안정성과 비선형 평형점의 국소 선형화(하트만-그로브만 정리)는 [6장 비선형 계와 리아푸노프 안정성](06-nonlinear-stability.md)에서 본격적으로 다룹니다.

<figure markdown>
![안정 결절점, 안장점, 중심점의 위상 도표](images/02-phase-portraits.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 세 가지 위상 도표</span>

왼쪽은 5절 예제 1의 안정 결절점입니다. 궤적은 느린 방향 $\mathbf{v}_1$ 에 접하면서 원점으로 들어옵니다. 가운데는 $\dot{x}_1 = x_2,\ \dot{x}_2 = x_1$ 의 안장점으로, 파란 직선 위의 궤적만 원점에 닿습니다. 오른쪽은 $\dot{x}_1 = x_2,\ \dot{x}_2 = -4x_1$ 의 중심점으로, 궤적이 타원을 따라 돕니다.
</figcaption>
</figure>

---

## 5. 구체적 수치 예제: 대칭 결합 계와 감쇠 나선 계

두 가지 대표적인 $2 \times 2$ 계를 손으로 직접 풀고 수치적으로 검증해 봅시다.

### 5.1 예제 1: 서로 다른 실수 고윳값을 갖는 결합 감쇠 계

초기값 문제

$$
\mathbf{x}'(t) = \begin{pmatrix} -2 & 1 \\ 1 & -2 \end{pmatrix}\mathbf{x}(t), \qquad \mathbf{x}(0) = \begin{pmatrix} 4 \\ 0 \end{pmatrix}
$$

를 풀어 봅시다.

1. **고윳값과 위상 분류**: $\tau = \operatorname{tr}(A) = -4$, $\Delta = \det(A) = (-2)(-2) - 1 = 3$ 입니다. $\Delta > 0$, $\tau < 0$, $\tau^2 - 4\Delta = 16 - 12 = 4 > 0$ 이므로 원점은 **안정 결절점**입니다. 특성방정식은 다음과 같습니다.

$$
\lambda^2 + 4\lambda + 3 = (\lambda + 1)(\lambda + 3) = 0 \qquad \Longrightarrow \qquad \lambda_1 = -1, \quad \lambda_2 = -3
$$

2. **고유벡터와 대각화**:
   - $\lambda_1 = -1$: $(A + I)\mathbf{v}_1 = \begin{pmatrix} -1 & 1 \\ 1 & -1 \end{pmatrix}\mathbf{v}_1 = \mathbf{0} \implies \mathbf{v}_1 = \begin{pmatrix} 1 \\ 1 \end{pmatrix}$
   - $\lambda_2 = -3$: $(A + 3I)\mathbf{v}_2 = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}\mathbf{v}_2 = \mathbf{0} \implies \mathbf{v}_2 = \begin{pmatrix} 1 \\ -1 \end{pmatrix}$

   따라서 대각화 행렬 $P = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ 의 역행렬은 $P^{-1} = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ 이며, 모드별 초기 진폭은 다음과 같습니다.

$$
\mathbf{c} = P^{-1}\mathbf{x}(0) = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\begin{pmatrix} 4 \\ 0 \end{pmatrix} = \begin{pmatrix} 2 \\ 2 \end{pmatrix}
$$

3. **일반해 및 시간별 수치 확인**:

$$
\mathbf{x}(t) = 2e^{-t}\begin{pmatrix} 1 \\ 1 \end{pmatrix} + 2e^{-3t}\begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 2e^{-t} + 2e^{-3t} \\ 2e^{-t} - 2e^{-3t} \end{pmatrix}
$$

   초기 기울기를 두 방식으로 확인하면 $\mathbf{x}'(0) = \begin{pmatrix} -2 - 6 \\ -2 + 6 \end{pmatrix} = \begin{pmatrix} -8 \\ 4 \end{pmatrix}$ 이고, $A\mathbf{x}(0) = \begin{pmatrix} -2 & 1 \\ 1 & -2 \end{pmatrix}\begin{pmatrix} 4 \\ 0 \end{pmatrix} = \begin{pmatrix} -8 \\ 4 \end{pmatrix}$ 로 정확히 일치합니다. 시간 $t$ 에 따른 궤적 수치는 다음과 같습니다.

   | 시각 $t$ | 느린 모드 $2e^{-t}\mathbf{v}_1$ | 빠른 모드 $2e^{-3t}\mathbf{v}_2$ | 상태 벡터 $\mathbf{x}(t)$ | 비율 $x_2(t)/x_1(t)$ |
   | :--- | :--- | :--- | :--- | :--- |
   | $t = 0.0$ | $(2.0000,\; 2.0000)^\top$ | $(2.0000,\; -2.0000)^\top$ | $(4.0000,\; 0.0000)^\top$ | $0.0000$ |
   | $t = 0.5$ | $(1.2131,\; 1.2131)^\top$ | $(0.4463,\; -0.4463)^\top$ | $(1.6593,\; 0.7668)^\top$ | $0.4621$ |
   | $t = 1.0$ | $(0.7358,\; 0.7358)^\top$ | $(0.0996,\; -0.0996)^\top$ | $(0.8353,\; 0.6362)^\top$ | $0.7616$ |
   | $t = 2.0$ | $(0.2707,\; 0.2707)^\top$ | $(0.0050,\; -0.0050)^\top$ | $(0.2756,\; 0.2657)^\top$ | $0.9640$ |

   빠른 고유모드($e^{-3t}$)가 먼저 사라지면서 궤적의 비율 $x_2/x_1$ 이 점점 느린 고유방향 $\mathbf{v}_1 = (1, 1)^\top$ (기울기 $1$)에 접근하는 안정 결절점의 성질이 수치로도 선명하게 확인됩니다.

### 5.2 예제 2: 복소 고윳값을 갖는 감쇠 회전 계

초기값 문제

$$
\mathbf{x}'(t) = \begin{pmatrix} -1 & -2 \\ 2 & -1 \end{pmatrix}\mathbf{x}(t), \qquad \mathbf{x}(0) = \begin{pmatrix} 1 \\ 0 \end{pmatrix}
$$

에서는 $\tau = -2 < 0$, $\Delta = 1 + 4 = 5 > 0$, $\tau^2 - 4\Delta = 4 - 20 = -16 < 0$ 이므로 **안정 나선점**입니다. 특성방정식 $(\lambda + 1)^2 + 4 = 0$ 에서 $\lambda = -1 \pm 2i$ 를 얻습니다.

$\lambda = -1 + 2i$ 에 대해 $(A - \lambda I)\mathbf{v} = \begin{pmatrix} -2i & -2 \\ 2 & -2i \end{pmatrix}\mathbf{v} = \mathbf{0}$ 을 풀면 $-2i v_1 - 2 v_2 = 0 \implies v_2 = -i v_1$ 이므로 $\mathbf{v} = \begin{pmatrix} 1 \\ -i \end{pmatrix} = \begin{pmatrix} 1 \\ 0 \end{pmatrix} + i\begin{pmatrix} 0 \\ -1 \end{pmatrix}$ 입니다. 즉 $\mathbf{a} = \begin{pmatrix} 1 \\ 0 \end{pmatrix},\; \mathbf{b} = \begin{pmatrix} 0 \\ -1 \end{pmatrix}$ 이며, 복소 해의 실수부와 허수부는 다음과 같습니다.

$$
\mathbf{x}_1(t) = e^{-t}\begin{pmatrix} \cos 2t \\ \sin 2t \end{pmatrix}, \qquad \mathbf{x}_2(t) = e^{-t}\begin{pmatrix} \sin 2t \\ -\cos 2t \end{pmatrix}
$$

$\mathbf{x}_1(0) = (1, 0)^\top = \mathbf{x}(0)$ 이므로 초기 조건을 만족하는 유일한 해는 곧바로 $\mathbf{x}(t) = e^{-t}(\cos 2t,\; \sin 2t)^\top$ 입니다. 반지름 $\|\mathbf{x}(t)\|_2 = e^{-t}$ 로 줄어들면서 각속도 $2\text{ rad/s}$ 로 반시계 방향으로 회전하며 원점으로 수렴합니다.

<figure markdown>
![예제 1과 예제 2의 궤적](images/02-examples-trajectories.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 두 예제의 궤적</span>

왼쪽은 예제 1의 궤적입니다. 초기 상태 $(4, 0)^\top$ 은 $2\mathbf{v}_1 + 2\mathbf{v}_2$ 로 나뉘고, 빠른 모드가 먼저 사라져 궤적이 $\mathbf{v}_1$ 방향에 붙습니다. 오른쪽은 예제 2의 궤적입니다. 반지름이 $e^{-t}$ 로 줄면서 반시계 방향으로 돕니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **상태 공간 모델(SSM)과 Mamba의 대각 상태 행렬**: [Mamba](../../llm-models/nvidia-mamba.md)와 S4/S4D 등 현대 연속 시간 상태 공간 모델의 핵심 방정식 $\dot{\mathbf{x}}(t) = A\mathbf{x}(t) + B u(t)$ 에서 상태 행렬 $A$ 를 대각(또는 복소 대각) 형태로 두는 것은 바로 이번 장의 **모드 분리(modal decoupling)** 입니다. 각 채널 $i$ 의 고윳값 $\lambda_i = \alpha_i + i\beta_i$ 에서 음의 실수부 $\alpha_i < 0$ 는 과거 기억을 지수적으로 감쇠시키는 망각률(decay rate)을, 허수부 $\beta_i$ 는 특정 주파수로 진동하며 문맥의 위상을 추적하는 역할을 맡습니다([7장 SSM과 Mamba](07-ssm-mamba-ai.md), [선형 어텐션](../../ai/attention/07-linear-attention.md), [KDA](../../ai/attention/09-kda.md)).
2. **RNN의 기울기 소실·폭발과 야코비안 고유모드**: [순환 신경망(RNN)](../../ai/d2l/06-rnn.md)의 은닉 상태 전이 $\mathbf{h}_t = \phi(W\mathbf{h}_{t-1} + U\mathbf{x}_t)$ 를 평형점 근방에서 선형화한 야코비안 $W$ 의 고유모드 분해는 장거리 역전파(BPTT) 시 기울기가 시간에 따라 어떻게 증폭되거나 소멸하는지 설명합니다. 고윳값의 크기(연속 계에서는 $\operatorname{Re}(\lambda_i)$)가 $0$ 근방에 모여 있을수록 긴 시퀀스에 걸쳐 정보가 보존됩니다([최적화](../../ai/d2l/09-optimization.md)).
3. **경사하강 흐름과 헤시안(Hessian) 고유모드**: 2차 볼록 손실 함수 $L(\theta) = \frac{1}{2}\theta^\top H \theta$ 위에서 연속 시간 경사 흐름 $\dot{\theta}(t) = -\nabla L(\theta) = -H\theta(t)$ 는 정확히 $A = -H$ 인 선형 미분방정식 계입니다. 헤시안 $H$ 의 고윳값 $\lambda_i > 0$ 에 따라 각 고유모드 성분은 $e^{-\lambda_i t}$ 속도로 수렴하므로, 최대 고윳값과 최소 고윳값의 비(조건수 $\kappa = \lambda_{\max}/\lambda_{\min}$)가 클수록 계곡 방향과 직각 방향의 시간 스케일 차이가 커져 [볼록 최적화](../convex-optimization/index.md) 및 [Adam 옵티마이저](../../ai/llm-techniques/optimizer/01-adam.md) 같은 적응형 기법이 필요해집니다.

---

## 정리

- **연립 계와 동반 행렬**: $n$ 계 선형 ODE는 상태 벡터 $\mathbf{x} = (y, y', \dots, y^{(n-1)})^\top$ 를 통해 1계 행렬 계 $\mathbf{x}' = A\mathbf{x}$ 로 환원됩니다.
- **고유모드 해법**: 가설 해 $\mathbf{x}(t) = e^{\lambda t}\mathbf{v}$ 는 $A\mathbf{v} = \lambda\mathbf{v}$ 로 귀결되며, 실수 고윳값은 지수 성장/감쇠 모드를, 켤레 복소 고윳값 $\alpha \pm i\beta$ 는 오일러 공식을 통해 진동·나선 실수 해를, 결함 중근은 일반화 고유벡터를 이용한 $e^{\lambda t}(t\mathbf{v} + \mathbf{w})$ 해를 생성합니다.
- **대각화와 모드 분리**: $A = P\Lambda P^{-1}$ 일 때 좌표 $\mathbf{z} = P^{-1}\mathbf{x}$ 는 서로 독립인 스칼라 계 $z_i' = \lambda_i z_i$ 로 분해됩니다.
- **2차원 위상 평면**: $\tau = \operatorname{tr}(A)$ 와 $\Delta = \det(A)$ 로 결절점·안장점·나선점·중심점을 분류할 수 있으며, $\operatorname{Re}(\lambda_i) < 0$ 조건이 점근 안정성을 결정합니다.

이번 장의 고유벡터 해법은 $A$ 가 대각화 가능할 때 매우 직관적이지만, 결함 행렬이 섞여 있거나 시간에 따라 변하는 외부 입력 $\mathbf{f}(t)$ 가 추가되면 매번 기저를 새로 맞추기 번거롭습니다. 다음 [3장 행렬 지수와 상태 천이 행렬](03-matrix-exponential.md)에서는 대각화 여부와 무관하게 모든 상수 계수 선형 계의 해를 한 줄의 연산자 $e^{At}$ 로 기술하는 **행렬 지수**와 비동차 해를 구하는 **변분 상수 공식**을 배웁니다. 또한 위상 평면의 안정성 분류는 [6장 비선형 계와 리아푸노프 안정성](06-nonlinear-stability.md)과 [선형대수학](../linear-algebra/index.md)으로 이어집니다.
