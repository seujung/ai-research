---
title: 양의 정부호 행렬
tags:
  - math
  - linear-algebra
  - positive-definite
  - svd
---

# 6. 양의 정부호 행렬

이 장은 앞 장들을 하나로 묶습니다. 양의 정부호 행렬은 피벗(1장), 행렬식(4장), 고유값(5장)이 모두 양수인 대칭 행렬입니다.
이 행렬은 함수의 극소점을 판정하는 데서 출발하고, 에너지 최소화와 유한 요소법으로 이어집니다.
장의 가운데에 있는 **특이값 분해**는 직사각 행렬까지 다루는, 이 책에서 가장 일반적인 분해입니다.

## 6.1 극소, 극대, 안장점 (6.1절)

### 출발 예시

책은 두 함수로 시작합니다(교재 p.345).

$$
F(x, y) = 7 + 2(x + y)^2 - y \sin y - x^3, \qquad f(x, y) = 2x^2 + 4xy + y^2
$$

두 함수 모두 원점에서 1차 도함수가 0입니다. 원점에서 2차 도함수 $F_{xx}, F_{xy}, F_{yy}$ 는 두 함수 모두 $4, 4, 2$ 입니다.
따라서 원점 근처에서 두 함수는 같게 행동합니다. $F$ 가 극소를 가지는 것은 $f$ 가 극소를 가지는 것과 동치입니다.

- 상수항($7$ 과 $0$)은 그래프를 올리거나 내릴 뿐이고 판정에 영향이 없습니다.
- 1차 항은 필요조건만 줍니다. 극소가 되려면 1차 도함수가 0이어야 합니다.
- 3차 이상의 항($-x^3$ 등)은 국소 극소 여부에 영향이 없습니다. 다만 전역 극소를 막을 수 있습니다.

### 2차 도함수 판정

정류점 근처에서 $F$ 는 다음 2차 형식처럼 행동합니다.

$$
f(x, y) = ax^2 + 2bxy + cy^2 = \begin{bmatrix} x & y \end{bmatrix} \begin{bmatrix} a & b \\ b & c \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}
$$

여기서 $a = \tfrac12 F_{xx}$, $b = \tfrac12 F_{xy}$, $c = \tfrac12 F_{yy}$ 입니다. 책은 이 항등식을 **이 장 전체의 열쇠**라고 부릅니다.

$a > 0$ 과 $c > 0$ 은 필요조건이지만 충분조건은 아닙니다. 교차항 $2bxy$ 가 크면 그래프가 0 아래로 내려갑니다.

- **책의 예시 1**: $x^2 - 10xy + y^2$ 는 $a = c = 1 > 0$ 이지만 $f(1, 1) = -8$ 입니다.
- **책의 예시 2**: $2x^2 + 4xy + y^2$ 는 2차 도함수가 모두 양수지만 $f(1, -1) = -1$ 입니다. $b$ 의 부호는 상관이 없고, $a$ 와 $c$ 에 비해 $b$ 가 얼마나 큰지가 중요합니다.

### 완전제곱으로 판정하기

$a \neq 0$ 이면 $f$ 를 완전제곱 꼴로 바꿀 수 있습니다.

$$
ax^2 + 2bxy + cy^2 = a\left(x + \frac{b}{a} y\right)^2 + \frac{ac - b^2}{a} y^2
$$

두 계수가 모두 양수이면 $(x, y) \neq (0, 0)$ 에서 $f > 0$ 입니다. 책은 이 결과를 6A로 정리합니다.

!!! note "6A 2변수 극소 판정"

    $ax^2 + 2bxy + cy^2$ 이 양의 정부호일 필요충분조건은 $a > 0$ 이고 $ac > b^2$ 입니다.
    $F(x, y)$ 는 1차 도함수가 0이고 $F_{xx} > 0$, $F_{xx} F_{yy} > F_{xy}^2$ 인 점에서 극소입니다.

괄호 밖의 계수 $a$ 와 $(ac - b^2)/a$ 는 소거의 두 피벗입니다. 괄호 안의 $b/a$ 는 승수입니다.
**완전제곱은 소거와 같은 계산입니다.**

??? note "수식 배경과 전개: 완전제곱이 가우스 소거·피벗과 같아지는 대수적 이유"

    **기호와 배경**

    - $x^\top A x$: 열벡터 $x = \begin{bmatrix} x \\ y \end{bmatrix}$ 와 그 전치 행벡터 $x^\top = \begin{bmatrix} x & y \end{bmatrix}$ 사이에 행렬 $A$ 를 끼워 곱한 **2차 형식**(모든 변수의 제곱항 $x^2, y^2$ 과 교차항 $xy$ 의 합)입니다.
    - $a, b, c$: $2 \times 2$ 대칭 행렬 $A = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$ 의 성분으로, $F_{xx}/2$, $F_{xy}/2$, $F_{yy}/2$ 에 해당합니다.
    - $\frac{ac - b^2}{a}$: $2 \times 2$ 행렬식 $ac - b^2$ 을 첫 번째 피벗 $a$ 로 나눈 값으로, 소거 후 대각선에 남는 두 번째 피벗입니다.
    - 다변수 함수가 극솟값(아래로 볼록한 그릇 바닥)을 가지는지 판정하려면 교차항 $2bxy$ 를 없애고 제곱들의 합으로 바꾸어야 하는데, 이 과정이 놀랍게도 $1$ 장의 가우스 소거와 동일한 대수 연산입니다.

    **단계별 전개**

    1. 먼저 행렬 곱셈으로 $x^\top A x$ 를 풀어서 쓰면 교차항 $bxy$ 와 $byx$ 가 두 번 더해져 $2bxy$ 가 됩니다.

    $$
    \begin{bmatrix} x & y \end{bmatrix} \begin{bmatrix} a & b \\ b & c \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} x & y \end{bmatrix} \begin{bmatrix} ax + by \\ bx + cy \end{bmatrix} = ax^2 + bxy + byx + cy^2 = ax^2 + 2bxy + cy^2
    $$

    2. $a \neq 0$ 일 때 앞 두 항을 $a$ 로 묶은 뒤, 완전제곱을 만들기 위해 괄호 안에 $(\frac{b}{a}y)^2$ 을 더하고 바깥에서 그만큼 다시 뺍니다.

    $$
    \begin{aligned}
    ax^2 + 2bxy + cy^2 &= a\left(x^2 + 2\frac{b}{a}xy + \frac{b^2}{a^2}y^2\right) - a \cdot \frac{b^2}{a^2}y^2 + cy^2 \\
    &= a\left(x + \frac{b}{a}y\right)^2 + \left(c - \frac{b^2}{a}\right)y^2 \\
    &= a\left(x + \frac{b}{a}y\right)^2 + \frac{ac - b^2}{a}y^2
    \end{aligned}
    $$

    3. 이제 $A$ 를 $1$ 장처럼 $LDL^\top$ 로 분해하면 승수는 $b/a$, 피벗은 $a$ 와 $(ac - b^2)/a$ 가 됩니다.

    $$
    A = \begin{bmatrix} 1 & 0 \\ b/a & 1 \end{bmatrix} \begin{bmatrix} a & 0 \\ 0 & (ac - b^2)/a \end{bmatrix} \begin{bmatrix} 1 & b/a \\ 0 & 1 \end{bmatrix} = L D L^\top
    $$

    4. $L^\top \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} x + \frac{b}{a}y \\ y \end{bmatrix}$ 이므로 $x^\top A x = (L^\top x)^\top D (L^\top x)$ 를 계산하면 위 완전제곱 식과 기호 하나까지 완전히 일치합니다. 따라서 두 피벗 $a > 0$ 과 $\frac{ac - b^2}{a} > 0$ 이 모두 양수(즉 $a > 0$, $ac > b^2$)이면 $(x, y) \neq (0, 0)$ 에서 항상 양수입니다.

    직관적으로, 완전제곱은 $x$ 와 $y$ 가 뒤섞여 기울어진 2차식을 $a(\text{새 변수}_1)^2 + d_2(\text{새 변수}_2)^2$ 처럼 독립된 제곱의 합으로 떼어 내는 작업이며, 그 제곱 앞에 곱해지는 계수가 곧 소거의 피벗입니다.

    - **관련 기초 문서**: [1. 행렬과 가우스 소거법](01-gaussian-elimination.md), [4. 행렬식](04-determinants.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

### 극대, 준정부호, 안장점

| 경우 | 조건 | 모양 | 책의 예 |
| --- | --- | --- | --- |
| 양의 정부호 | $a > 0$, $ac > b^2$ | 위로 열린 그릇, 극소 | $x^2 + y^2$ |
| 음의 정부호 | $a < 0$, $ac > b^2$ | 아래로 열린 그릇, 극대 | $-f$ 가 양의 정부호 |
| 준정부호 | $ac = b^2$ | 골짜기 | $(x + y)^2$, 직선 $x + y = 0$ 위에서 0 |
| 부정부호 | $ac < b^2$ | 안장점 | $2xy$, $x^2 - y^2$ |

극대 판정은 $a, b, c$ 의 부호를 모두 바꾸면 됩니다. 이때 $ac > b^2$ 는 바뀌지 않습니다.
$2xy$ 는 $b = 1$ 이 $a = c = 0$ 을 압도하는 경우입니다. $x^2 - y^2$ 는 $a$ 와 $c$ 의 부호가 반대인 경우입니다. 둘 다 $ac - b^2 = -1$ 입니다.
두 안장은 45° 회전하면 서로 같아집니다. 안장점은 한 방향에서는 극소이고 다른 방향에서는 극대입니다. 산맥을 넘는 고갯길의 꼭대기와 같습니다.

### $n$ 차원: $x^\top A x$

변수가 $n$ 개이면 2차 형식은 대칭 행렬로 씁니다.

$$
x^\top A x = \sum_{i=1}^n \sum_{j=1}^n a_{ij} x_i x_j = a_{11} x_1^2 + 2a_{12} x_1 x_2 + \cdots + a_{nn} x_n^2
$$

대각 성분은 $x_i^2$ 의 계수입니다. 대각 밖의 $a_{ij} = a_{ji}$ 는 합쳐져서 $2a_{ij} x_i x_j$ 가 됩니다.
책의 세 예시는 다음과 같습니다(교재 p.349).

| 예시 | $f$ | $A$ | 원점 |
| --- | --- | --- | --- |
| 예시 3 | $2x^2 + 4xy + y^2$ | $\begin{bmatrix} 2 & 2 \\ 2 & 1 \end{bmatrix}$ | 안장점 |
| 예시 4 | $2xy$ | $\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$ | 안장점 |
| 예시 5 | $2x_1^2 - 2x_1x_2 + 2x_2^2 - 2x_2x_3 + 2x_3^2$ | $\begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}$ | 극소 |

일반 함수 $F(x_1, \dots, x_n)$ 은 테일러 전개로 다룹니다.

$$
F(x) = F(0) + x^\top (\operatorname{grad} F) + \tfrac12 x^\top A x + \text{고차 항}, \qquad a_{ij} = \frac{\partial^2 F}{\partial x_i \partial x_j}
$$

정류점에서는 $\operatorname{grad} F = 0$ 입니다. 2차 도함수 행렬 $A$ (헤시안)는 자동으로 대칭입니다.
따라서 극소 판정은 **$A$ 가 양의 정부호인가**라는 질문이 됩니다.

## 6.2 양의 정부호 판정법 (6.2절)

### 다섯 가지 동치 조건

책은 네 조건을 6B로, 다섯째 조건을 6C로 나누어 제시합니다. 실수 대칭 행렬 $A$ 에 대해 다음 조건은 모두 동치입니다.

1. 0이 아닌 모든 $x$ 에 대해 $x^\top A x > 0$ 입니다. 이 조건이 양의 정부호의 정의입니다.
2. 모든 고유값이 양수입니다.
3. 왼쪽 위 부분 행렬의 행렬식 $\det A_1, \dots, \det A_n$ 이 모두 양수입니다.
4. 행 교환 없이 소거한 피벗이 모두 양수입니다.
5. 열이 독립인 행렬 $R$ 이 있어 $A = R^\top R$ 로 쓸 수 있습니다(6C).

$\det A > 0$ 하나만으로는 부족합니다. $A = -I$ ($2 \times 2$)는 $\det A = 1$ 이지만 음의 정부호입니다.
따라서 조건 3은 모든 왼쪽 위 부분 행렬에 적용합니다.

몇 가지 연결을 확인합니다.

- **1 ⇒ 2**: $Ax = \lambda x$ 이면 $x^\top A x = \lambda \lVert x \rVert^2 > 0$ 이므로 $\lambda > 0$ 입니다.
- **2 ⇒ 1**: $x = \sum c_i q_i$ 로 쓰면 $x^\top A x = \sum \lambda_i c_i^2 > 0$ 입니다. 스펙트럼 정리를 썼습니다.
- **1 ⇒ 3**: 마지막 $n - k$ 성분이 0인 $x$ 를 넣으면 $x^\top A x = x_k^\top A_k x_k > 0$ 입니다. 따라서 $A_k$ 도 양의 정부호이고, 행렬식은 양수인 고유값의 곱입니다.
- **3 ⇒ 4**: 4장의 피벗 공식 $d_k = \det A_k / \det A_{k-1}$ 입니다.
- **4 ⇒ 1**: $A = LDL^\top$ 이면 $x^\top A x = (L^\top x)^\top D (L^\top x)$ 이고, 이는 피벗을 계수로 하는 제곱의 합입니다.
- **5 ⇒ 1**: $x^\top R^\top R x = \lVert Rx \rVert^2 \ge 0$ 입니다. $R$ 의 열이 독립이므로 $x \neq 0$ 이면 $Rx \neq 0$ 입니다.

??? note "수식 배경과 전개: 양의 정부호의 5가지 동치 조건 연결고리 ($\sum$, $\lVert \cdot \rVert$, 스펙트럼 정리)"

    **기호와 배경**

    - $\sum_{i=1}^n$: 인덱스 $i$ 를 $1$ 부터 $n$ 까지 바꾸며 뒤따르는 항을 모두 더하라는 합 기호입니다.
    - $\lVert v \rVert$: 벡터 $v$ 의 유클리드 길이(**노름, norm**)입니다. $\lVert v \rVert^2 = v^\top v = v_1^2 + \cdots + v_n^2$ 이므로 항상 $0$ 이상입니다.
    - $q_1, \dots, q_n$: 대칭 행렬 $A$ 의 스펙트럼 정리 $A = Q \Lambda Q^\top$ 에서 얻은 서로 수직이고 길이가 $1$ 인(**정규 직교**) 고유벡터들입니다.
    - $c_i$: 임의의 벡터 $x$ 를 고유벡터들의 합 $c_1 q_1 + \cdots + c_n q_n$ 으로 분해했을 때 각 방향에 놓이는 좌표 계수입니다.
    - 왜 에너지 조건($x^\top A x > 0$), 고유값 조건($\lambda_i > 0$), 피벗 조건($d_i > 0$), 분해 조건($A = R^\top R$)이 모두 똑같은 행렬을 가리키는지 대수로 확인합니다.

    **단계별 전개**

    1. **1 $\implies$ 2 (에너지 $\to$ 고유값)**: $\lambda$ 가 고유값이고 $x \neq 0$ 이 고유벡터라면 $Ax = \lambda x$ 입니다. 양변 왼쪽에 $x^\top$ 를 곱합니다.

    $$
    x^\top A x = x^\top (\lambda x) = \lambda (x^\top x) = \lambda \lVert x \rVert^2 > 0
    $$

    2. $x \neq 0$ 이므로 $\lVert x \rVert^2 > 0$ 입니다. 양변을 $\lVert x \rVert^2$ 로 나누면 모든 고유값 $\lambda > 0$ 임이 바로 나옵니다.
    3. **2 $\implies$ 1 (고유값 $\to$ 에너지)**: 임의의 $x \neq 0$ 을 직교 고유벡터로 $x = \sum_{i=1}^n c_i q_i$ 라 쓰면 $Ax = \sum_{i=1}^n c_i \lambda_i q_i$ 입니다. 여기에 $x^\top$ 를 곱하면, 서로 다른 벡터끼리는 수직($q_i^\top q_j = 0$)이고 같은 벡터끼리는 단위 길이($q_i^\top q_i = 1$)이므로 교차항이 전부 사라집니다.

    $$
    x^\top A x = \left(\sum_{i=1}^n c_i q_i\right)^\top \left(\sum_{j=1}^n \lambda_j c_j q_j\right) = \sum_{i=1}^n \lambda_i c_i^2
    $$

    4. $x \neq 0$ 이므로 적어도 하나의 $c_i \neq 0$ ($c_i^2 > 0$)이고 모든 $\lambda_i > 0$ 이므로 합은 반드시 $0$ 보다 큽니다.
    5. **4 $\implies$ 1과 5 $\implies$ 1**: 피벗이 모두 양수이면 $A = LDL^\top$ 에서 $y = L^\top x$ 라 둘 때 $x^\top A x = y^\top D y = \sum_{i=1}^n d_i y_i^2 > 0$ 입니다($L^\top$ 이 가역이므로 $x \neq 0 \implies y \neq 0$). 또한 $A = R^\top R$ 이면 전치 규칙 $(Rx)^\top = x^\top R^\top$ 에 의해 $x^\top A x = (Rx)^\top (Rx) = \lVert Rx \rVert^2 \ge 0$ 인데, $R$ 의 열들이 선형 독립이므로 $x \neq 0$ 일 때 $Rx \neq 0$ 이 되어 엄격히 $> 0$ 이 됩니다.

    직관적으로, 다섯 조건은 모두 "어느 방향으로 움직여도 원점에서 높이가 올라가는 위로 열린 그릇"이라는 하나의 성질을 에너지, 축의 곡률, 소거 피벗, 제곱 표현의 언어로 각각 번역한 것입니다.

    - **관련 기초 문서**: [5. 고유값과 고유벡터](05-eigenvalues.md), [3. 직교성](03-orthogonality.md), [볼록 최적화](../convex-optimization/index.md)

대각 성분 $a_{ii}$ 는 모두 양수여야 합니다. 그러나 대각 성분만 보는 것으로는 전혀 충분하지 않습니다.

### 예시: 삼중 대각 행렬

책의 예시 1(교재 p.354)은 1장의 $K_3$ 로 판정법을 확인합니다.

$$
A = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 0 \\ -\tfrac12 & 1 & 0 \\ 0 & -\tfrac23 & 1 \end{bmatrix}
\begin{bmatrix} 2 & & \\ & \tfrac32 & \\ & & \tfrac43 \end{bmatrix}
\begin{bmatrix} 1 & -\tfrac12 & 0 \\ 0 & 1 & -\tfrac23 \\ 0 & 0 & 1 \end{bmatrix}
= LDL^\top
$$

$x = (u, v, w)$ 이면 $x^\top A x$ 는 피벗을 계수로 하는 제곱의 합입니다.

$$
x^\top A x = 2\left(u - \tfrac12 v\right)^2 + \tfrac32 \left(v - \tfrac23 w\right)^2 + \tfrac43 w^2
$$

**피벗은 제곱 밖에 있고, 승수는 제곱 안에 있습니다.** 소거와 완전제곱은 같은 계산입니다.

| 판정법 | 값 |
| --- | --- |
| 피벗 | $2, \tfrac32, \tfrac43$ |
| 왼쪽 위 행렬식 | $2, 3, 4$ |
| 고유값 | $2 - \sqrt2,\ 2,\ 2 + \sqrt2$ |
| $x^\top A x$ | $x_1^2 + (x_1 - x_2)^2 + (x_2 - x_3)^2 + x_3^2$ |
| $R^\top R$ | 2.5절 결합 행렬처럼 차분 행렬 $R$ ($4 \times 3$)로 $A = R^\top R$ |

피벗과 고유값은 서로 다른 양수의 집합입니다. 한 행렬에 적용하기는 행렬식 판정이 가장 쉽고, 고유값 판정이 가장 오래 걸립니다.
그러나 이론에서는 고유값 판정이 가장 유용합니다.

### $A = R^\top R$ 의 여러 선택

최소제곱의 행렬 $R^\top R$ 은 $R$ 의 열이 독립이면 양의 정부호입니다. 반대로 양의 정부호 $A$ 에서 $R$ 을 고르는 방법은 여러 가지입니다.

| 출발 분해 | $R$ | 이름 |
| --- | --- | --- |
| $A = LDL^\top$ | $R = \sqrt{D} L^\top$ | **촐레스키 분해** (피벗을 $L$ 과 $L^\top$ 에 반씩 나눔) |
| $A = Q\Lambda Q^\top$ | $R = \sqrt{\Lambda} Q^\top$ | |
| $A = Q\Lambda Q^\top$ | $R = Q\sqrt{\Lambda} Q^\top$ | 대칭인 양의 정부호 제곱근 |

$R$ 에 정규 직교 열을 가진 $Q$ 를 곱한 $QR$ 도 $(QR)^\top (QR) = R^\top R = A$ 를 만족합니다.
위 예시에서 촐레스키 분해는 다음과 같습니다.

$$
A = C C^\top, \qquad C = L\sqrt{D} = \begin{bmatrix} \sqrt2 & 0 & 0 \\ -\tfrac{\sqrt2}{2} & \tfrac{\sqrt6}{2} & 0 \\ 0 & -\tfrac{\sqrt6}{3} & \tfrac{2\sqrt3}{3} \end{bmatrix}
$$

### 양의 준정부호

0을 허용하면 **양의 준정부호**입니다. 책은 판정법을 6D로 정리합니다.

1. 모든 $x$ 에 대해 $x^\top A x \ge 0$ 입니다.
2. 모든 고유값이 $\lambda_i \ge 0$ 입니다.
3. 어떤 **주 부분 행렬**(principal submatrix)도 행렬식이 음수가 아닙니다.
4. 음수인 피벗이 없습니다.
5. 열이 종속일 수도 있는 $R$ 에 대해 $A = R^\top R$ 입니다.

조건 3은 왼쪽 위 부분 행렬만이 아니라 모든 주 부분 행렬에 적용합니다.
왼쪽 위만 보면 $\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$ (양의 준정부호)와 $\begin{bmatrix} 0 & 0 \\ 0 & -1 \end{bmatrix}$ (음의 준정부호)를 구별할 수 없습니다.

책의 예시 2(교재 p.356)는 다섯 판정을 모두 확인합니다.

$$
A = \begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}
= \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & -1 \\ -1 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 0 & -1 \\ -1 & 1 & 0 \\ 0 & -1 & 1 \end{bmatrix} = R^\top R
$$

| 판정법 | 값 |
| --- | --- |
| $x^\top A x$ | $(x_1 - x_2)^2 + (x_1 - x_3)^2 + (x_2 - x_3)^2 \ge 0$, $x_1 = x_2 = x_3$ 이면 0 |
| 고유값 | $0, 3, 3$ |
| 행렬식 | $\det A = 0$, 더 작은 주 부분 행렬의 행렬식은 양수 |
| 피벗 | $2, \tfrac32, 0$ (셋째 피벗이 없음) |
| $R^\top R$ | $R$ 의 열이 종속이고, $(1, 1, 1)$ 이 $R$ 의 영공간에 있음 |

준정부호 조건은 $A + \varepsilon I$ 에 정부호 조건을 적용하고 $\varepsilon \to 0$ 으로 보내서 얻을 수도 있습니다.

### 타원체와 주축

$x^\top A x = 1$ 은 원점 중심의 타원체입니다. 대각 행렬부터 봅니다.
$A = \operatorname{diag}(4, 1, \tfrac19)$ 이면 $4x_1^2 + x_2^2 + \tfrac19 x_3^2 = 1$ 입니다. 세 축 위의 점은 $(\tfrac12, 0, 0)$, $(0, 1, 0)$, $(0, 0, 3)$ 입니다.

대각 밖 성분이 있으면 타원이 회전합니다. 책의 예시 3은 $5u^2 + 8uv + 5v^2 = 1$ 입니다.

$$
A = \begin{bmatrix} 5 & 4 \\ 4 & 5 \end{bmatrix}, \qquad \lambda_1 = 1,\ x_1 = \tfrac{1}{\sqrt2}(1, -1), \qquad \lambda_2 = 9,\ x_2 = \tfrac{1}{\sqrt2}(1, 1)
$$

고유벡터로 제곱을 만들면 고유값이 제곱 밖에 나옵니다.

$$
5u^2 + 8uv + 5v^2 = 1 \cdot \left(\frac{u}{\sqrt2} - \frac{v}{\sqrt2}\right)^2 + 9 \left(\frac{u}{\sqrt2} + \frac{v}{\sqrt2}\right)^2
$$

완전제곱 $5\left(u + \tfrac45 v\right)^2 + \tfrac95 v^2$ 은 피벗이 밖에 나오는 다른 분해입니다.
첫째 제곱은 장축의 끝 $(1/\sqrt2, -1/\sqrt2)$ 에서 1이 됩니다. 단축은 $9$ 를 상쇄해야 하므로 길이가 $1/3$ 입니다.

!!! note "6E 타원체의 주축"

    $A = Q\Lambda Q^\top$ 이고 $\lambda_i > 0$ 이면, 회전 $y = Q^\top x$ 로 $x^\top A x = 1$ 은 $\lambda_1 y_1^2 + \cdots + \lambda_n y_n^2 = 1$ 이 됩니다.
    축의 길이는 $1/\sqrt{\lambda_1}, \dots, 1/\sqrt{\lambda_n}$ 이고, 원래 공간에서 축은 $A$ 의 고유벡터 방향입니다.

**장축은 가장 작은 고유값의 고유벡터 방향입니다.** 고유값이 음수이면 $y_1^2 - 9y_2^2 = 1$ 처럼 쌍곡선이 됩니다.
쌍곡선은 안장의 단면이고, 타원은 그릇의 단면입니다.

### 실베스터 관성 법칙

2차 형식에서 기본 연산은 변수 변환 $x = Cy$ ($C$ 가역)입니다. 그러면 $x^\top A x = y^\top C^\top A C y$ 이고, 행렬은 **합동 변환** $A \to C^\top A C$ 를 받습니다.

!!! note "6F 관성 법칙"

    $C^\top A C$ 는 $A$ 와 양수 고유값, 음수 고유값, 0인 고유값의 개수가 같습니다.

고유값 자체는 바뀌지만 부호의 개수는 바뀌지 않습니다. 책의 증명은 $C$ 를 직교 행렬 $Q$ 로 연속적으로 바꾸는 경로 $C(t) = tQ + (1 - t)QR$ 을 씁니다.
경로 위의 행렬은 모두 가역이므로 고유값이 0을 건너지 못합니다.

$LDL^\top$ 은 이런 합동 변환입니다. 따라서 다음 결과(6G)가 나옵니다.

!!! note "6G 피벗과 고유값의 부호"

    대칭 행렬 $A$ 의 피벗의 부호는 고유값의 부호와 일치합니다. $\Lambda$ 와 $D$ 는 양수, 음수, 0인 성분의 개수가 같습니다.

이 결과는 고유값의 위치를 찾는 데 쓸 수 있습니다. 책의 예시(교재 p.360)는 다음 행렬입니다.

$$
A = \begin{bmatrix} 3 & 3 & 0 \\ 3 & 10 & 7 \\ 0 & 7 & 8 \end{bmatrix}, \qquad A - 2I = \begin{bmatrix} 1 & 3 & 0 \\ 3 & 8 & 7 \\ 0 & 7 & 6 \end{bmatrix}
$$

1. $A$ 의 피벗은 $3, 7, 1$ 로 모두 양수입니다. 따라서 고유값은 모두 양수입니다.
2. $A - 2I$ 의 피벗은 $1, -1, 55$ 이고 음수가 하나 있습니다. 따라서 $\lambda_{\min} < 2$ 입니다.
3. $A - I$ 의 피벗은 $2, \tfrac92, -\tfrac{35}{9}$ 이고 음수가 하나 있습니다. 따라서 $\lambda_{\min} < 1$ 입니다.

이렇게 구간을 반씩 줄이면 고유값을 찾을 수 있습니다. 실제 $\lambda_{\min} \approx 0.30$ 입니다.
이 방법은 1960년 무렵 주된 고유값 계산법이었습니다. 지금은 7장의 QR 방법을 주로 씁니다.

### 일반화된 고유값 문제

질량이 다른 두 물체를 용수철로 이으면 $Mu'' + Au = 0$ 이 됩니다. $u = e^{i\omega t} x$ 를 넣고 $\lambda = \omega^2$ 로 쓰면 다음 문제가 나옵니다.

$$
Ax = \lambda M x, \qquad \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix} x = \lambda \begin{bmatrix} m_1 & 0 \\ 0 & m_2 \end{bmatrix} x
$$

책은 $m_1 = 1$, $m_2 = 2$ 로 계산합니다. $\det(A - \lambda M) = 2\lambda^2 - 6\lambda + 3 = 0$ 이므로 $\lambda = (3 \pm \sqrt3)/2$ 입니다.

- 느린 모드의 고유벡터는 $(\sqrt3 - 1, 1)$ 입니다. 두 질량이 같은 방향으로 움직이고, 첫째 질량은 약 $0.73$ 만큼만 움직입니다.
- 빠른 모드의 고유벡터는 $(1 + \sqrt3, -1)$ 입니다. 두 질량이 반대 방향으로 움직입니다.

$M$ 이 양의 정부호이면 $M = R^\top R$ 로 쓰고 $y = Rx$, $C = R^{-1}$ 로 바꿉니다. 그러면 $C^\top A C y = \lambda y$ 라는 대칭 고유값 문제가 됩니다.

1. 고유값은 실수입니다. $C^\top A C$ 가 대칭이기 때문입니다.
2. 고유값의 부호는 $A$ 의 고유값의 부호와 같습니다. 관성 법칙 때문입니다.
3. 고유벡터는 **$M$-직교**합니다. 즉 $x_i^\top M x_j = 0$ 입니다.

고유벡터를 열로 모은 $S$ 는 $S^\top A S = \Lambda$, $S^\top M S = I$ 를 동시에 만족합니다. 이는 닮음 변환이 아니라 합동 변환입니다.

!!! tip "딥러닝과의 연결"

    손실 함수의 헤시안이 양의 정부호이면 그 점은 극소점입니다. 큰 신경망의 정류점은 대부분 음의 고유값이 섞인 안장점입니다.
    공분산 행렬 $\frac{1}{N} X^\top X$ 는 조건 5의 형태이므로 항상 양의 준정부호입니다.
    가우시안 과정의 커널 행렬도 양의 준정부호여야 하며, 샘플링에는 촐레스키 분해를 씁니다.

## 6.3 특이값 분해 (6.3절)

### 정의

모든 $m \times n$ 행렬 $A$ 는 다음과 같이 분해됩니다.

$$
A = U \Sigma V^\top = (\text{직교})(\text{대각})(\text{직교})
$$

- $U$ ($m \times m$)는 직교 행렬이며, 열은 $AA^\top$ 의 고유벡터입니다. 이 열을 **왼쪽 특이 벡터**라고 부릅니다.
- $V$ ($n \times n$)는 직교 행렬이며, 열은 $A^\top A$ 의 고유벡터입니다. 이 열을 **오른쪽 특이 벡터**라고 부릅니다.
- $\Sigma$ ($m \times n$)의 대각선에는 **특이값** $\sigma_1 \ge \cdots \ge \sigma_r > 0$ 이 있습니다. $\sigma_i^2$ 는 $A^\top A$ 와 $AA^\top$ 의 0이 아닌 고유값입니다.

$A$ 가 양의 정부호이면 $\Sigma = \Lambda$ 이고 $U\Sigma V^\top$ 은 $Q\Lambda Q^\top$ 과 같습니다.
다른 대칭 행렬에서는 $\Lambda$ 의 음수 고유값이 $\Sigma$ 에서 양수가 됩니다. 복소 행렬에서는 $U$ 와 $V$ 가 유니터리이고 $A = U\Sigma V^{\mathrm{H}}$ 입니다.

### 유도

$A^\top A$ 는 대칭이고 양의 준정부호입니다. 스펙트럼 정리로 정규 직교 고유벡터 $v_i$ 와 고유값 $\sigma_i^2 \ge 0$ 을 얻습니다.
$A^\top A v_j = \sigma_j^2 v_j$ 에 $A$ 를 곱하면 $AA^\top (A v_j) = \sigma_j^2 (A v_j)$ 입니다. 즉 $Av_j$ 는 $AA^\top$ 의 고유벡터입니다.
길이는 $\lVert A v_j \rVert^2 = v_j^\top A^\top A v_j = \sigma_j^2$ 이므로 $u_j = A v_j / \sigma_j$ 는 단위 벡터입니다. $u_i$ 끼리도 정규 직교입니다.

$$
u_i^\top u_j = \frac{v_i^\top A^\top A v_j}{\sigma_i \sigma_j} = \frac{\sigma_j^2\, v_i^\top v_j}{\sigma_i \sigma_j} = \delta_{ij}
$$

$A v_i = \sigma_i u_i$ 를 행렬로 모으면 $AV = U\Sigma$ 이고, 따라서 $A = U\Sigma V^\top$ 입니다.
반대 방향으로 보면 $AA^\top = U\Sigma\Sigma^\top U^\top$, $A^\top A = V\Sigma^\top\Sigma V^\top$ 입니다. 따라서 $U$ 와 $V$ 는 두 행렬의 고유벡터 행렬이어야 합니다.

??? note "수식 배경과 전개: 특이값 분해(SVD) $A = U \Sigma V^\top$ 의 한 줄씩 유도"

    **기호와 배경**

    - $\sigma_i$ (소문자 시그마): 행렬 $A$ 의 $i$ 번째 <strong>특이값(singular value)</strong>으로, $A^\top A$ 의 음이 아닌 고유값 $\lambda_i \ge 0$ 에 제곱근을 씌운 값($\sigma_i = \sqrt{\lambda_i}$)입니다.
    - $\Sigma$ (대문자 시그마): $m \times n$ 직사각 행렬의 왼쪽 위 대각선에 $\sigma_1 \ge \cdots \ge \sigma_r > 0$ 을 배치하고 나머지를 모두 $0$ 으로 채운 행렬입니다.
    - $\delta_{ij}$ (**크로네커 델타, Kronecker delta**): 두 첨자 $i$ 와 $j$ 가 같으면($i = j$) $1$, 다르면($i \neq j$) $0$ 을 뜻하는 약속 기호입니다. 정규 직교 벡터끼리의 내적 $v_i^\top v_j = \delta_{ij}$ 를 한 줄로 쓸 때 사용합니다.
    - $U, V$: 각각 $m \times m$, $n \times n$ 크기의 직교 행렬($U^\top U = I$, $V^\top V = I$)입니다.
    - 정사각 대칭 행렬이 아니어서 고유값 분해를 바로 적용할 수 없는 임의의 직사각 행렬 $A$ 를 직교 행렬과 대각 행렬의 곱으로 분해하기 위해 $A^\top A$ 를 징검다리로 삼습니다.

    **단계별 전개**

    1. 임의의 $m \times n$ 행렬 $A$ 에 대해 $A^\top A$ 는 $n \times n$ 정사각 대칭 행렬입니다. 또한 모든 벡터 $x$ 에 대해 $x^\top (A^\top A) x = \lVert Ax \rVert^2 \ge 0$ 이므로 양의 준정부호입니다.
    2. 스펙트럼 정리에 의해 $A^\top A$ 는 $n$ 개의 정규 직교 고유벡터 $v_1, \dots, v_n$ ($v_i^\top v_j = \delta_{ij}$)과 음이 아닌 고유값 $\sigma_i^2 \ge 0$ 을 가집니다. 즉 $A^\top A v_j = \sigma_j^2 v_j$ 입니다.
    3. $0$ 이 아닌 특이값 $\sigma_1, \dots, \sigma_r > 0$ 에 대해 출력 쪽 단위 벡터를 $u_j = \frac{1}{\sigma_j} A v_j$ 로 정의합니다. 이제 $u_i$ 와 $u_j$ 의 내적을 계산해 서로 직교하고 길이가 $1$ 인지 확인합니다.

    $$
    u_i^\top u_j = \left(\frac{A v_i}{\sigma_i}\right)^\top \left(\frac{A v_j}{\sigma_j}\right) = \frac{v_i^\top (A^\top A v_j)}{\sigma_i \sigma_j} = \frac{v_i^\top (\sigma_j^2 v_j)}{\sigma_i \sigma_j} = \frac{\sigma_j}{\sigma_i} (v_i^\top v_j) = \frac{\sigma_j}{\sigma_i} \delta_{ij} = \delta_{ij}
    $$

    4. $i \neq j$ 이면 $\delta_{ij} = 0$ 이므로 $0$ 이고, $i = j$ 이면 $\frac{\sigma_i}{\sigma_i} \cdot 1 = 1$ 이므로 $u_1, \dots, u_r$ 은 완벽히 정규 직교합니다(나머지 $u_{r+1}, \dots, u_m$ 은 $A^\top$ 의 영공간에서 정규 직교 기저로 채워 직교 행렬 $U$ 를 완성합니다).
    5. $A v_i = \sigma_i u_i$ ($i \le r$)와 $A v_i = 0$ ($i > r$)을 열로 나란히 모으면 $AV = U\Sigma$ 가 됩니다. $V$ 가 직교 행렬이어서 $V^{-1} = V^\top$ 이므로 양변 오른쪽에 $V^\top$ 을 곱해 $A = U \Sigma V^\top$ 를 얻습니다.

    직관적으로, 정사각 대칭이 아닌 행렬이라도 $A^\top A$ 라는 대칭 행렬을 거치면 입력 공간의 수직 축($v_i$)을 출력 공간의 수직 축($u_i$)으로 $\sigma_i$ 배만큼 늘여 보내는 회전-늘이기-회전 분해를 항상 찾을 수 있습니다.

    - **관련 기초 문서**: [5. 고유값과 고유벡터](05-eigenvalues.md), [3. 직교성](03-orthogonality.md), [선형대수](index.md)

### 네 부분 공간의 정규 직교 기저

SVD는 2장과 3장의 큰 그림을 완성합니다. 네 부분 공간 각각에 정규 직교 기저를 줍니다.

| 기저 | 공간 |
| --- | --- |
| $v_1, \dots, v_r$ | 행 공간 $C(A^\top)$ |
| $v_{r+1}, \dots, v_n$ | 영공간 $N(A)$ |
| $u_1, \dots, u_r$ | 열 공간 $C(A)$ |
| $u_{r+1}, \dots, u_m$ | 왼쪽 영공간 $N(A^\top)$ |

이 기저는 정규 직교일 뿐 아니라 특별합니다. $A$ 는 행 공간의 $v_i$ 를 열 공간의 $\sigma_i u_i$ 로 보냅니다.
**회전($V^\top$) → 축 방향 늘이기($\Sigma$) → 회전($U$)** 으로 읽을 수 있습니다.

### 예시

**책의 예시 1**(교재 p.368)은 열이 하나뿐인 랭크 1 행렬입니다.

$$
\begin{bmatrix} -1 \\ 2 \\ 2 \end{bmatrix}
= \frac13 \begin{bmatrix} -1 & 2 & 2 \\ 2 & -1 & 2 \\ 2 & 2 & -1 \end{bmatrix}
\begin{bmatrix} 3 \\ 0 \\ 0 \end{bmatrix}
\begin{bmatrix} 1 \end{bmatrix}
= U_{3 \times 3} \Sigma_{3 \times 1} V^\top_{1 \times 1}
$$

$A^\top A = [9]$ 는 $1 \times 1$ 이고 $AA^\top$ 는 $3 \times 3$ 입니다. 둘 다 고유값 9를 가지므로 $\sigma_1 = 3$ 입니다.
$AA^\top$ 의 고유값 0 두 개에 대해서는 $U$ 의 둘째와 셋째 열을 고를 자유가 있습니다. 책은 $U$ 가 직교 행렬이 되게 골랐습니다.

**책의 예시 2**는 랭크 2인 $2 \times 3$ 행렬입니다. $AA^\top = \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$ 의 고유값은 3과 1입니다.

$$
\begin{bmatrix} -1 & 1 & 0 \\ 0 & -1 & 1 \end{bmatrix}
= \frac{1}{\sqrt2} \begin{bmatrix} -1 & 1 \\ 1 & 1 \end{bmatrix}
\begin{bmatrix} \sqrt3 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}
\begin{bmatrix} 1/\sqrt6 & -2/\sqrt6 & 1/\sqrt6 \\ -1/\sqrt2 & 0 & 1/\sqrt2 \\ 1/\sqrt3 & 1/\sqrt3 & 1/\sqrt3 \end{bmatrix}
$$

특이값은 $\sqrt3$ 과 $\sqrt1$ 입니다. $V^\top$ 의 셋째 행 $(1, 1, 1)/\sqrt3$ 은 영공간의 기저입니다.

### 수치 계산에서의 장점

$U$ 와 $V$ 는 직교 행렬이므로 벡터의 길이를 바꾸지 않습니다. 따라서 SVD는 수치적으로 안정합니다.
$\Sigma$ 는 무엇이 크고 무엇이 작은지를 정확히 보여 줍니다. 가역인 $n \times n$ 행렬에서 비 $\sigma_{\max} / \sigma_{\min}$ 은 **조건수**입니다.

책은 네 가지 응용을 다룹니다. 이미지 처리, 유효 랭크, 극분해, 최소제곱입니다.

### 응용 1: 이미지 처리

SVD를 열 곱하기 행으로 펼치면 랭크 1 행렬 $r$ 개의 합이 됩니다.

$$
A = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top + \cdots + \sigma_r u_r v_r^\top
$$

위성이 $1000 \times 1000$ 픽셀 사진을 보낸다고 합니다. 큰 특이값 20개만 남기면 $u_i$ 와 $v_i$ 20쌍만 보내면 됩니다.
보낼 수는 $10^6$ 개에서 $20 \times 2000 = 4 \times 10^4$ 개로 줄어듭니다. 25 대 1 압축입니다.
비용은 SVD를 계산하는 데 있습니다. 큰 행렬에서는 이 계산이 비쌉니다.

처음 $k$ 개 항만 남긴 $A_k$ 는 랭크 $k$ 이하인 행렬 중 $A$ 에 가장 가깝습니다. 이 사실을 에카르트-영 정리라고 부릅니다. 책은 이 정리를 이름으로 다루지 않습니다.

$$
\lVert A - A_k \rVert_2 = \sigma_{k+1}, \qquad \lVert A - A_k \rVert_F = \sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2}
$$

### 응용 2: 유효 랭크

정확한 산술에서는 피벗을 세면 랭크가 나옵니다. 반올림 오차가 있으면 이 방법은 믿을 수 없습니다. 작은 피벗을 버리는 것도 답이 아닙니다.
책은 $\varepsilon$ 이 작을 때 다음 세 행렬을 예로 듭니다(교재 p.369).

$$
\begin{bmatrix} \varepsilon & 2\varepsilon \\ 1 & 2 \end{bmatrix}, \qquad
\begin{bmatrix} \varepsilon & 1 \\ 0 & 0 \end{bmatrix}, \qquad
\begin{bmatrix} \varepsilon & 1 \\ \varepsilon & 1 + \varepsilon \end{bmatrix}
$$

- 첫째 행렬은 랭크 1입니다. 그러나 반올림 오차가 작은 둘째 피벗을 만들 수 있습니다.
- 둘째 행렬은 작은 피벗이 하나 있습니다. 그래도 그 행을 무시할 수는 없습니다.
- 셋째 행렬은 피벗이 둘이고 랭크 2입니다. 그러나 유효 랭크는 1이어야 합니다.

$A^\top A$ 와 $AA^\top$ 는 $A$ 와 랭크가 같고, 그 고유값인 $\sigma_i^2$ 는 오해를 주지 않습니다.
데이터의 정확도에 맞춰 $10^{-6}$ 같은 허용치를 정하고, 그보다 큰 특이값을 셉니다. 그 수가 **유효 랭크**입니다. 위 세 행렬의 유효 랭크는 모두 1입니다.

### 응용 3: 극분해

복소수는 $z = re^{i\theta}$ 로 쓸 수 있습니다. SVD는 이 극형식을 행렬로 확장합니다.

$$
A = U\Sigma V^\top = (UV^\top)(V\Sigma V^\top) = Q S
$$

모든 실수 정사각 행렬은 직교 행렬 $Q$ 와 대칭인 양의 준정부호 행렬 $S$ 의 곱입니다. $A$ 가 가역이면 $S$ 는 양의 정부호입니다.
$S^2 = A^\top A$ 이므로 $S$ 는 $A^\top A$ 의 양의 정부호 제곱근이고, $Q = AS^{-1}$ 입니다.
순서를 바꾼 $A = S'Q$ 에서 $S'$ 는 $AA^\top$ 의 제곱근입니다. $Q$ 는 같고 $S$ 만 바뀝니다. 책의 예시 3과 4(교재 p.370)는 다음과 같습니다.

$$
\begin{bmatrix} 1 & -2 \\ 3 & -1 \end{bmatrix}
= \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 3 & -1 \\ -1 & 2 \end{bmatrix}
= \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}
$$

연속체 역학에서는 변형을 회전 $Q$ 와 늘이기 $S$ 로 나눕니다. 재료는 회전에서 변형을 느끼지 않습니다. 탄성 에너지를 저장하는 것은 $S$ 입니다.

### 응용 4: 유사 역행렬과 최소 노름 최소제곱

$A$ 의 열이 종속이면 $A^\top A$ 가 가역이 아니므로 정규 방정식의 해 $\hat{x}$ 가 하나로 정해지지 않습니다.
책은 그중 **길이가 가장 짧은 해** $x^+$ 를 최선의 해로 고릅니다.

책의 예시 5는 대각 행렬입니다.

$$
\begin{bmatrix} \sigma_1 & 0 & 0 & 0 \\ 0 & \sigma_2 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix} \hat{x} = \begin{bmatrix} b_1 \\ b_2 \\ b_3 \end{bmatrix}
\quad \Longrightarrow \quad
x^+ = \begin{bmatrix} b_1/\sigma_1 \\ b_2/\sigma_2 \\ 0 \\ 0 \end{bmatrix}
$$

셋째 방정식 $0 = b_3$ 의 오차는 줄일 수 없습니다. $\hat{x}_3$, $\hat{x}_4$ 는 임의이므로 길이를 줄이기 위해 0으로 둡니다.
일반적으로 $\Sigma^+$ 는 $n \times m$ 이고, 대각선에 $1/\sigma_1, \dots, 1/\sigma_r$ 이 있습니다. $(\Sigma^+)^+ = \Sigma$ 입니다.

일반 행렬에서 최단 해는 항상 행 공간에 있습니다. $\hat{x} = x_r + x_n$ 으로 나누면 다음 세 가지가 성립합니다.

1. 행 공간 성분 $x_r$ 도 $A^\top A \hat{x} = A^\top b$ 를 만족합니다. $Ax_n = 0$ 이기 때문입니다.
2. $\lVert \hat{x} \rVert^2 = \lVert x_r \rVert^2 + \lVert x_n \rVert^2$ 이므로 $x_n = 0$ 일 때 가장 짧습니다.
3. 모든 해는 같은 $x_r$ 을 가집니다. 그 벡터가 $x^+$ 입니다.

$$
A^+ = V \Sigma^+ U^\top, \qquad x^+ = A^+ b
$$

$A^+$ 는 열 공간의 $u_i$ 를 행 공간의 $v_i / \sigma_i$ 로 되돌리고, 왼쪽 영공간을 0으로 보냅니다. $A$ 의 행 공간은 $A^+$ 의 열 공간입니다.
증명은 $\lVert Ax - b \rVert = \lVert \Sigma V^\top x - U^\top b \rVert$ 에서 $y = V^\top x$ 로 바꾸면 됩니다. 대각 문제의 최선 해는 $y^+ = \Sigma^+ U^\top b$ 이고, $x^+ = Vy^+$ 입니다.

??? note "수식 배경과 전개: 왜 유사 역행렬 $x^+ = V \Sigma^+ U^\top b$ 가 최단 길이 최소제곱 해인가?"

    **기호와 배경**

    - $A^+$ (**유사 역행렬, pseudoinverse**): 역행렬이 없는 직사각 행렬이나 특이 행렬에 대해 역행렬과 가장 가까운 역할을 수행하도록 만든 $n \times m$ 행렬입니다.
    - $\Sigma^+$: $m \times n$ 행렬 $\Sigma$ 를 전치($n \times m$)하고, $0$ 이 아닌 특이값 $\sigma_1, \dots, \sigma_r$ 만 역수 $1/\sigma_i$ 로 바꾼 행렬입니다(원래 $0$ 이던 자리는 $1/0$ 을 하지 않고 그대로 $0$ 으로 둡니다).
    - $\hat{x}$, $x^+$: 오차 $\lVert Ax - b \rVert$ 를 최소화하는 최소제곱 해들($\hat{x}$)이 여러 개일 때, 그중 벡터 길이 $\lVert x \rVert$ 까지 가장 짧은 유일한 해가 $x^+$ 입니다.
    - 데이터가 과잉 결정(방정식이 너무 많음)이면서 동시에 중복 열이 있어 해가 하나로 정해지지 않는 일반적인 상황에서도 유일하고 안정적인 해를 구하기 위해 유도합니다.

    **단계별 전개**

    1. 직교 행렬 $U^\top$ 은 벡터를 회전만 시킬 뿐 길이를 바꾸지 않으므로($\lVert U^\top z \rVert = \lVert z \rVert$), 최소화할 제곱 오차에 $A = U \Sigma V^\top$ 를 넣고 $U^\top$ 을 곱해도 값이 같습니다.

    $$
    \lVert Ax - b \rVert^2 = \lVert U \Sigma V^\top x - b \rVert^2 = \lVert U^\top (U \Sigma V^\top x - b) \rVert^2 = \lVert \Sigma (V^\top x) - U^\top b \rVert^2
    $$

    2. 새 변수 $y = V^\top x$ 와 $b' = U^\top b$ 로 치환합니다. $V$ 역시 직교 행렬이므로 해의 길이도 $\lVert x \rVert = \lVert Vy \rVert = \lVert y \rVert$ 로 보존됩니다. 이제 대각 행렬 $\Sigma$ 덕분에 제곱 오차가 성분별로 깔끔하게 쪼개집니다.

    $$
    \lVert \Sigma y - b' \rVert^2 = \sum_{i=1}^r (\sigma_i y_i - b'_i)^2 + \sum_{i=r+1}^m (b'_i)^2
    $$

    3. 뒤쪽 합 $\sum_{i=r+1}^m (b'_i)^2$ 에는 $y$ 가 전혀 들어 있지 않으므로 어떻게 해도 줄일 수 없는 고정 오차입니다. 앞쪽 합을 $0$ 으로 만들려면 $i = 1, \dots, r$ 에 대해 반드시 $y_i = b'_i / \sigma_i$ 를 택해야 합니다.
    4. 반면 $y_{r+1}, \dots, y_n$ 은 $\Sigma$ 의 $0$ 열들과 곱해져 오차 식에 아무 영향도 주지 못합니다. 그러면서도 전체 길이 제곱 $\lVert y \rVert^2 = y_1^2 + \cdots + y_n^2$ 은 키우므로, 가장 짧은 해를 얻으려면 $y_{r+1} = \cdots = y_n = 0$ 으로 두어야 합니다.
    5. 이를 행렬 표기로 모으면 $y^+ = \Sigma^+ b' = \Sigma^+ U^\top b$ 이고, $x = Vy$ 로 되돌리면 $x^+ = V \Sigma^+ U^\top b = A^+ b$ 가 됩니다.

    직관적으로, 오차도 남고 해가 무한히 많은 방정식도 SVD 좌표계로 옮겨 보면 해결 가능한 축만 $1/\sigma_i$ 로 풀고, 손댈 수 없는 오차와 남아도는 자유도는 깔끔히 $0$ 으로 끄는 것이 최단 길이 최소제곱 해입니다.

    - **관련 기초 문서**: [3. 직교성](03-orthogonality.md), [1. 선형 회귀](../../ai/d2l/01-linear-regression.md), [수치해석과 컴퓨터 산술](../numerical-analysis/index.md)

책의 예시 6(교재 p.372)은 방정식 하나 $-x_1 + 2x_2 + 2x_3 = 18$ 입니다. 해는 평면 전체입니다.
최단 해는 행 공간, 즉 $(-1, 2, 2)$ 의 배수이고 $x^+ = (-2, 4, 4)$ 입니다. $(-2, 5, 3)$ 같은 다른 해는 영공간 성분을 가지므로 더 깁니다.
$A = [-1\ 2\ 2]$ 의 SVD는 $\sigma_1 = 3$ 이고, 유사 역행렬은 다음과 같습니다.

$$
A^+ = \frac19 \begin{bmatrix} -1 \\ 2 \\ 2 \end{bmatrix}, \qquad A^+ [18] = \begin{bmatrix} -2 \\ 4 \\ 4 \end{bmatrix}
$$

!!! tip "딥러닝과의 연결"

    - **LoRA**: 미세 조정의 가중치 갱신 $\Delta W$ 가 낮은 유효 랭크를 가진다고 가정하고 $\Delta W = BA$ 만 학습합니다. 에카르트-영 정리는 랭크 $r$ 로 자를 때 남는 오차가 $\sigma_{r+1}$ 이후의 특이값으로 결정됨을 알려 줍니다.
    - **PCA**: 중심화한 데이터 행렬의 SVD에서 $v_1, \dots, v_k$ 가 주성분 방향입니다.
    - **스펙트럼 정규화**: GAN의 판별자는 가중치를 $\sigma_1(W)$ 로 나누어 립시츠 상수를 제한합니다.

## 6.4 최소 원리 (6.4절)

### 에너지 최소화로 $Ax = b$ 풀기

$A$ 가 양의 정부호일 때 다음 2차 함수를 생각합니다.

$$
P(x) = \frac12 x^\top A x - x^\top b
$$

!!! note "6H 최소 원리"

    $A$ 가 대칭이고 양의 정부호이면 $P(x) = \tfrac12 x^\top A x - x^\top b$ 는 $Ax = b$ 인 점에서 최소입니다.
    그 점에서 $P_{\min} = -\tfrac12 b^\top A^{-1} b$ 입니다.

$P$ 의 그래디언트는 $Ax - b$ 입니다. $Ax = b$ 이면 임의의 $y$ 에 대해 다음이 성립합니다.

$$
P(y) - P(x) = \frac12 (y - x)^\top A (y - x) \ge 0
$$

$A$ 가 양의 정부호이므로 등호는 $y = x$ 에서만 성립합니다.

??? note "수식 배경과 전개: $P(x) = \frac{1}{2} x^\top A x - x^\top b$ 의 최솟값이 $Ax = b$ 인 이유"

    **기호와 배경**

    - $P(x)$: 계의 전체 에너지(또는 목적 함수)입니다. $\frac{1}{2} x^\top A x$ 는 탄성·내부 에너지에, $-x^\top b$ 는 외부에서 가한 힘 $b$ 가 한 일의 음수에 해당합니다.
    - $\operatorname{grad} P$ (또는 $\nabla P$): 각 변수 $x_1, \dots, x_n$ 으로 편미분해 모은 기울기(**그래디언트**) 벡터입니다.
    - $P_{\min}$: 함수 $P(x)$ 가 취할 수 있는 가장 작은 최솟값입니다.
    - 미적분에서 1변수 2차 함수 $\frac{1}{2}ax^2 - bx$ ($a > 0$)의 꼭짓점이 미분 $ax - b = 0$ 인 지점인 것과 똑같이, 연립방정식 $Ax = b$ 를 푸는 일이 곧 에너지 $P(x)$ 를 최소화하는 일과 같음을 보입니다.

    **단계별 전개**

    1. $Ax = b$ 를 만족하는 해 $x$ 와 임의의 다른 점 $y$ 에서의 에너지 차이 $P(y) - P(x)$ 를 직접 계산해 봅니다.

    $$
    P(y) - P(x) = \left(\frac12 y^\top A y - y^\top b\right) - \left(\frac12 x^\top A x - x^\top b\right)
    $$

    2. 여기서 $b = Ax$ 를 대입합니다. 이때 $A$ 가 대칭 행렬($A^\top = A$)이므로 스칼라인 $y^\top A x$ 를 전치해도 값이 같아 $y^\top A x = (y^\top A x)^\top = x^\top A^\top y = x^\top A y$ 가 됩니다.

    $$
    -y^\top b + x^\top b = -y^\top A x + x^\top A x = -\frac12 y^\top A x - \frac12 x^\top A y + x^\top A x
    $$

    3. 위 식을 모두 합쳐 인수분해하면 정확한 완전제곱 차이 꼴이 나타납니다.

    $$
    P(y) - P(x) = \frac12 \left( y^\top A y - y^\top A x - x^\top A y + x^\top A x \right) = \frac12 (y - x)^\top A (y - x)
    $$

    4. $A$ 가 양의 정부호이므로 $y - x \neq 0$ 이면 $(y - x)^\top A (y - x) > 0$, 즉 $P(y) > P(x)$ 가 항상 성립합니다. 따라서 $x = A^{-1}b$ 가 유일한 전역 최솟점입니다.
    5. 최솟값 $P_{\min}$ 은 $P(x)$ 에 $Ax = b$ 와 $x = A^{-1}b$ 를 대입해 얻습니다.

    $$
    P_{\min} = \frac12 x^\top (Ax) - x^\top b = \frac12 x^\top b - x^\top b = -\frac12 x^\top b = -\frac12 b^\top (A^{-1})^\top b = -\frac12 b^\top A^{-1} b
    $$

    직관적으로, 양의 정부호 행렬 $A$ 는 모든 방향으로 위로 휜 그릇을 만들며, 기울기가 $0$ 이 되는 그릇의 맨 바닥 지점이 정확히 $Ax = b$ 의 해입니다.

    - **관련 기초 문서**: [볼록 최적화](../convex-optimization/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [9. 최적화 알고리즘](../../ai/d2l/09-optimization.md)
책의 예시 1은 $P(x) = x_1^2 - x_1x_2 + x_2^2 - b_1x_1 - b_2x_2$ 입니다. 편미분을 0으로 두면 $\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix} x = b$ 가 나옵니다.
응용에서 $\tfrac12 x^\top A x$ 는 내부 에너지이고 $-x^\top b$ 는 외부 일입니다. 계는 전체 에너지가 최소인 $x = A^{-1}b$ 로 갑니다.

### 제약 조건이 있는 최소화

$P(x)$ 를 최소화하되 제약 조건 $Cx = d$ ($\ell$ 개 방정식)를 추가합니다. 미지수 $\ell$ 개가 더 필요합니다.
이 새 미지수 $y$ 를 **라그랑주 승수**라고 부르고, 라그랑주 함수를 만듭니다.

$$
L(x, y) = P(x) + y^\top (Cx - d) = \tfrac12 x^\top A x - x^\top b + x^\top C^\top y - y^\top d
$$

$L$ 의 도함수를 0으로 두면 $n + \ell$ 개 미지수에 대한 $n + \ell$ 개 방정식이 나옵니다.

$$
\frac{\partial L}{\partial x} = 0:\ Ax + C^\top y = b, \qquad \frac{\partial L}{\partial y} = 0:\ Cx = d
$$

$y$ 는 제약 때문에 최솟값이 얼마나 커지는지를 알려 줍니다. $P_{C/\min} = P_{\min} + \tfrac12 y^\top (CA^{-1}b - d) \ge P_{\min}$ 입니다.

책의 예시 2(교재 p.378)는 $P = \tfrac12 x_1^2 + \tfrac12 x_2^2$ 를 직선 $c_1x_1 + c_2x_2 = d$ 위에서 최소화합니다.

$$
y = \frac{-d}{c_1^2 + c_2^2}, \qquad x = \frac{d}{c_1^2 + c_2^2} (c_1, c_2), \qquad P_{C/\min} = \frac12 \frac{d^2}{c_1^2 + c_2^2} = -\tfrac12 y d
$$

직선이 $2x_1 - x_2 = 5$ 이면 해는 $x = (2, -1)$ 입니다. 이 문제는 직선 위에서 원점에 가장 가까운 점을 찾는 문제이고, 답은 직선에 수직입니다.

### 최소제곱 다시 보기

최소제곱은 제곱 오차 $E^2 = \lVert Ax - b \rVert^2$ 을 최소화합니다.

$$
E^2 = x^\top A^\top A x - 2x^\top A^\top b + b^\top b
$$

$P(x)$ 와 비교하면 $A$ 가 $A^\top A$ 로, $b$ 가 $A^\top b$ 로 바뀌고 상수 $b^\top b$ 가 더해집니다. 상수는 최소점에 영향이 없습니다.
따라서 최소점은 정규 방정식 $A^\top A \hat{x} = A^\top b$ 의 해입니다.

### 레일리 몫

$Ax = \lambda x$ 와 동치인 최소화 문제는 2차 함수일 수 없습니다. 2차 함수의 도함수는 선형이지만 고유값 문제는 비선형이기 때문입니다.
따라서 2차 형식을 다른 2차 형식으로 나눕니다. 대칭 행렬 $A$ 의 **레일리 몫**은 다음과 같습니다.

$$
R(x) = \frac{x^\top A x}{x^\top x}
$$

!!! note "6I 레일리 원리"

    레일리 몫의 최솟값은 가장 작은 고유값 $\lambda_1$ 이고, 첫째 고유벡터 $x_1$ 에서 얻습니다.

$x = Qy$ 로 쓰면 $R(x) = (\lambda_1 y_1^2 + \cdots + \lambda_n y_n^2)/(y_1^2 + \cdots + y_n^2)$ 이며, 이는 고유값의 가중 평균입니다. 따라서 다음 부등식이 성립합니다.

$$
\lambda_1 \le R(x) \le \lambda_n
$$

최솟값 $\lambda_1$ 은 $x = x_1$ 에서, 최댓값 $\lambda_n$ 은 $x = x_n$ 에서 나옵니다.

??? note "수식 배경과 전개: 레일리 몫 $R(x) = \frac{x^\top A x}{x^\top x}$ 가 왜 항상 $\lambda_1$ 과 $\lambda_n$ 사이에 있을까?"

    **기호와 배경**

    - $R(x)$ (**레일리 몫, Rayleigh quotient**): $0$ 이 아닌 벡터 $x$ 를 넣었을 때 대칭 행렬 $A$ 가 그 방향으로 얼마나 늘리는지 평균 배율을 재는 비율입니다. $x$ 에 상수 $k$ 를 곱해도 분자와 분모가 모두 $k^2$ 배 되어 약분되므로, $R(x)$ 는 $x$ 의 길이가 아니라 **방향**에만 의존합니다.
    - $y = Q^\top x$: 스펙트럼 정리 $A = Q \Lambda Q^\top$ 의 직교 행렬 $Q$ 를 이용해 원래 벡터 $x$ 를 고유벡터 좌표계로 회전시켜 표현한 새 좌표 벡터입니다($x = Qy$).
    - $\lambda_1 \le \lambda_2 \le \cdots \le \lambda_n$: 크기 순서대로 정렬한 대칭 행렬 $A$ 의 실수 고유값들입니다($\lambda_1$ 이 최솟값, $\lambda_n$ 이 최댓값).
    - $Ax = \lambda x$ 라는 비선형 문제를 2차 형식의 비율 최적화로 바꾸어, 최소·최대 고유값의 기하적 의미를 찾고 근사값을 구하기 위해 사용합니다.

    **단계별 전개**

    1. 분자 $x^\top A x$ 에 $A = Q \Lambda Q^\top$ 를 대입하고 $y = Q^\top x$ ($y^\top = x^\top Q$)로 치환합니다.

    $$
    x^\top A x = x^\top Q \Lambda Q^\top x = (Q^\top x)^\top \Lambda (Q^\top x) = y^\top \Lambda y = \lambda_1 y_1^2 + \lambda_2 y_2^2 + \cdots + \lambda_n y_n^2
    $$

    2. 분모 $x^\top x$ 역시 $x = Qy$ 와 직교성 $Q^\top Q = I$ 를 이용해 $y$ 로 바꿉니다.

    $$
    x^\top x = (Qy)^\top (Qy) = y^\top Q^\top Q y = y^\top y = y_1^2 + y_2^2 + \cdots + y_n^2
    $$

    3. 따라서 레일리 몫은 각 고유값 $\lambda_i$ 에 음이 아닌 가중치 $y_i^2 \ge 0$ 을 곱해 평균 낸 값이 됩니다. 모든 $i$ 에 대해 $\lambda_1 \le \lambda_i \le \lambda_n$ 이므로 다음 부등식이 성립합니다.

    $$
    \lambda_1 (y_1^2 + \cdots + y_n^2) \le \lambda_1 y_1^2 + \cdots + \lambda_n y_n^2 \le \lambda_n (y_1^2 + \cdots + y_n^2)
    $$

    4. $x \neq 0$ 이므로 분모 $y_1^2 + \cdots + y_n^2 > 0$ 으로 양변을 나누면 $\lambda_1 \le R(x) \le \lambda_n$ 을 얻습니다. $x = x_1$ ($y = (1, 0, \dots, 0)$)일 때 정확히 $\lambda_1$, $x = x_n$ ($y = (0, \dots, 0, 1)$)일 때 정확히 $\lambda_n$ 이 됩니다.

    직관적으로, 레일리 몫은 행렬의 고유값들에 가중치를 매겨 구한 가중 평균이므로, 어떤 방향을 골라도 가장 작은 고유값보다 작아지거나 가장 큰 고유값보다 커질 수 없습니다.

    - **관련 기초 문서**: [5. 고유값과 고유벡터](05-eigenvalues.md), [볼록 최적화](../convex-optimization/index.md)
기하로 보면 $x^\top A x = 1$ 위에서 $\lVert x \rVert$ 를 최대로 하는 점, 즉 타원체의 장축 끝을 찾는 문제입니다.

$x = (1, 0, \dots, 0)$ 이면 $R(x) = a_{11}$ 입니다. 따라서 **대칭 행렬의 대각 성분은 모두 $\lambda_1$ 과 $\lambda_n$ 사이에 있습니다.**

### 고유값의 엇갈림

중간 고유벡터 $x_2, \dots, x_{n-1}$ 은 레일리 몫의 안장점입니다. 중간 고유값은 제약 조건이 있는 최소화로 다룹니다.

!!! note "6J"

    $x^\top x_1 = 0$ 이라는 제약 아래에서 $R(x)$ 의 최솟값은 $\lambda_2$ 입니다.
    다른 제약 $x^\top v = 0$ 아래에서의 최솟값은 $\lambda_2$ 를 넘지 않습니다.

즉 $\lambda_2$ 는 모든 $v$ 에 대한 "제약된 최솟값"의 최댓값입니다. 이것을 **최대-최소 원리**라고 부릅니다.
일반적으로 $j$ 차원 부분 공간 $S_j$ 에 대해 다음이 성립합니다.

$$
\lambda_{j+1} = \max_{S_j} \left[ \min_{x \perp S_j} R(x) \right], \qquad
\lambda_{n-j} = \min_{S_j} \left[ \max_{x \perp S_j} R(x) \right]
$$

책의 예시 3(교재 p.381)은 마지막 행과 열을 지운 행렬을 비교합니다.

$$
A = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix} \ \to\ B = \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}
$$

$A$ 의 고유값은 $2 - \sqrt2, 2, 2 + \sqrt2$ 이고 $B$ 의 고유값은 $1, 3$ 입니다. 둘은 서로 엇갈립니다.

$$
\lambda_1(A) \le \lambda_1(B) \le \lambda_2(A) \le \lambda_2(B) \le \cdots \le \lambda_{n-1}(B) \le \lambda_n(A)
$$

원점을 지나는 평면으로 타원체를 자릅니다. 그 단면을 생각하면 됩니다. 단면의 장축은 원래 장축보다 길지 않고, 원래 둘째 축보다 짧지 않습니다.
역학에서는 질량 하나를 평형 위치에 고정하면 가장 낮은 진동수가 올라가지만 $\lambda_2$ 를 넘지 않습니다.

일반화된 문제 $Ax = \lambda Mx$ ($M$ 양의 정부호)에서도 같은 원리가 성립합니다. 레일리 몫의 분모가 $x^\top M x$ 로 바뀝니다.

## 6.5 유한 요소법 (6.5절)

### 레일리-리츠 방법

6.4절의 두 원리를 미분 방정식에 적용합니다. $-u'' = f$ ($u(0) = u(1) = 0$)는 다음 에너지의 최소화 문제입니다.

$$
P(v) = \frac12 \int_0^1 v(-v'')\, dx - \int_0^1 v f\, dx = \int_0^1 \left[ \frac12 (v')^2 - v f \right] dx
$$

둘째 등호는 부분 적분입니다. 경계항 $vv'$ 는 양 끝에서 0입니다. $\int (v')^2 dx$ 는 $x^\top A x$ 처럼 양수이므로 최소가 존재합니다.

무한 차원에서 최소화하는 대신, **시험 함수** $V_1, \dots, V_n$ 의 일차 결합 $V = y_1 V_1 + \cdots + y_n V_n$ 안에서 최소화합니다.
그러면 $P(V) = \tfrac12 y^\top A y - y^\top b$ 가 되고, 최소점은 $Ay = b$ 의 해입니다.

$$
A_{ij} = \int_0^1 V_i' V_j'\, dx, \qquad b_j = \int_0^1 V_j f\, dx
$$

레일리-리츠 방법은 세 단계입니다.

1. 시험 함수 $V_1, \dots, V_n$ 을 고릅니다.
2. 계수 $A_{ij}$ 와 $b_j$ 를 계산합니다.
3. $Ay = b$ 를 풀어 $U(x) = y_1 V_1(x) + \cdots + y_n V_n(x)$ 를 얻습니다.

모든 것은 1단계에 달려 있습니다. 시험 함수가 단순해야 계산할 수 있고, 그 결합이 참해에 가까워야 쓸모가 있습니다.
유한 요소법의 핵심은 **조각별 다항식**을 시험 함수로 쓰는 데 있습니다.

### 선형 유한 요소: 모자 함수

가장 단순한 요소는 조각별 일차 함수입니다. 내부 격자점 $x_j = jh$ 에서 **모자 함수**(hat function) $V_j$ 는 1이고, 다른 격자점에서 0입니다.
$V_j'$ 는 $x_j$ 왼쪽 구간에서 $1/h$, 오른쪽 구간에서 $-1/h$ 입니다. 따라서 다음과 같습니다.

$$
A_{ii} = \int \left(\tfrac1h\right)^2 + \int \left(-\tfrac1h\right)^2 = \frac2h, \qquad A_{i, i \pm 1} = \int \left(\tfrac1h\right)\left(-\tfrac1h\right) = -\frac1h
$$

이웃하지 않은 모자 함수는 겹치지 않으므로 **강성 행렬** $A$ 는 삼중 대각 행렬입니다.

$$
A = \frac{1}{h} \begin{bmatrix} 2 & -1 & & \\ -1 & 2 & \ddots & \\ & \ddots & \ddots & -1 \\ & & -1 & 2 \end{bmatrix}
$$

1장에서 유한 차분으로 얻은 행렬과 같은 모양입니다. 오른쪽 $b_j$ 는 다릅니다. 유한 차분은 $f(x_j)$ 값을 쓰지만, 유한 요소는 $x_j$ 주변에서 $f$ 의 평균을 씁니다.
유한 요소법은 불규칙한 격자 위에서 정확한 차분 방정식을 체계적으로 만드는 방법으로 볼 수 있습니다. 2차원·3차원 영역에도 자연스럽게 확장됩니다.

### 예시

책의 예시 1(교재 p.387)은 $-u'' = 2$, $u(0) = u(1) = 0$ 입니다. 참해는 $u(x) = x - x^2$ 입니다.
구간 3개, 모자 함수 2개를 씁니다. $h = \tfrac13$ 입니다. $b_j$ 는 넓이가 $\tfrac13$ 인 모자의 2배입니다.

$$
A = 3 \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}, \qquad b = \begin{bmatrix} 2/3 \\ 2/3 \end{bmatrix}, \qquad y = \begin{bmatrix} 2/9 \\ 2/9 \end{bmatrix}
$$

$U(x) = \tfrac29 V_1 + \tfrac29 V_2$ 는 격자점에서 $\tfrac29$ 입니다. 이 값은 참해 $u(\tfrac13) = \tfrac13 - \tfrac19 = \tfrac29$ 와 같습니다.
더 복잡한 예시에서는 격자점에서 정확하지 않지만 매우 가깝습니다.

### 고유값 문제

레일리-리츠 방법은 고유값 문제에도 씁니다. $-u'' = \lambda u$, $u(0) = u(1) = 0$ 의 첫 고유함수는 $\sin \pi x$ 이고 $\lambda_1 = \pi^2$ 입니다.
시험 함수 안에서 레일리 몫을 최소화하면 행렬 문제가 됩니다.

$$
R(V) = \frac{\int_0^1 (V')^2 dx}{\int_0^1 V^2 dx} = \frac{y^\top A y}{y^\top M y}, \qquad M_{ij} = \int_0^1 V_i V_j\, dx
$$

이웃한 모자 함수가 겹치므로 **질량 행렬** $M$ 도 삼중 대각이고 $I$ 가 아닙니다. 따라서 일반화된 고유값 문제 $Ay = \lambda M y$ 가 나옵니다.
시험 함수의 범위가 좁으므로 근사 최솟값 $\Lambda_1$ 은 참값 $\pi^2$ 보다 크거나 같습니다. 두 값은 가깝습니다.
정적 문제와 같이 세 단계입니다. $V_j$ 를 고르고, $A$ 와 $M$ 을 계산하고, $Ay = \lambda M y$ 를 풉니다.

## 정리

| 개념 | 핵심 |
| --- | --- |
| 극소 판정 | 헤시안이 양의 정부호이면 극소입니다. 2변수에서는 $a > 0$, $ac > b^2$ 입니다. |
| 완전제곱 | 완전제곱은 소거와 같습니다. 피벗은 제곱 밖, 승수는 제곱 안에 있습니다. |
| 양의 정부호 판정 | $x^\top A x > 0$, 고유값, 왼쪽 위 행렬식, 피벗, $R^\top R$ 의 다섯 조건이 동치입니다. |
| 준정부호 | 등호를 허용하고, 행렬식 판정은 모든 주 부분 행렬에 적용합니다. |
| 타원체 | 주축은 고유벡터 방향이고, 반축 길이는 $1/\sqrt\lambda$ 입니다. 장축은 최소 고유값 방향입니다. |
| 관성 법칙 | $C^\top A C$ 는 고유값 부호의 개수를 보존합니다. 피벗의 부호와 고유값의 부호가 일치합니다. |
| 일반화된 고유값 | $M$ 이 양의 정부호이면 $Ax = \lambda Mx$ 는 $Ax = \lambda x$ 처럼 행동하고, 고유벡터는 $M$-직교합니다. |
| SVD | $A = U\Sigma V^\top$ 이며, 네 부분 공간의 정규 직교 기저를 줍니다. |
| SVD 응용 | 이미지 압축, 유효 랭크, 극분해 $A = QS$, 유사 역행렬 $A^+ = V\Sigma^+U^\top$ 입니다. |
| 최소 원리 | $Ax = b$ 는 $\tfrac12 x^\top A x - x^\top b$ 의 최소점입니다. 제약은 라그랑주 승수로 다룹니다. |
| 레일리 몫 | 최솟값과 최댓값이 각각 최소·최대 고유값입니다. 부분 행렬의 고유값은 엇갈립니다. |
| 유한 요소법 | 모자 함수로 레일리-리츠를 적용하면 삼중 대각 강성 행렬 $A$ 와 질량 행렬 $M$ 이 나옵니다. |
