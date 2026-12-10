---
title: 2. 벡터 함수와 야코비안 행렬
tags:
  - math
  - matrix-calculus
---

# 2. 벡터 함수와 야코비안 행렬

[1. 스칼라와 편미분, 그래디언트](01-scalar-partial-derivatives.md)에서는 여러 개의 입력 변수를 받아 단 하나의 스칼라를 출력하는 함수 $f: \mathbb{R}^n \to \mathbb{R}$ 와 그 그래디언트(gradient)를 살펴보았다. 그러나 신경망의 은닉층(hidden layer)이나 어텐션(attention) 블록은 입력 벡터 $\mathbf{x} \in \mathbb{R}^n$ 을 받아 또 다른 출력 벡터 $\mathbf{y} \in \mathbb{R}^m$ 을 내놓는다.

출력 성분이 여러 개이고 입력 성분도 여러 개일 때, 각 출력 성분이 각 입력 성분에 대해 얼마나 민감하게 변하는지를 빠짐없이 표로 정리하면 $m \times n$ 크기의 행렬이 된다. 이 행렬이 <strong>야코비안 행렬(Jacobian matrix)</strong>이며, 다변수 함수의 국소적인 1차 선형 근사(linear approximation)를 담당하는 핵심 도구다.

!!! info "원문과 자료"
    - Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* (arXiv:1802.01528), Sections 2–3 ([PDF 원문](https://arxiv.org/pdf/1802.01528))
    - Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning*, Chapter 5: Vector Calculus, Sections 5.2–5.3 ([공식 사이트 및 PDF](https://mml-book.github.io/))

## 2.1 벡터-스칼라 함수와 벡터-벡터 함수의 미분

미분 대상 함수의 입력 차원과 출력 차원에 따라 미분 결과의 형태가 달라진다. 딥러닝과 선형대수에서 마주치는 네 가지 기본 조합은 다음과 같다.

| 입력 $\to$ 출력 | 함수 표기 | 미분의 이름과 형태 | 딥러닝 예시 |
| --- | --- | --- | --- |
| 스칼라 $\to$ 스칼라 | $f: \mathbb{R} \to \mathbb{R}$ | 도함수(스칼라) | 활성화 함수 $\sigma(z)$ |
| 스칼라 $\to$ 벡터 | $\mathbf{f}: \mathbb{R} \to \mathbb{R}^m$ | 도함수 벡터($m$차원) | 학습률 $t$ 에 따른 파라미터 궤적 |
| 벡터 $\to$ 스칼라 | $f: \mathbb{R}^n \to \mathbb{R}$ | 그래디언트($n$차원) | 손실 함수 $L(\mathbf{w})$ |
| 벡터 $\to$ 벡터 | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | 야코비안 행렬($m \times n$) | 신경망 선형층·활성화층 $\mathbf{h}(\mathbf{x})$ |

벡터를 출력하는 함수 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ 는 사실 $m$ 개의 스칼라 출력 함수를 세로로 쌓아 둔 것에 불과하다.

$$
\mathbf{f}(\mathbf{x}) = \begin{bmatrix} f_1(x_1, \dots, x_n) \\ f_2(x_1, \dots, x_n) \\ \vdots \\ f_m(x_1, \dots, x_n) \end{bmatrix} \in \mathbb{R}^m
$$

여기서 $\mathbf{x} = [x_1, x_2, \dots, x_n]^\top \in \mathbb{R}^n$ 은 입력 열벡터이고, $f_i: \mathbb{R}^n \to \mathbb{R}$ 는 $i$ 번째 출력 성분을 계산하는 스칼라 함수이다.

- **스칼라 입력 $\to$ 벡터 출력** ($\mathbf{f}: \mathbb{R} \to \mathbb{R}^m$)의 미분은 각 성분 함수를 스칼라 변수 $t$ 로 미분하여 모은 벡터다.

$$
\frac{d\mathbf{f}}{dt} = \begin{bmatrix} \frac{df_1}{dt} \\ \frac{df_2}{dt} \\ \vdots \\ \frac{df_m}{dt} \end{bmatrix} \in \mathbb{R}^m
$$

- **벡터 입력 $\to$ 스칼라 출력** ($f: \mathbb{R}^n \to \mathbb{R}$)의 미분은 각 입력 변수 $x_j$ 에 대한 편미분을 모은 그래디언트다.

$$
\nabla_{\mathbf{x}} f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n
$$

이제 출력 성분 $f_1, \dots, f_m$ 각각에 대해 입력 변수 $x_1, \dots, x_n$ 로 편미분을 수행하면, 총 $m \times n$ 개의 편미분 계수가 얻어진다. 이를 행렬로 체계화한 것이 야코비안 행렬이다.

## 2.2 야코비안 행렬의 구조

함수 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ 의 모든 편미분 $\frac{\partial f_i}{\partial x_j}$ 이 존재할 때, **야코비안 행렬(Jacobian matrix)** $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n}$ 은 다음과 같이 정의한다.

$$
\mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \frac{\partial \mathbf{f}(\mathbf{x})}{\partial \mathbf{x}} = \begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \cdots & \frac{\partial f_1}{\partial x_n} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \cdots & \frac{\partial f_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_m}{\partial x_1} & \frac{\partial f_m}{\partial x_2} & \cdots & \frac{\partial f_m}{\partial x_n}
\end{bmatrix}
$$

즉, $(i, j)$ 번째 성분은 $i$ 번째 출력 $f_i$ 를 $j$ 번째 입력 $x_j$ 로 편미분한 값이다.

$$
\left[\mathbf{J}_{\mathbf{f}}(\mathbf{x})\right]_{ij} = \frac{\partial f_i(\mathbf{x})}{\partial x_j} \quad (i = 1, \dots, m,\; j = 1, \dots, n)
$$

야코비안 행렬을 행(row) 관점과 열(column) 관점으로 나누어 읽으면 구조가 훨씬 선명해진다.

- **행 관점**: $i$ 번째 행은 스칼라 함수 $f_i$ 의 그래디언트를 가로로 눕힌 전치 벡터 $(\nabla_{\mathbf{x}} f_i(\mathbf{x}))^\top \in \mathbb{R}^{1 \times n}$ 이다.
- **열 관점**: $j$ 번째 열은 입력의 $j$ 번째 성분 $x_j$ 만 미세하게 바꿀 때 전체 출력 벡터 $\mathbf{f}$ 가 어느 방향으로 얼마나 변하는지를 나타내는 벡터 $\frac{\partial \mathbf{f}}{\partial x_j} \in \mathbb{R}^m$ 이다.

??? note "수식 배경과 전개: 야코비안 행렬의 행과 열이 뜻하는 바"
    야코비안 행렬 $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 에서 행 인덱스 $i$ 와 열 인덱스 $j$ 의 역할을 혼동하지 않으려면 행렬-벡터 곱 $\mathbf{y}_{\text{lin}} = \mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\mathbf{v}$ 의 차원을 확인하면 된다.

    1. $\mathbf{v} \in \mathbb{R}^n$ 은 입력 공간 $\mathbb{R}^n$ 에서의 작은 변화(또는 방향) 벡터이고, 결과 $\mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\mathbf{v}$ 는 출력 공간 $\mathbb{R}^m$ 에서의 변화 벡터여야 한다.
    2. $m \times n$ 행렬에 $n \times 1$ 열벡터를 곱해야 $m \times 1$ 열벡터가 나오므로, 행의 개수는 반드시 출력 차원 $m$, 열의 개수는 반드시 입력 차원 $n$ 이어야 한다.
    3. 이 곱의 $i$ 번째 성분을 펼쳐 쓰면 다음과 같다.

    $$
    \left[\mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\mathbf{v}\right]_i = \sum_{j=1}^n \frac{\partial f_i}{\partial x_j} v_j = \left(\nabla_{\mathbf{x}} f_i(\mathbf{x})\right)^\top \mathbf{v}
    $$

    즉, $i$ 번째 행은 출력 $f_i$ 의 변화량을 계산하기 위해 입력 변화 $\mathbf{v}$ 와 내적(inner product)되는 계수들의 모임이다. 반대로 $\mathbf{v} = \mathbf{e}_j$ ($j$ 번째 성분만 $1$ 이고 나머지가 $0$ 인 표준 기저 벡터)를 대입하면 다음과 같다.

    $$
    \mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\mathbf{e}_j = \begin{bmatrix} \frac{\partial f_1}{\partial x_j} \\ \frac{\partial f_2}{\partial x_j} \\ \vdots \\ \frac{\partial f_m}{\partial x_j} \end{bmatrix} = \frac{\partial \mathbf{f}}{\partial x_j}
    $$

    따라서 $j$ 번째 열은 입력 $x_j$ 축 방향으로 단위 변화가 생겼을 때 출력 벡터 전체가 움직이는 속도 벡터를 뜻한다.

## 2.3 분자 레이아웃과 분모 레이아웃

행렬 미분 문헌을 읽을 때 가장 자주 혼란을 겪는 부분은 **전치(transpose) 규약**이다. 예를 들어 스칼라 함수 $f(\mathbf{x})$ 를 열벡터 $\mathbf{x} \in \mathbb{R}^n$ 로 미분한 $\frac{\partial f}{\partial \mathbf{x}}$ 를 $1 \times n$ 행벡터로 쓸지, $n \times 1$ 열벡터로 쓸지에 따라 두 가지 규약이 공존한다.

1. **분자 레이아웃 (Numerator layout / Jacobian formulation)**:
   분자($\mathbf{y} \in \mathbb{R}^m$)의 차원을 행에, 분모($\mathbf{x} \in \mathbb{R}^n$)의 차원을 열에 배치하여 $\frac{\partial \mathbf{y}}{\partial \mathbf{x}} \in \mathbb{R}^{m \times n}$ 으로 정의한다. *Mathematics for Machine Learning*(MML) 5장과 Parr & Howard의 기본 야코비안 정의가 이 방식을 사용한다.
   - 장점: $\mathbf{y} = \mathbf{A}\mathbf{x}$ 일 때 $\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \mathbf{A}$ 가 되고, 연쇄 법칙이 $\frac{\partial \mathbf{z}}{\partial \mathbf{x}} = \frac{\partial \mathbf{z}}{\partial \mathbf{y}}\frac{\partial \mathbf{y}}{\partial \mathbf{x}}$ 처럼 직관적인 왼쪽-오른쪽 순서로 깔끔하게 떨어진다.
   - 특징: 벡터-스칼라 함수($m=1$)의 미분 $\frac{\partial f}{\partial \mathbf{x}}$ 은 $1 \times n$ **행벡터**가 된다.

2. **분모 레이아웃 (Denominator layout / Hessian formulation)**:
   분모($\mathbf{x} \in \mathbb{R}^n$)의 차원을 행에, 분자($\mathbf{y} \in \mathbb{R}^m$)의 차원을 열에 배치하여 분자 레이아웃의 전치 행렬 $\left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^\top \in \mathbb{R}^{n \times m}$ 으로 정의한다.
   - 장점: 스칼라 손실 함수 $L(\mathbf{x})$ 를 미분한 $\frac{\partial L}{\partial \mathbf{x}}$ 이 입력 $\mathbf{x}$ 와 동일한 $n \times 1$ **열벡터**가 된다. 덕분에 경사 하강법 갱신식 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla_{\mathbf{x}} L$ 을 전치 기호 없이 쓸 수 있으며, PyTorch의 `x.grad` 도 항상 `x` 와 같은 형상(shape)을 가진다.

| 함수 형태 | 분자 레이아웃 ($\mathbf{y}$ 가 행, $\mathbf{x}$ 가 열) | 분모 레이아웃 ($\mathbf{x}$ 가 행, $\mathbf{y}$ 가 열) |
| --- | --- | --- |
| $y = f(x)$ ($\mathbb{R} \to \mathbb{R}$) | 스칼라 $\frac{dy}{dx}$ | 스칼라 $\frac{dy}{dx}$ |
| $\mathbf{y} = \mathbf{f}(x)$ ($\mathbb{R} \to \mathbb{R}^m$) | 열벡터 ($m \times 1$) | 행벡터 ($1 \times m$) |
| $y = f(\mathbf{x})$ ($\mathbb{R}^n \to \mathbb{R}$) | 행벡터 ($1 \times n$), 즉 $(\nabla_{\mathbf{x}} f)^\top$ | 열벡터 ($n \times 1$), 즉 $\nabla_{\mathbf{x}} f$ |
| $\mathbf{y} = \mathbf{f}(\mathbf{x})$ ($\mathbb{R}^n \to \mathbb{R}^m$) | 야코비안 $\mathbf{J}$ ($m \times n$) | 전치 야코비안 $\mathbf{J}^\top$ ($n \times m$) |
| $\mathbf{y} = \mathbf{A}\mathbf{x}$ ($\mathbf{A} \in \mathbb{R}^{m \times n}$) | $\mathbf{A}$ ($m \times n$) | $\mathbf{A}^\top$ ($n \times m$) |

이 교재에서는 두 레이아웃 사이의 혼동을 막기 위해 **야코비안 행렬 $\mathbf{J}_{\mathbf{f}}$ 는 항상 분자 레이아웃($m \times n$)** 으로 정의하고, **그래디언트 $\nabla_{\mathbf{x}} f$ 는 항상 열벡터($n \times 1$)** 로 표기한다. 따라서 $m = 1$ 일 때 두 표기는 다음과 같이 정확히 연결된다.

$$
\mathbf{J}_f(\mathbf{x}) = \frac{\partial f}{\partial \mathbf{x}} = \left(\nabla_{\mathbf{x}} f(\mathbf{x})\right)^\top \in \mathbb{R}^{1 \times n}
$$

??? note "수식 배경과 전개: 선형 변환 y = Ax 의 야코비안 유도 (분자·분모 레이아웃 비교)"
    행렬 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 과 열벡터 $\mathbf{x} \in \mathbb{R}^n$ 에 대해 선형 함수 $\mathbf{y} = \mathbf{f}(\mathbf{x}) = \mathbf{A}\mathbf{x} \in \mathbb{R}^m$ 을 생각하자. $i$ 번째 출력 성분 $y_i$ 는 행렬 곱셈의 정의에 의해 다음과 같다.

    $$
    y_i = \sum_{k=1}^n A_{ik} x_k
    $$

    이제 $y_i$ 를 $j$ 번째 입력 성분 $x_j$ 로 편미분한다. 합에서 $k = j$ 인 항만 $x_j$ 를 포함하고 나머지 항($k \neq j$)은 $x_j$ 에 대해 상수이므로 미분하면 $0$ 이 된다.

    $$
    \frac{\partial y_i}{\partial x_j} = \frac{\partial}{\partial x_j} \left(\sum_{k=1}^n A_{ik} x_k\right) = A_{ij}
    $$

    따라서 **분자 레이아웃**에서 야코비안 행렬의 $(i, j)$ 성분은 $A_{ij}$ 이므로 다음이 성립한다.

    $$
    \mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \frac{\partial (\mathbf{A}\mathbf{x})}{\partial \mathbf{x}} = \mathbf{A} \in \mathbb{R}^{m \times n}
    $$

    반면 **분모 레이아웃**을 채택하면 $(j, i)$ 위치에 $\frac{\partial y_i}{\partial x_j} = A_{ij} = (\mathbf{A}^\top)_{ji}$ 가 들어가므로 결과는 $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$ 이 된다.

    특수한 경우로 $m = 1$, 즉 내적 $f(\mathbf{x}) = \mathbf{a}^\top \mathbf{x}$ ($\mathbf{a} \in \mathbb{R}^n$) 에 위 결과를 적용하면 $\mathbf{A} = \mathbf{a}^\top \in \mathbb{R}^{1 \times n}$ 이므로, 분자 레이아웃에서는 $\frac{\partial (\mathbf{a}^\top \mathbf{x})}{\partial \mathbf{x}} = \mathbf{a}^\top$ 이 되고, 열벡터 그래디언트(분모 레이아웃)로는 $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ 를 얻는다.

## 2.4 전미분과 1차 선형 근사

단변수 미분에서 접선의 방정식 $f(x + \Delta x) \approx f(x) + f'(x)\Delta x$ 가 곡선을 직선으로 근사하듯, 야코비안 행렬은 다변수 벡터 함수 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ 를 점 $\mathbf{x}$ 부근에서 가장 잘 근사하는 <strong>선형 사상(linear map)</strong>을 제공한다.

입력 $\mathbf{x}$ 에서 작은 변위 $\Delta \mathbf{x} \in \mathbb{R}^n$ 만큼 이동했을 때 함수값의 변화량은 다음과 같이 1차 근사된다.

$$
\mathbf{f}(\mathbf{x} + \Delta \mathbf{x}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\Delta \mathbf{x}
$$

이를 엄밀하게 정의하면 다음과 같다. 함수 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ 가 점 $\mathbf{x}$ 에서 <strong>미분 가능(differentiable)</strong>하다는 것은 다음 극한을 만족하는 선형 변환(행렬) $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n}$ 이 존재함을 뜻한다.

$$
\lim_{\Delta \mathbf{x} \to \mathbf{0}} \frac{\left\|\mathbf{f}(\mathbf{x} + \Delta \mathbf{x}) - \mathbf{f}(\mathbf{x}) - \mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\Delta \mathbf{x}\right\|_2}{\|\Delta \mathbf{x}\|_2} = 0
$$

여기서 $\|\cdot\|_2$ 는 유클리드 노름(Euclidean norm)이다. 이 조건은 근사 오차 $\mathbf{r}(\Delta \mathbf{x}) = \mathbf{f}(\mathbf{x} + \Delta \mathbf{x}) - \mathbf{f}(\mathbf{x}) - \mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\Delta \mathbf{x}$ 가 변위 크기 $\|\Delta \mathbf{x}\|_2$ 보다 훨씬 빠르게 $0$ 으로 사라진다는 의미다.

특히 입력 차원과 출력 차원이 같은 경우($m = n$)에는 야코비안 행렬 $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 가 $n \times n$ 정사각 행렬이 된다. 이때 행렬식의 절댓값 $|\det \mathbf{J}_{\mathbf{f}}(\mathbf{x})|$ 은 점 $\mathbf{x}$ 근방의 미소 부피가 사상 $\mathbf{f}$ 를 거치면서 몇 배로 확대 또는 축소되는지를 나타낸다([선형대수: 행렬식](../linear-algebra/index.md)).

??? note "수식 배경과 전개: 편미분의 존재와 미분 가능성(선형 근사)의 차이"
    단변수 함수와 달리, 다변수 함수에서는 "모든 편미분 $\frac{\partial f_i}{\partial x_j}$ 가 존재한다"는 사실만으로 함수가 미분 가능하다고 단정할 수 없다.

    1. **편미분의 한계**: 편미분은 오직 좌표축 방향($\mathbf{e}_1, \dots, \mathbf{e}_n$)으로 움직일 때의 변화율만 본다. 예를 들어 $x_1 = 0$ 또는 $x_2 = 0$ 위에서만 $0$ 이고 대각선 $x_1 = x_2$ 위에서는 값이 튀는 함수는, 원점에서 두 편미분이 모두 $0$ 으로 존재하지만 대각선 방향으로는 연속조차 아닐 수 있다.
    2. **전미분(Total derivative)의 요구 조건**: 위 극한식의 정의는 $\Delta \mathbf{x}$ 가 좌표축뿐 아니라 **모든 임의의 방향**에서 $\mathbf{0}$ 으로 다가갈 때 오차가 $\|\Delta \mathbf{x}\|_2$ 에 비해 무시할 수 있을 만큼 작아야 함을 요구한다.
    3. **충분조건**: 실무와 딥러닝에서 만나는 대부분의 함수처럼, 모든 편미분 $\frac{\partial f_i}{\partial x_j}$ 이 점 $\mathbf{x}$ 의 근방에서 존재하고 **연속**이면(즉, $\mathbf{f}$ 가 $C^1$ 급 함수이면) $\mathbf{f}$ 는 반드시 미분 가능하며, 위 극한을 만족하는 선형 변환은 정확히 야코비안 행렬 $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 로 유일하게 결정된다.
    4. **방향도함수와의 관계**: $\mathbf{f}$ 가 미분 가능할 때, 임의의 단위 방향 벡터 $\mathbf{v} \in \mathbb{R}^n$ 에 대한 방향도함수는 단순히 행렬-벡터 곱 $\mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\mathbf{v}$ 로 계산된다.

## 2.5 구체적 수치 예제

### 예제 1: 비선형 벡터 함수의 야코비안과 1차 선형 근사

다음과 같이 정의된 함수 $\mathbf{f}: \mathbb{R}^2 \to \mathbb{R}^3$ 를 생각하자.

$$
\mathbf{f}(x_1, x_2) = \begin{bmatrix} f_1(x_1, x_2) \\ f_2(x_1, x_2) \\ f_3(x_1, x_2) \end{bmatrix} = \begin{bmatrix} x_1^2 + 2x_1 x_2 \\ e^{x_1} + \sin(x_2) \\ 3x_1 - x_2^2 + 1 \end{bmatrix}
$$

기준점 $\mathbf{x}_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$ 에서 야코비안 행렬을 구하고, $\Delta \mathbf{x} = \begin{bmatrix} 0.1 \\ -0.05 \end{bmatrix}$ 만큼 이동한 점 $\mathbf{x}_0 + \Delta \mathbf{x} = \begin{bmatrix} 0.1 \\ -0.05 \end{bmatrix}$ 의 함숫값을 1차 선형 근사해 보자.

1. **야코비안 행렬 $\mathbf{J}_{\mathbf{f}}(x_1, x_2)$ 계산**: 각 성분을 $x_1, x_2$ 로 편미분하여 $3 \times 2$ 행렬을 채운다.

$$
\mathbf{J}_{\mathbf{f}}(x_1, x_2) = \begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} \\
\frac{\partial f_3}{\partial x_1} & \frac{\partial f_3}{\partial x_2}
\end{bmatrix}
= \begin{bmatrix}
2x_1 + 2x_2 & 2x_1 \\
e^{x_1} & \cos(x_2) \\
3 & -2x_2
\end{bmatrix}
$$

2. **기준점 $\mathbf{x}_0 = (0, 0)^\top$ 에서의 값 대입**:

$$
\mathbf{f}(0, 0) = \begin{bmatrix} 0 \\ e^0 + \sin(0) \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix}, \qquad
\mathbf{J}_{\mathbf{f}}(0, 0) = \begin{bmatrix} 0 & 0 \\ 1 & 1 \\ 3 & 0 \end{bmatrix}
$$

3. **1차 선형 근사 계산**:

$$
\mathbf{f}(0.1, -0.05) \approx \mathbf{f}(0, 0) + \mathbf{J}_{\mathbf{f}}(0, 0)\,\Delta \mathbf{x}
= \begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 1 & 1 \\ 3 & 0 \end{bmatrix} \begin{bmatrix} 0.1 \\ -0.05 \end{bmatrix}
= \begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix} + \begin{bmatrix} 0 \\ 0.05 \\ 0.3 \end{bmatrix}
= \begin{bmatrix} 0 \\ 1.05 \\ 1.3 \end{bmatrix}
$$

4. **실제 함수값과의 비교**: 실제로 $\mathbf{f}(0.1, -0.05)$ 를 계산하면 다음과 같다.
   - $f_1(0.1, -0.05) = (0.1)^2 + 2(0.1)(-0.05) = 0.01 - 0.01 = 0$
   - $f_2(0.1, -0.05) = e^{0.1} + \sin(-0.05) \approx 1.10517 - 0.04998 = 1.05519$
   - $f_3(0.1, -0.05) = 3(0.1) - (-0.05)^2 + 1 = 0.3 - 0.0025 + 1 = 1.2975$

선형 근사값 $[0, 1.05, 1.3]^\top$ 은 실제값 $[0, 1.05519, 1.2975]^\top$ 과 오차 $0.005$ 이내로 매우 잘 일치한다.

<figure markdown>
![정사각형이 야코비안에 의해 평행사변형으로 옮겨지는 모습](images/02-jacobian-parallelogram.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 야코비안이 정사각형을 평행사변형으로 보내는 모습</span>

예제 1의 출력 중 $f_2, f_3$ 두 성분만 그렸습니다. 이때 야코비안은 $\mathbf{J}_{\mathbf{f}}(0, 0)$ 의 2, 3행이고 행렬식은 $-3$ 입니다. 왼쪽 정사각형의 실제 상은 파란 휜 격자이고, 선형 근사의 상은 주황 평행사변형입니다. 평행사변형의 넓이는 정사각형의 $3$배인 $1.92$ 이고, 두 격자는 $\mathbf{x}_0$ 에 가까울수록 겹칩니다.
</figcaption>
</figure>

### 예제 2: 요소별 활성화 함수의 야코비안

신경망 은닉층에서 선형 변환 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 뒤에 요소별(elementwise) 활성화 함수 $\mathbf{h} = \sigma(\mathbf{z})$ 를 적용하는 경우를 살펴보자. 여기서 $\sigma: \mathbb{R} \to \mathbb{R}$ 는 벡터의 각 성분에 독립적으로 적용된다($h_i = \sigma(z_i)$).

예를 들어 $\mathbf{z} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}$ 에서 $\sigma(z) = \tanh(z)$ 를 적용하면 도함수는 $\sigma'(z) = 1 - \tanh^2(z)$ 이다. $\tanh(0) = 0$, $\tanh(2) \approx 0.964$ 이므로 $\sigma'(0) = 1$, $\sigma'(2) \approx 1 - 0.964^2 \approx 0.071$ 이다. 따라서 활성화 함수 자체의 야코비안은 대각행렬(diagonal matrix)이 된다.

$$
\frac{\partial \mathbf{h}}{\partial \mathbf{z}} = \operatorname{diag}\left(\sigma'(z_1), \sigma'(z_2)\right) = \begin{bmatrix} \sigma'(0) & 0 \\ 0 & \sigma'(2) \end{bmatrix} \approx \begin{bmatrix} 1 & 0 \\ 0 & 0.071 \end{bmatrix}
$$

<figure markdown>
![tanh 곡선의 두 접선과 도함수 곡선](images/02-tanh-diagonal-jacobian.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> $\tanh$ 의 접선 기울기와 대각 야코비안</span>

왼쪽은 $z_1 = 0$ 과 $z_2 = 2$ 에서 그은 접선입니다. 기울기는 각각 $1$ 과 약 $0.071$ 입니다. 오른쪽 곡선 $\sigma'(z)$ 위의 두 점이 대각 야코비안의 두 성분입니다. $|z|$ 가 커지면 기울기가 $0$ 에 가까워져 그 성분의 변화가 거의 전달되지 않습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 요소별 활성화 함수 y = σ(x) 의 야코비안이 대각행렬인 이유"
    벡터 $\mathbf{x} \in \mathbb{R}^n$ 의 각 성분에 스칼라 함수 $\sigma: \mathbb{R} \to \mathbb{R}$ 를 적용한 벡터 함수를 $\mathbf{y} = \boldsymbol{\sigma}(\mathbf{x}) \in \mathbb{R}^n$ 이라 하자. 즉, $i$ 번째 출력 성분은 오직 $i$ 번째 입력 성분만 참조한다.

    $$
    y_i = \sigma(x_i) \quad (i = 1, \dots, n)
    $$

    야코비안 행렬의 $(i, j)$ 성분을 계산하면 두 경우로 갈린다.

    - **$i = j$ 인 대각 성분**: $y_i = \sigma(x_i)$ 를 $x_i$ 로 미분하므로 $\frac{\partial y_i}{\partial x_i} = \sigma'(x_i)$ 가 된다.
    - **$i \neq j$ 인 비대각 성분**: $y_i = \sigma(x_i)$ 의 수식 안에는 $x_j$ 가 전혀 등장하지 않으므로 $x_j$ 에 대해 상수 취급되어 $\frac{\partial y_i}{\partial x_j} = 0$ 이 된다.

    이를 크로네커 델타(Kronecker delta) $\delta_{ij}$ 로 쓰면 $\frac{\partial y_i}{\partial x_j} = \sigma'(x_i)\delta_{ij}$ 이며, 행렬 전체는 각 성분의 도함수를 주대각선에 놓은 대각행렬이 된다.

    $$
    \frac{\partial \boldsymbol{\sigma}(\mathbf{x})}{\partial \mathbf{x}} = \operatorname{diag}\left(\sigma'(x_1), \sigma'(x_2), \dots, \sigma'(x_n)\right)
    $$

    역전파 구현에서 $n \times n$ 대각행렬을 메모리에 직접 만들 필요 없이, 길이 $n$ 인 벡터 $\boldsymbol{\sigma}'(\mathbf{x})$ 와 상류 그래디언트의 요소별 곱(아다마르 곱)만으로 야코비안 곱셈을 대체할 수 있는 이유가 바로 이 대각 구조 덕분이다.

## AI·딥러닝과의 연결

- **다층 퍼셉트론(MLP)과 선형 분류**: 신경망의 한 층 $\mathbf{h} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$ 는 아핀 변환과 요소별 비선형 사상의 합성이며, 각 층의 야코비안 구조가 오차 신호의 크기를 결정한다([다층 퍼셉트론](../../ai/d2l/03-mlp.md), [선형 분류](../../ai/d2l/02-linear-classification.md)).
- **순환 신경망(RNN)과 기울기 소실/폭발**: RNN은 은닉 상태 $\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t)$ 를 시간 축으로 반복 적용한다. 시간 $T$ 에서 시간 $1$ 로 역전파할 때는 각 시점의 야코비안 행렬 $\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \operatorname{diag}(1 - \mathbf{h}_t^2)\mathbf{W}_{hh}$ 가 연달아 곱해지며, 이 야코비안의 특잇값(singular value)이 모두 $1$ 보다 작으면 기울기가 소실되고, $1$ 보다 큰 특잇값이 있으면 기울기가 폭발할 수 있다([순환 신경망](../../ai/d2l/06-rnn.md)).
- **정규화 기법과 야코비안 안정화**: LayerNorm이나 RMSNorm 같은 정규화 층은 입력 벡터의 평균·분산에 의존하므로 비대각 성분이 포함된 야코비안을 가지며, 순전파와 역전파에서 활성화 스케일과 야코비안 특잇값을 안정화한다([LLM 정규화 기법](../../ai/llm-techniques/03-normalization.md)).
- **생성 모델과 야코비안 행렬식**: 정규화 흐름(Normalizing Flows)처럼 가역 신경망 $\mathbf{z} = \mathbf{f}(\mathbf{x})$ 로 확률 밀도를 변환할 때는 변수 변환 공식 $p_X(\mathbf{x}) = p_Z(\mathbf{f}(\mathbf{x})) \left|\det \mathbf{J}_{\mathbf{f}}(\mathbf{x})\right|$ 을 통해 야코비안 행렬식이 로그 우도(log-likelihood)에 직접 등장한다([확률론](../probability/index.md)).

## 정리

- 벡터-벡터 함수 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ 의 모든 1차 편미분을 모은 $m \times n$ 행렬을 **야코비안 행렬** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 라 한다.
- **분자 레이아웃**에서는 출력 차원이 행, 입력 차원이 열이 되어 $\frac{\partial (\mathbf{A}\mathbf{x})}{\partial \mathbf{x}} = \mathbf{A}$ 가 성립하고, **분모 레이아웃**에서는 스칼라 함수의 미분이 입력과 같은 형상의 열벡터(그래디언트)가 된다.
- 미분 가능한 벡터 함수는 점 $\mathbf{x}$ 근방에서 $\mathbf{f}(\mathbf{x} + \Delta \mathbf{x}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\Delta \mathbf{x}$ 라는 1차 선형 변환으로 근사된다.
- 요소별 활성화 함수의 야코비안은 대각행렬이다. 다음 장 [3. 다변수 연쇄 법칙과 역전파](03-chain-rule-backprop.md)에서는 이 야코비안들이 합성 함수를 거치며 어떻게 곱해지고, 역전파(VJP) 알고리즘이 어떻게 탄생하는지 유도한다.
- 이전 장: [1. 스칼라와 편미분, 그래디언트](01-scalar-partial-derivatives.md) · 전체 목차: [다변수 미적분과 행렬 미분](index.md)
