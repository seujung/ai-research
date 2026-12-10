---
title: 3. 다변수 연쇄 법칙과 역전파
tags:
  - math
  - matrix-calculus
---

# 3. 다변수 연쇄 법칙과 역전파

딥러닝 모델은 선형 변환, 활성화 함수, 정규화, 손실 함수 등 수많은 벡터 함수가 차례로 이어진 거대한 합성 함수이다. [2. 벡터 함수와 야코비안 행렬](02-vector-jacobian.md)에서 개별 층의 미분이 야코비안 행렬임을 확인했다면, 이제 층을 여러 겹 쌓았을 때 전체 미분을 어떻게 계산할지가 핵심 문제가 된다.

다변수 연쇄 법칙(multivariable chain rule)의 답은 놀랍도록 단순하다. **합성 함수의 야코비안은 각 단계 야코비안의 행렬 곱이다.** 게다가 행렬 곱셈의 결합 법칙 덕분에 곱셈 순서를 입력에서 출력 쪽으로 묶을지(**순방향 모드, JVP**), 출력에서 입력 쪽으로 묶을지(**역방향 모드, VJP**) 선택할 수 있으며, 수십억 개의 파라미터로부터 단 하나의 스칼라 손실을 계산하는 딥러닝에서는 역방향 모드인 <strong>역전파(backpropagation)</strong>가 압도적인 계산 효율을 발휘한다.

!!! info "원문과 자료"
    - Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* (arXiv:1802.01528), Sections 3–4 ([PDF 원문](https://arxiv.org/pdf/1802.01528))
    - Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning*, Chapter 5: Vector Calculus, Section 5.2.2 ([공식 사이트 및 PDF](https://mml-book.github.io/))

## 3.1 단일 변수에서 다중 경로 연쇄 법칙으로

1차원 함수 $z = g(y)$ 와 $y = f(x)$ 의 합성 $z = g(f(x))$ 에서 단변수 연쇄 법칙은 다음과 같다.

$$
\frac{dz}{dx} = \frac{dz}{dy}\frac{dy}{dx}
$$

그러나 다변수 함수에서는 하나의 입력 $x$ 가 여러 중간 변수를 거쳐 최종 스칼라 출력 $L$ 에 동시에 영향을 줄 수 있다. 예를 들어 $u = u(x, y)$, $v = v(x, y)$ 이고 최종 손실이 $L = f(u, v)$ 라면, $x$ 가 변할 때 $u$ 를 거치는 경로와 $v$ 를 거치는 경로가 모두 움직인다. 이때 $L$ 의 $x$ 에 대한 전체 변화율(**전미분 계수, total derivative**)은 각 경로의 기여를 모두 더한 값이 된다.

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial u}\frac{\partial u}{\partial x} + \frac{\partial L}{\partial v}\frac{\partial v}{\partial x}
$$

일반적으로 입력 변수 $x$ 가 $k$ 개의 중간 변수 $z_1, \dots, z_k$ 를 통해 출력 $L = f(z_1, \dots, z_k)$ 에 영향을 준다면 다음의 **다중 경로 연쇄 법칙**이 성립한다.

$$
\frac{\partial L}{\partial x} = \sum_{r=1}^k \frac{\partial L}{\partial z_r}\frac{\partial z_r}{\partial x}
$$

우변의 합은 행벡터 $\begin{bmatrix} \frac{\partial L}{\partial z_1} & \cdots & \frac{\partial L}{\partial z_k} \end{bmatrix}$ 와 열벡터 $\begin{bmatrix} \frac{\partial z_1}{\partial x} \\ \vdots \\ \frac{\partial z_k}{\partial x} \end{bmatrix}$ 의 내적과 같다. 즉, 그래프의 모든 경로를 따라 미분을 곱한 뒤 더한다는 직관이 선형대수의 행렬 곱셈으로 정확히 번역된다.

??? note "수식 배경과 전개: 다중 경로 연쇄 법칙(Total Derivative)의 미소 변화량 유도"
    $L = f(u, v)$ 에서 $u = u(x, y)$, $v = v(x, y)$ 라 하자. 이제 $y$ 는 고정하고 $x$ 만 아주 작은 값 $\Delta x$ 만큼 변화시켰을 때 각 변수가 어떻게 변하는지 1차 선형 근사로 추적한다.

    1. 먼저 중간 변수 $u$ 와 $v$ 의 변화량은 다음과 같이 근사된다.

    $$
    \Delta u \approx \frac{\partial u}{\partial x}\Delta x, \qquad \Delta v \approx \frac{\partial v}{\partial x}\Delta x
    $$

    2. 다음으로 [2장](02-vector-jacobian.md)의 1차 선형 근사를 스칼라 함수 $L = f(u, v)$ 에 적용하면, $u$ 와 $v$ 가 동시에 $\Delta u, \Delta v$ 만큼 변할 때 $L$ 의 변화량 $\Delta L$ 은 다음과 같다.

    $$
    \Delta L \approx \frac{\partial L}{\partial u}\Delta u + \frac{\partial L}{\partial v}\Delta v
    $$

    3. 1단계의 $\Delta u, \Delta v$ 를 2단계 식에 대입하면 $\Delta x$ 로 묶인다.

    $$
    \Delta L \approx \frac{\partial L}{\partial u}\left(\frac{\partial u}{\partial x}\Delta x\right) + \frac{\partial L}{\partial v}\left(\frac{\partial v}{\partial x}\Delta x\right) = \left(\frac{\partial L}{\partial u}\frac{\partial u}{\partial x} + \frac{\partial L}{\partial v}\frac{\partial v}{\partial x}\right)\Delta x
    $$

    4. 양변을 $\Delta x$ 로 나누고 극한 $\Delta x \to 0$ 을 취하면 1차 이상의 오차항이 사라지며 정확히 두 경로의 합을 얻는다.

    $$
    \frac{\partial L}{\partial x} = \frac{\partial L}{\partial u}\frac{\partial u}{\partial x} + \frac{\partial L}{\partial v}\frac{\partial v}{\partial x}
    $$

    여기서 $\frac{\partial L}{\partial x}$ 와 같은 표기를 쓸 때 주의할 점이 있다. $u$ 와 $v$ 가 모두 $x$ 의 함수이므로, $\frac{\partial L}{\partial x}$ 는 $y$ 를 고정한 상태에서 $u(x, y)$ 와 $v(x, y)$ 의 변화를 **모두 반영한 총변화율**을 의미한다(Parr & Howard는 이를 강조하기 위해 전미분 기호 $\frac{dL}{dx}$ 를 사용하기도 한다).

## 3.2 일반 다변수 연쇄 법칙: 야코비안의 곱

이제 두 벡터 함수 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^k$ 와 $\mathbf{g}: \mathbb{R}^k \to \mathbb{R}^m$ 을 합성한 함수 $\mathbf{h}(\mathbf{x}) = (\mathbf{g} \circ \mathbf{f})(\mathbf{x}) = \mathbf{g}(\mathbf{f}(\mathbf{x}))$ 를 생각하자. 중간 변수를 $\mathbf{z} = \mathbf{f}(\mathbf{x}) \in \mathbb{R}^k$, 최종 출력을 $\mathbf{y} = \mathbf{g}(\mathbf{z}) \in \mathbb{R}^m$ 이라 두면 **벡터-벡터 함수의 연쇄 법칙**은 다음과 같다.

$$
\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x})) \, \mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n}
$$

또는 분자 레이아웃 미분 기호로 쓰면 다음과 같다.

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \frac{\partial \mathbf{y}}{\partial \mathbf{z}} \frac{\partial \mathbf{z}}{\partial \mathbf{x}}
$$

차원(shape)을 확인하면 $\frac{\partial \mathbf{y}}{\partial \mathbf{z}}$ 는 $(m \times k)$ 행렬이고 $\frac{\partial \mathbf{z}}{\partial \mathbf{x}}$ 는 $(k \times n)$ 행렬이므로, 행렬 곱 결과는 정확히 $(m \times n)$ 야코비안 행렬이 된다.

이 규칙을 $K$ 개의 층 $\mathbf{z}_1 = \mathbf{f}_1(\mathbf{x}),\; \mathbf{z}_2 = \mathbf{f}_2(\mathbf{z}_1),\; \dots,\; \mathbf{y} = \mathbf{f}_K(\mathbf{z}_{K-1})$ 으로 확장하면 다음과 같이 연쇄적인 야코비안 곱으로 표현된다.

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_2 \mathbf{J}_1, \qquad \text{단, } \mathbf{J}_\ell = \frac{\partial \mathbf{z}_\ell}{\partial \mathbf{z}_{\ell-1}}
$$

만약 분모 레이아웃(전치 야코비안)으로 쓰면 행렬 곱의 전치 공식 $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top \mathbf{A}^\top$ 에 의해 곱셈 순서가 반대로 뒤집힌다.

$$
\left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^\top = \mathbf{J}_1^\top \mathbf{J}_2^\top \cdots \mathbf{J}_{K-1}^\top \mathbf{J}_K^\top
$$

특히 $\mathbf{y}$ 가 스칼라 손실 $L \in \mathbb{R}$ ($m = 1$)이면 마지막 야코비안 $\mathbf{J}_K$ 는 $1 \times d_{K-1}$ 행벡터가 되며, 전치한 $\mathbf{J}_K^\top = \nabla_{\mathbf{z}_{K-1}} L$ 은 열벡터가 되어 입력에 대한 열벡터 그래디언트 $\nabla_{\mathbf{x}} L$ 을 반환한다.

??? note "수식 배경과 전개: 야코비안 곱셈 공식의 성분별 전개와 1차 근사 합성"
    $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{z}) \mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 는 두 가지 방식으로 이해할 수 있다.

    **방법 1: 선형 근사의 합성**
    점 $\mathbf{x}$ 에서 작은 변위 $\Delta \mathbf{x}$ 가 발생하면 $\mathbf{z} = \mathbf{f}(\mathbf{x})$ 는 1차 근사상 $\Delta \mathbf{z} \approx \mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\Delta \mathbf{x}$ 만큼 변한다. 이어서 $\mathbf{y} = \mathbf{g}(\mathbf{z})$ 는 $\mathbf{z}$ 의 변화량 $\Delta \mathbf{z}$ 에 의해 다음과 같이 변한다.

    $$
    \Delta \mathbf{y} \approx \mathbf{J}_{\mathbf{g}}(\mathbf{z})\,\Delta \mathbf{z} \approx \mathbf{J}_{\mathbf{g}}(\mathbf{z})\left(\mathbf{J}_{\mathbf{f}}(\mathbf{x})\,\Delta \mathbf{x}\right) = \left(\mathbf{J}_{\mathbf{g}}(\mathbf{z})\mathbf{J}_{\mathbf{f}}(\mathbf{x})\right)\Delta \mathbf{x}
    $$

    따라서 합성 함수의 국소 선형 변환 행렬은 두 야코비안 행렬의 곱 $\mathbf{J}_{\mathbf{g}}(\mathbf{z})\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 이어야 한다.

    **방법 2: 성분별 연쇄 법칙**
    합성 함수 야코비안의 $(i, j)$ 성분은 $y_i = g_i(z_1, \dots, z_k)$ 를 $x_j$ 로 편미분한 값이다. 여기에 3.1절의 다중 경로 연쇄 법칙을 적용하면 다음과 같다.

    $$
    \left[\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x})\right]_{ij} = \frac{\partial y_i}{\partial x_j} = \sum_{r=1}^k \frac{\partial g_i}{\partial z_r}\frac{\partial f_r}{\partial x_j} = \sum_{r=1}^k \left[\mathbf{J}_{\mathbf{g}}(\mathbf{z})\right]_{ir} \left[\mathbf{J}_{\mathbf{f}}(\mathbf{x})\right]_{rj}
    $$

    우변의 합은 정확히 행렬 곱 $\mathbf{J}_{\mathbf{g}}(\mathbf{z})\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 의 $(i, j)$ 성분 정의와 일치한다.

## 3.3 계산 그래프와 순방향 모드(JVP) vs 역방향 모드(VJP)

수식상으로는 $\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \mathbf{J}_K \cdots \mathbf{J}_2 \mathbf{J}_1$ 처럼 보이지만, 실제 자동 미분(automatic differentiation) 엔진은 **계산 그래프(computation graph)** 위에서 이 야코비안 행렬들을 절대 통째로 만들지 않는다. 각 노드는 기본 연산(덧셈, 행렬 곱, $\sin$, $\text{ReLU}$ 등)을 수행하며, 방향이 있는 엣지를 따라 중간 값이 흐른다.

행렬 곱셈은 **결합 법칙** $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ 을 만족한다. 이 성질이 미분 계산을 두 가지 전혀 다른 알고리즘으로 나눈다.

### 순방향 모드 (Forward-mode AD): JVP

입력 방향 벡터(탄젠트 벡터) $\mathbf{v}_0 = \dot{\mathbf{x}} \in \mathbb{R}^n$ 을 먼저 정하고, **입력에서 출력 쪽(오른쪽에서 왼쪽)으로** 야코비안을 차례로 곱해 나가는 방식이다.

$$
\mathbf{v}_1 = \mathbf{J}_1 \mathbf{v}_0, \quad \mathbf{v}_2 = \mathbf{J}_2 \mathbf{v}_1, \quad \dots, \quad \mathbf{v}_K = \mathbf{J}_K \mathbf{v}_{K-1}
$$

각 단계에서 계산하는 연산 $\mathbf{v}_\ell = \mathbf{J}_\ell \mathbf{v}_{\ell-1}$ 을 <strong>야코비안-벡터 곱(JVP, Jacobian-Vector Product)</strong>이라고 부른다.
- 한 번 순전파와 함께 JVP를 돌리면 입력 변화 $\mathbf{v}_0$ 에 대한 출력 변화 $\mathbf{J}\mathbf{v}_0 \in \mathbb{R}^m$ 을 얻는다.
- 표준 기저 벡터 $\mathbf{v}_0 = \mathbf{e}_j$ 를 넣으면 전체 야코비안의 $j$ 번째 **열**을 구하므로, 전체 야코비안을 얻으려면 입력 차원 $n$ 번만큼 실행해야 한다.
- 따라서 **입력 차원이 작고 출력 차원이 클 때**($n \ll m$) 유리하다.

### 역방향 모드 (Reverse-mode AD): VJP

출력 방향 가중치 벡터 $\mathbf{u}_K^\top \in \mathbb{R}^{1 \times m}$ 을 먼저 정하고, **출력에서 입력 쪽(왼쪽에서 오른쪽)으로** 야코비안을 곱해 거슬러 내려오는 방식이다.

$$
\mathbf{u}_{K-1}^\top = \mathbf{u}_K^\top \mathbf{J}_K, \quad \mathbf{u}_{K-2}^\top = \mathbf{u}_{K-1}^\top \mathbf{J}_{K-1}, \quad \dots, \quad \mathbf{u}_0^\top = \mathbf{u}_1^\top \mathbf{J}_1
$$

각 단계의 연산 $\mathbf{u}_{\ell-1}^\top = \mathbf{u}_\ell^\top \mathbf{J}_\ell$ 을 <strong>벡터-야코비안 곱(VJP, Vector-Jacobian Product)</strong>이라고 부른다. 열벡터 **수반 변수(adjoint)** $\bar{\mathbf{z}}_\ell = \mathbf{u}_\ell = \left(\frac{\partial L}{\partial \mathbf{z}_\ell}\right)^\top$ 로 쓰면 다음과 같은 **역전파(backpropagation)** 점화식이 된다.

$$
\bar{\mathbf{z}}_{\ell-1} = \mathbf{J}_\ell^\top \bar{\mathbf{z}}_\ell
$$

- 딥러닝 학습에서는 최종 출력이 스칼라 손실 $L \in \mathbb{R}$ ($m = 1$)이므로, 출발점 $\bar{L} = 1$ 하나만 넣고 역방향으로 한 번만 훑으면 입력과 모든 파라미터($n$ 개)에 대한 그래디언트 $\nabla_{\mathbf{x}} L, \nabla_{\mathbf{W}} L$ 을 **단 1회 패스**로 전부 구한다.
- 단, 야코비안 $\mathbf{J}_\ell$ 은 순전파 때 계산된 중간 활성화 값 $\mathbf{z}_{\ell-1}$ 에 의존하므로, 역전파를 위해 순전파의 중간 결과를 메모리에 저장해 두어야 한다.

| 비교 항목 | 순방향 모드 (JVP) | 역방향 모드 (VJP / 역전파) |
| --- | --- | --- |
| 곱셈 결합 방향 | $\mathbf{J}_K(\cdots(\mathbf{J}_2(\mathbf{J}_1 \mathbf{v}_0)))$ | $((\mathbf{u}_K^\top \mathbf{J}_K)\mathbf{J}_{K-1})\cdots \mathbf{J}_1$ |
| 한 번 실행으로 얻는 값 | 야코비안의 1개 **열** ($\mathbf{J}\mathbf{v}_0$) | 야코비안의 1개 **행** ($\mathbf{u}^\top \mathbf{J}$, 스칼라 출력 시 전체 그래디언트) |
| 전체 야코비안 비용 | $O(n)$ 회 실행 (입력 차원 비례) | $O(m)$ 회 실행 (출력 차원 비례) |
| 중간 활성화 메모리 | 저장 불필요 (순전파와 동시에 계산) | 순전파 활성화 저장 필요 (또는 체크포인팅) |
| 유리한 문제 | $n \ll m$ (예: 소수 입력 $\to$ 고차원 시뮬레이션) | $m \ll n$ (예: 수십억 파라미터 $\to$ 스칼라 손실 1개) |

??? note "수식 배경과 전개: 왜 역전파는 행렬을 저장하지 않고 VJP만 계산하는가 (계산 복잡도 비교)"
    너비가 $d = 1000$ 인 층 $3$ 개를 거쳐 스칼라 손실로 가는 합성 함수 $\mathbb{R}^{1000} \xrightarrow{\mathbf{f}_1} \mathbb{R}^{1000} \xrightarrow{\mathbf{f}_2} \mathbb{R}^{1000} \xrightarrow{f_3} \mathbb{R}^1$ 를 예로 들어 계산량(FLOPs)을 비교해 보자. 야코비안 크기는 $\mathbf{J}_1 \in \mathbb{R}^{1000 \times 1000}$, $\mathbf{J}_2 \in \mathbb{R}^{1000 \times 1000}$, $\mathbf{J}_3 \in \mathbb{R}^{1 \times 1000}$ 이다.

    1. **명시적 행렬-행렬 곱**: $\mathbf{J}_2 \mathbf{J}_1$ 을 먼저 곱하면 $1000 \times 1000$ 행렬 두 개를 곱하므로 $O(d^3) = 10^9$ 번의 곱셈·덧셈이 필요하고, 거대한 중간 행렬도 저장해야 한다.
    2. **순방향 모드 (JVP)**: 한 번 실행할 때 행렬-벡터 곱($O(d^2) = 10^6$)만 수행하지만, $1000$ 차원 입력의 모든 편미분을 얻으려면 기저 벡터 $1000$ 개를 각각 넣어 $1000$ 번 반복해야 하므로 총 비용은 $1000 \times O(d^2) = O(d^3) = 10^9$ 이 된다.
    3. **역방향 모드 (VJP)**: 마지막 $\mathbf{J}_3$ 가 $1 \times 1000$ 벡터이다. 왼쪽에서부터 곱하면 $(\mathbf{J}_3 \mathbf{J}_2)$ 는 $(1 \times 1000)$ 벡터가 되고, 여기에 다시 $\mathbf{J}_1$ 을 곱해도 벡터-행렬 곱만 일어난다. 총 연산량은 $O(d^2) \approx 2 \times 10^6$ 으로, 앞의 두 방법($10^9$)보다 **약 $500$ 배(차수로는 $d$ 배) 더 빠르다**.

    더 나아가 $\mathbf{f}_\ell$ 이 요소별 활성화 함수나 희소/구조적 연산이라면 $\mathbf{J}_\ell$ 을 행렬로 만들지 않고도 VJP 함수(예: `v * sigma'(z)`)를 $O(d)$ 연산만으로 직접 실행할 수 있다. 이 때문에 현대 자동 미분 프레임워크(PyTorch, JAX 등)는 각 기본 연산마다 **순전파 함수**와 <strong>VJP 규칙(backward 함수)</strong>만 쌍으로 등록해 두고 그래프를 역순으로 순회한다.

## 3.4 역전파의 국소 규칙과 주요 연산의 VJP

계산 그래프의 임의의 노드가 입력 $\mathbf{x}, \mathbf{y}$ 를 받아 출력 $\mathbf{z}$ 를 만든다고 하자. 이 노드가 역전파를 수행하려면 위쪽(출력 쪽)에서 전달된 수반 변수(상류 그래디언트) $\bar{\mathbf{z}} = \nabla_{\mathbf{z}} L$ 만 받아서 자신의 입력에 대한 수반 변수 $\bar{\mathbf{x}}, \bar{\mathbf{y}}$ 를 계산해 아래로 넘겨주면 된다.

자주 쓰이는 4가지 기본 노드의 VJP 규칙은 다음과 같다.

1. **분기(Fan-out / 복사)**: 하나의 변수 $\mathbf{x}$ 가 여러 연산으로 동시에 들어갈 때($\mathbf{y}_1 = \mathbf{x},\; \mathbf{y}_2 = \mathbf{x}$), 다중 경로 연쇄 법칙에 의해 상류 그래디언트들이 <strong>합산(accumulate)</strong>된다.

$$
\bar{\mathbf{x}} = \bar{\mathbf{y}}_1 + \bar{\mathbf{y}}_2
$$

2. **덧셈 노드 ($\mathbf{z} = \mathbf{x} + \mathbf{y}$)**: $\frac{\partial \mathbf{z}}{\partial \mathbf{x}} = \mathbf{I}$, $\frac{\partial \mathbf{z}}{\partial \mathbf{y}} = \mathbf{I}$ 이므로 상류 그래디언트가 그대로 분배된다.

$$
\bar{\mathbf{x}} = \bar{\mathbf{z}}, \qquad \bar{\mathbf{y}} = \bar{\mathbf{z}}
$$

3. **요소별 곱 / 아다마르 곱 ($\mathbf{z} = \mathbf{x} \odot \mathbf{y}$)**: 성분별로 $z_i = x_i y_i$ 이므로 $\frac{\partial z_i}{\partial x_i} = y_i$ 가 되어 서로 상대방의 값을 곱해 넘긴다.

$$
\bar{\mathbf{x}} = \bar{\mathbf{z}} \odot \mathbf{y}, \qquad \bar{\mathbf{y}} = \bar{\mathbf{z}} \odot \mathbf{x}
$$

4. **아핀(선형) 변환 ($\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$)**: $\mathbf{W} \in \mathbb{R}^{m \times n}$, $\mathbf{x} \in \mathbb{R}^n$, $\mathbf{b}, \mathbf{z} \in \mathbb{R}^m$ 일 때:

$$
\bar{\mathbf{x}} = \mathbf{W}^\top \bar{\mathbf{z}}, \qquad \bar{\mathbf{b}} = \bar{\mathbf{z}}, \qquad \bar{\mathbf{W}} = \bar{\mathbf{z}}\,\mathbf{x}^\top
$$

여기서 $\bar{\mathbf{W}} = \bar{\mathbf{z}}\,\mathbf{x}^\top \in \mathbb{R}^{m \times n}$ 은 $m \times 1$ 열벡터 $\bar{\mathbf{z}}$ 와 $1 \times n$ 행벡터 $\mathbf{x}^\top$ 의 외적(outer product)으로, 가중치 행렬 $\mathbf{W}$ 와 정확히 같은 형상을 가진다(행렬 미분의 일반 공식은 [4. 행렬 미분과 아다마르 곱](04-matrix-derivatives.md)에서 엄밀히 다룬다).

## 3.5 구체적 수치 예제: 2층 미니 신경망의 순전파·VJP·JVP 검증

다음과 같은 작은 2층 신경망과 제곱 오차 손실을 생각하자.

- 입력: $\mathbf{x} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$
- 1층 가중치·편향: $\mathbf{W}_1 = \begin{bmatrix} 1 & -1 \\ 0 & 2 \end{bmatrix},\; \mathbf{b}_1 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$
- 활성화 함수: $\mathbf{h} = \operatorname{ReLU}(\mathbf{z}_1) = \max(\mathbf{0}, \mathbf{z}_1)$
- 2층 가중치: $\mathbf{w}_2 = \begin{bmatrix} 2 \\ -1 \end{bmatrix}$, 예측값 $\hat{y} = \mathbf{w}_2^\top \mathbf{h}$
- 정답 $y = 1$, 손실 함수 $L = \frac{1}{2}(\hat{y} - y)^2$

### 1단계: 순전파 (Forward Pass)

각 노드의 값을 계산하고 역전파에 필요한 중간 값($\mathbf{x}, \mathbf{z}_1, \mathbf{h}, \hat{y}$)을 저장한다.

$$
\mathbf{z}_1 = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1 = \begin{bmatrix} 1 & -1 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \end{bmatrix} + \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} -1 \\ 4 \end{bmatrix} + \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} -1 \\ 5 \end{bmatrix}
$$

$$
\mathbf{h} = \operatorname{ReLU}(\mathbf{z}_1) = \begin{bmatrix} \max(0, -1) \\ \max(0, 5) \end{bmatrix} = \begin{bmatrix} 0 \\ 5 \end{bmatrix}
$$

$$
\hat{y} = \mathbf{w}_2^\top \mathbf{h} = 2(0) + (-1)(5) = -5
$$

$$
L = \frac{1}{2}(\hat{y} - y)^2 = \frac{1}{2}(-5 - 1)^2 = \frac{36}{2} = 18
$$

### 2단계: 역전파 / VJP (Backward Pass)

출력 $\bar{L} = 1$ 에서 출발해 3.4절의 VJP 규칙을 역순으로 적용한다.

1. **손실 노드**: $\bar{\hat{y}} = \frac{\partial L}{\partial \hat{y}} \bar{L} = (\hat{y} - y) \cdot 1 = -5 - 1 = -6$
2. **2층 내적 노드 ($\hat{y} = \mathbf{w}_2^\top \mathbf{h}$)**:

$$
\bar{\mathbf{w}}_2 = \bar{\hat{y}}\,\mathbf{h} = -6 \begin{bmatrix} 0 \\ 5 \end{bmatrix} = \begin{bmatrix} 0 \\ -30 \end{bmatrix}, \qquad
\bar{\mathbf{h}} = \bar{\hat{y}}\,\mathbf{w}_2 = -6 \begin{bmatrix} 2 \\ -1 \end{bmatrix} = \begin{bmatrix} -12 \\ 6 \end{bmatrix}
$$

3. **ReLU 활성화 노드 ($\mathbf{h} = \operatorname{ReLU}(\mathbf{z}_1)$)**: $\mathbf{z}_1 = [-1, 5]^\top$ 에서 첫 번째 성분은 음수($0$ 으로 차단)이고 두 번째 성분만 양수($1$ 로 통과)이다.

$$
\bar{\mathbf{z}}_1 = \bar{\mathbf{h}} \odot \mathbf{1}_{\mathbf{z}_1 > 0} = \begin{bmatrix} -12 \\ 6 \end{bmatrix} \odot \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 6 \end{bmatrix}
$$

4. **1층 선형 노드 ($\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1$)**:

$$
\bar{\mathbf{b}}_1 = \bar{\mathbf{z}}_1 = \begin{bmatrix} 0 \\ 6 \end{bmatrix}, \qquad
\bar{\mathbf{W}}_1 = \bar{\mathbf{z}}_1 \mathbf{x}^\top = \begin{bmatrix} 0 \\ 6 \end{bmatrix} \begin{bmatrix} 1 & 2 \end{bmatrix} = \begin{bmatrix} 0 & 0 \\ 6 & 12 \end{bmatrix}
$$

$$
\bar{\mathbf{x}} = \mathbf{W}_1^\top \bar{\mathbf{z}}_1 = \begin{bmatrix} 1 & 0 \\ -1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 6 \end{bmatrix} = \begin{bmatrix} 0 \\ 12 \end{bmatrix}
$$

단 한 번의 역전파로 $\bar{\mathbf{w}}_2, \bar{\mathbf{b}}_1, \bar{\mathbf{W}}_1, \bar{\mathbf{x}}$ 를 모두 구했다.

<figure markdown>
![2층 미니 신경망의 순전파 값과 역전파 수반 변수를 적은 계산 그래프](images/03-backprop-graph.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 2층 미니 신경망의 계산 그래프</span>

위 줄은 순전파 값이고 아래 줄은 역전파로 구한 수반 변수입니다. $\bar{L} = 1$ 에서 출발해 오른쪽에서 왼쪽으로 한 번만 지나갑니다. ReLU 에서 $\bar{\mathbf{h}} = (-12, 6)$ 의 첫 성분이 $0$ 으로 바뀝니다. 파라미터의 기울기는 각 노드에서 아래로 갈라져 나옵니다.
</figcaption>
</figure>

### 3단계: 순방향 모드(JVP)로 교차 검증

이번에는 $x_2$ 방향의 단위 섭동 $\dot{\mathbf{x}} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$ 을 넣어 순방향 모드 JVP로 $\frac{\partial L}{\partial x_2}$ 를 직접 계산해 보자.

1. $\dot{\mathbf{z}}_1 = \mathbf{W}_1 \dot{\mathbf{x}} = \begin{bmatrix} 1 & -1 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} -1 \\ 2 \end{bmatrix}$
2. $\dot{\mathbf{h}} = \dot{\mathbf{z}}_1 \odot \mathbf{1}_{\mathbf{z}_1 > 0} = \begin{bmatrix} -1 \\ 2 \end{bmatrix} \odot \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}$
3. $\dot{\hat{y}} = \mathbf{w}_2^\top \dot{\mathbf{h}} = 2(0) + (-1)(2) = -2$
4. $\dot{L} = (\hat{y} - y)\,\dot{\hat{y}} = (-6)(-2) = 12$

순방향 모드로 구한 $\dot{L} = 12$ 는 역전파로 구한 $\bar{\mathbf{x}}$ 의 두 번째 성분 $\bar{x}_2 = 12$ 와 정확히 일치한다!

??? note "수식 배경과 전개: 역전파에서 ReLU와 분기 노드가 그래디언트를 전달하는 방식"
    위 예제에서 ReLU와 입력 $x_2$ 가 어떻게 동작하는지 수식으로 풀어보면 계산 그래프의 원리가 더욱 명확해진다.

    1. **ReLU 게이트**: 스칼라 ReLU 함수 $\phi(z) = \max(0, z)$ 는 $z > 0$ 에서 도함수가 $1$, $z < 0$ 에서 도함수가 $0$ 이다(실무에서는 $z = 0$ 인 경계점의 서브그래디언트로 $0$ 또는 $1$ 중 하나를 관례로 택한다). 따라서 벡터 ReLU의 야코비안은 $\operatorname{diag}(\mathbf{1}_{\mathbf{z}_1 > 0})$ 인 대각행렬이다. 위 예제에서 첫 번째 뉴런은 $z_{1,1} = -1 < 0$ 이므로 ReLU의 첫 번째 대각 원소가 $0$ 이 되어, $\bar{h}_1 = -12$ 라는 큰 오차 신호가 내려와도 첫 번째 뉴런의 가중치와 편향($\bar{b}_{1,1} = 0$, $\bar{W}_{1,11} = \bar{W}_{1,12} = 0$)에는 기울기가 전혀 전달되지 않는다.
    2. **분기 노드의 합산**: 입력 성분 $x_2$ 는 첫 번째 뉴런($z_{1,1} = x_1 - x_2$)과 두 번째 뉴런($z_{1,2} = 2x_2 + 1$) **두 곳으로 동시에 분기**된다. 다중 경로 연쇄 법칙에 따라 $\bar{x}_2$ 는 두 경로의 합이 된다.

    $$
    \bar{x}_2 = \frac{\partial z_{1,1}}{\partial x_2}\bar{z}_{1,1} + \frac{\partial z_{1,2}}{\partial x_2}\bar{z}_{1,2} = (-1)(0) + (2)(6) = 12
    $$

    선형 노드의 역전파 식 $\bar{\mathbf{x}} = \mathbf{W}_1^\top \bar{\mathbf{z}}_1$ 은 바로 이 분기 합산을 행렬-벡터 곱 하나로 자동 처리하고 있다.

## AI·딥러닝과의 연결

- **다층 퍼셉트론과 최적화**: 신경망 학습은 역전파(VJP)로 계산한 파라미터 그래디언트 $\nabla_{\boldsymbol{\theta}} L$ 을 경사 하강법이나 Adam 같은 옵티마이저에 전달하여 가중치를 갱신하는 과정이다([다층 퍼셉트론](../../ai/d2l/03-mlp.md), [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam 옵티마이저](../../ai/llm-techniques/optimizer/01-adam.md)).
- **시간에 따른 역전파(BPTT)**: RNN이나 상태 공간 모델처럼 동일한 전이 블록을 시퀀스 길이만큼 반복 합성할 때는 계산 그래프를 시간 축으로 펼친 뒤 역방향 모드를 적용한다([순환 신경망](../../ai/d2l/06-rnn.md), [Mamba 모델](../../llm-models/nvidia-mamba.md)).
- **어텐션 블록과 활성 메모리**: 트랜스포머의 Scaled Dot-Product Attention과 Softmax 계층도 내부 행렬 곱과 정규화의 VJP로 역전파된다. 긴 문맥(long context)에서 VJP를 위해 순전파 활성화를 모두 저장하면 메모리가 급증하므로 FlashAttention 재계산(recomputation)이나 활성화 체크포인팅 기법이 필수적으로 사용된다([Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md), [트랜스포머 어텐션](../../ai/d2l/08-attention-transformer.md)).
- **강화학습 정책 경사법**: 기대 보상 $J(\boldsymbol{\theta})$ 를 파라미터 $\boldsymbol{\theta}$ 로 미분하는 정책 경사(Policy Gradient) 역시 확률 밀도 합성에 연쇄 법칙을 적용하여 그래디언트를 구한다([정책 경사법](../../ai/rl/11-policy-gradient.md)).

## 정리

- 합성 함수 $\mathbf{y} = \mathbf{g}(\mathbf{f}(\mathbf{x}))$ 의 야코비안은 각 단계 야코비안의 행렬 곱 $\mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ 이다.
- 입력 변수가 여러 중간 경로를 통해 출력에 영향을 미칠 때, 전체 편미분은 모든 경로의 편미분 곱을 더한 **다중 경로 연쇄 법칙**을 따른다.
- 행렬 곱셈의 결합 방향에 따라 입력 $\to$ 출력 방향의 <strong>순방향 모드(JVP)</strong>와 출력 $\to$ 입력 방향의 <strong>역방향 모드(VJP, 역전파)</strong>로 나뉘며, 스칼라 손실을 수많은 파라미터로 미분하는 딥러닝에서는 단 1회 패스로 모든 그래디언트를 구하는 **VJP**가 핵심이다.
- 다음 장 [4. 행렬 미분과 아다마르 곱](04-matrix-derivatives.md)에서는 벡터를 넘어 행렬 자체($\mathbf{W} \in \mathbb{R}^{m \times n}$)를 변수로 취급해 미분하는 체계적인 규칙과 요소별 곱(아다마르 곱)의 미분을 다룬다.
- 이전 장: [2. 벡터 함수와 야코비안 행렬](02-vector-jacobian.md) · 관련 장: [6. 로그-미분 트릭과 소프트맥스 미분](06-log-derivative-softmax.md), [7. 자동 미분과 딥러닝 적용](07-autodiff-deep-learning.md) · 전체 목차: [다변수 미적분과 행렬 미분](index.md)
