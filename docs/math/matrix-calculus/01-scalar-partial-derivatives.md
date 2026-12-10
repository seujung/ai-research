---
title: 1. 스칼라와 편미분, 그래디언트
tags:
  - math
  - matrix-calculus
---

# 1. 스칼라와 편미분, 그래디언트

1장에서는 입력이 여러 개인 스칼라 함수 $f(\mathbf{x}) \in \mathbb{R}$ 를 어떻게 미분하는지 살펴봅니다.
산악 지형에서 고도를 재는 상황을 떠올려 보면 직관적입니다. 현재 서 있는 위치 $\mathbf{x} = (x_1, x_2)^\top$ 에서 동쪽으로 한 걸음 움직일 때 고도가 얼마나 변하는지, 북쪽으로 한 걸음 움직일 때 얼마나 변하는지를 각각 재는 것이 **편미분(partial derivative)** 입니다.
임의의 나침반 방향 $\mathbf{u}$ 로 걸을 때의 경사도가 **방향 도함수(directional derivative)** 이고, 모든 축 방향의 편미분을 하나로 묶어 가장 가파른 오르막 방향과 그 경사 크기를 동시에 가리키는 화살표가 바로 **그래디언트 벡터(gradient vector)** 입니다.

!!! info "원문과 자료"

    - 주 교재 1: Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* — 1~2절 Scalar derivatives, Vector calculus (<https://arxiv.org/pdf/1802.01528>)
    - 주 교재 2: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning* — 5.1~5.2절 Differentiation of Univariate Functions, Partial Differentiation and Gradients (<https://mml-book.github.io/>)

---

## 1. 스칼라 함수와 편미분의 정의

### 1.1 다변수 스칼라 함수

딥러닝에서 손실 함수 $L(\mathbf{w})$ 는 수백만 개의 가중치 $\mathbf{w} \in \mathbb{R}^n$ 를 입력으로 받아 **단 하나의 실수(스칼라)** 를 출력합니다.
이처럼 $n$ 개의 실수 입력을 받아 하나의 실수 값을 돌려주는 함수를 **다변수 스칼라 함수(multivariate scalar-valued function)** 라 하며 다음과 같이 적습니다.

$$
f : \mathbb{R}^n \to \mathbb{R}, \qquad \mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix} \mapsto f(x_1, x_2, \dots, x_n)
$$

단변수 미분에서는 입력 $x$ 가 하나뿐이므로 $x$ 를 아주 조금($h$) 바꾸었을 때 함수 값이 변하는 비율의 극한으로 도함수를 정의했습니다.

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

입력이 $n$ 개일 때는 어떤 변수를 움직이느냐에 따라 변화율이 달라집니다. 이때 **나머지 $n - 1$ 개의 변수를 모두 상수로 고정한 채 오직 하나의 변수 $x_i$ 만 변화**시켜 얻은 도함수가 편미분입니다.

### 1.2 편미분의 정의

함수 $f : \mathbb{R}^n \to \mathbb{R}$ 의 점 $\mathbf{x} = (x_1, \dots, x_n)^\top$ 에서 $i$ 번째 변수 $x_i$ 에 대한 **편미분(partial derivative)** 은 다음과 같이 정의합니다.

$$
\frac{\partial f}{\partial x_i}(\mathbf{x}) = \lim_{h \to 0} \frac{f(x_1, \dots, x_i + h, \dots, x_n) - f(x_1, \dots, x_i, \dots, x_n)}{h}
$$

표준 기저 벡터(standard basis vector) $\mathbf{e}_i \in \mathbb{R}^n$ ($i$ 번째 성분만 $1$ 이고 나머지는 모두 $0$ 인 벡터)를 사용하면 위 극한을 벡터 표기로 훨씬 간결하게 쓸 수 있습니다.

$$
\frac{\partial f}{\partial x_i}(\mathbf{x}) = \lim_{h \to 0} \frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x})}{h}
$$

기호 $\partial$ 는 일반 미분의 $d$ 와 구별해 "다른 변수는 고정하고 일부 변수만 미분한다"는 뜻을 나타냅니다. 편미분 값을 줄여 $\partial_{x_i} f$ 또는 $f_{x_i}$ 로 적기도 합니다.

??? note "수식 배경과 전개: 단변수 미분에서 편미분과 일차 선형 근사로"

    다변수 함수의 편미분이 왜 단변수 함수의 미분 규칙(거듭제곱 규칙, 곱의 규칙, 연쇄 법칙 등)을 그대로 따라가는지, 그리고 여러 변수가 동시에 조금씩 바뀔 때 함수 값이 어떻게 근사되는지 단계별로 확인합니다.

    **1단계: 단면 함수(slice function)로 환원**

    점 $\mathbf{x} = (x_1, \dots, x_n)^\top$ 에서 $x_i$ 를 제외한 나머지 좌표를 고정하고, 오직 $t \in \mathbb{R}$ 만 움직이는 1차원 함수 $g_i(t)$ 를 정의합니다.

    $$
    g_i(t) = f(x_1, \dots, x_{i-1}, t, x_{i+1}, \dots, x_n)
    $$

    여기서 $g_i$ 는 입력이 $t$ 하나뿐인 단변수 함수입니다. 따라서 $t = x_i$ 에서의 일반 도함수 $g_i'(x_i)$ 를 계산하면 정확히 편미분이 됩니다.

    $$
    g_i'(x_i) = \lim_{h \to 0} \frac{g_i(x_i + h) - g_i(x_i)}{h} = \lim_{h \to 0} \frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x})}{h} = \frac{\partial f}{\partial x_i}(\mathbf{x})
    $$

    이 때문에 실제 계산에서는 다른 변수를 숫자로 취급하고 $x_i$ 에 대해서만 단변수 미분 공식을 적용하면 됩니다. 예를 들어 $f(x_1, x_2) = x_1^2 x_2 + \sin(x_2)$ 에서 $x_1$ 에 대해 편미분할 때 $x_2$ 와 $\sin(x_2)$ 는 상수 취급되므로 $\frac{\partial f}{\partial x_1} = 2 x_1 x_2 + 0 = 2 x_1 x_2$ 가 됩니다.

    **2단계: 여러 변수가 동시에 변할 때의 일차 근사(전미분)**

    이제 2변수 함수에서 $(x_1, x_2)$ 가 $(x_1 + \Delta x_1, x_2 + \Delta x_2)$ 로 동시에 아주 조금 이동했을 때 함수 값의 변화 $\Delta f$ 를 쪼개 봅니다. 중간점 $(x_1 + \Delta x_1, x_2)$ 를 더하고 빼서 변화량을 두 축의 이동으로 나눕니다.

    $$
    \Delta f = f(x_1 + \Delta x_1, x_2 + \Delta x_2) - f(x_1, x_2) = \bigl[f(x_1 + \Delta x_1, x_2 + \Delta x_2) - f(x_1 + \Delta x_1, x_2)\bigr] + \bigl[f(x_1 + \Delta x_1, x_2) - f(x_1, x_2)\bigr]
    $$

    각 대괄호에 평균값 정리를 적용하고 편미분이 연속이라고 가정하면($\Delta x_1, \Delta x_2 \to 0$ 일 때), 첫 번째 괄호는 약 $\frac{\partial f}{\partial x_2}(x_1, x_2)\Delta x_2$, 두 번째 괄호는 약 $\frac{\partial f}{\partial x_1}(x_1, x_2)\Delta x_1$ 이 됩니다. 이를 $n$ 개 변수로 일반화하면 다음의 **일차 선형 근사(first-order linear approximation)** 를 얻습니다.

    $$
    f(\mathbf{x} + \Delta \mathbf{x}) \approx f(\mathbf{x}) + \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}(\mathbf{x})\,\Delta x_i
    $$

    여기서 $\Delta \mathbf{x} = (\Delta x_1, \dots, \Delta x_n)^\top$ 은 미소 변위 벡터이며, 각 변수의 변화량에 해당 축의 편미분을 곱해 모두 더한 값이 전체 함수 변화량의 일차 근사가 됩니다.

### 1.3 미분 가능성과 전미분

주의할 점이 하나 있습니다. 단변수 함수에서는 도함수가 존재하면 함수가 연속이고 접선으로 잘 근사되지만, 다변수 함수에서는 **모든 편미분이 존재한다고 해서 함수가 반드시 연속이거나 매끄럽게 근사되는 것은 아닙니다**. 편미분은 오직 좌표축($\mathbf{e}_1, \dots, \mathbf{e}_n$) 방향만 확인하기 때문입니다.

함수 $f$ 가 점 $\mathbf{x}$ 에서 **전미분 가능(totally differentiable, 또는 단순히 differentiable)** 하다는 것은, 어떤 벡터 $\mathbf{g} \in \mathbb{R}^n$ 가 존재하여 변위 $\mathbf{h} \to \mathbf{0}$ 일 때 오차의 비율이 0으로 수렴한다는 뜻입니다.

$$
\lim_{\|\mathbf{h}\| \to 0} \frac{\bigl|f(\mathbf{x} + \mathbf{h}) - f(\mathbf{x}) - \mathbf{g}^\top \mathbf{h}\bigr|}{\|\mathbf{h}\|} = 0
$$

여기서 $\|\mathbf{h}\| = \sqrt{h_1^2 + \dots + h_n^2}$ 는 유클리드 노름입니다. 위 식이 성립하면 $\mathbf{g}$ 의 각 성분은 반드시 편미분 $\frac{\partial f}{\partial x_i}(\mathbf{x})$ 와 일치하며, 모든 편미분이 $\mathbf{x}$ 근방에서 존재하고 연속이면($C^1$ 함수) $f$ 는 항상 전미분 가능합니다. 이 조건이 만족될 때 **전미분(total differential)** $df$ 는 다음과 같이 씁니다.

$$
df = \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}\,dx_i
$$

---

## 2. 방향 도함수

편미분은 좌표축 $\mathbf{e}_1, \dots, \mathbf{e}_n$ 을 따라 움직일 때의 변화율만 알려 줍니다. 하지만 경사 하강법이나 최적화에서는 좌표축과 나란하지 않은 임의의 대각선 방향으로 움직여야 할 때가 훨씬 많습니다.

길이가 1인 단위 방향 벡터 $\mathbf{u} \in \mathbb{R}^n$ ($\|\mathbf{u}\|_2 = 1$) 가 주어졌을 때, 점 $\mathbf{x}$ 에서 $\mathbf{u}$ 방향으로 움직이는 $f$ 의 순간 변화율을 **방향 도함수(directional derivative)** 라 정의합니다.

$$
D_{\mathbf{u}} f(\mathbf{x}) = \lim_{h \to 0} \frac{f(\mathbf{x} + h\mathbf{u}) - f(\mathbf{x})}{h}
$$

단위 벡터 $\mathbf{u}$ 대신 길이가 1이 아닌 방향 벡터 $\mathbf{v} \neq \mathbf{0}$ 가 주어졌다면, 순수한 방향당 변화율을 재기 위해 먼저 정규화하여 $\mathbf{u} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$ 를 대입합니다. 정규화하지 않으면 $\mathbf{v}$ 의 길이가 커질수록 변화율도 덩달아 커져 방향만의 경사를 비교할 수 없기 때문입니다. (단, 문헌에 따라 정규화 없이 정의하는 **게이트 미분(Gâteaux derivative)** 을 $D_{\mathbf{v}} f$ 로 쓰기도 하므로 방향 도함수를 비교할 때는 $\|\mathbf{u}\|_2 = 1$ 조건을 확인해야 합니다.)

??? note "수식 배경과 전개: 방향 도함수 극한식의 내적 유도"

    방향 도함수의 극한식을 매번 직접 계산하지 않고도, 편미분과 내적만으로 계산할 수 있는 이유를 연쇄 법칙으로 확인합니다.

    **1단계: 직선 경로를 따라가는 합성 함수 설정**

    점 $\mathbf{x}$ 를 출발해 방향 $\mathbf{u} = (u_1, \dots, u_n)^\top$ 로 거리 $t$ 만큼 이동한 위치는 $\mathbf{r}(t) = \mathbf{x} + t\mathbf{u}$ 입니다. 각 좌표 성분은 다음과 같습니다.

    $$
    r_i(t) = x_i + t u_i \qquad (i = 1, \dots, n)
    $$

    이 경로 위에서 함수 값을 재는 단변수 함수 $\phi(t) = f(\mathbf{r}(t)) = f(x_1 + t u_1, \dots, x_n + t u_n)$ 을 놓으면, 방향 도함수는 정확히 $t = 0$ 에서의 미분계수 $\phi'(0)$ 입니다.

    $$
    D_{\mathbf{u}} f(\mathbf{x}) = \lim_{h \to 0} \frac{\phi(h) - \phi(0)}{h} = \phi'(0)
    $$

    **2단계: 일차 선형 근사(전미분 가능성) 적용**

    $f$ 가 $\mathbf{x}$ 에서 전미분 가능하면, 변위 $\mathbf{h} = h\mathbf{u}$ 를 일차 근사식에 대입할 수 있습니다.

    $$
    f(\mathbf{x} + h\mathbf{u}) - f(\mathbf{x}) = \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}(\mathbf{x})\,(h u_i) + o(|h|)
    $$

    여기서 $o(|h|)$ 는 $|h| \to 0$ 일 때 $\frac{o(|h|)}{|h|} \to 0$ 이 되는 고차 오차항입니다.

    **3단계: $h$ 로 나누고 극한 취하기**

    양변을 $h$ 로 나눈 뒤 $h \to 0$ 극한을 취하면, 고차 오차항은 $0$ 으로 사라지고 편미분과 방향 성분 $u_i$ 의 곱의 합만 남습니다.

    $$
    D_{\mathbf{u}} f(\mathbf{x}) = \lim_{h \to 0} \left( \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}(\mathbf{x})\,u_i + \frac{o(|h|)}{h} \right) = \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}(\mathbf{x})\,u_i
    $$

    이는 각 축의 편미분을 모은 벡터와 방향 벡터 $\mathbf{u}$ 의 표준 내적(dot product)과 정확히 같습니다. 특히 $\mathbf{u} = \mathbf{e}_i$ 를 대입하면 $D_{\mathbf{e}_i} f(\mathbf{x}) = \frac{\partial f}{\partial x_i}(\mathbf{x})$ 가 되어, 편미분은 방향 도함수의 특수한 경우임을 알 수 있습니다.

---

## 3. 그래디언트 벡터와 레이아웃 규약

### 3.1 그래디언트의 정의

전미분 가능한 스칼라 함수 $f : \mathbb{R}^n \to \mathbb{R}$ 의 모든 $1$ 차 편미분을 순서대로 묶어 만든 벡터를 **그래디언트(gradient)** 라 하며 $\nabla f(\mathbf{x})$ 또는 $\nabla_{\mathbf{x}} f(\mathbf{x})$ 로 표기합니다(기호 $\nabla$ 는 나블라, nabla 또는 del이라 읽습니다).

$$
\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1}(\mathbf{x}) \\ \frac{\partial f}{\partial x_2}(\mathbf{x}) \\ \vdots \\ \frac{\partial f}{\partial x_n}(\mathbf{x}) \end{bmatrix} \in \mathbb{R}^n
$$

이 표기를 사용하면 앞서 유도한 방향 도함수 공식을 두 벡터의 내적으로 매우 깔끔하게 쓸 수 있습니다.

$$
D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \langle \nabla f(\mathbf{x}), \mathbf{u} \rangle
$$

마찬가지로 일차 선형 근사도 그래디언트를 통해 한 줄로 표현됩니다.

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}
$$

### 3.2 분모 레이아웃 vs 분자 레이아웃 주의사항

행렬 미분 교재와 논문을 읽을 때 가장 자주 헷갈리는 부분이 **그래디언트를 열벡터로 쓰는지, 행벡터로 쓰는지**에 대한 표기 규약입니다. 두 주 교재가 택하는 관점 차이를 미리 짚어 두면 2장과 3장의 야코비안에서도 혼동이 없습니다.

| 규약 이름 | $\frac{\partial f}{\partial \mathbf{x}}$ 의 모양 ($f \in \mathbb{R}, \mathbf{x} \in \mathbb{R}^n$) | 특징과 주로 쓰이는 맥락 |
| --- | --- | --- |
| **분모 레이아웃 (Denominator layout)** | $n \times 1$ 열벡터 | 입력 $\mathbf{x}$ 와 같은 크기이므로 경사 하강법 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ 를 그대로 쓸 수 있습니다. |
| **분자 레이아웃 (Numerator layout)** | $1 \times n$ 행벡터 | *MML* 5장의 $\nabla_{\mathbf{x}} f = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right]$ 및 선형 사상($df = \mathbf{J}\,d\mathbf{x}$)과 부합합니다. |

*Mathematics for Machine Learning*(MML) 5장은 그래디언트를 $1 \times n$ 행벡터(분자 레이아웃)로 먼저 정의해 일반 야코비안의 특수 사례로 통일하고, 최적화 수식에서 열벡터가 필요할 때 전치($\nabla f^\top$)를 취하거나 열벡터 규약임을 명시합니다. 반면 *The Matrix Calculus You Need For Deep Learning*(Parr & Howard)은 편미분들을 먼저 정리한 뒤 야코비안을 행 단위로 쌓고, PyTorch 등 딥러닝 프레임워크는 경사 하강 갱신(`w = w - lr * grad`)의 편의를 위해 **입력과 동일한 모양의 열벡터(분모 레이아웃)** 로 그래디언트를 저장합니다.

이 노트에서는 혼란을 막기 위해 다음과 같이 규약을 고정합니다.
- $\nabla f(\mathbf{x})$ 는 입력 $\mathbf{x}$ 와 차원이 같은 **$n \times 1$ 열벡터**로 씁니다.
- 따라서 선형 근사나 방향 도함수에서는 내적을 위해 전치를 붙여 $\nabla f(\mathbf{x})^\top \mathbf{u}$ 로 씁니다.
- 반대로 2장에서 다룰 일반 야코비안 행렬 $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}$ 는 분자 레이아웃($m \times n$)을 따르므로, 스칼라 함수($m = 1$)의 야코비안은 $\mathbf{J}_f(\mathbf{x}) = \nabla f(\mathbf{x})^\top$ 인 $1 \times n$ 행벡터가 됩니다.

---

## 4. 등위면과 최대 상승·하강 방향

그래디언트 벡터는 단순히 "편미분을 모아 둔 배열"이 아닙니다. 기하학적으로 두 가지 결정적인 성질을 가집니다.

1. **최대 상승 방향(direction of steepest ascent)**: $\nabla f(\mathbf{x}) \neq \mathbf{0}$ 일 때, 함수 $f$ 가 가장 빠르게 증가하는 단위 방향은 $\mathbf{u}^* = \frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|_2}$ 이며, 그 최대 증가율은 $\|\nabla f(\mathbf{x})\|_2$ 입니다. 반대로 가장 빠르게 감소하는 **최대 하강 방향(steepest descent)** 은 $-\frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|_2}$ 입니다.
2. **등위면과의 직교성(orthogonality to level sets)**: 그래디언트 $\nabla f(\mathbf{x})$ 는 점 $\mathbf{x}$ 를 지나는 등위면(level set)에 항상 수직입니다.

### 4.1 코시-슈바르츠 부등식으로 보는 최대 상승·하강

내적의 기하학적 정의에 따르면, 임의의 단위 벡터 $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$) 와 그래디언트 $\nabla f(\mathbf{x})$ 사이의 각도를 $\theta$ 라 할 때 방향 도함수는 다음과 같습니다.

$$
D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \|\mathbf{u}\|_2 \cos\theta = \|\nabla f(\mathbf{x})\|_2 \cos\theta
$$

$\cos\theta$ 는 항상 $-1$ 과 $1$ 사이의 값을 가지므로(코시-슈바르츠 부등식), 다음 부등식이 성립합니다.

$$
-\|\nabla f(\mathbf{x})\|_2 \le D_{\mathbf{u}} f(\mathbf{x}) \le \|\nabla f(\mathbf{x})\|_2
$$

따라서 방향 $\mathbf{u}$ 에 따른 변화율은 $\theta$ 값에 따라 세 가지 특별한 의미를 가집니다.

- $\theta = 0$ ($\cos\theta = 1$): $\mathbf{u} = \frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|_2}$ 일 때 방향 도함수가 최댓값 $+\|\nabla f(\mathbf{x})\|_2$ 를 갖습니다. 즉 **그래디언트 방향이 최대 상승 방향**입니다.
- $\theta = \pi$ ($\cos\theta = -1$): $\mathbf{u} = -\frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|_2}$ 일 때 방향 도함수가 최솟값 $-\|\nabla f(\mathbf{x})\|_2$ 를 갖습니다. 즉 **음의 그래디언트 방향 $-\nabla f(\mathbf{x})$ 이 최대 하강 방향**입니다.
- $\theta = \frac{\pi}{2}$ ($\cos\theta = 0$): $\mathbf{u}$ 가 $\nabla f(\mathbf{x})$ 와 수직($\nabla f(\mathbf{x})^\top \mathbf{u} = 0$)일 때 1차 변화율이 $0$ 입니다.

### 4.2 등위선과 등위면

상수 $c \in \mathbb{R}$ 에 대해 함수 값이 $c$ 로 일정한 점들의 집합을 **등위집합(level set)** 이라 부릅니다.

$$
S_c = \{ \mathbf{x} \in \mathbb{R}^n \mid f(\mathbf{x}) = c \}
$$

- 입력이 2차원($n = 2$)이면 지도의 등고선과 같은 **등위선(level curve)** 이 됩니다.
- 입력이 3차원($n = 3$)이면 3차원 공간 속의 곡면인 **등위면(level surface)** 이 됩니다.

등위면 위를 따라 움직이면 고도가 변하지 않으므로 순간 변화율이 $0$ 이어야 합니다. 바로 이 사실에서 $\nabla f(\mathbf{x})$ 가 등위면의 접선(접평면)에 수직이라는 결론이 나옵니다.

??? note "수식 배경과 전개: 등위면의 접선과 그래디언트의 직교성"

    왜 그래디언트 벡터가 항상 등고선(등위면)에 수직으로 뻗어 나오는지 미분 가능한 곡선 경로를 이용해 엄밀히 확인합니다.

    **1단계: 등위면 위의 매끄러운 곡선 설정**

    점 $\mathbf{x}_0$ 가 등위면 $S_c = \{\mathbf{x} \mid f(\mathbf{x}) = c\}$ 위에 있다고 합시다. 이 등위면 위를 지나며 $t = 0$ 일 때 $\mathbf{x}_0$ 를 통과하는 미분 가능한 곡선 $\mathbf{r}(t) = (r_1(t), \dots, r_n(t))^\top$ 을 하나 잡습니다. 즉 다음이 성립합니다.

    $$
    \mathbf{r}(0) = \mathbf{x}_0, \qquad f(\mathbf{r}(t)) = c \quad (\text{모든 } t \text{ 에 대해})
    $$

    여기서 $\mathbf{r}'(0) = \left.\frac{d\mathbf{r}}{dt}\right|_{t=0}$ 는 점 $\mathbf{x}_0$ 에서 등위면에 접하는 **접벡터(tangent vector)** 입니다.

    **2단계: 양변을 $t$ 에 대해 미분**

    좌변 $f(\mathbf{r}(t))$ 는 $t$ 의 함수이지만 값이 항상 상수 $c$ 이므로, $t$ 에 대한 도함수는 $0$ 입니다. 다변수 연쇄 법칙(3장에서 자세히 다룸)을 적용하면 다음과 같습니다.

    $$
    \frac{d}{dt} f(\mathbf{r}(t)) = \sum_{i=1}^{n} \frac{\partial f}{\partial x_i}(\mathbf{r}(t)) \frac{dr_i}{dt}(t) = \nabla f(\mathbf{r}(t))^\top \mathbf{r}'(t) = 0
    $$

    **3단계: $t = 0$ 대입 및 직교성 확인**

    $t = 0$ 을 대입하면 $\mathbf{r}(0) = \mathbf{x}_0$ 이므로 다음 식을 얻습니다.

    $$
    \nabla f(\mathbf{x}_0)^\top \mathbf{r}'(0) = 0
    $$

    등위면 위의 어떤 곡선 $\mathbf{r}(t)$ 를 잡더라도 $t = 0$ 에서의 접벡터 $\mathbf{r}'(0)$ 와 $\nabla f(\mathbf{x}_0)$ 의 내적이 $0$ 입니다. 내적이 $0$ 이라는 것은 두 벡터가 서로 직교(orthogonal)한다는 뜻이므로, $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$ 이라면 **그래디언트 벡터는 점 $\mathbf{x}_0$ 에서의 등위면 접평면 전체에 수직**입니다.

---

## 5. 수치 예시: 2차 스칼라 함수의 편미분, 방향 도함수, 경사 하강

구체적인 함수로 편미분, 그래디언트, 방향 도함수, 등위선 접선과의 직교성, 그리고 경사 하강 1스텝을 직접 계산해 봅시다.

다음 2변수 스칼라 함수를 고려합니다.

$$
f(x_1, x_2) = x_1^2 + x_1 x_2 + \frac{1}{2} x_2^2
$$

현재 위치가 $\mathbf{x}_0 = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$ 일 때 함수 값은 다음과 같습니다.

$$
f(1, 2) = 1^2 + (1)(2) + \frac{1}{2}(2^2) = 1 + 2 + 2 = 5
$$

### 5.1 편미분과 그래디언트 계산

$x_1$ 에 대해 편미분할 때는 $x_2$ 를 상수로 보고, $x_2$ 에 대해 편미분할 때는 $x_1$ 을 상수로 봅니다.

$$
\frac{\partial f}{\partial x_1}(x_1, x_2) = 2x_1 + x_2, \qquad \frac{\partial f}{\partial x_2}(x_1, x_2) = x_1 + x_2
$$

따라서 임의의 점 $(x_1, x_2)^\top$ 에서의 그래디언트 벡터는 다음과 같습니다.

$$
\nabla f(x_1, x_2) = \begin{bmatrix} 2x_1 + x_2 \\ x_1 + x_2 \end{bmatrix}
$$

기준점 $\mathbf{x}_0 = (1, 2)^\top$ 를 대입하면 다음과 같습니다.

$$
\nabla f(1, 2) = \begin{bmatrix} 2(1) + 2 \\ 1 + 2 \end{bmatrix} = \begin{bmatrix} 4 \\ 3 \end{bmatrix}
$$

그래디언트의 크기(유클리드 노름)는 다음과 같습니다.

$$
\|\nabla f(1, 2)\|_2 = \sqrt{4^2 + 3^2} = \sqrt{16 + 9} = 5
$$

### 5.2 방향 도함수 비교

세 가지 서로 다른 단위 방향에서 방향 도함수를 계산해 보겠습니다.

1. **대각선 단위 방향** $\mathbf{u}_1 = \begin{bmatrix} 3/5 \\ 4/5 \end{bmatrix}$ ($\|\mathbf{u}_1\|_2 = \sqrt{(3/5)^2 + (4/5)^2} = 1$):

$$
D_{\mathbf{u}_1} f(1, 2) = \nabla f(1, 2)^\top \mathbf{u}_1 = 4 \cdot \frac{3}{5} + 3 \cdot \frac{4}{5} = \frac{12 + 12}{5} = \frac{24}{5} = 4.8
$$

2. **최대 상승 단위 방향** $\mathbf{u}^* = \frac{\nabla f(1, 2)}{\|\nabla f(1, 2)\|_2} = \begin{bmatrix} 4/5 \\ 3/5 \end{bmatrix}$:

$$
D_{\mathbf{u}^*} f(1, 2) = 4 \cdot \frac{4}{5} + 3 \cdot \frac{3}{5} = \frac{16 + 9}{5} = 5 = \|\nabla f(1, 2)\|_2
$$

실제로 $4.8 < 5$ 이므로 $\mathbf{u}^*$ 방향이 가장 가파른 상승 방향임을 확인할 수 있습니다.

3. **등위선 접선 방향** $\mathbf{v} = \begin{bmatrix} -3/5 \\ 4/5 \end{bmatrix}$:

$$
D_{\mathbf{v}} f(1, 2) = 4 \cdot \left(-\frac{3}{5}\right) + 3 \cdot \frac{4}{5} = \frac{-12 + 12}{5} = 0
$$

이 방향은 등위선 $f(x_1, x_2) = 5$ 에 접하는 방향이며, 일차 변화율이 정확히 $0$ 입니다.

<figure markdown>
![등위선 위의 네 단위 방향과 방향각에 따른 방향 도함수](images/01-gradient-level-curves.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 그래디언트, 등위선, 방향 도함수</span>

왼쪽은 $\mathbf{x}_0 = (1, 2)$ 에서 그린 네 단위 방향입니다. $\mathbf{u}^*$ 는 등위선 $f = 5$ 에 수직이고 $\mathbf{v}$ 는 등위선에 접합니다. 오른쪽은 방향각을 한 바퀴 돌릴 때의 방향 도함수입니다. 값은 $5\cos\theta$ 를 따라 $-5$ 와 $5$ 사이에서 변합니다.
</figcaption>
</figure>

### 5.3 경사 하강 한 스텝 확인

이 함수는 $f(x_1, x_2) = \frac{1}{2}x_1^2 + \frac{1}{2}(x_1 + x_2)^2 \ge 0$ 으로 고칠 수 있으므로 전역 최솟값이 $(0, 0)^\top$ 에서 $0$ 입니다. 현재 점 $\mathbf{x}_0 = (1, 2)^\top$ 에서 학습률 $\eta = 0.1$ 로 **최대 하강 방향($-\nabla f$)** 으로 한 걸음 이동하면 다음과 같습니다.

$$
\mathbf{x}_1 = \mathbf{x}_0 - \eta \nabla f(\mathbf{x}_0) = \begin{bmatrix} 1 \\ 2 \end{bmatrix} - 0.1 \begin{bmatrix} 4 \\ 3 \end{bmatrix} = \begin{bmatrix} 0.6 \\ 1.7 \end{bmatrix}
$$

새 위치에서의 함수 값을 계산하면 다음과 같습니다.

$$
f(0.6, 1.7) = 0.6^2 + (0.6)(1.7) + \frac{1}{2}(1.7^2) = 0.36 + 1.02 + 1.445 = 2.825 < 5
$$

반면 일차 선형 근사가 예측한 감소량은 $\nabla f(\mathbf{x}_0)^\top (-\eta \nabla f(\mathbf{x}_0)) = -0.1 \times 5^2 = -2.5$ 이므로 근사 예측값은 $5 - 2.5 = 2.5$ 입니다. 실제 값 $2.825$ 와의 차이 $+0.325$ 는 곡률(2차 도함수인 헤시안, 5장에서 다룸) 때문에 발생합니다.

<figure markdown>
![경사 하강 한 걸음과 일차 근사의 오차](images/01-gradient-descent-step.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 경사 하강 한 걸음과 일차 근사의 오차</span>

왼쪽은 $\mathbf{x}_0 = (1, 2)$ 에서 $\mathbf{x}_1 = (0.6, 1.7)$ 로 가는 한 걸음입니다. 오른쪽은 같은 직선 위에서 학습률 $\eta$ 를 바꾼 함수 값입니다. $\eta = 0.1$ 에서 일차 근사는 $2.5$, 실제 값은 $2.825$ 입니다. $\eta$ 가 커질수록 곡선이 직선에서 멀어지고, $\eta \approx 0.385$ 를 지나면 값이 다시 커집니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **경사 하강법(Gradient Descent)과 손실 지형**: [최적화 알고리즘](../../ai/d2l/09-optimization.md)과 [볼록 최적화](../convex-optimization/index.md)에서 다루는 경사 하강법의 갱신 규칙 $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \nabla_{\boldsymbol{\theta}} L(\boldsymbol{\theta}_t)$ 는 바로 1장에서 도출한 "음의 그래디언트가 국소적인 최대 하강 방향"이라는 정리에 기반합니다.
2. **조건수(condition number)와 등위선의 찌그러짐**: 등위선이 원형이면 그래디언트 방향($-\nabla L$)이 곧바로 최솟점을 향합니다. 그러나 신경망의 파라미터 스케일이 서로 달라 등위선이 좁고 긴 타원형으로 찌그러지면, 등위선에 수직인 그래디언트 방향이 최솟점이 아니라 계곡의 양쪽 벽을 번갈아 가리켜 지그재그 진동이 일어납니다. 이를 완화하기 위해 모멘텀이나 [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 같은 적응형 최적화 기법이 등장했습니다.
3. **고차원 최적화에서의 스칼라 손실**: [선형 분류](../../ai/d2l/02-linear-classification.md)나 [다층 퍼셉트론](../../ai/d2l/03-mlp.md)에서는 수만 개 이상의 파라미터를 가지지만 최종 손실은 여전히 하나의 스칼라입니다. 2장과 3장에서는 벡터·행렬 계층을 통과하는 합성 함수의 야코비안과 연쇄 법칙을 통해 이 거대한 그래디언트 $\nabla_{\boldsymbol{\theta}} L$ 을 효율적으로 계산하는 방법을 배웁니다.
4. **기울기 클리핑과 노름**: 학습 안정화를 위해 사용하는 gradient clipping 은 바로 그래디언트 벡터의 유클리드 노름 $\|\nabla L\|_2$ (즉 최대 상승률의 크기)가 임계값을 넘지 않도록 방향은 유지한 채 크기만 줄이는 연산입니다.

---

## 정리

- **편미분** $\frac{\partial f}{\partial x_i}$ 은 나머지 변수를 고정하고 $x_i$ 하나만 움직였을 때의 순간 변화율입니다.
- **방향 도함수** $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u}$ 는 단위 방향 $\mathbf{u}$ 로 이동할 때의 순간 변화율이며, 전미분 가능한 함수에서는 그래디언트와의 내적으로 구할 수 있습니다.
- **그래디언트 벡터** $\nabla f(\mathbf{x})$ 는 모든 1차 편미분을 모은 벡터로, 0이 아닐 때 함수 값이 가장 빠르게 커지는 방향(최대 상승 방향)을 가리키고 그 지점의 등위면에 수직입니다.
- **최대 하강 방향** $-\nabla f(\mathbf{x})$ 은 경사 하강법의 출발점이며, 선형 근사 오차와 곡률을 이해하려면 2차 미분인 헤시안이 필요합니다.

다음 장인 [2. 벡터 함수와 야코비안 행렬](02-vector-jacobian.md)에서는 출력까지 벡터로 확장될 때 그래디언트가 어떻게 **야코비안 행렬**로 일반화되는지 살펴봅니다. 기초 선형대수의 내적과 직교성은 [선형대수](../linear-algebra/index.md)에서, 경사 하강법의 수렴 분석은 [볼록 최적화](../convex-optimization/index.md)에서 함께 확인할 수 있습니다.
