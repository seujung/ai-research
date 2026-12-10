---
title: 4. 행렬 미분과 아다마르 곱
tags:
  - math
  - matrix-calculus
---

# 4. 행렬 미분과 아다마르 곱

신경망의 한 층은 본질적으로 행렬-벡터 곱 $\mathbf{z} = W\mathbf{x}$ 와 원소별 비선형 활성화 $\mathbf{a} = \sigma(\mathbf{z})$ 의 결합입니다. 앞 장에서 다룬 벡터 미분과 연쇄 법칙만으로도 이 연산들을 미분할 수는 있지만, 가중치 행렬 $W$ 에 대해 야코비안을 기계적으로 세우면 $3$차원 텐서가 등장해 계산이 복잡해집니다. 이 장에서는 스칼라 손실의 전미분과 **트레이스 트릭(trace trick)** 으로 행렬 기울기를 한 번에 구하는 법을 익히고, 원소별 연산의 대각 야코비안이 왜 **아다마르 곱(Hadamard product)** $\odot$ 으로 단순화되는지 정리합니다.

!!! info "원문과 자료"
    - 교재 1: Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* ([arXiv:1802.01528](https://arxiv.org/pdf/1802.01528)), Section 4 (Vector Calculus for Neural Networks)
    - 교재 2: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning* ([mml-book.github.io](https://mml-book.github.io/)), Chapter 5 Vector Calculus (5.3–5.5절)

## 1. 행렬-벡터 곱 $\mathbf{y} = W\mathbf{x}$ 의 미분

가중치 행렬 $W \in \mathbb{R}^{m \times n}$ 과 입력 열벡터 $\mathbf{x} \in \mathbb{R}^n$ 의 곱으로 정의되는 선형 변환을 생각해 봅시다.

$$
\mathbf{y} = W\mathbf{x} \in \mathbb{R}^m
$$

출력 벡터의 $k$번째 성분 $y_k$ 는 $W$ 의 $k$번째 행과 $\mathbf{x}$ 의 내적입니다.

$$
y_k = \sum_{j=1}^{n} W_{kj} x_j \quad (k = 1, \dots, m)
$$

이 식을 두 변수 $\mathbf{x}$ 와 $W$ 각각에 대해 미분하면 성격이 전혀 다른 두 결과가 나옵니다.

### 입력 벡터 $\mathbf{x}$ 에 대한 야코비안

$W$ 를 고정하고 $\mathbf{x}$ 에 대해 편미분하면, $\frac{\partial y_k}{\partial x_i} = W_{ki}$ 입니다. [2장](02-vector-jacobian.md)의 분자 배치(numerator layout) 정의에 따라 $(k, i)$ 원소가 $\frac{\partial y_k}{\partial x_i}$ 인 야코비안 행렬을 적으면 계수 행렬 $W$ 그 자체가 됩니다.

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = W \in \mathbb{R}^{m \times n}
$$

스칼라 손실 $L$ 에 대한 출력 기울기 $\mathbf{g}_{\mathbf{y}} = \nabla_{\mathbf{y}} L \in \mathbb{R}^m$ 이 주어졌을 때, [3장](03-chain-rule-backprop.md)의 역전파 규칙을 적용하면 입력에 대한 기울기는 전치 행렬 곱이 됩니다.

$$
\nabla_{\mathbf{x}} L = \left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^\top \nabla_{\mathbf{y}} L = W^\top \mathbf{g}_{\mathbf{y}} \in \mathbb{R}^n
$$

### 가중치 행렬 $W$ 에 대한 미분과 텐서 회피

반면 $\mathbf{y} \in \mathbb{R}^m$ 을 행렬 $W \in \mathbb{R}^{m \times n}$ 로 직접 미분하면, 출력 인덱스 $k \in \{1,\dots,m\}$ 와 행렬 인덱스 $(i, j)$ 를 모두 담기 위해 $m \times m \times n$ 크기의 $3$차원 텐서가 필요합니다. 하지만 딥러닝에서는 중간 벡터 $\mathbf{y}$ 의 각 성분이 스칼라 손실 $L$ 을 거쳐 하나로 합쳐지므로, $3$차원 텐서를 실제로 만들 필요가 없습니다.

스칼라 $L$ 을 행렬 $W$ 로 미분한 기울기 $\nabla_W L$ 은 **형상 일치 규칙(shape-matching convention)** 에 따라 $W$ 와 똑같은 $m \times n$ 행렬로 정의합니다.

$$
(\nabla_W L)_{ij} = \frac{\partial L}{\partial W_{ij}} \quad (1 \le i \le m,\ 1 \le j \le n)
$$

이렇게 정의하면 경사 하강법 업데이트 $W \leftarrow W - \eta \nabla_W L$ 을 차원 변환 없이 바로 수행할 수 있습니다. 연쇄 법칙을 성분별로 적용하면 $\nabla_W L$ 은 출력 기울기 $\mathbf{g}_{\mathbf{y}}$ 와 입력 $\mathbf{x}$ 의 **외적(outer product)** 이 됩니다.

$$
\nabla_W L = \mathbf{g}_{\mathbf{y}} \mathbf{x}^\top \in \mathbb{R}^{m \times n}
$$

??? note "수식 배경과 전개: $3$차원 텐서가 역전파에서 외적으로 붕괴하는 과정"
    먼저 $y_k = \sum_{r=1}^{n} W_{kr} x_r$ 를 성분 $W_{ij}$ 로 편미분해 봅시다. 합 안의 항 중 $W_{ij}$ 를 포함하는 것은 $k = i$ 이고 $r = j$ 인 단 하나의 항뿐입니다. 이를 크로네커 델타 $\delta_{ki}$ ($\delta_{ki} = 1$ if $k = i$, else $0$)로 적으면 다음과 같습니다.

    $$
    \frac{\partial y_k}{\partial W_{ij}} = \delta_{ki} x_j
    $$

    이 식에는 인덱스 $k, i, j$ 세 개가 등장하므로 그 자체로는 $m \times m \times n$ 텐서입니다. 이제 스칼라 손실 $L$ 이 $\mathbf{y}$ 를 통해서만 $W$ 에 의존한다고 두고 다변수 연쇄 법칙을 적용합니다.

    $$
    (\nabla_W L)_{ij} = \frac{\partial L}{\partial W_{ij}} = \sum_{k=1}^{m} \frac{\partial L}{\partial y_k} \frac{\partial y_k}{\partial W_{ij}}
    $$

    앞에서 구한 편미분 $\frac{\partial y_k}{\partial W_{ij}} = \delta_{ki} x_j$ 를 대입하면, $k \ne i$ 인 항은 $\delta_{ki} = 0$ 이 되어 모두 사라지고 $k = i$ 인 항 하나만 남습니다.

    $$
    (\nabla_W L)_{ij} = \sum_{k=1}^{m} (\mathbf{g}_{\mathbf{y}})_k \, \delta_{ki} x_j = (\mathbf{g}_{\mathbf{y}})_i x_j
    $$

    여기서 $(\mathbf{g}_{\mathbf{y}})_i = \frac{\partial L}{\partial y_i}$ 는 열벡터 $\mathbf{g}_{\mathbf{y}} \in \mathbb{R}^m$ 의 $i$번째 원소이고, $x_j$ 는 열벡터 $\mathbf{x} \in \mathbb{R}^n$ 의 $j$번째 원소입니다. 두 벡터의 원소 곱 $(\mathbf{g}_{\mathbf{y}})_i x_j$ 를 $(i, j)$ 성분으로 가지는 행렬이 바로 외적 $\mathbf{g}_{\mathbf{y}} \mathbf{x}^\top$ 입니다.

    $$
    \nabla_W L = \mathbf{g}_{\mathbf{y}} \mathbf{x}^\top
    $$

    즉 $k = i$ 일 때만 값이 살아남는 희소 구조 덕분에 $O(m^2 n)$ 텐서를 저장하지 않고 $O(mn)$ 외적 한 번으로 정확한 기울기를 얻습니다.

---

## 2. 전치·트레이스 트릭과 행렬 미분 공식

미니배치 학습이나 어텐션 연산처럼 행렬 여러 개가 연달아 곱해지는 식에서는 매번 인덱스를 풀어서 $\sum_{k,l,\dots}$ 를 계산하기가 번거롭습니다. 이때 **전미분(differential)** $df$ 와 **대각합(trace)** 을 결합하면 인덱스 합 없이 대수적인 변형만으로 $\nabla_W f$ 를 구할 수 있습니다.

### 전미분과 트레이스 내적의 연결

스칼라 함수 $f(X)$ ($X \in \mathbb{R}^{m \times n}$)에 대해 변수 행렬을 아주 조금 변화($dX$)시켰을 때의 일차 근사 변화량 $df$ 는 각 성분의 편미분과 변화량의 곱의 합입니다.

$$
df = \sum_{i=1}^{m} \sum_{j=1}^{n} \frac{\partial f}{\partial X_{ij}} dX_{ij} = \operatorname{tr}\!\left((\nabla_X f)^\top dX\right)
$$

두 행렬 $A, B \in \mathbb{R}^{m \times n}$ 의 성분별 곱의 합은 프로베니우스 내적 $\langle A, B \rangle_F = \operatorname{tr}(A^\top B)$ 와 같기 때문입니다. 따라서 어떤 스칼라 식 $f(X)$ 의 미소 변화 $df$ 를 다음과 같은 표준형으로 정리해 내면, $dX$ 앞에 놓인 행렬 $G$ 의 전치 또는 $G$ 자체가 곧 기울기 $\nabla_X f$ 가 됩니다.

$$
df = \operatorname{tr}(G^\top dX) \iff \nabla_X f = G
$$

### 트레이스 트릭의 핵심 항등식

전미분을 표준형 $\operatorname{tr}(G^\top dX)$ 로 변형할 때 다음 네 가지 규칙을 반복해서 씁니다. (상수 행렬 $A$ 의 미소 변화는 $dA = 0$ 입니다.)

1. **선형성과 미분 교환**: $d(A + B) = dA + dB$, $d(\operatorname{tr}(M)) = \operatorname{tr}(dM)$, $d(M^\top) = (dM)^\top$
2. **행렬 곱의 미분(곱의 법칙)**: $d(AB) = (dA)B + A(dB)$ (행렬 곱은 교환법칙이 성립하지 않으므로 좌우 순서를 유지해야 합니다)
3. **순환 불변성(cyclic property)**: 행렬 곱의 차원이 맞는 한 맨 뒤 행렬을 맨 앞으로 옮겨도 대각합은 변하지 않습니다.

$$
\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA)
$$

4. **전치 불변성**: $\operatorname{tr}(M^\top) = \operatorname{tr}(M)$

### 자주 쓰이는 행렬 미분 공식

트레이스 트릭을 적용하면 딥러닝과 선형대수에서 자주 등장하는 공식들이 한눈에 유도됩니다.

- **쌍선형 형식과 선형층**: $f(W) = \mathbf{u}^\top W \mathbf{x}$ ($\mathbf{u} \in \mathbb{R}^m, \mathbf{x} \in \mathbb{R}^n$)

$$
df = \mathbf{u}^\top (dW) \mathbf{x} = \operatorname{tr}\!\left(\mathbf{u}^\top (dW) \mathbf{x}\right) = \operatorname{tr}\!\left(\mathbf{x} \mathbf{u}^\top dW\right) \implies \nabla_W f = (\mathbf{x}\mathbf{u}^\top)^\top = \mathbf{u}\mathbf{x}^\top
$$

- **이차 형식(quadratic form)**: $f(\mathbf{x}) = \mathbf{x}^\top A \mathbf{x}$ ($A \in \mathbb{R}^{n \times n}$)

$$
df = (d\mathbf{x})^\top A \mathbf{x} + \mathbf{x}^\top A (d\mathbf{x}) = \mathbf{x}^\top A^\top d\mathbf{x} + \mathbf{x}^\top A d\mathbf{x} = \operatorname{tr}\!\left(\mathbf{x}^\top (A^\top + A) d\mathbf{x}\right) \implies \nabla_{\mathbf{x}} f = (A + A^\top)\mathbf{x}
$$

특히 $A$ 가 대칭 행렬($A^\top = A$)이면 $\nabla_{\mathbf{x}}(\mathbf{x}^\top A \mathbf{x}) = 2A\mathbf{x}$ 입니다.

- **배치 선형 회귀 손실**: $f(W) = \frac{1}{2}\|XW - Y\|_F^2$ ($X \in \mathbb{R}^{B \times n}$, $W \in \mathbb{R}^{n \times m}$, $Y \in \mathbb{R}^{B \times m}$)

$$
\nabla_W \left(\frac{1}{2}\|XW - Y\|_F^2\right) = X^\top (XW - Y)
$$

??? note "수식 배경과 전개: 트레이스 트릭으로 배치 행렬 미분 유도하기"
    프로베니우스 노름의 제곱은 $\operatorname{tr}(E^\top E)$ 로 쓸 수 있습니다. 오차 행렬 $E = XW - Y$ 를 도입하면 목적 함수는 다음과 같습니다.

    $$
    f(W) = \frac{1}{2} \operatorname{tr}(E^\top E)
    $$

    여기에 전미분 연산자 $d$ 를 씌웁니다. $\operatorname{tr}$ 과 $d$ 는 교환 가능하고 곱의 법칙을 쓰면 다음과 같이 전개됩니다.

    $$
    df = \frac{1}{2} \operatorname{tr}\!\left(d(E^\top E)\right) = \frac{1}{2} \operatorname{tr}\!\left((dE)^\top E + E^\top dE\right)
    $$

    첫째 항에 전치 불변성 $\operatorname{tr}((dE)^\top E) = \operatorname{tr}(((dE)^\top E)^\top) = \operatorname{tr}(E^\top dE)$ 를 적용하면 두 항이 똑같아져 $\frac{1}{2}$ 이 약분됩니다.

    $$
    df = \operatorname{tr}(E^\top dE)
    $$

    이제 $E = XW - Y$ 에서 $X, Y$ 는 상수 행렬이므로 $dX = 0, dY = 0$ 이며 따라서 $dE = X\,dW$ 입니다. 이를 대입하고 순환 불변성을 써서 $dW$ 를 맨 오른쪽으로 둡니다.

    $$
    df = \operatorname{tr}(E^\top X\, dW) = \operatorname{tr}\!\left((X^\top E)^\top dW\right)
    $$

    표준형 $df = \operatorname{tr}(G^\top dW)$ 와 비교하면 $G = X^\top E = X^\top(XW - Y)$ 임을 바로 읽을 수 있습니다.

    $$
    \nabla_W f = X^\top(XW - Y)
    $$

    인덱스 합 $\sum_{b,i,j}$ 를 한 번도 쓰지 않고 행렬 곱의 차원과 전치 위치까지 정확히 얻었습니다. 만약 행렬 $W$ 가 왼쪽에 곱해지는 형태 $f(W) = \frac{1}{2}\|WX - Y\|_F^2$ 라면 $dE = (dW)X$ 가 되어 순환 이동 후 $\nabla_W f = (WX - Y)X^\top$ 가 됩니다.

---

## 3. 원소별 연산과 아다마르 곱(Hadamard product) 미분

신경망에서는 행렬 곱셈 뒤에 ReLU, 시그모이드, $\tanh$ 같은 원소별 활성화 함수를 적용하거나, LSTM·GRU·SwiGLU처럼 두 벡터의 같은 위치 원소끼리 곱하는 게이팅 연산을 자주 씁니다. 같은 크기의 두 행렬(또는 벡터) $A, B \in \mathbb{R}^{m \times n}$ 의 **아다마르 곱** $A \odot B$ 는 위치별 곱으로 정의됩니다.

$$
(A \odot B)_{ij} = A_{ij} B_{ij}
$$

아다마르 곱은 일반적인 행렬 곱과 달리 교환법칙($A \odot B = B \odot A$)과 결합법칙이 모두 성립합니다.

### 원소별 활성화 함수와 대각 야코비안

벡터 $\mathbf{z} \in \mathbb{R}^m$ 에 스칼라 함수 $\phi : \mathbb{R} \to \mathbb{R}$ 를 각 원소마다 독립적으로 적용한 결과를 $\mathbf{a} = \phi(\mathbf{z}) \in \mathbb{R}^m$ 이라고 합시다. 즉 $a_i = \phi(z_i)$ 입니다. $i \ne j$ 일 때 $a_i$ 는 $z_j$ 에 전혀 의존하지 않으므로 비대각 편미분은 모두 $0$ 입니다.

$$
\frac{\partial a_i}{\partial z_j} = \begin{cases} \phi'(z_i) & (i = j) \\ 0 & (i \ne j) \end{cases}
$$

따라서 $\mathbf{a}$ 의 야코비안은 $\phi'(\mathbf{z})$ 를 대각선에 배치한 **대각 행렬(diagonal matrix)** 이 됩니다.

$$
\frac{\partial \mathbf{a}}{\partial \mathbf{z}} = \operatorname{diag}(\phi'(\mathbf{z})) = \begin{bmatrix} \phi'(z_1) & 0 & \cdots & 0 \\ 0 & \phi'(z_2) & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & \phi'(z_m) \end{bmatrix}
$$

대각 행렬 $\operatorname{diag}(\mathbf{d})$ 를 임의의 벡터 $\mathbf{v}$ 에 곱하면 각 행 $i$ 에서 $d_i v_i$ 만 남으므로 아다마르 곱 $\mathbf{d} \odot \mathbf{v}$ 와 완전히 같습니다. 그 덕분에 스칼라 손실 $L$ 의 역전파에서 $m \times m$ 대각 야코비안을 실제로 만들지 않고 $O(m)$ 아다마르 곱 한 번으로 기울기를 전파할 수 있습니다.

$$
\nabla_{\mathbf{z}} L = \operatorname{diag}(\phi'(\mathbf{z}))^\top \nabla_{\mathbf{a}} L = \phi'(\mathbf{z}) \odot \nabla_{\mathbf{a}} L
$$

### 두 함수의 아다마르 곱 $\mathbf{z} = \mathbf{f}(\mathbf{x}) \odot \mathbf{g}(\mathbf{x})$ 미분

두 벡터 함수 $\mathbf{f}(\mathbf{x}), \mathbf{g}(\mathbf{x}) \in \mathbb{R}^m$ 를 원소별로 곱한 $\mathbf{z} = \mathbf{f}(\mathbf{x}) \odot \mathbf{g}(\mathbf{x})$ 를 생각해 봅시다. $i$번째 성분 $z_i = f_i(\mathbf{x}) g_i(\mathbf{x})$ 에 곱의 미분법을 적용하면 다음을 얻습니다.

$$
\frac{\partial z_i}{\partial x_j} = g_i(\mathbf{x}) \frac{\partial f_i}{\partial x_j} + f_i(\mathbf{x}) \frac{\partial g_i}{\partial x_j}
$$

이를 야코비안 행렬 전체로 묶으면 각 항이 대각 행렬과 야코비안의 곱으로 표현됩니다.

$$
\frac{\partial (\mathbf{f} \odot \mathbf{g})}{\partial \mathbf{x}} = \operatorname{diag}(\mathbf{g}(\mathbf{x})) \frac{\partial \mathbf{f}}{\partial \mathbf{x}} + \operatorname{diag}(\mathbf{f}(\mathbf{x})) \frac{\partial \mathbf{g}}{\partial \mathbf{x}}
$$

특히 역전파에서 스칼라 손실 $L$ 의 기울기 $\mathbf{u} = \nabla_{\mathbf{z}} L$ 이 주어졌을 때, 두 분기 $\mathbf{f}$ 와 $\mathbf{g}$ 로 내려보내는 기울기는 다음과 같이 대칭적인 아다마르 곱 형태가 됩니다.

$$
\nabla_{\mathbf{f}} L = \mathbf{u} \odot \mathbf{g}, \qquad \nabla_{\mathbf{g}} L = \mathbf{u} \odot \mathbf{f}
$$

??? note "수식 배경과 전개: 원소별 미분에서 대각 야코비안이 아다마르 곱이 되는 과정"
    스칼라 손실 $L$ 이 $\mathbf{z} = \mathbf{f}(\mathbf{x}) \odot \mathbf{g}(\mathbf{x})$ 를 거쳐 입력 $\mathbf{x} \in \mathbb{R}^n$ 에 의존할 때, $x_j$ 에 대한 편미분을 성분별로 전개해 봅시다.

    $$
    \frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial z_i} \frac{\partial z_i}{\partial x_j} = \sum_{i=1}^{m} u_i \left( g_i \frac{\partial f_i}{\partial x_j} + f_i \frac{\partial g_i}{\partial x_j} \right)
    $$

    여기서 $u_i = \frac{\partial L}{\partial z_i}$ 입니다. 합을 두 부분으로 쪼개면 다음과 같습니다.

    $$
    \frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} (u_i g_i) \frac{\partial f_i}{\partial x_j} + \sum_{i=1}^{m} (u_i f_i) \frac{\partial g_i}{\partial x_j}
    $$

    첫 번째 괄호 $u_i g_i$ 는 두 벡터 $\mathbf{u}$ 와 $\mathbf{g}$ 의 아다마르 곱 $(\mathbf{u} \odot \mathbf{g})_i$ 이고, 두 번째 괄호 $u_i f_i$ 는 $(\mathbf{u} \odot \mathbf{f})_i$ 입니다. 이를 벡터 행렬 표기로 다시 모으면 다음과 같습니다.

    $$
    \nabla_{\mathbf{x}} L = \left(\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right)^\top (\mathbf{u} \odot \mathbf{g}) + \left(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\right)^\top (\mathbf{u} \odot \mathbf{f})
    $$

    이 식은 게이트 메커니즘(예: $\mathbf{z} = \text{gate} \odot \text{value}$)을 역전파할 때, 한쪽 분기의 기울기가 **상대편 분기의 값과 상류 기울기의 아다마르 곱** 으로 전달된다는 직관을 그대로 수식으로 보여 줍니다. 게이트 값이 $0$ 에 가까우면 값 분기로 흐르는 기울기도 $0$ 에 가깝게 차단됩니다.

---

## 4. 수치 예제: 게이트가 포함된 선형층의 순전파와 역전파

이제 구체적인 숫자를 넣어 선형 변환, 원소별 활성화, 아다마르 곱을 모두 거치는 작은 신경망 블록의 기울기를 손으로 직접 계산해 봅시다.

다음 입력 $\mathbf{x} \in \mathbb{R}^2$, 가중치 $W \in \mathbb{R}^{2 \times 2}$, 고정 게이트 $\mathbf{g} \in \mathbb{R}^2$, 정답 벡터 $\mathbf{t} \in \mathbb{R}^2$ 가 주어졌다고 합시다.

$$
\mathbf{x} = \begin{bmatrix} 1 \\ -1 \end{bmatrix}, \quad W = \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix}, \quad \mathbf{g} = \begin{bmatrix} 0.5 \\ 2 \end{bmatrix}, \quad \mathbf{t} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}
$$

연산 그래프는 다음과 같습니다 ($\operatorname{ReLU}(z) = \max(0, z)$).

$$
\mathbf{z} = W\mathbf{x}, \quad \mathbf{h} = \operatorname{ReLU}(\mathbf{z}), \quad \mathbf{y} = \mathbf{g} \odot \mathbf{h}, \quad L = \frac{1}{2}\|\mathbf{y} - \mathbf{t}\|_2^2
$$

### 1단계: 순전파(Forward Pass)

차례대로 값을 계산합니다.

$$
\mathbf{z} = \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 3(1) + 1(-1) \\ 1(1) + 2(-1) \end{bmatrix} = \begin{bmatrix} 2 \\ -1 \end{bmatrix}
$$

$$
\mathbf{h} = \operatorname{ReLU}\!\left(\begin{bmatrix} 2 \\ -1 \end{bmatrix}\right) = \begin{bmatrix} 2 \\ 0 \end{bmatrix}
$$

$$
\mathbf{y} = \begin{bmatrix} 0.5 \\ 2 \end{bmatrix} \odot \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}
$$

$$
L = \frac{1}{2}\left((1 - 2)^2 + (0 - 1)^2\right) = \frac{1}{2}(1 + 1) = 1
$$

### 2단계: 역전파(Backward Pass)

출력에서 입력 쪽으로 거꾸로 기울기를 계산합니다.

1. **손실의 출력 기울기** $\nabla_{\mathbf{y}} L$:

$$
\nabla_{\mathbf{y}} L = \mathbf{y} - \mathbf{t} = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - \begin{bmatrix} 2 \\ 1 \end{bmatrix} = \begin{bmatrix} -1 \\ -1 \end{bmatrix}
$$

2. **아다마르 곱 게이트 통과** $\nabla_{\mathbf{h}} L$:

$\mathbf{y} = \mathbf{g} \odot \mathbf{h}$ 이므로 3절의 공식에 따라 상대편 벡터 $\mathbf{g}$ 를 원소별로 곱합니다.

$$
\nabla_{\mathbf{h}} L = \mathbf{g} \odot \nabla_{\mathbf{y}} L = \begin{bmatrix} 0.5 \\ 2 \end{bmatrix} \odot \begin{bmatrix} -1 \\ -1 \end{bmatrix} = \begin{bmatrix} -0.5 \\ -2 \end{bmatrix}
$$

3. **원소별 ReLU 통과** $\nabla_{\mathbf{z}} L$:

$\mathbf{z} = [2, -1]^\top$ 에서 첫 번째 성분은 양수(도함수 $1$), 두 번째 성분은 음수(도함수 $0$)입니다. 따라서 $\operatorname{ReLU}'(\mathbf{z}) = [1, 0]^\top$ 이며 아다마르 곱으로 걸러집니다.

$$
\nabla_{\mathbf{z}} L = \operatorname{ReLU}'(\mathbf{z}) \odot \nabla_{\mathbf{h}} L = \begin{bmatrix} 1 \\ 0 \end{bmatrix} \odot \begin{bmatrix} -0.5 \\ -2 \end{bmatrix} = \begin{bmatrix} -0.5 \\ 0 \end{bmatrix}
$$

4. **가중치 기울기 $\nabla_W L$ 과 입력 기울기 $\nabla_{\mathbf{x}} L$**:

1절의 외적 공식과 전치 행렬 곱 공식을 그대로 적용합니다.

$$
\nabla_W L = (\nabla_{\mathbf{z}} L) \mathbf{x}^\top = \begin{bmatrix} -0.5 \\ 0 \end{bmatrix} \begin{bmatrix} 1 & -1 \end{bmatrix} = \begin{bmatrix} -0.5 & 0.5 \\ 0 & 0 \end{bmatrix}
$$

$$
\nabla_{\mathbf{x}} L = W^\top (\nabla_{\mathbf{z}} L) = \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} -0.5 \\ 0 \end{bmatrix} = \begin{bmatrix} -1.5 \\ -0.5 \end{bmatrix}
$$

결과를 검증해 봅시다. $W_{11}$ 을 $3$ 에서 $3 + \epsilon$ ($\epsilon = 0.01$)으로 살짝 늘리면 $z_1 = 2 + 0.01$, $h_1 = 2.01$, $y_1 = 1.005$ 가 되고 $L = \frac{1}{2}((-0.995)^2 + (-1)^2) \approx 0.9950125$ 로 감소합니다. 변화율 $\frac{\Delta L}{\epsilon} \approx \frac{-0.0049875}{0.01} \approx -0.5$ 로 $(\nabla_W L)_{11} = -0.5$ 와 정확히 일치합니다. 한편 두 번째 뉴런은 $z_2 = -1 < 0$ 이었으므로 ReLU 단계에서 기울기가 차단되어 $W$ 의 두 번째 행 기울기가 모두 $0$ 이 되었습니다.

<figure markdown>
![게이트가 있는 선형층에서 뉴런별 순전파 값과 역전파 기울기](images/04-gated-layer-backprop.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 게이트가 있는 선형층의 뉴런별 기울기 흐름</span>

두 뉴런을 줄마다 나누어 그렸습니다. 원소별 연산은 같은 줄 안에서만 값을 주고받습니다. 뉴런 1의 기울기는 게이트 $0.5$ 와 ReLU 도함수 $1$ 을 곱해 $-0.5$ 로 전달됩니다. 뉴런 2의 기울기 $-2$ 는 ReLU 도함수 $0$ 을 만나 사라집니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **다층 퍼셉트론(MLP)의 역전파**: [MLP](../../ai/d2l/03-mlp.md)의 미니배치 학습에서는 $Z = XW + \mathbf{1}\mathbf{b}^\top$ 형태의 행렬 곱이 기본입니다. 이때 역전파 공식 $\nabla_W L = X^\top \nabla_Z L$ 과 편향 기울기 $\nabla_{\mathbf{b}} L = \sum_{b=1}^B (\nabla_Z L)_{b,:}$ 는 2절의 트레이스 트릭으로 바로 도출됩니다.
- **게이팅 메커니즘과 아다마르 곱**: LSTM과 GRU 같은 [순환 신경망](../../ai/d2l/06-rnn.md), 트랜스포머의 SwiGLU FFN, 그리고 [Mamba](../../llm-models/nvidia-mamba.md) 같은 상태 공간 모델은 망각 게이트나 출력 게이트를 아다마르 곱 $\mathbf{g} \odot \mathbf{h}$ 로 구현합니다. 아다마르 곱은 경로를 덧셈처럼 열어 두면서도 선택적으로 기울기를 조절할 수 있게 해 줍니다.
- **어텐션의 행렬 미분**: [스케일드 닷-프로덕트 어텐션](../../ai/attention/01-scaled-dot-product.md)과 [트랜스포머](../../ai/d2l/08-attention-transformer.md)는 $Q K^\top$ 와 $A V$ 라는 행렬 곱의 연속입니다. 어텐션 행렬 $A$ 에 대한 손실 기울기 $\nabla_V L = A^\top \nabla_O L$, $\nabla_A L = (\nabla_O L) V^\top$ 역시 본질적으로 $\operatorname{tr}(G^\top d(AV))$ 트레이스 트릭의 직접적인 응용입니다.
- **행렬 기하와 옵티마이저**: 최근 대규모 언어 모델 학습에서 주목받는 [Muon 옵티마이저](../../ai/llm-techniques/optimizer/03-muon.md)는 가중치 기울기 행렬 $\nabla_W L$ 을 스칼라 원소들의 나열이 아니라 고유한 행렬 공간(스펙트럼 노름 제약 하의 급경사 하강) 위에서 다룹니다. 행렬 미분에서 $W$ 와 같은 형상으로 기울기 $\nabla_W L$ 을 정의하는 것은 이러한 행렬 단위 최적화의 출발점입니다.

---

## 정리

| 연산 | 순전파 | 역전파 입력: $\mathbf{g}_{\mathbf{y}} = \nabla_{\mathbf{y}} L$ (또는 $G_Y$) | 핵심 아이디어 |
| :--- | :--- | :--- | :--- |
| 행렬-벡터 곱 | $\mathbf{y} = W\mathbf{x}$ | $\nabla_{\mathbf{x}} L = W^\top \mathbf{g}_{\mathbf{y}}$, $\nabla_W L = \mathbf{g}_{\mathbf{y}}\mathbf{x}^\top$ | $3$차원 텐서를 외적으로 우회 |
| 배치 행렬 곱 | $Y = XW$ | $\nabla_X L = G_Y W^\top$, $\nabla_W L = X^\top G_Y$ | $dL = \operatorname{tr}(G_Y^\top dY)$ 순환 이동 |
| 원소별 활성화 | $\mathbf{a} = \phi(\mathbf{z})$ | $\nabla_{\mathbf{z}} L = \phi'(\mathbf{z}) \odot \nabla_{\mathbf{a}} L$ | 대각 야코비안 = 아다마르 곱 |
| 아다마르 곱 | $\mathbf{y} = \mathbf{f} \odot \mathbf{g}$ | $\nabla_{\mathbf{f}} L = \mathbf{g} \odot \mathbf{g}_{\mathbf{y}}$, $\nabla_{\mathbf{g}} L = \mathbf{f} \odot \mathbf{g}_{\mathbf{y}}$ | 상대 분기의 값과 상류 기울기 곱 |

- 앞 장의 벡터 야코비안과 연쇄 법칙은 [2. 벡터 함수와 야코비안 행렬](02-vector-jacobian.md) 및 [3. 다변수 연쇄 법칙과 역전파](03-chain-rule-backprop.md)를 참고하십시오.
- 대각합과 전치의 대수적 성질은 [선형대수](../linear-algebra/index.md)에서 자세히 다룹니다.
- 다음 장인 [5. 헤시안 행렬과 2차 테일러 근사](05-hessian-taylor.md)에서는 일차 기울기를 한 번 더 미분해 손실 함수의 곡률과 안장점을 판정하는 방법을 배웁니다.
