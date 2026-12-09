---
title: "부록: 공간의 연산과 행렬 분해"
tags:
  - math
  - linear-algebra
  - matrix-factorization
---

# 부록. 공간의 연산과 행렬 분해

이 노트는 책의 부록 A, C, F를 정리합니다.
부록 A는 두 부분 공간에서 새 공간을 만드는 네 가지 연산(교집합, 합, 곱, 텐서 곱)을 다룹니다. 마지막 절은 두 행렬의 크로네커 곱입니다.
부록 C는 본문에 나온 행렬 분해를 한 목록으로 모읍니다. 부록 F는 가역 행렬과 특이 행렬의 동치 조건을 한 표로 요약합니다.
부록 B(조르당 형식)는 [5장](05-eigenvalues.md)의 5.6절에서 다룹니다.

## A. 공간의 교집합, 합, 곱 (부록 A)

### A.1 두 벡터 공간의 교집합

$V$ 와 $W$ 가 한 벡터 공간의 부분 공간이면 **교집합** $V \cap W$ 도 부분 공간입니다.
$x$ 와 $y$ 가 $V$ 와 $W$ 에 모두 속하면 $x + y$ 와 $cx$ 도 두 공간에 모두 속하기 때문입니다.
원점을 지나는 두 평면은 부분 공간에서 만납니다. 부분 공간 여러 개, 또는 무한히 많은 부분 공간의 교집합도 부분 공간입니다.

책은 세 가지 예시를 듭니다(교재 p.459).

1. 서로 직교하는 두 부분 공간의 교집합은 $\{0\}$ 입니다. 자기 자신과 직교하는 벡터는 영벡터뿐입니다.
2. $n \times n$ 상삼각 행렬의 공간과 하삼각 행렬의 공간의 교집합은 대각 행렬의 공간입니다.
3. 두 영공간의 교집합은 두 행렬을 쌓은 더 큰 행렬의 영공간입니다.

$$
N(A) \cap N(B) = N(C), \qquad C = \begin{bmatrix} A \\ B \end{bmatrix}
$$

$Cx = 0$ 이려면 $Ax = 0$ 과 $Bx = 0$ 이 모두 성립해야 합니다. 행을 더 쌓을수록 영공간은 작아집니다.

### A.2 두 벡터 공간의 합

두 부분 공간의 **합집합** $V \cup W$ 는 일반적으로 부분 공간이 아닙니다.
예를 들어 $x$ 축과 $y$ 축을 합친 집합은 부분 공간이 아닙니다. $(1, 0) + (0, 1)$ 이 어느 축에도 없기 때문입니다.
따라서 합집합 대신 **합**을 씁니다.

$$
V + W = \{ v + w : v \in V,\ w \in W \}
$$

$V + W$ 는 $V$ 와 $W$ 를 모두 포함하는 가장 작은 부분 공간입니다.
평면에서 서로 다른 두 직선의 합은 평면 전체입니다. 두 직선이 직교하지 않아도 같습니다.
$V$ 가 $x$ 축이고 $W$ 가 직선 $x = y$ 이면, 벡터 $(5, 3)$ 은 다음처럼 나뉩니다.

$$
(5, 3) = \underbrace{(2, 0)}_{V} + \underbrace{(3, 3)}_{W}
$$

책의 예시는 다음과 같습니다(교재 p.460).

- $V$ 와 $W$ 가 $\mathbb{R}^n$ 에서 서로의 직교 여공간이면 $V + W = \mathbb{R}^n$ 입니다. 모든 $x$ 는 두 공간 위로의 사영의 합입니다.
- 상삼각 행렬 공간과 하삼각 행렬 공간의 합은 모든 행렬의 공간입니다. 대각 성분을 나누는 방법이 여러 가지이므로 분해는 유일하지 않습니다.
- $V = C(A)$, $W = C(B)$ 이면 $V + W$ 는 $[A \ \ B]$ 의 열 공간입니다. 따라서 $\dim(V + W) = \operatorname{rank}[A \ \ B]$ 입니다.

### 차원 공식

$A$ 와 $B$ 의 열에 $V$ 와 $W$ 의 기저를 넣습니다. $\dim V = k$, $\dim W = \ell$ 이면 $[A \ \ B]$ 는 $k + \ell$ 개의 열을 가집니다.

- $[A \ \ B]$ 의 랭크는 $\dim(V + W)$ 입니다.
- $[A \ \ B]$ 의 영공간은 $V \cap W$ 와 차원이 같습니다. $Ax_1 = Bx_2 = y$ 이면 $x = (x_1, -x_2)$ 가 영공간에 속하고, $y$ 가 교집합의 원소입니다.

랭크와 영공간 차원의 합은 열의 수입니다. 따라서 다음 **차원 공식**을 얻습니다.

$$
\dim(V + W) + \dim(V \cap W) = \dim V + \dim W
$$

두 공간이 겹치는 만큼을 $V \cap W$ 가 셉니다.

??? note "수식 배경과 전개: 차원 공식 $\dim(V+W) + \dim(V \cap W) = \dim V + \dim W$ 증명"

    **기호와 배경**

    - $\dim(\cdot)$: 부분 공간의 차원, 즉 그 공간을 빠짐없이 뻗어 나가는 데 필요한 최소 기저 벡터의 개수입니다.
    - $V + W$: $V$ 의 벡터 하나와 $W$ 의 벡터 하나를 더해 만들 수 있는 모든 벡터들의 집합입니다.
    - $V \cap W$: $V$ 와 $W$ 에 동시에 들어 있는 공통 벡터들의 집합입니다.
    - $[A \ \ B]$: 행렬 $A$ 와 행렬 $B$ 를 왼쪽과 오른쪽으로 나란히 이어 붙인 블록 행렬입니다.
    - $\operatorname{rank}, N(\cdot)$: 각각 행렬의 랭크(독립인 열의 최대 개수)와 영공간($Mx = 0$ 을 만족하는 벡터 $x$ 들의 공간)입니다.

    두 집합의 원소 개수를 셀 때 교집합을 한 번 빼 주는 포함-배제 원리가 왜 벡터 공간의 차원에서도 똑같이 성립하는지 행렬의 랭크와 영공간으로 증명합니다.

    **단계별 전개**

    $V$ 의 기저 벡터 $k$ 개를 열로 넣은 행렬 $A$ ($m \times k$)와, $W$ 의 기저 벡터 $\ell$ 개를 열로 넣은 행렬 $B$ ($m \times \ell$)를 만들어 나란히 이어 붙인 $m \times (k + \ell)$ 행렬 $M = [A \ \ B]$ 를 생각합니다.

    먼저 $M$ 의 열 공간은 $A$ 의 열들과 $B$ 의 열들의 모든 일차 결합이므로 $C(M) = V + W$ 입니다. 열 공간의 차원이 곧 랭크이므로 다음이 성립합니다.

    $$
    \operatorname{rank}(M) = \dim(V + W)
    $$

    다음으로 $M$ 의 영공간 $N(M)$ 에 속한 벡터를 $\begin{bmatrix} x_1 \\ -x_2 \end{bmatrix}$ 로 씁니다. 블록 곱셈 $M \begin{bmatrix} x_1 \\ -x_2 \end{bmatrix} = 0$ 은 두 벡터가 같다는 뜻이 됩니다.

    $$
    A x_1 - B x_2 = 0 \iff A x_1 = B x_2 = y
    $$

    여기서 $y = A x_1$ 은 $V$ 에 속하고, 동시에 $y = B x_2$ 이므로 $W$ 에도 속합니다. 즉 $y \in V \cap W$ 입니다. 반대로 $A$ 와 $B$ 의 열은 각각 선형 독립이므로, 교집합 원소 $y$ 하나가 정해지면 $x_1$ 과 $x_2$ 도 유일하게 하나씩만 정해집니다. 따라서 영공간의 차원은 교집합의 차원과 같습니다.

    $$
    \dim N(M) = \dim(V \cap W)
    $$

    마지막으로 2장의 기본 정리(랭크 + 영공간의 차원 = 전체 열의 개수 $k + \ell$)를 $M$ 에 적용하면 차원 공식이 완성됩니다.

    $$
    \operatorname{rank}(M) + \dim N(M) = k + \ell \implies \dim(V + W) + \dim(V \cap W) = \dim V + \dim W
    $$

    **직관**: 두 공간을 합쳤을 때 겹치는 부분($V \cap W$)만큼의 자유도가 중복 계산되므로, 겹친 차원만큼을 합에서 빼 주어야 두 공간 원래 차원의 합과 균형이 맞습니다.

    - **관련 기초 문서**: [2. 벡터 공간](02-vector-spaces.md), [3. 직교성](03-orthogonality.md)

**예시.** $\mathbb{R}^3$ 에서 $V$ 를 $xy$ 평면, $W$ 를 $yz$ 평면으로 둡니다. 기저를 열로 넣습니다.

$$
[A \ \ B] = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}
$$

랭크는 3이므로 $V + W = \mathbb{R}^3$ 입니다. 영공간은 $x = (0, 1, -1, 0)$ 이 생성하는 1차원 공간입니다.
이 $x$ 에서 $y = A x_1 = (0, 1, 0)$ 을 얻습니다. 교집합은 $y$ 축입니다. 차원 공식은 $3 + 1 = 2 + 2$ 입니다.

상삼각과 하삼각 행렬 공간의 예에서는 각 공간의 차원이 $n(n+1)/2$, 합의 차원이 $n^2$, 교집합의 차원이 $n$ 입니다.
차원 공식은 $n^2 + n = n(n+1)/2 + n(n+1)/2$ 가 됩니다.

!!! note "직합"

    $V \cap W = \{0\}$ 이면 $V + W$ 를 **직합**이라고 부르고 $V \oplus W$ 로 씁니다.
    이때 차원 공식은 $\dim(V \oplus W) = \dim V + \dim W$ 가 되고, 모든 원소를 $v + w$ 로 쓰는 방법이 하나뿐입니다.
    행 공간과 영공간은 $\mathbb{R}^n = C(A^\top) \oplus N(A)$ 를 만듭니다. 차원은 $r + (n - r) = n$ 입니다.

### A.3 두 벡터 공간의 데카르트 곱

**데카르트 곱** $V \times W$ 는 벡터 쌍 $(v, w)$ 전체입니다. 덧셈과 스칼라 곱은 성분별로 합니다.

$$
(v, w) + (v^*, w^*) = (v + v^*,\ w + w^*), \qquad c(v, w) = (cv,\ cw)
$$

$\dim V = n$, $\dim W = q$ 이면 $\dim(V \times W) = n + q$ 입니다.
$\mathbb{R}^2 \times \mathbb{R}^3$ 의 원소 $((1, 2), (4, 6, 5))$ 는 $\mathbb{R}^5$ 의 $(1, 2, 4, 6, 5)$ 와 같은 모양입니다(교재 p.461).

데카르트 곱에는 **블록 행렬**이 어울립니다. $\mathbb{R}^2 \times \mathbb{R}^3$ 위의 $5 \times 5$ 행렬은 다음처럼 나뉩니다.

$$
M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}
= \begin{bmatrix} 2 \times 2 & 2 \times 3 \\ 3 \times 2 & 3 \times 3 \end{bmatrix}, \qquad
M \begin{bmatrix} v \\ w \end{bmatrix} = \begin{bmatrix} Av + Bw \\ Cv + Dw \end{bmatrix}
$$

$A$ 는 $\mathbb{R}^2 \to \mathbb{R}^2$, $B$ 는 $\mathbb{R}^3 \to \mathbb{R}^2$, $C$ 는 $\mathbb{R}^2 \to \mathbb{R}^3$, $D$ 는 $\mathbb{R}^3 \to \mathbb{R}^3$ 부분입니다.

### A.4 두 벡터 공간의 텐서 곱

차원이 합 $n + q$ 가 아니라 곱 $nq$ 인 곱 공간을 원합니다. 이것이 **텐서 곱** $V \otimes W$ 입니다.
데카르트 곱은 $v$ 와 $w$ 를 나란히 놓습니다. 텐서 곱은 $v$ 와 $w$ 로 랭크 1 행렬 $v w^\top$ 을 만듭니다.

$$
v \otimes w = v w^\top = \begin{bmatrix} 1 \\ 2 \end{bmatrix} \begin{bmatrix} 4 & 6 & 5 \end{bmatrix}
= \begin{bmatrix} 4 & 6 & 5 \\ 8 & 12 & 10 \end{bmatrix}
$$

$\mathbb{R}^2 \otimes \mathbb{R}^3$ 은 이런 랭크 1 행렬들이 생성하는 공간입니다. 랭크 1 행렬의 일차 결합은 모든 $2 \times 3$ 행렬을 만듭니다.
따라서 $\dim(\mathbb{R}^2 \otimes \mathbb{R}^3) = 6$ 입니다. 데카르트 곱 $\mathbb{R}^2 \times \mathbb{R}^3$ 의 차원은 5입니다.
추상적으로 말하면 $V \otimes W$ 는 $V$ 에서 $W$ 로 가는 선형 변환의 공간과 동일시됩니다.

**기저.** $\mathbb{R}^2$ 의 표준 기저 $v_1, v_2$ 와 $\mathbb{R}^3$ 의 표준 기저 $w_1, w_2, w_3$ 에서 $v_i w_j^\top$ 여섯 개를 만듭니다.
이 여섯 개는 $(i, j)$ 성분만 1인 $2 \times 3$ 행렬이며, $\mathbb{R}^2 \otimes \mathbb{R}^3$ 의 기저입니다.
부분 공간에서도 같은 구성이 성립합니다(교재 p.462).

> $V \subset \mathbb{R}^m$ 의 기저가 $v_1, \dots, v_n$ 이고 $W \subset \mathbb{R}^p$ 의 기저가 $w_1, \dots, w_q$ 이면, 랭크 1 행렬 $v_i w_j^\top$ ($nq$ 개)가 $V \otimes W$ 의 기저입니다.

$V \otimes W$ 는 $m \times p$ 행렬 공간 안의 $nq$ 차원 부분 공간입니다.
$V$ 와 $W$ 가 각각 직선이면 $V \otimes W$ 는 행렬 공간 안의 직선입니다. 차원은 $1 \times 1 = 1$ 입니다.

### A.5 두 행렬의 크로네커 곱 $A \otimes B$

$m \times n$ 행렬 $A$ 는 $v \in \mathbb{R}^n$ 을 $Av$ 로 보냅니다. $p \times q$ 행렬 $B$ 는 $w \in \mathbb{R}^q$ 를 $Bw$ 로 보냅니다.
두 행렬을 함께 쓰면 $v w^\top$ 은 $A v w^\top B^\top$ 이 됩니다. 이 변환은 선형이므로 행렬로 표현됩니다.
이 행렬은 $nq$ 차원 공간을 $mp$ 차원 공간으로 보내므로 크기가 $mp \times nq$ 입니다. 이것이 **크로네커 곱**(텐서 곱)입니다.

$$
A \otimes B = \begin{bmatrix}
a_{11} B & a_{12} B & \cdots & a_{1n} B \\
a_{21} B & a_{22} B & \cdots & a_{2n} B \\
\vdots & & & \vdots \\
a_{m1} B & a_{m2} B & \cdots & a_{mn} B
\end{bmatrix}
$$

$A$ 의 각 성분 $a_{ij}$ 자리에 블록 $a_{ij} B$ 를 넣습니다. $A$ 와 $B$ 가 정사각이면 $A \otimes B$ 도 정사각입니다.
2차원 문제에서 $A$ 가 $x$ 방향, $B$ 가 $y$ 방향에 작용할 때 이 구조가 자주 나옵니다.

### 크로네커 곱과 행렬의 곱

벡터의 크로네커 곱 $v \otimes w$ 는 $v w^\top$ 의 행을 차례로 이어 붙인 긴 벡터입니다.
위 예시에서 $(1, 2) \otimes (4, 6, 5) = (4, 6, 5, 8, 12, 10)$ 입니다.
같은 방식으로 행렬 $X$ 의 행을 이어 붙인 벡터를 $\operatorname{vec}(X)$ 라고 쓰면 다음이 성립합니다.

$$
(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(A X B^\top)
$$

$X = v w^\top$ 이면 우변은 $A v w^\top B^\top$ 이며, 위의 정의와 같습니다.
$A \otimes B$ 를 곱하는 일은 $X$ 의 열 방향에 $A$ 를, 행 방향에 $B$ 를 적용하는 일과 같습니다.

??? note "수식 배경과 전개: 크로네커 곱과 $\operatorname{vec}$ 항등식 $(A \otimes B)\operatorname{vec}(X) = \operatorname{vec}(AXB^\top)$ 유도"

    **기호와 배경**

    - $\otimes$: 텐서 곱 또는 크로네커 곱 기호입니다. $A \otimes B$ 는 행렬 $A$ 의 각 숫자 $a_{ij}$ 자리에 행렬 $B$ 통째로 $a_{ij} B$ 블록을 박아 넣어 만든 큰 행렬입니다.
    - $v w^\top$: 세로 벡터 $v$ 와 가로 벡터 $w^\top$ 을 곱해 만든 랭크 $1$ 행렬(외적)입니다.
    - $\operatorname{vec}(X)$: 행렬 $X$ 를 한 줄짜리 긴 세로 벡터로 펼친 연산입니다. 이 책의 규약에서는 $X$ 의 첫 번째 행, 두 번째 행, $\dots$ 을 순서대로 이어 붙여 세로 벡터를 만듭니다.
    - $\top$: 전치 기호로, 행과 열을 뒤바꾸는 연산입니다.

    이미지나 2차원 격자 행렬 $X$ 의 앞뒤로 행렬 $A, B^\top$ 를 곱하는 연산이, 왜 $X$ 를 1차원으로 편 벡터에 크로네커 곱 $A \otimes B$ 를 한 번 곱하는 것과 똑같은지 확인합니다.

    **단계별 전개**

    먼저 가장 단순한 랭크 $1$ 행렬 $X = v w^\top$ ($v \in \mathbb{R}^n$, $w \in \mathbb{R}^q$)에 대해 양변을 직접 비교합니다. $X$ 의 $j$ 번째 행은 $v_j w^\top$ 이므로, 책의 행 순서 $\operatorname{vec}$ 정의로 펼치면 $v_1 w, v_2 w, \dots, v_n w$ 를 세로로 쌓은 벡터 $v \otimes w$ 가 됩니다.

    $$
    \operatorname{vec}(v w^\top) = \begin{bmatrix} v_1 w \\ v_2 w \\ \vdots \\ v_n w \end{bmatrix} = v \otimes w
    $$

    이제 여기에 $A \otimes B$ 를 곱하고, 결과 벡터의 $i$ 번째 블록 행을 계산합니다. $A \otimes B$ 의 $i$ 번째 블록 행은 $[a_{i1}B \ \ a_{i2}B \ \ \cdots \ \ a_{in}B]$ 입니다.

    $$
    \big((A \otimes B)\operatorname{vec}(v w^\top)\big)_i = \sum_{j=1}^n (a_{ij} B)(v_j w) = \left(\sum_{j=1}^n a_{ij} v_j\right) (Bw) = (Av)_i (Bw)
    $$

    한편 우변 행렬 $A X B^\top = A (v w^\top) B^\top = (Av)(Bw)^\top$ 을 봅니다. 이 행렬의 $i$ 번째 행은 $(Av)_i (Bw)^\top$ 이므로, 이를 행 순서로 펼친 $\operatorname{vec}(A X B^\top)$ 의 $i$ 번째 블록 역시 정확히 $(Av)_i (Bw)$ 입니다.

    $$
    (A \otimes B)\operatorname{vec}(v w^\top) = (Av) \otimes (Bw) = \operatorname{vec}\left((Av)(Bw)^\top\right) = \operatorname{vec}(A v w^\top B^\top)
    $$

    일반 행렬 $X$ 는 항상 이런 랭크 $1$ 행렬들의 합으로 쓸 수 있고, $\operatorname{vec}$ 와 행렬 곱이 모두 덧셈에 대해 선형이므로 모든 행렬 $X$ 에 대해 항등식이 성립합니다.

    **직관**: 2차원 행렬의 양쪽에서 각각 열 방향($A$)과 행 방향($B^\top$)을 따로 변환하는 작업은, 행렬을 1차원 긴 벡터로 펼쳤을 때 거대한 블록 행렬 $A \otimes B$ 한 번의 곱셈으로 완전히 표현됩니다.

    - **관련 기초 문서**: [2. 벡터 공간](02-vector-spaces.md), [5. 고유값과 고유벡터](05-eigenvalues.md)

### 크로네커 곱의 성질

$A$ 가 $n \times n$, $B$ 가 $p \times p$ 일 때 다음이 성립합니다. 마지막 세 줄은 책이 제시한 결과입니다(교재 p.464).

| 성질 | 식 |
| --- | --- |
| 혼합 곱 | $(A \otimes B)(C \otimes D) = (AC) \otimes (BD)$ |
| 전치 | $(A \otimes B)^\top = A^\top \otimes B^\top$ |
| 역행렬 | $(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$ |
| 고유값 | $A \otimes B$ 의 고유값은 모든 곱 $\lambda_i(A)\,\lambda_j(B)$ 입니다. |
| 합의 고유값 | $(A \otimes I) + (I \otimes B)$ 의 고유값은 모든 합 $\lambda_i(A) + \lambda_j(B)$ 입니다. |
| 행렬식, 대각합 | $\det(A \otimes B) = (\det A)^p (\det B)^n$, $\operatorname{tr}(A \otimes B) = (\operatorname{tr} A)(\operatorname{tr} B)$ |

역행렬 공식은 혼합 곱에서 나옵니다. $(A \otimes B)(A^{-1} \otimes B^{-1}) = I \otimes I = I$ 입니다.
고유값 공식도 같은 방식으로 확인합니다. $Ax = \lambda x$, $By = \mu y$ 이면 $(A \otimes B)(x \otimes y) = (Ax) \otimes (By) = \lambda\mu\,(x \otimes y)$ 입니다.
$A$ 와 $B$ 가 모두 $n \times n$ 이면 행렬식은 $(\det A)^n (\det B)^n$ 입니다.

??? note "수식 배경과 전개: 크로네커 곱의 혼합 곱, 고유값($\lambda_i \mu_j$), 행렬식 공식 증명"

    **기호와 배경**

    - $\lambda_i(A), \mu_j(B)$: 각각 $n \times n$ 행렬 $A$ 의 고유값($i=1,\dots,n$)과 $p \times p$ 행렬 $B$ 의 고유값($j=1,\dots,p$)입니다.
    - $\det(\cdot)$: 정사각 행렬의 행렬식(determinant)으로, 모든 고유값을 곱한 값과 같습니다.
    - $\operatorname{tr}(\cdot)$: 행렬의 대각합(trace)으로, 주대각선 위에 놓인 성분들을 모두 더한 값입니다.
    - $\sum, \prod$: 각각 여러 항을 모두 더하는 시그마 기호와, 모두 곱하는 파이 기호입니다.

    크기가 $np \times np$ 인 거대한 크로네커 곱 행렬 $A \otimes B$ 를 직접 풀지 않고도, 작은 행렬 $A$ 와 $B$ 의 성질만으로 역행렬·고유값·행렬식·대각합을 한 번에 계산하는 이유를 유도합니다.

    **단계별 전개**

    먼저 **혼합 곱** $(A \otimes B)(C \otimes D) = (AC) \otimes (BD)$ 를 블록 행렬 곱셈으로 확인합니다. 좌변의 $(i, k)$ 위치 블록은 $A \otimes B$ 의 $i$ 번째 블록 행과 $C \otimes D$ 의 $k$ 번째 블록 열을 곱해 더한 것입니다.

    $$
    \big((A \otimes B)(C \otimes D)\big)_{ik} = \sum_j (a_{ij} B)(c_{jk} D) = \left(\sum_j a_{ij} c_{jk}\right) (BD) = (AC)_{ik} (BD)
    $$

    이는 정의에 따라 $(AC) \otimes (BD)$ 의 $(i, k)$ 블록과 같습니다. 여기에 $C = A^{-1}$, $D = B^{-1}$ 을 대입하면 $(A \otimes B)(A^{-1} \otimes B^{-1}) = I_n \otimes I_p = I_{np}$ 가 되어 역행렬 공식 $(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$ 이 바로 증명됩니다.

    같은 혼합 곱 규칙을 열벡터($n \times 1$, $p \times 1$ 행렬)인 고유벡터 $x_i, y_j$ 에 적용하면 고유값 공식을 얻습니다.

    $$
    (A \otimes B)(x_i \otimes y_j) = (A x_i) \otimes (B y_j) = (\lambda_i x_i) \otimes (\mu_j y_j) = (\lambda_i \mu_j)(x_i \otimes y_j)
    $$

    이때 $(A \otimes I_p) + (I_n \otimes B)$ 에 $x_i \otimes y_j$ 를 곱하면 $(\lambda_i x_i) \otimes y_j + x_i \otimes (\mu_j y_j) = (\lambda_i + \mu_j)(x_i \otimes y_j)$ 가 되어 합의 고유값이 $\lambda_i + \mu_j$ 임도 함께 나옵니다.

    **대각합**은 주대각선 위의 블록 $a_{ii} B$ 들의 대각합을 모두 더하면 됩니다.

    $$
    \operatorname{tr}(A \otimes B) = \sum_{i=1}^n \operatorname{tr}(a_{ii} B) = \left(\sum_{i=1}^n a_{ii}\right) \operatorname{tr}(B) = \operatorname{tr}(A)\operatorname{tr}(B)
    $$

    **행렬식**은 모든 고유값 $\lambda_i \mu_j$ ($n \times p$ 개)의 곱입니다.

    $$
    \det(A \otimes B) = \prod_{i=1}^n \prod_{j=1}^p (\lambda_i \mu_j) = \left(\prod_{i=1}^n \lambda_i^p\right)\left(\prod_{j=1}^p \mu_j^n\right) = (\det A)^p (\det B)^n
    $$

    **직관**: 크로네커 곱은 두 공간의 연산을 서로 간섭 없이 직교 좌표축처럼 묶기 때문에, 역행렬·고유값·대각합·행렬식이 각각 작은 행렬 두 개의 결과를 단순히 곱하거나 더하는 형태로 분리됩니다.

    - **관련 기초 문서**: [4. 행렬식](04-determinants.md), [5. 고유값과 고유벡터](05-eigenvalues.md)

### 예시 1: 2차원 라플라스 차분 행렬

라플라스 방정식 $-u_{xx} - u_{yy} = 0$ 을 $3 \times 3$ 격자에서 유한 차분으로 풉니다(교재 p.462–463).
$x$ 방향 차분 $-u_{i+1,j} + 2u_{i,j} - u_{i-1,j}$ 와 $y$ 방향 차분 $-u_{i,j+1} + 2u_{i,j} - u_{i,j-1}$ 을 더하면 다섯 점 식이 됩니다.
중심 계수는 4이고, 네 이웃의 계수는 $-1$ 입니다.

한 방향의 차분 행렬은 [1장](01-gaussian-elimination.md)의 $-1, 2, -1$ 행렬입니다.

$$
A = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}, \qquad
I = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

크로네커 곱으로 두 방향의 차분을 만듭니다.

$$
A \otimes I = \begin{bmatrix} 2I & -I & 0 \\ -I & 2I & -I \\ 0 & -I & 2I \end{bmatrix}, \qquad
I \otimes A = \begin{bmatrix} A & 0 & 0 \\ 0 & A & 0 \\ 0 & 0 & A \end{bmatrix}
$$

둘을 더하면 $9 \times 9$ 행렬 $A_{2D}$ 를 얻습니다.

$$
A_{2D} = (A \otimes I) + (I \otimes A) = \begin{bmatrix} A + 2I & -I & 0 \\ -I & A + 2I & -I \\ 0 & -I & A + 2I \end{bmatrix}
$$

격자 가운데 점에 해당하는 5행은 다섯 점 식의 계수를 모두 보여 줍니다.

$$
\text{5행} = \begin{bmatrix} 0 & -1 & 0 & -1 & 4 & -1 & 0 & -1 & 0 \end{bmatrix}
$$

$A_{2D}$ 의 역행렬에는 간단한 공식이 없습니다. 대신 고유값은 바로 구할 수 있습니다.
$A$ 의 고유값은 $2 - \sqrt{2},\ 2,\ 2 + \sqrt{2}$ 입니다. $A_{2D}$ 의 고유값 9개는 이 값들의 모든 합입니다.

$$
4 - 2\sqrt{2},\quad 4 - \sqrt{2}\ (2\text{개}),\quad 4\ (3\text{개}),\quad 4 + \sqrt{2}\ (2\text{개}),\quad 4 + 2\sqrt{2}
$$

$A_{2D}$ 의 고유벡터 행렬은 푸리에 사인 행렬의 크로네커 곱 $S \otimes S$ 입니다. 이 행렬로 대각화하는 방법이 $A_{2D} u = b$ 의 빠른 풀이법 중 하나입니다.

### 예시 2: 2차원 푸리에 행렬

[3장](03-orthogonality.md)의 FFT는 1차원 신호를 시간 영역에서 주파수 영역으로 바꿉니다. 이미지에는 2차원 변환이 필요합니다(교재 p.463–464).

$$
F_{2D} = F \otimes F
$$

$F_{2D}$ 는 각 행을 따라 변환한 뒤 각 열을 따라 변환합니다. 위의 $\operatorname{vec}$ 공식으로 쓰면 $F_{2D}\operatorname{vec}(X) = \operatorname{vec}(F X F^\top)$ 입니다.
역변환은 $F_{2D}^{-1} = F^{-1} \otimes F^{-1}$ 입니다. 따라서 역변환도 한 방향씩 FFT를 적용해 빠르게 계산합니다.

!!! tip "딥러닝과의 연결"

    K-FAC과 Shampoo 같은 2차 최적화기는 큰 곡률 행렬을 작은 행렬 두 개의 크로네커 곱 $A \otimes G$ 로 근사합니다.
    역행렬 공식 $(A \otimes G)^{-1} = A^{-1} \otimes G^{-1}$ 덕분에 작은 행렬 두 개만 역으로 바꾸면 됩니다.
    $\operatorname{vec}$ 공식 덕분에 큰 행렬을 만들지 않고 $A^{-1} X G^{-1}$ 처럼 계산합니다.

## C. 행렬 분해 요약 (부록 C)

책은 본문의 행렬 분해 15가지를 한 목록으로 모읍니다(교재 p.473–474). 각 분해에는 성립 조건이 붙어 있습니다.

| 번호 | 분해 | 조건 | 본문 |
| --- | --- | --- | --- |
| 1 | $A = LU$ | 소거 중 행 교환이 없습니다. | [1장](01-gaussian-elimination.md) |
| 2 | $A = LDU$ | 행 교환이 없습니다. 대칭이면 $A = LDL^\top$ 입니다. | [1장](01-gaussian-elimination.md) |
| 3 | $PA = LU$ | $A$ 가 가역입니다. | [1장](01-gaussian-elimination.md) |
| 4 | $EA = R$ | 조건이 없습니다. | [2장](02-vector-spaces.md) |
| 5 | $A = CC^\top$ (촐레스키) | 대칭이고 양의 정부호입니다. | [6장](06-positive-definite.md) |
| 6 | $A = QR$ | 열이 독립입니다. | [3장](03-orthogonality.md) |
| 7 | $A = S \Lambda S^{-1}$ | 독립 고유벡터가 $n$ 개입니다. | [5장](05-eigenvalues.md) |
| 8 | $A = Q \Lambda Q^\top$ | 대칭입니다(스펙트럼 정리). | [5장](05-eigenvalues.md) |
| 9 | $A = M J M^{-1}$ (조르당) | 모든 정사각 행렬입니다. | [5장](05-eigenvalues.md) |
| 10 | $A = U \Sigma V^\top$ (SVD) | 조건이 없습니다. | [6장](06-positive-definite.md) |
| 11 | $A^+ = V \Sigma^+ U^\top$ | 조건이 없습니다. | [6장](06-positive-definite.md) |
| 12 | $A = QH$ (극분해) | $A$ 가 가역입니다. | [6장](06-positive-definite.md) |
| 13 | $A = U \Lambda U^{-1}$ | 정규 행렬 $A^H A = A A^H$ 입니다. | [5장](05-eigenvalues.md) |
| 14 | $A = U T U^{-1}$ (슈어) | 모든 정사각 행렬입니다. | [5장](05-eigenvalues.md) |
| 15 | $F_n$ 의 FFT 분해 | $F_n$ 은 푸리에 행렬입니다. | [3장](03-orthogonality.md) |

### 소거에서 나오는 분해 (1–5)

- **1. $A = LU$**: $L$ 은 대각선이 1인 하삼각 행렬이고, 승수를 담습니다. $U$ 는 상삼각 행렬이고, 대각선에 피벗이 있습니다.
- **2. $A = LDU$**: $U$ 의 각 행을 피벗으로 나누어 대각 피벗 행렬 $D$ 를 뽑아냅니다. 이제 $L$ 과 $U$ 의 대각선이 모두 1입니다. $A$ 가 대칭이면 $U = L^\top$ 입니다.
- **3. $PA = LU$**: 피벗 자리에 0이 오지 않도록 순열 행렬 $P$ 가 행 교환을 미리 합니다. $A$ 가 가역이면 $P$, $L$, $U$ 도 가역입니다. $A = L_1 P_1 U_1$ 로 쓰는 방법도 있습니다.
- **4. $EA = R$**: $E$ 는 $m \times m$ 가역 행렬이고, $R = \operatorname{rref}(A)$ 입니다. 어떤 $A$ 에도 성립합니다. $R$ 에는 피벗 행과 피벗 열이 $r$ 개씩 있습니다. 피벗 열에서 0이 아닌 성분은 피벗 1 하나뿐입니다.
    - $E$ 의 마지막 $m - r$ 행은 왼쪽 영공간 $N(A^\top)$ 의 기저입니다.
    - $E^{-1}$ 의 처음 $r$ 열은 열 공간 $C(A)$ 의 기저입니다.
- **5. $A = CC^\top$**: 촐레스키 분해입니다. $A$ 가 대칭 양의 정부호이면 $D$ 의 피벗이 모두 양수이므로 $C = L\sqrt{D}$ 로 둡니다.

### 직교성에서 나오는 분해 (6)

- **6. $A = QR$**: 그람-슈미트 과정이 $A$ 의 독립인 열을 정규 직교 열 $Q$ 로 바꿉니다. $R$ 은 상삼각 행렬입니다. $A$ 가 정사각이면 $Q^{-1} = Q^\top$ 입니다.

### 고유값에서 나오는 분해 (7–9, 13–14)

- **7. $A = S \Lambda S^{-1}$**: $S$ 의 열은 고유벡터이고, $S^{-1}$ 의 행은 왼쪽 고유벡터입니다. 독립 고유벡터가 $n$ 개 있어야 합니다.
- **8. $A = Q \Lambda Q^\top$**: 대칭 행렬은 직교 행렬 $Q$ 로 대각화됩니다. 고유값 $\Lambda$ 는 실수입니다. 이것이 스펙트럼 정리입니다.
- **9. $A = M J M^{-1}$**: $M$ 의 열은 일반화 고유벡터입니다. $J$ 에는 독립 고유벡터마다 조르당 블록이 하나씩 있고, 각 블록에는 고유값이 하나 있습니다.
- **13. $A = U \Lambda U^{-1}$**: 정규 행렬은 유니터리 행렬 $U$ 로 대각화됩니다($U^{-1} = U^H$). 고유벡터는 정규 직교이며 복소수일 수 있습니다. $A = A^H$ 가 아니면 고유값이 복소수일 수 있습니다.
- **14. $A = U T U^{-1}$**: 슈어 삼각화입니다. 모든 정사각 행렬은 유니터리 행렬 $U$ 로 상삼각 행렬 $T$ 와 닮게 만들 수 있습니다. $T$ 의 대각선에는 고유값이 있습니다.

### 특이값에서 나오는 분해 (10–12)

- **10. $A = U \Sigma V^\top$**: $U$ 는 $m \times m$ 직교 행렬이고, $AA^\top$ 의 고유벡터입니다. $V$ 는 $n \times n$ 직교 행렬이고, $A^\top A$ 의 고유벡터입니다. $\Sigma$ 는 $m \times n$ 이며, 대각선에 $\sigma_1, \dots, \sigma_r$ 이 있습니다. $\sigma_i = \sqrt{\lambda_i(A^\top A)} = \sqrt{\lambda_i(AA^\top)}$ 입니다.
- **11. $A^+ = V \Sigma^+ U^\top$**: $\Sigma^+$ 는 $n \times m$ 이며, 대각선에 $1/\sigma_1, \dots, 1/\sigma_r$ 이 있습니다.
    - $A^+ A$ 는 행 공간 위로의 사영이고, $A A^+$ 는 열 공간 위로의 사영입니다.
    - $\hat{x} = A^+ b$ 는 $A^\top A \hat{x} = A^\top b$ 를 만족하는 최소제곱해 중 가장 짧은 해입니다.
- **12. $A = QH$**: 극분해입니다. $Q$ 는 직교 행렬이고, $H$ 는 대칭 양의 정부호 행렬이며 $H^2 = A^\top A$ 입니다. $A$ 가 특이이면 $H$ 는 준정부호입니다. 반대 순서의 $A = KQ$ 는 $K^2 = AA^\top$ 입니다. 두 경우 모두 SVD에서 $Q = UV^\top$ 입니다.

### FFT 분해 (15)

푸리에 행렬 $F_n$ 의 성분은 $w^{jk}$ 이고, $w = e^{2\pi i/n}$ 입니다. $\bar{F}_n F_n = nI$ 가 성립합니다.
FFT의 한 단계는 $F_n$ 을 크기가 절반인 $F_{n/2}$ 두 개로 나눕니다.

$$
F_n = \begin{bmatrix} I & D \\ I & -D \end{bmatrix}
\begin{bmatrix} F_{n/2} & 0 \\ 0 & F_{n/2} \end{bmatrix}
\begin{bmatrix} \text{짝수-홀수} \\ \text{순열} \end{bmatrix}
$$

$D$ 는 대각선에 $1, w, w^2, \dots, w^{n/2 - 1}$ 이 있는 대각 행렬입니다.
$n = 2^\ell$ 이면 이 분해를 $\ell$ 번 반복합니다. 곱셈 수는 $n^2$ 에서 $\frac{1}{2} n \ell$ 로 줄어듭니다.

??? note "수식 배경과 전개: 푸리에 행렬 $F_n$ 의 분할 항등식과 $O(n \log_2 n)$ 연산량 유도"

    **기호와 배경**

    - $w = e^{2\pi i / n}$: 복소평면의 단위원을 $n$ 등분하는 기본 회전수(1의 $n$ 제곱근)입니다. $n$ 번 곱하면 한 바퀴를 돌아 $w^n = 1$ 이 되고, 반 바퀴를 돈 $w^{n/2} = e^{\pi i} = -1$ 이 됩니다.
    - $F_n$: $(j, k)$ 성분이 $w^{jk}$ 인 $n \times n$ 푸리에 행렬입니다($0 \le j, k \le n-1$).
    - $D$: 주대각선 위에 $1, w, w^2, \dots, w^{n/2 - 1}$ 이 놓이고 나머지는 $0$ 인 $n/2 \times n/2$ 대각 행렬입니다.
    - $\ell = \log_2 n$: $n = 2^\ell$ 일 때 $n$ 을 반씩 몇 번 나눌 수 있는지 나타내는 지수입니다.

    길이가 $n$ 인 신호에 푸리에 행렬 $F_n$ 을 그대로 곱하면 $n^2$ 번의 곱셈이 들지만, 짝수와 홀수 성분으로 가르면 왜 똑같은 크기의 절반짜리 푸리에 행렬 $F_{n/2}$ 두 개로 쪼개지는지 확인합니다.

    **단계별 전개**

    벡터 $x = (x_0, x_1, \dots, x_{n-1})^\top$ 에 $F_n$ 을 곱한 결과 $y = F_n x$ 의 $j$ 번째 성분은 다음과 같습니다. 이 합을 인덱스 $k$ 가 짝수($k = 2m$)인 항과 홀수($k = 2m + 1$)인 항으로 분리합니다.

    $$
    y_j = \sum_{k=0}^{n-1} w^{jk} x_k = \sum_{m=0}^{n/2 - 1} w^{j(2m)} x_{2m} + \sum_{m=0}^{n/2 - 1} w^{j(2m+1)} x_{2m+1}
    $$

    둘째 합의 공통 인수 $w^j$ 를 바깥으로 빼내고, $w^2 = (e^{2\pi i / n})^2 = e^{2\pi i / (n/2)}$ 임을 씁니다. 즉 $w^2$ 은 크기 $n/2$ 짜리 푸리에 행렬 $F_{n/2}$ 의 기본 회전수입니다. 따라서 $0 \le j < n/2$ 인 앞쪽 절반 성분은 다음과 같이 묶입니다.

    $$
    y_j = \left(F_{n/2} x_{\text{even}}\right)_j + w^j \left(F_{n/2} x_{\text{odd}}\right)_j \quad \left(0 \le j < \frac{n}{2}\right)
    $$

    이제 뒤쪽 절반 성분 $y_{j + n/2}$ 를 보기 위해 $j$ 자리에 $j + n/2$ 를 넣습니다. $(w^2)^{n/2} = w^n = 1$ 이므로 $F_{n/2}$ 안쪽은 그대로 반복되고, 바깥의 회전 인자만 $w^{j + n/2} = w^j w^{n/2} = -w^j$ 로 부호가 바뀝니다.

    $$
    y_{j + n/2} = \left(F_{n/2} x_{\text{even}}\right)_j - w^j \left(F_{n/2} x_{\text{odd}}\right)_j \quad \left(0 \le j < \frac{n}{2}\right)
    $$

    이 두 식을 대각 행렬 $D = \operatorname{diag}(1, w, \dots, w^{n/2-1})$ 를 써서 블록 행렬로 쓰면 본문의 FFT 분해 공식이 됩니다. 크기 $n$ 에 필요한 곱셈 횟수를 $M(n)$ 이라 하면, $F_{n/2}$ 두 번과 $D$ 의 대각 곱셈 $n/2$ 번만 더하면 되므로 점화식 $M(n) = 2 M(n/2) + \frac{n}{2}$ 를 얻습니다.

    $$
    M(n) = 2\left(2M(n/4) + \frac{n}{4}\right) + \frac{n}{2} = 4M(n/4) + 2\left(\frac{n}{2}\right) = \cdots = \frac{1}{2} n \ell = \frac{1}{2} n \log_2 n
    $$

    **직관**: 복소 회전수 $w$ 가 반 바퀴마다 부호만 반대로 반복되는 대칭성 덕분에, 짝수 항과 홀수 항의 절반 크기 변환을 한 번만 계산해 위쪽은 더하고 아래쪽은 빼서 재사용합니다.

    - **관련 기초 문서**: [3. 직교성](03-orthogonality.md), [푸리에 해석과 회전 기하](../fourier-analysis/index.md)

!!! note "분해를 고르는 기준"

    정사각 연립 방정식을 풀 때는 $PA = LU$ 를 씁니다. 대칭 양의 정부호이면 촐레스키가 절반의 비용으로 같은 일을 합니다.
    최소제곱에는 $QR$ 을 씁니다. 랭크가 부족하거나 조건수가 크면 SVD와 $A^+$ 를 씁니다.
    고유값 계산에는 슈어 형식으로 수렴하는 QR 알고리즘([7장](07-computations.md))을 씁니다. 조르당 형식은 이론에만 씁니다.

## 요약: 선형대수 한눈에 보기 (부록 F)

$A$ 가 $n \times n$ 일 때 각 열의 명제는 모두 동치입니다(교재 p.486). 하나가 성립하면 같은 열의 나머지도 모두 성립합니다.

| 정칙 (nonsingular) | 특이 (singular) |
| --- | --- |
| $A$ 는 가역입니다. | $A$ 는 가역이 아닙니다. |
| 열이 독립입니다. | 열이 종속입니다. |
| 행이 독립입니다. | 행이 종속입니다. |
| 행렬식이 0이 아닙니다. | 행렬식이 0입니다. |
| $Ax = 0$ 의 해는 $x = 0$ 하나뿐입니다. | $Ax = 0$ 의 해가 무수히 많습니다. |
| $Ax = b$ 의 해는 $x = A^{-1} b$ 하나입니다. | $Ax = b$ 의 해가 없거나 무수히 많습니다. |
| 0이 아닌 피벗이 $n$ 개입니다. | 피벗이 $r < n$ 개입니다. |
| 랭크가 $r = n$ 입니다. | 랭크가 $r < n$ 입니다. |
| 기약 행 사다리꼴이 $R = I$ 입니다. | $R$ 에 영행이 적어도 하나 있습니다. |
| 열 공간이 $\mathbb{R}^n$ 전체입니다. | 열 공간의 차원이 $r < n$ 입니다. |
| 행 공간이 $\mathbb{R}^n$ 전체입니다. | 행 공간의 차원이 $r < n$ 입니다. |
| 모든 고유값이 0이 아닙니다. | 0이 고유값입니다. |
| $A^\top A$ 가 대칭 양의 정부호입니다. | $A^\top A$ 가 준정부호일 뿐입니다. |
| 양의 특이값이 $n$ 개입니다. | 양의 특이값이 $r < n$ 개입니다. |

책은 특이 열의 각 줄을 랭크 $r$ 로 정량화할 수 있다고 덧붙입니다. 예를 들어 $Ax = 0$ 의 해 공간은 $n - r$ 차원이고, 고유값 0의 기하적 중복도도 $n - r$ 입니다.

## 정리

| 개념 | 핵심 |
| --- | --- |
| 교집합 | $V \cap W$ 는 부분 공간입니다. $N(A) \cap N(B)$ 는 $A$ 와 $B$ 를 쌓은 행렬의 영공간입니다. |
| 합 | $V + W$ 는 둘을 포함하는 가장 작은 부분 공간입니다. $C(A) + C(B) = C([A \ \ B])$ 입니다. |
| 차원 공식 | $\dim(V + W) + \dim(V \cap W) = \dim V + \dim W$ 입니다. |
| 데카르트 곱 | 쌍 $(v, w)$ 의 공간이며, 차원은 $n + q$ 입니다. 블록 행렬과 어울립니다. |
| 텐서 곱 | 랭크 1 행렬 $v w^\top$ 이 생성하는 공간이며, 차원은 $nq$ 입니다. |
| 크로네커 곱 | 블록 $a_{ij} B$ 로 만든 $mp \times nq$ 행렬입니다. 역행렬은 $A^{-1} \otimes B^{-1}$, 고유값은 $\lambda_i \mu_j$ 입니다. |
| 2차원 라플라스 | $A_{2D} = (A \otimes I) + (I \otimes A)$ 이며, 고유값은 $\lambda_i + \lambda_j$ 입니다. |
| 행렬 분해 | 소거($LU$, $EA = R$, 촐레스키), 직교화($QR$), 고유값($S \Lambda S^{-1}$, $Q \Lambda Q^\top$, 조르당, 슈어), 특이값(SVD, $A^+$, 극분해), FFT로 나뉩니다. |
| 정칙 조건 | 가역, 독립인 열, $\det A \neq 0$, $r = n$, 0이 아닌 고유값, 양의 특이값 $n$ 개는 모두 동치입니다. |
