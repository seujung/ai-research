---
title: 2. 볼록 집합
tags:
  - math
  - optimization
  - convex-optimization
---

# 2. 볼록 집합

볼록 최적화 문제의 실현 가능 집합은 볼록 집합입니다. 이 장은 "어떤 집합이 볼록인가"를 판단하는 도구를
정리합니다. 정의를 직접 확인하는 방법은 단순하지만 실제로는 거의 쓰지 않습니다. 대신 **볼록이 확실한
기본 집합**을 알아 두고, **볼록성을 보존하는 연산**으로 복잡한 집합을 조립합니다. 장의 후반부는
분리 초평면 정리와 쌍대 원뿔을 다룹니다. 둘 다 5장의 쌍대성 이론을 떠받치는 기하학적 사실입니다.

!!! info "원문과 자료"
    - 교재: Boyd & Vandenberghe, *Convex Optimization*, 2장 Convex sets (p. 21–59)
    - 슬라이드: [Convex sets, p. 20–43](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf#page=20)

## 1. 아핀 집합, 볼록 집합, 원뿔

세 개념은 모두 "두 점의 조합이 다시 집합 안에 있다"는 형태입니다. 차이는 조합 계수에 거는 조건입니다.

| 집합 | 조합 $\theta_1 x_1 + \cdots + \theta_k x_k$ 의 조건 | 두 점일 때의 모양 |
| --- | --- | --- |
| 아핀 집합(affine set) | $\sum_i \theta_i = 1$ | 두 점을 지나는 직선 전체 |
| 볼록 집합(convex set) | $\sum_i \theta_i = 1$, $\theta_i \ge 0$ | 두 점을 잇는 선분 |
| 볼록 원뿔(convex cone) | $\theta_i \ge 0$ | 원점에서 뻗는 두 반직선 사이의 부채꼴 |

### 아핀 집합

집합 $C$ 가 아핀이라는 것은 $x_1, x_2 \in C$ 와 모든 $\theta \in \mathbf{R}$ 에서 $\theta x_1 + (1 - \theta) x_2 \in C$ 라는 뜻입니다.
연립 일차 방정식의 해집합 $\{x \mid Ax = b\}$ 가 대표 예입니다. 역으로 모든 아핀 집합은 어떤 연립 일차 방정식의
해집합으로 쓸 수 있습니다.

집합 $C$ 의 점들로 만들 수 있는 모든 아핀 조합의 집합을 **아핀 껍질(affine hull)** $\operatorname{aff} C$ 라고 합니다.
$C$ 를 포함하는 가장 작은 아핀 집합입니다. 집합이 공간 전체를 채우지 않을 때는 아핀 껍질 안에서 본 내부,
즉 **relative interior** $\operatorname{relint} C$ 를 씁니다. 5장의 Slater 조건에 이 개념이 나옵니다.

### 볼록 집합과 볼록 껍질

집합 $C$ 가 볼록이라는 것은 $x_1, x_2 \in C$ 와 $0 \le \theta \le 1$ 에서 $\theta x_1 + (1 - \theta) x_2 \in C$ 라는 뜻입니다.
집합 안의 두 점을 잇는 선분이 집합 밖으로 나가지 않습니다.

$C$ 의 점들로 만들 수 있는 모든 볼록 조합의 집합을 **볼록 껍질(convex hull)** $\operatorname{conv} C$ 라고 합니다.

$$
\operatorname{conv} C = \left\{ \theta_1 x_1 + \cdots + \theta_k x_k \;\middle|\; x_i \in C,\ \theta_i \ge 0,\ \textstyle\sum_i \theta_i = 1 \right\}
$$

볼록 껍질은 $C$ 를 포함하는 가장 작은 볼록 집합입니다. 계수 $(\theta_1, \dots, \theta_k)$ 는 확률 분포와 같은
조건을 만족합니다. 따라서 볼록 조합은 "점들의 가중 평균", 또는 "확률 변수의 기댓값"으로 읽을 수 있습니다.
3장의 Jensen 부등식이 이 해석을 씁니다.

??? note "수식 배경과 전개: 조합 계수 $\theta_i$ 가 직선, 선분, 부채꼴을 만드는 이유"

    **기호와 배경**

    세 가지 집합(아핀 집합, 볼록 집합, 원뿔)은 모두 점들을 섞은 식 $\theta_1 x_1 + \cdots + \theta_k x_k$ 로 정의되지만, 계수 $\theta_i$ 에 거는 제한에 따라 기하학적 모양이 완전히 달라집니다.

    - $\theta_i$: 각 점 $x_i$ 에 곱하는 실수 가중치(조합 계수)입니다.
    - $\sum_{i=1}^k \theta_i = 1$: 가중치들을 모두 더($\sum$)했을 때 합이 $1$ 이 된다는 조건입니다.
    - $\theta_i \ge 0$: 가중치가 음수가 될 수 없다는(비음수) 조건입니다.
    - $\operatorname{conv} C$: 집합 $C$ 안의 점들을 비음수·합 $1$ 조건으로 섞어 만들 수 있는 모든 점들의 모임(볼록 껍질)입니다.

    **단계별 전개**

    이해를 돕기 위해 두 점 $x_1, x_2$ 를 섞는 경우($k = 2$)를 각각 계산해 봅니다.

    1) **아핀 조합**($\theta_1 + \theta_2 = 1$, 부호 제한 없음): $\theta_2 = 1 - \theta_1$ 로 치환해 묶으면 출발점 $x_2$ 에서 방향 $x_1 - x_2$ 로 뻗어 나가는 식이 됩니다.

    $$
    \theta_1 x_1 + (1 - \theta_1) x_2 = x_2 + \theta_1 (x_1 - x_2)
    $$

    $\theta_1$ 이 어떤 실수든 될 수 있으므로 $x_2$ 에서 $x_1$ 방향으로도, 반대 방향으로도 끝없이 이어지는 **직선 전체**가 됩니다.

    2) **볼록 조합**($\theta_1 + \theta_2 = 1$, $\theta_1, \theta_2 \ge 0$): $1 - \theta_1 \ge 0$ 이어야 하므로 $\theta_1$ 의 범위가 $0 \le \theta_1 \le 1$ 로 좁혀집니다. $\theta_1 = 0$ 일 때 $x_2$, $\theta_1 = 1$ 일 때 $x_1$ 이며 그 사이는 두 점을 곧게 잇는 **선분**이 됩니다.

    3) **원뿔 조합**($\theta_1, \theta_2 \ge 0$, 합이 $1$ 일 필요 없음): 합 $s = \theta_1 + \theta_2 \ge 0$ 을 앞으로 꺼내면 선분 위의 점에 양수 배율 $s$ 를 곱한 꼴이 됩니다.

    $$
    \theta_1 x_1 + \theta_2 x_2 = s \left( \frac{\theta_1}{s} x_1 + \frac{\theta_2}{s} x_2 \right), \qquad s = \theta_1 + \theta_2 \ge 0
    $$

    괄호 안의 계수 합은 $\frac{\theta_1}{s} + \frac{\theta_2}{s} = 1$ 이므로 선분 위의 점이고, 여기에 $s \ge 0$ 을 곱하면 원점에서 출발해 두 점을 지나 끝없이 퍼져 나가는 **부채꼴** 영역이 됩니다.

    한 줄 직관: **합이 $1$ 이면 두 점의 방향을 따라 움직이고, 양수 조건이 붙으면 사이를 못 벗어나며, 합 $1$ 제한이 풀리면 원점에서 크기를 마음대로 키울 수 있습니다.**

    - **관련 기초 문서**: [선형대수 개관](../linear-algebra/index.md), [3. 볼록 함수](03-convex-functions.md)

<figure markdown>
![볼록 집합, 볼록이 아닌 집합, 볼록 껍질](images/02-convex-sets.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 볼록 집합, 볼록이 아닌 집합, 볼록 껍질</span>

볼록 집합은 두 점을 이은 선분이 항상 안에 있습니다. 오른쪽 볼록 껍질의 꼭짓점은 점 14개 중 5개뿐입니다.
</figcaption>
</figure>

### 원뿔

집합 $C$ 가 원뿔(cone)이라는 것은 $x \in C$ 와 $\theta \ge 0$ 에서 $\theta x \in C$ 라는 뜻입니다.
볼록이면서 원뿔인 집합이 볼록 원뿔입니다. 동치 조건은 $x_1, x_2 \in C$, $\theta_1, \theta_2 \ge 0$ 에서
$\theta_1 x_1 + \theta_2 x_2 \in C$ 입니다.

## 2. 기본 볼록 집합

### 초평면과 반공간

$a \ne 0$ 일 때 다음 두 집합을 정의합니다.

$$
\text{초평면(hyperplane)} \ \{x \mid a^\top x = b\}, \qquad \text{반공간(halfspace)} \ \{x \mid a^\top x \le b\}
$$

$a$ 는 법선 벡터입니다. 초평면은 아핀이고 볼록입니다. 반공간은 볼록이지만 아핀이 아닙니다.
신경망 한 뉴런의 결정 경계 $w^\top x + b = 0$ 이 초평면이고, ReLU가 0이 아닌 영역이 반공간입니다.

### 공, 타원체, 노름 공

중심이 $x_c$ 이고 반지름이 $r$ 인 유클리드 공은 다음과 같습니다.

$$
B(x_c, r) = \{x \mid \lVert x - x_c \rVert_2 \le r\} = \{x_c + r u \mid \lVert u \rVert_2 \le 1\}
$$

볼록성은 삼각 부등식으로 확인합니다. $\lVert x_1 - x_c \rVert_2 \le r$, $\lVert x_2 - x_c \rVert_2 \le r$ 이고 $0 \le \theta \le 1$ 이면 다음과 같습니다.

$$
\lVert \theta x_1 + (1 - \theta) x_2 - x_c \rVert_2 \le \theta \lVert x_1 - x_c \rVert_2 + (1 - \theta) \lVert x_2 - x_c \rVert_2 \le r
$$

이 증명은 유클리드 노름의 성질 중 삼각 부등식과 동차성만 썼습니다. 따라서 **임의의 노름**의 공
$\{x \mid \lVert x - x_c \rVert \le r\}$ 도 볼록입니다.

??? note "수식 배경과 전개: 삼각 부등식과 동차성만으로 노름 공의 볼록성 증명하기"

    **기호와 배경**

    두 점 $x_1, x_2$ 가 중심 $x_c$ 로부터 반지름 $r$ 안에 있을 때, 두 점을 잇는 선분 위의 임의의 점도 반지름 $r$ 안에 있음을 보입니다. 거리 재는 방식(노름)의 세부 공식 대신 노름이 공통으로 가지는 두 가지 기본 성질만 씁니다.

    - $\lVert v \rVert$: 벡터 $v$ 의 크기를 재는 일반 노름(norm)입니다. 유클리드 거리 $\lVert v \rVert_2$ 뿐 아니라 성분 절댓값 합 $\lVert v \rVert_1$, 최댓값 $\lVert v \rVert_\infty$ 모두 포함됩니다.
    - 삼각 부등식: $\lVert u + v \rVert \le \lVert u \rVert + \lVert v \rVert$. 두 변의 길이 합이 나머지 한 변보다 크거나 같다는 성질입니다.
    - 동차성(homogeneity): $\lVert \alpha u \rVert = |\alpha| \lVert u \rVert$. 벡터를 $\alpha$ 배 늘리면 길이도 $|\alpha|$ 배 된다는 성질입니다.

    **단계별 전개**

    공 안의 두 점 $x_1, x_2$ 에 대해 $\lVert x_1 - x_c \rVert \le r$, $\lVert x_2 - x_c \rVert \le r$ 이고 비율 $0 \le \theta \le 1$ 이라고 둡니다. 선분 위의 점 $\theta x_1 + (1 - \theta)x_2$ 에서 중심 $x_c$ 까지의 거리를 재기 위해 $x_c = \theta x_c + (1 - \theta)x_c$ 로 쪼개어 대입합니다.

    $$
    \lVert \theta x_1 + (1 - \theta)x_2 - x_c \rVert = \lVert \theta(x_1 - x_c) + (1 - \theta)(x_2 - x_c) \rVert
    $$

    여기에 삼각 부등식을 적용하면 덧셈을 두 노름의 합으로 분리할 수 있습니다.

    $$
    \lVert \theta(x_1 - x_c) + (1 - \theta)(x_2 - x_c) \rVert \le \lVert \theta(x_1 - x_c) \rVert + \lVert (1 - \theta)(x_2 - x_c) \rVert
    $$

    $\theta \ge 0$ 이고 $1 - \theta \ge 0$ 이므로 동차성에 의해 스칼라 계수가 절댓값 없이 그대로 노름 밖으로 나옵니다.

    $$
    \lVert \theta(x_1 - x_c) \rVert + \lVert (1 - \theta)(x_2 - x_c) \rVert = \theta \lVert x_1 - x_c \rVert + (1 - \theta) \lVert x_2 - x_c \rVert
    $$

    마지막으로 두 점 모두 공 안에 있으므로 각 노름을 $r$ 로 바꾸면 상한을 얻습니다.

    $$
    \theta \lVert x_1 - x_c \rVert + (1 - \theta) \lVert x_2 - x_c \rVert \le \theta r + (1 - \theta) r = r
    $$

    따라서 선분 위의 점도 중심에서 거리 $r$ 이하에 놓입니다.

    한 줄 직관: **거리 재는 자가 삼각 부등식과 비례성만 만족하면, 원 모양이든 다이아몬드 모양($\ell_1$)이든 정사각형($\ell_\infty$)이든 노름 공은 모두 볼록합니다.**

    - **관련 기초 문서**: [선형대수 개관](../linear-algebra/index.md), [실해석학 개관](../real-analysis/index.md)

타원체(ellipsoid)는 공을 선형 변환으로 늘인 집합입니다. $P$ 는 양의 정부호 대칭 행렬입니다.

$$
\mathcal{E} = \{x \mid (x - x_c)^\top P^{-1} (x - x_c) \le 1\}
$$

반축의 길이는 $P$ 의 고윳값의 제곱근입니다. 예를 들어 $P = \operatorname{diag}(4, 1)$ 이면 $x_1$ 축 방향 반축이 2,
$x_2$ 축 방향 반축이 1입니다.

### 노름 원뿔과 2차 원뿔

노름 원뿔(norm cone)은 $\mathbf{R}^{n+1}$ 의 집합 $\{(x, t) \mid \lVert x \rVert \le t\}$ 입니다. 유클리드 노름일 때를
**2차 원뿔(second-order cone)** 또는 아이스크림 원뿔이라고 부릅니다. 4장의 2차 원뿔 계획법(SOCP)이
이 집합을 제약으로 씁니다.

### 다면체

다면체(polyhedron)는 유한 개의 선형 부등식과 등식의 해집합입니다.

$$
\mathcal{P} = \{x \mid Ax \preceq b,\ Cx = d\}
$$

$\preceq$ 는 성분별 부등식입니다. 다면체는 반공간과 초평면의 교집합이므로 볼록입니다. LP의 실현 가능 집합이 다면체입니다.

특별한 다면체로 **probability simplex** $\{x \mid x \succeq 0,\ \mathbf{1}^\top x = 1\}$ 가 있습니다.
softmax의 출력은 항상 이 집합의 relative interior에 있습니다.

### 양의 준정부호 원뿔

$n \times n$ 대칭 행렬의 집합을 $\mathbf{S}^n$ 으로 씁니다. 그 가운데 양의 준정부호(positive semidefinite, PSD)
행렬의 집합이 PSD 원뿔입니다.

$$
\mathbf{S}^n_+ = \{X \in \mathbf{S}^n \mid X \succeq 0\} = \{X \in \mathbf{S}^n \mid z^\top X z \ge 0 \ \text{for all}\ z\}
$$

볼록 원뿔임을 바로 확인할 수 있습니다. $A, B \in \mathbf{S}^n_+$ 이고 $\theta_1, \theta_2 \ge 0$ 이면
$z^\top (\theta_1 A + \theta_2 B) z = \theta_1 z^\top A z + \theta_2 z^\top B z \ge 0$ 입니다.

$n = 2$ 이면 눈으로 볼 수 있습니다. $X = \begin{bmatrix} x & y \\ y & z \end{bmatrix} \succeq 0$ 의 조건은
$x \ge 0$, $z \ge 0$, $xz \ge y^2$ 입니다.

??? note "수식 배경과 전개: $2 \times 2$ 대칭 행렬의 양의 준정부호 조건 $xz \ge y^2$ 유도하기"

    **기호와 배경**

    행렬의 부등호 $X \succeq 0$ 은 모든 성분이 $0$ 이상이라는 뜻이 아니라, 어떤 벡터를 양쪽에 곱해도 이차식이 음수가 되지 않는다는 뜻입니다. $2 \times 2$ 행렬에서 이 조건이 왜 대각 성분 비음수($x \ge 0, z \ge 0$)와 행렬식 조건($xz - y^2 \ge 0$)으로 바뀌는지 완전제곱식으로 확인합니다.

    - $\mathbf{S}^n$: 행과 열을 뒤집어도 같은 $n \times n$ 대칭 행렬들의 집합입니다.
    - $X \succeq 0$: 모든 열 벡터 $v$ 에 대해 $v^\top X v \ge 0$ 이 성립하는 양의 준정부호(PSD) 성질입니다.
    - $v = (u_1, u_2)^\top$: 행렬의 $(2, 2)$ 원소 $z$ 와 기호가 겹치지 않도록 잡은 $2$ 차원 시험 벡터입니다.

    **단계별 전개**

    시험 벡터 $v = \begin{bmatrix} u_1 \\ u_2 \end{bmatrix}$ 로 이차 형식 $v^\top X v$ 를 직접 곱해 전개합니다.

    $$
    v^\top X v = \begin{bmatrix} u_1 & u_2 \end{bmatrix} \begin{bmatrix} x & y \\ y & z \end{bmatrix} \begin{bmatrix} u_1 \\ u_2 \end{bmatrix} = x u_1^2 + 2 y u_1 u_2 + z u_2^2
    $$

    이 식이 모든 실수 $(u_1, u_2)$ 에서 $0$ 이상이어야 합니다. 먼저 $u_1 = 1, u_2 = 0$ 을 넣으면 $x \ge 0$ 이, $u_1 = 0, u_2 = 1$ 을 넣으면 $z \ge 0$ 이 반드시 필요합니다.

    이제 $x > 0$ 인 경우 $u_1$ 에 대해 완전제곱식으로 묶습니다.

    $$
    x u_1^2 + 2 y u_1 u_2 + z u_2^2 = x \left( u_1 + \frac{y}{x} u_2 \right)^2 + \left( z - \frac{y^2}{x} \right) u_2^2
    $$

    첫 번째 항 $x\left(u_1 + \frac{y}{x}u_2\right)^2$ 은 항상 $0$ 이상입니다. 만약 $u_1 = -\frac{y}{x} u_2$ 를 고르면 첫 번째 항이 $0$ 이 되므로, 전체 식이 $0$ 이상이려면 두 번째 항의 계수도 $0$ 이상이어야 합니다.

    $$
    z - \frac{y^2}{x} \ge 0 \quad \Longleftrightarrow \quad xz \ge y^2
    $$

    만약 $x = 0$ 이면 식은 $2y u_1 u_2 + z u_2^2 \ge 0$ 이 됩니다. 이때 $u_2 = 1$ 로 고정하고 $u_1$ 을 아주 큰 양수나 음수로 바꾸면 $y \ne 0$ 일 때 반드시 음수가 되므로 $y = 0$ 이어야 하며, 이 경우에도 $xz = 0 \ge 0 = y^2$ 이 그대로 성립합니다.

    한 줄 직관: **양의 준정부호 조건은 $2$ 차 함수 $x u_1^2 + 2y u_1 u_2 + z u_2^2$ 가 아래로 볼록하고 최솟값이 $0$ 아래로 내려가지 않도록 판별식($y^2 - xz \le 0$)을 막는 조건입니다.**

    - **관련 기초 문서**: [선형대수 개관](../linear-algebra/index.md), [3. 볼록 함수](03-convex-functions.md), [4. 볼록 최적화 문제](04-convex-problems.md)

<figure markdown>
![2×2 PSD 원뿔의 경계](images/02-psd-cone.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 2×2 PSD 원뿔의 경계</span>

2×2 대칭 행렬의 PSD 원뿔 경계 xz = y² 입니다. 원뿔 안쪽이 PSD 행렬의 영역입니다.
</figcaption>
</figure>

## 3. 볼록성을 보존하는 연산

기본 집합에서 출발해 아래 연산을 거치면 볼록성이 유지됩니다. 실제로 볼록성을 증명할 때는 이 방법을 씁니다.

### 교집합

볼록 집합의 교집합은 볼록입니다. 교집합의 개수가 무한이어도 성립합니다.

PSD 원뿔은 이 연산으로 다시 볼 수 있습니다. 각 $z$ 마다 $\{X \in \mathbf{S}^n \mid z^\top X z \ge 0\}$ 는 $X$ 에 대한
선형 부등식이므로 반공간입니다. $\mathbf{S}^n_+$ 는 무한히 많은 반공간의 교집합입니다.

역으로 모든 닫힌 볼록 집합은 자신을 포함하는 반공간 전체의 교집합입니다. 이 사실은 4절의 분리 정리에서 나옵니다.

### 아핀 함수의 상과 역상

$f(x) = Ax + b$ 가 아핀 함수이면 다음이 성립합니다.

- $S$ 가 볼록이면 상(image) $f(S) = \{f(x) \mid x \in S\}$ 가 볼록입니다.
- $S$ 가 볼록이면 역상(inverse image) $f^{-1}(S) = \{x \mid f(x) \in S\}$ 가 볼록입니다.

평행 이동, 확대, 사영, 두 집합의 합 $S_1 + S_2 = \{x + y \mid x \in S_1,\ y \in S_2\}$ 가 모두 이 경우입니다.

역상의 대표 예가 **선형 행렬 부등식(linear matrix inequality, LMI)** 의 해집합입니다.

$$
\{x \mid x_1 A_1 + \cdots + x_n A_n \preceq B\}, \qquad A_i, B \in \mathbf{S}^m
$$

$f(x) = B - \sum_i x_i A_i$ 는 아핀이고, 해집합은 PSD 원뿔의 역상 $f^{-1}(\mathbf{S}^m_+)$ 입니다. 따라서 볼록입니다.

### perspective 함수와 linear-fractional 함수

perspective 함수(function) $P : \mathbf{R}^{n+1} \to \mathbf{R}^n$ 은 마지막 성분으로 나누는 함수입니다.

$$
P(z, t) = z / t, \qquad \operatorname{dom} P = \{(z, t) \mid t > 0\}
$$

핀홀 카메라가 3차원 점을 화면에 투영하는 방식과 같습니다. perspective 함수는 선분을 선분으로 보냅니다.
따라서 볼록 집합의 상과 역상이 모두 볼록입니다.

아핀 함수 다음에 perspective 함수를 적용하면 **linear-fractional 함수** 가 됩니다.

$$
f(x) = \frac{Ax + b}{c^\top x + d}, \qquad \operatorname{dom} f = \{x \mid c^\top x + d > 0\}
$$

linear-fractional 함수도 볼록성을 보존합니다. 교재의 예는 조건부 확률입니다. 결합 확률 $p_{ij} = \mathbf{prob}(u = i, v = j)$ 에서
조건부 확률은 다음과 같습니다.

$$
f_{ij} = \mathbf{prob}(u = i \mid v = j) = \frac{p_{ij}}{\sum_{k=1}^n p_{kj}}
$$

분자와 분모가 모두 $p$ 의 선형식이므로 linear-fractional 함수입니다. 따라서 결합 확률의 집합이 볼록이면
대응하는 조건부 확률의 집합도 볼록입니다.

??? note "수식 배경과 전개: perspective 함수가 선분을 선분으로 보내 볼록성을 보존하는 이유"

    **기호와 배경**

    분모에 변수가 들어간 나눗셈 함수 $P(z, t) = z / t$ 는 선형(아핀) 함수가 아닌데도 볼록 집합을 다시 볼록 집합으로 바꿉니다. 직선 위의 균일한 간격은 일그러지지만, 두 점을 잇는 선분은 여전히 두 출력점을 잇는 선분으로 대응되기 때문입니다.

    - $P(z, t) = z / t$: 마지막 좌표 $t > 0$ 으로 앞부분 벡터 $z$ 를 나누는 perspective 함수입니다.
    - $\theta \in [0, 1]$: 입력 공간에서 두 점 $(z_1, t_1)$ 과 $(z_2, t_2)$ 를 내분하는 비율입니다.
    - $\mu \in [0, 1]$: 출력 공간에서 두 점 $z_1/t_1$ 과 $z_2/t_2$ 를 내분하는 새로운 비율입니다.

    **단계별 전개**

    정의역($t > 0$) 안의 두 점 $(z_1, t_1)$ 과 $(z_2, t_2)$ 를 비율 $\theta$ 로 섞은 입력점 $(z, t)$ 를 생각합니다.

    $$
    (z, t) = \theta(z_1, t_1) + (1 - \theta)(z_2, t_2) = \big(\theta z_1 + (1 - \theta)z_2,\ \theta t_1 + (1 - \theta)t_2\big)
    $$

    여기에 $P$ 를 적용해 $z/t$ 를 쓰고, 분자의 $z_1, z_2$ 자리에 각각 $t_1 (z_1 / t_1)$ 과 $t_2 (z_2 / t_2)$ 를 억지로 끼워 넣습니다.

    $$
    P(z, t) = \frac{\theta z_1 + (1 - \theta)z_2}{\theta t_1 + (1 - \theta)t_2} = \frac{\theta t_1}{\theta t_1 + (1 - \theta)t_2}\left(\frac{z_1}{t_1}\right) + \frac{(1 - \theta)t_2}{\theta t_1 + (1 - \theta)t_2}\left(\frac{z_2}{t_2}\right)
    $$

    이제 앞쪽 분수를 $\mu = \frac{\theta t_1}{\theta t_1 + (1 - \theta)t_2}$ 로 이름 붙입니다. $t_1, t_2 > 0$ 이고 $0 \le \theta \le 1$ 이므로 분자 $\theta t_1 \ge 0$, 분모 $\theta t_1 + (1 - \theta)t_2 > 0$ 이며 분자가 분모보다 작거나 같으므로 $0 \le \mu \le 1$ 입니다. 또한 $1 - \mu$ 를 계산하면 정확히 뒤쪽 분수와 같습니다.

    $$
    1 - \mu = 1 - \frac{\theta t_1}{\theta t_1 + (1 - \theta)t_2} = \frac{(1 - \theta)t_2}{\theta t_1 + (1 - \theta)t_2}
    $$

    따라서 출력점 $P(z, t)$ 는 두 출력점 $P(z_1, t_1) = z_1/t_1$ 과 $P(z_2, t_2) = z_2/t_2$ 를 비율 $\mu$ 로 섞은 선분 위의 점이 됩니다.

    $$
    P(z, t) = \mu\, P(z_1, t_1) + (1 - \mu)\, P(z_2, t_2)
    $$

    한 줄 직관: **나눗셈은 선분 위의 눈금 간격($\theta \to \mu$)을 비틀기는 하지만, 점들이 선분 바깥으로 빠져나가지 않게 그대로 직선 위에 유지합니다.**

    - **관련 기초 문서**: [확률론 개관](../probability/index.md), [3. 볼록 함수](03-convex-functions.md)

## 4. 일반화 부등식

### proper cone과 부분 순서

볼록 원뿔 $K$ 가 세 조건을 만족하면 **proper cone** 이라고 합니다. 닫혀 있고, 내부가 비어 있지 않고, 직선을 포함하지 않아야 합니다.
proper cone은 부분 순서(partial order)를 정의합니다.

$$
x \preceq_K y \iff y - x \in K, \qquad x \prec_K y \iff y - x \in \operatorname{int} K
$$

| $K$ | $\preceq_K$ 의 의미 |
| --- | --- |
| $\mathbf{R}^n_+$ | 성분별 부등식 $x_i \le y_i$ |
| $\mathbf{S}^n_+$ | 행렬 부등식 $Y - X \succeq 0$ |

실수의 $\le$ 와 달리 일반화 부등식은 **전순서가 아닙니다.** $x = (1, 0)$ 과 $y = (0, 1)$ 은 $x \preceq y$ 도
$y \preceq x$ 도 아닙니다. 비교할 수 없는 쌍이 있다는 점이 다음 개념을 낳습니다.

### 최소 원소와 극소 원소

집합 $S$ 의 원소 $x$ 에 대해 다음 두 개념을 구분합니다.

- **최소 원소(minimum element):** 모든 $y \in S$ 에서 $x \preceq_K y$ 입니다. 모든 원소와 비교되고 그보다 작습니다.
- **극소 원소(minimal element):** $y \in S$, $y \preceq_K x$ 이면 $y = x$ 입니다. $x$ 보다 작은 원소가 없을 뿐입니다.

최소 원소는 있으면 하나뿐입니다. 극소 원소는 여러 개일 수 있습니다. 극소 원소는 4장의 다목적 최적화에서
**Pareto 최적** 이라는 이름으로 다시 나옵니다.

## 5. 분리 초평면과 지지 초평면

### 분리 초평면 정리

$C$ 와 $D$ 가 비어 있지 않고 서로소인 볼록 집합이면, 다음을 만족하는 $a \ne 0$ 와 $b$ 가 있습니다.

$$
a^\top x \le b \ \ \text{for all}\ x \in C, \qquad a^\top x \ge b \ \ \text{for all}\ x \in D
$$

초평면 $\{x \mid a^\top x = b\}$ 가 두 집합을 분리합니다.

**증명 개요.** 두 집합 사이의 거리 $\operatorname{dist}(C, D)$ 가 양수라고 가정합니다. 그 거리를 실현하는 점 $c \in C$, $d \in D$ 가
있는 경우를 보겠습니다. 다음과 같이 둡니다.

$$
a = d - c, \qquad b = \frac{\lVert d \rVert_2^2 - \lVert c \rVert_2^2}{2}
$$

초평면은 선분 $[c, d]$ 의 수직 이등분면입니다. $D$ 의 어떤 점 $u$ 가 $a^\top u < b$ 를 만족한다고 가정하겠습니다.
그러면 $d$ 에서 $u$ 쪽으로 조금 이동한 점 $d + t(u - d)$ 는 $D$ 의 볼록성 때문에 $D$ 안에 있습니다.
$\frac{d}{dt} \lVert d + t(u - d) - c \rVert_2^2 \big|_{t=0} = 2(d - c)^\top (u - d) < 0$ 이므로, 그 점은 $c$ 에 더 가깝습니다.
$d$ 가 가장 가까운 점이라는 가정과 모순입니다. $C$ 쪽도 같은 논리입니다.

??? note "수식 배경과 전개: 분리 초평면 증명에서 수직 이등분면과 미분 부등식 $\frac{d}{dt} \lVert \cdot \rVert_2^2 < 0$ 따라가기"

    **기호와 배경**

    서로 떨어진 두 볼록 집합 $C$ 와 $D$ 에서 가장 가까운 두 점 $c \in C, d \in D$ 를 잡았을 때, 그 정중앙을 수직으로 자르는 평면이 왜 두 집합을 깔끔히 가르는지 대수와 미분으로 확인합니다.

    - $a = d - c$: $c$ 에서 $d$ 로 향하는 화살표(벡터)로, 분리 평면의 수직 방향(법선)입니다.
    - $b = \frac{\lVert d \rVert_2^2 - \lVert c \rVert_2^2}{2}$: 평면의 위치를 가운데에 맞추기 위한 상수입니다.
    - $\frac{d}{dt}(\cdots)\big|_{t=0}$: 매개변수 $t$ 가 $0$ 인 순간의 변화율(미분계수)입니다. 변화율이 음수이면 $t$ 를 조금만 양수로 키워도 값이 줄어듭니다.

    **단계별 전개**

    먼저 왜 $a^\top x = b$ 가 선분 $[c, d]$ 의 수직 이등분면인지 봅니다. 점 $x$ 가 $c$ 와 $d$ 로부터 같은 거리에 있다는 조건 $\lVert x - c \rVert_2^2 = \lVert x - d \rVert_2^2$ 을 양변 전개합니다.

    $$
    \lVert x \rVert_2^2 - 2 c^\top x + \lVert c \rVert_2^2 = \lVert x \rVert_2^2 - 2 d^\top x + \lVert d \rVert_2^2
    $$

    $\lVert x \rVert_2^2$ 을 지우고 정리하면 $2(d - c)^\top x = \lVert d \rVert_2^2 - \lVert c \rVert_2^2$, 즉 $a^\top x = b$ 가 됩니다. 또한 $x = d$ 를 대입해 $a^\top d - b$ 를 계산하면 다음과 같습니다.

    $$
    a^\top d - b = (d - c)^\top d - \frac{\lVert d \rVert_2^2 - \lVert c \rVert_2^2}{2} = \frac{2\lVert d \rVert_2^2 - 2c^\top d - \lVert d \rVert_2^2 + \lVert c \rVert_2^2}{2} = \frac{\lVert d - c \rVert_2^2}{2} > 0
    $$

    따라서 $a^\top d > b$ 입니다. 이제 만약 $D$ 안에 $a^\top u < b$ 인 점 $u$ 가 있다고 가정하고, $d$ 에서 $u$ 쪽으로 $t$ 만큼 이동한 점과 $c$ 사이 거리의 제곱을 $h(t)$ 로 둡니다.

    $$
    h(t) = \lVert (d - c) + t(u - d) \rVert_2^2 = \lVert d - c \rVert_2^2 + 2t (d - c)^\top (u - d) + t^2 \lVert u - d \rVert_2^2
    $$

    $t$ 로 미분한 뒤 $t = 0$ 을 대입하면 $t^2$ 항이 사라집니다.

    $$
    h'(0) = 2(d - c)^\top (u - d) = 2 a^\top (u - d) = 2(a^\top u - a^\top d)
    $$

    가정에 의해 $a^\top u < b < a^\top d$ 이므로 $a^\top u - a^\top d < 0$, 즉 $h'(0) < 0$ 입니다. $t = 0$ 에서 거리가 줄어드는 방향이므로, 아주 작은 $t \in (0, 1)$ 에서 $h(t) < h(0) = \lVert d - c \rVert_2^2$ 가 되어 $d$ 가 최단 점이라는 가정에 모순됩니다.

    한 줄 직관: **집합 $D$ 가 분리 평면 너머로 조금이라도 넘어가면, 그쪽으로 살짝 발을 내딛는 순간 $c$ 와의 거리가 더 가까워지므로 $d$ 가 최단 거리 점일 수 없습니다.**

    - **관련 기초 문서**: [5. 쌍대성](05-duality.md), [8. 기하 문제](08-geometric-problems.md), [선형대수 개관](../linear-algebra/index.md)

**엄격 분리(strict separation)**, 즉 $a^\top x < b$ 와 $a^\top x > b$ 는 추가 조건이 있어야 성립합니다.
예를 들어 한 집합이 닫혀 있고 다른 집합이 컴팩트하면 엄격 분리가 가능합니다.

<figure markdown>
![분리 초평면과 지지 초평면](images/02-hyperplanes.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 분리 초평면과 지지 초평면</span>

서로소인 두 볼록 집합은 초평면으로 나뉩니다. 볼록 집합의 경계점마다 지지 초평면이 있습니다.
</figcaption>
</figure>

### 지지 초평면 정리

$C$ 의 경계점 $x_0$ 에서 $a \ne 0$ 이고 모든 $x \in C$ 에서 $a^\top x \le a^\top x_0$ 이면,
$\{x \mid a^\top x = a^\top x_0\}$ 를 $x_0$ 에서의 **지지 초평면(supporting hyperplane)** 이라고 합니다.
정리는 다음과 같습니다. **비어 있지 않은 볼록 집합은 모든 경계점에서 지지 초평면을 가집니다.**

$C$ 의 내부가 비어 있지 않으면, 분리 정리를 $\{x_0\}$ 와 $\operatorname{int} C$ 에 적용해 증명합니다.
내부가 비어 있으면 $C$ 가 어떤 아핀 집합 안에 놓이므로, 그 아핀 집합을 담는 초평면이 지지 초평면이 됩니다. 매끄러운 볼록 집합에서는 접평면이 지지 초평면입니다.
모서리에서는 지지 초평면이 여러 개입니다.

### 왜 중요한가

분리 정리는 "점이 볼록 집합 밖에 있다"는 사실을 **선형 부등식 하나로 증명할 수 있다**고 말합니다.
이 사실이 다음 결과들의 출발점입니다.

- 5장의 강쌍대성 증명과 대안 정리(theorem of alternatives)는 분리 정리로 끝납니다.
- 8장의 선형 분류는 두 점 집합의 볼록 껍질을 분리하는 초평면을 찾는 문제입니다.
  support vector machine(SVM)이 이 문제의 한 형태입니다.

## 6. 쌍대 원뿔

### 정의

원뿔 $K$ 의 쌍대 원뿔(dual cone)은 $K$ 의 모든 원소와 내적이 음이 아닌 벡터의 집합입니다.

$$
K^* = \{y \mid x^\top y \ge 0 \ \ \text{for all}\ x \in K\}
$$

$K$ 가 볼록이 아니어도 $K^*$ 는 항상 볼록 원뿔입니다. 반공간들의 교집합이기 때문입니다.
기하학적으로 $y \in K^*$ 는 $-y$ 를 법선으로 하는 반공간 $\{x \mid y^\top x \ge 0\}$ 이 $K$ 를 포함한다는 뜻입니다.

| $K$ | $K^*$ | 비고 |
| --- | --- | --- |
| $\mathbf{R}^n_+$ | $\mathbf{R}^n_+$ | 자기 쌍대 |
| $\mathbf{S}^n_+$ | $\mathbf{S}^n_+$ | 내적 $\operatorname{tr}(XY)$ 기준, 자기 쌍대 |
| $\{(x, t) \mid \lVert x \rVert \le t\}$ | $\{(u, v) \mid \lVert u \rVert_* \le v\}$ | 쌍대 노름의 원뿔 |
| 부분 공간 $V$ | 직교 여공간 $V^\perp$ | |

$\lVert u \rVert_* = \sup\{u^\top x \mid \lVert x \rVert \le 1\}$ 는 쌍대 노름(dual norm)입니다. $\ell_2$ 의 쌍대는 $\ell_2$,
$\ell_1$ 의 쌍대는 $\ell_\infty$ 입니다.

$\mathbf{S}^n_+$ 의 자기 쌍대성은 짧게 확인할 수 있습니다. $Y \succeq 0$ 이고 $X \succeq 0$ 이면
$X = \sum_i \lambda_i q_i q_i^\top$ ($\lambda_i \ge 0$) 으로 분해되므로 $\operatorname{tr}(XY) = \sum_i \lambda_i q_i^\top Y q_i \ge 0$ 입니다.
역으로 $Y \notin \mathbf{S}^n_+$ 이면 $q^\top Y q < 0$ 인 $q$ 가 있고, $X = qq^\top$ 에서 $\operatorname{tr}(XY) < 0$ 입니다.

??? note "수식 배경과 전개: 대각합 $\operatorname{tr}(XY)$ 와 고윳값 분해로 $\mathbf{S}^n_+$ 의 자기 쌍대성 확인하기"

    **기호와 배경**

    행렬 공간에서는 두 행렬 $X, Y$ 의 내적을 성분끼리 곱해 모두 더한 값인 $\operatorname{tr}(X^\top Y)$ (대칭 행렬이면 $\operatorname{tr}(XY)$)로 정의합니다. 대칭 행렬의 고윳값 분해와 대각합의 순환 성질을 쓰면 $\mathbf{S}^n_+$ 의 쌍대 원뿔이 자기 자신($(\mathbf{S}^n_+)^* = \mathbf{S}^n_+$)임을 깔끔히 증명할 수 있습니다.

    - $\operatorname{tr}(M)$: 정사각 행렬 $M$ 의 주대각선 성분들을 모두 더한 대각합(trace)입니다. $\operatorname{tr}(AB) = \operatorname{tr}(BA)$ 처럼 곱의 순서를 한 칸씩 돌릴 수 있는 순환 성질이 있습니다.
    - $\lambda_i, q_i$: 대칭 행렬 $X$ 의 $i$ 번째 고윳값과 단위 고유 벡터입니다. $X \succeq 0$ 이면 모든 고윳값 $\lambda_i \ge 0$ 입니다.
    - $qq^\top$: 열 벡터 $q$ 와 행 벡터 $q^\top$ 을 곱해 만든 랭크 $1$ 대칭 행렬입니다. 임의의 $z$ 에서 $z^\top (qq^\top) z = (q^\top z)^2 \ge 0$ 이므로 항상 PSD 원뿔에 속합니다.

    **단계별 전개**

    먼저 $X, Y \in \mathbf{S}^n_+$ 일 때 $\operatorname{tr}(XY) \ge 0$ 임을 보입니다. 대칭 행렬 $X$ 를 고윳값 분해 $X = \sum_{i=1}^n \lambda_i q_i q_i^\top$ 로 쓰고 대입합니다.

    $$
    \operatorname{tr}(XY) = \operatorname{tr}\left( \sum_{i=1}^n \lambda_i q_i q_i^\top Y \right) = \sum_{i=1}^n \lambda_i \operatorname{tr}(q_i q_i^\top Y)
    $$

    여기서 대각합의 순환 성질 $\operatorname{tr}(A B) = \operatorname{tr}(B A)$ 를 $A = q_i$, $B = q_i^\top Y$ 에 적용합니다. 그러면 $q_i^\top Y q_i$ 는 $1 \times 1$ 스칼라(단일 숫자)가 되므로 대각합 기호 $\operatorname{tr}$ 이 그대로 없어집니다.

    $$
    \operatorname{tr}(q_i (q_i^\top Y)) = \operatorname{tr}((q_i^\top Y) q_i) = q_i^\top Y q_i
    $$

    따라서 $\operatorname{tr}(XY) = \sum_{i=1}^n \lambda_i (q_i^\top Y q_i)$ 입니다. $X \succeq 0$ 이므로 $\lambda_i \ge 0$ 이고, $Y \succeq 0$ 이므로 모든 벡터 $q_i$ 에서 $q_i^\top Y q_i \ge 0$ 입니다. 음이 아닌 수끼리 곱하고 더했으므로 $\operatorname{tr}(XY) \ge 0$ 이 되어 $Y \in (\mathbf{S}^n_+)^*$ 입니다.

    반대로 $Y \notin \mathbf{S}^n_+$ 이면 정의상 $q^\top Y q < 0$ 인 벡터 $q$ 가 적어도 하나 존재합니다. 이때 시험 행렬 $X = qq^\top \in \mathbf{S}^n_+$ 를 고르면 같은 순환 성질로 $\operatorname{tr}(XY) = \operatorname{tr}(qq^\top Y) = q^\top Y q < 0$ 이 되어 $Y \notin (\mathbf{S}^n_+)^*$ 입니다.

    한 줄 직관: **모든 양의 준정부호 행렬 $X$ 는 $qq^\top$ 들의 음이 아닌 합으로 쪼개지고, $\operatorname{tr}(qq^\top Y) = q^\top Y q$ 가 되므로 두 행렬 내적이 음이 아니라는 조건이 곧 $Y$ 의 PSD 조건과 같아집니다.**

    - **관련 기초 문서**: [선형대수 개관](../linear-algebra/index.md), [5. 쌍대성](05-duality.md)

### 쌍대 일반화 부등식

$K$ 가 proper cone이면 $K^*$ 도 proper cone이고 $K^{**} = K$ 입니다. 따라서 일반화 부등식을 쌍대 쪽에서 다시 쓸 수 있습니다.

$$
x \preceq_K y \iff \lambda^\top x \le \lambda^\top y \ \ \text{for all}\ \lambda \succeq_{K^*} 0
$$

벡터 부등식 하나를 **스칼라 부등식의 묶음**으로 바꾼 결과입니다. 5장에서 일반화 부등식 제약의 Lagrange 승수가
$K^*$ 에 속하는 이유가 이 식입니다.

### 쌍대 부등식으로 본 최소 원소와 극소 원소

$\lambda \succ_{K^*} 0$ 을 하나 고르고 $S$ 위에서 $\lambda^\top z$ 를 최소화하면 극소 원소를 얻습니다.

- 어떤 $\lambda \succ_{K^*} 0$ 에서 $x$ 가 $\lambda^\top z$ 의 최소점이면 $x$ 는 극소 원소입니다.
- $S$ 가 볼록이면 역도 거의 성립합니다. 모든 극소 원소는 어떤 0이 아닌 $\lambda \succeq_{K^*} 0$ 에서 $\lambda^\top z$ 의 최소점입니다.

여러 목적을 가중합으로 묶어 하나의 목적으로 최소화하는 **스칼라화(scalarization)** 의 근거가 이 결과입니다.
4장의 다목적 최적화에서 다시 씁니다.

## 핵심 정리

| 개념 | 핵심 |
| --- | --- |
| 볼록 집합 | 두 점을 잇는 선분이 집합 안에 있습니다. |
| 볼록 껍질 | 점들의 모든 가중 평균의 집합이고, 가장 작은 볼록 상위 집합입니다. |
| 기본 집합 | 초평면, 반공간, 노름 공, 타원체, 노름 원뿔, 다면체, PSD 원뿔 |
| 보존 연산 | 교집합, 아핀 상과 역상, perspective 함수, linear-fractional 함수 |
| 일반화 부등식 | proper cone $K$ 로 정의한 부분 순서입니다. 최소 원소와 극소 원소가 다릅니다. |
| 분리 정리 | 서로소인 두 볼록 집합 사이에는 초평면이 있습니다. |
| 지지 정리 | 볼록 집합의 모든 경계점에 지지 초평면이 있습니다. |
| 쌍대 원뿔 | $K^* = \{y \mid x^\top y \ge 0,\ \forall x \in K\}$, 벡터 부등식을 스칼라 부등식의 묶음으로 바꿉니다. |

## 다음 장

집합의 볼록성을 판정하는 도구를 갖췄습니다. [다음 장](03-convex-functions.md)에서는 같은 방식으로
함수의 볼록성을 판정하는 도구를 정리합니다.
