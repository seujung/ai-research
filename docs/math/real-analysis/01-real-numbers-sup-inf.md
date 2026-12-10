---
title: 1. 실수의 완비성과 상한·하한
tags: [math, real-analysis]
---

# 1. 실수의 완비성과 상한·하한

1장에서는 실해석학 전체가 서 있는 가장 근본적인 토대인 **실수의 완비성(completeness)** 과 **상한(supremum)·하한(infimum)** 을 다룹니다.

우리가 고등학교나 기초 미적분학에서 당연하게 받아들이던 사실 중 많은 부분은, 실은 유리수 집합 $\mathbb{Q}$ 에서는 성립하지 않고 오직 실수 집합 $\mathbb{R}$ 에서만 성립합니다. 예를 들어 $x^2 = 2$ 의 양의 해 $\sqrt{2}$ 는 유리수로 나타낼 수 없으므로, 수직선에서 유리수만 찍어 놓으면 곳곳에 보이지 않는 "구멍"이 뚫려 있습니다. 이 구멍을 메워 수직선을 빈틈없이 채우는 단 하나의 원리가 바로 **완비성 공리(completeness axiom)** 입니다.

완비성 공리는 단순히 $\sqrt{2}$ 나 $\pi$ 같은 무리수의 존재만을 보장하는 데 그치지 않습니다. 수열의 극한이 존재하는지, 최적화에서 손실 함수가 최솟값(minimum)에는 도달하지 못하더라도 하한(infimum)을 가지는지, 그리고 강화 학습에서 모든 정책(policy)에 대해 가치 함수의 상한 $V^*(s) = \sup_\pi V^\pi(s)$ 를 정의할 수 있는지를 결정짓는 핵심 출발점이 바로 이 장의 내용입니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* (Vol. I) — 1장 Real Numbers (1.1 Basic Properties, 1.2 The Real Line)
    - 공식 웹페이지 및 무료 PDF: <https://www.jirka.org/analysis/>

---

## 1. 순서체와 유리수의 빈틈

### 1.1 순서체의 성질과 절댓값

실수 집합 $\mathbb{R}$ 은 덧셈($+$)과 곱셈($\cdot$)이 정의되어 사칙연산의 기본 법칙(교환·결합·분배법칙, 항등원과 역원)을 만족하는 **체(field)** 이면서, 동시에 임의의 두 원소 $a, b \in \mathbb{R}$ 에 대해 크기 비교($a < b$, $a = b$, $a > b$ 중 정확히 하나)가 가능한 **순서체(ordered field)** 입니다. 순서 관계는 다음의 일관성 규칙을 따릅니다.

1. $a < b$ 이면 임의의 $c \in \mathbb{R}$ 에 대해 $a + c < b + c$ 입니다.
2. $a < b$ 이고 $c > 0$ 이면 $ac < bc$ 이며, $c < 0$ 이면 부등호 방향이 바뀌어 $ac > bc$ 입니다.

또한 실수 $x \in \mathbb{R}$ 의 크기(원점으로부터의 거리)를 나타내는 **절댓값(absolute value)** $|x|$ 는 다음과 같이 정의됩니다.

$$
|x| = \begin{cases} x & (x \ge 0), \\ -x & (x < 0) \end{cases}
$$

절댓값은 실해석학의 모든 오차 부등식에서 핵심 역할을 하는 **삼각 부등식(triangle inequality)** 을 만족합니다. 임의의 $a, b \in \mathbb{R}$ 에 대해 다음이 성립합니다.

$$
|a + b| \le |a| + |b|, \qquad \bigl||a| - |b|\bigr| \le |a - b|
$$

유도 과정은 간단합니다. $-|a| \le a \le |a|$ 와 $-|b| \le b \le |b|$ 를 변끼리 더하면 $-(|a| + |b|) \le a + b \le |a| + |b|$ 가 되어 곧바로 $|a + b| \le |a| + |b|$ 를 얻습니다. 두 번째 식(역삼각 부등식)은 $|a| = |(a - b) + b| \le |a - b| + |b|$ 에서 $|a| - |b| \le |a - b|$ 를 얻고, $a$ 와 $b$ 의 역할을 바꾸어 합치면 얻어집니다.

### 1.2 왜 유리수 $\mathbb{Q}$ 만으로는 부족할까?

흥미롭게도 유리수 집합 $\mathbb{Q} = \{p / q : p, q \in \mathbb{Z},\; q \neq 0\}$ 역시 위에서 말한 체 공리와 순서 공리를 **모두** 만족합니다. 그런데도 해석학에서 굳이 $\mathbb{R}$ 을 도입하는 이유는 $\mathbb{Q}$ 에 **빈틈(gap)** 이 있기 때문입니다.

대표적인 증거가 $\sqrt{2}$ 의 무리수성입니다. 만약 어떤 유리수 $r = p/q$ ($\gcd(p, q) = 1$, $q > 0$) 가 $r^2 = 2$ 를 만족한다고 가정하면 $p^2 = 2q^2$ 이 됩니다. $p^2$ 이 짝수이므로 $p$ 도 짝수($p = 2k$)여야 하고, 대입하면 $4k^2 = 2q^2$, 즉 $q^2 = 2k^2$ 이 되어 $q$ 도 짝수가 됩니다. 이는 $p$ 와 $q$ 가 서로소라는 가정에 모순입니다.

이제 유리수 안에서 다음 집합을 생각해 봅시다.

$$
A = \{ r \in \mathbb{Q} : r > 0,\; r^2 < 2 \}
$$

이 집합 $A$ 는 분명히 위쪽으로 막혀 있습니다(예: $2 \in \mathbb{Q}$ 는 $2^2 = 4 > 2$ 이므로 $A$ 의 모든 원소보다 큽니다). 하지만 $A$ 의 "딱 맞는 경계값"에 해당하는 $\sqrt{2}$ 는 $\mathbb{Q}$ 안에 존재하지 않습니다. 임의의 $u \in \mathbb{Q}$ 가 $u^2 > 2$ 를 만족하면, 그보다 조금 더 작으면서 여전히 제곱이 $2$ 보다 큰 유리수를 항상 찾을 수 있기 때문입니다. 즉, **유리수 집합에는 위로 유계이면서도 유리수 안에서 최소 상계를 갖지 못하는 집합이 존재**합니다.

---

## 2. 상계·하계와 상한·하한

유리수의 빈틈 문제를 정확하게 다루기 위해 집합의 "경계"를 가리키는 네 가지 개념을 엄밀하게 정의합니다. 앞으로 이 장에서 $S$ 는 공집합이 아닌 실수의 부분집합($\emptyset \neq S \subset \mathbb{R}$)이라 둡니다.

### 2.1 상계와 하계

- **상계(upper bound)**: 어떤 실수 $b \in \mathbb{R}$ 가 $S$ 의 모든 원소보다 크거나 같을 때, 즉

$$
\forall s \in S,\qquad s \le b
$$

  를 만족할 때, $b$ 를 $S$ 의 **상계**라고 합니다. $S$ 가 적어도 하나의 상계를 가지면 $S$ 는 **위로 유계(bounded above)** 라고 합니다.
- **하계(lower bound)**: 어떤 실수 $a \in \mathbb{R}$ 가 $S$ 의 모든 원소보다 작거나 같을 때, 즉

$$
\forall s \in S,\qquad a \le s
$$

  를 만족할 때, $a$ 를 $S$ 의 **하계**라고 합니다. $S$ 가 적어도 하나의 하계를 가지면 $S$ 는 **아래로 유계(bounded below)** 라고 합니다.
- **유계(bounded)**: $S$ 가 위로 유계이면서 동시에 아래로 유계일 때 $S$ 는 **유계 집합**이라고 합니다. 이는 어떤 양수 $M > 0$ 이 존재하여 $\forall s \in S,\; |s| \le M$ 을 만족하는 것과 동치입니다.

주의할 점은 상계와 하계가 **유일하지 않다**는 것입니다. 예를 들어 $S = (0, 1)$ 에 대해 $1, 1.5, 100$ 은 모두 $S$ 의 상계이고, $0, -2, -10$ 은 모두 $S$ 의 하계입니다. 또 상계나 하계가 반드시 $S$ 의 원소일 필요도 없습니다.

### 2.2 상한(supremum)과 하한(infimum)의 정의

수많은 상계들 가운데 **가장 꽉 조이는 경계**, 즉 가장 작은 상계가 바로 상한입니다.

> **정의 (상한과 하한)**
>
> 공집합이 아닌 집합 $S \subset \mathbb{R}$ 에 대해:
>
> 1. 실수 $\alpha \in \mathbb{R}$ 가 다음 두 조건을 만족할 때 $\alpha$ 를 $S$ 의 **상한(supremum)** 또는 **최소 상계(least upper bound)** 라 부르고 $\alpha = \sup S$ 로 표기합니다.
>    - (i) $\alpha$ 는 $S$ 의 상계입니다: $\forall s \in S,\; s \le \alpha$.
>    - (ii) $b$ 가 $S$ 의 임의의 상계이면 $\alpha \le b$ 입니다.
> 2. 실수 $\beta \in \mathbb{R}$ 가 다음 두 조건을 만족할 때 $\beta$ 를 $S$ 의 **하한(infimum)** 또는 **최대 하계(greatest lower bound)** 라 부르고 $\beta = \inf S$ 로 표기합니다.
>    - (i) $\beta$ 는 $S$ 의 하계입니다: $\forall s \in S,\; \beta \le s$.
>    - (ii) $a$ 가 $S$ 의 임의의 하계이면 $a \le \beta$ 입니다.

실제 증명이나 근사 계산에서는 조건 (ii)보다 다음과 같은 **$\varepsilon$-특성화($\varepsilon$-characterization)** 가 훨씬 더 자주 쓰입니다.

- $\alpha = \sup S$ 일 필요충분조건: $\alpha$ 는 $S$ 의 상계이며, 임의의 양수 $\varepsilon > 0$ 에 대해 $\alpha - \varepsilon < s \le \alpha$ 를 만족하는 원소 $s \in S$ 가 적어도 하나 존재합니다.
- $\beta = \inf S$ 일 필요충분조건: $\beta$ 는 $S$ 의 하계이며, 임의의 양수 $\varepsilon > 0$ 에 대해 $\beta \le s < \beta + \varepsilon$ 를 만족하는 원소 $s \in S$ 가 적어도 하나 존재합니다.

직관적으로 해석하면 이렇습니다. 상한 $\alpha$ 에서 아무리 작은 양수 $\varepsilon$ 만큼만 왼쪽으로 물러나도($\alpha - \varepsilon$), 그 값은 더 이상 $S$ 의 상계가 될 수 없으므로 $\alpha - \varepsilon$ 보다 큰 원소 $s \in S$ 가 반드시 집합 안에 하나 이상 튀어나와야 합니다.

??? note "수식 배경과 전개: 상한의 $\varepsilon$-특성화와 유일성 증명"

    여기서는 상한 $\sup S$ 가 존재한다면 **유일**하다는 사실과, 2절의 상한 정의가 $\varepsilon$-특성화와 논리적으로 완전히 동치임을 단계별로 증명합니다.

    **기호 정리**
    - $S \subset \mathbb{R}$: 공집합이 아닌 실수의 부분집합
    - $\forall$: "모든 ~에 대하여" (전칭 기호)
    - $\exists$: "~가 존재한다" (존재 기호)
    - $\varepsilon > 0$: 아무리 작게 잡을 수 있는 양의 실수 오차 한계

    **1단계: 상한의 유일성(uniqueness)**

    만약 $\alpha_1$ 과 $\alpha_2$ 가 모두 $S$ 의 상한이라고 가정해 봅시다.
    - $\alpha_1$ 은 $S$ 의 상한이고 $\alpha_2$ 는 $S$ 의 상계(상한의 조건 (i))이므로, 상한의 조건 (ii)에 의해 $\alpha_1 \le \alpha_2$ 입니다.
    - 반대로 $\alpha_2$ 도 $S$ 의 상한이고 $\alpha_1$ 은 $S$ 의 상계이므로, 역시 조건 (ii)에 의해 $\alpha_2 \le \alpha_1$ 입니다.
    - 두 부등식을 동시에 만족하는 실수는 $\alpha_1 = \alpha_2$ 뿐입니다. 따라서 상한은 존재한다면 반드시 유일합니다(하한 역시 같은 논리로 유일합니다).

    **2단계: 정의 $\implies$ $\varepsilon$-특성화**

    $\alpha = \sup S$ 라 두고, 임의의 $\varepsilon > 0$ 을 택합니다. 그러면 $\alpha - \varepsilon < \alpha$ 입니다.
    만약 $S$ 의 모든 원소 $s$ 가 $s \le \alpha - \varepsilon$ 을 만족한다면, $\alpha - \varepsilon$ 은 $S$ 의 상계가 됩니다. 그런데 $\alpha$ 는 최소 상계이므로 조건 (ii)에 따라 다음이 성립해야 합니다.

    $$
    \alpha \le \alpha - \varepsilon
    $$

    양변에서 $\alpha$ 를 빼면 $0 \le -\varepsilon$, 즉 $\varepsilon \le 0$ 이 되어 $\varepsilon > 0$ 에 모순입니다. 따라서 $s \le \alpha - \varepsilon$ 이 모든 $s \in S$ 에 대해 성립할 수는 없으며, 그 부정인 다음 명제가 참이어야 합니다.

    $$
    \exists s \in S \quad \text{such that} \quad \alpha - \varepsilon < s \le \alpha
    $$

    **3단계: $\varepsilon$-특성화 $\implies$ 정의**

    반대로 $\alpha$ 가 $S$ 의 상계이고, 모든 $\varepsilon > 0$ 에 대해 $\alpha - \varepsilon < s$ 인 $s \in S$ 가 존재한다고 가정합시다. $\alpha$ 가 최소 상계임을 보이려면 임의의 상계 $b$ 에 대해 $\alpha \le b$ 임을 보이면 됩니다.
    만약 그렇지 않고 $b < \alpha$ 인 상계 $b$ 가 있다고 가정하면, 둘의 차이 $\varepsilon = \alpha - b$ 는 양수($\varepsilon > 0$)가 됩니다. 그러면 가정에 의해 $\alpha - \varepsilon < s$ 인 $s \in S$ 가 존재해야 합니다. 그런데 $\alpha - \varepsilon$ 을 대입하면 다음과 같습니다.

    $$
    b = \alpha - (\alpha - b) = \alpha - \varepsilon < s
    $$

    즉 $b < s$ 인 원소 $s \in S$ 가 존재하게 되어, $b$ 가 $S$ 의 상계라는 가정에 모순입니다. 따라서 모든 상계 $b$ 에 대해 $\alpha \le b$ 가 성립하므로 $\alpha = \sup S$ 입니다.

---

## 3. 완비성 공리와 하한의 존재성

### 3.1 완비성 공리(Completeness Axiom)

앞서 유리수 집합 $\mathbb{Q}$ 에서는 위로 유계인 집합 $\{r \in \mathbb{Q} : r > 0, r^2 < 2\}$ 의 상한이 $\mathbb{Q}$ 안에 존재하지 않음을 보았습니다. 실수 집합 $\mathbb{R}$ 을 유리수 $\mathbb{Q}$ 와 근본적으로 구분 짓는 단 하나의 공리가 바로 다음입니다.

> **완비성 공리 (Completeness Axiom / Least Upper Bound Property)**
>
> 공집합이 아니고 위로 유계인 실수의 부분집합 $S \subset \mathbb{R}$ 은 반드시 $\mathbb{R}$ 안에 상한 $\sup S$ 를 가진다.

즉, 수직선 위에서 어떤 실수들의 모임이 비어 있지 않고 오른쪽으로 한계 벽($b$)이 막혀 있다면, 그 모임에 딱 맞닿는 최소의 벽($\sup S$)이 실수 안에 언제나 존재한다는 선언입니다. 이 공리 덕분에 앞서 문제였던 집합 $A = \{x \in \mathbb{R} : x > 0,\; x^2 < 2\}$ 의 상한이 실수 안에 존재함이 보장되며, 그 값이 바로 $\sqrt{2}$ 입니다.

### 3.2 하한의 존재성과 부호 반전 대칭성

완비성 공리는 상한에 대해서만 진술되어 있지만, 부호를 뒤집으면($x \mapsto -x$) 왼쪽 경계인 하한에 대해서도 똑같은 존재성이 공짜로 따라옵니다.

> **정리 (최대 하계 성질, Greatest Lower Bound Property)**
>
> 공집합이 아니고 아래로 유계인 실수의 부분집합 $S \subset \mathbb{R}$ 은 반드시 $\mathbb{R}$ 안에 하한 $\inf S$ 를 가지며, 집합 $-S = \{-s : s \in S\}$ 에 대해 다음이 성립한다.
>
> $$
> \inf S = -\sup(-S)
> $$

??? note "수식 배경과 전개: 완비성 공리로부터 하한($\inf$)의 존재성 유도"

    상한 공리만 가정하고 하한 $\inf S$ 의 존재성을 엄밀하게 끌어내는 과정입니다. 부호를 뒤집으면 부등호 방향이 반대로 바뀐다는 사실이 핵심입니다.

    **1단계: 집합 $-S$ 의 정의와 위로 유계성 확인**

    공집합이 아니고 아래로 유계인 집합 $S \subset \mathbb{R}$ 가 주어졌다고 합시다. $S$ 의 각 원소에 마이너스 부호를 붙인 집합을 $-S$ 로 정의합니다.

    $$
    -S = \{ -s : s \in S \}
    $$

    $S$ 가 공집합이 아니므로 $-S$ 도 공집합이 아닙니다. 또한 $S$ 가 아래로 유계이므로 어떤 하계 $a \in \mathbb{R}$ 가 존재하여 모든 $s \in S$ 에 대해 $a \le s$ 입니다. 양변에 $-1$ 을 곱하면 부등호 방향이 뒤집힙니다.

    $$
    -s \le -a \qquad (\forall s \in S)
    $$

    따라서 $-a$ 는 집합 $-S$ 의 상계가 되므로 $-S$ 는 **위로 유계**입니다.

    **2단계: 완비성 공리 적용**

    $-S$ 는 공집합이 아니고 위로 유계인 $\mathbb{R}$ 의 부분집합이므로, 완비성 공리에 의해 상한 $\alpha = \sup(-S) \in \mathbb{R}$ 가 반드시 존재합니다. 이제 $\beta = -\alpha$ 로 놓고, $\beta$ 가 $S$ 의 하한 조건 (i), (ii)를 만족하는지 확인합니다.

    **3단계: $\beta = -\sup(-S)$ 가 $S$ 의 하한임을 검증**

    - **조건 (i) ($S$ 의 하계인가?)**: $\alpha$ 는 $-S$ 의 상계이므로 모든 $s \in S$ 에 대해 $-s \le \alpha$ 입니다. 양변에 $-1$ 을 곱하면 $-\alpha \le s$, 즉 $\beta \le s$ 가 되어 $\beta$ 는 $S$ 의 하계입니다.
    - **조건 (ii) (가장 큰 하계인가?)**: $a$ 를 $S$ 의 임의의 하계라고 합시다. 그러면 1단계와 마찬가지로 $-a$ 는 $-S$ 의 상계입니다. $\alpha = \sup(-S)$ 는 $-S$ 의 최소 상계이므로 다음이 성립합니다.

    $$
    \alpha \le -a
    $$

    다시 양변에 $-1$ 을 곱해 부등호 방향을 뒤집으면 다음과 같습니다.

    $$
    a \le -\alpha = \beta
    $$

    따라서 $\beta$ 는 $S$ 의 임의의 하계 $a$ 보다 크거나 같으므로 $S$ 의 최대 하계, 즉 $\inf S = -\sup(-S)$ 입니다.

### 3.3 유계가 아닌 집합과 확장 실수의 표기 관례

만약 $S$ 가 위로 유계이지 않다면(예: $S = \mathbb{N}$ 또는 $S = (0, \infty)$) 실수 안에는 상한이 존재하지 않으며, 편의상 확장 실수계 $\overline{\mathbb{R}} = \mathbb{R} \cup \{-\infty, +\infty\}$ 에서 $\sup S = +\infty$ 로 적습니다. 마찬가지로 아래로 유계이지 않으면 $\inf S = -\infty$ 로 적습니다.

한편 이론식에서 간혹 등장하는 공집합 $\emptyset$ 의 경우, 모든 실수 $b \in \mathbb{R}$ 가 공허 참(vacuously true)으로 상계이자 하계가 되므로 $\sup \emptyset = -\infty$, $\inf \emptyset = +\infty$ 로 약속합니다. 이 규약 덕분에 $A \subseteq B \implies \sup A \le \sup B$, $\inf A \ge \inf B$ 라는 단조성이 공집합을 포함해서도 깨지지 않습니다.

---

## 4. $\sup / \inf$ 와 $\max / \min$ 의 차이

실해석학과 최적화 이론을 처음 접할 때 가장 자주 혼동하는 부분이 바로 **상한($\sup$)과 최댓값($\max$)**, 그리고 **하한($\inf$)과 최솟값($\min$)** 의 차이입니다.

### 4.1 핵심 차이: 집합 내부에 속하는가?

> **정의 (최댓값과 최솟값)**
>
> 집합 $S \subset \mathbb{R}$ 에 대해:
>
> - 원소 $M \in S$ 가 $\forall s \in S,\; s \le M$ 을 만족하면 $M$ 을 $S$ 의 **최댓값(maximum)** 이라 하고 $M = \max S$ 로 씁니다.
> - 원소 $m \in S$ 가 $\forall s \in S,\; m \le s$ 을 만족하면 $m$ 을 $S$ 의 **최솟값(minimum)** 이라 하고 $m = \min S$ 로 씁니다.

여기서 결정적인 조건은 **$M \in S$**, **$m \in S$**, 즉 최댓값과 최솟값은 **반드시 그 집합 $S$ 자신의 원소여야 한다**는 점입니다. 반면 상한 $\sup S$ 와 하한 $\inf S$ 는 집합의 경계값이므로 **$S$ 바깥에 있어도 무방**합니다.

따라서 두 개념 사이에는 다음과 같은 명쾌한 관계가 성립합니다.

1. $S$ 에 최댓값이 존재할 필요충분조건은 $\sup S \in S$ 인 것이며, 이때 $\max S = \sup S$ 입니다.
2. $S$ 에 최솟값이 존재할 필요충분조건은 $\inf S \in S$ 인 것이며, 이때 $\min S = \inf S$ 입니다.
3. 반대로 $\sup S$ 나 $\inf S$ 가 존재하더라도 그 값이 집합 $S$ 에 포함되지 않으면, $\max S$ 또는 $\min S$ 는 **존재하지 않습니다**.

| 집합 $S$ | $\inf S$ | $\min S$ | $\sup S$ | $\max S$ | 비고 |
| --- | --- | --- | --- | --- | --- |
| $[0, 1]$ (닫힌구간) | $0$ | $0$ | $1$ | $1$ | 양 끝점이 $S$ 에 포함되므로 $\min, \max$ 모두 존재 |
| $(0, 1)$ (열린구간) | $0$ | 없음 | $1$ | 없음 | 경계 $0, 1 \notin (0, 1)$ 이므로 $\min, \max$ 모두 없음 |
| $(0, 1]$ (반열린구간) | $0$ | 없음 | $1$ | $1$ | $0 \notin S$, $1 \in S$ |
| $\{2, 5, 9\}$ (유한집합) | $2$ | $2$ | $9$ | $9$ | 공집합이 아닌 유한집합은 항상 $\min, \max$ 존재 |
| $\{1/n : n \in \mathbb{N}\}$ | $0$ | 없음 | $1$ | $1$ | $n=1$ 에서 최댓값 $1$ 도달, $0$ 은 도달 불가 |
| $\{1 - 1/n : n \in \mathbb{N}\}$ | $0$ | $0$ | $1$ | 없음 | $n=1$ 에서 최솟값 $0$ 도달, $1$ 은 도달 불가 |
| $\mathbb{Z}$ (정수 전체) | $-\infty$ | 없음 | $+\infty$ | 없음 | 위·아래로 모두 유계가 아님 |

### 4.2 상한과 하한의 대수적 성질

최적화 목적 함수나 부등식을 다룰 때 자주 쓰는 $\sup, \inf$ 의 기본 연산 법칙을 정리해 둡시다. 공집합이 아닌 유계 집합 $A, B \subset \mathbb{R}$ 과 실수 $c \in \mathbb{R}$ 에 대해 다음과 같이 정의합니다.

$$
cA = \{ c a : a \in A \}, \qquad A + B = \{ a + b : a \in A,\; b \in B \}
$$

이때 다음 성질이 성립합니다.

1. **단조성(monotonicity)**: $A \subseteq B$ 이면 $\inf B \le \inf A \le \sup A \le \sup B$ 입니다. 집합이 커질수록 상한은 올라가거나 유지되고, 하한은 내려가거나 유지됩니다.
2. **상수배(scaling)**:
   - $c \ge 0$ 이면: $\sup(cA) = c\sup A$, $\quad \inf(cA) = c\inf A$
   - $c < 0$ 이면 부호가 반전되어 상한과 하한이 서로 바뀝니다:

$$
\sup(cA) = c\inf A, \qquad \inf(cA) = c\sup A
$$

3. **집합의 합(Minkowski sum)**:

$$
\sup(A + B) = \sup A + \sup B, \qquad \inf(A + B) = \inf A + \inf B
$$

   단, **같은 변수 $x$ 에 대한 두 함수 $f(x), g(x)$ 의 합**에 대해서는 집합의 합과 달리 등호가 아니라 부등호만 성립함에 주의해야 합니다! 모든 $x \in D$ 에 대해 $f(x) \le \sup_D f$ 이고 $g(x) \le \sup_D g$ 이므로 다음이 성립합니다.

$$
\sup_{x \in D} \bigl(f(x) + g(x)\bigr) \le \sup_{x \in D} f(x) + \sup_{x \in D} g(x), \qquad \inf_{x \in D} \bigl(f(x) + g(x)\bigr) \ge \inf_{x \in D} f(x) + \inf_{x \in D} g(x)
$$

   예를 들어 $D = [0, 1]$ 에서 $f(x) = x$, $g(x) = 1 - x$ 라면 $f(x) + g(x) = 1$ 이므로 $\sup_D (f + g) = 1$ 이지만 $\sup_D f + \sup_D g = 1 + 1 = 2$ 입니다. 각 함수가 최댓값에 도달하는 지점 $x$ 가 서로 다를 수 있기 때문입니다.

---

## 5. 아르키메데스 성질과 유리수의 조밀성

완비성 공리에서 곧바로 도출되는 가장 직관적이면서도 강력한 결과는 "아무리 큰 실수라도 자연수를 충분히 크게 잡으면 넘어설 수 있다"는 **아르키메데스 성질**입니다. 언뜻 당연해 보이지만, 순서체 공리만으로는 이 성질이 보장되지 않으며 반드시 완비성 공리가 필요합니다.

### 5.1 아르키메데스 성질(Archimedean Property)

> **정리 (아르키메데스 성질)**
>
> 1. 임의의 실수 $x \in \mathbb{R}$ 에 대하여 $n > x$ 를 만족하는 자연수 $n \in \mathbb{N}$ 이 존재한다. (즉, $\mathbb{N}$ 은 위로 유계가 아니다.)
> 2. 더 일반적으로, 임의의 양수 $x > 0$ 과 임의의 실수 $y \in \mathbb{R}$ 에 대하여 $nx > y$ 를 만족하는 자연수 $n \in \mathbb{N}$ 이 존재한다.
> 3. 특히 임의의 $\varepsilon > 0$ 에 대하여 $0 < \frac{1}{n} < \varepsilon$ 을 만족하는 자연수 $n \in \mathbb{N}$ 이 존재한다.

세 번째 명제(2번에서 $x = \varepsilon$, $y = 1$ 로 둔 경우)는 해석학에서 극한과 부등식을 증명할 때 거의 숨 쉬듯이 쓰입니다. 아무리 작은 양수 허용 오차 $\varepsilon > 0$ 를 주더라도, 그보다 더 작은 단위 분수 $\frac{1}{n}$ 을 언제든 찾을 수 있다는 뜻이기 때문입니다. 그 즉시 다음 따름정리를 얻습니다.

$$
\inf \left\{ \frac{1}{n} : n \in \mathbb{N} \right\} = 0
$$

왜냐하면 $0$ 은 모든 $n \in \mathbb{N}$ 에 대해 $0 < \frac{1}{n}$ 이므로 하계이고, 임의의 $\varepsilon > 0$ 에 대해 $\frac{1}{n} < \varepsilon = 0 + \varepsilon$ 인 $n \in \mathbb{N}$ 이 존재하여 2.2절의 $\varepsilon$-특성화를 만족하기 때문입니다.

??? note "수식 배경과 전개: 아르키메데스 성질과 $\inf\{1/n : n \in \mathbb{N}\} = 0$ 증명"

    아르키메데스 성질이 왜 완비성 공리의 직접적 결과인지 귀류법으로 확인합니다.

    **1단계: $\mathbb{N} = \{1, 2, 3, \dots\}$ 이 위로 유계가 아님을 증명**

    만약 결론과 반대로 $\mathbb{N}$ 이 위로 유계라고 가정해 봅시다. $\mathbb{N}$ 은 공집합이 아니므로, 완비성 공리에 의해 상한 $\alpha = \sup \mathbb{N} \in \mathbb{R}$ 가 존재합니다.

    이제 $\varepsilon = 1 > 0$ 에 대해 상한의 $\varepsilon$-특성화를 적용합니다. 그러면 $\alpha - 1$ 보다 큰 자연수 $m \in \mathbb{N}$ 이 적어도 하나 존재해야 합니다.

    $$
    \alpha - 1 < m
    $$

    양변에 $1$ 을 더하면 다음 부등식을 얻습니다.

    $$
    \alpha < m + 1
    $$

    그런데 $m \in \mathbb{N}$ 이면 $m + 1$ 도 자연수($m + 1 \in \mathbb{N}$)입니다. 즉, 상한 $\alpha$ 보다 더 큰 $\mathbb{N}$ 의 원소 $m + 1$ 이 존재하게 되어, $\alpha$ 가 $\mathbb{N}$ 의 상계라는 사실에 모순입니다. 따라서 $\mathbb{N}$ 은 위로 유계일 수 없으며, 임의의 $x \in \mathbb{R}$ 에 대해 $n > x$ 인 $n \in \mathbb{N}$ 이 반드시 존재합니다.

    **2단계: $nx > y$ 와 $1/n < \varepsilon$ 유도**

    $x > 0$ 과 $y \in \mathbb{R}$ 가 주어지면 $\frac{y}{x} \in \mathbb{R}$ 도 하나의 실수입니다. 1단계 결과를 실수 $\frac{y}{x}$ 에 적용하면 다음을 만족하는 $n \in \mathbb{N}$ 이 존재합니다.

    $$
    n > \frac{y}{x}
    $$

    $x > 0$ 이므로 양변에 $x$ 를 곱해도 부등호 방향이 유지되어 $nx > y$ 를 얻습니다. 여기에 $x = \varepsilon > 0$, $y = 1$ 을 대입하면 $n\varepsilon > 1$, 즉 $0 < \frac{1}{n} < \varepsilon$ 이 됩니다.

    **3단계: $\inf\{1/n : n \in \mathbb{N}\} = 0$ 결론**

    집합 $S = \{1/n : n \in \mathbb{N}\}$ 에 대해 모든 $n \in \mathbb{N}$ 이 $0 < 1/n$ 을 만족하므로 $0$ 은 $S$ 의 하계입니다. 또한 임의의 $\varepsilon > 0$ 에 대해 2단계에서 찾은 $n \in \mathbb{N}$ 이 $0 \le 1/n < 0 + \varepsilon$ 을 만족하므로, 하한의 $\varepsilon$-특성화에 의해 $\inf S = 0$ 입니다.

### 5.2 유리수의 조밀성(Density of $\mathbb{Q}$ in $\mathbb{R}$)

아르키메데스 성질을 한 번 더 활용하면, 아무리 좁은 두 실수 $x < y$ 사이에도 유리수가 반드시 존재함(심지어 무수히 많이 존재함)을 보일 수 있습니다.

> **정리 (유리수의 조밀성)**
>
> 임의의 두 실수 $x, y \in \mathbb{R}$ 이 $x < y$ 를 만족하면, 그 사이에 놓이는 유리수 $q \in \mathbb{Q}$ ($x < q < y$) 가 반드시 존재한다.

아이디어는 간격의 폭 $y - x > 0$ 보다 작아질 때까지 눈금을 잘게 쪼개는 것입니다. 아르키메데스 성질로 $n(y - x) > 1$ (즉 $\frac{1}{n} < y - x$) 인 자연수 $n \in \mathbb{N}$ 을 고르면, 간격 $\frac{1}{n}$ 짜리 눈금선 $\frac{m}{n}$ ($m \in \mathbb{Z}$) 들 중 하나가 반드시 열린구간 $(x, y)$ 안으로 떨어집니다. (구체적으로 $nx$ 바로 다음 정수 $m > nx$ 를 택하되 $m - 1 \le nx$ 가 되게 잡으면, $nx < m \le nx + 1 < nx + n(y - x) = ny$ 이므로 $x < \frac{m}{n} < y$ 입니다.)

비슷한 방식으로 $\sqrt{2}$ 를 평행이동·축소하면 두 실수 $x < y$ 사이에는 무리수 역시 반드시 존재합니다. 즉, 유리수 집합 $\mathbb{Q}$ 와 무리수 집합 $\mathbb{R} \setminus \mathbb{Q}$ 는 모두 실수 직선 전체에 빽빽하게 퍼져(**조밀, dense**) 있습니다. 딥러닝의 수치 표현 관점에서 보면, 컴퓨터의 부동소수점(floating-point)이나 양자화 격자는 유한 집합이지만, 이상적인 실수 모델에 유리수 격자로 원하는 정밀도 $\varepsilon$ 만큼 얼마든지 가깝게 근사할 수 있는 이론적 배경이 바로 조밀성과 아르키메데스 성질입니다.

---

## 6. 구체적 수치 예제

손으로 직접 숫자를 대입해 보며 $\sup, \inf, \max, \min$ 의 차이와 $\varepsilon$-특성화, 아르키메데스 성질의 작동을 확인해 봅시다.

### 6.1 예제 1: 집합 $S = \left\{1 - \frac{1}{n} : n \in \mathbb{N}\right\}$ 의 상한·하한과 $\varepsilon$-근사

집합 $S$ 의 원소를 $n = 1, 2, 3, \dots$ 순서로 나열해 봅시다.

$$
S = \left\{ 0,\; \frac{1}{2},\; \frac{2}{3},\; \frac{3}{4},\; \frac{4}{5},\; \dots \right\}
$$

1. **하한과 최솟값**: $n \ge 1$ 에 대해 $\frac{1}{n} \le 1$ 이므로 $1 - \frac{1}{n} \ge 0$ 입니다. 따라서 $0$ 은 $S$ 의 하계이며, 실제로 $n = 1$ 일 때 $1 - \frac{1}{1} = 0 \in S$ 에 도달합니다. 그러므로 다음이 성립합니다.

$$
\min S = \inf S = 0
$$

2. **상한과 최댓값**: 모든 $n \in \mathbb{N}$ 에 대해 $\frac{1}{n} > 0$ 이므로 $1 - \frac{1}{n} < 1$ 입니다. 따라서 $1$ 은 $S$ 의 상계입니다. 이제 임의의 $\varepsilon > 0$ 에 대해 $1 - \varepsilon < 1 - \frac{1}{n}$ 을 만족하는 $n \in \mathbb{N}$ 이 있는지 확인합시다.

$$
1 - \varepsilon < 1 - \frac{1}{n} \quad\Longleftrightarrow\quad \frac{1}{n} < \varepsilon \quad\Longleftrightarrow\quad n > \frac{1}{\varepsilon}
$$

   아르키메데스 성질에 의해 어떤 $\varepsilon > 0$ 을 주더라도 $n > \frac{1}{\varepsilon}$ 인 자연수 $n$ 을 항상 고를 수 있습니다. 따라서 $\sup S = 1$ 입니다. 그러나 $1 - \frac{1}{n} = 1$ 이 되는 자연수 $n$ 은 존재하지 않으므로 $1 \notin S$ 이며, **$\max S$ 는 존재하지 않습니다**.

실제 숫자로 $\varepsilon$-특성화를 확인해 봅시다.

| 허용 오차 $\varepsilon$ | 목표 하한 $1 - \varepsilon$ | 조건 $n > 1/\varepsilon$ | 최소 자연수 $n$ | 해당 원소 $s_n = 1 - \frac{1}{n}$ | $1 - \varepsilon < s_n \le 1$ 확인 |
| --- | --- | --- | --- | --- | --- |
| $\varepsilon = 0.01$ | $0.99$ | $n > 100$ | $n = 101$ | $1 - \frac{1}{101} \approx 0.990099$ | $0.99 < 0.990099 \le 1$ |
| $\varepsilon = 0.0005$ | $0.9995$ | $n > 2000$ | $n = 2001$ | $1 - \frac{1}{2001} \approx 0.99950025$ | $0.9995 < 0.99950025 \le 1$ |

<figure markdown>
![집합 1-1/n 의 원소를 수직선에 찍은 그림과 1 근처 확대](images/01-sup-not-max.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 상한은 있지만 최댓값은 없는 집합</span>

위 수직선은 $S=\{1-1/n\}$ 의 원소를 찍은 것입니다. 원소는 $1$ 에 한없이 몰리지만 $1$ 자체는 $S$ 에 없습니다. 아래 확대 그림에서 $\varepsilon=0.01$ 이면 $n=101$ 부터 모든 원소가 구간 $(0.99,\,1]$ 에 들어갑니다.
</figcaption>
</figure>

### 6.2 예제 2: 함수의 치역에서 $\inf$ 와 $\min$ 의 차이 비교

최적화에서 만나는 두 함수를 비교해 봅시다.

1. **지수 감쇠 함수 $f(x) = e^{-x} + 2 \quad (x \in \mathbb{R})$**

   $f$ 의 치역 $S_f = \{ e^{-x} + 2 : x \in \mathbb{R} \}$ 을 봅시다. 모든 실수 $x$ 에 대해 $e^{-x} > 0$ 이므로 $f(x) > 2$ 입니다. 즉 $2$ 는 $S_f$ 의 하계입니다.
   이제 $\varepsilon > 0$ 을 임의로 잡으면, $e^{-x} < \varepsilon \iff x > -\ln\varepsilon$ 이므로 예를 들어 $x = -\ln(\varepsilon/2)$ 를 대입하면 다음과 같습니다.

$$
f\bigl(-\ln(\varepsilon/2)\bigr) = \frac{\varepsilon}{2} + 2 < 2 + \varepsilon
$$

   따라서 $\inf_{x \in \mathbb{R}} f(x) = 2$ 입니다. 하지만 어떤 유한한 $x \in \mathbb{R}$ 에서도 $e^{-x} = 0$ 이 될 수 없으므로 $2 \notin S_f$ 이며, **$f$ 는 최솟값($\min$)을 갖지 않습니다**.

2. **열린구간과 닫힌구간에서의 이차함수 $g(x) = (x - 3)^2 + 1$**

   정의역이 열린구간 $D_1 = (1, 5)$ 인 경우와 닫힌구간 $D_2 = [1, 5]$ 인 경우의 치역을 비교해 봅시다.
   - $x \in (1, 5)$ 일 때, 꼭짓점 $x = 3$ 이 구간 내부에 포함되므로 $g(3) = 1$ 에 실제로 도달합니다. 반면 양 끝점 $x = 1, 5$ 에서 $g(1) = g(5) = 5$ 는 구간에서 빠져 있으므로 $5$ 는 치역 $(1, 5)$ 에 포함되지 않습니다. 즉 치역은 $[1, 5)$ 이 되어 $\inf = \min = 1$ 이지만, $\sup = 5$ 이고 **$\max$ 는 존재하지 않습니다**.
   - 반면 $x \in [1, 5]$ 로 정의역을 닫으면 치역은 $[1, 5]$ 가 되어 $\min = \inf = 1$, $\max = \sup = 5$ 가 모두 존재합니다. (3장에서 배울 최대·최소 정리의 핵심 조건이 바로 닫힌 유계 구간 $[a, b]$ 입니다.)

<figure markdown>
![지수 감쇠 함수와 열린구간 위 이차함수의 하한과 상한](images/01-inf-vs-min.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 하한에 도달하지 못하는 함수와 끝점이 빠진 정의역</span>

왼쪽의 $f(x)=e^{-x}+2$ 는 $2$ 에 한없이 가까워지지만 $2$ 가 되지는 않습니다. $\varepsilon=0.5$ 일 때 $x=-\ln(\varepsilon/2)\approx 1.386$ 에서 $f=2.25<2+\varepsilon$ 입니다. 오른쪽의 $g$ 는 $x=3$ 에서 최솟값 $1$ 을 갖지만, 끝점이 빠져 상한 $5$ 에는 도달하지 못합니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **손실 함수의 하한($\inf$)은 $0$ 이지만 최솟값($\min$)이 없는 분류 학습**: [선형 분류](../../ai/d2l/02-linear-classification.md)와 [최적화 알고리즘](../../ai/d2l/09-optimization.md)에서 선형 분리 가능한(linearly separable) 데이터에 대해 로지스틱 회귀나 소프트맥스 교차 엔트로피 손실 $\mathcal{L}(\mathbf{w})$ 를 최소화할 때, 모델이 모든 샘플을 올바르게 분류하는 방향 $\mathbf{w}_0$ 로 가중치를 $t\mathbf{w}_0$ ($t \to \infty$) 처럼 키우면 손실은 지수 함수 $e^{-t}$ 처럼 $0$ 에 한없이 가까워집니다. 이는 6.2절의 $f(x) = e^{-x} + 2$ 와 똑같은 구조로, $\inf_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = 0$ 은 존재하지만 유한한 가중치 $\mathbf{w} \in \mathbb{R}^d$ 에서는 **최솟값 $\min_{\mathbf{w}} \mathcal{L}(\mathbf{w})$ 가 존재하지 않습니다**. 이 때문에 실무에서는 L2 가중치 감쇠(weight decay)로 유계 영역에 머물게 하거나, 조기 종료(early stopping)와 $\varepsilon$-근사 해를 사용합니다.
2. **볼록 최적화와 쌍대성(Duality)의 $\inf$/$\sup$**: [볼록 최적화](../convex-optimization/index.md)에서 제약 최적화 문제의 라그랑주 쌍대 함수(Lagrange dual function) $g(\lambda) = \inf_{x} L(x, \lambda)$ 와 쌍대 문제 $\sup_{\lambda \ge 0} \inf_x L(x, \lambda)$ 는 최솟값·최댓값에 도달하지 않는 비유계·열린 영역까지 빠짐없이 다루기 위해 반드시 $\min, \max$ 대신 $\inf, \sup$ 으로 정의합니다. 또한 반복 최적화 알고리즘이 목표하는 정확도 $\mathcal{L}(\mathbf{w}_T) - \inf \mathcal{L} \le \varepsilon$ 자체가 상한·하한의 $\varepsilon$-특성화에 기초합니다.
3. **강화 학습의 가치 함수 상한과 유계 보상**: [다중 팔 밴딧](../../ai/rl/02-bandits.md)과 [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md), [정책 경사](../../ai/rl/11-policy-gradient.md)에서 각 단계의 보상 $R_t$ 가 유계($|R_t| \le R_{\max}$)라고 가정하면, 할인 계수 $\gamma \in [0, 1)$ 를 곱한 누적 보상 집합은 반드시 위로 유계이고 아래로 유계입니다. 완비성 공리 덕분에 모든 정책 $\pi$ 에 걸친 최적 가치 함수 $V^*(s) = \sup_\pi V^\pi(s)$ 가 실수값으로 잘 정의(well-defined)됩니다. 연속 행동 공간이나 비정상 정책 공간에서는 최적 정책이 집합 안에 정확히 도달하지 못하더라도, $\sup$ 의 $\varepsilon$-특성화에 의해 $V^{\pi_\varepsilon}(s) > V^*(s) - \varepsilon$ 인 $\varepsilon$-최적 정책이 항상 존재합니다.
4. **양자화 오차와 수치 정밀도 한계**: [양자화](../../ai/llm-techniques/09-quantization.md)와 [수치 해석](../numerical-analysis/index.md)에서 연속 가중치 텐서를 INT8/FP8 격자로 매핑할 때, 클리핑(clipping) 구간 $[-\alpha, \alpha]$ 를 잡거나 최악 오차 $\sup_i |w_i - \hat{w}_i|$ (즉 4장의 $\ell_\infty$ 노름)를 관리합니다. 컴퓨터가 실제로 다루는 수는 유한 정밀도 유리수 격자이지만, 유리수의 조밀성과 아르키메데스 성질이 비트 폭을 늘릴수록 오차 상한 $1/2^b$ 를 원하는 $\varepsilon$ 이하로 줄일 수 있음을 보장합니다.

---

## 정리

- **유리수의 빈틈과 완비성 공리**: $\mathbb{Q}$ 는 사칙연산과 순서 공리를 모두 만족하지만 $\sqrt{2}$ 같은 빈틈을 가집니다. $\mathbb{R}$ 은 **공집합이 아니고 위로 유계인 모든 부분집합이 상한 $\sup S \in \mathbb{R}$ 을 가진다**는 완비성 공리를 만족하며, 부호 반전($\inf S = -\sup(-S)$)에 의해 아래로 유계인 집합의 하한 $\inf S$ 도 항상 존재합니다.
- **상한·하한의 $\varepsilon$-특성화**: $\alpha = \sup S$ 는 $\alpha$ 가 상계이면서 임의의 $\varepsilon > 0$ 에 대해 $\alpha - \varepsilon < s \le \alpha$ 인 $s \in S$ 가 존재하는 것과 동치입니다.
- **$\sup / \inf$ 와 $\max / \min$ 의 차이**: $\max S$ 와 $\min S$ 는 반드시 집합 $S$ 내부의 원소여야 하므로 존재하지 않을 수 있지만(예: $(0, 1)$, $e^{-x}$), $\sup S$ 와 $\inf S$ 는 유계이기만 하면 경계에 도달하지 않아도 항상 존재합니다.
- **아르키메데스 성질과 조밀성**: 완비성 공리로부터 $\mathbb{N}$ 은 위로 유계가 아니며, 임의의 $\varepsilon > 0$ 에 대해 $0 < \frac{1}{n} < \varepsilon$ 인 자연수 $n$ 이 존재하고 $\inf\{1/n : n \in \mathbb{N}\} = 0$ 입니다. 그 결과 임의의 두 실수 사이에는 언제나 유리수와 무리수가 존재합니다.

다음 장인 [2. 수열의 극한과 급수 수렴](02-sequences-series.md)에서는 이 장에서 확립한 완비성 공리와 아르키메데스 성질을 바탕으로, 수열 $\{x_n\}$ 의 극한을 엄밀하게 정의하고 단조 수렴 정리·볼차노-바이어슈트라스 정리·코시 판정법을 증명합니다. 최적화와 확률론의 연결은 [볼록 최적화](../convex-optimization/index.md)와 [확률론](../probability/index.md)에서, 이어지는 함수의 연속성과 노름 공간은 [3. 연속성과 립시츠 연속, 평활도](03-continuity-lipschitz.md) 및 [4. 노름과 거리 공간, 완비성](04-norms-metric-spaces.md)에서 확인할 수 있습니다.
