---
title: 내부점법
tags:
  - math
  - optimization
  - convex-optimization
---

# 11. 내부점법

마지막 장은 부등식 제약이 있는 일반 볼록 문제를 풉니다. 아이디어는 간단합니다.
부등식 제약을 목적 함수에 붙는 **log barrier**로 바꾸면 10장의 등식 제약 문제가 됩니다.
그 문제를 뉴턴법으로 풀고, barrier의 가중치를 줄여 가며 반복합니다. 이 장은 이 방법(barrier method)이 왜 수렴하는지,
얼마나 많은 뉴턴 반복이 필요한지 유도합니다. 9장의 self-concordant 분석이 여기서 다항 시간 복잡도로 이어집니다.
CVXPY 같은 모델링 도구가 호출하는 솔버(ECOS, Clarabel, MOSEK)는 이 장의 원시-쌍대 내부점법을 구현한 프로그램입니다.

!!! info "원문과 자료"
    - 교재: Boyd & Vandenberghe, *Convex Optimization*, 11장 Interior-point methods (p.561–632)
    - 슬라이드: [EE364a 강의 슬라이드 p.353–395](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf#page=353)
    - 선수 내용: [5. 쌍대성](05-duality.md)의 KKT 조건과 쌍대 간극, [9장](09-unconstrained.md)의 self-concordant 함수,
      [10장](10-equality-constrained.md)의 등식 제약 뉴턴법

## 1. 문제와 가정

$$
\begin{aligned}
\text{minimize} \quad & f_0(x) \\
\text{subject to} \quad & f_i(x) \le 0, \quad i = 1, \dots, m \\
& Ax = b
\end{aligned}
$$

$f_0, \dots, f_m$ 은 볼록이고 두 번 연속 미분 가능합니다. $A \in \mathbf{R}^{p \times n}$, $\operatorname{rank} A = p$ 입니다.
최적값 $p^\star$ 가 유한하고 최적점이 존재한다고 가정합니다. 또 **엄격히 가능한 점**(strictly feasible point)이 있다고 가정합니다.
즉 $f_i(x) < 0$ ($i = 1, \dots, m$)과 $Ax = b$ 를 함께 만족하는 $x$ 가 있습니다. 그러면 Slater 조건에 의해
강쌍대성이 성립하고, 최적점에서 KKT 조건이 성립합니다.

$$
\begin{aligned}
& Ax^\star = b, \quad f_i(x^\star) \le 0, \quad \lambda^\star \succeq 0 \\
& \nabla f_0(x^\star) + \sum_{i=1}^m \lambda_i^\star \nabla f_i(x^\star) + A^\top \nu^\star = 0 \\
& -\lambda_i^\star f_i(x^\star) = 0, \quad i = 1, \dots, m
\end{aligned}
$$

LP, QP, QCQP, GP(볼록 형태), 그리고 일반화 부등식까지 포함하면 SOCP와 SDP가 모두 이 형태에 들어갑니다.

## 2. log barrier

### 지시 함수를 매끄럽게 근사합니다

부등식 제약을 목적 함수로 옮기면 정확한 표현은 지시 함수입니다.

$$
\text{minimize} \quad f_0(x) + \sum_{i=1}^m I_-(f_i(x)), \qquad
I_-(u) = \begin{cases} 0 & u \le 0 \\ \infty & u > 0 \end{cases}
$$

이 문제는 등식 제약만 남지만 목적 함수가 미분 불가능합니다. 따라서 $I_-$ 를 매끄러운 함수로 근사합니다.

$$
\hat{I}_-(u) = -\frac{1}{t} \log(-u), \qquad \operatorname{dom} \hat{I}_- = -\mathbf{R}_{++}
$$

$t > 0$ 는 근사의 정확도를 정합니다. $\hat{I}_-$ 는 볼록이고 증가 함수이며, $u \to 0^-$ 이면 무한대로 발산합니다.
$t$ 가 클수록 $u < 0$ 영역에서 0에 가까워지므로 $I_-$ 에 가까워집니다.

<figure markdown>
![log barrier와 지시 함수](images/11-log-barrier.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> log barrier와 지시 함수</span>

t 가 커질수록 log barrier가 지시 함수에 가까워집니다. u → 0 에서 발산하므로 반복점이 가능 집합 밖으로 나가지 못합니다.
</figcaption>
</figure>

### log barrier 함수

$$
\phi(x) = -\sum_{i=1}^m \log(-f_i(x)), \qquad \operatorname{dom} \phi = \{x \mid f_i(x) < 0,\; i = 1, \dots, m\}
$$

$\phi$ 를 **log barrier 함수**라고 합니다. 근사 문제는 $\text{minimize}\; f_0(x) + (1/t)\phi(x)$ s.t. $Ax = b$ 입니다.
실제로는 목적 함수에 $t$ 를 곱한 $t f_0 + \phi$ 를 씁니다. $\phi$ 의 그래디언트와 헤시안은 다음과 같습니다.

$$
\begin{aligned}
\nabla \phi(x) &= \sum_{i=1}^m \frac{1}{-f_i(x)} \nabla f_i(x) \\
\nabla^2 \phi(x) &= \sum_{i=1}^m \frac{1}{f_i(x)^2} \nabla f_i(x) \nabla f_i(x)^\top + \sum_{i=1}^m \frac{1}{-f_i(x)} \nabla^2 f_i(x)
\end{aligned}
$$

제약 경계($f_i \to 0$)에 가까울수록 첫 항의 가중치 $1/f_i^2$ 가 커집니다. 경계 근처에서 헤시안이 커지므로
뉴턴 단계가 짧아지고, 반복점은 경계를 넘지 않습니다.

??? note "수식 배경과 전개: log barrier 함수 $\phi(x)$ 의 그래디언트와 헤시안 유도"

    **기호와 배경**

    중심화 단계에서 뉴턴법을 실행하려면 장벽 함수 $\phi(x) = -\sum_{i=1}^m \log(-f_i(x))$ 의 1차 도함수(그래디언트)와 2차 도함수(헤시안)가 반드시 필요합니다. 또한 헤시안 식을 유도해 보면 경계 근처에서 뉴턴 보폭이 자동으로 짧아지는 원리가 드러납니다.

    - $\sum_{i=1}^m$: 인덱스 $i$ 가 $1$ 부터 $m$ 까지 바뀔 때 각 항을 모두 더한다는 기호입니다. 여기서 $m$ 은 부등식 제약의 개수입니다.
    - $\log$: 자연로그($\ln$, 밑이 $e$ 인 로그)입니다. 입력값이 $0$ 에 가까워지면 $-\infty$ 로 발산하므로 $-\log(-f_i(x))$ 는 경계($f_i(x) \to 0^-$)에서 $+\infty$ 로 치솟아 장벽 역할을 합니다.
    - $\nabla f_i(x)$: $i$ 번째 제약 함수 $f_i$ 의 그래디언트(길이 $n$ 의 열벡터)입니다.
    - $\nabla f_i(x)\nabla f_i(x)^\top$: 길이 $n$ 의 열벡터와 길이 $n$ 의 행벡터를 곱해 만든 $n \times n$ 외적(outer product) 행렬입니다.
    - $\nabla^2 f_i(x)$: $f_i$ 의 2차 편미분을 모은 $n \times n$ 헤시안 행렬입니다.

    **단계별 전개**

    먼저 하나의 항 $\phi_i(x) = -\log(-f_i(x))$ 에 대한 그래디언트를 구합니다. 바깥 함수 $u \mapsto -\log(-u)$ 를 $u$ 로 미분하면 $-\frac{1}{-u} \cdot (-1) = \frac{1}{-u}$ 가 됩니다. 여기에 연쇄 법칙(chain rule)으로 안쪽 함수 $f_i(x)$ 의 그래디언트 $\nabla f_i(x)$ 를 곱하고 $i=1,\dots,m$ 에 대해 모두 더합니다.

    $$
    \nabla \phi(x) = \sum_{i=1}^m \nabla \big(-\log(-f_i(x))\big) = \sum_{i=1}^m \frac{1}{-f_i(x)} \nabla f_i(x)
    $$

    이제 $\nabla \phi(x)$ 를 한 번 더 미분해 헤시안 $\nabla^2 \phi(x)$ 를 구합니다. 각 항 $\frac{1}{-f_i(x)} \nabla f_i(x)$ 은 스칼라 함수 $a(x) = (-f_i(x))^{-1}$ 와 벡터 함수 $b(x) = \nabla f_i(x)$ 의 곱이므로 곱의 미분법을 적용합니다. 먼저 $a(x)$ 의 그래디언트를 거듭제곱 미분과 연쇄 법칙으로 구합니다.

    $$
    \nabla \left( (-f_i(x))^{-1} \right) = -(-f_i(x))^{-2} \cdot (-\nabla f_i(x)) = \frac{1}{f_i(x)^2} \nabla f_i(x)
    $$

    벡터 함수와 스칼라 함수의 곱에 대한 미분 법칙 $\nabla\big(a(x) b(x)\big) = b(x) (\nabla a(x))^\top + a(x) \nabla b(x)$ 에 위 결과와 $\nabla b(x) = \nabla^2 f_i(x)$ 를 대입하면 각 항 $i$ 의 헤시안을 얻습니다.

    $$
    \nabla^2 \phi_i(x) = \nabla f_i(x) \left(\frac{1}{f_i(x)^2} \nabla f_i(x)\right)^\top + \frac{1}{-f_i(x)} \nabla^2 f_i(x) = \frac{1}{f_i(x)^2} \nabla f_i(x) \nabla f_i(x)^\top + \frac{1}{-f_i(x)} \nabla^2 f_i(x)
    $$

    이 식을 $i = 1, \dots, m$ 에 걸쳐 더하면 본문의 헤시안 공식이 완성됩니다. $f_i(x) < 0$ 이고 $f_i$ 가 볼록($\nabla^2 f_i \succeq 0$)이므로 두 합 모두 양의 준정부호이며, 경계($f_i(x) \to 0^-$) 근처에서는 분모 $f_i(x)^2$ 이 $0$ 에 가까워져 곡률이 폭발적으로 커집니다.

    한 줄 직관: **제약 경계에 다가갈수록 장벽의 1차 기울기($-1/f_i$)뿐 아니라 곡률($1/f_i^2$)이 제곱 속도로 가파르게 커져서, 뉴턴법이 경계를 뚫지 못하도록 보폭을 스스로 줄여 줍니다.**

    - **관련 기초 문서**: [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [3. 볼록 함수](03-convex-functions.md), [9. 제약 없는 최소화](09-unconstrained.md)

## 3. central path

### 정의

각 $t > 0$ 에 대해 다음 문제를 생각합니다. 이 문제를 **중심화 문제**(centering problem)라고 합니다.

$$
\begin{aligned}
\text{minimize} \quad & t f_0(x) + \phi(x) \\
\text{subject to} \quad & Ax = b
\end{aligned}
$$

해가 유일하다고 가정하고 $x^\star(t)$ 로 씁니다. 점들의 집합 $\{x^\star(t) \mid t > 0\}$ 을 **central path**라고 합니다.
$t \to 0$ 이면 $x^\star(t)$ 는 가능 집합의 analytic center로 가고, $t \to \infty$ 이면 최적점 $x^\star$ 로 갑니다.

### central path의 점은 쌍대 가능점을 줍니다

$x^\star(t)$ 의 최적 조건은 10장의 형태입니다. 어떤 $\hat{\nu}$ 에 대해 다음이 성립합니다.

$$
t \nabla f_0(x^\star(t)) + \sum_{i=1}^m \frac{1}{-f_i(x^\star(t))} \nabla f_i(x^\star(t)) + A^\top \hat{\nu} = 0
$$

양변을 $t$ 로 나누고 다음과 같이 정의합니다.

$$
\lambda_i^\star(t) = -\frac{1}{t f_i(x^\star(t))}, \qquad \nu^\star(t) = \frac{\hat{\nu}}{t}
$$

$f_i(x^\star(t)) < 0$ 이므로 $\lambda^\star(t) \succ 0$ 입니다. 위 식은 $x^\star(t)$ 가 Lagrangian
$L(x, \lambda^\star(t), \nu^\star(t))$ 를 최소화한다는 뜻입니다. 따라서 $(\lambda^\star(t), \nu^\star(t))$ 는 **쌍대 가능점**이고, 쌍대 함수값을 계산할 수 있습니다.

$$
g(\lambda^\star(t), \nu^\star(t)) = f_0(x^\star(t)) + \sum_{i=1}^m \lambda_i^\star(t) f_i(x^\star(t)) + \nu^\star(t)^\top (Ax^\star(t) - b) = f_0(x^\star(t)) - \frac{m}{t}
$$

$\lambda_i^\star(t) f_i(x^\star(t)) = -1/t$ 가 $m$ 개 더해졌습니다. 약쌍대성 $g \le p^\star$ 에서 다음을 얻습니다.

$$
f_0(x^\star(t)) - p^\star \le \frac{m}{t}
$$

**central path의 점은 $m/t$ 이하의 준최적성을 가지고, 그 증명서(쌍대 가능점)도 함께 줍니다.**
$t$ 만 키우면 원하는 정확도에 도달합니다. 이 결과가 barrier method의 정지 조건을 줍니다.

??? note "수식 배경과 전개: central path 에서 쌍대 가능점 구성과 쌍대 간극 $m/t$ 유도"

    **기호와 배경**

    유한한 $t > 0$ 에 대해 중심화 문제를 풀었을 때, 우리가 얻은 근사해 $x^\star(t)$ 가 진짜 최적값 $p^\star$ 와 최대 얼마나 차이 나는지 정확히 보증(수치적 증명서 확보)할 수 있어야 알고리즘을 멈출 기준을 세울 수 있습니다.

    - $t > 0$: 장벽 함수 $\phi(x)$ 에 비해 원래 목적 함수 $f_0(x)$ 에 얼마나 큰 비중을 둘지 결정하는 양수 매개변수입니다.
    - $\hat{\nu} \in \mathbf{R}^p$: 중심화 문제($\min t f_0 + \phi$ s.t. $Ax = b$)의 등식 제약에 대응하는 라그랑주 승수입니다.
    - $\lambda_i^\star(t), \nu^\star(t)$: 원래 문제의 부등식 제약과 등식 제약에 대응하는 쌍대 변수 후보입니다.
    - $L(x, \lambda, \nu)$ (라그랑지안)와 $g(\lambda, \nu)$ (쌍대 함수): 제약 조건을 가중치 $\lambda, \nu$ 로 목적 함수에 합친 뒤 $x$ 에 대해 최소화한 하한 함수입니다.
    - $p^\star$: 원래 최적화 문제의 진짜 최솟값입니다.

    **단계별 전개**

    $x^\star(t)$ 는 등식 제약 문제 $\min\; t f_0(x) + \phi(x)$ s.t. $Ax = b$ 의 최적점이므로 10장의 최적 조건을 만족합니다. 여기에 앞서 구한 $\nabla \phi(x)$ 를 대입합니다.

    $$
    t \nabla f_0(x^\star(t)) + \sum_{i=1}^m \frac{1}{-f_i(x^\star(t))} \nabla f_i(x^\star(t)) + A^\top \hat{\nu} = 0
    $$

    양변을 양수 $t$ 로 나누고, $\lambda_i^\star(t) = -\frac{1}{t f_i(x^\star(t))}$, $\nu^\star(t) = \frac{\hat{\nu}}{t}$ 로 치환합니다.

    $$
    \nabla f_0(x^\star(t)) + \sum_{i=1}^m \lambda_i^\star(t) \nabla f_i(x^\star(t)) + A^\top \nu^\star(t) = 0
    $$

    정의역 조건상 $f_i(x^\star(t)) < 0$ 이고 $t > 0$ 이므로 분모 $t f_i(x^\star(t))$ 는 음수입니다. 따라서 앞에 마이너스가 붙은 $\lambda_i^\star(t) > 0$ 이 모든 $i$ 에서 성립합니다. 또한 위 식은 원래 문제의 라그랑지안 $L(x, \lambda^\star(t), \nu^\star(t)) = f_0(x) + \sum_{i=1}^m \lambda_i^\star(t) f_i(x) + \nu^\star(t)^\top(Ax - b)$ 의 $x$ 에 대한 그래디언트가 $x = x^\star(t)$ 에서 $0$ 임을 뜻합니다.

    $f_0, f_i$ 가 볼록이고 $\lambda^\star(t) \succ 0$ 이므로 $L(\cdot, \lambda^\star(t), \nu^\star(t))$ 는 $x$ 에 대한 볼록 함수입니다. 따라서 기울기가 $0$ 인 $x^\star(t)$ 가 라그랑지안의 전역 최솟점이 되며, 쌍대 함수 $g(\lambda^\star(t), \nu^\star(t)) = \inf_x L(x, \lambda^\star(t), \nu^\star(t))$ 의 값은 $x = x^\star(t)$ 를 직접 대입해 구할 수 있습니다. 이때 $Ax^\star(t) = b$ 이고 $\lambda_i^\star(t) f_i(x^\star(t)) = -\frac{1}{t}$ 이 $m$ 번 더해집니다.

    $$
    g(\lambda^\star(t), \nu^\star(t)) = f_0(x^\star(t)) + \sum_{i=1}^m \left(-\frac{1}{t}\right) + \nu^\star(t)^\top(0) = f_0(x^\star(t)) - \frac{m}{t}
    $$

    이 값이 유한하므로 $(\lambda^\star(t), \nu^\star(t))$ 는 쌍대 가능점입니다. 약쌍대성 $g(\lambda^\star(t), \nu^\star(t)) \le p^\star$ 를 적용해 정리하면 준최적성 상계를 얻습니다.

    $$
    f_0(x^\star(t)) - \frac{m}{t} \le p^\star \implies f_0(x^\star(t)) - p^\star \le \frac{m}{t}
    $$

    한 줄 직관: **중심점 $x^\star(t)$ 에서는 각 제약의 벌점 가중치가 오차를 정확히 $1/t$ 씩만 허용하도록 균형을 이루며, 제약이 $m$ 개이므로 전체 최적값과의 차이도 최대 $m/t$ 를 넘지 않습니다.**

    - **관련 기초 문서**: [5. 쌍대성](05-duality.md), [4. 볼록 최적화 문제](04-convex-problems.md)

### KKT 조건의 수정으로 보기

$x = x^\star(t)$, $\lambda = \lambda^\star(t)$, $\nu = \nu^\star(t)$ 는 다음 조건을 만족합니다.

$$
\begin{aligned}
& Ax = b, \quad f_i(x) \le 0, \quad \lambda \succeq 0 \\
& \nabla f_0(x) + \sum_{i=1}^m \lambda_i \nabla f_i(x) + A^\top \nu = 0 \\
& -\lambda_i f_i(x) = 1/t, \quad i = 1, \dots, m
\end{aligned}
$$

1절의 KKT 조건과 다른 곳은 마지막 줄뿐입니다. complementary slackness 조건 $-\lambda_i f_i = 0$ 이 $-\lambda_i f_i = 1/t$ 로 완화되었습니다.
$t \to \infty$ 이면 원래의 KKT 조건으로 돌아갑니다. 6절의 원시-쌍대 내부점법은 이 수정 KKT 방정식을 직접 풉니다.

### 힘의 장 해석

$\phi$ 의 각 항 $-\log(-f_i(x))$ 를 퍼텐셜로 보면, 제약 $i$ 는 점 $x$ 에 힘 $-\nabla f_i(x)/f_i(x)$ 를 가합니다.
이 힘은 경계에서 멀어지는 방향이고, 경계에 가까울수록 커집니다. 목적 함수는 힘 $-t\nabla f_0(x)$ 를 가합니다.
$x^\star(t)$ 는 이 힘들이 평형을 이루는 점입니다. $t$ 를 키우면 목적 함수의 힘이 커져서 점이 경계 쪽 최적점으로 밀려갑니다.

<figure markdown>
![LP 의 central path](images/11-central-path.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> LP 의 central path</span>

central path는 analytic center에서 출발해 t 가 커질수록 최적 꼭짓점 x* = (1.5, 2.5) 로 다가갑니다.
</figcaption>
</figure>

## 4. barrier method

### 알고리즘

중심화 문제를 $t$ 가 큰 값에서 한 번에 풀면 뉴턴법이 느립니다. 헤시안이 경계 근처에서 급변하기 때문입니다.
대신 $t$ 를 조금씩 키우면서, 직전 중심점을 다음 중심화의 시작점으로 씁니다(warm start).

1. 엄격히 가능한 $x$, $t := t^{(0)} > 0$, $\mu > 1$, 허용 오차 $\epsilon > 0$ 을 정합니다.
2. **중심화 단계**: $x$ 에서 시작해 $\min\; t f_0 + \phi$ s.t. $Ax = b$ 를 10장의 뉴턴법으로 풀고, 결과 $x^\star(t)$ 를 $x$ 로 둡니다.
3. $m/t < \epsilon$ 이면 멈춥니다.
4. $t := \mu t$ 로 키우고 2단계로 돌아갑니다.

2단계를 **바깥 반복**(outer iteration), 그 안의 뉴턴 반복을 **안쪽 반복**(inner iteration)이라고 합니다.
이 방법은 **경로 추종법**(path-following method)이라고도 부릅니다. central path 위의 점을 차례로 따라가기 때문입니다.

### μ 의 선택: 바깥 반복과 안쪽 반복의 맞교환

바깥 반복 한 번마다 쌍대 간극 $m/t$ 가 정확히 $\mu$ 배로 줄어듭니다. 따라서 바깥 반복 횟수는 다음과 같습니다.

$$
\left\lceil \frac{\log\big(m / (\epsilon t^{(0)})\big)}{\log \mu} \right\rceil
$$

$\mu$ 가 크면 바깥 반복은 적지만, 시작점이 새 중심에서 멀어지므로 중심화마다 뉴턴 반복이 늘어납니다.
$\mu$ 가 1에 가까우면 그 반대입니다. 교재의 수치 실험에서는 $\mu$ 를 10~100 범위에서 고르면 총 반복 횟수가 거의 같고,
수십 회 수준입니다.

??? note "수식 배경과 전개: 바깥 반복 횟수 $\lceil \log(m/(\epsilon t^{(0)})) / \log \mu \rceil$ 유도"

    **기호와 배경**

    barrier method 에서 가중치 $t$ 를 매번 $\mu$ 배씩 키울 때, 목표로 하는 오차 $\epsilon$ 이하에 도달하기까지 바깥 반복(중심화 단계)을 정확히 몇 번 수행해야 하는지 계산하는 공식입니다.

    - $t^{(0)} > 0$: 첫 번째 중심화 단계에서 사용하는 초기 가중치입니다.
    - $\mu > 1$: 바깥 반복이 한 번 끝날 때마다 $t$ 에 곱하는 배율입니다(예: $\mu = 10$ 또는 $50$).
    - $\epsilon > 0$: 사용자가 허용하는 최대 쌍대 간극(정확도 목표)입니다.
    - $\lceil u \rceil$ (천장 함수, ceiling): 실수 $u$ 보다 크거나 같은 가장 작은 정수입니다(예: $\lceil 2.1 \rceil = 3$).

    **단계별 전개**

    초기값 $t^{(0)}$ 에서 시작해 바깥 반복을 $k$ 번 수행하고 $t$ 를 $\mu$ 배씩 $k$ 번 키운 뒤의 매개변수 값을 $t^{(k)}$ 라 둡니다.

    $$
    t^{(k)} = \mu^k t^{(0)}
    $$

    이 시점의 중심점 $x^\star(t^{(k)})$ 가 보장하는 쌍대 간극은 $\frac{m}{t^{(k)}}$ 이므로, 정지 조건을 만족하려면 이 값이 $\epsilon$ 이하가 되어야 합니다.

    $$
    \frac{m}{\mu^k t^{(0)}} \le \epsilon
    $$

    양변에 양수 $\mu^k$ 를 곱하고 $\epsilon$ 으로 나누어 지수항 $\mu^k$ 를 왼쪽에 분리합니다.

    $$
    \mu^k \ge \frac{m}{\epsilon t^{(0)}}
    $$

    양변에 자연로그 $\log$ 를 취하면 로그 법칙 $\log(\mu^k) = k \log \mu$ 가 성립합니다. $\mu > 1$ 이므로 $\log \mu > 0$ 이어서 양변을 $\log \mu$ 로 나누어도 부등호 방향이 유지됩니다.

    $$
    k \log \mu \ge \log\left(\frac{m}{\epsilon t^{(0)}}\right) \implies k \ge \frac{\log\big(m / (\epsilon t^{(0)})\big)}{\log \mu}
    $$

    반복 횟수 $k$ 는 정수여야 하므로, 위 하한을 만족하는 가장 작은 정수인 천장 함수 $\lceil \cdot \rceil$ 를 씌우면 본문의 공식이 됩니다.

    한 줄 직관: **쌍대 간극이 매 바깥 반복마다 $\mu$ 배씩 기하급수적으로 줄어들기 때문에, 오차를 $10^8$ 배 줄이는 데도 필요한 바깥 반복 횟수는 로그 스케일로 매우 작습니다.**

    - **관련 기초 문서**: [5. 쌍대성](05-duality.md), [수치해석과 컴퓨터 산술](../numerical-analysis/index.md)

$m = 100$, $n = 50$ 인 무작위 LP (inequality form, $\min c^\top x$ s.t. $Ax \preceq b$)를 풀었습니다.
$t^{(0)} = 1$ 에서 시작해 쌍대 간극 $10^{-6}$ 까지 줄였고, 첫 중심화(6회)도 반복 횟수에 포함했습니다.

| $\mu$ | 바깥 반복 | 총 뉴턴 반복 | 중심화 1회당 뉴턴 반복 |
| --- | --- | --- | --- |
| 2 | 28 | 82 | 1~5 |
| 50 | 6 | 53 | 6~12 |
| 150 | 5 | 41 | 6~12 |

<figure markdown>
![barrier method의 쌍대 간극](images/11-barrier-gap.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> barrier method의 쌍대 간극</span>

μ 가 클수록 계단이 높고 깁니다. 세 경우 모두 간극을 10⁸ 배 줄이는 데 뉴턴 반복 100회 미만이 듭니다.
</figcaption>
</figure>

### 초기값 t⁽⁰⁾

$m/t^{(0)}$ 는 첫 중심화 뒤의 쌍대 간극입니다. 너무 크면 바깥 반복이 쓸데없이 늘고, 너무 작으면 첫 중심화가 오래 걸립니다.
쌍대 가능점 $(\lambda, \nu)$ 를 알고 쌍대 간극이 $\eta$ 이면 $t^{(0)} = m/\eta$ 로 고르는 것이 합리적입니다.

## 5. Phase I: 시작점 찾기

barrier method는 엄격히 가능한 시작점이 필요합니다. 이 점을 찾는 과정을 **Phase I**이라고 합니다.
찾은 점에서 barrier method를 실행하는 과정은 **Phase II** 라고 합니다.

### 기본 Phase I

새 변수 $s \in \mathbf{R}$ 를 도입해 다음 문제를 풉니다.

$$
\begin{aligned}
\text{minimize} \quad & s \\
\text{subject to} \quad & f_i(x) \le s, \quad i = 1, \dots, m \\
& Ax = b
\end{aligned}
$$

$Ax = b$ 를 만족하는 아무 $x^{(0)}$ 를 고르고 $s > \max_i f_i(x^{(0)})$ 로 두면 이 문제는 처음부터 엄격히 가능합니다.
따라서 barrier method로 풀 수 있습니다. 최적값 $\bar{p}^\star$ 에 따라 결론이 나뉩니다.

| 결과 | 의미 |
| --- | --- |
| $\bar{p}^\star < 0$ | 원래 문제가 엄격히 가능합니다. $s < 0$ 이 되는 순간 멈추고 그 $x$ 를 씁니다. |
| $\bar{p}^\star > 0$ | 원래 문제가 불가능합니다. 쌍대 가능점이 $\bar{p}^\star > 0$ 을 증명하는 순간 멈춥니다. |
| $\bar{p}^\star = 0$ | 가능하지만 엄격히 가능하지 않습니다(경계에만 가능점이 있음). |

### 불가능성의 합

$s$ 를 제약마다 따로 둔 변형도 있습니다.

$$
\text{minimize} \quad \mathbf{1}^\top s \quad \text{subject to} \quad f_i(x) \le s_i, \quad s \succeq 0, \quad Ax = b
$$

원래 문제가 불가능할 때, 이 변형의 해는 대개 많은 제약을 만족하고 일부만 위반합니다. $\ell_1$ 노름 벌점이 희소한 해를 주는 원리와 같습니다.
어떤 제약이 문제를 불가능하게 만드는지 찾을 때 유용합니다.

### infeasible start 뉴턴법을 쓰는 방법

10장의 infeasible start 뉴턴법을 쓰면 $Ax = b$ 를 처음부터 만족할 필요가 없습니다. 원래 문제에 $f_i(x) \le s$, $s = 0$ 제약을 더합니다.
$s$ 를 크게 시작하면 등식 제약 $s = 0$ 만 처음에 위반된 상태에서 barrier method를 시작할 수 있습니다.

## 6. 복잡도 분석

### 가정

$t f_0 + \phi$ 가 모든 $t \ge t^{(0)}$ 에서 self-concordant 함수라고 가정합니다. LP, QP, QCQP의 log barrier는 이 조건을 만족합니다.
9장의 결과에 따르면 이때 뉴턴법의 반복 횟수는 시작점의 준최적성으로만 묶입니다.

### 중심화 1회당 뉴턴 반복

$x = x^\star(t)$ 에서 출발해 $x^\star(\mu t)$ 를 구하는 중심화를 생각합니다. 시작점의 준최적성은
쌍대성을 써서 다음과 같이 묶을 수 있습니다.

$$
\mu t f_0(x) + \phi(x) - \big(\mu t f_0(x^+) + \phi(x^+)\big) \le m(\mu - 1 - \log \mu)
$$

9장의 self-concordant 한계에 넣으면 중심화 1회의 뉴턴 반복 횟수는 다음 이하입니다.

$$
\frac{m(\mu - 1 - \log \mu)}{\gamma} + c, \qquad \gamma = \frac{\alpha\beta(1 - 2\alpha)^2}{20 - 8\alpha}
$$

$c$ 는 이차 수렴 단계의 $\log_2 \log_2(1/\epsilon)$ 항입니다(실용적으로 6 정도). 이 한계는 $n$, $p$, 문제 데이터, $t$ 와 무관합니다.
$\mu - 1 - \log \mu$ 는 $\mu$ 가 1에 가까우면 $(\mu - 1)^2/2$ 처럼 작고, $\mu$ 가 크면 거의 선형으로 커집니다.

### 총 뉴턴 반복과 √m 한계

바깥 반복 횟수를 곱하면 총 뉴턴 반복의 상한을 얻습니다.

$$
N = \left\lceil \frac{\log\big(m/(t^{(0)}\epsilon)\big)}{\log \mu} \right\rceil \left(\frac{m(\mu - 1 - \log\mu)}{\gamma} + c\right)
$$

$\mu$ 를 고정하면 $N$ 은 $m$ 에 비례합니다. 그런데 $\mu = 1 + 1/\sqrt{m}$ 으로 고르면 $\mu - 1 - \log\mu \le 1/(2m)$ 과
$\log \mu \ge (\log 2)/\sqrt{m}$ 이 성립합니다. 대입하면 다음을 얻습니다.

$$
N \le \left\lceil \sqrt{m}\, \log_2 \frac{m}{t^{(0)}\epsilon} \right\rceil \left(\frac{1}{2\gamma} + c\right) = O\!\left(\sqrt{m} \log \frac{m}{t^{(0)}\epsilon}\right)
$$

**뉴턴 반복 횟수가 제약 개수의 제곱근과 정확도의 로그에 비례합니다.** 뉴턴 반복 하나의 비용이 다항식이므로
전체 알고리즘이 다항 시간입니다. 이것이 내부점법의 이론적 핵심 결과입니다.

??? note "수식 배경과 전개: 중심화 준최적성 상계와 $\sqrt{m}$ 다항 시간 복잡도 유도"

    **기호와 배경**

    왜 $\mu$ 를 $10$ 같은 고정 상수가 아니라 $1 + 1/\sqrt{m}$ 처럼 제약 개수 $m$ 에 맞춰 아주 조금씩만 키워야 최악 복잡도가 $O(m)$ 에서 $O(\sqrt{m})$ 으로 떨어지는지 유도합니다.

    - $x = x^\star(t)$ 와 $x^+ = x^\star(\mu t)$: 각각 이전 단계($t$)의 중심점과 새 단계($\mu t$)의 목표 중심점입니다.
    - $\gamma$: self-concordant 함수의 감쇠 뉴턴 단계 1회당 목적 함수가 최소한으로 줄어드는 보폭 상수입니다.
    - $O(\cdot)$ (빅오 표기): 상수 인수를 생략하고 제약 개수 $m$ 과 정밀도 $\epsilon$ 에 따라 총 반복 횟수가 증가하는 점근적 비율을 나타냅니다.

    **단계별 전개**

    먼저 새 중심화 문제 $\min\; \mu t f_0(z) + \phi(z)$ s.t. $Az = b$ 에서 시작점 $x = x^\star(t)$ 의 준최적성 $\mu t f_0(x) + \phi(x) - (\mu t f_0(x^+) + \phi(x^+))$ 를 묶어 봅시다. 3절에서 보였듯이 $x$ 는 라그랑지안 $L(z, \lambda^\star(t), \nu^\star(t))$ 를 최소화하므로, 가능점 $x^+$ ($Ax^+ = b$) 에 대해 다음 부등식이 성립합니다.

    $$
    f_0(x) + \sum_{i=1}^m \lambda_i^\star(t) f_i(x) \le f_0(x^+) + \sum_{i=1}^m \lambda_i^\star(t) f_i(x^+)
    $$

    여기서 $\lambda_i^\star(t) = -\frac{1}{t f_i(x)}$ 이므로 왼쪽 합은 $-\frac{m}{t}$ 이고, 오른쪽 합은 $-\frac{1}{t}\sum_{i=1}^m \frac{f_i(x^+)}{f_i(x)}$ 입니다. 양변에 $\mu t$ 를 곱해 $f_0$ 차이를 왼쪽으로 모읍니다.

    $$
    \mu t \big(f_0(x) - f_0(x^+)\big) \le m\mu - \mu \sum_{i=1}^m \frac{f_i(x^+)}{f_i(x)} = \sum_{i=1}^m \left(\mu - \mu \frac{f_i(x^+)}{f_i(x)}\right)
    $$

    이제 양변에 $\phi(x) - \phi(x^+) = \sum_{i=1}^m \big(-\log(-f_i(x)) + \log(-f_i(x^+))\big) = \sum_{i=1}^m \log\frac{f_i(x^+)}{f_i(x)}$ 를 더하고, 양수 비율 $u_i = \frac{f_i(x^+)}{f_i(x)} > 0$ 으로 치환합니다.

    $$
    \big(\mu t f_0(x) + \phi(x)\big) - \big(\mu t f_0(x^+) + \phi(x^+)\big) \le \sum_{i=1}^m \big(\mu - \mu u_i + \log u_i\big)
    $$

    함수 $h(u) = \mu - \mu u + \log u$ ($u > 0$) 의 최댓값을 찾기 위해 미분하면 $h'(u) = -\mu + \frac{1}{u} = 0 \implies u = \frac{1}{\mu}$ 이고, $h''(u) = -\frac{1}{u^2} < 0$ 이므로 $u = 1/\mu$ 에서 유일한 최댓값을 가집니다. 대입하면 $h(1/\mu) = \mu - 1 - \log\mu$ 가 되며, 이를 $m$ 번 더하면 $m(\mu - 1 - \log\mu)$ 상계가 얻어집니다.

    다음으로 $\mu = 1 + \frac{1}{\sqrt{m}}$ 을 대입해 총 반복 횟수 $N$ 을 묶습니다. 먼저 $u \ge 0$ 일 때 성립하는 부등식 $u - \log(1 + u) \le \frac{u^2}{2}$ ($g(u) = \frac{u^2}{2} - u + \log(1+u)$ 의 도함수가 $\frac{u^2}{1+u} \ge 0$ 이기 때문)에 $u = \frac{1}{\sqrt{m}}$ 을 넣습니다.

    $$
    \mu - 1 - \log\mu = \frac{1}{\sqrt{m}} - \log\left(1 + \frac{1}{\sqrt{m}}\right) \le \frac{1}{2}\left(\frac{1}{\sqrt{m}}\right)^2 = \frac{1}{2m}
    $$

    따라서 $m(\mu - 1 - \log\mu) \le \frac{1}{2}$ 로, 중심화 1회당 안쪽 반복 상계가 $m$ 과 무관한 상수 $\frac{1}{2\gamma} + c$ 가 됩니다. 또한 $\log(1+u)$ 는 오목 함수이므로 $u \in [0, 1]$ 에서 원점 $(0, 0)$ 과 $(1, \log 2)$ 를 잇는 직선 위쪽에 있어 $\log(1+u) \ge (\log 2) u$ 가 성립합니다. $m \ge 1$ 이므로 $u = \frac{1}{\sqrt{m}} \in (0, 1]$ 를 넣으면 다음을 얻습니다.

    $$
    \log \mu = \log\left(1 + \frac{1}{\sqrt{m}}\right) \ge \frac{\log 2}{\sqrt{m}}
    $$

    이 두 부등식을 본문의 총 반복 횟수 공식에 대입하고 밑 변환 $\frac{\log X}{\log 2} = \log_2 X$ 를 적용하면, 총 뉴턴 반복 횟수가 $O\big(\sqrt{m}\log\frac{m}{t^{(0)}\epsilon}\big)$ 임이 증명됩니다.

    한 줄 직관: **$\mu$ 를 상수로 키우면 한 번에 멀리 가느라 매번 $O(m)$ 번의 뉴턴 보정이 필요하지만, $\mu = 1 + 1/\sqrt{m}$ 로 발걸음을 보수적으로 쪼개면 안쪽 반복을 상수 회로 묶어 전체 비용을 $O(m)$ 에서 $O(\sqrt{m})$ 으로 낮출 수 있습니다.**

    - **관련 기초 문서**: [9. 제약 없는 최소화](09-unconstrained.md), [실해석학 기초](../real-analysis/index.md)

다만 이 한계는 매우 보수적입니다. 교재의 예($m = 100$, $\gamma = 1/375$, 간극 감소 $10^5$ 배)에서 상한의 최솟값은 약 8000회입니다.
실제로는 $\mu$ 를 2~100으로 크게 잡아도 수십 회면 충분합니다. 위의 무작위 LP 실험이 그 예입니다.

## 7. 일반화 부등식: SOCP와 SDP

### 일반화 로그

부등식이 원뿔 $K$ 에 대한 일반화 부등식 $f_i(x) \preceq_{K_i} 0$ 이면 $\log$ 대신 **일반화 로그** $\psi$ 를 씁니다.
$\psi$ 는 $\operatorname{int} K$ 에서 정의되는 오목 함수이고, $s > 0$ 에서 $\psi(sy) = \psi(y) + \theta \log s$ 를 만족합니다. $\theta$ 를 $\psi$ 의 **차수**라고 합니다.

| 원뿔 | 일반화 로그 $\psi(y)$ | 차수 $\theta$ |
| --- | --- | --- |
| 음이 아닌 오르탄트 $\mathbf{R}_+^n$ | $\sum_i \log y_i$ | $n$ |
| 2차 원뿔 $\{(u, s) \mid \lVert u \rVert_2 \le s\} \subset \mathbf{R}^{n+1}$ | $\log(s^2 - \lVert u \rVert_2^2)$ | $2$ |
| 양의 준정부호 원뿔 $\mathbf{S}_+^p$ | $\log \det Y$ | $p$ |

### 같은 결과, θ 로 바뀐 간극

log barrier는 $\phi(x) = -\sum_i \psi_i(-f_i(x))$ 입니다. 스칼라 경우와 같은 논리로 central path의 점에서 쌍대 가능점을 만들 수 있고,
쌍대 간극이 $m/t$ 대신 다음이 됩니다.

$$
\frac{1}{t} \sum_{i=1}^m \theta_i
$$

barrier method, Phase I, 복잡도 분석이 모두 $m$ 을 $\sum_i \theta_i$ 로 바꾸어 그대로 성립합니다.
SOCP는 제약마다 $\theta_i = 2$ 이므로 원뿔의 차원과 무관하게 간극이 $2m/t$ 입니다.
SDP는 $p \times p$ 행렬 부등식 하나가 $\theta = p$ 입니다.

## 8. 원시-쌍대 내부점법

### barrier method과의 차이

barrier method는 바깥 반복과 안쪽 반복을 나누고, 원시 변수만 뉴턴법으로 갱신합니다. 원시-쌍대 내부점법은 3절의 수정 KKT 조건을
$(x, \lambda, \nu)$ 에 대한 방정식으로 보고 뉴턴법을 직접 씁니다. 잔차는 다음과 같습니다.

$$
r_t(x, \lambda, \nu) =
\begin{bmatrix}
\nabla f_0(x) + Df(x)^\top \lambda + A^\top \nu \\
-\operatorname{diag}(\lambda) f(x) - (1/t) \mathbf{1} \\
Ax - b
\end{bmatrix}
=
\begin{bmatrix} r_{\text{dual}} \\ r_{\text{cent}} \\ r_{\text{pri}} \end{bmatrix}
$$

$f(x) = (f_1(x), \dots, f_m(x))$ 이고, $Df(x)$ 는 그 야코비안입니다. 세 성분은 각각 **쌍대 잔차**, **중심 잔차**, **원시 잔차**입니다.
$r_t = 0$ 의 해는 정확히 $(x^\star(t), \lambda^\star(t), \nu^\star(t))$ 입니다.

### 대리 쌍대 간극

반복점은 central path 위에 있지 않으므로 $m/t$ 를 쌍대 간극으로 쓸 수 없습니다. 대신 **대리 쌍대 간극**(surrogate duality gap)을 씁니다.

$$
\hat{\eta}(x, \lambda) = -f(x)^\top \lambda
$$

$x$ 가 원시 가능점이고 $(\lambda, \nu)$ 가 쌍대 가능점이면 $\hat{\eta}$ 는 실제 쌍대 간극과 같습니다.

??? note "수식 배경과 전개: 원시-쌍대 잔차 $r_t$ 의 구조와 대리 쌍대 간극 $\hat{\eta}$ 의 의미"

    **기호와 배경**

    원시-쌍대 내부점법에서는 반복점이 central path 위에 놓이지 않으므로 쌍대 간극 $m/t$ 를 그대로 쓸 수 없습니다. 대신 현재의 원시 변수 $x$ 와 쌍대 변수 $\lambda$ 로 계산하는 대리 쌍대 간극 $\hat{\eta}$ 를 측정해 $t$ 를 매 반복 동적으로 갱신합니다.

    - $Df(x) \in \mathbf{R}^{m \times n}$ (야코비안 행렬): $m$ 개의 부등식 제약 $f_1, \dots, f_m$ 각각의 그래디언트 $\nabla f_i(x)^\top$ 를 행으로 쌓은 행렬입니다. 따라서 $Df(x)^\top \lambda = \sum_{i=1}^m \lambda_i \nabla f_i(x)$ 가 됩니다.
    - $\operatorname{diag}(\lambda)$: 벡터 $\lambda = (\lambda_1, \dots, \lambda_m)$ 의 성분을 대각선에 배치하고 나머지를 $0$ 으로 채운 $m \times m$ 대각 행렬입니다. 따라서 $\operatorname{diag}(\lambda) f(x)$ 의 $i$ 번째 성분은 $\lambda_i f_i(x)$ 입니다.
    - $\mathbf{1}$: 모든 원소가 $1$ 인 길이 $m$ 의 벡터입니다.
    - $\hat{\eta}(x, \lambda) = -f(x)^\top \lambda = -\sum_{i=1}^m \lambda_i f_i(x)$ (대리 쌍대 간극): 부등식 제약의 상보성 오차 $-\lambda_i f_i(x)$ 를 모두 합한 스칼라 값입니다.

    **단계별 전개**

    먼저 잔차 벡터 $r_t(x, \lambda, \nu) = 0$ 을 성분별로 풀어 적으면 3절의 수정 KKT 조건과 완전히 같아짐을 확인합니다.

    $$
    r_{\text{dual}} = \nabla f_0(x) + \sum_{i=1}^m \lambda_i \nabla f_i(x) + A^\top \nu = 0, \qquad (r_{\text{cent}})_i = -\lambda_i f_i(x) - \frac{1}{t} = 0, \qquad r_{\text{pri}} = Ax - b = 0
    $$

    알고리즘은 모든 반복에서 엄격한 부호 조건 $f(x) \prec 0$ 과 $\lambda \succ 0$ 을 유지하므로 각 항 $-\lambda_i f_i(x)$ 는 양수이며, 그 합인 대리 쌍대 간극 $\hat{\eta}$ 도 항상 양수입니다.

    $$
    \hat{\eta}(x, \lambda) = -f(x)^\top \lambda = \sum_{i=1}^m \big(-\lambda_i f_i(x)\big)
    $$

    만약 현재 점이 central path 위의 점 $(x^\star(t), \lambda^\star(t), \nu^\star(t))$ 이라면 $-\lambda_i f_i(x) = \frac{1}{t}$ 이므로 $\hat{\eta} = \sum_{i=1}^m \frac{1}{t} = \frac{m}{t}$ 이 됩니다. 알고리즘 2단계에서 $t := \mu m / \hat{\eta}$ 로 설정하는 것은 현재 평균 간극 $\hat{\eta}/m$ 보다 목표 간극 $1/t$ 를 $\mu$ 배 줄여서 다음 뉴턴 방향을 구하겠다는 뜻입니다.

    마지막으로 $r_{\text{pri}} = 0$ (원시 가능점: $Ax = b$, $f(x) \preceq 0$) 이고 $r_{\text{dual}} = 0$, $\lambda \succeq 0$ (쌍대 가능점)인 경우를 봅시다. 라그랑지안 $L(z, \lambda, \nu) = f_0(z) + \lambda^\top f(z) + \nu^\top(Az - b)$ 는 $z$ 에 대해 볼록이고 $\nabla_z L(x, \lambda, \nu) = r_{\text{dual}} = 0$ 이므로 $z = x$ 에서 최솟값을 가집니다. 따라서 쌍대 함수값 $g(\lambda, \nu)$ 와 실제 쌍대 간극 $f_0(x) - g(\lambda, \nu)$ 를 계산하면 다음과 같습니다.

    $$
    g(\lambda, \nu) = L(x, \lambda, \nu) = f_0(x) + \lambda^\top f(x) + \nu^\top(0) \implies f_0(x) - g(\lambda, \nu) = -f(x)^\top \lambda = \hat{\eta}(x, \lambda)
    $$

    한 줄 직관: **대리 쌍대 간극 $\hat{\eta} = -f(x)^\top \lambda$ 는 부등식 제약들의 상보성 오차를 모두 더한 값으로, 원시·쌍대 등식 오차가 사라지면 곧바로 정확한 쌍대 간극이 됩니다.**

    - **관련 기초 문서**: [5. 쌍대성](05-duality.md), [10. 등식 제약 최소화](10-equality-constrained.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

### 알고리즘

1. $f_i(x) < 0$ 인 $x$, $\lambda \succ 0$, $\nu$, 그리고 $\mu > 1$ 을 정합니다.
2. $t := \mu m / \hat{\eta}$ 로 정합니다.
3. $r_t$ 의 뉴턴 단계 $\Delta y_{\text{pd}} = (\Delta x, \Delta \lambda, \Delta \nu)$ 를 계산합니다.
4. $\lambda \succ 0$, $f(x) \prec 0$ 을 유지하고 $\lVert r_t \rVert_2$ 가 줄어드는 보폭 $s$ 를 선 탐색으로 고릅니다.
5. $y := y + s \Delta y_{\text{pd}}$ 로 갱신합니다.
6. $\lVert r_{\text{pri}} \rVert_2 \le \epsilon_{\text{feas}}$, $\lVert r_{\text{dual}} \rVert_2 \le \epsilon_{\text{feas}}$, $\hat{\eta} \le \epsilon$ 이면 멈추고, 아니면 2단계로 돌아갑니다.

안쪽 반복과 바깥 반복의 구분이 없습니다. 매 반복 $t$ 를 대리 간극에 맞춰 다시 정하고 뉴턴 단계를 한 번만 밟습니다.
시작점이 원시·쌍대 가능할 필요도 없습니다(10장의 infeasible start 뉴턴법과 같은 원리). 실제로 barrier method보다 빠르고,
높은 정확도에서는 초선형 수렴에 가까운 거동을 보입니다. LP는 대개 20~50회 안에 풀립니다.

### 신경망 학습에 내부점법을 쓰지 않는 이유

| 이유 | 설명 |
| --- | --- |
| 반복당 비용 | 매 반복 $n \times n$ 뉴턴 시스템을 풀어야 합니다. $n = 10^9$ 이면 불가능합니다. |
| 비볼록성 | central path, 쌍대 간극, self-concordant 분석이 모두 볼록성에 의존합니다. |
| 확률적 그래디언트 | 내부점법은 정확한 그래디언트와 헤시안을 가정합니다. 미니배치 잡음은 선 탐색을 무력화합니다. |
| 필요한 정확도 | 학습은 $10^{-8}$ 정밀도가 필요 없습니다. 일반화 성능이 먼저 포화됩니다. |

그 대신 내부점법은 신경망 주변의 작은 볼록 부분 문제에서 쓰입니다. 예로 미분 가능한 최적화 층(OptNet, cvxpylayers),
모델 예측 제어, 포트폴리오 최적화, 신경망 검증의 LP·SDP 완화가 있습니다.

## 핵심 정리

| 개념 | 핵심 내용 |
| --- | --- |
| log barrier | $\phi(x) = -\sum_i \log(-f_i(x))$, 지시 함수의 매끄러운 근사 |
| central path | $x^\star(t) = \operatorname{argmin}\{t f_0 + \phi \mid Ax = b\}$, $t \to \infty$ 이면 $x^\star$ |
| 쌍대 가능점 | $\lambda_i^\star(t) = -1/(t f_i(x^\star(t)))$, 쌍대 간극 $m/t$ |
| 수정 KKT | complementary slackness $-\lambda_i f_i = 0$ 을 $-\lambda_i f_i = 1/t$ 로 완화 |
| barrier method | 중심화 후 $t := \mu t$, 바깥 반복 $\lceil \log(m/(\epsilon t^{(0)}))/\log\mu \rceil$ 회 |
| Phase I | $\min s$ s.t. $f_i(x) \le s$ 로 엄격히 가능한 점을 찾거나 불가능을 증명 |
| 복잡도 | self-concordant 가정에서 총 뉴턴 반복 $O(\sqrt{m} \log(m/(t^{(0)}\epsilon)))$ |
| 일반화 부등식 | 일반화 로그의 차수 $\theta$, 쌍대 간극 $\sum_i \theta_i / t$ |
| 원시-쌍대 내부점법 | $r_t(x, \lambda, \nu) = 0$ 에 뉴턴법, 대리 간극 $\hat{\eta} = -f(x)^\top \lambda$ |

## 다음 장

이 장이 교재 본문의 마지막 장입니다. 전체 목차는 [볼록 최적화 개요](index.md)에서 볼 수 있습니다.
