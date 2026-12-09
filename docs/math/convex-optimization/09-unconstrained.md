---
title: 제약 없는 최소화
tags:
  - math
  - optimization
  - convex-optimization
---

# 9. 제약 없는 최소화

3부(알고리즘)의 첫 장입니다. 이 장은 제약이 없는 문제 $\min f(x)$ 를 푸는 **하강법**(descent method)을 다룹니다.
경사 하강법이 조건수에 얼마나 민감한지 계산하고, 뉴턴법이 그 민감성을 어떻게 없애는지 유도합니다.
마지막으로 **self-concordant**라는 성질을 써서 뉴턴법의 반복 횟수를 문제 데이터와 무관하게 묶습니다.
10장과 11장의 알고리즘은 모두 이 장의 뉴턴법을 부품으로 씁니다.

!!! info "원문과 자료"
    - 교재: Boyd & Vandenberghe, *Convex Optimization*, 9장 Unconstrained minimization (p.457–520)
    - 슬라이드: [EE364a 강의 슬라이드 p.287–326](https://web.stanford.edu/~boyd/cvxbook/bv_cvxslides.pdf#page=287)
    - 함께 읽기: [신경망 기초 9장. 최적화 알고리즘](../../ai/d2l/09-optimization.md)은 경사 하강법과 학습률, 모멘텀을 다룹니다.
      이 장은 같은 질문을 일반 볼록 함수로 넓힙니다.

## 1. 문제와 가정

$$
\text{minimize} \quad f(x)
$$

$f : \mathbf{R}^n \to \mathbf{R}$ 은 볼록이고 두 번 연속 미분 가능하다고 가정합니다. 최적값 $p^\star = \inf_x f(x)$ 는 유한하고
최적점 $x^\star$ 가 존재한다고 둡니다. 최적 조건은 다음 방정식 하나입니다.

$$
\nabla f(x^\star) = 0
$$

이 방정식을 닫힌 형태로 풀 수 있는 경우는 이차 함수 정도뿐입니다. 대신 점열 $x^{(0)}, x^{(1)}, \dots$ 를 만들어
$f(x^{(k)}) \to p^\star$ 가 되게 하는 반복법을 씁니다.

### 강볼록성과 두 상수 m, M

수렴을 분석하려면 함수의 곡률에 하한과 상한이 있어야 합니다. 시작점의 sublevel set
$S = \{x \mid f(x) \le f(x^{(0)})\}$ 위에서 다음이 성립한다고 가정합니다.

$$
m I \preceq \nabla^2 f(x) \preceq M I, \qquad x \in S
$$

왼쪽 부등식을 **강볼록성**(strong convexity)이라고 합니다. $\kappa = M/m$ 은 헤시안의 조건수에 대한 상한이고,
sublevel set이 얼마나 길쭉한지를 나타냅니다.

### 그래디언트로 준최적성을 잴 수 있습니다

테일러 정리와 $\nabla^2 f \succeq mI$ 를 쓰면, 모든 $x, y \in S$ 에서 다음이 성립합니다.

$$
f(y) \ge f(x) + \nabla f(x)^\top (y - x) + \frac{m}{2} \lVert y - x \rVert_2^2
$$

오른쪽은 $y$ 의 볼록 이차 함수이고, $y = x - (1/m)\nabla f(x)$ 에서 최소가 됩니다. 그 최솟값을 대입하면 다음을 얻습니다.

$$
f(y) \ge f(x) - \frac{1}{2m} \lVert \nabla f(x) \rVert_2^2
\quad \Longrightarrow \quad
f(x) - p^\star \le \frac{1}{2m} \lVert \nabla f(x) \rVert_2^2
$$

??? note "수식 배경과 전개: 강볼록성으로부터 준최적성 부등식 $f(x) - p^\star \le \frac{1}{2m}\|\nabla f(x)\|_2^2$ 유도"

    **기호와 배경**

    최적점 $x^\star$ 와 최솟값 $p^\star = f(x^\star)$ 를 아직 모르는 상태에서, 현재 위치 $x$ 의 기울기(그래디언트) $\nabla f(x)$ 크기 $\|\nabla f(x)\|_2$ 만 보고 "정답과 얼마나 가까운지($f(x) - p^\star$)"를 가늠하고 싶습니다. 여기서 $mI \preceq \nabla^2 f(x)$ 는 헤시안 행렬 $\nabla^2 f(x)$ 의 곡률이 어느 방향으로 가든 최소한 $m > 0$ 이상이라는 뜻입니다($I$ 는 단위 행렬, $\preceq$ 는 행렬 간 크기 비교 기호). 즉, 함수가 최소한 기울기 계수 $m$ 인 이차 포물선만큼은 아래로 볼록하게 휘어 있다는 보장입니다.

    **단계별 전개**

    1. 2차 테일러 정리에 따르면, $x$ 와 $y$ 사이 어딘가의 한 점 $z$ 에서 곡률 행렬을 잡을 때 다음이 정확히 성립합니다.

    $$
    f(y) = f(x) + \nabla f(x)^\top (y - x) + \frac{1}{2} (y - x)^\top \nabla^2 f(z) (y - x)
    $$

    2. 강볼록성 조건 $\nabla^2 f(z) \succeq mI$ 는 임의의 벡터 $v = y - x$ 에 대해 $v^\top \nabla^2 f(z) v \ge v^\top (mI) v = m \|v\|_2^2$ 임을 뜻합니다. 이를 대입하면 모든 $y$ 에 대해 아래로 받쳐주는 이차 포물선 하한 $q(y)$ 를 얻습니다.

    $$
    f(y) \ge q(y) = f(x) + \nabla f(x)^\top (y - x) + \frac{m}{2} \|y - x\|_2^2
    $$

    3. 이 포물선 $q(y)$ 가 가장 낮아지는 점 $y^\star$ 를 찾기 위해 $y$ 에 대해 미분하고 $0$ 으로 둡니다.

    $$
    \nabla_y q(y) = \nabla f(x) + m(y - x) = 0 \quad \Longrightarrow \quad y^\star = x - \frac{1}{m}\nabla f(x)
    $$

    4. 최솟값 $q(y^\star)$ 를 계산하기 위해 $y^\star - x = -\frac{1}{m}\nabla f(x)$ 를 $q(y)$ 에 대입합니다.

    $$
    q(y^\star) = f(x) + \nabla f(x)^\top \left(-\frac{1}{m}\nabla f(x)\right) + \frac{m}{2}\left\|-\frac{1}{m}\nabla f(x)\right\|_2^2 = f(x) - \frac{1}{m}\|\nabla f(x)\|_2^2 + \frac{1}{2m}\|\nabla f(x)\|_2^2 = f(x) - \frac{1}{2m}\|\nabla f(x)\|_2^2
    $$

    5. 모든 $y$ 에 대해 $f(y) \ge q(y) \ge q(y^\star)$ 이므로, $y$ 자리에 실제 최적점 $x^\star$ (즉 $f(x^\star) = p^\star$)를 넣은 뒤 $p^\star$ 와 $-\frac{1}{2m}\|\nabla f(x)\|_2^2$ 을 서로 이항하면 $f(x) - p^\star \le \frac{1}{2m}\|\nabla f(x)\|_2^2$ 이 완성됩니다.

    함수가 최소한 $m$ 만큼 휘어 있기 때문에, 현재 위치의 경사 $\|\nabla f(x)\|_2$ 가 작다면 바닥 $p^\star$ 까지 더 이상 깊게 내려갈 여유가 없다는 뜻입니다.

    - **관련 기초 문서**: [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [3. 볼록 함수](03-convex-functions.md), [선형대수](../linear-algebra/index.md)

이 부등식은 실용적인 정지 조건을 줍니다. $\lVert \nabla f(x) \rVert_2 \le \sqrt{2m\epsilon}$ 이면 $f(x) - p^\star \le \epsilon$ 입니다.
같은 방법으로 $\lVert x - x^\star \rVert_2 \le (2/m) \lVert \nabla f(x) \rVert_2$ 도 얻습니다.
상한 $M$ 을 쓰면 반대 방향의 부등식 $f(x) - p^\star \ge \lVert \nabla f(x) \rVert_2^2 / (2M)$ 이 나옵니다.

실제로 $m$ 과 $M$ 의 값은 거의 알 수 없습니다. 이 상수들은 알고리즘의 입력이 아니라 **수렴을 설명하는 도구**입니다.

## 2. 하강법과 선 탐색

### 일반형

하강법은 다음 갱신을 반복합니다.

$$
x^{(k+1)} = x^{(k)} + t^{(k)} \Delta x^{(k)}, \qquad t^{(k)} > 0
$$

$\Delta x$ 는 **탐색 방향**, $t$ 는 **보폭**입니다. $f$ 가 볼록이면 $\nabla f(x)^\top (y - x) \ge 0$ 일 때 $f(y) \ge f(x)$ 입니다.
따라서 함숫값을 줄이려면 탐색 방향이 반드시 다음 조건을 만족해야 합니다.

$$
\nabla f(x)^\top \Delta x < 0
$$

이 조건을 만족하는 방향을 **하강 방향**이라고 합니다. 알고리즘마다 다른 것은 $\Delta x$ 를 고르는 규칙뿐입니다.

### 정확한 선 탐색과 backtracking line search

**정확한 선 탐색**(exact line search)은 반직선 위의 1차원 최소화로 보폭을 정합니다.

$$
t = \operatorname*{argmin}_{s \ge 0} f(x + s \Delta x)
$$

1차원 문제를 싸게 풀 수 있을 때만 씁니다. 실제로는 **backtracking line search**를 주로 씁니다.
두 상수 $\alpha \in (0, 0.5)$, $\beta \in (0, 1)$ 를 정하고 다음 절차를 따릅니다.

1. $t := 1$ 로 시작합니다.
2. $f(x + t\Delta x) > f(x) + \alpha t \nabla f(x)^\top \Delta x$ 이면 $t := \beta t$ 로 줄입니다.
3. 2단계의 부등식이 거짓이 되면 멈춥니다.

정지 조건의 오른쪽은 접선의 기울기를 $\alpha$ 배로 완화한 직선입니다. 즉 **선형 근사가 예측한 감소량의 $\alpha$ 배 이상**
줄어드는 보폭을 받아들입니다. $\Delta x$ 가 하강 방향이면 충분히 작은 $t$ 에서 이 조건이 반드시 성립하므로
탐색은 유한 번 안에 끝납니다. 교재는 $\alpha$ 를 0.01~0.3, $\beta$ 를 0.1~0.8 범위에서 고르라고 권합니다.

<figure markdown>
![backtracking line search](images/09-backtracking.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> backtracking line search</span>

초록 영역이 정지 조건을 만족하는 보폭(t ≤ 0.044)입니다. t = 0.03125 가 처음으로 받아들여집니다.
</figcaption>
</figure>

신경망 학습은 대개 선 탐색 없이 고정 학습률이나 스케줄을 씁니다. 이유는 두 가지입니다. 함숫값 $f(x + t\Delta x)$ 를 정확히 계산하려면
전체 데이터를 한 번 더 지나가야 합니다. 미니배치 손실은 잡음이 커서 비교 기준이 되지 못합니다.

## 3. 경사 하강법

### 알고리즘

탐색 방향으로 $\Delta x = -\nabla f(x)$ 를 씁니다. 정지 조건은 보통 $\lVert \nabla f(x) \rVert_2 \le \eta$ 입니다.

### 수렴 분석: 정확한 선 탐색

$\nabla^2 f \preceq MI$ 를 쓰면 그래디언트 방향의 함숫값에 이차 상한이 생깁니다.

$$
f(x - t\nabla f(x)) \le f(x) - t \lVert \nabla f(x) \rVert_2^2 + \frac{M t^2}{2} \lVert \nabla f(x) \rVert_2^2
$$

오른쪽은 $t = 1/M$ 에서 최소입니다. 정확한 선 탐색의 결과는 이 상한의 최솟값보다 작거나 같습니다.

$$
f(x^+) \le f(x) - \frac{1}{2M} \lVert \nabla f(x) \rVert_2^2
$$

양변에서 $p^\star$ 를 빼고, 1절의 부등식 $\lVert \nabla f(x) \rVert_2^2 \ge 2m (f(x) - p^\star)$ 를 대입합니다.

$$
f(x^+) - p^\star \le \left(1 - \frac{m}{M}\right) (f(x) - p^\star)
$$

오차가 매 반복 일정한 비율 $c = 1 - m/M$ 이하로 줄어듭니다. 이런 수렴을 **선형 수렴**이라고 합니다.
로그 척도 그래프에서 직선으로 보이기 때문입니다. 오차를 $\epsilon$ 이하로 줄이는 반복 횟수는 다음과 같습니다.

$$
k \le \frac{\log\big((f(x^{(0)}) - p^\star)/\epsilon\big)}{\log(1/c)} \approx \frac{M}{m} \log\frac{f(x^{(0)}) - p^\star}{\epsilon}
$$

마지막 근사는 $\kappa = M/m$ 이 클 때 $\log(1/c) = -\log(1 - m/M) \approx m/M$ 인 데서 나옵니다.
**반복 횟수는 조건수에 비례합니다.**

??? note "수식 배경과 전개: 경사 하강법의 선형 수렴 비율 $1 - m/M$ 과 반복 횟수 유도"

    **기호와 배경**

    경사 하강법 한 스텝 $x^+ = x - t \nabla f(x)$ 를 밟을 때 오차 $f(x) - p^\star$ 가 매번 몇 퍼센트씩 줄어드는지 계산합니다. 여기서 $M$ 은 헤시안의 곡률 상한($\nabla^2 f \preceq MI$, 함수가 아무리 가파르게 휘어도 $M$ 을 넘지 않음), $m$ 은 곡률 하한, $\kappa = M/m \ge 1$ 은 골짜기의 찌그러진 정도를 재는 **조건수(condition number)**, $\epsilon$ 은 목표 허용 오차입니다.

    **단계별 전개**

    1. $\nabla^2 f \preceq MI$ 조건을 2차 테일러 전개에 적용하면(위와 반대 방향), $y = x - t\nabla f(x)$ 에 대해 $y - x = -t\nabla f(x)$ 이므로 이차 상한 식을 얻습니다.

    $$
    f(x - t\nabla f(x)) \le f(x) - t\|\nabla f(x)\|_2^2 + \frac{M t^2}{2}\|\nabla f(x)\|_2^2
    $$

    2. 오른쪽의 $t$ 에 관한 이차식을 미분해 $0$ 이 되는 최적 보폭을 구하면 $\frac{d}{dt}\left(-t + \frac{M}{2}t^2\right) = -1 + Mt = 0 \implies t = \frac{1}{M}$ 입니다. 이를 대입하면 $f(x^+)$ 의 감소 상한을 얻습니다($-1/M + 1/(2M) = -1/(2M)$).

    $$
    f(x^+) \le f(x - \tfrac{1}{M}\nabla f(x)) \le f(x) - \frac{1}{2M}\|\nabla f(x)\|_2^2
    $$

    3. 양변에서 $p^\star$ 를 빼고, 1절에서 유도한 부등식 $\|\nabla f(x)\|_2^2 \ge 2m(f(x) - p^\star)$ 를 대입합니다(앞에 마이너스가 붙어 부등호 방향이 유지됩니다).

    $$
    f(x^+) - p^\star \le (f(x) - p^\star) - \frac{1}{2M} \cdot 2m(f(x) - p^\star) = \left(1 - \frac{m}{M}\right)(f(x) - p^\star)
    $$

    4. 매 반복마다 오차에 $c = 1 - m/M < 1$ 이 곱해지므로 $k$ 번 반복 뒤에는 $f(x^{(k)}) - p^\star \le c^k (f(x^{(0)}) - p^\star)$ 가 됩니다. 이 값이 $\epsilon$ 이하가 되려면 $c^k \le \frac{\epsilon}{f(x^{(0)}) - p^\star}$ 이어야 하고, 양변에 자연로그를 취합니다($\log c < 0$ 이므로 나눌 때 부등호 방향이 뒤집힙니다).

    $$
    k \log c \le \log\frac{\epsilon}{f(x^{(0)}) - p^\star} \quad \Longrightarrow \quad k \ge \frac{\log\big((f(x^{(0)}) - p^\star)/\epsilon\big)}{\log(1/c)}
    $$

    5. 마지막으로 테일러 근사 $\log(1 - u) = -u - \frac{u^2}{2} - \cdots$ 에서 $u = m/M$ 이 작을 때 $\log(1/c) = -\log(1 - m/M) \approx m/M$ 이므로, 분모에 $m/M$ 을 넣으면 반복 횟수가 조건수 $\kappa = M/m$ 에 정비례함을 알 수 있습니다.

    골짜기가 한쪽으로 길게 찌그러져 $M/m$ 이 커질수록, 한 번에 내디딜 수 있는 안전한 보폭($1/M$)이 좁아져 제자리걸음이 늘어난다는 뜻입니다.

    - **관련 기초 문서**: [9. 최적화 알고리즘](../../ai/d2l/09-optimization.md), [수치해석과 컴퓨터 산술](../numerical-analysis/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

### backtracking line search일 때

backtracking line search는 $t \ge \min\{1, \beta/M\}$ 인 보폭을 고릅니다. 같은 논리로 다음 비율을 얻습니다.

$$
f(x^+) - p^\star \le c\,(f(x) - p^\star), \qquad c = 1 - \min\left\{2m\alpha,\; \frac{2\beta\alpha m}{M}\right\} < 1
$$

수렴 비율은 나빠지지만, 여전히 선형 수렴이고 조건수에 비례하는 반복 횟수가 필요합니다.

### 이차 함수 예제

$f(x) = \frac{1}{2}(x_1^2 + \gamma x_2^2)$, $\gamma \ge 1$ 에 정확한 선 탐색을 쓰고 $x^{(0)} = (\gamma, 1)$ 에서 출발하면
반복점을 닫힌 형태로 구할 수 있습니다.

$$
x^{(k)} = \left(\frac{\gamma - 1}{\gamma + 1}\right)^k \left(\gamma,\; (-1)^k\right), \qquad
f(x^{(k)}) = \left(\frac{\gamma - 1}{\gamma + 1}\right)^{2k} f(x^{(0)})
$$

??? note "수식 배경과 전개: 2차원 이차 함수에서의 정확한 선 탐색 지그재그 궤적 유도"

    **기호와 배경**

    함수 $f(x_1, x_2) = \frac{1}{2}(x_1^2 + \gamma x_2^2)$ 은 $x_1$ 방향 곡률이 $1$, $x_2$ 방향 곡률이 $\gamma \ge 1$ 인 타원형 그릇입니다. 출발점 $x^{(0)} = (\gamma, 1)$ 에서 기울기 반대 방향 $-\nabla f(x)$ 로 움직이되 매번 그 직선 위에서 함숫값을 최소로 만드는 보폭 $t$ 를 고르면, 왜 점이 원점으로 곧장 가지 않고 위아래로 진동하며($(-1)^k$) 수렴하는지 직접 계산해 봅니다.

    **단계별 전개**

    1. $f(x)$ 를 각 성분으로 편미분하면 그래디언트는 $\nabla f(x) = (x_1,\; \gamma x_2)^\top$ 입니다. 따라서 보폭 $t$ 만큼 이동한 다음 점의 좌표는 다음과 같습니다.

    $$
    x^+ = x - t\nabla f(x) = \big((1 - t)x_1,\; (1 - \gamma t)x_2\big)
    $$

    2. 정확한 선 탐색은 $g(t) = f(x^+) = \frac{1}{2}(1 - t)^2 x_1^2 + \frac{\gamma}{2}(1 - \gamma t)^2 x_2^2$ 를 최소화하는 $t$ 를 찾습니다. $t$ 로 미분해 $0$ 으로 둡니다.

    $$
    g'(t) = -(1 - t)x_1^2 - \gamma^2 (1 - \gamma t)x_2^2 = 0 \quad \Longrightarrow \quad t = \frac{x_1^2 + \gamma^2 x_2^2}{x_1^2 + \gamma^3 x_2^2}
    $$

    3. 출발점 $x^{(0)} = (\gamma, 1)$ 을 대입하면 $x_1^2 = \gamma^2$, $x_2^2 = 1$ 이므로 최적 보폭은 항상 단순한 분수가 됩니다.

    $$
    t^{(0)} = \frac{\gamma^2 + \gamma^2}{\gamma^2 + \gamma^3} = \frac{2\gamma^2}{\gamma^2(1 + \gamma)} = \frac{2}{\gamma + 1}
    $$

    4. 이 보폭 $t^{(0)} = \frac{2}{\gamma + 1}$ 을 $x^+$ 공식에 대입해 두 축의 축소 배율을 계산합니다.

    $$
    1 - t^{(0)} = 1 - \frac{2}{\gamma + 1} = \frac{\gamma - 1}{\gamma + 1}, \qquad 1 - \gamma t^{(0)} = 1 - \frac{2\gamma}{\gamma + 1} = \frac{1 - \gamma}{\gamma + 1} = -\frac{\gamma - 1}{\gamma + 1}
    $$

    5. 따라서 $x^{(1)} = \frac{\gamma - 1}{\gamma + 1}(\gamma, -1)$ 가 되며, 여전히 $|x_1| = \gamma |x_2|$ 비율이 유지되므로 다음 단계의 보폭도 똑같이 $t^{(k)} = \frac{2}{\gamma + 1}$ 가 됩니다. $k$ 번 반복하면 크기는 $\left(\frac{\gamma - 1}{\gamma + 1}\right)^k$ 배 줄고 두 번째 좌표의 부호만 $(-1)^k$ 로 계속 뒤집힙니다. 함숫값 $f(x^{(k)})$ 는 좌표의 제곱에 비례하므로 감소 비율도 제곱인 $\left(\frac{\gamma - 1}{\gamma + 1}\right)^{2k}$ 가 됩니다.

    가장 가파른 경사 방향($-\nabla f$)이 타원 중심을 향하지 않고 골짜기 벽을 가로질러 비스듬히 빗나가기 때문에, 매 단계 직각으로 꺾이는 지그재그 행보가 나타납니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [9. 최적화 알고리즘](../../ai/d2l/09-optimization.md)

$m = 1$, $M = \gamma$ 이므로 조건수가 $\gamma$ 입니다. 아래 그림은 $f$ 를 $10^{-8}$ 배로 줄이는 데 필요한 반복 횟수를 측정한 결과입니다.
$\gamma = 10$ 에서 46회, $\gamma = 100$ 에서 461회, $\gamma = 1000$ 에서 4606회입니다. 조건수가 10배 커질 때 반복 횟수도 정확히 10배가 됩니다.

<figure markdown>
![조건수와 반복 횟수](images/09-condition.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 조건수와 반복 횟수</span>

측정한 반복 횟수가 예측과 일치합니다. γ 가 크면 반복 횟수가 γ 에 비례합니다.
</figcaption>
</figure>

신경망 기초 7장은 고정 학습률에서 최적 수렴 배율이 $(\kappa - 1)/(\kappa + 1)$ 임을 보였습니다.
정확한 선 탐색도 같은 배율을 넘지 못합니다. 선 탐색은 보폭만 고를 뿐 **방향**을 바꾸지 않기 때문입니다.
경사 하강법의 약점은 방향에 있고, 이 약점을 고치는 것이 다음 두 절의 주제입니다.

## 4. steepest descent method

### 노름에 따라 달라지는 "가장 가파른 방향"

1차 근사 $f(x + v) \approx f(x) + \nabla f(x)^\top v$ 에서 $\nabla f(x)^\top v$ 를 가장 작게 만드는 단위 벡터를 고릅니다.

$$
\Delta x_{\text{nsd}} = \operatorname*{argmin}\{\nabla f(x)^\top v \mid \lVert v \rVert \le 1\}
$$

이 방향을 **정규화된 steepest descent 방향**이라고 합니다. 핵심은 "단위"를 재는 노름 $\lVert \cdot \rVert$ 를 고를 수 있다는 점입니다.
노름이 바뀌면 가장 가파른 방향도 바뀝니다. 비정규화 방향은 쌍대 노름을 곱해서 $\Delta x_{\text{sd}} = \lVert \nabla f(x) \rVert_* \Delta x_{\text{nsd}}$ 로 정의합니다.

| 노름 | steepest descent 방향 | 해석 |
| --- | --- | --- |
| $\ell_2$ 노름 | $-\nabla f(x)$ | 경사 하강법 |
| 이차 노름 $\lVert z \rVert_P = (z^\top P z)^{1/2}$ | $-P^{-1} \nabla f(x)$ | 좌표 변환 $\bar{x} = P^{1/2} x$ 뒤의 경사 하강법 |
| $\ell_1$ 노름 | $-\dfrac{\partial f}{\partial x_i} e_i$, $i = \operatorname{argmax}_j \lvert \partial f / \partial x_j \rvert$ | 탐욕적 좌표 하강법 |

### 이차 노름과 전처리

이차 노름의 steepest descent method는 변수를 $\bar{x} = P^{1/2} x$ 로 바꾼 뒤 경사 하강법을 쓰는 것과 같습니다.
변환된 함수 $\bar{f}(\bar{x}) = f(P^{-1/2} \bar{x})$ 의 헤시안은 $P^{-1/2} \nabla^2 f(x) P^{-1/2}$ 입니다.
$P$ 가 $\nabla^2 f(x^\star)$ 에 가까우면 이 행렬은 $I$ 에 가깝고, 변환된 문제의 조건수는 1에 가까워집니다.
이것이 **전처리**(preconditioning)입니다. 좋은 $P$ 는 경사 하강법을 매우 빠르게 만들고, 나쁜 $P$ 는 더 느리게 만듭니다.

Adam이나 AdaGrad는 $P$ 를 그래디언트 제곱의 이동 평균으로 만든 **대각 행렬**로 근사하는 셈입니다.
대각 전처리는 축 방향으로 정렬된 비대칭만 고칠 수 있고, 회전된 골짜기에는 효과가 작습니다.
Shampoo나 K-FAC 같은 방법은 $P$ 를 블록 Kronecker 곱으로 근사해 비대각 구조를 일부 반영합니다.
자세한 비교는 [신경망 기초 9장. 최적화 알고리즘](../../ai/d2l/09-optimization.md)를 참고하십시오.

## 5. 뉴턴법

### 뉴턴 단계

$$
\Delta x_{\text{nt}} = -\nabla^2 f(x)^{-1} \nabla f(x)
$$

$\nabla^2 f(x) \succ 0$ 이면 $\nabla f(x)^\top \Delta x_{\text{nt}} = -\nabla f(x)^\top \nabla^2 f(x)^{-1} \nabla f(x) < 0$ 이므로 하강 방향입니다.
뉴턴 단계는 세 가지로 해석할 수 있고, 세 해석이 모두 같은 식을 줍니다.

1. **2차 근사의 최소점**: $\hat{f}(x + v) = f(x) + \nabla f(x)^\top v + \frac{1}{2} v^\top \nabla^2 f(x) v$ 를 $v$ 에 대해 최소화하면 $v = \Delta x_{\text{nt}}$ 입니다.
2. **헤시안 노름의 steepest descent**: 4절에서 $P = \nabla^2 f(x)$ 로 두면 $-P^{-1}\nabla f(x)$ 가 뉴턴 단계입니다. 매 반복 현재 위치에서 가장 좋은 전처리를 고르는 셈입니다.
3. **최적 조건의 선형화**: $\nabla f(x + v) \approx \nabla f(x) + \nabla^2 f(x) v = 0$ 을 풀면 $v = \Delta x_{\text{nt}}$ 입니다.

### Newton decrement

$$
\lambda(x) = \left(\nabla f(x)^\top \nabla^2 f(x)^{-1} \nabla f(x)\right)^{1/2} = \left(\Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}}\right)^{1/2}
$$

이 값을 **Newton decrement**라고 합니다. 2차 근사의 최솟값과 현재 함숫값의 차가 정확히 $\lambda(x)^2/2$ 입니다.

$$
f(x) - \inf_v \hat{f}(x + v) = \frac{1}{2} \lambda(x)^2
$$

따라서 $\lambda(x)^2 / 2$ 는 $f(x) - p^\star$ 의 추정값입니다. 정지 조건은 $\lambda(x)^2/2 \le \epsilon$ 으로 씁니다.
선 탐색에 필요한 방향 미분도 $\nabla f(x)^\top \Delta x_{\text{nt}} = -\lambda(x)^2$ 로 바로 구할 수 있습니다.

??? note "수식 배경과 전개: 뉴턴 단계 $\Delta x_{\text{nt}}$ 와 Newton decrement $\lambda(x)$ 의 2차 근사 유도"

    **기호와 배경**

    경사 하강법이 현재 위치에서 직선(1차 근사)만 보고 걷는다면, **뉴턴법**은 현재 위치 $x$ 에서 함수를 이차 다항식 그릇 $\hat{f}(x + v)$ 로 본뜬 뒤 그 그릇의 바닥까지 단숨에 점프합니다. 여기서 $\nabla^2 f(x)$ 는 헤시안(곡률) 행렬, $\nabla^2 f(x)^{-1}$ 은 그 역행렬, $\Delta x_{\text{nt}}$ 는 뉴턴 점프 벡터, $\lambda(x)$ 는 **Newton decrement**(헤시안으로 잰 기울기 크기)입니다. 이 두 식이 2차 근사의 최소점 및 감소량과 어떻게 정확히 맞물리는지 확인합니다.

    **단계별 전개**

    1. $x$ 주변의 2차 테일러 근사 함수 $\hat{f}(x + v) = f(x) + \nabla f(x)^\top v + \frac{1}{2} v^\top \nabla^2 f(x) v$ 를 이동 벡터 $v$ 에 대해 미분하고 $0$ 으로 둡니다($\nabla^2 f(x)$ 가 대칭이므로 $\nabla_v (\frac{1}{2} v^\top H v) = H v$ 입니다).

    $$
    \nabla_v \hat{f}(x + v) = \nabla f(x) + \nabla^2 f(x) v = 0 \quad \Longrightarrow \quad v^\star = -\nabla^2 f(x)^{-1} \nabla f(x) = \Delta x_{\text{nt}}
    $$

    2. 역으로 양변에 $\nabla^2 f(x)$ 를 곱하면 $\nabla f(x) = -\nabla^2 f(x) \Delta x_{\text{nt}}$ 라는 관계가 성립합니다. 이를 내적 $\nabla f(x)^\top \Delta x_{\text{nt}}$ 에 대입하면 Newton decrement의 두 가지 표현이 같음이 보입니다.

    $$
    \nabla f(x)^\top \Delta x_{\text{nt}} = -\nabla f(x)^\top \nabla^2 f(x)^{-1} \nabla f(x) = -\Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} = -\lambda(x)^2
    $$

    3. 이제 최적 점프 $v^\star = \Delta x_{\text{nt}}$ 를 2차 근사식 $\hat{f}(x + v)$ 에 대입해 그릇 바닥에서 함숫값이 얼마나 내려가는지 계산합니다.

    $$
    \inf_v \hat{f}(x + v) = f(x) + \nabla f(x)^\top \Delta x_{\text{nt}} + \frac{1}{2} \Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} = f(x) - \lambda(x)^2 + \frac{1}{2}\lambda(x)^2 = f(x) - \frac{1}{2}\lambda(x)^2
    $$

    4. 이항하면 $f(x) - \inf_v \hat{f}(x + v) = \frac{1}{2}\lambda(x)^2$ 가 되어, $\lambda(x)^2 / 2$ 가 곧 "현재 그릇을 기준으로 바닥까지 남은 높이 추정값"임이 드러납니다.

    뉴턴법은 현재 곡률에 맞춰 좌표를 알아서 펴준 뒤 바닥까지 점프하므로, $\lambda(x)^2 / 2$ 만 보면 지금 멈춰도 될지 바로 알 수 있습니다.

    - **관련 기초 문서**: [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [선형대수](../linear-algebra/index.md), [수치해석과 컴퓨터 산술](../numerical-analysis/index.md)

### 아핀 불변성

정칙 행렬 $T$ 로 변수를 $x = Ty$ 로 바꾸고 $\bar{f}(y) = f(Ty)$ 를 정의합니다. 연쇄 법칙으로 다음을 얻습니다.

$$
\nabla \bar{f}(y) = T^\top \nabla f(x), \qquad \nabla^2 \bar{f}(y) = T^\top \nabla^2 f(x) T
\quad \Longrightarrow \quad
\Delta y_{\text{nt}} = T^{-1} \Delta x_{\text{nt}}
$$

$y$ 공간의 뉴턴 단계는 $x$ 공간의 뉴턴 단계를 그대로 옮긴 결과입니다. Newton decrement도 같습니다.
**뉴턴법은 좌표를 어떻게 잡든 같은 반복점을 만듭니다.** 따라서 조건수의 영향을 받지 않습니다.
경사 하강법은 그렇지 않습니다. $\Delta y_{\text{gd}} = -T^\top \nabla f(x)$ 이므로 좌표 변환이 방향을 바꿉니다.

??? note "수식 배경과 전개: 뉴턴법의 아핀 불변성과 경사 하강법의 좌표 의존성 비교"

    **기호와 배경**

    변수의 단위나 축의 스케일을 바꾸는 선형 좌표 변환 $x = Ty$ 를 생각합니다. 여기서 $T$ 는 역행렬 $T^{-1}$ 이 존재하는 정칙 행렬(가역 행렬)이고, $T^\top$ 은 전치 행렬, $\bar{f}(y) = f(Ty)$ 는 새 좌표계 $y$ 에서 본 함수입니다. 왜 경사 하강법은 축의 단위만 바꿔도 이동 경로가 망가지는 반면 뉴턴법은 완전히 똑같은 궤적을 밟는지(아핀 불변성) 행렬 역연산으로 증명합니다.

    **단계별 전개**

    1. 다변수 연쇄 법칙(chain rule)에 의해 $\bar{f}(y) = f(Ty)$ 의 1차 미분(그래디언트)과 2차 미분(헤시안)은 다음과 같이 변환됩니다.

    $$
    \nabla \bar{f}(y) = T^\top \nabla f(x), \qquad \nabla^2 \bar{f}(y) = T^\top \nabla^2 f(x) T
    $$

    2. 새 좌표 $y$ 에서 뉴턴 단계 $\Delta y_{\text{nt}} = -\nabla^2 \bar{f}(y)^{-1} \nabla \bar{f}(y)$ 를 계산합니다. 세 행렬 곱의 역행렬 공식 $(ABC)^{-1} = C^{-1} B^{-1} A^{-1}$ 을 적용합니다(순서가 거꾸로 뒤집힙니다).

    $$
    \big(T^\top \nabla^2 f(x) T\big)^{-1} = T^{-1} \nabla^2 f(x)^{-1} (T^\top)^{-1}
    $$

    3. 이를 $\nabla \bar{f}(y) = T^\top \nabla f(x)$ 와 곱하면 가운데의 $(T^\top)^{-1} T^\top$ 이 단위 행렬 $I$ 가 되어 서로 지워집니다.

    $$
    \Delta y_{\text{nt}} = -T^{-1} \nabla^2 f(x)^{-1} (T^\top)^{-1} T^\top \nabla f(x) = -T^{-1} \nabla^2 f(x)^{-1} \nabla f(x) = T^{-1} \Delta x_{\text{nt}}
    $$

    4. 따라서 새 좌표에서 갱신한 점 $y^+ = y + t \Delta y_{\text{nt}}$ 를 원래 좌표로 되돌리면 $T y^+ = T y + t T(T^{-1}\Delta x_{\text{nt}}) = x + t \Delta x_{\text{nt}} = x^+$ 가 되어 정확히 같은 위치에 떨어집니다. 반면 경사 하강법은 $T \Delta y_{\text{gd}} = -T T^\top \nabla f(x)$ 이므로 $T T^\top$ 만큼 방향이 찌그러집니다.

    뉴턴법 내부의 역행렬 $\nabla^2 f^{-1}$ 이 좌표 변환 행렬 $T$ 를 자동으로 상쇄해 주기 때문에, 단위를 미터에서 킬로미터로 바꾸어도 똑같은 점을 찍습니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

### 알고리즘

1. 뉴턴 단계 $\Delta x_{\text{nt}}$ 와 감소량 $\lambda(x)^2$ 를 계산합니다.
2. $\lambda(x)^2 / 2 \le \epsilon$ 이면 멈춥니다.
3. backtracking line search로 $t$ 를 고릅니다.
4. $x := x + t \Delta x_{\text{nt}}$ 로 갱신하고 1단계로 돌아갑니다.

## 6. 뉴턴법의 수렴: 두 단계

### 가정

강볼록성($mI \preceq \nabla^2 f \preceq MI$)에 더해 헤시안이 Lipschitz 연속이라고 가정합니다.

$$
\lVert \nabla^2 f(x) - \nabla^2 f(y) \rVert_2 \le L \lVert x - y \rVert_2
$$

$L$ 은 $f$ 가 이차 함수에서 얼마나 벗어나는지를 잽니다. 이차 함수는 $L = 0$ 이고, 이때 뉴턴법은 한 번에 끝납니다.

### 결과

상수 $\eta \in (0, m^2/L]$ 와 $\gamma > 0$ 가 존재해서 각 반복은 다음 두 경우 중 하나입니다.

| 단계 | 조건 | 일어나는 일 |
| --- | --- | --- |
| 감쇠 뉴턴 단계 | $\lVert \nabla f(x) \rVert_2 \ge \eta$ | $f(x^+) - f(x) \le -\gamma$, 보폭 $t < 1$ 일 수 있음 |
| 이차 수렴 단계 | $\lVert \nabla f(x) \rVert_2 < \eta$ | 항상 $t = 1$, $\dfrac{L}{2m^2} \lVert \nabla f(x^+) \rVert_2 \le \left(\dfrac{L}{2m^2} \lVert \nabla f(x) \rVert_2\right)^2$ |

교재의 상수는 $\gamma = \alpha\beta\eta^2 m / M^2$, $\eta = \min\{1, 3(1 - 2\alpha)\} m^2 / L$ 입니다.

**감쇠 단계의 유도 요약.** $\nabla^2 f \preceq MI$ 와 $\lambda(x)^2 \ge m \lVert \Delta x_{\text{nt}} \rVert_2^2$ 를 쓰면 다음 상한을 얻습니다.

$$
f(x + t\Delta x_{\text{nt}}) \le f(x) - t\lambda(x)^2 + \frac{M}{2m} t^2 \lambda(x)^2
$$

$\hat{t} = m/M$ 은 선 탐색의 정지 조건을 만족하므로 backtracking 결과는 $t \ge \beta m / M$ 입니다. 따라서 감소량은
$\alpha t \lambda(x)^2 \ge \alpha\beta (m/M) \lambda(x)^2$ 이상입니다. 여기에 $\lambda(x)^2 \ge \lVert \nabla f(x) \rVert_2^2 / M \ge \eta^2/M$ 를 쓰면 $\gamma$ 가 나옵니다.

**이차 수렴 단계의 의미.** 한 번 $\lVert \nabla f \rVert_2 < \eta$ 가 되면 이후 모든 반복이 이 단계에 머뭅니다.
위 부등식을 반복 적용하면 $l \ge k$ 에서 다음이 성립합니다.

$$
f(x^{(l)}) - p^\star \le \frac{2m^3}{L^2} \left(\frac{1}{2}\right)^{2^{l - k + 1}}
$$

지수에 지수가 붙어 있습니다. **맞는 자릿수가 반복마다 대략 두 배**가 됩니다.

??? note "수식 배경과 전개: 감쇠 뉴턴 단계의 상한과 이차 수렴의 자릿수 두 배 의미"

    **기호와 배경**

    뉴턴법이 최적점 근처에 들어가기 전(감쇠 단계)에는 왜 매번 최소 $\gamma$ 이상씩 확실히 내려가는지, 그리고 일단 근처에 들어간 뒤(이차 수렴 단계)에는 왜 오차 상한에 이중 지수 $2^{l-k+1}$ 이 붙어 "자릿수 두 배" 속도가 나오는지 살펴봅니다. 여기서 $m, M$ 은 각각 곡률 하한과 상한, $\alpha \in (0, 0.5)$ 와 $\beta \in (0, 1)$ 은 backtracking line search의 보수성 상수입니다.

    **단계별 전개**

    1. 감쇠 단계의 상한 유도를 위해 먼저 강볼록성 $\lambda(x)^2 = \Delta x_{\text{nt}}^\top \nabla^2 f(x) \Delta x_{\text{nt}} \ge m \|\Delta x_{\text{nt}}\|_2^2$ 에서 $\|\Delta x_{\text{nt}}\|_2^2 \le \frac{\lambda(x)^2}{m}$ 을 얻습니다.

    2. 이제 $\nabla^2 f \preceq MI$ 로 얻은 2차 테일러 상한에 이동 벡터 $t \Delta x_{\text{nt}}$ 와 앞서 구한 $\nabla f(x)^\top \Delta x_{\text{nt}} = -\lambda(x)^2$ 을 차례로 대입합니다.

    $$
    f(x + t\Delta x_{\text{nt}}) \le f(x) + t\nabla f(x)^\top \Delta x_{\text{nt}} + \frac{M t^2}{2}\|\Delta x_{\text{nt}}\|_2^2 \le f(x) - t\lambda(x)^2 + \frac{M}{2m} t^2 \lambda(x)^2
    $$

    3. 보폭 후보 $\hat{t} = \frac{m}{M}$ 을 대입하면 우변은 $f(x) - \hat{t}\lambda(x)^2 + \frac{1}{2}\hat{t}\lambda(x)^2 = f(x) - \frac{1}{2}\hat{t}\lambda(x)^2$ 가 됩니다. $\alpha < 0.5$ 이므로 $-\frac{1}{2}\hat{t}\lambda(x)^2 \le -\alpha \hat{t}\lambda(x)^2$ 가 성립해 backtracking 종료 조건을 통과합니다. 따라서 선택되는 보폭 $t$ 는 최소 $\beta \hat{t} = \beta m / M$ 이상이고, 감소량은 $\alpha t \lambda(x)^2 \ge \alpha\beta \frac{m}{M} \lambda(x)^2$ 가 됩니다.

    4. 마지막으로 이차 수렴 상한 $f(x^{(l)}) - p^\star \le \frac{2m^3}{L^2} \left(\frac{1}{2}\right)^{2^{l - k + 1}}$ 에서 상용로그($\log_{10}$)를 취하면 유효숫자 자릿수가 보입니다.

    $$
    -\log_{10}\big(f(x^{(l)}) - p^\star\big) \ge \text{상수} + 2^{l - k + 1} \log_{10} 2 \approx \text{상수} + 0.301 \times 2^{l - k + 1}
    $$

    5. 반복 횟수 $l$ 이 $1$ 증가할 때마다 $2^{l-k+1}$ 에 $2$ 가 곱해지므로, 소수점 아래 맞는 자릿수가 $3$ 자리 $\to 6$ 자리 $\to 12$ 자리처럼 매 반복 대략 두 배씩 불어납니다.

    멀리 있을 때는 안전한 보폭 축소 덕분에 일정량씩 착실히 내려오고, 목표 근처에 들어서면 오차가 스스로 제곱으로 쪼그라드는 이중 구조 덕분에 전체 반복이 순식간에 끝납니다.

    - **관련 기초 문서**: [수치해석과 컴퓨터 산술](../numerical-analysis/index.md), [3. 볼록 함수](03-convex-functions.md)

### 전체 반복 횟수

감쇠 단계는 매번 $f$ 를 $\gamma$ 이상 줄이므로 $(f(x^{(0)}) - p^\star)/\gamma$ 회를 넘을 수 없습니다. 둘을 더합니다.

$$
\frac{f(x^{(0)}) - p^\star}{\gamma} + \log_2 \log_2 \frac{\epsilon_0}{\epsilon}, \qquad \epsilon_0 = \frac{2m^3}{L^2}
$$

두 번째 항은 $\epsilon$ 에 대해 매우 느리게 자랍니다. 6회면 $\epsilon \approx 5 \cdot 10^{-20} \epsilon_0$ 에 도달하므로,
실용적으로는 상수 5~6으로 봐도 됩니다.

### 예제: 경사 하강법과 뉴턴법 비교

교재의 2변수 예제 $f(x) = e^{x_1 + 3x_2 - 0.1} + e^{x_1 - 3x_2 - 0.1} + e^{-x_1 - 0.1}$ 을 두 방법으로 풉니다.
최적점은 $x^\star = (-\tfrac{1}{2}\log 2, 0)$, $p^\star = 2\sqrt{2}\, e^{-0.1} \approx 2.559$ 입니다.
두 방법 모두 $(-1, 1)$ 에서 출발하고 backtracking line search($\alpha = 0.1$, $\beta = 0.7$)을 씁니다.

| 반복 $k$ | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 뉴턴법 $f - p^\star$ | $6.6$ | $1.2$ | $1.6 \times 10^{-1}$ | $4.8 \times 10^{-3}$ | $5.6 \times 10^{-6}$ | $7.9 \times 10^{-12}$ |

뉴턴법은 3회째부터 지수가 두 배씩 커집니다($10^{-3} \to 10^{-6} \to 10^{-12}$). 경사 하강법은 10회째에 $2.9 \times 10^{-3}$,
20회째에 $2.2 \times 10^{-7}$ 로, 10회마다 일정한 자릿수만큼 줄어듭니다.

<figure markdown>
![경사 하강법과 뉴턴법](images/09-gd-vs-newton.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 경사 하강법과 뉴턴법</span>

경사 하강법은 지그재그로 선형 수렴하고, 뉴턴법은 최적점으로 바로 가며 이차 수렴합니다.
</figcaption>
</figure>

## 7. self-concordant 함수

### 고전적 분석의 문제

6절의 한계는 $m$, $M$, $L$ 에 의존합니다. 그런데 뉴턴법 자체는 아핀 불변인데, 이 상수들은 좌표를 바꾸면 값이 바뀝니다.
알고리즘의 성질과 분석의 성질이 맞지 않습니다. 또 세 상수는 실제 문제에서 거의 알 수 없으므로 한계를 계산할 수 없습니다.

### 정의

$f : \mathbf{R} \to \mathbf{R}$ 이 모든 정의역에서 다음을 만족하면 **self-concordant**라고 합니다.

$$
\lvert f'''(x) \rvert \le 2 f''(x)^{3/2}
$$

$\mathbf{R}^n$ 위의 함수는 모든 직선으로 제한한 1변수 함수가 self-concordant이면 self-concordant라고 합니다.
이 조건은 3차 도함수(헤시안의 변화율)를 헤시안 자신으로 잽니다. 따라서 아핀 변환에 대해 불변입니다.

| 함수 | self-concordant 여부 |
| --- | --- |
| 선형 함수, 볼록 이차 함수 | 예($f''' = 0$) |
| $-\log x$ | 예($f'' = 1/x^2$, $f''' = -2/x^3$ 이라 등호 성립) |
| $-\sum_i \log(b_i - a_i^\top x)$ | 예(self-concordant 함수의 합과 아핀 합성) |
| $-\log\det X$ ($X \succ 0$) | 예 |
| $e^x$ | 아니오 |

11장의 log barrier 함수가 모두 이 표에 있습니다. self-concordant는 내부점법의 복잡도 분석을 가능하게 하는 성질입니다.

### 준최적성 한계와 반복 횟수

self-concordant 함수에서 $\lambda(x) \le 0.68$ 이면 다음이 성립합니다.

$$
f(x) - p^\star \le \lambda(x)^2
$$

2차 근사의 추정값 $\lambda^2/2$ 를 두 배 하면 증명 가능한 상한이 됩니다. 반복은 다시 두 단계로 나뉩니다.
$\eta \in (0, 1/4]$ 에 대해 $\lambda(x) > \eta$ 이면 $f$ 가 $\gamma = \alpha\beta\eta^2/(1 + \eta)$ 이상 줍니다.
$\lambda(x) \le \eta$ 이면 $t = 1$ 이고 $2\lambda(x^+) \le (2\lambda(x))^2$ 입니다. 결과는 다음과 같습니다.

$$
\frac{20 - 8\alpha}{\alpha\beta(1 - 2\alpha)^2} \big(f(x^{(0)}) - p^\star\big) + \log_2 \log_2 \frac{1}{\epsilon}
$$

이 한계에는 $m$, $M$, $L$ 이 없습니다. **초기 준최적성과 선 탐색 상수만으로** 반복 횟수가 정해집니다.
$\alpha = 0.1$, $\beta = 0.8$ 이면 첫 항의 계수는 $375$ 입니다. 이 값은 보수적이고, 실제 반복 횟수는 이보다 훨씬 적습니다.

## 8. 구현: 뉴턴 시스템 풀기

뉴턴법의 비용은 대부분 선형 방정식 $H \Delta x = -g$ ($H = \nabla^2 f(x)$, $g = \nabla f(x)$)를 푸는 데 듭니다.
$H$ 가 대칭 양의 정부호이므로 **촐레스키 분해** $H = LL^\top$ 를 씁니다.

| 헤시안 구조 | 비용 | 방법 |
| --- | --- | --- |
| 밀집 | $(1/3) n^3$ flops | 밀집 촐레스키 분해 |
| 띠 행렬(폭 $k$) | $n k^2$ flops | 띠 촐레스키 분해 |
| 희소 | 희소 패턴에 따라 다름 | 채움을 줄이는 순서로 희소 촐레스키 분해 |
| 대각 + 저랭크 $D + A^\top A$ | $p \ll n$ 이면 $O(np^2)$ | block elimination 또는 행렬 역 보조정리 |

예를 들어 $f(x) = \sum_{i=1}^n \psi_i(x_i) + \psi_0(Ax + b)$, $A \in \mathbf{R}^{p \times n}$ 이면 헤시안이 $D + A^\top H_0 A$ 꼴입니다.
보조 변수를 도입해 블록 시스템으로 풀면 비용이 $n^3$ 대신 $np^2$ 에 비례합니다.
행렬 계산의 세부 내용은 교재 부록 C(p.661, 슬라이드 p.264–286)에 있습니다.

### 신경망에서 뉴턴법을 쓰지 않는 이유

파라미터가 $n = 10^9$ 개이면 헤시안은 $10^{18}$ 개의 원소를 가집니다. 저장도 분해도 불가능합니다.
또 신경망 손실은 볼록이 아니어서 헤시안이 음의 고유값을 가질 수 있고, 이때 뉴턴 단계는 하강 방향이 아닐 수 있습니다.
따라서 실제로는 헤시안-벡터 곱만 쓰는 켤레 기울기법(Hessian-free), Kronecker 곱 근사(K-FAC, Shampoo),
대각 근사(Adam) 같은 **부분적인 2차 정보**를 씁니다.

## 핵심 정리

| 개념 | 핵심 내용 |
| --- | --- |
| 강볼록성 | $mI \preceq \nabla^2 f \preceq MI$, $f(x) - p^\star \le \lVert \nabla f \rVert_2^2 / (2m)$ |
| 하강 방향 | $\nabla f(x)^\top \Delta x < 0$ |
| backtracking line search | $f(x + t\Delta x) \le f(x) + \alpha t \nabla f^\top \Delta x$ 가 될 때까지 $t := \beta t$ |
| 경사 하강법 | 선형 수렴, 비율 $1 - m/M$, 반복 횟수 $\propto \kappa$ |
| steepest descent method | 노름에 따라 방향이 바뀜, 이차 노름은 전처리, $\ell_1$ 노름은 좌표 하강 |
| 뉴턴법 | $\Delta x_{\text{nt}} = -\nabla^2 f^{-1} \nabla f$, 아핀 불변, 감쇠 단계 후 이차 수렴 |
| Newton decrement | $\lambda^2 = \nabla f^\top \nabla^2 f^{-1} \nabla f$, $\lambda^2/2$ 가 준최적성 추정값 |
| self-concordant | $\lvert f''' \rvert \le 2 f''^{3/2}$, 반복 횟수 한계가 문제 상수와 무관 |

## 다음 장

[10. 등식 제약 최소화](10-equality-constrained.md)는 이 장의 뉴턴법에 등식 제약 $Ax = b$ 를 더합니다.
