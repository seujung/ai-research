---
title: 7. 함수열의 수렴과 해석학의 AI 연결
tags:
  - math
  - real-analysis
---

# 7. 함수열의 수렴과 해석학의 AI 연결

[2장](02-sequences-series.md)과 [4장](04-norms-metric-spaces.md)에서는 수나 벡터의 수열 $\{x_n\}$ 이 한 점으로 수렴하는 현상을 다루었습니다. 그러나 딥러닝과 강화 학습에서 우리가 실제로 학습시키고 수렴을 기다리는 대상은 숫자가 아니라 **함수**입니다. 학습 스텝 $n$ 이 진행됨에 따라 변하는 신경망 $f_{\theta_n}(x)$, 테일러·푸리에 급수의 부분합 $S_n(x)$, 그리고 가치 반복(value iteration)이 생성하는 상태 가치 함수열 $V_n(s)$ 가 모두 함수열 $\{f_n\}$ 입니다. 이 마지막 장에서는 **점별 수렴**과 **균등 수렴**의 결정적 차이, 급수의 균등 수렴을 손쉽게 판정하는 **바이어슈트라스 M-판정법**, 그리고 이것이 어떻게 [5장](05-contraction-banach.md)의 바나흐 고정점 정리와 결합해 강화 학습의 **벨만 축약** 및 **최적화 수렴**으로 이어지는지 살펴보며 실해석학 전체 여정을 마무리합니다.

!!! info "원문과 자료"
    - 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* ([공식 무료 PDF](https://www.jirka.org/analysis/)), Vol. I Chapter 6 (*Sequences and Series of Functions*), Vol. II Chapter 1–2 (노름 공간과 균등 수렴)
    - 핵심 연결: [1장](01-real-numbers-sup-inf.md)의 상한 $\sup$, [2장](02-sequences-series.md)의 급수 비교 판정법, [3장](03-continuity-lipschitz.md)의 연속성과 평활도, [4장](04-norms-metric-spaces.md)의 상한 노름 $\|\cdot\|_\infty$, [5장](05-contraction-banach.md)의 바나흐 고정점 정리

---

## 1. 점별 수렴 vs 균등 수렴

정의역 $D \subseteq \mathbb{R}$ (또는 거리 공간) 위에서 정의된 함수열 $\{f_n: D \to \mathbb{R}\}_{n=1}^\infty$ 이 극한 함수 $f: D \to \mathbb{R}$ 로 다가가는 방식에는 크게 두 가지가 있습니다.

### 점별 수렴 (Pointwise Convergence)

각 점 $x \in D$ 를 하나씩 고정해 놓고 바라봤을 때, 숫자 수열 $\{f_n(x)\}$ 이 $f(x)$ 로 수렴하면 $\{f_n\}$ 은 $D$ 에서 $f$ 로 **점별 수렴한다(converges pointwise)** 고 합니다.

$$
\forall x \in D,\; \forall \varepsilon > 0,\; \exists N(x, \varepsilon) \in \mathbb{N} \quad \text{s.t.} \quad n \ge N(x, \varepsilon) \implies |f_n(x) - f(x)| < \varepsilon
$$

여기서 핵심은 필요한 반복 횟수 $N(x, \varepsilon)$ 가 **점 $x$ 에 따라 달라질 수 있다**는 점입니다. 어떤 지점 $x_1$ 에서는 $n=10$ 만에 오차가 $\varepsilon$ 아래로 떨어지더라도, 다른 지점 $x_2$ 에서는 $n=10^9$ 번을 가도 오차가 크고, $x$ 를 경계에 바짝 붙일수록 필요한 $N$ 이 무한히 커질 수 있습니다.

### 균등 수렴 (Uniform Convergence)

반면 **모든 $x \in D$ 에 대해 단 하나의 공통 문턱 $N(\varepsilon)$** 으로 오차를 동시에 $\varepsilon$ 아래로 누를 수 있다면 $\{f_n\}$ 은 $D$ 에서 $f$ 로 **균등 수렴한다(converges uniformly)** 고 합니다.

$$
\forall \varepsilon > 0,\; \exists N(\varepsilon) \in \mathbb{N} \quad \text{s.t.} \quad n \ge N(\varepsilon),\; \forall x \in D \implies |f_n(x) - f(x)| < \varepsilon
$$

[1장](01-real-numbers-sup-inf.md)의 상한($\sup$)과 [4장](04-norms-metric-spaces.md)의 **상한 노름(uniform norm / sup norm)** $\|g\|_\infty = \sup_{x \in D} |g(x)|$ 을 쓰면, 균등 수렴은 놀라울 정도로 깔끔하게 한 줄로 표현됩니다.

$$
f_n \to f \text{ 균등 수렴 on } D \quad \Longleftrightarrow \quad \lim_{n \to \infty} \|f_n - f\|_\infty = \lim_{n \to \infty} \sup_{x \in D} |f_n(x) - f(x)| = 0
$$

기하학적으로 균등 수렴이란 $f(x)$ 그래프 위아래로 폭이 $\pm \varepsilon$ 인 **균일한 튜브(band)** 를 그렸을 때, 충분히 큰 $n \ge N(\varepsilon)$ 부터 함수 $f_n$ 의 **전체 그래프**가 그 튜브 안에 쏙 들어온다는 뜻입니다.

<figure markdown>
![엡실론 띠를 벗어나는 두 함수열의 그래프](images/07-pointwise-not-uniform.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 점별 수렴하지만 균등 수렴하지 않는 두 함수열</span>

회색 띠는 극한 함수에서 $\varepsilon=0.1$ 이내인 영역입니다. 왼쪽의 $x^n$ 은 $n=100$ 에서도 $x\approx 0.977$ 부터 띠를 벗어납니다. 오른쪽 함수열(4절 예제 1)은 높이 $0.5$ 인 봉우리가 $x=1/n$ 으로 옮겨 갈 뿐 사라지지 않습니다.
</figcaption>
</figure>

### 왜 두 수렴을 엄격히 구분해야 하는가?

해석학과 AI 이론에서 극한($\lim_{n \to \infty}$)을 연속성, 적분($\int$), 미분($\frac{d}{dx}$) 안쪽으로 밀어 넣어야 할 때가 많습니다. 점별 수렴만으로는 이 교환 법칙들이 줄줄이 깨지지만, **균등 수렴은 연속성과 적분을 안전하게 보존**합니다.

| 성질 (함수열 $f_n \to f$ on $[a, b]$) | 점별 수렴 | 균등 수렴 |
| :--- | :--- | :--- |
| **연속성 보존** ($f_n$ 연속 $\implies f$ 연속) | 보장 안 됨 (예: $f_n(x)=x^n$ on $[0,1]$) | **항상 성립** |
| **적분과 극한 교환** ($\lim \int_a^b f_n = \int_a^b \lim f_n$) | 보장 안 됨 (혹이 뾰족해지며 넓이 보존 가능) | **항상 성립** ($f_n$ 리만 적분 가능 시) |
| **미분과 극한 교환** ($\lim f_n' = (\lim f_n)'$) | 보장 안 됨 | $f_n(x_0)$ 수렴 + **$f_n'$ 이 균등 수렴**할 때 성립 |
| **최댓값 위치·값 수렴** | 보장 안 됨 | **성립** ($\|f_n - f\|_\infty \to 0$) |

??? note "수식 배경과 전개: 점별 수렴의 연속성 파괴 반례와 균등 수렴의 연속성 보존 증명"
    **1부. 점별 수렴이 연속성을 깨는 대표 반례: $f_n(x) = x^n$ ($x \in [0, 1]$)**

    - 각 $n \ge 1$ 에 대해 $f_n(x) = x^n$ 은 다항식이므로 $[0, 1]$ 전체에서 매끄러운 연속함수입니다.
    - 점별 극한을 계산하면 $0 \le x < 1$ 일 때 $\lim_{n\to\infty} x^n = 0$ 이고, $x = 1$ 일 때 $\lim_{n\to\infty} 1^n = 1$ 입니다. 따라서 점별 극한 함수 $f(x)$ 는 다음과 같습니다.

    $$
    f(x) = \begin{cases} 0 & (0 \le x < 1) \\ 1 & (x = 1) \end{cases}
    $$

    - 극한 함수 $f$ 는 $x = 1$ 에서 불연속입니다! 그 이유는 $x$ 가 $1$ 에 가까워질수록 $x^n < \varepsilon$ 이 되게 만드는 $N \approx \frac{\ln \varepsilon}{\ln x}$ 가 무한히 발산해, 전 구간에서 공통 $N$ 을 잡을 수 없기 때문입니다($\|f_n - f\|_\infty = \sup_{x \in [0, 1)} x^n = 1 \not\to 0$).

    **2부. 균등 수렴이 연속성을 보존하는 증명 ($\varepsilon/3$ 논법)**

    모든 $f_n$ 이 $D$ 에서 연속이고 $f_n \to f$ 가 균등 수렴할 때, 임의의 고정된 점 $c \in D$ 에서 $f$ 가 연속임을 보입시다. 임의의 $\varepsilon > 0$ 이 주어졌다고 합시다.

    1. **균등 수렴으로 $N$ 고정**: $\|f_n - f\|_\infty \to 0$ 이므로, 모든 $x \in D$ 에 대해 $|f_N(x) - f(x)| < \frac{\varepsilon}{3}$ 을 만족하는 하나의 인덱스 $N$ 을 고를 수 있습니다.
    2. **$f_N$ 의 연속성으로 $\delta$ 고정**: 이제 $N$ 은 고정되었고 $f_N$ 은 $c$ 에서 연속이므로, $|x - c| < \delta \implies |f_N(x) - f_N(c)| < \frac{\varepsilon}{3}$ 이 되는 $\delta > 0$ 이 존재합니다.
    3. **삼각 부등식([6장](06-key-inequalities.md))으로 세 조각 합치기**: $|x - c| < \delta$ 를 만족하는 모든 $x \in D$ 에 대해 다음이 성립합니다.

    $$
    |f(x) - f(c)| \le |f(x) - f_N(x)| + |f_N(x) - f_N(c)| + |f_N(c) - f(c)| < \frac{\varepsilon}{3} + \frac{\varepsilon}{3} + \frac{\varepsilon}{3} = \varepsilon
    $$

    - 여기서 첫째 항과 셋째 항이 **서로 다른 점 $x$ 와 $c$ 에서 동시에** $\varepsilon/3$ 보다 작아질 수 있었던 것은 $N$ 이 위치에 무관한 **균등 수렴** 덕분입니다. 따라서 $f$ 는 모든 $c \in D$ 에서 연속입니다.

---

## 2. 함수항 급수와 바이어슈트라스 M-판정법

실제 해석학과 공학에서는 함수열 $\{f_n\}$ 이 개별 함수들의 무한 합, 즉 **함수항 급수(series of functions)** 의 부분합으로 주어지는 경우가 훨씬 많습니다.

$$
S_n(x) = \sum_{k=1}^{n} u_k(x), \qquad S(x) = \sum_{k=1}^{\infty} u_k(x)
$$

테일러 급수 $\sum_{k=0}^\infty \frac{x^k}{k!}$, 푸리에 급수 $\sum_{k=1}^\infty a_k \sin(kx)$, 순환 신경망·상태 공간 모델의 임펄스 응답 급수 $\sum_{k=0}^\infty C A^k B x_{t-k}$ 가 모두 이 형태입니다. 부분합 $S_n(x)$ 가 균등 수렴하는지 일일이 상한 노름으로 계산하는 대신, 각 항을 $x$ 와 무관한 양수 상수로 덮어 판정하는 도구가 바로 **바이어슈트라스 M-판정법(Weierstrass M-test)** 입니다.

### 바이어슈트라스 M-판정법 (Weierstrass M-Test)

집합 $D$ 위에서 정의된 함수열 $\{u_k: D \to \mathbb{R}\}_{k=1}^\infty$ 에 대해, 다음 두 조건을 만족하는 비음 상수 수열 $\{M_k\}_{k=1}^\infty$ 이 존재한다고 합시다.

1. 모든 $k \ge 1$ 과 모든 $x \in D$ 에 대해 $|u_k(x)| \le M_k$ (균일 상계, 여기서 $M_k$ 는 $x$ 에 의존하지 않음).
2. 숫자 급수 $\sum_{k=1}^{\infty} M_k < \infty$ 가 수렴한다([2장](02-sequences-series.md)).

그러면 함수항 급수 $\sum_{k=1}^{\infty} u_k(x)$ 는 $D$ 에서 **균등 수렴**하며(동시에 모든 $x \in D$ 에서 절대 수렴), 특히 모든 $u_k$ 가 연속이면 극한 함수 $S(x)$ 도 연속입니다.

더 나아가 $n$ 번째 부분합에서 멈췄을 때의 균등 오차 상계도 즉시 주어집니다.

$$
\|S - S_n\|_\infty = \sup_{x \in D} \left|\sum_{k=n+1}^{\infty} u_k(x)\right| \le \sum_{k=n+1}^{\infty} M_k
$$

??? note "수식 배경과 전개: 바이어슈트라스 M-판정법 증명 (코시 판정법과 완비성 연결)"
    부분합 수열 $S_n(x) = \sum_{k=1}^n u_k(x)$ 가 균등 수렴함을 보이기 위해 **균등 코시 조건(uniform Cauchy criterion)** 을 사용합니다.

    1. **임의의 $x \in D$ 에서 급수의 절대 수렴**: 각 $x$ 를 고정하면 $|u_k(x)| \le M_k$ 이고 $\sum M_k < \infty$ 이므로, [2장](02-sequences-series.md)의 비교 판정법에 의해 $\sum_{k=1}^\infty |u_k(x)|$ 가 수렴합니다. 실수 $\mathbb{R}$ 은 완비이므로 절대 수렴하는 급수 $\sum_{k=1}^\infty u_k(x)$ 는 각 점마다 어떤 극한값 $S(x)$ 로 수렴합니다.
    2. **꼬리 합의 균일 상계**: 이제 $m > n$ 인 두 자연수를 잡으면 삼각 부등식에 의해 모든 $x \in D$ 에서 다음이 성립합니다.

    $$
    |S_m(x) - S_n(x)| = \left|\sum_{k=n+1}^{m} u_k(x)\right| \le \sum_{k=n+1}^{m} |u_k(x)| \le \sum_{k=n+1}^{m} M_k
    $$

    3. **$m \to \infty$ 극한 취하기**: 부등식 좌변의 $S_m(x)$ 는 $m \to \infty$ 일 때 $S(x)$ 로 수렴하므로, 양변에 $m \to \infty$ 극한을 취해도 부등호 방향이 유지됩니다.

    $$
    |S(x) - S_n(x)| \le \sum_{k=n+1}^{\infty} M_k \qquad (\forall x \in D)
    $$

    4. **상한 노름으로 마무리**: 우변 $\sum_{k=n+1}^\infty M_k$ 는 $x$ 에 전혀 의존하지 않는 상수입니다. 수렴하는 급수 $\sum M_k < \infty$ 의 꼬리 합은 $n \to \infty$ 일 때 $0$ 으로 가므로, 임의의 $\varepsilon > 0$ 에 대해 $\sum_{k=n+1}^\infty M_k < \varepsilon$ 이 되는 $N(\varepsilon)$ 을 잡으면 모든 $n \ge N(\varepsilon)$ 에 대해 다음이 성립합니다.

    $$
    \|S - S_n\|_\infty = \sup_{x \in D} |S(x) - S_n(x)| \le \sum_{k=n+1}^{\infty} M_k < \varepsilon
    $$

    따라서 $S_n$ 은 $S$ 로 균등 수렴합니다.

---

## 3. 함수 공간의 완비성과 벨만 축약·최적화 수렴 연결

지금까지 배운 1장~7장의 해석학 개념들이 어떻게 하나로 합쳐져 AI와 강화 학습의 수렴 정리를 만들어 내는지 살펴봅시다.

### 연속함수 공간 $(C(K), \|\cdot\|_\infty)$ 의 완비성

닫힌 유계 구간 $K = [a, b]$ (일반적으로 컴팩트 공간) 위에서 정의된 연속함수들의 집합 $C(K)$ 에 상한 노름 $\|f - g\|_\infty = \sup_{x \in K} |f(x) - g(x)|$ 을 부여하면, **[4장](04-norms-metric-spaces.md)에서 다룬 완비 거리 공간(바나흐 공간)** 이 됩니다. 그 이유가 바로 1절에서 증명한 "균등 수렴 극한은 연속성을 보존한다"는 정리입니다! 코시 수열 $\{f_n\} \subset C(K)$ 는 상한 노름에서 어떤 함수 $f$ 로 균등 수렴하고, 그 극한 $f$ 역시 반드시 $C(K)$ 안에 들어 있기 때문입니다.

이 완비성 덕분에, 우리는 [5장](05-contraction-banach.md)의 **바나흐 고정점 정리(Banach Fixed-Point Theorem)** 를 숫자나 유클리드 벡터뿐 아니라 **함수 공간 전체**에 그대로 적용할 수 있습니다.

### 강화 학습의 벨만 축약 사상 (Bellman Contraction)

강화 학습([동적 프로그래밍](../../ai/rl/04-dynamic-programming.md))의 마르코프 결정 과정(MDP) $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ 에서 상태 가치 함수 $V: \mathcal{S} \to \mathbb{R}$ 는 유계 함수 공간 $(B(\mathcal{S}), \|\cdot\|_\infty)$ 의 한 점입니다. 할인율 $0 \le \gamma < 1$ 에 대해 벨만 최적 연산자 $\mathcal{T}^*$ 는 다음과 같이 정의됩니다.

$$
(\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \left[ R(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V(s') \right]
$$

[6장](06-key-inequalities.md)의 호을더 부등식($|\sum p_i v_i| \le \|p\|_1 \|v\|_\infty = \|v\|_\infty$)과 $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$ 를 적용하면, $\mathcal{T}^*$ 가 상한 노름 $\|\cdot\|_\infty$ 에서 **$\gamma$-축약 사상(contraction mapping)** 임을 보일 수 있습니다.

$$
\|\mathcal{T}^* V - \mathcal{T}^* U\|_\infty \le \gamma \|V - U\|_\infty
$$

따라서 바나흐 고정점 정리에 의해 다음 세 가지가 동시에 보장됩니다.

1. **유일한 최적 가치 함수 존재**: $V^* = \mathcal{T}^* V^*$ 를 만족하는 함수 $V^*$ 가 유일하게 존재합니다.
2. **모든 상태에서의 균등 수렴**: 임의의 초기 함수 $V_0$ 에서 출발해 $V_{k+1} = \mathcal{T}^* V_k$ 를 반복하면, 특정 상태만 수렴하는 것이 아니라 **모든 상태 $s \in \mathcal{S}$ 에서 동시에(균등하게)** $V^*$ 로 수렴합니다.
3. **기하급수적 오차 상계**:

$$
\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty \qquad \text{및} \qquad \|V_k - V^*\|_\infty \le \frac{\gamma}{1 - \gamma} \|V_k - V_{k-1}\|_\infty
$$

### 왜 함수 근사(Deep RL)에서는 수렴 보장이 깨질 수 있는가?

테이블형(tabular) 동적 프로그래밍에서는 $V_k$ 가 전체 완비 공간 $(B(\mathcal{S}), \|\cdot\|_\infty)$ 안을 자유롭게 움직이므로 축약성이 유지됩니다. 그러나 상태 수가 폭발해 신경망이나 선형 기저 함수로 가치를 근사하는 **함수 근사(function approximation)** 로 넘어가면, 근사 가능한 함수들의 부분공간 $\mathcal{F}_\theta$ 로 값을 되돌리는 투영 연산자 $\Pi$ 가 개입해 실제 업데이트가 $\Pi \mathcal{T}^\pi$ 가 됩니다.

문제는 투영 연산자 $\Pi$ 가 상태 분포 $d^\pi$ 에 가중된 $L^2(d^\pi)$ 노름에서는 비확장($\|\Pi\| \le 1$)이지만, **상한 노름 $\|\cdot\|_\infty$ 에서는 노름을 키울 수 있다($\|\Pi\|_\infty > 1$)** 는 점입니다! 여기에 부트스트래핑과 오프폴리시 데이터 분포 불일치가 겹치면(이른바 **치명적 삼중주, Deadly Triad**), 합성 연산자 $\Pi \mathcal{T}^\pi$ 의 립시츠 상수가 $1$ 을 넘어 함수열 $V_{\theta_k}$ 가 발산할 수 있습니다([함수 근사](../../ai/rl/09-function-approximation.md), [오프폴리시 근사](../../ai/rl/10-off-policy-approximation.md)).

### 최적화 수렴과의 연결: 경사 하강 사상의 축약성

지도 학습과 딥러닝의 경사 하강법(gradient descent) 역시 [3장](03-continuity-lipschitz.md)의 $L$-평활도와 [5장](05-contraction-banach.md)의 축약 사상으로 통합해 볼 수 있습니다. 손실 함수 $L(\boldsymbol{\theta})$ 가 $L$-평활($\|\nabla L(\mathbf{u}) - \nabla L(\mathbf{v})\|_2 \le L \|\mathbf{u} - \mathbf{v}\|_2$)하고 $\mu$-강볼록(strongly convex, $0 < \mu \le L$)할 때, 한 스텝 경사 하강 연산자 $G(\boldsymbol{\theta}) = \boldsymbol{\theta} - \eta \nabla L(\boldsymbol{\theta})$ 는 적절한 학습률 $\eta \in (0, 2/L)$ 에 대해 유클리드 노름 $\|\cdot\|_2$ 에서 축약 사상이 되어 선형 수렴을 보장합니다.

??? note "수식 배경과 전개: 강볼록·L-평활 목적함수에서 경사 하강 사상의 축약률 유도"
    $L: \mathbb{R}^d \to \mathbb{R}$ 가 두 번 연속 미분 가능하며, 모든 $\boldsymbol{\theta} \in \mathbb{R}^d$ 에서 헤시안 행렬 $\nabla^2 L(\boldsymbol{\theta})$ 의 고윳값이 $[\mu, L]$ 구간에 놓인다고 가정합시다($\mu I \preceq \nabla^2 L(\boldsymbol{\theta}) \preceq L I$, 여기서 $\mu > 0$).

    1. **평균값 정리를 이용한 경사 차이 표현**: 두 점 $\mathbf{u}, \mathbf{v}$ 에 대해 경사 하강 사상 $G(\boldsymbol{\theta}) = \boldsymbol{\theta} - \eta \nabla L(\boldsymbol{\theta})$ 의 차이를 적분형 평균값 정리로 씁니다.

    $$
    G(\mathbf{u}) - G(\mathbf{v}) = (\mathbf{u} - \mathbf{v}) - \eta\big(\nabla L(\mathbf{u}) - \nabla L(\mathbf{v})\big) = \left[\int_0^1 \big(I - \eta \nabla^2 L(\mathbf{v} + t(\mathbf{u} - \mathbf{v}))\big)\,dt\right] (\mathbf{u} - \mathbf{v})
    $$

    2. **행렬 노름 상계와 고윳값 범위**: 대칭 행렬 $H_t = \nabla^2 L(\mathbf{v} + t(\mathbf{u} - \mathbf{v}))$ 의 모든 고윳값 $\lambda_i$ 가 $\mu \le \lambda_i \le L$ 을 만족하므로, 행렬 $I - \eta H_t$ 의 고윳값은 $1 - \eta \lambda_i \in [1 - \eta L, \; 1 - \eta \mu]$ 에 속합니다. 대칭 행렬의 스펙트럼 노름($\|\cdot\|_2$, [4장](04-norms-metric-spaces.md))은 절댓값이 가장 큰 고윳값이므로 다음 상계를 얻습니다.

    $$
    \|I - \eta H_t\|_2 \le \max\big(|1 - \eta \mu|, \; |1 - \eta L|\big) =: \rho(\eta)
    $$

    3. **축약 조건 ($\rho(\eta) < 1$) 과 최적 학습률**: 삼각 부등식을 적분에 적용하면 $\|G(\mathbf{u}) - G(\mathbf{v})\|_2 \le \rho(\eta) \|\mathbf{u} - \mathbf{v}\|_2$ 를 얻습니다.
       - $\rho(\eta) < 1$ 이 되려면 $-1 < 1 - \eta L$ 이고 $1 - \eta \mu < 1$ 이어야 하므로 학습률 범위는 $0 < \eta < \frac{2}{L}$ 입니다.
       - 두 값 $|1 - \eta \mu|$ 와 $|1 - \eta L|$ 이 같아지는 지점 $1 - \eta^* \mu = -(1 - \eta^* L)$ 에서 축약률 $\rho(\eta)$ 가 최소가 됩니다.

    $$
    \eta^* = \frac{2}{\mu + L} \quad \Longrightarrow \quad \rho(\eta^*) = \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1} < 1 \qquad \left(\kappa = \frac{L}{\mu} \text{ : 조건수}\right)
    $$

    - 따라서 바나흐 고정점 정리에 의해 $\boldsymbol{\theta}_k$ 는 유일한 최솟점 $\boldsymbol{\theta}^*$ 로 선형 수렴($\|\boldsymbol{\theta}_k - \boldsymbol{\theta}^*\|_2 \le \rho^k \|\boldsymbol{\theta}_0 - \boldsymbol{\theta}^*\|_2$)하며, 조건수 $\kappa = L/\mu$ 가 클수록 수렴이 느려짐을 해석학만으로 설명할 수 있습니다.

---

## 4. 수치 예제

### 예제 1: 점별 수렴 vs 균등 수렴 판별과 M-판정법 오차 계산

1. **점별 수렴하지만 균등 수렴하지 않는 함수열**: 구간 $x \in [0, 1]$ 위에서 $f_n(x) = \frac{nx}{1 + n^2 x^2}$ 을 살펴봅시다.
   - $x = 0$ 일 때: 모든 $n$ 에 대해 $f_n(0) = 0 \to 0$.
   - 고정된 $x \in (0, 1]$ 일 때: $f_n(x) \le \frac{nx}{n^2 x^2} = \frac{1}{nx} \xrightarrow{n \to \infty} 0$.
   - 따라서 $f_n(x)$ 는 $[0, 1]$ 에서 $f(x) = 0$ 으로 **점별 수렴**합니다.
   - 하지만 매 단계 $x_n = \frac{1}{n} \in [0, 1]$ 을 대입해 보면 다음과 같은 봉우리가 계속 나타납니다.

$$
f_n\!\left(\frac{1}{n}\right) = \frac{n \cdot \frac{1}{n}}{1 + n^2 \cdot \frac{1}{n^2}} = \frac{1}{1 + 1} = 0.5
$$

   - 그러므로 상한 노름은 $\|f_n - 0\|_\infty = \sup_{x \in [0, 1]} |f_n(x)| = 0.5 \not\to 0$ 이 되어, **균등 수렴하지 않습니다**. (높이 $0.5$ 인 뾰족한 봉우리가 $0$ 쪽으로 밀려갈 뿐 사라지지 않습니다.)

2. **바이어슈트라스 M-판정법과 절단 오차 상계**: 함수항 급수 $S(x) = \sum_{k=1}^{\infty} \frac{\sin(kx)}{k^2}$ ($x \in \mathbb{R}$) 를 생각해 봅시다.
   - 모든 $x \in \mathbb{R}$ 에 대해 $|\sin(kx)| \le 1$ 이므로 $\left|\frac{\sin(kx)}{k^2}\right| \le \frac{1}{k^2} = M_k$ 입니다.
   - 숫자 급수 $\sum_{k=1}^\infty \frac{1}{k^2} = \frac{\pi^2}{6} \approx 1.6449 < \infty$ ($p=2 > 1$ 인 $p$-급수)가 수렴하므로, M-판정법에 의해 $S_n(x)$ 는 실수 전체 $\mathbb{R}$ 에서 연속함수 $S(x)$ 로 **균등 수렴**합니다.
   - $n = 100$ 항까지만 더한 근사함수 $S_{100}(x)$ 의 전 실수 구간 최대 오차는 적분 판정 상계([2장](02-sequences-series.md))로 다음과 같이 보장됩니다.

$$
\|S - S_{100}\|_\infty \le \sum_{k=101}^{\infty} \frac{1}{k^2} < \int_{100}^{\infty} \frac{1}{x^2}\,dx = \frac{1}{100} = 0.01
$$

<figure markdown>
![사인 급수의 부분합이 균등한 띠 안에 들어가는 그림과 균등 오차의 감소](images/07-m-test.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> M-판정법이 보장하는 균등 띠와 오차 상계</span>

왼쪽에서 부분합 $S_5(x)$ 는 모든 $x$ 에서 띠 $S(x)\pm 0.181$ 안에 있습니다. 띠의 폭 $0.181$ 은 꼬리 합 $\sum_{k>5}1/k^2$ 입니다. 오른쪽에서 실제 균등 오차는 항상 꼬리 합 아래에 있고, $n=100$ 에서 상계는 $0.00995$ 입니다.
</figcaption>
</figure>

### 예제 2: 2-상태 MDP 벨만 가치 반복의 균등 노름 수렴

상태가 $\mathcal{S} = \{s_1, s_2\}$ 두 개뿐이고 할인율이 $\gamma = 0.8$ 인 MDP를 생각해 봅시다.
- 상태 $s_1$ 에서는 두 행동 중 선택:
  - $a_1$: 보상 $1$, 다음 상태 확률 $(P(s_1)=0.5, \; P(s_2)=0.5)$
  - $a_2$: 보상 $2$, 다음 상태 확률 $(P(s_1)=0, \; P(s_2)=1.0)$
- 상태 $s_2$ 에서는 단일 행동: 보상 $0$, 다음 상태 확률 $(P(s_1)=0.25, \; P(s_2)=0.75)$

벨만 최적 연산자 $\mathcal{T}^*$ 는 임의의 벡터 $V = (V(s_1), V(s_2))^\top$ 를 다음과 같이 갱신합니다.

$$
(\mathcal{T}^* V)(s_1) = \max\big(1 + 0.4 V(s_1) + 0.4 V(s_2), \;\; 2 + 0.8 V(s_2)\big), \qquad (\mathcal{T}^* V)(s_2) = 0.2 V(s_1) + 0.6 V(s_2)
$$

초기값 $V_0 = (0, 0)^\top$ 에서 $V_{k+1} = \mathcal{T}^* V_k$ 를 3단계 계산해 봅시다(참 고정점은 $V^* = (\frac{10}{3}, \frac{5}{3})^\top \approx (3.3333, 1.6667)^\top$).

| 반복 $k$ | $V_k = (V_k(s_1), \; V_k(s_2))^\top$ | 단계 이동량 $\|V_k - V_{k-1}\|_\infty$ | 참 오차 $\|V_k - V^*\|_\infty$ | 바나흐 사후 상계 $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |
| :---: | :--- | :---: | :---: | :---: |
| $0$ | $(0.0000, \; 0.0000)$ | — | $3.3333$ | — |
| $1$ | $(2.0000, \; 0.0000)$ | $2.0000$ | $1.6667$ | $4 \times 2.0 = 8.0000$ |
| $2$ | $(2.0000, \; 0.4000)$ | $0.4000$ | $1.3333$ | $4 \times 0.4 = 1.6000$ |
| $3$ | $(2.3200, \; 0.6400)$ | $0.3200$ | $1.0267$ | $4 \times 0.32 = 1.2800$ |

단계 이동량이 $2.0 \to 0.4 \to 0.32$ 로 매번 $\gamma = 0.8$ 배 이하로 줄어들며($0.32 \le 0.8 \times 0.4$), 참 오차 $1.0267$ 이 사후 오차 상계 $1.2800$ 및 사전 오차 상계 $\gamma^3 \|V_0 - V^*\|_\infty = 0.512 \times 3.3333 = 1.7067$ 이내에 정확히 들어감을 확인할 수 있습니다.

---

## AI·딥러닝과의 연결

- **보편 근사 정리와 신경망의 균등 근사**: [다층 퍼셉트론(MLP)](../../ai/d2l/03-mlp.md) 이 컴팩트 집합 $K \subset \mathbb{R}^d$ 위의 임의의 연속함수 $f \in C(K)$ 를 임의의 오차 $\varepsilon > 0$ 이내로 근사할 수 있다는 보편 근사 정리(Universal Approximation Theorem)는 바로 **상한 노름 $\|\cdot\|_\infty$ 에서의 균등 근사(스톤-바이어슈트라스 정리의 신경망 버전)** 를 뜻합니다.
- **시계열·선형 어텐션·Mamba와 스펙트럼 반지름**: [RNN](../../ai/d2l/06-rnn.md), [선형 어텐션](../../ai/attention/07-linear-attention.md), [KDA](../../ai/attention/09-kda.md), [Mamba](../../llm-models/nvidia-mamba.md) 의 상태 방정식 $h_t = A h_{t-1} + B x_t = \sum_{k=0}^{t-1} A^k B x_{t-k}$ 가 긴 시퀀스($t \to \infty$, [장문맥 처리](../../ai/llm-techniques/02-long-context.md))에서도 폭발하지 않고 안정하게 수렴하려면 상태 전이 행렬 $A$ 의 스펙트럼 반지름 $\rho(A) < 1$ 이어야 합니다. 이때 $\|A^k\| \le C r^k$ ($r \in (\rho(A), 1)$) 는 바이어슈트라스 M-판정법의 등비 상계 $M_k = C r^k \|B\| \|x\|_\infty$ 가 되어 상태 급수의 균등 수렴과 기울기 안정성을 보장합니다.
- **강화 학습·정책 경사·RLHF의 함수 공간 분석**: [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md) 의 가치 반복, [함수 근사](../../ai/rl/09-function-approximation.md) 와 [오프폴리시 근사](../../ai/rl/10-off-policy-approximation.md) 의 투영 벨만 오차, [정책 경사](../../ai/rl/11-policy-gradient.md) 와 [RL 프론티어](../../ai/rl/13-applications-frontiers.md) 의 신뢰 영역(TRPO/PPO) 보장은 모두 **어떤 함수 노름($\|\cdot\|_\infty$, $\|\cdot\|_{d^\pi}$, KL 거리)에서 업데이트 사상이 축약 또는 단조 개선되는가**라는 해석학적 질문에 기반합니다.

### 실해석학 기초 전체 아키텍처

7개 장에 걸친 실해석학의 개념들은 다음과 같이 하나의 사슬로 연결됩니다.

```
[1장] 실수의 완비성·상한(sup)
   └─▶ [2장] 수열·급수 수렴, 코시 수열
          ├─▶ [3장] 연속, 립시츠 연속, L-평활도 ──▶ 경사 하강 학습률 상계 (η < 2/L)
          └─▶ [4장] 노름·내적·거리 공간, 완비성
                 ├─▶ [5장] 축약 사상 & 바나흐 고정점 ──▶ [7장] 함수열 균등 수렴·M-판정법·벨만 축약
                 └─▶ [6장] 삼각·코시-슈바르츠·젠센·호프딩 ──▶ ELBO·KL·UCB1·PAC 일반화 오차
```

---

## 정리

| 핵심 개념 | 정의·조건 | 핵심 결과 | AI·강화 학습 의미 |
| :--- | :--- | :--- | :--- |
| **점별 수렴** | 각 $x$ 마다 $\lim_{n\to\infty} f_n(x) = f(x)$ | 연속성·적분·미분 보존 불가 | 국소적 수렴만으로는 최악 입력 오차 제어 불가 |
| **균등 수렴** | $\lim_{n\to\infty} \|f_n - f\|_\infty = 0$ | **연속성·적분 보존**, $C(K)$ 완비 | 보편 근사 정리, 전 상태 가치 함수 동시 수렴 |
| **바이어슈트라스 M-판정법** | $\|u_k(x)\| \le M_k$ 이고 $\sum M_k < \infty$ | $\sum u_k(x)$ 균등 수렴 및 꼬리 상계 | 테일러·푸리에 급수, Mamba/RNN 지수 감쇠 안정성 |
| **벨만·최적화 축약** | 완비 공간 + $k$-축약 사상 ($k < 1$) | 유일 고정점 & $O(k^n)$ 균등 수렴 | 가치 반복($\gamma$-축약), 강볼록 경사 하강($\frac{\kappa-1}{\kappa+1}$) |

- 이전 장의 핵심 부등식은 [6. AI와 강화 학습의 핵심 부등식](06-key-inequalities.md)에서, 고정점 이론의 기초는 [5. 축약 사상과 바나흐 고정점 정리](05-contraction-banach.md)에서 다시 확인할 수 있습니다.
- 책 전체 목차는 [실해석학 기초 개요](index.md)에서 확인할 수 있으며, 이후 심화 학습은 [선형대수학 개요](../linear-algebra/index.md), [행렬 미적분 개요](../matrix-calculus/index.md), [볼록 최적화 개요](../convex-optimization/index.md), [확률론 개요](../probability/index.md), [수치해석 개요](../numerical-analysis/index.md), [푸리에 해석 개요](../fourier-analysis/index.md), [미분방정식 개요](../differential-equations/index.md)로 이어집니다.
