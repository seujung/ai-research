---
title: 5. 축약 사상과 바나흐 고정점 정리
tags:
  - math
  - real-analysis
---

# 5. 축약 사상과 바나흐 고정점 정리

수학, 물리학, 그리고 인공지능 알고리즘에는 자기 자신을 반복해서 대입하는 **고정점 반복(fixed-point iteration)** $x_{k+1} = T(x_k)$ 이 끊임없이 등장합니다. 비선형 방정식 $x = g(x)$ 의 근을 찾는 수치해석 알고리즘, 상미분방정식의 피카르(Picard) 반복, 그리고 강화 학습에서 가치 함수를 갱신하는 벨만 반복 $V_{k+1} = \mathcal{T}(V_k)$ 모두 동일한 구조를 공유합니다.

이때 자연스럽게 세 가지 질문이 떠오릅니다. (1) $T(x^*) = x^*$ 인 해(고정점)가 **존재**하고 **유일**한가? (2) 어떤 초기값 $x_0$ 에서 출발해도 $x_{k+1} = T(x_k)$ 가 $x^*$ 로 **수렴**하는가? (3) 원하는 오차 $\varepsilon$ 안에 들어가려면 **몇 번**이나 반복해야 하는가? **바나흐 고정점 정리(Banach Fixed-Point Theorem)** 는 앞선 [4. 노름과 거리 공간, 완비성](04-norms-metric-spaces.md)에서 정립한 **완비 거리 공간** 위에 $\gamma$-축약 사상이라는 단 하나의 조건만 얹어 이 세 가지 질문에 완벽하고 정량적인 답을 내놓습니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* (Vol. I & II, 공식 무료 PDF: <https://www.jirka.org/analysis/>) — Vol. II *Metric Spaces* (Fixed point theorem and Picard's theorem)
    - 선수 참고: 립시츠 연속의 정의는 [3. 연속성과 립시츠 연속, 평활도](03-continuity-lipschitz.md), 완비 거리 공간의 성질은 [4. 노름과 거리 공간, 완비성](04-norms-metric-spaces.md)에서 다뤘습니다.

---

## 1. 고정점과 $\gamma$-축약 사상의 정의

### 1.1 고정점과 $\gamma$-축약 사상

집합 $X$ 에서 자기 자신으로 가는 함수(사상) $T: X \to X$ 에 대하여, 입력과 출력이 같은 점 $x^* \in X$ 를 $T$ 의 **고정점(fixed point)** 이라고 합니다.

$$
T(x^*) = x^*
$$

거리 공간 $(X, d)$ 위의 자기 사상 $T: X \to X$ 가 모든 $x, y \in X$ 에 대하여 어떤 상수 $\gamma \in [0, 1)$ 를 만족하면 $T$ 를 **$\gamma$-축약 사상($\gamma$-contraction 또는 contraction mapping)** 이라고 합니다.

$$
d(T(x), T(y)) \le \gamma \, d(x, y) \qquad (\forall\, x, y \in X, \quad 0 \le \gamma < 1)
$$

[3. 연속성과 립시츠 연속, 평활도](03-continuity-lipschitz.md)의 용어로 옮기면, $\gamma$-축약 사상은 **립시츠 상수 $L = \gamma < 1$ 인 립시츠 연속 함수**입니다. 거리를 늘리지 않는 사상($L = 1$, non-expansive)이나 단순히 거리를 조금이라도 줄이는 사상($d(T(x), T(y)) < d(x, y)$)과는 엄격히 구별해야 합니다.

| 사상 유형 | 조건 | 고정점 존재·유일성 보장 여부 |
| --- | --- | --- |
| **비확장 사상 (Non-expansive)** | $d(T(x), T(y)) \le d(x, y)$ | 보장 안 됨 (예: 평행이동 $T(x) = x + 1$, 항등 사상 $T(x) = x$) |
| **단순 축소 사상 (Shrinking)** | $x \neq y \implies d(T(x), T(y)) < d(x, y)$ | 보장 안 됨 (유계 닫힌집합이 아니면 고정점이 없을 수 있음) |
| **$\gamma$-축약 사상 ($\gamma < 1$)** | $d(T(x), T(y)) \le \gamma\,d(x, y)$ ($\gamma < 1$ 고정) | **완비 공간이면 항상 유일한 고정점 존재 및 전역 수렴** |

### 1.2 왜 $\gamma < 1$ 과 완비성이 모두 필수일까?

바나흐 고정점 정리의 두 핵심 가정인 **(1) 균일한 축약 비율 $\gamma < 1$** 과 **(2) 공간 $X$ 의 완비성** 중 하나라도 빠지면 정리가 즉시 무너집니다.

1. **$\gamma < 1$ 이 깨진 경우**: $\mathbb{R}$ 위의 함수 $T(x) = \ln(1 + e^x)$ 는 모든 두 점의 거리를 엄격히 줄입니다($|T(x) - T(y)| < |x - y|$). 하지만 모든 실수에서 $T(x) > x$ 이므로 고정점이 단 하나도 존재하지 않습니다.
2. **완비성이 깨진 경우**: 열린·반열린 구간 $X = (0, 1]$ 위에서 $T(x) = \frac{1}{2}x$ 를 생각해 봅시다. $T$ 는 $X$ 를 $X$ 안으로 보내며 $\gamma = \frac{1}{2} < 1$ 인 완벽한 축약 사상입니다. 그러나 수열 $x_k = 2^{-k} x_0$ 이 향하는 극한 $0$ 은 $X = (0, 1]$ 바깥에 있으므로 $X$ 안에는 고정점이 없습니다.

??? note "수식 배경과 전개: $T(x) = \ln(1 + e^x)$ 은 왜 거리를 줄이면서도 고정점이 없을까?"

    실수 전체 $\mathbb{R}$ 에서 $T(x) = \ln(1 + e^x)$ 의 도함수를 계산하면 다음과 같습니다.

    $$
    T'(x) = \frac{e^x}{1 + e^x}
    $$

    모든 $x \in \mathbb{R}$ 에 대해 $e^x > 0$ 이므로 분자가 분모보다 항상 작습니다. 즉 $0 < T'(x) < 1$ 입니다. 평균값 정리에 의해 서로 다른 임의의 두 실수 $x \neq y$ 사이에는 $c$ 가 존재하여 다음이 성립합니다.

    $$
    |T(x) - T(y)| = |T'(c)|\,|x - y| < |x - y|
    $$

    그럼에도 고정점이 없는 이유는 두 가지입니다.
    1. **방정식 관점**: $T(x) = \ln(1 + e^x) > \ln(e^x) = x$ 이므로 모든 $x \in \mathbb{R}$ 에서 $T(x) - x > 0$ 입니다. 두 곡선 $y = T(x)$ 와 $y = x$ 는 영원히 만나지 않습니다.
    2. **축약 상수 관점**: $x \to +\infty$ 일 때 $T'(x) = \frac{1}{1 + e^{-x}} \to 1$ 이므로, 모든 $x, y$ 에 대해 동시에 성립하는 $1$ 보다 작은 상수 $\gamma < 1$ (즉 $\sup_{x \in \mathbb{R}} |T'(x)| < 1$)이 존재하지 않습니다. 따라서 "모든 쌍에서 거리가 strictly 감소한다"는 조건만으로는 수렴을 보장할 수 없으며, 반드시 **균일한 상수 $\gamma < 1$** 이 필요합니다.

---

## 2. 바나흐 고정점 정리와 완전한 증명

### 2.1 정리의 진술

> **정리 (바나흐 고정점 정리 / 축약 사상 원리, Banach Fixed-Point Theorem)**
>
> $(X, d)$ 가 **공집합이 아닌 완비 거리 공간(non-empty complete metric space)** 이고, $T: X \to X$ 가 상수 $\gamma \in [0, 1)$ 인 $\gamma$-축약 사상이라고 하자. 그러면 다음이 성립한다.
>
> 1. **존재성과 유일성**: $T(x^*) = x^*$ 를 만족하는 고정점 $x^* \in X$ 가 **유일하게** 존재한다.
> 2. **전역 수렴성**: 임의의 초기점 $x_0 \in X$ 로부터 점화식 $x_{k+1} = T(x_k)$ ($k = 0, 1, 2, \dots$) 으로 생성된 수열 $(x_k)_{k=0}^\infty$ 은 항상 $x^*$ 로 수렴한다.
> 3. **오차 상계 (사전·사후 오차 한계)**: 모든 $k \ge 0$ (사후 오차는 $k \ge 1$) 에 대해 다음 세 부등식이 성립한다.

$$
d(x_k, x^*) \le \gamma^k \, d(x_0, x^*), \qquad d(x_k, x^*) \le \frac{\gamma^k}{1 - \gamma} d(x_1, x_0), \qquad d(x_k, x^*) \le \frac{\gamma}{1 - \gamma} d(x_k, x_{k-1})
$$

세 오차 부등식 각각은 서로 다른 용도로 쓰입니다. 첫 번째($\gamma^k d(x_0, x^*)$)는 매 스텝 오차가 $\gamma$ 배로 줄어드는 **기하적 수렴율**을 뜻하고, 두 번째(**사전 오차 한계, a priori bound**)는 $x^*$ 를 모르더라도 첫 스텝 거리 $d(x_1, x_0)$ 만 알면 목표 정확도까지 필요한 반복 횟수를 미리 계산하게 해 주며, 세 번째(**사후 오차 한계, a posteriori bound**)는 반복 도중 직전 스텝 변화량 $d(x_k, x_{k-1})$ 을 보고 알고리즘을 멈출 **종료 조건(stopping criterion)** 을 제공합니다.

### 2.2 4단계 증명

바나흐 고정점 정리의 증명은 4장까지 쌓아 온 도구들(삼각부등식, 등비급수, 코시 수열, 완비성, 립시츠 연속성)이 한데 어우러지는 해석학의 모범적인 증명입니다.

**1단계: 연속된 항 사이의 거리 축소**

임의의 $x_0 \in X$ 를 잡아 $x_{k+1} = T(x_k)$ 를 반복 생성합니다. 축약 조건을 $k$ 번 귀납적으로 적용하면 다음을 얻습니다.

$$
d(x_{k+1}, x_k) = d(T(x_k), T(x_{k-1})) \le \gamma \, d(x_k, x_{k-1}) \le \dots \le \gamma^k \, d(x_1, x_0)
$$

**2단계: $(x_k)$ 가 코시 수열임을 증명**

$m > k \ge 0$ 인 두 정수에 대해 삼각부등식을 반복 적용하고 1단계 결과를 대입합니다.

$$
d(x_k, x_m) \le \sum_{j=k}^{m-1} d(x_j, x_{j+1}) \le d(x_1, x_0) \sum_{j=k}^{m-1} \gamma^j \le d(x_1, x_0) \frac{\gamma^k}{1 - \gamma}
$$

$0 \le \gamma < 1$ 이므로 $k \to \infty$ 일 때 $\gamma^k \to 0$ 입니다([2장](02-sequences-series.md)의 등비수열·등비급수). 따라서 임의의 $\varepsilon > 0$ 에 대해 $d(x_k, x_m) < \varepsilon$ 이 되도록 충분히 큰 $N$ 을 고를 수 있고, $(x_k)$ 는 **코시 수열**입니다.

**3단계: 완비성을 통한 극한 $x^*$ 의 존재와 고정점 확인**

$(X, d)$ 가 **완비 거리 공간**이므로 코시 수열 $(x_k)$ 는 $X$ 내부의 어떤 점 $x^* \in X$ 로 수렴합니다($\lim_{k\to\infty} x_k = x^*$).

이제 $x^*$ 가 $T$ 의 고정점임을 보입니다. $T$ 는 $\gamma$-립시츠 연속이므로 연속 함수이고, 연속 함수는 극한을 보존합니다. 더 직접적으로는 삼각부등식과 축약 조건을 결합해 다음과 같이 $d(T(x^*), x^*) = 0$ 을 얻을 수 있습니다.

$$
0 \le d(T(x^*), x^*) \le d(T(x^*), T(x_k)) + d(x_{k+1}, x^*) \le \gamma \, d(x^*, x_k) + d(x_{k+1}, x^*)
$$

$k \to \infty$ 를 취하면 우변의 두 항이 모두 $0$ 으로 수렴하므로 $d(T(x^*), x^*) = 0$, 즉 $T(x^*) = x^*$ 입니다.

**4단계: 고정점의 유일성**

만약 $x^*$ 외에 또 다른 고정점 $y^* \in X$ 가 있어 $T(y^*) = y^*$ 라 합시다. 그러면

$$
d(x^*, y^*) = d(T(x^*), T(y^*)) \le \gamma \, d(x^*, y^*) \implies (1 - \gamma)\,d(x^*, y^*) \le 0
$$

$1 - \gamma > 0$ 이고 $d(x^*, y^*) \ge 0$ 이므로 반드시 $d(x^*, y^*) = 0$, 즉 $x^* = y^*$ 여야 합니다.

??? note "수식 배경과 전개: 코시 수열 증명에서 삼각부등식·등비급수·오차 한계 유도"

    2단계에서 나온 부등식으로부터 세 가지 오차 한계가 어떻게 정확히 도출되는지 모든 중간 단계를 펼쳐 확인합니다.

    **1. 유한 합에서 등비급수 상계로 넘어가기**

    $m > k$ 일 때 삼각부등식을 $(m - k)$ 번 적용하면 다음과 같습니다.

    $$
    d(x_k, x_m) \le d(x_k, x_{k+1}) + d(x_{k+1}, x_{k+2}) + \dots + d(x_{m-1}, x_m)
    $$

    각 항에 $d(x_j, x_{j+1}) \le \gamma^j d(x_1, x_0)$ 을 대입하고 $\gamma^k$ 를 묶어 냅니다.

    $$
    \sum_{j=k}^{m-1} \gamma^j = \gamma^k \sum_{t=0}^{m-k-1} \gamma^t = \gamma^k \frac{1 - \gamma^{m-k}}{1 - \gamma} \le \frac{\gamma^k}{1 - \gamma}
    $$

    (여기서 $0 \le \gamma < 1$ 이므로 $1 - \gamma^{m-k} \le 1$ 이고 $1 - \gamma > 0$ 입니다.)

    **2. 사전 오차 한계 유도 ($m \to \infty$ 극한)**

    고정된 $k$ 에 대해 부등식 $d(x_k, x_m) \le \frac{\gamma^k}{1 - \gamma} d(x_1, x_0)$ 에서 $m \to \infty$ 극한을 취합니다. 거리 함수는 연속이므로(4장 역삼각부등식 $|d(x_k, x_m) - d(x_k, x^*)| \le d(x_m, x^*) \to 0$) 좌변은 $d(x_k, x^*)$ 로 수렴합니다. 따라서

    $$
    d(x_k, x^*) \le \frac{\gamma^k}{1 - \gamma} d(x_1, x_0)
    $$

    **3. 직관적 오차 한계 $d(x_k, x^*) \le \gamma^k d(x_0, x^*)$**

    $x^* = T(x^*)$ 임을 이용하면 한 스텝마다 $d(x_{j+1}, x^*) = d(T(x_j), T(x^*)) \le \gamma \, d(x_j, x^*)$ 이므로, $k$ 번 반복하면 $d(x_k, x^*) \le \gamma^k d(x_0, x^*)$ 가 즉시 얻어집니다.

    **4. 사후 오차 한계 $d(x_k, x^*) \le \frac{\gamma}{1 - \gamma} d(x_k, x_{k-1})$**

    사전 오차 한계 식을 초기점 $x_0$ 대신 $x_{k-1}$ 을 새 출발점으로 삼아 적용해 봅시다. $x_{k-1}$ 에서 출발해 $1$ 스텝 뒤의 점이 $x_k$ 이므로

    $$
    d(x_k, x^*) = d(T(x_{k-1}), x^*) \le \frac{\gamma^1}{1 - \gamma} d(T(x_{k-1}), x_{k-1}) = \frac{\gamma}{1 - \gamma} d(x_k, x_{k-1})
    $$

    실전에서는 $\gamma = 0.9$ 일 때 연속된 두 반복의 차이 $d(x_k, x_{k-1}) \le 10^{-4}$ 를 관측하면 실제 해와의 오차도 최대 $\frac{0.9}{0.1} \times 10^{-4} = 9 \times 10^{-4}$ 이하임을 확신하고 계산을 종료할 수 있습니다.

---

## 3. 기하적 수렴율 $\gamma^k$ 와 미분 판정법

### 3.1 기하적 수렴율 $\gamma^k$ 과 반복 횟수 계산

바나흐 고정점 정리가 보장하는 $d(x_k, x^*) \le \gamma^k d(x_0, x^*)$ 꼴의 수렴을 해석학에서는 **기하적 수렴(geometric convergence)**, 수치해석에서는 오차비가 $1$ 차 거듭제곱에 비례한다 하여 **선형 수렴(linear convergence)** 이라고 부릅니다.

원하는 오차 허용치 $\varepsilon > 0$ 에 대해 $d(x_k, x^*) \le \varepsilon$ 을 보장하려면 사전 오차 한계를 이용해 다음과 같이 필요한 최소 반복 횟수 $k$ 를 계산할 수 있습니다($d_0 := d(x_1, x_0) > 0$, $0 < \gamma < 1$).

$$
\frac{\gamma^k}{1 - \gamma} d_0 \le \varepsilon \iff \gamma^k \le \frac{(1 - \gamma)\varepsilon}{d_0} \iff k \ge \frac{\ln\!\left(\frac{d_0}{(1 - \gamma)\varepsilon}\right)}{\ln(1 / \gamma)}
$$

$\gamma$ 가 $1$ 에 아주 가까울수록(예: $\gamma = 0.99$) $\ln(1/\gamma) \approx 1 - \gamma$ 이므로 수렴에 필요한 반복 횟수는 대략 $\frac{1}{1 - \gamma} \ln\frac{1}{\varepsilon}$ 에 비례해 커집니다.

??? note "수식 배경과 전개: 수렴까지 필요한 반복 횟수 $k$ 의 상계와 $1 / (1 - \gamma)$ 스케일링"

    왜 $\gamma$ 가 $0.9$ 에서 $0.99$ 로 바뀌면 반복 횟수가 약 $10$ 배로 늘어날까요? 부등식 $\frac{\gamma^k}{1 - \gamma} d_0 \le \varepsilon$ 의 양변에 자연로그 $\ln$ 을 취해 봅시다.

    1. $\ln \gamma < 0$ 이므로 부등호 방향이 뒤집힙니다.

    $$
    k \ln \gamma \le \ln\!\left(\frac{(1 - \gamma)\varepsilon}{d_0}\right) \implies k \ge \frac{\ln\!\left(\frac{d_0}{(1 - \gamma)\varepsilon}\right)}{-\ln \gamma}
    $$

    2. 실수 부등식 $\ln(1 + u) \le u$ ($u > -1$) 에 $u = \gamma - 1$ 을 대입하면 $\ln \gamma \le \gamma - 1 = -(1 - \gamma)$, 즉 $-\ln \gamma \ge 1 - \gamma > 0$ 이 성립합니다(그리고 $\gamma \to 1^-$ 일 때 $-\ln \gamma \approx 1 - \gamma$).
    3. 따라서 다음 $k$ 를 고르면 오차 $\varepsilon$ 이하가 반드시 보장됩니다.

    $$
    k \ge \frac{1}{1 - \gamma} \ln\!\left(\frac{d_0}{(1 - \gamma)\varepsilon}\right)
    $$

       이 식에서 오차 $\varepsilon$ 를 $10$ 배 줄이는 데 필요한 추가 반복 횟수는 $\frac{\ln 10}{1 - \gamma}$ 입니다. $\gamma = 0.9$ 이면 $10$ 배 정밀도를 얻는 데 약 $23$ 스텝이 필요하지만, $\gamma = 0.99$ 이면 약 $230$ 스텝이 필요합니다. 강화 학습에서 할인율 $\gamma$ 를 $0.999$ 로 올릴수록 가치 반복(value iteration)의 수렴이 느려지는 정확한 수학적 이유입니다.

### 3.2 미분 가능한 사상의 축약 판정법 (1차원과 다차원)

실제 문제에서 매번 모든 쌍 $x, y$ 에 대해 $d(T(x), T(y)) \le \gamma d(x, y)$ 를 직접 검증하기는 번거롭습니다. $T$ 가 미분 가능하다면 도함수(또는 야코비안 행렬)의 크기로 훨씬 간편하게 축약 여부를 판별할 수 있습니다.

- **1차원 미분 판정법**: 닫힌 유계 구간 $I = [a, b]$ 에 대해 $T: [a, b] \to [a, b]$ 가 미분 가능하고

$$
\sup_{x \in [a, b]} |T'(x)| = \gamma < 1
$$

  이면, 평균값 정리에 의해 $|T(x) - T(y)| = |T'(c)|\,|x - y| \le \gamma\,|x - y|$ 이므로 $T$ 는 $[a, b]$ 위의 $\gamma$-축약 사상입니다. (단, 치역이 구간 내부에 머문다는 **불변성 조건 $T([a, b]) \subseteq [a, b]$** 을 반드시 함께 확인해야 합니다.)
- **다차원 야코비안 판정법**: $\mathbb{R}^d$ 의 닫힌 볼록 부분집합 $C \subseteq \mathbb{R}^d$ 위에서 연속 미분 가능한 사상 $T: C \to C$ 의 야코비안 행렬 $J_T(x) \in \mathbb{R}^{d \times d}$ 가 어떤 유도 연산자 노름 $\|\cdot\|$ 에 대해 $\sup_{x \in C} \|J_T(x)\| = \gamma < 1$ 을 만족하면, 다변수 평균값 부등식 $\|T(x) - T(y)\| \le \left(\sup_{z \in C} \|J_T(z)\|\right) \|x - y\|$ 에 의해 $T$ 는 $\gamma$-축약 사상입니다.
- **거듭제곱 사상 $T^m$ 확장**: 어떤 사상 $T$ 자체는 축약이 아니더라도, $m$ 번 합성한 $T^m$ 이 $\gamma$-축약 사상이라면 바나흐 고정점 정리에 의해 $T^m$ 이 유일한 고정점 $x^*$ 를 가지며, $T(x^*) = T(T^m(x^*)) = T^m(T(x^*))$ 로부터 $T(x^*)$ 역시 $T^m$ 의 고정점이므로 유일성에 의해 $T(x^*) = x^*$ 가 되어 $T$ 도 유일한 고정점을 가집니다.

---

## 4. 구체적 수치 예제

### 4.1 예제 1: 1차원 고정점 반복 $T(x) = \frac{x^2 + 1}{4}$ on $[0, 1]$

완비 거리 공간 $X = [0, 1]$ ($d(x, y) = |x - y|$) 위에서 사상 $T(x) = \frac{x^2 + 1}{4}$ 를 살펴봅시다.

1. **조건 검증**:
   - **불변성 $T([0, 1]) \subseteq [0, 1]$**: $T$ 는 $[0, 1]$ 에서 단조 증가하므로 $T(0) = \frac{1}{4}$, $T(1) = \frac{1}{2}$ 에서 $T([0, 1]) = [0.25, 0.5] \subseteq [0, 1]$ 입니다.
   - **축약 상수 $\gamma < 1$**: $T'(x) = \frac{x}{2}$ 이므로 $x \in [0, 1]$ 에서 $\sup_{x \in [0, 1]} |T'(x)| = \frac{1}{2} = \gamma < 1$ 입니다.
2. **참 고정점 $x^*$**: $x = \frac{x^2 + 1}{4} \iff x^2 - 4x + 1 = 0$ 의 $[0, 1]$ 안의 근은 $x^* = 2 - \sqrt{3} \approx 0.26794919$ 입니다.
3. **초기값 $x_0 = 0$ 에서의 반복과 오차 비교**:
   첫 스텝 거리 $d(x_1, x_0) = |0.25 - 0| = 0.25$ 이므로 사전 오차 한계는 $\frac{0.5^k}{1 - 0.5}(0.25) = 0.5^{k+1}$ 입니다.

| $k$ | $x_k = \frac{x_{k-1}^2 + 1}{4}$ | 실제 오차 $|x_k - x^*|$ | 사전 오차 한계 $0.5^{k+1}$ | 사후 오차 한계 $\frac{\gamma}{1-\gamma}|x_k - x_{k-1}| = |x_k - x_{k-1}|$ |
| --- | --- | --- | --- | --- |
| $0$ | $0$ | $0.26794919$ | $0.50000000$ | — |
| $1$ | $0.25000000$ | $0.01794919$ | $0.25000000$ | $0.25000000$ |
| $2$ | $0.26562500$ | $0.00232419$ | $0.12500000$ | $0.01562500$ |
| $3$ | $0.26763916$ | $0.00031003$ | $0.06250000$ | $0.00201416$ |
| $4$ | $0.26790768$ | $0.00004151$ | $0.03125000$ | $0.00026852$ |

사전 오차 한계 $0.5^{k+1}$ 은 최악의 경우($|T'| \equiv 0.5$)를 가정하므로 보수적이지만 절대 어기지 않으며, 실제 오차는 해 $x^* \approx 0.268$ 부근의 국소 미분계수 $|T'(x^*)| \approx 0.134$ 덕분에 매 스텝 약 $7.5$ 배씩 훨씬 빠르게 줄어드는 모습을 볼 수 있습니다.

<figure markdown>
![축약 사상의 거미줄 그림과 고정점이 없는 사상의 거미줄 그림](images/05-cobweb.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 거미줄 그림으로 본 고정점 반복</span>

왼쪽은 $T(x)=\frac{x^2+1}{4}$ 의 반복을 $x_0=0$ 과 $x_0=1$ 에서 시작한 것입니다. 두 경로 모두 곡선과 직선 $y=x$ 의 교점 $x^*\approx 0.2679$ 로 모입니다. 오른쪽은 1.2절의 $T(x)=\ln(1+e^{x})$ 로, 곡선이 $y=x$ 와 만나지 않아 반복점이 끝없이 올라갑니다.
</figcaption>
</figure>

### 4.2 예제 2: 2-상태 마르코프 보상 과정의 벨만 연산자 $T(V) = r + \gamma P V$

상태가 $2$ 개인 강화 학습 환경의 가치 함수 공간 $(\mathbb{R}^2, \|\cdot\|_\infty)$ 위에서 정책 평가 벨만 연산자(Bellman evaluation operator)를 계산해 봅시다. 할인율 $\gamma = 0.5$, 보상 벡터 $r = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$, 전이 확률 행렬 $P = \begin{pmatrix} 0.6 & 0.4 \\ 0.2 & 0.8 \end{pmatrix}$ 에 대해 연산자 $T: \mathbb{R}^2 \to \mathbb{R}^2$ 는 다음과 같습니다.

$$
T(V) = r + \gamma P V = \begin{pmatrix} 1 \\ 0 \end{pmatrix} + 0.5 \begin{pmatrix} 0.6 & 0.4 \\ 0.2 & 0.8 \end{pmatrix} \begin{pmatrix} V(s_1) \\ V(s_2) \end{pmatrix}
$$

1. **$L_\infty$ 축약 성질 확인**: 임의의 두 벡터 $V, W \in \mathbb{R}^2$ 에 대해 $T(V) - T(W) = \gamma P (V - W)$ 입니다. 전이 행렬 $P$ 의 각 행은 확률 분포이므로 행의 합이 $1$ 이고, 따라서 각 성분에 대해 $|(P(V - W))_i| \le \sum_j P_{ij} |V_j - W_j| \le (\sum_j P_{ij}) \|V - W\|_\infty = \|V - W\|_\infty$ 가 성립합니다. 결국

$$
\|T(V) - T(W)\|_\infty \le \gamma \|V - W\|_\infty = 0.5 \|V - W\|_\infty
$$

   이므로 $T$ 는 $(\mathbb{R}^2, \|\cdot\|_\infty)$ 위에서 완벽한 $0.5$-축약 사상입니다.
2. **참 고정점 $V^*$**: $(I - 0.5 P) V^* = r$, 즉 $\begin{pmatrix} 0.7 & -0.2 \\ -0.1 & 0.6 \end{pmatrix} V^* = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$ 을 풀면 $V^* = \begin{pmatrix} 1.5 \\ 0.25 \end{pmatrix}$ 를 얻습니다.
3. **초기값 $V_0 = (0, 0)^\top$ 에서 3회 반복**:
   - $V_1 = T(V_0) = \begin{pmatrix} 1 \\ 0 \end{pmatrix} \implies \|V_1 - V^*\|_\infty = \max(|-0.5|, |-0.25|) = 0.5$
   - $V_2 = T(V_1) = \begin{pmatrix} 1 \\ 0 \end{pmatrix} + 0.5 \begin{pmatrix} 0.6 \\ 0.2 \end{pmatrix} = \begin{pmatrix} 1.3 \\ 0.1 \end{pmatrix} \implies \|V_2 - V^*\|_\infty = 0.2$
   - $V_3 = T(V_2) = \begin{pmatrix} 1 \\ 0 \end{pmatrix} + 0.5 \begin{pmatrix} 0.82 \\ 0.34 \end{pmatrix} = \begin{pmatrix} 1.41 \\ 0.17 \end{pmatrix} \implies \|V_3 - V^*\|_\infty = 0.09$

초기 오차 $\|V_0 - V^*\|_\infty = 1.5$ 에 대해 $k = 1, 2, 3$ 의 실제 오차 $0.5,\; 0.2,\; 0.09$ 는 이론 상계 $\gamma^k \|V_0 - V^*\|_\infty = 0.75,\; 0.375,\; 0.1875$ 아래에서 매 스텝 안정적으로 $0$ 에 다가갑니다.

<figure markdown>
![벨만 반복점과 고정점을 둘러싼 줄어드는 정사각형, 오차의 로그 그래프](images/05-bellman-contraction.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> $L_\infty$ 공이 절반씩 줄어드는 벨만 반복</span>

왼쪽은 $V^*=(1.5,\,0.25)$ 를 중심으로 반지름 $\gamma^k\cdot 1.5$ 인 $L_\infty$ 공(정사각형)을 그린 것입니다. $V_k$ 는 항상 $k$ 번째 정사각형 안에 있습니다. 오른쪽 로그 축에서 실제 오차 $0.5,\ 0.2,\ 0.09$ 는 상계 $0.75,\ 0.375,\ 0.1875$ 아래에 있습니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **강화 학습의 벨만 연산자와 치명적 삼중주(Deadly Triad)**: [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md)의 정책 평가 연산자 $\mathcal{T}^\pi$ 와 최적 벨만 연산자 $\mathcal{T}^*$ 는 모두 유계 가치 함수 공간 $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$ 위의 $\gamma$-축약 사상입니다. 따라서 테이블형(tabular) RL에서는 초기화와 무관하게 기하적 수렴율 $\gamma^k$ 로 유일한 해 $V^*$ 에 도달합니다. 그러나 [함수 근사](../../ai/rl/09-function-approximation.md)와 [오프-폴리시 근사](../../ai/rl/10-off-policy-approximation.md) 단계로 넘어가면, 함수 근사 투영 연산자 $\Pi$ 는 $L_2$ 가중 노름에서는 비확장($\le 1$)이지만 벨만 연산자가 축약인 $L_\infty$ 노름에서는 확장을 일으킬 수 있어 합성 연산자 $\Pi \mathcal{T}$ 가 **더 이상 축약 사상이 아니게 되고** 발산(Baird's counterexample)이 발생할 수 있습니다.
2. **강볼록 함수 위 경사 하강법의 선형 수렴**: [최적화](../../ai/d2l/09-optimization.md)와 [볼록 최적화](../convex-optimization/index.md)에서 $\mu$-강볼록($\mu > 0$)이고 $L$-평활인 손실 함수 $f$ 의 경사 하강법 스텝 $T(w) = w - \eta \nabla f(w)$ 는 학습률 $0 < \eta < \frac{2}{L}$ 일 때 유클리드 노름 $\|\cdot\|_2$ 에서 상수 $\gamma = \max(|1 - \eta\mu|, |1 - \eta L|) < 1$ 인 축약 사상입니다. 바나흐 고정점 정리에 의해 경사 하강법은 유일한 전역 최솟값 $w^*$ 로 기하적 수렴율 $\gamma^k$ 로 수렴합니다.
3. **순환 신경망(RNN)·심층 평형 모델(DEQ)과 미분방정식**: [순환 신경망](../../ai/d2l/06-rnn.md)에서 은닉 상태 업데이트 $h_{t+1} = \sigma(W_h h_t + W_x x + b)$ 의 야코비안 노름 $\|J\| < 1$ 이면 은닉 상태가 안정된 평형점으로 수렴하며(반대로 $> 1$ 이면 기울기 폭발), 상미분방정식 $y'(t) = f(t, y(t))$ 의 해의 존재·유일성을 보이는 피카르-린델뢰프(Picard–Lindelöf) 정리는 연속 함수 공간 $(C([a, b]), \|\cdot\|_\infty)$ 위에서 적분 연산자 $T(y)(t) = y_0 + \int_{t_0}^t f(s, y(s))\,ds$ 가 $\gamma$-축약 사상임을 바나흐 고정점 정리로 증명한 대표적 응용입니다([미분방정식](../differential-equations/index.md)).

---

## 정리

- **$\gamma$-축약 사상**: 거리 공간 $(X, d)$ 에서 $d(T(x), T(y)) \le \gamma\,d(x, y)$ ($\gamma \in [0, 1)$) 를 만족하는 사상으로, 단순히 거리를 줄이는 것($< 1$)보다 강한 **균일 축약 비율 $\gamma < 1$** 이 필수입니다.
- **바나흐 고정점 정리**: 공집합이 아닌 **완비 거리 공간** 위의 $\gamma$-축약 사상은 항상 **유일한 고정점** $x^*$ 를 가지며, 임의의 출발점 $x_0$ 에서 시작한 반복 $x_{k+1} = T(x_k)$ 은 $x^*$ 로 반드시 수렴합니다.
- **기하적 수렴율과 오차 한계**: 오차는 $d(x_k, x^*) \le \gamma^k d(x_0, x^*)$ 및 $d(x_k, x^*) \le \frac{\gamma^k}{1-\gamma} d(x_1, x_0)$ 속도로 줄어들며, $\gamma$ 가 $1$ 에 가까워질수록 목표 정밀도 $\varepsilon$ 도달에 필요한 스텝 수가 $\frac{1}{1-\gamma}\ln\frac{1}{\varepsilon}$ 에 비례해 증가합니다.

다음 장인 [6. AI와 강화 학습의 핵심 부등식](06-key-inequalities.md)에서는 해석학과 확률론의 중심을 이루는 코시-슈바르츠·젠센·호프딩 부등식을 다룹니다. 수치 고정점 반복의 부동소수점 오차와 뉴턴 방법은 [수치해석](../numerical-analysis/index.md)에서, 함수열 자체의 균등 수렴과 바나흐 공간 응용은 [7. 함수열의 수렴과 해석학의 AI 연결](07-function-sequences-convergence.md)에서 이어서 살펴볼 수 있습니다.
