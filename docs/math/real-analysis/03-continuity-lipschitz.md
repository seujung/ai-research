---
title: 3. 연속성과 립시츠 연속, 평활도
tags: [math, real-analysis]
---

# 3. 연속성과 립시츠 연속, 평활도

[2. 수열의 극한과 급수 수렴](02-sequences-series.md)에서는 이산적인 인덱스 $n = 1, 2, 3, \dots$ 를 따라 움직이는 수열의 극한을 다루었습니다. 이번 장에서는 이 개념을 연속적인 입력 $x \in \mathbb{R}$ (또는 $\mathbb{R}^d$)을 받는 **함수 $f$** 로 확장합니다.

"입력이 조금 변하면 출력도 조금만 변한다"는 성질은 단순한 연속성(continuity)에서 출발해, 구간 전체에서 변화율을 일률적으로 통제하는 **균등 연속(uniform continuity)**, 입력 변화량에 비례해 출력 변화량을 직접 묶어 두는 **$L$-립시츠 연속($L$-Lipschitz continuity)**, 그리고 기울기의 변화율까지 제한하는 **$L$-평활도($L$-smoothness)** 로 단계적으로 강해집니다. 현대 딥러닝의 경사하강법 수렴 증명, 학습률 선택($\eta \le 1/L$), 스펙트럼 정규화와 적대적 강건성 분석은 모두 이 립시츠 상수와 평활도 개념 위에서 전개됩니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* (Vol. I) — Chapter 3: Continuous Functions & Chapter 4: The Derivative (공식 홈페이지 및 무료 PDF: <https://www.jirka.org/analysis/>)

---

## 1. 함수의 극한과 연속성 ($\varepsilon$-$\delta$ 정의)

### 1.1 함수의 극한과 연속의 $\varepsilon$-$\delta$ 정의

집합 $S \subseteq \mathbb{R}$ 에서 정의된 함수 $f : S \to \mathbb{R}$ 를 생각해 봅시다. 점 $c$ (집합 $S$ 의 극한점) 근처에서 $f(x)$ 가 $L$ 에 한없이 가까워진다는 말은 다음과 같이 $\varepsilon$-$\delta$ 언어로 정의합니다.

**정의 (함수의 극한)**: $x$ 가 $c$ 에 한없이 가까워질 때 $f(x)$ 의 극한이 $L$ 이다($\lim_{x \to c} f(x) = L$)라는 것은, 임의의 $\varepsilon > 0$ 에 대하여 적당한 $\delta > 0$ 이 존재하여 다음이 성립함을 뜻합니다.

$$
x \in S,\quad 0 < |x - c| < \delta \implies |f(x) - L| < \varepsilon
$$

극한에서는 $x = c$ 에서의 값 $f(c)$ 를 묻지 않고($0 < |x - c|$), $c$ 주변의 극한값 $L$ 만 봅니다. 반면 **연속성(continuity)** 은 주변의 극한값과 그 점에서의 실제 함숫값 $f(c)$ 가 정확히 일치하는 성질입니다.

**정의 (점 $c$ 에서의 연속)**: 함수 $f : S \to \mathbb{R}$ 가 점 $c \in S$ 에서 **연속(continuous)** 이라는 것은, 임의의 $\varepsilon > 0$ 에 대하여 적당한 $\delta > 0$ 이 존재하여 다음이 성립함을 뜻합니다.

$$
x \in S,\quad |x - c| < \delta \implies |f(x) - f(c)| < \varepsilon
$$

모든 $c \in S$ 에서 연속이면 $f$ 를 $S$ 위의 **연속 함수**라 부릅니다.

### 1.2 수열을 이용한 연속 판정법

함수의 연속성은 [2장](02-sequences-series.md)의 수열 극한과 일대일로 연결됩니다. 어떤 점 $c \in S$ 에서 $f$ 가 연속일 필요충분조건은, $c$ 로 수렴하는 **모든** 수열 $\{x_n\} \subset S$ 에 대해 함숫값 수열 $\{f(x_n)\}$ 이 $f(c)$ 로 수렴하는 것입니다.

$$
f \text{가 } c \text{에서 연속} \iff \Big(\forall \{x_n\} \subset S,\ \lim_{n \to \infty} x_n = c \implies \lim_{n \to \infty} f(x_n) = f(c)\Big)
$$

이 판정법은 두 가지 이유로 매우 유용합니다. 첫째, 연속 함수끼리 더하고 곱하고 합성해도 연속임이 수열의 극한 대수 법칙으로 즉시 증명됩니다. 둘째, 특정 점 $c$ 로 수렴하지만 $f(x_n) \not\to f(c)$ 인 수열 하나만 찾으면 **불연속**임을 바로 반증할 수 있습니다.

??? note "수식 배경과 전개: $\varepsilon$-$\delta$ 정의와 수열 연속성의 동치성"

    **1단계: ($\implies$) $\varepsilon$-$\delta$ 연속이면 수열 연속이다**

    $f$ 가 $c$ 에서 $\varepsilon$-$\delta$ 연속이라 가정하고, $x_n \to c$ 인 임의의 수열 $\{x_n\} \subset S$ 를 잡읍시다. 우리가 보일 목표는 $f(x_n) \to f(c)$ 입니다.

    1. 임의의 $\varepsilon > 0$ 이 주어졌다고 합시다.
    2. $f$ 의 연속성에 의해 $|x - c| < \delta \implies |f(x) - f(c)| < \varepsilon$ 을 만족하는 $\delta > 0$ 이 존재합니다.
    3. 이제 $x_n \to c$ 의 정의에서 $\delta$ 를 허용 오차로 투입하면, 적당한 $N \in \mathbb{N}$ 이 존재해 $n \ge N \implies |x_n - c| < \delta$ 가 성립합니다.
    4. 따라서 모든 $n \ge N$ 에 대해 $|f(x_n) - f(c)| < \varepsilon$ 이 되어 $f(x_n) \to f(c)$ 가 증명됩니다.

    **2단계: ($\Longleftarrow$) 수열 연속이면 $\varepsilon$-$\delta$ 연속이다 (대우 증명)**

    만약 $f$ 가 $c$ 에서 $\varepsilon$-$\delta$ 연속이 **아니라면**, 정의의 부정(negation)에 따라 어떤 고정된 나쁜 $\varepsilon_0 > 0$ 이 존재하여, **아무리 작은 $\delta > 0$ 을 잡아도** $|x - c| < \delta$ 이면서 $|f(x) - f(c)| \ge \varepsilon_0$ 인 점 $x \in S$ 가 존재합니다.

    이제 $\delta = 1, \frac{1}{2}, \frac{1}{3}, \dots, \frac{1}{n}$ 을 차례로 대입해 조건을 깨는 점 $x_n \in S$ 를 하나씩 뽑읍시다.

    $$
    |x_n - c| < \frac{1}{n}, \qquad |f(x_n) - f(c)| \ge \varepsilon_0
    $$

    그러면 $x_n \to c$ 이지만 $f(x_n)$ 은 $f(c)$ 로 수렴하지 못하므로 수열 연속성도 거짓이 됩니다. 대우가 참이므로 두 정의는 완전히 동치입니다.

---

## 2. 닫힌 구간 위 연속 함수의 핵심 정리: 최대·최소와 중간값 정리

정의역이 열린 구간 $(0, 1)$ 이면 연속 함수라도 최댓값이나 최솟값을 갖지 못할 수 있습니다(예: $f(x) = 1/x$ 은 $(0, 1)$ 에서 유계조차 아님). 그러나 정의역이 양 끝점을 포함하는 **닫힌 유계 구간 $[a, b]$** 이라면 연속 함수는 두 가지 강력한 전역 성질을 보장받습니다.

### 2.1 최대·최소 정리 (Extreme Value Theorem)

**정리 (최대·최소 정리)**: 닫힌 유계 구간 $[a, b]$ 에서 연속인 함수 $f : [a, b] \to \mathbb{R}$ 는 반드시 유계이며, 구간 $[a, b]$ 안에서 **최댓값과 최솟값을 실제로 달성**합니다. 즉, 모든 $x \in [a, b]$ 에 대해 다음을 만족하는 점 $x_{\min}, x_{\max} \in [a, b]$ 가 존재합니다.

$$
f(x_{\min}) \le f(x) \le f(x_{\max})
$$

이 정리는 최적화 문제에서 "해(minimizer)가 실제로 존재하는가?"를 보장하는 가장 기초적인 정리입니다. 유계 닫힌 집합(콤팩트 집합) 위에서 연속 손실 함수를 최소화할 때는 $\inf f(x)$ 가 허공에 떠 있지 않고 실제 파라미터 $x_{\min}$ 에서 달성됩니다.

### 2.2 중간값 정리 (Intermediate Value Theorem, IVT)

연속 함수는 그래프를 중간에 끊지 않고 그릴 수 있으므로, 두 높이를 지날 때 그 사이의 모든 높이도 반드시 한 번 이상 지나갑니다.

**정리 (중간값 정리)**: 함수 $f : [a, b] \to \mathbb{R}$ 가 연속이고 $f(a) \neq f(b)$ 라 합시다. $f(a)$ 와 $f(b)$ 사이의 임의의 값 $y$ 에 대하여, $f(c) = y$ 를 만족하는 점 $c \in (a, b)$ 가 적어도 하나 존재합니다.

특히 $f(a)$ 와 $f(b)$ 의 부호가 반대($f(a) f(b) < 0$)이면 방정식 $f(c) = 0$ 의 실근 $c \in (a, b)$ 가 반드시 존재합니다(볼차노 정리).

중간값 정리는 **이분법(bisection method)** 이라는 수치 해법의 이론적 보증서입니다. 구간 양 끝의 부호가 다르면 중점 $m = \frac{a+b}{2}$ 의 부호를 검사해 부호가 다른 반쪽 구간만 남기는 과정을 반복하면, 구간 길이 $(b-a)/2^n \to 0$ 이 되어 근으로 수렴합니다.

??? note "수식 배경과 전개: 중간값 정리의 완비성 기반 증명 (상한 집합 구성)"

    $f(a) < y < f(b)$ 인 경우만 보여도 충분합니다($f(a) > y > f(b)$ 인 경우는 $-f$ 에 적용하면 됩니다).

    **1단계: $y$ 보다 작은 함숫값을 갖는 마지막 경계 $c$ 잡기**

    다음 부분집합 $S \subseteq [a, b]$ 를 정의합시다.

    $$
    S = \{x \in [a, b] : f(x) < y\}
    $$

    $f(a) < y$ 이므로 $a \in S$ (공집합이 아님)이고, 모든 $x \in S$ 가 $x \le b$ 이므로 위로 유계입니다. 실수의 완비성 공리에 의해 상한 $c = \sup S \in [a, b]$ 가 존재합니다. 이제 $f(c) = y$ 임을 보이기 위해 $f(c) < y$ 도 불가능하고 $f(c) > y$ 도 불가능함을 확인합니다.

    **2단계: $f(c) < y$ 이면 모순이다**

    만약 $f(c) < y$ 라면 $c < b$ ($f(b) > y$ 이므로 $c \neq b$)이고, $\varepsilon = y - f(c) > 0$ 으로 두면 $f$ 의 연속성에 의해 $|x - c| < \delta \implies |f(x) - f(c)| < \varepsilon$ 인 $\delta > 0$ 이 존재합니다. 그러면 $c$ 바로 오른쪽 점 $x_0 = \min\left\{b, c + \frac{\delta}{2}\right\} > c$ 에 대해서도 $f(x_0) < f(c) + \varepsilon = y$ 가 성립해 $x_0 \in S$ 가 됩니다. 이는 $c$ 가 $S$ 의 상계라는 사실에 모순입니다.

    **3단계: $f(c) > y$ 이면 모순이다**

    만약 $f(c) > y$ 라면 $c > a$ 이고, $\varepsilon = f(c) - y > 0$ 에 대응하는 $\delta > 0$ 구간 $(c - \delta, c + \delta)$ 안의 모든 점 $x$ 에 대해 $f(x) > f(c) - \varepsilon = y$ 가 성립합니다. 즉, $(c - \delta, c]$ 에는 $S$ 의 원소가 하나도 없으므로 $c - \delta$ 도 $S$ 의 상계가 되어 $c$ 가 **최소 상계(상한)** 라는 사실에 모순입니다.

    결국 남는 유일한 가능성은 $f(c) = y$ 뿐입니다.

---

## 3. 균등 연속과 립시츠 연속 ($L$-Lipschitz Continuity)

점별 연속성에서는 허용 오차 $\varepsilon$ 이 같더라도 **위치 $c$ 에 따라 필요한 $\delta$ 가 계속 달라질 수 있습니다**. 예를 들어 $f(x) = x^2$ 은 $\mathbb{R}$ 전체에서 연속이지만, $x$ 가 매우 큰 곳에서는 그래프가 가팔라져서 같은 출력 오차 $\varepsilon$ 을 유지하려면 $\delta$ 를 한없이 작게 줄여야 합니다.

### 3.1 균등 연속 (Uniform Continuity)

어느 위치에서든 똑같은 잣대 $\delta$ 하나로 출력 변화를 $\varepsilon$ 이내로 제어할 수 있다면 이를 **균등 연속**이라 부릅니다.

**정의 (균등 연속)**: 함수 $f : S \to \mathbb{R}$ 가 $S$ 위에서 **균등 연속(uniformly continuous)** 이라는 것은, 임의의 $\varepsilon > 0$ 에 대하여 **위치 $x, y$ 와 무관하게** 오직 $\varepsilon$ 에만 의존하는 $\delta > 0$ 이 존재하여 다음이 성립함을 뜻합니다.

$$
\forall x, y \in S,\quad |x - y| < \delta \implies |f(x) - f(y)| < \varepsilon
$$

- **하이네-칸토어 정리(Heine–Cantor Theorem)**: 닫힌 유계 구간 $[a, b]$ 에서 연속인 함수는 **자동으로 균등 연속**입니다.
- 반면 열린 구간 $(0, 1)$ 위의 $f(x) = 1/x$ 나 무한 구간 $\mathbb{R}$ 위의 $f(x) = x^2$ 은 연속이지만 균등 연속이 아닙니다.

### 3.2 $L$-립시츠 연속 ($L$-Lipschitz Continuity)

균등 연속에서 한 걸음 더 나아가, $\delta$ 를 단순히 "존재한다" 수준이 아니라 **$\varepsilon$ 에 정비례하도록 ($\delta = \varepsilon / L$)** 고정할 수 있으면 함수의 가파름 자체가 전역 상수 $L$ 로 제한됩니다. 이것이 바로 **$L$-립시츠 연속**입니다.

**정의 ($L$-립시츠 연속)**: 함수 $f : S \to \mathbb{R}$ (또는 벡터 공간 $f : \mathbb{R}^d \to \mathbb{R}^m$)에 대해, 모든 $x, y \in S$ 에서 다음 부등식을 만족하는 상수 $L \ge 0$ 이 존재하면 $f$ 를 **$L$-립시츠 연속**이라 하며, 가능한 최소의 $L$ 을 **립시츠 상수(Lipschitz constant)** 라 부릅니다.

$$
|f(x) - f(y)| \le L\,|x - y| \qquad (\text{다변량: } \|f(\mathbf{x}) - f(\mathbf{y})\| \le L\,\|\mathbf{x} - \mathbf{y}\|)
$$

기하학적으로 $L$-립시츠 연속은 함수 그래프 위의 어떤 두 점을 이어도 **할선의 기울기 절댓값이 $L$ 을 넘지 않는다**($\left|\frac{f(x) - f(y)}{x - y}\right| \le L$)는 뜻입니다.

연속성 계층은 다음과 같은 엄격한 포함 관계를 이룹니다.

$$
\text{유계 도함수}(|f'| \le L) \implies L\text{-립시츠 연속} \implies \text{균등 연속} \implies \text{점별 연속}
$$

각 화살표의 **역은 성립하지 않습니다**.
- $f(x) = |x|$ 는 $x = 0$ 에서 미분 불가능하지만 $| |x| - |y| | \le |x - y|$ 이므로 $1$-립시츠 연속입니다.
- $f(x) = \sqrt{x}$ 는 닫힌 구간 $[0, 1]$ 에서 연속이므로 하이네-칸토어 정리에 의해 균등 연속이지만, $x = 0$ 근처에서 접선의 기울기가 $\frac{1}{2\sqrt{x}} \to \infty$ 로 발산하므로 어떤 $L$ 을 잡아도 립시츠 연속이 아닙니다.

<figure markdown>
![시그모이드 그래프를 가두는 원뿔과 제곱근 함수가 직선을 넘어서는 그림](images/03-lipschitz-cone.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 립시츠 조건의 기하: 원뿔 안에 놓인 그래프</span>

왼쪽은 시그모이드 그래프 위의 두 점에 기울기 $\pm\frac{1}{4}$ 인 원뿔을 세운 그림입니다(상수 $\frac{1}{4}$ 은 5절 예제 3에서 구합니다). 그래프는 어느 원뿔에서도 색칠한 영역을 벗어나지 않습니다. 오른쪽의 $\sqrt{x}$ 는 $x<1/L^2$ 에서 직선 $y=Lx$ 위로 올라가므로 어떤 $L$ 로도 가둘 수 없습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 평균값 정리로 도함수 상한과 립시츠 상수 연결하기"

    **1단계: 평균값 정리(Mean Value Theorem)로부터 립시츠 상수 얻기**

    함수 $f$ 가 열린 구간 $(a, b)$ 에서 미분 가능하고 도함수가 $|f'(x)| \le L$ 로 유계라고 합시다. 임의의 서로 다른 두 점 $x, y \in (a, b)$ ($x < y$) 에 대해 라그랑주의 평균값 정리를 적용하면, 두 점 사이에 적당한 $\xi \in (x, y)$ 가 존재하여 다음이 성립합니다.

    $$
    \frac{f(y) - f(x)}{y - x} = f'(\xi)
    $$

    양변에 절댓값을 취하고 $|f'(\xi)| \le L$ 을 적용하면 즉시 $L$-립시츠 조건을 얻습니다.

    $$
    |f(y) - f(x)| = |f'(\xi)|\,|y - x| \le L\,|y - x|
    $$

    다변수 스칼라 함수 $f : \mathbb{R}^d \to \mathbb{R}$ 에 대해서도 두 점 $\mathbf{x}, \mathbf{y}$ 를 잇는 선분 위에서 $\phi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ 에 1차원 평균값 정리와 코시-슈바르츠 부등식을 적용하면, 모든 $\mathbf{z}$ 에서 $\|\nabla f(\mathbf{z})\|_2 \le L$ 일 때 $f$ 가 $L$-립시츠 연속임이 그대로 성립합니다.

    **2단계: 왜 $f(x) = \sqrt{x}$ 는 $[0, 1]$ 에서 립시츠 연속이 아닌가?**

    만약 $\sqrt{x}$ 가 $[0, 1]$ 에서 $L$-립시츠 연속이라면 $y = 0$ 을 대입했을 때 모든 $x \in (0, 1]$ 에 대해 다음이 성립해야 합니다.

    $$
    |\sqrt{x} - \sqrt{0}| \le L |x - 0| \iff \sqrt{x} \le L x \iff L \ge \frac{1}{\sqrt{x}}
    $$

    $x \to 0^+$ 일 때 $\frac{1}{\sqrt{x}} \to \infty$ 이므로 모든 $x \in (0, 1]$ 을 동시에 감당할 유한한 상수 $L$ 은 존재하지 않습니다.

---

## 4. $L$-평활(Smooth) 함수와 기울기 상한

최적화 문헌과 딥러닝 논문에서 초심자가 가장 혼동하기 쉬운 용어가 **"$L$-립시츠($L$-Lipschitz)"** 와 **"$L$-평활($L$-smooth)"** 입니다. 둘 다 알파벳 $L$ 을 쓰지만, **$f$ 자체가 립시츠인지** 아니면 **기울기 $\nabla f$ 가 립시츠인지**가 결정적으로 다릅니다!

- **$G$-립시츠 연속($G$-Lipschitz continuous)**: 함숫값의 변화가 제한됩니다($|f(\mathbf{x}) - f(\mathbf{y})| \le G\|\mathbf{x} - \mathbf{y}\|_2$, 즉 $\|\nabla f(\mathbf{x})\|_2 \le G$). 예: $f(x) = |x|$ 는 $1$-립시츠이지만 $0$ 에서 꺾여 있어 평활하지 않습니다.
- **$L$-평활($L$-smooth)**: **기울기(gradient) $\nabla f$ 가 $L$-립시츠 연속**인 함수입니다. 즉, 꺾인 점 없이 기울기가 급격히 변하지 않는 매끄러운 함수입니다.

**정의 ($L$-평활 함수, $L$-Smoothness)**: 미분 가능한 함수 $f : \mathbb{R}^d \to \mathbb{R}$ 가 다음을 만족하면 **$L$-평활($L$-smooth)** 이라 부릅니다.

$$
\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\|_2 \le L\,\|\mathbf{x} - \mathbf{y}\|_2 \qquad (\forall \mathbf{x}, \mathbf{y} \in \mathbb{R}^d)
$$

만약 $f$ 가 두 번 연속 미분 가능($C^2$)하다면, $L$-평활 조건은 헤시안 행렬(Hessian) $\nabla^2 f(\mathbf{x})$ 의 스펙트럼 노름(최대 고윳값 절댓값)이 $L$ 이하라는 조건과 완전히 동치입니다.

$$
\|\nabla^2 f(\mathbf{x})\|_2 \le L \quad \Longleftrightarrow \quad -L I \preceq \nabla^2 f(\mathbf{x}) \preceq L I \qquad (\forall \mathbf{x} \in \mathbb{R}^d)
$$

### 4.1 이차 상한 부등식 (Quadratic Upper Bound / Descent Lemma)

$L$-평활 함수가 최적화에서 절대적인 지위를 차지하는 이유는, 임의의 기준점 $\mathbf{x}$ 에서 함수 $f$ 전체를 **곡률 $L$ 인 이차 포물선으로 위에서 덮어 버릴 수 있기 때문**입니다.

**정리 (이차 상한 부등식 / Descent Lemma)**: $f : \mathbb{R}^d \to \mathbb{R}$ 가 $L$-평활이면 모든 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ 에 대하여 다음이 성립합니다.

$$
f(\mathbf{y}) \le f(\mathbf{x}) + \langle \nabla f(\mathbf{x}),\, \mathbf{y} - \mathbf{x} \rangle + \frac{L}{2}\,\|\mathbf{y} - \mathbf{x}\|_2^2
$$

이 부등식에 경사하강법 스텝 $\mathbf{y} = \mathbf{x} - \eta \nabla f(\mathbf{x})$ 를 대입해 봅시다. $\mathbf{y} - \mathbf{x} = -\eta \nabla f(\mathbf{x})$ 이므로 다음을 얻습니다.

$$
f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta \|\nabla f(\mathbf{x})\|_2^2 + \frac{L \eta^2}{2}\|\nabla f(\mathbf{x})\|_2^2 = f(\mathbf{x}) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x})\|_2^2
$$

우변의 감소폭 $\eta\left(1 - \frac{L\eta}{2}\right)$ 은 $\eta$ 에 대한 이차함수이며, **$\eta = \frac{1}{L}$ 일 때 최댓값 $\frac{1}{2L}$ 을 달성**합니다!

$$
\eta = \frac{1}{L} \implies f\left(\mathbf{x} - \frac{1}{L}\nabla f(\mathbf{x})\right) \le f(\mathbf{x}) - \frac{1}{2L}\|\nabla f(\mathbf{x})\|_2^2
$$

반대로 $0 < \eta < \frac{2}{L}$ 범위 밖($\eta \ge \frac{2}{L}$)으로 스텝을 크게 잡으면 $1 - \frac{L\eta}{2} \le 0$ 이 되어 손실이 오히려 증가하거나 진동·발산할 수 있습니다. 이것이 경사하강법에서 "최대 허용 학습률은 $2/L$, 안전한 최적 고정 학습률은 $1/L$"이라는 공식의 정확한 수학적 근원입니다.

<figure markdown>
![소프트플러스 함수와 이차 상계, 이차 하계, 접선](images/03-quadratic-upper-bound.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 이차 상계와 $\eta=1/L$ 스텝</span>

$f(y)=\ln(1+e^{y})$ 는 도함수가 시그모이드이므로 $L=\frac{1}{4}$ 로 평활합니다. 기준점 $x=1$ 에서 그린 이차 상계와 하계 사이에 그래프 전체가 놓입니다. 상계의 최솟점 $y\approx -1.924$ 가 $\eta=1/L$ 스텝의 도착점이고, 실제 값 $0.136$ 은 상계 값 $0.244$ 보다 작습니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 기울기 립시츠 조건에서 이차 상한 부등식(Descent Lemma) 유도"

    **1단계: 선분 위에서 미적분학의 기본정리 적용하기**

    두 점 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ 를 잇는 매개변수 직선 $\gamma(t) = \mathbf{x} + t(\mathbf{y} - \mathbf{x})$ ($0 \le t \le 1$) 를 생각합시다. 합성함수 $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ 는 $g(0) = f(\mathbf{x})$, $g(1) = f(\mathbf{y})$ 를 만족하며, 연쇄 법칙에 의해 도함수는 다음과 같습니다.

    $$
    g'(t) = \langle \nabla f(\mathbf{x} + t(\mathbf{y} - \mathbf{x})),\ \mathbf{y} - \mathbf{x} \rangle
    $$

    미적분학의 기본정리에 의해 $f(\mathbf{y}) - f(\mathbf{x}) = g(1) - g(0) = \int_0^1 g'(t)\,dt$ 입니다.

    **2단계: 기준 기울기 $\nabla f(\mathbf{x})$ 를 빼고 코시-슈바르츠 부등식 쓰기**

    양변에서 1차 테일러 근사 항 $\langle \nabla f(\mathbf{x}), \mathbf{y} - \mathbf{x} \rangle = \int_0^1 \langle \nabla f(\mathbf{x}), \mathbf{y} - \mathbf{x} \rangle\,dt$ 를 빼고 절댓값을 취합니다.

    $$
    \begin{aligned}
    \left| f(\mathbf{y}) - f(\mathbf{x}) - \langle \nabla f(\mathbf{x}), \mathbf{y} - \mathbf{x} \rangle \right| &= \left| \int_0^1 \langle \nabla f(\mathbf{x} + t(\mathbf{y} - \mathbf{x})) - \nabla f(\mathbf{x}),\ \mathbf{y} - \mathbf{x} \rangle\,dt \right| \\
    &\le \int_0^1 \left| \langle \nabla f(\mathbf{x} + t(\mathbf{y} - \mathbf{x})) - \nabla f(\mathbf{x}),\ \mathbf{y} - \mathbf{x} \rangle \right|\,dt
    \end{aligned}
    $$

    내적에 코시-슈바르츠 부등식($|\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\|_2 \|\mathbf{v}\|_2$)과 기울기의 $L$-립시츠 조건을 차례로 대입합니다.

    $$
    \begin{aligned}
    &\le \int_0^1 \|\nabla f(\mathbf{x} + t(\mathbf{y} - \mathbf{x})) - \nabla f(\mathbf{x})\|_2 \,\|\mathbf{y} - \mathbf{x}\|_2\,dt \\
    &\le \int_0^1 \Big(L\,\|t(\mathbf{y} - \mathbf{x})\|_2\Big)\,\|\mathbf{y} - \mathbf{x}\|_2\,dt \\
    &= L\,\|\mathbf{y} - \mathbf{x}\|_2^2 \int_0^1 t\,dt = \frac{L}{2}\,\|\mathbf{y} - \mathbf{x}\|_2^2
    \end{aligned}
    $$

    **3단계: 위아래 이차 경계 완성**

    절댓값을 풀면 이차 상한뿐만 아니라 이차 하한까지 동시에 얻습니다.

    $$
    f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y} - \mathbf{x} \rangle - \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|_2^2 \le f(\mathbf{y}) \le f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y} - \mathbf{x} \rangle + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|_2^2
    $$

    즉, $L$-평활 함수는 1차 접선 평면으로부터의 이탈 오차가 최대 $\frac{L}{2}\|\mathbf{y} - \mathbf{x}\|_2^2$ 로 제어되는 함수입니다.

---

## 5. 구체적 수치 예제

### 예제 1: 중간값 정리와 이분법 근 찾기

연속 함수 $f(x) = x^3 - x - 2$ 의 근이 구간 $[1, 2]$ 에 존재함을 보이고 이분법으로 3단계 근사해 봅시다.

- $f(1) = 1 - 1 - 2 = -2 < 0$
- $f(2) = 8 - 2 - 2 = +4 > 0$

$f$ 는 다항식이므로 $[1, 2]$ 에서 연속이고 부호가 반대이므로 중간값 정리에 의해 $(1, 2)$ 안에 근 $c$ 가 존재합니다. 중점 $m = \frac{a+b}{2}$ 을 차례로 점검합시다.

1. **1단계**: $m_1 = 1.5$, $f(1.5) = 3.375 - 1.5 - 2 = -0.125 < 0$ $\implies$ 근은 $[1.5,\ 2]$ 에 있음.
2. **2단계**: $m_2 = 1.75$, $f(1.75) = 5.359375 - 1.75 - 2 = +1.609375 > 0$ $\implies$ 근은 $[1.5,\ 1.75]$ 에 있음.
3. **3단계**: $m_3 = 1.625$, $f(1.625) = 4.291016 - 1.625 - 2 = +0.666016 > 0$ $\implies$ 근은 $[1.5,\ 1.625]$ 에 있음.

단 3번의 평가만으로 근의 위치를 폭 $1.0$ 에서 $0.125$ 로 좁혔습니다(실제 근은 $c \approx 1.52138$).

### 예제 2: 이차 함수의 평활도 상수 $L$ 과 학습률 $\eta$ 별 경사하강법

$f(x) = 2x^2 - 2x + 2.5$ 의 최솟값은 $f'(x) = 4x - 2 = 0 \implies x^* = 0.5$ ($f(0.5) = 2.0$) 입니다. 2차 도함수는 $f''(x) = 4$ 로 일정하므로, 임의의 $x, y$ 에 대해 $|f'(x) - f'(y)| = 4|x - y|$ 이며 따라서 $f$ 는 **$L = 4$-평활** 함수입니다. (반면 정의역이 $\mathbb{R}$ 전체라면 $|f'(x)| = |4x - 2| \to \infty$ 이므로 $f$ 자체는 전역 립시츠 연속이 아닙니다!)

출발점 $x_0 = 2.0$ ($f(2.0) = 6.5$, $f'(2.0) = 6$) 에서 학습률 $\eta$ 를 다르게 두고 $x_{t+1} = x_t - \eta f'(x_t) = (1 - 4\eta)x_t + 2\eta$ 를 계산해 봅시다.

| 학습률 $\eta$ | 이론 기준 ($1/L = 0.25$, $2/L = 0.50$) | $x_1$ | $x_2$ | $x_3$ | 거동 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $\eta = 0.10$ | $\eta < 1/L$ (안전, 느림) | $1.40$ | $1.04$ | $0.824$ | $0.5$ 로 단조 수렴 |
| $\eta = 0.25$ | $\eta = 1/L$ (이론 최적) | $0.50$ | $0.50$ | $0.50$ | **1스텝 만에 정확히 수렴** |
| $\eta = 0.45$ | $1/L < \eta < 2/L$ (진동 수렴) | $-0.70$ | $1.46$ | $-0.268$ | 부호가 뒤집히며 수렴 ($\|1-4\eta\| = 0.8$) |
| $\eta = 0.55$ | $\eta > 2/L$ (발산) | $-1.30$ | $2.66$ | $-2.092$ | 진폭이 매 스텝 $1.2$ 배 커지며 발산 |

<figure markdown>
![이차 함수 위에서 학습률에 따라 달라지는 경사하강법 궤적](images/03-gd-learning-rates.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 학습률에 따른 경사하강법의 네 가지 거동</span>

왼쪽은 $x_0=2$ 에서 출발한 반복점을 함수 그래프 위에 찍은 것입니다. $\eta=0.10$ 은 한쪽에서 내려가고, $\eta=0.55$ 는 좌우로 튀며 점점 높이 올라갑니다. 오른쪽은 표의 네 학습률에 대한 $x_t$ 를 8스텝까지 그린 것입니다.
</figcaption>
</figure>

또한 $x_0 = 2.0$, $y = 1.0$ 에서 Descent Lemma 를 직접 검산하면:
- 우변 상한: $f(2) + f'(2)(1 - 2) + \frac{4}{2}(1 - 2)^2 = 6.5 + 6(-1) + 2(1) = 2.5$
- 실제 함숫값: $f(1) = 2(1) - 2(1) + 2.5 = 2.5$ (등호까지 정확히 일치!)

### 예제 3: 시그모이드 함수 $\sigma(z)$ 의 립시츠 상수와 평활도 상수

로지스틱 회귀와 신경망 게이트에 쓰이는 시그모이드 함수 $\sigma(z) = \frac{1}{1 + e^{-z}}$ 의 두 상수를 구해 봅시다.

1. **립시츠 상수 $G$**: 도함수는 $\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big) > 0$ 입니다. $p = \sigma(z) \in (0, 1)$ 로 치환하면 $p(1 - p) = \frac{1}{4} - \left(p - \frac{1}{2}\right)^2 \le \frac{1}{4}$ 이며, $z = 0$ ($p = 0.5$) 에서 최댓값 $\frac{1}{4}$ 을 달성합니다. 따라서 $\sigma$ 는 **$\frac{1}{4}$-립시츠 연속**입니다.
   - 예: $z_1 = 0$, $z_2 = 1$ 에서 $|\sigma(1) - \sigma(0)| \approx |0.7311 - 0.5| = 0.2311 \le 0.25 \times |1 - 0|$.
2. **평활도 상수 $L$**: 이차 도함수는 $\sigma''(z) = \sigma'(z)\big(1 - 2\sigma(z)\big) = p(1 - p)(1 - 2p)$ 입니다. $g(p) = p - 3p^2 + 2p^3$ 을 미분해 $g'(p) = 1 - 6p + 6p^2 = 0$ 을 풀면 $p = \frac{1}{2} \pm \frac{1}{2\sqrt{3}}$ 에서 극값을 가집니다. 이때 $p(1-p) = \frac{1}{4} - \frac{1}{12} = \frac{1}{6}$ 이고 $|1 - 2p| = \frac{1}{\sqrt{3}}$ 이므로, 모든 $z \in \mathbb{R}$ 에 대해

$$
|\sigma''(z)| \le \frac{1}{6\sqrt{3}} \approx 0.096225
$$

   이 성립합니다. 즉, 시그모이드 함수는 **$\frac{1}{4}$-립시츠 연속**이면서 동시에 **$\frac{1}{6\sqrt{3}}$-평활**입니다.

---

## AI·딥러닝과의 연결

1. **신경망의 스펙트럼 정규화(Spectral Normalization)와 적대적 강건성**: [다층 퍼셉트론(MLP)](../../ai/d2l/03-mlp.md)의 한 층 $h(\mathbf{x}) = \phi(W\mathbf{x} + \mathbf{b})$ 에서 선형 변환 $W\mathbf{x}$ 의 립시츠 상수는 행렬의 스펙트럼 노름 $\|W\|_2$ (최대 특잇값)입니다([선형대수학](../linear-algebra/index.md)). 활성화 함수 $\phi$ (예: ReLU는 $1$-립시츠, $\sigma$ 는 $\frac{1}{4}$-립시츠)가 $L_\phi$-립시츠이면 $K$ 개 층을 합성한 네트워크 전체의 립시츠 상수는 최대 $\prod_{k=1}^K L_{\phi} \|W_k\|_2$ 가 됩니다. WGAN-GP나 스펙트럼 정규화는 각 층의 $\|W_k\|_2 \le 1$ 로 묶어 작은 입력 섭동 $\|\delta\|_2$ 에 출력이 폭주하지 않도록(적대적 강건성 및 학습 안정성) 보장합니다.

2. **경사하강법, 학습률 웜업(Warmup), 그리고 $L$-평활도**: [최적화 알고리즘](../../ai/d2l/09-optimization.md)과 [볼록 최적화](../convex-optimization/index.md)에서 스텝 크기 조건 $\eta < \frac{2}{L}$ 은 손실 곡면의 최대 곡률 $L$ 에 의해 결정됩니다. 실제 대규모 트랜스포머 학습 초기에는 무작위 가중치 주변의 국소 평활도 상수 $L$ 이 매우 커서 큰 학습률을 바로 쓰면 발산하기 쉬우므로, 초기 스텝에서는 작은 $\eta$ 로 출발하는 **학습률 웜업**과 [Adam](../../ai/llm-techniques/optimizer/01-adam.md)·[Muon](../../ai/llm-techniques/optimizer/03-muon.md) 같은 적응형/직교화 옵티마이저가 핵심 역할을 합니다.

3. **어텐션과 정규화 계층의 립시츠 안정성**: [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md) 의 소프트맥스 입력에 $\frac{1}{\sqrt{d_k}}$ 스케일링을 거는 이유는 입력 차원이 커져도 로짓의 분산과 기울기 크기가 폭발하지 않게 해 유효 평활도를 유지하기 위함입니다. 또한 잔차 연결과 [정규화 기법(LayerNorm/RMSNorm)](../../ai/llm-techniques/03-normalization.md) 은 깊은 층에서도 야코비안(립시츠 상수)이 $1$ 주변에서 안정되도록 돕습니다.

4. **강화 학습의 정책 클리핑(PPO/GRPO)**: [정책 경사 방법](../../ai/rl/11-policy-gradient.md)과 [RLVR·GRPO](../../ai/rl/15-rlvr-grpo.md)에서 정책 비율 $\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)}$ 을 $[1-\epsilon, 1+\epsilon]$ 으로 자르거나 KL 페널티를 거는 이유는, Descent Lemma 가 보장해 주는 신뢰 영역(국소 평활도 $L$ 이 유효한 반경)을 넘어서 한 번에 과도한 스텝을 밟다가 성능이 급락하는 것을 방지하기 위함입니다.

---

## 정리

- **연속성 ($\varepsilon$-$\delta$ 와 수열 판정법)**: $x$ 가 $c$ 에 충분히 가까우면 $f(x)$ 도 $f(c)$ 에 임의로 가까워지며, 이는 $x_n \to c \implies f(x_n) \to f(c)$ 와 동치입니다.
- **최대·최소 정리와 중간값 정리**: 닫힌 유계 구간 $[a, b]$ 위의 연속 함수는 최댓값·최솟값을 반드시 달성하고, 양 끝 함숫값 사이의 모든 값을 적어도 한 번 지나갑니다.
- **균등 연속과 $L$-립시츠 연속**: 립시츠 연속은 $|f(x) - f(y)| \le L|x - y|$ 로 할선 기울기 자체를 전역 상수 $L$ 로 제한하며, 유계 도함수($|f'| \le L$)로부터 바로 유도됩니다.
- **$L$-평활도 ($L$-smoothness)**: 기울기가 $L$-립시츠 연속($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$)이면 이차 상한 부등식(Descent Lemma)이 성립하며, 경사하강법의 이론적 최적 스텝 크기가 $\eta = 1/L$ 임이 증명됩니다.

[2장: 수열의 극한과 급수 수렴](02-sequences-series.md)의 극한 개념을 함수의 연속성과 기울기 제어로 확장했습니다. 다음 [4장: 노름과 거리 공간, 완비성](04-norms-metric-spaces.md)에서는 실직선 $\mathbb{R}$ 을 넘어 다차원 벡터 공간과 함수 공간에서 거리·노름·열린집합·완비성을 일반화하며, [5장](05-contraction-banach.md)에서 립시츠 상수 $L < 1$ 인 축약 사상의 고정점 정리를 다룹니다. 미분과 야코비안·헤시안 계산은 [행렬 미적분학](../matrix-calculus/index.md)에서, 수렴 속도 증명은 [볼록 최적화](../convex-optimization/index.md)에서 더 깊이 살펴볼 수 있습니다.
