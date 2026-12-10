---
title: 2. 수열의 극한과 급수 수렴
tags: [math, real-analysis]
---

# 2. 수열의 극한과 급수 수렴

[1. 실수의 완비성과 상한·하한](01-real-numbers-sup-inf.md)에서는 유리수의 빈틈을 메워 주는 실수의 완비성 공리($\sup$, $\inf$)를 살펴보았습니다. 이제 우리는 정적인 집합을 넘어 **무한히 진행하는 과정이 하나의 목표값에 다가가는 현상**, 즉 **수열의 극한(limit of a sequence)** 과 **무한급수(infinite series)** 의 수렴을 다룰 차례입니다.

AI 모델 학습에서 파라미터 $\theta_t$ 가 최적점에 수렴하는지, 강화 학습의 할인 누적 보상 $\sum_{t=0}^\infty \gamma^t r_t$ 이 유한한 값으로 모이는지, 순환 신경망의 은닉 상태가 폭주하지 않고 안정화되는지는 모두 "이 수열이나 급수가 수렴하는가?"라는 질문으로 귀결됩니다. 이번 장에서는 직관적인 "점점 가까워진다"를 $\varepsilon$-$N$ 정의로 엄밀히 고정하고, 극한값을 미리 몰라도 수렴을 보장해 주는 **단조 수렴 정리**·**코시 수열**, 그리고 무한 합을 판정하는 **등비급수**·**비판정법**을 유도합니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* (Vol. I) — Chapter 2: Sequences and Series (공식 홈페이지 및 무료 PDF: <https://www.jirka.org/analysis/>)

---

## 1. 수열의 극한과 $\varepsilon$-$N$ 정의

### 1.1 수열과 극한의 엄밀한 정의

자연수 집합 $\mathbb{N} = \{1, 2, 3, \dots\}$ 에서 실수 집합 $\mathbb{R}$ 로 가는 함수 $n \mapsto x_n$ 을 **실수 수열(sequence of real numbers)** 이라 부르며, $\{x_n\}_{n=1}^{\infty}$ 또는 간단히 $\{x_n\}$ 으로 표기합니다.

수열 $\{x_n\}$ 이 어떤 실수 $L \in \mathbb{R}$ 에 "한없이 가까워진다"는 말을 수학적으로 오해 없이 정의하려면, "원하는 오차 허용치 $\varepsilon$ 을 아무리 작게 잡아도, 어느 번호 $N$ 이후의 모든 항은 $L$ 과의 거리가 $\varepsilon$ 보다 작다"고 말해야 합니다.

**정의 (수열의 극한)**: 실수 수열 $\{x_n\}$ 이 실수 $L$ 로 **수렴한다(converges to $L$)** 는 것은, 임의의 양수 $\varepsilon > 0$ 에 대하여 적당한 자연수 $N \in \mathbb{N}$ 이 존재하여 다음이 성립함을 뜻합니다.

$$
n \ge N \implies |x_n - L| < \varepsilon
$$

이때 $L$ 을 수열 $\{x_n\}$ 의 **극한(limit)** 이라 부르며, $\lim_{n \to \infty} x_n = L$ 또는 $x_n \to L$ 로 씁니다. 수렴하지 않는 수열은 **발산한다(diverges)** 고 말합니다.

여기서 $N$ 은 고정된 상수가 아니라 **허용 오차 $\varepsilon$ 에 의존하는 문턱 번호 $N(\varepsilon)$** 입니다. 오차 기준 $\varepsilon$ 을 더 깐깐하게($0.01 \to 0.0001$) 요구하면 출발선 $N$ 을 뒤로 더 미루면 됩니다. 핵심은 어떤 양수 $\varepsilon$ 을 제시하더라도 그러한 유한한 자연수 $N$ 을 반드시 찾을 수 있어야 한다는 점입니다.

??? note "수식 배경과 전개: $\varepsilon$-$N$ 정의의 논리 구조와 극한의 유일성 증명"

    **1단계: 양화사($\forall$, $\exists$)의 순서가 결정적이다**

    $\varepsilon$-$N$ 정의에서 $\forall \varepsilon > 0$ 이 먼저 나오고 $\exists N \in \mathbb{N}$ 이 뒤에 나옵니다.

    - $\varepsilon$: 상대방(검증자)이 먼저 던지는 임의의 작은 양수(예: $10^{-3}$, $10^{-9}$)입니다.
    - $N$: 그 $\varepsilon$ 을 받아 든 뒤 우리가 찾아내야 하는 번호입니다. 따라서 $N$ 은 $\varepsilon$ 에 관한 식(예: $N = \lceil 1/\varepsilon \rceil$)으로 주어져도 무방합니다.
    - 조건 $|x_n - L| < \varepsilon$ 은 $L - \varepsilon < x_n < L + \varepsilon$ 과 같은 뜻입니다. 즉, $N$ 번째 항 이후로는 수열의 모든 점이 $L$ 을 중심으로 폭 $2\varepsilon$ 인 열린 구간 $(L-\varepsilon, L+\varepsilon)$ 바깥으로 절대 빠져나가지 않습니다. 유한 개(앞의 $N-1$ 개)의 항이 아무리 멀리 튀어 있어도 수렴 여부에는 영향을 주지 못합니다.

    **2단계: 수렴하는 수열의 극한은 유일하다**

    수열 $\{x_n\}$ 이 서로 다른 두 극한 $L_1, L_2$ 를 동시에 가질 수 없음을 증명해 봅시다. 만약 $x_n \to L_1$ 이고 $x_n \to L_2$ 라면, 임의의 $\varepsilon > 0$ 에 대하여 $\frac{\varepsilon}{2} > 0$ 에 대응하는 번호 $N_1, N_2 \in \mathbb{N}$ 이 각각 존재합니다.

    $$
    n \ge N_1 \implies |x_n - L_1| < \frac{\varepsilon}{2}, \qquad n \ge N_2 \implies |x_n - L_2| < \frac{\varepsilon}{2}
    $$

    이제 $N = \max\{N_1, N_2\}$ 로 두면 $n \ge N$ 일 때 두 부등식이 **동시에** 성립합니다. 삼각부등식 $|a + b| \le |a| + |b|$ 을 적용하면 다음과 같습니다.

    $$
    |L_1 - L_2| = |(L_1 - x_n) + (x_n - L_2)| \le |L_1 - x_n| + |x_n - L_2| < \frac{\varepsilon}{2} + \frac{\varepsilon}{2} = \varepsilon
    $$

    이 부등식은 **모든** $\varepsilon > 0$ 에 대해 성립합니다. 음이 아닌 수 $|L_1 - L_2|$ 가 모든 양수 $\varepsilon$ 보다 작으려면 $|L_1 - L_2| = 0$, 즉 $L_1 = L_2$ 일 수밖에 없습니다.

### 1.2 수렴 수열의 기본 성질과 극한 연산

극한의 정의로부터 수열의 수렴이 갖는 세 가지 기초 도구가 바로 유도됩니다.

1. **유계성(Boundedness)**: 수렴하는 수열 $\{x_n\}$ 은 반드시 유계입니다. 즉, 모든 $n \in \mathbb{N}$ 에 대해 $|x_n| \le M$ 을 만족하는 상수 $M > 0$ 이 존재합니다. ($\varepsilon = 1$ 에 해당하는 $N$ 이후 항들은 $|x_n| < |L| + 1$ 로 묶이고, 앞의 유한 개 항 $\{|x_1|, \dots, |x_{N-1}|\}$ 중 최댓값과 $|L|+1$ 중 큰 값을 $M$ 으로 택하면 됩니다.)
2. **극한의 대수적 성질(Algebraic Limit Theorem)**: $x_n \to L$, $y_n \to K$ 이고 $c \in \mathbb{R}$ 이면 다음이 모두 성립합니다.

$$
\lim_{n \to \infty} (x_n \pm y_n) = L \pm K, \qquad \lim_{n \to \infty} (c\,x_n) = cL, \qquad \lim_{n \to \infty} (x_n y_n) = LK
$$

또한 모든 $n$ 에 대해 $y_n \neq 0$ 이고 극한 $K \neq 0$ 이면 몫의 극한도 성립합니다.

$$
\lim_{n \to \infty} \frac{x_n}{y_n} = \frac{L}{K}
$$

3. **조임 정리(Squeeze Theorem)**: 충분히 큰 모든 $n \ge N_0$ 에 대해 $a_n \le x_n \le b_n$ 이고 $\lim_{n \to \infty} a_n = \lim_{n \to \infty} b_n = L$ 이면, 가운데 낀 수열 $\{x_n\}$ 도 반드시 수렴하며 $\lim_{n \to \infty} x_n = L$ 입니다.

---

## 2. 단조 수렴 정리와 상극한·하극한

$\varepsilon$-$N$ 정의는 극한값 $L$ 을 이미 알고 있을 때 검증하는 도구입니다. 그러나 실제 문제나 최적화 알고리즘에서는 극한값 $L$ 을 미리 알 수 없는 경우가 대부분입니다. 이때 **극한값을 몰라도 수렴 여부만 먼저 확정**해 주는 첫 번째 핵심 정리가 바로 **단조 수렴 정리(Monotone Convergence Theorem)** 입니다.

### 2.1 단조 수열과 단조 수렴 정리

수열 $\{x_n\}$ 이 모든 $n \in \mathbb{N}$ 에 대해 $x_n \le x_{n+1}$ 을 만족하면 **단조 증가(monotone increasing)** 수열, $x_n \ge x_{n+1}$ 을 만족하면 **단조 감소(monotone decreasing)** 수열이라 합니다.

**정리 (단조 수렴 정리, Monotone Convergence Theorem)**:

- 위로 유계(bounded above)인 단조 증가 수열 $\{x_n\}$ 은 수렴하며, 극한은 $\lim_{n \to \infty} x_n = \sup \{x_n : n \in \mathbb{N}\}$ 입니다.
- 아래로 유계(bounded below)인 단조 감소 수열 $\{x_n\}$ 은 수렴하며, 극한은 $\lim_{n \to \infty} x_n = \inf \{x_n : n \in \mathbb{N}\}$ 입니다.

이 정리는 [1장](01-real-numbers-sup-inf.md)에서 배운 **실수의 완비성 공리**가 수열 이론으로 직결되는 순간입니다. 유리수 세계에서는 $\sqrt{2}$ 로 단조 증가하는 유리수 수열을 만들어도 유리수 안에 극한이 존재하지 않지만, 실수에서는 상한 $\sup$ 이 항상 존재하므로 유계 단조 수열의 극한 존재성이 무조건 보장됩니다.

??? note "수식 배경과 전개: 단조 수렴 정리의 증명과 점화식 $x_{n+1} = \frac{1}{2}(x_n + a/x_n)$ 분석"

    **1단계: 위로 유계 단조 증가 수열이 $\sup$ 으로 수렴함을 증명하기**

    집합 $S = \{x_n : n \in \mathbb{N}\}$ 은 공집합이 아니고 위로 유계이므로 실수의 완비성 공리에 의해 상한 $L = \sup S$ 가 실수로 존재합니다. 이제 $\lim_{n \to \infty} x_n = L$ 임을 $\varepsilon$-$N$ 정의로 확인합시다.

    임의의 $\varepsilon > 0$ 이 주어지면 $L - \varepsilon < L$ 이므로 $L - \varepsilon$ 은 $S$ 의 상계가 될 수 없습니다. 따라서 집합 $S$ 안에는 $L - \varepsilon$ 보다 엄격히 큰 원소 $x_N$ 이 적어도 하나 존재합니다.

    $$
    L - \varepsilon < x_N
    $$

    이제 수열이 단조 증가이므로 모든 $n \ge N$ 에 대해 $x_N \le x_n$ 이며, $L$ 이 상계이므로 $x_n \le L < L + \varepsilon$ 입니다. 두 부등식을 합치면 다음과 같습니다.

    $$
    L - \varepsilon < x_N \le x_n \le L < L + \varepsilon \implies |x_n - L| < \varepsilon
    $$

    따라서 $x_n \to L = \sup S$ 입니다. 단조 감소 수열도 부호를 뒤집어 $-x_n$ 에 적용하면 똑같이 증명됩니다.

    **2단계: 점화식으로 정의된 수열에 적용하기 (바빌로니아 제곱근법)**

    $a > 0$ 에 대해 $x_1 > \sqrt{a}$ 로 출발하여 다음 점화식으로 수열을 생성합시다.

    $$
    x_{n+1} = \frac{1}{2}\left(x_n + \frac{a}{x_n}\right)
    $$

    1. **아래로 유계($x_n \ge \sqrt{a}$)**: 모든 $n \ge 1$ 에 대해 산술-기하 평균 부등식에 의해 $x_{n+1} = \frac{1}{2}\left(x_n + \frac{a}{x_n}\right) \ge \sqrt{x_n \cdot \frac{a}{x_n}} = \sqrt{a}$ 입니다. (또한 $x_{n+1}^2 - a = \frac{(x_n^2 - a)^2}{4x_n^2} \ge 0$ 로도 바로 확인됩니다.)
    2. **단조 감소($x_{n+1} \le x_n$)**: 차이를 계산하면 $x_n - x_{n+1} = x_n - \frac{1}{2}\left(x_n + \frac{a}{x_n}\right) = \frac{x_n^2 - a}{2x_n} \ge 0$ 이므로 수열은 단조 감소합니다.
    3. **극한값 결정**: 단조 수렴 정리에 의해 어떤 극한 $L \ge \sqrt{a} > 0$ 이 존재합니다. 점화식 양변에서 $n \to \infty$ 극한을 취하면 $L = \frac{1}{2}\left(L + \frac{a}{L}\right)$, 즉 $L^2 = a$ 이므로 $L = \sqrt{a}$ 를 얻습니다.

### 2.2 부분수열, 볼차노-바이어슈트라스 정리, 상극한·하극한

수열 $\{x_n\}$ 에서 인덱스를 증가하는 순서 $n_1 < n_2 < n_3 < \cdots$ 로 골라낸 수열 $\{x_{n_k}\}_{k=1}^{\infty}$ 를 **부분수열(subsequence)** 이라 부릅니다. 수열 $\{x_n\}$ 이 $L$ 로 수렴하면 그 어떤 부분수열을 뽑아도 똑같이 $L$ 로 수렴합니다. 반대로 서로 다른 값으로 수렴하는 두 부분수열을 찾으면 원래 수열은 발산합니다(예: $x_n = (-1)^n$ 에서 짝수항은 $+1$, 홀수항은 $-1$).

진동하는 수열이라도 유계라면 그 안에는 반드시 수렴하는 부분수열이 숨어 있습니다.

**정리 (볼차노-바이어슈트라스 정리, Bolzano–Weierstrass Theorem)**: 모든 유계 실수 수열 $\{x_n\}$ 은 수렴하는 부분수열 $\{x_{n_k}\}$ 를 가집니다.

유계 수열이 진동할 때에도, 꼬리(tail) 구간 $\{x_k : k \ge n\}$ 의 상한과 하한을 추적하면 수열이 장기적으로 갇히는 위·아래 경계를 정확히 측정할 수 있습니다.

$$
\limsup_{n \to \infty} x_n := \lim_{n \to \infty} \left(\sup_{k \ge n} x_k\right), \qquad \liminf_{n \to \infty} x_n := \lim_{n \to \infty} \left(\inf_{k \ge n} x_k\right)
$$

$s_n = \sup_{k \ge n} x_k$ 는 $n$ 이 커질수록 집합이 줄어들므로 단조 감소 수열이고, $i_n = \inf_{k \ge n} x_k$ 는 단조 증가 수열입니다. 따라서 유계 수열에서는 $\limsup$ 과 $\liminf$ 가 항상 존재하며, 다음 동치 관계가 성립합니다.

$$
\lim_{n \to \infty} x_n = L \iff \limsup_{n \to \infty} x_n = \liminf_{n \to \infty} x_n = L
$$

<figure markdown>
![진동하는 수열과 꼬리의 상한, 하한 계단 그래프](images/02-limsup-liminf.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 꼬리의 상한과 하한으로 본 상극한·하극한</span>

수열 $x_n=(-1)^n(1+1/n)$ 과 꼬리의 상한 $s_n$, 하한 $i_n$ 을 그렸습니다. $s_n$ 은 내려가며 $1$ 로, $i_n$ 은 올라가며 $-1$ 로 수렴합니다. 두 극한이 다르므로 이 수열은 수렴하지 않습니다.
</figcaption>
</figure>

---

## 3. 코시 수열과 실수의 완비성

단조롭지도 않고 진동하면서 수렴하는 수열(예: $x_n = \frac{(-1)^n}{n}$)은 단조 수렴 정리를 바로 쓸 수 없습니다. 이때 극한값 $L$ 을 전혀 언급하지 않고 **수열 자신의 항들끼리의 거리**만으로 수렴을 판정하는 강력한 개념이 **코시 수열(Cauchy sequence)** 입니다.

**정의 (코시 수열)**: 실수 수열 $\{x_n\}$ 이 **코시 수열** 이라는 것은, 임의의 양수 $\varepsilon > 0$ 에 대하여 적당한 자연수 $N \in \mathbb{N}$ 이 존재하여 다음이 성립함을 뜻합니다.

$$
m, n \ge N \implies |x_n - x_m| < \varepsilon
$$

직관적으로 수렴 수열은 "모든 항이 외부의 표적 $L$ 주위로 모여드는" 수열이고, 코시 수열은 "표적 $L$ 을 몰라도 충분히 뒤로 가면 항들끼리 서로 뭉쳐서($|x_n - x_m| < \varepsilon$) 한 곳에 수렴할 수밖에 없는" 수열입니다.

**정리 (코시 수렴 판정법, Cauchy Criterion)**: 실수 수열 $\{x_n\}$ 이 수렴할 필요충분조건은 $\{x_n\}$ 이 코시 수열인 것입니다.

- **($\implies$) 수렴이면 코시**: $x_n \to L$ 이면 삼각부등식으로 $|x_n - x_m| \le |x_n - L| + |L - x_m| < \frac{\varepsilon}{2} + \frac{\varepsilon}{2} = \varepsilon$.
- **($\Longleftarrow$) 코시이면 수렴**: 모든 코시 수열은 유계이므로 볼차노-바이어슈트라스 정리에 의해 수렴하는 부분수열 $x_{n_k} \to L$ 이 존재하고, 코시 조건 때문에 원래 수열의 모든 항도 그 $L$ 에 끌려 들어갑니다.

유리수 집합 $\mathbb{Q}$ 에서는 $\sqrt{2}$ 로 가는 코시 수열의 극한이 $\mathbb{Q}$ 안에 없어 완비성이 깨지지만, 실수 $\mathbb{R}$ 에서는 모든 코시 수열이 반드시 수렴합니다. 이 성질을 **거리 공간의 완비성(completeness)** 이라 부르며, [4장](04-norms-metric-spaces.md)과 [5장 바나흐 고정점 정리](05-contraction-banach.md)의 토대가 됩니다.

??? note "수식 배경과 전개: 왜 '인접항 차이 $|x_{n+1} - x_n| \to 0$' 만으로는 부족한가"

    초심자가 가장 자주 하는 실수는 코시 조건($\forall m, n \ge N,\ |x_n - x_m| < \varepsilon$)을 인접항 조건($\lim_{n \to \infty} |x_{n+1} - x_n| = 0$)과 혼동하는 것입니다. 두 조건은 완전히 다릅니다.

    **1단계: 반례 — 조화수열 $H_n = \sum_{k=1}^n \frac{1}{k}$**

    인접한 두 항의 차이는 $|H_{n+1} - H_n| = \frac{1}{n+1} \to 0$ 으로 분명히 $0$ 에 수렴합니다. 그러나 $m = 2n$ 으로 잡고 두 항의 거리를 재면 항상 $\frac{1}{2}$ 이상 벌어집니다.

    $$
    |H_{2n} - H_n| = \frac{1}{n+1} + \frac{1}{n+2} + \cdots + \frac{1}{2n} \ge \underbrace{\frac{1}{2n} + \cdots + \frac{1}{2n}}_{n\text{개}} = n \cdot \frac{1}{2n} = \frac{1}{2}
    $$

    따라서 $\varepsilon = \frac{1}{4}$ 을 택하면 아무리 큰 $N$ 을 잡아도 $n = N$, $m = 2N$ 에서 $|H_m - H_n| \ge \frac{1}{2} > \frac{1}{4}$ 이므로 코시 수열이 아니며, 실제로 $H_n \to \infty$ 로 발산합니다.

    **2단계: 인접항 차이가 기하급수적으로 줄면 코시 수열이 된다**

    반면 인접항 차이가 $|x_{n+1} - x_n| \le C r^n$ ($0 \le r < 1$)처럼 **등비수열 비율**로 줄어들면, 임의의 $m > n \ge N$ 에 대해 삼각부등식을 반복 적용하여 거리를 상한할 수 있습니다.

    $$
    |x_m - x_n| \le \sum_{k=n}^{m-1} |x_{k+1} - x_k| \le C \sum_{k=n}^{m-1} r^k \le C \frac{r^n}{1 - r} \le C \frac{r^N}{1 - r}
    $$

    $r \in [0, 1)$ 이므로 $N$ 을 크게 잡으면 $C \frac{r^N}{1-r} < \varepsilon$ 이 되어 반드시 코시 수열(즉 수렴 수열)이 됩니다. 이 부등식이 바로 [5장 축약 사상과 바나흐 고정점 정리](05-contraction-banach.md)의 핵심 증명 엔진입니다.

---

## 4. 무한급수와 수렴 판정법

### 4.1 부분합과 급수의 수렴

수열 $\{a_n\}_{n=1}^{\infty}$ 의 항들을 끝없이 더한 식을 **무한급수(infinite series)** 라 부르며 $\sum_{n=1}^{\infty} a_n$ 로 씁니다. 무한 개의 수를 한 번에 더할 수는 없으므로, 앞의 $N$ 개 항만 더한 **부분합(partial sum)** 수열을 먼저 만듭니다.

$$
s_N = \sum_{n=1}^{N} a_n = a_1 + a_2 + \cdots + a_N
$$

부분합 수열 $\{s_N\}_{N=1}^{\infty}$ 이 유한한 극한 $S$ 로 수렴할 때 급수 $\sum_{n=1}^{\infty} a_n$ 이 **$S$ 로 수렴한다**고 정의합니다.

- **발산 판정법(Divergence Test)**: 급수 $\sum_{n=1}^{\infty} a_n$ 이 수렴하면 반드시 $\lim_{n \to \infty} a_n = 0$ 입니다($a_n = s_n - s_{n-1} \to S - S = 0$). 따라서 $\lim_{n \to \infty} a_n \neq 0$ 이면 급수는 무조건 발산합니다. 단, 역은 거짓입니다($a_n = 1/n \to 0$ 이지만 조화급수 $\sum 1/n$ 은 발산).
- **절대 수렴(Absolute Convergence)**: $\sum_{n=1}^{\infty} |a_n|$ 이 수렴하면 $\sum_{n=1}^{\infty} a_n$ 도 반드시 수렴합니다(코시 판정법과 삼각부등식 $\left|\sum_{k=n}^m a_k\right| \le \sum_{k=n}^m |a_k|$). 절대 수렴하는 급수는 항의 순서를 마음대로 바꾸어도 합이 변하지 않습니다.

### 4.2 등비급수와 $p$-급수

해석학과 AI 이론에서 가장 빈번히 등장하는 기준 급수는 **등비급수(geometric series)** 와 **$p$-급수($p$-series)** 입니다.

1. **등비급수**: 첫째항 $a \neq 0$, 공비 $r \in \mathbb{R}$ 에 대하여

$$
\sum_{n=0}^{\infty} a r^n = \begin{cases} \dfrac{a}{1 - r} & (|r| < 1,\text{ 수렴}) \\[6pt] \text{발산} & (|r| \ge 1) \end{cases}
$$

2. **$p$-급수**: 양수 $p > 0$ 에 대하여

$$
\sum_{n=1}^{\infty} \frac{1}{n^p} \quad \begin{cases} \text{수렴} & (p > 1) \\ \text{발산} & (p \le 1) \end{cases}
$$

### 4.3 비교 판정법과 비판정법(Ratio Test)

일반 급수의 부분합 공식을 닫힌 형태로 구하기 어려울 때는 이미 아는 급수(등비급수, $p$-급수)와 크기를 비교해 수렴 여부를 판정합니다.

- **비교 판정법(Comparison Test)**: 모든 $n \ge N_0$ 에서 $0 \le a_n \le b_n$ 일 때, $\sum b_n$ 이 수렴하면 $\sum a_n$ 도 수렴하고, $\sum a_n$ 이 발산하면 $\sum b_n$ 도 발산합니다.
- **달랑베르의 비판정법(Ratio Test)**: $a_n \neq 0$ 인 급수 $\sum_{n=1}^{\infty} a_n$ 에서 연속한 항의 절댓값 비율의 극한

$$
L = \lim_{n \to \infty} \left|\frac{a_{n+1}}{a_n}\right|
$$

이 존재할 때(또는 상극한 $\limsup |a_{n+1}/a_n|$ 을 사용할 때):
1. $L < 1$ 이면 급수는 **절대 수렴** 합니다.
2. $L > 1$ (또는 $L = \infty$)이면 급수는 **발산** 합니다.
3. $L = 1$ 이면 **판정 불가** 입니다(예: $\sum \frac{1}{n}$ 은 발산하고 $\sum \frac{1}{n^2}$ 은 수렴하지만 둘 다 $L = 1$).

- **코시의 근판정법(Root Test)**: $L = \limsup_{n \to \infty} |a_n|^{1/n}$ 에 대해서도 $L < 1$ 이면 절대 수렴, $L > 1$ 이면 발산, $L = 1$ 이면 판정 불가입니다. 근판정법은 거듭제곱이나 지수 감쇠 구조를 판정할 때 특히 깔끔합니다.

??? note "수식 배경과 전개: 등비급수 부분합 유도 및 비판정법의 등비 비교 원리"

    **1단계: 등비급수 공식 $\sum_{n=0}^{\infty} ar^n = \frac{a}{1-r}$ 유도**

    부분합 $S_N = \sum_{n=0}^{N} a r^n = a + ar + ar^2 + \cdots + ar^N$ 양변에 $r$ 을 곱해 뺍니다.

    $$
    \begin{aligned}
    S_N &= a + ar + ar^2 + \cdots + ar^N \\
    r S_N &= \phantom{a +{}} ar + ar^2 + \cdots + ar^N + ar^{N+1}
    \end{aligned}
    $$

    위 식에서 아래 식을 빼면 가운데 항들이 모두 망원 상쇄(telescoping)되어 $(1 - r)S_N = a(1 - r^{N+1})$ 이 됩니다. 따라서 $r \neq 1$ 일 때 다음을 얻습니다.

    $$
    S_N = a\,\frac{1 - r^{N+1}}{1 - r}
    $$

    $|r| < 1$ 이면 $N \to \infty$ 일 때 $r^{N+1} \to 0$ 이므로 $\lim_{N \to \infty} S_N = \frac{a}{1-r}$ 입니다. 반대로 $|r| \ge 1$ 이면 $|a r^n| \ge |a| > 0$ 이 되어 일반항이 $0$ 으로 가지 않으므로 발산 판정법에 의해 발산합니다.

    **2단계: 왜 비판정법 $L < 1$ 이 절대 수렴을 보장하는가?**

    $\lim_{n \to \infty} \left|\frac{a_{n+1}}{a_n}\right| = L < 1$ 이라 합시다. $L$ 과 $1$ 사이의 중간값 $r = \frac{L + 1}{2}$ 을 잡으면 $L < r < 1$ 입니다. 극한의 정의에 따라 $\varepsilon = r - L > 0$ 에 대응하는 번호 $N$ 이 존재하여, 모든 $n \ge N$ 에 대해

    $$
    \left|\frac{a_{n+1}}{a_n}\right| < L + \varepsilon = r \implies |a_{n+1}| < r |a_n|
    $$

    가 성립합니다. 이 부등식을 $N$ 번 항부터 $k$ 번 반복 적용하면 다음을 얻습니다.

    $$
    |a_{N+k}| \le r^k |a_N| \qquad (\forall k \ge 0)
    $$

    이제 꼬리 급수 $\sum_{k=0}^{\infty} |a_{N+k}|$ 는 수렴하는 등비급수 $|a_N| \sum_{k=0}^{\infty} r^k = \frac{|a_N|}{1 - r}$ 보다 작으므로 비교 판정법에 의해 절대 수렴합니다. 즉, 비판정법은 **충분히 큰 $n$ 이후부터 급수를 공비 $r < 1$ 인 등비급수로 가두는 정리**입니다.

---

## 5. 구체적 수치 예제

### 예제 1: $\varepsilon$-$N$ 정의로 수렴 문턱 번호 $N$ 계산하기

수열 $x_n = \frac{2n + 1}{n + 3}$ 의 극한이 $L = 2$ 임을 확인하고, 오차 허용치 $\varepsilon = 0.01$ 일 때 $|x_n - 2| < 0.01$ 을 보장하는 최소 자연수 $N$ 을 구해 봅시다.

먼저 $|x_n - 2|$ 를 단순화합니다.

$$
|x_n - 2| = \left|\frac{2n + 1}{n + 3} - 2\right| = \left|\frac{2n + 1 - 2n - 6}{n + 3}\right| = \frac{5}{n + 3}
$$

우리가 원하는 조건은 $\frac{5}{n + 3} < \varepsilon$ 입니다. $\varepsilon = 0.01 = \frac{1}{100}$ 을 대입하면 다음과 같습니다.

$$
\frac{5}{n + 3} < \frac{1}{100} \iff n + 3 > 500 \iff n > 497
$$

따라서 $N = 498$ 로 잡으면 모든 $n \ge 498$ 에 대해 오차가 $0.01$ 미만임을 직접 검산할 수 있습니다.

- $n = 497$: $x_{497} = \frac{995}{500} = 1.99$, $|x_{497} - 2| = 0.01$ (부등식 $< 0.01$ 미달)
- $n = 498$: $x_{498} = \frac{997}{501} \approx 1.99002$, $|x_{498} - 2| = \frac{5}{501} \approx 0.00998 < 0.01$ (성립)

일반적인 임의의 $\varepsilon > 0$ 에 대해서도 $N = \max\left\{1,\ \lfloor 5/\varepsilon - 3 \rfloor + 1\right\}$ 을 제시할 수 있으므로 $\lim_{n \to \infty} x_n = 2$ 가 엄밀히 증명됩니다.

<figure markdown>
![수열 (2n+1)/(n+3) 이 극한 2 주위의 엡실론 띠 안으로 들어가는 그림](images/02-epsilon-n-band.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> $\varepsilon$ 띠와 문턱 번호 $N$</span>

왼쪽은 $\varepsilon=0.25$ 인 경우로, $N=18$ 부터 모든 항이 띠 $(1.75,\,2.25)$ 안에 있습니다. 오른쪽은 $\varepsilon=0.01$ 로 줄인 경우를 확대한 것입니다. $x_{497}=1.99$ 는 경계에 걸리고 $x_{498}$ 부터 띠 안으로 들어갑니다.
</figcaption>
</figure>

### 예제 2: 등비급수와 유한 절단 오차 (할인 보상 급수)

강화 학습에서 매 스텝 보상 $r_t = 10$ 을 받고 할인율 $\gamma = 0.9$ 일 때, 총 할인 보상 급수 $S = \sum_{t=0}^{\infty} 10 \cdot (0.9)^t$ 의 정확한 값과 앞의 $T$ 개 항만 더한 부분합 $S_{T-1} = \sum_{t=0}^{T-1} 10 \cdot (0.9)^t$ 의 오차를 계산해 봅시다.

등비급수 공식에 따라 무한 합은 다음과 같습니다.

$$
S = \frac{10}{1 - 0.9} = 100
$$

유한 부분합과 절단 오차 $|S - S_{T-1}|$ 은 다음과 같습니다.

$$
S_{T-1} = 100 \left(1 - 0.9^T\right), \qquad S - S_{T-1} = 100 \cdot 0.9^T
$$

| 절단 스텝 수 $T$ | 부분합 $S_{T-1}$ | 남은 꼬리 오차 $100 \cdot 0.9^T$ | 전체 합 대비 비율 |
| :--- | :--- | :--- | :--- |
| $T = 10$ | $65.1322$ | $34.8678$ | $65.1\%$ |
| $T = 20$ | $87.8423$ | $12.1577$ | $87.8\%$ |
| $T = 50$ | $99.4846$ | $0.5154$ | $99.5\%$ |
| $T = 100$ | $99.9973$ | $0.0027$ | $99.997\%$ |

$\gamma = 0.9$ 는 유효 시야(effective horizon) $\frac{1}{1 - \gamma} = 10$ 스텝을 갖지만, 오차를 $1\%$ 아래로 줄이려면 약 $44$ 스텝($0.9^{44} \approx 0.0097$) 이상을 내다보아야 함을 알 수 있습니다.

<figure markdown>
![조화급수 부분합과 등비급수 부분합의 비교](images/02-harmonic-geometric.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 발산하는 조화급수와 수렴하는 등비급수의 부분합</span>

왼쪽은 조화급수의 부분합 $H_n$ 을 로그 축에 그린 것입니다. $n$ 이 두 배가 될 때마다 $H_n$ 이 $0.5$ 이상 늘어나므로 끝없이 커집니다. 오른쪽의 할인 보상 부분합은 $100$ 에 다가가고, 꼬리는 $T=44$ 에서 $1$ 아래로 내려갑니다.
</figcaption>
</figure>

### 예제 3: 비판정법을 이용한 $\sum_{n=1}^{\infty} \frac{n^2}{2^n}$ 의 수렴 판정

다항식 $n^2$ 은 커지고 지수 $2^n$ 도 커지지만, 둘의 비 $\sum_{n=1}^{\infty} \frac{n^2}{2^n}$ 이 수렴하는지 비판정법으로 확인합시다. $a_n = \frac{n^2}{2^n}$ 으로 두면 인접항의 비율은 다음과 같습니다.

$$
\left|\frac{a_{n+1}}{a_n}\right| = \frac{(n+1)^2 / 2^{n+1}}{n^2 / 2^n} = \frac{1}{2} \left(1 + \frac{1}{n}\right)^2
$$

$n \to \infty$ 극한을 취하면 $\left(1 + \frac{1}{n}\right)^2 \to 1$ 이므로 다음을 얻습니다.

$$
L = \lim_{n \to \infty} \left|\frac{a_{n+1}}{a_n}\right| = \frac{1}{2} < 1
$$

따라서 비판정법에 의해 이 급수는 수렴합니다. 실제로 $n \ge 3$ 이면 $\frac{1}{2}\left(1 + \frac{1}{n}\right)^2 \le \frac{1}{2}\left(\frac{4}{3}\right)^2 = \frac{8}{9} < 1$ 이므로 $n=3$ 이후 항들은 감소하며 급격히 $0$ 으로 줄어듭니다. (멱급수 미분 공식 $\sum_{n=1}^\infty n^2 x^n = \frac{x(1+x)}{(1-x)^3}$ 에 $x = \frac{1}{2}$ 을 대입하면 정확한 극한값은 $\frac{\frac{1}{2}\cdot\frac{3}{2}}{(1/2)^3} = 6$ 입니다.)

- $S_3 = \frac{1}{2} + \frac{4}{4} + \frac{9}{8} = 2.625$
- $S_6 = S_3 + \frac{16}{16} + \frac{25}{32} + \frac{36}{64} = 4.96875$
- $S_{10} \approx 5.85742$
- $S_{20} \approx 5.99954 \to 6$

---

## AI·딥러닝과의 연결

1. **SGD 학습률 스케줄과 로빈스-몬로(Robbins–Monro) 급수 조건**: 확률적 경사하강법(SGD)에서는 미니배치 노이즈 때문에 고정 학습률 $\eta$ 로는 최솟값 주변을 계속 진동하게 됩니다([최적화 알고리즘](../../ai/d2l/09-optimization.md)). 노이즈를 잠재우면서 동시에 파라미터가 목적지에 도달할 만큼 충분히 전진하려면 학습률 수열 $\{\eta_t\}$ 가 다음 두 급수 조건을 동시에 만족해야 합니다.

$$
\sum_{t=1}^{\infty} \eta_t = \infty \quad (\text{끝없이 이동할 수 있는 거리 확보}), \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty \quad (\text{분산 누적 유계})
$$

   바로 $p$-급수의 경계인 $\eta_t = \frac{c}{t}$ ($p=1$: 발산, $p=2$: 수렴)가 고전적인 Robbins–Monro 스케줄의 정확한 근거이며, 실제 [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 등의 지수 이동 평균(EMA)은 $\beta_1^k, \beta_2^k$ 의 등비급수 가중치를 사용합니다.

2. **강화 학습의 할인 보상 급수와 유계성**: [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md)과 [멀티암드 밴딧](../../ai/rl/02-bandits.md)에서 반환값 $G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$ 이 잘 정의되려면 보상이 유계($|R_t| \le R_{\max}$)이고 할인율 $\gamma \in [0, 1)$ 이어야 합니다. 등비급수 상한 $|G_t| \le \frac{R_{\max}}{1 - \gamma}$ 덕분에 무한 시야 가치함수가 발산하지 않고 유한한 실수로 수렴합니다.

3. **RNN, 선형 어텐션, 상태공간 모델(Mamba)의 안정성**: [순환 신경망(RNN)](../../ai/d2l/06-rnn.md), [선형 어텐션](../../ai/attention/07-linear-attention.md), [Mamba](../../llm-models/nvidia-mamba.md) 의 은닉 상태 업데이트 $h_t = A h_{t-1} + B x_t$ 를 펼치면 $h_t = \sum_{k=0}^{t} A^k B x_{t-k}$ 가 됩니다. 이 급수가 긴 시퀀스에서도 폭발하지 않고 수렴·안정화되려면 전이 행렬의 스펙트럼 반경(또는 감쇠 인자)이 $1$ 미만($|r| < 1$)이어야 하며, 이는 등비급수 수렴 조건과 완전히 동일한 구조입니다.

---

## 정리

- **$\varepsilon$-$N$ 극한**: 아무리 작은 허용 오차 $\varepsilon > 0$ 을 주더라도, 그 이후 모든 항이 $L$ 과 $\varepsilon$ 이내에 머무르게 하는 문턱 번호 $N$ 이 존재할 때 $x_n \to L$ 이라 정의합니다.
- **단조 수렴 정리**: 유계인 단조 수열은 극한값을 몰라도 반드시 상한($\sup$) 또는 하한($\inf$)으로 수렴합니다.
- **코시 수열**: 실수에서 수열이 수렴할 필요충분조건은 항들끼리 서로 한없이 가까워지는 코시 수열인 것입니다.
- **등비급수와 비판정법**: 등비급수 $\sum ar^n$ 은 $|r| < 1$ 일 때만 $\frac{a}{1-r}$ 로 수렴하며, 비판정법은 $\lim |a_{n+1}/a_n| < 1$ 을 확인해 급수의 꼬리를 수렴하는 등비급수로 가두는 도구입니다.

[1장: 실수의 완비성과 상한·하한](01-real-numbers-sup-inf.md)의 완비성 공리가 수열과 급수의 수렴 판정으로 이어졌습니다. 다음 [3장: 연속성과 립시츠 연속, 평활도](03-continuity-lipschitz.md)에서는 이 극한 개념을 함수로 확장하여 연속성, 중간값 정리, 그리고 딥러닝 최적화의 핵심인 립시츠 연속과 $L$-평활도를 다룹니다. 일반 거리 공간에서의 코시 수열과 수렴은 [4장](04-norms-metric-spaces.md)과 [5장](05-contraction-banach.md)에서, 수치 알고리즘의 수렴 차수는 [수치해석학](../numerical-analysis/index.md)과 [확률론](../probability/index.md)에서 이어집니다.
