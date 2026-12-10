---
title: "5. 라플라스 변환과 전달 함수"
tags:
  - math
  - differential-equations
---

# 5. 라플라스 변환과 전달 함수

[푸리에 해석](../fourier-analysis/index.md)이 신호를 순수한 사인·코사인 진동의 합으로 분해한다면, **라플라스 변환(Laplace transform)** 은 거기에 지수적 감쇠·성장($e^{\sigma t}$)까지 결합한 복소 지수 함수 $e^{st}$ 로 신호와 시스템을 해석합니다. 이 변환의 가장 놀라운 마법은 시간에 대한 **미분 연산을 복소 변수 $s$ 의 곱셈으로 바꾼다**는 점입니다. 덕분에 미적분이 필요한 선형 미분방정식과 상태 공간 모델은 순수한 대수 방정식으로 변신하며, 시스템의 본질적인 입출력 특성은 단 하나의 유리함수인 **전달 함수(transfer function) $H(s) = C(sI - A)^{-1}B$** 로 응축됩니다. 이 장에서는 라플라스 변환의 정의와 미분 성질을 유도하고, 전달 함수의 **극점(pole)** 위치가 어떻게 시스템의 진동, 감쇠, 그리고 안정성을 결정하는지 살펴봅니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers* — Chapter 6 (The Laplace Transform) 및 선형 시스템의 전달 함수 이론
    - 공식 무료 PDF 및 웹 교재: <https://www.jirka.org/diffyqs/>

---

## 1. 라플라스 변환의 정의와 수렴 영역

$t \ge 0$ 에서 정의된 구간적 연속(piecewise continuous) 함수 $f(t)$ 에 대하여, **단측 라플라스 변환(unilateral Laplace transform)** $\mathcal{L}\{f\}(s) = F(s)$ 는 다음과 같이 정의됩니다.

$$
\mathcal{L}\{f(t)\}(s) = F(s) = \int_{0}^{\infty} f(t)\,e^{-st}\,dt
$$

여기서 $s = \sigma + i\omega \in \mathbb{C}$ 는 실수부 $\sigma = \operatorname{Re}(s)$ 와 허수부 $\omega = \operatorname{Im}(s)$ 를 갖는 **복소 주파수(complex frequency)** 변수입니다.

### 푸리에 변환과의 관계 및 수렴 영역(ROC)

푸리에 변환 $\int_{-\infty}^{\infty} f(t) e^{-i\omega t}\,dt$ 는 함수가 무한대로 갈 때 충분히 빠르게 $0$ 으로 줄어들어 절대 적분 가능($L^1$)해야만 수렴합니다([푸리에 해석](../fourier-analysis/index.md)). 반면 라플라스 변환은 $t \ge 0$ 의 인과적(causal) 신호에 $e^{-st} = e^{-\sigma t}e^{-i\omega t}$ 를 곱합니다. 설령 $f(t) = e^{2t}$ 처럼 시간에 따라 지수적으로 폭발하는 함수라 하더라도, $\sigma > 2$ 인 $s$ 를 고르면 감쇠 인자 $e^{-\sigma t}$ 가 $f(t)$ 의 성장을 눌러 주어 적분이 수렴합니다.

보다 엄밀하게, 어떤 상수 $M > 0$ 과 $c \in \mathbb{R}$ 및 $T \ge 0$ 이 존재하여 $t \ge T$ 인 모든 $t$ 에 대해

$$
|f(t)| \le M e^{ct}
$$

가 성립할 때 $f$ 를 **지수 위수(exponential order) $c$** 인 함수라고 합니다. 지수 위수 $c$ 인 구간적 연속 함수의 라플라스 변환 $F(s)$ 는 복소 평면의 우반평면

$$
\operatorname{Re}(s) > c
$$

에서 항상 절대 수렴하며 해석적(analytic)입니다. 이 반평면을 라플라스 변환의 **수렴 영역(Region of Convergence, ROC)** 이라고 부릅니다([실해석학](../real-analysis/index.md)).

### 주요 기본 함수의 라플라스 변환표

| 시간 영역 함수 $f(t)$ ($t \ge 0$) | 라플라스 변환 $F(s) = \mathcal{L}\{f(t)\}(s)$ | 수렴 영역 (ROC) |
| :--- | :--- | :--- |
| 단위 충격 $\delta(t)$ | $1$ | 전체 복소 평면 $\mathbb{C}$ |
| 단위 계단 $1$ (또는 $u(t)$) | $\dfrac{1}{s}$ | $\operatorname{Re}(s) > 0$ |
| 거듭제곱 $t^n$ ($n \in \mathbb{N}_0$) | $\dfrac{n!}{s^{n+1}}$ | $\operatorname{Re}(s) > 0$ |
| 지수 함수 $e^{at}$ ($a \in \mathbb{C}$) | $\dfrac{1}{s - a}$ | $\operatorname{Re}(s) > \operatorname{Re}(a)$ |
| 코사인 $\cos(\omega t)$ | $\dfrac{s}{s^2 + \omega^2}$ | $\operatorname{Re}(s) > 0$ |
| 사인 $\sin(\omega t)$ | $\dfrac{\omega}{s^2 + \omega^2}$ | $\operatorname{Re}(s) > 0$ |
| 감쇠 사인 $e^{-\alpha t}\sin(\omega t)$ | $\dfrac{\omega}{(s + \alpha)^2 + \omega^2}$ | $\operatorname{Re}(s) > -\alpha$ |

??? note "수식 배경과 전개: 기본 함수들의 라플라스 변환 직접 적분 유도"

    표에 있는 공식들이 정의 적분에서 어떻게 도출되는지 하나씩 직접 계산해 봅시다.

    여기서 사용하는 각 기호의 뜻은 다음과 같습니다.
    - $t \ge 0$: 시간 변수(라플라스 변환의 적분 구간은 $[0, \infty)$)
    - $s = \sigma + i\omega \in \mathbb{C}$: 복소 주파수($\sigma = \operatorname{Re}(s)$ 는 실수부)
    - $a \in \mathbb{C}$: 지수 성장·감쇠율 상수
    - $\omega \in \mathbb{R}$: 각주파수($\text{rad/s}$)

    **1단계: 지수 함수 $\mathcal{L}\{e^{at}\}(s) = \frac{1}{s - a}$**

    정의에 $f(t) = e^{at}$ 를 대입하고 지수 법칙으로 합칩니다.

    $$
    \mathcal{L}\{e^{at}\}(s) = \int_{0}^{\infty} e^{at} e^{-st}\,dt = \int_{0}^{\infty} e^{-(s - a)t}\,dt = \lim_{T \to \infty} \left[ \frac{e^{-(s - a)t}}{-(s - a)} \right]_{0}^{T}
    $$

    여기서 $\left|e^{-(s - a)T}\right| = e^{-\operatorname{Re}(s - a)T}$ 이므로, $\operatorname{Re}(s) > \operatorname{Re}(a)$ 일 때만 $T \to \infty$ 극한에서 상한 항이 $0$ 으로 수렴합니다. 하한 $t = 0$ 을 대입하면 다음을 얻습니다.

    $$
    \mathcal{L}\{e^{at}\}(s) = 0 - \frac{1}{-(s - a)} = \frac{1}{s - a} \qquad (\operatorname{Re}(s) > \operatorname{Re}(a))
    $$

    특히 $a = 0$ 을 넣으면 $\mathcal{L}\{1\}(s) = \frac{1}{s}$ ($\operatorname{Re}(s) > 0$) 이 됩니다.

    **2단계: 코사인과 사인($\cos(\omega t), \sin(\omega t)$)**

    오일러 공식 $e^{i\omega t} = \cos(\omega t) + i\sin(\omega t)$ 와 선형성을 이용하면 부분적분을 두 번 할 필요 없이 1단계 결과에 $a = i\omega$ 를 넣는 것만으로 끝납니다($\operatorname{Re}(s) > 0$).

    $$
    \mathcal{L}\{e^{i\omega t}\}(s) = \frac{1}{s - i\omega} = \frac{s + i\omega}{(s - i\omega)(s + i\omega)} = \frac{s}{s^2 + \omega^2} + i\frac{\omega}{s^2 + \omega^2}
    $$

    좌변이 $\mathcal{L}\{\cos(\omega t)\} + i\mathcal{L}\{\sin(\omega t)\}$ 이므로, $s$ 가 양의 실수일 때 실수부와 허수부를 각각 비교하면 $\mathcal{L}\{\cos(\omega t)\} = \frac{s}{s^2 + \omega^2}$, $\mathcal{L}\{\sin(\omega t)\} = \frac{\omega}{s^2 + \omega^2}$ 를 얻습니다. ($s$ 가 복소수일 때도 $a = -i\omega$ 인 식과 더하고 빼면 같은 두 공식이 나옵니다.)

    **3단계: 거듭제곱 $\mathcal{L}\{t^n\}(s) = \frac{n!}{s^{n+1}}$ (부분적분과 수학적 귀납법)**

    $n \ge 1$, $\operatorname{Re}(s) > 0$ 일 때 $u = t^n$, $dv = e^{-st}\,dt$ 로 부분적분을 적용합니다($du = n t^{n-1}dt$, $v = -\frac{1}{s}e^{-st}$).

    $$
    \mathcal{L}\{t^n\}(s) = \left[ -\frac{t^n e^{-st}}{s} \right]_{0}^{\infty} + \frac{n}{s}\int_{0}^{\infty} t^{n-1}e^{-st}\,dt = 0 + \frac{n}{s}\,\mathcal{L}\{t^{n-1}\}(s)
    $$

    이를 $n$ 번 반복하면 $\mathcal{L}\{t^n\}(s) = \frac{n}{s}\cdot\frac{n-1}{s}\cdots\frac{1}{s}\,\mathcal{L}\{1\}(s) = \frac{n!}{s^{n+1}}$ 이 도출됩니다.

---

## 2. 미분 성질과 합성곱 정리

라플라스 변환이 선형 미분방정식을 푸는 최강의 도구인 이유는 미분, 적분, 합성곱 연산을 단순한 다항식·유리식 대수로 바꿔 주기 때문입니다.

### 미분 성질 (Differentiation Property)

함수 $f(t)$ 가 연속이고 $f'(t)$ 가 $t \ge 0$ 에서 구간적 연속이며 지수 위수를 가질 때, 도함수의 라플라스 변환은 다음과 같습니다.

$$
\mathcal{L}\{f'(t)\}(s) = s F(s) - f(0^-)
$$

여기서 $f(0^-) = \lim_{t \to 0^-} f(t)$ 는 초기 시각 $t = 0$ 직전의 초기값입니다($t=0$ 에서 연속이면 그냥 $f(0)$). 같은 원리를 $f'(t)$ 에 한 번 더 적용하면 2계 도함수 공식이 나옵니다.

$$
\mathcal{L}\{f''(t)\}(s) = s\,\mathcal{L}\{f'(t)\}(s) - f'(0^-) = s^2 F(s) - s f(0^-) - f'(0^-)
$$

일반적으로 $n$ 계 도함수에 대해서는 다음이 성립합니다.

$$
\mathcal{L}\{f^{(n)}(t)\}(s) = s^n F(s) - s^{n-1}f(0^-) - s^{n-2}f'(0^-) - \cdots - f^{(n-1)}(0^-)
$$

이 식을 보면, 라플라스 변환은 미분방정식을 대수 방정식으로 바꿀 뿐 아니라 **초기 조건($f(0), f'(0), \dots$)까지 변환 식 내부에 자동으로 포함**한다는 것을 알 수 있습니다.

### 적분 성질과 합성곱 정리 (Convolution Theorem)

반대로 적분은 $s$ 로 나누는 연산에 대응합니다.

$$
\mathcal{L}\left\{\int_{0}^{t} f(\tau)\,d\tau\right\}(s) = \frac{1}{s}\,F(s)
$$

또한 두 인과적($t \ge 0$) 함수 $f, g$ 의 **인과 합성곱(causal convolution)** $(f * g)(t) = \int_{0}^{t} f(\tau)\,g(t - \tau)\,d\tau$ 에 대하여, 라플라스 영역에서도 푸리에 해석과 동일한 곱셈 성질이 성립합니다.

$$
\mathcal{L}\{(f * g)(t)\}(s) = \mathcal{L}\left\{\int_{0}^{t} f(\tau)\,g(t - \tau)\,d\tau\right\}(s) = F(s)\,G(s)
$$

??? note "수식 배경과 전개: 미분 성질과 인과 합성곱 정리 증명"

    미분 성질과 합성곱 정리가 왜 성립하는지 부분적분과 적분 순서 교환으로 직접 확인해 봅시다.

    여기서 사용하는 각 기호의 뜻은 다음과 같습니다.
    - $F(s) = \mathcal{L}\{f(t)\}(s)$, $G(s) = \mathcal{L}\{g(t)\}(s)$: 각 시간 함수의 라플라스 변환
    - $\tau$: 합성곱 적분 내부의 더미 시간 변수
    - $u = t - \tau$: 합성곱에서 경과 시간을 나타내는 치환 변수

    **1단계: 미분 성질 $\mathcal{L}\{f'(t)\}(s) = sF(s) - f(0^-)$ 증명**

    $\mathcal{L}\{f'(t)\}(s) = \int_{0^-}^{\infty} f'(t) e^{-st}\,dt$ 에 $u = e^{-st}$, $dv = f'(t)\,dt$ 로 부분적분을 적용합니다($du = -s e^{-st}\,dt$, $v = f(t)$).

    $$
    \int_{0^-}^{\infty} f'(t)e^{-st}\,dt = \Big[ f(t)e^{-st} \Big]_{0^-}^{\infty} - \int_{0^-}^{\infty} f(t)\bigl(-s e^{-st}\bigr)\,dt
    $$

    $f(t)$ 가 지수 위수 $c$ 를 가지므로 $\operatorname{Re}(s) > c$ 에서 $\lim_{t \to \infty} f(t)e^{-st} = 0$ 입니다. 하한 $t = 0^-$ 에서 $e^{-s\cdot 0} = 1$ 이므로 경계항은 $0 - f(0^-) = -f(0^-)$ 이 됩니다. 두 번째 적분에서 상수 $s$ 를 빼내면 정확히 $sF(s)$ 를 얻습니다.

    $$
    \mathcal{L}\{f'(t)\}(s) = sF(s) - f(0^-)
    $$

    **2단계: 인과 합성곱 정리 $\mathcal{L}\{f * g\}(s) = F(s)G(s)$ 증명**

    정의식에 합성곱 적분을 대입합니다.

    $$
    \mathcal{L}\{(f * g)(t)\}(s) = \int_{0}^{\infty} \left(\int_{0}^{t} f(\tau)\,g(t - \tau)\,d\tau\right) e^{-st}\,dt
    $$

    적분 영역은 $t$ 가 $0$ 부터 $\infty$ 까지 갈 때 $\tau$ 가 $0$ 부터 $t$ 까지 움직이는 삼각형 영역 $\{(\tau, t) : 0 \le \tau \le t < \infty\}$ 입니다. 푸비니 정리로 적분 순서를 $(\tau, t)$ 로 바꾸면, 바깥 변수 $\tau$ 는 $0 \le \tau < \infty$ 를 움직이고 안쪽 변수 $t$ 는 $\tau \le t < \infty$ 를 움직입니다.

    $$
    \mathcal{L}\{(f * g)(t)\}(s) = \int_{0}^{\infty} f(\tau) \left(\int_{\tau}^{\infty} g(t - \tau)\,e^{-st}\,dt\right) d\tau
    $$

    안쪽 적분에서 $u = t - \tau$ ($t = \tau + u$, $dt = du$) 로 치환하면 적분 구간 $t \in [\tau, \infty)$ 가 $u \in [0, \infty)$ 로 바뀝니다. 또한 $e^{-st} = e^{-s(\tau + u)} = e^{-s\tau}e^{-su}$ 로 분리됩니다.

    $$
    \int_{0}^{\infty} f(\tau)\,e^{-s\tau} \left(\int_{0}^{\infty} g(u)\,e^{-su}\,du\right) d\tau = \left(\int_{0}^{\infty} f(\tau)\,e^{-s\tau}\,d\tau\right)\left(\int_{0}^{\infty} g(u)\,e^{-su}\,du\right) = F(s)\,G(s)
    $$

    이렇게 두 변수가 완전히 분리되며 $F(s)G(s)$ 가 도출됩니다.

---

## 3. 상태 공간 모델과 전달 함수 $H(s) = C(sI - A)^{-1}B$

이제 라플라스 변환을 연속 시간 LTI 상태 공간 모델 전체에 적용해 봅시다.

$$
\mathbf{x}'(t) = A\mathbf{x}(t) + B\mathbf{u}(t), \qquad \mathbf{y}(t) = C\mathbf{x}(t) + D\mathbf{u}(t)
$$

상태 $\mathbf{x}(t) \in \mathbb{R}^N$, 입력 $\mathbf{u}(t) \in \mathbb{R}^M$, 출력 $\mathbf{y}(t) \in \mathbb{R}^P$ 의 각 성분별 라플라스 변환을 각각 $\mathbf{X}(s), \mathbf{U}(s), \mathbf{Y}(s)$ 라 표기합시다. 상태 방정식의 양변에 라플라스 변환을 취하고 미분 성질을 적용하면 다음과 같습니다.

$$
s\mathbf{X}(s) - \mathbf{x}(0) = A\mathbf{X}(s) + B\mathbf{U}(s)
$$

$\mathbf{X}(s)$ 가 포함된 항을 좌변으로 모아 단위 행렬 $I \in \mathbb{R}^{N \times N}$ 로 묶으면 선형 행렬 방정식을 얻습니다.

$$
(sI - A)\mathbf{X}(s) = \mathbf{x}(0) + B\mathbf{U}(s)
$$

$s$ 가 $A$ 의 고윳값이 아닌 한 $\det(sI - A) \neq 0$ 이므로 역행렬 $(sI - A)^{-1}$ 이 존재합니다. 양변 왼쪽에 $(sI - A)^{-1}$ 을 곱해 $\mathbf{X}(s)$ 를 풀면 상태의 라플라스 변환이 두 부분으로 깔끔하게 분해됩니다.

$$
\mathbf{X}(s) = \underbrace{(sI - A)^{-1}\mathbf{x}(0)}_{\text{영입력 응답 (초기 상태 효과)}} + \underbrace{(sI - A)^{-1}B\,\mathbf{U}(s)}_{\text{영상태 응답 (외부 입력 효과)}}
$$

이를 출력 방정식 $\mathbf{Y}(s) = C\mathbf{X}(s) + D\mathbf{U}(s)$ 에 대입하면 다음과 같습니다.

$$
\mathbf{Y}(s) = C(sI - A)^{-1}\mathbf{x}(0) + \bigl(C(sI - A)^{-1}B + D\bigr)\mathbf{U}(s)
$$

**전달 함수(transfer function)** 는 초기 상태가 영($\mathbf{x}(0) = \mathbf{0}$)일 때 입력 $\mathbf{U}(s)$ 에서 출력 $\mathbf{Y}(s)$ 로 가는 비율(선형 사상)로 정의됩니다.

$$
H(s) = C(sI - A)^{-1}B + D
$$

직달 항이 없는 엄밀히 진분수형(strictly proper) 상태 공간 모델($D = 0$, S4/Mamba 표준)에서는 우리가 가장 자주 마주하는 간결한 공식이 됩니다.

$$
H(s) = C(sI - A)^{-1}B
$$

### 행렬 지수와의 연결: 레졸벤트(Resolvent)

[3. 행렬 지수와 상태 천이 행렬](03-matrix-exponential.md)에서 우리는 같은 시스템의 임펄스 응답이 $h(t) = Ce^{At}B$ ($D = 0$, $t \ge 0$) 임을 확인했습니다. 실제로 행렬 지수 $e^{At}$ 의 라플라스 변환을 직접 계산해 보면 다음과 같습니다($sI$ 와 $A$ 는 가환이므로 $e^{-st}e^{At} = e^{-(sI - A)t}$).

$$
\mathcal{L}\{e^{At}\}(s) = \int_{0}^{\infty} e^{-st} e^{At}\,dt = \int_{0}^{\infty} e^{-(sI - A)t}\,dt = \Big[ -(sI - A)^{-1} e^{-(sI - A)t} \Big]_{0}^{\infty} = (sI - A)^{-1}
$$

즉, 행렬 $(sI - A)^{-1}$(수학에서는 $A$ 의 **레졸벤트(resolvent)** 라 부름)은 **행렬 지수 $e^{At}$ 의 라플라스 변환** 그 자체이며, 따라서 $H(s) = C(sI - A)^{-1}B$ 는 시간 영역 임펄스 응답 $h(t) = Ce^{At}B$ 의 라플라스 변환 $\mathcal{L}\{h(t)\}(s)$ 와 정확히 일치합니다!

??? note "수식 배경과 전개: 역행렬(여인자 행렬)로 보는 전달 함수 H(s)의 유리함수 구조"

    전달 함수 $H(s) = C(sI - A)^{-1}B$ 가 항상 $s$ 에 관한 **유리함수(rational function, 다항식/다항식)** 꼴이 되는 이유를 선형대수학의 여인자(adjugate) 공식으로 확인해 봅시다([선형대수학](../linear-algebra/index.md)).

    여기서 사용하는 각 기호의 뜻은 다음과 같습니다.
    - $\chi_A(s) = \det(sI - A)$: 행렬 $A$ 의 $N$ 차 특성다항식(characteristic polynomial)
    - $\operatorname{adj}(sI - A)$: 여인자 행렬의 전치 행렬(각 성분이 $s$ 에 관한 최대 $N-1$ 차 다항식)

    크라메르 공식 및 수반 행렬 성질에 따라 역행렬은 항상 행렬식으로 나눈 수반 행렬로 쓸 수 있습니다.

    $$
    (sI - A)^{-1} = \frac{\operatorname{adj}(sI - A)}{\det(sI - A)} = \frac{\operatorname{adj}(sI - A)}{\chi_A(s)}
    $$

    따라서 $D = 0$ 인 단일 입출력(SISO, $M=P=1$) 시스템의 전달 함수는 다음과 같이 표현됩니다.

    $$
    H(s) = \frac{C\,\operatorname{adj}(sI - A)\,B}{\det(sI - A)} = \frac{N(s)}{\chi_A(s)}
    $$

    - 분모 $\chi_A(s) = \det(sI - A)$ 는 최고차항 계수가 $1$ 인 **$N$ 차 다항식**입니다.
    - 분자 $N(s) = C\,\operatorname{adj}(sI - A)\,B$ 는 각 원소가 최대 $N-1$ 차 다항식들의 선형 결합이므로 **최대 $N-1$ 차 다항식**입니다(분자 차수 $<$ 분모 차수).
    - 만약 분자 $N(s)$ 와 분모 $\chi_A(s)$ 가 공통 인수 $(s - \lambda_k)$ 를 가지면 약분(pole-zero cancellation)이 일어납니다. 이는 해당 고유모드 $\lambda_k$ 가 입력 $B$ 로 제어되지 않거나 출력 $C$ 로 관측되지 않음을 뜻합니다. 약분이 없다면 **$H(s)$ 의 분모의 근은 정확히 행렬 $A$ 의 고윳값과 일치**합니다.

---

## 4. 극점(Poles), 영점(Zeros)과 시스템 안정성

유리함수 형태로 기약(약분을 모두 마친) 정리한 전달 함수를 $H(s) = \frac{N(s)}{D_{\text{den}}(s)}$ 라 합시다.

- **극점(Pole)**: 분모 다항식 $D_{\text{den}}(s) = 0$ 의 근 $p_1, p_2, \dots, p_r \in \mathbb{C}$. 약분이 일어나지 않았다면 $A$ 의 고윳값 집합과 같습니다. 극점에서는 $|H(s)| \to \infty$ 로 발산합니다.
- **영점(Zero)**: 분자 다항식 $N(s) = 0$ 의 근 $z_1, z_2, \dots, z_q \in \mathbb{C}$. 영점 주파수에서는 입력이 들어와도 출력이 $H(z_j) = 0$ 으로 차단됩니다.

### 부분분수 전개와 시간 영역 거동

기약 전달 함수 $H(s)$ 를 부분분수로 전개하면 각 극점 $p_k$ 가 시간 영역 임펄스 응답 $h(t)$ 에서 어떤 파형을 만드는지 한눈에 보입니다.

1. **단순 실수 극점 $p = -\alpha$**: 항 $\frac{r}{s - p} = \frac{r}{s + \alpha}$ 는 시간 영역에서 $r e^{-\alpha t}$ 를 만듭니다.
   - $p < 0$ ($\alpha > 0$): 시간이 갈수록 $0$ 으로 지수 감쇠
   - $p > 0$ ($\alpha < 0$): 시간이 갈수록 지수 발산
2. **복소 켤레 극점 $p = \sigma \pm i\omega$ ($\omega > 0$)**: 실계수 시스템에서는 복소 극점이 항상 켤레 쌍으로 나타나며, 두 항을 합치면 $e^{\sigma t}(c_1 \cos(\omega t) + c_2 \sin(\omega t))$ 가 됩니다.
   - $\sigma = \operatorname{Re}(p) < 0$: 진동하면서 $0$ 으로 감쇠(감쇠 진동)
   - $\sigma = \operatorname{Re}(p) = 0$: 진폭이 줄지 않는 영구 진동(지속 진동)
   - $\sigma = \operatorname{Re}(p) > 0$: 진폭이 지수적으로 커지며 발산
3. **중복도 $m \ge 2$ 인 중복 극점 $p$**: 항 $\frac{r}{(s - p)^m}$ 은 시간 영역에서 $\frac{r}{(m-1)!} t^{m-1} e^{pt}$ 를 만듭니다.
   - 만약 $\operatorname{Re}(p) < 0$ 이면 $t^{m-1}$ 의 다항식 성장보다 $e^{\operatorname{Re}(p)t}$ 의 지수 감쇠가 훨씬 빠르므로 여전히 $t \to \infty$ 일 때 $0$ 으로 수렴합니다.
   - 그러나 **허수축($\operatorname{Re}(p) = 0$) 위에 중복 극점**이 놓이면(예: $H(s) = \frac{1}{s^2}$, 이중 적분기), $e^{0 \cdot t} = 1$ 이므로 $t^{m-1}$ 항이 살아남아 $h(t) = t \to \infty$ 로 **발산**합니다!

<figure markdown>
![극점 위치와 그에 대응하는 임펄스 응답](images/05-poles-responses.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 극점 위치와 임펄스 응답</span>

왼쪽은 $\frac{1}{s+1}$ 과 $\frac{1}{(s-\sigma)^2+4}$ ($\sigma = -1,\, 0,\, 0.3$) 의 극점이고, 오른쪽은 같은 색의 임펄스 응답입니다. 좌반평면의 극점 $-1$ 과 $-1 \pm 2i$ 는 감쇠하는 응답을 만듭니다. 허수축 위의 $\pm 2i$ 는 진폭이 일정한 진동을, 우반평면의 $0.3 \pm 2i$ 는 커지는 진동을 만듭니다.
</figcaption>
</figure>

### 안정성 판정 기준 (BIBO 안정성 vs 내부 점근 안정성)

제어와 신호 처리에서는 두 가지 핵심 안정성 기준을 구분합니다.

- **내부 점근 안정성 (Internal Asymptotic Stability)**: 초기 상태 $\mathbf{x}(0)$ 에 의한 자율 시스템 $\mathbf{x}'(t) = A\mathbf{x}(t)$ 의 해가 $t \to \infty$ 일 때 $\mathbf{0}$ 으로 수렴할 필요충분조건은 행렬 $A$ 의 **모든 고윳값** $\lambda_i$ 가 복소 평면의 열린 좌반평면(open left-half plane, $\mathbb{C}_-$)에 놓이는 것입니다([2. 선형 미분방정식 계와 고유모드](02-linear-ode-systems.md), [6. 비선형 계, 평형점과 리아푸노프 안정성](06-nonlinear-stability.md)).

$$
\operatorname{Re}(\lambda_i) < 0 \qquad (\forall\,i = 1, \dots, N)
$$

- **BIBO 안정성 (Bounded-Input Bounded-Output Stability)**: 임의의 유계 입력($\sup_{t \ge 0} |u(t)| < \infty$)에 대해 출력 $y(t) = (h * u)(t)$ 역시 항상 유계일 필요충분조건은 임펄스 응답이 절대 적분 가능($\int_0^\infty |h(t)|\,dt < \infty$)인 것입니다. 진분수 유리함수 $H(s)$ 에 대해 이는 **전달 함수 $H(s)$ 의 모든 극점 $p_k$ 가 열린 좌반평면에 놓이는 것**과 동치입니다.

$$
\operatorname{Re}(p_k) < 0 \qquad (\forall\,\text{극점 } p_k)
$$

> **주의**: 극점-영점 약분이 없다면 두 안정성은 완전히 일치합니다. 다만 극점-영점 약분이 있는 비가관측·비가제어 시스템에서는 전달 함수 $H(s)$ 가 BIBO 안정하더라도 내부 상태 $\mathbf{x}(t)$ 에 숨어 있는 불안정 모드($\operatorname{Re}(\lambda) > 0$)가 폭발할 수 있습니다. 또한 안정한 시스템($\operatorname{Re}(p_k) < 0$)에 대해서는 허수축 $s = i\omega$ 이 ROC 에 포함되므로, $H(s)$ 에 $s = i\omega$ 를 대입하는 것만으로 **주파수 응답 $H(i\omega)$** 을 즉시 얻습니다([푸리에 해석](../fourier-analysis/index.md)).

### 이산 시간 $z$-변환과의 기하학적 대응

[4. 연속 시스템의 이산화](04-discretization-zoh.md)에서 배운 이산 시스템 $\mathbf{x}_{k+1} = \bar{A}\mathbf{x}_k + \bar{B}\mathbf{u}_k$ 에 $z$-변환을 취하면 이산 전달 함수 $H_d(z) = C(zI - \bar{A})^{-1}\bar{B}$ 를 얻습니다.

- **ZOH** 에서는 $\mu = e^{\Delta \lambda}$ 이므로 $\operatorname{Re}(\lambda) < 0 \iff |\mu| = e^{\Delta \operatorname{Re}(\lambda)} < 1$
- **쌍선형 변환** 에서는 $\mu = \frac{1 + \Delta \lambda / 2}{1 - \Delta \lambda / 2}$ 이므로 $\operatorname{Re}(\lambda) < 0 \iff |\mu| < 1$

즉, 연속 $s$-평면의 안정 영역인 **좌반평면 $\operatorname{Re}(s) < 0$** 은 이산 $z$-평면의 안정 영역인 **단위원 내부 $|z| < 1$** 에 정확히 대응합니다.

---

## 5. 구체적 수치 예제: 감쇠 조화 진동자의 전달 함수와 응답

감쇠가 있는 질량-용수철-감쇠기 시스템을 나타내는 다음 2계 상미분방정식을 생각해 봅시다($t \ge 0$, 초기 상태 정지 $y(0) = 0, y'(0) = 0$).

$$
y''(t) + 2y'(t) + 5y(t) = u(t)
$$

### 1단계: 상태 공간 표현 $(A, B, C, D)$ 로 변환

상태 변수를 $x_1(t) = y(t)$, $x_2(t) = y'(t)$ 로 두면 $x_1' = x_2$ 이고 $x_2' = y'' = -5x_1 - 2x_2 + u$ 이므로 행렬은 다음과 같습니다.

$$
A = \begin{pmatrix} 0 & 1 \\ -5 & -2 \end{pmatrix}, \qquad B = \begin{pmatrix} 0 \\ 1 \end{pmatrix}, \qquad C = \begin{pmatrix} 1 & 0 \end{pmatrix}, \qquad D = 0
$$

### 2단계: $H(s) = C(sI - A)^{-1}B$ 계산

먼저 $(sI - A)$ 와 그 행렬식(특성다항식)을 구합니다.

$$
sI - A = \begin{pmatrix} s & -1 \\ 5 & s + 2 \end{pmatrix}, \qquad \det(sI - A) = s(s + 2) - (-1)(5) = s^2 + 2s + 5
$$

$2\times 2$ 역행렬 공식을 적용하면 레졸벤트 행렬을 얻습니다.

$$
(sI - A)^{-1} = \frac{1}{s^2 + 2s + 5}\begin{pmatrix} s + 2 & 1 \\ -5 & s \end{pmatrix}
$$

이제 양쪽에 $C = (1\;\;0)$ 과 $B = (0\;\;1)^\top$ 를 곱하면 $1$ 행 $2$ 열 성분이 뽑혀 나옵니다.

$$
H(s) = \begin{pmatrix} 1 & 0 \end{pmatrix} \frac{1}{s^2 + 2s + 5}\begin{pmatrix} s + 2 & 1 \\ -5 & s \end{pmatrix} \begin{pmatrix} 0 \\ 1 \end{pmatrix} = \frac{1}{s^2 + 2s + 5}
$$

(원래 2계 방정식 양변을 바로 라플라스 변환해도 $(s^2 + 2s + 5)Y(s) = U(s) \implies H(s) = \frac{1}{s^2 + 2s + 5}$ 로 동일한 결과를 얻습니다!)

### 3단계: 극점 분석과 안정성·응답 확인

분모 $s^2 + 2s + 5 = (s + 1)^2 + 2^2 = 0$ 을 풀면 두 개의 복소 켤레 극점을 얻습니다.

$$
p_1, p_2 = -1 \pm 2i
$$

- **안정성**: 두 극점 모두 실수부가 $\operatorname{Re}(p_{1,2}) = -1 < 0$ 이므로 시스템은 **내부 점근 안정이며 동시에 BIBO 안정**입니다.
- **거동 예측**: 허수부 $\omega = 2$ 에 의해 각주파수 $2\,\text{rad/s}$ 로 진동하면서, 실수부 $-1$ 에 의해 포락선 $e^{-t}$ 를 따라 감쇠할 것임을 시간 영역 해를 풀기 전부터 즉시 예측할 수 있습니다.
- **임펄스 응답 $h(t)$**: $H(s) = \frac{1}{2}\cdot\frac{2}{(s + 1)^2 + 2^2}$ 에 라플라스 변환표의 감쇠 사인 공식을 적용하면 다음과 같습니다.

$$
h(t) = \mathcal{L}^{-1}\{H(s)\}(t) = \frac{1}{2}e^{-t}\sin(2t) \qquad (t \ge 0)
$$

- **단위 계단 응답 ($u(t) = 1 \implies U(s) = \frac{1}{s}$)**: $Y(s) = H(s)U(s) = \frac{1}{s(s^2 + 2s + 5)}$ 를 부분분수로 전개해 역변환하면 다음과 같습니다.

$$
y(t) = \frac{1}{5}\left(1 - e^{-t}\cos(2t) - \frac{1}{2}e^{-t}\sin(2t)\right) \qquad (t \ge 0)
$$

시간이 충분히 흐르면($t \to \infty$) 과도 진동 항이 모두 사라지고 직류 이득 $H(0) = \frac{1}{0^2 + 2(0) + 5} = \frac{1}{5} = 0.2$ 로 수렴합니다.

<figure markdown>
![감쇠 조화 진동자의 임펄스 응답과 단위 계단 응답](images/05-oscillator-response.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 감쇠 조화 진동자의 임펄스 응답과 계단 응답</span>

극점 $-1 \pm 2i$ 의 실수부가 포락선 $e^{-t}$ 를, 허수부가 진동 주기 $\pi$ 를 정합니다. 계단 응답은 $t = \pi/2$ 에서 최댓값 $0.2416$ 에 이른 뒤 직류 이득 $H(0) = 0.2$ 로 수렴합니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 계단 응답의 부분분수 전개와 시간 영역 복원"

    계단 응답 $Y(s) = \frac{1}{s(s^2 + 2s + 5)}$ 를 어떻게 부분분수로 쪼개어 $y(t)$ 를 복원하는지 단계별로 계산해 봅시다.

    여기서 사용하는 각 기호의 뜻은 다음과 같습니다.
    - $A_0, B_1, B_0 \in \mathbb{R}$: 부분분수 전개에서 결정해야 할 미정 상수 계수

    **1단계: 부분분수 꼴 설정 및 통분**

    분모가 1차 인수 $s$ 와 기약 2차 인수 $s^2 + 2s + 5$ 의 곱이므로 다음과 같이 놓습니다.

    $$
    \frac{1}{s(s^2 + 2s + 5)} = \frac{A_0}{s} + \frac{B_1 s + B_0}{s^2 + 2s + 5}
    $$

    양변에 $s(s^2 + 2s + 5)$ 를 곱해 분자를 비교합니다.

    $$
    1 = A_0(s^2 + 2s + 5) + (B_1 s + B_0)s = (A_0 + B_1)s^2 + (2A_0 + B_0)s + 5A_0
    $$

    **2단계: 계수 비교**

    - 상수항: $5A_0 = 1 \implies A_0 = \frac{1}{5}$
    - $s^2$ 항: $A_0 + B_1 = 0 \implies B_1 = -\frac{1}{5}$
    - $s$ 항: $2A_0 + B_0 = 0 \implies B_0 = -\frac{2}{5}$

    따라서 $Y(s)$ 는 다음과 같이 정리됩니다.

    $$
    Y(s) = \frac{1}{5}\left(\frac{1}{s} - \frac{s + 2}{s^2 + 2s + 5}\right)
    $$

    **3단계: 완전제곱식 변형 및 역라플라스 변환**

    분모를 $(s + 1)^2 + 2^2$ 로 쓰고, 분자 $s + 2$ 를 $(s + 1) + 1$ 로 쪼개어 감쇠 코사인·사인 꼴에 맞춥니다.

    $$
    \frac{s + 2}{(s + 1)^2 + 2^2} = \frac{s + 1}{(s + 1)^2 + 2^2} + \frac{1}{2}\cdot\frac{2}{(s + 1)^2 + 2^2}
    $$

    변환표($\mathcal{L}\{e^{-t}\cos(2t)\} = \frac{s+1}{(s+1)^2+2^2}$, $\mathcal{L}\{e^{-t}\sin(2t)\} = \frac{2}{(s+1)^2+2^2}$)를 항별로 적용하면 최종 해를 얻습니다.

    $$
    y(t) = \frac{1}{5}\left(1 - e^{-t}\cos(2t) - \frac{1}{2}e^{-t}\sin(2t)\right)
    $$

    검산으로 $t = 0$ 을 대입하면 $y(0) = \frac{1}{5}(1 - 1 - 0) = 0$, 미분 후 $t = 0$ 을 대입하면 $y'(0) = \frac{1}{5}\bigl(e^{-0}\cos 0 + 2\sin 0 - \frac{1}{2}(-\sin 0 + 2\cos 0)\bigr) = \frac{1}{5}(1 - 1) = 0$ 이 되어 초기 조건까지 완벽히 일치합니다.

---

## AI·딥러닝과의 연결

- **S4의 코시 커널(Cauchy Kernel) 가속과 전달 함수**: 구조화된 상태 공간 모델(S4)이 길이 $L$ 인 시퀀스의 합성곱 커널을 $O(L \log L)$ 에 가깝게 계산하는 핵심 비결은 시간 영역 행렬 거듭제곱 $C\bar{A}^k\bar{B}$ 를 직접 구하는 대신, 단위근(roots of unity) $z_j = e^{2\pi i j / L}$ 에서 **절단된 $z$-전달 함수 $H_d(z_j)$ 를 평가**하는 데 있습니다. 쌍선형 변환을 거치면 이 평가는 연속 전달 함수 $H(s_j) = C(s_j I - A)^{-1}B$ 의 계산으로 환원되며, DPLR(대각+저계수) 행렬 $A = \Lambda - PQ^*$ 와 우드베리(Woodbury) 항등식을 결합하면 $(s_j I - \Lambda)^{-1}$ 이 **코시 행렬(Cauchy matrix) $\frac{1}{s_j - \lambda_i}$** 곱셈으로 귀결되어 초고속 연산이 가능해집니다([NVIDIA Mamba 계열 모델](../../llm-models/nvidia-mamba.md), [7. 상태 공간 모델(SSM)과 Mamba의 수학](07-ssm-mamba-ai.md)).
- **극점 배치와 장기 문맥(Long Context) 기억**: 전달 함수의 극점 실수부 $\operatorname{Re}(p_i)$ 는 곧 모델의 **기억 반감기(memory timescale)** 입니다. $\operatorname{Re}(p_i)$ 가 음수이되 $0$ 에 가까울수록($\operatorname{Re}(p_i) \to 0^-$) 임펄스 응답 $e^{\operatorname{Re}(p_i)t}$ 가 천천히 감쇠하여 수만 토큰 전의 문맥을 오래 보존할 수 있고([긴 문맥 처리](../../ai/llm-techniques/02-long-context.md), [선형 어텐션](../../ai/attention/07-linear-attention.md)), 반대로 $\operatorname{Re}(p_i) < 0$ 이 크면 최근 토큰만 빠르게 반영합니다. 반대로 학습 중 잘못된 매개변수화로 인해 $\operatorname{Re}(p_i) > 0$ 인 극점이 하나라도 생기면 순환 추론 시 활성화 값이 지수적으로 폭발하므로(이는 [RNN](../../ai/d2l/06-rnn.md)의 기울기·상태 폭발 문제와 같습니다), 현대 SSM(S4D, Mamba 등)은 $A = -\exp(A_{\log})$ 처럼 매개변수를 지수화하여 모든 극점이 엄격히 좌반평면($\operatorname{Re}(p_i) < 0$) 안에 머물도록 구조적으로 강제합니다.
- **스펙트럼 필터링으로서의 시퀀스 모델링**: 안정한 시스템의 전달 함수에 $s = i\omega$ 를 대입한 주파수 응답 $H(i\omega) = C(i\omega I - A)^{-1}B$ 은 시퀀스 모델이 어떤 주파수 대역(장기 추세인 저주파 vs 국소 변화인 고주파)을 통과시키고 감쇠시키는지 보여 주는 설계 도면 역할을 합니다([푸리에 해석](../fourier-analysis/index.md)).

---

## 정리

| 개념 / 공식 | 수식 표현 | 핵심 의미 |
| :--- | :--- | :--- |
| **라플라스 변환** | $F(s) = \int_0^\infty f(t)e^{-st}\,dt$ | 감쇠 인자 $e^{-\sigma t}$ 로 지수 성장 신호까지 주파수화 |
| **미분 성질** | $\mathcal{L}\{f'(t)\} = sF(s) - f(0^-)$ | 미분 연산 $\to$ 대수적 $s$ 곱셈 + 초기 조건 반영 |
| **인과 합성곱 정리** | $\mathcal{L}\{\int_0^t f(\tau)g(t-\tau)d\tau\} = F(s)G(s)$ | 시간 합성곱 $\to$ $s$-영역 전달 함수 곱셈 |
| **상태 공간 전달 함수** | $H(s) = C(sI - A)^{-1}B + D$ | 행렬 지수 $e^{At}$ 의 라플라스 변환으로 얻은 입출력 유리함수 |
| **안정성 기준** | 모든 극점 $\operatorname{Re}(p_k) < 0$ | 좌반평면 극점 $\iff$ 지수 감쇠 및 BIBO 안정성 |

- 행렬 지수 $e^{At}$ 와 임펄스 응답 $Ce^{At}B$ 의 시간 영역 유도는 [3. 행렬 지수와 상태 천이 행렬](03-matrix-exponential.md)을 참고하십시오.
- 전달 함수 $H(s)$ 의 극점이 놓인 연속 좌반평면($\operatorname{Re}(s) < 0$)이 이산화 후 단위원 내부($|z| < 1$)로 어떻게 옮겨가는지는 [4. 연속 시스템의 이산화: ZOH와 쌍선형 변환](04-discretization-zoh.md)에서 확인했습니다.
- 비선형 미분방정식에서의 평형점 안정성과 선형 계의 고윳값 판정법 확장은 다음 장인 [6. 비선형 계, 평형점과 리아푸노프 안정성](06-nonlinear-stability.md)에서 이어집니다.
- 전달 함수와 이산화 이론이 S4와 Mamba 아키텍처에 통합되는 전체 그림은 [7. 상태 공간 모델(SSM)과 Mamba의 수학](07-ssm-mamba-ai.md)에서 다룹니다.
