---
title: "4. 합성곱 정리와 필터링"
tags:
  - math
  - fourier-analysis
---

# 4. 합성곱 정리와 필터링

신호를 다룰 때 우리는 원신호에 이동 평균을 취해 노이즈를 줄이거나, 오디오에 잔향(reverb)을 입히고, 이미지의 경계를 흐리게(blur) 만들거나 윤곽선을 추출합니다. 이 모든 연산의 수학적 뼈대가 바로 **합성곱(convolution)** 입니다. 시간 영역에서 합성곱은 두 함수를 뒤집고 밀어가며 적분해야 하는 다소 무거운 연산이지만, 푸리에 변환을 거쳐 주파수 영역으로 건너가면 놀랍게도 **단순한 점별 곱셈(pointwise multiplication)** 으로 바뀝니다. 이 **합성곱 정리(Convolution Theorem)** 덕분에 선형 시불변(LTI) 시스템의 거동과 주파수 필터링이 대수적인 곱셈만으로 명쾌하게 해석됩니다.

!!! info "원문과 자료"

    - 주 교재: Brad G. Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261 Lecture Notes / AMS Pure and Applied Undergraduate Texts, Vol. 33) — Chapter 3 (Convolution & Filtering)
    - 공식 강의 자료 및 무료 PDF: Stanford Engineering Everywhere EE 261 (<https://see.stanford.edu/Course/EE261>, 강의 노트 PDF: <https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf>)

---

## 1. 합성곱 적분의 정의와 직관

[3장](03-fourier-transform.md)에서 정의한 연속 푸리에 변환 쌍을 다시 떠올려 봅시다. 오스굿(Osgood) 교재의 표준 표기인 일반 주파수 $s$ (단위: $\text{Hz}$, 주기당 순환 수)를 사용하면 푸리에 변환과 역변환은 다음과 같습니다.

$$
\hat{f}(s) = \mathcal{F}f(s) = \int_{-\infty}^{\infty} f(t)\,e^{-2\pi i s t}\,dt, \qquad f(t) = \mathcal{F}^{-1}\hat{f}(t) = \int_{-\infty}^{\infty} \hat{f}(s)\,e^{2\pi i s t}\,ds
$$

이제 두 함수 $f, g$ 의 **합성곱(convolution)** $f * g$ 를 다음과 같이 정의합니다.

$$
(f * g)(t) = \int_{-\infty}^{\infty} f(\tau)\,g(t - \tau)\,d\tau
$$

이 적분이 수렴하기 위한 가장 기본적인 충분조건은 $f, g \in L^1(\mathbb{R})$ (절대 적분 가능, $\int_{-\infty}^{\infty} |f(t)|\,dt < \infty$) 이지만, 한쪽이 $L^1$ 이고 다른 한쪽이 유계 함수이거나 $L^2(\mathbb{R})$ 에 속할 때도 잘 정의됩니다([실해석학](../real-analysis/index.md)).

### 기하학적·물리적 직관: 뒤집어 밀기 vs 충격의 중첩

합성곱 적분 $(f * g)(t)$ 를 이해하는 두 가지 관점이 있습니다.

1. **가중 이동 평균(Weighted Moving Average)**: 변수 $\tau$ 에 대해 $g(t - \tau)$ 는 함수 $g(\tau)$ 를 원점 기준으로 좌우 반전($-\tau$)한 뒤 $t$ 만큼 평행 이동시킨 함수입니다. 만약 $g$ 가 폭이 좁고 면적이 $1$ 인 종 모양(예: 가우시안)이라면, $(f * g)(t)$ 는 시점 $t$ 주변의 $f(\tau)$ 값들을 $g$ 의 모양대로 가중 평균하여 매끈하게 다듬은 값이 됩니다.
2. **과거 충격 반응의 중첩(Superposition of Responses)**: 물리 시스템에 시간 $\tau$ 마다 세기 $f(\tau)\,d\tau$ 인 입력 충격이 들어온다고 합시다. 한 번의 단위 충격이 들어온 지 $\Delta t = t - \tau$ 시간이 지난 뒤 시스템에 남아 있는 잔향(응답)이 $g(t - \tau)$ 라면, 현재 시점 $t$ 에 관찰되는 전체 출력은 과거 모든 시점 $\tau$ 에서 발생한 충격의 잔향을 전부 더한 적분 $\int_{-\infty}^{\infty} f(\tau)\,g(t - \tau)\,d\tau$ 가 됩니다.

### 합성곱의 주요 대수적 성질

일반 곱셈과 놀라울 정도로 닮은 대수적 법칙이 성립합니다.

- **교환법칙(Commutativity)**: $f * g = g * f$
- **결합법칙(Associativity)**: $(f * g) * h = f * (g * h)$
- **분배법칙(Distributivity)**: $f * (g + h) = f * g + f * h$
- **평행 이동 불변성**: $(\tau_a f) * g = \tau_a (f * g) = f * (\tau_a g)$, 여기서 $(\tau_a f)(t) = f(t - a)$
- **미분 및 매끈화(Smoothing)**: 적분과 미분의 교환이 가능할 때 다음이 성립합니다.

$$
\frac{d}{dt}(f * g)(t) = (f' * g)(t) = (f * g')(t)
$$

즉, 두 함수 중 **하나만** 매끄럽게 미분 가능해도(예: 불연속 계단 함수 $f$ 와 매끄러운 가우시안 $g$) 합성곱 결과 $f * g$ 는 미분 가능한 매끄러운 함수가 됩니다. 확률론에서 서로 독립인 두 연속 확률변수 $X, Y$ 의 합 $Z = X + Y$ 의 확률밀도함수가 각 밀도함수의 합성곱 $f_Z = f_X * f_Y$ 로 주어지는 것도 같은 적분 구조 때문입니다([확률론](../probability/index.md)).

??? note "수식 배경과 전개: 합성곱의 교환법칙과 적분 면적 보존 증명"

    합성곱이 왜 순서에 무관한지($f * g = g * f$) 변수 치환으로 직접 확인해 봅시다.
    
    여기서 각 기호의 뜻은 다음과 같습니다.
    - $t$: 출력을 평가하는 고정된 현재 시각(외부 변수)
    - $\tau$: 적분 내부에서 움직이는 더미(dummy) 시간 변수
    - $u = t - \tau$: 새로운 치환 변수(입력 시점 $\tau$ 로부터 현재 $t$ 까지 흐른 경과 시간)

    먼저 정의식에서 출발합니다.

    $$
    (f * g)(t) = \int_{-\infty}^{\infty} f(\tau)\,g(t - \tau)\,d\tau
    $$

    $u = t - \tau$ 로 치환하면 $\tau = t - u$ 이고, 고정된 $t$ 에 대해 미분소는 $du = -d\tau$ (즉 $d\tau = -du$) 가 됩니다. 적분 구간은 $\tau = -\infty$ 일 때 $u = +\infty$, $\tau = +\infty$ 일 때 $u = -\infty$ 로 반전됩니다.

    $$
    (f * g)(t) = \int_{+\infty}^{-\infty} f(t - u)\,g(u)\,(-du) = \int_{-\infty}^{\infty} g(u)\,f(t - u)\,du = (g * f)(t)
    $$

    부호 $-$ 가 적분 상하한의 순서를 다시 원래대로 되돌려 놓으면서 정확히 $(g * f)(t)$ 가 얻어집니다.

    같은 치환과 적분 순서 교환(푸비니 정리)을 쓰면 합성곱의 전체 면적(적분값) 성질도 바로 나옵니다. $f, g \in L^1(\mathbb{R})$ 일 때:

    $$
    \int_{-\infty}^{\infty} (f * g)(t)\,dt = \int_{-\infty}^{\infty} \left(\int_{-\infty}^{\infty} f(\tau)\,g(t - \tau)\,d\tau\right) dt = \int_{-\infty}^{\infty} f(\tau) \left(\int_{-\infty}^{\infty} g(t - \tau)\,dt\right) d\tau
    $$

    안쪽 적분에서 $u = t - \tau$ 로 두면 $\int_{-\infty}^{\infty} g(t - \tau)\,dt = \int_{-\infty}^{\infty} g(u)\,du$ 로 $\tau$ 에 무관한 상수가 됩니다. 따라서 다음을 얻습니다.

    $$
    \int_{-\infty}^{\infty} (f * g)(t)\,dt = \left(\int_{-\infty}^{\infty} f(\tau)\,d\tau\right)\left(\int_{-\infty}^{\infty} g(u)\,du\right)
    $$

    특히 커널 $g$ 의 총 면적이 $\int_{-\infty}^{\infty} g(u)\,du = 1$ 로 정규화되어 있으면, 합성곱 후에도 신호의 총 적분량(직류 성분, 평균 에너지가 아닌 전체 합)이 그대로 보존됩니다.

---

## 2. 합성곱 정리: 시간 영역 합성곱 = 주파수 영역 곱셈

푸리에 해석이 과학과 공학에서 절대적인 위상을 차지하는 가장 결정적인 이유는 다음 정리 때문입니다.

### 정리 (합성곱 정리, Convolution Theorem)

$f, g \in L^1(\mathbb{R})$ (또는 적절한 완만 증가/급감소 함수 공간)에 대하여 다음이 성립합니다.

1. **시간 영역 합성곱 $\leftrightarrow$ 주파수 영역 곱셈**:

$$
\mathcal{F}(f * g)(s) = \mathcal{F}f(s)\,\mathcal{F}g(s) \qquad \Longleftrightarrow \qquad \widehat{f * g}(s) = \hat{f}(s)\,\hat{g}(s)
$$

2. **쌍대 정리: 시간 영역 곱셈 $\leftrightarrow$ 주파수 영역 합성곱**:

$$
\mathcal{F}(f \cdot g)(s) = (\hat{f} * \hat{g})(s) = \int_{-\infty}^{\infty} \hat{f}(u)\,\hat{g}(s - u)\,du
$$

오스굿의 $e^{-2\pi i s t}$ 표기법에서는 양쪽 공식 어디에도 $2\pi$ 나 $\sqrt{2\pi}$ 같은 비례 상수가 끼어들지 않고 완벽히 대칭적인 형태를 이룹니다. 만약 각주파수 $\omega = 2\pi s$ 와 비대칭 변환 $\tilde{f}(\omega) = \int f(t) e^{-i\omega t} dt$ 를 쓴다면, 시간 합성곱 $\widetilde{f * g}(\omega) = \tilde{f}(\omega)\tilde{g}(\omega)$ 에는 상수가 없지만 쌍대 곱셈 정리 $\widetilde{f \cdot g}(\omega) = \frac{1}{2\pi}(\tilde{f} * \tilde{g})(\omega)$ 에는 $\frac{1}{2\pi}$ 인자가 붙습니다.

이 정리가 주는 실용적 의미는 막대합니다. 두 신호를 합성곱하려면 원래는 모든 출력 시점 $t$ 마다 전체 구간에 걸친 적분을 새로 계산해야 하지만, 푸리에 공간에서는 각 주파수 $s$ 의 스펙트럼 값 두 개를 단순히 곱한 뒤 역변환하면 끝납니다.

??? note "수식 배경과 전개: 합성곱 정리의 푸비니(Fubini) 적분 순서 교환 증명"

    왜 시간 영역의 복잡한 적분 $(f * g)(t)$ 가 주파수 영역에서는 깔끔한 곱 $\hat{f}(s)\hat{g}(s)$ 로 풀리는지, 한 줄씩 따라가며 증명해 봅시다.

    여기서 기호는 다음과 같습니다.
    - $s \in \mathbb{R}$: 일반 주파수($\text{Hz}$)
    - $f, g \in L^1(\mathbb{R})$: 절대 적분 가능한 두 입력 함수
    - $e^{-2\pi i s t}$: 주파수 $s$ 에 해당하는 복소지수 푸리에 기저 함수

    먼저 $(f * g)$ 의 푸리에 변환 정의를 그대로 적습니다.

    $$
    \widehat{f * g}(s) = \int_{-\infty}^{\infty} (f * g)(t)\,e^{-2\pi i s t}\,dt = \int_{-\infty}^{\infty} \left(\int_{-\infty}^{\infty} f(\tau)\,g(t - \tau)\,d\tau\right) e^{-2\pi i s t}\,dt
    $$

    $f, g \in L^1(\mathbb{R})$ 이므로 이중적분의 절대치 적분 $\iint |f(\tau)||g(t-\tau)|\,d\tau\,dt = \|f\|_{L^1}\|g\|_{L^1} < \infty$ 가 유한합니다. 따라서 **푸비니 정리(Fubini's theorem)** 에 의해 $t$ 적분과 $\tau$ 적분의 순서를 안전하게 바꿀 수 있습니다.

    $$
    \widehat{f * g}(s) = \int_{-\infty}^{\infty} f(\tau) \left(\int_{-\infty}^{\infty} g(t - \tau)\,e^{-2\pi i s t}\,dt\right) d\tau
    $$

    이제 지수 부분 $e^{-2\pi i s t}$ 를 $\tau$ 와 $(t - \tau)$ 로 쪼개기 위해 지수에 $-2\pi i s \tau + 2\pi i s \tau = 0$ 을 끼워 넣습니다.

    $$
    e^{-2\pi i s t} = e^{-2\pi i s (t - \tau)}\,e^{-2\pi i s \tau}
    $$

    $e^{-2\pi i s \tau}$ 는 안쪽의 $t$ 적분에 대해 상수이므로 밖으로 꺼내고, 안쪽 적분에서 $u = t - \tau$ ($du = dt$) 로 치환합니다.

    $$
    \widehat{f * g}(s) = \int_{-\infty}^{\infty} f(\tau)\,e^{-2\pi i s \tau} \left(\int_{-\infty}^{\infty} g(u)\,e^{-2\pi i s u}\,du\right) d\tau
    $$

    괄호 안의 적분은 정확히 $\hat{g}(s)$ 이며 $\tau$ 에 의존하지 않습니다. 따라서 바깥 적분 밖으로 완전히 분리됩니다.

    $$
    \widehat{f * g}(s) = \left(\int_{-\infty}^{\infty} f(\tau)\,e^{-2\pi i s \tau}\,d\tau\right) \left(\int_{-\infty}^{\infty} g(u)\,e^{-2\pi i s u}\,du\right) = \hat{f}(s)\,\hat{g}(s)
    $$

    반대 방향인 쌍대 정리 $\widehat{f \cdot g}(s) = (\hat{f} * \hat{g})(s)$ 역시 푸리에 역변환의 대칭성($\mathcal{F}^{-1} = \mathcal{F}$ 의 지수 부호 반전)을 이용하면 동일한 구조로 증명됩니다. 즉, $h = \hat{f} * \hat{g}$ 에 역푸리에 변환 $\mathcal{F}^{-1}$ 을 적용하면 $\mathcal{F}^{-1}(\hat{f} * \hat{g})(t) = (\mathcal{F}^{-1}\hat{f})(t)(\mathcal{F}^{-1}\hat{g})(t) = f(t)g(t)$ 가 되어, 양변에 $\mathcal{F}$ 를 취하면 $\hat{f} * \hat{g} = \widehat{f \cdot g}$ 를 얻습니다.

??? note "수식 배경과 전개: 교차상관, 자기상관과 위너-힌친(Wiener–Khinchin) 정리"

    합성곱과 매우 비슷하지만 커널을 **뒤집지 않고** 켤레 복소수만 취해 밀면서 닮음 정도를 측정하는 연산을 **교차상관(cross-correlation)** $f \star g$ 라고 부릅니다.

    $$
    (f \star g)(t) = \int_{-\infty}^{\infty} \overline{f(\tau)}\,g(t + \tau)\,d\tau
    $$

    여기서 기호 $\overline{f(\tau)}$ 는 $f(\tau)$ 의 복소 켤레(실수 함수면 그대로 $f(\tau)$), $t$ 는 두 신호 사이의 시간 지연(lag)을 뜻합니다. 이를 합성곱 꼴로 쓰려면 $\tilde{f}(x) = \overline{f(-x)}$ 를 정의하면 됩니다. 그러면:

    $$
    (\tilde{f} * g)(t) = \int_{-\infty}^{\infty} \tilde{f}(\tau)\,g(t - \tau)\,d\tau = \int_{-\infty}^{\infty} \overline{f(-\tau)}\,g(t - \tau)\,d\tau
    $$

    $u = -\tau$ 로 치환하면 $\int_{-\infty}^{\infty} \overline{f(u)}\,g(t + u)\,du = (f \star g)(t)$ 가 됩니다. 이제 합성곱 정리를 적용하고 $\widehat{\tilde{f}}(s)$ 를 계산해 봅시다.

    $$
    \widehat{\tilde{f}}(s) = \int_{-\infty}^{\infty} \overline{f(-x)}\,e^{-2\pi i s x}\,dx = \int_{-\infty}^{\infty} \overline{f(y)}\,e^{2\pi i s y}\,dy = \overline{\int_{-\infty}^{\infty} f(y)\,e^{-2\pi i s y}\,dy} = \overline{\hat{f}(s)}
    $$

    따라서 교차상관의 푸리에 변환은 다음과 같습니다.

    $$
    \mathcal{F}(f \star g)(s) = \overline{\hat{f}(s)}\,\hat{g}(s)
    $$

    특히 $g = f$ 로 둔 **자기상관(autocorrelation)** $R_f(t) = (f \star f)(t)$ 에 대해서는 다음의 **위너-힌친(Wiener–Khinchin) 항등식**이 성립합니다.

    $$
    \mathcal{F}(f \star f)(s) = \overline{\hat{f}(s)}\,\hat{f}(s) = |\hat{f}(s)|^2
    $$

    즉, 신호를 자기 자신과 지연시켜 가며 내적한 자기상관 함수의 푸리에 변환은 정확히 그 신호의 **에너지(또는 전력) 스펙트럼 밀도** $|\hat{f}(s)|^2$ 와 같으며, $t = 0$ 을 대입하면 [3장](03-fourier-transform.md)의 플랑슈렐 정리 $\int |f(\tau)|^2 d\tau = \int |\hat{f}(s)|^2 ds$ 가 즉시 복원됩니다.

---

## 3. LTI 시스템, 임펄스 응답과 주파수 응답

합성곱이 단순한 수학적 적분 놀이가 아니라 모든 선형 물리·공학 시스템의 언어가 되는 이유는 **선형 시불변(LTI: Linear Time-Invariant)** 성질 때문입니다. 입력 신호 $f$ 를 출력 신호 $Tf$ 로 매핑하는 연산자(시스템) $T$ 를 생각해 봅시다.

### LTI 시스템의 두 공리

1. **선형성(Linearity)**: 임의의 입력 신호 $f_1, f_2$ 와 복소 스칼라 $a, b \in \mathbb{C}$ 에 대해 중첩 원리가 성립합니다.

$$
T(a f_1 + b f_2) = a (T f_1) + b (T f_2)
$$

2. **시불변성(Time-Invariance)**: 입력을 $a$ 초 늦춰서 넣으면 출력도 모양은 그대로이고 시간만 $a$ 초 늦춰서 나옵니다. 평행 이동 연산자 $(\tau_a f)(t) = f(t - a)$ 에 대해 $T$ 와 $\tau_a$ 가 교환합니다.

$$
T(\tau_a f) = \tau_a (Tf) \qquad \text{즉, } \bigl(T(\tau_a f)\bigr)(t) = (Tf)(t - a)
$$

### 왜 복소지수함수 $e^{2\pi i s t}$ 가 모든 LTI 시스템의 고유함수인가?

선형대수에서 행렬 $A$ 를 대각화하면 $A\mathbf{v} = \lambda \mathbf{v}$ 인 고유벡터 방향에서는 연산이 단순한 스칼라 곱 $\lambda$ 로 줄어듭니다([선형대수](../linear-algebra/index.md)). 놀랍게도 **모든 LTI 시스템 $T$** 는 신호의 구체적인 물리 구조와 무관하게 **복소지수함수 $e_s(t) = e^{2\pi i s t}$ 를 공통의 고유함수(eigenfunction)로 갖습니다!**

실제로 $e_s(t)$ 를 $a$ 만큼 평행 이동시키면 지수 법칙에 의해 상수 배만 달라집니다.

$$
(\tau_a e_s)(t) = e^{2\pi i s (t - a)} = e^{-2\pi i s a}\,e^{2\pi i s t} = e^{-2\pi i s a}\,e_s(t)
$$

여기에 시불변성과 선형성을 차례로 적용해 봅시다.

$$
(T e_s)(t - a) = \bigl(\tau_a (T e_s)\bigr)(t) = \bigl(T (\tau_a e_s)\bigr)(t) = T\bigl(e^{-2\pi i s a} e_s\bigr)(t) = e^{-2\pi i s a}\,(T e_s)(t)
$$

이제 $t = 0$ 을 대입한 뒤 $-a$ 를 다시 $t$ 로 표기하면(즉 $a = -t$ 대입) 다음 놀라운 관계가 나옵니다.

$$
(T e_s)(t) = H(s)\,e^{2\pi i s t}, \qquad H(s) := (T e_s)(0)
$$

고윳값 $H(s)$ 를 시스템 $T$ 의 **주파수 응답(frequency response)** 또는 **전달 함수(transfer function)** 라고 부릅니다. 어떤 순수 진동 $e^{2\pi i s t}$ 를 LTI 시스템에 넣으면 **새로운 주파수는 절대 생기지 않고**, 오직 진폭이 $|H(s)|$ 배로 커지거나 작아지고 위상이 $\arg H(s)$ 만큼 밀릴 뿐입니다.

### 임펄스 응답과 필터링 방정식

임의의 신호 $f(t)$ 는 푸리에 역변환에 의해 복소지수함수들의 연속적인 선형 결합 $f(t) = \int_{-\infty}^{\infty} \hat{f}(s)\,e^{2\pi i s t}\,ds$ 입니다. 선형성으로 $T$ 를 적분 안으로 밀어 넣으면:

$$
(Tf)(t) = \int_{-\infty}^{\infty} \hat{f}(s)\,\bigl(T e_s\bigr)(t)\,ds = \int_{-\infty}^{\infty} H(s)\,\hat{f}(s)\,e^{2\pi i s t}\,ds
$$

이를 주파수 영역에서 읽으면 바로 **필터링의 기본 방정식**을 얻습니다.

$$
\widehat{Tf}(s) = H(s)\,\hat{f}(s)
$$

한편 시간 영역에서 시스템 $T$ 에 디랙 델타 임펄스 $\delta(t)$ 를 넣었을 때 나오는 출력을 **임펄스 응답(impulse response)** $h(t) = (T\delta)(t)$ 라고 정의하면, $\delta$ 의 푸리에 변환이 $\hat{\delta}(s) = 1$ 이므로 다음 관계가 즉시 도출됩니다.

$$
H(s) = \widehat{h}(s) \qquad \Longleftrightarrow \qquad (Tf)(t) = (f * h)(t) = \int_{-\infty}^{\infty} f(\tau)\,h(t - \tau)\,d\tau
$$

즉, **주파수 응답 $H(s)$ 는 임펄스 응답 $h(t)$ 의 푸리에 변환**이며, 모든 연속 LTI 시스템은 입력 $f$ 에 임펄스 응답 $h$ 를 합성곱하는 필터로 완전히 기술됩니다.

| 시스템 / 필터 종류 | 주파수 응답 $H(s)$ 의 특징 | 임펄스 응답 $h(t)$ 의 특징 | 물리·신호 처리 역할 |
| :--- | :--- | :--- | :--- |
| **저역통과 필터(LPF)** | $|s| \le B$ 통과, 고주파 차단 | 양의 면적을 가진 매끈화/sinc 커널 | 고주파 잡음 제거, 안티-에일리어싱 |
| **고역통과 필터(HPF)** | 저주파($s \approx 0$) 차단, $|s| \ge B$ 통과 | 양·음 진동 상쇄(평균 $0$) 커널 | 직류(DC) 제거, 이미지 경계선 검출 |
| **대역통과 필터(BPF)** | 특정 대역 $s_1 \le |s| \le s_2$ 만 통과 | 반송파로 변조된 커널 | 라디오 튜닝, 특정 공명 주파수 추출 |
| **전역통과 필터(All-pass)** | 모든 $s$ 에서 $|H(s)| = 1$, 위상만 변함 | 에너지 보존 커널 | 위상 보정, 순수 시간 지연 $h(t)=\delta(t-t_0)$ |

??? note "수식 배경과 전개: 이상적 저역통과 필터(Sinc 커널)와 깁스 울림 현상"

    주파수 $B$ 이하의 성분만 $100\%$ 통과시키고 $|s| > B$ 인 고주파를 칼같이 잘라 버리는 **이상적 저역통과 필터(Ideal Low-Pass Filter)** 를 생각해 봅시다. 그 주파수 응답은 폭 $2B$ 인 사각 창 함수 $\Pi_{2B}(s)$ 입니다.

    $$
    H(s) = \Pi_{2B}(s) = \begin{cases} 1, & |s| \le B \\ 0, & |s| > B \end{cases}
    $$

    여기서 $B > 0$ 은 차단 주파수(cutoff frequency, 단위 $\text{Hz}$)입니다. 이 필터의 시간 영역 임펄스 응답 $h(t)$ 를 역푸리에 변환으로 직접 구해 봅시다.

    $$
    h(t) = \int_{-\infty}^{\infty} \Pi_{2B}(s)\,e^{2\pi i s t}\,ds = \int_{-B}^{B} e^{2\pi i s t}\,ds
    $$

    $t = 0$ 일 때는 $\int_{-B}^{B} 1\,ds = 2B$ 이고, $t \neq 0$ 일 때는 지수 적분을 계산한 뒤 오일러 공식($e^{i\theta} - e^{-i\theta} = 2i\sin\theta$, [1장](01-complex-rotation.md))을 적용합니다.

    $$
    h(t) = \left[ \frac{e^{2\pi i s t}}{2\pi i t} \right]_{s=-B}^{s=B} = \frac{e^{2\pi i B t} - e^{-2\pi i B t}}{2\pi i t} = \frac{2i \sin(2\pi B t)}{2\pi i t} = \frac{\sin(2\pi B t)}{\pi t}
    $$

    정규화된 싱크 함수 $\mathrm{sinc}(u) := \frac{\sin(\pi u)}{\pi u}$ ($\mathrm{sinc}(0) = 1$) 로 정리하면 다음과 같습니다.

    $$
    h(t) = 2B\,\mathrm{sinc}(2B t)
    $$

    이 식은 두 가지 중요한 현실적 한계를 드러냅니다.
    1. **비인과성(Non-causality)**: $t < 0$ 인 영역에서도 $h(t) \neq 0$ 이므로, 미래의 입력이 와야 현재 출력이 결정됩니다. 실시간 물리 시스템에서는 정확히 구현할 수 없습니다.
    2. **울림 현상(Ringing / Gibbs phenomenon)**: 주파수 영역의 불연속적인 칼자르기(사각 창)는 시간 영역에서 $\frac{1}{|t|}$ 속도로 천천히 감쇠하며 진동하는 꼬리를 만듭니다. 계단 함수에 이 필터를 합성곱하면 모서리 부근에서 약 $9\%$ 의 오버슈트(깁스 현상, [2장](02-fourier-series.md))가 영원히 남습니다.

    실무에서는 이러한 진동을 피하기 위해 주파수에서 부드럽게 감쇠하는 **가우시안 필터** $H(s) = e^{-\pi s^2 / a}$ (임펄스 응답 $h(t) = \sqrt{a}\,e^{-\pi a t^2}$) 나 버터워스(Butterworth) 필터처럼 매끄러운 주파수 응답을 설계합니다.

---

## 4. 구체적 수치 계산 예제

### 예제 1: 사각 펄스의 자기 합성곱과 푸리에 변환 일치 확인

단위 사각 펄스 $\Pi(t) = \begin{cases} 1, & |t| \le \frac{1}{2} \\ 0, & |t| > \frac{1}{2} \end{cases}$ 의 자기 합성곱 $y(t) = (\Pi * \Pi)(t)$ 를 **시간 영역 직접 적분** 과 **주파수 영역 곱셈** 두 가지 경로로 각각 계산하고, 구체적 수치와 에너지를 검증해 봅시다.

**1단계: 시간 영역에서 직접 합성곱 적분**

$$
y(t) = \int_{-\infty}^{\infty} \Pi(\tau)\,\Pi(t - \tau)\,d\tau
$$

피적분 함수 $\Pi(\tau)\Pi(t-\tau)$ 는 $-\frac{1}{2} \le \tau \le \frac{1}{2}$ 와 $-\frac{1}{2} \le t - \tau \le \frac{1}{2}$ (즉 $t - \frac{1}{2} \le \tau \le t + \frac{1}{2}$) 가 동시에 만족되는 구간에서만 $1$ 이고, 나머지에서는 $0$ 입니다.

- $|t| \ge 1$ 인 경우: 두 구간 $[-\frac{1}{2}, \frac{1}{2}]$ 과 $[t - \frac{1}{2}, t + \frac{1}{2}]$ 이 겹치지 않으므로 $y(t) = 0$ 입니다.
- $0 \le t < 1$ 인 경우: 겹치는 구간은 $[t - \frac{1}{2}, \frac{1}{2}]$ 이므로 적분 구간의 길이는 $\frac{1}{2} - (t - \frac{1}{2}) = 1 - t$ 입니다.
- $-1 < t < 0$ 인 경우: 겹치는 구간은 $[-\frac{1}{2}, t + \frac{1}{2}]$ 이므로 길이는 $(t + \frac{1}{2}) - (-\frac{1}{2}) = 1 + t$ 입니다.

따라서 결과는 폭 $2$ 인 **삼각 펄스(텐트 함수)** $\Lambda(t)$ 가 됩니다.

$$
y(t) = (\Pi * \Pi)(t) = \Lambda(t) = \begin{cases} 1 - |t|, & |t| \le 1 \\ 0, & |t| > 1 \end{cases}
$$

구체적인 시각에서의 값을 대입하면 다음과 같습니다.
- $t = 0$: $y(0) = 1 - |0| = 1$ (두 사각 펄스가 완전히 겹침)
- $t = 0.25$: $y(0.25) = 1 - 0.25 = 0.75$ (전체 폭 $1$ 중 $75\%$ 겹침)
- $t = 1$: $y(1) = 0$

<figure markdown>
![두 사각 펄스의 겹침과 삼각 펄스](images/04-convolution-sliding.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 미끄러지는 사각 펄스와 겹친 넓이</span>

고정된 $\Pi(\tau)$ 위로 $\Pi(t - \tau)$ 를 $t$ 만큼 옮깁니다. 초록 영역의 넓이가 $y(t)$ 입니다. $t = 0.25$ 에서는 $0.75$, $t = 0.75$ 에서는 $0.25$ 입니다. 이 넓이를 $t$ 마다 이으면 삼각 펄스 $\Lambda(t)$ 가 됩니다.
</figcaption>
</figure>

**2단계: 주파수 영역 곱셈과 플랑슈렐 에너지 검증**

$B = \frac{1}{2}$ 인 사각 펄스의 푸리에 변환은 $\widehat{\Pi}(s) = \mathrm{sinc}(s) = \frac{\sin(\pi s)}{\pi s}$ 입니다. 합성곱 정리에 의해 삼각 펄스의 푸리에 변환을 적분 한 번 없이 즉시 얻습니다.

$$
\widehat{\Lambda}(s) = \widehat{\Pi * \Pi}(s) = \bigl(\widehat{\Pi}(s)\bigr)^2 = \mathrm{sinc}^2(s) = \left(\frac{\sin(\pi s)}{\pi s}\right)^2
$$

$s = 0$ 에서 $\widehat{\Lambda}(0) = \mathrm{sinc}^2(0) = 1$ 이며, 이는 시간 영역 면적 $\int_{-1}^{1} (1 - |t|)\,dt = 1$ 과 일치합니다. 또한 [3장](03-fourier-transform.md)의 플랑슈렐 정리에 따라 시간 영역 에너지와 주파수 영역 에너지가 같아야 합니다. 시간 영역 에너지를 직접 계산하면:

$$
\int_{-\infty}^{\infty} |\Lambda(t)|^2\,dt = 2 \int_{0}^{1} (1 - t)^2\,dt = 2 \left[ -\frac{(1 - t)^3}{3} \right]_0^1 = \frac{2}{3}
$$

그러므로 복잡한 적분 $\int_{-\infty}^{\infty} \mathrm{sinc}^4(s)\,ds$ 의 값 역시 별도 계산 없이 정확히 $\frac{2}{3} \approx 0.6667$ 임을 알 수 있습니다.

---

### 예제 2: 1차 지수 감쇠 LTI 필터의 주파수 응답 및 정현파 감쇠 계산

입력 신호의 급격한 변화를 부드럽게 누그러뜨리는 1차 RC 저역통과 필터의 임펄스 응답이 다음과 같다고 합시다(시간 단위: 초 $\text{s}$).

$$
h(t) = 2 e^{-2t}\,u(t) = \begin{cases} 2 e^{-2t}, & t \ge 0 \\ 0, & t < 0 \end{cases}
$$

1. **주파수 응답 $H(s)$ 계산**:

$$
H(s) = \int_{0}^{\infty} 2 e^{-2t} e^{-2\pi i s t}\,dt = 2 \int_{0}^{\infty} e^{-(2 + 2\pi i s)t}\,dt = \frac{2}{2 + 2\pi i s} = \frac{1}{1 + i \pi s}
$$

   - 직류 이득($s = 0$): $H(0) = 1$ (정규화 면적이 $\int_0^\infty 2e^{-2t}dt = 1$ 이므로 평균값 보존).
   - 진폭 응답 $|H(s)|$ 와 위상 응답 $\phi(s) = \arg H(s)$:

$$
|H(s)| = \frac{1}{\sqrt{1 + (\pi s)^2}}, \qquad \phi(s) = -\arctan(\pi s)
$$

   - $-3\,\text{dB}$ 차단 주파수($|H(s_c)| = \frac{1}{\sqrt{2}}$): $\pi s_c = 1 \implies s_c = \frac{1}{\pi} \approx 0.3183\,\text{Hz}$.

2. **구체적 입력 신호 통과 결과**: 입력으로 직류와 $1\,\text{Hz}$ 코사인이 섞인 $f(t) = 1 + \cos(2\pi \cdot 1 \cdot t)$ 를 넣어 봅시다. $\cos(2\pi t) = \frac{1}{2}(e^{2\pi i t} + e^{-2\pi i t})$ 이므로 $s = 0, +1, -1\,\text{Hz}$ 세 주파수만 존재합니다.
   - $s = 0$: $H(0) = 1$ 이므로 직류 성분 $1$ 은 그대로 통과합니다.
   - $s = 1\,\text{Hz}$:

$$
|H(1)| = \frac{1}{\sqrt{1 + \pi^2}} \approx \frac{1}{\sqrt{10.8696}} \approx 0.3033, \qquad \phi(1) = -\arctan(\pi) \approx -1.2626\,\text{rad}\;(-72.34^\circ)
$$

   - 실수 신호에 대한 켤레 대칭 $H(-1) = \overline{H(1)}$ 에 의해 출력은 다음과 같습니다.

$$
y(t) = (f * h)(t) = 1 + 0.3033\,\cos(2\pi t - 1.2626)
$$

$1\,\text{Hz}$ 진동은 차단 주파수($0.3183\,\text{Hz}$)보다 높기 때문에 진폭이 약 $30.3\%$ 수준으로 크게 감쇠하고 위상도 약 $72.34^\circ$ 뒤로 밀려납니다.

<figure markdown>
![1차 저역통과 필터의 진폭 응답과 입출력](images/04-rc-lowpass.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 1차 저역통과 필터의 진폭 응답과 입출력</span>

왼쪽은 진폭 응답 $|H(s)|$ 입니다. 차단 주파수 $s_c = 1/\pi$ 에서 $0.7071$, $s = 1$ 에서 $0.3033$ 입니다. 오른쪽은 입력 $1 + \cos(2\pi t)$ 와 정상 상태 출력입니다. 평균 $1$ 은 그대로이고 진동의 진폭만 $0.3033$ 으로 줄어듭니다. 출력의 봉우리는 입력보다 $0.201$ 초 늦습니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **CNN과 전역 합성곱(Long Convolution) 가속**: 딥러닝의 합성곱 신경망(CNN)은 관례상 커널을 뒤집지 않는 교차상관($f \star g$)으로 구현되지만, 학습 가능한 가중치 커널에서는 $w[-k]$ 를 학습하는 것과 동치이므로 본질적으로 LTI 필터 은행입니다([MLP와 기초 신경망](../../ai/d2l/03-mlp.md)). 작은 $3\times 3$ 커널에서는 직접 슬라이딩 윈도우 연산이 빠르지만, 시퀀스 길이 $L$ 전체에 걸친 대형 커널(예: Hyena, S4, LongConv)은 직접 계산 시 $O(L^2)$ 비용이 듭니다. 이를 합성곱 정리에 따라 FFT 곱셈으로 바꾸면 $O(L \log L)$ 로 줄일 수 있습니다([6. 이산 푸리에 변환(DFT)과 FFT](06-dft-fft.md)).
- **상태 공간 모델(SSM)과 Mamba의 합성곱-순환 이중성**: 선형 시불변 미분방정식 $\mathbf{x}'(t) = A\mathbf{x}(t) + B u(t)$, $y(t) = C\mathbf{x}(t)$ 의 해는 입력 $u(t)$ 와 임펄스 응답 $K(t) = C e^{At} B$ 의 합성곱 $y = u * K$ 입니다([미분방정식](../differential-equations/index.md)). [NVIDIA Mamba 계열 모델](../../llm-models/nvidia-mamba.md)은 이 LTI 성질을 토대로 **학습 시에는 FFT 합성곱으로 시퀀스 전체를 병렬 처리** 하고, **추론 시에는 순환 상태 갱신으로 $O(1)$ 스텝 계산** 을 수행하는 합성곱-순환 이중성(그리고 이를 입력 의존적 시변 게이트로 확장한 선택적 스캔)을 핵심 메커니즘으로 삼습니다.
- **선형 어텐션의 지수 감쇠 필터 해석**: [선형 어텐션](../../ai/attention/07-linear-attention.md)과 [KDA(Kimi Delta Attention)](../../ai/attention/09-kda.md)는 과거 토큰들의 키-값 정보를 망각 인자 $\gamma \in (0, 1)$ 로 지수 감쇠시켜 누적($S_t = \gamma S_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$)합니다. 이는 예제 2에서 살펴본 1차 지수 감쇠 임펄스 응답 $h[n] = \gamma^n u[n]$ 을 적용하는 저역통과 필터와 같으며, 감쇠율 $\gamma$ 가 $1$ 에 가까울수록 차단 주파수가 낮아져 장기 문맥(저주파 변화)을 오래 기억합니다.
- **최적화 모멘텀과 스펙트럼 필터링**: 확률적 경사하강법(SGD)의 모멘텀이나 [Adam](../../ai/llm-techniques/optimizer/01-adam.md)의 1차·2차 모멘트 지수 이동 평균($m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$)은 미니배치 기울기 시계열 $g_t$ 에 지수 감쇠 LTI 저역통과 필터를 적용한 것입니다([최적화와 학습 동역학](../../ai/d2l/09-optimization.md)). 덕분에 매 스텝마다 튀는 고주파 확률적 잡음은 감쇠되고, 손실 골짜기의 일관된 저주파 하강 방향만 증폭되어 안정적으로 수렴합니다.

---

## 정리

| 개념 / 정리 | 시간 영역 표현 | 주파수 영역 표현 | 핵심 의미 |
| :--- | :--- | :--- | :--- |
| **합성곱 적분** | $(f * g)(t) = \int_{-\infty}^\infty f(\tau)g(t-\tau)\,d\tau$ | $\hat{f}(s)\,\hat{g}(s)$ | 이동 가중 평균 및 충격 반응의 중첩 |
| **쌍대 곱셈 성질** | $f(t)\,g(t)$ | $(\hat{f} * \hat{g})(s)$ | 시간 창(windowing)은 주파수 평활화(흐림) 유발 |
| **교차상관 / 자기상관** | $(f \star g)(t) = \int_{-\infty}^\infty \overline{f(\tau)}g(t+\tau)\,d\tau$ | $\overline{\hat{f}(s)}\,\hat{g}(s)$ / $|\hat{f}(s)|^2$ | 유사도 매칭 및 전력 스펙트럼 밀도(Wiener–Khinchin) |
| **LTI 시스템 입출력** | $y(t) = (f * h)(t)$ | $\hat{y}(s) = H(s)\,\hat{f}(s)$ | 복소지수 $e^{2\pi i s t}$ 는 고유함수, $H(s)=\hat{h}(s)$ 는 고윳값 |

- 푸리에 변환의 기본 정의, 플랑슈렐 정리와 스케일링 성질은 앞 장인 [3. 푸리에 변환과 성질](03-fourier-transform.md)을 참고하십시오.
- 연속 신호의 주기 급수 표현과 깁스 현상의 기초는 [2. 주기 함수와 푸리에 급수](02-fourier-series.md)에서 다뤘습니다.
- 적분을 컴퓨터가 다루는 유한 표본 연산으로 연결하기 전에, 다음 장 [5. 샘플링 정리와 에일리어싱](05-sampling-aliasing.md)에서는 시간 영역 샘플링이 주파수 영역에 어떤 주기적 복제를 일으키는지 살펴봅니다.
- 이산 시퀀스에서 합성곱 정리를 $O(N \log N)$ 알고리즘으로 구현하는 방법은 [6. 이산 푸리에 변환(DFT)과 FFT](06-dft-fft.md)로 이어집니다.
