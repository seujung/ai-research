---
title: 3. 푸리에 변환과 성질
tags:
  - math
  - fourier-analysis
---

# 3. 푸리에 변환과 성질

[2장](02-fourier-series.md)에서 주기 $T$ 를 갖는 신호는 간격이 $1/T$ 인 이산 주파수 $n/T$ 들의 합(푸리에 급수)으로 표현되었습니다.
그런데 현실의 음성 한 문장, 단발성 충격파, 이미지 한 장, 언어 모델의 유한 길이 시퀀스는 무한히 반복되는 주기 함수가 아닙니다. 주기 $T$ 가 없는 **비주기 신호(aperiodic signal)** 는 어떻게 주파수로 분해할 수 있을까요?

직관적인 해법은 주기 $T$ 를 무한대($T \to \infty$)로 보내 버리는 것입니다. 주기가 커질수록 주파수 눈금 간격 $\Delta s = 1/T$ 는 점점 촘촘해져 마침내 연속적인 실수 축 전체($s \in \mathbb{R}$)를 채우고, 무한 급수는 적분으로 바뀝니다. 이것이 **연속 푸리에 변환(continuous Fourier transform)** 입니다.
이번 장에서는 푸리에 변환과 역변환의 정의, **시간-주파수 쌍대성(duality)**, **평행이동·스케일링·미분 성질**, 그리고 에너지 보존 법칙인 **플랑슈렐 정리(Plancherel's theorem)** 를 유도하고 수치 예제로 검증합니다.

!!! info "원문과 자료"

    - 주 교재: Brad Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261) — 2장 The Fourier Transform (공식 강의 페이지: <https://see.stanford.edu/Course/EE261>, 공식 강의록 PDF: <https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf>)

---

## 1. 연속 푸리에 변환과 역변환

### 1.1 정변환과 역변환 정의

실수 직선 $\mathbb{R}$ 위에서 정의된 절대 적분 가능 함수 $f \in L^1(\mathbb{R})$ ($\int_{-\infty}^\infty |f(t)|\,dt < \infty$) 에 대해, $f$ 의 **푸리에 변환(Fourier transform)** $\mathcal{F}f(s)$ (또는 $\hat{f}(s)$) 는 다음과 같이 정의됩니다.

$$
\mathcal{F}f(s) = \hat{f}(s) = \int_{-\infty}^{\infty} f(t)\,e^{-2\pi i s t}\,dt \qquad (s \in \mathbb{R})
$$

반대로 주파수 영역의 스펙트럼 $\hat{f}(s)$ 로부터 원래 시간 영역 신호 $f(t)$ 를 되살리는 **역푸리에 변환(inverse Fourier transform)** $\mathcal{F}^{-1}$ 은 지수의 부호만 바꾼 적분입니다.

$$
f(t) = \mathcal{F}^{-1}\hat{f}(t) = \int_{-\infty}^{\infty} \hat{f}(s)\,e^{2\pi i s t}\,ds \qquad (t \in \mathbb{R})
$$

이 책에서는 주 교재(Osgood)와 신호처리 표준을 따라 주파수 변수로 초당 회전 수(Hz)에 해당하는 정규 주파수 $s$ 를 사용합니다. 지수 안에 $2\pi$ 가 미리 들어가 있으므로 정변환과 역변환 앞에 $1/\sqrt{2\pi}$ 같은 비대칭 보정 상수가 전혀 붙지 않는다는 큰 장점이 있습니다.

| 표기 관습 | 정변환 (순방향) | 역변환 (복원) | 파르세발 상수 |
| :--- | :--- | :--- | :--- |
| **정규 주파수 $s$ (본서·Osgood)** | $\int f(t)e^{-2\pi i s t}\,dt$ | $\int \hat{f}(s)e^{2\pi i s t}\,ds$ | $\int |f|^2 dt = \int |\hat{f}|^2 ds$ |
| **각주파수 $\omega = 2\pi s$ (비대칭)** | $\int f(t)e^{-i\omega t}\,dt$ | $\frac{1}{2\pi}\int \hat{f}(\omega)e^{i\omega t}\,d\omega$ | $\int |f|^2 dt = \frac{1}{2\pi}\int |\hat{f}|^2 d\omega$ |
| **각주파수 $\omega$ (대칭 유니타리)** | $\frac{1}{\sqrt{2\pi}}\int f(t)e^{-i\omega t}\,dt$ | $\frac{1}{\sqrt{2\pi}}\int \hat{f}(\omega)e^{i\omega t}\,d\omega$ | $\int |f|^2 dt = \int |\hat{f}|^2 d\omega$ |

### 1.2 존재성과 리만-르베그 보조정리

$f \in L^1(\mathbb{R})$ 이면 $|f(t)e^{-2\pi i s t}| = |f(t)|$ 이므로 모든 $s \in \mathbb{R}$ 에서 적분이 절대 수렴하며, $\hat{f}(s)$ 는 유계 연속 함수이고 다음이 성립합니다(**리만-르베그 보조정리**).

$$
|\hat{f}(s)| \le \int_{-\infty}^{\infty} |f(t)|\,dt = \|f\|_1, \qquad \lim_{|s| \to \infty} \hat{f}(s) = 0
$$

역변환 공식 $\mathcal{F}^{-1}\hat{f} = f$ 가 성립하려면 $\hat{f} \in L^1(\mathbb{R})$ 도 추가로 필요하지만, [해석학](../real-analysis/index.md)에서 슈바르츠 공간 $\mathcal{S}(\mathbb{R})$ (무한히 매끄럽고 급격히 감소하는 함수 공간)이나 $L^1(\mathbb{R}) \cap L^2(\mathbb{R})$ 에서 먼저 변환을 정의한 뒤 연속 확장을 통해 전체 $L^2(\mathbb{R})$ 로 확장할 수 있습니다.

??? note "수식 배경과 전개: 푸리에 급수에서 연속 푸리에 변환으로의 극한 이행"

    주기 $T$ 의 푸리에 급수에서 어떻게 연속 푸리에 변환의 정변환·역변환 한 쌍이 자연스럽게 도출되는지 확인합니다(Osgood 2.1절의 발견적 유도).

    **1단계: 주기화 함수와 리만 합 형태로 정리**

    원점 부근에 모인 비주기 함수 $f(t)$ 가 있다고 하고, $[-T/2, T/2]$ 구간을 주기 $T$ 로 복사해 만든 주기 함수를 $f_T(t)$ 라 합시다. $f_T$ 의 푸리에 급수는 다음과 같습니다.

    $$
    f_T(t) = \sum_{n=-\infty}^{\infty} c_n\,e^{2\pi i n t / T}, \qquad c_n = \frac{1}{T}\int_{-T/2}^{T/2} f(\tau)\,e^{-2\pi i (n/T)\tau}\,d\tau
    $$

    여기서 이산 주파수 눈금을 $s_n = \frac{n}{T}$ 로 두고, 이웃 눈금 사이의 간격을 $\Delta s = s_{n+1} - s_n = \frac{1}{T}$ 로 치환합니다.

    **2단계: 계수 대입과 적분 극한**

    $c_n$ 을 $f_T(t)$ 식에 대입하면서 $\frac{1}{T}$ 을 $\Delta s$ 로 바꿉니다.

    $$
    f_T(t) = \sum_{n=-\infty}^{\infty} \left(\int_{-T/2}^{T/2} f(\tau)\,e^{-2\pi i s_n \tau}\,d\tau\right) e^{2\pi i s_n t}\,\Delta s
    $$

    이제 $T \to \infty$ 극한을 취하면 구간 $[-T/2, T/2]$ 는 $(-\infty, \infty)$ 로 넓어지고, 눈금 간격 $\Delta s \to 0$ 이 되어 괄호 안의 적분은 $\hat{f}(s)$ 가 되며 바깥의 $\sum_n (\cdots)\Delta s$ 는 $s$ 에 대한 리만 적분으로 수렴합니다.

    $$
    f(t) = \int_{-\infty}^{\infty} \underbrace{\left(\int_{-\infty}^{\infty} f(\tau)\,e^{-2\pi i s \tau}\,d\tau\right)}_{\hat{f}(s)}\,e^{2\pi i s t}\,ds
    $$

    이로써 $\hat{f}(s) = \mathcal{F}f(s)$ 와 $f(t) = \mathcal{F}^{-1}\hat{f}(t)$ 두 식이 하나의 한 쌍으로 동시에 도출됩니다.

---

## 2. 시간-주파수 쌍대성과 대칭성

### 2.1 쌍대성 원리 (Duality)

푸리에 정변환 $\int (\cdot) e^{-2\pi i s t} dt$ 와 역변환 $\int (\cdot) e^{2\pi i s t} ds$ 는 지수의 부호만 반대일 뿐 구조가 완전히 똑같습니다. 여기서 놀라운 **쌍대성(duality)** 이 나옵니다.
어떤 함수 $f$ 의 푸리에 변환이 $\hat{f}$ 일 때, **이번에는 $\hat{f}$ 를 시간 영역 함수로 보고 다시 정변환을 취하면** 원래 함수를 시간 반전시킨 $f(-t)$ 가 나옵니다.

$$
\mathcal{F}\hat{f}(t) = f(-t) \qquad \Longleftrightarrow \qquad \mathcal{F}^2 f(t) = f(-t)
$$

따라서 푸리에 변환을 네 번 연속 적용하면 항상 자기 자신으로 돌아옵니다($\mathcal{F}^4 = I$).
실용적으로 쌍대성은 **이미 아는 변환 쌍 하나를 공짜로 두 개로 늘려 주는 도구**입니다. 시간 영역의 함수 $f$ 가 스펙트럼 $\hat{f}$ 를 갖는다면, 반대로 $\hat{f}$ 모양의 시간 신호는 $f(-s)$ 모양의 스펙트럼을 갖습니다.

### 2.2 대표 쌍: 직사각 펄스와 Sinc 함수

시간 폭이 $1$ 인 단위 **직사각 함수(boxcar / rectangle function)** $\Pi(t)$ 를 다음과 같이 정의합시다.

$$
\Pi(t) = \begin{cases} 1 & |t| < \tfrac{1}{2} \\ 0 & |t| > \tfrac{1}{2} \end{cases}
$$

이 직사각 펄스의 푸리에 변환은 정규화된 **싱크 함수(sinc function)** 입니다.

$$
\mathcal{F}\Pi(s) = \operatorname{sinc}(s) := \frac{\sin(\pi s)}{\pi s} \qquad (\operatorname{sinc}(0) = 1)
$$

시간 영역에서 유한 구간 $[-1/2, 1/2]$ 에 갇힌 펄스가 주파수 영역에서는 $(-\infty, \infty)$ 전체로 끝없이 퍼지는 $\operatorname{sinc}$ 파동이 됩니다.
이제 **쌍대성**을 바로 적용하면(우함수이므로 $\Pi(-s) = \Pi(s)$), 반대로 시간 영역에서 천천히 감쇠하는 $\operatorname{sinc}(t)$ 함수는 주파수 영역에서 완벽한 이상적 저역 통과 필터 $\Pi(s)$ 가 됩니다!

$$
\mathcal{F}\big(\operatorname{sinc}(t)\big)(s) = \Pi(s)
$$

<figure markdown>
![직사각 펄스와 sinc 함수](images/03-rect-sinc-pair.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 직사각 펄스와 sinc 변환 쌍</span>

왼쪽 펄스 $\Pi(t)$ 는 폭 $1$ 인 구간 밖에서 $0$ 입니다. 오른쪽 변환 $\operatorname{sinc}(s)$ 는 $0$ 이 아닌 정수마다 $0$ 을 지나며 양쪽으로 계속 이어집니다. 쌍대성에 따라 두 그림의 가로축을 서로 바꾸어도 변환 쌍이 됩니다.
</figcaption>
</figure>

### 2.3 실수 신호의 켤레 대칭성 (Hermitian Symmetry)

실제 데이터(음성·시계열·영상)처럼 $f(t)$ 가 **실수 함수($f(t) \in \mathbb{R}$)** 라면 $\overline{f(t)} = f(t)$ 이므로 다음 대칭이 성립합니다.

$$
\hat{f}(-s) = \int_{-\infty}^{\infty} f(t)\,e^{2\pi i s t}\,dt = \overline{\int_{-\infty}^{\infty} f(t)\,e^{-2\pi i s t}\,dt} = \overline{\hat{f}(s)}
$$

즉 $\hat{f}$ 는 **에르미트 대칭(Hermitian symmetry)** 을 만족합니다. 구체적으로 $\operatorname{Re}\hat{f}$ 와 진폭 $|\hat{f}(s)|$ 은 **우함수(even)** 이고, $\operatorname{Im}\hat{f}$ 와 위상 $\arg\hat{f}(s)$ 는 **기함수(odd)** 입니다. 실수 신호에서 음의 주파수 정보는 양의 주파수의 켤레 복소수이므로 중복 정보(redundancy)가 됩니다.

??? note "수식 배경과 전개: 쌍대성 항등식과 직사각 펄스-Sinc 변환 유도"

    쌍대성 $\mathcal{F}^2 f(t) = f(-t)$ 와 $\mathcal{F}\Pi(s) = \operatorname{sinc}(s)$ 를 수식 전개로 직접 확인합니다.

    **1단계: 쌍대성 $\mathcal{F}\hat{f}(t) = f(-t)$ 유도**

    $\hat{f}$ 에 푸리에 정변환 정의를 적용하되, 입력 변수 이름을 $s$ 로, 출력 변수 이름을 $t$ 로 적습니다.

    $$
    \mathcal{F}\hat{f}(t) = \int_{-\infty}^{\infty} \hat{f}(s)\,e^{-2\pi i t s}\,ds = \int_{-\infty}^{\infty} \hat{f}(s)\,e^{2\pi i s (-t)}\,ds
    $$

    오른쪽 적분은 역푸리에 변환 공식 $f(u) = \int_{-\infty}^\infty \hat{f}(s)e^{2\pi i s u}\,ds$ 에서 $u = -t$ 를 대입한 것과 정확히 같습니다. 따라서 $\mathcal{F}\hat{f}(t) = f(-t)$ 입니다.
    한 번 더 적용하면 $\mathcal{F}^4 f(t) = \mathcal{F}^2(\mathcal{F}^2 f)(t) = \mathcal{F}^2(f(-\cdot))(t) = f(-(-t)) = f(t)$ 가 됩니다.

    **2단계: 직사각 함수 $\Pi(t)$ 의 푸리에 변환 계산**

    $s = 0$ 일 때는 $\int_{-1/2}^{1/2} 1\,dt = 1$ 입니다. $s \neq 0$ 일 때는 지수함수를 직접 적분합니다.

    $$
    \mathcal{F}\Pi(s) = \int_{-1/2}^{1/2} e^{-2\pi i s t}\,dt = \left[\frac{e^{-2\pi i s t}}{-2\pi i s}\right]_{-1/2}^{1/2} = \frac{e^{-i\pi s} - e^{i\pi s}}{-2\pi i s} = \frac{e^{i\pi s} - e^{-i\pi s}}{2\pi i s}
    $$

    오일러 공식에서 $\sin(\pi s) = \frac{e^{i\pi s} - e^{-i\pi s}}{2i}$ 를 대입하면 정확히 정규화 싱크 함수가 나옵니다.

    $$
    \mathcal{F}\Pi(s) = \frac{\sin(\pi s)}{\pi s} = \operatorname{sinc}(s)
    $$

---

## 3. 평행이동·스케일링·미분 성질과 플랑슈렐 정리

푸리에 변환이 미분방정식과 신호처리에서 강력한 이유는 시간 영역의 미적분·기하 연산을 주파수 영역의 단순 곱셈으로 바꾸어 주기 때문입니다. 핵심 성질을 한 표에 모아 둡니다.

| 성질 이름 | 시간 영역 연산 $g(t)$ | 주파수 영역 결과 $\hat{g}(s)$ | 기하·물리적 의미 |
| :--- | :--- | :--- | :--- |
| **선형성** | $\alpha f(t) + \beta h(t)$ | $\alpha \hat{f}(s) + \beta \hat{h}(s)$ | 중첩 원리 유지 |
| **시간 평행이동** | $f(t - a)$ | $e^{-2\pi i s a}\,\hat{f}(s)$ | 진폭 보존, 위상만 선형 회전 |
| **주파수 변조** | $e^{2\pi i s_0 t}\,f(t)$ | $\hat{f}(s - s_0)$ | 반송파 곱으로 대역 이동 |
| **스케일링** | $f(at)$ ($a \neq 0$) | $\frac{1}{|a|}\,\hat{f}\!\left(\frac{s}{a}\right)$ | 시간 압축 $\leftrightarrow$ 주파수 팽창 |
| **시간 미분** | $f'(t)$ | $2\pi i s\,\hat{f}(s)$ | 미분이 $2\pi i s$ 곱셈으로 변환 |
| **주파수 미분** | $-2\pi i t\,f(t)$ | $\hat{f}'(s)$ | 시간 곱이 주파수 미분으로 변환 |

### 3.1 평행이동과 위상 회전

신호를 시간축에서 $a$ 만큼 늦추면 $f(t - a)$ 가 됩니다. 이때 푸리에 변환은 다음과 같습니다.

$$
\mathcal{F}\{f(t - a)\}(s) = e^{-2\pi i s a}\,\hat{f}(s)
$$

$|e^{-2\pi i s a}| = 1$ 이므로 스펙트럼의 크기 $|\hat{f}(s)|$ 는 **전혀 변하지 않고**, 각 주파수 $s$ 의 위상만 $-2\pi s a$ 라디안만큼 회전합니다.
쌍대적으로 시간 신호에 복소 회전 $e^{2\pi i s_0 t}$ 를 곱하면(**변조, modulation**) 스펙트럼이 $s_0$ 만큼 이동합니다. 라디오 방송에서 음성 신호를 높은 반송파 주파수로 올려 보내는 원리입니다.

### 3.2 스케일링과 시간-주파수 트레이드오프

$a \neq 0$ 에 대해 신호를 시간축에서 $a$ 배 빠르게 재생하면 $f(at)$ 가 되며, 푸리에 변환은 반대로 $a$ 배 넓어집니다.

$$
\mathcal{F}\{f(at)\}(s) = \frac{1}{|a|}\,\hat{f}\!\left(\frac{s}{a}\right)
$$

- $|a| > 1$ 이면 시간 영역에서 신호가 **압축(폭 $1/|a|$ 배)** 되지만 주파수 영역에서는 스펙트럼이 **팽창(폭 $|a|$ 배)** 합니다.
- 반대로 신호를 시간적으로 길게 늘리면($0 < |a| < 1$) 주파수 스펙트럼은 좁은 대역에 날카롭게 모입니다.

이 반비례 관계는 정량적인 **하이젠베르크 불확정성 원리(uncertainty principle)** 로 이어집니다. $\|f\|_2 = 1$ 로 정규화된 신호에서 시간 퍼짐 $\Delta t = \left(\int t^2 |f(t)|^2 dt\right)^{1/2}$ 와 주파수 퍼짐 $\Delta s = \left(\int s^2 |\hat{f}(s)|^2 ds\right)^{1/2}$ 의 곱은 절대로 상수 이하로 내려갈 수 없습니다.

$$
\Delta t \cdot \Delta s \ge \frac{1}{4\pi}
$$

즉, 시간과 주파수 두 영역에서 **동시에 무한히 좁게 국소화(localization)된 신호는 존재하지 않습니다.**

### 3.3 미분 성질과 플랑슈렐·파르세발 정리

$f$ 와 $f'$ 이 적분 가능하고 $|t| \to \infty$ 일 때 $f(t) \to 0$ 이면, 미분 연산은 주파수 영역에서 단순히 $2\pi i s$ 를 곱하는 대수 연산이 됩니다. $k$ 계 도함수로 일반화하면 다음과 같습니다.

$$
\mathcal{F}\{f^{(k)}\}(s) = (2\pi i s)^k\,\hat{f}(s)
$$

이 식은 선형 상미분방정식·편미분방정식([미분방정식](../differential-equations/index.md))을 주파수 공간의 대수 방정식으로 바꿔 푸는 핵심 도구이며, 동시에 $|s|$ 가 큰 고주파 성분을 미분이 얼마나 크게 증폭시키는지도 보여 줍니다(고주파 잡음이 미분에 취약한 이유).

또한 푸리에 급수의 파르세발 항등식이 연속 극한에서도 그대로 이어져, $f, g \in L^2(\mathbb{R})$ 에 대해 **플랑슈렐·파르세발 정리(Plancherel / Parseval theorem)** 가 성립합니다.

$$
\langle f, g \rangle_{L^2(\mathbb{R})} = \int_{-\infty}^{\infty} f(t)\,\overline{g(t)}\,dt = \int_{-\infty}^{\infty} \hat{f}(s)\,\overline{\hat{g}(s)}\,ds = \langle \hat{f}, \hat{g} \rangle_{L^2(\mathbb{R})}
$$

특히 $g = f$ 일 때 시간 영역의 총 에너지와 주파수 영역의 총 에너지는 완전히 같습니다.

$$
\|f\|_2^2 = \int_{-\infty}^{\infty} |f(t)|^2\,dt = \int_{-\infty}^{\infty} |\hat{f}(s)|^2\,ds = \|\hat{f}\|_2^2
$$

선형대수학의 언어로 말하면 $\mathcal{F} : L^2(\mathbb{R}) \to L^2(\mathbb{R})$ 는 내적과 노름(길이·각도)을 완벽히 보존하는 **유니타리 연산자(unitary operator)** 입니다.

??? note "수식 배경과 전개: 평행이동, 스케일링, 미분 성질의 단계별 증명"

    각 성질이 변수 치환과 부분적분 한 번으로 어떻게 유도되는지 단계별로 확인합니다.

    **1단계: 시간 평행이동 $\mathcal{F}\{f(t-a)\}(s) = e^{-2\pi i s a}\hat{f}(s)$**

    $u = t - a$ 로 치환하면 $t = u + a$, $dt = du$ 이고 적분 구간 $(-\infty, \infty)$ 는 그대로입니다.

    $$
    \int_{-\infty}^{\infty} f(t - a)\,e^{-2\pi i s t}\,dt = \int_{-\infty}^{\infty} f(u)\,e^{-2\pi i s (u + a)}\,du = e^{-2\pi i s a}\int_{-\infty}^{\infty} f(u)\,e^{-2\pi i s u}\,du = e^{-2\pi i s a}\,\hat{f}(s)
    $$

    **2단계: 스케일링 $\mathcal{F}\{f(at)\}(s) = \frac{1}{|a|}\hat{f}(s/a)$**

    $a > 0$ 인 경우 $u = at$ 로 치환하면 $t = u/a$, $dt = du/a$ 이므로 다음을 얻습니다.

    $$
    \int_{-\infty}^{\infty} f(at)\,e^{-2\pi i s t}\,dt = \frac{1}{a}\int_{-\infty}^{\infty} f(u)\,e^{-2\pi i (s/a) u}\,du = \frac{1}{a}\,\hat{f}\!\left(\frac{s}{a}\right)
    $$

    $a < 0$ 인 경우 $u = at$ 로 치환할 때 적분 하한과 상한이 $+\infty$ 와 $-\infty$ 로 뒤집히므로($\int_{+\infty}^{-\infty} (\cdots) \frac{du}{a} = -\frac{1}{a}\int_{-\infty}^{+\infty}$), $-\frac{1}{a} = \frac{1}{|a|}$ 가 되어 두 경우 모두 $\frac{1}{|a|}\hat{f}(s/a)$ 로 통일됩니다.

    **3단계: 시간 미분 $\mathcal{F}\{f'\}(s) = 2\pi i s\,\hat{f}(s)$**

    $u = e^{-2\pi i s t}$, $dv = f'(t)\,dt$ 로 두고 부분적분을 적용합니다($\lim_{|t|\to\infty} f(t) = 0$ 가정).

    $$
    \int_{-\infty}^{\infty} f'(t)\,e^{-2\pi i s t}\,dt = \Big[f(t)\,e^{-2\pi i s t}\Big]_{-\infty}^{\infty} - \int_{-\infty}^{\infty} f(t)\left(-2\pi i s\,e^{-2\pi i s t}\right)dt
    $$

    경계항 $\Big[f(t)e^{-2\pi i s t}\Big]_{-\infty}^{\infty}$ 는 $|e^{-2\pi i s t}| = 1$ 이고 $f(\pm\infty) = 0$ 이므로 $0$ 으로 사라집니다. 따라서 남은 적분은 다음과 같습니다.

    $$
    \mathcal{F}\{f'\}(s) = 2\pi i s \int_{-\infty}^{\infty} f(t)\,e^{-2\pi i s t}\,dt = 2\pi i s\,\hat{f}(s)
    $$

    같은 방식으로 $\hat{f}'(s) = \frac{d}{ds}\int_{-\infty}^\infty f(t) e^{-2\pi i s t} dt = \int_{-\infty}^\infty (-2\pi i t) f(t) e^{-2\pi i s t} dt$ 이므로 $\mathcal{F}\{-2\pi i t f(t)\}(s) = \hat{f}'(s)$ 도 즉시 얻어집니다.

---

## 4. 가우시안 함수의 자기 쌍대성

정규화된 **가우시안(Gaussian)** 함수 $g(t) = e^{-\pi t^2}$ 는 푸리에 변환에서 가장 특별한 지위를 차지합니다. 푸리에 변환을 취해도 형태가 전혀 바뀌지 않는 **고유함수(eigenfunction, 고유값 $1$)** 이기 때문입니다.

$$
g(t) = e^{-\pi t^2} \qquad \Longleftrightarrow \qquad \hat{g}(s) = e^{-\pi s^2}
$$

여기에 앞 절의 스케일링 성질을 결합하면 임의의 폭 매개변수 $a > 0$ 를 갖는 가우시안 $e^{-a t^2}$ ($t = \sqrt{a/\pi}\cdot u$ 로 해석하면 $g(\sqrt{a/\pi}\,t)$)의 푸리에 변환도 바로 얻습니다.

$$
\mathcal{F}\!\left\{e^{-a t^2}\right\}(s) = \sqrt{\frac{\pi}{a}}\,e^{-\pi^2 s^2 / a} \qquad (a > 0)
$$

또한 가우시안은 불확정성 원리 $\Delta t \cdot \Delta s \ge \frac{1}{4\pi}$ 에서 **등호($\Delta t \cdot \Delta s = \frac{1}{4\pi}$)를 달성하는 유일한 함수족**입니다. 시간과 주파수를 동시에 가장 좁게 가두어야 할 때(예: 가보 필터, 단시간 푸리에 변환의 창 함수) 가우시안이 표준 선택이 되는 이유입니다.

<figure markdown>
![폭이 다른 가우시안과 그 푸리에 변환](images/03-gaussian-pairs.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 가우시안 쌍의 시간 폭과 주파수 폭</span>

$a = \pi/4,\ \pi,\ 4\pi$ 인 $e^{-at^2}$ 과 그 변환입니다. 시간 영역에서 넓은 곡선(파랑)은 주파수 영역에서 좁고 높습니다. $a = \pi$ 인 초록 곡선은 양쪽에서 같은 모양입니다. 세 경우 모두 $\Delta t \cdot \Delta s = \frac{1}{4\pi} \approx 0.0796$ 입니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 가우시안 푸리에 변환의 미분방정식 유도"

    복소 적분(경로 적분)을 쓰지 않고도, 방금 배운 **미분 성질과 $t$ 곱셈 성질**만으로 $\mathcal{F}\{e^{-\pi t^2}\}(s) = e^{-\pi s^2}$ 를 깔끔하게 유도할 수 있습니다.

    **1단계: 가우시안이 만족하는 미분방정식**

    $g(t) = e^{-\pi t^2}$ 를 $t$ 에 대해 미분하면 다음 식을 만족합니다.

    $$
    g'(t) = -2\pi t\,e^{-\pi t^2} = -2\pi t\,g(t)
    $$

    **2단계: 양변에 푸리에 변환 적용**

    좌변에 미분 성질 $\mathcal{F}\{g'\}(s) = 2\pi i s\,\hat{g}(s)$ 를, 우변에 주파수 미분 성질 $\mathcal{F}\{-2\pi i t\,g(t)\}(s) = \hat{g}'(s)$ (즉 $\mathcal{F}\{-2\pi t\,g(t)\} = \frac{1}{i}\hat{g}'(s) = -i\hat{g}'(s)$)를 대입합니다.

    $$
    2\pi i s\,\hat{g}(s) = -i\,\hat{g}'(s)
    $$

    양변을 $-i$ 로 나누면 $\hat{g}(s)$ 에 관한 1계 선형 상미분방정식이 됩니다.

    $$
    \hat{g}'(s) = -2\pi s\,\hat{g}(s)
    $$

    **3단계: 일반해와 초기값 결정**

    이 방정식의 일반해는 $\hat{g}(s) = C\,e^{-\pi s^2}$ 입니다. 상수 $C = \hat{g}(0)$ 는 가우스 적분 공식 $\int_{-\infty}^\infty e^{-\pi t^2}\,dt = 1$ 로 결정됩니다.

    $$
    C = \hat{g}(0) = \int_{-\infty}^{\infty} e^{-\pi t^2}\,dt = 1 \qquad \Longrightarrow \qquad \hat{g}(s) = e^{-\pi s^2}
    $$

---

## 5. 구체적 수치 예제: 지수 감쇠 신호의 변환과 성질 검증

단위 계단 함수 $u(t) = \mathbf{1}_{t \ge 0}$ 로 인과적(causal) **지수 감쇠 신호** $f(t) = e^{-2t} u(t)$ 를 생각해 봅시다.

### 5.1 푸리에 변환 계산과 주파수별 수치 평가

$t < 0$ 에서 $f(t) = 0$ 이므로 적분 구간은 $[0, \infty)$ 가 됩니다.

$$
\hat{f}(s) = \int_{0}^{\infty} e^{-2t}\,e^{-2\pi i s t}\,dt = \int_{0}^{\infty} e^{-(2 + 2\pi i s)t}\,dt = \left[\frac{e^{-(2 + 2\pi i s)t}}{-(2 + 2\pi i s)}\right]_{0}^{\infty} = \frac{1}{2 + 2\pi i s}
$$

분모의 실수화를 위해 $2 - 2\pi i s$ 를 곱하면 진폭과 위상을 바로 읽을 수 있습니다.

$$
\hat{f}(s) = \frac{2 - 2\pi i s}{4 + 4\pi^2 s^2}, \qquad |\hat{f}(s)| = \frac{1}{2\sqrt{1 + \pi^2 s^2}}, \qquad \arg\hat{f}(s) = -\arctan(\pi s)
$$

구체적인 주파수 세 지점에서 복소값, 진폭, 위상을 계산해 봅시다.

| 주파수 $s$ | $\hat{f}(s)$ (직교좌표) | 진폭 $|\hat{f}(s)|$ | 위상 $\arg\hat{f}(s)$ |
| :--- | :--- | :--- | :--- |
| $s = 0$ | $0.5000 + 0i$ | $0.5000$ | $0\text{ rad}$ ($0^\circ$) |
| $s = \frac{1}{\pi} \approx 0.3183$ | $\frac{1}{2 + 2i} = 0.2500 - 0.2500i$ | $\frac{1}{2\sqrt{2}} \approx 0.3536$ | $-\frac{\pi}{4} \approx -0.7854\text{ rad}$ ($-45^\circ$) |
| $s = -\frac{1}{\pi} \approx -0.3183$ | $\frac{1}{2 - 2i} = 0.2500 + 0.2500i$ | $\frac{1}{2\sqrt{2}} \approx 0.3536$ | $+\frac{\pi}{4} \approx +0.7854\text{ rad}$ ($+45^\circ$) |

$f(t)$ 가 실수이므로 $\hat{f}(-1/\pi) = 0.25 + 0.25i = \overline{\hat{f}(1/\pi)}$ 로 **켤레 대칭(에르미트 대칭)** 이 정확히 확인됩니다.

### 5.2 플랑슈렐·파르세발 정리 수치 검증

시간 영역 에너지와 주파수 영역 에너지를 독립적으로 적분해 비교해 봅시다.

- **시간 영역 에너지**:

$$
\|f\|_2^2 = \int_{0}^{\infty} \left(e^{-2t}\right)^2 dt = \int_{0}^{\infty} e^{-4t}\,dt = \left[-\frac{e^{-4t}}{4}\right]_{0}^{\infty} = \frac{1}{4} = 0.25
$$

- **주파수 영역 에너지** ($u = \pi s$, $ds = \frac{du}{\pi}$ 치환):

$$
\|\hat{f}\|_2^2 = \int_{-\infty}^{\infty} |\hat{f}(s)|^2\,ds = \int_{-\infty}^{\infty} \frac{1}{4(1 + \pi^2 s^2)}\,ds = \frac{1}{4\pi} \int_{-\infty}^{\infty} \frac{1}{1 + u^2}\,du = \frac{1}{4\pi}\Big[\arctan u\Big]_{-\infty}^{\infty} = \frac{1}{4\pi} \cdot \pi = \frac{1}{4} = 0.25
$$

두 영역의 총 에너지가 정확히 $0.25$ 로 일치합니다.

### 5.3 평행이동과 스케일링 성질 검증

1. **시간 평행이동 ($a = 0.5$)**: $g(t) = f(t - 0.5)$ 의 주파수 $s = 1/\pi$ 에서 변환값은 $\hat{g}(1/\pi) = e^{-2\pi i (1/\pi)(0.5)} \hat{f}(1/\pi) = e^{-i} (0.25 - 0.25i)$ 입니다.
   $e^{-i} \approx 0.5403 - 0.8415i$ 를 곱하면 $\hat{g}(1/\pi) \approx -0.0753 - 0.3454i$ 가 되며, 그 크기 $\sqrt{(-0.0753)^2 + (-0.3454)^2} \approx 0.3536 = |\hat{f}(1/\pi)|$ 는 **그대로 보존**되고 위상만 $-1\text{ rad}$ 만큼 회전합니다.
2. **시간 스케일링 ($a = 2$)**: $h(t) = f(2t) = e^{-4t} u(t)$ 는 2배 빠르게 감쇠해 시간 폭이 절반이 됩니다. 공식 $\hat{h}(s) = \frac{1}{2}\hat{f}(s/2)$ 를 쓰면 $\hat{h}(s) = \frac{1}{2}\cdot \frac{1}{2 + 2\pi i (s/2)} = \frac{1}{4 + 2\pi i s}$ 입니다.
   $s = 0$ 에서 진폭은 $0.25$ 로 절반이 되지만, 반치폭 주파수($|\hat{h}(s)| = |\hat{h}(0)|/\sqrt{2}$ 가 되는 점)는 $s = \frac{1}{\pi}$ 에서 $s = \frac{2}{\pi}$ 로 **2배 넓어집니다**. 시간 압축이 주파수 대역 확장을 부르는 스케일링 법칙이 그대로 성립합니다.

---

## AI·딥러닝과의 연결

1. **평행이동 불변성과 RoPE·긴 문맥 스케일링**: [RoPE(회전 위치 인코딩)](../../ai/llm-techniques/01-rope.md)의 핵심 아이디어는 토큰 위치 $m$ 을 각주파수 $\theta$ 의 회전 $e^{im\theta}$ 로 곱해 **진폭은 보존하고 위상 차이 $e^{i(n-m)\theta}$ 만 남기는 것**입니다. 이는 푸리에 변환의 시간 평행이동 성질($f(t-a) \leftrightarrow e^{-2\pi i s a}\hat{f}(s)$)과 정확히 같은 대수 구조입니다. 또한 [긴 문맥 확장](../../ai/llm-techniques/02-long-context.md)의 위치 보간(Position Interpolation, $m' = m/s$)이 스펙트럼 주파수를 $1/s$ 배로 축소하는 과정 역시 시간-주파수 스케일링 법칙 $f(at) \leftrightarrow \frac{1}{|a|}\hat{f}(s/a)$ 의 직접적인 응용입니다.
2. **푸리에 신경 연산자(FNO)와 연속 상태공간 모델(SSM)**: 시간 미분이 주파수 공간에서 단순한 곱셈 $2\pi i s$ 로 바뀐다는 성질 덕분에, 편미분방정식을 푸는 Fourier Neural Operator(FNO)는 공간 격자를 푸리에 변환한 뒤 저주파 모드에 가중치를 곱하고 역변환해 해상도 무관(resolution-invariant) 학습을 수행합니다. 마찬가지로 연속 시간 동역학 $\dot{x}(t) = A x(t) + B u(t)$ 를 다루는 [Mamba 등 상태공간 모델](../../llm-models/nvidia-mamba.md)과 [선형 어텐션](../../ai/attention/07-linear-attention.md)의 감쇠 커널 $e^{-\lambda t} u(t)$ 도 이번 장 예제의 $\frac{1}{\lambda + 2\pi i s}$ 와 같은 주파수 응답 구조를 분석해 장거리 기억력을 설계합니다([미분방정식](../differential-equations/index.md) 참조).
3. **유니타리 변환과 기울기 안정성**: 플랑슈렐 정리는 푸리에 변환이 $L^2$ 노름을 완전히 보존($\|\hat{f}\|_2 = \|f\|_2$)함을 보장합니다. 역전파에서 직교·유니타리 변환 층은 야코비안의 특이값이 모두 $1$ 이므로([행렬 미적분](../matrix-calculus/index.md), [최적화](../../ai/d2l/09-optimization.md)), 깊은 신경망이나 주파수 도메인 층을 통과할 때 기울기 폭발·소실을 막는 이상적인 성질을 제공합니다.

---

## 정리

- **연속 푸리에 변환과 역변환**: 주기 $T \to \infty$ 극한에서 $\hat{f}(s) = \int_{-\infty}^\infty f(t)e^{-2\pi i s t}\,dt$ 와 $f(t) = \int_{-\infty}^\infty \hat{f}(s)e^{2\pi i s t}\,ds$ 가 한 쌍을 이룹니다.
- **쌍대성과 대칭성**: $\mathcal{F}\hat{f}(t) = f(-t)$ ($\mathcal{F}^4 = I$) 덕분에 $\Pi \leftrightarrow \operatorname{sinc}$ 같은 변환 쌍을 양방향으로 얻을 수 있으며, 실수 신호는 에르미트 대칭 $\hat{f}(-s) = \overline{\hat{f}(s)}$ 를 가집니다.
- **대수적 변환 성질**: 시간 평행이동은 위상 회전 $e^{-2\pi i s a}$ 을 낳고, 시간 스케일링 $f(at)$ 은 주파수를 $1/a$ 배로 스케일하며(불확정성 원리 $\Delta t \cdot \Delta s \ge \frac{1}{4\pi}$), 시간 미분은 $2\pi i s$ 곱셈으로 바뀝니다.
- **자기 쌍대성과 에너지 보존**: 가우시안 $e^{-\pi t^2}$ 은 푸리에 변환의 고유함수이자 불확정성 하한의 유일한 달성자이며, 플랑슈렐 정리에 의해 $\|f\|_2 = \|\hat{f}\|_2$ 가 성립합니다.

이번 장에서 다룬 미분·평행이동·변조 성질이 왜 그렇게 중요할까요? 다음 장 [4. 합성곱 정리와 필터링](04-convolution-theorem.md)에서는 시간 영역의 복잡한 **합성곱(convolution)** 적분이 푸리에 변환을 거치면 단순한 원소별 **곱셈**으로 바뀐다는 푸리에 해석의 가장 강력한 정리를 다룹니다. 또한 시간-주파수 스케일링과 불확정성 개념은 [5. 샘플링 정리와 에일리어싱](05-sampling-aliasing.md)의 대역 제한(band-limited) 신호 이론으로 이어지며, 적분의 엄밀한 수렴 조건은 [해석학](../real-analysis/index.md)에서 확인할 수 있습니다.
