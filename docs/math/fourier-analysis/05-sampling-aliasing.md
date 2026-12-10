---
title: "5. 샘플링 정리와 에일리어싱"
tags:
  - math
  - fourier-analysis
---

# 5. 샘플링 정리와 에일리어싱

소리, 빛, 전파, 생체 신호처럼 자연에 존재하는 신호는 시간과 공간 위에서 매끄럽게 이어진 연속 함수입니다. 하지만 컴퓨터는 연속적인 실수 전체를 저장할 수 없으므로 일정한 시간 간격 $T_s$ 마다 신호의 값 $f(nT_s)$ 만 뽑아내는 **샘플링(sampling)** 을 수행합니다. 직관적으로는 표본과 표본 사이의 무한히 많은 정보를 버렸으니 원래 신호를 되살리는 것이 불가능해 보입니다. 그러나 신호에 포함된 최고 주파수에 한계가 있다면, 충분히 촘촘히 뽑은 표본만으로 원래의 연속 신호를 **오차 없이 100% 복원** 할 수 있습니다. 이 기적 같은 **나이퀴스트-섀넌 샘플링 정리**와, 표본 추출이 느릴 때 고주파가 저주파로 둔갑하는 **에일리어싱(aliasing)** 현상을 디랙 델타 빗살과 푸리에 변환으로 명쾌하게 풀어봅시다.

!!! info "원문과 자료"

    - 주 교재: Brad G. Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261 Lecture Notes / AMS Pure and Applied Undergraduate Texts, Vol. 33) — Chapter 4 (Sampling, Interpolation, and Aliasing)
    - 공식 강의 자료 및 무료 PDF: Stanford Engineering Everywhere EE 261 (<https://see.stanford.edu/Course/EE261>, 강의 노트 PDF: <https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf>)

---

## 1. 디랙 델타 빗살(Dirac Comb)과 임펄스 샘플링

연속 신호 $f(t)$ 를 일정한 **샘플링 주기(sampling period)** $T_s > 0$ 마다 추출하는 과정을 수학적 함수 곱셈으로 모델링하기 위해, 간격 $p > 0$ 마다 디랙 델타 임펄스 $\delta$ 가 무한히 반복되는 **디랙 델타 빗살(Dirac comb)** 또는 **샤 함수(Shah function)** $\mathrm{III}_p(t)$ 를 도입합니다.

$$
\mathrm{III}_p(t) = \sum_{n=-\infty}^{\infty} \delta(t - n p)
$$

주기가 $p = T_s$ 일 때, 샘플링 주파수(sampling rate)는 $f_s = \frac{1}{T_s}$ ($\text{Hz}$) 입니다. 이제 연속 신호 $f(t)$ 에 빗살 함수 $\mathrm{III}_{T_s}(t)$ 를 곱하면, $t = n T_s$ 인 순간에만 표본값 $f(n T_s)$ 를 무게로 갖는 **임펄스 샘플링 신호** $f_{\text{samp}}(t)$ 가 만들어집니다.

$$
f_{\text{samp}}(t) = f(t)\,\mathrm{III}_{T_s}(t) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\delta(t - n T_s)
$$

### 시간 영역 샘플링 = 주파수 영역 스펙트럼의 주기적 복제

[4장](04-convolution-theorem.md)의 쌍대 합성곱 정리에 따르면, 시간 영역에서의 곱셈 $f(t)\,\mathrm{III}_{T_s}(t)$ 은 주파수 영역에서의 합성곱 $\hat{f}(s) * \widehat{\mathrm{III}_{T_s}}(s)$ 가 됩니다. 놀라운 사실은 **시간 영역에서 간격 $T_s$ 인 빗살 함수의 푸리에 변환 역시 주파수 영역에서 간격 $f_s = \frac{1}{T_s}$ 인 빗살 함수** 라는 점입니다.

$$
\widehat{\mathrm{III}_{T_s}}(s) = \frac{1}{T_s}\,\mathrm{III}_{1/T_s}(s) = f_s \sum_{k=-\infty}^{\infty} \delta(s - k f_s)
$$

임의의 함수 $\hat{f}(s)$ 와 이동된 델타 $\delta(s - k f_s)$ 를 합성곱하면 $\hat{f}$ 가 $k f_s$ 만큼 평행 이동하므로($(\hat{f} * \delta_{a})(s) = \hat{f}(s - a)$), 샘플링된 신호의 푸리에 변환은 다음과 같이 정리됩니다.

$$
\widehat{f_{\text{samp}}}(s) = \bigl(\hat{f} * \widehat{\mathrm{III}_{T_s}}\bigr)(s) = \frac{1}{T_s} \sum_{k=-\infty}^{\infty} \hat{f}\left(s - \frac{k}{T_s}\right) = f_s \sum_{k=-\infty}^{\infty} \hat{f}(s - k f_s)
$$

이 한 줄의 식이 샘플링 이론의 전부라고 해도 과언이 아닙니다. **시간 영역에서 $T_s$ 간격으로 이산화하면, 주파수 영역에서는 원래 스펙트럼 $\hat{f}(s)$ 가 $f_s = 1/T_s$ 간격으로 무한히 복사되어(periodization) 줄지어 늘어선다** 는 뜻입니다. 시간 간격 $T_s$ 가 좁아질수록(더 빠르게 샘플링할수록) 주파수 복사본 사이의 간격 $f_s = 1/T_s$ 는 반비례해서 넓어집니다.

??? note "수식 배경과 전개: 디랙 델타 빗살의 푸리에 변환과 푸아송 합 공식(Poisson Summation Formula)"

    왜 간격 $p$ 인 빗살 $\mathrm{III}_p(t)$ 의 푸리에 변환이 간격 $1/p$ 인 빗살 $\frac{1}{p}\mathrm{III}_{1/p}(s)$ 가 되는지, [2장](02-fourier-series.md)의 푸리에 급수를 이용해 단계별로 유도해 봅시다.

    여기서 사용하는 기호는 다음과 같습니다.
    - $p > 0$: 빗살 함수의 시간 주기(샘플링에서는 $p = T_s$)
    - $k \in \mathbb{Z}$: 푸리에 급수 차수 및 주파수 복사본 인덱스
    - $c_k$: 주기 $p$ 인 함수의 $k$번째 복소 푸리에 계수

    $\mathrm{III}_p(t)$ 는 주기가 $p$ 인 주기 함수(엄밀히는 주기 초함수)이므로 푸리에 급수로 전개할 수 있습니다.

    $$
    \mathrm{III}_p(t) = \sum_{k=-\infty}^{\infty} c_k\,e^{2\pi i \frac{k}{p} t}
    $$

    한 주기 구간 $[-\frac{p}{2}, \frac{p}{2}]$ 안에는 $n = 0$ 에 해당하는 $\delta(t)$ 하나만 들어 있으므로, 푸리에 계수 $c_k$ 는 디랙 델타의 선별 성질(sifting property)에 의해 모든 $k$ 에서 동일한 상수가 됩니다.

    $$
    c_k = \frac{1}{p} \int_{-p/2}^{p/2} \delta(t)\,e^{-2\pi i \frac{k}{p} t}\,dt = \frac{1}{p}\,e^{0} = \frac{1}{p}
    $$

    따라서 빗살 함수의 푸리에 급수 표현은 다음과 같습니다.

    $$
    \mathrm{III}_p(t) = \frac{1}{p} \sum_{k=-\infty}^{\infty} e^{2\pi i \frac{k}{p} t}
    $$

    이제 양변에 푸리에 변환 $\mathcal{F}$ 를 취합니다. [3장](03-fourier-transform.md)의 주파수 변조 성질과 $\mathcal{F}(1) = \delta$ 로부터 단일 주파수 복소지수 $e^{2\pi i a t}$ 의 푸리에 변환은 $\delta(s - a)$ 이므로, $a = \frac{k}{p}$ 를 대입하여 항별로 변환하면 다음 결과를 얻습니다.

    $$
    \widehat{\mathrm{III}_p}(s) = \frac{1}{p} \sum_{k=-\infty}^{\infty} \mathcal{F}\!\left(e^{2\pi i \frac{k}{p} t}\right)(s) = \frac{1}{p} \sum_{k=-\infty}^{\infty} \delta\left(s - \frac{k}{p}\right) = \frac{1}{p}\,\mathrm{III}_{1/p}(s)
    $$

    여기서 한 걸음 더 나아가, $\widehat{f_{\text{samp}}}(s)$ 의 두 표현을 같다고 놓으면 해석학에서 유명한 **푸아송 합 공식(Poisson Summation Formula)** 이 바로 나옵니다. 즉:

    $$
    \sum_{n=-\infty}^{\infty} f(n p)\,e^{-2\pi i s (n p)} = \widehat{f \cdot \mathrm{III}_p}(s) = \frac{1}{p} \sum_{k=-\infty}^{\infty} \hat{f}\left(s - \frac{k}{p}\right)
    $$

    여기에 $s = 0$ 을 대입하고 $k$ 를 $-k$ 로 바꾸면 다음의 아름다운 항등식이 얻어집니다.

    $$
    \sum_{n=-\infty}^{\infty} f(n p) = \frac{1}{p} \sum_{k=-\infty}^{\infty} \hat{f}\left(\frac{k}{p}\right)
    $$

    이 공식은 시간 영역 격자점에서의 무한 합이 주파수 영역 역격자점에서의 무한 합과 같음을 보여주며, 가우시안 세타 함수나 격자 합 계산을 빠르게 수렴시키는 데도 널리 쓰입니다.

---

## 2. 나이퀴스트-섀넌 샘플링 정리와 휘태커-섀넌 보간

앞 절에서 확인했듯이 $\widehat{f_{\text{samp}}}(s) = f_s \sum_{k=-\infty}^{\infty} \hat{f}(s - k f_s)$ 에는 원래 스펙트럼 $\hat{f}(s)$ 가 $f_s$ 간격으로 끝없이 복제되어 있습니다. 여기서 원본 $f(t)$ 를 100% 복원하려면, **$k = 0$ 에 해당하는 중앙 스펙트럼 $\hat{f}(s)$ 가 양옆의 복사본들($k = \pm 1, \pm 2, \dots$)과 전혀 겹치지 않아야** 합니다.

### 대역 제한 신호와 나이퀴스트 조건

신호 $f(t)$ 의 스펙트럼이 특정 대역폭(bandwidth) $B > 0$ 바깥에서 완전히 $0$ 일 때, $f$ 를 **$B$-대역 제한(bandlimited) 신호** 라고 부릅니다.

$$
\hat{f}(s) = 0 \quad (|s| > B)
$$

중앙 복사본($k = 0$)은 $[-B, B]$ 구간에 놓이고, 바로 오른쪽 복사본($k = 1$)인 $\hat{f}(s - f_s)$ 는 $[f_s - B, f_s + B]$ 구간에 놓입니다. 두 구간이 겹치지 않으려면 오른쪽 복사본의 왼쪽 끝 $f_s - B$ 가 중앙 복사본의 오른쪽 끝 $B$ 이상이어야 합니다.

$$
f_s - B \ge B \quad \Longleftrightarrow \quad f_s \ge 2B \qquad \left(\text{즉, } T_s \le \frac{1}{2B}\right)
$$

- **나이퀴스트율(Nyquist rate)**: $2B$ — 정보 손실 없이 샘플링하기 위해 넘어야 하는 최소 샘플링 주파수입니다.
- **나이퀴스트 주파수(Nyquist frequency)**: $f_{\text{Nyq}} = \frac{f_s}{2}$ — 주어진 샘플링 속도 $f_s$ 로 표현할 수 있는 최대 신호 주파수입니다.

### 정리 (나이퀴스트-섀넌 샘플링 정리, Nyquist–Shannon Sampling Theorem)

$f \in L^2(\mathbb{R})$ 가 최고 주파수 $B$ 로 대역 제한되어 있고 ($\hat{f}(s) = 0$ for $|s| > B$), 샘플링 주파수가 $f_s = \frac{1}{T_s} \ge 2B$ 를 만족한다면, $f(t)$ 는 이산 표본열 $\{f(n T_s)\}_{n \in \mathbb{Z}}$ 로부터 다음 **휘태커-섀넌 보간 공식(Whittaker–Shannon interpolation formula)** 을 통해 유일하고 정확하게 복원됩니다.

$$
f(t) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\mathrm{sinc}\left(\frac{t - n T_s}{T_s}\right) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\mathrm{sinc}(f_s t - n)
$$

여기서 정규화 싱크 함수는 $\mathrm{sinc}(u) = \frac{\sin(\pi u)}{\pi u}$ ($\mathrm{sinc}(0) = 1$) 입니다. 직관적으로 각 표본 $f(n T_s)$ 에 $\mathrm{sinc}(f_s t - n)$ 커널을 곱해 더하면, 표본 시점 $t = m T_s$ 에서는 $m = n$ 일 때만 $\mathrm{sinc}(0) = 1$ 이고 나머지 $m \neq n$ 에서는 $\mathrm{sinc}(m - n) = 0$ 이 되어 표본값을 그대로 지나면서 표본 사이의 연속 곡선까지 완벽하게 메워 줍니다.

??? note "수식 배경과 전개: 주파수 사각 필터링에서 Sinc 보간 공식까지의 완전한 유도"

    샘플링된 스펙트럼 $\widehat{f_{\text{samp}}}(s)$ 로부터 어떻게 $\mathrm{sinc}$ 무한 급수가 튀어나오는지 [4장](04-convolution-theorem.md)의 필터링 공식을 써서 정확히 유도해 봅시다.

    기호는 다음과 같습니다.
    - $B$: 신호의 최대 주파수 (대역폭, $\text{Hz}$)
    - $f_s = 1/T_s \ge 2B$: 샘플링 주파수 ($\text{Hz}$)
    - $\Pi_{f_s}(s) = \mathbf{1}_{[-f_s/2, f_s/2]}(s)$: $[-f_s/2, f_s/2]$ 에서만 $1$ 이고 밖에서는 $0$ 인 단위 사각 창 함수

    $f_s \ge 2B$ 이므로 $[-f_s/2, f_s/2]$ 구간 안에는 오직 $k = 0$ 인 $\hat{f}(s)$ 만 존재하고, $k \neq 0$ 인 모든 복사본 $\hat{f}(s - k f_s)$ 은 이 구간 밖으로 밀려나 있습니다. 따라서 샘플링 스펙트럼에 이득 $T_s$ 가 곱해진 이상적 저역통과 필터 $H(s) = T_s\,\Pi_{f_s}(s)$ 를 곱하면 원본 스펙트럼이 완벽히 추려집니다.

    $$
    H(s)\,\widehat{f_{\text{samp}}}(s) = \Bigl(T_s\,\Pi_{f_s}(s)\Bigr) \cdot \left(\frac{1}{T_s} \sum_{k=-\infty}^{\infty} \hat{f}(s - k f_s)\right) = \Pi_{f_s}(s)\,\hat{f}(s) = \hat{f}(s)
    $$

    이제 양변에 역푸리에 변환 $\mathcal{F}^{-1}$ 을 적용합니다. 주파수 영역에서의 곱셈 $H(s)\,\widehat{f_{\text{samp}}}(s)$ 은 합성곱 정리에 의해 시간 영역의 합성곱 $(h * f_{\text{samp}})(t)$ 이 됩니다. 먼저 필터 $H(s) = T_s\,\Pi_{f_s}(s)$ 의 임펄스 응답 $h(t)$ 를 계산합시다.

    $$
    h(t) = \int_{-f_s/2}^{f_s/2} T_s\,e^{2\pi i s t}\,ds = T_s\,\frac{e^{\pi i f_s t} - e^{-\pi i f_s t}}{2\pi i t} = T_s\,\frac{\sin(\pi f_s t)}{\pi t}
    $$

    여기서 $T_s = 1 / f_s$ 이므로 분모와 곱해 $T_s / (\pi t) = 1 / (\pi f_s t)$ 로 정리하면 정확히 정규화 싱크 함수가 됩니다.

    $$
    h(t) = \frac{\sin(\pi f_s t)}{\pi f_s t} = \mathrm{sinc}(f_s t)
    $$

    마지막으로 $h(t)$ 와 $f_{\text{samp}}(t) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\delta(t - n T_s)$ 의 합성곱을 계산합니다. 디랙 델타와의 합성곱은 함수를 해당 위치만큼 평행 이동시키므로($(h * \delta_{n T_s})(t) = h(t - n T_s)$), 다음 공식이 완성됩니다.

    $$
    f(t) = (h * f_{\text{samp}})(t) = \sum_{n=-\infty}^{\infty} f(n T_s)\,h(t - n T_s) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\mathrm{sinc}\bigl(f_s (t - n T_s)\bigr) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\mathrm{sinc}(f_s t - n)
    $$

    더 나아가 플랑슈렐 정리를 적용하면 이동된 싱크 함수들의 직교성도 바로 확인됩니다. 두 싱크 함수 $\mathrm{sinc}(f_s t - m)$ 과 $\mathrm{sinc}(f_s t - n)$ 의 푸리에 변환은 각각 $T_s \Pi_{f_s}(s) e^{-2\pi i m T_s s}$ 와 $T_s \Pi_{f_s}(s) e^{-2\pi i n T_s s}$ 이므로, 주파수 영역 내적은 $T_s^2 \int_{-f_s/2}^{f_s/2} e^{-2\pi i (m-n) T_s s}\,ds = T_s \delta_{mn}$ 이 됩니다. 즉 $\{\sqrt{f_s}\,\mathrm{sinc}(f_s t - n)\}_{n \in \mathbb{Z}}$ 는 대역 제한 함수 공간(팔리-위너 공간, Paley–Wiener space)의 정규 직교 기저를 이룹니다.

---

## 3. 에일리어싱(Aliasing) 현상과 주파수 접힘

만약 신호에 나이퀴스트 주파수 $f_s / 2$ 보다 큰 주파수 성분이 포함되어 있는데도 그대로 샘플링하면($f_s < 2B$) 어떻게 될까요?

주파수 영역 식 $\widehat{f_{\text{samp}}}(s) = f_s \sum_{k=-\infty}^{\infty} \hat{f}(s - k f_s)$ 을 다시 보면, 복사본 간격 $f_s$ 가 스펙트럼 폭 $2B$ 보다 좁기 때문에 **이웃한 복사본들의 꼬리가 서로 겹쳐서 더해집니다**. 고주파 성분 $|s| > f_s/2$ 가 $k = \pm 1, \pm 2, \dots$ 복사본을 타고 기저 대역(baseband) $[-f_s/2, f_s/2]$ 안으로 접혀 들어와, 원래 있던 저주파 성분과 뒤섞여 버립니다. 일단 표본열 $f(nT_s)$ 로 합쳐지고 나면, 원래 저주파였는지 고주파가 접혀 들어온 것인지 **수학적으로 구별하는 것이 원천적으로 불가능** 해집니다. 이 현상을 **에일리어싱(aliasing, 위신호 현상 또는 앨리어싱)** 이라고 합니다.

<figure markdown>
![샘플링 주파수에 따른 스펙트럼 복사본의 배치](images/05-spectrum-replicas.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 스펙트럼 복사본의 간격과 겹침</span>

대역폭 $B = 70\,\text{Hz}$ 인 스펙트럼을 삼각형 모형으로 그렸습니다. $f_s = 200\,\text{Hz}$ 이면 복사본이 떨어져 있어 회색 기저 대역에 원래 스펙트럼만 남습니다. $f_s = 100\,\text{Hz}$ 이면 이웃 복사본이 $30 \sim 70\,\text{Hz}$ 에서 겹칩니다. $70\,\text{Hz}$ 성분은 $30\,\text{Hz}$ 자리로 들어옵니다.
</figcaption>
</figure>

### 정현파의 에일리어싱 주파수 공식

원래 주파수가 $s_0 \ge 0$ ($\text{Hz}$) 인 실수 정현파 $\cos(2\pi s_0 t)$ 를 샘플링 속도 $f_s$ 로 표본 추출하면, 표본열은 다음과 같은 겉보기 주파수(aliased frequency) $s_{\text{alias}} \in [0, f_s/2]$ 의 정현파와 완전히 똑같은 숫자 열을 만듭니다.

$$
s_{\text{alias}} = \min_{m \in \mathbb{Z}} |s_0 - m f_s| = \left| (s_0 + f_s/2) \bmod f_s - f_s/2 \right|
$$

예를 들어 영화 카메라가 초당 $f_s = 24$ 프레임으로 회전하는 마차 바퀴를 찍을 때, 바퀴 살의 대칭이 초당 $s_0 = 22$ 번 반복되면 관객의 눈에는 $|22 - 24| = 2\,\text{Hz}$ 로 **거꾸로 천천히 도는 것처럼** 보입니다(왜건 휠 효과, wagon-wheel effect).

### 왜 아날로그 안티-에일리어싱 필터가 필요한가?

실제 센서에서 들어오는 아날로그 신호는 이상적으로 대역 제한되어 있지 않고 고주파 잡음을 포함합니다. 디지털 변환(ADC)을 **수행한 뒤에는** 이미 에일리어싱이 일어난 상태이므로 디지털 필터로도 고주파 혼입을 분리할 수 없습니다. 따라서 반드시 **샘플링 직전에** 아날로그 저역통과 필터(anti-aliasing filter)를 통과시켜 $|s| > f_s/2$ 성분을 미리 제거한 다음 표본을 추출해야 합니다. 예를 들어 오디오 CD가 인간의 가청 주파수 상한 $20\,\text{kHz}$ 의 2배인 $40\,\text{kHz}$ 보다 약간 여유 있는 $f_s = 44.1\,\text{kHz}$ 를 채택한 이유도, 현실의 아날로그 필터가 $20\,\text{kHz} \sim 22.05\,\text{kHz}$ 전이 대역(transition band)에서 부드럽게 감쇠할 공간을 확보하기 위해서입니다.

??? note "수식 배경과 전개: 왜 $\cos(2\pi s_0 t)$ 와 $\cos\bigl(2\pi (f_s - s_0) t\bigr)$ 가 완전히 같은 표본을 만드는가"

    나이퀴스트 주파수 $f_s/2$ 를 경계로 서로 대칭인 두 주파수 $s_0$ 와 $f_s - s_0$ (혹은 일반화해서 $|s_0 - m f_s|$) 가 샘플링 순간마다 어떻게 한 치의 오차도 없이 같은 숫자를 내뱉는지 삼각함수와 복소지수로 직접 확인해 봅시다.

    기호는 다음과 같습니다.
    - $n \in \mathbb{Z}$: 정수 표본 인덱스
    - $T_s = 1/f_s$: 샘플링 간격 (초)
    - $t_n = n T_s = n / f_s$: $n$번째 샘플링 시각

    주파수가 $s_1 = m f_s \pm s_0$ ($m \in \mathbb{Z}$) 인 코사인 신호를 $t_n = n / f_s$ 에서 평가합니다.

    $$
    \cos\bigl(2\pi (m f_s \pm s_0)\,t_n\bigr) = \cos\!\left(2\pi (m f_s \pm s_0)\frac{n}{f_s}\right) = \cos\!\left(2\pi m n \pm 2\pi s_0 \frac{n}{f_s}\right)
    $$

    $m$ 과 $n$ 이 모두 정수이므로 $2\pi m n$ 은 $2\pi$ 의 정수배입니다. 코사인 함수는 $2\pi$ 주기를 갖고 짝함수($\cos(-\theta) = \cos(\theta)$)이므로 다음이 항등적으로 성립합니다.

    $$
    \cos\!\left(2\pi m n \pm 2\pi s_0 \frac{n}{f_s}\right) = \cos\!\left(\pm 2\pi s_0 \frac{n}{f_s}\right) = \cos(2\pi s_0 n T_s)
    $$

    즉, 정수 $n$ 에 대해서는 $s_0$, $f_s - s_0$, $f_s + s_0$, $2f_s - s_0$ 가 모두 똑같은 표본값을 생성합니다.

    한편 [1장](01-complex-rotation.md)의 복소 회전 관점 $e^{2\pi i s t_n}$ 으로 보면 훨씬 더 많은 정보가 보입니다. $s_0 \in (f_s/2, f_s)$ 인 양의 주파수 회전을 샘플링하면:

    $$
    e^{2\pi i s_0 \frac{n}{f_s}} = e^{2\pi i (s_0 - f_s)\frac{n}{f_s}} \cdot e^{2\pi i n} = e^{-2\pi i (f_s - s_0) t_n}
    $$

    실수 $\cos$ 에서는 부호가 사라져 양의 주파수처럼만 보였지만, 복소 회전을 추적하면 한 스텝당 각도가 $\pi$ 를 넘어 반 바퀴 이상 돌아가기 때문에, 우리 눈에는 반대 방향(음의 주파수 $-(f_s - s_0)$)으로 역회전하는 것처럼 보입니다. 이것이 바로 영화에서 바퀴가 거꾸로 도는 현상의 정확한 대수적 원인입니다.

---

## 4. 구체적 수치 계산 예제

### 예제 1: 고주파 성분의 에일리어싱과 표본열 일치 확인

두 정현파가 합쳐진 연속 신호를 생각해 봅시다.

$$
x(t) = \cos(2\pi \cdot 70 t) + 0.5\sin(2\pi \cdot 30 t)
$$

이 신호는 $30\,\text{Hz}$ 와 $70\,\text{Hz}$ 성분을 가지므로 대역폭은 $B = 70\,\text{Hz}$ 이고, 나이퀴스트율은 $2B = 140\,\text{Hz}$ 입니다. 두 가지 샘플링 속도를 비교해 봅시다.

1. **충분한 샘플링 ($f_s = 200\,\text{Hz} \ge 140\,\text{Hz}$)**:
   - 나이퀴스트 주파수 $f_{\text{Nyq}} = 100\,\text{Hz}$ 입니다.
   - 두 성분 $30\,\text{Hz}$ 와 $70\,\text{Hz}$ 모두 $[0, 100]\,\text{Hz}$ 안에 들어가므로 에일리어싱이 전혀 발생하지 않고, 휘태커-섀넌 보간으로 원신호 $x(t)$ 를 완벽하게 복원할 수 있습니다.

2. **언더샘플링 ($f_s = 100\,\text{Hz} < 140\,\text{Hz}$)**:
   - 나이퀴스트 주파수가 $f_{\text{Nyq}} = 50\,\text{Hz}$ 로 내려갑니다.
   - $30\,\text{Hz} \le 50\,\text{Hz}$ 성분은 그대로 $30\,\text{Hz}$ 에 남지만, $70\,\text{Hz} > 50\,\text{Hz}$ 성분은 $m = 1$ 일 때 에일리어싱 주파수 $s_{\text{alias}} = |70 - 100| = 30\,\text{Hz}$ 로 접혀 들어옵니다!
   - 실제로 $t_n = n / 100$ 에서 $n = 0, 1, 2, 3$ 표본값을 원신호 $x(t_n)$ 과 에일리어싱된 저주파 신호 $x_{\text{alias}}(t) = \cos(2\pi \cdot 30 t) + 0.5\sin(2\pi \cdot 30 t)$ 에서 각각 계산해 보면 완전히 일치합니다.

| 표본 인덱스 $n$ | 시각 $t_n$ ($\text{s}$) | 원신호 $x(t_n) = \cos(1.4\pi n) + 0.5\sin(0.6\pi n)$ | 에일리어싱 신호 $x_{\text{alias}}(t_n) = \cos(0.6\pi n) + 0.5\sin(0.6\pi n)$ |
| :---: | :---: | :---: | :---: |
| $0$ | $0.00$ | $1.000000$ | $1.000000$ |
| $1$ | $0.01$ | $\cos(1.4\pi) + 0.5\sin(0.6\pi) = 0.166511$ | $\cos(0.6\pi) + 0.5\sin(0.6\pi) = 0.166511$ |
| $2$ | $0.02$ | $\cos(2.8\pi) + 0.5\sin(1.2\pi) = -1.102910$ | $\cos(1.2\pi) + 0.5\sin(1.2\pi) = -1.102910$ |
| $3$ | $0.03$ | $\cos(4.2\pi) + 0.5\sin(1.8\pi) = 0.515124$ | $\cos(1.8\pi) + 0.5\sin(1.8\pi) = 0.515124$ |

$70\,\text{Hz}$ 코사인이 $30\,\text{Hz}$ 코사인과 완벽하게 겹쳐 버렸기 때문에, 이 표본열만 보고서는 원래 $70\,\text{Hz}$ 성분이 있었다는 사실을 영원히 복원할 수 없습니다.

<figure markdown>
![70 Hz 와 30 Hz 정현파가 같은 표본을 지나는 모습](images/05-aliasing-samples.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 서로 다른 두 신호가 만드는 같은 표본열</span>

검은 점은 $f_s = 100\,\text{Hz}$ 로 뽑은 표본입니다. 위쪽에서 $70\,\text{Hz}$ 와 $30\,\text{Hz}$ 코사인은 모든 표본 시각에서 만납니다. 아래쪽은 예제의 $x(t)$ 와 $x_{\text{alias}}(t)$ 입니다. 표의 네 값 $1.000000,\ 0.166511,\ -1.102910,\ 0.515124$ 를 두 곡선이 함께 지납니다.
</figcaption>
</figure>

---

### 예제 2: 휘태커-섀넌 Sinc 보간으로 표본 사이의 값 복원하기

이번에는 $1\,\text{Hz}$ 코사인 신호 $f(t) = \cos(2\pi t)$ ($B = 1\,\text{Hz}$) 를 나이퀴스트율 $2\,\text{Hz}$ 보다 큰 $f_s = 4\,\text{Hz}$ ($T_s = 0.25\,\text{s}$) 로 샘플링한 뒤, 표본과 표본 사이의 중간 시각 $t = 0.125\,\text{s}$ 에서의 값을 휘태커-섀넌 보간 급수로 복원해 봅시다.

- 참값: $f(0.125) = \cos(2\pi \cdot 0.125) = \cos\left(\frac{\pi}{4}\right) = \frac{\sqrt{2}}{2} \approx 0.707107$
- 표본값 $f(n T_s) = \cos\left(\frac{\pi n}{2}\right)$:
  - 짝수 $n$: $n = 0 \implies 1$, $n = \pm 2 \implies -1$, $n = \pm 4 \implies 1$
  - 홀수 $n$: $\cos\left(\frac{\pi n}{2}\right) = 0$ (모든 홀수 항은 $0$ 이 되어 계산에서 사라짐)

$t = 0.125$ 일 때 $f_s t = 4 \times 0.125 = 0.5$ 이므로 보간 항은 $f(n T_s)\,\mathrm{sinc}(0.5 - n)$ 이 됩니다. 중심 주변 5개 짝수 항($n = 0, \pm 2, \pm 4$)을 차례로 계산해 봅시다.

1. $n = 0$: $1 \cdot \mathrm{sinc}(0.5) = \frac{\sin(\pi/2)}{\pi/2} = \frac{2}{\pi} \approx 0.636620$
2. $n = +2$: $(-1) \cdot \mathrm{sinc}(-1.5) = -\frac{\sin(-3\pi/2)}{-3\pi/2} = -\frac{1}{-3\pi/2} = +\frac{2}{3\pi} \approx +0.212207$
3. $n = -2$: $(-1) \cdot \mathrm{sinc}(2.5) = -\frac{\sin(5\pi/2)}{5\pi/2} = -\frac{2}{5\pi} \approx -0.127324$
4. $n = +4$: $1 \cdot \mathrm{sinc}(-3.5) = \frac{\sin(-7\pi/2)}{-7\pi/2} = \frac{1}{-7\pi/2} = -\frac{2}{7\pi} \approx -0.090946$
5. $n = -4$: $1 \cdot \mathrm{sinc}(4.5) = \frac{\sin(9\pi/2)}{9\pi/2} = \frac{2}{9\pi} \approx +0.070736$

부분합을 구해 보면 참값 $\frac{\sqrt{2}}{2} \approx 0.707107$ 로 빠르게 수렴하는 것을 확인할 수 있습니다.
- $n \in \{0, \pm 2\}$ 합: $0.636620 + 0.212207 - 0.127324 = 0.721502$
- $n \in \{0, \pm 2, \pm 4\}$ 합: $0.721502 - 0.090946 + 0.070736 = 0.701292$

실제로 무한 급수를 끝까지 더하면 $\frac{2}{\pi}\left(1 + \frac{1}{3} - \frac{1}{5} - \frac{1}{7} + \frac{1}{9} + \frac{1}{11} - \cdots\right) = \frac{\sqrt{2}}{2}$ 로 정확히 수렴합니다(이는 라이프니츠/마델룽 형 교대 급수 항등식과 일치합니다).

<figure markdown>
![표본별 sinc 항의 합으로 복원한 코사인](images/05-sinc-interpolation.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> sinc 항을 더해 표본 사이를 메우는 과정</span>

가는 파란 곡선은 $n = 0, \pm 2, \pm 4$ 의 표본별 sinc 항입니다. 각 항은 자기 표본에서만 값을 갖고 다른 표본 시각에서는 $0$ 입니다. 주황 곡선은 다섯 항의 합입니다. $t = 0.125$ 에서 합은 $0.701292$ 로, 참값 $0.707107$ 에 가깝습니다. 항을 쓰지 않은 바깥쪽($|t| > 1$)에서는 합이 참값에서 벗어납니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **RoPE(회전 위치 인코딩)의 샘플링과 긴 문맥 외삽**: 트랜스포머의 [RoPE(Rotary Position Embedding)](../../ai/llm-techniques/01-rope.md)는 토큰 위치 $m \in \mathbb{Z}_{\ge 0}$ 에 대해 $k$번째 2차원 평면을 각도 $m \theta_k$ 만큼 회전시킵니다. 이는 연속 회전파 $e^{i \theta_k t}$ 를 샘플링 간격 $T_s = 1$ (표본 속도 $f_s = 1\,\text{sample/token}$) 로 표본 추출하는 과정과 완벽히 같습니다. 일반 주파수로 환산한 최대 주파수는 $s_0 = \frac{1}{2\pi} \approx 0.1592\,\text{cycles/token} < 0.5$ 로 나이퀴스트 한계 내에 있습니다. 하지만 문맥 창을 $L$ 에서 $\alpha L$ 로 늘리는 [긴 문맥 확장](../../ai/llm-techniques/02-long-context.md)에서 위치 인덱스만 압축(Position Interpolation, $m \mapsto m/\alpha$)하면 고주파 차원의 변별력이 흐려지고, 반대로 아무 스케일링 없이 외삽하면 저주파·고주파 차원 간의 상대 위상이 에일리어싱처럼 충돌합니다. 이를 해결하기 위해 등장한 NTK-aware 및 YaRN 스케일링은 주파수 기저(`base`)를 조절해 모든 대역이 샘플링 해상도 안에서 겹치지 않게 재배치하는 스펙트럼 엔지니어링입니다([7. AI의 회전 위치 인코딩과 주파수 기저](07-rope-frequency-ai.md)).
- **비전 신경망(CNN·ViT) 다운샘플링의 공간 에일리어싱**: 이미지 분류나 생성 모델에서 `stride=2` 합성곱이나 최대 풀링(MaxPooling), 그리고 ViT의 패치 임베딩(`stride=P`)은 2차원 공간 격자에서 표본을 건너뛰어 뽑는 서브샘플링 연산입니다. 사전 저역통과 필터 없이 스트라이드를 적용하면 이미지의 미세한 격자 무늬나 경계선(고주파)이 엉뚱한 저주파 물결 무늬(모아레 패턴, 에일리어싱)로 접혀 들어가, 입력 이미지가 단 $1$ 픽셀만 옆으로 이동해도 예측 확률이 출렁이는 **이동 불변성(shift-invariance) 붕괴** 가 일어납니다. 이를 막기 위해 서브샘플링 직전에 가우시안·이항 저역통과 필터를 끼워 넣는 BlurPool 기법이 표준 안티-에일리어싱 해법으로 쓰입니다.
- **신경망 좌표 표현(INR / NeRF)과 나이퀴스트 대역폭**: 좌표 $(x, y, z)$ 를 입력받아 픽셀이나 3D 밀도를 출력하는 MLP([MLP와 기초 신경망](../../ai/d2l/03-mlp.md))는 저주파 편향 때문에 고주파 디테일을 그리지 못합니다. 이를 극복하려고 $\gamma(x) = [\cos(2\pi b_k x), \sin(2\pi b_k x)]$ 형태의 푸리에 특징 인코딩을 넣을 때, 최대 주파수 $b_{\max}$ 를 학습 데이터의 픽셀·복셀 샘플링 간격이 허용하는 나이퀴스트 주파수보다 무작정 크게 잡으면 학습점 사이가 기괴하게 출렁이는 심각한 에일리어싱 과적합이 발생합니다.
- **오디오·시계열 토큰화와 양자화 잡음**: 음성 생성 모델이나 [어텐션 메커니즘](../../ai/attention/01-scaled-dot-product.md) 기반 멀티모달 트랜스포머([Transformer](../../ai/d2l/08-attention-transformer.md))가 연속 파형을 다룰 때는 시간 축 샘플링(에일리어싱 관리)과 진폭 축 이산화([양자화](../../ai/llm-techniques/09-quantization.md))를 동시에 거칩니다. 시간 축 샘플링 정리가 대역 제한 신호의 무손실 복원을 보장하는 반면, 진폭 양자화는 수치 정밀도 한계에 따른 양자화 잡음 바닥을 형성합니다([수치해석](../numerical-analysis/index.md)).

---

## 정리

| 핵심 개념 | 수식 / 조건 | 직관적 의미 |
| :--- | :--- | :--- |
| **디랙 델타 빗살** | $\mathrm{III}_{T_s}(t) = \sum_n \delta(t - n T_s) \;\longleftrightarrow\; f_s \sum_k \delta(s - k f_s)$ | 시간 격자 샘플링은 주파수 영역에 간격 $f_s=1/T_s$ 로 스펙트럼을 무한 복제 |
| **나이퀴스트 조건** | $f_s \ge 2B$ ($T_s \le \frac{1}{2B}$) | 중앙 스펙트럼 $[-B, B]$ 와 이웃 복사본이 겹치지 않기 위한 최소 표본 속도 |
| **휘태커-섀넌 보간** | $f(t) = \sum_{n=-\infty}^{\infty} f(n T_s)\,\mathrm{sinc}(f_s t - n)$ | 이상적 저역통과 필터링으로 대역 제한 연속 신호를 $100\%$ 재구성 |
| **에일리어싱(주파수 접힘)** | $s_{\text{alias}} = \min_{m \in \mathbb{Z}} |s_0 - m f_s|$ ($f_s < 2B$ 일 때) | 나이퀴스트 주파수 $f_s/2$ 를 넘는 고주파가 저주파로 위장해 복구 불가능하게 뒤섞임 |

- 시간 영역 곱셈이 주파수 영역 합성곱으로 바뀌는 원리와 이상적 저역통과 필터의 $\mathrm{sinc}$ 커널 유도는 앞 장 [4. 합성곱 정리와 필터링](04-convolution-theorem.md)에서 확인하십시오.
- 디랙 델타의 푸리에 급수와 푸리에 변환 쌍은 [2. 주기 함수와 푸리에 급수](02-fourier-series.md) 및 [3. 푸리에 변환과 성질](03-fourier-transform.md)을 참고하십시오.
- 이제 시간과 주파수를 **모두 이산적이고 유한한 배열** 로 다루어 컴퓨터가 $O(N \log N)$ 에 스펙트럼을 계산하는 다음 장 [6. 이산 푸리에 변환(DFT)과 FFT](06-dft-fft.md)로 나아갑니다.
- 이산 샘플링된 회전 주파수가 실제 거대 언어 모델의 문맥 길이 확장과 어떻게 직결되는지는 [7. AI의 회전 위치 인코딩과 주파수 기저](07-rope-frequency-ai.md)에서 자세히 다룹니다.
