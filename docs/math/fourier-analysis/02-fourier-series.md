---
title: 2. 주기 함수와 푸리에 급수
tags:
  - math
  - fourier-analysis
---

# 2. 주기 함수와 푸리에 급수

[1장](01-complex-rotation.md)에서는 오일러 공식 $e^{i\theta} = \cos\theta + i\sin\theta$ 를 통해 삼각함수와 복소 지수함수가 단위원 위의 회전 운동이라는 하나의 기하학적 대상임을 확인했습니다.
이제 자연스러운 질문이 뒤따릅니다. 사인이나 코사인처럼 단순한 파동이 아니라, 사각파·톱니파·음성 파형처럼 복잡한 **주기 함수(periodic function)** 도 기본 회전들의 합으로 분해할 수 있을까요?

조제프 푸리에(Joseph Fourier)의 대답은 "그렇다"였습니다. 임의의 주기 함수는 기본 주파수의 정수배에 해당하는 정현파(또는 복소 지수함수)들을 적절한 진폭과 위상으로 더해 재구성할 수 있습니다.
이번 장에서는 함수 공간의 내적을 도입해 삼각함수와 복소 지수함수가 **직교 기저(orthogonal basis)** 를 이룸을 보이고, **푸리에 계수 공식**, 최소제곱 최량 근사 성질, **파르세발 항등식(Parseval's identity)** 과 급수의 수렴 조건을 유도합니다.

!!! info "원문과 자료"

    - 주 교재: Brad Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261) — 1장 Periodicity (공식 강의 페이지: <https://see.stanford.edu/Course/EE261>, 공식 강의록 PDF: <https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf>)

---

## 1. 주기 함수와 함수 공간의 내적

### 1.1 주기와 조화 주파수

함수 $f : \mathbb{R} \to \mathbb{C}$ 가 어떤 양수 $T > 0$ 에 대해 모든 $t \in \mathbb{R}$ 에서 다음을 만족하면 $f$ 를 **주기 $T$ 인 주기 함수($T$-periodic function)** 라 합니다.

$$
f(t + T) = f(t) \qquad (\forall t \in \mathbb{R})
$$

이 식을 만족하는 가장 작은 양수 $T$ 를 **기본 주기(fundamental period)** 라 부릅니다.
주기 $T$ 가 주어지면 초당 반복 횟수인 **기본 주파수(fundamental frequency)** $\nu_0 = 1/T$ 와 라디안 단위의 **기본 각주파수(fundamental angular frequency)** $\omega_0 = 2\pi / T$ 가 정해집니다.
시간이 $t$ 에서 $t + T$ 로 흐를 때 위상 $\frac{2\pi n t}{T}$ 는 정확히 $2\pi n$ 만큼 변하므로, 모든 정수 $n \in \mathbb{Z}$ 에 대해 다음 함수들은 모두 주기 $T$ 를 공유합니다.

$$
\cos\left(\frac{2\pi n t}{T}\right), \qquad \sin\left(\frac{2\pi n t}{T}\right), \qquad e^{2\pi i n t / T}
$$

여기서 $n = \pm 1$ 은 기본파(fundamental), $|n| \ge 2$ 는 기본 주파수의 정수배 진동을 뜻하는 **고조파(harmonics)** 입니다.
Osgood의 강의록은 $T=1$ 인 $1$-주기 함수($e^{2\pi i n t}$)에서 출발해 일반 주기 $T$ 로 확장하며, 진동수 표현에서 $2\pi$ 를 지수 안에 명시하는 표기법을 사용합니다. 이 책에서도 $2\pi n t / T$ 표기를 기본으로 쓰되, 필요할 때 각주파수 $\omega_0 = 2\pi/T$ 표기($e^{i n \omega_0 t}$)와의 대응을 함께 밝힙니다.

### 1.2 함수의 내적과 $L^2$ 노름

[선형대수학](../linear-algebra/index.md)에서 유한차원 벡터 $\mathbf{u}, \mathbf{v} \in \mathbb{C}^d$ 의 내적이 각 성분의 곱을 더한 $\sum_k u_k \overline{v_k}$ 이었듯, 주기 $T$ 인 두 함수 $f, g$ 사이의 **정규화된 $L^2$ 내적(inner product)** 은 한 주기 구간의 평균 곱으로 정의합니다.

$$
\langle f, g \rangle = \frac{1}{T} \int_0^T f(t)\,\overline{g(t)}\,dt
$$

두 함수가 주기 $T$ 를 가지므로 적분 구간 $[0, T]$ 를 $[-T/2, T/2]$ 나 $[a, a+T]$ 로 옮겨도 내적 값은 변하지 않습니다.
이 내적으로부터 함수의 크기(제곱평균제곱근, RMS)를 재는 **노름(norm)** 과 **평균 에너지(power)** 가 정의됩니다.

$$
\|f\|_2 = \sqrt{\langle f, f \rangle} = \left(\frac{1}{T} \int_0^T |f(t)|^2\,dt\right)^{1/2}, \qquad \|f\|_2^2 = \frac{1}{T} \int_0^T |f(t)|^2\,dt < \infty
$$

한 주기에서 제곱 적분이 유한한 함수들의 집합을 $L^2([0, T])$ (또는 $L^2(\mathbb{T}_T)$)라 부릅니다.
두 함수가 $\langle f, g \rangle = 0$ 을 만족하면 **직교(orthogonal)** 한다고 말하며, $\|f\|_2 = 1$ 이면 **단위(정규, unit)** 함수라고 부릅니다.

---

## 2. 삼각함수·복소지수 직교 기저

### 2.1 복소지수 정규직교 기저

정수 $n \in \mathbb{Z}$ 마다 다음과 같은 복소지수 함수족을 정의합시다.

$$
\phi_n(t) = e^{2\pi i n t / T}, \qquad n \in \mathbb{Z}
$$

이 함수들은 단위원 위에서 초당 $n/T$ 바퀴 회전하는 기저 벡터이며, 놀랍게도 서로 다른 $n, m$ 에 대해 완전히 직교하고 자기 자신과의 내적은 정확히 $1$ 입니다.

$$
\langle \phi_n, \phi_m \rangle = \frac{1}{T} \int_0^T e^{2\pi i n t / T}\,e^{-2\pi i m t / T}\,dt = \delta_{nm} = \begin{cases} 1 & n = m \\ 0 & n \neq m \end{cases}
$$

즉, $\{\phi_n\}_{n \in \mathbb{Z}}$ 는 $L^2([0, T])$ 의 **정규직교 기저(orthonormal basis)** 입니다.

### 2.2 실수 삼각함수 직교 기저와 두 표현의 등가성

복소수를 쓰지 않고 실수 사인·코사인만 모아도 직교 기저를 만들 수 있습니다. 집합

$$
\left\{1\right\} \cup \left\{\cos\left(\frac{2\pi n t}{T}\right),\; \sin\left(\frac{2\pi n t}{T}\right)\right\}_{n=1}^{\infty}
$$

의 원소들 역시 서로 다른 함수끼리의 내적이 모두 $0$ 입니다. 다만 정규화 상수만 다릅니다.

$$
\langle 1, 1 \rangle = 1, \qquad \left\langle \cos\frac{2\pi n t}{T}, \cos\frac{2\pi n t}{T} \right\rangle = \left\langle \sin\frac{2\pi n t}{T}, \sin\frac{2\pi n t}{T} \right\rangle = \frac{1}{2} \qquad (n \ge 1)
$$

따라서 주기 함수 $f$ 의 **실수 푸리에 급수(real Fourier series)** 와 **복소 푸리에 급수(complex Fourier series)** 는 표현만 다를 뿐 수학적으로 완전히 같은 급수입니다.

$$
f(t) \sim \frac{a_0}{2} + \sum_{n=1}^{\infty} \left(a_n \cos\frac{2\pi n t}{T} + b_n \sin\frac{2\pi n t}{T}\right) = \sum_{n=-\infty}^{\infty} c_n\,e^{2\pi i n t / T}
$$

??? note "수식 배경과 전개: 복소지수 기저의 정규직교성과 삼각함수 계수 변환 유도"

    복소지수 함수족 $\phi_n(t) = e^{2\pi i n t / T}$ 이 왜 정규직교 기저를 이루며, 실수 계수 $(a_n, b_n)$ 와 복소 계수 $c_n$ 이 어떻게 연결되는지 단계별로 확인합니다.

    **1단계: 복소지수 내적의 직접 계산**

    켤레 복소수의 성질 $\overline{e^{i\theta}} = e^{-i\theta}$ 를 적용해 내적 적분을 씁니다.

    $$
    \langle \phi_n, \phi_m \rangle = \frac{1}{T} \int_0^T e^{2\pi i n t / T} e^{-2\pi i m t / T}\,dt = \frac{1}{T} \int_0^T e^{2\pi i (n - m) t / T}\,dt
    $$

    - **$n = m$ 인 경우**: 피적분 함수가 $e^0 = 1$ 이므로 적분 결과는 $\frac{1}{T}\int_0^T 1\,dt = 1$ 입니다.
    - **$n \neq m$ 인 경우**: $k = n - m \neq 0$ 이라 두면 원시함수를 구해 양 끝점을 대입할 수 있습니다.

    $$
    \frac{1}{T}\left[\frac{T}{2\pi i k}\,e^{2\pi i k t / T}\right]_{0}^{T} = \frac{1}{2\pi i k}\left(e^{2\pi i k} - e^{0}\right) = \frac{1}{2\pi i k}(1 - 1) = 0
    $$

    $k$ 가 $0$ 이 아닌 정수이므로 $e^{2\pi i k} = \cos(2\pi k) + i\sin(2\pi k) = 1$ 이 되어 완벽히 상쇄됩니다.

    **2단계: 삼각함수를 복소지수로 전개해 계수 관계 얻기**

    오일러 공식에서 $\cos\theta = \frac{e^{i\theta} + e^{-i\theta}}{2}$ 와 $\sin\theta = \frac{e^{i\theta} - e^{-i\theta}}{2i}$ 를 실수 푸리에 급수의 $n$ 번째 항($n \ge 1$)에 대입합니다 ($\theta_n = 2\pi n t / T$).

    $$
    a_n \cos\theta_n + b_n \sin\theta_n = a_n \frac{e^{i\theta_n} + e^{-i\theta_n}}{2} + b_n \frac{e^{i\theta_n} - e^{-i\theta_n}}{2i}
    $$

    $1/i = -i$ 를 이용해 $e^{i\theta_n}$ 항과 $e^{-i\theta_n}$ 항을 모읍니다.

    $$
    a_n \cos\theta_n + b_n \sin\theta_n = \left(\frac{a_n - i b_n}{2}\right) e^{i\theta_n} + \left(\frac{a_n + i b_n}{2}\right) e^{-i\theta_n}
    $$

    이를 $\sum_{n=-\infty}^\infty c_n e^{2\pi i n t / T}$ 의 $+n$ 항과 $-n$ 항에 대응시키면 계수 변환 공식을 얻습니다.

    $$
    c_0 = \frac{a_0}{2}, \qquad c_n = \frac{a_n - i b_n}{2}, \qquad c_{-n} = \frac{a_n + i b_n}{2} \quad (n \ge 1)
    $$

    반대로 실수 함수 $f$ 에 대해 $a_n, b_n$ 이 실수이므로 $c_{-n} = \overline{c_n}$ (**켤레 대칭, Hermitian symmetry**)이 성립하며, $a_n = c_n + c_{-n} = 2\operatorname{Re}(c_n)$ 과 $b_n = i(c_n - c_{-n}) = -2\operatorname{Im}(c_n)$ 로 되돌릴 수 있습니다.

---

## 3. 푸리에 계수 공식과 최량 근사

### 3.1 푸리에 계수 공식

$f(t) = \sum_{m=-\infty}^{\infty} c_m \phi_m(t)$ 로 전개된다고 가정하고 양변에 기저 벡터 $\phi_n$ 과의 내적을 취하면(적분과 무한합의 교환이 정당화될 때), 직교성 $\langle \phi_m, \phi_n \rangle = \delta_{mn}$ 덕분에 $m = n$ 인 단 하나의 항만 살아남습니다.

$$
\langle f, \phi_n \rangle = \sum_{m=-\infty}^{\infty} c_m \langle \phi_m, \phi_n \rangle = c_n
$$

따라서 $n$ 번째 **복소 푸리에 계수(Fourier coefficient)** $\hat{f}(n)$ 은 다음과 같습니다.

$$
\hat{f}(n) = c_n = \frac{1}{T} \int_0^T f(t)\,e^{-2\pi i n t / T}\,dt \qquad (n \in \mathbb{Z})
$$

마찬가지로 실수 삼각함수 기저의 직교성(노름 제곱이 $1/2$)을 이용하면 **실수 푸리에 계수** 를 얻습니다.

$$
a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \qquad a_n = \frac{2}{T}\int_0^T f(t)\cos\left(\frac{2\pi n t}{T}\right)dt, \qquad b_n = \frac{2}{T}\int_0^T f(t)\sin\left(\frac{2\pi n t}{T}\right)dt
$$

여기서 $\frac{a_0}{2} = \hat{f}(0)$ 은 신호의 한 주기 평균값, 즉 **직류(DC) 성분** 입니다.

### 3.2 부분합과 최소제곱 최량 근사

실제 계산에서는 무한히 많은 항을 더할 수 없으므로 차수 $N$ 에서 자른 **푸리에 부분합(partial sum)** 을 씁니다.

$$
S_N f(t) = \sum_{n=-N}^{N} \hat{f}(n)\,e^{2\pi i n t / T}
$$

흥미로운 사실은 주파수 $\{-N, \dots, N\}$ 의 복소지수 함수들로 만든 임의의 선형 결합 $p_N(t) = \sum_{n=-N}^N d_n \phi_n(t)$ 중에서, 평균제곱 오차 $\|f - p_N\|_2^2$ 를 최소화하는 유일한 계수 선택이 바로 $d_n = \hat{f}(n)$ 이라는 점입니다.
이를 푸리에 부분합의 **최량 $L^2$ 근사(best $L^2$ approximation) 성질** 이라 부릅니다.

??? note "수식 배경과 전개: 푸리에 계수가 최소제곱 오차를 최소화하는 증명과 베셀 부등식"

    임의의 계수 $d_{-N}, \dots, d_N \in \mathbb{C}$ 로 만든 삼각 다항식 $p_N = \sum_{n=-N}^N d_n \phi_n$ 과 원함수 $f$ 사이의 제곱 오차 $\|f - p_N\|_2^2$ 를 전개해 최솟값을 찾습니다.

    **1단계: 내적 전개**

    $\|h\|_2^2 = \langle h, h \rangle$ 와 내적의 선형성, 그리고 기저의 정규직교성 $\langle \phi_n, \phi_m \rangle = \delta_{nm}$ 을 차례로 적용합니다.

    $$
    \|f - p_N\|_2^2 = \left\langle f - \sum_{n=-N}^N d_n \phi_n,\; f - \sum_{m=-N}^N d_m \phi_m \right\rangle = \|f\|_2^2 - \sum_{n=-N}^N \overline{d_n}\langle f, \phi_n \rangle - \sum_{n=-N}^N d_n \overline{\langle f, \phi_n \rangle} + \sum_{n=-N}^N |d_n|^2
    $$

    **2단계: 완전제곱식으로 묶기**

    $\hat{f}(n) = \langle f, \phi_n \rangle$ 로 표기하고 각 $n$ 마다 $|\hat{f}(n)|^2$ 를 더했다가 빼면 복소수 완전제곱 형태가 드러납니다.

    $$
    \|f - p_N\|_2^2 = \|f\|_2^2 - \sum_{n=-N}^N |\hat{f}(n)|^2 + \sum_{n=-N}^N \left(|d_n|^2 - \overline{d_n}\hat{f}(n) - d_n\overline{\hat{f}(n)} + |\hat{f}(n)|^2\right)
    $$

    마지막 괄호는 정확히 $|d_n - \hat{f}(n)|^2$ 입니다.

    $$
    \|f - p_N\|_2^2 = \|f\|_2^2 - \sum_{n=-N}^N |\hat{f}(n)|^2 + \sum_{n=-N}^N |d_n - \hat{f}(n)|^2
    $$

    **3단계: 최솟값과 베셀 부등식**

    앞의 두 항은 $d_n$ 에 무관하며, 마지막 항 $\sum |d_n - \hat{f}(n)|^2 \ge 0$ 은 오직 모든 $n$ 에 대해 $d_n = \hat{f}(n)$ 일 때만 $0$ 이 됩니다. 즉 $p_N = S_N f$ 가 유일한 최량 근사입니다.
    게다가 이때 좌변은 음이 아니므로 $\|f - S_N f\|_2^2 \ge 0$ 로부터 **베셀 부등식(Bessel's inequality)** 을 즉시 얻습니다.

    $$
    \sum_{n=-N}^{N} |\hat{f}(n)|^2 \le \|f\|_2^2 \quad \xrightarrow{N \to \infty} \quad \sum_{n=-\infty}^{\infty} |\hat{f}(n)|^2 \le \|f\|_2^2
    $$

---

## 4. 파르세발 항등식과 수렴

### 4.1 파르세발 항등식: 에너지 보존

복소지수 기저 $\{\phi_n\}_{n \in \mathbb{Z}}$ 는 $L^2([0, T])$ 에서 **완비 정규직교 기저(complete orthonormal basis)** 를 이룹니다. 완비성은 $N \to \infty$ 일 때 근사 오차가 $0$ 으로 사라짐($\lim_{N\to\infty} \|f - S_N f\|_2 = 0$)을 뜻합니다.
앞선 접이식 박스의 등식에서 $d_n = \hat{f}(n)$ 을 넣고 $N \to \infty$ 극한을 취하면 베셀 부등식이 등식으로 바뀝니다. 이것이 **파르세발 항등식(Parseval's identity)** 입니다.

$$
\|f\|_2^2 = \frac{1}{T}\int_0^T |f(t)|^2\,dt = \sum_{n=-\infty}^{\infty} |\hat{f}(n)|^2
$$

실수 푸리에 계수로 적으면 $\hat{f}(0) = a_0/2$ 이고 $|\hat{f}(n)|^2 + |\hat{f}(-n)|^2 = 2\left|\frac{a_n - ib_n}{2}\right|^2 = \frac{a_n^2 + b_n^2}{2}$ 이므로 다음 꼴을 얻습니다.

$$
\frac{1}{T}\int_0^T |f(t)|^2\,dt = \frac{a_0^2}{4} + \frac{1}{2}\sum_{n=1}^{\infty} \left(a_n^2 + b_n^2\right)
$$

파르세발 항등식은 유클리드 공간의 회전이 벡터 길이를 보존하는 것처럼, 시간 영역에서 푸리에 계수 공간(주파수 영역)으로 기저를 바꾸어도 신호의 **총 평균 에너지(전력)가 정확히 보존됨** 을 말해 줍니다. $|\hat{f}(n)|^2$ 은 주파수 $n/T$ 에 실린 에너지 비율(**전력 스펙트럼**)입니다.

### 4.2 푸리에 급수의 수렴과 깁스 현상

"푸리에 급수 $S_N f(t)$ 가 원래 함수 $f(t)$ 로 수렴하는가?"라는 질문에는 [해석학](../real-analysis/index.md)에서 구분하는 세 가지 수렴 방식에 따라 답이 달라집니다.

1. **$L^2$ 수렴(평균제곱 수렴)**: $f \in L^2([0, T])$ 이기만 하면 $\|f - S_N f\|_2 \to 0$ 이 항상 성립합니다. 에너지 관점의 오차는 언제나 $0$ 으로 갑니다.
2. **점별 수렴(Dirichlet 정리)**: $f$ 가 한 주기에서 **구간별 매끄러운(piecewise smooth)** 함수이면(유한 개의 점프 불연속점과 좌·우 미분계수 존재), 모든 점 $t$ 에서 부분합은 좌극한과 우극한의 산술 평균으로 수렴합니다.

$$
\lim_{N \to \infty} S_N f(t) = \frac{f(t^+) + f(t^-)}{2}
$$

   연속인 점에서는 $f(t)$ 그 자체로 수렴합니다.
3. **균등 수렴(Uniform convergence)**: $f$ 가 실수 전체에서 **연속**이고($f(0) = f(T)$ 포함) 구간별 매끄러우면, $\sum_{n=-\infty}^\infty |\hat{f}(n)| < \infty$ 가 성립해 $S_N f$ 가 $f$ 로 균등 수렴합니다.

반면 $f$ 에 점프 불연속점(예: 사각파)이 있으면 균등 수렴이 깨지고 **깁스 현상(Gibbs phenomenon)** 이 나타납니다.
불연속점 양옆에서 부분합 $S_N f$ 가 실제 높이보다 점프 크기의 **약 $9\%$** 만큼 튀어 오르는(overshoot) 봉우리가 생기는데, $N$ 을 아무리 키워도 봉우리의 폭만 좁아질 뿐 **높이 자체는 사라지지 않고 약 $9\%$ 로 수렴** 합니다.

??? note "수식 배경과 전개: 리만-르베그 보조정리와 매끄러움에 따른 계수 감쇠 속도"

    왜 매끄러운 함수는 적은 항만으로도 잘 근사되고, 불연속점이 있는 함수는 급수가 느리게 수렴하며 깁스 현상을 일으킬까요? 부분적분이 그 이유를 바로 보여 줍니다.

    **1단계: 리만-르베그 보조정리(Riemann-Lebesgue Lemma)**

    $\int_0^T |f(t)|\,dt < \infty$ 인 모든 적분 가능 함수에 대해 진동 주파수 $|n|$ 이 커질수록 양과 음의 진동이 서로 상쇄되어 푸리에 계수는 반드시 $0$ 으로 감쇠합니다.

    $$
    \lim_{|n| \to \infty} \hat{f}(n) = 0
    $$

    **2단계: 미분 가능성과 감쇠 차수**

    $f$ 가 연속 주기 함수이고 미분 $f'$ 도 적분 가능하다고 합시다($n \neq 0$). $\hat{f}(n)$ 의 적분에 부분적분을 적용합니다.

    $$
    \hat{f}(n) = \frac{1}{T}\int_0^T f(t)\,e^{-2\pi i n t / T}\,dt = \left[\frac{f(t)\,e^{-2\pi i n t / T}}{-2\pi i n}\right]_0^T + \frac{T}{2\pi i n} \cdot \frac{1}{T}\int_0^T f'(t)\,e^{-2\pi i n t / T}\,dt
    $$

    $f$ 와 $e^{-2\pi i n t / T}$ 가 모두 주기 $T$ 로 연속이므로 경계항 $[ \cdots ]_0^T$ 은 $0$ 이 되어 사라집니다. 따라서 도함수의 푸리에 계수 $\widehat{f'}(n)$ 과 다음 관계를 얻습니다.

    $$
    \hat{f}(n) = \frac{T}{2\pi i n}\,\widehat{f'}(n) \quad \Longleftrightarrow \quad \widehat{f'}(n) = \frac{2\pi i n}{T}\,\hat{f}(n)
    $$

    같은 절차를 $k$ 번 반복하면($f$ 가 $k-1$ 번 연속 미분 가능하고 주기 조건을 만족할 때) 계수는 적어도 $O(1/|n|^{k+1})$ 또는 $O(1/|n|^k)$ 로 빠르게 줄어듭니다.

    - **점프 불연속이 있는 함수** (사각파): 경계항이 $0$ 이 되지 않아 $|\hat{f}(n)| \sim \frac{1}{|n|}$ 로 매우 느리게 감쇠하며, $\sum \frac{1}{|n|} = \infty$ 이므로 절대 수렴하지 않습니다.
    - **연속이지만 꺾인 함수** (삼각파): 1회 부분적분의 경계항은 사라지고 1차 도함수가 점프하므로 $|\hat{f}(n)| \sim \frac{1}{|n|^2}$ 로 감쇠해 $\sum \frac{1}{|n|^2} < \infty$ (균등 수렴)가 성립합니다.
    - **무한히 매끄러운 주기 함수** ($C^\infty$): 어떤 다항식 $1/|n|^k$ 보다도 빠르게 초다항식적으로(super-polynomially) 감쇠합니다.

<figure markdown>
![매끄러움에 따른 푸리에 계수 감쇠](images/02-coefficient-decay.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 매끄러움과 계수 감쇠 속도</span>

주기 $T = 2$ 인 세 함수의 계수 크기 $|\hat{f}(n)|$ 를 로그-로그 축에 그렸습니다. 사각파는 기울기 $-1$, 삼각파는 기울기 $-2$ 인 직선을 따릅니다. 매끄러운 함수 $\frac{1}{4(1.25 - \cos\pi t)}$ 의 계수는 $\frac{1}{3}2^{-n}$ 으로, 어떤 직선보다 빨리 떨어집니다.
</figcaption>
</figure>

---

## 5. 구체적 수치 예제: 사각파의 푸리에 급수와 파르세발 검증

주기 $T = 2$ 인 홀함수(odd function) 사각파 $f(t)$ 를 $[-1, 1)$ 구간에서 다음과 같이 정의합시다.

$$
f(t) = \begin{cases} -1 & (-1 < t < 0) \\ 0 & (t = -1, 0) \\ +1 & (0 < t < 1) \end{cases}, \qquad f(t + 2) = f(t)
$$

### 5.1 푸리에 계수 계산

주기가 $T = 2$ 이므로 $\frac{2\pi n t}{T} = \pi n t$ 가 됩니다.

1. **$a_n$ 계산**: $f(-t) = -f(t)$ (기함수)이고 $\cos(\pi n t)$ 는 우함수이므로 곱 $f(t)\cos(\pi n t)$ 는 기함수입니다. 대칭 구간 $[-1, 1]$ 위에서 적분하면 모든 $n \ge 0$ 에 대해 $a_n = 0$ 입니다.
2. **$b_n$ 계산**: $f(t)\sin(\pi n t)$ 는 우함수이므로 $[0, 1]$ 적분의 두 배가 됩니다.

$$
b_n = \frac{2}{2}\int_{-1}^{1} f(t)\sin(\pi n t)\,dt = 2\int_0^1 \sin(\pi n t)\,dt = 2\left[-\frac{\cos(\pi n t)}{\pi n}\right]_0^1 = \frac{2(1 - (-1)^n)}{\pi n}
$$

따라서 짝수 $n = 2k$ 에서는 $b_{2k} = 0$, 홀수 $n = 2k-1$ 에서는 $b_{2k-1} = \frac{4}{\pi(2k-1)}$ 입니다.
복소 푸리에 계수로 적으면 $c_n = -i b_n / 2$ 이므로 홀수 $n$ 에 대해 $\hat{f}(n) = \frac{2}{i \pi n} = -\frac{2i}{\pi n}$ (짝수 $n$ 은 $0$)입니다.

### 5.2 부분합 수치 평가

$S_N f(t) = \frac{4}{\pi}\left(\sin(\pi t) + \frac{\sin(3\pi t)}{3} + \frac{\sin(5\pi t)}{5} + \cdots\right)$ 를 $t = 0.5$ (참값 $f(0.5) = 1.0$)에서 계산해 봅시다. $\sin(\pi/2) = 1$, $\sin(3\pi/2) = -1$, $\sin(5\pi/2) = 1$, $\sin(7\pi/2) = -1$ 입니다.

| 최고 차수 $N$ | 부분합 $S_N f(0.5)$ | 수치 근사값 | 참값 $1.0$ 과의 오차 |
| :--- | :--- | :--- | :--- |
| $N = 1$ | $\frac{4}{\pi}(1)$ | $1.2732$ | $+0.2732$ |
| $N = 3$ | $\frac{4}{\pi}\left(1 - \frac{1}{3}\right)$ | $0.8488$ | $-0.1512$ |
| $N = 5$ | $\frac{4}{\pi}\left(1 - \frac{1}{3} + \frac{1}{5}\right)$ | $1.1035$ | $+0.1035$ |
| $N = 7$ | $\frac{4}{\pi}\left(1 - \frac{1}{3} + \frac{1}{5} - \frac{1}{7}\right)$ | $0.9216$ | $-0.0784$ |

부분합은 참값 $1.0$ 주변을 교대로 진동하며 수렴하며, $N \to \infty$ 극한은 유명한 라이프니츠 급수 $\frac{4}{\pi}\left(1 - \frac{1}{3} + \frac{1}{5} - \cdots\right) = \frac{4}{\pi} \cdot \frac{\pi}{4} = 1$ 이 됩니다. 반면 불연속점 $t = 0$ 에서는 $\sin(0) = 0$ 이므로 모든 $N$ 에 대해 $S_N f(0) = 0 = \frac{f(0^+) + f(0^-)}{2}$ 가 성립합니다.

<figure markdown>
![사각파의 푸리에 부분합과 깁스 현상](images/02-square-wave-gibbs.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 사각파의 부분합과 깁스 현상</span>

왼쪽은 부분합 $S_1, S_3, S_7$ 이고, 점은 표에 나온 $t = 0.5$ 의 값입니다. 오른쪽은 불연속점 근처를 확대한 그림입니다. $N$ 이 커지면 봉우리가 $t = 0$ 쪽으로 좁아집니다. 봉우리 높이는 $1.179$ 근처에 머뭅니다. 참값 $1$ 보다 점프 크기 $2$ 의 약 $9\%$ 만큼 높습니다.
</figcaption>
</figure>

### 5.3 파르세발 항등식과 에너지 누적 검증

시간 영역에서 사각파의 평균 에너지는 모든 점에서 $|f(t)|^2 = 1$ (유한 개 점 제외)이므로 정확히 $1$ 입니다.

$$
\|f\|_2^2 = \frac{1}{2}\int_{-1}^{1} |f(t)|^2\,dt = 1
$$

주파수 영역에서 각 고조파가 차지하는 에너지 $\frac{1}{2}b_n^2 = \frac{8}{\pi^2 n^2}$ (홀수 $n$)를 더해 봅시다.

- $N = 1$: $E_1 = \frac{8}{\pi^2} \approx 0.8106$ (**81.1%**)
- $N = 3$: $E_3 = \frac{8}{\pi^2}\left(1 + \frac{1}{9}\right) \approx 0.9006$ (**90.1%**)
- $N = 5$: $E_5 = \frac{8}{\pi^2}\left(1 + \frac{1}{9} + \frac{1}{25}\right) \approx 0.9331$ (**93.3%**)
- $N \to \infty$: 오일러의 바젤 문제 변형 $\sum_{k=0}^{\infty} \frac{1}{(2k+1)^2} = \frac{\pi^2}{8}$ 덕분에

$$
\sum_{n=-\infty}^{\infty} |\hat{f}(n)|^2 = \frac{8}{\pi^2} \sum_{k=0}^{\infty} \frac{1}{(2k+1)^2} = \frac{8}{\pi^2} \cdot \frac{\pi^2}{8} = 1 = \|f\|_2^2
$$

  시간 영역 에너지와 주파수 영역 에너지가 소수점 오차 없이 일치합니다.

---

## AI·딥러닝과의 연결

1. **트랜스포머 위치 인코딩과 RoPE의 다중 주파수 기저**: [트랜스포머와 어텐션](../../ai/d2l/08-attention-transformer.md)의 사인·코사인 위치 인코딩과 [RoPE](../../ai/llm-techniques/01-rope.md) 는 토큰 위치 $m$ 을 서로 다른 각주파수 $\theta_i = b^{-2i/d}$ 를 갖는 $(\cos m\theta_i, \sin m\theta_i)$ 쌍으로 표현합니다. 이는 위치 신호를 서로 다른 주파수 대역의 조화 함수(푸리에 급수 기저)에 투영하는 것과 같습니다. 빠른 주파수($i \approx 0$)는 가까운 토큰 구별을, 느린 주파수($i \approx d/2 - 1$)는 긴 문맥의 거시적 위치를 담당합니다.
2. **신경망의 스펙트럼 편향(Spectral Bias)과 푸리에 피처**: [다층 퍼셉트론(MLP)](../../ai/d2l/03-mlp.md)을 좌표 $(x, y)$ 입력에 직접 학습시키면, 경사하강법은 함수의 저주파 성분부터 먼저 맞추고 고주파 세부 윤곽은 매우 느리게 학습합니다(F-Principle / spectral bias). NeRF나 좌표 기반 신경망이 입력 $x$ 를 바로 넣지 않고 $[\sin(2^0 \pi x), \cos(2^0 \pi x), \dots, \sin(2^{K-1} \pi x), \cos(2^{K-1} \pi x)]$ 로 매핑(Fourier feature mapping)하는 이유는 고주파 푸리에 기저를 직접 제공해 급수 수렴 속도를 극적으로 끌어올리기 위함입니다.
3. **직교 표현과 노름 보존**: 파르세발 항등식은 직교·유니타리 기저 변환이 벡터의 $L^2$ 노름(에너지)을 바꿈 없이 보존함을 보여 줍니다. 심층 신경망에서 가중치 행렬을 직교화하거나 스펙트럼 노름을 제어하는 기법([Muon 옵티마이저](../../ai/llm-techniques/optimizer/03-muon.md), [선형대수학](../linear-algebra/index.md)) 역시 신호와 그래디언트의 에너지가 층을 거치며 폭발·소실되지 않게 막는 같은 원리에 서 있습니다.

---

## 정리

- **직교 기저**: 주기 $T$ 함수 공간 $L^2([0, T])$ 에서 $\{\phi_n(t) = e^{2\pi i n t / T}\}_{n \in \mathbb{Z}}$ 는 $\langle \phi_n, \phi_m \rangle = \delta_{nm}$ 을 만족하는 정규직교 기저입니다.
- **푸리에 계수와 최량 근사**: $\hat{f}(n) = \frac{1}{T}\int_0^T f(t) e^{-2\pi i n t / T}\,dt$ 는 부분합 $S_N f$ 가 평균제곱 오차 $\|f - S_N f\|_2^2$ 를 최소화하도록 하는 유일한 계수입니다.
- **파르세발 항등식**: $\frac{1}{T}\int_0^T |f(t)|^2\,dt = \sum_{n=-\infty}^\infty |\hat{f}(n)|^2$ 이며, 시간 영역 에너지와 주파수 영역 에너지가 일치합니다.
- **수렴과 매끄러움**: 함수가 매끄러울수록 푸리에 계수는 빠르게($1/|n|^k$) 감쇠하며, 불연속점에서는 $S_N f$ 가 좌·우극한의 평균으로 수렴하되 약 $9\%$ 의 깁스 현상이 남습니다.

이전 장 [1. 복소수, 오일러 공식과 회전 행렬](01-complex-rotation.md)에서 준비한 복소 회전 기하가 이번 장에서 주기 함수의 이산 스펙트럼(정수배 주파수 $n/T$)으로 확장되었습니다. 다음 장 [3. 푸리에 변환과 성질](03-fourier-transform.md)에서는 주기 $T \to \infty$ 극한을 취해 비주기 함수까지 아우르는 연속 푸리에 변환을 다룹니다. 함수 공간과 수렴 개념의 엄밀한 기초는 [해석학](../real-analysis/index.md)에서 확인할 수 있습니다.
