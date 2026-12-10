---
title: 6. 비선형 방정식과 뉴턴법
tags:
  - math
  - numerical-analysis
---

# 6. 비선형 방정식과 뉴턴법

앞 장까지 다룬 연립일차방정식 $A\mathbf{x} = \mathbf{b}$ 나 고윳값 문제는 행렬 분해(LU, QR, SVD)를 통해 유한 번의 대수적 연산으로 정확해(부동소수점 반올림 오차 이내)에 도달할 수 있습니다. 그러나 현실의 과학 계산과 머신러닝에서 만나는 방정식은 대부분 **비선형 방정식** $f(x) = 0$ 또는 $\mathbf{F}(\mathbf{x}) = \mathbf{0}$ 꼴입니다. 5차 이상의 일반 다항식이나 초월함수($e^x - 3x = 0$, 신경망의 손실 함수 기울기 $\nabla L(\boldsymbol{\theta}) = \mathbf{0}$)는 닫힌 형태의 근의 공식이 존재하지 않으므로, 초기 추정값에서 출발해 해로 다가가는 **반복법(iterative method)** 을 써야 합니다. 이 장에서는 절대 실패하지 않는 **이분법(bisection method)** 에서 출발해, 미분 없이 빠르게 수렴하는 **할선법(secant method)**, 매 단계 오차의 자릿수를 두 배씩 늘리는 **뉴턴-랩슨 법(Newton-Raphson method)** 의 2차 수렴 증명, 그리고 이를 다변수로 확장한 **다차원 뉴턴법**과 수치적 함정들을 살펴봅니다.

!!! info "원문과 자료"
    - 교재: Cleve Moler, *Numerical Computing with MATLAB* ([공식 챕터 PDF 모음](https://www.mathworks.com/moler/chapters/)), Chapter 4 (*Zeros and Roots*)
    - 참고: David Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, ACM Computing Surveys, Vol. 23, No. 1, 1991 (부동소수점 반올림과 상쇄, 정지 조건의 한계)
    - 핵심 연결: [1장](01-floating-point.md)의 기계 엡실론 $\varepsilon_{\mathrm{mach}}$, [2장](02-rounding-cancellation.md)의 유효 숫자 상쇄, [3장](03-condition-number.md)의 조건수 개념을 비선형 근 찾기에 적용하고, [4장](04-linear-systems-lu-qr.md)의 LU 분해로 다차원 뉴턴 스텝을 계산

---

## 1. 근 찾기 문제, 조건수, 수렴 차수

### 비선형 방정식의 조건수와 중근의 함정

연속함수 $f: [a, b] \to \mathbb{R}$ 에 대해 $f(r) = 0$ 을 만족하는 값 $r$ 을 **근(root)** 또는 **영점(zero)** 이라 합니다. 유한 정밀도 컴퓨터에서 근을 찾을 때는 $f(x) = 0$ 을 정확히 만족하는 대신 작은 섭동 $\delta f$ 를 포함한 $f(\hat{r}) = \delta f$ 를 풀게 됩니다. [3장](03-condition-number.md)에서 정의한 조건수 관점에서 보면, 함수값의 오차 $\delta f$ 가 근의 오차 $\delta r = \hat{r} - r$ 로 얼마나 증폭되는지는 근에서의 미분계수 $f'(r)$ 에 반비례합니다.

$$
\delta f \approx f'(r)\,\delta r \quad \Longrightarrow \quad |\delta r| \approx \frac{|\delta f|}{|f'(r)|}
$$

- **단순근(simple root, $f'(r) \ne 0$)**: 기울기가 가파를수록 함수값의 부동소수점 오차가 근의 위치 오차로 작게 전파되어 **잘 조건화된(well-conditioned)** 문제입니다.
- **중근(multiple root, $f'(r) = 0$)**: 예를 들어 $f(x) = (x - 1)^m$ ($m \ge 2$) 은 $r = 1$ 근처에서 그래프가 $x$ 축에 납작하게 달라붙습니다. 만약 함수값 평가에 $10^{-16}$ 수준의 반올림 오차가 섞이면, $|(\hat{r} - 1)^m| \approx 10^{-16}$ 이 되어 근의 불확실성이 $|\hat{r} - 1| \approx 10^{-16/m}$ 으로 급격히 커집니다($m=2$ 이면 $10^{-8}$, $m=4$ 이면 $10^{-4}$). 즉, 중근은 본질적으로 **악조건(ill-conditioned)** 문제입니다.

### 수렴 차수와 점근 오차 상수

반복법이 생성하는 수열 $\{x_k\}_{k=0}^{\infty}$ 가 참 근 $r$ 로 수렴할 때, $k$ 번째 오차를 $e_k = x_k - r$ 라 합시다. 다음 극한을 만족하는 가장 큰 실수 $p \ge 1$ 을 **수렴 차수(order of convergence)**, 양의 상수 $C$ 를 **점근 오차 상수(asymptotic error constant)** 라 합니다.

$$
\lim_{k \to \infty} \frac{|e_{k+1}|}{|e_k|^p} = C \quad (C > 0)
$$

| 수렴 유형 | 차수 $p$ | 대표 알고리즘 | 오차 감소 직관 (한 단계마다) |
| :--- | :--- | :--- | :--- |
| **선형 수렴 (Linear)** | $p = 1$ ($0 < C < 1$) | 이분법, 고정점 반복 | 오차가 일정 비율 $C$ 로 감소 ($\sim 3.3$ 단계마다 유효 숫자 $1$ 자리 확보) |
| **초선형 수렴 (Superlinear)** | $1 < p < 2$ (예: $p \approx 1.618$) | 할선법, 준뉴턴법(BFGS) | 단계가 갈수록 유효 숫자가 점점 더 빠르게 증가 |
| **2차 수렴 (Quadratic)** | $p = 2$ | 뉴턴-랩슨 법 (단순근) | 유효 자릿수가 **매 단계 약 2배**로 폭발 ($10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$) |

### 부동소수점 환경에서의 정지 조건

이론과 달리 컴퓨터는 $e_k = 0$ 에 도달하기 전에 기계 엡실론 $\varepsilon_{\mathrm{mach}}$ 의 벽에 부딪힙니다([1장](01-floating-point.md)). 따라서 반복을 멈출 때는 다음 두 기준을 조합해 사용합니다.

$$
|x_{k+1} - x_k| \le \varepsilon_{\mathrm{rel}} |x_{k+1}| + \varepsilon_{\mathrm{abs}} \qquad \text{또는} \qquad |f(x_k)| \le \varepsilon_f
$$

- $|x_{k+1} - x_k|$ 만 보면 $x_k$ 가 천천히 움직이는 평탄한 구간에서 거짓 수렴할 수 있고, $|f(x_k)|$ 만 보면 기울기가 매우 작은 중근 근처에서 근과 멀리 떨어져 있어도 일찍 멈출 수 있습니다.
- 또한 IEEE 754 `binary64` ($\varepsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$) 에서는 $r$ 주변에서 함수값 $f(x)$ 의 평가 자체가 $\sim |f_{\text{terms}}|\varepsilon_{\mathrm{mach}}$ 의 부동소수점 잡음을 가지므로, $|x_{k+1} - x_k|$ 가 $\mathrm{ulp}(r)$ 수준에 닿으면 더 반복해도 무작위 진동만 일어납니다.

---

## 2. 이분법 (Bisection Method)

### 중간값 정리와 알고리즘

**이분법**은 가장 단순하지만 수학적으로 가장 믿음직한 근 찾기 알고리즘입니다. 닫힌구간 $[a_0, b_0]$ 에서 함수 $f$ 가 연속이고 양 끝점의 부호가 서로 다르면($f(a_0) f(b_0) < 0$), 중간값 정리에 의해 구간 안에 반드시 하나 이상의 근이 존재합니다. 매 단계 구간의 중점 $m_k$ 를 계산하고, 부호가 바뀌는 절반 구간을 다음 구간으로 선택합니다.

$$
m_k = a_k + \frac{b_k - a_k}{2}
$$

- **구간 갱신**:
  - $\operatorname{sign}(f(a_k)) \cdot \operatorname{sign}(f(m_k)) < 0$ 이면 근은 $[a_k, m_k]$ 에 있으므로 $(a_{k+1}, b_{k+1}) = (a_k, m_k)$.
  - $\operatorname{sign}(f(m_k)) \cdot \operatorname{sign}(f(b_k)) < 0$ 이면 $(a_{k+1}, b_{k+1}) = (m_k, b_k)$.
  - $f(m_k) = 0$ 이면 즉시 종료.

!!! warning "부동소수점 구현 시 두 가지 함정"
    1. 중점을 `(a_k + b_k) / 2` 로 계산하면 `a_k + b_k` 가 오버플로우하거나 부호가 같고 크기가 큰 두 수의 유한 정밀도 덧셈에서 중점이 구간 $[a_k, b_k]$ 밖으로 삐져나올 수 있습니다. 항상 `a_k + (b_k - a_k) / 2` 를 써야 합니다.
    2. 부호 판별을 `f(a_k) * f(m_k) < 0` 으로 작성하면 두 함수값이 모두 $10^{-200}$ 처럼 매우 작을 때 곱이 언더플로우하여 `0.0` 이 될 수 있습니다([1장](01-floating-point.md)). 대신 `sign(f(a_k)) != sign(f(m_k))` 처럼 부호만 비교해야 합니다.

### 오차 상계와 선형 수렴

매 단계 구간의 길이가 정확히 절반으로 줄어들므로, $k$ 번 반복한 뒤의 구간 $[a_k, b_k]$ 에서 중점 $m_k$ 를 근사해로 취하면 오차는 반드시 다음 상계를 만족합니다.

$$
|r - m_k| \le \frac{b_k - a_k}{2} = \frac{b_0 - a_0}{2^{k+1}}
$$

이분법은 함수가 미분 불가능해도, 근 근처에서 심하게 진동해도 오차 상계를 **100% 보장**합니다. 반면 매 단계 유효 이진 자릿수(bit)를 정확히 $1$ 비트씩만 얻는 선형 수렴이므로, 초기 구간 길이 $b_0 - a_0 = 1$ 에서 `binary64` 정밀도($\sim 2^{-53} \approx 1.11 \times 10^{-16}$) 까지 좁히려면 최소 $52\text{–}53$ 번의 함수 평가가 필요합니다.

??? note "수식 배경과 전개: 이분법의 오차 상계와 필요 반복 횟수 유도"
    초기 구간 $[a_0, b_0]$ 의 길이를 $L_0 = b_0 - a_0$ 라 합시다.

    1. **구간 길이의 귀납적 감소**: $k=0$ 일 때 구간 길이는 $L_0$, 중점은 $m_0 = \frac{a_0 + b_0}{2}$ 입니다. 참 근 $r$ 은 $[a_0, m_0]$ 또는 $[m_0, b_0]$ 중 한쪽에 속하므로 $m_0$ 과 $r$ 사이의 거리는 최대 절반 구간 길이인 $L_0 / 2$ 를 넘을 수 없습니다. 한 번 선택을 마친 새 구간 $[a_1, b_1]$ 의 길이는 $L_1 = L_0 / 2$ 입니다. 이를 $k$ 번 반복하면 구간 길이는 다음과 같습니다.

    $$
    b_k - a_k = \frac{b_0 - a_0}{2^k}
    $$

    2. **중점 근사의 최대 오차**: $k$ 번째 구간의 중점 $m_k = a_k + \frac{b_k - a_k}{2}$ 를 추정치로 삼으면 $r \in [a_k, b_k]$ 이므로 다음이 성립합니다.

    $$
    |r - m_k| \le \frac{b_k - a_k}{2} = \frac{b_0 - a_0}{2^{k+1}}
    $$

    3. **목표 허용오차 $\varepsilon$ 달성에 필요한 최소 반복 횟수 $k$**: 오차 상계가 $\varepsilon$ 이하가 되도록 부등식을 풀면 다음과 같습니다.

    $$
    \frac{b_0 - a_0}{2^{k+1}} \le \varepsilon \quad \Longleftrightarrow \quad 2^{k+1} \ge \frac{b_0 - a_0}{\varepsilon} \quad \Longleftrightarrow \quad k \ge \log_2\!\left(\frac{b_0 - a_0}{\varepsilon}\right) - 1
    $$

    예를 들어 $b_0 - a_0 = 1$ 이고 $\varepsilon = 10^{-15}$ 라면 $\log_2(10^{15}) = 15 \log_2 10 \approx 49.83$ 이므로 $k \ge 49$ 번의 반복만으로 어떤 연속함수든 오차 $10^{-15}$ 이내로 좁힐 수 있습니다.

---

## 3. 뉴턴-랩슨 법과 2차 수렴 속도 증명

이분법은 안전하지만 느립니다. 만약 $f$ 가 매끄럽게 미분 가능하다면, 함수의 값뿐만 아니라 **기울기(도함수 $f'$)** 정보를 함께 써서 훨씬 과감하게 근을 향해 도약할 수 있습니다.

### 접선 선형화와 반복 공식

현재 추정점 $x_k$ 근처에서 $f(x)$ 를 1차 테일러 다항식(접선)으로 근사합니다.

$$
f(x) \approx T_1(x) = f(x_k) + f'(x_k)(x - x_k)
$$

원래의 비선형 방정식 $f(x) = 0$ 대신 이 선형 근사식의 근 $T_1(x_{k+1}) = 0$ 을 풀면 **뉴턴-랩슨(Newton-Raphson) 반복 공식**을 얻습니다($f'(x_k) \ne 0$).

$$
x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}
$$

기하학적으로는 점 $(x_k, f(x_k))$ 에서 그은 접선이 $x$ 축과 만나는 절편을 다음 추정점 $x_{k+1}$ 로 삼는 과정입니다.

### 2차 수렴(Quadratic Convergence) 정리

뉴턴법의 위력은 근에 충분히 가까워졌을 때 오차가 제곱에 비례해 줄어든다는 점에 있습니다.

**정리 (뉴턴법의 국소 2차 수렴)**: $f$ 가 근 $r$ 을 포함하는 열린구간에서 2번 연속 미분 가능($f \in C^2$)하고, $r$ 이 단순근($f(r) = 0$, $f'(r) \ne 0$)이라 합시다. 초기값 $x_0$ 가 $r$ 에 충분히 가까우면 뉴턴법의 수열 $\{x_k\}$ 는 $r$ 로 수렴하며, 오차 $e_k = x_k - r$ 은 다음을 만족합니다.

$$
\lim_{k \to \infty} \frac{|e_{k+1}|}{|e_k|^2} = \left|\frac{f''(r)}{2 f'(r)}\right|
$$

??? note "수식 배경과 전개: 뉴턴-랩슨 법의 2차 수렴(Quadratic Convergence) 완전 증명"
    참 근 $r$ 이 $x_k$ 에 가깝고 $f \in C^2$ 일 때, 테일러 정리를 라그랑주 나머지 항과 함께 전개해 봅시다.

    1. **$x_k$ 중심에서 $r$ 을 대입한 2차 테일러 전개**: $f(r) = 0$ 이므로, $x_k$ 와 $r$ 사이에 어떤 점 $\xi_k$ 가 존재하여 다음이 성립합니다.

    $$
    0 = f(r) = f(x_k) + f'(x_k)(r - x_k) + \frac{1}{2} f''(\xi_k)(r - x_k)^2
    $$

    여기서 $e_k = x_k - r$ 이므로 $r - x_k = -e_k$ 를 대입하면 다음과 같습니다.

    $$
    0 = f(x_k) - f'(x_k) e_k + \frac{1}{2} f''(\xi_k) e_k^2
    $$

    2. **뉴턴 업데이트 식과 결합하여 $e_{k+1}$ 표현**: $f'(x_k) \ne 0$ 이므로 양변을 $f'(x_k)$ 로 나눕니다.

    $$
    \frac{f(x_k)}{f'(x_k)} - e_k + \frac{f''(\xi_k)}{2 f'(x_k)} e_k^2 = 0
    $$

    뉴턴 반복 공식 $x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}$ 의 양변에서 참 근 $r$ 을 빼면 $e_{k+1} = e_k - \frac{f(x_k)}{f'(x_k)}$ 입니다. 이를 위 식에 대입하면 완벽한 오차 점화식을 얻습니다.

    $$
    e_{k+1} = x_{k+1} - r = \frac{f''(\xi_k)}{2 f'(x_k)} e_k^2
    $$

    3. **수렴 조건(충분히 가까운 $x_0$) 확인**: $r$ 근방 $[r - \delta, r + \delta]$ 에서 $|f'(x)|$ 의 최솟값이 $m > 0$ 이고 $|f''(x)|$ 의 최댓값이 $M$ 이라 하면 상수 $K = \frac{M}{2m}$ 에 대해 $|e_{k+1}| \le K |e_k|^2$ 가 성립합니다. 만약 초기 오차가 $K |e_0| < 1$ 을 만족하면 귀납적으로 $|e_k| \le \frac{1}{K}(K|e_0|)^{2^k} \to 0$ 으로 수렴합니다.

    4. **극한 취하기**: $x_k \to r$ 이면 $x_k$ 와 $r$ 사이에 낀 $\xi_k$ 도 반드시 $r$ 로 수렴합니다. $f'$ 와 $f''$ 가 연속이므로 양변을 $|e_k|^2$ 으로 나누고 $k \to \infty$ 극한을 취하면 증명이 끝납니다.

    $$
    \lim_{k \to \infty} \frac{|e_{k+1}|}{|e_k|^2} = \lim_{k \to \infty} \left|\frac{f''(\xi_k)}{2 f'(x_k)}\right| = \left|\frac{f''(r)}{2 f'(r)}\right|
    $$

    5. **만약 $r$ 이 중복도 $m \ge 2$ 인 중근이라면?**: $f(x) = (x - r)^m h(x)$ ($h(r) \ne 0$) 를 뉴턴 공식에 넣으면 $x - r = e_k$ 에 대해 다음과 같이 약분됩니다.

    $$
    e_{k+1} = e_k - \frac{e_k^m h(x_k)}{m e_k^{m-1} h(x_k) + e_k^m h'(x_k)} = e_k \left(1 - \frac{1}{m + O(e_k)}\right) \approx \frac{m - 1}{m} e_k
    $$

    즉, 중근에서는 $f'(r) = 0$ 이 되어 2차 수렴이 무너지고 점근 상수 $C = \frac{m-1}{m}$ 의 **선형 수렴**으로 퇴화합니다($m=2$ 이면 매 단계 오차가 고작 절반씩만 줄어듦).

### 뉴턴법의 실패 유형과 실용적 보완

뉴턴법은 2차 수렴이라는 압도적 속도를 가지지만 **전역 수렴(global convergence)을 보장하지 못합니다.**

- **도함수 소실 또는 평탄 구간**: $f'(x_k) \approx 0$ 이면 접선이 거의 수평이 되어 $x_{k+1}$ 이 수천, 수만 단위로 날아갑니다(overshooting).
- **순환 진동(cycling)과 발산**: 변곡점 주변에서 초기값을 잡으면 두 점 사이를 무한히 왕복하거나 발산할 수 있습니다(예: $f(x) = \arctan x$ 에서 $|x_0| > 1.3917$ 이면 발산).
- **도함수 계산 비용**: 매 단계 $f(x_k)$ 와 $f'(x_k)$ 두 가지를 모두 계산해야 합니다.

<figure markdown>
![뉴턴법의 접선 반복과 평탄한 구간에서의 발산](images/06-newton-tangent.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 뉴턴법의 접선 반복과 실패 사례</span>

왼쪽은 $f(x) = x^3 - x - 2$ 입니다. $x_0 = 1$ 에서 그은 접선의 $x$ 절편이 $x_1 = 2$ 이고, 이어서 $x_2 = 1.6364$, $x_3 = 1.5304$ 로 근 $r = 1.5214$ 에 다가갑니다. 오른쪽은 $f(x) = \arctan x$ 입니다. $x_0 = 1.5$ 에서 출발하면 평탄한 구간의 접선이 멀리 튕겨 $x_4 = 32.3$ 까지 발산합니다. $x_0 = 1.2$ 에서 출발하면 수렴합니다.
</figcaption>
</figure>

---

## 4. 할선법 (Secant Method)과 하이브리드 기법

### 미분 없이 접선 대신 할선 쓰기

도함수 $f'(x)$ 의 해석적 식이 너무 복잡하거나 블랙박스 시뮬레이션이라 도함수를 알 수 없을 때, 뉴턴 공식의 $f'(x_k)$ 를 직전 두 점 $x_{k-1}, x_k$ 의 차분(할선의 기울기)으로 대체하면 **할선법(secant method)** 이 됩니다.

$$
f'(x_k) \approx \frac{f(x_k) - f(x_{k-1})}{x_k - x_{k-1}}
\quad \Longrightarrow \quad
x_{k+1} = x_k - f(x_k) \frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}
$$

!!! warning "할선법의 대수적 동치 식과 유효 숫자 상쇄"
    위 식을 통분하면 수학적으로는 $x_{k+1} = \frac{x_{k-1} f(x_k) - x_k f(x_{k-1})}{f(x_k) - f(x_{k-1})}$ 와 완전히 같습니다. 그러나 **부동소수점 계산에서는 통분한 식을 절대 쓰면 안 됩니다!** $x_k$ 와 $x_{k-1}$ 이 근 $r$ 에 가까워질수록 두 항 $x_{k-1} f(x_k)$ 와 $x_k f(x_{k-1})$ 의 크기와 부호가 비슷해져 분자에서 치명적인 **유효 숫자 상쇄(catastrophic cancellation)** 가 일어납니다([2장](02-rounding-cancellation.md)). 반면 원래의 증분 형태 $x_k - f(x_k)\frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}$ 는 보정항의 크기가 $O(f(x_k))$ 로 작기 때문에 $x_k$ 의 상위 유효 숫자가 손상되지 않습니다.

### 황금비 $\varphi \approx 1.618$ 의 초선형 수렴과 계산 효율

할선법은 뉴턴법($p=2$)보다 수렴 차수가 약간 낮지만, 함수 평가가 매 단계 **1번**만 필요합니다($f(x_{k-1})$ 은 이전 단계 값을 재사용). 오차 점화식이 $e_{k+1} \approx C \, e_k e_{k-1}$ 형태를 따르며, 그 수렴 차수는 **황금비(golden ratio)** $\varphi = \frac{1 + \sqrt{5}}{2} \approx 1.618034$ 입니다.

함수 평가 1회당 얻는 유효 자릿수 효율을 비교해 봅시다.
- 뉴턴법은 1단계($f$ 와 $f'$ 총 2회 평가)에 차수 $2$ 를 얻으므로, 평가 1회당 실효 수렴 차수는 $2^{1/2} \approx 1.414$ 입니다.
- 할선법은 1단계(1회 평가)에 차수 $1.618$ 을 얻으므로, **도함수 계산 비용이 함수값 계산과 비슷하거나 더 클 때는 할선법이 뉴턴법보다 실질적으로 더 빠릅니다.**

??? note "수식 배경과 전개: 할선법의 황금비 수렴 차수($\varphi \approx 1.618$) 유도"
    $f \in C^2$, 단순근 $r$ 근방에서 할선법의 오차 점화식과 차수 $p$ 를 구해 봅시다.

    1. **오차 점화식의 꼴**: $x_{k+1} - r = \frac{(x_k - r)f(x_{k-1}) - (x_{k-1} - r)f(x_k)}{f(x_{k-1}) - f(x_k)}$ 에 테일러 전개 $f(x) = f'(r)e + \frac{1}{2}f''(r)e^2 + O(e^3)$ 를 대입하고 분모와 분자를 정리합니다.

    $$
    e_{k+1} = \frac{e_k \left(f'(r)e_{k-1} + \frac{1}{2}f''(r)e_{k-1}^2\right) - e_{k-1}\left(f'(r)e_k + \frac{1}{2}f''(r)e_k^2\right)}{f'(r)(e_{k-1} - e_k) + O(e_{k-1}^2 - e_k^2)}
    $$

    분자에서 $f'(r) e_k e_{k-1}$ 항이 정확히 소거되고 $\frac{1}{2}f''(r) e_k e_{k-1} (e_{k-1} - e_k)$ 가 남습니다. 분자와 분모의 $(e_{k-1} - e_k)$ 를 약분하면 다음 점화식을 얻습니다.

    $$
    e_{k+1} \approx \frac{f''(r)}{2 f'(r)} \, e_k \, e_{k-1} = C \, e_k \, e_{k-1}
    $$

    2. **수렴 차수 $p$ 의 대수 방정식**: $|e_{k+1}| \approx K |e_k|^p$ 로 수렴한다고 가정하면, 마찬가지로 $|e_k| \approx K |e_{k-1}|^p$ 이므로 $|e_{k-1}| \approx (|e_k| / K)^{1/p}$ 입니다. 이를 $|e_{k+1}| \approx C |e_k| |e_{k-1}|$ 에 대입합니다.

    $$
    K |e_k|^p \approx C |e_k| \left(\frac{|e_k|}{K}\right)^{1/p} = \frac{C}{K^{1/p}} |e_k|^{1 + 1/p}
    $$

    3. **지수 비교**: 양변의 $|e_k|$ 지수가 같아야 하므로 다음 이차방정식을 얻습니다.

    $$
    p = 1 + \frac{1}{p} \quad \Longleftrightarrow \quad p^2 - p - 1 = 0
    $$

    $p > 0$ 인 근을 구하면 바로 황금비입니다.

    $$
    p = \frac{1 + \sqrt{5}}{2} \approx 1.618034
    $$

### 실전 표준: 브렌트 법(Brent's Method)과 `fzero`

실무 수치 라이브러리(MATLAB의 `fzero`, SciPy의 `brentq`)는 단일 알고리즘 대신 **이분법의 안정성 + 할선법/역이차 보간법의 속도**를 결합한 **하이브리드(safeguarded) 방법**을 씁니다.
- 항상 부호가 반대인 구간 $[a_k, b_k]$ 를 유지합니다(bracketing).
- 할선법(또는 3점을 이용한 역이차 보간)이 제안한 다음 점이 구간 $[a_k, b_k]$ 안에 안전하게 들어가고 구간을 충분히 줄이면 그 점을 채택합니다.
- 구간 밖으로 벗어나거나 수렴이 너무 느리면 즉시 **이분법 스텝으로 강제 회귀**하여 최악의 경우에도 수렴을 보장합니다.

### 수치 예제 1: $f(x) = x^3 - x - 2 = 0$ 에서 세 방법 비교

연속함수 $f(x) = x^3 - x - 2$ ($f'(x) = 3x^2 - 1$, $f''(x) = 6x$) 는 $[1, 2]$ 에서 $f(1) = -2 < 0$, $f(2) = 4 > 0$ 이므로 유일한 실근 $r \approx 1.521379706805$ 를 가집니다. 이 근에서 점근 오차 상수는 $C = \left|\frac{f''(r)}{2 f'(r)}\right| \approx \frac{9.128278}{2 \times 5.943789} \approx 0.767884$ 입니다.

1. **이분법** ($[a_0, b_0] = [1, 2]$):
   - $k=0$: $m_0 = 1.5$, $f(1.5) = -0.125 < 0 \implies [1.5, 2.0]$, 오차 $|e_0| = 0.021380$
   - $k=1$: $m_1 = 1.75$, $f(1.75) = 1.609375 > 0 \implies [1.5, 1.75]$, 오차 $|e_1| = 0.228620$
   - $k=2$: $m_2 = 1.625$, $f(1.625) = 0.666016 > 0 \implies [1.5, 1.625]$, 오차 $|e_2| = 0.103620$
   - $k=3$: $m_3 = 1.5625$, $f(1.5625) = 0.252197 > 0 \implies [1.5, 1.5625]$, 오차 $|e_3| = 0.041120$
   - $k=4$: $m_4 = 1.53125$, $f(1.53125) = 0.059113 > 0 \implies [1.5, 1.53125]$, 오차 $|e_4| = 0.009870$
   - (참고: 4번 반복 후에도 오차가 $10^{-2}$ 수준입니다.)

2. **할선법** ($x_0 = 1.0$, $x_1 = 2.0$):
   - $k=2$: $x_2 = 2 - 4 \cdot \frac{2 - 1}{4 - (-2)} = 1.33333333$, $f(x_2) = -0.962963$, 오차 $|e_2| = 1.880 \times 10^{-1}$
   - $k=3$: $x_3 = 1.46268657$, $f(x_3) = -0.333339$, 오차 $|e_3| = 5.869 \times 10^{-2}$
   - $k=4$: $x_4 = 1.53116943$, $f(x_4) = 5.863 \times 10^{-2}$, 오차 $|e_4| = 9.790 \times 10^{-3}$
   - $k=5$: $x_5 = 1.52092642$, $f(x_5) = -2.693 \times 10^{-3}$, 오차 $|e_5| = 4.533 \times 10^{-4}$
   - $k=6$: $x_6 = 1.52137632$, $f(x_6) = -2.015 \times 10^{-5}$, 오차 $|e_6| = 3.390 \times 10^{-6}$

3. **뉴턴-랩슨 법** ($x_0 = 1.5$, 즉 $[1, 2]$ 의 중점에서 출발):
   - $k=0$: $x_0 = 1.500000000000$, $f(x_0) = -0.125$, $f'(x_0) = 5.75$, 오차 $e_0 = -2.137971 \times 10^{-2}$
   - $k=1$: $x_1 = 1.5 - \frac{-0.125}{5.75} = 1.521739130435$, 오차 $e_1 = 3.594236 \times 10^{-4}$
     - 이론 예측: $C e_0^2 \approx 0.7679 \times (0.02138)^2 \approx 3.510 \times 10^{-4}$ (거의 정확히 일치!)
   - $k=2$: $x_2 = 1.521379805965$, 오차 $e_2 = 9.916022 \times 10^{-8}$
     - 이론 예측: $C e_1^2 \approx 0.7679 \times (3.594 \times 10^{-4})^2 \approx 9.920 \times 10^{-8}$
   - $k=3$: $x_3 = 1.521379706805$, $|f(x_3)| = 4.53 \times 10^{-14}$, 오차 $e_3 = 7.55 \times 10^{-15}$
   - 단 **3번의 반복**으로 `binary64` 기계 정밀도에 도달합니다. 오차 지수가 $-2 \to -4 \to -8 \to -15$ 로 매 단계 두 배씩 뛰어오르는 전형적인 2차 수렴을 확인할 수 있습니다.

<figure markdown>
![이분법, 할선법, 뉴턴법의 반복별 오차](images/06-convergence-orders.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 이분법, 할선법, 뉴턴법의 수렴 차수 비교</span>

$f(x) = x^3 - x - 2$ 의 근을 세 방법으로 구한 오차입니다. 이분법의 오차 상계는 $2^{-(k+1)}$ 로 줄어들어 로그 눈금에서 직선입니다. 할선법과 뉴턴법은 곡선이 아래로 휘며 더 빨리 떨어집니다. 뉴턴법의 오차는 $2.14 \times 10^{-2}$, $3.59 \times 10^{-4}$, $9.92 \times 10^{-8}$, $7.55 \times 10^{-15}$ 로 단계마다 유효 자릿수가 약 2배가 됩니다.
</figcaption>
</figure>

---

## 5. 다차원 뉴턴법 (Multidimensional Newton's Method)

이제 1변수 방정식을 넘어 $n$ 개의 미지수 $\mathbf{x} = (x_1, \dots, x_n)^\top \in \mathbb{R}^n$ 에 대한 $n$ 개의 비선형 연립방정식 $\mathbf{F}(\mathbf{x}) = \mathbf{0}$ 으로 확장해 봅시다.

$$
\mathbf{F}(\mathbf{x}) =
\begin{bmatrix}
F_1(x_1, \dots, x_n) \\
\vdots \\
F_n(x_1, \dots, x_n)
\end{bmatrix}
= \mathbf{0}
$$

### 야코비안 선형화와 LU 분해 결합

1차원의 도함수 $f'(x_k)$ 역할을 다차원에서는 **야코비안 행렬(Jacobian matrix)** $J_{\mathbf{F}}(\mathbf{x}) \in \mathbb{R}^{n \times n}$ 이 맡습니다([행렬 미적분 개요](../matrix-calculus/index.md)).

$$
\big(J_{\mathbf{F}}(\mathbf{x})\big)_{ij} = \frac{\partial F_i}{\partial x_j}(\mathbf{x})
$$

현재 점 $\mathbf{x}_k$ 에서 이동할 보정 벡터를 $\Delta \mathbf{x}_k = \mathbf{x}_{k+1} - \mathbf{x}_k$ 라 하면, $\mathbf{F}(\mathbf{x}_k + \Delta \mathbf{x}_k)$ 의 1차 다변수 테일러 근사는 다음과 같습니다.

$$
\mathbf{F}(\mathbf{x}_k + \Delta \mathbf{x}_k) \approx \mathbf{F}(\mathbf{x}_k) + J_{\mathbf{F}}(\mathbf{x}_k)\,\Delta \mathbf{x}_k = \mathbf{0}
$$

따라서 다차원 뉴턴법의 매 단계는 두 과정으로 나뉩니다.

1. **선형 연립방정식 풀이**: 야코비안 행렬의 역행렬을 직접 구하지 않고, [4장](04-linear-systems-lu-qr.md)의 부분 피벗팅 LU 분해로 다음 선형 시스템을 풉니다.

$$
J_{\mathbf{F}}(\mathbf{x}_k)\,\Delta \mathbf{x}_k = -\mathbf{F}(\mathbf{x}_k)
$$

2. **상태 갱신 (필요 시 감쇠 보폭 적용)**:

$$
\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \Delta \mathbf{x}_k \qquad (\text{기본 } \alpha_k = 1, \text{ 선탐색 시 } 0 < \alpha_k \le 1)
$$

!!! danger "역행렬 $J_{\mathbf{F}}(\mathbf{x}_k)^{-1}$ 을 직접 계산하지 마십시오"
    수식으로는 $\Delta \mathbf{x}_k = -J_{\mathbf{F}}(\mathbf{x}_k)^{-1}\mathbf{F}(\mathbf{x}_k)$ 로 적지만, 실제 코드에서 역행렬을 구해 곱하면 LU 분해 후 전방·후방 대입을 푸는 것보다 부동소수점 연산량이 약 3배 늘고 수치 오차도 커집니다([4장](04-linear-systems-lu-qr.md)). 또한 $J_{\mathbf{F}}(\mathbf{x}_k)$ 의 조건수 $\kappa(J_{\mathbf{F}})$ 가 너무 크면 $\Delta \mathbf{x}_k$ 방향이 왜곡되므로, 감쇠(damping) 또는 레벤버그-마쿼트(Levenberg-Marquardt) 정규화 $(J^\top J + \lambda I)$ 를 병행합니다.

??? note "수식 배경과 전개: 다차원 뉴턴법의 2차 수렴과 최적화(헤시안)로의 연결"
    다차원에서도 1차원과 동일한 논리로 2차 수렴이 성립합니다.

    1. **다차원 오차 전개**: $\mathbf{F}(\mathbf{r}) = \mathbf{0}$ 이고 $J_{\mathbf{F}}(\mathbf{r})$ 이 가역이며 야코비안이 립시츠 연속($\|J_{\mathbf{F}}(\mathbf{x}) - J_{\mathbf{F}}(\mathbf{y})\| \le L \|\mathbf{x} - \mathbf{y}\|$)이라 합시다. 오차 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{r}$ 에 대해 미적분학의 기본정리를 쓰면 다음과 같습니다.

    $$
    \mathbf{F}(\mathbf{x}_k) - \mathbf{F}(\mathbf{r}) - J_{\mathbf{F}}(\mathbf{x}_k)\mathbf{e}_k = \int_0^1 \left[J_{\mathbf{F}}(\mathbf{r} + t\mathbf{e}_k) - J_{\mathbf{F}}(\mathbf{x}_k)\right] \mathbf{e}_k \, dt
    $$

    양변에 뉴턴 스텝 $\mathbf{e}_{k+1} = \mathbf{e}_k - J_{\mathbf{F}}(\mathbf{x}_k)^{-1}\mathbf{F}(\mathbf{x}_k)$ 을 적용하고 노름을 취하면, $\|J_{\mathbf{F}}(\mathbf{x}_k)^{-1}\| \le \beta$ 인 근방에서 다음 부등식을 얻습니다.

    $$
    \|\mathbf{e}_{k+1}\| \le \beta \int_0^1 L(1 - t)\|\mathbf{e}_k\|^2 \, dt = \frac{\beta L}{2} \|\mathbf{e}_k\|^2
    $$

    따라서 초기값이 충분히 가까우면 다차원 뉴턴법 역시 **노름 기준으로 2차 수렴**합니다.

    2. **비제약 최적화 $\min_{\boldsymbol{\theta}} L(\boldsymbol{\theta})$ 와의 관계**: 미분 가능한 손실 함수 $L: \mathbb{R}^n \to \mathbb{R}$ 의 정류점 조건은 $\mathbf{F}(\boldsymbol{\theta}) = \nabla L(\boldsymbol{\theta}) = \mathbf{0}$ 입니다. 이때 기울기 벡터 $\nabla L$ 의 야코비안이 바로 $L$ 의 **헤시안 행렬(Hessian)** $H_L(\boldsymbol{\theta}) = \nabla^2 L(\boldsymbol{\theta})$ 입니다.

    $$
    H_L(\boldsymbol{\theta}_k)\,\Delta \boldsymbol{\theta}_k = -\nabla L(\boldsymbol{\theta}_k)
    $$

    - 1차 경사하강법 $\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k - \eta \nabla L(\boldsymbol{\theta}_k)$ 은 $H_L$ 을 스칼라 $\frac{1}{\eta} I$ 로 단순화한 것과 같아, 조건수가 나쁜 골짜기([3장](03-condition-number.md))에서 진동하며 선형 수렴합니다.
    - 반면 뉴턴법은 $H_L(\boldsymbol{\theta}_k)^{-1}$ 로 곡률을 보정하여 모든 방향의 조건수를 $1$ 로 만든 뒤 한 번에 최솟점으로 향합니다. 다만 파라미터 수가 $n = 10^9$ 인 딥러닝에서는 $H_L \in \mathbb{R}^{n \times n}$ 저장($O(n^2)$)과 분해($O(n^3)$)가 불가능하므로, **준뉴턴법(BFGS/L-BFGS)** 으로 역헤시안을 저랭크 근사하거나 **가우스-뉴턴 / 대각 스케일링(Adam 등)** 으로 대체합니다.

### 수치 예제 2: 2차원 비선형 연립방정식의 뉴턴법 풀이

다음 2차원 비선형 연립방정식을 풀어 봅시다(참 해는 $\mathbf{x}^* = (2, 1)^\top$).

$$
\mathbf{F}(x, y) =
\begin{bmatrix}
x^2 + y^2 - 5 \\
xy - 2
\end{bmatrix}
= \mathbf{0}
$$

야코비안 행렬은 다음과 같습니다.

$$
J_{\mathbf{F}}(x, y) =
\begin{bmatrix}
2x & 2y \\
y & x
\end{bmatrix}
$$

초기값 $\mathbf{x}_0 = (2.5, 0.8)^\top$ (초기 오차 $\|\mathbf{e}_0\|_2 = \sqrt{0.5^2 + (-0.2)^2} \approx 0.538516$) 에서 시작해 봅시다.

1. **$k=0$ 단계**:
   - 함수값: $\mathbf{F}(2.5, 0.8) = \begin{bmatrix} 6.25 + 0.64 - 5 \\ 2.0 - 2 \end{bmatrix} = \begin{bmatrix} 1.89 \\ 0.00 \end{bmatrix}$
   - 야코비안: $J_{\mathbf{F}}(2.5, 0.8) = \begin{bmatrix} 5.0 & 1.6 \\ 0.8 & 2.5 \end{bmatrix}$, 행렬식 $\det = 5.0 \times 2.5 - 1.6 \times 0.8 = 11.22$
   - 선형 시스템 풀이 $J_{\mathbf{F}} \Delta \mathbf{x}_0 = -\mathbf{F}$:

$$
\begin{bmatrix} 5.0 & 1.6 \\ 0.8 & 2.5 \end{bmatrix}
\begin{bmatrix} \Delta x_0 \\ \Delta y_0 \end{bmatrix}
= \begin{bmatrix} -1.89 \\ 0.00 \end{bmatrix}
\quad \Longrightarrow \quad
\Delta \mathbf{x}_0 = \begin{bmatrix} -0.421123 \\ +0.134759 \end{bmatrix}
$$

   - 갱신: $\mathbf{x}_1 = (2.078877, 0.934759)^\top$, 오차 $\|\mathbf{e}_1\|_2 \approx 0.102362$

2. **$k=1$ ~ $k=4$ 단계 결과 요약**:

| 반복 $k$ | $(x_k, y_k)$ | 잔차 노름 $\|\mathbf{F}(\mathbf{x}_k)\|_2$ | 해 오차 $\|\mathbf{x}_k - \mathbf{x}^*\|_2$ |
| :---: | :--- | :--- | :--- |
| $0$ | $(2.50000000, \; 0.80000000)$ | $1.890 \times 10^{0}$ | $5.385 \times 10^{-1}$ |
| $1$ | $(2.07887701, \; 0.93475936)$ | $2.036 \times 10^{-1}$ | $1.024 \times 10^{-1}$ |
| $2$ | $(2.00455383, \; 0.99547702)$ | $1.026 \times 10^{-2}$ | $6.418 \times 10^{-3}$ |
| $3$ | $(2.00002041, \; 0.99997959)$ | $4.564 \times 10^{-5}$ | $2.887 \times 10^{-5}$ |
| $4$ | $(2.00000000, \; 1.00000000)$ | $9.316 \times 10^{-10}$ | $5.892 \times 10^{-10}$ |

해 오차가 $0.54 \to 0.10 \to 6.4 \times 10^{-3} \to 2.9 \times 10^{-5} \to 5.9 \times 10^{-10}$ 으로 줄어들며, 다차원에서도 매 단계 유효 자릿수가 약 2배씩 늘어나는 2차 수렴을 확인할 수 있습니다.

<figure markdown>
![2차원 뉴턴법의 선형화와 오차 감소](images/06-newton-2d.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 2차원 뉴턴법의 한 스텝과 오차 감소</span>

왼쪽은 두 곡선 $x^2 + y^2 = 5$ 와 $xy = 2$ 의 교점 $\mathbf{x}^* = (2, 1)$ 을 구하는 문제입니다. $\mathbf{x}_0 = (2.5, 0.8)$ 에서 두 식을 선형화한 직선(점선)의 교점이 $\mathbf{x}_1 = (2.079, 0.935)$ 입니다. 오른쪽은 해 오차와 잔차입니다. 오차가 $5.385 \times 10^{-1}$ 에서 4회 만에 $5.892 \times 10^{-10}$ 까지 줄어듭니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **2차 최적화(Newton, BFGS, Muon)의 뿌리**: 딥러닝에서 가장 널리 쓰이는 [최적화 알고리즘](../../ai/d2l/09-optimization.md)인 SGD와 [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 은 1차 기울기만 쓰는 선형 수렴 계열이지만, Adam의 2차 모멘트 분모 $\sqrt{\hat{v}_t}$ 나 [Muon](../../ai/llm-techniques/optimizer/03-muon.md) 의 직교화(Newton-Schulz 반복으로 행렬 제곱근 역행렬 $(G^\top G)^{-1/2}$ 를 근사!)는 본질적으로 **뉴턴법의 곡률 보정(preconditioning)** 을 저비용으로 모방한 것입니다. 특히 뉴턴-슐츠(Newton-Schulz) 반복 $X_{k+1} = \frac{1}{2} X_k (3I - X_k^\top X_k)$ 는 행렬 방정식 $X^\top X - I = 0$ 에 대한 다차원 뉴턴법의 특수한 형태입니다.
- **볼록 최적화의 내부점법(Interior-Point Method)**: [볼록 최적화 개요](../convex-optimization/index.md) 에서 선형·볼록 계획법을 푸는 로그 장벽법과 원-쌍대 내부점법(primal-dual IPM)의 핵심 엔진은 매 중심 경로(central path) 단계마다 KKT 조건이라는 비선형 연립방정식에 **다차원 뉴턴법**을 적용하는 것입니다.
- **딥 평형 모델(DEQ)과 암묵적 미분**: 무한 깊이의 신경망 계층 $z^* = f_\theta(z^*, x)$ 는 고정점 방정식 $F(z) = z - f_\theta(z, x) = 0$ 의 근을 브로이든(Broyden, 다차원 할선법)이나 뉴턴법으로 푼 뒤, 역전파 시 야코비안 선형 시스템 $(I - J_{f_\theta})^{-1}$ 을 한 번 풀어 기울기를 계산합니다.
- **강화학습의 벨만 고정점 반복**: [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md) 에서 가치 반복(value iteration)은 축소 사상(contraction mapping)을 이용한 선형 수렴 고정점 반복이며, 정책 반복(policy iteration)은 벨만 최적 방정식 $V^* = \mathcal{T}^* V^*$ 에 대한 **비평활 뉴턴법(semismooth Newton method)** 과 수학적으로 동치여서 훨씬 적은 반복으로 수렴합니다.

---

## 정리

| 방법 | 필요 정보 | 1단계 비용 | 수렴 차수 $p$ | 핵심 장단점 |
| :--- | :--- | :--- | :--- | :--- |
| **이분법 (Bisection)** | 함수값 부호 ($f(a)f(b)<0$) | $f$ 평가 1회 | $1$ (선형) | 반드시 수렴하지만 느림; 중점 식 `a + (b-a)/2` 권장 |
| **할선법 (Secant)** | 함수값만 ($x_k, x_{k-1}$) | $f$ 평가 1회 | $\approx 1.618$ (초선형) | 도함수 불필요, 평가당 효율 우수; 통분 식 상쇄 주의 |
| **뉴턴-랩슨 (1D)** | 함수값 + 도함수 ($f, f'$) | $f, f'$ 각 1회 | $2$ (단순근) | 자릿수 매번 2배 증가; $f' \approx 0$ 또는 나쁜 초기값에 취약 |
| **다차원 뉴턴법** | 벡터 $\mathbf{F}$ + 야코비안 $J_{\mathbf{F}}$ | $O(n^3)$ (LU 분해) | $2$ (노름 기준) | 역행렬 대신 $J_{\mathbf{F}}\Delta\mathbf{x} = -\mathbf{F}$ 풀이; 대규모엔 준뉴턴/Muon |

- 이전 장의 수치 선형대수(LU·QR 분해, 고윳값, SVD)는 [4. 선형 연립방정식: LU와 QR 분해](04-linear-systems-lu-qr.md) 및 [5. 고윳값, SVD와 반복 직교화](05-eigen-svd-iterative.md)에서 확인할 수 있습니다.
- 다음 장에서는 지금까지 배운 부동소수점 표현, 반올림 오차, 조건수와 수치 선형대수 원리를 총동원해 현대 LLM의 핵심 기술인 [7. 딥러닝과 LLM 양자화의 수치해석](07-quantization-numerical-ai.md)을 분석합니다.
- 책 전체 목차와 다른 수학 과목과의 연결은 [수치해석 개요](index.md), [행렬 미적분 개요](../matrix-calculus/index.md), [볼록 최적화 개요](../convex-optimization/index.md)에서 이어서 살펴볼 수 있습니다.
