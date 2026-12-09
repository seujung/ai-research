---
title: 7. 초다항 가속 알고리즘
tags:
  - cs
  - quantum-computing
  - qft
  - phase-estimation
  - shor-algorithm
  - hidden-subgroup
---

# 7. 초다항 가속 알고리즘

6장의 아다마르 변환 $H^{\otimes n}$ 은 위상 $(-1)^{x\cdot y}$ 에 담긴 정보를 꺼냈습니다. 이제 이 아이디어를 임의의 각도 위상 $e^{2\pi i \omega y}$ 로 일반화합니다.
그 도구가 **양자 푸리에 변환**(QFT, quantum Fourier transform)과 **양자 위상 추정**(QPE, quantum phase estimation)입니다.
이 장은 QFT 의 곱 분해와 오차 한계($\ge 4/\pi^2$)를 유도한 뒤, QPE 를 모듈러 곱셈 연산자 $U_a$ 에 적용해 **위수 찾기**(쇼어 소인수 분해 알고리즘)와 **이산 로그** 문제를 다항 시간에 푸는 과정을 전개합니다. 마지막으로 도이치, 사이먼, 쇼어를 모두 아우르는 **유한 아벨 숨은 부분군 문제**(Abelian HSP)를 정리합니다.

!!! info "원문과 자료"
    - 원문: Kaye, Laflamme, Mosca, *An Introduction to Quantum Computing* (2007), 7장 Algorithms with Superpolynomial Speed-up (7.1~7.6절), 부록 A.2 및 A.4
    - 이 교재의 관련 장: [6. 기초 양자 알고리즘](06-intro-algorithms.md), [8. 진폭 증폭 알고리즘](08-amplitude-amplification.md)
    - 함께 읽기: [알고리즘 30장 다항식과 FFT](../algorithms/30-fft.md), [알고리즘 31장 정수론 알고리즘](../algorithms/31-number-theory.md)
    - 이 장의 수식과 수치는 NumPy로 다시 계산해서 검증했습니다.

## 1. 양자 푸리에 변환과 위상 추정 (7.1절)

### 위상 추정 문제와 곱 상태 항등식

$\omega \in [0, 1)$ 이진 소수 전개를 $\omega = 0.x_1 x_2 x_3 \dots = x_1 2^{-1} + x_2 2^{-2} + \dots$ 로 씁니다. 그러면 $2^k \omega$ 의 정수 부분은 $e^{2\pi i (\text{정수})} = 1$ 로 사라지므로 다음이 성립합니다.

$$
e^{2\pi i (2^k \omega)} = e^{2\pi i (0.x_{k+1} x_{k+2}\dots)}
$$

이제 $n$ 큐비트 상태 $\lvert \psi_\omega \rangle = \frac{1}{\sqrt{2^n}}\sum_{y=0}^{2^n-1} e^{2\pi i \omega y}\lvert y \rangle$ 에서 $\omega$ 를 추정하는 문제를 생각합니다.
정수 $y \in \{0, \dots, 2^n - 1\}$ 을 이진법 $y = y_1 2^{n-1} + y_2 2^{n-2} + \dots + y_n 2^0$ ($y_k \in \{0,1\}$)로 쓰면, $\lvert \psi_\omega \rangle$ 가 $n$ 개 1큐비트 상태의 **곱 상태**(얽힘 없는 텐서 곱)로 완전히 인수분해됩니다(Exercise 7.1.2).

$$
\begin{aligned}
\frac{1}{\sqrt{2^n}}\sum_{y=0}^{2^n-1} e^{2\pi i \omega y}\lvert y \rangle
&= \frac{1}{\sqrt{2^n}} \sum_{y_1,\dots,y_n \in \{0,1\}} \prod_{k=1}^n e^{2\pi i \omega 2^{n-k} y_k} \lvert y_1 \dots y_n \rangle \\
&= \bigotimes_{k=1}^n \frac{\lvert 0 \rangle + e^{2\pi i (2^{n-k}\omega)}\lvert 1 \rangle}{\sqrt{2}} \\
&= \frac{\lvert 0 \rangle + e^{2\pi i (0.x_n x_{n+1}\dots)}\lvert 1 \rangle}{\sqrt{2}}
\otimes \frac{\lvert 0 \rangle + e^{2\pi i (0.x_{n-1} x_n \dots)}\lvert 1 \rangle}{\sqrt{2}}
\otimes \cdots \otimes \frac{\lvert 0 \rangle + e^{2\pi i (0.x_1 x_2 \dots)}\lvert 1 \rangle}{\sqrt{2}}
\end{aligned}
$$

??? note "수식 배경과 전개: $n = 2$ 로 따라가는 곱 상태 인수분해"
    **기호와 배경**: 위 전개의 첫 줄에서 둘째 줄로 넘어가는 단계는 "곱의 합"을 "합의 곱"으로 바꾸는 인수분해입니다. $n = 2$ 에서 네 항을 모두 써서 확인합니다.

    - $y = 2y_1 + y_2$: 두 비트 정수의 이진 전개입니다. $y_1$ 이 윗자리입니다.
    - $e^{a + b} = e^a e^b$: 지수의 합은 곱으로 갈라집니다.

    **단계별 전개**:

    1. 위상 인자에 이진 전개를 넣으면 비트마다 인자 하나씩으로 갈라집니다.

    $$
    e^{2\pi i \omega y} = e^{2\pi i \omega (2y_1 + y_2)} = e^{2\pi i (2\omega) y_1} \cdot e^{2\pi i \omega y_2}
    $$

    2. 두 큐비트의 곱 상태를 전개합니다. 첫째 큐비트가 $y_1$, 둘째 큐비트가 $y_2$ 를 담당합니다.

    $$
    \left(\lvert 0 \rangle + e^{2\pi i (2\omega)}\lvert 1 \rangle\right) \otimes \left(\lvert 0 \rangle + e^{2\pi i \omega}\lvert 1 \rangle\right)
    = \lvert 00 \rangle + e^{2\pi i \omega}\lvert 01 \rangle + e^{2\pi i (2\omega)}\lvert 10 \rangle + e^{2\pi i (3\omega)}\lvert 11 \rangle
    $$

    3. $\lvert 00 \rangle, \lvert 01 \rangle, \lvert 10 \rangle, \lvert 11 \rangle$ 은 $y = 0, 1, 2, 3$ 입니다. 각 항의 위상이 $e^{2\pi i \omega y}$ 와 같습니다. 양변에 $\frac{1}{\sqrt{2}} \cdot \frac{1}{\sqrt{2}} = \frac{1}{\sqrt{2^2}}$ 을 곱하면 본문 식이 됩니다.

    $$
    \frac{1}{\sqrt{2^2}}\sum_{y=0}^{3} e^{2\pi i \omega y}\lvert y \rangle
    = \frac{\lvert 0 \rangle + e^{2\pi i (2\omega)}\lvert 1 \rangle}{\sqrt{2}} \otimes \frac{\lvert 0 \rangle + e^{2\pi i \omega}\lvert 1 \rangle}{\sqrt{2}}
    $$

    4. $\omega = 0.x_1 x_2 = \frac{x_1}{2} + \frac{x_2}{4}$ 이면 $2\omega = x_1 + \frac{x_2}{2}$ 입니다. 정수 $x_1$ 은 $e^{2\pi i x_1} = 1$ 로 사라집니다.

    $$
    e^{2\pi i (2\omega)} = e^{2\pi i x_1}\, e^{2\pi i (x_2/2)} = e^{2\pi i (0.x_2)}
    $$

    5. $x = 3$ ($x_1 x_2 = 11$, $\omega = \frac{3}{4}$)이면 첫째 큐비트의 위상은 $e^{2\pi i (1/2)} = -1$ 이고 둘째 큐비트의 위상은 $e^{2\pi i (3/4)} = -i$ 입니다.

    **직관**: 각 큐비트는 $\omega$ 의 이진 소수 자리를 한 칸씩 밀어 읽은 값을 위상으로 가집니다. 얽힘이 없으므로 큐비트마다 따로 회로를 짤 수 있습니다.

    - **관련 기초 문서**: [1. 복소수, 오일러 공식과 회전 행렬](../../math/fourier-analysis/01-complex-rotation.md), [6. 이산 푸리에 변환(DFT)과 FFT](../../math/fourier-analysis/06-dft-fft.md)

이 곱 분해가 QFT 와 QPE 회로의 출발점입니다.

### QFT 정의와 $O(n^2)$ 게이트 회로

$\omega = x / 2^n = 0.x_1 x_2 \dots x_n$ 일 때 위 곱 상태는 정확히 정수 $x$ 의 **양자 푸리에 변환**(QFT)입니다.

$$
\mathrm{QFT}_{2^n}\lvert x \rangle = \frac{1}{\sqrt{2^n}}\sum_{y=0}^{2^n-1} e^{2\pi i \frac{x}{2^n}y}\lvert y \rangle
= \frac{\lvert 0 \rangle + e^{2\pi i (0.x_n)}\lvert 1 \rangle}{\sqrt{2}} \otimes \cdots \otimes \frac{\lvert 0 \rangle + e^{2\pi i (0.x_1\dots x_n)}\lvert 1 \rangle}{\sqrt{2}}
$$

이를 회로로 구현하기 위해 1큐비트 위상 회전 게이트 $R_k = \begin{pmatrix} 1 & 0 \\ 0 & e^{2\pi i / 2^k} \end{pmatrix}$ 를 씁니다.
$\lvert x_1 x_2 x_3 \rangle$ 에 대해 첫째 선에는 $H$ (위상 $0.x_1$ 생성), 이어서 $x_2$ 제어 $R_2$ ($+0.0x_2$), $x_3$ 제어 $R_3$ ($+0.00x_3$)을 걸면 $\frac{\lvert 0 \rangle + e^{2\pi i (0.x_1 x_2 x_3)}\lvert 1 \rangle}{\sqrt{2}}$ 가 만들어집니다. 둘째·셋째 선에도 같은 방식으로 걸고 출력 순서를 뒤집으면 $\mathrm{QFT}_{2^n}$ 이 완성됩니다. 총 게이트 수는 $n + \frac{n(n-1)}{2} = O(n^2)$ 개입니다.

<figure markdown>
![3큐비트 양자 푸리에 변환 회로](images/07-qft-circuit.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 3큐비트 $\mathrm{QFT}_{2^3}$ 양자 회로</span>

아다마르 게이트 $H$ 와 제어 위상 게이트 $R_k$ 를 계단식으로 배치해 각 큐비트의 위상에 이진 소수 $0.x_j \dots x_n$ 을 쌓습니다. $n$ 큐비트 전체에 총 $O(n^2)$ 개 게이트가 듭니다.
</figcaption>
</figure>

이 회로를 거꾸로 돌린 **역 양자 푸리에 변환** $\mathrm{QFT}_{2^n}^{-1}$ ($e^{-2\pi i x y / 2^n}$)을 $\lvert \psi_\omega \rangle$ 에 걸면, $\omega = x/2^n$ 일 때 정확히 $\lvert x \rangle$ 가 복원됩니다.

> **참고**: 고전 고속 푸리에 변환(FFT, [알고리즘 30장](../algorithms/30-fft.md))은 크기 $N=2^n$ 벡터를 $O(N \log N) = O(n 2^n)$ 연산에 변환합니다. 양자 QFT 는 $O(n^2)$ 게이트만 씁니다. 다만 출력이 진폭으로 들어가 있으므로 한 번의 측정으로 모든 푸리에 계수를 다 읽을 수는 없고, 주기나 위상처럼 특정 성질을 추출할 때만 사용합니다.

### 임의의 위상 $\omega$ 에 대한 오차 분석 (7.1.1절)

$\omega$ 가 $x/2^n$ 꼴이 아닌 임의의 실수일 때 $\mathrm{QFT}_{2^n}^{-1}\lvert \psi_\omega \rangle$ 를 측정해 정수 $y$ 를 얻을 확률을 유도합니다.
$\mathrm{QFT}_{2^n}^{-1}$ 후 $\lvert y \rangle$ 의 진폭은 등비수열의 합입니다.

$$
\alpha_y(\omega) = \frac{1}{2^n}\sum_{k=0}^{2^n-1} e^{2\pi i k (\omega - y/2^n)}
= \frac{1}{2^n} \cdot \frac{1 - e^{2\pi i (2^n\omega - y)}}{1 - e^{2\pi i (\omega - y/2^n)}}
$$

$\lvert 1 - e^{2i\theta} \rvert = \lvert e^{-i\theta} - e^{i\theta} \rvert = 2\lvert \sin\theta \rvert$ 를 분자·분모에 모두 적용해 절댓값 제곱을 구합니다(**Lemma 7.1.2**).

$$
p(y) = \lvert \alpha_y(\omega) \rvert^2 = \frac{1}{2^{2n}} \cdot \frac{\sin^2(\pi(2^n\omega - y))}{\sin^2(\pi(\omega - y/2^n))}
$$

??? note "수식 배경과 전개: 진폭 $\alpha_y(\omega)$ 의 등비수열 합과 절댓값 계산"
    **기호와 배경**: 역 QFT 뒤의 진폭은 크기가 $1$ 인 복소수 $M = 2^n$ 개의 평균입니다. 이 복소수들이 등비수열을 이루므로 합 공식을 씁니다.

    - $q = e^{2\pi i (\omega - y/M)}$: 등비수열의 공비입니다. $\lvert q \rvert = 1$ 입니다.
    - $\sum_{k=0}^{M-1} q^k = \frac{1 - q^M}{1 - q}$ ($q \neq 1$): 유한 등비수열의 합 공식입니다.

    **단계별 전개**:

    1. 역 QFT 는 $\lvert k \rangle$ 를 $\frac{1}{\sqrt{M}}\sum_y e^{-2\pi i k y/M}\lvert y \rangle$ 로 보냅니다. $\lvert \psi_\omega \rangle$ 의 계수 $\frac{1}{\sqrt{M}} e^{2\pi i \omega k}$ 와 곱해 $\lvert y \rangle$ 의 진폭을 모읍니다.

    $$
    \alpha_y(\omega) = \sum_{k=0}^{M-1} \frac{e^{2\pi i \omega k}}{\sqrt{M}} \cdot \frac{e^{-2\pi i k y/M}}{\sqrt{M}} = \frac{1}{M}\sum_{k=0}^{M-1} q^k
    $$

    2. 합 공식을 적용합니다. $q^M = e^{2\pi i (M\omega - y)}$ 입니다.

    $$
    \alpha_y(\omega) = \frac{1}{M} \cdot \frac{1 - e^{2\pi i (M\omega - y)}}{1 - e^{2\pi i (\omega - y/M)}}
    $$

    3. 분자와 분모는 모두 $1 - e^{2i\theta}$ 꼴입니다. $e^{i\theta}$ 를 묶어 내고 $e^{i\theta} - e^{-i\theta} = 2i\sin\theta$ 를 씁니다.

    $$
    1 - e^{2i\theta} = e^{i\theta}\left(e^{-i\theta} - e^{i\theta}\right) = -2i\,e^{i\theta}\sin\theta
    $$

    4. $\lvert -2i \rvert = 2$ 이고 $\lvert e^{i\theta} \rvert = 1$ 이므로 절댓값은 $2\lvert \sin\theta \rvert$ 입니다. 분자에는 $\theta = \pi(M\omega - y)$, 분모에는 $\theta = \pi(\omega - y/M)$ 를 넣습니다.

    $$
    \lvert \alpha_y(\omega) \rvert = \frac{1}{M} \cdot \frac{2\lvert \sin(\pi(M\omega - y)) \rvert}{2\lvert \sin(\pi(\omega - y/M)) \rvert}
    $$

    5. 수치로 확인합니다. $M = 16$, $M\omega = 5.3$, $y = 5$ 이면 다음과 같습니다. 아래 그림의 값과 같습니다.

    $$
    p(5) = \frac{\sin^2(0.3\pi)}{16^2 \sin^2(0.3\pi/16)} \approx \frac{0.6545}{256 \times 0.003466} \approx 0.7377
    $$

    6. $\omega = x/M$ 이고 $y = x$ 이면 $q = 1$ 이어서 합 공식을 쓸 수 없습니다. 이때는 $M$ 개 항이 모두 $1$ 이므로 $\alpha_x = \frac{M}{M} = 1$ 입니다.

    **직관**: 단위원 위의 점 $M$ 개를 더할 때 모두 같은 방향이면 합이 $M$ 이 됩니다. 조금씩 돌아가면 합이 줄고, 한 바퀴를 고르게 돌면 $0$ 이 됩니다.

    - **관련 기초 문서**: [6. 이산 푸리에 변환(DFT)과 FFT](../../math/fourier-analysis/06-dft-fft.md), [1. 복소수, 오일러 공식과 회전 행렬](../../math/fourier-analysis/01-complex-rotation.md), [2. 수열의 극한과 급수 수렴](../../math/real-analysis/02-sequences-series.md)

$\omega$ 에 가장 가까운 격자점 $\hat{x}/2^n$ 을 잡으면 원주상 거리 $\lvert \omega - \hat{x}/2^n \rvert \le \frac{1}{2^{n+1}}$ 이므로 $\theta = \pi(\omega - \hat{x}/2^n)$ 는 $\lvert \theta \rvert \le \frac{\pi}{2^{n+1}}$ 를 만족합니다.
$\lvert \phi \rvert \le \pi/2$ 일 때 오목성으로 $\lvert \sin\phi \rvert \ge \frac{2}{\pi}\lvert \phi \rvert$ 이고, 모든 실수에서 $\lvert \sin\theta \rvert \le \lvert \theta \rvert$ 이므로 **Lemma 7.1.3** 이 성립합니다 ($M = 2^n$).

$$
p(\hat{x}) = \frac{1}{M^2}\frac{\sin^2(M\theta)}{\sin^2(\theta)}
\ge \frac{1}{M^2}\frac{\left(\frac{2}{\pi}M\lvert\theta\rvert\right)^2}{\lvert\theta\rvert^2}
= \frac{4}{\pi^2} \approx 0.4053
$$

??? note "수식 배경과 전개: 하한 $4/\pi^2$ 를 만드는 두 사인 부등식"
    **기호와 배경**: 분수의 하한을 얻으려면 분자는 작게, 분모는 크게 잡습니다. 분자와 분모에 서로 다른 사인 부등식을 씁니다.

    - $\lvert \sin\phi \rvert \ge \frac{2}{\pi}\lvert \phi \rvert$ ($\lvert \phi \rvert \le \frac{\pi}{2}$): 사인 곡선은 $0$ 과 $\frac{\pi}{2}$ 사이에서 오목합니다. 그래서 두 끝점 $(0, 0)$ 과 $(\frac{\pi}{2}, 1)$ 을 잇는 직선보다 위에 있습니다.
    - $\lvert \sin\theta \rvert \le \lvert \theta \rvert$: 사인 곡선은 원점에서의 접선 $y = \theta$ 보다 위로 올라가지 않습니다.

    **단계별 전개**:

    1. 분자의 각도 $M\theta$ 가 첫째 부등식의 범위 안에 있는지 확인합니다. $\lvert \theta \rvert \le \frac{\pi}{2M}$ 이므로 성립합니다.

    $$
    \lvert M\theta \rvert \le M \cdot \frac{\pi}{2M} = \frac{\pi}{2}
    $$

    2. 분자에 첫째 부등식을 씁니다.

    $$
    \sin^2(M\theta) \ge \left(\frac{2}{\pi} M \lvert \theta \rvert\right)^2 = \frac{4M^2\theta^2}{\pi^2}
    $$

    3. 분모에 둘째 부등식을 씁니다. 분모가 커지면 분수는 작아집니다.

    $$
    \sin^2\theta \le \theta^2 \implies \frac{1}{\sin^2\theta} \ge \frac{1}{\theta^2}
    $$

    4. 두 결과를 곱하면 $M^2$ 과 $\theta^2$ 이 약분됩니다.

    $$
    p(\hat{x}) \ge \frac{1}{M^2} \cdot \frac{4M^2\theta^2}{\pi^2} \cdot \frac{1}{\theta^2} = \frac{4}{\pi^2}
    $$

    5. 가장 불리한 경우는 $\omega$ 가 두 격자점의 한가운데에 있을 때입니다. 이때 $\theta = \frac{\pi}{2M}$ 이고 $\sin^2(M\theta) = 1$ 입니다.

    $$
    p(\hat{x}) = \frac{1}{M^2\sin^2\left(\frac{\pi}{2M}\right)}: \qquad M = 4 \to 0.4268, \quad M = 16 \to 0.4066, \quad M = 256 \to 0.4053
    $$

    **직관**: $M$ 이 커질수록 가장 불리한 경우의 확률이 $\frac{4}{\pi^2} \approx 0.4053$ 에 다가갑니다. 큐비트를 늘려도 이 하한은 내려가지 않습니다.

    - **관련 기초 문서**: [3. 볼록 함수](../../math/convex-optimization/03-convex-functions.md), [6. 이산 푸리에 변환(DFT)과 FFT](../../math/fourier-analysis/06-dft-fft.md)

즉, 가장 가까운 격자점 $\hat{x}$ 하나만 나올 확률이 최소 $4/\pi^2$ ($\approx 40.5\%$)이고, $\omega$ 양옆의 두 점 합계 확률은 최소 $8/\pi^2$ ($\approx 81.1\%$)입니다(**Theorem 7.1.5**).
정밀도 $r$ 비트 ($\lvert \tilde{\omega} - \omega \rvert \le 2^{-r}$)와 실패 확률 $2^{-m}$ 이하를 동시에 보장하려면 여분 큐비트를 붙여 총 $n = r + m + 1$ 큐비트를 쓰면 됩니다.

<figure markdown>
![비정수 위상에 대한 QPE 측정 확률 분포](images/07-qpe-error-dist.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> $n=4$ 큐비트 QPE에서 $2^4\omega = 5.3$ 일 때의 측정 확률 분포</span>

가장 가까운 정수 $x=5$ 가 나올 확률은 $0.7377 > 4/\pi^2 \approx 0.405$ 이고, 양옆 두 빈($x=5, 6$)에 모이는 확률 합은 $0.8739 > 8/\pi^2 \approx 0.811$ 입니다.
</figcaption>
</figure>

### 주기 상태와 연분수 · 확장 유클리드 알고리즘 (7.1.2~7.1.3절, 부록 A.4)

주기 $r$, 시작 위치 $b \in \{0, \dots, r-1\}$ 인 **주기 상태** $\lvert \phi_{r,b} \rangle = \frac{1}{\sqrt{m_b}}\sum_{z: 0 \le zr+b < 2^n}\lvert zr + b \rangle$ 에 $\mathrm{QFT}_{2^n}^{-1}$ 을 적용하고 측정하면, 확률 $\ge \frac{4}{\pi^2}$ 로 $\lvert \frac{x}{2^n} - \frac{k}{r} \rvert \le \frac{1}{2^{n+1}}$ 인 $x$ ($k \in \{0,\dots,r-1\}$ 무작위)가 나옵니다(**Theorem 7.1.6**).
$2^n \ge 2r^2$ 이 되게 $n$ 을 고르면 오차가 $\frac{1}{2r^2}$ 이하가 됩니다. 이때 고전 알고리즘인 **연분수 전개**(continued fractions, **Theorem 7.1.7**)를 $x/2^n$ 에 적용하면 $O(n)$ 단계 안에 수렴분수(convergent) 목록에 정확한 기약분수 $c/r'$ ($= k/r$) 이 유일하게 나타납니다.

한 번 뽑은 $k$ 가 $r$ 과 공약수를 가지면 기약분수 분모 $r_1$ 은 $r$ 의 약수가 됩니다. 두 번 독립 실행해 얻은 두 분모 $r_1, r_2$ 의 최소공배수 $\mathrm{LCM}(r_1, r_2) = \frac{r_1 r_2}{\mathrm{GCD}(r_1, r_2)}$ 를 **확장 유클리드 알고리즘**(EEA, **Corollary 7.1.11**)으로 구하면, $\gcd(r/r_1, r/r_2) = 1$ 이 되어 정확한 $r$ 을 얻을 확률이 $\prod_{p \mid r}(1 - 1/p^2) > \frac{1}{\zeta(2)} = \frac{6}{\pi^2} \approx 0.608$ 입니다(**Theorem 7.1.12**, 부록 A.4).

## 2. 고유값 추정 (7.2절)

단일 고유상태 $\lvert \psi \rangle$ 와 고유값 $e^{2\pi i \omega}$ 를 갖는 유니터리 연산자 $U$ ($U\lvert \psi \rangle = e^{2\pi i \omega}\lvert \psi \rangle$)가 주어졌을 때, **고유값 추정** 알고리즘은 1절의 위상 상태 $\lvert \psi_\omega \rangle$ 를 회로로 직접 만들어 냅니다.

제어 큐비트를 $\lvert + \rangle$ 에 두고 $c\text{-}U^{2^j}$ 를 걸면 위상 킥백이 일어납니다.

$$
c\text{-}U^{2^j} \left(\frac{\lvert 0 \rangle + \lvert 1 \rangle}{\sqrt{2}} \lvert \psi \rangle\right)
= \frac{\lvert 0 \rangle + e^{2\pi i (2^j \omega)}\lvert 1 \rangle}{\sqrt{2}} \lvert \psi \rangle
$$

따라서 $j = n-1, \dots, 0$ 에 대해 제어-$U^{2^j}$ 를 순서대로 걸면 첫째 레지스터가 정확히 $\lvert \psi_\omega \rangle = \frac{1}{\sqrt{2^n}}\sum_{x=0}^{2^n-1} e^{2\pi i \omega x}\lvert x \rangle$ 가 됩니다(전체 작용은 $c\text{-}U^x \lvert x \rangle\lvert \psi \rangle = \lvert x \rangle U^x\lvert \psi \rangle$). 여기에 $\mathrm{QFT}_{2^n}^{-1}$ 을 걸어 측정하면 $\omega$ 의 추정치 $x/2^n$ 을 얻습니다.

만약 둘째 레지스터가 $U$ 의 고유상태들의 중첩 $\lvert \psi \rangle = \sum_j \alpha_j \lvert \psi_j \rangle$ 이라면, 선형성에 의해 출력 상태는 $\sum_j \alpha_j \lvert \tilde{\omega}_j \rangle \lvert \psi_j \rangle$ 가 됩니다. 첫째 레지스터를 측정하면 확률 $\lvert \alpha_j \rvert^2$ 로 $\omega_j$ 의 추정치를 얻고 둘째 레지스터는 해당 고유상태 $\lvert \psi_j \rangle$ 로 붕괴합니다.

## 3. 위수 찾기와 쇼어 소인수 분해 알고리즘 (7.3절)

### 소인수 분해에서 위수 찾기로의 고전 환원

RSA 암호의 기반인 정수 소인수 분해 문제($N$ 분해)는 다항 시간 고전 환원으로 **위수 찾기**(order-finding) 문제로 바뀝니다.
$\gcd(a, N) = 1$ 인 정수 $a, N$ 에 대해 $a^r \equiv 1 \pmod N$ 을 만족하는 가장 작은 양의 정수 $r$ 을 법 $N$ 에 대한 $a$ 의 **위수**(order)라고 부릅니다.
무작위로 뽑은 $a \in \{2, \dots, N-2\}$ 에서 $\gcd(a, N) > 1$ 이면 즉시 약수를 찾은 것입니다. 서로소이면 위수 $r$ 을 구합니다. $r$ 이 짝수이고 $a^{r/2} \not\equiv -1 \pmod N$ 이면 $(a^{r/2}-1)(a^{r/2}+1) = a^r - 1 \equiv 0 \pmod N$ 이므로 $\gcd(a^{r/2} \pm 1, N)$ 이 $N$ 의 비자명한 약수가 됩니다(성공 확률 $\ge 1/2$).

### 모듈러 곱셈 연산자 $U_a$ 와 고유상태 마법 (7.3.3절)

모듈러 곱셈 유니터리 연산자 $U_a\lvert s \rangle = \lvert sa \bmod N \rangle$ ($0 \le s < N$)을 정의합니다.
$a^r \equiv 1 \pmod N$ 이므로 $U_a^r = I$ 이며, 따라서 고유값은 $r$ 차 단위근 $e^{2\pi i k/r}$ ($k=0,\dots,r-1$)입니다.

고유상태 $\lvert u_k \rangle = \frac{1}{\sqrt{r}}\sum_{s=0}^{r-1} e^{-2\pi i \frac{k}{r}s}\lvert a^s \bmod N \rangle$ 에 $U_a$ 를 직접 걸어 고유값을 확인합니다.

$$
U_a \lvert u_k \rangle
= \frac{1}{\sqrt{r}}\sum_{s=0}^{r-1} e^{-2\pi i \frac{k}{r}s} \lvert a^{s+1} \bmod N \rangle
= e^{2\pi i \frac{k}{r}} \left(\frac{1}{\sqrt{r}}\sum_{s=0}^{r-1} e^{-2\pi i \frac{k}{r}(s+1)}\lvert a^{s+1} \bmod N \rangle\right)
= e^{2\pi i \frac{k}{r}} \lvert u_k \rangle
$$

$r$ 을 모르므로 $\lvert u_k \rangle$ 를 직접 만들 수는 없습니다. 그런데 $\lvert u_0 \rangle, \dots, \lvert u_{r-1} \rangle$ 을 모두 같은 가중치로 더하면 **$\lvert 1 \rangle$ 상태가 됩니다**!

$$
\frac{1}{\sqrt{r}}\sum_{k=0}^{r-1} \lvert u_k \rangle
= \frac{1}{r}\sum_{s=0}^{r-1}\left(\sum_{k=0}^{r-1} e^{-2\pi i \frac{k}{r}s}\right)\lvert a^s \bmod N \rangle
= \lvert a^0 \bmod N \rangle = \lvert 1 \rangle
$$

$s=0$ 일 때만 괄호 안 합이 $r$ 이고, $1 \le s < r$ 에서는 단위근의 합이 $0$ 이 되어 지워지기 때문입니다.

??? note "수식 배경과 전개: 단위근의 합이 $0$ 이 되는 이유"
    **기호와 배경**: 괄호 안의 합 $\sum_{k=0}^{r-1} e^{-2\pi i \frac{k}{r}s}$ 은 공비가 $q = e^{-2\pi i s/r}$ 인 등비수열의 합입니다.

    - $q^r = e^{-2\pi i s} = 1$: $s$ 가 정수이므로 $q$ 를 $r$ 번 곱하면 단위원을 정수 바퀴 돌아 $1$ 로 돌아옵니다.
    - $1 \le s < r$ 이면 $q \neq 1$ 입니다. $s/r$ 이 정수가 아니기 때문입니다.

    **단계별 전개**:

    1. $s = 0$ 이면 모든 항이 $e^0 = 1$ 입니다.

    $$
    \sum_{k=0}^{r-1} 1 = r
    $$

    2. $1 \le s < r$ 이면 등비수열의 합 공식을 씁니다. 분자가 $0$ 이고 분모는 $0$ 이 아닙니다.

    $$
    \sum_{k=0}^{r-1} q^k = \frac{1 - q^r}{1 - q} = \frac{1 - 1}{1 - q} = 0
    $$

    3. $r = 4$, $s = 1$ 로 확인합니다. $q = e^{-2\pi i/4} = -i$ 입니다.

    $$
    1 + (-i) + (-i)^2 + (-i)^3 = 1 - i - 1 + i = 0
    $$

    4. 두 경우를 본문 식에 넣습니다. $s = 0$ 항만 계수 $\frac{1}{r} \cdot r = 1$ 로 남습니다.

    $$
    \frac{1}{r}\sum_{s=0}^{r-1}\left(\sum_{k=0}^{r-1} q^k\right)\lvert a^s \bmod N \rangle = \frac{1}{r} \cdot r\,\lvert a^0 \bmod N \rangle = \lvert 1 \rangle
    $$

    **직관**: 단위원 위에 고르게 놓인 점들은 무게중심이 원점입니다. 이 성질이 이산 푸리에 변환의 직교성이고, 여기서는 고유상태들의 합에서 $\lvert 1 \rangle$ 만 남깁니다.

    - **관련 기초 문서**: [6. 이산 푸리에 변환(DFT)과 FFT](../../math/fourier-analysis/06-dft-fft.md), [1. 복소수, 오일러 공식과 회전 행렬](../../math/fourier-analysis/01-complex-rotation.md)

따라서 둘째 레지스터에 단순한 $\lvert 1 \rangle = \lvert 0\dots 01 \rangle$ 만 넣고 $c\text{-}U_a^x$ ($a^{2^j} \bmod N$ 을 반복 제곱으로 고전 사전 계산해 $O((\log N)^2 \log\log N \log\log\log N)$ 게이트로 구현)와 $\mathrm{QFT}_{2^n}^{-1}$ 을 적용하면, 확률 $1/r$ 로 임의의 $k \in \{0,\dots,r-1\}$ 에 해당하는 $k/r$ 추정치를 얻습니다(**Theorem 7.3.2**: 전체 위수 찾기 성공 확률 $\ge 384/\pi^6 > 0.399$).

쇼어(Shor)의 1994년 원논문은 둘째 레지스터를 $\lvert a^x \bmod N \rangle$ 계산 기저에서 보아, 측정으로 주기 상태 $\lvert \phi_{r,b} \rangle$ 를 만든 뒤 $\mathrm{QFT}_{2^n}^{-1}$ 을 거는 방식으로 서술했습니다(7.3.4절). 두 설명은 같은 회로를 서로 다른 기저(고유벡터 기저 대 계산 기저)에서 본 것뿐이며 수학적으로 완전히 동치입니다.

### 손계산 예: $N = 15, a = 7$ 인수분해

$N = 15$, $a = 7$ 을 고릅니다($\gcd(7, 15) = 1$). 실제 위수는 $7^1 \equiv 7$, $7^2 \equiv 4$, $7^3 \equiv 13$, $7^4 \equiv 1 \pmod{15}$ 이므로 $r = 4$ 입니다.
제어 레지스터는 $n = 8$ 큐비트를 씁니다. $2^8 = 256$ 은 $r = 4$ 에 필요한 조건 $2^n \ge 2r^2 = 32$ 를 충족합니다. $r$ 을 모를 때 쓰는 조건 $2^n \ge 2 \cdot 15^2 = 450$ 에는 $n = 9$ 가 필요합니다.
QPE 후 제어 레지스터를 측정하면 $x \in \{0, 64, 128, 192\}$ 네 값만 각각 확률 $0.25$ 로 나옵니다.

- $x = 192$ 가 나왔다고 가정합니다. 분수 $\frac{192}{256}$ 에 연분수 전개를 적용합니다: $\frac{192}{256} = \frac{3}{4}$. 분모 $r_1 = 4$ 를 얻습니다.
- 두 번째 실행에서 $x = 64$ 가 나오면 $\frac{64}{256} = \frac{1}{4}$ 이므로 $r_2 = 4$, $\mathrm{LCM}(4, 4) = 4$ 입니다. ($7^4 \bmod 15 = 1$ 확인.)
- $r = 4$ 는 짝수이므로 약수를 구합니다: $\gcd(7^2 - 1, 15) = \gcd(48, 15) = 3$, $\gcd(7^2 + 1, 15) = \gcd(50, 15) = 5$. 따라서 $15 = 3 \times 5$ 로 인수분해가 끝납니다.

<figure markdown>
![N=15, a=7 쇼어 알고리즘의 QPE 측정 스펙트럼](images/07-shor-n15-spectrum.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> $N=15, a=7, n=8$ 쇼어 알고리즘의 제어 레지스터 측정 스펙트럼</span>

$7^k \bmod 15$ 의 주기 $r=4$ 때문에 QPE 출력이 $x = 0, 64, 128, 192$ 네 빈에 각 $0.25$ 확률로 날카롭게 집중됩니다. $x=64$ 나 $192$ 가 측정되면 분모에서 $r=4$ 를 바로 읽습니다.
</figcaption>
</figure>

## 4. 이산 로그 문제 (7.4절, 부록 A.2)

소수 $p$ 의 곱셈군 $\mathbb{Z}_p^*$ 에서 위수가 $r$ 인 생성원 $a$ 와 원소 $b = a^t \bmod p$ 가 주어졌을 때, 지수 $t \in \{0, \dots, r-1\}$ 를 구하는 문제가 **이산 로그**(discrete logarithm) 문제입니다($r$ 이 합성수일 때는 소인수 분해 후 부록 A.2의 환원으로 소수 위수 경우로 줄입니다).

$U_a$ 와 $U_b = U_a^t$ 는 같은 고유상태 $\lvert u_k \rangle$ 를 공유하며 고유값은 각각 $e^{2\pi i k/r}$ 과 $e^{2\pi i (kt \bmod r)/r}$ 입니다.
$n$ 큐비트 제어 레지스터 **두 개**와 표적 레지스터 $\lvert 1 \rangle$ 하나를 준비해, 첫째 레지스터로 $c\text{-}U_a^{x}$, 둘째 레지스터로 $c\text{-}U_b^{y}$ 를 걸고 두 제어 레지스터에 모두 $\mathrm{QFT}_{2^n}^{-1}$ 을 적용합니다. 그러면 상태는 다음과 같습니다.

$$
\frac{1}{\sqrt{r}}\sum_{k=0}^{r-1} \left\lvert \widetilde{\frac{k}{r}} \right\rangle \left\lvert \widetilde{\frac{kt \bmod r}{r}} \right\rangle \lvert u_k \rangle
$$

여기서는 위수 $r$ 을 이미 알기 때문에 $2^n \ge 2r$ 만 되어도 반올림으로 분자 $k$ 와 $u \equiv kt \pmod r$ 을 구합니다($k \neq 0$ 이면 $t \equiv k^{-1} u \pmod r$).
예를 들어 $p=7, a=3$ ($r=6$), $b = 5$ ($3^5 \equiv 5 \pmod 7$)일 때 두 레지스터가 $k=5$ 와 $u = 5\cdot 5 \bmod 6 = 1$ 을 주면 $t \equiv 5^{-1}\cdot 1 \equiv 5 \pmod 6$ 을 얻어 $3^5 \equiv 5 \pmod 7$ 임을 찾습니다. 이산 로그의 양자 게이트 복잡도도 $O((\log p)^2 \log\log p \log\log\log p)$ 입니다.

## 5. 유한 아벨 숨은 부분군 문제 (7.5~7.6절)

지금까지 다룬 알고리즘들은 모두 하나의 군론적 문제, **숨은 부분군 문제**(HSP, Hidden Subgroup Problem)의 특수한 경우입니다.

> **숨은 부분군 문제**: 군 $G$ 에서 유한 집합 $X$ 로 가는 함수 $f: G \to X$ 에 대해, 숨은 부분군 $S \le G$ 가 존재하여 $f(x) = f(y) \iff x + S = y + S$ (즉, $f$ 가 $S$ 의 잉여류 위에서 상수이고 서로 다른 잉여류에서 다름)일 때 $S$ 의 생성원들을 찾습니다.

유한 아벨 군 $G = \mathbb{Z}_{N_1} \times \cdots \times \mathbb{Z}_{N_k}$ 위에서 $\mathrm{QFT}_G = \mathrm{QFT}_{N_1} \otimes \cdots \otimes \mathrm{QFT}_{N_k}$ 를 정의하고, $f$ 로 임의의 잉여류 상태 $\lvert b + S \rangle$ 를 만든 뒤 $\mathrm{QFT}_G^{-1}$ 을 적용하면 직교 부분군 $S^\perp$ 위의 균등 중첩을 얻습니다(Equation 7.5.11).

$$
\mathrm{QFT}_G^{-1}\lvert b + S \rangle = \frac{1}{\sqrt{\lvert S^\perp \rvert}} \sum_{t \in S^\perp} \chi_t(b)\lvert t \rangle
$$

따라서 $O(\log \lvert G \rvert)$ 번 측정해 표본 $t_1, \dots, t_{n+4} \in S^\perp$ 을 모으고 선형 합동식 $T x^T \equiv 0 \pmod 1$ 을 풀면 $S$ 를 복원합니다(**Corollary 7.5.3**: 쿼리 $O(\log N)$, 게이트 $O(\log^3 N)$).

<figure markdown>
![유한 아벨 숨은 부분군 문제(HSP)의 네 가지 특수 사례](images/07-abelian-hsp-map.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 4.</b> 유한 아벨 HSP 가 포괄하는 네 가지 양자 알고리즘</span>

도이치($\mathbb{Z}_2$), 사이먼($\mathbb{Z}_2^n$), 쇼어 위수 찾기($\mathbb{Z}$), 이산 로그($\mathbb{Z}_r \times \mathbb{Z}_r$)는 모두 아벨 군 $G$ 의 잉여류 상태에 역 QFT 를 걸어 $S^\perp$ 를 추출한다는 같은 구조를 공유합니다.
</figcaption>
</figure>

반면 그래프 동형 문제처럼 대칭군 $S_n$ 을 쓰는 **비아벨 숨은 부분군 문제**(non-Abelian HSP)는 아직 효율적인 일반 양자 알고리즘이 알려지지 않았습니다(7.6절).

```python
import numpy as np
from fractions import Fraction

# N=15, a=7, n=8 쇼어 알고리즘 스펙트럼 및 연분수 검증
n, N_reg = 8, 256
probs = np.zeros(N_reg)
for k in range(4):
    psi = np.exp(2j * np.pi * (k / 4) * np.arange(N_reg)) / np.sqrt(N_reg)
    amps = np.fft.fft(psi) / np.sqrt(N_reg)
    probs += 0.25 * np.abs(amps) ** 2

peaks = np.where(probs > 0.01)[0]
print("QPE 봉우리 위치:", peaks, "확률:", np.round(probs[peaks], 4))
for x in peaks:
    frac = Fraction(int(x), N_reg).limit_denominator(15)
    print(f"x={x} -> 분수 {frac}, 분모={frac.denominator}")
```

## 6. 이 장의 요약

| 개념 | 핵심 식 또는 복잡도 | 의미 |
| --- | --- | --- |
| $\mathrm{QFT}_{2^n}$ | $\lvert x \rangle \mapsto \frac{1}{\sqrt{2^n}}\sum_y e^{2\pi i xy/2^n}\lvert y \rangle$, $O(n^2)$ 게이트 | 위상 정보를 진폭으로, 진폭 위상을 기저 상태로 변환 |
| QPE 오차 한계 | 최근접 $\hat{x}$ 확률 $\ge 4/\pi^2$, 두 빈 $\ge 8/\pi^2$ | 여분 큐비트 $m+1$ 개로 오류 $\le 2^{-m}$ 달성 |
| 위수 찾기 (쇼어) | $U_a\lvert s \rangle = \lvert sa\bmod N \rangle$, $\lvert 1 \rangle = \frac{1}{\sqrt{r}}\sum \lvert u_k \rangle$ | 소인수 분해를 $O((\log N)^2 \log\log N \log\log\log N)$ 에 해결 |
| 이산 로그 | $U_a, U_b$ 동시 QPE $\to (k/r, kt/r)$ | $t \equiv k^{-1}(kt) \pmod r$ 로 다항 시간 풀이 |
| 유한 아벨 HSP | $\mathrm{QFT}_G^{-1}\lvert b+S \rangle \to S^\perp$ 표본 $O(\log N)$ 개 | 도이치·사이먼·쇼어·이산 로그의 통합 틀 |

다음 장은 숨은 군 구조가 전혀 없는 **비정렬 탐색 문제**에서 이차 가속($\sqrt{N}$)을 얻는 **그로버 탐색**과 **진폭 증폭** 알고리즘을 다룹니다.
