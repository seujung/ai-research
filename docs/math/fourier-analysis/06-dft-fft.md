---
title: 6. 이산 푸리에 변환(DFT)과 FFT
tags: [math, fourier-analysis]
---

# 6. 이산 푸리에 변환(DFT)과 FFT

[5장](05-sampling-aliasing.md)까지는 연속 시간 신호를 일정 간격으로 샘플링하더라도 적분이나 무한 급수 형태의 주파수 영역($\mathbb{R}$ 또는 주기 구간 $[0, 1]$)을 다루었습니다. 하지만 컴퓨터 메모리에 올라가는 신호는 **시간 영역도 유한 개($N$ 개), 주파수 영역도 유한 개($N$ 개)** 인 유한 차원 벡터 $\mathbf{x} \in \mathbb{C}^N$ 입니다. 이때 연속 적분과 무한 급수를 유한 개의 합으로 바꾼 것이 **이산 푸리에 변환(DFT, Discrete Fourier Transform)** 입니다. 놀라운 점은 DFT가 단순한 근사가 아니라, 복소 단위근이 만드는 $N$ 차원 공간에서의 **완벽한 유니타리(unitary) 회전·기저 변환**이며, 순환 합성곱을 원소별 곱셈으로 대각화하고, **쿨리-튜키(Cooley-Tukey) FFT**를 통해 $O(N^2)$ 연산을 $O(N \log N)$ 으로 압축해 현대 신호 처리와 AI 연산의 심장이 된다는 사실입니다.

!!! info "원문과 자료"
    - 교재: Brad Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261 [공식 강의 노트 PDF](https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf) / [AMS 출간본](https://bookstore.ams.org/amstext-33)), Chapter 7 (*The Discrete Fourier Transform*) · Chapter 8 (*The Fast Fourier Transform*)
    - 선수 연결: [1. 복소수, 오일러 공식과 회전 행렬](01-complex-rotation.md)의 복소 회전과 단위근, [4. 합성곱 정리와 필터링](04-convolution-theorem.md)의 합성곱 대각화, [5. 샘플링 정리와 에일리어싱](05-sampling-aliasing.md)의 시간·주파수 이산화

---

## 1. 이산 푸리에 변환(DFT)의 정의와 복소 단위근

### 유한 길이 신호와 원시 $N$ 제곱근

길이 $N$ 인 유한 복소 벡터 $\mathbf{x} = (x_0, x_1, \dots, x_{N-1})^\top \in \mathbb{C}^N$ 이 주어졌을 때, 시간 인덱스 $n \in \{0, 1, \dots, N-1\}$ 을 주파수 인덱스 $k \in \{0, 1, \dots, N-1\}$ 로 보내는 **DFT** 와 **역 DFT(IDFT)** 는 다음과 같이 정의합니다.

$$
X_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i k n / N}, \qquad
x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{2\pi i k n / N}
$$

여기서 회전의 기본 단위를 **원시 $N$ 제곱근(primitive $N$-th root of unity)** $\omega_N$ 으로 표기하면 식이 훨씬 간결해집니다([1장](01-complex-rotation.md)).

$$
\omega_N = e^{-2\pi i / N}, \qquad \omega_N^N = 1, \qquad \overline{\omega_N} = \omega_N^{-1} = e^{+2\pi i / N}
$$

그러면 DFT와 IDFT는 $\omega_N$ 의 거듭제곱의 합으로 쓰입니다.

$$
X_k = \sum_{n=0}^{N-1} x_n \, \omega_N^{kn}, \qquad
x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, \omega_N^{-kn}
$$

기하학적으로 $n$ 이 $1$ 증가할 때마다 복소평면 단위원 위의 점 $\omega_N^{kn}$ 은 시계 방향으로 $\frac{2\pi k}{N}$ 라디안만큼 회전합니다. 즉, $k$ 번째 DFT 계수 $X_k$ 는 신호 $\mathbf{x}$ 가 한 주기($N$ 샘플) 동안 정확히 $k$ 바퀴 도는 복소 진동과 얼마나 잘 정렬되어 있는지를 재는 내적입니다.

??? note "수식 배경과 전개: 등비수열의 합과 단위근의 이산 직교성"
    DFT 역변환 공식이 왜 정확히 원래 벡터 $\mathbf{x}$ 를 돌려주는지 확인하려면, $N$ 제곱근의 거듭제곱 합이 만드는 **이산 직교성(discrete orthogonality)** 을 증명해야 합니다.

    - **기호 설명**:
      - $\omega_N = e^{-2\pi i / N}$: 단위원 위에서 한 바퀴($2\pi$)를 $N$ 등분한 각도만큼 회전시키는 복소수입니다.
      - $k, m \in \{0, 1, \dots, N-1\}$: 서로 비교하려는 두 주파수 인덱스(정수)입니다.
      - $\delta_{km}$ (크로네커 델타): $k = m$ 이면 $1$, $k \ne m$ 이면 $0$ 을 내놓는 지시 기호입니다.

    1. **핵심 등식(단위근 합) 계산**: 두 주파수 차이에 해당하는 합 $S = \sum_{n=0}^{N-1} \omega_N^{(k-m)n}$ 을 계산합시다.
       - **경우 1 ($k = m$)**: 지수가 $k - m = 0$ 이므로 모든 $n$ 에 대해 $\omega_N^{0 \cdot n} = 1$ 입니다. $1$ 을 $N$ 번 더하므로 $S = N$ 이 됩니다.
       - **경우 2 ($k \ne m$)**: $0 < |k - m| < N$ 이므로 공비 $r = \omega_N^{k-m} = e^{-2\pi i (k-m)/N}$ 은 $1$ 이 아닙니다. 따라서 유한 등비수열 합 공식을 그대로 적용할 수 있습니다.

    $$
    \sum_{n=0}^{N-1} r^n = \frac{1 - r^N}{1 - r} = \frac{1 - \omega_N^{(k-m)N}}{1 - \omega_N^{k-m}}
    $$

    여기서 $\omega_N^N = e^{-2\pi i} = 1$ 이므로 분자의 $\omega_N^{(k-m)N} = (\omega_N^N)^{k-m} = 1^{k-m} = 1$ 입니다. 반면 분모는 $r \ne 1$ 이므로 $0$ 이 아닙니다. 따라서 $S = \frac{1 - 1}{1 - r} = 0$ 입니다.

    2. **두 경우를 합친 이산 직교 관계**:

    $$
    \sum_{n=0}^{N-1} \omega_N^{kn} \overline{\omega_N^{mn}} = \sum_{n=0}^{N-1} \omega_N^{(k-m)n} = N\,\delta_{km}
    $$

    3. **역변환 증명**: 이제 IDFT 식에 $X_k = \sum_{p=0}^{N-1} x_p \omega_N^{kp}$ 를 대입하고, 합 순서를 바꾼 뒤 위 직교 관계를 적용합니다.

    $$
    \frac{1}{N} \sum_{k=0}^{N-1} X_k \omega_N^{-kn}
    = \frac{1}{N} \sum_{k=0}^{N-1} \left(\sum_{p=0}^{N-1} x_p \omega_N^{kp}\right) \omega_N^{-kn}
    = \sum_{p=0}^{N-1} x_p \left(\frac{1}{N} \sum_{k=0}^{N-1} \omega_N^{k(p-n)}\right)
    = \sum_{p=0}^{N-1} x_p \, \delta_{pn} = x_n
    $$

    이로써 $N$ 개 샘플만으로 신호가 단 한 비트의 손실도 없이 정확히 복원됨이 증명됩니다.

---

## 2. DFT 행렬의 유니타리 성질과 에너지 보존

### 반데르몽드 구조와 유니타리 정규화

DFT는 $\mathbb{C}^N$ 에서 $\mathbb{C}^N$ 으로 가는 선형 변환이므로 $N \times N$ 행렬 곱 $\mathbf{X} = W_N \mathbf{x}$ 로 쓸 수 있습니다. 여기서 $W_N$ 의 $(k, n)$ 성분($0 \le k, n \le N-1$)은 다음과 같습니다.

$$
(W_N)_{k,n} = \omega_N^{kn}, \qquad
W_N = \begin{bmatrix}
1 & 1 & 1 & \cdots & 1 \\
1 & \omega_N & \omega_N^2 & \cdots & \omega_N^{N-1} \\
1 & \omega_N^2 & \omega_N^4 & \cdots & \omega_N^{2(N-1)} \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
1 & \omega_N^{N-1} & \omega_N^{2(N-1)} & \cdots & \omega_N^{(N-1)^2}
\end{bmatrix}
$$

각 행이 $1, \omega_N^k, (\omega_N^k)^2, \dots$ 의 거듭제곱으로 이루어져 있으므로 $W_N$ 은 복소 단위근을 노드로 삼는 **반데르몽드(Vandermonde) 행렬**이자, $(k, n)$ 과 $(n, k)$ 성분이 모두 $\omega_N^{kn}$ 인 **복소 대칭 행렬**($W_N^\top = W_N$)입니다.

이제 정규화 계수 $\frac{1}{\sqrt{N}}$ 을 양쪽에 똑같이 나누어 **유니타리 DFT 행렬(unitary DFT matrix)** $U_N$ 을 정의합시다.

$$
U_N = \frac{1}{\sqrt{N}} W_N, \qquad (U_N)_{k,n} = \frac{1}{\sqrt{N}} e^{-2\pi i k n / N}
$$

앞 절의 이산 직교 관계 $\sum_{n=0}^{N-1} \omega_N^{kn} \overline{\omega_N^{mn}} = N\delta_{km}$ 을 행렬 곱으로 번역하면, $U_N$ 의 켤레전치 $U_N^* = \overline{U_N}^\top$ 와의 곱이 단위행렬 $I_N$ 이 됩니다([선형대수학 개요](../linear-algebra/index.md)).

$$
U_N^* U_N = U_N U_N^* = I_N \quad \Longleftrightarrow \quad U_N^{-1} = U_N^* = \overline{U_N}
$$

이 단일 성질에서 신호 처리와 수치해석에서 가장 강력한 세 가지 기하적 보장이 즉시 따라 나옵니다.

| 성질 | 수식 표현 | 기하·수치적 의미 |
| :--- | :--- | :--- |
| **역변환의 단순성** | $W_N^{-1} = \frac{1}{N} \overline{W_N}$ | 역변환 시 행렬 분해가 불필요하며 부호($\omega_N \to \overline{\omega_N}$)만 뒤집으면 됨 |
| **이산 파르세발·플랑슈렐 정리** | $\|U_N \mathbf{x}\|_2^2 = \|\mathbf{x}\|_2^2$, $\|W_N \mathbf{x}\|_2^2 = N\|\mathbf{x}\|_2^2$ | 시간 영역과 주파수 영역의 에너지($L_2$ 노름)가 정확히 보존됨 |
| **완벽한 조건수** | $\sigma_{\max}(U_N) = \sigma_{\min}(U_N) = 1 \implies \kappa_2(U_N) = 1$ | 일반 다항식 반데르몽드 행렬과 달리 오차 증폭이 **전혀 없는** 직교 기저([수치해석 개요](../numerical-analysis/index.md)) |

또한 $U_N^2$ 을 계산하면 $(U_N^2)_{p, n} = \frac{1}{N} \sum_{k=0}^{N-1} \omega_N^{k(p+n)} = \delta_{(p+n)\bmod N, 0}$ 이 되어 시간을 뒤집는 반전 행렬(time-reversal permutation)이 되고, 한 번 더 적용하면 $U_N^4 = I_N$ 이 됩니다. 따라서 $U_N$ 의 모든 고윳값은 $\{+1, -1, +i, -i\}$ 네 값 중 하나입니다.

### 수치 예제 1: $N = 4$ DFT 행렬과 에너지 보존 손계산

$N = 4$ 일 때 $\omega_4 = e^{-2\pi i / 4} = -i$ 입니다. 따라서 $\omega_4^0 = 1, \omega_4^1 = -i, \omega_4^2 = -1, \omega_4^3 = i$ 가 되어 $4 \times 4$ DFT 행렬 $W_4$ 와 유니타리 행렬 $U_4$ 는 다음과 같습니다.

$$
W_4 = \begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & -i & -1 & i \\
1 & -1 & 1 & -1 \\
1 & i & -1 & -i
\end{bmatrix}, \qquad
U_4 = \frac{1}{2} W_4
$$

실수 신호 $\mathbf{x} = (1, 2, 0, -1)^\top$ 에 대해 $\mathbf{X} = W_4 \mathbf{x}$ 를 직접 계산해 봅시다.

- $X_0 = 1(1) + 1(2) + 1(0) + 1(-1) = 2$ (직류 성분: 신호 원소들의 합)
- $X_1 = 1(1) + (-i)(2) + (-1)(0) + i(-1) = 1 - 3i$
- $X_2 = 1(1) + (-1)(2) + 1(0) + (-1)(-1) = 0$ (나이퀴스트 주파수 성분)
- $X_3 = 1(1) + i(2) + (-1)(0) + (-i)(-1) = 1 + 3i = \overline{X_1}$ (켤레 대칭)

즉 $\mathbf{X} = (2,\; 1 - 3i,\; 0,\; 1 + 3i)^\top$ 입니다. 이제 에너지 보존과 역변환을 확인합시다.

1. **파르세발 정리 검증**:

$$
\|\mathbf{x}\|_2^2 = 1^2 + 2^2 + 0^2 + (-1)^2 = 6, \qquad
\|\mathbf{X}\|_2^2 = |2|^2 + |1 - 3i|^2 + |0|^2 + |1 + 3i|^2 = 4 + (1 + 9) + 0 + (1 + 9) = 24 = 4 \cdot \|\mathbf{x}\|_2^2
$$

   유니타리 변환 $\tilde{\mathbf{X}} = U_4 \mathbf{x} = \frac{1}{2}\mathbf{X}$ 의 노름 제곱은 $\frac{24}{4} = 6$ 으로 원래 에너지와 정확히 일치합니다.
2. **역변환 검증**: $\mathbf{x} = \frac{1}{4}\overline{W_4}\mathbf{X}$ 의 $n = 1$ 성분을 확인하면

$$
x_1 = \frac{1}{4}\big(1\cdot 2 + i\cdot (1 - 3i) + (-1)\cdot 0 + (-i)\cdot (1 + 3i)\big) = \frac{1}{4}(2 + i + 3 - i + 3) = \frac{8}{4} = 2
$$

   로 원래 값 $x_1 = 2$ 를 오차 없이 되찾습니다.

<figure markdown>
![8차 단위근과 DFT 계수의 벡터 합](images/06-roots-of-unity.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 단위근과 DFT 계수의 벡터 합</span>

왼쪽은 $N = 8$ 단위근입니다. $n$ 이 $1$ 늘 때마다 점이 시계 방향으로 $45^\circ$ 씩 이동합니다. 오른쪽은 예제의 $X_1$ 계산입니다. 표본 $x_n$ 을 $\omega_4^n$ 방향의 화살표로 바꾸어 차례로 이어 붙입니다. 끝점이 $X_1 = 1 - 3i$ 입니다.
</figcaption>
</figure>

---

## 3. 순환 합성곱, 순환 행렬의 대각화와 영패딩(Zero-Padding)

### 순환 이동과 순환 합성곱

유한 벡터 $\mathbf{x} \in \mathbb{C}^N$ 에 DFT를 적용하는 것은 암묵적으로 $\mathbf{x}$ 를 주기 $N$ 으로 무한 반복(주기적 연장)하는 것과 같습니다. 따라서 시간 이동도 배열 끝을 넘어 반대편 인덱스로 되돌아오는 **순환 이동(circular shift)** 이 됩니다.

길이 $N$ 인 두 벡터 $\mathbf{x}, \mathbf{h} \in \mathbb{C}^N$ 의 **순환 합성곱(circular convolution)** $\mathbf{x} *_N \mathbf{h}$ 는 모듈로 연산 $(n - m) \bmod N$ 을 사용해 다음과 같이 정의합니다.

$$
(\mathbf{x} *_N \mathbf{h})_n = \sum_{m=0}^{N-1} x_m \, h_{(n - m)\bmod N}, \qquad n = 0, 1, \dots, N-1
$$

[4장](04-convolution-theorem.md)의 연속 합성곱 정리와 똑같이, DFT는 순환 합성곱을 주파수별 원소 곱(아다마르 곱, $\odot$)으로 바꿉니다.

$$
\operatorname{DFT}(\mathbf{x} *_N \mathbf{h})_k = X_k H_k \qquad (k = 0, 1, \dots, N-1)
$$

행렬 관점에서 보면 순환 합성곱 $\mathbf{y} = \mathbf{h} *_N \mathbf{x}$ 는 **순환 행렬(circulant matrix)** $C_{\mathbf{h}} \in \mathbb{C}^{N \times N}$ 와 벡터 $\mathbf{x}$ 의 곱 $\mathbf{y} = C_{\mathbf{h}} \mathbf{x}$ 입니다.

$$
C_{\mathbf{h}} = \begin{bmatrix}
h_0 & h_{N-1} & h_{N-2} & \cdots & h_1 \\
h_1 & h_0 & h_{N-1} & \cdots & h_2 \\
h_2 & h_1 & h_0 & \cdots & h_3 \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
h_{N-1} & h_{N-2} & h_{N-3} & \cdots & h_0
\end{bmatrix}
$$

놀라운 정리 하나가 성립합니다. 필터 $\mathbf{h}$ 가 무엇이든 상관없이, **모든 $N \times N$ 순환 행렬 $C_{\mathbf{h}}$ 는 항상 동일한 유니타리 DFT 행렬 $U_N$ 에 의해 대각화**되며, 그 고윳값은 필터 $\mathbf{h}$ 의 DFT 계수 $H_0, \dots, H_{N-1}$ 입니다.

$$
C_{\mathbf{h}} = U_N^* \operatorname{diag}(H_0, H_1, \dots, H_{N-1}) \, U_N
$$

??? note "수식 배경과 전개: DFT가 순환 행렬을 대각화하는 이유와 순환 합성곱 정리 증명"
    왜 필터 $\mathbf{h}$ 의 값이 바뀌어도 순환 행렬 $C_{\mathbf{h}}$ 의 고유벡터는 언제나 DFT 기저 벡터로 고정될까요? 핵심은 복소 지수 벡터가 시간 이동 연산자의 고유벡터라는 사실입니다([4장](04-convolution-theorem.md)).

    - **기호 설명**:
      - $\mathbf{u}_k = \frac{1}{\sqrt{N}} (1, \omega_N^{-k}, \omega_N^{-2k}, \dots, \omega_N^{-(N-1)k})^\top$: IDFT 행렬(즉 $U_N^*$)의 $k$ 번째 열벡터입니다.
      - $H_k = \sum_{m=0}^{N-1} h_m \omega_N^{km}$: 필터 $\mathbf{h}$ 의 $k$ 번째 DFT 계수입니다.

    1. **순환 합성곱 정리 직접 증명**: $y_n = \sum_{m=0}^{N-1} x_m h_{(n-m)\bmod N}$ 의 DFT를 계산합니다.

    $$
    Y_k = \sum_{n=0}^{N-1} \left(\sum_{m=0}^{N-1} x_m h_{(n-m)\bmod N}\right) \omega_N^{kn}
    = \sum_{m=0}^{N-1} x_m \omega_N^{km} \left(\sum_{n=0}^{N-1} h_{(n-m)\bmod N} \, \omega_N^{k(n-m)}\right)
    $$

    여기서 치환 인덱스 $r = (n - m) \bmod N$ 을 두면, $\omega_N^{kN} = 1$ 이므로 $\omega_N^{k(n-m)} = \omega_N^{kr}$ 이고, $n$ 이 $0$ 에서 $N-1$ 을 돌 때 $r$ 도 $0$ 에서 $N-1$ 을 정확히 한 번씩 돕니다. 따라서 안쪽 괄호는 정확히 $H_k$ 가 되어 $Y_k = X_k H_k$ 가 성립합니다.

    2. **고유벡터 검증 ($C_{\mathbf{h}} \mathbf{u}_k = H_k \mathbf{u}_k$)**: $\mathbf{x} = \mathbf{u}_k$ 를 대입하면, $(C_{\mathbf{h}} \mathbf{u}_k)_n = \sum_{m=0}^{N-1} h_m (\mathbf{u}_k)_{(n-m)\bmod N}$ 입니다. 그런데 $(\mathbf{u}_k)_{(n-m)\bmod N} = \frac{1}{\sqrt{N}} \omega_N^{-k(n-m)} = \frac{1}{\sqrt{N}} \omega_N^{-kn} \omega_N^{km} = (\mathbf{u}_k)_n \omega_N^{km}$ 이므로 다음을 얻습니다.

    $$
    (C_{\mathbf{h}} \mathbf{u}_k)_n = \left(\sum_{m=0}^{N-1} h_m \omega_N^{km}\right) (\mathbf{u}_k)_n = H_k (\mathbf{u}_k)_n
    $$

    즉, 모든 $k = 0, \dots, N-1$ 에 대해 $U_N^*$ 의 각 열벡터 $\mathbf{u}_k$ 가 $C_{\mathbf{h}}$ 의 정규직교 고유벡터이고 고윳값이 $H_k$ 이므로 $C_{\mathbf{h}} = U_N^* \operatorname{diag}(H_0, \dots, H_{N-1}) U_N$ 이 성립합니다.

### 선형 합성곱과 영패딩(Zero-Padding)

실제 딥러닝의 합성곱 층이나 시퀀스 필터링에서는 배열 끝이 처음으로 감기는(wrap-around) 순환 합성곱이 아니라, 경계 밖을 $0$ 으로 취급하는 **선형 합성곱(linear convolution)** 을 원합니다. 길이 $N_1$ 인 신호 $\mathbf{a}$ 와 길이 $N_2$ 인 필터 $\mathbf{b}$ 의 선형 합성곱은 길이 $N_1 + N_2 - 1$ 을 가집니다.

$$
(\mathbf{a} * \mathbf{b})_n = \sum_{m=\max(0,\, n - N_2 + 1)}^{\min(n,\, N_1 - 1)} a_m b_{n - m}, \qquad n = 0, 1, \dots, N_1 + N_2 - 2
$$

DFT로 선형 합성곱을 정확히 계산하는 방법은 간단합니다. 두 신호 뒤에 $0$ 을 채워(**영패딩, zero-padding**) 전체 길이를 $L \ge N_1 + N_2 - 1$ (보통 FFT에 유리하도록 $L$ 이상인 가장 작은 $2$ 의 거듭제곱)로 늘린 뒤 길이 $L$ 의 순환 합성곱을 수행하면 됩니다. 꼬리에 붙은 $0$ 들 덕분에 감겨 돌아온 항들이 모두 $0$ 과 곱해져 사라지기 때문입니다.

### 수치 예제 2: $N = 3, 4$ 순환 합성곱 vs. 영패딩 선형 합성곱

길이 $N_1 = 3$ 인 신호 $\mathbf{a} = (1, 2, 3)$ 과 길이 $N_2 = 3$ 인 필터 $\mathbf{b} = (1, -1, 2)$ 를 생각해 봅시다.

1. **참 선형 합성곱** (길이 $3 + 3 - 1 = 5$):
   - $n = 0$: $1\cdot 1 = 1$
   - $n = 1$: $1(-1) + 2(1) = 1$
   - $n = 2$: $1(2) + 2(-1) + 3(1) = 3$
   - $n = 3$: $2(2) + 3(-1) = 1$
   - $n = 4$: $3(2) = 6$
   - 결과: $\mathbf{a} * \mathbf{b} = (1,\; 1,\; 3,\; 1,\; 6)$

2. **영패딩 없이 $N = 3$ 순환 합성곱을 하면?**
   선형 합성곱의 $n = 3, 4$ 번째 성분이 길이 $3$ 을 넘치면서 $n \bmod 3 = 0, 1$ 위치로 **접혀 들어와(시간 영역 에일리어싱)** 더해집니다.
   - $y_0 = 1 + y_{\text{lin}, 3} = 1 + 1 = 2$
   - $y_1 = 1 + y_{\text{lin}, 4} = 1 + 6 = 7$
   - $y_2 = 3$
   - 결과: $\mathbf{a} *_3 \mathbf{b} = (2,\; 7,\; 3)$ (선형 합성곱 앞부분이 망가짐!)

3. **$N = 4$ 로만 패딩하면?** $n = 4$ 성분($6$) 하나가 여전히 $4 \bmod 4 = 0$ 으로 감겨 들어와 $(1+6,\; 1,\; 3,\; 1) = (7,\; 1,\; 3,\; 1)$ 이 됩니다.

4. **충분한 영패딩 ($L = 8 \ge 3 + 3 - 1 = 5$)**:
   $\tilde{\mathbf{a}} = (1, 2, 3, 0, 0, 0, 0, 0)$, $\tilde{\mathbf{b}} = (1, -1, 2, 0, 0, 0, 0, 0)$ 로 패딩한 뒤 길이 $8$ FFT로 $\operatorname{IDFT}_8(\operatorname{DFT}_8(\tilde{\mathbf{a}}) \odot \operatorname{DFT}_8(\tilde{\mathbf{b}}))$ 를 계산하면 결과는 다음과 같습니다.

$$
(1,\; 1,\; 3,\; 1,\; 6,\; 0,\; 0,\; 0)
$$

   앞 $5$ 개 원소가 선형 합성곱과 한 치의 오차도 없이 일치합니다.

---

## 4. 쿨리-튜키 FFT: $O(N \log N)$ 분할 정복

### $O(N^2)$ 의 장벽과 분할 정복 아이디어

정의식 $X_k = \sum_{n=0}^{N-1} x_n \omega_N^{kn}$ 을 그대로 계산하면, 출력 $X_k$ 하나당 $N$ 번의 복소 곱셈과 덧셈이 필요하므로 전체 $N$ 개 출력을 얻는 데 $O(N^2)$ 연산이 듭니다. $N = 10^6$ 샘플 오디오나 장문 시퀀스를 처리하려면 $N^2 = 10^{12}$ 번의 연산이 필요해 실시간 처리가 불가능합니다.

1965년 쿨리(James Cooley)와 튜키(John Tukey)가 재발견해 보급한 **고속 푸리에 변환(FFT, Fast Fourier Transform)** 은 $W_N$ 행렬 안의 중복된 대칭성과 주기성($\omega_N^{N/2} = -1$, $\omega_N^{N} = 1$)을 **분할 정복(divide and conquer)** 으로 엮어 계산량을 $O(N \log_2 N)$ 으로 떨어뜨립니다($N = 10^6$ 에서 약 $50{,}000$ 배 가속).

$N = 2^m$ (짝수)일 때 시간 인덱스 $n$ 을 **짝수 인덱스** $n = 2r$ 과 **홀수 인덱스** $n = 2r + 1$ ($r = 0, 1, \dots, N/2 - 1$) 로 둘로 나눕니다. 이를 **시간 솎아내기(DIT, Decimation-In-Time) 기수-2(radix-2) FFT** 라 합니다.

$$
X_k = \underbrace{\sum_{r=0}^{N/2 - 1} x_{2r}\, \omega_{N/2}^{kr}}_{E_k} + \omega_N^k \underbrace{\sum_{r=0}^{N/2 - 1} x_{2r+1}\, \omega_{N/2}^{kr}}_{O_k}
$$

여기서 $E_k$ 는 짝수 성분으로 만든 길이 $N/2$ DFT이고, $O_k$ 는 홀수 성분으로 만든 길이 $N/2$ DFT입니다. 앞쪽 절반($0 \le k < N/2$)과 뒤쪽 절반($k + N/2$)은 $E_k, O_k$ 의 주기성($E_{k + N/2} = E_k$)과 회전 인자(twiddle factor)의 부호 반전($\omega_N^{k + N/2} = -\omega_N^k$) 덕분에 단 한 번의 곱셈 $\omega_N^k O_k$ 를 공유하는 **나비(butterfly) 연산** 쌍을 이룹니다.

$$
\begin{aligned}
X_k &= E_k + \omega_N^k \, O_k \\
X_{k + N/2} &= E_k - \omega_N^k \, O_k
\end{aligned}
\qquad \left(0 \le k < \frac{N}{2}\right)
$$

??? note "수식 배경과 전개: 다니엘슨-란초스(Danielson-Lanczos) 분해와 $O(N \log N)$ 복잡도"
    - **기호 설명**:
      - $E_k$: 짝수 항 $(x_0, x_2, \dots, x_{N-2})$ 만 모아 구한 길이 $N/2$ DFT의 $k$ 번째 계수.
      - $O_k$: 홀수 항 $(x_1, x_3, \dots, x_{N-1})$ 만 모아 구한 길이 $N/2$ DFT의 $k$ 번째 계수.
      - $\omega_N^k = e^{-2\pi i k / N}$: 두 절반의 DFT 결과를 합칠 때 홀수 쪽에 곱해 주는 **회전 인자(twiddle factor)**.

    1. **짝수·홀수 항의 거듭제곱 축약**: $n = 2r$ 과 $n = 2r + 1$ 을 대입하면 지수의 $2$ 가 분모 $N$ 을 약분해 주기가 절반인 $\omega_{N/2}$ 로 바뀝니다.

    $$
    \omega_N^{k(2r)} = e^{-2\pi i k (2r) / N} = e^{-2\pi i k r / (N/2)} = \omega_{N/2}^{kr}
    $$

    $$
    \omega_N^{k(2r+1)} = \omega_N^k \cdot \omega_N^{k(2r)} = \omega_N^k \, \omega_{N/2}^{kr}
    $$

    2. **뒤쪽 절반 인덱스 $k + N/2$ 에서의 대칭성**:
       - 길이 $N/2$ DFT의 계수는 주기가 $N/2$ 이므로 $E_{k + N/2} = E_k$, $O_{k + N/2} = O_k$ 가 그대로 유지됩니다.
       - 회전 인자는 $\omega_N^{N/2} = e^{-2\pi i (N/2) / N} = e^{-\pi i} = -1$ 이므로 부호만 반대로 바뀝니다.

    $$
    \omega_N^{k + N/2} = \omega_N^k \cdot \omega_N^{N/2} = -\omega_N^k
    $$

    따라서 $X_{k + N/2} = E_{k + N/2} + \omega_N^{k + N/2} O_{k + N/2} = E_k - \omega_N^k O_k$ 가 됩니다. 즉, 길이 $N$ DFT 전체를 구하는 데 길이 $N/2$ DFT 두 개($E_k, O_k$)와 $N/2$ 번의 회전 인자 곱셈, $N$ 번의 덧셈/뺄셈만 있으면 됩니다.

    3. **점화식과 $O(N \log N)$ 시간 복잡도**: 크기 $N$ 의 문제를 푸는 연산량(실수/복소 연산 수)을 $T(N)$ 이라 하면 다음 점화식이 성립합니다.

    $$
    T(N) = 2\,T\!\left(\frac{N}{2}\right) + c\,N
    $$

    ($cN$ 은 $N/2$ 개의 나비 연산을 결합하는 선형 비용). $N = 2^m$ 을 반복 전개하면 총 $\log_2 N$ 단계가 생기고 각 단계의 비용 합이 동일하게 $cN$ 이 됩니다.

    $$
    T(N) = 2\left(2\,T\!\left(\frac{N}{4}\right) + c\frac{N}{2}\right) + cN = 4\,T\!\left(\frac{N}{4}\right) + 2cN = \dots = N\,T(1) + c\,N \log_2 N = \Theta(N \log_2 N)
    $$

    행렬 관점에서 보면 쿨리-튜키 FFT는 조밀한 $N \times N$ 행렬 $W_N$ 을 $\log_2 N$ 개의 **희소 행렬(각 행에 0이 아닌 원소가 단 2개뿐인 나비 행렬)들의 곱**으로 인수분해한 것입니다.

### 비트 반전 순열(Bit-Reversal Permutation)

재귀 대신 제자리(in-place) 반복문으로 FFT를 구현하면, 맨 아래 단계에서 입력 원소들이 짝·홀 재귀 분할을 $\log_2 N$ 번 거친 순서로 재배열됩니다. 예를 들어 $N = 8$ 일 때 인덱스 $n$ 을 3비트 이진수로 쓰고 비트를 거꾸로 뒤집으면 다음과 같습니다.

- $0\ (000_2) \to 000_2\ (0)$, $\quad 1\ (001_2) \to 100_2\ (4)$, $\quad 2\ (010_2) \to 010_2\ (2)$, $\quad 3\ (011_2) \to 110_2\ (6)$
- 입력 배치 순서: $(x_0, x_4, x_2, x_6,\; x_1, x_5, x_3, x_7)$

이 비트 반전 순열 후에는 인접한 원소 쌍부터 간격을 $2, 4, 8, \dots$ 로 넓혀 가며 캐시 친화적인 연속 메모리 접근으로 나비 연산을 수행할 수 있습니다.

### 수치 예제 3: $N = 4$ 쿨리-튜키 FFT 단계별 손계산

예제 1과 같은 신호 $\mathbf{x} = (x_0, x_1, x_2, x_3) = (1, 2, 0, -1)$ 을 쿨리-튜키 FFT로 계산해 봅시다.

1. **0단계 (짝수/홀수 분할 — 2비트 반전 순열)**:
   - $00_2 \to 00_2\ (x_0 = 1)$, $01_2 \to 10_2\ (x_2 = 0)$ : 짝수 부분 $(1, 0)$
   - $10_2 \to 01_2\ (x_1 = 2)$, $11_2 \to 11_2\ (x_3 = -1)$ : 홀수 부분 $(2, -1)$

2. **1단계 (크기 2 DFT — 회전 인자 $\omega_2^0 = 1$)**:
   - 짝수 부분 $E$: $E_0 = x_0 + x_2 = 1 + 0 = 1$, $\quad E_1 = x_0 - x_2 = 1 - 0 = 1$
   - 홀수 부분 $O$: $O_0 = x_1 + x_3 = 2 + (-1) = 1$, $\quad O_1 = x_1 - x_3 = 2 - (-1) = 3$

3. **2단계 (크기 4 나비 결합 — 회전 인자 $\omega_4^0 = 1, \omega_4^1 = -i$)**:
   - $k = 0$ 나비 ($\omega_4^0 O_0 = 1 \cdot 1 = 1$):

$$
X_0 = E_0 + 1 = 1 + 1 = 2, \qquad X_2 = E_0 - 1 = 1 - 1 = 0
$$

   - $k = 1$ 나비 ($\omega_4^1 O_1 = (-i) \cdot 3 = -3i$):

$$
X_1 = E_1 + (-3i) = 1 - 3i, \qquad X_3 = E_1 - (-3i) = 1 + 3i
$$

최종 결과 $\mathbf{X} = (2,\; 1 - 3i,\; 0,\; 1 + 3i)$ 는 행렬 곱 $W_4 \mathbf{x}$ 의 결과와 정확히 같지만, 비자명한 복소 곱셈이 **단 1번**($(-i)\cdot 3$)만 필요했습니다.

<figure markdown>
![N=4 쿨리-튜키 FFT의 나비 연산 흐름](images/06-fft-butterfly.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> $N = 4$ FFT 의 나비 연산 흐름</span>

예제 3의 계산을 왼쪽에서 오른쪽으로 따라간 그림입니다. 실선은 더하기, 빨간 점선은 빼기입니다. 홀수 쪽 값 $O_k$ 는 회전 인자 $\omega_4^k$ 를 한 번 곱한 뒤 두 출력에 함께 쓰입니다. $1$ 이 아닌 곱셈은 $\omega_4^1 O_1 = -3i$ 하나뿐입니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **장문 시퀀스 합성곱과 상태 공간 모델 (Hyena, S4, FlashFFTConv)**: [NVIDIA Mamba와 상태 공간 모델](../../llm-models/nvidia-mamba.md) 및 S4·Hyena 같은 장문 컨볼루션 신경망은 길이 $L$ 이 수만~수십만에 달하는 전역 1D 합성곱 커널을 학습합니다. 직접 합성곱은 $O(L^2)$ 이 들지만, 영패딩 후 FFT 합성곱 $\mathbf{y} = \operatorname{IFFT}(\operatorname{FFT}(\mathbf{u}) \odot \operatorname{FFT}(\mathbf{k}))$ 을 쓰면 시간 복잡도가 $O(L \log L)$ 로 줄어 [선형 어텐션](../../ai/attention/07-linear-attention.md)이나 [RNN](../../ai/d2l/06-rnn.md) 과 경쟁할 수 있는 초장문 처리 속도를 얻습니다. FlashFFTConv는 GPU SRAM 크기에 맞춰 나비 행렬 분해를 타일링하여 행렬곱 유닛(Tensor Core) 위에서 FFT를 가속합니다.
- **어텐션의 구조화 혼합과 나비(Butterfly) 행렬 (FNet, Monarch)**: 표준 [트랜스포머와 어텐션](../../ai/d2l/08-attention-transformer.md)([스케일드 닷 프로덕트 어텐션](../../ai/attention/01-scaled-dot-product.md))의 토큰 간 혼합($O(L^2 d)$)을 파라미터 없는 2D DFT로 대체한 것이 FNet이며, FFT의 나비 희소 행렬 분해 패턴 자체에 학습 가능한 가중치를 부여해 조밀한 행렬을 근사하는 구조가 Monarch·Butterfly 행렬입니다.
- **유니타리 변환의 수치 안정성과 GPU 프리필·양자화**: $U_N$ 의 특이값이 모두 $1$ ($\kappa_2(U_N) = 1$)이라는 사실은 역전파 시 기울기 폭발/소실이나 [양자화](../../ai/llm-techniques/09-quantization.md)에서 동적 범위가 한쪽으로 쏠리는 현상을 완화하는 이상적인 직교/유니타리 변환의 기준점이 됩니다([프리필과 디코드](../../ai/llm-techniques/07-prefill-decode.md) 및 [수치해석 개요](../numerical-analysis/index.md)). 실제로 이산 코사인 변환(DCT)이나 아다마르(Hadamard) 변환($O(N \log N)$ 나비 구조)은 LLM 활성화 이상치를 균등하게 분산시키는 회전 전처리(QuaRot, SpinQuant)에 직접 활용됩니다.
- **음성·멀티모달 AI의 스펙트로그램(STFT)**: 음성 인식(Whisper)이나 오디오 생성 모델은 연속 파형을 짧은 창(window)으로 잘라 매 창마다 FFT를 적용하는 단시간 푸리에 변환(STFT) 스펙트로그램을 입력 특징으로 사용합니다.

---

## 정리

| 개념 | 핵심 수식 | 핵심 의의 |
| :--- | :--- | :--- |
| **DFT / IDFT** | $X_k = \sum_{n=0}^{N-1} x_n \omega_N^{kn},\; \omega_N = e^{-2\pi i / N}$ | 시간·주파수 모두 유한 이산화된 정확한 가역 변환 |
| **유니타리 성질** | $U_N = \frac{1}{\sqrt{N}} W_N,\; U_N^* U_N = I_N$ | $\kappa_2(U_N) = 1$, 파르세발 에너지 보존($\|U_N\mathbf{x}\|_2 = \|\mathbf{x}\|_2$) |
| **순환 합성곱과 대각화** | $C_{\mathbf{h}} = U_N^* \operatorname{diag}(\mathbf{H}) U_N$ | 모든 순환 행렬을 DFT가 대각화; $L \ge N_1 + N_2 - 1$ 영패딩으로 선형 합성곱 계산 |
| **쿨리-튜키 FFT** | $X_k = E_k + \omega_N^k O_k,\; X_{k+N/2} = E_k - \omega_N^k O_k$ | 짝·홀 분할 정복과 나비 대칭성으로 $O(N^2) \to O(N \log N)$ 가속 |

- 다음 장에서는 지금까지 배운 복소 회전, 푸리에 급수·스펙트럼, 직교 기저 이론이 현대 LLM의 **회전 위치 인코딩(RoPE)**, **긴 문맥 확장(NTK/YaRN)**, 그리고 **강화학습의 푸리에 기저**로 어떻게 구현되는지 살펴봅니다: [7. AI의 회전 위치 인코딩과 주파수 기저](07-rope-frequency-ai.md).
- 이 책의 전체 흐름과 선수 개념은 [푸리에 해석 개요](index.md), [1. 복소수, 오일러 공식과 회전 행렬](01-complex-rotation.md), [4. 합성곱 정리와 필터링](04-convolution-theorem.md), [5. 샘플링 정리와 에일리어싱](05-sampling-aliasing.md)에서 이어서 확인할 수 있으며, 선형대수·수치해석 기초는 [선형대수학 개요](../linear-algebra/index.md)와 [수치해석 개요](../numerical-analysis/index.md)와 연결됩니다.
