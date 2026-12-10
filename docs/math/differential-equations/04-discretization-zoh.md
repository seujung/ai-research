---
title: "4. 연속 시스템의 이산화: ZOH와 쌍선형 변환"
tags:
  - math
  - differential-equations
---

# 4. 연속 시스템의 이산화: ZOH와 쌍선형 변환

물리 세계의 동역학과 연속 시간 상태 공간 모델(SSM)은 미분방정식 $\mathbf{x}'(t) = A\mathbf{x}(t) + B\mathbf{u}(t)$ 처럼 **연속적인 시간 $t \in [0, \infty)$** 위에서 정의됩니다. 하지만 컴퓨터 시뮬레이션, 디지털 제어기, 그리고 문장을 토큰(token) 단위로 읽는 딥러닝 시퀀스 모델은 시간을 일정한 간격 $\Delta > 0$ 으로 쪼개어 **이산 시점 $t_k = k\Delta$** 에서만 상태를 갱신할 수 있습니다. 연속 미분방정식을 오차 없이 또는 수치적으로 안정하게 이산 점화식 $\mathbf{x}_{k+1} = \bar{A}\mathbf{x}_k + \bar{B}\mathbf{u}_k$ 로 바꾸는 과정이 바로 **이산화(discretization)** 입니다. 이 장에서는 정확한 적분 해에 기반한 **영차 유지(Zero-Order Hold, ZOH)** 유도와 함께, 대표적인 수치 적분 근사인 **오일러 방법(Euler methods)** 및 **쌍선형 변환(Bilinear / Tustin transform)** 의 원리와 안정성 차이를 살펴봅니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers* — 수치 해법(오일러·사다리꼴 근사) 및 행렬 지수를 이용한 비동차 선형계 해법
    - 공식 무료 PDF 및 웹 교재: <https://www.jirka.org/diffyqs/>

---

## 1. 연속 상태 공간 모델과 이산화의 목표

연속 시간 선형 시불변(LTI) 상태 공간 모델은 상태 벡터 $\mathbf{x}(t) \in \mathbb{R}^N$, 입력 벡터 $\mathbf{u}(t) \in \mathbb{R}^M$, 출력 벡터 $\mathbf{y}(t) \in \mathbb{R}^P$ 에 대하여 다음과 같이 주어집니다.

$$
\mathbf{x}'(t) = A\mathbf{x}(t) + B\mathbf{u}(t), \qquad \mathbf{y}(t) = C\mathbf{x}(t) + D\mathbf{u}(t)
$$

여기서 $A \in \mathbb{R}^{N \times N}$ 은 상태 전이 행렬, $B \in \mathbb{R}^{N \times M}$ 은 입력 행렬, $C \in \mathbb{R}^{P \times N}$ 은 출력 행렬, $D \in \mathbb{R}^{P \times M}$ 은 직달(feedthrough) 행렬입니다([3. 행렬 지수와 상태 천이 행렬](03-matrix-exponential.md)).

[3장](03-matrix-exponential.md)의 매개변수 변환법(variation of parameters)에 따르면, 임의의 시작 시각 $t_0$ 에서 이후 시각 $t$ 까지의 정확한 해석적 해는 다음과 같습니다.

$$
\mathbf{x}(t) = e^{A(t - t_0)}\mathbf{x}(t_0) + \int_{t_0}^{t} e^{A(t - \tau)}\,B\,\mathbf{u}(\tau)\,d\tau
$$

이제 표본화 간격(step size) $\Delta > 0$ 에 대해 이산 시점 $t_k = k\Delta$ ($k = 0, 1, 2, \dots$) 를 잡고, 이 시점에서의 상태와 입력을 각각 $\mathbf{x}_k = \mathbf{x}(t_k)$, $\mathbf{u}_k = \mathbf{u}(t_k)$ 라 표기합시다. 우리의 목표는 연속 시간 적분 식을 다음과 같은 **이산 선형 점화식**으로 변환하는 이산 행렬 $(\bar{A}, \bar{B})$ 를 구하는 것입니다.

$$
\mathbf{x}_{k+1} = \bar{A}\mathbf{x}_k + \bar{B}\mathbf{u}_k, \qquad \mathbf{y}_k = C\mathbf{x}_k + D\mathbf{u}_k
$$

> **인덱스 표기 규약 주의**: 제어공학에서는 구간 $[t_k, t_{k+1})$ 동안 $\mathbf{u}_k$ 를 유지하여 $\mathbf{x}_{k+1} = \bar{A}\mathbf{x}_k + \bar{B}\mathbf{u}_k$ 로 쓰는 경우가 많고, Mamba 등 딥러닝 SSM 문헌에서는 구간 $[t_{k-1}, t_k)$ 동안 $\mathbf{u}_k$ 를 적용한다고 보아 $\mathbf{x}_k = \bar{A}\mathbf{x}_{k-1} + \bar{B}\mathbf{u}_k$, $\mathbf{y}_k = C\mathbf{x}_k$ 로 씁니다. 두 식은 입력 인덱스만 한 칸 평행 이동한 것일 뿐 이산 행렬 $\bar{A}, \bar{B}$ 의 공식은 완전히 동일합니다.

---

## 2. 영차 유지(ZOH) 이산화 유도

디지털-아날로그 변환기(DAC)가 다음 표본이 들어오기 전까지 이전 전압을 일정하게 붙잡아 두듯이, **영차 유지(Zero-Order Hold, ZOH)** 는 한 스텝 구간 $[t_k, t_{k+1})$ 동안 연속 입력 $\mathbf{u}(\tau)$ 가 상수 $\mathbf{u}_k$ 로 유지된다고 가정합니다.

$$
\mathbf{u}(\tau) = \mathbf{u}_k \qquad (\text{for } t_k \le \tau < t_{k+1} = t_k + \Delta)
$$

이 가정 아래에서 위 적분 해를 $t_0 = t_k$, $t = t_{k+1}$ 에 적용하면 정확한 이산 상태 방정식을 얻습니다.

$$
\bar{A} = \exp(\Delta A) = e^{\Delta A}, \qquad \bar{B} = \left(\int_{0}^{\Delta} e^{\tau A}\,d\tau\right) B
$$

특히 행렬 $A$ 가 가역($\det A \neq 0$)일 때는 적분 $\int_0^\Delta e^{\tau A}\,d\tau = A^{-1}(e^{\Delta A} - I)$ 가 성립하므로 $\bar{B}$ 가 닫힌 꼴(closed form)로 간단히 정리됩니다.

$$
\bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}\bigl(\exp(\Delta A) - I\bigr)\,\Delta B = A^{-1}\bigl(e^{\Delta A} - I\bigr)B
$$

이 공식은 ZOH 입력 가정이 성립하는 한 $\Delta$ 가 아무리 크더라도 이산화 오차가 **정확히 0** 인 해석적 이산화입니다.

??? note "수식 배경과 전개: ZOH 적분에서 Ā=exp(ΔA)와 B̄ 유도 및 특이 행렬 A 처리"

    매개변수 변환법 적분식에서 출발하여 $\bar{A}$ 와 $\bar{B}$ 가 어떻게 도출되는지 모든 기호와 중간 단계를 확인해 봅시다.

    여기서 사용하는 각 기호의 뜻은 다음과 같습니다.
    - $\Delta = t_{k+1} - t_k > 0$: 한 이산 스텝의 시간 간격(스텝 크기)
    - $\tau$: 구간 $[t_k, t_{k+1}]$ 안에서 움직이는 원래 적분 변수
    - $s = t_{k+1} - \tau$: 현재 스텝 끝 시각 $t_{k+1}$ 까지 남은 경과 시간을 뜻하는 치환 변수
    - $I$: $N \times N$ 단위 행렬
    - $\exp(\Delta A) = e^{\Delta A} = \sum_{n=0}^{\infty} \frac{\Delta^n A^n}{n!}$: 행렬 지수 함수

    **1단계: 적분 해에 $t_0 = t_k$, $t = t_{k+1} = t_k + \Delta$ 대입**

    $$
    \mathbf{x}_{k+1} = \mathbf{x}(t_k + \Delta) = e^{A\Delta}\mathbf{x}(t_k) + \int_{t_k}^{t_k + \Delta} e^{A(t_k + \Delta - \tau)}\,B\,\mathbf{u}(\tau)\,d\tau
    $$

    **2단계: ZOH 가정($\mathbf{u}(\tau) \equiv \mathbf{u}_k$) 적용**

    $\mathbf{u}_k$ 와 $B$ 는 적분 변수 $\tau$ 에 의존하지 않는 상수이므로 적분 바깥으로 꺼낼 수 있습니다.

    $$
    \mathbf{x}_{k+1} = e^{\Delta A}\mathbf{x}_k + \left(\int_{t_k}^{t_k + \Delta} e^{(t_k + \Delta - \tau)A}\,d\tau\right) B\mathbf{u}_k
    $$

    **3단계: 변수 치환 $s = t_k + \Delta - \tau$**

    $s = t_k + \Delta - \tau$ 로 치환하면 미분소는 $ds = -d\tau$ (즉 $d\tau = -ds$) 이며, 적분 구간은 $\tau = t_k$ 일 때 $s = \Delta$, $\tau = t_k + \Delta$ 일 때 $s = 0$ 이 됩니다.

    $$
    \int_{t_k}^{t_k + \Delta} e^{(t_k + \Delta - \tau)A}\,d\tau = \int_{\Delta}^{0} e^{sA}\,(-ds) = \int_{0}^{\Delta} e^{sA}\,ds
    $$

    따라서 $\bar{A} = e^{\Delta A}$, $\bar{B} = \left(\int_{0}^{\Delta} e^{sA}\,ds\right) B$ 를 얻습니다.

    **4단계: $A$ 가 가역일 때와 특이 행렬($\det A = 0$)일 때의 적분 계산**

    행렬 지수 $e^{sA}$ 의 급수 전개를 항별로 적분하면 행렬 $A$ 의 역행렬 존재 여부와 무관하게 항상 수렴하는 급수를 얻습니다.

    $$
    \int_{0}^{\Delta} e^{sA}\,ds = \int_{0}^{\Delta} \left(\sum_{n=0}^{\infty} \frac{s^n A^n}{n!}\right) ds = \sum_{n=0}^{\infty} \left(\int_{0}^{\Delta} \frac{s^n}{n!}\,ds\right) A^n = \sum_{n=0}^{\infty} \frac{\Delta^{n+1} A^n}{(n+1)!} = \Delta I + \frac{\Delta^2}{2!}A + \frac{\Delta^3}{3!}A^2 + \cdots
    $$

    - 만약 $A$ 가 **가역($\det A \neq 0$)** 이면, 양변에 $A$ 를 곱해 보면 $A \sum_{n=0}^{\infty} \frac{\Delta^{n+1} A^n}{(n+1)!} = \sum_{n=0}^{\infty} \frac{(\Delta A)^{n+1}}{(n+1)!} = e^{\Delta A} - I$ 가 됩니다. 양변 왼쪽에 $A^{-1}$ 을 곱하면 $\int_0^\Delta e^{sA}\,ds = A^{-1}(e^{\Delta A} - I)$ 가 도출됩니다.
    - 만약 $A$ 가 **특이($\det A = 0$)** 라면(예: 순수 적분기 $A = 0$ 또는 고유치 $0$ 을 포함한 행렬), $A^{-1}$ 이 존재하지 않지만 위 급수 $\Delta I + \frac{\Delta^2}{2!}A + \cdots$ 는 여전히 잘 정의됩니다. 특히 $A = 0$ 이면 $\bar{A} = I$, $\bar{B} = \Delta B$ 가 됩니다. 실제 수치 계산에서는 블록 행렬 지수 $\exp\begin{pmatrix} A & B \\ 0 & 0 \end{pmatrix}\Delta = \begin{pmatrix} \bar{A} & \bar{B} \\ 0 & I \end{pmatrix}$ 를 한 번에 계산해 역행렬 문제를 회피하기도 합니다.

### 대각 행렬 $A$ 에 대한 ZOH 단순화

실제 SSM 아키텍처(특히 Mamba 등)처럼 $A = \operatorname{diag}(a_1, \dots, a_N)$ 가 대각 행렬이면 행렬 지수와 역행렬이 각 원소별 스칼라 연산으로 완전히 분리됩니다.

$$
\bar{A}_{ii} = e^{\Delta a_i}, \qquad \bar{B}_i = \frac{e^{\Delta a_i} - 1}{a_i}\,B_i
$$

여기서 $\Delta |a_i|$ 가 매우 작을 때 $e^{\Delta a_i} - 1 \approx \Delta a_i$ 이므로, $\bar{B}_i \approx \frac{\Delta a_i}{a_i} B_i = \Delta B_i$ 로 1차 근사하기도 합니다(이는 $\int_0^\Delta e^{sA}ds = \Delta I + O(\Delta^2)$ 의 첫 항만 취한 것입니다).

---

## 3. 오일러 방법: 전진 오일러와 후진 오일러

일반적인 비대각 행렬 $A \in \mathbb{R}^{N \times N}$ 에 대해 $\exp(\Delta A)$ 를 매 스텝 계산하는 것은 $O(N^3)$ 비용이 들 수 있습니다. 특히 스텝 크기 $\Delta$ 가 입력에 따라 매 토큰마다 바뀐다면 더 가벼운 수치 적분 근사가 필요해집니다([수치해석학](../numerical-analysis/index.md)). 가장 단순한 두 가지 1차 근사가 **전진 오일러(Forward Euler)** 와 **후진 오일러(Backward Euler)** 입니다.

### 전진 오일러 (Forward / Explicit Euler)

미분 계수 $\mathbf{x}'(t_k)$ 를 오른쪽 전진 차분 $\frac{\mathbf{x}_{k+1} - \mathbf{x}_k}{\Delta}$ 로 근사하고 우변을 시작 시점 $t_k$ 에서 평가합니다.

$$
\frac{\mathbf{x}_{k+1} - \mathbf{x}_k}{\Delta} = A\mathbf{x}_k + B\mathbf{u}_k \qquad \Longrightarrow \qquad \mathbf{x}_{k+1} = (I + \Delta A)\mathbf{x}_k + (\Delta B)\mathbf{u}_k
$$

따라서 전진 오일러의 이산 행렬은 다음과 같습니다.

$$
\bar{A}_{\text{FE}} = I + \Delta A, \qquad \bar{B}_{\text{FE}} = \Delta B
$$

이는 ZOH 공식 $e^{\Delta A} = I + \Delta A + \frac{\Delta^2}{2}A^2 + \cdots$ 와 $\int_0^\Delta e^{sA}ds = \Delta I + \frac{\Delta^2}{2}A + \cdots$ 를 $\Delta$ 에 관한 **1차 테일러 다항식**에서 잘라낸 것과 같습니다. 행렬 역연산이 필요 없어 계산이 가장 빠르지만, 치명적인 **안정성 제약**이 있습니다.

연속 시스템의 고유치 $\lambda \in \mathbb{C}$ 가 $\operatorname{Re}(\lambda) < 0$ 을 만족하여 연속 시스템이 안정하더라도, 전진 오일러의 이산 고유치는 $1 + \Delta \lambda$ 가 됩니다. 이산 점화식이 발산하지 않으려면 $|1 + \Delta \lambda| < 1$ 이어야 합니다. 특히 $\lambda = -\alpha < 0$ ($\alpha > 0$) 인 실수 고유치에 대해서는 다음 조건이 강제됩니다.

$$
|1 - \Delta \alpha| < 1 \qquad \Longleftrightarrow \qquad 0 < \Delta < \frac{2}{\alpha}
$$

스텝 크기 $\Delta$ 가 $\frac{2}{\alpha}$ 를 넘는 순간 원래는 감쇠해야 할 안정한 연속 시스템이 이산 영역에서는 부호가 뒤집히며 지수적으로 폭발합니다.

### 후진 오일러 (Backward / Implicit Euler)

이번에는 미분 차분을 유지하되 우변을 다음 시점 $t_{k+1}$ 에서 평가합니다.

$$
\frac{\mathbf{x}_{k+1} - \mathbf{x}_k}{\Delta} = A\mathbf{x}_{k+1} + B\mathbf{u}_{k+1} \qquad \Longrightarrow \qquad (I - \Delta A)\mathbf{x}_{k+1} = \mathbf{x}_k + \Delta B\mathbf{u}_{k+1}
$$

양변 왼쪽에 $(I - \Delta A)^{-1}$ 을 곱하면 다음 이산 모델을 얻습니다.

$$
\bar{A}_{\text{BE}} = (I - \Delta A)^{-1}, \qquad \bar{B}_{\text{BE}} = (I - \Delta A)^{-1}\Delta B
$$

후진 오일러의 이산 고유치는 $\frac{1}{1 - \Delta \lambda}$ 입니다. 연속 고유치가 $\operatorname{Re}(\lambda) < 0$ 이고 $\Delta > 0$ 이면 $\operatorname{Re}(1 - \Delta \lambda) = 1 - \Delta\operatorname{Re}(\lambda) > 1$ 이므로 분모의 크기가 항상 $1$ 보다 큽니다.

$$
\left|\frac{1}{1 - \Delta \lambda}\right| < 1 \qquad (\forall\,\Delta > 0,\;\operatorname{Re}(\lambda) < 0)
$$

즉, 후진 오일러는 $\Delta$ 의 크기에 상관없이 안정성을 잃지 않는 **무조건 A-안정(unconditionally A-stable)** 기법입니다. 그러나 두 오일러 방법 모두 국소 절단 오차가 $O(\Delta^2)$, 전역 오차가 $O(\Delta)$ 인 **1차 정확도** 방법이며, 특히 후진 오일러는 진동 모드의 진폭을 과도하게 깎아 먹는 **수치적 과감쇠(numerical over-damping)** 성향이 강합니다.

---

## 4. 쌍선형 변환(Bilinear Transform / Tustin's Method)

전진 오일러는 $\Delta$ 가 크면 발산하고, 후진 오일러는 안정하지만 진동까지 지나치게 감쇠시킵니다. ZOH처럼 정확한 행렬 지수를 쓰지 않으면서도 **2차 정확도($O(\Delta^2)$)** 와 **완벽한 안정성 보존**을 동시에 얻는 방법이 바로 **쌍선형 변환(bilinear transform)** 이며, 제어공학에서는 **터스틴 방법(Tustin's method)** 또는 수치해석의 **사다리꼴 법칙(trapezoidal rule)** 이라 부릅니다.

연속 미분방정식의 양변을 $[t_k, t_{k+1}]$ 구간에서 적분한 뒤, 우변의 적분을 양 끝점 값의 평균(사다리꼴 면적)으로 근사합니다.

$$
\mathbf{x}_{k+1} - \mathbf{x}_k = \int_{t_k}^{t_{k+1}} \bigl(A\mathbf{x}(t) + B\mathbf{u}(t)\bigr)\,dt \approx \frac{\Delta}{2}\bigl[(A\mathbf{x}_k + B\mathbf{u}_k) + (A\mathbf{x}_{k+1} + B\mathbf{u}_{k+1})\bigr]
$$

$\mathbf{x}_{k+1}$ 항을 좌변으로, $\mathbf{x}_k$ 항을 우변으로 모으면 다음과 같습니다.

$$
\left(I - \frac{\Delta}{2}A\right)\mathbf{x}_{k+1} = \left(I + \frac{\Delta}{2}A\right)\mathbf{x}_k + \frac{\Delta}{2}B(\mathbf{u}_k + \mathbf{u}_{k+1})
$$

여기서 스텝 구간 동안 입력을 일정하게 취급($\frac{\mathbf{u}_k + \mathbf{u}_{k+1}}{2} \to \mathbf{u}_k$)하는 **일반화 쌍선형 변환(Generalized Bilinear Transform, S4 표준 형태)** 으로 정리하면 다음과 같습니다.

$$
\bar{A}_{\text{GBL}} = \left(I - \frac{\Delta}{2}A\right)^{-1}\left(I + \frac{\Delta}{2}A\right), \qquad \bar{B}_{\text{GBL}} = \left(I - \frac{\Delta}{2}A\right)^{-1}\Delta B
$$

왜 이 식을 "쌍선형"이라 부를까요? 연산자 $z = \Delta A$ 에 대해 $\bar{A} = (I - \frac{1}{2}z)^{-1}(I + \frac{1}{2}z)$ 가 분자와 분모 모두 $z$ 에 관한 1차 선형식인 **케일리 변환(Cayley transform)** 형태를 띠기 때문입니다.

??? note "수식 배경과 전개: 쌍선형 변환의 파데(Padé) 근사와 안정성 보존 증명"

    쌍선형 변환이 왜 ZOH 행렬 지수 $e^{\Delta A}$ 를 정밀하게 근사하면서도 안정성 경계를 정확히 보존하는지 두 단계로 확인해 봅시다.

    여기서 사용하는 각 기호의 뜻은 다음과 같습니다.
    - $z = \Delta \lambda \in \mathbb{C}$: 연속 고윳값 $\lambda$ 에 스텝 크기 $\Delta > 0$ 를 곱한 무차원 복소수
    - $w \in \mathbb{C}$: 이산화 후 얻어지는 이산 고윳값($\bar{A}$ 의 고윳값)
    - $\operatorname{Re}(z)$: 복소수 $z$ 의 실수부

    **1단계: $e^z$ 의 $[1/1]$-파데(Padé) 근사와 2차 정확도**

    스칼라 $z$ 에 대해 쌍선형 변환 사상 $w(z) = \frac{1 + z/2}{1 - z/2}$ 을 $|z| < 2$ 범위에서 등비급수로 전개하면 다음과 같습니다.

    $$
    \frac{1 + z/2}{1 - z/2} = \left(1 + \frac{z}{2}\right)\left(1 + \frac{z}{2} + \frac{z^2}{4} + \frac{z^3}{8} + \cdots\right) = 1 + z + \frac{1}{2}z^2 + \frac{1}{4}z^3 + \cdots
    $$

    이를 지수 함수의 테일러 급수 $e^z = 1 + z + \frac{1}{2}z^2 + \frac{1}{6}z^3 + \cdots$ 와 비교해 봅시다.
    - 전진 오일러 $1 + z$: $z$ 의 1차 항까지만 일치 → 오차 $O(z^2)$
    - 후진 오일러 $\frac{1}{1-z} = 1 + z + z^2 + \cdots$: $z$ 의 1차 항까지만 일치 → 오차 $O(z^2)$
    - **쌍선형 변환 $\frac{1 + z/2}{1 - z/2}$**: **$z^2$ 항($\frac{1}{2}z^2$)까지 정확히 일치** → 한 스텝 오차 $O(\Delta^3)$, 전역 오차 $O(\Delta^2)$

    이처럼 분자 1차, 분모 1차 유리함수로 $e^z$ 를 2차 항까지 가장 잘 근사하는 식이 바로 $[1/1]$-파데 근사입니다.

    **2단계: 복소 좌반평면($\operatorname{Re}(z) < 0$)에서 단위원 내부($|w| < 1$)로의 일대일 사상 증명**

    이산 고윳값의 크기 제곱 $|w|^2$ 을 직접 전개해 봅시다. $z = x + iy$ ($x = \operatorname{Re}(z)$, $y = \operatorname{Im}(z)$) 라 두면:

    $$
    |w|^2 = \left|\frac{1 + \frac{x + iy}{2}}{1 - \frac{x + iy}{2}}\right|^2 = \frac{\left(1 + \frac{x}{2}\right)^2 + \left(\frac{y}{2}\right)^2}{\left(1 - \frac{x}{2}\right)^2 + \left(\frac{y}{2}\right)^2}
    $$

    분자에서 분모를 빼면 아주 깔끔한 항등식이 나옵니다.

    $$
    \left[\left(1 + \frac{x}{2}\right)^2 + \frac{y^2}{4}\right] - \left[\left(1 - \frac{x}{2}\right)^2 + \frac{y^2}{4}\right] = \left(1 + x + \frac{x^2}{4}\right) - \left(1 - x + \frac{x^2}{4}\right) = 2x = 2\operatorname{Re}(z)
    $$

    따라서 다음의 완벽한 동치 관계가 성립합니다.
    - $\operatorname{Re}(z) < 0$ (연속 시스템 안정) $\iff$ 분자 $<$ 분모 $\iff |w| < 1$ (이산 시스템 점근 안정)
    - $\operatorname{Re}(z) = 0$ (순수 진동, 비감쇠) $\iff$ 분자 $=$ 분모 $\iff |w| = 1$ (이산 시스템에서도 진폭 보존!)
    - $\operatorname{Re}(z) > 0$ (불안정) $\iff$ 분자 $>$ 분모 $\iff |w| > 1$ (이산 시스템도 불안정)

    후진 오일러가 허수축($\operatorname{Re}(z)=0$)을 단위원 안쪽($|w| < 1$)으로 밀어 넣어 진동을 감쇠시켜 버리는 것과 달리, 쌍선형 변환은 **허수축을 정확히 단위원 둘레($|w| = 1$)로 매핑**하므로 에너지 보존(진동) 성질까지 훼손하지 않습니다.

<figure markdown>
![전진 오일러, 후진 오일러, 쌍선형 변환의 안정 영역](images/04-stability-regions.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 이산화 방법별 안정 영역</span>

$z = \Delta\lambda$ 평면에서 이산 고윳값의 크기가 $1$ 보다 작은 영역을 칠했습니다. 전진 오일러는 중심 $-1$, 반지름 $1$ 인 원 안에서만 안정합니다. 후진 오일러의 안정 영역은 좌반평면 전체를 포함하고, 쌍선형 변환과 ZOH 의 안정 영역은 좌반평면과 일치합니다. 검은 점 $z = -1$ 과 가위표 $z = -2.4$ 는 5절 예제 1, 파란 마름모 $z = \pm 0.5i$ 는 예제 2의 값입니다.
</figcaption>
</figure>

### 주파수 왜곡(Frequency Warping)

쌍선형 변환에도 한 가지 특유의 현상이 있습니다. 순수 허수 연속 주파수 $s = i\omega_c$ 를 이산 주파수 $z = e^{i\omega_d \Delta}$ 와 연결해 보면(단, $z = \frac{1 + s\Delta/2}{1 - s\Delta/2}$ 를 역으로 풀면 $s = \frac{2}{\Delta}\frac{z-1}{z+1}$):

$$
i\omega_c = \frac{2}{\Delta}\frac{e^{i\omega_d \Delta} - 1}{e^{i\omega_d \Delta} + 1} = \frac{2}{\Delta}\frac{e^{i\omega_d \Delta/2} - e^{-i\omega_d \Delta/2}}{e^{i\omega_d \Delta/2} + e^{-i\omega_d \Delta/2}} = i\frac{2}{\Delta}\tan\left(\frac{\omega_d \Delta}{2}\right)
$$

즉, 연속 주파수 $\omega_c \in (-\infty, \infty)$ 전체가 유한한 이산 나이퀴스트 구간 $\omega_d \in (-\frac{\pi}{\Delta}, \frac{\pi}{\Delta})$ 안으로 비선형적으로 압축(warping)됩니다([푸리에 해석](../fourier-analysis/index.md)). 저주파($\omega_d \Delta \ll 1$)에서는 $\tan(\theta) \approx \theta$ 이므로 $\omega_c \approx \omega_d$ 로 거의 왜곡이 없지만, 나이퀴스트 주파수 근처의 고주파 대역에서는 주파수 축이 크게 압축됩니다.

---

## 5. 구체적 수치 예제

### 예제 1: 1계 선형 시스템에서 ZOH, 오일러, 쌍선형 변환의 정량 비교

다음과 같은 1계 연속 시간 스칼라 시스템($N=1$)을 생각해 봅시다.

$$
x'(t) = -2x(t) + 4u(t), \qquad x(0) = 1
$$

여기서 $A = -2$, $B = 4$ 이며, 구간 $t \ge 0$ 에서 상수 입력 $u(t) \equiv 1$ 이 인가된다고 합시다. 먼저 연속 시간 정확한 해는 $x(t) = 2 - e^{-2t}$ 입니다. 스텝 크기 **$\Delta = 0.5$** 에서 첫 스텝 $x_1 \approx x(0.5)$ 를 네 가지 방법으로 직접 계산하고 비교해 봅시다. ($x(0.5) = 2 - e^{-1} \approx 2 - 0.367879 = 1.632121$)

1. **ZOH (정확한 이산화)**:
   - $\bar{A}_{\text{ZOH}} = e^{\Delta A} = e^{0.5 \times (-2)} = e^{-1} \approx 0.367879$
   - $\bar{B}_{\text{ZOH}} = A^{-1}(e^{\Delta A} - 1)B = \frac{e^{-1} - 1}{-2}\times 4 = 2(1 - e^{-1}) \approx 1.264241$
   - 결과: $x_1 = 0.367879(1) + 1.264241(1) = \mathbf{1.632121}$ (**오차 $0.000000$**)

2. **전진 오일러 (Forward Euler)**:
   - $\bar{A}_{\text{FE}} = 1 + \Delta A = 1 + 0.5(-2) = 0.000000$
   - $\bar{B}_{\text{FE}} = \Delta B = 0.5 \times 4 = 2.000000$
   - 결과: $x_1 = 0(1) + 2(1) = \mathbf{2.000000}$ (오차 $+0.367879$, 시작 기울기만으로 선형 외삽해 과도하게 점프)
   - **만약 스텝 크기를 $\Delta = 1.2$ 로 키우면?** 안정성 한계 $\frac{2}{\alpha} = \frac{2}{2} = 1.0$ 을 초과하므로 $\bar{A}_{\text{FE}} = 1 + 1.2(-2) = -1.4$ 가 되어 $|\bar{A}_{\text{FE}}| = 1.4 > 1$ 로 진동 발산합니다!

3. **후진 오일러 (Backward Euler)**:
   - $\bar{A}_{\text{BE}} = \frac{1}{1 - \Delta A} = \frac{1}{1 - 0.5(-2)} = \frac{1}{2} = 0.500000$
   - $\bar{B}_{\text{BE}} = \frac{\Delta B}{1 - \Delta A} = \frac{2}{2} = 1.000000$
   - 결과: $x_1 = 0.5(1) + 1.0(1) = \mathbf{1.500000}$ (오차 $-0.132121$, 상대적으로 보수적인 감쇠)

4. **쌍선형 변환 (Bilinear / Tustin)**:
   - $\bar{A}_{\text{GBL}} = \frac{1 + \frac{\Delta}{2}A}{1 - \frac{\Delta}{2}A} = \frac{1 + 0.25(-2)}{1 - 0.25(-2)} = \frac{0.5}{1.5} = \frac{1}{3} \approx 0.333333$
   - $\bar{B}_{\text{GBL}} = \frac{\Delta B}{1 - \frac{\Delta}{2}A} = \frac{2}{1.5} = \frac{4}{3} \approx 1.333333$
   - 결과: $x_1 = \frac{1}{3}(1) + \frac{4}{3}(1) = \frac{5}{3} \approx \mathbf{1.666667}$ (오차 $+0.034546$ — 전진 오일러 오차의 $\frac{1}{10}$ 이하, 후진 오일러 오차의 약 $\frac{1}{4}$ 수준!)

<figure markdown>
![1계 시스템에서 네 이산화 방법의 궤적](images/04-scalar-comparison.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 예제 1의 이산 궤적 비교</span>

왼쪽은 $\Delta = 0.5$ 일 때 네 방법의 값입니다. ZOH 는 연속 해 위에 놓이고, 전진 오일러는 첫 스텝에 $2$ 로 뛰며, 후진 오일러는 연속 해 아래에서 따라갑니다. 오른쪽은 $\Delta = 1.2$ 로 키운 경우입니다. 전진 오일러는 $\bar{A} = -1.4$ 가 되어 정상 상태 $2$ 를 중심으로 부호를 바꾸며 멀어집니다.
</figcaption>
</figure>

---

### 예제 2: 비감쇠 $2\times 2$ 회전 시스템의 에너지(노름) 보존 비교

순수 진동(비감쇠 조화 진동자) 시스템 $\mathbf{x}'(t) = A\mathbf{x}(t)$ 에서 행렬 $A$ 와 스텝 크기 $\Delta = 0.5$ 가 다음과 같다고 합시다.

$$
A = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}, \qquad \Delta = 0.5
$$

$A$ 의 고윳값은 $\pm i$ (순허수, $\operatorname{Re}(\lambda) = 0$) 이므로 정확한 상태 노름 $\|\mathbf{x}(t)\|_2$ 은 시간에 따라 변하지 않고 항상 일정해야 합니다. 각 방법으로 구한 이산 전이 행렬 $\bar{A}$ 의 고윳값 크기 $|\mu|$ 를 계산해 봅시다.

??? note "수식 배경과 전개: 2×2 회전 시스템에서 각 이산화 기법의 고유치와 노름 보존 계산"

    행렬 $A = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}$ 은 $A^2 = -I$ 를 만족하므로 모든 행렬 연산을 대수적으로 간단히 닫을 수 있습니다.

    **1. ZOH (행렬 지수)**: $\exp(\Delta A) = \begin{pmatrix} \cos\Delta & \sin\Delta \\ -\sin\Delta & \cos\Delta \end{pmatrix}$
    - $\Delta = 0.5$ 일 때 $\bar{A}_{\text{ZOH}} \approx \begin{pmatrix} 0.87758 & 0.47943 \\ -0.47943 & 0.87758 \end{pmatrix}$
    - 고윳값: $e^{\pm i 0.5}$, 크기 $|\mu| = \sqrt{\cos^2(0.5) + \sin^2(0.5)} = \mathbf{1.0000}$ (에너지 완벽 보존)

    **2. 전진 오일러**: $\bar{A}_{\text{FE}} = I + 0.5A = \begin{pmatrix} 1 & 0.5 \\ -0.5 & 1 \end{pmatrix}$
    - 고윳값: $\mu = 1 \pm 0.5i$
    - 크기: $|\mu| = \sqrt{1^2 + 0.5^2} = \sqrt{1.25} \approx \mathbf{1.1180} > 1$
    - 매 스텝 상태 벡터의 길이가 약 $11.8\%$ 씩 불어나며 결국 무한대로 발산합니다!

    **3. 후진 오일러**: $\bar{A}_{\text{BE}} = (I - 0.5A)^{-1} = \begin{pmatrix} 1 & -0.5 \\ 0.5 & 1 \end{pmatrix}^{-1} = \frac{1}{1.25}\begin{pmatrix} 1 & 0.5 \\ -0.5 & 1 \end{pmatrix} = \begin{pmatrix} 0.8 & 0.4 \\ -0.4 & 0.8 \end{pmatrix}$
    - 고윳값: $\mu = \frac{1}{1 \mp 0.5i} = 0.8 \pm 0.4i$
    - 크기: $|\mu| = \sqrt{0.8^2 + 0.4^2} = \sqrt{0.8} \approx \mathbf{0.8944} < 1$
    - 발산하지는 않지만 매 스텝 에너지가 $20\%$ 씩 깎여 빠르게 $0$ 으로 죽어버립니다.

    **4. 쌍선형 변환**: $\bar{A}_{\text{GBL}} = (I - 0.25A)^{-1}(I + 0.25A) = \frac{1}{1 + 0.0625}\begin{pmatrix} 1 & 0.25 \\ -0.25 & 1 \end{pmatrix}^2 = \frac{1}{1.0625}\begin{pmatrix} 0.9375 & 0.5 \\ -0.5 & 0.9375 \end{pmatrix} \approx \begin{pmatrix} 0.88235 & 0.47059 \\ -0.47059 & 0.88235 \end{pmatrix}$
    - 고윳값: $\mu = \frac{1 \pm 0.25i}{1 \mp 0.25i}$
    - 크기: $|\mu| = \frac{\sqrt{1 + 0.25^2}}{\sqrt{1 + 0.25^2}} = \mathbf{1.0000}$ (정확히 직교 회전 행렬!)

이 예제는 왜 S4가 순허수에 가까운 장기 기억(HiPPO) 고유모드를 다루면서 전진/후진 오일러 대신 **쌍선형 변환** 을 선택했는지 한눈에 보여 줍니다.

<figure markdown>
![회전 시스템에서 네 이산화 방법의 궤적과 노름](images/04-rotation-norm.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 회전 시스템에서의 노름 변화</span>

초기 상태 $(1, 0)^\top$ 에서 $\Delta = 0.5$ 로 12 스텝을 진행했습니다. 전진 오일러는 스텝마다 노름이 $1.1180$ 배가 되어 12 스텝 뒤 $3.81$ 이 됩니다. 후진 오일러는 $0.8944$ 배씩 줄어 $0.26$ 이 됩니다. ZOH 와 쌍선형 변환은 단위원 위에 머뭅니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **S4(쌍선형 변환)에서 Mamba(ZOH + 입력 의존 $\Delta_t$)로의 진화**: 초기 구조화된 상태 공간 모델인 **S4**는 비대각 DPLR(Diagonal Plus Low-Rank) 구조의 HiPPO 행렬 $A$ 에 대해 행렬 지수를 직접 계산하기 어렵기 때문에 역행렬 구조를 깔끔하게 살릴 수 있는 **쌍선형 변환** 을 표준 이산화로 채택했습니다. 반면 **[Mamba 계열 모델](../../llm-models/nvidia-mamba.md)** 은 $A$ 를 음의 실수 대각 행렬($A = -\exp(\dots) \prec 0$)로 단순화하여 ZOH 공식 $\bar{A}_t = \exp(\Delta_t A)$, $\bar{B}_t \approx \Delta_t B_t$ 를 요소별(elementwise) 스칼라 연산만으로 고속 계산합니다([7. 상태 공간 모델(SSM)과 Mamba의 수학](07-ssm-mamba-ai.md)).
- **선택적 스텝 크기 $\Delta_t$ 와 순환 망각 게이트**: Mamba에서 스텝 크기 $\Delta_t = \mathrm{softplus}(\text{Linear}(x_t))$ 를 토큰 입력 $x_t$ 의 함수로 만들면, $\bar{A}_t = \exp(\Delta_t A) \in (0, 1)$ 는 사실상 **연속 시간 미분방정식에서 유도된 망각 게이트(forget gate)** 가 됩니다. $\Delta_t \to 0$ 이면 $\bar{A}_t \to 1$ 이 되어 현재 토큰을 무시하고 과거 상태를 유지하며, $\Delta_t \to \infty$ 이면 $\bar{A}_t \to 0$ 이 되어 과거 문맥을 지우고 새 입력에 집중합니다. 이는 [순환 신경망(RNN)](../../ai/d2l/06-rnn.md)의 LSTM/GRU 게이트, 그리고 [선형 어텐션](../../ai/attention/07-linear-attention.md) 및 [KDA(Kimi Delta Attention)](../../ai/attention/09-kda.md)의 지수 감쇠 항과 동일한 수학적 계보에 있습니다.
- **경사하강법의 학습률 상한 = 전진 오일러 안정성 조건**: 손실 함수 $L(\theta)$ 를 최소화하는 연속 경사 흐름(gradient flow) $\theta'(t) = -\nabla L(\theta(t))$ 에 스텝 크기 $\eta$ 로 **전진 오일러 이산화**를 적용하면 표준 경사하강법 $\theta_{k+1} = \theta_k - \eta \nabla L(\theta_k)$ 가 됩니다([최적화와 학습 동역학](../../ai/d2l/09-optimization.md)). 헤시안 최대 고윳값이 $\lambda_{\max}$ 일 때 수렴 안정 조건 $\eta < \frac{2}{\lambda_{\max}}$ 은 위에서 유도한 전진 오일러 안정성 한계 $\Delta < \frac{2}{\alpha}$ 와 정확히 같은 식이며, [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 같은 적응형 옵티마이저는 곡률에 따라 유효 스텝 크기 $\Delta$ 를 조절하는 기법으로 이해할 수 있습니다.

---

## 정리

| 이산화 기법 | 이산 행렬 $\bar{A}$ | 이산 입력 $\bar{B}$ | 정확도 차수 | 안정성 보존 ($\operatorname{Re}(\lambda) < 0$) | 주요 특징과 용도 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **영차 유지 (ZOH)** | $\exp(\Delta A)$ | $A^{-1}(e^{\Delta A} - I)B$ | **정확 (오차 $0$)** (상수 입력 시) | 완벽 보존 | Mamba($A$ 대각화)의 핵심 이산화 |
| **전진 오일러 (FE)** | $I + \Delta A$ | $\Delta B$ | 1차 ($O(\Delta)$) | 조건부 안정 ($\Delta$ 제한) | 가장 단순, 경사하강법과 동치 |
| **후진 오일러 (BE)** | $(I - \Delta A)^{-1}$ | $(I - \Delta A)^{-1}\Delta B$ | 1차 ($O(\Delta)$) | 무조건 안정 (과감쇠) | 뻣뻣한(stiff) 미분방정식에 강함 |
| **쌍선형 (Tustin)** | $(I - \frac{\Delta}{2}A)^{-1}(I + \frac{\Delta}{2}A)$ | $(I - \frac{\Delta}{2}A)^{-1}\Delta B$ | 2차 ($O(\Delta^2)$) | **완벽 보존** ($\operatorname{Re}(s)<0 \leftrightarrow |z|<1$) | S4 및 디지털 필터 표준, 주파수 왜곡 |

- 행렬 지수 $\exp(\Delta A)$ 의 정의와 매개변수 변환법 적분 해의 기초는 앞 장인 [3. 행렬 지수와 상태 천이 행렬](03-matrix-exponential.md)을 참고하십시오.
- 쌍선형 변환이 복소 평면의 좌반평면을 단위원 내부로 사상한다는 사실은 다음 장 [5. 라플라스 변환과 전달 함수](05-laplace-transfer.md)에서 배우는 연속 극점과 안정성 이론을 이산 영역($z$-변환)으로 직접 연결해 줍니다.
- 이산화 기법이 실제 현대 시퀀스 모델(S4, Mamba)에서 어떻게 병렬 스캔과 합성곱 커널로 구현되는지는 [7. 상태 공간 모델(SSM)과 Mamba의 수학](07-ssm-mamba-ai.md)에서 종합합니다.
