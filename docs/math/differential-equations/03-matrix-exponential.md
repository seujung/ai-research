---
title: 3. 행렬 지수와 상태 천이 행렬
tags:
  - math
  - differential-equations
---

# 3. 행렬 지수와 상태 천이 행렬

[1장](01-first-order-ode.md)의 스칼라 방정식 $x'(t) = ax(t)$ 는 초기값 $x(0)$ 에서 $x(t) = e^{at}x(0)$ 라는 단 하나의 지수 함수로 풀렸습니다. 그렇다면 [2장](02-linear-ode-systems.md)에서 다룬 $n$ 차원 행렬 방정식 $\mathbf{x}'(t) = A\mathbf{x}(t)$ 역시 대각화 가능 여부나 중근·결함 여부에 상관없이 똑같이 $\mathbf{x}(t) = e^{At}\mathbf{x}(0)$ 처럼 쓸 수 없을까요?

놀랍게도 스칼라 지수 함수의 테일러 급수 $e^{z} = \sum_{k=0}^\infty \frac{z^k}{k!}$ 에 스칼라 대신 정방행렬 $At$ 를 그대로 넣은 **행렬 지수(matrix exponential)** $e^{At}$ 는 모든 $A \in \mathbb{R}^{n \times n}$ 와 모든 $t \in \mathbb{R}$ 에서 항상 수렴하며, 미분하면 $\frac{d}{dt}e^{At} = A e^{At}$ 를 정확히 만족합니다. 더 나아가 행렬 지수는 초기 시각 $t_0$ 의 상태를 현재 시각 $t$ 로 보내는 **상태 천이 행렬(state transition matrix)** $\Phi(t, t_0) = e^{A(t - t_0)}$ 의 역할을 하며, 외부 입력 $\mathbf{f}(t)$ 가 가해지는 비동차 계의 해를 적분 형태로 닫아 주는 **변분 상수 공식(variation of parameters)** 의 핵심 열쇠가 됩니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers* — Chapter 3 (3.8 Matrix exponentials, 3.9 Nonhomogeneous systems) (공식 무료 PDF 및 웹북: <https://www.jirka.org/diffyqs/>)

---

## 1. 행렬 지수 $\exp(At)$ 의 정의와 기본 성질

### 1.1 멱급수 정의와 절대 수렴성

정방행렬 $A \in \mathbb{R}^{n \times n}$ (또는 $\mathbb{C}^{n \times n}$) 과 스칼라 $t \in \mathbb{R}$ 에 대하여 **행렬 지수(matrix exponential)** $e^{At}$ 또는 $\exp(At)$ 는 다음과 같은 무한 행렬 급수로 정의됩니다.

$$
e^{At} = \exp(At) := \sum_{k=0}^{\infty} \frac{(At)^k}{k!} = I + t A + \frac{t^2}{2!} A^2 + \frac{t^3}{3!} A^3 + \cdots
$$

여기서 $A^0 = I$ (단위행렬)로 약속합니다. [실해석학](../real-analysis/index.md)과 [선형대수학](../linear-algebra/index.md)의 연산자 노름 $\|\cdot\|$ (하위 곱셈성 $\|AB\| \le \|A\|\|B\|$ 만족)을 쓰면 각 항의 노름은 $\left\|\frac{t^k A^k}{k!}\right\| \le \frac{(|t|\|A\|)^k}{k!}$ 로 유계이므로, 바이어슈트라스 M-판정법에 의해 이 급수는 모든 유한 구간 $t \in [-T, T]$ 에서 균등·절대 수렴합니다.

$$
\|e^{At}\| \le \sum_{k=0}^{\infty} \frac{(|t|\,\|A\|)^k}{k!} = e^{|t|\,\|A\|}
$$

### 1.2 핵심 미분 성질과 대수적 항등식

스칼라 지수 함수 $e^{at}$ 의 성질 중 행렬로 그대로 넘어오는 것과, **행렬 곱셈의 비가환성($AB \neq BA$)** 때문에 깨지는 것을 명확히 구별해야 합니다.

| 성질 | 수식 | 성립 조건 |
| :--- | :--- | :--- |
| **초기값(영점)** | $e^{A \cdot 0} = I$ | 모든 정방행렬 $A$ |
| **시간 미분** | $\dfrac{d}{dt}e^{At} = A\,e^{At} = e^{At}\,A$ | 모든 $A$ (항상 $A$ 와 $e^{At}$ 는 가환) |
| **지수 법칙 (같은 행렬)** | $e^{A(t+s)} = e^{At}\,e^{As}$ | 모든 $A$ 와 모든 $t, s \in \mathbb{R}$ |
| **가역성** | $\big(e^{At}\big)^{-1} = e^{-At},\quad \det(e^{At}) = e^{\operatorname{tr}(A)t} > 0$ | 모든 $A$ (행렬 지수는 언제나 가역) |
| **닮음 불변성** | $A = P B P^{-1} \implies e^{At} = P\,e^{Bt}\,P^{-1}$ | 임의의 가역 행렬 $P$ |
| **두 행렬 합의 지수** | $e^{(A+B)t} = e^{At}\,e^{Bt}$ | **$AB = BA$ 일 때 보장** (일반적으로 불성립) |

특히 $\det(e^{At}) = e^{\operatorname{tr}(A)t}$ 는 **리우빌-아벨 공식(Liouville's formula)** 의 특수한 경우로, 어떤 상태 행렬 $A$ 를 넣더라도 $e^{At}$ 는 절대 특이(singular) 행렬이 되지 않음을 뜻합니다.

??? note "수식 배경과 전개: 행렬 지수의 항별 미분과 비가환성 주의"

    행렬 지수 $e^{At}$ 가 실제로 동차 미분방정식의 해 행렬이 되는 이유와, 왜 $e^{A+B} \neq e^A e^B$ 인지를 급수 항 전개를 통해 확인합니다.

    **1단계: 멱급수의 항별 미분**

    급수 $\sum_{k=0}^\infty \frac{t^k}{k!} A^k$ 는 임의의 유계 닫힌 구간에서 균등 수렴하며, 각 항의 도함수 급수 역시 균등 수렴하므로 항별 미분이 정당화됩니다. 상수항 $k = 0$ ($I$) 은 미분하면 $0$ 이 되므로 합은 $k = 1$ 부터 시작합니다.

    $$
    \frac{d}{dt}\left(\sum_{k=0}^{\infty} \frac{t^k}{k!} A^k\right) = \sum_{k=1}^{\infty} \frac{k\,t^{k-1}}{k!} A^k = \sum_{k=1}^{\infty} \frac{t^{k-1}}{(k-1)!} A^k
    $$

    인덱스를 $m = k - 1$ ($m = 0, 1, 2, \dots$) 로 치환하면 $A^{m+1} = A \cdot A^m = A^m \cdot A$ 로 $A$ 를 왼쪽 또는 오른쪽으로 모두 묶어 낼 수 있습니다.

    $$
    \sum_{m=0}^{\infty} \frac{t^m}{m!} A^{m+1} = A\left(\sum_{m=0}^{\infty} \frac{t^m}{m!} A^m\right) = A\,e^{At} = \left(\sum_{m=0}^{\infty} \frac{t^m}{m!} A^m\right)A = e^{At}\,A
    $$

    따라서 $e^{At}$ 의 각 열을 $\mathbf{x}(0)$ 에 곱한 $\mathbf{x}(t) = e^{At}\mathbf{x}(0)$ 는 $\mathbf{x}'(t) = A e^{At}\mathbf{x}(0) = A\mathbf{x}(t)$ 와 $\mathbf{x}(0) = I\mathbf{x}(0) = \mathbf{x}(0)$ 을 동시에 만족하는 유일한 해가 됩니다.

    **2단계: 왜 $e^{A+B}$ 와 $e^A e^B$ 가 다른가?**

    $e^{A+B}$ 와 $e^A e^B$ 를 각각 $2$ 차 항까지 전개해 봅시다.

    $$
    e^{A+B} = I + (A+B) + \frac{1}{2}(A+B)^2 + \cdots = I + A + B + \frac{1}{2}\big(A^2 + AB + BA + B^2\big) + \cdots
    $$

    반면 두 급수의 곱 $e^A e^B$ 를 $2$ 차 항까지 전개하면 순서가 고정된 $AB$ 만 등장합니다.

    $$
    e^A e^B = \left(I + A + \frac{1}{2}A^2 + \cdots\right)\left(I + B + \frac{1}{2}B^2 + \cdots\right) = I + A + B + \frac{1}{2}A^2 + AB + \frac{1}{2}B^2 + \cdots
    $$

    두 식의 차이를 빼 보면 교환자(commutator) $[A, B] := AB - BA$ 가 남습니다.

    $$
    e^A e^B - e^{A+B} = \frac{1}{2}(AB - BA) + \cdots = \frac{1}{2}[A, B] + \cdots
    $$

    따라서 $AB = BA$ (가환)이면 모든 차수의 이항전개 $(A+B)^k = \sum_{j=0}^k \binom{k}{j} A^j B^{k-j}$ 가 스칼라와 똑같이 성립해 $e^{A+B} = e^A e^B$ 가 되지만, 비가환일 때는 일반적으로 $e^{A+B} \neq e^A e^B$ 입니다.

---

## 2. 행렬 지수 $e^{At}$ 의 구체적 계산 방법

정의식 $\sum_{k=0}^\infty \frac{(At)^k}{k!}$ 은 이론에는 완벽하지만, 일반적인 행렬 $A$ 의 거듭제곱 $A^k$ 를 무한히 구해 더할 수는 없습니다. 실전에서는 $A$ 의 대수적 구조에 따라 다음 세 가지 방법을 주로 씁니다.

### 2.1 대각화 가능한 행렬 ($A = P\Lambda P^{-1}$)

[2장](02-linear-ode-systems.md)에서 본 것처럼 $A$ 가 $n$ 개의 선형 독립 고유벡터를 가져 $A = P\Lambda P^{-1}$ ($\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$) 로 대각화되면, $(P\Lambda P^{-1})^k = P \Lambda^k P^{-1}$ 이므로 급수 계산이 대각 원소 각각의 스칼라 지수로 붕괴합니다.

$$
e^{At} = P\,e^{\Lambda t}\,P^{-1} = P \begin{pmatrix} e^{\lambda_1 t} & & 0 \\ & \ddots & \\ 0 & & e^{\lambda_n t} \end{pmatrix} P^{-1}
$$

### 2.2 조르당 블록과 멱영(Nilpotent) 분해

$A$ 가 중근 고윳값을 갖는 결함 행렬이라 대각화가 불가능할 때는 $A = P J P^{-1}$ (**조르당 표준형, Jordan canonical form**)을 씁니다. 크기가 $m \times m$ 인 조르당 블록 $J_m(\lambda)$ 는 스칼라 행렬 $\lambda I$ 와 초상대각선(superdiagonal)에 $1$ 이 놓인 **멱영 행렬(nilpotent matrix)** $N$ ($N^m = 0$) 의 합으로 분해됩니다.

$$
J_m(\lambda) = \lambda I + N, \qquad N = \begin{pmatrix}
0 & 1 & 0 & \cdots & 0 \\
0 & 0 & 1 & \cdots & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
0 & 0 & 0 & \cdots & 1 \\
0 & 0 & 0 & \cdots & 0
\end{pmatrix}
$$

단위행렬 $I$ 는 모든 행렬과 가환하므로 $(\lambda I)N = N(\lambda I)$ 가 성립하고, 따라서 지수 법칙을 쪼갠 뒤 $N^k = 0$ ($k \ge m$) 에 의해 무한 급수가 **유한 다항식**으로 끊깁니다.

$$
e^{J_m(\lambda)t} = e^{\lambda t I} e^{Nt} = e^{\lambda t}\left(I + t N + \frac{t^2}{2!} N^2 + \cdots + \frac{t^{m-1}}{(m-1)!} N^{m-1}\right)
$$

??? note "수식 배경과 전개: 조르당 블록과 멱영 행렬의 행렬 지수 공식 유도"

    왜 결함 행렬에서 $t e^{\lambda t}$, $\frac{t^2}{2!}e^{\lambda t}$ 같은 다항식 인자가 자연스럽게 나타나는지 $2 \times 2$ 와 $3 \times 3$ 조르당 블록을 직접 거듭제곱해 보며 확인합니다.

    **1단계: 가환 분해 $J_m(\lambda)t = (\lambda t I) + (t N)$**

    $(\lambda t I)(t N) = \lambda t^2 N = (t N)(\lambda t I)$ 이므로 앞 절에서 확인한 가환성 조건을 완벽히 만족합니다. 따라서 $e^{(\lambda t I) + (t N)} = e^{\lambda t I}\, e^{t N}$ 로 분리할 수 있습니다. 여기서 스칼라 행렬의 지수는 대각 원소가 모두 $e^{\lambda t}$ 인 대각 행렬이므로 곧 스칼라 곱 $e^{\lambda t} I$ 가 됩니다.

    $$
    e^{\lambda t I} = \sum_{k=0}^\infty \frac{(\lambda t)^k}{k!} I^k = \left(\sum_{k=0}^\infty \frac{(\lambda t)^k}{k!}\right) I = e^{\lambda t} I
    $$

    **2단계: 멱영 행렬 $N$ 의 거듭제곱 구조 ($m = 3$ 예시)**

    $3 \times 3$ 멱영 행렬 $N$ 을 직접 곱해 보면 대각선에서 한 칸씩 오른쪽 위로 이동하다가 $3$ 제곱에서 영행렬이 됩니다.

    $$
    N = \begin{pmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 0 & 0 & 0 \end{pmatrix}, \qquad N^2 = \begin{pmatrix} 0 & 0 & 1 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}, \qquad N^3 = \begin{pmatrix} 0 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}
    $$

    따라서 $k \ge 3$ 인 모든 항이 $0$ 으로 사라져 $e^{Nt}$ 는 정확히 세 항의 합이 됩니다.

    $$
    e^{J_3(\lambda)t} = e^{\lambda t}\left(I + t N + \frac{t^2}{2!}N^2\right) = e^{\lambda t}\begin{pmatrix} 1 & t & \frac{t^2}{2} \\ 0 & 1 & t \\ 0 & 0 & 1 \end{pmatrix}
    $$

    마찬가지로 $2 \times 2$ 조르당 블록에서는 $e^{J_2(\lambda)t} = e^{\lambda t}\begin{pmatrix} 1 & t \\ 0 & 1 \end{pmatrix}$ 이 되며, 이는 [2장](02-linear-ode-systems.md) 2.3절에서 일반화 고유벡터로 얻었던 $e^{\lambda t}(t\mathbf{v} + \mathbf{w})$ 해의 기원과 정확히 같습니다.

### 2.3 기본 해 행렬 및 라플라스 변환을 이용한 계산

이미 [2장](02-linear-ode-systems.md)의 방법(고유벡터나 일반화 고유벡터, 혹은 복소수 실수부·허수부 분리)으로 $n$ 개의 선형 독립 해를 구해 기본 해 행렬 $\Psi(t) = [\mathbf{x}_1(t) \ \cdots \ \mathbf{x}_n(t)]$ 를 만들었다면, 행렬 지수는 단 한 번의 역행렬 곱으로 곧바로 얻어집니다.

$$
e^{At} = \Psi(t)\,\Psi(0)^{-1}
$$

왜냐하면 $\Psi(t)$ 와 $e^{At}\Psi(0)$ 은 둘 다 $\mathbf{X}' = A\mathbf{X}$ 를 만족하고 $t = 0$ 에서 같은 초기 행렬 $\Psi(0)$ 을 가지므로, 해의 유일성에 의해 $\Psi(t) = e^{At}\Psi(0)$ 이 성립하기 때문입니다. 또한 [5장 라플라스 변환](05-laplace-transfer.md)에서 배우게 되듯, 역라플라스 변환을 이용하면 대각화 없이도 $e^{At} = \mathcal{L}^{-1}\{(sI - A)^{-1}\}$ 로 바로 계산할 수 있습니다. (수치 계산에서는 대각화나 급수의 직접 합 대신 스케일링·제곱법과 파데 근사를 결합한 `expm` 알고리즘을 사용합니다. [수치해석](../numerical-analysis/index.md) 참조.)

---

## 3. 상태 천이 행렬과 동차 계의 해

임의의 초기 시각 $t_0 \in \mathbb{R}$ 에서 초기 상태 $\mathbf{x}(t_0) = \mathbf{x}_0$ 이 주어졌을 때, 동차 LTI 계 $\mathbf{x}'(t) = A\mathbf{x}(t)$ 의 유일한 해는 다음과 같습니다.

$$
\mathbf{x}(t) = e^{A(t - t_0)}\,\mathbf{x}(t_0)
$$

여기서 두 시각 $t_0, t$ 를 연결하는 행렬 연산자

$$
\Phi(t, t_0) := e^{A(t - t_0)}
$$

를 **상태 천이 행렬(state transition matrix)** 이라고 부릅니다. 상태 천이 행렬은 시스템이 외부 입력 없이 자유롭게 진화할 때 시각 $t_0$ 의 상태 벡터를 시각 $t$ 의 상태 벡터로 매핑하는 선형 변환이며, 다음 **반군(semigroup) 및 역전이 성질**을 만족합니다.

1. **항등성**: $\Phi(t_0, t_0) = e^{A \cdot 0} = I$
2. **추이적 결합법칙 (Chapman-Kolmogorov / Semigroup)**: 임의의 중간 시각 $s$ 에 대해

$$
\Phi(t, t_0) = \Phi(t, s)\,\Phi(s, t_0) \qquad \big(e^{A(t-t_0)} = e^{A(t-s)}e^{A(s-t_0)}\big)
$$

3. **시간 가역성**: $\Phi(t, t_0)^{-1} = \Phi(t_0, t) = e^{A(t_0 - t)}$

!!! note "시변 선형 계 $\mathbf{x}'(t) = A(t)\mathbf{x}(t)$ 와의 구분"

    계수 행렬 $A(t)$ 가 시간에 따라 변하는 시변(LTV) 계에서도 $\mathbf{x}(t) = \Phi(t, t_0)\mathbf{x}(t_0)$ 를 만족하는 상태 천이 행렬 $\Phi(t, t_0)$ 는 존재하며($\partial_t \Phi(t, t_0) = A(t)\Phi(t, t_0),\; \Phi(t_0, t_0) = I$), 위 1~3번 성질은 그대로 유지됩니다. 다만 서로 다른 시각의 행렬 $A(t_1)$ 과 $A(t_2)$ 가 가환하지 않으므로, 일반적으로 $\Phi(t, t_0) \neq \exp\!\left(\int_{t_0}^t A(\tau)\,d\tau\right)$ 임을 주의해야 합니다.

---

## 4. 비동차 선형 계와 변분 상수 공식 (Variation of Parameters)

이제 제어 입력이나 외부 힘 $\mathbf{f}(t)$ (상태 공간 모델 표기로는 $B\mathbf{u}(t)$) 가 작용하는 **비동차 선형 계**를 풀어 봅시다.

$$
\mathbf{x}'(t) = A\mathbf{x}(t) + \mathbf{f}(t), \qquad \mathbf{x}(t_0) = \mathbf{x}_0
$$

여기서 $\mathbf{f}(t)$ 가 연속 함수일 때, 이 초기값 문제의 유일한 해는 **변분 상수 공식(variation of parameters formula)** 또는 **뒤아멜 원리(Duhamel's principle)** 로 주어집니다.

$$
\mathbf{x}(t) = \underbrace{e^{A(t - t_0)}\,\mathbf{x}_0}_{\text{영입력 응답 (ZIR)}} + \underbrace{\int_{t_0}^{t} e^{A(t - \tau)}\,\mathbf{f}(\tau)\,d\tau}_{\text{영상태 응답 (ZSR)}}
$$

특히 상태 공간 모델 $\mathbf{x}'(t) = A\mathbf{x}(t) + B\mathbf{u}(t)$ ($t_0 = 0$) 에서는 다음과 같이 쓰입니다.

$$
\mathbf{x}(t) = e^{At}\mathbf{x}(0) + \int_{0}^{t} e^{A(t - \tau)} B\mathbf{u}(\tau)\,d\tau
$$

이 식은 선형 시스템의 두 가지 응답이 완전히 중첩됨을 보여 줍니다.

- **영입력 응답(Zero-Input Response, ZIR)**: 외부 입력이 $\mathbf{0}$ 일 때 초기 상태 $\mathbf{x}_0$ 이 스스로 감쇠·회전하며 남기는 기억 $e^{A(t-t_0)}\mathbf{x}_0$.
- **영상태 응답(Zero-State Response, ZSR)**: 초기 상태가 $\mathbf{x}_0 = \mathbf{0}$ 일 때 과거 각 순간 $\tau \in [t_0, t]$ 에 들어온 입력 $\mathbf{f}(\tau)d\tau$ 이 상태 천이 행렬 $e^{A(t-\tau)}$ 를 타고 현재 시각 $t$ 까지 전파되어 누적된 **인과적 합성곱(causal convolution)** 적분.

??? note "수식 배경과 전개: 변분 상수 공식(적분 인자법의 행렬 확장) 유도"

    [1장](01-first-order-ode.md)에서 1계 스칼라 방정식 $x' - ax = f(t)$ 양변에 적분 인자 $e^{-at}$ 를 곱해 풀었던 아이디어가 행렬에서도 그대로 작동합니다. 다만 행렬 곱셈에서는 **순서(왼쪽 곱셈)** 에 주의해야 합니다.

    **1단계: 적분 인자 $e^{-At}$ 곱하기**

    $\mathbf{x}'(t) - A\mathbf{x}(t) = \mathbf{f}(t)$ 의 양변 **왼쪽**에 가역 행렬 $e^{-At}$ 를 곱합니다.

    $$
    e^{-At}\mathbf{x}'(t) - e^{-At}A\mathbf{x}(t) = e^{-At}\mathbf{f}(t)
    $$

    **2단계: 곱의 미분법으로 좌변 합치기**

    $\frac{d}{dt}\big(e^{-At}\big) = -e^{-At}A$ (1.2절에 의해 $A$ 와 $e^{-At}$ 는 가환) 이므로, 행렬-벡터 곱의 미분 공식을 적용하면 좌변이 정확히 하나의 완전 도함수가 됩니다.

    $$
    \frac{d}{dt}\Big(e^{-At}\mathbf{x}(t)\Big) = \left(\frac{d}{dt}e^{-At}\right)\mathbf{x}(t) + e^{-At}\mathbf{x}'(t) = -e^{-At}A\mathbf{x}(t) + e^{-At}\mathbf{x}'(t) = e^{-At}\mathbf{f}(t)
    $$

    **3단계: 적분 구간 $[t_0, t]$ 에서 정적분하기**

    적분 변수를 $\tau$ 로 두고 $\tau = t_0$ 부터 $\tau = t$ 까지 적분합니다.

    $$
    e^{-At}\mathbf{x}(t) - e^{-At_0}\mathbf{x}(t_0) = \int_{t_0}^{t} e^{-A\tau}\mathbf{f}(\tau)\,d\tau
    $$

    **4단계: 양변 왼쪽에 $e^{At}$ 곱하기**

    $e^{At} e^{-At} = I$, $e^{At} e^{-At_0} = e^{A(t - t_0)}$, 그리고 상수 행렬 $e^{At}$ 를 적분 기호 안으로 넣으면 $e^{At}e^{-A\tau} = e^{A(t-\tau)}$ 가 됩니다.

    $$
    \mathbf{x}(t) = e^{A(t - t_0)}\mathbf{x}(t_0) + \int_{t_0}^{t} e^{A(t - \tau)}\mathbf{f}(\tau)\,d\tau
    $$

    (참고로, 동차 해 $e^{At}\mathbf{c}$ 의 상수 벡터를 시간에 의존하는 $\mathbf{c}(t)$ 로 바꾸어 대입하는 '변분 상수' 대입법 역시 $\mathbf{c}'(t) = e^{-At}\mathbf{f}(t)$ 를 낳아 동일한 결과를 줍니다.)

---

## 5. 구체적 수치 예제: 결함 계의 행렬 지수와 비동차 해

대각화가 불가능한 결함(중근) 상태 공간 모델을 예로 들어, 행렬 지수 $e^{At}$ 와 변분 상수 공식을 손으로 계산하고 수치적으로 검증해 봅시다.

다음 초기값 문제와 단위 계단 입력 $u(t) = 1$ ($t \ge 0$) 을 생각합니다.

$$
\mathbf{x}'(t) = \begin{pmatrix} -1 & 1 \\ 0 & -1 \end{pmatrix}\mathbf{x}(t) + \begin{pmatrix} 0 \\ 1 \end{pmatrix} u(t), \qquad \mathbf{x}(0) = \begin{pmatrix} 2 \\ 1 \end{pmatrix}
$$

### 5.1 행렬 지수 $e^{At}$ 와 반군 성질 검증

행렬 $A = \begin{pmatrix} -1 & 1 \\ 0 & -1 \end{pmatrix}$ 은 고윳값 $\lambda = -1$ 을 중근으로 갖는 $2 \times 2$ 조르당 블록 $J_2(-1) = -I + N$ ($N = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix},\; N^2 = 0$) 입니다. 따라서 2.2절의 공식에 의해 행렬 지수는 다음과 같습니다.

$$
e^{At} = e^{-t}(I + t N) = e^{-t}\begin{pmatrix} 1 & t \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} e^{-t} & t e^{-t} \\ 0 & e^{-t} \end{pmatrix}
$$

상태 천이 행렬의 결합법칙 $\Phi(1, 0) = \Phi(1, 0.5)\Phi(0.5, 0)$, 즉 $e^{A} = e^{0.5A}e^{0.5A}$ 가 성립하는지 직접 곱해 봅시다.

$$
e^{0.5 A}e^{0.5 A} = e^{-0.5}\begin{pmatrix} 1 & 0.5 \\ 0 & 1 \end{pmatrix} \cdot e^{-0.5}\begin{pmatrix} 1 & 0.5 \\ 0 & 1 \end{pmatrix} = e^{-1}\begin{pmatrix} 1 & 0.5 + 0.5 \\ 0 & 1 \end{pmatrix} = e^{-1}\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix} = e^{A}
$$

<figure markdown>
![행렬 지수가 단위 정사각형과 초기 상태를 옮기는 모습](images/03-flow-map.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 행렬 지수가 평면에 하는 일</span>

왼쪽은 단위 정사각형을 $e^{At}$ 로 옮긴 모습입니다. 전체가 $e^{-t}$ 배로 줄면서 $x_1$ 방향으로 기울어집니다. 오른쪽은 $\mathbf{x}(0) = (2, 1)^\top$ 에서 출발한 영입력 궤적입니다. $e^{0.5A}$ 를 두 번 적용한 점과 $e^{A}$ 를 한 번 적용한 점이 $(1.1036, 0.3679)$ 로 같습니다.
</figcaption>
</figure>

### 5.2 영입력 응답(ZIR)과 영상태 응답(ZSR) 계산

1. **영입력 응답**:

$$
\mathbf{x}_{\text{ZIR}}(t) = e^{At}\mathbf{x}(0) = e^{-t}\begin{pmatrix} 1 & t \\ 0 & 1 \end{pmatrix}\begin{pmatrix} 2 \\ 1 \end{pmatrix} = e^{-t}\begin{pmatrix} 2 + t \\ 1 \end{pmatrix}
$$

2. **영상태 응답**: $\mathbf{f}(\tau) = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$ 을 변분 상수 적분에 대입하고 $s = t - \tau$ ($ds = -d\tau$) 로 치환합니다.

$$
\mathbf{x}_{\text{ZSR}}(t) = \int_{0}^{t} e^{-(t - \tau)}\begin{pmatrix} 1 & t - \tau \\ 0 & 1 \end{pmatrix}\begin{pmatrix} 0 \\ 1 \end{pmatrix} d\tau = \int_{0}^{t} e^{-s}\begin{pmatrix} s \\ 1 \end{pmatrix} ds
$$

   부분적분 $\int_0^t s e^{-s}\,ds = \big[-(s+1)e^{-s}\big]_0^t = 1 - (1 + t)e^{-t}$ 와 $\int_0^t e^{-s}\,ds = 1 - e^{-t}$ 를 적용하면 다음과 같습니다.

$$
\mathbf{x}_{\text{ZSR}}(t) = \begin{pmatrix} 1 - (1 + t)e^{-t} \\ 1 - e^{-t} \end{pmatrix}
$$

3. **전체 해 및 미분방정식 직접 검산**: 두 응답을 더하면 $t e^{-t}$ 항이 절묘하게 상쇄되어 간결한 해를 얻습니다.

$$
\mathbf{x}(t) = \mathbf{x}_{\text{ZIR}}(t) + \mathbf{x}_{\text{ZSR}}(t) = \begin{pmatrix} (2 + t)e^{-t} + 1 - (1 + t)e^{-t} \\ e^{-t} + 1 - e^{-t} \end{pmatrix} = \begin{pmatrix} 1 + e^{-t} \\ 1 \end{pmatrix}
$$

   실제로 $\mathbf{x}(0) = \begin{pmatrix} 2 \\ 1 \end{pmatrix}$ 이고, 미분하면 $\mathbf{x}'(t) = \begin{pmatrix} -e^{-t} \\ 0 \end{pmatrix}$ 이며, 우변은 $A\mathbf{x}(t) + \mathbf{f}(t) = \begin{pmatrix} -(1+e^{-t}) + 1 \\ -1 \end{pmatrix} + \begin{pmatrix} 0 \\ 1 \end{pmatrix} = \begin{pmatrix} -e^{-t} \\ 0 \end{pmatrix}$ 으로 모든 $t \ge 0$ 에서 완벽히 일치합니다.

| 시각 $t$ | 영입력 응답 $\mathbf{x}_{\text{ZIR}}(t)$ | 영상태 응답 $\mathbf{x}_{\text{ZSR}}(t)$ | 전체 상태 $\mathbf{x}(t) = \mathbf{x}_{\text{ZIR}} + \mathbf{x}_{\text{ZSR}}$ |
| :--- | :--- | :--- | :--- |
| $t = 0.0$ | $(2.0000,\; 1.0000)^\top$ | $(0.0000,\; 0.0000)^\top$ | $(2.0000,\; 1.0000)^\top$ |
| $t = 0.5$ | $(1.5163,\; 0.6065)^\top$ | $(0.0902,\; 0.3935)^\top$ | $(1.6065,\; 1.0000)^\top$ |
| $t = 1.0$ | $(1.1036,\; 0.3679)^\top$ | $(0.2642,\; 0.6321)^\top$ | $(1.3679,\; 1.0000)^\top$ |
| $t \to \infty$ | $(0,\; 0)^\top$ | $(1,\; 1)^\top$ | $(1,\; 1)^\top$ (정상 상태) |

<figure markdown>
![영입력 응답과 영상태 응답, 그리고 전체 해](images/03-zir-zsr.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 영입력 응답과 영상태 응답의 합</span>

파란 곡선은 영입력 응답, 주황 곡선은 영상태 응답, 검은 곡선은 둘의 합입니다. $x_1$ 의 합은 $1 + e^{-t}$ 이고 $x_2$ 의 합은 항상 $1$ 입니다. 흰 점은 표의 $t = 0.5$ 와 $t = 1$ 값입니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **연속 SSM에서 영차 유지(ZOH) 이산화로의 다리**: [Mamba](../../llm-models/nvidia-mamba.md)와 S4 같은 연속 상태 공간 모델 $\mathbf{x}'(t) = A\mathbf{x}(t) + B\mathbf{u}(t)$ 를 토큰 시퀀스 같은 이산 시간 step $\Delta$ 로 변환할 때, 바로 이번 장의 변분 상수 공식이 출발점이 됩니다. 구간 $[t_k, t_k + \Delta)$ 동안 입력 $\mathbf{u}(\tau) \equiv \mathbf{u}_k$ 가 일정하다고 두면(Zero-Order Hold), $\mathbf{x}_{k+1} = e^{\Delta A}\mathbf{x}_k + \left(\int_0^\Delta e^{A s}\,ds\right)B\mathbf{u}_k$ 라는 이산 상태 전이 행렬 $\bar{A}, \bar{B}$ 가 즉시 도출됩니다([4장 ZOH 이산화](04-discretization-zoh.md), [7장 SSM과 Mamba](07-ssm-mamba-ai.md)).
2. **병렬 스캔(Parallel Prefix Scan)과 상태 천이 반군**: 상태 천이 행렬의 결합법칙 $\Phi(t_2, t_0) = \Phi(t_2, t_1)\Phi(t_1, t_0)$ 은 비동차 이산 점화식 $\mathbf{x}_k = \bar{A}_k \mathbf{x}_{k-1} + \bar{B}_k \mathbf{u}_k$ 의 합성 연산자 $(\bar{A}_2, \mathbf{b}_2) \circ (\bar{A}_1, \mathbf{b}_1) = (\bar{A}_2 \bar{A}_1,\, \bar{A}_2 \mathbf{b}_1 + \mathbf{b}_2)$ 가 결합법칙을 만족함을 보장합니다. 덕분에 [RNN](../../ai/d2l/06-rnn.md) 과 달리 Mamba와 [선형 어텐션](../../ai/attention/07-linear-attention.md)은 길이 $L$ 의 시퀀스를 GPU에서 $O(\log L)$ 깊이의 병렬 스캔으로 학습할 수 있습니다.
3. **직교 행렬 지수, RoPE, 그리고 가중치 최적화**: 반대칭 행렬($S^\top = -S$)의 행렬 지수 $Q = e^S$ 는 항상 직교 행렬($Q^\top Q = e^{S^\top}e^S = e^{-S}e^S = I$)이 됩니다. 대표적으로 [RoPE(회전 위치 인코딩)](../../ai/llm-techniques/01-rope.md)의 2차원 회전 블록 $\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$ 은 정확히 $\exp\!\begin{pmatrix} 0 & -\theta \\ \theta & 0 \end{pmatrix}$ 이며, 가중치 행렬을 직교 다양체 위로 유지해 기울기 안정성을 확보하는 신경망 계층이나 직교화 기반 [Muon 옵티마이저](../../ai/llm-techniques/optimizer/03-muon.md)의 행렬 변환 이론에서도 행렬 지수 및 비가환 성질이 중심 도구가 됩니다.

---

## 정리

- **행렬 지수 정의와 성질**: $e^{At} = \sum_{k=0}^\infty \frac{(At)^k}{k!}$ 는 모든 정방행렬에서 절대 수렴하며, $\frac{d}{dt}e^{At} = A e^{At} = e^{At}A$, $(e^{At})^{-1} = e^{-At}$ 를 만족합니다. 단, $e^{A+B} = e^A e^B$ 는 $AB = BA$ 일 때만 보장됩니다.
- **행렬 지수의 계산**: 대각화 가능 행렬은 $P e^{\Lambda t} P^{-1}$ 로, 결함 행렬은 조르당 분해 $J = \lambda I + N$ 를 이용해 유한 멱영 다항식 $e^{\lambda t}\sum_{k=0}^{m-1}\frac{t^k}{k!}N^k$ 로 계산합니다.
- **상태 천이 행렬**: $\Phi(t, t_0) = e^{A(t-t_0)}$ 는 동차 계의 해를 $\mathbf{x}(t) = \Phi(t, t_0)\mathbf{x}(t_0)$ 로 표현하며 반군 결합법칙 $\Phi(t, s)\Phi(s, t_0) = \Phi(t, t_0)$ 을 만족합니다.
- **변분 상수 공식**: 비동차 계 $\mathbf{x}' = A\mathbf{x} + \mathbf{f}(t)$ 의 해는 영입력 응답 $e^{A(t-t_0)}\mathbf{x}_0$ 과 영상태 응답 $\int_{t_0}^t e^{A(t-\tau)}\mathbf{f}(\tau)\,d\tau$ 의 합으로 주어집니다.

이번 장에서 유도한 연속 시간 비동차 해의 변분 상수 공식은 컴퓨터와 신경망이 처리하는 이산 시간(discrete-time) 모델로 넘어가는 직접적인 관문입니다. 다음 [4장 연속 시스템의 이산화: ZOH와 쌍선형 변환](04-discretization-zoh.md)에서는 이 적분 공식을 정확히 이산화하는 방법을 다루며, [5장 라플라스 변환과 전달 함수](05-laplace-transfer.md)에서는 행렬 지수 $e^{At}$ 를 주파수 영역의 대수식 $(sI - A)^{-1}$ 로 바꾸어 계산하고 해석하는 방법을 배웁니다. 또한 [2장 선형 미분방정식 계와 고유모드](02-linear-ode-systems.md)의 내용과 함께 [7장 상태 공간 모델(SSM)과 Mamba의 수학](07-ssm-mamba-ai.md)의 핵심 기반을 이룹니다.
