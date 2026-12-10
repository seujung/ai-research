---
title: 3. 조건수와 수치적 안정성
tags:
  - math
  - numerical-analysis
---

# 3. 조건수와 수치적 안정성

컴퓨터가 계산한 답 $\hat{y}$ 가 수학적 참값 $y$ 와 크게 다를 때, 우리는 두 가지 질문을 구별해 물어야 합니다.
첫째는 **"문제가 원래 민감한가?"** 이고, 둘째는 **"알고리즘이 쓸데없이 오차를 키웠는가?"** 입니다.
아무리 정교한 저울이라도 태풍 속에서 깃털 무게를 재면 바늘이 요동치듯, 입력이 조금만 바뀌어도 해가 요동치는 **불량 조건(ill-conditioned)** 문제는 어떤 알고리즘을 가져와도 정밀도를 잃기 쉽습니다.
반대로 평온한 날 정밀한 대상의 무게를 재는데 낡은 저울 자체가 흔들린다면 그것은 **수치적으로 불안정(unstable)** 한 알고리즘의 탓입니다.

이번 장에서는 이 두 개념을 **전방 오차(forward error)** 와 **후방 오차(backward error)** 라는 잣대로 명확히 분리하고, 문제의 고유 민감도를 재는 **조건수(condition number)** $\kappa$ 를 함수와 행렬 $A$ 에 대해 정의한 뒤, 불량 조건 선형 시스템에서 오차와 잔차가 어떻게 다르게 행동하는지 분석합니다.

!!! info "원문과 자료"

    - 주 교재 1: Cleve Moler, *Numerical Computing with MATLAB* — 2장 Linear Equations (2.6절 Errors and Condition Number, 2.7절 Norm and Condition Number, 공식 PDF: <https://www.mathworks.com/moler/le.pdf>, 전체 목차: <https://www.mathworks.com/moler/chapters/>)
    - 주 교재 2: David Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic* (ACM Computing Surveys, 1991, <https://dl.acm.org/doi/10.1145/103162.103163>)

---

## 1. 전방 오차, 후방 오차와 수치적 안정성

### 1.1 전방 오차 vs. 후방 오차

입력 $x$ 에 대해 수학적 문제 $f$ 의 참값을 $y = f(x)$ 라 하고, 유한 정밀도 컴퓨터에서 알고리즘 $\hat{f}$ 가 실제로 계산해 낸 답을 $\hat{y} = \hat{f}(x)$ 라 합시다.
결과가 얼마나 틀렸는지를 재는 두 가지 관점이 있습니다.

1. **전방 오차 (Forward Error)**: **출력 공간**에서 계산값 $\hat{y}$ 와 참값 $y$ 사이의 거리입니다.

$$
\text{절대 전방 오차} = \|\hat{y} - y\|, \qquad \text{상대 전방 오차} = \frac{\|\hat{y} - y\|}{\|y\|}
$$

   우리가 최종적으로 알고 싶은 것은 전방 오차지만, 실제 계산에서는 참값 $y$ 를 모르는 경우가 많아 직접 구하기 어렵습니다.

2. **후방 오차 (Backward Error)**: **입력 공간**으로 거꾸로 되돌아가서 묻는 오차입니다. 즉, "내가 얻은 계산값 $\hat{y}$ 를 **오차 없는 정확한 답**으로 만들어 주는 입력의 변화량 $\Delta x$ 가 최소 얼마나 작은가?"를 잽니다.

$$
\hat{y} = f(x + \Delta x) \quad \text{를 만족하는 최소 } \|\Delta x\| \quad \Big(\text{상대 후방 오차} = \frac{\|\Delta x\|}{\|x\|}\Big)
$$

후방 오차 관점은 수치해석의 가장 강력한 발상 전환입니다. 입력 $x$ 자체가 센서 측정 오차나 FP32/FP64 초기 저장 오차($O(u)$)를 이미 안고 있다면, "입력 $x$ 를 $10^{-16}$ 만큼 흔든 문제의 정확한 해"를 내놓는 알고리즘은 사실상 **이론적으로 최선**에 도달한 셈입니다.

### 1.2 조건화와 안정성의 분리

이제 문제의 성질과 알고리즘의 성질을 엄격하게 구분할 수 있습니다.

| 구분 | 대상 | 정의 | 핵심 질문 |
| :--- | :--- | :--- | :--- |
| **양호/불량 조건** (well / ill-conditioned) | **수학적 문제 $f$** (알고리즘과 무관) | 입력의 작은 섭동 $\Delta x$ 가 출력 $f(x)$ 를 크게 바꾸지 않으면 **양호 조건**, 크게 증폭하면 **불량 조건** | "입력 오차가 출력으로 몇 배나 증폭되는가?" |
| **후방 안정성** (backward stability) | **알고리즘 $\hat{f}$** | 임의의 입력 $x$ 에 대해 항상 상대 후방 오차가 $O(u)$ 이하가 되도록 $\hat{y} = f(x + \Delta x)$ 를 산출 | "이 알고리즘은 원래 입력과 거의 구별 안 되는 입력의 정확한 해를 주는가?" |

수치해석 전체를 관통하는 황금률은 다음 한 줄로 요약됩니다.

$$
\text{상대 전방 오차} \;\lesssim\; \text{문제의 조건수 } \kappa \;\times\; \text{알고리즘의 상대 후방 오차}
$$

- **양호 조건 문제 + 후방 안정 알고리즘**: $\kappa \approx 1$, 후방 오차 $\approx u$ 이므로 전방 오차 $\approx u$ (정확한 답).
- **불량 조건 문제 + 후방 안정 알고리즘**: 알고리즘은 최선을 다해 후방 오차 $\approx u$ 를 달성하지만, $\kappa$ 가 거대하므로 전방 오차 $\approx \kappa u$ 로 커집니다. **알고리즘 탓이 아니라 문제 자체의 한계**입니다.
- **양호 조건 문제 + 불안정 알고리즘**: [2장](02-rounding-cancellation.md)의 순진한 이차방정식 근의 공식이나 정규 방정식 $A^\top A$ 처럼, 문제의 $\kappa$ 는 작은데 알고리즘이 쓸데없이 후방 오차를 키우는 경우입니다. 이때는 **알고리즘을 고쳐야 합니다**.

---

## 2. 함수의 조건수 $\kappa_f(x)$

### 2.1 스칼라 함수와 벡터 함수의 조건수

미분 가능한 스칼라 함수 $f : \mathbb{R} \to \mathbb{R}$ ($f(x) \neq 0, x \neq 0$)에서 입력의 상대 변화 $\frac{|\Delta x|}{|x|}$ 대비 출력의 상대 변화 $\frac{|f(x + \Delta x) - f(x)|}{|f(x)|}$ 의 극한 비율을 **상대 조건수(relative condition number)** $\kappa_f(x)$ 라 정의합니다.

$$
\kappa_f(x) = \lim_{\epsilon \to 0^+} \sup_{0 < |\Delta x| \le \epsilon} \frac{|f(x + \Delta x) - f(x)| / |f(x)|}{|\Delta x| / |x|} = \frac{|x\, f'(x)|}{|f(x)|}
$$

입력이 벡터이고 출력도 벡터인 다변수 함수 $f : \mathbb{R}^n \to \mathbb{R}^m$ 에서는 도함수 $f'(x)$ 자리에 야코비안 행렬(Jacobian matrix) $J_f(\mathbf{x}) \in \mathbb{R}^{m \times n}$ 이 들어갑니다.

$$
\kappa_f(\mathbf{x}) = \frac{\|\mathbf{x}\| \, \|J_f(\mathbf{x})\|}{\|f(\mathbf{x})\|}
$$

실용적인 자릿수 규칙으로 기억해 두면 편리합니다. 단위 반올림이 $u \approx 10^{-d}$ 인 정밀도(예: FP64에서 $d \approx 16$, FP32에서 $d \approx 7$)로 후방 안정 알고리즘을 돌릴 때, 조건수가 $\kappa \approx 10^k$ 라면 **대략 $k$ 자리의 유효숫자를 잃고 $(d - k)$ 자리만 남습니다**.

??? note "수식 배경과 전개: 함수의 조건수 공식과 뺄셈 조건수 유도"

    함수 $f$ 의 조건수 공식 $\kappa_f(x) = \frac{|x f'(x)|}{|f(x)|}$ 가 어떻게 나오는지, 그리고 2장에서 본 뺄셈의 파국적 상쇄가 사실은 뺄셈 함수의 거대한 조건수 때문임을 단계별로 확인합니다.

    **1단계: 테일러 일차 근사로 스칼라 조건수 유도**

    $f$ 가 $x$ 에서 미분 가능하므로 아주 작은 입력 섭동 $\Delta x$ 에 대해 일차 테일러 근사가 성립합니다.

    $$
    f(x + \Delta x) - f(x) = f'(x)\Delta x + o(|\Delta x|)
    $$

    여기서 $o(|\Delta x|)$ 는 $\Delta x \to 0$ 일 때 $|\Delta x|$ 보다 빠르게 $0$ 으로 가는 고차 항입니다.
    출력의 상대 변화량을 입력의 상대 변화량으로 나눕니다($x \neq 0, f(x) \neq 0$).

    $$
    \frac{|f(x + \Delta x) - f(x)| / |f(x)|}{|\Delta x| / |x|} = \frac{|x|}{|f(x)|} \cdot \frac{|f'(x)\Delta x + o(|\Delta x|)|}{|\Delta x|} \xrightarrow{\;\Delta x \to 0\;} \frac{|x \, f'(x)|}{|f(x)|}
    $$

    따라서 후방 오차가 $\Delta x$ 인 알고리즘의 전방 상대 오차는 $\frac{|\hat{y} - y|}{|y|} = \frac{|f(x+\Delta x)-f(x)|}{|f(x)|} \approx \kappa_f(x) \frac{|\Delta x|}{|x|}$ 가 됩니다.

    **2단계: 뺄셈 문제 $f(x_1, x_2) = x_1 - x_2$ 의 조건수 계산**

    입력 $\mathbf{x} = (x_1, x_2)^\top$ 에 대해 $f(\mathbf{x}) = x_1 - x_2$ 의 그래디언트(야코비안)는 $J_f(\mathbf{x}) = \begin{bmatrix} 1 & -1 \end{bmatrix}$ 입니다.
    계산 편의를 위해 $L_\infty$ 노름($\|\mathbf{x}\|_\infty = \max(|x_1|, |x_2|)$)과 이에 대응하는 $L_1$ 쌍대 노름($\|J_f\| = |1| + |-1| = 2$, 또는 성분별 최대 상대 섭동 $|\Delta x_i| \le \epsilon |x_i|$ 기준)을 적용하면, 출력 변화의 최댓값은 다음과 같습니다.

    $$
    |f(x_1 + \Delta x_1, x_2 + \Delta x_2) - (x_1 - x_2)| = |\Delta x_1 - \Delta x_2| \le |\Delta x_1| + |\Delta x_2| \le \epsilon(|x_1| + |x_2|)
    $$

    이를 출력 크기 $|x_1 - x_2|$ 와 입력 상대 섭동 크기 $\epsilon$ 으로 나누면 뺄셈의 조건수를 얻습니다.

    $$
    \kappa_{\text{sub}}(x_1, x_2) = \frac{|x_1| + |x_2|}{|x_1 - x_2|}
    $$

    [2장](02-rounding-cancellation.md) 1.2절에서 유도했던 파국적 상쇄의 증폭 배수 $\frac{|x|+|y|}{|x-y|}$ 가 다름 아닌 **뺄셈 연산 자체의 조건수**였음을 확인할 수 있습니다! 반면 곱셈 $f(x_1, x_2) = x_1 x_2$ 은 $\frac{|\Delta(x_1 x_2)|}{|x_1 x_2|} \approx \frac{|\Delta x_1|}{|x_1|} + \frac{|\Delta x_2|}{|x_2|} \le 2\epsilon$ 이므로 조건수가 항상 $2$ 이하로 양호합니다.

---

## 3. 벡터·행렬 노름과 행렬의 조건수 $\kappa(A)$

### 3.1 벡터 노름과 유도 행렬 노름

선형 연립방정식 $A\mathbf{x} = \mathbf{b}$ 의 오차를 재려면 벡터와 행렬의 크기를 재는 **노름(norm)** 이 필요합니다. 대표적인 세 가지 벡터 노름($\mathbf{x} \in \mathbb{R}^n$)은 다음과 같습니다.

$$
\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i|, \qquad \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}, \qquad \|\mathbf{x}\|_\infty = \max_{1 \le i \le n} |x_i|
$$

벡터 노름이 정해지면 행렬 $A \in \mathbb{R}^{m \times n}$ 이 임의의 벡터를 최대 몇 배까지 늘릴 수 있는지를 나타내는 **유도 행렬 노름(induced matrix norm)** 또는 **작용소 노름(operator norm)** 을 정의할 수 있습니다.

$$
\|A\| = \max_{\mathbf{x} \neq \mathbf{0}} \frac{\|A\mathbf{x}\|}{\|\mathbf{x}\|} = \max_{\|\mathbf{x}\| = 1} \|A\mathbf{x}\|
$$

자주 쓰이는 1-노름, $\infty$-노름, 2-노름(스펙트럼 노름)은 다음과 같이 구체적인 계산 공식을 가집니다.

- **1-노름 (최대 열 합)**: $\|A\|_1 = \max_{1 \le j \le n} \sum_{i=1}^m |a_{ij}|$
- **$\infty$-노름 (최대 행 합)**: $\|A\|_\infty = \max_{1 \le i \le m} \sum_{j=1}^n |a_{ij}|$
- **2-노름 (최대 특잇값)**: $\|A\|_2 = \sigma_{\max}(A) = \sqrt{\lambda_{\max}(A^\top A)}$

유도 노름은 모든 벡터 $\mathbf{x}$ 와 행렬 $A, B$ 에 대해 **부합성(submultiplicativity)** $\|A\mathbf{x}\| \le \|A\|\|\mathbf{x}\|$ 및 $\|AB\| \le \|A\|\|B\|$ 를 항상 만족합니다.

### 3.2 행렬의 조건수 $\kappa(A)$ 의 정의와 성질

가역 정방행렬 $A \in \mathbb{R}^{n \times n}$ 에 대해 행렬 $A$ 의 **조건수(condition number)** 는 $A$ 가 공간을 최대로 늘리는 비율($\|A\|$)과 최대로 줄이는 비율의 역수($\|A^{-1}\|$)의 곱으로 정의합니다.

$$
\kappa(A) = \|A\| \, \|A^{-1}\|
$$

특히 가장 널리 쓰이는 유클리드 2-노름 기준 조건수 $\kappa_2(A)$ 는 $A$ 의 최대 특잇값과 최소 특잇값의 비율과 정확히 같습니다.

$$
\kappa_2(A) = \|A\|_2 \, \|A^{-1}\|_2 = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}
$$

(만약 $A$ 가 대칭 양의 정부호(symmetric positive definite) 행렬이면 특잇값과 고윳값이 일치하므로 $\kappa_2(A) = \frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}$ 가 됩니다.)

행렬 조건수가 갖는 네 가지 핵심 성질은 다음과 같습니다.

1. **항상 $1$ 이상 ($\kappa(A) \ge 1$)**: 단위행렬 노름 $\|I\| = 1$ 과 부합성에 의해 $1 = \|I\| = \|A A^{-1}\| \le \|A\|\|A^{-1}\| = \kappa(A)$ 입니다. 가장 이상적인 조건수는 $1$ 입니다.
2. **직교 행렬은 완벽히 양호 조건 ($\kappa_2(Q) = 1$)**: 회전이나 반사를 나타내는 직교 행렬 $Q$ ($Q^\top Q = I$)는 모든 벡터의 길이를 보존하므로 $\|Q\|_2 = \|Q^{-1}\|_2 = 1$, 즉 $\kappa_2(Q) = 1$ 입니다. [4장](04-linear-systems-lu-qr.md)에서 직교 변환(QR 분해)을 수치적으로 선호하는 핵심 이유입니다.
3. **스케일 불변성 ($\kappa(cA) = \kappa(A)$)**: $0$ 이 아닌 스칼라 $c$ 를 곱해도 $\|cA\| \|(cA)^{-1}\| = |c|\|A\| \cdot \frac{1}{|c|}\|A^{-1}\| = \kappa(A)$ 로 변하지 않습니다. 즉 행렬 전체를 $10^{-10}$ 배 했다고 해서 특이(singular)에 가까워진 것은 아닙니다.
4. **행렬이 특이에 얼마나 가까운가**: $\frac{1}{\kappa_2(A)} = \frac{\sigma_{\min}(A)}{\sigma_{\max}(A)}$ 은 행렬 $A$ 를 특이 행렬로 만들기 위해 가해야 하는 **상대 섭동의 최소 크기**($\min_{\det(A+\Delta A)=0} \frac{\|\Delta A\|_2}{\|A\|_2}$)와 같습니다(Eckart–Young 정리). $\kappa(A) = 10^{16}$ 이라면 FP64 저장 오차만으로도 행렬이 사실상 특이 행렬과 구별되지 않는다는 뜻입니다.

<figure markdown>
![단위원이 행렬에 의해 타원으로 변하는 모습](images/03-condition-ellipse.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 조건수는 단위원의 상이 얼마나 찌그러지는지를 잽니다</span>

행렬 $A$ 는 단위원을 타원으로 보냅니다. 긴 반축이 $\sigma_{\max}$, 짧은 반축이 $\sigma_{\min}$ 이고 $\kappa_2(A)$ 는 두 길이의 비입니다. 왼쪽 행렬은 $\kappa_2 = 2.62$ 입니다. 오른쪽 행렬은 $\sigma_{\min} \approx 5 \times 10^{-5}$ 이어서 타원이 선분처럼 보이고 $\kappa_2 \approx 40002$ 입니다.
</figcaption>
</figure>

### 3.3 선형 연립방정식 $A\mathbf{x} = \mathbf{b}$ 의 오차 증폭 한계

왜 $\kappa(A) = \|A\|\|A^{-1}\|$ 가 선형 연립방정식 $A\mathbf{x} = \mathbf{b}$ 의 조건수일까요? 우변 벡터 $\mathbf{b}$ 에 작은 오차 $\Delta \mathbf{b}$ 가 들어가거나 행렬 $A$ 에 작은 오차 $\Delta A$ 가 들어갈 때, 해 $\mathbf{x}$ 의 상대 오차가 정확히 $\kappa(A)$ 배만큼 증폭될 수 있기 때문입니다.

- **우변 $\mathbf{b}$ 의 섭동** ($A(\mathbf{x} + \Delta \mathbf{x}) = \mathbf{b} + \Delta \mathbf{b}$):

$$
\frac{\|\Delta \mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(A) \, \frac{\|\Delta \mathbf{b}\|}{\|\mathbf{b}\|}
$$

- **행렬 $A$ 의 섭동** ($(A + \Delta A)(\mathbf{x} + \Delta \mathbf{x}) = \mathbf{b}$):

$$
\frac{\|\Delta \mathbf{x}\|}{\|\mathbf{x} + \Delta \mathbf{x}\|} \le \kappa(A) \, \frac{\|\Delta A\|}{\|A\|}
$$

??? note "수식 배경과 전개: 선형 연립방정식 $Ax = b$ 의 섭동 부등식 유도"

    우변 $\mathbf{b}$ 와 계수 행렬 $A$ 에 각각 작은 오차가 들어갔을 때 해의 상대 오차 상한이 어떻게 $\kappa(A)$ 로 묶이는지 단계별로 유도합니다.

    **1단계: 우변 섭동 $A(\mathbf{x} + \Delta \mathbf{x}) = \mathbf{b} + \Delta \mathbf{b}$**

    원래 식 $A\mathbf{x} = \mathbf{b}$ 를 빼면 $A \Delta \mathbf{x} = \Delta \mathbf{b}$ 이므로 $\Delta \mathbf{x} = A^{-1}\Delta \mathbf{b}$ 입니다.
    양변에 유도 노름을 취하고 부합성을 적용합니다.

    $$
    \|\Delta \mathbf{x}\| = \|A^{-1}\Delta \mathbf{b}\| \le \|A^{-1}\|\,\|\Delta \mathbf{b}\|
    $$

    한편 원래 식 $\mathbf{b} = A\mathbf{x}$ 에도 부합성을 적용하면 $\|\mathbf{b}\| = \|A\mathbf{x}\| \le \|A\|\,\|\mathbf{x}\|$ 를 얻고, 양변을 정리하면 $\frac{1}{\|\mathbf{x}\|} \le \frac{\|A\|}{\|\mathbf{b}\|}$ 가 됩니다($\mathbf{x}, \mathbf{b} \neq \mathbf{0}$).
    이 두 부등식을 곱하면 정확히 조건수 $\kappa(A) = \|A\|\|A^{-1}\|$ 가 나타납니다.

    $$
    \frac{\|\Delta \mathbf{x}\|}{\|\mathbf{x}\|} \le \|A^{-1}\|\|\Delta \mathbf{b}\| \cdot \frac{\|A\|}{\|\mathbf{b}\|} = \big(\|A\|\,\|A^{-1}\|\big) \frac{\|\Delta \mathbf{b}\|}{\|\mathbf{b}\|} = \kappa(A) \frac{\|\Delta \mathbf{b}\|}{\|\mathbf{b}\|}
    $$

    **2단계: 행렬 섭동 $(A + \Delta A)(\mathbf{x} + \Delta \mathbf{x}) = \mathbf{b}$**

    좌변을 전개하면 $A\mathbf{x} + A\Delta \mathbf{x} + \Delta A(\mathbf{x} + \Delta \mathbf{x}) = \mathbf{b}$ 입니다.
    여기서 $A\mathbf{x} = \mathbf{b}$ 를 소거하고 $A\Delta \mathbf{x}$ 에 대해 정리합니다.

    $$
    A\Delta \mathbf{x} = -\Delta A(\mathbf{x} + \Delta \mathbf{x}) \implies \Delta \mathbf{x} = -A^{-1}\Delta A(\mathbf{x} + \Delta \mathbf{x})
    $$

    양변에 노름을 취하고 부합성을 두 번 적용합니다.

    $$
    \|\Delta \mathbf{x}\| \le \|A^{-1}\|\,\|\Delta A\|\,\|\mathbf{x} + \Delta \mathbf{x}\|
    $$

    양변을 $\|\mathbf{x} + \Delta \mathbf{x}\|$ 로 나눈 뒤 우변에 $\frac{\|A\|}{\|A\|} = 1$ 을 곱해 짝을 맞추면, 역시 동일한 조건수 상한을 얻습니다.

    $$
    \frac{\|\Delta \mathbf{x}\|}{\|\mathbf{x} + \Delta \mathbf{x}\|} \le \|A\|\,\|A^{-1}\| \frac{\|\Delta A\|}{\|A\|} = \kappa(A) \frac{\|\Delta A\|}{\|A\|}
    $$

    만약 $\kappa(A) \frac{\|\Delta A\|}{\|A\|} < 1$ 일 정도로 섭동이 충분히 작다면, 삼각부등식 $\|\mathbf{x}+\Delta \mathbf{x}\| \le \|\mathbf{x}\| + \|\Delta \mathbf{x}\|$ 을 이용해 분모를 원래 해 $\|\mathbf{x}\|$ 로 바꾼 엄밀한 형태 $\frac{\|\Delta \mathbf{x}\|}{\|\mathbf{x}\|} \le \frac{\kappa(A)}{1 - \kappa(A)\|\Delta A\|/\|A\|} \frac{\|\Delta A\|}{\|A\|}$ 도 바로 따라 나옵니다.

---

## 4. 잔차의 함정과 불량 조건 문제의 오차 증폭

### 4.1 잔차가 작아도 해는 크게 틀릴 수 있다

선형 방정식 $A\mathbf{x} = \mathbf{b}$ 를 푼 뒤 근사해 $\hat{\mathbf{x}}$ 가 잘 맞았는지 검사하려고 흔히 **잔차(residual)** 벡터 $\mathbf{r} = \mathbf{b} - A\hat{\mathbf{x}}$ 의 크기를 찍어 봅니다.
그런데 여기서 가장 자주 저지르는 실수가 있습니다: **"잔차 $\|\mathbf{r}\|$ 가 $10^{-10}$ 으로 매우 작으니 해 $\hat{\mathbf{x}}$ 도 $10^{-10}$ 만큼 정확할 것이다"** 라는 착각입니다.

오차 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 와 잔차 $\mathbf{r} = \mathbf{b} - A\hat{\mathbf{x}} = A\mathbf{x} - A\hat{\mathbf{x}} = A\mathbf{e}$ 사이에는 $\mathbf{e} = A^{-1}\mathbf{r}$ 라는 관계가 성립하므로, 앞서 유도한 우변 섭동 부등식($\Delta \mathbf{b} = -\mathbf{r}$)에 따라 다음이 성립합니다.

$$
\frac{1}{\kappa(A)} \frac{\|\mathbf{r}\|}{\|\mathbf{b}\|} \;\le\; \frac{\|\mathbf{x} - \hat{\mathbf{x}}\|}{\|\mathbf{x}\|} \;\le\; \kappa(A) \frac{\|\mathbf{r}\|}{\|\mathbf{b}\|}
$$

이 부등식이 말해 주는 진실은 두 가지입니다.

- **작은 잔차 = 작은 후방 오차**: 잔차 $\mathbf{r}$ 이 작다는 것은 $\hat{\mathbf{x}}$ 가 **조금 바뀐 문제** $A\hat{\mathbf{x}} = \mathbf{b} - \mathbf{r}$ 의 정확한 해라는 뜻, 즉 **후방 오차가 작다**는 증거일 뿐입니다.
- **불량 조건($\kappa(A) \gg 1$)에서는 전방 오차가 클 수 있음**: $\kappa(A) = 10^{10}$ 이고 상대 잔차가 $10^{-10}$ 이라면, 실제 해의 상대 오차 $\|\mathbf{x} - \hat{\mathbf{x}}\|/\|\mathbf{x}\|$ 는 $1$ (즉 **100% 오차**)까지 벌어질 수 있습니다!

기하학적으로도 직관적입니다. 2차원 평면에서 거의 평행하게 겹쳐 있는 두 직선의 교점을 찾는 상황을 떠올려 보십시오.
교점에서 직선 방향을 따라 수백 미터를 벗어나도 두 직선 사이의 수직 거리는 여전히 $1\text{ mm}$ 도 안 됩니다(작은 잔차). 바로 이 "거의 평행한 축"이 최소 특잇값 $\sigma_{\min}(A) \approx 0$ 에 해당하는 약한 방향입니다.

### 4.2 정규 방정식 $A^\top A$ 가 조건수를 제곱시키는 위험

선형 최소제곱법(least squares) $\min_{\mathbf{x}} \|A\mathbf{x} - \mathbf{b}\|_2$ 을 풀 때 가장 손쉬운 방법은 정규 방정식(normal equations) $A^\top A \mathbf{x} = A^\top \mathbf{b}$ 를 세우는 것입니다.
하지만 수치해석 관점에서 $A^\top A$ 를 명시적으로 곱하는 순간 **조건수가 제곱으로 폭증**합니다.

$$
\kappa_2(A^\top A) = \big(\kappa_2(A)\big)^2
$$

따라서 FP64($u \approx 1.1 \times 10^{-16}$)에서 $\kappa_2(A) = 10^8$ 인 문제는 [4장](04-linear-systems-lu-qr.md)의 QR 분해로 풀면 유효숫자 8자리를 지킬 수 있지만, 정규 방정식 $A^\top A$ 를 만들어 풀면 $\kappa_2(A^\top A) = 10^{16}$ 이 되어 **16자리 유효숫자를 단숨에 전부 잃고** 엉터리 해를 내놓습니다.

??? note "수식 배경과 전개: 정규 방정식 $A^\top A$ 가 조건수를 제곱시키는 이유"

    직사각 행렬 $A \in \mathbb{R}^{m \times n}$ ($m \ge n$, 열 풀 랭크)에 대해 $A^\top A$ 의 조건수가 왜 정확히 $\kappa_2(A)^2$ 이 되는지 특잇값 분해(SVD)로 확인합니다.

    **1단계: $A$ 의 특잇값 분해(SVD)**

    임의의 행렬 $A$ 는 직교 행렬 $U \in \mathbb{R}^{m \times m}$, $V \in \mathbb{R}^{n \times n}$ 과 대각 성분이 특잇값 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_n > 0$ 인 행렬 $\Sigma \in \mathbb{R}^{m \times n}$ 으로 분해됩니다([선형대수](../linear-algebra/index.md) 및 5장 참조).

    $$
    A = U \Sigma V^\top
    $$

    여기서 $A$ 의 2-노름 조건수는 가장 큰 특잇값과 가장 작은 특잇값의 비 $\kappa_2(A) = \frac{\sigma_1}{\sigma_n}$ 입니다.

    **2단계: $A^\top A$ 의 고윳값 분해 계산**

    $A^\top = V \Sigma^\top U^\top$ 을 대입하고 $U^\top U = I_m$ 을 적용하면 다음과 같이 단순화됩니다.

    $$
    A^\top A = \big(V \Sigma^\top U^\top\big)\big(U \Sigma V^\top\big) = V (\Sigma^\top \Sigma) V^\top
    $$

    여기서 $\Sigma^\top \Sigma = \mathrm{diag}(\sigma_1^2, \sigma_2^2, \dots, \sigma_n^2) \in \mathbb{R}^{n \times n}$ 은 대칭 양의 정부호 대각 행렬입니다. 즉 $A^\top A$ 의 고윳값(이자 대칭 양의 정부호 행렬의 특잇값)은 $\sigma_1^2, \dots, \sigma_n^2$ 입니다.

    **3단계: 조건수 비교**

    따라서 $A^\top A$ 의 2-노름 조건수는 최대·최소 특잇값(고윳값)의 비율로서 정확히 제곱이 됩니다.

    $$
    \kappa_2(A^\top A) = \frac{\lambda_{\max}(A^\top A)}{\lambda_{\min}(A^\top A)} = \frac{\sigma_1^2}{\sigma_n^2} = \left(\frac{\sigma_1}{\sigma_n}\right)^2 = \kappa_2(A)^2
    $$

    단순히 수학적 기호로 $A^\top A$ 를 컴퓨터 메모리에 형성하는 것만으로도, 작은 특잇값 $\sigma_n$ 에 실린 정보가 큰 특잇값 $\sigma_1$ 의 제곱에 의해 부동소수점 반올림으로 **흡수**(2장 2.2절)되어 버리는 현상입니다.

---

## 5. 구체적인 수치 예제: 불량 조건 $2\times 2$ 시스템과 잔차의 배신

Cleve Moler 교재의 전형적인 불량 조건 2원 일차 연립방정식을 직접 풀어 보며, **거대한 조건수 $\kappa(A)$**, **오차 증폭**, 그리고 **작은 잔차의 함정**을 숫자로 확인해 봅시다.

다음과 같은 $2 \times 2$ 선형 시스템 $A\mathbf{x} = \mathbf{b}$ 를 생각합시다.

$$
A = \begin{bmatrix} 1 & 1 \\ 1 & 1.0001 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 2 \\ 2.0001 \end{bmatrix}
$$

두 행 $(1, 1)$ 과 $(1, 1.0001)$ 이 거의 같으므로 두 직선은 평행에 가깝습니다. 정확한 해는 눈으로도 바로 알 수 있듯이 $\mathbf{x} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$ 입니다.

### 5.1 조건수 $\kappa_\infty(A)$ 와 $\kappa_2(A)$ 계산

행렬식 $\det(A) = 1 \times 1.0001 - 1 \times 1 = 0.0001 = 10^{-4}$ 이므로 역행렬 $A^{-1}$ 은 다음과 같습니다.

$$
A^{-1} = \frac{1}{10^{-4}} \begin{bmatrix} 1.0001 & -1 \\ -1 & 1 \end{bmatrix} = \begin{bmatrix} 10001 & -10000 \\ -10000 & 10000 \end{bmatrix}
$$

이제 $\infty$-노름(최대 행 절대값 합)으로 조건수를 구해 봅시다.

$$
\|A\|_\infty = \max(|1| + |1|,\; |1| + |1.0001|) = 2.0001
$$

$$
\|A^{-1}\|_\infty = \max(|10001| + |-10000|,\; |-10000| + |10000|) = 20001
$$

$$
\kappa_\infty(A) = \|A\|_\infty \|A^{-1}\|_\infty = 2.0001 \times 20001 = 40004.0001 \approx 4 \times 10^4
$$

(2-노름 기준으로도 특잇값 $\sigma_1 \approx 2.00005,\; \sigma_2 \approx 4.9999 \times 10^{-5}$ 이므로 $\kappa_2(A) \approx 40002$ 로 거의 같습니다.)
즉 이 문제는 입력의 상대 오차를 최대 **약 $40{,}000$ 배** 증폭시킬 수 있는 불량 조건 문제입니다.

### 5.2 우변 $\mathbf{b}$ 의 $0.005\%$ 섭동이 해를 $100\%$ 바꾸는 모습

이제 우변 벡터 $\mathbf{b}$ 의 둘째 성분에 아주 작은 측정 오차 $\Delta \mathbf{b} = \begin{bmatrix} 0 \\ 0.0001 \end{bmatrix}$ 를 더해 $\hat{\mathbf{b}} = \begin{bmatrix} 2 \\ 2.0002 \end{bmatrix}$ 로 만든 뒤, 새 방정식 $A\hat{\mathbf{x}} = \hat{\mathbf{b}}$ 를 풀어 봅시다.

- **입력 상대 변화량**:

$$
\frac{\|\Delta \mathbf{b}\|_\infty}{\|\mathbf{b}\|_\infty} = \frac{0.0001}{2.0001} \approx 5.0 \times 10^{-5} \quad (0.005\%)
$$

- **변화된 해 $\hat{\mathbf{x}}$**:

$$
\hat{\mathbf{x}} = A^{-1}\hat{\mathbf{b}} = \begin{bmatrix} 10001 & -10000 \\ -10000 & 10000 \end{bmatrix} \begin{bmatrix} 2 \\ 2.0002 \end{bmatrix} = \begin{bmatrix} 20002 - 20002 \\ -20000 + 20002 \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}
$$

- **출력 상대 전방 오차**:

$$
\frac{\|\hat{\mathbf{x}} - \mathbf{x}\|_\infty}{\|\mathbf{x}\|_\infty} = \frac{\left\|\begin{bmatrix} -1 \\ 1 \end{bmatrix}\right\|_\infty}{\left\|\begin{bmatrix} 1 \\ 1 \end{bmatrix}\right\|_\infty} = \frac{1}{1} = 1.0 \quad (\mathbf{100\%\text{ 오차!}})
$$

입력은 고작 $0.005\%$ 흔들렸을 뿐인데 해는 $(1, 1)$ 에서 $(0, 2)$ 로 $100\%$ 완전히 달라졌습니다. 조건수 상한 $\kappa_\infty(A) \frac{\|\Delta \mathbf{b}\|_\infty}{\|\mathbf{b}\|_\infty} \approx 40004 \times 5.0 \times 10^{-5} \approx 2.0$ 안에 정확히 들어맞지만, 실제 오차가 수만 배 증폭됨을 확인했습니다.

<figure markdown>
![거의 평행한 두 직선의 교점이 작은 섭동에 크게 움직이는 모습](images/03-nearly-parallel-lines.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 불량 조건 연립방정식은 거의 평행한 두 직선입니다</span>

왼쪽은 실제 축척입니다. 두 직선과 섭동된 직선이 겹쳐 보입니다. 오른쪽은 첫째 직선에서 벗어난 양을 $10^4$ 배 확대한 그림입니다. 우변을 $2.0001$ 에서 $2.0002$ 로 바꾸면 교점이 $(1, 1)$ 에서 $(0, 2)$ 로 이동합니다. 틀린 해 $(2, 0)$ 의 잔차는 $0.0001$ 뿐입니다.
</figcaption>
</figure>

### 5.3 잔차 검사만 믿었을 때의 함정

이번에는 누군가 원래 시스템 $A\mathbf{x} = \mathbf{b}$ 에 대해 엉뚱한 근사해 $\tilde{\mathbf{x}} = \begin{bmatrix} 2 \\ 0 \end{bmatrix}$ 을 제출했다고 합시다.
잔차 $\mathbf{r} = \mathbf{b} - A\tilde{\mathbf{x}}$ 를 계산하면 다음과 같습니다.

$$
A\tilde{\mathbf{x}} = \begin{bmatrix} 1 & 1 \\ 1 & 1.0001 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 2 \end{bmatrix} \implies \mathbf{r} = \begin{bmatrix} 2 \\ 2.0001 \end{bmatrix} - \begin{bmatrix} 2 \\ 2 \end{bmatrix} = \begin{bmatrix} 0 \\ 0.0001 \end{bmatrix}
$$

상대 잔차는 $\frac{\|\mathbf{r}\|_\infty}{\|\mathbf{b}\|_\infty} \approx 5.0 \times 10^{-5}$ 로 매우 그럴듯해 보이지만, 실제 해 $\mathbf{x} = (1, 1)^\top$ 과의 오차는 여전히 **$100\%$** 입니다. 잔차가 작다는 것은 단지 $\tilde{\mathbf{x}}$ 가 **원래 $\mathbf{b}$ 와 $0.005\%$ 차이나는 또 다른 우변 $\tilde{\mathbf{b}} = (2, 2)^\top$ 의 정확한 해**라는 뜻(후방 오차가 작음)일 뿐입니다.

---

## AI·딥러닝과의 연결

1. **손실 지형 헤시안의 조건수 $\kappa(\mathbf{H})$ 와 경사 하강법의 지그재그**: [볼록 최적화](../convex-optimization/index.md)와 [최적화 알고리즘](../../ai/d2l/09-optimization.md)에서 2차 근사 손실 $L(\boldsymbol{\theta}) \approx \frac{1}{2}\boldsymbol{\theta}^\top \mathbf{H}\boldsymbol{\theta}$ 을 경사 하강법으로 최적화할 때, 헤시안 행렬 $\mathbf{H} = \nabla^2 L$ 의 조건수 $\kappa(\mathbf{H}) = \lambda_{\max}/\lambda_{\min}$ 이 크면 등위선이 좁고 긴 협곡 모양으로 찌그러집니다. 가장 가파른 방향($\lambda_{\max}$)에서 발산하지 않으려면 학습률을 $\eta < 2/\lambda_{\max}$ 로 아주 작게 잡아야 하는데, 그러면 가장 완만한 계곡 방향($\lambda_{\min}$)으로는 매 스텝 $\approx \lambda_{\min}/\lambda_{\max} = 1/\kappa(\mathbf{H})$ 만큼만 전진해 수렴에 $O(\kappa(\mathbf{H}))$ 스텝이 걸립니다.
2. **정규화와 전처리(Preconditioning): LayerNorm, Adam, Muon**: 딥러닝의 수많은 기법들은 본질적으로 **불량 조건 행렬의 조건수를 낮추는 전처리**로 해석할 수 있습니다.
   - [정규화 기법](../../ai/llm-techniques/03-normalization.md)(BatchNorm, LayerNorm, RMSNorm)은 각 층 활성화 특성의 스케일 차이를 고르게 맞추어 특징 공분산 행렬과 헤시안의 $\kappa$ 를 크게 낮춥니다.
   - [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 은 기울기 제곱의 이동 평균 $\sqrt{\hat{v}_t}$ 로 각 파라미터 좌표를 나누어 주는 대각 전처리기(diagonal preconditioner) 역할을 하며, 파라미터별 곡률 차이에서 오는 불량 조건을 완화합니다.
   - [Muon](../../ai/llm-techniques/optimizer/03-muon.md) 은 한 걸음 더 나아가 가중치 행렬 그래디언트 $G$ 를 Newton–Schulz 반복으로 직교화($UV^\top$)하여 업데이트 행렬의 모든 특잇값을 $1$ 로 만듭니다(즉 업데이트의 조건수 $\kappa_2(\Delta W) \to 1$).
3. **직교 초기화($\kappa_2 = 1$)와 RNN / 상태공간모델의 기울기 안정성**: [순환 신경망(RNN)](../../ai/d2l/06-rnn.md)이나 상태공간모델([Mamba](../../llm-models/nvidia-mamba.md))처럼 같은 전이 행렬 $W$ 가 시간 축으로 $T$ 번 곱해지면, 행렬 조건수와 스펙트럼 노름의 차이가 $T$ 제곱으로 증폭되어($\sigma_{\max}^T$ vs. $\sigma_{\min}^T$) 기울기 폭발·소실이 일어납니다. 순환 가중치를 $\kappa_2(Q) = 1$ 인 **직교 행렬**로 초기화하면 직교 행렬의 거듭제곱도 직교 행렬이므로 장거리 전파에서 노름이 보존됩니다.
4. **릿지 정규화(Ridge Regularization)와 선형 프로빙**: [선형 분류](../../ai/d2l/02-linear-classification.md)나 특성 회귀에서 입력 특징들이 서로 강한 공선성(collinearity)을 가지면 $A^\top A$ 가 특이에 가까워져($\sigma_{\min} \approx 0 \implies \kappa \to \infty$) 가중치가 극단적으로 요동칩니다. 손실에 L2 패널티 $\lambda \|\mathbf{w}\|_2^2$ 를 추가하면 해 식이 $(A^\top A + \lambda I)\mathbf{w} = A^\top \mathbf{y}$ 로 바뀌며, 조건수가 $\frac{\sigma_{\max}^2 + \lambda}{\sigma_{\min}^2 + \lambda}$ 로 상한이 내려가 수치적으로나 통계적으로 안정된 해를 얻습니다.

---

## 정리

- **전방 오차 vs. 후방 오차**: 전방 오차 $\|\hat{y} - y\|$ 는 출력의 오차, 후방 오차 $\|\Delta x\|$ 는 계산값 $\hat{y}$ 를 정확한 답 $f(x+\Delta x)$ 로 만드는 최소 입력 섭동입니다.
- **황금률 ($\text{전방 오차} \lesssim \kappa \times \text{후방 오차}$)**: **조건수** $\kappa$ 는 문제 자체의 민감도이고, **후방 안정성**은 알고리즘의 품질입니다. 조건수가 $\kappa \approx 10^k$ 이면 최선의 알고리즘을 써도 약 $k$ 자리의 유효숫자가 사라집니다.
- **함수와 행렬의 조건수**: 스칼라 함수는 $\kappa_f(x) = \frac{|xf'(x)|}{|f(x)|}$, 가역 행렬은 $\kappa(A) = \|A\|\|A^{-1}\|$ (2-노름에서는 $\frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$)로 정의되며, 직교 행렬은 $\kappa_2(Q) = 1$ 로 가장 완벽한 조건을 가집니다.
- **잔차의 함정과 $A^\top A$ 회피**: 작은 잔차 $\|\mathbf{b} - A\hat{\mathbf{x}}\|$ 는 후방 오차가 작음을 뜻할 뿐 $\kappa(A)$ 가 크면 전방 오차가 클 수 있습니다. 또한 정규 방정식 $A^\top A$ 는 조건수를 $\kappa(A)^2$ 로 제곱시키므로 불량 조건 문제에서는 피해야 합니다.

이전 장 [2. 반올림 오차와 상쇄, 안정화 트릭](02-rounding-cancellation.md)에서 뺄셈의 상쇄를 막는 법을 보았다면, 다음 장 [4. 선형 연립방정식: LU와 QR 분해](04-linear-systems-lu-qr.md)에서는 부분 피벗팅이 왜 가우스 소거법(LU 분해)을 후방 안정하게 만드는지, 그리고 $A^\top A$ 대신 직교 행렬($\kappa_2 = 1$) 기반의 QR 분해가 왜 최소제곱법의 표준인지 살펴봅니다. 행렬 노름과 특잇값의 기초는 [선형대수](../linear-algebra/index.md)와 [행렬 미적분](../matrix-calculus/index.md)에서 연결해 볼 수 있습니다.
