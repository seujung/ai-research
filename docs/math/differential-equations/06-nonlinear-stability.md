---
title: 6. 비선형 계, 평형점과 리아푸노프 안정성
tags: [math, differential-equations]
---

# 6. 비선형 계, 평형점과 리아푸노프 안정성

[2장](02-linear-ode-systems.md)과 [3장](03-matrix-exponential.md)에서 다룬 선형 상미분방정식 $\dot{\mathbf{x}} = A\mathbf{x}$ 는 행렬 지수 $e^{At}$ 와 고유값만으로 해의 미래를 정확히 예측할 수 있었습니다. 그러나 현실의 물리계와 딥러닝 시스템 대부분은 **비선형(nonlinear)** 입니다. 단진자의 복원력 $-\sin\theta$, 신경망의 활성화 함수, 그리고 손실 함수의 경사 흐름 $-\nabla L(\mathbf{w})$ 은 모두 선형 중첩 원리를 따르지 않으며, 대개 닫힌 형태의 해석적 해를 구할 수 없습니다.

이럴 때 우리가 던지는 질문은 "정확한 해 식 $\mathbf{x}(t)$ 가 무엇인가?"에서 **"상태가 멈춰 서는 평형점은 어디이며, 그 근처에서 살짝 흔들었을 때 다시 돌아오는가(안정), 아니면 멀리 날아가는가(불안정)?"** 로 바뀝니다. 이 장에서는 평형점 주변을 일차 근사하는 **야코비안 선형화**, 해를 풀지 않고도 에너지 감소를 증명하는 **리아푸노프 직접법**, 그리고 이 두 도구가 현대 딥러닝 최적화의 **경사 흐름(gradient flow)** 으로 이어지는 과정을 살펴봅니다.

!!! info "원문과 자료"
    - 교재 기반: Jiří Lebl, *Notes on Diffy Qs: Differential Equations for Engineers* ([공식 무료 PDF](https://www.jirka.org/diffyqs/)), Chapter 8 (Nonlinear Systems: 8.1 Linearization, critical points, and equilibria · 8.2 Stability and classification of equilibria)
    - 관련 기초 노트: [선형대수학](../linear-algebra/index.md), [행렬 미적분](../matrix-calculus/index.md), [볼록 최적화](../convex-optimization/index.md), [수치해석](../numerical-analysis/index.md)
    - 실전 AI 노트 연결: [9. 최적화 알고리즘](../../ai/d2l/09-optimization.md), [1. Adam](../../ai/llm-techniques/optimizer/01-adam.md), [10. 오프폴리시 근사](../../ai/rl/10-off-policy-approximation.md)

---

## 1. 자율 비선형 계와 평형점

### 자율 미분방정식 계와 상공간

우변에 시간 $t$ 가 명시적으로 들어가지 않고 현재 상태 $\mathbf{x}(t) \in \mathbb{R}^n$ 에 의해서만 변화율이 결정되는 미분방정식 계를 **자율 계(autonomous system)** 라고 부릅니다.

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t)), \qquad \mathbf{f}: \mathbb{R}^n \to \mathbb{R}^n
$$

여기서 $\mathbf{f}$ 는 각 상태 좌표에서의 속도 벡터장을 정의합니다. 계가 어떤 점 $\mathbf{x}^* \in \mathbb{R}^n$ 에서 더 이상 움직이지 않는다면, 즉 속도 벡터가 영벡터가 된다면 그 점을 **평형점(equilibrium point)** 또는 **임계점(critical point)** 이라 합니다.

$$
\mathbf{f}(\mathbf{x}^*) = \mathbf{0}
$$

상수 함수 $\mathbf{x}(t) \equiv \mathbf{x}^*$ 는 항상 이 미분방정식의 해가 됩니다.

### 리아푸노프 안정성과 점근 안정성의 정의

평형점 $\mathbf{x}^*$ 가 주어졌을 때, 초기 상태 $\mathbf{x}(0)$ 을 $\mathbf{x}^*$ 에서 아주 조금 비켜 놓았을 때 해 $\mathbf{x}(t)$ 가 어떻게 거동하는지에 따라 안정성을 네 가지로 구분합니다.

1. **리아푸노프 안정(Lyapunov stable)**: 아무리 작은 허용 반경 $\varepsilon > 0$ 을 정하더라도, 그에 대응하는 초기 반경 $\delta > 0$ 이 존재하여 $\|\mathbf{x}(0) - \mathbf{x}^*\|_2 < \delta$ 이면 모든 $t \ge 0$ 에 대해 $\|\mathbf{x}(t) - \mathbf{x}^*\|_2 < \varepsilon$ 을 유지합니다. 즉, **가까이서 출발하면 영원히 멀어지지 않습니다**(예: 마찰 없는 진자의 진동).
2. **점근 안정(asymptotically stable)**: 리아푸노프 안정이면서 동시에, 충분히 가까운 초기 상태($\|\mathbf{x}(0) - \mathbf{x}^*\|_2 < \delta_0$)에서 출발한 해가 시간이 지남에 따라 평형점으로 수렴합니다.
3. **전역 점근 안정(globally asymptotically stable)**: 초기 상태가 $\mathbb{R}^n$ 의 어디에 있든 관계없이, 모든 해가 리아푸노프 안정을 유지하며 $\lim_{t \to \infty} \mathbf{x}(t) = \mathbf{x}^*$ 로 수렴합니다.
4. **불안정(unstable)**: 리아푸노프 안정이 아닌 경우입니다. 아무리 평형점 가까이서 출발하더라도 결국 정해진 반경 밖으로 빠져나가는 궤적이 존재합니다.

$$
\text{점근 안정:} \quad \text{리아푸노프 안정} \;\land\; \exists\,\delta_0 > 0:\; \|\mathbf{x}(0)-\mathbf{x}^*\|_2 < \delta_0 \implies \lim_{t\to\infty}\|\mathbf{x}(t)-\mathbf{x}^*\|_2 = 0
$$

---

## 2. 평형점의 선형화와 야코비안 행렬

### 미소 섭동과 야코비안(Jacobian)

평형점 $\mathbf{x}^*$ 근처의 국소적 거동을 알기 위해 섭동 변수 $\mathbf{u}(t) = \mathbf{x}(t) - \mathbf{x}^*$ 를 도입합시다. [행렬 미적분](../matrix-calculus/index.md)의 다변수 테일러 전개를 적용하면 $\mathbf{f}(\mathbf{x}^*) = \mathbf{0}$ 이므로 다음을 얻습니다.

$$
\dot{\mathbf{u}} = \dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}^* + \mathbf{u}) = J_{\mathbf{f}}(\mathbf{x}^*)\,\mathbf{u} + O(\|\mathbf{u}\|_2^2)
$$

여기서 $J_{\mathbf{f}}(\mathbf{x}^*) \in \mathbb{R}^{n \times n}$ 은 평형점 $\mathbf{x}^*$ 에서 계산한 **야코비안 행렬(Jacobian matrix)** 입니다.

$$
J_{\mathbf{f}}(\mathbf{x}^*) = \left.\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right|_{\mathbf{x}=\mathbf{x}^*} =
\begin{bmatrix}
\dfrac{\partial f_1}{\partial x_1} & \dfrac{\partial f_1}{\partial x_2} & \cdots & \dfrac{\partial f_1}{\partial x_n} \\[6pt]
\dfrac{\partial f_2}{\partial x_1} & \dfrac{\partial f_2}{\partial x_2} & \cdots & \dfrac{\partial f_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\dfrac{\partial f_n}{\partial x_1} & \dfrac{\partial f_n}{\partial x_2} & \cdots & \dfrac{\partial f_n}{\partial x_n}
\end{bmatrix}_{\mathbf{x}=\mathbf{x}^*}
$$

2차 이상의 미소 항 $O(\|\mathbf{u}\|_2^2)$ 을 버리면 [2장](02-linear-ode-systems.md)의 선형 계 $\dot{\mathbf{u}} = A\mathbf{u}$ ($A = J_{\mathbf{f}}(\mathbf{x}^*)$) 가 됩니다.

??? note "수식 배경과 전개: 다변수 테일러 전개와 야코비안 고유값 판정 기준"
    비선형 계의 국소 선형화가 왜 야코비안 행렬의 고유값 부호로 귀결되는지 단계별로 확인합니다.

    - **기호 설명**:
      - $\mathbf{x}^* = (x_1^*, \dots, x_n^*)^\top$: $\mathbf{f}(\mathbf{x}^*) = \mathbf{0}$ 을 만족하는 평형점.
      - $\mathbf{u} = (u_1, \dots, u_n)^\top = \mathbf{x} - \mathbf{x}^*$: 평형점으로부터의 미소 변위 벡터.
      - $\lambda_1, \dots, \lambda_n \in \mathbb{C}$: 야코비안 $J_{\mathbf{f}}(\mathbf{x}^*)$ 의 고유값.

    1. **성분별 1차 테일러 전개**: 각 성분 함수 $f_i(\mathbf{x})$ 가 $\mathbf{x}^*$ 근방에서 2계 연속 미분 가능하다면([실해석](../real-analysis/index.md)), $\mathbf{x}^* + \mathbf{u}$ 에서의 값은 다음과 같이 전개됩니다.

    $$
    f_i(\mathbf{x}^* + \mathbf{u}) = f_i(\mathbf{x}^*) + \sum_{j=1}^n \frac{\partial f_i}{\partial x_j}(\mathbf{x}^*)\, u_j + R_i(\mathbf{u})
    $$

    평형점 정의에 의해 $f_i(\mathbf{x}^*) = 0$ 이고, 나머지 항은 $|R_i(\mathbf{u})| \le C \|\mathbf{u}\|_2^2$ 로 유계입니다. 이를 모든 $i = 1, \dots, n$ 에 대해 벡터로 묶으면 $\dot{\mathbf{u}} = J_{\mathbf{f}}(\mathbf{x}^*)\mathbf{u} + \mathbf{R}(\mathbf{u})$ 가 됩니다.

    2. **고유모드의 지수 거동**: 선형 계 $\dot{\mathbf{u}} = A\mathbf{u}$ 의 해는 $\mathbf{u}(t) = e^{At}\mathbf{u}(0)$ 이며([3장](03-matrix-exponential.md)), 각 고유값 $\lambda_k = \alpha_k + i\beta_k$ 에 해당하는 모드는 $e^{\alpha_k t} (\cos \beta_k t + i \sin \beta_k t)$ 처럼 움직입니다.
       - 모든 고유값의 실수부 $\alpha_k = \operatorname{Re}(\lambda_k) < 0$ 이면 $e^{\alpha_k t} \to 0$ 이므로 선형 계가 지수적으로 수렴하고, 충분히 작은 2차 오차 $\mathbf{R}(\mathbf{u})$ 도 이를 뒤집지 못합니다.
       - 하나라도 $\operatorname{Re}(\lambda_k) > 0$ 이면 그 고유벡터 방향을 따라 $e^{\alpha_k t} \to \infty$ 로 발산하므로 원래 비선형 계도 불안정합니다.

### 쌍곡 평형점과 선형화의 한계

야코비안 $J_{\mathbf{f}}(\mathbf{x}^*)$ 의 모든 고유값이 실수부 $0$ 이 아닐 때($\operatorname{Re}(\lambda_k) \neq 0$), 그 평형점을 **쌍곡 평형점(hyperbolic equilibrium)** 이라 부릅니다. **하트만-그로브만 정리(Hartman–Grobman theorem)** 에 따르면 쌍곡 평형점의 충분히 작은 근방에서는 비선형 계의 위상도(phase portrait)가 선형 계 $\dot{\mathbf{u}} = J_{\mathbf{f}}(\mathbf{x}^*)\mathbf{u}$ 와 위상동형(연속적 변형으로 1:1 대응)입니다.

| 야코비안 $J_{\mathbf{f}}(\mathbf{x}^*)$ 고유값 조건 | 선형 계의 유형 | 비선형 계의 국소 안정성 |
| :--- | :--- | :--- |
| 모든 고유값이 $\operatorname{Re}(\lambda_k) < 0$ | 안정 마디 / 안정 초점 | **점근 안정** (쌍곡 평형점) |
| 적어도 하나의 고유값이 $\operatorname{Re}(\lambda_k) > 0$ | 불안정 마디 / 초점 / 안장점 | **불안정** (쌍곡 평형점) |
| 최대 실수부가 $\max_k \operatorname{Re}(\lambda_k) = 0$ | 중심(center) 등 비쌍곡점 | **선형화만으로 판정 불가** (고차 비선형항에 좌우) |

선형화가 판정에 실패하는 비쌍곡점($\operatorname{Re}(\lambda) = 0$)에서는 아주 작은 비선형 항 $+x^3$ 또는 $-x^3$ 이 궤적을 바깥으로 밀어낼 수도(불안정), 안쪽으로 말아 넣을 수도(점근 안정) 있습니다. 이 한계를 돌파하는 도구가 바로 다음 절의 리아푸노프 함수입니다.

### 수치 예제 1: 감쇠 단진자의 두 평형점 선형화

중력장 아래 마찰이 있는 단진자의 각도 $x_1 = \theta$ 와 각속도 $x_2 = \dot{\theta}$ 가 다음 비선형 계를 따른다고 합시다.

$$
\dot{x}_1 = x_2, \qquad \dot{x}_2 = -2\sin x_1 - 3 x_2
$$

1. **평형점 찾기**: $\dot{x}_1 = 0$ 에서 $x_2 = 0$, $\dot{x}_2 = 0$ 에서 $\sin x_1 = 0$ 이므로 주기성을 제외하면 대표적인 두 평형점은 아래쪽 정지 상태 $\mathbf{x}_A^* = (0, 0)^\top$ 와 거꾸로 선 정지 상태 $\mathbf{x}_B^* = (\pi, 0)^\top$ 입니다.

2. **일반 야코비안 계산**:

$$
J_{\mathbf{f}}(x_1, x_2) =
\begin{bmatrix}
\dfrac{\partial (x_2)}{\partial x_1} & \dfrac{\partial (x_2)}{\partial x_2} \\[6pt]
\dfrac{\partial (-2\sin x_1 - 3x_2)}{\partial x_1} & \dfrac{\partial (-2\sin x_1 - 3x_2)}{\partial x_2}
\end{bmatrix}
=
\begin{bmatrix}
0 & 1 \\
-2\cos x_1 & -3
\end{bmatrix}
$$

3. **각 평형점의 고유값 판정**:
   - **아래쪽 평형점 $\mathbf{x}_A^* = (0, 0)^\top$**: $\cos 0 = 1$ 이므로 $J_A = \begin{bmatrix} 0 & 1 \\ -2 & -3 \end{bmatrix}$ 입니다. 특성방정식은 다음과 같습니다.

$$
\det(J_A - \lambda I) = \lambda^2 + 3\lambda + 2 = (\lambda + 1)(\lambda + 2) = 0 \implies \lambda_1 = -1,\; \lambda_2 = -2
$$

   두 고유값이 모두 음의 실수이므로 $\mathbf{x}_A^* = (0, 0)^\top$ 은 **안정 마디(stable node)** 이며 **국소 점근 안정**입니다.

   - **위쪽 평형점 $\mathbf{x}_B^* = (\pi, 0)^\top$**: $\cos \pi = -1$ 이므로 $J_B = \begin{bmatrix} 0 & 1 \\ 2 & -3 \end{bmatrix}$ 입니다. 특성방정식은 다음과 같습니다.

$$
\det(J_B - \lambda I) = \lambda^2 + 3\lambda - 2 = 0 \implies \lambda = \frac{-3 \pm \sqrt{17}}{2} \approx 0.561553,\;\; -3.561553
$$

   고유값 하나의 부호가 양수($+0.561553 > 0$)이므로 $\mathbf{x}_B^* = (\pi, 0)^\top$ 은 **안장점(saddle point)** 이며 **불안정**입니다.

<figure markdown>
![감쇠 단진자의 위상 도표](images/06-pendulum-phase.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 감쇠 단진자의 위상 도표</span>

검은 점 $(0, 0)$ 은 안정 마디이고 흰 점 $(\pm\pi, 0)$ 은 안장점입니다. 파란 궤적은 모두 $(0, 0)$ 으로 들어갑니다. 빨간 곡선은 안장점으로 들어가는 궤적(안정 다양체)이며, $(0, 0)$ 으로 끌리는 영역의 경계가 됩니다.
</figcaption>
</figure>

---

## 3. 리아푸노프 직접법과 에너지 함수

### 해를 구하지 않고 안정성을 증명하는 아이디어

야코비안 선형화는 두 가지 근본적인 한계를 가집니다.
- 평형점 바로 옆(국소 근방)에서만 유효할 뿐, **어디까지 멀리 떨어져도 돌아오는지(끌림 영역, basin of attraction)** 알려주지 못합니다.
- 고유값의 실수부가 $0$ 인 비쌍곡 평형점에서는 결론을 내릴 수 없습니다.

알렉산드르 리아푸노프(Aleksandr Lyapunov, 1892)는 물리계의 **에너지가 계속 줄어든다면 시스템은 결국 에너지 최소점에 멈출 수밖에 없다**는 직관을 수학적으로 정형화했습니다. 이를 **리아푸노프 직접법(Lyapunov's direct method)** 또는 **제2법** 이라 합니다.

평형점 $\mathbf{x}^*$ 를 포함하는 열린 영역 $D \subseteq \mathbb{R}^n$ 위에서 연속 미분 가능한 스칼라 함수 $V: D \to \mathbb{R}$ 를 생각합시다.

- **양의 정부호성(positive definiteness)**:

$$
V(\mathbf{x}^*) = 0, \qquad V(\mathbf{x}) > 0 \quad (\forall\,\mathbf{x} \in D \setminus \{\mathbf{x}^*\})
$$

- **궤적 위에서의 시간 도함수(궤도 미분)**:

$$
\dot{V}(\mathbf{x}) = \frac{d}{dt} V(\mathbf{x}(t)) = \nabla V(\mathbf{x})^\top \dot{\mathbf{x}} = \nabla V(\mathbf{x})^\top \mathbf{f}(\mathbf{x})
$$

미분방정식의 해 $\mathbf{x}(t)$ 를 전혀 풀지 않고도, 벡터장 $\mathbf{f}(\mathbf{x})$ 와 함수 $V$ 의 기울기 $\nabla V(\mathbf{x})$ 의 내적 부호만 계산하면 $V(\mathbf{x}(t))$ 가 시간에 따라 증가하는지 감소하는지 알 수 있습니다.

### 리아푸노프 안정성 정리와 라살 불변 원리

위 조건을 만족하는 $V(\mathbf{x})$ 를 **리아푸노프 함수(Lyapunov function)** 라 할 때 다음 정리가 성립합니다.

1. **리아푸노프 안정**: $D$ 위의 모든 $\mathbf{x}$ 에 대해 $\dot{V}(\mathbf{x}) \le 0$ 이면 $\mathbf{x}^*$ 는 **리아푸노프 안정**입니다.
2. **점근 안정**: $D$ 위의 모든 $\mathbf{x} \neq \mathbf{x}^*$ 에 대해 $\dot{V}(\mathbf{x}) < 0$ 이면 $\mathbf{x}^*$ 는 **점근 안정**입니다.
3. **전역 점근 안정**: $D = \mathbb{R}^n$ 전체에서 $\dot{V}(\mathbf{x}) < 0$ ($\mathbf{x} \neq \mathbf{x}^*$) 이고, $\|\mathbf{x}\|_2 \to \infty$ 일 때 $V(\mathbf{x}) \to \infty$ (**방사상 무한, radially unbounded**) 이면 $\mathbf{x}^*$ 는 **전역 점근 안정**입니다.

> [!NOTE]
> 방사상 무한 조건($\|\mathbf{x}\| \to \infty \implies V(\mathbf{x}) \to \infty$)이 빠지면 전역 점근 안정성이 깨질 수 있습니다. 예를 들어 $V(x_1, x_2) = \frac{x_1^2}{1 + x_1^2} + x_2^2$ 는 등위선 $V = c$ 가 $c \ge 1$ 일 때 닫히지 않고 무한히 열려 있어, $\dot{V} < 0$ 이어도 $x_1(t)$ 가 무한대로 도망갈 여지가 남습니다.

실제 물리계(예: 수치 예제 1의 감쇠 진자)에서는 총 역학적 에너지 $V(x_1, x_2) = 2(1 - \cos x_1) + \frac{1}{2}x_2^2$ 를 잡으면 $\dot{V} = -3x_2^2 \le 0$ 이 되어, 속도 $x_2 = 0$ 인 직선 위에서는 $\dot{V} = 0$ 이 됩니다. 이때 엄밀한 $\dot{V} < 0$ 은 아니지만, **라살의 불변 원리(LaSalle's invariance principle)** 에 의해 해는 $\dot{V} = 0$ 인 집합 안에서 영원히 머무를 수 있는 **최대 불변 집합**으로 수렴합니다. 속도 $x_2 = 0$ 이 계속 유지되려면 $\dot{x}_2 = -2\sin x_1 = 0$ 이어야 하므로 평형점 $(0, 0)$ 으로 수렴함이 보장됩니다.

??? note "수식 배경과 전개: 리아푸노프 궤도 미분과 선형 계의 리아푸노프 방정식"
    연쇄 법칙으로 $\dot{V}(\mathbf{x})$ 를 구하는 과정과, 선형 계에서 2차 형식 리아푸노프 함수를 찾는 대수 방정식을 유도합니다.

    - **기호 설명**:
      - $\nabla V(\mathbf{x}) = \left(\frac{\partial V}{\partial x_1}, \dots, \frac{\partial V}{\partial x_n}\right)^\top$: 스칼라 함수 $V$ 의 기울기(그래디언트) 벡터.
      - $P, Q \in \mathbb{R}^{n \times n}$: 대칭 양의 정부호 행렬($P = P^\top \succ 0$, $Q = Q^\top \succ 0$).

    1. **연쇄 법칙(Chain Rule)**: 궤적 $\mathbf{x}(t)$ 를 따라 $V(\mathbf{x}(t))$ 를 시간 $t$ 로 미분하면 다음과 같습니다.

    $$
    \frac{d}{dt} V(\mathbf{x}(t)) = \sum_{i=1}^n \frac{\partial V}{\partial x_i}(\mathbf{x}(t)) \frac{dx_i}{dt} = \sum_{i=1}^n \frac{\partial V}{\partial x_i}(\mathbf{x}) f_i(\mathbf{x}) = \nabla V(\mathbf{x})^\top \mathbf{f}(\mathbf{x})
    $$

    기하학적으로 $\nabla V(\mathbf{x})$ 는 등위면(level set) 바깥쪽을 가리키므로, $\nabla V^\top \mathbf{f} < 0$ 이라는 것은 속도 벡터 $\mathbf{f}$ 가 등위면의 **안쪽 방향**을 향해 들어온다는 뜻입니다.

    2. **선형 계와 연속 리아푸노프 방정식**: 선형 계 $\dot{\mathbf{x}} = A\mathbf{x}$ 에 대해 2차 형식 에너지 후보 $V(\mathbf{x}) = \mathbf{x}^\top P \mathbf{x}$ ($P \succ 0$) 를 잡습니다. 전치 규칙 $(\mathbf{x}^\top P \dot{\mathbf{x}})^\top = \dot{\mathbf{x}}^\top P \mathbf{x}$ 와 대칭성 $P^\top = P$ 를 쓰면 다음을 얻습니다.

    $$
    \dot{V}(\mathbf{x}) = \dot{\mathbf{x}}^\top P \mathbf{x} + \mathbf{x}^\top P \dot{\mathbf{x}} = (A\mathbf{x})^\top P \mathbf{x} + \mathbf{x}^\top P (A\mathbf{x}) = \mathbf{x}^\top (A^\top P + P A)\mathbf{x}
    $$

    따라서 어떤 양의 정부호 행렬 $Q \succ 0$ 에 대해 다음 **연속 리아푸노프 방정식(continuous Lyapunov equation)** 을 만족하는 $P \succ 0$ 를 찾을 수 있다면, $\dot{V}(\mathbf{x}) = -\mathbf{x}^\top Q \mathbf{x} < 0$ 이 되어 전역 점근 안정이 증명됩니다.

    $$
    A^\top P + P A = -Q
    $$

### 수치 예제 2: 선형화가 침묵하는 비선형 계의 전역 점근 안정성 증명

다음 2차원 비선형 계의 원점 $\mathbf{x}^* = (0, 0)^\top$ 에서의 안정성을 판정해 봅시다.

$$
\dot{x}_1 = -x_2 - x_1^3, \qquad \dot{x}_2 = x_1 - x_2^3
$$

1. **야코비안 선형화 시도**: $(0, 0)$ 에서 야코비안을 계산하면 비선형 3차항이 모두 사라집니다.

$$
J_{\mathbf{f}}(0, 0) =
\begin{bmatrix}
-3x_1^2 & -1 \\
1 & -3x_2^2
\end{bmatrix}_{(0,0)}
=
\begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
$$

특성방정식은 $\lambda^2 + 1 = 0$, 즉 $\lambda = \pm i$ (실수부 $0$) 입니다. 선형 계에서는 원점을 도는 원(중심)이지만, 비선형 계에서는 선형화만으로 안정·불안정을 **판정할 수 없습니다**.

2. **리아푸노프 함수 적용**: 방사상 무한이고 양의 정부호인 에너지 함수 $V(x_1, x_2) = \frac{1}{2}(x_1^2 + x_2^2)$ 를 선택합시다. 궤도 미분을 계산하면 다음과 같습니다.

$$
\dot{V}(x_1, x_2) = x_1 \dot{x}_1 + x_2 \dot{x}_2 = x_1(-x_2 - x_1^3) + x_2(x_1 - x_2^3) = -(x_1^4 + x_2^4)
$$

선형 회전 항($-x_1 x_2 + x_2 x_1 = 0$)이 정확히 상쇄되고, 4차 음항만 남습니다. 구체적인 점 $(x_1, x_2) = (2, 1)$ 에서의 값을 확인하면 다음과 같습니다.

$$
V(2, 1) = \frac{1}{2}(2^2 + 1^2) = 2.5, \qquad \dot{V}(2, 1) = -(2^4 + 1^4) = -17 < 0
$$

모든 $(x_1, x_2) \neq (0, 0)$ 에 대해 $\dot{V}(x_1, x_2) < 0$ 이고 $\|\mathbf{x}\|_2 \to \infty$ 일 때 $V \to \infty$ 이므로, 원점 $(0, 0)$ 은 **전역 점근 안정**입니다.

<figure markdown>
![리아푸노프 함수의 등위선과 비선형 계의 궤적](images/06-lyapunov-contours.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 리아푸노프 함수의 등위선과 궤적</span>

회색 원은 $V$ 의 등위선입니다. 선형화한 계는 주황 점선 원 위를 돌지만, 비선형 계의 궤적은 등위선을 안쪽으로 넘으며 원점으로 감겨 듭니다. 점 $(2, 1)$ 에서 속도 $\mathbf{f} = (-9, 1)^\top$ 은 $\nabla V = (2, 1)^\top$ 과 둔각을 이루어 $\dot{V} = -17$ 입니다. 오른쪽에서 $V$ 는 $2.5$ 에서 출발해 $V(1) = 0.3302$, $V(15) = 0.0222$ 로 줄어듭니다.
</figcaption>
</figure>

---

## 4. 경사 흐름(Gradient Flow)과 리아푸노프 관점의 최적화

### 목적 함수를 리아푸노프 함수로 읽기

미분 가능한 손실 함수 $L: \mathbb{R}^n \to \mathbb{R}$ 을 최소화하는 문제를 연속 시간 미분방정식으로 쓰면 **경사 흐름(gradient flow)** 이 됩니다.

$$
\dot{\mathbf{w}}(t) = -\nabla L(\mathbf{w}(t))
$$

이 방정식에서 평형점은 정확히 기울기가 $0$ 인 임계점 $\nabla L(\mathbf{w}^*) = \mathbf{0}$ 입니다. 만약 $\mathbf{w}^*$ 가 엄격한 극소점(또는 전역 최솟값)이라면, 리아푸노프 함수 후보를 $V(\mathbf{w}) = L(\mathbf{w}) - L(\mathbf{w}^*)$ 로 잡는 순간 리아푸노프 직접법이 자동으로 작동합니다.

$$
\dot{V}(\mathbf{w}) = \nabla L(\mathbf{w})^\top \dot{\mathbf{w}} = \nabla L(\mathbf{w})^\top \big(-\nabla L(\mathbf{w})\big) = -\|\nabla L(\mathbf{w})\|_2^2 \le 0
$$

임계점이 아닌 모든 곳에서 $\|\nabla L(\mathbf{w})\|_2 > 0$ 이므로 손실 $L(\mathbf{w}(t))$ 는 시간에 따라 **단조 감소**합니다. 즉, 경사 하강 동역학에서는 **손실 함수 그 자체가 리아푸노프 에너지 함수** 역할을 수행합니다([볼록 최적화](../convex-optimization/index.md)).

### 모멘텀과 감쇠 해밀턴 계(Heavy-Ball ODE)

기계학습에서 널리 쓰는 모멘텀 경사 하강법의 연속 극한은 2계 미분방정식인 **무거운 공(heavy-ball) 방정식**입니다.

$$
\ddot{\mathbf{w}}(t) + \gamma \dot{\mathbf{w}}(t) + \nabla L(\mathbf{w}(t)) = \mathbf{0} \qquad (\gamma > 0)
$$

속도 변수 $\mathbf{v} = \dot{\mathbf{w}}$ 를 도입해 1계 계로 쓰면 $\dot{\mathbf{w}} = \mathbf{v}$, $\dot{\mathbf{v}} = -\nabla L(\mathbf{w}) - \gamma \mathbf{v}$ 가 되며, 이는 앞선 수치 예제 1의 감쇠 단진자와 구조가 똑같습니다! 이때 운동 에너지와 퍼텐셜(손실) 에너지를 더한 총 에너지가 리아푸노프 함수가 됩니다.

$$
V(\mathbf{w}, \mathbf{v}) = \frac{1}{2}\|\mathbf{v}\|_2^2 + \big(L(\mathbf{w}) - L(\mathbf{w}^*)\big), \qquad \dot{V}(\mathbf{w}, \mathbf{v}) = -\gamma \|\mathbf{v}\|_2^2 \le 0
$$

마찰 계수 $\gamma > 0$ 가 운동 에너지를 끊임없이 소산시키므로 계는 안장점이나 골짜기 진동을 지나 극소점으로 수렴합니다.

??? note "수식 배경과 전개: PL 조건과 경사 흐름의 지수 수렴 속도"
    손실 함수가 폴략-워야소비치(Polyak–Łojasiewicz, PL) 조건을 만족할 때 경사 흐름이 왜 지수적 속도로 최솟값에 도달하는지 유도합니다.

    - **기호 설명**:
      - $L^* = \min_{\mathbf{w}} L(\mathbf{w})$: 손실 함수의 전역 최솟값.
      - $\mu > 0$: 함수의 곡률(기울기 성장 하한)을 나타내는 PL 상수. $\mu$-강볼록 함수는 항상 $\mu$-PL 조건을 만족합니다.

    1. **PL 부등식과 그뢴발(Grönwall) 형태 미분부등식**: $\mu$-PL 조건은 모든 $\mathbf{w} \in \mathbb{R}^n$ 에 대해 다음이 성립한다는 가정입니다.

    $$
    \frac{1}{2}\|\nabla L(\mathbf{w})\|_2^2 \ge \mu \big(L(\mathbf{w}) - L^*\big)
    $$

    2. **리아푸노프 함수 $V(t) = L(\mathbf{w}(t)) - L^*$ 의 시간 미분**: 앞서 구한 $\dot{V} = -\|\nabla L(\mathbf{w})\|_2^2$ 에 PL 부등식을 대입합니다.

    $$
    \frac{d}{dt}\big(L(\mathbf{w}(t)) - L^*\big) = -\|\nabla L(\mathbf{w}(t))\|_2^2 \le -2\mu \big(L(\mathbf{w}(t)) - L^*\big)
    $$

    3. **1계 선형 미분방정식([1장](01-first-order-ode.md)) 비교 원리**: 양변에 적분 인자 $e^{2\mu t}$ 를 곱하고 $0$ 부터 $t$ 까지 적분하면 다음 지수 감쇠 상계를 얻습니다.

    $$
    L(\mathbf{w}(t)) - L^* \le e^{-2\mu t}\big(L(\mathbf{w}(0)) - L^*\big)
    $$

    즉, 연속 시간 경사 흐름에서는 학습률 제한 없이 지수적으로 수렴합니다.

### 연속 경사 흐름에서 이산 경사 하강법으로

컴퓨터에서는 연속 흐름 $\dot{\mathbf{w}} = -\nabla L(\mathbf{w})$ 를 간격 $\eta$ (학습률)로 전진 오일러(forward Euler) 이산화하여 경사 하강법으로 구현합니다([4장](04-discretization-zoh.md), [수치해석](../numerical-analysis/index.md)).

$$
\mathbf{w}_{k+1} = \mathbf{w}_k - \eta \nabla L(\mathbf{w}_k)
$$

2차 정방 손실 $L(\mathbf{w}) = \frac{1}{2}\mathbf{w}^\top H \mathbf{w}$ ($H \succ 0$, 최대 고유값 $\mu_{\max}$) 에서 연속 흐름의 야코비안은 $-H$ 이므로 모든 $\eta$ 와 무관하게 항상 안정합니다. 반면 이산 오일러 사상의 선형 계수는 $I - \eta H$ 이므로, 모든 고유값 $1 - \eta \mu_i$ 의 절대값이 $1$ 보다 작아야 안정합니다.

$$
|1 - \eta \mu_{\max}| < 1 \iff 0 < \eta < \frac{2}{\mu_{\max}}
$$

학습률 $\eta$ 가 $2/\mu_{\max}$ 를 넘는 순간 연속 계에서는 없던 **이산 발산(안정성 붕괴)** 이 일어납니다. 이는 [4장](04-discretization-zoh.md)에서 본 ZOH/쌍선형 변환과 오일러 이산화의 안정 영역 차이가 실제 최적화에서 드러나는 모습입니다.

---

## AI·딥러닝과의 연결

1. **최적화 알고리즘의 연속 동역학 해석**: 표준 SGD, 모멘텀, [Adam](../../ai/llm-techniques/optimizer/01-adam.md), 그리고 직교화된 기울기 스텝을 쓰는 [Muon](../../ai/llm-techniques/optimizer/03-muon.md) 등은 모두 연속 시간 ODE 또는 편미분/경사 흐름의 이산화 변형으로 분석됩니다([9. 최적화 알고리즘](../../ai/d2l/09-optimization.md)). 학습률 상한과 웜업(warmup) 역시 이산화 안정성 조건($\eta < 2/\mu_{\max}$) 및 초기 대형 헤시안 고유값과 맞물려 있습니다.
2. **딥러닝 손실 지형과 안장점**: 다층 퍼셉트론([3. 다층 퍼셉트론](../../ai/d2l/03-mlp.md))과 트랜스포머의 고차원 손실 함수는 극소점보다 안장점(야코비안/헤시안의 양·음 고유값이 공존하는 지점)이 압도적으로 많습니다. 확률적 기울기(SGD)의 잡음과 모멘텀은 안장점의 불안정 고유방향($\operatorname{Re}(\lambda) > 0$)을 따라 빠르게 탈출하도록 돕습니다.
3. **순환 신경망(RNN)과 상태 공간 모델(SSM)의 기울기 폭발·소실**: 은닉 상태가 $\mathbf{h}_k = \phi(W_h \mathbf{h}_{k-1} + W_x \mathbf{x}_k)$ 로 갱신되는 [RNN](../../ai/d2l/06-rnn.md) 에서 시간 역전파(BPTT)는 각 시점의 야코비안 곱 $\prod_k J_k$ 를 포함합니다. 야코비안 고유값의 절대값이 $1$ 보다 크면 기울기 폭발, $1$ 보다 작으면 기울기 소실이 발생합니다. [7장](07-ssm-mamba-ai.md)의 상태 공간 모델(SSM)은 연속 계 행렬 $A$ 의 고유값 실수부를 음수로 제한해($\operatorname{Re}(\lambda(A)) < 0 \implies |\bar{\lambda}| < 1$) 리아푸노프 의미의 안정성을 구조적으로 보장합니다.
4. **강화학습(RL) 오프폴리시 발산과 수축 사상**: 함수 근사를 결합한 시간차 학습(TD)에서 온폴리시와 달리 오프폴리시 부트스트래핑은 사영 벨만 연산자의 행렬 $A$ 가 음의 정부호 조건을 깨뜨려(**치명적 3요소, Deadly Triad**) 가중치가 발산할 수 있습니다([10. 오프폴리시 근사](../../ai/rl/10-off-policy-approximation.md), [4. 동적 계획법](../../ai/rl/04-dynamic-programming.md)). 이때 학습 수렴성을 증명하는 핵심 도구 역시 2차 리아푸노프 함수와 수축 사상입니다.

---

## 정리

| 개념 | 핵심 수식 | 의미와 판정 범위 |
| :--- | :--- | :--- |
| 평형점 | $\mathbf{f}(\mathbf{x}^*) = \mathbf{0}$ | 속도 벡터가 $0$ 인 정지 상태 |
| 야코비안 선형화 | $\dot{\mathbf{u}} \approx J_{\mathbf{f}}(\mathbf{x}^*)\mathbf{u}$ | $\operatorname{Re}(\lambda_k) \neq 0$ (쌍곡점)일 때 **국소 안정성** 판정 |
| 리아푸노프 직접법 | $V \succ 0,\; \dot{V} = \nabla V^\top \mathbf{f} < 0$ | 비쌍곡점 및 **전역 점근 안정성**(방사상 무한 필요) 증명 |
| 연속 경사 흐름 | $\dot{\mathbf{w}} = -\nabla L(\mathbf{w})$ | 손실 $L(\mathbf{w}) - L^*$ 자체가 $\dot{V} = -\|\nabla L\|_2^2 \le 0$ 인 리아푸노프 함수 |
| 이산 오일러 한계 | $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla L(\mathbf{w}_k)$ | 안정 수렴 조건 $0 < \eta < 2/\mu_{\max}$ |

비선형 계의 안정성과 선형 계 고유값 조건($\operatorname{Re}(\lambda(A)) < 0$)을 손에 넣었으므로, 이제 [1장](01-first-order-ode.md)–[6장](06-nonlinear-stability.md)의 모든 수학을 한데 모아 현대 AI의 장문맥 시퀀스 모델인 **상태 공간 모델(SSM)과 Mamba** 가 어떻게 설계되었는지 [7장](07-ssm-mamba-ai.md)에서 확인합니다. ([미분방정식 책 목차](index.md))
