---
title: 7. 자동 미분과 딥러닝 적용
tags:
  - math
  - matrix-calculus
---

# 7. 자동 미분과 딥러닝 적용

지금까지 우리는 편미분, 야코비안, 연쇄 법칙, 행렬 미분, 헤시안, 소프트맥스 미분을 손으로 직접 전개했습니다. 하지만 수십억 개의 파라미터를 가진 트랜스포머 모델에서는 매번 손으로 미분 공식을 유도할 수 없습니다. PyTorch와 JAX 같은 딥러닝 프레임워크는 모든 연산을 계산 그래프로 기록하고 <strong>자동 미분(automatic differentiation, AD)</strong>으로 기계 정밀도 수준의 정확한 기울기를 계산합니다. 이 마지막 장에서는 <strong>정방향 모드(JVP)</strong>와 <strong>역방향 모드(VJP)</strong>가 수학적으로 행렬 곱셈의 괄호 묶기 차이에 불과함을 보이고, 역방향 모드가 안고 있는 **메모리-연산 트레이드오프**와 체크포인팅 해법을 정리한 뒤, 선형층·RNN·스케일드 내적 어텐션의 실제 기울기 흐름을 끝까지 추적합니다.

!!! info "원문과 자료"
    - 교재 1: Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* ([arXiv:1802.01528](https://arxiv.org/pdf/1802.01528)), Section 5–6 (Scalar & Vector Reverse-Mode AD, Neural Network Layers)
    - 교재 2: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning* ([mml-book.github.io](https://mml-book.github.io/)), Chapter 5 Vector Calculus (5.6절 Backpropagation and Automatic Differentiation)

## 1. 미분의 세 가지 방법과 계산 그래프

컴퓨터로 도함수를 구하는 방법은 크게 세 가지로 나뉩니다.

1. **수치 미분(numerical differentiation)**: 유한 차분 $\frac{f(\mathbf{x} + h\mathbf{e}_j) - f(\mathbf{x})}{h}$ 을 계산합니다. 구현이 단순하고 검증용으로 훌륭하지만, 입력 차원이 $n$ 일 때 함수를 $n + 1$ 번 평가해야 하므로 딥러닝에서는 너무 느리고, $h$ 가 너무 크면 절단 오차, 너무 작으면 반올림 오차가 커집니다([수치 해석](../numerical-analysis/index.md) 참고).
2. **기호 미분(symbolic differentiation)**: 수식 자체를 대수적으로 변형해 닫힌 형태의 도함수 식을 만듭니다. 곱의 법칙과 연쇄 법칙이 중첩되면 식의 길이가 기하급수적으로 불어나는 <strong>식 폭발(expression swell)</strong>이 일어나며, `if` 분기나 `for` 반복문이 들어간 프로그램에는 적용하기 어렵습니다.
3. **자동 미분(automatic differentiation, AD)**: 프로그램을 사칙연산, 지수, 로그, 행렬 곱 같은 <strong>기본 연산(primitive)</strong>들의 유향 비순환 그래프(DAG) 또는 <strong>벤게르트 테이프(Wengert list)</strong>로 분해한 뒤, 각 기본 연산에 국소 도함수를 적용하고 중간값을 재사용하면서 연쇄 법칙을 실행합니다. 수치 오차가 없는 정확한 값을 $O(1)$ 상수 배의 연산량으로 구할 수 있습니다.

---

## 2. 정방향 모드(JVP) vs 역방향 모드(VJP)

$L$ 개의 계층(또는 기본 연산)이 합성된 함수 $f = f_L \circ f_{L-1} \circ \dots \circ f_1 : \mathbb{R}^{n_0} \to \mathbb{R}^{n_L}$ 을 생각해 봅시다. 중간 상태를 $\mathbf{v}_0 = \mathbf{x}$, $\mathbf{v}_\ell = f_\ell(\mathbf{v}_{\ell-1})$ ($\ell = 1, \dots, L$), $\mathbf{y} = \mathbf{v}_L$ 이라 두면, [3장](03-chain-rule-backprop.md)의 연쇄 법칙에 의해 전체 야코비안 $J \in \mathbb{R}^{n_L \times n_0}$ 은 각 단계 야코비안 $J_\ell = \frac{\partial \mathbf{v}_\ell}{\partial \mathbf{v}_{\ell-1}} \in \mathbb{R}^{n_\ell \times n_{\ell-1}}$ 들의 행렬 곱입니다.

$$
J = J_L J_{L-1} \cdots J_2 J_1
$$

행렬 곱셈은 결합 법칙이 성립하므로 오른쪽부터 곱할 수도 있고, 왼쪽부터 곱할 수도 있습니다. **자동 미분의 두 모드는 정확히 이 괄호 묶기 방향의 차이**입니다.

### 정방향 모드: 야코비안-벡터 곱 (JVP)

입력 방향 벡터(시드, tangent) $\dot{\mathbf{v}}_0 = \dot{\mathbf{x}} \in \mathbb{R}^{n_0}$ 을 정하고, 순전파와 함께 오른쪽에서 왼쪽으로 괄호를 묶어 나갑니다.

$$
J \dot{\mathbf{x}} = J_L \left(J_{L-1} \cdots \left(J_2 \left(J_1 \dot{\mathbf{x}}\right)\right) \cdots \right)
$$

각 단계에서 계산하는 연산은 다음과 같습니다.

$$
\dot{\mathbf{v}}_\ell = J_\ell \dot{\mathbf{v}}_{\ell-1} \qquad (\ell = 1, \dots, L)
$$

이를 <strong>야코비안-벡터 곱(Jacobian-Vector Product, JVP)</strong>이라고 합니다. 시드 벡터를 표준 기저 벡터 $\dot{\mathbf{x}} = \mathbf{e}_j$ 로 두면 한 번의 통과로 야코비안 행렬 $J$ 의 <strong>$j$번째 열(입력 $x_j$ 가 모든 출력에 미치는 영향)</strong>을 얻습니다. 따라서 $n_0$ 차원 입력에 대한 전체 야코비안을 구하려면 정방향 모드를 $n_0$ 번 실행해야 합니다. 반면 중간 활성화를 저장할 필요 없이 현재 상태 $\mathbf{v}_\ell$ 과 접선 $\dot{\mathbf{v}}_\ell$ 만 유지하면 되므로 **추가 메모리 비용이 $O(1)$** 입니다.

### 역방향 모드: 벡터-야코비안 곱 (VJP)

출력 쪽 가중 벡터(수반 시드, cotangent / adjoint) $\bar{\mathbf{v}}_L = \bar{\mathbf{y}} \in \mathbb{R}^{n_L}$ 을 정하고, 왼쪽에서 오른쪽으로 괄호를 묶어 거꾸로 전파합니다. 야코비안의 전치를 취하면 열벡터 연산이 됩니다.

$$
J^\top \bar{\mathbf{y}} = J_1^\top \left(J_2^\top \cdots \left(J_{L-1}^\top \left(J_L^\top \bar{\mathbf{y}}\right)\right) \cdots \right)
$$

각 단계에서 계산하는 연산은 다음과 같습니다.

$$
\bar{\mathbf{v}}_{\ell-1} = J_\ell^\top \bar{\mathbf{v}}_\ell \qquad (\ell = L, L-1, \dots, 1)
$$

이를 <strong>벡터-야코비안 곱(Vector-Jacobian Product, VJP)</strong>이라고 합니다. 시드를 $\bar{\mathbf{y}} = \mathbf{e}_i$ 로 두면 한 번의 역전파로 $J$ 의 <strong>$i$번째 행(모든 입력이 $i$번째 출력에 미치는 영향)</strong>을 얻습니다. 특히 딥러닝처럼 입력 파라미터가 수억~수조 개($n_0 \gg 1$)이고 최종 손실은 스칼라 하나($n_L = 1$)인 경우, $\bar{v}_L = \frac{\partial L}{\partial L} = 1$ 로 두고 **단 한 번의 역방향 통과만으로 모든 파라미터의 그래디언트 $\nabla_{\mathbf{x}} L$ 을 동시에 얻습니다**.

| 비교 항목 | 정방향 모드 (JVP) | 역방향 모드 (VJP) |
| :--- | :--- | :--- |
| 괄호 묶기 | $J_L(\cdots (J_1 \dot{\mathbf{x}}))$ | $J_1^\top(\cdots (J_L^\top \bar{\mathbf{y}}))$ |
| 1회 실행 결과 | 야코비안 $J$ 의 **1개 열** (1입력 $\to$ 모든 출력) | 야코비안 $J$ 의 **1개 행** (모든 입력 $\to$ 1출력) |
| 전체 $J$ 계산 비용 | $O(n_0)$ 회 패스 | $O(n_L)$ 회 패스 |
| 메모리 사용량 | $O(1)$ (순전파와 동시 계산) | $O(L)$ (모든 비선형 중간 활성화 저장 필요) |
| 유리한 문제 | $n_0 \ll n_L$ (적은 입력, 많은 출력 / 헤시안-벡터 곱의 안쪽 미분) | $n_0 \gg n_L$ (딥러닝 학습: 많은 파라미터 $\to$ 스칼라 손실) |

??? note "수식 배경과 전개: 계산 그래프에서의 이원수(JVP)와 수반 변수(VJP)"
    **정방향 모드의 이원수(dual number) 해석**:
    제곱하면 $0$ 이 되는 허수 유사 기호 $\varepsilon$ ($\varepsilon^2 = 0$)을 도입해 각 변수를 $v + \dot{v}\varepsilon$ 꼴의 쌍으로 확장합니다. 다항식이나 매끄러운 함수의 테일러 1차 전개를 적용하면 다음이 성립합니다.

    $$
    f(v + \dot{v}\varepsilon) = f(v) + f'(v)\dot{v}\varepsilon
    $$

    예를 들어 두 이원수의 곱은 $(a + \dot{a}\varepsilon)(b + \dot{b}\varepsilon) = ab + (a\dot{b} + \dot{a}b)\varepsilon$ 이 되어, 실수부는 함숫값, $\varepsilon$ 계수부는 정확히 곱의 미분법 결과인 도함수를 동시에 산출합니다. 따라서 정방향 모드는 역전파 테이프 없이 순전파 한 번으로 함숫값과 방향 도함수를 함께 얻습니다.

    **역방향 모드의 수반 변수(adjoint variable) 누산**:
    계산 그래프의 중간 노드 $v_k$ 가 여러 후속 노드 $u \in \operatorname{Children}(v_k)$ 에 입력으로 들어갈 때(분기, fan-out), 다변수 연쇄 법칙에 따라 $v_k$ 의 수반 변수 $\bar{v}_k = \frac{\partial L}{\partial v_k}$ 는 모든 출력 경로의 기여도를 **더해서(accumulate)** 계산해야 합니다.

    $$
    \bar{v}_k = \sum_{u \in \operatorname{Children}(v_k)} \left(\frac{\partial u}{\partial v_k}\right)^\top \bar{u}
    $$

    이 "분기 = 역전파 시 기울기 합산" 규칙은 잔차 연결(residual connection) $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 나 가중치 공유(RNN, 임베딩 타이)가 있는 그래프에서 기울기가 여러 갈래에서 모여 더해지는 이유를 설명합니다.

### 수치 예제 1: $f(x_1, x_2) = x_1^2 x_2 + e^{x_1 - x_2}$ 의 정방향·역방향 추적

점 $(x_1, x_2) = (2, 2)$ 에서 $f(x_1, x_2) = x_1^2 x_2 + e^{x_1 - x_2}$ 의 편미분을 두 모드로 비교해 봅시다. 먼저 함수를 벤게르트 테이프(기본 연산의 열)로 분해합니다.

1. $v_1 = x_1 = 2$, $\quad v_2 = x_2 = 2$
2. $v_3 = v_1^2 = 4$
3. $v_4 = v_3 v_2 = 8$
4. $v_5 = v_1 - v_2 = 0$
5. $v_6 = e^{v_5} = e^0 = 1$
6. $y = v_7 = v_4 + v_6 = 9$

**정방향 모드 추적 ($\frac{\partial y}{\partial x_1}$ 를 구하기 위해 $\dot{x}_1 = 1, \dot{x}_2 = 0$ 시드)**

- $\dot{v}_1 = 1, \quad \dot{v}_2 = 0$
- $\dot{v}_3 = 2 v_1 \dot{v}_1 = 2(2)(1) = 4$
- $\dot{v}_4 = \dot{v}_3 v_2 + v_3 \dot{v}_2 = (4)(2) + (4)(0) = 8$
- $\dot{v}_5 = \dot{v}_1 - \dot{v}_2 = 1 - 0 = 1$
- $\dot{v}_6 = e^{v_5} \dot{v}_5 = (1)(1) = 1$
- $\dot{y} = \dot{v}_7 = \dot{v}_4 + \dot{v}_6 = 8 + 1 = 9$

$\frac{\partial y}{\partial x_2}$ 를 구하려면 $\dot{x}_1 = 0, \dot{x}_2 = 1$ 로 **한 번 더** 처음부터 실행해야 $\dot{y} = 3$ 을 얻습니다.

**역방향 모드 추적 ($\bar{v}_7 = 1$ 시드로 한 번에 두 편미분 모두 계산)**

테이프의 마지막 노드부터 거꾸로 각 부모 노드에 기울기를 **더해 줍니다(+=)**.

- $\bar{v}_7 = 1$
- $v_7 = v_4 + v_6 \implies \bar{v}_4 = \bar{v}_7 \cdot 1 = 1, \quad \bar{v}_6 = \bar{v}_7 \cdot 1 = 1$
- $v_6 = e^{v_5} \implies \bar{v}_5 = \bar{v}_6 \cdot e^{v_5} = 1 \cdot 1 = 1$
- $v_5 = v_1 - v_2 \implies \bar{v}_1 \mathrel{+}= \bar{v}_5 \cdot 1 = 1, \quad \bar{v}_2 \mathrel{+}= \bar{v}_5 \cdot (-1) = -1$
- $v_4 = v_3 v_2 \implies \bar{v}_3 = \bar{v}_4 \cdot v_2 = 1 \cdot 2 = 2, \quad \bar{v}_2 \mathrel{+}= \bar{v}_4 \cdot v_3 = 1 \cdot 4 = 4 \implies \bar{v}_2 = -1 + 4 = 3$
- $v_3 = v_1^2 \implies \bar{v}_1 \mathrel{+}= \bar{v}_3 \cdot (2v_1) = 2 \cdot 4 = 8 \implies \bar{v}_1 = 1 + 8 = 9$

단 한 번의 역방향 통과로 $\nabla f(2, 2) = [\bar{v}_1, \bar{v}_2]^\top = [9, 3]^\top$ 을 동시에 구했습니다. 직접 편미분 $\frac{\partial f}{\partial x_1} = 2x_1 x_2 + e^{x_1 - x_2} = 8 + 1 = 9$, $\frac{\partial f}{\partial x_2} = x_1^2 - e^{x_1 - x_2} = 4 - 1 = 3$ 과 정확히 일치합니다.

<figure markdown>
![같은 계산 그래프에서 정방향 모드와 역방향 모드가 미분을 전파하는 방향](images/07-forward-reverse-trace.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 같은 계산 그래프 위의 정방향·역방향 추적</span>

위는 시드 $\dot{x}_1 = 1$ 을 넣은 정방향 추적이고 $\dot{v}_7 = 9$ 를 얻습니다. 아래는 시드 $\bar{v}_7 = 1$ 을 넣은 역방향 추적입니다. $v_1$ 과 $v_2$ 는 두 노드로 갈라지므로 수반 변수가 두 경로의 합이 됩니다. 한 번의 역방향 통과로 $(\bar{v}_1, \bar{v}_2) = (9, 3)$ 을 얻습니다.
</figcaption>
</figure>

---

## 3. 메모리-연산 트레이드오프와 활성화 체크포인팅

역방향 모드는 딥러닝에 압도적인 연산 효율을 주지만, 치명적인 비용이 하나 있습니다. 역전파 공식 $\bar{\mathbf{v}}_{\ell-1} = J_\ell(\mathbf{v}_{\ell-1})^\top \bar{\mathbf{v}}_\ell$ 에서 국소 야코비안 $J_\ell$ 이 **순전파 때의 중간 활성화 값 $\mathbf{v}_{\ell-1}$ 에 의존하기 때문**입니다.

예를 들어:
- $\mathbf{y} = \mathbf{x} \mathbf{W}$ 의 가중치 기울기 $\bar{\mathbf{W}} = \mathbf{x}^\top \bar{\mathbf{y}}$ 는 순전파 입력 $\mathbf{x}$ 를 기억해야 계산할 수 있습니다.
- $\mathbf{a} = \operatorname{ReLU}(\mathbf{z})$ 는 어느 원소가 $z_i > 0$ 이었는지 마스크를 저장해야 합니다.
- $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$ 는 $\mathbf{p}$ 자체(또는 $\mathbf{z}$)를 저장해야 야코비안을 적용할 수 있습니다.

따라서 깊이 $L$, 폭 $d$, 배치 크기 $B$, 시퀀스 길이 $N$ 인 트랜스포머에서는 순전파 활성화를 GPU 메모리에 모두 저장할 경우 메모리 사용량이 **$O(L B N d)$** 로 증가하며, 긴 문맥 학습에서는 가중치 메모리보다 활성화 메모리가 훨씬 커집니다.

### 활성화 체크포인팅 (Activation / Gradient Checkpointing)

모든 활성화를 저장하는 대신, <strong>역전파 도중에 필요한 구간만 순전파를 다시 계산(recomputation)</strong>하면 연산량을 조금 더 쓰는 대가로 메모리를 극적으로 줄일 수 있습니다. 깊이 $L$ 인 직렬 네트워크를 세 가지 전략으로 비교하면 다음과 같습니다.

| 전략 | 활성화 메모리 | 총 연산량 (순전파 기준 배수) | 설명 |
| :--- | :--- | :--- | :--- |
| 전부 저장 (표준 역전파) | $O(L)$ | 순전파 $1\times$ + 역전파 $1\times$ | 모든 층의 활성화를 테이프에 보관 |
| 전부 재계산 (저장 없음) | $O(1)$ | 순전파 $O(L^2)$ + 역전파 $1\times$ | 매 층 역전파 때마다 $1$층부터 다시 계산 |
| **$\sqrt{L}$ 체크포인팅** | **$O(\sqrt{L})$** | **순전파 $2\times$ + 역전파 $1\times$** | $\sqrt{L}$ 간격으로만 체크포인트 저장 후 구간별 재계산 |

$\sqrt{L}$ 개마다 체크포인트를 두면, 역전파가 각 블록에 도달할 때 가장 가까운 체크포인트로부터 해당 블록의 $\sqrt{L}$ 개 층만 순전파를 한 번 더 돌리면 됩니다. 결과적으로 추가 순전파 비용은 전체 모델 기준 <strong>정확히 1회분($\sim 33\%$ 총 연산 증가)</strong>에 불과하지만 활성화 메모리는 $L$ 에서 $\sqrt{L}$ 로 급감합니다(예: $L = 100$ 층이면 메모리를 $10$배 절약).

이 원리의 연산 특화 버전이 **FlashAttention**의 역전파입니다. 어텐션에서는 $N \times N$ 크기의 점수 행렬 $\mathbf{S}$ 와 확률 행렬 $\mathbf{P}$ 를 느린 HBM 메모리에 저장하지 않고($O(N^2)$ 메모리 절약), 역전파 시 빠른 온칩 SRAM 안에서 블록 단위로 $\mathbf{S}$ 와 $\mathbf{P}$ 를 즉석에서 재계산해 연산량은 조금 늘리면서 메모리 대역폭 병목을 없앱니다.

---

## 4. 딥러닝 핵심 계층의 기울기 흐름

이제 지금까지 배운 행렬 미분과 VJP 규칙을 딥러닝의 세 가지 대표 구조에 적용해 기울기가 어떻게 흐르는지 살펴봅시다.

### 1) 선형층과 배치 행렬 곱 (MLP)

배치 입력 $\mathbf{X} \in \mathbb{R}^{B \times d_{\text{in}}}$, 가중치 $\mathbf{W} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$, 편향 $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ 에 대한 선형층 순전파는 다음과 같습니다.

$$
\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top \in \mathbb{R}^{B \times d_{\text{out}}}
$$

여기서 $\mathbf{1} \in \mathbb{R}^B$ 는 모든 원소가 $1$ 인 열벡터로, 편향을 배치의 모든 행에 브로드캐스팅하는 역할을 합니다. [4장](04-matrix-derivatives.md)의 트레이스 트릭 $dL = \operatorname{tr}(\bar{\mathbf{Y}}^\top d\mathbf{Y})$ 를 적용하면 상류 기울기 $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}} L \in \mathbb{R}^{B \times d_{\text{out}}}$ 로부터 세 기울기를 즉시 얻습니다.

$$
\bar{\mathbf{W}} = \mathbf{X}^\top \bar{\mathbf{Y}}, \qquad \bar{\mathbf{X}} = \bar{\mathbf{Y}} \mathbf{W}^\top, \qquad \bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top \mathbf{1} = \sum_{i=1}^{B} \bar{\mathbf{Y}}_{i,:}^\top
$$

배치 차원 $B$ 에서 브로드캐스팅(복사 분기)이 일어났던 편향 $\mathbf{b}$ 의 역전파가 배치 방향 **합산**으로 바뀌는 점이 2절의 분기 누산 규칙과 정확히 일치합니다.

### 2) 순환 신경망과 시간에 따른 역전파 (RNN / BPTT)

시퀀스 데이터 $\mathbf{x}_1, \dots, \mathbf{x}_T$ 를 처리하는 기본 RNN은 매 시점 $t$ 마다 **동일한 가중치 $\mathbf{W}_{hh}, \mathbf{W}_{xh}$** 를 반복 사용합니다.

$$
\mathbf{a}_t = \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b}, \qquad \mathbf{h}_t = \phi(\mathbf{a}_t)
$$

가중치 공유는 계산 그래프에서 $\mathbf{W}_{hh}$ 가 시점 $1, \dots, T$ 로 분기하는 구조이므로, 전체 손실 $L = \sum_{t=1}^T L_t$ 에 대한 기울기는 모든 시점의 기여를 더하고, 각 시점 $t$ 의 손실은 과거 시점 $k \le t$ 로 야코비안 곱을 거슬러 내려갑니다(**Backpropagation Through Time, BPTT**).

$$
\frac{\partial L}{\partial \mathbf{W}_{hh}} = \sum_{t=1}^{T} \sum_{k=1}^{t} \left(\frac{\partial L_t}{\partial \mathbf{h}_t} \prod_{j=k+1}^{t} \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}\right) \frac{\partial^+ \mathbf{h}_k}{\partial \mathbf{W}_{hh}}
$$

여기서 $\frac{\partial^+ \mathbf{h}_k}{\partial \mathbf{W}_{hh}}$ 는 시점 $k$ 에서 직접 들어가는 미분이며, 한 스텝 전이 야코비안은 $\frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \operatorname{diag}(\phi'(\mathbf{a}_j)) \mathbf{W}_{hh}$ 입니다. $t - k$ 가 길어지면 이 행렬 곱은 사실상 $\mathbf{W}_{hh}$ 의 $(t - k)$ 제곱처럼 작동합니다. 따라서 $\mathbf{W}_{hh}$ 의 최대 특잇값이 $1$ 보다 작고 $\lvert \phi' \rvert \le 1$ (예: $\tanh$)이면 기울기가 지수적으로 $0$ 에 수렴하는 <strong>기울기 소실(vanishing gradient)</strong>이 발생합니다. 최대 특잇값이 $1$ 보다 크면 기하급수적으로 커지는 <strong>기울기 폭발(exploding gradient)</strong>이 발생할 수 있습니다.

<figure markdown>
![RNN 에서 시점을 거슬러 올라갈수록 기울기 노름이 줄거나 커지는 모습](images/07-rnn-gradient-norm.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> BPTT 에서 기울기 노름의 변화</span>

은닉 차원 $32$ 인 RNN 에서 전이 야코비안의 전치를 $59$번 곱한 결과입니다. $\mathbf{W}_{hh}$ 는 직교 행렬에 $0.9$ 또는 $1.1$ 을 곱해 만들었습니다. $0.9$ 일 때는 상한 $0.9^{t-k}$ 아래에서 지수적으로 줄어듭니다. $1.1$ 일 때 $\tanh$ 는 포화 때문에 커지지 않고, 항등 활성화는 $1.1^{59} \approx 277$ 배까지 커집니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: RNN 시간 역전파(BPTT)와 야코비안 곱의 소실·폭주"
    시점 $t$ 의 손실 $L_t$ 만 떼어 놓고, 시간 $k < t$ 에서의 은닉 상태 $\mathbf{h}_k$ 에 대한 수반 기울기 $\bar{\mathbf{h}}_k^{(t)} = \left(\frac{\partial L_t}{\partial \mathbf{h}_k}\right)^\top$ 를 유도해 봅시다(여기서 기울기는 열벡터로 취급합니다).

    시점 $j$ 에서 $\mathbf{h}_j = \phi(\mathbf{W}_{hh} \mathbf{h}_{j-1} + \mathbf{W}_{xh}\mathbf{x}_j + \mathbf{b})$ 이므로 $\mathbf{a}_j = \mathbf{W}_{hh}\mathbf{h}_{j-1} + \mathbf{W}_{xh}\mathbf{x}_j + \mathbf{b}$ 라 두면 연쇄 법칙에 의해 한 스텝 야코비안은 다음과 같습니다.

    $$
    J_j = \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \frac{\partial \mathbf{h}_j}{\partial \mathbf{a}_j} \frac{\partial \mathbf{a}_j}{\partial \mathbf{h}_{j-1}} = \operatorname{diag}(\phi'(\mathbf{a}_j)) \mathbf{W}_{hh}
    $$

    여기서 $\operatorname{diag}(\phi'(\mathbf{a}_j))$ 는 원소별 활성화 $\phi$ 의 대각 야코비안입니다. 이제 $t$ 에서 $k$ 까지 연쇄 법칙을 거꾸로 적용하면 전이 야코비안의 전치 곱이 나타납니다.

    $$
    \bar{\mathbf{h}}_k^{(t)} = J_{k+1}^\top J_{k+2}^\top \cdots J_t^\top \left(\nabla_{\mathbf{h}_t} L_t\right) = \left(\prod_{j=k+1}^{t} \mathbf{W}_{hh}^\top \operatorname{diag}(\phi'(\mathbf{a}_j))\right) \nabla_{\mathbf{h}_t} L_t
    $$

    행렬 노름의 부분곱셈 성질 $\|AB\|_2 \le \|A\|_2 \|B\|_2$ 을 적용하고, $\lvert \phi'(a) \rvert \le \gamma$ ($\tanh$ 는 $\gamma = 1$, 시그모이드는 $\gamma = 0.25$)라고 두면 노름 상한을 얻습니다.

    $$
    \left\|\bar{\mathbf{h}}_k^{(t)}\right\|_2 \le \left(\gamma \, \|\mathbf{W}_{hh}\|_2\right)^{t - k} \left\|\nabla_{\mathbf{h}_t} L_t\right\|_2
    $$

    - $\gamma \|\mathbf{W}_{hh}\|_2 < 1$ 이면 $t - k$ 가 커질수록 지수적으로 $0$ 으로 감쇠해 장기 의존성을 학습할 수 없습니다(기울기 소실).
    - 반대로 기울기가 지수적으로 커지려면 $\gamma \|\mathbf{W}_{hh}\|_2 > 1$ 이어야 합니다(기울기 폭발의 필요조건이며 충분조건은 아닙니다). 이 조건에서 활성화가 포화하지 않아 $\phi'$ 가 $\gamma$ 근처에 머물면 야코비안 곱이 지수적으로 커질 수 있습니다.

    실무에서는 기울기 폭발을 <strong>그래디언트 클리핑(gradient clipping)</strong>으로 제어하고, 기울기 소실은 LSTM/GRU의 덧셈 기반 셀 상태 경로($\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \dots$, $\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \operatorname{diag}(\mathbf{f}_t)$)나 트랜스포머의 어텐션·잔차 연결처럼 시간 간 지름길을 만들어 해결합니다.

### 3) 스케일드 내적 어텐션 (Scaled Dot-Product Attention)

트랜스포머의 핵심 연산인 스케일드 내적 어텐션은 시퀀스 길이 $N$, 헤드 차원 $d_k$ 에 대해 $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{N \times d_k}$ 로부터 다음 세 단계로 출력 $\mathbf{O} \in \mathbb{R}^{N \times d_k}$ 를 만듭니다(이해하기 쉽게 $\mathbf{V}$ 의 열 차원도 $d_k$ 로 둡니다).

$$
\mathbf{S} = \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} \in \mathbb{R}^{N \times N}, \qquad \mathbf{P} = \operatorname{softmax}_{\text{row}}(\mathbf{S}) \in \mathbb{R}^{N \times N}, \qquad \mathbf{O} = \mathbf{P}\mathbf{V} \in \mathbb{R}^{N \times d_k}
$$

상류 기울기 $\bar{\mathbf{O}} = \nabla_{\mathbf{O}} L \in \mathbb{R}^{N \times d_k}$ 가 주어졌을 때, 역전파는 세 단계를 거꾸로 통과합니다.

1. **가중합 $\mathbf{O} = \mathbf{P}\mathbf{V}$ 통과**:

$$
\bar{\mathbf{V}} = \mathbf{P}^\top \bar{\mathbf{O}}, \qquad \bar{\mathbf{P}} = \bar{\mathbf{O}} \mathbf{V}^\top
$$

2. **행별 소프트맥스 $\mathbf{P} = \operatorname{softmax}_{\text{row}}(\mathbf{S})$ 통과**:
    [6장](06-log-derivative-softmax.md)에서 유도한 소프트맥스 VJP 공식을 $\mathbf{S}$ 의 각 행 $i = 1, \dots, N$ 에 독립적으로 적용합니다. $D_i = \sum_{j=1}^N \bar{P}_{ij} P_{ij}$ 라 두면 행렬 형태로 한 번에 적힙니다.

$$
\mathbf{d} = (\bar{\mathbf{P}} \odot \mathbf{P}) \mathbf{1} \in \mathbb{R}^N, \qquad \bar{\mathbf{S}} = \mathbf{P} \odot \left(\bar{\mathbf{P}} - \mathbf{d}\mathbf{1}^\top\right)
$$

    소프트맥스 야코비안의 $J\mathbf{1} = \mathbf{0}$ 성질 때문에 **$\bar{\mathbf{S}}$ 의 모든 행 합은 항상 $0$** 이 됩니다. 이는 커스텀 어텐션 역전파 커널을 디버깅할 때 유용한 불변량 검산 기준입니다.
3. **스케일링과 $\mathbf{Q}\mathbf{K}^\top$ 통과**:

$$
\bar{\mathbf{Q}} = \frac{1}{\sqrt{d_k}} \bar{\mathbf{S}} \mathbf{K}, \qquad \bar{\mathbf{K}} = \frac{1}{\sqrt{d_k}} \bar{\mathbf{S}}^\top \mathbf{Q}
$$

이 식은 왜 $\frac{1}{\sqrt{d_k}}$ 스케일링이 필수적인지 미분 관점에서 명확히 설명합니다. $\mathbf{q}, \mathbf{k}$ 의 각 성분이 평균 $0$, 분산 $1$ 일 때 내적 $\mathbf{q}^\top \mathbf{k}$ 의 분산은 $d_k$ 가 됩니다. $\sqrt{d_k}$ 로 나누지 않으면 $d_k$ 가 클수록 점수 $\mathbf{S}$ 의 분산이 커져 $\mathbf{P}$ 가 한 위치에만 $1$ 이 몰리는 원-핫 분포로 포화합니다. 그러면 $\bar{\mathbf{S}} = \mathbf{P} \odot (\bar{\mathbf{P}} - \mathbf{d}\mathbf{1}^\top)$ 에서 $\mathbf{P}$ 가 $0$ 또는 $1$ 에 붙으면서($P_{ij} \approx 0$ 이거나 $\bar{P}_{ij} - D_i \approx 0$) **$\bar{\mathbf{S}} \approx \mathbf{0}$ 이 되어 $\mathbf{Q}, \mathbf{K}$ 로 흐르는 기울기가 소실**됩니다.

<figure markdown>
![점수 배율이 커질 때 어텐션 확률의 포화와 점수 기울기의 소실](images/07-attention-saturation.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 점수가 커질 때 소프트맥스 포화와 기울기 소실</span>

아래 수치 예제 2의 2행 점수 $[1, 0]$ 을 $[c, 0]$ 으로 키웠습니다. 상류 기울기는 $\bar{\mathbf{P}}$ 의 2행 $[1, 0]$ 을 그대로 썼습니다. $c = 1$ 에서 $P_{21} \approx 0.7311$, $\bar{S}_{21} \approx 0.1966$ 입니다. $c = 10$ 이면 확률은 거의 $1$ 이 되고 기울기는 약 $4.5 \times 10^{-5}$ 로 줄어듭니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 어텐션 역전파의 행렬 미분 전체 유도"
    [4장](04-matrix-derivatives.md)의 프로베니우스 내적과 트레이스 트릭 $dL = \operatorname{tr}(\bar{\mathbf{O}}^\top d\mathbf{O})$ 를 사용해 3단계 역전파 공식을 처음부터 유도해 봅시다.

    **1단계 ($\mathbf{O} = \mathbf{P}\mathbf{V}$)**:
    전미분을 취하면 $d\mathbf{O} = (d\mathbf{P})\mathbf{V} + \mathbf{P}(d\mathbf{V})$ 입니다.

    $$
    dL = \operatorname{tr}\!\left(\bar{\mathbf{O}}^\top (d\mathbf{P})\mathbf{V}\right) + \operatorname{tr}\!\left(\bar{\mathbf{O}}^\top \mathbf{P}(d\mathbf{V})\right)
    $$

    트레이스의 순환 성질 $\operatorname{tr}(ABC) = \operatorname{tr}(CAB)$ 을 첫째 항에 적용하면 $\operatorname{tr}(\mathbf{V}\bar{\mathbf{O}}^\top d\mathbf{P}) = \operatorname{tr}((\bar{\mathbf{O}}\mathbf{V}^\top)^\top d\mathbf{P})$ 가 됩니다. 둘째 항은 $\operatorname{tr}((\mathbf{P}^\top \bar{\mathbf{O}})^\top d\mathbf{V})$ 입니다. 따라서 $dL = \operatorname{tr}(\bar{\mathbf{P}}^\top d\mathbf{P}) + \operatorname{tr}(\bar{\mathbf{V}}^\top d\mathbf{V})$ 와 비교해 다음을 얻습니다.

    $$
    \bar{\mathbf{P}} = \bar{\mathbf{O}}\mathbf{V}^\top, \qquad \bar{\mathbf{V}} = \mathbf{P}^\top \bar{\mathbf{O}}
    $$

    **2단계 ($\mathbf{P} = \operatorname{softmax}_{\text{row}}(\mathbf{S})$)**:
    소프트맥스는 $\mathbf{S}$ 의 각 행 $\mathbf{s}_i^\top \in \mathbb{R}^{1 \times N}$ 에 독립적으로 적용되어 $\mathbf{p}_i^\top$ 를 만듭니다. 따라서 $dL$ 도 각 행의 내적 합으로 분리됩니다.

    $$
    \operatorname{tr}(\bar{\mathbf{P}}^\top d\mathbf{P}) = \sum_{i=1}^{N} \bar{\mathbf{p}}_i^\top d\mathbf{p}_i = \sum_{i=1}^{N} \bar{\mathbf{p}}_i^\top J_{\operatorname{softmax}}(\mathbf{s}_i) d\mathbf{s}_i
    $$

    [6장](06-log-derivative-softmax.md) 2절의 소프트맥스 VJP 공식 $J_{\operatorname{softmax}}(\mathbf{s}_i)^\top \bar{\mathbf{p}}_i = \mathbf{p}_i \odot (\bar{\mathbf{p}}_i - (\mathbf{p}_i^\top \bar{\mathbf{p}}_i)\mathbf{1})$ 을 대입합니다. 여기서 스칼라 $D_i = \mathbf{p}_i^\top \bar{\mathbf{p}}_i = \sum_{j=1}^N \bar{P}_{ij} P_{ij}$ 는 행렬 $\bar{\mathbf{P}} \odot \mathbf{P}$ 의 $i$번째 행 합입니다. 이를 모든 행 $i=1,\dots,N$ 에 대해 쌓으면 다음을 얻습니다.

    $$
    \bar{\mathbf{S}} = \mathbf{P} \odot \left(\bar{\mathbf{P}} - \mathbf{d}\mathbf{1}^\top\right), \qquad \mathbf{d} = (\bar{\mathbf{P}} \odot \mathbf{P})\mathbf{1}
    $$

    **3단계 ($\mathbf{S} = \frac{1}{\sqrt{d_k}} \mathbf{Q}\mathbf{K}^\top$)**:
    전미분은 $d\mathbf{S} = \frac{1}{\sqrt{d_k}}\left((d\mathbf{Q})\mathbf{K}^\top + \mathbf{Q}(d\mathbf{K})^\top\right)$ 입니다. 트레이스에 대입해 정리합니다.

    $$
    \operatorname{tr}(\bar{\mathbf{S}}^\top d\mathbf{S}) = \frac{1}{\sqrt{d_k}}\operatorname{tr}\!\left(\bar{\mathbf{S}}^\top (d\mathbf{Q})\mathbf{K}^\top\right) + \frac{1}{\sqrt{d_k}}\operatorname{tr}\!\left(\bar{\mathbf{S}}^\top \mathbf{Q}(d\mathbf{K})^\top\right)
    $$

    첫째 항은 순환 이동으로 $\operatorname{tr}((\frac{1}{\sqrt{d_k}}\bar{\mathbf{S}}\mathbf{K})^\top d\mathbf{Q})$ 가 되고, 둘째 항은 전치 불변성 $\operatorname{tr}(A^\top) = \operatorname{tr}(A)$ 를 써서 $\frac{1}{\sqrt{d_k}}\operatorname{tr}(d\mathbf{K}\, \mathbf{Q}^\top \bar{\mathbf{S}}) = \operatorname{tr}((\frac{1}{\sqrt{d_k}}\bar{\mathbf{S}}^\top \mathbf{Q})^\top d\mathbf{K})$ 로 변형합니다. 결과적으로 다음을 얻습니다.

    $$
    \bar{\mathbf{Q}} = \frac{1}{\sqrt{d_k}} \bar{\mathbf{S}}\mathbf{K}, \qquad \bar{\mathbf{K}} = \frac{1}{\sqrt{d_k}} \bar{\mathbf{S}}^\top \mathbf{Q}
    $$

### 수치 예제 2: 2-토큰 어텐션 역전파 검산

길이 $N = 2$, $d_k = 1$ 인 어텐션에서 점수 행렬 $\mathbf{S} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix}$ 와 값 행렬 $\mathbf{V} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}$ 가 주어지고, 상류 기울기가 $\bar{\mathbf{O}} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix}$ 라고 합시다.

**순전파**:
1행의 소프트맥스는 $\mathbf{p}_1^\top = [0.5, 0.5]$, 2행은 $\mathbf{p}_2^\top = [\frac{e}{e+1}, \frac{1}{e+1}] \approx [0.7311, 0.2689]$ 입니다.

$$
\mathbf{P} \approx \begin{bmatrix} 0.5000 & 0.5000 \\ 0.7311 & 0.2689 \end{bmatrix}, \qquad \mathbf{O} = \mathbf{P}\mathbf{V} \approx \begin{bmatrix} 0.5000 & 1.0000 \\ 0.7311 & 0.5379 \end{bmatrix}
$$

**역전파**:
1. $\bar{\mathbf{V}} = \mathbf{P}^\top \bar{\mathbf{O}}$ 및 $\bar{\mathbf{P}} = \bar{\mathbf{O}} \mathbf{V}^\top$:

$$
\bar{\mathbf{V}} = \begin{bmatrix} 0.5000 & 0.7311 \\ 0.5000 & 0.2689 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 1.2311 & 0.5000 \\ 0.7689 & 0.5000 \end{bmatrix}, \qquad \bar{\mathbf{P}} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 1 & 0 \end{bmatrix}
$$

2. 행별 소프트맥스 보정 벡터 $\mathbf{d} = (\bar{\mathbf{P}} \odot \mathbf{P})\mathbf{1}$:
    - $D_1 = 1(0.5) + 2(0.5) = 1.5000$
    - $D_2 = 1(0.7311) + 0(0.2689) = 0.7311$
3. 점수 행렬 기울기 $\bar{\mathbf{S}} = \mathbf{P} \odot (\bar{\mathbf{P}} - \mathbf{d}\mathbf{1}^\top)$:

$$
\bar{\mathbf{S}} \approx \begin{bmatrix} 0.5000(1 - 1.5) & 0.5000(2 - 1.5) \\ 0.7311(1 - 0.7311) & 0.2689(0 - 0.7311) \end{bmatrix} \approx \begin{bmatrix} -0.2500 & 0.2500 \\ 0.1966 & -0.1966 \end{bmatrix}
$$

$\bar{\mathbf{S}}$ 의 1행 합은 $-0.25 + 0.25 = 0$, 2행 합은 $0.1966 - 0.1966 = 0$ 으로, 소프트맥스 이동 불변성에 의한 검산 조건이 정확히 성립함을 볼 수 있습니다. 또한 1행에서는 $V_2$ 의 두 번째 성분이 $2$ 로 커서 두 번째 토큰에 더 집중하도록 $S_{12}$ 기울기가 양수($+0.25$)가 되고, 2행에서는 $\bar{\mathbf{O}}_{2,:} = [1, 0]$ 이 첫 번째 성분만 키우길 원하므로 $V_1$ 쪽 토큰을 더 주목하도록 $S_{21}$ 기울기가 양수($+0.1966$)가 됩니다.

---

## AI·딥러닝과의 연결

- **신경망 최적화와 아키텍처**: [다층 퍼셉트론](../../ai/d2l/03-mlp.md)의 선형층 역전파, [순환 신경망](../../ai/d2l/06-rnn.md)의 시간 역전파(BPTT)와 기울기 소실·폭주, [어텐션과 트랜스포머](../../ai/d2l/08-attention-transformer.md)의 잔차 연결과 계층 정규화가 왜 기울기 흐름을 안정화하는지 이 장의 야코비안 곱 구조로 일관되게 이해할 수 있습니다.
- **스케일드 내적 어텐션과 선형 어텐션·상태 공간 모델**: [스케일드 내적 어텐션](../../ai/attention/01-scaled-dot-product.md)에서 FlashAttention이 역전파 시 $\mathbf{S}, \mathbf{P}$ 를 HBM에 저장하지 않고 재계산하는 전략은 3절의 메모리-연산 트레이드오프 그 자체입니다. 또한 [선형 어텐션](../../ai/attention/07-linear-attention.md), [KDA](../../ai/attention/09-kda.md), 그리고 [Mamba](../../llm-models/nvidia-mamba.md) 같은 현대적 순환·상태 공간 모델은 소프트맥스 대신 커널이나 게이트 기반 상태 전이를 사용해 긴 시퀀스에서도 기울기 소실과 $O(N^2)$ 메모리 병목을 동시에 극복합니다.
- **정규화와 옵티마이저**: [정규화와 로짓 안정화](../../ai/llm-techniques/03-normalization.md)는 순전파와 역전파의 야코비안 특잇값을 $1$ 부근으로 유지하는 기법이며, 이렇게 역방향 자동 미분으로 얻은 기울기는 [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam](../../ai/llm-techniques/optimizer/01-adam.md), [Muon](../../ai/llm-techniques/optimizer/03-muon.md) 같은 옵티마이저로 전달되어 파라미터를 갱신합니다. 특히 2차 최적화나 Hessian-Vector Product($Hv = \nabla (\nabla L^\top v)$)를 구할 때는 역방향 모드 위에 정방향 모드를 한 겹 더 얹는 **forward-over-reverse AD**가 표준적으로 쓰입니다.

---

## 정리

| 주제 | 핵심 수식 / 원리 | 기억할 포인트 |
| :--- | :--- | :--- |
| 정방향 모드 (JVP) | $\dot{\mathbf{v}}_\ell = J_\ell \dot{\mathbf{v}}_{\ell-1}$ | 한 번에 야코비안의 1개 열, $O(1)$ 활성화 메모리, $n_0 \ll n_L$ 에 유리 |
| 역방향 모드 (VJP) | $\bar{\mathbf{v}}_{\ell-1} = J_\ell^\top \bar{\mathbf{v}}_\ell$ | 한 번에 야코비안의 1개 행, 딥러닝($n_0 \gg n_L=1$) 표준 |
| 활성화 체크포인팅 | $\sqrt{L}$ 간격 저장 + 구간 재계산 | 활성화 메모리 $O(L) \to O(\sqrt{L})$, 연산 약 $1.33\times$ |
| 선형층 역전파 | $\bar{\mathbf{W}} = \mathbf{X}^\top \bar{\mathbf{Y}}, \; \bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ | 배치 편향은 브로드캐스팅의 역인 합산 $\bar{\mathbf{Y}}^\top \mathbf{1}$ |
| RNN (BPTT) | $\bar{\mathbf{h}}_k \sim \prod_{j=k+1}^t J_j^\top \bar{\mathbf{h}}_t$ | 전이 야코비안의 반복 곱으로 소실·폭주 발생 |
| 어텐션 역전파 | $\bar{\mathbf{S}} = \mathbf{P} \odot (\bar{\mathbf{P}} - \mathbf{d}\mathbf{1}^\top)$ | $\bar{\mathbf{S}}$ 의 행 합 $= 0$, $1/\sqrt{d_k}$ 스케일링으로 소프트맥스 포화 방지 |

이로써 스칼라 편미분([1장](01-scalar-partial-derivatives.md))과 야코비안([2장](02-vector-jacobian.md))에서 출발해 연쇄 법칙([3장](03-chain-rule-backprop.md)), 행렬 미분([4장](04-matrix-derivatives.md)), 헤시안과 2차 근사([5장](05-hessian-taylor.md)), 소프트맥스와 로그-미분 트릭([6장](06-log-derivative-softmax.md)), 그리고 자동 미분과 딥러닝 계층까지 다변수 미적분과 행렬 미분의 전 과정을 완주했습니다. 전체 로드맵은 [다변수 미적분과 행렬 미분 개요](index.md)에서 다시 확인할 수 있습니다.
