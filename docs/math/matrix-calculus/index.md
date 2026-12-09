---
title: 다변수 미적분과 행렬 미분
tags:
  - math
  - matrix-calculus
---

# 다변수 미적분과 행렬 미분

딥러닝의 역전파, 야코비안, 헤시안, 행렬 미분, 로그-미분 트릭을 다변수 미적분 기초부터 단계별로 정리합니다.

인공신경망을 학습시킨다는 것은 결국 수백만 개에서 수천억 개에 이르는 스칼라·벡터·행렬 가중치에 대해 손실 함수(loss function)의 변화율을 계산하고, 손실이 줄어드는 방향으로 매개변수를 조금씩 옮기는 과정입니다. 단변수 미적분에서 함수 $f(x)$ 의 도함수 $f'(x)$ 를 구해 최솟값을 찾던 원리는, 입력과 출력이 벡터와 행렬로 확장되면 **그래디언트(gradient)**, **야코비안(Jacobian)**, **헤시안(Hessian)**, 그리고 **행렬 미분(matrix calculus)** 으로 이어집니다.

이 노트는 스칼라 함수의 편미분과 방향 도함수에서 출발해 벡터 함수의 야코비안, 다변수 연쇄 법칙과 역전파, 아다마르 곱(Hadamard product)을 활용한 행렬 미분, 2차 테일러 근사와 헤시안, 소프트맥스 및 정책 경사(policy gradient)의 로그-미분 트릭, 그리고 현대 자동 미분(automatic differentiation) 엔진의 원리까지 한 흐름으로 엮어 설명합니다.

!!! info "원문과 자료"

    - 주 교재 1: Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* (arXiv:1802.01528, <https://arxiv.org/pdf/1802.01528>)
    - 주 교재 2: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning* — 5장 Vector Calculus (<https://mml-book.github.io/>)

## 목차

| 장 | 다루는 내용 | 핵심 개념 |
| --- | --- | --- |
| [1. 스칼라와 편미분, 그래디언트](01-scalar-partial-derivatives.md) | 편미분의 정의, 방향 도함수, 그래디언트 벡터, 등위면과 최대 상승 방향, 경사 하강 직관을 다룹니다. | $\frac{\partial f}{\partial x_i}$, $D_{\mathbf{u}} f$, $\nabla f(\mathbf{x})$ |
| [2. 벡터 함수와 야코비안 행렬](02-vector-jacobian.md) | 벡터-입력·벡터-출력 함수의 1차 미분인 야코비안 행렬과 분자/분모 레이아웃 규약을 다룹니다. | $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$, 레이아웃 규약 |
| [3. 다변수 연쇄 법칙과 역전파](03-chain-rule-backprop.md) | 합성 함수의 연쇄 법칙을 야코비안 곱으로 표현하고, 계산 그래프 위의 역전파(backpropagation)를 유도합니다. | 전방향/역방향 연쇄 법칙, VJP |
| [4. 행렬 미분과 아다마르 곱](04-matrix-derivatives.md) | 원소별 연산과 아다마르 곱, 선형 계층 $Y = XW + b$ 의 행렬 미분과 트레이스(trace) 기법을 다룹니다. | $\odot$, $\operatorname{tr}(\cdot)$, 행렬 그래디언트 |
| [5. 헤시안 행렬과 2차 테일러 근사](05-hessian-taylor.md) | 2차 편도함수 모임인 헤시안 행렬, 다변수 테일러 전개, 곡률과 안장점·극소점 판정을 다룹니다. | $\mathbf{H}_f(\mathbf{x})$, 이차 형식 |
| [6. 로그-미분 트릭과 소프트맥스 미분](06-log-derivative-softmax.md) | 소프트맥스 야코비안, 교차 엔트로피 결합 미분, 확률적 목적 함수의 로그-미분 트릭을 다룹니다. | $\nabla_\theta \log p_\theta(x)$, REINFORCE |
| [7. 자동 미분과 딥러닝 적용](07-autodiff-deep-learning.md) | 기호·수치·자동 미분 비교, JVP/VJP, 메모리-연산 트레이드오프와 실제 딥러닝 계층 미분을 다룹니다. | JVP, VJP, 체크포인팅 |

## 주요 기호

딥러닝과 수학 문헌에서는 벡터를 열벡터로 볼 것인지 행벡터로 볼 것인지, 그리고 미분 결과를 어느 축으로 배열할지에 따라 표기가 조금씩 달라집니다. 이 노트 전체에서 사용하는 기본 기호는 다음과 같습니다.

| 기호 | 의미 | 차원·성격 |
| --- | --- | --- |
| $x, \alpha, \eta$ | 스칼라 변수 또는 학습률 같은 상수 | $\mathbb{R}$ |
| $\mathbf{x}, \mathbf{u}, \mathbf{g}$ | 굵은 소문자로 표기한 열벡터(column vector) | $\mathbb{R}^n$ ($n \times 1$) |
| $\mathbf{A}, \mathbf{W}, \mathbf{J}, \mathbf{H}$ | 굵은 대문자로 표기한 행렬 | $\mathbb{R}^{m \times n}$ |
| $\mathbf{x}^\top, \mathbf{A}^\top$ | 벡터 또는 행렬의 전치(transpose) | $1 \times n$, $n \times m$ |
| $\langle \mathbf{a}, \mathbf{b} \rangle = \mathbf{a}^\top \mathbf{b}$ | 두 벡터의 표준 내적(inner product) | $\mathbb{R}$ |
| $\odot$ | 아다마르 곱(Hadamard product, 원소별 곱) | 동일 크기 행렬·벡터 |
| $\frac{\partial f}{\partial x_i}$ | 스칼라 함수 $f$ 의 $i$ 번째 변수 $x_i$ 에 대한 편미분 | $\mathbb{R}$ |
| $\nabla_{\mathbf{x}} f(\mathbf{x})$ 또는 $\nabla f(\mathbf{x})$ | 스칼라 함수 $f$ 의 그래디언트 열벡터 | $\mathbb{R}^n$ ($n \times 1$) |
| $D_{\mathbf{u}} f(\mathbf{x})$ | 단위 벡터 $\mathbf{u}$ 방향으로의 방향 도함수 | $\mathbb{R}$ |
| $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}$ | 벡터 함수 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ 의 야코비안 행렬 | $\mathbb{R}^{m \times n}$ (분자 레이아웃 기준) |
| $\mathbf{H}_f(\mathbf{x}) = \nabla^2 f(\mathbf{x})$ | 스칼라 함수 $f$ 의 2차 도함수인 헤시안 행렬 | $\mathbb{R}^{n \times n}$ |

## 기존 노트와의 연결

행렬 미분은 단독으로 쓰이기보다 선형대수·확률·최적화 이론 위에서 작동하며, 딥러닝과 강화학습의 학습 알고리즘을 직접 지탱합니다.

| 연결 영역 | 관련 노트 | 연결되는 핵심 내용 |
| --- | --- | --- |
| 기초 수학 | [선형대수](../linear-algebra/index.md) | 내적, 행렬 곱, 전치, 고유값 분해, 양의 정부호 행렬이 야코비안·헤시안 계산의 바탕이 됩니다. |
| 기초 수학 | [볼록 최적화](../convex-optimization/index.md) | 그래디언트를 이용한 경사 하강법, 볼록성과 헤시안의 양의 준정부호 조건을 다룹니다. |
| 기초 수학 | [확률론](../probability/index.md), [정보 이론](../information-theory/index.md) | 기댓값의 그래디언트(로그-미분 트릭), 크로스 엔트로피와 KL 발산의 미분과 연결됩니다. |
| 기초 수학 | [수치 해석](../numerical-analysis/index.md), [실해석학](../real-analysis/index.md) | 유한 차분 근사의 오차, 테일러 급수의 수렴과 연속·미분 가능성 토대를 제공합니다. |
| 딥러닝 기본 구조 | [선형 분류](../../ai/d2l/02-linear-classification.md), [다층 퍼셉트론](../../ai/d2l/03-mlp.md) | 소프트맥스 교차 엔트로피 미분과 순전파·역전파 계산 그래프를 실제로 구현합니다. |
| 순환·어텐션 구조 | [RNN](../../ai/d2l/06-rnn.md), [어텐션과 트랜스포머](../../ai/d2l/08-attention-transformer.md) | 시간에 따른 역전파(BPTT)와 스케일드 닷-프로덕트 어텐션의 행렬 미분이 등장합니다. |
| 최적화 기법 | [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam](../../ai/llm-techniques/optimizer/01-adam.md), [Muon](../../ai/llm-techniques/optimizer/03-muon.md) | 1차 그래디언트 모멘트, 곡률 근사, 행렬 가중치의 직교화 갱신을 다룹니다. |
| LLM 어텐션·정규화 | [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md), [정규화 기법](../../ai/llm-techniques/03-normalization.md) | LayerNorm/RMSNorm과 어텐션 가중치의 그래디언트 흐름을 이해할 때 야코비안이 필요합니다. |
| 강화학습·LLM 정렬 | [정책 경사](../../ai/rl/11-policy-gradient.md), [RLHF](../../ai/rl/14-preference-rlhf.md), [GRPO](../../ai/rl/15-rlvr-grpo.md) | 보상의 기댓값을 미분하는 로그-미분 트릭($\nabla_\theta \log \pi_\theta$)이 핵심 수식으로 쓰입니다. |
