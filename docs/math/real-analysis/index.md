---
title: 실해석학 기초
tags: [math, real-analysis]
---

# 실해석학 기초

상한/하한, 수열과 급수 수렴, 립시츠 연속, 노름과 거리 공간, 바나흐 고정점 정리, 핵심 부등식(코시-슈바르츠·젠센·호프딩)을 정리합니다.

미적분학이 극한·미분·적분의 **계산 규칙**을 다룬다면, **실해석학(real analysis)** 은 그 계산이 왜, 언제 정당한지를 실수의 완비성 위에서 엄밀하게 증명하는 학문입니다. 딥러닝과 강화 학습의 이론을 읽다 보면 "손실 함수의 하한(infimum)은 존재하지만 최솟값(minimum)에는 도달하지 않는다", "$\beta$-평활($\beta$-smooth) 함수에서 경사 하강법이 수렴한다", "벨만 최적 연산자(Bellman optimality operator)가 $\ell_\infty$ 노름에서 $\gamma$-축약 사상이므로 유일한 고정점이 존재한다", "젠센 부등식으로 ELBO 하한을 유도하고 호프딩 부등식으로 밴딧 후회(regret)를 제한한다"와 같은 문장을 끊임없이 마주하게 됩니다. 이 모든 주장의 정확한 근거가 바로 실해석학입니다.

이 노트는 무료 공개 교재로 널리 사랑받는 Jiří Lebl 교수의 *Basic Analysis: Introduction to Real Analysis* (Vol. I & II)의 흐름을 따르되, AI·최적화·강화 학습에 곧바로 쓰이는 개념을 중심으로 7개 장으로 재구성했습니다. 먼저 1~2장에서 실수의 완비성 공리와 상한·하한, 수열·급수의 수렴 판정을 다지고, 3~5장에서 연속성과 립시츠·평활도 조건, 노름·거리 공간의 완비성, 그리고 바나흐 고정점 정리를 차례로 쌓습니다. 이어서 6장에서 코시-슈바르츠·젠센·호프딩 등 AI와 강화 학습의 핵심 부등식을 증명하고, 마지막 7장에서 함수열의 점별·균등 수렴을 통해 해석학 전체를 최적화, 정규화, 어텐션, 강화 학습 알고리즘과 연결합니다.

!!! info "원문과 자료"

    - 주 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* (Vol. I & II)
    - 공식 웹페이지 및 무료 PDF: <https://www.jirka.org/analysis/>

## 목차

| 장 | 다루는 내용 | 핵심 개념 |
| --- | --- | --- |
| [1. 실수의 완비성과 상한·하한](01-real-numbers-sup-inf.md) | 순서체의 공리, 상계·하계, 완비성 공리(LUB 성질), $\sup$/$\inf$ 와 $\max$/$\min$ 의 차이, 아르키메데스 성질과 유리수의 조밀성을 다룹니다. | 상한 $\sup S$, 하한 $\inf S$, 완비성 공리, 아르키메데스 성질 |
| [2. 수열의 극한과 급수 수렴](02-sequences-series.md) | $\varepsilon$-$N$ 극한 정의, 단조 수렴 정리, 볼차노-바이어슈트라스 정리, 코시 수열, 등비·$p$-급수와 수렴 판정법을 다룹니다. | $\lim_{n\to\infty} x_n$, 코시 수열, 단조 수렴, 급수 수렴 판정 |
| [3. 연속성과 립시츠 연속, 평활도](03-continuity-lipschitz.md) | $\varepsilon$-$\delta$ 연속과 균등 연속, 최대·최소 정리와 중간값 정리, $L$-립시츠 연속, 미분과 $\beta$-평활도(smoothness)를 다룹니다. | 연속성, 균등 연속, $L$-립시츠 연속, $\beta$-평활도 |
| [4. 노름과 거리 공간, 완비성](04-norms-metric-spaces.md) | $\ell_p$ 노름과 유클리드 거리, 열린/닫힌 집합, 코시 열과 완비 거리 공간, 콤팩트성과 유한 차원 노름 동치성을 다룹니다. | $\ell_1, \ell_2, \ell_\infty$ 노름, 거리 공간 $(X, d)$, 완비성 |
| [5. 축약 사상과 바나흐 고정점 정리](05-contraction-banach.md) | 축약 사상(contraction mapping)의 정의, 바나흐 고정점 정리의 증명과 오차 한계, 반복법 및 벨만 연산자 응용을 다룹니다. | 축약 계수 $\gamma \in [0, 1)$, 고정점 $x^* = T(x^*)$, 기하급수적 수렴 |
| [6. AI와 강화 학습의 핵심 부등식](06-key-inequalities.md) | 삼각·코시-슈바르츠·횔더 부등식, 볼록 함수와 젠센 부등식, 마르코프·체비쇼프·호프딩 집중 부등식을 증명하고 응용합니다. | 코시-슈바르츠, 젠센 부등식, 호프딩 부등식 |
| [7. 함수열의 수렴과 해석학의 AI 연결](07-function-sequences-convergence.md) | 점별 수렴과 균등 수렴, $M$-판정법, 연속성·적분·미분의 극한 교환, 그리고 AI·강화 학습의 수렴 이론을 종합합니다. | 점별·균등 수렴, 바이어슈트라스 $M$-판정법, AI 수렴 해석 |

## 주요 기호

이 노트에서는 Lebl 교재의 표기법을 기본으로 삼되, 선형대수·볼록 최적화·강화 학습 노트와의 일관성을 위해 벡터와 기댓값 표기를 함께 사용합니다.

| 기호 | 의미 | 비고·정의 |
| --- | --- | --- |
| $\mathbb{N}, \mathbb{Z}, \mathbb{Q}, \mathbb{R}$ | 자연수, 정수, 유리수, 실수 집합 | 이 노트에서는 보통 $\mathbb{N} = \{1, 2, 3, \dots\}$ (양의 정수) |
| $\sup S,\; \inf S$ | 집합 $S \subset \mathbb{R}$ 의 상한(supremum)과 하한(infimum) | 각각 최소 상계(LUB)와 최대 하계(GLB) |
| $\max S,\; \min S$ | 집합 $S$ 의 최댓값과 최솟값 | 상한·하한이 $S$ 의 원소로 실제로 도달할 때만 존재 |
| $\{x_n\}_{n=1}^\infty,\; (x_n)$ | 실수 또는 거리 공간의 수열(sequence) | 극한이 $L$ 일 때 $\lim_{n\to\infty} x_n = L$ 또는 $x_n \to L$ |
| $\sum_{k=1}^\infty a_k$ | 무한 급수(infinite series) | 부분합 $s_n = \sum_{k=1}^n a_k$ 의 극한 |
| $\|\mathbf{x}\|_p$ | 벡터 $\mathbf{x} \in \mathbb{R}^d$ 의 $\ell_p$ 노름 | $\bigl(\sum_{i=1}^d \lvert x_i \rvert^p\bigr)^{1/p}$ ($p \ge 1$), $\|\mathbf{x}\|_\infty = \max_i \lvert x_i \rvert$ |
| $d(x, y)$ | 거리 공간 $(X, d)$ 에서의 거리 함수(metric) | 비음성, 대칭성, 삼각 부등식을 만족하는 함수 |
| $L$-립시츠, $\beta$-평활 | 함수의 변화율과 기울기 변화율 상한 | $\|f(x)-f(y)\| \le L\|x-y\|$, $\|\nabla f(x)-\nabla f(y)\| \le \beta\|x-y\|$ |
| $T : X \to X,\; \gamma$ | 축약 사상(contraction)과 축약 계수 | $d(T(x), T(y)) \le \gamma\, d(x, y)$ ($0 \le \gamma < 1$) |
| $\langle \mathbf{u}, \mathbf{v} \rangle$ | 두 벡터의 내적(inner product) | $\mathbb{R}^d$ 에서 $\mathbf{u}^\top \mathbf{v} = \sum_{i=1}^d u_i v_i$ |
| $\mathbb{E}[X],\; \mathbb{P}(A)$ | 확률 변수 $X$ 의 기댓값과 사건 $A$ 의 확률 | 젠센·마르코프·호프딩 부등식에서 사용 |
| $f_n \to f,\; f_n \rightrightarrows f$ | 함수열의 점별 수렴과 균등 수렴 | $\sup_{x \in E} \|f_n(x) - f(x)\| \to 0$ 이면 균등 수렴 |

## 기존 노트와의 연결

실해석학의 공리와 정리는 수학 내부의 여러 분야는 물론, 딥러닝 최적화·정규화·어텐션·강화 학습·양자화의 이론적 토대를 이룹니다.

| 연결 영역 | 관련 노트 | 연결되는 핵심 내용 |
| --- | --- | --- |
| 기초 수학 | [선형대수](../linear-algebra/index.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md) | 벡터 공간의 내적과 노름, 직교 투영과 코시-슈바르츠 부등식, 다변수 함수의 기울기와 헤시안 성질을 연결합니다. |
| 최적화·수치해석 | [볼록 최적화](../convex-optimization/index.md), [수치 해석](../numerical-analysis/index.md) | 하한·최솟값 존재 조건, 볼록 함수와 젠센 부등식, 립시츠·평활도 조건 하의 경사 하강법과 고정점 반복의 수렴을 다룹니다. |
| 확률·통계·정보 | [확률론](../probability/index.md), [수리 통계학](../statistical-inference/index.md), [정보 이론](../information-theory/index.md) | 큰 수의 법칙, 집중 부등식(체비쇼프·호프딩), 젠센 부등식으로 증명하는 KL 발산의 비음성($D_{\mathrm{KL}} \ge 0$)과 ELBO를 연결합니다. |
| 푸리에·미분방정식 | [푸리에 해석](../fourier-analysis/index.md), [미분방정식](../differential-equations/index.md) | 급수·함수열의 균등 수렴, $L^2$ 공간의 완비성, 립시츠 조건을 통한 상미분방정식 해의 존재·유일성(피카르 정리)과 이어집니다. |
| 딥러닝·최적화 | [선형 분류](../../ai/d2l/02-linear-classification.md), [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam](../../ai/llm-techniques/optimizer/01-adam.md), [Muon](../../ai/llm-techniques/optimizer/03-muon.md) | 교차 엔트로피 손실의 하한 $\inf = 0$ 과 가중치 발산, $\beta$-평활도 기반 학습률 상한, Adam·Muon의 노름 제약 업데이트를 이해합니다. |
| 정규화·어텐션·양자화 | [정규화](../../ai/llm-techniques/03-normalization.md), [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md), [양자화](../../ai/llm-techniques/09-quantization.md) | LayerNorm·RMSNorm의 립시츠 상수와 기울기 안정성, 소프트맥스·어텐션의 립시츠 연속성, 양자화 오차의 $\ell_\infty$·$\ell_2$ 한계를 연결합니다. |
| 강화 학습·밴딧 | [다중 팔 밴딧](../../ai/rl/02-bandits.md), [동적 프로그래밍](../../ai/rl/04-dynamic-programming.md), [함수 근사](../../ai/rl/09-function-approximation.md), [오프 폴리시 근사](../../ai/rl/10-off-policy-approximation.md) | 호프딩 부등식 기반 UCB 탐색, $\ell_\infty$ 벨만 연산자의 바나흐 고정점 정리, 함수 근사 오프 폴리시 학습의 발산 조건을 다룹니다. |
| 정책 최적화·LLM 정렬 | [정책 경사](../../ai/rl/11-policy-gradient.md), [선호도 학습과 RLHF](../../ai/rl/14-preference-rlhf.md), [RLVR과 GRPO](../../ai/rl/15-rlvr-grpo.md) | 기댓값 목적 함수의 연속성, KL 제약하의 확률 분포 최적화, 클리핑(clipping)과 립시츠 안정성을 해석학 관점에서 살펴봅니다. |
