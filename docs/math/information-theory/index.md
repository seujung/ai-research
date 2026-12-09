---
title: 정보 이론
tags: [math, information-theory]
---

# 정보 이론

정보량, 엔트로피, 부호화, 교차 엔트로피, KL 발산, 상호정보량, 변분 자유 에너지를 MacKay 교재 흐름으로 정리합니다.

우리가 매일 마주하는 데이터 압축(ZIP, JPEG), 잡음이 섞인 무선 통신에서의 오류 정정, 그리고 현대 대형 언어 모델(LLM)이 다음 토큰을 예측할 때 최소화하는 손실 함수(cross-entropy loss)까지, 이 모든 기술의 뿌리는 1948년 클로드 섀넌(Claude Shannon)이 정립한 **정보 이론(information theory)** 에 있습니다. 정보 이론은 단순히 "비트를 세는 학문"이 아니라, **불확실성을 정량화하고, 확률 분포 사이의 차이를 재며, 불완전한 관측으로부터 확률적 추론과 학습을 수행하는 수학적 언어**입니다.

이 노트는 David J. C. MacKay의 명저 *Information Theory, Inference, and Learning Algorithms*의 철학을 따라, 정보량(놀람도)과 섀넌 엔트로피의 정의에서 출발해 소스 부호화와 데이터 압축, 교차 엔트로피와 KL 발산, 상호정보량, 잡음 채널 부호화, 변분 자유 에너지와 ELBO, 그리고 머신러닝·LLM에서의 응용까지 하나의 일관된 흐름으로 정리합니다.

!!! info "원문과 자료"

    - 주 교재: David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003)
    - 공식 무료 PDF 및 부교재: <http://www.inference.phy.cam.ac.uk/mackay/itila/>

## 목차

| 장 | 다루는 내용 | 핵심 개념 |
| --- | --- | --- |
| [1. 정보량과 섀넌 엔트로피](01-information-entropy.md) | 사건의 놀람도(정보량) 정의, 섀넌 엔트로피의 성질, 이진 엔트로피 함수, 최대 엔트로피 원리를 다룹니다. | $h(x) = -\log p(x)$, $H(X)$, $H_2(p)$, 최대 엔트로피 |
| [2. 소스 부호화 정리와 데이터 압축](02-source-coding.md) | 전형 집합(typical set), 점근적 등분배 성질(AEP), 섀넌 소스 부호화 정리, 크라프트 부등식과 허프만 부호화를 다룹니다. | AEP, $H(X) \le L < H(X)+1$, 허프만·산술 부호화 |
| [3. 교차 엔트로피와 KL 발산](03-cross-entropy-kl.md) | 실제 분포와 모델 분포가 다를 때 생기는 추가 부호 길이, 깁스 부등식, 교차 엔트로피, KL 발산의 비대칭성을 다룹니다. | $H(p, q)$, $D_{\mathrm{KL}}(p \| q) \ge 0$, Forward/Reverse KL |
| [4. 결합 엔트로피, 조건부 엔트로피, 상호정보량](04-mutual-information.md) | 두 확률변수의 결합·조건부 엔트로피, 연쇄 법칙, 상호정보량, 데이터 처리 부등식을 다룹니다. | $H(X, Y)$, $H(Y \mid X)$, $I(X; Y)$, DPI |
| [5. 잡음 채널 부호화 정리](05-noisy-channel.md) | 이산 무기억 채널, 채널 용량, 오류 정정 부호, 섀넌의 잡음 채널 부호화 정리와 가우시안 채널을 다룹니다. | $C = \max_{p(x)} I(X; Y)$, $R < C$, 섀넌 한계 |
| [6. 변분 자유 에너지와 ELBO](06-variational-free-energy.md) | 사후 분포 근사를 위한 변분 추론, 변분 자유 에너지, 증거 하한(ELBO), EM 알고리즘과 VAE의 목적 함수를 다룹니다. | $\mathcal{F}(q)$, $\mathrm{ELBO}$, KL 간격 분해 |
| [7. 정보 이론과 머신러닝·LLM](07-inference-learning.md) | 교차 엔트로피 손실과 퍼플렉시티, 정보 병목 이론, 정책 엔트로피와 RLHF/GRPO의 KL 페널티를 다룹니다. | Perplexity, 정보 병목(IB), LLM/RLHF 손실 |

## 주요 기호

정보 이론에서는 밑이 $2$ 인 로그($\log_2$, 단위: bit)와 자연로그($\ln$, 단위: nat)를 목적에 따라 함께 사용합니다. 이 노트 전체에서 사용하는 주요 기호는 다음과 같습니다.

| 기호 | 의미 | 비고·단위 |
| --- | --- | --- |
| $X, Y$ | 이산 또는 연속 확률변수(random variable) | 대문자 표기 |
| $\mathcal{A}_X$ | 확률변수 $X$ 가 가질 수 있는 값들의 집합(알파벳) | 유한 또는 가산 집합 |
| $p(x), q(x)$ | 확률 질량 함수(PMF) 또는 확률 밀도 함수(PDF) | $\sum_x p(x) = 1$, $p(x) \ge 0$ |
| $h(x)$ | 사건 $x$ 의 섀넌 정보량 또는 놀람도(surprisal) | $-\log p(x) = \log \frac{1}{p(x)}$ (bit 또는 nat) |
| $H(X)$ | 확률변수 $X$ 의 섀넌 엔트로피 | $\mathbb{E}_{p}[-\log p(X)] \ge 0$ |
| $H_2(p)$ | 베르누이 분포 $\mathrm{Bernoulli}(p)$ 의 이진 엔트로피 함수 | $-p\log_2 p - (1-p)\log_2(1-p) \in [0, 1]$ |
| $H(p, q)$ | 실제 분포 $p$ 와 모델 분포 $q$ 사이의 교차 엔트로피 | $-\sum_x p(x) \log q(x)$ |
| $D_{\mathrm{KL}}(p \| q)$ | $p$ 에서 $q$ 로의 쿨백-라이블러 발산(KL divergence) | $\sum_x p(x) \log \frac{p(x)}{q(x)} \ge 0$ |
| $H(X, Y)$ | 두 확률변수 $X, Y$ 의 결합 엔트로피(joint entropy) | $-\sum_{x, y} p(x, y) \log p(x, y)$ |
| $H(Y \mid X)$ | $X$ 가 주어졌을 때 $Y$ 의 조건부 엔트로피 | $\sum_x p(x) H(Y \mid X = x)$ |
| $I(X; Y)$ | 두 확률변수 $X$ 와 $Y$ 사이의 상호정보량(mutual information) | $H(X) - H(X \mid Y) = D_{\mathrm{KL}}(p(x, y) \| p(x)p(y))$ |
| $C$ | 잡음 채널의 채널 용량(channel capacity) | $\max_{p(x)} I(X; Y)$ (bits/channel use) |
| $\mathcal{F}(q), \mathrm{ELBO}$ | 변분 자유 에너지와 증거 하한(Evidence Lower Bound) | $\log p(x) = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q(z) \| p(z \mid x))$ |

## 기존 노트와의 연결

정보 이론은 확률론과 최적화 이론 위에 세워진 학문이며, 오늘날 신경망의 학습 손실, 어텐션 메커니즘의 분포 해석, 강화학습 기반 LLM 정렬(alignment)에 이르기까지 핵심 도구를 제공합니다.

| 연결 영역 | 관련 노트 | 연결되는 핵심 내용 |
| --- | --- | --- |
| 기초 수학 | [확률론](../probability/index.md) | 확률변수, 기댓값, 조건부 확률, 베이즈 정리, 젠센 부등식이 엔트로피와 KL 발산 정의의 바탕이 됩니다. |
| 기초 수학 | [통계적 추론](../statistical-inference/index.md) | 최대우도추정(MLE)과 교차 엔트로피 최소화의 동치성, 피셔 정보량과 KL 발산의 국소 곡률을 연결합니다. |
| 기초 수학 | [볼록 최적화](../convex-optimization/index.md) | 엔트로피의 오목성, KL 발산의 볼록성, 라그랑주 승수법을 이용한 최대 엔트로피 분포 유도에 활용됩니다. |
| 기초 수학 | [다변수 미적분과 행렬 미분](../matrix-calculus/index.md) | 소프트맥스 출력에 대한 교차 엔트로피 손실의 그래디언트 계산과 로그-미분 트릭을 다룹니다. |
| 딥러닝 기본 구조 | [선형 분류](../../ai/d2l/02-linear-classification.md), [다층 퍼셉트론](../../ai/d2l/03-mlp.md) | 소프트맥스 회귀와 다중 분류 모델에서 교차 엔트로피 손실 함수가 실제로 어떻게 쓰이는지 확인합니다. |
| 어텐션·LLM 추론 | [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md), [프리필과 디코딩](../../ai/llm-techniques/07-prefill-decode.md) | 어텐션 가중치와 다음 토큰 확률 분포의 엔트로피, 온도(temperature) 조절과 볼츠만 분포의 관계를 다룹니다. |
| 양자화·효율화 | [양자화](../../ai/llm-techniques/09-quantization.md), [MLA](../../ai/attention/05-mla.md) | 모델 가중치·활성화 압축과 정보 손실(왜곡률, 양자화 오차)을 소스 부호화 관점에서 이해합니다. |
| 강화학습·LLM 정렬 | [다중 슬롯머신(Bandits)](../../ai/rl/02-bandits.md), [정책 경사](../../ai/rl/11-policy-gradient.md) | 탐험-활용 트레이드오프, 정책 엔트로피 보너스, KL 발산 기반 정책 업데이트 제약을 다룹니다. |
| LLM 정렬 (RLHF/GRPO) | [선호도 기반 RLHF](../../ai/rl/14-preference-rlhf.md), [RLVR과 GRPO](../../ai/rl/15-rlvr-grpo.md) | 보상 최대화와 참조 모델로부터의 이탈을 억제하는 $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ 페널티 항이 핵심입니다. |
