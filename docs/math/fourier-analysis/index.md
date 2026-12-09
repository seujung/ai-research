---
title: 푸리에 해석과 회전 기하
tags: [math, fourier-analysis]
---

# 푸리에 해석과 회전 기하

복소수와 회전 행렬, 푸리에 급수·변환, 합성곱 정리, 샘플링 정리, DFT/FFT와 RoPE·긴 문맥 확장의 주파수 기하를 정리합니다.

음성 신호, 이미지 필터링, 통신 시스템부터 현대 대형 언어 모델(LLM)의 회전 위치 인코딩(RoPE)과 긴 문맥 확장(long-context scaling)에 이르기까지, 복잡한 파형과 시퀀스 데이터를 다루는 수학의 중심에는 **푸리에 해석(Fourier analysis)** 이 있습니다. 푸리에 해석의 핵심 아이디어는 놀라울 만큼 단순합니다. 임의의 함수나 신호를 **서로 다른 주파수로 회전하는 복소 지수 함수 $e^{i 2\pi s t}$ 들의 선형 결합**으로 분해하면, 시간·공간 영역에서 복잡하던 미분과 합성곱(convolution) 연산이 주파수 영역에서는 단순한 곱셈으로 바뀐다는 것입니다.

이 노트는 스탠퍼드 대학 EE 261 강의로 널리 알려진 Brad Osgood 교수의 교재 *Lectures on the Fourier Transform and Its Applications*의 흐름을 따라갑니다. 먼저 복소평면과 오일러 공식 $e^{i\theta}$, 2차원 회전 행렬 및 블록 대각 회전의 내적 불변성으로 기하학적 기초를 다집니다. 이어서 주기 함수의 푸리에 급수, 비주기 함수의 푸리에 변환, 합성곱 정리와 필터링, 샘플링 정리와 에일리어싱, 이산 푸리에 변환(DFT)과 고속 푸리에 변환(FFT)을 거쳐, 마지막으로 이 주파수 기저와 회전 기하가 LLM의 RoPE와 긴 문맥 외삽에 어떻게 직접 이어지는지 연결합니다.

!!! info "원문과 자료"

    - 주 교재: Brad Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261 Lecture Notes / AMS)
    - 공식 강의 페이지 및 무료 PDF: <https://see.stanford.edu/Course/EE261>, <https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf>

## 목차

| 장 | 다루는 내용 | 핵심 개념 |
| --- | --- | --- |
| [1. 복소수, 오일러 공식과 회전 행렬](01-complex-rotation.md) | 복소평면의 기하, 오일러 공식 $e^{i\theta}$, 2D 회전 행렬과 블록 대각 회전, 회전의 내적 불변성과 상대 각도 성질을 다룹니다. | $z = r e^{i\theta}$, $R(\theta)$, 직교성, 내적 불변성 |
| [2. 주기 함수와 푸리에 급수](02-fourier-series.md) | 주기 신호의 직교 기저 분해, 복소 지수·삼각 푸리에 급수, 파르세발 항등식과 에너지 보존, 깁스 현상을 다룹니다. | 푸리에 계수 $c_k$, 직교성, 파르세발 정리 |
| [3. 푸리에 변환과 성질](03-fourier-transform.md) | 주기를 무한대로 보내 얻는 연속 푸리에 변환과 역변환, 이동·스케일링·미분·듀얼리티 성질, 플랑슈렐 정리를 다룹니다. | $\mathcal{F}\{f\}(s)$, 시간-주파수 이동, 불확정성 원리 |
| [4. 합성곱 정리와 필터링](04-convolution-theorem.md) | 합성곱의 정의와 선형 시불변(LTI) 시스템, 합성곱 정리, 저역·고역·대역 통과 필터의 주파수 응답을 다룹니다. | $(f * g)(t)$, $\widehat{f * g} = \hat{f}\,\hat{g}$, 주파수 필터 |
| [5. 샘플링 정리와 에일리어싱](05-sampling-aliasing.md) | 디랙 콤(Dirac comb)을 이용한 표본화, 나이퀴스트-섀넌 샘플링 정리, 스펙트럼 겹침에 의한 에일리어싱과 복원을 다룹니다. | 나이퀴스트 주파수, $\mathrm{sinc}$ 보간, 에일리어싱 |
| [6. 이산 푸리에 변환(DFT)과 FFT](06-dft-fft.md) | 유한 길이 이산 신호의 DFT 행렬, 원순환 합성곱, 쿨리-튜키(Cooley-Tukey) 분할 정복 기반 $O(N\log N)$ FFT를 다룹니다. | DFT 행렬 $\mathbf{F}_N$, $\omega_N = e^{-2\pi i/N}$, FFT |
| [7. AI의 회전 위치 인코딩과 주파수 기저](07-rope-frequency-ai.md) | 다중 주파수 회전 기저로서의 RoPE, 장거리 감쇠, NTK/YaRN 기반 긴 문맥 외삽과 주파수 편향(spectral bias)을 다룹니다. | RoPE 주파수 $\theta_j$, 상대 위치 내적, 문맥 길이 확장 |

## 주요 기호

이 노트에서는 Osgood 교재의 표기법을 기본으로 삼되, 선형대수 및 LLM 문헌과의 연결을 위해 벡터·행렬 표기를 함께 사용합니다.

| 기호 | 의미 | 비고·정의 |
| --- | --- | --- |
| $i$ | 허수 단위(imaginary unit) | $i^2 = -1$ (신호처리 문헌의 $j$ 와 동일) |
| $z = x + iy$ | 복소수(complex number) | 실수부 $\operatorname{Re}(z) = x$, 허수부 $\operatorname{Im}(z) = y$ |
| $\bar{z}, \|z\|$ | 켤레 복소수(conjugate)와 절댓값(modulus) | $\bar{z} = x - iy$, $\|z\| = \sqrt{x^2 + y^2} = \sqrt{z\bar{z}}$ |
| $e^{i\theta}$ | 단위 원 위의 복소 지수(오일러 공식) | $\cos\theta + i\sin\theta$, $\|e^{i\theta}\| = 1$ |
| $R(\theta)$ | 각도 $\theta$ 만큼의 2차원 회전 행렬 | $\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \in SO(2)$ |
| $\mathbf{R}_m$ | 위치 $m$ 에 대응하는 블록 대각 회전 행렬 | $\operatorname{diag}\bigl(R(m\theta_0), \dots, R(m\theta_{d/2-1})\bigr)$ |
| $\langle \mathbf{u}, \mathbf{v} \rangle$ | 실수 또는 복소 벡터 공간의 내적 | 실수 $\mathbf{u}^\top \mathbf{v}$, 복소 $\sum_k u_k \overline{v_k}$ |
| $c_k$ | 주기 함수의 $k$ 번째 복소 푸리에 급수 계수 | $\frac{1}{T}\int_0^T f(t) e^{-2\pi i k t / T}\,dt$ |
| $\mathcal{F}\{f\}(s), \hat{f}(s)$ | 함수 $f(t)$ 의 연속 푸리에 변환 | $\int_{-\infty}^{\infty} f(t) e^{-2\pi i s t}\,dt$ (주파수 $s$) |
| $f * g$ | 두 함수 또는 수열의 합성곱(convolution) | $(f * g)(t) = \int_{-\infty}^{\infty} f(\tau) g(t - \tau)\,d\tau$ |
| $\omega_N$ | $N$ 차 원시 단위근(primitive $N$-th root of unity) | $e^{-2\pi i / N}$ (DFT 기저 행렬의 기본 회전) |
| $X[k]$ | 길이 $N$ 이산 신호 $x[n]$ 의 DFT 계수 | $\sum_{n=0}^{N-1} x[n] e^{-2\pi i k n / N}$ |

## 기존 노트와의 연결

푸리에 해석과 회전 기하는 선형대수·실해석·수치해석의 기초 위에서 서 있으며, 특히 어텐션 메커니즘과 위치 인코딩, 긴 문맥 LLM, 상태공간 모델(SSM)까지 직접 연결됩니다.

| 연결 영역 | 관련 노트 | 연결되는 핵심 내용 |
| --- | --- | --- |
| 기초 수학 | [선형대수](../linear-algebra/index.md) | 직교 기저와 내적 공간, 직교·유니터리 행렬의 내적 보존, 푸리에 행렬과 고유값 분해의 바탕이 됩니다. |
| 기초 수학 | [실해석학](../real-analysis/index.md), [미분방정식](../differential-equations/index.md) | 급수의 수렴, $L^2$ 적분 가능 함수 공간, 선형 미분방정식의 고유함수와 주파수 해법을 다룹니다. |
| 기초 수학 | [수치 해석](../numerical-analysis/index.md) | 보간과 근사, 수치 적분, 이산 데이터에서의 오차와 안정성, 고속 알고리즘의 계산 복잡도를 연결합니다. |
| 기초 수학 | [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [확률론](../probability/index.md) | 테일러 급수 전개, 특성 함수(characteristic function)와 확률 분포의 푸리에 변환을 다룹니다. |
| 어텐션·트랜스포머 | [어텐션과 트랜스포머](../../ai/d2l/08-attention-transformer.md), [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md) | 사인·코사인 절대 위치 인코딩과 쿼리-키 내적 점수가 회전 기하와 주파수 성분으로 어떻게 해석되는지 봅니다. |
| RoPE·긴 문맥 LLM | [RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md), [긴 문맥 확장](../../ai/llm-techniques/02-long-context.md) | 블록 대각 회전 행렬의 상대 각도 내적, 다중 주파수 기저 $\theta_j = b^{-2j/d}$, NTK·YaRN 외삽과 에일리어싱을 직접 연결합니다. |
| 선형 어텐션·SSM | [선형 어텐션](../../ai/attention/07-linear-attention.md), [KDA](../../ai/attention/09-kda.md), [NVIDIA Nemotron-H / Mamba](../../llm-models/nvidia-mamba.md) | 순환 상태 업데이트의 합성곱 전개와 주파수 감쇠(decay), 상태공간 모델의 합성곱-순환 이중성을 다룹니다. |
| 표현 학습과 최적화 | [다층 퍼셉트론](../../ai/d2l/03-mlp.md), [RNN](../../ai/d2l/06-rnn.md), [최적화 알고리즘](../../ai/d2l/09-optimization.md) | 신경망의 고주파/저주파 학습 편향(spectral bias)과 시간축 시퀀스 처리의 주파수 특성을 이해합니다. |
