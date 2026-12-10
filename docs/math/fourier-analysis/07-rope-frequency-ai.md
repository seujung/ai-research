---
title: 7. AI의 회전 위치 인코딩과 주파수 기저
tags: [math, fourier-analysis]
---

# 7. AI의 회전 위치 인코딩과 주파수 기저

[1장](01-complex-rotation.md)의 복소 회전 $e^{i\theta}$, [2장](02-fourier-series.md)의 푸리에 급수와 코사인 짝함수 연장, [3장](03-fourier-transform.md)–[5장](05-sampling-aliasing.md)의 스펙트럼·상쇄·샘플링, [6장](06-dft-fft.md)의 이산 직교 기저는 고전 신호 처리에만 머물지 않습니다. 현대 거대 언어 모델(LLM)의 거의 표준이 된 **회전 위치 인코딩(RoPE, Rotary Position Embedding)** 은 트랜스포머의 쿼리·키 벡터를 다중 주파수 회전 행렬로 돌림으로써 어텐션 내적이 **상대 거리의 푸리에 스펙트럼 합**이 되게 만듭니다. 학습 길이보다 긴 문맥을 다루기 위한 **NTK-aware 스케일링**과 **YaRN** 역시 주파수 대역별 파장과 회전 바퀴 수라는 순수 푸리에 기하에서 탄생했습니다. 더 나아가 **강화학습(RL)** 의 선형 가치 근사에서는 다항식 기저 대신 코사인 **푸리에 기저(Fourier basis)** 를 써서 직교성과 조건수를 극적으로 개선합니다. 이 장은 1–6장의 수학 도구를 총동원해 현대 AI의 위치 기하와 주파수 기저 표현을 하나의 체계로 꿰어 봅니다.

!!! info "원문과 자료"
    - 교재 기반: Brad Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261 [공식 강의 노트 PDF](https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf) / [AMS 출간본](https://bookstore.ams.org/amstext-33)), Chapter 1–2(복소 회전과 푸리에 급수) · Chapter 4(스펙트럼과 위상 상쇄)
    - AI 논문: Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021) · Chen et al., *Extending Context Window via Positional Interpolation* (2023) · Peng et al., *YaRN: Efficient Context Window Extension* (2023) · Konidaris et al., *Value Function Approximation in Reinforcement Learning using the Fourier Basis* (2011)
    - 실전 AI 노트 연결: [1. RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md), [2. 긴 문맥 확장](../../ai/llm-techniques/02-long-context.md), [9. 가치 함수 근사](../../ai/rl/09-function-approximation.md)

---

## 1. 회전 위치 인코딩(RoPE)의 복소 기하와 상대 위치 내적

### 덧셈 위치 인코딩에서 곱셈(회전) 위치 인코딩으로

표준 셀프 어텐션은 순열 등변(permutation-equivariant)이므로 토큰의 위치 정보를 별도로 주입해야 합니다([트랜스포머와 어텐션](../../ai/d2l/08-attention-transformer.md)). 초창기 트랜스포머처럼 위치 벡터 $\mathbf{p}_m$ 을 입력 $\mathbf{x}_m$ 에 더하면, 쿼리-키 내적 $(\mathbf{x}_m + \mathbf{p}_m)^\top W_Q^\top W_K (\mathbf{x}_n + \mathbf{p}_n)$ 에 내용-위치 교차 항이 섞이고 절대 위치 $m, n$ 에 의존하게 됩니다.

RoPE의 출발점은 대수적으로 매우 깔끔한 요구 조건 하나입니다. 위치 $m$ 의 쿼리 $\mathbf{q}$ 와 위치 $n$ 의 키 $\mathbf{k}$ 를 변환하는 사상 $f(\mathbf{x}, m)$ 이 다음을 만족하도록 설계하는 것입니다.

$$
\langle f(\mathbf{q}, m),\; f(\mathbf{k}, n) \rangle = g(\mathbf{q}, \mathbf{k},\; n - m)
$$

즉, 각 벡터에는 **절대 위치** $m$ 또는 $n$ 만 입력되지만, 두 벡터의 **내적 결과는 오직 상대 거리 $n - m$ 에만 의존**해야 합니다. [1장](01-complex-rotation.md)에서 본 $2$ 차원 회전 행렬(복소수 $e^{i\theta}$ 의 곱)이 바로 이 방정식의 유일하고 자연스러운 해입니다.

### $d$ 차원 블록 회전과 복소 내적 표현

헤드 차원 $d$ (짝수)인 벡터 $\mathbf{x} \in \mathbb{R}^d$ 를 $d/2$ 개의 $2$ 차원 쌍 $\mathbf{x}_{[j]} = (x_{2j}, x_{2j+1})^\top$ ($j = 0, 1, \dots, d/2 - 1$) 으로 묶고, 각 쌍을 복소수 $x_j^{\mathbb{C}} = x_{2j} + i\, x_{2j+1} \in \mathbb{C}$ 로 봅시다. 각 쌍에 고유한 각주파수 $\theta_j > 0$ 을 배정하면 위치 $m$ 에서의 회전 변환 $f(\mathbf{x}, m) = \mathbf{R}_m \mathbf{x}$ 는 다음과 같습니다.

$$
\mathbf{R}_m = \operatorname{diag}\!\big(R(m\theta_0),\; R(m\theta_1),\; \dots,\; R(m\theta_{d/2-1})\big), \qquad
R(\alpha) = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}
$$

복소수 표현으로는 각 쌍에 단순히 위상 $e^{i m\theta_j}$ 를 곱하는 연산이며, 전체 내적은 복소 에르미트 내적의 실수부로 표현됩니다([1. RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md)).

$$
\langle \mathbf{R}_m \mathbf{q},\; \mathbf{R}_n \mathbf{k} \rangle_{\mathbb{R}^d}
= \sum_{j=0}^{d/2-1} \mathbf{q}_{[j]}^\top R\!\big((n - m)\theta_j\big) \mathbf{k}_{[j]}
= \operatorname{Re}\!\left[ \sum_{j=0}^{d/2-1} q_j^{\mathbb{C}}\, \overline{k_j^{\mathbb{C}}}\, e^{i(m - n)\theta_j} \right]
$$

회전 행렬은 직교 행렬($\|\mathbf{R}_m \mathbf{q}\|_2 = \|\mathbf{q}\|_2$)이므로 위치를 인코딩해도 벡터 노름이 전혀 변하지 않고, 어텐션 점수의 에너지가 보존됩니다.

??? note "수식 배경과 전개: 복소 에르미트 내적의 실수부와 $2\times 2$ 블록 회전 행렬의 동치성"
    왜 실수 벡터의 회전 내적이 복소수 곱의 실수부 $\operatorname{Re}[q_j^{\mathbb{C}} \overline{k_j^{\mathbb{C}}} e^{i(m-n)\theta_j}]$ 와 정확히 같아지는지 두 가지 관점에서 한 줄씩 확인합시다.

    - **기호 설명**:
      - $\mathbf{q}_{[j]} = (q_{2j}, q_{2j+1})^\top \in \mathbb{R}^2$: 쿼리 벡터의 $j$ 번째 $2$ 차원 쌍.
      - $q_j^{\mathbb{C}} = q_{2j} + i\, q_{2j+1}$: $\mathbf{q}_{[j]}$ 에 대응하는 복소수. $\overline{k_j^{\mathbb{C}}} = k_{2j} - i\, k_{2j+1}$ 은 키 복소수의 켤레복소수.
      - $\operatorname{Re}[z]$: 복소수 $z = a + ib$ 의 실수부 $a$.

    1. **행렬 관점 증명**: $R(\alpha)$ 는 직교 행렬이므로 전치행렬이 역행렬, 즉 $R(m\theta_j)^\top = R(-m\theta_j)$ 입니다. 또 각도의 덧셈 정리에 의해 두 회전의 합성은 각도의 합 $R(\alpha)R(\beta) = R(\alpha + \beta)$ 가 됩니다. 따라서 $j$ 번째 블록의 내적은 다음과 같습니다.

    $$
    \big(R(m\theta_j)\mathbf{q}_{[j]}\big)^\top \big(R(n\theta_j)\mathbf{k}_{[j]}\big)
    = \mathbf{q}_{[j]}^\top R(m\theta_j)^\top R(n\theta_j)\mathbf{k}_{[j]}
    = \mathbf{q}_{[j]}^\top R(-m\theta_j) R(n\theta_j)\mathbf{k}_{[j]}
    = \mathbf{q}_{[j]}^\top R\!\big((n - m)\theta_j\big)\mathbf{k}_{[j]}
    $$

    2. **복소수 관점 증명**: 두 복소수 $z = a + ib$, $w = c + id$ 에 대해 $\operatorname{Re}[z\overline{w}] = \operatorname{Re}[(a+ib)(c-id)] = ac + bd$ 이므로 실수 내적과 같습니다. 이제 위치 $m, n$ 만큼 회전한 복소수 $\tilde{q}_j = q_j^{\mathbb{C}} e^{im\theta_j}$ 와 $\tilde{k}_j = k_j^{\mathbb{C}} e^{in\theta_j}$ 의 내적을 계산합니다.

    $$
    \operatorname{Re}\!\left[\tilde{q}_j \overline{\tilde{k}_j}\right]
    = \operatorname{Re}\!\left[\big(q_j^{\mathbb{C}} e^{im\theta_j}\big)\,\overline{\big(k_j^{\mathbb{C}} e^{in\theta_j}\big)}\right]
    = \operatorname{Re}\!\left[q_j^{\mathbb{C}}\, \overline{k_j^{\mathbb{C}}}\, e^{im\theta_j} e^{-in\theta_j}\right]
    = \operatorname{Re}\!\left[q_j^{\mathbb{C}}\, \overline{k_j^{\mathbb{C}}}\, e^{i(m-n)\theta_j}\right]
    $$

    여기서는 $\overline{e^{in\theta_j}} = e^{-in\theta_j}$ 성질을 썼습니다. $q_j^{\mathbb{C}} \overline{k_j^{\mathbb{C}}} = (\mathbf{q}_{[j]}\cdot \mathbf{k}_{[j]}) - i(\mathbf{q}_{[j]} \times \mathbf{k}_{[j]})$ (단, $\mathbf{q}_{[j]} \times \mathbf{k}_{[j]} = q_{2j}k_{2j+1} - q_{2j+1}k_{2j}$)를 풀어 쓰면, 내적이 상대 거리 $\Delta = n - m$ 의 코사인($\cos(\Delta\theta_j)$) 과 사인($\sin(\Delta\theta_j)$) 의 선형 결합으로 나타남을 알 수 있습니다.

### 수치 예제 1: $4$ 차원 RoPE의 상대 위치 불변성 검증

헤드 차원 $d = 4$, 기저 $b = 100$ 일 때 두 쌍의 주파수는 $\theta_0 = 100^0 = 1.0$, $\theta_1 = 100^{-2/4} = 0.1$ 입니다.
쿼리 $\mathbf{q} = (1, 1, 1, 0)^\top$, 키 $\mathbf{k} = (1, 0, 0, 1)^\top$ 을 두고, 상대 거리가 똑같이 $\Delta = n - m = 3$ 인 두 위치 쌍 $(m, n) = (2, 5)$ 와 $(10, 13)$ 의 어텐션 점수를 비교해 봅시다.

1. **이론식(상대 거리 $\Delta = 3$ 만 대입)**:
   - $0$ 번 쌍: $(1, 1) \begin{bmatrix}\cos 3 & -\sin 3 \\ \sin 3 & \cos 3\end{bmatrix} \begin{bmatrix}1 \\ 0\end{bmatrix} = \cos 3 + \sin 3$
   - $1$ 번 쌍: $(1, 0) \begin{bmatrix}\cos 0.3 & -\sin 0.3 \\ \sin 0.3 & \cos 0.3\end{bmatrix} \begin{bmatrix}0 \\ 1\end{bmatrix} = -\sin 0.3$
   - 합: $\cos(3) + \sin(3) - \sin(0.3) \approx -0.989992 + 0.141120 - 0.295520 = \mathbf{-1.144393}$

2. **직접 회전 후 내적 비교**:

| 위치 쌍 $(m, n)$ | 회전된 쿼리 $\mathbf{R}_m \mathbf{q}$ | 회전된 키 $\mathbf{R}_n \mathbf{k}$ | 내적 $(\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_n\mathbf{k})$ |
| :---: | :--- | :--- | :---: |
| $(2, 5)$ | $(-1.3254,\; 0.4932,\; 0.9801,\; 0.1987)$ | $(0.2837,\; -0.9589,\; -0.4794,\; 0.8776)$ | **$-1.144393$** |
| $(10, 13)$ | $(-0.2951,\; -1.3831,\; 0.5403,\; 0.8415)$ | $(0.9074,\; 0.4202,\; -0.9636,\; 0.2675)$ | **$-1.144393$** |

벡터의 네 성분은 위치마다 완전히 달라졌지만, 내적 값은 소수점 아래 여섯 자리까지 **$-1.144393$** 으로 정확히 일치합니다.

---

## 2. 다중 주파수 파장 스펙트럼과 장거리 감쇠

### 기하급수적 주파수 사다리와 파장

RoPE는 차원 쌍 $j = 0, 1, \dots, d/2 - 1$ 에 대해 각주파수를 등비수열로 배치합니다.

$$
\theta_j = b^{-2j/d}, \qquad \lambda_j = \frac{2\pi}{\theta_j} = 2\pi\, b^{2j/d}, \qquad r_j = \frac{L}{\lambda_j} = \frac{L \theta_j}{2\pi}
$$

여기서 $b$ 는 **기저(base)**(초기 LLaMA·DeepSeek는 $b = 10{,}000$, Qwen3·Gemma 3 전역층은 $b = 10^6$), $\lambda_j$ 는 쌍 $j$ 가 한 바퀴($2\pi$ 라디안) 도는 데 필요한 토큰 수인 **파장(wavelength)**, $r_j$ 는 사전학습 문맥 길이 $L$ 안에서 쌍 $j$ 가 회전하는 **총 바퀴 수(number of rotations)** 입니다.

- **고주파 쌍 ($j \approx 0$)**: $\theta_0 = 1$, $\lambda_0 = 2\pi \approx 6.28$ 토큰. $6$ 토큰마다 한 바퀴씩 빠르게 회전하며 인접 토큰의 정밀한 순서(초침 역할)를 구별합니다.
- **저주파 쌍 ($j \approx d/2 - 1$)**: 예를 들어 $d = 128, b = 10{,}000$ 이면 $\theta_{63} \approx 1.155 \times 10^{-4}$, $\lambda_{63} \approx 54{,}410$ 토큰. 아주 느리게 회전하며 문단·문서 단위의 거시적 거리(시침 역할)를 부호화합니다.

<figure markdown>
![RoPE 쌍별 회전 속도와 파장](images/07-rope-wavelengths.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> RoPE 의 쌍별 회전 속도와 파장</span>

$d = 128$, $b = 10{,}000$ 인 경우입니다. 왼쪽은 쌍 $j = 0, 16, 32$ 의 $\cos(m\theta_j)$ 입니다. 파장이 $6.3$, $62.8$, $628.3$ 토큰으로 열 배씩 늘어납니다. 오른쪽은 모든 쌍의 파장을 로그 축에 그린 것입니다. $L = 4{,}096$ 선보다 위인 $j \ge 46$ 쌍은 학습 길이 안에서 한 바퀴를 돌지 못합니다.
</figcaption>
</figure>

### 위상 간섭과 장거리 감쇠(Long-Range Decay)

수십 개의 서로 다른 주파수 $\theta_j$ 를 동시에 더하면 푸리에 변환의 정현파 중첩([3장](03-fourier-transform.md))에서 나타나는 현상과 똑같은 **위상 상쇄(phase cancellation)** 가 일어납니다. 상대 거리 $\Delta = n - m$ 가 커지면 주파수 $\theta_j$ 마다 위상 $\Delta \theta_j$ 가 제각기 다른 속도로 어긋나므로, 성분들이 서로 보강 간섭을 일으키던 $\Delta = 0$ 일 때와 달리 거리가 멀어질수록 어텐션 점수의 평균 크기가 감소합니다.

??? note "수식 배경과 전개: 아벨 합(Abel summation)을 통한 RoPE 장거리 감쇠 상계 유도"
    Su et al.(RoFormer)은 서로 다른 주파수들의 합이 거리가 멀어질수록 감쇠한다는 사실을 **아벨 부분합 공식(Abel summation, 이산 부분 적분)** 으로 증명했습니다.

    - **기호 설명**:
      - $h_j = q_j^{\mathbb{C}} \overline{k_j^{\mathbb{C}}}$: $j$ 번째 차원 쌍의 내용 기반 복소 내적 계수 ($j = 0, \dots, d/2 - 1$).
      - $S_k(\Delta) = \sum_{j=0}^{k-1} e^{i \Delta \theta_j}$ ($S_0 = 0$): 앞선 $k$ 개 주파수의 회전 위상 부분합.
      - $\Delta h_j = h_j - h_{j+1}$: 인접 주파수 쌍 사이의 계수 차이.

    1. **부분합 변환(아벨 합)**: $e^{i\Delta\theta_j} = S_{j+1}(\Delta) - S_j(\Delta)$ 를 내적 합 $\sum_{j=0}^{d/2-1} h_j e^{i\Delta\theta_j}$ 에 대입하고 항을 재배열합니다.

    $$
    \sum_{j=0}^{d/2-1} h_j \big(S_{j+1} - S_j\big)
    = h_{d/2 - 1} S_{d/2} + \sum_{j=0}^{d/2-2} \big(h_j - h_{j+1}\big) S_{j+1}
    $$

    2. **삼각 부등식 상계**: $h_j$ 와 인접 차분 $\max_j |h_j - h_{j+1}|$ 이 유계 상수 $M$ 이하라면, 전체 점수의 절대값은 회전 위상 부분합 $|S_k(\Delta)|$ 의 크기에 의해 지배됩니다.

    $$
    \left| \operatorname{Re} \sum_{j=0}^{d/2-1} h_j e^{i\Delta\theta_j} \right|
    \le \max_j |h_j - h_{j+1}| \sum_{k=1}^{d/2-1} |S_k(\Delta)| + |h_{d/2-1}|\, |S_{d/2}(\Delta)|
    $$

    3. **물리·푸리에적 의미**: $\Delta = 0$ 이면 모든 $e^{i \cdot 0} = 1$ 이므로 $|S_k(0)| = k$ 로 최대 보강 간섭이 일어납니다. 반대로 $\Delta$ 가 커지면 기하급수적으로 흩어진 각도 $\Delta\theta_j$ 들이 단위원 주위에 고르게 퍼져 $S_k(\Delta)$ 가 상쇄되므로 상계가 줄어듭니다(리만-르베그 보조정리의 이산 유비). 반대로 **부분 RoPE(p-RoPE)** 처럼 일부 차원을 회전하지 않으면($\theta_j = 0$), 해당 차원은 $\Delta$ 와 무관하게 감쇠하지 않는 DC(직류) 성분이 되어 원거리 내용 검색 성능을 받쳐 줍니다([1. RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md)).

---

## 3. 긴 문맥 확장의 주파수 기하: PI, NTK-aware, YaRN

### 왜 학습 길이를 넘기면 외삽이 깨지는가?

길이 $L$ 로 사전학습한 모델에 $L' = s L$ ($s > 1$) 길이의 문맥을 그대로 넣으면 성능이 급격히 무너집니다. 이유를 주파수 대역별로 분해하면 명확합니다([2. 긴 문맥 확장](../../ai/llm-techniques/02-long-context.md)).

- **빠른 쌍 ($r_j = L / \lambda_j \ge 1$)**: 학습 중 이미 $[0, 2\pi)$ 전체 원주를 한 바퀴 이상 돌았습니다. 문맥이 $s$ 배 늘어도 어차피 $2\pi$ 로 모듈로가 취해지므로, 모델이 처음 보는 각도가 없습니다.
- **느린 쌍 ($r_j < 1$)**: 학습 중 $0$ 부터 최대 각도 $\phi_{\max, j} = L \theta_j < 2\pi$ 까지만 경험했습니다. 추론에서 거리가 $L$ 을 넘으면 모델이 학습 중 한 번도 본 적 없는 미지의 위상 구간 $(L\theta_j,\; s L\theta_j]$ 에 들어가 **외삽(extrapolation) 실패**가 발생합니다. (신호 처리 관점에서는 [5장](05-sampling-aliasing.md)의 관측 창 길이 부족으로 한 주기 미만의 저주파를 분해할 수 없는 현상과 맞닿아 있습니다.)

이 문제를 풀기 위해 주파수 스펙트럼을 재조정하는 세 가지 대표 기법이 등장했습니다.

| 방법 | 주파수 변환 규칙 $\theta'_j$ | 직관과 장단점 |
| :--- | :--- | :--- |
| **위치 보간 (PI)** | $\theta'_j = \dfrac{\theta_j}{s}$ (모든 $j$) | 모든 각도를 $[0, L\theta_j]$ 안으로 압축해 외삽 제거. 대신 고주파까지 $1/s$ 로 느려져 인접 토큰 해상도 하락 |
| **NTK-aware 스케일링** | $b' = b \cdot s^{d/(d-2)} \implies \theta'_j = (b')^{-2j/d}$ | $\theta'_0 = 1$ 은 유지하고 $\theta'_{d/2-1} = \theta_{d/2-1}/s$ 로 맞춤. 고주파 보존이 뛰어나지만 중간 대역은 여전히 다소 느려짐 |
| **YaRN** | $\theta'_j = (1 - \gamma(r_j))\dfrac{\theta_j}{s} + \gamma(r_j)\,\theta_j$ | 학습 중 회전 수 $r_j$ 를 기준으로 빠른 쌍($r_j > \beta$)은 불변, 느린 쌍($r_j < \alpha$)은 PI, 중간만 선형 혼합 + 온도 보정 |

YaRN의 램프 함수 $\gamma(r)$ 와 소프트맥스 엔트로피 평탄화를 막기 위한 어텐션 온도 보정식 $\sqrt{1/t}$ 는 다음과 같습니다.

$$
\gamma(r_j) = \begin{cases} 0 & r_j < \alpha \\ \dfrac{r_j - \alpha}{\beta - \alpha} & \alpha \le r_j \le \beta \\ 1 & r_j > \beta \end{cases}, \qquad
\sqrt{\frac{1}{t}} = 0.1 \ln s + 1
$$

??? note "수식 배경과 전개: NTK-aware 기저 변환식 $b' = b \cdot s^{d/(d-2)}$ 유도"
    왜 NTK-aware 스케일링의 새 기저 공식에 지수 $\frac{d}{d-2}$ 가 붙을까요? 목표는 **"가장 빠른 쌍($j=0$)의 주파수는 $1$ 로 고정하고, 가장 느린 쌍($j = d/2 - 1$)의 주파수만 정확히 $1/s$ 배로 늦추도록 기저 $b$ 를 $b'$ 으로 바꾸는 것"** 입니다.

    - **기호 설명**:
      - $d$: 헤드 차원(짝수). 차원 쌍은 $j = 0, 1, \dots, \frac{d}{2} - 1$ 까지 있습니다.
      - $s = L'/L > 1$: 문맥 확장 배율 (예: $4{,}096 \to 32{,}768$ 이면 $s = 8$).
      - $b, b'$: 각각 원래 기저와 스케일링된 새 기저.

    1. **가장 빠른 쌍 ($j = 0$) 확인**: 어떤 양수 $b'$ 을 쓰더라도 $\theta'_0 = (b')^{-2(0)/d} = (b')^0 = 1 = \theta_0$ 이 자동으로 만족됩니다.
    2. **가장 느린 쌍 ($j = \frac{d}{2} - 1$) 에 조건 부과**: 인덱스 $j = \frac{d}{2} - 1$ 을 $-2j/d$ 에 대입하면 지수는 $-\frac{2(d/2 - 1)}{d} = -\frac{d - 2}{d}$ 입니다. 새 주파수가 원래 주파수의 $1/s$ 배가 되도록 등식을 세웁니다.

    $$
    \theta'_{d/2 - 1} = \frac{\theta_{d/2 - 1}}{s} \quad \Longleftrightarrow \quad (b')^{-(d-2)/d} = s^{-1}\, b^{-(d-2)/d}
    $$

    3. **양변에 $-\frac{d}{d-2}$ 제곱 적용**:

    $$
    b' = \left(s^{-1}\, b^{-(d-2)/d}\right)^{-d/(d-2)} = b \cdot s^{d/(d-2)}
    $$

    4. **중간 쌍의 변화**: 임의의 $j$ 번째 쌍에 대해 비율을 구하면 $\frac{\theta'_j}{\theta_j} = \left(\frac{b'}{b}\right)^{-2j/d} = s^{-2j/(d-2)}$ 가 됩니다. 즉 로그 주파수 축에서 $j=0$ 의 배율 $1$ 부터 $j=d/2-1$ 의 배율 $1/s$ 까지 매끄러운 지수 곡선으로 보간됩니다.

### 수치 예제 2: $d = 128,\; b = 10{,}000,\; L = 4{,}096 \to 32{,}768\ (s=8)$ 비교

문맥을 $s = 8$ 배로 늘릴 때 대표 차원 쌍 $j \in \{0, 16, 32, 40, 48, 63\}$ 의 주파수 변화를 비교합시다. NTK-aware의 새 기저는 $b' = 10^4 \times 8^{128/126} \approx \mathbf{82{,}684.6}$, YaRN의 구간 경계는 DeepSeek-V3·원 논문을 따라 $\alpha = 1,\; \beta = 32$ 로 둡니다.

| 쌍 $j$ | 원래 $\theta_j$ | 파장 $\lambda_j$ (토큰) | 학습 바퀴 수 $r_j$ | PI ($\theta'_j/\theta_j$) | NTK-aware ($\theta'_j/\theta_j$) | YaRN 램프 $\gamma(r_j)$ | YaRN ($\theta'_j/\theta_j$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0$ | $1.00000$ | $6.3$ | $651.90$ | $0.125$ | $1.000$ | $1.000$ | $1.000$ |
| $16$ | $0.10000$ | $62.8$ | $65.19$ | $0.125$ | $0.590$ | $1.000$ | $1.000$ |
| $32$ | $0.01000$ | $628.3$ | $6.52$ | $0.125$ | $0.348$ | $0.178$ | $0.281$ |
| $40$ | $0.00316$ | $1{,}986.9$ | $2.06$ | $0.125$ | $0.267$ | $0.034$ | $0.155$ |
| $48$ | $0.00100$ | $6{,}283.2$ | $0.65$ | $0.125$ | $0.205$ | $0.000$ | $0.125$ |
| $63$ | $0.000115$ | $54{,}410.1$ | $0.075$ | $0.125$ | $0.125$ | $0.000$ | $0.125$ |

표를 보면 각 방법의 트레이드오프가 한눈에 드러납니다.
- **PI**는 $j=0$ 까지 $0.125$ 배로 늦춰 근거리 순서 해상도를 해칩니다.
- **NTK-aware**는 $j=0$ 은 $1.000$ 으로 지켰지만, 학습 중 이미 $65$ 바퀴나 돌았던 $j=16$ 도 $0.590$ 으로 불필요하게 늦추고, $j=48$ 은 $0.205$ 여서 $32\text{K}$ 끝에서 $0.65 \times 8 \times 0.205 = 1.07$ 바퀴를 돌아 학습 최대 각도($0.65$ 바퀴)를 약간 넘깁니다.
- **YaRN**은 $r_j > 32$ 인 빠른 쌍($j=0, 16$)은 $1.000$ 그대로 보존하고, $r_j < 1$ 인 느린 쌍($j=48, 63$)만 정확히 $1/8 = 0.125$ 로 눌러 외삽을 원천 차단하며, 쿼리·키에 온도 배율 $\sqrt{1/t} = 0.1\ln 8 + 1 \approx \mathbf{1.2079}$ 를 곱해 어텐션 분포의 선명도를 복원합니다.

<figure markdown>
![PI, NTK-aware, YaRN 의 쌍별 주파수 배율](images/07-context-scaling.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 세 방법의 쌍별 주파수 배율 ($s = 8$)</span>

표의 여섯 쌍(점)을 포함해 $64$ 개 쌍 전체의 배율 $\theta'_j/\theta_j$ 를 그렸습니다. PI 는 모든 쌍을 $0.125$ 로 낮춥니다. NTK-aware 는 $1$ 에서 $0.125$ 까지 점차 내려갑니다. YaRN 은 $r_j > 32$ 인 쌍을 $1$ 로 두고, $r_j < 1$ 인 쌍만 $0.125$ 로 낮춥니다.
</figcaption>
</figure>

---

## 4. 강화학습의 푸리에 기저(Fourier Basis)와 직교 특징 표현

### $[0, 1]^k$ 상태 공간의 코사인 짝함수 연장

푸리에 해석은 LLM의 위치 표현뿐 아니라, 연속 상태 공간 $s \in [0, 1]^k$ 을 다루는 **강화학습(RL)의 선형 가치 함수 근사**에서도 핵심 기저로 쓰입니다([9. 가치 함수 근사](../../ai/rl/09-function-approximation.md)). 정규화된 상태 $\mathbf{s} \in [0, 1]^k$ 에서 선형 근사 $\hat{v}(\mathbf{s}, \mathbf{w}) = \sum_{i} w_i \phi_i(\mathbf{s})$ 를 만들 때, [2장](02-fourier-series.md)에서 배운 **코사인 급수(짝함수 연장)** 를 그대로 적용해 사인 항 없이 코사인만으로 기저를 구성합니다(Konidaris et al., 2011).

- **1차원 차수 $n$ 푸리에 기저**: $\phi_m(s) = \cos(m \pi s)$, $\quad m = 0, 1, \dots, n$
- **$k$ 차원 차수 $n$ 전체 푸리에 기저**: 주파수 정수 벡터 $\mathbf{c}^i \in \{0, 1, \dots, n\}^k$ 마다 다음 특징을 둡니다(총 $(n+1)^k$ 개).

$$
\phi_i(\mathbf{s}) = \cos(\pi\, \mathbf{s}^\top \mathbf{c}^i)
$$

왜 $\sin(m\pi s)$ 가 필요 없을까요? 구간 $[0, 1]$ 에 정의된 가치 함수 $v(s)$ 를 $s = 0$ 을 축으로 $[-1, 0]$ 에 좌우 대칭 복사(짝함수 연장)한 뒤 주기 $2$ 로 확장하면, 대칭성 때문에 모든 사인 계수 $b_m = \int_{-1}^{1} v_{\text{even}}(s)\sin(m\pi s)\,ds = 0$ 이 됩니다([2장](02-fourier-series.md)). 게다가 $v_{\text{even}}(-1) = v(1) = v_{\text{even}}(1)$ 로 경계값까지 연속이어서, 단순 주기 연장 시 경계 불연속으로 생기는 **깁스 현상(Gibbs phenomenon)** 도 크게 줄어듭니다.

### 다항식 기저 vs. 푸리에 기저: 조건수와 주파수별 학습률

실제 경사 몬테카를로나 반경사 TD($0$) 학습에서 다항식 기저 $\{1, s, s^2, \dots, s^n\}$ 보다 푸리에 기저 $\{1, \cos(\pi s), \dots, \cos(n\pi s)\}$ 가 압도적으로 빠르고 안정적으로 수렴하는 이유는 선형대수와 수치해석의 **그람 행렬 조건수**에 있습니다([선형대수학 개요](../linear-algebra/index.md), [수치해석 개요](../numerical-analysis/index.md)).

또한 각 기저 함수 $\phi_i(\mathbf{s}) = \cos(\pi \mathbf{s}^\top \mathbf{c}^i)$ 의 상태 공간 기울기 노름은 $\|\nabla_{\mathbf{s}} \phi_i(\mathbf{s})\|_2 \propto \|\mathbf{c}^i\|_2$ 이므로, 고주파 항일수록 상태가 조금만 변해도 특징값이 급격히 요동칩니다. 이를 보정하기 위해 Konidaris 등은 주파수 노름에 반비례하는 **주파수별 학습률(step-size scaling)** 을 사용합니다($\mathbf{c}^0 = \mathbf{0}$ 일 때는 $\alpha_0$).

$$
\alpha_i = \frac{\alpha_0}{\|\mathbf{c}^i\|_2} \qquad (\mathbf{c}^i \ne \mathbf{0})
$$

이 규칙은 고주파 가중치가 큰 보폭 때문에 발진하는 것을 막아 주며, 일종의 대각 선조건화(diagonal preconditioning) 역할을 합니다.

??? note "수식 배경과 전개: 다항식 기저 vs. 푸리에 기저의 그람 행렬 조건수 계산"
    구간 $[0, 1]$ 에서 균등 분포(또는 근사적으로 완만한 분포)를 따라 상태를 샘플링할 때, 선형 회귀·TD 학습의 수렴 속도는 특징 벡터 상관 행렬(그람 행렬) $G_{ij} = \int_0^1 \phi_i(s)\phi_j(s)\,ds$ 의 **조건수** $\kappa_2(G) = \lambda_{\max}(G)/\lambda_{\min}(G)$ 가 결정합니다.

    - **기호 설명**:
      - $G_{\text{poly}}$: $2$ 차 다항식 기저 $\{1, s, s^2\}$ 의 그람 행렬.
      - $G_{\text{fourier}}$: $2$ 차 푸리에 코사인 기저 $\{1, \cos(\pi s), \cos(2\pi s)\}$ 의 그람 행렬.

    1. **다항식 기저의 그람 행렬(힐베르트 행렬 $H_3$)**: 각 원소를 적분하면 유명한 악조건 행렬인 힐베르트 행렬이 나옵니다.

    $$
    (G_{\text{poly}})_{ij} = \int_0^1 s^i \cdot s^j \, ds = \frac{1}{i + j + 1} \implies
    G_{\text{poly}} = \begin{bmatrix} 1 & 1/2 & 1/3 \\ 1/2 & 1/3 & 1/4 \\ 1/3 & 1/4 & 1/5 \end{bmatrix}
    $$

    이 행렬의 고윳값은 $\lambda_{\max} \approx 1.4083$, $\lambda_{\min} \approx 0.002687$ 이므로, 고작 $2$ 차($3$ 개 특징)만 써도 조건수가 $\kappa_2(G_{\text{poly}}) \approx \mathbf{524.06}$ 에 달합니다. 차수 $n$ 이 커지면 $\kappa_2(H_{n+1})$ 은 지수적으로 폭발하여 경사 하강이 극도로 느려집니다.

    2. **푸리에 코사인 기저의 그람 행렬**: 서로 다른 $m \ne n$ 에 대해 곱을 합차 공식으로 쪼개 적분합니다.

    $$
    \int_0^1 \cos(m\pi s)\cos(n\pi s)\,ds = \frac{1}{2}\int_0^1 \big[\cos((m+n)\pi s) + \cos((m-n)\pi s)\big]\,ds = 0 \qquad (m \ne n)
    $$

    대각 성분은 $m = n = 0$ 일 때 $\int_0^1 1\,ds = 1$, $m = n \ge 1$ 일 때 $\int_0^1 \cos^2(m\pi s)\,ds = \frac{1}{2}$ 입니다. 따라서 $G_{\text{fourier}}$ 는 완벽한 **대각 행렬**이 됩니다.

    $$
    G_{\text{fourier}} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1/2 & 0 \\ 0 & 0 & 1/2 \end{bmatrix} \implies \kappa_2(G_{\text{fourier}}) = \frac{1}{1/2} = \mathbf{2}
    $$

    차수 $n$ 을 $20$ 차, $100$ 차로 늘려도 $\kappa_2(G_{\text{fourier}}) = 2$ 가 변하지 않으며(상수 $1$ 에 $\frac{1}{\sqrt{2}}$ 를 맞추면 $\kappa_2 = 1$), 각 가중치가 서로 간섭하지 않고 독립적으로 빠르게 수렴합니다.

### 수치 예제 3: 가치 함수 $V(s) = s(1 - s)$ 의 푸리에 기저 근사

구간 $s \in [0, 1]$ 에서 정의된 포물선 형태의 가치 함수 $V(s) = s(1 - s)$ (양 끝 $0$, 중앙 $s = 0.5$ 에서 최댓값 $0.25$) 를 코사인 푸리에 기저로 전개해 봅시다.

1. **직교 사영으로 계수 계산**:
   - $w_0^* = \int_0^1 s(1-s)\,ds = \left[\frac{s^2}{2} - \frac{s^3}{3}\right]_0^1 = \frac{1}{6} \approx 0.16667$
   - $k \ge 1$ 일 때 $w_k^* = 2 \int_0^1 s(1-s)\cos(k\pi s)\,ds$: 부분 적분을 두 번 적용하면 홀수 $k$ 는 대칭성($s \mapsto 1-s$)으로 모두 $0$ 이 되고, 짝수 $k = 2m$ ($m \ge 1$) 만 남습니다.

$$
w_{2m}^* = -\frac{1}{\pi^2 m^2}
$$

2. **낮은 차수에서의 근사 정확도**:
   - $2$ 차 근사 ($k \le 2$, 비자명한 기저 단 $2$ 개):

$$
\hat{V}_2(s) = \frac{1}{6} - \frac{1}{\pi^2}\cos(2\pi s) \approx 0.16667 - 0.10132\cos(2\pi s)
$$

     구간 $[0, 1]$ 전체에서 평균 제곱근 오차(RMSE)가 불과 **$0.02056$** (최대 오차 $0.06535$)입니다.
   - $4$ 차 근사 ($k \le 4$): $-\frac{1}{4\pi^2}\cos(4\pi s)$ 항 하나를 더하면 RMSE가 **$0.01009$** 로 절반으로 줄어듭니다.
3. **학습률 스케일링 적용**: 기본 학습률이 $\alpha_0 = 0.01$ 이라면 $w_2$ 는 $\alpha_2 = 0.01 / 2 = 0.005$, $w_4$ 는 $\alpha_4 = 0.01 / 4 = 0.0025$ 로 줄여 줌으로써 고주파 가중치가 오버슈트 없이 부드럽게 참 계수 $w_2^* \approx -0.10132$, $w_4^* \approx -0.02533$ 으로 수렴합니다.

<figure markdown>
![포물선 가치 함수의 코사인 기저 근사와 오차](images/07-rl-fourier-approx.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> $V(s) = s(1 - s)$ 의 코사인 기저 근사</span>

왼쪽은 참 함수와 $2$ 차, $4$ 차 근사입니다. 오른쪽은 근사 오차입니다. $2$ 차 근사의 오차는 양 끝에서 가장 커서 $0.06535$ 입니다. RMSE 는 $2$ 차에서 $0.02056$, $4$ 차에서 $0.01009$ 입니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **LLM 위치 인코딩과 어텐션 아키텍처**: 본 장의 RoPE 이론은 [1. RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md)의 인터리브/반분할 구현, 부분 RoPE(p-RoPE), 멀티모달 M-RoPE와 [2. 긴 문맥 확장](../../ai/llm-techniques/02-long-context.md)의 PI·NTK·YaRN·DCA로 직접 이어집니다. 또한 DeepSeek의 MLA([5. MLA](../../ai/attention/05-mla.md))는 저랭크 키 행렬 흡수를 지키기 위해 위치 회전 차원만 별도로 분리(decoupled RoPE)하며, 최근 선형 어텐션 계열([9. KDA](../../ai/attention/09-kda.md))은 데이터 의존적 감쇠와 회전형 위상 전이를 결합해 어텐션 점수의 상대 위치 감쇠 구조를 확장합니다([스케일드 닷 프로덕트 어텐션](../../ai/attention/01-scaled-dot-product.md)).
- **신경망의 스펙트럼 편향(Spectral Bias)과 푸리에 특징**: 표준 [다층 퍼셉트론(MLP)](../../ai/d2l/03-mlp.md) 에 좌표 $(x, y)$ 를 그대로 넣으면 저주파 성분만 먼저 학습하고 고주파 디테일을 놓치는 스펙트럼 편향이 발생합니다. NeRF나 물리 정보 신경망(PINN)에서 좌표를 $\gamma(\mathbf{v}) = [\cos(2\pi B \mathbf{v}), \sin(2\pi B \mathbf{v})]$ 로 매핑하는 **랜덤 푸리에 특징(Random Fourier Features)** 은 RL의 푸리에 기저를 고차원 가우시안 커널 근사로 일반화한 것입니다.
- **강화학습 가치 근사·정책 경사와 최적화 조건수**: RL에서 푸리에 기저가 다항식 기저를 압도하는 원리([9. 가치 함수 근사](../../ai/rl/09-function-approximation.md))는 오프폴리시 TD 수렴([10. 오프폴리시 근사](../../ai/rl/10-off-policy-approximation.md))과 연속 제어 정책 경사([11. 정책 경사](../../ai/rl/11-policy-gradient.md), [13. 응용과 프론티어](../../ai/rl/13-applications-frontiers.md)) 전반에서 특징 상관성을 낮추는 핵심 설계 원칙입니다. 나아가 [최적화 알고리즘](../../ai/d2l/09-optimization.md)과 [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 이 그라디언트 분산을 정규화하는 이유 역시 악조건 그람 행렬이 만드는 골짜기 진동을 주파수(방향)별로 스케일링해 보정하는 과정으로 해석할 수 있습니다.

---

## 정리

| 주제 | 핵심 수식 / 메커니즘 | AI에서의 역할 |
| :--- | :--- | :--- |
| **RoPE 상대 위치 내적** | $(\mathbf{R}_m \mathbf{q})^\top(\mathbf{R}_n \mathbf{k}) = \operatorname{Re}\!\sum_j q_j^{\mathbb{C}} \overline{k_j^{\mathbb{C}}} e^{i(m-n)\theta_j}$ | 절대 위치 회전만으로 어텐션 점수를 상대 거리 $n - m$ 의 함수로 만듦 |
| **다중 주파수 스펙트럼** | $\theta_j = b^{-2j/d}$, $\lambda_j = 2\pi b^{2j/d}$, $r_j = L/\lambda_j$ | 고주파는 근거리 순서, 저주파는 원거리 문맥을 부호화하며 위상 상쇄로 감쇠 |
| **NTK-aware & YaRN** | $b' = b\cdot s^{d/(d-2)}$, $\theta'_j = (1-\gamma)\frac{\theta_j}{s} + \gamma\theta_j$ | 고주파 해상도를 지키면서 회전 수 $r_j < 1$ 인 저주파 외삽 실패를 제거 |
| **RL 푸리에 기저** | $\phi_i(\mathbf{s}) = \cos(\pi \mathbf{s}^\top \mathbf{c}^i)$, $\alpha_i = \alpha_0 / \|\mathbf{c}^i\|_2$ | $[0, 1]^k$ 짝함수 연장으로 직교 기저($\kappa_2 = 2$)를 얻어 TD/MC 수렴 가속 |

- `푸리에 해석과 회전 기하` 시리즈는 [1. 복소수, 오일러 공식과 회전 행렬](01-complex-rotation.md)의 단위원 회전에서 출발해 [2. 주기 함수와 푸리에 급수](02-fourier-series.md), [3. 푸리에 변환과 성질](03-fourier-transform.md), [4. 합성곱 정리와 필터링](04-convolution-theorem.md), [5. 샘플링 정리와 에일리어싱](05-sampling-aliasing.md), [6. 이산 푸리에 변환(DFT)과 FFT](06-dft-fft.md)를 거쳐 본 장에서 현대 LLM과 강화학습의 기하학적 기저로 완결됩니다.
- 책 전체 목차는 [푸리에 해석 개요](index.md)에서, 각 AI 응용의 구현 상세와 실험 결과는 [1. RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md), [2. 긴 문맥 확장](../../ai/llm-techniques/02-long-context.md), [9. 가치 함수 근사](../../ai/rl/09-function-approximation.md)에서 이어서 확인할 수 있습니다.
