---
title: 1. RoPE: 회전 위치 인코딩
tags:
  - llm
  - rope
  - positional-encoding
---

# 1. RoPE: 회전 위치 인코딩

어텐션 식에는 위치가 없습니다. 토큰 순서를 섞어도 출력은 같은 순서로 섞일 뿐입니다.
따라서 위치 정보를 따로 넣어야 합니다. 최근 LLM은 거의 모두 <strong>RoPE(rotary position embedding)</strong>를 씁니다.
RoPE는 쿼리와 키를 위치에 비례하는 각도로 회전합니다. 그러면 두 벡터의 내적이 상대 거리에만 의존합니다.
이 장은 2차원 회전에서 이 성질을 유도합니다. 그다음 고차원 주파수 배치, 장거리 감쇠, 모델별 변형(부분 RoPE, 분리 RoPE, M-RoPE), 구현 방식을 정리합니다.

!!! info "자료"
    - Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), 2021.
    - 사인·코사인 위치 인코딩은 [신경망 기초 8장 7절](../d2l/08-attention-transformer.md)에 있습니다.
    - 모델 설정값: Qwen3.5-397B-A17B, GLM-4.5, GLM-5, Gemma 4 31B, DeepSeek-V3.2의 공개 `config.json`.

## 1. 덧셈 위치 인코딩의 한계

원래 트랜스포머는 위치 벡터 $\mathbf{p}_m$ 을 입력 임베딩에 더했습니다. 위치 $m$ 의 쿼리와 위치 $n$ 의 키의 점수를 풀어 씁니다.

$$
(\mathbf{x}_m + \mathbf{p}_m)^\top \mathbf{W}_Q^\top \mathbf{W}_K (\mathbf{x}_n + \mathbf{p}_n)
= \underbrace{\mathbf{x}_m^\top \mathbf{A}\mathbf{x}_n}_{\text{내용}} + \underbrace{\mathbf{x}_m^\top \mathbf{A}\mathbf{p}_n + \mathbf{p}_m^\top \mathbf{A}\mathbf{x}_n}_{\text{내용과 위치의 섞임}} + \underbrace{\mathbf{p}_m^\top \mathbf{A}\mathbf{p}_n}_{\text{위치}}
$$

$\mathbf{A} = \mathbf{W}_Q^\top\mathbf{W}_K$ 입니다. 문제는 세 가지입니다.

1. 위치 항이 절대 위치 $m, n$ 에 의존합니다. 언어에서 중요한 것은 보통 "몇 칸 떨어졌는가"입니다.
2. 가운데 두 항은 내용과 위치를 섞습니다. 모델이 이 섞임을 따로 풀어야 합니다.
3. 위치 정보가 입력에서 한 번만 들어가므로, 층을 지나며 희석됩니다.

상대 위치 편향(T5 등)은 점수에 $b_{n-m}$ 을 더해 1번을 풉니다. 하지만 거리마다 학습한 값을 표로 보관해야 합니다.
RoPE는 **점수 자체가 상대 거리의 함수가 되도록** 쿼리와 키를 변환합니다. 모든 층의 어텐션에 직접 적용합니다.

## 2. 2차원에서 유도하기

### 조건

함수 $f(\mathbf{x}, m)$ 이 위치 $m$ 의 벡터를 변환한다고 합니다. 원하는 성질은 다음과 같습니다.

$$
f(\mathbf{q}, m)^\top f(\mathbf{k}, n) = g(\mathbf{q}, \mathbf{k}, n - m)
$$

내적이 $\mathbf{q}, \mathbf{k}$ 와 거리 $n - m$ 에만 의존하면 됩니다.

### 답: 회전

2차원 회전 행렬은 이 조건을 만족합니다.

$$
\mathbf{R}_m = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix},\qquad
f(\mathbf{x}, m) = \mathbf{R}_m\mathbf{x}
$$

**증명.** 회전 행렬은 직교 행렬이므로 $\mathbf{R}_m^\top = \mathbf{R}_{-m}$ 입니다. 회전 두 번은 각도의 합만큼 한 번 회전한 것과 같으므로 $\mathbf{R}_{-m}\mathbf{R}_n = \mathbf{R}_{n-m}$ 입니다.

$$
(\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_n\mathbf{k}) = \mathbf{q}^\top\mathbf{R}_m^\top\mathbf{R}_n\mathbf{k} = \mathbf{q}^\top\mathbf{R}_{n-m}\,\mathbf{k}
$$

오른쪽은 $n - m$ 에만 의존합니다. 회전은 노름도 바꾸지 않으므로 $\|\mathbf{R}_m\mathbf{q}\| = \|\mathbf{q}\|$ 입니다. 위치를 넣어도 벡터의 크기가 변하지 않습니다.

??? note "수식 배경과 전개: 회전 행렬의 두 성질을 성분으로 확인하기"
    **기호와 배경**: 증명은 $\mathbf{R}_m^\top = \mathbf{R}_{-m}$ 과 $\mathbf{R}_{-m}\mathbf{R}_n = \mathbf{R}_{n-m}$ 두 성질을 씁니다. 두 성질을 행렬 성분으로 직접 계산합니다.

    - $\mathbf{R}_m$: 벡터를 반시계 방향으로 $m\theta$ 라디안 돌리는 $2 \times 2$ 행렬입니다.
    - $\top$ (전치): 행과 열을 맞바꿉니다. $2 \times 2$ 행렬에서는 대각선 밖의 두 성분이 자리를 바꿉니다.
    - 삼각함수의 대칭: $\cos(-x) = \cos x$, $\sin(-x) = -\sin x$ 입니다.

    **단계별 전개**:

    1. 전치하면 $\sin$ 의 부호 위치가 바뀝니다. 이 행렬은 각도 $-m\theta$ 의 회전 행렬과 같습니다.

    $$
    \mathbf{R}_m^\top = \begin{pmatrix} \cos m\theta & \sin m\theta \\ -\sin m\theta & \cos m\theta \end{pmatrix}
    = \begin{pmatrix} \cos(-m\theta) & -\sin(-m\theta) \\ \sin(-m\theta) & \cos(-m\theta) \end{pmatrix} = \mathbf{R}_{-m}
    $$

    2. $\mathbf{R}_{-m}\mathbf{R}_n$ 의 첫 행을 곱합니다. 삼각함수의 덧셈 정리를 적용합니다.

    $$
    \cos m\theta\cos n\theta + \sin m\theta\sin n\theta = \cos\big((n-m)\theta\big),\qquad
    -\cos m\theta\sin n\theta + \sin m\theta\cos n\theta = -\sin\big((n-m)\theta\big)
    $$

    3. 둘째 행도 같은 방법으로 $\sin((n-m)\theta)$, $\cos((n-m)\theta)$ 가 됩니다. 네 성분을 모으면 각도 $(n-m)\theta$ 의 회전 행렬입니다.

    $$
    \mathbf{R}_{-m}\mathbf{R}_n = \begin{pmatrix} \cos (n-m)\theta & -\sin (n-m)\theta \\ \sin (n-m)\theta & \cos (n-m)\theta \end{pmatrix} = \mathbf{R}_{n-m}
    $$

    4. $n = m$ 을 넣으면 $\mathbf{R}_m^\top\mathbf{R}_m = \mathbf{R}_0 = \mathbf{I}$ 입니다. 이 식에서 노름 보존이 나옵니다.

    $$
    \|\mathbf{R}_m\mathbf{q}\|^2 = (\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_m\mathbf{q}) = \mathbf{q}^\top\mathbf{R}_m^\top\mathbf{R}_m\mathbf{q} = \mathbf{q}^\top\mathbf{q} = \|\mathbf{q}\|^2
    $$

    **직관**: 쿼리를 $m\theta$, 키를 $n\theta$ 만큼 돌리면 두 벡터의 사잇각은 $(n-m)\theta$ 만큼만 바뀝니다. 절대 각도는 내적에서 서로 지워집니다.

    - **관련 기초 문서**: [1. 복소수, 오일러 공식과 회전 행렬](../../math/fourier-analysis/01-complex-rotation.md), [3. 직교성](../../math/linear-algebra/03-orthogonality.md)

### 손계산 예제

$\theta = 1$, $\mathbf{q} = \mathbf{k} = (1, 0)$ 으로 둡니다.

| 위치 $(m, n)$ | $\mathbf{R}_m\mathbf{q}$ | $\mathbf{R}_n\mathbf{k}$ | 점수 |
| --- | --- | --- | --- |
| (1, 3) | $(\cos 1, \sin 1) = (0.540, 0.841)$ | $(\cos 3, \sin 3) = (-0.990, 0.141)$ | $-0.535 + 0.119 = -0.416$ |
| (5, 7) | $(\cos 5, \sin 5) = (0.284, -0.959)$ | $(\cos 7, \sin 7) = (0.754, 0.657)$ | $0.214 - 0.630 = -0.416$ |

두 경우 모두 점수가 $\cos 2 = -0.416$ 입니다. 절대 위치는 다르지만 거리가 2로 같기 때문입니다.

<figure markdown>
![2차원 회전과 상대 위치 성질](images/t01-rope-relative.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 2차원 회전과 상대 위치 성질</span>

절대 방향이 달라도 거리가 같으면 사잇각이 같습니다. 따라서 점수 행렬은 같은 대각선 위의 값이 같습니다(퇴플리츠 행렬).
</figcaption>
</figure>

## 3. 고차원으로 늘리기

### 차원 쌍마다 다른 주파수

$d$ 차원 벡터를 $d/2$ 개의 2차원 쌍으로 나누고, 쌍 $i$ 를 각속도 $\theta_i$ 로 회전합니다.

$$
\theta_i = b^{-2i/d},\qquad i = 0, 1, \ldots, d/2 - 1
$$

$b$ 는 <strong>기저 주파수(base)</strong>입니다. 원 논문은 $b = 10{,}000$ 을 썼습니다. 전체 변환은 블록 대각 행렬입니다.

$$
\mathbf{R}_m = \operatorname{diag}\big(\mathbf{R}_m^{(\theta_0)},\ \mathbf{R}_m^{(\theta_1)},\ \ldots,\ \mathbf{R}_m^{(\theta_{d/2-1})}\big)
$$

블록마다 2절의 증명이 성립하므로, 전체 내적도 거리에만 의존합니다.

$$
(\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_n\mathbf{k}) = \sum_{i=0}^{d/2-1} \mathbf{q}_{[i]}^\top\,\mathbf{R}_{n-m}^{(\theta_i)}\,\mathbf{k}_{[i]}
$$

??? note "수식 배경과 전개: 블록 하나의 내적을 코사인과 사인으로 풀기"
    **기호와 배경**: 블록 대각 행렬은 차원 쌍마다 따로 작용합니다. 따라서 전체 내적은 쌍별 내적의 합입니다. 쌍 하나의 항을 성분으로 풀어 씁니다.

    - $\mathbf{q}_{[i]} = (q_1, q_2)$, $\mathbf{k}_{[i]} = (k_1, k_2)$: 쌍 $i$ 에 속한 두 성분입니다.
    - $\Delta = n - m$: 키 위치에서 쿼리 위치를 뺀 상대 거리입니다.
    - $\mathbf{R}_{\Delta}^{(\theta_i)}$: 각도 $\Delta\theta_i$ 의 $2 \times 2$ 회전 행렬입니다.

    **단계별 전개**:

    1. 먼저 키 쪽 두 성분을 $\Delta\theta_i$ 만큼 회전합니다.

    $$
    \mathbf{R}_{\Delta}^{(\theta_i)}\mathbf{k}_{[i]} = \big(k_1\cos\Delta\theta_i - k_2\sin\Delta\theta_i,\ \ k_1\sin\Delta\theta_i + k_2\cos\Delta\theta_i\big)
    $$

    2. 이 벡터와 $(q_1, q_2)$ 의 내적을 구하고, $\cos$ 항과 $\sin$ 항으로 묶습니다.

    $$
    \mathbf{q}_{[i]}^\top\mathbf{R}_{\Delta}^{(\theta_i)}\mathbf{k}_{[i]} = (q_1k_1 + q_2k_2)\cos\Delta\theta_i + (q_2k_1 - q_1k_2)\sin\Delta\theta_i
    $$

    3. 아래 4차원 예제는 두 쌍 모두 $(q_1, q_2) = (k_1, k_2) = (1, 0)$ 입니다. $\cos$ 의 계수는 1, $\sin$ 의 계수는 0입니다. $\theta_0 = 1$, $\theta_1 = 0.1$ 을 넣어 두 쌍을 더합니다.

    $$
    (\mathbf{R}_m\mathbf{q})^\top(\mathbf{R}_n\mathbf{k}) = \cos\Delta + \cos 0.1\Delta
    $$

    **직관**: 쌍마다 점수는 진폭이 내용($\mathbf{q}$, $\mathbf{k}$)으로 정해지고 위상이 거리($\Delta\theta_i$)로 정해지는 파동입니다. 전체 점수는 주파수가 다른 파동 $d/2$ 개의 합입니다.

    - **관련 기초 문서**: [7. AI의 회전 위치 인코딩과 주파수 기저](../../math/fourier-analysis/07-rope-frequency-ai.md), [1. 복소수, 오일러 공식과 회전 행렬](../../math/fourier-analysis/01-complex-rotation.md)

**4차원 예제.** $d = 4$, $b = 100$ 이면 $\theta_0 = 1$, $\theta_1 = 100^{-1/2} = 0.1$ 입니다. $\mathbf{q} = \mathbf{k} = (1, 0, 1, 0)$ 이면 점수는 $\cos(\Delta) + \cos(0.1\Delta)$ 입니다($\Delta = n - m$).

| $\Delta$ | 빠른 쌍 $\cos\Delta$ | 느린 쌍 $\cos 0.1\Delta$ | 점수 |
| --- | --- | --- | --- |
| 0 | 1 | 1 | 2.000 |
| 1 | 0.540 | 0.995 | 1.535 |
| 10 | $-0.839$ | 0.540 | $-0.299$ |
| 31 | 0.915 | $-0.999$ | $-0.084$ |

빠른 쌍은 가까운 거리를 구별하고, 느린 쌍은 먼 거리를 구별합니다. 시계의 초침과 시침에 비유할 수 있습니다.
위치 (0, 10)과 (3, 13)으로 직접 계산해도 둘 다 $-0.299$ 입니다.

### 복소수로 보기

차원 쌍 $(x_{2i}, x_{2i+1})$ 을 복소수 $z_i = x_{2i} + \mathrm{i}\,x_{2i+1}$ 로 보면 회전은 곱셈입니다.

$$
\tilde{z}_i = z_i\,e^{\mathrm{i} m\theta_i},\qquad
\operatorname{Re}\!\big[\tilde{q}_i\,\overline{\tilde{k}_i}\big] = \operatorname{Re}\!\big[q_i\,\overline{k_i}\,e^{\mathrm{i}(m-n)\theta_i}\big]
$$

LLaMA 원본 구현은 이 복소수 형태(`torch.polar`)로 RoPE를 계산합니다.

??? note "수식 배경과 전개: 복소수 곱이 회전 내적과 같은 이유"
    **기호와 배경**: 2차원 벡터 $(a, b)$ 를 복소수 $a + \mathrm{i}\,b$ 로 적으면 회전을 곱셈 한 번으로 쓸 수 있습니다.

    - $e^{\mathrm{i}\varphi} = \cos\varphi + \mathrm{i}\sin\varphi$: 오일러 공식입니다. 이 수를 곱하면 복소수가 $\varphi$ 만큼 회전합니다.
    - $\overline{z}$ (켤레): 허수부의 부호를 뒤집습니다. $\overline{e^{\mathrm{i}\varphi}} = e^{-\mathrm{i}\varphi}$ 입니다.
    - $\operatorname{Re}[\cdot]$: 복소수의 실수부입니다.
    - $q = q_1 + \mathrm{i}\,q_2$, $k = k_1 + \mathrm{i}\,k_2$: 쌍 $i$ 의 쿼리와 키입니다. 첨자 $i$ 는 생략합니다.

    **단계별 전개**:

    1. 회전하지 않은 두 복소수로 $q\,\overline{k}$ 를 계산합니다. 실수부가 2차원 내적입니다.

    $$
    q\,\overline{k} = (q_1 + \mathrm{i}\,q_2)(k_1 - \mathrm{i}\,k_2) = (q_1k_1 + q_2k_2) + \mathrm{i}\,(q_2k_1 - q_1k_2)
    $$

    2. 쿼리는 위치 $m$, 키는 위치 $n$ 으로 회전합니다. 켤레를 취하면 키 쪽 지수의 부호가 바뀌고, 지수끼리 더해집니다.

    $$
    \tilde{q}\,\overline{\tilde{k}} = q\,e^{\mathrm{i}m\theta}\cdot\overline{k}\,e^{-\mathrm{i}n\theta} = q\,\overline{k}\,e^{\mathrm{i}(m-n)\theta}
    $$

    3. $\Delta = n - m$ 으로 두면 $e^{\mathrm{i}(m-n)\theta} = \cos\Delta\theta - \mathrm{i}\sin\Delta\theta$ 입니다. 1단계 결과에 곱하고 실수부만 모읍니다.

    $$
    \operatorname{Re}\!\big[\tilde{q}\,\overline{\tilde{k}}\big] = (q_1k_1 + q_2k_2)\cos\Delta\theta + (q_2k_1 - q_1k_2)\sin\Delta\theta
    $$

    4. 이 식은 회전 행렬로 구한 블록 내적 $\mathbf{q}_{[i]}^\top\mathbf{R}_{\Delta}^{(\theta_i)}\mathbf{k}_{[i]}$ 와 같습니다. 절대 위치 $m$, $n$ 은 차이 $\Delta$ 로만 남습니다.

    **직관**: 행렬 곱 대신 복소수 곱 한 번으로 회전합니다. 켤레 곱에서 두 위상이 빼지므로 상대 거리만 남습니다.

    - **관련 기초 문서**: [1. 복소수, 오일러 공식과 회전 행렬](../../math/fourier-analysis/01-complex-rotation.md), [7. AI의 회전 위치 인코딩과 주파수 기저](../../math/fourier-analysis/07-rope-frequency-ai.md)

## 4. 장거리 감쇠와 파장

### 감쇠

$\mathbf{q} = \mathbf{k}$ 이고 모든 성분이 같다고 놓으면 점수는 $\sum_i \cos(\Delta\theta_i)$ 입니다.
$\Delta$ 가 커지면 주파수가 다른 코사인들의 위상이 흩어져 서로 상쇄됩니다. 따라서 거리가 멀수록 점수가 평균적으로 줄어듭니다.

<figure markdown>
![RoPE 차원 쌍별 파장과 거리에 따른 점수](images/attn-rope.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> RoPE 차원 쌍별 파장과 거리에 따른 점수</span>

$d = 128$ 에서 차원 쌍별 파장과 거리별 점수입니다. 거리가 멀수록 점수가 줄고, 기저가 클수록 천천히 줄어듭니다.
</figcaption>
</figure>

이 감쇠는 "가까운 토큰을 더 본다"는 귀납 편향을 줍니다. 대신 긴 문맥에서 먼 토큰을 찾을 때는 방해가 됩니다.

### 파장 계산

쌍 $i$ 가 한 바퀴 도는 데 필요한 토큰 수(파장)는 $\lambda_i = 2\pi/\theta_i = 2\pi\,b^{2i/d}$ 입니다.
가장 빠른 쌍($i = 0$)은 언제나 $2\pi \approx 6.3$ 토큰입니다. 가장 느린 쌍($i = d/2 - 1$)은 $b$ 에 따라 달라집니다.

??? note "수식 배경과 전개: 파장 공식과 가장 느린 쌍의 값"
    **기호와 배경**: 쌍 $i$ 는 토큰 한 칸마다 $\theta_i$ 라디안 회전합니다. 한 바퀴는 $2\pi$ 라디안입니다.

    - $\theta_i = b^{-2i/d}$: 쌍 $i$ 의 각속도(라디안/토큰)입니다.
    - $\lambda_i$: 쌍 $i$ 가 한 바퀴 도는 데 필요한 토큰 수(파장)입니다.

    **단계별 전개**:

    1. $\lambda_i$ 칸을 가면 회전각이 $2\pi$ 가 되어야 합니다. 이 조건을 $\lambda_i$ 로 풉니다.

    $$
    \lambda_i\,\theta_i = 2\pi \quad\Longrightarrow\quad \lambda_i = \frac{2\pi}{\theta_i} = 2\pi\,b^{2i/d}
    $$

    2. 이웃한 두 쌍의 파장 비는 $i$ 와 무관한 상수입니다. 따라서 파장은 등비수열입니다.

    $$
    \frac{\lambda_{i+1}}{\lambda_i} = \frac{b^{2(i+1)/d}}{b^{2i/d}} = b^{2/d}
    $$

    3. 가장 느린 쌍은 $i = d/2 - 1$ 입니다. 지수는 $2i/d = (d-2)/d$ 입니다.

    $$
    \lambda_{d/2-1} = 2\pi\,b^{(d-2)/d}
    $$

    4. $d = 128$, $b = 10^4$ 을 넣습니다. 지수는 $4 \times 126/128 = 3.9375$ 입니다.

    $$
    \lambda_{63} = 2\pi \times 10^{3.9375} \approx 6.283 \times 8{,}660 \approx 54{,}400
    $$

    **직관**: 파장은 $2\pi$ 에서 약 $2\pi b$ 까지 같은 비율로 늘어납니다. 기저 $b$ 는 가장 긴 파장을 정하는 값입니다.

    - **관련 기초 문서**: [7. AI의 회전 위치 인코딩과 주파수 기저](../../math/fourier-analysis/07-rope-frequency-ai.md), [2. 주기 함수와 푸리에 급수](../../math/fourier-analysis/02-fourier-series.md)

| 기저 $b$ ($d = 128$) | 가장 느린 쌍의 파장 | 쓰는 모델 |
| --- | --- | --- |
| $10^4$ | $2\pi \times 10^{4 \cdot 126/128} \approx 54{,}400$ | Gemma 3·4 로컬층, DeepSeek |
| $10^6$ | 약 506만 | Gemma 3·4 전역층, Qwen3, GLM-4.5·5 |
| $10^7$ | 약 4,884만 | Qwen3-Next, Qwen3.5 |

$b = 10^4$ 이면 128K 문맥에서 모든 쌍이 한 바퀴 이상 돕니다. 학습에서 본 적 없는 각도 조합이 생기므로 긴 문맥이 깨집니다.
이 문제와 해결책(기저 키우기, 위치 보간, YaRN)은 [2장](02-long-context.md)에서 다룹니다.

## 5. 모델별 변형

### 부분 RoPE

헤드 차원의 일부에만 RoPE를 적용하고, 나머지 차원은 회전하지 않습니다.

| 모델 | 회전 비율 | 헤드 차원 | 회전 차원 |
| --- | --- | --- | --- |
| GLM-4, GLM-4.5 | 50% (`partial_rotary_factor: 0.5`) | 128 | 64 |
| Qwen3-Next, Qwen3.5 | 25% (`partial_rotary_factor: 0.25`) | 256 | 64 |
| Gemma 4 전역층 | 25% (`rope_type: proportional`) | 512 | 128 |

회전하지 않는 차원은 위치와 무관한 내용 유사도를 계산합니다. 감쇠를 받지 않으므로 먼 토큰도 내용이 같으면 높은 점수를 받습니다.

<figure markdown>
![부분 RoPE의 거리별 점수](images/t01-partial-rope.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 부분 RoPE의 거리별 점수</span>

회전하지 않는 차원이 점수의 바닥을 받칩니다. 25%만 회전하면 점수가 약 0.75 아래로 내려가지 않습니다.
</figcaption>
</figure>

Gemma 4의 <strong>p-RoPE(proportional RoPE)</strong>는 회전할 차원 쌍을 25%로 줄인 전역층용 RoPE입니다.
전역층은 문맥 전체를 보는 층이므로, 위치보다 내용으로 먼 토큰을 찾는 능력이 중요합니다. 로컬층은 일반 RoPE($b = 10^4$, 전체 차원)를 그대로 씁니다.

### 분리 RoPE (MLA)

DeepSeek의 MLA는 키를 저차원 잠재 벡터에서 복원합니다. 복원 행렬을 쿼리 쪽에 흡수해 계산을 줄입니다.
그런데 키에 RoPE를 적용하면 회전 행렬이 두 행렬 사이에 끼어 흡수가 깨집니다.

$$
(\mathbf{R}_t\mathbf{W}^{UQ}\mathbf{c}_t^Q)^\top(\mathbf{R}_j\mathbf{W}^{UK}\mathbf{c}_j^{KV}) = \mathbf{c}_t^{Q\top}\,\mathbf{W}^{UQ\top}\,\mathbf{R}_{j-t}\,\mathbf{W}^{UK}\,\mathbf{c}_j^{KV}
$$

따라서 위치 정보만 따로 작은 차원(64차원, `qk_rope_head_dim: 64`)으로 분리합니다. 점수는 "내용 항 + 위치 항"의 합이 됩니다.
DeepSeek V2·V3·V3.2와 GLM-5가 이 방식을 씁니다. 자세한 유도는 [어텐션 메커니즘 5장](../attention/05-mla.md)에 있습니다.
DeepSeek V4는 마지막 64차원에만 RoPE를 적용합니다. 키가 곧 값이므로 출력의 마지막 64차원에 위치 $-i$ 의 RoPE를 다시 적용해 상대 위치만 남깁니다.

### M-RoPE: 이미지와 영상의 위치

이미지 패치는 위치가 1차원이 아니라 (시간, 높이, 너비) 3차원입니다.
<strong>M-RoPE(multimodal RoPE)</strong>는 회전 차원 쌍을 세 구간으로 나누고, 구간마다 다른 좌표로 회전합니다(Qwen2-VL에서 도입).
Qwen3.5의 설정은 `mrope_section: [11, 11, 10]` 입니다. 회전 차원 64(헤드 차원 256의 25%)를 32쌍으로 보고, 시간 11쌍, 높이 11쌍, 너비 10쌍에 나눕니다. `mrope_interleaved: true` 는 세 좌표의 쌍을 번갈아 배치한다는 뜻입니다.
텍스트 토큰은 세 좌표가 모두 같은 위치 번호를 가집니다. 따라서 텍스트만 보면 일반 RoPE와 같습니다.

## 6. 구현: 인터리브 방식과 반 분할 방식

RoPE는 "어느 두 차원을 한 쌍으로 묶는가"에 따라 두 가지 구현이 있습니다.

| 방식 | 쌍 $i$ 의 차원 | 쓰는 곳 |
| --- | --- | --- |
| 인터리브(interleave) | $(x_{2i},\ x_{2i+1})$ | 원 논문, GLM-5 (`rope_interleave: true`) |
| 반 분할(half-split, `rotate_half`) | $(x_i,\ x_{i + d/2})$ | Hugging Face LLaMA 계열 구현 |

수학적으로 두 방식은 차원 순서만 다릅니다. 하지만 같은 가중치에 다른 방식을 쓰면 결과가 달라집니다.
체크포인트를 다른 프레임워크로 옮길 때는 $\mathbf{W}_Q, \mathbf{W}_K$ 의 출력 행 순서를 바꿔야 합니다.

```python
import torch

def rope_halfsplit(x, pos, base=10_000.0, frac=1.0):
    """x: (n, d). 앞쪽 frac 비율의 차원만 회전합니다. 쌍은 (i, i + r/2)입니다."""
    d = x.shape[-1]
    r = int(d * frac) // 2 * 2
    theta = base ** (-torch.arange(0, r, 2, dtype=torch.float32) / r)    # (r/2,)
    ang = pos[:, None].float() * theta[None, :]                           # (n, r/2)
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    xr, xp = x[..., :r], x[..., r:]
    x1, x2 = xr[..., : r // 2], xr[..., r // 2 :]
    rotated = xr * cos + torch.cat([-x2, x1], -1) * sin                  # rotate_half
    return torch.cat([rotated, xp], -1)

def rope_interleave(x, pos, base=10_000.0):
    """쌍이 (2i, 2i+1)인 원 논문 방식입니다."""
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    ang = pos[:, None].float() * theta[None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * ang.cos() - x2 * ang.sin(), x1 * ang.sin() + x2 * ang.cos()], -1)
    return out.flatten(-2)

# 4차원 예제: 위치 (0, 10)과 (3, 13)의 점수가 같습니다.
q = k = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
for m, n in [(0, 10), (3, 13)]:
    s = rope_interleave(q, torch.tensor([m]), base=100.0) @ rope_interleave(k, torch.tensor([n]), base=100.0).T
    print(m, n, round(s.item(), 3))   # -0.299, -0.299
```

`rope_halfsplit` 에 같은 예제를 넣으려면 벡터를 $(1, 1, 0, 0)$ 으로 바꿔야 합니다. 쌍 $(0, 2)$, $(1, 3)$ 의 첫 성분이 1이 되도록 차원 순서를 맞추기 위해서입니다.

## 정리

- RoPE는 쿼리와 키를 위치에 비례하는 각도로 회전합니다. 회전 행렬의 성질 $\mathbf{R}_m^\top\mathbf{R}_n = \mathbf{R}_{n-m}$ 때문에 점수가 상대 거리에만 의존합니다.
- 차원 쌍마다 각속도 $\theta_i = b^{-2i/d}$ 가 다릅니다. 빠른 쌍은 가까운 거리를, 느린 쌍은 먼 거리를 구별합니다.
- 거리가 멀수록 점수가 줄어드는 감쇠가 있습니다. 기저 $b$ 가 클수록 감쇠가 느리고 파장이 깁니다.
- 최근 모델은 부분 RoPE(Qwen3.5 25%, GLM 50%, Gemma 4 전역층 25%), 분리 RoPE(MLA), M-RoPE(멀티모달)로 RoPE를 변형합니다.
- 구현은 인터리브와 반 분할 두 방식이 있고, 가중치와 방식이 맞아야 합니다.

다음 장은 학습 길이보다 긴 문맥에서 RoPE를 고치는 방법을 다룹니다.
