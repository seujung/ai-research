---
title: 1. 스케일드 내적 어텐션
tags:
  - attention
  - flash-attention
  - kv-cache
---

# 1. 스케일드 내적 어텐션

이 장은 모든 어텐션 변형의 출발점인 식 하나를 다룹니다.
세 토큰짜리 예제로 점수, 소프트맥스, 가중합을 직접 계산하고, 인과 마스크가 결과를 어떻게 바꾸는지 확인합니다.
그다음 이 식이 긴 문맥에서 왜 비싼지 계산량과 메모리로 따져 봅니다.
마지막으로 같은 결과를 점수 행렬 없이 계산하는 온라인 소프트맥스와 FlashAttention, 그리고 생성 단계의 KV 캐시를 설명합니다.

!!! info "이 장의 위치"
    쿼리·키·값의 유래와 $\sqrt{d}$ 스케일의 분산 계산은 [신경망 기초 8장](../d2l/08-attention-transformer.md)에서 유도했습니다.
    이 장은 그 결과를 전제로, 실제 LLM에서 이 식이 어떻게 계산되는지에 집중합니다.

## 1. 식

길이 $n$ 인 입력 $\mathbf{X} \in \mathbb{R}^{n \times d_{\text{model}}}$ 을 세 행렬로 사상합니다.

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q,\quad
\mathbf{K} = \mathbf{X}\mathbf{W}_K,\quad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

| 기호 | 모양 | 역할 |
| --- | --- | --- |
| $\mathbf{Q}$ (쿼리) | $n \times d_k$ | "나는 어떤 정보를 찾는가" |
| $\mathbf{K}$ (키) | $n \times d_k$ | "나는 어떤 정보를 가졌는가" |
| $\mathbf{V}$ (값) | $n \times d_v$ | 실제로 전달하는 내용 |

<strong>스케일드 내적 어텐션(scaled dot-product attention)</strong>은 다음 식입니다.

$$
\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

$\mathbf{M}$ 은 마스크입니다. 볼 수 있는 위치는 0이고, 가릴 위치는 $-\infty$ 입니다.
소프트맥스는 행마다 계산합니다. 따라서 쿼리 $i$ 의 출력은 값 벡터의 가중 평균입니다.

$$
\mathbf{o}_i = \sum_{j} a_{ij}\,\mathbf{v}_j,\qquad
a_{ij} = \frac{\exp(s_{ij})}{\sum_{l}\exp(s_{il})},\qquad
s_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + M_{ij}
$$

$a_{ij} \ge 0$ 이고 $\sum_j a_{ij} = 1$ 입니다. 이 "합이 1"이라는 제약은 [8장](08-attention-sink-gating.md)에서 다시 문제가 됩니다.

??? note "수식 배경과 전개: 내적 유사도와 행별 소프트맥스 가중 평균"
    **기호와 배경**: 어텐션은 "현재 토큰(쿼리)이 과거 토큰(키)과 얼마나 관련 있는가"를 점수로 재고, 그 비율만큼 값(밸류)을 섞어 새 표현을 만드는 과정입니다.

    - $\mathbf{X} \in \mathbb{R}^{n \times d_{\text{model}}}$: 기호 $\in$ 은 "원소로 속한다"는 뜻이고, $\mathbb{R}^{n \times d_{\text{model}}}$ 은 실수로 채워진 세로 $n$ 줄(토큰 수), 가로 $d_{\text{model}}$ 칸(임베딩 차원)짜리 표(행렬) 전체의 집합을 뜻합니다.
    - $\top$ (전치, transpose): 행렬이나 벡터의 행과 열을 서로 뒤집는 연산입니다. 세로 벡터 $\mathbf{q}_i$ 에 $\top$ 을 붙인 $\mathbf{q}_i^\top$ 은 가로 벡터가 되며, $\mathbf{q}_i^\top \mathbf{k}_j$ 는 두 벡터의 같은 자리 성분끼리 곱해 더한 **내적(dot product)** 을 뜻합니다.
    - $\sum_j$ (합 기호): 인덱스 $j$ 를 $1$ 번부터 $n$ 번 토큰까지 차례로 대입해 모두 더하라는 뜻입니다.
    - $\exp(x)$ (지수함수): 자연상수 $e \approx 2.718$ 의 거듭제곱 $e^x$ 입니다. 음수를 넣어도 항상 $0$ 보다 큰 양수가 되며, 큰 값과 작은 값의 차이를 크게 벌립니다.

    **단계별 전개**:

    1. 행렬 곱 $\mathbf{Q}\mathbf{K}^\top$ 의 $(i, j)$ 번째 칸은 $i$ 번째 쿼리 벡터 $\mathbf{q}_i$ 와 $j$ 번째 키 벡터 $\mathbf{k}_j$ 의 내적입니다.

    $$
    (\mathbf{Q}\mathbf{K}^\top)_{ij} = \mathbf{q}_i^\top \mathbf{k}_j = \sum_{m=1}^{d_k} q_{im}\,k_{jm}
    $$

    2. 벡터 크기가 커질수록 내적이 커지는 것을 막기 위해 $\sqrt{d_k}$ 로 나누고, 가릴 위치에 $M_{ij} = -\infty$ 를 더해 점수 $s_{ij}$ 를 만듭니다. $\exp(-\infty) = 0$ 이므로 가려진 위치는 완전히 $0$ 이 됩니다.

    $$
    s_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + M_{ij}
    $$

    3. 각 행 $i$ 마다 지수함수 $\exp(s_{ij})$ 를 취한 뒤, 그 행의 지수함수 총합 $\sum_{l=1}^{n} \exp(s_{il})$ 로 나누어 확률 모양의 가중치 $a_{ij}$ 를 만듭니다. 양수를 양수의 합으로 나누었으므로 $a_{ij} \ge 0$ 이고 $\sum_{j=1}^n a_{ij} = 1$ 이 성립합니다.

    $$
    a_{ij} = \frac{\exp(s_{ij})}{\sum_{l=1}^{n}\exp(s_{il})}
    $$

    4. 마지막으로 각 값 벡터 $\mathbf{v}_j$ 에 가중치 $a_{ij}$ 를 곱해 모두 더하면 쿼리 $i$ 의 출력 $\mathbf{o}_i = \sum_{j=1}^n a_{ij}\mathbf{v}_j$ 가 되며, 이를 모든 행에 대해 한 번에 적은 행렬 곱이 $\mathbf{A}\mathbf{V}$ 입니다.

    **직관**: 어텐션 출력은 각 토큰이 모든 키와 얼마나 닮았는지를 양수 비율(합 $1$)로 환산해, 그 비율대로 값 벡터들을 부드럽게 섞은 가중 평균입니다.

    - **관련 기초 문서**: [선형대수](../../math/linear-algebra/index.md), [3. 직교성](../../math/linear-algebra/03-orthogonality.md), [6. 로그-미분 트릭과 소프트맥스 미분](../../math/matrix-calculus/06-log-derivative-softmax.md)

## 2. 작동 원리: 네 단계

어텐션 한 번은 다음 네 단계로 이루어집니다.

1. **사상**: 입력 토큰마다 쿼리, 키, 값 벡터를 만듭니다.
2. **점수**: 쿼리 $i$ 와 모든 키 $j$ 의 내적을 계산하고 $\sqrt{d_k}$ 로 나눕니다. 결과는 $n \times n$ 행렬 $\mathbf{S}$ 입니다.
3. **정규화**: 마스크를 더한 뒤 행마다 소프트맥스를 적용합니다. 결과 $\mathbf{A}$ 의 각 행은 확률 분포입니다.
4. **가중합**: $\mathbf{A}\mathbf{V}$ 로 값 벡터를 섞습니다.

<figure markdown>
![행렬 단위로 본 스케일드 내적 어텐션의 전체 흐름](images/a01-pipeline.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 행렬 단위로 본 스케일드 내적 어텐션의 전체 흐름</span>

입력에서 출력까지 행렬 모양을 따라간 그림입니다. 문맥이 길어지면 $n \times n$ 점수 행렬과 가중치 행렬이 가장 빨리 커집니다(6절).
</figcaption>
</figure>

<figure markdown>
![토큰 하나의 관점에서 본 스케일드 내적 어텐션의 흐름](images/a01-flow.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 토큰 하나의 관점에서 본 스케일드 내적 어텐션의 흐름</span>

쿼리 2 하나가 모든 키와 내적하고, 소프트맥스 가중치로 값을 섞는 과정입니다. 선 굵기는 가중치 크기입니다.
</figcaption>
</figure>

그림은 쿼리 하나만 그렸습니다. 실제로는 모든 쿼리가 이 과정을 동시에 거칩니다. 쿼리 $n$ 개의 점수를 한 번에 모으면 $n \times n$ 행렬 $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}$ 가 됩니다. 출력을 모으면 $\mathbf{O} = \mathbf{A}\mathbf{V}$ 가 됩니다. 3절에서 이 행렬 계산을 숫자로 확인합니다.

## 3. 세 토큰으로 직접 계산하기

$d_k = d_v = 2$ 로 두고, 사상이 끝난 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 를 바로 줍니다.

$$
\mathbf{Q} = \begin{pmatrix} 1 & 0 \\ 0 & 2 \\ 1 & 1 \end{pmatrix},\quad
\mathbf{K} = \begin{pmatrix} 2 & 0 \\ 0 & 2 \\ 1 & 1 \end{pmatrix},\quad
\mathbf{V} = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix}
$$

**1단계: 점수.** $\mathbf{Q}\mathbf{K}^\top$ 을 계산하고 $\sqrt{2} \approx 1.414$ 로 나눕니다.

$$
\mathbf{Q}\mathbf{K}^\top = \begin{pmatrix} 2 & 0 & 1 \\ 0 & 4 & 2 \\ 2 & 2 & 2 \end{pmatrix}
\;\Rightarrow\;
\mathbf{S} = \begin{pmatrix} 1.414 & 0 & 0.707 \\ 0 & 2.828 & 1.414 \\ 1.414 & 1.414 & 1.414 \end{pmatrix}
$$

**2단계: 소프트맥스.** 첫 행을 예로 계산합니다. 수치 안정성을 위해 행의 최댓값 1.414를 먼저 뺍니다. 최댓값을 빼도 분자와 분모에 같은 $e^{-1.414}$ 가 곱해지므로 결과는 같습니다.

$$
\exp(0,\,-1.414,\,-0.707) = (1,\,0.243,\,0.493),\quad
\text{합} = 1.736
\;\Rightarrow\;
\mathbf{a}_1 = (0.576,\,0.140,\,0.284)
$$

??? note "수식 배경과 전개: 소프트맥스에서 최댓값을 빼도 결과가 같은 이유"
    **기호와 배경**: 컴퓨터의 부동소수점(FP16 등)은 표현할 수 있는 수의 크기에 한계가 있습니다. 예를 들어 FP16에서는 $\exp(12) \approx 162{,}755$ 만 되어도 한계($65{,}504$)를 넘어 $\infty$(오버플로)로 터져 버립니다. 이를 막기 위해 행마다 가장 큰 점수 $m_i = \max_l s_{il}$ 를 미리 빼 줍니다.

    - $\exp(x) = e^x$: 지수함수는 지수의 뺄셈을 곱셈으로 바꿉니다($e^{a - b} = e^a \cdot e^{-b}$).
    - $\max_l s_{il}$: $i$ 번째 행에 있는 점수 $s_{i1}, \dots, s_{in}$ 가운데 가장 큰 값입니다.

    **단계별 전개**:

    1. 모든 점수 $s_{ij}$ 에서 같은 상수 $m_i$ 를 뺀 뒤 지수함수를 적용하면, 지수 법칙에 의해 공통 인자 $e^{-m_i}$ 가 앞으로 빠져나옵니다.

    $$
    \exp(s_{ij} - m_i) = e^{s_{ij} - m_i} = e^{-m_i}\,e^{s_{ij}}
    $$

    2. 분모의 합 $\sum_l$ 안에서도 모든 항에 똑같은 상수 $e^{-m_i}$ 가 곱해져 있으므로 합 기호 밖으로 묶어 낼 수 있습니다.

    $$
    \sum_{l=1}^{n} \exp(s_{il} - m_i) = \sum_{l=1}^{n} e^{-m_i}\,e^{s_{il}} = e^{-m_i} \sum_{l=1}^{n} e^{s_{il}}
    $$

    3. 이제 분자와 분모의 공통 양수 인자 $e^{-m_i}$ 를 위아래로 약분하면 원래 소프트맥스 식과 정확히 같아집니다. 한편 모든 지수 $s_{ij} - m_i$ 는 $0$ 이하가 되므로, $\exp(s_{ij} - m_i)$ 는 항상 $0$ 과 $1$ 사이에 놓여 오버플로가 절대 일어나지 않습니다.

    $$
    \frac{\exp(s_{ij} - m_i)}{\sum_{l=1}^{n} \exp(s_{il} - m_i)} = \frac{e^{-m_i}\,e^{s_{ij}}}{e^{-m_i}\sum_{l=1}^{n} e^{s_{il}}} = \frac{\exp(s_{ij})}{\sum_{l=1}^{n} \exp(s_{il})}
    $$

    **직관**: 분자와 분모에 같은 양수 $e^{-m_i}$ 를 곱해도 비율은 변하지 않으므로, 가장 큰 점수를 $0$ 으로 맞춰 계산하면 값은 100% 같으면서 숫자 폭발을 원천 차단할 수 있습니다.

    - **관련 기초 문서**: [1. 부동소수점 표현과 IEEE 754](../../math/numerical-analysis/01-floating-point.md), [2. 반올림 오차와 상쇄, 안정화 트릭](../../math/numerical-analysis/02-rounding-cancellation.md)

나머지 행도 같은 방법으로 계산합니다.

$$
\mathbf{A} = \begin{pmatrix} 0.576 & 0.140 & 0.284 \\ 0.045 & 0.768 & 0.187 \\ 0.333 & 0.333 & 0.333 \end{pmatrix}
$$

**3단계: 가중합.** 첫 행은 $0.576(1,0) + 0.140(0,1) + 0.284(1,1) = (0.860,\,0.424)$ 입니다.

$$
\mathbf{O} = \mathbf{A}\mathbf{V} = \begin{pmatrix} 0.860 & 0.424 \\ 0.232 & 0.955 \\ 0.667 & 0.667 \end{pmatrix}
$$

<figure markdown>
![세 토큰 예제의 행렬 계산](images/a01-mechanism.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 세 토큰 예제의 행렬 계산</span>

세 단계를 행렬로 한 번에 계산한 결과입니다. 행 $i$ 가 쿼리 $i$ 의 계산이고, 빨간 테두리가 쿼리 2의 행입니다.
</figcaption>
</figure>

쿼리 2는 $(0, 2)$ 방향을 찾습니다. 키 2가 같은 방향이므로 가중치 0.768을 받고, 출력은 $\mathbf{v}_2 = (0,1)$ 에 가깝습니다.
쿼리 3은 세 키와의 내적이 모두 2입니다. 세 값을 똑같이 평균합니다.

<figure markdown>
![쿼리와 키의 방향, 가중치, 출력의 위치](images/a01-geometry.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 4.</b> 쿼리와 키의 방향, 가중치, 출력의 위치</span>

쿼리와 방향이 같은 $\mathbf{k}_2$ 가 가장 높은 점수를 받습니다. 가중치의 합이 1이므로 출력은 값 벡터가 만드는 삼각형 안에 놓입니다.
</figcaption>
</figure>

## 4. 인과 마스크

언어 모델은 다음 토큰을 예측합니다. 따라서 토큰 $i$ 는 $j > i$ 인 토큰을 보면 안 됩니다.
<strong>인과 마스크(causal mask)</strong>는 대각선 위쪽을 $-\infty$ 로 채웁니다. $\exp(-\infty) = 0$ 이므로 가려진 위치의 가중치는 정확히 0입니다.

$$
\mathbf{M} = \begin{pmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{pmatrix}
$$

| 쿼리 | 마스크 없음 $\mathbf{a}_i$ | 인과 마스크 $\mathbf{a}_i$ | 인과 마스크 출력 $\mathbf{o}_i$ |
| --- | --- | --- | --- |
| 1 | (0.576, 0.140, 0.284) | (1, 0, 0) | (1, 0) |
| 2 | (0.045, 0.768, 0.187) | (0.056, 0.944, 0) | (0.056, 0.944) |
| 3 | (0.333, 0.333, 0.333) | (0.333, 0.333, 0.333) | (0.667, 0.667) |

쿼리 2는 키 3을 볼 수 없게 되었습니다. 남은 두 점수 $(0, 2.828)$ 의 소프트맥스는 $(0.056, 0.944)$ 입니다.

<figure markdown>
![세 토큰 예제의 점수와 어텐션 가중치](images/attn-basics-example.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 5.</b> 세 토큰 예제의 점수와 어텐션 가중치</span>

왼쪽부터 점수, 마스크 없는 가중치, 인과 마스크 가중치입니다. 쿼리 1은 자기 자신만 보므로 가중치 1을 받습니다.
</figcaption>
</figure>

마스크는 "어디를 볼 수 있는가"를 정합니다.
[4장](04-sliding-window.md)의 슬라이딩 창과 [6장](06-sparse-attention.md)의 희소 선택은 모두 이 $\mathbf{M}$ 을 다르게 만드는 방법입니다.

## 5. $\sqrt{d_k}$ 로 나누는 이유

$\mathbf{q}, \mathbf{k}$ 의 성분이 서로 독립이고 평균 0, 분산 1이면 다음이 성립합니다.

$$
\operatorname{Var}(\mathbf{q}^\top\mathbf{k}) = \sum_{l=1}^{d_k}\operatorname{Var}(q_l k_l) = d_k
$$

$d_k = 128$ 이면 점수의 표준편차가 약 11.3입니다. 점수 차이가 이만큼 크면 소프트맥스가 거의 원-핫이 되고, 가장 큰 항을 뺀 나머지 항의 기울기가 사라집니다.
$\sqrt{d_k}$ 로 나누면 분산이 1로 돌아옵니다.

??? note "수식 배경과 전개: 내적 분산이 $d_k$ 가 되는 이유와 소프트맥스 기울기 소실"
    **기호와 배경**: 왜 그냥 $\mathbf{q}^\top\mathbf{k}$ 를 쓰지 않고 굳이 $\sqrt{d_k}$ 로 나눌까요? 차원 $d_k$ 가 커질수록 내적 값의 흔들림(분산)이 커져서 소프트맥스가 한쪽 끝으로 쏠리는 현상을 막기 위해서입니다.

    - $\mathbb{E}[X]$ (기댓값): 확률변수 $X$ 가 평균적으로 어떤 값을 갖는지 나타냅니다.
    - $\operatorname{Var}(X)$ (분산): 값이 평균에서 얼마나 넓게 퍼져 있는지 재는 지표로, $\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$ 로 정의됩니다. 제곱근 $\sqrt{\operatorname{Var}(X)}$ 가 표준편차입니다.
    - **독립**: 두 변수 $A, B$ 가 서로 영향을 주지 않으면 $\mathbb{E}[AB] = \mathbb{E}[A]\mathbb{E}[B]$ 이고, 독립인 항들을 더할 때는 분산이 그대로 더해집니다.
    - $\frac{\partial a_i}{\partial s_j}$ (편미분): 점수 $s_j$ 가 아주 조금 변할 때 소프트맥스 출력 $a_i$ 가 얼마나 변하는지(기울기)를 나타냅니다.

    **단계별 전개**:

    1. 가정에 의해 각 성분 $q_l, k_l$ 은 평균이 $0$, 분산이 $1$ 이므로 $\mathbb{E}[q_l] = \mathbb{E}[k_l] = 0$ 이고 $\mathbb{E}[q_l^2] = \mathbb{E}[k_l^2] = 1$ 입니다. 서로 독립이므로 곱 $q_l k_l$ 한 항의 평균과 분산은 다음과 같습니다.

    $$
    \mathbb{E}[q_l k_l] = \mathbb{E}[q_l]\mathbb{E}[k_l] = 0,\qquad
    \operatorname{Var}(q_l k_l) = \mathbb{E}[(q_l k_l)^2] - 0^2 = \mathbb{E}[q_l^2]\mathbb{E}[k_l^2] = 1 \times 1 = 1
    $$

    2. 내적 $\mathbf{q}^\top \mathbf{k} = \sum_{l=1}^{d_k} q_l k_l$ 은 서로 독립인 항 $d_k$ 개를 더한 것이므로, 전체 분산은 각 항의 분산을 모두 더한 값이 됩니다.

    $$
    \operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = \sum_{l=1}^{d_k} \operatorname{Var}(q_l k_l) = \underbrace{1 + 1 + \cdots + 1}_{d_k\text{개}} = d_k
    $$

    3. 분산의 성질상 상수 $c$ 를 곱하면 분산은 $c^2$ 배가 됩니다($\operatorname{Var}(c X) = c^2 \operatorname{Var}(X)$). 따라서 $c = \frac{1}{\sqrt{d_k}}$ 를 곱해 주면 분산이 다시 $1$ 로 돌아옵니다.

    $$
    \operatorname{Var}\!\left(\frac{\mathbf{q}^\top \mathbf{k}}{\sqrt{d_k}}\right) = \left(\frac{1}{\sqrt{d_k}}\right)^2 \operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = \frac{1}{d_k} \cdot d_k = 1
    $$

    4. 반대로 나누지 않아 점수 차이가 크면, 가장 큰 점수의 가중치 $a_{\max} \approx 1$ 이 되고 나머지는 $a_j \approx 0$ 이 됩니다. 소프트맥스의 미분값 $\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)$ (여기서 $\delta_{ij}$ 는 $i=j$ 일 때 $1$, 다르면 $0$)는 $a_i \approx 1$ 이거나 $a_i \approx 0$ 이면 모두 $0$ 에 가까워져 학습 신호(기울기)가 사라집니다.

    **직관**: 차원 수만큼 성분들을 더하면 점수의 진폭이 $\sqrt{d_k}$ 배로 커지므로, 미리 $\sqrt{d_k}$ 로 나누어 소프트맥스가 한 토큰에만 100% 쏠리지 않게 조율하는 것입니다.

    - **관련 기초 문서**: [3. 기댓값](../../math/probability/03-expectation.md), [6. 로그-미분 트릭과 소프트맥스 미분](../../math/matrix-calculus/06-log-derivative-softmax.md)

실제 모델은 학습 중에 이 가정이 깨집니다. $\mathbf{q}$ 와 $\mathbf{k}$ 의 노름이 커지면 점수가 폭주합니다.
소프트 캡핑, QK-Norm 같은 대응은 [LLM 핵심 기법 3장](../llm-techniques/03-normalization.md)에서 다룹니다.

## 6. 계산량과 메모리

헤드 하나의 계산량은 다음과 같습니다. 곱셈-덧셈 한 번을 2 FLOPs로 셉니다.

| 단계 | 연산 | FLOPs |
| --- | --- | --- |
| 사상 | $\mathbf{X}\mathbf{W}_{Q,K,V,O}$ | $8n\,d_{\text{model}}\,d_k$ |
| 점수 | $\mathbf{Q}\mathbf{K}^\top$ | $2n^2 d_k$ |
| 가중합 | $\mathbf{A}\mathbf{V}$ | $2n^2 d_v$ |

사상은 $n$ 에 비례하고, 점수와 가중합은 $n^2$ 에 비례합니다.
문맥이 짧으면 사상과 FFN이 계산을 지배합니다. 문맥이 길어지면 $n^2$ 항이 지배합니다.

메모리는 더 빨리 문제가 됩니다. 점수 행렬을 그대로 저장하면 헤드 하나에 $n^2$ 개의 값이 필요합니다.

$$
n = 131{,}072,\ \text{FP16} \;\Rightarrow\; 131{,}072^2 \times 2\ \text{B} = 32\ \text{GiB}
$$

??? note "수식 배경과 전개: 행렬 곱 FLOPs 계산과 $O(n^2)$ 메모리 증가"
    **기호와 배경**: 딥러닝 연산 비용을 따질 때는 부동소수점 덧셈·곱셈을 합친 연산 횟수(**FLOPs**)와 중간 행렬을 저장하는 **메모리**를 함께 봅니다.

    - **FLOPs (Floating-Point Operations)**: 실수 연산 한 번(덧셈 1회 또는 곱셈 1회)을 1 FLOP으로 셉니다. 벡터 내적에서 "곱하고 더하기(FMA)" 한 쌍은 곱셈 1회 + 덧셈 1회이므로 $2$ FLOPs가 됩니다.
    - $O(n^2), O(n)$ (**점근 표기, Big-O**): 입력 길이 $n$ 이 매우 커질 때 계산량이나 메모리가 최고차항에 얼마나 비례해 커지는지 나타냅니다. 앞의 상수 배수($2$ 나 $d_k$)는 생략하고 $n$ 의 거듭제곱 꼴만 남깁니다.

    **단계별 전개**:

    1. 점수 행렬 $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top$ 에는 가로 $n$ 칸, 세로 $n$ 칸, 즉 총 $n^2$ 개의 원소가 있습니다. 원소 하나를 구하려면 길이 $d_k$ 인 두 벡터를 내적해야 하므로 곱셈 $d_k$ 번과 덧셈 $d_k - 1 \approx d_k$ 번, 즉 약 $2 d_k$ FLOPs가 듭니다.

    $$
    \text{점수 FLOPs} \approx n^2 \times (2 d_k) = 2 n^2 d_k
    $$

    2. 가중합 $\mathbf{A}\mathbf{V}$ 역시 출력 행렬의 크기가 $n \times d_v$ (총 $n d_v$ 개 원소)이고, 각 원소는 길이 $n$ 인 행과 열의 내적이므로 원소당 $2n$ FLOPs가 들어 총 $2 n^2 d_v$ FLOPs가 됩니다.

    3. 반면 사상($\mathbf{X}\mathbf{W}_Q$ 등)은 $(n \times d_{\text{model}}) \times (d_{\text{model}} \times d_k)$ 곱이므로 $2 n d_{\text{model}} d_k$ 로 $n$ 에 1차 비례($O(n)$)하고, $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ 네 행렬을 합치면 $4 \times 2 n d_{\text{model}} d_k = 8 n d_{\text{model}} d_k$ 입니다.

    4. 메모리에서는 $n \times n$ 점수 행렬 원소 하나를 FP16(2바이트)으로 저장하므로, $n = 131{,}072 = 2^{17}$ 일 때 바이트 수는 다음과 같습니다($1\ \text{GiB} = 2^{30}\ \text{B}$).

    $$
    (2^{17})^2 \times 2\ \text{B} = 2^{34} \times 2^1\ \text{B} = 2^{35}\ \text{B} = 2^5 \times 2^{30}\ \text{B} = 32\ \text{GiB}
    $$

    **직관**: 시퀀스 길이 $n$ 이 $2$ 배가 되면 사상 비용은 $2$ 배만 늘지만, 모든 토큰 쌍을 비교하는 점수 행렬의 연산과 메모리는 $4$ 배($O(n^2)$)로 뜁니다.

    - **관련 기초 문서**: [선형대수](../../math/linear-algebra/index.md), [1. 부동소수점 표현과 IEEE 754](../../math/numerical-analysis/01-floating-point.md)

<figure markdown>
![시퀀스 길이에 따른 점수 행렬과 Q·K·V의 메모리](images/attn-basics-memory.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 6.</b> 시퀀스 길이에 따른 점수 행렬과 Q·K·V의 메모리</span>

점수 행렬의 메모리는 $n^2$ 으로 커집니다. 128K 토큰에서는 헤드 하나만으로 32GiB가 필요합니다.
</figcaption>
</figure>

이 문제에 대한 답은 두 갈래입니다.

1. **같은 결과를 더 적은 메모리로 계산합니다.** 점수 행렬을 저장하지 않는 FlashAttention이 이 방법입니다. 7~8절에서 다룹니다.
2. **식 자체를 바꿔서 볼 토큰 수나 저장할 값의 크기를 줄입니다.** 이 교재의 3~7장이 이 방법입니다.

## 7. 온라인 소프트맥스

소프트맥스는 행 전체의 최댓값과 합이 필요해 보입니다. 하지만 키를 조각으로 나눠 읽으면서 세 값만 갱신해도 결과가 같습니다.

| 값 | 뜻 |
| --- | --- |
| $m$ | 지금까지 본 점수의 최댓값 |
| $\ell$ | 지금까지의 $\sum \exp(s_j - m)$ |
| $\mathbf{u}$ | 지금까지의 $\sum \exp(s_j - m)\,\mathbf{v}_j$ (정규화하지 않은 출력) |

새 조각 $B$ 를 읽으면 최댓값이 바뀔 수 있습니다. 이전 합은 옛 최댓값 기준이므로, 보정 계수 $e^{m - m'}$ 을 곱해 새 기준으로 바꿉니다.

$$
m' = \max\!\left(m,\ \max_{j \in B} s_j\right),\quad
\ell' = \ell\,e^{m - m'} + \sum_{j \in B} e^{s_j - m'},\quad
\mathbf{u}' = \mathbf{u}\,e^{m - m'} + \sum_{j \in B} e^{s_j - m'}\mathbf{v}_j
$$

마지막 조각까지 읽은 뒤 $\mathbf{o} = \mathbf{u} / \ell$ 로 나눕니다.

??? note "수식 배경과 전개: 온라인 소프트맥스 보정 계수 $e^{m - m'}$ 의 유도"
    **기호와 배경**: 보통 소프트맥스를 구하려면 모든 키의 점수를 다 보고 최댓값 $m$ 을 찾은 뒤에야 분모의 합 $\ell$ 을 더할 수 있을 것 같습니다. 하지만 온라인 소프트맥스는 이전까지의 누적 값에 **보정 계수** $e^{m - m'}$ 만 곱해 주면, 처음부터 새 최댓값 $m'$ 으로 계산한 것과 정확히 일치함을 이용합니다.

    - $\max\!\left(m, \max_{j \in B} s_j\right)$: 지금까지의 최댓값 $m$ 과 새 조각 $B$ 안의 점수들 중 최댓값을 비교해 더 큰 값을 새 최댓값 $m'$ 으로 삼습니다.
    - $\sum_{j \in B}$: 전체 토큰이 아니라 현재 조각 $B$ 에 속한 토큰 인덱스 $j$ 에 대해서만 더한다는 뜻입니다.
    - $A \cup B$: 지금까지 본 집합 $A$ 와 새 조각 $B$ 를 합친 전체 집합(합집합)입니다.

    **단계별 전개**:

    1. 직전까지 본 키 집합 $A$ 에 대해 옛 최댓값 $m = \max_{j \in A} s_j$ 기준으로 분모 누적합 $\ell$ 과 분자 누적합 $\mathbf{u}$ 가 다음과 같이 저장되어 있다고 합시다.

    $$
    \ell = \sum_{j \in A} e^{s_j - m},\qquad
    \mathbf{u} = \sum_{j \in A} e^{s_j - m}\,\mathbf{v}_j
    $$

    2. 새 조각 $B$ 를 읽어 새 최댓값 $m' = \max(m, \max_{j \in B} s_j)$ 가 정해지면, 옛 기준 $m$ 으로 계산해 둔 $\ell$ 에 보정 계수 $e^{m - m'}$ 을 곱합니다. 지수 법칙으로 $m$ 이 상쇄되어 모든 항의 기준이 $m'$ 으로 바뀝니다.

    $$
    \ell\,e^{m - m'} = \left(\sum_{j \in A} e^{s_j - m}\right) e^{m - m'} = \sum_{j \in A} e^{(s_j - m) + (m - m')} = \sum_{j \in A} e^{s_j - m'}
    $$

    3. 여기에 새 조각 $B$ 를 새 기준 $m'$ 으로 계산해 더하면, 처음부터 합집합 $A \cup B$ 전체를 $m'$ 기준으로 한꺼번에 계산한 결과와 완전히 같아집니다.

    $$
    \ell' = \ell\,e^{m - m'} + \sum_{j \in B} e^{s_j - m'} = \sum_{j \in A \cup B} e^{s_j - m'}
    $$

    4. 분자 $\mathbf{u}$ 도 선형결합이므로 똑같은 보정 계수 $e^{m - m'}$ 을 곱해 $\mathbf{u}' = \sum_{j \in A \cup B} e^{s_j - m'}\mathbf{v}_j$ 를 유지할 수 있습니다. 모든 조각을 다 읽은 뒤 마지막에 $\mathbf{u}/\ell$ 을 계산하면 위아래의 $e^{-m_{\text{final}}}$ 이 약분되어 정확한 어텐션 출력 $\mathbf{o}$ 가 나옵니다.

    $$
    \frac{\mathbf{u}_{\text{final}}}{\ell_{\text{final}}} = \frac{\sum_{j=1}^n e^{s_j - m_{\text{final}}}\mathbf{v}_j}{\sum_{j=1}^n e^{s_j - m_{\text{final}}}} = \sum_{j=1}^n \frac{e^{s_j}}{\sum_{l=1}^n e^{s_l}}\,\mathbf{v}_j = \mathbf{o}
    $$

    **직관**: 최댓값이 $m$ 에서 $m'$ 으로 올라가면 과거의 모든 누적 값들을 $e^{m - m'}$ 배만큼 똑같이 줄여 주기만 하면 되므로, $n \times n$ 점수 행렬을 메모리에 들고 있을 필요가 전혀 없습니다.

    - **관련 기초 문서**: [1. 부동소수점 표현과 IEEE 754](../../math/numerical-analysis/01-floating-point.md), [2. 반올림 오차와 상쇄, 안정화 트릭](../../math/numerical-analysis/02-rounding-cancellation.md)

**예제 1: 3절의 쿼리 1.** 키 두 조각 $\{1, 2\}$, $\{3\}$ 으로 나눠 계산합니다. 점수는 $(1.414,\ 0,\ 0.707)$ 입니다.

| 단계 | $m$ | $\ell$ | $\mathbf{u}$ |
| --- | --- | --- | --- |
| 조각 1 ($s = 1.414, 0$) | 1.414 | $1 + e^{-1.414} = 1.243$ | $1\cdot(1,0) + 0.243\cdot(0,1) = (1,\ 0.243)$ |
| 조각 2 ($s = 0.707$) | 1.414 (그대로) | $1.243 + e^{-0.707} = 1.736$ | $(1, 0.243) + 0.493\cdot(1,1) = (1.493,\ 0.736)$ |
| 정규화 | | | $(1.493, 0.736)/1.736 = (0.860,\ 0.424)$ |

결과는 3절의 $\mathbf{o}_1 = (0.860, 0.424)$ 와 같습니다.

**예제 2: 최댓값이 바뀌는 경우.** 점수 8개 $(0.5, 1.8, -0.3, 2.6, 0.9, 1.1, 3.0, -1.0)$ 을 2개씩 읽습니다.

| 블록 | 읽은 점수 | $m$ | 보정 계수 $e^{m - m'}$ | $\ell$ |
| --- | --- | --- | --- | --- |
| 1 | 0.5, 1.8 | 1.8 | (처음) | $e^{-1.3} + 1 = 1.273$ |
| 2 | −0.3, 2.6 | 2.6 | $e^{-0.8} = 0.449$ | $1.273 \times 0.449 + e^{-2.9} + 1 = 1.627$ |
| 3 | 0.9, 1.1 | 2.6 | 1 | $1.627 + e^{-1.7} + e^{-1.5} = 2.033$ |
| 4 | 3.0, −1.0 | 3.0 | $e^{-0.4} = 0.670$ | $2.033 \times 0.670 + 1 + e^{-4} = 2.381$ |

한 번에 계산한 $\sum_j e^{s_j - 3.0}$ 도 2.381입니다.

<figure markdown>
![온라인 소프트맥스의 블록별 갱신](images/a01-online-softmax.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 7.</b> 온라인 소프트맥스의 블록별 갱신</span>

블록을 읽을 때마다 최댓값 $m$ 을 갱신합니다. 최댓값이 바뀌는 블록 2와 4에서만 이전 합 $\ell$ 에 보정 계수를 곱합니다.
</figcaption>
</figure>

## 8. FlashAttention: 타일 단위로 계산하기

GPU 메모리는 두 층으로 나뉩니다. 용량이 큰 **HBM**(수십 GB)은 느리고, 연산기 옆의 **SRAM**(수백 KB)은 빠릅니다.
표준 구현은 점수 행렬 $\mathbf{S}$ 와 $\mathbf{A}$ 를 HBM에 쓰고 다시 읽습니다. 어텐션은 연산보다 이 읽기·쓰기에 시간을 씁니다.

**FlashAttention**은 7절의 온라인 소프트맥스를 타일 단위로 실행합니다.

1. $\mathbf{Q}$ 를 $B_r$ 행씩, $\mathbf{K}, \mathbf{V}$ 를 $B_c$ 행씩 블록으로 나눕니다.
2. 쿼리 블록 $\mathbf{Q}_i$ 하나를 SRAM에 올리고, 행별 $m, \ell, \mathbf{u}$ 를 초기화합니다.
3. 키·값 블록 $\mathbf{K}_j, \mathbf{V}_j$ 를 차례로 SRAM에 올립니다. 타일 점수 $\mathbf{S}_{ij} = \mathbf{Q}_i\mathbf{K}_j^\top/\sqrt{d_k}$ 를 SRAM 안에서 계산하고, $m, \ell, \mathbf{u}$ 를 갱신합니다.
4. 인과 마스크가 있으면 $j > i$ 인 타일은 건너뜁니다. 대각선 타일 안에서만 원소별 마스크를 적용합니다.
5. 모든 키 블록을 읽은 뒤 $\mathbf{O}_i = \mathbf{u}/\ell$ 을 HBM에 한 번 씁니다.

<figure markdown>
![FlashAttention의 타일 순회와 메모리 계층](images/a01-flash-tiling.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 8.</b> FlashAttention의 타일 순회와 메모리 계층</span>

타일 단위로 SRAM에서 계산하고, 인과 마스크로 가린 타일은 건너뜁니다. $n \times n$ 점수 행렬은 HBM에 한 번도 쓰지 않습니다.
</figcaption>
</figure>

결과는 표준 구현과 수치적으로 같습니다. 근사가 아닙니다.
메모리는 $O(n^2)$ 에서 $O(n)$ 으로 줄지만, FLOPs는 여전히 $O(n^2)$ 입니다.
역전파에서는 $\mathbf{A}$ 를 저장하는 대신, 저장해 둔 행별 $m, \ell$ 로 타일 점수를 다시 계산합니다. 연산이 조금 늘지만 HBM 접근이 줄어 전체 시간은 짧아집니다.

FLOPs까지 줄이려면 식을 바꿔야 합니다. 이것이 3~7장의 주제입니다.

```python
import torch

def online_attention(q, K, V, block=2):
    """q: (d,), K: (n, d), V: (n, dv). 점수 행렬을 만들지 않고 조각 단위로 계산합니다."""
    m, l = torch.tensor(float("-inf")), torch.tensor(0.0)
    u = torch.zeros(V.shape[1])
    for s in range(0, K.shape[0], block):
        scores = K[s:s + block] @ q / q.shape[0] ** 0.5
        m_new = torch.maximum(m, scores.max())
        scale = torch.exp(m - m_new)          # 옛 최댓값 기준의 합을 새 기준으로 바꿉니다
        p = torch.exp(scores - m_new)
        l = l * scale + p.sum()
        u = u * scale + p @ V[s:s + block]
        m = m_new
    return u / l

Q = torch.tensor([[1., 0.], [0., 2.], [1., 1.]])
K = torch.tensor([[2., 0.], [0., 2.], [1., 1.]])
V = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
print(online_attention(Q[0], K, V))                                   # tensor([0.8600, 0.4240])
print(torch.softmax(Q[0] @ K.T / 2 ** 0.5, -1) @ V)                   # 같은 값
```

PyTorch의 `torch.nn.functional.scaled_dot_product_attention` 은 조건이 맞으면 FlashAttention 커널을 자동으로 고릅니다.

## 9. 생성 단계와 KV 캐시

학습과 프롬프트 처리(**프리필**, prefill)는 $n$ 개 토큰을 한꺼번에 계산합니다.
생성(**디코드**, decode)은 토큰을 하나씩 만듭니다. $t$ 번째 단계에서 새로 생기는 쿼리는 $\mathbf{q}_t$ 하나뿐입니다.
그런데 $\mathbf{q}_t$ 는 이전의 모든 키와 값이 필요합니다.

$$
\mathbf{o}_t = \operatorname{softmax}\!\left(\frac{\mathbf{q}_t^\top [\mathbf{k}_1, \ldots, \mathbf{k}_t]}{\sqrt{d_k}}\right)[\mathbf{v}_1, \ldots, \mathbf{v}_t]^\top
$$

이전 토큰의 키와 값은 바뀌지 않습니다. 인과 마스크 때문에 뒤에 온 토큰이 앞 토큰의 표현에 영향을 주지 않기 때문입니다.
따라서 한 번 계산한 $\mathbf{k}_j, \mathbf{v}_j$ 를 저장해 두고 다시 씁니다. 이 저장소가 **KV 캐시**입니다.

KV 캐시는 계산을 줄이지만 메모리를 씁니다. 생성 단계는 행렬-벡터 곱이므로 연산보다 메모리 읽기가 병목입니다.
매 단계 KV 캐시 전체를 HBM에서 읽어야 하므로, **KV 캐시의 크기가 생성 속도와 동시 처리량을 정합니다.**
KV 캐시의 크기 계산과 동작은 [3장](03-mqa-gqa.md)에서 자세히 다룹니다. 3장 이후의 변형은 대부분 이 크기를 줄이는 방법입니다.

| 변형 | 줄이는 대상 | 다루는 장 |
| --- | --- | --- |
| MQA, GQA, 층 간 KV 공유, K=V | 저장하는 KV 헤드 수, 층 수, 텐서 수 | [3장](03-mqa-gqa.md) |
| 슬라이딩 창 | 저장하는 토큰 수 | [4장](04-sliding-window.md) |
| MLA | 토큰당 KV의 차원 | [5장](05-mla.md) |
| DSA, IndexShare, CSA·HCA | 읽는 토큰 수, 시퀀스 길이 | [6장](06-sparse-attention.md) |
| 선형 어텐션 (Gated DeltaNet) | KV 캐시 자체를 고정 크기 상태로 대체 | [7장](07-linear-attention.md) |

## 정리

- 어텐션은 $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k} + \mathbf{M})\mathbf{V}$ 이고, 출력은 값 벡터의 가중 평균입니다.
- 마스크 $\mathbf{M}$ 은 볼 수 있는 위치를 정합니다. 인과 마스크는 대각선 위쪽을 가립니다.
- 점수 계산은 $O(n^2)$ 입니다. 온라인 소프트맥스는 최댓값 $m$ 과 합 $\ell$ 을 조각마다 보정하며 갱신해서, 점수 행렬 없이 같은 결과를 냅니다.
- FlashAttention은 이 갱신을 SRAM 안에서 타일 단위로 실행해 메모리를 $O(n)$ 으로 줄입니다. FLOPs는 줄지 않습니다.
- 생성 단계는 KV 캐시를 읽는 속도에 묶입니다.

## 참고 자료

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867), 2018.
- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), 2022.
- Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), 2023.
