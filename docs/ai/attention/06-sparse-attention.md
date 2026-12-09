---
title: "6. 희소 어텐션: DSA, IndexShare, 압축 어텐션"
tags:
  - attention
  - sparse-attention
  - long-context
---

# 6. 희소 어텐션: DSA, IndexShare, 압축 어텐션

[5장](05-mla.md)의 MLA는 토큰 하나를 저장하는 크기를 줄였습니다. 하지만 쿼리는 여전히 앞의 모든 토큰을 봅니다.
128K 문맥이면 새 토큰 하나가 13만 개 잠재 벡터를 모두 읽고 계산합니다. 어텐션은 여전히 $O(n^2)$ 입니다.
이 장은 **읽는 토큰 수**를 줄이는 방법을 다룹니다.

| 방법 | 모델 | 줄이는 대상 |
| --- | --- | --- |
| DSA (DeepSeek Sparse Attention) | DeepSeek-V3.2, GLM-5 | 쿼리마다 상위 $k$ 개 토큰만 봄 |
| IndexShare | GLM-5.2 | 토큰을 고르는 계산을 여러 층이 공유 |
| CSA·HCA (압축 어텐션) | DeepSeek-V4 | 여러 토큰을 KV 항목 하나로 묶음 |

[4장](04-sliding-window.md)의 슬라이딩 창도 읽는 토큰 수를 줄이지만, 어떤 토큰을 볼지가 위치로 미리 정해집니다.
이 장의 방법은 **내용에 따라** 볼 토큰을 고릅니다.

## 1. DSA의 구조

DSA는 두 부분으로 이루어집니다.

1. **라이트닝 인덱서(lightning indexer)**: 작고 빠른 별도 어텐션입니다. 쿼리 토큰과 이전 모든 토큰 사이의 관련도 점수를 계산합니다.
2. **토큰 선택**: 관련도가 높은 상위 $k$ 개 토큰만 골라, 그 토큰의 KV로 본 어텐션을 계산합니다.

<figure markdown>
![행렬 단위로 본 DSA의 전체 흐름](images/a06-pipeline.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 행렬 단위로 본 DSA의 전체 흐름</span>

인덱서가 행마다 상위 $k$ 토큰을 고르고, 본 어텐션은 그 칸만 계산합니다. 본 어텐션은 $O(nk)$ 이지만 인덱서 점수는 여전히 $n \times n$ 입니다.
</figcaption>
</figure>

<figure markdown>
![DSA에서 쿼리 하나가 거치는 흐름](images/a06-flow.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> DSA에서 쿼리 하나가 거치는 흐름</span>

인덱서 점수 상위 2개인 토큰 1과 4만 본 어텐션으로 갑니다. 토큰 2와 3의 KV는 읽지 않습니다.
</figcaption>
</figure>

### 인덱서 수식

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^{I}\cdot\operatorname{ReLU}\!\left(\mathbf{q}_{t,j}^{I}\cdot\mathbf{k}_{s}^{I}\right),\qquad
\mathcal{S}_t = \{\, s \mid I_{t,s} \in \operatorname{Top\text{-}k}(I_{t,:}) \,\}
$$

| 기호 | 뜻 | DeepSeek-V3.2 | GLM-5 |
| --- | --- | --- | --- |
| $H^I$ | 인덱서 헤드 수 (`index_n_heads`) | 64 | 32 |
| $\mathbf{q}_{t,j}^I$ | 인덱서 쿼리 (헤드별) | 128차원 | 128차원 |
| $\mathbf{k}_s^I$ | 인덱서 키 (모든 헤드가 공유) | 128차원 | 128차원 |
| $w_{t,j}^I$ | 쿼리 토큰이 정하는 헤드별 가중치 | | |
| $k$ | 고르는 토큰 수 (`index_topk`) | 2,048 | 2,048 |

본 어텐션과 다른 점이 세 가지 있습니다.

- **소프트맥스가 없습니다.** 점수의 순위만 필요하므로 정규화하지 않습니다. 대신 ReLU로 음수를 0으로 자릅니다.
- **헤드 가중치 $w$ 가 쿼리마다 다릅니다.** 어떤 인덱서 헤드의 의견을 얼마나 믿을지 쿼리 토큰이 정합니다.
- **정밀도가 낮습니다.** DeepSeek-V3.2는 인덱서를 FP8로 계산합니다.

인덱서 키 $\mathbf{k}_s^I$ 는 키 헤드가 하나이므로, MQA처럼 토큰당 128개 값만 캐시에 더 저장합니다.

??? note "수식 배경과 전개: 라이트닝 인덱서의 ReLU 가중합과 Top-k 집합 선택"

    **기호와 배경**: 본 어텐션을 계산하기 전에 "어느 과거 토큰이 중요한지" 빠르게 훑어 순위를 매기는 식입니다. 전체 합으로 나누는 나눗셈이 없는 가벼운 점수 계산과 상위 $k$ 개 선택을 두 줄로 적었습니다.

    - $\sum_{j=1}^{H^I}$: 인덱스 $j$ 를 $1$ 부터 인덱서 헤드 총 개수 $H^I$ 까지 바꾸며 모든 항을 더하라는 합의 기호입니다.
    - $\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$: 두 벡터의 내적(dot product, $\sum_{r=1}^{128} q_{t,j,r}^I k_{s,r}^I$)으로, 쿼리 $t$ 와 과거 토큰 $s$ 가 같은 방향을 가리킬수록 큰 양수가 됩니다.
    - $\operatorname{ReLU}(x) = \max(0, x)$: 입력 $x$ 가 $0$ 보다 크면 그대로 두고, 음수이면 $0$ 으로 잘라 내는 함수입니다.
    - $w_{t,j}^I$: 현재 쿼리 $t$ 가 $j$ 번째 인덱서 헤드의 점수를 얼마나 신뢰하는지 결정하는 스칼라 가중치입니다.
    - $\mathcal{S}_t = \{\, s \mid \text{조건} \,\}$: 중괄호 `{ }` 와 세로선 `|` 를 쓰는 집합 조건제시법으로, "세로선 오른쪽의 조건을 만족하는 토큰 번호 $s$ 들만 모은 집합"이라는 뜻입니다.
    - $I_{t,:}$: 점수 행렬 $I$ 의 $t$ 번째 행 전체, 즉 과거 모든 토큰 $s = 1, 2, \dots, t$ 에 대한 인덱스 점수 목록입니다(콜론 `:` 은 전체 범위를 뜻합니다).
    - $\operatorname{Top\text{-}k}$: 목록에서 가장 큰 값 $k$ 개를 뽑아내는 연산입니다.

    **단계별 전개**:

    1단계로 헤드 $j$ 마다 내적 점수 $z_{t,s,j} = \mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$ 를 구하고, ReLU 함수를 통과시켜 음수 점수를 제거합니다.

    $$
    \operatorname{ReLU}(z_{t,s,j}) = \begin{cases} z_{t,s,j} & z_{t,s,j} > 0 \\ 0 & z_{t,s,j} \le 0 \end{cases}
    $$

    2단계로 여기에 쿼리별 헤드 가중치 $w_{t,j}^I$ 를 곱해 $H^I$ 개 헤드를 모두 더합니다($H^I = 2$ 인 2절 예제의 $I_{t,s} = 0.7a + 0.3b$ 가 바로 이 식입니다). Softmax를 쓰지 않으므로 모든 토큰에 대해 지수함수 $\exp(\cdot)$ 를 구해 분모를 합산할 필요가 없고, 따라서 FP8 같은 낮은 정밀도에서도 지수 폭발 없이 빠르게 계산됩니다.

    3단계로 얻은 점수 목록 $I_{t,:} = (I_{t,1}, I_{t,2}, \dots, I_{t,t})$ 를 크기순으로 정렬했을 때 상위 $k$ 등 안에 들어가는 토큰 번호 $s$ 들만 모아 집합 $\mathcal{S}_t$ 를 만듭니다. 만약 문맥 길이 $t \le k$ 이면 모든 과거 토큰이 선택됩니다.

    직관적으로 인덱서는 여러 명의 심사위원(헤드)이 양수 찬성표만 던지게 한 뒤 가중치를 매겨 총점 상위 $k$ 명만 본선(본 어텐션)에 올리는 빠른 예선전입니다.

    - **관련 기초 문서**: [1. 스케일드 내적 어텐션](01-scaled-dot-product.md), [3. 직교성](../../math/linear-algebra/03-orthogonality.md), [7. 딥러닝과 LLM 양자화의 수치해석](../../math/numerical-analysis/07-quantization-numerical-ai.md)

## 2. 손으로 따라가는 예제

인덱서 헤드 2개, 이전 토큰 4개, 고를 개수 $k = 2$ 로 둡니다.

- 헤드 가중치 $w = (0.7,\ 0.3)$
- 인덱서 쿼리 $\mathbf{q}_1 = (1, 0)$, $\mathbf{q}_2 = (0, 1)$
- 인덱서 키 $\mathbf{k}_1 = (2, -1)$, $\mathbf{k}_2 = (-1, 3)$, $\mathbf{k}_3 = (0.5, 0.5)$, $\mathbf{k}_4 = (1, 1)$

**1단계: 헤드별 ReLU 점수.**

| 토큰 $s$ | $\mathbf{q}_1\cdot\mathbf{k}_s$ | ReLU | $\mathbf{q}_2\cdot\mathbf{k}_s$ | ReLU |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2 | −1 | 0 |
| 2 | −1 | 0 | 3 | 3 |
| 3 | 0.5 | 0.5 | 0.5 | 0.5 |
| 4 | 1 | 1 | 1 | 1 |

**2단계: 헤드 가중합.** $I_{t,s} = 0.7a + 0.3b$ 입니다.

$$
I_{t,1} = 1.40,\quad I_{t,2} = 0.90,\quad I_{t,3} = 0.50,\quad I_{t,4} = 1.00
$$

**3단계: 선택.** 상위 2개는 토큰 1(1.40)과 토큰 4(1.00)입니다. 본 어텐션은 이 두 토큰의 KV만 읽습니다.

<figure markdown>
![인덱서 예제의 헤드별 기여와 선택 결과](images/a06-indexer-toy.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 인덱서 예제의 헤드별 기여와 선택 결과</span>

토큰 2는 헤드 2의 점수가 높지만, 헤드 가중치가 0.3이라 0.90에 그쳐 선택되지 않습니다.
</figcaption>
</figure>

ReLU가 하는 일도 보입니다. 토큰 1에 대한 헤드 2의 내적은 −1이지만 0으로 잘립니다. 한 헤드가 강하게 반대해도 다른 헤드의 찬성을 깎지 않습니다.

```python
import torch

def indexer_scores(q_idx, w, k_idx):
    """q_idx: (H_I, d_I), w: (H_I,), k_idx: (n, d_I) -> (n,)"""
    return (w[:, None] * torch.relu(q_idx @ k_idx.T)).sum(0)

def sparse_attention(q, K, V, scores, k):
    """본 어텐션: 인덱스 점수 상위 k개 토큰만 봅니다. q: (d,), K·V: (n, d)"""
    top = scores.topk(min(k, len(scores))).indices
    s = K[top] @ q / q.shape[0] ** 0.5
    return torch.softmax(s, -1) @ V[top], top

w = torch.tensor([0.7, 0.3])
q_idx = torch.eye(2)
k_idx = torch.tensor([[2., -1.], [-1., 3.], [0.5, 0.5], [1., 1.]])
I = indexer_scores(q_idx, w, k_idx)
print(I)                                  # tensor([1.4000, 0.9000, 0.5000, 1.0000])
print(I.topk(2).indices.sort().values)    # tensor([0, 3]) -> 토큰 1과 4
```

## 3. 선택한 토큰으로 본 어텐션 계산하기

본 어텐션은 [5장](05-mla.md)의 흡수한 MLA(MQA 모드)입니다. 모든 쿼리 헤드가 같은 잠재 벡터를 공유하므로, **선택도 쿼리 토큰 하나에 한 번만** 하면 됩니다.
헤드마다 다른 토큰을 고르면 헤드마다 다른 메모리 위치를 읽어야 합니다. MQA 모드에서는 고른 2,048개 잠재 벡터를 한 번 읽어 모든 헤드가 씁니다.

$$
\mathbf{u}_t = \operatorname{Attn}\!\left(\mathbf{h}_t,\ \{\mathbf{c}_s^{KV} \mid s \in \mathcal{S}_t\}\right)
$$

문맥이 $k$ 보다 짧으면 모든 토큰이 선택되므로 밀집 어텐션과 같습니다. 문맥이 $k$ 를 넘을 때부터 희소해집니다.

<figure markdown>
![MLA, DSA, CSA의 어텐션 범위](images/attn-deepseek-sparse.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 4.</b> MLA, DSA, CSA의 어텐션 범위</span>

DSA의 선택은 슬라이딩 창과 달리 대각선 근처에 묶이지 않습니다. 선택 위치는 설명을 위해 만든 값입니다.
</figcaption>
</figure>

## 4. 학습 절차: 인덱서를 어떻게 가르치나

인덱서는 처음에 무엇을 골라야 할지 모릅니다. 무작위로 고르면 본 어텐션이 중요한 토큰을 놓칩니다.
DeepSeek-V3.2는 밀집 어텐션으로 학습한 모델에서 출발해 두 단계로 학습했습니다.

**1단계: 밀집 워밍업.** 본 어텐션은 밀집으로 두고, 인덱서 외의 모든 매개변수를 고정합니다.
본 어텐션의 분포를 헤드 방향으로 더한 뒤 정규화해 목표 분포 $p_{t,:}$ 로 삼습니다. 인덱서의 분포가 이 목표를 따라가도록 KL 발산을 줄입니다.

$$
\mathcal{L}^{I} = \sum_t D_{\mathrm{KL}}\!\left(p_{t,:}\ \big\|\ \operatorname{Softmax}(I_{t,:})\right),\qquad
p_{t,s} \propto \sum_{h} a_{t,s}^{(h)}
$$

**2단계: 희소 학습.** top-$k$ 선택을 켜고 모델 전체를 학습합니다.
인덱서는 선택된 토큰 집합 $\mathcal{S}_t$ 위에서만 KL 손실을 계속 받습니다. 인덱서 입력은 주 계산 그래프에서 분리(detach)해서, 인덱서 손실이 본 모델로 흐르지 않게 합니다.

??? note "수식 배경과 전개: KL 발산 손실 $\mathcal{L}^I$ 와 기울기 분리(detach)의 의미"

    **기호와 배경**: $\operatorname{Top\text{-}k}$ 연산은 계단처럼 불연속이라 미분이 끊어집니다. 그래서 인덱서 점수가 본 어텐션이 실제로 중요하게 보는 토큰 분포를 닮도록 확률 분포 사이의 차이를 재는 KL 발산을 손실 함수로 삼아 학습합니다.

    - $\mathcal{L}^I$: 인덱서를 학습시킬 때 줄여 나가는 손실(loss) 값입니다.
    - $\sum_t$: 문장 안의 모든 토큰 위치 $t$ 에 대한 손실을 더한다는 뜻입니다.
    - $\propto$ (비례한다): 오른쪽 값에 상수를 곱해 전체 합이 $1$ 이 되도록 정규화하면 왼쪽 확률 분포가 된다는 기호입니다.
    - $a_{t,s}^{(h)}$: 밀집 본 어텐션의 $h$ 번째 헤드가 토큰 $t$ 에서 토큰 $s$ 에 준 Softmax 가중치($\sum_s a_{t,s}^{(h)} = 1$)입니다.
    - $D_{\mathrm{KL}}(p \parallel q)$: 쿨백-라이블러 발산(KL Divergence)으로, 정답 분포 $p$ 를 모델 분포 $q$ 로 근사할 때 생기는 정보 손실을 잽니다. 이중 세로선 $\parallel$ 은 왼쪽이 기준(정답), 오른쪽이 근사 대상임을 구분합니다.
    - $\nabla$ (나블라, 기울기): 손실을 가장 빠르게 줄이는 매개변수 방향을 가리키는 미분 벡터입니다.

    **단계별 전개**:

    1단계로 목표 분포 $p_{t,s} \propto \sum_{h=1}^{n_h} a_{t,s}^{(h)}$ 를 정확한 등식으로 씁니다. 각 헤드 $h$ 의 어텐션 가중치 합이 $\sum_s a_{t,s}^{(h)} = 1$ 이므로, 모든 토큰 $s$ 에 대해 헤드 합을 더하면 $\sum_s \sum_{h=1}^{n_h} a_{t,s}^{(h)} = \sum_{h=1}^{n_h} 1 = n_h$ 가 됩니다. 따라서 정규화한 목표 분포는 단순 헤드 평균과 같습니다.

    $$
    p_{t,s} = \frac{\sum_{h=1}^{n_h} a_{t,s}^{(h)}}{\sum_{s'} \sum_{h=1}^{n_h} a_{t,s'}^{(h)}} = \frac{1}{n_h}\sum_{h=1}^{n_h} a_{t,s}^{(h)}
    $$

    2단계로 인덱서 점수에 Softmax를 씌운 예측 확률 $q_{t,s} = \operatorname{Softmax}(I_{t,:})_s = \frac{\exp(I_{t,s})}{\sum_{s'} \exp(I_{t,s'})}$ 를 두고, KL 발산의 정의를 풀어 씁니다.

    $$
    D_{\mathrm{KL}}(p_{t,:} \parallel q_{t,:})
    = \sum_{s} p_{t,s} \log\frac{p_{t,s}}{q_{t,s}}
    = \sum_{s} p_{t,s}\log p_{t,s} - \sum_{s} p_{t,s}\log q_{t,s}
    $$

    여기서 첫째 항 $\sum_s p_{t,s}\log p_{t,s}$ 는 본 어텐션이 정한 고정 목표이므로 인덱서 매개변수에 대해 미분하면 $0$ 입니다. 결국 인덱서가 줄이는 대상은 둘째 항인 교차 엔트로피 $-\sum_s p_{t,s}\log q_{t,s}$ 입니다.

    3단계로 부등식 $\log x \le x - 1$ (등호는 $x = 1$ 일 때만 성립)을 $x = \frac{q_{t,s}}{p_{t,s}}$ 에 적용하면 다음이 성립합니다.

    $$
    D_{\mathrm{KL}}(p_{t,:} \parallel q_{t,:})
    = -\sum_s p_{t,s}\log\frac{q_{t,s}}{p_{t,s}}
    \ge -\sum_s p_{t,s}\left(\frac{q_{t,s}}{p_{t,s}} - 1\right)
    = -\sum_s q_{t,s} + \sum_s p_{t,s} = -1 + 1 = 0
    $$

    따라서 $D_{\mathrm{KL}} \ge 0$ 이며, 오직 모든 토큰에서 $q_{t,s} = p_{t,s}$ 일 때만 손실이 $0$ 이 됩니다.

    4단계로 2단계 희소 학습에서는 선택된 집합 $\mathcal{S}_t$ 안의 토큰들에 대해서만 정규화해 KL 손실을 계산하고, 인덱서 입력의 역전파 경로를 끊어(detach) $\nabla_{\theta_{\text{main}}} \mathcal{L}^I = 0$ 으로 만듭니다. 그래야 본 모델이 인덱서 비위를 맞추기 위해 표현을 왜곡하지 않고 오직 언어 모델링 성능에만 집중할 수 있습니다.

    직관적으로 인덱서 학습은 "선생님(본 어텐션)이 어느 단어에 집중하는지 확률표를 보고, 조교(인덱서)가 엉뚱한 힌트로 선생님을 방해하지 않으면서 그 시선을 흉내 내게 훈련하는 과정"입니다.

    - **관련 기초 문서**: [3. 교차 엔트로피와 KL 발산](../../math/information-theory/03-cross-entropy-kl.md), [6. 로그-미분 트릭과 소프트맥스 미분](../../math/matrix-calculus/06-log-derivative-softmax.md), [3. 다변수 연쇄 법칙과 역전파](../../math/matrix-calculus/03-chain-rule-backprop.md)

| 단계 | DeepSeek-V3.2 | GLM-5 |
| --- | --- | --- |
| 밀집 워밍업 | 1,000스텝 × 128K 시퀀스 16개 ≈ 2.1B 토큰 | 1,000스텝 × 202,752토큰 시퀀스 14개 ≈ 2.8B 토큰 |
| 희소 학습 | 15,000스텝 × 128K 시퀀스 480개 ≈ 943.7B 토큰 | 20B 토큰 |

GLM-5는 중간 학습(mid-training)이 끝난 밀집 MLA 모델에 DSA를 붙였고, DeepSeek의 약 1/47 토큰만 썼습니다.
GLM-5 보고서의 128K 평가에서 DSA는 밀집 MLA와 비슷했습니다(MV-NIAH 97.0 대 95.5, SQuAD 86.0 대 79.7, HotpotQA 63.0 대 66.3).

같은 보고서는 두 단계가 모두 필요하다는 소규모 실험도 실었습니다. GLM-4.7-Flash에서 128K RULER 점수는 다음과 같았습니다.

| 설정 | RULER (128K) |
| --- | --- |
| 밀집 기준 모델 | 79.21 |
| 워밍업만 (인덱서만 학습, 1,000스텝) | 71.35 |
| 워밍업 + 희소 학습 (150B 토큰) | 78.86 |

인덱서만 맞춰서는 부족합니다. 본 모델도 "고른 토큰만 보는" 조건에 적응해야 합니다.
강화 학습 단계에서 GLM-5는 인덱서를 고정하고, top-$k$ 를 결정적으로 계산합니다(`torch.topk`). 같은 입력이면 항상 같은 토큰을 고릅니다.

## 5. 계산량 분석

새 토큰 하나, 층 하나의 곱셈-덧셈 수를 대략 계산합니다. 흡수한 MLA는 헤드마다 576차원 내적과 512차원 가중합을 합니다.

$$
\text{밀집 MLA} = n \cdot n_h \cdot 1088,\qquad
\text{DSA} = \underbrace{n \cdot H^I \cdot 128}_{\text{인덱서}} + \underbrace{k \cdot n_h \cdot 1088}_{\text{본 어텐션}}
$$

| 설정 | 문맥 | 밀집 MLA | DSA | 비율 |
| --- | --- | --- | --- | --- |
| DeepSeek-V3.2 ($n_h = 128$, $H^I = 64$) | 128K | $1.83 \times 10^{10}$ | $1.07 \times 10^{9} + 2.85 \times 10^{8} = 1.36 \times 10^{9}$ | 13.4배 |
| GLM-5 ($n_h = 64$, $H^I = 32$) | 1M | $7.30 \times 10^{10}$ | $4.29 \times 10^{9} + 1.43 \times 10^{8} = 4.44 \times 10^{9}$ | 16.5배 |

이 추정에는 정밀도 차이(인덱서는 FP8), 사상, FFN이 빠져 있습니다. GLM-5 보고서는 긴 시퀀스에서 어텐션 계산이 약 1.5~2배 줄어든다고 추정했습니다.
위 표보다 훨씬 작은 이유는 보고서의 수치가 사상과 FFN처럼 줄지 않는 비용을 포함하기 때문으로 보입니다.

표에서 중요한 것은 두 항의 비율입니다. GLM-5에서 100만 토큰이면 **인덱서가 본 어텐션의 30배**입니다.
DSA는 본 어텐션을 $O(nk)$ 로 줄였지만, 인덱서는 여전히 $O(n^2)$ 입니다. 문맥이 길수록 인덱서가 비용을 지배합니다.

??? note "수식 배경과 전개: DSA의 $O(n^2)$ 대 $O(nk)$ 누적 계산량과 손익분기 길이 유도"

    **기호와 배경**: 본문의 식은 "새 토큰 1개(문맥 길이 $n$ 위치)"를 처리할 때의 연산량이고, 표 아래 설명의 $O(n^2)$ 와 $O(nk)$ 는 "문장 처음부터 $n$ 번째 토큰까지 전체 시퀀스"의 누적 연산량입니다. 두 표현이 어떻게 연결되고, 언제 인덱서가 본 어텐션을 앞지르는지 계산합니다.

    - $n$: 현재까지의 문맥 길이(토큰 개수)입니다.
    - $n_h, H^I$: 각각 본 어텐션 헤드 수와 인덱서 헤드 수입니다.
    - $k$: 인덱서가 고르는 상위 토큰 수(예: $2{,}048$)입니다.
    - $O(\cdot)$ (빅오 표기법): $n$ 이 아주 커질 때 계산량이 $n$ 의 몇 제곱에 비례해 증가하는지 최고차항으로 나타내는 기호입니다.
    - $\sum_{t=1}^n$: 토큰 위치 $t$ 를 $1$ 부터 $n$ 까지 하나씩 늘려 가며 비용을 모두 합한다는 뜻입니다.

    **단계별 전개**:

    1단계로 길이 $n$ 인 문장 전체를 처리할 때의 누적 계산량은 매 위치 $t = 1, \dots, n$ 에서의 1토큰 비용을 모두 더한 값입니다. 인덱서는 매번 앞의 $t$ 개 토큰을 모두 보므로 합이 다음과 같습니다.

    $$
    \sum_{t=1}^{n} t \cdot H^I \cdot 128
    = \frac{n(n+1)}{2} \cdot H^I \cdot 128
    = O(n^2)
    $$

    반면 본 어텐션은 위치 $t$ 가 $k$ 를 넘어가면 매번 $k$ 개만 계산하므로, $n > k$ 일 때 누적 합은 $n$ 에 1차로만 비례합니다.

    $$
    \sum_{t=1}^{n} \min(t, k) \cdot n_h \cdot 1088
    \le \sum_{t=1}^{n} k \cdot n_h \cdot 1088
    = n \cdot k \cdot n_h \cdot 1088
    = O(nk)
    $$

    2단계로 새 토큰 1개 기준으로 인덱서 비용($n \cdot H^I \cdot 128$)이 본 어텐션 비용($k \cdot n_h \cdot 1088$)과 같아지는 교차 문맥 길이 $n^*$ 를 방정식으로 풉니다.

    $$
    n^* \cdot H^I \cdot 128 = k \cdot n_h \cdot 1088
    \quad\Longrightarrow\quad
    n^* = k \cdot \frac{n_h}{H^I} \cdot \frac{1088}{128}
    = k \cdot \frac{n_h}{H^I} \cdot 8.5
    $$

    3단계로 GLM-5 설정($k = 2{,}048$, $n_h = 64$, $H^I = 32$)을 대입해 봅니다.

    $$
    n^* = 2{,}048 \times \frac{64}{32} \times 8.5 = 34{,}816\text{ 토큰}
    $$

    따라서 문맥이 표의 $100$ 만($2^{20} = 1{,}048{,}576$) 토큰에 도달하면 $n / n^* = 1{,}048{,}576 / 34{,}816 \approx 30.1$ 이므로, 실제로 표의 값($4.29 \times 10^9 / 1.43 \times 10^8 \approx 30$)처럼 인덱서가 본 어텐션보다 약 $30$ 배 더 많은 연산을 차지하게 됩니다.

    직관적으로 본 어텐션은 $2{,}048$ 개라는 상한선에 묶여 제자리걸음을 하지만, 인덱서는 문맥 전체를 매번 다시 훑기 때문에 문맥이 길어질수록 결국 인덱서가 주인공 비용이 됩니다.

    - **관련 기초 문서**: [5. MLA: 잠재 벡터로 KV 압축하기](05-mla.md), [4. 슬라이딩 창과 로컬·전역 교차](04-sliding-window.md)

<figure markdown>
![문맥 길이별 어텐션 계산량 추정](images/attn-glm-flops.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 5.</b> 문맥 길이별 어텐션 계산량 추정</span>

약 2,000토큰 이후 본 어텐션 비용은 고정되고, DSA의 증가분은 모두 인덱서에서 나옵니다(GLM-5 설정 추정).
</figcaption>
</figure>

## 6. IndexShare: 인덱서를 층 사이에서 공유하기

### 관찰: 인접한 층은 비슷한 토큰을 고릅니다

IndexCache 연구는 인접한 DSA 층이 고르는 토큰이 70~100% 겹친다고 측정했습니다.
층마다 인덱서를 따로 계산해도 결과가 거의 같다면, 한 층에서 계산하고 나머지 층은 그 결과를 다시 써도 됩니다.

### 작동 방식

GLM-5.2의 **IndexShare**는 층을 full 층과 shared 층으로 나눕니다.

$$
\mathcal{S}_t^{(\ell)} =
\begin{cases}
\operatorname{Top\text{-}k}\big(I_{t,:}^{(\ell)}\big) & \ell \text{이 full 층} \\
\mathcal{S}_t^{(\ell')} & \ell \text{이 shared 층}, \ \ell' = \ell \text{ 앞의 가장 가까운 full 층}
\end{cases}
$$

1. full 층은 자기 인덱서로 top-2,048을 계산합니다.
2. shared 층은 인덱서를 계산하지 않고, 앞 full 층이 고른 **토큰 번호**를 그대로 씁니다.
3. shared 층도 자기 쿼리, 자기 KV, 자기 출력 사상으로 본 어텐션을 계산합니다. 공유하는 것은 정수 번호뿐입니다.

<figure markdown>
![GLM-5.2의 층별 인덱서 배치](images/a06-indexshare-layers.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 6.</b> GLM-5.2의 층별 인덱서 배치</span>

78층 중 21층만 인덱서를 계산합니다. 처음 세 층 뒤로는 full 하나, shared 셋이 반복됩니다.
</figcaption>
</figure>

### 계산량

인덱서 비용이 21/78로 줄어듭니다. 5절의 식에 대입하면 100만 토큰에서 층 평균은 다음과 같습니다.

| 방식 | 층 평균 곱셈-덧셈 수 (새 토큰 1개) |
| --- | --- |
| 밀집 MLA | $7.3 \times 10^{10}$ |
| DSA (GLM-5) | $4.4 \times 10^{9}$ |
| DSA + IndexShare (GLM-5.2) | $4.29 \times 10^9 \times \tfrac{21}{78} + 1.43 \times 10^8 \approx 1.3 \times 10^{9}$ |

어텐션만 보면 DSA 대비 약 3.4배 줄어듭니다. Z.ai는 100만 토큰에서 토큰당 FLOPs가 2.9배 줄었다고 발표했습니다. 줄지 않는 다른 비용이 포함되어 차이가 나는 것으로 보입니다.

IndexShare에는 한계도 있습니다.

- **KV 캐시는 줄지 않습니다.** 모든 층이 여전히 자기 KV와 인덱서 키를 가집니다. 계산을 줄이는 방법입니다.
- **학습 중에 넣어야 합니다.** GLM-5.2는 128K 시퀀스로 중간 학습을 이어 가면서 IndexShare를 넣었습니다. 학습된 모델에 추론 때만 붙인 것이 아닙니다.

별도 모델(30B, 200K 문맥)로 인덱서의 1/4만 남긴 IndexCache 실험은 프롬프트 처리 최대 1.82배, 생성 최대 1.48배 속도 향상을 보고했습니다.

## 7. 압축 어텐션의 동기

DSA는 토큰 단위로 고릅니다. DeepSeek-V4는 다른 방향을 택했습니다. **여러 토큰을 KV 항목 하나로 묶어서** 시퀀스 길이 자체를 줄입니다.
MLA가 토큰 하나의 표현(차원)을 압축했다면, V4는 시퀀스 방향을 압축합니다. 두 종류의 층을 교차합니다.

| 층 | 압축 비율 | 어텐션 방식 | 최근 창 |
| --- | --- | --- | --- |
| **CSA** (Compressed Sparse Attention) | $m = 4$ 토큰 → 1항목, 이웃 블록과 겹침 | 인덱서로 압축 항목 top-$k$ 선택 (V4-Pro $k = 1{,}024$) | 128토큰 |
| **HCA** (Heavily Compressed Attention) | $m' = 128$ 토큰 → 1항목, 겹침 없음 | 압축 항목 전체를 밀집으로 봄 | 128토큰 |

V4-Pro 설정의 `compress_ratios` 는 61층 중 처음 두 층을 HCA(128)로 두고, 그 뒤로 CSA(4)와 HCA(128)를 번갈아 둡니다.

## 8. 압축 연산과 최근 창

### HCA: 겹치지 않는 가중 풀링

토큰마다 KV 후보 $\mathbf{C}_j$ 와 압축 가중치 $\mathbf{Z}_j$ 를 사상으로 만듭니다.
블록 안 $m'$ 개 토큰에 대해 채널마다 소프트맥스를 취하고 가중합합니다. $\mathbf{B}$ 는 블록 안 위치별로 학습하는 편향입니다.

$$
\mathbf{S}_{m'i:m'(i+1)-1} = \operatorname{Softmax}_{\text{row}}\!\left(\mathbf{Z}_{m'i:m'(i+1)-1} + \mathbf{B}\right),\qquad
\mathbf{C}_i^{\text{Comp}} = \sum_{j=m'i}^{m'(i+1)-1}\mathbf{S}_j\odot\mathbf{C}_j
$$

??? note "수식 배경과 전개: HCA의 블록 슬라이싱, $\operatorname{Softmax}_{\text{row}}$, 그리고 아다마르 곱 $\odot$"

    **기호와 배경**: HCA는 긴 시퀀스를 $m'$ 개 토큰씩 묶어 하나의 요약 항목으로 만듭니다. 단순 평균은 중요한 단어와 불필요한 조사에 똑같은 비율을 주지만, HCA는 채널별로 학습한 가중치를 매겨 중요한 정보만 살려 남깁니다.

    - $m'i : m'(i+1) - 1$: 파이썬 슬라이싱처럼 $i$ 번째 블록에 속하는 연속 토큰 인덱스 범위 $\{m'i,\, m'i + 1,\, \dots,\, m'(i+1) - 1\}$ (총 $m'$ 개)입니다.
    - $\operatorname{Softmax}_{\text{row}}$: 블록 내 $m'$ 개 토큰이 쌓인 행(세로) 방향으로만 Softmax를 계산해, 각 열(채널)마다 $m'$ 개 가중치의 합이 $1$ 이 되게 만듭니다.
    - $\mathbf{B}$: 블록 안의 상대 위치($0$ 번째부터 $m'-1$ 번째까지)마다 더해 주는 학습 가능한 편향 행렬입니다.
    - $\odot$ (아다마르 곱, Hadamard product): 행렬 곱셈이 아니라, **같은 위치의 원소끼리** 하나씩 짝지어 곱하는 원소별 곱셈(elementwise product)입니다.
    - $\sum_{j=m'i}^{m'(i+1)-1}$: 블록 $i$ 에 들어 있는 $m'$ 개 토큰 $j$ 를 차례로 더합니다.

    **단계별 전개**:

    1단계로 $d$ 차원 벡터 $\mathbf{C}_j$ 에서 특정 한 채널 $r \in \{1, \dots, d\}$ 만 따로 떼어 스칼라 식으로 풀어 씁니다. 먼저 블록 내 위치 $u = j - m'i$ 에 대한 점수를 지수함수로 양수화하고 블록 합으로 나눕니다.

    $$
    S_{j, r} = \frac{\exp(Z_{j, r} + B_{j - m'i,\, r})}{\sum_{v = m'i}^{m'(i+1)-1} \exp(Z_{v, r} + B_{v - m'i,\, r})}
    $$

    2단계로 $\odot$ 의 정의에 따라 채널 $r$ 의 압축 결과 $C_{i, r}^{\text{Comp}}$ 는 각 토큰의 값 $C_{j, r}$ 에 그 채널의 가중치 $S_{j, r}$ 를 곱해 더한 값입니다.

    $$
    C_{i, r}^{\text{Comp}} = \sum_{j = m'i}^{m'(i+1)-1} S_{j, r}\, C_{j, r}
    $$

    3단계로 모든 토큰에서 $S_{j, r} > 0$ 이고 $\sum_{j=m'i}^{m'(i+1)-1} S_{j, r} = 1$ 이므로, 이 합은 수학적으로 <strong>볼록 결합(convex combination)</strong>입니다. 따라서 모든 가중치가 $\frac{1}{m'}$ 로 같으면 단순 평균이 되고, 특정 토큰의 로짓이 크면 그 토큰의 값에 가까운 값을 선택하며, 항상 블록 내 최솟값과 최댓값 사이에 머뭅니다.

    $$
    \min_{j} C_{j, r} \le C_{i, r}^{\text{Comp}} \le \max_{j} C_{j, r}
    $$

    직관적으로 아다마르 곱 $\odot$ 을 쓴 덕분에, $512$ 개 채널 각각이 블록 안에서 어떤 토큰의 숫자를 크게 반영할지 독립적으로 투표해 가중 평균을 낼 수 있습니다.

    - **관련 기초 문서**: [6. 로그-미분 트릭과 소프트맥스 미분](../../math/matrix-calculus/06-log-derivative-softmax.md), [3. 볼록 함수](../../math/convex-optimization/03-convex-functions.md), [선형대수](../../math/linear-algebra/index.md)

**예제.** 블록 크기 4, 스칼라 KV $\mathbf{C} = (1, 2, 3, 4)$, 가중치 $\mathbf{Z} + \mathbf{B} = (0, 0, 1, 2)$ 로 둡니다.

$$
\operatorname{softmax}(0, 0, 1, 2) = (0.083,\ 0.083,\ 0.225,\ 0.610),\qquad
\mathbf{C}^{\text{Comp}} = 0.083 + 0.166 + 0.674 + 2.440 \approx 3.36
$$

단순 평균이면 2.5입니다. 가중치를 학습하므로, 블록 안에서 중요한 토큰을 더 많이 남길 수 있습니다.

### CSA: 이웃 블록과 겹치는 풀링

CSA는 KV 계열을 두 개($\mathbf{C}^a, \mathbf{C}^b$) 만듭니다. 블록 $i$ 의 항목은 **현재 블록의 $\mathbf{C}^a$ 와 이전 블록의 $\mathbf{C}^b$** 에서 함께 모읍니다. 소프트맥스는 $2m$ 개 항목 위에서 계산합니다.

$$
[\mathbf{S}^a_{mi:m(i+1)-1};\ \mathbf{S}^b_{m(i-1):mi-1}] = \operatorname{Softmax}_{\text{row}}\!\left([\mathbf{Z}^a_{mi:m(i+1)-1} + \mathbf{B}^a;\ \mathbf{Z}^b_{m(i-1):mi-1} + \mathbf{B}^b]\right)
$$

$$
\mathbf{C}^{\text{Comp}}_i = \sum_{j=mi}^{m(i+1)-1}\mathbf{S}^a_j\odot\mathbf{C}^a_j + \sum_{j=m(i-1)}^{mi-1}\mathbf{S}^b_j\odot\mathbf{C}^b_j
$$

**예제.** $m = 2$ 로 줄입니다. 블록 1(토큰 2, 3)의 항목은 $\mathbf{C}^a_2 = 3$, $\mathbf{C}^a_3 = 4$ 와 블록 0(토큰 0, 1)의 $\mathbf{C}^b_0 = 10$, $\mathbf{C}^b_1 = 20$ 을 모읍니다.
가중치가 모두 같으면 소프트맥스는 각 1/4이고, 항목은 $(3 + 4 + 10 + 20)/4 = 9.25$ 입니다.

<figure markdown>
![HCA와 CSA의 블록 구성](images/a06-csa-overlap.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 7.</b> HCA와 CSA의 블록 구성</span>

CSA 항목은 현재 블록과 이전 블록을 함께 봐서 8개 토큰에 걸칩니다. 따라서 블록 경계의 정보가 덜 잘립니다.
</figcaption>
</figure>

압축이 끝나면 CSA는 2절과 같은 구조의 인덱서로 압축 항목을 고릅니다. V4 보고서에 따르면 이 인덱서는 FP4로 계산합니다.

### 최근 창

쿼리는 자기 토큰이 속한 블록이 다 차기 전에는 그 블록의 압축 항목을 볼 수 없습니다. 바로 앞 몇 토큰을 못 보면 문장을 이어 쓸 수 없습니다.
따라서 두 층 모두 최근 128토큰의 **압축하지 않은** KV를 함께 봅니다(`sliding_window: 128`). 압축 항목과 창 항목은 한 소프트맥스 안에서 함께 계산합니다.
[4장](04-sliding-window.md)의 로컬 어텐션과 같은 역할이지만, 별도 층이 아니라 같은 층의 한 갈래입니다.

<figure markdown>
![압축 어텐션에서 쿼리 하나가 거치는 흐름](images/a06-flow2.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 8.</b> 압축 어텐션에서 쿼리 하나가 거치는 흐름</span>

블록 4토큰이 가중 풀링으로 항목 하나(3.36)가 되고, 압축 항목과 최근 창 항목이 소프트맥스 하나에 함께 들어갑니다.
</figcaption>
</figure>

### 공유 KV와 캐시 크기

V4의 압축 항목 하나(512차원)는 128개 쿼리 헤드가 키와 값으로 함께 씁니다(`num_key_value_heads: 1`). [5장](05-mla.md)의 흡수한 MLA처럼 MQA 모양입니다.
층 하나가 저장하는 원소 수를 비교합니다.

$$
\text{MLA} = 576\,n,\qquad
\text{CSA} = 512\left\lceil \tfrac{n}{4} \right\rceil + 512 \cdot \min(n, 128),\qquad
\text{HCA} = 512\left\lceil \tfrac{n}{128} \right\rceil + 512 \cdot \min(n, 128)
$$

??? note "수식 배경과 전개: 올림 기호 $\lceil \cdot \rceil$ 와 CSA·HCA의 긴 문맥 캐시 압축률"

    **기호와 배경**: CSA와 HCA는 토큰들을 블록 단위로 묶어 압축한 항목과 함께, 방금 지나간 최근 $128$ 토큰의 원본 KV도 같이 보관합니다. 문맥 길이 $n$ 에 따라 층 하나에 저장해야 할 숫자 개수를 정확히 세기 위한 식입니다.

    - $\lceil x \rceil$ (올림 기호, ceiling): 실수 $x$ 보다 크거나 같은 가장 작은 정수를 뜻합니다. 예컨대 $\lceil 5/4 \rceil = \lceil 1.25 \rceil = 2$ 입니다.
    - $\min(n, 128)$: $n$ 과 $128$ 중 더 작은 값입니다(문맥이 $128$ 미만이면 $n$ 개, 이상이면 $128$ 개만 저장).
    - $512, 576$: 각각 V4의 공유 압축 KV 차원($512$)과 MLA의 잠재+RoPE 차원($512 + 64 = 576$)입니다.

    **단계별 전개**:

    1단계로 왜 나눗셈에 올림 기호 $\lceil \cdot \rceil$ 를 쓰는지 확인합니다. 문맥 길이 $n$ 을 블록 크기 $m$ 으로 나눌 때 딱 떨어지지 않고 자투리 토큰 $r$ 개($1 \le r < m$)가 남더라도, 그 조각을 담기 위한 마지막 블록 $1$ 개가 추가로 필요하기 때문입니다. 참고로 CSA는 이전 블록($4$ 토큰)을 겹쳐 참조해 총 $8$ 토큰을 요약하지만, 새 항목을 만드는 간격(stride)은 $4$ 토큰마다 $1$ 개이므로 항목 수는 여전히 $\lceil n / 4 \rceil$ 개입니다.

    2단계로 두 번째 항 $512 \cdot \min(n, 128)$ 은 $n \ge 128$ 일 때 항상 $512 \times 128 = 65{,}536$ 개의 상수로 고정됩니다. 따라서 $n = 1{,}000{,}000$ 처럼 문맥이 아주 길어지면 압축 비율은 사실상 첫째 항이 결정합니다. 각각을 MLA의 $576\,n$ 으로 나누어 근사 비율을 구합니다.

    $$
    \frac{\text{CSA}}{\text{MLA}} \approx \frac{512 \cdot (n/4)}{576\,n} = \frac{128}{576} = \frac{2}{9} \approx 22.2\% \quad (\text{약 } 4.5\text{배 축소})
    $$

    $$
    \frac{\text{HCA}}{\text{MLA}} \approx \frac{512 \cdot (n/128)}{576\,n} = \frac{4}{576} = \frac{1}{144} \approx 0.69\% \quad (\text{약 } 144\text{배 축소})
    $$

    3단계로 V4-Pro처럼 CSA 층과 HCA 층을 대략 $1:1$ 로 번갈아 배치하면, 모델 전체의 평균 KV 캐시 비율은 두 비율의 평균인 $\frac{22.22\% + 0.69\%}{2} \approx 11.5\%$ 수준으로 떨어져 표의 수치(DeepSeek-V3.2 대비 $10\%$)와 부합하게 됩니다.

    직관적으로 최근 128토큰이라는 짧은 고해상도 창만 곁에 두고 나머지 긴 과거는 4배·128배로 뭉쳐 저장하기 때문에, 문맥이 100만 토큰까지 길어져도 전체 캐시가 MLA의 10분의 1 수준에서 억제됩니다.

    - **관련 기초 문서**: [4. 슬라이딩 창과 로컬·전역 교차](04-sliding-window.md), [5. MLA: 잠재 벡터로 KV 압축하기](05-mla.md)

<figure markdown>
![층 하나가 저장하는 KV 원소 수](images/attn-deepseek-v4-cache.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 9.</b> 층 하나가 저장하는 KV 원소 수</span>

100만 토큰에서 층 하나의 저장 원소는 MLA 약 6억 개, CSA 약 1억 3천만 개, HCA 약 430만 개입니다.
</figcaption>
</figure>

V4 보고서는 100만 토큰 문맥에서 DeepSeek-V3.2 대비 다음과 같이 보고합니다.

| 모델 | 토큰 하나 생성 FLOPs | KV 캐시 |
| --- | --- | --- |
| V4-Pro | 27% | 10% |
| V4-Flash | 10% | 7% |

BF16, KV 헤드 8개, 헤드 차원 128인 GQA와 비교하면 KV 캐시가 약 2%입니다.
다만 보고서에는 CSA와 HCA 각각의 효과를 분리한 절제 실험이 없습니다. 어느 장치가 얼마나 기여했는지는 공개 자료로 판단하기 어렵습니다.
V4는 이 밖에도 쿼리·KV RMSNorm, 헤드별 싱크 로짓, 출력 쪽 부분 RoPE를 씁니다. 싱크 로짓은 [8장](08-attention-sink-gating.md), 정규화는 [정규화 장](../llm-techniques/03-normalization.md)에서 다룹니다.

## 9. 세 방법 비교

| 질문 | DSA | DSA + IndexShare | CSA·HCA |
| --- | --- | --- | --- |
| 무엇을 고르나 | 토큰 단위 top-2,048 | 토큰 단위, 4층마다 한 번 계산 | 압축 블록 단위 (CSA) 또는 전체 블록 (HCA) |
| 본 어텐션 비용 | $O(nk)$ | $O(nk)$ | CSA $O(nk)$, HCA $O(n^2/128)$ |
| 고르는 비용 | $O(n^2)$ 인덱서, 모든 층 | $O(n^2)$ 인덱서, 21/78층 | CSA는 $O(n^2/4)$ 인덱서 |
| KV 캐시 | 줄지 않음 (+인덱서 키) | 줄지 않음 | 4배·128배 압축 |
| 원래 토큰을 그대로 보나 | 예 (고른 토큰은 손실 없음) | 예 | 아니요 (압축 항목) + 최근 128토큰 |

GLM-5 보고서는 DSA를 고른 이유로 마지막 줄을 들었습니다. 인덱서가 맞는 토큰을 고르기만 하면, 본 어텐션은 원래 KV를 그대로 보므로 정보 손실이 없습니다.
V4는 압축으로 손실을 감수하는 대신 KV 캐시까지 줄였습니다.

## 정리

- DSA는 작은 인덱서(ReLU 점수, 헤드 가중합)로 쿼리마다 2,048개 토큰을 고르고, 본 어텐션은 그 토큰만 계산합니다.
- 인덱서는 밀집 어텐션 분포를 KL 발산으로 따라가도록 학습하고, 이어서 희소 조건에서 모델 전체를 적응시킵니다.
- 긴 문맥에서는 $O(n^2)$ 인덱서가 비용을 지배합니다. IndexShare는 인접 층의 선택이 비슷하다는 점을 이용해 인덱서를 21/78층에서만 계산합니다.
- DeepSeek-V4의 CSA·HCA는 시퀀스 방향으로 4배·128배 압축하고, 최근 128토큰은 압축하지 않은 채로 봅니다.

[7장](07-linear-attention.md)은 KV 캐시 자체를 고정 크기 상태로 바꾸는 선형 어텐션을 다룹니다.
이 방법들을 쓰는 모델은 LLM 구조 섹션의 [DeepSeek](../../llm-models/deepseek.md)과 [GLM](../../llm-models/glm.md) 글에서 정리합니다.

## 참고 자료

- DeepSeek-AI, [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556), 2025.
- DeepSeek-AI, [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348), 2026.
- GLM-5 Team, [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763), 2026.
- Sebastian Raschka, [GLM-5.2 and IndexShare for Long-Context Sparse Attention](https://www.sebastianraschka.com/blog/2026/glm-5-2-indexshare.html), 2026.
- DeepSeek-V3.2 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json), DeepSeek-V4-Pro [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json), GLM-5 [config.json](https://huggingface.co/zai-org/GLM-5/blob/main/config.json), GLM-5.2 [config.json](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json).
