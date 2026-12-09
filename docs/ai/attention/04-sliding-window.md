---
title: 4. 슬라이딩 창과 로컬·전역 교차
tags:
  - attention
  - sliding-window
  - kv-cache
---

# 4. 슬라이딩 창과 로컬·전역 교차

[3장](03-mqa-gqa.md)의 GQA는 KV 헤드 수를 줄였습니다. 하지만 KV 캐시는 여전히 문맥 길이에 비례합니다.
이 장의 방법은 **보는 범위**를 줄입니다. 대부분의 층은 최근 토큰 $w$ 개만 보고, 일부 층만 문맥 전체를 봅니다.
창 마스크의 모양, 층을 쌓을 때 정보가 퍼지는 범위, 고정 크기 링 버퍼 캐시의 작동 원리를 차례로 확인합니다.
그다음 Gemma 2, 3, 4의 공개 설정값으로 KV 캐시를 계산합니다.

## 1. 슬라이딩 창 마스크

<strong>슬라이딩 창 어텐션(sliding window attention, SWA)</strong>은 쿼리 $i$ 가 자기 자신을 포함한 최근 $w$ 개 토큰만 보게 하는 마스크입니다.

$$
M_{ij} = \begin{cases} 0 & i - w < j \le i \\ -\infty & \text{그 밖} \end{cases}
$$

[1장](01-scaled-dot-product.md)의 인과 마스크에서 왼쪽 아래를 추가로 가린 모양입니다. 이 장에서는 창을 쓰는 층을 **로컬층**이라고 부릅니다. 앞의 모든 토큰을 보는 층은 **전역층**입니다.

??? note "수식 배경과 전개: 슬라이딩 창 마스크와 $-\infty$ 가 Softmax 확률을 0으로 만드는 이유"

    **기호와 배경**: 미래 토큰을 가리는 인과 마스크만 쓰면 문장이 길어질수록 한 토큰이 참조할 과거 토큰 수가 끝없이 늘어납니다. 이를 최근 $w$ 개로 제한하기 위해 마스크 행렬 $M$ 을 정의합니다.

    - $M_{ij}$: $i$ 번째 쿼리 토큰이 $j$ 번째 키 토큰을 볼 때 어텐션 점수에 더해 주는 보정값입니다.
    - $\begin{cases} \dots \end{cases}$: 조건에 따라 값을 다르게 고르는 갈래 괄호입니다.
    - $i - w < j \le i$: $j$ 가 $i - w$ 보다 크고 $i$ 이하인 정수 범위(즉, $j \in \{i - w + 1, \dots, i\}$ 인 최대 $w$ 개 위치)를 뜻합니다.
    - $-\infty$ (음의 무한대): 어떤 실수보다도 끝없이 작은 값으로, Softmax 안에서 가중치를 0으로 지우기 위해 사용합니다.
    - $\sum$ (시그마): 아래에서 위로 인덱스를 바꾸며 모든 항을 차례대로 더하라는 합의 기호입니다.
    - $O(\cdot)$ (빅오 표기법): 입력 길이 $n$ 이나 창 크기 $w$ 가 커질 때 계산량이 대략 어떤 비례식으로 증가하는지 상수 계수를 떼고 나타내는 표기입니다.

    **단계별 전개**:

    1단계로 어텐션 점수 $s_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}}$ 에 마스크 $M_{ij}$ 를 더한 뒤, Softmax 확률 가중치 $a_{ij}$ 를 계산합니다.

    $$
    a_{ij} = \frac{\exp(s_{ij} + M_{ij})}{\sum_{m=0}^{n-1} \exp(s_{im} + M_{im})}
    $$

    2단계로 창 밖($j \le i - w$ 또는 $j > i$)의 위치에는 $M_{ij} = -\infty$ 가 들어가므로, 자연상수 지수함수 $\exp(x) = e^x$ 의 성질에 의해 그 항은 정확히 $0$ 이 됩니다.

    $$
    \exp(s_{ij} - \infty) = \lim_{C \to \infty} e^{s_{ij} - C} = 0
    $$

    3단계로 창 안($i - w < j \le i$)의 위치는 $M_{ij} = 0$ 이므로 원래 점수 $s_{ij}$ 가 그대로 남습니다. 따라서 분모의 합 $\sum_{m=0}^{n-1}$ 에서도 창 밖 항은 모두 $0$ 으로 사라지고, 실제로 살아남는 인덱스 $j$ 의 개수는 문맥 처음($i < w - 1$)을 제외하면 항상 $i - (i - w) = w$ 개뿐입니다.

    $$
    a_{ij} = \frac{\exp(s_{ij})}{\sum_{m=\max(0,\, i-w+1)}^{i} \exp(s_{im})} \quad (\text{창 안의 } j \text{ 에 대해서만 } a_{ij} > 0)
    $$

    직관적으로 $-\infty$ 마스크는 "창 밖 토큰의 점수에 지워지지 않는 0점짜리 스위치"를 달아, Softmax 분모와 가중합에서 그 토큰을 수학적으로 완전히 배제하는 장치입니다.

    - **관련 기초 문서**: [1. 스케일드 내적 어텐션](01-scaled-dot-product.md), [6. 로그-미분 트릭과 소프트맥스 미분](../../math/matrix-calculus/06-log-derivative-softmax.md)

<figure markdown>
![전역 어텐션과 로컬 어텐션의 마스크](images/attn-gemma-masks.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 전역 어텐션과 로컬 어텐션의 마스크</span>

로컬 어텐션은 대각선 근처의 띠(창 크기 6)만 남깁니다.
</figcaption>
</figure>

로컬층 하나의 비용은 다음과 같습니다.

| 항목 | 전역층 | 로컬층 (창 $w$) |
| --- | --- | --- |
| 쿼리 하나가 보는 키 | $i$ 개 (최대 $n$) | 최대 $w$ 개 |
| 점수 계산량 | $O(n^2 d)$ | $O(n w d)$ |
| 층 하나의 KV 캐시 | $n$ 토큰분 | $\min(n, w)$ 토큰분 |

로컬층의 KV 캐시는 문맥이 아무리 길어도 $w$ 토큰분에서 멈춥니다. 이것이 슬라이딩 창의 핵심입니다.

```python
import torch

def sliding_window_mask(n, w):
    """True인 위치를 가립니다. 쿼리 i는 i-w+1 ~ i만 봅니다."""
    i = torch.arange(n)[:, None]; j = torch.arange(n)[None, :]
    return (j > i) | (j <= i - w)

print((~sliding_window_mask(6, 3)).int())
# tensor([[1, 0, 0, 0, 0, 0],
#         [1, 1, 0, 0, 0, 0],
#         [1, 1, 1, 0, 0, 0],
#         [0, 1, 1, 1, 0, 0],
#         [0, 0, 1, 1, 1, 0],
#         [0, 0, 0, 1, 1, 1]])
```

<figure markdown>
![행렬 단위로 본 슬라이딩 창 어텐션의 전체 흐름](images/a04-pipeline.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 행렬 단위로 본 슬라이딩 창 어텐션의 전체 흐름</span>

점수는 폭 $w$ 의 띠 안쪽만 계산하므로 $O(nwd)$ 입니다. 생성 단계의 캐시는 문맥 길이와 관계없이 $w$ 토큰분입니다.
</figcaption>
</figure>

<figure markdown>
![창 크기 3인 슬라이딩 창 어텐션의 흐름](images/a04-flow.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 창 크기 3인 슬라이딩 창 어텐션의 흐름</span>

쿼리 6은 창 안의 키 4~6과만 내적합니다. $\mathbf{k}^{(1)}$ 의 내적이 6으로 가장 크지만 출력에 들어가지 않습니다.
</figcaption>
</figure>

## 2. 수용 영역: 층을 쌓으면 범위가 넓어집니다

로컬층 하나는 $w$ 토큰만 봅니다. 그런데 층을 쌓으면 정보가 간접적으로 더 멀리 전달됩니다.
층 1에서 토큰 $i$ 의 표현에는 $i-w+1$ 까지의 정보가 들어 있습니다. 층 2에서 토큰 $i$ 는 토큰 $i-w+1$ 의 층 1 표현을 보므로, $i - 2(w-1)$ 까지의 정보를 받습니다.
일반적으로 로컬층 $L$ 개를 쌓으면 토큰 $i$ 는 다음 범위까지 닿습니다.

$$
j \ge i - L(w - 1)
\quad\Rightarrow\quad
\text{닿는 범위} = L(w-1) + 1 \text{ 토큰}
$$

**예제.** $w = 4$ 이면 층 1에서 4토큰, 층 2에서 7토큰, 층 3에서 10토큰입니다.
도달 행렬은 마스크 행렬의 불리언 거듭제곱입니다. $\mathbf{R}^{(L)} = (\mathbf{B}^L > 0)$ 이고, $\mathbf{B}$ 는 1절 마스크에서 볼 수 있는 위치를 1로 둔 행렬입니다.

??? note "수식 배경과 전개: 로컬층 $L$ 개를 쌓았을 때의 수용 영역 $L(w-1)+1$ 과 행렬 거듭제곱"

    **기호와 배경**: 한 층이 창 크기 $w$ 만큼만 보더라도 여러 층을 위로 쌓으면 이전 층의 요약 정보를 통해 간접적으로 먼 토큰의 정보가 흘러들어옵니다. 이를 위치 부등식과 행렬 곱으로 정확히 계산합니다.

    - $\Rightarrow$ (이면, 따라서): 앞의 조건이 참일 때 뒤의 결론이 따라 나온다는 논리 기호입니다.
    - $\mathbf{B}$: 토큰 $i$ 가 토큰 $j$ 를 직접 볼 수 있으면 $B_{ij} = 1$, 가려져 있으면 $B_{ij} = 0$ 인 $n \times n$ 이진 행렬입니다.
    - $\mathbf{B}^L$: 행렬 $\mathbf{B}$ 를 자기 자신과 $L$ 번 행렬 곱셈으로 거듭제곱한 결과입니다.
    - $(\mathbf{B}^L > 0)$: 행렬의 각 원소가 $0$ 보다 크면 $1$(도달 가능), $0$ 이면 $0$(도달 불가)으로 바꾸는 원소별 비교입니다.
    - $\sum$: 행렬 곱셈에서 중간 경유 토큰을 모두 훑으며 더하는 합의 기호입니다.

    **단계별 전개**:

    1단계로 층을 1개씩 늘려 보며 가장 멀리 닿는 과거 위치 $j_{\min}(L)$ 을 추적합니다. 층 1에서는 창 크기 $w$ 에 의해 $i - w < j \le i$, 즉 $j \ge i - (w - 1)$ 까지 닿습니다.

    $$
    j_{\min}(1) = i - (w - 1)
    $$

    2단계로 층 2의 토큰 $i$ 는 층 1에서 가장 왼쪽에 있는 토큰 $k = i - (w - 1)$ 의 출력을 볼 수 있고, 그 토큰 $k$ 는 원 입력에서 $k - (w - 1)$ 까지 보았으므로 두 거리가 더해집니다. 같은 규칙을 $L$ 번 반복하면 다음과 같습니다.

    $$
    j_{\min}(L) = i - \underbrace{(w - 1) - (w - 1) - \cdots - (w - 1)}_{L\text{번}} = i - L(w - 1)
    $$

    3단계로 $j$ 가 $i - L(w - 1)$ 이상 $i$ 이하인 정수의 총개수는 양 끝을 모두 포함하므로 다음과 같이 계산됩니다.

    $$
    \big(i - (i - L(w - 1))\big) + 1 = L(w - 1) + 1
    $$

    4단계로 행렬 곱 $(\mathbf{B}^2)_{ij}$ 를 성분 합으로 풀어쓰면, 두 층을 거쳐 $j$ 에서 $i$ 로 정보가 도달하는 "중간 토큰 $k$ 경유 경로의 수"가 됩니다.

    $$
    (\mathbf{B}^2)_{ij} = \sum_{k=0}^{n-1} B_{ik} B_{kj}
    $$

    여기서 $B_{ik} = 1$ 이고 $B_{kj} = 1$ 인 중간 토큰 $k$ 가 단 하나만 있어도 곱 $B_{ik}B_{kj} = 1$ 이 되어 $(\mathbf{B}^2)_{ij} > 0$ 이 됩니다. 수학적 귀납법으로 $(\mathbf{B}^L)_{ij}$ 는 $j$ 에서 $i$ 로 가는 $L$ 단계 경로의 총개수이므로, $(\mathbf{B}^L > 0)$ 가 $L$ 층 이후 정보가 닿는 모든 쌍의 도달 행렬 $\mathbf{R}^{(L)}$ 이 됩니다.

    직관적으로 로컬층을 한 층 쌓을 때마다 자기 자신을 뺀 왼쪽 확장 폭 $(w-1)$ 칸씩 시야가 한 걸음 더 넓어집니다.

    - **관련 기초 문서**: [선형대수](../../math/linear-algebra/index.md), [1. 스케일드 내적 어텐션](01-scaled-dot-product.md)

<figure markdown>
![로컬층을 쌓을 때 넓어지는 수용 영역](images/a04-receptive-field.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 4.</b> 로컬층을 쌓을 때 넓어지는 수용 영역</span>

로컬층이 하나 늘 때마다 수용 영역이 3칸씩 넓어집니다(창 4).
</figcaption>
</figure>

```python
import numpy as np
n, w = 20, 4
B = np.tril(np.ones((n, n), int)) * (np.subtract.outer(np.arange(n), np.arange(n)) < w)
R = np.eye(n, dtype=int)
for L in range(1, 4):
    R = ((B @ R) > 0).astype(int)
    print(L, R[-1].sum())        # 1 4 / 2 7 / 3 10
```

실제 모델의 수치로 보면 다음과 같습니다.

| 구성 | 계산 | 닿는 범위 |
| --- | --- | --- |
| Mistral 7B: 32층 모두 로컬, 창 4,096 | $32 \times 4095 + 1$ | 약 131K 토큰 |
| Gemma 3: 전역층 사이의 로컬층 5개, 창 1,024 | $5 \times 1023 + 1$ | 5,116 토큰 |

이론상 범위는 넓지만, 정보는 층을 거칠 때마다 다른 정보와 섞여 희석됩니다. 멀리 있는 특정 토큰을 정확히 꺼내는 데는 불리합니다.
따라서 Gemma는 일정 간격으로 전역층을 넣어 먼 토큰을 직접 보게 합니다.

## 3. 링 버퍼 KV 캐시

로컬층은 최근 $w$ 개 토큰의 키·값만 필요합니다. 따라서 캐시를 크기 $w$ 의 <strong>링 버퍼(ring buffer)</strong>로 만듭니다.

1. 슬롯 $w$ 개짜리 배열을 미리 잡습니다.
2. 토큰 $t$ 의 키·값은 슬롯 $t \bmod w$ 에 씁니다. 그 슬롯에 있던 토큰 $t - w$ 의 키·값은 덮어써집니다.
3. 어텐션은 슬롯 $w$ 개를 모두 읽습니다. 버퍼가 아직 다 차지 않았으면 빈 슬롯은 가립니다.

<figure markdown>
![창 4의 링 버퍼 KV 캐시](images/a04-ring-buffer.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 5.</b> 창 4의 링 버퍼 KV 캐시</span>

토큰 4가 슬롯 0의 토큰 0을 덮어씁니다. 버퍼에는 항상 최근 4토큰만 남습니다.
</figcaption>
</figure>

슬롯 순서가 토큰 순서와 달라도 결과는 같습니다. 소프트맥스와 가중합은 키의 순서와 무관하기 때문입니다.
위치 정보는 키에 이미 들어 있습니다. RoPE는 키를 캐시에 저장하기 **전에** 위치만큼 회전하므로, 슬롯 번호와 관계없이 원래 위치가 유지됩니다.

```python
import torch

class RingKVCache:
    def __init__(self, w, d):
        self.w, self.K, self.V, self.t = w, torch.zeros(w, d), torch.zeros(w, d), 0
    def append(self, k, v):
        self.K[self.t % self.w], self.V[self.t % self.w] = k, v    # 가장 오래된 슬롯을 덮어씁니다
        self.t += 1
    def attend(self, q):
        valid = min(self.t, self.w)                               # 아직 안 찬 슬롯은 제외합니다
        a = torch.softmax(self.K[:valid] @ q / q.shape[0] ** 0.5, 0)
        return a @ self.V[:valid]

cache = RingKVCache(w=4, d=2)
for t in range(7):
    cache.append(torch.tensor([float(t), 0.]), torch.tensor([float(t), 1.]))
print(cache.K[:, 0])        # tensor([4., 5., 6., 3.]): 슬롯 0~3에 토큰 4, 5, 6, 3
```

## 4. 로컬·전역 비율과 KV 캐시

로컬층 $L_L$ 개와 전역층 $L_G$ 개를 섞으면 KV 캐시는 다음과 같습니다.

$$
\text{KV 캐시} = 2\,n_{\text{kv}}\,d_h\,b\,\big(L_G \cdot n + L_L \cdot \min(n, w)\big)
$$

문맥이 길면 둘째 항은 상수이므로, **전역층의 수가 전체 크기를 정합니다.**

??? note "수식 배경과 전개: 로컬·전역 혼합 KV 캐시 크기 공식과 긴 문맥에서의 절감 비율"

    **기호와 배경**: 로컬층과 전역층을 섞어 썼을 때 메모리 비용을 정량화하려면, 층 종류별로 저장해야 하는 토큰 수와 각 토큰의 벡터 크기를 곱해 합산해야 합니다.

    - $2$: 토큰마다 키(Key)와 값(Value) 두 종류의 벡터를 모두 저장하므로 곱하는 계수입니다.
    - $n_{\text{kv}}, d_h, b$: 각각 KV 헤드 개수, 헤드 하나의 차원(숫자 개수), 숫자 하나가 차지하는 바이트 수(예: BF16은 $b = 2\text{ B}$)입니다.
    - $L_G, L_L$: 전체 층 가운데 전역층(Global) 개수와 로컬층(Local) 개수입니다.
    - $\min(n, w)$: 현재 문맥 길이 $n$ 과 창 크기 $w$ 중 더 작은 값을 고르는 최솟값 함수입니다.

    **단계별 전개**:

    1단계로 토큰 1개가 층 1개에 남기는 KV 데이터 크기를 구합니다. 키와 값 각각 $n_{\text{kv}} \times d_h$ 개의 숫자가 있고 각 숫자가 $b$ 바이트를 차지하므로 토큰당 메모리 $C_{\text{tok}}$ 는 다음과 같습니다.

    $$
    C_{\text{tok}} = 2 \cdot n_{\text{kv}} \cdot d_h \cdot b
    $$

    2단계로 문맥 길이가 $n$ 일 때 층 종류별로 저장하는 토큰 수를 곱합니다. 전역층 $L_G$ 개는 모두 $n$ 개 토큰을 전부 저장하고, 로컬층 $L_L$ 개는 링 버퍼 덕분에 문맥이 창을 넘어가더라도 최대 $w$ 개만 저장하므로 토큰 수가 $\min(n, w)$ 가 됩니다.

    $$
    \text{KV 캐시} = C_{\text{tok}} \cdot \big(L_G \cdot n + L_L \cdot \min(n, w)\big)
    $$

    3단계로 전부 전역층($L = L_G + L_L$)인 모델과 비교해 비율을 계산합니다. 문맥이 창보다 충분히 길어 $n \ge w$ 이면 $\min(n, w) = w$ 가 되므로 분자·분모를 $L \cdot n$ 으로 나눌 수 있습니다.

    $$
    \frac{\text{혼합 KV 캐시}}{\text{전체 전역 KV 캐시}} = \frac{L_G \cdot n + L_L \cdot w}{(L_G + L_L) \cdot n} = \frac{L_G}{L_G + L_L} + \frac{L_L}{L_G + L_L} \cdot \frac{w}{n}
    $$

    문맥 $n$ 이 $w$ 보다 훨씬 커지면(예: $w = 1{,}024$, $n = 131{,}072$ 이면 $w/n \approx 0.0078$) 둘째 항은 $0$ 에 가까워져 사라지고, 이 비율은 사실상 전역층의 비율 $\frac{L_G}{L_G + L_L}$(Gemma 3의 $5:1$ 구조에서는 약 $\frac{1}{6}$)으로 수렴합니다.

    직관적으로 긴 문맥에서는 로컬층의 캐시가 작은 상수로 굳어 버리기 때문에, 전체 캐시 크기의 증가 기울기는 오직 전역층의 개수만이 결정합니다.

    - **관련 기초 문서**: [3. KV 캐시, MQA, GQA](03-mqa-gqa.md), [1. 부동소수점 표현과 IEEE 754](../../math/numerical-analysis/01-floating-point.md)

### Gemma 2: 1 : 1, 창 4,096

Gemma 2 27B는 46층을 로컬과 전역으로 번갈아 쌓았습니다. KV 헤드 16개, $d_h = 128$, 창 4,096, 최대 문맥 8,192입니다.
층 하나, 토큰 하나의 KV는 $2 \times 16 \times 128 \times 2\ \text{B} = 8\ \text{KiB}$ 입니다.

- 46층 모두 전역: $46 \times 8\ \text{KiB} \times 8192 = 2.88\ \text{GiB}$
- 실제 (전역 23층 + 로컬 23층): $23 \times 8\ \text{KiB} \times (8192 + 4096) = 2.16\ \text{GiB}$

창이 최대 문맥의 절반이므로 절감은 25%에 그칩니다.

### Gemma 3: 5 : 1, 창 1,024

Gemma 3은 로컬층 5개마다 전역층 1개를 넣고, 창을 1,024로 줄였습니다. 27B는 62층이므로 전역 10층, 로컬 52층입니다. KV 헤드와 헤드 차원은 Gemma 2와 같습니다. 128K 토큰에서 계산합니다.

| 배치 | 전역층 | 로컬층 | 합계 |
| --- | --- | --- | --- |
| 62층 모두 전역 | 62GiB | 없음 | 62.0GiB |
| 1 : 1, 창 4,096 (Gemma 2 방식) | 31층 → 31GiB | 31층 × 4,096토큰 → 0.97GiB | 32.0GiB |
| 5 : 1, 창 1,024 (Gemma 3) | 10층 → 10GiB | 52층 × 1,024토큰 → 0.41GiB | 10.4GiB |

<figure markdown>
![Gemma 3 27B 모양에서 배치별 KV 캐시](images/attn-gemma-kv.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 6.</b> Gemma 3 27B 모양에서 배치별 KV 캐시</span>

로컬층의 캐시는 창 크기에서 멈춥니다. 긴 문맥에서는 전역층의 수가 전체 크기를 정합니다.
</figcaption>
</figure>

5 : 1 배치는 전부 전역일 때보다 KV 캐시를 약 1/6로 줄입니다. Gemma 3 보고서는 이 배치와 창 크기가 퍼플렉서티에 주는 영향이 작다고 보고했습니다.

### Gemma 4: 층 종류별로 다른 모양

Gemma 4 31B는 5 : 1 배치와 창 1,024를 유지하면서, 로컬층과 전역층의 헤드 모양을 다르게 정했습니다.

| 항목 | 로컬층 (50개) | 전역층 (10개) |
| --- | --- | --- |
| KV 헤드 × $d_h$ | 16 × 256 | 4 × 512 |
| 토큰 하나의 KV (층 하나) | 16KiB | 8KiB (키·값 따로 저장 시) |
| 128K 토큰에서 | $50 \times 16\ \text{KiB} \times 1024 = 0.8\ \text{GiB}$ | $10 \times 8\ \text{KiB} \times 131072 = 10\ \text{GiB}$ |

로컬층은 캐시가 창 크기에서 멈추므로 KV 헤드를 16개로 넉넉히 둡니다. 전역층은 캐시가 문맥에 비례하므로 KV 헤드를 4개로 줄이고, 헤드 차원을 512로 키웠습니다. 전역층은 [3장](03-mqa-gqa.md) 7절의 K=V도 씁니다.
합계는 128K 토큰에서 약 10.8GiB, 256K 토큰에서 약 20.8GiB입니다.
60층 모두를 로컬층 모양의 전역층으로 두었다면 128K 토큰에서 120GiB입니다.

기기용 E2B는 창 512에 로컬 4 : 전역 1이고, E4B는 창 512에 5 : 1입니다. 두 모델은 [3장](03-mqa-gqa.md) 6절의 층 간 KV 공유도 씁니다.

## 5. 층 종류별 위치 인코딩

로컬층은 최대 $w$ 토큰 거리만 다루고, 전역층은 문맥 전체 거리를 다룹니다. 따라서 Gemma는 층 종류마다 RoPE 설정을 다르게 둡니다.

| 모델 | 로컬층 | 전역층 |
| --- | --- | --- |
| Gemma 3 | 기저 $10^4$ | 기저 $10^6$, 위치를 8배 선형 보간 (32K → 128K) |
| Gemma 4 31B | 기저 $10^4$, 모든 차원 | 기저 $10^6$, 차원 쌍의 25%에만 적용 (p-RoPE) |

기저 주파수가 무엇이고 왜 키우는지는 [LLM 핵심 기법 1장](../llm-techniques/01-rope.md)에서, 선형 보간은 [2장](../llm-techniques/02-long-context.md)에서 다룹니다.

## 6. 슬라이딩 창은 정보를 잃는가

GLM-5 보고서는 이미 학습한 전체 어텐션 9B 모델을 효율 어텐션으로 바꿨습니다. 64K 문맥으로 190B 토큰을 이어 학습한 뒤 긴 문맥 성능을 비교했습니다.

| 방법 | 내용 | RULER 64K | RULER 128K |
| --- | --- | --- | --- |
| 전체 어텐션 | 원래 모델 | 85.35 | 75.28 |
| SWA 교차 | 전체층과 창층을 고정 간격으로 교차 | 65.94 | 44.93 |
| SWA 패턴 탐색 | 어느 층을 창으로 바꿀지 빔 탐색 (1 : 1, 창 4,096) | 83.72 | 69.59 |
| GDN | Gated DeltaNet으로 일부 층 대체 | 76.76 | 64.00 |
| SimpleGDN | 합성곱·게이트를 뺀 GDN | 81.76 | 67.03 |

<figure markdown>
![GLM-5 보고서의 효율 어텐션 비교](images/attn-glm-ablation.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 7.</b> GLM-5 보고서의 효율 어텐션 비교</span>

모든 대체 방법이 전체 어텐션보다 낮고, 128K에서 차이가 커집니다. 고정 간격 SWA 교차는 44.9로 가장 크게 떨어집니다.
</figcaption>
</figure>

두 가지를 읽을 수 있습니다.

1. **어느 층을 로컬로 바꾸는지가 중요합니다.** 같은 1 : 1 비율이어도 층을 골라 바꾸면 128K 점수가 44.9에서 69.6으로 올라갑니다.
2. **이미 학습된 모델을 짧게 고치는 것과 처음부터 학습하는 것은 다릅니다.** 이 실험은 전체 어텐션으로 학습한 모델을 이어 학습한 결과입니다. 처음부터 로컬·전역 구조로 학습한 Gemma 3의 설계를 평가하는 근거로 쓸 수는 없습니다.

GDN은 [7장](07-linear-attention.md)에서 다룹니다. GLM-5가 이 비교 뒤에 고른 희소 어텐션은 [6장](06-sparse-attention.md)에서 다룹니다.

## 정리

- 슬라이딩 창은 쿼리가 최근 $w$ 개 토큰만 보게 하는 마스크입니다. 로컬층의 KV 캐시는 $w$ 토큰분에서 멈춥니다.
- 로컬층 $L$ 개를 쌓으면 $L(w-1)+1$ 토큰까지 닿지만, 정보가 희석됩니다. 따라서 전역층을 섞습니다.
- 로컬층의 캐시는 링 버퍼로 구현합니다. 토큰 $t$ 는 슬롯 $t \bmod w$ 에 덮어씁니다.
- 긴 문맥의 KV 캐시는 전역층의 수가 정합니다. Gemma 3은 5 : 1 배치로 128K 토큰의 KV 캐시를 62GiB에서 10.4GiB로 줄였습니다.
- Gemma 4는 전역층의 KV 헤드 수를 줄이고 헤드 차원은 키웁니다. 층 종류마다 비용 구조에 맞는 모양을 씁니다.

## 참고 자료

- Beltagy et al., [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150), 2020.
- Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825), 2023.
- Gemma Team, [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118), 2024.
- Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786), 2025.
- GLM-5 Team, [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763), 2026.
- Gemma 4 31B [config.json](https://huggingface.co/google/gemma-4-31B/blob/main/config.json).
