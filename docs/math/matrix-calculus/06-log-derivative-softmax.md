---
title: 6. 로그-미분 트릭과 소프트맥스 미분
tags:
  - math
  - matrix-calculus
---

# 6. 로그-미분 트릭과 소프트맥스 미분

딥러닝의 마지막 층에는 거의 언제나 <strong>소프트맥스(softmax)</strong>가 자리합니다. 신경망이 내놓은 임의의 실수 점수(로짓, logit)를 합이 $1$인 확률 분포로 바꾸어 주기 때문입니다. 그런데 지수 함수 $e^{z_i}$ 를 그대로 쓰면 $z_i$ 가 조금만 커져도 부동소수점 오버플로우가 발생하고, 교차 엔트로피 손실과 결합해 연쇄 법칙을 적용할 때는 $K \times K$ 야코비안 전체가 등장해 식이 복잡해 보입니다. 다행히 **로그-합-지수(Log-Sum-Exp)** 항등식이 수치 안정성을 해결해 주고, 소프트맥스 야코비안의 대칭 구조 덕분에 교차 엔트로피의 기울기는 놀랍도록 단순한 $\mathbf{p} - \mathbf{y}$ 로 붕괴합니다. 나아가 확률 분포에서 샘플링한 결과의 기댓값을 미분해야 할 때는 <strong>로그-미분 트릭(log-derivative trick)</strong>이 이산적 샘플링 너머로 기울기를 통과시키는 다리가 됩니다.

!!! info "원문과 자료"
    - 교재 1: Terence Parr & Jeremy Howard, *The Matrix Calculus You Need For Deep Learning* ([arXiv:1802.01528](https://arxiv.org/pdf/1802.01528)), Section 4.4–4.6 (Softmax, Cross-Entropy, Vector Calculus)
    - 교재 2: Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong, *Mathematics for Machine Learning* ([mml-book.github.io](https://mml-book.github.io/)), Chapter 5 Vector Calculus

## 1. 로그-합-지수(Log-Sum-Exp) 함수와 수치 안정성

로짓 벡터 $\mathbf{z} = [z_1, \dots, z_K]^\top \in \mathbb{R}^K$ 가 주어졌을 때, **로그-합-지수(Log-Sum-Exp, LSE)** 함수는 다음과 같이 정의합니다.

$$
\operatorname{LSE}(\mathbf{z}) = \log \sum_{j=1}^{K} e^{z_j}
$$

이 함수는 이름 그대로 각 원소에 지수를 취하고 모두 더한 뒤 자연로그를 취한 것입니다. 직관적으로는 최댓값 함수 $\max_j z_j$ 의 **매끄러운 근사(smooth maximum)** 역할을 합니다.

### 최댓값 부등식과 이동 불변성

$m = \max_{j \in \{1, \dots, K\}} z_j$ 라고 두면 모든 $j$ 에 대해 $e^{z_j} \le e^m$ 이고, 적어도 하나의 $j$ 에 대해서는 $e^{z_j} = e^m$ 입니다. 따라서 다음 부등식이 항상 성립합니다.

$$
\max_j z_j \le \operatorname{LSE}(\mathbf{z}) \le \max_j z_j + \log K
$$

<figure markdown>
![두 로짓의 LSE 곡선과 최댓값 함수, 그리고 두 함수의 기울기](images/06-lse-smooth-max.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 로그-합-지수와 최댓값 함수 ($K = 2$)</span>

$z_2 = 0$ 으로 두고 $z_1$ 만 움직였습니다. LSE 는 $\max$ 와 $\max + \log 2$ 사이에 놓이고, 두 로짓이 같을 때 차이가 $\log 2 \approx 0.693$ 으로 가장 큽니다. 오른쪽은 $z_1$ 방향 기울기입니다. $\max$ 의 계단이 소프트맥스 확률 $p_1$ 의 매끄러운 곡선으로 바뀝니다.
</figcaption>
</figure>

또한 임의의 상수 $c \in \mathbb{R}$ 를 모든 로짓에 더해도 지수의 곱셈 규칙에 의해 상수 항이 로그 밖으로 빠져나옵니다.

$$
\operatorname{LSE}(\mathbf{z} + c\mathbf{1}) = \log \sum_{j=1}^{K} e^{z_j + c} = \log\!\left(e^c \sum_{j=1}^{K} e^{z_j}\right) = c + \operatorname{LSE}(\mathbf{z})
$$

여기서 $c = -m$ 을 선택하면 실제 구현에서 오버플로우와 언더플로우를 동시에 막는 핵심 트릭을 얻습니다.

$$
\operatorname{LSE}(\mathbf{z}) = m + \log \sum_{j=1}^{K} e^{z_j - m}, \qquad m = \max_{j} z_j
$$

이제 지수 안의 모든 값 $z_j - m$ 은 $0$ 이하이므로 $e^{z_j - m} \in (0, 1]$ 범위에 머물러 오버플로우가 절대 일어나지 않으며, 적어도 하나의 항은 $e^0 = 1$ 이므로 합이 $1$ 이상이 되어 $\log(0)$ 언더플로우도 피할 수 있습니다.

### LSE의 그래디언트와 헤시안

$\operatorname{LSE}(\mathbf{z})$ 를 $\mathbf{z}$ 로 미분하면 소프트맥스 벡터 $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$ 가 그대로 튀어나옵니다.

$$
\nabla_{\mathbf{z}} \operatorname{LSE}(\mathbf{z}) = \mathbf{p}, \qquad p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

한 번 더 미분한 헤시안 행렬 $\nabla_{\mathbf{z}}^2 \operatorname{LSE}(\mathbf{z})$ 는 다음과 같습니다.

$$
\nabla_{\mathbf{z}}^2 \operatorname{LSE}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top
$$

임의의 벡터 $\mathbf{v} \in \mathbb{R}^K$ 에 대해 $\mathbf{v}^\top (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top) \mathbf{v} = \sum_i p_i v_i^2 - (\sum_i p_i v_i)^2 = \operatorname{Var}_{i \sim \mathbf{p}}(v_i) \ge 0$ 이므로 헤시안은 항상 <strong>양의 준정부호(positive semidefinite)</strong>입니다. 따라서 [5장](05-hessian-taylor.md)의 2차 판정법과 [볼록 최적화](../convex-optimization/index.md)의 기준에 따라 $\operatorname{LSE}(\mathbf{z})$ 는 $\mathbb{R}^K$ 전체에서 <strong>볼록 함수(convex function)</strong>입니다.

??? note "수식 배경과 전개: 로그-합-지수의 그래디언트와 헤시안 유도"
    먼저 $i$번째 로짓 $z_i$ 에 대한 편미분부터 계산합니다. 여기서 $K$ 는 클래스 개수, $z_j$ 는 $j$번째 클래스의 로짓이며, $\log$ 는 자연로그($\ln$)입니다. 합성 함수 $u(\mathbf{z}) = \sum_{j=1}^{K} e^{z_j}$ 를 도입하면 $\operatorname{LSE}(\mathbf{z}) = \log u(\mathbf{z})$ 입니다.

    $$
    \frac{\partial \operatorname{LSE}(\mathbf{z})}{\partial z_i} = \frac{1}{u(\mathbf{z})} \frac{\partial u(\mathbf{z})}{\partial z_i}
    $$

    합 $u(\mathbf{z}) = e^{z_1} + \dots + e^{z_K}$ 에서 $z_i$ 에 의존하는 항은 오직 $e^{z_i}$ 하나뿐이므로 $\frac{\partial u}{\partial z_i} = e^{z_i}$ 입니다. 이를 대입하면 $i$번째 소프트맥스 확률 $p_i$ 가 나옵니다.

    $$
    \frac{\partial \operatorname{LSE}(\mathbf{z})}{\partial z_i} = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}} = p_i
    $$

    모든 성분 $i = 1, \dots, K$ 를 열벡터로 모으면 $\nabla_{\mathbf{z}} \operatorname{LSE}(\mathbf{z}) = \mathbf{p}$ 입니다.

    이제 헤시안의 $(i, k)$ 원소 $\frac{\partial^2 \operatorname{LSE}(\mathbf{z})}{\partial z_i \partial z_k} = \frac{\partial p_i}{\partial z_k}$ 를 구해 봅시다. $p_i = e^{z_i} / u(\mathbf{z})$ 에 몫의 미분법 $\left(\frac{f}{g}\right)' = \frac{f'g - fg'}{g^2}$ 을 적용합니다. 여기서 크로네커 델타 $\delta_{ik}$ ($\delta_{ik} = 1$ if $i = k$, else $0$)를 쓰면 $\frac{\partial e^{z_i}}{\partial z_k} = \delta_{ik} e^{z_i}$ 로 한 번에 적을 수 있습니다.

    $$
    \frac{\partial p_i}{\partial z_k} = \frac{(\delta_{ik} e^{z_i}) u(\mathbf{z}) - e^{z_i} e^{z_k}}{u(\mathbf{z})^2} = \delta_{ik} \frac{e^{z_i}}{u(\mathbf{z})} - \frac{e^{z_i}}{u(\mathbf{z})} \frac{e^{z_k}}{u(\mathbf{z})} = \delta_{ik} p_i - p_i p_k
    $$

    이 원소별 식을 행렬로 쓰면, $\delta_{ik} p_i$ 는 대각 성분이 $\mathbf{p}$ 인 대각 행렬 $\operatorname{diag}(\mathbf{p})$ 의 $(i, k)$ 원소이고, $p_i p_k$ 는 외적 행렬 $\mathbf{p}\mathbf{p}^\top$ 의 $(i, k)$ 원소입니다. 따라서 다음 행렬 항등식을 얻습니다.

    $$
    \nabla_{\mathbf{z}}^2 \operatorname{LSE}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top
    $$

---

## 2. 소프트맥스 함수와 야코비안 행렬

**소프트맥스(softmax)** 함수 $\mathbf{p} = \operatorname{softmax}(\mathbf{z}) : \mathbb{R}^K \to \mathbb{R}^K$ 는 각 성분이 다음과 같이 정의된 벡터 함수입니다.

$$
p_i(\mathbf{z}) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}} \qquad (i = 1, \dots, K)
$$

소프트맥스는 원소별 활성화 함수(ReLU, 시그모이드 등)와 달리 **출력 성분 $p_i$ 하나가 입력 벡터 $\mathbf{z}$ 의 모든 성분 $z_1, \dots, z_K$ 에 의존**합니다. 분모 $\sum_{j=1}^K e^{z_j}$ 를 공유하기 때문입니다. 따라서 [4장](04-matrix-derivatives.md)의 원소별 함수처럼 야코비안이 대각 행렬이 되지 않고, **모든 성분이 0이 아닌 꽉 찬(dense) $K \times K$ 야코비안 행렬**이 됩니다.

[2장](02-vector-jacobian.md)의 분자 배치(numerator layout) 정의에 따라 소프트맥스 야코비안 $J_{\operatorname{softmax}}(\mathbf{z}) = \frac{\partial \mathbf{p}}{\partial \mathbf{z}} \in \mathbb{R}^{K \times K}$ 의 $(i, k)$ 성분은 $\frac{\partial p_i}{\partial z_k}$ 이며, 두 경우로 나뉩니다.

$$
\frac{\partial p_i}{\partial z_k} = \begin{cases} p_i (1 - p_i) & (i = k) \\ -p_i p_k & (i \neq k) \end{cases}
$$

이를 행렬 전체로 묶으면 앞 절에서 본 $\operatorname{LSE}$ 의 헤시안과 완전히 동일한 식이 됩니다(이는 $\mathbf{p} = \nabla_{\mathbf{z}} \operatorname{LSE}(\mathbf{z})$ 이므로 당연한 결과입니다).

$$
J_{\operatorname{softmax}}(\mathbf{z}) = \frac{\partial \mathbf{p}}{\partial \mathbf{z}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top
$$

### 소프트맥스 야코비안의 3가지 구조적 성질

1. **대칭성**: $\operatorname{diag}(\mathbf{p})$ 와 $\mathbf{p}\mathbf{p}^\top$ 모두 대칭 행렬이므로 $J_{\operatorname{softmax}}^\top = J_{\operatorname{softmax}}$ 입니다. 따라서 역전파 시 $J^\top \mathbf{g}$ 와 $J \mathbf{g}$ 가 같습니다.
2. **행 합과 열 합이 $0$ (계수 부족, rank $K - 1$)**: 모든 입력 $\mathbf{z}$ 에 대해 $\sum_{i=1}^K p_i = 1$ 이므로 상수 $1$ 을 미분하면 $0$ 입니다. 즉 $\mathbf{1}^\top J_{\operatorname{softmax}} = \mathbf{0}^\top$ 이며, 대칭성에 의해 $J_{\operatorname{softmax}} \mathbf{1} = \mathbf{0}$ 도 성립합니다. 이는 로짓 전체에 같은 상수 $c$ 를 더해도 확률이 변하지 않는 이동 불변성 $\operatorname{softmax}(\mathbf{z} + c\mathbf{1}) = \operatorname{softmax}(\mathbf{z})$ 의 미분 형태입니다.
3. **수치적 안정 계산**: 실제 코드에서는 분모의 오버플로우를 막기 위해 $\mathbf{z}$ 대신 $\mathbf{z} - m\mathbf{1}$ ($m = \max_j z_j$) 을 대입해 $\mathbf{p}$ 를 계산합니다. 상수 이동은 소프트맥스 출력과 야코비안을 전혀 바꾸지 않습니다.

??? note "수식 배경과 전개: 몫의 미분법으로 소프트맥스 야코비안의 두 경우 유도하기"
    분모를 $S = \sum_{j=1}^{K} e^{z_j}$ 라고 두고, $\mathbf{p}$ 의 $i$번째 성분 $p_i = \frac{e^{z_i}}{S}$ 를 입력의 $k$번째 성분 $z_k$ 로 직접 편미분해 봅시다.

    **경우 1: $i = k$ (대각 원소)**

    분자 $e^{z_i}$ 와 분모 $S$ 모두 $z_i$ 에 의존합니다. $\frac{\partial e^{z_i}}{\partial z_i} = e^{z_i}$ 이고 $\frac{\partial S}{\partial z_i} = e^{z_i}$ 이므로 몫의 미분법을 적용합니다.

    $$
    \frac{\partial p_i}{\partial z_i} = \frac{e^{z_i} S - e^{z_i} e^{z_i}}{S^2} = \frac{e^{z_i}}{S} \cdot \frac{S - e^{z_i}}{S} = p_i (1 - p_i)
    $$

    **경우 2: $i \neq k$ (비대각 원소)**

    분자 $e^{z_i}$ 는 $z_k$ 와 무관하므로 $\frac{\partial e^{z_i}}{\partial z_k} = 0$ 입니다. 분모는 $\frac{\partial S}{\partial z_k} = e^{z_k}$ 입니다.

    $$
    \frac{\partial p_i}{\partial z_k} = \frac{0 \cdot S - e^{z_i} e^{z_k}}{S^2} = -\frac{e^{z_i}}{S} \cdot \frac{e^{z_k}}{S} = -p_i p_k
    $$

    **두 경우의 통합**: 크로네커 델타 $\delta_{ik}$ 를 이용하면 두 식을 하나의 식으로 합칠 수 있습니다.

    $$
    \frac{\partial p_i}{\partial z_k} = p_i (\delta_{ik} - p_k) = p_i \delta_{ik} - p_i p_k
    $$

    여기서 $p_i \delta_{ik}$ 는 대각선에만 $p_i$ 가 놓인 $\operatorname{diag}(\mathbf{p})$ 이고, $p_i p_k$ 는 열벡터 $\mathbf{p}$ 와 행벡터 $\mathbf{p}^\top$ 의 외적 $\mathbf{p}\mathbf{p}^\top$ 의 $(i, k)$ 성분입니다. 또한 역전파에서 상류 기울기 $\mathbf{g} \in \mathbb{R}^K$ 가 들어올 때의 벡터-야코비안 곱(VJP)은 $K \times K$ 행렬을 실제로 만들지 않고도 다음과 같이 $O(K)$ 연산으로 계산됩니다.

    $$
    \left(J_{\operatorname{softmax}}^\top \mathbf{g}\right)_k = \sum_{i=1}^{K} p_i (\delta_{ik} - p_k) g_i = p_k g_k - p_k \sum_{i=1}^{K} p_i g_i = p_k \left(g_k - \mathbf{p}^\top \mathbf{g}\right)
    $$

    벡터 형태로 적으면 다음과 같으며, 7장의 어텐션 역전파에서도 그대로 쓰입니다.

    $$
    J_{\operatorname{softmax}}(\mathbf{z})^\top \mathbf{g} = \mathbf{p} \odot \left(\mathbf{g} - (\mathbf{p}^\top \mathbf{g})\mathbf{1}\right)
    $$

---

## 3. 교차 엔트로피 손실과 $\mathbf{p} - \mathbf{y}$ 기울기

다중 클래스 분류에서 정답 분포(보통 원-핫 벡터)를 $\mathbf{y} \in \mathbb{R}^K$ ($\sum_{i=1}^K y_i = 1, y_i \ge 0$)라 하면, 소프트맥스 출력 $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$ 에 대한 <strong>교차 엔트로피 손실(cross-entropy loss)</strong>은 다음과 같습니다.

$$
L(\mathbf{z}, \mathbf{y}) = -\sum_{i=1}^{K} y_i \log p_i
$$

만약 소프트맥스층과 교차 엔트로피 손실층을 따로 떼어 역전파를 계산하면, $\nabla_{\mathbf{p}} L$ 은 $-y_i / p_i$ 를 원소로 가지므로 $p_i \approx 0$ 일 때 나눗셈 폭발이 일어날 위험이 있습니다. 반면 두 식을 하나로 합쳐 $\mathbf{z}$ 에 대해 직접 정리하면 지수, 로그, 나눗셈이 모두 상쇄됩니다.

먼저 $\log p_i = z_i - \operatorname{LSE}(\mathbf{z})$ 를 대입하고 $\sum_{i=1}^K y_i = 1$ 을 이용합니다.

$$
L(\mathbf{z}, \mathbf{y}) = -\sum_{i=1}^{K} y_i \left(z_i - \operatorname{LSE}(\mathbf{z})\right) = \operatorname{LSE}(\mathbf{z}) - \mathbf{y}^\top \mathbf{z}
$$

이제 1절에서 구한 $\nabla_{\mathbf{z}} \operatorname{LSE}(\mathbf{z}) = \mathbf{p}$ 를 바로 적용하면 로짓에 대한 기울기를 한 줄에 얻습니다.

$$
\nabla_{\mathbf{z}} L(\mathbf{z}, \mathbf{y}) = \mathbf{p} - \mathbf{y}
$$

이 식은 딥러닝에서 가장 깔끔하고 중요한 미분 결과 중 하나입니다. 예측 확률 $\mathbf{p}$ 와 정답 분포 $\mathbf{y}$ 의 단순한 뺄셈이므로, 기울기의 각 성분은 항상 $[-1, 1]$ 사이에 유계(bounded)이며 $p_i$ 로 나누는 불안정한 연산이 전혀 필요하지 않습니다. PyTorch의 `F.cross_entropy` 가 내부적으로 `log_softmax` 와 `nll_loss` 를 합쳐서 계산하는 이유가 바로 이 수식 때문입니다.

??? note "수식 배경과 전개: 연쇄 법칙으로 $\mathbf{p} - \mathbf{y}$ 유도하기"
    $\operatorname{LSE}$ 항등식을 쓰지 않고 [3장](03-chain-rule-backprop.md)의 연쇄 법칙과 2절의 소프트맥스 야코비안을 직접 결합해도 똑같은 결과를 얻습니다.

    먼저 손실 $L = -\sum_{i=1}^{K} y_i \log p_i$ 를 확률 $p_i$ 에 대해 미분하면 상류 기울기 벡터 $\mathbf{g}_{\mathbf{p}} = \nabla_{\mathbf{p}} L$ 의 $i$번째 성분은 다음과 같습니다.

    $$
    g_i = \frac{\partial L}{\partial p_i} = -\frac{y_i}{p_i}
    $$

    여기에 2절에서 유도한 소프트맥스 VJP 공식 $\left(J_{\operatorname{softmax}}^\top \mathbf{g}_{\mathbf{p}}\right)_k = p_k \left(g_k - \sum_{i=1}^{K} p_i g_i\right)$ 를 대입합니다.

    $$
    \frac{\partial L}{\partial z_k} = p_k \left(-\frac{y_k}{p_k} - \sum_{i=1}^{K} p_i \left(-\frac{y_i}{p_i}\right)\right)
    $$

    분자·분모의 $p_k$ 와 $p_i$ 가 정확히 약분됩니다.

    $$
    \frac{\partial L}{\partial z_k} = p_k \left(-\frac{y_k}{p_k} + \sum_{i=1}^{K} y_i\right) = -y_k + p_k \sum_{i=1}^{K} y_i
    $$

    정답 분포 $\mathbf{y}$ 의 합은 $\sum_{i=1}^{K} y_i = 1$ 이므로 결국 다음을 얻습니다.

    $$
    \frac{\partial L}{\partial z_k} = p_k - y_k \quad \Longrightarrow \quad \nabla_{\mathbf{z}} L = \mathbf{p} - \mathbf{y}
    $$

    앞에서는 $1/p_i$ 가 등장해 불안정해 보였지만, 소프트맥스 야코비안의 앞자리 $p_k$ 와 곱해지면서 분모가 깨끗하게 사라졌습니다.

### 수치 예제 1: 3-클래스 분류의 소프트맥스·야코비안·교차 엔트로피 기울기

$3$개 클래스에 대해 신경망이 출력한 로짓이 $\mathbf{z} = [2.0, 1.0, 0.1]^\top$ 이고, 실제 정답은 2번 클래스($\mathbf{y} = [0, 1, 0]^\top$)라고 합시다.

**1단계: 수치 안정화된 LSE와 소프트맥스 확률 계산**

최댓값 $m = \max(2.0, 1.0, 0.1) = 2.0$ 을 각 원소에서 뺍니다.

$$
\mathbf{z} - m\mathbf{1} = [0.0,\; -1.0,\; -1.9]^\top
$$

지수를 취하면 $e^{0} = 1$, $e^{-1.0} \approx 0.3679$, $e^{-1.9} \approx 0.1496$ 이며, 합은 $S = 1 + 0.3679 + 0.1496 = 1.5174$ 입니다. 따라서 로그-합-지수와 확률 벡터 $\mathbf{p}$ 는 다음과 같습니다.

$$
\operatorname{LSE}(\mathbf{z}) = 2.0 + \log(1.5174) \approx 2.4170
$$

$$
\mathbf{p} = \frac{1}{1.5174} \begin{bmatrix} 1.0000 \\ 0.3679 \\ 0.1496 \end{bmatrix} \approx \begin{bmatrix} 0.6590 \\ 0.2424 \\ 0.0986 \end{bmatrix}
$$

**2단계: 소프트맥스 야코비안 행렬 확인**

$J_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 에 $\mathbf{p}$ 를 대입하면 다음과 같습니다.

- 대각 원소: $J_{11} = 0.6590(1 - 0.6590) \approx 0.2247$, $J_{22} \approx 0.1837$, $J_{33} \approx 0.0889$
- 비대각 원소: $J_{12} = -0.6590 \times 0.2424 \approx -0.1598$, $J_{13} \approx -0.0650$, $J_{23} \approx -0.0239$

$$
J_{\operatorname{softmax}}(\mathbf{z}) \approx \begin{bmatrix}
0.2247 & -0.1598 & -0.0650 \\
-0.1598 & 0.1837 & -0.0239 \\
-0.0650 & -0.0239 & 0.0889
\end{bmatrix}
$$

각 행과 각 열의 합을 구해 보면 모두 $0$ 이 됨을 확인할 수 있습니다.

**3단계: 교차 엔트로피 손실과 로짓 기울기**

$$
L(\mathbf{z}, \mathbf{y}) = \operatorname{LSE}(\mathbf{z}) - \mathbf{y}^\top \mathbf{z} = 2.4170 - 1.0 = 1.4170 \quad (= -\log 0.2424)
$$

$$
\nabla_{\mathbf{z}} L = \mathbf{p} - \mathbf{y} \approx \begin{bmatrix} 0.6590 \\ 0.2424 \\ 0.0986 \end{bmatrix} - \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.6590 \\ -0.7576 \\ 0.0986 \end{bmatrix}
$$

경사 하강법 갱신 $\mathbf{z} \leftarrow \mathbf{z} - \eta \nabla_{\mathbf{z}} L$ 을 적용하면, 정답 클래스(2번)의 로짓 $z_2$ 는 $+0.7576\eta$ 만큼 커지고, 오답 클래스(1번, 3번)의 로짓 $z_1, z_3$ 는 각각 $-0.6590\eta, -0.0986\eta$ 만큼 작아집니다. 또한 기울기 세 성분의 합이 $0.6590 - 0.7576 + 0.0986 = 0$ 임도 바로 확인할 수 있습니다.

---

## 4. 로그-미분 트릭 (Log-Derivative Trick)

앞의 문제들은 입력에서 출력까지가 결정론적이고 미분 가능한 함수였습니다. 그런데 강화 학습이나 변분 추론에서는 파라미터 $\theta$ 로 정의된 확률 분포 $p_\theta(x)$ 로부터 표본 $x$ 를 뽑아 보상(또는 비용) $f(x)$ 를 관측할 때, 그 기댓값의 기울기를 구해야 합니다.

$$
\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{x \sim p_\theta(x)} [f(x)]
$$

여기서 $x$ 는 이산 확률 변수이거나(예: 언어 모델이 뽑은 다음 토큰), $f(x)$ 가 미분 불가능한 블랙박스 보상(예: 코드 컴파일 성공 여부 $0/1$)일 수 있습니다. 따라서 $f(x)$ 안으로 $\nabla_\theta$ 를 통과시키는 일반 연쇄 법칙은 사용할 수 없습니다. 대신 미분 연산이 확률 밀도(또는 확률 질량) $p_\theta(x)$ 쪽에 걸리게 됩니다.

$$
\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] = \sum_x \left(\nabla_\theta p_\theta(x)\right) f(x)
$$

이 식의 문제는 $\sum_x (\nabla_\theta p_\theta(x)) f(x)$ 가 더 이상 $p_\theta$ 에 대한 **기댓값 형태가 아니어서** 몬테카를로 샘플링으로 근사할 수 없다는 점입니다. 이때 로그 함수의 도함수 항등식 $(\log g)' = g' / g$ 를 거꾸로 쓴 <strong>로그-미분 트릭(log-derivative trick)</strong>이 핵심 역할을 합니다.

$$
\nabla_\theta p_\theta(x) = p_\theta(x) \nabla_\theta \log p_\theta(x) \qquad \left(p_\theta(x) > 0\right)
$$

이를 기댓값 식에 대입하면 다시 $p_\theta(x)$ 에 대한 기댓값으로 돌아옵니다.

$$
\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] = \sum_x p_\theta(x) \, f(x) \nabla_\theta \log p_\theta(x) = \mathbb{E}_{x \sim p_\theta}\!\left[f(x) \nabla_\theta \log p_\theta(x)\right]
$$

연속 확률 변수에서도 합 $\sum_x$ 을 적분 $\int \cdot\, dx$ 로 바꾸면 동일한 공식이 성립합니다. 여기서 $\nabla_\theta \log p_\theta(x)$ 를 통계학에서는 <strong>스코어 함수(score function)</strong>라고 부르며, 이 추정기를 **스코어 함수 추정기(score function estimator)** 또는 강화 학습에서 **REINFORCE** 기울기라고 합니다.

### 왜 로그를 취하는 것이 강력한가?

1. **표본 평균으로 불편 추정 가능**: $x^{(1)}, \dots, x^{(M)} \sim p_\theta$ 를 뽑아 $\frac{1}{M} \sum_{m=1}^M f(x^{(m)}) \nabla_\theta \log p_\theta(x^{(m)})$ 를 계산하면 $\nabla_\theta J(\theta)$ 의 <strong>불편 추정량(unbiased estimator)</strong>이 됩니다. $f(x)$ 를 미분할 필요가 전혀 없습니다.
2. **곱셈이 덧셈으로 분해**: 길이 $T$ 인 시퀀스 $\tau = (a_1, \dots, a_T)$ 의 확률 $p_\theta(\tau) = \prod_{t=1}^T p_\theta(a_t \mid a_{<t})$ 는 로그를 취하면 $\sum_{t=1}^T \log p_\theta(a_t \mid a_{<t})$ 로 쪼개져 역전파가 각 시점의 합으로 깔끔하게 계산됩니다.
3. **기준선(Baseline)을 통한 분산 감소**: 스코어 함수의 기댓값은 항상 $\mathbf{0}$ 이므로, 임의의 상수(또는 $x$ 에 무관한 함수) $b$ 를 $f(x)$ 에서 빼주어도 기댓값은 바뀌지 않습니다.

$$
\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] = \mathbb{E}_{x \sim p_\theta}\!\left[(f(x) - b) \nabla_\theta \log p_\theta(x)\right]
$$

$b$ 를 평균 보상 근처로 잡으면 $f(x) - b$ 의 크기가 줄어들어 추정량의 분산이 크게 감소합니다.

??? note "수식 배경과 전개: 로그-미분 트릭과 기준선(Baseline)의 불편성 증명"
    연속 확률 분포 $p_\theta(x)$ 에서 미분과 적분의 순서를 바꿀 수 있는 정칙 조건(regularity condition)이 성립한다고 가정합니다(이산 분포에서는 유한 합이므로 항상 성립합니다). 기댓값의 정의에서 출발해 단계별로 전개해 봅시다.

    $$
    \nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] = \nabla_\theta \int p_\theta(x) f(x)\, dx = \int \left(\nabla_\theta p_\theta(x)\right) f(x)\, dx
    $$

    여기서 $f(x)$ 는 $\theta$ 에 직접 의존하지 않으므로 $\nabla_\theta$ 가 $p_\theta(x)$ 에만 걸립니다. 이제 $p_\theta(x) > 0$ 인 영역에서 $\frac{p_\theta(x)}{p_\theta(x)} = 1$ 을 곱하고, 연쇄 법칙 $\nabla_\theta \log p_\theta(x) = \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}$ 를 역으로 적용합니다.

    $$
    \int \left(\nabla_\theta p_\theta(x)\right) f(x)\, dx = \int p_\theta(x) \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)} f(x)\, dx = \int p_\theta(x) f(x) \nabla_\theta \log p_\theta(x)\, dx = \mathbb{E}_{x \sim p_\theta}\!\left[f(x) \nabla_\theta \log p_\theta(x)\right]
    $$

    다음으로 기준선 $b$ 를 빼도 기댓값이 변하지 않는 이유를 증명해 봅시다. 선형성에 의해 $\mathbb{E}[(f(x) - b)\nabla_\theta \log p_\theta(x)] = \mathbb{E}[f(x)\nabla_\theta \log p_\theta(x)] - b\,\mathbb{E}[\nabla_\theta \log p_\theta(x)]$ 입니다. 두 번째 항이 $0$ 임을 보이면 됩니다.

    $$
    \mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta \log p_\theta(x)\right] = \int p_\theta(x) \frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}\, dx = \int \nabla_\theta p_\theta(x)\, dx = \nabla_\theta \int p_\theta(x)\, dx
    $$

    확률 밀도 함수의 전체 적분은 파라미터 $\theta$ 가 무엇이든 항상 $1$ 이므로, 상수 $1$ 을 $\theta$ 로 미분하면 $\mathbf{0}$ 이 됩니다.

    $$
    \nabla_\theta \int p_\theta(x)\, dx = \nabla_\theta (1) = \mathbf{0}
    $$

    따라서 $\mathbb{E}_{x \sim p_\theta}[b \nabla_\theta \log p_\theta(x)] = \mathbf{0}$ 이고, 어떤 기준선 $b$ 를 사용하든 기울기 추정량의 기댓값은 정확히 보존됩니다.

### 수치 예제 2: 2-행동 소프트맥스 정책에서 로그-미분 트릭 검증

두 행동 $a_1, a_2$ 를 선택하는 소프트맥스 정책 $\pi_\theta = \operatorname{softmax}(\theta)$ 가 있고, 현재 파라미터가 $\theta = [1.0, 0.0]^\top$ 이며 보상이 $R(a_1) = 2$, $R(a_2) = 0$ 이라고 합시다.

**1단계: 정확한 기댓값의 직접 미분**

현재 정책 확률은 다음과 같습니다.

$$
\pi_\theta(a_1) = \frac{e^1}{e^1 + e^0} \approx 0.7311, \qquad \pi_\theta(a_2) = \frac{e^0}{e^1 + e^0} \approx 0.2689
$$

기대 보상은 $J(\theta) = \pi_\theta(a_1) \cdot 2 + \pi_\theta(a_2) \cdot 0 = 2 \pi_\theta(a_1) \approx 1.4621$ 입니다. 2절의 소프트맥스 야코비안을 써서 직접 미분하면 정확한 기울기를 얻습니다.

$$
\nabla_\theta J(\theta) = 2 \begin{bmatrix} \pi_\theta(a_1)(1 - \pi_\theta(a_1)) \\ -\pi_\theta(a_1)\pi_\theta(a_2) \end{bmatrix} \approx 2 \begin{bmatrix} 0.7311 \times 0.2689 \\ -0.7311 \times 0.2689 \end{bmatrix} \approx \begin{bmatrix} 0.3932 \\ -0.3932 \end{bmatrix}
$$

**2단계: 로그-미분 트릭으로 계산**

3절의 교차 엔트로피 기울기($\mathbf{p} - \mathbf{y}$)에 부호를 뒤집으면 원-핫 정답 $\mathbf{e}_a$ 에 대한 로그 확률 기울기를 바로 얻습니다.

$$
\nabla_\theta \log \pi_\theta(a) = \mathbf{e}_a - \pi_\theta
$$

- $a = a_1$ 일 때: $\nabla_\theta \log \pi_\theta(a_1) = [1, 0]^\top - [0.7311, 0.2689]^\top = [0.2689, -0.2689]^\top$
- $a = a_2$ 일 때: $\nabla_\theta \log \pi_\theta(a_2) = [0, 1]^\top - [0.7311, 0.2689]^\top = [-0.7311, 0.7311]^\top$

이제 $\mathbb{E}_{a \sim \pi_\theta}[R(a) \nabla_\theta \log \pi_\theta(a)]$ 를 계산합니다.

$$
\pi_\theta(a_1) \cdot 2 \cdot \begin{bmatrix} 0.2689 \\ -0.2689 \end{bmatrix} + \pi_\theta(a_2) \cdot 0 \cdot \begin{bmatrix} -0.7311 \\ 0.7311 \end{bmatrix} = 0.7311 \times 2 \times \begin{bmatrix} 0.2689 \\ -0.2689 \end{bmatrix} \approx \begin{bmatrix} 0.3932 \\ -0.3932 \end{bmatrix}
$$

직접 미분한 정확한 기울기와 소수점 아래까지 완벽히 일치합니다. 만약 기준선 $b = \mathbb{E}[R] \approx 1.4621$ 을 빼고 계산해 보아도 $(2 - 1.4621)(0.7311) + (0 - 1.4621)(0.2689)$ 에서 $a_1, a_2$ 항이 각각 $0.3932 \times [0.2689, -0.2689]^\top$ 과 $0.3932 \times [0.7311, -0.7311]^\top$ 꼴로 합쳐져 여전히 $[0.3932, -0.3932]^\top$ 이 나옵니다.

<figure markdown>
![표본 수에 따라 스코어 함수 추정값이 정확한 기울기로 모이는 모습](images/06-score-estimator-convergence.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 스코어 함수 추정값의 수렴</span>

예제 2의 정책에서 행동을 $M$ 번 뽑아 $R(a)\nabla_\theta \log \pi_\theta(a)$ 의 첫 성분을 평균했습니다. 표본 하나의 값은 약 $0.538$ 또는 $0$ 뿐입니다. 독립 실행 6회 모두 직접 미분한 값 $0.3932$ 로 모입니다. 흩어진 폭은 표준오차 $0.239/\sqrt{M}$ 을 따라 줄어듭니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **소프트맥스 회귀와 다중 분류**: [선형 분류와 소프트맥스 회귀](../../ai/d2l/02-linear-classification.md)에서 배우는 분류 모델의 역전파 출발점이 바로 $\nabla_{\mathbf{z}} L = \mathbf{p} - \mathbf{y}$ 입니다. [정보 이론](../information-theory/index.md)의 쿨백-라이블러 발산(KL divergence)을 최소화하는 문제 역시 정답 분포의 엔트로피가 상수이므로 동일한 기울기를 가집니다.
- **로짓 안정화와 어텐션 포화 방지**: [정규화와 로짓 안정화](../../ai/llm-techniques/03-normalization.md)에서 다루듯, 로짓이 지나치게 커지면 소프트맥스가 원-핫 벡터에 가까워지며 야코비안 $\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 이 $\mathbf{0}$ 으로 붕괴(gradient vanishing)합니다. 이 현상은 어텐션 가중치와 언어 모델 출력층 모두에서 학습 불안정의 원인이 됩니다.
- **강화 학습과 LLM 사후 학습(RLHF, GRPO)**: [정책 근사](../../ai/rl/11-policy-gradient.md)의 정책 그래디언트 정리와 REINFORCE, [선호 학습과 RLHF](../../ai/rl/14-preference-rlhf.md), 그리고 [검증 가능한 보상의 강화 학습(RLVR/GRPO)](../../ai/rl/15-rlvr-grpo.md)은 모두 이 장의 로그-미분 트릭 $\mathbb{E}[(R - b) \nabla_\theta \log \pi_\theta]$ 에 기반합니다. 특히 GRPO는 별도의 가치 망 없이 같은 프롬프트에서 뽑은 응답 그룹의 평균 보상을 기준선 $b$ 로 삼아 분산을 줄입니다.
- **확률론과의 접점**: [확률론](../probability/index.md)의 최대우도추정(MLE)에서 로그 우도를 미분할 때 등장하는 피셔 정보 행렬(Fisher information matrix)은 스코어 함수 $\nabla_\theta \log p_\theta(x)$ 의 공분산 행렬 $\mathbb{E}[(\nabla_\theta \log p_\theta)(\nabla_\theta \log p_\theta)^\top]$ 으로 정의됩니다.

---

## 정리

| 개념 | 핵심 수식 | 성질과 실무 의의 |
| :--- | :--- | :--- |
| 로그-합-지수(LSE) | $\operatorname{LSE}(\mathbf{z}) = m + \log \sum_j e^{z_j - m}$ | 매끄러운 최댓값, 볼록 함수, $\nabla_{\mathbf{z}} \operatorname{LSE} = \mathbf{p}$ |
| 소프트맥스 야코비안 | $J_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | 대칭, 양의 준정부호, $J\mathbf{1} = \mathbf{0}$ (이동 불변) |
| 소프트맥스 VJP | $J_{\operatorname{softmax}}^\top \mathbf{g} = \mathbf{p} \odot (\mathbf{g} - (\mathbf{p}^\top \mathbf{g})\mathbf{1})$ | $K \times K$ 행렬 없이 $O(K)$ 역전파 가능 |
| 교차 엔트로피 기울기 | $\nabla_{\mathbf{z}} L = \mathbf{p} - \mathbf{y}$ | $1/p_i$ 나눗셈 제거, $[-1, 1]$ 유계 기울기 |
| 로그-미분 트릭 | $\nabla_\theta \mathbb{E}_{p_\theta}[f] = \mathbb{E}_{p_\theta}[(f - b)\nabla_\theta \log p_\theta]$ | 이산 샘플링·비미분 보상에서도 불편 기울기 추정 |

- 앞 장의 곡률과 볼록성 판정은 [5. 헤시안 행렬과 2차 테일러 근사](05-hessian-taylor.md)에서 확인할 수 있습니다.
- 다음 장인 [7. 자동 미분과 딥러닝 적용](07-autodiff-deep-learning.md)에서는 지금까지 유도한 야코비안과 VJP 공식을 정방향·역방향 자동 미분 엔진으로 통합하고, 선형층·RNN·어텐션의 기울기 흐름을 추적합니다.
- 책 전체 목차는 [다변수 미적분과 행렬 미분 개요](index.md)로 돌아가 확인할 수 있습니다.
