---
title: 9. 생존 분석과 EM 알고리즘 (Survival Analysis and the EM Algorithm)
tags:
  - math
  - statistics
  - statistical-inference
  - survival-analysis
  - kaplan-meier
  - cox-model
  - em-algorithm
---

# 9. 생존 분석과 EM 알고리즘

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 9 (p. 131–154)
    - 핵심 주제: 위험률(hazard rate), 카플란–마이어(Kaplan–Meier) 추정량, 로그순위 검정(log-rank test), 콕스 비례위험 모형(Cox model), EM 알고리즘

의학 임상시험이나 보험 수리 데이터에서는 연구 종료나 중도 이탈 때문에 사건 발생 시점을 끝까지 보지 못하는 <strong>중도절단(censoring)</strong>이 빈번합니다. 생존 분석은 이 불완전한 시간 데이터를 편향 없이 다루는 방법론입니다. 9장 후반부에서는 생존 분석을 포함한 결측 데이터 문제 전반을 해결하는 일반 알고리즘인 EM 알고리즘을 다룹니다.

<figure markdown>
![9장: 카플란–마이어 생존 곡선과 EM 알고리즘](images/ch09-km-and-em.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 카플란–마이어 생존 곡선과 EM 알고리즘의 반복 구조.</span>

왼쪽은 두 치료군(`Arm A`, `Arm B`)의 계단형 생존 곡선과 중도절단 시점(`+`)을 보여 줍니다. 오른쪽은 E-단계와 M-단계를 번갈아 수행하며 관측 우도를 단조 증가시키는 EM 알고리즘의 순환 구조입니다.
</figcaption>
</figure>

---

## 9.1 생명표와 위험률 (Life Tables and Hazard Rates)

2010년 미국 남성 생명표에서 나이 $i$에 해당하는 가입자 $n_i$명 중 사망자 수 $y_i$의 비율 $\hat{h}_i = y_i / n_i$를 조건부 사망 확률인 <strong>위험률(hazard rate)</strong>이라 합니다. $30$세 남성이 $j$세를 넘겨 생존할 확률은 각 나이 구간의 조건부 생존 확률을 곱해 얻습니다($\hat{S}_{30, 59} = 0.893$, $\hat{S}_{30, 80} = 0.506$).

$$
\hat{S}_{30, j} = \prod_{k=30}^j \left(1 - \hat{h}_k\right)
$$

연속 시간 $T$에서 생존 함수 $S(t) = \Pr\{T \ge t\} = \int_t^\infty f(x)\,dx$와 위험률 함수 $h(t) = f(t) / S(t)$ 사이에는 다음 항등식이 성립합니다.

$$
S(t) = \exp\left\{-\int_0^t h(x)\,dx\right\}
$$

??? note "수식 배경과 전개: 생존 함수 $S(t)$ 와 누적 위험률의 지수 관계 유도"

    - **기호와 배경**: $\prod_{k=30}^j$ 는 $k=30$ 부터 $j$ 까지 차례로 곱한다는 기호(곱셈 버전의 $\sum$)이고, $\hat{h}_k$ 는 나이 $k$ 구간에서 생존자 중 사망하는 비율(조건부 위험률)입니다. 연속 시간에서 $T$ 는 사망(사건 발생) 시점 확률변수, $\Pr\{T \ge t\}$ 는 $t$ 시점까지 살아 있을 확률인 생존 함수 $S(t)$ 이며, $f(t)$ 는 사건 시점의 확률밀도함수입니다. $\int_0^t h(x)\,dx$ 는 $0$ 부터 $t$ 까지 순간 위험률 $h(x)$ 를 모두 누적해 더한 적분이고, $\exp(u) = e^u$ 는 자연상수 $e$ 의 거듭제곱입니다. 순간 사망 위험 $h(t)$ 를 알 때 어떻게 전체 생존 확률 $S(t)$ 를 복원하는지 미적분으로 유도합니다.

    - **단계별 전개**:

    1. **생존 함수의 미분과 확률밀도**: $S(t) = \int_t^\infty f(x)\,dx$ 의 적분 아래끝이 $t$ 이므로 미적분학의 기본정리에 의해 $t$ 로 미분하면 부호가 반대로 나옵니다.

    $$
    S'(t) = \frac{d}{dt}\int_t^\infty f(x)\,dx = -f(t)
    $$

    2. **위험률 $h(t)$ 를 로그 미분으로 표현**: $h(t) = \frac{f(t)}{S(t)}$ 에 $f(t) = -S'(t)$ 를 대입하고, 합성함수 미분법 $\frac{d}{dt}\log S(t) = \frac{S'(t)}{S(t)}$ 을 적용합니다.

    $$
    h(t) = -\frac{S'(t)}{S(t)} = -\frac{d}{dt}\log S(t)
    $$

    3. **양변을 $0$ 부터 $t$ 까지 적분**: 시작 시점 $t = 0$ 에서는 아직 아무도 사망하지 않았으므로 $S(0) = 1$, 즉 $\log S(0) = 0$ 입니다.

    $$
    \int_0^t h(x)\,dx = -\left[\log S(t) - \log S(0)\right] = -\log S(t)
    $$

    4. **생존 함수 $S(t)$ 풀기**: 양변에 $-1$ 을 곱해 $\log S(t) = -\int_0^t h(x)\,dx$ 로 만든 뒤 지수함수 $\exp(\cdot)$ 를 취하면 $S(t) = \exp\{-\int_0^t h(x)\,dx\}$ 가 됩니다. 또한 이산 시간의 곱셈 공식 $\prod_k (1 - \hat{h}_k) = \exp\{\sum_k \log(1 - \hat{h}_k)\}$ 에서 $\hat{h}_k$ 가 작을 때 $\log(1 - \hat{h}_k) \approx -\hat{h}_k$ 이므로, 연속 적분 공식과 자연스럽게 이어집니다.

    5. **한 줄 직관**: 생존 확률은 매 순간 살아남을 비율들을 계속 곱해서 줄어드는데, 로그를 취해 곱셈을 덧셈(적분)으로 바꾼 뒤 다시 지수를 취하면 누적 위험률이 클수록 지수적으로 생존 확률이 감소하는 공식이 됩니다.

    - **관련 기초 문서**: [실해석학 기초](../real-analysis/index.md), [미분방정식과 상태 공간 모델](../differential-equations/index.md), [확률론](../probability/index.md)

지수분포 $f(t) = (1/c)e^{-t/c}$는 위험률 $h(t) = 1/c$가 시간에 무관하게 일정한 무기억(memoryless) 분포입니다.

---

## 9.2 중도절단 데이터와 카플란–마이어 추정량

북부캘리포니아 암학회(NCOG)의 두경부암 임상시험은 항암화학요법 단독군(`Arm A`, $n = 51$)과 화학요법·방사선 병용군(`Arm B`, $n = 45$)의 생존 일수를 비교합니다. 연구 기간 내 사망이 관측되면 $d_i = 1$, 추적 소실이나 종료로 중도절단(`+`)되면 $d_i = 0$으로 기록해 $z_i = (t_i, d_i)$로 나타냅니다.

시간 순서로 정렬한 관측치 $(t_{(k)}, d_{(k)})$에 대해 **카플란–마이어(Kaplan–Meier) 추정량**(1958)은 사망 사건이 발생한 시점에만 생존 확률을 갱신합니다.

$$
\hat{S}_{(j)} = \prod_{k \le j} \left(\frac{n - k}{n - k + 1}\right)^{d_{(k)}}
$$

NCOG 데이터에서 중앙 생존 기간은 `Arm A`가 $182$일, `Arm B`가 $324$일로 나타납니다. 추정량의 표준편차는 그린우드(Greenwood) 공식으로 계산합니다.

$$
\mathrm{sd}\left(\hat{S}_{(j)}\right) = \hat{S}_{(j)}\left[\sum_{k \le j} \frac{y_k}{n_k(n_k - y_k)}\right]^{1/2}
$$

??? note "수식 배경과 전개: 카플란–마이어 추정량과 그린우드 분산 공식 유도"

    - **기호와 배경**: $d_{(k)}$ 는 $k$ 번째 정렬 시점 $t_{(k)}$ 에서 실제 사망이 일어났으면 $1$, 중도절단(추적 중단)되었으면 $0$ 인 지시변수입니다. $n_k$ 는 시점 $k$ 직전까지 살아남아 관찰되고 있던 위험 집합(risk set) 인원 수이고, $y_k$ 는 그 시점에 사망한 인원 수입니다. $\mathrm{sd}(\cdot)$ 는 표준편차(분산 $\mathrm{Var}$ 의 제곱근 $[\cdot]^{1/2}$)를 뜻합니다. 중도절단자가 빠지는 시점을 어떻게 편향 없이 처리하여 생존 곡선을 그리고, 그 불확실성(그린우드 공식)을 어떻게 계산하는지 유도합니다.

    - **단계별 전개**:

    1. **카플란–마이어 곱 공식의 의미**: $k$ 번째 관측 시점 직전에는 $n - k + 1$ 명이 위험 집합에 남아 있습니다. 이때 사망이 $1$ 건 발생하면($d_{(k)} = 1$) 그 순간 생존율은 $1 - \frac{1}{n - k + 1} = \frac{n - k}{n - k + 1}$ 만큼 떨어집니다. 반면 중도절단이면($d_{(k)} = 0$) 지수가 $0$ 이 되어 $(\dots)^0 = 1$ 이므로 곡선이 떨어지지 않고, 다음 시점의 위험 인원 수만 $1$ 줄어듭니다.

    2. **로그 변환으로 곱셈을 덧셈으로 바꾸기**: 그룹화된 시점 $k$ 마다 $n_k$ 명 중 $y_k$ 명이 사망했다면 조건부 생존율 추정치는 $\hat{p}_k = 1 - \hat{h}_k = 1 - \frac{y_k}{n_k}$ 이며 $\hat{S}_{(j)} = \prod_{k \le j} \hat{p}_k$ 입니다. 양변에 자연로그를 취합니다.

    $$
    \log \hat{S}_{(j)} = \sum_{k \le j} \log \hat{p}_k
    $$

    3. **각 시점의 분산과 델타 방법 적용**: 각 시점의 사망 수 $y_k$ 는 $n_k$ 명 중 이항 시행처럼 움직이므로 $\mathrm{Var}(\hat{p}_k) = \mathrm{Var}(\hat{h}_k) \approx \frac{\hat{h}_k(1 - \hat{h}_k)}{n_k} = \frac{y_k(n_k - y_k)}{n_k^3}$ 입니다. 함수 $g(p) = \log p$ 의 도함수는 $g'(p) = \frac{1}{p}$ 이므로 1차 테일러 근사(델타 방법) $\mathrm{Var}(\log \hat{p}_k) \approx \frac{1}{\hat{p}_k^2}\mathrm{Var}(\hat{p}_k)$ 를 씁니다.

    $$
    \mathrm{Var}(\log \hat{p}_k) \approx \frac{1}{(1 - y_k/n_k)^2} \cdot \frac{y_k(n_k - y_k)}{n_k^3} = \frac{n_k^2}{(n_k - y_k)^2} \cdot \frac{y_k(n_k - y_k)}{n_k^3} = \frac{y_k}{n_k(n_k - y_k)}
    $$

    4. **시점 간 합산 후 원래 척도로 되돌리기**: 각 시점의 조건부 추정치들이 근사적으로 비상관이므로 $\mathrm{Var}(\log \hat{S}_{(j)}) \approx \sum_{k \le j}\frac{y_k}{n_k(n_k - y_k)}$ 입니다. 다시 $\hat{S}_{(j)} = \exp(\log \hat{S}_{(j)})$ 에 델타 방법($\mathrm{Var}(e^U) \approx (e^U)^2\mathrm{Var}(U)$)을 적용해 제곱근을 취하면 그린우드 공식을 얻습니다.

    $$
    \mathrm{Var}\!\left(\hat{S}_{(j)}\right) \approx \hat{S}_{(j)}^2 \sum_{k \le j}\frac{y_k}{n_k(n_k - y_k)} \implies \mathrm{sd}\!\left(\hat{S}_{(j)}\right) = \hat{S}_{(j)}\left[\sum_{k \le j}\frac{y_k}{n_k(n_k - y_k)}\right]^{1/2}
    $$

    5. **한 줄 직관**: 시간이 지나 위험 집합 $n_k$ 가 작아질수록 분모 $n_k(n_k - y_k)$ 가 작아지므로, 생존 곡선의 오른쪽 꼬리로 갈수록 추정 표준오차가 커집니다.

    - **관련 기초 문서**: [확률론](../probability/index.md), [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md)

로지스틱 회귀와 스플라인을 결합한 모수적 생명표 위험률 분석(Efron 1988, 절점 $k = 11$개월)을 수행하면 두 군 모두 5개월 차에 위험률이 정점을 찍고, 1년 이후에는 `Arm A`의 위험률이 `Arm B`의 약 $2.5$배 수준을 유지함을 알 수 있습니다.

---

## 9.3 로그순위 검정 (The Log-Rank Test)

두 생존 곡선의 차이를 검정하는 <strong>로그순위 검정(log-rank test)</strong>은 매 기간 $i$마다 위험 집합 $(n_{Ai}, n_{Bi})$과 사망자 수 $n_{di}$, 생존자 수 $n_{si}$를 고정한 $2 \times 2$ 분할표에 맨텔–핸젤(Mantel–Haenszel) 검정을 적용합니다. 초기하분포 아래에서 `Arm A` 사망자 수 $y_i$의 조건부 기댓값과 분산은 다음과 같습니다.

$$
E_i = \frac{n_{Ai} n_{di}}{n_i}, \qquad V_i = \frac{n_{Ai} n_{Bi} n_{di} n_{si}}{n_i^2(n_i - 1)}
$$

??? note "수식 배경과 전개: $2\times 2$ 분할표의 초기하분포 기댓값과 분산 유도"

    - **기호와 배경**: 시점 $i$ 에서 전체 위험 인원 $n_i = n_{Ai} + n_{Bi}$ 명 중 `Arm A` 가 $n_{Ai}$ 명, `Arm B` 가 $n_{Bi}$ 명입니다. 이 시점의 전체 사망자는 $n_{di}$ 명, 생존자는 $n_{si} = n_i - n_{di}$ 명이며, 확률변수 $y_i$ 는 `Arm A` 에서 나온 사망자 수입니다. 초기하분포(hypergeometric distribution)는 주머니 속 공 $n_i$ 개 중 당첨 공(사망) $n_{di}$ 개가 있을 때, 비복원으로 $n_{Ai}$ 개를 뽑아 나오는 당첨 공 수의 분포입니다. "두 치료군에 차이가 없다"는 귀무가설 아래에서 왜 $E_i$ 와 $V_i$ 가 이런 식이 되는지 지시변수(indicator)로 유도합니다.

    - **단계별 전개**:

    1. **지시변수의 합으로 $y_i$ 분해**: `Arm A` 의 $r$ 번째 환자($r = 1, \dots, n_{Ai}$)가 이 시점에 사망하면 $I_r = 1$, 생존하면 $I_r = 0$ 이라고 두면 $y_i = \sum_{r=1}^{n_{Ai}} I_r$ 입니다. 두 군의 위험이 같다면 전체 $n_i$ 명 중 $n_{di}$ 명이 무작위로 사망하므로 각 환자의 사망 확률은 $p = \frac{n_{di}}{n_i}$ 로 동일합니다.

    2. **기댓값 $E_i$ 유도**: 합의 기댓값은 기댓값의 합이므로(선형성), $I_r$ 들이 서로 독립이 아니어도 성립합니다.

    $$
    E_i = E\{y_i\} = \sum_{r=1}^{n_{Ai}} E\{I_r\} = \sum_{r=1}^{n_{Ai}} \frac{n_{di}}{n_i} = \frac{n_{Ai} n_{di}}{n_i}
    $$

    3. **개별 분산과 두 환자 간 공분산 구하기**: 한 환자의 분산은 베르누이 분산 $\mathrm{Var}(I_r) = p(1 - p) = \frac{n_{di}}{n_i}\cdot\frac{n_{si}}{n_i} = \frac{n_{di} n_{si}}{n_i^2}$ 입니다. 서로 다른 두 환자 $r \neq s$ 가 모두 사망할 확률은 비복원 추출이므로 $\Pr\{I_r = 1, I_s = 1\} = \frac{n_{di}}{n_i}\cdot\frac{n_{di} - 1}{n_i - 1}$ 이고, 공분산은 다음과 같습니다.

    $$
    \mathrm{Cov}(I_r, I_s) = E\{I_r I_s\} - E\{I_r\}E\{I_s\} = \frac{n_{di}(n_{di} - 1)}{n_i(n_i - 1)} - \frac{n_{di}^2}{n_i^2} = \frac{n_{di}\left[n_i(n_{di} - 1) - n_{di}(n_i - 1)\right]}{n_i^2(n_i - 1)} = -\frac{n_{di}(n_i - n_{di})}{n_i^2(n_i - 1)} = -\frac{n_{di} n_{si}}{n_i^2(n_i - 1)}
    $$

    4. **전체 분산 $V_i$ 합산**: 분산 항이 $n_{Ai}$ 개, 공분산 항이 순서쌍 $(r, s)$ 개수인 $n_{Ai}(n_{Ai} - 1)$ 개 있습니다. $n_i - n_{Ai} = n_{Bi}$ 임을 이용해 묶습니다.

    $$
    V_i = n_{Ai}\frac{n_{di} n_{si}}{n_i^2} - n_{Ai}(n_{Ai} - 1)\frac{n_{di} n_{si}}{n_i^2(n_i - 1)} = \frac{n_{Ai} n_{di} n_{si}}{n_i^2}\left(1 - \frac{n_{Ai} - 1}{n_i - 1}\right) = \frac{n_{Ai} n_{di} n_{si}}{n_i^2}\cdot\frac{n_{Bi}}{n_i - 1} = \frac{n_{Ai} n_{Bi} n_{di} n_{si}}{n_i^2(n_i - 1)}
    $$

    5. **한 줄 직관**: 한 시점에서 전체 사망자 $n_{di}$ 명이 고정되어 있으면 한 사람이 사망할 때 다른 사람이 사망할 자리가 줄어드는 음의 상관(유한모집단 보정 계수 $\frac{n_{Bi}}{n_i - 1}$)이 생겨, 단순 이항 분산보다 $V_i$ 가 약간 더 작아집니다.

    - **관련 기초 문서**: [확률론](../probability/index.md), [2. 빈도주의 추론](02-frequentist-inference.md)

예를 들어 6개월 차 표에서는 $y_6 = 7$, $E_6 = 5.42$, $V_6 = 2.28$이 됩니다. 전체 $N$개 기간을 합산한 로그순위 검정 통계량은 점근적으로 표준정규분포를 따릅니다.

$$
Z = \frac{\sum_{i=1}^N (y_i - E_i)}{\left(\sum_{i=1}^N V_i\right)^{1/2}} \;\dot{\sim}\; \mathcal{N}(0, 1)
$$

NCOG 데이터($N = 47$개월)에서 $\sum y_i = 42$, $\sum E_i = 32.9$, $\sum V_i = 16.0$이므로 $Z = 2.27$(단측 $p = 0.012$)을 얻어 두 치료군 간 유의한 차이가 확인됩니다.

---

## 9.4 비례위험 모형 (The Proportional Hazards Model)

콕스(David Cox 1972, 1975)의 **비례위험 모형**은 공변량 벡터 $\boldsymbol{c}_i$가 생존 시간에 미치는 영향을 모형화합니다. 기저 위험률 $h_0(t)$를 모수화하지 않고 남겨 두는 준모수 모형입니다.

$$
h_i(t) = h_0(t)\,e^{\boldsymbol{c}_i'\boldsymbol{\beta}} \quad \Longleftrightarrow \quad S_i(t) = S_0(t)^{\theta_i} \quad (\theta_i = e^{\boldsymbol{c}_i'\boldsymbol{\beta}})
$$

$J$개의 사망 시점 $T_{(1)} < \dots < T_{(J)}$에서 사망 당시 생존해 있던 위험 집합 $\mathcal{R}_j = \{i : t_i \ge T_{(j)}\}$을 이용해 기저 위험률 $h_0(t)$가 소거된 <strong>부분우도(partial likelihood)</strong>를 구성합니다.

$$
L(\boldsymbol{\beta}) = \prod_{j=1}^J \frac{e^{\boldsymbol{c}_{i_j}'\boldsymbol{\beta}}}{\sum_{k \in \mathcal{R}_j} e^{\boldsymbol{c}_k'\boldsymbol{\beta}}}
$$

??? note "수식 배경과 전개: 콕스 비례위험 모형의 부분우도에서 기저 위험률 $h_0(t)$ 가 소거되는 이유"

    - **기호와 배경**: $\boldsymbol{c}_i$ 는 $i$ 번째 환자의 특성(나이, 전이 거리 등)을 담은 공변량 벡터, $\boldsymbol{\beta}$ 는 각 특성이 사망 위험에 미치는 가중치 벡터, $\boldsymbol{c}_i'\boldsymbol{\beta} = \sum_m c_{im}\beta_m$ 은 선형 결합(내적)입니다. $h_0(t)$ 는 모든 환자가 공유하지만 구체적 형태는 모르는 기저 위험률이고, $\mathcal{R}_j = \{k : t_k \ge T_{(j)}\}$ 는 $j$ 번째 사망 시점 $T_{(j)}$ 직전까지 살아 있던 모든 환자의 집합(위험 집합)입니다. $i_j$ 는 시점 $T_{(j)}$ 에 실제로 사망한 환자 번호이며, $\prod_{j=1}^J$ 는 $J$ 번의 사망 사건에 대한 곱입니다. 미지의 함수 $h_0(t)$ 를 추정하지 않고도 어떻게 $\boldsymbol{\beta}$ 만 떼어 내어 추정할 수 있는지 유도합니다.

    - **단계별 전개**:

    1. **위험률 식과 생존 함수 거듭제곱 관계의 동치성**: 9.1절 공식 $S_i(t) = \exp\{-\int_0^t h_i(x)\,dx\}$ 에 $h_i(t) = h_0(t)\theta_i$ ($\theta_i = e^{\boldsymbol{c}_i'\boldsymbol{\beta}}$)를 대입하면 $\theta_i$ 가 적분 밖으로 나옵니다.

    $$
    S_i(t) = \exp\left\{-\theta_i \int_0^t h_0(x)\,dx\right\} = \left[\exp\left\{-\int_0^t h_0(x)\,dx\right\}\right]^{\theta_i} = S_0(t)^{\theta_i}
    $$

    2. **아주 짧은 구간 $[T_{(j)}, T_{(j)} + dt)$ 에서의 조건부 사망 확률**: 시점 $T_{(j)}$ 에 위험 집합 $\mathcal{R}_j$ 중 정확히 1명이 사망한다는 사실이 주어졌을 때, 환자 $k \in \mathcal{R}_j$ 가 그 짧은 순간에 사망할 근사 확률은 $h_k(T_{(j)})\,dt$ 입니다.

    3. **실제 사망자 $i_j$ 가 뽑힐 조건부 확률과 $h_0(t)$ 의 약분**: 전체 위험 집합의 사망 위험 합으로 $i_j$ 의 위험을 나누면, 분자와 분모에 공통으로 들어 있는 $h_0(T_{(j)})\,dt$ 가 정확히 약분됩니다.

    $$
    \Pr\left\{\text{사망자가 } i_j \;\middle|\; T_{(j)}\text{ 에 }\mathcal{R}_j\text{ 중 }1\text{명 사망}\right\} = \frac{h_{i_j}(T_{(j)})\,dt}{\sum_{k \in \mathcal{R}_j} h_k(T_{(j)})\,dt} = \frac{h_0(T_{(j)}) e^{\boldsymbol{c}_{i_j}'\boldsymbol{\beta}}}{\sum_{k \in \mathcal{R}_j} h_0(T_{(j)}) e^{\boldsymbol{c}_k'\boldsymbol{\beta}}} = \frac{e^{\boldsymbol{c}_{i_j}'\boldsymbol{\beta}}}{\sum_{k \in \mathcal{R}_j} e^{\boldsymbol{c}_k'\boldsymbol{\beta}}}
    $$

    4. **부분우도 구성**: $J$ 개의 사망 시점 $T_{(1)} < \dots < T_{(J)}$ 에 대한 이 조건부 확률을 모두 곱($\prod_{j=1}^J$)하면 기저 위험률 $h_0(t)$ 가 완전히 사라진 부분우도 $L(\boldsymbol{\beta})$ 를 얻습니다. 각 인수가 소프트맥스(softmax) 확률 꼴이므로 $\log L(\boldsymbol{\beta})$ 는 오목함수가 되어 수치적으로 쉽게 최대화할 수 있습니다.

    5. **한 줄 직관**: 콕스 모형은 "언제 죽는가($h_0(t)$)"라는 절대 시간 정보 대신 "매 사망 순간에 살아 있던 사람들 중 *누가* 죽었는가"라는 순위 비교만 사용해 기저 위험률 가정 없이 공변량 효과를 추정합니다.

    - **관련 기초 문서**: [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md)

소아암 데이터($n = 1{,}620$명, 사망 $J = 160$건)에 적용하면 연령(`age`, $\hat{\beta} = -0.235$, $p = 0.008$), 진단 시기(`entry`, $\hat{\beta} = -0.460$, $p = 0.000$), 원격 전이 거리(`far`, $\hat{\beta} = 0.296$, $p = 0.000$, 위험비 $\exp(\hat{\beta}) = 1.34$)가 생존에 유의한 변수로 나타납니다.

---

## 9.5 결측 데이터와 EM 알고리즘 (Missing Data and the EM Algorithm)

뎀프스터, 레어드, 루빈(Dempster, Laird, Rubin 1977)이 체계화한 **EM 알고리즘**은 관측 데이터 $\boldsymbol{o}$와 미관측 데이터 $\boldsymbol{u}$가 결합된 완전 데이터 $\boldsymbol{x} = (\boldsymbol{o}, \boldsymbol{u})$를 가정하여 최대우도추정량을 반복 계산합니다.

이변량 정규분포 표본 $n = 40$개 중 뒤쪽 $20$개에서 $x_2$ 값이 결측된 사례를 둡니다.
1. **E-단계(Expectation)**: 현재 모수 추정치 $\hat{\theta}^{(j)}$로 결측값 $x_{2i}$를 조건부 기댓값 $\hat{\mu}_2^{(j)} + \hat{\rho}^{(j)}\frac{\hat{\sigma}_2^{(j)}}{\hat{\sigma}_1^{(j)}}(x_{1i} - \hat{\mu}_1^{(j)})$으로 채웁니다.
2. **M-단계(Maximization)**: 채워진 완전 데이터에서 표본평균, 분산, 상관계수의 최대우도추정량을 다시 계산합니다.

$20$회 반복 후 추정치는 $\hat{\mu}_1 = 1.86$, $\hat{\mu}_2 = 1.064$, $\hat{\sigma}_1 = 1.08$, $\hat{\sigma}_2 = 0.769$, $\hat{\rho} = 0.823$으로 수렴합니다. 매 반복마다 관측 데이터의 우도 $f_{\theta^{(j)}}(\boldsymbol{o})$는 단조 증가하며, 수렴 지점은 **자기 일관성(self-consistency)** 조건을 만족합니다. 1967년 에프론이 보였듯 카플란–마이어 추정량 역시 중도절단 가중치를 재분배하는 자기 일관성 조건의 해이자 비모수 최대우도추정량입니다. 다만 중도절단은 관측 이후의 이탈만 허용하는 개념이며, 처음부터 표본 포함 여부가 제한되는 절단(truncation)과는 구별해야 합니다.

??? note "수식 배경과 전개: EM 알고리즘의 관측 우도 단조 증가 증명과 이변량 정규 E-단계 공식"

    - **기호와 배경**: $\boldsymbol{o}$ 는 실제로 관측된 데이터, $\boldsymbol{u}$ 는 가려진(결측) 데이터, $\theta$ 는 추정하려는 모수 벡터입니다. $\mathbb{E}_{\boldsymbol{u} \mid \boldsymbol{o}, \theta^{(j)}}[\cdot]$ 는 현재 단계 $j$ 의 모수 추정치 $\theta^{(j)}$ 와 관측 데이터 $\boldsymbol{o}$ 를 조건으로 결측값 $\boldsymbol{u}$ 에 대해 평균(기댓값)을 취하라는 뜻입니다. $\mathbb{D}_{\mathrm{KL}}(p \,\|\, q) = \int p(\boldsymbol{u})\log\frac{p(\boldsymbol{u})}{q(\boldsymbol{u})}\,d\boldsymbol{u} \ge 0$ 는 두 분포 사이의 쿨백–라이블러 발산(항상 $0$ 이상)이며, $\arg\max_\theta$ 는 값을 최대로 만드는 $\theta$ 를 고른다는 뜻입니다. E-단계와 M-단계를 번갈아 밟을 때 왜 결측 데이터를 직접 보지 않고도 관측 우도 $\log f_\theta(\boldsymbol{o})$ 가 절대 줄어들지 않고 오르는지 증명합니다.

    - **단계별 전개**:

    1. **이변량 정규 E-단계의 조건부 기댓값 출처**: 5장의 다변량 정규분포 분할 공식에 따라 $(x_{1i}, x_{2i})$ 가 이변량 정규분포를 따르면 $x_{1i}$ 가 주어졌을 때 $x_{2i}$ 의 조건부 평균은 $\mu_2 + \rho\frac{\sigma_2}{\sigma_1}(x_{1i} - \mu_1)$, 조건부 분산은 $\sigma_2^2(1 - \rho^2)$ 입니다. 따라서 E-단계에서는 결측된 $x_{2i}$ 의 1차 적률을 위 조건부 평균으로 채우고, 분산 계산에 쓰이는 2차 적률 $E[x_{2i}^2 \mid x_{1i}]$ 에는 조건부 평균의 제곱에 조건부 분산 $\hat{\sigma}_2^{(j)2}(1 - \hat{\rho}^{(j)2})$ 를 더해 편향을 막습니다.

    2. **관측 로그우도의 항등식 분해**: 조건부 확률 정의 $f_\theta(\boldsymbol{o}, \boldsymbol{u}) = f_\theta(\boldsymbol{o})\,p_\theta(\boldsymbol{u} \mid \boldsymbol{o})$ 에서 $f_\theta(\boldsymbol{o}) = \frac{f_\theta(\boldsymbol{o}, \boldsymbol{u})}{p_\theta(\boldsymbol{u} \mid \boldsymbol{o})}$ 이므로, 양변에 로그를 취하고 현재 사후분포 $p_{\theta^{(j)}}(\boldsymbol{u} \mid \boldsymbol{o})$ 로 기댓값을 취합니다(좌변은 $\boldsymbol{u}$ 에 의존하지 않아 그대로 남습니다).

    $$
    \log f_\theta(\boldsymbol{o}) = \underbrace{\mathbb{E}_{\boldsymbol{u} \mid \boldsymbol{o}, \theta^{(j)}}\!\left[\log f_\theta(\boldsymbol{o}, \boldsymbol{u})\right]}_{Q(\theta \mid \theta^{(j)})} - \mathbb{E}_{\boldsymbol{u} \mid \boldsymbol{o}, \theta^{(j)}}\!\left[\log p_\theta(\boldsymbol{u} \mid \boldsymbol{o})\right]
    $$

    3. **이전 단계 $\theta^{(j)}$ 와의 차이 계산**: 위 식에서 $\theta$ 일 때의 값에서 $\theta = \theta^{(j)}$ 일 때의 값을 뺍니다.

    $$
    \log f_\theta(\boldsymbol{o}) - \log f_{\theta^{(j)}}(\boldsymbol{o}) = \left[Q(\theta \mid \theta^{(j)}) - Q(\theta^{(j)} \mid \theta^{(j)})\right] + \mathbb{D}_{\mathrm{KL}}\!\left(p_{\theta^{(j)}}(\boldsymbol{u} \mid \boldsymbol{o}) \,\|\, p_\theta(\boldsymbol{u} \mid \boldsymbol{o})\right)
    $$

    4. **단조 증가 보장**: M-단계는 $\theta^{(j+1)} = \arg\max_\theta Q(\theta \mid \theta^{(j)})$ 를 고르므로 첫째 대괄호 $[Q(\theta^{(j+1)} \mid \theta^{(j)}) - Q(\theta^{(j)} \mid \theta^{(j)})] \ge 0$ 입니다. 또한 둘째 항인 KL 발산은 깁스 부등식에 의해 항상 $\ge 0$ 이므로 두 항의 합 역시 $0$ 이상입니다.

    $$
    \log f_{\theta^{(j+1)}}(\boldsymbol{o}) \ge \log f_{\theta^{(j)}}(\boldsymbol{o})
    $$

    5. **한 줄 직관**: E-단계로 만든 대리 함수 $Q(\theta \mid \theta^{(j)})$ 에 $\theta$ 와 무관한 상수(현재 사후분포 $p_{\theta^{(j)}}(\boldsymbol{u} \mid \boldsymbol{o})$ 의 엔트로피)를 더한 함수는 현재 위치 $\theta^{(j)}$ 에서 관측 로그우도와 정확히 접하면서 항상 그 아래쪽에 놓이는 하한선(ELBO) 역할을 하므로, M-단계에서 하한선을 끌어올릴 때마다 실제 관측 우도도 반드시 함께 올라갑니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [정보 이론](../information-theory/index.md), [확률론](../probability/index.md)

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **생존과 위험률** | 조건부 사망률 $h(t)$의 누적 적분으로 생존 함수 표현 | $S(t) = \exp\{-\int_0^t h(x)\,dx\}$ |
| **카플란–마이어** | 중도절단을 반영한 비모수 생존 곡선 및 분산 추정 | NCOG 중앙 생존: `Arm A` $182$일 vs `Arm B` $324$일 |
| **로그순위 검정** | 각 시점 위험 집합의 초기하 기댓값 차이 합산 | NCOG $Z = 2.27$ ($p = 0.012$) |
| **콕스 비례위험** | 기저 위험률 없이 부분우도로 공변량 효과 추정 | 소아암 $n=1{,}620$: `far` 위험비 $1.34$ |
| **EM 알고리즘** | E-단계(조건부 기댓값)와 M-단계(완전 데이터 MLE) 반복 | 관측 우도 단조 증가, 자기 일관성 달성 |

9장까지 다룬 추정량들은 대체로 해석적 근사나 점근 공식으로 표준오차를 구했습니다. 10장에서는 복잡한 수식 유도 없이 컴퓨터 재표집으로 어떤 통계량의 표준오차와 분포도 자동 계산하는 **잭나이프**와 **부트스트랩**을 배웁니다.
