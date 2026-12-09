---
title: 10. 잭나이프와 부트스트랩 (The Jackknife and the Bootstrap)
tags:
  - math
  - statistics
  - statistical-inference
  - jackknife
  - bootstrap
  - resampling
  - influence-function
---

# 10. 잭나이프와 부트스트랩

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 10 (p. 155–180)
    - 핵심 주제: 잭나이프(jackknife), 비모수 부트스트랩(플러그인 원리), 재표집 단체(resampling simplex), 모수적 부트스트랩, 영향 함수(influence function)

전통 통계학은 표본평균처럼 공식을 알 수 있는 통계량에 대해 해석적 표준오차를 유도했습니다. 그러나 중앙값이나 고유값 비율처럼 복잡한 통계량에는 닫힌 형태의 분산 공식을 구하기 어렵습니다. 컴퓨터 시대의 **재표집(resampling)** 기법인 잭나이프와 부트스트랩은 관측 데이터 자체를 반복 재구성하여 수학적 유도 없이도 표준오차와 불확실성을 자동으로 계산합니다.

<figure markdown>
![10장: 비모수 부트스트랩과 리샘플링 단체](images/ch10-resampling-simplex.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 비모수 부트스트랩의 플러그인 원리와 $n=3$ 재표집 단체($\mathcal{S}_3$).</span>

왼쪽은 현실 세계의 모분포 $F$를 경험분포 $\hat{F}$로 대체해 부트스트랩 표본 $\boldsymbol{x}^*$를 생성하는 플러그인 원리를 나타냅니다. 오른쪽은 $n=3$일 때 잭나이프 점(녹색)과 부트스트랩 격자점 $\boldsymbol{P}^*$(파란색)이 중심 $\boldsymbol{P}_0$ 주위에 분포하는 기하학적 구조를 보여 줍니다.
</figcaption>
</figure>

---

## 10.1 잭나이프 표준오차 추정 (The Jackknife Estimate of Standard Error)

케누이유(Quenouille 1956)가 편향 보정을 위해 도입하고 투키(Tukey 1958)가 표준오차 추정으로 확장한 **잭나이프**는 표본 크기 $n$의 데이터 $\boldsymbol{x} = (x_1, \dots, x_n)$에서 $i$번째 관측치를 하나씩 제외한 부분 표본 $\boldsymbol{x}_{(i)}$를 만듭니다. 각 부분 표본에서 계산한 통계량을 $\hat{\theta}_{(i)} = s(\boldsymbol{x}_{(i)})$, 그 평균을 $\hat{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \hat{\theta}_{(i)}$라 할 때 잭나이프 표준오차는 다음과 같습니다.

$$
\widehat{\mathrm{se}}_{\mathrm{jack}} = \left[\frac{n - 1}{n}\sum_{i=1}^n \left(\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)}\right)^2\right]^{1/2}
$$

표본평균 $\hat{\theta} = \bar{x}$에 이 식을 대입하면 고전적 표준오차 공식과 정확히 일치합니다. 신장 기능 데이터($n = 157$)의 상관계수 $\hat{\theta} = -0.572$에 적용하면 $\widehat{\mathrm{se}}_{\mathrm{jack}} = 0.058$을 얻어 테일러 근사($0.057$) 및 부트스트랩($0.058$)과 거의 같습니다.

??? note "수식 배경과 전개: 잭나이프 표준오차에 왜 $(n-1)/n$ 이 곱해지며 표본평균에서 일치할까?"

    **기호와 배경**

    데이터를 한 개씩만 뺐을 때는 값이 아주 조금만 흔들리므로, 그 작은 흔들림을 원래 표본 크기 $n$ 에 맞는 표준오차 크기로 되돌려 줄 보정 계수가 필요합니다.

    - $n$: 전체 관측치(데이터)의 개수입니다.
    - $\boldsymbol{x}_{(i)}$: $i$ 번째 관측치 $x_i$ 만 제외하고 남은 $n - 1$ 개의 부분 표본입니다.
    - $\hat{\theta}_{(i)}$: 부분 표본 $\boldsymbol{x}_{(i)}$ 로 계산한 통계량 값입니다.
    - $\sum_{i=1}^n$: $i = 1$ 부터 $n$ 까지 모든 항을 차례대로 더한다는 뜻입니다.
    - $\hat{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \hat{\theta}_{(i)}$: $n$ 개의 부분 표본 통계량 $\hat{\theta}_{(1)}, \dots, \hat{\theta}_{(n)}$ 의 산술평균입니다.
    - $[\,\cdot\,]^{1/2}$: 괄호 안의 식 전체에 제곱근($\sqrt{\,\cdot\,}$)을 씌운다는 뜻입니다.
    - $\widehat{\mathrm{se}}_{\mathrm{jack}}$: 잭나이프로 추정한 표준오차(standard error)입니다.

    **단계별 전개**

    표본평균 $\hat{\theta} = \bar{x} = \frac{1}{n}\sum_{j=1}^n x_j$ 에 잭나이프 공식을 직접 넣어 봅시다. 먼저 전체 합 $\sum_{j=1}^n x_j = n\bar{x}$ 에서 $i$ 번째 값 $x_i$ 를 빼면 $n-1$ 개 표본의 평균 $\hat{\theta}_{(i)}$ 를 얻습니다.

    $$
    \hat{\theta}_{(i)} = \frac{1}{n - 1}\sum_{j \neq i} x_j = \frac{n\bar{x} - x_i}{n - 1}
    $$

    이제 $i = 1$ 부터 $n$ 까지 모든 $\hat{\theta}_{(i)}$ 의 평균 $\hat{\theta}_{(\cdot)}$ 을 구합니다. $\sum_{i=1}^n x_i = n\bar{x}$ 를 대입해 정리합니다.

    $$
    \hat{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \frac{n\bar{x} - x_i}{n - 1} = \frac{n^2\bar{x} - \sum_{i=1}^n x_i}{n(n - 1)} = \frac{n^2\bar{x} - n\bar{x}}{n(n - 1)} = \frac{n(n - 1)\bar{x}}{n(n - 1)} = \bar{x}
    $$

    따라서 각 부분 표본 추정량이 평균에서 벗어난 차이 $\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)}$ 는 다음과 같이 단순해집니다.

    $$
    \hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)} = \frac{n\bar{x} - x_i}{n - 1} - \bar{x} = \frac{n\bar{x} - x_i - (n - 1)\bar{x}}{n - 1} = -\frac{x_i - \bar{x}}{n - 1}
    $$

    양변을 제곱해 모두 더한 뒤 앞의 계수 $\frac{n - 1}{n}$ 을 곱하면 잭나이프 분산 추정량 $\widehat{\mathrm{se}}_{\mathrm{jack}}^2$ 이 됩니다.

    $$
    \widehat{\mathrm{se}}_{\mathrm{jack}}^2 = \frac{n - 1}{n}\sum_{i=1}^n \left(-\frac{x_i - \bar{x}}{n - 1}\right)^2 = \frac{n - 1}{n(n - 1)^2}\sum_{i=1}^n (x_i - \bar{x})^2 = \frac{1}{n}\left[\frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2\right] = \frac{s^2}{n}
    $$

    여기서 $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ 은 고전적 표본분산입니다. 마지막으로 제곱근을 씌우면 $\widehat{\mathrm{se}}_{\mathrm{jack}} = s/\sqrt{n}$ 이 되어 교과서의 표본평균 표준오차와 정확히 일치합니다. 만약 흔한 표본분산처럼 $\frac{1}{n-1}$ 을 곱했다면 값이 $1/(n-1)$ 배로 너무 작아졌을 것입니다.

    한 줄 직관: **데이터를 $1$ 개씩 빼면 추정량은 원래 변동의 $1/(n-1)$ 만큼만 움직이므로, 제곱합에 $(n-1)/n$ 을 곱해야 원래 표준오차 크기로 복원됩니다.**

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [확률론 기초](../probability/index.md)

잭나이프는 비모수적이며 자동화된 분산 상한 추정(Efron & Stein 1981)을 제공합니다. 다만 방향도함수 근사에 기반하므로 중앙값이나 국소 회귀 평활(`lowess`)의 꺾이는 지점(`age = 25`)처럼 매끄럽지 않은(unsmooth) 통계량에서는 일관성을 잃습니다.

---

## 10.2 비모수 부트스트랩 (The Nonparametric Bootstrap)

1979년 에프론(Bradley Efron)이 제안한 **비모수 부트스트랩**은 미지의 모집단 분포 $F$를 각 관측치에 $1/n$의 확률 질량을 부여한 **경험분포 $\hat{F}$**로 대체하는 플러그인(plug-in) 원리를 따릅니다. $\hat{F}$에서 크기 $n$의 부트스트랩 표본 $\boldsymbol{x}^{*b} = (x_1^{*b}, \dots, x_n^{*b})$를 복원추출로 $B$번 생성한 뒤, 각 표본의 통계량 $\hat{\theta}^{*b} = s(\boldsymbol{x}^{*b})$를 계산하여 표준오차를 얻습니다.

$$
\widehat{\mathrm{se}}_{\mathrm{boot}} = \left[\frac{1}{B - 1}\sum_{b=1}^B \left(\hat{\theta}^{*b} - \hat{\theta}^{*\cdot}\right)^2\right]^{1/2}, \qquad \hat{\theta}^{*\cdot} = \frac{1}{B}\sum_{b=1}^B \hat{\theta}^{*b}
$$

??? note "수식 배경과 전개: 경험분포 $\hat{F}$ 의 플러그인 원리와 몬테카를로 부트스트랩 근사"

    **기호와 배경**

    모집단 분포 $F$ 를 몰라도, 관측된 데이터 $n$ 개를 똑같은 비율($1/n$)로 담은 주머니에서 복원추출을 반복하면 표본 통계량의 흔들림을 직접 모의실험할 수 있습니다.

    - $F$: 실제 모집단의 미지 확률분포입니다.
    - $\hat{F}$: 관측 데이터 $x_1, \dots, x_n$ 각각에 확률 $1/n$ 을 부여한 경험분포(empirical distribution)입니다.
    - $B$: 컴퓨터로 부트스트랩 표본을 반복 추출하는 횟수입니다.
    - $\boldsymbol{x}^{*b} = (x_1^{*b}, \dots, x_n^{*b})$: $\hat{F}$ 에서 복원추출로 뽑은 $b$ 번째 부트스트랩 표본입니다.
    - $\hat{\theta}^{*b} = s(\boldsymbol{x}^{*b})$: $b$ 번째 부트스트랩 표본으로 계산한 통계량입니다.
    - $\hat{\theta}^{*\cdot} = \frac{1}{B}\sum_{b=1}^B \hat{\theta}^{*b}$: $B$ 번 뽑아 얻은 부트스트랩 통계량들의 평균입니다.

    **단계별 전개**

    플러그인 원리는 진짜 표준오차 $\mathrm{se}_F(\hat{\theta}) = \sqrt{\mathrm{Var}_F(\hat{\theta})}$ 에서 미지의 $F$ 를 $\hat{F}$ 로 바꾸어 이상적 부트스트랩 표준오차 $\mathrm{se}_{\hat{F}}(\hat{\theta}^*)$ 를 구하는 것입니다. 표본평균 $\hat{\theta} = \bar{x}$ 인 경우를 손으로 직접 계산해 봅시다. 복원추출에서 첫 번째 뽑기 $x_1^*$ 는 $x_1, \dots, x_n$ 중 하나를 확률 $1/n$ 로 고르므로 그 평균과 분산은 다음과 같습니다.

    $$
    \mathbb{E}_{\hat{F}}[x_1^*] = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}, \qquad \mathrm{Var}_{\hat{F}}(x_1^*) = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2
    $$

    부트스트랩 표본의 $n$ 개 원소 $x_1^*, \dots, x_n^*$ 는 복원추출이므로 서로 독립입니다. 따라서 부트스트랩 평균 $\bar{x}^* = \frac{1}{n}\sum_{j=1}^n x_j^*$ 의 분산은 각 원소 분산의 합에 $1/n^2$ 을 곱한 값이 됩니다.

    $$
    \mathrm{Var}_{\hat{F}}(\bar{x}^*) = \frac{1}{n^2}\sum_{j=1}^n \mathrm{Var}_{\hat{F}}(x_j^*) = \frac{1}{n^2} \cdot n \left[\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2\right] = \frac{1}{n^2}\sum_{i=1}^n (x_i - \bar{x})^2
    $$

    그러나 중앙값이나 고윳값 비율처럼 복잡한 통계량 $\hat{\theta}^* = s(\boldsymbol{x}^*)$ 는 위와 같은 닫힌 공식을 구하기 어렵습니다. 그래서 $\hat{F}$ 에서 $B$ 번 독립으로 표본을 뽑아 얻은 $\hat{\theta}^{*1}, \dots, \hat{\theta}^{*B}$ 의 표본 표준편차로 $\sqrt{\mathrm{Var}_{\hat{F}}(\hat{\theta}^*)}$ 를 근사합니다.

    $$
    \widehat{\mathrm{se}}_{\mathrm{boot}}^2 = \frac{1}{B - 1}\sum_{b=1}^B \left(\hat{\theta}^{*b} - \hat{\theta}^{*\cdot}\right)^2 \;\xrightarrow{B \to \infty}\; \mathrm{Var}_{\hat{F}}(\hat{\theta}^*)
    $$

    분모가 $B$ 가 아니라 $B - 1$ 인 이유는, 모의실험 평균 $\hat{\theta}^{*\cdot}$ 를 빼면서 생기는 자유도 $1$ 손실을 보정해 $\widehat{\mathrm{se}}_{\mathrm{boot}}^2$ 의 기댓값이 정확히 $\mathrm{Var}_{\hat{F}}(\hat{\theta}^*)$ 가 되게 하기 위해서입니다.

    한 줄 직관: **부트스트랩은 '경험분포 $\hat{F}$ 에서 나올 수 있는 모든 재표집의 분산'을 $B$ 번의 난수 모의실험으로 근사하는 방법입니다.**

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [확률론 기초](../probability/index.md), [수치해석 기초](../numerical-analysis/index.md)

표준오차 계산에는 보통 $B = 200$회면 충분하고, 신뢰구간이나 분포 꼬리 추정에는 $B = 1{,}000 \sim 2{,}000$회를 씁니다.

학생 $n = 22$명의 5과목 시험 점수 데이터에서 상관행렬의 고윳값은 $3.463, 0.660, 0.447, 0.234, 0.197$이고 첫 번째 고윳값의 비율 통계량은 $\hat{\theta} = \lambda_1 / \sum \lambda_k = 0.693$입니다. $B = 2{,}000$회 부트스트랩을 수행하면 $\widehat{\mathrm{se}}_{\mathrm{boot}} = 0.075$를 얻습니다($\widehat{\mathrm{se}}_{\mathrm{jack}} = 0.083$). 부트스트랩 히스토그램은 왼쪽으로 강하게 치우쳐 있어 정규분포 가정이 맞지 않음을 드러내며, 부트스트랩 이후 잭나이프(jackknife-after-bootstrap)로 구한 $0.075$ 자체의 표준오차는 $0.022$입니다.

---

## 10.3 재표집 계획과 변형 기법 (Resampling Plans)

각 관측치에 부여하는 가중치 벡터 $\boldsymbol{P} = (P_1, \dots, P_n)'$($P_i \ge 0$, $\sum P_i = 1$)들의 집합을 재표집 단체(simplex) $\mathcal{S}_n$이라 하면, 원 표본은 중심 $\boldsymbol{P}_0 = (1/n, \dots, 1/n)'$에 놓입니다.

- **잭나이프**: $\boldsymbol{P}_{(i)} = (1,\dots,0,\dots,1)'/(n-1)$에 대응하며 중심에서 거리 $\|\boldsymbol{P}_{(i)} - \boldsymbol{P}_0\| = 1/\sqrt{n(n-1)}$에 위치합니다.
- **부트스트랩**: $\boldsymbol{N} \sim \mathrm{Mult}_n(n, \boldsymbol{P}_0)$에서 $\boldsymbol{P}^* = \boldsymbol{N}/n$을 뽑으며, 중심에서 잰 제곱근 평균 거리가 $\sqrt{(n-1)/n^2}$으로 잭나이프보다 $\sqrt{n}$배 멉니다. 서로 다른 부트스트랩 표본의 총 개수는 $\binom{2n-1}{n}$개($n=20$일 때 $6.9 \times 10^{10}$개)입니다.

??? note "수식 배경과 전개: 재표집 단체의 거리 $1/\sqrt{n(n-1)}$, $\sqrt{(n-1)/n^2}$ 및 $\binom{2n-1}{n}$ 유도"

    **기호와 배경**

    데이터 각 점에 몇 퍼센트의 가중치를 주는지를 벡터로 나타내면, 잭나이프와 부트스트랩이 원 표본에서 얼마나 멀리 떨어진 가중치를 탐색하는지 기하학적으로 비교할 수 있습니다.

    - $\boldsymbol{P} = (P_1, \dots, P_n)'$: $n$ 개 관측치에 할당한 가중치 열벡터입니다. 위첨자 $'$ 는 행벡터를 세로 열벡터로 바꾸는 전치(transpose) 기호입니다.
    - $\mathcal{S}_n$: 모든 성분이 $0$ 이상이고 합이 $1$ 인 가중치 벡터들이 이루는 도형(단체, simplex)입니다.
    - $\boldsymbol{P}_0 = (1/n, \dots, 1/n)'$: 모든 데이터에 동일한 무게를 준 원래 표본의 중심점입니다.
    - $\|\boldsymbol{v}\| = \sqrt{\sum_{j=1}^n v_j^2}$: 벡터 $\boldsymbol{v}$ 의 길이(유클리드 거리)입니다.
    - $\mathrm{Mult}_n(n, \boldsymbol{P}_0)$: $n$ 개 항목에 각각 확률 $1/n$ 을 부여해 총 $n$ 번 독립 추출했을 때 각 항목이 뽑힌 횟수 $\boldsymbol{N} = (N_1, \dots, N_n)'$ 가 따르는 다항분포입니다.
    - $\binom{m}{k} = \frac{m!}{k!(m-k)!}$: $m$ 개 자리 중 $k$ 개를 고르는 조합의 수입니다.

    **단계별 전개**

    **1) 잭나이프 점 $\boldsymbol{P}_{(i)}$ 와 중심 $\boldsymbol{P}_0$ 사이의 거리**

    $\boldsymbol{P}_{(i)}$ 는 $i$ 번째 성분만 $0$ 이고 나머지 $n - 1$ 개 성분은 모두 $\frac{1}{n - 1}$ 입니다. 따라서 차이 벡터 $\boldsymbol{P}_{(i)} - \boldsymbol{P}_0$ 의 $i$ 번째 성분은 $0 - \frac{1}{n} = -\frac{1}{n}$ 이고, 나머지 $n - 1$ 개 성분은 $\frac{1}{n - 1} - \frac{1}{n} = \frac{1}{n(n - 1)}$ 입니다. 각 성분을 제곱해 더하면 다음과 같습니다.

    $$
    \|\boldsymbol{P}_{(i)} - \boldsymbol{P}_0\|^2 = \left(-\frac{1}{n}\right)^2 + (n - 1)\left(\frac{1}{n(n - 1)}\right)^2 = \frac{1}{n^2} + \frac{1}{n^2(n - 1)} = \frac{(n - 1) + 1}{n^2(n - 1)} = \frac{1}{n(n - 1)}
    $$

    양변에 제곱근을 씌우면 거리 $\|\boldsymbol{P}_{(i)} - \boldsymbol{P}_0\| = 1/\sqrt{n(n - 1)}$ 을 얻습니다.

    **2) 부트스트랩 점 $\boldsymbol{P}^*$ 와 중심 $\boldsymbol{P}_0$ 사이의 제곱근 평균 거리**

    다항분포 $\boldsymbol{N} \sim \mathrm{Mult}_n(n, \boldsymbol{P}_0)$ 에서 각 성분 $N_j$ 는 성공 확률 $1/n$ 인 시행을 $n$ 번 반복한 이항분포 $\mathrm{Bin}(n, 1/n)$ 을 따릅니다. 따라서 평균과 분산은 다음과 같습니다.

    $$
    \mathbb{E}[N_j] = n \cdot \frac{1}{n} = 1, \qquad \mathrm{Var}(N_j) = n \cdot \frac{1}{n}\left(1 - \frac{1}{n}\right) = \frac{n - 1}{n}
    $$

    이제 $P_j^* = N_j / n$ 이므로 $\mathbb{E}[P_j^*] = 1/n$ 이고 $\mathrm{Var}(P_j^*) = \frac{1}{n^2}\mathrm{Var}(N_j) = \frac{n-1}{n^3}$ 입니다. 제곱 거리의 기댓값을 계산합니다.

    $$
    \mathbb{E}\left[\|\boldsymbol{P}^* - \boldsymbol{P}_0\|^2\right] = \sum_{j=1}^n \mathbb{E}\left[\left(P_j^* - \frac{1}{n}\right)^2\right] = \sum_{j=1}^n \mathrm{Var}(P_j^*) = n \cdot \frac{n - 1}{n^3} = \frac{n - 1}{n^2}
    $$

    제곱근을 씌우면 부트스트랩의 제곱근 평균 거리는 $\sqrt{(n - 1)/n^2}$ 입니다. 잭나이프 거리 $1/\sqrt{n(n - 1)}$ 로 나누면 $\frac{\sqrt{(n-1)/n^2}}{1/\sqrt{n(n-1)}} = \frac{n-1}{\sqrt{n}} \approx \sqrt{n}$ 배 더 멉니다.

    **3) 서로 다른 부트스트랩 표본의 총 개수 $\binom{2n - 1}{n}$**

    복원추출은 순서를 따지지 않으므로, 어떤 부트스트랩 표본이 나왔는지는 카운트 조합 $(N_1, \dots, N_n)$ ($N_j \ge 0$, $\sum_{j=1}^n N_j = n$)으로 완전히 결정됩니다. 이는 공 $n$ 개와 칸막이 $n - 1$ 개, 총 $2n - 1$ 개의 자리를 나열해 공이 놓일 $n$ 개 자리를 고르는 경우의 수(중복조합)와 같으므로 $\binom{2n - 1}{n}$ 개입니다.

    한 줄 직관: **잭나이프는 중심 바로 옆($\sim 1/n$)만 살짝 찔러 보고, 부트스트랩은 그보다 $\sqrt{n}$ 배 넓은 영역($\sim 1/\sqrt{n}$)까지 가중치를 흔들어 봅니다.**

    - **관련 기초 문서**: [선형대수학 기초](../linear-algebra/index.md), [확률론 기초](../probability/index.md)

재표집 단체 위에서는 다양한 변형이 가능합니다.
- **무한소 잭나이프(Infinitesimal jackknife)**: 중심에서 $\boldsymbol{P}_{(i)}$ 방향으로 $\epsilon \to 0$의 극한 기울기 $\tilde{D}_i$를 구해 $\widehat{\mathrm{se}}_{\mathrm{IJ}} = (\sum \tilde{D}_i^2 / n^2)^{1/2}$를 계산합니다.
- **다표본 부트스트랩**: 급성 골수성 백혈병(`AML`, $n=25$)과 급성 림프구성 백혈병(`ALL`, $n=47$) 유전자 발현 중앙값 차이 $\mathrm{mediff} = 0.968 - 0.733 = 0.235$를 각 군별 독립 재표집($B = 500$)으로 평가하면 $\widehat{\mathrm{se}}_{\mathrm{boot}} = 0.074$($0$에서 $3.18$ 표준오차 거리)를 얻습니다.
- **이동 블록 부트스트랩**: 시계열 데이터에서 시간 의존성을 보존하기 위해 길이 $m$의 연속 블록을 재표집합니다.
- **베이즈 부트스트랩**: 루빈(Rubin 1981)의 방법으로 $G_i \stackrel{\mathrm{iid}}{\sim} \mathrm{Gam}(1, 1)$을 이용해 $P_i^* = G_i / \sum G_j$를 생성하며, 공분산은 일반 부트스트랩($1/n$ 인자)보다 약간 작은 $1/(n+1)$ 인자를 갖습니다.

??? note "수식 배경과 전개: 베이즈 부트스트랩의 디리클레 가중치 공분산과 $1/(n+1)$ 인자"

    **기호와 배경**

    부트스트랩이 가중치를 정수 비율($0/n, 1/n, 2/n, \dots$)로만 바꾸는 대신, 연속적인 양수 난수를 뽑아 합이 $1$ 이 되도록 나누어 매끄러운 가중치를 만드는 방법이 베이즈 부트스트랩입니다.

    - $\stackrel{\mathrm{iid}}{\sim}$: 서로 독립이고 동일한 확률분포를 따른다(independent and identically distributed)는 뜻입니다.
    - $\mathrm{Gam}(1, 1)$: 형상 모수와 척도 모수가 모두 $1$ 인 감마 분포로, 평균과 분산이 모두 $1$ 인 표준 지수분포 $\mathrm{Exp}(1)$ 과 같습니다.
    - $S = \sum_{j=1}^n G_j$: $n$ 개의 독립적인 감마 확률변수 $G_1, \dots, G_n$ 을 모두 더한 합입니다.
    - $\mathrm{Var}(X),\, \mathrm{Cov}(X, Y)$: 각각 확률변수 $X$ 의 분산과 두 변수 $X, Y$ 사이의 공분산입니다.

    **단계별 전개**

    $G_i \stackrel{\mathrm{iid}}{\sim} \mathrm{Gam}(1, 1)$ 이므로 $\mathbb{E}[G_i] = 1$, $\mathrm{Var}(G_i) = 1$, 따라서 $\mathbb{E}[G_i^2] = \mathrm{Var}(G_i) + (\mathbb{E}[G_i])^2 = 1 + 1 = 2$ 입니다. 이제 합 $S = \sum_{j=1}^n G_j$ 를 생각하면 평균과 분산은 다음과 같습니다.

    $$
    \mathbb{E}[S] = n, \qquad \mathrm{Var}(S) = n, \qquad \mathbb{E}[S^2] = \mathrm{Var}(S) + (\mathbb{E}[S])^2 = n + n^2 = n(n + 1)
    $$

    독립인 감마 분포의 중요한 성질에 의해, 비율 벡터 $\boldsymbol{P}^* = (G_1/S, \dots, G_n/S)'$ (디리클레 분포 $\mathrm{Dirichlet}(1, \dots, 1)$)는 전체 합 $S$ 와 서로 독립입니다. 먼저 대칭성과 $\sum_{i=1}^n P_i^* = 1$ 에 의해 $\mathbb{E}[P_i^*] = 1/n$ 입니다. 이제 $G_i = P_i^* S$ 에서 양변 제곱의 기댓값을 취하면 독립성 덕분에 곱의 기댓값이 분리됩니다.

    $$
    \mathbb{E}[G_i^2] = \mathbb{E}[(P_i^*)^2]\,\mathbb{E}[S^2] \implies 2 = \mathbb{E}[(P_i^*)^2] \cdot n(n + 1) \implies \mathbb{E}[(P_i^*)^2] = \frac{2}{n(n + 1)}
    $$

    따라서 $P_i^*$ 의 분산은 다음과 같이 계산됩니다.

    $$
    \mathrm{Var}(P_i^*) = \mathbb{E}[(P_i^*)^2] - \left(\mathbb{E}[P_i^*]\right)^2 = \frac{2}{n(n + 1)} - \frac{1}{n^2} = \frac{2n - (n + 1)}{n^2(n + 1)} = \frac{1}{n + 1}\cdot\frac{n - 1}{n^2}
    $$

    서로 다른 인덱스 $i \neq j$ 에 대해서는 $\mathbb{E}[G_i G_j] = \mathbb{E}[G_i]\mathbb{E}[G_j] = 1$ 이므로 같은 방법으로 공분산을 얻습니다.

    $$
    \mathbb{E}[P_i^* P_j^*] = \frac{\mathbb{E}[G_i G_j]}{\mathbb{E}[S^2]} = \frac{1}{n(n + 1)} \implies \mathrm{Cov}(P_i^*, P_j^*) = \frac{1}{n(n + 1)} - \frac{1}{n^2} = -\frac{1}{n + 1}\cdot\frac{1}{n^2}
    $$

    앞서 구한 비모수 부트스트랩의 분산 $\frac{1}{n}\cdot\frac{n-1}{n^2}$ 및 공분산 $-\frac{1}{n}\cdot\frac{1}{n^2}$ 과 비교하면, $1/n$ 인자가 정확히 $1/(n+1)$ 로 줄어들었음을 확인할 수 있습니다.

    한 줄 직관: **지수분포 난수로 만든 연속 가중치는 정수 복원추출과 거의 똑같이 움직이되, 분산과 공분산 크기만 $n/(n+1)$ 배로 살짝 줄어듭니다.**

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [확률론 기초](../probability/index.md)

---

## 10.4 모수적 부트스트랩 (The Parametric Bootstrap)

완전 비모수적 $\hat{F}$ 대신 데이터에서 추정한 모수적 밀도 $f_{\hat{\mu}}$에서 표본을 재추출하는 방식을 **모수적 부트스트랩**이라 합니다.

신장 기능 데이터(`gfr`, $32$개 구간)에 린지 방법(푸아송 다항 회귀)으로 분포를 적합하고 $B = 200$회 모수적 부트스트랩을 수행하면, 자유도 $\mathrm{df} = 3, 4$가 편향과 분산의 균형을 이룹니다(예: `gfr` $= 56.5$, $\mathrm{df} = 4$에서 모수적 표준편차 $1.79$ vs 비모수 이항 표준편차 $4.35$). 앞서 본 학생 점수 고윳값 비율에서도 다변량 정규분포 $\mathcal{N}_5(\bar{\boldsymbol{x}}, \hat{\boldsymbol{\Sigma}})$에서 모수적 부트스트랩($B = 2{,}000$)을 수행하면 $\widehat{\mathrm{se}}_{\mathrm{boot}} = 0.070$으로 비모수($0.075$)보다 작게 나와 정규화 효과를 보입니다.

---

## 10.5 영향 함수와 로버스트 추정 (Influence Functions and Robust Estimation)

통계량 $T(F)$에 점 $x$의 질량을 아주 조금($\epsilon$) 섞었을 때의 민감도를 **영향 함수(influence function)**라 합니다.

$$
\mathrm{IF}(x) = \lim_{\epsilon \to 0} \frac{T((1 - \epsilon)F + \epsilon \delta_x) - T(F)}{\epsilon}
$$

매끄러운 통계량은 $\hat{\theta} \;\dot{\approx}\; \theta + \frac{1}{n}\sum_{i=1}^n \mathrm{IF}(x_i)$로 근사되므로, 점근 분산은 $\mathrm{var}\{\hat{\theta}\} \;\dot{\approx}\; \frac{1}{n}\mathrm{var}\{\mathrm{IF}(x)\}$입니다. 표본평균은 $\mathrm{IF}(x) = x - \theta$로 유계가 아니어서 이상치에 취약합니다. 반면 양쪽 $\alpha$ 비율을 잘라 내는 절사평균(trimmed mean)은 유계인 영향 함수 $\mathrm{IF}_\alpha(x) = (W(x) - \theta_{\mathrm{wins}}(\alpha)) / (1 - 2\alpha)$($W(x)$는 윈저화 값)를 갖습니다.

??? note "수식 배경과 전개: 영향 함수 $\mathrm{IF}(x)$ 로부터 선형 근사와 점근 분산 유도"

    **기호와 배경**

    데이터 한 점이 결과에 얼마나 큰 충격을 주는지를 측정하면, 어떤 추정량이 이상치에 민감하고 어떤 추정량이 튼튼한지(robust) 수학적으로 판별할 수 있습니다.

    - $T(F)$: 확률분포 $F$ 를 입력받아 통계량(예: 평균, 중앙값)을 출력하는 함수입니다. 따라서 참값은 $\theta = T(F)$, 표본 추정량은 $\hat{\theta} = T(\hat{F})$ 입니다.
    - $\delta_x$: 점 $x$ 에 확률 $1$ 이 몰려 있는 점질량 분포(디랙 델타 분포)입니다.
    - $\epsilon$: 전체 분포에 새 점 $x$ 를 아주 조금($0$ 에 가까운 비율로) 섞는 비중입니다.
    - $\lim_{\epsilon \to 0}$: $\epsilon$ 을 $0$ 에 한없이 가깝게 보냈을 때의 극한값(미분 기울기)입니다.
    - $\dot{\approx}$: 표본 크기 $n$ 이 클 때 두 식이 점근적으로 거의 같다는 뜻입니다.

    **단계별 전개**

    **1) 표본평균의 영향 함수 계산**

    분포 $F$ 의 평균 기능은 $T(F) = \mathbb{E}_F[X] = \theta$ 입니다. 여기에 점 $x$ 를 $\epsilon$ 만큼 섞은 혼합분포 $(1 - \epsilon)F + \epsilon \delta_x$ 의 평균을 구하면 다음과 같습니다.

    $$
    T\big((1 - \epsilon)F + \epsilon \delta_x\big) = (1 - \epsilon)\theta + \epsilon x = \theta + \epsilon(x - \theta)
    $$

    따라서 영향 함수 정의에 대입하면 $\epsilon$ 이 약분되어 곧바로 $\mathrm{IF}(x)$ 를 얻습니다.

    $$
    \mathrm{IF}(x) = \lim_{\epsilon \to 0} \frac{\big[\theta + \epsilon(x - \theta)\big] - \theta}{\epsilon} = x - \theta
    $$

    이 식은 $x$ 가 극단적으로 커질수록 $\mathrm{IF}(x)$ 도 끝없이 커지므로(비유계, unbounded) 표본평균이 이상치 하나에도 크게 흔들림을 보여 줍니다. 반면 절사평균에서는 양쪽 끝 $\alpha$ 구간 밖의 값 $x$ 가 경계값으로 잘려 나간 윈저화 값 $W(x)$ 로 대체되므로 $|\mathrm{IF}_\alpha(x)|$ 가 일정 한도를 넘지 않습니다.

    **2) 선형 근사와 점근 분산 $\frac{1}{n}\mathrm{var}\{\mathrm{IF}(x)\}$ 유도**

    경험분포 $\hat{F} = \frac{1}{n}\sum_{i=1}^n \delta_{x_i}$ 는 참분포 $F$ 에서 각 관측치 $x_i$ 쪽으로 $\frac{1}{n}$ 씩 이동한 분포 $\hat{F} = F + \frac{1}{n}\sum_{i=1}^n (\delta_{x_i} - F)$ 로 볼 수 있습니다. $T$ 가 매끄러운 함수라면 미분의 1차 테일러 근사처럼 각 점 $x_i$ 의 영향력을 더해 다음 근사식을 얻습니다.

    $$
    \hat{\theta} = T(\hat{F}) \;\dot{\approx}\; T(F) + \frac{1}{n}\sum_{i=1}^n \mathrm{IF}(x_i) = \theta + \frac{1}{n}\sum_{i=1}^n \mathrm{IF}(x_i)
    $$

    표본 $x_1, \dots, x_n$ 은 서로 독립이므로 $\mathrm{IF}(x_1), \dots, \mathrm{IF}(x_n)$ 도 서로 독립이고 동일한 분산을 가집니다. 양변의 분산을 구하면 상수 $\theta$ 는 사라지고 합의 분산으로 전개됩니다.

    $$
    \mathrm{var}\{\hat{\theta}\} \;\dot{\approx}\; \mathrm{var}\left\{\frac{1}{n}\sum_{i=1}^n \mathrm{IF}(x_i)\right\} = \frac{1}{n^2}\sum_{i=1}^n \mathrm{var}\{\mathrm{IF}(x_i)\} = \frac{1}{n}\mathrm{var}\{\mathrm{IF}(x)\}
    $$

    한 줄 직관: **영향 함수는 관측치 한 개가 추정량에 주는 일차 미분 기울기이며, 복잡한 통계량도 큰 표본에서는 이 기울기들의 평균처럼 행동합니다.**

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [실해석학 기초](../real-analysis/index.md), [확률론 기초](../probability/index.md)

`ALL` 백혈병 데이터($n = 47$)에 대해 절사 비율 $\alpha$별로 $B = 1{,}000$회 부트스트랩을 수행하면 $\alpha = 0$(평균)에서 $0.752$($\mathrm{sd} = 0.040$), $\alpha = 0.2$에서 $0.720$($\mathrm{sd} = 0.035$), $\alpha = 0.5$(중앙값)에서 $0.733$($\mathrm{sd} = 0.053$)을 얻어 $\alpha = 0.2$ 절사평균이 가장 낮은 분산을 보입니다. 경험적 영향 함수(무한소 잭나이프) 표준오차는 매끄러운 절사 구간($\alpha \le 0.3$)에서 부트스트랩과 일치하지만, 영향 함수가 불연속인 중앙값($\alpha = 0.5$)에서는 잘 맞지 않습니다.

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **잭나이프** | 하나씩 제외한 부분 표본으로 비모수 표준오차 계산 | $\widehat{\mathrm{se}}_{\mathrm{jack}} = \left[\frac{n-1}{n}\sum(\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)})^2\right]^{1/2}$ |
| **비모수 부트스트랩** | 경험분포 $\hat{F}$에서 복원추출하는 플러그인 원리 | 시험 고윳값 비율 $\hat{\theta}=0.693$, $\widehat{\mathrm{se}}_{\mathrm{boot}}=0.075$ |
| **재표집 변형** | 단체 $\mathcal{S}_n$ 위에서 무한소 잭나이프, 블록, 베이즈 변형 | `AML` vs `ALL` $\mathrm{mediff}=0.235 \pm 0.074$ |
| **모수적 부트스트랩** | 적합 모형 $f_{\hat{\mu}}$에서 표본을 생성해 분산 정규화 | `gfr` $\mathrm{df}=4$: 모수 $1.79$ vs 비모수 $4.35$ |
| **영향 함수** | 이상치 민감도 측정 및 로버스트 절사평균 평가 | `ALL` $\alpha=0.2$ 절사평균 $\mathrm{sd}=0.035$ (최소) |

10장에서는 재표집으로 표준오차를 구하는 방법을 살펴보았습니다. 11장에서는 부트스트랩 분포를 한 걸음 더 밀고 나가 정확한 비모수 **신뢰구간(BCa 등)**을 구성하는 기법을 다룹니다.
