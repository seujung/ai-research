---
title: 20. 모형 선택 이후의 추론
tags:
  - math
  - statistics
  - statistical-inference
  - post-selection-inference
  - tweedie
  - fcr
---

# 20. 모형 선택 이후의 추론

고전적인 모형 선택 이론은 정규 회귀 모형 안에서의 $F$-검정에 집중했고, 선택이 끝난 뒤의 추론(예: 적합된 회귀 곡선의 표준오차 계산)은 모형 선택 과정을 무시한 채 수행했습니다.
이산적인 모형 선택과 연속적인 회귀 추론의 결합을 간단한 수식으로 기술하기 어려웠기 때문입니다.
전자 계산의 발전은 데이터 기반 모형 선택이 유발하는 추가 변동성을 정직하게 반영하는 분석을 가능하게 했습니다.

원서는 **콜레스테롤 데이터**로 문제를 제시합니다.
콜레스테롤 저하제 콜레스티라민(cholestyramine)을 평균 7년간 복용한 남성 $n = 164$ 명에 대해 콜레스테롤 감소량 $d_i$ 와 표준정규분포 $N(0, 1)$ 로 변환한 복약 순응도 $c_i$ 를 관측했습니다.
$0$ 차부터 $6$ 차까지의 다항회귀 모형에 $C_p$ 기준을 적용하면 3차 모형($J = 3$, $C_p = 667$)이 최소값으로 선택됩니다.
이 장은 모형 선택 과정까지 포함해 추정량의 정확도와 편향을 어떻게 다룰지 네 가지 관점에서 살펴봅니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 20: Inference After Model Selection (p. 394–420)
    - 주요 예시: 콜레스테롤 데이터 ($n = 164$), 당뇨병 데이터 ($n = 442$, $p = 10$), 전립선암 유전자 데이터 ($N = 6033$)

## 20.1 동시 신뢰구간

### 셰페(Scheffé) 동시 신뢰구간

관심 모수의 목록 $\mathcal{C} = \{\theta_1, \dots, \theta_J\}$ 에 속한 모든 모수를 동시에 일정 확률(예: $0.95$)로 포함하는 구간을 **동시 신뢰구간(simultaneous confidence intervals)** 이라고 합니다.
당뇨병 데이터($n = 442$, $p = 10$, $\hat{\sigma} = 54.2$, 자유도 $q = 432$)의 정규 선형 모형 $\hat{\beta} \sim N_p(\beta, \sigma^2 V)$, $V = (X^\top X)^{-1}$ 에서 개별 95% Student-$t$ 구간은 다음과 같습니다.

$$
\hat{\beta}_j \pm \hat{\sigma} V_{jj}^{1/2} t_{q}^{.975} \qquad (t_{432}^{.975} = 1.97)
$$

개별 구간은 각각 95% 피복률을 가지지만, $10$ 개 중 적어도 하나가 참값을 벗어날 확률은 5%보다 큽니다.
**셰페의 방법**은 피벗 통계량 $Q = (\hat{\beta} - \beta)^\top V^{-1}(\hat{\beta} - \beta) / \hat{\sigma}^2 \sim p F_{p, q}$ 가 정의하는 타원체 신뢰영역 $E$ 에서 출발합니다.
$p F_{p, q}$ 분포의 $\alpha$-분위수를 $(k_{p, q}^{(\alpha)})^2$ 로 두면, 임의의 선형 결합 $\beta_c = c^\top \beta$ 에 대해 다음 구간이 동시 피복 확률 $\alpha$ 를 만족합니다.

$$
\hat{\beta}_c \pm \hat{\sigma} (c^\top V c)^{1/2} k_{p, q}^{(\alpha)}
$$

??? note "수식 배경과 전개: 타원체 신뢰영역에서 임의의 선형 결합 동시 신뢰구간(셰페) 유도"

    - **기호와 배경**: $\hat{\beta} \sim N_p(\beta, \sigma^2 V)$ 는 $p$ 차원 모수 추정량 $\hat{\beta}$ 가 참값 $\beta$ 를 평균으로, 공분산 행렬 $\sigma^2 V$ 를 퍼짐으로 갖는 다변량 정규분포를 따른다는 뜻입니다. $V = (X^\top X)^{-1}$ 의 대각원소 $V_{jj}$ 에 $\sigma^2$ 을 곱한 것이 $j$ 번째 계수의 분산이고, $c^\top \beta = \sum_{j=1}^p c_j \beta_j$ 는 가중치 벡터 $c$ 로 만든 임의의 선형 결합입니다. $F_{p, q}$ 는 자유도 $(p, q)$ 인 $F$-분포이고, $(k_{p, q}^{(\alpha)})^2$ 는 $p F_{p, q}$ 분포에서 아래쪽 확률이 $\alpha$ 가 되는 경계값(분위수)입니다. 데이터를 보고 난 뒤 사후에 어떤 대비(선형 결합 $c$)를 골라도 전체 신뢰수준 $\alpha$ 가 깨지지 않도록 보장하기 위해 유도합니다.

    - **단계별 전개**:

    1. **타원체 신뢰영역 $E$ 의 출발점**: 정규 회귀 모형에서 잔차 분산 추정량 $\hat{\sigma}^2$ (자유도 $q = n - p$)을 쓸 때 피벗 통계량 $Q = \frac{(\hat{\beta} - \beta)^\top V^{-1}(\hat{\beta} - \beta)}{\hat{\sigma}^2}$ 은 $p F_{p, q}$ 분포를 따릅니다. 따라서 다음 타원체 집합 $E$ 가 참 벡터 $\beta$ 를 포함할 확률은 정확히 $\alpha$ (예: $0.95$)입니다.

    $$
    E = \left\{ \beta \in \mathbb{R}^p : (\hat{\beta} - \beta)^\top V^{-1} (\hat{\beta} - \beta) \le \hat{\sigma}^2 \left(k_{p, q}^{(\alpha)}\right)^2 \right\}
    $$

    2. **임의의 방향 $c$ 로 타원체를 사영하기**: $E$ 안에 참값 $\beta$ 가 들어 있다면, 어떤 벡터 $c \in \mathbb{R}^p$ 를 고르더라도 $\beta_c = c^\top \beta$ 와 $\hat{\beta}_c = c^\top \hat{\beta}$ 의 차이 $|c^\top(\hat{\beta} - \beta)|$ 는 $E$ 위에서의 최댓값보다 클 수 없습니다. 양정치 행렬 $V$ 의 제곱근 행렬 $V^{1/2}$ 과 역제곱근 $V^{-1/2}$ 을 이용해 $u = V^{-1/2}(\hat{\beta} - \beta)$ 와 $v = V^{1/2} c$ 로 변수를 바꿉니다. 그러면 $v^\top u = c^\top V^{1/2} V^{-1/2}(\hat{\beta} - \beta) = c^\top (\hat{\beta} - \beta)$ 이고, 타원체 조건은 유클리드 길이 제곱 조건 $\|u\|_2^2 = u^\top u \le \hat{\sigma}^2 (k_{p, q}^{(\alpha)})^2$ 로 단순해집니다.

    3. **코시–슈바르츠 부등식 적용**: 두 벡터의 내적 크기는 각 길이의 곱을 넘지 못하므로($|v^\top u| \le \|v\|_2 \|u\|_2$), 타원체 $E$ 위의 모든 $\beta$ 와 모든 $c$ 에 대해 동시에 다음 부등식이 성립합니다.

    $$
    |c^\top \hat{\beta} - c^\top \beta| = |v^\top u| \le \|v\|_2 \|u\|_2 \le (c^\top V c)^{1/2} \cdot \hat{\sigma} k_{p, q}^{(\alpha)}
    $$

    게다가 $u$ 가 $v$ 와 같은 방향을 향하도록 잡으면 등호까지 성립하므로, "$\beta \in E$ 이다"와 "모든 $c$ 에 대해 $\beta_c \in \hat{\beta}_c \pm \hat{\sigma}(c^\top V c)^{1/2} k_{p, q}^{(\alpha)}$ 이다"는 완전히 동치입니다. **직관**: $p$ 차원 럭비공(타원체)을 어느 각도 $c$ 에서 그림자로 비춰도, 그 그림자의 폭은 럭비공 자체가 모든 방향에 대해 갖는 최대 너비를 넘지 못합니다.

    - **관련 기초 문서**: [선형대수](../linear-algebra/index.md), [2. 빈도주의 추론](02-frequentist-inference.md), [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md)

당뇨병 데이터($p = 10, q = 432, \alpha = 0.95$)에서 $k_{10, 432}^{(.95)} = 4.30$ 이므로 셰페 구간은 $t$-구간보다 $2.19$ 배 넓습니다.
데이터를 본 뒤에 어떤 선형 결합 $c$ 를 골라도 유효하지만, 구간이 지나치게 넓어지고 피셔적 관점에서 개별 사례에 대해서는 "정확하지만 올바르지 않은(accurate without being correct)" 결과를 냅니다.
쌍별 차이 $\beta_i - \beta_j$ 로 관심 목록을 제한하면 투키(Tukey)의 스튜던트화 범위 구간이 더 좁은 동시 구간을 제공합니다.

### 거짓 피복률(FCR)과 $\text{BY}_q$ 알고리즘

$N$ 개의 독립 정규 통계량 $z_i \sim N(\mu_i, 1)$ 에 대해 FDR 제어를 적용해 $R$ 개를 기각한 뒤, 선택된 $R$ 개에 대해 통상적인 95% 구간 $\hat{\mu}_i \pm 1.96$ 을 씌우면 선택 편향으로 인해 과소 피복이 발생합니다.
선택된 $R$ 개 구간 중 참값 $\mu_i$ 를 포함하지 않는 개수 $r$ 의 기대 비율을 **거짓 피복률(false-coverage rate, FCR)** 이라고 정의합니다.

$$
\text{FCR}(A) = E\{r / R\}
$$

벤야미니–예쿠티엘리($\text{BY}_q$) 알고리즘은 다음 절차로 $\text{FCR} \le q$ 를 보장합니다.

1. 단측 $p$-값 $p_i = \Phi(z_i)$ 를 오름차순으로 정렬합니다.
2. $\text{BH}_q$ 절차로 $R = \max\{i : p_{(i)} \le i q / N\}$ 을 계산해 $R$ 개 가설을 기각합니다.
3. 선택된 $R$ 개 사례마다 $\alpha_R = 1 - Rq / N$ 분위수 $z^{(\alpha_R)} = \Phi^{-1}(\alpha_R)$ 를 써서 구간을 구성합니다.

$$
\mu_i \in z_i \pm z^{(\alpha_R)}
$$

??? note "수식 배경과 전개: $\text{BY}_q$ 절차가 거짓 피복률(FCR)을 $q$ 이하로 제어하는 원리"

    - **기호와 배경**: $\text{FCR} = E\{r/R\}$ 에서 $R$ 은 선택(기각)된 가설의 개수, $r$ 은 그중 참값 $\mu_i$ 가 신뢰구간 밖에 떨어져 틀린 개수이며 $E\{\cdot\}$ 는 기댓값(평균)입니다. $\Phi(z)$ 는 표준정규분포 $N(0, 1)$ 의 누적분포함수(왼쪽 면적)이고, $\Phi^{-1}(\alpha_R)$ 은 그 역함수로 왼쪽 면적이 $\alpha_R$ 이 되는 경계값 $z^{(\alpha_R)}$ 입니다. $p_{(i)}$ 는 $p$-값들을 작은 순서대로 세웠을 때 $i$ 번째 값입니다. 수천 개 중 두드러진 $R$ 개만 골라 구간을 만들면 극단적 잡음이 몰려 오답률이 치솟으므로, 선택 비율 $R/N$ 에 맞춰 구간 폭을 넓혀 주어야 합니다.

    - **단계별 전개**:

    1. **왜 통상적인 구간 $z_i \pm 1.96$ 이 깨지는가**: 어떤 사례가 선택되었다는 조건($z_i \le -2.77$ 등) 아래에서는 관측치 $z_i = \mu_i + \varepsilon_i$ 에 이미 큰 음의 잡음 $\varepsilon_i$ 가 섞여 있을 가능성이 높습니다. 선택된 사례만 모아 구간을 씌우면 전체 평균의 $5\%$ 가 아니라 훨씬 높은 비율로 참값 $\mu_i$ 를 놓치게 됩니다.

    2. **선택 수 $R$ 을 반영한 임계값 $\alpha_R = 1 - Rq/N$ 의 작동 원리**: 먼저 $\text{BH}_q$ 절차로 $R$ 개를 골라냅니다. 이제 $i$ 번째 사례가 선택되고 동시에 구간에서 빗나갈 확률을 전체 합으로 계산해 봅니다. $i$ 번째를 제외한 나머지 $N-1$ 개가 고정될 때(혹은 $R$ 이 $z_i$ 와 독립적으로 $k$ 로 정해지는 근사 상황에서), 선택된 $R$ 개를 분모에 두고 각 사례마다 구간을 빗나갈 허용 확률을 $\frac{Rq}{N}$ 수준으로 맞추면, 기대 비피복 비율은 다음과 같이 상쇄됩니다.

    $$
    \text{FCR} = \sum_{i=1}^N \mathbb{E}\!\left[ \frac{\mathbf{1}\{i \text{ 선택됨 AND } \mu_i \notin CI_i\}}{R} \right] \le \sum_{i=1}^N \frac{1}{N} q = q
    $$

    여기서 지시함수 $\mathbf{1}\{\cdot\}$ 는 괄호 안 사건이 참이면 $1$, 거짓이면 $0$ 을 뜻합니다. 즉, 전체 $N$ 개 중 $R$ 개만 뽑았으므로 개별 구간의 오차 확률을 원래 $q$ 보다 $R/N$ 배만큼 더 엄격하게($1 - \alpha_R = Rq/N$) 줄여 두면, 분모 $R$ 로 나눌 때 $R$ 이 약분되고 $N$ 개를 합해도 최종 기대 비율이 $q$ 이하로 묶입니다. (양측 검정·양측 구간의 대칭 설정에서는 양쪽 꼬리 합이 $Rq/N$ 이 되도록 $\alpha_R = 1 - Rq/(2N)$ 을 씁니다.)

    3. **비교용 베이즈 사후 신용구간 $\frac{z_i - 3}{2} \pm \frac{1.96}{\sqrt{2}}$ 의 유도**: 본문 시뮬레이션의 비귀무 사전분포 $\mu \sim N(-3, 1)$ 과 관측 모형 $z \mid \mu \sim N(\mu, 1)$ 을 결합하면, 사후 정밀도(분산의 역수)는 사전 정밀도 $1$ 과 우도 정밀도 $1$ 의 합인 $2$ 가 됩니다. 따라서 사후분산은 $\frac{1}{2}$ (표준편차 $\frac{1}{\sqrt{2}}$), 사후평균은 정밀도 가중평균인 $\frac{1\cdot(-3) + 1\cdot z_i}{1+1} = \frac{z_i - 3}{2}$ 가 됩니다. **직관**: $\text{BY}_q$ 는 사전분포 정보 없이 어떤 선택 상황에서도 $\text{FCR} \le q$ 를 방어해야 하므로 수축 없이 폭만 2배로 넓혀 보수적인 구간을 내놓습니다.

    - **관련 기초 문서**: [15장. 대규모 가설 검정과 FDR](15-large-scale-testing-fdr.md), [3. 베이즈 추론](03-bayesian-inference.md), [확률론](../probability/index.md)

원서의 시뮬레이션($N = 10,000$, 귀무 $9,000$ 개 $\mu_i = 0$, 비귀무 $1,000$ 개 $\mu_i \sim N(-3, 1)$, $q = 0.05$)에서 $\text{BY}_q$ 는 $z_i \le -2.77$ 인 $R = 565$ 개를 선택했습니다.
이 중 $14$ 개가 실제 귀무 사례였고 비피복은 총 $17$ 건으로 $\text{FCR} = 17/565 = 0.030 \le 0.05$ 를 달성했습니다.
그러나 실제 베이즈 사후 95% 신용구간 $\mu_i \in \frac{z_i - 3}{2} \pm \frac{1.96}{\sqrt{2}}$ 와 비교하면, $\text{BY}_q$ 구간은 너비가 2배 넓고 $z$ 에 대한 기울기도 $1$ 대 $1/2$ 로 2배 커서 극단적인 $z_i$ 의 위치를 부정확하게 제시합니다.

## 20.2 모형 선택 이후의 정확도

콜레스테롤 데이터($n = 164$)에서 $C_p$/OLS 알고리즘으로 추정한 적합 곡선의 정확도를 재기 위해 $B = 4,000$ 회 비모수 부트스트랩을 수행했습니다.
매 부트스트랩 표본 $x^*$ 마다 $C_p$ 모형 선택을 다시 실행하는 적응형(adaptive) 추정량을 $\hat{\theta}_c^* = t(c; x^*)$ 로, 차수를 $3$ 으로 고정한 추정량을 고정형(fixed)으로 비교했습니다.

- $c = -2.0$ 에서 적응형 부트스트랩 표준오차는 $5.98$, 고정형은 $3.97$ 이었습니다.
- $-2.2 \le c \le 2$ 전 구간에서 적응형 표준오차는 고정형보다 평균 $43\%$ 더 컸습니다. 즉 모형 선택을 무시하면 95% 신뢰구간이 약 $43\%$ 너무 짧아집니다.

또한 모형 선택은 데이터가 경계를 넘을 때 추정량이 급격히 바뀌는 **불연속성(jumpiness)** 을 만듭니다.
$4,000$ 개 부트스트랩 표본 중 $19\%$ 에서 $C_p$ 가 선형 회귀($m^* = 1$)를 선택했고, 이때 $c = -2.0$ 의 추정값 분포가 약 $10$ 단위 아래로 이동했습니다.

이를 완화하는 방법이 **배깅(bagging)** 또는 **부트스트랩 평활화(bootstrap smoothing)** 입니다.

$$
s_c(x) = \frac{1}{B} \sum_{b=1}^B t(c; x^{*b})
$$

평균화를 거치면 불연속 경계를 지나도 추정량이 매끄럽게 변하며, 콜레스테롤 데이터에서 표준오차가 적응형 대비 약 $12\%$ 감소했습니다(평균 비율 $\text{adaptive}/\text{smoothed} = 1.14$).
**정리 20.2(무한소 잭나이프)** 에 따르면, 이중 부트스트랩을 돌리지 않고도 각 표본에서 관측치 $x_j$ 가 뽑힌 횟수 $N_{bj}$ 와 $t_b^* = t(c; x^{*b})$ 의 공분산 $\text{cov}_j = \frac{1}{B}\sum_{b=1}^B (N_{bj} - N_{\cdot j})(t_b^* - t_\cdot^*)$ 만으로 배깅 추정량의 표준오차를 바로 계산합니다.

$$
\widehat{\text{se}}_{\text{IJ}}[s_c(x)] = \left( \sum_{j=1}^n \text{cov}_j^2 \right)^{1/2}, \qquad \frac{\widehat{\text{se}}_{\text{IJ}}[s_c(x)]}{\widehat{\text{se}}_{\text{boot}}[t(c; x)]} \le 1
$$

??? note "수식 배경과 전개: 배깅 추정량의 무한소 잭나이프 표준오차 공식 유도"

    - **기호와 배경**: $x^{*b}$ 는 원래 데이터 $n$ 개에서 중복을 허용해 $n$ 개를 다시 뽑은 $b$ 번째 부트스트랩 표본입니다. $N_{bj}$ 는 그 $b$ 번째 표본에 원래 $j$ 번째 관측치 $x_j$ 가 몇 번 들어갔는지 세는 횟수($0, 1, 2, \dots$)이고, $N_{\cdot j} = \frac{1}{B}\sum_{b=1}^B N_{bj}$ 는 그 평균(충분히 큰 $B$ 에서 약 $1$)입니다. $t_b^* = t(c; x^{*b})$ 는 $b$ 번째 표본의 예측값이고, $\text{cov}_j$ 는 $N_{bj}$ 와 $t_b^*$ 가 함께 오르내리는 정도(표본 공분산)입니다. 배깅된 예측치 $s_c(x)$ 의 표준오차를 구하려고 부트스트랩 안에서 또 부트스트랩을 돌리면 계산량이 $B^2$ 배로 폭증하므로, 1회 부트스트랩 결과만으로 표준오차를 얻기 위해 무한소 잭나이프를 씁니다.

    - **단계별 전개**:

    1. **부트스트랩 표본을 가중치 벡터로 보기**: 각 부트스트랩 표본은 $n$ 개 데이터에 가중치 $w_j^{*b} = \frac{N_{bj}}{n}$ 을 준 것과 같습니다. 여기서 횟수 벡터 $(N_{b1}, \dots, N_{bn})$ 는 다항분포 $\text{Mult}_n(n, (\frac{1}{n}, \dots, \frac{1}{n}))$ 를 따르므로 각 성분의 기댓값은 $1$, 분산은 $1 - \frac{1}{n}$, 서로 다른 $j \neq k$ 사이의 공분산은 $-\frac{1}{n}$ 입니다.

    2. **부트스트랩 예측값의 선형 근사와 공분산 계산**: 경험분포 가중치를 균등 가중치 $p_0 = (\frac{1}{n}, \dots, \frac{1}{n})$ 에서 아주 조금 움직일 때 통계량 $S(p)$ 가 변하는 기울기(영향함수 성분)를 $\dot{S}_j$ ($\sum_{j=1}^n \dot{S}_j = 0$ 조건)라 하면, 다항 가중치에서의 1차 테일러 근사는 다음과 같습니다.

    $$
    t_b^* \approx \bar{t}^* + \sum_{k=1}^n \frac{\dot{S}_k}{n} (N_{bk} - 1)
    $$

    이제 $N_{bj}$ 와 위 선형 근사식의 공분산을 계산합니다. $\sum_{k \neq j} \dot{S}_k = -\dot{S}_j$ 임을 이용하면 항들이 깔끔하게 합쳐집니다.

    $$
    \operatorname{Cov}_*(N_{bj}, t_b^*) \approx \frac{\dot{S}_j}{n}\left(1 - \frac{1}{n}\right) + \sum_{k \neq j} \frac{\dot{S}_k}{n}\left(-\frac{1}{n}\right) = \frac{\dot{S}_j}{n}\left(1 - \frac{1}{n}\right) + \frac{\dot{S}_j}{n^2} = \frac{\dot{S}_j}{n}
    $$

    즉 부트스트랩 결과로 계산한 표본 공분산 $\text{cov}_j$ 가 바로 영향함수 성분을 $n$ 으로 나눈 $\frac{\dot{S}_j}{n}$ 과 같습니다.

    3. **표준오차 공식과 $\le 1$ 부등식**: 비모수 무한소 잭나이프 분산은 각 관측치 영향의 제곱합 $\widehat{\operatorname{var}}_{\text{IJ}} = \frac{1}{n^2}\sum_{j=1}^n \dot{S}_j^2$ 이므로, $\frac{\dot{S}_j}{n} \approx \text{cov}_j$ 를 대입해 제곱근을 취하면 $\widehat{\text{se}}_{\text{IJ}}[s_c(x)] = \left(\sum_{j=1}^n \text{cov}_j^2\right)^{1/2}$ 를 얻습니다. 또한 $t_b^*$ 를 $N_{b1}, \dots, N_{bn}$ 에 대해 최소제곱 선형 회귀로 설명한 성분(선형 투영)의 분산이 바로 $\widehat{\text{se}}_{\text{IJ}}^2$ 이므로, 선형 부분의 분산은 전체 $t_b^*$ 의 부트스트랩 분산 $\widehat{\text{se}}_{\text{boot}}^2$ 을 절대 넘을 수 없어 비율이 항상 $1$ 이하가 됩니다. **직관**: 어떤 데이터 $x_j$ 가 표본에 한 번 더 들어갈 때마다 배깅 예측치가 크게 흔들린다면($\text{cov}_j$ 가 크면) 전체 배깅 추정량도 그만큼 불안정하다는 뜻입니다.

    - **관련 기초 문서**: [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md), [11. 부트스트랩 신뢰 구간](11-bootstrap-confidence-intervals.md), [17장. 랜덤 포레스트와 부스팅](17-random-forests-boosting.md)

부트스트랩으로 추정한 각 차수 선택 비율($m = 1, \dots, 6$ 에 대해 각각 $.19, .12, .35, .07, .20, .06$)에 이 공식을 적용하면, 이항 표준오차($0.006$)와 달리 외부 변동을 반영한 무한소 잭나이프 표준오차가 $0.13 \sim 0.26$ 수준으로 매우 큽니다.

## 20.3 선택 편향과 트위디 공식

수천 개의 후보 중 가장 성적이 좋은 대상을 고르면 **선택 편향(selection bias)**, 즉 **승자의 저주(winner's curse)** 가 발생합니다.
전립선암 유전자 데이터($N = 6033$, $z_i \sim N(\mu_i, 1)$)에서 1위인 유전자 #610의 관측값은 $z_{610} = 5.29$ 입니다.
개별적으로 $z_{610}$ 은 $\mu_{610}$ 의 불편추정량이지만, $6033$ 개 중 1위를 차지했다는 사실은 실제 효과 $\mu_{610}$ 이 클 뿐 아니라 양의 잡음이 우연히 더해졌음을 뜻합니다.

계층 모형 $\mu \sim g(\cdot)$, $z \mid \mu \sim N(\mu, \sigma^2)$ 에서 **정리 20.3(트위디 공식, Tweedie's formula)** 은 사전분포 $g(\mu)$ 를 직접 알지 못해도 주변 밀도 $f(z)$ 만으로 사후 기댓값을 표현합니다.

$$
E\{\mu \mid z\} = z + \sigma^2 l'(z), \qquad l'(z) = \frac{d}{dz} \log f(z)
$$

대규모 데이터에서는 $z_1, \dots, z_N$ 으로 주변 밀도 $\hat{f}(z)$ 를 추정한 뒤 대입하면 경험적 베이즈 수축 추정량을 얻습니다.

$$
\hat{E}\{\mu_i \mid z_i\} = z_i + \sigma^2 \hat{l}'(z_i)
$$

??? note "수식 배경과 전개: 사전분포 $g(\mu)$ 를 몰라도 성립하는 트위디 공식 완전 유도"

    - **기호와 배경**: $\mu$ 는 관측할 수 없는 진짜 효과 크기이고, $g(\mu)$ 는 $\mu$ 가 퍼져 있는 사전 밀도함수입니다. $z \mid \mu \sim N(\mu, \sigma^2)$ 는 참값 $\mu$ 에 분산 $\sigma^2$ 인 정규 잡음이 더해져 관측값 $z$ 가 나온다는 뜻입니다. $f(z)$ 는 $\mu$ 의 분포까지 모두 섞어 놓은 관측값 $z$ 의 주변 밀도(실제로 우리 눈에 보이는 히스토그램 분포)이고, $l'(z) = \frac{d}{dz}\log f(z)$ 는 로그 주변 밀도의 $z$ 지점 기울기(미분값)입니다. 현실에서는 $g(\mu)$ 를 모르기 때문에, 우리가 관측한 $z_1, \dots, z_N$ 만으로 $f(z)$ 를 추정해 선택 편향을 보정할 수 있다는 점이 핵심입니다.

    - **단계별 전개**:

    1. **주변 밀도 $f(z)$ 의 적분식 쓰기**: 참값 $\mu$ 가 나올 밀도 $g(\mu)$ 와 그 $\mu$ 에서 $z$ 가 관측될 정규 밀도 $\varphi_\sigma(z-\mu) = \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(-\frac{(z-\mu)^2}{2\sigma^2}\right)$ 를 곱해 모든 $\mu$ 에 대해 적분으로 합산합니다.

    $$
    f(z) = \int_{-\infty}^{\infty} g(\mu) \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(-\frac{(z-\mu)^2}{2\sigma^2}\right) d\mu
    $$

    2. **양변을 $z$ 로 미분하기**: 적분 기호 안으로 $\frac{d}{dz}$ 를 넣어 지수함수를 미분하면 연쇄 법칙에 의해 $-\frac{2(z-\mu)}{2\sigma^2} = \frac{\mu - z}{\sigma^2}$ 이 앞으로 튀어나옵니다.

    $$
    f'(z) = \frac{d}{dz}f(z) = \int_{-\infty}^{\infty} \frac{\mu - z}{\sigma^2}\, g(\mu) \varphi_\sigma(z-\mu)\, d\mu
    $$

    3. **베이즈 정리로 사후 기댓값 $E\{\mu \mid z\}$ 끄집어내기**: 위 식의 양변을 $f(z)$ 로 나눕니다. 좌변 $\frac{f'(z)}{f(z)}$ 은 로그 미분 공식에 의해 $\frac{d}{dz}\log f(z) = l'(z)$ 가 되고, 우변의 $\frac{g(\mu)\varphi_\sigma(z-\mu)}{f(z)}$ 는 베이즈 정리에 의해 정확히 $z$ 가 주어졌을 때 $\mu$ 의 사후 밀도 $g(\mu \mid z)$ 입니다.

    $$
    l'(z) = \frac{f'(z)}{f(z)} = \int_{-\infty}^{\infty} \frac{\mu - z}{\sigma^2} \left(\frac{g(\mu)\varphi_\sigma(z-\mu)}{f(z)}\right) d\mu = \frac{1}{\sigma^2} \int_{-\infty}^{\infty} (\mu - z)\, g(\mu \mid z)\, d\mu
    $$

    4. **$E\{\mu \mid z\}$ 에 대해 정리하기**: 사후 밀도 $g(\mu \mid z)$ 로 $\mu$ 를 평균 낸 것이 $E\{\mu \mid z\}$ 이고 상수 $z$ 는 적분 합($\int g(\mu \mid z)d\mu = 1$)으로 그대로 나오므로 우변은 $\frac{E\{\mu \mid z\} - z}{\sigma^2}$ 입니다. 양변에 $\sigma^2$ 을 곱하고 $z$ 를 넘기면 공식이 완성됩니다.

    $$
    E\{\mu \mid z\} = z + \sigma^2 l'(z)
    $$

    **직관**: 관측 분포의 언덕에서 오른쪽 꼬리($z \gg 0$)로 갈수록 밀도가 가파르게 내려가므로 기울기 $l'(z)$ 가 음수가 되고, 이 음수 보정치가 큰 관측값 $z$ 를 데이터가 많이 모인 중심 쪽으로 자동으로 당겨 승자의 저주를 교정합니다.

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [3. 베이즈 추론](03-bayesian-inference.md), [5. 모수 모형과 지수족](05-parametric-exponential-families.md)

전립선암 데이터($\sigma^2 = 1$, 4차 로그 다항회귀 적합)에 적용하면 $|z_i| \le 2$ 에서는 $\hat{E}\{\mu \mid z\}$ 가 $0$ 근처에 머뭅니다.
$z = 3.5$ 에서는 $\hat{E}\{\mu \mid z\} = 1.96$ (국소 위발견율 $\widehat{\text{fdr}}(3.5) = 0.15$)이고, 1위 유전자 $z_{610} = 5.29$ 는 $\hat{\mu}_{610} = 4.03$ 으로 1단위 이상 원점 방향으로 수축됩니다.
$N = 1000$, $\mu_i \sim e^{-\mu}$ 인 $100$ 회 시뮬레이션에서 상위 20개 사례를 살펴보면, 미보정 오차 $z_i - \mu_i$ 는 $+1$ 만큼 오른쪽으로 편향된 반면 트위디 보정 오차 $\hat{\mu}_i - \mu_i$ 는 $0$ 을 중심으로 모였습니다.

<figure markdown>
![20장: 모형 선택 이후의 추론과 트위디 공식의 편향 보정](images/ch20-post-selection-tweedie.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 20.1</b> 모형 선택 후 구간 추정 비교와 트위디 공식의 수축 보정</span>

왼쪽은 단순 신뢰구간의 과소 피복 위험과 $\text{BY}_q$, 셰페 동시 신뢰구간의 보정 폭을 비교합니다. 오른쪽은 극단 관측값 $z_{\max}$ 에 주변 밀도의 기울기 $\sigma^2 \frac{d}{dz}\log f(z)$ 를 더해 선택 편향을 원점 쪽으로 수축하는 트위디 공식을 보여줍니다.
</figcaption>
</figure>

## 20.4 베이즈–빈도주의 결합 추정

사전분포 $g(\alpha)$ 가 주어지면 베이즈 사후분포 $g(\alpha \mid x)$ 는 관측된 $x$ 를 고정한 조건에서 계산되므로, 데이터 기반 모형 선택 규칙의 영향을 받지 않습니다.
그러나 고차원 문제에서 수학적 편의를 위해 무정보 사전분포나 자기 선택적 사전분포를 쓸 때는 그 사전분포로 추론 정확도까지 계산하는 순환 논증의 위험이 있습니다.

이에 대한 안전장치로, 베이즈 사후 기댓값 $\hat{\theta} = E\{t(\alpha) \mid x\}$ 를 단순히 데이터 $x$ 의 함수로 취급해 그 **빈도주의 표준오차**를 계산할 수 있습니다.
$p$-모수 지수족 $f_\alpha(x)$ 에서 공분산 행렬이 $V_\alpha = \operatorname{cov}_\alpha(x)$ 이고, $x$ 가 주어졌을 때 $\alpha$ 와 관심 모수 $\theta = t(\alpha)$ 의 사후 공분산 벡터를 $\operatorname{Cov}_x = \operatorname{cov}\{\alpha, t(\alpha) \mid x\}$ 라 두면, **정리 20.4** 가 성립합니다.

$$
\widehat{\text{se}}_{\text{delta}}\{\hat{\theta}\} = \left( \operatorname{Cov}_x^\top V_{\hat{\alpha}} \operatorname{Cov}_x \right)^{1/2}
$$

??? note "수식 배경과 전개: 사후 기댓값의 빈도주의 표준오차(정리 20.4) 유도"

    - **기호와 배경**: 지수족 확률밀도 $f_\alpha(x) = e^{\alpha^\top x - \psi(\alpha)} f_0(x)$ 에서 $\alpha$ 는 자연 모수 벡터, $x$ 는 관측 통계량 벡터, $\psi(\alpha)$ 는 정규화(로그 분배) 함수입니다. $V_\alpha = \operatorname{cov}_\alpha(x)$ 는 $\alpha$ 가 고정됐을 때 데이터 $x$ 의 공분산 행렬입니다. 반면 $\operatorname{Cov}_x = \operatorname{cov}\{\alpha, t(\alpha) \mid x\}$ 는 데이터 $x$ 를 고정한 상태에서 사후분포 안에서 모수 $\alpha$ 와 관심량 $t(\alpha)$ 가 함께 변하는 사후 공분산 벡터입니다. 객관적 사전분포가 불완전할 때를 대비해, 사후 기댓값 $\hat{\theta}(x) = E\{t(\alpha) \mid x\}$ 의 흔들림을 빈도주의 반복 표본 관점에서 재평가하기 위해 이 공식이 필요합니다.

    - **단계별 전개**:

    1. **사후 기댓값 $\hat{\theta}(x)$ 을 데이터 $x$ 로 미분($\nabla_x$)하기**: 베이즈 정리에 따라 사후 기댓값은 다음과 같이 분수로 표현됩니다.

    $$
    \hat{\theta}(x) = \frac{\int t(\alpha)\, e^{\alpha^\top x - \psi(\alpha)} g(\alpha)\, d\alpha}{\int e^{\alpha^\top x - \psi(\alpha)} g(\alpha)\, d\alpha} = \frac{N(x)}{D(x)}
    $$

    지수함수 $e^{\alpha^\top x}$ 를 $x$ 로 미분하면 $\alpha$ 가 앞으로 내려오므로, 분자 $N(x)$ 와 분모 $D(x)$ 의 기울기는 각각 $\nabla_x N(x) = \int \alpha\, t(\alpha) e^{\alpha^\top x - \psi(\alpha)} g(\alpha)\, d\alpha$ 와 $\nabla_x D(x) = \int \alpha\, e^{\alpha^\top x - \psi(\alpha)} g(\alpha)\, d\alpha$ 입니다.

    2. **분수 미분 법칙으로 사후 공분산 얻기**: $\nabla_x \left(\frac{N}{D}\right) = \frac{\nabla_x N}{D} - \frac{N}{D}\frac{\nabla_x D}{D}$ 을 계산합니다. 첫째 항 $\frac{\nabla_x N(x)}{D(x)}$ 은 사후 기댓값 $E\{\alpha\, t(\alpha) \mid x\}$ 이고, 둘째 항은 $E\{t(\alpha) \mid x\} E\{\alpha \mid x\}$ 이므로 두 항의 차이는 정확히 사후 공분산 정의와 일치합니다.

    $$
    \nabla_x \hat{\theta}(x) = E\{\alpha\, t(\alpha) \mid x\} - E\{\alpha \mid x\} E\{t(\alpha) \mid x\} = \operatorname{cov}\{\alpha, t(\alpha) \mid x\} = \operatorname{Cov}_x
    $$

    3. **1차 델타 방법으로 빈도주의 표준오차 계산하기**: 데이터 $x$ 가 평균 $\mu_\alpha$ 주위에서 공분산 $V_\alpha$ 로 흔들릴 때, 함수 $\hat{\theta}(x)$ 를 1차 테일러 근사 $\hat{\theta}(x) \approx \hat{\theta}(\mu_\alpha) + (\nabla_x \hat{\theta})^\top (x - \mu_\alpha)$ 로 풉니다. 선형 변환 $a^\top x$ 의 분산은 $a^\top \operatorname{cov}(x) a$ 이므로 다음을 얻습니다.

    $$
    \operatorname{Var}_\alpha\{\hat{\theta}(x)\} \approx (\nabla_x \hat{\theta})^\top V_\alpha (\nabla_x \hat{\theta}) = \operatorname{Cov}_x^\top V_\alpha \operatorname{Cov}_x
    $$

    미지의 $\alpha$ 자리에 모수 추정치 $\hat{\alpha}$ 를 꽂고 제곱근을 씌우면 정리 20.4가 됩니다. **직관**: 지수족에서는 관측 데이터 $x$ 가 바뀔 때 사후 기댓값이 민감하게 움직이는 정도($\nabla_x \hat{\theta}$)가 곧 사후 공분산($\operatorname{Cov}_x$)과 정확히 같아, 이미 뽑아 둔 MCMC 표본만으로 빈도주의 분산까지 공짜로 계산할 수 있습니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [13. 객관적 베이즈 추론과 MCMC](13-objective-bayes-mcmc.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md)

MCMC 표본 $\alpha^{(1)}, \dots, \alpha^{(B)}$ 이 이미 있다면 $\operatorname{Cov}_x$ 는 표본 공분산으로 즉시 얻어지므로 추가 계산 부담이 거의 없습니다.

원서는 당뇨병 데이터($n = 442$, $\sigma^2 = 1$ 로 재조정)에 베이지안 Lasso 사전분포 $g(\beta) = c e^{-\lambda \|\beta\|_1}$ ($\lambda = 0.37$)를 적용하고 $B = 10,000$ 개 MCMC 표본을 뽑았습니다.

- **점추정 정확도:** 환자 $i = 322$ 의 기대 진행도 추정치 $\hat{\theta}_{322} = 2.41$ 에 대해 베이즈 표준오차는 $\widehat{\text{se}}_{\text{Bayes}} = 0.203$, 빈도주의 델타 방법 표준오차는 $\widehat{\text{se}}_{\text{delta}} = 0.186$ 으로 $9\%$ 작았고, 전체 442명 평균으로는 $5\%$ 차이였습니다.
- **사후 누적분포의 불안정성:** 반면 사후 누적분포 $\operatorname{cdf}(c) = \Pr\{\theta_{322} \le c \mid y\}$ 에 정리 20.4를 적용하면 $c = 2.5$ 에서 $0.687 \pm 0.325$ 로 표준오차가 큽니다. 90% 신용구간 $(2.08, 2.73)$ 의 양 끝점 빈도주의 표준오차도 약 $0.185$ 로 구간 길이의 $28\%$ 에 달합니다.

이처럼 정리 20.4는 객관적 베이즈 추론이 모형 선택 효과를 간과할 때 빈도주의 관점에서 신뢰도를 점검하는 기준 역할을 합니다.

## 이 장의 요약

| 주제 | 핵심 방법 및 수식 | 원서 결과 및 시사점 |
| --- | --- | --- |
| 동시 신뢰구간 | 셰페 구간 $\hat{\beta}_c \pm \hat{\sigma}(c^\top V c)^{1/2} k_{p, q}^{(\alpha)}$, $\text{BY}_q$ 구간 $z_i \pm z^{(\alpha_R)}$ | 데이터 스누핑과 다중 선택 후 피복률(또는 FCR $\le q$)을 보장하나, 구간이 과도하게 넓고 개별 사례에 부적절할 수 있음 |
| 선택 후 정확도 | 부트스트랩 적응형 추정량과 배깅 $s_c(x)$, 무한소 잭나이프 $\widehat{\text{se}}_{\text{IJ}}$ | 콜레스테롤 데이터에서 $C_p$ 선택을 반영하면 표준오차가 43% 증가함. 배깅은 불연속성을 완화해 표준오차를 12% 줄임 |
| 선택 편향 보정 | 트위디 공식 $E\{\mu \mid z\} = z + \sigma^2 \frac{d}{dz}\log f(z)$ | 전립선암 1위 유전자 $z_{610} = 5.29$ 를 $\hat{\mu}_{610} = 4.03$ 으로 수축하여 승자의 저주를 보정함 |
| 베이즈–빈도주의 결합 | 사후 기댓값의 델타 방법 표준오차 $(\operatorname{Cov}_x^\top V_{\hat{\alpha}} \operatorname{Cov}_x)^{1/2}$ | MCMC 표본만으로 베이즈 추정치의 빈도주의 분산을 계산해 사전분포 의존 위험을 점검함 |
