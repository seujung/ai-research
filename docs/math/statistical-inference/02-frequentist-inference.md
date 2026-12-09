---
title: 2. 빈도주의 추론
tags:
  - math
  - statistics
  - statistical-inference
  - frequentist
  - neyman-pearson
---

# 2. 빈도주의 추론

컴퓨터가 없던 계산기 시대의 데이터는 표본 크기가 수백 개 이하로 작았습니다.
표본이 귀했기 때문에 정보를 최대한 효율적으로 뽑아내는 이론이 필요했습니다.
1900년 무렵부터 피어슨(Pearson), 피셔(Fisher), 네이만(Neyman), 호텔링(Hotelling) 등이 세운 고전 통계학은 거의 전적으로 **빈도주의**(frequentism)에 기반을 두었습니다.

마이어스(Myers) 박사의 신장학 연구실에서 측정한 211명의 사구체 여과율(`gfr`) 데이터를 봅니다.
표본 평균과 표준 오차는 다음과 같이 보고됩니다.

$$
\bar{x} = 54.25, \qquad \widehat{\mathrm{se}} = 0.95 \qquad (54.25 \pm 0.95)
$$

여기서 $\pm 0.95$ 는 평균 추정값 $54.25$ 의 정확도에 대한 빈도주의 추론입니다.
이 수치는 소수점 아래 `.25` 는 물론 일의 자리 `4` 도 불확실함을 뜻합니다.

빈도주의는 관측 벡터 $\mathbf{x} = (x_1, \dots, x_n)$ 가 미지의 확률 분포 $F$ 에서 독립 추출한 확률 변수 $\mathbf{X} = (X_1, \dots, X_n)$ 의 실현값이라고 가정합니다.

$$
F \longrightarrow \mathbf{X}
$$

목표 모수가 $\theta = E_F\{X\}$ 이고 알고리즘으로 계산한 추정값이 $\hat{\theta} = t(\mathbf{x})$ 일 때, 이론적 추정량은 $\hat{\Theta} = t(\mathbf{X})$ 입니다.
**빈도주의 추론의 핵심 정의**는 단일 숫자인 관측 추정값 $\hat{\theta}$ 의 정확도를 확률 변수 $\hat{\Theta}$ 의 확률 분포 성질로 정의하는 것입니다.
즉 "같은 상황을 무한히 반복 실험하면 어떤 추정값들이 나올까"를 묻습니다.
이때 편향과 분산은 다음과 같이 정의됩니다.

$$
\mu = E_F\{\hat{\Theta}\}, \qquad \mathrm{bias} = \mu - \theta, \qquad \mathrm{var} = E_F\left\{(\hat{\Theta} - \mu)^2\right\}
$$

??? note "수식 배경과 전개: 기댓값, 편향($\mathrm{bias}$), 분산($\mathrm{var}$)과 평균제곱오차 분해"

    **기호와 배경**

    단 한 번 관측한 숫자 $\hat{\theta} = t(\mathbf{x})$ 의 정확도를 따지려면, 같은 실험을 반복했을 때 추정값이 어떻게 변하는지 살펴야 합니다. 여기서 $\mathbf{X} = (X_1, \dots, X_n)$ 는 데이터를 뽑기 전의 무작위 표본(대문자는 확률 변수), $\hat{\Theta} = t(\mathbf{X})$ 는 추정량, $E_F\{\cdot\}$ 는 진짜 분포 $F$ 아래에서의 기댓값(이론적 평균)입니다. $\mu$ 는 추정량의 평균, $\theta$ 는 맞추려는 참값이며, $\mathrm{bias}$ 는 평균적인 어긋남(편향), $\mathrm{var}$ 는 추정값이 자기 평균 주위에서 흔들리는 정도(분산)를 뜻합니다.

    **단계별 전개**

    1. 추정량 $\hat{\Theta}$ 가 참값 $\theta$ 로부터 평균적으로 얼마나 떨어져 있는지 재는 대표적인 척도는 평균제곱오차(MSE) $E_F\{(\hat{\Theta} - \theta)^2\}$ 입니다.
    2. 괄호 안의 $\hat{\Theta} - \theta$ 사이에 추정량의 평균 $\mu$ 를 한 번 빼고 한 번 더하여 식의 구조를 바꿉니다.

    $$
    \hat{\Theta} - \theta = (\hat{\Theta} - \mu) + (\mu - \theta)
    $$

    3. 양변을 제곱한 뒤 $(a + b)^2 = a^2 + 2ab + b^2$ 공식으로 전개하고 기댓값 $E_F\{\cdot\}$ 을 취합니다. 이때 $\mu - \theta$ 는 무작위가 아닌 상수이므로 기댓값 밖으로 나옵니다.

    $$
    E_F\{(\hat{\Theta} - \theta)^2\} = E_F\{(\hat{\Theta} - \mu)^2\} + 2(\mu - \theta)E_F\{\hat{\Theta} - \mu\} + (\mu - \theta)^2
    $$

    4. 가운데 항에서 $E_F\{\hat{\Theta} - \mu\} = E_F\{\hat{\Theta}\} - \mu = \mu - \mu = 0$ 이 되어 교차항이 사라집니다. 결국 전체 오차는 분산과 편향 제곱의 합으로 깔끔하게 분해됩니다.

    $$
    \mathrm{MSE} = E_F\{(\hat{\Theta} - \theta)^2\} = \mathrm{var} + \mathrm{bias}^2
    $$

    추정 오차의 제곱 평균은 추정값이 제멋대로 흔들리는 폭(분산)과 과녁 중심에서 한쪽으로 치우친 정도(편향의 제곱)의 합으로 정확히 나뉩니다.

    - **관련 기초 문서**: [확률론 기초](../probability/index.md), [1장 알고리즘과 추론](01-algorithms-inference.md)

!!! info "원문과 자료"

    - 교재: Bradley Efron, Trevor Hastie, *Computer Age Statistical Inference*, 2장 Frequentist Inference (p. 12–21)
    - 대표 데이터: 신장 환자 사구체 여과율 `gfr` ($n = 211$)

## 2.1 실전에서의 빈도주의

빈도주의 정의에는 명백한 난점이 있습니다.
$\hat{\Theta} = t(\mathbf{X})$ 의 성질을 계산하려면 참 분포 $F$ 를 알아야 하지만, 실제 문제에서 $F$ 는 미지수입니다.
실전 빈도주의는 이 난점을 우회하기 위해 다섯 가지 장치를 사용합니다.

### 1. 대입 원리 (Plug-in principle)

표본 평균 $\bar{X}$ 의 표준 오차는 $\mathrm{se}(\bar{X}) = [\mathrm{var}_F(X) / n]^{1/2}$ 입니다.
모집단 분산 $\mathrm{var}_F(X)$ 를 알 수 없으므로, 관측 데이터로 구한 불편 분산 추정값 $\widehat{\mathrm{var}}_F = \sum_{i=1}^n (x_i - \bar{x})^2 / (n - 1)$ 을 공식에 대입해 $\widehat{\mathrm{se}}$ 를 얻습니다.

### 2. 테일러 급수 근사 (델타 방법)

$\hat{\theta} = \bar{x}^2$ 처럼 평균보다 복잡한 통계량은 1차 테일러 전개(델타 방법, delta method)로 근사합니다.
일반적으로 통계량 $\hat{\theta}$ 의 평균과 분산이 $(\theta, \sigma^2)$ 일 때, 매끄러운 함수 $s(\hat{\theta})$ 의 분산은 다음과 같이 근사합니다.

$$
s(\hat{\theta}) \approx s(\theta) + s'(\theta)(\hat{\theta} - \theta), \qquad \mathrm{var}\{s(\hat{\theta})\} \approx |s'(\theta)|^2 \sigma^2
$$

$\hat{\theta} = \bar{x}^2$ 의 경우 $d\hat{\theta}/d\bar{x} = 2\bar{x}$ 이므로 $\widehat{\mathrm{se}}(\bar{x}^2) = 2|\bar{x}|\,\widehat{\mathrm{se}}$ 가 됩니다.

??? note "수식 배경과 전개: 델타 방법(1차 테일러 근사)으로 비선형 통계량의 분산 구하기"

    **기호와 배경**

    표본 평균의 제곱 $\bar{x}^2$ 이나 로그 $\log \bar{x}$ 처럼 추정량에 비선형 함수를 적용하면 분산을 바로 구하기 까다롭습니다. 여기서 $\approx$ 는 "거의 같다"는 근사 기호, $s(\cdot)$ 는 미분 가능한 매끄러운 함수, $s'(\theta)$ 는 $\theta$ 지점에서의 도함수(접선의 기울기), $|\cdot|$ 는 절댓값 기호입니다. $\sigma^2$ 은 원래 통계량 $\hat{\theta}$ 의 분산입니다.

    **단계별 전개**

    1. $\hat{\theta}$ 가 참값 $\theta$ 근처에 모여 있을 때, 곡선 $s(\hat{\theta})$ 를 $\theta$ 에서의 접선으로 근사하는 것이 1차 테일러 전개입니다.

    $$
    s(\hat{\theta}) \approx s(\theta) + s'(\theta)(\hat{\theta} - \theta)
    $$

    2. 우변을 상수 부분과 확률 변수 $\hat{\theta}$ 부분으로 묶으면 $s(\hat{\theta}) \approx a + b\hat{\theta}$ 꼴의 일차식이 됩니다(여기서 $a = s(\theta) - s'(\theta)\theta$, $b = s'(\theta)$).
    3. 확률 변수의 일차 변환에 대한 분산 성질 $\mathrm{var}(a + bZ) = b^2\,\mathrm{var}(Z)$ 를 씁니다. 상수 $a$ 를 더하면 분포가 평행이동만 하므로 퍼짐(분산)은 변하지 않고, $b$ 를 곱하면 제곱인 $b^2$ 배만큼 분산이 커집니다.

    $$
    \mathrm{var}\{s(\hat{\theta})\} \approx \mathrm{var}\{a + s'(\theta)\hat{\theta}\} = |s'(\theta)|^2\,\mathrm{var}(\hat{\theta}) = |s'(\theta)|^2 \sigma^2
    $$

    4. 양변에 제곱근을 취하면 표준 오차 공식 $\mathrm{se}\{s(\hat{\theta})\} \approx |s'(\theta)|\,\sigma$ 를 얻습니다. 예시인 $s(\bar{x}) = \bar{x}^2$ 에서는 $s'(\bar{x}) = 2\bar{x}$ 이므로, 추정값과 추정 표준 오차를 대입해 $\widehat{\mathrm{se}}(\bar{x}^2) = 2|\bar{x}|\,\widehat{\mathrm{se}}$ 를 계산합니다.

    델타 방법은 복잡한 곡선 함수를 작은 오차 구간에서 직선으로 근사해, 함수의 기울기 크기만큼만 표준 오차를 늘리거나 줄여서 근사하는 실용적 기법입니다.

    - **관련 기초 문서**: [실해석학 기초](../real-analysis/index.md), [10장 잭나이프와 부트스트랩](10-jackknife-bootstrap.md)

### 3. 모수적 분포족과 최대 우도 이론

4장과 5장에서 다루는 최대 우도 추정량(MLE)의 표준 오차 공식을 씁니다.
피셔 이론과 테일러 근사, 대입 원리를 결합해 계산이 간편한 공식을 제공합니다.

### 4. 시뮬레이션과 부트스트랩

현대 컴퓨터는 "무한 반복 시행"을 수치적으로 직접 흉내 냅니다.
분포 $F$ 의 추정치 $\hat{F}$ 에서 $B = 1{,}000$ 회 표본 $\mathbf{X}^{*(k)}$ 를 모의 생성해 $\hat{\Theta}^{*(k)} = t(\mathbf{X}^{*(k)})$ 의 경험적 표준 편차를 구합니다.
이 방법은 표본 평균의 매끄러운 함수가 아닌 통계량에도 적용할 수 있습니다.

`gfr` 데이터($n = 211$)에 세 가지 위치 추정량을 적용해 부트스트랩($B = 1{,}000$)으로 표준 오차를 구한 결과는 다음과 같습니다.

| 추정량 | 추정값 | 표준 오차 | 계산 방법 |
| --- | --- | --- | --- |
| 표본 평균 (mean) | 54.25 | 0.95 | 해석적 공식 |
| 25% 윈저화 평균 (Winsorized mean) | 52.61 | 0.78 | 부트스트랩 ($B = 1{,}000$) |
| 중앙값 (median) | 52.24 | 0.87 | 부트스트랩 ($B = 1{,}000$) |

### 5. 추축 통계량 (Pivotal statistics)

**추축 통계량**은 그 확률 분포가 미지의 모수나 분포 $F$ 에 의존하지 않는 통계량입니다.
대표적인 예가 스튜던트(Student)의 2-표본 $t$-통계량입니다.
$X_{1i} \stackrel{\mathrm{ind}}{\sim} N(\mu_1, \sigma^2)$ ($n_1$ 개)과 $X_{2i} \stackrel{\mathrm{ind}}{\sim} N(\mu_2, \sigma^2)$ ($n_2$ 개)에서 귀무가설 $H_0 : \mu_1 = \mu_2$ 를 검정할 때,

$$
t = \frac{\bar{x}_2 - \bar{x}_1}{\widehat{\mathrm{sd}}}, \qquad \widehat{\mathrm{sd}} = \hat{\sigma}\left(\frac{1}{n_1} + \frac{1}{n_2}\right)^{1/2}
$$

로 정의한 $t$ 는 $H_0$ 아래에서 성가신 모수 $\sigma$ 값과 무관하게 자유도 $n_1 + n_2 - 2$ 인 $t$ 분포를 따릅니다.
1장의 백혈병 예시($n_1 + n_2 - 2 = 70$)에서는 $\Pr_{H_0}\{-1.99 \le t \le 1.99\} = 0.95$ 가 성립하며, $\bar{x}_2 - \bar{x}_1 \pm 1.99\,\widehat{\mathrm{sd}}$ 는 정확한 95% 신뢰 구간이 됩니다.
다만 실제 통계 문제 대부분에서는 이런 추축 통계량을 찾을 수 없습니다.

??? note "수식 배경과 전개: 추축 통계량 $t$ 에서 미지의 모수 $\sigma$ 가 소거되는 이유"

    **기호와 배경**

    모집단 표준 편차 $\sigma$ 를 모르는데도 정확한 95% 신뢰 구간을 만들 수 있는 비결이 추축 통계량(pivotal statistic)입니다. 표기 $X_{1i} \stackrel{\mathrm{ind}}{\sim} N(\mu_1, \sigma^2)$ 은 각 관측값이 서로 독립(`ind`)이면서 평균 $\mu_1$, 분산 $\sigma^2$ 인 정규 분포를 따른다는 뜻입니다. $\Pr_{H_0}\{\cdot\}$ 는 귀무가설 $H_0: \mu_1 = \mu_2$ 가 참일 때의 확률을 의미하며, $\chi^2_d$ 는 자유도 $d$ 인 카이제곱 분포를 뜻합니다.

    **단계별 전개**

    1. $H_0: \mu_1 = \mu_2$ 아래에서 두 표본 평균의 차이 $\bar{X}_2 - \bar{X}_1$ 은 평균 $0$, 분산 $\sigma^2\left(\frac{1}{n_1} + \frac{1}{n_2}\right)$ 인 정규 분포를 따릅니다. 이를 진짜 표준 편차로 나누어 표준화한 확률 변수 $Z$ 는 $\sigma$ 와 무관한 표준 정규 분포 $N(0, 1)$ 을 따릅니다.

    $$
    Z = \frac{\bar{X}_2 - \bar{X}_1}{\sigma\left(\frac{1}{n_1} + \frac{1}{n_2}\right)^{1/2}} \sim N(0, 1)
    $$

    2. 한편 합동 표준 편차 추정량 $\hat{\sigma}$ 에 대해 $W = \frac{(n_1 + n_2 - 2)\hat{\sigma}^2}{\sigma^2}$ 은 $\sigma$ 와 무관하게 자유도 $d = n_1 + n_2 - 2$ 인 $\chi^2_d$ 분포를 따르며, $Z$ 와 서로 독립입니다.
    3. 이제 $t$-통계량의 분자·분모를 $\sigma$ 로 똑같이 나누어 $Z$ 와 $W$ 로 표현하면 미지의 모수 $\sigma$ 가 완전히 약분되어 사라집니다.

    $$
    t = \frac{\bar{X}_2 - \bar{X}_1}{\hat{\sigma}\left(\frac{1}{n_1} + \frac{1}{n_2}\right)^{1/2}} = \frac{\frac{\bar{X}_2 - \bar{X}_1}{\sigma\left(\frac{1}{n_1} + \frac{1}{n_2}\right)^{1/2}}}{\left(\frac{\hat{\sigma}^2}{\sigma^2}\right)^{1/2}} = \frac{Z}{\sqrt{W / d}} \sim t_d
    $$

    4. 따라서 $t$ 분포의 95% 구간 $-1.99 \le \frac{(\bar{X}_2 - \bar{X}_1) - (\mu_2 - \mu_1)}{\widehat{\mathrm{sd}}} \le 1.99$ 를 $\mu_2 - \mu_1$ 에 대해 풀면 $\bar{x}_2 - \bar{x}_1 \pm 1.99\,\widehat{\mathrm{sd}}$ 라는 정확한 신뢰 구간을 얻습니다.

    분자와 분모에 똑같이 들어 있는 미지의 잡음 크기 $\sigma$ 를 서로 약분해 버리면, $\sigma$ 값을 전혀 몰라도 정확한 임계값($\pm 1.99$)을 계산할 수 있습니다.

    - **관련 기초 문서**: [확률론 기초](../probability/index.md), [11장 부트스트랩 신뢰 구간](11-bootstrap-confidence-intervals.md)

## 2.2 빈도주의 최적성

빈도주의 원리는 주어진 알고리즘 $t(\mathbf{x})$ 의 정확도를 평가해 줄 뿐, **어떤 알고리즘을 골라야 하는지**는 알려주지 않습니다.
위 표에서 보듯 `gfr` 데이터에서는 표본 평균보다 25% 윈저화 평균의 표준 오차가 더 작습니다.

1920–1935년 사이에 빈도주의 최적성(optimality)에 관한 두 가지 핵심 정리가 나왔습니다.

1. **추정의 최적성**: 피셔의 최대 우도 추정(MLE)과 피셔 정보 하한(4장). 모수적 모형에서 MLE는 점근적으로 가장 작은 표준 오차를 달성합니다.
2. **가설 검정의 최적성**: **네이만-피어슨 보조정리**(Neyman–Pearson lemma).

귀무가설 밀도 $f_0(x)$ 와 대립가설 밀도 $f_1(x)$ 사이에서 결정하는 검정 규칙 $t(x) \in \{0, 1\}$ 을 생각합니다.
이 규칙에는 두 가지 빈도주의 오류 확률이 따릅니다.

$$
\alpha = \Pr_{f_0}\{t(x) = 1\} \quad (\text{제1종 오류}), \qquad \beta = \Pr_{f_1}\{t(x) = 0\} \quad (\text{제2종 오류})
$$

우도비 $L(x) = f_1(x) / f_0(x)$ 와 임계값 $c$ 에 대해 다음과 같은 **우도비 검정 규칙** $t_c(x)$ 를 정의합니다.

$$
t_c(x) = \begin{cases} 1 & \text{if } \log L(x) \ge c \\ 0 & \text{if } \log L(x) < c \end{cases}
$$

**네이만-피어슨 보조정리**는 오직 $t_c(x)$ 꼴의 규칙만이 최적일 수 있음을 증명합니다.
이 형태가 아닌 어떤 검정 규칙 $t(x)$ 를 가져와도 두 오류 확률이 모두 더 작은 우도비 검정 $t_c(x)$ ($\alpha_c < \alpha$ 이고 $\beta_c < \beta$)가 반드시 존재합니다.

??? note "수식 배경과 전개: 네이만-피어슨 보조정리의 증명 아이디어"

    **기호와 배경**

    두 가설 $f_0(x)$ 와 $f_1(x)$ 중 하나를 고르는 문제에서, 검정 규칙 $t(x) \in \{0, 1\}$ 은 데이터 $x$ 를 보고 귀무가설을 채택하면 $0$, 기각하면 $1$ 을 출력하는 함수입니다. $\alpha$ 는 사실 $f_0$ 인데 $1$ 로 잘못 기각하는 제1종 오류 확률, $\beta$ 는 사실 $f_1$ 인데 $0$ 으로 놓치는 제2종 오류 확률이며, $1 - \beta$ 는 검정력(power)입니다. $L(x) = f_1(x)/f_0(x)$ 는 우도비, $\log$ 는 자연로그, $\int \cdots dx$ 는 연속된 모든 $x$ 값에 대해 넓이를 합산하는 적분 기호입니다.

    **단계별 전개**

    1. 자연로그 $\log$ 는 순증가 함수이므로 $\log L(x) \ge c$ 는 $L(x) \ge e^c$ 와 같고, 양수 $k = e^c$ 로 두면 우도비 검정 규칙 $t_c(x)$ 는 $f_1(x) \ge k f_0(x)$ 일 때만 $1$, 아니면 $0$ 이 됩니다.
    2. 제1종 오류가 우도비 검정 이하인 임의의 다른 규칙 $t(x) \in \{0, 1\}$ (즉 $\alpha(t) \le \alpha(t_c)$)을 생각합니다. 모든 $x$ 에서 다음 곱은 항상 $0$ 이상입니다.

    $$
    \big(t_c(x) - t(x)\big)\big(f_1(x) - k f_0(x)\big) \ge 0
    $$

    3. 왜냐하면 $f_1(x) - k f_0(x) \ge 0$ 인 영역에서는 $t_c(x) = 1 \ge t(x)$ 이므로 두 괄호가 모두 $0$ 이상이고, 반대로 $f_1(x) - k f_0(x) < 0$ 인 영역에서는 $t_c(x) = 0 \le t(x)$ 이므로 두 괄호가 모두 $0$ 이하가 되어 곱이 음수가 될 수 없기 때문입니다.
    4. 이 부등식을 표본 공간 전체에 대해 적분하고 좌우 항을 정리합니다.

    $$
    \int \big(t_c(x) - t(x)\big) f_1(x)\,dx \ge k \int \big(t_c(x) - t(x)\big) f_0(x)\,dx
    $$

    5. 여기서 $\int t(x) f_1(x)\,dx = 1 - \beta(t)$ 이고 $\int t(x) f_0(x)\,dx = \alpha(t)$ 이므로, 좌변은 $(1 - \beta_c) - (1 - \beta) = \beta - \beta_c$ 가 되고 우변은 $k(\alpha_c - \alpha) \ge 0$ 이 됩니다. 따라서 $\beta_c \le \beta$ 가 성립합니다.

    같은 제1종 오류 예산 $\alpha$ 를 허락받았다면, $f_0$ 대비 $f_1$ 의 가능성 비율($f_1/f_0$)이 가장 높은 영역부터 기각역으로 채워야 제2종 오류 $\beta$ 를 최소로 줄일 수 있습니다.

    - **관련 기초 문서**: [4장 피셔 추론과 MLE](04-fisherian-mle.md), [정보이론 기초](../information-theory/index.md)

예를 들어 $f_0 \sim N(0, 1)$ 대 $f_1 \sim N(0.5, 1)$ 을 표본 크기 $n = 10$ 으로 검정할 때, 임계값 $c = 0.75$ 를 택하면 제1종 오류 $\alpha = 0.10$, 제2종 오류 $\beta = 0.38$ (검정력 $1 - \beta = 0.62$)을 얻습니다. 이때 $\log L(x) = 5\bar{x} - 1.25 \ge 0.75$ 는 $\bar{x} \ge 0.4$ 와 같습니다.
다른 모든 검정 규칙의 $(\alpha, \beta)$ 점은 이 우도비 경계 곡선 위쪽에 놓입니다.

<figure markdown>
![2장 네이만-피어슨 보조정리와 검정력 곡선](images/ch02-neyman-pearson.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 네이만-피어슨 보조정리와 검정력 곡선</span>

왼쪽은 귀무가설 $H_0$ 와 대립가설 $H_1$ 분포에서 임계값 $c$ 가 만드는 기각역과 제1종 오류 $\alpha$ 를 나타냅니다. 오른쪽은 우도비 검정이 만드는 $(\alpha, \beta)$ 하한 경계와 비최적 검정의 위치를 보여 줍니다.
</figcaption>
</figure>

## 2.3 주해: 빈도주의의 위상과 한계

"빈도주의(frequentism)"라는 이름은 네이만이 리하르트 폰 미제스(Richard von Mises)의 빈도 확률론에 대응해 제안했습니다.
네이만은 장기적 반복 행동에 초점을 맞춘 추론 이론을 "귀납적 행동(inductive behavior)"이라 불렀고, 이는 훗날 발트(Wald)의 통계적 결정 이론으로 이어졌습니다.

빈도주의 최적성 이론은 20세기 소규모 데이터 통계학의 기둥이었지만, 현대의 대규모·고차원 데이터 문제는 고전 최적성 이론의 범위를 넘어섭니다.
또한 빈도주의 내부에도 여러 역설과 모순이 존재합니다.

## 이 장의 요약

| 개념 | 핵심 내용 |
| --- | --- |
| 빈도주의 정의 | 단일 관측 추정값 $\hat{\theta} = t(\mathbf{x})$ 의 정확도를 반복 표본 추정량 $\hat{\Theta} = t(\mathbf{X})$ 의 분포로 평가합니다. |
| 실전 기법 5가지 | 대입 원리, 델타 방법(테일러 근사), 모수적 MLE 이론, 시뮬레이션/부트스트랩, 추축 통계량입니다. |
| 네이만-피어슨 보조정리 | 단순 귀무가설 대 대립가설 검정에서 우도비 검정 $\log L(x) \ge c$ 가 $(\alpha, \beta)$ 상충의 하한 경계를 이룹니다. |

## 다음 장

[3장](03-bayesian-inference.md)에서는 빈도주의와 직교하는 철학인 베이즈 추론을 다루고, 빈도주의가 겪는 역설과 두 관점의 차이를 비교합니다.
