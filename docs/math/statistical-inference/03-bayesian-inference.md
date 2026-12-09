---
title: 3. 베이즈 추론
tags:
  - math
  - statistics
  - statistical-inference
  - bayesian
  - jeffreys-prior
---

# 3. 베이즈 추론

빈도주의와 베이즈 추론은 모두 확률 밀도족 $\mathcal{F} = \{f_\theta(x) : x \in \mathcal{X},\, \theta \in \Omega\}$ 에서 출발합니다.
여기서 $x$ 는 표본 공간 $\mathcal{X}$ 의 관측 데이터이고, $\theta$ 는 모수 공간 $\Omega$ 에 속한 미지의 모수입니다.
대표적인 예로 정규족 $f_\theta(x) = \frac{1}{\sqrt{2\pi}}\exp\big(-\frac{1}{2}(x-\theta)^2\big)$ 와 포아송족 $f_\theta(x) = e^{-\theta}\theta^x / x!$ 가 있습니다.

베이즈 추론은 여기에 **사전 밀도**(prior density) $g(\theta)$ ($\theta \in \Omega$)라는 가정 하나를 더합니다.
$g(\theta)$ 는 데이터 $x$ 를 관측하기 전에 모수 $\theta$ 에 대해 알고 있는 사전 정보를 나타냅니다.
**베이즈 정리**(Bayes' rule)는 사전 밀도 $g(\theta)$ 와 관측 데이터의 우도를 결합해 사후 밀도(posterior density) $g(\theta \mid x)$ 로 갱신합니다.

$$
g(\theta \mid x) = \frac{g(\theta) f_\theta(x)}{f(x)}, \qquad f(x) = \int_\Omega f_\theta(x) g(\theta)\, d\theta
$$

여기서 $f(x)$ 는 $x$ 의 주변 밀도입니다.
베이즈 식에서는 빈도주의와 반대로 관측값 $x$ 를 고정하고 $\theta$ 를 움직입니다.
따라서 우도 함수 $L_x(\theta) = f_\theta(x)$ 와 정규화 상수 $c_x = 1/f(x)$ 를 써서 다음과 같이 적습니다.

$$
g(\theta \mid x) = c_x L_x(\theta) g(\theta)
$$

임의의 두 모수 $\theta_1, \theta_2$ 에 대한 사후 밀도비는 주변 밀도 $f(x)$ 가 소거되어 다음과 같이 정리됩니다.

$$
\frac{g(\theta_1 \mid x)}{g(\theta_2 \mid x)} = \frac{g(\theta_1)}{g(\theta_2)} \cdot \frac{f_{\theta_1}(x)}{f_{\theta_2}(x)}
$$

즉 <strong>"사후 오즈비는 사전 오즈비와 우도비의 곱"</strong>입니다.

??? note "수식 배경과 전개: 조건부 확률에서 베이즈 정리와 오즈비 공식 유도"

    **기호와 배경**

    데이터를 본 뒤 미지의 모수 $\theta$ 에 대한 믿음을 갱신하려면 조건부 확률 공식이 필요합니다. 여기서 $\Omega$ 는 모수 $\theta$ 가 가질 수 있는 값들의 전체 집합(모수 공간), $g(\theta)$ 는 관측 전 믿음(사전 밀도), $f_\theta(x)$ 는 $\theta$ 일 때 데이터 $x$ 가 나올 확률 밀도입니다. 수직선 기호 $\mid$ 는 "~가 주어졌을 때"라는 조건을 뜻하므로, $g(\theta \mid x)$ 는 데이터 $x$ 를 관측한 뒤 $\theta$ 의 조건부 밀도(사후 밀도)입니다. 기호 $\int_\Omega \cdots d\theta$ 는 $\Omega$ 안의 모든 $\theta$ 값에 대해 넓이를 합산하는 적분입니다.

    **단계별 전개**

    1. 모수 $\theta$ 와 데이터 $x$ 가 함께 발생할 결합 확률 밀도 $p(\theta, x)$ 는 곱셈 법칙에 의해 두 가지 순서로 분해할 수 있습니다.

    $$
    p(\theta, x) = g(\theta) f_\theta(x) = f(x) g(\theta \mid x)
    $$

    2. 양변을 데이터의 주변 밀도 $f(x)$ 로 나누면 베이즈 정리를 얻습니다.

    $$
    g(\theta \mid x) = \frac{g(\theta) f_\theta(x)}{f(x)}
    $$

    3. 사후 밀도 $g(\theta \mid x)$ 도 확률 밀도이므로 $\Omega$ 전체에 대해 적분하면 반드시 $1$ 이 되어야 합니다. 이 조건을 이용하면 분모 $f(x)$ 가 자동으로 결정됩니다.

    $$
    1 = \int_\Omega g(\theta \mid x)\,d\theta = \frac{1}{f(x)} \int_\Omega f_\theta(x) g(\theta)\,d\theta \implies f(x) = \int_\Omega f_\theta(x) g(\theta)\,d\theta
    $$

    4. 이제 임의의 두 모수 $\theta_1, \theta_2$ 에 대한 사후 밀도 비율을 구하면, $\theta$ 에 의존하지 않는 정규화 상수 $f(x)$ 가 분자·분모에서 똑같이 들어 있어 약분됩니다.

    $$
    \frac{g(\theta_1 \mid x)}{g(\theta_2 \mid x)} = \frac{g(\theta_1) f_{\theta_1}(x) / f(x)}{g(\theta_2) f_{\theta_2}(x) / f(x)} = \frac{g(\theta_1)}{g(\theta_2)} \cdot \frac{f_{\theta_1}(x)}{f_{\theta_2}(x)}
    $$

    베이즈 정리는 전체 가능성의 합 $f(x)$ 로 나누어 확률의 총합을 $1$ 로 맞추는 공식이며, 두 가설을 비율(오즈비)로 비교할 때는 이 복잡한 분모가 깨끗하게 사라집니다.

    - **관련 기초 문서**: [확률론](../probability/index.md), [2. 빈도주의 추론](02-frequentist-inference.md)

!!! info "원문과 자료"

    - 교재: Bradley Efron, Trevor Hastie, *Computer Age Statistical Inference*, 3장 Bayesian Inference (p. 22–37)
    - 대표 예시: 물리학자의 쌍둥이 문제, 학생 22명 시험 점수(`mechanics`, `vectors`), 전립선암 유전자 데이터($N = 6{,}033$)

## 3.1 두 가지 예시

### 예시 1: 물리학자의 쌍둥이

초음파 검사로 쌍둥이 아들을 임신한 사실을 알게 된 물리학자가 의사에게 "일란성일 확률이 얼마인가요?"라고 물었습니다.
의사는 전체 쌍둥이 출산 중 일란성이 $1/3$, 이란성이 $2/3$ 라고 답했습니다.
모수 $\theta \in \{\text{일란성}, \text{이란성}\}$ 의 사전 확률은 $1/3$ 대 $2/3$ 입니다.

관측된 사건은 $x = \text{동성(Same Sex)}$ 입니다.
일란성 쌍둥이는 항상 동성이므로 $f_{\text{일란성}}(\text{동성}) = 1$ 이고, 이란성 쌍둥이는 동성일 확률이 $1/2$ 입니다.
오즈비 형태의 베이즈 정리를 적용하면 다음과 같습니다.

$$
\frac{g(\text{일란성} \mid \text{동성})}{g(\text{이란성} \mid \text{동성})} = \frac{1/3}{2/3} \cdot \frac{1}{1/2} = 1
$$

사전 오즈비 $1:2$ 가 우도비 $2:1$ 과 상쇄되어, 일란성과 이란성의 사후 확률은 각각 $0.5$ 가 됩니다.

??? note "수식 배경과 전개: 오즈비 $1$ 에서 사후 확률 $0.5$ 구하기와 정규화"

    **기호와 배경**

    오즈비(odds ratio) $1$ 이라는 숫자를 실제 확률($0.5$)로 바꾸려면 전체 확률의 합이 $1$ 이 되도록 정규화해야 합니다. 여기서 $g(\text{일란성} \mid \text{동성})$ 은 쌍둥이가 동성(아들-아들 또는 딸-딸)이라는 사실이 주어졌을 때 일란성일 사후 확률이며, $f(\text{동성})$ 은 일란성과 이란성을 모두 합쳐 동성 쌍둥이가 태어날 전체(주변) 확률입니다.

    **단계별 전개**

    1. 먼저 이란성 쌍둥이가 동성일 우도를 구합니다. 이란성 쌍둥이는 두 아이의 성별이 서로 독립이므로 (아들, 아들)일 확률 $\frac{1}{2}\cdot\frac{1}{2} = \frac{1}{4}$ 과 (딸, 딸)일 확률 $\frac{1}{4}$ 을 더해 $f_{\text{이란성}}(\text{동성}) = \frac{1}{4} + \frac{1}{4} = \frac{1}{2}$ 이 됩니다.
    2. 전체 확률의 법칙에 따라 분모인 주변 확률 $f(\text{동성})$ 을 계산합니다.

    $$
    f(\text{동성}) = g(\text{일란성}) f_{\text{일란성}}(\text{동성}) + g(\text{이란성}) f_{\text{이란성}}(\text{동성}) = \frac{1}{3}\cdot 1 + \frac{2}{3}\cdot \frac{1}{2} = \frac{2}{3}
    $$

    3. 이를 베이즈 정리에 그대로 대입하면 일란성일 사후 확률을 직접 얻습니다.

    $$
    g(\text{일란성} \mid \text{동성}) = \frac{(1/3) \cdot 1}{2/3} = \frac{1}{2} = 0.5
    $$

    4. 같은 결과를 오즈비에서도 바로 구할 수 있습니다. 일란성 확률을 $p$ 라 두면 이란성 확률은 $1 - p$ 이므로, 오즈비 식 $\frac{p}{1 - p} = 1$ 을 풀면 $p = 1 - p \implies 2p = 1 \implies p = 0.5$ 가 됩니다.

    원래 이란성이 두 배 많지만 동성이 나올 가능성은 일란성의 절반뿐이므로, '동성'이라는 관측 정보가 두 배의 차이를 정확히 상쇄해 50:50이 됩니다.

    - **관련 기초 문서**: [확률론](../probability/index.md), [13. 객관적 베이즈 추론과 MCMC](13-objective-bayes-mcmc.md)

이는 과거 출산 기록 전체를 모은 큰 표에서 "동성" 열만 잘라 조건부 비율을 세는 것과 같습니다.

### 예시 2: 학생 22명의 시험 점수 상관 계수

$n = 22$ 명의 학생이 치른 역학(`mechanics`)과 벡터(`vectors`) 시험 점수의 표본 상관 계수는 $\hat{\theta} = 0.498$ 입니다.
두 점수가 이변량 정규 분포를 따른다고 가정하면 표본 상관 계수 $\hat{\theta}$ 의 밀도 함수 $f_\theta(\hat{\theta})$ 는 피셔가 유도한 적분식으로 주어집니다.

이 문제에는 쌍둥이 예시처럼 풍부한 사전 경험이 없습니다.
세 가지 사전 분포를 적용해 사후 밀도를 비교하면 다음과 같습니다.

1. **평탄 사전 분포** (라플라스의 불충분 이유의 원리): $g(\theta) = \frac{1}{2}$ ($-1 \le \theta \le 1$). 사후 밀도는 우도 함수 $f_\theta(0.498)$ 에 비례합니다.
2. **제프리스 사전 분포**: $g_{\mathrm{Jeff}}(\theta) = \frac{1}{1 - \theta^2}$. 전체 적분값이 무한대인 비적분 가능(improper) 사전 분포지만, 적절한 사후 분포를 만듭니다. 사후 밀도가 오른쪽(큰 $\theta$)으로 약간 이동하며 95% 신용 구간은 $[0.093, 0.750]$ 입니다.
3. **삼각 축소 사전 분포**: $g(\theta) = 1 - |\theta|$. $\theta$ 가 0에 가까운 값을 선호하므로 사후 밀도가 왼쪽(작은 $\theta$)으로 이동합니다.

## 3.2 무정보 사전 분포

사전 정보가 없을 때 추론에 편향을 주지 않으려는 시도가 **무정보 사전 분포**(uninformative prior)입니다.
라플라스(Laplace)의 균등 사전 분포는 가장 단순한 시도였으나, 벤(Venn)과 피셔(Fisher)가 치명적 결함을 지적했습니다.
모수 $\theta$ 에 균등 사전 분포를 두면, 이를 변환한 $\gamma = e^\theta$ 에는 균등하지 않게 되어 $\Pr\{\theta > 0 \mid \hat{\theta}\} \neq \Pr\{\gamma > 1 \mid \hat{\theta}\}$ 같은 모순이 생깁니다.

해럴드 제프리스(Harold Jeffreys)는 1930년대에 피셔 정보량(4장)을 이용한 해결책을 제시했습니다.
일모수 밀도족 $f_\theta(x)$ 에서 피셔 정보량 $I_\theta$ 와 **제프리스 사전 분포**는 다음과 같습니다.

$$
I_\theta = E_\theta\!\left[\left(\frac{\partial}{\partial \theta} \log f_\theta(x)\right)^2\right], \qquad g_{\mathrm{Jeff}}(\theta) = I_\theta^{1/2} \propto \frac{1}{\sigma_\theta}
$$

여기서 $\sigma_\theta \approx I_\theta^{-1/2}$ 는 MLE $\hat{\theta}$ 의 근사 표준 편차입니다.
연쇄 법칙에 따라 $\tilde{I}_{\tilde{\theta}} = (\partial\theta / \partial\tilde{\theta})^2 I_\theta$ 이므로, 제프리스 사전 분포는 매끄러운 변수 변환 $\theta \leftrightarrow \tilde{\theta}$ 에 대해 일관되게 변환됩니다.
상관 계수 모형에서는 $\sigma_\theta \approx c(1 - \theta^2)$ 이므로 $g_{\mathrm{Jeff}}(\theta) = 1/(1 - \theta^2)$ 이 나옵니다.

??? note "수식 배경과 전개: 제프리스 사전 분포의 변수 변환 불변성 증명"

    **기호와 배경**

    모수 $\theta$ 대신 $\tilde{\theta} = \log\theta$ 나 $\gamma = e^\theta$ 처럼 단위를 바꾸어 표현해도 추론 결론이 흔들리지 않아야 합니다. 여기서 $E_\theta[\cdot]$ 은 모수가 $\theta$ 일 때 데이터 $x$ 에 대한 기댓값, $\frac{\partial}{\partial \theta}\log f_\theta(x)$ 는 로그 우도의 미분(스코어 함수), $I_\theta$ 는 데이터가 $\theta$ 에 대해 담고 있는 정보량(피셔 정보량)입니다. 기호 $\propto$ 는 "비례한다"는 뜻이고, $\left|\frac{d\theta}{d\tilde{\theta}}\right|$ 는 변수 변환 시 밀도 넓이를 보정해 주는 미분 비율(야코비안 절댓값)입니다.

    **단계별 전개**

    1. 일대일 매끄러운 변환 $\theta = h(\tilde{\theta})$ 에서 구간 확률 $g(\theta)|d\theta| = \tilde{g}(\tilde{\theta})|d\tilde{\theta}|$ 가 보존되려면, 어떤 사전 밀도든 다음 변수 변환 법칙을 만족해야 합니다.

    $$
    \tilde{g}(\tilde{\theta}) = g(\theta)\left|\frac{d\theta}{d\tilde{\theta}}\right|
    $$

    2. 균등 사전 $g(\theta) = \text{상수}$ 는 우변의 $\left|\frac{d\theta}{d\tilde{\theta}}\right|$ 때문에 $\tilde{g}(\tilde{\theta})$ 가 상수가 되지 않아 모순이 생깁니다. 이제 제프리스 사전 분포 $g_{\mathrm{Jeff}}(\theta) = I_\theta^{1/2}$ 이 이 규칙을 만족하는지 확인합니다.
    3. 미분의 연쇄 법칙(chain rule)을 쓰면 새 모수 $\tilde{\theta}$ 에 대한 로그 우도 미분은 다음과 같이 연결됩니다.

    $$
    \frac{\partial}{\partial \tilde{\theta}} \log f_{h(\tilde{\theta})}(x) = \frac{d\theta}{d\tilde{\theta}} \cdot \frac{\partial}{\partial \theta} \log f_\theta(x)
    $$

    4. 양변을 제곱하고 기댓값 $E_\theta[\cdot]$ 을 취하면, $x$ 에 무관한 상수 $\left(\frac{d\theta}{d\tilde{\theta}}\right)^2$ 가 기댓값 밖으로 나와 피셔 정보량의 변환 식 $\tilde{I}_{\tilde{\theta}} = \left(\frac{d\theta}{d\tilde{\theta}}\right)^2 I_\theta$ 를 얻습니다. 양변에 제곱근($1/2$ 제곱)을 취하면 다음과 같습니다.

    $$
    \tilde{g}_{\mathrm{Jeff}}(\tilde{\theta}) = \tilde{I}_{\tilde{\theta}}^{1/2} = I_\theta^{1/2} \left|\frac{d\theta}{d\tilde{\theta}}\right| = g_{\mathrm{Jeff}}(\theta)\left|\frac{d\theta}{d\tilde{\theta}}\right|
    $$

    피셔 정보량의 제곱근은 모수 단위를 바꿀 때 필요한 야코비안 미분 배율을 자동으로 생성하므로, 모수를 어떤 방식으로 변환하더라도 일관된 무정보 사전 분포를 유지합니다.

    - **관련 기초 문서**: [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [13. 객관적 베이즈 추론과 MCMC](13-objective-bayes-mcmc.md)

일모수 모형에서 제프리스 사전 분포의 95% 신용 구간은 네이만의 95% 빈도주의 신뢰 구간과 잘 일치합니다.
하지만 다모수 모형($\theta_1, \dots, \theta_{10}$ 등)에서는 결합 평탄 사전 분포 $g(\theta_1, \dots, \theta_{10}) = \text{상수}$ 가 심각한 과대 추정을 일으킬 수 있습니다(13장).

## 3.3 빈도주의 추론의 결함

베이즈 추론은 논리적으로 일관된(coherent) 체계를 갖추고 있지만, 빈도주의에는 역설이 생깁니다.

### 전압계 고장 우화

엔지니어가 튜브 12개의 전압을 $x \sim N(\theta, 1)$ 모형으로 측정해 82–99 범위의 값과 평균 $\bar{x} = 92$ 를 얻었습니다.
다음 날 전압계에 고장이 있어 100을 넘는 값은 모두 $100$ 으로 잘려 기록된다는 사실을 알게 됩니다.
실제 측정값 중 100을 넘은 것은 하나도 없었지만, 빈도주의자는 "가상의 반복 표본 $X$ 에서 100 초과 값이 잘릴 수 있으므로 $\bar{x} = 92$ 는 더 이상 불편 추정량이 아니다"라고 지적합니다.
반면 베이즈 통계학자는 실제 관측된 데이터 $x$ 의 우도만 쓰므로 평탄 사전 분포 아래에서 사후 기댓값 $\bar{x} = 92$ 를 그대로 유지합니다.

### 중단 규칙 문제 (Stopping rule)

매월 $x_i \sim N(\theta, 1)$ 을 관측해 누적 $z$-값 $Z_i = \sum_{j=1}^i x_j / \sqrt{i}$ 로 $H_0 : \theta = 0$ 대 $\theta > 0$ 을 검정하는 30개월 실험을 봅니다.
예정된 30개월 차에 $Z_{30} = 1.66 > 1.645$ 가 나와 유의 수준 $0.05$ 로 $H_0$ 를 기각했습니다.
그런데 연구자가 20개월 차에 데이터를 몰래 엿보았고($Z_{20} = 0.79$), 유의하지 않아 30개월까지 계속했다는 사실이 밝혀지면 문제가 생깁니다.
"20개월 또는 30개월 중 하나라도 $1.645$ 를 넘으면 중단"하는 규칙의 실제 제1종 오류 확률은 $0.05$ 가 아니라 $0.083$ 이기 때문입니다.
반면 베이즈 사후 분포 $g(\theta \mid x)$ 는 전체 데이터 우도 $L_x(\theta) = \prod_{i=1}^{30} \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}(x_i - \theta)^2}$ 에만 의존하므로 중단 규칙의 영향을 받지 않습니다.

??? note "수식 배경과 전개: 정규 우도 곱셈이 표본 평균과 표본 수에만 의존하는 이유"

    **기호와 배경**

    왜 베이즈 사후 분포는 실험자가 20개월 차에 중간 엿보기를 했는지 여부와 전혀 무관할까요? 식에서 $\prod_{i=1}^{30}$ (대문자 파이)는 $i$ 가 $1$ 부터 $30$ 까지 변할 때 뒤의 항들을 모두 **곱하라**는 기호이고, $e^u$ (또는 $\exp(u)$)는 자연상수 $e \approx 2.718$ 을 밑으로 하는 지수 함수입니다. $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ 는 관측값들의 표본 평균입니다.

    **단계별 전개**

    1. 지수 법칙 $e^a \cdot e^b = e^{a+b}$ 를 쓰면, $n=30$ 개 정규 밀도의 곱셈 $\prod_{i=1}^n$ 은 지수 안에서의 덧셈 $\sum_{i=1}^n$ 으로 바뀝니다.

    $$
    L_x(\theta) = \prod_{i=1}^n \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}(x_i - \theta)^2} = (2\pi)^{-n/2} \exp\!\left(-\frac{1}{2}\sum_{i=1}^n (x_i - \theta)^2\right)
    $$

    2. 지수 안의 제곱합 $\sum_{i=1}^n (x_i - \theta)^2$ 에 $\bar{x}$ 를 빼고 더하여 $(x_i - \bar{x}) + (\bar{x} - \theta)$ 로 쪼갠 뒤 제곱을 전개합니다.

    $$
    \sum_{i=1}^n (x_i - \theta)^2 = \sum_{i=1}^n (x_i - \bar{x})^2 + 2(\bar{x} - \theta)\sum_{i=1}^n (x_i - \bar{x}) + \sum_{i=1}^n (\bar{x} - \theta)^2
    $$

    3. 편차의 합은 항상 $\sum_{i=1}^n (x_i - \bar{x}) = 0$ 이므로 가운데 항이 사라지고, 마지막 항은 같은 값 $(\bar{x} - \theta)^2$ 이 $n$ 번 더해져 $n(\bar{x} - \theta)^2$ 이 됩니다. 첫째 항 $\sum_{i=1}^n (x_i - \bar{x})^2$ 은 $\theta$ 를 포함하지 않는 상수이므로 비례식에서는 정규화 상수에 흡수됩니다.

    $$
    L_x(\theta) \propto \exp\!\left(-\frac{n}{2}(\theta - \bar{x})^2\right)
    $$

    4. 여기에 평탄 사전 분포 $g(\theta) = \text{상수}$ 를 곱해 정규화하면 사후 분포는 평균 $\bar{x}$, 분산 $1/n$ 인 정규 분포 $N(\bar{x}, 1/n)$ 이 되며, 이 식에는 중단 규칙에 관한 항이 들어갈 자리가 없습니다.

    정규 모형의 우도는 오직 최종 표본 수 $n$ 과 표본 평균 $\bar{x}$ 를 통해서만 모수 $\theta$ 와 연결되므로, 베이즈 사후 분포는 중간 엿보기 여부와 무관하게 동일하게 계산됩니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md)

### 선택 편향 (승자의 저주)

전립선암 환자 52명과 대조군 50명에서 $N = 6{,}033$ 개 유전자의 효과 크기 추정값 $x_i \sim N(\theta_i, 1)$ 을 계산했습니다.
가장 큰 값은 610번 유전자의 $x_{610} = 5.29$ 입니다.
개별 추정값 $x_{610}$ 은 불편이지만, 6,033개 중 최댓값을 골랐기 때문에 실제 효과 $\theta_{610}$ 보다 위로 편향되어 있습니다(선택 편향, 회귀 평균 현상, 승자의 저주).

베이즈 추론은 데이터 기반 선택 과정이 우도를 바꾸지 않으므로 선택 편향 자체에 면역이 있습니다.
단, 6,033차원 모수 전체에 평탄 사전 분포를 쓰면 $\hat{\theta}_{610} = 5.29$ 라는 위험한 과대 추정을 내놓습니다.
15장에서 다루는 경험 베이즈 사전 분포를 써야 $\hat{\theta}_{610} = 4.11$ 로 적절히 축소됩니다.

## 3.4 베이즈와 빈도주의 비교

베이즈 추론과 빈도주의 추론은 같은 결합 모형 $g(\theta)f_\theta(x)$ 위에서 서로 직교하는 방향으로 움직입니다.

<figure markdown>
![3장 베이즈 추론과 빈도주의 추론의 수직·수평 비교](images/ch03-bayes-vs-frequentist.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 베이즈 추론(수직 절단)과 빈도주의 추론(수평 절단)</span>

베이즈 추론은 관측된 $x_{\mathrm{obs}}$ 를 고정하고 수직 방향의 사후 분포 $g(\theta \mid x_{\mathrm{obs}})$ 를 봅니다. 빈도주의 추론은 미지의 $\theta$ 를 고정하고 수평 방향의 표본 분포 $f_\theta(x)$ 를 봅니다.
</figcaption>
</figure>

| 비교 기준 | 베이즈 추론 | 빈도주의 추론 |
| --- | --- | --- |
| 핵심 선택 요소 | 사전 분포 $g(\theta)$ 의 선택 | 추정·검정 알고리즘 $t(x)$ 의 선택 |
| 조건화 대상 | 관측된 데이터 $x$ 를 고정 (수직 방향) | 미지의 참 모수 $\theta$ 를 고정 (수평 방향) |
| 추론의 일관성 | 단일 사후 분포 $g(\theta \mid x)$ 로 모든 질문에 답함 | 질문마다 다른 추정량을 설계하고 모수 전체에서 균형을 잡음 |
| 취약점 | 고차원에서 잘못된 사전 분포 선택 시 큰 편향 발생 | 중단 규칙, 선택 편향, 가정의 미세한 변화에 따른 역설 발생 |

컴퓨터 시대의 고차원 문제에서는 두 철학 중 하나만 고집할 필요가 없습니다.
경험 베이즈(6장)나 라쏘(16장)처럼 두 관점의 장점을 결합한 방법론이 가장 뛰어난 성능을 냅니다.

## 3.5 주해

토머스 베이즈(Thomas Bayes)의 정리는 사후 2년 뒤인 1763년 리처드 프라이스(Richard Price)가 왕립학회지에 발표했습니다.
제프리스의 객관적 베이즈 접근은 1950–1990년대 주관적 베이즈(Savage, de Finetti)에 밀렸으나, 마르코프 연쇄 몬테카를로(MCMC, 13장)의 등장으로 대규모 데이터 분석의 실전 도구로 부활했습니다.

## 이 장의 요약

| 개념 | 핵심 내용 |
| --- | --- |
| 베이즈 정리 | $g(\theta \mid x) = c_x L_x(\theta) g(\theta)$, 사후 오즈비는 사전 오즈비와 우도비의 곱입니다. |
| 제프리스 사전 분포 | $g_{\mathrm{Jeff}}(\theta) = I_\theta^{1/2}$, 변수 변환에 불변인 무정보 사전 분포입니다. |
| 빈도주의 역설 | 관측되지 않은 가능성(전압계 고장, 중간 엿보기)에 따라 추론이 달라집니다. |
| 수직 대 수평 관점 | 베이즈는 관측 데이터 $x$ 에 조건화하고, 빈도주의는 참 모수 $\theta$ 에 조건화합니다. |

## 다음 장

[4장](04-fisherian-mle.md)에서는 베이즈주의와 순수 빈도주의 사이의 독자적 영역을 구축한 피셔 추론과 최대 우도 추정(MLE), 피셔 정보량, 조건부 추론, 순열 검정을 다룹니다.
