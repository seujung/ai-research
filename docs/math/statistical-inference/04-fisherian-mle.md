---
title: 4. 피셔 추론과 최대 우도 추정
tags:
  - math
  - statistics
  - statistical-inference
  - fisher-information
  - mle
---

# 4. 피셔 추론과 최대 우도 추정

로널드 피셔(Sir Ronald Fisher)는 대표적인 반베이즈주의자였지만, 그렇다고 순수한 빈도주의자도 아니었습니다.
분산 분석, 유의성 검정, 최대 우도 추정(MLE) 같은 피셔의 방법론은 대개 빈도주의 방식으로 쓰였지만, 그 이면에는 베이즈주의와도 빈도주의와도 다른 독자적인 논리가 자리 잡고 있었습니다.
특히 최대 우도 추정은 컴퓨터 시대 통계학에서도 가장 핵심적인 추정 원리로 쓰입니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron, Trevor Hastie, *Computer Age Statistical Inference*, 4장 Fisherian Inference and Maximum Likelihood Estimation (p. 38–52)
    - 대표 예시: `gfr` 데이터($n = 211$), 궤양 수술 시험($n = 45$), 코시 모형 모의실험($n = 20$, $10{,}000$ 회), 백혈병 유전자 136 순열 검정($B = 10{,}000$)

## 4.1 우도와 최대 우도 추정

확률 밀도족 $f_\theta(x)$ 에서 데이터 $x$ 를 고정하고 모수 $\theta$ 를 움직일 때, **로그 우도 함수**(log likelihood function)와 **최대 우도 추정량**(MLE)은 다음과 같이 정의됩니다.

$$
l_x(\theta) = \log\{f_\theta(x)\}, \qquad \hat{\theta} = \arg\max_{\theta \in \Omega} \{l_x(\theta)\}
$$

??? note "수식 배경과 전개: 로그 우도와 최대 우도 추정량"

    - **기호와 배경**: $f_\theta(x)$ 는 모수(우리가 알고 싶은 미지의 값) $\theta$ 가 주어졌을 때 데이터 $x$ 가 관측될 확률 또는 확률 밀도입니다. $\Omega$ 는 모수 $\theta$ 가 가질 수 있는 모든 후보 값의 집합(모수 공간)이고, $\arg\max_{\theta \in \Omega}$ 는 그 함수값이 가장 커지게 만드는 $\theta$ 의 **위치**를 찾으라는 기호입니다(최댓값 자체가 아니라 그때의 $\theta$ 를 구합니다). $\hat{\theta}$ 위의 모자($\hat{\ }$)는 참값 $\theta$ 를 데이터로 추정한 값이라는 뜻입니다. $l_x(\theta) = \log\{f_\theta(x)\}$ 는 확률에 자연로그($\log$)를 취한 로그 우도 함수로, 데이터가 $n$ 개 독립적으로 주어질 때 확률들의 **곱셈**을 다루기 쉬운 **덧셈**으로 바꾸기 위해 씁니다.
    - **단계별 전개**:

    1. 서로 독립이고 같은 분포를 따르는 표본 $x_1, x_2, \dots, x_n$ 이 함께 관측될 결합 확률 밀도는 각 밀도를 모두 곱한 값입니다(기호 $\prod_{i=1}^n$ 은 $i=1$ 부터 $n$ 까지 차례대로 곱하라는 뜻입니다).

    $$
    L_{\mathbf{x}}(\theta) = \prod_{i=1}^n f_\theta(x_i)
    $$

    2. 여기에 자연로그 $\log$ 를 씌우면 로그의 성질($\log(AB) = \log A + \log B$)에 의해 곱셈이 덧셈 기호 $\sum_{i=1}^n$ ($i=1$ 부터 $n$ 까지 모두 더함)으로 바뀝니다.

    $$
    l_{\mathbf{x}}(\theta) = \log \left(\prod_{i=1}^n f_\theta(x_i)\right) = \sum_{i=1}^n \log f_\theta(x_i)
    $$

    3. $\log$ 함수는 입력이 커질수록 출력도 항상 함께 커지는 **단조 증가 함수**이므로, $L_{\mathbf{x}}(\theta)$ 를 최대로 만드는 $\theta$ 와 $l_{\mathbf{x}}(\theta)$ 를 최대로 만드는 $\theta$ 는 정확히 같습니다.

    4. 예를 들어 정규 분포 $f_\mu(x_i) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right)$ 에서 $\sigma$ 를 알고 평균 $\mu$ 만 추정할 때, 로그를 취하면 다음과 같습니다.

    $$
    l_{\mathbf{x}}(\mu) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2
    $$

    5. 최댓값에서 기울기(미분)는 $0$ 이 되므로, $\mu$ 로 미분해 $0$ 으로 두면 $\frac{1}{\sigma^2}\sum_{i=1}^n (x_i - \mu) = 0$, 즉 $\sum_{i=1}^n x_i = n\mu$ 가 되어 표본 평균 $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}$ 가 MLE로 나옵니다.
    6. **직관 한 줄**: 로그 우도 최대화는 "이미 손에 쥔 데이터가 가장 자연스럽게 나올 법한 모수 $\theta$ 를 고르되, 계산하기 편하도록 확률의 곱을 로그의 합으로 펼쳐 최댓값을 찾는 과정"입니다.

    - **관련 기초 문서**: [확률론 기초](../probability/index.md), [볼록 최적화 기초](../convex-optimization/index.md), [3장: 베이즈 추론](03-bayesian-inference.md)

모수의 함수 $\tau = T(\theta)$ 에 대한 MLE는 단순 대입 규칙 $\hat{\tau} = T(\hat{\theta})$ 로 얻습니다.

MLE가 고전과 현대 통계학에서 표준으로 자리 잡은 이유는 세 가지입니다.

1. **자동성**: 수치 최적화 알고리즘 하나로 별도의 이론적 유도 없이 $\hat{\theta}$ 를 구할 수 있습니다.
2. **빈도주의 최적성**: 대표본에서 MLE는 거의 불편이며 가능한 최소 분산을 달성합니다. 소표본에서도 최선 성능의 몇 퍼센트 이내로 효율적입니다.
3. **베이즈 정당성**: $g(\theta \mid x) = c_x g(\theta) e^{l_x(\theta)}$ 에서 평탄 사전 분포 $g(\theta) = \text{상수}$ 를 두면 $\hat{\theta}$ 는 사후 밀도의 최빈값이 됩니다.

### 예시: `gfr` 데이터 밀도 추정

2장의 `gfr` 데이터($n = 211$)에 i.i.d. 표본 $x_i \stackrel{\mathrm{iid}}{\sim} f_\theta(x)$ 를 가정하면 전체 로그 우도는 $l_{\mathbf{x}}(\theta) = \sum_{i=1}^n \log f_\theta(x_i)$ 입니다.

- **정규 모형** $\theta = (\mu, \sigma)$: 닫힌 해로 $(\hat{\mu}, \hat{\sigma}) = (54.3, 13.7)$ 을 얻습니다.
- **3-모수 감마 모형** $\theta = (\lambda, \sigma, \gamma)$ ($x \ge \lambda$): 닫힌 해가 없어 수치 최댓값으로 $(\hat{\lambda}, \hat{\sigma}, \hat{\gamma}) = (21.4, 5.47, 6.0)$ 을 얻습니다.

감마 모형이 정규 모형보다 왼쪽으로 치우친 형태를 더 잘 따라가지만, 두 모형 모두 히스토그램을 완전히 설명하지는 못합니다(5장에서 7-모수 지수족으로 개선합니다).

### 고차원에서의 MLE 한계

모수 차원이 수천 개로 커지면 MLE가 위험해질 수 있습니다.
3장의 전립선암 유전자 데이터($N = 6{,}033$)에서 각 유전자의 MLE는 $\hat{\theta}_i = x_i$ 입니다.
개별 추정량은 괜찮지만, 최댓값 $\tau = T(\boldsymbol{\theta}) = \max_i\{\theta_i\}$ 의 MLE인 $\hat{\tau} = 5.29$ 는 실제 값보다 크게 과대 추정됩니다.
고차원에서는 정칙화(regularized)된 MLE가 필요합니다.

## 4.2 피셔 정보량과 MLE

일모수 밀도족 $\mathcal{F} = \{f_\theta(x) : \theta \in \Omega, x \in \mathcal{X}\}$ 에서 $\theta$ 에 대한 1차 미분을 점(.)으로 표기합니다.
**점수 함수**(score function)는 로그 우도의 도함수입니다.

$$
\dot{l}_x(\theta) = \frac{\partial}{\partial \theta}\log f_\theta(x) = \frac{\dot{f}_\theta(x)}{f_\theta(x)}
$$

적분과 미분의 순서를 바꿀 수 있는 정칙 조건 아래에서 점수 함수의 기댓값은 0입니다.

$$
E_\theta\!\left[\dot{l}_x(\theta)\right] = \int_{\mathcal{X}} \dot{f}_\theta(x)\, dx = \frac{\partial}{\partial \theta}\int_{\mathcal{X}} f_\theta(x)\, dx = \frac{\partial}{\partial \theta}(1) = 0
$$

**피셔 정보량**(Fisher information) $I_\theta$ 는 점수 함수의 분산으로 정의합니다.

$$
I_\theta = \int_{\mathcal{X}} \dot{l}_x(\theta)^2 f_\theta(x)\, dx, \qquad \dot{l}_x(\theta) \sim (0, I_\theta)
$$

로그 우도의 2차 도함수 $\ddot{l}_x(\theta) = \frac{\partial^2}{\partial\theta^2}\log f_\theta(x)$ 의 기댓값은 $E_\theta[\ddot{l}_x(\theta)] = -I_\theta$ 를 만족합니다.

??? note "수식 배경과 전개: 점수 함수의 기댓값 0과 피셔 정보량 등식"

    - **기호와 배경**: 기호 $\frac{\partial}{\partial \theta}$ 는 다른 변수는 고정하고 모수 $\theta$ 에 대해서만 미분한다는 편미분 기호이며, 글자 위의 점 하나($\dot{f}_\theta, \dot{l}_x$)는 $\theta$ 에 대한 1차 미분, 점 두 개($\ddot{f}_\theta, \ddot{l}_x$)는 2차 미분을 뜻합니다. 적분 기호 $\int_{\mathcal{X}} \cdots\,dx$ 는 가능한 모든 데이터 값 $x$ 에 대해 밀도를 더해(연속 합) 전체를 모은다는 뜻이고, $E_\theta[\cdot]$ 는 밀도 $f_\theta(x)$ 를 가중치로 삼아 계산한 평균(기댓값)입니다. 점수 함수 $\dot{l}_x(\theta)$ 의 분산 $I_\theta$ 를 **피셔 정보량**이라 부르며, $\theta$ 가 조금 바뀔 때 데이터 분포가 얼마나 민감하게 달라지는지를 잽니다.
    - **단계별 전개**:

    1. 먼저 로그 미분 법칙($\frac{d}{d\theta}\log u(\theta) = \frac{u'(\theta)}{u(\theta)}$)을 적용하면 점수 함수는 다음과 같이 정리됩니다.

    $$
    \dot{l}_x(\theta) = \frac{\partial}{\partial \theta}\log f_\theta(x) = \frac{\dot{f}_\theta(x)}{f_\theta(x)} \quad \Longrightarrow \quad \dot{f}_\theta(x) = \dot{l}_x(\theta)\, f_\theta(x)
    $$

    2. 확률 밀도 함수를 모든 $x$ 에 대해 적분하면 항상 $1$ 이므로($\int_{\mathcal{X}} f_\theta(x)\,dx = 1$), 양변을 $\theta$ 로 미분하면 우변은 상수 $1$ 의 미분인 $0$ 이 됩니다. 미분과 적분의 순서를 바꿀 수 있으면 다음이 성립합니다.

    $$
    0 = \frac{\partial}{\partial \theta}\int_{\mathcal{X}} f_\theta(x)\,dx = \int_{\mathcal{X}} \dot{f}_\theta(x)\,dx = \int_{\mathcal{X}} \dot{l}_x(\theta)\, f_\theta(x)\,dx = E_\theta\!\left[\dot{l}_x(\theta)\right]
    $$

    3. 점수 함수의 평균이 $0$ 이므로, 분산의 정의 $\mathrm{var}(Z) = E[(Z - E[Z])^2]$ 에서 평균 항이 사라져 $I_\theta = E_\theta[\dot{l}_x(\theta)^2] = \int_{\mathcal{X}} \dot{l}_x(\theta)^2 f_\theta(x)\,dx$ 가 됩니다.

    4. 이제 $\dot{l}_x(\theta) = \frac{\dot{f}_\theta(x)}{f_\theta(x)}$ 를 $\theta$ 로 한 번 더 미분할 때 분수 미분 공식 $\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}$ 을 적용합니다.

    $$
    \ddot{l}_x(\theta) = \frac{\ddot{f}_\theta(x) f_\theta(x) - \dot{f}_\theta(x)^2}{f_\theta(x)^2} = \frac{\ddot{f}_\theta(x)}{f_\theta(x)} - \left(\frac{\dot{f}_\theta(x)}{f_\theta(x)}\right)^2 = \frac{\ddot{f}_\theta(x)}{f_\theta(x)} - \dot{l}_x(\theta)^2
    $$

    5. 양변에 기댓값 $E_\theta[\cdot]$ (즉 $f_\theta(x)$ 를 곱해 적분)를 취하면 첫째 항은 $\int_{\mathcal{X}} \ddot{f}_\theta(x)\,dx = \frac{\partial^2}{\partial \theta^2}\int_{\mathcal{X}} f_\theta(x)\,dx = \frac{\partial^2}{\partial \theta^2}(1) = 0$ 이 되어 사라지고, 둘째 항만 남아 $E_\theta[\ddot{l}_x(\theta)] = -E_\theta[\dot{l}_x(\theta)^2] = -I_\theta$ 를 얻습니다.
    6. **직관 한 줄**: 로그 우도 곡선이 참값 부근에서 아래로 가파르게 휘어 있을수록($-\ddot{l}_x$ 가 클수록) 모수가 조금만 어긋나도 우도가 크게 떨어지므로 데이터가 주는 정보량 $I_\theta$ 가 큽니다.

    - **관련 기초 문서**: [확률론 기초](../probability/index.md), [실해석학 기초](../real-analysis/index.md), [정보이론 기초](../information-theory/index.md)

### 피셔의 기본 정리와 크라메르-라오 하한

i.i.d. 표본 $\mathbf{x} = (x_1, \dots, x_n)$ 에서 총 점수 함수는 $\dot{l}_{\mathbf{x}}(\theta) = \sum_{i=1}^n \dot{l}_{x_i}(\theta)$ 입니다.
MLE $\hat{\theta}$ 는 $\dot{l}_{\mathbf{x}}(\hat{\theta}) = 0$ 을 만족하므로, 참값 $\theta$ 주변에서 1차 테일러 근사를 하면 다음과 같습니다.

$$
\hat{\theta} \approx \theta + \frac{\dot{l}_{\mathbf{x}}(\theta)/n}{-\ddot{l}_{\mathbf{x}}(\theta)/n}
$$

중심 극한 정리에 의해 분자 $\dot{l}_{\mathbf{x}}(\theta)/n \overset{\cdot}{\sim} N(0, I_\theta/n)$ 이고, 큰 수의 법칙에 의해 분모 $-\ddot{l}_{\mathbf{x}}(\theta)/n \to I_\theta$ 입니다.
따라서 대표본에서 MLE는 다음 점근 정규 분포를 따릅니다.

$$
\hat{\theta} \overset{\cdot}{\sim} N\!\left(\theta, \frac{1}{n I_\theta}\right)
$$

??? note "수식 배경과 전개: 1차 테일러 근사와 MLE의 점근 정규 분포"

    - **기호와 배경**: $\mathbf{x} = (x_1, \dots, x_n)$ 은 $n$ 개의 독립 관측값을 모은 벡터이고, $\dot{l}_{\mathbf{x}}(\theta) = \sum_{i=1}^n \dot{l}_{x_i}(\theta)$ 는 전체 표본의 점수 함수 합입니다. 기호 $\approx$ 는 근사적으로 같다는 뜻이고, $\overset{\cdot}{\sim}$ 는 표본 수 $n$ 이 커질 때 해당 분포에 점근적으로 가까워진다는 뜻입니다. $N(\mu, \sigma^2)$ 는 평균이 $\mu$ 이고 분산이 $\sigma^2$ 인 정규 분포(종 모양 분포)를 나타냅니다. MLE $\hat{\theta}$ 는 로그 우도의 꼭대기에서 찾으므로 그 지점의 기울기 $\dot{l}_{\mathbf{x}}(\hat{\theta})$ 가 $0$ 이 된다는 성질을 이용해 $\hat{\theta}$ 의 오차 크기를 계산합니다.
    - **단계별 전개**:

    1. 함수 $g(\hat{\theta})$ 를 참값 $\theta$ 근처에서 직선으로 근사하는 1차 테일러 전개 $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ 를 점수 함수 $\dot{l}_{\mathbf{x}}(\cdot)$ 에 적용합니다. 이때 MLE 정의에 따라 좌변 $\dot{l}_{\mathbf{x}}(\hat{\theta})$ 는 $0$ 입니다.

    $$
    0 = \dot{l}_{\mathbf{x}}(\hat{\theta}) \approx \dot{l}_{\mathbf{x}}(\theta) + \ddot{l}_{\mathbf{x}}(\theta)(\hat{\theta} - \theta)
    $$

    2. $\hat{\theta} - \theta$ 에 대해 식을 정리하고, 분자와 분모를 모두 표본 크기 $n$ 으로 나눕니다.

    $$
    \hat{\theta} - \theta \approx \frac{\dot{l}_{\mathbf{x}}(\theta)}{-\ddot{l}_{\mathbf{x}}(\theta)} = \frac{\frac{1}{n}\sum_{i=1}^n \dot{l}_{x_i}(\theta)}{-\frac{1}{n}\sum_{i=1}^n \ddot{l}_{x_i}(\theta)}
    $$

    3. 분자를 보면, 각 $\dot{l}_{x_i}(\theta)$ 는 평균 $0$, 분산 $I_\theta$ 인 독립 변수들의 평균입니다. 중심 극한 정리에 따라 표본 평균의 분산은 $1/n$ 배가 되어 $\frac{1}{n}\dot{l}_{\mathbf{x}}(\theta) \overset{\cdot}{\sim} N\!\left(0, \frac{I_\theta}{n}\right)$ 를 따릅니다.

    4. 분모를 보면, 큰 수의 법칙에 따라 표본 평균 $-\frac{1}{n}\sum_{i=1}^n \ddot{l}_{x_i}(\theta)$ 는 기댓값 $-E_\theta[\ddot{l}_x(\theta)] = I_\theta$ 라는 하나의 상수로 수렴합니다.

    5. 정규 분포를 따르는 분자를 상수 $I_\theta$ 로 나누면 분산은 $I_\theta^2$ 으로 나뉘므로($\mathrm{var}(Z/c) = \mathrm{var}(Z)/c^2$), 다음을 얻습니다.

    $$
    \mathrm{var}(\hat{\theta} - \theta) \approx \frac{I_\theta / n}{I_\theta^2} = \frac{1}{n I_\theta} \quad \Longrightarrow \quad \hat{\theta} \overset{\cdot}{\sim} N\!\left(\theta, \frac{1}{n I_\theta}\right)
    $$

    6. **직관 한 줄**: 데이터가 $n$ 개 모이면 정보량은 $n I_\theta$ 배로 늘어나고, 반대로 추정값의 불확실성(분산)은 그 역수인 $\frac{1}{n I_\theta}$ 로 줄어듭니다.

    - **관련 기초 문서**: [확률론 기초](../probability/index.md), [2장: 빈도주의 추론](02-frequentist-inference.md)

예를 들어 $x_i \stackrel{\mathrm{iid}}{\sim} N(\theta, \sigma^2)$ ($\sigma^2$ 기지)이면 $I_\theta = 1/\sigma^2$ 이고 $\hat{\theta} = \bar{x} \sim N(\theta, \sigma^2/n)$ 이 됩니다.

또한 임의의 불편 추정량 $\tilde{\theta} = t(\mathbf{x})$ 에 대해 코시-슈바르츠 부등식을 적용하면 **크라메르-라오 하한**(Cramér–Rao lower bound)이 성립합니다.

$$
\mathrm{var}_\theta\{\tilde{\theta}\} \ge \frac{1}{n I_\theta}
$$

??? note "수식 배경과 전개: 코시-슈바르츠 부등식으로 유도하는 크라메르-라오 하한"

    - **기호와 배경**: $\tilde{\theta} = t(\mathbf{x})$ 는 표본 $\mathbf{x}$ 로 계산한 임의의 추정량 중 평균적으로 참값과 같은(**불편**, $E_\theta[\tilde{\theta}] = \theta$) 추정량을 뜻합니다. $\mathrm{var}_\theta\{\tilde{\theta}\}$ 는 이 추정량이 참값 주위에서 얼마나 흔들리는지 나타내는 분산이고, $\mathrm{cov}_\theta(A, B) = E_\theta[(A - E_\theta[A])(B - E_\theta[B])]$ 는 두 확률 변수가 함께 움직이는 정도인 공분산입니다. 크라메르-라오 하한은 "아무리 똑똑한 불편 추정량을 만들어도 그 분산을 $\frac{1}{nI_\theta}$ 보다 더 작게 줄일 수는 없다"는 이론적 한계선입니다.
    - **단계별 전개**:

    1. $\tilde{\theta} = t(\mathbf{x})$ 가 불편 추정량이라는 조건을 적분으로 적고, 양변을 $\theta$ 로 미분합니다(좌변 $\theta$ 의 미분은 $1$ 입니다). 여기서 $f_\theta(\mathbf{x}) = \prod_{i=1}^n f_\theta(x_i)$ 입니다.

    $$
    E_\theta[\tilde{\theta}] = \int t(\mathbf{x}) f_\theta(\mathbf{x})\,d\mathbf{x} = \theta \quad \Longrightarrow \quad \int t(\mathbf{x}) \dot{f}_\theta(\mathbf{x})\,d\mathbf{x} = 1
    $$

    2. 앞선 로그 미분 공식 $\dot{f}_\theta(\mathbf{x}) = \dot{l}_{\mathbf{x}}(\theta) f_\theta(\mathbf{x})$ 를 대입하면 기댓값 형태로 바뀝니다.

    $$
    1 = \int t(\mathbf{x}) \dot{l}_{\mathbf{x}}(\theta) f_\theta(\mathbf{x})\,d\mathbf{x} = E_\theta\!\left[\tilde{\theta}\,\dot{l}_{\mathbf{x}}(\theta)\right]
    $$

    3. 점수 함수의 기댓값은 $E_\theta[\dot{l}_{\mathbf{x}}(\theta)] = 0$ 이므로, 공분산 공식 $\mathrm{cov}(A, B) = E[AB] - E[A]E[B]$ 에서 뒤쪽 항 $E_\theta[\tilde{\theta}]E_\theta[\dot{l}_{\mathbf{x}}(\theta)]$ 이 $0$ 이 되어 $\mathrm{cov}_\theta\!\left(\tilde{\theta}, \dot{l}_{\mathbf{x}}(\theta)\right) = 1$ 이 됩니다.

    4. 이제 두 확률 변수의 상관계수 제곱이 항상 $1$ 이하라는 코시-슈바르츠 부등식 $\big(\mathrm{cov}(A, B)\big)^2 \le \mathrm{var}(A)\,\mathrm{var}(B)$ 를 적용합니다.

    $$
    1^2 = \left[\mathrm{cov}_\theta\!\left(\tilde{\theta}, \dot{l}_{\mathbf{x}}(\theta)\right)\right]^2 \le \mathrm{var}_\theta\{\tilde{\theta}\} \cdot \mathrm{var}_\theta\!\left\{\dot{l}_{\mathbf{x}}(\theta)\right\}
    $$

    5. 독립 표본의 분산은 더해지므로 $\mathrm{var}_\theta\{\dot{l}_{\mathbf{x}}(\theta)\} = \sum_{i=1}^n \mathrm{var}_\theta\{\dot{l}_{x_i}(\theta)\} = n I_\theta$ 입니다. 이를 위 부등식에 대입하고 양변을 $n I_\theta$ 로 나누면 하한이 나옵니다.

    $$
    1 \le \mathrm{var}_\theta\{\tilde{\theta}\} \cdot (n I_\theta) \quad \Longrightarrow \quad \mathrm{var}_\theta\{\tilde{\theta}\} \ge \frac{1}{n I_\theta}
    $$

    6. **직관 한 줄**: 추정량의 분산은 데이터 자체가 지닌 피셔 정보량 $nI_\theta$ 의 역수보다 결코 작아질 수 없으며, 대표본 MLE는 바로 이 이론적 최소 분산에 도달합니다.

    - **관련 기초 문서**: [확률론 기초](../probability/index.md), [선형대수학 기초](../linear-algebra/index.md), [정보이론 기초](../information-theory/index.md)

MLE는 엄밀히 불편은 아니더라도 편향 제곱이 $O(1/n^2)$, 분산이 $O(1/n)$ 이므로 대표본에서 사실상 최선의 불편 추정량과 같은 최소 분산을 달성합니다.

## 4.3 조건부 추론

피셔는 추론을 할 때 데이터에서 모수에 대한 정보는 없지만 추론의 틀을 정해 주는 **보조 통계량**(ancillary statistic)에 조건화해야 한다고 주장했습니다.

1. **무작위 표본 크기**: 동전을 던져 $n=25$ 와 $n=100$ 중 $n=25$ 가 결정되었다면 $\bar{x}$ 의 표준 편차는 비조건적 값 $0.158$ 이 아니라 조건부 값 $1/\sqrt{25} = 0.2$ 여야 합니다.
2. **회귀 모형과 분할표**: 회귀 분석에서는 공변량 행렬 $\mathbf{x}$ 를 고정하고 조건부 표준 오차를 계산합니다. 45명의 궤양 환자를 신·구 수술에 배정한 $2 \times 2$ 분할표(성공/실패: 신수술 9/12, 구수술 7/17)에서도 피셔는 주변 합 $(16, 29, 21, 24)$ 을 고정한 조건부 정확 검정을 제안했습니다.

조건부 추론에는 **더 관련성 높은 추론**을 주고 **계산이 단순해진다**는 두 가지 장점이 있습니다.

### 관측 피셔 정보량과 코시 모형

피셔는 MLE의 분산 근사로 기댓값 정보량 $n I_{\hat{\theta}}$ 대신 **관측 피셔 정보량**(observed Fisher information) $I(x)$ 를 쓰라고 권했습니다.

$$
I(x) = -\ddot{l}_x(\hat{\theta}) = -\left.\frac{\partial^2}{\partial \theta^2} l_x(\theta)\right|_{\hat{\theta}}, \qquad \hat{\theta} \overset{\cdot}{\sim} N\!\left(\theta, \frac{1}{I(x)}\right)
$$

??? note "수식 배경과 전개: 관측 피셔 정보량의 곡률과 근사 정규성"

    - **기호와 배경**: $\left.\frac{\partial^2}{\partial \theta^2} l_x(\theta)\right|_{\hat{\theta}}$ 는 로그 우도 $l_x(\theta)$ 를 $\theta$ 에 대해 두 번 미분한 뒤 그 식에 최댓값 위치 $\theta = \hat{\theta}$ 를 대입하라는 뜻입니다. 2차 도함수는 그래프가 아래로 볼록한지 위로 볼록한지(곡률)를 알려주며, 최댓값 $\hat{\theta}$ 에서는 그래프가 위로 솟은 산봉우리 모양이므로 2차 도함수 $\ddot{l}_x(\hat{\theta})$ 가 음수($< 0$)입니다. 앞에 마이너스($-$)를 붙여 양수로 만든 $I(x) = -\ddot{l}_x(\hat{\theta})$ 를 **관측 피셔 정보량**이라 부릅니다.
    - **단계별 전개**:

    1. 최댓값 $\hat{\theta}$ 주위에서 로그 우도 함수 $l_x(\theta)$ 를 2차 테일러 급수로 전개합니다. 꼭대기에서는 기울기가 $\dot{l}_x(\hat{\theta}) = 0$ 이므로 1차 항이 사라집니다.

    $$
    l_x(\theta) \approx l_x(\hat{\theta}) + \dot{l}_x(\hat{\theta})(\theta - \hat{\theta}) + \frac{1}{2}\ddot{l}_x(\hat{\theta})(\theta - \hat{\theta})^2 = l_x(\hat{\theta}) - \frac{1}{2} I(x)(\theta - \hat{\theta})^2
    $$

    2. 양변에 지수 함수 $e^{(\cdot)}$ 를 취해 우도 함수 $L_x(\theta) = e^{l_x(\theta)}$ 형태로 복원합니다.

    $$
    L_x(\theta) = e^{l_x(\theta)} \approx e^{l_x(\hat{\theta})} \cdot \exp\!\left( -\frac{(\theta - \hat{\theta})^2}{2 \cdot [1 / I(x)]} \right)
    $$

    3. 정규 분포 밀도 함수 $\exp\!\left(-\frac{(\theta - \mu)^2}{2\sigma^2}\right)$ 와 지수 안쪽을 비교하면, 중심이 $\hat{\theta}$ 이고 분산 $\sigma^2$ 자리에 $1/I(x)$ 가 들어간 종 모양 곡선과 같아집니다.

    4. 따라서 $I(x)$ 가 크다(봉우리가 뾰족하다)는 것은 분산 $1/I(x)$ 가 작아 추정이 정밀함을, $I(x)$ 가 작다(봉우리가 넓적하다)는 것은 분산 $1/I(x)$ 가 커서 불확실성이 큼을 나타냅니다.
    5. **직관 한 줄**: 기댓값 정보량 $nI_{\hat{\theta}}$ 가 "평균적인 표본의 정밀도"라면, 관측 피셔 정보량 $I(x)$ 는 "내가 지금 실제로 손에 쥔 표본의 우도 곡선이 얼마나 뾰족한지"를 직접 재는 정밀도 척도입니다.

    - **관련 기초 문서**: [5장: 모수 모형과 지수족](05-parametric-exponential-families.md), [실해석학 기초](../real-analysis/index.md)

$I(x)$ 는 표본 배치에 따라 달라지는 근사 보조 통계량 역할을 합니다.
이를 확인하기 위해 코시(Cauchy) 위치 모형 $f_\theta(x) = \frac{1}{\pi}\frac{1}{1+(x-\theta)^2}$ ($\theta = 0$)에서 크기 $n = 20$ 인 표본 $10{,}000$ 개를 뽑아 $1/I(x)$ 분위수 구간별 $\hat{\theta}$ 의 조건부 분산을 계산했습니다.
비조건적 분산 $1/(nI_\theta)$ 은 $0.10$ 으로 일정하지만, 실제 조건부 분산은 $1/I(x)$ 에 따라 $0.05$ 에서 $0.20$ 까지 변하며 $1/I(x)$ 를 잘 따릅니다.

<figure markdown>
![4장 코시 위치 모형과 관측 피셔 정보량](images/ch04-fisher-info-cauchy.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 코시 위치 모형과 관측 피셔 정보량 $I(x)$</span>

표본이 좁게 모이면 로그 우도 봉우리가 뾰족해져 $I(x)$ 가 크고 분산 $1/I(x)$ 가 작습니다(왼쪽). 표본이 넓게 퍼지면 로그 우도가 평평하거나 이봉성을 띠어 $I(x)$ 가 작고 분산이 커집니다(오른쪽).
</figcaption>
</figure>

다모수 모형 $\boldsymbol{\theta} \in \mathbb{R}^p$ 에서도 같은 원리로 $\hat{\boldsymbol{\theta}} \overset{\cdot}{\sim} N_p(\boldsymbol{\theta}, \mathbf{I}(\mathbf{x})^{-1})$ 가 성립합니다.

## 4.4 순열 검정과 무작위 배정

피셔 추론은 정규 분포 가정에 지나치게 의존한다는 비판을 받았습니다.
이에 피셔는 모형 가정이 필요 없는 **순열 검정**(permutation test)을 제시했습니다.

1장의 백혈병 136번 유전자 데이터(ALL 47명, AML 25명)에서 2-표본 $t$-통계량은 $t = 3.13$ 이며 정규 이론 양측 유의 수준은 $0.0025$ 입니다.
대신 72개 관측값의 순서 통계량을 고정한 채 47개와 25개로 무작위 분할하는 순열을 $B = 10{,}000$ 회 반복해 $t^*$ 를 구합니다.

$$
\text{순열 유의 수준} = \frac{\#\{|t_i^*| \ge |t|\}}{B}
$$

실험 결과 $10{,}000$ 회 중 $22$ 회만 $|t^*| \ge 3.13$ 을 넘어 순열 유의 수준은 $0.0022$ 가 되었습니다.
정규 가정이 없어도 두 군의 차이가 우연이 아님을 확인한 것입니다.

더 나아가 피셔는 임상 시험에서 환자를 치료군에 **무작위 배정**(randomization)할 것을 강조했습니다.
관찰 연구인 ALL/AML 비교에서는 나이·체중 같은 교란 변수를 배제할 수 없지만, 무작위 임상 시험(RCT)은 순열 검정에 인과적 정당성을 부여합니다.

## 4.5 주해

베이즈를 왼쪽, 빈도주의를 오른쪽에 둔다면 피셔 추론은 그 중간에 놓입니다.
피셔가 사전 분포 없이 사후 확률 같은 분포를 얻으려 했던 신뢰 추론(fiducial inference)은 실패로 끝났으나, 현대에 신뢰 분포(confidence distribution, 11장)라는 이름으로 다시 논의되고 있습니다.

## 이 장의 요약

| 개념 | 핵심 내용 |
| --- | --- |
| MLE | $\hat{\theta} = \arg\max l_x(\theta)$, 자동 계산이 가능하고 대표본에서 최소 분산을 달성합니다. |
| 피셔 정보량 | $I_\theta = \mathrm{var}_\theta(\dot{l}_x(\theta)) = -E_\theta[\ddot{l}_x(\theta)]$, 불편 추정량 분산의 하한(크라메르-라오 하한) $\frac{1}{nI_\theta}$ 을 결정합니다. |
| 조건부 추론 | 보조 통계량 또는 관측 피셔 정보량 $I(x) = -\ddot{l}_x(\hat{\theta})$ 에 조건화해 현재 표본에 맞는 정확도를 얻습니다. |
| 순열과 무작위 배정 | 분포 가정 없는 유의성 검정($p = 0.0022$)과 RCT의 인과적 근거를 제공합니다. |

## 다음 장

[5장](05-parametric-exponential-families.md)에서는 고전 통계의 토대인 단변량·다변량 정규 모형, 다모수 피셔 정보량, 다항 분포, 그리고 이들을 하나로 묶는 **지수족**을 다룹니다.
