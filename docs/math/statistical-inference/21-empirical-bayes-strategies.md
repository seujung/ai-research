---
title: 21. 경험적 베이즈 추정 전략
tags:
  - math
  - statistics
  - statistical-inference
  - empirical-bayes
  - deconvolution
  - g-modeling
---

# 21. 경험적 베이즈 추정 전략

고전 통계 추론은 단일 추정이나 단일 가설 검정처럼 관심 사례 하나에 대한 직접 증거(direct evidence)를 해석하는 데 집중했습니다.
반면 현대 통계의 핵심은 제임스–스타인 추정량이나 거짓발견율(FDR)처럼 다른 사례들의 경험에서 배우는 **간접 증거(indirect evidence)** 의 활용입니다.

경험적 베이즈(empirical Bayes)는 겉보기에 빈도주의 추정량을 베이즈 규칙에 대입하는 단순한 절차처럼 보입니다.
그러나 그 이면에는 관측 데이터로부터 미지의 사전분포 $g(\theta)$ 를 학습해야 하는 까다로운 역문제, 즉 **베이즈 역합성곱(Bayes deconvolution)** 이 놓여 있습니다.
이 장에서는 사전분포 공간 $\theta$ 에서 모형화하는 **$g$-모델링($g$-modeling)** 과 관측 공간 $x$ 에서 모형화하는 **$f$-모델링($f$-modeling)** 을 대조하며 각각의 전략과 정확도를 다룹니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 21: Empirical Bayes Estimation Strategies (p. 421–445)
    - 주요 예시: 인공 혼합 분포 역합성곱 ($N = 1000$), 인공 마이크로어레이 ($N = 10,000$), 전립선암 데이터 ($N = 6033$), 수술 림프절 데이터(GLMM)

## 21.1 베이즈 역합성곱

경험적 베이즈의 기본 모형은 관측할 수 없는 모수 $\Theta_1, \dots, \Theta_N$ 이 미지의 사전 밀도 $g(\theta)$ (이산 확률 질량 포함 가능)에서 독립 추출된 뒤, 각 $\Theta_i$ 로부터 알려진 분포족 $p_i(X_i \mid \Theta_i)$ 를 거쳐 관측값 $X_i$ 가 생성되는 구조입니다.

$$
\Theta_i \stackrel{\text{iid}}{\sim} g(\theta), \qquad X_i \mid \Theta_i \stackrel{\text{ind}}{\sim} p_i(X_i \mid \Theta_i), \quad i = 1, \dots, N
$$

통계학자에게 주어진 자료는 오직 주변 밀도 $f_i(X_i)$ 에서 나온 표본 $X_1, \dots, X_N$ 뿐입니다.

$$
f_i(X_i) = \int_{\mathcal{T}} p_i(X_i \mid \theta_i) g(\theta_i)\, d\theta_i
$$

정규 모형 $X_i \sim N(\Theta_i, \sigma^2)$ 에서는 $f = g * N(0, \sigma^2)$ 로, $g$ 와 정규 밀도의 **합성곱(convolution)** 이 됩니다.
따라서 $X_1, \dots, X_N$ 으로부터 $g(\theta)$ 를 복원하는 작업은 **역합성곱(deconvolution)** 입니다.

역합성곱은 대표적인 **불량 조건(ill-posed) 문제**입니다.
합성곱은 $g(\theta)$ 의 큰 변화를 매끄럽게 뭉개어 $f(x)$ 에 작은 차이만 남깁니다.
반대로 역합성곱을 수행할 때는 $f(x)$ 추정의 작은 오차가 $g(\theta)$ 스케일에서 크게 증폭됩니다.
예를 들어 $\frac{7}{8} N(0, 0.5^2) + \frac{1}{8} \text{Uniform}[-3, 3]$ 혼합 분포 $g(\theta)$ 에 $N(0, 1)$ 잡음이 더해지면, 주변 밀도 $f(x)$ 는 원래의 봉우리와 단절이 사라져 훨씬 넓고 완만해집니다.

## 21.2 $g$-모델링과 추정

비모수적으로 $g(\theta)$ 를 아무런 제약 없이 추정하면, 정규 오차 모형에서 수렴 속도가 $(\log N)^{-1}$ 수준으로 매우 느립니다.
실용적인 해결책은 모수 공간 $\mathcal{T} = \{\theta_{(1)}, \dots, \theta_{(m)}\}$ 을 이산화한 뒤, $g$ 를 저차원 $p$-모수 지수족으로 모형화하는 **모수적 $g$-모델링**입니다.

$$
g(\alpha) = \exp\{Q\alpha - \phi(\alpha)\}, \qquad \phi(\alpha) = \log \sum_{j=1}^m e^{Q_j^\top \alpha}
$$

여기서 $\alpha \in \mathbb{R}^p$ 는 자연 모수, $Q$ 는 $m \times p$ 구조 행렬입니다(예: 5차 다항식이나 자연 스플라인 기저).

관측 공간도 $\mathcal{X} = \{x_{(1)}, \dots, x_{(n)}\}$ 로 이산화하고 전이 행렬 $P = (p_{kj})$ (단, $p_{kj} = \Pr\{X_i = x_{(k)} \mid \Theta_i = \theta_{(j)}\}$)를 정의하면, 주변 분포는 행렬 곱셈으로 단순화됩니다.

$$
f(\alpha) = P g(\alpha)
$$

관측 빈도 벡터 $y = (y_1, \dots, y_n)$ 은 다항분포 $y \sim \text{Mult}_n(N, f(\alpha))$ 를 따르며, 추론은 반대 순서 $y \to \hat{\alpha} \to f(\hat{\alpha}) \to g(\hat{\alpha})$ 로 진행됩니다.
$n$-차원 확률 단체 $S_n$ 위의 비모수 비율 $y/N$ 을 $p$-차원 곡면족 $\mathcal{F} = \{f(\alpha) : \alpha \in \mathcal{A}\}$ 위에 이탈도 기준으로 투영하여 $\hat{\alpha}$ 를 찾으면, 역행렬 계산 없이 $g(\hat{\alpha})$ 가 바로 얻어집니다.

<figure markdown>
![21장: 경험적 베이즈 역합성곱과 g-모델링 전략](images/ch21-deconvolution-g-modeling.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 21.1</b> $f$-모델링과 $g$-모델링의 구조 비교</span>

왼쪽은 관측 공간에서 $f(x)$ 를 먼저 추정하는 $f$-모델링과 사전분포 공간에서 $g_\alpha(\theta)$ 를 직접 모형화하는 $g$-모델링의 차이를 정리합니다. 오른쪽은 잠재 공간의 지수족 모형 $g(\alpha)$ 가 합성곱 행렬 $P$ 를 거쳐 관측 분포 $f(\alpha)$ 로 사상된 뒤 벌점 최대우도추정으로 적합되는 과정을 보여줍니다.
</figcaption>
</figure>

## 21.3 가능도, 정규화, 그리고 정확도

$g(\alpha)$ 는 지수족이지만 $f(\alpha) = P g(\alpha)$ 는 지수족이 아닙니다.
그 결과 다항 로그 가능도 $\ell_y(\alpha) = \sum_{k=1}^n y_k \log f_k(\alpha)$ 가 $\alpha$ 의 일부 성분이 무한대로 가는 모서리(corner)에서 국소 최댓값을 가질 위험이 있습니다.
이를 방지하고 분산을 줄이기 위해 $L_2$ 벌점을 더한 **벌점 로그 가능도**를 최대화합니다.

$$
m(\alpha) = \ell_y(\alpha) - s(\alpha), \qquad s(\alpha) = c_0 \|\alpha\|_2 \quad (c_0 = 1)
$$

스코어 함수 $\dot{\ell}_y(\alpha) = Q^\top W_+(\alpha)$ 와 피셔 정보 행렬 $I(\hat{\alpha})$ 를 이용하면, **보조정리 21.3** 과 **정리 21.4** 에서 벌점 MLE $\hat{g} = g(\hat{\alpha})$ 의 편향과 공분산 행렬을 델타 방법으로 계산할 수 있습니다.

$$
\operatorname{Bias}(\hat{\alpha}) = (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1} \dot{s}(\hat{\alpha}), \qquad \operatorname{Var}(\hat{\alpha}) = (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1} I(\hat{\alpha}) (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1}
$$

$$
\operatorname{Bias}(\hat{g}) = D(\hat{\alpha}) Q\, \operatorname{Bias}(\hat{\alpha}), \qquad \operatorname{Var}(\hat{g}) = D(\hat{\alpha}) Q\, \operatorname{Var}(\hat{\alpha}) Q^\top D(\hat{\alpha})
$$

여기서 $D(\hat{\alpha}) = \operatorname{diag}(g(\hat{\alpha})) - g(\hat{\alpha}) g(\hat{\alpha})^\top$ 입니다.
수술 림프절(nodes) 데이터에서는 이 델타 방법의 표준오차와 편향이 $B = 1000$ 모수 부트스트랩 결과와 잘 일치했습니다.
반면 21.1절의 인공 혼합 분포($N = 1000$, 자유도 $5$ 인 자연 스플라인 기저)에서는 모수족이 실제 혼합 분포를 정확히 포함하지 않아 **정의적 편향(definitional bias)** 이 발생했고, 델타 방법 표준오차가 부트스트랩보다 약 $25\%$ 작게 나왔습니다.

## 21.4 두 가지 예시

### 인공 마이크로어레이 시뮬레이션

20장의 시뮬레이션($N = 10,000$, $90\%$ 는 $\mu_i = 0$, $10\%$ 는 $\mu_i \sim N(-3, 1)$)에 $g$-모델링을 적용했습니다.
$\mu = 0$ 의 델타 함수와 $\mu \neq 0$ 에 대한 5차 다항식 기저를 결합한 스파이크-앤-슬랩(spike-and-slab) 구조 행렬 $Q$ 를 썼을 때, 벌점 MLE는 영점 확률을 다음과 같이 추정했습니다.

$$
\hat{g}(0) = 0.891 \pm 0.006
$$

$0$ 이 아닌 부분의 추정 밀도 $\hat{g}(\mu)$ 자체는 실제 $N(-3, 1)$ 의 거친 근사에 그쳤지만, 이를 바탕으로 구한 조건부 95% 신용구간 $[q_{(.025)}(z), q_{(.975)}(z)]$ 은 참 베이즈 신용구간 $(\frac{z - 3}{2} \pm \frac{1.96}{\sqrt{2}})$ 과 매우 가깝게 일치했습니다.
역합성곱의 둔감성($g$ 의 큰 차이가 $f$ 의 작은 차이로만 나타남)이 역으로 응용 목적에서는 유리하게 작용한 사례입니다.

### 전립선암 유전자 데이터

$n = 102$ 명(환자 52명, 대조군 50명)의 $N = 6033$ 개 유전자 데이터($z_i \sim N(\mu_i, \sigma_0^2)$)에 $f$-모델링과 $g$-모델링을 나란히 적용했습니다.

- **`locfdr` ($f$-모델링):** 경험적 귀무분포 $N(0.00, 1.06^2)$ 와 귀무 확률 $\hat{\pi}_0 = 0.984$ 를 추정했으며, $\text{fdr} < 0.20$ 인 유전자는 $22$ 개였습니다.
- **$g$-모델링 ($\sigma_0 = 1.06$ 고정):** 영점 원자 확률 $\hat{g}(0) = 0.946 \pm 0.011$ 을 얻었고, 큰 효과 크기 비율은 $\widehat{\Pr}\{|\mu_i| \ge 2\} = 0.020 \pm 0.0014$ (약 $121$ 개 유전자)로 추정했습니다.

$g$-모델링은 작은 비귀무 효과들 때문에 $\hat{g}(0)$ 을 더 낮게 잡았지만, 꼬리 영역에서의 경험적 베이즈 위발견율 $\widehat{\Pr}\{\mu = 0 \mid z\}$ 는 두 방법이 거의 일치했습니다.

## 21.5 일반화 선형 혼합 모형(GLMM)

각 관측치 $X_i$ 에 $d$-차원 공변량 벡터 $c_i$ 가 함께 주어진다면, 1-모수 지수족 GLM의 자연 모수 $\eta_i$ 를 임의효과 $\Theta_i$ 와 결정적 선형 결합의 합으로 놓을 수 있습니다.

$$
\eta_i = \Theta_i + c_i^\top \beta, \qquad \Theta_i \sim g(\alpha) = \exp\{Q\alpha - \phi(\alpha)\}
$$

$\beta = 0$ 이면 $g$-모델이고, 모든 $\Theta_i = 0$ 이면 표준 GLM이 됩니다.
수술 림프절 데이터($X_i \sim \text{Bi}(n_i, \pi_i)$, $\eta_i = \operatorname{logit}(\Theta_i) + c_i^\top \beta$)에 네 공변량(`age`, `sex`, `smoke`, `prog`)을 넣고 적합한 결과는 다음과 같습니다.

| 공변량 | `age` | `sex` | `smoke` | `prog` |
| --- | --- | --- | --- | --- |
| MLE $\hat{\beta}_k$ | $.078$ | $.192$ | $.089$ | $-.698$ |
| 부트스트랩 표준오차 | $.066$ | $.070$ | $.063$ | $.077$ |
| $z$-값 | $1.18$ | $2.74$ | $1.41$ | $-9.07$ |

성별(`sex`)과 수술 후 예후 점수(`prog`)가 유의하며, 특히 `prog` 가 가장 좋을 때 양성 림프절 확률 $\pi_i$ 는 $0$ 근처에 몰리는 반면 가장 나쁠 때는 $[0, 1]$ 에 고르게 퍼집니다.
이는 관측되지 않은 개체별 취약성(frailty) $\Theta_i$ 와 공변량 효과가 동시에 작용함을 보여줍니다.

## 21.6 역합성곱과 $f$-모델링

로빈스 공식, `locfdr`, 트위디 공식 같은 전통적인 $f$-모델링은 원하는 답을 주변 밀도 $f(x)$ 만으로 구하므로 역합성곱이 필요하지 않습니다.
그러나 $f$-모델링에서 사전분포 $g(\theta)$ 를 복원하려면 **푸리에 방법(Fourier method)** 같은 별도의 역변환이 필요합니다.

정규 잡음 $X_i = \Theta_i + Z_i$ ($Z_i \sim N(0, 1)$)에서 푸리에 변환 사이에는 $\phi_f(t) = \phi_g(t) e^{-t^2/2}$ 관계가 성립합니다.
푸리에 역합성곱은 경험 밀도 $\bar{f}(x)$ 를 $\text{sinc}$ 커널 $\text{sinc}(x/\delta) = \frac{\sin(x/\delta)}{x/\delta}$ 로 평활화한 뒤, 푸리에 변환에 $e^{t^2/2}$ 를 곱해 역변환합니다.
이는 커널 추정량 $\hat{g}(\theta) = \frac{1}{N} \sum_{i=1}^N k_\delta(X_i - \theta)$ 꼴로 정리됩니다.

$$
k_\delta(x) = \frac{1}{\pi} \int_0^{1/\delta} e^{t^2/2} \cos(tx)\, dt
$$

그러나 $N = 1000$ 인공 예시($\delta = 1/3$, $g$-모델링과 비슷한 편향 수준)에서 비모수 푸리에 $f$-모델링의 표준편차는 모수 $g$-모델링보다 평균 **20배 이상** 컸습니다.
푸아송 회귀($\text{ns}(\text{df}=5)$)로 $\hat{f}(x)$ 를 먼저 모수적으로 추정한 뒤 푸리에 역변환을 적용해도 표준편차가 크게 줄어들 뿐, 여전히 $g$-모델링의 정확도에는 미치지 못했습니다.

한편, $g$-모델링으로 조건부 기댓값 $E_x = E\{\Theta \mid X = x\}$ 를 추정할 때 분산은 $\operatorname{var}(\hat{E}_x) \approx c_x / N = i_x^{-1} / N$ 으로 줄어듭니다.
여기서 $i_x$ 는 다른 관측치 $1$ 개가 $E_x$ 추정에 제공하는 **경험적 베이즈 정보량**입니다.
인공 예시($N = 1000$)에서 $x = 2.5$ 일 때 $i_{2.5} = 0.10$ 으로, 직접 관측의 피셔 정보량 $I = 1$ 에 비하면 작지만 대규모 표본이 모이면 정밀한 간접 추정이 가능함을 뜻합니다.

## 이 장의 요약

| 전략 / 개념 | 핵심 구조 | 특징과 비교 |
| --- | --- | --- |
| 베이즈 역합성곱 | $f = g * p$ 에서 표본 $X_1, \dots, X_N$ 으로 $g$ 복원 | 불량 조건 역문제이므로 $f$ 의 작은 오차가 $g$ 에서 증폭됨 |
| $g$-모델링 | $g(\alpha) = \exp(Q\alpha - \phi(\alpha))$, $f(\alpha) = P g(\alpha)$ | 저차원 모수족과 $L_2$ 벌점 MLE로 안정적 추정 가능. 정의적 편향 가능성은 존재 |
| $f$-모델링과 푸리에 방법 | $f(x)$ 직접 추정 후 $\text{sinc}$ 평활화 및 $e^{t^2/2}$ 역변환 | 로빈스·`locfdr`·트위디에는 적합하나, $g(\theta)$ 복원 시 표준편차가 $g$-모델링보다 20배 이상 큼 |
| GLMM 확장 | $\eta_i = \Theta_i + c_i^\top \beta$ | 공변량 효과와 잠재 취약성(사전분포)을 동시에 모형화함 |
