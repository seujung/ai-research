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

??? note "수식 배경과 전개: 주변 밀도 적분식과 역합성곱이 불량 조건(ill-posed) 문제인 이유"

    - **기호와 배경**: $\Theta_i \stackrel{\text{iid}}{\sim} g(\theta)$ 는 잠재 모수 $\Theta_1, \dots, \Theta_N$ 이 서로 독립이면서 모두 같은 미지의 분포 $g$ 에서 뽑혔다(independent and identically distributed)는 뜻입니다. $X_i \mid \Theta_i \stackrel{\text{ind}}{\sim} p_i(X_i \mid \Theta_i)$ 는 $\Theta_i$ 가 정해지면 $X_i$ 들이 서로 독립적으로 생성된다는 뜻입니다. $\int_{\mathcal{T}} \dots d\theta_i$ 는 $\theta_i$ 가 가질 수 있는 모든 구간 $\mathcal{T}$ 에 걸쳐 확률을 연속적으로 더하는 적분 기호이고, $g * N(0, \sigma^2)$ 의 $*$ 는 두 함수의 합성곱(convolution) 연산자입니다. 관측값 $X_i$ 만 보고 원래 분포 $g(\theta)$ 를 복원하기가 왜 극도로 민감한지 이해하기 위해 수식을 풉니다.

    - **단계별 전개**:

    1. **전체 확률의 법칙으로 주변 밀도 $f_i(X_i)$ 유도**: $\Theta_i$ 와 $X_i$ 가 함께 일어날 결합 밀도는 조건부 확률의 정의에 따라 $p_i(X_i \mid \theta_i) g(\theta_i)$ 입니다. 우리 눈에는 $\Theta_i$ 가 보이지 않으므로, 가능한 모든 $\theta_i$ 경우에 대해 이 결합 밀도를 적분으로 합산하면 오직 $X_i$ 만의 분포인 주변 밀도를 얻습니다.

    $$
    f_i(X_i) = \int_{\mathcal{T}} p_i(X_i \mid \theta_i) g(\theta_i)\, d\theta_i
    $$

    2. **정규 잡음과 합성곱**: $X_i = \Theta_i + Z_i$ ($Z_i \sim N(0, \sigma^2)$) 이면 $p_i(x \mid \theta) = \varphi_\sigma(x - \theta)$ 이므로, $f(x) = \int_{-\infty}^{\infty} g(\theta) \varphi_\sigma(x - \theta)\, d\theta = (g * \varphi_\sigma)(x)$ 로 정확히 두 밀도의 합성곱이 됩니다.

    3. **푸리에(주파수) 관점에서 본 불량 조건성**: 함수 $g(\theta)$ 를 진동수 $t$ 의 파동 성분들로 분해한 푸리에 변환을 $\phi_g(t)$ 라고 하면, 정규 밀도 $\varphi_\sigma$ 의 푸리에 변환은 $e^{-\sigma^2 t^2 / 2}$ 입니다. 합성곱 정리에 의해 $f$ 의 주파수 성분은 두 변환의 곱이 됩니다.

    $$
    \phi_f(t) = \phi_g(t) \cdot e^{-\sigma^2 t^2 / 2} \implies \phi_g(t) = \phi_f(t) \cdot e^{+\sigma^2 t^2 / 2}
    $$

    $t$ 가 커질수록(즉 $g(\theta)$ 에 뾰족한 봉우리나 급격한 단절이 있을수록) $e^{-\sigma^2 t^2 / 2}$ 가 $0$ 으로 급락해 $f(x)$ 에서는 흔적이 거의 지워집니다. 반대로 $f$ 를 추정할 때 섞인 작은 표본 오차 $\delta\phi_f(t)$ 를 거꾸로 되돌리려면 $e^{+\sigma^2 t^2 / 2}$ 을 곱해야 하므로, 높은 진동수 $t$ 에서 오차가 기하급수적으로 폭발합니다. **직관**: 뾰족한 조각상에 두꺼운 블러(흐림) 필터를 씌우면 미세한 굴곡이 뭉개져 없어지는데, 흐릿한 사진만 보고 원래 조각상의 날카로운 모서리를 되살리려 하면 노이즈까지 덩달아 거대하게 증폭됩니다.

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [확률론](../probability/index.md), [푸리에 해석과 회전 기하](../fourier-analysis/index.md)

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

??? note "수식 배경과 전개: 이산 지수족 모형 $g(\alpha)$ 와 행렬 곱셈 $f(\alpha) = P g(\alpha)$ 의 의미"

    - **기호와 배경**: $\alpha \in \mathbb{R}^p$ 는 저차원(예: $p = 5$) 모수 벡터이고, $Q$ 는 $m$ 개 격자점 $\theta_{(1)}, \dots, \theta_{(m)}$ 마다 $p$ 개 기저함수(다항식이나 스플라인) 값을 채운 $m \times p$ 행렬이며, $Q_j^\top$ 는 $Q$ 의 $j$ 번째 행입니다. $\phi(\alpha)$ 는 확률의 합이 $1$ 이 되도록 맞추는 로그 정규화 상수입니다. $P = (p_{kj})$ 는 잠재 상태 $\theta_{(j)}$ 에서 관측 구간 $x_{(k)}$ 가 나올 전이 확률을 담은 $n \times m$ 행렬입니다. 무한차원 함수 $g(\theta)$ 를 안정적으로 추정하기 위해 유한 차원 $\alpha$ 로 압축하고 순방향 행렬 곱셈으로 관측 분포와 연결합니다.

    - **단계별 전개**:

    1. **정규화 상수 $\phi(\alpha) = \log \sum_{j=1}^m e^{Q_j^\top \alpha}$ 유도**: 지수함수 $e^{Q_j^\top \alpha}$ 는 항상 양수이므로 확률 조건을 만족하려면 $m$ 개 격자점에서의 확률 $g_j(\alpha) = \exp\{Q_j^\top \alpha - \phi(\alpha)\}$ 의 합이 $1$ 이어야 합니다.

    $$
    \sum_{j=1}^m g_j(\alpha) = \sum_{j=1}^m e^{Q_j^\top \alpha - \phi(\alpha)} = e^{-\phi(\alpha)} \sum_{j=1}^m e^{Q_j^\top \alpha} = 1
    $$

    따라서 $e^{\phi(\alpha)} = \sum_{j=1}^m e^{Q_j^\top \alpha}$ 이고, 양변에 자연로그 $\log$ 를 취하면 $\phi(\alpha) = \log \sum_{j=1}^m e^{Q_j^\top \alpha}$ 가 됩니다. (다중 분류의 소프트맥스 함수와 같은 구조입니다.)

    2. **적분에서 행렬 곱셈 $f(\alpha) = P g(\alpha)$ 로 변환**: 21.1절의 주변 밀도 적분 $f(x_{(k)}) = \int p(x_{(k)} \mid \theta) g(\theta)\, d\theta$ 를 이산 격자 $\theta_{(1)}, \dots, \theta_{(m)}$ 위의 합으로 바꾸면 다음과 같습니다.

    $$
    f_k(\alpha) = \sum_{j=1}^m \Pr\{X_i = x_{(k)} \mid \Theta_i = \theta_{(j)}\} \, g_j(\alpha) = \sum_{j=1}^m p_{kj} g_j(\alpha) = (P g(\alpha))_k
    $$

    즉 $m$ 개 원소를 가진 확률 벡터 $g(\alpha)$ 왼쪽에 $n \times m$ 행렬 $P$ 를 한 번 곱하면 $n$ 개 구간의 관측 확률 벡터 $f(\alpha)$ 가 나옵니다.

    3. **왜 역행렬 $P^{-1}(y/N)$ 대신 순방향 투영을 쓰는가**: 만약 관측 비율 $y/N$ 에 직접 역행렬 $P^{-1}$ 을 곱해 $g$ 를 복원하려 하면, $P$ 가 평활화 행렬이라 아주 작은 특잇값들을 뒤집는 과정에서 음수 확률이나 심한 지그재그 진동이 터집니다. 대신 $p \approx 5$ 차원 $\alpha$ 를 움직여 $f(\alpha) = P g(\alpha)$ 를 생성하고 다항 로그 가능도(이탈도 거리)를 맞추면, $g(\alpha)$ 는 항상 양수이고 합이 $1$ 인 매끄러운 확률분포로 자동 보장됩니다. **직관**: 흐릿한 결과물에서 역연산으로 억지 복원하는 대신, 깔끔한 저차원 설계도 $\alpha$ 로 먼저 $g(\alpha)$ 를 만든 뒤 행렬 $P$ 로 흐리게 변환했을 때 실제 데이터 $y/N$ 와 가장 잘 겹치는 설계도를 찾는 전략입니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [선형대수](../linear-algebra/index.md), [정보 이론](../information-theory/index.md)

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
\operatorname{Bias}(\hat{\alpha}) = -(I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1} \dot{s}(\hat{\alpha}), \qquad \operatorname{Var}(\hat{\alpha}) = (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1} I(\hat{\alpha}) (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1}
$$

$$
\operatorname{Bias}(\hat{g}) = D(\hat{\alpha}) Q\, \operatorname{Bias}(\hat{\alpha}), \qquad \operatorname{Var}(\hat{g}) = D(\hat{\alpha}) Q\, \operatorname{Var}(\hat{\alpha}) Q^\top D(\hat{\alpha})
$$

??? note "수식 배경과 전개: 벌점 MLE 의 편향과 공분산 행렬(보조정리 21.3·정리 21.4) 유도"

    - **기호와 배경**: $\ell_y(\alpha) = \sum_{k=1}^n y_k \log f_k(\alpha)$ 는 관측 빈도 $y$ 에 대한 로그 가능도이고, $s(\alpha) = c_0 \|\alpha\|_2$ 는 과적합을 막기 위해 빼 주는 $L_2$ 벌점입니다. 변수 위의 점 하나($\dot{\ell}_y, \dot{s}$)는 1차 미분(기울기 벡터 $\nabla_\alpha$), 점 두 개($\ddot{s}$)는 2차 미분(헤시안 행렬)을 뜻하며, $I(\alpha) = -\mathbb{E}[\ddot{\ell}_y(\alpha)]$ 는 로그 가능도의 곡률(피셔 정보 행렬)입니다. $\operatorname{diag}(g)$ 는 벡터 $g$ 를 대각선에 배치한 대각행렬입니다. 벌점을 주면 분산은 줄어들지만 약간의 편향이 생기는데, 이 둘의 크기를 부트스트랩 없이 해석적으로 계산하기 위해 유도합니다.

    - **단계별 전개**:

    1. **최적성 조건의 1차 테일러 전개**: 벌점 로그 가능도 $m(\alpha) = \ell_y(\alpha) - s(\alpha)$ 를 최대화하는 점 $\hat{\alpha}$ 에서는 기울기가 $0$ 이어야 하므로 $\dot{\ell}_y(\hat{\alpha}) - \dot{s}(\hat{\alpha}) = 0$ 입니다. 참(또는 비벌점 모집단) 모수 $\alpha_0$ 주위에서 $\dot{\ell}_y$ 와 $\dot{s}$ 을 1차 테일러 전개하고 $\ddot{\ell}_y(\alpha_0) \approx -I(\alpha_0)$ 로 근사합니다.

    $$
    \left[\dot{\ell}_y(\alpha_0) - I(\alpha_0)(\hat{\alpha} - \alpha_0)\right] - \left[\dot{s}(\alpha_0) + \ddot{s}(\alpha_0)(\hat{\alpha} - \alpha_0)\right] \approx 0
    $$

    이를 $(\hat{\alpha} - \alpha_0)$ 에 대해 정리하면 다음과 같습니다.

    $$
    \hat{\alpha} - \alpha_0 \approx (I + \ddot{s})^{-1} \left(\dot{\ell}_y(\alpha_0) - \dot{s}(\alpha_0)\right)
    $$

    2. **$\hat{\alpha}$ 의 편향과 분산(보조정리 21.3)**: 참값 $\alpha_0$ 에서 스코어 함수의 기댓값은 $\mathbb{E}[\dot{\ell}_y(\alpha_0)] = 0$ 이고 공분산은 $\operatorname{Var}(\dot{\ell}_y(\alpha_0)) = I(\alpha_0)$ 입니다. 위 근사식에 기댓값과 분산을 각각 취하고, 미지의 $\alpha_0$ 자리에 $\hat{\alpha}$ 를 대입하면 다음을 얻습니다($\mathbb{E}[\dot{\ell}_y] = 0$ 이므로 편향에는 $-\dot{s}$ 항만 남아 음의 부호가 붙습니다).

    $$
    \operatorname{Bias}(\hat{\alpha}) \approx -(I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1} \dot{s}(\hat{\alpha}), \qquad \operatorname{Var}(\hat{\alpha}) \approx (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1} I(\hat{\alpha}) (I(\hat{\alpha}) + \ddot{s}(\hat{\alpha}))^{-1}
    $$

    3. **$\hat{\alpha}$ 에서 $\hat{g} = g(\hat{\alpha})$ 로의 델타 방법 전파(정리 21.4)**: $\eta = Q\alpha$ 라 두면 $g_j = e^{\eta_j} / \sum_r e^{\eta_r}$ 입니다. $g_j$ 를 $\eta_k$ 로 미분하면 $j=k$ 일 때 $g_j(1 - g_j)$, $j \neq k$ 일 때 $-g_j g_k$ 가 되므로 행렬로 쓰면 야코비안은 $\frac{\partial g}{\partial \eta} = \operatorname{diag}(g) - g g^\top = D(\alpha)$ 입니다. 연쇄 법칙에 의해 $\frac{\partial g}{\partial \alpha} = \frac{\partial g}{\partial \eta}\frac{\partial \eta}{\partial \alpha} = D(\alpha) Q$ 가 되며, 선형 근사 $\hat{g} - g(\alpha_0) \approx D(\hat{\alpha}) Q (\hat{\alpha} - \alpha_0)$ 에 기댓값과 공분산 법칙($\operatorname{Var}(A X) = A \operatorname{Var}(X) A^\top$)을 적용하면 정리 21.4가 완성됩니다. **직관**: 벌점 곡률 $\ddot{s}$ 가 피셔 정보 $I$ 에 더해져 역행렬 $(I + \ddot{s})^{-1}$ 이 작아지므로 추정량의 분산은 안전하게 줄어드는 대신, 기울기 $\dot{s}$ 에 비례하는 만큼 추정치가 $0$ 쪽으로 당겨지는 편향이 생깁니다.

    - **관련 기초 문서**: [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [다변수 미적분과 행렬 미분](../matrix-calculus/index.md), [7. 제임스–스타인 추정과 리지 회귀](07-james-stein-ridge.md)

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

??? note "수식 배경과 전개: 푸리에 역합성곱 커널 $k_\delta(x)$ 의 유도와 분산 폭발 이유"

    - **기호와 배경**: $\phi_f(t) = \mathbb{E}[e^{itX}] = \int_{-\infty}^{\infty} e^{itx} f(x)\, dx$ 는 확률밀도 $f(x)$ 의 특성함수(푸리에 변환)로, 여기서 $i = \sqrt{-1}$ 은 허수 단위이고 $t$ 는 주파수입니다. $\text{sinc}(u) = \frac{\sin u}{u}$ 는 가운데가 솟아 있고 양옆으로 진동하며 감쇠하는 함수입니다. $\delta > 0$ 는 평활화 폭(대역폭)으로, $1/\delta$ 가 커질수록 더 높은 고주파 성분까지 살리겠다는 뜻입니다. 표본 $X_1, \dots, X_N$ 만으로 $f$-모델링 방식의 비모수 역합성곱을 수행할 때 왜 분산이 크게 터지는지 수식으로 확인합니다.

    - **단계별 전개**:

    1. **표본 특성함수와 주파수 차단 필터**: 경험 분포에서 바로 구한 표본 특성함수는 $\hat{\phi}_f(t) = \frac{1}{N}\sum_{j=1}^N e^{it X_j}$ 입니다. 21.1절에서 본 $\phi_g(t) = e^{t^2/2} \phi_f(t)$ 에 그대로 $\hat{\phi}_f(t)$ 를 넣으면 $|t| \to \infty$ 일 때 $e^{t^2/2}$ 가 무한히 커져 적분이 발산합니다. 이를 막기 위해 $\text{sinc}(x/\delta)$ 커널로 $\bar{f}$ 를 평활화하면, 푸리에 영역에서는 고주파를 잘라내는 직사각형 창 $\mathbf{1}\{|t| \le 1/\delta\}$ 를 곱한 것과 정확히 같습니다.

    2. **푸리에 역변환으로 커널 $k_\delta(x)$ 유도**: 차단된 주파수 영역 $[-1/\delta, 1/\delta]$ 위에서 역변환 공식을 적고 합과 적분의 순서를 바꿉니다.

    $$
    \hat{g}(\theta) = \frac{1}{2\pi} \int_{-1/\delta}^{1/\delta} e^{-it\theta} e^{t^2/2} \left(\frac{1}{N} \sum_{j=1}^N e^{it X_j}\right) dt = \frac{1}{N} \sum_{j=1}^N \left[ \frac{1}{2\pi} \int_{-1/\delta}^{1/\delta} e^{t^2/2} e^{it(X_j - \theta)}\, dt \right]
    $$

    오일러 공식 $e^{itx} = \cos(tx) + i\sin(tx)$ 를 대입하면, 허수부 $e^{t^2/2}\sin(tx)$ 는 원점 대칭 기함수이므로 $[-1/\delta, 1/\delta]$ 대칭 구간에서 적분이 $0$ 으로 사라집니다. 실수부 $e^{t^2/2}\cos(tx)$ 는 좌우 대칭 우함수이므로 $[0, 1/\delta]$ 적분의 $2$ 배가 되어 $\frac{2}{2\pi} = \frac{1}{\pi}$ 만 남습니다.

    $$
    k_\delta(x) = \frac{1}{\pi} \int_0^{1/\delta} e^{t^2/2} \cos(tx)\, dt, \qquad \hat{g}(\theta) = \frac{1}{N} \sum_{j=1}^N k_\delta(X_j - \theta)
    $$

    3. **왜 분산이 $g$-모델링보다 20배 이상 큰가**: $\delta = 1/3$ 이면 적분 상한이 $1/\delta = 3$ 이 되어 끝단에서 가중치 $e^{t^2/2}$ 가 $e^{3^2/2} = e^{4.5} \approx 90$ 배까지 치솟습니다. 커널 $k_\delta(x)$ 의 진폭 자체가 매우 크고 양·음으로 심하게 진동하므로, $N$ 개 데이터에 $k_\delta(X_j - \theta)$ 를 대입해 평균 내면 분산이 $\frac{1}{N}\operatorname{Var}(k_\delta(X-\theta))$ 로 크게 증폭됩니다. **직관**: 잡음을 억누르려 $\delta$ 를 키우면 $g(\theta)$ 가 지나치게 뭉개져 편향이 커지고, 선명하게 보려 $\delta$ 를 조금만 줄여도 $e^{t^2/2}$ 증폭기 때문에 추정 곡선이 요동치게 됩니다.

    - **관련 기초 문서**: [푸리에 해석과 회전 기하](../fourier-analysis/index.md), [확률론](../probability/index.md), [실해석학 기초](../real-analysis/index.md)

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
