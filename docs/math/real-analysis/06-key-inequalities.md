---
title: 6. AI와 강화 학습의 핵심 부등식
tags:
  - math
  - real-analysis
---

# 6. AI와 강화 학습의 핵심 부등식

고차원 신경망과 확률적 환경에서 작동하는 머신러닝·강화 학습에서는 오차나 기대 보상이 정확히 $0$ 과 같아지는 **등식**을 얻기 어렵습니다. 대신 "손실이 특정 값을 넘지 않는다", "표본 평균이 참 기댓값에서 $\varepsilon$ 이상 벗어날 확률은 지수적으로 작다"처럼 **상계(upper bound)와 하계(lower bound)를 보장하는 부등식**이 알고리즘의 수렴과 안전성을 지탱합니다. 이 장에서는 해석학의 기둥인 **삼각 부등식**과 **코시-슈바르츠 부등식**, 볼록성과 정보이론·변분 추론을 잇는 **젠센 부등식**, 그리고 유한 표본의 불확실성을 정량화해 강화 학습 탐험과 일반화 이론의 뼈대가 되는 **마르코프·체비쇼프·호프딩 부등식**을 증명과 함께 정리합니다.

!!! info "원문과 자료"
    - 교재: Jiří Lebl, *Basic Analysis: Introduction to Real Analysis* ([공식 무료 PDF](https://www.jirka.org/analysis/)), Vol. I Chapter 1–2 (실수의 절댓값과 부등식), Vol. II Chapter 1–2 (노름·내적 공간과 코시-슈바르츠 부등식)
    - 핵심 연결: [1장](01-real-numbers-sup-inf.md)의 절댓값과 상한·하한, [4장](04-norms-metric-spaces.md)의 노름과 내적 공간, [5장](05-contraction-banach.md)의 오차 상계 분석, [확률론 개요](../probability/index.md)의 기댓값과 분산

---

## 1. 삼각 부등식과 역삼각 부등식

### 노름 공간에서의 삼각 부등식

[4장](04-norms-metric-spaces.md)에서 살펴본 것처럼, 실수($|x|$), 유클리드 벡터($\|\mathbf{x}\|_2$), 일반 노름 공간($\|\mathbf{x}\|$)이 거리 구조를 갖추기 위한 가장 핵심적인 공리는 **삼각 부등식(triangle inequality)** 입니다.

$$
\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\| \qquad (\forall \mathbf{x}, \mathbf{y} \in V)
$$

기하학적으로는 삼각형의 두 변 길이의 합이 나머지 한 변의 길이보다 항상 크거나 같다는 뜻입니다. 수학적 귀납법을 적용하면 유한 개 벡터의 합으로도 즉시 확장됩니다.

$$
\left\|\sum_{i=1}^{n} \mathbf{x}_i\right\| \le \sum_{i=1}^{n} \|\mathbf{x}_i\|
$$

### 역삼각 부등식과 오차 분해

삼각 부등식을 한 번 뒤집어 쓰면, 두 벡터의 **노름 차이**를 두 벡터의 **차이 노름**으로 감쌀 수 있는 **역삼각 부등식(reverse triangle inequality)** 을 얻습니다.

$$
\big|\|\mathbf{x}\| - \|\mathbf{y}\|\big| \le \|\mathbf{x} - \mathbf{y}\| \qquad (\forall \mathbf{x}, \mathbf{y} \in V)
$$

거리 공간 $(X, d)$ 에서도 임의의 점 $x, y, z \in X$ 에 대해 $|d(x, z) - d(y, z)| \le d(x, y)$ 가 성립합니다. 이 단순한 두 부등식은 AI 이론에서 **오차를 원인별로 쪼개는(error decomposition)** 거의 모든 증명의 출발점입니다. 예를 들어 학습된 모델 $f_{\hat{\theta}}$ 와 목표 함수 $f^*$ 사이의 오차는 중간에 최적 가설 $f_{\theta^*}$ 를 끼워 넣어 다음과 같이 **근사 오차(approximation error)** 와 **추정 오차(estimation error)** 로 분리합니다.

$$
\|f_{\hat{\theta}} - f^*\| \le \underbrace{\|f_{\hat{\theta}} - f_{\theta^*}\|}_{\text{추정·최적화 오차}} + \underbrace{\|f_{\theta^*} - f^*\|}_{\text{표현력·근사 오차}}
$$

??? note "수식 배경과 전개: 삼각 부등식에서 역삼각 부등식 유도하기"
    노름 공간 $V$ 의 임의의 두 원소 $\mathbf{x}, \mathbf{y} \in V$ 를 생각합시다. 여기서 $\|\cdot\|$ 는 양의 동차성($\|-\mathbf{z}\| = \|\mathbf{z}\|$)과 삼각 부등식을 만족하는 노름입니다.

    1. **첫 번째 방향 상계 구하기**: $\mathbf{x}$ 를 $(\mathbf{x} - \mathbf{y}) + \mathbf{y}$ 로 분해한 뒤 삼각 부등식을 적용합니다.

    $$
    \|\mathbf{x}\| = \|(\mathbf{x} - \mathbf{y}) + \mathbf{y}\| \le \|\mathbf{x} - \mathbf{y}\| + \|\mathbf{y}\|
    $$

    양변에서 $\|\mathbf{y}\|$ 를 빼면 다음을 얻습니다.

    $$
    \|\mathbf{x}\| - \|\mathbf{y}\| \le \|\mathbf{x} - \mathbf{y}\|
    $$

    2. **반대 방향 상계 구하기**: 이번에는 $\mathbf{y}$ 를 $(\mathbf{y} - \mathbf{x}) + \mathbf{x}$ 로 분해하고 $\| \mathbf{y} - \mathbf{x} \| = \| -(\mathbf{x} - \mathbf{y}) \| = \| \mathbf{x} - \mathbf{y} \|$ 를 이용합니다.

    $$
    \|\mathbf{y}\| = \|(\mathbf{y} - \mathbf{x}) + \mathbf{x}\| \le \|\mathbf{y} - \mathbf{x}\| + \|\mathbf{x}\| = \|\mathbf{x} - \mathbf{y}\| + \|\mathbf{x}\|
    $$

    양변에서 $\|\mathbf{x}\|$ 를 빼고 부호를 정리하면 다음을 얻습니다.

    $$
    -(\|\mathbf{x}\| - \|\mathbf{y}\|) = \|\mathbf{y}\| - \|\mathbf{x}\| \le \|\mathbf{x} - \mathbf{y}\|
    $$

    3. **절댓값으로 결합**: 실수 $a = \|\mathbf{x}\| - \|\mathbf{y}\|$ 에 대해 $a \le b$ 이고 $-a \le b$ 이면 $|a| \le b$ 이므로 역삼각 부등식이 완성됩니다.

    $$
    \big|\|\mathbf{x}\| - \|\mathbf{y}\|\big| \le \|\mathbf{x} - \mathbf{y}\|
    $$

    - 또한 연속함수에 관한 중요한 따름정리를 얻습니다: $\mathbf{x}_n \to \mathbf{x}$ 이면 $|\|\mathbf{x}_n\| - \|\mathbf{x}\|| \le \|\mathbf{x}_n - \mathbf{x}\| \to 0$ 이므로, **노름 함수 $\mathbf{x} \mapsto \|\mathbf{x}\|$ 자체가 연속함수**([3장](03-continuity-lipschitz.md)의 $1$-립시츠 연속)입니다.

---

## 2. 코시-슈바르츠 부등식 (Cauchy-Schwarz Inequality)

### 내적 공간의 기본 부등식

내적 $\langle \cdot, \cdot \rangle$ 이 정의된 실수 벡터 공간(유클리드 공간 $\mathbb{R}^n$, 함수 공간 $L^2$, 확률변수 공간 등)에서, 두 원소의 내적 크기는 각 원소의 노름($\|\mathbf{u}\| = \sqrt{\langle \mathbf{u}, \mathbf{u} \rangle}$)의 곱을 넘을 수 없습니다.

$$
|\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\| \, \|\mathbf{v}\|
$$

등호는 $\mathbf{u}$ 와 $\mathbf{v}$ 가 **선형 종속(linearly dependent)** 일 때, 즉 한쪽이 영벡터이거나 $\mathbf{u} = c\mathbf{v}$ 를 만족하는 스칼라 $c \in \mathbb{R}$ 이 존재할 때만 성립합니다.

코시-슈바르츠 부등식은 등장하는 무대에 따라 세 가지 얼굴을 가집니다.

| 공간 | 내적과 노름 | 코시-슈바르츠 부등식 형태 |
| :--- | :--- | :--- |
| **유클리드 공간 $\mathbb{R}^n$** | $\langle \mathbf{u}, \mathbf{v} \rangle = \sum_{i=1}^n u_i v_i$ | $\left(\sum_{i=1}^n u_i v_i\right)^2 \le \left(\sum_{i=1}^n u_i^2\right)\left(\sum_{i=1}^n v_i^2\right)$ |
| **적분 공간 $L^2([a, b])$** | $\langle f, g \rangle = \int_a^b f(x)g(x)\,dx$ | $\left(\int_a^b f(x)g(x)\,dx\right)^2 \le \left(\int_a^b f(x)^2\,dx\right)\left(\int_a^b g(x)^2\,dx\right)$ |
| **확률변수 공간** | $\langle X, Y \rangle = \mathbb{E}[XY]$ | $|\mathbb{E}[XY]| \le \sqrt{\mathbb{E}[X^2]\,\mathbb{E}[Y^2]}$ |

확률변수 버전을 중심화된 변수 $X - \mathbb{E}[X]$, $Y - \mathbb{E}[Y]$ 에 적용하면 공분산과 표준편차의 관계, 즉 **피어슨 상관계수 $\rho_{XY}$ 가 항상 $[-1, 1]$ 안에 있음**을 즉시 보입니다.

$$
|\operatorname{Cov}(X, Y)| \le \sigma_X \sigma_Y \quad \Longrightarrow \quad -1 \le \rho_{XY} = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y} \le 1
$$

### 기하학적 해석과 호을더 부등식 확장

유클리드 공간에서 두 영 아닌 벡터 $\mathbf{u}, \mathbf{v}$ 의 사잇각 $\theta$ 에 대한 코사인 유사도(cosine similarity)는 다음과 같이 정의됩니다.

$$
\cos \theta = \frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} \in [-1, 1]
$$

이 비율이 항상 $[-1, 1]$ 을 벗어나지 않는 이유가 바로 코시-슈바르츠 부등식입니다. 또한 이 부등식을 일반적인 $L^p$ 노름으로 확장한 것이 **호을더 부등식(Hölder's inequality)** 입니다. $1 \le p, q \le \infty$ 가 $\frac{1}{p} + \frac{1}{q} = 1$ (켤레 지수)을 만족할 때 다음이 성립합니다.

$$
|\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\|_p \, \|\mathbf{v}\|_q
$$

- $p = q = 2$ 일 때가 **코시-슈바르츠 부등식**입니다.
- $p = 1, q = \infty$ 일 때는 $|\sum_i u_i v_i| \le \|\mathbf{u}\|_1 \|\mathbf{v}\|_\infty$ 가 되며, 확률분포($\|\mathbf{u}\|_1 = 1$)와 보상·손실 벡터의 최댓값($\|\mathbf{v}\|_\infty$)을 곱해 기댓값을 상계할 때(예: 강화 학습의 정책 평가와 양자화 오차 분석) 자주 쓰입니다.

??? note "수식 배경과 전개: 이차함수의 판별식을 이용한 코시-슈바르츠 부등식 증명"
    임의의 내적 공간에서 $\mathbf{u}, \mathbf{v}$ 를 고정하고, 실수 매개변수 $t \in \mathbb{R}$ 에 대한 이차함수 $g(t)$ 를 다음과 같이 정의합시다.

    $$
    g(t) = \|\mathbf{u} + t\mathbf{v}\|^2 = \langle \mathbf{u} + t\mathbf{v}, \mathbf{u} + t\mathbf{v} \rangle
    $$

    여기서 노름의 제곱은 항상 음이 아니므로 모든 $t \in \mathbb{R}$ 에 대해 $g(t) \ge 0$ 입니다.

    1. **내적의 쌍선형성과 대칭성으로 전개**: 실수 내적에서는 $\langle \mathbf{u}, \mathbf{v} \rangle = \langle \mathbf{v}, \mathbf{u} \rangle$ 이므로 다음과 같이 정리됩니다.

    $$
    g(t) = \langle \mathbf{u}, \mathbf{u} \rangle + 2t\langle \mathbf{u}, \mathbf{v} \rangle + t^2 \langle \mathbf{v}, \mathbf{v} \rangle = \|\mathbf{v}\|^2 t^2 + 2\langle \mathbf{u}, \mathbf{v} \rangle t + \|\mathbf{u}\|^2
    $$

    2. **경우 나누기 ($\mathbf{v} = \mathbf{0}$ vs $\mathbf{v} \ne \mathbf{0}$)**:
       - 만약 $\mathbf{v} = \mathbf{0}$ 이면 양변 모두 $0$ 이 되어 부등식이 자명하게 성립합니다.
       - $\mathbf{v} \ne \mathbf{0}$ 이면 $\|\mathbf{v}\|^2 > 0$ 이므로 $g(t)$ 는 아래로 볼록한 이차함수입니다.

    3. **판별식 조건 적용**: 모든 실수 $t$ 에 대해 $g(t) \ge 0$ 이려면 이차방정식 $g(t) = 0$ 이 서로 다른 두 실근을 가질 수 없으므로 판별식 $D/4$ 가 $0$ 이하여야 합니다. (또는 $t^* = -\frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\|\mathbf{v}\|^2}$ 를 직접 대입해도 동일한 식을 얻습니다.)

    $$
    \frac{D}{4} = \langle \mathbf{u}, \mathbf{v} \rangle^2 - \|\mathbf{u}\|^2 \|\mathbf{v}\|^2 \le 0
    $$

    이항한 뒤 양변에 음이 아닌 제곱근을 취하면 코시-슈바르츠 부등식을 얻습니다.

    $$
    \langle \mathbf{u}, \mathbf{v} \rangle^2 \le \|\mathbf{u}\|^2 \|\mathbf{v}\|^2 \quad \Longleftrightarrow \quad |\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\| \, \|\mathbf{v}\|
    $$

    4. **등호 성립 조건**: 등호가 성립하려면 $D/4 = 0$ 이어야 하므로 어떤 실수 $t_0$ 에 대해 $g(t_0) = \|\mathbf{u} + t_0\mathbf{v}\|^2 = 0$, 즉 $\mathbf{u} = -t_0 \mathbf{v}$ (선형 종속)일 때뿐입니다.

---

## 3. 젠센 부등식 (Jensen's Inequality)

### 볼록 함수와 오목 함수

구간 $I \subseteq \mathbb{R}$ (또는 볼록 집합 $C \subseteq \mathbb{R}^d$) 위의 함수 $f: I \to \mathbb{R}$ 가 임의의 $x, y \in I$ 와 $\lambda \in [0, 1]$ 에 대해 다음을 만족하면 **볼록 함수(convex function)** 라 합니다.

$$
f(\lambda x + (1 - \lambda)y) \le \lambda f(x) + (1 - \lambda)f(y)
$$

기하학적으로 두 점 $(x, f(x))$ 와 $(y, f(y))$ 를 잇는 **현(chord, 직선 선분)** 이 항상 함수의 그래프 위쪽에 놓인다는 뜻입니다. 반대로 부등호 방향이 반대인 $g(\lambda x + (1-\lambda)y) \ge \lambda g(x) + (1-\lambda)g(y)$ 를 만족하면(즉 $-g$ 가 볼록이면) **오목 함수(concave function)** 라 합니다. 두 번 미분 가능한 1변수 함수에서는 $f''(x) \ge 0$ 이 볼록, $g''(x) \le 0$ 이 오목의 필요충분조건입니다.

### 젠센 부등식: 유한 가중합과 기댓값 형태

볼록성의 정의는 두 점의 가중 평균을 다루지만, **젠센 부등식(Jensen's inequality)** 은 이를 임의의 개수의 가중 평균과 확률분포의 기댓값으로 일반화합니다.

1. **유한 가중합 형태**: $\lambda_i \ge 0$ 이고 $\sum_{i=1}^n \lambda_i = 1$ 일 때, 볼록 함수 $f$ 에 대해 다음이 성립합니다.

$$
f\!\left(\sum_{i=1}^{n} \lambda_i x_i\right) \le \sum_{i=1}^{n} \lambda_i f(x_i)
$$

2. **확률적 기댓값 형태**: 확률변수 $X$ 가 $I$ 에 값을 갖고 $\mathbb{E}[X]$ 와 $\mathbb{E}[f(X)]$ 가 존재할 때:

$$
\text{볼록 함수 } f: \quad f(\mathbb{E}[X]) \le \mathbb{E}[f(X)] \qquad\qquad \text{오목 함수 } g: \quad g(\mathbb{E}[X]) \ge \mathbb{E}[g(X)]
$$

직관적인 기억법은 간단합니다. 아래로 볼록한 그릇($f(x) = x^2$) 위에서 두 공을 평균 위치에 모으면 높이가 낮아지므로 $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$ 이고, 반대로 위로 볼록한 산($g(x) = \ln x$)에서는 평균 위치의 높이가 더 높으므로 $g(\mathbb{E}[X]) \ge \mathbb{E}[g(X)]$ 입니다.

### 젠센 부등식의 3대 핵심 응용

- **분산의 비음수성과 산술-기하 평균 부등식(AM-GM)**:
  - $f(x) = x^2$ 이 볼록이므로 $\operatorname{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 \ge 0$ 입니다.
  - $g(x) = \ln x$ 가 오목($g''(x) = -1/x^2 < 0$)이므로 양수 $x_1, \dots, x_n > 0$ 에 대해 $\ln\!\left(\frac{1}{n}\sum x_i\right) \ge \frac{1}{n}\sum \ln x_i = \ln\!\left(\prod x_i\right)^{1/n}$, 양변에 $\exp$ 를 취하면 $\frac{x_1 + \dots + x_n}{n} \ge (x_1 \cdots x_n)^{1/n}$ 을 얻습니다.
- **KL 발산의 비음수성 (Gibbs 부등식)**: 두 확률분포 $P, Q$ 사이의 쿨백-라이블러 발산 $D_{\mathrm{KL}}(P \| Q) = \mathbb{E}_{x \sim P}\!\left[-\ln \frac{Q(x)}{P(x)}\right]$ 에서 $-\ln(\cdot)$ 이 볼록이므로 다음이 성립합니다.

$$
D_{\mathrm{KL}}(P \| Q) \ge -\ln\!\left(\mathbb{E}_{x \sim P}\!\left[\frac{Q(x)}{P(x)}\right]\right) = -\ln\!\left(\sum_x P(x)\frac{Q(x)}{P(x)}\right) = -\ln(1) = 0
$$

- **변분 하계(ELBO, Evidence Lower Bound)**: 생성 모델(VAE, 확산 모델)과 베이지안 추론에서 다루기 힘든 로그 주변 가능도 $\ln p_\theta(x)$ 를 직접 최대화하는 대신, 잠재변수 $z$ 의 근사 사후분포 $q_\phi(z|x)$ 를 도입하고 $\ln(\cdot)$ 의 오목성에 젠센 부등식을 적용해 최대화 가능한 하계를 얻습니다.

??? note "수식 배경과 전개: 젠센 부등식 귀납 증명과 ELBO 유도"
    **1부. 유한 가중합 젠센 부등식의 수학적 귀납법 증명**

    - $n = 2$ 일 때는 볼록 함수의 정의 $f(\lambda_1 x_1 + \lambda_2 x_2) \le \lambda_1 f(x_1) + \lambda_2 f(x_2)$ 그 자체입니다.
    - $n - 1$ 개의 점에 대해 성립한다고 가정하고, $n$ 개의 점 $x_1, \dots, x_n$ 과 가중치 $\lambda_1, \dots, \lambda_n \ge 0$ ($\sum_{i=1}^n \lambda_i = 1$) 를 잡습니다. 만약 $\lambda_n = 1$ 이면 나머지 가중치가 모두 $0$ 이므로 자명합니다. 따라서 $\lambda_n < 1$ 이라 두고, $1 - \lambda_n = \sum_{i=1}^{n-1} \lambda_i > 0$ 으로 정규화한 새 가중치 $\lambda'_i = \frac{\lambda_i}{1 - \lambda_n}$ 를 정의합니다($\sum_{i=1}^{n-1} \lambda'_i = 1$).
    - 가중합을 두 덩어리로 묶어 볼록성 정의($n=2$)를 먼저 적용한 뒤, $(n-1)$ 개에 대한 귀납 가정을 적용합니다.

    $$
    \begin{aligned}
    f\!\left(\sum_{i=1}^{n} \lambda_i x_i\right)
    &= f\!\left((1 - \lambda_n)\sum_{i=1}^{n-1} \lambda'_i x_i + \lambda_n x_n\right) \\
    &\le (1 - \lambda_n) f\!\left(\sum_{i=1}^{n-1} \lambda'_i x_i\right) + \lambda_n f(x_n) \\
    &\le (1 - \lambda_n) \sum_{i=1}^{n-1} \lambda'_i f(x_i) + \lambda_n f(x_n) = \sum_{i=1}^{n} \lambda_i f(x_i)
    \end{aligned}
    $$

    **2부. $\ln$ 의 오목성으로 ELBO(변분 하계) 유도하기**

    관측 데이터 $x$ 의 로그 가능도 $\ln p_\theta(x)$ 는 잠재변수 $z$ 에 대한 적분(또는 합)으로 표현됩니다. 여기서 $q_\phi(z|x) > 0$ 인 임의의 분포를 분모·분자에 곱해 기댓값 형태로 바꿉니다.

    $$
    \ln p_\theta(x) = \ln \int p_\theta(x, z)\,dz = \ln \int q_\phi(z|x)\,\frac{p_\theta(x, z)}{q_\phi(z|x)}\,dz = \ln \mathbb{E}_{z \sim q_\phi(\cdot|x)}\!\left[\frac{p_\theta(x, z)}{q_\phi(z|x)}\right]
    $$

    로그 함수 $g(u) = \ln u$ 는 오목 함수이므로 젠센 부등식 $\ln(\mathbb{E}[U]) \ge \mathbb{E}[\ln U]$ 를 적용합니다.

    $$
    \ln p_\theta(x) \ge \mathbb{E}_{z \sim q_\phi(\cdot|x)}\!\left[\ln \frac{p_\theta(x, z)}{q_\phi(z|x)}\right] = \mathbb{E}_{q_\phi}\!\left[\ln p_\theta(x|z)\right] - D_{\mathrm{KL}}\!\left(q_\phi(z|x)\,\|\,p(z)\right) = \mathrm{ELBO}(\theta, \phi; x)
    $$

    - 여기서 $p_\theta(x, z) = p_\theta(x|z)p(z)$ 를 대입해 쪼갠 첫째 항은 복원(reconstruction) 항이고, 둘째 항은 사전분포 $p(z)$ 와의 KL 정규화 항입니다. 등호는 비율 $\frac{p_\theta(x, z)}{q_\phi(z|x)}$ 가 상수일 때, 즉 $q_\phi(z|x) = p_\theta(z|x)$ (참 사후분포)일 때만 성립합니다.

---

## 4. 마르코프·체비쇼프·호프딩 집중 부등식

[2장](02-sequences-series.md)의 수열 극한과 달리, 확률적 환경에서는 표본 수 $n$ 이 무한대로 갈 때의 극한(큰 수의 법칙)만으로는 부족합니다. 실제 AI 학습과 강화 학습에서는 **"유한한 $n$ 개의 표본만 뽑았을 때, 표본 평균이 참 기댓값에서 $t$ 이상 벗어날 확률이 최대 얼마인가?"** 라는 꼬리 확률(tail probability) 상계가 필요합니다. 이를 체계적으로 조여 가는 세 단계 부등식이 마르코프, 체비쇼프, 호프딩 부등식입니다.

### 1단계: 마르코프 부등식 (Markov's Inequality)

가장 약한 가정(**음이 아닌 값**과 **1차 모멘트 $\mathbb{E}[X]$ 만 존재**)에서 성립하는 출발점입니다. 확률변수 $X \ge 0$ 이고 상수 $a > 0$ 일 때, 다음이 성립합니다.

$$
\mathbb{P}(X \ge a) \le \frac{\mathbb{E}[X]}{a}
$$

직관적으로, 비음수 집단의 평균 소득이 $\mu$ 라면 평균의 $10$ 배 이상을 버는 사람 비율은 아무리 많아도 $1/10$ ($10\%$) 을 넘을 수 없습니다. 분산 정보조차 쓰지 않기 때문에 상계가 느슨하지만($O(1/a)$ 감쇠), 적절한 함수 $h(X)$ 에 마르코프 부등식을 다시 적용하면 훨씬 강력한 부등식들을 뽑아낼 수 있습니다.

### 2단계: 체비쇼프 부등식 (Chebyshev's Inequality)

**평균 $\mu = \mathbb{E}[X]$ 와 분산 $\sigma^2 = \operatorname{Var}(X) < \infty$** (2차 모멘트)까지 알면, 음수가 나올 수 있는 일반 확률변수의 양방향 이탈 확률을 $O(1/\varepsilon^2)$ 로 제어할 수 있습니다. 임의의 $\varepsilon > 0$ 에 대해 다음이 성립합니다.

$$
\mathbb{P}(|X - \mu| \ge \varepsilon) \le \frac{\operatorname{Var}(X)}{\varepsilon^2}
$$

서로 독립이고 기댓값 $\mu$, 분산 $\sigma^2$ 을 공유하는 확률변수 $X_1, \dots, X_n$ 의 표본 평균 $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ 은 $\operatorname{Var}(\bar{X}_n) = \frac{\sigma^2}{n}$ 이므로, 체비쇼프 부등식을 적용하면 다음을 얻습니다.

$$
\mathbb{P}(|\bar{X}_n - \mu| \ge \varepsilon) \le \frac{\sigma^2}{n\varepsilon^2}
$$

이 식은 $n \to \infty$ 일 때 우변이 $0$ 으로 수렴하므로 **약한 큰 수의 법칙(Weak Law of Large Numbers)** 을 단 한 줄로 증명합니다. 다만 표본 수 $n$ 에 대해 $O(1/n)$ 으로만 줄어들어, 높은 신뢰도($1 - \delta$, 예: $\delta = 10^{-4}$)를 얻으려면 $n$ 이 $1/\delta$ 에 비례해 커져야 하는 한계가 있습니다.

### 3단계: 호프딩 부등식 (Hoeffding's Inequality)

확률변수들이 **유계 구간에 갇혀 있다**($X_i \in [a_i, b_i]$)는 사실이 추가되면, 모든 고차 모멘트(적률생성함수)를 한꺼번에 제어할 수 있어 꼬리 확률이 다항식 속도 $O(1/n)$ 가 아니라 **지수적 속도 $O(e^{-c n t^2})$** 로 붕괴합니다!

서로 독립인 확률변수 $X_1, \dots, X_n$ 이 각각 $a_i \le X_i \le b_i$ 를 만족하고 합을 $S_n = \sum_{i=1}^n X_i$, 평균을 $\bar{X}_n = \frac{1}{n}S_n$ 라 하면, 임의의 $t > 0$ 에 대해 **호프딩 부등식**이 성립합니다.

$$
\mathbb{P}\!\left(\bar{X}_n - \mathbb{E}[\bar{X}_n] \ge t\right) \le \exp\!\left(-\frac{2n^2 t^2}{\sum_{i=1}^{n} (b_i - a_i)^2}\right)
$$

대칭적으로 양측 꼬리 확률을 묶으면 다음과 같습니다.

$$
\mathbb{P}\!\left(|\bar{X}_n - \mathbb{E}[\bar{X}_n]| \ge t\right) \le 2\exp\!\left(-\frac{2n^2 t^2}{\sum_{i=1}^{n} (b_i - a_i)^2}\right)
$$

특히 강화 학습의 보상이나 이진 손실처럼 모든 변수가 $[0, 1]$ 구간에 속하면($b_i - a_i = 1$), 식은 놀라울 정도로 간결해집니다.

$$
\mathbb{P}\!\left(|\bar{X}_n - \mu| \ge t\right) \le 2 e^{-2n t^2}
$$

실패 확률 상한을 $\delta \in (0, 1)$ 이하로 두고 역으로 $t$ 에 대해 풀면, 신뢰도 $1 - \delta$ 로 참 평균이 놓이는 **신뢰 구간 반지름(confidence radius)** 을 얻습니다.

$$
2 e^{-2nt^2} \le \delta \quad \Longleftrightarrow \quad t \ge \sqrt{\frac{\ln(2/\delta)}{2n}}
$$

즉 오차가 $\sqrt{\frac{\ln(1/\delta)}{n}}$ 스케일로 줄어들어, 실패 확률 $\delta$ 를 $100$ 배 줄여도 표본 수는 단지 $\ln(100)$ 배만 늘리면 됩니다.

??? note "수식 배경과 전개: 마르코프에서 체비쇼프·호프딩 부등식까지(Chernoff 방법)"
    **1부. 지시변수를 이용한 마르코프 부등식 증명**

    $X \ge 0$ 이고 $a > 0$ 일 때, 사건 $\{X \ge a\}$ 가 일어나면 $1$, 아니면 $0$ 인 지시변수(indicator) $\mathbf{1}_{\{X \ge a\}}$ 를 생각합시다. $X \ge a$ 인 영역에서는 $X \ge a \cdot 1$ 이고, $X < a$ 인 영역에서는 $X \ge 0 = a \cdot 0$ 이므로 확률공간 전체에서 항상 $a\,\mathbf{1}_{\{X \ge a\}} \le X$ 가 성립합니다. 양변에 기댓값을 취하면($\mathbb{E}[\mathbf{1}_A] = \mathbb{P}(A)$) 바로 마르코프 부등식을 얻습니다.

    $$
    a\,\mathbb{P}(X \ge a) = \mathbb{E}[a\,\mathbf{1}_{\{X \ge a\}}] \le \mathbb{E}[X] \quad \Longrightarrow \quad \mathbb{P}(X \ge a) \le \frac{\mathbb{E}[X]}{a}
    $$

    **2부. 체비쇼프 부등식 유도**

    음이 아닌 확률변수 $Y = (X - \mu)^2 \ge 0$ 과 문턱값 $a = \varepsilon^2 > 0$ 에 마르코프 부등식을 적용합니다.

    $$
    \mathbb{P}(|X - \mu| \ge \varepsilon) = \mathbb{P}\!\left((X - \mu)^2 \ge \varepsilon^2\right) \le \frac{\mathbb{E}[(X - \mu)^2]}{\varepsilon^2} = \frac{\operatorname{Var}(X)}{\varepsilon^2}
    $$

    **3부. Chernoff 방법과 호프딩 부등식 유도**

    $Z_i = X_i - \mathbb{E}[X_i]$ 라 두면 $\mathbb{E}[Z_i] = 0$ 이고 $Z_i$ 의 범위 폭은 여전히 $b_i - a_i$ 입니다. 임의의 양의 매개변수 $\lambda > 0$ 에 대해 단조증가 함수 $u \mapsto e^{\lambda u}$ 를 씌워 마르코프 부등식을 적용하는 기법을 **체르노프 방법(Chernoff bound)** 이라 합니다.

    $$
    \mathbb{P}\!\left(\sum_{i=1}^n Z_i \ge nt\right) = \mathbb{P}\!\left(\exp\!\left(\lambda \sum_{i=1}^n Z_i\right) \ge e^{\lambda n t}\right) \le e^{-\lambda n t}\, \mathbb{E}\!\left[\prod_{i=1}^n e^{\lambda Z_i}\right] = e^{-\lambda n t} \prod_{i=1}^n \mathbb{E}[e^{\lambda Z_i}]
    $$

    마지막 등호는 $Z_1, \dots, Z_n$ 이 서로 독립이므로 곱의 기댓값이 기댓값의 곱으로 쪼개지기 때문입니다.

    이제 **호프딩 보조정리(Hoeffding's Lemma)** 에 의해, $\mathbb{E}[Z_i] = 0$ 이고 구간 길이 $b_i - a_i$ 안에 갇힌 임의의 확률변수의 적률생성함수는 다음 상계를 만족합니다(증명은 $e^{\lambda z}$ 의 볼록성과 $\psi(\lambda) = \ln \mathbb{E}[e^{\lambda Z_i}]$ 의 2차 테일러 전개 $\psi''(\lambda) = \operatorname{Var}_{\text{tilted}}(Z_i) \le \frac{(b_i - a_i)^2}{4}$ 이용).

    $$
    \mathbb{E}[e^{\lambda Z_i}] \le \exp\!\left(\frac{\lambda^2 (b_i - a_i)^2}{8}\right)
    $$

    이를 위의 곱에 대입하면 다음 상계를 얻습니다.

    $$
    \mathbb{P}(\bar{X}_n - \mathbb{E}[\bar{X}_n] \ge t) \le \exp\!\left(-\lambda n t + \frac{\lambda^2}{8}\sum_{i=1}^n (b_i - a_i)^2\right)
    $$

    이 상계는 임의의 $\lambda > 0$ 에 대해 성립하므로, 지수 부분의 $\lambda$ 에 대한 이차식 $h(\lambda) = -\lambda nt + \frac{\lambda^2}{8}\sum (b_i - a_i)^2$ 를 최소화하는 $\lambda^* = \frac{4nt}{\sum_{i=1}^n (b_i - a_i)^2} > 0$ 를 대입하면 호프딩 부등식이 완성됩니다.

    $$
    h(\lambda^*) = -\frac{4n^2 t^2}{\sum (b_i - a_i)^2} + \frac{2n^2 t^2}{\sum (b_i - a_i)^2} = -\frac{2n^2 t^2}{\sum_{i=1}^n (b_i - a_i)^2}
    $$

---

## 5. 수치 예제

### 예제 1: 코시-슈바르츠 부등식과 젠센 부등식의 직접 계산

1. **코시-슈바르츠와 코사인 유사도**: 두 2차원 벡터 $\mathbf{u} = (3, -4)^\top$, $\mathbf{v} = (1, 2)^\top$ 에 대해 내적과 노름을 계산해 봅시다.
   - 내적: $\langle \mathbf{u}, \mathbf{v} \rangle = 3 \times 1 + (-4) \times 2 = 3 - 8 = -5$, 절댓값 $|\langle \mathbf{u}, \mathbf{v} \rangle| = 5$
   - 노름: $\|\mathbf{u}\|_2 = \sqrt{3^2 + (-4)^2} = \sqrt{25} = 5$, $\|\mathbf{v}\|_2 = \sqrt{1^2 + 2^2} = \sqrt{5} \approx 2.2361$
   - 곱의 상계: $\|\mathbf{u}\|_2 \|\mathbf{v}\|_2 = 5\sqrt{5} \approx 11.1803 \ge 5$
   - 두 벡터의 코사인 유사도는 $\cos\theta = \frac{-5}{5\sqrt{5}} = -\frac{1}{\sqrt{5}} \approx -0.4472 \in [-1, 1]$ 입니다.

2. **젠센 부등식과 분산·로그 격차**: 확률변수 $X$ 가 $\{1, 3, 5\}$ 의 값을 각각 확률 $(0.2, 0.5, 0.3)$ 으로 취한다고 합시다.
   - 기댓값: $\mathbb{E}[X] = 0.2(1) + 0.5(3) + 0.3(5) = 0.2 + 1.5 + 1.5 = 3.2$
   - **볼록 함수 $f(x) = x^2$**:

$$
f(\mathbb{E}[X]) = (3.2)^2 = 10.24 \le \mathbb{E}[X^2] = 0.2(1) + 0.5(9) + 0.3(25) = 12.2
$$

     두 값의 차이 $12.2 - 10.24 = 1.96$ 이 바로 분산 $\operatorname{Var}(X)$ 입니다.
   - **오목 함수 $g(x) = \ln x$**:

$$
g(\mathbb{E}[X]) = \ln(3.2) \approx 1.16315 \ge \mathbb{E}[\ln X] = 0.2\ln(1) + 0.5\ln(3) + 0.3\ln(5) \approx 0 + 0.54931 + 0.48283 = 1.03214
$$

     이 격차 $1.16315 - 1.03214 = 0.13101 \ge 0$ 가 변분 추론에서 $\ln p_\theta(x) - \mathrm{ELBO}$ 에 해당하는 오차입니다.

<figure markdown>
![볼록 함수와 오목 함수에서 곡선 위의 점과 가중 평균점의 높이 차이](images/06-jensen.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 젠센 부등식: 곡선과 평균점의 높이 차이</span>

곡선 위의 세 점을 확률 $0.2,\ 0.5,\ 0.3$ 으로 평균한 점(네모)은 삼각형 안에 있습니다. 볼록 함수 $x^2$ 에서는 이 점이 곡선보다 $1.96$ 만큼 위에 있습니다. 오목 함수 $\ln x$ 에서는 곡선보다 $0.13101$ 만큼 아래에 있습니다.
</figcaption>
</figure>

### 예제 2: 멀티암드 밴딧에서의 표본 수 비교 (체비쇼프 vs 호프딩)

보상 $X_i \in [0, 1]$ 을 주는 슬롯머신(팔)의 참 평균 $\mu$ 를 오차 $t = 0.05$ 이내로 추정하려 합니다. $[0, 1]$ 구간의 확률변수가 가질 수 있는 최대 분산은 $\sigma^2 \le \frac{(1 - 0)^2}{4} = 0.25$ 입니다.

1. **신뢰도 $95\%$ ($\delta = 0.05$) 목표일 때 필요한 최소 표본 수 $n$**:
   - **체비쇼프 부등식**: $\frac{0.25}{n(0.05)^2} = \frac{100}{n} \le 0.05 \implies n \ge 2{,}000$ 회
   - **호프딩 부등식**: $2\exp(-2n(0.05)^2) = 2e^{-0.005n} \le 0.05 \implies 0.005n \ge \ln(40) \approx 3.6889 \implies n \ge 737.78 \implies 738$ 회
2. **고신뢰도 $99.99\%$ ($\delta = 10^{-4}$) 목표일 때**:
   - **체비쇼프 부등식**: $\frac{100}{n} \le 10^{-4} \implies n \ge 1{,}000{,}000$ 회
   - **호프딩 부등식**: $n \ge \frac{\ln(2 \times 10^4)}{0.005} = \frac{9.9035}{0.005} \approx 1{,}980.7 \implies 1{,}981$ 회

같은 정밀도에서 실패 확률을 $500$ 배 줄였는데도 체비쇼프는 표본을 $500$ 배($100$ 만 번) 요구하는 반면, 호프딩 부등식은 단 **약 $2.7$ 배($1{,}981$ 번)** 만 요구합니다. 이 지수적 꼬리 결합이 표본 효율적인 강화 학습과 통계적 학습 이론을 가능하게 만듭니다.

<figure markdown>
![표본 수에 따른 체비쇼프 상계와 호프딩 상계의 로그 그래프](images/06-chebyshev-hoeffding.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 체비쇼프 상계와 호프딩 상계의 감소 속도</span>

오차 $t=0.05$ 에 대한 두 상계와 공정한 동전의 실제 꼬리 확률(회색)을 로그 축에 그렸습니다. 체비쇼프 상계는 직선으로, 호프딩 상계는 급격히 꺾이며 내려갑니다. $\delta=10^{-4}$ 에 닿는 표본 수는 각각 $1{,}000{,}000$ 과 $1{,}981$ 입니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **멀티암드 밴딧의 UCB1과 PAC 학습**: [멀티암드 밴딧](../../ai/rl/02-bandits.md) 의 대표 알고리즘 UCB1 은 총 시각 $t$ 에서 팔 $a$ 를 $N_t(a)$ 번 당겼을 때 $\hat{Q}_t(a) + \sqrt{\frac{2\ln t}{N_t(a)}}$ 가 가장 큰 팔을 고릅니다. 여기서 탐색 보너스 $\sqrt{\frac{2\ln t}{N_t(a)}}$ 는 호프딩 부등식에서 $\delta = 2t^{-4}$ 를 대입해 얻은 상측 신뢰 한계(Upper Confidence Bound)입니다.
- **어텐션 스케일링과 정규화**: [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md) 과 [트랜스포머](../../ai/d2l/08-attention-transformer.md) 에서 내적 $\mathbf{q}^\top \mathbf{k}$ 의 크기는 코시-슈바르츠 부등식에 의해 $\|\mathbf{q}\|_2 \|\mathbf{k}\|_2$ 로 제한됩니다. 차원 $d_k$ 가 커질 때 분산이 $d_k$ 에 비례해 커지는 것을 $\frac{1}{\sqrt{d_k}}$ 로 나누어 억제하고, [정규화(LayerNorm·RMSNorm)](../../ai/llm-techniques/03-normalization.md) 로 활성값 벡터의 노름을 일정하게 묶어 softmax 포화와 기울기 소실을 막습니다.
- **KL 발산, RLHF, GRPO의 목적함수 구조**: 젠센 부등식이 보장하는 $D_{\mathrm{KL}}(P \| Q) \ge 0$ 은 두 정책 사이의 거리를 측정하는 비음 페널티의 근거입니다. [선호도 학습과 RLHF](../../ai/rl/14-preference-rlhf.md) 와 [RLVR과 GRPO](../../ai/rl/15-rlvr-grpo.md) 에서 기준 정책 $\pi_{\text{ref}}$ 로부터 너무 멀어지지 않도록 붙이는 KL 페널티 항이 음수가 되어 보상을 왜곡하지 않는 이유가 바로 젠센 부등식입니다.
- **최적화 알고리즘의 수렴과 오차 분해**: [선형 분류](../../ai/d2l/02-linear-classification.md), [최적화 알고리즘](../../ai/d2l/09-optimization.md), [Adam](../../ai/llm-techniques/optimizer/01-adam.md) 의 수렴 증명에서는 삼각 부등식으로 파라미터 누적 이동량을 쪼개고, 코시-슈바르츠 부등식으로 $\langle \nabla L, \mathbf{d}_t \rangle$ 항을 노름 곱으로 상계해 학습률 조건을 도출합니다.

---

## 정리

| 부등식 | 핵심 수식 | 핵심 가정 | AI·강화 학습 핵심 용도 |
| :--- | :--- | :--- | :--- |
| **삼각·역삼각 부등식** | $\|\mathbf{x}+\mathbf{y}\| \le \|\mathbf{x}\|+\|\mathbf{y}\|$, $\big|\|\mathbf{x}\|-\|\mathbf{y}\|\big| \le \|\mathbf{x}-\mathbf{y}\|$ | 노름 공간 (또는 거리 공간) | 근사·추정 오차 분해, 노름의 연속성 증명 |
| **코시-슈바르츠** | $|\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\|\|\mathbf{v}\|$ | 내적 공간 ($L^2$, $\mathbb{R}^n$, $\mathbb{E}[XY]$) | 코사인 유사도 $[-1,1]$, 상관계수, 어텐션·경사 상계 |
| **젠센 부등식** | $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$ ($f$ 볼록) | 볼록/오목 함수, 기댓값 존재 | KL 발산 $\ge 0$, ELBO 변분 하계, AM-GM, 분산 $\ge 0$ |
| **마르코프 부등식** | $\mathbb{P}(X \ge a) \le \mathbb{E}[X]/a$ | 비음 확률변수 ($X \ge 0$) | 체비쇼프·체르노프 상계 유도의 출발점 |
| **체비쇼프 부등식** | $\mathbb{P}(\|X-\mu\| \ge \varepsilon) \le \operatorname{Var}(X)/\varepsilon^2$ | 유한 분산 존재 | 약한 큰 수의 법칙, $O(1/n)$ 분산 기반 오차 제어 |
| **호프딩 부등식** | $\mathbb{P}(\|\bar{X}_n-\mu\| \ge t) \le 2\exp(-2nt^2)$ | 독립·유계 확률변수 ($[0,1]$) | UCB1 탐색 보너스, PAC 일반화 오차 상계 ($\ln(1/\delta)$ 의존) |

- 이전 장의 고정점 이론과 노름 공간 배경은 [4. 노름과 거리 공간, 완비성](04-norms-metric-spaces.md)과 [5. 축약 사상과 바나흐 고정점 정리](05-contraction-banach.md)에서 확인할 수 있습니다.
- 다음 마지막 장에서는 실수의 수열을 함수의 수열로 확장해 [7. 함수열의 수렴과 해석학의 AI 연결](07-function-sequences-convergence.md)에서 점별 수렴과 균등 수렴, 바이어슈트라스 M-판정법, 그리고 벨만 방정식과 딥러닝 최적화 수렴의 전체 그림을 완결합니다.
- 관련 과목과의 연결은 [실해석학 개요](index.md), [확률론 개요](../probability/index.md), [정보이론 개요](../information-theory/index.md), [볼록 최적화 개요](../convex-optimization/index.md)에서 이어서 살펴볼 수 있습니다.
