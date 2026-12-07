---
title: 19. 서포트 벡터 머신과 커널 방법
tags:
  - math
  - statistics
  - statistical-inference
  - svm
  - kernel-methods
  - rkhs
---

# 19. 서포트 벡터 머신과 커널 방법

로지스틱 회귀는 생물통계학과 역학의 주류이지만, 머신러닝 분야에서는 다른 관점이 자리 잡았습니다.
머신러닝의 주된 목표는 통계적 추론보다 분류 정확도입니다.
로지스틱 회귀는 먼저 조건부 확률 모형 $\Pr(Y = 1 \mid X = x)$ 를 적합한 뒤, $\widehat{\Pr}(Y = 1 \mid X = x) \ge 0.5$ 이면 $1$ 로 분류하는 2단계 절차를 따릅니다.
서포트 벡터 머신(support-vector machine, SVM)은 첫 단계를 건너뛰고 분류기 자체를 직접 구축합니다.

로지스틱 회귀에는 또 하나의 난점이 있습니다.
훈련 데이터가 선형 분리 가능(linearly separable)하면 최대우도추정량(MLE)이 존재하지 않고 일부 모수가 무한대로 발산합니다.
특징 수 $p$ 가 표본 크기 $n$ 보다 훨씬 큰 현대 유전체학 데이터($p \gg n$)에서는 거의 항상 분리 초평면이 존재합니다.
SVM은 두 클래스를 가장 넓게 가르는 최적 분리 초평면에서 출발하여, 여유 변수를 둔 소프트 마진 분류기와 커널 트릭(kernel trick), 그리고 재생커널 힐베르트 공간(reproducing-kernel Hilbert space, RKHS) 이론으로 확장됩니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 19: Support-Vector Machines and Kernel Methods (p. 375–393)
    - 주요 예시: 백혈병 유전자 발현 데이터 ($n = 72$, $p = 3571$), 단백질 서열 분류 문자열 커널 ($n = 1708$)

## 19.1 최적 분리 초평면

이진 분류 문제에서 두 클래스를 $y_i \in \{-1, +1\}$ 로 부호화합니다.
선형 판별 함수 $f(x) = \beta_0 + x^\top \beta$ 에 대해, 분류기는 다음과 같습니다.

$$
C(x) = \operatorname{sign}[f(x)]
$$

결정 경계 $\{x : f(x) = 0\}$ 에서 점 $x_0$ 까지의 부호 있는 유클리드 거리는 다음과 같습니다.

$$
\frac{1}{\|\beta\|_2} f(x_0)
$$

훈련 점들이 모두 올바르게 분류되었다면 $y_i f(x_i) > 0$ 이므로, 각 점 $x_i$ 에서 결정 경계까지의 거리는 $\frac{1}{\|\beta\|_2} y_i f(x_i)$ 입니다.
**최적 분리 초평면(optimal separating hyperplane)** 은 두 클래스 사이의 마진(margin) $M$ 을 최대화하는 선형 분류기입니다.

$$
\begin{aligned}
\max_{\beta_0, \beta} \quad & M \\
\text{subject to} \quad & \frac{1}{\|\beta\|_2} y_i (\beta_0 + x_i^\top \beta) \ge M, \quad i = 1, \dots, n
\end{aligned}
$$

$\beta$ 와 $\beta_0$ 를 $M \|\beta\|_2 = 1$ 이 되도록 재스케일링하면, 이 문제는 볼록 이차 계획법(quadratic program)으로 바뀝니다.

$$
\begin{aligned}
\min_{\beta_0, \beta} \quad & \|\beta\|_2 \\
\text{subject to} \quad & y_i (\beta_0 + x_i^\top \beta) \ge 1, \quad i = 1, \dots, n
\end{aligned}
$$

라그랑주 승수 $\lambda_i \ge 0$ 를 도입하여 쌍대 문제를 풀면 $\hat{\beta}$ 는 다음과 같은 형태를 가집니다.

$$
\hat{\beta} = \sum_{i \in S} \hat{\alpha}_i x_i \qquad (\hat{\alpha}_i = y_i \hat{\lambda}_i)
$$

여기서 $S$ 는 마진 경계에 정확히 걸친 점들의 집합인 **서포트 집합(support set)** 이며, $S$ 에 속한 점들을 **서포트 벡터(support vectors)** 라고 부릅니다.
마진 바깥쪽의 점들은 $\hat{\lambda}_i = 0$ 이므로 해 $\hat{\beta}$ 의 방향에 영향을 주지 않습니다.

### 백혈병 유전자 발현 예시

고차원 $p \gg n$ 상황의 대표 예시로, $n = 72$ 명의 백혈병 환자(ALL 47명, AML 25명) 혈액에서 $p = 3571$ 개 유전자 발현량을 측정한 데이터를 듭니다.
$n \le p + 1$ 이므로 동률이 없는 한 분리 초평면이 항상 존재합니다.
전체 $72$ 개 관측치에 최적 마진 분류기를 적합하면 $42$ 개가 서포트 벡터가 됩니다.
무작위로 $50$ 명을 뽑아 훈련하고 나머지 $22$ 명을 평가하면, 테스트 점 일부가 마진 영역 안으로 침범하지만 오분류는 $0$ 건입니다.
다만 고차원에서는 과적합 위험이 있으므로 여유를 허용하는 확장이 필요합니다.

## 19.2 소프트 마진 분류기

데이터가 선형 분리 불가능하거나 과적합을 줄이려 할 때는 마진 위반을 허용하는 **소프트 마진(soft-margin) 분류기**를 씁니다.
여유 변수 $\xi_i \ge 0$ 와 총 위반 허용 예산 $B$ 를 도입한 최적화 문제는 다음과 같습니다.

$$
\begin{aligned}
\min_{\beta_0, \beta} \quad & \|\beta\|_2 \\
\text{subject to} \quad & y_i (\beta_0 + x_i^\top \beta) \ge 1 - \xi_i, \quad \xi_i \ge 0, \quad i = 1, \dots, n, \quad \sum_{i=1}^n \xi_i \le B
\end{aligned}
$$

해는 여전히 $\hat{\beta} = \sum_{i \in S} \hat{\alpha}_i x_i$ 꼴이지만, 이제 서포트 집합 $S$ 에 마진 위의 점뿐 아니라 마진을 위반한 점($\xi_i > 0$)도 포함됩니다.
조율 모수 $B$ 가 클수록 마진이 넓어지고 더 많은 점이 서포트 벡터로 참여하므로 추정량의 분산이 낮아지고 안정성이 커집니다.

## 19.3 손실과 벌점 관점의 SVM 기준

소프트 마진 최적화 문제는 전통적인 **손실 + 벌점(loss plus penalty)** 형태로 정확히 재정식화할 수 있습니다.

$$
\min_{\beta_0, \beta} \sum_{i=1}^n \left[ 1 - y_i (\beta_0 + x_i^\top \beta) \right]_+ + \lambda \|\beta\|_2^2
$$

여기서 $L_H(y, f(x)) = [1 - y f(x)]_+$ 를 **힌지 손실(hinge loss)** 이라고 부릅니다.
$y_i f(x_i) \ge 1$ 이면 손실이 $0$ 이고, 마진 $1$ 미만이면 선형으로 벌점을 부과합니다.
큰 $\lambda$ 는 큰 예산 $B$ 에 대응하며, 분리 가능한 데이터에서 $\lambda \to 0$ 으로 보내면 최적 분리 초평면의 최소 노름 해로 수렴합니다.

이 식은 능형 벌점 로지스틱 회귀(ridged logistic regression)와 구조가 같습니다.

$$
\min_{\beta_0, \beta} \sum_{i=1}^n \log\left[ 1 + e^{-y_i(\beta_0 + x_i^\top \beta)} \right] + \lambda \|\beta\|_2^2
$$

두 손실 함수는 마진이 큰 양수일 때 $0$ 에 가까워지고 큰 음수일 때 선형으로 증가하는 점근 거동이 같습니다.
그러나 핵심적인 차이가 있습니다.

| 구분 | SVM (힌지 손실) | 능형 로지스틱 회귀 (이항 이탈도) |
| --- | --- | --- |
| 손실 곡선 형태 | $yf(x) = 1$ 에서 꺾이는 구간 선형 | 전 구간에서 매끄러운 곡선 |
| 관측치 가중 방식 | 서포트 벡터만 이진적으로 관여 | 모든 점이 $p_i(1 - p_i)$ 가중치로 관여 |
| 모집단 최소해 | 베이즈 분류기 $C(x) = \operatorname{sign}[\eta(x)]$ | 로그 오즈 $\eta(x) = \log \frac{\Pr(y=+1 \mid x)}{\Pr(y=-1 \mid x)}$ |

분리 가능한 데이터에서는 $\lambda \to 0$ 일 때 능형 로지스틱 회귀의 방향 $\hat{\beta} / \|\hat{\beta}\|_2$ 도 SVM 해와 같은 방향으로 수렴합니다.
또한 벌점항 $\|\beta\|_2^2$ 를 Lasso 벌점 $\|\beta\|_1$ 으로 바꾸면 일부 계수를 $0$ 으로 만들어 변수 선택을 수행하는 희소 SVM을 얻습니다.

## 19.4 계산과 커널 트릭

라그랑주 쌍대 문제를 전개하면 SVM의 목적 함수는 다음과 같습니다.

$$
\begin{aligned}
\max_{\{\lambda_i\}_{i=1}^n} \quad & \sum_{i=1}^n \lambda_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \lambda_i \lambda_j y_i y_j \langle x_i, x_j \rangle \\
\text{subject to} \quad & \lambda_i \ge 0, \quad \sum_{i=1}^n y_i \lambda_i = 0
\end{aligned}
$$

이 식과 적합 함수 $\hat{f}(x) = \hat{\beta}_0 + \sum_{i \in S} \hat{\alpha}_i \langle x, x_i \rangle$ 는 데이터를 오직 $n \times n$ 그람 행렬 $X X^\top$ 의 쌍별 내적 $\langle x_i, x_j \rangle$ 를 통해서만 사용합니다.
능형 회귀 $\min_\beta \|y - X\beta\|_2^2 + \lambda \|\beta\|_2^2$ 역시 해 $\hat{\beta} = (X^\top X + \lambda I_p)^{-1} X^\top y$ 를 $\hat{\beta} = X^\top (X X^\top + \lambda I_n)^{-1} y$ 로 고쳐 쓰면, 계산 복잡도를 $O(np^2)$ 에서 $O(n^2 p)$ 로 줄일 수 있습니다.

이 성질을 비선형으로 확장한 기법이 **커널 트릭(kernel trick)** 입니다.
원래의 $p$ 차원 벡터 $x$ 를 고차원 특징 벡터 $h(x) = [h_1(x), \dots, h_m(x)]$ 로 사상하더라도, 내적 $\langle h(x), h(z) \rangle$ 만을 직접 계산하는 양정치(positive-definite) 커널 함수 $K(x, z)$ 가 있으면 $h(x)$ 를 명시적으로 구할 필요가 없습니다.

- **다항 커널:** $K_d(x, z) = (1 + \langle x, z \rangle)^d = \langle h_d(x), h_d(z) \rangle$ 는 총 차수 $d$ 이하의 다항식 기저 전개를 암묵적으로 생성합니다.
- **방사형(RBF) 커널:** $K(x, z) = e^{-\gamma \|x - z\|_2^2}$ 는 무한차원 특징 공간의 내적에 대응하며 실무에서 가장 널리 쓰입니다.

커널을 도입한 판별 함수와 최적화 기준은 다음과 같습니다.

$$
\hat{f}(x) = \hat{\alpha}_0 + \sum_{i \in S} \hat{\alpha}_i K(x, x_i)
$$

$$
\min_{\alpha_0, \alpha} \sum_{j=1}^n \left[ 1 - y_j \left( \alpha_0 + \sum_{i=1}^n \alpha_i K(x_j, x_i) \right) \right]_+ + \lambda\, \alpha^\top K \alpha
$$

방사형 커널에서 예산 $B$ 를 너무 작게(즉 $\lambda$ 를 너무 작게) 잡으면 훈련 데이터 한 점을 감싸는 작은 섬 같은 결정 경계가 생겨 과적합이 발생합니다.

<figure markdown>
![19장: 서포트 벡터 머신과 커널 트릭](images/ch19-svm-margin-kernel.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 19.1</b> 서포트 벡터 머신과 커널 트릭의 구조</span>

왼쪽은 마진 경계에 걸치거나 마진을 위반한 서포트 벡터가 결정 경계를 정하는 소프트 마진 분류기입니다. 오른쪽은 원래 공간에서 선형 분리가 어려운 데이터를 커널 함수 $K(x, x')$ 를 통해 고차원 특징 공간의 내적으로 처리하는 커널 트릭을 보여줍니다.
</figcaption>
</figure>

## 19.5 커널을 이용한 함수 적합과 RKHS

커널 트릭은 수학적으로 **재생커널 힐베르트 공간(RKHS)** $\mathcal{H}_K$ 위에서의 함수 추정에 해당합니다.
양정치 커널 $K : \mathbb{R}^p \times \mathbb{R}^p \to \mathbb{R}$ 가 생성하는 공간 $\mathcal{H}_K$ 와 거칠기 노름(roughness norm) $\|f\|_{\mathcal{H}_K}$ 를 사용하면 일반적인 함수 적합 문제를 다음과 같이 쓸 수 있습니다.

$$
\min_{f \in \mathcal{H}_K} \left\{ \sum_{i=1}^n L(y_i, \alpha_0 + f(x_i)) + \lambda \|f\|_{\mathcal{H}_K}^2 \right\}
$$

이 탐색은 무한차원 함수 공간 위에서 정의되지만, 표현자 정리(representer theorem)에 의해 최적해는 훈련 점에 중심을 둔 유한차원 기저 전개로 축소됩니다.

$$
\hat{f}(x) = \sum_{i=1}^n \hat{\alpha}_i K(x, x_i), \qquad \|\hat{f}\|_{\mathcal{H}_K}^2 = \sum_{i=1}^n \sum_{j=1}^n \hat{\alpha}_i \hat{\alpha}_j K(x_i, x_j) = \hat{\alpha}^\top K \hat{\alpha}
$$

따라서 추상적인 무한차원 최적화 문제는 $n \times n$ 그람 행렬 $K$ 를 이용한 일반화 능형 문제로 환원됩니다.
손실 $L$ 로 힌지 손실을 쓰면 커널 SVM이 되고, 이항 이탈도를 쓰면 커널 로지스틱 회귀가 됩니다.

## 19.6 예시: 단백질 분류를 위한 문자열 커널

커널 방법의 강점은 벡터가 아닌 추상적 객체에도 유사도만 정의하면 분류기를 학습할 수 있다는 점입니다.
단백질 분자는 20종류의 아미노산 알파벳으로 이루어진 가변 길이(예시에서는 $75 \sim 160$) 문자열입니다.

길이 $m = 3$ 인 연속 부분 문자열(3-gram)의 출현 빈도를 세어 특징 벡터 $h_3(x)$ 를 만들면 차원은 $20^3 = 8,000$ 이 됩니다.
$m$ 이 조금만 커져도 $20^m$ 은 매우 커지지만, 실제 단백질 문자열에 나타나는 부분 서열은 극히 일부이므로 $h_m(x)$ 는 매우 희소합니다.
트리 자료구조를 이용하면 거대한 벡터 $h_m(x)$ 를 실제로 만들지 않고도 문자열 커널 $K_m(x_1, x_2) = \langle h_m(x_1), h_m(x_2) \rangle$ 을 효율적으로 계산할 수 있습니다.

원서에서는 $1,708$ 개의 단백질(음성 $1,663$ 개, 양성 $45$ 개)에 대해 10-겹 교차검증으로 커널 SVM과 커널 로지스틱 회귀를 비교했습니다.
ROC 곡선의 곡선 아래 면적(AUC) 기준에서 커널 SVM이 커널 로지스틱 회귀보다 소폭 높은 성능을 보였습니다.

## 19.7 커널 평활화와 국소 회귀

1970~1990년대 통계학에서 "커널 방법"은 주로 비모수 회귀 기법인 **커널 평활화(kernel smoothing)** 를 뜻했습니다.
가우시안 커널 평활화는 목표점 $x_0$ 주변 관측치들의 가중 평균을 구하며, **나다라야–왓슨(Nadaraya–Watson) 추정량**은 다음과 같습니다.

$$
\hat{f}_{\text{NW}}(x_0) = \frac{\sum_{i=1}^n y_i K_\lambda(x_0, x_i)}{\sum_{i=1}^n K_\lambda(x_0, x_i)}
$$

수식 모양은 식 $\hat{f}(x) = \sum_{i=1}^n \hat{\alpha}_i K(x, x_i)$ 과 닮았지만, 여기서는 $\hat{\alpha}_i = y_i$ 에 해당하고 커널이 국소화(localization)와 매끄러움 정도($\lambda$)를 담당합니다.

실무에서는 가우시안 커널보다 유한한 지지집합을 갖는 최근접 이웃 커널을 선호합니다.
R의 `lowess` 평활기가 쓰는 **삼중 세제곱(tricube) 커널**은 $x_0$ 에서 $m$ 번째로 가까운 이웃까지의 거리 $d_{(m)}$ 을 기준으로 $u_i = \|x_0 - x_i\|_2 / d_{(m)}$ 을 정의하고 다음과 같이 가중치를 부여합니다.

$$
K_s(x_0, x_i) = \begin{cases} (1 - u_i^3)^3, & u_i \le 1 \\ 0, & u_i > 1 \end{cases}
$$

여기서 $s = m/n$ 을 스팬(span)이라고 합니다(원서 예시에서는 $s = 25\%$).
단순 가중 평균인 $\hat{f}_{\text{NW}}(x_0)$ 는 구간의 양 끝에서 한쪽 방향 이웃만 평균하기 때문에 **경계 편향(boundary bias)** 이 생깁니다.
**국소 선형 회귀(local linear regression)** 는 각 목표점 $x_0$ 마다 커널 가중 최소제곱 문제를 풀어 이 문제를 해결합니다.

$$
\left(\hat{\beta}_0(x_0), \hat{\beta}(x_0)\right) = \arg\min_{\beta_0, \beta} \sum_{i=1}^n K_s(x_0, x_i) (y_i - \beta_0 - x_i^\top \beta)^2
$$

적합값 $\hat{f}_{\text{LR}}(x_0) = \hat{\beta}_0(x_0) + x_0^\top \hat{\beta}(x_0)$ 는 1차 테일러 전개 수준에서 경계 편향을 정확히 제거합니다.
다만 이러한 메모리 기반 국소 방법은 커널 SVM과 마찬가지로 고차원에서는 최근접 이웃의 반경이 커져 국소성을 잃으므로 차원의 저주에 취약합니다.

## 이 장의 요약

| 개념 / 방법 | 핵심 수식 또는 원리 | 주요 특징과 한계 |
| --- | --- | --- |
| 최적 분리 초평면 | $\min \|\beta\|_2 \;\text{s.t.}\; y_i(\beta_0 + x_i^\top \beta) \ge 1$ | $\hat{\beta} = \sum_{i \in S} \hat{\alpha}_i x_i$. 분리 가능 데이터에서 로지스틱 회귀와 달리 해가 발산하지 않음 |
| 소프트 마진과 힌지 손실 | $\sum [1 - y_i f(x_i)]_+ + \lambda \|\beta\|_2^2$ | 여유 예산 $B$(또는 $\lambda$)로 마진 위반 허용. 모집단 최소해는 베이즈 분류기 |
| 커널 트릭과 RKHS | $K(x, z) = \langle h(x), h(z) \rangle$, $\hat{f}(x) = \sum \hat{\alpha}_i K(x, x_i)$ | 고차원 내적 계산 회피. 단백질 문자열 등 비벡터 데이터에도 적용 가능. $L_2$ 벌점 특성상 변수 희소성은 없음 |
| 커널 평활화와 국소 회귀 | $\hat{f}_{\text{NW}}$ 및 가중 최소제곱 $\hat{f}_{\text{LR}}(x_0)$ | 국소 선형 회귀는 1차 경계 편향을 제거하나 고차원에서는 차원의 저주로 성능 저하 |
