---
title: 6. 경험적 베이즈 (Empirical Bayes)
tags:
  - math
  - statistics
  - statistical-inference
  - empirical-bayes
  - robbins-formula
---

# 6. 경험적 베이즈 (Empirical Bayes)

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference: Algorithms, Evidence, and Data Science*, Cambridge University Press (2016), Chapter 6 (p. 75–90)
    - 핵심 주제: 로빈스 공식(Robbins' formula), 미발견 종 문제(missing-species problem), 모수적 경험적 베이즈($g$-모형화), 간접 증거(indirect evidence)

전통적인 빈도주의 추론은 각 사례를 독립된 개체로 취급합니다. 반면 베이즈 추론은 사전분포 $g(\theta)$를 가정하고 사후분포를 구합니다. 경험적 베이즈(Empirical Bayes)는 수많은 유사 사례에서 얻은 데이터를 모아 사전분포나 주변분포를 직접 추정합니다. 이 접근법은 주관적 사전분포 없이도 다른 사례의 간접 증거를 빌려 추정의 정확도를 높입니다.

<figure markdown>
![6장: 경험적 베이즈와 간접 증거의 결합](images/ch06-empirical-bayes-robbins.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 경험적 베이즈와 로빈스 공식의 구조.</span>

관측 데이터 $x_1, \dots, x_N$에서 주변 밀도 $f(x)$를 추정한 뒤 로빈스 공식에 대입하면 사전분포 $g(\theta)$를 명시하지 않고도 사후기댓값 $\hat{E}\{\theta \mid x\}$를 구할 수 있습니다.
</figcaption>
</figure>

---

## 6.1 로빈스 공식 (Robbins' Formula)

자동차 보험 청구 데이터(Carlin & Louis 1996)는 1년간 보험 가입자 $N = 9{,}461$명의 사고 청구 횟수 $x$를 기록합니다. 각 가입자의 사고 횟수 $x_k$가 고유 위험도 $\theta_k$를 모수로 갖는 푸아송 분포를 따른다고 가정합니다.

$$
x_k \sim \mathrm{Poi}(\theta_k), \qquad p_\theta(x) = \frac{e^{-\theta}\theta^x}{x!}
$$

가입자 전체의 위험도 $\theta_k$가 미지의 사전분포 $g(\theta)$에서 추출된다고 두면, 베이즈 정리에 따라 사후기댓값은 다음과 같습니다.

$$
E\{\theta \mid x\} = \frac{\int_0^\infty \theta p_\theta(x) g(\theta)\,d\theta}{\int_0^\infty p_\theta(x) g(\theta)\,d\theta} = \frac{(x+1)\int_0^\infty p_\theta(x+1)g(\theta)\,d\theta}{\int_0^\infty p_\theta(x)g(\theta)\,d\theta}
$$

분모는 관측값 $x$의 주변 밀도 $f(x) = \int_0^\infty p_\theta(x)g(\theta)\,d\theta$입니다. 따라서 $g(\theta)$를 몰라도 주변 밀도 $f(x)$만으로 사후기댓값을 표현할 수 있으며, 이를 <strong>로빈스 공식(Robbins' formula)</strong>이라 부릅니다.

$$
E\{\theta \mid x\} = (x + 1)\frac{f(x + 1)}{f(x)}
$$

??? note "수식 배경과 전개: 푸아송-베이즈 식에서 로빈스 공식 유도"

    - **기호와 배경**: $p_\theta(x) = \frac{e^{-\theta}\theta^x}{x!}$ 는 평균 사고 횟수가 $\theta$ 인 사람이 정확히 $x$ 번 사고를 낼 푸아송 확률입니다($x! = x \cdot (x-1) \cdots 2 \cdot 1$ 은 팩토리얼, $0! = 1$ 입니다). $g(\theta)$ 는 보험 가입자 전체에 위험도 $\theta$ 가 어떻게 퍼져 있는지 나타내는 미지의 사전 밀도이고, $\int_0^\infty \cdots\,d\theta$ 는 $0$ 이상의 모든 가능한 $\theta$ 값에 대해 합산하는 적분입니다. $f(x) = \int_0^\infty p_\theta(x)g(\theta)\,d\theta$ 는 "어떤 $\theta$ 에서 왔는지 가리지 않고 전체 가입자 중 $x$ 번 사고를 낼 비율"인 **주변 밀도**입니다.
    - **단계별 전개**:

    1. 베이즈 정리에 따라 $x$ 번 사고를 낸 가입자의 사후 밀도는 $g(\theta \mid x) = \frac{p_\theta(x)g(\theta)}{f(x)}$ 이므로, 사후 기댓값(평균 위험도)은 $\theta$ 에 사후 밀도를 곱해 적분한 값입니다.

    $$
    E\{\theta \mid x\} = \int_0^\infty \theta\, g(\theta \mid x)\,d\theta = \frac{\int_0^\infty \theta\, p_\theta(x) g(\theta)\,d\theta}{f(x)}
    $$

    2. 분자 적분 안의 $\theta\, p_\theta(x)$ 를 푸아송 식으로 펼쳐 봅니다. $\theta \cdot \theta^x = \theta^{x+1}$ 이고, 분모와 분자에 $(x+1)$ 을 똑같이 곱하면 $(x+1) \cdot x! = (x+1)!$ 이 되어 $x+1$ 의 푸아송 확률이 나타납니다.

    $$
    \theta\, p_\theta(x) = \theta \cdot \frac{e^{-\theta}\theta^x}{x!} = \frac{e^{-\theta}\theta^{x+1}}{x!} = (x + 1)\cdot \frac{e^{-\theta}\theta^{x+1}}{(x + 1)!} = (x + 1)\, p_\theta(x + 1)
    $$

    3. 상수 $(x + 1)$ 은 적분 기호 $\int_0^\infty$ 바깥으로 꺼낼 수 있습니다.

    $$
    \int_0^\infty \theta\, p_\theta(x) g(\theta)\,d\theta = (x + 1) \int_0^\infty p_\theta(x + 1) g(\theta)\,d\theta = (x + 1)\, f(x + 1)
    $$

    4. 이를 원래 분자 자리에 대입하면 미지의 사전 분포 $g(\theta)$ 가 적분과 함께 $f(x+1)$ 속으로 완전히 흡수되어 $E\{\theta \mid x\} = (x + 1)\frac{f(x + 1)}{f(x)}$ 를 얻습니다.
    5. **직관 한 줄**: 푸아송 분포에서는 $\theta$ 를 한 번 곱하는 대수적 연산이 곧 관측 횟수 $x$ 를 한 칸($x+1$) 올리는 효과가 되므로, 모르는 사전 분포 $g(\theta)$ 를 알지 못해도 이웃 칸의 빈도 비율 $y_{x+1}/y_x$ 만으로 베이즈 추정을 해낼 수 있습니다.

    - **관련 기초 문서**: [3. 베이즈 추론](03-bayesian-inference.md), [확률론](../probability/index.md), [21. 경험적 베이즈 추정 전략](21-empirical-bayes-strategies.md)

데이터에서 $x$번 청구한 가입자 수 $y_x$를 세면 비모수 경험적 추정량 $\hat{f}(x) = y_x / N$을 얻습니다. 이를 로빈스 공식에 대입한 비모수 추정량은 다음과 같습니다.

$$
\hat{E}\{\theta \mid x\} = (x + 1)\frac{y_{x+1}}{y_x}
$$

| 청구 횟수 $x$ | $0$ | $1$ | $2$ | $3$ | $4$ | $5$ | $6$ | $7$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 가입자 수 $y_x$ | $7{,}840$ | $1{,}317$ | $239$ | $42$ | $14$ | $4$ | $4$ | $1$ |
| 비모수 로빈스 $\hat{E}\{\theta \mid x\}$ | $0.168$ | $0.363$ | $0.527$ | $1.33$ | $1.43$ | $6.00$ | $1.25$ | — |
| 감마 사전분포 모수적 EB | $0.164$ | $0.398$ | $0.633$ | $0.87$ | $1.10$ | $1.34$ | $1.57$ | — |

비모수 로빈스 추정량은 데이터가 많은 $x = 0, 1, 2$ 구간에서 안정적입니다. 반면 $x = 5$에서는 표본 수 $y_5 = 4$가 작아 추정값이 $6.00$으로 튀는 불안정성을 보입니다.

이를 보완하기 위해 사전분포 $g(\theta)$를 형상 모수 $\nu$와 척도 모수 $\sigma$를 갖는 감마 분포로 모형화할 수 있습니다.

$$
g(\theta) = \frac{\theta^{\nu - 1} e^{-\theta / \sigma}}{\sigma^\nu \Gamma(\nu)}
$$

푸아송 분포와 감마 사전분포가 결합하면 주변 밀도 $f_{\nu, \sigma}(x)$는 음이항 분포가 됩니다. 여기서 $\gamma = \sigma / (1 + \sigma)$입니다.

$$
f_{\nu, \sigma}(x) = \frac{\gamma^{\nu + x} \Gamma(\nu + x)}{\sigma^\nu \Gamma(\nu) x!}
$$

??? note "수식 배경과 전개: 푸아송과 감마 사전분포의 결합(음이항 주변 밀도)"

    - **기호와 배경**: $\Gamma(\nu) = \int_0^\infty u^{\nu-1} e^{-u}\,du$ 는 자연수 팩토리얼을 실수로 확장한 **감마 함수**로, $\Gamma(\nu + 1) = \nu\Gamma(\nu)$ 라는 핵심 성질을 가집니다. $\nu > 0$ 는 감마 분포의 봉우리 모양을 정하는 형상 모수, $\sigma > 0$ 는 가로축 크기를 조절하는 척도 모수이며, $\gamma = \frac{\sigma}{1 + \sigma}$ 는 $0$ 과 $1$ 사이의 축소 비율입니다. 표본 수가 적은 꼬리 구간($x = 5, 6$)에서 비모수 로빈스 추정이 들쭉날쭉해지는 문제를 막기 위해 매끄러운 감마 사전 분포로 주변 밀도를 적분해 둡니다.
    - **단계별 전개**:

    1. 주변 밀도 $f_{\nu,\sigma}(x) = \int_0^\infty p_\theta(x) g(\theta)\,d\theta$ 에 푸아송 확률과 감마 밀도를 대입하고 $\theta$ 와 무관한 상수들을 적분 앞으로 뺍니다.

    $$
    f_{\nu, \sigma}(x) = \int_0^\infty \frac{e^{-\theta}\theta^x}{x!} \cdot \frac{\theta^{\nu - 1} e^{-\theta / \sigma}}{\sigma^\nu \Gamma(\nu)}\,d\theta = \frac{1}{\sigma^\nu \Gamma(\nu) x!} \int_0^\infty \theta^{\nu + x - 1} \exp\!\left( -\theta\left(1 + \frac{1}{\sigma}\right) \right) d\theta
    $$

    2. 지수의 계수를 $\gamma = \frac{\sigma}{1+\sigma}$ 로 쓰면 $1 + \frac{1}{\sigma} = \frac{1+\sigma}{\sigma} = \frac{1}{\gamma}$ 가 됩니다.

    3. 적분을 감마 함수 꼴 $\int_0^\infty u^{k-1}e^{-u}\,du = \Gamma(k)$ 로 맞추기 위해 $u = \frac{\theta}{\gamma}$ 로 치환합니다($\theta = \gamma u$, $d\theta = \gamma\,du$, 적분 구간은 그대로 $0$ 에서 $\infty$ 입니다).

    $$
    \int_0^\infty \theta^{\nu + x - 1} e^{-\theta/\gamma}\,d\theta = \int_0^\infty (\gamma u)^{\nu + x - 1} e^{-u} (\gamma\,du) = \gamma^{\nu + x} \int_0^\infty u^{\nu + x - 1} e^{-u}\,du = \gamma^{\nu + x}\Gamma(\nu + x)
    $$

    4. 앞의 상수 $\frac{1}{\sigma^\nu \Gamma(\nu) x!}$ 와 합치면 음이항 주변 밀도 $f_{\nu, \sigma}(x) = \frac{\gamma^{\nu + x} \Gamma(\nu + x)}{\sigma^\nu \Gamma(\nu) x!}$ 가 나옵니다.

    5. 참고로 이 식을 로빈스 공식 $(x+1)\frac{f_{\nu,\sigma}(x+1)}{f_{\nu,\sigma}(x)}$ 에 넣고 $\Gamma(\nu+x+1) = (\nu+x)\Gamma(\nu+x)$ 로 약분하면, 감마-푸아송 모형의 사후 기댓값이 $x$ 에 대해 깔끔한 직선 식 $(\nu + x)\gamma = (\nu + x)\frac{\sigma}{1+\sigma}$ 가 됨을 바로 확인할 수 있습니다.
    6. **직관 한 줄**: 감마 사전 분포와 푸아송 우도를 결합하면 적분이 감마 함수로 깨끗이 닫혀서, 표본이 드문 꼬리 영역에서도 매끄러운 직선 형태의 안정적인 사후 예측이 가능해집니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [3. 베이즈 추론](03-bayesian-inference.md), [확률론](../probability/index.md)

전체 데이터에서 $(\nu, \sigma)$의 최대우도추정량을 구해 대입하면, 오른쪽 꼬리에서도 단조롭고 매끄러운 사후기댓값($0.87, 1.10, 1.34, 1.57$)을 얻습니다.

---

## 6.2 미발견 종 문제 (The Missing-Species Problem)

생태학자 알렉산더 코벳(Alexander Corbet)은 말레이시아에서 2년 동안 나비를 채집하여 종별 관측 횟수 $y_x$를 정리했습니다. $1$번만 잡힌 종이 $y_1 = 118$종, $2$번 잡힌 종이 $y_2 = 74$종, $3$번 잡힌 종이 $y_3 = 44$종이었고 $24$번 잡힌 종도 $y_{24} = 3$종 있었습니다. 코벳은 피셔(R. A. Fisher)에게 "앞으로 $1$년(시간 비율 $t = 1/2$)을 더 채집하면 아직 보지 못한 새로운 나비 종을 몇 개나 더 발견할지" 물었습니다.

전체 $S$개 종 가운데 $k$번째 종이 기본 기간 동안 잡힌 횟수 $x_k \sim \mathrm{Poi}(\theta_k)$를 따르고, 추가 기간 $t$ 동안 잡히는 횟수 $x_k(t) \sim \mathrm{Poi}(\theta_k t)$가 서로 독립이라고 둡니다. 추가 기간 $t$에 처음 발견되는 새로운 종 수의 기댓값 $E(t)$는 다음과 같이 전개됩니다.

$$
E(t) = \sum_{k=1}^S e^{-\theta_k}\left(1 - e^{-\theta_k t}\right) = e_1 t - e_2 t^2 + e_3 t^3 - \cdots
$$

여기서 $e_x = E\{y_x\}$입니다. 따라서 굿–툴민(Good–Toulmin) 비모수 추정량과 근사 표준오차는 관측 빈도 $y_x$만으로 계산됩니다.

$$
\hat{E}(t) = y_1 t - y_2 t^2 + y_3 t^3 - \cdots, \qquad \widehat{\mathrm{sd}}(t) = \left(\sum_{x=1}^{24} y_x t^{2x}\right)^{1/2}
$$

??? note "수식 배경과 전개: 미발견 종 기대치의 테일러 급수 전개 (굿–툴민 공식)"

    - **기호와 배경**: $\sum_{k=1}^S$ 는 자연에 존재하는 전체 $S$ 개 종을 모두 더하라는 뜻입니다. $k$ 번째 종이 기존 기간에 한 번도 안 잡힐 푸아송 확률은 $p_{\theta_k}(0) = e^{-\theta_k}$ 이고, 추가 기간 $t$ 동안 적어도 한 번 이상 잡힐 여사건 확률은 $1 - e^{-\theta_k t}$ 입니다. 두 사건이 독립이므로 둘을 곱한 뒤 전체 종에 대해 합치면 "기존엔 $0$ 번, 추가 기간엔 $1$ 번 이상" 잡혀 새로 발견되는 종 수의 기댓값 $E(t)$ 가 됩니다. $e_x = E\{y_x\}$ 는 기존 기간에 정확히 $x$ 번 잡힌 종 수의 기댓값입니다.
    - **단계별 전개**:

    1. 지수 함수 테일러 전개 $e^{-z} = 1 - z + \frac{z^2}{2!} - \frac{z^3}{3!} + \cdots$ 에서 $1 - e^{-z}$ 를 구하면 부호가 번갈아 나오는 교대급수가 됩니다($z = \theta_k t$).

    $$
    1 - e^{-\theta_k t} = \theta_k t - \frac{(\theta_k t)^2}{2!} + \frac{(\theta_k t)^3}{3!} - \cdots = \sum_{x=1}^\infty (-1)^{x-1} \frac{\theta_k^x}{x!} t^x
    $$

    2. 양변에 $e^{-\theta_k}$ 를 곱하고 $k = 1, \dots, S$ 에 대해 모두 더한 뒤, 두 덧셈 $\sum_{k=1}^S$ 와 $\sum_{x=1}^\infty$ 의 순서를 바꿉니다.

    $$
    E(t) = \sum_{k=1}^S e^{-\theta_k} \sum_{x=1}^\infty (-1)^{x-1} \frac{\theta_k^x}{x!} t^x = \sum_{x=1}^\infty (-1)^{x-1} t^x \left( \sum_{k=1}^S \frac{e^{-\theta_k}\theta_k^x}{x!} \right)
    $$

    3. 괄호 안의 $\frac{e^{-\theta_k}\theta_k^x}{x!}$ 는 $k$ 번째 종이 기존 기간에 정확히 $x$ 번 잡힐 확률 $\Pr(x_k = x)$ 이므로, 모든 종에 대해 더하면 정확히 $x$ 번 잡힌 종 수의 기댓값 $e_x = E\{y_x\}$ 와 같습니다. 따라서 다음이 성립합니다.

    $$
    E(t) = e_1 t - e_2 t^2 + e_3 t^3 - \cdots
    $$

    4. 알 수 없는 $e_x$ 자리에 실제 관측된 종 수 $y_x$ 를 대입하면 $\hat{E}(t) = \sum_{x \ge 1} (-1)^{x-1} y_x t^x$ 가 됩니다.

    5. 또한 각 빈도 $y_x$ 를 근사적으로 서로 독립인 푸아송 변수(분산 $\approx$ 평균 $\approx y_x$)로 보면, 합 $\sum (-1)^{x-1} t^x y_x$ 의 분산은 계수의 제곱 $((-1)^{x-1} t^x)^2 = t^{2x}$ 이 곱해진 $\sum y_x t^{2x}$ 가 되어 표준오차 $\widehat{\mathrm{sd}}(t) = (\sum y_x t^{2x})^{1/2}$ 를 얻습니다. $t > 1$ 이면 $t^{2x}$ 가 기하급수적으로 커져서 추정이 폭주하게 됩니다.
    6. **직관 한 줄**: 아직 한 번도 못 본 종에 대한 직접 데이터는 없지만, $1$ 번·$2$ 번·$3$ 번 적게 잡힌 희귀종들의 비율($y_1, y_2, y_3, \dots$)을 교대급수로 조합해 미발견 종의 수를 역추산합니다.

    - **관련 기초 문서**: [실해석학 기초](../real-analysis/index.md), [확률론](../probability/index.md), [2. 빈도주의 추론](02-frequentist-inference.md)

코벳 데이터에서 $t = 0.5$(추가 1년)일 때 $\hat{E}(0.5) = 45.2 \pm 11.2$종을 얻습니다. $t = 1$일 때는 $75.0 \pm 22.4$종입니다. 다만 교대급수의 특성 때문에 $t > 1$ 구간으로 외삽하면 표준오차가 급격히 커져 비모수 추정이 무너집니다. 피셔는 감마 사전분포를 가정한 모수적 모형으로 이를 해결했습니다.

$$
E(t) = \frac{e_1}{\gamma \nu}\left\{1 - (1 + \gamma t)^{-\nu}\right\}, \qquad \gamma = \frac{\sigma}{1 + \sigma}
$$

코벳 데이터에 감마 모형을 적합하면 $\hat{\nu} = 0.104$, $\hat{\sigma} = 89.79$를 얻으며, $t = 2, 4, 8$에 대한 예측치는 각각 $123, 176, 233$종으로 안정적입니다.

같은 모형은 셰익스피어의 어휘 규모 추정(Efron & Thisted 1976)에도 적용됩니다. 셰익스피어 전집의 총 단어 수는 $N = 884{,}647$개이고 고유 단어 수는 $31{,}534$개입니다. 이 중 1번만 등장한 단어는 $y_1 = 14{,}376$개, 2번은 $y_2 = 4{,}343$개, 3번은 $y_3 = 2{,}292$개입니다. 전집과 같은 분량($t = 1$)의 작품이 추가로 발견된다면 새 단어는 $11{,}430 \pm 178$개 등장할 것으로 예측됩니다. 선형계획법으로 구한 미발견 어휘 수의 하한은 $35{,}000$개 이상입니다. 또한 아직 보지 못한 단어들이 전체 어휘 빈도에서 차지하는 미발견 질량(missing mass) 추정치는 $\hat{M} = y_1 / N = 14{,}376 / 884{,}647 = 0.016$입니다. 실제로 1985년에 429단어 분량의 미발견 시 *Shall I die?*($t = 429 / 884{,}647 = 4.85 \times 10^{-4}$)가 발견되었을 때, 모형의 예측치는 $6.97$개였고 실제 새 단어 수는 $9$개였습니다.

---

## 6.3 의학 사례: 림프절 전이 연구 (A Medical Example)

외과 수술 환자 $N = 844$명을 대상으로 절제한 림프절 수 $n_k$(최소 1개, 최대 69개, 평균 19개, 표준편차 11개)와 양성 판정 수 $x_k$를 조사한 데이터(Gholami et al. 2015)입니다. 각 환자의 양성 비율 $p_k = x_k / n_k$를 구하면 844명 가운데 340명($40\%$)이 $p_k = 0$입니다.

환자 $k$의 실제 전이 확률을 $\theta_k$로 두면 $x_k \sim \mathrm{Bi}(n_k, \theta_k)$입니다. 사전분포 $g(\theta)$를 직접 추정하는 $g$-모형화($g$-modeling)를 위해 4차 다항식 기반 지수족 밀도를 설정합니다.

$$
\log\{g_\alpha(\theta)\} = a_0 + \sum_{j=1}^4 \alpha_j \theta^j
$$

각 관측값 $x_k$의 주변 확률은 사전분포 $g_\alpha(\theta)$에 대한 적분으로 계산됩니다.

$$
f_\alpha(x_k) = \int_0^1 \binom{n_k}{x_k} \theta^{x_k}(1 - \theta)^{n_k - x_k} g_\alpha(\theta)\,d\theta
$$

??? note "수식 배경과 전개: g-모형화의 지수족 사전분포와 주변우도 적분"

    - **기호와 배경**: $\binom{n_k}{x_k} = \frac{n_k!}{x_k!(n_k - x_k)!}$ 는 $n_k$ 개의 림프절 중 $x_k$ 개를 고르는 경우의 수(이항계수)이며, $\binom{n_k}{x_k}\theta^{x_k}(1-\theta)^{n_k-x_k}$ 는 전이 확률이 $\theta$ 인 환자 $k$ 에서 정확히 $x_k$ 개가 양성일 이항 확률입니다. $\sum_{j=1}^4 \alpha_j \theta^j = \alpha_1 \theta + \alpha_2 \theta^2 + \alpha_3 \theta^3 + \alpha_4 \theta^4$ 는 4차 다항식이고, $\int_0^1 \cdots\,d\theta$ 는 확률 $\theta$ 가 가질 수 있는 $0$ 부터 $1$ 까지의 모든 구간을 적분하라는 뜻입니다. 로빈스 공식처럼 주변 분포 $f(x)$ 를 직접 추정하는($f$-모형화) 대신, 숨겨진 사전 분포 $g(\theta)$ 의 모양 자체를 모수 $\alpha = (\alpha_1, \dots, \alpha_4)$ 로 매개변수화하여 데이터에서 역추적하는 접근을 **$g$-모형화**($g$-modeling)라 부릅니다.
    - **단계별 전개**:

    1. 로그 사전 밀도 $\log\{g_\alpha(\theta)\} = a_0 + \sum_{j=1}^4 \alpha_j \theta^j$ 의 양변에 지수 함수를 취하면 $g_\alpha(\theta) = e^{a_0} \exp\!\left(\sum_{j=1}^4 \alpha_j \theta^j\right)$ 입니다.

    2. 확률 밀도 함수의 전체 면적은 $1$ 이어야 하므로 $\int_0^1 g_\alpha(\theta)\,d\theta = 1$ 조건을 적용하면 상수 $a_0$ 는 자유롭게 정하는 값이 아니라 $\alpha$ 로부터 자동으로 결정되는 정규화 상수(5장 지수족의 $-\psi(\alpha)$)임을 알 수 있습니다.

    $$
    e^{-a_0} = \int_0^1 \exp\!\left(\sum_{j=1}^4 \alpha_j \theta^j\right) d\theta \quad \Longrightarrow \quad a_0 = -\log \int_0^1 \exp\!\left(\sum_{j=1}^4 \alpha_j \theta^j\right) d\theta
    $$

    3. 환자 $k$ 의 실제 전이 확률 $\theta_k$ 는 관측할 수 없으므로, 가능한 모든 $\theta \in [0, 1]$ 에 대해 이항 확률 $p_\theta(x_k)$ 와 사전 밀도 $g_\alpha(\theta)$ 를 곱해 적분(전체 확률의 법칙)하면 관측값 $x_k$ 만의 주변 확률 $f_\alpha(x_k)$ 를 얻습니다.

    4. $N = 844$ 명의 환자가 서로 독립이므로 전체 데이터의 결합 주변 우도는 각 환자 확률의 곱 $\prod_{k=1}^N f_\alpha(x_k)$ 이며, 로그를 취해 곱을 합으로 바꾼 로그 주변 우도 $\sum_{k=1}^N \log f_\alpha(x_k)$ 를 수치 최적화로 최대화하여 $\hat{\alpha}$ 를 찾습니다.

    5. 구한 사전 분포 $\hat{g}(\theta) = g_{\hat{\alpha}}(\theta)$ 를 다시 베이즈 정리에 넣으면 개별 환자 $(x_k, n_k)$ 의 사후 밀도 $\hat{g}(\theta \mid x_k, n_k) \propto \theta^{x_k}(1-\theta)^{n_k-x_k} \hat{g}(\theta)$ 를 바로 계산할 수 있습니다.
    6. **직관 한 줄**: $g$-모형화는 수많은 환자의 이항 관측 결과들을 한데 모아, 그 배후에 숨어 있던 모집단 전체의 실제 전이 확률 분포 $g(\theta)$ 를 4차 다항식 지수족으로 복원하는 방법입니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [4. 피셔 추론과 최대 우도 추정](04-fisherian-mle.md), [21. 경험적 베이즈 추정 전략](21-empirical-bayes-strategies.md)

로그주변우도 $\sum_{k=1}^N \log f_\alpha(x_k)$를 최대화하여 모수 $\hat{\alpha}$를 구합니다. 추정된 사전분포 $\hat{g}(\theta)$는 실제 전이 확률이 극도로 낮은 환자($\Pr\{\theta_k \le 0.01\} = 0.12$)가 관측 비율 $p_k < 0.01$($38\%$)보다 훨씬 적음을 보여 줍니다. 전체 환자의 $59\%$는 $\theta \le 0.20$ 구간에 속하고, $7\%$는 $\theta \ge 0.80$ 구간에 속합니다. 이 사전분포를 결합하면 $(x_k = 7, n_k = 32)$, $(3, 6)$, $(17, 18)$ 같은 개별 환자의 사후밀도 $\hat{g}(\theta \mid x_k, n_k)$를 구할 수 있습니다.

---

## 6.4 간접 증거 1 (Indirect Evidence 1)

빈도주의 추론은 해당 사례 자체의 관측치만 쓰는 <strong>직접 증거(direct evidence)</strong>를 원칙으로 합니다. 반면 베이즈 추론은 사전지식이라는 <strong>간접 증거(indirect evidence)</strong>를 결합합니다. 경험적 베이즈는 수많은 유사 사례 데이터에서 사전분포나 주변분포를 학습하여 간접 증거를 데이터에 기반해 구성합니다.

림프절 연구에서 $n_k = 6$개 중 $x_k = 3$개가 양성인 환자를 예로 듭니다. 직접 증거인 표본 비율은 $\hat{\theta} = 3 / 6 = 0.50$입니다. 그러나 844명의 경험적 사전분포 $\hat{g}(\theta)$가 $0$ 근처에 몰려 있으므로 경험적 베이즈 사후평균은 $\hat{\theta}^{\text{EB}} = 0.446$으로 전체 평균 쪽으로 수축합니다. 다른 환자들의 데이터가 이 환자의 추정에 간접 증거로 작용한 결과입니다.

---

## 이 장의 요약

| 구분 | 핵심 내용 | 대표 수식 및 수치 |
| :--- | :--- | :--- |
| **로빈스 공식** | 사전분포 $g(\theta)$ 없이 주변 밀도 $f(x)$만으로 사후기댓값 계산 | $E\{\theta \mid x\} = (x+1)f(x+1)/f(x)$ (보험 $N=9{,}461$) |
| **미발견 종 문제** | 추가 채집 기간 $t$ 동안 발견될 새 종 수 예측 | $\hat{E}(t) = \sum (-1)^{x-1} y_x t^x$ (나비, 셰익스피어) |
| **$g$-모형화** | 지수족 사전분포 $g_\alpha(\theta)$를 주변우도 최대화로 직접 추정 | $\log g_\alpha(\theta) = a_0 + \sum_{j=1}^4 \alpha_j \theta^j$ (림프절 $N=844$) |
| **간접 증거** | 유사 사례의 정보를 빌려 개별 추정치를 수축 | $(3, 6)$ 환자: $\hat{\theta}=0.50 \to \hat{\theta}^{\text{EB}}=0.446$ |

6장에서는 수많은 병렬 사례에서 사전분포를 학습하는 경험적 베이즈 접근법을 살펴보았습니다. 7장에서는 이러한 수축 원리가 정규모형과 다중회귀에서 어떻게 **제임스–스타인 추정량**과 **리지 회귀**로 정식화되는지 확인합니다.
