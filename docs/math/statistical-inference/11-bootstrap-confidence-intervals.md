---
title: 부트스트랩 신뢰 구간
tags:
  - math
  - statistical-inference
  - bootstrap
  - confidence-intervals
  - bca
---

# 11. 부트스트랩 신뢰 구간

10장은 부트스트랩으로 표준 오차를 추정하는 방법을 다루었습니다.
이 장은 한 걸음 더 나아가 모수 $\theta$ 에 대한 **신뢰 구간**(confidence interval)을 부트스트랩으로 자동 계산하는 방법을 다룹니다.

표준 신뢰 구간 $\hat{\theta} \pm 1.96\,\widehat{\mathrm{se}}$ 는 실무에서 널리 쓰이지만 $\hat{\theta}$ 를 중심으로 대칭이라는 한계가 있습니다.
예를 들어 포아송 모형 $\hat{\theta} \sim \mathrm{Poi}(\theta)$ 에서 $\hat{\theta} = 10$ 을 관측하면, $\widehat{\mathrm{se}} = \hat{\theta}^{1/2}$ 를 쓴 표준 95% 구간은 $(3.8, 16.2)$ 입니다.
그러나 정확한 95% 신뢰 구간은 $(5.1, 17.8)$ 로 오른쪽으로 더 깁니다.
포아송 분포는 $\theta$ 가 커질수록 분산도 커지기 때문입니다.
이 장은 이런 비대칭성과 비선형성을 수학적 공식 유도 없이 컴퓨터 계산으로 포착하는 부트스트랩 신뢰 구간 이론을 정리합니다.

!!! info "원문과 자료"

    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 11: Bootstrap Confidence Intervals (p. 181–207)

## 11.1 단일 모수 문제와 네이만 구성

3장의 학생 성적 데이터($n = 22$)에서 역학 점수 $m_i$ 와 벡터 점수 $v_i$ 사이의 표본 상관계수는 $\hat{\theta} = 0.498$ 입니다.
이변량 정규 모형을 가정하면 참 상관계수 $\theta$ 가 주어졌을 때 표본 상관계수의 밀도 $f_\theta(\hat{\theta})$ 를 알 수 있습니다.

**네이만 구성**(Neyman's construction)은 단일 모수 밀도족 $f_\theta(\hat{\theta})$ 에서 정확한 신뢰 구간 $[\hat{\theta}_{\mathrm{lo}}, \hat{\theta}_{\mathrm{up}}]$ 를 구하는 고전 빈도주의 기법입니다.
상한과 하한은 관측치 $\hat{\theta} = 0.498$ 에서 양쪽 꼬리 확률이 $0.025$ 가 되도록 다음 식을 수치적으로 풀어 정합니다.

$$
\int_{\hat{\theta}}^{1} f_{\hat{\theta}_{\mathrm{lo}}}(r)\,dr = 0.025, \qquad \int_{-1}^{\hat{\theta}} f_{\hat{\theta}_{\mathrm{up}}}(r)\,dr = 0.025
$$

학생 성적 데이터에서 이 식의 해는 $\hat{\theta}_{\mathrm{lo}} = 0.093$, $\hat{\theta}_{\mathrm{up}} = 0.751$ 입니다.
이 구간은 참값 $\theta$ 가 무엇이든 $0.95$ 확률로 $\theta$ 를 포함합니다.

??? note "수식 배경과 전개: 네이만 구성이 왜 항상 $95\%$ 피복 확률을 보장할까?"

    **기호와 배경**

    모수 $\theta$ 마다 표본 통계량 $\hat{\theta}$ 의 분포 모양이 비대칭으로 바뀌더라도, 각 끝점을 양쪽 꼬리 확률 $0.025$ 경계로 잡으면 참값 $\theta$ 가 어디에 있든 정확히 $95\%$ 확률로 포함됩니다.

    - $\theta$: 우리가 찾고 싶은 진짜 상관계수(고정된 미지의 상수)입니다.
    - $\hat{\theta}$: 표본에서 계산한 상관계수로, 표본을 다시 뽑을 때마다 달라지는 확률변수입니다.
    - $f_\theta(r)$: 참값이 $\theta$ 일 때 표본 상관계수 $r$ 이 나타날 확률밀도함수입니다.
    - $\int_a^b f_\theta(r)\,dr$: $r$ 이 $a$ 에서 $b$ 사이에 떨어질 확률(곡선 아래 면적)입니다.
    - $\hat{\theta}_{\mathrm{lo}},\, \hat{\theta}_{\mathrm{up}}$: 관측치 $\hat{\theta}$ 로부터 계산한 신뢰 구간의 하한과 상한입니다.
    - $P_\theta(\cdot)$: 참값이 $\theta$ 일 때 괄호 안의 사건이 일어날 확률입니다.

    **단계별 전개**

    임의의 참값 $\theta$ 에 대해, 분포 $f_\theta$ 의 아래쪽 $2.5\%$ 경계값을 $q_{0.025}(\theta)$, 위쪽 $2.5\%$ 경계값을 $q_{0.975}(\theta)$ 라 합시다. 즉 다음 식이 성립합니다.

    $$
    \int_{-1}^{q_{0.025}(\theta)} f_\theta(r)\,dr = 0.025, \qquad \int_{q_{0.975}(\theta)}^{1} f_\theta(r)\,dr = 0.025
    $$

    참값 $\theta$ 가 커질수록 표본 상관계수 $\hat{\theta}$ 의 분포도 오른쪽으로 이동하므로, 경계값 함수 $q_{0.025}(\theta)$ 와 $q_{0.975}(\theta)$ 는 $\theta$ 에 대해 단조 증가합니다. 네이만 구성의 첫 번째 식 $\int_{\hat{\theta}}^{1} f_{\hat{\theta}_{\mathrm{lo}}}(r)\,dr = 0.025$ 는 $\hat{\theta}$ 가 바로 $q_{0.975}(\hat{\theta}_{\mathrm{lo}})$ 임을 뜻합니다. 단조 증가성 때문에 다음 동치 관계가 성립합니다.

    $$
    \theta < \hat{\theta}_{\mathrm{lo}} \iff q_{0.975}(\theta) < q_{0.975}(\hat{\theta}_{\mathrm{lo}}) = \hat{\theta}
    $$

    마찬가지로 두 번째 식 $\int_{-1}^{\hat{\theta}} f_{\hat{\theta}_{\mathrm{up}}}(r)\,dr = 0.025$ 는 $\hat{\theta} = q_{0.025}(\hat{\theta}_{\mathrm{up}})$ 임을 뜻하므로 다음이 성립합니다.

    $$
    \theta > \hat{\theta}_{\mathrm{up}} \iff q_{0.025}(\theta) > q_{0.025}(\hat{\theta}_{\mathrm{up}}) = \hat{\theta}
    $$

    따라서 참값 $\theta$ 가 구간 $[\hat{\theta}_{\mathrm{lo}}, \hat{\theta}_{\mathrm{up}}]$ 밖으로 벗어날 확률은 두 꼬리 확률의 합과 같습니다.

    $$
    P_\theta(\theta < \hat{\theta}_{\mathrm{lo}}) + P_\theta(\theta > \hat{\theta}_{\mathrm{up}}) = P_\theta\big(\hat{\theta} > q_{0.975}(\theta)\big) + P_\theta\big(\hat{\theta} < q_{0.025}(\theta)\big) = 0.025 + 0.025 = 0.05
    $$

    전체 확률 $1$ 에서 벗어날 확률 $0.05$ 를 빼면, 참값이 무엇이든 $P_\theta(\hat{\theta}_{\mathrm{lo}} \le \theta \le \hat{\theta}_{\mathrm{up}}) = 1 - 0.05 = 0.95$ 가 보장됩니다. 또한 단조 증가 변환 $m$ 은 부등호 방향을 그대로 유지하므로 $\hat{\theta}_{\mathrm{lo}} \le \theta \le \hat{\theta}_{\mathrm{up}} \iff m(\hat{\theta}_{\mathrm{lo}}) \le m(\theta) \le m(\hat{\theta}_{\mathrm{up}})$ 가 되어 변환 불변성이 자동으로 성립합니다.

    한 줄 직관: **관측치 $\hat{\theta}$ 를 기준으로 '그보다 오른쪽/왼쪽 꼬리가 $2.5\%$ 가 되는 극단 모수 경계'를 찾으면, 거꾸로 참모수가 그 사이에 들어올 확률이 정확히 $95\%$ 가 됩니다.**

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [확률론 기초](../probability/index.md)

네이만 신뢰 구간은 **변환 불변성**(transformation invariance)을 만족합니다.
단조 증가 변환 $\phi = m(\theta)$ 와 $\hat{\phi} = m(\hat{\theta})$ 에 대해 $\theta$ 의 신뢰 구간 $C(\hat{\theta})$ 의 양 끝점을 변환하면 그대로 $\phi$ 의 신뢰 구간이 됩니다.
예컨대 포아송 예시에서 $\phi = \log\theta$ 의 95% 신뢰 구간은 $(\log 5.1, \log 17.8) = (1.63, 2.88)$ 입니다.

피셔(Fisher)는 1915년에 상관계수 밀도를 계산하기 어려웠던 시대적 제약 때문에 다음 변환을 제안했습니다.

$$
\phi = m(\theta) = \frac{1}{2}\log\left(\frac{1 + \theta}{1 - \theta}\right), \qquad \hat{\phi} \dot{\sim} \mathcal{N}\!\left(\phi, \frac{1}{n - 3}\right)
$$

학생 성적 데이터($n = 22$)에서는 $\hat{\phi} = 0.546$, 표준 편차 $1/\sqrt{19} = 0.229$ 입니다.
이 변환 척도에서는 단순 정규 구간 $\hat{\phi} \pm 1.96/\sqrt{n - 3}$ 이 네이만 구성과 거의 일치하며, 역변환 $\theta = (e^{2\phi} - 1)/(e^{2\phi} + 1)$ 으로 원래 척도의 구간을 얻습니다.

<figure markdown>
![네이만 신뢰 구간과 BCa 보정](images/ch11-neyman-bca.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 네이만 신뢰 구간 구성과 BCa 보정</span>

왼쪽은 관측치 $\hat{\theta}$ 에 대해 양쪽 꼬리 확률이 $0.025$ 가 되는 모수 구간을 찾는 네이만 구성을 나타냅니다.
오른쪽은 비대칭 부트스트랩 분포에서 단순 백분위수 구간과 편향 $z_0$, 가속도 $a$ 를 반영한 BCa 보정 구간의 차이를 보여 줍니다.
</figcaption>
</figure>

## 11.2 백분위수 방법

**백분위수 방법**(percentile method)은 모수적 또는 비모수적 부트스트랩 반복 표본 $\hat{\theta}^{*1}, \hat{\theta}^{*2}, \ldots, \hat{\theta}^{*B}$ 의 경험적 누적 분포 함수 $\hat{G}(t) = \#\{\hat{\theta}^{*b} \le t\}/B$ 를 직접 사용합니다.
$\alpha$ 분위수 $\hat{\theta}_{\%\mathrm{ile}}[\alpha]$ 는 다음과 같이 정의합니다.

$$
\hat{\theta}_{\%\mathrm{ile}}[\alpha] = \hat{G}^{-1}(\alpha)
$$

중앙 95% 백분위수 신뢰 구간은 $[\hat{\theta}_{\%\mathrm{ile}}[0.025],\, \hat{\theta}_{\%\mathrm{ile}}[0.975]]$ 입니다.
학생 성적 상관계수에 $B = 2000$ 비모수 부트스트랩을 적용하면 부트스트랩 히스토그램이 왼쪽으로 긴 꼬리를 가지며, 95% 백분위수 구간은 $(0.118, 0.758)$ 입니다.

백분위수 방법은 표준 구간 $\hat{\theta} \pm 1.96\,\widehat{\mathrm{se}}$ 와 달리 **변환 불변성**을 만족합니다.
만약 $\hat{\phi} = m(\hat{\theta}) \sim \mathcal{N}(\phi, \sigma^2)$ 로 일정한 분산을 갖는 정규 분포로 바꾸는 단조 변환 $m(\cdot)$ 이 존재한다면, 백분위수 방법은 변환 $m$ 을 직접 알지 못해도 $\phi$ 척도에서 피셔의 정확한 구간을 만들고 역변환을 통해 $\theta$ 의 정확한 구간을 자동으로 산출합니다.

??? note "수식 배경과 전개: 백분위수 방법이 알 수 없는 변환 $m(\cdot)$ 을 자동으로 복원하는 이유"

    **기호와 배경**

    원래 척도 $\theta$ 에서는 분포가 심하게 비대칭이더라도, 어딘가에 분포를 예쁜 종 모양 정규분포로 펴 주는 변환 $m$ 이 존재하기만 하면 부트스트랩 백분위수가 그 변환과 역변환을 저절로 대신해 줍니다.

    - $\hat{G}(t) = \#\{\hat{\theta}^{*b} \le t\}/B$: $B$ 개의 부트스트랩 복제 중 $t$ 이하인 값의 비율(경험적 누적분포함수)입니다.
    - $\hat{G}^{-1}(\alpha)$: 하위 $\alpha$ 비율($100\alpha\%$)에 해당하는 경계값(분위수)입니다.
    - $m(\cdot)$: 순서를 뒤집지 않고 1대1로 늘리거나 줄이는 단조 증가 변환 함수입니다.
    - $\phi = m(\theta),\, \hat{\phi} = m(\hat{\theta}),\, \hat{\phi}^* = m(\hat{\theta}^*)$: 변환된 척도에서의 모수, 추정량, 부트스트랩 추정량입니다.
    - $z^{(\alpha)} = \Phi^{-1}(\alpha)$: 표준정규분포 $\mathcal{N}(0, 1)$ 에서 왼쪽 넓이가 $\alpha$ 가 되는 지점입니다(예: $z^{(0.975)} = 1.96$, $z^{(0.025)} = -1.96$).

    **단계별 전개**

    가정에 따라 변환된 척도에서는 $\hat{\phi} \sim \mathcal{N}(\phi, \sigma^2)$ 가 성립하고, 부트스트랩 세계에서도 같은 분포 형태 $\hat{\phi}^* \sim \mathcal{N}(\hat{\phi}, \sigma^2)$ 를 따릅니다. 먼저 $\phi$ 에 대한 이상적인 $95\%$ 정규 신뢰 구간을 적으면 중심 $\hat{\phi}$ 에서 좌우 대칭인 다음 구간이 됩니다.

    $$
    \big[\hat{\phi} + z^{(0.025)}\sigma,\;\; \hat{\phi} + z^{(0.975)}\sigma\big] = \big[\hat{\phi} - 1.96\sigma,\;\; \hat{\phi} + 1.96\sigma\big]
    $$

    한편 $\hat{\phi}^* \sim \mathcal{N}(\hat{\phi}, \sigma^2)$ 의 $\alpha$ 분위수 $\hat{\phi}^*[\alpha]$ 를 구해 보면, 대칭 정규분포의 성질에 의해 정확히 같은 값이 나옵니다.

    $$
    \hat{\phi}^*[\alpha] = \hat{\phi} + z^{(\alpha)}\sigma
    $$

    이제 핵심 단계입니다. $m$ 은 단조 증가 함수이므로 원소들의 크기 순서가 전혀 바뀌지 않습니다. 따라서 $\hat{\theta}^* \le t$ 인 비율과 $m(\hat{\theta}^*) \le m(t)$ 인 비율이 완벽히 같으며, 이는 $\alpha$ 분위수에도 그대로 적용됩니다.

    $$
    m\big(\hat{\theta}_{\%\mathrm{ile}}[\alpha]\big) = \hat{\phi}^*[\alpha] = \hat{\phi} + z^{(\alpha)}\sigma
    $$

    양변에 역변환 $m^{-1}$ 을 씌우면 백분위수 끝점의 정체가 드러납니다.

    $$
    \hat{\theta}_{\%\mathrm{ile}}[\alpha] = m^{-1}\big(\hat{\phi} + z^{(\alpha)}\sigma\big)
    $$

    이 식의 오른쪽은 $\phi$ 척도에서 구한 정확한 신뢰 구간 끝점을 원래 척도 $\theta$ 로 되돌린 결과와 정확히 같습니다. 우리는 함수 $m$ 의 공식을 전혀 몰라도, 단지 부트스트랩 표본 $\hat{\theta}^{*b}$ 를 크기순으로 정렬해 $\alpha$ 분위수를 읽기만 하면 됩니다.

    한 줄 직관: **단조 변환은 크기 순서를 보존하므로, 원래 척도에서 분위수를 자르는 것은 숨은 정규 척도에서 대칭 구간을 잘라 역변환하는 것과 완전히 같습니다.**

    - **관련 기초 문서**: [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md), [확률론 기초](../probability/index.md)

부트스트랩 표본 크기 $B$ 는 표준 오차 추정($B \le 200$)과 달리 꼬리 분위수를 안정적으로 잡기 위해 $B = 2000$ 이상이 필요합니다.

## 11.3 편향 보정 신뢰 구간 (BC)

백분위수 방법의 이상적 조건 $\hat{\phi}^* \sim \mathcal{N}(\hat{\phi}, \sigma^2)$ 는 $\hat{\theta}$ 가 중앙값 비편향(median unbiased)임을 전제합니다.
그러나 학생 성적 데이터의 모수적 부트스트랩에서는 $\int_{-\infty}^{0.498} f_{0.498}(\hat{\theta}^*)\,d\hat{\theta}^* = 0.478$ 로 $0.50$ 보다 작습니다.
이는 $\hat{\theta}^*$ 가 $\hat{\theta}$ 보다 위쪽으로 편향되어 있음을 뜻합니다.

**편향 보정 백분위수 방법**(BC, bias-corrected)은 관측치 $\hat{\theta}$ 보다 작은 부트스트랩 비율 $p_0$ 로부터 편향 보정 상수 $z_0$ 를 정의합니다.

$$
p_0 = \frac{\#\{\hat{\theta}^{*b} \le \hat{\theta}\}}{B}, \qquad z_0 = \Phi^{-1}(p_0)
$$

여기서 $\Phi$ 는 표준 정규 누적 분포 함수입니다.
BC 방법의 $\alpha$ 수준 신뢰 한계는 다음과 같습니다.

$$
\hat{\theta}_{\mathrm{BC}}[\alpha] = \hat{G}^{-1}\!\Big(\Phi\big(2z_0 + z^{(\alpha)}\big)\Big), \qquad z^{(\alpha)} = \Phi^{-1}(\alpha)
$$

$p_0 = 0.50$ 이면 $z_0 = 0$ 이 되어 백분위수 방법과 같아집니다.
학생 성적 상관계수의 모수적 부트스트랩에서는 $p_0 = 0.478$ 이므로 $z_0 = -0.055$ 이며, 구간 끝점이 아래로 보정됩니다.
이 방법은 변환된 척도에서 $\hat{\phi} \sim \mathcal{N}(\phi - z_0 \sigma, \sigma^2)$ 이 성립하는 단조 변환 $m(\cdot)$ 이 존재할 때 정확한 피복 확률을 제공합니다.

??? note "수식 배경과 전개: BC 공식 $\Phi(2z_0 + z^{(\alpha)})$ 에서 왜 $z_0$ 에 $2$ 를 곱할까?"

    **기호와 배경**

    추정량 $\hat{\theta}$ 가 참값 $\theta$ 보다 한쪽으로 치우쳐 있을 때, 부트스트랩 표본 $\hat{\theta}^*$ 역시 $\hat{\theta}$ 보다 같은 방향으로 한 번 더 치우치게 됩니다. BC 공식의 $2z_0$ 는 이 두 번의 치우침을 한꺼번에 상쇄하는 항입니다.

    - $p_0$: 부트스트랩 값 $\hat{\theta}^{*b}$ 들이 원래 관측치 $\hat{\theta}$ 이하로 떨어진 비율입니다.
    - $\Phi(z)$: 표준정규분포 $\mathcal{N}(0, 1)$ 에서 $z$ 이하의 누적 확률($P(Z \le z)$)입니다.
    - $\Phi^{-1}(p)$: $\Phi$ 의 역함수로, 왼쪽 넓이가 $p$ 가 되는 표준정규 $z$-점수입니다.
    - $z_0 = \Phi^{-1}(p_0)$: 중앙값 편향의 크기를 표준정규 단위로 잰 상수입니다($p_0 = 0.5$ 이면 $z_0 = 0$).
    - $z^{(\alpha)} = \Phi^{-1}(\alpha)$: 목표 수준 $\alpha$ 에 해당하는 표준정규 분위수입니다.

    **단계별 전개**

    단조 변환 $\phi = m(\theta)$ 후 $\hat{\phi} \sim \mathcal{N}(\phi - z_0\sigma, \sigma^2)$ 이고, 부트스트랩 세계에서도 같은 편향 구조 $\hat{\phi}^* \sim \mathcal{N}(\hat{\phi} - z_0\sigma, \sigma^2)$ 가 성립한다고 둡시다. 먼저 $z_0$ 가 왜 $\Phi^{-1}(p_0)$ 와 같은지 확인합니다. $Z^* = \frac{\hat{\phi}^* - (\hat{\phi} - z_0\sigma)}{\sigma} \sim \mathcal{N}(0, 1)$ 이므로 다음이 성립합니다.

    $$
    p_0 = P(\hat{\theta}^* \le \hat{\theta}) = P(\hat{\phi}^* \le \hat{\phi}) = P\left(Z^* \le \frac{\hat{\phi} - (\hat{\phi} - z_0\sigma)}{\sigma}\right) = P(Z^* \le z_0) = \Phi(z_0)
    $$

    양변에 $\Phi^{-1}$ 을 적용하면 $z_0 = \Phi^{-1}(p_0)$ 를 얻습니다. 예를 들어 $p_0 = 0.478 < 0.5$ 이면 $z_0 = -0.055 < 0$ 이고, 이때 $\hat{\phi}$ 의 평균 $\phi - z_0\sigma = \phi + 0.055\sigma$ 는 참값 $\phi$ 보다 위쪽에 있습니다.

    이제 $\phi$ 척도에서 진짜 $\alpha$ 수준 신뢰 끝점 $\phi[\alpha]$ 를 구합시다. $\hat{\phi} = \phi - z_0\sigma + \sigma Z$ ($Z \sim \mathcal{N}(0, 1)$) 를 $\phi$ 에 대해 풀면 $\phi = \hat{\phi} + z_0\sigma - \sigma Z$ 입니다. 따라서 첫 번째 편향 $+z_0\sigma$ 를 보정한 정확한 끝점은 다음과 같습니다.

    $$
    \phi[\alpha] = \hat{\phi} + (z_0 + z^{(\alpha)})\sigma
    $$

    실제로 $P(\phi \le \phi[\alpha]) = P(\hat{\phi} + z_0\sigma - \sigma Z \le \hat{\phi} + z_0\sigma + z^{(\alpha)}\sigma) = P(-Z \le z^{(\alpha)}) = \Phi(z^{(\alpha)}) = \alpha$ 가 정확히 성립합니다.

    그런데 우리는 $\hat{\phi}$ 자체가 아니라 부트스트랩 분포 $\hat{\phi}^* \sim \mathcal{N}(\hat{\phi} - z_0\sigma, \sigma^2)$ 에서 분위수를 뽑아야 합니다. $\hat{\phi}^*$ 의 $\beta$ 분위수는 $\hat{\phi}^*[\beta] = (\hat{\phi} - z_0\sigma) + z^{(\beta)}\sigma$ 이므로, 이것이 목표 끝점 $\phi[\alpha]$ 와 같아지는 비율 $\beta$ 를 찾습니다.

    $$
    (\hat{\phi} - z_0\sigma) + z^{(\beta)}\sigma = \hat{\phi} + (z_0 + z^{(\alpha)})\sigma
    $$

    양변에서 $\hat{\phi}$ 를 지우고 $\sigma$ 로 나눈 뒤 $-z_0$ 를 오른쪽으로 넘기면 $z^{(\beta)}$ 가 나옵니다.

    $$
    z^{(\beta)} - z_0 = z_0 + z^{(\alpha)} \implies z^{(\beta)} = 2z_0 + z^{(\alpha)} \implies \beta = \Phi\big(2z_0 + z^{(\alpha)}\big)
    $$

    따라서 $\hat{\theta}^*$-분포에서 백분위수 $\alpha$ 대신 $\Phi(2z_0 + z^{(\alpha)})$ 를 읽으면 정확한 구간을 얻습니다.

    한 줄 직관: **$\hat{\theta}$ 가 $\theta$ 에서 $z_0$ 만큼 어긋나고 $\hat{\theta}^*$ 도 $\hat{\theta}$ 에서 다시 $z_0$ 만큼 같은 쪽으로 어긋나므로, 부트스트랩 분위수를 $2z_0$ 만큼 되돌려 주어야 두 편향이 모두 지워집니다.**

    - **관련 기초 문서**: [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md), [확률론 기초](../probability/index.md)

| 방법 | 모수적 (.025, .975) | 비모수적 (.025, .975) |
| --- | --- | --- |
| 1. Standard | $(0.17,\, 0.83)$ | $(0.18,\, 0.82)$ |
| 2. Percentile | $(0.11,\, 0.77)$ | $(0.13,\, 0.76)$ |
| 3. BC | $(0.08,\, 0.75)$ | $(0.13,\, 0.76)$ |
| 4. BCa | $(0.08,\, 0.75)$ | $(0.12,\, 0.76)$ |
| Exact (네이만) | $(0.09,\, 0.75)$ | — |

표 11.1은 학생 성적 상관계수($\hat{\theta} = 0.498, n = 22$)에 대한 95% 신뢰 구간을 비교합니다.
모수적 BC와 BCa의 상수 $(z_0, a)$ 는 $(-0.055, 0.005)$ 이고, 비모수적 경우는 $(0.000, 0.006)$ 입니다.

## 11.4 2차 정확도와 BCa 신뢰 구간

표준 신뢰 구간 $\hat{\theta}_{\mathrm{stan}}[\alpha] = \hat{\theta} + z^{(\alpha)}\hat{\sigma}$ 의 실제 피복 확률 오차는 표본 크기 $n$ 에 대해 $O(1/\sqrt{n})$ 속도로 줄어듭니다.
이를 **1차 정확도**(first-order accuracy)라 하며, 오차를 절반으로 줄이려면 표본 크기를 4배로 늘려야 합니다.
반면 오차가 $O(1/n)$ 속도로 감소하는 방법을 **2차 정확도**(second-order accuracy)를 갖는다고 합니다.

백분위수와 BC 방법은 아직 2차 정확도에 도달하지 못합니다.
BC 방법이 가정한 모형 $\hat{\phi} \sim \mathcal{N}(\phi - z_0\sigma, \sigma^2)$ 은 표준 편차 $\sigma$ 가 모수 $\phi$ 에 무관하게 일정하다고 두기 때문입니다.
이를 완화해 표준 편차가 $\phi$ 에 따라 선형으로 변하는 모형 $\hat{\phi} \sim \mathcal{N}(\phi - z_0\sigma_\phi, \sigma_\phi^2)$, $\sigma_\phi = 1 + a\phi$ 를 가정하면 **BCa**(bias-corrected and accelerated) 방법을 얻습니다.

$$
\hat{\theta}_{\mathrm{BCa}}[\alpha] = \hat{G}^{-1}\!\left(\Phi\!\left(z_0 + \frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})}\right)\right)
$$

상수 $a$ 를 **가속도**(acceleration)라 부릅니다.
$a = 0$ 이면 BCa는 BC로, $z_0 = 0$ 이면 백분위수로, $\hat{G}$ 가 정규 분포이면 표준 구간으로 귀착합니다.
즉, BCa는 비정규성($\hat{G}$), 편향($z_0$), 분산 변화($a$) 세 가지를 모두 보정하여 2차 정확도를 달성합니다.

??? note "수식 배경과 전개: 등분산 가정을 깬 BCa 공식의 유도 ($\sigma_\phi = 1 + a\phi$)"

    **기호와 배경**

    포아송 분포($\mathrm{Var}(\hat{\theta}) = \theta$)처럼 참값 $\theta$ 가 커질수록 오차의 표준편차도 함께 커지는 문제에서는, 변환 척도에서도 표준편차가 상수 $\sigma$ 가 아니라 모수 $\phi$ 에 따라 변한다고 놓아야 2차 정확도에 도달합니다.

    - $\sigma_\phi = 1 + a\phi$: 모수 $\phi$ 가 변할 때 표준편차가 선형으로 변하는 정도를 나타내는 식입니다.
    - $a$: 모수 변화에 따른 표준편차의 변화율인 가속도(acceleration) 상수입니다.
    - $w = z_0 + z^{(\alpha)}$: 편향 보정과 목표 수준 $z$-점수를 합친 중간 기호입니다.
    - $\hat{G}^{-1}$: 부트스트랩 분포의 분위수 함수입니다.

    **단계별 전개**

    BCa 모형 $\hat{\phi} \sim \mathcal{N}(\phi - z_0\sigma_\phi, \sigma_\phi^2)$ ($\sigma_\phi = 1 + a\phi$) 은 표준정규 확률변수 $Z \sim \mathcal{N}(0, 1)$ 를 써서 다음과 같이 쓸 수 있습니다.

    $$
    \frac{\hat{\phi} - \phi}{1 + a\phi} = -z_0 + Z
    $$

    오른쪽을 잠시 $u = -z_0 + Z$ 라 두고 양변에 $a$ 를 곱한 뒤 $1$ 을 더해 정리하면 $\phi$ 를 쉽게 분리할 수 있습니다.

    $$
    \frac{a\hat{\phi} - a\phi}{1 + a\phi} = au \implies \frac{(1 + a\hat{\phi}) - (1 + a\phi)}{1 + a\phi} = au \implies \frac{1 + a\hat{\phi}}{1 + a\phi} = 1 + au
    $$

    따라서 $P(\phi \le \phi[\alpha]) = \alpha$ 가 되는 정확한 $\alpha$ 수준 신뢰 끝점 $\phi[\alpha]$ 는 $P(Z \ge -z^{(\alpha)}) = \Phi(z^{(\alpha)}) = \alpha$, 즉 $u = -z_0 - z^{(\alpha)} = -(z_0 + z^{(\alpha)}) = -w$ 인 경계에서 결정됩니다.

    $$
    \frac{1 + a\hat{\phi}}{1 + a\phi[\alpha]} = 1 - aw \implies 1 + a\phi[\alpha] = \frac{1 + a\hat{\phi}}{1 - aw}
    $$

    양변에서 $1 + a\hat{\phi}$ 를 빼고 $a$ 로 나누면(분모 $\sigma_{\hat{\phi}} = 1 + a\hat{\phi}$ 사용), $\phi$ 척도의 정확한 끝점 공식을 얻습니다.

    $$
    a(\phi[\alpha] - \hat{\phi}) = (1 + a\hat{\phi})\left(\frac{1}{1 - aw} - 1\right) = \sigma_{\hat{\phi}}\,\frac{aw}{1 - aw} \implies \phi[\alpha] = \hat{\phi} + \sigma_{\hat{\phi}}\,\frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})}
    $$

    이제 BC 때와 마찬가지로 부트스트랩 분포 $\hat{\phi}^* \sim \mathcal{N}(\hat{\phi} - z_0\sigma_{\hat{\phi}}, \sigma_{\hat{\phi}}^2)$ 의 $\beta$ 분위수 $\hat{\phi}^*[\beta] = \hat{\phi} + (z^{(\beta)} - z_0)\sigma_{\hat{\phi}}$ 를 $\phi[\alpha]$ 와 같게 놓습니다.

    $$
    z^{(\beta)} - z_0 = \frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})} \implies z^{(\beta)} = z_0 + \frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})}
    $$

    마지막으로 $\beta = \Phi(z^{(\beta)})$ 를 구해 부트스트랩 분포 $\hat{G}^{-1}(\beta)$ 에 넣으면 BCa 공식이 완성됩니다. $a = 0$ 을 대입하면 분모가 $1$ 이 되어 곧바로 BC 공식 $2z_0 + z^{(\alpha)}$ 로 돌아옵니다.

    한 줄 직관: **가속도 $a$ 는 모수가 커질수록 분포 폭이 벌어지거나 좁아지는 비대칭 효과를 분모 $1 - a(z_0 + z^{(\alpha)})$ 로 보정해 양쪽 꼬리 확률을 정밀하게 맞춥니다.**

    - **관련 기초 문서**: [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md), [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [확률론 기초](../probability/index.md)

| 방법 | 하한 (.025) | 상한 (.975) | 위쪽 꼬리 확률 | 아래쪽 꼬리 확률 |
| --- | --- | --- | --- | --- |
| 1. Standard | $3.80$ | $16.20$ | $0.004$ | $0.055$ |
| 2. Percentile | $4.18$ | $16.73$ | $0.007$ | $0.042$ |
| 3. BC | $4.41$ | $17.10$ | $0.010$ | $0.036$ |
| 4. BCa | $5.02$ | $17.96$ | $0.023$ | $0.023$ |
| Exact | $5.08$ | $17.82$ | $0.025$ | $0.025$ |

표 11.2는 포아송 예시($\hat{\theta} = 10$, $z_0 = a = 0.050$)에서 BCa 구간 $(5.02, 17.96)$ 이 정확한 네이만 구간 $(5.08, 17.82)$ 과 양쪽 꼬리 확률 $0.025$ 를 매우 가깝게 재현함을 보여 줍니다.
10장의 고유값 비율(eigenratio) 예시에서도 BCa는 모수적 $(0.555, 0.820)$ 과 비모수적 $(0.523, 0.828)$ 구간을 산출하며, 편향과 가속도 효과가 서로 반대로 작용하는 상황을 포착합니다.

가속도 $a$ 는 부트스트랩 분포 $\hat{G}$ 만으로 구할 수 없어 별도로 계산해야 합니다.
단일 모수 지수족(예: 포아송)에서는 $a = z_0$ 이며, 단일 표본 비모수 문제에서는 잭나이프 추정량 $\hat{\theta}_{(i)}$ 로 다음 식을 계산합니다.

$$
a = \frac{1}{6}\frac{\sum_{i=1}^{n}(\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)})^3}{\left[\sum_{i=1}^{n}(\hat{\theta}_{(i)} - \hat{\theta}_{(\cdot)})^2\right]^{3/2}}
$$

다차원 모수에서 최대 우도 추정량을 쓸 때는 큰 편향에 주의해야 합니다.
예를 들어 $x_i \sim \mathcal{N}(\mu_i, 1)$ ($i = 1, \ldots, 10$)에서 $\theta = \sum_{i=1}^{10} \mu_i^2$ 의 MLE $\hat{\theta} = \sum x_i^2 = 20$ 을 관측하면 $z_0 = -1.01$ 이 되어 BC와 BCa의 하한이 비현실적으로 작아집니다.
BC와 BCa는 $|z_0|$ 와 $|a|$ 가 $0.2$ 이하일 때 가장 안정적이며, $|z_0|$ 가 크면 고차원 MLE의 편향을 경고하는 신호로 읽어야 합니다.

## 11.5 부트스트랩-$t$ 구간

1908년 스튜던트(Student)의 $t$ 분포는 성가신 모수(nuisance parameter) $\sigma^2$ 를 제거하기 위해 **추축량**(pivotal quantity) $t = (\hat{\theta} - \theta)/\widehat{\mathrm{se}}$ 을 도입했습니다.
**부트스트랩-$t$** 방법은 이 아이디어에서 정규 분포 가정을 제거하고, $t$ 통계량의 분포를 부트스트랩 재표집으로 직접 추정합니다.

$$
t^* = \frac{\hat{\theta}^* - \hat{\theta}}{\widehat{\mathrm{se}}^*}, \qquad \hat{\theta}_t[\alpha] = \hat{\theta} - \widehat{\mathrm{se}}\, t^{*(1-\alpha)}
$$

??? note "수식 배경과 전개: 부트스트랩-$t$ 구간에 왜 $1-\alpha$ 분위수와 빼기($-$)가 들어갈까?"

    **기호와 배경**

    부트스트랩-$t$ 식에서 $\alpha$ 가 아니라 $1 - \alpha$ 를 쓰고 덧셈 대신 뺄셈을 쓰는 이유는, 원래 통계량 $t = (\hat{\theta} - \theta)/\widehat{\mathrm{se}}$ 에서 $\theta$ 에 마이너스($-$) 부호가 붙어 있어 부등호를 뒤집어 풀어야 하기 때문입니다.

    - $t = \frac{\hat{\theta} - \theta}{\widehat{\mathrm{se}}}$: 미지의 모수 $\theta$ 와 표본 추정량 $\hat{\theta}$ 사이의 표준화된 오차(추축량)입니다.
    - $t^* = \frac{\hat{\theta}^* - \hat{\theta}}{\widehat{\mathrm{se}}^*}$: $b$ 번째 부트스트랩 표본에서 계산한 모조 $t$-통계량입니다.
    - $\widehat{\mathrm{se}}^*$: 각 부트스트랩 표본 $\boldsymbol{x}^{*b}$ 내부에서 다시 구한 표준오차입니다.
    - $t^{*(1-\alpha)}$: $t^{*1}, \dots, t^{*B}$ 를 작은 순서로 세웠을 때 아래에서 $1 - \alpha$ 위치에 해당하는 분위수입니다.

    **단계별 전개**

    우리가 원하는 $\alpha$ 수준 신뢰 끝점 $\hat{\theta}_t[\alpha]$ 는 참값 $\theta$ 가 그 이하에 있을 확률이 $\alpha$ 가 되는 경계, 즉 $P(\theta \le \hat{\theta}_t[\alpha]) = \alpha$ 를 만족해야 합니다. 먼저 추축량 $t = \frac{\hat{\theta} - \theta}{\widehat{\mathrm{se}}}$ 의 분모를 양변에 곱해 $\theta$ 에 대해 풉니다.

    $$
    \hat{\theta} - \theta = \widehat{\mathrm{se}} \cdot t \implies \theta = \hat{\theta} - \widehat{\mathrm{se}} \cdot t
    $$

    이제 $t$ 분포의 상위 $\alpha$ 경계, 즉 아래쪽 넓이가 $1 - \alpha$ 인 분위수 $t^{(1-\alpha)}$ 를 잡습니다. 정의상 $P(t \le t^{(1-\alpha)}) = 1 - \alpha$ 이므로, 반대쪽 위쪽 꼬리 확률은 정확히 $\alpha$ 입니다.

    $$
    P\big(t \ge t^{(1-\alpha)}\big) = \alpha
    $$

    부등식 $t \ge t^{(1-\alpha)}$ 의 양변에 음수인 $-\widehat{\mathrm{se}}$ 를 곱하면 부등호 방향이 반대로 뒤집히고, 이어서 양변에 $\hat{\theta}$ 를 더합니다.

    $$
    t \ge t^{(1-\alpha)} \iff -\widehat{\mathrm{se}}\, t \le -\widehat{\mathrm{se}}\, t^{(1-\alpha)} \iff \hat{\theta} - \widehat{\mathrm{se}}\, t \le \hat{\theta} - \widehat{\mathrm{se}}\, t^{(1-\alpha)}
    $$

    왼쪽 변은 앞서 정리한 $\theta$ 와 정확히 같으므로 다음 확률 식을 얻습니다.

    $$
    P\big(\theta \le \hat{\theta} - \widehat{\mathrm{se}}\, t^{(1-\alpha)}\big) = P\big(t \ge t^{(1-\alpha)}\big) = \alpha
    $$

    이제 미지의 $t^{(1-\alpha)}$ 자리에 부트스트랩으로 구한 $t^{*(1-\alpha)}$ 를 대입하면 $\hat{\theta}_t[\alpha] = \hat{\theta} - \widehat{\mathrm{se}}\, t^{*(1-\alpha)}$ 가 됩니다. 실제 숫자를 넣어 확인해 봅시다. $95\%$ 신뢰 구간의 **하한**($\alpha = 0.025$)을 구할 때는 $1 - \alpha = 0.975$ 이므로 양수인 오른쪽 꼬리 값 $t^{*(0.975)} \approx +2$ 를 빼서 $\hat{\theta} - 2\,\widehat{\mathrm{se}}$ 가 되고, **상한**($\alpha = 0.975$)을 구할 때는 $1 - \alpha = 0.025$ 이므로 음수인 왼쪽 꼬리 값 $t^{*(0.025)} \approx -2$ 를 빼서 $\hat{\theta} + 2\,\widehat{\mathrm{se}}$ 가 됩니다.

    한 줄 직관: **$\theta = \hat{\theta} - \widehat{\mathrm{se}}\cdot t$ 에서 $\theta$ 와 $t$ 의 부호가 서로 반대이므로, $\theta$ 의 왼쪽 꼬리($\alpha$)는 $t$ 의 오른쪽 꼬리($1 - \alpha$)를 빼서 만듭니다.**

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [10. 잭나이프와 부트스트랩](10-jackknife-bootstrap.md)

1장의 백혈병 데이터(AML $n_x = 47$, ALL $n_y = 25$, $\mathrm{df} = 70$)에서 스튜던트 $t$ 구간은 $(0.062, 0.314)$ 이고, 부트스트랩-$t$ 구간은 $(0.072, 0.323)$ 으로 거의 일치합니다.
반면 학생 성적 상관계수에서는 $\widehat{\mathrm{se}}^* = (1 - \hat{\theta}^{*2})/\sqrt{19}$ 를 사용한 부트스트랩-$t$ 분위수가 $(-1.64, 2.59)$ ($t_{21}$ 은 $\pm 2.08$)로 심하게 치우쳐 구간이 $(0.051, 0.781)$ 이 됩니다.
부트스트랩-$t$ 는 변환 불변성이 없으며 각 부트스트랩 표본마다 $\widehat{\mathrm{se}}^*$ 를 계산하는 공식이 필요하다는 제약이 있습니다.

## 11.6 객관적 베이즈 구간과 신뢰 밀도

무정보 사전 분포를 쓰는 객관적 베이즈 **신용 구간**(credible interval) 가운데 빈도주의 신뢰 구간과 일치하는 사전 분포를 **매칭 사전 분포**(matching prior)라고 합니다.
단일 모수 문제에서는 **제프리스 사전 분포**(Jeffreys' prior) $g(\theta) = I_\theta^{1/2}$ 가 대체로 정확한 매칭 사전 분포 역할을 합니다.
실제 학생 성적 상관계수에서 제프리스 사전 분포의 95% 신용 구간 $(0.093, 0.750)$ 은 네이만 구간과 거의 같습니다.

한편 다차원 모수에서 피셔의 **신뢰적 추론**(fiducial inference)은 추축량 식을 $\theta = \hat{\theta} - \widehat{\mathrm{se}}\cdot t$ 로 뒤집어 $t$ 의 분포를 $\theta$ 의 사후 분포처럼 해석하려 했으나 이론적 결함으로 받아들여지지 않았습니다.
그러나 이 발상은 **신뢰 밀도**(confidence density) 개념으로 이어집니다.
단조 증가하는 $\alpha$ 수준 신뢰 상한 $\hat{\theta}_x[\alpha]$ 가 주어지면 신뢰 밀도 $\tilde{g}_x(\theta)$ 는 다음과 같이 정의합니다.

$$
\tilde{g}_x(\theta) = \frac{d\alpha}{d\theta}
$$

어느 매칭 사전 분포 $g(\theta)$ 를 택하더라도 그 사후 밀도 $h(\theta \mid x)$ 는 신뢰 밀도 $\tilde{g}_x(\theta)$ 와 정확히 같습니다.
부트스트랩 분포 $\hat{G}(\theta)$ 와 그 밀도 $\hat{g}(\theta)$ 를 이용하면 신뢰 밀도를 쉽게 계산할 수 있습니다.
백분위수 방법에서는 $\tilde{g}_x(\theta) = \hat{g}(\theta)$ 이고, BCa 방법에서는 각 부트스트랩 복제 $\hat{\theta}^{*b}$ 에 다음 가중치를 부여하여 신뢰 밀도를 구성합니다.

$$
W_b = \frac{w(\hat{\theta}^{*b})}{\sum_{i=1}^B w(\hat{\theta}^{*i})}, \qquad w(\theta) = \frac{\phi\big(z_\theta/(1+az_\theta) - z_0\big)}{(1+az_\theta)^2 \phi(z_\theta + z_0)}
$$

여기서 $z_\theta = \Phi^{-1}(\hat{G}(\theta)) - z_0$ 입니다.

??? note "수식 배경과 전개: BCa 신뢰 밀도 가중치 $w(\theta)$ 의 연쇄 법칙 유도"

    **기호와 배경**

    신뢰 밀도 $\tilde{g}_x(\theta) = d\alpha/d\theta$ 는 신뢰 상한 함수 $\theta = \hat{\theta}_x[\alpha]$ 를 반대로 뒤집어 $\alpha$ 를 $\theta$ 로 미분한 값입니다. BCa 신뢰 상한 식에 미분의 연쇄 법칙을 적용하면 복잡한 가중치 $w(\theta)$ 가 한 번에 유도됩니다.

    - $\tilde{g}_x(\theta) = \frac{d\alpha}{d\theta}$: 신뢰 수준 $\alpha$ 를 모수 $\theta$ 에 대해 미분한 신뢰 밀도 함수입니다.
    - $\phi(z) = \frac{d\Phi(z)}{dz} = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$: 표준정규 누적분포함수 $\Phi(z)$ 를 미분한 표준정규 밀도함수입니다.
    - $\hat{g}(\theta) = \frac{d\hat{G}(\theta)}{d\theta}$: 부트스트랩 분포 $\hat{G}(\theta)$ 를 미분한 부트스트랩 밀도함수입니다.
    - $z_\theta = \Phi^{-1}(\hat{G}(\theta)) - z_0$: 관측된 $\theta$ 값이 부트스트랩 분포에서 차지하는 $z$-점수에서 편향 $z_0$ 를 뺀 값입니다.

    **단계별 전개**

    BCa 신뢰 끝점 공식 $\theta = \hat{G}^{-1}\!\left(\Phi\!\left(z_0 + \frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})}\right)\right)$ 의 양변에 차례로 $\hat{G}$ 와 $\Phi^{-1}$ 을 적용해 뒤집습니다.

    $$
    \Phi^{-1}(\hat{G}(\theta)) = z_0 + \frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})}
    $$

    양변에서 $z_0$ 를 빼면 왼쪽이 정의에 따라 $z_\theta$ 가 됩니다. 이제 이 식을 $z^{(\alpha)}$ 에 대해 풉니다.

    $$
    z_\theta = \frac{z_0 + z^{(\alpha)}}{1 - a(z_0 + z^{(\alpha)})} \implies z_\theta - a z_\theta(z_0 + z^{(\alpha)}) = z_0 + z^{(\alpha)} \implies z_\theta = (1 + a z_\theta)(z_0 + z^{(\alpha)})
    $$

    따라서 $z^{(\alpha)} = \frac{z_\theta}{1 + a z_\theta} - z_0$ 이고, $\alpha = \Phi(z^{(\alpha)})$ 이므로 $\alpha$ 를 $\theta$ 의 함수로 바로 적을 수 있습니다.

    $$
    \alpha(\theta) = \Phi\!\left(\frac{z_\theta}{1 + a z_\theta} - z_0\right)
    $$

    이제 양변을 $\theta$ 로 미분(연쇄 법칙)하여 신뢰 밀도 $\tilde{g}_x(\theta) = \frac{d\alpha}{d\theta}$ 를 구합니다.

    $$
    \tilde{g}_x(\theta) = \phi\!\left(\frac{z_\theta}{1 + a z_\theta} - z_0\right) \cdot \frac{d}{dz_\theta}\!\left(\frac{z_\theta}{1 + a z_\theta} - z_0\right) \cdot \frac{dz_\theta}{d\theta}
    $$

    두 도함수를 각각 계산합니다. 첫째, 몫의 미분법을 쓰면 $\frac{d}{dz_\theta}\!\left(\frac{z_\theta}{1 + a z_\theta}\right) = \frac{(1 + a z_\theta) - a z_\theta}{(1 + a z_\theta)^2} = \frac{1}{(1 + a z_\theta)^2}$ 입니다. 둘째, $\Phi(z_\theta + z_0) = \hat{G}(\theta)$ 의 양변을 $\theta$ 로 미분하면 $\phi(z_\theta + z_0)\frac{dz_\theta}{d\theta} = \hat{g}(\theta)$ 이므로 $\frac{dz_\theta}{d\theta} = \frac{\hat{g}(\theta)}{\phi(z_\theta + z_0)}$ 입니다. 두 결과를 곱해 넣으면 다음 식이 완성됩니다.

    $$
    \tilde{g}_x(\theta) = \underbrace{\frac{\phi\big(z_\theta/(1 + a z_\theta) - z_0\big)}{(1 + a z_\theta)^2\,\phi(z_\theta + z_0)}}_{w(\theta)} \cdot \hat{g}(\theta)
    $$

    부트스트랩 표본 $\hat{\theta}^{*1}, \dots, \hat{\theta}^{*B}$ 자체가 밀도 $\hat{g}(\theta)$ 에서 뽑힌 표본이므로, 각 표본에 $w(\hat{\theta}^{*b})$ 를 곱하고 합이 $1$ 이 되도록 나눈 가중치 $W_b$ 를 부여하면 BCa 신뢰 밀도 $\tilde{g}_x(\theta)$ 를 곧바로 얻습니다.

    한 줄 직관: **BCa 가중치 $w(\theta)$ 는 '부트스트랩 역변환 식을 미분한 야코비안 비율'로, 똑같은 부트스트랩 표본들에 서로 다른 비중을 매겨 사후 밀도처럼 쓰게 해 줍니다.**

    - **관련 기초 문서**: [3. 베이즈 추론](03-bayesian-inference.md), [13. 객관적 베이즈 추론과 MCMC](13-objective-bayes-mcmc.md), [실해석학 기초](../real-analysis/index.md)

학생 성적 데이터 5과목($p = 20$ 차원 다변량 정규 모형)에서 공분산 행렬 $\Sigma$ 의 최대 고유값 $\theta$ ($\hat{\theta} = 683$)에 대해 $B = 8000$ 모수적 부트스트랩을 수행하면, BCa 신뢰 밀도($(z_0, a) = (0.178, 0.093)$)는 백분위수 밀도보다 오른쪽으로 이동합니다.
반면 다모수 제프리스 사전 분포 $g_{\mathrm{Jeff}}(\theta) = |I_\theta|^{1/2}$ 는 20차원 공간에서 진정한 무정보 사전 분포로 작동하지 못해 신용 구간을 BCa보다 과도하게 오른쪽으로 밀어냅니다.

## 이 장의 요약

| 개념 | 핵심 내용 | 특징 및 한계 |
| --- | --- | --- |
| 네이만 구성 | 꼬리 확률 조건으로 정확한 신뢰 구간 계산 | 단일 모수에서 정확하며 변환 불변성을 만족합니다 |
| 백분위수 방법 | 부트스트랩 cdf의 $\alpha$ 분위수 $\hat{G}^{-1}(\alpha)$ 사용 | 변환 불변이지만 1차 정확도($O(1/\sqrt{n})$)에 머무릅니다 |
| BC 방법 | $z_0 = \Phi^{-1}(p_0)$ 로 중앙값 편향 보정 | 추가 계산 없이 편향을 보정하지만 등분산을 가정합니다 |
| BCa 방법 | 편향 $z_0$ 와 가속도 $a$ 를 모두 보정 | 2차 정확도($O(1/n)$)를 달성하지만 $a$ 계산이 필요합니다 |
| 부트스트랩-$t$ | 추축량 $t^*$ 의 분포를 부트스트랩으로 추정 | 2차 정확도를 갖지만 변환 불변성이 없고 $\widehat{\mathrm{se}}^*$ 가 필요합니다 |
| 신뢰 밀도 | $\tilde{g}_x(\theta) = d\alpha / d\theta$ | 매칭 사전 분포의 사후 밀도와 같으며 BCa 가중치로 계산합니다 |

## 다음 장

이 장에서는 모수의 불확실성을 구간으로 정량화하는 부트스트랩 신뢰 구간을 다루었습니다.
[다음 장](12-cross-validation-cp.md)에서는 모수 추론에서 예측으로 시선을 옮겨, 모형의 **예측 오차**를 추정하는 교차 검증(cross-validation)과 $C_p$ 통계량을 살펴봅니다.
