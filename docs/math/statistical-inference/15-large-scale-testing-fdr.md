---
title: 15장. 대규모 가설 검정과 FDR
tags:
  - math
  - statistics
  - statistical-inference
  - fdr
  - empirical-bayes
---

# 15장. 대규모 가설 검정과 FDR

고전적 가설 검정은 단일 가설이나 소수의 가설을 다뤘습니다. 현대 유전체학, 뇌 영상, 웹 실험은 수천에서 수만 개의 가설을 동시에 검정합니다. 이 장은 다중 검정에서 거짓 발견을 제어하는 벤자미니-호흐베르크(Benjamini-Hochberg) 절차와 경험적 베이즈(Empirical Bayes) 기반의 국소 거짓 발견율(local FDR)을 다룹니다.

!!! info "원문과 자료"
    - 교재: Bradley Efron & Trevor Hastie, *Computer Age Statistical Inference*, Chapter 15: Large-Scale Hypothesis Testing and False-Discovery Rates (pp. 271–297)
    - 핵심 데이터 예시: `prostate` (전립선암 마이크로어레이, $N = 6033$), `police` (뉴욕 경찰 불심검문, $N = 2749$), `DTI` (난독증 뇌 영상, $N = 15,443$)

---

## 15.1 대규모 검정과 FWER의 한계

$N$개의 귀무가설 $H_{01}, H_{02}, \dots, H_{0N}$을 동시에 검정하는 상황을 생각합니다. 전립선암 마이크로어레이 데이터(`prostate`)는 정상인 $50$명과 전립선암 환자 $52$명($n = 102$)에게서 측정한 $N = 6033$개 유전자의 발현량($6033 \times 102$ 행렬)으로 구성됩니다.

각 유전자 $i$에 대한 이표본 $t$-통계량 $t_i$는 귀무가설 $H_{0i}$ 아래에서 자유도 $100$인 $t$-분포($t_{100}$)를 따릅니다. 이를 표준정규분포로 변환하면 해석이 쉬워집니다.

$$
z_i = \Phi^{-1}(F_{100}(t_i)), \qquad H_{0i}: z_i \sim \mathcal{N}(0, 1)
$$

일반 모형으로 $z_i \sim \mathcal{N}(\mu_i, 1)$을 두면 귀무 유전자는 $\mu_i = 0$입니다. 우측 단측 $p$-값은 $p_i = 1 - F_0(z_i)$입니다.

고전적 다중 검정 기준인 가족별 오류율(Family-Wise Error Rate, FWER)은 참인 귀무가설을 하나라도 기각할 확률입니다.

$$
\text{FWER} = \Pr\{\text{참인 } H_{0i} \text{ 중 적어도 하나를 기각}\}
$$

본페로니(Bonferroni) 절차는 $p_i \le \alpha / N$일 때 $H_{0i}$를 기각합니다. 참인 귀무가설 수를 $N_0$이라 하면 $\text{FWER} \le N_0 \alpha / N \le \alpha$가 성립합니다. 하지만 `prostate` 데이터에서 $\alpha = 0.05$, $N = 6033$을 적용하면 단측 임계값은 $-\Phi^{-1}(0.05 / 6033) = 4.31$($p_i \le 8.3 \times 10^{-6}$)입니다. 이 기준을 통과하는 유전자는 $4$개뿐입니다. 홀름(Holm)의 순차 절차는 $p_{(1)} \le \dots \le p_{(N)}$에 대해 $p_{(i)} > \alpha / (N - i + 1)$인 최소 $i_0$을 찾아 $i < i_0$만 기각하지만, 대규모 탐색에서는 여전히 너무 보수적입니다.

??? note "수식 배경과 전개: $z$-변환과 본페로니 부등식(FWER 상계) 유도"

    - **기호와 배경**: $t_i$ 는 $i$ 번째 유전자의 두 집단 차이 $t$-통계량, $F_{100}(t)$ 는 자유도 $100$ 인 $t$-분포에서 값이 $t$ 이하일 누적 확률(누적분포함수, CDF), $\Phi(z)$ 는 표준정규분포 $\mathcal{N}(0, 1)$ 의 누적분포함수, $\Phi^{-1}(u)$ 는 그 역함수(누적 확률 $u$ 에 해당하는 $z$ 위치, 분위수 함수)입니다. $\bigcup$ 은 사건들의 합집합(적어도 하나가 일어남), $\sum_{i \in \mathcal{I}_0}$ 은 참인 귀무가설들의 집합 $\mathcal{I}_0$ 에 속한 모든 원소에 대해 값을 더하라는 기호입니다. 자유도가 다른 $t$-통계량 대신 모두 같은 표준정규분포 척도 $z_i$ 로 바꾸어 비교하고, 왜 유의수준을 $N$ 으로 나누면 전체 오류 확률이 통제되는지 유도합니다.

    - **단계별 전개**:

    1. **확률 적분 변환으로 $z_i \sim \mathcal{N}(0, 1)$ 유도**: 참인 귀무가설 $H_{0i}$ 아래에서 $t_i$ 는 연속 누적분포함수 $F_{100}$ 을 따릅니다. 확률 변수 $U_i = F_{100}(t_i)$ 에 대해 임의의 값 $u \in (0, 1)$ 이하일 확률을 구하면 다음과 같습니다.

    $$
    \Pr(U_i \le u) = \Pr(F_{100}(t_i) \le u) = \Pr\big(t_i \le F_{100}^{-1}(u)\big) = F_{100}\big(F_{100}^{-1}(u)\big) = u
    $$

    즉, $U_i$ 는 $(0, 1)$ 구간에서 균등분포 $\mathrm{Uniform}(0, 1)$ 를 따릅니다. 여기에 다시 표준정규분포 역함수 $\Phi^{-1}$ 을 적용해 $z_i = \Phi^{-1}(U_i)$ 를 만들면 다음과 같습니다.

    $$
    \Pr(z_i \le z) = \Pr\big(\Phi^{-1}(U_i) \le z\big) = \Pr\big(U_i \le \Phi(z)\big) = \Phi(z)
    $$

    따라서 모든 귀무 유전자 $z_i$ 는 정확히 표준정규분포 $\mathcal{N}(0, 1)$ 를 따르며, 우측 단측 $p$-값 $p_i = 1 - \Phi(z_i)$ 역시 $\mathrm{Uniform}(0, 1)$ 분포를 따릅니다.

    2. **합집합 부등식(불의 부등식)으로 FWER 상계 유도**: 참인 귀무가설들의 집합을 $\mathcal{I}_0$ (원소 개수 $N_0 \le N$)라 하면, 본페로니 절차에서 거짓 양성이 적어도 하나 나올 확률 $\text{FWER}$ 은 사건 $\bigcup_{i \in \mathcal{I}_0} \{p_i \le \alpha / N\}$ 의 확률입니다. 여러 사건 중 하나라도 일어날 확률은 각 사건 확률의 합보다 클 수 없습니다(겹치는 부분이 있어도 더 커지지는 않음).

    $$
    \text{FWER} = \Pr\!\left(\bigcup_{i \in \mathcal{I}_0} \left\{p_i \le \frac{\alpha}{N}\right\}\right) \le \sum_{i \in \mathcal{I}_0} \Pr\!\left(p_i \le \frac{\alpha}{N}\right)
    $$

    각 참인 귀무가설에서 $p_i \sim \mathrm{Uniform}(0, 1)$ 이므로 $\Pr(p_i \le \alpha / N) = \alpha / N$ 입니다. 이를 $N_0$ 번 더하면 다음을 얻습니다.

    $$
    \text{FWER} \le \sum_{i \in \mathcal{I}_0} \frac{\alpha}{N} = N_0 \cdot \frac{\alpha}{N} \le N \cdot \frac{\alpha}{N} = \alpha
    $$

    직관적으로, $6033$ 번 동전 던지기에서 단 한 번이라도 거짓 경보가 울리지 않게 하려면 각 검사 기준을 $1/6033$ 로 엄격히 좁혀야 하지만, 그 대가로 진짜 신호까지 거의 다 놓치게 됩니다.

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [확률론](../probability/index.md)

---

## 15.2 거짓 발견율(FDR)과 벤자미니-호흐베르크 절차

탐색적 연구에서는 단 하나의 거짓 양성도 허용하지 않는 FWER 대신, 기각한 가설 가운데 거짓 발견이 차지하는 비율을 제어하는 편이 실용적입니다. 결정 규칙 $\mathcal{D}$가 총 $R$개의 가설을 기각했고 그중 $a$개가 참인 귀무가설, $b$개가 실제 대립가설이라고 합시다($R = a + b$).

거짓 발견 비율(False-Discovery Proportion, Fdp)과 거짓 발견율(False-Discovery Rate, FDR)은 다음과 같습니다.

$$
\text{Fdp}(\mathcal{D}) = \begin{cases} a / R & (R > 0) \\ 0 & (R = 0) \end{cases}, \qquad \text{FDR}(\mathcal{D}) = E\{\text{Fdp}(\mathcal{D})\}
$$

벤자미니-호흐베르크(Benjamini-Hochberg) 절차 $\mathcal{D}_q$는 정렬된 $p$-값 $p_{(1)} \le p_{(2)} \le \dots \le p_{(N)}$에 대해 다음 경계를 계산합니다.

$$
i_{\max} = \max\left\{i : p_{(i)} \le \frac{i}{N} q\right\}
$$

그다음 $i \le i_{\max}$인 모든 $H_{0(i)}$를 기각합니다. 귀무 $p$-값들이 서로 독립이면 다음 정리가 성립합니다.

$$
\text{FDR}(\mathcal{D}_q) = \pi_0 q \le q \qquad \left(\pi_0 = \frac{N_0}{N}\right)
$$

??? note "수식 배경과 전개: 벤자미니-호흐베르크(BH) 절차의 FDR 제어 원리"

    - **기호와 배경**: $\mathcal{D}_q$ 는 목표 거짓 발견율 수준을 $q$ (예: $0.1$)로 둔 결정 규칙, $p_{(1)} \le p_{(2)} \le \dots \le p_{(N)}$ 은 작은 순서대로 줄 세운 $p$-값, $R$ 은 기각(발견)한 총 가설 수, $V$ 는 그중 잘못 기각한 참 귀무가설 수($a$), $\mathcal{I}_0$ 는 참인 귀무가설 $N_0$ 개의 인덱스 집합, $\pi_0 = N_0 / N$ 은 전체 중 진짜 귀무가설의 비율입니다. $\mathbf{1}\{\text{조건}\}$ 은 조건이 참이면 $1$, 거짓이면 $0$ 이 되는 지시 함수, $E\{\cdot\}$ 는 기댓값(평균)입니다. 왜 계단식 문턱 $\frac{i}{N}q$ 를 쓰면 거짓 발견 비율의 평균이 정확히 $\pi_0 q$ 로 억제되는지 단계별로 살펴봅니다.

    - **단계별 전개**:

    1. **지시 함수로 FDR 분해**: 거짓 발견 비율 $\mathrm{Fdp}(\mathcal{D}_q) = \frac{V}{\max(R, 1)}$ 는 각 참 귀무가설 $i \in \mathcal{I}_0$ 이 기각되었는지 여부를 나타내는 지시 함수 $\mathbf{1}\{H_{0i} \text{ 기각}\}$ 의 합으로 쓸 수 있습니다. 기댓값의 선형성(합의 평균 = 평균의 합)을 이용합니다.

    $$
    \text{FDR}(\mathcal{D}_q) = E\!\left[\frac{\sum_{i \in \mathcal{I}_0} \mathbf{1}\{H_{0i} \text{ 기각}\}}{\max(R, 1)}\right] = \sum_{i \in \mathcal{I}_0} \sum_{k=1}^N \frac{1}{k}\, \Pr\big(H_{0i} \text{ 기각 및 } R = k\big)
    $$

    2. **나머지 $N-1$ 개 $p$-값으로 조건부 분해**: 특정 참 귀무가설 $i$ 를 뺀 나머지 $N-1$ 개의 $p$-값 모음을 $p_{-i}$ 라 하고, $p_i$ 가 $0$ (가장 작음)이라고 가정했을 때 나머지들로 결정되는 기각 개수 구조를 생각합니다. 가설 $i$ 가 기각되고 총 $k$ 개가 기각되려면, 첫째 $p_i \le \frac{k}{N}q$ 이어야 하고, 둘째 $p_{-i}$ 로만 구성한 BH 규칙(문턱 $\frac{j+1}{N}q$)이 $k - 1$ 개를 추가로 기각해야 합니다(이 사건은 $p_i$ 와 독립입니다).

    $$
    \Pr\big(H_{0i} \text{ 기각 및 } R = k\big) = \Pr\!\left(p_i \le \frac{k}{N}q \;\middle|\; R_{-i}(p_{-i}) = k - 1\right) \cdot \Pr\big(R_{-i}(p_{-i}) = k - 1\big)
    $$

    3. **독립성과 균등분포 적용**: 귀무 $p_i$ 가 다른 모든 $p_{-i}$ 와 독립이므로 조건이 붙어도 여전히 $p_i \sim \mathrm{Uniform}(0, 1)$ 입니다. 따라서 $\Pr\!\left(p_i \le \frac{k}{N}q \;\middle|\; R_{-i} = k - 1\right) = \frac{k}{N}q$ 가 되어 앞의 $\frac{1}{k}$ 과 $k$ 가 정확히 약분됩니다!

    $$
    \sum_{k=1}^N \frac{1}{k} \cdot \frac{k}{N}q \cdot \Pr\big(R_{-i}(p_{-i}) = k - 1\big) = \frac{q}{N} \sum_{k=1}^N \Pr\big(R_{-i}(p_{-i}) = k - 1\big) = \frac{q}{N} \cdot 1 = \frac{q}{N}
    $$

    (가능한 $k - 1 \in \{0, 1, \ldots, N-1\}$ 의 확률을 모두 더하면 $1$ 이 됩니다.)

    4. **모든 참 귀무가설 합산**: 이제 이 결과 $\frac{q}{N}$ 를 $N_0$ 개의 참인 귀무가설에 대해 모두 더하면 다음과 같습니다.

    $$
    \text{FDR}(\mathcal{D}_q) = \sum_{i \in \mathcal{I}_0} \frac{q}{N} = \frac{N_0}{N} q = \pi_0 q \le q
    $$

    직관적으로, $k$ 번째 순위까지 기각 영역을 $k$ 배 넓혀 주더라도($\frac{k}{N}q$), 거짓 발견 비율 계산 시 분모 $R = k$ 로 $k$ 만큼 나누어지기 때문에 $k$ 가 약분되어 전체 거짓 비율이 항상 $\pi_0 q$ 이하로 유지됩니다.

    - **관련 기초 문서**: [2. 빈도주의 추론](02-frequentist-inference.md), [확률론](../probability/index.md)

통상 $q = 0.1$을 사용합니다. `prostate` 데이터에 $\alpha = q = 0.1$을 적용하면 홀름 절차는 $7$개($z_{(i)} \ge 4.14$)만 기각하지만, $\mathcal{D}_q$는 상위 $28$개 유전자($z_{(i)} \ge 3.33$)를 기각합니다.

---

## 15.3 경험적 베이즈와 두 집단 모형

대규모 검정은 경험적 베이즈(Empirical Bayes) 관점에서 자연스럽게 해석됩니다. 각 사례 $i$가 귀무 집단 또는 비귀무 집단에 속한다는 두 집단 모형(two-groups model)을 가정합니다.

- 사전 확률: $\pi_0 = \Pr\{\text{귀무}\}$, $\pi_1 = 1 - \pi_0 = \Pr\{\text{비귀무}\}$
- 밀도 함수: 귀무 $f_0(z)$, 비귀무 $f_1(z)$
- 생존 함수: $S_0(z) = 1 - F_0(z)$, $S_1(z) = 1 - F_1(z)$

관측된 $z_i$의 주변 밀도와 주변 생존 함수는 두 집단의 혼합 분포입니다.

$$
f(z) = \pi_0 f_0(z) + \pi_1 f_1(z), \qquad S(z) = \pi_0 S_0(z) + \pi_1 S_1(z)
$$

베이즈 정리를 적용하면 임계값 $z_0$ 이상 영역에서의 사후 귀무 확률인 베이즈 거짓 발견율을 얻습니다.

$$
\text{Fdr}(z_0) = \Pr\{\text{사례 } i\text{가 귀무} \mid z_i \ge z_0\} = \frac{\pi_0 S_0(z_0)}{S(z_0)}
$$

$N$개의 관측값으로 $\hat{S}(z_0) = N(z_0)/N$($N(z_0) = \#\{z_i \ge z_0\}$)을 추정하면 경험적 베이즈 추정량 $\widehat{\text{Fdr}}(z_0) = \pi_0 S_0(z_0) / \hat{S}(z_0)$을 얻습니다. 순서통계량 $z_{(i)}$와 $p_{(i)} = S_0(z_{(i)})$를 대입하면 $\mathcal{D}_q$ 규칙은 경험적 베이즈 규칙과 정확히 동치입니다.

$$
p_{(i)} \le \frac{i}{N} q \iff \widehat{\text{Fdr}}(z_{(i)}) \le \pi_0 q
$$

??? note "수식 배경과 전개: 두 집단 모형의 베이즈 정리와 BH 절차의 동치성 증명"

    - **기호와 배경**: $S_0(z_0) = \Pr(Z \ge z_0 \mid \text{귀무})$ 는 귀무 집단에서 $z_0$ 이상이 나올 꼬리 확률(생존 함수), $S(z_0) = \Pr(Z \ge z_0)$ 는 두 집단이 섞인 전체 분포에서 $z_0$ 이상이 나올 주변 꼬리 확률입니다. $\pi_0$ 는 전체 중 귀무 가설의 비율, $N(z_0) = \#\{z_i \ge z_0\}$ 는 관측값 중 $z_0$ 이상인 사례의 개수, $\hat{S}(z_0) = N(z_0)/N$ 은 데이터로 추정한 경험적 꼬리 확률, $\iff$ 는 '양쪽이 필요충분조건(정확히 같은 말)'이라는 기호입니다. 겉보기에 전혀 달라 보이는 빈도주의 BH 절차와 경험적 베이즈 꼬리 확률 규칙이 왜 수학적으로 같은지 확인합니다.

    - **단계별 전개**:

    1. **베이즈 정리로 $\text{Fdr}(z_0)$ 유도**: 어떤 사례 $i$ 가 $z_i \ge z_0$ 영역에 들어왔을 때, 이 사례가 사실 귀무 집단 출신일 사후 확률은 조건부 확률 정의 $\Pr(A \mid B) = \frac{\Pr(A \cap B)}{\Pr(B)}$ 로 구합니다.

    $$
    \text{Fdr}(z_0) = \Pr(\text{귀무} \mid z_i \ge z_0) = \frac{\Pr(\text{귀무}) \cdot \Pr(z_i \ge z_0 \mid \text{귀무})}{\Pr(z_i \ge z_0)} = \frac{\pi_0 S_0(z_0)}{S(z_0)}
    $$

    여기서 분모 $S(z_0)$ 는 귀무인 경우($\pi_0 S_0$)와 비귀무인 경우($\pi_1 S_1$)를 더한 전체 비율 $S(z_0) = \pi_0 S_0(z_0) + \pi_1 S_1(z_0)$ 입니다.

    2. **순서통계량에서 경험적 생존 함수 대입**: $z$ 값을 큰 순서대로 나열했든 $p$-값을 작은 순서대로 $p_{(1)} \le p_{(2)} \le \dots \le p_{(N)}$ 나열했든, $p_{(i)} = S_0(z_{(i)})$ 이므로 $i$ 번째로 작은 $p$-값은 $i$ 번째로 큰 $z$-값 $z_{(i)}$ 에 대응합니다. 따라서 $z \ge z_{(i)}$ 인 관측값 개수는 정확히 $N(z_{(i)}) = i$ 개입니다.

    $$
    \hat{S}(z_{(i)}) = \frac{N(z_{(i)})}{N} = \frac{i}{N}
    $$

    3. **동치성 정리**: 분모 $S(z_{(i)})$ 자리에 데이터 추정치 $\hat{S}(z_{(i)}) = i/N$ 을 넣고, 분자의 $S_0(z_{(i)})$ 자리에 $p_{(i)}$ 를 대입합니다.

    $$
    \widehat{\text{Fdr}}(z_{(i)}) = \frac{\pi_0 S_0(z_{(i)})}{\hat{S}(z_{(i)})} = \frac{\pi_0 p_{(i)}}{i / N}
    $$

    이제 부등식 $\widehat{\text{Fdr}}(z_{(i)}) \le \pi_0 q$ 의 양변에서 양수 $\pi_0$ 를 약분하고 양변에 $i/N$ 을 곱합니다.

    $$
    \frac{\pi_0 p_{(i)}}{i / N} \le \pi_0 q \iff \frac{p_{(i)}}{i / N} \le q \iff p_{(i)} \le \frac{i}{N} q
    $$

    직관적으로, 벤자미니-호흐베르크 절차의 경계식 $p_{(i)} \le \frac{i}{N}q$ 는 사실상 "예상 귀무 개수($N\pi_0 p_{(i)}$)를 현재 발견 개수($i$)로 나눈 거짓 발견 비율 추정치가 $\pi_0 q$ 이하인가?"를 묻는 베이즈 사후 확률 규칙과 완전히 같습니다.

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [3. 베이즈 추론](03-bayesian-inference.md)

---

## 15.4 국소 거짓 발견율(Local FDR)

꼬리 영역 $z_i \ge z_0$ 전체의 평균 오류율인 $\text{Fdr}(z_0)$는 $z_0$ 근처 경계 사례의 오류율을 과소평가할 수 있습니다. 특정 지점 $z_0$에서의 사후 귀무 확률을 <strong>국소 거짓 발견율(local false-discovery rate)</strong>로 정의합니다.

$$
\text{fdr}(z_0) = \Pr\{\text{사례 } i\text{가 귀무} \mid z_i = z_0\} = \frac{\pi_0 f_0(z_0)}{f(z_0)}
$$

반대 개념인 참 발견율(true-discovery rate)은 $\text{tdr}(z_0) = 1 - \text{fdr}(z_0) = \pi_1 f_1(z_0)/f(z_0)$입니다.

<figure markdown>
![15장: 대규모 검정의 두 집단 모형과 국소 FDR](images/ch15-two-groups-fdr.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 15.1.</b> 두 집단 혼합 분포에서 꼬리 Fdr(z)와 국소 fdr(z)의 관계</span>

관측 밀도 $f(z) = \pi_0 f_0(z) + \pi_1 f_1(z)$(파란 실선)와 가중 귀무 밀도 $\pi_0 f_0(z)$(붉은 점선)를 비교합니다. 꼬리 거짓 발견율 $\text{Fdr}(z_0)$는 $z \ge z_0$ 구간의 면적 비율이며, 국소 거짓 발견율 $\text{fdr}(z_0)$는 지점 $z_0 = 2.6$에서의 높이 비율 $\pi_0 f_0(z_0) / f(z_0)$입니다.
</figcaption>
</figure>

실제 추정량 $\widehat{\text{fdr}}(z_0) = \pi_0 f_0(z_0) / \hat{f}(z_0)$에서 분모 $\hat{f}(z)$는 히스토그램 구간 빈도에 푸아송 로그-다항 회귀(Lindsey's method)를 적합하여 매끄럽게 추정합니다. `prostate` 데이터에서는 $4$차 로그-다항식이 $3$차 모형의 잔차 이탈도(residual deviance) $137.1$을 $65.3$까지 낮추며 안정적으로 적합됩니다.

경험적 기준선 $\widehat{\text{fdr}}(z) \le 0.2$는 베이즈 인자(Bayes factor) $f_1(z) / f_0(z) \ge 4 \pi_0 / \pi_1$에 해당하며, $\pi_0 \ge 0.9$일 때 $f_1(z)/f_0(z) \ge 36$을 뜻합니다. 두 기준은 평균 관계 $\text{Fdr}(z_0) = E\{\text{fdr}(z) \mid z \ge z_0\}$로 이어집니다. 레만 대립가설(Lehmann alternative) $\log S_1(z) = \gamma \log S_0(z)$($\gamma = 1/2$) 아래에서 $\text{fdr}(z) \doteq \text{Fdr}(z) / \gamma \approx 2\,\text{Fdr}(z)$가 성립하므로, $\widehat{\text{fdr}} \le 0.2$ 기준이 $\widehat{\text{Fdr}} \le 0.1$ 기준과 일관됩니다. `prostate` 데이터에서 $\widehat{\text{fdr}}(z_i) \le 0.2$를 만족하는 유전자는 우측 꼬리 $z_i \ge 3.34$에서 $27$개, 좌측 꼬리 $z_i \le -3.40$에서 $25$개입니다.

??? note "수식 배경과 전개: 국소 $\text{fdr}$과 꼬리 $\text{Fdr}$의 관계 및 레만 대립가설 근사"

    - **기호와 배경**: $f_0(z), f_1(z), f(z)$ 는 각각 귀무, 비귀무, 혼합 분포의 확률밀도함수(특정 위치 $z$ 에서의 곡선 높이)입니다. $\frac{d}{dz}$ 는 $z$ 에 대한 미분, $\int_{z_0}^\infty (\cdots)\,dz$ 는 $z_0$ 부터 무한대까지 곡선 아래 면적을 구하는 적분, $E\{\text{fdr}(z) \mid z \ge z_0\}$ 는 $z \ge z_0$ 영역에 속한 값들에 대해 국소 거짓 발견율을 평균 낸 조건부 기댓값입니다. 왜 경계선 기준 $\widehat{\text{fdr}} \le 0.2$ 가 큰 베이즈 인자를 요구하며, 왜 꼬리 평균 기준 $\widehat{\text{Fdr}} \le 0.1$ 과 대략 $2$ 배 관계인지 유도합니다.

    - **단계별 전개**:

    1. **$\widehat{\text{fdr}}(z) \le 0.2$ 와 베이즈 인자 $f_1/f_0$ 변환**: 혼합 밀도 $f(z) = \pi_0 f_0(z) + \pi_1 f_1(z)$ 를 $\text{fdr}(z) \le 0.2 = \frac{1}{5}$ 부등식에 대입하고 역수를 취해 정리합니다.

    $$
    \frac{\pi_0 f_0(z)}{\pi_0 f_0(z) + \pi_1 f_1(z)} \le \frac{1}{5} \;\Longrightarrow\; \frac{\pi_0 f_0(z) + \pi_1 f_1(z)}{\pi_0 f_0(z)} = 1 + \frac{\pi_1 f_1(z)}{\pi_0 f_0(z)} \ge 5 \;\Longrightarrow\; \frac{f_1(z)}{f_0(z)} \ge 4\,\frac{\pi_0}{\pi_1}
    $$

    대부분의 유전자가 귀무($\pi_0 \ge 0.9$, $\pi_1 = 1 - \pi_0 \le 0.1$)라면 $\frac{\pi_0}{\pi_1} \ge 9$ 이므로 비귀무 밀도가 귀무 밀도보다 최소 $4 \times 9 = 36$ 배 이상 높아야 통과합니다.

    2. **꼬리 $\text{Fdr}$ 은 국소 $\text{fdr}$ 의 조건부 평균**: $z \ge z_0$ 인 조건에서의 밀도는 $\frac{f(z)}{S(z_0)}$ ($z \ge z_0$) 입니다. 여기에 $\text{fdr}(z) = \frac{\pi_0 f_0(z)}{f(z)}$ 를 곱해 적분하면 분모 $f(z)$ 가 약분됩니다.

    $$
    E\{\text{fdr}(z) \mid z \ge z_0\} = \int_{z_0}^\infty \text{fdr}(z) \cdot \frac{f(z)}{S(z_0)}\,dz = \frac{1}{S(z_0)} \int_{z_0}^\infty \pi_0 f_0(z)\,dz = \frac{\pi_0 S_0(z_0)}{S(z_0)} = \text{Fdr}(z_0)
    $$

    3. **레만 대립가설 아래에서 $\text{fdr}(z) \approx \text{Fdr}(z)/\gamma$ 유도**: $\log S_1(z) = \gamma \log S_0(z)$ 는 지수 법칙에 의해 $S_1(z) = S_0(z)^\gamma$ 를 뜻합니다. 꼬리 확률과 밀도 사이에는 $f_k(z) = -\frac{d}{dz} S_k(z)$ 관계가 성립하므로, 양변을 $z$ 로 미분합니다(연쇄 법칙).

    $$
    f_1(z) = -\frac{d}{dz}\big[S_0(z)^\gamma\big] = -\gamma S_0(z)^{\gamma - 1} \frac{d S_0(z)}{dz} = \gamma S_0(z)^{\gamma - 1} f_0(z) \;\Longrightarrow\; \frac{f_1(z)}{f_0(z)} = \gamma \frac{S_1(z)}{S_0(z)}
    $$

    이제 꼬리 끝($z$ 가 매우 커서 $\pi_0 f_0(z) \ll \pi_1 f_1(z)$ 이고 $\pi_0 S_0(z) \ll \pi_1 S_1(z)$ 인 영역)에서 두 비율을 비교합니다.

    $$
    \text{fdr}(z) \approx \frac{\pi_0 f_0(z)}{\pi_1 f_1(z)} = \frac{\pi_0}{\pi_1} \cdot \frac{S_0(z)}{\gamma S_1(z)} \approx \frac{1}{\gamma} \cdot \frac{\pi_0 S_0(z)}{S(z)} = \frac{\text{Fdr}(z)}{\gamma}
    $$

    따라서 $\gamma = 1/2$ 이면 $\text{fdr}(z) \approx 2\,\text{Fdr}(z)$ 가 되어, 경계 지점의 오류율 $0.2$ 가 꼬리 전체 평균 오류율 $0.1$ 에 대응합니다.

    직관적으로, 꼬리 전체 평균 $\text{Fdr}(z_0)$ 에는 극단적으로 확실한 사례들까지 섞여 평균을 낮춰 주므로, 딱 문턱 $z_0$ 위에 걸린 사례의 위험도 $\text{fdr}(z_0)$ 는 그보다 대략 두 배 정도 높게 잡아야 균형이 맞습니다.

    - **관련 기초 문서**: [6. 경험적 베이즈 (Empirical Bayes)](06-empirical-bayes.md), [13. 객관적 베이즈 추론과 MCMC](13-objective-bayes-mcmc.md), [21. 경험적 베이즈 추정 전략](21-empirical-bayes-strategies.md)

---

## 15.5 영분포(Null Distribution)의 선택

이론적 영분포 $\mathcal{N}(0, 1)$은 실제 대규모 데이터에서 너무 좁은 경우가 많습니다. 2006년 뉴욕시 경찰관 $N = 2749$명의 불심검문 인종 편향 데이터(`police`)가 대표적 사례입니다.

이 데이터에 이론적 영분포 $\mathcal{N}(0, 1)$을 적용하면 $\widehat{\text{fdr}}(z_i) \le 0.2$를 만족하는 경찰관이 우측 꼬리($z_i \ge 2.50$)에서 $125$명, 좌측 꼬리에서 $91$명으로 총 $216$명이나 지목됩니다. 하지만 중앙 구간 $\mathcal{A}_0 = [-1.8, 2.0]$에서 비귀무 성분이 없다고 가정하고(`locfdr` 방법) 경험적 영분포(empirical null) $\mathcal{N}(\delta_0, \sigma_0^2)$을 추정하면 결과가 크게 달라집니다.

$$
(\hat{\delta}_0, \hat{\sigma}_0, \hat{\pi}_0) = (0.10, 1.40, 0.989)
$$

즉 실제 귀무 분포의 표준편차가 $1$이 아니라 $1.40$입니다. 이 경험적 영분포를 기준으로 $\widehat{\text{fdr}}(z_i) \le 0.2$를 적용하면 $4$명의 경찰관만 지목됩니다($5$번째 사례는 $\widehat{\text{fdr}} = 0.38$).

이론적 영분포가 어긋나는 네 가지 주요 원인은 다음과 같습니다.

1. **점근 근사의 실패**: 소표본이나 비정규 분포로 인해 극단 꼬리 근사가 부정확합니다.
2. **사례 간 상관관계**: 유전자나 픽셀이 서로 상관되면 히스토그램 구간 빈도의 분산이 $\text{var}(y_k) \doteq \mu_k + \alpha^2 c_k$ 형태로 커집니다(`prostate` 데이터의 제곱근 평균 상관 $\hat{\alpha} \approx 0.016$).
3. **미관측 공변량**: 실험 배치, 나이, 지역 등 교란 요인이 영분포 분산을 키웁니다.
4. **효과 크기 모형**: 미세한 배경 효과가 귀무 집단 자체의 분산을 넓힙니다.

순열 영분포(permutation null)는 첫 번째 원인인 점근 근사 오류만 교정할 뿐, 관측 데이터 내 상관관계나 미관측 공변량 문제를 해결하지 못합니다.

??? note "수식 배경과 전개: 중앙 구간 영분포 추정과 상관관계가 분산을 키우는 원리"

    - **기호와 배경**: $\delta_0$ 와 $\sigma_0$ 는 실제 데이터에 숨어 있는 경험적 영분포 $\mathcal{N}(\delta_0, \sigma_0^2)$ 의 평균(중심 이동)과 표준편차(퍼짐 정도)입니다. $y_k$ 는 $k$ 번째 히스토그램 막대(구간)에 들어간 사례 수, $\mu_k = \mathbb{E}[y_k]$ 는 기댓값, $\mathrm{var}(\cdot)$ 는 분산(퍼진 정도), $\mathrm{cov}(\cdot, \cdot)$ 는 공분산(두 변수가 함께 움직이는 정도), $\sum_{i \neq j}$ 는 서로 다른 두 사례 쌍 $(i, j)$ 에 대한 합, $\alpha$ 는 사례 쌍 사이 상관계수들의 제곱평균제곱근(root mean square)입니다. 왜 중앙 구간만으로 영분포를 추정할 수 있고, 사례들이 서로 상관되면 왜 분포가 $\mathcal{N}(0, 1)$ 보다 넓어지는지 유도합니다.

    - **단계별 전개**:

    1. **중앙 구간 $\mathcal{A}_0$ 의 로그 밀도 2차식 적합 (`locfdr`)**: 중앙 구간 $\mathcal{A}_0$ 안에서는 비귀무 성분이 거의 없으므로 관측 밀도가 $f(z) \approx \pi_0 f_0(z)$ 로 근사됩니다. 경험적 영분포 $f_0(z) = \frac{1}{\sqrt{2\pi}\sigma_0}\exp\!\left(-\frac{(z - \delta_0)^2}{2\sigma_0^2}\right)$ 에 자연로그를 취하면 $z$ 에 관한 2차 다항식이 됩니다.

    $$
    \log f(z) \approx \log\!\left(\frac{\pi_0}{\sqrt{2\pi}\sigma_0}\right) - \frac{(z - \delta_0)^2}{2\sigma_0^2} = \beta_0 + \beta_1 z + \beta_2 z^2
    $$

    여기서 2차항과 1차항 계수를 비교하면 $\beta_2 = -\frac{1}{2\sigma_0^2}$, $\beta_1 = \frac{\delta_0}{\sigma_0^2}$ 이므로, 추정된 로그 밀도 곡선의 곡률과 기울기만으로 $\hat{\sigma}_0 = (-2\hat{\beta}_2)^{-1/2}$ 와 $\hat{\delta}_0 = \hat{\beta}_1 \hat{\sigma}_0^2$ 를 역산할 수 있습니다.

    2. **상관관계에 의한 히스토그램 분산 팽창 $\text{var}(y_k) \doteq \mu_k + \alpha^2 c_k$**: $k$ 번째 구간에 $i$ 번째 사례가 들어가면 $1$, 아니면 $0$ 인 지시 변수를 $I_{ik}$ 라고 두면 빈도는 $y_k = \sum_{i=1}^N I_{ik}$ 입니다. 합의 분산 공식을 전개합니다.

    $$
    \mathrm{var}(y_k) = \mathrm{var}\!\left(\sum_{i=1}^N I_{ik}\right) = \sum_{i=1}^N \mathrm{var}(I_{ik}) + \sum_{i \neq j} \mathrm{cov}(I_{ik}, I_{jk})
    $$

    각 사례가 서로 독립이라면 공분산 항이 모두 $0$ 이 되어 포아송 분산 $\sum_{i=1}^N \mathrm{var}(I_{ik}) \approx \mu_k$ 만 남습니다. 그러나 유전자나 복셀들이 서로 상관되어 있으면 공분산의 합 $\sum_{i \neq j} \mathrm{cov}(I_{ik}, I_{jk}) \approx \alpha^2 c_k$ 만큼 분산이 추가로 불어납니다($N(N-1)$ 개의 쌍이 더해지므로 작은 상관 $\alpha$ 도 큰 폭의 과대산포를 만듭니다).

    직관적으로, 수천 개의 검정이 서로 얽혀 움직이면 전체 히스토그램이 한쪽으로 쏠리거나 좌우로 출렁이면서 양쪽 꼬리가 두꺼워지므로, 이론적 $\mathcal{N}(0, 1)$ 대신 데이터 중앙에서 잰 실제 폭 $\sigma_0$ 를 기준으로 삼아야 거짓 경보를 피할 수 있습니다.

    - **관련 기초 문서**: [5. 모수 모형과 지수족](05-parametric-exponential-families.md), [8. 일반화 선형 모형과 회귀 트리](08-glm-regression-trees.md), [확률론](../probability/index.md)

---

## 15.6 관련성 문제: "어느 집단과 비교할 것인가"

난독증 아동 $6$명과 대조군 아동 $6$명의 뇌 확산텐서영상(`DTI`) 데이터는 $N = 15,443$개 복셀(voxel)을 포함합니다. 전체 복셀에 대해 경험적 영분포를 추정하면 $(\hat{\delta}_0, \hat{\sigma}_0, \hat{\pi}_0) = (-0.12, 1.06, 0.984)$이고, $\widehat{\text{fdr}} \le 0.20$ 기준($z_i \ge 3.17$)으로 $149$개 복셀이 선택됩니다(이론적 영분포 기준은 $z_i \ge 3.07$에서 $177$개).

그러나 $z_i$를 뇌의 앞뒤 위치 좌표 $x_i$에 따라 그리면 $50 \le x_i \le 70$ 구간($4653$개 복셀)에서 배경 값이 전반적으로 상승하는 파동이 관찰됩니다. 비교 대상을 이 핵심 구간 $x \in [50, 70]$으로 한정해 경험적 영분포를 다시 추정하면 $(0.23, 1.18, 0.970)$을 얻고, 유의 복셀은 $66$개($z_i \ge 3.57$)로 줄어듭니다. 이는 대규모 검정에서 어떤 참조 집단(reference class)을 함께 묶어 경험적 영분포를 추정할지 결정해야 하는 관련성(relevance) 문제를 보여줍니다.

---

## 이 장의 요약

| 개념 / 방법 | 핵심 수식 또는 기준 | 특징과 용도 |
| :--- | :--- | :--- |
| FWER (본페로니) | $p_i \le \alpha / N$ | 단 하나의 거짓 양성도 허용하지 않아 대규모 검정에서 검정력이 낮음 |
| 벤자미니-호흐베르크 ($\mathcal{D}_q$) | $i_{\max} = \max\{i : p_{(i)} \le \frac{i}{N} q\}$ | 기대 거짓 발견 비율 $\text{FDR} = \pi_0 q \le q$를 제어 |
| 베이즈 꼬리 Fdr | $\text{Fdr}(z_0) = \pi_0 S_0(z_0) / S(z_0)$ | $z_i \ge z_0$ 영역의 사후 귀무 확률 ($\mathcal{D}_q$와 동치) |
| 국소 fdr | $\text{fdr}(z_0) = \pi_0 f_0(z_0) / f(z_0)$ | 지점 $z_0$에서의 사후 귀무 확률, 통상 $\widehat{\text{fdr}} \le 0.2$ 적용 |
| 경험적 영분포 | $\mathcal{N}(\hat{\delta}_0, \hat{\sigma}_0^2)$ | 상관관계와 미관측 교란 요인으로 넓어진 실제 귀무 분포를 추정 |

다음 장인 [16장. 희소 모형과 라쏘](16-sparse-modeling-lasso.md)에서는 변수가 표본 수보다 훨씬 많은 고차원 데이터($p \gg n$)에서 $\ell_1$ 벌점을 이용해 변수 선택과 추정을 동시에 수행하는 방법을 살펴봅니다.
