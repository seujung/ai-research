---
title: 4. 결합 엔트로피, 조건부 엔트로피, 상호정보량
tags: [math, information-theory]
---

# 4. 결합 엔트로피, 조건부 엔트로피, 상호정보량

1~3장에서는 하나의 확률변수 $X$ 가 가진 불확실성 $H(X)$ 와 두 분포 사이의 차이 $D_{\mathrm{KL}}(P \| Q)$ 를 다뤘습니다.
4장에서는 **서로 얽혀 있는 두 확률변수 $(X, Y)$** 로 시선을 넓힙니다.
예를 들어 내일의 날씨 $X$ 와 우산 판매량 $Y$, 혹은 입력 문장 $X$ 와 신경망의 은닉 표현 $Z$ 처럼 두 변수가 독립이 아니라면 한 변수를 관측했을 때 다른 변수의 불확실성이 줄어듭니다.
이 관계를 정밀하게 재는 도구가 **결합 엔트로피 $H(X, Y)$**, **조건부 엔트로피 $H(Y \mid X)$**, 그리고 **상호정보량 $I(X; Y)$** 입니다.
더 나아가 정보가 변환 파이프라인을 거치며 절대 새로 생겨나지 않는다는 **데이터 처리 부등식(Data Processing Inequality)** 까지 살펴봅니다.

!!! info "원문과 자료"

    - 주 교재: David J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003) — Chapter 8 *Dependent Random Variables*, Chapter 2 *Probability, Entropy, and Inference*
    - 공식 무료 PDF: <http://www.inference.phy.cam.ac.uk/mackay/itila/>

---

## 1. 결합 엔트로피와 주변 엔트로피

### 1.1 결합 분포와 주변 분포

두 이산 확률변수 $X \in \mathcal{X}$ 와 $Y \in \mathcal{Y}$ 가 동시에 어떤 값을 가지는지는 **결합 확률분포(joint probability distribution)** $p(x, y) = P(X = x, Y = y)$ 로 주어집니다.
결합 분포에서 한쪽 변수를 모두 더해 소거하면 각각의 **주변 확률분포(marginal probability distribution)** 를 얻습니다.

$$
p(x) = \sum_{y \in \mathcal{Y}} p(x, y), \qquad p(y) = \sum_{x \in \mathcal{X}} p(x, y)
$$

$X$ 와 $Y$ 가 **독립(independent)** 이라는 것은 모든 $(x, y)$ 에 대해 $p(x, y) = p(x)p(y)$ 가 성립함을 뜻합니다.
반대로 두 변수가 강하게 얽혀 있을수록 $p(x, y)$ 는 곱 $p(x)p(y)$ 에서 크게 벗어납니다.

### 1.2 결합 엔트로피의 정의와 부등식

두 변수 $(X, Y)$ 의 순서쌍 전체를 하나의 새로운 확률변수로 보고 섀넌 엔트로피를 계산한 값이 **결합 엔트로피(joint entropy)** $H(X, Y)$ 입니다.

$$
H(X, Y) = -\sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} p(x, y) \log_2 p(x, y)
$$

관례상 $0 \log_2 0 = 0$ 으로 둡니다. 결합 엔트로피는 $(X, Y)$ 쌍 전체를 무손실로 기록하는 데 필요한 평균 최소 비트 수로 해석할 수 있습니다.

결합 엔트로피는 다음 두 기본 부등식을 만족합니다.

$$
\max\big(H(X),\, H(Y)\big) \le H(X, Y) \le H(X) + H(Y)
$$

- **왼쪽 부등식**: 두 변수를 함께 아는 것이 한 변수만 아는 것보다 불확실할 수는 없습니다. 등호는 한 변수가 다른 변수의 결정적 함수일 때(예: $Y = f(X)$ 이면 $H(X, Y) = H(X)$) 성립합니다.
- **오른쪽 부등식(준가법성, subadditivity)**: 두 변수를 따로 압축해 이어 붙이는 비용 $H(X) + H(Y)$ 보다 함께 압축하는 비용 $H(X, Y)$ 가 작거나 같습니다. 등호는 $X$ 와 $Y$ 가 서로 독립일 때만 성립합니다.

---

## 2. 조건부 엔트로피와 연쇄 법칙

### 2.1 조건부 엔트로피의 정의

이제 $X = x$ 라는 값을 이미 관측했다고 가정합시다. 이때 남은 $Y$ 의 조건부 분포 $p(y \mid x) = \frac{p(x, y)}{p(x)}$ 에 대한 엔트로피를 **특정 사건 $X = x$ 가 주어졌을 때의 조건부 엔트로피**라 합니다.

$$
H(Y \mid X = x) = -\sum_{y \in \mathcal{Y}} p(y \mid x) \log_2 p(y \mid x)
$$

전체 $X$ 에 대해 이 값을 $p(x)$ 로 가중 평균한 것이 **조건부 엔트로피(conditional entropy)** $H(Y \mid X)$ 입니다.

$$
H(Y \mid X) = \sum_{x \in \mathcal{X}} p(x)\, H(Y \mid X = x) = -\sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} p(x, y) \log_2 p(y \mid x)
$$

직관적으로 $H(Y \mid X)$ 는 "$X$ 를 먼저 알려준 뒤에도 여전히 남아 있는 $Y$ 의 평균 불확실성"입니다.
따라서 다음 성질을 가집니다.

- **비음수성과 0 조건**: $H(Y \mid X) \ge 0$ 이며, $H(Y \mid X) = 0$ 인 것은 $Y$ 가 $X$ 의 결정적 함수일 때(즉, 모든 $x$ 에 대해 $p(y \mid x)$ 가 한 점에만 $1$ 을 가질 때)뿐입니다.
- **비대칭성**: 일반적으로 $H(Y \mid X) \neq H(X \mid Y)$ 입니다. 예를 들어 $Y = X^2$ 이고 $X \in \{-1, 1\}$ 이 동일 확률이면, $X$ 를 알면 $Y$ 가 확정되므로 $H(Y \mid X) = 0$ 이지만 $Y = 1$ 을 알아도 $X$ 의 부호는 모르므로 $H(X \mid Y) = 1\text{ bit}$ 입니다.

### 2.2 엔트로피 연쇄 법칙(Chain Rule)

결합 엔트로피와 조건부 엔트로피는 확률의 곱셈 법칙 $p(x, y) = p(x)p(y \mid x)$ 에 대응되는 **엔트로피 연쇄 법칙**으로 연결됩니다.

$$
H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)
$$

말로 풀면 "$(X, Y)$ 를 함께 압축하는 평균 비트 수는 먼저 $X$ 를 보내는 비트 수 $H(X)$ 에, $X$ 를 아는 상태에서 $Y$ 의 나머지 불확실성을 보내는 비트 수 $H(Y \mid X)$ 를 더한 것과 같다"는 뜻입니다.

이 법칙은 $n$ 개의 확률변수 $X_1, X_2, \dots, X_n$ 으로 그대로 일반화됩니다.

$$
H(X_1, X_2, \dots, X_n) = \sum_{i=1}^{n} H(X_i \mid X_1, \dots, X_{i-1})
$$

??? note "수식 배경과 전개: 엔트로피 연쇄 법칙과 축소 부등식(Conditioning Reduces Entropy)"

    여기서는 두 가지 핵심 명제를 수식으로 증명하고, 조건부 엔트로피에서 초심자가 자주 혼동하는 함정 하나를 짚습니다.

    **1단계: 엔트로피 연쇄 법칙 증명**

    결합 엔트로피 정의에서 출발해 확률의 곱셈 법칙 $p(x, y) = p(x)p(y \mid x)$ 를 대입합니다. ($p(x, y) > 0$ 인 항만 합산합니다.)

    $$
    \begin{aligned}
    H(X, Y) &= -\sum_{x, y} p(x, y) \log_2 p(x, y) \\
            &= -\sum_{x, y} p(x, y) \log_2 \big(p(x)\, p(y \mid x)\big) \\
            &= -\sum_{x, y} p(x, y) \log_2 p(x) - \sum_{x, y} p(x, y) \log_2 p(y \mid x)
    \end{aligned}
    $$

    첫 번째 항은 $y$ 에 대해 합산하면 주변 분포 $\sum_y p(x, y) = p(x)$ 가 되므로 정확히 $H(X)$ 입니다.

    $$
    -\sum_{x} \left(\sum_{y} p(x, y)\right) \log_2 p(x) = -\sum_{x} p(x) \log_2 p(x) = H(X)
    $$

    두 번째 항은 $p(x, y) = p(x)p(y \mid x)$ 를 다시 풀어 쓰면 조건부 엔트로피의 정의와 일치합니다.

    $$
    -\sum_{x} p(x) \sum_{y} p(y \mid x) \log_2 p(y \mid x) = H(Y \mid X)
    $$

    따라서 $H(X, Y) = H(X) + H(Y \mid X)$ 가 성립합니다. $x$ 와 $y$ 의 역할을 바꾸면 $H(Y) + H(X \mid Y)$ 도 동일하게 얻어집니다.

    **2단계: 조건화는 평균적으로 엔트로피를 줄인다 ($H(Y \mid X) \le H(Y)$)**

    $H(Y) - H(Y \mid X)$ 의 차이를 계산해 봅시다. $H(Y) = -\sum_{x, y} p(x, y) \log_2 p(y)$ 로 고쳐 쓰면 두 항이 하나의 합으로 묶입니다.

    $$
    \begin{aligned}
    H(Y) - H(Y \mid X) &= -\sum_{x, y} p(x, y) \log_2 p(y) + \sum_{x, y} p(x, y) \log_2 p(y \mid x) \\
                       &= \sum_{x, y} p(x, y) \log_2 \frac{p(y \mid x)}{p(y)} \\
                       &= \sum_{x, y} p(x, y) \log_2 \frac{p(x, y)}{p(x)p(y)} \\
                       &= D_{\mathrm{KL}}\big(p(x, y) \,\|\, p(x)p(y)\big)
    \end{aligned}
    $$

    3장에서 배운 깁스 부등식(Gibbs' inequality)에 의해 KL 발산은 항상 $0$ 이상이고, 두 분포가 완전히 같을 때만 $0$ 입니다.

    $$
    H(Y) - H(Y \mid X) = D_{\mathrm{KL}}\big(p(x, y) \,\|\, p(x)p(y)\big) \ge 0 \implies H(Y \mid X) \le H(Y)
    $$

    여기서 등호는 모든 $(x, y)$ 에 대해 $p(x, y) = p(x)p(y)$, 즉 $X$ 와 $Y$ 가 독립일 때만 성립합니다.

    **3단계: 주의할 점 — 특정 사건 $X = x$ 에서는 불확실성이 오히려 커질 수 있다**

    평균값 $H(Y \mid X)$ 는 항상 $H(Y)$ 이하이지만, **개별 관측값 $x$ 에 대한** $H(Y \mid X = x)$ 는 $H(Y)$ 보다 클 수 있습니다.
    예를 들어 $p(0, 0) = \frac{1}{2},\; p(0, 1) = 0,\; p(1, 0) = \frac{1}{4},\; p(1, 1) = \frac{1}{4}$ 인 분포를 봅시다.

    - 주변 분포는 $p(Y = 0) = \frac{3}{4},\; p(Y = 1) = \frac{1}{4}$ 이므로 $H(Y) = -\frac{3}{4}\log_2\frac{3}{4} - \frac{1}{4}\log_2\frac{1}{4} \approx 0.8113\text{ bits}$ 입니다.
    - $X = 0$ 을 관측하면 $Y$ 는 반드시 $0$ 이므로 $H(Y \mid X = 0) = 0\text{ bits}$ 로 줄어듭니다.
    - 반면 $X = 1$ 을 관측하면 $p(Y = 0 \mid X = 1) = p(Y = 1 \mid X = 1) = \frac{1}{2}$ 이 되어 $H(Y \mid X = 1) = 1.0\text{ bit} > 0.8113\text{ bits}$ 로 오히려 불확실성이 커집니다!
    - 그럼에도 평균을 내면 $H(Y \mid X) = \frac{1}{2}(0) + \frac{1}{2}(1) = 0.5\text{ bits} < 0.8113\text{ bits}$ 가 되어 전체적으로는 불확실성이 줄어듭니다.

---

## 3. 상호정보량(Mutual Information)

### 3.1 정의와 여러 등가 표현

**상호정보량(mutual information)** $I(X; Y)$ 는 한 확률변수 $X$ 를 알았을 때 다른 확률변수 $Y$ 의 불확실성이 평균적으로 얼마나 감소하는지를 나타냅니다.

$$
I(X; Y) = H(Y) - H(Y \mid X)
$$

연쇄 법칙 $H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)$ 를 사용하면 상호정보량을 네 가지 동치 형태로 쓸 수 있습니다.

$$
\begin{aligned}
I(X; Y) &= H(Y) - H(Y \mid X) \\
        &= H(X) - H(X \mid Y) \\
        &= H(X) + H(Y) - H(X, Y) \\
        &= D_{\mathrm{KL}}\big(p(x, y) \,\|\, p(x)p(y)\big) = \sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} p(x, y) \log_2 \frac{p(x, y)}{p(x)p(y)}
\end{aligned}
$$

세 번째 식 $H(X) + H(Y) - H(X, Y)$ 를 벤 다이어그램으로 그리면 직관적입니다.
$X$ 의 원 넓이가 $H(X)$, $Y$ 의 원 넓이가 $H(Y)$, 두 원의 합집합 넓이가 $H(X, Y)$ 일 때, **두 원이 겹치는 교집합의 넓이**가 바로 $I(X; Y)$ 이고, 겹치지 않는 순수 나머지 부분이 $H(X \mid Y)$ 와 $H(Y \mid X)$ 입니다.
(단, MacKay가 강조하듯 변수가 3개 이상일 때는 벤 다이어그램의 3중 교집합에 해당하는 항이 음수가 될 수 있으므로, 두 변수일 때만 직관적 보조 도구로 쓰는 것이 안전합니다.)

<figure markdown>
![엔트로피, 조건부 엔트로피, 상호정보량의 관계를 나타낸 막대 그림](images/04-entropy-bars.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 엔트로피와 상호정보량의 포함 관계</span>

5절 수치 예제의 값을 실제 비율로 그렸습니다. $H(X)=1$ 과 $H(Y)=1.5613$ 이 겹치는 구간이 $I(X;Y)=0.75$ bit 입니다. 겹치지 않는 부분이 $H(X \mid Y)=0.25$ 와 $H(Y \mid X)=0.8113$ 이고, 전체 길이가 $H(X,Y)=1.8113$ 입니다.
</figcaption>
</figure>

### 3.2 상호정보량의 핵심 성질

1. **대칭성(Symmetry)**: $I(X; Y) = I(Y; X)$. $X$ 가 $Y$ 에 대해 담고 있는 정보량과 $Y$ 가 $X$ 에 대해 담고 있는 정보량은 항상 같습니다.
2. **비음수성(Non-negativity)**: $I(X; Y) = D_{\mathrm{KL}}(p(x, y) \| p(x)p(y)) \ge 0$. 등호는 $X$ 와 $Y$ 가 독립일 때만 성립합니다.
3. **자기 상호정보량과 상한**: $X = Y$ 이면 $H(X \mid X) = 0$ 이므로 $I(X; X) = H(X)$ 입니다. 즉 **엔트로피는 자기 자신과의 상호정보량**입니다. 또한 $H(X \mid Y) \ge 0$ 과 $H(Y \mid X) \ge 0$ 이므로 항상 다음이 성립합니다.

$$
0 \le I(X; Y) \le \min\big(H(X),\, H(Y)\big)
$$

4. **연쇄 법칙(Chain Rule for Mutual Information)**: 세 번째 변수 $Z$ 를 조건으로 건 **조건부 상호정보량(conditional mutual information)** 은 다음과 같이 정의됩니다.

$$
I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) = \sum_{z} p(z)\, D_{\mathrm{KL}}\big(p(x, y \mid z) \,\|\, p(x \mid z)p(y \mid z)\big) \ge 0
$$

조건부 상호정보량은 $Z$ 를 이미 알고 있는 상태에서 $Y$ 를 추가로 알게 되었을 때 $X$ 에 대한 불확실성이 줄어드는 양입니다. 이를 이용하면 상호정보량의 연쇄 법칙을 얻습니다.

$$
I(X_1, X_2; Y) = I(X_1; Y) + I(X_2; Y \mid X_1)
$$

??? note "수식 배경과 전개: KL 발산으로서의 상호정보량과 연쇄 법칙 유도"

    **1단계: 네 가지 등가식 연결**

    KL 발산 표현에서 출발해 나머지 세 표현이 자동으로 나옴을 확인합니다. $p(x, y) > 0$ 인 항들에 대해 로그 안의 분수를 쪼갭니다.

    $$
    \begin{aligned}
    D_{\mathrm{KL}}\big(p(x, y) \,\|\, p(x)p(y)\big)
    &= \sum_{x, y} p(x, y) \log_2 \frac{p(x, y)}{p(x)p(y)} \\
    &= \sum_{x, y} p(x, y) \Big(\log_2 p(x, y) - \log_2 p(x) - \log_2 p(y)\Big) \\
    &= -\left(-\sum_{x, y} p(x, y)\log_2 p(x, y)\right) + \left(-\sum_x p(x)\log_2 p(x)\right) + \left(-\sum_y p(y)\log_2 p(y)\right) \\
    &= H(X) + H(Y) - H(X, Y)
    \end{aligned}
    $$

    여기에 $H(X, Y) = H(X) + H(Y \mid X)$ 를 대입하면 $H(X)$ 가 소거되어 $H(Y) - H(Y \mid X)$ 가 되고, $H(X, Y) = H(Y) + H(X \mid Y)$ 를 대입하면 $H(X) - H(X \mid Y)$ 가 됩니다.
    이 유도는 상호정보량이 "결합 분포 $p(x, y)$ 가 독립 가정 $p(x)p(y)$ 로부터 얼마나 멀리 떨어져 있는지"를 재는 KL 발산이라는 본질적 의미를 드러냅니다.

    **2단계: 상호정보량의 연쇄 법칙 유도**

    $(X_1, X_2)$ 와 $Y$ 사이의 상호정보량을 엔트로피 차이로 쓰고, 엔트로피 연쇄 법칙을 두 번 적용합니다.

    $$
    \begin{aligned}
    I(X_1, X_2; Y) &= H(X_1, X_2) - H(X_1, X_2 \mid Y) \\
                   &= \big(H(X_1) + H(X_2 \mid X_1)\big) - \big(H(X_1 \mid Y) + H(X_2 \mid X_1, Y)\big) \\
                   &= \big(H(X_1) - H(X_1 \mid Y)\big) + \big(H(X_2 \mid X_1) - H(X_2 \mid X_1, Y)\big) \\
                   &= I(X_1; Y) + I(X_2; Y \mid X_1)
    \end{aligned}
    $$

    일반화하면 $n$ 개 변수에 대해 $I(X_1, \dots, X_n; Y) = \sum_{i=1}^n I(X_i; Y \mid X_1, \dots, X_{i-1})$ 가 됩니다.

---

## 4. 데이터 처리 부등식(Data Processing Inequality)

### 4.1 마르코프 연쇄와 부등식의 진술

세 확률변수 $X, Y, Z$ 가 이 순서대로 **마르코프 연쇄(Markov chain)** $X \to Y \to Z$ 를 이룬다는 것은, $Y$ 가 주어졌을 때 $X$ 와 $Z$ 가 조건부 독립이라는 뜻입니다.

$$
p(x, y, z) = p(x)\, p(y \mid x)\, p(z \mid y) \iff p(z \mid x, y) = p(z \mid y)
$$

즉 $Z$ 의 생성 과정이 오직 중간 변수 $Y$ 에만 의존하고, $X$ 를 직접 엿보지 못할 때 $X \to Y \to Z$ 가 성립합니다.
대표적인 예로 원신호 $X$ 를 잡음 채널로 보내 $Y$ 를 받은 뒤, 수신기에서 $Y$ 를 필터링하거나 요약해 $Z = g(Y)$ 를 계산하는 경우를 들 수 있습니다.

**데이터 처리 부등식(Data Processing Inequality, DPI)** 은 이 상황에서 다음을 보장합니다.

$$
X \to Y \to Z \implies I(X; Y) \ge I(X; Z) \quad \text{및} \quad I(Y; Z) \ge I(X; Z)
$$

특별히 $Z = g(Y)$ 인 결정적 함수라면 항상 $X \to Y \to g(Y)$ 가 성립하므로 다음을 얻습니다.

$$
I\big(X; g(Y)\big) \le I(X; Y)
$$

이는 정보 이론에서 가장 철학적이면서도 실용적인 법칙 중 하나입니다.
**"관측 데이터 $Y$ 에 아무리 영리한 후처리 $g(\cdot)$ 를 가해도, 원래 대상 $X$ 에 대해 $Y$ 가 원래 품고 있던 것보다 더 많은 정보를 새로 만들어낼 수는 없다."**
오직 불필요한 정보를 버려 요약할 뿐, 정보량은 유지되거나 줄어들기만 합니다.

### 4.2 등호 조건과 충분통계량

그렇다면 언제 $I(X; g(Y)) = I(X; Y)$ 로 정보 손실 없이 압축할 수 있을까요?
DPI에서 등호가 성립할 필요충분조건은 $I(X; Y \mid Z) = 0$, 즉 역방향으로도 마르코프 연쇄 $X \to Z \to Y$ 가 성립하는 것입니다.
통계학에서 이러한 요약 $Z = g(Y)$ 를 $X$ 에 대한 **충분통계량(sufficient statistic)** 이라 부릅니다.
예를 들어 동전을 $n$ 번 던진 전체 수열 $Y = (y_1, \dots, y_n)$ 에서 앞면이 나온 총횟수 $Z = \sum_{i=1}^n y_i$ 만 남겨도 동전 편향 확률 $X = \theta$ 에 대한 정보 $I(\theta; Y) = I(\theta; Z)$ 는 전혀 줄어들지 않습니다.

??? note "수식 배경과 전개: 데이터 처리 부등식 증명"

    **1단계: $I(X; Y, Z)$ 를 두 가지 순서로 전개**

    앞에서 유도한 상호정보량의 연쇄 법칙 $I(X; A, B) = I(X; A) + I(X; B \mid A)$ 를 $I(X; Y, Z)$ 에 두 가지 순서로 적용합니다. (대칭성에 의해 $I(X; Y, Z) = I(Y, Z; X)$ 이므로 두 번째 변수 묶음에도 연쇄 법칙이 동일하게 적용됩니다.)

    - 순서 A ($Y$ 먼저, 그다음 $Z$):

    $$
    I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y)
    $$

    - 순서 B ($Z$ 먼저, 그다음 $Y$):

    $$
    I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z)
    $$

    **2단계: 마르코프 조건 대입**

    $X \to Y \to Z$ 가 마르코프 연쇄이면 $Y$ 가 주어졌을 때 $X$ 와 $Z$ 가 조건부 독립이므로 $p(x, z \mid y) = p(x \mid y)p(z \mid y)$ 입니다.
    조건부 상호정보량의 정의에 대입하면 로그 안이 $\log_2 1 = 0$ 이 됩니다.

    $$
    I(X; Z \mid Y) = \sum_{y} p(y)\, D_{\mathrm{KL}}\big(p(x, z \mid y) \,\|\, p(x \mid y)p(z \mid y)\big) = 0
    $$

    따라서 순서 A 와 순서 B 를 같다고 놓으면 다음 항등식을 얻습니다.

    $$
    I(X; Y) = I(X; Z) + I(X; Y \mid Z)
    $$

    **3단계: 비음수성 적용 및 조건부 엔트로피 부등식**

    조건부 상호정보량은 KL 발산의 평균이므로 항상 $I(X; Y \mid Z) \ge 0$ 입니다. 그러므로 즉시 다음이 따라 나옵니다.

    $$
    I(X; Y) \ge I(X; Z)
    $$

    양변에서 $H(X)$ 를 빼고 부호를 뒤집으면 조건부 엔트로피 관점의 부등식도 얻습니다.

    $$
    H(X) - H(X \mid Y) \ge H(X) - H(X \mid Z) \implies H(X \mid Y) \le H(X \mid Z)
    $$

    즉 마르코프 연쇄가 한 단계 더 진행될수록 원래 변수 $X$ 에 대한 잔여 불확실성 $H(X \mid \cdot)$ 은 줄어들 수 없고 커지거나 같기만 합니다.

---

## 5. 구체적 수치 예제: 비대칭 결합 분포와 후처리 정보 손실

이론을 숫자로 직접 확인해 봅시다. 입력 $X \in \{0, 1\}$ 를 보내면 수신값 $Y \in \{0, 1, 2\}$ 중 하나가 도착하는 시스템을 생각해 봅시다. 여기서 $Y = 1$ 은 송신 비트가 중간에 흐려져 판독이 모호해진 상태입니다. 결합 분포 $p(x, y)$ 가 다음과 같다고 합니다.

| $p(x, y)$ | $Y = 0$ | $Y = 1$ | $Y = 2$ | 주변 확률 $p(x)$ |
| :---: | :---: | :---: | :---: | :---: |
| $X = 0$ | $3/8$ | $1/8$ | $0$ | $1/2$ |
| $X = 1$ | $0$ | $1/8$ | $3/8$ | $1/2$ |
| 주변 확률 $p(y)$ | $3/8$ | $1/4$ | $3/8$ | 합 $= 1$ |

### 5.1 주변 엔트로피와 결합 엔트로피 계산

1. **$X$ 의 엔트로피**: $p(0) = p(1) = \frac{1}{2}$ 이므로

$$
H(X) = -\frac{1}{2}\log_2\frac{1}{2} - \frac{1}{2}\log_2\frac{1}{2} = 1\text{ bit}
$$

2. **$Y$ 의 엔트로피**: $p(Y) = (\frac{3}{8}, \frac{1}{4}, \frac{3}{8})$ 이므로

$$
H(Y) = -2 \cdot \frac{3}{8}\log_2\frac{3}{8} - \frac{1}{4}\log_2\frac{1}{4} = \frac{3}{4}(3 - \log_2 3) + \frac{1}{2} = \frac{11}{4} - \frac{3}{4}\log_2 3 \approx 1.5613\text{ bits}
$$

3. **결합 엔트로피 $H(X, Y)$**: $0$ 이 아닌 네 칸의 확률은 $\frac{3}{8}, \frac{1}{8}, \frac{1}{8}, \frac{3}{8}$ 입니다.

$$
H(X, Y) = -2 \cdot \frac{3}{8}\log_2\frac{3}{8} - 2 \cdot \frac{1}{8}\log_2\frac{1}{8} = \frac{3}{4}(3 - \log_2 3) + \frac{3}{4} = 3 - \frac{3}{4}\log_2 3 \approx 1.8113\text{ bits}
$$

실제로 $H(X, Y) \approx 1.8113 < 1 + 1.5613 = H(X) + H(Y)$ 로 준가법성이 성립합니다.

### 5.2 조건부 엔트로피와 상호정보량 계산

4. **조건부 엔트로피 $H(Y \mid X)$**:
   - $X = 0$ 일 때 $p(Y \mid X=0) = (\frac{3}{4}, \frac{1}{4}, 0)$ 이므로 $H(Y \mid X=0) = -\frac{3}{4}\log_2\frac{3}{4} - \frac{1}{4}\log_2\frac{1}{4} \approx 0.8113\text{ bits}$.
   - $X = 1$ 일 때 $p(Y \mid X=1) = (0, \frac{1}{4}, \frac{3}{4})$ 이므로 동일하게 $H(Y \mid X=1) \approx 0.8113\text{ bits}$.
   - 평균을 내면 $H(Y \mid X) = \frac{1}{2}(0.8113) + \frac{1}{2}(0.8113) \approx 0.8113\text{ bits}$ 입니다.

5. **조건부 엔트로피 $H(X \mid Y)$**:
   - $Y = 0$ 이면 반드시 $X = 0$ 이므로 $H(X \mid Y = 0) = 0$.
   - $Y = 1$ 이면 $p(X=0 \mid Y=1) = \frac{1/8}{1/4} = \frac{1}{2},\; p(X=1 \mid Y=1) = \frac{1}{2}$ 이므로 $H(X \mid Y = 1) = 1\text{ bit}$.
   - $Y = 2$ 이면 반드시 $X = 1$ 이므로 $H(X \mid Y = 2) = 0$.
   - 따라서 가중 평균은 깔끔한 유리수로 떨어집니다.

$$
H(X \mid Y) = \frac{3}{8}(0) + \frac{1}{4}(1) + \frac{3}{8}(0) = \frac{1}{4} = 0.25\text{ bits}
$$

6. **상호정보량 $I(X; Y)$ 와 연쇄 법칙 검증**:
   - $I(X; Y) = H(X) - H(X \mid Y) = 1 - 0.25 = 0.75\text{ bits}$ (정확한 값!).
   - 다른 공식으로 검산해도 일치합니다: $H(Y) - H(Y \mid X) \approx 1.5613 - 0.8113 = 0.75\text{ bits}$, $H(X) + H(Y) - H(X, Y) \approx 1 + 1.5613 - 1.8113 = 0.75\text{ bits}$.
   - 연쇄 법칙도 성립합니다: $H(X) + H(Y \mid X) \approx 1 + 0.8113 = 1.8113 = H(X, Y)$, $H(Y) + H(X \mid Y) \approx 1.5613 + 0.25 = 1.8113 = H(X, Y)$.

### 5.3 후처리에 의한 데이터 처리 부등식 확인

이제 수신기에서 $Y$ 를 이진 결정값 $Z = g(Y) = \mathbf{1}[Y \ge 1]$ 로 단순화(후처리)한다고 합시다. 즉 $Y = 0$ 이면 $Z = 0$, $Y \in \{1, 2\}$ 이면 $Z = 1$ 로 묶습니다. 그러면 마르코프 연쇄 $X \to Y \to Z$ 가 성립합니다.

새로운 결합 분포 $p(x, z)$ 는 다음과 같습니다.
- $p(X=0, Z=0) = \frac{3}{8},\; p(X=0, Z=1) = \frac{1}{8} + 0 = \frac{1}{8}$
- $p(X=1, Z=0) = 0,\; p(X=1, Z=1) = \frac{1}{8} + \frac{3}{8} = \frac{1}{2}$
- 주변 분포: $p(Z=0) = \frac{3}{8},\; p(Z=1) = \frac{5}{8}$

이제 $Z$ 가 주어졌을 때 $X$ 의 조건부 엔트로피를 계산하면:
- $Z = 0$ 이면 $X = 0$ 이 확실하므로 $H(X \mid Z = 0) = 0$.
- $Z = 1$ 이면 $p(X=0 \mid Z=1) = \frac{1/8}{5/8} = \frac{1}{5},\; p(X=1 \mid Z=1) = \frac{4}{5}$ 이므로 $H(X \mid Z = 1) = -\frac{1}{5}\log_2\frac{1}{5} - \frac{4}{5}\log_2\frac{4}{5} \approx 0.7219\text{ bits}$.
- 평균 조건부 엔트로피는 $H(X \mid Z) = \frac{5}{8}(0.7219) \approx 0.4512\text{ bits}$ 입니다.

따라서 후처리 후의 상호정보량은 다음과 같습니다.

$$
I(X; Z) = H(X) - H(X \mid Z) \approx 1 - 0.4512 = 0.5488\text{ bits} < 0.75\text{ bits} = I(X; Y)
$$

$Y = 1$ 과 $Y = 2$ 를 $Z = 1$ 하나로 합치는 순간 두 상태가 지니던 구별 정보가 소실되어 상호정보량이 $0.75\text{ bits}$ 에서 $0.5488\text{ bits}$ 로 감소했음을 수치로 확인할 수 있습니다.

<figure markdown>
![채널과 후처리를 거치는 마르코프 연쇄의 전이 그림](images/04-dpi-postprocess.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 후처리로 줄어드는 상호정보량</span>

화살표의 숫자는 조건부 확률입니다. $Y=1$ (빨간색)은 두 입력에서 모두 올 수 있어 입력을 가리지 못합니다. 후처리 $g$ 가 $Y=1$ 과 $Y=2$ 를 $Z=1$ 로 합치면 $I(X;Y)=0.75$ bit 가 $I(X;Z)=0.5488$ bit 로 줄어듭니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **정보 병목(Information Bottleneck) 이론과 표현 학습**: 나프탈리 티시비(Naftali Tishby)의 정보 병목 프레임워크에서는 입력 $X$, 은닉 표현 $Z$, 정답 레이블 $Y$ 가 마르코프 연쇄 $X \to Z \to \hat{Y}$ 를 이룬다고 보고, 목적함수 $\min_{p(z \mid x)} \big(I(X; Z) - \beta\, I(Z; Y)\big)$ 의 트레이드오프를 분석합니다. 이는 입력의 자질구레한 노이즈는 잊되($I(X; Z)$ 최소화), 정답 예측에 필요한 정보만 남기라($I(Z; Y)$ 최대화)는 원리입니다. 데이터 처리 부등식에 의해 $I(Z; Y) \le I(X; Y)$ 이므로, 레이블에 관한 정보의 절대 상한은 원본 입력 $X$ 자체가 가진 정보량을 넘지 못합니다.

2. **자기지도 학습(Contrastive Learning / InfoNCE)**: 대조 학습에서는 같은 이미지나 문장의 두 변환 뷰 $(X_1, X_2)$ 에 대해 표현 $Z_1 = f_\theta(X_1), Z_2 = f_\theta(X_2)$ 사이의 상호정보량 $I(Z_1; Z_2)$ 의 변분 하한(InfoNCE 손실의 음수)을 최대화합니다. 이때 단순 상수 출력으로 모든 샘플이 뭉개지는 표현 붕괴(collapse)가 일어나면 $H(Z_1)$ 이 $0$ 이 되어 $I(Z_1; Z_2) = 0$ 이 되므로, 음성 샘플(negative pairs)과의 분리가 필수적입니다.

3. **심층 신경망의 정보 손실과 [MLA](../../ai/attention/05-mla.md)·[양자화](../../ai/llm-techniques/09-quantization.md)**: [다층 퍼셉트론(MLP)](../../ai/d2l/03-mlp.md)이나 [Transformer](../../ai/d2l/08-attention-transformer.md)의 은닉층 $X \to h_1 \to h_2 \to \dots \to h_L$ 는 순방향 계산에서 마르코프 연쇄를 이룹니다. 따라서 데이터 처리 부등식에 의해 계층을 거칠수록 원입력에 대한 상호정보량은 $I(X; h_1) \ge I(X; h_2) \ge \dots \ge I(X; h_L)$ 순으로 줄어듭니다. 잔차 연결(residual connection)은 $h_l$ 이 이전 표현을 직접 보존하도록 도와 비가역적 정보 소실을 억제하고, KV 캐시를 저차원으로 압축하는 [Multi-Head Latent Attention(MLA)](../../ai/attention/05-mla.md) 이나 모델 가중치 [양자화](../../ai/llm-techniques/09-quantization.md) 는 다음 토큰 예측 $Y$ 에 대한 $I(Z; Y)$ 손실이 최소인 충분통계량에 가까운 압축을 찾는 문제로 볼 수 있습니다.

4. **자기회귀 언어 모델과 엔트로피 연쇄 법칙**: [RNN](../../ai/d2l/06-rnn.md) 이나 LLM이 토큰 시퀀스 $(W_1, \dots, W_T)$ 를 모델링할 때, 문장 전체의 결합 엔트로피는 연쇄 법칙 $H(W_1, \dots, W_T) = \sum_{t=1}^T H(W_t \mid W_{<t})$ 로 분해됩니다. [긴 문맥(Long Context)](../../ai/llm-techniques/02-long-context.md) 이 주어질수록 과거 문맥 $W_{<t}$ 가 다음 토큰 $W_t$ 와 공유하는 상호정보량 $I(W_t; W_{<t})$ 이 커져 조건부 엔트로피 $H(W_t \mid W_{<t})$ 와 퍼플렉시티(perplexity)가 낮아집니다.

5. **정책 경사와 상호정보량 기반 탐험**: 강화학습([정책 경사](../../ai/rl/11-policy-gradient.md), [RLHF](../../ai/rl/14-preference-rlhf.md))에서도 상태 $S_t$ 와 행동 $A_t$ 의 정책 엔트로피 $H(A_t \mid S_t)$ 를 적정 수준으로 유지해 탐험을 유도하거나, 행동과 미래 상태 간의 상호정보량을 내재적 보상으로 삼아 다양한 스킬을 학습하는 기법들이 활용됩니다.

---

## 정리

- **결합 엔트로피** $H(X, Y)$ 는 두 변수 쌍 전체의 불확실성이며 $\max(H(X), H(Y)) \le H(X, Y) \le H(X) + H(Y)$ 를 만족합니다.
- **조건부 엔트로피** $H(Y \mid X)$ 는 $X$ 를 안 뒤에도 남는 $Y$ 의 평균 불확실성으로, **엔트로피 연쇄 법칙** $H(X, Y) = H(X) + H(Y \mid X)$ 로 결합 엔트로피와 연결됩니다.
- **상호정보량** $I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = D_{\mathrm{KL}}(p(x, y) \| p(x)p(y))$ 는 대칭적이고 항상 $0$ 이상이며, 두 변수가 공유하는 정보량을 측정합니다.
- **데이터 처리 부등식**은 마르코프 연쇄 $X \to Y \to Z$ 에서 $I(X; Y) \ge I(X; Z)$ 를 보장하며, 어떤 후처리도 원본에 대한 새로운 정보를 창출하지 못함을 말해 줍니다.

다음 장인 [5. 잡음 채널 부호화 정리](05-noisy-channel.md)에서는 이 상호정보량의 최댓값을 채널의 고유한 전송 한계인 **채널 용량(channel capacity)** 으로 정의하고, 잡음이 있는 통신로에서도 오류 없이 정보를 전달할 수 있다는 섀넌의 정리를 살펴봅니다. 기초 확률 연산은 [확률론](../probability/index.md)에서, 충분통계량과 추정의 관점은 [통계적 추론](../statistical-inference/index.md)에서, 앞서 다룬 KL 발산의 성질은 [3. 교차 엔트로피와 KL 발산](03-cross-entropy-kl.md)에서 함께 확인할 수 있습니다.
