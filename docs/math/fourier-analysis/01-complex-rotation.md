---
title: 1. 복소수, 오일러 공식과 회전 행렬
tags: [math, fourier-analysis]
---

# 1. 복소수, 오일러 공식과 회전 행렬

1장에서는 푸리에 해석 전체를 지탱하는 가장 기본적인 기하학적 엔진인 **복소수와 회전**을 다룹니다.

흔히 복소수(complex number)를 방정식 $x^2 + 1 = 0$ 의 해를 억지로 만들기 위해 도입한 추상적인 수라고 생각하기 쉽습니다. 하지만 Brad Osgood이 강조하듯, 푸리에 해석과 신호처리, 그리고 현대 딥러닝에서 복소수가 강력한 이유는 대수가 아니라 **기하학**에 있습니다. 실수 $x$ 의 곱셈이 수직선 위에서의 크기 확대·축소(scaling)라면, 복소수 $z$ 의 곱셈은 2차원 평면 위에서의 **크기 확대·축소와 회전(rotation)을 동시에 표현하는 연산**입니다. 특히 크기가 $1$ 인 복소수 $e^{i\theta}$ 를 곱하는 일은 2차원 회전 행렬 $R(\theta)$ 를 곱하는 일과 완전히 똑같습니다.

이 장에서는 복소평면의 기본 연산에서 출발해 오일러 공식 $e^{i\theta} = \cos\theta + i\sin\theta$ 를 유도하고, 복소 곱셈이 2차원 회전 행렬 및 고차원 블록 대각 회전 행렬(block-diagonal rotation matrix)과 어떻게 동형(isomorphic)을 이루는지 살펴봅니다. 마지막으로 회전이 벡터의 길이와 내적을 보존하며 두 회전 벡터의 내적이 **상대 각도(relative angle)** 에만 의존한다는 성질을 증명합니다. 이 성질은 뒤이어 등장할 푸리에 급수·변환의 직교 기저뿐 아니라 LLM의 회전 위치 인코딩(RoPE)으로 곧바로 이어집니다.

!!! info "원문과 자료"

    - 주 교재: Brad Osgood, *Lectures on the Fourier Transform and Its Applications* (Stanford EE 261 Lecture Notes / AMS) — 1장 Introduction, 복소 지수와 주기성 기초
    - 공식 강의 페이지 및 무료 PDF: <https://see.stanford.edu/Course/EE261>, <https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf>

---

## 1. 복소평면과 복소수 연산

### 1.1 직교 좌표와 복소평면

허수 단위(imaginary unit) $i$ 는 $i^2 = -1$ 을 만족하는 수로 정의합니다(전기공학이나 신호처리에서는 전류 기호와 구분하기 위해 $j$ 로 적기도 하지만, 여기서는 수학·Osgood 교재 관례를 따라 $i$ 를 씁니다). 임의의 복소수 $z \in \mathbb{C}$ 는 두 실수 $x, y \in \mathbb{R}$ 을 이용해 다음과 같이 나타냅니다.

$$
z = x + i y
$$

여기서 $x = \operatorname{Re}(z)$ 를 $z$ 의 **실수부(real part)**, $y = \operatorname{Im}(z)$ 를 **허수부(imaginary part)** 라고 부릅니다. 실수부와 허수부는 둘 다 실수임에 주의하십시오($\operatorname{Im}(z) = y$ 이지 $iy$ 가 아닙니다).

복소수 $z = x + iy$ 를 가로축이 실수축($\operatorname{Re}$), 세로축이 허수축($\operatorname{Im}$)인 2차원 평면 위의 점 또는 원점에서 출발하는 벡터 $(x, y)^\top \in \mathbb{R}^2$ 로 대응시킨 그림을 **복소평면(complex plane)** 이라고 합니다.

### 1.2 켤레 복소수와 절댓값(모듈러스)

복소수 $z = x + iy$ 에 대해 허수부의 부호만 뒤집은 수를 **켤레 복소수(complex conjugate)** 라 하며 $\bar{z}$ 로 표기합니다.

$$
\bar{z} = x - i y
$$

기하학적으로 $\bar{z}$ 는 $z$ 를 실수축(가로축)에 대해 대칭 이동한 점입니다. 원래 복소수 $z$ 와 켤레 복소수 $\bar{z}$ 를 곱하면 허수부가 사라지고 실수 제곱합만 남습니다.

$$
z\bar{z} = (x + iy)(x - iy) = x^2 - (iy)^2 = x^2 + y^2
$$

따라서 원점에서 점 $(x, y)$ 까지의 유클리드 거리인 복소수의 **절댓값(modulus 또는 magnitude)** $|z|$ 는 다음과 같이 정의됩니다.

$$
|z| = \sqrt{x^2 + y^2} = \sqrt{z\bar{z}}
$$

켤레 복소수는 실수부·허수부를 추출하거나 나눗셈을 계산할 때도 유용합니다.

$$
\operatorname{Re}(z) = \frac{z + \bar{z}}{2}, \qquad \operatorname{Im}(z) = \frac{z - \bar{z}}{2i}, \qquad \frac{1}{z} = \frac{\bar{z}}{z\bar{z}} = \frac{\bar{z}}{|z|^2} \quad (z \neq 0)
$$

또한 두 복소수 $u, v \in \mathbb{C}$ 에 대해 $\overline{u + v} = \bar{u} + \bar{v}$, $\overline{uv} = \bar{u}\bar{v}$, 그리고 $|uv| = |u||v|$ 가 성립합니다.

### 1.3 복소 덧셈과 곱셈의 기하적 의미

두 복소수 $z_1 = x_1 + i y_1$ 과 $z_2 = x_2 + i y_2$ 의 덧셈은 2차원 벡터의 덧셈과 완전히 동일합니다.

$$
z_1 + z_2 = (x_1 + x_2) + i(y_1 + y_2)
$$

반면 곱셈은 $i^2 = -1$ 때문에 실수부와 허수부가 서로 교차하며 섞입니다.

$$
z_1 z_2 = (x_1 + i y_1)(x_2 + i y_2) = (x_1 x_2 - y_1 y_2) + i(x_1 y_2 + y_1 x_2)
$$

가장 단순한 예로 $z = x + iy$ 에 허수 단위 $i$ 를 한 번 곱해 봅시다.

$$
i z = i(x + iy) = -y + ix
$$

원래 벡터 $(x, y)$ 가 $(-y, x)$ 로 바뀌었습니다. 이는 원점을 중심으로 **반시계 방향으로 $90^\circ$ ($\pi/2$ 라디안) 회전**한 결과입니다. 한 번 더 $i$ 를 곱하면 $i^2 z = -z = (-x, -y)$ 로 $180^\circ$ 회전이 됩니다. 이 단순한 관찰이 바로 복소 곱셈이 본질적으로 회전 연산임을 보여 주는 첫 번째 단서입니다.

---

## 2. 극좌표 표현과 오일러 공식 $e^{i\theta}$

### 2.1 극좌표 표현

원점이 아닌 복소수 $z = x + iy$ 는 직교 좌표 $(x, y)$ 대신 원점으로부터의 거리 $r = |z| > 0$ 과 양의 실수축으로부터 반시계 방향으로 잰 각도(편각, argument) $\theta = \arg(z)$ 를 써서 **극좌표(polar coordinates)** 로 나타낼 수 있습니다.

$$
x = r\cos\theta, \qquad y = r\sin\theta
$$

이를 $z = x + iy$ 에 대입하면 다음과 같습니다.

$$
z = r(\cos\theta + i\sin\theta)
$$

여기서 각도 $\theta$ 는 $2\pi$ 만큼 더해도 같은 점을 가리키므로 $\theta + 2\pi k$ ($k \in \mathbb{Z}$) 와 동치입니다.

### 2.2 오일러 공식 $e^{i\theta} = \cos\theta + i\sin\theta$

실수 지수 함수 $e^x$ 를 복소수 지수 $e^{i\theta}$ 로 확장하면 푸리에 해석에서 가장 유명한 항등식인 **오일러 공식(Euler's formula)** 을 얻습니다.

$$
e^{i\theta} = \cos\theta + i\sin\theta \qquad (\theta \in \mathbb{R})
$$

이 공식 덕분에 임의의 복소수 $z$ 는 극좌표에서 간결한 지수 형태(polar exponential form)로 적을 수 있습니다.

$$
z = r e^{i\theta}
$$

특히 $r = 1$ 인 복소수 $e^{i\theta}$ 는 모든 실수 $\theta$ 에 대해 크기가 항상 $1$ 입니다.

$$
\left|e^{i\theta}\right| = \sqrt{\cos^2\theta + \sin^2\theta} = 1
$$

즉, $\theta$ 가 변할 때 점 $e^{i\theta}$ 는 복소평면에서 반지름이 $1$ 인 **단위 원(unit circle)** 위를 반시계 방향으로 도는 점의 자취를 그립니다. $\theta = \pi$ 를 대입하면 수학에서 가장 아름다운 등식 중 하나로 꼽히는 오일러 항등식 $e^{i\pi} + 1 = 0$ 을 얻습니다.

<figure markdown>
![단위원 위의 점과 i 곱셈의 회전](images/01-euler-unit-circle.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 단위원 위의 $e^{i\theta}$ 와 $i$ 곱셈</span>

왼쪽은 $\theta = \pi/3$ 일 때 점 $e^{i\theta}$ 입니다. 가로 성분이 $\cos\theta$, 세로 성분이 $\sin\theta$ 입니다. 오른쪽은 $z = 2 + i$ 에 $i$ 를 거듭 곱한 결과입니다. 길이는 그대로이고 방향만 $90^\circ$ 씩 돕니다.
</figcaption>
</figure>

??? note "수식 배경과 전개: 테일러 급수로 오일러 공식 $e^{i\theta} = \cos\theta + i\sin\theta$ 유도하기"

    왜 지수 함수 $e^{i\theta}$ 가 삼각함수 $\cos\theta + i\sin\theta$ 와 정확히 같아지는지 멱급수(테일러 급수)를 통해 단계별로 확인합니다.

    **1단계: 실수 지수·삼각함수의 매클로린 급수**

    모든 실수 $u \in \mathbb{R}$ 에 대해 수렴하는 $e^u$, $\cos\theta$, $\sin\theta$ 의 $0$ 중심 테일러 급수(매클로린 급수)는 다음과 같습니다.

    $$
    e^u = \sum_{n=0}^{\infty} \frac{u^n}{n!} = 1 + u + \frac{u^2}{2!} + \frac{u^3}{3!} + \frac{u^4}{4!} + \frac{u^5}{5!} + \cdots
    $$

    $$
    \cos\theta = \sum_{k=0}^{\infty} \frac{(-1)^k \theta^{2k}}{(2k)!} = 1 - \frac{\theta^2}{2!} + \frac{\theta^4}{4!} - \cdots, \qquad \sin\theta = \sum_{k=0}^{\infty} \frac{(-1)^k \theta^{2k+1}}{(2k+1)!} = \theta - \frac{\theta^3}{3!} + \frac{\theta^5}{5!} - \cdots
    $$

    **2단계: $u = i\theta$ 대입 및 $i$ 의 거듭제곱 정리**

    복소 지수 $e^{i\theta}$ 를 위 멱급수에 $u = i\theta$ 를 대입한 값으로 정의합니다. 이때 $i$ 의 거듭제곱은 주기 $4$ 로 순환합니다: $i^0 = 1$, $i^1 = i$, $i^2 = -1$, $i^3 = -i$, $i^4 = 1$, $\dots$

    $$
    e^{i\theta} = 1 + (i\theta) + \frac{(i\theta)^2}{2!} + \frac{(i\theta)^3}{3!} + \frac{(i\theta)^4}{4!} + \frac{(i\theta)^5}{5!} + \cdots
    $$

    각 항의 $i^n$ 을 계산하면 다음과 같이 부호와 허수 단위가 교대로 나타납니다.

    $$
    e^{i\theta} = 1 + i\theta - \frac{\theta^2}{2!} - i\frac{\theta^3}{3!} + \frac{\theta^4}{4!} + i\frac{\theta^5}{5!} - \cdots
    $$

    **3단계: 짝수 차수(실수부)와 홀수 차수(허수부) 분리**

    급수가 절대 수렴하므로 항의 순서를 재배열하여 실수항(짝수 차수)과 허수항(홀수 차수)으로 묶을 수 있습니다.

    $$
    e^{i\theta} = \left(1 - \frac{\theta^2}{2!} + \frac{\theta^4}{4!} - \cdots\right) + i\left(\theta - \frac{\theta^3}{3!} + \frac{\theta^5}{5!} - \cdots\right)
    $$

    괄호 안의 첫 번째 식은 $\cos\theta$ 의 급수이고, 두 번째 식은 $\sin\theta$ 의 급수이므로 곧바로 오일러 공식을 얻습니다.

    $$
    e^{i\theta} = \cos\theta + i\sin\theta
    $$

    같은 방식으로 $\theta$ 대신 $-\theta$ 를 대입하면 $\cos(-\theta) = \cos\theta$, $\sin(-\theta) = -\sin\theta$ 이므로 $e^{-i\theta} = \cos\theta - i\sin\theta$ 가 되며, 이는 곧 $\overline{e^{i\theta}} = e^{-i\theta}$ 임을 뜻합니다.

### 2.3 곱셈이 곧 회전인 이유와 삼각함수의 복소 표현

두 극좌표 복소수 $z_1 = r_1 e^{i\alpha}$ 와 $z_2 = r_2 e^{i\beta}$ 를 곱하면 지수 법칙 $e^{i\alpha}e^{i\beta} = e^{i(\alpha+\beta)}$ 에 의해 다음이 성립합니다.

$$
z_1 z_2 = (r_1 r_2)\, e^{i(\alpha + \beta)}
$$

즉, **두 복소수를 곱하면 길이는 서로 곱해지고($r_1 r_2$), 각도는 서로 더해집니다($\alpha + \beta$)**. 이 한 줄에서 복잡한 삼각함수 덧셈 정리가 자연스럽게 따라 나옵니다.

$$
e^{i(\alpha+\beta)} = e^{i\alpha}e^{i\beta} = (\cos\alpha + i\sin\alpha)(\cos\beta + i\sin\beta) = (\cos\alpha\cos\beta - \sin\alpha\sin\beta) + i(\sin\alpha\cos\beta + \cos\alpha\sin\beta)
$$

실수부와 허수부를 비교하면 $\cos(\alpha+\beta)$ 와 $\sin(\alpha+\beta)$ 의 덧셈 공식을 별도 암기 없이 유도할 수 있으며, $\alpha = \beta = \theta$ 를 $n$ 번 반복하면 **드 무아브르 공식(De Moivre's formula)** 을 얻습니다.

$$
(\cos\theta + i\sin\theta)^n = \left(e^{i\theta}\right)^n = e^{i n\theta} = \cos(n\theta) + i\sin(n\theta)
$$

또한 $e^{i\theta} = \cos\theta + i\sin\theta$ 와 $e^{-i\theta} = \cos\theta - i\sin\theta$ 를 더하고 빼면 삼각함수를 복소 지수의 선형 결합으로 바꿀 수 있습니다. 이 두 식은 [2. 주기 함수와 푸리에 급수](02-fourier-series.md)에서 삼각 급수와 복소 푸리에 급수를 오가는 핵심 다리 역할을 합니다.

$$
\cos\theta = \frac{e^{i\theta} + e^{-i\theta}}{2}, \qquad \sin\theta = \frac{e^{i\theta} - e^{-i\theta}}{2i}
$$

---

## 3. 2D 회전 행렬과 블록 대각 회전

### 3.1 복소 곱셈과 2D 회전 행렬 $R(\theta)$ 의 동형성

복소수 $z = x_1 + i x_2$ 는 2차원 열벡터 $\mathbf{x} = \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} \in \mathbb{R}^2$ 와 일대일로 대응합니다. 이제 크기가 $1$ 인 복소수 $e^{i\theta}$ 를 $z$ 에 곱하는 연산 $z' = e^{i\theta} z$ 가 실수 벡터 $\mathbf{x}$ 에는 어떤 선형 변환으로 작용하는지 확인해 봅시다.

복소수 $z' = x_1' + i x_2'$ 를 실수부와 허수부로 풀어 쓰면 다음과 같은 $2 \times 2$ 행렬-벡터 곱과 완전히 같아집니다.

$$
\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

이 $2 \times 2$ 행렬을 각도 $\theta$ 만큼의 **2차원 회전 행렬(2D rotation matrix)** 이라 부르며 $R(\theta)$ 로 표기합니다.

$$
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
$$

??? note "수식 배경과 전개: 복소 곱셈 $e^{i\theta} z$ 에서 2D 회전 행렬 $R(\theta)$ 도출하기"

    단위 복소수 $e^{i\theta}$ 를 곱하는 연산이 왜 정확히 행렬 $R(\theta)$ 의 곱셈이 되는지 성분별로 전개합니다.

    **1단계: $e^{i\theta}$ 와 $z$ 의 대수적 전개**

    $z = x_1 + i x_2$ 와 $e^{i\theta} = \cos\theta + i\sin\theta$ 를 분배법칙으로 곱합니다.

    $$
    z' = e^{i\theta} z = (\cos\theta + i\sin\theta)(x_1 + i x_2) = x_1\cos\theta + i x_2\cos\theta + i x_1\sin\theta + i^2 x_2\sin\theta
    $$

    여기서 $i^2 = -1$ 을 적용해 실수항과 허수항($i$ 가 붙은 항)을 묶습니다.

    $$
    z' = (x_1\cos\theta - x_2\sin\theta) + i(x_1\sin\theta + x_2\cos\theta)
    $$

    **2단계: 실수 2D 열벡터로 번역**

    새로운 복소수 $z' = x_1' + i x_2'$ 의 실수부와 허수부를 각각 읽으면 두 개의 선형 방정식을 얻습니다.

    $$
    x_1' = (\cos\theta) x_1 + (-\sin\theta) x_2, \qquad x_2' = (\sin\theta) x_1 + (\cos\theta) x_2
    $$

    이를 행렬 표기로 묶으면 정확히 $R(\theta)\mathbf{x}$ 가 됩니다.

    $$
    \begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
    $$

    **3단계: 복소 곱셈과 행렬 곱셈의 구조적 대응(동형 사상)**

    일반적인 복소수 $a + ib$ 를 곱하는 연산 역시 행렬 $\begin{pmatrix} a & -b \\ b & a \end{pmatrix}$ 를 곱하는 것과 같습니다. 특히 두 복소수의 곱셈은 대응하는 $2 \times 2$ 행렬들의 행렬 곱셈과 정확히 일치합니다.
    - $1 \leftrightarrow \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} = \mathbf{I}_2$ (항등 변환)
    - $i \leftrightarrow \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} = R(\pi/2)$ ($90^\circ$ 회전 행렬)
    - $e^{i\theta} \leftrightarrow R(\theta)$ ($\theta$ 회전 행렬)

    즉, 기저 벡터 $\mathbf{e}_1 = (1, 0)^\top$ 은 $(\cos\theta, \sin\theta)^\top$ 으로, $\mathbf{e}_2 = (0, 1)^\top$ 은 $(-\sin\theta, \cos\theta)^\top$ 으로 이동하며 두 열벡터는 여전히 크기가 $1$ 이고 서로 직교합니다.

### 3.2 회전 행렬의 대수적 성질과 $SO(2)$

$R(\theta)$ 는 복소 단위 원 위의 곱셈 구조를 그대로 물려받아 다음과 같은 깔끔한 대수적 성질을 가집니다(자세한 직교 행렬 이론은 [선형대수](../linear-algebra/index.md)를 참고하십시오).

1. **항등원**: $R(0) = \mathbf{I}_2$ (각도 $0$ 회전은 아무것도 바꾸지 않습니다).
2. **각도의 덧셈 법칙(가환군)**: 각도 $\beta$ 만큼 회전한 뒤 $\alpha$ 만큼 다시 회전하면 총 $\alpha + \beta$ 만큼 회전한 것과 같습니다.

$$
R(\alpha)R(\beta) = R(\alpha + \beta) = R(\beta)R(\alpha)
$$

3. **직교성(orthogonality)과 역행렬**: $R(\theta)$ 의 전치 행렬 $R(\theta)^\top$ 은 $\sin\theta$ 의 부호만 반대가 되므로 각도 $-\theta$ 회전과 같고, 이것이 곧 역행렬입니다.

$$
R(\theta)^\top = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix} = \begin{pmatrix} \cos(-\theta) & -\sin(-\theta) \\ \sin(-\theta) & \cos(-\theta) \end{pmatrix} = R(-\theta) = R(\theta)^{-1}
$$

4. **행렬식(determinant)**: $\det R(\theta) = \cos^2\theta - (-\sin\theta)\sin\theta = \cos^2\theta + \sin^2\theta = 1$ 입니다. 반사(reflection) 없이 방향(orientation)과 넓이를 보존하는 회전만을 모은 집합을 2차원 특수 직교군 $SO(2)$ 라고 합니다.

### 3.3 고차원 벡터로의 확장: 블록 대각 회전 행렬

지금까지는 2차원 평면($\mathbb{R}^2 \cong \mathbb{C}$)을 다루었습니다. 그렇다면 LLM의 임베딩이나 어텐션 헤드처럼 차원 $d$ 가 짝수($d = 2K$)인 고차원 공간 $\mathbb{R}^d$ 에서는 복소 회전을 어떻게 적용할까요?

가장 자연스럽고 계산 효율적인 방법은 $d$ 차원 벡터 $\mathbf{x} \in \mathbb{R}^d$ 를 $K = d/2$ 개의 서로 겹치지 않는 **2차원 좌표 쌍(pair)** 으로 쪼개는 것입니다.

$$
\mathbf{x} = \begin{pmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_{d-2} \\ x_{d-1} \end{pmatrix}
\;\longleftrightarrow\;
\mathbf{z} = \begin{pmatrix} x_0 + i x_1 \\ x_2 + i x_3 \\ \vdots \\ x_{d-2} + i x_{d-1} \end{pmatrix} \in \mathbb{C}^{d/2}
$$

이제 $j$ 번째 2차원 쌍 $(x_{2j}, x_{2j+1})^\top$ ($j = 0, 1, \dots, K-1$) 에 서로 다른 회전 각도 $\phi_j$ 를 각각 적용하면, 전체 $d \times d$ 변환 행렬은 $2 \times 2$ 회전 행렬들이 대각선 위에 블록으로 나열된 **블록 대각 회전 행렬(block-diagonal rotation matrix)** 이 됩니다.

$$
\mathbf{R}(\phi_0, \dots, \phi_{K-1}) = \begin{pmatrix} R(\phi_0) & \mathbf{0} & \cdots & \mathbf{0} \\ \mathbf{0} & R(\phi_1) & \cdots & \mathbf{0} \\ \vdots & \vdots & \ddots & \vdots \\ \mathbf{0} & \mathbf{0} & \cdots & R(\phi_{K-1}) \end{pmatrix} \in \mathbb{R}^{d \times d}
$$

각 $2 \times 2$ 블록이 서로 독립적인 좌표 쌍에만 작용하므로 행렬 전체가 빽빽한 $d \times d$ 행렬 곱셈($O(d^2)$ 연산)을 요구하지 않습니다. 실제로는 $d/2$ 개의 2차원 벡터에 각각 $\cos\phi_j$ 와 $\sin\phi_j$ 를 곱하고 짝수·홀수 성분을 교차해 더하는 **$O(d)$ 연산**만으로 구현할 수 있습니다.

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} = \begin{pmatrix} x_{2j}\cos\phi_j - x_{2j+1}\sin\phi_j \\ x_{2j}\sin\phi_j + x_{2j+1}\cos\phi_j \end{pmatrix} \qquad (j = 0, 1, \dots, K-1)
$$

---

## 4. 회전의 내적 불변성과 상대 각도 성질

### 4.1 노름 보존과 동시 회전의 내적 불변성

직교 행렬의 가장 중요한 기하학적 성질은 **벡터의 길이(노름)와 두 벡터 사이의 각도·내적을 바꾸지 않는다는 것**입니다. 먼저 임의의 벡터 $\mathbf{x} \in \mathbb{R}^d$ 에 블록 대각 회전 행렬 $\mathbf{R}$ 을 적용해도 유클리드 노름 $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top \mathbf{x}}$ 은 그대로 유지됩니다.

$$
\|\mathbf{R}\mathbf{x}\|_2^2 = (\mathbf{R}\mathbf{x})^\top (\mathbf{R}\mathbf{x}) = \mathbf{x}^\top \mathbf{R}^\top \mathbf{R}\mathbf{x} = \mathbf{x}^\top \mathbf{I}_d \mathbf{x} = \|\mathbf{x}\|_2^2
$$

또한 두 벡터 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ 를 **같은** 회전 행렬 $\mathbf{R}$ 로 함께 회전시키면 내적 역시 전혀 변하지 않습니다. 이를 회전 변환의 **내적 불변성(inner product invariance)** 이라고 합니다.

$$
\langle \mathbf{R}\mathbf{u}, \mathbf{R}\mathbf{v} \rangle = (\mathbf{R}\mathbf{u})^\top (\mathbf{R}\mathbf{v}) = \mathbf{u}^\top (\mathbf{R}^\top \mathbf{R})\mathbf{v} = \mathbf{u}^\top \mathbf{v} = \langle \mathbf{u}, \mathbf{v} \rangle
$$

기하학적으로 직관적인 사실입니다. 평면 위의 두 화살표를 통째로 같은 각도만큼 돌려놓아도 각 화살표의 길이와 두 화살표 사이의 사잇각은 변하지 않기 때문입니다.

### 4.2 서로 다른 각도로 회전할 때: 상대 각도 성질

이제 한 걸음 더 나아가 두 벡터 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^d$ 를 **서로 다른 위치** $m, n$ 에 비례하는 각도로 회전시키는 상황을 생각해 봅시다. $j$ 번째 2차원 쌍에 기본 각속도(주파수) $\theta_j$ 를 배정하고, 위치 $m$ 의 벡터는 $\mathbf{R}_m = \mathbf{R}(m\theta_0, \dots, m\theta_{K-1})$ 로, 위치 $n$ 의 벡터는 $\mathbf{R}_n = \mathbf{R}(n\theta_0, \dots, n\theta_{K-1})$ 로 회전합니다.

이때 회전된 두 벡터 $\mathbf{R}_m \mathbf{q}$ 와 $\mathbf{R}_n \mathbf{k}$ 의 내적을 계산하면 절대 위치 $m, n$ 이 개별적으로 사라지고 **상대 위치 차이 $n - m$ 에만 의존하는 식**이 나타납니다.

$$
(\mathbf{R}_m \mathbf{q})^\top (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_m^\top \mathbf{R}_n \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{n-m} \mathbf{k}
$$

복소수 관점에서도 똑같은 구조가 한눈에 보입니다. 복소 벡터 공간 $\mathbb{C}^K$ 의 에르미트 내적(Hermitian inner product) $\langle u, v \rangle_{\mathbb{C}} = u\bar{v}$ 의 실수부를 취하면 2차원 실수 벡터의 표준 내적과 정확히 일치하기 때문입니다. $u = u_1 + i u_2$, $v = v_1 + i v_2$ 라 두면 다음이 성립합니다.

$$
\operatorname{Re}(u \bar{v}) = \operatorname{Re}\bigl((u_1 + i u_2)(v_1 - i v_2)\bigr) = u_1 v_1 + u_2 v_2 = \mathbf{u}^\top \mathbf{v}
$$

따라서 복소수 $q, k \in \mathbb{C}$ 에 각각 회전 $e^{i m\theta}, e^{i n\theta}$ 를 곱한 뒤 내적의 실수부를 취하면 $\overline{e^{i n\theta} k} = e^{-i n\theta}\bar{k}$ 이므로 다음 식을 얻습니다.

$$
\operatorname{Re}\!\left((e^{i m\theta} q)\,\overline{(e^{i n\theta} k)}\right) = \operatorname{Re}\!\left(e^{i(m-n)\theta} q\bar{k}\right)
$$

이 식은 복소수의 켤레 대칭성 때문에 $\operatorname{Re}(w) = \operatorname{Re}(\bar{w})$ 를 쓰면 $\operatorname{Re}\bigl(e^{i(n-m)\theta} \bar{q} k\bigr)$ 와도 같으며, 결과적으로 두 벡터의 내적은 **오직 상대 거리 $n - m$ 의 함수**가 됩니다.

??? note "수식 배경과 전개: 블록 대각 회전 행렬의 직교성과 상대 위치 내적 유도"

    블록 대각 회전 행렬 $\mathbf{R}_m$ 이 실제로 직교 행렬이고, 왜 $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$ 이 성립하는지 단계별로 확인합니다.

    **1단계: 블록 대각 행렬의 전치와 곱셈 규칙**

    크기가 같은 블록 대각 행렬 $A = \operatorname{diag}(A_0, A_1, \dots, A_{K-1})$ 과 $B = \operatorname{diag}(B_0, B_1, \dots, B_{K-1})$ 에 대해, 전치와 행렬 곱셈은 각 대각 블록에 독립적으로 적용됩니다.

    $$
    A^\top = \operatorname{diag}\!\left(A_0^\top, A_1^\top, \dots, A_{K-1}^\top\right), \qquad A B = \operatorname{diag}\!\left(A_0 B_0, A_1 B_1, \dots, A_{K-1} B_{K-1}\right)
    $$

    **2단계: $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$ 유도**

    $\mathbf{R}_m$ 의 $j$ 번째 블록은 $R(m\theta_j)$ 이고 $\mathbf{R}_n$ 의 $j$ 번째 블록은 $R(n\theta_j)$ 입니다. 1단계의 블록 규칙과 2D 회전 행렬의 성질 $R(\alpha)^\top = R(-\alpha)$, $R(\alpha)R(\beta) = R(\alpha+\beta)$ 를 각 블록 $j$ 마다 적용합니다.

    $$
    \mathbf{R}_m^\top \mathbf{R}_n = \operatorname{diag}_{j=0}^{K-1}\!\left(R(m\theta_j)^\top R(n\theta_j)\right) = \operatorname{diag}_{j=0}^{K-1}\!\left(R(-m\theta_j) R(n\theta_j)\right) = \operatorname{diag}_{j=0}^{K-1}\!\left(R\bigl((n-m)\theta_j\bigr)\right) = \mathbf{R}_{n-m}
    $$

    특히 $n = m$ 이면 $(n - m)\theta_j = 0$ 이므로 $\mathbf{R}_m^\top \mathbf{R}_m = \mathbf{R}_0 = \mathbf{I}_d$ 가 되어, $\mathbf{R}_m$ 이 $d$ 차원 전체에서 직교 행렬임이 증명됩니다.

    **3단계: 내적 계산과 좌표 쌍별 분해**

    벡터 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^d$ 를 각각 2차원 부분벡터 $\mathbf{q}^{(j)} = (q_{2j}, q_{2j+1})^\top$, $\mathbf{k}^{(j)} = (k_{2j}, k_{2j+1})^\top$ 로 나누면 내적은 $K$ 개 평면에서의 내적 합으로 분해됩니다.

    $$
    (\mathbf{R}_m \mathbf{q})^\top (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_m^\top \mathbf{R}_n \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{n-m} \mathbf{k} = \sum_{j=0}^{K-1} \left(\mathbf{q}^{(j)}\right)^\top R\bigl((n-m)\theta_j\bigr)\,\mathbf{k}^{(j)}
    $$

    우변 어디에도 절대 위치 $m$ 이나 $n$ 이 따로 등장하지 않고, 오직 상대 위치 차이 $(n - m)$ 만 들어갑니다. 즉, $(m, n) = (1, 3)$ 이든 $(m, n) = (100, 102)$ 이든 거리가 $2$ 칸으로 같다면 회전된 벡터들의 내적 값은 완전히 동일합니다.

---

## 5. 구체적 수치 예제

수식을 손으로 직접 계산해 보며 복소 곱셈, 회전 행렬, 그리고 블록 대각 회전의 상대 각도 불변성을 확인해 봅시다.

### 5.1 예제 1: 2D 회전의 두 가지 표현 ($60^\circ$ 회전)

2차원 벡터 $\mathbf{x} = \begin{pmatrix} \sqrt{3} \\ 1 \end{pmatrix} \in \mathbb{R}^2$ 를 원점을 중심으로 반시계 방향으로 $\theta = \frac{\pi}{3}$ ($60^\circ$) 회전시켜 봅시다. 먼저 $\mathbf{x}$ 의 길이는 $\|\mathbf{x}\|_2 = \sqrt{(\sqrt{3})^2 + 1^2} = \sqrt{4} = 2$ 이며, 원래 각도는 $\frac{\pi}{6}$ ($30^\circ$) 입니다.

**방법 1: 복소수 곱셈으로 계산하기**

벡터 $\mathbf{x}$ 에 대응하는 복소수는 $z = \sqrt{3} + i$ 이고, 회전 연산자에 해당하는 단위 복소수는 다음과 같습니다.

$$
e^{i\pi/3} = \cos\frac{\pi}{3} + i\sin\frac{\pi}{3} = \frac{1}{2} + i\frac{\sqrt{3}}{2}
$$

두 복소수를 곱하면 다음과 같습니다.

$$
z' = e^{i\pi/3} z = \left(\frac{1}{2} + i\frac{\sqrt{3}}{2}\right)(\sqrt{3} + i) = \left(\frac{\sqrt{3}}{2} - \frac{\sqrt{3}}{2}\right) + i\left(\frac{1}{2} + \frac{3}{2}\right) = 0 + 2i = 2i
$$

기하학적으로 $30^\circ$ 방향에 있던 길이 $2$ 인 벡터가 $60^\circ$ 회전하여 $90^\circ$ 방향(양의 허수축)의 길이 $2$ 인 벡터 $2i$ 가 되었습니다.

**방법 2: 2D 회전 행렬로 계산하기**

같은 각도 $\theta = \frac{\pi}{3}$ 에 대한 회전 행렬 $R(\pi/3)$ 을 구성해 $\mathbf{x}$ 에 곱합니다.

$$
R(\pi/3)\mathbf{x} = \begin{pmatrix} \frac{1}{2} & -\frac{\sqrt{3}}{2} \\ \frac{\sqrt{3}}{2} & \frac{1}{2} \end{pmatrix} \begin{pmatrix} \sqrt{3} \\ 1 \end{pmatrix} = \begin{pmatrix} \frac{\sqrt{3}}{2} - \frac{\sqrt{3}}{2} \\ \frac{3}{2} + \frac{1}{2} \end{pmatrix} = \begin{pmatrix} 0 \\ 2 \end{pmatrix}
$$

복소수 곱셈 결과 $0 + 2i$ 와 정확히 같은 좌표 $(0, 2)^\top$ 를 얻었고, 노름 역시 $\|R(\pi/3)\mathbf{x}\|_2 = \sqrt{0^2 + 2^2} = 2 = \|\mathbf{x}\|_2$ 로 보존되었습니다.

### 5.2 예제 2: 4차원 블록 대각 회전과 상대 거리 불변 내적

이제 $d = 4$ ($K = 2$ 개 쌍) 공간에서 두 개의 주파수 $\theta_0 = \frac{\pi}{4}$ ($45^\circ$), $\theta_1 = \frac{\pi}{12}$ ($15^\circ$) 를 부여한 블록 대각 회전 $\mathbf{R}_m = \operatorname{diag}\bigl(R(m\pi/4),\, R(m\pi/12)\bigr)$ 을 생각해 봅시다. 두 벡터를 다음과 같이 정합니다.

$$
\mathbf{q} = \begin{pmatrix} 1 \\ 0 \\ 1 \\ 0 \end{pmatrix}, \qquad \mathbf{k} = \begin{pmatrix} 1 \\ 1 \\ 0 \\ 1 \end{pmatrix}
$$

먼저 이론식 $\mathbf{q}^\top \mathbf{R}_{n-m}\mathbf{k}$ 를 사용해 상대 거리가 $\Delta = n - m = 2$ 일 때의 내적을 미리 구해 봅시다.
- 쌍 $0$ ($\Delta\theta_0 = \frac{\pi}{2}$): $R(\pi/2)\begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} -1 \\ 1 \end{pmatrix}$. 이를 $\mathbf{q}^{(0)} = (1, 0)^\top$ 과 내적하면 $-1$ 입니다.
- 쌍 $1$ ($\Delta\theta_1 = \frac{\pi}{6}$): $R(\pi/6)\begin{pmatrix} 0 \\ 1 \end{pmatrix} = \begin{pmatrix} \sqrt{3}/2 & -1/2 \\ 1/2 & \sqrt{3}/2 \end{pmatrix}\begin{pmatrix} 0 \\ 1 \end{pmatrix} = \begin{pmatrix} -1/2 \\ \sqrt{3}/2 \end{pmatrix}$. 이를 $\mathbf{q}^{(1)} = (1, 0)^\top$ 과 내적하면 $-\frac{1}{2}$ 입니다.
- 따라서 거리가 $2$ 인 모든 위치 쌍에서 내적은 항상 $-1 + \left(-\frac{1}{2}\right) = -1.5$ 가 되어야 합니다.

실제로 서로 다른 두 절대 위치 쌍 $(m, n) = (1, 3)$ 과 $(m, n) = (2, 4)$ 를 직접 계산해 비교해 봅시다.

| 위치 쌍 $(m, n)$ | 회전된 쿼리 $\mathbf{R}_m\mathbf{q}$ | 회전된 키 $\mathbf{R}_n\mathbf{k}$ | 쌍별 내적 합 $(\mathbf{R}_m\mathbf{q})^\top (\mathbf{R}_n\mathbf{k})$ |
| --- | --- | --- | --- |
| $(1, 3)$ ($n-m=2$) | $\bigl(\frac{\sqrt{2}}{2},\, \frac{\sqrt{2}}{2},\, \cos\frac{\pi}{12},\, \sin\frac{\pi}{12}\bigr)^\top$ | $\bigl(-\sqrt{2},\, 0,\, -\frac{\sqrt{2}}{2},\, \frac{\sqrt{2}}{2}\bigr)^\top$ | $-1 + \frac{\sqrt{2}}{2}\!\left(\sin\frac{\pi}{12} - \cos\frac{\pi}{12}\right) = -1 - \sin\frac{\pi}{6} = -1.5$ |
| $(2, 4)$ ($n-m=2$) | $\bigl(0,\, 1,\, \frac{\sqrt{3}}{2},\, \frac{1}{2}\bigr)^\top$ | $\bigl(-1,\, -1,\, -\frac{\sqrt{3}}{2},\, \frac{1}{2}\bigr)^\top$ | $\bigl(0(-1) + 1(-1)\bigr) + \bigl(-\frac{3}{4} + \frac{1}{4}\bigr) = -1 - 0.5 = -1.5$ |

위치 $(1, 3)$ 에서의 회전된 벡터들과 위치 $(2, 4)$ 에서의 회전된 벡터들은 좌표값이 전혀 다르지만, 내적은 정확히 $-1.5$ 로 일치합니다.

<figure markdown>
![두 좌표 쌍에서 본 블록 대각 회전](images/01-block-rotation.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 예제 2의 회전을 쌍별 평면에서 본 모습</span>

파랑은 $(m, n) = (1, 3)$, 주황은 $(2, 4)$ 입니다. 화살표의 방향은 다르지만 쿼리와 키의 사잇각은 같습니다. 쌍 0 의 사잇각은 $135^\circ$, 쌍 1 은 $120^\circ$ 입니다. 쌍별 내적 $-1$ 과 $-0.5$ 를 더하면 두 경우 모두 $-1.5$ 입니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

1. **RoPE(회전 위치 인코딩)의 수학적 본질**: [RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md)과 [Scaled Dot-Product Attention](../../ai/attention/01-scaled-dot-product.md)에서 쿼리 $\mathbf{q}$ 와 키 $\mathbf{k}$ 의 위치 정보를 주입하는 표준 방식은, 4절에서 유도한 블록 대각 회전 $\mathbf{R}_m$ 을 각 토큰 위치 $m$ 에 곱하는 것입니다. 덕분에 어텐션 로짓 $(\mathbf{R}_m\mathbf{q})^\top (\mathbf{R}_n\mathbf{k}) = \mathbf{q}^\top \mathbf{R}_{n-m}\mathbf{k}$ 는 **절대 위치에 무관하고 오직 토큰 간 상대 거리 $n-m$ 에만 의존**하며, 벡터의 노름도 바뀌지 않아 학습이 안정적입니다.
2. **다중 주파수 기저와 긴 문맥 확장(Long-Context Scaling)**: 실제 LLM에서는 $K = d/2$ 개의 2차원 회전 쌍에 $\theta_j = b^{-2j/d}$ 처럼 기하급수적으로 느려지는 각속도(주파수)를 배정합니다. 빠른 주파수 쌍($j \approx 0$)은 인접 토큰의 세밀한 순서를, 느린 주파수 쌍($j \approx K-1$)은 먼 거리의 문맥을 추적하며, [긴 문맥 확장](../../ai/llm-techniques/02-long-context.md)에서 다루는 위치 보간(PI), NTK-aware 스케일링, YaRN 등은 모두 이 회전 각속도 $\theta_j$ 를 재조정해 긴 시퀀스에서의 위상 겹침(주기 초과)을 방지하는 기법입니다.
3. **고차원 회전 기하에서 푸리에 해석으로**: 이 장에서는 고정된 유한 개수의 주파수 $\theta_j$ 로 2차원 평면을 회전하는 경우를 보았습니다. 이제 $e^{i 2\pi k t / T}$ 와 같은 회전 복소 지수들을 **시간 $t$ 에 대한 기저 함수(basis functions)** 로 삼아 임의의 신호를 주파수별로 분해하면, 곧바로 [2. 주기 함수와 푸리에 급수](02-fourier-series.md)와 [7. AI의 회전 위치 인코딩과 주파수 기저](07-rope-frequency-ai.md)의 핵심 주제로 넘어가게 됩니다.

---

## 정리

- **복소평면과 복소 곱셈**: 복소수 $z = x + iy$ 는 2차원 평면의 점 $(x, y)^\top$ 에 대응하며, 두 복소수를 곱하면 극좌표의 길이 $r$ 은 곱해지고 편각 $\theta$ 는 더해집니다.
- **오일러 공식**: $e^{i\theta} = \cos\theta + i\sin\theta$ 는 단위 원 위의 점을 나타내며, 삼각함수는 $\cos\theta = \frac{e^{i\theta}+e^{-i\theta}}{2}$, $\sin\theta = \frac{e^{i\theta}-e^{-i\theta}}{2i}$ 로 복소 지수의 조합으로 표현됩니다.
- **회전 행렬과의 동형성**: 단위 복소수 $e^{i\theta}$ 를 곱하는 연산은 2차원 회전 행렬 $R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$ 과 동형이며, $R(\theta)^\top = R(-\theta) = R(\theta)^{-1}$ 를 만족하는 직교 행렬입니다.
- **블록 대각 회전과 상대 각도 내적**: $d = 2K$ 차원 벡터를 $K$ 개의 2차원 쌍으로 나누어 회전하는 블록 대각 행렬 $\mathbf{R}_m$ 은 노름과 내적을 보존하며, 서로 다른 위치 $m, n$ 에 대해 $(\mathbf{R}_m\mathbf{q})^\top (\mathbf{R}_n\mathbf{k}) = \mathbf{q}^\top \mathbf{R}_{n-m}\mathbf{k}$ 라는 상대 위치 성질을 만족합니다.

다음 장인 [2. 주기 함수와 푸리에 급수](02-fourier-series.md)에서는 오일러 공식으로 표현되는 복소 지수 함수 $e^{2\pi i k t / T}$ 들이 함수 공간에서 **서로 직교(orthogonal)** 한다는 사실을 이용해, 임의의 주기 함수를 회전 성분들의 합으로 분해하는 방법을 배웁니다. 직교 행렬과 내적 공간의 기본 성질은 [선형대수](../linear-algebra/index.md)에서, 이 장의 회전 기하가 실제 LLM 위치 인코딩으로 확장되는 과정은 [RoPE: 회전 위치 인코딩](../../ai/llm-techniques/01-rope.md) 및 [7. AI의 회전 위치 인코딩과 주파수 기저](07-rope-frequency-ai.md)에서 확인할 수 있습니다.
