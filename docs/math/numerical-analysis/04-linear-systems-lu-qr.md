---
title: "4. 선형 연립방정식: LU와 QR 분해"
tags:
  - math
  - numerical-analysis
---

# 4. 선형 연립방정식: LU와 QR 분해

$n \times n$ 정사각 선형 연립방정식 $A\mathbf{x} = \mathbf{b}$ 와 방정식이 미지수보다 많은 과결정(overdetermined) 최소제곱 문제 $\min_{\mathbf{x}} \|A\mathbf{x} - \mathbf{b}\|_2$ 는 과학 계산, 최적화, 머신러닝의 거의 모든 알고리즘 바닥에 자리 잡고 있습니다. 수학 교과서에서는 해를 $\mathbf{x} = A^{-1}\mathbf{b}$ 나 정규 방정식 $\mathbf{x} = (A^\top A)^{-1}A^\top \mathbf{b}$ 로 간단히 적지만, 유한 정밀도 부동소수점 컴퓨터에서 이 수식을 그대로 구현하면 역행렬 계산의 비효율성뿐만 아니라 **작은 피벗에 의한 반올림 오차 폭증**과 **조건수 제곱**이라는 치명적 함정에 빠집니다. 이 장에서는 그 해법인 **부분 피벗팅 LU 분해**와 **하우스홀더·그람-슈미트 QR 분해**의 원리, 그리고 왜 직교 변환이 최소제곱 문제의 수치적 안정성을 지키는지를 단계별로 살펴봅니다.

!!! info "원문과 자료"

    - 주 교재 1: Cleve Moler, *Numerical Computing with MATLAB* — Chapter 2 (Linear Equations) & Chapter 5 (Least Squares), 공식 무료 PDF: <https://www.mathworks.com/moler/chapters/>
    - 주 교재 2: David Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic* (ACM Computing Surveys, Vol. 23, No. 1, 1991)

---

## 1. 왜 $A^{-1}$ 를 직접 구하지 않고 $PA = LU$ 를 쓰는가

정칙 행렬(nonsingular matrix) $A \in \mathbb{R}^{n \times n}$ 와 우변 벡터 $\mathbf{b} \in \mathbb{R}^n$ 에 대해 $A\mathbf{x} = \mathbf{b}$ 를 풀어야 한다고 합시다. 이론적으로는 역행렬 $A^{-1}$ 를 구해 $\mathbf{x} = A^{-1}\mathbf{b}$ 를 곱하면 되지만, 수치해석에서는 절대로 이렇게 풀지 않습니다.

1. **계산 비용**: 가우스 소거법 기반의 LU 분해와 전진·후진 대입으로 $\mathbf{x}$ 를 구하는 데는 약 $\frac{2}{3}n^3$ 번의 부동소수점 연산(flops)이 듭니다. 반면 $A^{-1}$ 전체를 명시적으로 구해 $\mathbf{b}$ 를 곱하면 약 $2n^3$ 번, 즉 **$3$배 더 많은 연산**이 필요합니다. 우변 벡터 $\mathbf{b}_1, \dots, \mathbf{b}_k$ 가 여러 개 주어져도 LU 분해를 단 한 번($\frac{2}{3}n^3$) 수행해 두면 각 우변마다 $2n^2$ 연산만으로 해를 얻을 수 있습니다.
2. **수치적 정확도**: $\mathbf{x} = A^{-1}\mathbf{b}$ 는 가우스 소거법보다 반올림 오차 상계가 나쁘며, 특히 $A$ 가 희소(sparse)하거나 띠 행렬(banded) 구조를 가질 때 $A^{-1}$ 는 조밀(dense) 행렬이 되어 메모리와 정밀도를 모두 잃습니다.

### LU 분해의 대수적 구조

가우스 소거법은 행렬 $A$ 에 기본 행 연산(한 행의 상수배를 아래 행에서 빼는 연산)을 차례로 적용해 **상삼각 행렬(upper triangular matrix)** $U$ 로 바꾸는 과정입니다. 이 소거 계수들을 모아 **단위 하삼각 행렬(unit lower triangular matrix, 주대각 원소가 모두 $1$)** $L$ 에 저장하면 다음 분해를 얻습니다.

$$
A = LU
$$

일단 $A = LU$ 가 구해지면 $A\mathbf{x} = \mathbf{b}$ 는 두 개의 삼각 연립방정식으로 쪼개집니다.

1. **전진 대입(Forward Substitution)**: $L\mathbf{y} = \mathbf{b}$ 를 위에서 아래로 풉니다 ($O(n^2)$).
2. **후진 대입(Backward Substitution)**: $U\mathbf{x} = \mathbf{y}$ 를 아래에서 위로 풉니다 ($O(n^2)$).

??? note "수식 배경과 전개: 가우스 소거 행렬 $M_k$ 의 역행렬에서 부호만 바뀌고 겹침이 생기지 않는 이유"

    크기가 $n \times n$ 인 행렬 $A$ 에 대해 소거 단계 $k \in \{1, \dots, n-1\}$ 을 시작하기 직전의 행렬을 $A^{(k)}$ 라고 합시다($A^{(1)} = A$). $k$번째 열의 대각 아래 원소 $a_{ik}^{(k)}$ ($i = k+1, \dots, n$)를 지우기 위해 정의하는 **승수(multiplier)** 는 다음과 같습니다.

    $$
    l_{ik} = \frac{a_{ik}^{(k)}}{a_{kk}^{(k)}} \quad (i = k+1, \dots, n)
    $$

    여기서 분모 $a_{kk}^{(k)}$ 를 **피벗(pivot)** 이라고 부릅니다. 승수들을 열벡터 $\mathbf{l}_k = [0, \dots, 0, l_{k+1,k}, \dots, l_{nk}]^\top \in \mathbb{R}^n$ 로 모으고, $k$번째 표준 기저 벡터를 $\mathbf{e}_k$ 라고 하면, $k$번째 소거 연산은 **가우스 변환 행렬(Gauss transformation)** $M_k$ 를 왼쪽에 곱하는 것과 같습니다.

    $$
    M_k = I - \mathbf{l}_k \mathbf{e}_k^\top
    $$

    이 행렬 $M_k$ 를 왼쪽에 곱하면 $k$번째 행의 $l_{ik}$ 배가 $i$번째 행에서 빠져 $k$번째 열의 대각 아래가 전부 $0$ 이 됩니다.

    $$
    A^{(k+1)} = M_k A^{(k)}, \qquad U = A^{(n)} = M_{n-1} \cdots M_2 M_1 A
    $$

    이제 양변 왼쪽에 $(M_{n-1} \cdots M_1)^{-1} = M_1^{-1} M_2^{-1} \cdots M_{n-1}^{-1}$ 을 곱해 $L$ 을 찾습니다. 먼저 $M_k$ 의 역행렬부터 구해 봅시다. $\mathbf{l}_k$ 의 $1 \sim k$ 번째 성분이 모두 $0$ 이므로 $\mathbf{e}_k^\top \mathbf{l}_k = 0$ 이 성립합니다. 이를 이용하면 다음을 바로 확인할 수 있습니다.

    $$
    (I - \mathbf{l}_k \mathbf{e}_k^\top)(I + \mathbf{l}_k \mathbf{e}_k^\top) = I - \mathbf{l}_k \mathbf{e}_k^\top + \mathbf{l}_k \mathbf{e}_k^\top - \mathbf{l}_k (\mathbf{e}_k^\top \mathbf{l}_k) \mathbf{e}_k^\top = I
    $$

    따라서 $M_k^{-1} = I + \mathbf{l}_k \mathbf{e}_k^\top$ 로, 승수의 부호만 플러스로 바꾼 형태입니다. 다음으로 이 역행렬들을 인덱스 순서대로 곱해 봅시다. 임의의 $j < k$ 에 대해 $\mathbf{l}_k$ 는 $k+1$ 번째 이후 성분만 $0$ 이 아니므로 $\mathbf{e}_j^\top \mathbf{l}_k = 0$ 입니다!

    $$
    M_j^{-1} M_k^{-1} = (I + \mathbf{l}_j \mathbf{e}_j^\top)(I + \mathbf{l}_k \mathbf{e}_k^\top) = I + \mathbf{l}_j \mathbf{e}_j^\top + \mathbf{l}_k \mathbf{e}_k^\top + \mathbf{l}_j (\mathbf{e}_j^\top \mathbf{l}_k) \mathbf{e}_k^\top = I + \mathbf{l}_j \mathbf{e}_j^\top + \mathbf{l}_k \mathbf{e}_k^\top
    $$

    교차항 $\mathbf{l}_j (\mathbf{e}_j^\top \mathbf{l}_k) \mathbf{e}_k^\top$ 이 정확히 $0$ 으로 사라지므로, 곱셈의 겹침(fill-in) 없이 각 열의 승수들이 그대로 합쳐집니다.

    $$
    L = M_1^{-1} M_2^{-1} \cdots M_{n-1}^{-1} = I + \sum_{k=1}^{n-1} \mathbf{l}_k \mathbf{e}_k^\top = \begin{bmatrix} 1 & 0 & \cdots & 0 \\ l_{21} & 1 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ l_{n1} & l_{n2} & \cdots & 1 \end{bmatrix}
    $$

    단, 이 순수한 형태는 행 교환이 전혀 없을 때의 이야기입니다. 실제 수치 계산에서는 반드시 행을 바꾸는 **피벗팅**을 함께 수행해야 합니다.

---

## 2. 왜 피벗팅이 필수인가: 작은 피벗의 재앙

수학 교과서에서는 피벗 $a_{kk}^{(k)}$ 이 정확히 $0$ 일 때만 행을 바꾼다고 설명하곤 합니다. 그러나 [1장](01-floating-point.md)과 [2장](02-rounding-cancellation.md)에서 보았듯이 컴퓨터의 부동소수점 산술에서는 **$0$ 이 아니더라도 아주 작은 피벗**이 $0$ 피벗만큼이나 치명적입니다.

피벗 $a_{kk}^{(k)}$ 가 아주 작으면 승수 $l_{ik} = a_{ik}^{(k)} / a_{kk}^{(k)}$ 가 거대해집니다. 그러면 소거 식 $a_{ij}^{(k+1)} = a_{ij}^{(k)} - l_{ik} a_{kj}^{(k)}$ 에서 큰 수 $l_{ik} a_{kj}^{(k)}$ 가 더해지거나 빠지면서 원래 $a_{ij}^{(k)}$ 가 가지고 있던 유효숫자가 반올림으로 통째로 밀려나 사라집니다(swamping).

### Worked Example 1: 피벗팅 없는 LU vs 부분 피벗팅 LU (유효숫자 3자리 반올림)

매우 잘 조건화된(well-conditioned, $\kappa_\infty(A) \approx 4$) 다음 $2 \times 2$ 연립방정식을 생각해 봅시다 ($\epsilon = 10^{-4}$).

$$
\begin{bmatrix} 10^{-4} & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
$$

먼저 이 방정식의 정확한 해는 다음과 같습니다.

$$
x_1 = \frac{1}{1 - 10^{-4}} \approx 1.00010, \qquad x_2 = \frac{1 - 2\cdot 10^{-4}}{1 - 10^{-4}} \approx 0.99990
$$

이제 유효숫자 $3$자리 십진 부동소수점 반올림($\mathrm{fl}_3$) 환경에서 두 방식을 비교해 봅시다.

**1) 피벗팅 없는 가우스 소거법:**

피벗이 $a_{11} = 10^{-4}$ 이므로 승수는 $l_{21} = 1 / 10^{-4} = 10000$ 이 됩니다. 두 번째 행에서 첫 번째 행의 $10000$ 배를 빼고 유효숫자 $3$자리로 반올림합니다.

$$
u_{22} = \mathrm{fl}_3(1 - 10000 \times 1) = \mathrm{fl}_3(-9999) = -1.00 \times 10^4
$$

$$
b_2' = \mathrm{fl}_3(2 - 10000 \times 1) = \mathrm{fl}_3(-9998) = -1.00 \times 10^4
$$

$1$ 과 $2$ 가 $-10000$ 에 흡수되어 원래 두 번째 행의 정보가 완전히 소멸했습니다. 후진 대입을 수행하면 다음과 같은 참사가 일어납니다.

$$
x_2 = \frac{-1.00 \times 10^4}{-1.00 \times 10^4} = 1.00, \qquad x_1 = \frac{\mathrm{fl}_3(1 - 1 \times 1.00)}{10^{-4}} = \frac{0}{10^{-4}} = 0.00
$$

실제 해 $x_1 \approx 1.00$ 에 대해 상대 오차 $100\%$ 인 완전히 틀린 답 $x_1 = 0$ 을 얻었습니다! 문제 자체의 조건수는 $4$ 로 지극히 안전하지만, 알고리즘이 작은 피벗을 택한 탓에 불안정해진 것입니다.

**2) 부분 피벗팅(Partial Pivoting) 적용:**

첫 번째 열에서 절댓값이 가장 큰 원소는 $2$행의 $|1| > |10^{-4}|$ 이므로, $1$행과 $2$행을 맞바꿉니다($P = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$).

$$
\begin{bmatrix} 1 & 1 \\ 10^{-4} & 1 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}
$$

이제 피벗이 $1$ 이므로 승수는 $l_{21} = 10^{-4} / 1 = 10^{-4}$ 로 작습니다. 소거를 수행하고 $3$자리로 반올림합니다.

$$
u_{22} = \mathrm{fl}_3(1 - 10^{-4} \times 1) = \mathrm{fl}_3(0.9999) = 1.00, \qquad b_2' = \mathrm{fl}_3(1 - 10^{-4} \times 2) = \mathrm{fl}_3(0.9998) = 1.00
$$

후진 대입의 결과는 다음과 같습니다.

$$
x_2 = \frac{1.00}{1.00} = 1.00, \qquad x_1 = \frac{\mathrm{fl}_3(2 - 1 \times 1.00)}{1} = 1.00
$$

유효숫자 $3$자리 정밀도 안에서 정확한 해 $(1.00, 1.00)^\top$ 를 깔끔하게 얻었습니다.

### 부분 피벗팅 $PA = LU$ 와 성장 인자(Growth Factor)

**부분 피벗팅(Partial Pivoting)** 은 각 소거 단계 $k$ 에서 현재 열의 대각 및 아래 원소 $\{a_{kk}^{(k)}, a_{k+1,k}^{(k)}, \dots, a_{nk}^{(k)}\}$ 중 절댓값이 가장 큰 원소가 있는 행 $p \ge k$ 를 골라 $k$행과 맞바꾸는 전략입니다.

$$
|a_{pk}^{(k)}| = \max_{k \le i \le n} |a_{ik}^{(k)}|
$$

이렇게 하면 분모 $|a_{kk}^{(k)}|$ 가 항상 분자 $|a_{ik}^{(k)}|$ 이상이므로, **모든 승수의 크기가 $1$ 이하**로 억제됩니다.

$$
|l_{ik}| \le 1 \quad (\forall\, i > k)
$$

최종 결과는 행 교환을 기록한 **치환 행렬(permutation matrix)** $P$ 와 함께 다음 분해로 표현됩니다.

$$
PA = LU
$$

$PA = LU$ 를 풀 때는 우변에도 똑같이 행 교환을 적용해 $L\mathbf{y} = P\mathbf{b}$, $U\mathbf{x} = \mathbf{y}$ 순서로 전진·후진 대입을 수행합니다.

??? note "수식 배경과 전개: 부분 피벗팅 LU의 후방 안정성과 성장 인자 $\rho$"

    [3장](03-condition-number.md)에서 다룬 **후방 오차 해석(backward error analysis)** 을 $PA = LU$ 분해에 적용해 봅시다. 계산된 인자 $\hat{L}, \hat{U}$ 를 이용해 구한 해 $\hat{\mathbf{x}}$ 는 원래 행렬 $A$ 가 아니라 살짝 섭동된 행렬 $(A + \Delta A)\hat{\mathbf{x}} = \mathbf{b}$ 의 정확한 해가 됩니다. Wilkinson의 정리에 따르면, 단위 반올림 $u = \frac{1}{2}\epsilon_{\mathrm{mach}}$ 에 대해 섭동 행렬 $\Delta A$ 의 크기는 다음 상계를 만족합니다.

    $$
    \|\Delta A\|_\infty \le c_n \, u \, \|\hat{L}\|_\infty \|\hat{U}\|_\infty \quad \text{또는 성분별} \quad |\Delta A| \le \gamma_n |\hat{L}| |\hat{U}|
    $$

    여기서 $c_n$ 과 $\gamma_n \approx nu$ 는 차원 $n$ 에 대한 다항식 상수입니다. 부분 피벗팅 덕분에 $|\hat{L}_{ij}| \le 1$ 이므로 $\|\hat{L}\|_\infty \le n$ 으로 작게 묶이지만, $\|\hat{U}\|_\infty$ 가 커질 수 있는지 확인해야 합니다. 이를 재기 위해 **성장 인자(growth factor)** $\rho$ 를 정의합니다.

    $$
    \rho = \frac{\max_{i,j,k} |a_{ij}^{(k)}|}{\max_{i,j} |a_{ij}|} \ge \frac{\|U\|_{\max}}{\|A\|_{\max}}
    $$

    부분 피벗팅에서 한 단계마다 $|a_{ij}^{(k+1)}| \le |a_{ij}^{(k)}| + |l_{ik}||a_{kj}^{(k)}| \le 2 \max |a^{(k)}|$ 이므로, 최악의 이론적 상계는 $\rho \le 2^{n-1}$ 까지 커질 수 있습니다(Wilkinson의 반례 행렬처럼 대각 아래가 $-1$, 마지막 열이 $+1$ 인 인위적 행렬에서 실제로 $\rho = 2^{n-1}$ 이 발생합니다).
    
    하지만 실제 응용에서 등장하는 대부분의 행렬에서는 $\rho$ 가 거의 $O(1)$ 이거나 $n$ 이하의 매우 작은 값에 머뭅니다. 따라서 부분 피벗팅 가우스 소거법은 실질적으로 **후방 안정(backward stable)** 한 표준 해법으로 통용되며, 만약 $\rho$ 까지 엄격히 통제해야 하는 특수한 경우에는 행과 열을 모두 교환하는 **완전 피벗팅(complete pivoting)** 이나 직교 변환인 **QR 분해**를 사용합니다.

---

## 3. 최소제곱 문제와 정규 방정식의 함정

이번에는 방정식의 개수 $m$ 이 미지수의 개수 $n$ 보다 많은 과결정 시스템($m > n$)을 다뤄 봅시다.

$$
A \mathbf{x} \approx \mathbf{b}, \qquad A \in \mathbb{R}^{m \times n},\ \mathbf{b} \in \mathbb{R}^m
$$

일반적으로 $\mathbf{b}$ 는 $A$ 의 열공간(column space) $\mathcal{R}(A)$ 바깥에 놓이므로 정확한 해가 존재하지 않습니다. 대신 잔차(residual) 벡터 $\mathbf{r} = \mathbf{b} - A\mathbf{x}$ 의 유클리드 노름을 최소화하는 **선형 최소제곱(linear least squares)** 해를 찾습니다.

$$
\min_{\mathbf{x} \in \mathbb{R}^n} \|A\mathbf{x} - \mathbf{b}\|_2
$$

기하학적으로 최소제곱 해는 $\mathbf{b}$ 를 $A$ 의 열공간 $\mathcal{R}(A)$ 위로 **직교 사영(orthogonal projection)** 한 점 $A\hat{\mathbf{x}}$ 에 대응합니다. 잔차 $\mathbf{r} = \mathbf{b} - A\hat{\mathbf{x}}$ 가 $A$ 의 모든 열과 직교해야 하므로 $A^\top(\mathbf{b} - A\hat{\mathbf{x}}) = \mathbf{0}$ 이 성립하며, 이를 정리하면 유명한 **정규 방정식(normal equations)** 을 얻습니다.

$$
A^\top A \hat{\mathbf{x}} = A^\top \mathbf{b}
$$

$A$ 가 풀 열 랭크($\operatorname{rank}(A) = n$)를 가지면 $A^\top A \in \mathbb{R}^{n \times n}$ 는 대칭 양의 정부호(symmetric positive definite, SPD) 행렬이 되어 **콜레스키 분해(Cholesky factorization)** $A^\top A = R^\top R$ 로 가우스 소거법 절반 비용($\approx \frac{1}{3}n^3$ flops)에 풀 수 있습니다.

<figure markdown>
![벡터 b를 열공간에 정사영한 최소제곱 해](images/04-least-squares-projection.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 최소제곱 해는 $\mathbf{b}$ 를 열공간에 정사영한 점입니다</span>

파란 평면은 $\mathbf{a}_1 = (3, 4, 0)$ 과 $\mathbf{a}_2 = (0, 5, 4)$ 가 만드는 열공간 $\mathcal{R}(A)$ 입니다. $\mathbf{b} = (0, 0, 5)$ 는 이 평면 밖에 있습니다. 평면 위에서 $\mathbf{b}$ 에 가장 가까운 점이 $A\hat{\mathbf{x}} = (-1.92, 1.44, 3.2)$ 입니다. 잔차는 평면에 수직이고 길이는 $3$ 입니다.
</figcaption>
</figure>

### 왜 정규 방정식이 위험한가: 조건수 제곱 ($\kappa(A)^2$)

속도만 보면 정규 방정식이 매력적이지만, 수치 정밀도 면에서는 치명적인 약점이 있습니다. [3장](03-condition-number.md)에서 정의한 $2$-노름 조건수 $\kappa_2(A) = \sigma_{\max}(A) / \sigma_{\min}(A)$ 를 $A^\top A$ 에 적용하면 특잇값이 제곱되면서 조건수도 정확히 제곱됩니다.

$$
\kappa_2(A^\top A) = \frac{\sigma_{\max}(A^\top A)}{\sigma_{\min}(A^\top A)} = \frac{\sigma_{\max}(A)^2}{\sigma_{\min}(A)^2} = \kappa_2(A)^2
$$

IEEE 754 배정밀도(float64)의 단위 반올림은 $u \approx 1.11 \times 10^{-16}$ 이므로 유효숫자는 약 $16$자리입니다.
- 만약 $\kappa_2(A) \approx 10^8$ 이라면, 문제 자체는 아직 배정밀도에서 약 $8$자리의 유효숫자를 살릴 수 있는 수준입니다.
- 그러나 $A^\top A$ 를 명시적으로 계산하는 순간 조건수가 $\kappa_2(A^\top A) \approx 10^{16} \approx u^{-1}$ 가 되어, $A^\top A$ 의 행렬 원소를 계산하는 덧셈 과정에서 작은 특잇값 방향의 정보가 **유효숫자 $16$자리 바깥으로 밀려나 완전히 소멸**합니다!

이를 직접 보여 주는 고전적 반례가 **로이클리 행렬(Läuchli matrix)** 입니다. $\delta = 10^{-8}$ 일 때 다음 $4 \times 3$ 행렬을 봅시다.

$$
A = \begin{bmatrix} 1 & 1 & 1 \\ 10^{-8} & 0 & 0 \\ 0 & 10^{-8} & 0 \\ 0 & 0 & 10^{-8} \end{bmatrix}
$$

수학적으로 $A$ 의 세 열은 선형 독립($\operatorname{rank}(A) = 3$)이고, 조건수는 $\kappa_2(A) \approx \sqrt{3} \times 10^8$ 입니다. 하지만 float64에서 $A^\top A$ 를 계산하면 대각 성분이 $\mathrm{fl}(1 + 10^{-16}) = 1.0$ 이 됩니다($10^{-16} < \frac{1}{2}\epsilon_{\mathrm{mach}} \approx 1.11 \times 10^{-16}$ 이므로 최근접 짝수 반올림으로 버려집니다!).

$$
\mathrm{fl}(A^\top A) = \begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}
$$

원래 랭크가 $3$ 이었던 문제가 $A^\top A$ 를 곱하는 순간 **랭크 $1$ 인 특이 행렬**로 붕괴하여 정규 방정식 자체를 풀 수 없게 됩니다.

---

## 4. QR 분해와 최소제곱의 안정성

$A^\top A$ 를 만들지 않고 최소제곱 문제를 풀려면 어떻게 해야 할까요? 핵심 아이디어는 **직교 행렬(orthogonal matrix)은 $2$-노름을 보존한다**는 성질($\|Q\mathbf{z}\|_2 = \|\mathbf{z}\|_2$)입니다.

$A \in \mathbb{R}^{m \times n}$ ($m \ge n$) 에 대해 **전체(full) QR 분해**는 다음과 같습니다.

$$
A = Q R = \begin{bmatrix} Q_1 & Q_2 \end{bmatrix} \begin{bmatrix} R_1 \\ \mathbf{0} \end{bmatrix} = Q_1 R_1
$$

- $Q \in \mathbb{R}^{m \times m}$ 는 직교 행렬($Q^\top Q = Q Q^\top = I_m$)입니다.
- $Q_1 \in \mathbb{R}^{m \times n}$ 은 $Q$ 의 앞 $n$개 열로 이루어져 $A$ 의 열공간 $\mathcal{R}(A)$ 의 정규직교 기저(orthonormal basis)를 이룹니다($Q_1^\top Q_1 = I_n$).
- $Q_2 \in \mathbb{R}^{m \times (m-n)}$ 은 $\mathcal{R}(A)^\perp$ 의 정규직교 기저입니다.
- $R_1 \in \mathbb{R}^{n \times n}$ 은 상삼각 행렬입니다. ($A = Q_1 R_1$ 만 쓰는 형태를 **축소(thin/reduced) QR 분해**라고 합니다.)

이제 최소제곱 목적 함수 $\|A\mathbf{x} - \mathbf{b}\|_2^2$ 의 왼쪽에 직교 행렬 $Q^\top$ 을 곱해 봅시다. $2$-노름은 직교 변환에 불변이므로 목적 함수 값이 바뀌지 않습니다.

$$
\|A\mathbf{x} - \mathbf{b}\|_2^2 = \|Q^\top (A\mathbf{x} - \mathbf{b})\|_2^2 = \left\| \begin{bmatrix} R_1 \\ \mathbf{0} \end{bmatrix} \mathbf{x} - \begin{bmatrix} Q_1^\top \mathbf{b} \\ Q_2^\top \mathbf{b} \end{bmatrix} \right\|_2^2 = \|R_1 \mathbf{x} - Q_1^\top \mathbf{b}\|_2^2 + \|Q_2^\top \mathbf{b}\|_2^2
$$

두 번째 항 $\|Q_2^\top \mathbf{b}\|_2^2$ 는 $\mathbf{x}$ 에 무관한 상수이므로, 오차 노름을 최소화하는 해 $\hat{\mathbf{x}}$ 는 첫 번째 항을 $0$ 으로 만드는 **상삼각 연립방정식**의 해입니다.

$$
R_1 \hat{\mathbf{x}} = Q_1^\top \mathbf{b}
$$

이때 $R_1$ 의 특잇값은 $A$ 의 특잇값과 동일하므로 조건수도 제곱되지 않고 그대로 유지됩니다!

$$
\kappa_2(R_1) = \kappa_2(A)
$$

정규 방정식은 $\kappa_2(A)^2 u$ 수준의 오차를 겪는 반면, QR 분해는(특히 잔차 $\|\mathbf{r}\|_2$ 가 작거나 적당할 때) $\kappa_2(A) u$ 수준의 오차만을 겪어 훨씬 넓은 범위의 조건수에서 정밀한 해를 지켜냅니다.

---

## 5. QR 분해를 구하는 세 가지 방법: CGS, MGS, 하우스홀더

실제로 $A = QR$ 을 계산하는 대표적인 방법은 **그람-슈미트(Gram-Schmidt)** 직교화와 **하우스홀더(Householder)** 반사, 그리고 **기븐스(Givens)** 회전입니다. 이 중 그람-슈미트의 두 변형(CGS vs MGS)과 하우스홀더 방식은 수치적 안정성에서 결정적인 차이를 보입니다.

### 1) 고전적 그람-슈미트(CGS) vs 수정 그람-슈미트(MGS)

$A = [\mathbf{a}_1, \dots, \mathbf{a}_n]$ 의 열벡터들을 순서대로 정규직교 벡터 $\mathbf{q}_1, \dots, \mathbf{q}_n$ 로 바꾸는 과정을 생각해 봅시다.

**고전적 그람-슈미트(Classical Gram-Schmidt, CGS)** 는 $j$번째 열 $\mathbf{a}_j$ 에서 앞서 구한 모든 기저 $\mathbf{q}_1, \dots, \mathbf{q}_{j-1}$ 방향 성분을 **한꺼번에** 계산해 뺍니다.

$$
r_{ij} = \mathbf{q}_i^\top \mathbf{a}_j \quad (i = 1, \dots, j-1), \qquad \mathbf{v}_j = \mathbf{a}_j - \sum_{i=1}^{j-1} r_{ij}\mathbf{q}_i, \qquad \mathbf{q}_j = \frac{\mathbf{v}_j}{\|\mathbf{v}_j\|_2}
$$

이론적으로 완벽하지만, $\mathbf{a}_j$ 가 기존 열들의 선형 결합에 가까워지면(즉 $\kappa(A)$ 가 크면) $\mathbf{v}_j$ 를 구할 때 거대한 벡터들끼리 빼면서 **치명적 상쇄**([2장](02-rounding-cancellation.md))가 일어납니다. 이때 $\mathbf{q}_1, \dots, \mathbf{q}_{j-1}$ 에 섞여 있던 미세한 반올림 오차 방향이 수정되지 않고 남아 직교성($\mathbf{q}_i^\top \mathbf{q}_j = 0$)이 급격히 무너집니다.

**수정 그람-슈미트(Modified Gram-Schmidt, MGS)** 는 수학적으로 CGS와 항등식이지만 연산 순서만 바꿉니다. 한꺼번에 빼는 대신, 갱신 중인 벡터 $\mathbf{v}_j$ 에서 $\mathbf{q}_i$ 성분을 **하나씩 차례로 제거하고 그 갱신된 벡터로 다음 내적을 계산**합니다.

$$
\mathbf{v}_j^{(1)} = \mathbf{a}_j, \qquad r_{ij} = \mathbf{q}_i^\top \mathbf{v}_j^{(i)}, \qquad \mathbf{v}_j^{(i+1)} = \mathbf{v}_j^{(i)} - r_{ij}\mathbf{q}_i \quad (i = 1, \dots, j-1)
$$

앞 단계에서 $\mathbf{q}_i$ 방향을 뺄 때 생긴 반올림 오차 중 $\mathbf{q}_{i+1}$ 방향 성분까지 다음 단계의 내적 $r_{i+1,j}$ 에서 다시 잡혀 나가기 때문에 직교성이 훨씬 잘 유지됩니다.

하지만 MGS 역시 완전히 자유롭지는 않습니다. Björck(1967)의 해석에 따르면 MGS로 구한 $\hat{Q}_1$ 의 직교성 오차는 여전히 $\kappa_2(A)$ 에 비례해 커질 수 있습니다.

| 알고리즘 | 직교성 오차 $\| \hat{Q}_1^\top \hat{Q}_1 - I_n \|_2$ | $4\times 3$ 로이클리 행렬 ($\delta = 10^{-8}$) 실측 오차 |
| :--- | :--- | :--- |
| 고전적 그람-슈미트 (CGS) | $O(\kappa_2(A)^2 \, u)$ | $5.00 \times 10^{-1}$ (직교성 완전 붕괴) |
| 수정 그람-슈미트 (MGS) | $O(\kappa_2(A) \, u)$ | $7.07 \times 10^{-9}$ |
| 하우스홀더 QR (Householder) | $O(u)$ (조건수와 무관!) | $5.55 \times 10^{-17}$ |

($4 \times 3$ 로이클리 행렬 $A = \begin{bmatrix} \mathbf{1}^\top \\ \delta I_3 \end{bmatrix}$ 에서 $\delta = 10^{-4}, 10^{-6}, 10^{-8}$ 로 조건수를 키워 float64로 실험하면, CGS는 $\delta=10^{-6}$ 에서 $5.13 \times 10^{-5}$, $\delta=10^{-8}$ 에서 $0.50$ 으로 붕괴하고, MGS는 $6.29 \times 10^{-11} \to 7.07 \times 10^{-9}$ 로 선형 증가하지만, 하우스홀더 QR은 $\delta$ 와 무관하게 $5.55 \times 10^{-17}$ 즉 기계 엡실론 수준을 유지합니다.)

<figure markdown>
![조건수에 따른 CGS, MGS, 하우스홀더 QR의 직교성 오차](images/04-gram-schmidt-orthogonality.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> 세 QR 방법의 직교성 오차</span>

$4 \times 3$ 로이클리 행렬에서 $\delta$ 를 줄이며 $\hat{Q}_1^\top \hat{Q}_1 - I$ 의 최대 원소 크기를 측정했습니다. 고전적 그람-슈미트의 오차는 $\kappa_2(A)^2 u$ 를 따라 커집니다. 수정 그람-슈미트의 오차는 $\kappa_2(A)\, u$ 를 따라 커집니다. 하우스홀더 QR의 오차는 조건수와 무관하게 $u \approx 1.11 \times 10^{-16}$ 근처에 머뭅니다.
</figcaption>
</figure>

### 2) 하우스홀더 반사(Householder Reflection) QR

그람-슈미트가 행렬 $A$ 에 비직교 변환(열을 빼서 정규화하는 사상, 즉 삼각 행렬 곱 $A R^{-1} = Q$)을 가해 $Q$ 를 만드는 방식이라면, **하우스홀더 QR** 은 반대로 $A$ 의 왼쪽에 **무조건 직교인 행렬들** $H_1, H_2, \dots, H_n$ 을 차례로 곱해 상삼각 행렬 $R$ 을 만드는 방식입니다.

$$
H_n \cdots H_2 H_1 A = R \implies Q = H_1 H_2 \cdots H_n
$$

법선 벡터(normal vector) $\mathbf{v} \in \mathbb{R}^m \setminus \{\mathbf{0}\}$ 로 정의되는 초평면에 대한 **하우스홀더 반사 행렬**은 다음과 같습니다.

$$
H = I - 2 \frac{\mathbf{v} \mathbf{v}^\top}{\mathbf{v}^\top \mathbf{v}}
$$

기하학적으로 $H\mathbf{x}$ 는 벡터 $\mathbf{x}$ 에서 $\mathbf{v}$ 방향 성분을 $2$배 빼서 $\mathbf{v}$ 에 수직인 초평면 반대편으로 거울처럼 반사합니다. 따라서 길이가 변하지 않으며, 대칭($H^\top = H$)이면서 직교($H^\top H = H^2 = I$)입니다.

$k$번째 열의 대각 및 아래 부분 벡터 $\mathbf{x} \in \mathbb{R}^{m-k+1}$ 를 첫 번째 성분만 살아남고 나머지는 모두 $0$ 인 벡터 $\mp \|\mathbf{x}\|_2 \mathbf{e}_1$ 로 보내려면 다음과 같이 반사 벡터 $\mathbf{v}$ 를 선택합니다.

$$
\mathbf{v} = \mathbf{x} + \operatorname{sign}(x_1) \|\mathbf{x}\|_2 \mathbf{e}_1, \qquad (\text{단, } x_1 = 0 \text{ 일 때는 } \operatorname{sign}(0) = +1)
$$

그리고 실제로 계산할 때는 거대한 $m \times m$ 행렬 $H_k$ 를 명시적으로 만들지 않고, 열벡터 $\mathbf{w}$ 마다 내적과 벡터 덧셈만으로 $O(m)$ 연산에 적용합니다.

$$
H\mathbf{w} = \mathbf{w} - 2 \frac{\mathbf{v}^\top \mathbf{w}}{\mathbf{v}^\top \mathbf{v}} \mathbf{v}
$$

전체 하우스홀더 QR 분해의 연산량은 약 $2mn^2 - \frac{2}{3}n^3$ flops로, $m \gg n$ 일 때 MGS($2mn^2$)와 거의 같고 정사각($m=n$)일 때는 LU 분해($\frac{2}{3}n^3$)의 약 $2$배($\frac{4}{3}n^3$)입니다. 또한 특정 원소 하나만 $0$ 으로 만들고 싶을 때(예: 희소 행렬, 상헤센베르크 행렬의 QR)는 $2 \times 2$ 회전 평면만 건드리는 **기븐스 회전(Givens rotation)** 이 유용합니다.

??? note "수식 배경과 전개: 하우스홀더 행렬의 직교성 증명과 부호 $\operatorname{sign}(x_1)$ 선택의 이유"

    **1) 대칭성과 직교성 증명:**
    $\beta = \frac{2}{\mathbf{v}^\top \mathbf{v}}$ 로 두면 $H = I - \beta \mathbf{v}\mathbf{v}^\top$ 입니다. $(\mathbf{v}\mathbf{v}^\top)^\top = \mathbf{v}\mathbf{v}^\top$ 이므로 즉시 $H^\top = H$ (대칭)를 얻습니다. 이제 $H^\top H = H^2$ 를 전개해 봅시다.

    $$
    H^2 = (I - \beta \mathbf{v}\mathbf{v}^\top)(I - \beta \mathbf{v}\mathbf{v}^\top) = I - 2\beta \mathbf{v}\mathbf{v}^\top + \beta^2 \mathbf{v}(\mathbf{v}^\top \mathbf{v})\mathbf{v}^\top
    $$

    여기서 $\mathbf{v}^\top \mathbf{v} = \frac{2}{\beta}$ 를 마지막 항에 대입하면 $\beta^2 (\frac{2}{\beta}) = 2\beta$ 가 됩니다.

    $$
    H^2 = I - 2\beta \mathbf{v}\mathbf{v}^\top + 2\beta \mathbf{v}\mathbf{v}^\top = I
    $$

    따라서 $H$ 는 항상 정확한 직교 행렬이며, 고유값은 $\mathbf{v}$ 방향에서 $-1$, $\mathbf{v}^\perp$ 공간에서 $+1$ 을 가집니다.

    **2) 왜 $\mathbf{v} = \mathbf{x} + \operatorname{sign}(x_1)\|\mathbf{x}\|_2 \mathbf{e}_1$ 의 부호를 택하는가?**
    목표 벡터 $\mathbf{y} = \pm \|\mathbf{x}\|_2 \mathbf{e}_1$ 에 대해 두 가지 선택($-\|\mathbf{x}\|_2 \mathbf{e}_1$ 또는 $+\|\mathbf{x}\|_2 \mathbf{e}_1$) 모두 수학적으로는 $H\mathbf{x} = \mathbf{y}$ 를 만족합니다. 실제로 $\mathbf{v} = \mathbf{x} - \mathbf{y}$ 를 대입하면 다음과 같이 계산됩니다.

    $$
    \|\mathbf{v}\|_2^2 = \|\mathbf{x}\|_2^2 - 2\mathbf{x}^\top \mathbf{y} + \|\mathbf{y}\|_2^2 = 2(\|\mathbf{x}\|_2^2 - x_1 y_1)
    $$

    $$
    \mathbf{v}^\top \mathbf{x} = \|\mathbf{x}\|_2^2 - \mathbf{y}^\top \mathbf{x} = \|\mathbf{x}\|_2^2 - x_1 y_1 = \frac{1}{2}\|\mathbf{v}\|_2^2
    $$

    그러므로 $H\mathbf{x} = \mathbf{x} - 2 \frac{\mathbf{v}^\top \mathbf{x}}{\|\mathbf{v}\|_2^2}\mathbf{v} = \mathbf{x} - \mathbf{v} = \mathbf{y}$ 가 성립합니다.

    그렇다면 두 부호 중 어느 것을 골라야 할까요? 만약 $\mathbf{x}$ 가 이미 $\mathbf{e}_1$ 에 아주 가까워 $x_1 > 0$ 이고 $x_2, \dots, x_m$ 이 극히 작다면($\|\mathbf{x}\|_2 \approx x_1$), $\mathbf{v} = \mathbf{x} - \|\mathbf{x}\|_2 \mathbf{e}_1$ 을 택했을 때 첫 성분 $v_1 = x_1 - \|\mathbf{x}\|_2$ 에서 **치명적 상쇄**가 발생해 유효숫자를 잃거나 $\mathbf{v} \approx \mathbf{0}$ 이 되어 $0$ 에 가까운 수로 나누는 사고가 납니다. 반대로 $v_1 = x_1 + \operatorname{sign}(x_1)\|\mathbf{x}\|_2$ 처럼 **$x_1$ 과 같은 부호**로 더하면 두 값의 절댓값이 합쳐지므로 상쇄가 전혀 일어나지 않고, 항상 $|v_1| \ge \|\mathbf{x}\|_2$ 를 보장해 나눗셈 $\frac{2}{\mathbf{v}^\top \mathbf{v}}$ 도 완벽하게 안정됩니다.

<figure markdown>
![하우스홀더 반사가 벡터를 축 위로 보내는 기하](images/04-householder-reflection.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> 하우스홀더 반사의 기하</span>

$\mathbf{x} = (3, 4)$ 를 법선 $\mathbf{v}$ 에 수직인 직선(거울)에 대해 반사합니다. $\mathbf{v}$ 방향 성분을 2배 빼면 $H\mathbf{x} = (-5, 0) = -\lVert \mathbf{x} \rVert_2 \mathbf{e}_1$ 이 됩니다. 반사는 길이를 보존하므로 두 벡터는 반지름 $5$ 인 같은 원 위에 있습니다.
</figcaption>
</figure>

### Worked Example 2: 하우스홀더 QR 분해와 최소제곱 풀이 손계산

다음 $3 \times 2$ 과결정 선형 최소제곱 문제 $\min_{\mathbf{x}} \|A\mathbf{x} - \mathbf{b}\|_2$ 를 하우스홀더 QR 분해로 직접 풀어 봅시다.

$$
A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \\ 0 & 4 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 0 \\ 0 \\ 5 \end{bmatrix}
$$

**1단계: 첫 번째 열 소거 ($H_1$ 구성)**

첫 번째 열 $\mathbf{x}_1 = [3, 4, 0]^\top$ 의 노름은 $\|\mathbf{x}_1\|_2 = \sqrt{3^2 + 4^2 + 0^2} = 5$ 입니다. $x_{1,1} = 3 > 0$ 이므로 부호를 $+$ 로 선택해 $\mathbf{v}_1$ 을 만듭니다.

$$
\mathbf{v}_1 = \begin{bmatrix} 3 \\ 4 \\ 0 \end{bmatrix} + 5 \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix} = \begin{bmatrix} 8 \\ 4 \\ 0 \end{bmatrix}, \qquad \mathbf{v}_1^\top \mathbf{v}_1 = 8^2 + 4^2 = 80
$$

따라서 첫 번째 하우스홀더 행렬 $H_1$ 은 다음과 같습니다.

$$
H_1 = I - \frac{2}{80}\begin{bmatrix} 8 \\ 4 \\ 0 \end{bmatrix}\begin{bmatrix} 8 & 4 & 0 \end{bmatrix} = \begin{bmatrix} 1 - \frac{64}{40} & -\frac{32}{40} & 0 \\ -\frac{32}{40} & 1 - \frac{16}{40} & 0 \\ 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} -\frac{3}{5} & -\frac{4}{5} & 0 \\ -\frac{4}{5} & \frac{3}{5} & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

$H_1$ 을 $A$ 와 $\mathbf{b}$ 의 왼쪽에 곱합니다.

$$
H_1 A = \begin{bmatrix} -5 & -4 \\ 0 & 3 \\ 0 & 4 \end{bmatrix}, \qquad H_1 \mathbf{b} = \begin{bmatrix} 0 \\ 0 \\ 5 \end{bmatrix}
$$

**2단계: 두 번째 열의 $2 \sim 3$행 소거 ($H_2$ 구성)**

$H_1 A$ 의 두 번째 열에서 대각 및 아래 부분 벡터는 $\mathbf{x}_2 = [3, 4]^\top$ 이고, 노름은 $\|\mathbf{x}_2\|_2 = 5$ 입니다. 따라서 $2 \times 2$ 부분 반사 벡터도 $\mathbf{v}_2 = [3+5, 4]^\top = [8, 4]^\top$ 가 되어, $H_2$ 는 $1$행을 건드리지 않고 $2 \sim 3$행에만 반사를 적용합니다.

$$
H_2 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & -\frac{3}{5} & -\frac{4}{5} \\ 0 & -\frac{4}{5} & \frac{3}{5} \end{bmatrix}
$$

이제 $H_2$ 를 $H_1 A$ 와 $H_1 \mathbf{b}$ 에 곱합니다.

$$
H_2 H_1 A = \begin{bmatrix} -5 & -4 \\ 0 & -5 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} R_1 \\ \mathbf{0} \end{bmatrix}, \qquad H_2 H_1 \mathbf{b} = \begin{bmatrix} 0 \\ -4 \\ 3 \end{bmatrix} = \begin{bmatrix} Q_1^\top \mathbf{b} \\ Q_2^\top \mathbf{b} \end{bmatrix}
$$

**3단계: 후진 대입과 최소 잔차 확인**

위 $2 \times 2$ 상삼각 시스템 $R_1 \hat{\mathbf{x}} = Q_1^\top \mathbf{b}$ 를 풉니다.

$$
\begin{bmatrix} -5 & -4 \\ 0 & -5 \end{bmatrix} \begin{bmatrix} \hat{x}_1 \\ \hat{x}_2 \end{bmatrix} = \begin{bmatrix} 0 \\ -4 \end{bmatrix}
$$

- 두 번째 식: $-5\hat{x}_2 = -4 \implies \hat{x}_2 = \frac{4}{5} = 0.8$
- 첫 번째 식: $-5\hat{x}_1 - 4\left(\frac{4}{5}\right) = 0 \implies \hat{x}_1 = -\frac{16}{25} = -0.64$

또한 마지막 행 $Q_2^\top \mathbf{b} = [3]$ 으로부터 별도 계산 없이도 최소 잔차 노름이 $\|A\hat{\mathbf{x}} - \mathbf{b}\|_2 = |3| = 3$ 임을 즉시 알 수 있습니다.

---

## AI·딥러닝과의 연결

- **선형 모델과 릿지 회귀(Ridge Regression)의 풀이**: [선형 분류](../../ai/d2l/02-linear-classification.md)나 선형 회귀에서 정규화 항 $\lambda \|\mathbf{w}\|_2^2$ 을 더한 릿지 회귀 $(X^\top X + \lambda I)\mathbf{w} = X^\top \mathbf{y}$ 는 정규 방정식을 풀 때 $\lambda I$ 가 작은 특잇값에 하한을 걸어 조건수를 개선합니다([3장](03-condition-number.md)). 하지만 $\lambda$ 가 매우 작거나 특징 간 다중공선성이 심할 때는 데이터 행렬을 $\begin{bmatrix} X \\ \sqrt{\lambda} I \end{bmatrix}$ 로 확장해 하우스홀더 QR 분해로 푸는 편이 수치적으로 훨씬 안전합니다.
- **최신 선형 어텐션과 하우스홀더 구조**: [KDA(Kimi Delta Attention)](../../ai/attention/09-kda.md)나 [선형 어텐션](../../ai/attention/07-linear-attention.md)의 델타 규칙(Delta Rule) 청크 단위 병렬화에서는 상태 전이 행렬이 $I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 형태의 일반화된 하우스홀더 변환 곱으로 나타나며, 이를 병렬 계산하기 위해 수치 선형대수의 **WY 표현(WY representation)** 과 삼각 행렬 역변환($T$ 행렬 전진 대입)이 핵심 연산으로 활용됩니다.
- **저랭크 투영과 직교성 유지**: [MLA(Multi-head Latent Attention)](../../ai/attention/05-mla.md)처럼 고차원 표현을 저차원 부분공간으로 압축하거나 직교 기저를 유지해야 할 때, CGS 대신 MGS나 하우스홀더 기반 직교화를 사용해야 부동소수점 오차 누적으로 인한 기저 붕괴를 막을 수 있습니다.
- **강화학습의 최소제곱 가치 근사**: [함수 근사](../../ai/rl/09-function-approximation.md)와 [오프-폴리시 근사](../../ai/rl/10-off-policy-approximation.md)의 LSTD(Least-Squares Temporal Difference) 알고리즘은 특징 행렬로부터 작은 선형 연립방정식을 풀어 가치 함수 가중치를 구합니다. 특징 벡터들이 비슷하게 상관되어 있을 때 정규 방정식 대신 QR 분해나 정규화 LU를 쓰면 수치 발산을 방지할 수 있습니다.

---

## 정리

| 분해 / 방법 | 적용 대상 | 연산량 (flops) | 핵심 수치 성질 | 권장 상황 |
| :--- | :--- | :--- | :--- | :--- |
| 부분 피벗팅 LU ($PA = LU$) | $n\times n$ 정사각 연립방정식 | $\approx \frac{2}{3}n^3$ | 승수 $\lvert l_{ik}\rvert \le 1$, 실질적 후방 안정 | 일반 선형 연립방정식 표준 해법 |
| 정규 방정식 + 콜레스키 | 과결정 최소제곱 ($m > n$) | $\approx mn^2 + \frac{1}{3}n^3$ | $\kappa_2(A^\top A) = \kappa_2(A)^2$ 로 정밀도 반감 | $m \gg n$ 이고 $\kappa_2(A)$ 가 작을 때 |
| 수정 그람-슈미트 (MGS) | QR 분해 / 직교화 | $\approx 2mn^2$ | 직교성 오차 $O(\kappa_2(A) u)$ | 기저를 순서대로 뽑을 때 (CGS보다 우월) |
| 하우스홀더 QR (Householder) | 과결정 최소제곱, 정밀 QR | $\approx 2mn^2 - \frac{2}{3}n^3$ | 직교성 오차 $O(u)$, $\kappa_2(R_1) = \kappa_2(A)$ | 최소제곱과 QR 분해의 가장 안전한 표준 |

- 조건수와 후방 오차 해석의 기초는 앞 장인 [3. 조건수와 수치적 안정성](03-condition-number.md)을 참고하십시오.
- 상쇄 오차를 피하는 부호 선택과 부동소수점 반올림 규칙은 [2. 반올림 오차와 상쇄, 안정화 트릭](02-rounding-cancellation.md)에서 다뤘습니다.
- 행렬 분해의 대수적 정의와 부분공간 직교성은 [선형대수](../linear-algebra/index.md)에서 확인할 수 있습니다.
- 다음 장인 [5. 고윳값, SVD와 반복 직교화](05-eigen-svd-iterative.md)에서는 LU와 QR이 직교 닮음 변환과 결합해 어떻게 고윳값·특잇값을 구하고, GPU 환경에서 Newton-Schulz 반복 직교화로 이어지는지 살펴봅니다.
