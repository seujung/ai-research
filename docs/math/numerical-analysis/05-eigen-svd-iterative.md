---
title: "5. 고윳값, SVD와 반복 직교화"
tags:
  - math
  - numerical-analysis
---

# 5. 고윳값, SVD와 반복 직교화

선형 연립방정식 $A\mathbf{x} = \mathbf{b}$ 와 최소제곱 문제는 LU나 QR 분해처럼 유한 번($O(n^3)$)의 연산으로 정확한 해(반올림 오차 이내)를 구할 수 있습니다. 그러나 행렬의 **고윳값(eigenvalue)** 과 **특잇값(singular value)** 을 구하는 문제는 본질적으로 다릅니다. 아벨-루피니(Abel-Ruffini) 정리에 의해 $5$차 이상 다항식의 근을 사칙연산과 거듭제곱근만으로 유한 번에 구하는 공식이 존재하지 않기 때문에, $5 \times 5$ 이상 행렬의 고윳값 계산은 **필연적으로 반복적(iterative) 알고리즘**이어야 합니다. 이 장에서는 고윳값 알고리즘의 출발점인 **거듭제곱법**과 **QR 알고리즘**, $A^\top A$ 를 피하면서 고정밀을 지키는 **SVD 수치 계산**, 그리고 현대 LLM 옵티마이저(Muon)가 GPU 위에서 SVD 없이 직교화를 수행할 때 쓰는 **Newton-Schulz 반복 직교화**까지를 하나의 흐름으로 정리합니다.

!!! info "원문과 자료"

    - 주 교재 1: Cleve Moler, *Numerical Computing with MATLAB* — Chapter 10 (Eigenvalues and Singular Values), 공식 무료 PDF: <https://www.mathworks.com/moler/chapters/>
    - 주 교재 2: David Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic* (ACM Computing Surveys, Vol. 23, No. 1, 1991)

---

## 1. 특성 다항식을 직접 풀면 안 되는 이유

선형대수 입문에서는 행렬 $A \in \mathbb{R}^{n \times n}$ 의 고윳값을 특성 방정식(characteristic equation)으로 정의합니다.

$$
p(\lambda) = \det(\lambda I - A) = \lambda^n + c_{n-1}\lambda^{n-1} + \dots + c_1 \lambda + c_0 = 0
$$

그렇다면 먼저 $c_0, \dots, c_{n-1}$ 을 계산한 뒤 다항식의 근을 찾으면 되지 않을까요? 수치해석에서 이 방법은 **절대 금물**입니다. **윌킨슨 다항식(Wilkinson polynomial)** 의 예가 보여 주듯이, 다항식의 근은 계수의 미세한 반올림 오차에 대해 극도로 민감(ill-conditioned)합니다. 예를 들어 $20 \times 20$ 대각 행렬 $\operatorname{diag}(1, 2, \dots, 20)$ 은 고윳값이 매우 잘 분리된 안전한 행렬이지만, 이를 특성 다항식 $\prod_{k=1}^{20}(\lambda - k)$ 로 전개하는 순간 가장 큰 계수에 $10^{19}$ 이상의 값이 나타나 반올림 오차로 근이 복소수로 흩어져 버립니다.

따라서 수치 선형대수는 다항식으로 변환하는 우회로를 버리고, **행렬 자체에 직교 닮음 변환(orthogonal similarity transformation)** $Q^\top A Q$ 를 반복 적용해 고윳값은 그대로 보존하면서 행렬을 대각 또는 상삼각 형태로 점차 깎아 나가는 길을 택합니다.

---

## 2. 거듭제곱법, 역반복과 레일리 몫

가장 단순한 반복 고윳값 알고리즘은 행렬 $A$ 를 초기 벡터에 계속 곱해 가장 큰 고윳값 방향을 증폭시키는 **거듭제곱법(Power Iteration)** 입니다.

### 거듭제곱법(Power Iteration)

$A \in \mathbb{R}^{n \times n}$ 의 고윳값이 크기 순으로 $|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|$ 이고, 초기 단위 벡터 $\mathbf{x}^{(0)}$ 가 주 고유벡터 $\mathbf{v}_1$ 방향 성분을 포함한다고 합시다. 매 반복 $k = 1, 2, \dots$ 마다 오버플로와 언더플로를 막기 위해 정규화를 병행합니다.

$$
\mathbf{y}^{(k)} = A \mathbf{x}^{(k-1)}, \qquad \mathbf{x}^{(k)} = \frac{\mathbf{y}^{(k)}}{\|\mathbf{y}^{(k)}\|_2}
$$

이때 현재 추정 벡터 $\mathbf{x}$ 로부터 대응하는 고윳값 추정치를 뽑아내는 가장 좋은 식이 **레일리 몫(Rayleigh quotient)** 입니다.

$$
\rho(\mathbf{x}) = \frac{\mathbf{x}^\top A \mathbf{x}}{\mathbf{x}^\top \mathbf{x}}
$$

$\mathbf{x}^{(k)}$ 가 단위 벡터라면 $\rho(\mathbf{x}^{(k)}) = (\mathbf{x}^{(k)})^\top A \mathbf{x}^{(k)}$ 가 됩니다.

### 이동 역반복(Shifted Inverse Iteration)

거듭제곱법은 절댓값이 가장 큰 고윳값 $\lambda_1$ 하나만 찾으며, $|\lambda_2 / \lambda_1|$ 이 $1$ 에 가까우면 수렴이 매우 느립니다. 반면 원하는 목표치(shift) $\sigma \in \mathbb{R}$ 에 가장 가까운 고윳값을 찾고 싶다면, 행렬 $(A - \sigma I)^{-1}$ 에 거듭제곱법을 적용하면 됩니다.

$$
(A - \sigma I) \mathbf{y}^{(k)} = \mathbf{x}^{(k-1)}, \qquad \mathbf{x}^{(k)} = \frac{\mathbf{y}^{(k)}}{\|\mathbf{y}^{(k)}\|_2}
$$

$(A - \sigma I)^{-1}$ 의 고윳값은 $\frac{1}{\lambda_i - \sigma}$ 이므로, $\sigma$ 가 어떤 고윳값 $\lambda_j$ 에 아주 가까울수록 $\frac{1}{|\lambda_j - \sigma|}$ 가 압도적으로 커져 단 몇 번의 반복만으로 $\mathbf{v}_j$ 에 수렴합니다. 이때 매 반복마다 역행렬을 구하지 않고 [4장](04-linear-systems-lu-qr.md)의 $PA = LU$ 분해를 한 번만 계산해 두고 전진·후진 대입($O(n^2)$)만 반복합니다. 특히 매 스텝 $\sigma$ 를 현재 레일리 몫 $\rho(\mathbf{x}^{(k)})$ 로 갱신하는 **레일리 몫 반복(Rayleigh quotient iteration)** 은 대칭 행렬에서 **3차 수렴(cubic convergence)** 이라는 놀라운 속도를 보입니다.

??? note "수식 배경과 전개: 거듭제곱법의 수렴 속도와 대칭 행렬 레일리 몫의 2차 정확도"

    **1) 거듭제곱법의 수렴 속도 $|\lambda_2 / \lambda_1|^k$:**
    $A$ 가 대각화 가능해 고유벡터 기저 $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ ($\|\mathbf{v}_i\|_2 = 1$)을 갖는다고 가정하고, 초기 벡터를 기저로 전개합니다.

    $$
    \mathbf{x}^{(0)} = c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \dots + c_n \mathbf{v}_n \quad (c_1 \ne 0)
    $$

    $A$ 를 $k$번 곱하면 각 고유벡터 성분에 $\lambda_i^k$ 가 붙습니다.

    $$
    A^k \mathbf{x}^{(0)} = \sum_{i=1}^{n} c_i \lambda_i^k \mathbf{v}_i = \lambda_1^k \left( c_1 \mathbf{v}_1 + \sum_{i=2}^{n} c_i \left(\frac{\lambda_i}{\lambda_1}\right)^k \mathbf{v}_i \right)
    $$

    $|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|$ 이므로 $i \ge 2$ 인 모든 비율 $\left|\frac{\lambda_i}{\lambda_1}\right|^k$ 는 $k \to \infty$ 일 때 $0$ 으로 감쇠하며, 지배적인 오차 항은 두 번째 고윳값의 비율인 $O\!\left(\left|\frac{\lambda_2}{\lambda_1}\right|^k\right)$ 속도로 줄어듭니다.

    **2) 대칭 행렬에서 레일리 몫 $\rho(\mathbf{x})$ 가 $2$차 정확도($O(\epsilon^2)$)를 갖는 이유:**
    $A = A^\top$ 인 대칭 행렬에서는 서로 다른 고유벡터가 직교($\mathbf{v}_i^\top \mathbf{v}_j = \delta_{ij}$)합니다. 현재 추정 단위 벡터 $\mathbf{x}$ 가 참 고유벡터 $\mathbf{v}_1$ 로부터 작은 오차 $\epsilon$ 만큼 떨어져 있다고 두고, $\mathbf{v}_1$ 에 직교하는 단위 벡터 $\mathbf{w}$ ($\mathbf{v}_1^\top \mathbf{w} = 0$)를 이용해 전개해 봅시다.

    $$
    \mathbf{x} = \frac{\mathbf{v}_1 + \epsilon \mathbf{w}}{\sqrt{1 + \epsilon^2}}
    $$

    이제 레일리 몫 $\rho(\mathbf{x}) = \mathbf{x}^\top A \mathbf{x}$ 를 직접 전개합니다. 대칭 행렬이므로 교차항 $\mathbf{v}_1^\top A \mathbf{w} = (A\mathbf{v}_1)^\top \mathbf{w} = \lambda_1 \mathbf{v}_1^\top \mathbf{w} = 0$ 이 되어 $1$차 오차 항($O(\epsilon)$)이 **완전히 소거**됩니다!

    $$
    \rho(\mathbf{x}) = \frac{(\mathbf{v}_1 + \epsilon \mathbf{w})^\top A (\mathbf{v}_1 + \epsilon \mathbf{w})}{1 + \epsilon^2} = \frac{\mathbf{v}_1^\top A \mathbf{v}_1 + 2\epsilon \mathbf{v}_1^\top A \mathbf{w} + \epsilon^2 \mathbf{w}^\top A \mathbf{w}}{1 + \epsilon^2} = \frac{\lambda_1 + \epsilon^2 (\mathbf{w}^\top A \mathbf{w})}{1 + \epsilon^2}
    $$

    따라서 레일리 몫과 참 고윳값 $\lambda_1$ 의 차이는 $\epsilon$ 이 아니라 $\epsilon^2$ 에 비례합니다.

    $$
    \rho(\mathbf{x}) - \lambda_1 = \frac{\epsilon^2 (\mathbf{w}^\top A \mathbf{w} - \lambda_1)}{1 + \epsilon^2} = O(\epsilon^2)
    $$

    예를 들어 고유벡터 추정치의 오차가 $\epsilon = 10^{-3}$ (유효숫자 $3$자리)만 되어도, 레일리 몫으로 계산한 고윳값의 오차는 $\epsilon^2 = 10^{-6}$ (유효숫자 $6$자리)까지 정확해집니다.

---

## 3. QR 알고리즘: 모든 고윳값을 한꺼번에 구하기

고유벡터 하나가 아니라 행렬의 **모든 고윳값**을 동시에 구하려면 어떻게 해야 할까요? 1961년 John Francis와 Vera Kublanovskaya가 독립적으로 제안한 **QR 알고리즘(QR algorithm)** 은 오늘날에도 밀집 행렬 고윳값 계산(LAPACK `dgeev`, `dsyev`)의 표준입니다.

### 기본 QR 알고리즘의 정의

$A_0 = A$ 로 시작해 매 반복 $k = 0, 1, 2, \dots$ 마다 다음 두 줄을 반복합니다.

$$
A_k = Q_k R_k \quad \text{(QR 분해)}, \qquad A_{k+1} = R_k Q_k
$$

언뜻 보면 단순히 $Q_k$ 와 $R_k$ 의 곱셈 순서만 뒤바꾼 것처럼 보이지만, $R_k = Q_k^\top A_k$ 를 대입하면 다음과 같은 **직교 닮음 변환**임을 알 수 있습니다.

$$
A_{k+1} = Q_k^\top A_k Q_k
$$

직교 닮음 변환은 고윳값을 완벽하게 보존하며, $A$ 가 대칭이면 $A_{k+1}$ 도 대칭을 유지합니다. 적절한 조건 아래서 $A_k$ 의 대각 아래 원소(subdiagonal)는 $0$ 으로 수렴하여, 일반 행렬은 **슈어 형태(Schur form, 상삼각 또는 $2\times 2$ 블록 상삼각)** 로, 대칭 행렬은 **대각 행렬** $\operatorname{diag}(\lambda_1, \dots, \lambda_n)$ 로 수렴합니다.

### 실용적 QR 알고리즘의 두 가지 핵심 가속

기본 QR 알고리즘을 그대로 돌리면 한 스텝마다 $O(n^3)$ 비용이 들고 수렴 속도도 $|\lambda_{i+1}/\lambda_i|$ 에 묶여 느립니다. 실용 라이브러리에서는 반드시 두 가지 가속 장치를 결합합니다.

1. **상헤센베르크 / 대칭 삼중대각 축소 ($O(n^3) \to O(n^2)$ 또는 $O(n)$)**:
   반복을 시작하기 전에 하우스홀더 반사로 $A$ 를 미리 **상헤센베르크 행렬(upper Hessenberg matrix, 제1부대각선 아래가 모두 $0$)** 로 바꿉니다. $A$ 가 대칭이면 자동으로 **대칭 삼중대각 행렬(symmetric tridiagonal)** 이 됩니다. 이 구조는 QR 한 스텝을 거쳐도 그대로 보존되므로, 매 반복의 비용이 일반 행렬 $O(n^3)$ 에서 상헤센베르크 $O(n^2)$, 대칭 삼중대각 $O(n)$ (기븐스 회전 사용)으로 극적으로 줄어듭니다.
2. **이동(Shift) 전략**:
   대각 원소에 가까운 이동값 $\mu_k$ 를 빼서 QR 분해한 뒤 다시 더합니다.

$$
A_k - \mu_k I = Q_k R_k, \qquad A_{k+1} = R_k Q_k + \mu_k I
$$

   $\mu_k$ 로 우측 하단 원소 $(A_k)_{nn}$ (Rayleigh quotient shift)이나 우측 하단 $2 \times 2$ 부분행렬의 고윳값 중 $(A_k)_{nn}$ 에 가까운 값(**Wilkinson shift**)을 선택하면, 마지막 행의 부대각 원소가 대칭 행렬에서 **3차 수렴**으로 $0$ 에 떨어져 고윳값 하나를 대략 $2 \sim 3$번의 반복 만에 떼어낼 수 있습니다(deflation).

??? note "수식 배경과 전개: QR 알고리즘이 직교 닮음 변환이자 동시 거듭제곱법(Orthogonal Iteration)인 이유"

    **1) 누적 직교 행렬 $\tilde{Q}_k = Q_0 Q_1 \cdots Q_k$ 가 $A^{k+1}$ 의 QR 분해를 만든다:**
    기본 QR 반복 $A_k = Q_k R_k$, $A_{k+1} = R_k Q_k = Q_k^\top A_k Q_k$ 를 $k=0$ 부터 전개해 봅시다.

    $$
    A_1 = Q_0^\top A_0 Q_0, \quad A_2 = Q_1^\top A_1 Q_1 = (Q_0 Q_1)^\top A_0 (Q_0 Q_1)
    $$

    따라서 $\tilde{Q}_k = Q_0 Q_1 \cdots Q_k$ 와 $\tilde{R}_k = R_k \cdots R_1 R_0$ 로 두면 $A_{k+1} = \tilde{Q}_k^\top A_0 \tilde{Q}_k$ 이 성립합니다. 이제 $\tilde{Q}_k \tilde{R}_k$ 를 계산해 보면 놀라운 항등식이 나옵니다. $Q_0 R_0 = A_0$ 이고 $R_0 Q_0 = A_1$ 임을 이용해 안쪽부터 차례로 짝을 지어 봅니다.

    - $k=1$: $\tilde{Q}_1 \tilde{R}_1 = Q_0 (Q_1 R_1) R_0 = Q_0 A_1 R_0 = Q_0 (R_0 Q_0) R_0 = (Q_0 R_0)(Q_0 R_0) = A_0^2$
    - 일반 $k$: 귀납법에 의해 다음이 성립합니다.

    $$
    \tilde{Q}_k \tilde{R}_k = A_0^{k+1}
    $$

    **2) 왜 수렴하는가?**
    $\tilde{Q}_k \tilde{R}_k = A_0^{k+1}$ 의 양변에 표준 기저를 적용해 봅시다. $\tilde{Q}_k$ 의 첫 번째 열은 $A_0^{k+1} \mathbf{e}_1$ 을 정규화한 벡터, 즉 **$\mathbf{e}_1$ 에서 출발한 거듭제곱법의 결과**와 정확히 일치합니다! 마찬가지로 첫 $m$ 개 열은 $A_0$ 를 부분공간 $\operatorname{span}\{\mathbf{e}_1, \dots, \mathbf{e}_m\}$ 에 거듭 곱한 뒤 MGS/QR로 직교화한 기저(동시 반복, simultaneous iteration)가 되므로, $\tilde{Q}_k$ 의 열들이 크기 순으로 고유공간에 정렬하면서 $A_{k+1} = \tilde{Q}_k^\top A_0 \tilde{Q}_k$ 가 상삼각(대칭이면 대각) 행렬로 수렴하게 됩니다.

    또한 이동(shift) QR 알고리즘에서 $A_{k+1} = Q_k^\top A_k Q_k$ 로부터 $(A_{k+1} - \mu_k I) = Q_k^\top (A_k - \mu_k I) Q_k$ 이므로:

    $$
    Q_k^\top A_k Q_k = Q_k^\top (Q_k R_k + \mu_k I) Q_k = R_k Q_k + \mu_k I = A_{k+1}
    $$

    역시 고윳값을 바꾸지 않는 정확한 직교 닮음 변환이며, $A_k - \mu_k I$ 의 가장 작은 고윳값 방향(즉 $\mu_k$ 에 가장 가까운 고윳값)이 **역반복(inverse iteration)** 효과로 마지막 행/열에서 극적으로 증폭되어 분리됩니다.

### Worked Example 1: 대칭 행렬에서의 거듭제곱법(레일리 몫)과 QR 알고리즘의 일치 확인

다음 $2 \times 2$ 대칭 행렬 $A_0$ 를 생각해 봅시다. (특성 방정식 $\lambda^2 - 12\lambda + 11 = 0$ 에서 정확한 고윳값은 $\lambda_1 = 11$, $\lambda_2 = 1$ 이며, 주 고유벡터는 $\mathbf{v}_1 = \frac{1}{\sqrt{5}}[1, 2]^\top \approx [0.44721, 0.89443]^\top$ 입니다.)

$$
A_0 = \begin{bmatrix} 3 & 4 \\ 4 & 9 \end{bmatrix}
$$

**1) 기본 QR 알고리즘 $3$스텝 손계산:**

첫 번째 열 $[3, 4]^\top$ 의 노름이 $\sqrt{3^2+4^2}=5$ 이므로 $Q_0$ 와 $R_0$ 는 유리수로 깔끔하게 떨어집니다.

$$
Q_0 = \begin{bmatrix} \frac{3}{5} & -\frac{4}{5} \\ \frac{4}{5} & \frac{3}{5} \end{bmatrix}, \qquad R_0 = Q_0^\top A_0 = \begin{bmatrix} 5 & \frac{48}{5} \\ 0 & \frac{11}{5} \end{bmatrix} = \begin{bmatrix} 5 & 9.6 \\ 0 & 2.2 \end{bmatrix}
$$

이제 곱셈 순서를 뒤집어 $A_1 = R_0 Q_0$ 를 구합니다.

$$
A_1 = \begin{bmatrix} 5 & \frac{48}{5} \\ 0 & \frac{11}{5} \end{bmatrix} \begin{bmatrix} \frac{3}{5} & -\frac{4}{5} \\ \frac{4}{5} & \frac{3}{5} \end{bmatrix} = \begin{bmatrix} \frac{267}{25} & \frac{44}{25} \\ \frac{44}{25} & \frac{33}{25} \end{bmatrix} = \begin{bmatrix} 10.68 & 1.76 \\ 1.76 & 1.32 \end{bmatrix}
$$

이어서 $2$스텝과 $3$스텝을 반복하면 비대각 성분 $a_{21}^{(k)}$ 이 매 스텝 대략 $|\lambda_2/\lambda_1| = \frac{1}{11}$ 배씩 줄어드는 것을 확인할 수 있습니다.

$$
A_2 \approx \begin{bmatrix} 10.99727 & 0.16524 \\ 0.16524 & 1.00273 \end{bmatrix}, \qquad A_3 \approx \begin{bmatrix} 10.99998 & 0.01503 \\ 0.01503 & 1.00002 \end{bmatrix}
$$

**2) 거듭제곱법($\mathbf{x}^{(0)} = [1, 0]^\top$)과의 놀라운 연결:**

같은 행렬 $A_0$ 에 $\mathbf{x}^{(0)} = [1, 0]^\top$ 으로 거듭제곱법과 레일리 몫 $\rho(\mathbf{x}^{(k)})$ 을 계산해 봅시다.

| 반복 $k$ | 정규화 벡터 $\mathbf{x}^{(k)}$ | 벡터 오차 $\|\mathbf{x}^{(k)} - \mathbf{v}_1\|_2$ | 레일리 몫 $\rho(\mathbf{x}^{(k)})$ | 고윳값 오차 $\|11 - \rho\|$ | QR 알고리즘의 $(A_k)_{11}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $1$ | $(0.60000,\ 0.80000)^\top$ | $0.17961$ | $10.680000$ | $0.320000$ | $10.68$ |
| $2$ | $(0.46193,\ 0.88691)^\top$ | $0.01653$ | $10.997269$ | $0.002731$ | $10.99727$ |
| $3$ | $(0.44856,\ 0.89375)^\top$ | $0.00150$ | $10.999977$ | $0.000023$ | $10.99998$ |

표에서 두 가지 핵심 통찰을 한눈에 볼 수 있습니다.
- 첫째, 벡터 오차가 약 $\frac{1}{11}$ 씩 줄어들 때($0.1796 \to 0.0165 \to 0.0015$), 레일리 몫의 고윳값 오차는 그 **제곱**인 약 $\frac{1}{121}$ 씩 줄어듭니다($0.32 \to 0.00273 \to 0.000023$, 즉 $2$차 정확도!).
- 둘째, QR 알고리즘의 $(A_k)_{11}$ 은 $\mathbf{x}^{(0)} = \mathbf{e}_1$ 에서 출발한 거듭제곱법의 레일리 몫 $\rho(\mathbf{x}^{(k)})$ 와 **완전히 동일한 값**입니다.

<figure markdown>
![거듭제곱법, QR 알고리즘, 레일리 몫의 반복별 오차](images/05-power-qr-convergence.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 거듭제곱법, QR 알고리즘, 레일리 몫의 수렴 속도</span>

세로축은 로그 눈금입니다. 거듭제곱법의 벡터 오차와 QR 알고리즘의 비대각 원소는 한 스텝에 약 $\frac{1}{11}$ 배로 줄어듭니다. 레일리 몫으로 구한 고윳값의 오차는 한 스텝에 약 $\frac{1}{121}$ 배로 줄어듭니다. 대칭 행렬에서는 고윳값 오차가 벡터 오차의 제곱에 비례하기 때문입니다.
</figcaption>
</figure>

---

## 4. SVD의 수치 계산: $A^\top A$ 를 피하는 이유

직사각 행렬 $A \in \mathbb{R}^{m \times n}$ ($m \ge n$) 의 특잇값 분해(Singular Value Decomposition, SVD)는 두 직교 행렬 $U \in \mathbb{R}^{m \times m}$, $V \in \mathbb{R}^{n \times n}$ 과 대각 행렬 $\Sigma \in \mathbb{R}^{m \times n}$ ($\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_n \ge 0$)로 분해하는 작업입니다.

$$
A = U \Sigma V^\top
$$

수학적으로는 그람 행렬 $A^\top A = V (\Sigma^\top \Sigma) V^\top$ 의 고윳값 분해를 구하면 $V$ 와 $\sigma_i = \sqrt{\lambda_i(A^\top A)}$ 를 얻고, $\mathbf{u}_i = A\mathbf{v}_i / \sigma_i$ 로 $U$ 를 구할 수 있습니다. **그러나 수치 계산에서는 절대로 $A^\top A$ 를 만들어 SVD를 구하지 않습니다.**

### 정밀도 반감($\kappa(A)^2$) 문제

[4장](04-linear-systems-lu-qr.md)의 정규 방정식에서 보았듯이 $A^\top A$ 를 형성하는 순간 조건수가 제곱됩니다. 배정밀도 float64($u \approx 1.11 \times 10^{-16}$) 환경에서 $\sigma_1 = 1$, $\sigma_n = 10^{-9}$ 인 행렬을 생각해 봅시다.

- $A$ 자체에서 $\sigma_n = 10^{-9}$ 은 $10^{-16}$ 보다 $10^7$ 배 크므로 약 $7$자리의 유효숫자를 살릴 수 있습니다.
- 하지만 $A^\top A$ 를 곱하면 작은 고윳값은 $\sigma_n^2 = 10^{-18}$ 이 되어 $\sigma_1^2 = 1$ 에 더해질 때 float64의 기계 엡실론 아래로 떨어져 **완전히 $0$ (또는 음수 노이즈)으로 소멸**합니다! 즉 $\sigma_i \lesssim \sqrt{u}\,\sigma_1$ 인 모든 작은 특잇값은 $A^\top A$ 경로에서 정확도를 통째로 잃습니다.

### Golub-Kahan 이중대각화와 암묵적 QR 경로

이 문제를 해결하기 위해 Golub-Kahan(1965) 및 Golub-Reinsch(1970) 알고리즘은 **행렬 곱셈 $A^\top A$ 를 한 번도 수행하지 않고** $A$ 에 왼쪽과 오른쪽에서 직교 변환을 번갈아 적용합니다.

1. **1단계: 하우스홀더 이중대각화 (Bidiagonalization, $O(mn^2)$)**
   $A$ 의 열과 행에 하우스홀더 반사를 번갈아 곱해, 주대각선과 제1초대각선(superdiagonal)에만 원소가 남은 **상부 이중대각 행렬(upper bidiagonal matrix)** $B$ 를 만듭니다.

$$
U_0^\top A V_0 = B = \begin{bmatrix} d_1 & f_1 & & \\ & d_2 & \ddots & \\ & & \ddots & f_{n-1} \\ & & & d_n \\ & & \mathbf{0} & \end{bmatrix}
$$

   $U_0, V_0$ 가 직교 행렬이므로 $B$ 의 특잇값은 $A$ 의 특잇값과 **정확히 일치**합니다.
2. **2단계: 암묵적 QR 반복 (Implicit QR / Bulge Chasing, $O(n^2)$)**
   이제 대칭 삼중대각 행렬 $T = B^\top B$ 를 실제로 계산하지 않고도, 첫 번째 기븐스 회전각만 $B^\top B - \mu I$ 의 첫 열로부터 계산한 뒤 $B$ 에 직접 기븐스 회전을 적용해 **마치 $B^\top B$ 에 이동 QR 알고리즘을 한 스텝 적용한 것과 똑같은 효과**를 냅니다. 이 과정에서 $B$ 의 대각 외곽에 잠시 튀어나온 원소(bulge)를 왼쪽·오른쪽 기븐스 회전으로 대각선 끝까지 밀어내며(bulge chasing) 제거합니다.

이 경로는 $A$ 를 제곱하지 않으므로 모든 특잇값 $\sigma_i$ 를 **부동소수점 반올림 오차 $O(u \sigma_1)$ 수준(작은 특잇값에 대해서는 상대 오차 $O(u)$ 까지도 가능)** 으로 정밀하게 계산할 수 있습니다.

??? note "수식 배경과 전개: $A^\top A$ 를 피하는 암묵적 Q 정리(Implicit Q Theorem)의 핵심"

    왜 $B^\top B$ 를 계산하지 않고도 $B$ 에 대한 기븐스 회전만으로 $B^\top B$ 의 이동 QR 스텝과 동일한 결과를 얻을 수 있을까요? 그 이론적 버팀목이 **암묵적 Q 정리(Implicit Q Theorem)** 입니다.

    $T = B^\top B$ 는 대칭 삼중대각 행렬입니다. 만약 어떤 직교 행렬 $V$ 가 $V^\top T V = \tilde{T}$ 를 다시 축소 불가(unreduced, 부대각 성분이 $0$ 이 아님) 대칭 삼중대각 행렬로 만들고, 그 첫 번째 열 $\mathbf{v}_1 = V\mathbf{e}_1$ 이 고정되어 있다면, $V$ 의 나머지 열 $\mathbf{v}_2, \dots, \mathbf{v}_n$ 과 $\tilde{T}$ 는 **부호($\pm 1$)를 제외하면 유일하게 결정**됩니다.

    Golub-Kahan SVD 스텝은 이 정리를 다음과 같이 활용합니다.
    1. 먼저 $T = B^\top B$ 의 우측 하단 $2\times 2$ 부분행렬에서만 이동값 $\mu$ (Wilkinson shift)를 계산합니다($2\times 2$ 크기이므로 $d_{n-1}^2 + f_{n-2}^2$, $d_{n-1}f_{n-1}$, $d_n^2 + f_{n-1}^2$ 몇 개 항만 계산하면 되어 전체 행렬 제곱이 필요 없습니다).
    2. $T - \mu I$ 의 첫 번째 열 $[d_1^2 - \mu,\ d_1 f_1,\ 0, \dots, 0]^\top$ 에서 두 번째 성분을 지우는 단 하나의 기븐스 회전 $G_1$ 을 만듭니다.
    3. 이 $G_1$ 을 $B$ 의 **오른쪽**에 곱해 $B G_1$ 을 만들면 $(2, 1)$ 위치에 불필요한 원소(bulge)가 하나 생깁니다.
    4. 그러면 **왼쪽** 기븐스 회전 $U_1^\top$ 을 곱해 $(2, 1)$ 원소를 지우는데, 이로 인해 $(1, 3)$ 위치에 새 bulge가 생깁니다. 다시 오른쪽 기븐스 회전 $G_2$ 로 $(1, 3)$ 을 지우면 $(3, 2)$ 에 bulge가 생깁니다.
    5. 이 지그재그 추격(bulge chasing)을 행렬 끝까지 밀어내면 다시 깨끗한 이중대각 행렬 $\tilde{B} = \tilde{U}^\top B \tilde{V}$ 를 얻습니다.

    이때 $\tilde{V}$ 의 첫 열이 명시적 이동 QR 스텝과 정확히 같고 $\tilde{T} = \tilde{B}^\top \tilde{B}$ 가 다시 삼중대각이므로, 암묵적 Q 정리에 의해 $\tilde{B}^\top \tilde{B}$ 는 **$B^\top B$ 에 직접 이동 QR 스텝을 한 번 돌린 결과와 수학적으로 동일**합니다. 그러면서도 $A^\top A$ 를 통째로 제곱하는 연산을 피해 작은 특잇값의 유효숫자를 온전히 보존합니다.

---

## 5. Newton-Schulz 반복 직교화: SVD 없이 직교 행렬 얻기

지금까지 배운 하우스홀더 QR과 Golub-Kahan SVD는 CPU에서 순차적으로 실행할 때는 최고의 정확도를 보이지만, 수천 개의 코어가 행렬 곱셈(GEMM)을 병렬 처리하는 현대 GPU 위에서는 **심각한 병목**을 일으킵니다. 하우스홀더 벡터 계산, 기븐스 회전의 잦은 메모리 접근, 피벗팅과 분기 처리는 GPU 텐서 코어를 놀게 만들기 때문입니다.

딥러닝 옵티마이저나 제어·로보틱스에서는 행렬 $M \in \mathbb{R}^{m \times n}$ 의 완전한 $U, \Sigma, V^\top$ 가 다 필요한 것이 아니라, 특잇값을 모두 $1$ 로 맞춘 **직교 인자(polar factor)** 만 필요한 경우가 많습니다.

$$
\operatorname{Orth}(M) = U V^\top \qquad \text{(단, } M = U\Sigma V^\top \text{ 는 축소 SVD)}
$$

정사각 행렬 $A$ 의 **극 분해(polar decomposition)** $A = U_p H$ ($U_p = UV^\top$ 는 직교, $H = V\Sigma V^\top$ 는 대칭 양의 반정부호)에서 직교 인자 $U_p$ 를 오직 **행렬 곱셈과 덧셈만**으로 계산하는 반복법이 바로 **Newton-Schulz 반복**입니다.

### 역행렬을 없앤 뉴턴법: Newton-Schulz 반복

스칼라 방정식 $f(\sigma) = \sigma^2 - 1 = 0$ (양수 근 $\sigma = 1$)에 뉴턴법([6장](06-nonlinear-roots-newton.md))을 적용하면 $x_{k+1} = \frac{1}{2}(x_k + x_k^{-1})$ 이 됩니다. 이를 행렬 $X^\top X = I$ 에 그대로 일반화하면 매 반복 역행렬(또는 의사역행렬) 계산이 필요한 고전 뉴턴 반복 $X_{k+1} = \frac{1}{2}(X_k + X_k^{-\top})$ 가 됩니다.

여전히 역행렬을 구해야 하는 불편을 없애려면, 역수 $x^{-1}$ 을 $1$ 근방에서 $1$차 테일러 근사한 $x^{-1} \approx 2 - x$ (또는 $X^\top X \approx I$ 근방에서 $(X^\top X)^{-1} \approx 2I - X^\top X$)를 대입하면 됩니다! 그러면 역행렬이 완전히 사라진 순수 다항식 반복인 **Newton-Schulz 반복**을 얻습니다.

$$
X_{k+1} = \frac{1}{2} X_k \left(3I - X_k^\top X_k\right) \qquad \text{(또는 가로 행렬 } m \le n \text{ 일 때 } \frac{1}{2}(3I - X_k X_k^\top)X_k\text{)}
$$

이 식은 오직 행렬 곱셈 두 번($A_k = X_k^\top X_k$ 와 $X_k(3I - A_k)$)과 스칼라 배율만으로 이루어져 있어 GPU에서 **완벽한 병렬 GEMM** 으로 실행되며, `bfloat16` 같은 저정밀도 텐서 코어에서도 나눗셈·피벗팅 없이 안정적으로 동작합니다.

### 수렴 조건과 정규화: $\sigma_i \in (0, \sqrt{3})$

Newton-Schulz 반복은 $X_0$ 의 모든 특잇값이 $(0, \sqrt{3})$ 구간 안에 들어올 때 $UV^\top$ 로 수렴합니다. 만약 $\sigma_i > \sqrt{3} \approx 1.732$ 인 성분이 하나라도 있으면 $g(\sigma) = \frac{1}{2}\sigma(3-\sigma^2)$ 의 값이 음수가 되어 그 성분은 $+1$ 로 수렴하지 않습니다.

따라서 실제 구현에서는 반드시 먼저 행렬의 프로베니우스 노름(또는 스펙트럴 노름 상계)으로 나누어 **모든 특잇값을 $[0, 1]$ 안으로 정규화**한 뒤 반복을 시작합니다.

$$
X_0 = \frac{M}{\|M\|_F} \implies \sigma_i(X_0) = \frac{\sigma_i(M)}{\sqrt{\sum_j \sigma_j(M)^2}} \le 1 < \sqrt{3}
$$

배율 상수 $1 / \|M\|_F$ 를 곱해도 특잇벡터 $U, V$ 는 변하지 않으므로 최종 극한 $\lim_{k\to\infty} X_k = UV^\top$ 는 정확히 유지됩니다.

??? note "수식 배경과 전개: Newton-Schulz 반복이 특잇값만 바꾸며 $2$차 수렴하는 이유"

    초기 행렬의 축소 SVD가 $X_0 = U \Sigma_0 V^\top$ ($U^\top U = I_r$, $V^\top V = I_r$, 단 $r = \min(m, n)$)라고 합시다. 귀납적으로 $k$번째 행렬이 $X_k = U \Sigma_k V^\top$ 형태를 유지한다고 가정하고, $X_k (X_k^\top X_k)$ 를 계산해 봅시다.

    $$
    X_k^\top X_k = (V \Sigma_k U^\top)(U \Sigma_k V^\top) = V \Sigma_k^2 V^\top
    $$

    따라서 $X_k (X_k^\top X_k) = (U \Sigma_k V^\top)(V \Sigma_k^2 V^\top) = U \Sigma_k^3 V^\top$ 가 됩니다. 이를 Newton-Schulz 갱신 식에 대입하면 왼쪽·오른쪽 특잇벡터 $U, V$ 는 묶여 나오고 대각 행렬 $\Sigma_k$ 만 변환됨을 즉시 확인할 수 있습니다.

    $$
    X_{k+1} = \frac{1}{2}\left(3 X_k - X_k (X_k^\top X_k)\right) = U \left( \frac{1}{2}(3\Sigma_k - \Sigma_k^3) \right) V^\top
    $$

    즉, 행렬 반복 한 스텝은 각 특잇값 $\sigma_i^{(k)}$ 에 스칼라 다항식 $g(\sigma) = \frac{1}{2}\sigma(3 - \sigma^2)$ 를 독립적으로 적용하는 것과 완벽히 같습니다.

    $$
    \sigma_i^{(k+1)} = g\!\left(\sigma_i^{(k)}\right) = \frac{3}{2}\sigma_i^{(k)} - \frac{1}{2}\left(\sigma_i^{(k)}\right)^3
    $$

    이제 오차 $e_k = 1 - \sigma^{(k)}$ 가 다음 스텝에 어떻게 줄어드는지 인수분해해 봅시다.

    $$
    1 - g(\sigma) = 1 - \frac{3}{2}\sigma + \frac{1}{2}\sigma^3 = \frac{1}{2}(\sigma^3 - 3\sigma + 2) = \frac{1}{2}(\sigma - 1)^2(\sigma + 2) = \frac{1}{2}(1 - \sigma)^2(2 + \sigma)
    $$

    따라서 $\sigma^{(k)} \approx 1$ 근방에서 다음 스텝의 오차는 $e_{k+1} \approx \frac{3}{2} e_k^2$ 이 되어 **2차 수렴(quadratic convergence)** 합니다! 한 번 반복할 때마다 $1$ 주변의 유효숫자 자릿수가 약 $2$배씩 늘어납니다. 또한 $\sigma \in (0, \sqrt{3})$ 이면 $0 < g(\sigma) \le 1$ 이고 $\sigma \in (0, 1)$ 일 때 $g(\sigma) > \sigma$ 이므로 단조롭게 $1$ 로 수렴합니다. (대칭적으로 $X_k X_k^\top X_k = U\Sigma_k^3 V^\top$ 이므로 $m < n$ 일 때는 작은 차원 쪽 행렬 곱인 $\frac{1}{2}(3I - X_k X_k^\top)X_k$ 를 쓰면 FLOPs를 절약하면서도 결과는 동일합니다.)

### 5차 다항식 확장과 계수 튜닝 (Muon 옵티마이저)

고전적인 $3$차 다항식 $g(\sigma) = 1.5\sigma - 0.5\sigma^3$ 는 $0$ 근처에서의 기울기가 $g'(0) = 1.5$ 에 불과합니다. 행렬이 커서 $X_0 = M/\|M\|_F$ 로 나누면 작은 특잇값 $\sigma_i \ll 1$ 이 $0.01$ 이하까지 내려가는데, $1.5$ 배씩만 커져서는 $1$ 에 도달하는 데 $10$회 이상의 반복이 필요합니다.

이를 가속하기 위해 행렬 곱 한 번을 더 묶어 **$5$차 홀수 다항식** $\varphi(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ 형태로 일반화할 수 있습니다.

$$
A_k = X_k X_k^\top, \qquad X_{k+1} = a X_k + \left(b A_k + c A_k^2\right) X_k
$$

- **기본 5차 계수 $(a, b, c) = (2, -1.5, 0.5)$**: $\varphi(1) = 1$, $\varphi'(1) = \varphi''(1) = 0$ 조건을 만족해 정확히 $1$ 로 수렴($3$차 수렴)하며, $0$ 근처 기울기가 $2$ 입니다.
- **튜닝된 5차 계수 $(a, b, c) = (3.4445, -4.7750, 2.0315)$** (Muon 기본값): 정확히 $1$ 에 멈추는 대신 $0$ 근처 기울기를 $3.4445$ 로 극대화하고 $[0.7, 1.3]$ 구간에서 진동하도록 허용하여, 단 **$5$회 반복**만으로 아주 작은 특잇값까지 $1$ 근처로 빠르게 끌어올립니다.

### Worked Example 2: $\mathbf{M} = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}$ 의 Newton-Schulz 특잇값 수렴 비교

행렬 $\mathbf{M} = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}$ 의 원래 특잇값은 $(\sigma_1, \sigma_2) \approx (2.2882, 0.8740)$ 이며, 프로베니우스 노름은 $\|\mathbf{M}\|_F = \sqrt{2^2 + 1^2 + 0^2 + 1^2} = \sqrt{6} \approx 2.4495$ 입니다. 정규화한 초기 행렬 $X_0 = \mathbf{M} / \sqrt{6}$ 의 두 특잇값은 다음과 같습니다.

$$
\sigma_1^{(0)} \approx \frac{2.2882}{2.4495} \approx 0.9342, \qquad \sigma_2^{(0)} \approx \frac{0.8740}{2.4495} \approx 0.3568
$$

고전적 $3$차 Newton-Schulz ($g(\sigma) = 1.5\sigma - 0.5\sigma^3$) 와 $5$차 기본 계수 ($\varphi(\sigma) = 2\sigma - 1.5\sigma^3 + 0.5\sigma^5$) 의 첫 스텝을 직접 계산해 봅시다.

- **$3$차 Newton-Schulz 1스텝:**
  - $g(0.9342) = 1.5(0.9342) - 0.5(0.9342)^3 = 1.4013 - 0.4076 \approx 0.9936$
  - $g(0.3568) = 1.5(0.3568) - 0.5(0.3568)^3 = 0.5352 - 0.0227 \approx 0.5125$
- **$5$차 기본 계수 1스텝:**
  - $\varphi(0.9342) = 2(0.9342) - 1.5(0.9342)^3 + 0.5(0.9342)^5 \approx 1.8684 - 1.2229 + 0.3558 \approx 1.0012$
  - $\varphi(0.3568) = 2(0.3568) - 1.5(0.3568)^3 + 0.5(0.3568)^5 \approx 0.7136 - 0.0681 + 0.0029 \approx 0.6484$

$5$회 반복까지의 두 특잇값 $(\sigma_1^{(k)}, \sigma_2^{(k)})$ 변화는 다음과 같습니다.

| 반복 $k$ | $3$차 Newton-Schulz $(1.5\sigma - 0.5\sigma^3)$ | $5$차 기본 계수 $(2\sigma - 1.5\sigma^3 + 0.5\sigma^5)$ |
| :--- | :--- | :--- |
| $0$ | $(0.9342,\ 0.3568)$ | $(0.9342,\ 0.3568)$ |
| $1$ | $(0.9936,\ 0.5125)$ | $(1.0012,\ 0.6484)$ |
| $2$ | $(0.9999,\ 0.7015)$ | $(1.0000,\ 0.9452)$ |
| $3$ | $(1.0000,\ 0.8796)$ | $(1.0000,\ 1.0009)$ |
| $4$ | $(1.0000,\ 0.9791)$ | $(1.0000,\ 1.0000)$ |
| $5$ | $(1.0000,\ 0.9994)$ | $(1.0000,\ 1.0000)$ |

작은 특잇값 $0.3568$ 이 $3$차 방식에서는 $5$회 만에 $0.9994$ 에 도달하는 반면, $5$차 방식에서는 $3$회 만에 $1.0009$, $4$회 만에 유효숫자 $6$자리 이상으로 $1.000000$ 에 수렴합니다. 그리고 이렇게 얻은 최종 행렬 $X_5 \approx \begin{bmatrix} 0.9487 & 0.3162 \\ -0.3162 & 0.9487 \end{bmatrix}$ 은 SVD를 한 번도 호출하지 않고 구한 직교 행렬 $UV^\top$ 의 근사입니다. 적은 값은 극한 $UV^\top$ 이고, $5$회 반복값은 소수 셋째 자리까지 이 값과 같습니다.

<figure markdown>
![Newton-Schulz 다항식과 작은 특잇값의 수렴 궤적](images/05-newton-schulz.png)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> Newton-Schulz 반복이 특잇값을 $1$ 로 보내는 과정</span>

왼쪽은 한 스텝이 특잇값 $\sigma$ 를 어디로 보내는지 그린 곡선입니다. 3차 다항식의 계단 궤적이 $\sigma_2^{(0)} = 0.3568$ 에서 출발해 $1$ 로 올라갑니다. 3차 다항식은 $\sigma = \sqrt{3}$ 에서 $0$ 이 됩니다. 오른쪽은 반복 횟수에 따른 값입니다. 3차는 5회에 $0.9994$ 에 도달하고, 5차 기본형은 3회에 $1.0009$ 에 도달합니다.
</figcaption>
</figure>

---

## AI·딥러닝과의 연결

- **Muon 옵티마이저의 모멘텀 직교화**: [Muon 옵티마이저](../../ai/llm-techniques/optimizer/03-muon.md)는 대규모 언어 모델(GLM-4.5, Kimi K2, DeepSeek V4 등)의 은닉층 가중치 행렬을 갱신할 때, 기울기 모멘텀 행렬 $\mathbf{M}$ 을 스펙트럴 노름 제약 하의 최급강하 방향 $\operatorname{Orth}(\mathbf{M}) = UV^\top$ 로 바꿉니다. 거대한 행렬에 매 스텝 SVD를 실행하는 것은 불가능하므로, 5절에서 다룬 **Newton-Schulz $5$차 반복($5\sim 10$회)** 을 `bfloat16` 텐서 코어 행렬 곱셈으로 실행해 SVD 없이 직교화를 달성합니다.
- **순환 신경망과 상태 공간 모델의 고윳값 안정성**: [순환 신경망(RNN)](../../ai/d2l/06-rnn.md)과 [Mamba](../../llm-models/nvidia-mamba.md) 같은 상태 공간 모델은 은닉 상태가 시간 $t$ 에 걸쳐 $\mathbf{h}_t = A^t \mathbf{h}_0$ 형태로 전파됩니다. 이는 본질적으로 행렬 $A$ 의 **거듭제곱법**과 같아서, 주 고윳값 $|\lambda_1| > 1$ 이면 기울기 폭발이, $|\lambda_1| < 1$ 이면 기울기 소실이 일어납니다. [KDA](../../ai/attention/09-kda.md)나 직교 RNN은 상태 전이 행렬의 고윳값 크기나 특잇값을 $1$ 이하(또는 직교 회전)로 제어해 장문맥 안정성을 확보합니다.
- **저랭크 압축(LoRA / MLA)과 SVD**: [MLA(Multi-head Latent Attention)](../../ai/attention/05-mla.md)의 KV 잠재 압축과 가중치 저랭크 근사(LoRA, 가중치 가지치기)는 행렬 $W$ 의 상위 $r$ 개 특잇값만 남기는 Eckart-Young 최적 근사 $W_r = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$ 에 기반합니다. 이때 작은 특잇값까지 안정적으로 분리하려면 $W^\top W$ 가 아닌 이중대각화 기반 SVD를 사용해야 합니다.
- **RoPE 회전 행렬의 직교 스펙트럼**: [RoPE(회전 위치 인코딩)](../../ai/llm-techniques/01-rope.md)는 $2\times 2$ 회전 블록들로 구성된 직교 행렬 $R_\Theta$ 를 쿼리·키 벡터에 곱합니다. 직교 행렬의 모든 고윳값은 복소 단위원 위($|\lambda_i| = 1$)에 놓이고 모든 특잇값이 $1$ ($\kappa_2(R_\Theta) = 1$)이므로, 시퀀스 길이가 길어져도 위치 인코딩 변환 자체가 벡터 노름이나 조건수를 악화시키지 않습니다.

---

## 정리

| 알고리즘 | 목적 | 핵심 아이디어 | 주요 수치 성질 |
| :--- | :--- | :--- | :--- |
| 거듭제곱법 & 레일리 몫 | 지배적 고윳값·고유벡터 $1$개 | $A^k \mathbf{x}^{(0)}$ 정규화 + $\mathbf{x}^\top A \mathbf{x}$ | 수렴률 $\lvert \lambda_2/\lambda_1 \rvert^k$, 대칭 시 고윳값 $O(\epsilon^2)$ 정확도 |
| 이동 역반복 | 특정 값 $\sigma$ 근처의 고윳값 | $(A - \sigma I)^{-1}$ 에 거듭제곱법 | $\sigma \approx \lambda_j$ 이면 초고속 수렴 ($PA=LU$ 재사용) |
| QR 알고리즘 | 행렬의 모든 고윳값 | $A_k - \mu_k I = Q_k R_k$, $A_{k+1} = R_k Q_k + \mu_k I$ | 직교 닮음으로 고윳값 보존, 삼중대각 + Wilkinson 이동 시 $3$차 수렴 |
| Golub-Kahan SVD | 모든 특잇값과 특잇벡터 | 하우스홀더 이중대각화 + 암묵적 QR | $A^\top A$ 제곱을 피해 $\kappa^2$ 정밀도 손실 방지 |
| Newton-Schulz 반복 | 직교 인자 $UV^\top$ 근사 | $X_{k+1} = \frac{1}{2}X_k(3I - X_k^\top X_k)$ (또는 $5$차식) | 역행렬·분기 없이 `GEMM` 만으로 $2$차 이상 수렴 ($\sigma_i \in (0,\sqrt{3})$) |

- 상삼각·삼중대각·이중대각 변환에 쓰이는 하우스홀더 반사와 QR 분해의 기초는 [4. 선형 연립방정식: LU와 QR 분해](04-linear-systems-lu-qr.md)를 참고하십시오.
- 고윳값, 특잇값 분해, 극 분해의 선형대수적 정의는 [선형대수](../linear-algebra/index.md)에서 확인할 수 있습니다.
- Newton-Schulz 반복의 뿌리인 뉴턴법과 다변수 비선형 방정식의 2차 수렴 이론은 다음 장인 [6. 비선형 방정식과 뉴턴법](06-nonlinear-roots-newton.md)에서 자세히 다룹니다.
