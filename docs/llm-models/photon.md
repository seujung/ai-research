---
title: PHOTON 아키텍처 리뷰
tags:
  - photon
  - hierarchical-transformer
  - kv-cache
  - recursive-generation
---
# LLM Model: PHOTON 아키텍처 리뷰

Fujitsu, RIKEN AIP, 도쿄과학대, 도카이대 연구진이 `2026. 1. 8.` 공개한 **PHOTON**(Parallel Hierarchical Operation for TOp-down Networks) 논문(`arXiv:2512.20687v2`)을 정리합니다.
표준 트랜스포머는 디코딩 단계에서 매 토큰마다 길어지는 KV 캐시를 반복해서 읽으므로 메모리 대역폭 병목을 겪습니다.
PHOTON은 수평적 토큰 단위 스캐닝을 수직적 다중 해상도 문맥 스캐닝으로 대체합니다.
상향식 인코더가 토큰을 저빈도 잠재 스트림으로 압축하고, 하향식 로컬 디코더가 청크 단위로 토큰을 병렬 복원합니다.
디코더 병목 복원값으로 최상위 스트림만 갱신하는 <strong>재귀 생성(RecGen)</strong>을 결합해 단위 메모리당 처리량(TPM)을 최대 $1{,}856$배 높였습니다.


## 1. 한 문장 요약

> 상향식 인코더로 토큰을 압축하고 로컬 병렬 디코더로 복원합니다. 최상위 잠재 스트림만 재귀 갱신해 KV 캐시 트래픽을 줄이는 계층형 언어 모델입니다.

기존 자기회귀 트랜스포머는 평탄한 토큰 이력을 수평으로 훑으며 다음 토큰을 생성합니다([Prefill과 Decode](../ai/llm-techniques/07-prefill-decode.md)).
문맥 길이 $T$가 길어지면 프리필은 연산량에 묶입니다. 반면 디코딩은 커진 KV 캐시를 매 스텝 읽고 쓰는 메모리 대역폭에 묶입니다.
저자들은 자연어가 서브워드·단어·문장·문서로 이루어진 계층 구조라는 점에 주목했습니다.
PHOTON은 전역 문맥을 압축된 상위 잠재 상태로 유지하고, 세밀한 토큰 생성은 크기가 고정된 로컬 어텐션 창으로 분리합니다.

### 기존 Transformer와의 차별점: 가로 탐색 vs 세로 탐색

<figure class="arch-diagram" markdown>
![기존 Transformer와 Fujitsu Kozuchi PHOTON 탐색 방식 비교](images/llm-photon-vs-transformer.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> 기존 Transformer(가로 탐색)와 Fujitsu Kozuchi PHOTON(세로 계층 탐색) 비교</span>

기존 Transformer는 과거 토큰 전체를 매 스텝 참조합니다. 반면 PHOTON은 문맥 요약 계층에서 질의에 필요한 부분만 세부·원문으로 내려가 읽습니다.
</figcaption>
</figure>

| 구분 | 기존 Transformer | Fujitsu Kozuchi PHOTON |
| --- | --- | --- |
| 탐색 방향 | **가로 방향**: 과거 토큰 전체를 평평하게 훑음 | **세로 방향**: 전체 요약에서 필요한 세부·원문으로 내려감 |
| 불필요한 문맥 처리 | 모든 과거 토큰에 어텐션 가중치를 계산 | 관련 없는 구간은 요약 그대로 참조하고 세부 탐색 생략 |
| 장문 시 부하 변화 | 문장이 길수록 참조 대상이 늘어 부하 급증 | 계층화로 참조 대상을 줄여 연산·메모리 부하 절감 |
| 모델 도입 방식 | 구조 변경 시 새로 학습하는 경우가 많음 | 모델 변환 기술로 기존 첨단 모델의 지식을 계승해 단계적 전환 |

세로 축은 신경망의 층(layer) 깊이가 아니라 문맥의 요약 해상도 계층을 뜻합니다.
Fujitsu는 `2026. 12. 4.` 보도자료에서 이 구조를 상용화한 **Fujitsu Kozuchi PHOTON**을 발표했습니다.
보도자료는 기존 오픈 웨이트 Transformer를 PHOTON으로 바꾸는 모델 변환 기술을 소개합니다.
이 기술을 약 100만 토큰의 장문 병렬 처리에 적용한 결과, 추론 처리량이 변환 전보다 약 10배 향상되었습니다.
또한 풀스크래치로 학습한 `Fujitsu Kozuchi PHOTON 35B A3B`도 함께 공개했습니다.

## 2. 공개 사양과 모델 구성

논문에 기록된 PHOTON의 학습 설정과 모델 구성은 다음과 같습니다.
저자들은 LLaMA 구조를 기반으로 600M, 900M, 1.2B 세 규모의 PHOTON, Vanilla Transformer, Block Transformer를 비교했습니다.

| 항목 | 확인된 내용 | 비고 |
| --- | --- | --- |
| 논문 공개일 | `2026. 1. 8.` (`v2`) | `v1`은 `2025. 12. 22.` 제출 |
| 계층 구성 (대표) | $L = 2$ 단계 ($C_1 = 4$, $C_2 = 4$) | 메타 문맥 길이 $C_{\le 2} = 16$ |
| 모델 규모 (총 파라미터) | 600M (`646,399,104`) · 900M (`907,162,368`) · 1.2B (`1,229,531,520`) | 베이스라인과 FLOPs·파라미터 정렬 |
| 사전학습 코퍼스 | 134B Pile-uncopyrighted | 177,008,913개 문서, 134,217,728,000토큰 |
| 토크나이저 및 어휘 크기 | LLaMA 토크나이저 ($\#(\mathcal{V}) = 32{,}000$) | 임베딩 차원 $d_{\text{emb}}$는 규모별 상이 |
| 학습 설정 | 문맥 길이 $2{,}048$, 배치 크기 $256$, 1 에폭 | Adam ($\text{lr}=3\times 10^{-4}$), 3,000스텝 워밍업 |
| 실험 하드웨어 | NVIDIA DGX H200 | PF·DE 두 서빙 환경에서 측정 |

600M, 900M, 1.2B 모델의 세부 모듈 규격(논문 Table 10~12)은 아래 표와 같습니다.

| 구성 요소 | PHOTON 600M | PHOTON 900M | PHOTON 1.2B |
| --- | --- | --- | --- |
| 인코더 초입 임베더 | $d = 416$ (`13.31M`) | $d = 448$ (`14.34M`) | $d = 480$ (`15.36M`) |
| 은닉 / FFN 중간 차원 | `1,664 / 4,096` | `1,792 / 4,608` | `1,920 / 5,120` |
| 어텐션 / KV 헤드 / 헤드 차원 | `32 / 32 / 52` | `32 / 32 / 56` | `32 / 32 / 60` |
| 인코더 $l=1, 2$ 층 수 | 각 `4`층 | 각 `5`층 | 각 `6`층 |
| 디코더 $l=2, 1$ 층 수 | 각 `4`층 | 각 `5`층 | 각 `6`층 |
| 디코더 $l=1$ 임베더 / LM Head | 각 `53.25M` ($d=1664$) | 각 `57.34M` ($d=1792$) | 각 `61.44M` ($d=1920$) |

논문에 포함되지 않은 항목도 구분해야 합니다.
1.2B 이상의 대형 모델 검증, Pile 외 다중 코퍼스 평가, 공개 가중치 및 `config.json` 배포 여부는 논문에서 확인되지 않습니다.

## 3. 아키텍처 분석: 계층 인코더-디코더와 재귀 생성

<figure class="arch-diagram" markdown>
![PHOTON 계층 구조와 재귀 생성 흐름](images/llm-photon-arch.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> PHOTON 계층 구조와 재귀 생성(RecGen) 흐름</span>

왼쪽은 $L=2$ 계층의 상향식 인코더($\mathcal{E}^{(1)}, \mathcal{E}^{(2)}$)와 청크 병렬 하향식 디코더($\mathcal{D}^{(2)}, \mathcal{D}^{(1)}$) 구조입니다. 오른쪽은 1회 프리필 뒤 최상위 캐시 $\mathrm{KV}^{(L)}$만 유지하고 디코더 병목 복원값으로 최상위 스트림을 갱신하는 RecGen 절차입니다.
</figcaption>
</figure>

길이 $T$인 입력 임베딩 $X^{(0)} \in \mathbb{R}^{T \times D_0}$은 $L$단계 인코더를 거쳐 압축된 뒤 $L$단계 디코더를 거쳐 복원됩니다.
전체 사상 식은 $\widehat{X}^{(0)} = \mathcal{D}_\theta^{(1)} \circ \cdots \circ \mathcal{D}_\theta^{(L)} \circ \mathcal{E}_\theta^{(L)} \circ \cdots \circ \mathcal{E}_\theta^{(1)}(X^{(0)})$입니다.

```mermaid
flowchart LR
    X0("입력 임베딩 X⁽⁰⁾<br/>길이 T") --> E1("인코더 E⁽¹⁾<br/>청크 C₁=4 · 길이 T/4")
    E1 --> E2("인코더 E⁽²⁾<br/>청크 C₂=4 · 길이 T/16")
    E2 --> XL("최상위 잠재 X⁽²⁾<br/>KV⁽²⁾만 전역 유지")
    XL --> D2("디코더 D⁽²⁾<br/>변환기 + 병렬 로컬 G⁽²⁾")
    D2 -->|"병목 복원값 X̂⁽¹⁾"| D1("디코더 D⁽¹⁾<br/>변환기 + 병렬 로컬 G⁽¹⁾")
    D1 --> OUT("출력 로짓 X̂⁽⁰⁾")
    D2 -.->|"RecGen: 청커 C⁽²⁾로 요약<br/>상향식 재인코딩 생략"| XL
```

### 계층 인코더(Hierarchical Encoder)

레벨 $l \in \{1, \dots, L\}$의 인코더 $\mathcal{E}_\theta^{(l)}$는 레벨 $(l-1)$의 표현 $X^{(l-1)}$을 청크 길이 $C_l$단위로 묶어 처리합니다.
단위 수 $M_l = M_{l-1} / C_l$가 되므로 상위 레벨로 갈수록 시퀀스 길이가 줄어듭니다($M_0 \ge M_1 \ge \dots \ge M_L$).

$$
X^{(l)} = \mathcal{E}_\theta^{(l)}\!\left(X^{(l-1)}\right) := \mathcal{F}_\theta^{(l)} \circ \mathcal{C}_\theta^{(l)}\!\left(X^{(l-1)}\right)
$$

1. **컨텍스트 청커(Context Chunker, $\mathcal{C}_\theta^{(l)}$)**: 각 청크 구간 $I_g^{(l)}$에 속한 $C_l$개의 하위 표현을 단일 청크 임베딩 $A_g^{(l)} \in \mathbb{R}^{D_l}$로 합칩니다. 600M~1.2B 구현에서는 $l=1$에 단순 연결(concatenation)을, $l=2$에 선형 투영(linear)을 씁니다.
2. **컨텍스트 인코더(Context Encoder, $\mathcal{F}_\theta^{(l)}$)**: 청크 임베딩 $\{A_g^{(l)}\}_{g=1}^{M_l}$에 자기회귀 트랜스포머를 적용해 문맥화된 상태 $X^{(l)}$을 만듭니다. 토큰 대신 청크 단위로 전역 어텐션을 계산해 시간 해상도를 낮춥니다.

### 계층 디코더(Hierarchical Decoder)

디코더 $\mathcal{D}_\theta^{(l)}$는 상위 잠재 상태 $\widehat{X}^{(l)}$을 받아 하위 스트림 $\widehat{X}^{(l-1)}$을 청크마다 독립적으로 복원합니다.

$$
\widehat{X}^{(l-1)} = \mathcal{D}_\theta^{(l)}\!\left(\widehat{X}^{(l)}\right) := \mathcal{G}_\theta^{(l)} \circ \mathcal{U}_\theta^{(l)}\!\left(\widehat{X}^{(l)}\right)
$$

1. **컨텍스트 변환기(Context Converter, $\mathcal{U}_\theta^{(l)}$)**: 인과성을 지키기 위해 $g$번째 청크를 생성할 때 직전의 상위 잠재 벡터 $\widehat{X}_{g-1}^{(l)}$을 사용합니다. 1차원 합성곱(1D convolution)으로 단일 벡터를 $R_l$개의 조건 접두사 $U_{g-1}^{(l)} \in \mathbb{R}^{R_l \times D_{l-1}}$로 확장합니다.
2. **컨텍스트 디코더(Context Decoder, $\mathcal{G}_\theta^{(l)}$)**: 각 청크 안에서 접두사 $U_{g-1}^{(l)}$과 선행 복원 상태 $\widehat{X}_{I_g^{(l)}, <j}^{(l-1)}$에만 인과 마스크를 적용해 자기회귀 생성합니다. 최대 어텐션 범위가 $R_l + C_l$로 고정되어 전역 길이 $T$와 무관하며, 모든 청크 $g \in [M_l]$을 병렬로 디코딩합니다.

### 학습 목적 함수와 재귀 일관성

PHOTON은 표준 다음 토큰 예측 손실 $\mathcal{L}_{\mathrm{token}}$에 계층 간 복원 일관성을 강제하는 재귀 손실 $\mathcal{L}_{\mathrm{rec}}$를 더합니다.

$$
\mathcal{L}_{\mathrm{PHOTON}}(\theta, \mathcal{D}) = \mathcal{L}_{\mathrm{token}} + \alpha \mathcal{L}_{\mathrm{rec}}, \qquad \mathcal{L}_{\mathrm{rec}} = \sum_{l=1}^{L} \sum_{g=1}^{M_l} D\!\left(\widehat{X}_{I_g^{(l)}}^{(l-1)},\, X_{I_g^{(l)}}^{(l-1)}\right)
$$

비유사도 함수 $D(\cdot, \cdot)$는 위치별 코사인 거리($1 - \mathrm{CosineSimilarity}$)의 평균입니다.
다음 토큰 손실만으로는 중간 인코더 상태를 디코더가 정확히 복원하도록 보장하지 못합니다.
$\mathcal{L}_{\mathrm{rec}}$는 상향식 압축 정보와 하향식 복원 상태를 정렬해 후속 재귀 생성의 기반을 만듭니다.

### 재귀 생성(RecGen)과 분포 동치성

일반적인 계층 생성(**HierGen**)은 새 토큰이 나올 때마다 인코더 전 계층을 다시 통과시켜 상태를 갱신해야 합니다.
<strong>재귀 생성(RecGen)</strong>은 한 번의 프리필 뒤 최상위 캐시 $\mathrm{KV}^{(L)}$만 남기고 레벨 $1, \dots, L-1$의 인코더 캐시를 버립니다.
메타 문맥 스텝 $g \to g+1$마다 먼저 $X_g^{(L)}$ 조건으로 하향식 디코더를 실행해 $C_{\le L}$개 토큰과 병목 복원값 $\widehat{X}_{I_{g+1}^{(L)}}^{(L-1)}$을 얻습니다.
그다음 상향식 재인코딩 없이 청커로 $\widehat{A}_{g+1}^{(L)} := \mathcal{C}_\theta^{(L)}(\widehat{X}_{I_{g+1}^{(L)}}^{(L-1)})$을 구하고, 최상위 인코더만 1스텝 갱신합니다.

$$
\left(X_{g+1}^{(L)},\, \mathrm{KV}_{\le g+1}^{(L)}\right) = \mathrm{STEP}_{\mathcal{F}_\theta^{(L)}}\!\left(\widehat{A}_{g+1}^{(L)},\, \mathrm{KV}_{\le g}^{(L)}\right)
$$

논문 부록 A(Theorem A.6)는 두 조건 아래에서 RecGen이 HierGen과 같은 출력 분포($p_\theta^{\mathrm{Rec}} = p_\theta^{\mathrm{Hier}}$)를 유도함을 귀납법으로 증명합니다.
최상위 인코더 갱신이 결정론적이고(Assumption A.1), 병목 경계 $L \to L-1$에서 재귀 일관성 $\widehat{X}_{I_g^{(L)}}^{(L-1)} = X_{I_g^{(L)}}^{(L-1)}$이 성립하는 경우입니다.
이 설계 덕분에 디코딩 시 GPU에는 계층 디코더와 최상위 인코더 일부만 상주하면 되며, 모델 상주 메모리도 절반 가까이 줄어듭니다.

### 구성 요소 한눈에 보기

| 구성 요소 | PHOTON 방식 | 관련 설명 장 |
| --- | --- | --- |
| 전역 시퀀스 모델링 | 청크 인코더 $\mathcal{F}_\theta^{(l)}$ ($l=1, 2$에서 $T/4, T/16$ 길이) | [Prefill과 Decode](../ai/llm-techniques/07-prefill-decode.md) |
| 로컬 토큰 디코딩 | 청크별 독립 인과 디코더 $\mathcal{G}_\theta^{(l)}$ (고정 범위 $R_l + C_l$) | [슬라이딩 창과 로컬·전역 교차](../ai/attention/04-sliding-window.md) |
| 어텐션 헤드 구조 | LLaMA 기반 32헤드 MHA (KV 헤드 32개) | [KV 캐시, MQA, GQA](../ai/attention/03-mqa-gqa.md) |
| 정규화 · 토크나이저 | RMSNorm · LLaMA 토크나이저 ($\#(\mathcal{V}) = 32{,}000$) | [정규화와 로짓 안정화](../ai/llm-techniques/03-normalization.md) |
| 학습 목적 · 옵티마이저 | $\mathcal{L}_{\mathrm{token}} + \alpha \mathcal{L}_{\mathrm{rec}}$ · Adam ($\text{lr}=3\times 10^{-4}$) | [Adam](../ai/llm-techniques/optimizer/01-adam.md) |

## 4. 비용 계산: KV 캐시 크기와 처리량

PHOTON의 점근적 복잡도(길이 $T$ 생성 기준)는 다음과 같이 줄어듭니다.

| 추론 방식 | 전역 KV 캐시 크기 | 누적 전역 KV 읽기량 | 로컬 디코더 KV 특성 |
| --- | --- | --- | --- |
| Vanilla Transformer | $\mathcal{O}(T)$ | $\mathcal{O}(T^2)$ | 해당 없음 |
| PHOTON (HierGen) | $\sum_{l=1}^{L} \mathcal{O}(T / C_{\le l})$ | $\sum_{l=1}^{L} \mathcal{O}\!\left((T / C_{\le l})^2\right)$ | 창 크기 $\mathcal{O}(R_l + C_l)$, 청크 병렬 |
| PHOTON (RecGen) | $\mathcal{O}(T / C_{\le L})$ | $\mathcal{O}\!\left((T / C_{\le L})^2\right)$ | 청크 경계에서 로컬 KV 폐기 |

저자들은 두 서빙 환경에서 샘플당 KV 메모리(GiB), 처리량(K tok/s), **TPM**(Throughput/Memory, K tok/s/GiB)을 측정했습니다(Table 1, $L=2, C_1=4, C_2=4, \alpha=0.0$).
프리필 중심(**PF**)은 입력 $2{,}048$에 출력 $128$, 디코딩 중심(**DE**)은 입력 $128$에 출력 $2{,}048$ 조건입니다.

| 모델 (규모) | TPM PF↑ | TPM DE↑ | 메모리 PF↓ | 메모리 DE↓ | 처리량 PF↑ | 처리량 DE↑ | WikiText PPL↓ | 제로샷 평균↑ (HS·SciQ·ARCe) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla (600M) | 3.24 | 7.35 | 0.275 | 0.230 | 0.89 | 1.69 | **22.38** | **52.49** |
| Block (600M) | 562.73 | 1528.71 | 0.044 | 0.031 | 24.76 | 47.39 | 27.25 | 49.98 |
| PHOTON (600M) | **1262.58** | **3062.17** | **0.031** | **0.023** | **39.14** | **70.43** | 29.91 | 48.72 |
| Vanilla (900M) | 3.99 | 6.61 | 0.298 | 0.354 | 1.19 | 2.34 | **20.41** | **56.18** |
| Block (900M) | 485.74 | 1386.05 | 0.054 | 0.038 | 26.23 | 52.67 | 26.37 | 50.56 |
| PHOTON (900M) | **1141.62** | **2797.04** | **0.037** | **0.027** | **42.24** | **75.52** | 26.23 | 50.52 |
| Vanilla (1.2B) | 1.21 | 2.56 | 0.439 | 0.390 | 0.53 | 1.00 | **19.68** | **58.83** |
| Block (1.2B) | 205.00 | 540.20 | 0.070 | 0.051 | 14.35 | 27.55 | **22.84** | **54.16** |
| PHOTON (1.2B) | **543.86** | **1216.67** | **0.044** | **0.036** | **23.93** | **43.80** | 23.79 | 52.08 |

1.2B 모델의 DE 조건에서 PHOTON은 Vanilla Transformer 대비 KV 메모리를 $10.8$배 줄이고 처리량을 $43.8$배 높여 TPM을 $2.56$에서 $1216.67$로 **475배** 끌어올렸습니다.
여기에 600M 모델에 RecGen을 적용하면 HierGen 대비 효율이 한 번 더 개선됩니다(Table 2).

| 지표 | 환경 | HierGen (600M) | RecGen (600M) | 개선 배율 |
| --- | --- | --- | --- | --- |
| TPM (K tok/s/GiB)↑ | PF / DE | 1262.58 / 3062.17 | **2828.06 / 13642.50** | 약 2.2배 / **4.5배** |
| 메모리 (GiB/샘플)↓ | PF / DE | 0.031 / 0.023 | **0.031 / 0.012** | 1.0배 / **1.9배** |
| 처리량 (K tok/s)↑ | PF / DE | 39.14 / 70.43 | **87.67 / 163.71** | 약 2.2배 / **2.3배** |

600M Vanilla Transformer의 DE TPM이 `7.35`이므로, RecGen을 적용한 PHOTON의 `13642.50`은 최대 **1,856배**에 해당합니다.

## 5. 검증 실험과 트레이드오프

### TPM-품질 파레토 프런티어

PHOTON은 모든 규모와 PF·DE 환경에서 Block Transformer보다 높은 TPM을 기록하며 파레토 프런티어를 앞섭니다.
다만 동일 학습 연산량(FLOPs)에서 Vanilla Transformer보다는 WikiText PPL이 다소 높습니다(1.2B 기준 `19.68` vs `23.79`).
저자들은 절약한 메모리 대역폭을 추론 시점 연산(test-time scaling)에 재투자해 품질 격차를 메울 여지가 있다고 해석합니다.

### 청크 길이와 재귀 손실 제거 실험

- **청크 길이 $(C_1, C_2)$ 조절(Table 3)**: 600M 모델에서 청크를 $(4, 4)$에서 $(2, 2)$로 줄이면 WikiText PPL이 `29.91`에서 `24.28`로 개선됩니다. 평균 제로샷 정확도도 `48.72`에서 `52.01`로 오릅니다. 대신 상위 시퀀스 길이 $M_2 = T / (C_1 C_2)$가 4배 길어져 DE TPM은 `3062.17`에서 `418.30`으로 낮아집니다.
- **재귀 손실 가중치 $\alpha$ (Appendix B.1, B.3)**: $\alpha \in [0.0, 0.4]$ 실험에서 $\alpha \approx 0.3$일 때 제로샷 정확도가 가장 높았습니다. 반면 $\alpha = 0.4$에서는 PPL과 정확도가 함께 하락했습니다. 학습이 진행될수록 $\mathcal{L}_{\mathrm{rec}}$는 꾸준히 감소하며, $\alpha = 0$일 때도 감소 추세가 관찰됩니다.
- **평가 한계와 연구 한계**: RecGen은 정답 토큰 대신 모델이 복원한 잠재 상태로 전역 상태를 갱신합니다. 따라서 표준 교사 강요(teacher-forcing) 기반 가능도 평가에 바로 넣기 어렵습니다. 논문은 PPL과 제로샷 점수를 HierGen 기준으로 보고했습니다. 저자들은 단일 코퍼스(Pile) 사용, 최대 1.2B 규모 제한, 청크·변환기 폭의 전면적인 민감도 분석 부재도 한계로 명시했습니다.

## 6. 다른 계열과 비교

| 항목 | [Gemma](gemma.md) | [DeepSeek](deepseek.md) | [Qwen](qwen.md) | [GLM](glm.md) | [Kimi](kimi.md) | [NVIDIA Mamba](nvidia-mamba.md) | PHOTON |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 최신 / 실험 규모 | Gemma 4 31B | V4-Pro 1.6T/49B | Qwen3.5-397B | GLM-5.4 (~750B) | K3 2.8T/104B | Nemotron 3 Ultra 550B | 600M · 900M · 1.2B |
| 긴 문맥 전략 | 로컬·전역 GQA | MLA + CSA·HCA | Gated DeltaNet + GQA | MLA + DSA + 루프 | KDA + MLA | Mamba-2 + GQA | 다중 해상도 계층 인코더-디코더 |
| KV 캐시 절감 원리 | 슬라이딩 창 + GQA | 저차원 잠재 투영 | 선형 상태 + GQA | 희소 인덱스 + 창 | 채널 감쇠 + MLA | 상수 SSM 상태 | 저빈도 최상위 KV + 로컬 병렬 디코딩 |
| 디코딩 단위 | 토큰 단위 | 토큰 단위 | 토큰 단위 | 토큰 단위 | 토큰 단위 | 토큰 단위 | 메타 문맥($C_{\le L}$)별 병렬 로컬 복원 |

다른 계열은 어텐션 헤드 압축(MLA), 희소 선택(DSA), 선형 순환(Mamba-2·KDA)으로 토큰 단위 타임라인의 KV 부담을 낮춥니다.
반면 PHOTON은 생성 타임라인 자체를 다중 해상도 계층으로 쪼갭니다.
서브워드 토큰 모델에 영속적 상위 상태와 병렬 로컬 디코더를 결합했습니다.
덕분에 바이트 단위 압축에 집중했던 MEGABYTE나 단일 계층 블록 구조인 Block Transformer와 차별화됩니다.

## 참고 자료

- Ichikawa et al., [PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation](https://arxiv.org/abs/2512.20687v2) (`arXiv:2512.20687v2`), 2026.
- Fujitsu, [Fujitsu Kozuchi PHOTON 보도자료](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02), `2026. 12. 4.`
- Ho et al., [Block Transformer: Global-to-Local Language Modeling for Fast Inference](https://arxiv.org/abs/2406.02657), NeurIPS 2024.
- [LLM 핵심 기법 7장: Prefill과 Decode](../ai/llm-techniques/07-prefill-decode.md).
- [어텐션 메커니즘 3장: KV 캐시, MQA, GQA](../ai/attention/03-mqa-gqa.md).
