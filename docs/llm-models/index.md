---
title: LLM 구조
tags:
  - llm
  - architecture
---

# LLM 구조

주요 오픈 대형 언어 모델(LLM) 계열과 최신 아키텍처 논문의 구조를 정리합니다.
각 모델의 층 배치, 어텐션·믹서 조합, 긴 문맥 전략, KV 캐시와 추론 비용을 수식과 도표로 다룹니다.
개별 구성 요소의 이론과 손계산 예시는 [AI 섹션](../ai/index.md)의 [어텐션 메커니즘](../ai/attention/index.md) 및 [LLM 핵심 기법](../ai/llm-techniques/index.md) 장으로 연결합니다.

## 모델 및 아키텍처 목록

| 모델 / 아키텍처 | 핵심 구조 특징 | 정리 |
| --- | --- | --- |
| Gemma 계열 | 로컬·전역 GQA 교차, $K=V$ 공유, 층 간 KV 공유, QK-Norm · V-Norm | [바로 가기](gemma.md) |
| DeepSeek 계열 | MLA 저차원 잠재 압축, DSA · CSA · HCA, 싱크 로짓, 무보조손실 MoE | [바로 가기](deepseek.md) |
| Qwen 계열 | Gated DeltaNet + 게이트 GQA (3:1 하이브리드), 부분 RoPE, 세분화 MoE | [바로 가기](qwen.md) |
| GLM 계열 | 헤드를 늘린 GQA, MLA + DSA + IndexShare, Muon Split | [바로 가기](glm.md) |
| GLM-5.4 | 78층 중 중간 28층 2회 반복(Middle-Cycle), Gated Progressive Updates, Hybrid KV Cache | [바로 가기](glm-5-4.md) |
| Kimi 계열 | KDA(채널별 망각 게이트) + 게이트 MLA, NoPE, LatentMoE, MuonClip | [바로 가기](kimi.md) |
| NVIDIA Mamba (Nemotron) | Mamba-2 + 소수 GQA 하이브리드, 전 세대 NoPE, LatentMoE, 네이티브 NVFP4 | [바로 가기](nvidia-mamba.md) |
| PHOTON | 상향식 청크 인코더 + 청크 병렬 로컬 디코더, 최상위 스트림만 갱신하는 재귀 생성 | [바로 가기](photon.md) |

## 한눈에 비교

| 항목 | Gemma | DeepSeek | Qwen | GLM | Kimi | NVIDIA Mamba | PHOTON |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 최신 / 실험 규모 | Gemma 4 31B | V4-Pro 1.6T/49B | Qwen3.5-397B | GLM-5.4 (~750B) | K3 2.8T/104B | Nemotron 3 Ultra 550B | 600M · 900M · 1.2B |
| 긴 문맥 · KV 전략 | 로컬·전역 GQA | MLA + CSA·HCA | Gated DeltaNet + GQA | MLA + DSA + 루프 | KDA + MLA | Mamba-2 + GQA | 다중 해상도 계층 + 재귀 생성 |
| 위치 인코딩 | RoPE (전역 25%) | 분리 RoPE (64차원) | 부분 RoPE (25%) | 분리·부분 RoPE | NoPE | NoPE (전 세대) | LLaMA 기반 RoPE |
| MoE / FFN | 128 중 8 + 병렬 MLP | 256 중 8 + 공유 1 | 512 중 10 + 공유 1 | 256 중 8 + 공유 1 | LatentMoE 896 중 16 + 공유 2 | LatentMoE 512 중 22 + 공유 1 | 계층별 밀집 LLaMA FFN |

## 새 모델 문서를 추가하는 방법

1. `docs/llm-models/` 아래에 영문 약칭으로 마크다운 파일을 만듭니다. 예: `llama.md`
2. 관련 그림은 `docs/llm-models/images/` 아래에 둡니다.
3. 위 모델 목록 표와 비교 표에 새 항목을 추가합니다.
4. `mkdocs.yml`의 `nav`에서 `LLM 구조` 아래에 항목을 등록합니다.
