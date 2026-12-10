---
title: AI
tags:
  - ai
---

# AI

AI 모델의 구조와 학습 방법을 다루는 교재를 장 단위로 정리합니다.
교재 한 권이 디렉터리 하나에 대응하고, 디렉터리 안의 문서는 장 순서대로 배열됩니다.

선형대수, 확률론, 최적화 이론처럼 모델과 무관하게 성립하는 수학은 [수학](../math/index.md) 섹션에 둡니다.
이 섹션은 그 수학을 모델에 적용하는 부분을 다룹니다.

## 교재

| 교재 | 상태 | 정리 |
| --- | --- | --- |
| 신경망 기초 (Dive into Deep Learning) | 1~9장 정리 | [바로 가기](d2l/index.md) |
| 강화 학습 (Sutton & Barto, Reinforcement Learning: An Introduction) | 1~13장 정리, LLM 후속 학습 2개 장 추가 | [바로 가기](rl/index.md) |
| 어텐션 메커니즘 (최신 LLM의 어텐션 변형) | 1~9장 정리 | [바로 가기](attention/index.md) |
| LLM 핵심 기법 (RoPE, 긴 문맥, 정규화, 옵티마이저, MoE, MTP, Prefill과 Decode, 루프 아키텍처, 양자화) | 1~9장 정리 | [바로 가기](llm-techniques/index.md) |
| 에이전트 (Model Context Protocol 등 에이전트 프로토콜과 구조) | 1장 정리 | [바로 가기](agent/index.md) |
| 의사결정 AI (TypeSafe Jev 시리즈) | 1~5장 정리 | [바로 가기](decision-ai/index.md) |

## 새 교재를 추가하는 방법

1. 교재가 이 섹션에 속하는지 확인합니다. 모델을 다루지 않는 수학 교재는 `docs/math/` 에 둡니다.
2. `docs/ai/` 아래에 교재 이름을 딴 디렉터리를 만듭니다.
3. 그 안에 `index.md` 를 두고 교재의 개요와 목차를 적습니다.
4. 장별 문서는 `01-`, `02-` 처럼 번호를 앞에 붙여서 정렬 순서를 명확하게 합니다.
5. `mkdocs.yml` 의 `nav` 에 새 항목을 추가합니다.
