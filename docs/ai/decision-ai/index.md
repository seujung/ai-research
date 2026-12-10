---
title: 의사결정 AI
tags:
  - jev
  - decision-ai
  - typesafe
---

# 의사결정 AI

텍스트를 생성하지 않고 후보 위의 확률 분포와 타입이 정해진 값을 돌려주는 판단 전용 모델(System One 모델)을 다룹니다.
TypeSafe AI의 Jev를 중심으로 API 구조, 확률 보정과 임계값, 시스템 설계 패턴, 한계와 생태계를 다섯 장으로 정리합니다.

## 목차

| 장 | 다루는 내용 |
| --- | --- |
| [1. 글을 쓰지 않는 AI, Jev 개요](01-jev-overview.md) | Jev는 무엇이고 왜 등장했는가, LLM과의 차이 |
| [2. 세 가지 질문: Choice, Noul, Score](02-jev-primitives.md) | Choice, Noul, Score의 요청과 응답 구조 |
| [3. 확률을 믿어도 되는가: 보정, 임계값, 기권](03-jev-calibration.md) | 보정 지표, 임계값 선택, 기권과 리스크 제어 |
| [4. 설계 패턴: 판단은 모델이, 정책은 코드가](04-jev-patterns.md) | 라우팅, 하이브리드, 가드레일, RAG, 에이전트 패턴 |
| [5. 한계, 비판, 그리고 생태계](05-jev-limits.md) | 약점, 비판, 프롬프트와의 비교, 호환·경쟁 모델 |
