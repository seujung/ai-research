---
title: 홈
hide:
  - toc
---

<div class="page-header" markdown>

# AI Research

읽고, 유도하고, 기록합니다. 결론만 적는 대신 수식을 끝까지 따라가고 그림으로 확인합니다.

</div>

<nav class="filter-row" aria-label="분류">
  <span class="chip chip--active">전체</span>
  <a class="chip" href="trends/">트렌드</a>
  <a class="chip" href="papers/">논문</a>
  <a class="chip" href="llm-models/">LLM 구조</a>
  <a class="chip" href="ai/">AI</a>
  <a class="chip" href="math/">수학</a>
  <a class="chip" href="cs/">컴퓨터 과학</a>
  <a class="chip" href="physics/">물리</a>
</nav>

<ul class="entry-list">

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-12-08">2026년 12월 8일</time>
      <span class="entry__cat">트렌드</span>
    </div>
    <h3 class="entry__title"><a href="trends/2026/12/08/mcp/">Model Context Protocol(MCP): 아키텍처, 프로토콜 사양, 주요 논문 정리</a></h3>
    <p class="entry__desc">LLM과 외부 도구·데이터를 표준 인터페이스로 연결하는 Model Context Protocol(MCP)을 정리합니다. Host–Client–Server 아키텍처, Streamable HTTP와 OAuth 2.1, 여섯 가지 프리미티브, 그리고 2025–2026년 생태계 서베이·상호운용성·보안(Tool Poisoning, Rug Pull, MCPTox, ETDI) 논문을 다룹니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-12-07">2026년 12월 7일</time>
      <span class="entry__cat">수학</span>
    </div>
    <h3 class="entry__title"><a href="math/statistical-inference/">통계 추론</a></h3>
    <p class="entry__desc">Efron과 Hastie의 Computer Age Statistical Inference를 21개 장과 에필로그로 정리합니다. 빈도주의·베이즈·피셔 추론의 기초부터 경험적 베이즈, 제임스–스타인 수축, GLM, EM 알고리즘, 부트스트랩과 BCa, 교차 검증, MCMC, FDR, 라쏘, 랜덤 포레스트와 부스팅, 딥러닝, SVM, 모형 선택 후 추론까지 수식과 그림으로 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-12-07">2026년 12월 7일</time>
      <span class="entry__cat">LLM 구조</span>
    </div>
    <h3 class="entry__title"><a href="llm-models/photon/">LLM Model: PHOTON 아키텍처 리뷰</a></h3>
    <p class="entry__desc">수평적 토큰 단위 스캐닝을 수직적 다중 해상도 문맥 스캐닝으로 대체한 계층형 자기회귀 모델 PHOTON을 정리합니다. 상향식 청크 인코더, 청크 병렬 로컬 디코더, 최상위 잠재 스트림만 갱신하는 재귀 생성(RecGen)의 구조와 TPM 효율 분석을 다룹니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-11-24">2026년 11월 24일</time>
      <span class="entry__cat">LLM 구조</span>
    </div>
    <h3 class="entry__title"><a href="llm-models/nvidia-mamba/">LLM Model: NVIDIA Mamba (Nemotron) 계열 정리</a></h3>
    <p class="entry__desc">NVIDIA의 2024년 Mamba-2-Hybrid 실증 연구에서 Nemotron-H, Nemotron Nano 2, 최신 Nemotron 3(Nano·Super·Ultra)까지의 계보를 정리합니다. Mamba-2와 소수 GQA 어텐션의 층 배치 비율, NoPE 설계, LatentMoE, NVFP4, MTP와 1M 문맥 캐시 크기를 AI 섹션의 해당 장과 연결해 다룹니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-11-24">2026년 11월 24일</time>
      <span class="entry__cat">LLM 구조</span>
    </div>
    <h3 class="entry__title"><a href="llm-models/glm-5-4/">LLM Model: GLM-5.4 아키텍처 리뷰</a></h3>
    <p class="entry__desc">Z.ai의 첫 상용 Loop Transformer GLM-5.4를 정리합니다. 78층 중 28개 중간층을 두 번 반복 실행하는 Middle-Cycle 배치, Gated Progressive Updates, 128토큰 창 Hybrid KV Cache와 Sparse Attention Index Reuse를 LLM 핵심 기법 8장과 연결해 다룹니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-11-24">2026년 11월 24일</time>
      <span class="entry__cat">컴퓨터 과학</span>
    </div>
    <h3 class="entry__title"><a href="cs/quantum-computing/">양자 컴퓨팅</a></h3>
    <p class="entry__desc">Kaye, Laflamme, Mosca의 An Introduction to Quantum Computing을 10개 장으로 정리합니다. 가역 계산과 디랙 표기, 보편 게이트, 초고밀도 코딩과 텔레포테이션, QFT·위상 추정·쇼어·그로버 알고리즘, 복잡도 하한과 양자 오류 정정을 다룹니다. N=15 인수분해와 9-큐비트 오류 정정처럼 작은 계의 계산을 끝까지 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-29">2026년 10월 29일</time>
      <span class="entry__cat">물리</span>
    </div>
    <h3 class="entry__title"><a href="physics/quantum-mechanics/">양자역학</a></h3>
    <p class="entry__desc">Griffiths의 Introduction to Quantum Mechanics 1판을 11개 장과 맺음말로 정리합니다. 파동 함수와 슈뢰딩거 방정식, 형식 체계, 수소 원자와 스핀, 동일 입자, 섭동·변분·WKB 근사, 산란, 벨 정리를 다룹니다. 1 nm 우물 속 전자의 에너지나 알파 붕괴 반감기처럼 숫자를 끝까지 넣은 예시로 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-21">2026년 10월 21일</time>
      <span class="entry__cat">컴퓨터 과학</span>
    </div>
    <h3 class="entry__title"><a href="cs/algorithms/">알고리즘</a></h3>
    <p class="entry__desc">CLRS의 Introduction to Algorithms 4판을 35개 장으로 정리합니다. 정렬과 자료 구조, 동적 계획법과 탐욕 알고리즘, 그래프와 최대 흐름, FFT와 정수론, NP-완전성과 근사 알고리즘을 작은 입력의 실행 과정 그림으로 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-20">2026년 10월 20일</time>
      <span class="entry__cat">LLM 구조</span>
    </div>
    <h3 class="entry__title"><a href="llm-models/">LLM Model: Gemma, DeepSeek, Qwen, GLM, Kimi</a></h3>
    <p class="entry__desc">다섯 오픈 모델 계열의 세대별 크기, 문맥, 학습 방법, 아키텍처를 정리합니다. 각 구성 요소는 AI 섹션의 해당 장으로 연결합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-20">2026년 10월 20일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/attention/">어텐션 메커니즘</a></h3>
    <p class="entry__desc">스케일드 내적, 멀티헤드, MQA·GQA, 슬라이딩 창, MLA, 희소 어텐션(DSA·IndexShare), 선형 어텐션(Gated DeltaNet, KDA), 어텐션 싱크와 게이트를 9개 장에서 작동 원리, 손계산 예시, 그림으로 설명합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-20">2026년 10월 20일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/llm-techniques/">LLM 핵심 기법</a></h3>
    <p class="entry__desc">RoPE, 긴 문맥 확장(YaRN 등), 정규화와 로짓 안정화(QK-Norm 등), 옵티마이저(Adam, AdamW, Muon), 전문가 혼합(MoE), 멀티 토큰 예측(MTP), Prefill과 Decode, 루프 아키텍처, 양자화를 9개 장으로 정리합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-20">2026년 10월 20일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/rl/">강화 학습</a></h3>
    <p class="entry__desc">Sutton과 Barto의 Reinforcement Learning: An Introduction 2판을 13개 장으로 정리합니다. 밴딧과 MDP, 동적 계획법, 몬테카를로, 시간차 학습, 함수 근사, 정책 그래디언트를 원문 예제의 재현 실험으로 따라갑니다. 책 밖의 LLM 후속 학습 방법인 RLHF, DPO, GRPO, GSPO도 두 장으로 덧붙입니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">수학</span>
    </div>
    <h3 class="entry__title"><a href="math/convex-optimization/">볼록 최적화</a></h3>
    <p class="entry__desc">Boyd와 Vandenberghe의 Convex Optimization을 11개 장으로 정리합니다. 볼록 집합과 함수, 쌍대성과 KKT 조건, 근사와 추정 응용, 뉴턴법과 내부점법을 수식으로 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">수학</span>
    </div>
    <h3 class="entry__title"><a href="math/linear-algebra/">선형대수</a></h3>
    <p class="entry__desc">Strang의 Linear Algebra and Its Applications 4판을 8개 장으로 정리합니다. 소거법과 LU 분해, 네 가지 기본 부분 공간, 최소제곱, 고유값과 SVD, 조건수, 선형 계획의 쌍대성을 책의 예시로 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">트렌드</span>
    </div>
    <h3 class="entry__title"><a href="trends/2026/10/18/jev-overview/">Jev 시리즈: 글을 쓰지 않는 의사결정 AI</a></h3>
    <p class="entry__desc">TypeSafe AI의 판단 전용 모델 Jev를 다섯 편으로 정리합니다. Choice, Noul, Score의 응답 구조, 보정과 임계값 설계, 하이브리드와 에이전트 패턴, 한계와 호환 모델까지 다룹니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/09-optimization/">최적화 알고리즘</a></h3>
    <p class="entry__desc">경사 하강법에서 Adam까지 각 옵티마이저가 기울기의 잡음과 좌표별 곡률 차이를 어떻게 다루는지 수식과 수치 예시로 따라가고, 학습률 스케줄과 워밍업까지 정리합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/08-attention-transformer/">어텐션과 트랜스포머</a></h3>
    <p class="entry__desc">쿼리·키·값으로 정의한 어텐션에서 출발해 스케일드 내적, 멀티헤드, 위치 인코딩을 거쳐 트랜스포머, ViT, 대규모 사전학습과 스케일링 법칙까지 정리합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/07-modern-rnn/">현대 순환 신경망</a></h3>
    <p class="entry__desc">LSTM과 GRU의 게이트가 셀 경로로 기울기를 보존하는 원리를 확인하고, 인코더-디코더 번역 모델의 교사 강요, 마스킹된 손실, BLEU, 빔 탐색을 작은 예시로 계산합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/06-rnn/">순환 신경망</a></h3>
    <p class="entry__desc">n-gram 언어 모델과 퍼플렉서티에서 출발해 은닉 상태를 쓰는 RNN을 세우고, 시간에 따른 역전파에서 행렬 거듭제곱이 그래디언트 소실과 폭주를 만드는 과정을 수치로 확인합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/05-modern-cnn/">현대 합성곱 신경망</a></h3>
    <p class="entry__desc">AlexNet부터 VGG, NiN, GoogLeNet, ResNet, DenseNet, RegNet까지 합성곱 신경망을 깊고 효율적으로 쌓는 방법의 발전을 수식과 수치 예시로 설명합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/04-cnn/">합성곱 신경망</a></h3>
    <p class="entry__desc">이동 불변성과 지역성이라는 두 가정에서 합성곱층을 유도하고, 패딩·스트라이드·채널·풀링의 출력 크기를 계산하며 LeNet의 층별 텐서 모양을 따라갑니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/03-mlp/">다층 퍼셉트론</a></h3>
    <p class="entry__desc">층을 쌓아도 선형이면 선형인 이유부터 활성화 함수, 역전파, 기울기 소실과 Xavier 초기화, 조기 종료와 드롭아웃까지 정리합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/02-linear-classification/">선형 분류와 소프트맥스 회귀</a></h3>
    <p class="entry__desc">소프트맥스와 교차 엔트로피로 선형 분류기를 만들고, 그래디언트 "예측 확률 - 정답", 로그-합-지수 안정화, 분포 이동 보정까지 수치 예시로 확인합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-10-18">2026년 10월 18일</time>
      <span class="entry__cat">AI</span>
    </div>
    <h3 class="entry__title"><a href="ai/d2l/01-linear-regression/">선형 회귀</a></h3>
    <p class="entry__desc">선형 회귀를 정규 방정식과 미니배치 SGD로 풀고, 최대 우도와의 관계, 과적합, 교차 검증, 가중치 감쇠를 수치 예시로 설명합니다.</p>
  </li>

  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-09-23">2026년 9월 23일</time>
      <span class="entry__cat">수학</span>
    </div>
    <h3 class="entry__title"><a href="math/probability/">확률론</a></h3>
    <p class="entry__desc">쿨백-라이블러 발산을 교차 엔트로피와 엔트로피로 분해해서, 언어 모델의 손실 함수가 왜 교차 엔트로피인지를 유도합니다.</p>
  </li>


  <li class="entry">
    <div class="entry__meta">
      <time datetime="2026-09-23">2026년 9월 23일</time>
      <span class="entry__cat">트렌드</span>
    </div>
    <h3 class="entry__title"><a href="trends/2026/09/23/site-launch/">기록을 남기는 공간을 열었습니다</a></h3>
    <p class="entry__desc">세 섹션을 나눈 기준과, 글을 쓸 때 지키려는 규칙을 정리한 첫 기록입니다.</p>
  </li>

</ul>
