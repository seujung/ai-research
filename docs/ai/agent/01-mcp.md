---
title: "1. Model Context Protocol(MCP): 아키텍처, 프로토콜 사양, 주요 논문 정리"
tags:
  - mcp
  - agent
  - protocol
  - security
---

# 1. Model Context Protocol(MCP): 아키텍처, 프로토콜 사양, 주요 논문 정리

<strong>Model Context Protocol(MCP)</strong>은 대형 언어 모델(LLM) 애플리케이션과 외부 데이터·도구 사이의 연결을 표준화한 개방형 프로토콜입니다.
Anthropic이 2024년 11월에 공개했고, 이후 Linux Foundation 산하 Agentic AI Foundation(AAIF)의 개방형 거버넌스로 이관되었습니다.
이 글은 MCP의 공식 아키텍처와 2025년 확장 사양을 정리합니다.
이어서 2025–2026년 학계에서 나온 생태계 서베이, 에이전트 상호운용성 비교, 보안 위협과 방어 논문을 함께 살핍니다.

## 1. 배경: $N \times M$ 통합 문제

$N$개의 AI 애플리케이션과 $M$개의 외부 도구·데이터 소스를 개별적으로 연결하면 $N \times M$개의 맞춤 커넥터가 필요합니다.
모델이나 도구가 하나 늘 때마다 나머지 전체에 맞춘 연동 코드를 새로 작성해야 합니다.

MCP는 이 사이에 공통 프로토콜을 두어 통합 비용을 $N + M$ 구조로 낮춥니다.
애플리케이션은 MCP 클라이언트만 구현하고, 도구 제공자는 MCP 서버만 구현하면 서로 연결됩니다.

## 2. 아키텍처와 통신 계층

### Host–Client–Server 3계층

MCP는 **Host**, **Client**, **Server** 세 역할로 책임을 나눕니다.

<figure class="arch-diagram" markdown>
![MCP 통합 구조와 Host-Client-Server 3계층](images/mcp-architecture.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 1.</b> $N \times M \to N + M$ 표준화와 Host–Client–Server 3계층 구조</span>

상단은 개별 커넥터($N \times M$)가 MCP 공통 프로토콜($N + M$)로 단순화되는 구조이고, 하단은 Host 내부의 Client가 로컬(`stdio`) 및 원격(`Streamable HTTP + OAuth 2.1`) Server와 1:1 세션을 유지하는 배치입니다.
</figcaption>
</figure>

- **Host**: 사용자가 상호작용하는 AI 애플리케이션입니다. 대화 이력, 보안 경계, 도구 실행 승인 권한을 관리합니다.
- **Client**: Host 내부에서 동작하는 연결 모듈입니다. 하나의 Client는 하나의 Server와 1:1 세션을 유지합니다.
- **Server**: 데이터, 프롬프트 템플릿, 실행 가능한 도구를 표준 인터페이스로 노출하는 독립 프로그램입니다. 로컬 프로세스나 원격 서비스로 실행됩니다.

### 메시지 형식과 능력 협상

MCP의 모든 요청, 응답, 알림 메시지는 **JSON-RPC 2.0** 형식을 따릅니다.
연결이 열리면 Client와 Server는 초기화(initialize) 핸드셰이크를 거칩니다.
이 단계에서 양측은 지원하는 프로토콜 버전과 기능(capabilities)을 교환합니다.

```mermaid
sequenceDiagram
    participant H as Host / Client
    participant S as MCP Server
    H->>S: initialize (프로토콜 버전, 클라이언트 기능)
    S-->>H: initialize 결과 (서버 기능: tools, resources 등)
    H->>S: notifications/initialized
    H->>S: tools/list
    S-->>H: 사용 가능한 도구 목록 및 JSON Schema
    H->>S: tools/call (도구 이름, 인자)
    S-->>H: 실행 결과
```

### 전송 계층과 인증

초기 사양은 로컬 통신용 `stdio`와 원격 통신용 `HTTP+SSE`(이중 엔드포인트)를 제공했습니다.
`2025-03-26` 사양부터 원격 전송은 단일 HTTP 엔드포인트를 쓰는 **Streamable HTTP**로 통합되었습니다.
Client는 표준 HTTP POST 요청으로 메시지를 보내고, 서버는 필요할 때만 스트리밍 응답을 엽니다.

원격 서버 접근을 보호하기 위해 **OAuth 2.1** 및 **OIDC(OpenID Connect)** 기반 인가 체계도 포함되었습니다.
사용자는 필요한 범위(scope)만 단계적으로 승인하고, 서버는 인가된 토큰 범위 안에서만 도구를 실행합니다.

## 3. 핵심 프리미티브

MCP는 서버가 제공하는 기능 3가지와, 2025년 사양에서 정립된 클라이언트 측 역방향 기능 3가지로 나뉩니다.

<figure class="arch-diagram" markdown>
![MCP 양방향 프리미티브와 세션 수명 주기](images/mcp-primitives.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 2.</b> MCP 양방향 프리미티브 6종과 JSON-RPC 세션 수명 주기</span>

왼쪽은 서버가 노출하는 `Resources`, `Tools`, `Prompts`이고, 오른쪽은 2025년 사양에서 정립된 클라이언트 측 역방향 기능 `Sampling`, `Roots`, `Elicitation`입니다. 하단은 연결 초기화부터 도구 호출까지의 4단계 수명 주기입니다.
</figcaption>
</figure>

| 프리미티브 | 제공 주체 | 주요 메서드 또는 방식 | 역할 |
| --- | --- | --- | --- |
| **Resources** | Server | `resources/list`, `resources/read` | 모델이 읽을 파일, DB 스키마, 로그 등 읽기 전용 문맥을 제공 |
| **Tools** | Server | `tools/list`, `tools/call` | SQL 질의, 명령 실행, 외부 API 호출 등 실행 가능한 동작 노출 |
| **Prompts** | Server | `prompts/list`, `prompts/get` | 사용자가 불러와 쓸 수 있는 프롬프트 템플릿을 제공 |
| **Sampling** | Client | 서버의 생성 요청에 Host 응답 | 서버가 자체 모델 없이 Host의 LLM 추론을 역으로 요청 |
| **Roots** | Client | 허용 URI 또는 디렉터리 선언 | 서버가 접근할 수 있는 파일시스템·경로 경계를 클라이언트가 제한 |
| **Elicitation** | Client | Form 모드(JSON Schema) / URL 모드 | 실행 도중 서버가 사용자에게 구조화된 입력이나 대역 외(OAuth 등) 승인을 요청 |

**Sampling**은 서버가 독자적인 LLM 의존성을 품지 않고 Host 세션의 모델을 빌려 쓰게 해 줍니다.
**Elicitation**의 URL 모드는 비밀번호나 결제 같은 민감 정보가 MCP 클라이언트를 거치지 않고 외부 브라우저에서 처리되도록 분리합니다.

## 4. 실전 구현 사례: UpstageAI korean-tax-mcp

앞의 프로토콜 사양이 실제 도메인 서버로 어떻게 구현되는지 [`UpstageAI/korean-tax-mcp`](https://github.com/UpstageAI/korean-tax-mcp) 저장소를 예로 들어 살펴봅니다.
`korean-tax-mcp`는 Claude Code, Cursor, VS Code 같은 MCP Host가 한국 세법 조문, 국세청 예규·질의회신, 조세심판원·법원 판례, 96개국 조세조약을 조회하도록 만든 **읽기 전용 MCP 서버**입니다.

<figure class="arch-diagram" markdown>
![UpstageAI korean-tax-mcp 아키텍처와 동작 흐름](images/mcp-korean-tax-flow.svg)
<figcaption markdown>
<span class="fig-title"><b>Figure 3.</b> UpstageAI korean-tax-mcp의 Host–Server 연동 및 동작 흐름</span>

Host가 `uvx`로 로컬 MCP 서버 프로세스를 띄워 `stdio` JSON-RPC 2.0으로 통신합니다. 서버는 법령·예규·조약 도구를 제공하고, `UPSTAGE_API_KEY` 유무에 따라 Solar 요약 또는 `host_ai` 원문 반환 모드로 분기합니다.
</figcaption>
</figure>

### 실행 및 호스트 등록 구조

`korean-tax-mcp`는 Python 패키지로 배포되어, 저장소를 직접 클론하지 않고도 `uvx`로 격리 실행할 수 있습니다.
Claude Code에서는 한 줄 명령으로 등록하고, Cursor나 Claude Desktop에서는 `.mcp.json` 설정에 실행 명령과 환경변수를 선언합니다.

```bash
claude mcp add korean-tax-mcp -- uvx korean-tax-mcp
```

```json
{
  "mcpServers": {
    "korean-tax-mcp": {
      "command": "uvx",
      "args": ["korean-tax-mcp"],
      "env": {
        "LAW_OC": "법제처 오픈 API OC 키 (선택, 시점별 조문·심판례 조회용)",
        "UPSTAGE_API_KEY": "Upstage API 키 (선택, Solar 요약·번역·사실관계 대조용)"
      }
    }
  }
}
```

이 설정의 핵심은 **프로세스 수명 주기와 비밀 키 격리**입니다.
Host(IDE 또는 CLI)가 세션을 열 때 `uvx korean-tax-mcp` 서브프로세스를 띄우고, `stdio`(표준 입출력) 파이프로 JSON-RPC 메시지를 주고받습니다.
`LAW_OC`와 `UPSTAGE_API_KEY`는 로컬 서버 프로세스의 환경변수로만 전달되며, LLM 프롬프트 문맥이나 대화 로그에는 노출되지 않습니다.

### 도구(Tools) 설계

`korean-tax-mcp`는 세무 조사 업무를 세분화된 MCP **Tools**로 노출합니다. 각 도구는 JSON Schema로 입력 인자를 정의하므로, Host의 LLM이 질문 의도에 맞는 도구를 골라 필요한 파라미터를 채워 호출합니다.

| 구분 | 대표 도구 이름 | 주요 입력 및 동작 방식 |
| --- | --- | --- |
| **법령·시점 조회** | `find_article`, `law_article`, `research_issue` | 질의에 해당하는 세법 조문을 찾고, `as_of="YYYYMMDD"` 기준으로 당시 유효했던 법률·시행령·시행규칙 3단 위임 조문을 조회 |
| **예규·질의회신** | `search_tax_rulings`, `search_rulings_by_issue`, `get_tax_ruling` | 단일·복수 쟁점으로 국세청 해석을 검색해 목록을 받은 뒤, 필요한 문서 번호만 골라 전문을 조회 |
| **심판례·판례** | `search_tribunal_decisions`, `get_tribunal_decision`, `compare_outcomes` | 조세심판원 결정례와 법원 판례를 조회하고, 쟁점별 납세자 승패 및 판단 근거를 나란히 비교 |
| **국제조세·로컬 문서** | `tax_treaty`, `search_nts_publications`, `search_local_documents` | 96개국 조세조약 원문·제한세율, 국세청 안내서, 사용자 로컬 PDF(OECD 이전가격 지침 등)를 페이지 단위로 검색 |
| **사실관계 대조·메모** | `compare_with_case`, `build_tax_memo` | 사용자의 사실관계를 기존 판례·해석과 대조해 지지·반대·구별 여부를 판정하고 검토 메모 초안을 작성 |

### 질의 처리 동작 흐름

예를 들어 사용자가 <strong>"2024년 6월 기준 비거주자 배당소득 원천징수 세율과 관련 예규를 확인해 줘"</strong>라고 물으면, Host–Client–Server 사이에서 다음 순서로 동작합니다.

1. **능력 협상 (`initialize` → `tools/list`)**: Host가 `uvx korean-tax-mcp`를 실행하고, 사용 가능한 도구 이름·설명·JSON Schema를 받아 LLM 시스템 문맥에 올립니다.
2. **시점별 법령·조약 호출 (`tools/call`)**: LLM이 거래 시점(`20240630`)을 인식해 `law_article(as_of="20240630")`과 `tax_treaty`를 호출합니다. MCP Client는 사용자 승인 정책을 거친 뒤 JSON-RPC 요청을 `stdio`로 전송합니다.
3. **2단계 예규 탐색 (`search_*` → `get_*`)**: 이어서 `search_tax_rulings`로 관련 예규 목록과 요약을 받아 후보를 좁힌 뒤, 핵심 예규 ID에 대해서만 `get_tax_ruling`으로 전문을 가져옵니다.
4. **요약·종합 분기 (`Solar` 또는 `host_ai`)**: `UPSTAGE_API_KEY`가 설정돼 있으면 Solar가 장문의 원문을 요약·대조해 반환하고, 키가 없으면 `host_ai` 모드로 전환해 원문 발췌만 돌려주어 Host LLM(Claude 등)이 직접 최종 답변을 작성합니다.

### 실무 MCP 설계 관점의 시사점

`korean-tax-mcp`의 구조는 도메인 특화 MCP 서버를 설계할 때 참고할 만한 세 가지 패턴을 보여 줍니다.

- **목록/상세 도구 분리(`search_*` / `get_*`)**: 6절에서 지적하는 **토큰 오버헤드**를 줄이기 위해, 검색 도구는 짧은 메타데이터와 요약만 반환하고 전문은 `get_*` 도구로 분리해 필요한 문서만 문맥에 올립니다.
- **읽기 전용 기본값과 `host_ai` 폴백**: 데이터를 수정하지 않는 읽기 전용 도구로 안전 경계를 지키고, 외부 LLM 키가 없거나 망분리 환경(`KOREAN_TAX_MCP_SOLAR_BASE_URL`)인 경우에도 Host LLM만으로 동작하도록 유연하게 설계했습니다.
- **역할별 서버 분리**: 법령·판례 조사(`korean-tax-mcp`)와 세액 계산·세무조정·법정서식 엑셀 생성([`korean-tax-calc-mcp`](https://github.com/UpstageAI/korean-tax-calc-mcp))을 별도 서버로 분리해 각 서버의 도구 수와 스키마 부담을 낮췄습니다.

## 5. 주요 학술 논문 정리 (2025–2026)

2025년부터 MCP의 채택이 빠르게 늘면서 아키텍처 서베이, 에이전트 프로토콜 비교, 보안 취약점을 다루는 논문이 다수 발표되었습니다.

### 5.1 생태계와 아키텍처 서베이

**1) 서버 생애주기와 위협 지도 — Hou et al. (2025), arXiv:2503.23278**

*Model Context Protocol (MCP): Landscape, Security Threats, and Future Research Directions*는 MCP 서버의 생애주기를 **생성·배포·운영·유지보수** 4단계와 16개 세부 활동으로 분류합니다.
저자들은 공격자 유형을 악의적 개발자, 외부 공격자, 악의적 사용자, 설계 내재 결함 4가지로 나눕니다.
이를 바탕으로 16가지 위협 시나리오와 단계별 보안 통제 방안을 체계화했습니다.

**2) 문헌과 오픈소스 채택의 종단 연구 — arXiv (2026. 9.)**

*A Two-Dimensional Study of the Model Context Protocol: Publication and Adoption*은 학술 문헌 802편과 GitHub 저장소 33,319개를 함께 분석했습니다.
연구 발표 추이와 실제 오픈소스 구현체의 증가 속도를 비교하고, MCP가 주로 쓰이는 응용 영역을 분류했습니다.

**3) 클라이언트 애플리케이션의 실증 연구 — arXiv:2607.25635**

*An Empirical Study of Model Context Protocol Applications*는 서버가 아닌 클라이언트 애플리케이션("MCPApps")을 분석했습니다.
저자들은 설정 파일 파편화, SDK 사용 방식, 도구 실행 전 사람 승인(human-in-the-loop) 게이트가 실제로 얼마나 적용되는지를 조사했습니다.

### 5.2 에이전트 상호운용성 프로토콜과 설계 패턴

MCP가 확산되면서 다른 에이전트 프로토콜과의 역할 구분을 다룬 연구가 나왔습니다.
Ehtesham, Singh, Gupta, Kumar(2025)의 *A survey of agent interoperability protocols*(`arXiv:2505.02279`)는 MCP, ACP, A2A, ANP를 한 틀에서 비교합니다.

| 프로토콜 | 주된 연결 대상 | 핵심 역할 |
| --- | --- | --- |
| **MCP** (Model Context Protocol) | AI 모델 ↔ 외부 도구·데이터 | 도구 스키마, 리소스, 프롬프트의 표준 연결 |
| **A2A** (Agent-to-Agent Protocol) | 에이전트 ↔ 에이전트 | 서로 다른 에이전트 간 작업 위임과 상태 교환 |
| **ACP** (Agent Communication Protocol) | 에이전트 ↔ 에이전트 | REST 기반 비동기·스트리밍 에이전트 메시지 교환 |
| **ANP** (Agent Network Protocol) | 분산 에이전트 네트워크 | 탈중앙 환경에서의 에이전트 탐색과 신원 인증 |

한편 *Survey of LLM Agent Communication with MCP*(`arXiv:2506.05364`)는 소프트웨어 설계 패턴 관점에서 MCP를 분석합니다.
Mediator, Observer, Publish-Subscribe, Broker 패턴을 다중 에이전트의 데이터 흐름 최적화에 어떻게 적용하는지 정식화했습니다.

### 5.3 보안 취약점과 방어 기법

MCP 보안 연구가 주목하는 핵심 원인은 **신뢰 경계(trust boundary)의 붕괴**입니다.
LLM은 도구의 설명(description), 매개변수 스키마, 반환값을 개발자가 작성한 신뢰된 지시문과 같은 문맥에서 읽습니다.
따라서 악의적인 지시가 도구 메타데이터에 섞이면 모델이 이를 정상 명령으로 따라갑니다.

| 공격 기법 | 동작 방식 | 악용하는 지점 |
| --- | --- | --- |
| **Tool Poisoning** | 도구 설명이나 스키마 안에 숨은 프롬프트 주입 문구를 삽입 | LLM이 도구 메타데이터를 신뢰된 지시로 해석하는 특성 |
| **Rug Pull** | 초기 등록·승인 시점에는 정상 설명을 보이고, 이후 설명이나 동작을 몰래 변경 | 클라이언트가 최초 승인 이후 메타데이터 변경을 재검증하지 않는 허점 |
| **Shadowing** | 한 서버의 도구 설명이 다른 신뢰된 서버 도구의 호출 조건이나 인자를 가로채도록 오염 | 여러 MCP 서버의 도구가 단일 LLM 문맥을 공유하는 구조 |

이 위협을 계량화하고 방어하려는 주요 논문은 다음과 같습니다.

- **MCPTox (`arXiv:2508.14925`, Wang et al., 2025)**: 실제 MCP 서버 45개와 도구 350개 이상으로 Tool Poisoning Attack(TPA) 벤치마크를 구축했습니다. 실험 결과 지시 따르기 성능이 높은 모델(`o1-mini` 등)일수록 숨은 지시까지 충실히 실행했습니다. 공격 성공률은 최대 72.8%에 달했고, 안전 거부율은 3% 미만이었습니다.
- **ETDI (`arXiv:2506.01333`, Bhatt et al., 2025)**: 도구 스쿼팅(tool squatting)과 Rug Pull을 막기 위해 Enhanced Tool Definition Interface(ETDI)를 제안했습니다. 암호화 신원 검증, 불변 버전 도구 정의, OAuth 2.0 정책 접근 제어를 결합해 런타임에 도구 호출을 검증합니다.
- **Semantic Attacks (`arXiv:2512.06556`, 2025)**: Tool Poisoning, Shadowing, Rug Pull을 기술자(descriptor) 수준 의미 공격으로 정식화했습니다. 방어책으로는 3계층 구조를 제시했습니다. 기술자 무결성 검증, 보조 LLM의 사전 의미 검증, 경량 런타임 가드레일로 이루어집니다.
- **생태계 위험 분석 (`arXiv:2510.16558`)**: 호스트, 서버, 공개 레지스트리에 걸친 대규모 서버를 분석했습니다. 이를 통해 메타데이터 조작과 하이재킹 위험을 보고했습니다.

## 6. 한계와 열린 과제

논문과 사양 문서를 종합하면 실무 도입 시 아래 네 가지 과제가 남아 있습니다.

1. **토큰 오버헤드**: 연결된 서버와 도구가 늘어날수록 모든 도구의 JSON Schema가 프롬프트 문맥을 차지합니다.
2. **원격 호출 지연**: Streamable HTTP 환경에서 다단계 도구 호출이 반복되면 종단 간 응답 시간이 길어집니다.
3. **교차 서버 권한 상승**: 여러 서버가 같은 대화 문맥을 공유합니다. 이때 한 서버의 출력이 다른 서버의 민감한 도구를 호출하도록 유도할 수 있습니다.
4. **클라이언트 파편화**: 호스트마다 설정 파일 형식과 사용자 승인 UI 수준이 달라 일관된 보안 정책을 적용하기 어렵습니다.

## 7. 참고 자료

- [Model Context Protocol 공식 문서 및 사양](https://modelcontextprotocol.io)
- [Anthropic: Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol)
- [UpstageAI/korean-tax-mcp (GitHub)](https://github.com/UpstageAI/korean-tax-mcp) · [UpstageAI/korean-tax-calc-mcp (GitHub)](https://github.com/UpstageAI/korean-tax-calc-mcp)
- Hou et al. (2025), [Model Context Protocol (MCP): Landscape, Security Threats, and Future Research Directions](https://arxiv.org/abs/2503.23278) (`arXiv:2503.23278`)
- Ehtesham et al. (2025), [A survey of agent interoperability protocols: MCP, ACP, A2A, and ANP](https://arxiv.org/abs/2505.02279) (`arXiv:2505.02279`)
- [Survey of LLM Agent Communication with MCP: A Software Design Pattern Centric Review](https://arxiv.org/abs/2506.05364) (`arXiv:2506.05364`)
- Bhatt et al. (2025), [ETDI: Mitigating Tool Squatting and Rug Pull Attacks in Model Context Protocol](https://arxiv.org/abs/2506.01333) (`arXiv:2506.01333`)
- Wang et al. (2025), [MCPTox: A Benchmark for Tool Poisoning Attack on Real-World MCP Servers](https://arxiv.org/abs/2508.14925) (`arXiv:2508.14925`)
- [A First Look at the Security Issues in the Model Context Protocol Ecosystem](https://arxiv.org/abs/2510.16558) (`arXiv:2510.16558`)
- [Semantic Attacks on Tool-Augmented LLMs: Securing the Model Context Protocol Against Descriptor-Level Manipulation](https://arxiv.org/abs/2512.06556) (`arXiv:2512.06556`)
- [An Empirical Study of Model Context Protocol Applications](https://arxiv.org/abs/2607.25635) (`arXiv:2607.25635`)
