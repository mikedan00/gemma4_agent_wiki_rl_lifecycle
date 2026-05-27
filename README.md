# Gemma4 Agent Wiki RL Lifecycle

`HF_TOKEN + google/gemma-4-26B-A4B-it` 기반의 **Agent Life-Cycle + Self-Wiki + Pattern Learning + Reinforcement Learning** MVP입니다.

이 버전은 기존 “Wiki 검색 재사용”과 “Skill Pattern 강화 점수”를 넘어서, 다음 동작기제를 구현합니다.

```text
Agent 생성
→ Agent 자신의 Life Memory 로드
→ Shared Wiki / Skill Pattern / Policy 검색
→ 정책이 Pattern/Action 선택
→ Agent 수행
→ Agent가 자신의 생애 Wiki 작성
→ 수행 프로세스에서 Pattern 추출
→ Pattern을 Agent Policy에 연결
→ Reward 계산
→ Policy Q-value 업데이트
→ Pattern 강화/약화
→ 학습 데이터셋으로 export 가능
→ Agent 종료
```

## 핵심 개념

### 1. Agent Life Wiki

각 Agent는 자신만의 생애 기록을 Markdown으로 남깁니다.

```text
data/agent_life/
├─ coder-xxxx_life.md
├─ researcher-yyyy_life.md
└─ orchestrator-zzzz_life.md
```

기록 항목:

- 탄생 Birth
- 역할 Role
- 수행 Goal
- 선택한 Policy Action
- 사용한 Pattern
- 수행 결과
- Reward
- 얻은 Pattern
- 시행착오
- 종료 Termination

### 2. Reinforcement Learning Layer

이번 버전의 RL은 간단하고 안정적인 **Contextual Bandit / Q-learning 스타일 정책 업데이트**입니다.

상태:

```text
state_key = role + task_type
```

행동:

```text
action = pattern_id 또는 action_template
```

보상:

```text
reward = success_score
       + wiki 작성 보너스
       + pattern 추출 보너스
       + 재사용 성공 보너스
       - 실패 패널티
```

업데이트:

```text
Q(s,a) ← Q(s,a) + alpha * (reward - Q(s,a))
```

선택:

```text
epsilon-greedy
- 일정 확률로 탐색
- 나머지는 Q값이 높은 Pattern 선택
```

### 3. Pattern 학습

Agent가 수행한 프로세스는 Skill Pattern으로 추출됩니다.

```text
problem_signature
task_type
steps
tools
success_criteria
failure_modes
lessons
```

성공하면:

```text
pattern success_count 증가
reinforcement_score 증가
policy q_value 증가
```

실패하면:

```text
failure_count 증가
reinforcement_score 감소
policy q_value 감소
```

## 실행 방법

```powershell
cd gemma4_agent_wiki_rl_lifecycle

python -m venv venv
.\venv\Scripts\activate

pip install -r requirements.txt

copy .env.example .env
```

`.env`:

```env
LLM_PROVIDER=hf
HF_TOKEN=hf_본인토큰
HF_MODEL_ID=google/gemma-4-26B-A4B-it
```

실행:

```powershell
streamlit run app.py
```

## Streamlit Cloud Secrets

```toml
HF_TOKEN = "hf_본인토큰"
LLM_PROVIDER = "hf"
HF_MODEL_ID = "google/gemma-4-26B-A4B-it"
```

## 로컬 4-bit 옵션

로컬 GGUF 서버를 사용할 경우:

```env
LLM_PROVIDER=local_openai
LOCAL_OPENAI_BASE_URL=http://localhost:8080/v1
LOCAL_OPENAI_MODEL=gemma4-26b-4bit
```

`llama.cpp` 서버 예시:

```bash
llama-server -hf unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M --port 8080
```

26B 4-bit는 메모리 요구량이 큽니다. RTX 4070 Laptop 8GB 환경에서는 HF API 방식이 더 안정적입니다.

## 포함 탭

- Agent Run
- Agent Lives
- RL Policy
- Skill Patterns
- Self-Wiki
- Memory DB
- Dataset
- Guide

## 한계

이 프로젝트는 AGI 자체가 아니라, AGI형 구조를 실험하는 MVP입니다.

- LLM 내부 가중치를 직접 즉시 수정하지 않습니다.
- RLHF/PPO 수준의 대형 강화학습이 아닙니다.
- Streamlit Cloud에서 대형 모델 학습을 수행하지 않습니다.
- 하지만 Agent 단위의 경험, 보상, 정책, 패턴 강화, 생애 기록은 실제로 저장/업데이트됩니다.
