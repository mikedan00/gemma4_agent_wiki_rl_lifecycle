# Case Matching Patch for Gemma4 Agent Wiki RL Lifecycle

이 패치는 기존 `gemma4_agent_wiki_rl_lifecycle` 프로젝트에 다음 동작을 추가합니다.

## 목적

사용자가 문제를 요청하면 Agent가 먼저 기존 사례를 탐색합니다.

```text
User Problem
→ Case Matching Layer
→ 1. 동일 사례 Exact Case?
→ 2. 유사 사례 Similar Case?
→ 3. 신규 사례 New Case?
→ 실행 방식 결정
→ Reward / Pattern / Policy 학습
```

## 세 가지 처리 모드

### 1. 동일 사례

조건:

```text
case_match_type = exact
match_score >= exact_threshold
```

동작:

```text
과거 동일 문제에서 성공한 Skill Pattern을 그대로 가져와 실행
→ selected_pattern_id 사용
→ reuse_count 증가
→ 성공하면 Q-value / pattern 강화
→ 동일 사례 재사용 성공으로 학습
```

### 2. 유사 사례

조건:

```text
case_match_type = similar
similar_threshold <= match_score < exact_threshold
```

동작:

```text
유사 사례의 전체 절차를 그대로 쓰지 않음
→ 유사한 부분의 steps만 선택
→ 현재 문제에 맞게 재조합
→ 실행 후 새 결과를 포함해 Pattern 업데이트
→ partial_reuse로 학습
```

### 3. 신규 사례

조건:

```text
case_match_type = new
match_score < similar_threshold
```

동작:

```text
기존 사례 없음
→ Agent가 처음부터 계획/수행
→ 수행 프로세스를 최초 Pattern으로 저장
→ new_case_bootstrap으로 학습
```

## 적용 방법

기존 프로젝트 폴더에 이 패치의 `src/case_matcher.py`, `src/reward_model.py`를 복사하고,
`ORCHESTRATOR_INTEGRATION_GUIDE.md`에 따라 `src/orchestrator.py`를 수정합니다.
