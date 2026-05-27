# orchestrator.py 통합 가이드

기존 `src/orchestrator.py`에 아래 변경을 추가하세요.

## 1. import 추가

```python
from .case_matcher import CaseMatcher, format_case_match_for_prompt
from .reward_model import RewardModel
```

## 2. run_task 내부에서 task_type/state_key 계산 후 Case Matching 실행

```python
case_matcher = CaseMatcher(self.memory)
case_match = case_matcher.match(goal=goal, role=role, task_type=task_type)
case_match_context = format_case_match_for_prompt(case_match)
```

## 3. RL Policy 선택 전에 exact case 우선 적용

기존:

```python
policy_action, selected_pattern_id, selected_pattern_name, selection_mode = self.policy.select_action(...)
```

교체:

```python
if case_match.match_type == "exact" and case_match.best_pattern_id:
    policy_action = f"pattern:{case_match.best_pattern_id}"
    selected_pattern_id = case_match.best_pattern_id
    selected_pattern_name = case_match.best_pattern_name
    selection_mode = "case_exact_reuse"
else:
    policy_action, selected_pattern_id, selected_pattern_name, selection_mode = self.policy.select_action(
        role=role,
        state_key=state_key,
        patterns=patterns,
        use_rl=use_rl,
    )
```

## 4. LLM 프롬프트에 Case Matching 결과 추가

기존 user_prompt에 아래를 추가하세요.

```python
Case Matching:
{case_match_context}
```

지시문에는 다음을 추가합니다.

```text
- case_match_type이 exact이면 기존 에이전트 행동 패턴을 그대로 실행한다.
- case_match_type이 similar이면 partial_steps만 가져와 현재 문제에 맞게 재조합한다.
- case_match_type이 new이면 새 절차를 생성하고 최초 Pattern으로 학습시킨다.
```

## 5. reward 계산 교체

기존:

```python
reward = self.policy.compute_reward(...)
```

교체:

```python
reward = RewardModel.compute(
    success_score=success_score,
    wiki_created=auto_wiki,
    life_created=auto_life,
    pattern_extracted=auto_extract_pattern,
    selected_pattern_id=selected_pattern_id,
    case_match_type=case_match.match_type,
    execution_mode=case_match.execution_mode,
)
```

## 6. reward_events details_json에 case 정보 저장

```python
details={
    "new_q": new_q,
    "selection_mode": selection_mode,
    "case_match_type": case_match.match_type,
    "case_match_score": case_match.match_score,
    "case_source": case_match.source,
    "execution_mode": case_match.execution_mode,
    "extracted_pattern_id": extracted_pattern_id,
    "wiki_created": bool(wiki_path),
    "life_created": bool(life_path),
}
```

## 7. AgentRunResult 선택 확장

`src/schemas.py`의 `AgentRunResult`에 아래 필드를 추가할 수 있습니다.

```python
case_match_type: Optional[str] = None
case_match_score: float = 0.0
execution_mode: Optional[str] = None
case_source: Optional[str] = None
```
