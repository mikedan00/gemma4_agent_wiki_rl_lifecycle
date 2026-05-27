# 전체 동작 흐름

## 사용자가 문제 요청

```text
Streamlit Cloud에서 HF_TOKEN 입력창이 안 보이는 문제를 해결해줘
```

## 1단계: Case Matching

Agent는 먼저 DB에서 찾습니다.

조회 대상:

```text
skill_patterns.problem_signature
skill_patterns.pattern_name
skill_patterns.lessons
agent_runs.goal
agent_runs.result
agent_runs.lessons
```

점수 계산:

```text
문장 유사도
+ pattern reinforcement_score
+ success_count / failure_count 신뢰도
+ task_type 일치 보너스
```

## 2단계: exact / similar / new 판정

### exact

```text
match_score >= 0.82
```

기존 Pattern을 그대로 실행합니다.

```text
policy_action = pattern:{id}
execution_mode = exact_reuse
```

학습 반영:

```text
reuse_count += 1
success_count += 1 또는 failure_count += 1
Q(state, pattern:id) 업데이트
reward_events에 exact_reuse 기록
```

### similar

```text
0.42 <= match_score < 0.82
```

기존 Pattern의 일부 step만 가져옵니다.

```text
partial_steps = 유사도가 높은 step subset
execution_mode = partial_pattern_reuse
```

학습 반영:

```text
기존 pattern 일부 사용
새 결과와 결합해 merged pattern 생성
Q(state, action) 업데이트
reward_events에 partial_pattern_reuse 기록
```

### new

```text
match_score < 0.42
```

처음부터 계획합니다.

```text
execution_mode = new_case_bootstrap
```

학습 반영:

```text
새 Pattern 생성
Agent Life Wiki 기록
Shared Wiki 기록
Q(state, template:plan_execute_reflect) 업데이트
```
