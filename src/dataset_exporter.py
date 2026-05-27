import json
from pathlib import Path
from datetime import datetime
from .memory_store import MemoryStore


def export_training_dataset(
    db_path: str,
    export_dir: str,
    min_score: float = 0.7,
    include_patterns: bool = True,
    include_policy: bool = True,
) -> str:
    store = MemoryStore(db_path)
    run_rows = store.dataset_candidates(min_score=min_score, limit=10000)
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"agent_wiki_rl_train_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.jsonl"

    with out_path.open("w", encoding="utf-8") as f:
        for r in run_rows:
            obj = {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an AGI-style agent that uses memory, skill patterns, and RL policy.",
                    },
                    {
                        "role": "user",
                        "content": f"목표를 해결하라. state_key={r['state_key']} policy_action={r['policy_action']} 목표: {r['goal']}",
                    },
                    {
                        "role": "assistant",
                        "content": f"결과:\n{r['result']}\n\n교훈:\n{r['lessons']}\n\nreward={r['reward']}",
                    },
                ],
                "metadata": {
                    "type": "agent_run",
                    "source_run_id": r["id"],
                    "success_score": r["success_score"],
                    "reward": r["reward"],
                    "wiki_path": r["wiki_path"],
                    "life_path": r["life_path"],
                },
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

        if include_patterns:
            patterns = store.pattern_dataset_candidates(min_score=0.25, limit=10000)
            for p in patterns:
                steps = "\n".join([f"{i+1}. {s}" for i, s in enumerate(p.get("steps", []))])
                obj = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a pattern-based AGI agent. Reuse verified procedures for recurring problems.",
                        },
                        {
                            "role": "user",
                            "content": f"이 문제 유형에 사용할 Skill Pattern을 제시하라.\n문제 서명: {p['problem_signature']}\n작업 유형: {p['task_type']}",
                        },
                        {
                            "role": "assistant",
                            "content": f"Pattern: {p['pattern_name']}\n\n절차:\n{steps}\n\n성공 기준:\n{p['success_criteria']}\n\n실패 모드:\n{p['failure_modes']}\n\n교훈:\n{p['lessons']}",
                        },
                    ],
                    "metadata": {
                        "type": "skill_pattern",
                        "pattern_id": p["id"],
                        "reinforcement_score": p["reinforcement_score"],
                        "success_count": p["success_count"],
                        "failure_count": p["failure_count"],
                        "reuse_count": p["reuse_count"],
                    },
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

        if include_policy:
            policies = store.policy_dataset_candidates(limit=10000)
            for p in policies:
                obj = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are an RL policy-aware AGI orchestrator.",
                        },
                        {
                            "role": "user",
                            "content": f"state_key={p['state_key']}에서 어떤 action을 우선 선택해야 하는가?",
                        },
                        {
                            "role": "assistant",
                            "content": f"agent_role={p['agent_role']} state_key={p['state_key']}에서는 action_key={p['action_key']}를 우선 검토한다. q_value={p['q_value']}, visits={p['visits']}, last_reward={p['last_reward']}.",
                        },
                    ],
                    "metadata": {
                        "type": "policy_q",
                        "agent_role": p["agent_role"],
                        "state_key": p["state_key"],
                        "action_key": p["action_key"],
                        "pattern_id": p["pattern_id"],
                        "q_value": p["q_value"],
                        "visits": p["visits"],
                    },
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    return str(out_path)
