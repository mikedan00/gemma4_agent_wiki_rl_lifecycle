import random
from typing import List, Dict, Any, Optional, Tuple


class RLPolicy:
    """
    Simple contextual bandit / Q-learning policy.
    This is intentionally lightweight so it works in Streamlit and local VS Code.
    """

    DEFAULT_ACTIONS = [
        "direct_reasoning",
        "memory_first",
        "pattern_first",
        "critic_first",
        "plan_execute_reflect",
    ]

    def __init__(self, memory, alpha: float = 0.35, epsilon: float = 0.18):
        self.memory = memory
        self.alpha = alpha
        self.epsilon = epsilon

    @staticmethod
    def infer_task_type(goal: str, role: str, hint: Optional[str] = None) -> str:
        if hint:
            return hint
        low = goal.lower()
        if "streamlit" in low:
            return "streamlit_app"
        if "hf_token" in low or "hugging" in low or "허깅" in goal:
            return "huggingface_integration"
        if "코드" in goal or "구현" in goal or "app" in low or "vs code" in low:
            return "coding_implementation"
        if "분석" in goal:
            return "analysis"
        if "위키" in goal or "wiki" in low:
            return "wiki_memory"
        if "강화" in goal or "rl" in low:
            return "reinforcement_learning"
        return role

    @staticmethod
    def state_key(role: str, task_type: str) -> str:
        return f"{role}:{task_type}"

    @staticmethod
    def action_key_for_pattern(pattern_id: Optional[int]) -> str:
        if pattern_id is None:
            return "template:plan_execute_reflect"
        return f"pattern:{pattern_id}"

    def ensure_actions(self, role: str, state_key: str, patterns: List[Dict[str, Any]]):
        for a in self.DEFAULT_ACTIONS:
            self.memory.upsert_policy_action(role, state_key, f"template:{a}", pattern_id=None)
        for p in patterns:
            self.memory.upsert_policy_action(
                role,
                state_key,
                self.action_key_for_pattern(int(p["id"])),
                pattern_id=int(p["id"]),
            )

    def select_action(self, role: str, state_key: str, patterns: List[Dict[str, Any]], use_rl: bool = True) -> Tuple[str, Optional[int], Optional[str], str]:
        self.ensure_actions(role, state_key, patterns)

        if not use_rl:
            if patterns:
                p = patterns[0]
                return self.action_key_for_pattern(int(p["id"])), int(p["id"]), p.get("pattern_name"), "no_rl_pattern_best"
            return "template:plan_execute_reflect", None, None, "no_rl_template"

        rows = self.memory.get_policy_rows(role, state_key)
        action_to_pattern = {self.action_key_for_pattern(int(p["id"])): p for p in patterns}

        # epsilon-greedy exploration
        if random.random() < self.epsilon:
            candidates = rows if rows else []
            if candidates:
                chosen = random.choice(candidates)
                action_key = chosen["action_key"]
            else:
                action_key = random.choice([f"template:{a}" for a in self.DEFAULT_ACTIONS])
            pattern = action_to_pattern.get(action_key)
            return action_key, (int(pattern["id"]) if pattern else None), (pattern.get("pattern_name") if pattern else None), "explore"

        # exploitation: q-value first, but pattern must be available for pattern actions.
        valid_rows = []
        available_pattern_actions = set(action_to_pattern.keys())
        for r in rows:
            ak = r["action_key"]
            if ak.startswith("pattern:") and ak not in available_pattern_actions:
                continue
            valid_rows.append(r)

        if valid_rows:
            chosen = sorted(valid_rows, key=lambda x: (float(x["q_value"]), int(x["visits"])), reverse=True)[0]
            action_key = chosen["action_key"]
            pattern = action_to_pattern.get(action_key)
            return action_key, (int(pattern["id"]) if pattern else None), (pattern.get("pattern_name") if pattern else None), "exploit"

        if patterns:
            p = patterns[0]
            return self.action_key_for_pattern(int(p["id"])), int(p["id"]), p.get("pattern_name"), "fallback_pattern"
        return "template:plan_execute_reflect", None, None, "fallback_template"

    @staticmethod
    def compute_reward(
        success_score: float,
        wiki_created: bool,
        life_created: bool,
        pattern_extracted: bool,
        selected_pattern_id: Optional[int],
    ) -> float:
        reward = float(success_score)
        if wiki_created:
            reward += 0.05
        if life_created:
            reward += 0.07
        if pattern_extracted:
            reward += 0.08
        if selected_pattern_id is not None and success_score >= 0.65:
            reward += 0.1
        if success_score < 0.45:
            reward -= 0.2
        return max(-1.0, min(reward, 1.2))

    def update(self, role: str, state_key: str, action_key: str, reward: float, pattern_id: Optional[int]):
        return self.memory.update_policy_q(
            role=role,
            state_key=state_key,
            action_key=action_key,
            reward=reward,
            alpha=self.alpha,
            pattern_id=pattern_id,
        )
