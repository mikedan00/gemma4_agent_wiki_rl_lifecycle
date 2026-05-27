from pathlib import Path
from datetime import datetime
import re
from typing import List, Dict, Optional


class AgentLifeStore:
    def __init__(self, life_dir: str):
        self.life_dir = Path(life_dir)
        self.life_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def slugify(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w가-힣\-]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        return text[:100] or "agent_life"

    def life_path_for_agent(self, agent_id: str) -> Path:
        return self.life_dir / f"{self.slugify(agent_id)}_life.md"

    def append_life_event(
        self,
        agent_id: str,
        role: str,
        run_id: int,
        goal: str,
        state_key: str,
        policy_action: str,
        selected_pattern_id,
        extracted_pattern_id,
        reward: float,
        success_score: float,
        problem: str,
        plan: str,
        process: str,
        result: str,
        lessons: str,
        status: str = "terminated",
    ) -> str:
        path = self.life_path_for_agent(agent_id)
        if not path.exists():
            header = f"""# Agent Life: {agent_id}

## Birth
- agent_id: {agent_id}
- role: {role}
- born_at: {datetime.utcnow().isoformat()}

---

"""
            path.write_text(header, encoding="utf-8")

        event = f"""
## Run {run_id} — {datetime.utcnow().isoformat()}

### 1. Life State
- status: {status}
- role: {role}
- goal: {goal}
- state_key: {state_key}
- policy_action: {policy_action}
- selected_pattern_id: {selected_pattern_id}
- extracted_pattern_id: {extracted_pattern_id}
- reward: {reward}
- success_score: {success_score}

### 2. 문제 제기

{problem}

### 3. 선택한 정책 / 패턴

- policy_action: {policy_action}
- selected_pattern_id: {selected_pattern_id}

### 4. 수행 계획

{plan}

### 5. 수행 프로세스

{process}

### 6. 결과

{result}

### 7. 얻은 패턴 / 교훈

{lessons}

### 8. Termination

이 Run은 종료되었고, 경험은 Agent Life Wiki와 Shared Wiki/Pattern/Policy에 반영되었다.

---

"""
        with path.open("a", encoding="utf-8") as f:
            f.write(event)

        return str(path)

    def list_lives(self) -> List[Dict[str, str]]:
        lives = []
        for p in sorted(self.life_dir.glob("*_life.md"), reverse=True):
            title = p.stem
            try:
                first = p.read_text(encoding="utf-8").splitlines()[0]
                if first.startswith("# "):
                    title = first[2:].strip()
            except Exception:
                pass
            lives.append({"title": title, "path": str(p)})
        return lives

    def read_life(self, path: str) -> str:
        p = Path(path)
        if not p.exists():
            return "Agent life file not found."
        return p.read_text(encoding="utf-8")
