from pathlib import Path
from datetime import datetime
import re
from typing import List, Dict


class WikiStore:
    def __init__(self, wiki_dir: str):
        self.wiki_dir = Path(wiki_dir)
        self.wiki_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def slugify(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w가-힣]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        return text[:80] or "agent_run"

    def write_page(
        self,
        title: str,
        problem: str,
        plan: str,
        process: str,
        result: str,
        reflection: str,
        lessons: str,
        tags: List[str],
        agent_id: str,
        role: str,
        run_id: int,
        success_score: float,
        reward: float,
        state_key: str,
        policy_action: str,
        selected_pattern_id=None,
        extracted_pattern_id=None,
    ) -> str:
        slug = self.slugify(title)
        filename = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{slug}.md"
        path = self.wiki_dir / filename

        md = f"""# {title}

## Metadata
- run_id: {run_id}
- agent_id: {agent_id}
- role: {role}
- created_at: {datetime.utcnow().isoformat()}
- state_key: {state_key}
- policy_action: {policy_action}
- success_score: {success_score}
- reward: {reward}
- selected_pattern_id: {selected_pattern_id}
- extracted_pattern_id: {extracted_pattern_id}
- tags: {", ".join(tags)}

## 1. 문제 제기

{problem}

## 2. 문제 해결 계획 / Plan

{plan}

## 3. 수행한 프로세스

{process}

## 4. 결과

{result}

## 5. 시행착오 분석 / 얻은 교훈

{reflection}

### 재사용 가능한 교훈

{lessons}

## 6. Reinforcement Learning 기록

- state_key: {state_key}
- action_key: {policy_action}
- reward: {reward}
- selected_pattern_id: {selected_pattern_id}
- extracted_pattern_id: {extracted_pattern_id}
- pattern_candidate: {"yes" if success_score >= 0.55 else "review_needed"}
- training_candidate: {"yes" if success_score >= 0.7 else "review_needed"}

## 7. 다음 Agent가 참고할 포인트

- 동일 state_key에서는 RL Policy의 q_value가 높은 action/pattern을 우선 검토한다.
- 성공한 selected_pattern_id는 재사용 우선순위를 높인다.
- extracted_pattern_id는 이 Run에서 새롭게 학습한 절차이다.
"""
        path.write_text(md, encoding="utf-8")
        return str(path)

    def list_pages(self) -> List[Dict[str, str]]:
        pages = []
        for p in sorted(self.wiki_dir.glob("*.md"), reverse=True):
            title = p.stem
            try:
                first = p.read_text(encoding="utf-8").splitlines()[0]
                if first.startswith("# "):
                    title = first[2:].strip()
            except Exception:
                pass
            pages.append({"title": title, "path": str(p)})
        return pages

    def read_page_by_path(self, path: str) -> str:
        p = Path(path)
        if not p.exists():
            return "Wiki file not found."
        return p.read_text(encoding="utf-8")

    def search_pages(self, query: str, limit: int = 5) -> List[Dict[str, str]]:
        terms = [t for t in query.split() if len(t) >= 2][:8]
        scored = []
        for p in self.wiki_dir.glob("*.md"):
            try:
                text = p.read_text(encoding="utf-8")
            except Exception:
                continue
            score = sum(text.lower().count(t.lower()) for t in terms)
            if score > 0:
                title = p.stem
                first = text.splitlines()[0] if text.splitlines() else ""
                if first.startswith("# "):
                    title = first[2:].strip()
                scored.append((score, {"title": title, "path": str(p), "preview": text[:700]}))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:limit]]
