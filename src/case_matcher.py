from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import re


@dataclass
class CaseMatch:
    match_type: str  # exact | similar | new
    match_score: float
    source: str  # skill_pattern | agent_run | none
    execution_mode: str
    best_pattern_id: Optional[int] = None
    best_pattern_name: Optional[str] = None
    best_run_id: Optional[int] = None
    partial_steps: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


class CaseMatcher:
    """
    입력 목표가 들어오면 기존 skill_patterns / agent_runs를 조회해서
    exact / similar / new 세 가지로 분류한다.
    """

    def __init__(self, memory, exact_threshold: float = 0.82, similar_threshold: float = 0.42):
        self.memory = memory
        self.exact_threshold = exact_threshold
        self.similar_threshold = similar_threshold

    @staticmethod
    def normalize(text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"[^0-9a-zA-Z가-힣\\s_:\\-]", " ", text)
        text = re.sub(r"\\s+", " ", text).strip()
        return text

    @staticmethod
    def tokens(text: str) -> set[str]:
        text = CaseMatcher.normalize(text)
        return {t for t in text.split() if len(t) >= 2}

    @classmethod
    def lexical_similarity(cls, a: str, b: str) -> float:
        ta = cls.tokens(a)
        tb = cls.tokens(b)
        if not ta or not tb:
            return 0.0

        jaccard = len(ta & tb) / len(ta | tb)
        na = cls.normalize(a)
        nb = cls.normalize(b)

        containment = 0.0
        if na and nb:
            if na in nb or nb in na:
                containment = 0.25
            else:
                smaller, larger = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
                containment = len(smaller & larger) / max(len(smaller), 1) * 0.2

        return min(1.0, jaccard * 0.75 + containment)

    @staticmethod
    def weighted_pattern_score(raw_match: float, reinforcement_score: float, success_count: int, failure_count: int) -> float:
        total = success_count + failure_count
        reliability = success_count / total if total else 0.0
        experience_bonus = min(total * 0.02, 0.12)
        return min(1.0, raw_match * 0.58 + reinforcement_score * 0.25 + reliability * 0.12 + experience_bonus)

    def match(self, goal: str, role: str = "", task_type: str = "") -> CaseMatch:
        pattern_candidates = self.memory.find_similar_pattern(goal, limit=10, min_score=0.0)

        best_pattern = None
        best_pattern_score = 0.0
        best_raw = 0.0

        for p in pattern_candidates:
            raw = max(
                self.lexical_similarity(goal, p.get("problem_signature", "")),
                self.lexical_similarity(goal, p.get("pattern_name", "")),
                self.lexical_similarity(goal, p.get("lessons", "")),
            )
            task_bonus = 0.08 if task_type and task_type == p.get("task_type") else 0.0
            score = self.weighted_pattern_score(
                raw_match=min(1.0, raw + task_bonus),
                reinforcement_score=float(p.get("reinforcement_score") or 0.0),
                success_count=int(p.get("success_count") or 0),
                failure_count=int(p.get("failure_count") or 0),
            )
            if score > best_pattern_score:
                best_pattern = p
                best_pattern_score = score
                best_raw = raw

        run_candidates = self.memory.search_runs(goal, limit=10)
        best_run = None
        best_run_score = 0.0

        for r in run_candidates:
            raw = max(
                self.lexical_similarity(goal, r.get("goal", "")),
                self.lexical_similarity(goal, r.get("result", "")),
                self.lexical_similarity(goal, r.get("lessons", "")),
            )
            run_score = raw * 0.7 + float(r.get("success_score") or 0.0) * 0.3
            if run_score > best_run_score:
                best_run = r
                best_run_score = run_score

        if best_pattern and best_pattern_score >= self.exact_threshold:
            return CaseMatch(
                match_type="exact",
                match_score=round(best_pattern_score, 3),
                source="skill_pattern",
                execution_mode="exact_reuse",
                best_pattern_id=int(best_pattern["id"]),
                best_pattern_name=best_pattern.get("pattern_name"),
                partial_steps=best_pattern.get("steps", []),
                evidence={
                    "raw_similarity": round(best_raw, 3),
                    "pattern": best_pattern,
                    "reason": "high-confidence exact/repeated skill pattern",
                },
            )

        if best_run and best_run_score >= self.exact_threshold:
            return CaseMatch(
                match_type="exact",
                match_score=round(best_run_score, 3),
                source="agent_run",
                execution_mode="exact_run_reuse",
                best_run_id=int(best_run["id"]),
                evidence={
                    "run": best_run,
                    "reason": "high-confidence exact historical run",
                },
            )

        if best_pattern and best_pattern_score >= self.similar_threshold:
            partial_steps = self.select_partial_steps(goal, best_pattern.get("steps", []))
            return CaseMatch(
                match_type="similar",
                match_score=round(best_pattern_score, 3),
                source="skill_pattern",
                execution_mode="partial_pattern_reuse",
                best_pattern_id=int(best_pattern["id"]),
                best_pattern_name=best_pattern.get("pattern_name"),
                partial_steps=partial_steps,
                evidence={
                    "pattern": best_pattern,
                    "reason": "similar pattern found; reuse relevant steps only",
                },
            )

        if best_run and best_run_score >= self.similar_threshold:
            return CaseMatch(
                match_type="similar",
                match_score=round(best_run_score, 3),
                source="agent_run",
                execution_mode="partial_run_reuse",
                best_run_id=int(best_run["id"]),
                evidence={
                    "run": best_run,
                    "reason": "similar historical run found",
                },
            )

        return CaseMatch(
            match_type="new",
            match_score=0.0,
            source="none",
            execution_mode="new_case_bootstrap",
            evidence={"reason": "no sufficiently similar pattern or run found"},
        )

    def select_partial_steps(self, goal: str, steps: List[str], max_steps: int = 6) -> List[str]:
        if not steps:
            return []

        scored = []
        for s in steps:
            score = self.lexical_similarity(goal, s)
            if any(k in s.lower() for k in ["검증", "테스트", "저장", "기록", "배포", "token", "secrets", "api"]):
                score += 0.08
            scored.append((score, s))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [s for score, s in scored if score > 0.02][:max_steps]

        if not selected:
            selected = steps[: min(3, len(steps))]

        return selected


def format_case_match_for_prompt(case_match: CaseMatch) -> str:
    partial = "\\n".join([f"{i+1}. {s}" for i, s in enumerate(case_match.partial_steps)])
    return f"""
[Case Matching Result]
match_type: {case_match.match_type}
match_score: {case_match.match_score}
source: {case_match.source}
execution_mode: {case_match.execution_mode}
best_pattern_id: {case_match.best_pattern_id}
best_pattern_name: {case_match.best_pattern_name}
best_run_id: {case_match.best_run_id}

partial_steps:
{partial if partial else "none"}

instruction:
- exact이면 기존 Pattern/Run 절차를 거의 그대로 실행한다.
- similar이면 partial_steps만 가져오고 현재 문제에 맞게 재조합한다.
- new이면 기존 사례가 없으므로 새 절차를 만들고 최초 Pattern으로 학습시킨다.
""".strip()
