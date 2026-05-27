import re
from typing import Dict, Any, List


class PatternExtractor:
    @staticmethod
    def _clean_step(s: str) -> str:
        s = re.sub(r"^[\-\*\d\.\)\s]+", "", s).strip()
        return s[:320]

    @classmethod
    def extract_steps(cls, text: str) -> List[str]:
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        steps = []
        for line in lines:
            if re.match(r"^(\d+[\.\)]|\-|\*)\s+", line):
                cleaned = cls._clean_step(line)
                if len(cleaned) >= 8:
                    steps.append(cleaned)
        if not steps:
            chunks = re.split(r"(?<=[다요함음])[\.\n]\s*", text)
            steps = [cls._clean_step(c) for c in chunks if len(c.strip()) >= 20][:10]
        return steps[:12]

    @classmethod
    def extract_pattern(
        cls,
        goal: str,
        problem: str,
        plan: str,
        process: str,
        result: str,
        reflection: str,
        lessons: str,
        role: str,
        task_type: str,
        success_score: float,
    ) -> Dict[str, Any]:
        combined = "\n".join([plan, process, reflection, lessons])
        steps = cls.extract_steps(combined)
        if not steps:
            steps = [
                "문제를 정의하고 성공 기준을 명확히 한다.",
                "관련 Memory/Wiki/Pattern/Policy를 조회한다.",
                "정책이 선택한 절차를 기준으로 계획을 작성한다.",
                "실행 결과를 검증하고 보상을 계산한다.",
                "교훈과 패턴을 저장한다.",
            ]

        signature = problem.strip().splitlines()[0] if problem.strip() else goal
        signature = signature[:300]
        pattern_name = f"{task_type}: {goal[:60]}"

        return {
            "pattern_name": pattern_name,
            "problem_signature": signature,
            "task_type": task_type,
            "steps": steps,
            "tools": cls.extract_tools(combined),
            "success_criteria": cls.extract_success_criteria(problem, result, success_score),
            "failure_modes": cls.extract_failure_modes(reflection),
            "lessons": lessons[:2500],
            "tags": [role, task_type, "skill_pattern", "agent_lifecycle", "rl_policy"],
        }

    @staticmethod
    def extract_tools(text: str) -> List[str]:
        candidates = [
            "streamlit", "sqlite", "huggingface", "hf_token", "gemma4",
            "python", "vscode", "git", "github", "llama.cpp",
            "openai-compatible", "lora", "qlora", "rl", "q-learning",
            "policy", "wiki", "memory"
        ]
        found = []
        low = text.lower()
        for c in candidates:
            if c in low:
                found.append(c)
        return found[:12]

    @staticmethod
    def extract_success_criteria(problem: str, result: str, score: float) -> str:
        return (
            f"동일 유형 문제에서 이 절차를 재사용했을 때 성공 가능성이 높아야 한다. "
            f"현재 success_score={score:.2f}. 결과 요약: {result[:500]}"
        )

    @staticmethod
    def extract_failure_modes(reflection: str) -> str:
        if not reflection:
            return "검증 부족, 잘못된 패턴 재사용, 환경 차이, 보상 함수 왜곡 가능성."
        return reflection[:1500]
