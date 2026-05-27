import uuid
import re
from .schemas import AgentRunResult
from .agents import build_agent_prompt
from .retriever import build_memory_context, build_pattern_candidates, format_pattern_context
from .pattern_extractor import PatternExtractor
from .case_matcher import CaseMatcher, format_case_match_for_prompt
from .reward_model import RewardModel


class Orchestrator:
    def __init__(self, llm, memory, wiki, life, policy):
        self.llm = llm
        self.memory = memory
        self.wiki = wiki
        self.life = life
        self.policy = policy

    @staticmethod
    def _extract_section(text: str, names: list[str]) -> str:
        lower = text.lower()
        starts = []
        for name in names:
            idx = lower.find(name.lower())
            if idx >= 0:
                starts.append(idx)
        if not starts:
            return ""
        start = min(starts)
        candidates = []
        for pat in [r"\n##\s*\d+\.", r"\n\d+\.\s", r"\n#\s"]:
            for m in re.finditer(pat, text[start + 1:]):
                candidates.append(start + 1 + m.start())
        candidates = [c for c in candidates if c > start + 20]
        end = min(candidates) if candidates else len(text)
        return text[start:end].strip()

    @staticmethod
    def _score_answer(text: str) -> float:
        if not text:
            return 0.0
        score = 0.25
        for r in ["문제", "계획", "프로세스", "결과", "교훈"]:
            if r in text:
                score += 0.1
        score += min(len(text) / 4000.0, 0.22)
        if "패턴" in text or "Pattern" in text:
            score += 0.08
        if "보상" in text or "reward" in text.lower() or "policy" in text.lower():
            score += 0.05
        if "재사용" in text:
            score += 0.07
        return max(0.0, min(score, 1.0))

    def run_task(
        self,
        goal: str,
        role: str = "orchestrator",
        task_type_hint: str | None = None,
        forced_agent_id: str | None = None,
        temperature: float = 0.25,
        max_tokens: int = 1900,
        use_memory: bool = True,
        use_pattern: bool = True,
        use_rl: bool = True,
        auto_wiki: bool = True,
        auto_life: bool = True,
        auto_extract_pattern: bool = True,
        min_pattern_score: float = 0.25,
    ) -> AgentRunResult:
        agent_id = forced_agent_id or f"{role}-{uuid.uuid4().hex[:8]}"
        task_type = self.policy.infer_task_type(goal, role, hint=task_type_hint)
        state_key = self.policy.state_key(role, task_type)

        memory_context = ""
        reused_count = 0
        if use_memory:
            memory_context, reused_count = build_memory_context(goal, self.memory, self.wiki)

        case_matcher = CaseMatcher(self.memory)
        case_match = case_matcher.match(goal=goal, role=role, task_type=task_type)
        case_match_context = format_case_match_for_prompt(case_match)

        patterns = []
        if use_pattern:
            patterns = build_pattern_candidates(goal, self.memory, min_score=min_pattern_score, limit=5)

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

        if selected_pattern_id:
            self.memory.mark_pattern_reused(selected_pattern_id)

        pattern_context = format_pattern_context(patterns)

        user_prompt = f"""
사용자 목표:
{goal}

Agent Identity:
- agent_id: {agent_id}
- role: {role}
- task_type: {task_type}
- state_key: {state_key}

Case Matching:
{case_match_context}

RL Policy Decision:
- use_rl: {use_rl}
- selection_mode: {selection_mode}
- policy_action: {policy_action}
- selected_pattern_id: {selected_pattern_id}
- selected_pattern_name: {selected_pattern_name}

관련 Memory/Wiki:
{memory_context if memory_context else "관련 기억 없음"}

후보 Skill Patterns:
{pattern_context if pattern_context else "사용할 만한 기존 Pattern 없음"}

중요 지시:
- case_match_type이 exact이면 기존 에이전트 행동 패턴을 그대로 실행한다.
- case_match_type이 similar이면 partial_steps만 가져와 현재 문제에 맞게 재조합한다.
- case_match_type이 new이면 새 절차를 생성하고 최초 Pattern으로 학습시킨다.
- selected_pattern_id가 있으면 그 Pattern을 에이전트가 학습한 절차로 보고 기본 수행 프로세스로 적용하라.
- policy_action이 template이면 해당 행동전략에 맞춰 수행하라.
- 이번 수행은 Agent 자신의 생애 Wiki에 저장되고, 새 Skill Pattern으로 추출될 수 있다.
- 보상과 정책 업데이트가 가능하도록 성공 기준과 실패 요인을 명확히 작성하라.

반드시 아래 형식으로 Agent Run Report를 작성하라.

## 1. 문제 제기
- 문제 정의
- 제약조건
- 성공 기준

## 2. 문제 해결 계획 / Plan
- RL Policy가 선택한 action/pattern 사용 여부
- 단계별 계획
- 필요한 도구
- 리스크

## 3. 수행한 프로세스
- 실제 수행/구현/설계 수준의 단계
- 선택한 Pattern을 어떻게 적용했는지
- Memory/Wiki/Policy를 어떻게 참고했는지

## 4. 결과
- 이번 Run의 산출물
- 성공 여부
- 남은 과제

## 5. 시행착오 분석 / 얻은 교훈
- 실패 가능성
- 다음 Agent가 재사용할 교훈
- 이 Run에서 새로 추출할 수 있는 Skill Pattern
- Reward 관점에서 강화/약화되어야 할 행동
"""
        answer = self.llm.chat(
            messages=[
                {"role": "system", "content": build_agent_prompt(role)},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        problem = self._extract_section(answer, ["## 1. 문제", "1. 문제"]) or goal
        plan = self._extract_section(answer, ["## 2. 문제 해결", "2. 문제 해결", "Plan"]) or answer
        process = self._extract_section(answer, ["## 3. 수행", "3. 수행"]) or answer
        result = self._extract_section(answer, ["## 4. 결과", "4. 결과"]) or answer
        reflection = self._extract_section(answer, ["## 5. 시행착오", "5. 시행착오", "교훈"]) or answer
        lessons = reflection[-1700:] if reflection else answer[-1700:]
        success_score = self._score_answer(answer)

        wiki_path = ""
        life_path = ""
        extracted_pattern_id = None

        reward = RewardModel.compute(
            success_score=success_score,
            wiki_created=auto_wiki,
            life_created=auto_life,
            pattern_extracted=auto_extract_pattern,
            selected_pattern_id=selected_pattern_id,
            case_match_type=case_match.match_type,
            execution_mode=case_match.execution_mode,
        )

        run_payload = {
            "agent_id": agent_id,
            "role": role,
            "goal": goal,
            "state_key": state_key,
            "policy_action": policy_action,
            "reward": reward,
            "problem": problem,
            "plan": plan,
            "process": process,
            "result": result,
            "reflection": reflection,
            "lessons": lessons,
            "success_score": success_score,
            "wiki_path": "",
            "life_path": "",
            "selected_pattern_id": selected_pattern_id,
            "extracted_pattern_id": None,
            "metadata": {
                "reused_memory_count": reused_count,
                "selection_mode": selection_mode,
                "task_type": task_type,
                "case_match_type": case_match.match_type,
                "case_match_score": case_match.match_score,
                "case_source": case_match.source,
                "execution_mode": case_match.execution_mode,
            },
        }
        run_id = self.memory.add_run(run_payload)

        if selected_pattern_id:
            self.memory.reinforce_pattern(selected_pattern_id, success=success_score >= 0.65)

        if auto_extract_pattern:
            pattern = PatternExtractor.extract_pattern(
                goal=goal,
                problem=problem,
                plan=plan,
                process=process,
                result=result,
                reflection=reflection,
                lessons=lessons,
                role=role,
                task_type=task_type,
                success_score=success_score,
            )
            extracted_pattern_id = self.memory.add_or_update_pattern(
                pattern=pattern,
                source_run_id=run_id,
                wiki_path="",
                success=success_score >= 0.65,
            )

        if auto_wiki:
            wiki_path = self.wiki.write_page(
                title=goal[:70].replace("\n", " "),
                problem=problem,
                plan=plan,
                process=process,
                result=result,
                reflection=reflection,
                lessons=lessons,
                tags=[role, task_type, "agent_lifecycle", "gemma4", "self_wiki", "rl_policy", "case_matching"],
                agent_id=agent_id,
                role=role,
                run_id=run_id,
                success_score=success_score,
                reward=reward,
                state_key=state_key,
                policy_action=policy_action,
                selected_pattern_id=selected_pattern_id,
                extracted_pattern_id=extracted_pattern_id,
            )
            self.memory.add_wiki_index(
                title=goal[:70].replace("\n", " "),
                path=wiki_path,
                tags=",".join([role, task_type, "agent_lifecycle", "gemma4", "self_wiki", "rl_policy", "case_matching"]),
                summary=lessons[:500],
                importance=success_score,
            )

        if auto_life:
            life_path = self.life.append_life_event(
                agent_id=agent_id,
                role=role,
                run_id=run_id,
                goal=goal,
                state_key=state_key,
                policy_action=policy_action,
                selected_pattern_id=selected_pattern_id,
                extracted_pattern_id=extracted_pattern_id,
                reward=reward,
                success_score=success_score,
                problem=problem,
                plan=plan,
                process=process,
                result=result,
                lessons=lessons,
                status="terminated",
            )

        self.memory.update_run_paths_and_pattern(
            run_id=run_id,
            wiki_path=wiki_path,
            life_path=life_path,
            extracted_pattern_id=extracted_pattern_id,
        )

        new_q = self.policy.update(
            role=role,
            state_key=state_key,
            action_key=policy_action,
            reward=reward,
            pattern_id=selected_pattern_id,
        )

        self.memory.add_reward_event(
            run_id=run_id,
            agent_id=agent_id,
            role=role,
            state_key=state_key,
            action_key=policy_action,
            pattern_id=selected_pattern_id,
            reward=reward,
            success_score=success_score,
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
            },
        )

        return AgentRunResult(
            run_id=run_id,
            agent_id=agent_id,
            role=role,
            goal=goal,
            state_key=state_key,
            policy_action=policy_action,
            reward=reward,
            problem=problem,
            plan=plan,
            process=process,
            result=result,
            reflection=reflection,
            lessons=lessons,
            success_score=success_score,
            wiki_path=wiki_path,
            life_path=life_path,
            reused_memory_count=reused_count,
            selected_pattern_id=selected_pattern_id,
            selected_pattern_name=selected_pattern_name,
            extracted_pattern_id=extracted_pattern_id,
            case_match_type=case_match.match_type,
            case_match_score=case_match.match_score,
            execution_mode=case_match.execution_mode,
            case_source=case_match.source,
            status="terminated",
        )
