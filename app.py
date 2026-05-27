import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import AppConfig
from src.llm_client import LLMClient
from src.memory_store import MemoryStore
from src.wiki_store import WikiStore
from src.life_store import AgentLifeStore
from src.rl_policy import RLPolicy
from src.orchestrator import Orchestrator
from src.dataset_exporter import export_training_dataset

load_dotenv()

st.set_page_config(
    page_title="Gemma4 Agent Wiki RL Lifecycle",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Gemma4 Agent Wiki + RL Lifecycle")
st.caption("Agent 생애 Wiki + Skill Pattern + 정책 강화학습 + HF_TOKEN Gemma4 26B-A4B")

cfg = AppConfig.from_env()

with st.sidebar:
    st.header("LLM Engine")

    provider = st.selectbox(
        "Provider",
        ["hf", "local_openai"],
        index=0 if cfg.llm_provider == "hf" else 1,
    )
    hf_token = st.text_input("HF_TOKEN", value=cfg.hf_token, type="password")
    hf_model_id = st.text_input("HF Model ID", value=cfg.hf_model_id)
    local_base_url = st.text_input("Local OpenAI Base URL", value=cfg.local_openai_base_url)
    local_model = st.text_input("Local Model Name", value=cfg.local_openai_model)

    temperature = st.slider("Temperature", 0.0, 1.5, 0.25, 0.05)
    max_tokens = st.slider("Max tokens", 512, 4096, 1900, 128)

    st.divider()
    st.header("RL Settings")
    use_rl = st.checkbox("RL Policy 사용", value=True)
    epsilon = st.slider("Exploration epsilon", 0.0, 0.8, float(cfg.rl_epsilon), 0.01)
    alpha = st.slider("Learning rate alpha", 0.01, 1.0, float(cfg.rl_alpha), 0.01)
    min_pattern_score = st.slider("Pattern 최소 점수", 0.0, 1.0, 0.25, 0.05)

    st.divider()
    st.header("Lifecycle")
    use_memory = st.checkbox("Memory/Wiki 사용", value=True)
    use_pattern = st.checkbox("Skill Pattern 사용", value=True)
    auto_wiki = st.checkbox("Wiki 자동 작성", value=True)
    auto_life = st.checkbox("Agent 생애 Wiki 자동 작성", value=True)
    auto_extract_pattern = st.checkbox("Pattern 자동 추출", value=True)

    st.divider()
    st.header("Dataset")
    min_score = st.slider("Dataset export 최소 점수", 0.0, 1.0, 0.70, 0.05)
    if st.button("Run + Pattern + Policy Dataset 내보내기"):
        out = export_training_dataset(
            db_path=cfg.memory_db_path,
            export_dir=cfg.export_dir,
            min_score=min_score,
            include_patterns=True,
            include_policy=True,
        )
        st.success(f"내보내기 완료: {out}")

runtime_cfg = AppConfig(
    llm_provider=provider,
    hf_token=hf_token,
    hf_model_id=hf_model_id,
    hf_router_url=cfg.hf_router_url,
    local_openai_base_url=local_base_url,
    local_openai_model=local_model,
    memory_db_path=cfg.memory_db_path,
    wiki_dir=cfg.wiki_dir,
    agent_life_dir=cfg.agent_life_dir,
    export_dir=cfg.export_dir,
    rl_alpha=alpha,
    rl_epsilon=epsilon,
)

memory = MemoryStore(runtime_cfg.memory_db_path)
wiki = WikiStore(runtime_cfg.wiki_dir)
life = AgentLifeStore(runtime_cfg.agent_life_dir)
policy = RLPolicy(memory=memory, alpha=alpha, epsilon=epsilon)
llm = LLMClient(runtime_cfg)
orchestrator = Orchestrator(llm=llm, memory=memory, wiki=wiki, life=life, policy=policy)

tab_run, tab_life, tab_policy, tab_patterns, tab_wiki, tab_memory, tab_dataset, tab_guide = st.tabs(
    ["Agent Run", "Agent Lives", "RL Policy", "Skill Patterns", "Self-Wiki", "Memory DB", "Dataset", "Guide"]
)

with tab_run:
    st.subheader("Agent 생성 → RL 선택 → 수행 → 생애 Wiki → Pattern 학습 → 종료")

    user_goal = st.text_area(
        "사용자 목표 / 문제",
        height=140,
        placeholder="예: Streamlit Cloud에서 HF_TOKEN 오류를 해결하는 절차를 구현하고, 반복 가능한 패턴으로 학습시켜줘",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        agent_role = st.selectbox(
            "Agent Role",
            ["orchestrator", "researcher", "coder", "critic", "wiki_writer", "memory_manager", "pattern_extractor"],
        )
    with col2:
        task_type_hint = st.text_input("Task type hint", value="")
    with col3:
        force_agent_id = st.text_input("기존 Agent ID 재사용 optional", value="")

    if st.button("Agent Lifecycle RL Run 실행", type="primary"):
        if not user_goal.strip():
            st.warning("목표를 입력하세요.")
        else:
            with st.spinner("Agent가 자신의 생애 기억과 정책을 불러와 수행 중입니다..."):
                result = orchestrator.run_task(
                    goal=user_goal,
                    role=agent_role,
                    task_type_hint=task_type_hint.strip() or None,
                    forced_agent_id=force_agent_id.strip() or None,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    use_memory=use_memory,
                    use_pattern=use_pattern,
                    use_rl=use_rl,
                    auto_wiki=auto_wiki,
                    auto_life=auto_life,
                    auto_extract_pattern=auto_extract_pattern,
                    min_pattern_score=min_pattern_score,
                )

            st.success("Agent Lifecycle Run 완료")
            st.json(result.model_dump())

            if result.life_path:
                st.markdown("### Agent 생애 Wiki")
                st.code(result.life_path)
                st.markdown(life.read_life(result.life_path))

            if result.wiki_path:
                st.markdown("### Shared Wiki")
                st.code(result.wiki_path)
                st.markdown(wiki.read_page_by_path(result.wiki_path))

with tab_life:
    st.subheader("Agent 생애 Wiki")
    lives = life.list_lives()
    if not lives:
        st.info("아직 Agent 생애 문서가 없습니다.")
    else:
        selected = st.selectbox("Agent Life", [x["title"] for x in lives])
        item = next(x for x in lives if x["title"] == selected)
        st.markdown(f"**Path:** `{item['path']}`")
        st.markdown(life.read_life(item["path"]))

with tab_policy:
    st.subheader("RL Policy Table")
    rows = memory.list_policy(limit=500)
    if not rows:
        st.info("아직 Policy Q-value가 없습니다.")
    else:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Reward Events")
    events = memory.list_rewards(limit=300)
    if events:
        st.dataframe(pd.DataFrame(events), use_container_width=True)
    else:
        st.info("아직 Reward 이벤트가 없습니다.")

with tab_patterns:
    st.subheader("Skill Patterns")
    patterns = memory.list_patterns(limit=300)
    if not patterns:
        st.info("아직 Skill Pattern이 없습니다.")
    else:
        st.dataframe(pd.DataFrame(patterns), use_container_width=True)
        selected_id = st.selectbox("Pattern 상세보기", [p["id"] for p in patterns])
        pattern = memory.get_pattern(int(selected_id))
        if pattern:
            st.markdown(f"## {pattern['pattern_name']}")
            st.markdown(f"**Problem Signature:** {pattern['problem_signature']}")
            st.markdown(f"**Reinforcement Score:** `{pattern['reinforcement_score']}`")
            st.markdown("### Steps")
            for i, step in enumerate(pattern["steps"], 1):
                st.markdown(f"{i}. {step}")
            st.markdown("### Lessons")
            st.write(pattern["lessons"])

with tab_wiki:
    st.subheader("Shared Self-Wiki")
    pages = wiki.list_pages()
    if not pages:
        st.info("아직 생성된 Shared Wiki가 없습니다.")
    else:
        selected = st.selectbox("Wiki Page", [p["title"] for p in pages])
        page = next(p for p in pages if p["title"] == selected)
        st.markdown(f"**Path:** `{page['path']}`")
        st.markdown(wiki.read_page_by_path(page["path"]))

with tab_memory:
    st.subheader("Agent Run Memory DB")
    rows = memory.list_runs(limit=300)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("아직 저장된 Run Memory가 없습니다.")

with tab_dataset:
    st.subheader("학습 데이터셋 후보")
    st.markdown("Run, Pattern, Policy 데이터를 JSONL로 내보내서 나중에 LoRA/QLoRA 학습 후보로 사용할 수 있습니다.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("Run 후보"):
            preview = memory.dataset_candidates(min_score=min_score, limit=50)
            st.dataframe(pd.DataFrame(preview), use_container_width=True) if preview else st.info("후보 없음")
    with col_b:
        if st.button("Pattern 후보"):
            preview = memory.pattern_dataset_candidates(min_score=0.25, limit=50)
            st.dataframe(pd.DataFrame(preview), use_container_width=True) if preview else st.info("후보 없음")
    with col_c:
        if st.button("Policy 후보"):
            preview = memory.policy_dataset_candidates(limit=50)
            st.dataframe(pd.DataFrame(preview), use_container_width=True) if preview else st.info("후보 없음")

with tab_guide:
    st.subheader("동작기제")
    st.markdown(
        """
        ## 이 버전에서 구현된 강화학습

        완전한 RLHF/PPO가 아니라, 로컬 앱에서 바로 동작하는 **Agent Policy Q-learning**입니다.

        ```text
        state = role + task_type
        action = selected pattern 또는 template action
        reward = run 결과 점수
        Q(s,a) ← Q(s,a) + alpha * (reward - Q(s,a))
        ```

        ## Agent 생애 학습

        각 Agent는 다음을 자신의 생애 Wiki에 기록합니다.

        ```text
        Birth
        Role
        Goal
        State
        Selected Pattern
        Policy Action
        Process
        Reward
        Extracted Pattern
        Lessons
        Termination
        ```

        ## Pattern 학습

        Agent가 수행한 프로세스에서 추출한 Pattern은 다음 Run에서 행동 후보가 됩니다.
        성공하면 Pattern과 Policy 모두 강화되고, 실패하면 약화됩니다.
        """
    )
