from dataclasses import dataclass
import os
import streamlit as st


def _secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


@dataclass
class AppConfig:
    llm_provider: str = "hf"
    hf_token: str = ""
    hf_model_id: str = "google/gemma-4-26B-A4B-it"
    hf_router_url: str = "https://router.huggingface.co/v1/chat/completions"
    local_openai_base_url: str = "http://localhost:8080/v1"
    local_openai_model: str = "gemma4-26b-4bit"
    memory_db_path: str = "data/agent_memory.db"
    wiki_dir: str = "data/wiki"
    agent_life_dir: str = "data/agent_life"
    export_dir: str = "data/exports"
    rl_alpha: float = 0.35
    rl_epsilon: float = 0.18

    @classmethod
    def from_env(cls):
        return cls(
            llm_provider=_secret_or_env("LLM_PROVIDER", "hf"),
            hf_token=_secret_or_env("HF_TOKEN", ""),
            hf_model_id=_secret_or_env("HF_MODEL_ID", "google/gemma-4-26B-A4B-it"),
            hf_router_url=_secret_or_env("HF_ROUTER_URL", "https://router.huggingface.co/v1/chat/completions"),
            local_openai_base_url=_secret_or_env("LOCAL_OPENAI_BASE_URL", "http://localhost:8080/v1"),
            local_openai_model=_secret_or_env("LOCAL_OPENAI_MODEL", "gemma4-26b-4bit"),
            memory_db_path=_secret_or_env("MEMORY_DB_PATH", "data/agent_memory.db"),
            wiki_dir=_secret_or_env("WIKI_DIR", "data/wiki"),
            agent_life_dir=_secret_or_env("AGENT_LIFE_DIR", "data/agent_life"),
            export_dir=_secret_or_env("EXPORT_DIR", "data/exports"),
            rl_alpha=float(_secret_or_env("RL_ALPHA", "0.35")),
            rl_epsilon=float(_secret_or_env("RL_EPSILON", "0.18")),
        )
