import argparse
from dotenv import load_dotenv

from src.config import AppConfig
from src.llm_client import LLMClient
from src.memory_store import MemoryStore
from src.wiki_store import WikiStore
from src.life_store import AgentLifeStore
from src.rl_policy import RLPolicy
from src.orchestrator import Orchestrator

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", required=True)
    parser.add_argument("--role", default="orchestrator")
    parser.add_argument("--agent-id", default="")
    parser.add_argument("--task-type", default="")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--no-pattern", action="store_true")
    parser.add_argument("--no-rl", action="store_true")
    parser.add_argument("--no-wiki", action="store_true")
    parser.add_argument("--no-life", action="store_true")
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    memory = MemoryStore(cfg.memory_db_path)
    wiki = WikiStore(cfg.wiki_dir)
    life = AgentLifeStore(cfg.agent_life_dir)
    policy = RLPolicy(memory=memory, alpha=cfg.rl_alpha, epsilon=cfg.rl_epsilon)
    llm = LLMClient(cfg)
    orchestrator = Orchestrator(llm=llm, memory=memory, wiki=wiki, life=life, policy=policy)

    result = orchestrator.run_task(
        goal=args.goal,
        role=args.role,
        task_type_hint=args.task_type or None,
        forced_agent_id=args.agent_id or None,
        use_memory=not args.no_memory,
        use_pattern=not args.no_pattern,
        use_rl=not args.no_rl,
        auto_wiki=not args.no_wiki,
        auto_life=not args.no_life,
        auto_extract_pattern=True,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
