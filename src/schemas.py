from typing import Optional
from pydantic import BaseModel, Field


class AgentRunResult(BaseModel):
    run_id: int
    agent_id: str
    role: str
    goal: str
    state_key: str
    policy_action: Optional[str] = None
    reward: float = 0.0
    problem: str
    plan: str
    process: str
    result: str
    reflection: str
    lessons: str
    success_score: float = Field(ge=0.0, le=1.0)
    wiki_path: Optional[str] = None
    life_path: Optional[str] = None
    reused_memory_count: int = 0
    selected_pattern_id: Optional[int] = None
    selected_pattern_name: Optional[str] = None
    extracted_pattern_id: Optional[int] = None
    case_match_type: Optional[str] = None
    case_match_score: float = 0.0
    execution_mode: Optional[str] = None
    case_source: Optional[str] = None
    status: str = "terminated"
