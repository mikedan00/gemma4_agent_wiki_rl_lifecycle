def build_memory_context(goal: str, memory, wiki, limit: int = 5) -> tuple[str, int]:
    run_hits = memory.search_runs(goal, limit=limit)
    wiki_hits = wiki.search_pages(goal, limit=limit)
    parts = []
    for i, hit in enumerate(run_hits, 1):
        parts.append(
            f"""[Past Run {i}]
role: {hit.get('role')}
goal: {hit.get('goal')}
result: {hit.get('result')}
lessons: {hit.get('lessons')}
success_score: {hit.get('success_score')}
wiki_path: {hit.get('wiki_path')}
life_path: {hit.get('life_path')}
"""
        )
    for i, hit in enumerate(wiki_hits, 1):
        parts.append(
            f"""[Wiki Page {i}]
title: {hit.get('title')}
path: {hit.get('path')}
preview:
{hit.get('preview')}
"""
        )
    return "\n\n".join(parts), len(run_hits) + len(wiki_hits)


def build_pattern_candidates(goal: str, memory, min_score: float = 0.25, limit: int = 5):
    return memory.find_similar_pattern(goal, limit=limit, min_score=min_score)


def format_pattern_context(patterns) -> str:
    if not patterns:
        return ""
    parts = []
    for i, p in enumerate(patterns, 1):
        steps = "\n".join([f"{idx+1}. {s}" for idx, s in enumerate(p.get("steps", []))])
        parts.append(
            f"""[Skill Pattern {i}]
pattern_id: {p.get('id')}
pattern_name: {p.get('pattern_name')}
problem_signature: {p.get('problem_signature')}
task_type: {p.get('task_type')}
match_score: {p.get('match_score')}
reinforcement_score: {p.get('reinforcement_score')}
success_count: {p.get('success_count')}
failure_count: {p.get('failure_count')}
reuse_count: {p.get('reuse_count')}

steps:
{steps}

success_criteria:
{p.get('success_criteria')}

failure_modes:
{p.get('failure_modes')}

lessons:
{p.get('lessons')}
"""
        )
    return "\n\n".join(parts)
