import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional


class MemoryStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _ensure_col(self, conn, table: str, col: str, ddl: str):
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    state_key TEXT,
                    policy_action TEXT,
                    reward REAL,
                    problem TEXT,
                    plan TEXT,
                    process TEXT,
                    result TEXT,
                    reflection TEXT,
                    lessons TEXT,
                    success_score REAL,
                    wiki_path TEXT,
                    life_path TEXT,
                    selected_pattern_id INTEGER,
                    extracted_pattern_id INTEGER,
                    metadata_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wiki_index (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    path TEXT NOT NULL,
                    tags TEXT,
                    summary TEXT,
                    importance REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS skill_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    pattern_name TEXT NOT NULL,
                    problem_signature TEXT NOT NULL,
                    task_type TEXT,
                    steps_json TEXT NOT NULL,
                    tools_json TEXT,
                    success_criteria TEXT,
                    failure_modes TEXT,
                    lessons TEXT,
                    source_run_ids TEXT,
                    linked_wiki_paths TEXT,
                    tags TEXT,
                    success_count INTEGER DEFAULT 0,
                    failure_count INTEGER DEFAULT 0,
                    reuse_count INTEGER DEFAULT 0,
                    reinforcement_score REAL DEFAULT 0.0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_q (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    agent_role TEXT NOT NULL,
                    state_key TEXT NOT NULL,
                    action_key TEXT NOT NULL,
                    pattern_id INTEGER,
                    q_value REAL DEFAULT 0.0,
                    visits INTEGER DEFAULT 0,
                    last_reward REAL DEFAULT 0.0,
                    UNIQUE(agent_role, state_key, action_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reward_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_id INTEGER,
                    agent_id TEXT,
                    role TEXT,
                    state_key TEXT,
                    action_key TEXT,
                    pattern_id INTEGER,
                    reward REAL,
                    success_score REAL,
                    details_json TEXT
                )
                """
            )
            # migrations
            for col, ddl in [
                ("state_key", "state_key TEXT"),
                ("policy_action", "policy_action TEXT"),
                ("reward", "reward REAL"),
                ("life_path", "life_path TEXT"),
                ("selected_pattern_id", "selected_pattern_id INTEGER"),
                ("extracted_pattern_id", "extracted_pattern_id INTEGER"),
            ]:
                self._ensure_col(conn, "agent_runs", col, ddl)
            conn.commit()

    # -------------------------
    # Runs
    # -------------------------

    def add_run(self, item: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_runs
                (created_at, agent_id, role, goal, state_key, policy_action, reward,
                 problem, plan, process, result, reflection, lessons, success_score,
                 wiki_path, life_path, selected_pattern_id, extracted_pattern_id, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(),
                    item.get("agent_id", ""),
                    item.get("role", ""),
                    item.get("goal", ""),
                    item.get("state_key", ""),
                    item.get("policy_action", ""),
                    float(item.get("reward", 0.0)),
                    item.get("problem", ""),
                    item.get("plan", ""),
                    item.get("process", ""),
                    item.get("result", ""),
                    item.get("reflection", ""),
                    item.get("lessons", ""),
                    float(item.get("success_score", 0.0)),
                    item.get("wiki_path", ""),
                    item.get("life_path", ""),
                    item.get("selected_pattern_id"),
                    item.get("extracted_pattern_id"),
                    json.dumps(item.get("metadata", {}), ensure_ascii=False),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_run_paths_and_pattern(self, run_id: int, wiki_path: str = "", life_path: str = "", extracted_pattern_id: int | None = None):
        with self._connect() as conn:
            conn.execute(
                "UPDATE agent_runs SET wiki_path=?, life_path=?, extracted_pattern_id=? WHERE id=?",
                (wiki_path, life_path, extracted_pattern_id, run_id),
            )
            conn.commit()

    def list_runs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, created_at, agent_id, role, goal, state_key, policy_action, reward,
                       success_score, wiki_path, life_path, selected_pattern_id,
                       extracted_pattern_id, result, lessons
                FROM agent_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_runs(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        terms = [t.strip() for t in query.split() if len(t.strip()) >= 2][:8]
        if not terms:
            return []
        clauses, params = [], []
        for t in terms:
            pattern = f"%{t}%"
            clauses.append("(goal LIKE ? OR problem LIKE ? OR plan LIKE ? OR result LIKE ? OR lessons LIKE ?)")
            params.extend([pattern, pattern, pattern, pattern, pattern])
        sql = f"""
            SELECT id, created_at, role, goal, result, lessons, success_score, wiki_path, life_path
            FROM agent_runs
            WHERE {" OR ".join(clauses)}
            ORDER BY success_score DESC, id DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def add_wiki_index(self, title: str, path: str, tags: str, summary: str, importance: float = 0.5):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO wiki_index
                (created_at, title, path, tags, summary, importance)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (datetime.utcnow().isoformat(), title, path, tags, summary, importance),
            )
            conn.commit()

    def dataset_candidates(self, min_score: float = 0.7, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, goal, result, lessons, success_score, wiki_path, life_path,
                       state_key, policy_action, reward
                FROM agent_runs
                WHERE success_score >= ?
                ORDER BY success_score DESC, id DESC
                LIMIT ?
                """,
                (float(min_score), limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # -------------------------
    # Pattern operations
    # -------------------------

    @staticmethod
    def compute_reinforcement_score(success_count: int, failure_count: int, reuse_count: int) -> float:
        total = success_count + failure_count
        success_rate = success_count / total if total else 0.0
        reuse_bonus = min(reuse_count * 0.04, 0.2)
        experience_bonus = min(total * 0.03, 0.15)
        failure_penalty = min(failure_count * 0.08, 0.25)
        return max(0.0, min(success_rate * 0.7 + reuse_bonus + experience_bonus - failure_penalty, 1.0))

    def add_or_update_pattern(self, pattern: Dict[str, Any], source_run_id: int, wiki_path: str, success: bool = True) -> int:
        existing = self.find_similar_pattern(pattern.get("problem_signature", ""), limit=1)
        now = datetime.utcnow().isoformat()

        if existing and existing[0]["match_score"] >= 0.45:
            p = self.get_pattern(existing[0]["id"])
            source_ids = set(str(x) for x in (p.get("source_run_ids") or "").split(",") if x)
            source_ids.add(str(source_run_id))
            wiki_paths = set(str(x) for x in (p.get("linked_wiki_paths") or "").split("||") if x)
            if wiki_path:
                wiki_paths.add(wiki_path)
            success_count = int(p["success_count"]) + (1 if success else 0)
            failure_count = int(p["failure_count"]) + (0 if success else 1)
            reuse_count = int(p["reuse_count"])
            score = self.compute_reinforcement_score(success_count, failure_count, reuse_count)

            old_steps = p.get("steps", [])
            new_steps = pattern.get("steps", [])
            merged_steps = old_steps[:]
            for s in new_steps:
                if s and s not in merged_steps:
                    merged_steps.append(s)
            merged_steps = merged_steps[:14]

            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE skill_patterns
                    SET updated_at=?, steps_json=?, tools_json=?, success_criteria=?,
                        failure_modes=?, lessons=?, source_run_ids=?, linked_wiki_paths=?,
                        success_count=?, failure_count=?, reinforcement_score=?
                    WHERE id=?
                    """,
                    (
                        now,
                        json.dumps(merged_steps, ensure_ascii=False),
                        json.dumps(pattern.get("tools", p.get("tools", [])), ensure_ascii=False),
                        pattern.get("success_criteria") or p.get("success_criteria", ""),
                        pattern.get("failure_modes") or p.get("failure_modes", ""),
                        (p.get("lessons", "") + "\n" + pattern.get("lessons", "")).strip()[-3500:],
                        ",".join(sorted(source_ids)),
                        "||".join(sorted(wiki_paths)),
                        success_count,
                        failure_count,
                        score,
                        int(p["id"]),
                    ),
                )
                conn.commit()
            return int(p["id"])

        success_count = 1 if success else 0
        failure_count = 0 if success else 1
        score = self.compute_reinforcement_score(success_count, failure_count, 0)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO skill_patterns
                (created_at, updated_at, pattern_name, problem_signature, task_type,
                 steps_json, tools_json, success_criteria, failure_modes, lessons,
                 source_run_ids, linked_wiki_paths, tags, success_count, failure_count,
                 reuse_count, reinforcement_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now, now,
                    pattern.get("pattern_name", "Unnamed Pattern"),
                    pattern.get("problem_signature", ""),
                    pattern.get("task_type", ""),
                    json.dumps(pattern.get("steps", []), ensure_ascii=False),
                    json.dumps(pattern.get("tools", []), ensure_ascii=False),
                    pattern.get("success_criteria", ""),
                    pattern.get("failure_modes", ""),
                    pattern.get("lessons", ""),
                    str(source_run_id),
                    wiki_path or "",
                    ",".join(pattern.get("tags", [])),
                    success_count, failure_count, 0, score,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_pattern(self, pattern_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM skill_patterns WHERE id = ?", (pattern_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["steps"] = json.loads(d.get("steps_json") or "[]")
            d["tools"] = json.loads(d.get("tools_json") or "[]")
            return d

    def list_patterns(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, updated_at, pattern_name, problem_signature, task_type,
                       success_count, failure_count, reuse_count, reinforcement_score, tags
                FROM skill_patterns
                ORDER BY reinforcement_score DESC, reuse_count DESC, updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_similar_pattern(self, query: str, limit: int = 3, min_score: float = 0.0) -> List[Dict[str, Any]]:
        terms = [t.strip().lower() for t in query.split() if len(t.strip()) >= 2][:12]
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, pattern_name, problem_signature, task_type, steps_json, tools_json,
                       success_criteria, failure_modes, lessons, success_count, failure_count,
                       reuse_count, reinforcement_score, tags
                FROM skill_patterns
                ORDER BY reinforcement_score DESC, reuse_count DESC, updated_at DESC
                LIMIT 500
                """
            ).fetchall()
        scored = []
        for r in rows:
            d = dict(r)
            searchable = " ".join([
                d.get("pattern_name") or "", d.get("problem_signature") or "",
                d.get("task_type") or "", d.get("lessons") or "", d.get("tags") or "",
            ]).lower()
            overlap = sum(1 for t in terms if t in searchable)
            lexical = overlap / max(len(terms), 1)
            final = lexical * 0.55 + float(d.get("reinforcement_score") or 0.0) * 0.45
            if final >= min_score:
                d["match_score"] = round(final, 3)
                d["steps"] = json.loads(d.get("steps_json") or "[]")
                d["tools"] = json.loads(d.get("tools_json") or "[]")
                scored.append(d)
        scored.sort(key=lambda x: (x["match_score"], x["reinforcement_score"], x["reuse_count"]), reverse=True)
        return scored[:limit]

    def mark_pattern_reused(self, pattern_id: int):
        p = self.get_pattern(pattern_id)
        if not p:
            return
        reuse_count = int(p["reuse_count"]) + 1
        score = self.compute_reinforcement_score(int(p["success_count"]), int(p["failure_count"]), reuse_count)
        with self._connect() as conn:
            conn.execute(
                "UPDATE skill_patterns SET reuse_count=?, reinforcement_score=?, updated_at=? WHERE id=?",
                (reuse_count, score, datetime.utcnow().isoformat(), pattern_id),
            )
            conn.commit()

    def reinforce_pattern(self, pattern_id: int, success: bool):
        p = self.get_pattern(pattern_id)
        if not p:
            return
        success_count = int(p["success_count"]) + (1 if success else 0)
        failure_count = int(p["failure_count"]) + (0 if success else 1)
        reuse_count = int(p["reuse_count"])
        score = self.compute_reinforcement_score(success_count, failure_count, reuse_count)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE skill_patterns
                SET success_count=?, failure_count=?, reinforcement_score=?, updated_at=?
                WHERE id=?
                """,
                (success_count, failure_count, score, datetime.utcnow().isoformat(), pattern_id),
            )
            conn.commit()

    def pattern_dataset_candidates(self, min_score: float = 0.25, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, pattern_name, problem_signature, task_type, steps_json, success_criteria,
                       failure_modes, lessons, reinforcement_score, success_count, failure_count, reuse_count
                FROM skill_patterns
                WHERE reinforcement_score >= ?
                ORDER BY reinforcement_score DESC, reuse_count DESC
                LIMIT ?
                """,
                (float(min_score), limit),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["steps"] = json.loads(d.get("steps_json") or "[]")
            out.append(d)
        return out

    # -------------------------
    # RL policy operations
    # -------------------------

    def get_policy_rows(self, role: str, state_key: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM policy_q
                WHERE agent_role=? AND state_key=?
                ORDER BY q_value DESC, visits DESC
                """,
                (role, state_key),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_policy_action(self, role: str, state_key: str, action_key: str, pattern_id: int | None = None):
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM policy_q WHERE agent_role=? AND state_key=? AND action_key=?",
                (role, state_key, action_key),
            ).fetchone()
            if row:
                return
            conn.execute(
                """
                INSERT INTO policy_q
                (created_at, updated_at, agent_role, state_key, action_key, pattern_id, q_value, visits, last_reward)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, now, role, state_key, action_key, pattern_id, 0.0, 0, 0.0),
            )
            conn.commit()

    def update_policy_q(self, role: str, state_key: str, action_key: str, reward: float, alpha: float, pattern_id: int | None = None) -> float:
        self.upsert_policy_action(role, state_key, action_key, pattern_id)
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT q_value, visits FROM policy_q WHERE agent_role=? AND state_key=? AND action_key=?",
                (role, state_key, action_key),
            ).fetchone()
            old_q = float(row["q_value"])
            visits = int(row["visits"]) + 1
            new_q = old_q + float(alpha) * (float(reward) - old_q)
            conn.execute(
                """
                UPDATE policy_q
                SET updated_at=?, q_value=?, visits=?, last_reward=?, pattern_id=COALESCE(?, pattern_id)
                WHERE agent_role=? AND state_key=? AND action_key=?
                """,
                (now, new_q, visits, float(reward), pattern_id, role, state_key, action_key),
            )
            conn.commit()
            return new_q

    def add_reward_event(self, run_id: int, agent_id: str, role: str, state_key: str, action_key: str, pattern_id: int | None, reward: float, success_score: float, details: Dict[str, Any]):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reward_events
                (created_at, run_id, agent_id, role, state_key, action_key, pattern_id, reward, success_score, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(), run_id, agent_id, role, state_key, action_key,
                    pattern_id, float(reward), float(success_score), json.dumps(details, ensure_ascii=False),
                ),
            )
            conn.commit()

    def list_policy(self, limit: int = 300) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, updated_at, agent_role, state_key, action_key, pattern_id,
                       q_value, visits, last_reward
                FROM policy_q
                ORDER BY q_value DESC, visits DESC, updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_rewards(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, created_at, run_id, agent_id, role, state_key, action_key,
                       pattern_id, reward, success_score
                FROM reward_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def policy_dataset_candidates(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT agent_role, state_key, action_key, pattern_id, q_value, visits, last_reward
                FROM policy_q
                WHERE visits > 0
                ORDER BY q_value DESC, visits DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
