"""Local SQLite memory store for bloodDive (`.blooddive/memory.db`).

Gives bloodDive persistent, 100% on-device recollection across sessions:
- `interactions`: recent task & action history (short-term conversational context + recall).
- `facts`: user-taught facts/preferences ("remember my default browser is Brave").
- `aliases`: persistent speech/text corrections & shortcuts ("brief" -> "brave").
- `app_habits`: learned per-app control usage frequencies to boost candidate ranking.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .types import Config, ProposedAction


class MemoryStore:
    """Thread-safe local SQLite memory database (WAL mode, zero external dependencies)."""

    def __init__(self, db_path: Optional[str | Path] = None, config: Optional[Config] = None) -> None:
        if db_path is not None:
            self.db_path = Path(db_path)
        elif config is not None:
            self.db_path = Path(config.data_dir) / "memory.db"
        else:
            self.db_path = Path(Config().data_dir) / "memory.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    task TEXT NOT NULL,
                    app_name TEXT NOT NULL DEFAULT '',
                    window_title TEXT NOT NULL DEFAULT '',
                    action_kind TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    element_label TEXT NOT NULL DEFAULT '',
                    stage TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'ok',
                    result_text TEXT NOT NULL DEFAULT '',
                    latency_ms REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_interactions_ts ON interactions(ts DESC);

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    key TEXT NOT NULL UNIQUE,
                    content TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS aliases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    spoken TEXT NOT NULL UNIQUE,
                    replacement TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_habits (
                    app_name TEXT NOT NULL,
                    element_label TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 1,
                    last_ts REAL NOT NULL,
                    PRIMARY KEY (app_name, element_label)
                );
                """
            )

    # ------------------------------------------------------------------
    # Interactions (Recent History)
    # ------------------------------------------------------------------

    def record_interaction(
        self,
        task: str,
        app_name: str = "",
        window_title: str = "",
        action: Optional[ProposedAction] = None,
        status: str = "ok",
        result_text: str = "",
    ) -> None:
        now = time.time()
        kind = action.kind.value if action else ""
        desc = action.description if action else ""
        el_label = action.element.label if (action and action.element) else ""
        stage = action.stage if action else ""
        latency = action.latency_ms if action else 0.0

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interactions
                    (ts, task, app_name, window_title, action_kind, description, element_label, stage, status, result_text, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, task, app_name, window_title, kind, desc, el_label, stage, status, result_text[:400], latency),
            )
            if status == "ok" and app_name and el_label:
                conn.execute(
                    """
                    INSERT INTO app_habits (app_name, element_label, count, last_ts)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(app_name, element_label) DO UPDATE SET
                        count = count + 1,
                        last_ts = excluded.last_ts
                    """,
                    (app_name.lower(), el_label, now),
                )

    def recent_interactions(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interactions ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def format_recent_context(self, limit: int = 4) -> str:
        items = self.recent_interactions(limit=limit)
        if not items:
            return ""
        lines = []
        for it in items:
            lines.append(f"- User: {it['task']!r} -> {it['description'] or it['action_kind']} ({it['app_name']})")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Facts ("remember ...")
    # ------------------------------------------------------------------

    def save_fact(self, content: str, key: Optional[str] = None) -> str:
        clean = content.strip(" .!?")
        if not clean:
            return ""
        norm_key = (key or re.sub(r"\s+", " ", clean.lower()))[:120]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts (ts, key, content) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET content = excluded.content, ts = excluded.ts
                """,
                (time.time(), norm_key, clean),
            )
        return clean

    def list_facts(self, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if query.strip():
                toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2]
                rows = conn.execute("SELECT * FROM facts ORDER BY ts DESC LIMIT 100").fetchall()
                scored = []
                for r in rows:
                    txt = r["content"].lower()
                    hits = sum(1 for t in toks if t in txt)
                    if hits > 0:
                        scored.append((hits, dict(r)))
                scored.sort(key=lambda x: x[0], reverse=True)
                return [x[1] for x in scored[:limit]]
            rows = conn.execute("SELECT * FROM facts ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def forget_fact(self, query: str) -> int:
        q = query.strip().lower()
        if not q:
            return 0
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE lower(content) LIKE ? OR lower(key) LIKE ?", (f"%{q}%", f"%{q}%"))
            return cur.rowcount

    # ------------------------------------------------------------------
    # Speech / Text Aliases ("alias brief to brave")
    # ------------------------------------------------------------------

    def save_alias(self, spoken: str, replacement: str) -> None:
        s = spoken.strip().lower()
        r = replacement.strip()
        if not s or not r:
            return
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO aliases (ts, spoken, replacement) VALUES (?, ?, ?)
                ON CONFLICT(spoken) DO UPDATE SET replacement = excluded.replacement, ts = excluded.ts
                """,
                (time.time(), s, r),
            )

    def list_aliases(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM aliases ORDER BY ts DESC").fetchall()
            return [dict(r) for r in rows]

    def apply_aliases(self, text: str) -> str:
        """Apply learned speech/text corrections (whole-word case-insensitive)."""
        aliases = self.list_aliases()
        if not aliases:
            return text
        out = text
        for row in aliases:
            spoken = row["spoken"]
            repl = row["replacement"]
            out = re.sub(rf"\b{re.escape(spoken)}\b", repl, out, flags=re.IGNORECASE)
        return out

    # ------------------------------------------------------------------
    # App Habits (Boost frequently clicked controls per app)
    # ------------------------------------------------------------------

    def get_habit_counts(self, app_name: str) -> dict[str, int]:
        if not app_name:
            return {}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT element_label, count FROM app_habits WHERE app_name = ?",
                (app_name.lower(),),
            ).fetchall()
        return {r["element_label"].lower(): int(r["count"]) for r in rows}

    def clear_all(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript("DELETE FROM interactions; DELETE FROM facts; DELETE FROM aliases; DELETE FROM app_habits;")
