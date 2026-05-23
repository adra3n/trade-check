"""SQLite persistence for the dashboard: watchlist presets and cached analyses.

Cache key is (ticker, trade_date, config_hash). The hash covers only fields
that affect output quality (LLM models, debate rounds, analyst set), so two
presets with the same models share cache entries and the same NVDA+date is
reused across them.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

_DEFAULT_HOME = Path(
    os.environ.get("TRADE_CHECK_HOME", str(Path.home() / ".trade-check"))
)
DEFAULT_DB_PATH = _DEFAULT_HOME / "trade_check.sqlite3"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS presets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    tickers TEXT NOT NULL,
    selected_analysts TEXT NOT NULL,
    max_debate_rounds INTEGER NOT NULL DEFAULT 1,
    max_risk_discuss_rounds INTEGER NOT NULL DEFAULT 1,
    llm_provider TEXT NOT NULL,
    backend_url TEXT,
    quick_think_llm TEXT NOT NULL,
    deep_provider TEXT,
    deep_backend_url TEXT,
    deep_think_llm TEXT NOT NULL,
    output_language TEXT NOT NULL DEFAULT 'English',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    config_summary TEXT NOT NULL,
    decision TEXT,
    action_verb TEXT,
    final_state_json TEXT NOT NULL,
    duration_seconds REAL,
    estimated_cost_usd REAL,
    completed_at TEXT NOT NULL DEFAULT (datetime('now')),
    status TEXT NOT NULL DEFAULT 'completed',
    checkpoint_id TEXT,
    token_usage_json TEXT,
    source TEXT NOT NULL DEFAULT 'ui',
    error_message TEXT,
    UNIQUE(ticker, trade_date, config_hash) ON CONFLICT REPLACE
);

CREATE INDEX IF NOT EXISTS idx_analyses_ticker_date ON analyses(ticker, trade_date);
CREATE INDEX IF NOT EXISTS idx_analyses_completed   ON analyses(completed_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_status      ON analyses(status);

CREATE TABLE IF NOT EXISTS ticker_groups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    tickers TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Granular per-step storage for fast queries without parsing the full state JSON.
-- One row per analyst report, debate turn, decision, etc. The full state is still
-- preserved in analyses.final_state_json for fidelity.
CREATE TABLE IF NOT EXISTS analysis_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    step_order INTEGER NOT NULL,
    step_key TEXT NOT NULL,          -- 'market_report', 'bull_argument', 'rm_verdict', etc.
    role TEXT NOT NULL,              -- 'analyst' | 'researcher' | 'manager' | 'trader' | 'risk' | 'pm'
    agent TEXT NOT NULL,             -- 'Market Analyst', 'Bull Researcher', 'Research Manager', ...
    content TEXT NOT NULL,
    FOREIGN KEY(analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_steps_analysis ON analysis_steps(analysis_id, step_order);
CREATE INDEX IF NOT EXISTS idx_steps_role     ON analysis_steps(role);

CREATE TABLE IF NOT EXISTS schedules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    preset_id INTEGER NOT NULL,
    ticker_group_id INTEGER,
    cron_expression TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_run_at TEXT,
    last_run_status TEXT,
    next_run_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY(preset_id) REFERENCES presets(id) ON DELETE CASCADE,
    FOREIGN KEY(ticker_group_id) REFERENCES ticker_groups(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_schedules_enabled ON schedules(enabled);
"""


@dataclass
class Preset:
    id: int | None
    name: str
    description: str
    tickers: list[str]
    selected_analysts: list[str]
    max_debate_rounds: int
    max_risk_discuss_rounds: int
    llm_provider: str
    backend_url: str | None
    quick_think_llm: str
    deep_provider: str | None
    deep_backend_url: str | None
    deep_think_llm: str
    output_language: str = "English"
    created_at: str = ""
    updated_at: str = ""

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Preset":
        # Migrated DBs may not have output_language yet — fall back to English.
        keys = row.keys() if hasattr(row, "keys") else []
        out_lang = row["output_language"] if "output_language" in keys else "English"
        return cls(
            id=row["id"],
            name=row["name"],
            description=row["description"] or "",
            tickers=json.loads(row["tickers"]),
            selected_analysts=json.loads(row["selected_analysts"]),
            max_debate_rounds=row["max_debate_rounds"],
            max_risk_discuss_rounds=row["max_risk_discuss_rounds"],
            llm_provider=row["llm_provider"],
            backend_url=row["backend_url"],
            quick_think_llm=row["quick_think_llm"],
            deep_provider=row["deep_provider"],
            deep_backend_url=row["deep_backend_url"],
            deep_think_llm=row["deep_think_llm"],
            output_language=out_lang or "English",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def to_run_config(self, base_config: dict) -> dict:
        """Return a TradingAgentsGraph config dict by overlaying this preset's
        LLM-related fields on top of base_config (typically DEFAULT_CONFIG)."""
        c = dict(base_config)
        c["llm_provider"] = self.llm_provider
        c["backend_url"] = self.backend_url
        c["quick_think_llm"] = self.quick_think_llm
        c["deep_provider"] = self.deep_provider
        c["deep_backend_url"] = self.deep_backend_url
        c["deep_think_llm"] = self.deep_think_llm
        c["max_debate_rounds"] = self.max_debate_rounds
        c["max_risk_discuss_rounds"] = self.max_risk_discuss_rounds
        c["output_language"] = self.output_language
        return c


@dataclass
class Step:
    """One row of the analysis_steps table — a single agent's contribution
    (an analyst report, a debate turn, a manager verdict, etc.)."""
    id: int
    analysis_id: int
    step_order: int
    step_key: str
    role: str
    agent: str
    content: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Step":
        return cls(
            id=row["id"],
            analysis_id=row["analysis_id"],
            step_order=row["step_order"],
            step_key=row["step_key"],
            role=row["role"],
            agent=row["agent"],
            content=row["content"],
        )


def _explode_state(state: dict) -> list[tuple[str, str, str, str]]:
    """Turn the LangGraph final state into an ordered list of
    (step_key, role, agent, content) tuples — one per agent contribution.

    The framework duplicates the Research Manager's verdict into both
    investment_debate_state.judge_decision and state.investment_plan, and
    same for the Portfolio Manager. We skip a step if its content was already
    captured under a different key — keeps the steps view clean.
    """
    rows: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()

    def add(key: str, role: str, agent: str, content):
        if not content:
            return
        text = str(content).strip()
        if not text:
            return
        # Use first 200 chars as a dedupe signature — cheap and reliable
        # across the duplicate-by-storage-quirk we're avoiding.
        sig = text[:200]
        if sig in seen:
            return
        seen.add(sig)
        rows.append((key, role, agent, text))

    # Analysts
    add("market_report",       "analyst",   "Market Analyst",       state.get("market_report"))
    add("sentiment_report",    "analyst",   "Sentiment Analyst",    state.get("sentiment_report"))
    add("news_report",         "analyst",   "News Analyst",         state.get("news_report"))
    add("fundamentals_report", "analyst",   "Fundamentals Analyst", state.get("fundamentals_report"))
    # Bull/Bear debate + Research Manager
    idebate = state.get("investment_debate_state") or {}
    add("bull_history",   "researcher", "Bull Researcher",   idebate.get("bull_history"))
    add("bear_history",   "researcher", "Bear Researcher",   idebate.get("bear_history"))
    add("rm_verdict",     "manager",    "Research Manager",  idebate.get("judge_decision"))
    add("investment_plan","manager",    "Research Manager",  state.get("investment_plan"))
    # Trader
    add("trader_plan",   "trader",     "Trader",            state.get("trader_investment_decision"))
    # Risk debate
    rdebate = state.get("risk_debate_state") or {}
    add("risk_aggressive",   "risk", "Aggressive Analyst",   rdebate.get("aggressive_history"))
    add("risk_conservative", "risk", "Conservative Analyst", rdebate.get("conservative_history"))
    add("risk_neutral",      "risk", "Neutral Analyst",      rdebate.get("neutral_history"))
    add("risk_pm_verdict",   "pm",   "Portfolio Manager",    rdebate.get("judge_decision"))
    # Final
    add("final_decision",    "pm", "Portfolio Manager",      state.get("final_trade_decision"))

    return rows


@dataclass
class TickerGroup:
    """A reusable named list of tickers, decoupled from any LLM config.
    Use these to build watchlists you'll run against multiple presets
    (e.g. "BIST top 10", "AI plays", "Crypto majors")."""
    id: int | None
    name: str
    description: str
    tickers: list[str]
    created_at: str = ""
    updated_at: str = ""

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "TickerGroup":
        return cls(
            id=row["id"],
            name=row["name"],
            description=row["description"] or "",
            tickers=json.loads(row["tickers"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass
class Analysis:
    id: int
    ticker: str
    trade_date: str
    config_hash: str
    config_summary: dict
    decision: str | None
    action_verb: str | None
    final_state: dict
    duration_seconds: float | None
    estimated_cost_usd: float | None
    completed_at: str
    status: str = "completed"
    checkpoint_id: str | None = None
    token_usage: dict | None = None
    source: str = "ui"
    error_message: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Analysis":
        keys = row.keys() if hasattr(row, "keys") else []
        token_usage = None
        if "token_usage_json" in keys and row["token_usage_json"]:
            try:
                token_usage = json.loads(row["token_usage_json"])
            except json.JSONDecodeError:
                token_usage = None
        return cls(
            id=row["id"],
            ticker=row["ticker"],
            trade_date=row["trade_date"],
            config_hash=row["config_hash"],
            config_summary=json.loads(row["config_summary"]),
            decision=row["decision"],
            action_verb=row["action_verb"],
            final_state=json.loads(row["final_state_json"]),
            duration_seconds=row["duration_seconds"],
            estimated_cost_usd=row["estimated_cost_usd"],
            completed_at=row["completed_at"],
            status=row["status"] if "status" in keys else "completed",
            checkpoint_id=row["checkpoint_id"] if "checkpoint_id" in keys else None,
            token_usage=token_usage,
            source=row["source"] if "source" in keys else "ui",
            error_message=row["error_message"] if "error_message" in keys else None,
        )


@dataclass
class Schedule:
    """A cron-scheduled recurring analysis run.

    `ticker_group_id` is optional — when None, the preset's own tickers are used.
    `cron_expression` is a 5-field cron string (m h dom mon dow) parsed by
    APScheduler's CronTrigger.from_crontab.
    """
    id: int | None
    name: str
    preset_id: int
    ticker_group_id: int | None
    cron_expression: str
    enabled: bool = True
    last_run_at: str | None = None
    last_run_status: str | None = None
    next_run_at: str | None = None
    created_at: str = ""

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Schedule":
        return cls(
            id=row["id"],
            name=row["name"],
            preset_id=row["preset_id"],
            ticker_group_id=row["ticker_group_id"],
            cron_expression=row["cron_expression"],
            enabled=bool(row["enabled"]),
            last_run_at=row["last_run_at"],
            last_run_status=row["last_run_status"],
            next_run_at=row["next_run_at"],
            created_at=row["created_at"],
        )


def compute_config_hash(
    *, deep_think_llm: str, quick_think_llm: str,
    max_debate_rounds: int, max_risk_discuss_rounds: int,
    selected_analysts: Iterable[str],
    output_language: str = "English",
) -> str:
    """Stable hash of the fields that affect analysis output. Two configs that
    produce the same agents+models+rounds+language get the same hash → share
    cache. Different output language = different cache entry (the agents
    actually write in that language)."""
    payload = {
        "deep": deep_think_llm,
        "quick": quick_think_llm,
        "rounds": max_debate_rounds,
        "risk_rounds": max_risk_discuss_rounds,
        "analysts": sorted(selected_analysts),
        "lang": output_language or "English",
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


class Database:
    def __init__(self, path: Path | str = DEFAULT_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_default_preset_if_empty()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(_SCHEMA)
            self._migrate(c)

    def _migrate(self, c: sqlite3.Connection) -> None:
        """Idempotent column additions for older DBs that pre-date a schema
        change. SQLite treats `ADD COLUMN IF NOT EXISTS` cases by raising
        OperationalError when the column already exists — we swallow that."""
        for sql in [
            "ALTER TABLE presets   ADD COLUMN output_language TEXT NOT NULL DEFAULT 'English'",
            "ALTER TABLE analyses  ADD COLUMN status           TEXT NOT NULL DEFAULT 'completed'",
            "ALTER TABLE analyses  ADD COLUMN checkpoint_id    TEXT",
            "ALTER TABLE analyses  ADD COLUMN token_usage_json TEXT",
            "ALTER TABLE analyses  ADD COLUMN source           TEXT NOT NULL DEFAULT 'ui'",
            "ALTER TABLE analyses  ADD COLUMN error_message    TEXT",
        ]:
            try:
                c.execute(sql)
            except sqlite3.OperationalError as e:
                if "duplicate column" not in str(e).lower():
                    raise

    def _seed_default_preset_if_empty(self) -> None:
        """Idempotently install starter presets the user can pick from the
        sidebar. Each preset is only created if no row with that name exists,
        so existing users picking up new starter presets after upgrade is
        automatic, and editing a preset doesn't get overwritten on restart."""
        starters = [
            Preset(
                id=None,
                name="Default (Hybrid)",
                description="Local Ollama quick + DeepInfra deep. Free quick role, ~$0.006/run for deep.",
                tickers=["NVDA", "BTC-USD", "SOL-USD", "BZ=F", "GC=F", "SI=F"],
                selected_analysts=["market", "social", "news", "fundamentals"],
                max_debate_rounds=1,
                max_risk_discuss_rounds=1,
                llm_provider="ollama",
                backend_url="http://localhost:11434/v1",
                quick_think_llm="qwen3:14b",
                deep_provider="openai",
                deep_backend_url="https://api.deepinfra.com/v1/openai",
                deep_think_llm="google/gemma-4-31B-it",
            ),
            # All-cloud preset for users without a local GPU (or who just want
            # the run done in 2-5 min instead of 8-12 min). Tuned for
            # quality+cost: Qwen3-235B MoE (3B active) for the high-volume
            # quick role at $0.071/$0.10 per M tokens with native function
            # calling, and Gemma 4 31B for the two deep calls — same model
            # the Hybrid preset uses on the deep side, so cache entries with
            # matching deep model + matching analysts but different quick
            # model do NOT collide (config_hash includes both).
            # Estimated cost per ticker run: ~$0.013.
            Preset(
                id=None,
                name="All-DeepInfra (Cloud)",
                description=(
                    "Every LLM call routed to DeepInfra. Quick: Qwen3-235B-A22B-Instruct "
                    "(MoE, 22B active, fast tool calling, $0.071/$0.10 per M). "
                    "Deep: Qwen3-Max-Thinking (flagship reasoning, explicit thinking "
                    "mode, $1.20/$6.00 per M). ~$0.078 per ticker — premium quality "
                    "on the two most consequential decisions per run."
                ),
                tickers=["NVDA", "BTC-USD", "SOL-USD", "BZ=F", "GC=F", "SI=F"],
                selected_analysts=["market", "social", "news", "fundamentals"],
                max_debate_rounds=1,
                max_risk_discuss_rounds=1,
                llm_provider="openai",   # routes to DeepInfra via backend_url
                backend_url="https://api.deepinfra.com/v1/openai",
                quick_think_llm="Qwen/Qwen3-235B-A22B-Instruct-2507",
                deep_provider=None,      # inherits llm_provider/backend_url
                deep_backend_url=None,
                deep_think_llm="Qwen/Qwen3-Max-Thinking",
            ),
        ]
        for s in starters:
            if self.get_preset_by_name(s.name) is None:
                self.upsert_preset(s)

    # ---------- Presets ----------
    def list_presets(self) -> list[Preset]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM presets ORDER BY name").fetchall()
        return [Preset.from_row(r) for r in rows]

    def get_preset(self, preset_id: int) -> Preset | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM presets WHERE id = ?", (preset_id,)).fetchone()
        return Preset.from_row(row) if row else None

    def get_preset_by_name(self, name: str) -> Preset | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM presets WHERE name = ?", (name,)).fetchone()
        return Preset.from_row(row) if row else None

    def upsert_preset(self, preset: Preset) -> int:
        now = datetime.utcnow().isoformat(timespec="seconds")
        with self._conn() as c:
            if preset.id is None:
                cur = c.execute("""
                    INSERT INTO presets
                    (name, description, tickers, selected_analysts,
                     max_debate_rounds, max_risk_discuss_rounds,
                     llm_provider, backend_url, quick_think_llm,
                     deep_provider, deep_backend_url, deep_think_llm,
                     output_language, created_at, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    preset.name, preset.description,
                    json.dumps(preset.tickers), json.dumps(preset.selected_analysts),
                    preset.max_debate_rounds, preset.max_risk_discuss_rounds,
                    preset.llm_provider, preset.backend_url, preset.quick_think_llm,
                    preset.deep_provider, preset.deep_backend_url, preset.deep_think_llm,
                    preset.output_language or "English", now, now,
                ))
                return cur.lastrowid
            c.execute("""
                UPDATE presets
                SET name=?, description=?, tickers=?, selected_analysts=?,
                    max_debate_rounds=?, max_risk_discuss_rounds=?,
                    llm_provider=?, backend_url=?, quick_think_llm=?,
                    deep_provider=?, deep_backend_url=?, deep_think_llm=?,
                    output_language=?, updated_at=?
                WHERE id=?
            """, (
                preset.name, preset.description,
                json.dumps(preset.tickers), json.dumps(preset.selected_analysts),
                preset.max_debate_rounds, preset.max_risk_discuss_rounds,
                preset.llm_provider, preset.backend_url, preset.quick_think_llm,
                preset.deep_provider, preset.deep_backend_url, preset.deep_think_llm,
                preset.output_language or "English", now, preset.id,
            ))
            return preset.id

    def delete_preset(self, preset_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM presets WHERE id = ?", (preset_id,))

    # ---------- Analyses (cache) ----------
    def get_cached_analysis(self, ticker: str, trade_date: str, config_hash: str) -> Analysis | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM analyses WHERE ticker=? AND trade_date=? AND config_hash=?",
                (ticker, trade_date, config_hash),
            ).fetchone()
        return Analysis.from_row(row) if row else None

    def store_analysis(
        self, *, ticker: str, trade_date: str, config_hash: str,
        config_summary: dict, decision: str | None, action_verb: str | None,
        final_state: dict, duration_seconds: float | None, estimated_cost_usd: float | None,
        status: str = "completed",
        checkpoint_id: str | None = None,
        token_usage: dict | None = None,
        source: str = "ui",
        error_message: str | None = None,
    ) -> int:
        with self._conn() as c:
            cur = c.execute("""
                INSERT OR REPLACE INTO analyses
                (ticker, trade_date, config_hash, config_summary, decision, action_verb,
                 final_state_json, duration_seconds, estimated_cost_usd, completed_at,
                 status, checkpoint_id, token_usage_json, source, error_message)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                ticker, trade_date, config_hash,
                json.dumps(config_summary, sort_keys=True),
                decision, action_verb,
                json.dumps(final_state),
                duration_seconds, estimated_cost_usd,
                datetime.utcnow().isoformat(timespec="seconds"),
                status, checkpoint_id,
                json.dumps(token_usage) if token_usage else None,
                source, error_message,
            ))
            analysis_id = cur.lastrowid
            # Replace any existing step rows (in case this is an update).
            c.execute("DELETE FROM analysis_steps WHERE analysis_id = ?", (analysis_id,))
            for order, (key, role, agent, content) in enumerate(_explode_state(final_state)):
                c.execute(
                    "INSERT INTO analysis_steps"
                    " (analysis_id, step_order, step_key, role, agent, content)"
                    " VALUES (?,?,?,?,?,?)",
                    (analysis_id, order, key, role, agent, content),
                )
            return analysis_id

    def get_analysis(self, analysis_id: int) -> Analysis | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        return Analysis.from_row(row) if row else None

    def list_steps(self, analysis_id: int) -> list["Step"]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM analysis_steps WHERE analysis_id = ? ORDER BY step_order",
                (analysis_id,),
            ).fetchall()
        return [Step.from_row(r) for r in rows]

    def list_analyses(self, *, limit: int = 200, ticker: str | None = None) -> list[Analysis]:
        sql = "SELECT * FROM analyses"
        args: tuple[Any, ...] = ()
        if ticker:
            sql += " WHERE ticker = ?"
            args = (ticker,)
        sql += " ORDER BY completed_at DESC LIMIT ?"
        args = args + (limit,)
        with self._conn() as c:
            rows = c.execute(sql, args).fetchall()
        return [Analysis.from_row(r) for r in rows]

    def delete_analysis(self, analysis_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))

    # ---------- Ticker groups (reusable named ticker lists) ----------
    def list_ticker_groups(self) -> list[TickerGroup]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM ticker_groups ORDER BY name").fetchall()
        return [TickerGroup.from_row(r) for r in rows]

    def get_ticker_group(self, group_id: int) -> TickerGroup | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM ticker_groups WHERE id = ?", (group_id,)).fetchone()
        return TickerGroup.from_row(row) if row else None

    def get_ticker_group_by_name(self, name: str) -> TickerGroup | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM ticker_groups WHERE name = ?", (name,)).fetchone()
        return TickerGroup.from_row(row) if row else None

    def upsert_ticker_group(self, group: TickerGroup) -> int:
        now = datetime.utcnow().isoformat(timespec="seconds")
        with self._conn() as c:
            if group.id is None:
                cur = c.execute(
                    "INSERT INTO ticker_groups (name, description, tickers, created_at, updated_at)"
                    " VALUES (?,?,?,?,?)",
                    (group.name, group.description, json.dumps(group.tickers), now, now),
                )
                return cur.lastrowid
            c.execute(
                "UPDATE ticker_groups SET name=?, description=?, tickers=?, updated_at=? WHERE id=?",
                (group.name, group.description, json.dumps(group.tickers), now, group.id),
            )
            return group.id

    def delete_ticker_group(self, group_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM ticker_groups WHERE id = ?", (group_id,))

    # ---------- Schedules (cron-recurring runs) ----------
    def list_schedules(self) -> list[Schedule]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM schedules ORDER BY name").fetchall()
        return [Schedule.from_row(r) for r in rows]

    def get_schedule(self, schedule_id: int) -> Schedule | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
        return Schedule.from_row(row) if row else None

    def upsert_schedule(self, schedule: Schedule) -> int:
        now = datetime.utcnow().isoformat(timespec="seconds")
        with self._conn() as c:
            if schedule.id is None:
                cur = c.execute("""
                    INSERT INTO schedules
                    (name, preset_id, ticker_group_id, cron_expression, enabled,
                     last_run_at, last_run_status, next_run_at, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?)
                """, (
                    schedule.name, schedule.preset_id, schedule.ticker_group_id,
                    schedule.cron_expression, int(schedule.enabled),
                    schedule.last_run_at, schedule.last_run_status,
                    schedule.next_run_at, now,
                ))
                return cur.lastrowid
            c.execute("""
                UPDATE schedules
                SET name=?, preset_id=?, ticker_group_id=?, cron_expression=?, enabled=?,
                    last_run_at=?, last_run_status=?, next_run_at=?
                WHERE id=?
            """, (
                schedule.name, schedule.preset_id, schedule.ticker_group_id,
                schedule.cron_expression, int(schedule.enabled),
                schedule.last_run_at, schedule.last_run_status,
                schedule.next_run_at, schedule.id,
            ))
            return schedule.id

    def delete_schedule(self, schedule_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,))

    def update_schedule_run_state(
        self, schedule_id: int, *, last_run_at: str, last_run_status: str,
        next_run_at: str | None,
    ) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE schedules SET last_run_at=?, last_run_status=?, next_run_at=?"
                " WHERE id=?",
                (last_run_at, last_run_status, next_run_at, schedule_id),
            )

    def stats(self) -> dict:
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            cost = c.execute("SELECT COALESCE(SUM(estimated_cost_usd),0) FROM analyses").fetchone()[0]
            by_action = c.execute(
                "SELECT action_verb, COUNT(*) FROM analyses GROUP BY action_verb"
            ).fetchall()
        return {
            "total_runs": total,
            "total_cost_usd": float(cost),
            "by_action": {(r[0] or "UNKNOWN"): r[1] for r in by_action},
        }
