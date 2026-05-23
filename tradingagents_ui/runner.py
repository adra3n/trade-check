"""Cache-aware wrapper around TradingAgentsGraph.

Looks up (ticker, trade_date, config_hash) in SQLite before invoking the LLM
graph. On miss, runs the graph and stores the full final state + extracted
decision back into the DB.

Cost estimation is rough: we model the deep model's prompt/output tokens at
fixed per-call averages × the configured deep model's published rate. Local
quick calls are treated as free. Override `cost_estimator` if you need
real-time pricing fidelity.
"""
from __future__ import annotations

import os
import re
import time
from typing import Callable

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.graph.trading_graph import TradingAgentsGraph

from .db import Analysis, Database, Preset, compute_config_hash
from .progress import LangChainProgressCallback, ProgressTracker


# Per-million-token rates for the deep models we care about, USD.
# Used only for the rough cost estimate stored alongside each analysis;
# DeepInfra also reports actual cost in API responses but we don't capture
# those per-call here. Add to this map as you adopt new models.
DEEP_MODEL_RATES: dict[str, tuple[float, float]] = {
    "google/gemma-4-31B-it":                   (0.13, 0.38),
    "google/gemma-4-26B-A4B-it":               (0.08, 0.16),
    "google/gemini-3-flash-preview":           (0.50, 3.00),
    "deepseek-ai/DeepSeek-V3.2":               (0.26, 0.38),
    "deepseek-ai/DeepSeek-V3.1-Terminus":      (0.26, 0.38),
    "Qwen/Qwen3-Max-Thinking":                 (1.20, 6.00),
    "Qwen/Qwen3-Max":                          (1.20, 6.00),
    "Qwen/Qwen3-235B-A22B-Instruct-2507":      (0.071, 0.10),
    "Qwen/Qwen3-235B-A22B-Thinking-2507":      (0.071, 0.10),
    "Qwen/Qwen3-Next-80B-A3B-Instruct":        (0.09, 1.10),
    "Qwen/Qwen3.6-35B-A3B":                    (0.19, 1.00),
}

# Average tokens per deep call for this framework, derived from a real run.
# Two deep calls per ticker (Research Manager + Portfolio Manager).
_DEEP_AVG_INPUT_TOKENS = 12_000
_DEEP_AVG_OUTPUT_TOKENS = 3_500
_DEEP_CALLS_PER_RUN = 2

# Aggregate per-ticker tokens across the ~12 quick-role calls (4 analysts +
# bull/bear + trader + 3 risk debaters + reflector + signal processor).
# Numbers from the same NVDA run used to calibrate the deep estimate.
_QUICK_AVG_TOTAL_INPUT_TOKENS = 70_000
_QUICK_AVG_TOTAL_OUTPUT_TOKENS = 20_000


def _model_cost(model: str | None, in_tokens: int, out_tokens: int) -> float:
    """Returns USD cost given a known model + token counts. Models not in the
    rate table cost nothing (assumed local/Ollama or unmapped)."""
    if not model:
        return 0.0
    rates = DEEP_MODEL_RATES.get(model)
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    return in_tokens / 1_000_000 * in_rate + out_tokens / 1_000_000 * out_rate


def estimate_cost(deep_model: str | None, quick_model: str | None = None) -> float:
    """Rough USD cost per ticker run. Sums deep + quick contributions; either
    can be local (omitted from the rate table → $0) or cloud (in the table)."""
    deep_cost = _model_cost(
        deep_model,
        _DEEP_CALLS_PER_RUN * _DEEP_AVG_INPUT_TOKENS,
        _DEEP_CALLS_PER_RUN * _DEEP_AVG_OUTPUT_TOKENS,
    )
    quick_cost = _model_cost(
        quick_model, _QUICK_AVG_TOTAL_INPUT_TOKENS, _QUICK_AVG_TOTAL_OUTPUT_TOKENS,
    )
    return round(deep_cost + quick_cost, 6)


_ACTION_PATTERN = re.compile(
    r"\b(STRONG\s*BUY|STRONG\s*SELL|OVERWEIGHT|UNDERWEIGHT|BUY|SELL|HOLD|NEUTRAL)\b",
    re.IGNORECASE,
)


# Map rating → (display_label, plain-English meaning, color band).
# The `band` is one of "bullish" / "neutral" / "bearish" — used by the UI
# to colour-code badges consistently.
RATING_INFO: dict[str, tuple[str, str, str]] = {
    "STRONG BUY":   ("Strong Buy",   "Maximum conviction long; take a meaningfully oversized position.",            "bullish"),
    "OVERWEIGHT":   ("Overweight",   "Bullish — hold MORE of this asset than its benchmark weight.",                "bullish"),
    "BUY":          ("Buy",          "Bullish — accumulate or initiate a long position.",                           "bullish"),
    "HOLD":         ("Hold",         "No directional view — keep current position size.",                            "neutral"),
    "NEUTRAL":      ("Neutral",      "Equal-weight to benchmark; no strong opinion.",                               "neutral"),
    "UNDERWEIGHT":  ("Underweight",  "Bearish — hold LESS of this asset than its benchmark weight.",                "bearish"),
    "SELL":         ("Sell",         "Bearish — reduce or close the position.",                                     "bearish"),
    "STRONG SELL":  ("Strong Sell",  "Maximum conviction short; aggressively reduce or initiate a short.",          "bearish"),
}


def rating_explain(action_verb: str | None, lang: str = "en") -> tuple[str, str, str]:
    """Return (label, description, band) localized to ``lang`` (en/tr).
    Falls back gracefully when the verb isn't one of the known ratings.
    Whitespace is normalised so 'STRONG  BUY' resolves the same as 'STRONG BUY'."""
    # Imported here to avoid a top-level cycle (i18n imports nothing from
    # runner; runner only borrows the TR rating table when actually asked).
    from .i18n import RATINGS_TR

    if not action_verb:
        empty_msg = ("Karardan derecelendirme çıkarılamadı."
                     if lang == "tr"
                     else "No rating extracted from the decision text.")
        return ("—", empty_msg, "neutral")
    key = re.sub(r"\s+", " ", action_verb.upper()).strip()
    table = RATINGS_TR if lang == "tr" else RATING_INFO
    info = table.get(key)
    if info:
        return info
    fallback_msg = ("Standart dışı derecelendirme — aşağıdaki PM gerekçesine bak."
                    if lang == "tr"
                    else "Non-standard rating — see the full PM rationale below.")
    return (action_verb, fallback_msg, "neutral")


def _sanitize_state(final_state: dict) -> dict:
    """Pull a JSON-serializable subset of the LangGraph final state.

    The fresh state returned by ``propagate()`` carries a ``messages`` list of
    langchain ``HumanMessage`` / ``AIMessage`` objects which fail json.dumps.
    We mirror the textual subset that ``TradingAgentsGraph._log_state`` writes
    to disk, including its key rename of ``trader_investment_plan`` →
    ``trader_investment_decision`` so existing on-disk JSON and freshly-stored
    rows share the same shape (and ``_explode_state`` can read both).
    """
    idebate = final_state.get("investment_debate_state") or {}
    rdebate = final_state.get("risk_debate_state") or {}
    return {
        "company_of_interest":   final_state.get("company_of_interest"),
        "trade_date":            final_state.get("trade_date"),
        "market_report":         final_state.get("market_report"),
        "sentiment_report":      final_state.get("sentiment_report"),
        "news_report":           final_state.get("news_report"),
        "fundamentals_report":   final_state.get("fundamentals_report"),
        "investment_debate_state": {
            "bull_history":     idebate.get("bull_history"),
            "bear_history":     idebate.get("bear_history"),
            "history":          idebate.get("history"),
            "current_response": idebate.get("current_response"),
            "judge_decision":   idebate.get("judge_decision"),
        },
        "trader_investment_decision": final_state.get("trader_investment_plan"),
        "risk_debate_state": {
            "aggressive_history":   rdebate.get("aggressive_history"),
            "conservative_history": rdebate.get("conservative_history"),
            "neutral_history":      rdebate.get("neutral_history"),
            "history":              rdebate.get("history"),
            "judge_decision":       rdebate.get("judge_decision"),
        },
        "investment_plan":       final_state.get("investment_plan"),
        "final_trade_decision":  final_state.get("final_trade_decision"),
    }


def extract_action_verb(decision_text: str | None) -> str | None:
    if not decision_text:
        return None
    m = _ACTION_PATTERN.search(decision_text)
    if not m:
        return None
    # Collapse the \s* in 'STRONG\s*BUY' so we always store 'STRONG BUY' uniformly.
    return re.sub(r"\s+", " ", m.group(0).upper()).strip()


def _ensure_deepinfra_key_env() -> None:
    """Mirror DEEPINFRA_API_KEY → OPENAI_API_KEY so langchain-openai picks it up
    when routing to DeepInfra via the openai-compatible client."""
    if not os.environ.get("OPENAI_API_KEY"):
        di = os.environ.get("DEEPINFRA_API_KEY")
        if di:
            os.environ["OPENAI_API_KEY"] = di


class GraphPool:
    """Caches TradingAgentsGraph instances by the fields that affect graph
    construction (analyst set, debate rounds, model+endpoint config).

    We deliberately do NOT key on preset.id — debate rounds are baked into the
    compiled graph at construction time, so two presets differing only on
    debate count must produce different graph instances. Conversely, two
    presets that happen to share all relevant fields can safely share a graph.
    """
    def __init__(self):
        self._cache: dict[tuple, TradingAgentsGraph] = {}

    def _key(self, preset: Preset, analyst_set: list[str]) -> tuple:
        return (
            tuple(sorted(analyst_set)),
            preset.max_debate_rounds,
            preset.max_risk_discuss_rounds,
            preset.llm_provider, preset.backend_url, preset.quick_think_llm,
            preset.deep_provider, preset.deep_backend_url, preset.deep_think_llm,
            preset.output_language or "English",
        )

    def get(self, preset: Preset, analyst_set: list[str]) -> TradingAgentsGraph:
        _ensure_deepinfra_key_env()
        key = self._key(preset, analyst_set)
        g = self._cache.get(key)
        if g is None:
            cfg = preset.to_run_config(DEFAULT_CONFIG)
            g = TradingAgentsGraph(
                debug=False, config=cfg, selected_analysts=list(analyst_set),
            )
            self._cache[key] = g
        return g

    def clear(self) -> None:
        self._cache.clear()


# A ticker is treated as "fundamentals-capable" only if it's a stock or
# equity-style symbol. Crypto pairs (FOO-USD), futures (XX=F), FX (=X) and
# index symbols (^...) skip the fundamentals analyst because Yahoo doesn't
# return balance sheets for those instrument types.
_NO_FUNDAMENTALS_PATTERNS = (
    "-USD",   # crypto pairs
    "=F",     # futures
    "=X",     # FX
)


def analyst_set_for_ticker(ticker: str, base_set: list[str]) -> list[str]:
    """Drop 'fundamentals' from base_set when ticker is a non-equity instrument."""
    if "fundamentals" not in base_set:
        return list(base_set)
    if any(p in ticker for p in _NO_FUNDAMENTALS_PATTERNS) or ticker.startswith("^"):
        return [a for a in base_set if a != "fundamentals"]
    return list(base_set)


def _do_run_and_store(
    *, db: Database, graph: TradingAgentsGraph, preset: Preset,
    ticker: str, trade_date: str, config_hash: str, analyst_set: list[str],
    source: str = "ui",
    token_usage_provider: Callable[[], dict | None] | None = None,
) -> Analysis:
    """Execute the graph and persist the result. Shared between
    run_or_cached (uses pooled graph, no progress) and run_with_progress
    (uses fresh graph with a callback).

    On exception, a stub Analysis row is written with status='failed' so the
    History page can offer a Resume button. The framework's checkpointer
    (when ``checkpoint_enabled`` is set in the graph config) persists the
    partial state to ``~/.trade-check/cache/checkpoints/<TICKER>.db`` — calling
    propagate() again with the same ticker+date picks up where it left off.
    """
    config_summary = {
        "deep_model": preset.deep_think_llm,
        "quick_model": preset.quick_think_llm,
        "deep_provider": preset.deep_provider or preset.llm_provider,
        "quick_provider": preset.llm_provider,
        "analysts": analyst_set,
        "max_debate_rounds": preset.max_debate_rounds,
        "max_risk_discuss_rounds": preset.max_risk_discuss_rounds,
    }

    started = time.time()
    try:
        raw_state, decision_signal = graph.propagate(ticker, trade_date)
    except Exception as exc:  # noqa: BLE001 — we want to record any crash for resume
        duration = time.time() - started
        token_usage = token_usage_provider() if token_usage_provider else None
        db.store_analysis(
            ticker=ticker, trade_date=trade_date, config_hash=config_hash,
            config_summary=config_summary,
            decision=None, action_verb=None,
            final_state={},
            duration_seconds=duration,
            estimated_cost_usd=estimate_cost(preset.deep_think_llm, preset.quick_think_llm),
            status="failed",
            checkpoint_id=f"{ticker}:{trade_date}",
            token_usage=token_usage,
            source=source,
            error_message=f"{type(exc).__name__}: {exc}",
        )
        raise

    duration = time.time() - started
    final_state = _sanitize_state(raw_state)
    decision_text = final_state.get("final_trade_decision") or decision_signal
    action_verb = extract_action_verb(decision_signal) or extract_action_verb(decision_text)
    token_usage = token_usage_provider() if token_usage_provider else None

    db.store_analysis(
        ticker=ticker, trade_date=trade_date, config_hash=config_hash,
        config_summary=config_summary,
        decision=decision_text, action_verb=action_verb,
        final_state=final_state, duration_seconds=duration,
        estimated_cost_usd=estimate_cost(preset.deep_think_llm, preset.quick_think_llm),
        status="completed",
        checkpoint_id=None,
        token_usage=token_usage,
        source=source,
    )
    # Re-fetch so we return the row with its DB-assigned id (used by the
    # History page to load steps and render the report).
    return db.get_cached_analysis(ticker, trade_date, config_hash)  # type: ignore[return-value]


def run_or_cached(
    *, db: Database, pool: GraphPool, preset: Preset, ticker: str, trade_date: str,
    force: bool = False, on_status: Callable[[str], None] | None = None,
) -> tuple[Analysis, bool]:
    """Return (analysis, was_cache_hit). Runs the graph on cache miss."""
    # Normalise the ticker (URL-decode, strip) so '^GSPC' and '%5EGSPC' hit
    # the same cache entry, and so we fail fast at runner-entry on invalid
    # input rather than partway through the graph.
    ticker = safe_ticker_component(ticker)
    analyst_set = analyst_set_for_ticker(ticker, preset.selected_analysts)
    config_hash = compute_config_hash(
        deep_think_llm=preset.deep_think_llm,
        quick_think_llm=preset.quick_think_llm,
        max_debate_rounds=preset.max_debate_rounds,
        max_risk_discuss_rounds=preset.max_risk_discuss_rounds,
        selected_analysts=analyst_set,
        output_language=preset.output_language,
    )
    if not force:
        cached = db.get_cached_analysis(ticker, trade_date, config_hash)
        if cached is not None:
            if on_status:
                on_status(f"cache hit for {ticker}")
            return cached, True
    if on_status:
        on_status(f"running {ticker} (no cache)")
    graph = pool.get(preset, analyst_set)
    return _do_run_and_store(
        db=db, graph=graph, preset=preset, ticker=ticker,
        trade_date=trade_date, config_hash=config_hash, analyst_set=analyst_set,
    ), False


def reprocess_cache(db: Database) -> dict[str, int]:
    """Re-apply the latest sanitization, action-verb regex, dedupe logic and
    cost estimator to every cached analysis row.

    Useful after the runner / extractor / cost rules have evolved — e.g. when
    fixing a regex priority bug that was misclassifying STRONG BUY as BUY,
    or when the analysis_steps schema is added after the row was first stored.
    Returns a small summary dict with counts for the UI to show.
    """
    summary = {"total": 0, "action_changed": 0, "cost_changed": 0,
               "steps_rebuilt": 0, "state_renamed": 0}
    for a in db.list_analyses(limit=10_000):
        summary["total"] += 1
        # Sanitize again — handles old rows that still hold raw langchain
        # state (with `trader_investment_plan` key or messages list).
        before = a.final_state
        sanitized = _sanitize_state(before)
        if sanitized != before:
            summary["state_renamed"] += 1

        # Re-extract action verb with current regex priority.
        new_decision = sanitized.get("final_trade_decision") or a.decision
        new_verb = extract_action_verb(new_decision) or a.action_verb
        if new_verb != a.action_verb:
            summary["action_changed"] += 1

        # Recompute cost with current rates and combined deep+quick model.
        cs = a.config_summary or {}
        new_cost = estimate_cost(cs.get("deep_model"), cs.get("quick_model"))
        if abs((new_cost or 0) - (a.estimated_cost_usd or 0)) > 1e-9:
            summary["cost_changed"] += 1

        # store_analysis() will re-explode steps with current dedupe rules.
        db.store_analysis(
            ticker=a.ticker, trade_date=a.trade_date, config_hash=a.config_hash,
            config_summary=cs,
            decision=new_decision, action_verb=new_verb,
            final_state=sanitized,
            duration_seconds=a.duration_seconds,
            estimated_cost_usd=new_cost,
        )
        summary["steps_rebuilt"] += 1
    return summary


def run_with_progress(
    *, db: Database, preset: Preset, ticker: str, trade_date: str,
    force: bool = False, tracker: ProgressTracker | None = None,
    enable_checkpoint: bool = True, source: str = "ui",
) -> tuple[Analysis, bool]:
    """Same contract as run_or_cached but builds a fresh graph wired with a
    LangChainProgressCallback bound to ``tracker``. Cache hits short-circuit
    without graph construction (no events fire). The fresh graph costs ~2 s
    of construction overhead — negligible vs a 7-12 min run.

    When ``enable_checkpoint`` is True (default), partial state is persisted
    after each node so a crashed run can resume via ``resume_analysis()``.
    """
    ticker = safe_ticker_component(ticker)
    analyst_set = analyst_set_for_ticker(ticker, preset.selected_analysts)
    config_hash = compute_config_hash(
        deep_think_llm=preset.deep_think_llm,
        quick_think_llm=preset.quick_think_llm,
        max_debate_rounds=preset.max_debate_rounds,
        max_risk_discuss_rounds=preset.max_risk_discuss_rounds,
        selected_analysts=analyst_set,
        output_language=preset.output_language,
    )

    if not force:
        cached = db.get_cached_analysis(ticker, trade_date, config_hash)
        if cached is not None and cached.status == "completed":
            return cached, True

    _ensure_deepinfra_key_env()
    callback = LangChainProgressCallback(tracker) if tracker is not None else None
    callbacks = [callback] if callback else []
    run_config = preset.to_run_config(DEFAULT_CONFIG)
    if enable_checkpoint:
        run_config["checkpoint_enabled"] = True
    graph = TradingAgentsGraph(
        debug=False,
        config=run_config,
        selected_analysts=list(analyst_set),
        callbacks=callbacks,
    )
    return _do_run_and_store(
        db=db, graph=graph, preset=preset, ticker=ticker,
        trade_date=trade_date, config_hash=config_hash, analyst_set=analyst_set,
        source=source,
        token_usage_provider=(callback.token_usage_snapshot if callback else None),
    ), False


def resume_analysis(
    *, db: Database, preset: Preset, analysis_id: int,
    tracker: ProgressTracker | None = None,
) -> Analysis:
    """Resume a previously-failed analysis row by re-invoking the graph.

    The framework's per-ticker SqliteSaver picks up at the last successful
    node automatically — no manual state replay needed here. The original row
    is replaced (UNIQUE (ticker, trade_date, config_hash) ON CONFLICT REPLACE).
    """
    row = db.get_analysis(analysis_id)
    if row is None:
        raise ValueError(f"No analysis row #{analysis_id}")
    if row.status == "completed":
        return row
    analysis, _ = run_with_progress(
        db=db, preset=preset, ticker=row.ticker, trade_date=row.trade_date,
        force=True, tracker=tracker, enable_checkpoint=True, source=row.source,
    )
    return analysis
