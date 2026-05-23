"""Live progress tracking for a TradingAgents run.

A ``ProgressTracker`` accumulates events emitted by a ``LangChainProgressCallback``
hooked into the graph's LLM and tool clients. The Streamlit dashboard creates a
tracker per ticker, runs ``propagate()`` in a background thread, and polls
``snapshot()`` to render which agent / model / tool is currently active.

Concurrency: the callback fires from the LangGraph executor's thread while the
main Streamlit thread polls. All shared state mutation goes through a single
``threading.Lock`` and ``snapshot()`` returns shallow copies so the UI side
never observes a partially-updated state.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage


@dataclass
class ProgressEvent:
    ts: float            # Unix seconds — for elapsed-time display.
    kind: str            # "chain" | "llm" | "tool"
    phase: str           # "start" | "end" | "error"
    name: str            # node name / model name / tool name
    detail: str = ""     # short context (e.g. tool input)


def _serialized_name(serialized: dict | None, fallback: str) -> str:
    """LangChain's `serialized` dict varies by callback type. Try the most
    informative field, fall back to the last id segment, then to a default."""
    if not serialized:
        return fallback
    for key in ("name", "id", "kwargs"):
        v = serialized.get(key)
        if isinstance(v, str) and v:
            return v
        if isinstance(v, list) and v:
            return str(v[-1])
        if isinstance(v, dict):
            mn = v.get("model") or v.get("model_name")
            if mn:
                return str(mn)
    return fallback


class ProgressTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[ProgressEvent] = []
        self._chain_stack: list[str] = []
        self._llm_stack: list[str] = []
        self._tool_stack: list[str] = []
        self._llm_count = 0
        self._tool_count = 0
        self._tokens_in = 0
        self._tokens_out = 0
        self._started_ts = time.time()

    def record(self, evt: ProgressEvent) -> None:
        with self._lock:
            self._events.append(evt)
            stack = (
                self._chain_stack if evt.kind == "chain"
                else self._llm_stack if evt.kind == "llm"
                else self._tool_stack
            )
            if evt.phase == "start":
                stack.append(evt.name)
                if evt.kind == "llm":
                    self._llm_count += 1
                elif evt.kind == "tool":
                    self._tool_count += 1
            elif evt.phase in ("end", "error"):
                # Pop the matching name if present; otherwise no-op (out-of-order
                # events from concurrent runs shouldn't happen with our setup but
                # we tolerate them rather than raise).
                if evt.name in stack:
                    stack.remove(evt.name)
                elif stack:
                    stack.pop()

    def add_tokens(self, *, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self._tokens_in += input_tokens
            self._tokens_out += output_tokens

    def token_snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "input_tokens":  self._tokens_in,
                "output_tokens": self._tokens_out,
                "total_tokens":  self._tokens_in + self._tokens_out,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "started_ts": self._started_ts,
                "current_chain": self._chain_stack[-1] if self._chain_stack else None,
                "current_llm":   self._llm_stack[-1] if self._llm_stack else None,
                "current_tool":  self._tool_stack[-1] if self._tool_stack else None,
                "events":        list(self._events[-50:]),
                "llm_calls":     self._llm_count,
                "tool_calls":    self._tool_count,
                "tokens_in":     self._tokens_in,
                "tokens_out":    self._tokens_out,
                "total_tokens":  self._tokens_in + self._tokens_out,
            }


class LangChainProgressCallback(BaseCallbackHandler):
    """Hooks chain / LLM / tool start-end events into a ProgressTracker.

    LangChain's *_end / *_error callbacks don't reliably pass the agent name,
    only a run_id matching the start event. We keep a per-callback dict
    {run_id: name} so end events can be reported with the right name.
    """
    def __init__(self, tracker: ProgressTracker):
        super().__init__()
        self.tracker = tracker
        self._chain_names: dict[Any, str] = {}
        self._llm_names: dict[Any, str] = {}
        self._tool_names: dict[Any, str] = {}

    def _resolve_name(self, store: dict, run_id, kwargs: dict, fallback: str) -> str:
        if run_id is not None and run_id in store:
            return store.pop(run_id)
        return kwargs.get("name") or fallback

    # --- chains (LangGraph nodes) ---
    def on_chain_start(self, serialized, inputs, *, run_id=None, **kwargs):
        name = _serialized_name(serialized, fallback=kwargs.get("name") or "(chain)")
        if run_id is not None:
            self._chain_names[run_id] = name
        self.tracker.record(ProgressEvent(time.time(), "chain", "start", name))

    def on_chain_end(self, outputs, *, run_id=None, **kwargs):
        name = self._resolve_name(self._chain_names, run_id, kwargs, "(chain)")
        self.tracker.record(ProgressEvent(time.time(), "chain", "end", name))

    def on_chain_error(self, error, *, run_id=None, **kwargs):
        name = self._resolve_name(self._chain_names, run_id, kwargs, "(chain)")
        self.tracker.record(ProgressEvent(time.time(), "chain", "error", name, str(error)[:120]))

    # --- LLMs ---
    def on_llm_start(self, serialized, prompts, *, run_id=None, **kwargs):
        name = _serialized_name(serialized, fallback=kwargs.get("name") or "(llm)")
        if run_id is not None:
            self._llm_names[run_id] = name
        self.tracker.record(ProgressEvent(time.time(), "llm", "start", name))

    def on_chat_model_start(self, serialized, messages, *, run_id=None, **kwargs):
        # Chat models go through this hook instead of on_llm_start.
        self.on_llm_start(serialized, prompts=None, run_id=run_id, **kwargs)

    def on_llm_end(self, response, *, run_id=None, **kwargs):
        name = self._resolve_name(self._llm_names, run_id, kwargs, "(llm)")
        # Pull token usage out of the response — primary path is the
        # ``usage_metadata`` attached to AIMessage by langchain-core 0.3+,
        # which works uniformly across OpenAI / Anthropic / DeepSeek / Google.
        input_tokens = output_tokens = 0
        try:
            generation = response.generations[0][0]
            if hasattr(generation, "message"):
                msg = generation.message
                if isinstance(msg, AIMessage) and hasattr(msg, "usage_metadata"):
                    usage = msg.usage_metadata or {}
                    input_tokens  = int(usage.get("input_tokens",  0) or 0)
                    output_tokens = int(usage.get("output_tokens", 0) or 0)
            if input_tokens == 0 and output_tokens == 0:
                # Fallback: legacy llm_output.token_usage shape (older providers).
                llm_out = getattr(response, "llm_output", None) or {}
                tu = llm_out.get("token_usage") or {}
                input_tokens  = int(tu.get("prompt_tokens",     tu.get("input_tokens",  0)) or 0)
                output_tokens = int(tu.get("completion_tokens", tu.get("output_tokens", 0)) or 0)
        except (IndexError, TypeError, AttributeError):
            pass
        if input_tokens or output_tokens:
            self.tracker.add_tokens(input_tokens=input_tokens, output_tokens=output_tokens)
        self.tracker.record(ProgressEvent(time.time(), "llm", "end", name))

    def token_usage_snapshot(self) -> dict[str, int]:
        """Return cumulative token totals for the run. Used by the runner to
        persist actual usage on the Analysis row."""
        return self.tracker.token_snapshot()

    def on_llm_error(self, error, *, run_id=None, **kwargs):
        name = self._resolve_name(self._llm_names, run_id, kwargs, "(llm)")
        self.tracker.record(ProgressEvent(time.time(), "llm", "error", name, str(error)[:120]))

    # --- tools (yfinance fetches) ---
    def on_tool_start(self, serialized, input_str, *, run_id=None, **kwargs):
        name = _serialized_name(serialized, fallback=kwargs.get("name") or "(tool)")
        if run_id is not None:
            self._tool_names[run_id] = name
        det = (input_str or "").strip()
        if len(det) > 60:
            det = det[:57] + "..."
        self.tracker.record(ProgressEvent(time.time(), "tool", "start", name, det))

    def on_tool_end(self, output, *, run_id=None, **kwargs):
        name = self._resolve_name(self._tool_names, run_id, kwargs, "(tool)")
        self.tracker.record(ProgressEvent(time.time(), "tool", "end", name))

    def on_tool_error(self, error, *, run_id=None, **kwargs):
        name = self._resolve_name(self._tool_names, run_id, kwargs, "(tool)")
        self.tracker.record(ProgressEvent(time.time(), "tool", "error", name, str(error)[:120]))


def format_events(events: list[ProgressEvent], started_ts: float, limit: int = 12) -> str:
    """Compact text block for st.code() — fixed-width, latest first."""
    if not events:
        return "(waiting for first event…)"
    lines = []
    for evt in events[-limit:]:
        elapsed = evt.ts - started_ts
        kind = f"{evt.kind:5}"
        phase = f"{evt.phase:5}"
        line = f"[+{elapsed:5.0f}s]  {kind} {phase}  {evt.name}"
        if evt.detail:
            line += f"  {evt.detail}"
        lines.append(line)
    return "\n".join(lines)
