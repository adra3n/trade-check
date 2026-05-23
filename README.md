# trade-check

A Streamlit-first dashboard for multi-agent LLM trading analysis. Point it at a ticker, pick a preset, and a coordinated team of analyst / researcher / trader / risk agents debates the call and writes you a report.

> ⚠️ For research and educational use. Not financial, investment, or trading advice.

---

## What it does

- **Streamlit dashboard** — watchlists, presets, live progress, cost estimation, history browser, PDF / Markdown / JSON export.
- **Scheduled scans** — cron-style recurring runs (in-process APScheduler).
- **Resume from crash** — failed runs persist a LangGraph checkpoint and can be resumed with one click.
- **Headless CLI companion** — same engine, same SQLite store, for shell scripting / cron / remote servers.
- **Multi-provider** — OpenAI, Anthropic, Google, xAI, DeepSeek, Qwen, GLM, MiniMax, OpenRouter, plus local Ollama.
- **Multi-language UI** — English and Turkish.

The UI and the CLI write to the same SQLite database at `~/.trade-check/trade_check.sqlite3`, so a run started in either surface shows up in both.

---

## Quick start

```bash
# 1. Install — uv is the recommended toolchain.
uv sync

# 2. Configure API keys.
cp .env.example .env
# …then edit .env to fill in whichever provider(s) you'll use.

# 3. Run the dashboard.
uv run streamlit run streamlit_app.py
```

The dashboard opens at http://localhost:8501. Pick the **Default (Hybrid)** preset or create your own under **Watchlists**, then head to **Run Analysis**.

### Headless / scripted alternative

```bash
uv run trade-check        # interactive Typer CLI
```

CLI runs are persisted to the same database the dashboard reads, so they appear under **History**.

---

## Supported providers

| Provider | Quick role | Deep role |
|---|---|---|
| OpenAI | ✓ | ✓ |
| Anthropic | ✓ | ✓ |
| Google (Gemini) | ✓ | ✓ |
| xAI (Grok) | ✓ | ✓ |
| DeepSeek | ✓ | ✓ |
| Qwen / DashScope | ✓ | ✓ |
| GLM / Zhipu | ✓ | ✓ |
| MiniMax | ✓ | ✓ |
| OpenRouter | ✓ | ✓ |
| Ollama (local) | ✓ | ✓ |
| DeepInfra (via OpenAI-compatible endpoint) | ✓ | ✓ |

You can mix and match — e.g. run the high-volume **quick** role on local Ollama (free, VRAM-resident) and route the two **deep** calls per run to a cloud endpoint.

---

## Project layout

```
streamlit_app.py            # Streamlit entry point — the dashboard
cli/                        # Typer-based headless CLI (writes to the same SQLite store)
tradingagents/              # Core multi-agent framework (upstream)
tradingagents_ui/
    db.py                   # SQLite — presets, watchlists, analyses, schedules
    runner.py               # Cache-aware graph runner + resume helper
    progress.py             # Live event / token tracking
    scheduler.py            # APScheduler glue for recurring runs
    pdf_export.py           # Styled PDF rendering
    markdown_export.py      # Per-analyst Markdown bundle
    i18n.py                 # English + Turkish UI strings
```

---

## Data and configuration

- **Cache + logs** live under `~/.trade-check/` (override with the `TRADE_CHECK_HOME` env var).
- **API keys** live in `.env` at the repo root (gitignored).
- **`TRADINGAGENTS_*` env vars** override individual config keys without touching code — see `.env.example`.

---

## Scheduling caveat

The scheduler runs as a background thread inside the Streamlit server process. Schedules only fire while the Streamlit server is running. For 24/7 unattended use, wrap the Streamlit launch in a service manager:

- **Windows:** [NSSM](https://nssm.cc/) — turn `streamlit run streamlit_app.py` into a service.
- **Linux:** systemd unit pointing at the same command.

---

## Credits

Built on the open-source **[TradingAgents](https://github.com/TauricResearch/TradingAgents)** framework by [Tauric Research](https://github.com/TauricResearch), licensed under Apache 2.0. The multi-agent graph, agent prompts, provider abstractions, and the academic ideas behind the trading framework are theirs.

This repository (`trade-check`) is an independent fork that wraps that framework in a Streamlit UI, a unified SQLite persistence layer, scheduled runs, checkpoint/resume, and per-analyst Markdown export. See [`NOTICE`](NOTICE) for a complete list of modifications.

If you use the underlying framework academically, please cite the upstream project's paper as well — see the upstream repository for the citation.

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
