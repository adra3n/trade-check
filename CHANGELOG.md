# Changelog

## v0.1.0 — initial release

First public release of **trade-check** as an independent fork of the open-source
[TradingAgents](https://github.com/TauricResearch/TradingAgents) framework by
Tauric Research (Apache 2.0). See [`NOTICE`](NOTICE) for the full attribution
and a list of changes vs. upstream.

### Highlights

- **Streamlit dashboard** as the primary user surface — watchlists, presets,
  live progress with token counters, cache pre-check, cost estimation, and a
  styled PDF / Markdown / JSON export pipeline.
- **Unified storage** — the Streamlit UI and the headless CLI both read from
  and write to `~/.trade-check/trade_check.sqlite3`, so a run started in either
  surface is visible from both.
- **Scheduled runs** — in-process APScheduler. Cron-style triggers per
  preset / watchlist, with a Schedules page in the UI to enable, disable, or
  fire manually.
- **Checkpoint / resume** — runs that crash mid-debate persist a LangGraph
  checkpoint; the History page offers a one-click resume.
- **Per-analyst Markdown export** — one `.md` per analyst, debate, and
  decision, bundled in a downloadable `.zip`.
- **Multi-language UI** — English and Turkish.
- **Rebrand** — package name `trade-check`, console script `trade-check`,
  data directory `~/.trade-check/` (override with `TRADE_CHECK_HOME`).
