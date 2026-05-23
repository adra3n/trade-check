"""trade-check — Streamlit dashboard for multi-agent LLM trading analysis.

Run with:
    uv run streamlit run streamlit_app.py

Features:
  - Multiple named presets (different watchlists + LLM configs)
  - Cache shared across presets, keyed on (ticker, date, model+rounds hash)
  - Run analyses from the UI with live per-ticker progress + token counts
  - Resume crashed runs from LangGraph checkpoints
  - Schedule recurring scans with in-process APScheduler
  - Browse cached analyses, export to PDF / JSON / per-analyst Markdown
  - CRUD for presets and watchlists
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from tradingagents_ui.db import Analysis, Database, Preset, Schedule, TickerGroup
from tradingagents_ui.i18n import RATINGS_TR, get_lang, set_lang, t
from tradingagents_ui.markdown_export import analysis_to_zip
from tradingagents_ui.pdf_export import RENDERER_VERSION as _PDF_VERSION, analysis_to_pdf
from tradingagents_ui.progress import ProgressTracker, format_events
from tradingagents_ui.runner import (
    DEEP_MODEL_RATES, GraphPool, RATING_INFO, analyst_set_for_ticker,
    estimate_cost, rating_explain, reprocess_cache, resume_analysis,
    run_or_cached, run_with_progress,
)
from tradingagents_ui.scheduler import ScheduleService


def _ratings_table(lang: str) -> dict:
    """Pick the right ratings table for the current UI language."""
    return RATINGS_TR if lang == "tr" else RATING_INFO


@st.cache_data(show_spinner=False)
def _pdf_bytes_for(a: Analysis, _renderer_version: str = _PDF_VERSION) -> bytes:
    """Per-analysis PDF render, cached so the same analysis isn't rebuilt on
    every page rerender. The renderer version is part of the cache key so
    bumping it in pdf_export invalidates all old PDFs (e.g. when we change
    fonts, layout, or glossary text)."""
    return analysis_to_pdf(a, db)


_BAND_BADGE = {
    "bullish": ("🟢", "#16a34a"),   # green
    "neutral": ("⚪", "#737373"),   # gray
    "bearish": ("🔴", "#dc2626"),   # red
}


def _rating_badge_md(action_verb: str | None) -> str:
    """Inline markdown for a rating with icon + description (active locale)."""
    label, desc, band = rating_explain(action_verb, lang=get_lang())
    icon, _ = _BAND_BADGE.get(band, ("•", "#737373"))
    return f"{icon} **{label}** — {desc}"

load_dotenv()

st.set_page_config(
    page_title="trade-check",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- shared state ----------
@st.cache_resource
def get_db() -> Database:
    return Database()


@st.cache_resource
def get_graph_pool() -> GraphPool:
    return GraphPool()


@st.cache_resource
def get_schedule_service() -> ScheduleService:
    """The APScheduler instance lives for the lifetime of the Streamlit
    process. We sync it from the DB on first access and after any schedule
    mutation. Note: schedules only fire while this Streamlit server is up."""
    svc = ScheduleService()
    svc.sync(get_db())
    return svc


db = get_db()
pool = get_graph_pool()
schedule_service = get_schedule_service()


def _refresh():
    """Force the Streamlit script to rerun (post-mutation refresh)."""
    st.rerun()


# ---------- sidebar ----------
# Initialize UI language from session_state (persists across reruns within
# the same browser session). The language affects menu labels, page titles,
# and the ratings glossary — but NOT the language the LLM agents write in
# (that's the per-preset / per-run output_language setting on the Run page).
if "ui_lang" not in st.session_state:
    st.session_state["ui_lang"] = "en"
set_lang(st.session_state["ui_lang"])

with st.sidebar:
    st.markdown("### 📈 trade-check")
    chosen_lang = st.radio(
        t("ui_lang_label"),
        options=["en", "tr"],
        format_func=lambda c: "English" if c == "en" else "Türkçe",
        index=["en", "tr"].index(st.session_state["ui_lang"]),
        horizontal=True,
        key="ui_lang_radio",
    )
    if chosen_lang != st.session_state["ui_lang"]:
        st.session_state["ui_lang"] = chosen_lang
        set_lang(chosen_lang)
        st.rerun()

    presets = db.list_presets()
    if "active_preset_id" not in st.session_state and presets:
        st.session_state["active_preset_id"] = presets[0].id

    preset_names = {p.id: p.name for p in presets}
    if presets:
        active_id = st.selectbox(
            t("active_preset"),
            options=list(preset_names.keys()),
            format_func=lambda pid: preset_names[pid],
            index=list(preset_names.keys()).index(st.session_state["active_preset_id"])
                if st.session_state.get("active_preset_id") in preset_names else 0,
            key="active_preset_select",
        )
        st.session_state["active_preset_id"] = active_id
    else:
        st.warning(t("no_presets_warn"))
        active_id = None

    nav_options = [
        t("nav_dashboard"), t("nav_run"), t("nav_watchlists"),
        t("nav_history"), "⏰ Schedules", t("nav_settings"),
    ]
    page = st.radio("Navigation", nav_options, label_visibility="collapsed")
    st.divider()
    if active_id:
        active_preset = db.get_preset(active_id)
        if active_preset:
            st.caption(f"**{active_preset.name}**")
            st.caption(t("tickers_count",
                         n_tickers=len(active_preset.tickers),
                         n_analysts=len(active_preset.selected_analysts)))
            est = estimate_cost(active_preset.deep_think_llm, active_preset.quick_think_llm)
            st.caption(t("cost_per_run", cost=est, deep=active_preset.deep_think_llm))


def _active_preset() -> Preset | None:
    pid = st.session_state.get("active_preset_id")
    return db.get_preset(pid) if pid else None


# ---------- pages ----------
def page_dashboard():
    st.title(t("dashboard_title"))
    stats = db.stats()
    recent = db.list_analyses(limit=200)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("metric_runs"), stats["total_runs"])
    c2.metric(t("metric_cost"), f"${stats['total_cost_usd']:.4f}")
    by_action = stats["by_action"]
    buys = sum(v for k, v in by_action.items() if "BUY" in (k or "") or "OVERWEIGHT" in (k or ""))
    sells = sum(v for k, v in by_action.items() if "SELL" in (k or "") or "UNDERWEIGHT" in (k or ""))
    c3.metric(t("metric_bullish"), buys)
    c4.metric(t("metric_bearish"), sells)

    with st.expander(t("ratings_glossary")):
        st.markdown(t("ratings_intro"))
        ratings_for_lang = _ratings_table(get_lang())
        glossary = pd.DataFrame(
            [{"rating": k, "label": v[0], "meaning": v[1], "band": v[2]}
             for k, v in ratings_for_lang.items()]
        )
        st.dataframe(glossary, use_container_width=True, hide_index=True)

    if not recent:
        st.info(t("no_analyses"))
        return

    df = pd.DataFrame([{
        "ticker": a.ticker,
        "date": a.trade_date,
        "action": a.action_verb or "—",
        "deep_model": a.config_summary.get("deep_model", "—"),
        "cost_usd": a.estimated_cost_usd or 0,
        "duration_s": a.duration_seconds or 0,
        "completed_at": a.completed_at,
    } for a in recent])

    st.subheader(t("section_distribution"))
    if df["action"].nunique() > 0:
        fig = px.pie(df, names="action", hole=0.45)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader(t("section_cost_time"))
    df_sorted = df.sort_values("completed_at")
    df_sorted["cum_cost"] = df_sorted["cost_usd"].cumsum()
    fig2 = px.line(df_sorted, x="completed_at", y="cum_cost", markers=True)
    fig2.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title=None, yaxis_title="USD")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader(t("section_recent"))
    st.dataframe(df.head(50), use_container_width=True, hide_index=True)


def page_run():
    st.title(t("run_title"))
    preset = _active_preset()
    if not preset:
        st.warning(t("select_preset_warn"))
        return

    # ---- Ticker source: from preset, from saved group, or freely typed ----
    groups = db.list_ticker_groups()
    group_options = {0: t("preset_label", name=preset.name)}
    for g in groups:
        group_options[g.id] = f"📁 {g.name} ({len(g.tickers)})"

    src_col, date_col = st.columns([2, 1])
    with src_col:
        chosen_id = st.selectbox(
            t("ticker_source"), list(group_options.keys()),
            format_func=lambda gid: group_options[gid],
        )
    with date_col:
        trade_date = st.date_input(
            t("trade_date"), value=date.today(),
            help=t("trade_date_help"),
        )

    if chosen_id == 0:
        seed_tickers = preset.tickers
    else:
        chosen_group = db.get_ticker_group(chosen_id)
        seed_tickers = chosen_group.tickers if chosen_group else preset.tickers

    ticker_text = st.text_area(
        t("tickers_label"),
        value="\n".join(seed_tickers),
        height=200,
        help=t("tickers_help"),
    )
    # Note: shadow-name `tk` to avoid colliding with the i18n `t()` import.
    tickers = [tk.strip() for tk in ticker_text.splitlines() if tk.strip()]

    # ---- Save current ticker list as a new group (always available) ----
    with st.expander("💾 Save these tickers as a group"):
        gname_col, gdesc_col, save_col = st.columns([2, 3, 1])
        new_group_name = gname_col.text_input("Group name", key="new_group_name", placeholder="e.g. AI Plays")
        new_group_desc = gdesc_col.text_input("Description (optional)", key="new_group_desc")
        if save_col.button("Save group", use_container_width=True, key="save_group_btn"):
            if not new_group_name.strip():
                st.error("Group name required.")
            elif not tickers:
                st.error("No tickers to save.")
            else:
                try:
                    db.upsert_ticker_group(TickerGroup(
                        id=None, name=new_group_name.strip(),
                        description=new_group_desc.strip(), tickers=tickers,
                    ))
                    st.success(f"Group '{new_group_name.strip()}' saved with {len(tickers)} tickers.")
                    _refresh()
                except Exception as e:
                    st.error(f"Could not save: {e}")

    # ---- Per-run config overrides (apply only to this run, don't save to preset) ----
    st.markdown(t("per_run_overrides"))
    o1, o2, o3, o4 = st.columns(4)
    debate_rounds = o1.number_input(
        t("bb_rounds"), min_value=1, max_value=4,
        value=preset.max_debate_rounds,
        help=t("bb_rounds_help"),
    )
    risk_rounds = o2.number_input(
        t("risk_rounds"), min_value=1, max_value=4, value=preset.max_risk_discuss_rounds,
    )
    analyst_override = o3.multiselect(
        t("analysts_override"), options=_ANALYST_OPTIONS,
        default=preset.selected_analysts,
        help=t("analysts_help"),
    )
    lang_options = ["English", "Turkish"]
    lang_default = preset.output_language if preset.output_language in lang_options else "English"
    output_lang_override = o4.selectbox(
        t("output_language"), options=lang_options,
        index=lang_options.index(lang_default),
        help=t("output_language_help"),
    )

    # ---- Run controls ----
    rc1, rc2, _ = st.columns([1, 1, 4])
    force_rerun = rc1.checkbox(
        "Force re-run (ignore cache)", value=False,
        help="Rerun even if a cached result exists for the same (ticker, date, models, rounds, analysts).",
    )
    run_clicked = rc2.button("🚀 Run", type="primary", use_container_width=True)

    if not tickers:
        st.error("Add at least one ticker.")
        return

    # Build the effective preset (preset + UI overrides) used for this run.
    import dataclasses as _dc
    effective_preset = _dc.replace(
        preset,
        max_debate_rounds=int(debate_rounds),
        max_risk_discuss_rounds=int(risk_rounds),
        selected_analysts=analyst_override or preset.selected_analysts,
        output_language=output_lang_override,
    )

    # Cache pre-check so the user knows what's already done.
    # Note: loop variable is `tk` (not `t`) to avoid shadowing the i18n t() function.
    pre_status = []
    for tk in tickers:
        analyst_set = analyst_set_for_ticker(tk, effective_preset.selected_analysts)
        from tradingagents_ui.db import compute_config_hash
        h = compute_config_hash(
            deep_think_llm=effective_preset.deep_think_llm,
            quick_think_llm=effective_preset.quick_think_llm,
            max_debate_rounds=effective_preset.max_debate_rounds,
            max_risk_discuss_rounds=effective_preset.max_risk_discuss_rounds,
            selected_analysts=analyst_set,
            output_language=effective_preset.output_language,
        )
        cached = db.get_cached_analysis(tk, str(trade_date), h)
        pre_status.append({
            "ticker": tk,
            "analysts": ", ".join(analyst_set),
            "cached": "✅" if cached else "—",
            "last_run": cached.completed_at if cached else "",
            "last_action": (cached.action_verb if cached else "") or "",
        })
    st.caption("Cache pre-check (✅ = will skip unless forced):")
    st.dataframe(pd.DataFrame(pre_status), use_container_width=True, hide_index=True)

    if not run_clicked:
        return

    results = []
    overall = st.status(f"Running {len(tickers)} ticker(s)…", expanded=True)
    with overall:
        for i, ticker in enumerate(tickers, 1):
            st.markdown(f"### {i}/{len(tickers)} · `{ticker}`")
            step_box  = st.empty()
            stats_box = st.empty()
            log_box   = st.empty()

            tracker = ProgressTracker()
            run_started = time.time()
            try:
                with ThreadPoolExecutor(max_workers=1) as ex:
                    future = ex.submit(
                        run_with_progress,
                        db=db, preset=effective_preset, ticker=ticker,
                        trade_date=str(trade_date), force=force_rerun,
                        tracker=tracker,
                    )
                    while not future.done():
                        snap = tracker.snapshot()
                        cur = snap["current_tool"] or snap["current_llm"] or snap["current_chain"] or "starting…"
                        step_box.markdown(f"**Currently:** `{cur}`")
                        stats_box.caption(
                            f"⏱ {time.time() - run_started:.0f}s   ·   "
                            f"💬 {snap['llm_calls']} LLM calls   ·   "
                            f"🔧 {snap['tool_calls']} tool calls   ·   "
                            f"🧮 {snap['total_tokens']:,} tokens "
                            f"(in {snap['tokens_in']:,} / out {snap['tokens_out']:,})"
                        )
                        log_box.code(format_events(snap["events"], snap["started_ts"]), language=None)
                        time.sleep(0.8)
                    analysis, was_cached = future.result()
            except Exception as e:
                step_box.error(f"❌ {ticker} failed: {e}")
                stats_box.empty(); log_box.empty()
                results.append((ticker, None, False))
                continue

            elapsed = time.time() - run_started
            tag = "cache hit" if was_cached else f"fresh run, {elapsed:.0f}s"
            step_box.success(f"✓ **{ticker}** ({tag})")
            st.markdown(_rating_badge_md(analysis.action_verb))
            # On cache hit we never updated stats / log — clear them so the page is tidy.
            if was_cached:
                stats_box.empty(); log_box.empty()
            results.append((ticker, analysis, was_cached))
        overall.update(label="Done", state="complete")

    st.subheader("Run summary")
    rows = []
    for ticker, analysis, was_cached in results:
        rows.append({
            "ticker": ticker,
            "action": analysis.action_verb if analysis else "ERROR",
            "source": "cache" if was_cached else "fresh",
            "duration_s": f"{analysis.duration_seconds:.0f}" if (analysis and analysis.duration_seconds) else "—",
            "cost_usd": f"${analysis.estimated_cost_usd:.4f}" if (analysis and analysis.estimated_cost_usd is not None) else "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


_ROLE_ICONS = {
    "analyst":    "📊",
    "researcher": "🐂🐻",
    "manager":    "🎯",
    "trader":     "💼",
    "risk":       "⚠️",
    "pm":         "✅",
}


def _render_analysis(a: Analysis):
    st.markdown(f"### {a.ticker} · {a.trade_date}")
    st.markdown(_rating_badge_md(a.action_verb))
    cols = st.columns(4)
    cols[0].caption(f"Completed: {a.completed_at}")
    cols[1].caption(f"Duration: {a.duration_seconds:.0f}s" if a.duration_seconds else "—")
    cols[2].caption(f"Est. cost: ${a.estimated_cost_usd:.4f}" if a.estimated_cost_usd is not None else "—")
    cols[3].caption(f"Deep: `{a.config_summary.get('deep_model','—')}`")

    # Prefer the granular steps table when available; fall back to the embedded
    # final_state dict if a row is missing one (older analyses, schema upgrade).
    steps = db.list_steps(a.id)
    if steps:
        # Final decision first (most useful at a glance), then everything else by step_order.
        final_step = next((s for s in steps if s.step_key == "final_decision"), None)
        if final_step:
            with st.expander(f"{_ROLE_ICONS['pm']} {final_step.agent} — final decision", expanded=True):
                st.markdown(final_step.content)
        for s in steps:
            if s.step_key == "final_decision":
                continue
            icon = _ROLE_ICONS.get(s.role, "•")
            with st.expander(f"{icon} {s.agent} — {s.step_key}"):
                st.markdown(s.content)
    else:
        # Fallback path for analyses stored before the steps table existed.
        state = a.final_state
        for title, body in [
            ("✅ Final Decision (Portfolio Manager)", state.get("final_trade_decision")),
            ("📈 Market Report", state.get("market_report")),
            ("💬 Sentiment Report", state.get("sentiment_report")),
            ("📰 News Report", state.get("news_report")),
            ("💰 Fundamentals Report", state.get("fundamentals_report")),
            ("🎯 Investment Plan (Research Manager)", state.get("investment_plan")),
            ("💼 Trader Plan", state.get("trader_investment_decision")),
        ]:
            if not body:
                continue
            with st.expander(title, expanded=title.startswith("✅")):
                st.markdown(body)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "📄 Download styled PDF report",
            data=_pdf_bytes_for(a),
            file_name=f"{a.ticker}_{a.trade_date}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "📁 Download per-analyst .md (.zip)",
            data=analysis_to_zip(a, db),
            file_name=f"{a.ticker}_{a.trade_date}_reports.zip",
            mime="application/zip",
            use_container_width=True,
            help="One Markdown file per analyst / debate / decision, bundled in a zip.",
        )
    with dl3:
        st.download_button(
            "📦 Download raw JSON",
            data=json.dumps(a.final_state, indent=2),
            file_name=f"{a.ticker}_{a.trade_date}.json",
            mime="application/json",
            use_container_width=True,
        )


def page_history():
    st.title("📚 History")
    all_analyses = db.list_analyses(limit=500)
    if not all_analyses:
        st.info("No cached analyses yet.")
        return
    tickers = sorted({a.ticker for a in all_analyses})
    f1, f2 = st.columns([1, 1])
    with f1:
        ticker_filter = st.selectbox("Filter by ticker", ["(all)"] + tickers)
    with f2:
        action_filter = st.selectbox(
            "Filter by action",
            ["(all)"] + sorted({(a.action_verb or "—") for a in all_analyses}),
        )

    rows = []
    for a in all_analyses:
        if ticker_filter != "(all)" and a.ticker != ticker_filter:
            continue
        if action_filter != "(all)" and (a.action_verb or "—") != action_filter:
            continue
        rows.append({
            "id": a.id,
            "ticker": a.ticker,
            "date": a.trade_date,
            "status": a.status,
            "source": a.source,
            "action": a.action_verb or "—",
            "deep_model": a.config_summary.get("deep_model", "—"),
            "cost": a.estimated_cost_usd or 0,
            "completed": a.completed_at,
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if rows:
        sel = st.selectbox(
            "Open analysis #",
            [r["id"] for r in rows],
            format_func=lambda rid: f"#{rid} {next(r['ticker'] for r in rows if r['id']==rid)} {next(r['date'] for r in rows if r['id']==rid)}",
        )
        analysis = next((a for a in all_analyses if a.id == sel), None)
        if analysis:
            st.divider()
            if analysis.status != "completed":
                st.error(
                    f"**Status:** {analysis.status} — "
                    f"{analysis.error_message or 'no error message recorded'}"
                )
                col_resume, col_del = st.columns([1, 1])
                with col_resume:
                    preset = _active_preset()
                    if preset is None:
                        st.info("Select a preset in the sidebar to resume.")
                    elif st.button("▶ Resume run", type="primary", key=f"resume_{analysis.id}"):
                        with st.spinner(f"Resuming {analysis.ticker}…"):
                            try:
                                resumed = resume_analysis(
                                    db=db, preset=preset, analysis_id=analysis.id,
                                    tracker=None,
                                )
                                st.success(f"Resumed and stored as #{resumed.id}.")
                                _refresh()
                            except Exception as e:
                                st.error(f"Resume failed: {e}")
                with col_del:
                    if st.button("🗑️ Delete failed run", type="secondary", key=f"del_failed_{analysis.id}"):
                        db.delete_analysis(analysis.id)
                        _refresh()
            else:
                _render_analysis(analysis)
                if st.button("🗑️ Delete this analysis", type="secondary"):
                    db.delete_analysis(analysis.id)
                    _refresh()


def page_schedules():
    st.title("⏰ Schedules")
    st.caption(
        "Recurring runs powered by APScheduler. Schedules only fire while this "
        "Streamlit server is running — wrap `streamlit run streamlit_app.py` in "
        "a service manager (NSSM, systemd, …) for 24/7 use."
    )

    presets = db.list_presets()
    if not presets:
        st.warning("Create a preset on **Watchlists** first — a schedule needs one to run.")
        return

    groups = db.list_ticker_groups()

    existing = db.list_schedules()
    if not existing:
        st.info("No schedules yet — create one below.")
    else:
        st.subheader("Active schedules")
        for s in existing:
            preset = db.get_preset(s.preset_id)
            preset_name = preset.name if preset else f"(missing #{s.preset_id})"
            group = db.get_ticker_group(s.ticker_group_id) if s.ticker_group_id else None
            group_name = group.name if group else "(preset's tickers)"
            with st.expander(
                f"{'🟢' if s.enabled else '⚪'} {s.name} — `{s.cron_expression}` · "
                f"preset: {preset_name} · tickers: {group_name}",
                expanded=False,
            ):
                meta = st.columns(3)
                meta[0].caption(f"Last run: {s.last_run_at or '—'}")
                meta[1].caption(f"Last status: {s.last_run_status or '—'}")
                meta[2].caption(f"Next run: {s.next_run_at or '—'}")

                btns = st.columns(4)
                if btns[0].button(
                    "⏸ Disable" if s.enabled else "▶ Enable",
                    key=f"sch_toggle_{s.id}",
                ):
                    s.enabled = not s.enabled
                    db.upsert_schedule(s)
                    schedule_service.sync(db)
                    _refresh()
                if btns[1].button("⚡ Run now", key=f"sch_now_{s.id}"):
                    schedule_service.fire_now(s.id)
                    st.success("Fired off-thread — refresh History in a few minutes.")
                if btns[2].button("🗑️ Delete", key=f"sch_del_{s.id}"):
                    db.delete_schedule(s.id)
                    schedule_service.sync(db)
                    _refresh()

    st.divider()
    st.subheader("Create a new schedule")
    with st.form("new_schedule_form"):
        name = st.text_input("Name", placeholder="e.g. Daily AI plays scan")
        c1, c2 = st.columns(2)
        with c1:
            preset_id = st.selectbox(
                "Preset",
                options=[p.id for p in presets],
                format_func=lambda pid: next(p.name for p in presets if p.id == pid),
            )
        with c2:
            group_options = {0: "(use preset's tickers)"} | {g.id: g.name for g in groups}
            chosen_group = st.selectbox(
                "Ticker group",
                options=list(group_options.keys()),
                format_func=lambda gid: group_options[gid],
            )
        cron = st.text_input(
            "Cron expression",
            value="0 8 * * 1-5",
            help=(
                "5-field cron (m h dom mon dow). Examples — "
                "`0 8 * * 1-5` = weekdays 08:00; "
                "`*/30 * * * *` = every 30 min; "
                "`0 0 1 * *` = first of every month at midnight."
            ),
        )
        enabled = st.checkbox("Enabled", value=True)
        submitted = st.form_submit_button("➕ Create schedule", type="primary")
        if submitted:
            if not name.strip():
                st.error("Name required.")
            else:
                try:
                    from apscheduler.triggers.cron import CronTrigger
                    CronTrigger.from_crontab(cron)  # validates the expression
                except ValueError as exc:
                    st.error(f"Invalid cron expression: {exc}")
                else:
                    db.upsert_schedule(Schedule(
                        id=None, name=name.strip(),
                        preset_id=int(preset_id),
                        ticker_group_id=(int(chosen_group) if chosen_group else None),
                        cron_expression=cron.strip(),
                        enabled=enabled,
                    ))
                    schedule_service.sync(db)
                    st.success(f"Schedule '{name.strip()}' created.")
                    _refresh()


_ANALYST_OPTIONS = ["market", "social", "news", "fundamentals"]


def _preset_form(p: Preset, key_prefix: str) -> Preset:
    name = st.text_input("Name", value=p.name, key=f"{key_prefix}_name")
    description = st.text_area("Description", value=p.description, key=f"{key_prefix}_desc", height=80)
    tickers_text = st.text_area(
        "Tickers (one per line)",
        value="\n".join(p.tickers), key=f"{key_prefix}_tickers", height=180,
        help="Yahoo Finance format. Stocks: NVDA. Crypto: BTC-USD. Futures: GC=F. BIST: THYAO.IS.",
    )
    selected = st.multiselect(
        "Analysts", options=_ANALYST_OPTIONS,
        default=p.selected_analysts, key=f"{key_prefix}_analysts",
        help="Fundamentals is auto-skipped for crypto/futures/FX tickers regardless of this setting.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        debate_rounds = st.number_input(
            "Bull/Bear debate rounds", min_value=1, max_value=4,
            value=p.max_debate_rounds, key=f"{key_prefix}_dr",
        )
    with c2:
        risk_rounds = st.number_input(
            "Risk debate rounds", min_value=1, max_value=4,
            value=p.max_risk_discuss_rounds, key=f"{key_prefix}_rr",
        )
    with c3:
        lang_options = ["English", "Turkish"]
        lang_default = p.output_language if p.output_language in lang_options else "English"
        output_language = st.selectbox(
            t("output_language"),
            options=lang_options,
            index=lang_options.index(lang_default),
            key=f"{key_prefix}_lang",
            help=t("output_language_help"),
        )

    st.markdown("**Quick role (high-volume, ~12-15 calls/run)**")
    c1, c2, c3 = st.columns(3)
    llm_provider = c1.selectbox(
        "Provider", ["ollama", "openai", "openrouter", "deepseek", "anthropic", "google", "xai", "qwen", "glm"],
        index=["ollama","openai","openrouter","deepseek","anthropic","google","xai","qwen","glm"].index(p.llm_provider) if p.llm_provider in ["ollama","openai","openrouter","deepseek","anthropic","google","xai","qwen","glm"] else 0,
        key=f"{key_prefix}_qp",
    )
    quick_model = c2.text_input("Model", value=p.quick_think_llm, key=f"{key_prefix}_qm")
    backend_url = c3.text_input("Backend URL (optional)", value=p.backend_url or "", key=f"{key_prefix}_qu")

    st.markdown("**Deep role (2 calls/run — Research Manager + Portfolio Manager)**")
    c1, c2, c3 = st.columns(3)
    deep_provider = c1.text_input(
        "Provider (blank = same as Quick)", value=p.deep_provider or "", key=f"{key_prefix}_dp",
    )
    deep_model = c2.text_input("Model", value=p.deep_think_llm, key=f"{key_prefix}_dm")
    deep_backend_url = c3.text_input(
        "Backend URL (blank = same as Quick)", value=p.deep_backend_url or "", key=f"{key_prefix}_du",
    )

    return Preset(
        id=p.id, name=name.strip(), description=description.strip(),
        tickers=[tk.strip() for tk in tickers_text.splitlines() if tk.strip()],
        selected_analysts=selected or _ANALYST_OPTIONS,
        max_debate_rounds=int(debate_rounds), max_risk_discuss_rounds=int(risk_rounds),
        llm_provider=llm_provider, backend_url=backend_url.strip() or None,
        quick_think_llm=quick_model.strip(),
        deep_provider=deep_provider.strip() or None,
        deep_backend_url=deep_backend_url.strip() or None,
        deep_think_llm=deep_model.strip(),
        output_language=output_language,
    )


def page_watchlists():
    st.title("📋 Watchlists & Presets")
    presets = db.list_presets()

    tab_edit, tab_new, tab_groups = st.tabs(
        ["✏️ Edit preset", "➕ New preset", "📁 Ticker groups"]
    )
    with tab_edit:
        if not presets:
            st.info("No presets yet — go to **Create new**.")
        else:
            names = {p.id: p.name for p in presets}
            sel = st.selectbox("Preset", list(names.keys()), format_func=lambda pid: names[pid])
            preset = db.get_preset(sel)
            if preset:
                updated = _preset_form(preset, key_prefix=f"edit_{preset.id}")
                est = estimate_cost(updated.deep_think_llm, updated.quick_think_llm)
                st.caption(f"Estimated cost per ticker run: **${est:.4f}** (deep + quick combined)")

                cols = st.columns([1, 1, 1, 4])
                if cols[0].button("💾 Save", type="primary", key=f"save_{preset.id}"):
                    if not updated.name:
                        st.error("Name required.")
                    elif not updated.tickers:
                        st.error("At least one ticker required.")
                    elif not updated.deep_think_llm or not updated.quick_think_llm:
                        st.error("Both deep and quick model names required.")
                    else:
                        db.upsert_preset(updated)
                        st.success("Saved.")
                        _refresh()
                if cols[1].button("📋 Duplicate", key=f"dup_{preset.id}"):
                    dup = Preset(**{**updated.__dict__, "id": None, "name": f"{updated.name} (copy)"})
                    db.upsert_preset(dup)
                    st.success("Duplicated.")
                    _refresh()
                if cols[2].button("🗑️ Delete", key=f"del_{preset.id}"):
                    db.delete_preset(preset.id)
                    if st.session_state.get("active_preset_id") == preset.id:
                        st.session_state.pop("active_preset_id", None)
                    st.success("Deleted.")
                    _refresh()

    with tab_new:
        # Seed the new-preset form from the currently-active preset for convenience.
        seed = _active_preset() or (presets[0] if presets else None)
        if seed is None:
            seed = Preset(
                id=None, name="New preset", description="",
                tickers=["NVDA"], selected_analysts=_ANALYST_OPTIONS,
                max_debate_rounds=1, max_risk_discuss_rounds=1,
                llm_provider="ollama", backend_url="http://localhost:11434/v1",
                quick_think_llm="qwen3:14b",
                deep_provider="openai",
                deep_backend_url="https://api.deepinfra.com/v1/openai",
                deep_think_llm="google/gemma-4-31B-it",
            )
        # Strip the id so saving creates a new row.
        blank = Preset(**{**seed.__dict__, "id": None, "name": "New preset"})
        new_preset = _preset_form(blank, key_prefix="new")
        if st.button("➕ Create preset", type="primary"):
            if not new_preset.name:
                st.error("Name required.")
            elif not new_preset.tickers:
                st.error("At least one ticker required.")
            else:
                try:
                    new_id = db.upsert_preset(new_preset)
                    st.session_state["active_preset_id"] = new_id
                    st.success(f"Created. Active preset is now '{new_preset.name}'.")
                    _refresh()
                except Exception as e:
                    st.error(str(e))

    with tab_groups:
        st.caption("Saved ticker lists, decoupled from any LLM config. Use these in the Run Analysis page to pick a watchlist independently of which preset is active.")
        groups = db.list_ticker_groups()
        if not groups:
            st.info("No saved groups yet. Save one from the **Run Analysis** page (under \"Save these tickers as a group\"), or create one below.")
        else:
            for g in groups:
                with st.expander(f"📁 {g.name} — {len(g.tickers)} tickers"):
                    desc = st.text_input("Description", value=g.description, key=f"gdesc_{g.id}")
                    tx = st.text_area(
                        "Tickers", value="\n".join(g.tickers),
                        key=f"gtickers_{g.id}", height=140,
                    )
                    new_tickers = [tk.strip() for tk in tx.splitlines() if tk.strip()]
                    cs, cd = st.columns([1, 1])
                    if cs.button("💾 Save changes", key=f"gsave_{g.id}"):
                        if not new_tickers:
                            st.error("Need at least one ticker.")
                        else:
                            db.upsert_ticker_group(TickerGroup(
                                id=g.id, name=g.name, description=desc.strip(),
                                tickers=new_tickers,
                            ))
                            st.success("Saved.")
                            _refresh()
                    if cd.button("🗑️ Delete", key=f"gdel_{g.id}"):
                        db.delete_ticker_group(g.id)
                        st.success("Deleted.")
                        _refresh()

        st.divider()
        st.markdown("**Create a new group**")
        gn = st.text_input("Group name", key="grp_new_name", placeholder="e.g. BIST Top 10")
        gd = st.text_input("Description", key="grp_new_desc")
        gt = st.text_area(
            "Tickers (one per line)", key="grp_new_tickers", height=140,
            placeholder="THYAO.IS\nAKBNK.IS\nGARAN.IS\nASELS.IS",
        )
        if st.button("Create group", key="grp_new_btn"):
            tickers_list = [tk.strip() for tk in gt.splitlines() if tk.strip()]
            if not gn.strip():
                st.error("Name required.")
            elif not tickers_list:
                st.error("Need at least one ticker.")
            else:
                try:
                    db.upsert_ticker_group(TickerGroup(
                        id=None, name=gn.strip(), description=gd.strip(),
                        tickers=tickers_list,
                    ))
                    st.success(f"Group '{gn.strip()}' created with {len(tickers_list)} tickers.")
                    _refresh()
                except Exception as e:
                    st.error(str(e))


def page_settings():
    st.title("⚙️ Settings")

    st.subheader("Environment")
    keys = {
        "DEEPINFRA_API_KEY": os.environ.get("DEEPINFRA_API_KEY"),
        "OPENAI_API_KEY":    os.environ.get("OPENAI_API_KEY"),
        "OPENROUTER_API_KEY":os.environ.get("OPENROUTER_API_KEY"),
        "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY"),
        "GOOGLE_API_KEY":    os.environ.get("GOOGLE_API_KEY"),
        "ALPHA_VANTAGE_API_KEY": os.environ.get("ALPHA_VANTAGE_API_KEY"),
    }
    rows = [{"variable": k, "set": "✅" if v else "—",
             "preview": (v[:6] + "…") if v else ""} for k, v in keys.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Edit these in the project's `.env` file, then restart the dashboard.")

    st.subheader("Cache / database")
    st.caption(f"DB path: `{db.path}`")
    s = db.stats()
    c1, c2 = st.columns(2)
    c1.metric("Cached analyses", s["total_runs"])
    c2.metric("Total est. cost stored", f"${s['total_cost_usd']:.4f}")
    rb1, rb2 = st.columns(2)
    if rb1.button("🔄 Reprocess cache (apply latest logic to old rows)"):
        with st.spinner("Reprocessing cached analyses…"):
            res = reprocess_cache(db)
        # Wipe the streamlit @st.cache_data PDF cache so re-renders pick up
        # any newly-explained ratings / cost figures.
        _pdf_bytes_for.clear()
        st.success(
            f"Reprocessed {res['total']} rows · "
            f"action_verb changed: {res['action_changed']} · "
            f"cost changed: {res['cost_changed']} · "
            f"steps rebuilt: {res['steps_rebuilt']} · "
            f"state-shape fixed: {res['state_renamed']}"
        )
    if rb2.button("⚠️ Clear graph instance cache (frees memory)"):
        pool.clear()
        st.success("In-memory graph instances cleared.")

    st.subheader("Known deep model rates (USD per 1M tokens)")
    rates_df = pd.DataFrame(
        [{"model": k, "input": v[0], "output": v[1]} for k, v in DEEP_MODEL_RATES.items()]
    )
    st.dataframe(rates_df, use_container_width=True, hide_index=True)


# ---------- routing ----------
# Compare against localized labels — `page` is whatever the radio shows.
if page == t("nav_dashboard"):
    page_dashboard()
elif page == t("nav_run"):
    page_run()
elif page == t("nav_watchlists"):
    page_watchlists()
elif page == t("nav_history"):
    page_history()
elif page == "⏰ Schedules":
    page_schedules()
elif page == t("nav_settings"):
    page_settings()
