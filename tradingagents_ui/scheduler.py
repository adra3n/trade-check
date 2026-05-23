"""In-process APScheduler glue for trade-check.

The scheduler runs as a daemon background thread inside the Streamlit server
process. Each enabled row in the ``schedules`` table becomes a CronTrigger job
that calls :func:`run_schedule`, which iterates the preset's (or the bound
ticker group's) tickers through :func:`tradingagents_ui.runner.run_with_progress`.

Caveat: schedules only fire while the Streamlit server is running. For 24/7
unattended use, wrap ``streamlit run streamlit_app.py`` in a service manager
(NSSM on Windows, systemd on Linux) so the process is restarted on host reboot.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from .db import Database, Schedule
from .runner import run_with_progress

logger = logging.getLogger(__name__)


def _next_fire_iso(trigger: CronTrigger) -> Optional[str]:
    """Return the next fire time as an ISO-8601 string (UTC, seconds)."""
    nxt = trigger.get_next_fire_time(None, datetime.utcnow())
    return nxt.isoformat(timespec="seconds") if nxt else None


def run_schedule(schedule_id: int) -> None:
    """Execute every ticker in a schedule's preset (or its bound ticker group).

    Designed for APScheduler's job thread: catches per-ticker exceptions so one
    bad ticker doesn't poison the rest, and updates the schedule's last-run
    state on the way out.
    """
    db = Database()
    schedule = db.get_schedule(schedule_id)
    if schedule is None or not schedule.enabled:
        return

    preset = db.get_preset(schedule.preset_id)
    if preset is None:
        logger.warning("Schedule %s: preset %s is gone — disabling", schedule_id, schedule.preset_id)
        schedule.enabled = False
        db.upsert_schedule(schedule)
        return

    if schedule.ticker_group_id is not None:
        group = db.get_ticker_group(schedule.ticker_group_id)
        tickers = group.tickers if group else preset.tickers
    else:
        tickers = preset.tickers

    today = datetime.utcnow().strftime("%Y-%m-%d")
    successes = 0
    failures = 0
    for ticker in tickers:
        try:
            run_with_progress(
                db=db, preset=preset, ticker=ticker, trade_date=today,
                force=False, tracker=None,
                enable_checkpoint=True, source="scheduler",
            )
            successes += 1
        except Exception as exc:  # noqa: BLE001 — keep iterating remaining tickers
            failures += 1
            logger.exception("Schedule %s: ticker %s failed: %s", schedule_id, ticker, exc)

    status = (
        "ok" if failures == 0
        else "partial" if successes > 0
        else "failed"
    )
    trigger = CronTrigger.from_crontab(schedule.cron_expression)
    db.update_schedule_run_state(
        schedule_id,
        last_run_at=datetime.utcnow().isoformat(timespec="seconds"),
        last_run_status=f"{status} ({successes}/{len(tickers)})",
        next_run_at=_next_fire_iso(trigger),
    )


class ScheduleService:
    """Wraps a BackgroundScheduler with sync-from-DB semantics.

    Call :meth:`sync` after every schedule create/edit/delete and at startup
    to make the live job registry match the ``schedules`` table.
    """
    def __init__(self) -> None:
        self.scheduler = BackgroundScheduler(daemon=True)
        self.scheduler.start()

    def _job_id(self, schedule_id: int) -> str:
        return f"trade-check-schedule-{schedule_id}"

    def sync(self, db: Database) -> None:
        rows = db.list_schedules()
        wanted: dict[str, Schedule] = {}
        for row in rows:
            if row.enabled and row.id is not None:
                wanted[self._job_id(row.id)] = row

        existing = {job.id for job in self.scheduler.get_jobs()}
        for job_id in existing - set(wanted):
            self.scheduler.remove_job(job_id)
        for job_id, row in wanted.items():
            try:
                trigger = CronTrigger.from_crontab(row.cron_expression)
            except ValueError as exc:
                logger.warning("Schedule %s: invalid cron '%s' — %s",
                               row.id, row.cron_expression, exc)
                continue
            self.scheduler.add_job(
                run_schedule, trigger=trigger, args=[row.id],
                id=job_id, replace_existing=True,
                misfire_grace_time=300, coalesce=True, max_instances=1,
            )
            row.next_run_at = _next_fire_iso(trigger)
            db.upsert_schedule(row)

    def fire_now(self, schedule_id: int) -> None:
        """Trigger a schedule immediately, off the main thread."""
        self.scheduler.add_job(run_schedule, args=[schedule_id])

    def shutdown(self) -> None:
        self.scheduler.shutdown(wait=False)
