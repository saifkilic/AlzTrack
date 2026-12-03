"""Polling worker process.

Run from backend/:  python -m app.worker.job_runner
"""
from __future__ import annotations

import logging
import signal
import threading

from ..config import Settings, get_settings
from ..db.session import SessionLocal
from .tasks import claim_next_job, prune_work_dirs, run_job

log = logging.getLogger("alztrack.worker")


def run_once(settings: Settings | None = None) -> bool:
    """Claim and run at most one job. Returns False when the queue is empty."""
    with SessionLocal() as session:
        job = claim_next_job(session)
        if job is None:
            return False
        job_id = job.id
        run_job(session, job, settings)
        refreshed = session.get(type(job), job_id)
        log.info("job %s (%s) -> %s", job_id, refreshed.kind, refreshed.status)
        return True


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    stop = threading.Event()

    def _handle_stop(signum, _frame):
        log.info("signal %s received, finishing the current job then stopping", signum)
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_stop)
        except ValueError:          # not in the main thread
            pass

    pruned = prune_work_dirs(settings)
    if pruned:
        log.info("pruned %d stale work dir(s) older than %sh: %s", len(pruned), settings.work_dir_max_age_hours, pruned)
    log.info("worker started; polling every %ss", settings.job_poll_seconds)
    while not stop.is_set():
        try:
            if not run_once(settings):
                stop.wait(settings.job_poll_seconds)
        except Exception:                                   # noqa: BLE001 - keep polling, log the traceback
            log.exception("worker loop error")
            stop.wait(settings.job_poll_seconds)
    log.info("worker stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
