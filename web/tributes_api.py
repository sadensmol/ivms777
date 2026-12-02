"""The Tributes page actions (design §11, §13): create a tribute for one person in the
background, show its stage and percent, and cancel it.

One job runs at a time. A second Create never meets a dead end: it cancels the running
job and runs next (CLAUDE.md "Long jobs need a real progress bar and a cancel").
"""

import html
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse

from albums.memory_store import add_tribute, current_signature
from albums.tribute import (
    CHOOSING,
    MIN_TRIBUTE_PHOTOS,
    compose_tribute,
    tribute_people,
    tribute_photos,
)
from i18n import get_ui_language, translate
from ingest.people import get_person
from web.deps import AppContext
from web.people_api import PERSON_NOT_FOUND

logger = logging.getLogger(__name__)

TRIBUTES_URL = "/organize?by=tributes"
PROGRESS_URL = "/organize/tributes/progress"
CANCEL_URL = "/organize/tributes/cancel"


@dataclass(slots=True, kw_only=True)
class TributeJob:
    """The running tribute job: who it is for, where it is, and its cancel flag."""

    person_id: int
    person_name: str
    stage: str = ""
    percent: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)


def progress_html(job: TributeJob, language: str) -> str:
    """The job's stage, person and percent, with Cancel. It polls itself while the job runs."""
    line = translate(language, "{stage} for {name}… {percent}%",
                     stage=translate(language, job.stage), name=job.person_name,
                     percent=job.percent)
    cancel = translate(language, "Cancel")
    return (
        f'<div class="tribute-progress" hx-get="{PROGRESS_URL}" hx-trigger="every 1500ms"'
        f' hx-swap="outerHTML"><span class="muted">{html.escape(line)}</span>'
        f'<form method="post" action="{CANCEL_URL}"><button type="submit">'
        f"{html.escape(cancel)}</button></form></div>"
    )


def register(
    app: FastAPI, context: Callable[[], AppContext], planner_model: Callable[[], str]
) -> None:
    # The running job, or None, and the one waiting to run next. `tribute_failure` names
    # the person whose last tribute could not be written, or None. `await_tribute` is a
    # test seam: it joins the job thread.
    app.state.tribute_job = None
    app.state.tribute_queued = None
    app.state.tribute_failure = None
    app.state.tribute_build_thread = None
    lock = threading.Lock()

    def await_tribute() -> None:
        thread = app.state.tribute_build_thread
        if thread is not None:
            thread.join()

    app.state.await_tribute = await_tribute

    def run(job: TributeJob) -> None:
        # ctx.conn is thread-local (§5), so this thread uses its own connection.
        ctx = context()
        owner_id = ctx.settings.owner_id
        client = app.state.inference_override or ctx.settings.build_inference_client()[0]

        def on_progress(stage: str, percent: int) -> None:
            job.stage, job.percent = stage, percent

        try:
            photo_ids = tribute_photos(ctx.conn, owner_id, job.person_id)
            person = get_person(ctx.conn, owner_id, job.person_id)
            memory = None
            if person is not None and len(photo_ids) >= MIN_TRIBUTE_PHOTOS:
                memory = compose_tribute(
                    ctx.conn, client, planner_model(), owner_id, person, photo_ids,
                    signature=current_signature(ctx.conn, owner_id),
                    progress=on_progress, cancelled=job.cancel.is_set,
                )
            if job.cancel.is_set():
                logger.info("tribute for person %s cancelled", job.person_id)
                return
            if memory is None:
                app.state.tribute_failure = job.person_name
                return
            group_id = add_tribute(ctx.conn, owner_id, memory)
            logger.info("tribute %s written for person %s", group_id, job.person_id)
        except Exception:  # a failed tribute must not kill the job thread silently
            logger.exception("tribute for person %s failed", job.person_id)
            app.state.tribute_failure = job.person_name

    def work(job: TributeJob | None) -> None:
        while job is not None:
            run(job)
            with lock:
                job = app.state.tribute_queued
                app.state.tribute_queued = None
                app.state.tribute_job = job

    @app.post("/organize/tributes")
    def tribute_create(person_id: int = Form(...)) -> RedirectResponse:
        ctx = context()
        owner_id = ctx.settings.owner_id
        person = get_person(ctx.conn, owner_id, person_id)
        if person is None:
            raise HTTPException(status_code=404, detail=PERSON_NOT_FOUND)
        # One tribute per person: a stale page asking again is sent back to the grid.
        if person_id in tribute_people(ctx.conn, owner_id):
            return RedirectResponse(TRIBUTES_URL, status_code=303)
        job = TributeJob(person_id=person.id, person_name=person.name, stage=CHOOSING)
        app.state.tribute_failure = None
        with lock:
            running = app.state.tribute_job
            if running is not None:
                running.cancel.set()
                app.state.tribute_queued = job
                return RedirectResponse(TRIBUTES_URL, status_code=303)
            app.state.tribute_job = job
            thread = threading.Thread(target=work, args=(job,), daemon=True)
            app.state.tribute_build_thread = thread
        thread.start()
        return RedirectResponse(TRIBUTES_URL, status_code=303)

    @app.get("/organize/tributes/progress", response_class=HTMLResponse)
    def tribute_progress() -> HTMLResponse:
        # Polled while a job runs. When it ends, reload the page so the new tribute, or
        # the reason there is none, shows.
        job = app.state.tribute_job
        if job is None:
            return HTMLResponse("", headers={"HX-Refresh": "true"})
        ctx = context()
        return HTMLResponse(progress_html(job, get_ui_language(ctx.conn, ctx.settings.owner_id)))

    @app.post("/organize/tributes/cancel")
    def tribute_cancel() -> RedirectResponse:
        with lock:
            app.state.tribute_queued = None
            running = app.state.tribute_job
            if running is not None:
                running.cancel.set()
        return RedirectResponse(TRIBUTES_URL, status_code=303)
