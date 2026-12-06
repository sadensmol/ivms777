"""The Tributes page actions (design §11, §13): create a tribute for one person in the
background, show its stage and percent, and cancel it.

One job runs at a time. A second Create of the same account never meets a dead end: it
cancels that account's running job and runs next (CLAUDE.md "Long jobs need a real
progress bar and a cancel"). A job belongs to the account that asked for it (§3.2):
another account's Create waits in line behind it and never cancels it, and progress and
Cancel show and stop only the account's own job.
"""

import html
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated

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
from web.accounts_api import current_owner
from web.deps import AppContext
from web.people_api import PERSON_NOT_FOUND

logger = logging.getLogger(__name__)

TRIBUTES_URL = "/organize?by=tributes"
CREATE_URL = "/organize/tributes"
PROGRESS_URL = "/organize/tributes/progress"
CANCEL_URL = "/organize/tributes/cancel"
REVIEW_URL = "/organize/tributes/new"
SUGGEST_URL = "/organize/tributes/suggest"
SUGGEST_PROGRESS_URL = "/organize/tributes/suggest/progress"
SUGGEST_CANCEL_URL = "/organize/tributes/suggest/cancel"
# The stage of a job that waits for another account's tribute to end.
WAITING = "waiting for another account's tribute"


@dataclass(slots=True, kw_only=True)
class TributeJob:
    """A tribute job: whose it is, who it is for, where it is, and its cancel flag."""

    owner_id: int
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
    # The running job, or None, and the jobs waiting to run next: one per account, in
    # the order asked (§3.2). `tribute_failures` names, per account, the person whose
    # last tribute could not be written. `await_tribute` is a test seam: it joins the
    # job thread.
    app.state.tribute_job = None
    app.state.tribute_waiting = []
    app.state.tribute_failures = {}
    app.state.tribute_build_thread = None
    lock = threading.Lock()

    def job_of(owner_id: int) -> TributeJob | None:
        """The account's own job, running or waiting, or None."""
        running = app.state.tribute_job
        if running is not None and running.owner_id == owner_id:
            return running
        return next((job for job in app.state.tribute_waiting if job.owner_id == owner_id),
                    None)

    app.state.tribute_job_of = job_of

    def await_tribute() -> None:
        thread = app.state.tribute_build_thread
        if thread is not None:
            thread.join()

    app.state.await_tribute = await_tribute

    def await_tribute_suggestions() -> None:
        return None

    app.state.await_tribute_suggestions = await_tribute_suggestions

    def run(job: TributeJob) -> None:
        # ctx.conn is thread-local (§5), so this thread uses its own connection.
        ctx = context()
        owner_id = job.owner_id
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
                app.state.tribute_failures[owner_id] = job.person_name
                return
            group_id = add_tribute(ctx.conn, owner_id, memory)
            logger.info("tribute %s written for person %s", group_id, job.person_id)
        except Exception:  # a failed tribute must not kill the job thread silently
            logger.exception("tribute for person %s failed", job.person_id)
            app.state.tribute_failures[owner_id] = job.person_name

    def work(job: TributeJob | None) -> None:
        while job is not None:
            run(job)
            with lock:
                job = app.state.tribute_waiting.pop(0) if app.state.tribute_waiting else None
                if job is not None:
                    job.stage = CHOOSING
                app.state.tribute_job = job

    @app.post("/organize/tributes")
    def tribute_create(
        person_id: int = Form(...),
        photo_ids: Annotated[list[int] | None, Form()] = None,
        prompt: str | None = Form(default=None),
    ) -> RedirectResponse:
        ctx = context()
        owner_id = current_owner()
        person = get_person(ctx.conn, owner_id, person_id)
        if person is None:
            raise HTTPException(status_code=404, detail=PERSON_NOT_FOUND)
        # One tribute per person: a stale page asking again is sent back to the grid.
        if person_id in tribute_people(ctx.conn, owner_id):
            return RedirectResponse(TRIBUTES_URL, status_code=303)
        job = TributeJob(owner_id=owner_id, person_id=person.id, person_name=person.name,
                         stage=CHOOSING)
        app.state.tribute_failures.pop(owner_id, None)
        with lock:
            running = app.state.tribute_job
            if running is not None:
                if running.owner_id == owner_id:
                    running.cancel.set()        # the account's own job is replaced
                else:
                    job.stage = WAITING         # another account's job runs on
                _wait(job)
                return RedirectResponse(TRIBUTES_URL, status_code=303)
            app.state.tribute_job = job
            thread = threading.Thread(target=work, args=(job,), daemon=True)
            app.state.tribute_build_thread = thread
        thread.start()
        return RedirectResponse(TRIBUTES_URL, status_code=303)

    def _wait(job: TributeJob) -> None:
        """Put `job` in line (under `lock`): it replaces the account's own waiting job in
        its place, else it waits last."""
        waiting = app.state.tribute_waiting
        for index, held in enumerate(waiting):
            if held.owner_id == job.owner_id:
                waiting[index] = job
                return
        waiting.append(job)

    @app.get("/organize/tributes/progress", response_class=HTMLResponse)
    def tribute_progress() -> HTMLResponse:
        # Polled while the account's job runs or waits. When it ends, reload the page so
        # the new tribute, or the reason there is none, shows.
        owner_id = current_owner()
        job = job_of(owner_id)
        if job is None:
            return HTMLResponse("", headers={"HX-Refresh": "true"})
        return HTMLResponse(progress_html(job, get_ui_language(context().conn, owner_id)))

    @app.post("/organize/tributes/cancel")
    def tribute_cancel() -> RedirectResponse:
        # Only the account's own job: another account's runs and waits on (§3.2).
        owner_id = current_owner()
        with lock:
            app.state.tribute_waiting = [
                job for job in app.state.tribute_waiting if job.owner_id != owner_id
            ]
            running = app.state.tribute_job
            if running is not None and running.owner_id == owner_id:
                running.cancel.set()
        return RedirectResponse(TRIBUTES_URL, status_code=303)

    @app.get("/organize/tributes/new", response_class=HTMLResponse)
    def tribute_review(person_id: int) -> HTMLResponse:
        # The review page of one person (§11, §13): their photos, suggestions, the story.
        return HTMLResponse("")

    @app.post("/organize/tributes/suggest", response_class=HTMLResponse)
    def tribute_suggest(
        person_id: int = Form(...),
        photo_ids: Annotated[list[int] | None, Form()] = None,
    ) -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/organize/tributes/suggest/progress", response_class=HTMLResponse)
    def tribute_suggest_progress() -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/organize/tributes/suggest/cancel", response_class=HTMLResponse)
    def tribute_suggest_cancel() -> HTMLResponse:
        return HTMLResponse("")
