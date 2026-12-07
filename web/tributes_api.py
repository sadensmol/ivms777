"""The Tributes page actions (design §11, §13): review a person's photos with suggested
stories, create a tribute from the chosen photos and a story in the background, show its
stage and percent, and cancel it.

One job runs at a time. A second Create of the same account never meets a dead end: it
cancels that account's running job and runs next (CLAUDE.md "Long jobs need a real
progress bar and a cancel"). A job belongs to the account that asked for it (§3.2):
another account's Create waits in line behind it and never cancels it, and progress and
Cancel show and stop only the account's own job.

The suggested stories are a job of their own, one per account: a review page never
cancels a tribute being written, and a new request of the account cancels its old one.
"""

import html
import logging
import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from albums.memory_store import add_tribute, current_signature
from albums.tribute import (
    CHOOSING,
    MAX_TRIBUTE_PHOTOS,
    MIN_TRIBUTE_PHOTOS,
    SUGGESTING,
    compose_tribute,
    person_tribute_photos,
    suggest_tribute_prompts,
    tribute_photos,
)
from feed.ideas import MAX_IDEA_CHARS, normalised, set_idea
from i18n import UserMessage, get_ui_language, translate
from inference.client import InferenceClient
from ingest.people import Person, get_person
from web.accounts_api import current_owner
from web.deps import AppContext
from web.people_api import PERSON_NOT_FOUND
from web.translation import translation_context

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
# Where the suggestion call stands while it runs: one call, so one step.
SUGGEST_PERCENT = 30


@dataclass(slots=True, kw_only=True)
class TributeJob:
    """A tribute job: whose it is, who it is for, the chosen photos and story, where it
    is, and its cancel flag."""

    owner_id: int
    person_id: int
    person_name: str
    photo_ids: list[int]
    prompt: str = ""
    stage: str = ""
    percent: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)


@dataclass(slots=True, kw_only=True)
class SuggestJob:
    """A suggestion job of one account: the person, the chosen photos, the language the
    stories are written in, where it is, and the stories once it ended (none = failed)."""

    owner_id: int
    person_id: int
    photo_ids: list[int]
    language: str
    percent: int = SUGGEST_PERCENT
    done: bool = False
    prompts: list[str] = field(default_factory=list)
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


def chosen_photos(
    conn: sqlite3.Connection, owner_id: int, person: Person, photo_ids: Sequence[int] | None
) -> list[int]:
    """The photos a tribute or its suggestions are made from, oldest first: the chosen
    ones, or the default 24 when the post made no choice (`None`: a create that posts only
    the person). A choice of fewer than 2 or more than 24 photos, or of a photo that is no
    captioned main photo of the person, is refused with 422 (§11). The review form always
    posts `choice`, so no box checked there is an empty choice, refused, never the default."""
    if photo_ids is None:
        return tribute_photos(conn, owner_id, person.id)
    chosen = set(photo_ids)
    if len(chosen) < MIN_TRIBUTE_PHOTOS:
        raise HTTPException(status_code=422, detail=UserMessage(
            "Choose at least {count} photos.", count=MIN_TRIBUTE_PHOTOS))
    if len(chosen) > MAX_TRIBUTE_PHOTOS:
        raise HTTPException(status_code=422, detail=UserMessage(
            "Choose at most {count} photos.", count=MAX_TRIBUTE_PHOTOS))
    offered = person_tribute_photos(conn, owner_id, person.id)
    if not chosen <= set(offered):
        raise HTTPException(status_code=422, detail=UserMessage(
            "A chosen photo is not one of {name}'s photos.", name=person.name))
    return [photo_id for photo_id in offered if photo_id in chosen]


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    planner_model: Callable[[], str],
    templates: Jinja2Templates,
) -> None:
    # The running job, or None, and the jobs waiting to run next: one per account, in
    # the order asked (§3.2). `tribute_failures` names, per account, the person whose
    # last tribute could not be written. `await_tribute` is a test seam: it joins the
    # job thread.
    app.state.tribute_job = None
    app.state.tribute_waiting = []
    app.state.tribute_failures = {}
    app.state.tribute_build_thread = None
    # Each account's suggestion job (§11), and the threads that run them.
    app.state.tribute_suggestions = {}
    app.state.tribute_suggestion_threads = []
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
        with lock:
            threads = list(app.state.tribute_suggestion_threads)
        for thread in threads:
            thread.join()

    app.state.await_tribute_suggestions = await_tribute_suggestions

    def inference_client(ctx: AppContext) -> InferenceClient:
        return app.state.inference_override or ctx.settings.build_inference_client()[0]

    def run(job: TributeJob) -> None:
        # ctx.conn is thread-local (§5), so this thread uses its own connection.
        ctx = context()
        owner_id = job.owner_id

        def on_progress(stage: str, percent: int) -> None:
            job.stage, job.percent = stage, percent

        try:
            person = get_person(ctx.conn, owner_id, job.person_id)
            memory = None
            if person is not None and len(job.photo_ids) >= MIN_TRIBUTE_PHOTOS:
                memory = compose_tribute(
                    ctx.conn, inference_client(ctx), planner_model(), owner_id, person,
                    job.photo_ids, signature=current_signature(ctx.conn, owner_id),
                    progress=on_progress, cancelled=job.cancel.is_set, prompt=job.prompt,
                )
            if job.cancel.is_set():
                logger.info("tribute for person %s cancelled", job.person_id)
                return
            if memory is None:
                app.state.tribute_failures[owner_id] = job.person_name
                return
            group_id = add_tribute(ctx.conn, owner_id, memory)
            # The story the tribute was told from is its film's first idea (§11.1).
            idea = memory.prompt or memory.description
            if len(normalised(idea)) <= MAX_IDEA_CHARS:
                set_idea(ctx.conn, group_id, idea)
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

    def owners_person(ctx: AppContext, owner_id: int, person_id: int) -> Person:
        person = get_person(ctx.conn, owner_id, person_id)
        if person is None:
            raise HTTPException(status_code=404, detail=PERSON_NOT_FOUND)
        return person

    @app.post("/organize/tributes")
    def tribute_create(
        person_id: int = Form(...),
        photo_ids: Annotated[list[int] | None, Form()] = None,
        prompt: str | None = Form(default=None),
        choice: str | None = Form(default=None),
    ) -> RedirectResponse:
        ctx = context()
        owner_id = current_owner()
        person = owners_person(ctx, owner_id, person_id)
        story = normalised(prompt or "")
        if len(story) > MAX_IDEA_CHARS:
            raise HTTPException(status_code=422, detail=UserMessage(
                "The story is longer than this app allows: {length} characters, at most "
                "{limit}.", length=len(story), limit=MAX_IDEA_CHARS))
        posted = photo_ids if photo_ids is not None or choice is None else []
        job = TributeJob(owner_id=owner_id, person_id=person.id, person_name=person.name,
                         photo_ids=chosen_photos(ctx.conn, owner_id, person, posted),
                         prompt=story, stage=CHOOSING)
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
    def tribute_review(request: Request, person_id: int) -> HTMLResponse:
        # The review page of one person (§11, §13): their photos, suggestions, the story.
        ctx = context()
        owner_id = current_owner()
        person = owners_person(ctx, owner_id, person_id)
        checked = set(tribute_photos(ctx.conn, owner_id, person.id))
        return templates.TemplateResponse(
            request,
            "tribute_review.html",
            {
                "person": person,
                "photo_ids": person_tribute_photos(ctx.conn, owner_id, person.id),
                "checked": checked,
                "min_photos": MIN_TRIBUTE_PHOTOS,
                "max_photos": MAX_TRIBUTE_PHOTOS,
                "max_story": MAX_IDEA_CHARS,
            },
        )

    def stories_html(job: SuggestJob | None, language: str) -> HTMLResponse:
        """The suggestion region of the review page for the account's job: running,
        its stories, its failure, or none yet."""
        return HTMLResponse(templates.get_template("_tribute_stories.html").render(
            {"job": job, "stage": SUGGESTING}
            | translation_context(language)
        ))

    def suggest(job: SuggestJob) -> None:
        ctx = context()
        try:
            person = get_person(ctx.conn, job.owner_id, job.person_id)
            prompts = [] if person is None else suggest_tribute_prompts(
                ctx.conn, inference_client(ctx), planner_model(), job.owner_id, person,
                job.photo_ids, language=job.language, cancelled=job.cancel.is_set,
            )
        except Exception:  # a failed suggestion must not kill its thread silently
            logger.exception("tribute stories for person %s failed", job.person_id)
            prompts = []
        with lock:
            job.prompts, job.percent, job.done = prompts, 100, True
            app.state.tribute_suggestion_threads = [
                thread for thread in app.state.tribute_suggestion_threads
                if thread is not threading.current_thread()
            ]

    @app.post("/organize/tributes/suggest", response_class=HTMLResponse)
    def tribute_suggest(
        person_id: int = Form(...),
        photo_ids: Annotated[list[int] | None, Form()] = None,
        choice: str | None = Form(default=None),
    ) -> HTMLResponse:
        ctx = context()
        owner_id = current_owner()
        person = owners_person(ctx, owner_id, person_id)
        language = get_ui_language(ctx.conn, owner_id)
        posted = photo_ids if photo_ids is not None or choice is None else []
        job = SuggestJob(owner_id=owner_id, person_id=person.id,
                         photo_ids=chosen_photos(ctx.conn, owner_id, person, posted),
                         language=language)
        thread = threading.Thread(target=suggest, args=(job,), daemon=True)
        with lock:
            previous = app.state.tribute_suggestions.get(owner_id)
            if previous is not None:
                previous.cancel.set()
            app.state.tribute_suggestions[owner_id] = job
            app.state.tribute_suggestion_threads.append(thread)
        thread.start()
        return stories_html(job, language)

    @app.get("/organize/tributes/suggest/progress", response_class=HTMLResponse)
    def tribute_suggest_progress() -> HTMLResponse:
        # Polled while the account's suggestion job runs; only the account's own (§3.2).
        owner_id = current_owner()
        job = app.state.tribute_suggestions.get(owner_id)
        return stories_html(job, get_ui_language(context().conn, owner_id))

    @app.post("/organize/tributes/suggest/cancel", response_class=HTMLResponse)
    def tribute_suggest_cancel() -> HTMLResponse:
        owner_id = current_owner()
        with lock:
            job = app.state.tribute_suggestions.pop(owner_id, None)
        if job is not None:
            job.cancel.set()
        return stories_html(None, get_ui_language(context().conn, owner_id))
