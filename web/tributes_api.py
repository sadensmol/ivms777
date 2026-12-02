"""The Tributes page actions (design §11, §13): create a tribute for one person in the
background, show its stage and percent, and cancel it."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from web.deps import AppContext


@dataclass(slots=True, kw_only=True)
class TributeJob:
    """The running tribute job: who it is for, where it is, and its cancel flag."""

    person_id: int
    person_name: str
    stage: str = ""
    percent: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)


def register(app: FastAPI, context: Callable[[], AppContext]) -> None:
    # The running job, or None. `tribute_failure` names the person whose last tribute
    # could not be written, or None. `await_tribute` is a test seam: it joins the job.
    app.state.tribute_job = None
    app.state.tribute_failure = None
    app.state.tribute_build_thread = None

    def await_tribute() -> None:
        thread = app.state.tribute_build_thread
        if thread is not None:
            thread.join()

    app.state.await_tribute = await_tribute

    @app.post("/organize/tributes", response_class=HTMLResponse)
    def tribute_create() -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/organize/tributes/progress", response_class=HTMLResponse)
    def tribute_progress() -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/organize/tributes/cancel", response_class=HTMLResponse)
    def tribute_cancel() -> HTMLResponse:
        return HTMLResponse("")
