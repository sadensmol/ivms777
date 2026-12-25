"""The stacks review page (design §6.3, §13): the grid `/stacks`, its stack cards and the
stacking job line.

Every action is an htmx POST answered with the stack card or the job line in place; none
pushes history. A card action names a photo, and it acts on the stack that holds the photo
NOW: a stacking run replaces the stacks and their ids, so the id an open page knows can be
gone. A photo in no stack of the owner answers 404 with the "no longer a stack" card, which
the card swaps in.
"""

import sqlite3
import threading
from collections.abc import Callable

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from ingest.stacks import (
    StackNotFound,
    StackOutcome,
    choose_cover,
    get_stack,
    job_status,
    list_stacks,
    params_from,
    remove_from_stack,
    request_cancel,
    request_run,
    run_stacking,
    stack_of_photo,
    stacking_due,
)
from web.accounts_api import current_owner
from web.deps import AppContext

StackAction = Callable[[sqlite3.Connection, int, int], None]


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    def _job_line(request: Request) -> HTMLResponse:
        ctx = context()
        return templates.TemplateResponse(
            request, "_stack_job.html",
            {"stack_job": job_status(ctx.conn, current_owner())},
        )

    def _card(request: Request, stack_id: int, status_code: int = 200) -> HTMLResponse:
        ctx = context()
        return templates.TemplateResponse(
            request, "_stack_card.html",
            {"stack": get_stack(ctx.conn, current_owner(), stack_id),
             "stack_id": stack_id},
            status_code=status_code,
        )

    def _act(request: Request, stack_id: int, photo_id: int, action: StackAction) -> HTMLResponse:
        # `stack_id` is only the card the page shows; a run may have renumbered it.
        ctx = context()
        owner_id = current_owner()
        stack = stack_of_photo(ctx.conn, owner_id, photo_id)
        if stack is None:
            return _card(request, stack_id, status_code=404)
        try:
            action(ctx.conn, owner_id, photo_id)
        except StackNotFound:
            # A run replaced the stacks between the lookup and the action.
            return _card(request, stack_id, status_code=404)
        return _card(request, stack.stack_id)

    @app.get("/stacks", response_class=HTMLResponse)
    def stacks_page(request: Request) -> HTMLResponse:
        ctx = context()
        owner_id = current_owner()
        return templates.TemplateResponse(
            request, "stacks.html",
            {"stacks": list_stacks(ctx.conn, owner_id),
             "stack_job": job_status(ctx.conn, owner_id)},
        )

    @app.get("/stacks/job", response_class=HTMLResponse)
    def stacks_job(request: Request) -> HTMLResponse:
        return _job_line(request)

    @app.post("/stacks/run", response_class=HTMLResponse)
    def stacks_run(request: Request) -> HTMLResponse:
        ctx = context()
        owner_id = current_owner()
        request_run(ctx.conn, owner_id)
        if ctx.settings.inline_drain:
            # No worker in a single-process run: run the queued job on a thread of its own,
            # on that thread's own connection (the memories rebuild pattern, §11).
            params = params_from(ctx.settings)

            def run() -> None:
                # A run outdated by a library change queues itself again (SKIPPED).
                while (stacking_due(ctx.conn, owner_id, params)
                       and run_stacking(ctx.conn, owner_id, params) == StackOutcome.SKIPPED):
                    pass

            threading.Thread(target=run, daemon=True).start()
        return _job_line(request)

    @app.post("/stacks/cancel", response_class=HTMLResponse)
    def stacks_cancel(request: Request) -> HTMLResponse:
        ctx = context()
        request_cancel(ctx.conn, current_owner())
        return _job_line(request)

    @app.post("/stacks/{stack_id}/cover", response_class=HTMLResponse)
    def stacks_cover(request: Request, stack_id: int, photo_id: int = Form(...)) -> HTMLResponse:
        return _act(request, stack_id, photo_id, choose_cover)

    @app.post("/stacks/{stack_id}/remove", response_class=HTMLResponse)
    def stacks_remove(request: Request, stack_id: int, photo_id: int = Form(...)) -> HTMLResponse:
        return _act(request, stack_id, photo_id, remove_from_stack)
