"""The stacks review page (design §6.3, §13): the grid `/stacks`, its stack cards and the
stacking job line.

Every action is an htmx POST answered with the stack card or the job line in place; none
pushes history. Every lookup is scoped to the owner: another owner's stack is 404.
"""

import threading
from collections.abc import Callable

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from ingest.stacks import (
    StackNotFound,
    choose_cover,
    get_stack,
    job_status,
    list_stacks,
    params_from,
    remove_from_stack,
    request_cancel,
    request_run,
    run_stacking,
    stacking_due,
)
from web.deps import AppContext

NOT_IN_STACK = "This photo is in no stack."


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    def _job_line(request: Request) -> HTMLResponse:
        ctx = context()
        return templates.TemplateResponse(
            request, "_stack_job.html",
            {"stack_job": job_status(ctx.conn, ctx.settings.owner_id)},
        )

    def _card(request: Request, stack_id: int) -> HTMLResponse:
        ctx = context()
        return templates.TemplateResponse(
            request, "_stack_card.html",
            {"stack": get_stack(ctx.conn, ctx.settings.owner_id, stack_id),
             "stack_id": stack_id},
        )

    def _member_of(stack_id: int, photo_id: int) -> None:
        ctx = context()
        stack = get_stack(ctx.conn, ctx.settings.owner_id, stack_id)
        if stack is None or photo_id not in stack.photo_ids:
            raise HTTPException(status_code=404, detail=StackNotFound(NOT_IN_STACK))

    @app.get("/stacks", response_class=HTMLResponse)
    def stacks_page(request: Request) -> HTMLResponse:
        ctx = context()
        owner_id = ctx.settings.owner_id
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
        owner_id = ctx.settings.owner_id
        request_run(ctx.conn, owner_id)
        if ctx.settings.inline_drain:
            # No worker in a single-process run: run the queued job on a thread of its own,
            # on that thread's own connection (the memories rebuild pattern, §11).
            params = params_from(ctx.settings)

            def run() -> None:
                if stacking_due(ctx.conn, owner_id, params):
                    run_stacking(ctx.conn, owner_id, params)

            threading.Thread(target=run, daemon=True).start()
        return _job_line(request)

    @app.post("/stacks/cancel", response_class=HTMLResponse)
    def stacks_cancel(request: Request) -> HTMLResponse:
        ctx = context()
        request_cancel(ctx.conn, ctx.settings.owner_id)
        return _job_line(request)

    @app.post("/stacks/{stack_id}/cover", response_class=HTMLResponse)
    def stacks_cover(request: Request, stack_id: int, photo_id: int = Form(...)) -> HTMLResponse:
        _member_of(stack_id, photo_id)
        ctx = context()
        choose_cover(ctx.conn, ctx.settings.owner_id, photo_id)
        return _card(request, stack_id)

    @app.post("/stacks/{stack_id}/remove", response_class=HTMLResponse)
    def stacks_remove(request: Request, stack_id: int, photo_id: int = Form(...)) -> HTMLResponse:
        _member_of(stack_id, photo_id)
        ctx = context()
        remove_from_stack(ctx.conn, ctx.settings.owner_id, photo_id)
        return _card(request, stack_id)
