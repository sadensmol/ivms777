"""The stacks review page (design §6.3, §13): the grid `/stacks`, its stack cards and the
stacking job line.

Every action is an htmx POST answered with the stack card in place; none pushes history.
Every lookup is scoped to the owner.
"""

from collections.abc import Callable

from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from web.deps import AppContext


def register(
    app: FastAPI,
    context: Callable[[], AppContext],
    templates: Jinja2Templates,
) -> None:
    @app.get("/stacks", response_class=HTMLResponse)
    def stacks_page() -> HTMLResponse:
        return HTMLResponse("")

    @app.get("/stacks/job", response_class=HTMLResponse)
    def stacks_job() -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/stacks/run", response_class=HTMLResponse)
    def stacks_run() -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/stacks/cancel", response_class=HTMLResponse)
    def stacks_cancel() -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/stacks/{stack_id}/cover", response_class=HTMLResponse)
    def stacks_cover(stack_id: int, photo_id: int = Form(...)) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/stacks/{stack_id}/remove", response_class=HTMLResponse)
    def stacks_remove(stack_id: int, photo_id: int = Form(...)) -> HTMLResponse:
        return HTMLResponse("")
