"""The login gate and the account pages: /login, /signup, /logout (design §3.2).

The gate runs in front of every route. It finds the request's account from the
session cookie and sets `current_owner()` for the request, so every query of the
request filters on that account. A request with no session gets the login page (a
page), or a 401 (an HTMX call, `/api/*`).
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.types import ASGIApp, Receive, Scope, Send

from accounts.store import (
    MIN_PASSWORD_LENGTH,
    SESSION_DAYS,
    Account,
    SignupRefused,
    account_for_session,
    authenticate,
    create_account,
    end_session,
    has_accounts,
    start_session,
)
from i18n import get_ui_language, translate
from web.deps import AppContext

SESSION_COOKIE = "ivms777_session"
NO_TOKENS = "You have no free tokens left. Ask the administrator for more."
_PUBLIC_PATHS = frozenset({"/login", "/signup", "/api/status"})
_PUBLIC_PREFIXES = ("/static/", "/s/")

_owner: ContextVar[int] = ContextVar("ivms777_owner")
_login: ContextVar[str | None] = ContextVar("ivms777_login", default=None)


def current_owner() -> int:
    """The account the request works for. Raises `LookupError` outside a request: a
    background thread takes its owner when it is started, never from here."""
    return _owner.get()


@contextmanager
def working_for(owner_id: int) -> Iterator[None]:
    """Run the block as `owner_id`: a shared page (/s/) works for the account that made
    the link, not for whoever opens it (design §3.2)."""
    token = _owner.set(owner_id)
    try:
        yield
    finally:
        _owner.reset(token)


def current_account() -> Account | None:
    return None


def current_login() -> str | None:
    """The logged-in login name, or None when login is off or nobody is logged in."""
    return _login.get()


def safe_next(target: str | None) -> str:
    """`target` when it is a path on this site, else `/` — never another site."""
    if not target:
        return "/"
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not target.startswith("/") or target.startswith("//") \
            or "\\" in target:
        return "/"
    return target


class LoginGate:
    """ASGI middleware. Pure ASGI rather than `BaseHTTPMiddleware`, so the chat's
    streamed answer passes through untouched."""

    def __init__(self, app: ASGIApp, context: Callable[[], AppContext]) -> None:
        self.app = app
        self._context = context

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        ctx = self._context()
        account: Account | None = None
        if ctx.settings.require_login:
            request = Request(scope)
            token = request.cookies.get(SESSION_COOKIE)
            if token:
                # `ctx.conn` is read on the pool thread: each thread owns its connection.
                account = await run_in_threadpool(lambda: account_for_session(ctx.conn, token))
            if account is None and not _is_public(request.url.path):
                await _refusal(request)(scope, receive, send)
                return
        owner_token = _owner.set(account.id if account else ctx.settings.owner_id)
        login_token = _login.set(account.login if account else None)
        try:
            await self.app(scope, receive, send)
        finally:
            _login.reset(login_token)
            _owner.reset(owner_token)


def _is_public(path: str) -> bool:
    return path in _PUBLIC_PATHS or path.startswith(_PUBLIC_PREFIXES)


def _login_url(target: str | None) -> str:
    target = safe_next(target)
    return "/login" if target == "/" else f"/login?{urlencode({'next': target})}"


def _refusal(request: Request) -> Response:
    if request.headers.get("HX-Request"):
        current = request.headers.get("HX-Current-URL", "")
        parts = urlsplit(current)
        page = f"{parts.path}?{parts.query}" if parts.query else parts.path
        return Response(status_code=401, headers={"HX-Redirect": _login_url(page)})
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Log in first."}, status_code=401)
    if request.method in ("GET", "HEAD"):
        asked = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(_login_url(asked), status_code=303)
    return RedirectResponse("/login", status_code=303)


def register(
    app: FastAPI, context: Callable[[], AppContext], templates: Jinja2Templates
) -> None:
    app.add_middleware(LoginGate, context=context)
    templates.env.globals["account_login"] = current_login

    def _language() -> str:
        return get_ui_language(context().conn, current_owner())

    def _form(request: Request, template: str, *, status: int = 200, **values) -> HTMLResponse:
        return templates.TemplateResponse(
            request, template,
            {"min_password": MIN_PASSWORD_LENGTH, "login": "", "next": "", "error": None,
             **values},
            status_code=status,
        )

    def _logged_in(account: Account, target: str) -> RedirectResponse:
        token = start_session(context().conn, account.id)
        response = RedirectResponse(safe_next(target), status_code=303)
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 86_400,
                            httponly=True, samesite="lax", path="/")
        return response

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "") -> HTMLResponse:
        return _form(request, "login.html", next=safe_next(next))

    @app.post("/login")
    def login(
        request: Request,
        login: str = Form(default=""),
        password: str = Form(default=""),
        next: str = Form(default=""),
    ) -> Response:
        target = next or request.query_params.get("next", "")
        account = authenticate(context().conn, login.strip(), password)
        if account is None:
            refusal = translate(_language(), "The login or the password is wrong.")
            return _form(request, "login.html", status=401, login=login.strip(),
                         next=safe_next(target), error=refusal)
        return _logged_in(account, target)

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request) -> HTMLResponse:
        return _form(request, "signup.html", first=not has_accounts(context().conn))

    @app.post("/signup")
    def signup(
        request: Request, login: str = Form(default=""), password: str = Form(default="")
    ) -> Response:
        conn = context().conn
        try:
            account = create_account(conn, login.strip(), password)
        except SignupRefused as refused:
            return _form(request, "signup.html", status=400, login=login.strip(),
                         first=not has_accounts(conn), error=refused.translated(_language()))
        return _logged_in(account, "/")

    @app.get("/admin/accounts", response_class=HTMLResponse)
    def admin_accounts(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/admin/accounts/{account_id}/tokens")
    def admin_grant_tokens(account_id: int, amount: str = Form(default="")) -> Response:
        return HTMLResponse("")

    @app.post("/logout")
    def logout(request: Request) -> RedirectResponse:
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            end_session(context().conn, token)
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response
