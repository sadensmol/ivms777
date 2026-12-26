"""The login gate and the account pages: /login, /signup, /logout (design §3.2).

The gate runs in front of every route. It finds the request's account from the
session cookie and sets `current_owner()` for the request, so every query of the
request filters on that account. A request with no session gets the login page (a
page), or a 401 (an HTMX call, `/api/*`).
"""

import hmac
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.types import ASGIApp, Receive, Scope, Send

from accounts.store import (
    MAX_GRANT,
    MIN_PASSWORD_LENGTH,
    SESSION_DAYS,
    Account,
    SignupRefused,
    account_for_session,
    authenticate,
    create_account,
    csrf_token,
    end_session,
    grant_tokens,
    has_accounts,
    list_accounts,
    spend_token,
    start_session,
    tokens_left,
)
from accounts.turnstile import FORM_FIELD as TURNSTILE_FIELD
from i18n import UserMessage, get_ui_language, translate
from web.deps import AppContext

SESSION_COOKIE = "ivms777_session"
CHALLENGE_COOKIE = "ivms777_challenge"
CSRF_FIELD = "csrf"
CSRF_HEADER = "X-CSRF-Token"
NO_TOKENS = "You have no free tokens left. Ask the administrator for more."
EMAIL_NOT_SET_UP = (
    "Account email is not set up. The administrator must set the Cloudflare email settings.")
_PUBLIC_PATHS = frozenset({
    "/login", "/signup", "/api/status", "/login/email", "/login/code", "/login/code/resend",
    "/password/forgot", "/password/reset", "/password/reset/resend",
})
_PUBLIC_PREFIXES = ("/static/", "/s/")
_AMOUNT = re.compile(r"[0-9]{1,6}")

logger = logging.getLogger(__name__)

_owner: ContextVar[int] = ContextVar("ivms777_owner")
_login: ContextVar[str | None] = ContextVar("ivms777_login", default=None)
_account: ContextVar[Account | None] = ContextVar("ivms777_account", default=None)
_csrf: ContextVar[str | None] = ContextVar("ivms777_csrf", default=None)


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
    """The logged-in account, or None when login is off or nobody is logged in."""
    return _account.get()


def spend_for(ctx: AppContext, action: str) -> bool:
    """Take one token of the request's account for `action` (design §3.2). False when
    the account has none left. The administrator, and the app with login off, never
    pay."""
    account = current_account()
    if account is None or account.is_admin:
        return True
    if not spend_token(ctx.conn, account.id, ctx.settings.free_tokens):
        logger.info("account %s has no token left for %s", account.id, action)
        return False
    logger.info("account %s spent a token on %s", account.id, action)
    return True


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
        token: str | None = None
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
        account_token = _account.set(account)
        csrf_reset = _csrf.set(csrf_token(token) if account and token else None)
        try:
            await self.app(scope, receive, send)
        finally:
            _csrf.reset(csrf_reset)
            _account.reset(account_token)
            _login.reset(login_token)
            _owner.reset(owner_token)


def current_csrf() -> str:
    """The request's same-origin marker for a page to send back, or "" without a
    session (login off)."""
    return _csrf.get() or ""


def lacks_same_origin_marker(request: Request, sent: str | None) -> bool:
    """True when a logged-in request does not carry its session's marker (design §3.2),
    as `sent` (a query or form field) or the `X-CSRF-Token` header."""
    expected = _csrf.get()
    if expected is None:
        return False
    given = sent or request.headers.get(CSRF_HEADER, "")
    return not hmac.compare_digest(given.encode("ascii", "replace"), expected.encode("ascii"))


def nav_tokens(ctx: AppContext, account: Account | None) -> int | None:
    """The tokens left the nav shows (design §3.2): None for the administrator and
    with login off, who have no count."""
    if account is None or account.is_admin:
        return None
    return tokens_left(ctx.conn, account.id, ctx.settings.free_tokens)


def is_cross_site(request: Request) -> bool:
    """True when another site sent the request (design §3.2). A request without these
    headers (an old browser, a script) is not refused."""
    if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return True
    origin = request.headers.get("origin")
    return origin is not None and urlsplit(origin).netloc != request.headers.get("host")


def _is_admin() -> bool:
    account = current_account()
    return account is not None and account.is_admin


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
    templates.env.globals["account_is_admin"] = _is_admin
    templates.env.globals["csrf_token"] = current_csrf
    templates.env.globals["account_tokens"] = lambda: nav_tokens(context(), current_account())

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
        turnstile: str = Form(default="", alias=TURNSTILE_FIELD),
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
        request: Request,
        login: str = Form(default=""),
        password: str = Form(default=""),
        password_repeat: str = Form(default=""),
        email: str = Form(default=""),
        turnstile: str = Form(default="", alias=TURNSTILE_FIELD),
    ) -> Response:
        conn = context().conn
        try:
            account = create_account(conn, login.strip(), password)
        except SignupRefused as refused:
            return _form(request, "signup.html", status=400, login=login.strip(),
                         first=not has_accounts(conn), error=refused.translated(_language()))
        return _logged_in(account, "/")

    @app.get("/login/email", response_class=HTMLResponse)
    def login_email_page(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/login/email")
    def login_email(request: Request, email: str = Form(default="")) -> Response:
        return HTMLResponse("")

    @app.get("/login/code", response_class=HTMLResponse)
    def login_code_page(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/login/code")
    def login_code(request: Request, code: str = Form(default="")) -> Response:
        return HTMLResponse("")

    @app.post("/login/code/resend")
    def login_code_resend(request: Request) -> Response:
        return HTMLResponse("")

    @app.get("/password/forgot", response_class=HTMLResponse)
    def password_forgot_page(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/password/forgot")
    def password_forgot(
        request: Request,
        login: str = Form(default=""),
        turnstile: str = Form(default="", alias=TURNSTILE_FIELD),
    ) -> Response:
        return HTMLResponse("")

    @app.get("/password/reset", response_class=HTMLResponse)
    def password_reset_page(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/password/reset")
    def password_reset(
        request: Request,
        code: str = Form(default=""),
        password: str = Form(default=""),
        password_repeat: str = Form(default=""),
    ) -> Response:
        return HTMLResponse("")

    @app.post("/password/reset/resend")
    def password_reset_resend(request: Request) -> Response:
        return HTMLResponse("")

    @app.get("/account", response_class=HTMLResponse)
    def account_page(request: Request) -> HTMLResponse:
        return HTMLResponse("")

    @app.post("/account/password")
    def account_password(
        request: Request,
        current_password: str = Form(default=""),
        password: str = Form(default=""),
        password_repeat: str = Form(default=""),
        csrf: str = Form(default=""),
    ) -> Response:
        return HTMLResponse("")

    @app.post("/account/email")
    def account_email(
        request: Request,
        email: str = Form(default=""),
        password: str = Form(default=""),
        csrf: str = Form(default=""),
    ) -> Response:
        return HTMLResponse("")

    def _require_admin() -> None:
        if not context().settings.require_login:
            raise HTTPException(status_code=404)
        if not _is_admin():
            raise HTTPException(status_code=403)

    @app.get("/admin/accounts", response_class=HTMLResponse)
    def admin_accounts(request: Request) -> HTMLResponse:
        _require_admin()
        ctx = context()
        return templates.TemplateResponse(request, "admin_accounts.html", {
            "accounts": list_accounts(ctx.conn), "free_tokens": ctx.settings.free_tokens,
            "max_grant": MAX_GRANT})

    @app.post("/admin/accounts/{account_id}/tokens")
    def admin_grant_tokens(request: Request, account_id: int, amount: str = Form(default=""),
                           csrf: str = Form(default="")) -> Response:
        _require_admin()
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        given = amount.strip()
        if not _AMOUNT.fullmatch(given) or not 1 <= int(given) <= MAX_GRANT:
            raise HTTPException(status_code=400, detail=UserMessage(
                "The amount is a whole number from 1 to {limit}.", limit=MAX_GRANT))
        if not grant_tokens(context().conn, account_id, int(given)):
            raise HTTPException(status_code=404)
        logger.info("administrator %s granted %s tokens to account %s",
                    current_owner(), given, account_id)
        return RedirectResponse("/admin/accounts", status_code=303)

    @app.post("/logout")
    def logout(request: Request) -> RedirectResponse:
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            end_session(context().conn, token)
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response
