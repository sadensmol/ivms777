"""The account pages (design §3.2): log in with a password and an emailed code, create an
account, add or change the email, restore a forgotten password and change the password.

Every login needs the password and a one-time code sent to the account's confirmed
email. Without the Cloudflare email settings these pages refuse with `EMAIL_NOT_SET_UP`;
there is no password-only login.
"""

import logging
import secrets
from collections.abc import Callable
from enum import Enum
from urllib.parse import urlencode

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from accounts import codes
from accounts.codes import (
    ChallengeParams,
    CheckResult,
    CodePurpose,
    PendingCode,
    SendRefused,
)
from accounts.mail import MailMessage, MailNotSent, missing_mail_settings
from accounts.store import (
    MIN_PASSWORD_LENGTH,
    SESSION_DAYS,
    Account,
    SignupRefused,
    account_by_id,
    account_by_name,
    authenticate,
    check_new_password,
    create_account,
    email_taken,
    end_sessions,
    has_accounts,
    parse_email,
    password_is,
    set_email,
    set_password,
    start_session,
)
from accounts.turnstile import FORM_FIELD as TURNSTILE_FIELD
from i18n import UserMessage, get_ui_language, translate
from web.accounts_api import (
    CHALLENGE_COOKIE,
    EMAIL_NOT_SET_UP,
    SESSION_COOKIE,
    current_account,
    current_owner,
    is_cross_site,
    lacks_same_origin_marker,
    safe_next,
)
from web.deps import AppContext

WRONG_PAIR = UserMessage("The login or the password is wrong.")
EMAIL_TAKEN = UserMessage("This email is used by another account.")
WRONG_CODE = UserMessage("The code is wrong or has expired.")
NOT_SENT = UserMessage("We could not send the email. Try again later.")
NOT_A_ROBOT = UserMessage("Confirm that you are not a robot and try again.")
SAME_ANSWER = UserMessage("If an account matches, we sent a code to its email.")
PASSWORD_CHANGED = UserMessage("Your password is changed. Log in with it.")
TOO_SOON = UserMessage("Wait a minute before you ask for another code.")
TOO_MANY = UserMessage("You asked for too many codes today. Try again tomorrow.")
CODE_SENT = UserMessage("We sent a new code.")
RESET_RESENT = UserMessage(
    "If an account matches, we sent it a new code. A new code goes at most once a minute.")
NOT_SET_UP = UserMessage(EMAIL_NOT_SET_UP)
_CHALLENGE_SECONDS = codes.CHALLENGE_MINUTES * 60
_DONE_NOTICES = {
    "password": UserMessage("Your password is changed."),
    "email": UserMessage("Your email is changed."),
}

logger = logging.getLogger(__name__)


class Resent(Enum):
    """What asking for a new code did."""

    SENT = "sent"
    TOO_SOON = "asked again within a minute"
    TOO_MANY = "too many code emails today"
    NOT_SET_UP = "account email is not set up"
    NOT_SENT = "the email was not sent"
    ENDED = "the challenge ended"


_REFUSED = {
    SendRefused.ENDED: Resent.ENDED,
    SendRefused.TOO_SOON: Resent.TOO_SOON,
    SendRefused.TOO_MANY: Resent.TOO_MANY,
}

_RESENT_ANSWERS = {
    Resent.SENT: (200, CODE_SENT),
    Resent.TOO_SOON: (429, TOO_SOON),
    Resent.TOO_MANY: (429, TOO_MANY),
    Resent.NOT_SET_UP: (503, NOT_SET_UP),
    Resent.NOT_SENT: (503, NOT_SENT),
}


class CodeMail(Enum):
    LOGIN = "login"
    CONFIRM = "confirm"
    RESET = "reset"


def code_message(language: str, kind: CodeMail, to: str, code: str) -> MailMessage:
    minutes = codes.CODE_MINUTES
    match kind:
        case CodeMail.LOGIN:
            text = translate(
                language, "Your ivms777 login code is {code}. It works for {minutes} minutes."
                " If you did not try to log in, change your password.",
                code=code, minutes=minutes)
        case CodeMail.CONFIRM:
            text = translate(
                language, "Your code to confirm this email for ivms777 is {code}. It works for"
                " {minutes} minutes. If you did not ask for it, ignore this email.",
                code=code, minutes=minutes)
        case CodeMail.RESET:
            text = translate(
                language, "Your code to set a new ivms777 password is {code}. It works for"
                " {minutes} minutes. If you did not ask for it, ignore this email: your"
                " password stays as it is.",
                code=code, minutes=minutes)
    subject = translate(language, "Your ivms777 code: {code}", code=code)
    return MailMessage(to=to, subject=subject, text=text)


def masked(email: str) -> str:
    """`a•••@example.com`: enough to recognise the address, not to learn it."""
    local, _, domain = email.partition("@")
    return f"{local[:1]}•••@{domain}"


def register(
    app: FastAPI, context: Callable[[], AppContext], templates: Jinja2Templates
) -> None:
    ctx = context()
    if ctx.settings.require_login and ctx.mailer is None:
        logger.error(
            "account email is not set up, so nobody can log in or create an account;"
            " missing settings: %s", ", ".join(missing_mail_settings(ctx.settings)))

    def _language() -> str:
        return get_ui_language(context().conn, current_owner())

    def _said(message: UserMessage) -> str:
        return message.translated(_language())

    def _page(request: Request, template: str, *, status: int = 200,
              **values: object) -> HTMLResponse:
        return templates.TemplateResponse(
            request, template,
            {"min_password": MIN_PASSWORD_LENGTH, "login": "", "email": "", "next": "",
             "error": None, "notice": None, **values},
            status_code=status,
        )

    def _public_form(request: Request, template: str, *, status: int = 200,
                     **values: object) -> HTMLResponse:
        """A page with the Cloudflare check (when it is on) and the not-set-up error."""
        current = context()
        site_key = current.settings.turnstile_site_key if current.turnstile else None
        if current.mailer is None and "error" not in values:
            values["error"] = _said(NOT_SET_UP)
        return _page(request, template, status=status, turnstile_key=site_key, **values)

    def _not_set_up(request: Request, template: str, **values: object) -> HTMLResponse:
        return _public_form(request, template, status=503, error=_said(NOT_SET_UP),
                            **values)

    def _human(request: Request, token: str) -> bool:
        check = context().turnstile
        if check is None:
            return True
        return check.passes(token, request.client.host if request.client else None)

    def _send(account_id: int, kind: CodeMail, to: str, code: str, language: str) -> bool:
        mailer = context().mailer
        if mailer is None:
            return False
        try:
            mailer.send(code_message(language, kind, to, code))
        except MailNotSent as error:
            logger.warning("account %s: the %s code email was not sent: %s",
                           account_id, kind.value, error)
            return False
        logger.info("account %s: a %s code email was sent", account_id, kind.value)
        return True

    def _with_challenge(response: Response, token: str) -> Response:
        response.set_cookie(CHALLENGE_COOKIE, token, max_age=_CHALLENGE_SECONDS,
                            httponly=True, samesite="lax", path="/")
        return response

    def _without_challenge(response: Response) -> Response:
        response.delete_cookie(CHALLENGE_COOKIE, path="/")
        return response

    def _to(target: str, **query: str) -> RedirectResponse:
        return RedirectResponse(f"{target}?{urlencode(query)}" if query else target,
                                status_code=303)

    def _logged_in(account: Account, target: str) -> Response:
        token = start_session(context().conn, account.id)
        response = RedirectResponse(safe_next(target), status_code=303)
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 86_400,
                            httponly=True, samesite="lax", path="/")
        logger.info("account %s logged in", account.id)
        return _without_challenge(response)

    def _challenge(request: Request) -> tuple[str, PendingCode | None]:
        token = request.cookies.get(CHALLENGE_COOKIE, "")
        return token, codes.find(context().conn, token)

    def _owns(pending: PendingCode) -> bool:
        """An email change belongs to the logged-in account that asked for it."""
        if pending.purpose is not CodePurpose.EMAIL:
            return True
        account = current_account()
        return account is not None and account.id == pending.account_id

    def _still_current(pending: PendingCode) -> bool:
        """A login or a restore whose code went to the account's email as it is now: an
        account's code is never good once its email has changed (an account that has no
        email yet confirms the address of its first login)."""
        if pending.purpose is CodePurpose.EMAIL:
            return True
        account = account_by_id(context().conn, pending.account_id)
        if account is None:
            return False
        if account.email is None:
            return pending.purpose is CodePurpose.LOGIN
        return account.email.lower() == pending.email.lower()

    def _code_step(request: Request) -> tuple[str, PendingCode | None]:
        """The open login or email-change challenge that has a code, else None."""
        token, pending = _challenge(request)
        if pending is None or pending.purpose is CodePurpose.RESET or not pending.has_code \
                or not _owns(pending):
            return token, None
        if not _still_current(pending):
            codes.end(context().conn, pending.id)
            return token, None
        return token, pending

    def _back_to_login() -> Response:
        return _without_challenge(_to("/login"))

    def _code_page(request: Request, pending: PendingCode, *, status: int = 200,
                   **values: object) -> HTMLResponse:
        return _page(request, "login_code.html", status=status, address=masked(pending.email),
                     minutes=codes.CODE_MINUTES, for_email=pending.purpose is CodePurpose.EMAIL,
                     **values)

    def _first_code(params: ChallengeParams, kind: CodeMail,
                    language: str, step: str) -> Response | Resent:
        """Open a challenge (its send counted first) and send its code; the redirect to
        `step`, or why no code went (nothing is kept when the email failed)."""
        conn = context().conn
        challenge = codes.start(conn, params)
        if challenge is None:
            return Resent.TOO_MANY
        if not _send(params.account_id, kind, params.email, challenge.code, language):
            codes.discard(conn, challenge.token)
            return Resent.NOT_SENT
        return _with_challenge(_to(step), challenge.token)

    def _send_again(token: str, pending: PendingCode) -> Resent:
        """Send the challenge a new code: the send is reserved first, within the resend
        wait and the day's limits, and only a reserved send goes."""
        conn = context().conn
        if context().mailer is None:
            return Resent.NOT_SET_UP
        refused = codes.reserve(conn, token, pending.email)
        if refused is not None:
            return _REFUSED[refused]
        code = codes.new_code()
        kind = {CodePurpose.LOGIN: CodeMail.LOGIN, CodePurpose.EMAIL: CodeMail.CONFIRM,
                CodePurpose.RESET: CodeMail.RESET}[pending.purpose]
        account = account_by_id(conn, pending.account_id)
        if account is not None and account.email is None:
            kind = CodeMail.CONFIRM
        language = get_ui_language(conn, pending.account_id)
        if not _send(pending.account_id, kind, pending.email, code, language):
            return Resent.NOT_SENT
        if not codes.renew(conn, token, pending.email, code):
            return Resent.ENDED
        return Resent.SENT

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request, next: str = "", changed: str = "") -> HTMLResponse:
        notice = _said(PASSWORD_CHANGED) if changed == "password" else None
        return _public_form(request, "login.html", next=safe_next(next), notice=notice)

    @app.post("/login")
    def login(
        request: Request,
        login: str = Form(default=""),
        password: str = Form(default=""),
        next: str = Form(default=""),
        turnstile: str = Form(default="", alias=TURNSTILE_FIELD),
    ) -> Response:
        target = safe_next(next or request.query_params.get("next", ""))
        name = login.strip()
        if context().mailer is None:
            return _not_set_up(request, "login.html", login=name, next=target)
        if not _human(request, turnstile):
            return _public_form(request, "login.html", status=400, login=name, next=target,
                                error=_said(NOT_A_ROBOT))
        conn = context().conn
        account = authenticate(conn, name, password)
        if account is None:
            return _public_form(request, "login.html", status=401, login=name, next=target,
                                error=_said(WRONG_PAIR))
        if account.email is None:
            challenge = codes.start(conn, ChallengeParams(
                account_id=account.id, purpose=CodePurpose.LOGIN, email="", next_path=target))
            if challenge is None:
                return _public_form(request, "login.html", status=429, login=name,
                                    next=target, error=_said(TOO_MANY))
            return _with_challenge(_to("/login/email"), challenge.token)
        sent = _first_code(ChallengeParams(
            account_id=account.id, purpose=CodePurpose.LOGIN, email=account.email,
            next_path=target), CodeMail.LOGIN, get_ui_language(conn, account.id), "/login/code")
        if isinstance(sent, Resent):
            status, message = _RESENT_ANSWERS[sent]
            return _public_form(request, "login.html", status=status, login=name, next=target,
                                error=_said(message))
        return sent

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request) -> HTMLResponse:
        return _public_form(request, "signup.html", first=not has_accounts(context().conn))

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
        typed = {"login": login.strip(), "email": email.strip(),
                 "first": not has_accounts(conn)}
        if context().mailer is None:
            return _not_set_up(request, "signup.html", **typed)
        if not _human(request, turnstile):
            return _public_form(request, "signup.html", status=400, error=_said(NOT_A_ROBOT),
                                **typed)
        try:
            address = parse_email(email)
            check_new_password(password, password_repeat)
        except SignupRefused as refused:
            return _public_form(request, "signup.html", status=400,
                                error=_said(refused), **typed)
        if email_taken(conn, address):
            return _public_form(request, "signup.html", status=400,
                                error=_said(EMAIL_TAKEN), **typed)
        if not codes.may_send(conn, None, address, CodePurpose.LOGIN):
            return _public_form(request, "signup.html", status=429,
                                error=_said(TOO_MANY), **typed)
        try:
            account = create_account(conn, login.strip(), password)
        except SignupRefused as refused:
            return _public_form(request, "signup.html", status=400,
                                error=_said(refused), **typed)
        logger.info("account %s created", account.id)
        sent = _first_code(ChallengeParams(
            account_id=account.id, purpose=CodePurpose.LOGIN, email=address, next_path="/"),
            CodeMail.CONFIRM, _language(), "/login/code")
        if isinstance(sent, Resent):
            # The account stays; it adds its email at its next login.
            status, message = _RESENT_ANSWERS[sent]
            return _public_form(request, "login.html", status=status, login=account.login,
                                error=_said(message))
        return sent

    def _first_email_step(request: Request) -> tuple[str, PendingCode | None]:
        """The open login challenge of an account that still has no email, else None
        (and a challenge of an account that has one by now ends)."""
        token, pending = _challenge(request)
        if pending is None or pending.purpose is not CodePurpose.LOGIN or pending.has_code:
            return token, None
        account = account_by_id(context().conn, pending.account_id)
        if account is None or account.email is not None:
            codes.end(context().conn, pending.id)
            return token, None
        return token, pending

    @app.get("/login/email", response_class=HTMLResponse)
    def login_email_page(request: Request) -> Response:
        _, pending = _first_email_step(request)
        if pending is None:
            return _back_to_login()
        return _page(request, "login_email.html")

    @app.post("/login/email")
    def login_email(request: Request, email: str = Form(default="")) -> Response:
        token, pending = _first_email_step(request)
        if pending is None:
            return _back_to_login()
        conn = context().conn
        if context().mailer is None:
            return _page(request, "login_email.html", status=503, email=email.strip(),
                         error=_said(NOT_SET_UP))
        try:
            address = parse_email(email)
        except SignupRefused as refused:
            return _page(request, "login_email.html", status=400, email=email.strip(),
                         error=_said(refused))
        if email_taken(conn, address, other_than=pending.account_id):
            return _page(request, "login_email.html", status=400, email=address,
                         error=_said(EMAIL_TAKEN))
        refused = codes.reserve(conn, token, address)
        if refused is SendRefused.ENDED:
            return _back_to_login()
        if refused is not None:
            status, message = _RESENT_ANSWERS[_REFUSED[refused]]
            return _page(request, "login_email.html", status=status, email=address,
                         error=_said(message))
        code = codes.new_code()
        if not _send(pending.account_id, CodeMail.CONFIRM, address, code,
                     get_ui_language(conn, pending.account_id)):
            return _page(request, "login_email.html", status=503, email=address,
                         error=_said(NOT_SENT))
        if not codes.renew(conn, token, address, code):
            return _back_to_login()
        return _to("/login/code")

    @app.get("/login/code", response_class=HTMLResponse)
    def login_code_page(request: Request) -> Response:
        _, pending = _code_step(request)
        if pending is None:
            return _back_to_login()
        return _code_page(request, pending)

    @app.post("/login/code")
    def login_code(request: Request, code: str = Form(default="")) -> Response:
        token, pending = _code_step(request)
        if pending is None:
            return _back_to_login()
        conn = context().conn
        checked = codes.check(conn, token, code)
        if checked.result is CheckResult.ENDED:
            if pending.purpose is CodePurpose.EMAIL:
                return _without_challenge(_to("/account"))
            return _back_to_login()
        if checked.result is CheckResult.WRONG:
            return _code_page(request, pending, status=401, error=_said(WRONG_CODE))
        if pending.purpose is CodePurpose.EMAIL:
            if not set_email(conn, pending.account_id, pending.email):
                return _without_challenge(_to("/account", taken="email"))
            logger.info("account %s confirmed a new email", pending.account_id)
            return _without_challenge(_to("/account", done="email"))
        account = account_by_id(conn, pending.account_id)
        if account is None:
            return _back_to_login()
        if account.email is None:
            if not set_email(conn, account.id, pending.email):
                return _without_challenge(_public_form(
                    request, "login.html", status=400, login=account.login,
                    error=_said(EMAIL_TAKEN)))
            logger.info("account %s confirmed its email", account.id)
        return _logged_in(account, pending.next_path or "/")

    @app.post("/login/code/resend")
    def login_code_resend(request: Request) -> Response:
        token, pending = _code_step(request)
        if pending is None:
            return _back_to_login()
        resent = _send_again(token, pending)
        if resent is Resent.ENDED:
            return _back_to_login()
        status, message = _RESENT_ANSWERS[resent]
        said = {"notice" if resent is Resent.SENT else "error": _said(message)}
        return _code_page(request, pending, status=status, **said)

    @app.get("/password/forgot", response_class=HTMLResponse)
    def password_forgot_page(request: Request) -> HTMLResponse:
        return _public_form(request, "password_forgot.html")

    @app.post("/password/forgot")
    def password_forgot(
        request: Request,
        login: str = Form(default=""),
        turnstile: str = Form(default="", alias=TURNSTILE_FIELD),
    ) -> Response:
        name = login.strip()
        if context().mailer is None:
            return _not_set_up(request, "password_forgot.html", login=name)
        if not _human(request, turnstile):
            return _public_form(request, "password_forgot.html", status=400, login=name,
                                error=_said(NOT_A_ROBOT))
        conn = context().conn
        account = account_by_name(conn, name) if name else None
        # A token that matches no row: the next page cannot tell these cases apart.
        nothing_sent = _with_challenge(_to("/password/reset"), secrets.token_urlsafe(32))
        if account is None or account.email is None:
            return nothing_sent
        sent = _first_code(ChallengeParams(
            account_id=account.id, purpose=CodePurpose.RESET, email=account.email),
            CodeMail.RESET, get_ui_language(conn, account.id), "/password/reset")
        if isinstance(sent, Resent):
            logger.info("account %s: no restore code was sent: %s", account.id, sent.value)
            return nothing_sent
        return sent

    def _reset_step(request: Request) -> tuple[str, PendingCode | None]:
        """The open restore of the browser whose code went to the account's email as it
        is now, else None (a restore that outlived an email change ends)."""
        token, pending = _challenge(request)
        if pending is None or pending.purpose is not CodePurpose.RESET:
            return token, None
        if not _still_current(pending):
            codes.end(context().conn, pending.id)
            return token, None
        return token, pending

    @app.get("/password/reset", response_class=HTMLResponse)
    def password_reset_page(request: Request) -> Response:
        if not request.cookies.get(CHALLENGE_COOKIE):
            return _to("/password/forgot")
        return _page(request, "password_reset.html", intro=_said(SAME_ANSWER))

    @app.post("/password/reset")
    def password_reset(
        request: Request,
        code: str = Form(default=""),
        password: str = Form(default=""),
        password_repeat: str = Form(default=""),
    ) -> Response:
        try:
            check_new_password(password, password_repeat)
        except SignupRefused as refused:
            return _page(request, "password_reset.html", status=400, intro=_said(SAME_ANSWER),
                         error=_said(refused))
        token, pending = _reset_step(request)
        if pending is None:
            return _page(request, "password_reset.html", status=401, intro=_said(SAME_ANSWER),
                         error=_said(WRONG_CODE))
        conn = context().conn
        checked = codes.check(conn, token, code)
        if checked.result is not CheckResult.ACCEPTED:
            # An ended restore answers like a wrong code, and like a restore of no account.
            return _page(request, "password_reset.html", status=401, intro=_said(SAME_ANSWER),
                         error=_said(WRONG_CODE))
        set_password(conn, pending.account_id, password)
        end_sessions(conn, pending.account_id)
        logger.info("account %s set a new password by email; every session ended",
                    pending.account_id)
        return _without_challenge(_to("/login", changed="password"))

    @app.post("/password/reset/resend")
    def password_reset_resend(request: Request) -> Response:
        token, pending = _reset_step(request)
        if not token:
            return _to("/password/forgot")
        if pending is not None:
            resent = _send_again(token, pending)
            if resent is not Resent.SENT:
                logger.info("account %s: no new restore code was sent: %s",
                            pending.account_id, resent.value)
        # One answer whatever happened, so the page tells no account from none.
        return _page(request, "password_reset.html", intro=_said(SAME_ANSWER),
                     notice=_said(RESET_RESENT))

    def _account_or_404() -> Account:
        if not context().settings.require_login:
            raise HTTPException(status_code=404)
        account = current_account()
        if account is None:
            raise HTTPException(status_code=404)
        return account

    def _account_page(request: Request, account: Account, *, status: int = 200,
                      **values: object) -> HTMLResponse:
        return _page(request, "account.html", status=status, account=account, **values)

    @app.get("/account", response_class=HTMLResponse)
    def account_page(request: Request, done: str = "", taken: str = "") -> HTMLResponse:
        account = _account_or_404()
        notice = _said(_DONE_NOTICES[done]) if done in _DONE_NOTICES else None
        error = _said(EMAIL_TAKEN) if taken == "email" else None
        return _account_page(request, account, notice=notice, error=error)

    @app.post("/account/password")
    def account_password(
        request: Request,
        current_password: str = Form(default=""),
        password: str = Form(default=""),
        password_repeat: str = Form(default=""),
        csrf: str = Form(default=""),
    ) -> Response:
        account = _account_or_404()
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        conn = context().conn
        if not password_is(conn, account.id, current_password):
            return _account_page(request, account, status=400,
                                 error=translate(_language(), "The current password is wrong."))
        try:
            check_new_password(password, password_repeat)
        except SignupRefused as refused:
            return _account_page(request, account, status=400,
                                 error=_said(refused))
        set_password(conn, account.id, password)
        end_sessions(conn, account.id, keep=request.cookies.get(SESSION_COOKIE))
        logger.info("account %s changed its password; its other sessions ended", account.id)
        return _to("/account", done="password")

    @app.post("/account/email")
    def account_email(
        request: Request,
        email: str = Form(default=""),
        password: str = Form(default=""),
        csrf: str = Form(default=""),
    ) -> Response:
        account = _account_or_404()
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        conn = context().conn
        if context().mailer is None:
            return _account_page(request, account, status=503, error=_said(NOT_SET_UP))
        if not password_is(conn, account.id, password):
            return _account_page(request, account, status=400,
                                 error=translate(_language(), "The password is wrong."))
        try:
            address = parse_email(email)
        except SignupRefused as refused:
            return _account_page(request, account, status=400,
                                 error=_said(refused))
        if email_taken(conn, address, other_than=account.id):
            return _account_page(request, account, status=400, error=_said(EMAIL_TAKEN))
        sent = _first_code(ChallengeParams(
            account_id=account.id, purpose=CodePurpose.EMAIL, email=address,
            next_path="/account"), CodeMail.CONFIRM, get_ui_language(conn, account.id),
            "/login/code")
        if isinstance(sent, Resent):
            status, message = _RESENT_ANSWERS[sent]
            return _account_page(request, account, status=status, error=_said(message))
        return sent
