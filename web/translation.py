"""The UI language in the templates (design §13.2): `t`, `tn`, the page language and
the catalog the page scripts read."""

from collections.abc import Callable
from typing import Any

from fastapi import Request
from markupsafe import Markup
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from i18n import get_ui_language, job_stage_line, plural_form, script_catalog, translate
from web.accounts_api import current_owner


def _markup(text: str, params: dict[str, object], html: bool) -> Markup:
    """The looked-up text as markup, its values escaped.

    `t(...)` also shows data (a stage name, a tag label), so the text is escaped unless
    the call says it holds markup (`html=True`). The quote `'` is kept: a template's own
    text never escaped it, and every attribute here is double-quoted."""
    if not html:
        text = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace('"', "&#34;"))
    return Markup(text).format(**params) if params else Markup(text)


def template_context(request: Request) -> dict[str, Any]:
    """The context processor of every TemplateResponse."""
    ctx = request.app.state.context
    return translation_context(get_ui_language(ctx.conn, current_owner()))


def translation_context(language: str) -> dict[str, Any]:
    """`t`, `tn`, the language and the script catalog — for a fragment rendered with
    `get_template(...).render(...)`, which no context processor reaches."""

    def t(text: str, /, context: str | None = None, html: bool = False,
          **params: object) -> Markup:
        return _markup(translate(language, text, context=context), params, html)

    def tn(one: str, other: str, count: int, /, context: str | None = None,
           **params: object) -> Markup:
        return _markup(plural_form(language, one, other, count, context=context),
                       {"count": count, **params}, html=False)

    return {"t": t, "tn": tn, "ui_language": language,
            "ui_script_catalog": dict(script_catalog(language)),
            "facet_name": lambda key: facet_name(language, key),
            "filter_name": lambda key: filter_name(language, key),
            "facet_value": lambda value: facet_value(language, value),
            "dimension_name": lambda dimension: dimension_name(language, dimension),
            "tag_label": lambda label: tag_label(language, label),
            "stage_line": lambda label: job_stage_line(language, label)}


class StalePageLanguage:
    """Marks the answer to a nav click from a page shown in an older UI language
    (design §13.2).

    Every page sends its own language with each htmx request (`X-UI-Language`, set on
    <body>). A boosted nav click from a page whose language another tab changed is
    answered as usual, plus `X-UI-Language-Stale`; `i18n.js` then loads that URL in
    full rather than swap a new-language part into an old-language page — unless the
    page has work in flight (an upload). Every other request — a timed poll, a fragment,
    a POST — is answered as usual and never moves the page, so nothing running in it
    stops."""

    def __init__(self, app: ASGIApp, language: Callable[[], str]) -> None:
        self.app = app
        self.language = language

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "GET":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        shown = headers.get("x-ui-language")
        if (shown is None or not headers.get("hx-request") or not headers.get("hx-boosted")
                or shown == self.language()):
            await self.app(scope, receive, send)
            return

        async def marked(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append("X-UI-Language-Stale", "1")
            await send(message)

        await self.app(scope, receive, marked)


# Names of what the library filters on. Only the SHOWN text is translated: forms,
# links and URLs keep the English value, so a filter URL means the same in both
# languages (design §13.2).
def facet_name(language: str, key: str) -> str:
    return translate(language, key.replace("_", " "), context="facet")


def filter_name(language: str, key: str) -> str:
    """A facet or tag key as written in a URL (`camera_make`), shown in the language."""
    return translate(language, key, context="filter name")


def facet_value(language: str, value: str) -> str:
    return translate(language, value, context="facet value")


def dimension_name(language: str, dimension: str) -> str:
    return translate(language, dimension.replace("_", " "), context="tag dimension")


def tag_label(language: str, label: str) -> str:
    return translate(language, label, context="tag")
