"""Readers of rendered pages for route tests: what the user sees and can do, parsed with
the standard-library HTML parser instead of searched as raw markup."""

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from db.settings import set_setting

OWNER = 1
SETTING_KEY = "ui_language"

_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_VOID = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
    "track", "wbr",
})
_HIDDEN_TEXT = frozenset({"script", "style", "template"})
_PHOTO_HREF = re.compile(r"/photo/(\d+)")
_TARGET_ATTRS = ("href", "action", "formaction", "hx-get", "hx-post", "hx-put", "hx-delete")


@dataclass
class Element:
    tag: str
    attrs: dict[str, str]
    parts: list[str] = field(default_factory=list)
    descendants: list["Element"] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join("".join(self.parts).split())

    @property
    def classes(self) -> set[str]:
        return set(self.attrs.get("class", "").split())


class _Reader(HTMLParser):
    def __init__(self, hidden: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self._hidden_tags = hidden
        self.elements: list[Element] = []
        self._open: list[Element] = []
        self._hidden = 0
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        element = Element(tag, {k: v or "" for k, v in attrs})
        self.elements.append(element)
        for parent in self._open:
            parent.descendants.append(element)
        if tag in _VOID:
            return
        self._open.append(element)
        if tag in self._hidden_tags:
            self._hidden += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        element = Element(tag, {k: v or "" for k, v in attrs})
        self.elements.append(element)
        for parent in self._open:
            parent.descendants.append(element)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._open) - 1, -1, -1):
            if self._open[index].tag == tag:
                closed = self._open[index:]
                del self._open[index:]
                self._hidden -= sum(e.tag in self._hidden_tags for e in closed)
                return

    def handle_data(self, data: str) -> None:
        if self._hidden:
            return
        self.text_parts.append(data)
        for element in self._open:
            element.parts.append(data)


class Page:
    def __init__(self, html: str, *, unread: tuple[str, ...] = ()) -> None:
        """`unread` names elements whose text the reader skips, such as the options of a
        `select` that only show when it opens."""
        reader = _Reader(_HIDDEN_TEXT | set(unread))
        reader.feed(html)
        reader.close()
        self.elements = reader.elements
        self.text = " ".join("".join(reader.text_parts).split())

    def find_all(self, tag: str | None = None, **attrs: str) -> list[Element]:
        return [
            e for e in self.elements
            if (tag is None or e.tag == tag)
            and all(e.attrs.get(k.rstrip("_").replace("_", "-")) == v for k, v in attrs.items())
        ]

    def links(self) -> list[str]:
        return [e.attrs["href"] for e in self.find_all("a") if "href" in e.attrs]

    def titled_links(self, title: str) -> list[str]:
        """The targets of the links whose tooltip is `title`, such as "Back" or "Next (→)"."""
        return [e.attrs.get("href", "") for e in self.find_all("a", title=title)]

    def collage_ids(self) -> list[int]:
        """The photos of a photo page's collection collage, in order: the links to a photo
        whose tooltip names that photo's number ("Photo 3", "Фото 3")."""
        ids = []
        for e in self.find_all("a"):
            target = _PHOTO_HREF.match(e.attrs.get("href", ""))
            if target and e.attrs.get("title", "").split()[-1:] == [target.group(1)]:
                ids.append(int(target.group(1)))
        return ids

    def images(self) -> list[str]:
        return [e.attrs["src"] for e in self.find_all("img") if "src" in e.attrs]

    def buttons(self) -> list[str]:
        return [e.text for e in self.find_all("button")]

    def targets(self) -> set[str]:
        """Every URL a link, a form or an htmx control of the page goes to."""
        return {
            e.attrs[name] for e in self.elements for name in _TARGET_ATTRS if name in e.attrs
        }

    def controls(self, name: str) -> list[Element]:
        return [e for e in self.elements if e.attrs.get("name") == name]


class _Section(HTMLParser):
    def __init__(self, tag: str, attrs: dict[str, str]) -> None:
        super().__init__(convert_charrefs=True)
        self.tag, self.wanted = tag, attrs
        self.start: tuple[int, int] | None = None
        self.end: tuple[int, int] | None = None
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != self.tag or self.end is not None:
            return
        if self.start is not None:
            self._depth += 1
        elif all(dict(attrs).get(k) == v for k, v in self.wanted.items()):
            self.start = self.getpos()

    def handle_endtag(self, tag: str) -> None:
        if tag != self.tag or self.start is None or self.end is not None:
            return
        if self._depth:
            self._depth -= 1
        else:
            self.end = self.getpos()


def section(html: str, tag: str, **attrs: str) -> str:
    """The markup of the first `tag` element whose attributes match, its own tags included;
    empty when the page has none. Attribute names take `-` for `_` (`hx_get`)."""
    reader = _Section(tag, {k.rstrip("_").replace("_", "-"): v for k, v in attrs.items()})
    reader.feed(html)
    reader.close()
    if reader.start is None:
        return ""
    lines = html.splitlines(keepends=True)

    def offset(pos: tuple[int, int]) -> int:
        return sum(len(line) for line in lines[: pos[0] - 1]) + pos[1]

    end = offset(reader.end) + len(f"</{tag}>") if reader.end else len(html)
    return html[offset(reader.start):end]


def visible_text(html: str) -> str:
    return Page(html).text


def html_lang(body: str) -> str | None:
    found = Page(body).find_all("html")
    return found[0].attrs.get("lang") if found else None


def main(body: str) -> str:
    start = body.find("<main")
    assert start != -1, "the page has no <main>"
    return body[start:body.index("</main>", start)]


def has_cyrillic(text: str) -> bool:
    return _CYRILLIC.search(text) is not None


def store_language(client, language: str) -> None:
    set_setting(client.app.state.context.conn, OWNER, SETTING_KEY, language)


@dataclass(frozen=True, kw_only=True)
class Form:
    action: str
    fields: frozenset[str]
    hidden: dict[str, str]
    checked: frozenset[str]
    text: str


class _FormReader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.forms: list[Form] = []
        self._open: tuple[str, set[str], dict[str, str], set[str]] | None = None
        self._words: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        self._in_script = self._in_script or tag in {"script", "style"}
        if tag == "form":
            self._open = (values.get("action") or values.get("hx-post", ""), set(), {}, set())
            self._words = []
        elif (self._open is not None and tag in {"input", "select", "textarea"}
              and (name := values.get("name"))):
            self._open[1].add(name)
            if values.get("type") == "hidden":
                self._open[2][name] = values.get("value", "")
            if "checked" in values:
                self._open[3].add(name)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self._in_script = False
        if tag == "form" and self._open is not None:
            action, fields, hidden, checked = self._open
            self.forms.append(Form(action=action, fields=frozenset(fields), hidden=hidden,
                                   checked=frozenset(checked),
                                   text=" ".join("".join(self._words).split())))
            self._open = None

    def handle_data(self, data: str) -> None:
        if self._open is not None and not self._in_script:
            self._words.append(data)


def forms(html: str) -> list[Form]:
    """Each form of the page: where it posts (`action` or `hx-post`), the names of its fields,
    its hidden values, the fields that start checked and its visible text."""
    reader = _FormReader()
    reader.feed(html)
    reader.close()
    return reader.forms


def thumb_ids(html: str) -> list[int]:
    """The photos a grid shows, in page order: the ids of its `/thumb/<id>` images."""
    ids = []
    for element in Page(html).find_all("img"):
        path = element.attrs.get("src", "").split("?", 1)[0]
        if path.startswith("/thumb/") and path[len("/thumb/"):].isdigit():
            ids.append(int(path[len("/thumb/"):]))
    return ids


def library_tiles(html: str) -> list[int]:
    """The photos of the library grid, in page order: its links to a photo in the library."""
    return [int(found[1]) for link in Page(html).links()
            if (found := re.match(r"/photo/(\d+)\?ctx=library", link))]


def filter_chips(html: str) -> list[tuple[str, str]]:
    """Each active filter chip: its label and the link of its × that removes the filter."""
    chips = []
    for element in Page(html).find_all("span"):
        removers = [e for e in element.descendants if e.tag == "a" and e.text == "×"]
        if len(removers) == 1:
            chips.append((element.text.removesuffix("×").strip(), removers[0].attrs["href"]))
    return chips
