"""TECH-65: the docs describe private share links as built (CLAUDE.md: `docs/design.md` is
the source of truth): the link model and its limits in §3.2, the tables in §6, the routes
in §13 and the shared pages in §13.1."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKEN_ROUTE = re.compile(r"/s/[<{]token[>}]")


def _design() -> str:
    return (REPO_ROOT / "docs/design.md").read_text(encoding="utf-8")


def _section(text: str, heading: str, next_heading: str) -> str:
    start = text.index(heading)
    return text[start : text.index(next_heading, start)]


def test_section_3_2_describes_the_link_model_and_its_limits():
    model = _section(_design(), "### 3.2 Multi-tenancy", "### 3.3 ").lower()

    for term in (
        "share link",
        "token",
        "expir",
        "revoke",
        "show people's names",
        "snapshot",
        "proxy",
        "/static/",
    ):
        assert term in model, term
    assert TOKEN_ROUTE.search(model)


def test_section_6_names_both_link_tables():
    data_model = _section(_design(), "## 6. Data model", "## 6.1 ")

    assert "share_links" in data_model
    assert "share_link_photos" in data_model


def test_section_13_names_the_owner_list_and_the_viewer_routes():
    design = _design()
    routes = _section(design, "## 13. UI", "### 13.2 ")
    navigation = _section(design, "### 13.1 ", "## 14. ")

    assert "/shares" in routes
    assert TOKEN_ROUTE.search(routes)
    assert TOKEN_ROUTE.search(navigation)


def test_the_data_model_and_ui_docs_and_the_plan_snapshot_follow():
    data_model = (REPO_ROOT / "docs/data-model.md").read_text(encoding="utf-8")
    ui = (REPO_ROOT / "docs/ui.md").read_text(encoding="utf-8")

    assert "share_links" in data_model
    assert "/shares" in ui
    assert (REPO_ROOT / "docs/plans/31-share-links.md").is_file()


def test_the_data_model_states_the_codes_schema_version_beside_the_share_tables():
    code = (REPO_ROOT / "db/connection.py").read_text(encoding="utf-8")
    version = re.search(r"^SCHEMA_VERSION = (\d+)", code, re.MULTILINE)
    assert version is not None
    model = (REPO_ROOT / "docs/data-model.md").read_text(encoding="utf-8")
    stated = re.search(r"The schema version is (\d+)\.(.{0,400})", model, re.DOTALL)

    assert stated is not None
    assert stated.group(1) == version.group(1)
    assert "share_links" in stated.group(2)
