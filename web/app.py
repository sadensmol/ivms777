import html
import itertools
import json
import logging
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

logger = logging.getLogger("ivms777.web")

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from starlette.exceptions import HTTPException as StarletteHTTPException

from albums.by_date import DEFAULT_GRAIN, GRAIN_LABELS, ByDateOrganizer
from albums.compose import ensure_memory_text
from albums.memories import MemoriesOrganizer
from albums.memories_build import build_memories, rebuild_memory
from albums.memory_store import (
    album_key_for_group,
    current_signature,
    delete_memory,
    group_id_for_album_key,
    memory_text,
    stored_signature,
    tribute_person,
)
from albums.registry import ORGANIZERS, get_organizer
from albums.tribute import tribute_candidates
from albums.tributes import TributesOrganizer
from chat.agent import (
    agentic_gather,
    direct_answer,
    is_app_topic,
    is_photo_show,
    memories_for_show,
    route,
    search_library,
    search_memories,
)
from chat.citations import CitationFilter
from chat.context import build_context as build_chat_context
from chat.history import (
    add_message,
    cited_ids,
    current_session,
    new_session,
    session_messages,
)
from chat.prefs import get_prefs, set_prefs
from config import Settings
from feed.build import Cancelled, NarrationFailed, _cannot_narrate, build_presentation
from feed.directives import legend as directive_legend
from feed.ideas import MAX_IDEA_CHARS, idea_suggestions, normalised, read_idea, set_idea
from feed.language import DEFAULT as DEFAULT_LANGUAGE
from feed.language import DISPLAY as LANGUAGE_DISPLAY
from feed.language import LANGUAGES, get_language
from feed.narration import (
    NarrationRefused,
    NarrationRows,
    _check_fresh,
    discard_draft,
    draft_languages,
    narration_rows,
    remove_passage,
    rewrite_passages,
    save_passage,
)
from feed.notes import add_note, delete_note, read_notes
from feed.rephrase import (
    Ask,
    RephraseRefused,
    clean_request,
    propose,
    read_changes,
    read_history,
)
from feed.saved_voices import (
    SavedVoice,
    VoiceDeleting,
    castable_takes,
    film_take,
    get_voice,
    list_voices,
    read_narrator,
    set_narrator,
)
from feed.store import FilmState, film_narrator, film_states, read_presentation
from feed.video import (
    StoryRefused,
    StoryShot,
    VideoFailed,
    VideoStorage,
    build_story_video,
    build_video,
    story_photo,
    story_prompts,
)
from feed.video_store import (
    film_video,
    latest_attempt,
    latest_story_attempt,
    list_ready_videos,
    read_video,
    running_jobs,
)
from feed.voice import offered, resolve
from i18n import (
    UserMessage,
    get_ui_language,
    job_stage_line,
    set_ui_language,
    translate,
    translate_plural,
)
from inference.prompts import (
    GUARDRAIL_REFUSAL,
    agentic_answer_messages,
    chat_messages,
    general_chat_messages,
)
from inference.remote_inference_client import RemoteInferenceClient
from ingest.duplicates import duplicate_group, likeness_percent
from ingest.folders import (
    PhotoRemovalRefused,
    enqueue_folder_deletion,
    list_folders,
    removal_requested_ids,
    request_group_removal,
    request_photo_removal,
)
from ingest.jobs import (
    STAGES,
    cancel_unfinished,
    format_speed,
    owner_stage_counts,
    owner_stage_speed,
    reprocess,
    reprocess_one,
    resume_clip,
)
from ingest.people import get_person, people_in_photos, person_photos
from ingest.pipeline import drain_pass
from ingest.stacks import (
    StackRef,
    Tile,
    collapse_stacks,
    get_stack,
    job_status,
    list_stacks,
    stack_membership,
    stack_of_photo,
)
from ingest.thumbs import thumb_key
from ingest.vocab import load_vocab, seed_tags
from models import catalog as model_catalog
from models import slots as model_slots
from models.catalog import VIDEO_SERVICE, cloning_entry_for
from models.resources import snapshot
from search import signals
from search.dates import date_where
from search.facets import (
    SIDEBAR_GROUPS,
    SORTABLE,
    build_where,
    facet_counts,
    parse_filters,
)
from search.people import (
    only_filler,
    people_in_text,
    person_filter,
    person_photo_counts,
    person_where,
)
from search.planner import plan, spec_to_params
from search.retriever import Query, candidates
from search.semantic import similar_photos, similarity_breakdown
from search.tags import parse_tag_filters, tag_sidebar, tag_where
from web.account_pages import register as register_account_pages
from web.accounts_api import (
    CSRF_FIELD,
    NO_TOKENS,
    current_account,
    current_owner,
    is_cross_site,
    lacks_same_origin_marker,
    nav_tokens,
    spend_for,
)
from web.accounts_api import register as register_accounts_api
from web.deps import AppContext, build_context
from web.faces_api import register as register_faces_api
from web.map_api import register as register_map_api
from web.map_data import InvalidCell, MapCell, cell_photo_ids
from web.map_state import MapState
from web.notice import clear_update, planned_update
from web.people_api import newest_shot_first
from web.people_api import register as register_people_api
from web.share_api import register as register_share_api
from web.stacks_api import register as register_stacks_api
from web.translation import (
    StalePageLanguage,
    facet_value,
    tag_label,
    template_context,
    translation_context,
)
from web.tributes_api import progress_html
from web.tributes_api import register as register_tributes_api
from web.upload_api import register as register_upload_api
from web.voices_api import language_label, language_name
from web.voices_api import register as register_voices_api

TEMPLATE_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"
VOCAB_PATH = Path(__file__).resolve().parent.parent / "vocab.yaml"

# Columns every grid row needs: identity, the caption and camera/date shown in
# the hover popup, whether it is embedded (AI status), the redundant-copy count
# behind the ×N badge, the hidden near-duplicates behind the ⧉ N badge (§6.1), and a
# clip's media type and length behind its duration badge (§13).
SELECT_COLS = (
    "SELECT p.id, p.caption, p.shot_at, p.camera, p.embedding_model,"
    " p.media_type, p.duration_seconds,"
    " (SELECT count(*) - 1 FROM photo_sources s WHERE s.photo_id = p.id) AS dupe_count,"
    " (SELECT count(*) FROM photos d WHERE d.duplicate_of = p.id) AS near_dupe_count"
    " FROM photos p"
)

# Only photos whose bytes were found at more than one local path.
DUPES_ONLY = (
    " AND (SELECT count(*) FROM photo_sources s2 WHERE s2.photo_id = p.id) > 1"
)

DEFAULT_ORDER = " ORDER BY COALESCE(p.shot_at, p.created_at) DESC, p.id DESC"


class RephraseJobs:
    """The one rephrase of this process (§11.3): the `VoicePreviews` job pattern.

    `run` names the current job; `start` and `cancel` bump it, so an older thread is stale
    and its result is dropped. `/text/complete` cannot be stopped, so `cancel` never waits:
    the call runs out on its thread. The state lives in memory, so a reload of `app` loses
    the job and the page hears a 404.
    """

    def __init__(self, context: Callable[[], AppContext]) -> None:
        self._context = context
        self.lock = threading.Lock()
        self.run = 0
        self.state: dict = {}
        self._threads: list[threading.Thread] = []

    def start(self, key: str, ask: Ask, owner_id: int) -> str | None:
        """Start a rephrase for `owner_id`; a running one of the same account is replaced.
        Returns its job id at once, or None while another account's rephrase runs: that
        one is never replaced (§3.2)."""
        job = secrets.token_hex(16)
        # The job's messages speak the asking account's language; the thread has no
        # request to read it from (§3.2, §13.2).
        said = get_ui_language(self._context().conn, owner_id)
        with self.lock:
            if self.state.get("state") == "running" and self.state.get("owner") != owner_id:
                return None
            self.run += 1
            self.state = {"job": job, "key": key, "language": ask.language, "owner": owner_id,
                          "state": "running", "stage": "starting", "fraction": 0.0}
            thread = threading.Thread(target=self._run, args=(self.run, ask, said), daemon=True)
            self._threads = [held for held in self._threads if held.is_alive()] + [thread]
            thread.start()
        return job

    def cancel(self, key: str, job: str) -> bool:
        with self.lock:
            if not self._holds(key, job):
                return False
            self.run += 1
            self.state = {}
            return True

    def snapshot(self, key: str, job: str) -> dict | None:
        with self.lock:
            if not self._holds(key, job):
                return None
            state = dict(self.state)
        return {
            "job": job,
            "language": state["language"],
            "state": state["state"],
            "stage": state.get("stage", ""),
            # A time estimate, so only the end of the work may reach 100.
            "percent": min(99, max(0, int(100 * state.get("fraction", 0.0)))),
            "error": state.get("error"),
            "result": state.get("result"),
        }

    def join(self) -> None:
        """Test seam: wait until no job thread runs, stale ones included."""
        while True:
            with self.lock:
                alive = [held for held in self._threads if held.is_alive()]
            if not alive:
                return
            for held in alive:
                held.join()

    def _holds(self, key: str, job: str) -> bool:
        return self.state.get("job") == job and self.state.get("key") == key

    def _run(self, run: int, ask: Ask, said: str) -> None:
        # `ctx.conn` is thread-local (web/deps.py), so this thread uses its own.
        ctx = self._context()

        def progress(stage: str, fraction: float) -> None:
            with self.lock:
                if self.run == run:
                    self.state = self.state | {"stage": stage, "fraction": fraction}

        try:
            proposal = propose(ctx.conn, ctx.settings.build_models_client(), ask,
                               progress=progress, cancelled=lambda: self.run != run)
        except Cancelled:
            logger.info("rephrase of memory %s cancelled", ask.group_id)
        except (NarrationRefused, RephraseRefused) as refused:
            self._finish(run, {"state": "failed", "error": refused.translated(said)})
        except Exception:  # a failed rephrase must never kill the app
            logger.exception("rephrase of memory %s failed", ask.group_id)
            self._finish(run, {"state": "failed",
                               "error": translate(said, "The AI did not answer. Nothing changed.")})
        else:
            self._finish(run, {"state": "done", "result": proposal.as_json()})

    def _finish(self, run: int, outcome: dict) -> None:
        with self.lock:
            if self.run == run:
                kept = {name: self.state[name] for name in ("job", "key", "language", "owner")}
                self.state = kept | outcome


def _context_photo_ids(messages: list[dict]) -> set[int]:
    """Photo ids the model was actually shown, from the prompt it is about to answer.

    Read back off the built messages rather than threaded through every branch, so
    it cannot drift out of sync with what was really sent — the whole point is that
    the allow-list matches the prompt exactly.
    """
    text = "".join(
        m["content"] for m in messages if isinstance(m.get("content"), str)
    )
    return {int(pid) for pid in re.findall(r"\[photo:(\d+)\]", text)}


def _has_member_collage(ctx_param: str | None) -> bool:
    # A bounded collection — an Organize album, a memory shown in chat, a stack — renders
    # its WHOLE set as a collage on the leaf, and its members are excluded from the
    # "similar" strip. The library/search/similar collections are unbounded, so they
    # get neither (§13).
    return bool(ctx_param) and ctx_param.startswith(("album:", "chat-memory:", "stack:"))


def _order_clause(sort: str | None) -> tuple[str, list]:
    facet_key = SORTABLE.get(sort or "")
    if facet_key is None:
        return DEFAULT_ORDER, []
    direction = "ASC" if (sort or "").endswith("_asc") else "DESC"
    clause = (
        " ORDER BY (SELECT f.value_num FROM photo_facets f"
        " WHERE f.photo_id = p.id AND f.key = ?) "
        f"{direction}, p.id DESC"
    )
    return clause, [facet_key]


# How many photos the similar strip holds. Anything the STRICT gates did not
# admit lives behind "Show more" (§9), never mixed in with the real matches.
SIMILAR_K = 12
# Why Make video is not offered, and why a direct request is refused (§11.2).
NO_VIDEO_SERVICE = ("This device has no video service set up, so it cannot make a video of "
                    "this film.")
NO_STORY_VIDEO_SERVICE = ("This device has no video service set up, so it cannot make a video "
                          "of a story.")
VIDEO_TOKEN_BUSY = ("A video is being made on this device. Change the token when it has "
                    "ended.")
# The largest photo a story takes, before it is shrunk to the video frame (§11.2).
STORY_PHOTO_MAX_BYTES = 50 * 1024 * 1024
STORY_DEFAULT_SECONDS = 5
# The job kinds that run on anemica: a token change waits until none runs or waits.
VIDEO_KINDS = frozenset({"video", "story"})


def _video_offered(ctx: AppContext) -> bool:
    """Whether the models service offers Make video (`GET /video/spec`, §5.1). A service
    that gives no readable answer offers none."""
    try:
        return ctx.settings.build_models_client().video_spec().offered
    except Exception as exc:  # noqa: BLE001 — no answer means no video service, never a 500
        logger.warning("video spec: no answer from the models service (%s)", type(exc).__name__)
        return False


def _cancel_interrupted_videos(ctx: AppContext) -> threading.Thread | None:
    """Cancel the film job of every video attempt an app restart left `running` (§11.2):
    a rented GPU must not run on for a job nobody polls. The attempts stay `running`, so
    the film page says they were interrupted. The calls run on a daemon thread, so a
    models service that is down never holds up the start; the token cannot change while
    the returned thread runs."""
    jobs = running_jobs(ctx.conn)
    if not jobs:
        return None

    def cancel() -> None:
        client = ctx.settings.build_models_client()
        for job in jobs:
            try:
                client.cancel_film(job)
                logger.info("film job %s of an interrupted video cancelled", job)
            except Exception as exc:  # noqa: BLE001 — anemica's own caps end the job
                logger.warning("film job %s of an interrupted video could not be cancelled: %s",
                               job, type(exc).__name__)

    thread = threading.Thread(target=cancel, name="cancel-interrupted-videos", daemon=True)
    thread.start()
    return thread


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="ivms777")
    app.state.context = build_context(settings)
    app.state.interrupted_videos_cancel = _cancel_interrupted_videos(app.state.context)
    templates = Jinja2Templates(directory=str(TEMPLATE_DIR),
                                context_processors=[template_context])
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _static_v(name: str) -> str:
        # Cache-bust static assets by file mtime: the URL changes whenever the file
        # does, so a browser never serves a stale app.css / chat.js after a rebuild.
        try:
            return str(int((STATIC_DIR / name).stat().st_mtime))
        except OSError:
            return "0"

    templates.env.globals["static_v"] = _static_v
    templates.env.globals["Markup"] = Markup

    # Load the taxonomy vocabulary once and seed the tag ids so the taxonomy stage
    # can reference them; seeding is idempotent.
    vocab = load_vocab(VOCAB_PATH)
    seed_tags(app.state.context.conn, vocab)

    def context() -> AppContext:
        return app.state.context

    def ui_language() -> str:
        ctx = context()
        return get_ui_language(ctx.conn, current_owner())

    app.add_middleware(StalePageLanguage, language=ui_language)

    @app.exception_handler(StarletteHTTPException)
    async def translated_refusal(request: Request, exc: StarletteHTTPException) -> Response:
        # A refusal raised as a `UserMessage` answers in the UI language (§13.2); its
        # English text stays in the logs. Every other detail goes out as it was raised.
        if isinstance(exc.detail, UserMessage):
            exc = StarletteHTTPException(exc.status_code, detail=exc.detail.translated(
                ui_language()), headers=exc.headers)
        return await http_exception_handler(request, exc)

    def planner_model() -> str:
        """The model the `planner` slot holds RIGHT NOW (§4.1).

        `settings.planner_model` is only the env override that feeds the resolver —
        it is NOT the answer. Reading it directly made the chat header say
        `gemma4-E2B` (the profile default) while the resident model was the
        `qwen3-vl-8b` the user had picked in the settings popup.
        """
        ctx = context()
        return model_slots.resolve_key(ctx.conn, ctx.settings, "planner")

    # Memories build state. Single-owner (§3.2): one build at a time per process.
    # `inference_override`/`queue_inference`/`await_build` are test seams so the
    # build runs a FakeInferenceClient and is joinable; production uses settings.
    app.state.memories_building = False
    app.state.memories_progress = {"done": 0, "total": 0}
    app.state.inference_override = None
    app.state.memories_build_thread = None
    # The account whose memories `memories_building` builds (§3.2): only that account
    # sees its progress. Builds asked by other accounts meanwhile wait here, one per
    # account in the order asked, and start one by one; they never cancel the running one.
    app.state.memories_owner = settings.owner_id
    app.state.memories_waiting = []
    # Guards the hand-over between the running long job and the waiting ones (§3.2):
    # requests and finishing job threads change that state at the same time. Re-entrant:
    # a hand-over under the lock starts the next job, which takes it again.
    app.state.jobs_lock = threading.RLock()

    def queue_inference(responses: list[str]) -> None:
        from inference.fakes import FakeInferenceClient

        app.state.inference_override = FakeInferenceClient(responses)

    def await_build() -> None:
        # A queued build starts on a new thread as the running one ends: wait for both.
        while True:
            thread = app.state.memories_build_thread
            if thread is None:
                return
            thread.join()
            if app.state.memories_build_thread is thread:
                return

    app.state.queue_inference = queue_inference
    app.state.await_build = await_build

    # Feed prepare state (§11.1). One at a time per process, exactly like the
    # memories rebuild — it is the same kind of long, model-bound background work.
    # `feed_building` holds the album key being prepared, or None.
    app.state.feed_building = None
    # What `feed_building` makes: "film", or "video" — a ready film's video (§11.2). One
    # slot holds both, so two GPU-heavy jobs never run at once.
    app.state.feed_kind = "film"
    app.state.feed_build_thread = None
    # `{"stage": str, "fraction": float}` for the bar, and a flag the Cancel button
    # sets — the job checks it between stages (§11.1).
    app.state.feed_progress = {}
    # A monotonic id for the running build. Cancel BUMPS it, which both stops the
    # thread at its next stage AND tells that thread it is stale, so a slow orphan
    # finishing a 10-minute music call can never overwrite a newer build's state.
    # A single boolean could not do that: the next build reset it to False and the
    # orphan then saved on top.
    app.state.feed_run = 0
    # At most ONE job waits behind the running one; a second Regenerate replaces it.
    app.state.feed_queued = None
    app.state.feed_queued_kind = "film"
    # The accounts of `feed_building` and `feed_queued` (§3.2). Each is read only while
    # its film is set: progress, Cancel and "being made" show only for that account.
    app.state.feed_owner = settings.owner_id
    app.state.feed_queued_owner = settings.owner_id
    # Jobs of further accounts that wait behind `feed_queued`, as (owner, key,
    # language): one per account, in the order asked. Each one gets its turn; no
    # account's request drops another account's waiting film (§3.2).
    app.state.feed_waiting = []
    # What each account's waiting job in `feed_waiting` makes ("film" or "video"); an
    # account has at most one waiting job, so its kind is kept by account.
    app.state.feed_waiting_kinds = {}
    # The shots of each account's story video while it waits or starts: (key, shots).
    # One per account; a newer story replaces it (§11.2).
    app.state.story_inputs = {}
    app.state.story_runs = itertools.count(1)
    # True from a film's start until its thread hands over or ends — also while a
    # cancelled film still finishes its model call. `feed_building` goes to None at
    # once on Cancel (the page is free), but the device is not: a new film waits for
    # the slot, so only one film runs at a time and no handover cancels a film that
    # started in that gap (§3.2).
    app.state.feed_slot_busy = False
    # One voice-model call at a time in this process: a film narration and a voice test
    # take turns on it (§2.16 E, D52).
    app.state.voice_calls = threading.Lock()
    app.state.rephrases = RephraseJobs(context)

    def await_feed_build() -> None:
        thread = app.state.feed_build_thread
        if thread is not None:
            thread.join()

    app.state.await_feed_build = await_feed_build

    def drain_now() -> None:
        """Run one ingest pass for whatever has arrived — single-process runs only.

        A bare `uvicorn` run and every test have no `worker`, so draining here is
        what produces a usable, searchable grid without waiting on a poll. The pass
        itself (`drain_pass`) is the single shared pipeline used by both, and it
        runs the GPU-free thumbnail stage even when the embedder/inference backend
        is down (§8).

        Wherever a `worker` container DOES run — every compose profile — this is
        off (`inline_drain`, set False for `app` in compose.yaml): a full inline
        pass would hold the upload-finish request open for the whole library and
        race the worker for the GPU. §5: app serves reads, worker owns writes.
        """
        if not context().settings.inline_drain:
            return
        drain_pass(context(), vocab, prepare_videos=False)

    register_accounts_api(app, context, templates)
    register_account_pages(app, context, templates)
    register_upload_api(app, context, drain_now)
    register_voices_api(app, context, templates)
    register_faces_api(app, context, templates)
    register_people_api(app, context, templates)
    register_share_api(app, context, templates)
    register_stacks_api(app, context, templates)
    register_tributes_api(app, context, planner_model, templates)
    register_map_api(app, context, templates)

    def _filter_where(ctx: AppContext, params: dict[str, str]) -> tuple[str, list]:
        # Main photos only (§6.1) AND EXIF facets AND model tags AND date range AND people
        # AND the optional dupes flag.
        facet_where, facet_params = build_where(parse_filters(params))
        tags_where, tags_params = tag_where(
            parse_tag_filters(params), ctx.settings.tag_score_min
        )
        date_frag, date_params = date_where(params)
        person_frag, person_params = person_where(
            person_filter(ctx.conn, current_owner(), params)
        )
        where = " AND p.duplicate_of IS NULL" + facet_where + tags_where + date_frag + person_frag
        if params.get("dupes"):
            where += DUPES_ONLY
        return where, [*facet_params, *tags_params, *date_params, *person_params]

    def _rows_in_order(ctx: AppContext, page_ids: list[int]) -> list:
        placeholders = ", ".join("?" for _ in page_ids)
        ranking = " ".join(f"WHEN {pid} THEN {rank}" for rank, pid in enumerate(page_ids))
        return list(ctx.conn.execute(
            SELECT_COLS
            + f" WHERE p.owner_id = ? AND p.id IN ({placeholders})"
            + f" ORDER BY CASE p.id {ranking} END",
            (current_owner(), *page_ids),
        ))

    def _tiles(params: dict[str, str]) -> list[Tile]:
        # The grid as shown: the ordered ids of the search, filters and sort, with each
        # near-duplicate stack collapsed to one tile (§6.3, §13).
        ctx = context()
        return collapse_stacks(_ordered_ids(params),
                               stack_membership(ctx.conn, current_owner()))

    def fetch_page(offset: int, params: dict[str, str]) -> tuple[list, dict[int, StackRef]]:
        ctx = context()
        page = _tiles(params)[offset : offset + ctx.settings.page_size]
        if not page:
            return [], {}
        rows = _rows_in_order(ctx, [tile.photo_id for tile in page])
        return rows, {tile.photo_id: tile.stack for tile in page if tile.stack is not None}

    def _params(request: Request) -> dict[str, str]:
        # Checkboxes share a name and submit repeated params; joining them keeps
        # multi-select working, which dict(request.query_params) would silently drop.
        return {
            key: ",".join(request.query_params.getlist(key)) for key in request.query_params
        }

    KEEP_KEYS = ("sort", "q", "dupes", "date_from", "date_to", "planned", "person")
    # The one origin a stack leaf can name besides the library: the Review stacks page.
    STACK_ORIGIN_REVIEW = "review"

    def _query_string(params: dict[str, str]) -> str:
        keep = {
            k: v for k, v in params.items()
            if k.startswith(("f_", "n_", "t_")) or k in KEEP_KEYS
        }
        return urlencode(keep)

    def parsed_chips(params: dict[str, str], language: str) -> list[dict]:
        # A removable chip per active predicate. Removing one drops that predicate
        # and keeps everything else (incl. planned=1), so nothing re-plans.
        def without(name: str, value: str | None = None) -> str:
            keep = dict(params)
            if value is not None:  # multi-value f_/t_/person: drop just this one value
                rest = [v for v in keep[name].split(",") if v and v != value]
                keep[name] = ",".join(rest) if rest else None
                if keep[name] is None:
                    keep.pop(name, None)
            else:
                keep.pop(name, None)
            return "/library?" + urlencode({
                k: v for k, v in keep.items()
                if k.startswith(("f_", "n_", "t_")) or k in KEEP_KEYS
            })

        # The chip SHOWS the filter in the UI language; its link keeps the English
        # values, so removing it leaves the same URL in both languages (§13.2).
        def label(name: str, value: str) -> str:
            shown = translate(language, name, context="filter name")
            return f"{shown}: {value}"

        ctx = context()
        people = {
            row["id"]: row["name"]
            for row in ctx.conn.execute(
                "SELECT id, name FROM people WHERE owner_id = ?", (current_owner(),)
            )
        }
        chips: list[dict] = []
        for name, raw in params.items():
            if name == "person":
                for person_id in person_filter(ctx.conn, current_owner(), params):
                    shown = translate(language, "Person")
                    chips.append({"label": f"{shown}: {people[person_id]}",
                                  "remove": without(name, str(person_id))})
            elif name.startswith(("f_", "t_")):
                for value in raw.split(","):
                    if value:
                        shown = (tag_label(language, value) if name.startswith("t_")
                                 else facet_value(language, value))
                        chips.append({"label": label(name[2:], shown),
                                      "remove": without(name, value)})
            elif name.startswith("n_"):
                chips.append({"label": label(name[2:], raw), "remove": without(name)})
            elif name in ("date_from", "date_to"):
                chips.append({"label": label(name, raw), "remove": without(name)})
        return chips

    def _sidebar() -> list[dict]:
        ctx = context()
        groups = []
        for title, keys in SIDEBAR_GROUPS:
            entries = [
                {"key": key, "values": facet_counts(ctx.conn, current_owner(), key)}
                for key in keys
            ]
            groups.append({"title": title, "entries": [e for e in entries if e["values"]]})
        return [group for group in groups if group["entries"]]

    def _people_sidebar() -> list:
        ctx = context()
        return person_photo_counts(ctx.conn, current_owner())

    def _tag_sidebar() -> list[dict]:
        ctx = context()
        return tag_sidebar(
            ctx.conn, current_owner(), list(vocab.dimensions),
            ctx.settings.tag_score_min, 12,
        )

    @app.get("/")
    def root() -> RedirectResponse:
        return RedirectResponse("/library")

    # A planned update is announced before the restart; this process is the new
    # version, so whatever was announced has happened (§13).
    clear_update(app.state.context.conn)
    version = settings.version or datetime.now(UTC).isoformat(timespec="seconds")

    @app.get("/api/status")
    def status() -> JSONResponse:
        # Open without a session: every page, the login page too, polls it to show
        # the update notice (§13).
        update_at = planned_update(context().conn)
        return JSONResponse({
            "version": version,
            "update_at": update_at.isoformat() if update_at else None,
        })

    @app.get("/api/resources")
    def resources() -> JSONResponse:
        ctx = context()
        client = ctx.settings.build_models_client()
        selected = model_slots.resolve_keys(ctx.conn, ctx.settings)
        snap = snapshot(
            ctx.conn,
            planner_model=selected["planner"],
            caption_model=selected["caption"],
            embed_model=selected["image_embed"],
            text_embed_model=selected["text_embed"],
            models_client=client,
        )
        # The `models` service holds no DB (§4.1): a restart puts it back on the
        # profile defaults. This poll already runs every ~2 s, so it is where the
        # user's stored selection is put back — no second polling loop, no lease.
        _repush_slots(client, snap.get("slots") or {}, selected)
        return JSONResponse(snap)

    def _repush_slots(client, reported: dict, selected: dict) -> None:
        # `voice` is automatic: the service routes it per request (VoxCPM2 for a saved
        # voice, Silero for ru) while `selected` holds only the profile default, so
        # comparing or pushing it would unload the routed voice child on every poll.
        manual = {
            slot: key for slot, key in selected.items()
            if model_catalog.is_switchable(slot, settings.profile)
        }
        if not reported or not manual:
            return
        if all(reported.get(slot) == key for slot, key in manual.items()):
            return
        try:
            client.set_slots(manual)
        except Exception:  # noqa: BLE001 - best effort; the next poll tries again
            logger.warning("could not push model slots to the models service")

    @app.get("/library", response_class=HTMLResponse)
    def library(request: Request):
        params = _params(request)
        query = params.get("q", "").strip()
        if query and not params.get("planned"):
            # Plan the free-text query once, then redirect to the materialized
            # filter params (§9.1). From there the page is param-driven and chips
            # are removable without re-planning. The owner's people names are taken
            # out first, with no model, and become the person filter.
            ctx = context()
            named = people_in_text(ctx.conn, current_owner(), query)
            person = ",".join(str(person_id) for person_id in named.person_ids)
            if person and only_filler(named.rest):
                return RedirectResponse(
                    "/library?" + urlencode({"person": person}), status_code=303
                )
            text = named.rest if person else query
            client, _ = ctx.settings.build_inference_client()
            spec = plan(client, planner_model(), text,
                        list(vocab.dimensions))
            target = spec_to_params(spec, query=text, dimensions=list(vocab.dimensions))
            if person:
                target["person"] = person
            return RedirectResponse("/library?" + urlencode(target), status_code=303)
        rows, stacks = fetch_page(0, params)
        ctx = context()
        return templates.TemplateResponse(
            request,
            "library.html",
            {
                "photos": rows,
                "stacks": stacks,
                "stack_count": len(list_stacks(ctx.conn, current_owner())),
                "next_offset": len(rows),
                "page_size": context().settings.page_size,
                "query": _query_string(params),
                "sidebar": _sidebar(),
                "people_sidebar": _people_sidebar(),
                "tag_sidebar": _tag_sidebar(),
                "chips": parsed_chips(params, ui_language()),
                "active": params,
            },
        )

    @app.get("/library/page", response_class=HTMLResponse)
    def library_page(request: Request, offset: int = 0) -> HTMLResponse:
        params = _params(request)
        rows, stacks = fetch_page(offset, params)
        return templates.TemplateResponse(
            request,
            "_grid_page.html",
            {
                "photos": rows,
                "stacks": stacks,
                "next_offset": offset + len(rows),
                "page_size": context().settings.page_size,
                "query": _query_string(params),
            },
        )

    # --- the ⚙ settings popup: model slots (design §4.1, §13) ----------------
    # It is an OVERLAY, not a route: these render a fragment into a <dialog>, so
    # nothing here pushes history or changes the URL (§13.1 stays untouched).
    _SLOT_META = {
        "image_embed": (
            "Image embeddings",
            "Search, zero-shot tags and visual similarity.",
        ),
        "text_embed": (
            "Caption text embeddings",
            "How close two captions are in meaning (“similar photos”).",
        ),
        "caption": ("Captions", "The title and description written for each photo."),
        "planner": ("Planner & chat", "Reads your question and writes the answer."),

        "music": (
            "Memory soundtrack",
            "The background music generated for a memory feed — off plays silent.",
        ),
    }

    def _settings_view(select: str | None) -> dict:
        ctx = context()
        language = ui_language()
        selected = model_slots.resolve_keys(ctx.conn, ctx.settings)
        downloads: dict[tuple[str, str], dict] = {}
        error = None
        try:
            payload = ctx.settings.build_models_client().catalog()
            downloads = {(e["slot"], e["key"]): e["download"] for e in payload["entries"]}
        except Exception as exc:  # noqa: BLE001 - the popup still lists the catalog
            error = translate(language, "the models service is unreachable ({error})",
                              error=type(exc).__name__)
        chosen_slot, _, chosen_key = (select or "").partition(":")

        sections = []
        # `voice` is deliberately absent: the film's language picks the voice MODEL (§11.1).
        # The narrator is chosen per film on /feed, not here.
        for slot in (s for s in model_catalog.SLOTS if s not in model_catalog.AUTOMATIC_SLOTS):
            title, blurb = _SLOT_META[slot]
            switchable = model_catalog.is_switchable(slot, ctx.settings.profile)
            entries = []
            for entry in model_catalog.entries_for(slot, ctx.settings.profile):
                download = downloads.get(
                    (slot, entry.key), {"state": "unknown", "bytes": 0, "total": 0, "error": None}
                )
                total = download.get("total") or 0
                # What is on disk already. A slot's entry can be PART downloaded
                # because two slots share a file — `caption` and `planner` differ
                # only by the vision projector — so offering the whole download
                # would overstate the cost by several GB (§4.1).
                have_mb = download.get("bytes", 0) / (1024 * 1024)
                partial = download.get("state") == "absent" and have_mb >= 50
                entries.append(
                    {
                        "key": entry.key,
                        "display": entry.display,
                        "note": entry.note,
                        "size_gb": round(entry.size_mb / 1024, 1),
                        "have_gb": round(have_mb / 1024, 1) if partial else None,
                        "left_gb": round(max(entry.size_mb - have_mb, 0) / 1024, 1)
                        if partial
                        else None,
                        "cost_mb": entry.cost_mb,
                        "cost_measured": entry.cost_measured,
                        "current": selected[slot] == entry.key,
                        "selected": switchable and slot == chosen_slot and entry.key == chosen_key,
                        "download": download,
                        "pct": int(download.get("bytes", 0) * 100 / total) if total else 0,
                    }
                )
            sections.append(
                {
                    "slot": slot,
                    "title": translate(language, title, context="slot"),
                    "blurb": translate(language, blurb, context="slot"),
                    "switchable": switchable,
                    "entries": entries,
                    "confirm": _switch_confirm(slot, chosen_slot, chosen_key, switchable),
                }
            )
        return {
            "sections": sections,
            "select": select or "",
            "error": error,
            "polling": any(
                e["download"].get("state") == "downloading"
                for section in sections
                for e in section["entries"]
            ),
        }

    def _switch_confirm(slot, chosen_slot, chosen_key, switchable) -> dict | None:
        """What the switch would cost — shown BEFORE the Switch button is offered."""
        ctx = context()
        if not switchable or slot != chosen_slot or not chosen_key:
            return None
        try:
            preview = model_slots.preview(ctx.conn, ctx.settings, slot, chosen_key)
        except ValueError:
            return None
        if not preview.stages and preview.photos_requeued == 0:
            return {"key": chosen_key, "stages": [], "photos": 0, "vectors_dropped": False}
        return {
            "key": chosen_key,
            "stages": list(preview.stages),
            "photos": preview.photos_requeued,
            "vectors_dropped": preview.vectors_dropped,
        }

    def _settings_response(request: Request, select: str | None) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "_settings_models.html", _settings_view(select)
        )

    @app.get("/settings/models", response_class=HTMLResponse)
    def settings_models(request: Request, select: str = "") -> HTMLResponse:
        return _settings_response(request, select)

    @app.post("/settings/models", response_class=HTMLResponse)
    def switch_model_slot(
        request: Request, slot: str = Form(...), key: str = Form(...)
    ) -> HTMLResponse:
        ctx = context()
        try:
            model_slots.switch(ctx.conn, ctx.settings, slot, key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # The DB is the source of truth; a service that refuses or is down is
        # re-pushed by the next resources poll, so this never rolls back the switch.
        try:
            ctx.settings.build_models_client().set_slots({
                slot: key
                for slot, key in model_slots.resolve_keys(ctx.conn, ctx.settings).items()
                if model_catalog.is_switchable(slot, ctx.settings.profile)
            })
        except Exception:  # noqa: BLE001
            logger.warning("model slots stored but not pushed; the next poll retries")
        return _settings_response(request, None)

    @app.get("/settings/language")
    def current_ui_language() -> JSONResponse:
        # A page restored from the bfcache asks this, and reloads when its own
        # language is no longer the owner's (§13.2).
        return JSONResponse({"language": ui_language()}, headers={"Cache-Control": "no-store"})

    @app.post("/settings/language")
    def choose_ui_language(language: str = Form(...)) -> Response:
        # Stored, then the page reloads at its own URL: HX-Refresh adds no history
        # entry and keeps the query, filters and sort (design §13.2).
        ctx = context()
        try:
            set_ui_language(ctx.conn, current_owner(), language)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return Response(status_code=204, headers={"HX-Refresh": "true"})

    @app.post("/settings/models/download", response_class=HTMLResponse)
    def download_model(
        request: Request, slot: str = Form(...), key: str = Form(...)
    ) -> HTMLResponse:
        if not model_catalog.has(slot, key):
            raise HTTPException(status_code=400, detail=translate(
                ui_language(), "unknown model: {slot}/{key}", slot=slot, key=key))
        try:
            context().settings.build_models_client().download(slot, key)
        except Exception as exc:  # noqa: BLE001 - shown in the fragment, blocks nothing
            logger.warning("download of %s/%s could not be started: %s", slot, key, exc)
        return _settings_response(request, f"{slot}:{key}")

    @app.post("/reprocess")
    def reprocess_library(
        from_stage: str = Form("taxonomy"), to_stage: str = Form(""),
    ) -> RedirectResponse:
        # Re-run a range of stages over the existing library (no re-upload). The
        # everyday button stops before `caption` (images are static — no reason to
        # re-caption); a separate, explicit button re-captions. The worker drains
        # the reset jobs on its next poll; the /upload page shows progress.
        ctx = context()
        stage = from_stage if from_stage in STAGES else "taxonomy"
        bound = to_stage if to_stage in STAGES else None
        reprocess(ctx.conn, current_owner(), stage, bound)
        return RedirectResponse("/upload", status_code=303)

    # Model-derived stages a single photo can re-run from its own page. Thumbnails
    # and embeddings are static (the bytes never change), so they are not offered.
    _PHOTO_REPROCESS_STAGES = ("taxonomy", "caption")

    @app.post("/photo/{photo_id}/reprocess")
    def reprocess_photo(
        photo_id: int, stage: str = Form(...), back: str = Form(""),
    ) -> RedirectResponse:
        # Re-run one model stage for THIS photo only (re-tag / re-caption). `back`
        # carries the photo's collection query so the user lands back where they were.
        ctx = context()
        owned = ctx.conn.execute(
            "SELECT 1 FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, current_owner()),
        ).fetchone()
        if owned is None:
            raise HTTPException(status_code=404)
        if stage in _PHOTO_REPROCESS_STAGES:
            reprocess_one(ctx.conn, photo_id, stage)
        target = f"/photo/{photo_id}" + (f"?{back}" if back else "")
        return RedirectResponse(target, status_code=303)

    def _film_block(key: str, group_id: int, states: dict[str, FilmState], drafts: list[str],
                    language: str) -> dict:
        """One memory card's film rows, its Retell note, and whether the block polls
        (§11.1, D36). The first matching state wins; the narrator comes from the film's
        own cast, never from the current choice. `drafts`: the languages with an edited
        narration, which a retelling also deletes (D118)."""

        def names(codes) -> str:
            return ", ".join(language_label(language, code) for code in codes)

        rows = []
        for code in LANGUAGES:
            name = language_label(language, code)
            state = states.get(code)
            if _building_here(key, code, "film"):
                label, text = translate(language, "Open {language} film", language=name), translate(language, "being made…")
            elif _queued_here(key, code, "film"):
                label, text = translate(language, "Open {language} film", language=name), translate(language, "waiting to be made…")
            elif state is not None and state.ready:
                label = translate(language, "▶ Play {language} film", language=name)
                if state.narrator is None:
                    text = translate(language, "ready · voice not recorded")
                else:
                    chooser = (translate(language, "your choice") if state.narrator.chosen_by == "user"
                               else translate(language, "auto"))
                    text = translate(language, "ready · {name} ({chooser})", name=state.narrator.name,
                              chooser=chooser)
            elif state is None:
                label, text = translate(language, "Prepare {language} film", language=name), translate(language, "not made yet")
            elif state.status == "failed":
                label = translate(language, "Prepare {language} film", language=name)
                text = translate(language, "the last try failed")
            elif state.status == "running":
                label, text = translate(language, "Prepare {language} film", language=name), translate(language, "interrupted")
            else:
                label, text = translate(language, "Prepare {language} film", language=name), translate(language, "no voice")
            rows.append({"href": f"/feed/{key}?lang={code}", "label": label, "state": text})
        retell = translate(language, "Rewrites the title, description and photo order. Makes no film.") + " "
        if states:
            retell += translate(language, "Deletes the films in: {languages}.", languages=names(states))
        else:
            retell += translate(language, "No film to delete.")
        if drafts:
            retell += " " + translate(language, "Deletes your edited narration in: {languages}.",
                               languages=names(drafts))
        return {
            "group_id": group_id,
            "rows": rows,
            "retell": retell,
            "polling": any(_building_here(key, code, "film") or _queued_here(key, code, "film")
                           for code in LANGUAGES),
        }

    @app.get("/organize", response_class=HTMLResponse)
    def organize(
        request: Request, by: str | None = None, grain: str | None = None
    ) -> HTMLResponse:
        ctx = context()
        # Return to the organizer/grain last opened, so loading /organize from the
        # nav restores it instead of snapping back to the default date view
        # ("never lose the user's place"). The choice rides a cookie, rewritten
        # below to the resolved organizer so a stale value self-heals.
        if by is None:
            by = request.cookies.get("organize_by")
            if grain is None:
                grain = request.cookies.get("organize_grain")
        organizer = get_organizer(by)
        language = ui_language()
        albums = organizer.organize(ctx.conn, current_owner(), grain, language=language)
        # The grain sub-selector only applies to the date organizer.
        is_date = organizer.name == ByDateOrganizer.name
        active_grain = grain if grain in ByDateOrganizer.grains else DEFAULT_GRAIN
        # Memories carries a rebuild control and a stale/building indicator.
        is_memories = organizer.name == MemoriesOrganizer.name
        # Tributes carries the person picker and the create job (§11, §13).
        is_tributes = organizer.name == TributesOrganizer.name
        owner_id = current_owner()
        memories_stale = is_memories and (
            stored_signature(ctx.conn, owner_id) != current_signature(ctx.conn, owner_id)
        )
        # What the viewer has said about each memory, keyed by album so the card can
        # show it (§11.3). Notes are the one thing on a memory that came from the
        # PERSON rather than from the pipeline — hiding them in the player would mean
        # you can only find them by playing the film again.
        notes_by_key: dict[str, list] = {}
        films_by_key: dict[str, dict] = {}
        if is_memories or is_tributes:
            for album in albums:
                group_id = group_id_for_album_key(ctx.conn, owner_id, album.key)
                if group_id is not None:
                    found = read_notes(ctx.conn, group_id)
                    if found:
                        notes_by_key[album.key] = found
                    films_by_key[album.key] = _film_block(album.key, group_id,
                                                         film_states(ctx.conn, group_id),
                                                         draft_languages(ctx.conn, group_id),
                                                         language)
        response = templates.TemplateResponse(
            request,
            "organize.html",
            {
                "organizers": [(o.name, o.label) for o in ORGANIZERS.values()],
                "notes_by_key": notes_by_key,
                # Each memory's films, one row per language, and what Retell deletes (§11.1).
                "films_by_key": films_by_key,
                # A memory is being retold: no second one may start while it runs.
                "retelling": _memories_building_here(),
                "active": organizer.name,
                "grains": GRAIN_LABELS if is_date else [],
                "active_grain": active_grain if is_date else None,
                "albums": albums,
                "total_photos": sum(a.size for a in albums),
                "memories_stale": memories_stale,
                "memories_building": (_memories_building_here()
                                      or current_owner() in app.state.memories_waiting),
                "tribute_candidates": (tribute_candidates(ctx.conn, owner_id)
                                       if is_tributes else []),
                # Markup only: the progress line is the same fragment the page polls.
                # The account's own tribute job only (§3.2).
                "tribute_progress": (Markup(progress_html(tribute_job, language))
                                     if (tribute_job := app.state.tribute_job_of(owner_id))
                                     is not None else ""),
                "tribute_failure": app.state.tribute_failures.get(owner_id),
            },
        )
        # Remember this choice for the next bare /organize load (one year).
        response.set_cookie("organize_by", organizer.name, max_age=31_536_000,
                            samesite="lax", httponly=True)
        if is_date:
            response.set_cookie("organize_grain", active_grain, max_age=31_536_000,
                                samesite="lax", httponly=True)
        return response

    def _memories_building_here() -> bool:
        return bool(app.state.memories_building) \
            and app.state.memories_owner == current_owner()

    @app.post("/organize/memories/rebuild")
    def memories_rebuild() -> RedirectResponse:
        # One build at a time per process (§3.2). The build makes many model calls,
        # so it runs on a daemon thread; the thread gets its own DB connection via
        # the thread-local AppContext.conn.
        owner_id = current_owner()
        with app.state.jobs_lock:
            if not app.state.memories_building:
                _start_memories(owner_id)   # a start that fails is logged; nothing runs
            elif app.state.memories_owner != owner_id \
                    and owner_id not in app.state.memories_waiting:
                # Another account's build runs: wait behind it and behind every
                # account already waiting, never cancel it (§3.2).
                app.state.memories_waiting.append(owner_id)
        return RedirectResponse("/organize?by=memories", status_code=303)

    def _start_next_memories() -> None:
        """On the finishing build's thread: start the build of the account that has
        waited longest. A build that cannot start is skipped (logged) for the next one,
        so no account waits behind a build that never runs."""
        with app.state.jobs_lock:
            app.state.memories_building = False
            while app.state.memories_waiting:
                if _start_memories(app.state.memories_waiting.pop(0)):
                    return

    def _start_memories(owner_id: int) -> bool:
        """Start the account's memories build on a daemon thread (call under
        `jobs_lock`). False when it could not start (logged): `memories_building` is
        then False, so nothing waits on a build that never runs (§3.2)."""
        try:
            ctx = context()
            client = app.state.inference_override or ctx.settings.build_inference_client()[0]
            model = planner_model()
        except Exception:  # a build that cannot start must not hold the slot
            logger.exception("starting the memories build of account %s failed", owner_id)
            return False
        app.state.memories_owner = owner_id
        app.state.memories_building = True
        app.state.memories_progress = {"done": 0, "total": 0}

        def on_progress(done: int, total: int) -> None:
            app.state.memories_progress = {"done": done, "total": total}

        def run() -> None:
            # ctx.conn is thread-local (§5): build the memories on this daemon
            # thread's own connection. Model work goes through the `models`
            # service conveyor (plan 18) — no coordinator here.
            try:
                build_memories(ctx.conn, client, model, owner_id,
                               force=True, progress=on_progress,
                               use_captions=ctx.settings.similar_use_captions)
            finally:
                _start_next_memories()

        return _launch_memories(threading.Thread(target=run, daemon=True))

    def _launch_memories(thread: threading.Thread) -> bool:
        """Start a memories thread and publish it (call under `jobs_lock`): whoever waits
        on `memories_build_thread` never sees a thread that has not started, and the
        job it hands over to cannot be published before it. A start that fails frees
        the slot, so the page never shows a build that no thread runs."""
        try:
            thread.start()
        except Exception:
            logger.exception("starting the memories build thread failed")
            app.state.memories_building = False
            return False
        app.state.memories_build_thread = thread
        return True

    @app.get("/organize/memories/progress", response_class=HTMLResponse)
    def memories_progress() -> HTMLResponse:
        # Polled by HTMX while a build runs. When it finishes, reload the page so
        # the freshly-built memories render (they are written atomically at the end).
        # A build of another account is not this account's: it reads as finished.
        if current_owner() in app.state.memories_waiting:
            return HTMLResponse(
                '<span hx-get="/organize/memories/progress" hx-trigger="every 1500ms"'
                ' hx-swap="outerHTML">'
                + html.escape(translate(ui_language(),
                                        "Waiting for another account's memories to finish…"))
                + '</span>'
            )
        if not _memories_building_here():
            return HTMLResponse("", headers={"HX-Refresh": "true"})
        prog = app.state.memories_progress
        total = prog["total"]
        pct = int(100 * prog["done"] / total) if total else 0
        line = translate(ui_language(), "Building memories… {done}/{total} ({percent}%)",
                         done=prog["done"], total=total, percent=pct)
        return HTMLResponse(
            '<span hx-get="/organize/memories/progress" hx-trigger="every 1500ms"'
            f' hx-swap="outerHTML">{html.escape(line)}</span>'
        )

    # --- the memory film (§11.1). A LEAF under the memory grid (§13.1). ---------
    def _language(lang: str | None) -> str:
        """The requested language, else the owner's stored choice.

        An unknown value degrades to the stored one rather than 404-ing: a stale
        bookmark must still play something."""
        ctx = context()
        if lang in LANGUAGES:
            return lang
        return get_language(ctx.conn, current_owner())

    def _grid_url(group_id: int) -> str:
        """The Organize grid a memory lives on: a tribute has its own (§11, §13.1)."""
        by = (TributesOrganizer.name if tribute_person(context().conn, group_id) is not None
              else MemoriesOrganizer.name)
        return f"/organize?by={by}"

    def _memory_group(key: str) -> int:
        ctx = context()
        group_id = group_id_for_album_key(ctx.conn, current_owner(), key)
        if group_id is None:
            raise HTTPException(status_code=404)
        return group_id

    @app.get("/feed/{key}", response_class=HTMLResponse)
    def feed(
        request: Request, key: str, lang: str | None = None, busy: str | None = None
    ) -> HTMLResponse:
        ctx = context()
        language = _language(lang)
        group_id = _memory_group(key)
        # The memory as written in the film's language, else in English (§13.2).
        text = memory_text(ctx.conn, group_id, language)
        presentation = read_presentation(ctx.conn, group_id, language)
        # The memory's own photographs, for the waiting screen: a film takes minutes,
        # most of it inside one MusicGen call, and a bar over an empty page is a long
        # time to look at nothing. Scattering the actual pictures makes the wait part
        # of the film rather than a gap before it (§11.1).
        notes = read_notes(ctx.conn, group_id)
        preview = [
            int(row["photo_id"])
            for row in ctx.conn.execute(
                "SELECT gp.photo_id FROM group_photos gp JOIN photos p"
                " ON p.id = gp.photo_id WHERE gp.group_id = ? AND p.thumb_key IS NOT NULL"
                " ORDER BY gp.rank LIMIT 14",
                (group_id,),
            )
        ]
        # Pressing Regenerate must LOOK like it did something: the moment a build for
        # this film is running or queued, the page shows progress and stops showing
        # the old film, even though the old row still exists until the new one
        # replaces it.
        building = _building_here(key, language, "film")
        queued = _queued_here(key, language, "film")
        states = film_states(ctx.conn, group_id)
        ready = (presentation is not None and presentation.status == "ready"
                 and presentation.narration_key is not None
                 and not building and not queued)
        narration = narration_rows(ctx.conn, group_id, language)
        idea = read_idea(ctx.conn, group_id)
        return templates.TemplateResponse(
            request,
            "feed.html",
            {
                "key": key,
                "title": text.title,
                "description": text.description,
                "language": language,
                # (code, label, done): ✓ on each language whose film plays now (D36).
                "languages": [
                    (code, LANGUAGE_DISPLAY[code],
                     code in states and states[code].ready
                     and not _building_here(key, code, "film")
                     and not _queued_here(key, code, "film"))
                    for code in LANGUAGES
                ],
                "language_name": language_name(language),
                # §13.1 rule 4: close is history.back(); this is only the deep-link
                # fallback for a feed opened cold from a pasted URL.
                "origin_url": _grid_url(group_id),
                "preview": preview,
                # What the viewer has already told us about this memory. Shown on the
                # page so the notes are visible where they were made, and fed into the
                # next generation (§11.3).
                "notes": notes,
                # Built from the SAME vocabulary the pipeline parses, so the legend can
                # never advertise a word that is ignored (§11.3).
                "legend": directive_legend(),
                # Serialised for the player, which floats them up at their own moment
                # in the film. `tojson` would escape into an HTML context; this is
                # inside a <script type="application/json"> block, so the only thing
                # that must not appear raw is a closing tag.
                "notes_json": json.dumps(
                    [{"id": n.id, "at": n.at_seconds, "stamp": n.stamp, "text": n.text}
                     for n in notes],
                    # A note may be in any language (§11.3); escaping it to \uXXXX would
                    # make the page unreadable and the tests lie about what it contains.
                    ensure_ascii=False,
                ).replace("</", "<\\/"),
                # The film's narration as editable rows, or the user's draft of it
                # (§11.3); the same `</` rule as the notes.
                "narration": narration,
                # With no film the panel has nothing to tell better, unless notes or an
                # edited narration of this language already steer the next Prepare (§11.3).
                "notes_offered": bool(notes) or narration.state == "draft",
                "narration_json": json.dumps(
                    narration.as_json(), ensure_ascii=False).replace("</", "<\\/"),
                # A film with no voice is not a film (§11.1). That holds for STORED
                # rows too, not just for new builds: rows written before narration
                # became mandatory are silent, and some carry an English script under a
                # Russian film. They are offered for re-preparing rather than played.
                "ready": ready,
                # Who narrates THIS film, from its own cast (D42); None = not recorded.
                "this_film": film_narrator(presentation.decisions) if ready else None,
                "has_music": bool(presentation and presentation.music_key),
                "has_narration": bool(presentation and presentation.narration_key),
                # Keyed by (key, language) so preparing English does not make Russian
                # look busy — each language is its own film (§11.1).
                "building": building or queued,
                # Set when Regenerate was refused because another film is being made.
                "busy": busy,
                # Who narrates the next film (D18): Automatic, a preset or a saved voice.
                # A stored choice that cannot narrate is one more option, still selected —
                # never shown as Automatic (D33, D38).
                "picker": _narrator_picker(ctx, group_id, language),
                # The film's idea for the next film, and what may fill its field: the ideas
                # this memory's films used and the memory's own plot (§11.1).
                "idea": idea,
                "idea_suggestions": idea_suggestions(ctx.conn, group_id, language, idea),
                # What a READY film is missing and why (no music), so a silent film
                # explains itself instead of looking broken.
                "missing": (presentation.error
                            if presentation and presentation.status == "ready" else None),
                # Make video on a ready film, and what became of the last one (§11.2).
                "video": _film_video(group_id, key, language) if ready else None,
                # Why the last run produced no film at all. Shown on the prepare card,
                # immediately, so a failure is never mistaken for "not prepared yet".
                "failed": (
                    _stale_reason(presentation)
                    if presentation and not building and not queued else None
                ),
            },
        )

    def _blocked_label(voice: SavedVoice, problem: str, language: str) -> str:
        """The picker label of a saved voice that cannot narrate a `language` film, as
        `film_take`'s problem names it (§11.1)."""
        ui = ui_language()
        name, film = voice.name, language_label(ui, language)
        if problem == "language":
            return translate(ui, "«{name}» — no {language} take", name=name, language=film)
        if problem == "waiting" and app.state.voice_hearings.hears(voice.id):
            return translate(ui, "«{name}» — hearing its words", name=name)
        if problem == "waiting":
            return translate(ui, "«{name}» — words not heard yet (open it under Voices)",
                             name=name)
        if problem == "unusable":
            return translate(ui, "«{name}» — no {language} take with usable words",
                             name=name, language=film)
        return translate(ui, "«{name}» — being deleted", name=name)

    def _narrator_picker(ctx: AppContext, group_id: int, language: str) -> dict:
        """The narrator select of both feed forms (§11.1, D78): the presets of the
        language, the saved voices ready for it, every other saved voice as a disabled
        option with its reason, the selected value ("" = Automatic), the stored choice
        that cannot narrate now as `(group, value, label)` or None, the voice that needs a
        take for this film as `(id, name)` or None, and whether voice copy speaks the
        language here. Decided from the catalog, this app's profile and the stored takes —
        no call to the models service."""
        owner_id = current_owner()
        ui = ui_language()
        clones = cloning_entry_for(ctx.settings.profile, language) is not None
        cast = castable_takes(ctx.conn, owner_id, language) if clones else []
        narrating = {voice.id for voice, _ in cast}
        blocked = [
            (str(voice.id), _blocked_label(
                voice, film_take(ctx.conn, owner_id, voice.id, language).problem, language))
            for voice in (list_voices(ctx.conn, owner_id) if clones else [])
            if not voice.deleting and voice.id not in narrating
        ]
        picker = {
            "presets": [(f"preset:{speaker.name}",
                         (f"{speaker.name} — {translate(ui, speaker.gender, context='voice')}, "
                          f"{translate(ui, speaker.register, context='voice')}: {speaker.note}"))
                        for speaker in offered(language)],
            "saved": [(str(voice.id), voice.name) for voice, _ in cast],
            "saved_blocked": blocked,
            "selected": "",
            "unavailable": None,
            "needs_take": None,
            "voice_copy": clones,
        }
        choice = read_narrator(ctx.conn, group_id, language)
        if choice is None:
            return picker
        if choice.preset_speaker is not None:
            found = resolve(language, choice.preset_speaker)
            if found is not None:
                return picker | {"selected": f"preset:{found}"}
            value = f"preset:{choice.preset_speaker}"
            return picker | {"selected": value, "unavailable": (
                "preset", value,
                translate(ui, "«{name}» — not offered for {language} films",
                          name=choice.preset_speaker, language=language_label(ui, language)))}
        voice = (get_voice(ctx.conn, owner_id, choice.voice_id)
                 if choice.voice_id is not None else None)
        if voice is None:
            unavailable = ("deleted", translate(ui, "A deleted saved voice"))
        elif voice.deleting:
            unavailable = (str(voice.id),
                           translate(ui, "«{name}» — being deleted", name=voice.name))
        elif not clones:
            unavailable = (str(voice.id), translate(
                ui, "«{name}» — voice copy is not available on this device", name=voice.name))
        elif voice.id not in narrating:
            # The stored choice stays selected, once, with the label of its disabled option.
            problem = film_take(ctx.conn, owner_id, voice.id, language).problem
            unavailable = (str(voice.id), _blocked_label(voice, problem, language))
            picker = picker | {
                "saved_blocked": [option for option in blocked if option[0] != str(voice.id)],
                "needs_take": (voice.id, voice.name) if problem != "deleting" else None,
            }
        else:
            return picker | {"selected": str(voice.id)}
        return picker | {"selected": unavailable[0], "unavailable": ("saved", *unavailable)}

    def _store_narrator(group_id: int, language: str, narrator: str) -> None:
        """Validate and store the posted narrator, BEFORE any build starts or queues.
        "" = Automatic, "preset:<name>" = a catalog speaker, else a saved voice id, which
        must be ready for the language (`film_take`, §11.1). Raises 404/409
        with the reason the feed form shows (D38): the film failure's own text."""
        ctx = context()
        owner_id = current_owner()
        if narrator == "":
            set_narrator(ctx.conn, group_id, language, None)
            return
        if narrator.startswith("preset:"):
            name = narrator.removeprefix("preset:").strip()
            found = resolve(language, name)
            if found is not None:
                set_narrator(ctx.conn, group_id, language, preset_speaker=found)
                return
            if name and any(resolve(code, name) for code in LANGUAGES if code != language):
                raise HTTPException(status_code=409, detail=UserMessage(
                    "«{name}» cannot narrate in {language}. Choose another narrator.",
                    name=name, language=language_name(language)))
            raise HTTPException(status_code=404, detail=UserMessage("Unknown preset voice."))
        if narrator == "deleted":
            raise HTTPException(status_code=409, detail=UserMessage(
                "The saved voice chosen for this film was deleted. Choose another narrator."))
        voice = get_voice(ctx.conn, owner_id, int(narrator)) if narrator.isascii() and narrator.isdigit() else None
        if voice is None:
            raise HTTPException(status_code=404, detail=UserMessage("Unknown saved voice."))
        if cloning_entry_for(ctx.settings.profile, language) is None:
            raise HTTPException(status_code=409, detail=UserMessage(
                "«{name}» cannot narrate: voice copy is not available on this device.",
                name=voice.name))
        problem = film_take(ctx.conn, owner_id, voice.id, language).problem
        if problem is not None:
            raise HTTPException(status_code=409,
                                detail=_cannot_narrate(voice.name, problem, language))
        try:
            set_narrator(ctx.conn, group_id, language, voice.id)
        except VoiceDeleting as error:  # deleted in the gap since the checks above
            raise HTTPException(status_code=409, detail=_cannot_narrate(
                voice.name, "deleting", language)) from error

    def _stale_reason(presentation) -> str | None:
        """Why this film is not being played, or None when it is fine.

        Two cases reach here: a run that genuinely failed, and a row from before
        narration became mandatory — silent, and sometimes carrying an English script
        under a Russian film. Both are dead ends the user can only fix by preparing
        again, so both say so.
        """
        if presentation.status == "running":
            return translate(ui_language(), "The last run was interrupted before it finished "
                             "— the app restarted, or it was stopped. Nothing was saved. "
                             "Prepare it again.")
        if presentation.status == "failed":
            return presentation.error
        if presentation.narration_key is None:
            return translate(ui_language(), "This film was made before narration became "
                             "required, so it has no voice. Prepare it again to get one.")
        return None

    @app.post("/feed/{key}/note")
    def feed_note(
        key: str, at: float = Form(default=0.0), text: str = Form(default="")
    ) -> JSONResponse:
        """Record what the viewer said, at the second of the film they said it.

        The one thing generation cannot know is what the day MEANT to the person who
        lived it (§11.3). Posted from the paused player, so it answers JSON rather
        than redirecting — the film must not lose its place to save a note.
        """
        ctx = context()
        note = add_note(ctx.conn, _memory_group(key), at, text)
        if note is None:
            return JSONResponse({"saved": False}, status_code=400)
        return JSONResponse({"saved": True, "id": note.id, "at": note.at_seconds,
                             "stamp": note.stamp, "text": note.text})

    @app.post("/feed/{key}/note/{note_id}")
    def feed_note_edit(
        key: str, note_id: int, at: float = Form(default=0.0), text: str = Form(default="")
    ) -> JSONResponse:
        """Rewrite a note in place, keeping its position on the timeline.

        Editing is delete-then-add rather than an UPDATE so the text goes through the
        same trimming and capping as a new note, and an edit to nothing removes it.
        """
        ctx = context()
        group_id = _memory_group(key)
        existing = read_notes(ctx.conn, group_id)
        match = next((n for n in existing if n.id == note_id), None)
        if match is None:
            raise HTTPException(status_code=404)
        delete_note(ctx.conn, group_id, note_id)
        note = add_note(ctx.conn, group_id, at or match.at_seconds, text)
        if note is None:
            return JSONResponse({"saved": False, "deleted": True})
        return JSONResponse({"saved": True, "id": note.id, "at": note.at_seconds,
                             "stamp": note.stamp, "text": note.text})

    @app.post("/feed/{key}/note/{note_id}/delete")
    def feed_note_delete(key: str, note_id: int) -> RedirectResponse:
        ctx = context()
        delete_note(ctx.conn, _memory_group(key), note_id)
        return RedirectResponse(f"/feed/{key}", status_code=303)

    _REFUSAL_STATUS = {"stale": 409, "missing": 404, "empty": 400, "empty_text": 400,
                       "bracket": 400, "too_long": 400}

    def _narration_reply(change: Callable[[], NarrationRows]) -> JSONResponse:
        """The whole payload after a narration change, or the refusal (§2.19 D, D114)."""
        try:
            rows = change()
        except NarrationRefused as refused:
            return JSONResponse(
                {"saved": False, "error": refused.code,
                 "message": refused.translated(ui_language())},
                status_code=_REFUSAL_STATUS[refused.code])
        return JSONResponse({"saved": True, **rows.as_json()})

    @app.get("/feed/{key}/narration")
    def feed_narration(key: str, lang: str | None = None) -> JSONResponse:
        """The narration rows the panel shows; "Load the current narration" reads it."""
        group_id = _memory_group(key)
        return JSONResponse(narration_rows(context().conn, group_id, _language(lang)).as_json())

    @app.post("/feed/{key}/narration/{n:int}")
    def feed_narration_save(
        key: str, n: int, lang: str | None = Form(default=None), source: str = Form(default=""),
        draft: str = Form(default=""), revision: int = Form(default=0),
        text: str = Form(default=""),
    ) -> JSONResponse:
        """Change the words of passage `n`; an empty text removes it. JSON, like a note,
        so the film keeps its place."""
        group_id = _memory_group(key)
        return _narration_reply(lambda: save_passage(
            context().conn, group_id, _language(lang), n, text,
            source=source, draft=draft, revision=revision))

    @app.post("/feed/{key}/narration/{n:int}/delete")
    def feed_narration_delete(
        key: str, n: int, lang: str | None = Form(default=None), source: str = Form(default=""),
        draft: str = Form(default=""), revision: int = Form(default=0),
    ) -> JSONResponse:
        group_id = _memory_group(key)
        return _narration_reply(lambda: remove_passage(
            context().conn, group_id, _language(lang), n,
            source=source, draft=draft, revision=revision))

    @app.post("/feed/{key}/narration/discard")
    def feed_narration_discard(
        key: str, lang: str | None = Form(default=None), source: str = Form(default=""),
        draft: str = Form(default=""), revision: int = Form(default=0),
    ) -> JSONResponse:
        """"Write a new story": drop the edited narration; the next build tells anew."""
        group_id = _memory_group(key)
        return _narration_reply(lambda: discard_draft(
            context().conn, group_id, _language(lang),
            source=source, draft=draft, revision=revision))

    @app.post("/feed/{key}/narration/rewrite")
    def feed_narration_rewrite(
        key: str, lang: str | None = Form(default=None), source: str = Form(default=""),
        draft: str = Form(default=""), revision: int = Form(default=0),
        changes: str = Form(default="[]"),
    ) -> JSONResponse:
        """Use this: the proposal's whole patch, in one write or none (§11.3)."""
        group_id = _memory_group(key)
        try:
            patch = read_changes(changes)
        except RephraseRefused as refused:
            return JSONResponse({"saved": False, "error": "unreadable",
                                 "message": refused.translated(ui_language())}, status_code=400)
        return _narration_reply(lambda: rewrite_passages(
            context().conn, group_id, _language(lang), patch,
            source=source, draft=draft, revision=revision))

    @app.post("/feed/{key}/narration/rephrase")
    def feed_narration_rephrase(
        key: str, lang: str | None = Form(default=None), source: str = Form(default=""),
        draft: str = Form(default=""), revision: int = Form(default=0),
        request: str = Form(default=""), history: str = Form(default="[]"),
        proposal: str = Form(default="[]"),
    ) -> JSONResponse:
        """Start one rephrase and answer at once (§11.3). It writes nothing."""
        ctx = context()
        group_id = _memory_group(key)
        language = _language(lang)
        if _building_here(key, language, "film") or _queued_here(key, language, "film"):
            return JSONResponse(
                {"error": "building",
                 "message": translate(ui_language(),
                                      "This film is being made. Ask again when it is ready.")},
                status_code=409)
        posted = (source, draft, revision)
        try:
            _check_fresh(narration_rows(ctx.conn, group_id, language), posted)
            ask = Ask(group_id, language, posted, clean_request(request),
                      read_history(history), read_changes(proposal), planner_model())
        except NarrationRefused as refused:
            return JSONResponse({"error": refused.code,
                                 "message": refused.translated(ui_language())},
                                status_code=_REFUSAL_STATUS[refused.code])
        except RephraseRefused as refused:
            return JSONResponse({"error": "unreadable",
                                 "message": refused.translated(ui_language())},
                                status_code=400)
        job = app.state.rephrases.start(key, ask, current_owner())
        if job is None:
            return JSONResponse(
                {"error": "busy",
                 "message": translate(ui_language(),
                                      "Another account is rephrasing a narration. Ask again in a moment.")},
                status_code=409)
        return JSONResponse({"job": job}, status_code=202)

    @app.get("/feed/{key}/narration/rephrase/{job}")
    def feed_narration_rephrase_state(key: str, job: str) -> JSONResponse:
        """The job's stage and percent, then its result. A result is compared with the
        current rows on every read, so an old answer never looks current."""
        group_id = _memory_group(key)
        state = app.state.rephrases.snapshot(key, job)
        if state is None:
            raise HTTPException(status_code=404)
        # Sent already in the UI language: the panel shows the line as it is (§13.2).
        state["stage"] = job_stage_line(ui_language(), state["stage"])
        result = state.get("result")
        if result is not None:
            base = result["base"]
            current = narration_rows(context().conn, group_id, state["language"]).triple
            state["outdated"] = (base["source"], base["draft"], base["revision"]) != current
        return JSONResponse(state)

    @app.post("/feed/{key}/narration/rephrase/{job}/cancel")
    def feed_narration_rephrase_cancel(key: str, job: str) -> JSONResponse:
        """Drop the job for the page. Never waits: the model call cannot be stopped."""
        _memory_group(key)
        if not app.state.rephrases.cancel(key, job):
            raise HTTPException(status_code=404)
        return JSONResponse({"cancelled": True})

    @app.post("/feed/{key}/rebuild")
    def feed_rebuild(key: str) -> RedirectResponse:
        """Retell THIS memory: a new title, description and photo order (§11).

        Distinct from Regenerate, which remakes the FILM from the memory as it stands.
        This remakes the memory itself — the thing the film is made of — and is the only
        way its photo order changes (§11.1). One memory, not the whole library: a full
        rebuild re-clusters everything and a memory you liked can come back split.
        """
        ctx = context()
        group_id = _memory_group(key)
        grid_url = _grid_url(group_id)
        client = app.state.inference_override or ctx.settings.build_inference_client()[0]
        model = planner_model()
        owner_id = current_owner()
        with app.state.jobs_lock:
            if app.state.memories_building:
                return RedirectResponse(grid_url, status_code=303)
            app.state.memories_owner = owner_id
            app.state.memories_building = True
            app.state.memories_progress = {"done": 0, "total": 1}

        def run() -> None:
            # ctx.conn is thread-local (§5), so this daemon thread uses its own.
            try:
                rebuild_memory(ctx.conn, client, model, owner_id, group_id,
                               use_captions=ctx.settings.similar_use_captions)
            except Exception:  # a failed retelling must leave the old memory standing
                logger.exception("rebuilding memory %s failed", key)
            finally:
                app.state.memories_progress = {"done": 1, "total": 1}
                _start_next_memories()

        with app.state.jobs_lock:
            _launch_memories(threading.Thread(target=run, daemon=True))
        # Back to the memory grid, which is where the button lives: the memory is what
        # changed, and its films are gone until it is prepared again.
        return RedirectResponse(grid_url, status_code=303)

    @app.post("/organize/memories/{group_id}/delete")
    def memory_delete(request: Request, group_id: int) -> Response:
        """Delete ONE memory or tribute, named by its stored id (§11, §13).

        Not by its `memory-<index>` key: keys are positions, so after one delete a stale
        page's key names a different memory."""
        ctx = context()
        owner_id = current_owner()
        if album_key_for_group(ctx.conn, owner_id, group_id) is None:
            raise HTTPException(status_code=404)
        grid_url = _grid_url(group_id)
        with app.state.jobs_lock:
            # A retelling writes to its memory by id; Retell is refused the same way.
            if _memories_building_here():
                return RedirectResponse(grid_url, status_code=303)
            # Only this account's films carry its keys; another account's film is left
            # as is, and so is a story video, which belongs to no memory.
            building = (app.state.feed_building if app.state.feed_owner == owner_id
                        and app.state.feed_kind != "story" else None)
            queued = (app.state.feed_queued if app.state.feed_queued_owner == owner_id
                      and app.state.feed_queued_kind != "story" else None)
            building_id = (group_id_for_album_key(ctx.conn, owner_id, building[0])
                           if building is not None else None)
            queued_id = (group_id_for_album_key(ctx.conn, owner_id, queued[0])
                         if queued is not None else None)
            waiting_ids = [(index, group_id_for_album_key(ctx.conn, owner_id, key))
                           for index, (waiting_owner, key, _) in
                           enumerate(app.state.feed_waiting) if waiting_owner == owner_id
                           and app.state.feed_waiting_kinds.get(owner_id, "film") != "story"]
            delete_memory(ctx.conn, owner_id, group_id)
            logger.info("memory %s deleted", group_id)
            # The keys after the deleted memory moved down by one: a film of another
            # memory follows its memory to the new key. One of the deleted memory is
            # stopped, as Cancel does, so nothing of it is saved.
            for index, waiting_id in reversed(waiting_ids):
                language = app.state.feed_waiting[index][2]
                if waiting_id in (None, group_id):
                    del app.state.feed_waiting[index]
                    app.state.feed_waiting_kinds.pop(owner_id, None)
                else:
                    app.state.feed_waiting[index] = (
                        owner_id, album_key_for_group(ctx.conn, owner_id, waiting_id), language)
            if queued is not None:
                if queued_id in (None, group_id):
                    _take_queued_film()  # as Cancel: the next waiting film moves up
                else:
                    app.state.feed_queued = (album_key_for_group(ctx.conn, owner_id, queued_id),
                                             queued[1])
            if building is not None:
                if building_id in (None, group_id):
                    app.state.feed_run += 1
                    app.state.feed_building = None
                    app.state.feed_progress = {}
                else:
                    app.state.feed_building = (
                        album_key_for_group(ctx.conn, owner_id, building_id), building[1])
        if request.headers.get("HX-Request") == "true":
            # The page reloads in place: it keeps its scroll, and every card gets its key.
            return Response(status_code=200, headers={"HX-Refresh": "true"})
        return RedirectResponse(grid_url, status_code=303)

    @app.get("/feed/{key}/timeline.json")
    def feed_timeline(key: str, lang: str | None = None) -> JSONResponse:
        presentation = read_presentation(context().conn, _memory_group(key), _language(lang))
        if presentation is None:
            raise HTTPException(status_code=404)
        return JSONResponse(presentation.timeline)

    @app.get("/feed/{key}/audio/{kind}")
    def feed_audio(key: str, kind: str, lang: str | None = None) -> Response:
        ctx = context()
        presentation = read_presentation(ctx.conn, _memory_group(key), _language(lang))
        if presentation is None or kind not in ("music", "narration"):
            raise HTTPException(status_code=404)
        blob = presentation.music_key if kind == "music" else presentation.narration_key
        if not blob or not ctx.audio.exists(blob):
            raise HTTPException(status_code=404)
        return Response(ctx.audio.read(blob), media_type="audio/wav")

    @app.post("/feed/{key}/prepare")
    async def feed_prepare(request: Request, key: str) -> RedirectResponse:
        # The raw form, not `narrator: str | None = Form(None)`: FastAPI turns an EMPTY
        # form value into the default, so "" (Automatic) and an absent field (no picker
        # on the page: keep the stored choice, D18) would both arrive as None.
        form = await request.form()
        marker = form.get(CSRF_FIELD)
        if is_cross_site(request) or lacks_same_origin_marker(
                request, marker if isinstance(marker, str) else None):
            raise HTTPException(status_code=403)
        lang = form.get("lang", "")
        narrator = form.get("narrator")
        idea = form.get("idea")
        return await run_in_threadpool(
            _prepare, key, lang if isinstance(lang, str) else "",
            narrator if isinstance(narrator, str) or narrator is None else "",
            idea if isinstance(idea, str) or idea is None else "",
        )

    def _prepare(key: str, lang: str, narrator: str | None,
                 idea: str | None = None) -> RedirectResponse:
        language = _language(lang)
        group_id = _memory_group(key)   # 404 early rather than inside the thread
        # The idea is checked before anything is stored, and stored before the build
        # starts, so the build reads it. An absent field keeps the stored idea (§11.1).
        if idea is not None and len(normalised(idea)) > MAX_IDEA_CHARS:
            raise HTTPException(status_code=422, detail=UserMessage(
                "The idea is longer than this app allows: {length} characters, at most "
                "{limit}.", length=len(normalised(idea)), limit=MAX_IDEA_CHARS))
        if narrator is not None:
            _store_narrator(group_id, language, narrator)
        if idea is not None:
            set_idea(context().conn, group_id, idea)
        if not spend_for(context(), "film"):
            raise HTTPException(status_code=402, detail=UserMessage(NO_TOKENS))
        building = _request_job(key, language, current_owner(), "film")
        if building is None:
            return RedirectResponse(f"/feed/{key}?lang={language}", status_code=303)
        busy_key, busy_language = building
        return RedirectResponse(
            f"/feed/{key}?lang={language}&busy={busy_key}:{busy_language}",
            status_code=303,
        )

    def _request_job(key: str, language: str, owner_id: int,
                     kind: str) -> tuple[str, str] | None:
        """Start a film or a video now, or queue it (§3.2). Returns the account's own job
        this one stops first, or None."""
        with app.state.jobs_lock:
            building = app.state.feed_building
            if building is None and not app.state.feed_slot_busy:
                _start_film(key, language, owner_id, kind)
                return None
            # One job at a time per process, a film or a video (§3.2). Rather than a dead
            # end — "wait, or go cancel it somewhere else" — QUEUE this one: the finishing
            # thread starts it. A cancelled job still finishing its model call holds the
            # slot too.
            _queue_film(owner_id, key, language, kind)
            if building is None or app.state.feed_owner != owner_id:
                # Another account's job, or a cancelled one finishing: wait behind
                # it and never cancel it (§3.2).
                return None
            app.state.feed_run += 1        # stop our own running one; ours is queued
        return building

    def _building_here(key: str, language: str, kind: str) -> bool:
        return app.state.feed_building == (key, language) \
            and app.state.feed_kind == kind and app.state.feed_owner == current_owner()

    def _queued_here(key: str, language: str, kind: str) -> bool:
        owner_id = current_owner()
        return (app.state.feed_queued == (key, language) and app.state.feed_queued_kind == kind
                and app.state.feed_queued_owner == owner_id) \
            or ((owner_id, key, language) in app.state.feed_waiting
                and app.state.feed_waiting_kinds.get(owner_id, "film") == kind)

    def _queue_film(owner_id: int, key: str, language: str, kind: str) -> None:
        """Hold one waiting job per account (call under `jobs_lock`). A new request
        replaces only the account's own waiting job, in its place in the line."""
        if app.state.feed_queued is None or app.state.feed_queued_owner == owner_id:
            app.state.feed_queued = (key, language)
            app.state.feed_queued_kind = kind
            app.state.feed_queued_owner = owner_id
            return
        app.state.feed_waiting_kinds[owner_id] = kind
        waiting = app.state.feed_waiting
        for index, (waiting_owner, _, _) in enumerate(waiting):
            if waiting_owner == owner_id:
                waiting[index] = (owner_id, key, language)
                return
        waiting.append((owner_id, key, language))

    def _take_queued_film() -> tuple[str, str, int, str] | None:
        """Remove the next waiting job and move the line up (call under
        `jobs_lock`). Returns (key, language, owner, kind) or None."""
        queued, owner_id = app.state.feed_queued, app.state.feed_queued_owner
        kind = app.state.feed_queued_kind
        app.state.feed_queued = None
        if app.state.feed_waiting:
            next_owner, next_key, next_language = app.state.feed_waiting.pop(0)
            app.state.feed_queued = (next_key, next_language)
            app.state.feed_queued_kind = app.state.feed_waiting_kinds.pop(next_owner, "film")
            app.state.feed_queued_owner = next_owner
        return None if queued is None else (*queued, owner_id, kind)

    def _start_film(key: str, language: str, owner_id: int, kind: str = "film") -> bool:
        """Begin one film — or, with `kind="video"`, one film's video (§11.2) — on a daemon
        thread, and hand off to a queued one on the way out so a Regenerate pressed during
        a build is honoured without the request ever blocking. `owner_id` is explicit: the hand-off runs on the finishing
        thread, which has no request. Call under `jobs_lock`. False when no film
        started — the memory is gone, or a step of the start failed (logged) — and then
        the slot and the page are as they were, so the caller moves on (§3.2)."""
        group_id, shots = None, None
        try:
            ctx = context()
            if kind == "story":
                waiting = app.state.story_inputs.get(owner_id)
                if waiting is None or waiting[0] != key:  # replaced or cancelled
                    return False
                shots = app.state.story_inputs.pop(owner_id)[1]
            else:
                group_id = group_id_for_album_key(ctx.conn, owner_id, key)
                if group_id is None:  # the memory went away while the film waited
                    return False
            client = ctx.settings.build_models_client()
            model = planner_model()
        except Exception:  # a film that cannot start must not hold the slot
            logger.exception("starting the %s for %s (%s) failed", kind, key, language)
            return False
        app.state.feed_run += 1
        run_id = app.state.feed_run
        app.state.feed_building = (key, language)
        app.state.feed_kind = kind
        app.state.feed_owner = owner_id
        app.state.feed_progress = {"stage": "starting", "fraction": 0.0}

        def on_progress(stage: str, fraction: float) -> None:
            if app.state.feed_run == run_id:
                app.state.feed_progress = {"stage": stage, "fraction": fraction}

        def run() -> None:
            # ctx.conn is thread-local (§5), so this daemon thread opens its own
            # connection. Generation goes through the models service conveyor.
            try:
                if kind == "story":
                    build_story_video(ctx.conn, client, VideoStorage(
                        audio=ctx.audio, originals=ctx.originals, derived=ctx.derived,
                        videos=ctx.videos), owner_id, shots, language=language,
                        progress=on_progress, cancelled=lambda: app.state.feed_run != run_id)
                    return
                if kind == "video":
                    build_video(ctx.conn, client, VideoStorage(
                        audio=ctx.audio, originals=ctx.originals, derived=ctx.derived,
                        videos=ctx.videos), owner_id, group_id, language=language,
                        planner_model=model, progress=on_progress,
                        cancelled=lambda: app.state.feed_run != run_id)
                    return
                # A memory built before it had text in this language gets it now, once:
                # the film page shows the title and description in the film's language
                # (§11, §13.2).
                if language != DEFAULT_LANGUAGE:
                    on_progress("writing the title", 0.0)
                    ensure_memory_text(ctx.conn, RemoteInferenceClient(client), model,
                                       group_id, language)
                    if app.state.feed_run != run_id:
                        raise Cancelled("writing the title")
                build_presentation(ctx.conn, client, ctx.audio, owner_id, group_id,
                                   language=language, planner_model=model,
                                   progress=on_progress,
                                   cancelled=lambda: app.state.feed_run != run_id,
                                   voices=ctx.voices, voice_lock=app.state.voice_calls,
                                   profile=ctx.settings.profile)
            except Cancelled:
                logger.info("%s for %s (%s) cancelled", kind, key, language)
            except (NarrationFailed, VideoFailed) as exc:
                # Already recorded as a `failed` row with this reason — the page reads
                # it from there, so nothing more is needed than not crashing.
                logger.error("%s for %s (%s) failed: %s", kind, key, language, exc)
            except Exception:  # a failed job must never kill the app
                logger.exception("making the %s for %s (%s) failed", kind, key, language)
            finally:
                # A stale orphan must not touch state a newer build owns...
                if app.state.feed_run == run_id:
                    app.state.feed_building = None
                    app.state.feed_progress = {}
                # ...but it IS the thread that just released the GPU, so it hands off
                # to anything queued either way. Cancel leaves nothing queued; a
                # Regenerate-while-busy queues itself and starts here.
                # A build may leave a replaced conditioning blob (§2.7): drain it now,
                # not at the next delete or restart.
                try:
                    app.state.voice_drain.wake()
                except Exception:  # a cleanup must never block the queued film
                    logger.exception("waking the voice drain after %s (%s) failed", key, language)
                # The next waiting film whose memory still exists starts; with none,
                # the slot is free. Both under the lock, so a Prepare never queues
                # behind a slot that no thread will hand over.
                # A film that cannot start is skipped (logged) for the next one.
                with app.state.jobs_lock:
                    started = False
                    try:
                        while not started and (queued := _take_queued_film()) is not None:
                            started = _start_film(*queued)
                    finally:
                        if not started:
                            app.state.feed_slot_busy = False

        thread = threading.Thread(target=run, daemon=True)
        # Started before it is published, under the caller's lock: whoever waits on
        # `feed_build_thread` never sees a thread that has not started, and the job it
        # hands over to cannot be published before it. The slot is busy only once a
        # thread really runs; a start that fails leaves no "being made" behind.
        try:
            thread.start()
        except Exception:
            logger.exception("starting the film thread for %s (%s) failed", key, language)
            app.state.feed_building = None
            app.state.feed_progress = {}
            return False
        app.state.feed_slot_busy = True
        app.state.feed_build_thread = thread
        return True

    @app.get("/feed/{key}/prepare/progress", response_class=HTMLResponse)
    def feed_progress(key: str, lang: str | None = None) -> HTMLResponse:
        return _job_progress(key, _language(lang), "film")

    def _job_progress(key: str, language: str, kind: str) -> HTMLResponse:
        # Polled by HTMX while the job runs. It reports the STAGE and a percentage,
        # because "composing the music" is minutes long and a static sentence is
        # indistinguishable from a hung process (§11.1).
        if not _building_here(key, language, kind) and not _queued_here(key, language, kind):
            return HTMLResponse("", headers={"HX-Refresh": "true"})
        # Escaped, and `percent` is coerced to an int, because this fragment is built
        # by hand rather than rendered through Jinja's autoescaping. `key` only gets
        # here when it matches `feed_building` — which `_memory_group` validated — but
        # that is a guard in another function, and this must not depend on it.
        safe_key = html.escape(key, quote=True)
        safe_language = html.escape(language, quote=True)
        base, cancel = {
            "film": (f"/feed/{safe_key}/prepare", f"/feed/{safe_key}/cancel"),
            "video": (f"/feed/{safe_key}/video", f"/feed/{safe_key}/video/cancel"),
            "story": ("/library/videos/story", "/library/videos/story/cancel"),
        }[kind]
        ui = ui_language()
        # Queued behind another job: say so and keep polling, rather than reloading
        # the page in a loop until our turn comes.
        if _queued_here(key, language, kind):
            other = app.state.feed_building
            if other is not None and app.state.feed_owner != current_owner():
                waiting = translate(ui, "another account's film")
            else:
                waiting = (f"{other[0]}:{other[1]}" if other
                           else translate(ui, "another film"))
            line = html.escape(translate(ui, "waiting for {film} to stop…", film=waiting))
            return HTMLResponse(
                f'<div class="feed-progress" hx-get="{base}/progress?lang={safe_language}"'
                f' hx-trigger="every 1s" hx-swap="outerHTML">'
                f'<div class="feed-bar"><span style="width: 0%"></span></div>'
                f'<p class="feed-step">{line}</p></div>'
            )
        state = app.state.feed_progress or {}
        stage = html.escape(job_stage_line(ui, str(state.get("stage", "starting"))))
        percent = max(0, min(100, int(100 * float(state.get("fraction", 0.0)))))
        return HTMLResponse(
            f'<div class="feed-progress" hx-get="{base}/progress?lang={safe_language}"'
            f' hx-trigger="every 1s" hx-swap="outerHTML">'
            f'<div class="feed-bar"><span style="width: {percent}%"></span></div>'
            f'<p class="feed-step">{stage} · {percent}%</p>'
            f'<form method="post" action="{cancel}">'
            f'<input type="hidden" name="lang" value="{safe_language}">'
            f'<button class="feed-cancel" type="submit">{html.escape(translate(ui, "Cancel"))}'
            '</button></form></div>'
        )

    @app.post("/feed/{key}/cancel")
    def feed_cancel(key: str, lang: str = Form(default="")) -> RedirectResponse:
        _cancel_job(current_owner(), "film")
        return RedirectResponse(f"/feed/{key}?lang={_language(lang)}", status_code=303)

    def _cancel_job(owner_id: int, kind: str) -> None:
        # Release the USER immediately. The worker thread cannot be interrupted inside
        # a multi-minute model call, so cancelling used to appear to do nothing until
        # that call returned. Bumping the run id both makes the thread stop at its next
        # stage AND marks it stale, so whatever it was making is discarded rather than
        # saved. The UI is free at once; the GPU finishes its current call in the
        # background and throws the result away.
        with app.state.jobs_lock:
            # Only this account's own job of this kind: another account's runs on (§3.2).
            if (app.state.feed_building is not None and app.state.feed_owner == owner_id
                    and app.state.feed_kind == kind):
                app.state.feed_run += 1
                app.state.feed_building = None
                app.state.feed_progress = {}
            if app.state.feed_waiting_kinds.get(owner_id, "film") == kind:
                app.state.feed_waiting = [
                    job for job in app.state.feed_waiting if job[0] != owner_id
                ]
                app.state.feed_waiting_kinds.pop(owner_id, None)
            if (app.state.feed_queued is not None and app.state.feed_queued_owner == owner_id
                    and app.state.feed_queued_kind == kind):
                _take_queued_film()

    # --- generated videos (design §11.2, §13) -----------------------------------
    @app.post("/feed/{key}/video")
    def feed_video(request: Request, key: str, lang: str = Form(default=""),
                   csrf: str | None = Form(default=None)) -> RedirectResponse:
        """Make video on a ready film: a job in the one generation slot (§3.2, §11.2). An
        accepted one costs a non-administrator one free token, like a film Prepare."""
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        ctx = context()
        language = _language(lang)
        group_id = _memory_group(key)
        if not _video_offered(ctx):
            raise HTTPException(status_code=409, detail=UserMessage(NO_VIDEO_SERVICE))
        presentation = read_presentation(ctx.conn, group_id, language)
        if (presentation is None or presentation.status != "ready"
                or presentation.narration_key is None):
            raise HTTPException(status_code=409, detail=UserMessage(
                "This film is not ready. Prepare it first, then make its video."))
        if not spend_for(ctx, "video"):
            raise HTTPException(status_code=402, detail=UserMessage(NO_TOKENS))
        _request_job(key, language, current_owner(), "video")
        return RedirectResponse(f"/feed/{key}?lang={language}", status_code=303)

    @app.get("/feed/{key}/video/progress", response_class=HTMLResponse)
    def feed_video_progress(key: str, lang: str | None = None) -> HTMLResponse:
        return _job_progress(key, _language(lang), "video")

    @app.post("/feed/{key}/video/cancel")
    def feed_video_cancel(key: str, lang: str = Form(default="")) -> RedirectResponse:
        _cancel_job(current_owner(), "video")
        return RedirectResponse(f"/feed/{key}?lang={_language(lang)}", status_code=303)

    def _film_video(group_id: int, key: str, language: str) -> dict:
        """The video part of a ready film's page (§11.2): whether this device has a video
        service set up, the job of this film, the last attempt's failure, and its ready
        video."""
        ctx = context()
        owner_id = current_owner()
        making = _building_here(key, language, "video") or _queued_here(key, language, "video")
        attempt = latest_attempt(ctx.conn, owner_id, group_id, language)
        problem = None
        if attempt is not None and not making:
            if attempt.status == "failed":
                problem = attempt.error
            elif attempt.status == "running" and not app.state.feed_slot_busy:
                problem = translate(ui_language(), "The last video run was interrupted before "
                                    "it finished — the app restarted. Nothing was saved. Make "
                                    "it again.")
        return {"offered": _video_offered(ctx),
                "making": making, "problem": problem,
                "ready": film_video(ctx.conn, owner_id, group_id, language) is not None}

    def _video_row(video_id: int):
        video = read_video(context().conn, current_owner(), video_id)
        if video is None or video.status != "ready" or not video.storage_key:
            raise HTTPException(status_code=404)
        return video

    def _video_card(video, ui: str) -> dict:
        minutes, seconds = divmod(round(video.seconds), 60)
        return {"id": video.id, "title": video.title, "generated": video.generated,
                "language": language_label(ui, video.language),
                "length": f"{minutes}:{seconds:02d}", "created": video.created_at[:10]}

    # --- the anemica caller token and the video from a story (TECH-276) -------------
    def _require_video_admin() -> None:
        """The Video service page is the administrator's; with login off, the box's one
        user's (D4)."""
        account = current_account()
        if context().settings.require_login and (account is None or not account.is_admin):
            raise HTTPException(status_code=403)

    def _video_job_waits_or_runs() -> bool:
        """Whether a video or story job runs, finishes a cancelled call or waits, or an
        app start still cancels interrupted videos (call under `jobs_lock`)."""
        cancel = app.state.interrupted_videos_cancel
        return ((app.state.feed_slot_busy and app.state.feed_kind in VIDEO_KINDS)
                or (app.state.feed_queued is not None
                    and app.state.feed_queued_kind in VIDEO_KINDS)
                or any(app.state.feed_waiting_kinds.get(owner_id, "film") in VIDEO_KINDS
                       for owner_id, _, _ in app.state.feed_waiting)
                or (cancel is not None and cancel.is_alive()))

    def _admin_video_page(request: Request, error: str | None = None,
                          status_code: int = 200) -> HTMLResponse:
        spec = context().settings.build_models_client().video_spec()
        return templates.TemplateResponse(request, "admin_video.html", {
            "offered": spec.offered, "reason": spec.reason, "error": error},
            status_code=status_code)

    def _change_video_token(request: Request, csrf: str | None, change) -> Response:
        """Run `change(models client)` unless a video job runs or waits (D11); a refusal
        of the models service shows its reason on the page."""
        _require_video_admin()
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        client = context().settings.build_models_client()
        with app.state.jobs_lock:
            if _video_job_waits_or_runs():
                raise HTTPException(status_code=409, detail=UserMessage(VIDEO_TOKEN_BUSY))
            try:
                change(client)
            except httpx.HTTPStatusError as exc:
                try:
                    detail = exc.response.json().get("detail")
                except ValueError:
                    detail = None
                reason = detail if isinstance(detail, str) and detail else translate(
                    ui_language(), "The models service refused the change ({status}).",
                    status=exc.response.status_code)
                return _admin_video_page(request, reason, status_code=400)
            except httpx.HTTPError:
                return _admin_video_page(request, translate(
                    ui_language(), "The models service cannot be reached."), status_code=502)
        return RedirectResponse("/admin/video", status_code=303)

    @app.get("/admin/video", response_class=HTMLResponse)
    def admin_video(request: Request) -> HTMLResponse:
        """The Video service page: whether an anemica caller token is set (never the
        token), a field for a new one and Remove. The administrator only."""
        _require_video_admin()
        return _admin_video_page(request)

    @app.post("/admin/video/token")
    def admin_video_token(request: Request, token: str = Form(default=""),
                          csrf: str | None = Form(default=None)) -> Response:
        """Hand a new anemica caller token to the models service, which checks and keeps it."""
        answer = _change_video_token(request, csrf, lambda client: client.set_video_token(token))
        if isinstance(answer, RedirectResponse):
            logger.info("account %s set the anemica caller token", current_owner())
        return answer

    @app.post("/admin/video/token/remove")
    def admin_video_token_remove(request: Request,
                                 csrf: str | None = Form(default=None)) -> Response:
        """Make the models service forget the anemica caller token."""
        answer = _change_video_token(request, csrf, lambda client: client.clear_video_token())
        if isinstance(answer, RedirectResponse):
            logger.info("account %s removed the anemica caller token", current_owner())
        return answer

    def _story_job_here() -> tuple[str, str] | None:
        """This account's story job that runs or waits, as (key, language), or None."""
        owner_id = current_owner()
        if (app.state.feed_building is not None and app.state.feed_kind == "story"
                and app.state.feed_owner == owner_id):
            return app.state.feed_building
        if (app.state.feed_queued is not None and app.state.feed_queued_kind == "story"
                and app.state.feed_queued_owner == owner_id):
            return app.state.feed_queued
        if app.state.feed_waiting_kinds.get(owner_id) == "story":
            return next(((key, language) for waiting_owner, key, language
                         in app.state.feed_waiting if waiting_owner == owner_id), None)
        return None

    def _story_page(request: Request, *, error: str | None = None, story: str = "",
                    seconds: int = STORY_DEFAULT_SECONDS, status_code: int = 200) -> HTMLResponse:
        ctx = context()
        job = _story_job_here()
        attempt = None if job is not None else latest_story_attempt(ctx.conn, current_owner())
        problem, ready = None, None
        if attempt is not None:
            if attempt.status == "failed":
                problem = attempt.error
            elif attempt.status == "running" and not app.state.feed_slot_busy:
                problem = translate(ui_language(), "The last video run was interrupted before "
                                    "it finished — the app restarted. Nothing was saved. Make "
                                    "it again.")
            elif attempt.status == "ready":
                ready = attempt.id
        return templates.TemplateResponse(request, "video_story.html", {
            "offered": _video_offered(ctx), "making": job is not None,
            "progress_url": "/library/videos/story/progress",
            "problem": problem, "ready": ready, "error": error, "story": story,
            "seconds": seconds, "min_seconds": VIDEO_SERVICE.min_seconds,
            "max_seconds": VIDEO_SERVICE.max_seconds, "max_photos": VIDEO_SERVICE.max_shots,
        }, status_code=status_code)

    @app.get("/library/videos/story", response_class=HTMLResponse)
    def story_video_page(request: Request) -> HTMLResponse:
        """Video from a story: the form, the running job, or the last result."""
        return _story_page(request)

    @app.post("/library/videos/story")
    def story_video(
        request: Request,
        story: str = Form(default=""),
        seconds: str = Form(default="5"),
        photos: list[UploadFile] = File(default=[]),  # noqa: B008 - FastAPI's parameter-in-default idiom
        csrf: str | None = Form(default=None),
    ) -> Response:
        """Make a video from a typed story and its photos: a job in the one generation
        slot (§3.2, §11.2). An accepted one costs a non-administrator one free token."""
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        ctx = context()
        if not _video_offered(ctx):
            raise HTTPException(status_code=409, detail=UserMessage(NO_STORY_VIDEO_SERVICE))
        given = seconds.strip()
        length = int(given) if given.isascii() and given.isdigit() else 0
        # A form sent with no file chosen holds one empty part.
        uploads = [upload for upload in photos if upload.filename]
        try:
            prompts = story_prompts(story, len(uploads), length)
            # One photo is held at a time: each is read, shrunk, and its bytes let go.
            shots = []
            for number, (upload, prompt) in enumerate(zip(uploads, prompts, strict=True),
                                                      start=1):
                data = upload.file.read(STORY_PHOTO_MAX_BYTES + 1)
                if len(data) > STORY_PHOTO_MAX_BYTES:
                    raise StoryRefused("Photo {number} is larger than {limit} MB.",
                                       number=number, limit=STORY_PHOTO_MAX_BYTES // 2**20)
                shots.append(StoryShot(photo=story_photo(data, number), prompt=prompt,
                                       seconds=length))
        except StoryRefused as refused:
            return _story_page(request, error=refused.translated(ui_language()), story=story,
                               seconds=length or STORY_DEFAULT_SECONDS, status_code=400)
        if not spend_for(ctx, "video"):
            raise HTTPException(status_code=402, detail=UserMessage(NO_TOKENS))
        owner_id = current_owner()
        key = f"story-{next(app.state.story_runs)}"
        with app.state.jobs_lock:
            app.state.story_inputs[owner_id] = (key, shots)
            _request_job(key, ui_language(), owner_id, "story")
        logger.info("account %s asked for a story video: %d photos", owner_id, len(shots))
        return RedirectResponse("/library/videos/story", status_code=303)

    @app.get("/library/videos/story/progress", response_class=HTMLResponse)
    def story_video_progress() -> HTMLResponse:
        job = _story_job_here()
        if job is None:
            return HTMLResponse("", headers={"HX-Refresh": "true"})
        return _job_progress(job[0], job[1], "story")

    @app.post("/library/videos/story/cancel")
    def story_video_cancel(request: Request, csrf: str | None = Form(default=None)) -> Response:
        if is_cross_site(request):
            raise HTTPException(status_code=403)
        owner_id = current_owner()
        _cancel_job(owner_id, "story")
        with app.state.jobs_lock:
            app.state.story_inputs.pop(owner_id, None)
        return RedirectResponse("/library/videos/story", status_code=303)

    @app.get("/library/videos", response_class=HTMLResponse)
    def library_videos(request: Request) -> HTMLResponse:
        # The Generated videos grid: the owner's ready videos, newest first (§13.1).
        ui = ui_language()
        videos = list_ready_videos(context().conn, current_owner())
        return templates.TemplateResponse(
            request, "library_videos.html",
            {"videos": [_video_card(video, ui) for video in videos]})

    @app.get("/video/{video_id}", response_class=HTMLResponse)
    def video_page(request: Request, video_id: int) -> HTMLResponse:
        # A leaf one level under the Generated videos grid (`ctx=videos`, §13.1): prev and
        # next move only inside that grid's order.
        video = _video_row(video_id)
        ids = [listed.id for listed in list_ready_videos(context().conn, current_owner())]
        index = ids.index(video.id)
        return templates.TemplateResponse(request, "video.html", {
            "video": _video_card(video, ui_language()),
            "position": index + 1, "count": len(ids),
            "prev_id": ids[index - 1] if index > 0 else None,
            "next_id": ids[index + 1] if index + 1 < len(ids) else None,
        })

    @app.get("/video/{video_id}/file")
    def video_file(request: Request, video_id: int, download: int = 0) -> Response:
        # The MP4, with byte ranges for seeking; `download=1` saves it as an attachment.
        video = _video_row(video_id)
        path = context().videos.local_path(video.storage_key)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404)
        if download:
            return FileResponse(path, media_type="video/mp4",
                                filename=f"{_file_name(video.title)}.mp4")
        return FileResponse(path, media_type="video/mp4")

    def _file_name(title: str) -> str:
        """A download name from the video's title: letters, digits, spaces and dashes."""
        cleaned = re.sub(r"[^\w\- ]+", "", title, flags=re.UNICODE).strip()
        return cleaned[:80] or "video"

    @app.get("/video/{video_id}/poster")
    def video_poster(video_id: int) -> Response:
        video = _video_row(video_id)
        store = context().videos
        if not video.poster_key or not store.exists(video.poster_key):
            raise HTTPException(status_code=404)
        return Response(store.read(video.poster_key), media_type="image/jpeg")

    @app.get("/thumb/{photo_id}")
    def thumb(photo_id: int, size: str = "grid") -> Response:
        ctx = context()
        row = ctx.conn.execute(
            "SELECT content_hash, thumb_key FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, current_owner()),
        ).fetchone()
        if row is None or row["thumb_key"] is None:
            raise HTTPException(status_code=404)
        px = ctx.settings.thumb_detail_px if size == "detail" else ctx.settings.thumb_grid_px
        key = thumb_key(row["content_hash"], px)
        if not ctx.derived.exists(key):
            raise HTTPException(status_code=404)
        return Response(ctx.derived.read(key), media_type="image/jpeg")

    def _ordered_ids(params: dict[str, str]) -> list[int]:
        # The full ordered id list the library grid would show under these params
        # (search + filters + sort), without pagination — the sequence `/photo`
        # pages through when the collection is the library.
        ctx = context()
        owner = current_owner()
        query = params.get("q", "").strip()
        if query:
            embedder, _ = ctx.settings.build_embedder()
            fused = candidates(ctx.conn, embedder, owner, Query(text=query, k=200))
            where, where_params = _filter_where(ctx, params)
            if where and fused:
                placeholders = ", ".join("?" for _ in fused)
                allowed = {
                    row["id"] for row in ctx.conn.execute(
                        "SELECT p.id FROM photos p WHERE p.owner_id = ?" + where
                        + f" AND p.id IN ({placeholders})",
                        (owner, *where_params, *fused),
                    )
                }
                fused = [pid for pid in fused if pid in allowed]
            return fused
        where, where_params = _filter_where(ctx, params)
        order, order_params = _order_clause(params.get("sort"))
        sql = (
            "SELECT p.id FROM photos p WHERE p.owner_id = ? AND p.thumb_key IS NOT NULL"
            + where + order
        )
        return [row["id"] for row in ctx.conn.execute(sql, (owner, *where_params, *order_params))]

    def _photo_context(ctx_param: str | None, params: dict[str, str]) -> dict:
        # Resolve the collection a photo was opened within: an Organize album
        # (`album:<by>:<grain>:<key>` — covers date/camera/place/memories) or the
        # library (default). Returns its ordered ids, title, and description.
        ctx = context()
        owner = current_owner()
        language = ui_language()
        if ctx_param and ctx_param.startswith("album:"):
            parts = ctx_param.split(":", 3)
            if len(parts) == 4:
                _, by, grain, key = parts
                for album in get_organizer(by).organize(ctx.conn, owner, grain or None,
                                                         language=language):
                    if album.key == key:
                        return {"ids": album.photo_ids, "title": album.title,
                                "description": album.description,
                                # A memory carries what the VIEWER said about it
                                # (§11.3), so a photo opened inside one shows it under
                                # the memory's own title. Empty for every other kind of
                                # album — only a memory can be played and annotated.
                                "notes": _memory_notes(ctx.conn, owner, key)
                                if by in (MemoriesOrganizer.name, TributesOrganizer.name)
                                else []}
            # The album is gone (e.g. memories rebuilt) — fall back to the library.
        if ctx_param and ctx_param.startswith("chat-memory:"):
            # A memory shown IN chat, drilled into: the grid IS that memory, so it
            # pages within the memory's photos exactly like the Organize leaf does
            # — same resolution as `album:memories`, only the origin differs (close
            # returns to /chat, see _origin_url). §10, §13.1.
            key = ctx_param.split(":", 1)[1]
            for album in [*get_organizer(MemoriesOrganizer.name).organize(ctx.conn, owner,
                                                                          language=language),
                          *get_organizer(TributesOrganizer.name).organize(ctx.conn, owner,
                                                                          language=language)]:
                if album.key == key:
                    return {"ids": album.photo_ids, "title": album.title,
                            "description": album.description,
                            "notes": _memory_notes(ctx.conn, owner, key)}
            # The memory is gone (rebuilt) — fall back to the library.
        if ctx_param and ctx_param.startswith("stack:"):
            # A near-duplicate stack opened from its library tile or from the Review
            # stacks page (§6.3, §13.1): the leaf pages within the stack, cover first;
            # close returns to the page it was opened from (see _origin_url).
            stack = None
            try:
                stack = get_stack(ctx.conn, owner, int(ctx_param.split(":", 1)[1]))
            except (ValueError, OverflowError):
                pass
            if stack is not None:
                return {"ids": list(stack.photo_ids),
                        "title": translate_plural(language, "Stack of {count} photo",
                                                  "Stack of {count} photos",
                                                  len(stack.photo_ids)),
                        "description": None}
            # The stack is gone (a new stacking run renumbers them) — fall back to the library.
        if ctx_param and ctx_param.startswith("person:"):
            # A photo opened from a person page (§13.1): the grid IS that page, so the leaf
            # pages within the person's photos in its order; close returns to it.
            person = None
            try:
                person = get_person(ctx.conn, owner, int(ctx_param.split(":", 1)[1]))
            except (ValueError, OverflowError):
                pass
            if person is not None:
                return {
                    "ids": newest_shot_first(
                        ctx.conn, person_photos(ctx.conn, owner, person.id)
                    ),
                    "title": person.name,
                    "description": None,
                }
            # The person is gone or not the owner's — fall back to the library.
        if ctx_param and ctx_param.startswith("similar:"):
            # Drilled into a photo FROM another photo's "similar" strip: this layer
            # IS that origin photo's similar set, and it pages within it (§9, §13).
            origin_key, with_loose = _parse_similar_ctx(ctx_param)
            origin = _lookup_photo(ctx.conn, owner, origin_key)
            if origin is not None:
                rows = _similar_strip(ctx, origin["id"], loose=False)
                if with_loose:
                    rows = rows + _similar_strip(ctx, origin["id"], loose=True)
                ids = [r["id"] for r in rows]
                label = (origin["ai_title"] or origin["caption"]
                         or translate(language, "photo #{id}", id=origin["id"]))
                return {
                    "ids": ids, "title": translate(language, "Similar to {label}", label=label),
                    "description": None,
                    "compare": True,
                    "origin_id": origin["id"],  # the photo this layer is similar to
                    # The base photo's own words, so the leaf can show what it is
                    # being compared TO right above the comparison table (§13).
                    "origin_title": origin["ai_title"],
                    "origin_description": origin["ai_description"],
                    "origin_caption": origin["caption"],
                }
            # The origin is gone — fall back to the library.
        if ctx_param and ctx_param.startswith("duplicates:"):
            # Drilled into a photo FROM another photo's Duplicates section (§6.1): this
            # layer IS that origin photo's near-duplicate group, main photo first.
            origin = _lookup_photo(ctx.conn, owner, ctx_param.split(":", 1)[1])
            if origin is not None:
                label = (origin["ai_title"] or origin["caption"]
                         or translate(language, "photo #{id}", id=origin["id"]))
                return {
                    "ids": duplicate_group(ctx.conn, owner, origin["id"]),
                    "title": translate(language, "Near-duplicates of {label}", label=label),
                    "description": None,
                    "origin_id": origin["id"],
                }
            # The origin is gone — fall back to the library.
        if ctx_param and ctx_param.startswith("map:"):
            # A photo opened from a selected map cluster (§13.1): the grid is that cluster,
            # in the order its grid shows; close returns to the map at the same place.
            try:
                cell = MapCell.parse(ctx_param.split(":", 1)[1])
            except InvalidCell:
                cell = None
            if cell is not None:
                return {"ids": cell_photo_ids(ctx.conn, owner, cell),
                        "title": translate(language, "Map"), "description": None}
            # A malformed cell — fall back to the library.
        if ctx_param == "chat":
            # A cited photo's grid IS the conversation (§13.1): page within the
            # photos this chat session actually cited, and "close" returns to /chat.
            return {
                "ids": _session_cited_ids(ctx.conn, owner),
                "title": translate(language, "Chat"),
                "description": None,
            }
        query = params.get("q", "").strip()
        return {
            "is_library": True,
            # Prev/next steps over the tiles, exactly as the grid shows them (§6.3).
            "ids": [tile.photo_id for tile in _tiles(params)],
            "title": (translate(language, "Search: {query}", query=query) if query
                      else translate(language, "Library")),
            "description": None,
        }

    def _memory_notes(conn, owner_id: int, key: str) -> list:
        """The viewer's notes on one memory, by album key. Empty when it is not a
        memory or has none — the caller renders nothing in that case."""
        group_id = group_id_for_album_key(conn, owner_id, key)
        return read_notes(conn, group_id) if group_id is not None else []

    def _collection_for_photo(
        ctx_param: str | None, params: dict[str, str], photo_id: int
    ) -> tuple[dict, str | None, list[int]]:
        # Resolve the collection a photo pages within, falling back to the whole
        # library if the photo isn't actually a member (a stale link, a "similar"
        # jump). Shared by /photo and /photo/{id}/similar so both agree on exactly
        # which collection's members the similar strip must exclude (§13).
        collection = _photo_context(ctx_param, params)
        ids = collection["ids"]
        if ctx_param not in (None, "library") and collection.get("is_library"):
            # The collection the ctx names is gone (a rebuilt memory, a renumbered stack):
            # the photo is a plain library leaf, with no collage, no dead ctx carried on
            # its links, and close back to the library (§13.1).
            ctx_param = None
        if photo_id not in ids:
            # A stack member that is not its stack's tile (an old stack link) still pages
            # from its stack's place in the filtered grid, never from the bare library.
            library = collection if collection.get("is_library") else _photo_context(None, params)
            stack = stack_of_photo(context().conn, current_owner(), photo_id)
            members = set(stack.photo_ids) if stack is not None else set()
            shown = [photo_id if tile_id in members else tile_id for tile_id in library["ids"]]
            if photo_id in shown:
                ids = shown
                collection = {**library, "ids": ids}
            else:
                ids = _ordered_ids({})
                collection = {"title": translate(ui_language(), "Library"),
                              "description": None, "ids": ids}
            ctx_param = None
        return collection, ctx_param, ids

    def _session_cited_ids(conn, owner_id: int) -> list[int]:
        # The photos the current chat session cited, first-appearance order — the
        # ordered "grid" a cited photo pages within (§13.1).
        session_id = current_session(conn, owner_id)
        seen: dict[int, None] = {}
        for row in conn.execute(
            "SELECT sources FROM chat_messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ):
            for pid in json.loads(row["sources"] or "[]"):
                seen.setdefault(int(pid), None)
        return list(seen)

    def _lookup_photo(conn, owner_id: int, raw_id: str):
        try:
            return conn.execute(
                "SELECT id, ai_title, ai_description, caption FROM photos"
                " WHERE id = ? AND owner_id = ?",
                (int(raw_id), owner_id),
            ).fetchone()
        except (ValueError, TypeError, OverflowError):
            return None

    def _map_return(ctx_param: str | None, params: dict[str, str]) -> dict[str, str]:
        # The map place a map leaf, or its similar/duplicates detour, returns to (§13.1).
        # Empty for every other leaf, and when the selected cluster is not a valid cell.
        if not ctx_param or not ctx_param.startswith(("map:", "similar:", "duplicates:")):
            return {}
        state = MapState.parse(params)
        if state.cell is None:
            return {}
        return state.as_dict()

    def _origin_url(ctx_param: str | None, params: dict[str, str]) -> str:
        # ONE level up from this leaf — where "close" goes (§13.1 rule 4).
        map_return = _map_return(ctx_param, params)
        if ctx_param and ctx_param.startswith("map:"):
            return f"/map?{urlencode(MapState.parse(params).as_dict())}"
        if ctx_param == "chat" or (ctx_param and ctx_param.startswith("chat-memory:")):
            # A memory shown in chat pages within the memory, but "close" goes back
            # UP to the conversation it was surfaced in, not to Organize (§13.1).
            return "/chat"
        if ctx_param and ctx_param.startswith("album:"):
            parts = ctx_param.split(":", 3)
            if len(parts) == 4:
                _, by, grain, _key = parts
                return f"/organize?by={by}" + (f"&grain={grain}" if grain else "")
        if ctx_param and ctx_param.startswith("person:"):
            return f"/people/{ctx_param.split(':', 1)[1]}"
        if (ctx_param and ctx_param.startswith("stack:")
                and params.get("stack_origin") == STACK_ORIGIN_REVIEW):
            return "/stacks"
        library_query = _query_string(params)
        library_url = "/library" + (f"?{library_query}" if library_query else "")
        if ctx_param and ctx_param.startswith(("similar:", "duplicates:")):
            # The origin photo is the ONE extra level above a similar or a duplicates
            # leaf: close returns to it (carrying the library's own state so ITS close
            # still lands on the filtered grid), and closing there goes up to the grid.
            origin_id = (_parse_similar_ctx(ctx_param)[0] if ctx_param.startswith("similar:")
                         else ctx_param.split(":", 1)[1])
            if map_return:
                origin_query = urlencode({"ctx": f"map:{map_return['map_cell']}", **map_return})
                return f"/photo/{origin_id}?{origin_query}"
            sep = "&" if library_query else ""
            return f"/photo/{origin_id}?ctx=library{sep}{library_query}"
        return library_url


    def _parse_similar_ctx(ctx_param: str) -> tuple[str, bool]:
        """`similar:<id>` -> (id, False); `similar:<id>:more` -> (id, True).

        The `:more` suffix is set on thumbnails revealed by "Show more", so prev/next
        pages the set the user can actually SEE and never walks into photos that were
        never on screen (§13.1 rule 6). Everything else about the layer is identical,
        so `close` still goes origin → grid.

        A COLON, not a `+`: in a query string `+` decodes to a space, so `similar:67+more`
        arrived as `similar:67 more`, the photo lookup failed, and the layer silently
        fell back to the whole library — losing the user's place, which §13.1 forbids.
        """
        raw = ctx_param.split(":", 1)[1]
        return (raw[: -len(":more")], True) if raw.endswith(":more") else (raw, False)

    def _similar_strip(ctx, photo_id: int, *, loose: bool) -> list[dict]:
        """The similar strip for one photo (§9).

        `loose=False` is the default strip: strict gates, so a result is there because
        something real matched. `loose=True` returns ONLY the extra photos "Show more"
        reveals — the loose pass minus everything the strict pass already showed, so
        the two never overlap and a weak match can never outrank a real one.
        """
        strict = similar_photos(
            ctx.conn, current_owner(), photo_id, k=SIMILAR_K,
            min_cosine=ctx.settings.similar_min_cosine,
            caption_min=ctx.settings.similar_caption_min,
            score_min=ctx.settings.similar_score_min,
            dimension_weights=vocab.dimension_weights,
            use_captions=ctx.settings.similar_use_captions,
        )
        if not loose:
            return strict
        seen = {s["id"] for s in strict}
        wider = similar_photos(
            ctx.conn, current_owner(), photo_id, k=SIMILAR_K + signals.LOOSE_LIMIT,
            dimension_weights=vocab.dimension_weights,
            use_captions=ctx.settings.similar_use_captions,
            loose=True,
        )
        return [s for s in wider if s["id"] not in seen][: signals.LOOSE_LIMIT]

    @app.get("/photo/{photo_id}", response_class=HTMLResponse)
    def photo_detail(request: Request, photo_id: int) -> HTMLResponse:
        ctx = context()
        photo = ctx.conn.execute(
            "SELECT * FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, current_owner()),
        ).fetchone()
        if photo is None:
            raise HTTPException(status_code=404)
        sources = list(ctx.conn.execute(
            "SELECT rel_path FROM photo_sources WHERE photo_id = ? ORDER BY rel_path",
            (photo_id,),
        ))
        facets = list(ctx.conn.execute(
            "SELECT key, value_text, value_num FROM photo_facets WHERE photo_id = ? ORDER BY key",
            (photo_id,),
        ))
        wasted = (photo["bytes"] or 0) * max(0, len(sources) - 1)
        tags: dict[str, list[dict]] = {}
        for row in ctx.conn.execute(
            "SELECT t.dimension, t.label, pt.score, pt.source FROM photo_tags pt"
            " JOIN tags t ON t.id = pt.tag_id WHERE pt.photo_id = ?"
            " ORDER BY t.dimension, pt.score DESC",
            (photo_id,),
        ):
            tags.setdefault(row["dimension"], []).append(
                {"label": row["label"], "score": row["score"], "source": row["source"]}
            )
        # Page within the collection this photo was opened from (§13) — never leak
        # into another memory/album. `ctx` names the collection; ids are its order.
        params = _params(request)
        ctx_param = params.get("ctx")
        collection, ctx_param, ids = _collection_for_photo(ctx_param, params, photo_id)
        index = ids.index(photo_id) if photo_id in ids else -1
        prev_id = ids[index - 1] if index > 0 else None
        next_id = ids[index + 1] if 0 <= index < len(ids) - 1 else None
        # A memory/album is a bounded set, so the leaf can show the WHOLE collection
        # as a collage (§13). The library/search/similar collections are unbounded
        # or already shown, so they get no collage.
        collection_grid = ids if _has_member_collage(ctx_param) else None

        # Opened from another photo's "similar" strip: explain the match, base vs
        # this photo, strongest facet first (§13).
        similarity = None
        steps_up = bool(collection.get("origin_id")) and collection["origin_id"] != photo_id
        if steps_up and collection.get("compare"):
            similarity = similarity_breakdown(
                ctx.conn, current_owner(), collection["origin_id"], photo_id,
                dimension_weights=vocab.dimension_weights,
                min_cosine=ctx.settings.similar_min_cosine,
                caption_min=ctx.settings.similar_caption_min,
                use_captions=ctx.settings.similar_use_captions,
                language=ui_language(),
            )

        map_return = _map_return(ctx_param, params)
        if ctx_param and ctx_param.startswith("map:"):
            keep = {"ctx": ctx_param, **MapState.parse(params).as_dict()}
        else:
            keep = {
                k: v for k, v in params.items()
                if (k == "ctx" and ctx_param) or k.startswith(("f_", "n_", "t_"))
                or k in KEEP_KEYS
                or (k == "stack_origin" and v == STACK_ORIGIN_REVIEW
                    and bool(ctx_param) and ctx_param.startswith("stack:"))
            }
            keep.update(map_return)
        return templates.TemplateResponse(
            request,
            "photo.html",
            {
                "photo": photo, "sources": sources, "facets": facets,
                "wasted_bytes": wasted,
                "similarity": similarity,
                "embedded": photo["embedding_model"] is not None,
                "tags": tags,
                "people": people_in_photos(
                    ctx.conn, current_owner(), [photo_id]
                ).get(photo_id, []),
                "prev_id": prev_id, "next_id": next_id,
                "ctx_query": urlencode(keep),
                "origin_url": _origin_url(ctx_param, params),
                "collection": collection,
                "collection_grid": collection_grid,
                "position": index + 1 if index >= 0 else None,
                "total": len(ids),
                "close_replaces": steps_up,
                "map_leaf": bool(ctx_param and ctx_param.startswith("map:")),
                "map_return": urlencode(map_return),
                "duplicates": _duplicates_view(ctx, photo_id),
                "clip_busy": photo["media_type"] == "video" and ctx.conn.execute(
                    "SELECT 1 FROM jobs WHERE photo_id = ? AND status IN ('pending', 'running')"
                    " LIMIT 1", (photo_id,),
                ).fetchone() is not None,
                "clip_stopped": photo["media_type"] == "video" and _clip_stopped(ctx, photo_id),
            },
        )

    def _owned_clip(ctx: AppContext, photo_id: int) -> sqlite3.Row:
        row = ctx.conn.execute(
            "SELECT id, playback_key FROM photos"
            " WHERE id = ? AND owner_id = ? AND media_type = 'video'",
            (photo_id, current_owner()),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404)
        return row

    @app.get("/photo/{photo_id}/file")
    def photo_clip_file(photo_id: int) -> Response:
        # A clip's prepared browser copy, with byte ranges for seeking (§13). Only that
        # copy is ever served: never the original and never a key from the request.
        ctx = context()
        clip = _owned_clip(ctx, photo_id)
        path = ctx.derived.local_path(clip["playback_key"]) if clip["playback_key"] else None
        if path is None or not path.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="video/mp4")

    @app.post("/photo/{photo_id}/processing/cancel")
    def cancel_clip_processing(photo_id: int) -> RedirectResponse:
        # Cancel a clip's unfinished stages (§8). The original stays; a reprocess resumes.
        ctx = context()
        _owned_clip(ctx, photo_id)
        cancel_unfinished(ctx.conn, photo_id)
        return RedirectResponse("/upload", status_code=303)

    @app.post("/photo/{photo_id}/processing/resume")
    def resume_clip_processing(photo_id: int) -> RedirectResponse:
        # Resume one cancelled or failed clip (§8): it is prepared again and every later
        # stage follows. Only this clip, never the account's other clips.
        ctx = context()
        _owned_clip(ctx, photo_id)
        resume_clip(ctx.conn, photo_id)
        return RedirectResponse("/upload", status_code=303)

    def _duplicates_view(ctx: AppContext, photo_id: int) -> list[dict]:
        # The near-duplicate group of this photo for its Duplicates section (§6.1, §13):
        # main photo first, each with its likeness to the main photo and whether its
        # removal is pending. Empty when the photo is in no group.
        owner = current_owner()
        group = duplicate_group(ctx.conn, owner, photo_id)
        if not group:
            return []
        placeholders = ", ".join("?" for _ in group)
        hashes = {
            row["id"]: row["phash"] for row in ctx.conn.execute(
                f"SELECT id, phash FROM photos WHERE id IN ({placeholders})", group
            )
        }
        removing = removal_requested_ids(ctx.conn, owner)
        main_hash = hashes.get(group[0])
        return [
            {
                "id": member,
                "main": member == group[0],
                "likeness": likeness_percent(main_hash, hashes[member])
                if main_hash and hashes.get(member) else None,
                "removing": member in removing,
            }
            for member in group
        ]

    def _duplicates_response(request: Request, photo_id: int) -> HTMLResponse:
        state = MapState.parse(_params(request))
        return templates.TemplateResponse(
            request, "_duplicates.html",
            {"photo_id": photo_id, "duplicates": _duplicates_view(context(), photo_id),
             "map_return": urlencode(state.as_dict()) if state.cell else ""},
        )

    def _owned_photo_or_404(ctx: AppContext, photo_id: int) -> None:
        if ctx.conn.execute(
            "SELECT 1 FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, current_owner()),
        ).fetchone() is None:
            raise HTTPException(status_code=404)

    @app.post("/photo/{photo_id}/duplicates/{member_id}/remove", response_class=HTMLResponse)
    def remove_duplicate(request: Request, photo_id: int, member_id: int) -> HTMLResponse:
        # Remove one photo of this photo's near-duplicate group from the LIBRARY, never
        # from disk (§6.1): the request records the intent, the worker deletes it. The
        # section is answered in place, so no history entry is pushed (§13.1).
        ctx = context()
        _owned_photo_or_404(ctx, photo_id)
        owner = current_owner()
        group = duplicate_group(ctx.conn, owner, photo_id)
        if group and member_id not in group:
            raise HTTPException(status_code=404)
        try:
            # A photo in no group is refused by the removal itself, with its reason.
            request_photo_removal(ctx.conn, owner, member_id if group else photo_id)
        except PhotoRemovalRefused as refusal:
            raise HTTPException(status_code=409, detail=refusal) from refusal
        return _duplicates_response(request, photo_id)

    @app.post("/photo/{photo_id}/duplicates/remove-all", response_class=HTMLResponse)
    def remove_all_duplicates(request: Request, photo_id: int) -> HTMLResponse:
        ctx = context()
        _owned_photo_or_404(ctx, photo_id)
        try:
            request_group_removal(ctx.conn, current_owner(), photo_id)
        except PhotoRemovalRefused as refusal:
            raise HTTPException(status_code=409, detail=refusal) from refusal
        return _duplicates_response(request, photo_id)

    @app.get("/photo/{photo_id}/similar", response_class=HTMLResponse)
    def photo_similar(request: Request, photo_id: int) -> HTMLResponse:
        # The async counterpart to /photo's placeholder (§9.2, §13): runs the
        # expensive full-library similar scan off the critical path, resolving the
        # SAME collection (and its member-exclusion) as the main route so the two
        # never disagree.
        ctx = context()
        photo = ctx.conn.execute(
            "SELECT id FROM photos WHERE id = ? AND owner_id = ?",
            (photo_id, current_owner()),
        ).fetchone()
        if photo is None:
            raise HTTPException(status_code=404)
        params = _params(request)
        loose = params.get("loose") == "1"
        similar = _similar_strip(ctx, photo_id, loose=loose)
        ctx_param = params.get("ctx")
        map_return = _map_return(ctx_param, params)
        _collection, ctx_param, ids = _collection_for_photo(ctx_param, params, photo_id)
        collection_grid = ids if _has_member_collage(ctx_param) else None
        if collection_grid:
            # Don't repeat the collection's own photos in the "similar" strip — the
            # collage already shows them; a member appearing twice is noise (§13).
            members = set(collection_grid)
            similar = [s for s in similar if s["id"] not in members]
        return templates.TemplateResponse(
            request, "_similar.html",
            {"photo": photo, "similar": similar, "loose": loose,
             # Offer "Show more" only when the strict pass did not fill the strip —
             # a full strip already has more than anyone scrolls.
             "can_widen": not loose and len(similar) < SIMILAR_K,
             "ctx_query": urlencode({k: v for k, v in params.items() if k != "loose"}),
             "map_return": urlencode(map_return)},
        )

    def _clip_stopped(ctx: AppContext, photo_id: int) -> bool:
        # A clip whose work stopped (cancelled, or failed for good) and that nothing
        # is processing now: the place to offer its resume (§8).
        return ctx.conn.execute(
            "SELECT 1 FROM jobs j WHERE j.photo_id = ? AND j.status IN ('cancelled', 'failed')"
            " AND NOT EXISTS (SELECT 1 FROM jobs b WHERE b.photo_id = j.photo_id"
            "                 AND b.status IN ('pending', 'running')) LIMIT 1",
            (photo_id,),
        ).fetchone() is not None

    def _stopped_clips(ctx: AppContext, owner_id: int) -> list[dict]:
        rows = ctx.conn.execute(
            "SELECT p.id,"
            " (SELECT s.rel_path FROM photo_sources s WHERE s.photo_id = p.id"
            "  ORDER BY s.id LIMIT 1) AS path"
            " FROM photos p WHERE p.owner_id = ? AND p.media_type = 'video'"
            " AND EXISTS (SELECT 1 FROM jobs j WHERE j.photo_id = p.id"
            "             AND j.status IN ('cancelled', 'failed'))"
            " AND NOT EXISTS (SELECT 1 FROM jobs b WHERE b.photo_id = p.id"
            "                 AND b.status IN ('pending', 'running'))"
            " ORDER BY p.id LIMIT 20",
            (owner_id,),
        )
        return [{"id": row["id"], "path": row["path"]} for row in rows]

    def _clips_in_progress(ctx: AppContext, owner_id: int) -> list[dict]:
        current: dict[int, dict] = {}
        for row in ctx.conn.execute(
            "SELECT p.id, j.stage, j.status, j.progress,"
            " (SELECT s.rel_path FROM photo_sources s WHERE s.photo_id = p.id"
            "  ORDER BY s.id LIMIT 1) AS path"
            " FROM photos p JOIN jobs j ON j.photo_id = p.id"
            " WHERE p.owner_id = ? AND p.media_type = 'video'"
            " AND j.status IN ('pending', 'running') ORDER BY p.id",
            (owner_id,),
        ):
            rank = (row["status"] != "running", STAGES.index(row["stage"]))
            held = current.get(row["id"])
            if held is None or rank < held["rank"]:
                current[row["id"]] = {"id": row["id"], "stage": row["stage"], "path": row["path"],
                                      "progress": row["progress"], "rank": rank}
        return list(current.values())[:20]

    def progress_payload() -> dict:
        ctx = context()
        failures = list(
            ctx.conn.execute(
                "SELECT j.stage, j.error,"
                " (SELECT s.rel_path FROM photo_sources s WHERE s.photo_id = p.id"
                "  ORDER BY s.id LIMIT 1) AS path"
                " FROM jobs j JOIN photos p ON p.id = j.photo_id"
                " WHERE j.status = 'failed' AND p.owner_id = ? ORDER BY path LIMIT 50",
                (current_owner(),),
            )
        )
        last = ctx.conn.execute(
            "SELECT root_label FROM uploads WHERE owner_id = ? AND files_sent > 0"
            " ORDER BY id DESC LIMIT 1",
            (current_owner(),),
        ).fetchone()
        photo_count = ctx.conn.execute(
            "SELECT COUNT(*) AS n FROM photos WHERE owner_id = ?", (current_owner(),)
        ).fetchone()["n"]
        return {
            "stages": [
                # The account's own work only (§3.2), never the device's.
                (stage, owner_stage_counts(ctx.conn, current_owner(), stage),
                 format_speed(owner_stage_speed(ctx.conn, current_owner(), stage)))
                for stage in STAGES
            ],
            "failures": failures,
            # The folder currently in the library — persisted in `uploads`, so it
            # survives restarts (the file picker cannot remember a selection).
            "last_folder": last["root_label"] if last else None,
            "photo_count": photo_count,
            # The persistent folder list (§3.2c): every uploaded folder, deletable.
            "folders": list_folders(ctx.conn, current_owner()),
            # The near-duplicate stacking job line (§6.3), under the stage progress.
            "stack_job": job_status(ctx.conn, current_owner()),
            # Each clip still being processed: its current stage, how far, and Cancel (§8).
            "clips": _clips_in_progress(ctx, current_owner()),
            # Each clip whose processing stopped (cancelled or failed), with Resume (§8).
            "stopped_clips": _stopped_clips(ctx, current_owner()),
        }

    def _memory_card_html(question: str) -> str | None:
        # The Organize memory card(s) for a "show me a memory / all my memories"
        # question, rendered as HTML so chat shows the memory ITSELF (mosaic + title
        # + story), not just prose. A plural/all request renders EVERY memory's card
        # in order; a specific/singular one renders just its card. Reuses the shared
        # `_album_card.html` and links carry ctx=chat-memory:<key>, so drilling in
        # pages within the memory and "close" returns to the conversation (§10,
        # §13.1). Re-derived from the question (deterministic) — no extra stored
        # state, and history re-renders it.
        ctx = context()
        owner = current_owner()
        memories = memories_for_show(ctx.conn, owner, question)
        if not memories:
            return None
        language = ui_language()
        albums = {a.key: a for a in [
            *get_organizer(MemoriesOrganizer.name).organize(ctx.conn, owner, language=language),
            *get_organizer(TributesOrganizer.name).organize(ctx.conn, owner, language=language)]}
        cards: list[str] = []
        for memory in memories:
            key = album_key_for_group(ctx.conn, owner, memory["id"])
            album = albums.get(key) if key else None
            if album is None:
                continue
            cards.append(templates.env.get_template("_album_card.html").render(
                translation_context(language) | {"album": album,
                                                 "ctx": f"ctx=chat-memory:{key}"}
            ))
        return "\n".join(cards) if cards else None

    @app.get("/chat", response_class=HTMLResponse)
    def chat_page(request: Request) -> HTMLResponse:
        # Render the current session's persisted turns as static history (§10). A
        # "show me a memory" turn also re-renders its memory card, so the memory
        # survives reload just like the answer text does.
        ctx = context()
        prefs = get_prefs(ctx.conn, current_owner())
        session_id = current_session(ctx.conn, current_owner())
        messages = session_messages(ctx.conn, session_id)
        for m in messages:
            # Memory cards are a direct-DB affordance (§10): re-render them only when
            # "Direct answers" is on, so history matches how the turn was answered.
            m["memory_html"] = _memory_card_html(m["question"]) if prefs.direct_answers else None
        return templates.TemplateResponse(
            request, "chat.html",
            {
                "messages": messages,
                "model": planner_model(),
                "prefs": prefs,
            },
        )

    @app.post("/chat/new")
    def chat_new() -> RedirectResponse:
        ctx = context()
        new_session(ctx.conn, current_owner())
        return RedirectResponse("/chat", status_code=303)

    @app.post("/chat/prefs")
    def chat_prefs(
        guardrails: str | None = Form(None), direct_answers: str | None = Form(None)
    ) -> RedirectResponse:
        # Global per-owner chat toggles (§10). An unchecked box omits its field, so
        # presence == on. Persisted across every session; read on each stream turn.
        ctx = context()
        set_prefs(
            ctx.conn, current_owner(),
            guardrails=guardrails is not None, direct_answers=direct_answers is not None,
        )
        return RedirectResponse("/chat", status_code=303)

    @app.get("/chat/stream")
    def chat_stream(request: Request, q: str = "", csrf: str = "") -> StreamingResponse:
        # Gate off-topic questions, else retrieve + ground + stream (§10).
        # Retrieval gives the model candidates to reason over, but the UI and the
        # stored turn show only the photos the answer actually CITES (§6) — never
        # the loosely-related candidate set, which used to dump 30 thumbnails for
        # a one-photo answer. The finished turn is persisted.
        if is_cross_site(request) or lacks_same_origin_marker(request, csrf):
            raise HTTPException(status_code=403)
        ctx = context()
        owner_id = current_owner()
        account = current_account()
        language = get_ui_language(ctx.conn, owner_id)
        client, _ = ctx.settings.build_inference_client()
        model = planner_model()
        session_id = current_session(ctx.conn, owner_id)

        # "Thinking" is the wait BEFORE the answer starts — from the request landing
        # here to the first token going out. It covers routing, retrieval and, on the
        # Jetson, a model swap (a ~9 s llama-server reload, §8.1), which is the part
        # the user actually waits through. Streaming is deliberately NOT counted:
        # once tokens are arriving the user is reading, not waiting, and a long
        # answer is not a slow one.
        turn_started = time.monotonic()
        thinking_ms: int | None = None

        def _turn_ms() -> int:
            return int((time.monotonic() - turn_started) * 1000)

        def _done(**stats) -> str:
            # The done event carries the model and, for a generated answer, its
            # measured decode speed (tokens/sec). The wait is reported earlier, by
            # the `thinking` event — by `done` the user has read the whole answer.
            # It also carries the tokens left, so the nav count follows each question
            # (§3.2): only <main> is swapped, the nav is not rendered again.
            left = nav_tokens(ctx, account)
            if left is not None:
                stats |= {"tokens_left": left, "tokens_label": translate_plural(
                    language, "{count} token", "{count} tokens", left)}
            return "event: done\ndata: " + json.dumps({"model": model, **stats}) + "\n\n"

        prefs = get_prefs(ctx.conn, owner_id)

        if not spend_for(ctx, "chat"):
            refusal = translate(language, NO_TOKENS)

            def refused():
                yield "event: thinking\ndata: " + json.dumps({"elapsed_ms": _turn_ms()}) + "\n\n"
                yield f"data: {json.dumps({'delta': refusal})}\n\n"
                yield _done(error=True, no_tokens=True)

            return StreamingResponse(refused(), media_type="text/event-stream")

        def events():
            # Any failure below (most often the models service / llama-server being
            # down — see §8.1) is streamed to the UI as a plain error turn, never a
            # silent "(no answer)" bubble, and the partial answer + note is persisted.
            parts: list[str] = []

            def _thinking() -> str:
                """Stop the wait clock and announce it — emitted ONCE, immediately
                before the first text of the turn, so the UI can print "thought for
                12.4 s" ABOVE the answer as it starts rather than after it ends."""
                nonlocal thinking_ms
                if thinking_ms is None:
                    thinking_ms = _turn_ms()
                return (
                    "event: thinking\ndata: "
                    + json.dumps({"elapsed_ms": thinking_ms})
                    + "\n\n"
                )

            try:
                # The direct-DB layer (§10) — ONLY when "Direct answers" is on (default).
                # Every question the DB can answer unambiguously — counts, memory
                # show/list, periods — is answered straight from SQLite with NO model,
                # replies instantly even while ingest captions (§8.1), and NEVER reaches
                # the weak planner. A "show me a memory" turn also streams the memory
                # card. When the toggle is OFF, this whole step is skipped and the
                # fully-agentic loop below handles those questions with real count tools.
                if prefs.direct_answers:
                    quick = direct_answer(ctx.conn, owner_id, q)
                    if quick is not None:
                        yield _thinking()
                        yield f"data: {json.dumps({'delta': quick})}\n\n"
                        add_message(ctx.conn, session_id, q, quick, [], thinking_ms)
                        card = _memory_card_html(q)
                        if card is not None:
                            yield "event: memory\ndata: " + json.dumps({"html": card}) + "\n\n"
                        yield _done()
                        return
                # NEVER wake SigLIP until something has established this question is
                # about the photos (§10). gemma (3800) and siglip (3400) cannot both
                # fit the 5000 MB jetson budget (§8.1), so loading one evicts the
                # other, and bringing gemma back respawns `llama-server` with ~3 GB
                # of weights — ~9 s, measured. gemma is also the model most likely to
                # be ALREADY resident, so a speculative SigLIP load is not free: it
                # costs an eviction now and a reload after, and "how many planets are
                # in the solar system" pays both for a search it never needed.
                #
                # Guardrails ON establishes it BY POLICY — an off-topic message is
                # refused, so anything answered is about the library. Only then is
                # retrieving up front the cheap order (siglip → gemma, ONE swap).
                #
                # Guardrails OFF means only the model can decide, so gemma goes
                # first: a general question then costs NO swap at all, and a photo
                # question pays one only when it genuinely needs photos.
                primed_ids: list[int] | None = None
                if prefs.guardrails:
                    embedder, _ = ctx.settings.build_embedder()
                    primed_ids = search_library(ctx.conn, embedder, owner_id, q, k=12)

                decision = None
                if prefs.guardrails or prefs.direct_answers:
                    decision = route(client, model, q)
                # A question naming one of the owner's people is about the library
                # (§10 *Chat by person*): never refused, and a `none` route searches
                # that person's photos. The photo search reads the whole question,
                # because the router's short query can drop the name.
                if (decision is not None
                        and decision["tool"] in ("none", "search_library")
                        and people_in_text(ctx.conn, owner_id, q).person_ids):
                    decision = {"tool": "search_library", "query": q}
                # Guardrails ON (§10): a message the router sends to `none` is off-topic —
                # refuse with a fixed redirect, no generation, no search. Opt-in; off by
                # default so chat stays a general assistant. App-specific questions (counts,
                # memories, albums, uploads, tags…) are NEVER off-topic — `is_app_topic`
                # overrides the weak router so app functionality is never turned away.
                if prefs.guardrails and decision["tool"] == "none" and not is_app_topic(q):
                    yield _thinking()
                    yield f"data: {json.dumps({'delta': GUARDRAIL_REFUSAL})}\n\n"
                    add_message(ctx.conn, session_id, q, GUARDRAIL_REFUSAL, [], thinking_ms)
                    yield _done()
                    return
                if prefs.direct_answers:
                    if decision["tool"] == "search_library":
                        if primed_ids is not None:
                            # Guardrails ON: retrieval already ran BEFORE gemma, so
                            # reuse it — embedding again here would evict gemma and
                            # pay a ~9 s reload to bring it straight back.
                            ids = primed_ids
                        else:
                            embedder, _ = ctx.settings.build_embedder()
                            ids = search_library(
                                ctx.conn, embedder, owner_id, decision["query"] or q, k=12
                            )
                        messages = chat_messages(q, build_chat_context(ctx.conn, ids))
                    elif decision["tool"] == "search_memories":
                        mems = search_memories(ctx.conn, owner_id, decision["query"] or q)
                        block = "memories: " + (
                            "; ".join(f"{m['name']} ({m['size']} photos)" for m in mems)
                            or "none"
                        )
                        messages = chat_messages(q, block)
                    else:  # general knowledge / chit-chat — answer directly, no search
                        messages = general_chat_messages(q)
                else:
                    # Fully-agentic RAG (§10): "Direct answers" off, so the model calls
                    # REAL tools (count_photos / list_memories / count_periods / search) to
                    # gather facts + candidate photos, then a grounded answer streams from
                    # those facts. Memory-show is prose here (no card). Nothing gathered ->
                    # answer from general knowledge.
                    embedder, _ = ctx.settings.build_embedder()
                    # `prime` only under guardrails — see the note above the router.
                    # With guardrails off, the loop's own STEP 1 decides whether this
                    # is even a photo question, and gemma (usually already resident)
                    # answers a general one without ever waking SigLIP.
                    # Prime when we KNOW the question is about photos, without a
                    # model: guardrails guarantees it by policy, and "find/show me
                    # photos of X" says it outright. Both license waking SigLIP
                    # first; a general question still never loads it.
                    # A question naming a person asks for that person's photos too
                    # (§10 *Chat by person*), whatever the model then decides.
                    asks_photos = (is_photo_show(q)
                                   or bool(people_in_text(ctx.conn, owner_id, q).person_ids))
                    block, grounded = agentic_gather(
                        ctx.conn, embedder, client, model, owner_id, q,
                        prime=prefs.guardrails or asks_photos,
                        prime_as_evidence=asks_photos,
                    )
                    messages = (
                        agentic_answer_messages(q, block) if grounded
                        else general_chat_messages(q)
                    )
                # A citation is a claim about the user's own library, so it may only
                # name a photo the model was actually GIVEN. The prompt says so in
                # capitals and gemma4-E2B still emitted `[photo:1]` off a
                # `count: 1 photo(s)` line — reading a quantity as an id. Enforced
                # here instead, over the stream, because the answer arrives a
                # character at a time and a bad citation must never render at all.
                citations = CitationFilter(_context_photo_ids(messages))
                started_at = None
                chunks = 0
                for delta in client.stream(model, messages, temperature=0):
                    if started_at is None:  # clock starts at the first token, not the wait before it
                        started_at = time.monotonic()
                    chunks += 1
                    clean = citations.feed(delta)
                    if clean:
                        parts.append(clean)
                        # The wait ends at the first text the user SEES — a citation
                        # filtered out of the leading chunks is not an answer yet.
                        if thinking_ms is None:
                            yield _thinking()
                        yield f"data: {json.dumps({'delta': clean})}\n\n"
                tail = citations.flush()
                if tail:
                    parts.append(tail)
                    if thinking_ms is None:  # the whole answer was held back until now
                        yield _thinking()
                    yield f"data: {json.dumps({'delta': tail})}\n\n"
                if citations.dropped:
                    logger.warning(
                        "dropped fabricated citation(s) %s for q=%r", citations.dropped, q
                    )
                # Chunk count is a close proxy for tokens with an OpenAI-style stream
                # (one token per chunk); good enough for a live decode-speed readout.
                elapsed = (time.monotonic() - started_at) if started_at else 0.0
                tok_per_sec = round(chunks / elapsed, 1) if elapsed > 0 else None
                answer = "".join(parts)
                add_message(ctx.conn, session_id, q, answer, cited_ids(answer), thinking_ms)
                yield _done(tok_per_sec=tok_per_sec, tokens=chunks)
            except Exception:
                logger.exception("chat stream failed for q=%r", q)
                note = (
                    "⚠️ The assistant is unavailable right now — the model service "
                    "could not be reached. Please try again in a moment."
                )
                # A break if partial text already streamed, so the note stays legible.
                delta = ("\n\n" + note) if parts else note
                if thinking_ms is None:
                    yield _thinking()
                yield f"data: {json.dumps({'delta': delta})}\n\n"
                add_message(ctx.conn, session_id, q, "".join(parts) + delta, [], thinking_ms)
                yield _done(error=True)

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/upload", response_class=HTMLResponse)
    def upload_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "upload.html", progress_payload())

    @app.get("/upload/progress", response_class=HTMLResponse)
    def progress(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "_progress.html", progress_payload())

    @app.get("/upload/folders", response_class=HTMLResponse)
    def upload_folders(request: Request) -> HTMLResponse:
        folders = list_folders(context().conn, current_owner())
        return templates.TemplateResponse(request, "_folders.html", {"folders": folders})

    @app.post("/upload/folder/delete")
    def delete_folder(root_label: str = Form(...)) -> RedirectResponse:
        # Remove a folder from the LIBRARY (never the source folder on disk, §3.2c):
        # enqueue the deletion, the worker cascades it away. Returns to /upload.
        ctx = context()
        enqueue_folder_deletion(ctx.conn, current_owner(), root_label)
        return RedirectResponse("/upload", status_code=303)

    return app


def log_albums_to(path: Path) -> list[logging.Handler]:
    """Send the `albums` loggers (the memories build) to the terminal AND `path`.

    A build runs on a background thread, so its skip reasons only exist as log
    lines; the file keeps them after the terminal has scrolled away. The stream
    handler is needed too — once `albums` has any handler, Python's last-resort
    stderr output no longer applies to it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler(), logging.FileHandler(path)]
    albums = logging.getLogger("albums")
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
        albums.addHandler(handler)
    albums.setLevel(logging.WARNING)
    return handlers


def app_factory() -> FastAPI:
    from config import get_settings

    settings = get_settings()
    log_albums_to(settings.data_dir / "memories.log")
    return create_app(settings)




