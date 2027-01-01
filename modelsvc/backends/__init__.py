"""Config -> `ModelBackend` factory (design §5.1).

`build_backend` is the profile-config entrypoint to a running `models`
service: the real service main calls
`create_models_app(build_backend(settings))`.

Ruling R1: `FakeBackend` iff `settings.use_fake_embedder` — that flag alone
picks the fake path, kept deliberately simple.

Since plan 21 the four residency units are built by `SlotManager` from the
selected **catalog entries** (design §4.1), not from hardcoded model names. The
service holds no database, so it starts on the profile defaults; `app` pushes the
user's stored selection over `PUT /models/slots`.
"""

from modelsvc.backends.base import ModelBackend
from modelsvc.backends.caption_backend import CaptionBackend
from modelsvc.backends.composite import CompositeBackend
from modelsvc.backends.fake import FakeBackend
from modelsvc.backends.music_backend import MusicBackend
from modelsvc.backends.siglip_backend import SiglipBackend
from modelsvc.backends.text_backend import TextBackend
from modelsvc.backends.voice_backend import VoiceBackend
from modelsvc.video_service import resolve_pair


def build_backend(settings) -> ModelBackend:
    if settings.use_fake_embedder:
        return FakeBackend()
    # Board-only, but torch-free to CONSTRUCT: every unit registers lazy-importing
    # load/free callables, so this branch pulls torch/transformers (or spawns
    # llama-server) only when a request actually loads a model. ONE shared
    # inference client for both caption and text — the single gateway (§5.1).
    import psutil

    from inference.client import OpenAICompatClient
    from models import slots as slot_defaults
    from modelsvc.activity import Activity
    from modelsvc.downloads import Downloads
    from modelsvc.governor import MemoryGovernor
    from modelsvc.llm_process import build_llm_process
    from modelsvc.registry import ModelRegistry
    from modelsvc.scheduler import Scheduler
    from modelsvc.slots import SlotManager
    from modelsvc.voice_bakes import VoiceBakes

    inf = OpenAICompatClient(settings.inference_base_url or "")
    registry = ModelRegistry()
    # ONE download manager: the loads wait on the same downloads the popup shows (§4.1).
    downloads = Downloads(settings.data_dir / "models")
    manager = SlotManager(
        settings,
        registry,
        llm_factory=lambda planner, caption: build_llm_process(
            settings, planner=planner, caption=caption
        ),
        downloads=downloads,
    )
    # The service has no DB (§4.1): it starts on the profile defaults and `app`
    # pushes the stored selection on its next resources poll.
    manager.apply(slot_defaults.resolve_keys(None, settings))

    governor = MemoryGovernor(
        registry,
        measure_free_mb=lambda: psutil.virtual_memory().available / (1024 * 1024),
        budget_mb=settings.ram_budget_mb,
    )
    scheduler = Scheduler(
        governor, concurrency=settings.gpu_concurrency, idle_ttl_s=settings.llm_idle_ttl_s
    )
    activity = Activity()
    bakes = VoiceBakes(
        slots=manager, registry=registry, governor=governor, scheduler=scheduler,
        activity=activity, bake_root=settings.data_dir / "voice-bakes",
        profile=settings.profile,
    )
    # A restart ended any bake; its folder still holds copies of a person's takes (§5.1).
    bakes.sweep()

    # cloud keeps the OpenAI `/embeddings` path for caption text and hosts no
    # in-process text embedder, so its text unit is never registered.
    text_worker = (
        None if settings.profile == "cloud" else (lambda: manager.worker("text_embed"))
    )
    embed = SiglipBackend(lambda: manager.worker("image_embed"))
    # PROVIDERS, not snapshots: `app` pushes the user's stored slots after this runs
    # (the service has no DB), and every switch after that must be visible here —
    # otherwise the caption stamp and the resource bar keep naming the boot defaults.
    caption = build_caption_backend(settings, inf, entry=lambda: manager.entry("caption"))
    return CompositeBackend(
        embed=embed,
        caption=caption,
        # Providers again: either slot may be `off`, in which case `SlotManager`
        # registers no unit and `CompositeBackend` raises SlotOff before ever calling
        # these (§4.1, §11.1).
        voice=VoiceBackend(lambda: manager.worker("voice")),
        music=MusicBackend(lambda: manager.worker("music")),
        text=TextBackend(
            inf, text_worker=text_worker, model_name=lambda: manager.entry("planner").key,
            context_default=settings.llm_ctx,
        ),
        registry=registry,
        governor=governor,
        scheduler=scheduler,
        text_embed_needs=() if text_worker is None else ("text_embed",),
        slots=manager,
        downloads=downloads,
        profile=settings.profile,
        activity=activity,
        bakes=bakes,
        **_video_service(settings),
    )


def _video_service(settings) -> dict:
    """The anemica pair of Make video, read on every call from Settings or the
    environment, and the R2 reader of its clips, none when an R2 value is missing (§5.1):
    the backend then names the missing part."""
    parts: dict = {"video_pair": lambda: resolve_pair(settings)}
    if settings.anemica_clip_store_ready:
        from animation.anemica import R2Reader

        parts["r2"] = R2Reader(settings.anemica_r2_endpoint, settings.anemica_r2_bucket,
                               settings.anemica_r2_access_key_id.get_secret_value(),
                               settings.anemica_r2_secret_access_key.get_secret_value())
    return parts


def build_caption_backend(settings, inf=None, *, entry=None) -> CaptionBackend:
    """Config → `CaptionBackend` (design §4, §5.1). One captioner everywhere since
    plan 16: `OpenAICaptioner` over the OpenAI-compatible backend (llama-server on
    mac/jetson, vLLM on cloud).

    `inf` is the shared inference client `build_backend` also hands to
    `TextBackend` — the captioner reuses it instead of opening a second client.
    Falls back to building its own when called standalone (e.g. from tests) with
    no `inf` given. `entry` is a PROVIDER of the selected `caption` catalog entry,
    read on EVERY caption because the slot is switchable (§4.1): its key is the model
    name stored with every caption, its `prompt_template` selects the prompt. It
    defaults to the profile default, fixed — the standalone caller has no slots.
    `use_fake_inference` swaps in a `FakeInferenceClient`. Imports are local so
    importing this module never pulls in the HTTP client until a caller actually
    needs it.
    """
    from captioning.openai_captioner import OpenAICaptioner

    if settings.use_fake_inference:
        from inference.fakes import FakeInferenceClient

        fake = OpenAICaptioner(FakeInferenceClient([]), "fake")
        return CaptionBackend(lambda: fake)
    if inf is None:
        from inference.client import OpenAICompatClient

        inf = OpenAICompatClient(settings.inference_base_url or "")
    if entry is None:
        from models import catalog

        default = catalog.get("caption", catalog.default_key("caption", settings.profile))

        def entry():
            return default

    # One captioner per model, built on first use and kept: it is a thin wrapper over
    # the shared client, so switching back must not rebuild what it already had.
    built: dict[str, OpenAICaptioner] = {}

    def captioner() -> OpenAICaptioner:
        selected = entry()
        if selected.key not in built:
            built[selected.key] = OpenAICaptioner(
                inf, selected.key, prompt_key=selected.prompt_template
            )
        return built[selected.key]

    return CaptionBackend(captioner)
