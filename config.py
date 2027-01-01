from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from search import signals

Profile = Literal["mac", "jetson", "cloud"]

# Model ids per profile. On mac/jetson `llama-server` serves ONE gemma GGUF for
# BOTH text (planner/chat) and vision (caption) over the OpenAI `/v1` API, so
# both names point at the same model (plan 16, design §3.1/§4/§5.1). The name is
# passed through for storage/display; `llama-server` serves whatever `-m` loaded.
# Override per-deploy with IVMS777_CAPTION_MODEL / IVMS777_PLANNER_MODEL.
PROFILE_DEFAULTS: dict[Profile, dict[str, object]] = {
    "mac": {
        # EVERYTHING runs host-native on the Apple GPU — `make up` starts the
        # models service, the worker and the app as plain host processes (design
        # §3.1). Nothing model-related is containerised on mac, because Docker
        # Desktop has no Metal passthrough and a container can only fall back to
        # the CPU, which §3.1 forbids on every profile.
        #
        # One gemma4-E2B GGUF on a host-native llama-server (Metal), started by
        # `make llama-mac` on :8088 (plan 16). The models service does NOT
        # supervise it — it is an EXTERNAL server the service reuses (RemoteLlm),
        # so `llm_managed` is False; spawning a second llama-server would clash on
        # the same port. SigLIP and the caption-text embedder reach the same GPU
        # through torch's `mps` backend.
        #
        # NOT :8080 and NOT :9000. Both are among the most contended ports on a
        # developer's machine — here an OrbStack container publishes 8080 and a
        # ClickHouse publishes 9000 — and the collision is nasty rather than loud:
        # llama-server refuses to bind and says so, but the models service dies on
        # startup and the app then fails every model call for no visible reason.
        # These must stay in step with `LLAMA_PORT`/`MODELS_PORT` in the Makefile.
        "caption_model": "gemma4-E2B",
        "planner_model": "gemma4-E2B",
        "embed_device": "mps",
        "inference_base_url": "http://localhost:8088/v1",
        "ram_budget_mb": 24000,
        "models_base_url": "http://localhost:9100",
        "gpu_concurrency": 3,
        "llm_managed": False,
        "llm_idle_ttl_s": None,
        "llm_ngl": 99,
        # mac is not memory-bound: measured on a 32 GB machine, llama-server is 4.11 GiB
        # resident at -c 4096 and 4.28 GiB at -c 32768 — gemma's sliding-window attention
        # keeps the KV cache small, so the whole increase costs ~0.17 GiB. 4096 was the
        # ceiling that made a 40-shot memory unnarratable: its story prompt is ~6 300
        # tokens and llama-server rejected the call outright. `make up` starts the host
        # server with `-c $(LLAMA_CTX)` and exports the same number here.
        "llm_ctx": 32768,
        "llm_port": 8088,
    },
    "jetson": {
        # One gemma4-E2B GGUF on a containerised sm_87 CUDA llama-server, text +
        # vision on the GPU (design §3.1, plan 16). No Ollama, no in-process VLM.
        "caption_model": "gemma4-E2B",
        "planner_model": "gemma4-E2B",
        "embed_device": "cuda",
        "inference_base_url": "http://inference:8080/v1",
        # 7.4 GB usable, and app+worker+OS hold ~1.9 GB of it (measured: app 647 MB,
        # worker 625 MB, host ~600 MB). A 6000 budget over-commits the board before
        # a single model loads — the governor thought it had headroom while `free`
        # showed 461 MB and 1.2 GB had already gone to swap.
        "ram_budget_mb": 5000,
        "models_base_url": "http://models:9000",
        "tunnel_metrics_url": "http://cloudflared:20250",
        "gpu_concurrency": 1,
        "llm_managed": True,
        "llm_idle_ttl_s": 120,
        # GPU-ONLY, ALWAYS: every layer on the GPU, never a CPU offload (design
        # §3.1/§8.1). gemma is made to FIT instead — the conveyor evicts SigLIP +
        # nomic, the KV context is 2048, and the vision projector is the Q8_0 build
        # (~0.5 GB vs ~0.94 GB F16). If it still does not fit, llama-server aborts
        # and the error is surfaced; we shrink the footprint, never spill to CPU.
        "llm_ngl": 99,
        # 4096, not 2048: the story pass asks for up to 2000 answer tokens, and at 2048
        # a long idea left ~273 — the answer was cut mid-JSON and the film failed for
        # want of narration (design §3.1, §11.1).
        "llm_ctx": 4096,
        "llm_port": 8080,
    },
    "cloud": {
        # cloud is unchanged by plan 16 — still vLLM (open item).
        "caption_model": "qwen2.5vl:7b",
        "planner_model": "qwen2.5:3b",
        "embed_device": "cuda",
        "inference_base_url": "http://inference:8000/v1",
        "ram_budget_mb": 60000,
        "models_base_url": "http://models:9000",
        "tunnel_metrics_url": "http://cloudflared:20250",
        "gpu_concurrency": 4,
        "llm_managed": False,
        "llm_idle_ttl_s": None,
        "llm_port": 8080,
    },
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IVMS777_", extra="ignore")

    profile: Profile = "mac"
    data_dir: Path = Path("/data")

    # Slot overrides. Since plan 21 these are **catalog keys** (`models/catalog.py`),
    # not free-form model names: they are the fallback when nothing is stored in
    # `app_settings`, and `models/slots.py` ignores a value that is not an entry for
    # that slot on this profile (so a leftover `qwen2.5vl:7b` on cloud, or an old
    # Ollama tag, degrades to the profile default instead of failing to boot).
    caption_model: str | None = None
    planner_model: str | None = None
    # The feed's narration + soundtrack slots (§4.1, §11.1). Catalog keys, exactly
    # like the other slot overrides, and `off` is a real key. Deliberately NOT in
    # PROFILE_DEFAULTS: None means "use the catalog default for this profile", which
    # is what makes `music` off on jetson and on everywhere else without a second
    # place to keep that in step.
    voice_model: str | None = None
    music_model: str | None = None
    # Dedicated text embedder for caption semantics (§9). A chat model cannot
    # embed (no embedding head), and SigLIP's text tower has no text↔text
    # separation (design §4), so this is a purpose-built text embedder —
    # `nomic-embed-text-v1.5` by default (benchmarked on real captions, §4). Since
    # plan 16 drops Ollama, it is loaded IN-PROCESS in the `models` service (mac +
    # jetson) via `transformers`, not served by a text backend (design §4/§5.1).
    text_embed_model: str = "nomic-ai/nomic-embed-text-v1.5"
    embed_device: Literal["cpu", "cuda", "mps"] | None = None
    inference_base_url: str | None = None
    # Base URL of the `models` service (design §5.1, plan 15) — the one process
    # that imports torch/transformers and the only client of every inference
    # backend. `app`/`worker` reach every model/LLM through `build_models_client()`.
    models_base_url: str | None = None

    # The one owner when login is off, and the owner of the library that existed
    # before accounts (the first account gets this id, §3.2).
    owner_id: int = 1
    # Every page and API needs a logged-in account (§3.2). False keeps the
    # single-owner app: no login, every request is `owner_id`.
    require_login: bool = True
    # Tokens every non-administrator account gets for free (§3.2).
    free_tokens: int = Field(default=100, ge=0)
    # The running build, shown by the update notice (§13). `make run-jetson` sets the
    # short git commit; unset, the app's start time stands in for it.
    version: str | None = None
    thumb_grid_px: int = 320
    thumb_detail_px: int = 1600
    # Film sharing (§11.4). The public address of the player app, for an owner who runs
    # a named Cloudflare tunnel; unset, the address is the quick tunnel's.
    player_public_url: str | None = None
    # cloudflared's local metrics address, where `/quicktunnel` names the quick tunnel.
    # jetson/cloud: the compose service (PROFILE_DEFAULTS). mac: `make up` sets it to the
    # `make player` tunnel, so a process started elsewhere (a test) never asks a live one.
    tunnel_metrics_url: str | None = None
    # The key that signs share links; unset, `share_secret_path` holds it.
    share_secret: str | None = None
    # Make video's anemica job API and the R2 bucket its clips are read from (§5.1,
    # §11.2). Secrets of the models service only. The address and key are the
    # environment pair: a pair saved in Settings (`video_service_path`) wins over them.
    anemica_url: str | None = None
    anemica_api_key: SecretStr | None = None
    anemica_r2_endpoint: str | None = None
    anemica_r2_bucket: str = "anemica-films"
    anemica_r2_access_key_id: SecretStr | None = None
    anemica_r2_secret_access_key: SecretStr | None = None
    # Account email and the bot check of the public account forms (§3.2), through
    # Cloudflare. Secrets of `app` only. Without all three email keys and with login on,
    # the account pages refuse with an error; the Turnstile check runs only when both of
    # its keys are set.
    cloudflare_account_id: str | None = None
    cloudflare_email_token: SecretStr | None = None
    mail_from: str | None = None
    turnstile_site_key: str | None = None
    turnstile_secret: SecretStr | None = None
    player_port: int = 8001
    page_size: int = Field(default=100, ge=1, le=500)
    # Minimum tag score for a model tag to count in the sidebar and filters.
    tag_score_min: float = Field(default=0.2, ge=0.0, le=1.0)
    # "Similar photos" — the three GATES a caller may retune (§9). Weights and the
    # remaining gates live in `search/signals.py`, which also carries the measured
    # distribution behind each number. The one rule when changing these: NEVER set a
    # gate below the library's random-pair median, or the signal scores pure chance.
    #
    # Image cosine. SigLIP image cosines have a HIGH baseline — two RANDOM photos of
    # the reference library score a median 0.558 — so 0.80 (the top 4% of all pairs)
    # is the bar for a genuine look-alike.
    similar_min_cosine: float = Field(default=signals.STRICT.image, ge=0.0, le=1.0)
    # Caption-embedding cosine. Two RANDOM captions score a median 0.621, so the old
    # 0.60 sat *below* the noise and 64% of all pairs cleared it — that is why a
    # teddy bear matched a girl by a Christmas tree. 0.75 is the top 5%.
    similar_caption_min: float = Field(default=signals.STRICT.caption, ge=0.0, le=1.0)
    # Minimum FINAL score (0–1, a noisy-OR of the evidence) to be shown at all (§9).
    # Without it the strip always returns its full k, so a photo with nothing
    # genuinely like it got 12 fillers instead of an honest "nothing similar enough".
    # Measured against the old model over 22 seeds: below this the strip's tail
    # filled with moment-only pairs (a tire close-up matched a plastic container,
    # same minute, unrelated object). Those belong behind "Show more" (§9), not in
    # the default strip.
    similar_score_min: float = Field(default=signals.STRICT.score_min, ge=0.0, le=1.0)
    # Kill switch for the caption-meaning signal in "similar photos" (§9.3). False
    # drops it from BOTH halves — the candidate union and the scoring contribution —
    # leaving tags + image look-alike. It exists to measure what the caption signal
    # is actually worth (`scripts/caption_ablation.py`): if it earns nothing, the
    # nomic text embedder can be dropped from the resident set entirely (§8.1).
    similar_use_captions: bool = True

    # Near-duplicate stacks (§6.3): the lowest image cosine and the longest capture-time gap
    # at which two photos join one stack. 0.92 is the film's "unmistakably alike" bar.
    stack_min_cosine: float = Field(default=0.92, ge=0.5, le=1.0)
    stack_max_gap_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)

    # Near-duplicates (§6.1). Two photos are near-duplicates when their 64-bit perceptual
    # hashes differ in at most `duplicate_phash_max` bits and, when both are embedded, their
    # image cosine is at least `duplicate_image_min`. The burst pair of TECH-73 differs in 2
    # bits; a mirrored frame lands at ~32, the random-pair level. The cosine bar sits well
    # above the similar-strip gate (0.80, the top 4% of pairs) so it confirms the same scene.
    duplicate_phash_max: int = Field(default=10, ge=0, le=64)
    duplicate_image_min: float = Field(default=0.90, ge=0.0, le=1.0)

    # Face groups (§6, §8). The lowest cosine similarity at which a new face joins a
    # group; None means the face model's declared `match_threshold` (`models/catalog.py`).
    face_match_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    # The fewest faces a group with no person needs to be listed under "Faces to name":
    # single faces of strangers would flood the list (§13).
    face_group_min_faces: int = Field(default=2, ge=1)

    # Env override for the `image_embed` slot — a CATALOG KEY (`siglip2-so400m-384`),
    # never a bare HF repo id, exactly like `caption_model`/`planner_model` (§4.1).
    # `None` means "use the profile default". It used to default to the HF id
    # `siglip2-so400m-patch14-384`, which is not a catalog key: the resolver ignored
    # it, so the override did nothing while the string still leaked to the UI.
    embed_model_name: str | None = None
    use_fake_embedder: bool = False
    use_fake_inference: bool = False

    # Whether `/api/upload/finish` drains the ingest queue INLINE, in the app
    # process (§5, §8). True is the single-process convenience: a bare `uvicorn`
    # run and every test get a usable, searchable grid straight after upload
    # without a `worker` to poll.
    #
    # It must be False wherever a `worker` container runs — which is every
    # compose profile. The drain is a FULL pass over the whole queue, so with a
    # worker present it (a) holds the finish request open for the entire
    # library — minutes for a few hundred photos — and (b) puts a second drainer
    # on the same jobs, doubling CPU and GPU contention. On the Jetson that
    # showed up as `app` pinned at 100 % CPU for the whole ingest, racing the
    # worker for a GPU that only has `gpu_concurrency: 1`. `compose.yaml` sets
    # it False for `app`; §5's "app serves reads, worker owns writes" is the
    # deployed behaviour.
    inline_drain: bool = True

    # Usable RAM budget for the model conveyor (design §8.1). The MemoryGovernor
    # evicts resident models to keep the resident set within this ceiling AND
    # within measured free RAM. Per-profile default below.
    ram_budget_mb: int | None = None

    # --- Single model conveyor (design §5.1/§8.1, plan 18) ---
    # Max GPU-heavy ops the scheduler runs at once: 1 on jetson (serialize the
    # GPU), N on mac/cloud (parallel). Per-profile default below.
    gpu_concurrency: int | None = None
    # Whether the `models` service supervises `llama-server` as a child process
    # (mac/jetson). False on cloud (remote vLLM, not supervised).
    llm_managed: bool | None = None
    # Unload gemma after this many idle seconds to free ~2 GB for SigLIP-heavy
    # batches (jetson). None disables idle-unload (mac/cloud). Per-profile default.
    llm_idle_ttl_s: int | None = None
    # Per-UNIT override of the resident cost the governor budgets against. Since
    # plan 21 the cost comes from the SELECTED catalog entry (`models/catalog.py`,
    # design §4.1); this map is the board-side escape hatch — set
    # `IVMS777_MODEL_COST_MB='{"llm_vision": 4500}'` to correct a figure without
    # editing the catalog. Keys are the four residency units: `image_embed`,
    # `text_embed`, `llm`, `llm_vision`. Empty by default: the catalog is the
    # source of truth, and its defaults carry the measurements below.
    #
    # A cost MUST be accurate in BOTH directions:
    #   - an UNDER-estimate makes the governor keep SigLIP resident and load gemma
    #     on top → OOM kills the child → captions fail with "connection refused";
    #   - an OVER-estimate does NOT just "evict more, which is safe". Once
    #     `cost + headroom` exceeds `ram_budget_mb` the model can never load AT
    #     ALL, on any amount of free RAM — the governor stops evicting and starts
    #     refusing. `gemma-vision` sat at 5000 against a 5000 budget and a 512
    #     headroom, so `5000 + 512 > 5000` raised InsufficientMemory on every
    #     single caption; the whole stage failed on an idle board with 5.6 GB
    #     free. `test_every_model_fits_its_profile_budget` now guards that.
    # The catalog's four default costs are MEASURED on the board — as the drop in
    # `psutil.virtual_memory().available`, which is exactly what the governor's
    # real-free guard reads, across loading each on an otherwise-idle Jetson. Each
    # figure is the CHILD's whole footprint (torch import and CUDA context
    # included), which is the right unit because evicting kills the child:
    #   llm (gemma text)   3606 MB (peak RAM delta 3374) → declared 3800
    #   llm_vision (+proj) 3936 MB (peak RAM delta 4047) → declared 4300
    #   image_embed        3.26 GB — loads with `device_map`, so no host copy
    #   text_embed         2.14 GB — nomic keeps `.to()` (device_map breaks its
    #     remote code) and PAYS the host copy; 1.28 GB if that ever becomes usable
    # `llama-server`'s RSS reads ~4967 MB for the vision mode, but ~1.3 GB of that
    # is the mmap'd GGUF already counted in page cache — RSS is the wrong unit. The
    # ~500 MB gap between the two llm modes is the Q8_0 projector, exactly as it
    # should be: the measurements corroborate each other. Vision MUST cost more than
    # text-only or the swap logic describes a model that does not exist.
    model_cost_mb: dict[str, int] = Field(default_factory=dict)
    # Path to the `llama-server` binary the models service spawns when it SUPERVISES
    # gemma (jetson: llm_managed=True). None → resolve `llama-server` from PATH. On
    # mac gemma runs as an EXTERNAL host server (make llama-mac), so this is unused.
    llm_bin: str | None = None
    # The port llama-server listens on. PER PROFILE, because mac must avoid the ports a
    # developer's containers take (8080 is published by Docker/OrbStack on this machine)
    # while jetson's is inside its own container network and free.
    llm_port: int | None = None
    # KV-cache context length for the supervised `llama-server` (`-c`). Smaller =
    # less resident RAM; jetson 4096 (room for the story pass's answer), mac 32768.
    # Per-profile default below (env: IVMS777_LLM_CTX).
    llm_ctx: int | None = None
    # The mmproj (vision projector) GGUF `llama-server` loads for captioning. Only
    # used where the service SUPERVISES gemma (jetson); mac reuses an external server.
    # Default is the **Q8_0** build (531 MB, `ggml-org/gemma-4-E2B-it-GGUF`) rather
    # than F16 (985 MB): the projector is GPU-resident like everything else (no CPU
    # offload, §3.1), and its CLIP tensor buffer is what OOM-aborted llama-server at
    # F16. Q8 costs negligible caption quality and is the single biggest GPU-RAM
    # saving on the 8 GB jetson. Override with IVMS777_MMPROJ_NAME.
    # None → use the projector the selected `caption` catalog entry names (§4.1).
    mmproj_name: str | None = None
    # GPU layers for the supervised `llama-server` (`-ngl`). None → omit the flag so
    # llama.cpp AUTO-FITS as many layers as free GPU RAM allows and offloads the rest
    # to CPU — the jetson safety net: gemma (~5 GB) can exceed the ~4.3 GB free, and
    # forcing `-ngl 99` makes llama.cpp ABORT at load ("failed to fit params …, abort")
    # instead of degrading, killing the child (design §3.1/§8.1). An int pins that many
    # GPU layers (mac: 99, Metal has ample RAM). Per-profile default below.
    llm_ngl: int | None = None

    @property
    def llm_health_url(self) -> str:
        return f"http://localhost:{self.llm_port}/health"

    @property
    def anemica_ready(self) -> bool:
        """Whether every anemica and R2 secret is set (an empty value counts as unset)."""
        values = (self.anemica_url, self.anemica_api_key, self.anemica_r2_endpoint,
                  self.anemica_r2_access_key_id, self.anemica_r2_secret_access_key)
        return all((value.get_secret_value() if isinstance(value, SecretStr) else value)
                   for value in values)

    @property
    def anemica_clip_store_ready(self) -> bool:
        """Whether every R2 value of the clip store is set (an empty value counts as
        unset)."""
        values = (self.anemica_r2_endpoint, self.anemica_r2_access_key_id,
                  self.anemica_r2_secret_access_key)
        return all((value.get_secret_value() if isinstance(value, SecretStr) else value)
                   for value in values)

    @model_validator(mode="after")
    def _apply_profile_defaults(self) -> "Settings":
        for key, value in PROFILE_DEFAULTS[self.profile].items():
            if getattr(self, key) is None:
                object.__setattr__(self, key, value)
        return self

    @property
    def video_service_path(self) -> Path:
        """The anemica address and caller token saved in Settings (§5.1): written by
        `app`, read only by the models service."""
        return self.data_dir / "video-service.json"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ivms777.db"

    @property
    def thumb_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def originals_dir(self) -> Path:
        return self.data_dir / "originals"

    @property
    def audio_dir(self) -> Path:
        """Generated feed audio (§11.1) — derived and content-addressed, like thumbs.
        Never a source folder: nothing here is ever read from the user's disk."""
        return self.data_dir / "audio"

    @property
    def share_secret_path(self) -> Path:
        """The share-link signing key when `share_secret` is unset (§11.4). Read by the
        app and the player; never in the database."""
        return self.data_dir / "player" / "share.key"

    @property
    def voices_dir(self) -> Path:
        """Saved-voice example WAVs and their conditioning blobs (§6, §11.1) — USER data,
        content-addressed. Never walked by the film's audio prune: only the voice
        deletion drain removes a file here."""
        return self.data_dir / "voices"

    @property
    def videos_dir(self) -> Path:
        """Generated videos and their posters (§6, §11.2) — library items the app made,
        content-addressed. Never a source folder."""
        return self.data_dir / "videos"

    def embed_model_key(self, conn=None) -> str:
        """The name to record against a vector this process produces — the catalog
        key the `image_embed` slot holds right now (§4.1), or `"fake"` when the
        fake embedder is wired in (its vectors come from no model at all).

        Pass `conn` for the user's STORED choice; without it this is the env
        override → profile default, all a connection-less caller can know.
        """
        if self.use_fake_embedder:
            return "fake"
        from models import slots

        return slots.resolve_key(conn, self, "image_embed")

    def build_embedder(self, conn=None):
        """Return (embedder, model_name).

        Defaults to `RemoteEmbedder`, an HTTP shim over the `models` service
        (design §5.1) — the real SigLIP now lives there, never in this
        process. Tests and the fast path set `use_fake_embedder` to get the
        in-process `FakeEmbedder` instead. Imports are local so importing
        `config` never pulls in `httpx`/torch until a caller actually builds
        an embedder; this module itself never imports torch.

        `model_name` is the catalog key the `image_embed` slot holds RIGHT NOW
        (§4.1) — it is what the embed stage stamps on `photos.embedding_model`.
        Pass `conn` to see the user's STORED choice; without it the answer is
        the env override → profile default, which is all a connection-less
        caller can know. Reading `embed_model_name` directly is NOT the answer:
        it is only the env override that feeds the resolver, so the photo page
        claimed `siglip2-so400m-patch14-384` for every photo no matter which
        model was selected.
        """
        key = self.embed_model_key(conn)
        if self.use_fake_embedder:
            from embedding.fakes import FakeEmbedder

            return FakeEmbedder(), key
        from inference.remote_embedder import RemoteEmbedder

        return RemoteEmbedder(self.build_models_client(), key), key

    def face_threshold(self) -> float:
        """The match threshold the `faces` stage clusters with: the env override, else
        the face model of this profile declares it (§4.1). 0.0 when the profile offers
        no face model, so no `faces` stage runs to read it."""
        if self.face_match_threshold is not None:
            return self.face_match_threshold
        from models.catalog import face_model_for

        entry = face_model_for(self.profile)
        if entry is None or entry.match_threshold is None:
            return 0.0
        return entry.match_threshold

    def caption_embed_model_key(self, conn=None) -> str:
        """The name to embed caption text under — the catalog key the `text_embed`
        slot holds right now (§4.1).

        Dedicated text embedder for caption meaning (§9), loaded in-process in the
        `models` service (design §4/§5.1): NOT the planner (a chat model can't embed)
        and NOT SigLIP (no text↔text separation). The name is not cosmetic — its
        family picks the task prefix (`embedding/caption_text.py`), so naming a model
        the service is not running prefixes every caption for the wrong encoder.

        Pass `conn` for the user's STORED choice; without it this is the env override
        → profile default, all a connection-less caller can know. Reading
        `text_embed_model` directly is NOT the answer, exactly as with
        `embed_model_key`.
        """
        from models import slots

        return slots.resolve_key(conn, self, "text_embed")

    def build_inference_client(self):
        """Return (client, caption_model).

        Defaults to `RemoteInferenceClient`, an HTTP shim over the `models`
        service (design §5.1) — the real inference client (llama-server on
        mac/jetson, vLLM on cloud) now lives there, never in this process. Tests
        set `use_fake_inference` to get the in-process
        `FakeInferenceClient` instead. Imports are local so importing `config`
        never pulls in `httpx`/torch until a caller actually builds a client;
        this module itself never imports `OpenAICompatClient`.

        The second element is the ENV OVERRIDE / profile default only, and every
        caller discards it. It is NOT the model any request runs on and must never be
        stored or shown as one (§4.1): captioning is named by the `models` service
        (it owns the `caption` slot), and a text call is named by
        `slots.resolve_key(conn, settings, "planner")`.
        """
        if self.use_fake_inference:
            from inference.fakes import FakeInferenceClient

            return FakeInferenceClient([]), self.caption_model or "fake"
        from inference.remote_inference_client import RemoteInferenceClient

        return RemoteInferenceClient(self.build_models_client()), self.caption_model

    def build_models_client(self):
        """Return a `ModelsClient` for the `models` service (design §5.1).

        Import is local so importing `config` never pulls in `httpx`'s HTTP
        machinery until a caller actually needs the client.
        """
        from inference.models_client import ModelsClient

        return ModelsClient(self.models_base_url or "")


@lru_cache
def get_settings() -> Settings:
    return Settings()
