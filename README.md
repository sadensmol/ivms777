# ivms777

Local photo library organizer. Classifies, searches, and groups a photo folder
using local models — nothing is sent to a third-party API.

See `docs/design.md` for the design and `docs/plans/` for implementation plans.

## Run on a Mac

```bash
brew install cmake   # one time — needed to build llama.cpp
make up              # host llama-server (Metal), then models + worker + app NATIVELY → http://localhost:8000
make help            # all targets
```

`make up` does it all in one command: it makes sure a **host-native
`llama-server` (Metal) is running** with one gemma4-E2B GGUF that serves **both
text (planner/chat) and vision (caption)** — Docker Desktop on macOS has no GPU
passthrough, so the LLM runs natively for Metal — then runs the `models` service,
`worker`, and `app` as plain **host processes — no containers on mac**.
`app`/`worker` are thin HTTP clients with no torch; SigLIP and the caption-text
embedder live only in the `models` service — on the **Apple GPU via torch's `mps`
backend** (`embed_device=mps`), never the CPU — and captioning is an OpenAI call
to `llama-server` (design §3.1, §5.1). There is **no containerised mac path**: a
container gets no Metal and would fall back to the CPU, which the design forbids.
Ctrl-C stops the three app processes; the host
`llama-server` keeps running (`make llama-stop` to stop it). Data lives under
`$HOME/.ivms777`.

The **first** `make up` builds `llama.cpp` with Metal and downloads the gemma
GGUF (~2 GB) once, and installs the `models` extra (torch/transformers) — later
runs are fast. It also downloads every model the `models` service needs. Among them
are VoxCPM2 for voice copy (~4.7 GB), Whisper large-v3 turbo for the words of a take
(~1.5 GB) and ECAPA-TDNN for speaker similarity (~85 MB). A failed download stops
`make up`. There is **no Ollama** any more.

### Build llama.cpp for Mac (Metal)

`make up` (via `make llama-mac`) builds and starts `llama-server` for you into
`$HOME/.llama/llama.cpp` — a persistent cache **outside** the library dir, so it
is built once and `make clean` never removes it (`make llama-rebuild` forces a
from-scratch rebuild + GGUF re-download). To do it by hand instead:

```bash
brew install cmake
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server -j
# download gemma-4-E2B-it-Q4_K_M.gguf + mmproj-F16.gguf (unsloth/gemma-4-E2B-it-GGUF)
llama.cpp/build/bin/llama-server -m gemma-4-E2B-it-Q4_K_M.gguf --mmproj mmproj-F16.gguf \
  -ngl 99 --flash-attn on --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  -c 4096 --host 0.0.0.0 --port 8080
```

`make up` expects `llama-server` on `:8080`. `--chat-template-kwargs
'{"enable_thinking":false}'` and `--jinja` are **required** for gemma4 to caption
instead of dumping chain-of-thought (design §4).

Open http://localhost:8000/upload, pick one or more folders of photos, and wait.
The browser hashes each file locally, uploads only what the server does not
already have, and skips videos. Nothing on your disk is touched — the originals
are copied into the app's own storage on the `/data` volume.

## Browse, search, and organize

Once photos are indexed, `/library` is a searchable grid. Every photo is embedded
with SigLIP and tagged across ten dimensions (subject, setting, vibe, light,
palette, and more) by a `taxonomy` job stage that runs after embedding; `palette`
and `quality` also get cheap pixel-statistic tags. The left sidebar filters by
those model tags and by exact EXIF facets, both with live counts.

Search blends three signals: SigLIP semantic similarity, FTS5 keyword match over
captions and tag text, and reciprocal-rank fusion of the two — so "dogs in snow"
finds the look while a proper noun finds the word. `/photo` shows every tag with
its score and source; `‹`/`›` and the arrow keys page through the library.
`/organize` groups the library by date (day/month/year), **Memories**, camera, or
place.

`/map` shows every photo with GPS as clusters on a world map; click a cluster to see
its photos beside the map, and a photo's close returns to the same map view. The map
is bundled with the app (`web/static/map/`, a world overview with countries and large
cities, no street detail) and loads nothing from the internet, on mac, jetson and
cloud alike. The page says how many photos have no location.

**Captions** add a sentence, an AI-written title/description, and model-chosen tags
per photo — filling the `/photo` AI panel and feeding search. The same gemma4-E2B
`llama-server` that answers chat also captions (vision on the GPU); the `caption`
stage runs after tagging. Override the model with `IVMS777_CAPTION_MODEL`.

**Search** is planner-backed: a free-text query is turned into date/facet/tag
filters (shown as removable chips) before ranking. **Chat** (`/chat`) answers
questions grounded in your photos, with persisted history and a New-session
button. **Memories** (`/organize?by=memories`) is built on demand — hit *Rebuild
memories* and a background agent groups the library into named, described albums
("Family night in Ontario"); it needs captions (the caption stage) and the planner
model present first, and re-opening the tab is instant. Agentic RAG + reranking for
chat retrieval is the next planned phase — see `docs/plans/10-chat-agentic-rerank.md`.

## Play a memory — and save it as a video

A memory is not only an album: it plays as a **film**, cutting the photos to a
written narration over a composed score on a WebGL canvas (design §11.1).

1. Open `/organize?by=memories` and hit **▶ Play** on a memory card — or go
   straight to `/feed/<memory-key>`.
2. The first play needs a **Prepare**. Three models run in turn: the planner
   (`gemma4-E2B`) writes the story, a voice speaks it, and MusicGen
   composes a score that is written to end with the film (`musicgen-medium` on a
   Mac, `musicgen-small` on the Jetson). The voice is `kokoro-82m` for English and
   `silero-v4-ru` for Russian. On a Mac or the cloud it may also be a saved voice
   (see below), spoken by VoxCPM2. A named stage, a percentage, and a
   **Cancel** show the whole way. The language buttons at the top prepare and
   cache each language separately, so switching does not discard the other.
3. Press **▶ Play**. The film opens paused behind its title card because
   browsers refuse to start audio without a click — that is not a loading state.
4. **↻ Regenerate** writes and scores it again; the story pass is sampled, so a
   second run genuinely differs. One film is prepared at a time per process — ask
   for another and the first is stopped, then yours starts.

### Saved voices

On a Mac or the cloud, a film can speak in the voice of a person you know.

- Open **Voices**, make a voice, and record or upload takes of 5–30 s each.
- After a take is saved, the app hears its words with Whisper.
- A film speaks from the newest take of its language whose words were heard.

### Download it as a video file

**↓ Download** records the film to a video file. It records *this* canvas and
*this* audio bus — the same renderer and mix you just watched — so the file
cannot drift from the player (design §11.2). ↓ Download renders nothing on the
server: it is the browser recording what it plays. For a video made on the server, use
**Make video** (below).

- It records in **real time**: a 50-second film takes 50 seconds to write. The
  button shows a percentage and is its own Stop. Leave the tab visible while it
  runs.
- Nothing is recorded until the film can play without stopping: it waits for both
  audio tracks and every photograph to decode, says *Preparing…* while it does,
  and treats a click during that wait as "never mind". Both waits are bounded at
  20 s.
- The container follows the browser — **MP4** (H.264 + AAC) on Chrome ≥ 130 and
  Safari, **WebM** (VP9 + Opus) otherwise. A browser with no `MediaRecorder` is
  told so on the button instead of being handed a broken file.
- A cancelled recording produces no file.

### Make video — a real video, made on the server

A ready film also offers **Make video** (design §11.2), on every profile. It needs no
browser: you can close the page while it runs.

- **anemica**, our own photo-to-video service at `https://anemica.sadensmol.com`,
  animates every photograph of the film with Wan 2.2 on a Vast.ai GPU rented for that
  one job, steered by the story line, the photo's description and its tags. This is the one feature whose photographs leave the
  box: anemica keeps them and the clips in its R2 bucket for 7 days.
- ffmpeg joins the clips at the film's times and transitions, with the narration and
  the music under it, into one 1280×720 MP4.
- The video is saved to **Library → Generated videos** automatically. Open it to play
  it or download the MP4. It is marked **Generated** and is kept out of search, chat,
  Organize and the stage-2 plan.
- It is one job at a time with the films: it shows a stage (renting a GPU, animating
  the shots, …), a percentage and Cancel. Cancel, a failure and an app restart cancel
  the rented GPU's job. Making it again replaces the old video once the new one is
  finished.
- To turn it on, the administrator opens **Video service** in the nav (`/admin/video`;
  with login off, the one user) and pastes the anemica caller token. The models service
  checks it with anemica, keeps it in a file only it can read
  (`<data dir>/secrets/anemica-token`; in compose the `ivms777-secrets` volume), and
  Make video is offered at once, with no restart. The page never shows the token back.
  The same token also reads the clips through anemica's job API: no R2 endpoint or R2
  token is needed. Without a token the film page says no video service is set up.
  The `IVMS777_ANEMICA_*` environment settings of earlier versions are no longer read:
  enter the token on the page once.
- The token cannot change while a video job runs or waits: the page says so. Remove
  turns Make video off.

### Video from a story

**Library → Generated videos → Video from a story** (design §11.2) makes a video from a
story you type and photos you upload with it, so it works on an empty library.

- Write one line for each photo, or one line for all of them, add 1 to 40 photos in
  story order, and set the seconds per photo (1 to 30, default 5). Line n animates photo
  n; each line goes to anemica as you typed it.
- The video is the clips back to back with a silent sound track. It shows a stage, a
  percentage and Cancel, like Make video, and lands in **Generated videos** to play and
  download. It costs a non-administrator one free token.
- The photos are not added to the library.

## Share a link on the internet

A share link (Organize → **Share…**, design §3.2) opens on this device's own address,
so it works only on your network. The **player** (design §11.4) is a small, separate app
that serves the same shared pages to the internet through a Cloudflare tunnel, while
the app, the worker and the models may be stopped. When the player runs, **Share…** and
**Shared links** give a link that starts with the player's public address. A link can
also ask for a login and a password, which you set in **Share…**.

- **Mac (testing):** `brew install cloudflared`, then `make player`. It starts the player
  and a Cloudflare *quick tunnel* in the background and prints the public address. The
  links work while it runs; `make player-stop` stops both, and the links stop working.
- **Jetson (always live):** `make run-jetson` selects `compose.jetson.yaml` and starts
  the `player` and `cloudflared` services with the stack; they restart unless you stop them.
- **Cloud GPU (always live):** use `docker compose -f compose.yaml -f compose.cloud.yaml up --build -d`
  with `VLLM_MODEL` set, as in [Run on a cloud GPU box](#run-on-a-cloud-gpu-box).
  This starts the player and tunnel too. Do not use `make run-jetson` on a cloud host.
- A quick tunnel gets a **new address every time it restarts**, and links sent before
  stop working. For links that last, use a named tunnel: set `CLOUDFLARED_TUNNEL_TOKEN`
  and `IVMS777_PLAYER_PUBLIC_URL` (its stable public address). `make player` and
  `make run-jetson` select the named-tunnel command automatically when the token is set.
  Direct cloud Compose also needs `CLOUDFLARED_COMMAND`; a token alone keeps the default
  quick tunnel. In the Cloudflare dashboard, point the tunnel's
  public hostname (ingress) at the player: `http://player:8001` on Jetson / cloud,
  `http://127.0.0.1:8001` on a Mac.

Named tunnel on a **Jetson** (replace the placeholders):

```bash
export CLOUDFLARED_TUNNEL_TOKEN='<named-tunnel-token>'
export IVMS777_PLAYER_PUBLIC_URL='https://<player-hostname>'
make run-jetson
```

Named tunnel on a **cloud GPU host** (replace the placeholders):

```bash
export VLLM_MODEL='<vision-model-id>'
export CLOUDFLARED_TUNNEL_TOKEN='<named-tunnel-token>'
export IVMS777_PLAYER_PUBLIC_URL='https://<player-hostname>'
export CLOUDFLARED_COMMAND='tunnel --no-autoupdate --metrics 0.0.0.0:20250 run'
docker compose -f compose.yaml -f compose.cloud.yaml up --build -d
```

## Log in: Cloudflare setup

Every login needs the password and a 6-digit code that the app emails to the account
(design §3.2). The app sends the code through Cloudflare Email Service. Without these
settings nobody can log in or create an account: the login pages say "Account email is
not set up", and the app logs the names of the missing settings at start. Sessions that
are already open keep working.

1. **Domain on Cloudflare DNS.** The sending domain (for example `photos.example.com`)
   must use Cloudflare DNS.
2. **Onboard it to Email Service.** Cloudflare dashboard → Email Service → Email Sending →
   onboard the domain. Cloudflare adds the MX and SPF records on `cf-bounce.<domain>`, the
   DKIM record on `cf-bounce._domainkey.<domain>`, and a DMARC record when none exists.
   DNS can take up to 24 hours.
3. **Plan.** On the Workers Free plan Cloudflare sends only to addresses verified in the
   account (Email Routing → Destination addresses). To send codes to anyone, use Workers Paid.
4. **Sender address.** Choose an address on that domain, for example
   `login@photos.example.com`; it needs no mailbox.
5. **API token.** My Profile → API Tokens → Create token → custom, permission *Account →
   Email Sending → Edit*, limited to this account. Copy the account id from the dashboard.
6. **Turnstile (optional; only when the app is reached by a domain name).** Dashboard →
   Turnstile → add a widget for the app's hostname, mode *Managed*; copy the site key and
   the secret key. On a bare LAN address (`192.168.x.x:8000`) the check cannot pass, so
   leave these two settings unset there. With them set, `ivms777-sync watch --login`
   cannot log in either, because the check needs a browser: it stops and says so.
7. **Settings.** Export them in the shell that runs `make up` or `make run-jetson`;
   compose forwards them to the `app` service only. They are secrets: never commit them.

```bash
export IVMS777_CLOUDFLARE_ACCOUNT_ID='<account id>'
export IVMS777_CLOUDFLARE_EMAIL_TOKEN='<API token with Email Sending: Edit>'
export IVMS777_MAIL_FROM='ivms777 <login@photos.example.com>'
export IVMS777_TURNSTILE_SITE_KEY='<site key>'      # optional
export IVMS777_TURNSTILE_SECRET='<secret key>'      # optional
```

An account made before emails existed asks for an email after its password, once.
**A lost mailbox** locks its account, because every login and every password restore
needs a code. An operator on the box sets a new address (replace `<login>` and
`<new address>`; on a Mac run the same `python -c …` with `uv run` and the database
`~/.ivms777/ivms777.db`):

```bash
docker compose exec app python -c "import sqlite3, sys; c = sqlite3.connect('/data/ivms777.db'); c.execute('UPDATE accounts SET email = ? WHERE login = ?', sys.argv[1:]); c.commit()" '<new address>' '<login>'
```

## Upload new photos automatically

`ivms777-sync watch` runs on the computer that holds the photos. It uploads every
photo the app does not have yet, then keeps uploading new ones as they appear —
for example a phone folder that the phone vendor's app syncs to this computer.

```bash
uv sync
uv run ivms777-sync watch ~/Pictures ~/Phone --url http://<app>:8000 --login <account>
```

It only reads the folders and never changes them. It asks for the password and the
emailed login code when the app has accounts, checks for new photos every 2 seconds, and stops on Ctrl-C. After a
restart it sends only the photos that are still missing. Details:
[`docs/sync-cli.md`](docs/sync-cli.md).

## Run on a Jetson Orin Nano (8 GB)

Fully containerised — the NVIDIA container runtime hands the Orin iGPU to
containers, so the images build and the GPU is reached **on the Jetson** (you
cannot build the aarch64 images on a Mac). Requires **JetPack 7** (L4T r39,
CUDA 13.2). Inference is a containerised `llama-server` compiled for the Orin
**sm_87** GPU — one gemma4-E2B GGUF serving **text + vision** (design §3.1, plan
16); there is **no Ollama** and **no in-process caption VLM**. The `llama-server`
binary is **built once** and reused: the `inference` service runs the prebuilt
binary from the `llamacpp` volume (no recompile on later `make run-jetson`), and
`Dockerfile.llamacpp.jetson` is the reproducible from-scratch builder for a fresh
board. The `models` service builds from
`Dockerfile.models.jetson` (`python:3.12-slim` + `torch`/`torchvision` from the
CUDA-13.2 `cu132` index) so SigLIP and the caption-text embedder run on the GPU —
no jetson-containers, no `autotag`. `app`/`worker` build from the plain
`Dockerfile` (no GPU, no torch — thin HTTP clients of `models`, design §5.1).
`make run-jetson` sets MAXN_SUPER, then builds and starts all four containers
(`inference`, `models`, `worker`, `app`). Two steps: get the code onto the Jetson,
then start it there.

**1. Get the code onto the Jetson.** Either clone it:

```bash
ssh jetson
git clone <your-repo> ivms777 && cd ivms777
```

…or, to test uncommitted local changes, `rsync` your working tree from your Mac:

```bash
rsync -av --exclude .venv --exclude .git --exclude __pycache__ \
  ~/work/sadensmol/ivms777/ jetson:~/ivms777/
```

**2. Start it (on the Jetson).**

```bash
make run-jetson   # set MAXN, build + start the stack → http://<jetson>:8000
```

Then open `http://<jetson>:8000/upload`.

**Test mode.** `make run-jetson-test` starts the same stack on a separate, new empty test
library with no anemica token, both emptied at each test start: sign up as the first
account, give the anemica token on **Video service**, and try **Video from a story**. The
real library, the downloaded models and the real anemica token are kept and never mounted
in test mode; `make run-jetson` shows them again.

**Accounts (design §3.2).** Every page needs a login. Open `/signup` and **create your
account first, right after the first deploy with accounts**: the first account created
takes over the library already on the device. Anyone on the network can create an
account; each account sees only its own library, and the model choices are shared by
all accounts. The first account is the administrator: its **Accounts** page shows every
account's free tokens and adds more. Every other account gets `IVMS777_FREE_TOKENS`
(default 100) free tokens; a chat question, a film Prepare, a Make video or a Video
from a story costs one.
`IVMS777_REQUIRE_LOGIN=false` turns login off (one owner, as before).

**Redeploys are announced.** A later `make run-jetson` builds the images, tells every
open page that a new version is coming, waits 20 s (`UPDATE_NOTICE_S`), and only then
restarts the containers. Pages keep what was typed on them; an upload in progress
continues when the app is back; nobody is logged out.

`make run-jetson` sets **MAXN_SUPER** (`nvpmodel -m 2 && jetson_clocks` — needs
sudo; ~8× faster than the 25 W default), then builds and starts the containerised
`inference` (llama-server), `models`, `worker`, and `app`. The **first** build
compiles the CUDA `llama-server` image and is slow (tens of minutes), and the
`inference` container downloads the gemma GGUF (~2 GB) into a named volume on
first start — later runs are cached. 8 GB is shared between CPU and GPU, so both
the caption and planner roles default to the single **gemma4-E2B** GGUF (the
`config.py` jetson defaults). Override on the command line:

```bash
make run-jetson JETSON_CAPTION_MODEL=gemma4-E2B
```

> **MAXN does not survive reboot.** `nvpmodel -m 2` persists, but `jetson_clocks`
> does not — install a small boot service to re-apply it, or rerun `make
> run-jetson` after a reboot (design §3.1).

Watch progress:
`docker compose -f compose.yaml -f compose.jetson.yaml logs -f worker`.

## Run on a cloud GPU box

```bash
export VLLM_MODEL=google/gemma-4-26b-a4b-it
docker compose -f compose.yaml -f compose.cloud.yaml up --build -d
```

## Develop

Tests run natively for a fast loop. On mac `make up` also runs natively (no
containers, see above); jetson and cloud always run containerised.

```bash
uv sync                # app/worker/CLI stay torch-free
make test              # the test suite
make lint              # ruff, then the project-file checks
```

`make lint` is part of the loop: it runs `ruff check` and the checks of rules no test
reads, such as the one-model-process boundary, the shader/catalogue parity, the Russian
catalog, the app image packages and the player deployment (`docs/testing.md`).

`uv sync --extra models` additionally installs torch/transformers, needed only
to run the `models` service itself or its `slow`-marked tests
(`uv run pytest -m slow`).

### Hot reload (jetson/cloud)

Add `compose.dev.yaml` last. It bind-mounts the source and restarts `app` and
`models` (uvicorn `--reload`) and `worker` (`watchfiles`) on every edit.
Templates and CSS need no restart at all.

```bash
docker compose -f compose.yaml -f compose.jetson.yaml -f compose.dev.yaml up -d
```

On mac there is nothing to add: `make up` already runs `app` with `--reload` and
`worker` under `watchfiles`, natively.

## Compare caption models

Picks the default caption model for a profile by measuring both on your own
photos rather than trusting published benchmarks.

```bash
uv run python -m scripts.bakeoff \
  --models gemma4:26b-a4b gemma4:12b \
  --library /path/to/photos --count 50
```
