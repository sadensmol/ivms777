"""TECH-84 AC2: the player serves a share link in a process of its own, with no main app,
no worker and no models service, and it imports no model library."""

import json
import subprocess
import sys
from pathlib import Path

from tests.share_qa.support import CLOSED_METRICS, EN_TIMELINE, PLAYER_BASE, PUBLIC_URL, open_link

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = ("torch", "transformers", "bitsandbytes", "onnx", "onnx2torch", "modelsvc",
             "web.app", "embedding.siglip")

# Runs in a fresh interpreter: only what the player itself imports is in `sys.modules`.
PLAYER_ALONE = """
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
from config import Settings
from player.app import create_player

data_dir, token, base, public_url, metrics, forbidden = sys.argv[1:7]
settings = Settings(data_dir=Path(data_dir), use_fake_embedder=True, use_fake_inference=True,
                    models_base_url="http://models.invalid:9000", require_login=False,
                    player_public_url=public_url, tunnel_metrics_url=metrics)
with TestClient(create_player(settings), base_url=base) as client:
    page = client.get(f"/s/{token}")
    timeline = client.get(f"/s/{token}/timeline.json?lang=en")
loaded = sorted(name for name in sys.modules
                for banned in json.loads(forbidden)
                if name == banned or name.startswith(banned + "."))
print(json.dumps({
    "page": page.status_code,
    "timeline_status": timeline.status_code,
    "timeline": timeline.json() if timeline.status_code == 200 else None,
    "loaded": loaded,
}))
"""


def test_the_player_plays_a_shared_film_alone_and_loads_no_model_library(
    settings, conn, library,
):
    _, token = open_link(conn, settings, library.film)

    done = subprocess.run(
        [sys.executable, "-c", PLAYER_ALONE, str(settings.data_dir), token, PLAYER_BASE,
         PUBLIC_URL, CLOSED_METRICS, json.dumps(FORBIDDEN)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, check=False)

    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["page"] == 200
    assert out["timeline_status"] == 200
    assert out["timeline"] == EN_TIMELINE
    assert out["loaded"] == []
