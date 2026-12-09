"""TECH-84 AC10: how the player and cloudflared run — `make player` / `make player-stop`
on mac, always-on compose services elsewhere, and no host port for the player."""

import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILES = sorted(REPO_ROOT.glob("compose*.yaml"))


def _services(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("services") or {}


def _dry_run(target: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["make", "-n", target], cwd=REPO_ROOT, capture_output=True,
                          text=True, timeout=60, check=False)


def test_compose_runs_the_player_always_with_no_host_port_and_no_models_dependency():
    player = _services(REPO_ROOT / "compose.yaml").get("player")

    assert player is not None, "compose.yaml has no player service"
    assert player.get("restart") == "unless-stopped"
    assert "models" not in (player.get("depends_on") or {})
    for path in COMPOSE_FILES:
        overlay = _services(path).get("player") or {}
        assert not overlay.get("ports"), f"{path.name} publishes a player port"


def test_compose_runs_a_pinned_cloudflared_always():
    cloudflared = _services(REPO_ROOT / "compose.yaml").get("cloudflared")

    assert cloudflared is not None, "compose.yaml has no cloudflared service"
    assert cloudflared.get("restart") == "unless-stopped"
    image = str(cloudflared.get("image", ""))
    assert image.startswith("cloudflare/cloudflared:")
    assert not image.endswith(":latest")


def test_make_player_starts_the_player_and_cloudflared_and_player_stop_stops_them():
    start = _dry_run("player")
    stop = _dry_run("player-stop")

    assert start.returncode == 0, start.stderr
    assert "player.app" in start.stdout
    assert "cloudflared" in start.stdout
    assert stop.returncode == 0, stop.stderr
    assert "cloudflared" in stop.stdout


def test_compose_forwards_the_players_public_address_to_the_app():
    environment = _services(REPO_ROOT / "compose.yaml")["app"].get("environment") or {}
    if isinstance(environment, list):
        environment = dict(item.split("=", 1) for item in environment)

    assert "${IVMS777_PLAYER_PUBLIC_URL" in str(environment.get("IVMS777_PLAYER_PUBLIC_URL"))
