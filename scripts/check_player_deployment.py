"""The share-link player's deployment rules (AGENTS.md, design §11.4).

In every compose file the player publishes no host port and depends on no other service;
in `compose.yaml` the player and cloudflared always run (`restart: unless-stopped`).
"""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from scripts.lint_report import parse_root, report

_BASE = "compose.yaml"
_ALWAYS_ON = "unless-stopped"


def _services(path: Path) -> Mapping[str, object]:
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    services = document.get("services") if isinstance(document, dict) else None
    return services if isinstance(services, dict) else {}


def _player_violations(rel: str, services: Mapping[str, object]) -> list[str]:
    player = services.get("player")
    if not isinstance(player, dict):
        return []
    violations = []
    if player.get("ports"):
        violations.append(f"{rel}: service player publishes ports; only cloudflared reaches it")
    if player.get("depends_on"):
        violations.append(f"{rel}: service player has depends_on; it needs no other service")
    return violations


def _always_on_violations(services: Mapping[str, object]) -> list[str]:
    violations = []
    for name in ("player", "cloudflared"):
        service = services.get(name)
        if not isinstance(service, dict):
            violations.append(f"{_BASE}: has no {name} service")
        elif service.get("restart") != _ALWAYS_ON:
            violations.append(f"{_BASE}: service {name} needs restart: {_ALWAYS_ON}")
    return violations


def _violations(root: Path) -> list[str]:
    if not (root / _BASE).is_file():
        return [f"{_BASE}: missing"]
    violations: list[str] = []
    for path in sorted(root.glob("compose*.yaml")):
        try:
            services = _services(path)
        except yaml.YAMLError as err:
            violations.append(f"{path.name}: cannot parse: {err}")
            continue
        violations += _player_violations(path.name, services)
        if path.name == _BASE:
            violations += _always_on_violations(services)
    return violations


def main(argv: Sequence[str]) -> int:
    return report(_violations(parse_root("check_player_deployment", argv)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
