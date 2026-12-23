from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class VideoMetadata:
    seconds: float = 0.0
    width: int = 0
    height: int = 0
    shot_at: str | None = None
    camera: str | None = None
    rotation: int = 0
    raw: dict[str, str] = field(default_factory=dict)

    def sample_timestamps(self) -> tuple[float, ...]:
        return ()


def probe_video(source: Path) -> VideoMetadata:
    return VideoMetadata()
