"""The built wheel ships what the models service imports at start (design §14): a wheel
that omits one of these files cannot start the service in the image."""

import subprocess
from pathlib import Path
from zipfile import ZipFile

REPO = Path(__file__).resolve().parent.parent
MODELS_SERVICE_FILES = {
    "animation/__init__.py",
    "animation/ltx_video.py",
    "audio/whisper_asr.py",
    "embedding/face_model.py",
    "modelsvc/app.py",
    "modelsvc/backends/base.py",
    "modelsvc/governor.py",
    "modelsvc/voice_bakes.py",
}


def test_the_built_wheel_ships_animation_and_the_models_entrypoint_dependencies(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path / "wheel")],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list((tmp_path / "wheel").glob("*.whl"))
    assert len(wheels) == 1
    with ZipFile(wheels[0]) as wheel:
        missing = MODELS_SERVICE_FILES - set(wheel.namelist())
    assert missing == set(), f"wheel omits models-service files: {sorted(missing)}"
