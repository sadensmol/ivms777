"""TECH-186 AC7: no local video model is left to fetch (`scripts/fetch_models.py`, design
§4.1, §8.1): Make video runs on anemica (§11.2)."""

from config import Settings
from scripts.fetch_models import wanted

PROFILES = ("mac", "jetson", "cloud")


def test_the_model_download_fetches_no_video_weights_on_any_profile(tmp_path):
    listed = {profile: wanted(Settings(data_dir=tmp_path, profile=profile))
              for profile in PROFILES}

    video = {profile: [(unit, target) for unit, target in pairs
                       if unit == "video" or "ltx" in target.lower()]
             for profile, pairs in listed.items()}
    assert video == {profile: [] for profile in PROFILES}
