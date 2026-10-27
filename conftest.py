import pytest

import litlm_health


@pytest.fixture(autouse=True)
def _isolated_health_log(tmp_path, monkeypatch):
    """Keep test attempts out of the user's route health log and AA cache (even under clear=True envs)."""
    monkeypatch.setattr(litlm_health, "log_path", lambda: tmp_path / "health.jsonl")
    monkeypatch.setattr(litlm_health, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(litlm_health, "_CONFIG_ENV", tmp_path / "litlm.env")
