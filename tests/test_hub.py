import json
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from huggingface_hub import HfApi

from ksae_tone import hub


@pytest.fixture
def api(monkeypatch):
    api = create_autospec(HfApi, instance=True)
    api.list_repo_refs.return_value = SimpleNamespace(tags=[SimpleNamespace(name="v0.1.0")])
    api.upload_folder.return_value = SimpleNamespace(oid="abc")
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    return api


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"")
    (tmp_path / "config.json").write_text(json.dumps(
        {
            "vocab": {"roots": ["N", "C"], "qualities": ["N", "maj"], "basses": ["N", "C"]},
            "features": {"sample_rate": 22050, "hop_length": 2048},
            "metrics": {"val_frame_accuracy": 0.5},
        }
    ))
    return tmp_path


def test_push_uploads_then_tags(api, model_dir):
    hub.push(model_dir, "me/chords", "v0.2.0")
    api.create_repo.assert_called_once_with("me/chords", private=True, exist_ok=True)
    api.create_tag.assert_called_once_with("me/chords", tag="v0.2.0", revision="abc")
    assert "0.5000" in (model_dir / "README.md").read_text()


def test_push_refuses_an_existing_version(api, model_dir):
    with pytest.raises(ValueError, match="already has"):
        hub.push(model_dir, "me/chords", "v0.1.0")
    api.upload_folder.assert_not_called()


def test_version_format(api, model_dir):
    with pytest.raises(ValueError, match="v1.2.3"):
        hub.push(model_dir, "me/chords", "latest")
