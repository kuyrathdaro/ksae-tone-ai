"""Model versions on Hugging Face: one model repo, one git tag per version."""

import json
import re
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

FILES = ("model.onnx", "config.json", "README.md")


def _check_version(version: str) -> None:
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
        raise ValueError(f"Version must look like v1.2.3, got {version!r}")


def _model_card(repo_id: str, version: str, config: dict) -> str:
    metrics = config["metrics"]
    accuracy = metrics["val_frame_accuracy"]
    if "vocab" in config:
        vocab = config["vocab"]
        summary = (
            f"Structured frame-wise chord detection ({len(vocab['roots'])} roots, "
            f"{len(vocab['qualities'])} qualities, {len(vocab['basses'])} basses) "
            "supporting both basic and rich chord modes."
        )
        outputs = (
            f"- Outputs `root_logits`, `quality_logits`, `bass_logits`: one frame every "
            f"{config['features']['hop_length']} samples"
        )
    else:
        summary = (
            "Frame-wise chord detection: major and minor triads plus no-chord "
            f"({len(config['labels'])} classes)."
        )
        outputs = (
            f"- Output `logits`: shape (batch, frames, {len(config['labels'])}), one frame every "
            f"{config['features']['hop_length']} samples"
        )
    return f"""---
library_name: onnx
tags:
- audio
- chord-recognition
---

# {repo_id.split("/")[-1]} {version}

{summary}

- Validation frame accuracy: {accuracy:.4f}
- Input `audio`: float32 mono samples at {config["features"]["sample_rate"]} Hz,
  shape (batch, samples)
{outputs}

Vocabulary and audio settings are in `config.json`.
"""


def push(model_dir: str | Path, repo_id: str, version: str, private: bool = True) -> str:
    """Upload an exported model and tag it. A published version is never overwritten.

    ``private`` only applies when the repo is created. Needs HF_TOKEN with write access.
    """
    _check_version(version)
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if not (model_dir / "model.onnx").is_file():
        raise FileNotFoundError(model_dir / "model.onnx")

    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    if version in {tag.name for tag in api.list_repo_refs(repo_id).tags}:
        raise ValueError(f"{repo_id} already has {version}; choose a new version")
    (model_dir / "README.md").write_text(_model_card(repo_id, version, config), encoding="utf-8")
    commit = api.upload_folder(
        repo_id=repo_id,
        folder_path=model_dir,
        allow_patterns=list(FILES),
        commit_message=f"Release {version}",
    )
    api.create_tag(repo_id, tag=version, revision=commit.oid)
    return f"https://huggingface.co/{repo_id}/tree/{version}"


def pull(repo_id: str, version: str, out_dir: str | Path) -> Path:
    """Download one tagged version."""
    _check_version(version)
    return Path(
        snapshot_download(
            repo_id, revision=version, local_dir=out_dir, allow_patterns=list(FILES)
        )
    )
