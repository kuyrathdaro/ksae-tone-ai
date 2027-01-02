"""Tests for the FastAPI chord API, Android OTA manifest, rate limits, wishes, RBAC, and Web UI."""

import io
from dataclasses import asdict

import numpy as np
import pytest
import soundfile
import torch
from fastapi.testclient import TestClient

from api.app import create_app
from ksae_tone.chords import BASSES, QUALITIES, ROOTS
from ksae_tone.export import export_onnx
from ksae_tone.features import FeatureConfig
from ksae_tone.model import ChordNet


@pytest.fixture(scope="module")
def exported_model_dir(tmp_path_factory):
    """Export an untrained tiny ChordNet quickly so API tests run in a couple of seconds."""
    root = tmp_path_factory.mktemp("api_model")
    config = FeatureConfig()
    model = ChordNet(config.n_bins, channels=8, hidden=16, dropout=0.0)
    # Bias heads deterministically so output is always G/B (basic: G, rich: G/B).
    with torch.no_grad():
        for head in (model.root_head, model.quality_head, model.bass_head):
            head.weight.zero_()
            head.bias.zero_()
        model.root_head.bias[ROOTS.index("G")] = 5.0
        model.quality_head.bias[QUALITIES.index("maj")] = 5.0
        model.bass_head.bias[BASSES.index("B")] = 5.0
    checkpoint = root / "best.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model": model.config,
            "features": asdict(config),
            "vocab": {
                "roots": list(ROOTS),
                "qualities": list(QUALITIES),
                "basses": list(BASSES),
            },
            "metrics": {"val_frame_accuracy": 1.0, "epoch": 1},
        },
        checkpoint,
    )
    out_dir = root / "v0.1.0"
    export_onnx(checkpoint, out_dir)
    return out_dir


def _wav_bytes(seconds: float = 1.5, sample_rate: int = 22050) -> bytes:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    soundfile.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def test_api_without_model_returns_503_and_serves_web(tmp_path):
    app = create_app(model_dir=None, db_path=tmp_path / "test.db")
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Ksae Tone" in page.text

        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is False
        assert health["needs_setup"] is True

        assert client.get("/config").status_code == 503
        res = client.post("/analyze", files={"file": ("song.wav", _wav_bytes(), "audio/wav")})
        assert res.status_code == 503


def test_api_analyze_returns_chord_ai_format_and_transpose(exported_model_dir, tmp_path):
    app = create_app(model_dir=exported_model_dir, max_upload_mb=1, db_path=tmp_path / "test.db")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        cfg = client.get("/config")
        assert cfg.status_code == 200
        assert cfg.json()["vocab"]["roots"] == list(ROOTS)

        res = client.post("/analyze", files={"file": ("song.wav", _wav_bytes(), "audio/wav")})
        assert res.status_code == 200
        body = res.json()
        assert body["schema_version"] == "1.0"
        assert body["engine"]["name"] == "ksae-tone"
        assert body["duration"] == pytest.approx(1.5, abs=0.01)
        assert body["audio"]["music_start"] == 0.0
        assert body["audio"]["key"]["tonic"] == "G"
        assert len(body["waveform"]) > 10
        assert body["unique_chords"] == {"basic": ["G"], "rich": ["G/B"]}
        assert body["analysis_id"] == 1
        assert body["chords"][0]["basic"] == "G"
        assert body["chords"][0]["rich"] == "G/B"
        assert body["chords"][0]["root"] == "G"
        assert body["chords"][0]["quality"] == "maj"
        assert body["chords"][0]["bass"] == "B"
        assert body["chords"][0]["confidence"] > 0.8

        # Transpose / Capo shifts both basic and rich slash chords.
        shifted = client.post(
            "/analyze?transpose=-2",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
        )
        assert shifted.status_code == 200
        seg = shifted.json()["chords"][0]
        assert (seg["basic"], seg["rich"], seg["root"], seg["bass"]) == ("F", "F/A", "F", "A")


def test_api_rejects_empty_and_oversized_uploads(exported_model_dir, tmp_path):
    app = create_app(model_dir=exported_model_dir, max_upload_mb=1, db_path=tmp_path / "test.db")
    with TestClient(app) as client:
        empty = client.post("/analyze", files={"file": ("empty.wav", b"", "audio/wav")})
        assert empty.status_code == 400

        too_big = client.post(
            "/analyze", files={"file": ("huge.wav", b"0" * (1024 * 1024 + 1), "audio/wav")}
        )
        assert too_big.status_code == 413


def test_daily_limits_wishes_rbac_and_ota_manifest(exported_model_dir, tmp_path):
    app = create_app(model_dir=exported_model_dir, db_path=tmp_path / "rbac.db")
    with TestClient(app) as client:
        # 1. Setup first admin account; second setup attempt must be forbidden.
        setup = client.post(
            "/api/auth/setup", json={"username": "admin", "password": "secret-password"}
        )
        assert setup.status_code == 201
        admin_token = setup.json()["token"]
        admin_hdr = {"Authorization": f"Bearer {admin_token}"}
        assert (
            client.post(
                "/api/auth/setup", json={"username": "other", "password": "secret-password"}
            ).status_code
            == 403
        )

        # 2. Admin sets strict daily limits (1 analyze/day, 1 wish/day) and registers OTA model.
        put_set = client.put(
            "/api/admin/settings",
            headers=admin_hdr,
            json={"daily_analyze_limit": 1, "daily_wish_limit": 1, "default_engine": "on_device"},
        )
        assert put_set.status_code == 200
        reg = client.post(
            "/api/admin/models",
            headers=admin_hdr,
            json={
                "version": "v0.2.0",
                "name": "Ksae Tone Khmer v0.2.0",
                "model_dir": str(exported_model_dir),
                "model_url": "https://huggingface.co/kuyrathdaro/ksae-tone/resolve/v0.2.0/model.onnx",
                "config_url": "https://huggingface.co/kuyrathdaro/ksae-tone/resolve/v0.2.0/config.json",
                "sha256": "deadbeef",
                "activate": True,
            },
        )
        assert reg.status_code == 201
        ota = client.get("/latest.json").json()
        assert ota["version"] == "v0.2.0"
        assert ota["default_engine"] == "on_device"
        assert ota["sha256"] == "deadbeef"

        # 3. Admin creates a Moderator account.
        mod_create = client.post(
            "/api/admin/users",
            headers=admin_hdr,
            json={"username": "khmod", "password": "mod-password", "role": "moderator"},
        )
        assert mod_create.status_code == 201

        # 4. Guest user hits daily analyze limit (1 allowed, 2nd returns 429).
        client.cookies.clear()
        guest_hdr = {"X-Client-Id": "android-guest-1"}
        r1 = client.post(
            "/analyze", headers=guest_hdr, files={"file": ("kh.wav", _wav_bytes(), "audio/wav")}
        )
        assert r1.status_code == 200
        analysis_id = r1.json()["analysis_id"]
        r2 = client.post(
            "/analyze", headers=guest_hdr, files={"file": ("kh.wav", _wav_bytes(), "audio/wav")}
        )
        assert r2.status_code == 429

        # 5. Guest user submits a Khmer song wish (1 allowed, 2nd returns 429).
        w1 = client.post(
            "/api/wishes",
            headers=guest_hdr,
            json={"song_title": "ស្នេហ៍គ្រាដំបូង", "artist": "Khmer Artist", "language": "km"},
        )
        assert w1.status_code == 201
        wish_id = w1.json()["wish"]["id"]
        w2 = client.post(
            "/api/wishes",
            headers=guest_hdr,
            json={"song_title": "Another Song", "language": "en"},
        )
        assert w2.status_code == 429

        # 6. Moderator signs in: can approve wish & verify/export .lab, cannot touch Admin routes.
        mod_login = client.post(
            "/api/auth/login", json={"username": "khmod", "password": "mod-password"}
        )
        assert mod_login.status_code == 200
        mod_hdr = {"Authorization": f"Bearer {mod_login.json()['token']}"}

        assert client.get("/api/admin/settings", headers=mod_hdr).status_code == 403
        assert client.get("/api/admin/users", headers=mod_hdr).status_code == 403

        approved = client.patch(
            f"/api/mod/wishes/{wish_id}",
            headers=mod_hdr,
            json={"status": "approved", "moderator_note": "Added to review queue"},
        )
        assert approved.status_code == 200
        assert approved.json()["wish"]["status"] == "approved"

        edited = client.patch(
            f"/api/mod/analyses/{analysis_id}",
            headers=mod_hdr,
            json={
                "title": "Verified Khmer Song",
                "status": "verified",
                "chords": [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "basic": "G",
                        "rich": "G/B",
                        "root": "G",
                        "quality": "maj",
                        "bass": "B",
                    }
                ],
            },
        )
        assert edited.status_code == 200
        assert edited.json()["analysis"]["status"] == "verified"

        lab = client.get(f"/api/mod/analyses/{analysis_id}/export.lab", headers=mod_hdr)
        assert lab.status_code == 200
        assert "0.000 1.500 G:maj/3" in lab.text


def test_startup_pulls_model_from_hf_env(exported_model_dir, tmp_path, monkeypatch):
    import shutil

    from ksae_tone import hub

    pulled = []

    def fake_pull(repo_id, version, out_dir):
        pulled.append((repo_id, version))
        shutil.copytree(exported_model_dir, out_dir, dirs_exist_ok=True)
        return out_dir

    monkeypatch.setattr(hub, "pull", fake_pull)
    monkeypatch.setenv("KSAE_HF_REPO", "kuyrathdaro/ksae-tone")
    monkeypatch.setenv("KSAE_HF_VERSION", "v0.3.0")
    monkeypatch.setenv("KSAE_ADMIN_PASSWORD", "boot-secret")

    target_dir = tmp_path / "pulled_model"
    app = create_app(model_dir=target_dir, db_path=tmp_path / "boot.db")
    with TestClient(app) as client:
        assert pulled == [("kuyrathdaro/ksae-tone", "v0.3.0")]
        health = client.get("/health").json()
        assert health["model_loaded"] is True
        assert health["active_version"] == "v0.3.0"
        assert health["needs_setup"] is False

        ota = client.get("/latest.json").json()
        assert ota["version"] == "v0.3.0"
        assert ota["model_url"].endswith("/v0.3.0/model.onnx")


def test_verified_song_library_structured_edit_and_pwa_manifest(exported_model_dir, tmp_path):
    app = create_app(model_dir=exported_model_dir, db_path=tmp_path / "lib.db")
    with TestClient(app) as client:
        # PWA manifest & diagram script are served cleanly.
        manifest = client.get("/manifest.webmanifest")
        assert manifest.status_code == 200
        assert manifest.json()["short_name"] == "Ksae Tone"
        assert client.get("/static/diagrams.js").status_code == 200
        assert client.get("/static/icon.svg").status_code == 200

        # Public library starts empty.
        assert client.get("/api/songs/public").json() == {"songs": []}

        setup = client.post(
            "/api/auth/setup", json={"username": "admin", "password": "secret-password"}
        )
        hdr = {"Authorization": f"Bearer {setup.json()['token']}"}

        # Analyze a song -> still "auto", not yet in public verified library.
        r = client.post(
            "/analyze?title=Khmer+Ballad",
            headers=hdr,
            files={"file": ("ballad.wav", _wav_bytes(), "audio/wav")},
        )
        assert r.status_code == 200
        aid = r.json()["analysis_id"]
        assert client.get("/api/songs/public").json()["songs"] == []

        # Moderator/Admin submits structured (root, quality, bass) edit -> basic/rich normalized.
        patched = client.patch(
            f"/api/mod/analyses/{aid}",
            headers=hdr,
            json={
                "title": "Khmer Ballad Verified",
                "status": "verified",
                "chords": [
                    {"start": 0.0, "end": 0.75, "root": "C", "quality": "maj", "bass": "C"},
                    {"start": 0.75, "end": 1.5, "root": "A", "quality": "min7", "bass": "G"},
                ],
            },
        )
        assert patched.status_code == 200
        chords = patched.json()["analysis"]["result"]["chords"]
        assert (chords[1]["basic"], chords[1]["rich"]) == ("Am", "Am7/G")

        # Song now appears in /api/songs/public and matches search queries.
        found = client.get("/api/songs/public?q=ballad").json()["songs"]
        assert len(found) == 1
        assert found[0]["title"] == "Khmer Ballad Verified"
        assert "Am7/G" in found[0]["unique_chords"]["rich"]
        assert client.get("/api/songs/public?q=nonexistent").json()["songs"] == []

        # Exported .lab reflects exact Harte slash degree for Am7/G -> A:min7/b7.
        lab = client.get(f"/api/mod/analyses/{aid}/export.lab", headers=hdr)
        assert "0.750 1.500 A:min7/b7" in lab.text
