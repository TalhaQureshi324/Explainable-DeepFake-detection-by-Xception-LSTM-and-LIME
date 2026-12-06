"""API contract tests (fakes injected; no TensorFlow, no real checkpoints)."""

from io import BytesIO


def _png_bytes(size=(4, 4)):
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", size, (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "v1"}


def test_models_listing(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["preferred_version"] in ("v1", "v2")
    versions = {m["version"] for m in body["models"]}
    assert versions == {"v1", "v2"}
    assert all(m["decision_threshold"] == 0.60 for m in body["models"])


def test_video_analysis_round_trip(client):
    r = client.post(
        "/v1/analyses",
        files={"file": ("clip.mp4", b"not-a-real-video", "video/mp4")},
    )
    assert r.status_code == 202
    body = r.json()
    analysis_id = body["analysis_id"]
    assert body["status"] == "QUEUED"
    assert body["poll_url"] == f"/v1/analyses/{analysis_id}"

    r2 = client.get(f"/v1/analyses/{analysis_id}")
    assert r2.status_code == 200
    result = r2.json()
    assert result["status"] == "COMPLETED"
    assert result["prediction"]["threshold"] == 0.60
    assert result["prediction"]["threshold_version"] == "dev-v1"
    assert result["prediction"]["score_is_calibrated"] is False
    assert result["model"]["version"] == "v2"
    assert result["media"]["type"] == "video"
    assert len(result["windows"]) == 2
    assert result["report_available"] is True


def test_image_analysis_flags_compat_mode(client):
    r = client.post(
        "/v1/analyses",
        files={"file": ("photo.png", _png_bytes(), "image/png")},
    )
    assert r.status_code == 202
    result = client.get(f"/v1/analyses/{r.json()['analysis_id']}").json()
    assert result["media"]["type"] == "image"
    assert result["prediction"]["method"] == "replicated_frame_sequence"
    assert any("not a separately validated image classifier" in w
               for w in result["processing"]["warnings"])


def test_report_endpoint_matches_analysis(client):
    r = client.post("/v1/analyses", files={"file": ("clip.mp4", b"x", "video/mp4")})
    analysis_id = r.json()["analysis_id"]
    report = client.get(f"/v1/analyses/{analysis_id}/report").json()
    assert report["analysis_id"] == analysis_id
    assert report["overview"]["assessment"] == "FAKE"
    assert "threshold" in report["prediction"]
    assert len(report["limitations"]) >= 5
    assert report["timeline"]["threshold"] == 0.60
    interp = report["interpretation"]
    assert "research-grade" in interp and "definitely" not in interp


def test_unsupported_extension_rejected(client):
    r = client.post("/v1/analyses", files={"file": ("movie.exe", b"x", "application/octet-stream")})
    assert r.status_code == 415


def test_empty_upload_rejected(client):
    r = client.post("/v1/analyses", files={"file": ("clip.mp4", b"", "video/mp4")})
    assert r.status_code == 400


def test_upload_size_limit(client, fake_app):
    settings = fake_app.state.settings
    settings.max_upload_mb = 0  # force the limit with a tiny value
    r = client.post("/v1/analyses", files={"file": ("clip.mp4", b"x" * (2 * 1024 * 1024), "video/mp4")})
    assert r.status_code == 413


def test_unknown_model_version_rejected(client):
    r = client.post(
        "/v1/analyses",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"model_version": "v9"},
    )
    assert r.status_code == 400


def test_analysis_unknown_unauthenticated(client):
    # unauthenticated access to any saved analysis is denied outright (401);
    # existence is never revealed
    assert client.get("/v1/analyses/does-not-exist").status_code == 401


def test_report_unknown_unauthenticated(client):
    assert client.get("/v1/analyses/does-not-exist/report").status_code == 401


def test_registration_requires_a_separate_login():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.routes.auth_history import create_router as create_auth_router
    from app.core.config import Settings

    class AuthRepository:
        def register_user(self, email, password):
            return {"id": "new-user", "email": email}

        def authenticate_user(self, email, password):
            return {"id": "new-user", "email": email}

        def sign_token(self, user_id):
            return "signed-session"

    app = FastAPI()
    app.include_router(create_auth_router(AuthRepository(), Settings()))

    with TestClient(app) as auth_client:
        registration = auth_client.post(
            "/v1/auth/register",
            json={"email": "new@example.com", "password": "valid-password"},
        )
        assert registration.status_code == 201
        assert registration.json() == {
            "user": {"id": "new-user", "email": "new@example.com"},
        }
        assert "set-cookie" not in registration.headers

        login = auth_client.post(
            "/v1/auth/login",
            json={"email": "new@example.com", "password": "valid-password"},
        )
        assert login.status_code == 200
        assert "df_session=signed-session" in login.headers["set-cookie"]


def test_no_internal_path_leakage(client):
    r = client.post("/v1/analyses", files={"file": ("clip.mp4", b"x", "video/mp4")})
    analysis_id = r.json()["analysis_id"]
    body = client.get(f"/v1/analyses/{analysis_id}").content.decode()
    assert "_job_dir" not in body
    assert "_stored_path" not in body
    assert "upload_" not in body


def test_artifact_route_validation_and_serving(client, monkeypatch, tmp_path):
    import os

    from app.core.config import get_settings

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setenv("DEEPFAKE_ARTIFACTS_DIR", str(artifacts))
    get_settings.cache_clear()

    from PIL import Image

    Image.new("RGB", (4, 4), (10, 200, 30)).save(artifacts / "face_deadbeef.png")

    r = client.get("/v1/artifacts/face_deadbeef")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"

    assert client.get("/v1/artifacts/face_deadbeef.png").status_code == 400      # extension rejected
    # traversal attempts are normalized away by the HTTP layer or rejected:
    assert client.get("/v1/artifacts/../jobs/evil").status_code in (400, 404)
    assert client.get("/v1/artifacts/%2e%2e%2fjobs%2fevil").status_code in (400, 404)
    assert client.get("/v1/artifacts/face_missing00").status_code == 404

    get_settings.cache_clear()
    os.environ.pop("DEEPFAKE_ARTIFACTS_DIR", None)
