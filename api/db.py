"""SQLite store for settings, models, Admin/Moderator accounts, quotas, wishes, and analyses."""

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

VALID_ROLES = frozenset({"admin", "moderator"})
VALID_WISH_STATUSES = frozenset({"pending", "approved", "completed", "rejected"})
VALID_ANALYSIS_STATUSES = frozenset({"auto", "verified"})

DEFAULT_SETTINGS: dict = {
    "daily_analyze_limit": 5,
    "daily_wish_limit": 3,
    "default_engine": "api",
    "smooth_frames": 5,
    "min_duration": 0.35,
    "bass_threshold": 0.5,
    "hmm_penalty": 2.0,
    "beat_sync": True,
    "max_upload_mb": 100,
    "maintenance_mode": False,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _next_midnight_iso() -> str:
    tomorrow = datetime.now(timezone.utc).date() + timedelta(days=1)
    return f"{tomorrow.isoformat()}T00:00:00Z"


def hash_password(password: str) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"pbkdf2_sha256${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    parts = stored.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    salt = bytes.fromhex(parts[1])
    expected = bytes.fromhex(parts[2])
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return hmac.compare_digest(actual, expected)


def _hash_session_token(token: str) -> str:
    """Hash opaque session tokens before DB storage so a DB leak cannot hijack live sessions."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Store:
    """Thread-safe SQLite persistence for the Ksae Tone API and Admin/Moderator console."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS models (
                    version TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    engine_type TEXT NOT NULL DEFAULT 'onnx',
                    model_dir TEXT NOT NULL DEFAULT '',
                    model_url TEXT NOT NULL DEFAULT '',
                    config_url TEXT NOT NULL DEFAULT '',
                    sha256 TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    day TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ok',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_usage_lookup
                    ON usage_log (client_key, action, day);
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'audio',
                    duration REAL NOT NULL DEFAULT 0.0,
                    bpm REAL,
                    key_label TEXT,
                    engine_version TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'auto',
                    result_json TEXT NOT NULL,
                    reviewed_by TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS wishes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    song_title TEXT NOT NULL,
                    artist TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL DEFAULT 'km',
                    requester_name TEXT NOT NULL DEFAULT '',
                    client_key TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    moderator_note TEXT NOT NULL DEFAULT '',
                    handled_by TEXT,
                    analysis_id INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            for key, value in DEFAULT_SETTINGS.items():
                self._conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value_json) VALUES (?, ?)",
                    (key, json.dumps(value)),
                )

    # --- Users & Sessions ---

    def user_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
            return int(row["c"])

    def create_user(self, username: str, password: str, role: str) -> dict:
        clean = username.strip().lower()
        if not clean or len(clean) < 3:
            raise ValueError("Username must be at least 3 characters long")
        if role not in VALID_ROLES:
            raise ValueError(f"Role must be one of {sorted(VALID_ROLES)}")
        pw_hash = hash_password(password)
        now = _now_iso()
        with self._lock, self._conn:
            try:
                cur = self._conn.execute(
                    "INSERT INTO users (username, password_hash, role, active, created_at)"
                    " VALUES (?, ?, ?, 1, ?)",
                    (clean, pw_hash, role, now),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(f"Username {clean!r} already exists") from error
            return {
                "id": cur.lastrowid,
                "username": clean,
                "role": role,
                "active": True,
                "created_at": now,
            }

    def authenticate(self, username: str, password: str) -> dict | None:
        clean = username.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT id, username, password_hash, role, active, created_at"
                " FROM users WHERE username = ?",
                (clean,),
            ).fetchone()
        if row is None or not row["active"]:
            # Run dummy PBKDF2 work to avoid leaking whether a username exists via timing.
            hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"ksae-tone-dummy!", 120_000)
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "active": bool(row["active"]),
            "created_at": row["created_at"],
        }

    def create_session(self, user_id: int, ttl_hours: int = 168) -> str:
        token = secrets.token_urlsafe(32)
        token_hash = _hash_session_token(token)
        expires = (
            (datetime.now(timezone.utc) + timedelta(hours=ttl_hours))
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
                (token_hash, user_id, expires),
            )
        return token

    def get_session_user(self, token: str | None) -> dict | None:
        if not token:
            return None
        now = _now_iso()
        token_hash = _hash_session_token(token)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT u.id, u.username, u.role, u.active, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token_hash,),
            ).fetchone()
        if row is None or not row["active"] or row["expires_at"] <= now:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "active": bool(row["active"]),
            "created_at": row["created_at"],
        }

    def revoke_session(self, token: str | None) -> None:
        if not token:
            return
        token_hash = _hash_session_token(token)
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE sessions SET expires_at = '1970-01-01T00:00:00Z' WHERE token = ?",
                (token_hash,),
            )

    def revoke_user_sessions(self, user_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE sessions SET expires_at = '1970-01-01T00:00:00Z' WHERE user_id = ?",
                (user_id,),
            )

    def list_users(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, username, role, active, created_at FROM users ORDER BY id ASC"
            ).fetchall()
        return [
            {
                "id": r["id"],
                "username": r["username"],
                "role": r["role"],
                "active": bool(r["active"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def update_user(
        self,
        user_id: int,
        *,
        role: str | None = None,
        active: bool | None = None,
        password: str | None = None,
    ) -> dict:
        updates: list[str] = []
        params: list = []
        if role is not None:
            if role not in VALID_ROLES:
                raise ValueError(f"Role must be one of {sorted(VALID_ROLES)}")
            updates.append("role = ?")
            params.append(role)
        if active is not None:
            updates.append("active = ?")
            params.append(1 if active else 0)
        if password is not None:
            updates.append("password_hash = ?")
            params.append(hash_password(password))
        with self._lock, self._conn:
            if updates:
                params.append(user_id)
                self._conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
            if active is False or password is not None:
                self._conn.execute(
                    "UPDATE sessions SET expires_at = '1970-01-01T00:00:00Z' WHERE user_id = ?",
                    (user_id,),
                )
            row = self._conn.execute(
                "SELECT id, username, role, active, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"User {user_id} not found")
        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "active": bool(row["active"]),
            "created_at": row["created_at"],
        }

    # --- Settings ---

    def get_settings(self) -> dict:
        with self._lock:
            rows = self._conn.execute("SELECT key, value_json FROM settings").fetchall()
        result = dict(DEFAULT_SETTINGS)
        for row in rows:
            result[row["key"]] = json.loads(row["value_json"])
        return result

    def update_settings(self, patch: dict) -> dict:
        valid_keys = set(DEFAULT_SETTINGS)
        unknown = set(patch) - valid_keys
        if unknown:
            raise ValueError(f"Unknown setting keys: {sorted(unknown)}")
        if "default_engine" in patch and patch["default_engine"] not in ("api", "on_device"):
            raise ValueError("default_engine must be 'api' or 'on_device'")
        with self._lock, self._conn:
            for key, value in patch.items():
                self._conn.execute(
                    "INSERT INTO settings (key, value_json) VALUES (?, ?)"
                    " ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (key, json.dumps(value)),
                )
        return self.get_settings()

    # --- Model Registry ---

    def list_models(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM models ORDER BY is_active DESC, created_at DESC"
            ).fetchall()
        return [
            {
                "version": r["version"],
                "name": r["name"],
                "engine_type": r["engine_type"],
                "model_dir": r["model_dir"],
                "model_url": r["model_url"],
                "config_url": r["config_url"],
                "sha256": r["sha256"],
                "notes": r["notes"],
                "is_active": bool(r["is_active"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_active_model(self) -> dict | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM models WHERE is_active = 1 LIMIT 1"
            ).fetchone()
        if r is None:
            return None
        return {
            "version": r["version"],
            "name": r["name"],
            "engine_type": r["engine_type"],
            "model_dir": r["model_dir"],
            "model_url": r["model_url"],
            "config_url": r["config_url"],
            "sha256": r["sha256"],
            "notes": r["notes"],
            "is_active": True,
            "created_at": r["created_at"],
        }

    def upsert_model(
        self,
        *,
        version: str,
        name: str,
        engine_type: str = "onnx",
        model_dir: str = "",
        model_url: str = "",
        config_url: str = "",
        sha256: str = "",
        notes: str = "",
        activate: bool = False,
    ) -> dict:
        clean_version = version.strip()
        if not clean_version:
            raise ValueError("Model version is required")
        now = _now_iso()
        with self._lock, self._conn:
            if activate:
                self._conn.execute("UPDATE models SET is_active = 0")
            self._conn.execute(
                """
                INSERT INTO models
                    (version, name, engine_type, model_dir, model_url, config_url, sha256,
                     notes, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    name = excluded.name,
                    engine_type = excluded.engine_type,
                    model_dir = excluded.model_dir,
                    model_url = excluded.model_url,
                    config_url = excluded.config_url,
                    sha256 = excluded.sha256,
                    notes = excluded.notes,
                    is_active = CASE WHEN ? THEN 1 ELSE models.is_active END
                """,
                (
                    clean_version, name.strip() or clean_version, engine_type, model_dir,
                    model_url, config_url, sha256, notes, 1 if activate else 0, now,
                    1 if activate else 0,
                ),
            )
            r = self._conn.execute(
                "SELECT * FROM models WHERE version = ?", (clean_version,)
            ).fetchone()
        return {
            "version": r["version"],
            "name": r["name"],
            "engine_type": r["engine_type"],
            "model_dir": r["model_dir"],
            "model_url": r["model_url"],
            "config_url": r["config_url"],
            "sha256": r["sha256"],
            "notes": r["notes"],
            "is_active": bool(r["is_active"]),
            "created_at": r["created_at"],
        }

    def activate_model(self, version: str) -> dict:
        with self._lock, self._conn:
            r = self._conn.execute(
                "SELECT * FROM models WHERE version = ?", (version,)
            ).fetchone()
            if r is None:
                raise KeyError(f"Model version {version!r} not found")
            self._conn.execute("UPDATE models SET is_active = 0")
            self._conn.execute("UPDATE models SET is_active = 1 WHERE version = ?", (version,))
            r = self._conn.execute(
                "SELECT * FROM models WHERE version = ?", (version,)
            ).fetchone()
        return {
            "version": r["version"],
            "name": r["name"],
            "engine_type": r["engine_type"],
            "model_dir": r["model_dir"],
            "model_url": r["model_url"],
            "config_url": r["config_url"],
            "sha256": r["sha256"],
            "notes": r["notes"],
            "is_active": True,
            "created_at": r["created_at"],
        }

    # --- Quotas & Usage ---

    def get_quota(self, client_key: str, action: str, limit: int) -> dict:
        day = _today_utc()
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM usage_log"
                " WHERE client_key = ? AND action = ? AND day = ? AND status = 'ok'",
                (client_key, action, day),
            ).fetchone()
        used = int(row["c"])
        return {
            "limit": limit,
            "used": used,
            "remaining": max(0, limit - used),
            "resets_at": _next_midnight_iso(),
        }

    def record_usage(
        self, client_key: str, action: str, *, status: str = "ok", latency_ms: float = 0.0
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO usage_log (client_key, action, day, status, latency_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (client_key, action, _today_utc(), status, float(latency_ms), _now_iso()),
            )

    def overview_stats(self) -> dict:
        day = _today_utc()
        with self._lock:
            today_analyses = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS c FROM usage_log"
                    " WHERE action = 'analyze' AND day = ? AND status = 'ok'",
                    (day,),
                ).fetchone()["c"]
            )
            total_analyses = int(
                self._conn.execute("SELECT COUNT(*) AS c FROM analyses").fetchone()["c"]
            )
            verified_analyses = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS c FROM analyses WHERE status = 'verified'"
                ).fetchone()["c"]
            )
            pending_wishes = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS c FROM wishes WHERE status = 'pending'"
                ).fetchone()["c"]
            )
            total_wishes = int(
                self._conn.execute("SELECT COUNT(*) AS c FROM wishes").fetchone()["c"]
            )
            avg_row = self._conn.execute(
                "SELECT AVG(latency_ms) AS avg_ms FROM usage_log"
                " WHERE action = 'analyze' AND status = 'ok'"
            ).fetchone()
            users_count = int(
                self._conn.execute("SELECT COUNT(*) AS c FROM users WHERE active = 1").fetchone()[
                    "c"
                ]
            )
        return {
            "today_analyses": today_analyses,
            "total_analyses": total_analyses,
            "verified_analyses": verified_analyses,
            "pending_wishes": pending_wishes,
            "total_wishes": total_wishes,
            "avg_latency_ms": round(float(avg_row["avg_ms"] or 0.0), 1),
            "active_staff": users_count,
        }

    # --- Analyses ---

    def save_analysis(
        self, *, title: str, filename: str, source_type: str, result: dict
    ) -> dict:
        now = _now_iso()
        audio = result.get("audio", {})
        key_info = audio.get("key") or {}
        engine = result.get("engine") or {}
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO analyses
                    (title, filename, source_type, duration, bpm, key_label, engine_version,
                     status, result_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'auto', ?, ?, ?)
                """,
                (
                    title.strip() or filename,
                    filename,
                    source_type,
                    float(result.get("duration", 0.0)),
                    audio.get("bpm"),
                    key_info.get("label"),
                    engine.get("version", ""),
                    json.dumps(result),
                    now,
                    now,
                ),
            )
            analysis_id = cur.lastrowid
        return self.get_analysis(analysis_id)

    def _analysis_summary(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "title": row["title"],
            "filename": row["filename"],
            "source_type": row["source_type"],
            "duration": row["duration"],
            "bpm": row["bpm"],
            "key_label": row["key_label"],
            "engine_version": row["engine_version"],
            "status": row["status"],
            "reviewed_by": row["reviewed_by"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_analyses(
        self, *, status: str | None = None, search: str | None = None, limit: int = 50
    ) -> list[dict]:
        clauses: list[str] = []
        params: list = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if search and search.strip():
            clauses.append("LOWER(title) LIKE ?")
            params.append(f"%{search.strip().lower()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM analyses {where} ORDER BY updated_at DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
        items = []
        for row in rows:
            summary = self._analysis_summary(row)
            result = json.loads(row["result_json"])
            summary["unique_chords"] = result.get("unique_chords", {"basic": [], "rich": []})
            summary["chord_count"] = len(result.get("chords", []))
            items.append(summary)
        return items

    def get_analysis(self, analysis_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
        if row is None:
            return None
        item = self._analysis_summary(row)
        item["result"] = json.loads(row["result_json"])
        return item

    def update_analysis_chords(
        self,
        analysis_id: int,
        chords: list[dict],
        *,
        title: str | None = None,
        status: str = "verified",
        reviewer: str | None = None,
        key_info: dict | None = None,
        unique_chords: dict | None = None,
        capo_suggestions: list[dict] | None = None,
    ) -> dict:
        if status not in VALID_ANALYSIS_STATUSES:
            raise ValueError(f"Status must be one of {sorted(VALID_ANALYSIS_STATUSES)}")
        existing = self.get_analysis(analysis_id)
        if existing is None:
            raise KeyError(f"Analysis {analysis_id} not found")
        result = existing["result"]
        result["chords"] = chords
        if unique_chords is not None:
            result["unique_chords"] = unique_chords
        if key_info is not None:
            result.setdefault("audio", {})["key"] = key_info
        if capo_suggestions is not None:
            result["capo_suggestions"] = capo_suggestions
        key_label = (key_info or {}).get("label") or existing["key_label"]
        now = _now_iso()
        new_title = title.strip() if title else existing["title"]
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE analyses
                SET title = ?, status = ?, key_label = ?, result_json = ?,
                    reviewed_by = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, status, key_label, json.dumps(result), reviewer, now, analysis_id),
            )
        return self.get_analysis(analysis_id)

    # --- Song Request / Wish Queue ---

    def create_wish(
        self,
        *,
        song_title: str,
        artist: str = "",
        source_url: str = "",
        notes: str = "",
        language: str = "km",
        requester_name: str = "",
        client_key: str = "",
    ) -> dict:
        clean_title = song_title.strip()
        if not clean_title:
            raise ValueError("Song title is required")
        now = _now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO wishes
                    (song_title, artist, source_url, notes, language, requester_name, client_key,
                     status, moderator_note, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', ?, ?)
                """,
                (
                    clean_title,
                    artist.strip(),
                    source_url.strip(),
                    notes.strip(),
                    language if language in ("km", "en") else "km",
                    requester_name.strip(),
                    client_key,
                    now,
                    now,
                ),
            )
            wish_id = cur.lastrowid
            row = self._conn.execute("SELECT * FROM wishes WHERE id = ?", (wish_id,)).fetchone()
        return self._wish_dict(row, public=False)

    def _wish_dict(self, row: sqlite3.Row, *, public: bool) -> dict:
        item = {
            "id": row["id"],
            "song_title": row["song_title"],
            "artist": row["artist"],
            "source_url": row["source_url"],
            "notes": row["notes"],
            "language": row["language"],
            "requester_name": row["requester_name"],
            "status": row["status"],
            "moderator_note": row["moderator_note"],
            "handled_by": row["handled_by"],
            "analysis_id": row["analysis_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if not public:
            item["client_key"] = row["client_key"]
        return item

    def list_wishes(
        self, *, status: str | None = None, public_only: bool = False, limit: int = 100
    ) -> list[dict]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM wishes WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM wishes ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [self._wish_dict(r, public=public_only) for r in rows]

    def update_wish(
        self,
        wish_id: int,
        *,
        status: str | None = None,
        moderator_note: str | None = None,
        handled_by: str | None = None,
        analysis_id: int | None = None,
    ) -> dict:
        updates: list[str] = []
        params: list = []
        if status is not None:
            if status not in VALID_WISH_STATUSES:
                raise ValueError(f"Wish status must be one of {sorted(VALID_WISH_STATUSES)}")
            updates.append("status = ?")
            params.append(status)
        if moderator_note is not None:
            updates.append("moderator_note = ?")
            params.append(moderator_note.strip())
        if handled_by is not None:
            updates.append("handled_by = ?")
            params.append(handled_by)
        if analysis_id is not None:
            updates.append("analysis_id = ?")
            params.append(analysis_id)
        updates.append("updated_at = ?")
        params.append(_now_iso())
        params.append(wish_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE wishes SET {', '.join(updates)} WHERE id = ?", params)
            row = self._conn.execute("SELECT * FROM wishes WHERE id = ?", (wish_id,)).fetchone()
        if row is None:
            raise KeyError(f"Wish {wish_id} not found")
        return self._wish_dict(row, public=False)
