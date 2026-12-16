"""Shared fixtures, dual-mode HTTP/WS client adapter, and canonical test data for TA2EER E2E tests."""
from __future__ import annotations

import base64
import importlib
import io
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
EXERCISES_MASTER_PATH = DATA_DIR / "processed" / "exercises_master.json"
EGYPTIAN_MEALS_PATH = DATA_DIR / "processed" / "egyptian_meals.json"
SPORT_DEMANDS_PATH = DATA_DIR / "knowledge_graph" / "sport_demands.json"
MODEL_MANIFEST_PATH = MODELS_DIR / "model_manifest.json"
GLB_EXERCISES_PATH = PROJECT_ROOT / "frontend_3d" / "models_glb" / "pack" / "exercises.json"
GLB_MODELS_DIR = PROJECT_ROOT / "frontend_3d" / "models_glb" / "pack" / "models"
FREE_EX_IMAGES_DIR = DATA_DIR / "raw" / "free-exercise-db" / "exercises"

EXPECTED_SPORTS: dict[str, str] = {
    "Football": "كرة القدم",
    "Basketball": "كرة السلة",
    "Tennis": "التنس",
    "Swimming": "السباحة",
    "Athletics": "ألعاب القوى",
    "Volleyball": "الكرة الطائرة",
    "Handball": "كرة اليد",
    "Squash": "الإسكواش",
    "Weightlifting": "رفع الأثقال",
    "Boxing": "الملاكمة",
    "Taekwondo": "التايكوندو",
    "Karate": "الكاراتيه",
    "Badminton": "الريشة الطائرة",
}

GLB_EXERCISE_IDS: tuple[str, ...] = (
    "bent_over_row",
    "bicep_curl",
    "calf_raise",
    "crunch",
    "deadlift",
    "dumbbell_shoulder_press",
    "front_raise",
    "glute_bridge",
    "good_morning",
    "hammer_curl",
    "high_knees",
    "jumping_jack",
    "lateral_raise",
    "lunge",
    "overhead_press",
    "overhead_tricep_extension",
    "plank",
    "push_up",
    "reverse_lunge",
    "romanian_deadlift",
    "squat",
    "sumo_squat",
    "superman",
    "wall_sit",
)

STABLE_GT200_EXERCISES: dict[str, str] = {
    "repdb_db-sumo-squat": "Dumbbell Sumo Squat",
    "repdb_dumbbell-shoulder-press": "Dumbbell Shoulder Press",
    "repdb_push-up": "Push-Up",
    "repdb_romanian-deadlift": "Romanian Deadlift",
    "free_Barbell_Squat": "Barbell Squat",
    "free_Dumbbell_Lunges": "Dumbbell Lunges",
    "free_Zottman_Preacher_Curl": "Zottman Preacher Curl",
}

MEAL_TIMINGS: tuple[str, ...] = ("breakfast", "lunch", "pre_workout", "dinner")

SAMPLE_PHOTO_PATHS: dict[str, str] = {
    "squat_start": "Bodyweight_Squat/0.jpg",
    "squat_bottom": "Bodyweight_Squat/1.jpg",
    "curl_start": "Barbell_Curl/0.jpg",
    "curl_top": "Barbell_Curl/1.jpg",
    "pushup_top": "Pushups/0.jpg",
    "pushup_bottom": "Pushups/1.jpg",
    "lunge_start": "Dumbbell_Lunges/0.jpg",
    "lunge_bottom": "Dumbbell_Lunges/1.jpg",
    "press_start": "Dumbbell_Shoulder_Press/0.jpg",
    "press_top": "Dumbbell_Shoulder_Press/1.jpg",
}


def pytest_configure(config: pytest.Config) -> None:
    """Register custom tier/capability markers without editing root pytest.ini."""
    markers = [
        "tier1: Tier 1 isolated happy-path feature tests",
        "tier2: Tier 2 boundary, safety guardrail, and negative/adversarial tests",
        "tier3: Tier 3 pairwise cross-feature integration tests",
        "tier4: Tier 4 realistic end-to-end athlete journey tests",
        "vision: Tests exercising MediaPipe computer vision models/frames",
        "live: Tests compatible with live HTTP/WS server via TA2EER_E2E_BASE_URL",
    ]
    for marker in markers:
        config.addinivalue_line("markers", marker)


def load_exercises_master() -> list[dict[str, Any]]:
    return json.loads(EXERCISES_MASTER_PATH.read_text(encoding="utf-8"))


def load_exercises_by_id() -> dict[str, dict[str, Any]]:
    return {ex["id"]: ex for ex in load_exercises_master()}


def load_sport_demands() -> dict[str, Any]:
    return json.loads(SPORT_DEMANDS_PATH.read_text(encoding="utf-8"))


def load_egyptian_meals() -> list[dict[str, Any]]:
    return json.loads(EGYPTIAN_MEALS_PATH.read_text(encoding="utf-8"))


def load_glb_exercises() -> list[dict[str, Any]]:
    return json.loads(GLB_EXERCISES_PATH.read_text(encoding="utf-8"))


def get_exercise_photo_path(key_or_rel: str) -> Path:
    rel = SAMPLE_PHOTO_PATHS.get(key_or_rel, key_or_rel)
    path = FREE_EX_IMAGES_DIR / rel
    if not path.exists():
        raise FileNotFoundError(f"Exercise photo fixture not found: {path}")
    return path


def read_exercise_image_bytes(key_or_rel: str) -> bytes:
    return get_exercise_photo_path(key_or_rel).read_bytes()


def read_exercise_image_b64(key_or_rel: str) -> str:
    return base64.b64encode(read_exercise_image_bytes(key_or_rel)).decode("ascii")


def make_blank_image_bytes(
    width: int = 320,
    height: int = 240,
    color: tuple[int, int, int] = (0, 0, 0),
    fmt: str = "JPEG",
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_blank_image_b64(
    width: int = 320,
    height: int = 240,
    color: tuple[int, int, int] = (0, 0, 0),
    fmt: str = "JPEG",
) -> str:
    return base64.b64encode(make_blank_image_bytes(width, height, color, fmt)).decode("ascii")


def make_corrupt_image_bytes() -> bytes:
    return b"NOT_A_VALID_IMAGE_HEADER_000000_CORRUPT_BYTES"


def make_synthetic_landmarks(
    angle_deg: float,
    joint: str = "knee",
    collinear_zero: bool = False,
) -> list[dict[str, float]]:
    """Build 33 MediaPipe-shaped landmarks with exact 3D angle at target joint."""
    landmarks = [
        {"x": 0.5, "y": 0.1 + 0.02 * i, "z": 0.0, "visibility": 0.99}
        for i in range(33)
    ]
    if collinear_zero:
        for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            landmarks[idx] = {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.99}
        return landmarks

    theta = math.radians(angle_deg)
    # Vertex at (0.5, 0.5, 0.0), proximal at (0.5, 0.2, 0.0) -> vector ba = (0, -0.3, 0)
    # Distal placed so interior angle at vertex equals angle_deg
    dist_x = 0.5 + 0.3 * math.sin(theta)
    dist_y = 0.5 - 0.3 * math.cos(theta)

    if joint == "knee":
        pairs = ((23, 25, 27), (24, 26, 28))
    elif joint == "elbow":
        pairs = ((11, 13, 15), (12, 14, 16))
    else:
        pairs = ((23, 25, 27), (24, 26, 28))

    for prox, vert, dist in pairs:
        landmarks[prox] = {"x": 0.5, "y": 0.2, "z": 0.0, "visibility": 0.99}
        landmarks[vert] = {"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.99}
        landmarks[dist] = {"x": dist_x, "y": dist_y, "z": 0.0, "visibility": 0.99}
    return landmarks


class _LiveWebSocketAdapter:
    """Uniform send_json/receive_json wrapper over websockets.sync.client."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws

    def send_json(self, payload: Any) -> None:
        self._ws.send(json.dumps(payload))

    def receive_json(self) -> Any:
        raw = self._ws.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)


class _RequestsResponseAdapter:
    """Minimal compatibility shim if requests is used instead of httpx."""

    def __init__(self, resp: Any) -> None:
        self._resp = resp
        self.status_code = resp.status_code
        self.headers = resp.headers
        self.text = resp.text
        self.content = resp.content

    def json(self) -> Any:
        return self._resp.json()


class E2EClient:
    """Dual-mode HTTP + WebSocket test client (in-process ASGI or live TA2EER_E2E_BASE_URL)."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self._asgi_cm: Any = None
        self._test_client: Any = None
        self._http_client: Any = None
        self._use_requests = False

    def __enter__(self) -> "E2EClient":
        if self.base_url:
            try:
                httpx = importlib.import_module("httpx")
                self._http_client = httpx.Client(base_url=self.base_url, timeout=60.0)
            except ModuleNotFoundError:
                requests = importlib.import_module("requests")
                self._http_client = requests.Session()
                self._use_requests = True
        else:
            from starlette.testclient import TestClient
            from backend.app.main import app

            self._asgi_cm = TestClient(app)
            self._test_client = self._asgi_cm.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._asgi_cm is not None:
            self._asgi_cm.__exit__(exc_type, exc, tb)
        if self._http_client is not None:
            self._http_client.close()

    def get(self, path: str, **kwargs: Any) -> Any:
        if self._test_client is not None:
            return self._test_client.get(path, **kwargs)
        if self._use_requests:
            return _RequestsResponseAdapter(
                self._http_client.get(f"{self.base_url}{path}", timeout=60.0, **kwargs)
            )
        return self._http_client.get(path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Any:
        if self._test_client is not None:
            return self._test_client.post(path, **kwargs)
        if self._use_requests:
            return _RequestsResponseAdapter(
                self._http_client.post(f"{self.base_url}{path}", timeout=60.0, **kwargs)
            )
        return self._http_client.post(path, **kwargs)

    @contextmanager
    def ws_connect(self, path: str) -> Iterator[Any]:
        if self._test_client is not None:
            with self._test_client.websocket_connect(path) as ws:
                yield ws
            return

        from websockets.sync.client import connect

        assert self.base_url is not None
        if self.base_url.startswith("https://"):
            ws_base = "wss://" + self.base_url[len("https://") :]
        elif self.base_url.startswith("http://"):
            ws_base = "ws://" + self.base_url[len("http://") :]
        else:
            ws_base = self.base_url
        with connect(f"{ws_base}{path}") as ws:
            yield _LiveWebSocketAdapter(ws)


@pytest.fixture(scope="session")
def e2e_client() -> Iterator[E2EClient]:
    """Session-scoped dual-mode API client running FastAPI lifespan once."""
    base_url = os.environ.get("TA2EER_E2E_BASE_URL", "").strip() or None
    with E2EClient(base_url=base_url) as client:
        yield client


@pytest.fixture(scope="session")
def exercises_by_id() -> dict[str, dict[str, Any]]:
    return load_exercises_by_id()


@pytest.fixture(scope="session")
def sport_demands() -> dict[str, Any]:
    return load_sport_demands()


def extract_sports_map(payload: Any) -> dict[str, dict[str, Any]]:
    """Normalize GET /api/v1/sports payload (list or dict wrapper) into {sport_name: info}."""
    raw = payload.get("sports", payload) if isinstance(payload, dict) else payload
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        out: dict[str, dict[str, Any]] = {}
        for item in raw:
            if isinstance(item, dict):
                key = item.get("sport") or item.get("name") or item.get("id")
                if key:
                    out[str(key)] = item
        return out
    return {}


def extract_exercises_list(payload: Any) -> list[dict[str, Any]]:
    """Normalize GET /api/v1/exercises payload (list or dict wrapper) into list[dict]."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("exercises", "items", "results", "data"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def extract_swap_alternatives(payload: Any) -> list[dict[str, Any]]:
    """Normalize POST /api/v1/recommend/swap-exercise payload into list[dict]."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("alternatives", "swaps", "candidates", "exercises"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []
