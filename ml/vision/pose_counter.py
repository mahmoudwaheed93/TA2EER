"""Real-Time MediaPipe PoseLandmarker Integration, 3D Joint Angles, ROM FSM & Form Evaluator."""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

logger = logging.getLogger(__name__)

_MODULE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _MODULE_DIR.parent.parent
DEFAULT_RULES_PATH = _MODULE_DIR / "exercise_rom_rules.json"
DEFAULT_FULL_MODEL_PATH = _PROJECT_ROOT / "models" / "pose_landmarker_full.task"
DEFAULT_LITE_MODEL_PATH = _PROJECT_ROOT / "models" / "pose_landmarker_lite.task"

_KEYPOINT_EXPORT_INDICES: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

_KEYWORD_FALLBACKS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("sumo_squat", "plie_squat", "plie_dumbbell_squat"), "sumo_squat"),
    (("reverse_lunge", "rear_lunge"), "reverse_lunge"),
    (("romanian_deadlift", "stiff_leg_deadlift", "rdl"), "romanian_deadlift"),
    (("hammer_curl",), "hammer_curl"),
    (("overhead_tricep", "tricep_extension"), "overhead_tricep_extension"),
    (("good_morning",), "good_morning"),
    (("high_knee",), "high_knees"),
    (("jumping_jack",), "jumping_jack"),
    (("wall_sit", "wallsit"), "wall_sit"),
    (("glute_bridge", "butt_lift", "hip_bridge"), "glute_bridge"),
    (("bent_over", "barbell_row", "db_row", "dumbbell_row"), "bent_over_row"),
    (("lateral_raise", "lat_raise"), "lateral_raise"),
    (("front_raise",), "front_raise"),
    (("overhead_press", "ohp", "military_press"), "overhead_press"),
    (("shoulder_press", "arnold_press"), "dumbbell_shoulder_press"),
    (("calf_raise",), "calf_raise"),
    (("squat",), "squat"),
    (("lunge",), "lunge"),
    (("deadlift",), "deadlift"),
    (("push_up", "pushup"), "push_up"),
    (("curl",), "bicep_curl"),
    (("plank",), "plank"),
    (("crunch",), "crunch"),
    (("superman",), "superman"),
)

_rules_cache_lock = threading.RLock()
_rules_cache: dict[str, dict[str, Any]] = {}


@dataclass(slots=True)
class LandmarkPoint:
    """Normalized representation of a 3D/2D pose landmark."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0


def _extract_xyz(point: Any) -> tuple[float, float, float]:
    """Extract finite (x, y, z) tuple from sequence, dict, or landmark object."""
    if hasattr(point, "x") and hasattr(point, "y"):
        x = float(point.x)
        y = float(point.y)
        z = float(getattr(point, "z", 0.0) or 0.0)
        return (x, y, z)
    if isinstance(point, dict):
        x = float(point["x"])
        y = float(point["y"])
        z = float(point.get("z", 0.0) or 0.0)
        return (x, y, z)
    if len(point) == 2:
        return (float(point[0]), float(point[1]), 0.0)
    return (float(point[0]), float(point[1]), float(point[2]))


def calculate_angle_3d(a: Any, b: Any, c: Any) -> float:
    """Compute 3D joint angle (in degrees) at vertex b formed by points a-b-c.

    Accepts 2D (x, y), 3D (x, y, z), dict, or Landmark objects.
    Returns 0.0 on zero-length vectors or non-finite inputs.
    """
    try:
        ax, ay, az = _extract_xyz(a)
        bx, by, bz = _extract_xyz(b)
        cx, cy, cz = _extract_xyz(c)
    except (KeyError, IndexError, TypeError, ValueError):
        return 0.0

    vals = (ax, ay, az, bx, by, bz, cx, cy, cz)
    if not all(math.isfinite(v) for v in vals):
        return 0.0

    ba_x, ba_y, ba_z = ax - bx, ay - by, az - bz
    bc_x, bc_y, bc_z = cx - bx, cy - by, cz - bz
    mag_ba = math.sqrt(ba_x * ba_x + ba_y * ba_y + ba_z * ba_z)
    mag_bc = math.sqrt(bc_x * bc_x + bc_y * bc_y + bc_z * bc_z)
    denom = mag_ba * mag_bc
    if denom <= 1e-12 or not math.isfinite(denom):
        return 0.0

    dot = ba_x * bc_x + ba_y * bc_y + ba_z * bc_z
    cos_val = max(-1.0, min(1.0, dot / denom))
    return round(math.degrees(math.acos(cos_val)), 2)


def _dist_3d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _normalize_mode(mode: str) -> str:
    m = (mode or "flexion").strip().lower()
    if m in ("flexion", "rep_flexion"):
        return "flexion"
    if m in ("extension", "rep_extension"):
        return "extension"
    if m == "isometric":
        return "isometric"
    raise ValueError(f"Unsupported FSM mode: {mode!r}")


def _sanitize_timestamp_ms(timestamp_ms: int | float | None) -> float | None:
    """Return finite float timestamp_ms or None for missing/bool/NaN/Inf inputs."""
    if timestamp_ms is None or isinstance(timestamp_ms, bool):
        return None
    try:
        ts_f = float(timestamp_ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ts_f):
        return None
    return ts_f


class RepCounterFSM:
    """Hysteresis Finite State Machine for exercise repetition & isometric hold counting."""

    def __init__(
        self,
        down_threshold: float = 95.0,
        up_threshold: float = 160.0,
        *,
        mode: str = "flexion",
        hysteresis_margin: float = 12.0,
        min_rom_delta: float = 20.0,
        min_rep_duration_s: float = 0.0,
        hold_target_sec: float = 30.0,
        hold_range: tuple[float, float] | None = None,
        incomplete_rep_cue: str = "Complete full range of motion",
        exercise_id: str | None = None,
    ) -> None:
        self.down_threshold = float(down_threshold)
        self.up_threshold = float(up_threshold)
        self.mode = _normalize_mode(mode)
        self.hysteresis_margin = float(hysteresis_margin)
        self.min_rom_delta = float(min_rom_delta)
        self.min_rep_duration_s = max(0.0, float(min_rep_duration_s))
        self.hold_target_sec = max(0.1, float(hold_target_sec))
        self.hold_range = (
            (float(hold_range[0]), float(hold_range[1]))
            if hold_range is not None
            else (self.down_threshold, self.up_threshold)
        )
        self.incomplete_rep_cue = incomplete_rep_cue
        self.exercise_id = exercise_id

        span = abs(self.up_threshold - self.down_threshold)
        self.effective_hysteresis = min(self.hysteresis_margin, max(1.0, span * 0.35))
        self.effective_min_rom_delta = min(self.min_rom_delta, max(2.0, span * 0.55))

        self.rep_count = 0
        self.incomplete_reps = 0
        self.hold_seconds = 0.0
        self.reached_target_rom = False
        self.peak_angle: float | None = None
        self._rep_start_ts_ms: float | None = None
        self._last_ts_ms: float | None = None
        self._completed_holds = 0
        self.state = self._initial_state()

    def _initial_state(self) -> str:
        if self.mode == "flexion":
            return "UP"
        if self.mode == "extension":
            return "DOWN"
        return "SETUP"

    def reset(self) -> None:
        self.rep_count = 0
        self.incomplete_reps = 0
        self.hold_seconds = 0.0
        self.reached_target_rom = False
        self.peak_angle = None
        self._rep_start_ts_ms = None
        self._last_ts_ms = None
        self._completed_holds = 0
        self.state = self._initial_state()

    def pause_hold(self, timestamp_ms: int | float | None = None) -> None:
        """Pause active isometric hold on occlusion/no-pose so gaps are not credited."""
        if self.mode == "isometric":
            if self.hold_seconds > 0.0 or self.state == "HOLDING":
                self.state = "PAUSED"
            else:
                self.state = "SETUP"
            self._last_ts_ms = None

    def _compute_rom_progress(self, angle: float) -> float:
        if self.mode == "flexion":
            denom = max(self.up_threshold - self.down_threshold, 1e-6)
            return max(0.0, min(1.0, (self.up_threshold - angle) / denom))
        if self.mode == "extension":
            denom = max(self.up_threshold - self.down_threshold, 1e-6)
            return max(0.0, min(1.0, (angle - self.down_threshold) / denom))
        lo, hi = self.hold_range
        if lo <= angle <= hi:
            return 1.0
        dist = (lo - angle) if angle < lo else (angle - hi)
        return max(0.0, min(1.0, 1.0 - dist / 45.0))

    def update(
        self,
        angle: float,
        timestamp_ms: int | float | None = None,
        form_ok: bool = True,
    ) -> dict[str, Any]:
        """Update FSM with current joint angle and return rep state."""
        try:
            angle_f = float(angle)
        except (TypeError, ValueError):
            angle_f = float("nan")

        if not math.isfinite(angle_f):
            return {
                "rep_count": self.rep_count,
                "current_phase": self.state,
                "angle": 0.0,
                "incomplete_reps": self.incomplete_reps,
                "rejected_incomplete": self.incomplete_reps,
                "rom_progress": 0.0,
                "hold_seconds": round(self.hold_seconds, 2),
                "rep_completed": False,
                "rep_rejected": False,
                "form_feedback": [],
            }

        ts_f = _sanitize_timestamp_ms(timestamp_ms)
        rep_completed = False
        rep_rejected = False
        feedback: list[dict[str, str]] = []

        if self.mode == "flexion":
            if self.state == "UP" and angle_f < (self.up_threshold - self.effective_hysteresis):
                self.state = "MOVING"
                self.reached_target_rom = False
                self.peak_angle = angle_f
                self._rep_start_ts_ms = ts_f

            if self.state in ("MOVING", "DOWN"):
                self.peak_angle = angle_f if self.peak_angle is None else min(self.peak_angle, angle_f)
                if angle_f <= self.down_threshold:
                    self.reached_target_rom = True
                    self.state = "DOWN"
                elif angle_f >= self.up_threshold:
                    elapsed_s = (
                        (ts_f - self._rep_start_ts_ms) / 1000.0
                        if (ts_f is not None and self._rep_start_ts_ms is not None and ts_f >= self._rep_start_ts_ms)
                        else None
                    )
                    if self.reached_target_rom:
                        if self.min_rep_duration_s <= 0.0 or elapsed_s is None or elapsed_s >= self.min_rep_duration_s:
                            self.rep_count += 1
                            rep_completed = True
                    else:
                        excursion = self.up_threshold - (self.peak_angle if self.peak_angle is not None else angle_f)
                        if excursion >= self.effective_min_rom_delta:
                            self.incomplete_reps += 1
                            rep_rejected = True
                            feedback.append(
                                {
                                    "id": "incomplete_rom",
                                    "message": self.incomplete_rep_cue,
                                    "severity": "warning",
                                }
                            )
                    self.state = "UP"
                    self.reached_target_rom = False
                    self.peak_angle = None
                    self._rep_start_ts_ms = None

        elif self.mode == "extension":
            if self.state == "DOWN" and angle_f > (self.down_threshold + self.effective_hysteresis):
                self.state = "MOVING"
                self.reached_target_rom = False
                self.peak_angle = angle_f
                self._rep_start_ts_ms = ts_f

            if self.state in ("MOVING", "UP"):
                self.peak_angle = angle_f if self.peak_angle is None else max(self.peak_angle, angle_f)
                if angle_f >= self.up_threshold:
                    self.reached_target_rom = True
                    self.state = "UP"
                elif angle_f <= self.down_threshold:
                    elapsed_s = (
                        (ts_f - self._rep_start_ts_ms) / 1000.0
                        if (ts_f is not None and self._rep_start_ts_ms is not None and ts_f >= self._rep_start_ts_ms)
                        else None
                    )
                    if self.reached_target_rom:
                        if self.min_rep_duration_s <= 0.0 or elapsed_s is None or elapsed_s >= self.min_rep_duration_s:
                            self.rep_count += 1
                            rep_completed = True
                    else:
                        excursion = (self.peak_angle if self.peak_angle is not None else angle_f) - self.down_threshold
                        if excursion >= self.effective_min_rom_delta:
                            self.incomplete_reps += 1
                            rep_rejected = True
                            feedback.append(
                                {
                                    "id": "incomplete_rom",
                                    "message": self.incomplete_rep_cue,
                                    "severity": "warning",
                                }
                            )
                    self.state = "DOWN"
                    self.reached_target_rom = False
                    self.peak_angle = None
                    self._rep_start_ts_ms = None

        else:  # isometric
            lo, hi = self.hold_range
            in_band = (lo <= angle_f <= hi) and form_ok
            if in_band:
                if self.state == "HOLDING" and ts_f is not None and self._last_ts_ms is not None:
                    dt_s = max(0.0, (ts_f - self._last_ts_ms) / 1000.0)
                    self.hold_seconds += dt_s
                    holds_now = int(self.hold_seconds // self.hold_target_sec)
                    if holds_now > self._completed_holds:
                        self.rep_count += holds_now - self._completed_holds
                        self._completed_holds = holds_now
                        rep_completed = True
                self.state = "HOLDING"
            else:
                self.state = "REST" if (self.hold_seconds > 0.0 or self.state == "HOLDING") else "SETUP"
            if ts_f is not None:
                self._last_ts_ms = ts_f

        return {
            "rep_count": self.rep_count,
            "current_phase": self.state,
            "angle": round(angle_f, 2),
            "incomplete_reps": self.incomplete_reps,
            "rejected_incomplete": self.incomplete_reps,
            "rom_progress": round(self._compute_rom_progress(angle_f), 3),
            "hold_seconds": round(self.hold_seconds, 2),
            "rep_completed": rep_completed,
            "rep_rejected": rep_rejected,
            "form_feedback": feedback,
        }


class OneEuroFilter:
    """Adaptive low-pass filter for real-time noisy joint angle streams."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev_ms: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev_ms = None

    def filter(self, value: float, timestamp_ms: float | None = None) -> float:
        if not math.isfinite(value):
            return self._x_prev if self._x_prev is not None else 0.0
        ts_f = _sanitize_timestamp_ms(timestamp_ms)
        if self._x_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev_ms = ts_f
            return value

        if ts_f is not None and self._t_prev_ms is not None:
            dt = max(1e-3, min((ts_f - self._t_prev_ms) / 1000.0, 1.0))
        else:
            dt = 1.0 / 30.0
        if ts_f is not None:
            self._t_prev_ms = ts_f

        dx = (value - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class EMAFilter:
    """Simple Exponential Moving Average filter."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = max(0.01, min(1.0, float(alpha)))
        self._prev: float | None = None

    def reset(self) -> None:
        self._prev = None

    def filter(self, value: float, timestamp_ms: float | None = None) -> float:  # noqa: ARG002
        if not math.isfinite(value):
            return self._prev if self._prev is not None else 0.0
        if self._prev is None:
            self._prev = value
            return value
        self._prev = self.alpha * value + (1.0 - self.alpha) * self._prev
        return self._prev


def load_rom_rules(rules_path: str | Path | None = None) -> dict[str, Any]:
    """Load and cache exercise ROM rules JSON."""
    path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
    key = str(path.resolve())
    with _rules_cache_lock:
        if key not in _rules_cache:
            with path.open("r", encoding="utf-8") as fh:
                _rules_cache[key] = json.load(fh)
        return _rules_cache[key]


def _clean_exercise_token(raw: str) -> str:
    s = raw.strip().lower()
    for ch in ("-", "/", " "):
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def resolve_exercise_id(
    exercise_id: str | None,
    rules: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Resolve raw exercise ID/alias to canonical rule key plus whether a specific rule matched."""
    rules = rules or load_rom_rules()
    exercises = rules.get("exercises", {})
    aliases = rules.get("aliases", {})

    if not exercise_id or not isinstance(exercise_id, str):
        return ("generic", False)

    raw_lower = exercise_id.strip().lower()
    cleaned = _clean_exercise_token(exercise_id)
    if not cleaned:
        return ("generic", False)

    for candidate in (raw_lower, cleaned):
        if candidate in exercises:
            return (candidate, candidate != "generic")
        if candidate in aliases and aliases[candidate] in exercises:
            target = aliases[candidate]
            return (target, target != "generic")

    stripped = cleaned
    for prefix in ("repdb_", "free_"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix):]
            break

    for candidate in (stripped, stripped.removesuffix("_hold")):
        if candidate in exercises:
            return (candidate, candidate != "generic")
        if candidate in aliases and aliases[candidate] in exercises:
            target = aliases[candidate]
            return (target, target != "generic")

    for eq_prefix in ("barbell_", "dumbbell_", "db_", "bodyweight_", "kettlebell_", "cable_", "banded_"):
        if stripped.startswith(eq_prefix):
            sub = stripped[len(eq_prefix):]
            if sub in exercises:
                return (sub, sub != "generic")
            if sub in aliases and aliases[sub] in exercises:
                target = aliases[sub]
                return (target, target != "generic")

    for tokens, target in _KEYWORD_FALLBACKS:
        if any(tok in stripped for tok in tokens) and target in exercises:
            return (target, True)

    return ("generic", False)


def normalize_exercise_id(
    exercise_id: str | None,
    rules: dict[str, Any] | None = None,
) -> str:
    """Normalize exercise ID/alias to canonical rule key in exercise_rom_rules.json."""
    canonical, _ = resolve_exercise_id(exercise_id, rules)
    return canonical


def _build_fsm_from_rule(canonical_id: str, rule: dict[str, Any]) -> RepCounterFSM:
    mode = rule.get("mode", "rep_flexion")
    thresholds = rule.get("thresholds", {})
    cue = rule.get("incomplete_rep_cue", "Complete full range of motion")

    if mode == "isometric":
        lo = float(thresholds.get("hold_min_angle", 160.0))
        hi = float(thresholds.get("hold_max_angle", 185.0))
        target_sec = float(thresholds.get("target_hold_sec", 30.0))
        return RepCounterFSM(
            down_threshold=lo,
            up_threshold=hi,
            mode="isometric",
            hold_target_sec=target_sec,
            hold_range=(lo, hi),
            incomplete_rep_cue=cue,
            exercise_id=canonical_id,
        )

    start_angle = float(thresholds.get("start_angle", 155.0))
    target_angle = float(thresholds.get("target_angle", 100.0))
    hyst = float(thresholds.get("entry_hysteresis", 12.0))
    min_delta = float(thresholds.get("min_rom_delta", 20.0))
    min_dur = float(thresholds.get("min_rep_duration_sec", 0.0))

    if mode in ("extension", "rep_extension"):
        return RepCounterFSM(
            down_threshold=start_angle,
            up_threshold=target_angle,
            mode="extension",
            hysteresis_margin=hyst,
            min_rom_delta=min_delta,
            min_rep_duration_s=min_dur,
            incomplete_rep_cue=cue,
            exercise_id=canonical_id,
        )

    return RepCounterFSM(
        down_threshold=target_angle,
        up_threshold=start_angle,
        mode="flexion",
        hysteresis_margin=hyst,
        min_rom_delta=min_delta,
        min_rep_duration_s=min_dur,
        incomplete_rep_cue=cue,
        exercise_id=canonical_id,
    )


def _decode_image_bytes(raw: bytes | bytearray | memoryview) -> tuple[np.ndarray | None, str | None]:
    if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) == 0:
        return (None, "empty_image_bytes")
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size == 0:
        return (None, "empty_image_bytes")
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        return (None, f"cv2_decode_error: {exc}")
    if img is None or img.size == 0:
        return (None, "invalid_image_bytes")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3 or img.shape[2] != 3:
        return (None, "unsupported_image_channels")
    return (img, None)


def _decode_base64_image(b64_str: str) -> tuple[np.ndarray | None, str | None]:
    if not isinstance(b64_str, str) or not b64_str.strip():
        return (None, "empty_base64")
    cleaned = b64_str.strip()
    if cleaned.lower().startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1].strip()
    if not cleaned:
        return (None, "empty_base64")
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except Exception as exc:  # noqa: BLE001
        return (None, f"invalid_base64: {exc}")
    return _decode_image_bytes(raw)


def _to_rgb_contiguous(frame: np.ndarray, color_space: str = "BGR") -> tuple[np.ndarray | None, str | None]:
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim not in (2, 3):
        return (None, "invalid_frame")
    if np.issubdtype(frame.dtype, np.floating):
        finite = frame[np.isfinite(frame)]
        is_unit_range = (
            finite.size > 0 and float(np.min(finite)) >= 0.0 and float(np.max(finite)) <= 1.0
        )
        clean = np.nan_to_num(
            frame,
            nan=0.0,
            posinf=1.0 if is_unit_range else 255.0,
            neginf=0.0,
        )
        if is_unit_range:
            clean = clean * 255.0
        frame = np.clip(clean, 0.0, 255.0).astype(np.uint8)
    elif frame.dtype == np.uint16:
        frame = np.clip(frame.astype(np.float32) / 257.0, 0.0, 255.0).astype(np.uint8)
    elif frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    elif frame.shape[2] == 4:
        code = cv2.COLOR_RGBA2RGB if color_space.upper() == "RGB" else cv2.COLOR_BGRA2RGB
        rgb = cv2.cvtColor(frame, code)
    elif frame.shape[2] == 3:
        rgb = frame if color_space.upper() == "RGB" else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        return (None, "unsupported_frame_channels")
    return (np.ascontiguousarray(rgb, dtype=np.uint8), None)


def _parse_single_landmark(item: Any) -> LandmarkPoint | None:
    if item is None:
        return None
    try:
        if hasattr(item, "x") and hasattr(item, "y"):
            x = float(item.x)
            y = float(item.y)
            z = float(getattr(item, "z", 0.0) or 0.0)
            vis = getattr(item, "visibility", 1.0)
            pres = getattr(item, "presence", 1.0)
            vis_f = 1.0 if vis is None else float(vis)
            pres_f = 1.0 if pres is None else float(pres)
        elif isinstance(item, dict):
            x = float(item["x"])
            y = float(item["y"])
            z = float(item.get("z", 0.0) or 0.0)
            vis_f = float(item.get("visibility", 1.0) if item.get("visibility", 1.0) is not None else 1.0)
            pres_f = float(item.get("presence", 1.0) if item.get("presence", 1.0) is not None else 1.0)
        elif isinstance(item, (tuple, list)):
            if len(item) < 2:
                return None
            x = float(item[0])
            y = float(item[1])
            z = float(item[2]) if len(item) >= 3 and item[2] is not None else 0.0
            vis_f = float(item[3]) if len(item) >= 4 and item[3] is not None else 1.0
            pres_f = float(item[4]) if len(item) >= 5 and item[4] is not None else 1.0
        else:
            return None
    except (KeyError, IndexError, TypeError, ValueError):
        return None

    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    if not math.isfinite(vis_f):
        vis_f = 1.0
    if not math.isfinite(pres_f):
        pres_f = 1.0
    return LandmarkPoint(x=x, y=y, z=z, visibility=vis_f, presence=pres_f)


def _normalize_landmark_map(
    raw_landmarks: Any,
    name_to_idx: dict[str, int],
) -> dict[int, LandmarkPoint]:
    if raw_landmarks is None:
        return {}
    out: dict[int, LandmarkPoint] = {}
    if isinstance(raw_landmarks, dict):
        for k, v in raw_landmarks.items():
            idx: int | None = None
            if isinstance(k, int):
                idx = k
            elif isinstance(k, str):
                if k.isdigit():
                    idx = int(k)
                elif k.lower() in name_to_idx:
                    idx = name_to_idx[k.lower()]
            if idx is not None and 0 <= idx < 33:
                pt = _parse_single_landmark(v)
                if pt is not None:
                    out[idx] = pt
        return out

    if isinstance(raw_landmarks, (list, tuple)):
        # Handle batched MediaPipe output [[Landmark...]] if accidentally passed
        if len(raw_landmarks) == 1 and isinstance(raw_landmarks[0], (list, tuple)) and len(raw_landmarks[0]) >= 10:
            raw_landmarks = raw_landmarks[0]
        for idx, item in enumerate(raw_landmarks[:33]):
            pt = _parse_single_landmark(item)
            if pt is not None:
                out[idx] = pt
    return out


def _triplet_angle_vis(
    pts: dict[int, LandmarkPoint],
    triplet: list[int] | tuple[int, int, int],
) -> tuple[float | None, float]:
    if len(triplet) != 3:
        return (None, 0.0)
    i, j, k = triplet
    if i not in pts or j not in pts or k not in pts:
        return (None, 0.0)
    pa, pb, pc = pts[i], pts[j], pts[k]
    min_vis = min(pa.visibility, pb.visibility, pc.visibility)
    min_pres = min(pa.presence, pb.presence, pc.presence)
    eff_vis = min(min_vis, min_pres)
    angle = calculate_angle_3d(pa, pb, pc)
    return (angle, round(eff_vis, 3))


def _select_bilateral_angle(
    pts: dict[int, LandmarkPoint],
    left_triplet: list[int] | None,
    right_triplet: list[int] | None,
    *,
    strategy: str,
    mode: str,
    min_visibility: float,
) -> dict[str, Any]:
    l_ang, l_vis = _triplet_angle_vis(pts, left_triplet) if left_triplet else (None, 0.0)
    r_ang, r_vis = _triplet_angle_vis(pts, right_triplet) if right_triplet else (None, 0.0)

    l_ok = l_ang is not None and l_vis >= min_visibility
    r_ok = r_ang is not None and r_vis >= min_visibility

    selected_side: str | None = None
    primary_angle: float | None = None
    confidence_ok = l_ok or r_ok

    if l_ok and r_ok:
        assert l_ang is not None and r_ang is not None
        if strategy == "mean_visible":
            primary_angle = round((l_ang + r_ang) / 2.0, 2)
            selected_side = "both_mean"
        elif strategy == "min_visible":
            if l_ang <= r_ang:
                primary_angle, selected_side = l_ang, "left"
            else:
                primary_angle, selected_side = r_ang, "right"
        elif strategy == "max_visible":
            if l_ang >= r_ang:
                primary_angle, selected_side = l_ang, "left"
            else:
                primary_angle, selected_side = r_ang, "right"
        elif strategy == "bilateral_alternating":
            if mode in ("extension", "rep_extension"):
                if l_ang >= r_ang:
                    primary_angle, selected_side = l_ang, "left"
                else:
                    primary_angle, selected_side = r_ang, "right"
            else:
                if l_ang <= r_ang:
                    primary_angle, selected_side = l_ang, "left"
                else:
                    primary_angle, selected_side = r_ang, "right"
        else:  # best_visible
            if l_vis >= r_vis:
                primary_angle, selected_side = l_ang, "left"
            else:
                primary_angle, selected_side = r_ang, "right"
    elif l_ok:
        primary_angle, selected_side = l_ang, "left"
    elif r_ok:
        primary_angle, selected_side = r_ang, "right"
    else:
        # Neither side passes min_visibility; report highest-visibility raw estimate with confidence_ok=False
        if l_ang is not None and (r_ang is None or l_vis >= r_vis):
            primary_angle, selected_side = l_ang, "left_low_vis"
        elif r_ang is not None:
            primary_angle, selected_side = r_ang, "right_low_vis"

    return {
        "primary_angle": primary_angle,
        "selected_side": selected_side,
        "confidence_ok": confidence_ok,
        "left_angle": l_ang,
        "right_angle": r_ang,
        "left_visibility": l_vis,
        "right_visibility": r_vis,
        "left_ok": l_ok,
        "right_ok": r_ok,
    }


def _compute_biomechanical_metrics(
    pts: dict[int, LandmarkPoint],
    primary_res: dict[str, Any],
    secondary_angles: dict[str, float],
    min_vis: float = 0.5,
) -> dict[str, float]:
    """Compute scale-invariant 3D biomechanical metrics for declarative form evaluation."""
    metrics: dict[str, float] = {}
    if primary_res["primary_angle"] is not None:
        metrics["primary_angle"] = float(primary_res["primary_angle"])

    if primary_res["left_ok"] and primary_res["right_ok"]:
        l_a = primary_res["left_angle"]
        r_a = primary_res["right_angle"]
        if l_a is not None and r_a is not None:
            metrics["bilateral_asymmetry"] = round(abs(l_a - r_a), 2)

    # Knee valgus ratio: knee_dist / ankle_dist
    if all(idx in pts and pts[idx].visibility >= min_vis for idx in (25, 26, 27, 28)):
        knee_dist = _dist_3d(pts[25], pts[26])
        ankle_dist = _dist_3d(pts[27], pts[28])
        if ankle_dist > 1e-4:
            metrics["knee_valgus_ratio"] = round(knee_dist / ankle_dist, 3)

    # Stance width ratio: ankle_dist / hip_dist
    if all(idx in pts and pts[idx].visibility >= min_vis for idx in (23, 24, 27, 28)):
        ankle_dist = _dist_3d(pts[27], pts[28])
        hip_dist = _dist_3d(pts[23], pts[24])
        if hip_dist > 1e-4:
            metrics["stance_width_ratio"] = round(ankle_dist / hip_dist, 3)

    # Torso vertical inclination (0 deg = upright, 90 deg = horizontal)
    # In MediaPipe coordinates, Y is downward so upright mid_hip -> mid_shoulder has dy < 0.
    torso_vec: tuple[float, float, float] | None = None
    torso_len = 0.0
    if all(idx in pts and pts[idx].visibility >= min_vis for idx in (11, 12, 23, 24)):
        sh_mid = LandmarkPoint(
            (pts[11].x + pts[12].x) * 0.5,
            (pts[11].y + pts[12].y) * 0.5,
            (pts[11].z + pts[12].z) * 0.5,
        )
        hip_mid = LandmarkPoint(
            (pts[23].x + pts[24].x) * 0.5,
            (pts[23].y + pts[24].y) * 0.5,
            (pts[23].z + pts[24].z) * 0.5,
        )
        torso_vec = (sh_mid.x - hip_mid.x, sh_mid.y - hip_mid.y, sh_mid.z - hip_mid.z)
    else:
        for sh_i, hip_i in ((11, 23), (12, 24)):
            if sh_i in pts and hip_i in pts and pts[sh_i].visibility >= min_vis and pts[hip_i].visibility >= min_vis:
                torso_vec = (pts[sh_i].x - pts[hip_i].x, pts[sh_i].y - pts[hip_i].y, pts[sh_i].z - pts[hip_i].z)
                break
    if torso_vec is not None:
        torso_len = math.sqrt(sum(v * v for v in torso_vec))
        if torso_len > 1e-4:
            cos_up = max(-1.0, min(1.0, -torso_vec[1] / torso_len))
            metrics["torso_vertical_deg"] = round(math.degrees(math.acos(cos_up)), 2)

    # Wrist height asymmetry normalized by torso length
    if all(idx in pts and pts[idx].visibility >= min_vis for idx in (15, 16)) and torso_len > 1e-4:
        metrics["wrist_height_asymmetry"] = round(abs(pts[15].y - pts[16].y) / torso_len, 3)

    # Signed hip sag offset relative to shoulder-ankle line (positive = sagging toward floor, negative = piked high)
    best_side_pts: tuple[LandmarkPoint, LandmarkPoint, LandmarkPoint] | None = None
    best_side_vis = -1.0
    for sh_i, hip_i, ank_i in ((11, 23, 27), (12, 24, 28)):
        if sh_i in pts and hip_i in pts and ank_i in pts:
            vis = min(pts[sh_i].visibility, pts[hip_i].visibility, pts[ank_i].visibility)
            if vis >= min_vis and vis > best_side_vis:
                best_side_vis = vis
                best_side_pts = (pts[sh_i], pts[hip_i], pts[ank_i])
    if best_side_pts is not None:
        sh, hip, ank = best_side_pts
        body_dx, body_dy, body_dz = ank.x - sh.x, ank.y - sh.y, ank.z - sh.z
        body_len_sq = body_dx * body_dx + body_dy * body_dy + body_dz * body_dz
        body_len = math.sqrt(body_len_sq)
        if body_len > 1e-4:
            proj = (
                (hip.x - sh.x) * body_dx + (hip.y - sh.y) * body_dy + (hip.z - sh.z) * body_dz
            ) / body_len_sq
            proj = max(0.0, min(1.0, proj))
            expected_hip_y = sh.y + proj * body_dy
            metrics["hip_sag_offset"] = round((hip.y - expected_hip_y) / body_len, 3)

    # Map secondary angles cleanly
    for key, val in secondary_angles.items():
        if key in ("elbow_flare", "shoulder_swing"):
            metrics["elbow_flare_angle"] = val
        elif key in ("elbow_angle", "elbow_extension"):
            metrics["secondary_elbow_angle"] = val
        elif key in ("knee_flexion", "knee_extension"):
            metrics["secondary_knee_angle"] = val
        elif key in ("hip_hinge", "hip_flexion"):
            metrics["secondary_hip_angle"] = val
        elif key == "body_line":
            metrics["body_line_angle"] = val

    return metrics


def _compare_metric(lhs: float, op: str, rhs: float) -> bool:
    if op == "lt":
        return lhs < rhs
    if op == "le":
        return lhs <= rhs
    if op == "gt":
        return lhs > rhs
    if op == "ge":
        return lhs >= rhs
    return False


def _evaluate_form_checks(
    form_checks: list[dict[str, Any]],
    metrics: dict[str, float],
) -> list[dict[str, str]]:
    """Declaratively evaluate biomechanical form checks without eval()."""
    cues: list[dict[str, str]] = []
    for chk in form_checks:
        cond = chk.get("condition")
        if isinstance(cond, dict):
            cm = cond.get("metric", "")
            if cm not in metrics:
                continue
            if not _compare_metric(metrics[cm], cond.get("op", ""), float(cond.get("threshold", 0.0))):
                continue

        metric_name = chk.get("metric", "")
        if metric_name not in metrics:
            continue
        if _compare_metric(metrics[metric_name], chk.get("op", ""), float(chk.get("threshold", 0.0))):
            cues.append(
                {
                    "id": str(chk.get("id", metric_name)),
                    "message": str(chk.get("message", "")),
                    "severity": str(chk.get("severity", "warning")),
                }
            )
    return cues


def _export_key_landmarks(pts: dict[int, LandmarkPoint]) -> dict[str, dict[str, float]]:
    exported: dict[str, dict[str, float]] = {}
    for name, idx in _KEYPOINT_EXPORT_INDICES.items():
        if idx in pts:
            p = pts[idx]
            exported[name] = {
                "x": round(p.x, 4),
                "y": round(p.y, 4),
                "z": round(p.z, 4),
                "visibility": round(p.visibility, 3),
            }
    return exported


class PoseSession:
    """Per-session stateful rep counter, temporal filters, and optional VIDEO landmarker."""

    def __init__(
        self,
        session_id: str,
        exercise_id: str,
        rule: dict[str, Any],
        *,
        smoothing: str = "one_euro",
        use_video_mode: bool = False,
    ) -> None:
        self.session_id = session_id
        self.exercise_id = exercise_id
        self.rule = rule
        self.smoothing = smoothing
        self.use_video_mode = use_video_mode
        self.fsm = _build_fsm_from_rule(exercise_id, rule)
        self.side_strategy = rule.get("side_strategy", "best_visible")
        self.left_fsm = _build_fsm_from_rule(exercise_id, rule) if self.side_strategy == "bilateral_alternating" else None
        self.right_fsm = _build_fsm_from_rule(exercise_id, rule) if self.side_strategy == "bilateral_alternating" else None
        self.filters: dict[str, OneEuroFilter | EMAFilter] = {}
        self.video_landmarker: mp_vision.PoseLandmarker | None = None
        self.last_timestamp_ms: int = 0
        self.closed: bool = False
        self._bilateral_rep_count: int = 0
        self._bilateral_incomplete_reps: int = 0
        self._sync_peak_active: bool = False
        self._sync_partner_side: str | None = None
        self._sync_shallow_active: bool = False
        self._sync_shallow_partner_side: str | None = None
        self.lock = threading.RLock()

    def get_filter(self, name: str) -> OneEuroFilter | EMAFilter | None:
        if self.smoothing == "none":
            return None
        if name not in self.filters:
            if self.smoothing == "ema":
                alpha = float(self.rule.get("smoothing_alpha", 0.35))
                self.filters[name] = EMAFilter(alpha=alpha)
            else:
                self.filters[name] = OneEuroFilter()
        return self.filters[name]

    def next_timestamp_ms(self, timestamp_ms: int | float | None) -> int:
        ts_clean = _sanitize_timestamp_ms(timestamp_ms)
        if ts_clean is None:
            candidate = int(time.monotonic() * 1000)
        else:
            candidate = int(ts_clean)
        if candidate <= self.last_timestamp_ms:
            candidate = self.last_timestamp_ms + 1
        self.last_timestamp_ms = candidate
        return candidate

    def update_bilateral_alternating(
        self,
        left_angle: float | None,
        right_angle: float | None,
        left_ok: bool,
        right_ok: bool,
        timestamp_ms: float | None,
    ) -> tuple[int, bool, int, bool, list[dict[str, str]]]:
        """Update per-arm FSMs and reconcile overlapping vs synchronous alternating reps & shallow attempts."""
        if self.left_fsm is None or self.right_fsm is None:
            return (self.fsm.rep_count, False, self.fsm.incomplete_reps, False, [])

        l_completed = False
        r_completed = False
        l_rejected = False
        r_rejected = False
        l_feedback: list[dict[str, str]] = []
        r_feedback: list[dict[str, str]] = []
        if left_ok and left_angle is not None:
            l_out = self.left_fsm.update(left_angle, timestamp_ms=timestamp_ms)
            l_completed = bool(l_out["rep_completed"])
            l_rejected = bool(l_out["rep_rejected"])
            l_feedback = list(l_out.get("form_feedback", []))
        if right_ok and right_angle is not None:
            r_out = self.right_fsm.update(right_angle, timestamp_ms=timestamp_ms)
            r_completed = bool(r_out["rep_completed"])
            r_rejected = bool(r_out["rep_rejected"])
            r_feedback = list(r_out.get("form_feedback", []))

        def _in_target_zone(fsm: RepCounterFSM, ang: float | None, ok: bool) -> bool:
            if not ok or ang is None or not fsm.reached_target_rom:
                return False
            if fsm.mode == "extension":
                return ang >= fsm.up_threshold
            return ang <= fsm.down_threshold

        l_in_target = _in_target_zone(self.left_fsm, left_angle, left_ok)
        r_in_target = _in_target_zone(self.right_fsm, right_angle, right_ok)

        prev_reps = self._bilateral_rep_count

        if l_completed and r_completed:
            if self._sync_peak_active or (
                left_angle is not None
                and right_angle is not None
                and abs(left_angle - right_angle) <= 25.0
            ):
                self._bilateral_rep_count += 1
            else:
                self._bilateral_rep_count += 2
            self._sync_peak_active = False
            self._sync_partner_side = None
        elif l_completed:
            if self._sync_partner_side == "left":
                self._sync_partner_side = None
            elif self._sync_peak_active:
                self._bilateral_rep_count += 1
                self._sync_peak_active = False
                self._sync_partner_side = "right" if self.right_fsm.reached_target_rom else None
            else:
                self._bilateral_rep_count += 1
        elif r_completed:
            if self._sync_partner_side == "right":
                self._sync_partner_side = None
            elif self._sync_peak_active:
                self._bilateral_rep_count += 1
                self._sync_peak_active = False
                self._sync_partner_side = "left" if self.left_fsm.reached_target_rom else None
            else:
                self._bilateral_rep_count += 1

        if self._sync_partner_side == "left" and not self.left_fsm.reached_target_rom:
            self._sync_partner_side = None
        elif self._sync_partner_side == "right" and not self.right_fsm.reached_target_rom:
            self._sync_partner_side = None

        if l_in_target and r_in_target:
            self._sync_peak_active = True
        elif not (self.left_fsm.reached_target_rom and self.right_fsm.reached_target_rom):
            self._sync_peak_active = False

        prev_incomplete = self._bilateral_incomplete_reps
        b_feedback: list[dict[str, str]] = []

        if l_rejected and r_rejected:
            if self._sync_shallow_active or (
                left_angle is not None
                and right_angle is not None
                and abs(left_angle - right_angle) <= 25.0
            ):
                self._bilateral_incomplete_reps += 1
            else:
                self._bilateral_incomplete_reps += 2
            self._sync_shallow_active = False
            self._sync_shallow_partner_side = None
            b_feedback = list(l_feedback or r_feedback)
        elif l_rejected:
            if self._sync_shallow_partner_side == "left":
                self._sync_shallow_partner_side = None
            elif self._sync_shallow_active:
                self._bilateral_incomplete_reps += 1
                self._sync_shallow_active = False
                self._sync_shallow_partner_side = (
                    "right"
                    if (self.right_fsm.state == "MOVING" and not self.right_fsm.reached_target_rom)
                    else None
                )
                b_feedback = list(l_feedback)
            else:
                self._bilateral_incomplete_reps += 1
                b_feedback = list(l_feedback)
        elif r_rejected:
            if self._sync_shallow_partner_side == "right":
                self._sync_shallow_partner_side = None
            elif self._sync_shallow_active:
                self._bilateral_incomplete_reps += 1
                self._sync_shallow_active = False
                self._sync_shallow_partner_side = (
                    "left"
                    if (self.left_fsm.state == "MOVING" and not self.left_fsm.reached_target_rom)
                    else None
                )
                b_feedback = list(r_feedback)
            else:
                self._bilateral_incomplete_reps += 1
                b_feedback = list(r_feedback)

        if self._sync_shallow_partner_side == "left" and (
            self.left_fsm.state != "MOVING" or self.left_fsm.reached_target_rom
        ):
            self._sync_shallow_partner_side = None
        elif self._sync_shallow_partner_side == "right" and (
            self.right_fsm.state != "MOVING" or self.right_fsm.reached_target_rom
        ):
            self._sync_shallow_partner_side = None

        l_shallow_moving = self.left_fsm.state == "MOVING" and not self.left_fsm.reached_target_rom
        r_shallow_moving = self.right_fsm.state == "MOVING" and not self.right_fsm.reached_target_rom
        if (
            left_ok
            and right_ok
            and left_angle is not None
            and right_angle is not None
            and l_shallow_moving
            and r_shallow_moving
            and abs(left_angle - right_angle) <= 25.0
        ):
            self._sync_shallow_active = True
        elif not (l_shallow_moving and r_shallow_moving):
            self._sync_shallow_active = False

        b_rejected = self._bilateral_incomplete_reps > prev_incomplete
        if b_rejected and not b_feedback:
            b_feedback = [
                {
                    "id": "incomplete_rom",
                    "message": self.fsm.incomplete_rep_cue,
                    "severity": "warning",
                }
            ]
        elif not b_rejected:
            b_feedback = []

        return (
            self._bilateral_rep_count,
            self._bilateral_rep_count > prev_reps,
            self._bilateral_incomplete_reps,
            b_rejected,
            b_feedback,
        )

    def reset(self, exercise_id: str | None = None, rule: dict[str, Any] | None = None) -> None:
        with self.lock:
            if exercise_id is not None and rule is not None:
                self.exercise_id = exercise_id
                self.rule = rule
                self.side_strategy = rule.get("side_strategy", "best_visible")
            self.fsm = _build_fsm_from_rule(self.exercise_id, self.rule)
            self.left_fsm = (
                _build_fsm_from_rule(self.exercise_id, self.rule)
                if self.side_strategy == "bilateral_alternating"
                else None
            )
            self.right_fsm = (
                _build_fsm_from_rule(self.exercise_id, self.rule)
                if self.side_strategy == "bilateral_alternating"
                else None
            )
            self._bilateral_rep_count = 0
            self._bilateral_incomplete_reps = 0
            self._sync_peak_active = False
            self._sync_partner_side = None
            self._sync_shallow_active = False
            self._sync_shallow_partner_side = None
            self.filters.clear()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.video_landmarker is not None:
                try:
                    self.video_landmarker.close()
                except Exception:  # noqa: BLE001
                    pass
                self.video_landmarker = None


class PoseSessionManager:
    """Bounded LRU manager for stateful PoseSession objects."""

    def __init__(self, max_sessions: int = 128) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self._sessions: OrderedDict[str, PoseSession] = OrderedDict()
        self._lock = threading.RLock()

    def get_or_create(
        self,
        session_id: str,
        exercise_id: str,
        rule: dict[str, Any],
        *,
        smoothing: str = "one_euro",
        use_video_mode: bool = False,
    ) -> PoseSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._sessions.move_to_end(session_id)
                if use_video_mode and not session.use_video_mode:
                    with session.lock:
                        session.use_video_mode = True
                if session.exercise_id != exercise_id:
                    session.reset(exercise_id=exercise_id, rule=rule)
                return session

            while len(self._sessions) >= self.max_sessions:
                _, evicted = self._sessions.popitem(last=False)
                evicted.close()

            session = PoseSession(
                session_id=session_id,
                exercise_id=exercise_id,
                rule=rule,
                smoothing=smoothing,
                use_video_mode=use_video_mode,
            )
            self._sessions[session_id] = session
            return session

    def get(self, session_id: str) -> PoseSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def reset_session(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.reset()
            return True

    def close_session(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is None:
                return False
            session.close()
            return True

    def close_all(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.close()
            self._sessions.clear()


class PoseProcessor:
    """Thread-safe MediaPipe PoseLandmarker processor with 3D ROM evaluation and rep counting."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        fallback_model_path: str | Path | None = None,
        rules_path: str | Path | None = None,
        *,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        smoothing: str = "one_euro",
        max_sessions: int = 128,
    ) -> None:
        self.primary_model_path = Path(model_path) if model_path is not None else DEFAULT_FULL_MODEL_PATH
        self.fallback_model_path = (
            Path(fallback_model_path) if fallback_model_path is not None else DEFAULT_LITE_MODEL_PATH
        )
        self.rules_path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
        self.rules = load_rom_rules(self.rules_path)
        self.min_pose_detection_confidence = float(min_pose_detection_confidence)
        self.min_pose_presence_confidence = float(min_pose_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.smoothing = smoothing

        self._image_lock = threading.RLock()
        self._image_landmarker: mp_vision.PoseLandmarker | None = None
        self.active_model_path: Path | None = None
        self.model_variant: str = "unloaded"
        self.sessions = PoseSessionManager(max_sessions=max_sessions)

    def _create_landmarker(self, running_mode: mp_vision.RunningMode) -> mp_vision.PoseLandmarker:
        candidates = [self.primary_model_path]
        if self.fallback_model_path != self.primary_model_path:
            candidates.append(self.fallback_model_path)

        last_err: Exception | None = None
        for idx, cand in enumerate(candidates):
            if not cand.exists() or not cand.is_file():
                last_err = FileNotFoundError(f"PoseLandmarker model not found: {cand}")
                logger.warning("PoseLandmarker model missing at %s; trying fallback if available.", cand)
                continue
            try:
                opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(cand)),
                    running_mode=running_mode,
                    num_poses=1,
                    min_pose_detection_confidence=self.min_pose_detection_confidence,
                    min_pose_presence_confidence=self.min_pose_presence_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                lm = mp_vision.PoseLandmarker.create_from_options(opts)
                self.active_model_path = cand
                name_l = cand.name.lower()
                if "full" in name_l:
                    self.model_variant = "full"
                elif "lite" in name_l:
                    self.model_variant = "lite"
                else:
                    self.model_variant = "custom"
                if idx > 0:
                    logger.warning("Fell back to secondary PoseLandmarker model: %s", cand)
                return lm
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning("Failed to load PoseLandmarker %s: %s", cand, exc)

        raise RuntimeError(f"Unable to load any PoseLandmarker model: {last_err}")

    def _get_image_landmarker(self) -> mp_vision.PoseLandmarker:
        with self._image_lock:
            if self._image_landmarker is None:
                self._image_landmarker = self._create_landmarker(mp_vision.RunningMode.IMAGE)
            return self._image_landmarker

    def _detect_rgb(
        self,
        rgb: np.ndarray,
        session: PoseSession | None = None,
        timestamp_ms: int | float | None = None,
    ) -> tuple[Any, float | None]:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if session is not None and session.use_video_mode:
            with session.lock:
                if not session.closed:
                    if session.video_landmarker is None:
                        lm = self._create_landmarker(mp_vision.RunningMode.VIDEO)
                        if session.closed:
                            try:
                                lm.close()
                            except Exception:  # noqa: BLE001
                                pass
                        else:
                            session.video_landmarker = lm
                    if session.video_landmarker is not None and not session.closed:
                        ts_ms = session.next_timestamp_ms(timestamp_ms)
                        return (session.video_landmarker.detect_for_video(mp_img, ts_ms), float(ts_ms))

        with self._image_lock:
            lm = self._get_image_landmarker()
            return (lm.detect(mp_img), _sanitize_timestamp_ms(timestamp_ms))

    def _empty_result(
        self,
        exercise_id: str,
        canonical_id: str,
        supported: bool,
        rule: dict[str, Any],
        session: PoseSession | None,
        error: str | None = None,
        *,
        pause_isometric: bool = True,
    ) -> dict[str, Any]:
        mode = rule.get("mode", "rep_flexion")
        if session is not None:
            if pause_isometric:
                session.fsm.pause_hold()
            rep_count = session.fsm.rep_count
            incomplete = session.fsm.incomplete_reps
            phase = session.fsm.state
            hold_sec = round(session.fsm.hold_seconds, 2)
        else:
            rep_count = 0
            incomplete = 0
            phase = _build_fsm_from_rule(canonical_id, rule).state
            hold_sec = 0.0

        return {
            "pose_detected": False,
            "exercise_id": canonical_id,
            "raw_exercise_id": exercise_id,
            "supported_rom_rule": supported,
            "mode": mode,
            "coordinate_space": None,
            "model_variant": self.model_variant,
            "primary_angle": None,
            "raw_primary_angle": None,
            "angle": None,
            "angles": {},
            "selected_side": None,
            "side_angles": {},
            "visibility": {},
            "confidence_ok": False,
            "rep_count": rep_count,
            "incomplete_reps": incomplete,
            "rejected_incomplete": incomplete,
            "current_phase": phase,
            "rom_progress": 0.0,
            "hold_seconds": hold_sec,
            "rep_completed": False,
            "rep_rejected": False,
            "form_feedback": [],
            "form_score": 0,
            "biomechanics": {},
            "landmarks_3d": None,
            "error": error,
        }

    def _evaluate_points(
        self,
        pts: dict[int, LandmarkPoint],
        coordinate_space: str,
        raw_exercise_id: str,
        canonical_id: str,
        supported: bool,
        rule: dict[str, Any],
        session: PoseSession | None,
        timestamp_ms: int | float | None,
    ) -> dict[str, Any]:
        if not pts:
            return self._empty_result(
                raw_exercise_id, canonical_id, supported, rule, session, error="no_valid_landmarks"
            )

        mode = rule.get("mode", "rep_flexion")
        strategy = rule.get("side_strategy", "best_visible")
        p_spec = rule.get("primary_angle", {})
        min_vis = float(p_spec.get("min_visibility", 0.5))
        p_name = str(p_spec.get("name", "primary"))

        primary_res = _select_bilateral_angle(
            pts,
            p_spec.get("left"),
            p_spec.get("right"),
            strategy=strategy,
            mode=mode,
            min_visibility=min_vis,
        )
        raw_primary = primary_res["primary_angle"]
        if raw_primary is None:
            return self._empty_result(
                raw_exercise_id, canonical_id, supported, rule, session, error="missing_primary_joints"
            )

        # Apply temporal smoothing only on stateful sessions
        ts_eval = _sanitize_timestamp_ms(timestamp_ms)
        smoothed_primary = raw_primary
        left_angle_eval = primary_res["left_angle"]
        right_angle_eval = primary_res["right_angle"]
        if session is not None:
            flt = session.get_filter("primary")
            if flt is not None:
                smoothed_primary = round(flt.filter(raw_primary, ts_eval), 2)
            if left_angle_eval is not None:
                l_flt = session.get_filter("left_primary")
                if l_flt is not None:
                    left_angle_eval = round(l_flt.filter(left_angle_eval, ts_eval), 2)
            if right_angle_eval is not None:
                r_flt = session.get_filter("right_primary")
                if r_flt is not None:
                    right_angle_eval = round(r_flt.filter(right_angle_eval, ts_eval), 2)

        # Secondary angles: align side selection with primary_res["selected_side"] when applicable
        selected_side = primary_res["selected_side"]
        matched_side = (
            "left"
            if selected_side in ("left", "left_low_vis")
            else ("right" if selected_side in ("right", "right_low_vis") else None)
        )
        secondary_vals: dict[str, float] = {}
        for sec_name, sec_spec in rule.get("secondary_angles", {}).items():
            chosen_val: float | None = None
            if matched_side is not None and sec_spec.get(matched_side):
                ang_s, vis_s = _triplet_angle_vis(pts, sec_spec.get(matched_side))
                if ang_s is not None and (
                    vis_s >= min_vis or selected_side in ("left_low_vis", "right_low_vis")
                ):
                    chosen_val = ang_s
            if chosen_val is None:
                sec_res = _select_bilateral_angle(
                    pts,
                    sec_spec.get("left"),
                    sec_spec.get("right"),
                    strategy="best_visible",
                    mode=mode,
                    min_visibility=min_vis,
                )
                chosen_val = sec_res["primary_angle"]
            if chosen_val is not None:
                secondary_vals[sec_name] = chosen_val

        # Biomechanical form evaluation
        eval_primary = dict(primary_res)
        eval_primary["primary_angle"] = smoothed_primary
        metrics = _compute_biomechanical_metrics(pts, eval_primary, secondary_vals, min_vis=min_vis)
        cues = _evaluate_form_checks(rule.get("form_checks", []), metrics)
        if not primary_res["confidence_ok"]:
            cues.append(
                {
                    "id": "low_visibility",
                    "message": "Primary joint partially occluded — adjust camera angle",
                    "severity": "info",
                }
            )

        # Update FSM (only if primary joints meet visibility confidence; otherwise pause isometric & preserve count)
        form_ok_for_hold = not any(c["severity"] == "warning" for c in cues)
        fsm = session.fsm if session is not None else _build_fsm_from_rule(canonical_id, rule)

        if primary_res["confidence_ok"]:
            fsm_out = fsm.update(smoothed_primary, timestamp_ms=ts_eval, form_ok=form_ok_for_hold)
            if session is not None and session.left_fsm is not None and session.right_fsm is not None:
                with session.lock:
                    b_reps, b_completed, b_incomplete, b_rejected, b_feedback = (
                        session.update_bilateral_alternating(
                            left_angle_eval,
                            right_angle_eval,
                            bool(primary_res["left_ok"]),
                            bool(primary_res["right_ok"]),
                            ts_eval,
                        )
                    )
                    session.fsm.rep_count = b_reps
                    session.fsm.incomplete_reps = b_incomplete
                    fsm_out["rep_count"] = b_reps
                    fsm_out["rep_completed"] = b_completed
                    fsm_out["incomplete_reps"] = b_incomplete
                    fsm_out["rejected_incomplete"] = b_incomplete
                    fsm_out["rep_rejected"] = b_rejected
                    fsm_out["form_feedback"] = b_feedback
        else:
            fsm.pause_hold(ts_eval)
            fsm_out = {
                "rep_count": fsm.rep_count,
                "current_phase": fsm.state,
                "angle": smoothed_primary,
                "incomplete_reps": fsm.incomplete_reps,
                "rejected_incomplete": fsm.incomplete_reps,
                "rom_progress": round(fsm._compute_rom_progress(smoothed_primary), 3),
                "hold_seconds": round(fsm.hold_seconds, 2),
                "rep_completed": False,
                "rep_rejected": False,
                "form_feedback": [],
            }

        combined_cues = list(cues) + list(fsm_out.get("form_feedback", []))
        dedup_cues: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for cue in combined_cues:
            cid = cue.get("id", "")
            if cid not in seen_ids:
                seen_ids.add(cid)
                dedup_cues.append(cue)

        score = 100
        for cue in dedup_cues:
            score -= 15 if cue.get("severity") == "warning" else 5
        if fsm_out.get("rep_rejected"):
            score -= 10
        score = max(0, min(100, score))

        angles_map = {p_name: smoothed_primary, **secondary_vals}
        side_angles = {
            "left": left_angle_eval,
            "right": right_angle_eval,
        }
        visibility_map = {
            "left": primary_res["left_visibility"],
            "right": primary_res["right_visibility"],
        }

        out: dict[str, Any] = {
            "pose_detected": True,
            "exercise_id": canonical_id,
            "raw_exercise_id": raw_exercise_id,
            "supported_rom_rule": supported,
            "mode": mode,
            "coordinate_space": coordinate_space,
            "model_variant": self.model_variant,
            "primary_angle": smoothed_primary,
            "raw_primary_angle": raw_primary,
            "angle": smoothed_primary,
            "angles": angles_map,
            "selected_side": primary_res["selected_side"],
            "side_angles": side_angles,
            "visibility": visibility_map,
            "confidence_ok": primary_res["confidence_ok"],
            "rep_count": fsm_out["rep_count"],
            "incomplete_reps": fsm_out["incomplete_reps"],
            "rejected_incomplete": fsm_out["rejected_incomplete"],
            "current_phase": fsm_out["current_phase"],
            "rom_progress": fsm_out["rom_progress"],
            "hold_seconds": fsm_out["hold_seconds"],
            "rep_completed": fsm_out["rep_completed"],
            "rep_rejected": fsm_out["rep_rejected"],
            "form_feedback": dedup_cues,
            "form_score": score,
            "biomechanics": metrics,
            "landmarks_3d": _export_key_landmarks(pts),
            "error": None,
        }
        if session is not None and session.left_fsm is not None and session.right_fsm is not None:
            out["bilateral_reps"] = {
                "left": session.left_fsm.rep_count,
                "right": session.right_fsm.rep_count,
            }
        return out

    def _resolve_session(
        self,
        exercise_id: str,
        session_id: str | None,
        *,
        use_video_mode: bool = False,
        reset: bool = False,
    ) -> tuple[str, bool, dict[str, Any], PoseSession | None]:
        canonical_id, supported = resolve_exercise_id(exercise_id, self.rules)
        rule = self.rules["exercises"][canonical_id]
        session: PoseSession | None = None
        if session_id is not None:
            session = self.sessions.get_or_create(
                session_id,
                canonical_id,
                rule,
                smoothing=self.smoothing,
                use_video_mode=use_video_mode,
            )
            if reset:
                session.reset(exercise_id=canonical_id, rule=rule)
        return (canonical_id, supported, rule, session)

    def process_frame(
        self,
        frame: np.ndarray,
        exercise_id: str = "squat",
        *,
        session_id: str | None = None,
        timestamp_ms: int | float | None = None,
        color_space: str = "BGR",
        use_video_mode: bool = False,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Run MediaPipe PoseLandmarker on an OpenCV/NumPy image frame."""
        canonical_id, supported, rule, session = self._resolve_session(
            exercise_id, session_id, use_video_mode=use_video_mode, reset=reset
        )
        rgb, err = _to_rgb_contiguous(frame, color_space=color_space)
        if rgb is None:
            return self._empty_result(exercise_id, canonical_id, supported, rule, session, error=err)

        try:
            mp_res, resolved_ts_ms = self._detect_rgb(rgb, session=session, timestamp_ms=timestamp_ms)
        except Exception as exc:  # noqa: BLE001
            logger.exception("MediaPipe PoseLandmarker inference failed: %s", exc)
            return self._empty_result(
                exercise_id, canonical_id, supported, rule, session, error=f"mediapipe_error: {exc}"
            )

        name_to_idx = self.rules.get("landmark_indices", {})
        if getattr(mp_res, "pose_world_landmarks", None):
            pts = _normalize_landmark_map(mp_res.pose_world_landmarks[0], name_to_idx)
            coord_space = "world_3d"
        elif getattr(mp_res, "pose_landmarks", None):
            pts = _normalize_landmark_map(mp_res.pose_landmarks[0], name_to_idx)
            coord_space = "normalized_2d"
        else:
            return self._empty_result(exercise_id, canonical_id, supported, rule, session, error=None)

        return self._evaluate_points(
            pts, coord_space, exercise_id, canonical_id, supported, rule, session, resolved_ts_ms
        )

    def process_image_bytes(
        self,
        image_bytes: bytes | bytearray | memoryview,
        exercise_id: str = "squat",
        *,
        session_id: str | None = None,
        timestamp_ms: int | float | None = None,
        use_video_mode: bool = False,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Decode JPEG/PNG bytes safely and run pose analysis."""
        canonical_id, supported, rule, session = self._resolve_session(
            exercise_id, session_id, use_video_mode=use_video_mode, reset=reset
        )
        bgr, err = _decode_image_bytes(image_bytes)
        if bgr is None:
            return self._empty_result(exercise_id, canonical_id, supported, rule, session, error=err)
        return self.process_frame(
            bgr,
            exercise_id=exercise_id,
            session_id=session_id,
            timestamp_ms=timestamp_ms,
            color_space="BGR",
            use_video_mode=use_video_mode,
            reset=False,
        )

    def process_base64(
        self,
        frame_b64: str,
        exercise_id: str = "squat",
        *,
        session_id: str | None = None,
        timestamp_ms: int | float | None = None,
        use_video_mode: bool = False,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Decode raw or data-URI base64 image string and run pose analysis."""
        canonical_id, supported, rule, session = self._resolve_session(
            exercise_id, session_id, use_video_mode=use_video_mode, reset=reset
        )
        bgr, err = _decode_base64_image(frame_b64)
        if bgr is None:
            return self._empty_result(exercise_id, canonical_id, supported, rule, session, error=err)
        return self.process_frame(
            bgr,
            exercise_id=exercise_id,
            session_id=session_id,
            timestamp_ms=timestamp_ms,
            color_space="BGR",
            use_video_mode=use_video_mode,
            reset=False,
        )

    def process_landmarks(
        self,
        landmarks: Any,
        exercise_id: str = "squat",
        *,
        world_landmarks: Any = None,
        session_id: str | None = None,
        timestamp_ms: int | float | None = None,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Evaluate pre-extracted 3D world or 2D normalized pose landmarks."""
        canonical_id, supported, rule, session = self._resolve_session(
            exercise_id, session_id, use_video_mode=False, reset=reset
        )
        name_to_idx = self.rules.get("landmark_indices", {})

        # Support wrapped dict payloads like {"pose_world_landmarks": ..., "pose_landmarks": ...}
        if isinstance(landmarks, dict) and (
            "pose_world_landmarks" in landmarks
            or "world_landmarks" in landmarks
            or "pose_landmarks" in landmarks
            or "landmarks" in landmarks
        ):
            if world_landmarks is None:
                world_landmarks = landmarks.get("pose_world_landmarks") or landmarks.get("world_landmarks")
            landmarks = landmarks.get("pose_landmarks") or landmarks.get("landmarks")

        pts_world = _normalize_landmark_map(world_landmarks, name_to_idx)
        if pts_world:
            return self._evaluate_points(
                pts_world, "world_3d", exercise_id, canonical_id, supported, rule, session, timestamp_ms
            )

        pts_norm = _normalize_landmark_map(landmarks, name_to_idx)
        if pts_norm:
            has_z = any(abs(p.z) > 1e-6 for p in pts_norm.values())
            coord_space = "world_3d" if has_z else "normalized_2d"
            return self._evaluate_points(
                pts_norm, coord_space, exercise_id, canonical_id, supported, rule, session, timestamp_ms
            )

        return self._empty_result(
            exercise_id, canonical_id, supported, rule, session, error="no_valid_landmarks"
        )

    def process_angle(
        self,
        angle: float,
        exercise_id: str = "generic",
        *,
        session_id: str = "default",
        timestamp_ms: int | float | None = None,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Process a raw scalar joint angle using the exercise's calibrated ROM FSM."""
        canonical_id, supported, rule, session = self._resolve_session(
            exercise_id, session_id, use_video_mode=False, reset=reset
        )
        assert session is not None
        fsm_out = session.fsm.update(angle, timestamp_ms=timestamp_ms)
        return {
            "pose_detected": True,
            "exercise_id": canonical_id,
            "raw_exercise_id": exercise_id,
            "supported_rom_rule": supported,
            "mode": rule.get("mode", "rep_flexion"),
            "coordinate_space": "scalar_angle",
            "primary_angle": fsm_out["angle"],
            **fsm_out,
            "error": None,
        }

    def process_payload(
        self,
        payload: dict[str, Any],
        exercise_id: str = "generic",
        *,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """Unified dispatcher for WS/HTTP payloads (frame_b64, image_bytes, landmarks, or scalar angle)."""
        canonical_id, supported = resolve_exercise_id(exercise_id, self.rules)
        rule = self.rules["exercises"][canonical_id]
        existing_session = self.sessions.get(session_id) if session_id is not None else None

        if not isinstance(payload, dict):
            return self._empty_result(
                exercise_id,
                canonical_id,
                supported,
                rule,
                existing_session,
                error="invalid_payload",
                pause_isometric=False,
            )

        ts_ms = payload.get("timestamp_ms")
        reset = bool(payload.get("reset", False))
        use_video = bool(payload.get("use_video_mode", False))

        if "frame_b64" in payload or "image_b64" in payload:
            b64 = payload.get("frame_b64") if "frame_b64" in payload else payload.get("image_b64")
            return self.process_base64(
                b64 if isinstance(b64, str) else "",
                exercise_id=exercise_id,
                session_id=session_id,
                timestamp_ms=ts_ms,
                use_video_mode=use_video,
                reset=reset,
            )

        if "image_bytes" in payload:
            raw_bytes = payload.get("image_bytes")
            if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
                return self._empty_result(
                    exercise_id,
                    canonical_id,
                    supported,
                    rule,
                    existing_session,
                    error="empty_image_bytes",
                    pause_isometric=False,
                )
            return self.process_image_bytes(
                raw_bytes,
                exercise_id=exercise_id,
                session_id=session_id,
                timestamp_ms=ts_ms,
                use_video_mode=use_video,
                reset=reset,
            )

        if (
            "world_landmarks" in payload
            or "pose_world_landmarks" in payload
            or "landmarks" in payload
            or "pose_landmarks" in payload
        ):
            world = payload.get("pose_world_landmarks") or payload.get("world_landmarks")
            lm = payload.get("pose_landmarks") or payload.get("landmarks")
            return self.process_landmarks(
                lm,
                exercise_id=exercise_id,
                world_landmarks=world,
                session_id=session_id,
                timestamp_ms=ts_ms,
                reset=reset,
            )

        if "angle" in payload:
            raw_angle = payload["angle"]
            if isinstance(raw_angle, bool):
                return self._empty_result(
                    exercise_id,
                    canonical_id,
                    supported,
                    rule,
                    existing_session,
                    error="invalid_angle",
                    pause_isometric=False,
                )
            try:
                angle = float(raw_angle)
            except (TypeError, ValueError):
                return self._empty_result(
                    exercise_id,
                    canonical_id,
                    supported,
                    rule,
                    existing_session,
                    error="invalid_angle",
                    pause_isometric=False,
                )
            if not math.isfinite(angle):
                return self._empty_result(
                    exercise_id,
                    canonical_id,
                    supported,
                    rule,
                    existing_session,
                    error="invalid_angle",
                    pause_isometric=False,
                )
            return self.process_angle(
                angle,
                exercise_id=exercise_id,
                session_id=session_id,
                timestamp_ms=ts_ms,
                reset=reset,
            )

        return self._empty_result(
            exercise_id,
            canonical_id,
            supported,
            rule,
            existing_session,
            error="empty_payload",
            pause_isometric=False,
        )

    def reset_session(self, session_id: str) -> bool:
        return self.sessions.reset_session(session_id)

    def close(self) -> None:
        self.sessions.close_all()
        with self._image_lock:
            if self._image_landmarker is not None:
                try:
                    self._image_landmarker.close()
                except Exception:  # noqa: BLE001
                    pass
                self._image_landmarker = None

    def __enter__(self) -> PoseProcessor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


_default_processor_lock = threading.RLock()
_default_processor: PoseProcessor | None = None


def get_default_processor() -> PoseProcessor:
    """Return process-wide lazily initialized thread-safe PoseProcessor singleton."""
    global _default_processor  # noqa: PLW0603
    with _default_processor_lock:
        if _default_processor is None:
            _default_processor = PoseProcessor()
        return _default_processor


def analyze_image_bytes(
    image_bytes: bytes | bytearray | memoryview,
    exercise_id: str = "squat",
    *,
    session_id: str | None = None,
    timestamp_ms: int | float | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper to analyze encoded JPEG/PNG bytes."""
    return get_default_processor().process_image_bytes(
        image_bytes,
        exercise_id=exercise_id,
        session_id=session_id,
        timestamp_ms=timestamp_ms,
        reset=reset,
    )


def analyze_bgr_frame(
    frame: np.ndarray,
    exercise_id: str = "squat",
    *,
    session_id: str | None = None,
    timestamp_ms: int | float | None = None,
    use_video_mode: bool = False,
    reset: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper to analyze an OpenCV BGR ndarray frame."""
    return get_default_processor().process_frame(
        frame,
        exercise_id=exercise_id,
        session_id=session_id,
        timestamp_ms=timestamp_ms,
        color_space="BGR",
        use_video_mode=use_video_mode,
        reset=reset,
    )


def analyze_base64_frame(
    frame_b64: str,
    exercise_id: str = "squat",
    *,
    session_id: str | None = None,
    timestamp_ms: int | float | None = None,
    use_video_mode: bool = False,
    reset: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper to analyze a base64-encoded image frame."""
    return get_default_processor().process_base64(
        frame_b64,
        exercise_id=exercise_id,
        session_id=session_id,
        timestamp_ms=timestamp_ms,
        use_video_mode=use_video_mode,
        reset=reset,
    )


def analyze_landmarks(
    landmarks: Any,
    exercise_id: str = "squat",
    *,
    world_landmarks: Any = None,
    session_id: str | None = None,
    timestamp_ms: int | float | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper to analyze pre-extracted 3D/2D landmarks."""
    return get_default_processor().process_landmarks(
        landmarks,
        exercise_id=exercise_id,
        world_landmarks=world_landmarks,
        session_id=session_id,
        timestamp_ms=timestamp_ms,
        reset=reset,
    )
