"""Unit & real-MediaPipe integration tests for Milestone M2 (ml/vision)."""
from __future__ import annotations

import base64
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(r"E:\Graduation Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.vision.pose_counter import (  # noqa: E402
    DEFAULT_LITE_MODEL_PATH,
    EMAFilter,
    OneEuroFilter,
    PoseProcessor,
    RepCounterFSM,
    analyze_base64_frame,
    analyze_bgr_frame,
    analyze_image_bytes,
    analyze_landmarks,
    calculate_angle_3d,
    load_rom_rules,
    normalize_exercise_id,
    resolve_exercise_id,
)

EX_IMG_ROOT = ROOT / "data" / "raw" / "free-exercise-db" / "exercises"
VIDEO_PATH = ROOT / "vision_pose" / "fitness-trainer-ref" / "data" / "dumbel-workout.mp4"


def _make_blank_landmarks(num: int = 33) -> list[dict[str, float]]:
    return [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 1.0, "presence": 1.0} for _ in range(num)]


def _make_standing_squat_world(
    *,
    knee_valgus: bool = False,
    forward_lean: bool = False,
    squat_bottom: bool = False,
) -> list[dict[str, float]]:
    lm = _make_blank_landmarks()
    # Upright torso: hip at y=0, shoulder at y=-0.5; lean tilts shoulder +z/+x forward
    sh_y = -0.25 if forward_lean else -0.50
    sh_z = -0.45 if forward_lean else 0.0
    lm[11] = {"x": -0.18, "y": sh_y, "z": sh_z, "visibility": 1.0}
    lm[12] = {"x": 0.18, "y": sh_y, "z": sh_z, "visibility": 1.0}
    lm[23] = {"x": -0.12, "y": 0.0, "z": 0.0, "visibility": 1.0}
    lm[24] = {"x": 0.12, "y": 0.0, "z": 0.0, "visibility": 1.0}
    lm[13] = {"x": -0.22, "y": -0.25, "z": 0.0, "visibility": 1.0}
    lm[14] = {"x": 0.22, "y": -0.25, "z": 0.0, "visibility": 1.0}
    lm[15] = {"x": -0.22, "y": -0.05, "z": 0.0, "visibility": 1.0}
    lm[16] = {"x": 0.22, "y": -0.05, "z": 0.0, "visibility": 1.0}

    if squat_bottom:
        knee_x = 0.05 if knee_valgus else 0.16
        lm[25] = {"x": -knee_x, "y": 0.02, "z": -0.38, "visibility": 1.0}
        lm[26] = {"x": knee_x, "y": 0.02, "z": -0.38, "visibility": 1.0}
        lm[27] = {"x": -0.16, "y": 0.42, "z": -0.02, "visibility": 1.0}
        lm[28] = {"x": 0.16, "y": 0.42, "z": -0.02, "visibility": 1.0}
    else:
        knee_x = 0.06 if knee_valgus else 0.14
        lm[25] = {"x": -knee_x, "y": 0.40, "z": -0.02, "visibility": 1.0}
        lm[26] = {"x": knee_x, "y": 0.40, "z": -0.02, "visibility": 1.0}
        lm[27] = {"x": -0.15, "y": 0.80, "z": 0.0, "visibility": 1.0}
        lm[28] = {"x": 0.15, "y": 0.80, "z": 0.0, "visibility": 1.0}
    return lm


class TestAngleMathAndFilters(unittest.TestCase):
    def test_calculate_angle_3d_exact_angles_and_formats(self) -> None:
        self.assertEqual(calculate_angle_3d((1, 0, 0), (0, 0, 0), (0, 1, 0)), 90.0)
        self.assertEqual(calculate_angle_3d((1, 0, 0), (0, 0, 0), (-1, 0, 0)), 180.0)
        self.assertEqual(calculate_angle_3d((1, 0, 0), (0, 0, 0), (2, 0, 0)), 0.0)
        # 2D sequences and dicts
        self.assertEqual(calculate_angle_3d((1, 0), (0, 0), (0, 1)), 90.0)
        self.assertEqual(
            calculate_angle_3d({"x": 0, "y": 1}, {"x": 0, "y": 0}, {"x": 1, "y": 0}),
            90.0,
        )

    def test_calculate_angle_3d_zero_and_non_finite_guards(self) -> None:
        self.assertEqual(calculate_angle_3d((0, 0, 0), (0, 0, 0), (1, 0, 0)), 0.0)
        self.assertEqual(calculate_angle_3d((math.nan, 0, 0), (0, 0, 0), (1, 0, 0)), 0.0)
        self.assertEqual(calculate_angle_3d((math.inf, 0, 0), (0, 0, 0), (1, 0, 0)), 0.0)

    def test_temporal_filters_attenuate_jitter(self) -> None:
        oe = OneEuroFilter(min_cutoff=1.0, beta=0.01)
        ema = EMAFilter(alpha=0.35)
        noisy = [160.0, 164.0, 156.0, 163.0, 157.0, 162.0]
        oe_out = [oe.filter(v, i * 33.0) for i, v in enumerate(noisy)]
        ema_out = [ema.filter(v) for v in noisy]
        # Filtered variance should be strictly smaller than raw noisy variance
        raw_span = max(noisy[1:]) - min(noisy[1:])
        self.assertLess(max(oe_out[1:]) - min(oe_out[1:]), raw_span)
        self.assertLess(max(ema_out[1:]) - min(ema_out[1:]), raw_span)


class TestRepCounterFSM(unittest.TestCase):
    def test_backward_compatible_defaults_and_keys(self) -> None:
        fsm = RepCounterFSM()
        self.assertEqual(fsm.state, "UP")
        self.assertEqual(fsm.rep_count, 0)
        self.assertEqual(fsm.incomplete_reps, 0)
        res = fsm.update(170.0)
        for key in (
            "rep_count",
            "current_phase",
            "angle",
            "incomplete_reps",
            "rejected_incomplete",
            "rom_progress",
            "hold_seconds",
            "rep_completed",
            "rep_rejected",
        ):
            self.assertIn(key, res)
        self.assertEqual(res["current_phase"], "UP")

    def test_flexion_reps_shallow_rejection_and_jitter(self) -> None:
        fsm = RepCounterFSM(down_threshold=95.0, up_threshold=160.0)
        # Idle jitter: should not count rep OR incomplete_reps
        for ang in [165, 155, 163, 152, 162]:
            fsm.update(ang)
        self.assertEqual(fsm.rep_count, 0)
        self.assertEqual(fsm.incomplete_reps, 0)

        # 2 full reps + 2 shallow reps
        seq = [
            170, 130, 90, 135, 165,   # full 1
            165, 140, 120, 142, 164,  # shallow 1
            166, 125, 88, 130, 162,   # full 2
            165, 135, 118, 140, 163,  # shallow 2
        ]
        for ang in seq:
            fsm.update(ang)
        self.assertEqual(fsm.rep_count, 2)
        self.assertEqual(fsm.incomplete_reps, 2)

    def test_extension_mode_reps_and_rejection(self) -> None:
        fsm = RepCounterFSM(
            down_threshold=90.0,
            up_threshold=145.0,
            mode="extension",
            hysteresis_margin=12.0,
            min_rom_delta=20.0,
        )
        self.assertEqual(fsm.state, "DOWN")
        seq = [
            85, 115, 150, 110, 85,   # full 1
            88, 115, 125, 105, 86,   # shallow half-press -> reject
            85, 120, 152, 115, 88,   # full 2
        ]
        for ang in seq:
            fsm.update(ang)
        self.assertEqual(fsm.rep_count, 2)
        self.assertEqual(fsm.incomplete_reps, 1)

    def test_narrow_rom_crunch_clamping(self) -> None:
        fsm = RepCounterFSM(
            down_threshold=126.0,
            up_threshold=138.0,
            mode="flexion",
            hysteresis_margin=4.0,
            min_rom_delta=8.0,
        )
        for ang in [139, 136, 139]:  # micro jitter
            fsm.update(ang)
        self.assertEqual(fsm.incomplete_reps, 0)

        for ang in [139, 131, 139]:  # shallow crunch (delta=7 >= clamped threshold)
            fsm.update(ang)
        self.assertEqual(fsm.incomplete_reps, 1)
        self.assertEqual(fsm.rep_count, 0)

        for ang in [139, 130, 124, 132, 140]:  # full crunch
            fsm.update(ang)
        self.assertEqual(fsm.rep_count, 1)

    def test_isometric_hold_timer_and_target(self) -> None:
        fsm = RepCounterFSM(
            mode="isometric",
            hold_range=(160.0, 185.0),
            hold_target_sec=2.0,
        )
        self.assertEqual(fsm.state, "SETUP")
        fsm.update(174.0, timestamp_ms=0, form_ok=True)
        fsm.update(175.0, timestamp_ms=1000, form_ok=True)
        out = fsm.update(173.0, timestamp_ms=2100, form_ok=True)
        self.assertEqual(out["current_phase"], "HOLDING")
        self.assertAlmostEqual(out["hold_seconds"], 2.1, places=1)
        self.assertEqual(out["rep_count"], 1)
        # Dropping out of band pauses hold timer
        out_bad = fsm.update(140.0, timestamp_ms=4000, form_ok=False)
        self.assertEqual(out_bad["current_phase"], "REST")
        self.assertAlmostEqual(out_bad["hold_seconds"], 2.1, places=1)

    def test_min_rep_duration_uses_timestamp_ms(self) -> None:
        fsm = RepCounterFSM(
            down_threshold=95.0,
            up_threshold=160.0,
            min_rep_duration_s=0.5,
        )
        # Too fast: 100ms total
        for ts, ang in [(0, 170), (30, 130), (60, 85), (100, 170)]:
            fsm.update(ang, timestamp_ms=ts)
        self.assertEqual(fsm.rep_count, 0)

        # Valid duration: 800ms
        for ts, ang in [(1000, 170), (1200, 130), (1450, 85), (1800, 170)]:
            fsm.update(ang, timestamp_ms=ts)
        self.assertEqual(fsm.rep_count, 1)


class TestROMRulesAndAliases(unittest.TestCase):
    CORE_19 = (
        "squat",
        "sumo_squat",
        "lunge",
        "reverse_lunge",
        "romanian_deadlift",
        "deadlift",
        "push_up",
        "bicep_curl",
        "hammer_curl",
        "dumbbell_shoulder_press",
        "overhead_press",
        "lateral_raise",
        "front_raise",
        "glute_bridge",
        "bent_over_row",
        "plank",
        "wall_sit",
        "crunch",
        "calf_raise",
    )

    def test_rules_schema_and_all_19_core_exercises(self) -> None:
        rules = load_rom_rules()
        exercises = rules["exercises"]
        for ex_id in self.CORE_19:
            self.assertIn(ex_id, exercises, f"Missing core exercise: {ex_id}")
            rule = exercises[ex_id]
            self.assertIn(rule["mode"], ("rep_flexion", "rep_extension", "isometric"))
            pa = rule["primary_angle"]
            for side in ("left", "right"):
                self.assertEqual(len(pa[side]), 3)
                for idx in pa[side]:
                    self.assertTrue(0 <= idx <= 32)

    def test_alias_normalization_and_generic_fallback(self) -> None:
        cases = {
            "Bodyweight_Squat": "squat",
            "repdb_bodyweight-squat": "squat",
            "squats": "squat",
            "Plie_Dumbbell_Squat": "sumo_squat",
            "Dumbbell_Lunges": "lunge",
            "Dumbbell_Rear_Lunge": "reverse_lunge",
            "Romanian_Deadlift": "romanian_deadlift",
            "Barbell_Deadlift": "deadlift",
            "Pushups": "push_up",
            "free_Pushups": "push_up",
            "Barbell_Curl": "bicep_curl",
            "bicep_curls": "bicep_curl",
            "Hammer_Curls": "hammer_curl",
            "Dumbbell_Shoulder_Press": "dumbbell_shoulder_press",
            "shoulder_press": "dumbbell_shoulder_press",
            "repdb_ohp": "overhead_press",
            "Side_Lateral_Raise": "lateral_raise",
            "Front_Dumbbell_Raise": "front_raise",
            "Butt_Lift_Bridge": "glute_bridge",
            "Bent_Over_Barbell_Row": "bent_over_row",
            "repdb_bent-over-db-row": "bent_over_row",
            "Plank": "plank",
            "repdb_wall-sit": "wall_sit",
            "Crunches": "crunch",
            "repdb_crunches": "crunch",
            "Standing_Calf_Raises": "calf_raise",
        }
        for raw, expected in cases.items():
            self.assertEqual(normalize_exercise_id(raw), expected, f"Failed alias: {raw}")

        fallback_id, supported = resolve_exercise_id("totally_unknown_exercise_xyz")
        self.assertEqual(fallback_id, "generic")
        self.assertFalse(supported)


class TestRealMediaPipeInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.processor = PoseProcessor()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.processor.close()

    def test_real_images_pose_world_landmarks_and_phases(self) -> None:
        checks = [
            ("Bodyweight_Squat/0.jpg", "Bodyweight_Squat", "UP", 145.0, 180.0),
            ("Bodyweight_Squat/1.jpg", "Bodyweight_Squat", "DOWN", 55.0, 100.0),
            ("Barbell_Curl/0.jpg", "Barbell_Curl", "UP", 135.0, 175.0),
            ("Barbell_Curl/1.jpg", "Barbell_Curl", "DOWN", 60.0, 98.0),
            ("Pushups/0.jpg", "Pushups", "UP", 145.0, 180.0),
            ("Pushups/1.jpg", "Pushups", "DOWN", 70.0, 105.0),
            ("Dumbbell_Lunges/1.jpg", "Dumbbell_Lunges", "DOWN", 55.0, 100.0),
            ("Dumbbell_Shoulder_Press/0.jpg", "Dumbbell_Shoulder_Press", "DOWN", 45.0, 95.0),
            ("Dumbbell_Shoulder_Press/1.jpg", "Dumbbell_Shoulder_Press", "UP", 140.0, 175.0),
            ("Plank/1.jpg", "plank", "HOLDING", 160.0, 185.0),
        ]
        for rel, ex_id, expected_phase, lo, hi in checks:
            img_bytes = (EX_IMG_ROOT / rel).read_bytes()
            res = self.processor.process_image_bytes(img_bytes, exercise_id=ex_id)
            self.assertTrue(res["pose_detected"], f"Pose not detected on {rel}")
            self.assertEqual(res["coordinate_space"], "world_3d")
            self.assertIsNotNone(res["primary_angle"])
            self.assertTrue(lo <= res["primary_angle"] <= hi, f"{rel} angle={res['primary_angle']}")
            self.assertEqual(res["current_phase"], expected_phase, f"{rel} phase={res['current_phase']}")

        # Visibility gating on occluded Pushups/1.jpg
        pushup_bot = self.processor.process_image_bytes(
            (EX_IMG_ROOT / "Pushups/1.jpg").read_bytes(), exercise_id="push_up"
        )
        self.assertEqual(pushup_bot["selected_side"], "left")
        self.assertLess(pushup_bot["visibility"]["right"], 0.5)
        self.assertGreaterEqual(pushup_bot["visibility"]["left"], 0.5)

        # Pushups/0.jpg lockout must not false-trigger elbow_flare
        pushup_top = self.processor.process_image_bytes(
            (EX_IMG_ROOT / "Pushups/0.jpg").read_bytes(), exercise_id="push_up"
        )
        self.assertNotIn("elbow_flare", [c["id"] for c in pushup_top["form_feedback"]])

    def test_real_video_dumbel_workout_bicep_curl(self) -> None:
        self.assertTrue(VIDEO_PATH.exists(), f"Missing video: {VIDEO_PATH}")
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        self.assertTrue(cap.isOpened())
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        idx = 0
        last_res = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = int(idx * (1000.0 / fps))
            last_res = self.processor.process_frame(
                frame,
                exercise_id="bicep_curl",
                session_id="test_video_curls",
                timestamp_ms=ts_ms,
                use_video_mode=True,
            )
            idx += 1
        cap.release()
        self.assertGreater(idx, 900)
        self.assertIsNotNone(last_res)
        self.assertGreaterEqual(last_res["rep_count"], 15)
        self.processor.sessions.close_session("test_video_curls")


class TestMultiFormatInputsFormAndResilience(unittest.TestCase):
    def test_multi_format_inputs(self) -> None:
        img_path = EX_IMG_ROOT / "Bodyweight_Squat/1.jpg"
        raw_bytes = img_path.read_bytes()
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        b64_raw = base64.b64encode(raw_bytes).decode("ascii")
        b64_uri = f"data:image/jpeg;base64,{b64_raw}"

        r_bytes = analyze_image_bytes(raw_bytes, exercise_id="squat")
        r_bgr = analyze_bgr_frame(bgr, exercise_id="squat")
        r_b64_raw = analyze_base64_frame(b64_raw, exercise_id="squat")
        r_b64_uri = analyze_base64_frame(b64_uri, exercise_id="squat")

        with PoseProcessor() as proc:
            # Test non-contiguous RGB slice and grayscale
            r_rgb = proc.process_frame(rgb[:, ::-1, :], exercise_id="squat", color_space="RGB")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            r_gray = proc.process_frame(gray, exercise_id="squat")
            # Scalar angle WS payload compatibility
            r_scalar = proc.process_payload({"angle": 85.0}, exercise_id="squat", session_id="ws1")

        for res in (r_bytes, r_bgr, r_b64_raw, r_b64_uri, r_rgb, r_gray):
            self.assertTrue(res["pose_detected"])
            self.assertLess(res["primary_angle"], 100.0)
        self.assertTrue(r_scalar["pose_detected"])
        self.assertEqual(r_scalar["current_phase"], "DOWN")

    def test_landmarks_2d_fallback_and_3d_form_cues(self) -> None:
        # 2D normalized fallback without z -> normalized_2d
        lm_2d = [{"x": 0.5, "y": 0.5} for _ in range(33)]
        lm_2d[23] = {"x": 0.4, "y": 0.4}
        lm_2d[25] = {"x": 0.4, "y": 0.6}
        lm_2d[27] = {"x": 0.6, "y": 0.6}
        r_2d = analyze_landmarks(lm_2d, exercise_id="squat")
        self.assertTrue(r_2d["pose_detected"])
        self.assertEqual(r_2d["coordinate_space"], "normalized_2d")
        self.assertAlmostEqual(r_2d["primary_angle"], 90.0, places=1)

        # Synthetic 3D valgus + forward lean
        lm_bad = _make_standing_squat_world(knee_valgus=True, forward_lean=True, squat_bottom=True)
        r_bad = analyze_landmarks(lm_bad, exercise_id="squat")
        cues = {c["id"] for c in r_bad["form_feedback"]}
        self.assertIn("knee_valgus", cues)
        self.assertIn("excessive_forward_lean", cues)

        # Synthetic plank hip sag
        plank_sag = _make_blank_landmarks()
        plank_sag[11] = {"x": -0.5, "y": 0.0, "z": 0.0, "visibility": 1.0}
        plank_sag[23] = {"x": 0.0, "y": 0.25, "z": 0.0, "visibility": 1.0}  # sagged +y
        plank_sag[27] = {"x": 0.5, "y": 0.0, "z": 0.0, "visibility": 1.0}
        r_plank = analyze_landmarks(plank_sag, exercise_id="plank")
        self.assertIn("hips_sagging", {c["id"] for c in r_plank["form_feedback"]})

        # Low visibility should gate FSM state unchanged
        with PoseProcessor() as proc:
            proc.process_landmarks(_make_standing_squat_world(squat_bottom=False), exercise_id="squat", session_id="vis")
            lm_occluded = _make_standing_squat_world(squat_bottom=True)
            for idx in (23, 24, 25, 26, 27, 28):
                lm_occluded[idx]["visibility"] = 0.1
            r_occ = proc.process_landmarks(lm_occluded, exercise_id="squat", session_id="vis")
            self.assertFalse(r_occ["confidence_ok"])
            self.assertEqual(r_occ["current_phase"], "UP")
            self.assertIn("low_visibility", {c["id"] for c in r_occ["form_feedback"]})

    def test_resilience_invalid_blank_and_lite_fallback(self) -> None:
        with PoseProcessor() as proc:
            # Prime session with 1 completed rep
            for ang in [170, 85, 170]:
                proc.process_angle(ang, exercise_id="squat", session_id="res_sess")
            self.assertEqual(proc.sessions.get("res_sess").fsm.rep_count, 1)

            for bad_bytes in (b"", b"not-an-image"):
                r = proc.process_image_bytes(bad_bytes, exercise_id="squat", session_id="res_sess")
                self.assertFalse(r["pose_detected"])
                self.assertEqual(r["rep_count"], 1)

            for bad_b64 in ("", "!!!not_base64!!!"):
                r = proc.process_base64(bad_b64, exercise_id="squat", session_id="res_sess")
                self.assertFalse(r["pose_detected"])
                self.assertEqual(r["rep_count"], 1)

            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            r_blank = proc.process_frame(blank, exercise_id="squat", session_id="res_sess")
            self.assertFalse(r_blank["pose_detected"])
            self.assertEqual(r_blank["rep_count"], 1)

        # Primary missing -> automatic fallback to pose_landmarker_lite.task
        with PoseProcessor(
            model_path=ROOT / "models" / "nonexistent_pose_landmarker.task",
            fallback_model_path=DEFAULT_LITE_MODEL_PATH,
        ) as lite_proc:
            res = lite_proc.process_image_bytes(
                (EX_IMG_ROOT / "Bodyweight_Squat/1.jpg").read_bytes(), exercise_id="squat"
            )
            self.assertTrue(res["pose_detected"])
            self.assertEqual(lite_proc.model_variant, "lite")


class TestIteration2Regressions(unittest.TestCase):
    def test_calibrated_rom_rules_superman_crunch_tricep_hammer(self) -> None:
        with PoseProcessor() as proc:
            checks = [
                ("Superman/0.jpg", "superman", "UP"),
                ("Superman/1.jpg", "superman", "DOWN"),
                ("Crunches/0.jpg", "crunch", "UP"),
                ("Crunches/1.jpg", "crunch", "DOWN"),
                ("Cable_Rope_Overhead_Triceps_Extension/0.jpg", "overhead_tricep_extension", "DOWN"),
                ("Cable_Rope_Overhead_Triceps_Extension/1.jpg", "overhead_tricep_extension", "UP"),
                ("Hammer_Curls/0.jpg", "hammer_curl", "UP"),
                ("Hammer_Curls/1.jpg", "hammer_curl", "DOWN"),
            ]
            for rel, ex_id, expected_phase in checks:
                res = proc.process_image_bytes((EX_IMG_ROOT / rel).read_bytes(), exercise_id=ex_id)
                self.assertTrue(res["pose_detected"], f"Pose not detected on {rel}")
                self.assertEqual(
                    res["current_phase"],
                    expected_phase,
                    f"{rel} ({ex_id}) angle={res['primary_angle']} phase={res['current_phase']}",
                )

            # Synthetic superman 1-rep cycle (flexion of [11, 23, 27] from ~175 -> ~135 -> ~175)
            for idx, ang in enumerate([175.0, 160.0, 140.0, 158.0, 174.0]):
                r = proc.process_angle(ang, exercise_id="superman", session_id="sup_syn", timestamp_ms=idx * 300)
            self.assertEqual(r["rep_count"], 1)

    def test_process_payload_malformed_and_empty_inputs(self) -> None:
        with PoseProcessor() as proc:
            bad_cases = [
                (None, "invalid_payload"),
                ("not-a-dict", "invalid_payload"),
                ({}, "empty_payload"),
                ({"angle": None}, "invalid_angle"),
                ({"angle": "bad"}, "invalid_angle"),
                ({"angle": float("nan")}, "invalid_angle"),
                ({"angle": float("inf")}, "invalid_angle"),
                ({"angle": True}, "invalid_angle"),
            ]
            for payload, expected_err in bad_cases:
                res = proc.process_payload(payload, exercise_id="squat", session_id="bad_payload")  # type: ignore[arg-type]
                self.assertFalse(res["pose_detected"])
                self.assertEqual(res["error"], expected_err)
                self.assertIn("raw_primary_angle", res)
                self.assertIn("biomechanics", res)

            res_ok = proc.process_payload({"angle": 170.0}, exercise_id="squat", session_id="ok_payload")
            self.assertTrue(res_ok["pose_detected"])
            self.assertEqual(res_ok["current_phase"], "UP")
            self.assertIn("error", res_ok)
            self.assertIsNone(res_ok["error"])

            res_ang = proc.process_angle(170.0, exercise_id="squat", session_id="ang_schema")
            self.assertIn("error", res_ang)
            self.assertIsNone(res_ang["error"])

    def test_bicep_curl_active_side_elbow_swing_and_overlapping_alternating_reps(self) -> None:
        # Left arm curling with >45 deg shoulder swing (vis=0.90), right arm stationary (vis=0.99)
        lm = _make_blank_landmarks()
        lm[11] = {"x": -0.15, "y": -0.5, "z": 0.0, "visibility": 0.90}
        lm[13] = {"x": -0.15, "y": -0.1, "z": -0.6, "visibility": 0.90}
        lm[15] = {"x": -0.15, "y": -0.45, "z": -0.45, "visibility": 0.90}
        lm[23] = {"x": -0.15, "y": 0.0, "z": 0.0, "visibility": 0.90}
        lm[12] = {"x": 0.15, "y": -0.5, "z": 0.0, "visibility": 0.99}
        lm[14] = {"x": 0.15, "y": -0.1, "z": 0.0, "visibility": 0.99}
        lm[16] = {"x": 0.15, "y": 0.3, "z": 0.0, "visibility": 0.99}
        lm[24] = {"x": 0.15, "y": 0.0, "z": 0.0, "visibility": 0.99}
        res_swing = analyze_landmarks(lm, exercise_id="bicep_curl")
        self.assertEqual(res_swing["selected_side"], "left")
        self.assertIn("elbow_swing", {c["id"] for c in res_swing["form_feedback"]})

        def _curl_frame(la: float, ra: float) -> list[dict[str, float]]:
            l_rad, r_rad = math.radians(la), math.radians(ra)
            pts = _make_blank_landmarks()
            pts[11] = {"x": -0.15, "y": -0.5, "z": 0.0, "visibility": 1.0}
            pts[13] = {"x": -0.15, "y": -0.1, "z": 0.0, "visibility": 1.0}
            pts[15] = {"x": -0.15, "y": -0.1 - 0.4 * math.cos(l_rad), "z": -0.4 * math.sin(l_rad), "visibility": 1.0}
            pts[23] = {"x": -0.15, "y": 0.0, "z": 0.0, "visibility": 1.0}
            pts[12] = {"x": 0.15, "y": -0.5, "z": 0.0, "visibility": 1.0}
            pts[14] = {"x": 0.15, "y": -0.1, "z": 0.0, "visibility": 1.0}
            pts[16] = {"x": 0.15, "y": -0.1 - 0.4 * math.cos(r_rad), "z": -0.4 * math.sin(r_rad), "visibility": 1.0}
            pts[24] = {"x": 0.15, "y": 0.0, "z": 0.0, "visibility": 1.0}
            return pts

        with PoseProcessor(smoothing="none") as proc:
            for idx, (la, ra) in enumerate([(165.0, 165.0), (70.0, 70.0), (165.0, 165.0)]):
                r_sync = proc.process_landmarks(
                    _curl_frame(la, ra), exercise_id="bicep_curl", session_id="curl_sync", timestamp_ms=idx * 500
                )
            self.assertEqual(r_sync["rep_count"], 1)

            overlap_seq = [
                (165.0, 165.0),
                (120.0, 165.0),
                (70.0, 165.0),
                (115.0, 130.0),
                (140.0, 100.0),
                (165.0, 70.0),
                (165.0, 120.0),
                (165.0, 165.0),
            ]
            for idx, (la, ra) in enumerate(overlap_seq):
                r_ovl = proc.process_landmarks(
                    _curl_frame(la, ra), exercise_id="bicep_curl", session_id="curl_ovl", timestamp_ms=idx * 500
                )
            self.assertEqual(r_ovl["rep_count"], 2)

    def test_bilateral_shallow_rep_reconciliation_c6b_ovl_sh_and_c6c(self) -> None:
        def _curl_frame(la: float, ra: float) -> list[dict[str, float]]:
            l_rad, r_rad = math.radians(la), math.radians(ra)
            pts = _make_blank_landmarks()
            pts[11] = {"x": -0.15, "y": -0.5, "z": 0.0, "visibility": 1.0}
            pts[13] = {"x": -0.15, "y": -0.1, "z": 0.0, "visibility": 1.0}
            pts[15] = {"x": -0.15, "y": -0.1 - 0.4 * math.cos(l_rad), "z": -0.4 * math.sin(l_rad), "visibility": 1.0}
            pts[23] = {"x": -0.15, "y": 0.0, "z": 0.0, "visibility": 1.0}
            pts[12] = {"x": 0.15, "y": -0.5, "z": 0.0, "visibility": 1.0}
            pts[14] = {"x": 0.15, "y": -0.1, "z": 0.0, "visibility": 1.0}
            pts[16] = {"x": 0.15, "y": -0.1 - 0.4 * math.cos(r_rad), "z": -0.4 * math.sin(r_rad), "visibility": 1.0}
            pts[24] = {"x": 0.15, "y": 0.0, "z": 0.0, "visibility": 1.0}
            return pts

        with PoseProcessor(smoothing="none") as proc:
            # C6b: right arm shallow rep while left arm holds at peak (70 deg)
            c6b_seq = [(165.0, 165.0), (70.0, 165.0), (70.0, 115.0), (70.0, 165.0), (165.0, 165.0)]
            c6b_outs = [
                proc.process_landmarks(
                    _curl_frame(la, ra), exercise_id="bicep_curl", session_id="c6b", timestamp_ms=idx * 500
                )
                for idx, (la, ra) in enumerate(c6b_seq)
            ]
            # Frame 3: right arm shallow return while left stays at 70 deg
            self.assertEqual(c6b_outs[3]["incomplete_reps"], 1)
            self.assertEqual(c6b_outs[3]["rejected_incomplete"], 1)
            self.assertTrue(c6b_outs[3]["rep_rejected"])
            self.assertIn("incomplete_rom", [c["id"] for c in c6b_outs[3]["form_feedback"]])
            # Frame 4: left arm completes full rep
            self.assertEqual(c6b_outs[4]["rep_count"], 1)
            self.assertEqual(c6b_outs[4]["incomplete_reps"], 1)
            self.assertTrue(c6b_outs[4]["rep_completed"])
            self.assertFalse(c6b_outs[4]["rep_rejected"])

            # ovl_sh: overlapping alternating shallow curls -> 2 incomplete reps
            ovl_sh_seq = [(165.0, 165.0), (120.0, 165.0), (110.0, 130.0), (165.0, 115.0), (165.0, 165.0)]
            ovl_sh_outs = [
                proc.process_landmarks(
                    _curl_frame(la, ra), exercise_id="bicep_curl", session_id="ovl_sh", timestamp_ms=idx * 500
                )
                for idx, (la, ra) in enumerate(ovl_sh_seq)
            ]
            self.assertEqual(ovl_sh_outs[3]["incomplete_reps"], 1)
            self.assertTrue(ovl_sh_outs[3]["rep_rejected"])
            self.assertIn("incomplete_rom", [c["id"] for c in ovl_sh_outs[3]["form_feedback"]])
            self.assertEqual(ovl_sh_outs[4]["incomplete_reps"], 2)
            self.assertEqual(ovl_sh_outs[4]["rejected_incomplete"], 2)
            self.assertTrue(ovl_sh_outs[4]["rep_rejected"])
            self.assertIn("incomplete_rom", [c["id"] for c in ovl_sh_outs[4]["form_feedback"]])

            # C6c: synchronous 2-arm shallow curl -> 1 incomplete rep (not 2)
            c6c_seq = [(165.0, 165.0), (115.0, 115.0), (165.0, 165.0)]
            c6c_outs = [
                proc.process_landmarks(
                    _curl_frame(la, ra), exercise_id="bicep_curl", session_id="c6c", timestamp_ms=idx * 500
                )
                for idx, (la, ra) in enumerate(c6c_seq)
            ]
            self.assertEqual(c6c_outs[-1]["rep_count"], 0)
            self.assertEqual(c6c_outs[-1]["incomplete_reps"], 1)
            self.assertEqual(c6c_outs[-1]["rejected_incomplete"], 1)
            self.assertTrue(c6c_outs[-1]["rep_rejected"])
            c6c_cues = [c["id"] for c in c6c_outs[-1]["form_feedback"]]
            self.assertEqual(c6c_cues.count("incomplete_rom"), 1)

            # Staggered synchronous shallow curl -> 1 incomplete rep, and reset clears count
            stag_seq = [(165.0, 165.0), (115.0, 115.0), (165.0, 125.0), (165.0, 165.0)]
            stag_outs = [
                proc.process_landmarks(
                    _curl_frame(la, ra), exercise_id="bicep_curl", session_id="stag_sh", timestamp_ms=idx * 500
                )
                for idx, (la, ra) in enumerate(stag_seq)
            ]
            self.assertEqual(stag_outs[2]["incomplete_reps"], 1)
            self.assertTrue(stag_outs[2]["rep_rejected"])
            self.assertEqual(stag_outs[3]["incomplete_reps"], 1)
            self.assertFalse(stag_outs[3]["rep_rejected"])

            proc.reset_session("stag_sh")
            r_reset = proc.process_landmarks(
                _curl_frame(165.0, 165.0), exercise_id="bicep_curl", session_id="stag_sh", timestamp_ms=2500
            )
            self.assertEqual(r_reset["incomplete_reps"], 0)
            self.assertEqual(r_reset["rep_count"], 0)

    def test_video_timestamps_isometric_occlusion_inf_upgrade_float_uint16_backwards_ts(self) -> None:
        plank_bytes = (EX_IMG_ROOT / "Plank/1.jpg").read_bytes()
        squat_bgr = cv2.imread(str(EX_IMG_ROOT / "Bodyweight_Squat/1.jpg"))

        with PoseProcessor() as proc:
            # 1. VIDEO mode with timestamp_ms=None propagates monotonic ts -> hold_seconds > 0
            for _ in range(5):
                r_vid = proc.process_image_bytes(
                    plank_bytes,
                    exercise_id="plank",
                    session_id="plank_vid_none",
                    use_video_mode=True,
                    timestamp_ms=None,
                )
            self.assertEqual(r_vid["current_phase"], "HOLDING")
            self.assertGreater(r_vid["hold_seconds"], 0.0)

            # 2. Occlusion gap does NOT add unseen seconds to hold_seconds
            def _plank_lm(vis: float) -> list[dict[str, float]]:
                pts = _make_blank_landmarks()
                for idx in range(33):
                    pts[idx]["visibility"] = vis
                pts[11] = {"x": -0.5, "y": 0.0, "z": 0.0, "visibility": vis}
                pts[23] = {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": vis}
                pts[25] = {"x": 0.25, "y": 0.0, "z": 0.0, "visibility": vis}
                pts[27] = {"x": 0.5, "y": 0.0, "z": 0.0, "visibility": vis}
                return pts

            proc.process_landmarks(_plank_lm(1.0), exercise_id="plank", session_id="plank_occ", timestamp_ms=0)
            r_hold1 = proc.process_landmarks(_plank_lm(1.0), exercise_id="plank", session_id="plank_occ", timestamp_ms=1000)
            r_occ = proc.process_landmarks(_plank_lm(0.1), exercise_id="plank", session_id="plank_occ", timestamp_ms=5000)
            r_resume = proc.process_landmarks(_plank_lm(1.0), exercise_id="plank", session_id="plank_occ", timestamp_ms=10000)
            r_hold2 = proc.process_landmarks(_plank_lm(1.0), exercise_id="plank", session_id="plank_occ", timestamp_ms=11000)
            self.assertAlmostEqual(r_hold1["hold_seconds"], 1.0, places=2)
            self.assertEqual(r_occ["current_phase"], "PAUSED")
            self.assertAlmostEqual(r_occ["hold_seconds"], 1.0, places=2)
            self.assertAlmostEqual(r_resume["hold_seconds"], 1.0, places=2)
            self.assertAlmostEqual(r_hold2["hold_seconds"], 2.0, places=2)

            # 3. Session upgrade use_video_mode=False -> True
            proc.process_image_bytes(plank_bytes, exercise_id="plank", session_id="up_sess", use_video_mode=False)
            self.assertFalse(proc.sessions.get("up_sess").use_video_mode)
            proc.process_image_bytes(plank_bytes, exercise_id="plank", session_id="up_sess", use_video_mode=True)
            self.assertTrue(proc.sessions.get("up_sess").use_video_mode)
            self.assertIsNotNone(proc.sessions.get("up_sess").video_landmarker)

            # 4. Non-finite timestamp in VIDEO mode does not crash
            r_nan = proc.process_frame(
                squat_bgr, exercise_id="squat", session_id="up_sess", use_video_mode=True, timestamp_ms=float("nan")
            )
            self.assertTrue(r_nan["pose_detected"])

            # 5. [0.0, 1.0] float32 and uint16 images detect pose accurately
            f32_unit = squat_bgr.astype(np.float32) / 255.0
            r_f32 = proc.process_frame(f32_unit, exercise_id="squat")
            self.assertTrue(r_f32["pose_detected"])
            self.assertLess(r_f32["primary_angle"], 100.0)

            u16_img = squat_bgr.astype(np.uint16) * 257
            r_u16 = proc.process_frame(u16_img, exercise_id="squat")
            self.assertTrue(r_u16["pose_detected"])
            self.assertLess(r_u16["primary_angle"], 100.0)

        # 6. RepCounterFSM isometric Inf timestamp + backwards timestamp
        fsm_iso = RepCounterFSM(mode="isometric", hold_range=(160.0, 185.0))
        fsm_iso.update(175.0, timestamp_ms=0)
        res_inf = fsm_iso.update(175.0, timestamp_ms=float("inf"))
        self.assertEqual(res_inf["current_phase"], "HOLDING")

        fsm_bw = RepCounterFSM(min_rep_duration_s=0.4)
        for ts, ang in [(5000, 170.0), (5200, 130.0), (5500, 85.0), (4000, 170.0)]:
            fsm_bw.update(ang, timestamp_ms=ts)
        self.assertEqual(fsm_bw.rep_count, 1)


if __name__ == "__main__":
    unittest.main()
