"""
Test 3: MediaPipe PoseLandmarker & ROM Rep-Counter Verification
1) Runs lite and full PoseLandmarker models on 10 real exercise images from free-exercise-db.
2) Measures inference latency (ms/frame & estimated FPS) and calculates real joint angles.
3) Tests the Finite-State-Machine ROM Rep Counter on full reps vs shallow half-reps.
"""
import json
import math
import pathlib
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE = pathlib.Path(r"E:\Graduation Project")
EX_IMG_ROOT = BASE / "data" / "raw" / "free-exercise-db" / "exercises"
MODELS = {
    "lite": BASE / "models" / "pose_landmarker_lite.task",
    "full": BASE / "models" / "pose_landmarker_full.task",
}

TEST_IMAGES = [
    ("Bodyweight_Squat/0.jpg", "squat_start", (23, 25, 27)),       # hip-knee-ankle (left)
    ("Bodyweight_Squat/1.jpg", "squat_bottom", (23, 25, 27)),
    ("Barbell_Curl/0.jpg", "curl_start", (11, 13, 15)),            # shoulder-elbow-wrist (left)
    ("Barbell_Curl/1.jpg", "curl_top", (11, 13, 15)),
    ("Pushups/0.jpg", "pushup_top", (12, 14, 16)),                 # shoulder-elbow-wrist (right)
    ("Pushups/1.jpg", "pushup_bottom", (12, 14, 16)),
    ("Dumbbell_Lunges/0.jpg", "lunge_start", (23, 25, 27)),
    ("Dumbbell_Lunges/1.jpg", "lunge_bottom", (23, 25, 27)),
    ("Dumbbell_Shoulder_Press/0.jpg", "press_start", (11, 13, 15)),
    ("Dumbbell_Shoulder_Press/1.jpg", "press_top", (11, 13, 15)),
]


def calculate_angle(a, b, c) -> float:
    """Computes interior joint angle (degrees) at vertex b from 2D landmarks a, b, c."""
    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = abs(radians * 180.0 / math.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle


class ROMRepCounter:
    """Finite-State-Machine rep counter that only counts reps hitting target ROM."""
    def __init__(self, up_threshold: float, down_threshold: float, exercise_name: str):
        self.up_threshold = up_threshold
        self.down_threshold = down_threshold
        self.exercise_name = exercise_name
        self.stage = "UP"
        self.reached_target_rom = False
        self.min_angle_seen = 180.0
        self.reps = 0
        self.rejected_incomplete = 0
        self.events = []

    def update(self, angle: float):
        if angle < self.min_angle_seen:
            self.min_angle_seen = angle

        if angle < self.up_threshold - 15 and self.stage == "UP":
            self.stage = "MOVING"
            self.min_angle_seen = angle
            self.reached_target_rom = False

        if angle <= self.down_threshold:
            self.reached_target_rom = True
            self.stage = "DOWN"

        if angle >= self.up_threshold and self.stage in ("DOWN", "MOVING"):
            if self.reached_target_rom:
                self.reps += 1
                self.events.append(f"REP #{self.reps} COUNTED (peak ROM={self.min_angle_seen:.1f} deg)")
            else:
                self.rejected_incomplete += 1
                self.events.append(f"INCOMPLETE REP REJECTED (stopped at {self.min_angle_seen:.1f} deg > target {self.down_threshold} deg)")
            self.stage = "UP"
            self.reached_target_rom = False
            self.min_angle_seen = 180.0


def benchmark_model(model_key: str, model_path: pathlib.Path):
    opts = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    latencies_ms = []
    detected = 0
    angles_out = {}

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        for rel_img, tag, (idx_a, idx_b, idx_c) in TEST_IMAGES:
            img_path = EX_IMG_ROOT / rel_img
            bgr = cv2.imread(str(img_path))
            assert bgr is not None, f"Could not read {img_path}"
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            t0 = time.perf_counter()
            res = landmarker.detect(mp_img)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                detected += 1
                lm = res.pose_landmarks[0]
                a = (lm[idx_a].x, lm[idx_a].y)
                b = (lm[idx_b].x, lm[idx_b].y)
                c = (lm[idx_c].x, lm[idx_c].y)
                angles_out[tag] = round(calculate_angle(a, b, c), 1)
            else:
                angles_out[tag] = None

    avg_ms = sum(latencies_ms) / len(latencies_ms)
    est_fps = 1000.0 / avg_ms
    return {
        "detected": detected,
        "total_images": len(TEST_IMAGES),
        "avg_latency_ms": round(avg_ms, 2),
        "estimated_cpu_fps": round(est_fps, 1),
        "angles_deg": angles_out,
    }


def main():
    results = {}
    for key, path in MODELS.items():
        print(f"=== Benchmarking MediaPipe PoseLandmarker ({key}) ===")
        res = benchmark_model(key, path)
        results[key] = res
        print(f"  Detected: {res['detected']}/{res['total_images']} images | Avg latency: {res['avg_latency_ms']} ms (~{res['estimated_cpu_fps']} FPS)")
        print(f"  Sample computed joint angles: {res['angles_deg']}")

    # Unit test ROM Rep Counter FSM
    print("\n=== Testing ROM Finite-State-Machine Rep Counter ===")
    # Squat: up >= 160, target down <= 95. Feed 3 full reps + 2 shallow half-reps (125 deg)
    squat_seq = [
        172, 140, 110, 88, 120, 168,   # Full rep 1 (88 <= 95)
        170, 145, 125, 145, 170,       # Shallow half-rep (125 > 95) -> REJECT
        169, 130, 92, 135, 165,        # Full rep 2 (92 <= 95)
        170, 150, 122, 148, 171,       # Shallow half-rep (122 > 95) -> REJECT
        170, 130, 85, 128, 166,        # Full rep 3 (85 <= 95)
    ]
    squat_counter = ROMRepCounter(up_threshold=160.0, down_threshold=95.0, exercise_name="Squat")
    for ang in squat_seq:
        squat_counter.update(ang)
    assert squat_counter.reps == 3, f"Expected 3 squat reps, got {squat_counter.reps}"
    assert squat_counter.rejected_incomplete == 2, f"Expected 2 rejected, got {squat_counter.rejected_incomplete}"
    print(f"  Squat FSM: counted={squat_counter.reps}, rejected_incomplete={squat_counter.rejected_incomplete} -> PASS")

    # Bicep Curl: up >= 155, target down <= 45. Feed 3 full curls + 2 half curls (80 deg)
    curl_seq = [
        168, 120, 75, 38, 95, 162,     # Full curl 1
        165, 115, 82, 120, 160,        # Half curl -> REJECT
        166, 110, 42, 100, 158,        # Full curl 2
        164, 120, 78, 118, 161,        # Half curl -> REJECT
        165, 105, 35, 90, 160,         # Full curl 3
    ]
    curl_counter = ROMRepCounter(up_threshold=155.0, down_threshold=45.0, exercise_name="Bicep Curl")
    for ang in curl_seq:
        curl_counter.update(ang)
    assert curl_counter.reps == 3, f"Expected 3 curl reps, got {curl_counter.reps}"
    assert curl_counter.rejected_incomplete == 2, f"Expected 2 rejected, got {curl_counter.rejected_incomplete}"
    print(f"  Curl FSM:  counted={curl_counter.reps}, rejected_incomplete={curl_counter.rejected_incomplete} -> PASS")

    results["rom_fsm_tests"] = {
        "squat": {"counted": squat_counter.reps, "rejected": squat_counter.rejected_incomplete, "events": squat_counter.events},
        "curl": {"counted": curl_counter.reps, "rejected": curl_counter.rejected_incomplete, "events": curl_counter.events},
    }
    out_path = BASE / "tests" / "test_3_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nTest 3 PASSED! Results saved to {out_path}")


if __name__ == "__main__":
    main()
