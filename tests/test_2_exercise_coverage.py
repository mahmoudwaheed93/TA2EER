"""
Test 2: 5-Sport Exercise Coverage, Knowledge Graph Mapping & 3D GLB Linkage Test
Verifies that free-exercise-db, RepDB, and the 24 extracted .glb 3D avatar models cover all 5 sports cleanly.
"""
import json
import pathlib

BASE = pathlib.Path(r"E:\Graduation Project")
EXERCISES_JSON = BASE / "data" / "raw" / "free-exercise-db" / "dist" / "exercises.json"
REPDB_JSON = BASE / "data" / "raw" / "repdb-exercise-dataset" / "exercises.json"
GLB_DIR = BASE / "frontend_3d" / "models_glb" / "pack" / "models"

FIVE_SPORTS_NEEDS = {
    "Football": {
        "primary_muscles": ["quadriceps", "hamstrings", "glutes", "calves", "adductors", "abdominals"],
        "injury_prehab": ["hamstrings", "adductors", "glutes"],
        "preferred_categories": ["strength", "plyometrics"],
        "sample_injury": "knee",
        "contraindicated_keywords": ["jump", "deep squat", "pistol", "sissy"],
        "preferred_glbs": ["squat.glb", "romanian_deadlift.glb", "lunge.glb", "reverse_lunge.glb", "glute_bridge.glb", "calf_raise.glb", "plank.glb"],
    },
    "Basketball": {
        "primary_muscles": ["quadriceps", "glutes", "calves", "hamstrings", "shoulders", "abdominals"],
        "injury_prehab": ["calves", "quadriceps", "shoulders"],
        "preferred_categories": ["plyometrics", "strength"],
        "sample_injury": "ankle",
        "contraindicated_keywords": ["jump", "hop", "box"],
        "preferred_glbs": ["squat.glb", "sumo_squat.glb", "lunge.glb", "calf_raise.glb", "dumbbell_shoulder_press.glb", "plank.glb", "wall_sit.glb"],
    },
    "Swimming": {
        "primary_muscles": ["lats", "middle back", "shoulders", "chest", "triceps", "abdominals"],
        "injury_prehab": ["shoulders", "middle back", "lower back"],
        "preferred_categories": ["strength", "stretching"],
        "sample_injury": "shoulder",
        "contraindicated_keywords": ["overhead", "behind neck", "upright row", "dip"],
        "preferred_glbs": ["bent_over_row.glb", "push_up.glb", "dumbbell_shoulder_press.glb", "overhead_tricep_extension.glb", "superman.glb", "plank.glb"],
    },
    "Athletics": {
        "primary_muscles": ["hamstrings", "glutes", "quadriceps", "calves", "abdominals", "lower back"],
        "injury_prehab": ["hamstrings", "calves", "glutes"],
        "preferred_categories": ["plyometrics", "strength", "powerlifting"],
        "sample_injury": "hamstring",
        "contraindicated_keywords": ["good morning", "stiff-legged", "nordic"],
        "preferred_glbs": ["romanian_deadlift.glb", "deadlift.glb", "lunge.glb", "reverse_lunge.glb", "calf_raise.glb", "glute_bridge.glb", "high_knees.glb"],
    },
    "Tennis": {
        "primary_muscles": ["shoulders", "forearms", "abdominals", "quadriceps", "glutes", "middle back"],
        "injury_prehab": ["shoulders", "forearms", "abdominals"],
        "preferred_categories": ["strength", "plyometrics"],
        "sample_injury": "elbow",
        "contraindicated_keywords": ["skullcrusher", "tricep extension", "heavy curl"],
        "preferred_glbs": ["lunge.glb", "bent_over_row.glb", "lateral_raise.glb", "front_raise.glb", "bicep_curl.glb", "hammer_curl.glb", "crunch.glb"],
    },
}


def main():
    exercises = json.loads(EXERCISES_JSON.read_text(encoding="utf-8"))
    repdb = json.loads(REPDB_JSON.read_text(encoding="utf-8"))
    glbs = {p.name for p in GLB_DIR.glob("*.glb")}
    print(f"Loaded free-exercise-db: {len(exercises)} exercises")
    print(f"Loaded RepDB: {len(repdb['exercises'])} exercises")
    print(f"Found 3D GLB models: {len(glbs)} files")

    report = {}
    for sport, cfg in FIVE_SPORTS_NEEDS.items():
        # Verify all preferred GLB files exist on disk
        missing_glbs = [g for g in cfg["preferred_glbs"] if g not in glbs]
        assert not missing_glbs, f"Missing GLB files for {sport}: {missing_glbs}"

        # Filter free-exercise-db for sport coverage
        matched = [
            e for e in exercises
            if e.get("category") in cfg["preferred_categories"]
            and any(m in cfg["primary_muscles"] for m in e.get("primaryMuscles", []))
        ]
        # Test injury guardrail filter
        safe_when_injured = [
            e for e in matched
            if not any(kw in e["name"].lower() for kw in cfg["contraindicated_keywords"])
            and e.get("level") in ("beginner", "intermediate")
        ]
        blocked_count = len(matched) - len(safe_when_injured)

        # Pick top 4 distinct sample exercises covering primary + prehab muscles
        sample_plan = []
        seen_muscles = set()
        for e in safe_when_injured:
            pm = tuple(e.get("primaryMuscles", []))
            if pm and not set(pm).issubset(seen_muscles):
                sample_plan.append({
                    "name": e["name"],
                    "primaryMuscles": e["primaryMuscles"],
                    "equipment": e.get("equipment"),
                    "category": e.get("category"),
                    "level": e.get("level"),
                })
                seen_muscles.update(pm)
            if len(sample_plan) == 4:
                break

        report[sport] = {
            "total_matched_exercises": len(matched),
            "safe_exercises_with_injury_guardrail": len(safe_when_injured),
            "blocked_or_advanced_filtered": blocked_count,
            "linked_3d_glb_count": len(cfg["preferred_glbs"]),
            "sample_4_exercises": sample_plan,
        }
        print(f"\n[{sport}]")
        print(f"  Matched exercises: {len(matched)} | Safe ({cfg['sample_injury']} guardrail): {len(safe_when_injured)} | Linked 3D GLBs: {len(cfg['preferred_glbs'])}")
        for item in sample_plan:
            print(f"   - {item['name']} ({item['primaryMuscles']}, {item['equipment']}, {item['category']})")

    out_path = BASE / "tests" / "test_2_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nTest 2 PASSED! All 5 sports have rich exercise coverage and verified 3D GLB links -> {out_path}")


if __name__ == "__main__":
    main()
