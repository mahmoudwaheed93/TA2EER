"""TA2EER AI Microservice (FastAPI) for Backend Handoff."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

ROOT = Path(r"E:\Graduation Project")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.adaptation.rl_adapter import compute_adaptation
from ml.anatomy.muscle_mapper import map_exercise_id_to_3d
from ml.chatbot.rag_coach import answer_query
from ml.profiling.phv_and_risk import analyze_athlete_profile
from ml.recommender.nutrition_planner import generate_nutrition_plan
from ml.recommender.workout_planner import generate_weekly_plan, swap_exercise
from ml.vision.pose_counter import (
    RepCounterFSM,
    analyze_base64_frame,
    analyze_image_bytes,
    analyze_landmarks,
    get_default_processor,
)

EXERCISES_PATH = ROOT / "data" / "processed" / "exercises_master.json"
SPORTS_PATH = ROOT / "data" / "knowledge_graph" / "sport_demands.json"

app = FastAPI(title="TA2EER AI Engine", version="1.0.0")


class ProfileRequest(BaseModel):
    age: float = Field(20.0, gt=0, le=120)
    sex: str = "male"
    height_cm: float = Field(178.0, gt=0, le=260)
    weight_kg: float = Field(74.0, gt=0, le=350)
    sitting_height_cm: float | None = Field(None, gt=0, le=160)
    training_age_months: int = Field(12, ge=0)
    weekly_load_hours: float = Field(5.0, ge=0)
    injury_history: list[str] = Field(default_factory=list)


class PlanRequest(BaseModel):
    sport: str = "Football"
    goal: str = "strength"
    days_per_week: int = Field(3, ge=1, le=7)
    experience_tier: str = "intermediate"
    equipment: list[str] | None = None
    contraindications: list[str] = Field(default_factory=list)
    axial_load_restricted: bool = False


class SwapRequest(BaseModel):
    exercise_id: str
    reason: str = ""
    equipment: list[str] | None = None
    contraindications: list[str] = Field(default_factory=list)
    axial_load_restricted: bool = False
    experience_tier: str = "intermediate"
    top_k: int = Field(5, ge=1, le=10)


class NutritionRequest(BaseModel):
    weight_kg: float = Field(74.0, gt=0, le=350)
    height_cm: float = Field(178.0, gt=0, le=260)
    age: int = Field(20, gt=0, le=120)
    sex: str = "male"
    goal: str = "performance"
    training_days_per_week: int = Field(4, ge=0, le=14)


class AdaptRequest(BaseModel):
    sleep_hrs: float = Field(7.5, ge=0, le=24)
    soreness_1_10: int = Field(3, ge=1, le=10)
    rpe_avg: float = Field(7.0, ge=1, le=10)
    acute_load: float = Field(400.0, ge=0)
    chronic_load: float = Field(380.0, ge=0)
    phv_stage: str = "Post-PHV"
    sport: str = "Football"
    previous_performance: float | None = None
    training_frequency_per_week: float | None = None
    training_intensity_pct: float | None = None
    training_duration_min: float | None = None
    resting_hr_bpm: float | None = None
    hrv_ms: float | None = None
    rom_completion_rate: float | None = None
    rejected_reps: int = 0


class ChatRequest(BaseModel):
    query: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "TA2EER AI Engine"}


@app.get("/api/v1/sports")
def list_sports() -> dict[str, Any]:
    sports = json.loads(SPORTS_PATH.read_text(encoding="utf-8"))
    return {"count": len(sports), "sports": sports}


@app.get("/api/v1/exercises")
def list_exercises(
    equipment: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    exercises = json.loads(EXERCISES_PATH.read_text(encoding="utf-8"))
    if equipment:
        eq_l = equipment.lower()
        exercises = [e for e in exercises if str(e.get("equipment", "")).lower() == eq_l]
    total = len(exercises)
    return {"total": total, "limit": limit, "offset": offset, "exercises": exercises[offset : offset + limit]}


@app.get("/api/v1/exercises/{exercise_id}")
def get_exercise(exercise_id: str) -> dict[str, Any]:
    exercises = json.loads(EXERCISES_PATH.read_text(encoding="utf-8"))
    for ex in exercises:
        if ex["id"] == exercise_id:
            return ex
    raise HTTPException(status_code=404, detail="Exercise not found")


@app.post("/api/v1/profile/analyze")
def profile_analyze(req: ProfileRequest) -> dict[str, Any]:
    return analyze_athlete_profile(req.model_dump())


@app.post("/api/v1/recommend/plan")
def recommend_plan(req: PlanRequest) -> dict[str, Any]:
    return generate_weekly_plan(**req.model_dump())


@app.post("/api/v1/recommend/swap")
@app.post("/api/v1/recommend/swap-exercise")
def recommend_swap(req: SwapRequest) -> dict[str, Any]:
    return swap_exercise(
        exercise_id=req.exercise_id,
        reason=req.reason,
        athlete_profile={"experience_tier": req.experience_tier},
        contraindications=req.contraindications,
        axial_load_restricted=req.axial_load_restricted,
        equipment=req.equipment,
        top_k=req.top_k,
    )


@app.post("/api/v1/nutrition/plan")
def nutrition_plan(req: NutritionRequest) -> dict[str, Any]:
    return generate_nutrition_plan(**req.model_dump())


@app.post("/api/v1/adapt/log-session")
def adapt_session(req: AdaptRequest) -> dict[str, Any]:
    return compute_adaptation(**req.model_dump())


@app.get("/api/v1/anatomy/map/{exercise_id}")
def anatomy_map(exercise_id: str) -> dict[str, Any]:
    res = map_exercise_id_to_3d(exercise_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Exercise not found")
    return res


@app.post("/api/v1/chat/query")
def chat_query(req: ChatRequest) -> dict[str, Any]:
    return answer_query(req.query)


@app.post("/api/v1/vision/analyze-frame")
async def vision_analyze_frame(
    request: Request,
    file: UploadFile | None = File(None),
    exercise_id: str = Form("squat"),
) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        ex_id = body.get("exercise_id", "squat")
        if "frame_b64" in body:
            try:
                return analyze_base64_frame(body["frame_b64"], exercise_id=ex_id)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image frame: {exc}") from exc
        if "landmarks" in body:
            return analyze_landmarks(body["landmarks"], exercise_id=ex_id)
        raise HTTPException(status_code=422, detail="Provide frame_b64 or landmarks")

    if file is None:
        raise HTTPException(status_code=422, detail="No image file uploaded")
    raw_bytes = await file.read()
    try:
        res = analyze_image_bytes(raw_bytes, exercise_id=exercise_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image bytes: {exc}") from exc
    if res.get("error"):
        raise HTTPException(status_code=400, detail=str(res["error"]))
    return res


@app.websocket("/api/v1/vision/stream/{exercise_id}")
async def vision_stream(websocket: WebSocket, exercise_id: str) -> None:
    await websocket.accept()
    fsm = RepCounterFSM()
    processor = get_default_processor()
    session_id = f"ws_{id(websocket)}"
    try:
        while True:
            data = await websocket.receive_json()
            if "frame_b64" in data:
                try:
                    res = processor.process_base64(data["frame_b64"], exercise_id=exercise_id, session_id=session_id)
                except Exception as exc:
                    res = {"error": str(exc), "rep_count": 0}
                await websocket.send_json({"exercise_id": exercise_id, **res})
            elif "landmarks" in data:
                res = processor.process_landmarks(data["landmarks"], exercise_id=exercise_id, session_id=session_id)
                await websocket.send_json({"exercise_id": exercise_id, **res})
            else:
                angle = float(data.get("angle", 170.0))
                await websocket.send_json({"exercise_id": exercise_id, **fsm.update(angle)})
    except WebSocketDisconnect:
        pass
