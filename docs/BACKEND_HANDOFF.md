# TA2EER AI Engine — Backend Handoff Guide

## 1. Run Command
Start the FastAPI AI microservice from `E:\Graduation Project`:
```powershell
& "E:\Graduation Project\.venv\Scripts\uvicorn.exe" backend.app.main:app --app-dir "E:\Graduation Project" --host 0.0.0.0 --port 8000
```
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
- **Health Check:** `GET /health`

## 2. API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service health check |
| `/api/v1/sports` | `GET` | List all 13 supported sports + Arabic names + demand vectors |
| `/api/v1/exercises` | `GET` | Paginated exercise catalog (`?equipment=&limit=50&offset=0`) |
| `/api/v1/exercises/{exercise_id}` | `GET` | Single exercise details |
| `/api/v1/profile/analyze` | `POST` | Mirwald PHV stage + trained XGBoost/RF injury risk + experience tier |
| `/api/v1/recommend/plan` | `POST` | 3-stage hybrid sport-specific weekly gym schedule |
| `/api/v1/recommend/swap` | `POST` | Safe exercise substitution respecting equipment & injuries |
| `/api/v1/nutrition/plan` | `POST` | Mifflin-St Jeor TDEE/macros + Egyptian meal plan with Arabic prep |
| `/api/v1/adapt/log-session` | `POST` | ACWR, Readiness Score, & weekly load adaptation |
| `/api/v1/anatomy/map/{exercise_id}` | `GET` | 3D GLB mesh highlights (`#FF2A2A` primary, `#FF8C00` secondary) |
| `/api/v1/chat/query` | `POST` | Bilingual (AR/EN) guardrailed RAG chatbot |
| `/api/v1/vision/analyze-frame` | `POST` | Single-frame MediaPipe Pose analysis (`multipart` file or JSON `frame_b64`/`landmarks`) |
| `/api/v1/vision/stream/{exercise_id}` | `WS` | Real-time WebSocket pose & rep counter (`frame_b64`, `landmarks`, or `angle`) |

## 3. Trained Model & Data Artifacts
- `models/pose_landmarker_full.task` & `models/pose_landmarker_lite.task` (MediaPipe Pose)
- `models/*.joblib` (Trained injury risk & performance models)
- `data/processed/exercises_master.json` (1,486 exercises)
- `data/processed/egyptian_meals.json` (Egyptian sports nutrition)
- `data/knowledge_graph/sport_demands.json` (13 sports)
