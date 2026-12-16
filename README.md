# Sport-Specific Physical Development & AI Gym Training System

**Location:** `E:\Graduation Project`

## 1. Environment Ready on This Machine
- **Python Environment:** `E:\Graduation Project\.venv` (**CPython 3.11.17**, managed by `uv`)
  - Activate in PowerShell:
    ```powershell
    & "E:\Graduation Project\.venv\Scripts\Activate.ps1"
    ```
  - Installed packages (`requirements.txt`): `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `joblib`, `matplotlib`, `seaborn`, `networkx`, `fastapi`, `uvicorn`, `pydantic`, `mediapipe==1.2.3`, `opencv-python`, `kagglehub`, `kaggle`, `huggingface-hub`, `ipykernel`.
- **Node.js:** `v24.14.0` (with `three` and `@mediapipe/tasks-vision` in `frontend_3d/`).
- **Git:** `D:\Git\cmd\git.exe` (`2.55.0`).

---

## 2. Downloaded Datasets (`data\raw\`)
1. **`kaggle_gym_members\gym_members_exercise_tracking.csv`** (973 rows, 15 cols)
   - Benchmark dataset from *Frontiers in Artificial Intelligence* (Singh et al., 2026).
2. **`kaggle_athlete_sports\Longitudinal_Athlete_Sports_Performance_RL_Dataset.csv`** (10,000 rows, 36 cols)
   - Covers the **5 core sports**: `Football`, `Basketball`, `Swimming`, `Athletics`, `Tennis` — including `Strength_Score`, `Speed_Score`, `Endurance_Score`, `Fatigue_Score`, `Recovery_Score`, `Training_Type`, `Training_Intensity_pct`, `Training_Risk_Level`.
3. **`kaggle_student_sports\student_sports_performance_Dataset.csv`** (15,000 rows, 18 cols)
   - Covers 8 sports (`Football`, `Basketball`, `Swimming`, `Athletics`, `Volleyball`, `Tennis`, `Badminton`, `Cricket`) with `sprint_speed_kmh`, `jumping_ability_cm`, `flexibility_cm`, `muscular_strength_kg`, `endurance_min`, and `performance_category`.
4. **`kaggle_college_injury\sports_injury_detection_dataset.csv`** (1,000 rows, 13 cols)
   - Physiological & impact-force features with `Injury_Risk_Score` and `Injury_Occurred`.
5. **`free-exercise-db\`** (`yuhonas/free-exercise-db`)
   - 876 structured gym exercises (`dist\exercises.json`) + exercise images.
6. **`repdb-exercise-dataset\`** (`RepDB/exercise-dataset`)
   - 708 structured exercises (`exercises.json`) + vector illustrations.
7. **`hf-gym-exercises\`** (`webbrain-one/gym-exercises`)
   - Structured Hugging Face metadata/README for gym exercises.

---

## 3. Pre-Installed Models & Reference Implementations
- **`models\pose_landmarker_lite.task`** (5.78 MB) & **`models\pose_landmarker_full.task`** (9.40 MB) — Official Google MediaPipe Pose Landmarker models for `mediapipe.tasks` API.
- **`frontend_3d\opengym3d-ref\`** — Reference Three.js `.glb` 3D exercise avatar viewer & exercise pack (`dist\opengym3d-exercise-pack-v1.zip`).
- **`vision_pose\fitness-trainer-ref\`** — Reference pose estimation rep-counting & form checking repository.
- **`docs\`** — Project proposal (`Project_Proposal_EN.pdf`, `Project_Proposal_EN.md`, `Project_Proposal_AR.md`).

---

## 4. Recommended Project Workflow
1. **`ml/`**: Train benchmark ML models (`Random Forest` / `XGBoost`) on `kaggle_gym_members`, `kaggle_athlete_sports`, `kaggle_student_sports`, and `kaggle_college_injury`.
2. **`data/knowledge_graph/`**: Build `sports_needs_matrix.json`, `goals_rules.json`, and `safety_guardrails.json` mapping the 5 sports to `free-exercise-db`.
3. **`backend/`**: Expose `FastAPI` endpoints for athlete profiling, sport-specific workout generation, and safety filtering.
4. **`vision_pose/`**: Implement real-time phone/webcam pose & ROM rep-counting with `MediaPipe PoseLandmarker` (`models/pose_landmarker_full.task`).
5. **`frontend_3d/`**: Build the interactive UI with `Three.js` 3D avatar rotation + live camera tracking.
