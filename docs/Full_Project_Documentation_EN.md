# Sport-Specific Physical Development & AI Gym Training System — Full Project Documentation

**Project Title:** A Knowledge-Grounded, Multimodal AI System for Sport-Specific Gym Training Prescription, 3D Movement Study, Real-Time Camera Form Tracking, and Schedule-Aware Coaching  
**Target Sports:** Football (Soccer), Basketball, Swimming, Athletics (Running/Track), Tennis  
**Workspace Location:** `E:\Graduation Project`

---

## 1. Executive Summary & Project Vision

Competitive and amateur athletes across distinct sports require vastly different strength, power, endurance, and injury-prevention adaptations in the gym. Yet most athletes follow generic workout templates or query general-purpose AI chatbots that ignore sport biomechanics, individual physical weaknesses, and injury contraindications.

This project delivers an end-to-end **Multimodal AI Physical Development System** targeting **five distinct sports** (`Football`, `Basketball`, `Swimming`, `Athletics`, `Tennis`). Rather than treating AI as an unconstrained text generator, the system integrates:
1. **Predictive Tabular ML Models** (diagnosing intensity tiers, athlete fatigue/training risk, and physical weak points from verified sports datasets).
2. **A 5-Sport Knowledge Graph (`SSKG`) & Safety Engine** (translating sport demands, athlete deficits, and equipment constraints into safe, periodized gym workouts).
3. **Interactive 3D Exercise Avatars** (`Three.js` + 24 animated `.glb` models allowing 360° rotation, zoom, and playback speed control).
4. **Real-Time Phone/Webcam Pose & ROM Tracking** (`MediaPipe PoseLandmarker` using 3D world landmarks to verify Range of Motion and count only biomechanically valid reps).
5. **A Domain-Restricted RAG Coaching Chatbot** (explaining the athlete's schedule, swapping exercises safely, and rejecting out-of-scope or unsafe medical queries).

All AI capabilities are packaged into a clean **FastAPI Microservice** with a documented JSON API Contract for seamless integration by the Backend team.

---

## 2. Problem Statement & Target Users

### 2.1 Core Challenges Addressed
1. **Generic Gym Programming:** Standard fitness plans fail to differentiate between the horizontal acceleration and hamstring demands of Football, the vertical jump mechanics of Basketball, the overhead pulling and shoulder stability needs of Swimming, the unilateral drive of Athletics, and the rotational/shoulder-forearm load of Tennis.
2. **Lack of Individual Deficit Diagnosis:** Two athletes in the same sport often have distinct weaknesses (e.g., force deficiency vs. velocity deficiency, or poor flexibility vs. weak aerobic endurance).
3. **Safety Hazards in Ungrounded LLMs:** A 2026 PRISMA systematic review in *Biology of Sport* (Q1) found vanilla LLM workout plans were inferior to human experts in **83% (5/6)** of evaluations and introduced **critical safety flaws in 58% (14/24)** of studies.
4. **Wearable Telemetry Dependency in Recent Literature:** Frameworks such as `LLM-SPTRec` (*Scientific Reports*, 2026) rely on multi-million-row smartwatch streams (`SportFit-1M`), which are private and inaccessible without continuous wearable ownership.
5. **Improper Exercise Execution & Rep Inflation:** Athletes training alone frequently perform half-reps with insufficient Range of Motion (ROM), diminishing training adaptation and elevating injury risk.

### 2.2 Target Athlete Segments
1. **Amateur, University & Academy Athletes:** Athletes lacking access to dedicated Strength & Conditioning (S&C) specialists.
2. **Performance-Driven Athletes:** Athletes seeking targeted improvement in specific qualities (e.g., sprint speed, vertical jump height, muscular strength, endurance, or flexibility).
3. **Injury-Prevention & Prehab Athletes:** Athletes returning from or protecting against sport-specific common injuries (ACL/hamstring, ankle, rotator cuff, Achilles, elbow) across Beginner, Intermediate, and Advanced levels.

### 2.3 Five Target Sports Matrix

| Sport | Core Physical Demands | Key Target Muscles (`free-exercise-db`) | Primary Injury Focus | Sample Linked 3D `.glb` Exercises |
| :--- | :--- | :--- | :--- | :--- |
| **Football** | Sprint acceleration, multi-directional agility, kicking & deceleration strength | `quadriceps`, `hamstrings`, `glutes`, `calves`, `adductors`, `abdominals` | Hamstring strain, ACL, groin | `squat.glb`, `romanian_deadlift.glb`, `lunge.glb`, `reverse_lunge.glb`, `glute_bridge.glb`, `calf_raise.glb`, `plank.glb` |
| **Basketball** | Vertical jump power (`Plyometrics`), lateral deceleration, landing control | `quadriceps`, `glutes`, `calves`, `hamstrings`, `shoulders`, `abdominals` | Ankle sprain, patellar tendon, ACL | `squat.glb`, `sumo_squat.glb`, `lunge.glb`, `calf_raise.glb`, `dumbbell_shoulder_press.glb`, `plank.glb`, `wall_sit.glb` |
| **Swimming** | Upper-body pulling power, torso anti-rotation, muscular endurance | `lats`, `middle back`, `shoulders`, `chest`, `triceps`, `abdominals` | Swimmer's shoulder (rotator cuff), lower back | `bent_over_row.glb`, `push_up.glb`, `dumbbell_shoulder_press.glb`, `overhead_tricep_extension.glb`, `superman.glb`, `plank.glb` |
| **Athletics** | Unilateral drive, posterior-chain rate of force development, sprint endurance | `hamstrings`, `glutes`, `quadriceps`, `calves`, `abdominals`, `lower back` | Hamstring strain, Achilles tendon, runner's knee | `romanian_deadlift.glb`, `deadlift.glb`, `lunge.glb`, `reverse_lunge.glb`, `calf_raise.glb`, `glute_bridge.glb`, `high_knees.glb` |
| **Tennis** | Rotational core/shoulder power, lateral split-step speed, grip & forearm stability | `shoulders`, `forearms`, `abdominals`, `quadriceps`, `glutes`, `middle back` | Tennis elbow, rotator cuff, ankle | `lunge.glb`, `bent_over_row.glb`, `lateral_raise.glb`, `front_raise.glb`, `bicep_curl.glb`, `hammer_curl.glb`, `crunch.glb` |

---

## 3. Literature Review & Scientific Benchmarks (2023–2026)

### 3.1 Core 2026 AI & Exercise Recommendation Literature

| Study & Authors (Year) | Journal & Rank | Dataset & Scope | Key Reported Metrics | Impact on Our System |
| :--- | :--- | :--- | :--- | :--- |
| **Singh et al. (Nov 2026)** — *AI-based personalized exercise and health recommendation system using hybrid modeling* ([DOI](https://doi.org/10.3389/frai.2026.1815026)) | *Frontiers in Artificial Intelligence* (**Q1**, JIF ~`4.7–6.7`) | **Gym Members Exercise Dataset** (Public Kaggle, `973` rows) | **Random Forest Accuracy = `92%`** (intensity tiers); **XGBoost `R² = 0.91 ± 0.02`** (`MAE = 24.9`) | Direct ML baseline dataset and hybrid ML + rule-based architecture benchmark. |
| **He, Z. et al. (2026)** — *Knowledge-grounded large language model for personalized sports training plan generation* (`LLM-SPTRec`) ([DOI](https://doi.org/10.1038/s41598-026-37075-z)) | *Scientific Reports* (**Q1**, JIF `4.9`) | `SportFit-1M` (>1.25M logs + >8.9M physiological records; restricted) | **Goal Alignment (`GAI`) = `0.91` (`91%`)**, **Plan Coherence (`PCS`) = `4.62/5`**, **User Satisfaction (`USAT`) = `4.55/5`** | Proves grounding generation in a **Sports Science Knowledge Graph (`SSKG`)** eliminates hallucinations vs. vanilla LLMs. |
| **Ntambara et al. (2026)** — *An artificial intelligence-based prediction for suitable sport exercise recommendation using BMI and heart rate* ([DOI](https://doi.org/10.3389/fdata.2026.1927346)) | *Frontiers in Big Data* (Vol. 9 — **Q1/Q2**, JIF ~`3.8`) | `60,000` labeled records (Age, Sex, BMI, RHR across 13 activity classes) | **XGBoost Accuracy = `99.6%`**, Precision/Recall/F1 = `0.996`, ROC-AUC = `0.992` | Confirms high predictive value of accessible physiological markers (`BMI`, `RHR`) without complex wearables. |
| **He, T. et al. (2026)** — *The AI recommendation paradox* (`DOI: 10.5114/biolsport.2026.158676`) | *Biology of Sport* (**Q1**, JIF ~`6.4`) | PRISMA systematic review (`24` studies, `2,512` participants) | Vanilla LLMs inferior in **`83%`** (5/6) trials; **critical safety errors in `58%`** (14/24) | Motivates our deterministic **Safety Traffic-Light Guardrails** and domain-restricted chatbot. |

### 3.2 Supporting Sports Science & Computer Vision Literature
* **Force-Velocity Individualized Training (2026):** Li, Z. et al. (*Journal of Human Kinetics*, **Q1**, Vol. 100, `DOI: 10.5114/jhk/201963`) and Li, G. et al. (*BMC Sports Science, Medicine and Rehabilitation*, **Q1**) demonstrate superior jump and explosive gains when gym loads target individual force vs. velocity deficits.
* **Sport-Specific Resistance Transfer (2024):** Makaruk et al. (*Journal of Human Kinetics*, **Q1**, [DOI](https://doi.org/10.5114/jhk/185877)) report a large overall effect (`SMD = 1.16`) of gym resistance training on sport-specific performance.
* **Resistance Prescription Rules (2023):** Currier, Phillips et al. (*British Journal of Sports Medicine*, **Q1**, JIF `15.5`) establish optimal load/set/frequency rules (>80% 1RM, multi-set, ~3x/week for maximal strength; multi-set 2–3x/week across loads for hypertrophy).
* **Athlete Profiling Framework (2024):** Weakley et al. (*Strength and Conditioning Journal*, 46(2), 159–179) formalize standardized physical testing and needs analysis.
* **Angle-Invariant Exercise Counting (2024):** Riccio (*arXiv:2411.11548*) demonstrates that joint-angle features combined with 3D coordinates overcome camera viewpoint sensitivity in real-time rep counting.

---

## 4. System Architecture & End-to-End AI Workflow

The system follows a **5-layer hybrid architecture** separating **Offline Data/Model Training** (`ml/`) from **Real-Time Inference, Interaction, and Backend API Serving** (`ai_engine/`, `frontend_3d/`, `vision_pose/`, `backend/`).

![End-to-End AI Workflow Architecture](AI_Workflow_Architecture.png)

### Design Philosophy: Trained Models vs. Pre-Trained Models
To balance high accuracy, scientific rigor, and fast delivery:
* **3 Lightweight Tabular ML Models (Trained & Tuned Locally):** Trained directly on our project datasets (`RandomForest`, `XGBoost`, `Ridge`, plus `Sport Percentiles / Cosine Similarity`) and exported as `.joblib` files.
* **2 High-Quality Pre-Trained Foundation Models (Augmented with Custom Logic):**
  1. **Google MediaPipe `PoseLandmarker`** (pre-trained 33-landmark 3D tracker) augmented with 3D joint-angle trigonometry, smoothing, and a **Finite-State-Machine ROM Rep Counter**.
  2. **Pre-Trained LLM** augmented with **RAG over our `SSKG`** and a **Scope Gate** so the chatbot answers strictly within the athlete's schedule and exercise domain.

---

## 5. Datasets & Assets Inventory

All datasets and assets have been downloaded, inspected, and verified locally under `E:\Graduation Project\`:

| Local Path | Source | Size / Schema | Role in Project |
| :--- | :--- | :--- | :--- |
| `data\raw\kaggle_gym_members\gym_members_exercise_tracking.csv` | [Kaggle](https://www.kaggle.com/datasets/valakhorasani/gym-members-exercise-dataset) | `973` rows × `15` cols (`0` nulls) | Benchmark ML: Experience/Intensity classification & Calorie regression |
| `data\raw\kaggle_athlete_sports\Longitudinal_Athlete_Sports_Performance_RL_Dataset.csv` | [Kaggle](https://www.kaggle.com/datasets/ziya07/athlete-sports-performance-dataset) | `10,000` rows × `36` cols (`500` nulls across 5 cols, handled by `SimpleImputer`) | Covers the exact **5 sports** (`Football`, `Basketball`, `Swimming`, `Athletics`, `Tennis`); trains `Training_Risk_Level` & `Next_Performance` models |
| `data\raw\kaggle_student_sports\student_sports_performance_Dataset.csv` | [Kaggle](https://www.kaggle.com/datasets/colabsss/student-sports-performance-dataset) | `15,000` total (`9,335` across the 5 target sports × `18` cols, `0` nulls) | Computes **per-sport percentiles** for sprint, jump, flexibility, strength, and endurance weak-point diagnosis |
| `data\raw\kaggle_college_injury\sports_injury_detection_dataset.csv` | [Kaggle](https://www.kaggle.com/datasets/ziya07/college-sports-injury-detection) | `1,000` rows × `13` cols (`0` nulls) | Evaluated during smoke tests; excluded from primary training due to low signal without leaky score (`58%` accuracy) |
| `data\raw\free-exercise-db\dist\exercises.json` | [GitHub](https://github.com/yuhonas/free-exercise-db) | `876` exercises + images (Public Domain) | Primary structured gym exercise catalog (`primaryMuscles`, `secondaryMuscles`, `equipment`, `level`, `category`, `force`, `mechanic`) |
| `data\raw\repdb-exercise-dataset\exercises.json` | [GitHub](https://github.com/RepDB/exercise-dataset) | `708` exercises + vector graphics | Secondary reference exercise catalog & vector illustrations |
| `data\raw\hf-gym-exercises\` | [Hugging Face](https://huggingface.co/datasets/webbrain-one/gym-exercises) | Structured text metadata | Supplemental exercise text reference |
| `frontend_3d\models_glb\pack\models\*.glb` | [opengym3d](https://github.com/AssiamahS/opengym3d) | `24` rigged animated `.glb` models | Interactive 3D exercise avatar demonstrations in `Three.js` |
| `models\pose_landmarker_lite.task` & `pose_landmarker_full.task` | Google MediaPipe | `5.78 MB` & `9.40 MB` | Offline 33-landmark pose estimation for `mediapipe.tasks` API |

---

## 6. Detailed Design of the 6 AI Modules

### Module 1: Gym Intensity & Calorie Estimation (`ml/`)
* **Models:** `RandomForestClassifier` / `XGBClassifier` (`Experience_Level` / Intensity Tier) and `XGBRegressor` (`Calories_Burned`).
* **Pipeline:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric features, `OneHotEncoder` for categorical `Gender` and `Workout_Type`) inside `scikit-learn` `Pipeline` to guarantee zero data leakage.

### Module 2: Athlete Fatigue Risk & Performance Predictor (`ml/`)
* **Models:** `XGBClassifier` (`Training_Risk_Level`: `Low`, `Moderate`, `High`) and `Ridge` / `XGBRegressor` (`Next_Performance`).
* **Leakage Prevention:** Strictly excludes future-outcome columns (`Next_Performance`, `Next_Fatigue_Score`, `Next_Recovery_Score`, `Performance_Gain`, `Training_Efficiency`, `Multi_Objective_Reward`) during training and inference.
* **Role:** If `Training_Risk_Level == "High"`, the recommendation engine automatically scales down session volume/intensity or substitutes active recovery.

### Module 3: 5-Sport Knowledge Graph, Weakness Profiler & Safety Guardrails (`ai_engine/`)
* **Weakness Profiler:** Compares athlete inputs (`sprint_speed_kmh`, `jumping_ability_cm`, `muscular_strength_kg`, `flexibility_cm`, `endurance_min`) against `sport_benchmarks.json` percentiles for their specific sport to flag the top 2 limiting qualities.
* **Weighted Hybrid Exercise Ranker:** Computes a multi-factor score prioritizing:
  1. Primary & stabilizing muscle match with the sport (`sports_needs_matrix.json`)
  2. Direct boost for flagged weak points
  3. Compound exercise priority (`mechanic == "compound"`) + muscle group diversity (preventing alphabetical or single-exercise bias)
  4. Availability of requested equipment and 3D `.glb` animation linkage
* **Prescription Rules (`goals_rules.json`):** Maps athlete goal (`Maximal Strength`, `Explosive Power`, `Hypertrophy`, `Endurance`, `Injury Prevention`) to evidence-based `sets`, `reps`, `%1RM / RPE`, and `rest_sec`.
* **Safety Traffic-Light (`safety_guardrails.json`):** Blocks contraindicated movements for reported injuries (`knee`, `ankle`, `shoulder`, `hamstring`, `elbow`, `lower_back`) and restricts `expert` exercises for beginners, automatically proposing the closest safe alternative via `Cosine Similarity`.

### Module 4: Interactive 3D Exercise Avatar Viewer (`frontend_3d/`)
* Powered by **`Three.js`** (`GLTFLoader`, `OrbitControls`, `AnimationMixer`).
* Clicking any supported exercise opens an interactive 3D avatar with 360° orbit rotation, zoom, play/pause, speed slider (`0.25x`–`2.0x`), and camera reset.
* Exercises without a `.glb` file fall back gracefully to multi-frame photography and step-by-step instructions from `free-exercise-db`.

### Module 5: Real-Time Camera Pose & ROM Rep Counter (`vision_pose/`)
* **Architecture:** Runs `MediaPipe PoseLandmarker` (`pose_landmarker_full.task` on Python or `@mediapipe/tasks-vision` on mobile/browser client) to avoid streaming raw video frames over the network.
* **3D World Angles:** Uses **`pose_world_landmarks` (3D metric coordinates)** rather than raw 2D `(x, y)` pixel coordinates to eliminate perspective foreshortening errors (particularly on front-facing Squats).
* **FSM ROM Counter (`exercise_rom_rules.json`):** Evaluates a Finite State Machine (`UP` → `MOVING` → `DOWN` → `UP`) per exercise. A repetition is incremented **only** when the athlete reaches the target ROM angle (e.g., `<= 95°` knee flexion for Squat, `<= 45°` elbow flexion for Bicep Curl). Incomplete half-reps trigger corrective visual/audio (`TTS`) feedback instead of incrementing the counter.

### Module 6: Domain-Restricted & Schedule-Aware RAG Chatbot (`ai_engine/chatbot.py`)
* **Scope Gate:** First classifies incoming queries into **In-Scope** (schedule explanation, exercise form/ROM, equipment swap, warm-up/recovery) vs. **Out-of-Scope** (unrelated general topics, programming, politics, or acute medical/pharmacological advice). Out-of-scope prompts receive a polite refusal without invoking unrestricted generation.
* **RAG Context Injection:** For valid queries, injects the athlete's live profile, current weekly schedule, and retrieved exercise details from `exercises_catalog.json` into a pre-trained LLM.
* **Safe Tool Invocation:** Requests like *"the cable machine is busy"* or *"my knee hurts during squats"* trigger `/ai/swap-exercise` rather than allowing the LLM to hallucinate unverified substitutes.

---

## 7. Pre-Build Empirical Smoke Test Results

All four core subsystems were verified with automated tests inside `E:\Graduation Project\tests\` before application development:

### 7.1 Test 1 — Data Audit & Leak-Free 5-Fold CV ML Baselines (`test_1_ml_baseline.py`)

| Dataset | Task | Best Model | Verified 5-Fold CV Result | Engineering Decision |
| :--- | :--- | :--- | :--- | :--- |
| `gym_members` (`n=973`) | Classification (`Experience_Level` 1/2/3) | **Random Forest** | **Accuracy = `88.80%`** \| `F1 = 0.8867` | Validated clean signal; tune further in Phase 2 |
| `gym_members` (`n=973`) | Regression (`Calories_Burned`) | **XGBoost** | **`R² = 0.9874`** \| `MAE = 21.70 kcal` | Strong baseline for session expenditure estimates |
| `athlete_rl` (`n=10,000`) | Classification (`Training_Risk_Level`) | **XGBoost** | **Accuracy = `83.72%`** \| `F1 = 0.8357` | Adopted as primary fatigue/risk model (`SimpleImputer` handles 500 NaNs) |
| `athlete_rl` (`n=10,000`) | Regression (`Next_Performance`) | **Ridge** | **`R² = 0.8375`** \| `MAE = 2.43` | Reliable progression trend predictor |
| `student_sports` (`n=9,335`) | Classification (`performance_category`) | **Logistic Regression** | **Accuracy = `68.85%`** \| `F1 = 0.6890` | Linear boundary confirmed; used primarily for **per-sport percentile weak-point profiling** |
| `college_injury` (`n=1,000`) | Classification (`Injury_Occurred`, excl. leaky score) | Logistic Regression | Accuracy = `58.00%` | **Excluded** from primary training due to noisy synthetic target |

### 7.2 Test 2 — 5-Sport Exercise & 3D `.glb` Coverage (`test_2_exercise_coverage.py`)
* **Catalog Verified:** `876` (`free-exercise-db`) + `708` (`RepDB`) + `24` `.glb` 3D models.
* **Coverage per Sport:**
  * **Football:** `240` matched | `203` safe (knee guardrail) | `7` `.glb` files
  * **Basketball:** `345` matched | `297` safe (ankle guardrail) | `7` `.glb` files
  * **Swimming:** `409` matched | `370` safe (shoulder guardrail) | `6` `.glb` files
  * **Athletics:** `267` matched | `233` safe (hamstring guardrail) | `7` `.glb` files
  * **Tennis:** `344` matched | `320` safe (elbow guardrail) | `7` `.glb` files
* **Insight Caught:** Alphabetical selection surfaced `3/4 Sit-Up` first across sports; resolved by implementing **Weighted Multi-Factor Ranking** in Phase 2.

### 7.3 Test 3 — MediaPipe Pose & ROM FSM Counter (`test_3_mediapipe_pose_rom.py`)
* Evaluated `pose_landmarker_lite.task` and `pose_landmarker_full.task` on **10 real exercise photos**:
  * **`lite`:** **`10/10` (`100%`)** detected | Avg latency `53.97 ms` (~`18.5 FPS` CPU)
  * **`full`:** **`10/10` (`100%`)** detected | Avg latency **`47.22 ms`** (~**`21.2 FPS` CPU**)
* **ROM FSM Unit Test:** Both Squat and Bicep Curl counters accurately counted **`3` valid full reps** and rejected **`2` shallow half-reps** (`100%` pass).
* **Insight Caught:** Front-camera 2D `(x, y)` coordinates overestimated bottom squat knee angle (`147.8°`); resolved by switching live camera calculations to **`pose_world_landmarks` (3D)**.

### 7.4 Test 4 — 3D `.glb` Viewer & HTTP Serving (`test_4_viewer_server.py`)
* Verified `HTTP 200 OK` serving for `viewer_test.html`, `three.module.js` (`658,900` bytes), `OrbitControls.js` (`40,918` bytes), `GLTFLoader.js` (`119,861` bytes), and binary `glTF` headers on all **24 `.glb` files**.

---

## 8. Backend Integration & FastAPI API Contract

The AI subsystem is delivered to the Backend team as a standalone **FastAPI Microservice** (`backend/ai_service.py`) exposing **5 REST endpoints** documented via OpenAPI/Swagger (`/docs`), alongside the static `models_glb/` assets and `exercise_rom_rules.json`.

### 8.1 Endpoint Specifications

#### 1. `POST /ai/diagnose`
Evaluates athlete readiness, weak points, and training risk.
```json
// Request
{
  "sport": "Football",
  "age": 21,
  "gender": "Male",
  "height_cm": 178,
  "weight_kg": 74,
  "resting_bpm": 62,
  "experience_level": 2,
  "sprint_speed_kmh": 24.5,
  "jumping_ability_cm": 44.0,
  "muscular_strength_kg": 72.0,
  "flexibility_cm": 28.0,
  "endurance_min": 42.0,
  "sleep_hours": 6.5,
  "fatigue_score": 58.0,
  "recovery_score": 60.0
}

// Response
{
  "risk_level": "Moderate",
  "intensity_tier": "Intermediate",
  "weak_points": ["flexibility", "jumping_ability"],
  "sport_percentiles": {
    "sprint_speed_kmh": 62,
    "jumping_ability_cm": 34,
    "flexibility_cm": 29,
    "muscular_strength_kg": 58,
    "endurance_min": 65
  },
  "recommended_rpe_range": [7.0, 8.5]
}
```

#### 2. `POST /ai/generate-plan`
Generates a sport-specific, injury-safe weekly gym training plan.
```json
// Request
{
  "athlete_profile": { "sport": "Football", "level": "intermediate", "weak_points": ["jumping_ability"], "risk_level": "Moderate" },
  "goal": "explosive_power",
  "days_per_week": 3,
  "available_equipment": ["barbell", "dumbbell", "body only", "kettlebells"],
  "injuries": ["knee"]
}

// Response (Abbreviated)
{
  "plan_id": "plan_fb_001",
  "safety_applied": ["knee_guardrail"],
  "days": [
    {
      "day": 1,
      "focus": "Posterior Chain & Glute Power (Knee-Safe)",
      "exercises": [
        {
          "exercise_id": "Romanian_Deadlift",
          "name": "Romanian Deadlift",
          "sets": 4,
          "reps": "5-6",
          "rest_sec": 150,
          "target_rpe": 8.0,
          "safety_status": "GREEN",
          "glb_file": "/models_glb/pack/models/romanian_deadlift.glb",
          "rom_rule_id": "romanian_deadlift",
          "images": ["Romanian_Deadlift/0.jpg", "Romanian_Deadlift/1.jpg"],
          "reason": "Targets hamstrings and glutes to boost Football sprint acceleration while avoiding high anterior knee shear."
        }
      ]
    }
  ]
}
```

#### 3. `POST /ai/swap-exercise`
Returns the top 3 safe, equipment-compatible alternatives for an exercise.
```json
// Request
{
  "exercise_id": "Barbell_Squat",
  "reason": "discomfort",
  "athlete_profile": { "sport": "Football", "level": "intermediate", "injuries": ["knee"], "available_equipment": ["dumbbell", "body only"] }
}

// Response
{
  "alternatives": [
    { "exercise_id": "Glute_Bridge", "name": "Glute Bridge", "similarity": 0.87, "glb_file": "/models_glb/pack/models/glute_bridge.glb", "safety_note": "Low knee-joint stress; emphasizes glutes and hamstrings." }
  ]
}
```

#### 4. `POST /ai/adjust-progression`
Closed-loop progression engine consuming actual camera-verified reps and RPE.
```json
// Request
{
  "exercise_id": "Romanian_Deadlift",
  "target_reps": 8,
  "valid_reps_from_cam": 8,
  "rejected_reps": 0,
  "rpe": 7.5,
  "current_load_kg": 60.0
}

// Response
{
  "action": "increase",
  "next_load_kg": 62.5,
  "next_target_reps": 8,
  "coach_note": "All 8 reps met target ROM at moderate RPE; progress load by +2.5 kg next session."
}
```

#### 5. `POST /ai/chat`
Domain-restricted RAG assistant answering strictly in the context of the athlete's training plan.
```json
// Request
{
  "user_message": "Why do I have Romanian Deadlift today?",
  "athlete_profile": { "sport": "Football", "injuries": ["knee"] },
  "current_schedule": { "...": "..." }
}

// Response
{
  "in_scope": true,
  "reply": "Romanian Deadlift strengthens your hamstrings and glutes for faster Football sprints while keeping stress low on your knees.",
  "suggested_action": "open_3d"
}
```

### 8.2 Team Responsibility Matrix

| Component | AI Team (Your Scope) | Backend Developer (Teammate) | Frontend / Mobile |
| :--- | :--- | :--- | :--- |
| **Data & ML** | Data cleaning, `.joblib` training, `SSKG` & rules | Store user profiles & workout history in DB | Input forms & diagnostic dashboard |
| **Plan Engine** | `/ai/generate-plan`, `/ai/swap-exercise`, Safety Gate | Persist generated plans per user ID | Weekly schedule UI |
| **3D & Camera** | `24 .glb` mapping, `exercise_rom_rules.json`, 3D world-angle FSM logic | Serve `.glb` static files & save session rep summaries | Render `Three.js` viewer & run `@mediapipe/tasks-vision` on-device |
| **Chatbot** | Scope Gate + RAG prompt & `/ai/chat` endpoint | Manage chat history & auth tokens | Chat interface |

---

## 9. Local Environment & Directory Layout (`E:\Graduation Project`)

* **Python Runtime:** CPython `3.11.17` installed via `uv` (`E:\Graduation Project\.venv`), Jupyter kernel `grad-project` registered, PowerShell `CurrentUser` policy set to `RemoteSigned`.
* **Node Runtime:** Node.js `v24.14.0` with `three` and `@mediapipe/tasks-vision` installed in `frontend_3d\node_modules`.
* **Directory Tree:**
  * `data\raw\` — Verified Kaggle, GitHub, and Hugging Face raw datasets
  * `data\processed\` — Cleaned catalogs and sport benchmark percentiles (Phase 1 output)
  * `data\knowledge_graph\` — `sports_needs_matrix.json`, `goals_rules.json`, `safety_guardrails.json`
  * `ml\` — Data preparation & model training scripts
  * `models\` — Trained `.joblib` models + `pose_landmarker_lite.task` & `pose_landmarker_full.task`
  * `ai_engine\` — Diagnosis, weighted ranking, safety filter, and scoped RAG chatbot
  * `vision_pose\` — MediaPipe 3D angle & ROM FSM logic + `fitness-trainer-ref`
  * `frontend_3d\` — `viewer_test.html`, 24 `.glb` models (`models_glb\`), `opengym3d-ref`, `node_modules`
  * `backend\` — FastAPI service (`ai_service.py`)
  * `tests\` — Smoke tests (`test_1`–`test_4`) and JSON verification logs
  * `docs\` — Proposals, `AI_Workflow_Architecture.png`, and full documentation

---

## 10. Evaluation & Thesis Validation Plan

1. **Offline ML Validation:** 5-fold cross-validation (`Accuracy`, `F1-Weighted`, `ROC-AUC`, `R²`, `MAE`) comparing `Logistic Regression`, `Random Forest`, `XGBoost`, and `LightGBM` against `Singh et al. (2026)` benchmarks.
2. **Camera Pose & ROM Accuracy:** Evaluate `ROMRepCounter` over real recorded exercise videos across front and 45° camera angles measuring **Rep Counting Accuracy** and **Incomplete-Rep Rejection Rate**.
3. **Human-in-the-Loop Expert Evaluation:** Certified S&C coaches grade generated plans across 15–25 test profiles spanning all 5 sports on **Goal Alignment (`GAI`)**, **Plan Coherence (`PCS`)**, **Sport Specificity**, and **Safety Compliance**.
4. **Ablation Study:** Compare our **Knowledge-Grounded System** vs. an ungrounded vanilla LLM baseline to quantify reductions in unsafe/contraindicated exercise recommendations.

---

## 11. References

1. Singh, S., Singh, A., Tiwari, A., Gurjar, H., Patel, S., & Kaur, A. (2026). AI-based personalized exercise and health recommendation system using hybrid modeling. *Frontiers in Artificial Intelligence*, 9, 1815026. [https://doi.org/10.3389/frai.2026.1815026](https://doi.org/10.3389/frai.2026.1815026)
2. He, Z., Wang, J., Zhang, B., & Li, Y. (2026). Knowledge-grounded large language model for personalized sports training plan generation. *Scientific Reports*, 16, 6793. [https://doi.org/10.1038/s41598-026-37075-z](https://doi.org/10.1038/s41598-026-37075-z)
3. Ntambara, B., Vincent, S., & Leopord, U. (2026). An artificial intelligence-based prediction for suitable sport exercise recommendation using BMI and heart rate. *Frontiers in Big Data*, 9. [https://doi.org/10.3389/fdata.2026.1927346](https://doi.org/10.3389/fdata.2026.1927346)
4. He, T., Lu, D., Ma, Y., He, J., Li, D., Li, G., et al. (2026). The AI recommendation paradox: a systematic review evaluating the promise, peril, and path forward for large language models in exercise recommendation. *Biology of Sport*. DOI: `10.5114/biolsport.2026.158676` (`PMID: 40424584`).
5. Li, Z., Zhi, P., Zhang, X., Bai, J., García-Ramos, A., & Janićijević, D. (2026). Effectiveness of Individualized Training Programs Based on the Optimal Force-Velocity Relationship to Develop Athletes' Jump Performance: A Systematic Review with Meta-Analysis. *Journal of Human Kinetics*, 100, 219–236. DOI: `10.5114/jhk/201963`.
6. Li, G., Shen, Y., Lin, J., & Li, W. (2026). Effect of force-velocity profile-based individualized vs. non-individualized strength training on force-velocity profiles and athletic performance: a systematic review and meta-analysis. *BMC Sports Science, Medicine and Rehabilitation*.
7. Makaruk, H., Starzak, M., Tarkowski, P., Sadowski, J., & Winchester, J. (2024). The Effects of Resistance Training on Sport-Specific Performance of Elite Athletes: A Systematic Review with Meta-Analysis. *Journal of Human Kinetics*. [https://doi.org/10.5114/jhk/185877](https://doi.org/10.5114/jhk/185877)
8. Currier, B. S., Phillips, S. M., et al. (2023). Resistance training prescription for muscle strength and hypertrophy in healthy adults: a systematic review and Bayesian network meta-analysis. *British Journal of Sports Medicine*, 57(18), 1211–1220.
9. Weakley, J., Black, G. M., McLaren, S., Scantlebury, S., Suchomel, T. J., McMahon, E., et al. (2024). Testing and Profiling Athletes: Recommendations for Test Selection, Implementation, and Maximizing Information. *Strength and Conditioning Journal*, 46(2), 159–179.
10. Riccio, R. (2024). Real-Time Fitness Exercise Classification and Counting from Video Frames. *arXiv preprint arXiv:2411.11548*.
