# Sport-Specific Physical Development & Personalized Gym Training Recommendation System

**Project Scope:** A Knowledge-Grounded AI System Targeting Five Distinct Sports to Diagnose Physical Demands, Address Athlete Weaknesses, and Prescribe Goal-Oriented Gym Workouts

---

## 1. Problem Statement

Athletes across different competitive sports (e.g., Football, Basketball, Swimming, Boxing/Combat Sports, and Track Sprinting/Tennis) frequently rely on generic, one-size-fits-all gym routines that ignore the biomechanical, physiological, and injury-prevention demands of their specific sport. Even when athletes turn to modern AI chatbots or standard fitness recommendation apps, three critical gaps emerge:

1. **Lack of Sport-Specific Needs Mapping:** Generic workout generators do not decompose a target sport into its underlying movement vectors, primary/synergistic muscle groups, energy systems, or site-specific injury risks before selecting gym exercises.
2. **Failure to Address Individual Deficits and Goals:** Two athletes in the same sport often have different limiting factors—for example, one may be force-deficient (needing heavy maximal strength training) while another is velocity-deficient (needing high-speed ballistic or plyometric work), or focused on injury resilience rather than hypertrophy.
3. **Safety and Scientific Reliability Risks in Vanilla AI:** A 2026 PRISMA systematic review in *Biology of Sport* (Q1) found that ungrounded Large Language Models (LLMs) produced inferior physiological adaptations compared to human experts in **83% (5 out of 6)** of head-to-head evaluations and exhibited **critical safety flaws in 58% (14 out of 24)** of studies (e.g., prescribing contraindicated exercises).
4. **Heavy Dependency on Expensive Wearables in Academic Models:** Recent high-performing academic frameworks (such as `LLM-SPTRec` in *Scientific Reports*, 2026) rely heavily on multi-million-row longitudinal wearable logs (`SportFit-1M`, including continuous HRV and sleep scores), which are private and unavailable to everyday athletes without continuous smartwatch tracking.

---

## 2. Proposed Solution

We propose a **Knowledge-Grounded, Sport-Specific Gym Recommendation System** focused on **five diverse target sports** (recommended set: **Football/Soccer, Basketball, Swimming, Boxing/Combat Sports, and Track Sprinting or Tennis**).

Instead of generating generic routines from scratch or relying strictly on proprietary wearable logs, our system operates through a structured, scientifically validated **4-layer pipeline**:

1. **Sport Needs Analysis Matrix (5-Sport Ontology):** Each of the 5 sports is decomposed using established Strength & Conditioning (S&C) methodology into:
   * Primary movement patterns & force vectors (e.g., horizontal acceleration, vertical jumping, upper-body pulling, rotational power, unilateral drive).
   * Primary and stabilizing muscle groups heavily loaded in the sport.
   * Predominant energy systems and physical qualities (Maximal Strength, Explosive Power/Speed, Muscular Endurance, Hypertrophy, Joint Stability).
   * Common sport-specific injuries and protective prehab/rehab targets (e.g., hamstring/ACL in football, rotator cuff in swimming, ankle/knee in basketball).
2. **Accessible Athlete Profiling & Goal Capture:** Instead of requiring continuous smartwatch telemetry, the athlete inputs accessible profile metrics (age, sex, height/weight/BMI, training level/experience, injury history, available gym equipment, current baseline test scores or self-assessed weak points, and specific training goal).
3. **Knowledge-Grounded Recommendation Engine (Hybrid ML + SSKG + Rule Guardrails):**
   * Uses a **Sports Science Knowledge Graph (SSKG)** linking *Sports → Physical Attributes/Weaknesses → Muscle Groups → Gym Exercises*.
   * Applies a **Machine Learning layer** (e.g., XGBoost / Random Forest + Content/Similarity Filtering) to rank and select optimal exercises and predict appropriate intensity tiers.
   * Enforces **Evidence-Based Prescription Rules & Safety Guardrails** (derived from *BJSM* 2023 and *Biology of Sport* 2026): e.g., loads >80% 1RM with multi-set weekly frequency for maximal strength, multi-set moderate-to-high proximity to failure for hypertrophy, velocity/ballistic work for speed deficits, and automatic contraindication filtering for active/past injuries.
4. **Closed-Loop Progression:** Logs completed gym sessions (sets, reps, load, RPE) and updates weekly load/volume progression based on athlete feedback and performance gains.

---

## 3. Recent 2026 Research Papers & Benchmarks

Below are the core **2026 peer-reviewed studies** (with verified datasets and reported accuracy/performance metrics) alongside the **foundational sports-science meta-analyses** supporting our design:

### A. Core 2026 AI & Personalized Exercise Recommendation Papers

| Paper & Authors (Year) | Journal & Rank | Dataset Used | Reported Performance / Accuracy | Relevance & Gap Addressed by Our Work |
| :--- | :--- | :--- | :--- | :--- |
| **1. *Knowledge-grounded large language model for personalized sports training plan generation*** (`LLM-SPTRec`) — He, Z., Wang, J., Zhang, B., & Li, Y. (**2026**) — [DOI: 10.1038/s41598-026-37075-z](https://doi.org/10.1038/s41598-026-37075-z) | ***Scientific Reports*** (Nature Portfolio — **Q1**, JIF `4.9`) | **`SportFit-1M`** (>1.25M training logs + >8.9M physiological records; restricted due to privacy, available on request) | • **Goal Alignment (`GAI`):** **`0.91` (91%)** (vs. `0.82` w/o KG)<br>• **Plan Coherence (`PCS`):** **`4.62 / 5`** (vs. `3.15` w/o KG)<br>• **User Satisfaction (`USAT`):** **`4.55 / 5`** (vs. `3.88` w/o KG) | Proves grounding AI in a Sports Science Knowledge Graph (`SSKG`) prevents hallucinations. However, it targets general fitness using private wearable telemetry rather than specific sports-to-gym translation. |
| **2. *An artificial intelligence-based prediction for suitable sport exercise recommendation using BMI and heart rate*** — Ntambara, B., Vincent, S., & Leopord, U. (**2026**) — [DOI: 10.3389/fdata.2026.1927346](https://doi.org/10.3389/fdata.2026.1927346) | ***Frontiers in Big Data*** (Vol. 9 — **Q1/Q2**, JIF ~`3.8`) | **60,000 labeled records** (Age, Sex, BMI, Resting Heart Rate across **13 sport-combination classes**; on request via Frontiers policy) | • **XGBoost Accuracy:** **`99.6%`**<br>• **Precision:** `0.996` \| **Recall:** `0.996`<br>• **F1-Score:** `0.996` \| **ROC-AUC:** `0.992` | Demonstrates that accessible physiological metrics + tree-based ML can accurately map users to sport categories, but it only recommends broad activity classes rather than full gym programs targeting athletic weaknesses. |
| **3. *AI-based personalized exercise and health recommendation system using hybrid modeling*** — Singh, S., Singh, A., Tiwari, A., Gurjar, H., Patel, S., & Kaur, A. (**Nov 2026**) — [DOI: 10.3389/frai.2026.1815026](https://doi.org/10.3389/frai.2026.1815026) | ***Frontiers in Artificial Intelligence*** (**Q1**, JIF ~`4.7–6.7`) | **Gym Members Exercise Dataset** (Public on **Kaggle**, 973 records) | • **Random Forest (Intensity Tier Classification Accuracy):** **`92%` (`0.92`)** (vs. SVM `0.88`, Logistic Regression `0.84`)<br>• **XGBoost Regressor (Calorie Expenditure):** **`R² = 0.91 ± 0.02`** (`MAE = 24.9`, `RMSE = 34.8`) | Validates combining supervised ML, similarity filtering (`KNN`), and rule-based logic on public gym data. However, it does not map gym workouts to the specific demands of competitive sports. |
| **4. *The AI recommendation paradox: a systematic review evaluating the promise, peril, and path forward for large language models in exercise recommendation*** — He, T., Lu, D., Ma, Y., et al. (**2026**) — `DOI: 10.5114/biolsport.2026.158676` (`PMID: 40424584`) | ***Biology of Sport*** (**Q1**, JIF ~`6.4`) | PRISMA systematic review of **24 empirical studies** (2,512 participants) | • Vanilla LLM plans were inferior to human experts in **83% (5/6)** of evaluations.<br>• Critical safety errors occurred in **58% (14/24)** of studies. | Directly justifies our rule-based **Safety Guardrails** ("safety traffic light") and Knowledge Graph design over unconstrained LLM generation. |

### B. Supporting Sports Science & Individualized Gym Training Literature

* **Individualized Force-Velocity Profiling (2026):**
  * Li, Z., et al. (**2026**). *"Effectiveness of Individualized Training Programs Based on the Optimal Force-Velocity Relationship to Develop Athletes' Jump Performance."* ***Journal of Human Kinetics*** (**Q1**, JIF `4.0`), Vol. 100, pp. 219–236 (`DOI: 10.5114/jhk/201963`).
  * Li, G., et al. (**2026**). *"Effect of force-velocity profile-based individualized vs. non-individualized strength training on force-velocity profiles and athletic performance."* ***BMC Sports Science, Medicine and Rehabilitation*** (**Q1**, JIF `3.4`).
  * *Takeaway:* Diagnosing whether an athlete lacks maximal force or contraction velocity and tailoring gym loads accordingly outperforms generic programs.
* **Sport-Specific Resistance Training Transfer (2024):**
  * Makaruk, H., et al. (**2024**). *"The Effects of Resistance Training on Sport-Specific Performance of Elite Athletes."* ***Journal of Human Kinetics*** (**Q1**, JIF `4.0`) — [DOI: 10.5114/jhk/185877](https://doi.org/10.5114/jhk/185877). Showed a large positive overall effect (`SMD = 1.16`) of gym resistance training on on-field sport performance, modulated by athlete competitive level and movement specificity.
* **Evidence-Based Gym Programming Rules (2023):**
  * Currier, B. S., Phillips, S. M., et al. (**2023**). *"Resistance training prescription for muscle strength and hypertrophy in healthy adults: a systematic review and Bayesian network meta-analysis."* ***British Journal of Sports Medicine (BJSM)*** (**Q1**, JIF `15.5`), 57(18), 1211–1220. Quantified optimal load, set volume, and weekly frequency for strength (>80% 1RM, multi-set, ~3x/week) vs. hypertrophy (multi-set, 2–3x/week across loads).
* **Athlete Profiling Framework (2024):**
  * Weakley, J., et al. (**2024**). *"Testing and Profiling Athletes: Recommendations for Test Selection, Implementation, and Maximizing Information."* ***Strength and Conditioning Journal***, 46(2), 159–179.

---

## 4. Available Open Datasets & Direct Links

While `SportFit-1M` (He et al., 2026) and the 60k IoT dataset (Ntambara et al., 2026) are restricted or available only by author request, the following **open, free datasets** provide everything needed to build, train, and test our system immediately:

### 1. User Physiology & Gym Tracking Dataset (Used in *Frontiers in AI*, 2026)
* **Gym Members Exercise Dataset (Kaggle):**
  * **Link:** [https://www.kaggle.com/datasets/valakhorasani/gym-members-exercise-dataset](https://www.kaggle.com/datasets/valakhorasani/gym-members-exercise-dataset)
  * **Contents:** 973 anonymized gym member records including age, gender, weight, height, BMI, resting/average/max BPM, session duration, calories burned, workout type, fat percentage, water intake, workout frequency, and experience level.
  * **Role in Project:** Training and benchmarking the user intensity classification and physiological profiling models (replicating and extending Singh et al., 2026).

### 2. Structured Gym Exercise Libraries (For Knowledge Graph & Exercise Selection)
* **Free Exercise DB (`yuhonas/free-exercise-db` — Public Domain / The Unlicense):**
  * **Link:** [https://github.com/yuhonas/free-exercise-db](https://github.com/yuhonas/free-exercise-db)
  * **Contents:** ~873 exercises in structured JSON (`dist/exercises.json`) covering strength, plyometrics, stretching, powerlifting, weightlifting, and cardio, with `primaryMuscles`, `secondaryMuscles`, `equipment`, `force` (push/pull/static), `mechanic` (compound/isolation), instructions, and images.
* **RepDB Exercise Dataset (`RepDB/exercise-dataset`):**
  * **GitHub Link:** [https://github.com/RepDB/exercise-dataset](https://github.com/RepDB/exercise-dataset)
  * **Hugging Face Link:** [https://huggingface.co/datasets/RepDB/exercise-dataset](https://huggingface.co/datasets/RepDB/exercise-dataset)
  * **Contents:** 700+ clean JSON exercises (strength, stretching, cardio, Olympic lifting, plyometrics) with primary/secondary muscles, equipment tags, and vector illustrations.
* **Exercises Dataset (`hasaneyldrm/exercises-dataset`):**
  * **Link:** [https://github.com/hasaneyldrm/exercises-dataset](https://github.com/hasaneyldrm/exercises-dataset)
  * **Contents:** 1,324+ exercises with target muscles, synergistic muscles, body parts, required equipment, and GIF demonstrations.
* **Gym Exercises (`webbrain-one/gym-exercises`):**
  * **Link:** [https://huggingface.co/datasets/webbrain-one/gym-exercises](https://huggingface.co/datasets/webbrain-one/gym-exercises)
  * **Contents:** Text-structured gym exercise dataset suitable for semantic search, RAG, or LLM fine-tuning.

---

## 5. Methodology & Execution Plan ("How We Will Work")

Our implementation follows **five structured phases**:

### Phase 1: Defining the 5 Target Sports & Building the Needs Analysis Matrix
Select 5 physically diverse sports and construct a peer-reviewed **Sport-to-Gym Needs Matrix**:
1. **Football (Soccer):** Horizontal acceleration, multi-directional agility, lower-body maximal/explosive power; injury focus: hamstrings, groin, ACL.
2. **Basketball:** Vertical jump/plyometrics, lateral deceleration, core & shoulder stability; injury focus: ankle, patellar tendon, ACL.
3. **Swimming:** Upper-body pulling strength (lats, posterior chain), core anti-rotation, muscular endurance; injury focus: rotator cuff / "swimmer's shoulder".
4. **Boxing / Combat Sports:** Rotational power, rapid upper/lower force transfer, anaerobic conditioning, neck/core stability; injury focus: shoulder/wrist/rib stability.
5. **Track Sprinting (or Tennis):** Unilateral lower-body drive, posterior chain RFD, ankle stiffness (or rotational shoulder/core power for Tennis); injury focus: hamstring, Achilles tendon.

### Phase 2: Dataset Ingestion & Sports Science Knowledge Graph (`SSKG`) Construction
* Ingest **Free Exercise DB** (`yuhonas/free-exercise-db`) and/or **RepDB** (`RepDB/exercise-dataset`) into a unified normalized exercise catalog.
* Build a **Knowledge Graph** (e.g., using `Neo4j` or `NetworkX` / structured ontology) linking:
  * `Sport` → `Key Physical Demands` → `Movement Patterns & Target Muscles` → `Recommended Gym Exercises`
  * `Injury Risk / Contraindication` → `Safe Substitutions & Prehab Exercises`
* Integrate **Gym Members Exercise Dataset** (Kaggle) for training baseline user physiological classification models.

### Phase 3: Athlete Profiling & Goal/Deficit Mapping Module
* Collect athlete inputs via a clean interface:
  * Chosen Sport (1 of the 5) + Competitive Level (Beginner / Intermediate / Advanced).
  * Anthropometrics & Readiness (Age, Sex, BMI, Resting HR, Weekly Availability, Available Equipment).
  * Training Goal & Deficit Focus (Maximal Strength, Explosive Power/Speed, Hypertrophy, Muscular Endurance, or Injury Prevention).
  * Past/Active Injuries (for safety filtering).

### Phase 4: Hybrid Recommendation & Safety Engine
* **Step 1 (Benchmark ML Pipeline):** Train and validate **XGBoost** and **Random Forest** models on the Kaggle dataset (targeting benchmark parity with `Singh et al., 2026` at ~92% accuracy) to determine safe training intensity/workload bands.
* **Step 2 (Graph Retrieval + Scoring):** Query the 5-sport `SSKG` to filter and rank gym exercises matching the sport's target muscles, movement vectors, available equipment, and the athlete's specific weak points.
* **Step 3 (Scientific Prescription & Safety Guardrails):**
  * Assign evidence-based sets, reps, %1RM/RPE, and rest intervals (following *BJSM* 2023 & F-v profiling principles).
  * Run a deterministic **Safety Traffic-Light Check** (inspired by *Biology of Sport*, 2026) to block or swap exercises conflicting with reported injuries or beginner skill levels.
  * *(Optional LLM Layer)* If an LLM is used to generate coaching explanations and weekly schedules, strictly ground it via Retrieval-Augmented Generation (RAG) over the `SSKG` output (following `LLM-SPTRec`, 2026).

### Phase 5: Evaluation & Validation Strategy
We will evaluate the completed system along **three complementary dimensions**:
1. **ML Component Metrics:** Accuracy, Precision, Recall, F1-Score, and `R²` / `MAE` via 5-fold stratified cross-validation on the tabular dataset.
2. **Expert Sports Science Validation (Human-in-the-Loop):** Have certified Strength & Conditioning / Sports Science specialists evaluate generated plans across test personas from all 5 sports on **Goal Alignment (`GAI`)**, **Plan Coherence (`PCS`)**, **Sport Specificity**, and **Safety Compliance**.
3. **Ablation Comparison:** Compare our **Knowledge-Grounded 5-Sport System** against a vanilla ungrounded LLM baseline (measuring reduction in unsafe/irrelevant exercises and improvement in sport-goal alignment).

---

## 6. Key References

1. He, Z., Wang, J., Zhang, B., & Li, Y. (2026). Knowledge-grounded large language model for personalized sports training plan generation. *Scientific Reports*, 16, 6793. [https://doi.org/10.1038/s41598-026-37075-z](https://doi.org/10.1038/s41598-026-37075-z)
2. Ntambara, B., Vincent, S., & Leopord, U. (2026). An artificial intelligence-based prediction for suitable sport exercise recommendation using BMI and heart rate. *Frontiers in Big Data*, 9. [https://doi.org/10.3389/fdata.2026.1927346](https://doi.org/10.3389/fdata.2026.1927346)
3. Singh, S., Singh, A., Tiwari, A., Gurjar, H., Patel, S., & Kaur, A. (2026). AI-based personalized exercise and health recommendation system using hybrid modeling. *Frontiers in Artificial Intelligence*, 9, 1815026. [https://doi.org/10.3389/frai.2026.1815026](https://doi.org/10.3389/frai.2026.1815026)
4. He, T., Lu, D., Ma, Y., He, J., Li, D., Li, G., et al. (2026). The AI recommendation paradox: a systematic review evaluating the promise, peril, and path forward for large language models in exercise recommendation. *Biology of Sport*. DOI: `10.5114/biolsport.2026.158676` (`PMID: 40424584`).
5. Li, Z., Zhi, P., Zhang, X., Bai, J., García-Ramos, A., & Janićijević, D. (2026). Effectiveness of Individualized Training Programs Based on the Optimal Force-Velocity Relationship to Develop Athletes' Jump Performance: A Systematic Review with Meta-Analysis. *Journal of Human Kinetics*, 100, 219–236. DOI: `10.5114/jhk/201963`.
6. Li, G., Shen, Y., Lin, J., & Li, W. (2026). Effect of force-velocity profile-based individualized vs. non-individualized strength training on force-velocity profiles and athletic performance: a systematic review and meta-analysis. *BMC Sports Science, Medicine and Rehabilitation*.
7. Makaruk, H., Starzak, M., Tarkowski, P., Sadowski, J., & Winchester, J. (2024). The Effects of Resistance Training on Sport-Specific Performance of Elite Athletes: A Systematic Review with Meta-Analysis. *Journal of Human Kinetics*. [https://doi.org/10.5114/jhk/185877](https://doi.org/10.5114/jhk/185877)
8. Currier, B. S., Phillips, S. M., et al. (2023). Resistance training prescription for muscle strength and hypertrophy in healthy adults: a systematic review and Bayesian network meta-analysis. *British Journal of Sports Medicine*, 57(18), 1211–1220.
9. Weakley, J., Black, G. M., McLaren, S., Scantlebury, S., Suchomel, T. J., McMahon, E., et al. (2024). Testing and Profiling Athletes: Recommendations for Test Selection, Implementation, and Maximizing Information. *Strength and Conditioning Journal*, 46(2), 159–179.
