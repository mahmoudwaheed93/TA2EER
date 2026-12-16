"""Reproducible ML training entrypoint producing all 5 .joblib artifacts and models/model_manifest.json."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("TA2EER_ROOT", Path(__file__).resolve().parents[2]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.training.common import get_root
from ml.training.train_athlete_models import train_athlete_models
from ml.training.train_gym_models import train_gym_models


def main() -> dict[str, Any]:
    root = get_root()
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    athlete_meta = train_athlete_models(root, models_dir)
    gym_meta = train_gym_models(root, models_dir)

    manifest = {
        "version": "1.0.0",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "excluded_datasets": {
            "data/raw/kaggle_college_injury/sports_injury_detection_dataset.csv": (
                "Excluded from production injury risk model because after removing leaky "
                "Injury_Risk_Score, 5-fold CV accuracy on balanced binary Injury_Occurred "
                "is near random chance (0.557-0.580)."
            )
        },
        "models": {
            **athlete_meta,
            **gym_meta,
        },
    }

    manifest_path = models_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Trained and saved all 5 production ML artifacts + model_manifest.json:")
    for name, info in manifest["models"].items():
        print(f"  - {name}: {info['path']} | metrics={info['metrics']}")
    return manifest


if __name__ == "__main__":
    main()
