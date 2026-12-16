"""Recommender package: sport-specific workout planner, exercise swapper, and Egyptian nutrition planner."""
from __future__ import annotations

from ml.recommender.nutrition_planner import generate_nutrition_plan
from ml.recommender.workout_planner import generate_weekly_plan, swap_exercise

__all__ = [
    "generate_nutrition_plan",
    "generate_weekly_plan",
    "swap_exercise",
]
