"""Project paths and setting shared by every module"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = Path(
    os.environ.get("TRAFFIC_DATA_PATH",PROJECT_DIR / "data" / "traffic_accidents_clean.txt")
)
OUTPUT_DIR = PROJECT_DIR / "outputs"

TARGET = "severity_group"
SEVERITY_ORDER = ["No Injury","Minor","Severe","Fatal"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
MIN_CATEGORY_ROWS = 100

CATEGORICAL_FEATURES = [
    "traffic_control_device", "weather_condition", "lighting_condition",
    "first_crash_type", "trafficway_type", "alignment",
    "roadway_surface_cond", "road_defect", "intersection_related_i",
]
NUMERIC_FEATURES = ["num_units", "crash_hour", "crash_day_of_week", "crash_month"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

CYCLICAL_FEATURES = {
    "crash_hour": (0, 24),
    "crash_day_of_week": (1, 7),
    "crash_month": (1, 12),
}
