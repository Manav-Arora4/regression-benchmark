"""Project-level configuration."""

from pathlib import Path

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
TARGET_COLUMN: str = "arr_delay"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DATA_PATH = DATA_DIR / "flight_data_2024.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_flight_delay.csv"
FEATURE_MATRIX_PATH = DATA_DIR / "feature_matrix.csv"
RESULTS_PATH = MODELS_DIR / "model_results.csv"

DROP_ALWAYS = {
    "",
    "unnamed: 0",
}

# Columns that are unavailable before or at departure, or directly encode the target.
LEAKAGE_COLUMNS = {
    "arr_delay",
    "arr_delay_new",
    "arr_del15",
    "arrival_delay",
    "actual_elapsed_time",
    "air_time",
    "arr_time",
    "actual_arr_time",
    "wheels_off",
    "wheels_on",
    "taxi_out",
    "taxi_in",
    "carrier_delay",
    "weather_delay",
    "nas_delay",
    "security_delay",
    "late_aircraft_delay",
    "diverted",
    "cancelled",
    "cancellation_code",
}

ID_LIKE_COLUMNS = {
    "fl_date",
    "tail_num",
    "flight_num",
    "op_carrier_fl_num",
}
