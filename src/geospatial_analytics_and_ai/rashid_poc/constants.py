"""Domain constants for the Rashid PoC Dynamic World LULC dataset."""

from pathlib import Path

NUM_CLASSES: int = 5
RAW_NODATA_VALUE: int = 0
TARGET_IGNORE_INDEX: int = -100

CLASS_NAMES: tuple[str, ...] = (
    "Water",
    "Vegetation",
    "Built",
    "Bare",
    "Snow and Ice",
)

CLASS_DESCRIPTIONS: dict[int, str] = {
    0: "Water",
    1: "Vegetation (Trees, Grass, Flooded Vegetation, Crops, Shrub/Scrub)",
    2: "Built",
    3: "Bare",
    4: "Snow and Ice",
}

RAW_CLASS_TO_NAME: dict[int, str] = {
    0: "Outside ROI / NoData",
    1: "Water",
    2: "Vegetation (Trees, Grass, Flooded Vegetation, Crops, Shrub/Scrub)",
    3: "Built",
    4: "Bare",
    5: "Snow and Ice",
}

# Raw GeoTIFF values: 0 -> ignore_index (-100), 1..5 -> zero-indexed classes 0..4.
RAW_TO_TARGET_LUT: tuple[int, ...] = (TARGET_IGNORE_INDEX, 0, 1, 2, 3, 4)

DEFAULT_DATA_DIR: Path = Path("data") / "rashid_poc"
SECONDS_PER_DAY: float = 86400.0
DAYS_PER_YEAR: float = 365.25
DEFAULT_TIME_SCALE_DAYS: float = 30.0
