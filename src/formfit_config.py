"""Project-wide constants shared by the notebooks and the src modules.

Everything that more than one notebook needs lives here so that a value is
defined once. Nothing in this file depends on the data.
"""

FPS = 30.0
DATASET_ID = "w5prmmxyt9"

ANGLES = ["knee_angle", "hip_angle", "trunk_angle"]
ANGLE_TITLES = {
    "knee_angle": "Knee Joint Angle",
    "hip_angle": "Hip Joint Angle",
    "trunk_angle": "Trunk Inclination",
}

# Filename codes and the English class names used throughout the project.
CLASS_CODES = {
    "GB": "Correct Technique",
    "PB": "Rounded Back",
    "LLK": "Knees Beyond Toes",
}
CLASSES = ["Correct Technique", "Knees Beyond Toes", "Rounded Back"]
PALETTE = {
    "Correct Technique": "#2E8B57",
    "Knees Beyond Toes": "#E69F00",
    "Rounded Back": "#D55E00",
}

# Official MyDeadlift participant split (subject-wise, fixed by the authors).
DEV_SUBJECTS = {"S01", "S02", "S03", "S05", "S06"}
TEST_SUBJECTS = {"S04", "S07"}

RANDOM_SEED = 42
SEEDS = [42, 123, 2026]
