"""The recordings, and what we know about each one."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import extract_features, read_audio

FOLDER = Path(__file__).parent.parent / "recordings"
SAMSUNG, IPHONE = 0, 1


@dataclass(frozen=True)
class Recording:
    file: str
    phone: int
    microphone: str  # the folder: "pc" or "mac"
    case: bool
    surface: str  # under the phone: "pc" or "table"


RECORDINGS = [
    Recording("pc/android_ssCache_PC", SAMSUNG, "pc", False, "pc"),
    Recording("pc/iphone_ssCache_PC", IPHONE, "pc", False, "pc"),
    Recording("MACVibrations/samsungScPC", SAMSUNG, "mac", False, "pc"),
    Recording("MACVibrations/IphoneScPC", IPHONE, "mac", False, "pc"),
    Recording("pc/android_ssCache_table", SAMSUNG, "pc", False, "table"),
    Recording("pc/iphone_ssCache_table", IPHONE, "pc", False, "table"),
    Recording("MACVibrations/samsungSctable", SAMSUNG, "mac", False, "table"),
    Recording("MACVibrations/IphoneScTable", IPHONE, "mac", False, "table"),
    Recording("pc/android_avecCache_PC", SAMSUNG, "pc", True, "pc"),
    Recording("pc/iphone_avecCache_PC", IPHONE, "pc", True, "pc"),
    Recording("MACVibrations/samsungavecCachePC", SAMSUNG, "mac", True, "pc"),
    Recording("MACVibrations/iphoneavecCachePC", IPHONE, "mac", True, "pc"),
    # There is no iPhone recording for these conditions.
    Recording("pc/android_avecCache_table", SAMSUNG, "pc", True, "table"),
]

# The three groups of the experiment.
SOURCE = [r for r in RECORDINGS if not r.case and r.surface == "pc"]
TARGET = [r for r in RECORDINGS if not r.case and r.surface == "table"]
POOL = [r for r in RECORDINGS if r.case]


def load_all(folder: Path = FOLDER) -> dict[Recording, np.ndarray]:
    """Read each file once. The first version read all files again for each run."""
    return {r: extract_features(read_audio(folder / f"{r.file}.webm")) for r in RECORDINGS}


def stack(features: dict, recordings: list[Recording]) -> tuple[np.ndarray, np.ndarray]:
    """Return the windows and the labels of these recordings."""
    x = np.vstack([features[r] for r in recordings])
    y = np.concatenate([np.full(len(features[r]), r.phone) for r in recordings])
    return x, y
