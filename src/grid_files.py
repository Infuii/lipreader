"""Find the SilentSpeak/EGCLLC files on disk without assuming exact folder depth.

The dataset card describes  lip_images/<speaker>/<video>/<frame>.jpg  and
GRID_alignments/<speaker>/<video>.align, but the Hugging Face viewer shows
extra folders (e.g. GRID_alignments/s1/align/bbaf2n). So we search
recursively and take the speaker from any folder named like "s12".
"""

import os
import re
from pathlib import Path

SPEAKER_RE = re.compile(r"^s(\d+)$")


def speaker_from_path(path: Path) -> str | None:
    """Return 's12' if any folder in the path is named like a GRID speaker."""
    for part in path.parts:
        if SPEAKER_RE.match(part):
            return part
    return None


def find_align_files(align_root: Path) -> dict[tuple[str, str], Path]:
    """Map (speaker, video_id) -> .align file."""
    found = {}
    for p in align_root.rglob("*.align"):
        spk = speaker_from_path(p.relative_to(align_root))
        if spk is not None:
            found[(spk, p.stem)] = p
    return found


def frame_sort_key(name: str) -> int:
    """Frames are named 1.jpg, 2.jpg, ... (maybe zero-padded). Sort numerically."""
    return int(re.sub(r"\D", "", Path(name).stem) or -1)


def find_frame_dirs(image_root: Path) -> dict[tuple[str, str], tuple[Path, int]]:
    """Map (speaker, video_id) -> (folder of frame JPGs, number of frames)."""
    found = {}
    for dirpath, _dirnames, filenames in os.walk(image_root):
        jpgs = [f for f in filenames if f.lower().endswith(".jpg")]
        if not jpgs:
            continue
        d = Path(dirpath)
        spk = speaker_from_path(d.relative_to(image_root))
        if spk is not None:
            found[(spk, d.name)] = (d, len(jpgs))
    return found


def list_frames(frame_dir: Path) -> list[str]:
    """Frame file names in time order."""
    return sorted((f for f in os.listdir(frame_dir) if f.lower().endswith(".jpg")),
                  key=frame_sort_key)


def read_align(path: Path) -> list[tuple[int, int, str]]:
    """Each line of a GRID .align file is:  start end word"""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                rows.append((int(parts[0]), int(parts[1]), parts[2].lower()))
    return rows
