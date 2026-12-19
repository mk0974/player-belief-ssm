"""Inputs: any kloppy tracking dataset, plus SkillCorner open data (tracking, dynamic events, head pose).

`from_kloppy` turns a kloppy `TrackingDataset` into the arrays the model uses. `load_match` does that for a
SkillCorner Analytics Cup match straight from GitHub, pinned to one commit. Head pose is optional: without it
every player has full information and the model reduces to Spearman et al. (2017).
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from kloppy import skillcorner
from kloppy.config import config_context
from kloppy.domain import Orientation, PositionType
from kloppy.io import open_as_file

REV = "4340d274572876239c154c90bc507a9b3250a656"   # SkillCorner/opendata commit used for every result
RAW = f"https://raw.githubusercontent.com/SkillCorner/opendata/{REV}/data"
MEDIA = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{REV}/data"
POSE_MATCHES = (1925299, 1996435)                  # the two matches with released head pose
CACHE = Path(".cache")

# Home team's attacking direction (+1 = towards +x) in periods 1 and 2.
HOME_DIRECTION = {Orientation.HOME_AWAY: (1, -1), Orientation.AWAY_HOME: (-1, 1),
                  Orientation.STATIC_HOME_AWAY: (1, 1), Orientation.STATIC_AWAY_HOME: (-1, -1)}


def from_kloppy(dataset, events: pd.DataFrame | None = None) -> dict:
    """Arrays indexed by frame id t and player j (players sorted by id):

    xy (T, J, 2) metres from the centre spot, present (T, J), ball (T, 2) or NaN, clock (T,) period or 0,
    sign (T, J) +1 when j attacks towards +x, home (J,), gk (J,), names {player id: j}, numbers, surnames,
    teams (home, away), match_id, pitch (length, width), events.

    Needs 10 Hz, metric, centred coordinates (kloppy's SkillCorner loader with coordinates="skillcorner").
    """
    meta = dataset.metadata
    if meta.frame_rate != 10:
        raise ValueError(f"expected 10 Hz tracking, got {meta.frame_rate} (load with sample_rate to resample)")
    x = meta.pitch_dimensions.x_dim
    if x.min is None or abs(x.min + x.max) > 1e-6:
        raise ValueError("expected coordinates centred on the pitch, in metres")
    players = sorted((p for t in meta.teams for p in t.players), key=lambda p: int(p.player_id))
    names = {int(p.player_id): j for j, p in enumerate(players)}
    frames = [f for f in dataset.frames if f.period.id in (1, 2)]
    T = max(f.frame_id for f in frames) + 100
    xy = np.zeros((T, len(players), 2), np.float32)
    present = np.zeros((T, len(players)), bool)
    ball = np.full((T, 2), np.nan, np.float32)
    clock = np.zeros(T, np.uint8)
    for f in frames:
        t = f.frame_id
        clock[t] = f.period.id
        for p, d in f.players_data.items():
            if d.coordinates is not None:
                j = names[int(p.player_id)]
                present[t, j] = True
                xy[t, j] = d.coordinates.x, d.coordinates.y
        if f.ball_coordinates is not None:
            ball[t] = f.ball_coordinates.x, f.ball_coordinates.y
    home = np.array([p.team.ground.value == "home" for p in players])
    sign = np.where(home[None, :], 1, -1) * np.r_[1, HOME_DIRECTION[meta.orientation]][clock[:, None]]
    return dict(xy=xy, present=present, ball=ball, clock=clock, sign=sign, home=home,
                gk=np.array([p.starting_position == PositionType.Goalkeeper for p in players]),
                names=names, numbers=[p.jersey_no for p in players],
                surnames=[p.last_name or p.name for p in players], teams=tuple(t.name for t in meta.teams),
                match_id=meta.game_id, pitch=np.array([meta.pitch_dimensions.pitch_length, meta.pitch_dimensions.pitch_width], float),
                events=events)


@contextmanager
def _open(url, cache_dir):
    """Open a local path or URL through kloppy; remote files are cached under cache_dir/kloppy."""
    with config_context("cache", str(cache_dir / "kloppy")), open_as_file(url) as f:
        yield f


@cache
def load_match(match_id: int, cache_dir: Path = CACHE) -> dict:
    """A SkillCorner open-data match: tracking through kloppy, dynamic events from the same commit."""
    match_id = int(match_id)
    base = f"matches/{match_id}/{match_id}"
    with config_context("cache", str(cache_dir / "kloppy")):
        dataset = skillcorner.load(meta_data=f"{RAW}/{base}_match.json",
                                   raw_data=f"{MEDIA}/{base}_tracking_extrapolated.jsonl",
                                   coordinates="skillcorner", include_empty_frames=True)
    with _open(f"{RAW}/{base}_dynamic_events.csv", cache_dir) as f:
        events = pd.read_csv(f, low_memory=False)
    return from_kloppy(dataset, events) | dict(match_id=match_id)


def load_head_pose(match_id: int, g: dict, cache_dir: Path = CACHE) -> np.ndarray | None:
    """Unit head direction H[t, j] from SkillCorner body pose (zero where not measured), or None.

    Heading = nose minus the midpoint of the ears, in the pitch plane, kept when all three joints have
    p90 error ≤ 15 cm and the head geometry is plausible. Pose runs at 25 Hz; frames on the 10 Hz grid are kept.
    """
    target = cache_dir / "pose" / f"{match_id}_heading.npy"
    if target.exists():
        return np.load(target)
    with _open(f"{RAW}/bodypose/MANIFEST.json", cache_dir) as f:
        manifest = json.load(f)
    if str(match_id) not in manifest["matches"]:
        return None
    key = manifest["matches"][str(match_id)]["file"]
    record = manifest["files"][key]
    archive = target.with_name(f"{match_id}.zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urlretrieve(f"{manifest['base_url']}/{key}", archive.with_suffix(".part"))
        archive.with_suffix(".part").replace(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"pose checksum mismatch for {archive}; delete it to download again")
    H = np.zeros_like(g["xy"])
    pattern = re.compile(rb'"frame"\s*:\s*(\d+)')
    with zipfile.ZipFile(archive) as z:
        with z.open(next(n for n in z.namelist() if n.endswith(".jsonl"))) as lines:
            for line in lines:
                frame = int(pattern.search(line[:80])[1])
                if frame % 5 not in (0, 2):
                    continue
                t = (2 * frame + 4) // 5
                data = json.loads(line)
                if g["clock"][t] != data["period"]:
                    continue
                for player in data["player_data"]:
                    joints = player.get("joints") or {}
                    need = [joints.get(k) for k in ("nose", "lEar", "rEar")]
                    if not all(p and p["p90_mae_cm"] is not None and p["p90_mae_cm"] <= 15 for p in need):
                        continue
                    nose, left, right = (np.asarray(p["xyz"][:2]) for p in need)
                    heading = nose - (left + right) / 2
                    width, length = np.hypot(*(right - left)), np.hypot(*heading)
                    if 0.05 <= width <= 0.27 and 0.04 <= length <= 0.28:
                        H[t, g["names"][player["player_id"]]] = heading / length
    np.save(target, H)
    return H
