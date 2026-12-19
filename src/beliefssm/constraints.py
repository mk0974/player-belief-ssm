"""Every constraint the model imposes, read from the constants the code uses."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import belief as bel, control as own, value as val


def constraints() -> pd.DataFrame:
    """One row per constraint: what it limits, the value, and where it lives in the code."""
    rows = [
        ("observation", "view cone (full angle)", f"{np.degrees(2 * bel.CONE):.0f}°", "belief.CONE"),
        ("observation", "view range", f"{bel.RANGE:g} m", "belief.RANGE"),
        ("observation", "occluder half-width / end clearance", f"{bel.BODY:g} m / {bel.CLEAR:g} m", "belief.BODY, CLEAR"),
        ("memory", "sightings remembered", f"{bel.MEMORY / 10:g} s", "belief.MEMORY"),
        ("motion", "reachable disc: top speed, acceleration rate", f"{bel.VMAX:g} m/s, {bel.ALPHA:g} /s", "belief.VMAX, ALPHA"),
        ("arrival", "reaction time, running speed, pass speed", f"{own.REACT:g} s, {own.SPEED:g} m/s, {own.BALL_SPEED:g} m/s", "control.REACT, SPEED, BALL_SPEED"),
        ("arrival", "arrival-time spread (s.d.)", "0.45 s", "control.SLOPE"),
        ("claim", "claim rate, goalkeeper multiplier", f"{own.RATE:g} /s, ×{own.GK_RATE:g}", "control.RATE, GK_RATE"),
        ("claim", "weight outside a defender's recent view", f"κ = {own.KAPPA:g}", "control.KAPPA"),
        ("claim", "pose needed for the weight", f"{own.MIN_POSE} headings in 3 s", "control.MIN_POSE"),
        ("action", "head turn per 0.5 s", f"|u| ≤ {np.degrees(bel.TURN):.0f}°", "belief.TURN"),
        ("action", "pass options", f"teammates on the pitch, projected {val.LEAD:g} s ahead", "value.LEAD"),
        ("conservation", "ownership per cell", "Σ_j P_j(k) = 1", "control.ownership"),
        ("conservation", "belief per player", "Σ_k b_ij(k) = 1", "belief.beliefs"),
        ("conservation", "EPV shares", "Σ_j e_j = EPV", "metrics.epv"),
        ("data", "passes kept", f"next possession ≤ {val.MAX_GAP / 10:g} s, ≥ {val.MIN_PLAYERS} players, speeds < {val.MAX_SPEED:g} m/s", "value.passes"),
        ("data", "grid", f"{bel.CELL:g} m cells; xT on {val.NX}×{val.NY}", "belief.CELL, value.NX, NY"),
    ]
    return pd.DataFrame(rows, columns=["kind", "constraint", "value", "code"])
