"""Value: expected threat as a resolvent, and the pass options that EPV is computed over."""
from __future__ import annotations

import numpy as np
import pandas as pd

NX, NY = 12, 8                                     # xT grid
LEAD = 0.5                                         # receivers are projected this far ahead (s)
MAX_GAP, MIN_PLAYERS, MAX_SPEED = 50, 18, 13.0     # next possession within 5 s, players tracked, m/s


def xt_cell(pts, sign, pitch):
    """Cell index in attack-normalised coordinates (the team attacks toward +x)."""
    L, W = np.asarray(pitch, float) / 2
    i = np.clip(((pts[..., 0] * sign + L) / (2 * L) * NX).astype(int), 0, NX - 1)
    j = np.clip(((pts[..., 1] + W) / (2 * W) * NY).astype(int), 0, NY - 1)
    return j * NX + i


def possessions(g):
    ev = g["events"]
    return ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)


def xt_system(games):
    """Move matrix T (possession-to-possession moves that keep the ball) and shot rate s on a 12×8 grid,
    in attack-normalised coordinates. Left/right mirrored to double the sample."""
    K = NX * NY
    moves, shots, visits = np.zeros((K, K)), np.zeros(K), np.zeros(K)
    for g in games:
        pp = possessions(g)
        for k in range(len(pp)):
            e = pp.iloc[k]
            j = g["names"].get(int(e.player_id))
            f = int(e.frame_start)
            if j is None or not g["present"][f, j]:
                continue
            nxt = pp.iloc[k + 1] if k + 1 < len(pp) else None
            keep = (nxt is not None and nxt.team_id == e.team_id and nxt.period == e.period
                    and nxt.frame_start - e.frame_end <= 50 and int(nxt.player_id) in g["names"])
            for flip in (1, -1):
                a = xt_cell(g["xy"][f, j] * [1, flip], g["sign"][f, j], g["pitch"])
                visits[a] += 1
                if e.end_type == "shot":
                    shots[a] += 1
                elif keep:
                    jn, fn = g["names"][int(nxt.player_id)], int(nxt.frame_start)
                    moves[a, xt_cell(g["xy"][fn, jn] * [1, flip], g["sign"][fn, jn], g["pitch"])] += 1
    n = np.maximum(visits, 1)[:, None]
    return moves / n, shots / n[:, 0]


def fit_xt(games):
    """xT as a resolvent: x = (I − T)⁻¹ s = probability that the possession chain reaches a shot."""
    T, s = xt_system(games)
    return np.linalg.solve(np.eye(len(s)) - T, s)


def passes(g):
    """Tagged passes to a targeted teammate where the next possession starts within 5 s, with ≥ 18 players tracked.
    Every teammate's destination is his position projected 0.5 s at release."""
    pp = possessions(g)
    for _, e in pp.iterrows():
        if e.end_type != "pass" or pd.isna(e.player_targeted_id) or pd.notna(e.game_interruption_after):
            continue
        nxt = pp[(pp.frame_start > e.frame_end) & (pp.period == e.period)].head(1)
        if nxt.empty:
            continue
        nxt = nxt.iloc[0]
        r, arrive = int(e.frame_end), int(nxt.frame_start)
        if arrive - r > MAX_GAP or r < 2 or g["clock"][r - 2] != g["clock"][r]:
            continue
        tj, pj = g["names"].get(int(e.player_targeted_id)), g["names"].get(int(e.player_id))
        if tj is None or pj is None or tj == pj or g["home"][tj] != g["home"][pj]:
            continue
        on = g["present"][r] & g["present"][r - 2]
        if not on[pj] or not on[tj] or on.sum() < MIN_PLAYERS:
            continue
        idx = np.flatnonzero(on)
        xy, v = g["xy"][r, idx].astype(float), (g["xy"][r, idx] - g["xy"][r - 2, idx]).astype(float) / 0.2
        if np.any(np.hypot(*v.T) >= MAX_SPEED):
            continue
        ball = g["ball"][r].astype(float) if np.isfinite(g["ball"][r]).all() else g["xy"][r, pj].astype(float)
        destinations = xy + LEAD * v
        yield dict(match=g["match_id"], event=e.event_id, r=r, won=int(nxt.team_id == e.team_id), passer=pj,
                   target=tj, idx=idx, xy=xy, v=v, gk=g["gk"][idx], att=g["home"][idx] == g["home"][pj],
                   ball=ball, destinations=destinations, z=destinations[np.searchsorted(idx, tj)])
