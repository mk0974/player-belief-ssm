"""Arrival and ownership: Spearman et al. (2017) per player, with belief entering as a claim-rate weight."""
from __future__ import annotations

import numpy as np

from .belief import head, memory

REACT, SPEED, BALL_SPEED = 0.7, 5.0, 15.0          # reaction time (s), running speed, pass speed (m/s)
SLOPE = np.pi / (np.sqrt(3) * 0.45)                # arrival-time spread, s.d. 0.45 s
RATE, GK_RATE = 4.3, 3.0                           # claim rate (1/s) and goalkeeper multiplier
KAPPA = 0.5                                        # claim-rate weight where the destination is outside a defender's belief
MIN_POSE = 10                                      # measured headings needed in the 3 s window


def ownership(pos, vel, lam, pts, ball, delay=0.0, react=REACT, speed=SPEED, slope=SLOPE, ball_speed=BALL_SPEED,
              steps=300, dt=0.04):
    """P[j, n] = probability that player j is the one who claims a ball played to pts[n].

    Columns sum to 1, so a team's pitch control is the plain sum of its players' rows. `lam` is each player's
    claim rate, shape (J,) or (J, n); belief enters as a multiplier on it and as `delay` on reaction time."""
    lam = np.broadcast_to(np.asarray(lam, float).reshape(len(pos), -1), (len(pos), len(pts)))
    flight = np.hypot(*(pts - ball).T) / ball_speed if ball_speed else np.zeros(len(pts))
    reach = react + np.reshape(delay + np.zeros(len(pos)), (-1, 1)) + np.hypot(
        pts[None, :, 0] - pos[:, None, 0] - react * vel[:, None, 0],
        pts[None, :, 1] - pos[:, None, 1] - react * vel[:, None, 1]) / speed
    P, unclaimed = np.zeros(reach.shape), np.ones(len(pts))
    for s in range(steps):
        hazard = lam / (1 + np.exp(np.clip(slope * (reach - flight - (s + 0.5) * dt), -60, 60)))
        total = hazard.sum(0)
        c = unclaimed * -np.expm1(-dt * total)
        P += c * hazard / np.maximum(total, 1e-300)
        unclaimed = unclaimed - c
    return P / np.maximum(1 - unclaimed, 1e-12)


def rates(gk, w=1.0):
    """Claim rate λ = 4.3 /s, tripled for goalkeepers, times the belief weight w."""
    return RATE * np.where(gk, GK_RATE, 1) * w


def belief_weights(g, H, r, idx, att, pts):
    """w[n, k] = KAPPA where defender n has measured pose and pts[k] was not in his view in the last 3 s, else 1.
    Also returns which players have usable pose and each player's memory (last frame he saw each of idx)."""
    w, known, mem = np.ones((len(idx), len(pts))), np.zeros(len(idx), bool), {}
    for n in range(len(idx)):
        mem[n], count, seen = memory(g, H, r, idx[n], idx, pts)
        known[n] = head(H, r, idx[n]) is not None and count >= MIN_POSE
        if not att[n] and known[n]:
            w[n, ~seen] = KAPPA
    return w, known, mem
