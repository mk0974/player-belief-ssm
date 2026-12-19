"""Existing metrics, extrapolated to the belief state.

Every function returns (individual, collective): each player's term and the team's value. The classical metric
is the full-information case: build `P` with w = 1 (or H = None) and pass true positions instead of believed
ones. With belief weights and believed positions the same functions give the extrapolated metric.

| metric        | individual                    | collective               | map            |
|---------------|-------------------------------|--------------------------|----------------|
| coverage      | view mask m_j                 | viewers per cell         | sum            |
| belief        | believed density of a team    | mean over observers      | mean           |
| pitch control | ownership P_j                 | team control             | sum            |
| Voronoi       | nearest-player region         | team region              | limit of P     |
| pressure      | P_j at the ball carrier       | team pressure            | sum            |
| xT            | threat in owned space <P_j,x> | <C, x>                   | sum            |
| EPV           | share e_j                     | EPV                      | sum            |
| compactness   | squared distance to centroid  | trace of covariance      | mean           |
| marking       | defender-attacker distance    | nearest defender         | soft-min limit |
"""
from __future__ import annotations

import numpy as np

from .control import ownership


def coverage(masks):
    """masks (J, K) for one team → each player's view and how many teammates see each cell (0 = blind spot)."""
    masks = np.asarray(masks, bool)
    return masks, masks.sum(0)


def pitch_control(P, team):
    """Ownership rows of a team and their sum, the team's pitch control."""
    return P[team], P[team].sum(0)


def voronoi(xy, pts, team, sharpness=0.01):
    """Voronoi regions as the limit of ownership: no reaction, momentum or ball flight, arrival spread → 0,
    claim rates → ∞. Returns each player's region and the team's region as 0/1 fields (off cell edges)."""
    P = ownership(xy, np.zeros_like(xy), np.full(len(xy), 1e3), pts, np.zeros(2), react=0.0,
                  slope=np.pi / (np.sqrt(3) * sharpness), ball_speed=0)
    return pitch_control(P, team)


def pressure(P_carrier, defenders):
    """Each defender's ownership of the ball carrier's location and the team's total.
    Conservation: team pressure = 1 − attacking control at the carrier."""
    return P_carrier[defenders], P_carrier[defenders].sum()


def threat(P, x, team):
    """xT of the space each player owns, <P_j, x>, and the team's, <C, x>."""
    v = P[team] @ x
    return v, v.sum()


def epv(share, q):
    """Share e_j = Σ_a q(a) · share[j, a] of each player in the pass EPV, and EPV = Σ_j e_j."""
    e = share @ q
    return e, e.sum()


def compactness(positions):
    """Squared distance of each player from the centroid and its mean (= trace of the covariance)."""
    d = ((positions - positions.mean(0)) ** 2).sum(1)
    return d, d.mean()


def marking(distances, tau=0.5):
    """Each defender's distance to an attacker and the soft minimum (→ nearest defender as tau → 0)."""
    d = np.asarray(distances, float)
    return d, d.min() - tau * np.log(np.exp(-(d - d.min()) / tau).sum())


def believed_density(beliefs, team):
    """beliefs: one (J, K) belief matrix per observer. Each observer's expected number of `team` players per cell,
    and the observers' mean (the group's shared picture)."""
    d = np.array([b[team].sum(0) for b in beliefs])
    return d, d.mean(0)


def believed_positions(b, cells):
    """Mean of each belief row: where player i thinks each other player is."""
    return b @ cells


def believed_distance(b, cells, origin):
    """Expected distance from origin to each player under belief b (rows over cells)."""
    return b @ np.hypot(*(cells - origin).T)
