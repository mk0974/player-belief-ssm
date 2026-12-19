"""Observation and belief: what each player can see now, what he remembers, and where he believes others are.

g is a match from `beliefssm.data`, H its head directions (or None: no pose, so nothing is ever "unseen").
"""
from __future__ import annotations

import numpy as np

CONE, RANGE, MEMORY = np.deg2rad(60), 35.0, 30     # view half-angle, metres, frames (3 s at 10 Hz)
BODY, CLEAR = 0.28, 0.5                            # occluder half-width, min distance from either end (m)
VMAX, ALPHA = 5.7, 1.1                             # Fujimura–Sugihara motion model (m/s, 1/s)
TURN = np.deg2rad(100)                             # 99th percentile of head rotation over 0.5 s
CELL = 2.0                                         # grid spacing (m)


def wrap(a):
    return np.angle(np.exp(1j * np.asarray(a)))


def grid(pitch):
    """Cell centres (K, 2) and the (rows, cols) shape of a ~2 m grid over the pitch."""
    L, W = np.asarray(pitch, float) / 2
    nx, ny = round(2 * L / CELL), round(2 * W / CELL)
    xs, ys = -L + (np.arange(nx) + 0.5) * 2 * L / nx, -W + (np.arange(ny) + 0.5) * 2 * W / ny
    X, Y = np.meshgrid(xs, ys)
    return np.c_[X.ravel(), Y.ravel()], (ny, nx)


def head(H, t, j):
    """Head angle of player j at frame t, or None when not measured."""
    if H is None:
        return None
    h = H[t, j]
    return float(np.arctan2(h[1], h[0])) if h.any() else None


def visible(o, h, pts, blockers):
    """Observation mask m: points within the 120° / 35 m cone from o facing h and not occluded by a player."""
    d = pts - o
    L = np.hypot(d[:, 0], d[:, 1])
    ok = (np.abs(wrap(np.arctan2(d[:, 1], d[:, 0]) - h)) <= CONE) & (L <= RANGE)
    if len(blockers) and ok.any():
        w, u = blockers - o, d / np.maximum(L, 1e-9)[:, None]
        along = u @ w.T
        perp = np.abs(u[:, :1] * w[None, :, 1] - u[:, 1:] * w[None, :, 0])
        ok &= ~((along > CLEAR) & (along < L[:, None] - CLEAR) & (perp < BODY)).any(1)
    return ok


def others(g, f, p):
    """Positions of every present player except p (the potential occluders)."""
    k = np.flatnonzero(g["present"][f])
    return g["xy"][f, k[k != p]].astype(float)


def memory(g, H, r, p, idx, pts=None):
    """Player p's hidden state over the last 3 s before frame r: for each player in idx the last frame he was
    in p's view (-1 = never), the number of frames with measured head pose, and which of `pts` were ever in view."""
    last, n = np.full(len(idx), -1), 0
    seen = np.zeros(0 if pts is None else len(pts), bool)
    for f in range(max(2, r - MEMORY), r + 1):
        if g["clock"][f] != g["clock"][r] or not g["present"][f, p]:
            continue
        h = head(H, f, p)
        if h is None:
            continue
        n += 1
        o, B = g["xy"][f, p].astype(float), others(g, f, p)
        here = g["present"][f, idx] & (idx != p)
        vis = np.zeros(len(idx), bool)
        vis[here] = visible(o, h, g["xy"][f, idx[here]].astype(float), B)
        last[vis] = f
        if pts is not None:
            seen |= visible(o, h, pts, B)
    return last, n, seen


def disc(g, f, j, r):
    """Where player j, last seen at frame f, can be at frame r: Fujimura–Sugihara centre and radius."""
    t = (r - f) / 10
    drift = (1 - np.exp(-ALPHA * t)) / ALPHA
    x0 = g["xy"][f, j].astype(float)
    v0 = (x0 - g["xy"][f - 2, j]) / 0.2 if f >= 2 and g["present"][f - 2, j] else np.zeros(2)
    return x0 + v0 * drift, VMAX * (t - drift)


def beliefs(g, r, p, idx, last, now, pts):
    """b[n, k]: p's belief over cells about each player in idx, the maximum-entropy (uniform) distribution on the
    set of cells consistent with every constraint p has: seen now → that cell; seen within memory → the reachable
    disc since the last sighting; otherwise the pitch; minus the cells p is looking at now and finds empty
    (negative evidence, current view only). If that leaves nothing, the constraint set before negative evidence."""
    b = np.zeros((len(idx), len(pts)))
    for n, j in enumerate(idx):
        if j == p or last[n] == r:
            b[n, np.hypot(*(pts - g["xy"][r, j]).T).argmin()] = 1
            continue
        if last[n] >= 0:
            c, rad = disc(g, last[n], j, r)
            m = np.hypot(*(pts - c).T) <= max(rad, CELL)
            if not m.any():                      # disc centre off the pitch: nearest cell
                m[np.hypot(*(pts - c).T).argmin()] = True
        else:
            m = np.ones(len(pts), bool)
        m = m & ~now if (m & ~now).any() else m
        b[n, m] = 1 / m.sum()
    return b
