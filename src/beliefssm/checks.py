"""Numerical checks of every individual → collective map and limit in the formulation, on real frames.

    python -m beliefssm.checks        # after beliefssm.study; writes results/checks.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import belief as bel, control as own, data, metrics, study, value as val

MID = 1925299


def published_spearman(att, att_v, att_gk, dfd, dfd_v, dfd_gk, z, ball):
    """The scalar loop this project has used for Spearman et al. (2017); kept here as the reference."""
    flight, step = np.hypot(*(z - ball)) / 15, 0.04
    def odds(p, v, gk):
        return np.exp(own.SLOPE * (0.7 + np.hypot(*(z - p - 0.7 * v).T) / 5 - flight - step / 2)), 4.3 * np.where(gk, 3, 1)
    (ho, hr), (ao, ar) = odds(att, att_v, att_gk), odds(dfd, dfd_v, dfd_gk)
    decay, unclaimed, claimed, scale, t = np.exp(-own.SLOPE * step), 1.0, 0.0, 1.0, 0.0
    while t < 20 and unclaimed > 1e-4:
        hh, ah = np.sum(hr / (1 + ho * scale)), np.sum(ar / (1 + ao * scale))
        c = unclaimed * -np.expm1(-step * (hh + ah))
        claimed, unclaimed = claimed + c * hh / (hh + ah), unclaimed - c
        scale, t = scale * decay, t + step
    return claimed / (1 - unclaimed)


def run(out=Path("results"), cache=data.CACHE):
    """Assert every check and write them to out/checks.csv. Returns the table."""
    out, cache = Path(out), Path(cache)
    g, H = study.load(MID, cache)
    cells, _ = bel.grid(g["pitch"])
    ps = [p for _, p in zip(range(150), val.passes(g))]
    for sample in ps:
        target = np.flatnonzero(sample["idx"] == sample["target"]).item()
        projected = sample["xy"][target] + 0.5 * sample["v"][target]
        np.testing.assert_allclose(sample["z"], projected)
        np.testing.assert_allclose(sample["destinations"][target], projected)
    rows = []
    def check(name, value, limit, larger=False):
        ok = value >= limit if larger else value <= limit
        rows.append(dict(check=name, value=value, limit=("≥ " if larger else "≤ ") + str(limit), passed=bool(ok)))
        assert ok, (name, value, limit)

    # 1. Spearman is the full-information case: summed per-player ownership equals the published team value.
    err = [abs(own.ownership(p["xy"], p["v"], own.rates(p["gk"]), p["z"][None], p["ball"])[p["att"]].sum()
               - published_spearman(p["xy"][p["att"]], p["v"][p["att"]], p["gk"][p["att"]], p["xy"][~p["att"]],
                                    p["v"][~p["att"]], p["gk"][~p["att"]], p["z"], p["ball"])) for p in ps]
    check("Pitch control: sum of player ownership = Spearman team control (150 passes)", max(err), 1e-3)

    # 2. Individual → collective is a plain sum: ownership over all players is 1 in every cell.
    p = ps[40]
    P = own.ownership(p["xy"], p["v"], own.rates(p["gk"]), cells, p["ball"])
    check("Ownership sums to 1 in every cell (1,768 cells)", np.abs(P.sum(0) - 1).max(), 1e-9)

    # 3. Voronoi is the limit: no reaction, no momentum, no ball flight, σ→0, claim rate→∞.
    V = metrics.voronoi(p["xy"], cells, np.ones(len(p["xy"]), bool))[0]
    d = np.sort(np.hypot(*(cells[None] - p["xy"][:, None]).transpose(2, 0, 1)), axis=0)
    clear = d[1] - d[0] > 0.5                                 # cells not within 0.5 m of a Voronoi edge
    nearest = np.hypot(*(cells[None] - p["xy"][:, None]).transpose(2, 0, 1)).argmin(0)
    check("Voronoi limit: owner = nearest player (cells > 0.5 m from an edge)", (V.argmax(0) == nearest)[clear].mean(),
          1.0, larger=True)

    # 4. xT is a resolvent: x = s + T x, with values that are probabilities.
    games = {mid: data.load_match(mid, cache) for mid in data.POSE_MATCHES}
    folds = pd.read_csv(out / "choice_parameters.csv")
    assert len(folds) == 2 and set(folds.test_match) == set(games)
    for fold in folds.itertuples():
        assert fold.test_match != fold.train_match
        train = fold.train_match
        np.testing.assert_allclose(np.load(out / f"xt_test_{fold.test_match}.npy"),
                                   val.fit_xt([games[train]]))
    T, shot = val.xt_system(games.values())
    x = np.load(out / "xt.npy")
    check("xT is the resolvent of the move matrix: |x − (s + T x)|", np.abs(x - (shot + T @ x)).max(), 1e-12)
    check("xT values lie in [0, 1]: largest violation", float(max(0, -x.min(), x.max() - 1)), 0.0)
    # 5. Collective xT = sum of individual xT (threat in the space each player owns).
    s = g["sign"][p["r"], p["passer"]]
    x = x[val.xt_cell(cells, s, g["pitch"])]
    check("Collective xT = Σ individual xT", abs(metrics.threat(P, x, p["att"])[1] - P[p["att"]].sum(0) @ x), 1e-9)
    # Pressure is conserved: team pressure on the carrier = 1 − attacking control there.
    c = np.flatnonzero(p["idx"] == p["passer"])[0]
    Pc = own.ownership(p["xy"], p["v"], own.rates(p["gk"]), p["xy"][c][None], p["ball"])
    check("Pressure = 1 − attacking control at the carrier",
          abs(metrics.pressure(Pc[:, 0], ~p["att"])[1] - (1 - metrics.pitch_control(Pc, p["att"])[1][0])), 1e-9)
    # 6. EPV shares (written by build.py) sum to EPV.
    e = pd.read_csv(out / "epv_passes.csv")
    assert e.id.is_unique and set(e.match) == set(games)
    check("EPV = Σ per-player shares (all passes)", (e.epv - e.sum_of_shares).abs().max(), 1e-9)

    # 7. Observation is a projection of deficient rank; belief rows are distributions.
    n = next(k for k in range(len(p["idx"])) if bel.head(H, p["r"], p["idx"][k]) is not None)
    j, h = p["idx"][n], bel.head(H, p["r"], p["idx"][n])
    now = bel.visible(p["xy"][n], h, cells, bel.others(g, p["r"], j)).astype(float)
    check("Observation mask is idempotent (O² = O)", np.abs(now * now - now).max(), 0.0)
    check("Observation rank / K < 1 (hidden state is rank-deficient)", now.mean(), 0.5)
    last, _, _ = bel.memory(g, H, p["r"], j, p["idx"])
    b = bel.beliefs(g, p["r"], j, p["idx"], last, now.astype(bool), cells)
    visible = np.flatnonzero(last == p["r"])
    assert len(visible)
    nearest_cells = np.linalg.norm(cells[None] - p["xy"][visible, None], axis=2).argmin(1)
    np.testing.assert_array_equal(b[visible, nearest_cells], 1)
    check("Belief rows sum to 1", np.abs(b.sum(1) - 1).max(), 1e-9)

    # 8. Geometry: team compactness is the mean of individual squared distances from the centroid.
    xy = p["xy"][~p["att"] & ~p["gk"]]
    check("Compactness: trace of team covariance = mean individual term",
          abs(np.trace(np.cov(xy.T, bias=True)) - metrics.compactness(xy)[1]), 1e-9)
    # 9. Min/max metrics are zero-temperature limits: soft nearest-defender distance → hard minimum.
    dist = np.hypot(*(xy - p["z"]).T)
    check("Marking: soft-min → nearest defender as τ→0 (τ = 0.01 m)", abs(metrics.marking(dist, 0.01)[1] - dist.min()), 1e-6)

    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "checks.csv", index=False)
    return table


if __name__ == "__main__":
    print(run().to_string(index=False))
