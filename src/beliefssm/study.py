"""Run the belief-state metrics on the two head-pose matches. Writes results/.

    python -m beliefssm.study

Per pass (release frame): pitch control with and without belief, the passer's options and their value,
per-player EPV shares and removal effects, defender reactions, head turns, believed team shape.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import belief as bel, control as own, data, metrics, value as val

MATCHES = data.POSE_MATCHES
TAUS = (0.003, 0.005, 0.01, 0.02, 0.05, 0.1)
KAPPAS_C = (1.0, 0.5, 0.25, 0.1, 0.03)


def load(mid, cache=data.CACHE):
    """Match arrays and head directions."""
    g = data.load_match(mid, cache)
    return g, data.load_head_pose(mid, g, cache)


def study_pass(g, H, p, xt, cells, train_xt=None):
    r, idx, xy, v, gk, att = p["r"], p["idx"], p["xy"], p["v"], p["gk"], p["att"]
    J, dfd, ball, pid = len(idx), ~p["att"], p["ball"], f"{p['match']}_{p['event']}"
    c = int(np.flatnonzero(idx == p["passer"])[0])
    opts = np.flatnonzero(att & (idx != p["passer"]))
    pts = p["destinations"][opts]
    target = int(np.flatnonzero(idx[opts] == p["target"])[0])
    out = dict(id=pid, match=p["match"], won=p["won"], reaction=[], scan=[], shape=[])

    # Each defender's hidden state: was each destination in his view in the last 3 s? is the ball in view now?
    w, known, mem = own.belief_weights(g, H, r, idx, att, pts)
    lam = own.rates(gk)
    P0 = own.ownership(xy, v, lam, pts, ball)                         # Spearman as published
    Pb = own.ownership(xy, v, lam[:, None] * w, pts, ball)            # belief-weighted
    out.update(spearman=P0[att, target].sum(), belief=Pb[att, target].sum())

    # Value of each option, and the same under "remove player j" for every j, plus "remove every outfield defender".
    s = g["sign"][r, p["passer"]]
    attack_cells = val.xt_cell(pts, s, g["pitch"])
    defence_cells = val.xt_cell(pts, -s, g["pitch"])
    x_att, x_opp = xt[attack_cells], xt[defence_cells]
    A = len(opts)
    scen = np.ones((J + 1, J))
    scen[np.arange(J), np.arange(J)] = 0
    scen[J, dfd & ~gk] = 0
    lam_s = (lam[:, None, None] * w[:, None, :] * scen.T[:, :, None]).reshape(J, -1)   # (J, (J+1)·A)
    Ps = own.ownership(xy, v, lam_s, np.tile(pts, (J + 1, 1)), ball).reshape(J, J + 1, A)
    Vs = (Ps[att] * x_att).sum(0) - (Ps[dfd] * x_opp).sum(0)                              # (J+1, A)
    share = np.where(att[:, None], Pb * x_att, -Pb * x_opp)                 # (J, A), sums to V
    share0 = np.where(att[:, None], P0 * x_att, -P0 * x_opp)                # full information
    out.update(V=share.sum(0), share=share, V0=share0.sum(0), share0=share0, Vs=Vs, opts=opts, att=att, gk=gk, c=c,
               tgt=target, known_c=bool(known[c]), seen_opt=mem[c][opts] >= 0)
    # When this match is the training fold, tune with its own grid as well.
    if train_xt is not None:
        out["train_V"] = (Pb[att].sum(0) * train_xt[attack_cells]
                          - Pb[dfd].sum(0) * train_xt[defence_cells])

    for n in range(J):
        j, h = idx[n], bel.head(H, r, idx[n])
        if not known[n]:
            continue
        o, B = xy[n], bel.others(g, r, j)
        # Defender reaction: speed toward the destination over the next 2 s.
        after = [f for f in range(r, r + 21) if f < len(g["clock"]) and g["clock"][f] == g["clock"][r]]
        to_z = p["z"] - o
        if dfd[n] and not gk[n] and len(after) == 21 and g["present"][after, j].all() and np.hypot(*to_z) <= 30:
            e = to_z / max(np.hypot(*to_z), 1e-9)
            u = np.array([(g["xy"][f, j] - g["xy"][f - 2, j]) / 0.2 @ e for f in after])
            du = u - u[0]
            hit = np.flatnonzero((du[1:-1] >= 1) & (du[2:] >= 1))
            out["reaction"].append(dict(
                id=pid, match=p["match"], unseen_ball=int(not bel.visible(o, h, ball[None], B)[0]),
                dist_target=np.hypot(*to_z), dist_ball=np.hypot(*(ball - o)), approach0=u[0],
                speed0=np.hypot(*v[n]), du10=du[10], onset=(hit[0] + 1) / 10 if len(hit) else np.nan))
        # Believed team shape: his teammates where his hidden state puts them.
        mates = np.flatnonzero((att == att[n]) & ~gk & (np.arange(J) != n))
        if len(mates) >= 5:
            held = [m for m in mates if mem[n][m] >= 0]
            where = np.array([xy[m] if mem[n][m] == r else bel.disc(g, mem[n][m], idx[m], r)[0] for m in held])
            true = xy[mates].mean(0)
            out["shape"].append(dict(id=pid, match=p["match"], held=len(held) / len(mates),
                                     centroid_error=np.hypot(*(where.mean(0) - true)) if len(held) else np.nan))
        # Head action: which way does he turn over the next 0.5 s, and which side holds more of his missing belief?
        f5 = r + 5
        if f5 < len(g["clock"]) and g["clock"][f5] == g["clock"][r] and g["present"][f5, j]:
            h5 = bel.head(H, f5, j)
            turn = None if h5 is None else float(bel.wrap(h5 - h))
            if turn is not None and np.deg2rad(20) <= abs(turn) <= bel.TURN:
                now = bel.visible(o, h, cells, B)
                b = bel.beliefs(g, r, j, idx, mem[n], now, cells)
                missing = b.sum(0) - b[n]
                revealed = [bel.visible(o, h + d, cells, B) & ~now for d in (turn, -turn)]
                gain = [missing[mask].sum() for mask in revealed]
                # Compare with current-view geometry and localize players retained from earlier sightings.
                area = [mask.sum() for mask in revealed]
                remembered = (mem[n] >= 0) & (mem[n] < r)
                actual = xy[remembered]
                stale = g["xy"][mem[n][remembered], idx[remembered]]
                uniform = cells[~now].mean(0)
                errors = [np.linalg.norm(estimate - actual, axis=1).sum()
                          for estimate in (metrics.believed_positions(b[remembered], cells), stale, uniform)]
                side = np.sign(bel.wrap(np.arctan2(*(ball - o)[::-1]) - h))
                out["scan"].append(dict(id=pid, match=p["match"], turn=np.degrees(turn), gain_taken=gain[0],
                                        gain_other=gain[1], toward_ball=int(np.sign(turn) == side),
                                        area_taken=area[0], area_other=area[1], remembered=remembered.sum(),
                                        belief_error=errors[0], last_seen_error=errors[1], uniform_error=errors[2]))
    return out


def metrics_on_pass(g, H, p, xt, tau, kc):
    """The metrics for one pass, grouped with their analogues, under full information (the classical method)
    and under belief (the extrapolation). Coverage and belief are the defenders' with usable pose; memory,
    compactness and marking are seen by the one nearest the intended receiver."""
    cells, _ = bel.grid(g["pitch"])
    r, idx, xy, v, att, gk, ball = (p[k] for k in ("r", "idx", "xy", "v", "att", "gk", "ball"))
    c, t = (int(np.flatnonzero(idx == p[k])[0]) for k in ("passer", "target"))
    lam = own.rates(gk)
    w, known, mem = own.belief_weights(g, H, r, idx, att, cells)
    P0, Pb = own.ownership(xy, v, lam, cells, ball), own.ownership(xy, v, lam[:, None] * w, cells, ball)
    x = xt[val.xt_cell(cells, g["sign"][r, p["passer"]], g["pitch"])]
    outfield = ~att & ~gk
    observers = [n for n in np.flatnonzero(known) if not att[n]]
    view = {n: bel.visible(xy[n], bel.head(H, r, idx[n]), cells, bel.others(g, r, idx[n])) for n in observers}
    belief_of = lambda n: bel.beliefs(g, r, idx[n], idx, mem[n], view[n], cells)

    carrier = xy[c][None]
    wc = own.belief_weights(g, H, r, idx, att, carrier)[0]
    press = [metrics.pressure(own.ownership(xy, v, lam[:, None] * ww, carrier, ball)[:, 0], ~att)[1]
             for ww in (np.ones_like(wc), wc)]
    st = study_pass(g, H, p, xt, cells)
    q0 = np.exp((st["V0"] - st["V0"].max()) / tau)
    epv0, epvb = metrics.epv(st["share0"], q0 / q0.sum())[1], metrics.epv(st["share"], choose(st, tau, kc))[1]

    rows = []
    if observers:
        blind = metrics.coverage([view[n] for n in observers])[1] == 0
        rows.append(("see", "coverage", "share of pitch no defender sees", 0.0, blind.mean(), "sum"))
        o = min((n for n in observers if outfield[n]), key=lambda n: np.hypot(*(xy[n] - xy[t])))
        b = belief_of(o)
        held = (mem[o] >= 0) & (mem[o] < r)                  # remembered, not in view now
        if held.any():
            last_seen = g["xy"][mem[o][held], idx[held]]
            rows.append(("remember", "location", "error locating remembered players (m)",
                         np.hypot(*(last_seen - xy[held]).T).mean(),
                         np.hypot(*(metrics.believed_positions(b[held], cells) - xy[held]).T).mean(), "mean"))
    rows += [("win the ball", "Voronoi", "attacking region, share of pitch", *[metrics.voronoi(xy, cells, att)[1].mean()] * 2, "limit"),
             ("win the ball", "pitch control", "attacking control, pitch mean", P0[att].sum(0).mean(), Pb[att].sum(0).mean(), "sum"),
             ("win the ball", "pressure", "defenders' ownership of the passer's spot", *press, "sum")]
    if observers:
        d0 = np.hypot(*(xy[outfield] - xy[t]).T)
        db = np.array([metrics.believed_distance(belief_of(n)[t], cells, xy[n]) if n in view else d0[k]
                       for k, n in enumerate(np.flatnonzero(outfield))])
        mates = np.flatnonzero(outfield & (np.arange(len(idx)) != o) & (mem[o] >= 0))
        rows += [("stay close", "marking", "soft-min defender distance to the receiver (m)", metrics.marking(d0)[1],
                  metrics.marking(db)[1], "soft-min"),
                 ("stay close", "compactness", "spread of the defenders the observer remembers (m²)",
                  metrics.compactness(xy[mates])[1], metrics.compactness(metrics.believed_positions(b[mates], cells))[1], "mean")]
    rows += [("value", "xT", "threat of attacking space, pitch mean", metrics.threat(P0, x, att)[1] / len(cells),
              metrics.threat(Pb, x, att)[1] / len(cells), "sum"),
             ("value", "EPV", "pass EPV", epv0, epvb, "sum")]
    return pd.DataFrame(rows, columns=["family", "metric", "collective", "classical", "belief", "map"])


def other_match(mid):
    (other,) = (m for m in MATCHES if m != mid)
    return other


def run_match(mid, cache, grids):
    g, H = load(mid, cache)
    cells, _ = bel.grid(g["pitch"])
    test_xt = grids[other_match(mid)]
    return [study_pass(g, H, p, test_xt, cells, train_xt=grids[mid]) for p in val.passes(g)]


# ---- analysis ----
def logistic(x, y):
    X, w = np.c_[np.ones(len(x)), x], np.zeros(2)
    for _ in range(50):
        q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        w += np.linalg.solve(X.T @ (X * (q * (1 - q))[:, None]) + 1e-6 * np.eye(2), X.T @ (y - q))
    return w


def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def loss(q, y):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def boot(ids, stat, reps=2000, seed=0):
    """Percentile interval for stat(row indices), resampling whole passes."""
    rng, groups = np.random.default_rng(seed), pd.Series(np.arange(len(ids))).groupby(np.asarray(ids)).indices
    keys = list(groups)
    draws = [stat(np.concatenate([groups[keys[k]] for k in rng.choice(len(keys), len(keys))])) for _ in range(reps)]
    return np.percentile(np.array(draws, float), [2.5, 97.5], axis=0)


def control(rows):
    y, m = np.array([r["won"] for r in rows], float), np.array([r["match"] for r in rows])
    out, pred = [], {}
    for name in ("spearman", "belief"):
        q, pred[name] = np.array([r[name] for r in rows]), np.zeros(len(y))
        for t in MATCHES:
            w = logistic(logit(q[m != t]), y[m != t])
            pred[name][m == t] = 1 / (1 + np.exp(-(w[0] + w[1] * logit(q[m == t]))))
        out.append(dict(model=name, raw_log_loss=loss(q, y).mean(), log_loss=loss(pred[name], y).mean(),
                        brier=((pred[name] - y) ** 2).mean()))
    d = loss(pred["belief"], y) - loss(pred["spearman"], y)
    lo, hi = boot(np.arange(len(y)), lambda i: d[i].mean())
    out[1].update(vs_spearman=d.mean(), lo=lo, hi=hi)
    return pd.DataFrame(out)


def choose(r, tau, kc):
    z = r["V"] / tau + np.log(kc) * (r["known_c"] & ~r["seen_opt"])
    q = np.exp(z - z.max())
    return q / q.sum()


def choice(rows):
    """Which teammate does the passer pick? Softmax over option value; options outside his hidden state weighted κ_c."""
    use = [r for r in rows if r["known_c"]]
    m = np.array([r["match"] for r in use])
    ll = lambda sub, tau, kc: np.mean([np.log(choose(r, tau, kc)[r["tgt"]]) for r in sub])
    res = {k: np.zeros(len(use)) for k in ("uniform", "value", "value + belief")}
    top = {k: np.zeros(len(use)) for k in res}
    picked = []
    for t in MATCHES:
        train = [dict(r, V=r["train_V"]) for r in use if r["match"] != t]
        tau0 = max(TAUS, key=lambda tau: ll(train, tau, 1.0))
        tau1, kc1 = max(((tau, kc) for tau in TAUS for kc in KAPPAS_C), key=lambda a: ll(train, *a))
        picked.append(dict(test_match=t, train_match=other_match(t), tau=tau0, tau_belief=tau1, kappa_c=kc1))
        for i in np.flatnonzero(m == t):
            r = use[i]
            for k, q in (("uniform", np.full(len(r["V"]), 1 / len(r["V"]))), ("value", choose(r, tau0, 1.0)),
                         ("value + belief", choose(r, tau1, kc1))):
                res[k][i] = np.log(q[r["tgt"]])
                best = q == q.max()
                top[k][i] = best[r["tgt"]] / best.sum()
    d = res["value + belief"] - res["value"]
    lo, hi = boot(np.arange(len(use)), lambda i: d[i].mean())
    table = pd.DataFrame([dict(model=k, passes=len(use), log_likelihood=res[k].mean(), top1=top[k].mean()) for k in res])
    table.loc[2, ["vs_value", "lo", "hi"]] = d.mean(), lo, hi
    return table, pd.DataFrame(picked)


def decompose(r, tau, kc):
    """One pass: EPV of the passer's options, each player's attributed share e (sums to EPV exactly), each
    player's removal effect phi (EPV minus EPV without him), and the effect of removing every outfield defender."""
    q = choose(r, tau, kc)
    e = metrics.epv(r["share"], q)[0]
    total = float(q @ r["V"])                                # computed independently of the shares
    J, att, c = len(e), r["att"], r["c"]
    def without(k):                                          # scenario k's option values, same decision rule
        z = r["Vs"][k] / tau + np.log(kc) * (r["known_c"] & ~r["seen_opt"])
        if k < J and att[k]:
            z = np.where(r["opts"] == k, -np.inf, z)
        ok = np.isfinite(z)
        if not ok.any():
            return 0.0
        qq = np.where(ok, np.exp(z - z[ok].max()), 0)
        return float((qq / qq.sum()) @ r["Vs"][k])
    phi = np.array([total - without(k) if k != c else np.nan for k in range(J)])
    return total, e, phi, total - without(J)


def epv(rows, picked):
    params = {p.test_match: (p.tau_belief, p.kappa_c) for p in picked.itertuples()}
    out, players = [], []
    for r in rows:
        total, e, phi, whole = decompose(r, *params[r["match"]])
        att, gk = r["att"], r["gk"]
        out.append(dict(id=r["id"], match=r["match"], won=r["won"], epv=total, sum_of_shares=e.sum(),
                        attack_share=e[att].sum(), defence_share=e[~att].sum(), defence_whole=whole,
                        defence_sum_single=np.nansum(phi[~att & ~gk])))
        players += [dict(id=r["id"], side="attack" if att[k] else "defence", share=e[k], removal=phi[k])
                    for k in range(len(e)) if k != r["c"] and not gk[k]]
    return pd.DataFrame(out), pd.DataFrame(players)


def reaction(units):
    cols = ["unseen_ball", "dist_target", "dist_ball", "approach0", "speed0"]
    units = units.assign(reacted_1s=(units.onset <= 1.0).astype(float))
    X = np.c_[np.ones(len(units)), units[cols].to_numpy(float), (units.match == MATCHES[0]).to_numpy(float)]
    rows = []
    for y in ("du10", "reacted_1s"):
        Y = units[y].to_numpy(float)
        fit = lambda i: np.linalg.lstsq(X[i], Y[i], rcond=None)[0][1]
        lo, hi = boot(units.id.to_numpy(), fit)
        by = units.groupby("unseen_ball")[y].mean()
        rows.append(dict(outcome=y, units=len(units), unseen=int(units.unseen_ball.sum()), seen_mean=by[0],
                         unseen_mean=by[1], adjusted_effect=fit(np.arange(len(units))), lo=lo, hi=hi,
                         median_onset_seen=units[units.unseen_ball == 0].onset.median(),
                         median_onset_unseen=units[units.unseen_ball == 1].onset.median()))
    return pd.DataFrame(rows)


def scan(units):
    u = units[units.gain_taken != units.gain_other]
    toward = (u.gain_taken > u.gain_other).to_numpy(float)
    lo, hi = boot(u.id.to_numpy(), lambda i: toward[i].mean())
    split = u[(u.toward_ball == 1) != (u.gain_taken > u.gain_other)]
    # Compare both direction rules on identical turns, awarding half credit for ties.
    belief_score = (np.sign(units.gain_taken - units.gain_other).to_numpy() + 1) / 2
    area_score = (np.sign(units.area_taken - units.area_other).to_numpy() + 1) / 2
    gap = belief_score - area_score
    area_lo, area_hi = boot(units.id.to_numpy(), lambda i: gap[i].mean())
    return pd.DataFrame([dict(
        turns=len(units), informative=len(u), toward_more_missing_belief=toward.mean(), lo=lo, hi=hi,
        toward_ball=u.toward_ball.mean(), disagree=len(split),
        belief_wins_when_disagree=(split.gain_taken > split.gain_other).mean(),
        belief_score=belief_score.mean(), area_score=area_score.mean(),
        toward_ball_all=units.toward_ball.mean(), vs_area=gap.mean(), area_lo=area_lo, area_hi=area_hi)])


def run(out=Path("results"), cache=data.CACHE):
    """Full study: xT grids, per-pass metrics on both matches, and every results table. Returns the tables."""
    out, cache = Path(out), Path(cache)
    out.mkdir(parents=True, exist_ok=True)
    games = {mid: load(mid, cache)[0] for mid in MATCHES}
    grids = {mid: val.fit_xt([game]) for mid, game in games.items()}
    for test in MATCHES:
        np.save(out / f"xt_test_{test}.npy", grids[other_match(test)])
    # The pooled grid is only for the algebraic checks.
    np.save(out / "xt.npy", val.fit_xt(games.values()))
    with ProcessPoolExecutor(2) as pool:
        rows = [r for part in pool.map(run_match, MATCHES, [cache] * 2, [grids] * 2) for r in part]

    tables = {"control": control(rows)}
    tables["choice"], picked = choice(rows)
    per_pass, per_player = epv(rows, picked)
    per_pass.to_csv(out / "epv_passes.csv", index=False)
    tables["epv"] = pd.DataFrame([dict(
        passes=len(per_pass), mean_epv=per_pass.epv.mean(),
        max_abs_share_error=(per_pass.epv - per_pass.sum_of_shares).abs().max(),
        share_vs_removal_corr=per_player[["share", "removal"]].corr().iloc[0, 1],
        defence_whole=per_pass.defence_whole.mean(), defence_sum_single=per_pass.defence_sum_single.mean(),
        single_over_whole=per_pass.defence_sum_single.sum() / per_pass.defence_whole.sum())])
    units = {k: pd.DataFrame([u for r in rows for u in r[k]]) for k in ("reaction", "scan", "shape")}
    for k, u in units.items():
        u.to_csv(out / f"{k}_units.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    tables["reaction"], tables["scan"] = reaction(units["reaction"]), scan(units["scan"])
    # Each recently seen but currently unseen player receives equal weight.
    memory = units["scan"]
    count = int(memory.remembered.sum())
    tables["localization"] = pd.DataFrame([dict(
        pairs=count, belief_error_m=memory.belief_error.sum() / count,
        last_seen_error_m=memory.last_seen_error.sum() / count,
        uniform_error_m=memory.uniform_error.sum() / count)])
    tables["shape"] = pd.DataFrame([dict(players=len(units["shape"]), teammates_held=units["shape"].held.mean(),
                                         median_centroid_error_m=units["shape"].centroid_error.median(),
                                         p90_centroid_error_m=units["shape"].centroid_error.quantile(0.9))])
    picked.to_csv(out / "choice_parameters.csv", index=False)
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=False)
    summary = {k: json.loads(t.round(5).to_json(orient="records")) for k, t in tables.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    return tables


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=data.CACHE)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    for k, t in run(args.out, args.cache).items():
        print(f"\n== {k} ==\n{t.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
