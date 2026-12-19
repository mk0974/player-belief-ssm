"""Interactive action-space explorer for passes in the two head-pose matches. Writes out/explorer/index.html.

    python -m beliefssm.explorer [--passes 60]        # after beliefssm.study

Click a player: his hidden state (seen / remembered / lost), the space he owns, where he can reach in 1 s, his
EPV share and removal effect. For the passer, every pass option with its value and probability. For anyone with
measured head pose, a slider over feasible head turns with the belief each turn would recover. The page embeds
tracking excerpts from SkillCorner open data, so it stays local under out/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import belief as bel, control as own, data, study, value as val

TURNS = np.arange(-100, 101, 10)


def pack(g, H, p, xt, cells, tau, kc):
    r, idx, xy, att = p["r"], p["idx"], p["xy"], p["att"]
    J = len(idx)
    st = study.study_pass(g, H, p, xt, cells)
    total, e, phi, whole = study.decompose(st, tau, kc)
    q = study.choose(st, tau, kc)
    # ownership over the grid with the same belief weights as the study
    w, known, mem = own.belief_weights(g, H, r, idx, att, cells)
    P = own.ownership(xy, p["v"], own.rates(p["gk"])[:, None] * w, cells, p["ball"])
    people = []
    for n in range(J):
        h = bel.head(H, r, idx[n])
        d = dict(x=round(float(xy[n, 0]), 2), y=round(float(xy[n, 1]), 2), vx=round(float(p["v"][n, 0]), 2),
                 vy=round(float(p["v"][n, 1]), 2), att=bool(att[n]), gk=bool(p["gk"][n]), num=g["numbers"][idx[n]],
                 name=g["surnames"][idx[n]], head=None if h is None else round(h, 3),
                 share=round(float(e[n]), 4), removal=None if np.isnan(phi[n]) else round(float(phi[n]), 4))
        if known[n]:
            status, discs = [], []
            for m in range(J):
                if m == n:
                    status.append(-1)
                elif mem[n][m] == r:
                    status.append(0)
                elif mem[n][m] >= 0:
                    c, rad = bel.disc(g, mem[n][m], idx[m], r)
                    status.append(1)
                    discs.append([m, round(float(c[0]), 1), round(float(c[1]), 1), round(float(max(rad, 0.8)), 1)])
                else:
                    status.append(2)
            Bk = bel.others(g, r, idx[n])
            now = bel.visible(xy[n], h, cells, Bk)
            b = bel.beliefs(g, r, idx[n], idx, mem[n], now, cells)
            missing = b.sum(0) - b[n]
            gain = [round(float(missing[bel.visible(xy[n], h + np.deg2rad(u), cells, Bk) & ~now].sum()), 2) for u in TURNS]
            h5 = bel.head(H, r + 5, idx[n]) if r + 5 < len(g["clock"]) and g["clock"][r + 5] == g["clock"][r] else None
            d.update(status=status, discs=discs, gain=gain, seenNow=int(sum(s == 0 for s in status)),
                     turn=None if h5 is None else round(float(np.degrees(bel.wrap(h5 - h))), 1))
        people.append(d)
    opts = [dict(j=int(o), x=round(float(z[0]), 2), y=round(float(z[1]), 2), V=round(float(v), 4), q=round(float(qq), 4),
                 seen=bool(s)) for o, z, v, qq, s in zip(st["opts"], p["destinations"][st["opts"]], st["V"], q,
                                                          st["seen_opt"])]
    home, away = g["teams"]
    attackers = home if g["home"][p["passer"]] else away
    return dict(id=st["id"], label=f"{home} v {away} · frame {r} · {attackers} pass", won=p["won"],
                passer=int(np.flatnonzero(idx == p["passer"])[0]), target=int(np.flatnonzero(idx == p["target"])[0]),
                ball=[round(float(p["ball"][0]), 2), round(float(p["ball"][1]), 2)],
                dest=[round(float(p["z"][0]), 2), round(float(p["z"][1]), 2)], epv=round(total, 4),
                defenceWhole=round(float(-whole), 4), players=people, options=opts,
                control=np.round(P[att].sum(0) * 100).astype(int).tolist(),
                owner=P.argmax(0).tolist(), ownerP=np.round(P.max(0) * 100).astype(int).tolist())


def run(results=Path("results"), out=Path("out/explorer"), passes=60, cache=data.CACHE):
    """Write the explorer page for the worked pass, the top EPV passes and a random sample. Returns its path."""
    results, out = Path(results), Path(out)
    picks = pd.read_csv(results / "choice_parameters.csv", index_col="test_match")
    epv = pd.read_csv(results / "epv_passes.csv")
    rng = np.random.default_rng(0)
    chosen = set(epv.nlargest(passes // 2, "epv").id) | set(rng.choice(epv.id, passes // 2, replace=False))
    chosen.add("1925299_8_960")
    rows, pitch = [], None
    for mid in study.MATCHES:
        xt = np.load(results / f"xt_test_{mid}.npy")
        pick = picks.loc[mid]
        g, H = study.load(mid, cache)
        cells, shape = bel.grid(g["pitch"])
        pitch = dict(L=float(g["pitch"][0]), W=float(g["pitch"][1]), nx=shape[1], ny=shape[0])
        for p in val.passes(g):
            if f"{mid}_{p['event']}" in chosen:
                rows.append(pack(g, H, p, xt, cells, float(pick.tau_belief), float(pick.kappa_c)) | dict(pitch=pitch))
    rows.sort(key=lambda d: (d["id"] != "1925299_8_960", -d["epv"]))
    out.mkdir(parents=True, exist_ok=True)
    html = (Path(__file__).parent / "explorer.html").read_text()
    payload = json.dumps(dict(passes=rows, turns=TURNS.tolist(), cone=60, range=35), separators=(",", ":"))
    (out / "index.html").write_text(html.replace("/*DATA*/null", payload))
    return out / "index.html"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("out/explorer"))
    ap.add_argument("--passes", type=int, default=60)
    page = run(**vars(ap.parse_args()))
    print(f"→ {page} ({page.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
