"""Figures for the README and the notebook, from one worked pass plus results/.

    python -m beliefssm.figures        # after beliefssm.study; writes figures/
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.patches import Patch, Wedge

from . import belief as bel, control as own, data, metrics, study, value as val

BLUE, ORANGE, GREY, INK, INK2, AQUA = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666", "#00b894"
MID, EVENT = 1925299, "8_960"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})


def pitch(ax, g, half):
    L, W = g["pitch"] / 2
    kw = dict(color="#c8c8c8", lw=0.8, zorder=1)
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], **kw)
    ax.plot([0, 0], [-W, W], **kw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        ax.plot([s * L, s * (L - 16.5), s * (L - 16.5), s * L], [-20.16, -20.16, 20.16, 20.16], **kw)
    ax.set_xlim(*((-2, L + 1) if half > 0 else (-L - 1, 2)))
    ax.set_ylim(-W - 1, W + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def players(ax, p, labels, ring=None):
    for n in range(len(p["idx"])):
        col = BLUE if p["att"][n] else ORANGE
        ax.scatter(*p["xy"][n], s=95, color=col, edgecolor=INK if ring == n else "white", lw=2 if ring == n else 1, zorder=6)
        ax.text(*p["xy"][n], labels[n], ha="center", va="center", fontsize=5.5, color="white", zorder=7, weight="bold")
    ax.scatter(*p["ball"], s=14, color=INK, zorder=8)
    ax.annotate("", p["z"], p["ball"], arrowprops=dict(arrowstyle="->", color=INK, lw=1, ls="--"), zorder=5)


def worked(cache):
    g, H = study.load(MID, cache)
    p = next(q for q in val.passes(g) if q["event"] == EVENT)
    cells, shape = bel.grid(g["pitch"])
    labels = [str(g["numbers"][j] if g["numbers"][j] is not None else "") for j in p["idx"]]
    names = [g["surnames"][j] for j in p["idx"]]
    return g, H, p, cells, shape, labels, names


def fig_unify(g, H, p, cells, shape, labels, names, out):
    """See, remember, win the ball: one defender's field (top) and the defence's field (bottom), where the bottom
    row is the sum or mean of the top row over defenders."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    r, idx, xy, att, gk = p["r"], p["idx"], p["xy"], p["att"], p["gk"]
    ext = (-g["pitch"][0] / 2, g["pitch"][0] / 2, -g["pitch"][1] / 2, g["pitch"][1] / 2)
    w, known, mem = own.belief_weights(g, H, r, idx, att, cells)
    P = own.ownership(xy, p["v"], own.rates(gk)[:, None] * w, cells, p["ball"])
    observers = [n for n in range(len(idx)) if not att[n] and known[n]]
    view = {n: bel.visible(xy[n], bel.head(H, r, idx[n]), cells, bel.others(g, r, idx[n])) for n in observers}
    belief = {n: bel.beliefs(g, r, idx[n], idx, mem[n], view[n], cells) for n in observers}
    d = min((n for n in observers if not gk[n]), key=lambda n: np.hypot(*(xy[n] - p["z"])))
    masks, coverage = metrics.coverage([view[n] for n in observers])
    dens, shared = metrics.believed_density([belief[n] for n in observers], att)
    own_d, control = metrics.pitch_control(P, ~att)
    k = observers.index(d)
    rows = [(masks[k].astype(float), dens[k], own_d[list(np.flatnonzero(~att)).index(d)]),
            (coverage.astype(float), shared, control)]
    titles = [[f"See: view of {names[d]} (#{labels[d]})", f"Remember: where {names[d]} believes attackers are",
               f"Win the ball: {names[d]}'s ownership"],
              ["Sum: defenders seeing each cell", "Mean: the defence's believed attacker density",
               "Sum: defence control"]]
    cmaps = ("Greens", "Blues", "Oranges")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.6))
    half = np.sign(p["z"][0])
    for i in range(2):
        for j in range(3):
            ax, field = axes[i, j], rows[i][j]
            vmax = 1 if (i, j) in ((0, 0), (1, 2)) else field.max()
            norm = PowerNorm(0.4, 0, vmax) if j == 1 else Normalize(0, max(vmax, 1e-9))   # sqrt-like: discs stay visible
            ax.imshow(field.reshape(shape), extent=ext, origin="lower", cmap=cmaps[j], norm=norm, zorder=0)
            pitch(ax, g, half)
            for n in range(len(idx)):
                ring = i == 0 and n == d
                ax.scatter(*xy[n], s=26, color=BLUE if att[n] else ORANGE, edgecolor=INK if ring else "white",
                           lw=1.6 if ring else 0.6, zorder=6)
            ax.scatter(*p["ball"], s=10, color=INK, zorder=7)
            ax.set_title(titles[i][j], fontsize=8.5, loc="left", color=INK)
    fig.text(0.005, 0.73, "one defender", rotation=90, va="center", fontsize=10, color=INK2)
    fig.text(0.005, 0.28, "the defence", rotation=90, va="center", fontsize=10, color=INK2)
    fig.suptitle(f"Each team field is the sum or mean of player fields over the {len(observers)} Perth defenders with head pose "
                 "(ownership: all defenders). Brisbane (blue) attack.",
                 x=0.02, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    fig.savefig(out / "unify.png")
    plt.close(fig)


def fig_epv(g, H, p, cells, labels, names, xt, tau, kc, out):
    r = study.study_pass(g, H, p, xt, cells)
    total, e, phi, whole = study.decompose(r, tau, kc)
    keep = [n for n in range(len(e)) if not p["gk"][n]]
    order = sorted(keep, key=lambda n: e[n])
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    y = np.arange(len(order))
    ax.barh(y, [e[n] for n in order], color=[BLUE if p["att"][n] else ORANGE for n in order], height=0.62, zorder=2)
    ax.scatter([phi[n] for n in order], y, s=34, facecolor="white", edgecolor=INK, lw=1.3, zorder=3,
               label="removal effect: EPV with him − EPV without him")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(y, [f"{names[n]} #{labels[n]}" + (" (passer)" if n == r["c"] else "") for n in order], fontsize=7.5)
    ax.set_xlabel("Contribution to net shot probability across pass options")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=[Patch(color=BLUE, label="attacker's share of EPV"), Patch(color=ORANGE, label="defender's share of EPV")] + handles,
              frameon=False, fontsize=7.5, loc="center right")
    ax.set_title(f"EPV including goalkeepers {total:.3f} = Σ shares {e.sum():.3f} (exact)\n"
                 f"Removing outfield defenders together {-whole:+.3f}, individually summed "
                 f"{-np.nansum(phi[~p['att'] & ~p['gk']]):+.3f}", fontsize=9, loc="left", color=INK)
    fig.savefig(out / "epv_shares.png")
    plt.close(fig)


def fig_head(g, H, p, cells, shape, labels, names, out):
    """Head movement as an action: the belief a turn would recover, for each feasible turn."""
    r, idx, xy = p["r"], p["idx"], p["xy"]
    best = None
    for n in range(len(idx)):
        h, h5 = bel.head(H, r, idx[n]), bel.head(H, r + 5, idx[n])
        last, cnt, _ = bel.memory(g, H, r, idx[n], idx)
        if h is None or h5 is None or cnt < 10 or not np.deg2rad(20) <= abs(bel.wrap(h5 - h)) <= bel.TURN:
            continue
        Bk = bel.others(g, r, idx[n])
        now = bel.visible(xy[n], h, cells, Bk)
        b = bel.beliefs(g, r, idx[n], idx, last, now, cells)
        missing = b.sum(0) - b[n]
        us = np.deg2rad(np.arange(-100, 101, 5))
        gain = np.array([missing[bel.visible(xy[n], h + u, cells, Bk) & ~now].sum() for u in us])
        turn = float(bel.wrap(h5 - h))
        score = np.interp(turn, us, gain) - np.interp(-turn, us, gain)
        if best is None or score > best[0]:
            best = (score, n, h, turn, us, gain, missing, now)
    if best is None:
        return
    _, n, h, turn, us, gain, missing, now = best
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    ext = (-g["pitch"][0] / 2, g["pitch"][0] / 2, -g["pitch"][1] / 2, g["pitch"][1] / 2)
    ax.imshow(np.where(now, np.nan, np.sqrt(missing)).reshape(shape), extent=ext, origin="lower", cmap="Greys", alpha=0.75, zorder=0,
              vmax=np.sqrt(np.percentile(missing, 99.5)))
    pitch(ax, g, np.sign(p["z"][0]))
    players(ax, p, labels, ring=n)
    for ang, col, lab in ((h, AQUA, "view now"), (h + turn, INK, "view after his turn")):
        ax.add_patch(Wedge(xy[n], bel.RANGE, np.degrees(ang) - 60, np.degrees(ang) + 60, fill=False, color=col, lw=1.6,
                           zorder=4, label=lab))
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title(f"{names[n]} (#{labels[n]})   Grey marks likely locations", fontsize=8.5, loc="left")
    ax = axes[1]
    ax.plot(np.degrees(us), gain, color=AQUA, lw=2)
    ax.axvline(np.degrees(turn), color=INK, lw=1.4)
    ax.text(np.degrees(turn), gain.max(), " his actual turn", fontsize=7.5, va="top", color=INK)
    ax.axvspan(-100, 100, color=GREY, alpha=0.08, lw=0)
    ax.set_xlabel("head turn over the next 0.5 s (degrees)")
    ax.set_ylabel("players' worth of belief recovered")
    ax.set_title("Information gain of each feasible head turn", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(out / "head_action.png")
    plt.close(fig)


def fig_evidence(res, out):
    t = {k: pd.read_csv(res / f"{k}.csv") for k in ("reaction", "scan")}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9))
    def bars(ax, labels, vals, cols, title, fmt, ylim, ref=None):
        ax.bar(range(len(vals)), vals, color=cols, width=0.55, zorder=2)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(vals)), labels, fontsize=8.5)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_ylim(*ylim)
        if ref is not None:
            ax.axhline(ref, color=GREY, lw=1, ls=(0, (3, 3)))
    rx = t["reaction"].set_index("outcome").loc["reacted_1s"]
    bars(axes[0], ["ball in modeled view", "ball outside view"], [rx.seen_mean, rx.unseen_mean], [GREY, AQUA],
         f"Movement toward the projected target\nWithin 1 s, adjusted gap {100 * rx.adjusted_effect:+.1f} points\n"
         f"[{100 * rx.lo:+.1f}, {100 * rx.hi:+.1f}], {int(rx.units):,} defender responses", "{:.1%}", (0, 0.4))
    s = t["scan"].iloc[0]
    bars(axes[1], ["ball", "new area", "belief gain"], [s.toward_ball_all, s.area_score, s.belief_score],
         [GREY, GREY, AQUA], f"Direction of 20° to 100° head turns\n{int(s.turns):,} turns, half credit for ties\n"
         f"Belief vs area {s.vs_area*100:+.1f} points [{s.area_lo*100:+.1f}, {s.area_hi*100:+.1f}]",
         "{:.1%}", (0, 0.68), ref=0.5)
    fig.suptitle("Passes and head turns in the two SkillCorner matches", x=0.01, ha="left", fontsize=10.5,
                 color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "evidence.png")
    plt.close(fig)


def run(results=Path("results"), out=Path("figures"), cache=data.CACHE):
    """Write unify.png, epv_shares.png, head_action.png and evidence.png. Returns their paths."""
    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    g, H, p, cells, shape, labels, names = worked(Path(cache))
    xt = np.load(results / f"xt_test_{MID}.npy")
    pick = pd.read_csv(results / "choice_parameters.csv", index_col="test_match").loc[MID]
    fig_unify(g, H, p, cells, shape, labels, names, out)
    fig_epv(g, H, p, cells, labels, names, xt, float(pick.tau_belief), float(pick.kappa_c), out)
    fig_head(g, H, p, cells, shape, labels, names, out)
    fig_evidence(results, out)
    return sorted(out.glob("*.png"))


if __name__ == "__main__":
    print("wrote", [q.name for q in run()])
