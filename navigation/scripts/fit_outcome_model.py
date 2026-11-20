"""P1 step 3c — fit the navigator outcome model from nav_runs.csv (pure numpy, no Isaac).

    python scripts/fit_outcome_model.py ../results/nav_runs.csv [--all-pairs] [--out-dir ../results]

Writes:
    outcome_model.json   coefficients in the format of exploration/nav_outcome.py
                         (NAV_OUTCOME_JSON), plus '_meta' (reliable_range, ranges, fit stats)
    outcome_fit.png      P(reached) vs distance (data + fit), outcome breakdown, time fit
    outcome_bins.csv     per 1 m band: n, P(reached) with Wilson 95% interval, outcome counts

Model (same features as the 2D env):
    P(reached) = sigmoid(b0 + b_dist*d_path + b_clear*min(min_clearance, clear_cap) + b_turn*|init_turn|)
    time       = t0 + d_path / v_nom + |init_turn| / w_nom      (least squares on reached runs)
By default only line-of-sight pairs are used (an explorer graph hop is a straight, collision-free
edge); --all-pairs uses every run.

reliable_range = the largest distance D such that every 1 m band up to D has P(reached) >= 0.9.
"""
import argparse
import csv
import json
import os

import numpy as np

OUTCOMES = ("reached", "blocked", "timeout", "collision", "fell")


def load_runs(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    num = ("d_euclid", "d_path", "min_clearance", "max_turn_deg", "init_turn_deg", "t_elapsed", "los")
    data = {k: np.array([float(r[k]) for r in rows]) for k in num}
    data["outcome"] = np.array([r["outcome"] for r in rows])
    return data


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def fit_logistic(X, y, l2=1e-3, iters=100):
    """Newton / IRLS with a tiny L2 on the non-intercept weights. X includes the bias column."""
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    p = 1.0 / (1.0 + np.exp(-(X @ w)))
    eps = 1e-9
    nll = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return w, nll


def fit(data, clear_cap=1.5, use_all=False):
    m = np.ones(len(data["outcome"]), bool) if use_all else data["los"] > 0.5
    d = data["d_path"][m]
    clr = np.minimum(data["min_clearance"][m], clear_cap)
    turn = np.radians(np.abs(data["init_turn_deg"][m]))
    y = (data["outcome"][m] == "reached").astype(float)
    X = np.stack([np.ones_like(d), d, clr, turn], 1)
    # Physically plausible signs: longer hops and sharper turns cannot raise P(reached), more
    # clearance cannot lower it. With ~15 failures in ~5.7k runs an unconstrained fit can flip a
    # sign (b_dist > 0 was seen), which the 2D explorer would then exploit. Drop any feature whose
    # weight has the wrong sign and refit, until all signs are consistent.
    signs = np.array([0, -1, +1, -1])  # bias, d, clearance, turn
    active = np.ones(4, bool)
    while True:
        w_act, nll = fit_logistic(X[:, active], y)
        w = np.zeros(4)
        w[active] = w_act
        bad = active & (signs != 0) & (w * signs < 0)
        if not bad.any():
            break
        active &= ~bad
    dropped = [n for n, a in zip(("b0", "b_dist", "b_clear", "b_turn"), active) if not a]

    # time model on reached runs: t = t0 + d / v + turn / w  (non-negative coefficients)
    r = y > 0.5
    A = np.stack([np.ones(r.sum()), d[r], turn[r]], 1)
    coef, *_ = np.linalg.lstsq(A, data["t_elapsed"][m][r], rcond=None)
    coef = np.maximum(coef, [0.0, 1e-3, 1e-3])
    t_res = data["t_elapsed"][m][r] - A @ coef

    model = {
        "b0": float(w[0]), "b_dist": float(w[1]), "b_clear": float(w[2]), "clear_cap": clear_cap,
        "b_turn": float(w[3]), "t0": float(coef[0]), "v_nom": float(1.0 / coef[1]),
        "w_nom": float(1.0 / coef[2]), "p_min": 0.0, "p_max": 1.0,
    }
    stats = {"n_fit": int(m.sum()), "n_reached": int(r.sum()), "nll": float(nll),
             "base_rate": float(y.mean()), "time_rmse_s": float(np.sqrt(np.mean(t_res ** 2))) if r.any() else None,
             "feature_ranges": {"d_path": [float(d.min()), float(d.max())],
                                "min_clearance": [float(data["min_clearance"][m].min()),
                                                  float(data["min_clearance"][m].max())],
                                "turn_rad": [float(turn.min()), float(turn.max())]},
             "pairs": "all" if use_all else "line_of_sight",
             "dropped_wrong_sign": dropped}
    return model, stats, m


def bin_table(data, mask, key="d_euclid", edges=range(1, 11)):
    edges = list(edges)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = mask & (data[key] >= lo) & (data[key] < hi)
        oc = data["outcome"][sel]
        k = int((oc == "reached").sum())
        p, lo95, hi95 = wilson(k, len(oc))
        rows.append({"band_m": f"{lo}-{hi}", "lo": lo, "hi": hi, "n": int(len(oc)), "p_reached": p,
                     "ci95_lo": lo95, "ci95_hi": hi95, **{o: int((oc == o).sum()) for o in OUTCOMES}})
    return rows


def reliable_range(rows, threshold=0.9, min_n=30):
    rng = 0.0
    for r in rows:
        if r["n"] < min_n or not (r["p_reached"] >= threshold):
            break
        rng = float(r["hi"])
    return rng


def plot(path, data, mask, rows, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "exploration")
    import sys
    sys.path.insert(0, sys_path)
    from nav_outcome import NavOutcomeModel

    nm = NavOutcomeModel(model)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    mids = np.array([(r["lo"] + r["hi"]) / 2 for r in rows])
    p = np.array([r["p_reached"] for r in rows], dtype=float)
    lo = np.array([r["ci95_lo"] for r in rows], dtype=float)
    hi = np.array([r["ci95_hi"] for r in rows], dtype=float)
    ax[0].errorbar(mids, p, yerr=[p - lo, hi - p], fmt="o", capsize=3, label="data (95% CI)")
    dd = np.linspace(0.5, 10, 100)
    for clr in (0.5, 1.0, 1.5):
        ax[0].plot(dd, [nm.p_reached(x, clr, 0.0) for x in dd], lw=1.5, label=f"fit, clearance {clr} m, turn 0")
    ax[0].plot(dd, [nm.p_reached(x, 1.0, np.pi / 2) for x in dd], "--", lw=1.5, label="fit, clearance 1 m, turn 90°")
    ax[0].axhline(0.9, color="gray", ls=":")
    ax[0].set(xlabel="distance (m)", ylabel="P(reached)", ylim=(0, 1.02), title="Reach probability")
    ax[0].legend(fontsize=7)

    bottom = np.zeros(len(rows))
    for o in OUTCOMES:
        v = np.array([r[o] / max(r["n"], 1) for r in rows])
        ax[1].bar(mids, v, bottom=bottom, width=0.8, label=o)
        bottom += v
    ax[1].set(xlabel="straight-line distance band (m)", ylabel="fraction", title="Outcomes per band")
    ax[1].legend(fontsize=7)

    r = mask & (data["outcome"] == "reached")
    turn = np.radians(np.abs(data["init_turn_deg"][r]))
    ax[2].scatter(data["d_path"][r], data["t_elapsed"][r], s=3, alpha=0.3, label="reached runs")
    ax[2].plot(dd, [nm.travel_time(x, 0.0) for x in dd], "r", label="fit, turn 0")
    ax[2].plot(dd, [nm.travel_time(x, np.pi) for x in dd], "r--", label="fit, turn 180°")
    ax[2].set(xlabel="A* path length (m)", ylabel="time (s)", title="Travel time")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_csv")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--all-pairs", action="store_true")
    ap.add_argument("--clear-cap", type=float, default=1.5)
    ap.add_argument("--threshold", type=float, default=0.9)
    args = ap.parse_args()
    out = args.out_dir or os.path.dirname(os.path.abspath(args.runs_csv))
    os.makedirs(out, exist_ok=True)

    data = load_runs(args.runs_csv)
    model, stats, mask = fit(data, args.clear_cap, args.all_pairs)
    rows = bin_table(data, mask)
    rr = reliable_range(rows, args.threshold)
    p35 = [r["p_reached"] for r in rows if 3 <= r["lo"] < 5]
    gate = bool(p35) and all(p >= args.threshold for p in p35)

    model["_meta"] = {"reliable_range_m": rr, "threshold": args.threshold, "gate_3_5m_ok": gate,
                      "source": os.path.abspath(args.runs_csv), **stats}
    with open(os.path.join(out, "outcome_model.json"), "w") as f:
        json.dump(model, f, indent=2)
    with open(os.path.join(out, "outcome_bins.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot(os.path.join(out, "outcome_fit.png"), data, mask, rows, model)

    print(f"runs used: {stats['n_fit']} ({stats['pairs']}), reached {stats['base_rate']:.2%}")
    for r in rows:
        print(f"  {r['band_m']:>5} m  n={r['n']:4d}  P(reached)={r['p_reached']:.3f} "
              f"[{r['ci95_lo']:.2f}, {r['ci95_hi']:.2f}]  " + " ".join(f"{o}={r[o]}" for o in OUTCOMES[1:]))
    print("coefficients:", {k: round(v, 4) for k, v in model.items() if not k.startswith("_")})
    print(f"reliable_range = {rr} m;  gate (P>={args.threshold} for 3-5 m): {'PASS' if gate else 'FAIL -> fine-tune nav_1'}")
    print("saved", out + "/{outcome_model.json,outcome_bins.csv,outcome_fit.png}")


if __name__ == "__main__":
    main()
