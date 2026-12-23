"""
make_report.py - build results/RESULTS.md and the figures ONLY from saved JSON.

Reads:  results/eval_train_actors.json, results/eval_heldout_actors.json,
        runs/<run>/seed*/train_log.json, artifacts/catalog_summary.json, runs/logs/timing.txt
Writes: results/RESULTS.md, results/fig1_learning_curves.png, results/fig2_return.png,
        results/fig3_breach.png, results/catalog_summary.json, results/training_summary.json

Any missing file or key raises MissingResults: no number in the report is typed by hand.

Usage:
    python make_report.py --runs full no_embeddings no_kg oracle_actor
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import numpy as np

import config as C

# reference categorical palette (dataviz skill default, light mode): fixed order, never cycled
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINES = ["noop", "random_valid", "greedy_coverage", "belief_greedy"]
LABEL = {"noop": "No-op", "random_valid": "Random valid", "greedy_coverage": "Greedy coverage",
         "belief_greedy": "Belief greedy", "ddqn_full": "DDQN full", "ddqn_no_embeddings": "DDQN no embeddings",
         "ddqn_no_kg": "DDQN no KG features", "ddqn_oracle_actor": "DDQN oracle actor (upper bound)"}


class MissingResults(RuntimeError):
    pass


def load(path):
    if not os.path.exists(path):
        raise MissingResults(f"missing {path}: run train.py / evaluate.py first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def key(d, *ks):
    for k in ks:
        if k not in d:
            raise MissingResults(f"key {'/'.join(map(str, ks))} missing")
        d = d[k]
    return d


def policy_rows(ev, runs):
    names = BASELINES + [f"ddqn_{r}" for r in runs]
    rows = []
    for n in names:
        r = key(ev, "results", n)
        if r["kind"] == "baseline":
            spread = lambda m: r[m]["std"] / np.sqrt(r[m]["n"])        # standard error over episodes
            spread_kind = "SE over episodes"
            share = r["action_share"]
        else:
            spread = lambda m: r[m]["std_over_seeds"]
            spread_kind = f"SD over {r['seeds']} seeds"
            share = r["action_share_seed0"]
        rows.append({"name": n, "kind": r["kind"],
                     **{m: r[m]["mean"] for m in ("normalized_return", "breach", "mean_compromise", "mean_disruption", "invalid_actions")},
                     "ret_spread": spread("normalized_return"), "breach_spread": spread("breach"),
                     "spread_kind": spread_kind, "share": share})
    return rows


def fig_style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})


def bar_figure(plt, rows_by_set, metric, spread, xlabel, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (set_name, rows) in zip(axes, rows_by_set.items()):
        y = np.arange(len(rows))[::-1]
        vals = [r[metric] for r in rows]
        cols = [SERIES[0] if r["kind"] == "baseline" else SERIES[1] for r in rows]
        ax.set_axisbelow(True)
        ax.barh(y, vals, height=0.62, color=cols, edgecolor="white", linewidth=2)
        ax.errorbar(vals, y, xerr=[r[spread] for r in rows], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        lo = min(0.0, min(v - r[spread] for v, r in zip(vals, rows)))
        hi = max(0.0, max(v + r[spread] for v, r in zip(vals, rows)))
        pad = 0.22 * (hi - lo or 1.0)
        # value labels in a column right of the largest bar end, clear of bars and whiskers
        for yi, v in zip(y, vals):
            ax.text(hi + 0.04 * (hi - lo or 1.0), yi, f"{v:.3f}", va="center", ha="left", color=INK, fontsize=8)
        ax.set_xlim(lo - 0.02 * (hi - lo or 1.0), hi + pad)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[r["name"]] for r in rows])
        ax.set_title(set_name.replace("_", " "), loc="left")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=INK2, linewidth=0.8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=SERIES[0], label="rule-based baseline (error bar: SE over episodes)"),
                        Patch(color=SERIES[1], label="DDQN (error bar: SD over seeds)")],
               loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["full", "no_embeddings", "no_kg", "oracle_actor"])
    a = p.parse_args()
    R = C.RESULTS_DIR
    ev = {s: load(os.path.join(R, f"eval_{s}.json")) for s in ("train_actors", "heldout_actors")}
    cat = load(os.path.join(C.ARTIFACTS_DIR, "catalog_summary.json"))
    shutil.copyfile(os.path.join(C.ARTIFACTS_DIR, "catalog_summary.json"), os.path.join(R, "catalog_summary.json"))

    # training logs
    training = {}
    for run in a.runs:
        logs = [load(pth) for pth in sorted(glob.glob(os.path.join(C.RUNS_DIR, run, "seed*", "train_log.json")))]
        if not logs:
            raise MissingResults(f"no train_log.json under runs/{run}")
        training[run] = {"seeds": [l["seed"] for l in logs], "best_step": [l["best"]["step"] for l in logs],
                         "best_val_return": [l["best"]["mean_return"] for l in logs],
                         "best_val_breach": [l["best"].get("breach_rate") for l in logs],
                         "episodes_per_seed": [l["episodes"] for l in logs],
                         "minutes_per_seed": [round(l["curve"][-1]["elapsed_s"] / 60, 1) for l in logs],
                         "curves": [[(pt["step"], pt["mean_return"]) for pt in l["curve"]] for l in logs],
                         "train_config": logs[0]["train_config"], "env_config": logs[0]["env_config"]}
    with open(os.path.join(R, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(training, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_style(plt)

    # fig 1: learning curves (validation return, mean over seeds, band = min..max)
    horizon = training[a.runs[0]]["env_config"]["horizon"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, run in enumerate(a.runs):
        curves = training[run]["curves"]
        steps = [s for s, _ in curves[0]]
        vals = np.array([[v for _, v in c] for c in curves]) / horizon
        ax.plot(steps, vals.mean(0), color=SERIES[i], linewidth=2, label=LABEL[f"ddqn_{run}"])
        ax.fill_between(steps, vals.min(0), vals.max(0), color=SERIES[i], alpha=0.12, linewidth=0)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation return per step (higher is better)")
    ax.set_title("Fig. 1  DDQN learning curves (training actors, validation seeds; mean of seeds, band = min-max)",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig1_learning_curves.png"), dpi=160)
    plt.close(fig)

    rows = {s: policy_rows(ev[s], a.runs) for s in ev}
    bar_figure(plt, rows, "normalized_return", "ret_spread", "return per step (0 = no harm; higher is better)",
               "Fig. 2  Normalised return by defender", os.path.join(R, "fig2_return.png"))
    bar_figure(plt, rows, "breach", "breach_spread", "share of episodes ending in a breach (lower is better)",
               "Fig. 3  Breach rate by defender", os.path.join(R, "fig3_breach.png"))

    # RESULTS.md (generated)
    L = ["# Phase 3 results (generated by make_report.py - do not edit by hand)", "",
         "Every number below is read from the JSON files in this folder and in `../runs/`.", ""]
    L += ["## Catalog (inputs)", "", "| | value |", "|---|---|"]
    for k in ("techniques", "mitigations", "actors", "train_actors", "heldout_actors", "mitigates_edges", "emb_dim"):
        L.append(f"| {k} | {cat[k]} |")
    L.append(f"| snapshot sha256 | `{cat['meta']['snapshot_sha256'][:12]}` |")
    L += ["", "## Training (validation episodes, training actors)", "",
          "| run | seeds | best validation return per step (mean ± SD) | best step per seed | minutes per seed |",
          "|---|---|---|---|---|"]
    for run, t in training.items():
        v = np.array(t["best_val_return"]) / horizon
        L.append(f"| {run} | {len(t['seeds'])} | {v.mean():.3f} ± {v.std():.3f} | {t['best_step']} | {t['minutes_per_seed']} |")
    for s, rws in rows.items():
        e = ev[s]
        L += ["", f"## Evaluation: {s.replace('_', ' ')} ({e['actors']} actors, {e['episodes']} paired episodes)", "",
              "| defender | return per step | breach rate | mean compromise | mean disruption | invalid actions | spread |",
              "|---|---|---|---|---|---|---|"]
        for r in rws:
            L.append(f"| {LABEL[r['name']]} | {r['normalized_return']:.3f} ± {r['ret_spread']:.3f} | "
                     f"{r['breach']:.3f} | {r['mean_compromise']:.3f} | {r['mean_disruption']:.3f} | "
                     f"{r['invalid_actions']:.0f} | {r['spread_kind']} |")
        L += ["", "Action mix (share of all actions):", "", "| defender | " + " | ".join(
            ["noop", "mitigate", "isolate", "restore", "monitor"]) + " |", "|---|---|---|---|---|---|"]
        for r in rws:
            L.append(f"| {LABEL[r['name']]} | " + " | ".join(f"{r['share'].get(k, 0):.2f}" for k in
                                                           ("noop", "mitigate", "isolate", "restore", "monitor")) + " |")
        L += ["", "Paired t-tests on episode return (DDQN = mean over seeds per episode; positive = first is better):", "",
              "| comparison | mean difference (return) | t | p | n |", "|---|---|---|---|---|"]
        for name, t in key(e, "paired_tests_on_return").items():
            L.append(f"| {name} | {t['mean_diff']:.3f} | {t['t']:.2f} | {t['p']:.2g} | {t['n']} |")
    timing = os.path.join(C.RUNS_DIR, "logs", "timing.txt")
    if os.path.exists(timing):
        L += ["", "## Run timing", "", "```", open(timing, encoding="utf-8-sig").read().strip(), "```"]
    L += ["", "Figures: `fig1_learning_curves.png`, `fig2_return.png`, `fig3_breach.png`."]
    with open(os.path.join(R, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {R}/RESULTS.md and 3 figures")


if __name__ == "__main__":
    main()
