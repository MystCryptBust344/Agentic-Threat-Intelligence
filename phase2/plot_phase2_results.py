"""
plot_phase2_results.py - Phase 2 figures, drawn ONLY from saved run outputs.

Inputs (all required; a missing file or key raises, nothing falls back to
hardcoded numbers - audit finding 16):
    runs/main/summary.json and runs/main/seed*/metrics.json
    runs/no_mitre/summary.json, runs/no_relations/summary.json   (ablations)
    runs/zero_day/summary.json
    ../phase1/phase1_output/tkg_pyg_snapshot.pt                  (edge counts)

Outputs: plots/*.png (the pre-audit figures were moved to Final_project/backups/).

Usage:
    python plot_phase2_results.py [--runs runs] [--out plots]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# Reference categorical palette (dataviz skill, light mode), fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
NEUTRAL = "#9c9c9c"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})


class MissingResults(RuntimeError):
    pass


def need_json(path: str) -> dict:
    if not os.path.exists(path):
        raise MissingResults(f"required results file missing: {path} - run the experiments first "
                             f"(see run_phase2.sh); refusing to plot defaults")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get(d: dict, *path):
    x = d
    for p in path:
        if not isinstance(x, dict) or p not in x or x[p] is None:
            raise MissingResults(f"key {'/'.join(map(str, path))} missing in results")
        x = x[p]
    return x


def save(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)
    return p


def bar_group(ax, labels, means, stds, colors, fmt="{:.3f}"):
    xs = range(len(labels))
    bars = ax.bar(xs, means, yerr=stds, color=colors, width=0.6, capsize=4,
                  error_kw={"ecolor": TEXT2, "elinewidth": 1})
    for x, m, s in zip(xs, means, stds):
        ax.text(x, m + (s or 0) + 0.01, fmt.format(m), ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9)
    return bars


def fig_training(runs: str, out: str):
    seed_files = sorted(glob.glob(os.path.join(runs, "main", "seed*", "metrics.json")))
    if not seed_files:
        raise MissingResults(f"no per-seed metrics in {runs}/main")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, f in enumerate(seed_files):
        m = need_json(f)
        h = get(m, "history")
        c = SERIES[i % 3]
        a1.plot(h["epoch"], h["train_loss"], color=c, label=f"seed {m['seed']}")
        a2.plot(h["epoch"], h["select_mrr"], color=c, label=f"seed {m['seed']}")
        be = m["best_epoch"]
        a2.plot([be], [h["select_mrr"][be - 1]], "o", color=c, markersize=8, markeredgecolor="white")
    a1.set(title="Training loss (sampled-softmax CE)", xlabel="epoch", ylabel="loss")
    a2.set(title="Validation (select subset): filtered MRR", xlabel="epoch", ylabel="MRR")
    a1.legend(); a2.legend(title="dot = selected epoch", title_fontsize=8)
    return save(fig, out, "fig1_training_curves.png")


def fig_validation(runs: str, out: str):
    main = need_json(os.path.join(runs, "main", "summary.json"))
    rows = [("TGN\nmain", main, "val_report")]
    for name, label in (("no_relations", "no rel.\nemb."), ("no_mitre", "no\nMITRE")):
        rows.append((label, need_json(os.path.join(runs, name, "summary.json")), "val_report"))
    rows.append(("popu-\nlarity", main, "popularity_baseline_report"))
    metrics = [("mrr", "MRR"), ("hits_at_1", "Hits@1"), ("hits_at_5", "Hits@5"), ("hits_at_10", "Hits@10")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    for ax, (k, title) in zip(axes, metrics):
        means = [get(r, sec, k, "mean") for _, r, sec in rows]
        stds = [get(r, sec, k, "std") for _, r, sec in rows]
        bar_group(ax, [l for l, _, _ in rows], means, stds, SERIES[:3] + [NEUTRAL])
        rnd = get(main, "val_report", f"random_{k}", "mean")
        ax.axhline(rnd, color=TEXT2, linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=0, labelsize=8)
    axes[3].axhline(0.70, color=TEXT, linestyle="--", linewidth=1)
    axes[3].text(3.4, 0.71, "target 0.70", ha="right", fontsize=8, color=TEXT)
    axes[0].set_ylabel("filtered, both directions\n(mean ± std over seeds)")
    n = get(main, "n_seeds")
    fig.suptitle(f"Validation ranking against all nodes, filtered "
                 f"(report subset of the chronological val split, {n} seeds; dotted = random scorer)",
                 fontsize=11)
    return save(fig, out, "fig2_validation_ranking.png")


def fig_tier1(runs: str, out: str):
    zd = need_json(os.path.join(runs, "zero_day", "summary.json"))
    t1 = get(zd, "tier1")
    labels = ["TGN\n(trained w/o\nransomware)", "same model,\nno MITRE in\nencoding", "popularity\nbaseline", "random\nscorer"]
    keys = ["tier1_hits_at_10", "tier1_no_mitre_encoding_hits_at_10", "tier1_popularity_hits_at_10",
            "tier1_random_hits_at_10"]
    means = [get(t1, k, "mean") for k in keys]
    stds = [get(t1, k, "std") for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar_group(ax, labels, means, stds, [SERIES[0], SERIES[1], NEUTRAL, NEUTRAL])
    ax.axhline(0.70, color=TEXT, linestyle="--", linewidth=1)
    ax.text(3.4, 0.715, "target 0.70", ha="right", fontsize=8)
    ax.set_ylabel("Hits@10 (filtered, all nodes, both directions)")
    ax.set_title(f"Tier 1 label novelty: {get(zd, 'tier1_n_heldout_edges')} held-out edges of "
                 f"{get(zd, 'tier1_n_ransomware_nodes')} curated ransomware nodes")
    ax.set_ylim(0, max(1.0, max(means) + 0.1))
    return save(fig, out, "fig3_tier1_ransomware.png")


def fig_tier23(runs: str, out: str):
    zd = need_json(os.path.join(runs, "zero_day", "summary.json"))
    t = get(zd, "tier2_3")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.5))
    groups = [("L1 MITRE\n3-hop chains", "L1_escalation_rate"),
              ("L2 perturbed\ninputs", "L2_escalation_rate_perturbed"),
              ("L3a unseen\nreal nodes", "L3a_escalation_rate"),
              ("L3b synthetic\nnew nodes", "L3b_escalation_rate"),
              ("ref: known\nmalicious", "ref_known_malicious_escalation_rate"),
              ("ref: Course-of-\nAction", "ref_course_of_action_escalation_rate")]
    means = [get(t, k, "mean") for _, k in groups]
    stds = [get(t, k, "std") for _, k in groups]
    bar_group(a1, [g for g, _ in groups], means, stds, [SERIES[0]] * 4 + [NEUTRAL] * 2)
    a1.set_ylabel("share escalated (max cos < 0.40)")
    a1.set_title("Tier 3 escalation rate by level (grey = reference groups)")
    a1.set_ylim(0, 1.05)
    lab = ["L1 MRR", "L2 MRR\nclean", "L2 MRR\nperturbed", "L3a MRR\n(unseen nodes)"]
    ks = ["L1_mrr", "L2_mrr_clean", "L2_mrr_perturbed", "L3a_mrr"]
    bar_group(a2, lab, [get(t, k, "mean") for k in ks], [get(t, k, "std") for k in ks],
              [SERIES[0], SERIES[2], SERIES[1], SERIES[0]])
    a2.set_ylabel("filtered MRR")
    a2.set_title("Tier 2 ranking by level")
    return save(fig, out, "fig4_tier2_3.png")


def fig_threshold(out: str):
    sys.path.insert(0, HERE)
    from phase2_data import load_tkg
    tkg = load_tkg(verbose=False)
    c = tkg.threshold_counts()
    labels = ["ACCEPTED-full (w = 1.0)", "ACCEPTED-partial (w = c_nlp)", "FLAGGED (w = 0.3)"]
    vals = [c["accepted_full_w1"], c["accepted_partial_wc"], c["flagged_w0_3"]]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(labels, vals, color=SERIES[0], height=0.5)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, f"{v:,} ({100 * v / tkg.num_edges:.1f}%)", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title(f"threshold_weight per edge, read from the snapshot ({tkg.num_edges:,} edges)")
    ax.set_xlabel("edges")
    return save(fig, out, "fig5_threshold_weights.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(HERE, "runs"))
    p.add_argument("--out", default=os.path.join(HERE, "plots"))
    a = p.parse_args()
    for f in (fig_training, fig_validation, fig_tier1, fig_tier23):
        f(a.runs, a.out)
    fig_threshold(a.out)


if __name__ == "__main__":
    main()
