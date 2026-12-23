"""
verify_results.py - check that the hand-written numbers in results/README.md match the result files.

Each check recomputes a number from a results/*.json file, formats it the way the README writes it, and
asserts that this exact text appears in the README. Exit code 1 and a list of mismatches if any fails.

Usage:  python verify_results.py
"""

from __future__ import annotations

import json
import os
import sys

import config as C

R = C.RESULTS_DIR


def load(name):
    with open(os.path.join(R, name), encoding="utf-8") as f:
        return json.load(f)


def num(x, d=3, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def checks():
    out = []
    av = load("actor_value.json")["simulation"]
    for setting in ("current", "scarce"):
        st = av[setting]["sets"]["heldout_actors"]["policies"]
        for p in ("restore_only", "greedy_coverage", "belief_greedy", "oracle_playbook"):
            out.append((f"6c {setting} {p} return", num(st[p]["normalized_return"]["mean"])))
    ha = load("harden_ahead.json")["sets"]
    for s in ("train_actors", "heldout_actors"):
        for d, v in ha[s]["defenders"].items():
            out.append((f"6d {s} {d}", f"{num(v['normalized_return']['mean'])} / {pct(v['breach_rate']['mean'])}"))
    out.append(("6d H1 held-out diff", num(ha["heldout_actors"]["tests"]["H1"]["return"]["mean_diff"], 2, True)))
    sr = load("schedule_rl.json")["sets"]
    for s in ("train_actors", "heldout_actors"):
        for d, v in sr[s]["defenders"].items():
            out.append((f"6e {s} {d}", f"{num(v['normalized_return']['mean'])} / {pct(v['breach_rate']['mean'])}"))
    out.append(("6e S2 held-out diff", num(sr["heldout_actors"]["tests"]["S2"]["paired_episodes"]["mean_diff"], 2, True)))
    kc = load("killchain.json")
    a = kc["A"]["accuracy_train_actors"]
    for m in ("env_belief", "killchain"):
        for k in ("10", "20", "end"):
            out.append((f"6g {m} n={k}", f"{pct(a[m][k]['top1'])} / {pct(a[m][k]['top5'])}"))
    out.append(("6g A2 AUROC", f"{kc['A']['A2']['auroc']:.3f}"))
    for s in ("train_actors", "heldout_actors"):
        for k, t in kc["B"][s]["tests"].items():
            out.append((f"6g {s} {k} diff", num(t["paired"]["mean_diff"], 2, True)))
    a1 = kc["A"]["A1"]
    out.append(("6g A1 McNemar counts", f"{a1['mcnemar_b_kc_only']} episodes correct only with the kill-chain belief, "
                                        f"{a1['mcnemar_c_env_only']} only"))
    sm = load("schedule_rl_main.json")["sets"]
    for s in ("train_actors", "heldout_actors"):
        for d, v in sm[s]["defenders"].items():
            out.append((f"6f {s} {d}", f"{num(v['normalized_return']['mean'])} / {pct(v['breach_rate']['mean'])}"))
        t = sm[s]["tests"]
        for k in ("M1", "M2", "S1", "S2"):
            out.append((f"6f {s} {k} diff", num(t[k]["paired_episodes"]["mean_diff"], 2, True)))
        lo, hi = t["M1"]["diff_ci95"]
        out.append((f"6f {s} M1 CI", f"[{num(lo, 2)}, {num(hi, 2)}]"))
    ad = load("adaptive.json")["sets"]
    hc = ad["heldout_actors"]["conditions"]
    for n in hc["1.0"]:
        out.append((f"6i heldout {n}", " | ".join(
            f"{num(hc[ev][n]['normalized_return']['mean'])} / {pct(hc[ev][n]['breach_rate']['mean'])}"
            for ev in ("0.0", "0.5", "1.0"))))
    for s in ("train_actors", "heldout_actors"):
        t = ad[s]["tests"]
        lo, hi = t["R1"]["diff_ci95"]
        out.append((f"6i {s} R1", f"{num(t['R1']['paired_episodes']['mean_diff'], 2, True)}, 95% CI "
                                  f"[{num(lo, 2)}, {num(hi, 2)}]"))
        out.append((f"6i {s} R2", num(t["R2"]["paired_episodes"]["mean_diff"], 2, True)))
    for n, x in ad["heldout_actors"]["tests"]["R3"].items():
        out.append((f"6i R3 {n}", num(x["return_change"]["mean_diff"], 2, True)))
    cp = load("campaigns.json")
    for key in ("primary_all_techniques", "secondary_not_in_profile", "secondary_dated_profiles",
                "secondary_dated_not_in_profile"):
        for m in ("killchain", "jaccard", "largest_profile"):
            s = cp[key][m]
            out.append((f"6j {key} {m}", f"{pct(s['top1'])} / {pct(s['top5'])} / {pct(s['top10'])} / {num(s['mrr'])}"))
    e5 = cp["E5"]
    out.append(("6j E5", f"{e5['top5_hits']} of {e5['n']} campaigns have the true group in the top 5 against "
                         f"{pct(e5['chance'])} chance, p = {fmt_p(e5['p_raw'])}"))
    fd = load("forecast_defence_dev.json")
    for k, v in fd["per_k"].items():
        s = v["summary"]
        out.append((f"6k k={k}", f"| {k} | " + " | ".join(
            f"{num(s[x]['return'], 2)} / {pct(s[x]['breach_rate'])}" for x in ("STALE", "BASELINE", "FORECAST", "ORACLE"))))
    h = fd["headroom_oracle_vs_stale"]
    out.append(("6k headroom", f"ORACLE − STALE = {num(h['mean_diff'], 2, True)} return/episode (SE {h['se']:.2f}), "
                               f"one-sided p = {h['p_one_sided']:.2f}"))
    # 6l (E6): one table row per model over dev / seen / fresh, and the three fresh tests
    v2 = {k: load(f"campaigns_v2_{k}.json") for k in ("dev", "seen", "fresh")}
    for m in v2["fresh"]["models"]:
        out.append((f"6l {m}", f"| `{m}` | " + " | ".join(rank4(v2[k]["models"][m]) for k in ("dev", "seen", "fresh")) + " |"))
    fr = v2["fresh"]
    out.append(("6l n", f"dev (n = {v2['dev']['n']}) | seen (n = {v2['seen']['n']}, not evidence) | **fresh (n = {fr['n']})**"))
    out.append(("6l E6a", f"mean chance {pct(fr['chance_top5'])} top-5; exact Poisson-binomial), Holm p = {fmt_p(fr['p_holm']['E6a'])}"))
    c = fr["E6c_vs_e5"]
    out.append(("6l E6c", f"{c['a_only']} reports in the top 5 only with `new`, {c['b_only']} only with `e5`, "
                          f"Holm p = {fmt_p(fr['p_holm']['E6c'])}"))
    b = fr["E6b_vs_largest_profile"]
    out.append(("6l E6b", f"{b['a_only']} vs {b['b_only']}, p = {fmt_p(b['p'])}"))
    out.append(("6l off-profile", f"{round(100 * fr['off_profile_rate'])}% of its techniques were not yet in the group's ATT&CK profile "
                                  f"(seen campaigns: {round(100 * v2['seen']['off_profile_rate'])}%)"))
    # 6m (E7): dev grid, frozen model, one-time test
    dv, ts, sn = load("campaigns_v3_dev.json"), load("campaigns_v3_test.json"), load("campaigns_v3_seen.json")
    fz = load("campaigns_v3_frozen.json")["key"]
    out.append(("6m dev frozen", f"dev top-5, {rank4(dv['grid'][fz])}"))
    out.append(("6m dev largest", f"Largest profile: {rank4(dv['grid']['largest_profile'])}"))
    out.append(("6m dev n", f"dev {ts['n_cases']['dev']} cases ({dv['n']} usable)"))
    out.append(("6m test n", f"test 262 (249 usable)" if (ts["n_cases"]["test"], ts["n"]) == (262, 249) else "MISMATCH test n"))
    out.append(("6m tuned", f"| **frozen model (= E6)** | {rank4(ts['models']['tuned'])} |"))
    out.append(("6m largest", f"| largest profile first | {rank4(ts['models']['largest_profile'])} |"))
    out.append(("6m chance", f"| chance (top-5) | {pct(ts['chance_top5'])} |"))
    for k, label in (("with_software", "with software"), ("no_software", "no software")):
        v = ts["by_software"][k]
        out.append((f"6m {k}", f"| {label} (n = {v['n']}) | {rank4(v['tuned'])} | {rank4(v['largest_profile'])} |"))
    e7 = ts["tests"]["E7a_tuned_vs_largest_profile"]
    out.append(("6m E7a", f"{e7['a_only']} cases in the top 5 only with the model and {e7['b_only']} only with the rule, "
                          f"Holm p = {fmt_p(ts['p_holm']['E7a'])}"))
    out.append(("6m seen", f"{pct(sn['campaigns_21']['tuned']['top5'])} top-5 on the 21 campaigns, "
                           f"{pct(sn['annoctr_19']['tuned']['top5'])} on the 19"))
    # 6n (E8): calibration of the attacker's off-profile rate
    cb = load("calibration.json")
    A = cb["A_attribution"]
    for rate, label in (("0.25", "0.25 (default)"), ("0.15", "0.15 (= campaigns' 57%)"),
                        ("1.0", "1.0 (closest to AnnoCTR's 89%)")):
        a = A[rate]
        out.append((f"6n A {rate}", f"| {label} | {pct(a['realised_off_profile_distinct'])} | "
                                    f"{rank4(a['campaign_like'])} | {rank4(a['full_alerts'])} |"))
    k1, k2 = A["criteria"]["K1"], A["criteria"]["K2"]
    out.append(("6n K1", f"simulated top-5 is {pct(k1['sim_campaign_like_top5'])}, far outside the real campaigns' Wilson 95% "
                         f"interval [{pct(k1['real_wilson95'][0])}, {pct(k1['real_wilson95'][1])}]"))
    out.append(("6n K2", f"simulated top-5 is {pct(k2['sim_campaign_like_top5'])}, inside the interval "
                         f"[{pct(k2['real_wilson95'][0], 0)}, {pct(k2['real_wilson95'][1])}]"))
    hb = cb["B_defence"]["heldout_actors"]
    for n, label in (("greedy_coverage", "greedy playbook"), ("rl_kg", "learned schedule, with TKG"),
                     ("ddqn_flat", "flat DDQN (section 4)")):
        out.append((f"6n B {n}", f"| {label} | " + " | ".join(
            f"{num(hb['conditions'][r][n]['normalized_return']['mean'])} / {pct(hb['conditions'][r][n]['breach_rate']['mean'])}"
            for r in ("0.25", "0.15", "1.0")) + " |"))
    for r in ("1.0", "0.15"):
        d1 = hb["tests"][r]["D1"]
        out.append((f"6n D1 {r}", f"{num(d1['paired_episodes']['mean_diff'], 2, True)}, 95% CI "
                                  f"[{num(d1['diff_ci95'][0], 2)}, {num(d1['diff_ci95'][1], 2)}]"))
    d2 = [hb["tests"][r]["D2"] for r in ("0.15", "1.0")]
    out.append(("6n D2", f"(Holm p = {fmt_p(d2[0]['p_holm'])} and {fmt_p(d2[1]['p_holm'])})"))
    # 6o (post hoc): frozen E7 model restricted to the CAPTAIN group set
    c11 = load("captain11.json")
    for k, label in (("test", "test (scored once in 6m)"), ("all", "dev + test")):
        m = c11[k]["model"]
        out.append((f"6o {k}", f"| {label} | {m['n']} | {pct(m['top1_accuracy'])} | {pct(m['top2_accuracy'])} | "
                               f"{pct(m['top3_accuracy'])} | {pct(m['macro_precision'])} | {pct(m['macro_f1'])} |"))
    out.append(("6o chance", f"Chance top-1 is {pct(c11['test']['chance_top1'], 0)}."))
    out.append(("6o missing", f"so {len(c11['groups'])} groups remain"))
    out.append(("6o lp", f"scores {pct(c11['test']['largest_profile']['top1_accuracy'], 0)} top-1"))
    for name, p, _, adj in holm_family():
        out.append((f"Holm {name}", f"| {name} | {fmt_p(p)} | {fmt_p(adj)} |"))
    return out


def rank4(s):
    """top-1 / top-5 / top-10 / MRR, as the attribution tables write it."""
    return f"{pct(s['top1'])} / {pct(s['top5'])} / {pct(s['top10'])} / {num(s['mrr'])}"


def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}e{int(e)}"
    return f"{p:.3f}"


def holm_family():
    """All pre-registered PRIMARY superiority tests, each on its primary set. Holm over m = 8.
    M1 (6f) is a non-inferiority test decided by a confidence interval and is not in this family."""
    ha = load("harden_ahead.json")["sets"]["heldout_actors"]["tests"]
    sr = load("schedule_rl.json")["sets"]["heldout_actors"]["tests"]
    sm = load("schedule_rl_main.json")["sets"]["heldout_actors"]["tests"]
    kc = load("killchain.json")
    fam = [
        ("6d H1", ha["H1"]["return"]["p"], ha["H1"]["return"]["mean_diff"] > 0),
        ("6e S1", sr["S1"]["paired_episodes"]["p"], sr["S1"]["paired_episodes"]["mean_diff"] > 0),
        ("6e S2", sr["S2"]["paired_episodes"]["p"], sr["S2"]["paired_episodes"]["mean_diff"] > 0),
        ("6f M2", sm["M2"]["paired_episodes"]["p"], sm["M2"]["paired_episodes"]["mean_diff"] > 0),
        ("6f S1", sm["S1"]["paired_episodes"]["p"], sm["S1"]["paired_episodes"]["mean_diff"] > 0),
        ("6f S2", sm["S2"]["paired_episodes"]["p"], sm["S2"]["paired_episodes"]["mean_diff"] > 0),
        ("6g A1", kc["A"]["A1"]["p"], kc["A"]["A1"]["mcnemar_b_kc_only"] > kc["A"]["A1"]["mcnemar_c_env_only"]),
        ("6g G1", kc["B"]["heldout_actors"]["tests"]["G1"]["paired"]["p"],
         kc["B"]["heldout_actors"]["tests"]["G1"]["paired"]["mean_diff"] > 0),
    ]
    m = len(fam)
    order = sorted(range(m), key=lambda i: fam[i][1])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * fam[i][1]))
        adj[i] = run
    return [(n, p, ok, adj[i]) for i, (n, p, ok) in enumerate(fam)]


def main():
    with open(os.path.join(R, "README.md"), encoding="utf-8") as f:
        text = f.read()
    if "--holm" in sys.argv:
        for n, p, ok, a in holm_family():
            print(f"{n}: p={p:.3g} holm={a:.3g} right_direction={ok}")
    cs = checks()
    flat = " ".join(text.split())  # README lines are wrapped; compare with whitespace collapsed
    bad = [(n, s) for n, s in cs if " ".join(s.split()) not in flat]
    print(f"{len(cs) - len(bad)} of {len(cs)} README numbers match the result files")
    for n, s in bad:
        print(f"  MISSING/MISMATCH: {n}: expected text '{s}'")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
