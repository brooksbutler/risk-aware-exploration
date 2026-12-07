"""Statistics, table rows, and Fig. 2 of the paper.

    python paper_tables.py results/main results/sensitivity [--fig figures/metrics.png]
                           [--md results/sensitivity_table.md] [--tex <dir>]

--fig writes Fig. 2, --md writes the sensitivity study as Markdown tables, and
--tex writes the LaTeX rows of the tables to <dir>.

Conventions
* State-matched quantities compare the executed plan with the plan of the second
  game solved from the same state and the same initial plans, averaged over the
  planning rounds of a trial and then paired over trials.
* Closed-loop exposure is the risk intensity mu * (1 + beta * xi) summed along
  the executed path, with xi evaluated on arrival. The hazard zone is the set
  of grid points with mu > 0.3.
* 95% confidence intervals of paired differences are t-intervals.
* Significance: two-sided Wilcoxon signed-rank tests with Holm correction over
  the family stated with each block.
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

PROFILES = [("10-10-10-10", "[10,10,10,10]"), ("50-50-10-10", "[50,50,10,10]"),
            ("10-10-1-1", "[10,10,1,1]"), ("50-10-10-10", "[50,10,10,10]")]
SENS_TEX = {"baseline": "baseline", "kappa=10": "$\\kappa=10$", "kappa=40": "$\\kappa=40$",
            "beta=0": "$\\beta_i=0$", "beta=1": "$\\beta_i=1$", "beta=10": "$\\beta_i=10$",
            "alpha=0": "$\\alpha=0$", "alpha=5": "$\\alpha=5$", "alpha=20": "$\\alpha=20$",
            "sigmaR=0.05": "$\\sigma_{\\mathcal R}=0.05$", "sigmaR=0.2": "$\\sigma_{\\mathcal R}=0.2$",
            "sigmaK=0.07": "$\\sigma_K=0.07$", "sigmaK=0.15": "$\\sigma_K=0.15$",
            "T=2": "$T=2$", "T=5": "$T=5$", "hazards=1": "$R=1$", "hazards=3": "$R=3$",
            "ratio=2": "$\\lambda=[20,20,10,10]$", "ratio=25": "$\\lambda=[250,250,10,10]$",
            "n=2": "$n=2$", "n=6": "$n=6$", "n=8": "$n=8$"}
ABLATION = "info=marginal"
CL = [("unexplored", "map unexplored"), ("hazard_zone_unexplored", "hazard zone unexplored"),
      ("safe_zone_unexplored", "safe zone unexplored"),
      ("steps_in_hazard_zone_high", "steps in hazard zone, high"), ("steps_in_hazard_zone_low", "steps in hazard zone, low"),
      ("exposure_high", "exposure, high"), ("exposure_low", "exposure, low"),
      ("value_weighted_exposure", "value-weighted exposure"), ("exposure_total", "total exposure"),
      ("min_pairwise_distance", "min pairwise distance"), ("path_overlap", "path overlap")]


# ----------------------------------------------------------------------------- statistics
def load(path):
    data = defaultdict(dict)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            data[(r["cond"], r["arm"])][int(r["seed"])] = r
    return data


def stat(d, base):
    d, base = np.asarray(d, float), np.asarray(base, float)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    b = base.mean()
    return dict(n=len(d), base=b, diff=d.mean(), half=half, p=p,
                rel=100.0 * d.mean() / abs(b) if b != 0 else float("nan"),
                rel_half=100.0 * half / abs(b) if b != 0 else float("nan"))


def sm(data, cond, arm, key):
    """State-matched: executed plan (arm) minus second plan, per trial."""
    rows = list(data[(cond, arm)].values())
    a = [float(r[f"sm_{key}_plan"]) for r in rows]
    b = [float(r[f"sm_{key}_second"]) for r in rows]
    return stat(np.subtract(a, b), b)


def cl(data, cond, arm, metric, base="selfish"):
    """Closed loop: arm minus base, paired over seeds."""
    A, B = data[(cond, arm)], data[(cond, base)]
    seeds = sorted(set(A) & set(B))
    a = [float(A[s][metric]) for s in seeds]
    b = [float(B[s][metric]) for s in seeds]
    return stat(np.subtract(a, b), b)


def cross(data, cond_a, arm_a, cond_b, arm_b, key):
    """Paired over seeds across two conditions (the scenario depends on the seed only)."""
    A, B = data[(cond_a, arm_a)], data[(cond_b, arm_b)]
    seeds = sorted(set(A) & set(B))
    a = [float(A[s][key]) for s in seeds]
    b = [float(B[s][key]) for s in seeds]
    return stat(np.subtract(a, b), b)


def wins(data, cond, arm):
    return 100.0 * np.mean([float(r["sm_plan_wins"]) for r in data[(cond, arm)].values()])


def level(data, cond, arm, key):
    v = np.array([float(r[key]) for r in data[(cond, arm)].values()])
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def apply_holm(cells):
    keys = list(cells)
    adj = holm(np.array([cells[k]["p"] for k in keys]))
    for k, q in zip(keys, adj):
        cells[k]["q"] = float(q)


def star(p):
    return "^{**}" if p < 0.01 else "^{*}" if p < 0.05 else ""


def pm(diff, half):
    dec = max(0, 1 - math.floor(math.log10(max(half, 1e-12))))
    return f"{diff:+.{dec}f}\\pm{half:.{dec}f}"


# ----------------------------------------------------------------------------- main study
def main_block(data, tex_dir):
    arms_of = lambda cond: [a for a in ("selfish", "value", "equal", "central") if (cond, a) in data]
    print("% ===== closed loop, main study: levels by planner (mean), and paired difference from selfish [95% CI], Holm over this block")
    cells = {}
    for cond, _ in PROFILES:
        for arm in arms_of(cond)[1:]:
            for k, _ in CL:
                cells[(cond, arm, k)] = cl(data, cond, arm, k)
    apply_holm(cells)
    for cond, tex in PROFILES:
        print(f"% --- {tex}")
        for k, label in CL:
            parts = [f"selfish {level(data, cond, 'selfish', k)[0]:.4g}"]
            for arm in arms_of(cond)[1:]:
                c = cells[(cond, arm, k)]
                parts.append(f"{arm} {c['base'] + c['diff']:.4g} (d {c['diff']:+.3g} +-{c['half']:.2g}, {c['rel']:+.0f}%{star(c['q']).replace('^', '').strip('{}')}, p {c['p']:.2g})")
            print(f"%   {label:28}: " + "; ".join(parts))
    print("% --- value-based minus equal weights, paired over seeds (closed loop)")
    ve = {}
    for cond, tex in PROFILES:
        if (cond, "equal") not in data:
            continue
        for k, label in CL[:9]:
            ve[(cond, tex, k, label)] = cl(data, cond, "value", k, base="equal")
    apply_holm(ve)
    print(f"%   (Holm over these {len(ve)} comparisons: q)")
    for (cond, tex, k, label), c in ve.items():
        print(f"%   {tex} {label:28}: equal {c['base']:.4g}, value {c['base'] + c['diff']:.4g}, d {c['diff']:+.3g} +-{c['half']:.2g} ({c['rel']:+.0f}%), p {c['p']:.2g}, q {c['q']:.2g}")

    print("% ===== Table II (state-matched): profile | rounds won | dPhi +- half | dPhi relative (%) | du high | du low")
    rows, cells = [], {}
    for cond, tex in PROFILES:
        rows.append((cond, "value", tex))
    for cond, tex in PROFILES[1:]:
        rows.append((cond, "equal", tex))
    for cond, arm, tex in rows:
        for key in ("phi", "uhigh", "ulow", "expohigh", "expolow"):
            cells[(cond, arm, key)] = sm(data, cond, arm, key)
    apply_holm(cells)
    lines = []
    for cond, arm, tex in rows:
        if (cond, arm) == (PROFILES[0][0], "value"):
            lines.append("\\multicolumn{6}{l}{\\textit{Altruistic (value-based)}} \\\\")
        if (cond, arm) == (PROFILES[1][0], "equal"):
            lines.append("\\multicolumn{6}{l}{\\textit{Equal-weight cooperative}} \\\\")
        c = lambda k: cells[(cond, arm, k)]
        out = [f"${tex}$", f"${wins(data, cond, arm):.0f}$",
               f"${pm(c('phi')['diff'], c('phi')['half'])}{star(c('phi')['q'])}$", f"${c('phi')['rel']:+.1f}$"]
        for k in ("uhigh", "ulow"):
            out.append(f"${c(k)['diff']:+.1f}{star(c(k)['q'])}$")
        lines.append(" & ".join(out) + " \\\\")
        print(f"%   {tex} {arm}: Phi selfish {c('phi')['base']:.4g}, dPhi rel {c('phi')['rel']:+.1f}%; "
              f"planned exposure selfish high {c('expohigh')['base']:.3f} low {c('expolow')['base']:.3f}; "
              f"rel change high {c('expohigh')['rel']:+.0f}% low {c('expolow')['rel']:+.0f}%; "
              f"u selfish high {c('uhigh')['base']:.2f} low {c('ulow')['base']:.2f}; "
              f"team information rel {sm(data, cond, arm, 'info')['rel']:+.1f}% (p {sm(data, cond, arm, 'info')['p']:.2g}); "
              f"usum d {sm(data, cond, arm, 'usum')['diff']:+.3g} (p {sm(data, cond, arm, 'usum')['p']:.2g})")
    print("\n".join(lines))
    if tex_dir:
        open(os.path.join(tex_dir, "table2_rows.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("% --- along selfish runs (altruistic second plan minus selfish plan)")
    for cond, tex in PROFILES:
        rws = list(data[(cond, "selfish")].values())
        d = [float(r["sm_phi_second"]) - float(r["sm_phi_plan"]) for r in rws]
        s = stat(d, [float(r["sm_phi_plan"]) for r in rws])
        w = 100.0 * np.mean([float(r["sm_second_wins"]) for r in rws])
        print(f"%   {tex}: rounds won {w:.0f}%, dPhi {s['diff']:+.3g} +-{s['half']:.2g} ({s['rel']:+.1f}%), p={s['p']:.3g}")
    print("% --- centralized minus sequential (state-matched)")
    for cond, tex in PROFILES:
        s = sm(data, cond, "central", "phi")
        rws = list(data[(cond, "central")].values())
        seq = list(data[(cond, "value")].values())
        print(f"%   {tex}: won {wins(data, cond, 'central'):.0f}%, dPhi {s['diff']:+.3g} +-{s['half']:.2g} ({s['rel']:+.1f}%), p={s['p']:.3g}; "
              f"grad evals/round central {np.mean([float(r['grad_evals_per_round']) for r in rws]):.0f} vs sequential "
              f"{np.mean([float(r['grad_evals_per_round']) for r in seq]):.0f}")
    print("% --- value minus equal, state-matched differences paired over seeds")
    for cond, tex in PROFILES[1:]:
        A, B = data[(cond, "value")], data[(cond, "equal")]
        seeds = sorted(set(A) & set(B))
        for key in ("phi", "uhigh", "ulow", "usum", "expohigh", "expolow"):
            da = np.array([float(A[s][f"sm_{key}_plan"]) - float(A[s][f"sm_{key}_second"]) for s in seeds])
            db = np.array([float(B[s][f"sm_{key}_plan"]) - float(B[s][f"sm_{key}_second"]) for s in seeds])
            s = stat(da - db, np.ones(len(seeds)))
            print(f"%   {tex} {key}: value {da.mean():+.4g}, equal {db.mean():+.4g}, diff {s['diff']:+.4g} +-{s['half']:.3g}, p {s['p']:.3g}")


# ----------------------------------------------------------------------------- sensitivity study
def sens_block(data, tex_dir):
    print("% ===== sensitivity study, altruistic against selfish: variation | rounds won | hazard zone unexplored: selfish, altruistic | exposure high: selfish, altruistic | exposure low: selfish, altruistic")
    conds = [c for c in SENS_TEX if (c, "value") in data]
    shown_keys = ("phi", "hazard_zone_unexplored", "exposure_high", "exposure_low")
    cells = {}
    for c in conds:
        cells[(c, "phi")] = sm(data, c, "value", "phi")
        for k in ("hazard_zone_unexplored", "exposure_high", "exposure_low", "unexplored", "value_weighted_exposure",
                  "steps_in_hazard_zone_high", "steps_in_hazard_zone_low"):
            cells[(c, k)] = cl(data, c, "value", k)
    shown = {k: v for k, v in cells.items() if k[1] in shown_keys}     # Holm family of the table
    apply_holm(shown)
    lines = []
    for c in conds:
        phi = cells[(c, "phi")]
        hz, rh, rl = cells[(c, "hazard_zone_unexplored")], cells[(c, "exposure_high")], cells[(c, "exposure_low")]
        un, vw = cells[(c, "unexplored")], cells[(c, "value_weighted_exposure")]
        sh, sl = cells[(c, "steps_in_hazard_zone_high")], cells[(c, "steps_in_hazard_zone_low")]
        out = [SENS_TEX[c], f"${wins(data, c, 'value'):.0f}$",
               f"${100 * hz['base']:.0f}$", f"${100 * (hz['base'] + hz['diff']):.0f}{star(hz['q'])}$",
               f"${rh['base']:.1f}$", f"${rh['base'] + rh['diff']:.1f}{star(rh['q'])}$",
               f"${rl['base']:.1f}$", f"${rl['base'] + rl['diff']:.1f}{star(rl['q'])}$"]
        lines.append(" & ".join(out) + " \\\\")
        print(f"%   {c}: map unexplored {un['base']:.3f} -> {un['base'] + un['diff']:.3f} (p {un['p']:.2g}); "
              f"vw exposure {vw['base']:.4g} -> {vw['base'] + vw['diff']:.4g}; "
              f"steps hz high {sh['base']:.3f} -> {sh['base'] + sh['diff']:.3f} (p {sh['p']:.2g}), "
              f"low {sl['base']:.3f} -> {sl['base'] + sl['diff']:.3f}; "
              f"exposure high p {rh['p']:.2g} rel {rh['rel']:+.0f}%, low rel {rl['rel']:+.0f}%; Phi selfish {phi['base']:.4g}")
    print("\n".join(lines))
    if tex_dir:
        open(os.path.join(tex_dir, "sensitivity_rows.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    wl = [wins(data, c, "value") for c in conds]
    print(f"% dPhi positive in {sum(cells[(c, 'phi')]['diff'] > 0 for c in conds)} of {len(conds)}, significant in "
          f"{sum(shown[(c, 'phi')]['q'] < 0.05 and cells[(c, 'phi')]['diff'] > 0 for c in conds)}; rounds won {min(wl):.0f}% to {max(wl):.0f}%")
    for k in shown_keys[1:]:
        dn = sum(cells[(c, k)]["diff"] < 0 for c in conds)
        sg = sum(shown[(c, k)]["q"] < 0.05 for c in conds)
        print(f"% {k}: decreases in {dn} of {len(conds)}; significant change in {sg}")

    conds = [c for c in SENS_TEX if (c, "equal") in data]
    if conds:
        print(f"% ===== sensitivity: value-based minus equal weights, paired, {len(conds)} conditions (Holm over the three displayed metrics x conditions)")
        keys3 = ("hazard_zone_unexplored", "exposure_high", "value_weighted_exposure")
        cells = {(c, k): cl(data, c, "value", k, base="equal") for c in conds for k in keys3}
        apply_holm(cells)
        for c in conds:
            hz, rh, vw = (cells[(c, k)] for k in keys3)
            rl = cl(data, c, "value", "exposure_low", base="equal")
            tot = cl(data, c, "value", "exposure_total", base="equal")
            print(f"%   {c:12}: hazard zone unexplored equal {100 * hz['base']:.0f} -> value {100 * (hz['base'] + hz['diff']):.0f} (q {hz['q']:.2g}); "
                  f"exposure high {rh['base']:.1f} -> {rh['base'] + rh['diff']:.1f} ({rh['rel']:+.0f}%, q {rh['q']:.2g}); "
                  f"exposure low {rl['base']:.1f} -> {rl['base'] + rl['diff']:.1f}; "
                  f"vw exposure {vw['rel']:+.0f}% (q {vw['q']:.2g}); total exposure {tot['rel']:+.0f}%")
        for k, name in zip(keys3, ("hazard zone unexplored lower", "exposure high lower", "vw exposure lower")):
            lower = [c for c in conds if cells[(c, k)]["diff"] < 0]
            sig = [c for c in lower if cells[(c, k)]["q"] < 0.05]
            sig_up = [c for c in conds if cells[(c, k)]["diff"] > 0 and cells[(c, k)]["q"] < 0.05]
            print(f"% {name} under value-based than under equal weights in {len(lower)} of {len(conds)}, significantly in {len(sig)}; "
                  f"exceptions {[c for c in conds if c not in lower]}; significantly higher in {sig_up}")
        print("% ===== matched exploration: value-based at a larger risk weight versus equal weights (paired over seeds)")
        for (ca, cb) in (("kappa=40", "baseline"), ("baseline", "kappa=10")):
            if (ca, "value") in data and (cb, "equal") in data:
                for k, label in (("hazard_zone_unexplored", "hazard zone unexplored"), ("unexplored", "map unexplored"),
                                 ("exposure_high", "exposure high"), ("exposure_low", "exposure low"),
                                 ("value_weighted_exposure", "value-weighted exposure"), ("exposure_total", "total exposure")):
                    s = cross(data, ca, "value", cb, "equal", k)
                    print(f"%   value@{ca} vs equal@{cb} {label:26}: equal {s['base']:.4g}, value {s['base'] + s['diff']:.4g}, d {s['diff']:+.3g} +-{s['half']:.2g} ({s['rel']:+.0f}%), p {s['p']:.2g}")
    if (ABLATION, "value") in data:
        print("% ===== ablation: each robot credited with its own marginal information")
        for arm in ("value", "equal"):
            for k, label in CL:
                c = cl(data, ABLATION, arm, k)
                print(f"%   {arm:6} vs selfish {label:28}: selfish {c['base']:.4g}, {arm} {c['base'] + c['diff']:.4g} (d {c['diff']:+.3g} +-{c['half']:.2g}, p {c['p']:.2g})")
        s = sm(data, ABLATION, "value", "phi")
        print(f"%   state-matched: rounds won {wins(data, ABLATION, 'value'):.0f}%, dPhi {s['diff']:+.3g} +-{s['half']:.2g} ({s['rel']:+.1f}%), p {s['p']:.2g}")
        hz, rh, rl = (cl(data, ABLATION, "value", k) for k in ("hazard_zone_unexplored", "exposure_high", "exposure_low"))
        print("%   table row: " + " & ".join(["own information", f"${wins(data, ABLATION, 'value'):.0f}$",
              f"${100 * hz['base']:.0f}$", f"${100 * (hz['base'] + hz['diff']):.0f}$", f"${rh['base']:.1f}$",
              f"${rh['base'] + rh['diff']:.1f}$", f"${rl['base']:.1f}$", f"${rl['base'] + rl['diff']:.1f}$"]) + " \\\\"
              + f"   (p: hz {hz['p']:.2g}, high {rh['p']:.2g}, low {rl['p']:.2g})")


SENS_MD = {"baseline": "baseline", "kappa=10": "kappa = 10", "kappa=40": "kappa = 40",
           "beta=0": "beta = 0", "beta=1": "beta = 1", "beta=10": "beta = 10",
           "alpha=0": "alpha = 0", "alpha=5": "alpha = 5", "alpha=20": "alpha = 20",
           "sigmaR=0.05": "sigma_R = 0.05", "sigmaR=0.2": "sigma_R = 0.2",
           "sigmaK=0.07": "sigma_K = 0.07", "sigmaK=0.15": "sigma_K = 0.15",
           "T=2": "T = 2", "T=5": "T = 5", "hazards=1": "R = 1", "hazards=3": "R = 3",
           "ratio=2": "lambda = [20,20,10,10]", "ratio=25": "lambda = [250,250,10,10]",
           "n=2": "n = 2", "n=6": "n = 6", "n=8": "n = 8"}


def sensitivity_markdown(data, path):
    """The sensitivity study as Markdown tables (same statistics and Holm families as sens_block)."""
    mark = lambda q: "**" if q < 0.01 else "*" if q < 0.05 else ""
    conds = [c for c in SENS_MD if (c, "value") in data]
    keys = ("hazard_zone_unexplored", "exposure_high", "exposure_low")
    vs_selfish = {(c, "phi"): sm(data, c, "value", "phi") for c in conds}
    vs_selfish.update({(c, k): cl(data, c, "value", k) for c in conds for k in keys})
    apply_holm(vs_selfish)
    keys3 = ("hazard_zone_unexplored", "exposure_high", "value_weighted_exposure")
    vs_equal = {(c, k): cl(data, c, "value", k, base="equal") for c in conds for k in keys3}
    apply_holm(vs_equal)
    n = len(data[("baseline", "value")])
    L = ["# Sensitivity study", "",
         f"One-at-a-time variations around `lambda = [50,50,10,10]` and the baseline settings, {n} paired trials per row.",
         "S: selfish planner. A: altruistic planner (value-based relatedness). E: equal-weight cooperative planner.", "",
         "- Rounds: share of planning rounds (%) in which the altruistic plan attains a higher weighted social welfare "
         "than the selfish plan computed from the same state.",
         "- Hazard zone: share of the hazard zone left unexplored at the end of a trial (%).",
         "- Exposure: hazard exposure per robot of the higher- and lower-valued class along the executed paths.",
         "- `R` is the number of hazards and `sigma_R` the length scale of the redundancy kernel. For `n` other than 4, "
         "half of the robots have value 50 and half have value 10.",
         "- Stars on the A columns mark a significant difference from the selfish planner (* p < 0.05, ** p < 0.01; "
         "two-sided Wilcoxon signed-rank tests, Holm correction over the starred columns and the welfare gain of all rows).",
         "- The last row is an ablation in which each robot is credited with its own marginal contribution to the "
         "information instead of the information of the team. It is not part of the correction family.", "",
         "| Variation | Rounds | Hazard zone S | A | E | Exposure high S | A | E | Exposure low S | A | E |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def row(c, label, starred):
        cells = [label, f"{wins(data, c, 'value'):.0f}"]
        for k, scale, fmt in ((keys[0], 100.0, "{:.0f}"), (keys[1], 1.0, "{:.1f}"), (keys[2], 1.0, "{:.1f}")):
            a = vs_selfish[(c, k)] if starred else cl(data, c, "value", k)
            cells.append(fmt.format(scale * a["base"]))
            cells.append(fmt.format(scale * (a["base"] + a["diff"])) + (mark(a["q"]) if starred else ""))
            cells.append(fmt.format(scale * level(data, c, "equal", k)[0]) if (c, "equal") in data else "")
        return "| " + " | ".join(cells) + " |"

    L += [row(c, SENS_MD[c], True) for c in conds]
    if (ABLATION, "value") in data:
        L.append(row(ABLATION, "own information (ablation)", False))
    L += ["", "## Value-based relatedness against equal weights", "",
          "Paired differences between the altruistic and the equal-weight planner. Stars: * q < 0.05, ** q < 0.01 after "
          "Holm correction over the three columns and all rows.", "",
          "| Variation | Hazard zone unexplored (points) | Exposure high (%) | Value-weighted exposure (%) | Total exposure (%) |",
          "| --- | --- | --- | --- | --- |"]
    for c in conds:
        hz, rh, vw = (vs_equal[(c, k)] for k in keys3)
        tot = cl(data, c, "value", "exposure_total", base="equal")
        L.append(f"| {SENS_MD[c]} | {100 * hz['diff']:+.0f}{mark(hz['q'])} | {rh['rel']:+.0f}{mark(rh['q'])} | "
                 f"{vw['rel']:+.0f}{mark(vw['q'])} | {tot['rel']:+.0f} |")
    L += ["", "## Matched exploration", "",
          "The altruistic planner at one risk weight against the equal-weight planner at a smaller one, paired over trials "
          "(uncorrected p-values).", "",
          "| Comparison | Quantity | Equal weights | Altruistic | Difference (%) | p |", "| --- | --- | --- | --- | --- | --- |"]
    for ca, cb in (("baseline", "kappa=10"), ("kappa=40", "baseline")):
        name = f"A at {SENS_MD[ca].replace('baseline', 'kappa = 20')} vs E at {SENS_MD[cb].replace('baseline', 'kappa = 20')}"
        for k, label, scale, fmt in (("hazard_zone_unexplored", "hazard zone unexplored (%)", 100.0, "{:.0f}"),
                                      ("exposure_high", "exposure, higher-valued", 1.0, "{:.1f}"),
                                      ("exposure_low", "exposure, lower-valued", 1.0, "{:.1f}"),
                                      ("value_weighted_exposure", "value-weighted exposure", 1.0, "{:.0f}"),
                                      ("exposure_total", "total exposure", 1.0, "{:.1f}")):
            s = cross(data, ca, "value", cb, "equal", k)
            rel = "0" if abs(s["rel"]) < 0.5 else f"{s['rel']:+.0f}"
            L.append(f"| {name} | {label} | {fmt.format(scale * s['base'])} | {fmt.format(scale * (s['base'] + s['diff']))} | "
                     f"{rel} | {s['p']:.2g} |")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("% wrote", path)


def diagnostics(name, data):
    rows = [r for d in data.values() for r in d.values()]
    val = [r for r in rows if r["arm"] == "value"]
    f = lambda rs, k: [float(r[k]) for r in rs if r.get(k, "") != ""]
    print(f"% ===== diagnostics, {name}: {len(rows)} trials, {len(val)} altruistic trials")
    print(f"%   largest decrease of Phi over sweeps in any altruistic round: {max(f(val, 'phi_largest_decrease')):.1e}")
    print(f"%   altruistic planner: median residual {np.median(f(val, 'residual_median')):.1e}; rounds at the sweep limit "
          f"{100 * np.mean(f(val, 'rounds_at_cap')):.1f}%; sweeps/round {np.mean(f(val, 'sweeps_per_round')):.2f}; "
          f"gradient evaluations/round {np.mean(f(val, 'grad_evals_per_round')):.0f}")
    if f(val, "hess_negdef_share"):
        by = {}
        for r in val:
            by.setdefault(r["cond"], []).append(float(r["hess_negdef_share"]))
        print(f"%   Hessian of Phi negative definite in {100 * np.mean(f(val, 'hess_negdef_share')):.1f}% of altruistic planning rounds; "
              + ", ".join(f"{k} {100 * np.mean(v):.1f}%" for k, v in by.items()))


# ----------------------------------------------------------------------------- Fig. 2
def figure(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [("selfish", "Selfish", "tab:gray"), ("value", "Altruistic (value-based)", "tab:orange"),
            ("equal", "Equal-weight cooperative", "tab:green"), ("central", "Centralized", "tab:purple")]
    panels = [("unexplored", "Map left unexplored (%)", 100.0), ("hazard_zone_unexplored", "Hazard zone left unexplored (%)", 100.0),
              ("exposure_high", "Hazard exposure, higher-valued robots", 1.0),
              ("exposure_low", "Hazard exposure, lower-valued robots", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    width = 0.2
    for ax, (key, title, scale) in zip(axes, panels):
        for a_idx, (arm, label, color) in enumerate(arms):
            xs, ys, es = [], [], []
            for c_idx, (cond, _) in enumerate(PROFILES):
                if (cond, arm) not in data:
                    continue
                m, h = level(data, cond, arm, key)
                xs.append(c_idx + (a_idx - 1.5) * width)
                ys.append(scale * m)
                es.append(scale * h)
            ax.bar(xs, ys, width, yerr=es, capsize=2.5, color=color, label=label)
        ax.set_xticks(range(len(PROFILES)))
        ax.set_xticklabels([t for _, t in PROFILES], rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("% wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("sens")
    ap.add_argument("--fig", default=None)
    ap.add_argument("--tex", default=None)
    ap.add_argument("--md", default=None, help="write the sensitivity study as Markdown tables to this file")
    a = ap.parse_args()
    main = load(os.path.join(a.main, "trials.csv"))
    main_block(main, a.tex)
    diagnostics("main", main)
    if os.path.exists(os.path.join(a.sens, "trials.csv")):
        sens = load(os.path.join(a.sens, "trials.csv"))
        sens_block(sens, a.tex)
        diagnostics("sensitivity", sens)
        if a.md:
            sensitivity_markdown(sens, a.md)
    if a.fig:
        figure(main, a.fig)
