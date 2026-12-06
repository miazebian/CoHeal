"""Paper figures from the frozen Step 3b / Step 4 artifacts (no experiment is run here).

Run from the CoHeal folder:  ..\\.venv\\Scripts\\python.exe paper\\make_figures.py
Writes paper/figures/fig*.pdf (vector, for LaTeX) and .png (preview). All data are SYNTHETIC simulator outcomes.
Colour follows the method, never its rank (fixed slots, validated for colour-vision deficiency); every series is
also identified by a direct label or marker shape, so no figure relies on colour alone (print-safe).
"""
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from coheal.scenarios import stabilisation as st  # noqa: E402

ROOT = Path("artifacts/step3b-stabilisation")
OUT = Path("paper/figures")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
# Fixed entity colours (validated categorical slots 1-6) and marker shapes (secondary encoding).
COLOR = {"COHEAL_QMIX": "#257de0", "MATRA_ADAPTED": "#f47230", "QMIX": "#00b894", "GDRR_IMMORTAL": "#f2a600",
         "GDRR_ON_R1": "#ee7fac", "COHEAL_NO_DEP": "#6a4ce2"}
MARK = {"COHEAL_QMIX": "o", "MATRA_ADAPTED": "s", "QMIX": "^", "GDRR_IMMORTAL": "D", "GDRR_ON_R1": "v",
        "COHEAL_NO_DEP": "P"}
LABEL = {"COHEAL_QMIX": "CoHeal", "MATRA_ADAPTED": "MATRA-adapted", "QMIX": "QMIX", "GDRR_IMMORTAL": "GDRR (immortal)",
         "GDRR_ON_R1": "GDRR (on R1)", "COHEAL_NO_DEP": "CoHeal w/o dependency"}
RULE = "#8a8a8a"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300, "lines.linewidth": 2})


def report(name):
    return json.loads((ROOT / "reports" / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1: the 10 pre-declared held-out tests
def fig_forest():
    def contrast(rep, group, name):
        v = report(rep)["groups"][group]["contrasts"][name]
        return v["mean_difference"], v["two_level_ci95"]

    c2 = json.loads((ROOT / "c2-heldout" / "summary.json").read_text(encoding="utf-8"))
    h5 = c2["comparisons"]["R1_lost|all"]["COHEAL_SEED-minus-GDRR_RULE_ON_R1|mission_loss"]
    rows = [("H1  recover the recoverer (5-UAV, R1 lost) vs GDRR on R1", *contrast("H-c1-R", "family=r1_lost", "COHEAL_QMIX-minus-GDRR_ON_R1")),
            ("H2a Seed ablation (5-UAV variants)", *contrast("H-ablation-c1-R", "all", "COHEAL_QMIX-minus-COHEAL_NO_SEED")),
            ("H2b Seed ablation (base)", *contrast("H-ablation-base-R", "all", "COHEAL_QMIX-minus-COHEAL_NO_SEED"))]
    for setting in ("R", "A", "B", "C2"):
        rows.append((f"H3  vs GDRR on R1, seed coordination, setting {setting}",
                     *contrast(f"H-base-{setting}", "family=seed_coordination", "COHEAL_QMIX-minus-GDRR_ON_R1")))
    rows += [("H4a own dependencies, costly attempts, vs w/o dependency", *contrast("H-d-C2", "all", "COHEAL_QMIX-minus-COHEAL_NO_DEP")),
             ("H4b own dependencies, costly attempts, vs MATRA-adapted", *contrast("H-d-C2", "all", "COHEAL_QMIX-minus-MATRA_ADAPTED")),
             ("H5  architecture at 12/24/48 UAVs (rule-based) vs GDRR on R1", h5["mean_difference"], h5["ci95"])]
    fig, ax = plt.subplots(figsize=(7.1, 3.1))
    for i, (name, d, (lo, hi)) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=COLOR["COHEAL_QMIX"], lw=2, solid_capstyle="round")
        ax.plot(d, y, "o", ms=6, color=COLOR["COHEAL_QMIX"], mec="white", mew=1.2, zorder=3)
        ax.text(0.35, y, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=7, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
    ax.set_xlim(-8, 2.6)
    ax.set_xlabel("CoHeal minus comparator, mission loss (outage-seconds); < 0 = CoHeal better")
    ax.set_title("Pre-declared held-out tests (95% CI; two-level bootstrap; H5 system-level)", fontsize=8, color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_heldout_forest")


# ---------------------------------------------------------------- Fig. 2: Experiment D, setting R vs C2
def fig_experiment_d():
    arms = ("COHEAL_QMIX", "COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL")
    groups = (("family=prereq_seen", "seen"), ("family=prereq_unseen", "unseen"),
              ("family=decoy", "decoy"), ("all", "all cases"))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
    width = .15
    for ax, setting, title in zip(axes, ("R", "C2"), ("Setting R: failed command rejected at once",
                                                      "Setting C2: failed command holds its locks for 2 s")):
        rep = report(f"H-d-{setting}")
        for j, arm in enumerate(arms):
            xs = [i + (j - 2) * width for i in range(len(groups))]
            vals = [rep["groups"][g]["arms"][arm]["loss"] for g, _ in groups]
            cis = [rep["groups"][g]["arms"][arm]["per_seed_ci95"] for g, _ in groups]
            ax.bar(xs, vals, width * .88, color=COLOR[arm], label=LABEL[arm], zorder=2)
            ax.errorbar(xs, vals, yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]],
                        fmt="none", ecolor=INK, elinewidth=.8, capsize=1.5, zorder=3)
        for i, (g, _) in enumerate(groups):
            rule = rep["groups"][g]["arms"]["RULE_DEPENDENCY"]["loss"]
            ax.plot([i - .4, i + .4], [rule, rule], color=RULE, lw=1.4, ls="--", zorder=4)
        ax.set_xticks(range(len(groups)), [lab for _, lab in groups], fontsize=7)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mission loss (outage-seconds)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=RULE, ls="--", lw=1.4))
    labels.append("dependency rule (reference)")
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=7, bbox_to_anchor=(.5, 1.07))
    save(fig, "fig_experiment_d")


# ---------------------------------------------------------------- Fig. 3: AI-health dose-response
def fig_ai_health():
    data = json.loads((ROOT / "ai-health" / "rows.json").read_text(encoding="utf-8"))["wo"]["rows"]
    styles = {"RAW": ("#ec4647", "o", "no AI-health check (raw policy)"),
              "HEALTH_AWARE": (COLOR["COHEAL_QMIX"], "s", "CoHeal health-aware response"),
              "ALWAYS_RULE": (RULE, "^", "always dependency rule (control)")}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), sharey=True)
    for ax, kind, levels, xlabel in ((axes[0], "W", (0, .1, .3, 1.0), "Weight-noise scale (× tensor std)"),
                                     (axes[1], "O", (0, .1, .3), "Observation-corruption probability")):
        for arm, (color, marker, label) in styles.items():
            ys, los, his = [], [], []
            for level in levels:
                condition = "none:0.0" if level == 0 else f"{kind}:{level}"
                per_seed = {}
                for r in data:
                    if r["condition"] == condition and r["arm"] == arm:
                        per_seed.setdefault(r["seed"], []).append(r["mission_loss"])
                values = [mean(v) for v in per_seed.values()]
                ci = st.t_interval(values)
                ys.append(mean(values)); los.append(ci[0]); his.append(ci[1])
            xs = list(range(len(levels)))
            ax.fill_between(xs, los, his, color=color, alpha=.15, lw=0)
            ax.plot(xs, ys, color=color, marker=marker, ms=6, mec="white", mew=1, label=label)
        ax.set_xticks(range(len(levels)), ["intact" if l == 0 else str(l) for l in levels])
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mission loss (outage-seconds)")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "fig_ai_health")


# ---------------------------------------------------------------- Fig. 4: failed (rejected) commands
def fig_rejections():
    choice = json.loads((ROOT / "stage1_choice.json").read_text(encoding="utf-8"))
    suites = (("base_h", "R", 8, "Base, R"), ("base_h", "C2", 6, "Base, C2"), ("c1_h", "R", 8, "5-UAV variants, R"),
              ("d_h", "R", 8, "Own-dependency, R"), ("d_h", "C2", 8, "Own-dependency, C2"))
    arms = ("COHEAL_QMIX", "COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL", "GDRR_ON_R1")
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    offsets = {arm: (len(arms) / 2 - .5 - j) * .11 for j, arm in enumerate(arms)}   # one sub-row per method
    for i, (suite, setting, n, label) in enumerate(suites):
        y = len(suites) - 1 - i
        for arm in arms:
            path = st.unit_path(ROOT, suite, setting, arm, st.chosen_config(choice, arm), 7)
            if not path.exists():
                continue
            per_seed = []
            for seed in (7, 19, 31, 43, 59, 71, 83, 97)[:n]:
                ev = json.loads(st.unit_path(ROOT, suite, setting, arm, st.chosen_config(choice, arm), seed)
                                .read_text(encoding="utf-8"))["evaluation"]
                per_seed.append(mean(m["rejections"] for m in ev.values()))
            ax.plot(mean(per_seed), y + offsets[arm], MARK[arm], ms=5, color=COLOR[arm], mec="white", mew=.6,
                    zorder=3)
    ax.set_yticks(range(len(suites)), [s[3] for s in suites][::-1])
    ax.set_xlabel("Failed (rejected) commands per case")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], ls="", marker=MARK[a], ms=5, color=COLOR[a], mec="white", mew=.6) for a in arms]
    ax.legend(handles, [LABEL[a] for a in arms], fontsize=6.5, ncol=2, loc="upper center",
              bbox_to_anchor=(.42, -.2))
    save(fig, "fig_rejections")


# ---------------------------------------------------------------- Fig. 5: SHAP faithfulness (deletion test)
def fig_shap():
    s = json.loads((ROOT / "explainability" / "summary.json").read_text(encoding="utf-8"))["shap"]
    ks = sorted(s["deletion"], key=int)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    width = .36
    top = [s["deletion"][k]["mean_top"] for k in ks]
    rnd = [s["deletion"][k]["mean_random"] for k in ks]
    xs = range(len(ks))
    ax.bar([x - width / 2 for x in xs], top, width * .9, color=COLOR["COHEAL_QMIX"], label="top-k attributed fields")
    ax.bar([x + width / 2 for x in xs], rnd, width * .9, color=RULE, label="k random fields")
    for x, v in zip(xs, top):
        ax.text(x - width / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(list(xs), [f"k = {k}" for k in ks])
    ax.set_ylabel("Drop in preference score g")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_shap_deletion")


def fig_break_even():
    """Break-even failure rate p* (Eq. 48) of an extra always-on agent vs a dormant Seed, at 10 decisions/s."""
    data = json.loads(Path("artifacts/break-even/summary.json").read_text(encoding="utf-8"))
    names = {"plane_loss": "all recovery agents lost", "host_crash": "agent host crash",
             "gray_pure": "agent silently broken (gray)", "stochastic": "random correlated faults"}
    colors = ("#257de0", "#f47230", "#00b894", "#6a4ce2")
    marks = ("o", "s", "^", "P")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for (key, label), color, mark in zip(names.items(), colors, marks):
        grid = data["per_category"][key]["10.0"]["break_even_events_per_hour"]
        lam = sorted(grid, key=float)
        xs = [float(x) for x in lam]
        ys = [grid[x]["mean"] for x in lam]
        lo = [grid[x]["range"][0] for x in lam]
        hi = [grid[x]["range"][1] for x in lam]
        ax.fill_between(xs, lo, hi, color=color, alpha=.18, linewidth=0)
        ax.plot(xs, ys, color=color, marker=mark, markersize=4, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("λ: value of one CPU-second, in outage-seconds (assumed)")
    ax.set_ylabel("Break-even failures per mission hour")
    ax.text(.03, .96, "above a line: extra agent pays off\nbelow: Seed is the cheaper protection",
            transform=ax.transAxes, va="top", fontsize=7, color=INK2)
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "fig_break_even")


def fig_placement():
    """Experiment P (held-out): mission loss and share of R1's tasks restored, per placement arm."""
    data = json.loads(Path("artifacts/seed-placement/heldout/summary.json").read_text(encoding="utf-8"))["arms"]
    arms = ("NO_SEED", "FIXED", "RANDOM", "GREEDY", "EXACT", "EXTRA_ACTIVE")
    names = {"NO_SEED": "No Seed", "FIXED": "Fixed Seed (U05)", "RANDOM": "Random placement",
             "GREEDY": "Greedy (Eq. 28)", "EXACT": "Exact ILP (Eq. 26)", "EXTRA_ACTIVE": "Extra always-on agent"}
    colors = {"NO_SEED": "#8a8a8a", "FIXED": "#f47230", "RANDOM": "#6a4ce2", "GREEDY": "#00b894",
              "EXACT": "#257de0", "EXTRA_ACTIVE": "#f2a600"}
    marks = {"NO_SEED": "x", "FIXED": "s", "RANDOM": "P", "GREEDY": "^", "EXACT": "o", "EXTRA_ACTIVE": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    ys = list(range(len(arms)))[::-1]
    panels = ((axes[0], "r1_lost", "mission_loss", "Mission loss, R1 lost (outage-s; lower better)", 1.0),
              (axes[1], None, "r1_tasks_restored", "Share of R1's tasks restored (higher better)", 100.0))
    for ax, stratum, metric, label, scale in panels:
        strata = ((stratum, 0.0, "full"),) if stratum else (("r1_lost", 0.14, "all R1-lost faults"),
                                                            ("r1_lost_outside_design", -0.14, "faults outside $F_R$"))
        for key, offset, tag in strata:
            for y, arm in zip(ys, arms):
                cell = data[key][arm][metric]
                m, (lo, hi) = cell["mean"] * scale, (cell["ci95"][0] * scale, cell["ci95"][1] * scale)
                filled = tag != "faults outside $F_R$"
                ax.errorbar(m, y + offset, xerr=[[m - lo], [hi - m]], fmt=marks[arm], color=colors[arm],
                            mfc=colors[arm] if filled else "white", ms=5, capsize=2, lw=1.2)
        ax.set_xlabel(label)
        if stratum is None:
            ax.text(.02, -.32, "filled: all R1-lost faults   open: faults outside the design set $F_R$",
                    transform=ax.transAxes, fontsize=6.5, color=INK2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([names[a] for a in arms])
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    save(fig, "fig_placement")


if __name__ == "__main__":
    for make in (fig_forest, fig_experiment_d, fig_ai_health, fig_rejections, fig_shap, fig_break_even, fig_placement):
        make()
        print(f"{make.__name__} done")
