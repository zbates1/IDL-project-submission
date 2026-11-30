"""Aggregate paper/results/seed*.json into tables (Markdown + LaTeX) and figures.

    python paper/analyze.py

Outputs to paper/results/: summary.md, table_{main,stress,real}.tex, fig_per_curve.pdf/.png,
fig_stress.pdf/.png, fig_dann_selection.pdf/.png.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
RES = REPO_ROOT / "paper" / "results"
REAL_PATH = REPO_ROOT / "data" / "real" / "processed" / "real_cvs.npz"
N_BOOT = 10_000

METHOD_LABELS = {
    "features_logistic": "Features + LR",
    "features_random_forest": "Features + RF",
    "features_xgboost": "Features + XGBoost",
    "source_only": "ResNet1D-18 (source only)",
    "source_canonical_sign": "  + sign canonicalization",
    "adabn": "  + AdaBN",
    "dann": "  + DANN (original BN handling)",
    "dann_bnfrozen": "  + DANN (BN frozen)",
    "adda": "  + ADDA",
}
STRESS_LABELS = {
    "clean": "Clean (6 distinct rates)", "single_rate_0.1": "One rate (0.1 V/s) ×6",
    "single_rate_1.0": "One rate (1.0 V/s) ×6", "two_rates": "Two rates (0.1, 1.0 ×5)",
    "sign_flip": "Current sign flipped", "time_reversed": "Sweep time-reversed",
    "rate_label_x0.1": "Rate channel ×0.1", "rate_label_x2": "Rate channel ×2",
    "digitized_32pt": "Digitized (32 pts, 2 dp)",
}


def real_curve_spec() -> list[dict]:
    """Per real curve: distinct traces, scan-rate range, raw vs digitized."""
    d = np.load(REAL_PATH, allow_pickle=True)
    out = []
    for sig, sr, lab, src in zip(d["signals"], d["scan_rates"], d["labels"], d["sources"]):
        uniq = []
        for t in sig:
            if not any(np.allclose(t, u) for u in uniq):
                uniq.append(t)
        in_range = bool(np.all((sr >= 0.1 - 1e-9) & (sr <= 1.0 + 1e-9)))
        n = len(uniq)
        group = ("A: 6 rates, in range" if n == 6 and in_range else
                 "B: 6 rates, out of range" if n == 6 else
                 "C: 2-4 rates" if n > 1 else "D: 1 rate")
        out.append({"source": str(src), "label": str(lab), "n_traces": n, "in_range": in_range,
                    "raw": str(src).startswith("zenodo"), "group": group})
    return out


def load() -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted(RES.glob("seed*.json"))]
    if not runs:
        raise SystemExit(f"No results in {RES}")
    return runs


def bootstrap_ci(correct: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """correct: (n_seeds, n_curves) 0/1. Resample curves, average over seeds."""
    per_curve = correct.mean(0)
    n = len(per_curve)
    boots = per_curve[rng.integers(0, n, (N_BOOT, n))].mean(1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided McNemar p for paired 0/1 vectors."""
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(n01, n01 + n10, 0.5).pvalue)


def main() -> None:
    runs = load()
    rng = np.random.default_rng(0)
    mechs = runs[0]["mechanisms"]
    y_true = np.array([mechs.index(l) for l in runs[0]["real_labels"]])
    sources = runs[0]["real_sources"]
    n_curves = len(y_true)
    spec_all = {s["source"]: s for s in real_curve_spec()}
    spec = [spec_all[s] for s in sources]
    counts = Counter(runs[0]["real_labels"])
    majority = max(counts.values()) / n_curves
    prior_random = sum((c / n_curves) ** 2 for c in counts.values())

    methods = [m for m in METHOD_LABELS if all(m in r.get("methods", {}) for r in runs)]
    correct = {m: np.array([np.array(r["methods"][m]["real_pred"]) == y_true for r in runs]).astype(int)
               for m in methods}

    lines = [f"# Results ({len(runs)} seeds, {n_curves} real CVs)\n",
             f"Real class counts: {dict(counts)}. Chance (uniform, {len(mechs)} classes) = "
             f"{1 / len(mechs):.1%}; prior-matched random = {prior_random:.1%}; "
             f"always-majority ({counts.most_common(1)[0][0]}) = {majority:.1%}.\n",
             "| Method | Sim test acc | Real acc (mean ± sd) | Real 95% CI (bootstrap) | "
             "p vs 25% | p vs majority | Seeds differing from source (McNemar p<.05) |",
             "|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lcccc}", r"\toprule",
           r"Method & Sim. test acc. & Real acc. & 95\% CI & $p_{\mathrm{chance}}$ \\", r"\midrule"]
    for m in methods:
        c = correct[m]
        accs = c.mean(1)
        sims = [r["methods"][m].get("sim_test_acc") for r in runs]
        sim_s = (f"{np.mean(sims):.3f} ± {np.std(sims):.3f}" if None not in sims else "—")
        lo, hi = bootstrap_ci(c, rng)
        k = int(round(c.mean(0).sum()))
        p_chance = binomtest(k, n_curves, 1 / len(mechs), alternative="greater").pvalue
        p_major = binomtest(k, n_curves, majority, alternative="greater").pvalue
        if m != "source_only" and "source_only" in correct:
            diff = sum(mcnemar_exact(correct["source_only"][i], c[i]) < 0.05 for i in range(len(runs)))
            diff_s = f"{diff}/{len(runs)}"
        else:
            diff_s = "—"
        lines.append(f"| {METHOD_LABELS[m].strip()} | {sim_s} | {accs.mean():.1%} ± {accs.std():.1%} | "
                     f"[{lo:.1%}, {hi:.1%}] | {p_chance:.3f} | {p_major:.3f} | {diff_s} |")
        sim_tex = (f"{100 * np.mean(sims):.1f} $\\pm$ {100 * np.std(sims):.1f}"
                   if None not in sims else "--")
        tex.append(f"{METHOD_LABELS[m].strip()} & {sim_tex} & "
                   f"{100 * accs.mean():.1f} $\\pm$ {100 * accs.std():.1f} & "
                   f"[{100 * lo:.0f}, {100 * hi:.0f}] & {p_chance:.2f} \\\\")
    tex += [r"\midrule",
            f"Always-majority (EC) & -- & {100 * majority:.1f} & -- & -- \\\\",
            f"Uniform random & -- & {100 / len(mechs):.1f} & -- & -- \\\\",
            r"\bottomrule", r"\end{tabular}"]

    # What the models predict, pooled over seeds (vs. the true class mix)
    lines += ["\n## Predicted class distribution on real CVs (pooled over seeds)\n",
              "| Method | " + " | ".join(mechs) + " |", "|---|" + "---|" * len(mechs),
              "| True labels | " + " | ".join(f"{(y_true == k).mean():.0%}" for k in range(len(mechs))) + " |"]
    for m in methods:
        preds = np.concatenate([np.array(r["methods"][m]["real_pred"]) for r in runs])
        lines.append(f"| {METHOD_LABELS[m].strip()} | " +
                     " | ".join(f"{(preds == k).mean():.0%}" for k in range(len(mechs))) + " |")

    # Few-shot
    if all("few_shot_1pc" in r for r in runs):
        fs = np.array([[s["test_acc"] for s in r["few_shot_1pc"]] for r in runs])
        lines.append(f"\nFew-shot (1 labeled real CV per class, FC head only, "
                     f"{fs.shape[1]} splits x {fs.shape[0]} seeds): {fs.mean():.1%} ± {fs.std():.1%} "
                     f"on the remaining {runs[0]['few_shot_1pc'][0]['n_test']} curves.")

    # Accuracy by input-spec group
    groups = sorted({s["group"] for s in spec})
    lines += ["\n## Real accuracy by input-spec group (mean over seeds)\n",
              "| Group | n | " + " | ".join(METHOD_LABELS[m].strip() for m in methods) + " |",
              "|---|---|" + "---|" * len(methods)]
    for g in groups:
        idx = [i for i, s in enumerate(spec) if s["group"] == g]
        lines.append(f"| {g} | {len(idx)} | " +
                     " | ".join(f"{correct[m][:, idx].mean():.0%}" for m in methods) + " |")
    raw_idx = [i for i, s in enumerate(spec) if s["raw"]]
    dig_idx = [i for i, s in enumerate(spec) if not s["raw"]]
    for name, idx in [("Raw source data (Sheng 2024)", raw_idx), ("Digitized from figures", dig_idx)]:
        lines.append(f"| {name} | {len(idx)} | " +
                     " | ".join(f"{correct[m][:, idx].mean():.0%}" for m in methods) + " |")

    # Stress tests
    if all("stress" in r for r in runs):
        conds = list(runs[0]["stress"])
        lines += ["\n## Simulated test set under real-data input mismatches (source-only model)\n",
                  "| Condition | Accuracy (mean ± sd) |", "|---|---|"]
        tex_s = [r"\begin{tabular}{lc}", r"\toprule", r"Condition & Sim. test acc. \\", r"\midrule"]
        stress = {c: np.array([r["stress"][c] for r in runs]) for c in conds}
        for c in conds:
            lines.append(f"| {STRESS_LABELS.get(c, c)} | {stress[c].mean():.1%} ± {stress[c].std():.1%} |")
            tex_s.append(f"{STRESS_LABELS.get(c, c).replace('×', r'$\times$')} & "
                         f"{100 * stress[c].mean():.1f} $\\pm$ {100 * stress[c].std():.1f} \\\\")
        tex_s += [r"\bottomrule", r"\end{tabular}"]
        (RES / "table_stress.tex").write_text("\n".join(tex_s), encoding="utf-8")
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        order = sorted(conds, key=lambda c: -stress[c].mean())
        ax.barh([STRESS_LABELS.get(c, c) for c in order], [100 * stress[c].mean() for c in order],
                xerr=[100 * stress[c].std() for c in order], color="#4C72B0")
        ax.axvline(25, ls="--", c="gray", lw=1)
        ax.text(26, len(order) - 0.6, "chance", color="gray", fontsize=8)
        ax.set_xlabel("Simulated test accuracy (%)")
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(RES / f"fig_stress.{ext}", dpi=200)
        plt.close(fig)

    # DANN: final epoch vs best-on-real-labels (the original selection rule)
    for m in ("dann", "dann_bnfrozen"):
        if all(m in r.get("methods", {}) for r in runs):
            curves = np.array([r["methods"][m]["real_acc_per_epoch"] for r in runs])
            lines.append(f"\n{METHOD_LABELS[m].strip()}: final-epoch real acc {curves[:, -1].mean():.1%}, "
                         f"max-over-epochs (selected on real labels, as in the course version) "
                         f"{curves.max(1).mean():.1%}.")
            if m == "dann":
                fig, ax = plt.subplots(figsize=(4.5, 3))
                ep = np.arange(1, curves.shape[1] + 1)
                ax.plot(ep, 100 * curves.T, c="#4C72B0", alpha=0.3, lw=1)
                ax.plot(ep, 100 * curves.mean(0), c="#4C72B0", lw=2, label="mean over seeds")
                ax.axhline(25, ls="--", c="gray", lw=1, label="chance")
                ax.axhline(100 * majority, ls=":", c="k", lw=1, label="always EC")
                ax.set_xlabel("DANN epoch")
                ax.set_ylabel("Real accuracy (%)")
                ax.legend(fontsize=7)
                fig.tight_layout()
                for ext in ("pdf", "png"):
                    fig.savefig(RES / f"fig_dann_selection.{ext}", dpi=200)
                plt.close(fig)

    # Per-curve correctness heatmap, rows grouped by input spec
    order = sorted(range(n_curves), key=lambda i: (spec[i]["group"], spec[i]["label"], sources[i]))
    mat = np.array([[correct[m][:, i].mean() for m in methods] for i in order])
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(methods), 0.28 * n_curves + 1.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([METHOD_LABELS[m].strip().lstrip("+ ") for m in methods], rotation=45,
                       ha="right", fontsize=7)
    ax.set_yticks(range(n_curves))
    ax.set_yticklabels([f"{spec[i]['group'][0]} | {spec[i]['label']:5s} | {sources[i]}" for i in order],
                       fontsize=6, family="monospace")
    fig.colorbar(im, ax=ax, fraction=0.03, label="Fraction of seeds correct")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_per_curve.{ext}", dpi=200)
    plt.close(fig)

    lines += ["\n## Real curves\n", "| Source | Label | Distinct traces | Rates in 0.1-1 V/s | Raw | Group |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {s['source']} | {s['label']} | {s['n_traces']} | {s['in_range']} | {s['raw']} | {s['group']} |"
              for s in spec]

    (RES / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (RES / "table_main.tex").write_text("\n".join(tex), encoding="utf-8")

    real_tex = [r"\begin{tabular}{llcccc}", r"\toprule",
                r"Source & Label & Distinct traces & Rates in 0.1--1\,V/s & Raw & Group \\", r"\midrule"]
    for s in sorted(spec, key=lambda s: (s["group"], s["source"])):
        src = s["source"].replace("_", r"\_")
        real_tex.append(f"\\texttt{{{src}}} & {s['label']} & {s['n_traces']} & "
                        f"{'yes' if s['in_range'] else 'no'} & {'yes' if s['raw'] else 'no'} & "
                        f"{s['group'][0]} \\\\")
    real_tex += [r"\bottomrule", r"\end{tabular}"]
    (RES / "table_real.tex").write_text("\n".join(real_tex), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
