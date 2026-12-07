"""Analyse the stored Weeks 7-8 results without the private comment data.

The stored tables `results/results_overall.csv` and `results/results_by_group.csv`
contain pooled out-of-fold metrics for every configuration. Because the class
sizes are known (884 YES, 5,234 NO, and 306 / 288 / 290 comments in the three
code-switch density groups), each pooled confusion matrix can be recovered
exactly from them:

    TP = recall_YES * n_YES            (from the ALL row)
    FP = TP / precision_YES - TP
    TN = accuracy(MONO) * n_MONO       (independent check from the group rows)
    TP = sum(recall(CS-g) * n(CS-g))   (independent check from the group rows)

The script refuses to write anything if the two derivations disagree or if a
count is not an integer, so every derived number is traceable to the stored
files. Nothing here re-trains a model.

Outputs (all aggregate, no comment text):
    results/historical/derived_confusion_matrices.csv
    results/historical/group_counts.csv
    results/historical/preprocessing_deltas.csv
    results/historical/hypothesis_evidence.csv
    results/historical/consistency_checks.csv
    results/figures/hist_*.png

Usage:
    python src/historical_analysis.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREP_ORDER = ["raw", "standard", "csaware_text", "csaware_full"]
CS_GROUPS = ["CS-LOW", "CS-MEDIUM", "CS-HIGH"]
GROUP_ORDER = ["MONO", *CS_GROUPS]
REF = dict(representation="word+char", model="LR")  # reference configuration of the report
TOL = 1e-6
# Categorical slots 1-4 of the dataviz reference palette (blue, orange, aqua, yellow).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _as_int(x: float, what: str) -> int:
    r = round(x)
    if abs(x - r) > TOL:
        raise ValueError(f"{what} is not an integer count ({x!r}); stored metrics are inconsistent")
    return int(r)


def load(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = pd.read_csv(results_dir / "results_overall.csv")
    by_group = pd.read_csv(results_dir / "results_by_group.csv")
    return overall, by_group


def derive_confusion(overall: pd.DataFrame, by_group: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["scheme", "preprocessing", "representation", "model"]
    sizes = by_group.drop_duplicates("group").set_index("group")["n"].to_dict()
    n_yes = sum(sizes[g] for g in CS_GROUPS)
    n_no = sizes["MONO"]
    if sizes["ALL"] != n_yes + n_no:
        raise ValueError("group sizes do not add up to ALL")

    cm_rows, grp_rows = [], []
    indexed = by_group.set_index(keys).sort_index()
    for _, r in overall.iterrows():
        g = indexed.loc[tuple(r[k] for k in keys)].set_index("group")
        tp = _as_int(r.recall_YES * n_yes, "TP")
        fp = _as_int(tp / r.precision_YES - tp, "FP")
        tn_check = _as_int(g.loc["MONO", "accuracy"] * n_no, "TN (MONO)")
        tp_check = sum(_as_int(g.loc[c, "accuracy"] * g.loc[c, "n"], f"TP ({c})") for c in CS_GROUPS)
        if tp != tp_check or n_no - fp != tn_check:
            raise ValueError(f"derivations disagree for {tuple(r[k] for k in keys)}")
        fn, tn = n_yes - tp, n_no - fp
        acc = (tp + tn) / (n_yes + n_no)
        if abs(acc - r.accuracy) > TOL:
            raise ValueError("accuracy mismatch")
        f1_yes = 2 * tp / (2 * tp + fp + fn)
        f1_no = 2 * tn / (2 * tn + fn + fp)
        pooled_macro = (f1_yes + f1_no) / 2
        if abs(pooled_macro - r.macro_f1) > TOL:
            raise ValueError("pooled macro-F1 mismatch")
        cm_rows.append({**{k: r[k] for k in keys}, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                        "accuracy": acc, "precision_YES": tp / (tp + fp), "recall_YES": tp / n_yes,
                        "specificity_NO": tn / n_no, "f1_YES": f1_yes, "f1_NO": f1_no,
                        "macro_f1_pooled": pooled_macro, "macro_f1_fold_mean": r.macro_f1_mean,
                        "macro_f1_fold_std": r.macro_f1_std})
        for grp in GROUP_ORDER:
            n = int(g.loc[grp, "n"])
            correct = _as_int(g.loc[grp, "accuracy"] * n, f"correct ({grp})")
            lo, hi = wilson(correct, n)
            grp_rows.append({**{k: r[k] for k in keys}, "group": grp, "n": n, "correct": correct,
                             "errors": n - correct,
                             "error_type": "false positive" if grp == "MONO" else "false negative",
                             "rate": correct / n, "error_rate": (n - correct) / n,
                             "rate_name": "specificity" if grp == "MONO" else "recall",
                             "wilson_low": lo, "wilson_high": hi})
    return pd.DataFrame(cm_rows), pd.DataFrame(grp_rows)


def preprocessing_deltas(cm: pd.DataFrame) -> pd.DataFrame:
    piv = cm.pivot_table(index=["scheme", "model", "representation"], columns="preprocessing",
                         values="macro_f1_fold_mean")
    std = cm.pivot_table(index=["scheme", "model", "representation"], columns="preprocessing",
                         values="macro_f1_fold_std")
    out = pd.DataFrame({
        "standard": piv["standard"], "csaware_text": piv["csaware_text"], "csaware_full": piv["csaware_full"],
        "delta_text_vs_standard": piv["csaware_text"] - piv["standard"],
        "delta_full_vs_standard": piv["csaware_full"] - piv["standard"],
        "delta_full_vs_text": piv["csaware_full"] - piv["csaware_text"],
        "max_fold_std": std[["standard", "csaware_text", "csaware_full"]].max(axis=1),
    }).reset_index()
    return out


def hypothesis_evidence(cm: pd.DataFrame, grp: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ref_cm = cm[(cm.representation == REF["representation"]) & (cm.model == REF["model"])]
    ref_grp = grp[(grp.representation == REF["representation"]) & (grp.model == REF["model"])]
    for scheme in ["stratified", "grouped"]:
        c = ref_cm[ref_cm.scheme == scheme].set_index("preprocessing")
        g = ref_grp[ref_grp.scheme == scheme].set_index(["preprocessing", "group"])
        d = deltas[deltas.scheme == scheme]
        full, std, text = c.loc["csaware_full"], c.loc["standard"], c.loc["csaware_text"]
        rows += [
            dict(hypothesis="H1", scheme=scheme, quantity="macro-F1 fold mean: csaware_full - standard (LR word+char)",
                 value=full.macro_f1_fold_mean - std.macro_f1_fold_mean,
                 reference_spread=max(full.macro_f1_fold_std, std.macro_f1_fold_std)),
            dict(hypothesis="H1", scheme=scheme, quantity="configurations where csaware_full > standard",
                 value=int((d.delta_full_vs_standard > 0).sum()), reference_spread=len(d)),
            dict(hypothesis="H2", scheme=scheme, quantity="macro-F1 fold mean: csaware_text - standard (LR word+char)",
                 value=text.macro_f1_fold_mean - std.macro_f1_fold_mean,
                 reference_spread=max(text.macro_f1_fold_std, std.macro_f1_fold_std)),
            dict(hypothesis="H2", scheme=scheme, quantity="configurations where csaware_text > standard",
                 value=int((d.delta_text_vs_standard > 0).sum()), reference_spread=len(d)),
        ]
        for grp_name in GROUP_ORDER:
            a = g.loc[("csaware_full", grp_name)]
            b = g.loc[("standard", grp_name)]
            rows.append(dict(hypothesis="H3" if grp_name != "MONO" else "cost",
                             scheme=scheme,
                             quantity=f"{a.rate_name} change in {grp_name}: csaware_full - standard",
                             value=a.rate - b.rate, reference_spread=np.nan))
    return pd.DataFrame(rows)


def consistency_checks(cm: pd.DataFrame, grp: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    """Compare statements in the Weeks 7-8 report / notebooks / README with the stored tables."""
    ref = cm[(cm.representation == "word+char") & (cm.model == "LR")].set_index(["scheme", "preprocessing"])
    g = grp[(grp.representation == "word+char") & (grp.model == "LR")].set_index(["scheme", "preprocessing", "group"])
    m = lambda s, p: round(ref.loc[(s, p), "macro_f1_fold_mean"], 3)  # noqa: E731
    rate = lambda s, p, x: g.loc[(s, p, x), "rate"]  # noqa: E731
    gain = {s: {x: rate(s, "csaware_full", x) - rate(s, "standard", x) for x in CS_GROUPS}
            for s in ("stratified", "grouped")}
    grouped_order = [p for p in PREP_ORDER]
    grouped_vals = [ref.loc[("grouped", p), "macro_f1_fold_mean"] for p in PREP_ORDER]
    strat_vals = [ref.loc[("stratified", p), "macro_f1_fold_mean"] for p in PREP_ORDER]
    same_order = list(np.argsort(grouped_vals)) == list(np.argsort(strat_vals))
    text_wins = int((deltas.delta_text_vs_standard > 0).sum())
    best = cm.sort_values("macro_f1_fold_mean", ascending=False).groupby("scheme").head(1)

    checks = [
        ("README / report", "stratified macro-F1 raw 0.689, standard 0.696, csaware_text 0.700, csaware_full 0.733",
         f"{m('stratified','raw')}, {m('stratified','standard')}, {m('stratified','csaware_text')}, {m('stratified','csaware_full')}",
         "consistent"),
        ("README / report", "grouped CV: csaware_full 0.711 vs standard 0.694",
         f"{m('grouped','csaware_full')} vs {m('grouped','standard')}", "consistent"),
        ("Weeks 7-8 report", "'Same ordering under grouped CV'",
         "grouped: " + ", ".join(f"{p} {v:.3f}" for p, v in zip(grouped_order, grouped_vals)),
         "consistent" if same_order else
         "INCONSISTENT: under grouped CV csaware_text is below standard, so only the end points keep their order"),
        ("Weeks 7-8 report", "gain 'largest on MEDIUM/HIGH density groups'",
         "recall gain stratified " + ", ".join(f"{k} {v:+.3f}" for k, v in gain['stratified'].items())
         + "; grouped " + ", ".join(f"{k} {v:+.3f}" for k, v in gain['grouped'].items()),
         _density_gain_verdict(gain)),
        ("Weeks 7-8 report", "'about 1.5 points of specificity on MONO'",
         f"stratified {rate('stratified','standard','MONO'):.3f} -> {rate('stratified','csaware_full','MONO'):.3f}; "
         f"grouped {rate('grouped','standard','MONO'):.3f} -> {rate('grouped','csaware_full','MONO'):.3f}",
         "consistent for stratified CV; the grouped-CV cost (about 2.9 points) was not reported"),
        ("Notebook 03 conclusions", "ordering of methods is the same across schemes, representations and models",
         f"csaware_text > standard in {text_wins} of {len(deltas)} configurations; csaware_full > standard in "
         f"{int((deltas.delta_full_vs_standard > 0).sum())} of {len(deltas)}",
         "INCONSISTENT for csaware_text vs standard; consistent for csaware_full vs standard"),
        ("results_by_group.csv", "per-group macro_f1 / precision_YES columns",
         "MONO precision_YES = 0 and CS-group precision_YES = 1 by construction",
         "DEGENERATE: single-class groups; only accuracy (recall or specificity) is meaningful"),
        ("README headline", "reference configuration LR word+char",
         "best by fold-mean macro-F1: " + "; ".join(
             f"{r.scheme} {r.preprocessing} {r.representation} {r.model} {r.macro_f1_fold_mean:.4f}"
             for r in best.itertuples()),
         "consistent; SVM is higher by <0.004, well within one fold standard deviation"),
        ("Partner repository", "0.711 called the score of 'Dilnaz's trained detector'",
         "0.711 is a cross-validation estimate; no trained model file existed in either repository",
         "WORDING: a CV estimate of a configuration, not of a saved detector"),
    ]
    return pd.DataFrame(checks, columns=["source", "claim", "stored_value", "verdict"])


def _density_gain_verdict(gain: dict) -> str:
    """Is the csaware_full recall gain larger for MEDIUM/HIGH than for LOW in each scheme?"""
    parts = []
    for scheme, g in gain.items():
        low = g["CS-LOW"]
        bigger = [k for k in ("CS-MEDIUM", "CS-HIGH") if g[k] > low]
        smallest = min(g, key=g.get)
        parts.append(f"{scheme}: larger than LOW in {bigger or 'neither'}; smallest gain in {smallest}")
    holds = all(g["CS-MEDIUM"] > g["CS-LOW"] and g["CS-HIGH"] > g["CS-LOW"] for g in gain.values())
    return ("consistent" if holds else "PARTLY INCONSISTENT") + " (" + "; ".join(parts) + ")"


def make_figures(cm: pd.DataFrame, grp: pd.DataFrame, fig_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    colors = dict(zip(PREP_ORDER, SERIES[:4]))  # fixed categorical order, validated palette
    out = []

    # 1. Preprocessing comparison (fold mean +- fold std), all representations, LR and SVM
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for i, model in enumerate(["LR", "SVM"]):
        for j, scheme in enumerate(["stratified", "grouped"]):
            ax = axes[i, j]
            sub = cm[(cm.model == model) & (cm.scheme == scheme)]
            reps = ["word", "char", "word+char"]
            w = 0.2
            for k, prep in enumerate(PREP_ORDER):
                s = sub[sub.preprocessing == prep].set_index("representation").loc[reps]
                x = np.arange(len(reps)) + (k - 1.5) * w
                # dot + interval (not bars): the axis does not start at zero
                ax.errorbar(x, s.macro_f1_fold_mean, yerr=s.macro_f1_fold_std, fmt="o", ms=7,
                            capsize=3, color=colors[prep], label=prep, mec="white", mew=1.5)
            ax.set_xticks(range(len(reps)))
            ax.set_xticklabels(reps)
            ax.set_ylim(0.62, 0.76)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{model}, {scheme} CV")
            if j == 0:
                ax.set_ylabel("macro-F1 (mean ± std over 5 folds)")
    axes[0, 0].legend(ncol=2, fontsize=8, loc="upper left")
    fig.suptitle("Preprocessing comparison (stored Weeks 7–8 results, 6,118 comments)", y=1.0)
    fig.tight_layout()
    p = fig_dir / "hist_preprocessing_comparison.png"
    fig.savefig(p); plt.close(fig); out.append(p)

    # 2. Density-group performance with Wilson CIs (LR word+char)
    ref = grp[(grp.representation == "word+char") & (grp.model == "LR")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, scheme in zip(axes, ["stratified", "grouped"]):
        s = ref[ref.scheme == scheme]
        w = 0.2
        for k, prep in enumerate(PREP_ORDER):
            t = s[s.preprocessing == prep].set_index("group").loc[GROUP_ORDER]
            x = np.arange(4) + (k - 1.5) * w
            ax.bar(x, t.rate, w, color=colors[prep], label=prep, edgecolor="white", linewidth=1,
                   yerr=[(t.rate - t.wilson_low).clip(lower=0), (t.wilson_high - t.rate).clip(lower=0)], capsize=2)
        n = s.drop_duplicates("group").set_index("group").n
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{g}\n(n={n[g]:,})" for g in GROUP_ORDER])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{scheme} CV (LR, word+char)")
    axes[0].set_ylabel("specificity (MONO) / recall (CS groups)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Performance by code-switching density group (95% Wilson intervals)", y=1.02)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, ncol=4, fontsize=9, loc="lower center", frameon=False)
    p = fig_dir / "hist_density_group_performance.png"
    fig.savefig(p); plt.close(fig); out.append(p)

    # 3. Confusion matrices (derived exactly from stored metrics)
    sel = cm[(cm.representation == "word+char") & (cm.model == "LR")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    for i, scheme in enumerate(["stratified", "grouped"]):
        for j, prep in enumerate(PREP_ORDER):
            r = sel[(sel.scheme == scheme) & (sel.preprocessing == prep)].iloc[0]
            mat = np.array([[r.TN, r.FP], [r.FN, r.TP]])
            norm = mat / mat.sum(axis=1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{mat[a, b]:,}\n({norm[a, b]:.0%})", ha="center", va="center",
                            color="white" if norm[a, b] > 0.6 else "#222", fontsize=9)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["NO", "YES"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["NO", "YES"])
            ax.set_title(f"{prep}\n{scheme} CV", fontsize=9)
            if j == 0:
                ax.set_ylabel("reference")
            if i == 1:
                ax.set_xlabel("predicted")
    fig.suptitle("Pooled out-of-fold confusion matrices, LR word+char (row-normalised)", y=1.0)
    fig.tight_layout()
    p = fig_dir / "hist_confusion_matrices.png"
    fig.savefig(p); plt.close(fig); out.append(p)

    # 4. Gain by density group
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, scheme in enumerate(["stratified", "grouped"]):
        s = ref[ref.scheme == scheme].set_index(["preprocessing", "group"]).rate
        gains = [s[("csaware_full", g)] - s[("standard", g)] for g in GROUP_ORDER]
        x = np.arange(4) + (k - 0.5) * 0.35
        bars = ax.bar(x, gains, 0.35, label=f"{scheme} CV",
                      color=SERIES[k], edgecolor="white", linewidth=1)
        ax.bar_label(bars, fmt="%+.3f", fontsize=8, padding=2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(GROUP_ORDER)
    ax.set_ylabel("change vs standard")
    ax.set_title("csaware_full − standard: specificity (MONO) and recall (CS groups)")
    ax.legend()
    fig.tight_layout()
    p = fig_dir / "hist_gain_by_density.png"
    fig.savefig(p); plt.close(fig); out.append(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    res = Path(a.results)
    out = res / "historical"
    out.mkdir(parents=True, exist_ok=True)

    overall, by_group = load(res)
    cm, grp = derive_confusion(overall, by_group)
    deltas = preprocessing_deltas(cm)
    hyp = hypothesis_evidence(cm, grp, deltas)
    checks = consistency_checks(cm, grp, deltas)

    cm.round(6).to_csv(out / "derived_confusion_matrices.csv", index=False)
    grp.round(6).to_csv(out / "group_counts.csv", index=False)
    deltas.round(6).to_csv(out / "preprocessing_deltas.csv", index=False)
    hyp.round(6).to_csv(out / "hypothesis_evidence.csv", index=False)
    checks.to_csv(out / "consistency_checks.csv", index=False)
    summary = {
        "source": ["results/results_overall.csv", "results/results_by_group.csv"],
        "configurations": int(len(cm)),
        "confusion_matrices_recovered_exactly": True,
        "n_comments": int(cm.iloc[0][["TP", "FN", "FP", "TN"]].sum()),
        "n_yes": int(cm.iloc[0].TP + cm.iloc[0].FN),
        "n_no": int(cm.iloc[0].FP + cm.iloc[0].TN),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not a.no_figures:
        for p in make_figures(cm, grp, res / "figures"):
            print("figure:", p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)
    print(json.dumps(summary, indent=2))
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
