"""Final Weeks 13-15 pipeline: leak-checked evaluation, error catalog, figures and model.

Run from the project folder once the private annotated file is available:

    python src/final_pipeline.py --data data/private/df_with_density.csv

Optional:
    --folds data/private/folds.csv   use (and verify) the original fold file
    --full-grid                      also rerun the complete 48-configuration grid with the
                                     unchanged evaluation.py and compare it with the stored tables
    --bootstrap 2000 --permutations 10000

What it does
------------
1. Loads the annotated comments with `evaluation.load_dataset` (YES/NO only) and checks the
   counts against the documented corpus (6,118 = 884 YES + 5,234 NO).
2. Rebuilds the seed-42 folds with `evaluation.make_folds`; if `folds.csv` is supplied it must
   match exactly, otherwise the saved folds are used and the mismatch is reported.
3. Leakage audit for both schemes: video overlap, comment-ID overlap and exact duplicate texts
   shared between the training and test parts of each fold.
4. Out-of-fold predictions, LR + word+char TF-IDF, for raw / standard / csaware_text /
   csaware_full in both stratified and video-grouped CV. All learned preprocessing (the language
   tagger, vectorisers, scaler) is fitted inside each training fold.
5. Reproduction check against `results/results_overall.csv` (Weeks 7-8 protocol).
6. Paired statistics: bootstrap CIs and paired permutation tests (Holm-corrected) for the
   hypotheses, and per-density-group recall with Wilson intervals.
7. Error catalog of the final configuration (public version without text or comment IDs;
   private version with text for manual linguistic coding).
8. Figures, `results/final_metrics.json`, `results/hypothesis_results.csv`.
9. Trains the final detector on all 6,118 comments and saves `models/cs_detector.joblib`
   plus `models/model_card.json`.

Primary protocol: video-grouped CV (no video in both training and test). Stratified CV is
reported as the historical protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402  (the project's unchanged Weeks 7-8 code)
from cs_detector import CONFIG, CodeSwitchDetector, file_sha256, pseudonymous_id  # noqa: E402
from preprocessing import preprocess_standard  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ["grouped", "stratified"]          # grouped first: primary protocol
PRIMARY = "grouped"
PREPS = ["raw", "standard", "csaware_text", "csaware_full"]
GROUPS = ["MONO", "CS-LOW", "CS-MEDIUM", "CS-HIGH"]
LEN_BINS = [0, 3, 6, 12, 25, 10_000]
LEN_LABELS = ["1-3", "4-6", "7-12", "13-25", ">25"]
EXPECTED = {"n": 6118, "YES": 884, "NO": 5234, "CS-LOW": 306, "CS-MEDIUM": 288, "CS-HIGH": 290}
REQUIRED_COLUMNS = ["comment_id", "video_id", "comment_text_clean", "final_code_switch",
                    "final_language_label", "density_group"]
# Linguistic error categories (definitions in docs/error_analysis.md). Only rows that a person
# marked as verified in data/private/error_categories_manual.csv receive a category.
ERROR_CATEGORIES = [
    "LOANWORD_OR_SHARED_WORD", "DIACRITIC_FREE_KAZAKH", "LATIN_SCRIPT", "PROPER_NOUN",
    "VERY_SHORT", "SINGLE_INSERTION", "INTRA_WORD_MIXING", "OTHER_LANGUAGE",
    "ANNOTATION_ERROR", "OTHER",
]
CATALOG_COLUMNS = [
    "item_id", "scheme", "fold", "reference_label", "predicted_label", "error_type", "p_yes",
    "eval_group", "density_group", "annotated_num_switches", "cs_density", "comment_length_words",
    "length_bin", "annotation_confidence", "final_language_label", "auto_pattern",
    "linguistic_error_category", "category_verified",
]
HYPOTHESES = {
    "H1": "Code-switch-aware preprocessing with language-tag features (csaware_full) gives higher "
          "macro-F1 than standard preprocessing.",
    "H2": "Code-switch-aware text normalisation alone (csaware_text) gives higher macro-F1 than "
          "standard preprocessing.",
    "H3": "The recall gain of csaware_full over standard is larger for MEDIUM and HIGH density "
          "comments than for LOW density comments.",
    "C1": "Cost check: csaware_full lowers specificity on monolingual (MONO) comments.",
}


# =============================================================== data and folds
def load_and_validate(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise SystemExit(f"{path} is missing required columns: {missing}")
    df = ev.load_dataset(path)
    if df["comment_id"].duplicated().any():
        raise SystemExit("duplicate comment_id values in the modelling data")
    if "word_count" not in df.columns:
        df["word_count"] = df["comment_text_clean"].str.split().str.len()
    df["y_bin"] = (df["y"] == "YES").astype(int)
    for cand in ("code_switch_density", "final_code_switch_density", "density"):
        if cand in df.columns and pd.api.types.is_numeric_dtype(df[cand]):
            vals = df[cand].astype(float)
            if vals.max() > 1:          # stored as percent of words (0-100)
                vals = vals / 100
                cand += " / 100"
            df["cs_density"] = vals.fillna(0.0)   # missing only for comments without switches
            density_source = cand
            break
    else:
        if "final_num_switches" in df.columns:
            df["cs_density"] = df["final_num_switches"] / df["word_count"].replace(0, np.nan)
            density_source = "final_num_switches / word_count"
        else:
            df["cs_density"] = np.nan
            density_source = "unavailable"
    df["length_bin"] = pd.cut(df["word_count"], LEN_BINS, labels=LEN_LABELS)
    observed = {"n": len(df), "YES": int((df.y == "YES").sum()), "NO": int((df.y == "NO").sum()),
                **{g: int((df.eval_group == g).sum()) for g in GROUPS[1:]}}
    checks = {
        "file": str(path.name),
        "sha256": file_sha256(path),
        "rows_in_file": int(len(raw)),
        "label_counts_in_file": raw["final_code_switch"].value_counts(dropna=False).to_dict(),
        "modelling_counts": observed,
        "expected_counts": EXPECTED,
        "matches_documented_corpus": observed == EXPECTED,
        "videos": int(df["video_id"].nunique()),
        "density_source": density_source,
        "annotation_inconsistencies": {
            "YES_with_zero_switches": int(((df.y == "YES") & (df.get("final_num_switches", 1) == 0)).sum())
            if "final_num_switches" in df else None,
            "NO_with_MEDIUM_or_HIGH_density": int(((df.y == "NO") & df.density_group.isin(["MEDIUM", "HIGH"])).sum()),
        },
    }
    if not checks["matches_documented_corpus"]:
        print("WARNING: counts differ from the documented corpus:", observed, file=sys.stderr)
    return df, checks


def assign_folds(df: pd.DataFrame, folds_path: Path | None) -> dict:
    info = {}
    for s in ("stratified", "grouped"):
        df[f"fold_{s}"] = ev.make_folds(df, s)
    info["regenerated_with"] = "evaluation.make_folds (seed 42, 5 folds)"
    if folds_path and folds_path.exists():
        saved = pd.read_csv(folds_path).set_index("comment_id")
        common = df["comment_id"].isin(saved.index)
        info["saved_file"] = folds_path.name
        info["saved_covers_all_comments"] = bool(common.all())
        for s in ("stratified", "grouped"):
            col = f"fold_{s}"
            if col in saved.columns and common.all():
                old = saved.loc[df["comment_id"], col].to_numpy()
                same = bool((old == df[col].to_numpy()).all())
                info[f"{s}_identical_to_saved"] = same
                if not same:   # the original assignment takes precedence
                    df[col] = old
                    info[f"{s}_source"] = "saved folds.csv"
                else:
                    info[f"{s}_source"] = "regenerated (identical to saved)"
    else:
        info["saved_file"] = None
        info["note"] = "folds.csv not supplied; regenerated folds are used"
    return info


def leakage_audit(df: pd.DataFrame) -> pd.DataFrame:
    norm = df["comment_text_clean"].map(preprocess_standard)
    rows = []
    for s in ("stratified", "grouped"):
        f = df[f"fold_{s}"].to_numpy()
        for k in range(ev.N_SPLITS):
            tr, te = f != k, f == k
            tr_texts = set(norm[tr][norm[tr] != ""])
            rows.append({
                "scheme": s, "fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                "test_yes": int(df.y_bin[te].sum()),
                "shared_videos": len(set(df.video_id[tr]) & set(df.video_id[te])),
                "shared_comment_ids": len(set(df.comment_id[tr]) & set(df.comment_id[te])),
                "test_texts_also_in_train": int(norm[te].isin(tr_texts).sum()),
            })
    return pd.DataFrame(rows)


# =============================================================== modelling
def run_oof(df: pd.DataFrame, scheme: str, verbose=True) -> dict:
    """Out-of-fold predictions for the four preprocessing variants (LR, word+char)."""
    n = len(df)
    folds = df[f"fold_{scheme}"].to_numpy()
    preds = {p: np.empty(n, dtype=object) for p in PREPS}
    fold_f1 = {p: [] for p in PREPS}
    proba = np.full(n, np.nan)
    lang_seq = np.empty(n, dtype=object)   # tags from the fold's own tagger (descriptive use only)
    t0 = time.time()
    for k in range(ev.N_SPLITS):
        tr_idx, te_idx = np.where(folds != k)[0], np.where(folds == k)[0]
        train, test = df.iloc[tr_idx], df.iloc[te_idx]
        for p in PREPS[:3]:
            texts = ev.prepare_texts(p, train, test)
            Xtr, Xte = ev.build_matrices(p, "word+char", texts["train"], texts["test"])
            pr = ev.make_model("LR").fit(Xtr, train["y"]).predict(Xte)
            preds[p][te_idx] = pr
            fold_f1[p].append(f1_score(test["y"], pr, average="macro"))
        det = CodeSwitchDetector().fit(train["comment_text_clean"].tolist(), train["y"].to_numpy(),
                                       train["final_language_label"].tolist())
        te_texts = test["comment_text_clean"].tolist()
        preds["csaware_full"][te_idx] = det.predict(te_texts)
        proba[te_idx] = det.predict_proba_yes(te_texts)
        lang_seq[te_idx] = det.features(te_texts)["lang_seq"].to_numpy()
        fold_f1["csaware_full"].append(f1_score(test["y"], preds["csaware_full"][te_idx], average="macro"))
        if verbose:
            print(f"  [{scheme}] fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    return {"pred": preds, "fold_f1": fold_f1, "proba": proba, "lang_seq": lang_seq}


# =============================================================== metrics
def confusion(y: np.ndarray, p: np.ndarray) -> dict:
    tp = int(((y == 1) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    return dict(TP=tp, FN=fn, FP=fp, TN=tn)


def _macro_from_counts(tp, fn, fp, tn):
    f1y = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)
    f1n = np.divide(2 * tn, 2 * tn + fn + fp, out=np.zeros_like(tn, dtype=float), where=(2 * tn + fn + fp) > 0)
    return (f1y + f1n) / 2


def summary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    c = confusion(y, p)
    tp, fn, fp, tn = c["TP"], c["FN"], c["FP"], c["TN"]
    return {**c, "accuracy": (tp + tn) / len(y),
            "precision_YES": tp / (tp + fp) if tp + fp else 0.0,
            "recall_YES": tp / (tp + fn) if tp + fn else 0.0,
            "specificity_NO": tn / (tn + fp) if tn + fp else 0.0,
            "macro_f1_pooled": float(_macro_from_counts(np.array(tp), np.array(fn), np.array(fp), np.array(tn)))}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    q = k / n; d = 1 + z * z / n; c = (q + z * z / (2 * n)) / d
    h = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _counts_matrix(y, P):
    """Rows of P are prediction vectors (0/1); returns TP, FN, FP, TN arrays."""
    y = y.astype(bool)
    tp = P[:, y].sum(1); fn = y.sum() - tp
    fp = P[:, ~y].sum(1); tn = (~y).sum() - fp
    return tp, fn, fp, tn


def _score_rows(Y, Pm, metric):
    if metric == "macro_f1":
        return _macro_from_counts(*_counts_matrix_rows(Y, Pm))
    return (Pm == Y).mean(1)   # accuracy inside a single-class group = recall or specificity


def paired_bootstrap(y, a, b, B=2000, seed=42, mask=None, metric="macro_f1"):
    """Bootstrap over comments of metric(a) - metric(b); the same resample is used for both systems."""
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y)) if mask is None else np.where(mask)[0]
    obs = float(_score_rows(y[idx_all][None], a[idx_all][None], metric)[0]
                - _score_rows(y[idx_all][None], b[idx_all][None], metric)[0])
    diffs = []
    for start in range(0, B, 250):
        idx = rng.choice(idx_all, size=(min(250, B - start), len(idx_all)))
        diffs.append(_score_rows(y[idx], a[idx], metric) - _score_rows(y[idx], b[idx], metric))
    diffs = np.concatenate(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi), diffs


def paired_permutation(y, a, b, R=10000, seed=42):
    """Two-sided paired permutation test of macro-F1(a) - macro-F1(b) (swap predictions per comment)."""
    rng = np.random.default_rng(seed)
    obs = float(_macro_from_counts(*_counts_matrix(y, a[None]))[0] - _macro_from_counts(*_counts_matrix(y, b[None]))[0])
    diff_idx = np.where(a != b)[0]
    if len(diff_idx) == 0:
        return obs, 1.0
    hits = 0
    for start in range(0, R, 500):
        r = min(500, R - start)
        swap = rng.random((r, len(diff_idx))) < 0.5
        A = np.repeat(a[None], r, 0); Bm = np.repeat(b[None], r, 0)
        A[:, diff_idx] = np.where(swap, b[diff_idx], a[diff_idx])
        Bm[:, diff_idx] = np.where(swap, a[diff_idx], b[diff_idx])
        d = _macro_from_counts(*_counts_matrix(y, A)) - _macro_from_counts(*_counts_matrix(y, Bm))
        hits += int((np.abs(d) >= abs(obs) - 1e-12).sum())
    return obs, (hits + 1) / (R + 1)


def mcnemar_exact(y, a, b):
    from scipy.stats import binomtest
    a_ok, b_ok = a == y, b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# =============================================================== reporting helpers
def reproduction_check(results_dir: Path, metrics: dict) -> pd.DataFrame:
    path = results_dir / "results_overall.csv"
    if not path.exists():
        return pd.DataFrame()
    hist = pd.read_csv(path).query("representation == 'word+char' and model == 'LR'")
    rows = []
    for _, h in hist.iterrows():
        m = metrics[(h.scheme, h.preprocessing)]
        for new_key, old_key in [("macro_f1_fold_mean", "macro_f1_mean"), ("accuracy", "accuracy"),
                                 ("precision_YES", "precision_YES"), ("recall_YES", "recall_YES")]:
            rows.append({"scheme": h.scheme, "preprocessing": h.preprocessing, "metric": old_key,
                         "historical": h[old_key], "rerun": m[new_key],
                         "abs_diff": abs(h[old_key] - m[new_key])})
    out = pd.DataFrame(rows)
    out["reproduced_within_0.0005"] = out.abs_diff <= 5e-4
    return out


def auto_pattern(text: str, lang_seq: str, word_count) -> str:
    """Descriptive, automatic surface pattern (NOT a manually verified linguistic category)."""
    tags = lang_seq.split()
    if word_count is not None and word_count <= 3:
        return "very_short_le3_words"
    if "L" in tags:
        return "has_latin_script_token"
    if "K" not in tags:
        return "no_kazakh_tagged_token"
    if "R" not in tags:
        return "no_russian_tagged_token"
    return "both_languages_tagged"


def build_error_catalog(df, oof, scheme, manual_path: Path):
    p = oof[scheme]["pred"]["csaware_full"]
    proba = oof[scheme]["proba"]
    wrong = np.where(p != df["y"].to_numpy())[0]
    rows = []
    for i in wrong:
        r = df.iloc[i]
        rows.append({
            "item_id": pseudonymous_id(r.comment_id),
            "scheme": scheme,
            "fold": int(r[f"fold_{scheme}"]),
            "reference_label": r.y,
            "predicted_label": p[i],
            "error_type": "false_positive" if r.y == "NO" else "false_negative",
            "p_yes": round(float(proba[i]), 4),
            "eval_group": r.eval_group,
            "density_group": r.density_group if isinstance(r.density_group, str) else "",
            "annotated_num_switches": r.get("final_num_switches", np.nan),
            "cs_density": round(float(r.cs_density), 4) if pd.notna(r.cs_density) else np.nan,
            "comment_length_words": int(r.word_count),
            "length_bin": str(r.length_bin),
            "annotation_confidence": r.get("annotation_confidence", ""),
            "final_language_label": r.final_language_label,
            "auto_pattern": auto_pattern(r.comment_text_clean, oof[scheme]["lang_seq"][i], r.word_count),
            "linguistic_error_category": "",
            "category_verified": False,
        })
    cat = pd.DataFrame(rows, columns=CATALOG_COLUMNS)
    texts = df.iloc[wrong][["comment_id", "comment_text_clean"]].reset_index(drop=True)
    merged = 0
    if manual_path.exists() and len(cat):
        man = pd.read_csv(manual_path, dtype=str).fillna("")
        man = man[man["verified"].str.lower().isin(["yes", "true", "1"])]
        man = man[man["linguistic_error_category"].isin(ERROR_CATEGORIES)]
        lookup = man.set_index("item_id")["linguistic_error_category"].to_dict()
        hit = cat.item_id.isin(lookup)
        cat.loc[hit, "linguistic_error_category"] = cat.loc[hit, "item_id"].map(lookup)
        cat.loc[hit, "category_verified"] = True
        merged = int(hit.sum())
    private = pd.concat([cat, texts], axis=1)
    return cat, private, merged


def error_breakdown(df, oof, scheme) -> pd.DataFrame:
    """Error rates of the final configuration by descriptive attributes (aggregate counts only)."""
    pred = oof[scheme]["pred"]["csaware_full"]
    y = df["y"].to_numpy()
    d = pd.DataFrame({
        "ref": y, "wrong": pred != y,
        "eval_group": df["eval_group"].to_numpy(),
        "length_bin": df["length_bin"].astype(str).to_numpy(),
        "final_language_label": df["final_language_label"].to_numpy(),
        "annotation_confidence": df.get("annotation_confidence", pd.Series([""] * len(df))).astype(str).to_numpy(),
        "auto_pattern": [auto_pattern("", ls, wc) for ls, wc in zip(oof[scheme]["lang_seq"], df["word_count"])],
    })
    rows = []
    for dim in ("eval_group", "length_bin", "final_language_label", "annotation_confidence", "auto_pattern"):
        for (ref, level), g in d.groupby(["ref", dim]):
            rows.append(dict(scheme=scheme, dimension=dim, level=level, reference_label=ref,
                             error_type="false_positive" if ref == "NO" else "false_negative",
                             n_reference=len(g), n_errors=int(g.wrong.sum()), error_rate=g.wrong.mean()))
    return pd.DataFrame(rows)


# =============================================================== figures
def make_figures(metrics, group_rows, len_rows, boot_rows, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"savefig.dpi": 160, "savefig.bbox": "tight", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    colors = dict(zip(PREPS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
    paths = []

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, s in zip(axes, SCHEMES):
        m = metrics[(s, "csaware_full")]
        mat = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]]); norm = mat / mat.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{mat[a, b]:,}\n({norm[a, b]:.0%})", ha="center", va="center",
                        color="white" if norm[a, b] > 0.6 else "#222")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["NO", "YES"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["NO", "YES"])
        ax.set_xlabel("predicted"); ax.set_ylabel("reference"); ax.set_title(f"{s} CV")
    fig.suptitle("Final detector (csaware_full, LR word+char): out-of-fold confusion matrices")
    fig.tight_layout(); p = fig_dir / "final_confusion_matrices.png"; fig.savefig(p); plt.close(fig); paths.append(p)

    b = pd.DataFrame(boot_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, s in zip(axes, SCHEMES):
        t = b[b.scheme == s].set_index("preprocessing").loc[PREPS]
        x = np.arange(len(PREPS))
        for i, prep in enumerate(PREPS):
            ax.errorbar(i, t.loc[prep, "macro_f1_pooled"],
                        yerr=[[t.loc[prep, "macro_f1_pooled"] - t.loc[prep, "ci_low"]],
                              [t.loc[prep, "ci_high"] - t.loc[prep, "macro_f1_pooled"]]],
                        fmt="o", ms=8, capsize=4, color=colors[prep], mec="white", mew=1.5)
            ax.annotate(f"{t.loc[prep, 'macro_f1_pooled']:.3f}", (i, t.loc[prep, "ci_high"]),
                        textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(PREPS, rotation=15); ax.set_title(f"{s} CV")
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    axes[0].set_ylabel("pooled out-of-fold macro-F1 (95% bootstrap CI)")
    fig.suptitle("Preprocessing comparison, LR word+char")
    fig.tight_layout(); p = fig_dir / "final_preprocessing_comparison.png"; fig.savefig(p); plt.close(fig); paths.append(p)

    g = pd.DataFrame(group_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, s in zip(axes, SCHEMES):
        for k, prep in enumerate(PREPS):
            t = g[(g.scheme == s) & (g.preprocessing == prep)].set_index("group").loc[GROUPS]
            x = np.arange(4) + (k - 1.5) * 0.2
            ax.bar(x, t.rate, 0.2, color=colors[prep], label=prep, edgecolor="white", linewidth=1,
                   yerr=[(t.rate - t.wilson_low).clip(lower=0), (t.wilson_high - t.rate).clip(lower=0)], capsize=2)
        n = g[(g.scheme == s)].drop_duplicates("group").set_index("group").n
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{x}\n(n={n[x]:,})" for x in GROUPS]); ax.set_ylim(0, 1.05)
        ax.set_title(f"{s} CV")
    axes[0].set_ylabel("specificity (MONO) / recall (CS groups)")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.legend(h, l, ncol=4, loc="lower center", frameon=False)
    p = fig_dir / "final_density_group_performance.png"; fig.savefig(p); plt.close(fig); paths.append(p)

    L = pd.DataFrame(len_rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, et in enumerate(["false_negative_rate", "false_positive_rate"]):
        t = L[(L.scheme == PRIMARY)].set_index("length_bin").loc[LEN_LABELS]
        x = np.arange(len(LEN_LABELS)) + (k - 0.5) * 0.35
        bars = ax.bar(x, t[et], 0.35, color=["#257de0", "#f47230"][k], edgecolor="white",
                      label=et.replace("_", " "))
        ax.bar_label(bars, labels=[f"n={int(v)}" for v in t["n_yes" if k == 0 else "n_no"]], fontsize=7, padding=2)
    ax.set_xticks(range(len(LEN_LABELS))); ax.set_xticklabels(LEN_LABELS); ax.set_xlabel("comment length (words)")
    ax.set_ylabel("error rate"); ax.legend(); ax.set_title(f"Final detector errors by comment length ({PRIMARY} CV)")
    fig.tight_layout(); p = fig_dir / "final_error_rate_by_length.png"; fig.savefig(p); plt.close(fig); paths.append(p)
    return paths


# =============================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/private/df_with_density.csv"))
    ap.add_argument("--folds", default=str(ROOT / "data/private/folds.csv"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--private-out", default=str(ROOT / "data/private"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--full-grid", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)

    data = Path(a.data)
    if not data.exists():
        raise SystemExit(
            f"Missing private input: {data}\n"
            "The annotated comment file (df_with_density.csv) is not part of the public repository.\n"
            "Place it in data/private/ (ignored by Git) or pass --data PATH. See docs/dataset_card.md.")
    res, models, priv = Path(a.results), Path(a.models), Path(a.private_out)
    for d in (res, res / "figures", models, priv):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Loading data"); df, data_checks = load_and_validate(data)
    print("2. Folds"); fold_info = assign_folds(df, Path(a.folds) if a.folds else None)
    print("3. Leakage audit"); audit = leakage_audit(df)
    audit.to_csv(res / "leakage_audit.csv", index=False)
    if audit.query("scheme == 'grouped'").shared_videos.sum() or audit.shared_comment_ids.sum():
        raise SystemExit("Leakage audit failed: grouped folds share videos or comment IDs")

    print("4. Out-of-fold predictions")
    oof = {s: run_oof(df, s) for s in SCHEMES}
    y = df["y_bin"].to_numpy()
    P = {(s, p): (oof[s]["pred"][p] == "YES").astype(int) for s in SCHEMES for p in PREPS}

    metrics, boot_rows, group_rows, len_rows, dedup_rows = {}, [], [], [], []
    for s in SCHEMES:
        norm = df["comment_text_clean"].map(preprocess_standard)
        folds = df[f"fold_{s}"].to_numpy()
        dup = np.zeros(len(df), bool)
        for k in range(ev.N_SPLITS):
            tr_texts = set(norm[folds != k]) - {""}      # same definition as leakage_audit
            dup |= (folds == k) & norm.isin(tr_texts).to_numpy()
        for p in PREPS:
            pr = P[(s, p)]
            m = summary_metrics(y, pr)
            m.update(macro_f1_fold_mean=float(np.mean(oof[s]["fold_f1"][p])),
                     macro_f1_fold_std=float(np.std(oof[s]["fold_f1"][p])),
                     fold_macro_f1=[round(v, 4) for v in oof[s]["fold_f1"][p]])
            metrics[(s, p)] = m
            vals = []
            rng = np.random.default_rng(42)
            for start in range(0, a.bootstrap, 250):   # percentile CI of the pooled score itself
                idx = rng.choice(len(y), size=(min(250, a.bootstrap - start), len(y)))
                vals.append(_score_rows(y[idx], pr[idx], "macro_f1"))
            lo, hi = np.percentile(np.concatenate(vals), [2.5, 97.5])
            boot_rows.append(dict(scheme=s, preprocessing=p, macro_f1_pooled=m["macro_f1_pooled"],
                                  ci_low=float(lo), ci_high=float(hi)))
            for gname in GROUPS:
                mask = (df.eval_group == gname).to_numpy()
                ok = int((pr[mask] == y[mask]).sum()); lo_, hi_ = wilson(ok, mask.sum())
                group_rows.append(dict(scheme=s, preprocessing=p, group=gname, n=int(mask.sum()), correct=ok,
                                       rate=ok / mask.sum(), rate_name="specificity" if gname == "MONO" else "recall",
                                       wilson_low=lo_, wilson_high=hi_))
            if p == "csaware_full":
                for lb in LEN_LABELS:
                    mk = (df.length_bin == lb).to_numpy()
                    yy, pp = y[mk], pr[mk]
                    len_rows.append(dict(scheme=s, length_bin=lb, n=int(mk.sum()), n_yes=int(yy.sum()),
                                         n_no=int((1 - yy).sum()),
                                         false_negative_rate=float(((yy == 1) & (pp == 0)).sum() / max(yy.sum(), 1)),
                                         false_positive_rate=float(((yy == 0) & (pp == 1)).sum() / max((1 - yy).sum(), 1))))
            keep = ~dup
            dedup_rows.append(dict(scheme=s, preprocessing=p, n_excluded_duplicates=int(dup.sum()),
                                   macro_f1_all=m["macro_f1_pooled"],
                                   macro_f1_without_duplicates=summary_metrics(y[keep], pr[keep])["macro_f1_pooled"]))

    print("5. Reproduction check")
    repro = reproduction_check(res, metrics)
    if len(repro):
        (res / "reproduction").mkdir(exist_ok=True)
        repro.to_csv(res / "reproduction" / "reproduction_check.csv", index=False)
    if a.full_grid:
        grid_dir = priv / "reproduction_grid"     # evaluation.run writes text-bearing files: keep private
        ev.run(str(data), str(grid_dir))
        new = pd.read_csv(grid_dir / "results_overall.csv")
        old = pd.read_csv(res / "results_overall.csv")
        k = ["scheme", "preprocessing", "representation", "model"]
        cmp_ = old.merge(new, on=k, suffixes=("_historical", "_rerun"))
        cmp_["abs_diff_macro_f1_mean"] = (cmp_.macro_f1_mean_historical - cmp_.macro_f1_mean_rerun).abs()
        cmp_.to_csv(res / "reproduction" / "full_grid_comparison.csv", index=False)
        for fname in ("results_overall.csv", "results_by_group.csv", "lid_validation_by_group.csv"):
            pd.read_csv(grid_dir / fname).to_csv(res / "reproduction" / f"rerun_{fname}", index=False)
        import re
        txt = (grid_dir / "lid_validation.txt").read_text()
        vals = [float(v) for v in re.findall(r"=\s*(-?[\d.]+)", txt)[:2]]
        (res / "reproduction" / "tagger_validation.json").write_text(json.dumps({
            "spearman_predicted_KR_switches_vs_annotated_switches": vals[0],
            "spearman_predicted_switch_rate_vs_annotated_density": vals[1],
            "note": "out-of-fold tagger output (stratified folds), from evaluation.run"}, indent=2) + "\n")

    print("6. Statistics")
    hyp_rows, pvals = [], {}
    for s in SCHEMES:
        for hid, a_, b_ in [("H1", "csaware_full", "standard"), ("H2", "csaware_text", "standard")]:
            obs, lo, hi, _ = paired_bootstrap(y, P[(s, a_)], P[(s, b_)], B=a.bootstrap)
            _, p_perm = paired_permutation(y, P[(s, a_)], P[(s, b_)], R=a.permutations)
            n01, n10, p_mc = mcnemar_exact(y, P[(s, a_)], P[(s, b_)])
            fold_d = np.array(oof[s]["fold_f1"][a_]) - np.array(oof[s]["fold_f1"][b_])
            hyp_rows.append(dict(hypothesis=hid, scheme=s, comparison=f"{a_} - {b_}", quantity="macro-F1 (pooled)",
                                 estimate=obs, ci_low=lo, ci_high=hi, p_permutation=p_perm,
                                 mcnemar_a_only_correct=n01, mcnemar_b_only_correct=n10, p_mcnemar=p_mc,
                                 folds_won=f"{int((fold_d > 0).sum())}/{len(fold_d)}"))
            if s == PRIMARY:
                pvals[hid] = p_perm
        full, std = P[(s, "csaware_full")], P[(s, "standard")]
        gains = {}
        for gi, gname in enumerate(GROUPS):
            mask = (df.eval_group == gname).to_numpy()
            obs, lo, hi, d = paired_bootstrap(y, full, std, B=a.bootstrap, seed=42 + gi, mask=mask, metric="rate")
            gains[gname] = d
            hyp_rows.append(dict(hypothesis="C1" if gname == "MONO" else "H3", scheme=s,
                                 comparison="csaware_full - standard",
                                 quantity=f"{'specificity' if gname == 'MONO' else 'recall'} in {gname}",
                                 estimate=obs, ci_low=lo, ci_high=hi))
        for hi_grp in ("CS-MEDIUM", "CS-HIGH"):
            mlow = (df.eval_group == "CS-LOW").to_numpy(); mhi = (df.eval_group == hi_grp).to_numpy()
            obs = ((full[mhi] == 1).mean() - (std[mhi] == 1).mean()) - ((full[mlow] == 1).mean() - (std[mlow] == 1).mean())
            d = gains[hi_grp] - gains["CS-LOW"]      # independent resamples of disjoint groups
            lo, hi = np.percentile(d, [2.5, 97.5])
            hyp_rows.append(dict(hypothesis="H3", scheme=s, comparison=f"gain({hi_grp}) - gain(CS-LOW)",
                                 quantity="difference in recall gain", estimate=float(obs),
                                 ci_low=float(lo), ci_high=float(hi)))
    adj = holm(pvals)
    hyp = pd.DataFrame(hyp_rows)
    hyp["p_holm_primary"] = [adj.get(h) if (s == PRIMARY and h in adj and q == "macro-F1 (pooled)") else np.nan
                             for h, s, q in zip(hyp.hypothesis, hyp.scheme, hyp.quantity)]
    verdicts = decide(hyp)
    hyp.to_csv(res / "hypothesis_results.csv", index=False)

    print("7. Error catalog")
    catalog, private_catalog, merged = build_error_catalog(df, oof, PRIMARY, priv / "error_categories_manual.csv")
    catalog.to_csv(res / "error_catalog.csv", index=False)
    pd.concat([error_breakdown(df, oof, s) for s in SCHEMES]).to_csv(res / "error_breakdown.csv", index=False)
    private_catalog.to_csv(priv / "error_catalog_with_text.csv", index=False, encoding="utf-8-sig")
    manual = priv / "error_categories_manual.csv"
    if not manual.exists():
        tmpl = private_catalog[["item_id", "error_type", "eval_group", "comment_text_clean"]].copy()
        tmpl["linguistic_error_category"] = ""; tmpl["verified"] = ""; tmpl["coder"] = ""; tmpl["notes"] = ""
        tmpl.to_csv(manual, index=False, encoding="utf-8-sig")
    oof_out = pd.DataFrame({"item_id": df.comment_id.map(pseudonymous_id), "reference_label": df.y,
                            "eval_group": df.eval_group, "comment_length_words": df.word_count,
                            "cs_density": df.cs_density.round(4)})
    for s in SCHEMES:
        oof_out[f"fold_{s}"] = df[f"fold_{s}"]
        for p in PREPS:
            oof_out[f"pred_{s}_{p}"] = oof[s]["pred"][p]
        oof_out[f"p_yes_{s}_csaware_full"] = np.round(oof[s]["proba"], 4)
    oof_out.to_csv(res / "oof_predictions.csv", index=False)

    print("8. Figures")
    if not a.no_figures:
        make_figures(metrics, group_rows, len_rows, boot_rows, res / "figures")
    pd.DataFrame(group_rows).to_csv(res / "final_group_metrics.csv", index=False)
    pd.DataFrame(len_rows).to_csv(res / "final_length_metrics.csv", index=False)
    pd.DataFrame(dedup_rows).to_csv(res / "duplicate_sensitivity.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(res / "final_preprocessing_scores.csv", index=False)

    print("9. Final model")
    model = CodeSwitchDetector().fit(df.comment_text_clean.tolist(), df.y.to_numpy(),
                                     df.final_language_label.tolist())
    model.metadata = {
        "task": "binary Kazakh-Russian code-switch detection (YES/NO) for YouTube comments",
        "config": {k: CONFIG[k] for k in ("preprocessing", "representation", "model")},
        "training_data_sha256": data_checks["sha256"],
        "n_train": int(len(df)), "n_yes": int(y.sum()), "n_no": int((1 - y).sum()),
        "n_videos": data_checks["videos"],
        "cv_estimates": {s: {k: metrics[(s, "csaware_full")][k] for k in
                             ("macro_f1_fold_mean", "macro_f1_fold_std", "macro_f1_pooled", "accuracy",
                              "precision_YES", "recall_YES", "specificity_NO")} for s in SCHEMES},
        "primary_protocol": PRIMARY,
        "label_source": "final_code_switch column of the project annotation file; the project README states "
                        "that the heuristic pre-annotation is not a fully human-verified gold standard",
    }
    mpath = model.save(models / "cs_detector.joblib")
    card = {**model.metadata, "file": mpath.name, "file_sha256": file_sha256(mpath),
            "threshold": 0.5, "labels": ["NO", "YES"]}
    (models / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    final = {
        "data_checks": data_checks, "folds": fold_info,
        "leakage_audit": {"grouped_shared_videos": int(audit.query("scheme=='grouped'").shared_videos.sum()),
                          "shared_comment_ids": int(audit.shared_comment_ids.sum()),
                          "test_texts_also_in_train": audit.groupby("scheme").test_texts_also_in_train.sum().to_dict()},
        "primary_protocol": PRIMARY,
        "metrics": {f"{s}|{p}": metrics[(s, p)] for s in SCHEMES for p in PREPS},
        "reproduction": None if repro.empty else {
            "rows": int(len(repro)), "within_0.0005": int(repro["reproduced_within_0.0005"].sum()),
            "max_abs_diff": float(repro.abs_diff.max())},
        "hypotheses": verdicts,
        "error_catalog": {"rows": int(len(catalog)),
                          "false_positives": int((catalog.error_type == "false_positive").sum()),
                          "false_negatives": int((catalog.error_type == "false_negative").sum()),
                          "manually_verified_categories": merged},
        "model": {"file": mpath.name, "sha256": card["file_sha256"]},
    }
    (res / "final_metrics.json").write_text(json.dumps(final, indent=2, ensure_ascii=False, default=_json) + "\n",
                                            encoding="utf-8")
    print(json.dumps({"hypotheses": verdicts, "reproduction": final["reproduction"],
                      "error_catalog": final["error_catalog"]}, indent=2, default=_json))


def _counts_matrix_rows(Y, P):
    tp = ((Y == 1) & (P == 1)).sum(1); fn = ((Y == 1) & (P == 0)).sum(1)
    fp = ((Y == 0) & (P == 1)).sum(1); tn = ((Y == 0) & (P == 0)).sum(1)
    return tp, fn, fp, tn


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def decide(hyp: pd.DataFrame) -> dict:
    """Pre-specified decision rules (docs/hypothesis_evaluation.md)."""
    out = {}
    def row(h, s, q):
        r = hyp[(hyp.hypothesis == h) & (hyp.scheme == s) & (hyp.quantity == q)]
        return r.iloc[0] if len(r) else None
    for h in ("H1", "H2"):
        prim = row(h, PRIMARY, "macro-F1 (pooled)"); sec = row(h, "stratified", "macro-F1 (pooled)")
        prim_ok = prim.estimate > 0 and prim.ci_low > 0 and prim.p_holm_primary < 0.05
        sec_ok = sec.estimate > 0 and sec.ci_low > 0
        out[h] = {"statement": HYPOTHESES[h],
                  "verdict": "supported" if prim_ok and sec_ok else
                             "supported only under stratified CV" if sec_ok else
                             "supported only under grouped CV" if prim_ok else "not supported",
                  "grouped_estimate": round(float(prim.estimate), 4),
                  "grouped_ci": [round(float(prim.ci_low), 4), round(float(prim.ci_high), 4)],
                  "grouped_p_holm": round(float(prim.p_holm_primary), 4),
                  "stratified_estimate": round(float(sec.estimate), 4),
                  "stratified_ci": [round(float(sec.ci_low), 4), round(float(sec.ci_high), 4)]}
    h3 = hyp[(hyp.hypothesis == "H3") & (hyp.quantity == "difference in recall gain")]
    prim = h3[h3.scheme == PRIMARY]
    n_pos = int((prim.ci_low > 0).sum())
    out["H3"] = {"statement": HYPOTHESES["H3"],
                 "verdict": "supported" if n_pos == 2 else "partly supported" if n_pos == 1 else "not supported",
                 "grouped": {r.comparison: [round(r.estimate, 4), round(r.ci_low, 4), round(r.ci_high, 4)]
                             for r in prim.itertuples()}}
    c1 = hyp[(hyp.hypothesis == "C1") & (hyp.scheme == PRIMARY)].iloc[0]
    out["C1"] = {"statement": HYPOTHESES["C1"],
                 "verdict": "cost confirmed" if c1.ci_high < 0 else "no clear cost",
                 "grouped": [round(c1.estimate, 4), round(c1.ci_low, 4), round(c1.ci_high, 4)]}
    return out


if __name__ == "__main__":
    main()
