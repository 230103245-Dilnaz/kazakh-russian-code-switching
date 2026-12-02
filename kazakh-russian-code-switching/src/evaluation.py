"""

What it does
------------
1. Builds the modelling dataset (UNCLEAR / OTHER removed) and evaluation groups
      MONO      comments without code-switching          (final_code_switch == NO)
      CS-LOW    code-switched, low density               (final_code_switch == YES)
      CS-MEDIUM code-switched, medium density
      CS-HIGH   code-switched, high density
2. Creates 5 folds in two schemes (saved to folds.csv)
      stratified : StratifiedKFold on  class x density-group
      grouped    : StratifiedGroupKFold, whole videos stay in one fold
                   (stricter: no comments of the same video in train and test)
3. Runs experiments:  preprocessing x representation x model
      preprocessing : raw | standard | csaware_text | csaware_full
      representation: word | char | word+char   (TF-IDF)
      model         : LogisticRegression | LinearSVC
   The code-switch-aware preprocessor is RE-FIT inside every training fold.
4. Reports macro-F1 (mean +- std over folds) and accuracy per evaluation group
   on the pooled out-of-fold predictions.
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from preprocessing import CodeSwitchAwarePreprocessor, preprocess_standard

warnings.filterwarnings("ignore")
SEED = 42
N_SPLITS = 5
PREPROCESSINGS = ["raw", "standard", "csaware_text", "csaware_full"]
REPRESENTATIONS = ["word", "char", "word+char"]
MODELS = ["LR", "SVM"]
GROUP_ORDER = ["ALL", "MONO", "CS-LOW", "CS-MEDIUM", "CS-HIGH"]


# --------------------------------------------------------------------------
# 1. Dataset
# --------------------------------------------------------------------------
def load_dataset(path, target="final_code_switch"):
    df = pd.read_csv(path)
    df["comment_text_clean"] = df["comment_text_clean"].fillna("").astype(str)
    if target == "final_code_switch":
        df = df[df["final_code_switch"].isin(["YES", "NO"])]
    elif target == "final_language_label":
        df = df[df["final_language_label"].isin(["KAZ", "RUS", "MIXED"])]
    else:
        raise ValueError(target)
    df = df[df["comment_text_clean"].str.strip() != ""].copy()
    df["y"] = df[target]
    # NaN density only occurs for comments without any switch -> MONO
    df["eval_group"] = np.where(
        df["final_code_switch"] == "YES",
        "CS-" + df["density_group"].fillna("LOW").astype(str),
        "MONO",
    )
    return df.reset_index(drop=True)


def make_strata(df, n_splits=N_SPLITS):
    key = df["y"].astype(str) + "|" + df["eval_group"]
    counts = key.map(key.value_counts())
    return np.where(counts < n_splits, df["y"].astype(str), key)   # merge tiny strata


def make_folds(df, scheme, n_splits=N_SPLITS, seed=SEED):
    strata = make_strata(df, n_splits)
    if scheme == "stratified":
        it = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(df, strata)
    elif scheme == "grouped":
        it = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(
            df, strata, groups=df["video_id"])
    else:
        raise ValueError(scheme)
    fold = np.full(len(df), -1)
    for i, (_, te) in enumerate(it):
        fold[te] = i
    return fold


# --------------------------------------------------------------------------
# 2. Preprocessing + features (fit on train only)
# --------------------------------------------------------------------------
def prepare_texts(preproc, train, test):
    """Return dict(train=..., test=...) with text / lang_seq / numeric features."""
    if preproc == "raw":
        return {"train": {"text": train["comment_text_clean"].tolist()},
                "test": {"text": test["comment_text_clean"].tolist()}}
    if preproc == "standard":
        return {"train": {"text": [preprocess_standard(t) for t in train["comment_text_clean"]]},
                "test": {"text": [preprocess_standard(t) for t in test["comment_text_clean"]]}}
    # code-switch-aware: tagger learned from the TRAIN fold only
    p = CodeSwitchAwarePreprocessor().fit(train["comment_text_clean"], train["final_language_label"])
    out = {}
    for name, part in (("train", train), ("test", test)):
        t = p.transform(part["comment_text_clean"])
        out[name] = {"text": t["text_csaware"].tolist(), "lang_seq": t["lang_seq"].tolist(),
                     "num": t[CodeSwitchAwarePreprocessor.FEATURE_COLUMNS], "frame": t}
    return out


def build_matrices(preproc, rep, tr, te):
    mats_tr, mats_te = [], []
    kw = dict(lowercase=False, min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    if rep in ("word", "word+char"):
        v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), **{k: x for k, x in kw.items()})
        mats_tr.append(v.fit_transform(tr["text"])); mats_te.append(v.transform(te["text"]))
    if rep in ("char", "word+char"):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=300_000,
                            lowercase=False, min_df=2, sublinear_tf=True)
        mats_tr.append(v.fit_transform(tr["text"])); mats_te.append(v.transform(te["text"]))
    if preproc == "csaware_full":      # + language-tag sequence n-grams + numeric CS features
        v = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3),
                            lowercase=False, min_df=2, sublinear_tf=True)
        mats_tr.append(v.fit_transform(tr["lang_seq"])); mats_te.append(v.transform(te["lang_seq"]))
        sc = StandardScaler().fit(np.log1p(tr["num"].clip(lower=0)))
        mats_tr.append(sparse.csr_matrix(sc.transform(np.log1p(tr["num"].clip(lower=0)))))
        mats_te.append(sparse.csr_matrix(sc.transform(np.log1p(te["num"].clip(lower=0)))))
    return sparse.hstack(mats_tr).tocsr(), sparse.hstack(mats_te).tocsr()


def make_model(name):
    if name == "LR":
        return LogisticRegression(C=10, class_weight="balanced", max_iter=2000)
    return LinearSVC(C=0.5, class_weight="balanced")


# --------------------------------------------------------------------------
# 3. Metrics
# --------------------------------------------------------------------------
def group_metrics(df, pred, positive="YES"):
    rows = []
    for g in GROUP_ORDER:
        m = np.ones(len(df), bool) if g == "ALL" else (df["eval_group"] == g).values
        if m.sum() == 0:
            continue
        y, p = df["y"].values[m], pred[m]
        row = {"group": g, "n": int(m.sum()), "accuracy": accuracy_score(y, p),
               "macro_f1": f1_score(y, p, average="macro")}
        if positive in set(df["y"]):
            pr, rc, f1, _ = precision_recall_fscore_support(
                y, p, labels=[positive], zero_division=0)
            row.update({f"precision_{positive}": pr[0], f"recall_{positive}": rc[0],
                        f"f1_{positive}": f1[0]})
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# 4. Main experiment loop
# --------------------------------------------------------------------------
def run(data_path, out_dir, target="final_code_switch", schemes=("stratified", "grouped")):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_path, target)
    positive = "YES" if target == "final_code_switch" else "MIXED"
    print(f"Modelling dataset: {len(df)} comments | target = {target}")
    print(df["y"].value_counts().to_dict(), df["eval_group"].value_counts().to_dict())

    for s in schemes:
        df[f"fold_{s}"] = make_folds(df, s)
    df[["comment_id", "video_id", "y", "eval_group", "density_group"]
       + [f"fold_{s}" for s in schemes]].to_csv(out / "folds.csv", index=False)

    overall, by_group = [], []
    oof = df[["comment_id", "y", "eval_group", "video_id"]].copy()
    lid_frames = {}                                   # out-of-fold CS-aware features

    for scheme in schemes:
        folds = df[f"fold_{scheme}"].values
        preds = {}                                    # (preproc, rep, model) -> predictions
        fold_f1 = {}
        t0 = time.time()
        for f in range(N_SPLITS):
            tr_idx, te_idx = np.where(folds != f)[0], np.where(folds == f)[0]
            train, test = df.iloc[tr_idx], df.iloc[te_idx]
            for preproc in PREPROCESSINGS:
                texts = prepare_texts(preproc, train, test)
                if preproc == "csaware_full" and scheme == "stratified":
                    lid_frames.setdefault("parts", []).append(texts["test"]["frame"].set_index(test.index))
                for rep in REPRESENTATIONS:
                    Xtr, Xte = build_matrices(preproc, rep, texts["train"], texts["test"])
                    for mname in MODELS:
                        clf = make_model(mname).fit(Xtr, train["y"])
                        p = clf.predict(Xte)
                        key = (preproc, rep, mname)
                        preds.setdefault(key, np.empty(len(df), dtype=object))[te_idx] = p
                        fold_f1.setdefault(key, []).append(
                            f1_score(test["y"], p, average="macro"))
            print(f"[{scheme}] fold {f} done ({time.time() - t0:.0f}s)")

        for key, p in preds.items():
            preproc, rep, mname = key
            base = {"scheme": scheme, "preprocessing": preproc,
                    "representation": rep, "model": mname}
            gm = group_metrics(df, p, positive)
            allm = next(r for r in gm if r["group"] == "ALL")
            overall.append({**base, "macro_f1_mean": np.mean(fold_f1[key]),
                            "macro_f1_std": np.std(fold_f1[key]),
                            **{k: v for k, v in allm.items() if k not in ("group", "n")}})
            by_group += [{**base, **r} for r in gm]
            if scheme == "stratified":
                oof["|".join(key)] = p

    pd.DataFrame(overall).to_csv(out / "results_overall.csv", index=False)
    pd.DataFrame(by_group).to_csv(out / "results_by_group.csv", index=False)
    oof.to_csv(out / "oof_predictions_stratified.csv", index=False)

    # ---- final dataset (CS-aware columns are out-of-fold -> no label leakage) ----
    feats = pd.concat(lid_frames["parts"]).sort_index()
    final = df.drop(columns=[c for c in df.columns if c.startswith("fold_")]).copy()
    final["text_standard"] = [preprocess_standard(t) for t in final["comment_text_clean"]]
    final = pd.concat([final, feats.add_prefix("cs_").rename(columns={
        "cs_text_csaware": "text_csaware", "cs_lang_seq": "lang_seq"})], axis=1)
    final = final.join(df[[f"fold_{s}" for s in schemes]])
    final.to_csv(out / "final_dataset.csv", index=False, encoding="utf-8-sig")

    # ---- validation of the predicted switch counts against manual annotation ----
    cs = final[final["final_code_switch"].isin(["YES", "NO"])]
    rho_n = spearmanr(cs["cs_n_switch_KR"], cs["final_num_switches"]).correlation
    rho_d = spearmanr(cs["cs_switch_rate"], cs["final_num_switches"] / cs["word_count"]).correlation
    lid = cs.groupby("eval_group")[["cs_n_switch", "cs_n_switch_KR", "cs_switch_rate",
                                    "final_num_switches"]].mean().round(3)
    lid.to_csv(out / "lid_validation_by_group.csv")
    with open(out / "lid_validation.txt", "w") as fh:
        fh.write(f"Spearman(predicted K<->R switches, annotated num_switches) = {rho_n:.3f}\n")
        fh.write(f"Spearman(predicted switch_rate, annotated density)         = {rho_d:.3f}\n\n")
        fh.write(lid.to_string())
    print(open(out / "lid_validation.txt").read())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="df_with_density.csv")
    ap.add_argument("--out", default="outputs_week7_8")
    ap.add_argument("--target", default="final_code_switch",
                    choices=["final_code_switch", "final_language_label"])
    a = ap.parse_args()
    run(a.data, a.out, a.target)
