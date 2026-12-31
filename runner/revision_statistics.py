"""Statistics for the revised paper and its supplementary material. No model is trained here.

Reads the run logs in results/ (macro F1 per fold) and the out-of-fold scores in results/preds,
results/preds_ext and results/preds_controls (permutation tests, hierarchy, identity terms).
The tests are the functions of the main notebook, loaded by cell position.
Usage from the repository root:  python runner/revision_statistics.py
Output: results/revision/*.csv (Tables S1 to S3, S5, S6, S8, and S9 of the Supplementary Material)
The script prints a note when a stored score file does not match the run log.
Written with the help of an AI assistant (Claude).
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.stats import fisher_exact
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

NOTEBOOK = "Indonesian_Multilabel_Hate_Speech_Detection_Structured.ipynb"
RANDOM_STATE, EQUIVALENCE_MARGIN, N_PERMUTATIONS, RES = 42, 0.01, 5000, Path("results")
N_TRAIN, N_TEST = 10218, 2555
OUT = RES / "revision"
OUT.mkdir(exist_ok=True)

cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
for i in (14, 16, 18, 20, 22, 24, 26, 28, 30, 142, 144, 146, 148, 150, 152, 154, 156, 187, 512):
    exec("".join(cells[i]["source"]))

data = pd.read_csv("data/processed/data_clean.csv", keep_default_na=False)
Y = data[LABELS].to_numpy(int)
row_of = pd.Series(range(len(data)), index=data["id"])
runs = pd.concat([pd.read_csv(RES / f) for f in
                  ("experiments.csv", "experiments_ext.csv")], ignore_index=True)
REF = {
    "CNB": "cnb__br__none__tuned", "Linear SVM": "svm__br__none__tuned", "XGBoost": "xgb__br__none__tuned",
    "MLP": "mlp__br__none__tuned", "IndoBERTweet": "tf__indobertweet_v2__tuned",
    "Final ensemble": "ens__e10_indobertweet_x3+indobert_p1",
}
ALGOS = {"cnb": "CNB", "svm": "Linear SVM", "xgb": "XGBoost", "mlp": "MLP"}
CONDITIONS = {"none": "None", "weight": "Class weighting", "mlsmote": "MLSMOTE"}


def fold_f1(config):
    return runs[runs.config == config].drop_duplicates("fold").sort_values("fold").macro_f1.to_numpy()


def oof(config, rule=lambda s: (s > 0).astype(int)):
    """Out-of-fold predictions and macro F1 per fold (from the run log when no rule is applied)."""
    pred, folds = np.zeros_like(Y), []
    for fold in range(5):
        ids, scores = load_fold_scores(config, fold)
        rows, p = row_of[ids].to_numpy(), rule(scores)
        pred[rows] = p
        folds.append(f1_score(Y[rows], p, average="macro", zero_division=0))
    return pred, np.array(folds)


def logged(config):
    pred, stored = oof(config)
    log = fold_f1(config)
    if np.abs(stored - log).max() > 5e-4:
        print(f"  note: stored scores of {config} differ from the log by up to {np.abs(stored - log).max():.4f}")
    return pred, log


def compare(a, b):
    out = compare_models(Y, a[0], b[0], a[1], b[1], N_TRAIN, N_TEST)
    d = np.asarray(b[1]) - np.asarray(a[1])
    half = stats.t.ppf(0.95, 4) * np.sqrt((1 / 5 + N_TEST / N_TRAIN) * d.var(ddof=1))
    out.update(ci90_low=d.mean() - half, ci90_high=d.mean() + half)
    return out


def save(name, table):
    table.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name}\n{table.round(4).to_string(index=False)}", flush=True)


models = {k: logged(v) for k, v in REF.items()}

# S1: the 15 pairs of the six models in Table 2, one Holm family
save("s1_model_pairs", add_verdicts(pd.DataFrame(
    [{"A": a, "B": b, **compare(models[a], models[b])} for a, b in combinations(REF, 2)])))

# S2 and S3: treatments within a mode, and fixed against thresholds only (24 tests per family)
SUFFIX = {"Fixed": "", "Thresholds only": "__thr", "Tuned": "__tuned"}
grid = {(a, s, c, m): logged(f"{a}__{s}__{c}{x}")
        for a in ALGOS for s in ("br", "cc") for c in CONDITIONS for m, x in SUFFIX.items()}
rows = []
for mode in SUFFIX:
    for a in ALGOS:
        for s in ("br", "cc"):
            for c1, c2 in combinations(CONDITIONS, 2):
                rows.append({"mode": mode, "algorithm": ALGOS[a], "strategy": s.upper(), "A": CONDITIONS[c1],
                             "B": CONDITIONS[c2], **compare(grid[a, s, c1, mode], grid[a, s, c2, mode])})
save("s2_treatments", add_verdicts(pd.DataFrame(rows), by="mode"))
rows = [{"algorithm": ALGOS[a], "strategy": s.upper(), "treatment": CONDITIONS[c],
         **compare(grid[a, s, c, "Fixed"], grid[a, s, c, "Thresholds only"])}
        for a in ALGOS for s in ("br", "cc") for c in CONDITIONS]
save("s3_thresholds", add_verdicts(pd.DataFrame(rows)))

# S4: hierarchy, raw predictions against the post-prediction rule
def jaccard(p):
    inter, union = (p & Y).sum(1), (p | Y).sum(1)
    return np.where(union == 0, 1, inter / np.maximum(union, 1)).mean()


topdown = lambda s: enforce_label_hierarchy(s, "topdown")
CC = {f"{ALGOS[a]}, CC": f"{a}__cc__none__tuned" for a in ALGOS}
BR = {f"{k}, BR" if k in ALGOS.values() else k: v for k, v in REF.items()}
rows = []
for name, config in {**BR, **CC}.items():
    for rule, res in (("none", oof(config)), ("top-down rule", oof(config, topdown))):
        rows.append({"model": name, "rule": rule, "macro_f1": res[1].mean(), "sd": res[1].std(ddof=1),
                     "jaccard": jaccard(res[0]),
                     **{k: 100 * v / len(Y) for k, v in count_hierarchy_violations(res[0]).items()}})
save("s4_hierarchy", pd.DataFrame(rows))
br, cc, rule = oof(REF["Linear SVM"]), oof("svm__cc__none__tuned"), oof(REF["Linear SVM"], topdown)
save("s4b_svm_hierarchy_tests", add_verdicts(pd.DataFrame(
    [{"A": "BR", "B": "CC", **compare(br, cc)}, {"A": "BR", "B": "BR + rule", **compare(br, rule)},
     {"A": "CC", "B": "BR + rule", **compare(cc, rule)}])))

# S5: identity terms, false negative and false positive rates of the HS label
hs, rows = Y[:, 0], []
groups = {**IDENTITY_TERMS, "any term": sum(IDENTITY_TERMS.values(), [])}
for group, terms in groups.items():
    mask = data.text_clean.str.contains(r"\b(?:" + "|".join(terms) + r")\b").to_numpy()
    for model, (pred, _) in models.items():
        p = pred[:, 0]
        for kind, truth, error in (("FNR", 1, 0), ("FPR", 0, 1)):
            t = [[int(((hs == truth) & m & (p == v)).sum()) for v in (error, 1 - error)] for m in (mask, ~mask)]
            odds, pval = fisher_exact(t)
            se = np.sqrt(sum(1 / x for r in t for x in r))
            rows.append({"group": group, "model": model, "rate": kind, "errors_with": t[0][0], "correct_with": t[0][1],
                         "errors_without": t[1][0], "correct_without": t[1][1], "rate_with": t[0][0] / sum(t[0]),
                         "rate_without": t[1][0] / sum(t[1]), "odds_ratio": odds,
                         "or_low": np.exp(np.log(odds) - 1.96 * se), "or_high": np.exp(np.log(odds) + 1.96 * se),
                         "p_fisher": pval})
identity = pd.DataFrame(rows)
identity["p_fisher_holm"] = identity.groupby("rate").p_fisher.transform(lambda x: holm_bonferroni(x.to_numpy()))
save("s5_identity_terms", identity)

# S6: prevalence, positives per test fold, co-occurrence of the minority labels, SVM thresholds
folds = json.loads((RES / "folds.json").read_text())
fold_of, table = np.zeros(len(data), int), {"label": LABELS, "n": Y.sum(0), "prevalence": Y.mean(0)}
for k, fold in enumerate(folds):
    r = row_of[fold["test_ids"]].to_numpy()
    fold_of[r] = k
    table[f"fold{k + 1}"] = Y[r].sum(0)
table["validation_positives"] = np.round(Y.sum(0) * 0.8 * 0.15).astype(int)
thr = np.array([json.loads(x) for x in runs[runs.config == REF["Linear SVM"]].sort_values("fold").thresholds])
for k in range(5):
    table[f"thr{k + 1}"] = thr[k]
table["thr_sd"] = thr.std(0, ddof=1)
save("s6_labels", pd.DataFrame(table))
minority = ["HS_Religion", "HS_Race", "HS_Strong", "HS_Physical", "HS_Gender"]
idx = [LABELS.index(m) for m in minority]
save("s6b_cooccurrence", pd.DataFrame(
    [{"minority label": m, "n": int(Y[:, i].sum()), **{l: 100 * Y[Y[:, i] == 1, j].mean() for j, l in enumerate(LABELS)}}
     for m, i in zip(minority, idx)]))

# S7: near-duplicates across folds (cosine of character 3-5-grams)
V = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(data.text_clean)
sim = np.zeros(len(data))
for s in range(0, len(data), 1000):
    S = (V[s:s + 1000] @ V.T).tocoo()
    other = fold_of[S.row + s] != fold_of[S.col]
    np.maximum.at(sim, S.row[other] + s, S.data[other])
rows = []
for cut in (0.8, 0.9, 0.95):
    keep = sim < cut
    for model, (pred, _) in models.items():
        rows.append({"similarity": cut, "tweets": int((~keep).sum()), "model": model,
                     "all": f1_score(Y, pred, average="macro"), "without": f1_score(Y[keep], pred[keep], average="macro")})
save("s7_near_duplicates", pd.DataFrame(rows))
