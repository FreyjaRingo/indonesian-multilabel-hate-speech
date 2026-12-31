"""Sensitivity checks of the linear SVM that reviewers asked for (CPU only, about 7 minutes).

A. wider grid for C; B. ten inner validation splits for the thresholds;
C. ten random chain orders; D. other text cleaning choices.
The functions come from the main notebook, so features, folds and tuning are the same as in the paper.
Usage from the repository root:  python runner/svm_sensitivity.py
Output: results/svm_sensitivity.csv (one row per setting and fold).
Written with the help of an AI assistant (Claude).
"""
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
NOTEBOOK = ROOT / "Indonesian_Multilabel_Hate_Speech_Detection_Structured.ipynb"


def load_notebook_functions():
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    for name in ("matplotlib", "matplotlib.pyplot", "seaborn", "xgboost", "IPython", "IPython.display"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.SimpleNamespace(XGBClassifier=type("XGB", (), {}), display=print)
    space = {"__name__": "notebook"}
    for i in [4, 7, *range(14, 186)]:
        if cells[i]["cell_type"] == "code":
            exec(compile("".join(cells[i]["source"]), f"cell{i}", "exec"), space)
    return space


nb = load_notebook_functions()
LABELS = nb["LABELS"]
data, folds = nb["load_inputs"](ROOT)
Y = nb["label_matrix"](data)
ALGO, rows = "svm", []


def tuned_run(texts, fold, strategy="br", grid=(0.1, 0.3, 1.0, 3.0), seed=42, order=None, fixed_c=None):
    order = np.arange(12) if order is None else np.asarray(order)
    train, test = nb["fold_rows"](data, folds[fold])
    x_train, y_train = texts.iloc[train].reset_index(drop=True), Y[train][:, order]
    i_fit, i_val = nb["inner_validation_split"](y_train[:, np.argsort(order)], seed)
    vec = nb["fit_features"](x_train.iloc[i_fit])
    x_fit = nb["transform_features"](vec, x_train.iloc[i_fit])
    x_val = nb["transform_features"](vec, x_train.iloc[i_val])
    best = None
    for c in grid:
        model = nb["fit_multilabel"](strategy, ALGO, x_fit, y_train[i_fit], False, {"C": c})
        thr = nb["tune_label_thresholds"](model, x_val, y_train[i_val])
        pred = (nb["decision_scores"](model, x_val, thr) > 0).astype(int)
        score = nb["f1_score"](y_train[i_val], pred, average="macro", zero_division=0)
        if best is None or score > best[0]:
            best = (score, c, thr)
    vec = nb["fit_features"](x_train)
    model = nb["fit_multilabel"](
        strategy, ALGO, nb["transform_features"](vec, x_train), y_train, False, {"C": best[1]}
    )
    x_test = nb["transform_features"](vec, texts.iloc[test])
    pred = (nb["decision_scores"](model, x_test, best[2]) > 0).astype(int)[:, np.argsort(order)]
    m = nb["evaluate_predictions"](Y[test], pred)
    return m, best[1], best[2][np.argsort(order)]


def record(check, setting, fold, result):
    m, c, thr = result
    rows.append({
        "check": check, "setting": setting, "fold": fold, "C": c, "macro_f1": m["macro_f1"],
        "minority_macro_f1": m["minority_macro_f1"], "jaccard": m["jaccard_acc"],
        "violation_rate": m["pred_hierarchy_violation_rate"], "thresholds": json.dumps([round(float(t), 4) for t in thr]),
        **{f"f1__{l}": m[f"f1__{l}"] for l in LABELS},
    })


def rich_clean(text):
    """The notebook cleaning, but emoji become words and digits and punctuation stay as tokens."""
    t = re.sub(r"^b['\"]", "", str(text)).rstrip("'\"").replace("\\n", " ")
    t = nb["_RE_ESCAPED_BYTE_RUN"].sub(nb["decode_escaped_bytes"], t)
    t = nb["emoji"].demojize(t, delimiters=(" emo_", " ")).lower()
    t = nb["remove_twitter_tokens"](nb["remove_urls_and_entities"](t))
    t = nb["expand_reduplication"](t)
    t = re.sub(r"([!?.,:;\"'()*/&%#@=+-])", r" \1 ", t)
    return re.sub(r"\s+", " ", nb["collapse_repeated_letters"](t)).strip()


clean = data["text_clean"]
rng = np.random.default_rng(42)
orders = [rng.permutation(12) for _ in range(10)]
for fold in range(5):
    for strategy in ("br", "cc"):
        record("grid", f"{strategy}, C in 0.1-3 (paper)", fold, tuned_run(clean, fold, strategy))
        record("grid", f"{strategy}, C in 0.01-3", fold,
               tuned_run(clean, fold, strategy, grid=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)))
    for seed in range(1, 11):
        record("inner split", f"seed {seed}", fold, tuned_run(clean, fold, seed=seed))
    for k, order in enumerate(orders):
        record("chain order", "-".join(map(str, order)), fold, tuned_run(clean, fold, "cc", order=order))
    print("fold", fold, "done", flush=True)

# D: text cleaning. Tokens may now be symbols, so the token pattern accepts them.
notebook_vectorizer = nb["CountVectorizer"], nb["TfidfVectorizer"]
texts = {"no slang normalisation": data["Tweet"].map(nb["clean_text"])}
rich = data["Tweet"].map(rich_clean)
texts["emoji, digits and punctuation kept, no slang normalisation"] = rich
pattern = r"(?u)\b\w\w+\b|[^\w\s]|\b\d\b"
for name, series in texts.items():
    if "kept" in name:
        for key, cls in zip(("CountVectorizer", "TfidfVectorizer"), notebook_vectorizer):
            nb[key] = lambda _cls=cls, **kw: _cls(token_pattern=pattern, **kw)
    for fold in range(5):
        record("text cleaning", name, fold, tuned_run(series, fold))
    print(name, "done", flush=True)

table = pd.DataFrame(rows)
out = ROOT / "results" / "svm_sensitivity.csv"
table.to_csv(out, index=False)
print(table.groupby(["check", "setting"], sort=False)[["macro_f1", "minority_macro_f1", "jaccard", "violation_rate"]].mean().round(4).to_string())
