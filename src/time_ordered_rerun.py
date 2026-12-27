"""
Re-run of Phase 3 (and the Phase 4 tuning check) with time-ordered signals.

Same data, split, models and settings as notebooks/phase3_feature_engineering.ipynb.
Only the signals change. Run from the repo root:

    python src/time_ordered_rerun.py build
    python src/time_ordered_rerun.py tune
    python src/time_ordered_rerun.py train
    python src/time_ordered_rerun.py report

`build` needs the public file unpacked in data/raw/unpacked/. It also runs the
notebook's own cells, so the old numbers come from the original code. Finished
runs are kept in data/processed/time_ordered/ and are not repeated. CatBoost gave
bit-identical predictions with 1, 2 and 4 threads, so every run gets one thread and
several go side by side.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from time_ordered_signals import (  # noqa: E402
    RAW_FACTS, SIGNAL_GROUPS, SIGNALS,
    last_training_second, load_payments, raw_facts, time_ordered_signals,
)

CSV = ROOT / "data" / "raw" / "unpacked" / "credit_card_fraud_transactions.csv"
NOTEBOOK = ROOT / "notebooks" / "phase3_feature_engineering.ipynb"
WORK = ROOT / "data" / "processed" / "time_ordered"
TUNING = WORK / "tuning.json"
RESULTS = ROOT / "results" / "time_ordered_signals.json"

COLUMNS = RAW_FACTS + SIGNALS
SEEDS = [42, 43, 44, 45, 46]
MORE_SEEDS = [47, 48, 49, 50, 51]
SEEDS_FOR = {"XGBoost": SEEDS, "Random forest": [42, 43, 44]}
MARKS_CLASS_WEIGHT = 833_999 / 4_861  # normal payments per fraud in training, in Mark Rodrigues's runs
PHASE4_TUNED = dict(depth=7, iterations=300, learning_rate=0.112, l2_leaf_reg=9.002,
                    scale_pos_weight=3.7669, border_count=174, random_strength=1.0092,
                    bagging_temperature=2.6304)


def catboost(seed: int, **settings):
    from catboost import CatBoostClassifier
    defaults = dict(iterations=500, depth=6, learning_rate=0.1, scale_pos_weight=5)
    return CatBoostClassifier(**{**defaults, **settings}, random_seed=seed, eval_metric="PRAUC",
                              metric_period=1000, verbose=0, thread_count=1,
                              allow_writing_files=False)


def xgboost(seed: int):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=5,
                         random_state=seed, eval_metric="aucpr", n_jobs=1, verbosity=0,
                         tree_method="hist")


def random_forest(seed: int):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=200, max_depth=20, class_weight={0: 1, 1: 5},
                                  random_state=seed, n_jobs=1)


def catboost_phase4_tuned(seed: int):
    return catboost(seed, **PHASE4_TUNED)


def catboost_retuned(seed: int):
    return catboost(seed, **json.loads(TUNING.read_text())["best_settings"])


def catboost_weight_172(seed: int):
    return catboost(seed, scale_pos_weight=MARKS_CLASS_WEIGHT)


MODELS = {"CatBoost": catboost, "XGBoost": xgboost, "Random forest": random_forest,
          "CatBoost, Phase 4 tuned": catboost_phase4_tuned,
          "CatBoost, re-tuned": catboost_retuned,
          "CatBoost, class weight 172": catboost_weight_172}


def without(*names: str) -> list[str]:
    return [c for c in COLUMNS if c not in names]


def planned_runs() -> list[dict]:
    """Every (table, columns, model, seed), the runs behind public numbers first."""
    plan = []

    def add(label, table, columns, model, seeds):
        plan.extend(dict(label=label, table=table, columns=columns, model=model, seed=s) for s in seeds)

    no_windows = without(*SIGNAL_GROUPS["Velocity"])
    for seed in SEEDS:
        add("clean, all signals", "clean", COLUMNS, "CatBoost", [seed])
        add("clean, raw facts", "clean", RAW_FACTS, "CatBoost", [seed])
        add("clean, without Velocity", "clean", no_windows, "CatBoost", [seed])
        for model in SEEDS_FOR:
            if seed in SEEDS_FOR[model]:
                add("clean, all signals", "clean", COLUMNS, model, [seed])
                add("clean, raw facts", "clean", RAW_FACTS, model, [seed])

    for model in ("CatBoost", "XGBoost", "Random forest"):
        add("notebook, raw facts", "notebook", RAW_FACTS, model, [42])
        add("notebook, all signals", "notebook", COLUMNS, model, [42])
    add("notebook, without Velocity", "notebook", no_windows, "CatBoost", SEEDS)
    add("notebook, all signals", "notebook", COLUMNS, "CatBoost", SEEDS[1:])
    add("notebook, raw facts", "notebook", RAW_FACTS, "CatBoost", SEEDS[1:])
    add("notebook, only amt_cat_zscore fixed", "one_fix", COLUMNS, "CatBoost", SEEDS)
    add("clean, all signals", "clean", COLUMNS, "CatBoost, Phase 4 tuned", SEEDS)
    add("clean, all signals", "clean", COLUMNS, "CatBoost, re-tuned", SEEDS)
    add("clean, all signals", "clean", COLUMNS, "CatBoost, class weight 172", [42, 43, 44])
    for group, names in SIGNAL_GROUPS.items():
        if group != "Velocity":
            add(f"clean, without {group}", "clean", without(*names), "CatBoost", [42])
    add("clean, all signals", "clean", COLUMNS, "CatBoost", MORE_SEEDS)
    add("clean, all signals, birth years fixed", "clean_ages", COLUMNS, "CatBoost", SEEDS)
    add("clean, raw facts, birth years fixed", "clean_ages", RAW_FACTS, "CatBoost", SEEDS)
    return plan


def run_id(run: dict) -> str:
    text = f"{run['model']} {run['label']} seed {run['seed']}"
    return "".join(ch if ch.isalnum() else "_" for ch in text)


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    """The notebook's metrics, unrounded, plus the alert counts behind the 95% point."""
    precision, recall, _ = precision_recall_curve(y, p)
    reaches = recall[:-1] >= 0.95
    best = precision[:-1][reaches].max()
    caught = int(round(recall[:-1][reaches][precision[:-1][reaches].argmax()] * y.sum()))
    flagged = p >= 0.5
    return {
        "auprc": float(average_precision_score(y, p)),
        "precision_at_95_recall": float(best),
        "frauds_caught": caught,
        "false_alerts": int(round(caught / best - caught)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, flagged)),
        "precision": float(precision_score(y, flagged)),
        "recall": float(recall_score(y, flagged)),
    }


def notebook_table() -> pd.DataFrame:
    """Runs the Phase 3 notebook's own data cells and returns its final table."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
             if c["cell_type"] == "code"]
    data_cells = cells[: next(i for i, c in enumerate(cells) if c.startswith("from catboost"))]
    swaps = {
        "Path('../data/raw/fraud_transactions.csv')": f"Path({str(CSV)!r})",
        # pandas 3 stores these dates in seconds or microseconds, which stretched every window
        "df['trans_date_trans_time'].astype(np.int64) // 10**9":
            "df['trans_date_trans_time'].astype('datetime64[ns]').astype(np.int64) // 10**9",
        # pandas guesses the century from today's date, so pin what it guessed in 2026
        "pd.to_datetime(df['dob'])":
            "pd.to_datetime(df['dob'].str.replace(r'(\\d\\d)$', "
            "lambda y: ('19' if int(y[1]) >= 76 else '20') + y[1], regex=True), format='%m/%d/%Y')",
        "pd.to_datetime(df['trans_date_trans_time'])":
            "pd.to_datetime(df['trans_date_trans_time'], format='%m/%d/%y %H:%M')",
    }
    code = "\n\n".join(data_cells)
    for old, new in swaps.items():
        if code.count(old) != 1:
            raise ValueError(f"expected once in the notebook: {old}")
        code = code.replace(old, new)
    scope: dict = {}
    exec(compile(code, str(NOTEBOOK), "exec"), scope)
    return scope["df"][["Unnamed: 0", "is_fraud", *COLUMNS]]


def build() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    df = load_payments(CSV)
    n_train = int(len(df) * 0.8)
    signals = time_ordered_signals(df, last_training_second(df))
    clean = pd.concat([raw_facts(df), signals], axis=1)[COLUMNS]
    clean_ages = clean.assign(age=raw_facts(df, fix_birth_century=True)["age"])

    old = notebook_table()
    row = old["Unnamed: 0"].to_numpy()
    if set(row[:n_train]) != set(range(n_train)):
        raise ValueError("the notebook split and the time-ordered split hold different payments")
    one_fix = old[COLUMNS].assign(amt_cat_zscore=clean["amt_cat_zscore"].to_numpy()[row])

    labels = df["is_fraud"].to_numpy()
    for name, table, y in (("clean", clean, labels), ("clean_ages", clean_ages, labels),
                           ("notebook", old[COLUMNS], labels[row]), ("one_fix", one_fix, labels[row])):
        np.save(WORK / f"{name}_X.npy", table.to_numpy(np.float32))
        np.save(WORK / f"{name}_y.npy", y.astype(np.int8))
    np.save(WORK / "notebook_rows.npy", row)
    print(f"train {n_train:,} payments, test {len(df) - n_train:,} with {labels[n_train:].sum():,} frauds, "
          f"last training payment {df['trans_date_trans_time'].iloc[n_train - 1]}")


def notebook_test_rows() -> np.ndarray:
    """File row numbers of the test payments, in the notebook's order."""
    row = np.load(WORK / "notebook_rows.npy")
    return row[int(len(row) * 0.8):]


def load_split(table: str, columns: list[str]):
    X = np.load(WORK / f"{table}_X.npy", mmap_mode="r")
    y = np.load(WORK / f"{table}_y.npy").astype(int)
    keep = [COLUMNS.index(c) for c in columns]
    n_train = int(len(y) * 0.8)
    return X[:n_train][:, keep], y[:n_train], X[n_train:][:, keep], y[n_train:]


def run_file(run: dict) -> Path:
    return WORK / "runs" / f"{run_id(run)}.json"


def run_one(run: dict) -> str:
    X_train, y_train, X_test, y_test = load_split(run["table"], run["columns"])
    if run["model"] == "XGBoost" and run["seed"] != 42:
        # nothing is random at these settings, but the histogram cuts depend on row order
        mixed = np.random.default_rng(run["seed"]).permutation(len(y_train))
        X_train, y_train = X_train[mixed], y_train[mixed]
    t0 = time.time()
    model = MODELS[run["model"]](run["seed"]).fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    scores, seconds = evaluate(y_test, p), round(time.time() - t0, 1)
    np.save(run_file(run).with_suffix(".npy"), p.astype(np.float32))
    run_file(run).write_text(json.dumps(
        {**run, "columns": len(run["columns"]), "scores": scores, "seconds": seconds}))
    return (f"{run_id(run):68s} AUPRC {scores['auprc']:.4f}  "
            f"P@95R {scores['precision_at_95_recall']:.4f}  {seconds:.0f}s")


def train(workers: int, only: str) -> None:
    (WORK / "runs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in planned_runs() if only.lower() in run_id(r).lower() and not run_file(r).exists()]
    print(f"{len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for finished in as_completed([pool.submit(run_one, r) for r in todo]):
            print(finished.result(), flush=True)


TRIALS, TRIALS_AT_ONCE = 30, 4


def before_test(settings: dict) -> dict:
    """Trains on the first 90% of the training period and scores the last 10%.

    Phase 4 scored its trials on the test set, and Phase 2 picked the class weight there.
    """
    X, y, _, _ = load_split("clean", COLUMNS)
    cut = len(y) - int(len(y) * 0.1)
    model = catboost(42, **settings).set_params(metric_period=1)
    model.fit(X[:cut], y[:cut], eval_set=(X[cut:], y[cut:]), early_stopping_rounds=50)
    return evaluate(y[cut:], model.predict_proba(X[cut:])[:, 1])


def tune() -> None:
    """Phase 4's search space, sampler seed and 30 trials, on the clean signals."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    with ProcessPoolExecutor(TRIALS_AT_ONCE) as pool:
        fixed = {"default settings, class weight 5": {},
                 "default settings, class weight 172": {"scale_pos_weight": MARKS_CLASS_WEIGHT}}
        fixed = dict(zip(fixed, pool.map(before_test, fixed.values())))
        while len(study.trials) < TRIALS:
            batch = [study.ask() for _ in range(min(TRIALS_AT_ONCE, TRIALS - len(study.trials)))]
            settings = [dict(
                depth=t.suggest_int("depth", 4, 8),
                iterations=t.suggest_int("iterations", 300, 700, step=100),
                learning_rate=t.suggest_float("learning_rate", 0.03, 0.3, log=True),
                l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 20.0),
                scale_pos_weight=t.suggest_float("scale_pos_weight", 1.0, 15.0),
                border_count=t.suggest_int("border_count", 64, 254),
                random_strength=t.suggest_float("random_strength", 0.5, 5.0),
                bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 3.0),
            ) for t in batch]
            for trial, scores in zip(batch, pool.map(before_test, settings)):
                study.tell(trial, scores["auprc"])
                print(f"trial {trial.number:2d}  AUPRC before the test period {scores['auprc']:.4f}",
                      flush=True)
    TUNING.write_text(json.dumps({
        "best_settings": study.best_params,
        "best_auprc_before_test": study.best_value,
        "auprc_before_test_by_trial": [t.value for t in study.trials],
        "scores_before_test": fixed}))


def spread(values) -> dict:
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def with_other_cards(old: list[np.ndarray], new: list[np.ndarray], y, cards, draws=1000) -> dict:
    """95% ranges if other cards had been in the test period. Redraws whole cards, not payments."""
    rng = np.random.default_rng(0)

    def prepare(p):
        order = np.argsort(-p, kind="stable")
        return order, np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])

    def score(prepared, weight):
        order, ends = prepared
        caught = np.cumsum(weight[order] * y[order])[ends]
        alerts = np.cumsum(weight[order])[ends]
        precision, recall = caught / np.maximum(alerts, 1), caught / caught[-1]
        return precision[recall >= 0.95].max(), np.sum(precision * np.diff(np.r_[0, recall]))

    old, new = [prepare(p) for p in old], [prepare(p) for p in new]
    rows = []
    for i in range(draws):
        weight = np.bincount(rng.integers(0, cards.max() + 1, cards.max() + 1),
                             minlength=cards.max() + 1)[cards]
        rows.append(score(old[i % len(old)], weight) + score(new[i % len(new)], weight))
    old_p, old_a, new_p, new_a = np.array(rows).T

    def middle_95(values):
        low, high = np.percentile(values, [2.5, 97.5])
        return {"low": float(low), "high": float(high)}

    return {"cards_in_test": int(cards.max() + 1), "draws": draws,
            "notebook_precision_at_95_recall": middle_95(old_p),
            "clean_precision_at_95_recall": middle_95(new_p),
            "clean_minus_notebook_precision_at_95_recall": middle_95(new_p - old_p),
            "clean_auprc": middle_95(new_a),
            "clean_minus_notebook_auprc": middle_95(new_a - old_a)}


def report() -> None:
    import catboost as cb
    import sklearn
    import xgboost as xgb

    missing = [run_id(r) for r in planned_runs() if not run_file(r).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} runs not finished yet, first: {missing[0]}")
    runs = [json.loads(run_file(r).read_text()) for r in planned_runs()]
    table = pd.DataFrame([{"model": r["model"], "label": r["label"], "seed": r["seed"], **r["scores"]}
                          for r in runs])

    def by_seed(model, label, metric="auprc"):
        rows = table[(table["model"] == model) & (table["label"] == label)]
        return rows.set_index("seed")[metric]

    def predictions(label):
        rows = [r for r in runs if r["label"] == label and r["model"] == "CatBoost"]
        return [np.load(run_file(r).with_suffix(".npy")) for r in rows]

    def share_of_gain_lost(group, signals="clean"):
        less = by_seed("CatBoost", f"{signals}, without {group}")
        full = by_seed("CatBoost", f"{signals}, all signals").reindex(less.index)
        raw = by_seed("CatBoost", f"{signals}, raw facts").reindex(less.index)
        return spread((full - less) / (full - raw))

    def gain_over_default(model):
        tuned = by_seed(model, "clean, all signals")
        return spread(tuned - by_seed("CatBoost", "clean, all signals").reindex(tuned.index))

    phase3 = json.loads((ROOT / "results" / "metrics.json").read_text())["anthony_phase3"]
    was = {m["model"]: m for m in phase3["model_comparison"]}
    public = {}
    for model, old_name in (("CatBoost", "CatBoost"), ("XGBoost", "XGBoost"), ("Random forest", "RF")):
        for label, old_label in (("raw facts", "17 baseline"), ("all signals", "39 all features")):
            old = was[f"{old_name} ({old_label})"]
            for metric, old_metric in (("precision_at_95_recall", "prec@95recall"), ("auprc", "auprc")):
                public[f"{model}, {label}, {metric}"] = {
                    "published": old[old_metric], **spread(by_seed(model, f"clean, {label}", metric))}
    public["share of the AUPRC gain lost without the time windows"] = {
        "published": 0.0485 / 0.1060, **share_of_gain_lost("Velocity")}
    public["AUPRC change from 30 tuning trials"] = {
        "published": -0.0005, **gain_over_default("CatBoost, re-tuned")}

    y = np.load(WORK / "clean_y.npy").astype(int)
    n_train = int(len(y) * 0.8)
    cards = pd.factorize(pd.read_csv(CSV, usecols=["cc_num"])["cc_num"].iloc[n_train:])[0]
    in_file_order = np.argsort(notebook_test_rows())
    shown = ["auprc", "precision_at_95_recall", "frauds_caught", "false_alerts", "precision", "recall"]
    summary = {f"{model} | {label}": {"seeds": sorted(group["seed"].tolist()),
                                      **{m: spread(group[m]) for m in shown}}
               for (model, label), group in table.groupby(["model", "label"], sort=False)}

    RESULTS.write_text(json.dumps({
        "what": "Phase 3 re-run with every signal computed in time order (src/time_ordered_rerun.py)",
        "how_to_read": "precision_at_95_recall is read off the test curve, as in the notebook: the best "
                       "precision that still catches 95% of the frauds. min and max are the lowest and "
                       "highest of the seeds.",
        "public_figures": public,
        "summary": summary,
        "share_of_auprc_gain_lost_without_group": {
            **{group: share_of_gain_lost(group) for group in SIGNAL_GROUPS},
            "Velocity, with the notebook's signals": share_of_gain_lost("Velocity", "notebook")},
        "auprc_change_from_tuning": {
            "settings found in Phase 4": gain_over_default("CatBoost, Phase 4 tuned"),
            "settings found again on clean signals": gain_over_default("CatBoost, re-tuned"),
            **json.loads(TUNING.read_text())},
        "with_other_cards_in_the_test": with_other_cards(
            [p[in_file_order] for p in predictions("notebook, all signals")],
            predictions("clean, all signals"), y[n_train:], cards),
        "data": {
            "file": "santosh3110/credit_card_fraud_transactions on Hugging Face, simulated payments",
            "payments": len(y), "train": n_train, "test": len(y) - n_train,
            "frauds_in_test": int(y[n_train:].sum()),
            "known_limit": "The public file was saved through Excel: card numbers are rounded (943 numbers "
                           "for 965 street addresses) and it stops at Excel's row limit. Not repaired.",
            "known_bug_kept": "Two-digit birth years 24 to 75 were read as 20xx, so age is negative for 51% "
                              "of payments. Kept so the raw facts match Phase 3; the runs marked 'birth "
                              "years fixed' show the effect."},
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "catboost": cb.__version__,
                     "xgboost": xgb.__version__},
        "runs": [{k: r[k] for k in ("model", "label", "seed", "columns", "scores", "seconds")}
                 for r in runs],
    }, indent=1) + "\n")

    print(f"{'public figure':58s} published   re-run (lowest to highest)")
    for name, f in public.items():
        print(f"{name:58s} {f['published']:9.4f}   {f['mean']:.4f} ({f['min']:.4f} to {f['max']:.4f})")
    print(f"\n{'model | signals':64s} seeds  AUPRC   precision at 95% recall")
    for name, f in summary.items():
        q = f["precision_at_95_recall"]
        print(f"{name:64s} {len(f['seeds']):5d}  {f['auprc']['mean']:.4f}  {100 * q['mean']:.1f}% "
              f"({100 * q['min']:.1f} to {100 * q['max']:.1f})")
    print(f"\nwrote {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["build", "train", "tune", "report"])
    parser.add_argument("--workers", type=int, default=4, help="runs at once, one thread each")
    parser.add_argument("--only", default="", help="only runs whose name contains this")
    args = parser.parse_args()
    if args.step == "build":
        build()
    elif args.step == "train":
        train(args.workers, args.only)
    elif args.step == "tune":
        tune()
    else:
        report()
