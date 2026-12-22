#!/usr/bin/env python3
"""
04_train_models.py — День 4: обучение и сравнение моделей.

Вход:  data/features.csv, data/features_meta.json
Выход: models/lr.joblib, models/histgb.joblib, models/metrics.json

Протокол:
  - стратифицированный 80/20 (random_state=42), 5-fold CV на трейне
  - метрики: accuracy, F1, ROC-AUC, log-loss
  - бейзлайны: константный (априорная вероятность), «только ранг»,
    «только качество героев»
  - модели: LogisticRegression (StandardScaler + LR) и HistGradientBoosting
  - абляции: исключаем группы признаков (no_counter, no_synergy, no_pro,
    no_context = «драфт без ранга»), смотрим Δaccuracy к полной модели

Запуск: python src/04_train_models.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
SEED = 42
DROP_GROUPS = ("no_counter", "no_synergy", "no_pro", "no_context")

# матрица признаков, разбитая на трейн/тест (заполняется в main)
X_train: pd.DataFrame = pd.DataFrame()
X_test: pd.DataFrame = pd.DataFrame()
y_train: np.ndarray = np.array([])
y_test: np.ndarray = np.array([])


def log(msg: str) -> None:
    print(msg, flush=True)


def metrics_row(y_true: np.ndarray, proba: np.ndarray) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "log_loss": round(float(log_loss(y_true, proba)), 4),
    }


def cv_scores(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    res = cross_validate(clone(model), X, y, cv=cv,
                         scoring=("accuracy", "roc_auc"), n_jobs=-1)
    return {
        "cv_accuracy_mean": round(float(res["test_accuracy"].mean()), 4),
        "cv_accuracy_std": round(float(res["test_accuracy"].std()), 4),
        "cv_auc_mean": round(float(res["test_roc_auc"].mean()), 4),
        "cv_auc_std": round(float(res["test_roc_auc"].std()), 4),
    }


def fit_eval(name: str, model, cols: list[str], do_cv: bool = True):
    """Обучить на трейне, оценить на тесте (+CV); вернуть (метрики, модель)."""
    t0 = time.time()
    model.fit(X_train[cols], y_train)
    res = {"test": metrics_row(np.asarray(y_test), model.predict_proba(X_test[cols])[:, 1])}
    if do_cv:
        res.update(cv_scores(model, X_train[cols], y_train))
    acc, auc = res["test"]["accuracy"], res["test"]["roc_auc"]
    cv_part = (f", CV acc {res['cv_accuracy_mean']:.4f}±{res['cv_accuracy_std']:.4f}"
               if do_cv else "")
    log(f"{name}: test acc {acc:.4f}, AUC {auc:.4f}{cv_part} ({time.time()-t0:.0f} c)")
    return res, model


def make_lr(c: float = 1.0) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=1000, C=c, random_state=SEED))])


def main() -> None:
    global X_train, X_test, y_train, y_test
    MODELS.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(DATA / "features.csv")
    fmeta = json.loads((DATA / "features_meta.json").read_text(encoding="utf-8"))
    all_cols = [c for c in f.columns if c not in ("match_id", "radiant_win")]
    groups = fmeta["group_columns"]

    y_all = f["radiant_win"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        f, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
    log(f"трейн {len(X_train)} / тест {len(X_test)} | "
        f"доля radiant: {y_train.mean():.4f} / {y_test.mean():.4f}")

    results: dict = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    }

    # ---------- Бейзлайны ----------
    log("\n--- Бейзлайны ---")
    p0 = float(y_train.mean())
    res_const = metrics_row(y_test, np.full(len(y_test), p0))
    res_const["prior_p0"] = round(p0, 4)
    log(f"константный: test acc {res_const['accuracy']:.4f}, "
        f"log_loss {res_const['log_loss']:.4f} (p0={p0:.4f})")
    results["baselines"] = {"constant": res_const}

    res_rank, _ = fit_eval("только ранг (avg_rank_tier)",
                           make_lr(), ["avg_rank_tier"])
    results["baselines"]["rank_only"] = res_rank

    res_qual, qual_fit = fit_eval("только качество героев",
                                  make_lr(), groups["quality"])
    results["baselines"]["quality_only"] = res_qual
    joblib.dump(qual_fit, MODELS / "lr_quality_only.joblib")

    # ---------- Полные модели ----------
    log("\n--- Подбор C логрега на полных фичах (CV на трейне) ---")
    c_sweep = {}
    best_c, best_cv = 1.0, -1.0
    for c in (0.01, 0.03, 0.1, 0.3, 1.0):
        cvr = cv_scores(make_lr(c), X_train[all_cols], y_train)
        c_sweep[str(c)] = cvr
        log(f"  C={c}: CV acc {cvr['cv_accuracy_mean']:.4f}±{cvr['cv_accuracy_std']:.4f}")
        if cvr["cv_accuracy_mean"] > best_cv:
            best_c, best_cv = c, cvr["cv_accuracy_mean"]
    results["logreg_c_sweep"] = c_sweep
    results["logreg_best_c"] = best_c
    log(f"лучший C по CV: {best_c}")

    log("\n--- Полные модели (все 305 признаков) ---")
    res_lr, lr_fit = fit_eval(f"LogisticRegression (C={best_c})",
                              make_lr(best_c), all_cols, do_cv=True)
    results["models"] = {"logreg": res_lr}

    histgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, random_state=SEED)
    res_h, h_fit = fit_eval("HistGradientBoosting", histgb, all_cols, do_cv=True)
    results["models"]["histgb"] = res_h

    # ---------- Абляции ----------
    log("\n--- Абляции (Δaccuracy к полной модели) ---")
    results["ablations"] = {}
    for model_name, base_model, full_acc in (
            ("logreg", lr_fit, res_lr["test"]["accuracy"]),
            ("histgb", h_fit, res_h["test"]["accuracy"])):
        results["ablations"][model_name] = {}
        for abl in DROP_GROUPS:
            cols = [c for c in all_cols if c not in groups[abl.replace("no_", "")]]
            res_abl, _ = fit_eval(f"  {model_name} без {abl.replace('no_', '')}",
                                  clone(base_model), cols, do_cv=False)
            res_abl["delta_accuracy"] = round(
                res_abl["test"]["accuracy"] - full_acc, 4)
            results["ablations"][model_name][abl] = res_abl

    # ---------- Интерпретируемость: топ коэффициентов логрега ----------
    coefs = lr_fit.named_steps["lr"].coef_[0]
    top = sorted(zip(all_cols, coefs), key=lambda t: -abs(t[1]))[:15]
    results["logreg_top_coefficients"] = [
        {"feature": c, "coef": round(float(v), 4)} for c, v in top]
    log("\n--- Топ-15 |коэффициентов| логрега (фичи стандартизованы) ---")
    for c, v in top:
        log(f"  {v:+.3f}  {c}")

    # ---------- Сохранение ----------
    joblib.dump(lr_fit, MODELS / "lr.joblib")
    joblib.dump(h_fit, MODELS / "histgb.joblib")
    (MODELS / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\nсохранено: models/lr.joblib, models/histgb.joblib, models/metrics.json")


if __name__ == "__main__":
    main()
