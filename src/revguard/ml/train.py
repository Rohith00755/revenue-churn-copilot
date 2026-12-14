"""End-to-end training, baseline benchmarking, and model artifact export for RevGuard AI."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier, XGBRegressor

from revguard.config import Settings, get_settings
from revguard.ml.evaluate import evaluate_classifier_model, find_optimal_f1_threshold
from revguard.ml.features import (
    FEATURE_LABELS,
    TARGET_CHURN,
    TARGET_NRR,
    build_preprocessor,
    extract_feature_names,
    get_feature_columns,
    save_preprocessor,
    split_accounts_chronologically,
)
from revguard.ml.predictor import RevGuardPredictor
from revguard.ml.tf_model import build_wide_and_deep_multitask_model
from revguard.warehouse.duckdb_client import DuckDBWarehouse


def _compute_global_permutation_importance(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure PR-AUC drop when permuting each raw feature group on the test set."""
    rng = np.random.default_rng(seed)
    base_prob = model(tf.convert_to_tensor(x_test, dtype=tf.float32), training=False)["churn_prob"].numpy().reshape(-1)
    base_pr = float(average_precision_score(y_test, base_prob))

    # Aggregate encoded columns back to original raw features
    raw_groups: dict[str, list[int]] = {}
    for idx, fname in enumerate(feature_names):
        matched = fname
        for raw_key in FEATURE_LABELS:
            if fname == raw_key or fname.startswith(f"{raw_key}_"):
                matched = raw_key
                break
        raw_groups.setdefault(matched, []).append(idx)

    importances: list[dict[str, Any]] = []
    for raw_col, col_indices in raw_groups.items():
        x_perm = x_test.copy()
        perm_order = rng.permutation(x_perm.shape[0])
        for c_idx in col_indices:
            x_perm[:, c_idx] = x_perm[perm_order, c_idx]
        perm_prob = model(tf.convert_to_tensor(x_perm, dtype=tf.float32), training=False)["churn_prob"].numpy().reshape(-1)
        perm_pr = float(average_precision_score(y_test, perm_prob))
        drop = max(0.0, base_pr - perm_pr)
        importances.append(
            {
                "feature": raw_col,
                "label": FEATURE_LABELS.get(raw_col, raw_col),
                "pr_auc_drop": round(drop, 5),
            }
        )

    importances.sort(key=lambda d: d["pr_auc_drop"], reverse=True)
    return importances[:12]


def _directory_size_kb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / 1024.0, 1)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1024.0, 1)


def train_and_evaluate(
    settings: Settings | None = None,
    epochs: int = 35,
    batch_size: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Load warehouse mart, run leakage-free split, train baselines + TensorFlow model, and export artifacts."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    cfg = settings or get_settings()
    wh = DuckDBWarehouse(cfg.duckdb_path)
    try:
        mart_df = wh.execute_query("SELECT * FROM revenue_risk_mart ORDER BY account_id, snapshot_month")
        latest_df = wh.execute_query("SELECT * FROM latest_account_snapshot ORDER BY account_id")
    finally:
        wh.close()

    splits = split_accounts_chronologically(mart_df, seed=seed)
    train_df, val_df, test_df = splits.train_df, splits.val_df, splits.test_df

    # Guardrail verification: assert zero account overlap between splits
    train_ids = set(train_df["account_id"].unique())
    val_ids = set(val_df["account_id"].unique())
    test_ids = set(test_df["account_id"].unique())
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)

    input_cols = get_feature_columns()
    preprocessor = build_preprocessor()

    # STRICT FEATURIZATION ORDERING: fit ONLY on training split
    x_train = preprocessor.fit_transform(train_df[input_cols]).astype(np.float32)
    x_val = preprocessor.transform(val_df[input_cols]).astype(np.float32)
    x_test = preprocessor.transform(test_df[input_cols]).astype(np.float32)
    feature_names = extract_feature_names(preprocessor)

    y_train_churn = train_df[TARGET_CHURN].to_numpy(dtype=np.float32)
    y_val_churn = val_df[TARGET_CHURN].to_numpy(dtype=np.float32)
    y_test_churn = test_df[TARGET_CHURN].to_numpy(dtype=np.int32)

    y_train_nrr = train_df[TARGET_NRR].to_numpy(dtype=np.float32)
    y_val_nrr = val_df[TARGET_NRR].to_numpy(dtype=np.float32)
    y_test_nrr = test_df[TARGET_NRR].to_numpy(dtype=np.float32)

    # 1. Naive Baseline
    t0 = time.perf_counter()
    dummy_clf = DummyClassifier(strategy="prior").fit(x_train, y_train_churn)
    dummy_reg = DummyRegressor(strategy="mean").fit(x_train, y_train_nrr)
    dummy_train_s = round(time.perf_counter() - t0, 3)

    # 2. Linear / Logistic Baseline
    t0 = time.perf_counter()
    lr_clf = LogisticRegression(max_iter=1000, C=0.5, random_state=seed).fit(x_train, y_train_churn)
    ridge_reg = Ridge(alpha=5.0, random_state=seed).fit(x_train, y_train_nrr)
    lr_train_s = round(time.perf_counter() - t0, 3)
    lr_thresh = find_optimal_f1_threshold(y_val_churn, lr_clf.predict_proba(x_val)[:, 1])

    # 3. LightGBM Baseline
    t0 = time.perf_counter()
    lgbm_clf = LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=23,
        subsample_for_bin=5000,
        random_state=seed,
        verbose=-1,
    ).fit(x_train, y_train_churn)
    lgbm_reg = LGBMRegressor(
        n_estimators=200, learning_rate=0.04, num_leaves=23, random_state=seed, verbose=-1
    ).fit(x_train, y_train_nrr)
    lgbm_train_s = round(time.perf_counter() - t0, 3)
    lgbm_thresh = find_optimal_f1_threshold(y_val_churn, lgbm_clf.predict_proba(x_val)[:, 1])

    # 4. XGBoost Baseline
    t0 = time.perf_counter()
    xgb_clf = XGBClassifier(
        n_estimators=220,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=seed,
    ).fit(x_train, y_train_churn)
    xgb_reg = XGBRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
    ).fit(x_train, y_train_nrr)
    xgb_train_s = round(time.perf_counter() - t0, 3)
    xgb_thresh = find_optimal_f1_threshold(y_val_churn, xgb_clf.predict_proba(x_val)[:, 1])

    # 5. Primary TensorFlow Multi-Task Wide & Deep Residual Model
    t0 = time.perf_counter()
    tf_model = build_wide_and_deep_multitask_model(input_dim=x_train.shape[1])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_churn_prob_pr_auc",
            mode="max",
            patience=6,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_churn_prob_pr_auc",
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=1e-4,
        ),
    ]
    history = tf_model.fit(
        x_train,
        {"churn_prob": y_train_churn, "nrr_delta_pct": y_train_nrr},
        validation_data=(x_val, {"churn_prob": y_val_churn, "nrr_delta_pct": y_val_nrr}),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    tf_train_s = round(time.perf_counter() - t0, 3)

    tf_val_preds = tf_model(tf.convert_to_tensor(x_val), training=False)
    tf_thresh = find_optimal_f1_threshold(y_val_churn, tf_val_preds["churn_prob"].numpy().reshape(-1))

    # Evaluate all models identically on the chronological out-of-time unseen test set
    tf_test_preds = tf_model(tf.convert_to_tensor(x_test), training=False)
    tf_test_nrr = tf_test_preds["nrr_delta_pct"].numpy().reshape(-1)

    comparisons = [
        {
            **evaluate_classifier_model(
                "Naive Baseline (Prior)",
                test_df,
                y_test_churn,
                lambda: dummy_clf.predict_proba(x_test)[:, 1],
                threshold=0.5,
                y_true_nrr=y_test_nrr,
                y_pred_nrr=dummy_reg.predict(x_test),
            ),
            "train_seconds": dummy_train_s,
        },
        {
            **evaluate_classifier_model(
                "Logistic + Ridge",
                test_df,
                y_test_churn,
                lambda: lr_clf.predict_proba(x_test)[:, 1],
                threshold=lr_thresh,
                y_true_nrr=y_test_nrr,
                y_pred_nrr=ridge_reg.predict(x_test),
            ),
            "train_seconds": lr_train_s,
        },
        {
            **evaluate_classifier_model(
                "LightGBM",
                test_df,
                y_test_churn,
                lambda: lgbm_clf.predict_proba(x_test)[:, 1],
                threshold=lgbm_thresh,
                y_true_nrr=y_test_nrr,
                y_pred_nrr=lgbm_reg.predict(x_test),
            ),
            "train_seconds": lgbm_train_s,
        },
        {
            **evaluate_classifier_model(
                "XGBoost",
                test_df,
                y_test_churn,
                lambda: xgb_clf.predict_proba(x_test)[:, 1],
                threshold=xgb_thresh,
                y_true_nrr=y_test_nrr,
                y_pred_nrr=xgb_reg.predict(x_test),
            ),
            "train_seconds": xgb_train_s,
        },
        {
            **evaluate_classifier_model(
                "TensorFlow Wide & Deep (Multi-Task)",
                test_df,
                y_test_churn,
                lambda: tf_model(tf.convert_to_tensor(x_test), training=False)["churn_prob"].numpy().reshape(-1),
                threshold=tf_thresh,
                y_true_nrr=y_test_nrr,
                y_pred_nrr=tf_test_nrr,
            ),
            "train_seconds": tf_train_s,
        },
    ]

    # Save Keras model, SavedModel (for Vertex AI / TF Serving), and preprocessor
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    keras_path = cfg.model_dir / "revguard_multitask.keras"
    saved_model_dir = cfg.model_dir / "saved_model"
    prep_path = cfg.model_dir / "preprocessor.joblib"

    tf_model.save(keras_path)
    tf_model.export(str(saved_model_dir))
    save_preprocessor(preprocessor, prep_path)

    global_importance = _compute_global_permutation_importance(
        tf_model, x_test, y_test_churn, feature_names, seed=seed
    )

    hist_clean = {
        k: [round(float(v), 4) for v in vals]
        for k, vals in history.history.items()
    }

    report: dict[str, Any] = {
        "framework": f"TensorFlow {tf.__version__}",
        "decision_threshold": tf_thresh,
        "split_summary": {
            "train_rows": int(len(train_df)),
            "train_accounts": int(len(train_ids)),
            "train_date_range": [
                str(train_df["snapshot_month"].min().date()),
                str(train_df["snapshot_month"].max().date()),
            ],
            "val_rows": int(len(val_df)),
            "val_accounts": int(len(val_ids)),
            "val_date_range": [
                str(val_df["snapshot_month"].min().date()),
                str(val_df["snapshot_month"].max().date()),
            ],
            "test_rows": int(len(test_df)),
            "test_accounts": int(len(test_ids)),
            "test_date_range": [
                str(test_df["snapshot_month"].min().date()),
                str(test_df["snapshot_month"].max().date()),
            ],
            "zero_account_overlap_verified": True,
        },
        "missing_value_rates": splits.missing_summary,
        "artifact_sizes_kb": {
            "keras_model_kb": _directory_size_kb(keras_path),
            "saved_model_kb": _directory_size_kb(saved_model_dir),
            "preprocessor_kb": _directory_size_kb(prep_path),
        },
        "model_comparisons": comparisons,
        "global_feature_importance": global_importance,
        "training_history": hist_clean,
    }

    report_path = cfg.model_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Materialize latest TensorFlow predictions back into the SQL warehouse for Text-to-SQL & BI
    predictor = RevGuardPredictor(cfg.model_dir)
    scored = predictor.score_dataframe(latest_df, include_attributions=True, top_k=3)
    pred_rows = []
    for item in scored:
        top1 = item["top_drivers"][0]["label"] if len(item["top_drivers"]) > 0 else ""
        top2 = item["top_drivers"][1]["label"] if len(item["top_drivers"]) > 1 else ""
        pred_rows.append(
            {
                "account_id": item["account_id"],
                "churn_prob": item["churn_prob"],
                "risk_tier": item["risk_tier"],
                "predicted_nrr_delta_pct": item["predicted_nrr_delta_pct"],
                "arr_at_risk_usd": item["arr_at_risk_usd"],
                "projected_arr_90d_usd": item["projected_arr_90d_usd"],
                "primary_risk_driver": top1,
                "secondary_risk_driver": top2,
            }
        )
    pred_df = pd.DataFrame(pred_rows)

    wh = DuckDBWarehouse(cfg.duckdb_path)
    try:
        wh.load_raw_tables({"account_risk_predictions": pred_df})
        wh.execute_script(
            """
            CREATE OR REPLACE VIEW account_intelligence_360 AS
            SELECT
                s.*,
                p.churn_prob,
                p.risk_tier,
                p.predicted_nrr_delta_pct,
                p.arr_at_risk_usd,
                p.projected_arr_90d_usd,
                p.primary_risk_driver,
                p.secondary_risk_driver
            FROM latest_account_snapshot s
            INNER JOIN account_risk_predictions p ON s.account_id = p.account_id;
            """
        )
    finally:
        wh.close()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark RevGuard TensorFlow models.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    print("Split summary:", report["split_summary"])
    print("\nModel comparisons:")
    for m in report["model_comparisons"]:
        print(
            f"  - {m['model_name']}: PR-AUC={m['pr_auc']} | ROC-AUC={m['roc_auc']} | "
            f"F1={m['f1']} | Brier={m['brier_score']} | NRR MAE={m.get('nrr_mae_pct')}"
        )


if __name__ == "__main__":
    main()
