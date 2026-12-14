"""Production model inference and What-If simulator backed by saved TensorFlow artifacts."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from revguard.config import Settings, get_settings
from revguard.ml.features import (
    FEATURE_LABELS,
    extract_feature_names,
    get_feature_columns,
    load_preprocessor,
)
from revguard.ml.tf_model import compute_input_attributions


def _humanize_feature_name(encoded_name: str) -> tuple[str, str]:
    """Map transformed OneHot/StandardScaler column name back to human-friendly label."""
    for raw_col in FEATURE_LABELS:
        if encoded_name == raw_col:
            return raw_col, FEATURE_LABELS[raw_col]
        if encoded_name.startswith(f"{raw_col}_"):
            category = encoded_name[len(raw_col) + 1 :]
            return raw_col, f"{FEATURE_LABELS[raw_col]}: {category}"
    return encoded_name, encoded_name.replace("_", " ").title()


class RevGuardPredictor:
    """Loads persisted TensorFlow Wide & Deep model and preprocessor for fast inference."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        model_path = self.model_dir / "revguard_multitask.keras"
        prep_path = self.model_dir / "preprocessor.joblib"
        report_path = self.model_dir / "training_report.json"

        if not model_path.exists() or not prep_path.exists():
            raise FileNotFoundError(
                f"Trained model artifacts not found in {self.model_dir}. "
                "Run `python -m revguard.ml.train` first."
            )

        self.model: tf.keras.Model = tf.keras.models.load_model(model_path)
        self.preprocessor = load_preprocessor(prep_path)
        self.feature_names = extract_feature_names(self.preprocessor)
        self.report: dict[str, Any] = (
            json.loads(report_path.read_text(encoding="utf-8"))
            if report_path.exists()
            else {}
        )
        self.threshold = float(self.report.get("decision_threshold", 0.35))

    def score_dataframe(
        self, df: pd.DataFrame, include_attributions: bool = False, top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Score a DataFrame of account snapshots with TensorFlow and optional gradient drivers."""
        if df.empty:
            return []

        input_cols = get_feature_columns()
        x_df = df[input_cols].copy()
        x_scaled = self.preprocessor.transform(x_df).astype(np.float32)

        preds = self.model(tf.convert_to_tensor(x_scaled), training=False)
        churn_probs = preds["churn_prob"].numpy().reshape(-1)
        nrr_deltas = preds["nrr_delta_pct"].numpy().reshape(-1)

        attributions: list[list[dict[str, Any]]] = (
            compute_input_attributions(self.model, x_scaled, self.feature_names, top_k=top_k)
            if include_attributions
            else [[] for _ in range(len(df))]
        )

        results: list[dict[str, Any]] = []
        for idx, row in enumerate(df.itertuples(index=False)):
            prob = float(np.clip(churn_probs[idx], 0.0, 1.0))
            nrr_pct = float(np.round(nrr_deltas[idx], 2))
            arr = float(getattr(row, "current_arr_usd", 0.0))
            arr_at_risk = round(arr * prob, 2)

            if prob >= max(0.55, self.threshold + 0.15):
                risk_tier = "Critical"
            elif prob >= self.threshold:
                risk_tier = "High"
            elif prob >= 0.18:
                risk_tier = "Moderate"
            else:
                risk_tier = "Low"

            drivers: list[dict[str, Any]] = []
            for item in attributions[idx]:
                raw_col, label = _humanize_feature_name(item["feature"])
                raw_val = getattr(row, raw_col, None)
                if isinstance(raw_val, float) and np.isnan(raw_val):
                    raw_val = None
                drivers.append(
                    {
                        "feature": raw_col,
                        "label": label,
                        "value": round(float(raw_val), 3) if isinstance(raw_val, (int, float)) else raw_val,
                        "impact_score": item["impact_score"],
                        "direction": item["direction"],
                    }
                )

            results.append(
                {
                    "account_id": str(getattr(row, "account_id", "")),
                    "churn_prob": round(prob, 4),
                    "risk_tier": risk_tier,
                    "predicted_nrr_delta_pct": nrr_pct,
                    "arr_at_risk_usd": arr_at_risk,
                    "projected_arr_90d_usd": round(arr * (1.0 + nrr_pct / 100.0), 2),
                    "top_drivers": drivers,
                }
            )
        return results


@lru_cache(maxsize=1)
def get_predictor(settings: Settings | None = None) -> RevGuardPredictor:
    """Return cached singleton predictor for API serving."""
    cfg = settings or get_settings()
    return RevGuardPredictor(cfg.model_dir)
