"""TensorFlow / Keras 3 Multi-Task Wide & Deep Residual Network for Churn & NRR Prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf


def build_wide_and_deep_multitask_model(
    input_dim: int,
    l2_reg: float = 1e-4,
    dropout_rate: float = 0.25,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a Wide & Deep Residual MLP predicting both 60-day churn probability and 90-day NRR delta."""
    inputs = tf.keras.Input(shape=(input_dim,), dtype=tf.float32, name="features")
    reg = tf.keras.regularizers.L2(l2_reg)

    # Wide linear skip path captures direct additive feature signals
    wide_churn_logit = tf.keras.layers.Dense(
        1, kernel_regularizer=reg, name="wide_churn_logit"
    )(inputs)
    wide_nrr_linear = tf.keras.layers.Dense(
        1, kernel_regularizer=reg, name="wide_nrr_linear"
    )(inputs)

    # Deep residual tabular tower captures non-linear cross-feature interactions
    h = tf.keras.layers.Dense(96, kernel_regularizer=reg, use_bias=False, name="stem_dense")(inputs)
    h = tf.keras.layers.BatchNormalization(name="stem_bn")(h)
    h = tf.keras.layers.Activation("swish", name="stem_act")(h)
    h = tf.keras.layers.Dropout(dropout_rate, name="stem_drop")(h)

    # Residual block
    res = tf.keras.layers.Dense(96, kernel_regularizer=reg, use_bias=False, name="res1_dense1")(h)
    res = tf.keras.layers.BatchNormalization(name="res1_bn1")(res)
    res = tf.keras.layers.Activation("swish", name="res1_act1")(res)
    res = tf.keras.layers.Dropout(dropout_rate, name="res1_drop")(res)
    res = tf.keras.layers.Dense(96, kernel_regularizer=reg, use_bias=False, name="res1_dense2")(res)
    res = tf.keras.layers.BatchNormalization(name="res1_bn2")(res)
    h = tf.keras.layers.Add(name="res1_add")([h, res])
    h = tf.keras.layers.Activation("swish", name="res1_out_act")(h)

    # Shared bottleneck representation
    shared = tf.keras.layers.Dense(48, kernel_regularizer=reg, use_bias=False, name="shared_dense")(h)
    shared = tf.keras.layers.BatchNormalization(name="shared_bn")(shared)
    shared = tf.keras.layers.Activation("swish", name="shared_act")(shared)
    shared = tf.keras.layers.Dropout(dropout_rate * 0.8, name="shared_drop")(shared)

    # Head 1: Binary churn probability (Wide + Deep logits -> sigmoid)
    deep_churn_logit = tf.keras.layers.Dense(1, kernel_regularizer=reg, name="deep_churn_logit")(shared)
    churn_logit = tf.keras.layers.Add(name="combined_churn_logit")([wide_churn_logit, deep_churn_logit])
    churn_prob = tf.keras.layers.Activation("sigmoid", name="churn_prob")(churn_logit)

    # Head 2: Continuous 90-day NRR delta (%)
    deep_nrr = tf.keras.layers.Dense(24, activation="swish", kernel_regularizer=reg, name="nrr_hidden")(shared)
    deep_nrr_out = tf.keras.layers.Dense(1, kernel_regularizer=reg, name="deep_nrr_out")(deep_nrr)
    nrr_delta_pct = tf.keras.layers.Add(name="nrr_delta_pct")([wide_nrr_linear, deep_nrr_out])

    model = tf.keras.Model(
        inputs=inputs,
        outputs={"churn_prob": churn_prob, "nrr_delta_pct": nrr_delta_pct},
        name="revguard_wide_deep_multitask",
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss={
            "churn_prob": tf.keras.losses.BinaryCrossentropy(),
            "nrr_delta_pct": tf.keras.losses.Huber(delta=5.0),
        },
        loss_weights={"churn_prob": 1.0, "nrr_delta_pct": 0.015},
        metrics={
            "churn_prob": [
                tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                tf.keras.metrics.AUC(curve="ROC", name="roc_auc"),
            ],
            "nrr_delta_pct": [
                tf.keras.metrics.MeanAbsoluteError(name="mae"),
            ],
        },
    )
    return model


def compute_input_attributions(
    model: tf.keras.Model,
    x_scaled: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> list[list[dict[str, Any]]]:
    """Compute signed gradient x input feature attributions for churn risk per sample."""
    x_tensor = tf.convert_to_tensor(x_scaled, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_tensor)
        outputs = model(x_tensor, training=False)
        probs = outputs["churn_prob"]
        # Logit-space sensitivity stays informative even near 0 or 1 probabilities
        eps = 1e-6
        clipped = tf.clip_by_value(probs, eps, 1.0 - eps)
        logits = tf.math.log(clipped / (1.0 - clipped))
        target_sum = tf.reduce_sum(logits)

    grads = tape.gradient(target_sum, x_tensor).numpy()
    contrib_matrix = grads * x_scaled

    results: list[list[dict[str, Any]]] = []
    for row_idx in range(contrib_matrix.shape[0]):
        row_contribs = contrib_matrix[row_idx]
        order = np.argsort(np.abs(row_contribs))[::-1][:top_k]
        row_items: list[dict[str, Any]] = []
        for col_idx in order:
            val = float(row_contribs[col_idx])
            row_items.append(
                {
                    "feature": feature_names[col_idx],
                    "impact_score": round(val, 4),
                    "direction": "increases_risk" if val > 0 else "reduces_risk",
                }
            )
        results.append(row_items)
    return results
