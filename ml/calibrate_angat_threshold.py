"""Evaluate and calibrate classification threshold on Angat negative controls.

Replicates the exact StratifiedGroupKFold split from train_labeled_model.py,
evaluates the trained model artifact ml/data/models/angat_rf.joblib, sweeps
decision thresholds to enforce Angat FPR <= 2%, inspects top borderline/false
positive points, and compares validation metrics across thresholds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

# Ensure ml/ is on sys.path
ML_ROOT = Path(__file__).resolve().parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from feature_contract import MODEL_FEATURE_COLUMNS, validate_model_features


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # cm: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    return {
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    csv_path = ML_ROOT / "data" / "raw" / "training" / "labeled_features.csv"
    model_path = ML_ROOT / "data" / "models" / "angat_rf.joblib"

    print("=" * 80)
    print("TANAW MODEL CALIBRATION: ANGAT NEGATIVE CONTROL & THRESHOLD OPTIMIZATION")
    print("=" * 80)

    # 1. Load Data
    frame = pd.read_csv(csv_path)
    validate_model_features(frame)
    print(f"Loaded dataset: {csv_path} ({len(frame)} total rows)")

    # Replicate exact split logic from train_labeled_model.py
    training = frame[frame["dataset"] == "train"].copy()
    target = training["label"].astype(int)
    groups = training["clearing_id"].astype(str)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_indices, val_indices = next(
        splitter.split(training[MODEL_FEATURE_COLUMNS], target, groups)
    )

    val_frame = training.iloc[val_indices].copy()
    angat_frame = frame[frame["dataset"] == "test"].copy()

    print(f"Training split rows: {len(training) - len(val_frame)}")
    print(f"Held-out validation rows: {len(val_frame)} ({val_frame['clearing_id'].nunique()} groups)")
    print(f"Angat test negative rows: {len(angat_frame)}")

    # 2. Load trained model
    model = joblib.load(model_path)
    print(f"Loaded model artifact: {model_path}")

    # Predict probabilities
    val_probs = model.predict_proba(val_frame[MODEL_FEATURE_COLUMNS])[:, 1]
    val_labels = val_frame["label"].to_numpy().astype(int)

    angat_probs = model.predict_proba(angat_frame[MODEL_FEATURE_COLUMNS])[:, 1]
    angat_labels = angat_frame["label"].to_numpy().astype(int)

    # Verify baseline metrics
    m_baseline_50 = compute_metrics(val_labels, val_probs, 0.50)
    m_baseline_185 = compute_metrics(val_labels, val_probs, 0.185)

    angat_fp_50 = int((angat_probs >= 0.50).sum())
    angat_fp_185 = int((angat_probs >= 0.185).sum())

    print("\n--- BASELINE CHECKS ---")
    print(f"Threshold 0.500: Val Acc={m_baseline_50['accuracy']:.4f}, Prec={m_baseline_50['precision']:.4f}, Rec={m_baseline_50['recall']:.4f}, F1={m_baseline_50['f1']:.4f} | Angat FP={angat_fp_50}/101 ({angat_fp_50/101*100:.2f}%)")
    print(f"Threshold 0.185: Val Acc={m_baseline_185['accuracy']:.4f}, Prec={m_baseline_185['precision']:.4f}, Rec={m_baseline_185['recall']:.4f}, F1={m_baseline_185['f1']:.4f} | Angat FP={angat_fp_185}/101 ({angat_fp_185/101*100:.2f}%)")

    # 3. Threshold Sweep: 0.40 to 0.98, step size 0.01
    thresholds = np.arange(0.40, 0.9801, 0.01)
    sweep_results = []

    for th in thresholds:
        th_val = round(float(th), 3)
        val_m = compute_metrics(val_labels, val_probs, th_val)
        angat_fp = int((angat_probs >= th_val).sum())
        angat_fpr = angat_fp / len(angat_frame)
        sweep_results.append({
            "threshold": th_val,
            "angat_fp": angat_fp,
            "angat_fpr": angat_fpr,
            "val_acc": val_m["accuracy"],
            "val_prec": val_m["precision"],
            "val_rec": val_m["recall"],
            "val_f1": val_m["f1"],
            "tn": val_m["tn"],
            "fp": val_m["fp"],
            "fn": val_m["fn"],
            "tp": val_m["tp"],
        })

    sweep_df = pd.DataFrame(sweep_results)

    # Filter for Angat FPR <= 0.02 (<= 2 false positives out of 101)
    eligible = sweep_df[sweep_df["angat_fp"] <= 2]

    if eligible.empty:
        print("\nWARNING: No threshold in [0.40, 0.98] achieved <= 2 false positives!")
        best_candidate = sweep_df.sort_values(by=["angat_fp", "val_f1"], ascending=[True, False]).iloc[0]
        optimal_th = best_candidate["threshold"]
    else:
        # Among eligible (FP <= 2), choose threshold that maximizes validation F1
        # (which typically preserves the maximum recall while strictly meeting the FPR constraint)
        best_candidate = eligible.sort_values(by=["val_f1", "val_acc", "val_rec"], ascending=[False, False, False]).iloc[0]
        optimal_th = best_candidate["threshold"]

    opt_m = compute_metrics(val_labels, val_probs, optimal_th)
    opt_angat_fp = int((angat_probs >= optimal_th).sum())
    opt_angat_fpr = opt_angat_fp / len(angat_frame)

    print("\n" + "=" * 80)
    print(f"CALIBRATION RESULT: SELECTED THRESHOLD = {optimal_th:.3f}")
    print(f"Angat False Positives: {opt_angat_fp} / {len(angat_frame)} (FPR = {opt_angat_fpr*100:.2f}%)")
    print(f"Validation Accuracy:   {opt_m['accuracy']*100:.2f}% (Target: >= 80%)")
    print(f"Validation Precision:  {opt_m['precision']*100:.2f}%")
    print(f"Validation Recall:     {opt_m['recall']*100:.2f}%")
    print(f"Validation F1:         {opt_m['f1']*100:.2f}%")
    print(f"Validation Confusion Matrix (TN, FP, FN, TP): {opt_m['tn']}, {opt_m['fp']}, {opt_m['fn']}, {opt_m['tp']}")
    print("=" * 80)

    # 4. Markdown Comparison Table
    print("\n### Threshold Comparison Table\n")
    print("| Metric | Previous Tuned (0.185) | Default (0.500) | High-Precision Calibrated (" + f"{optimal_th:.3f}" + ") | Target Requirement |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    print(f"| **Decision Threshold** | 0.185 | 0.500 | **{optimal_th:.3f}** | - |")
    print(f"| **Angat False Positives** | {angat_fp_185} / 101 | {angat_fp_50} / 101 | **{opt_angat_fp} / 101** | $\\le 2$ / 101 |")
    print(f"| **Angat False Positive Rate (FPR)** | {angat_fp_185/101*100:.2f}% | {angat_fp_50/101*100:.2f}% | **{opt_angat_fpr*100:.2f}%** | $\\le 2.0\\%$ |")
    print(f"| **Validation Accuracy** | {m_baseline_185['accuracy']*100:.2f}% | {m_baseline_50['accuracy']*100:.2f}% | **{opt_m['accuracy']*100:.2f}%** | $\\ge 80.0\\%$ |")
    print(f"| **Clearing Precision** | {m_baseline_185['precision']*100:.2f}% | {m_baseline_50['precision']*100:.2f}% | **{opt_m['precision']*100:.2f}%** | High |")
    print(f"| **Clearing Recall** | {m_baseline_185['recall']*100:.2f}% | {m_baseline_50['recall']*100:.2f}% | **{opt_m['recall']*100:.2f}%** | Viable |")
    print(f"| **Clearing F1-Score** | {m_baseline_185['f1']*100:.2f}% | {m_baseline_50['f1']*100:.2f}% | **{opt_m['f1']*100:.2f}%** | Viable |")
    print(f"| **Val Confusion Matrix (TN / FP / FN / TP)** | {m_baseline_185['tn']} / {m_baseline_185['fp']} / {m_baseline_185['fn']} / {m_baseline_185['tp']} | {m_baseline_50['tn']} / {m_baseline_50['fp']} / {m_baseline_50['fn']} / {m_baseline_50['tp']} | **{opt_m['tn']} / {opt_m['fp']} / {opt_m['fn']} / {opt_m['tp']}** | - |")

    # 5. Inspect False Positives & Borderline Angat Points
    print("\n" + "=" * 80)
    print("TOP HIGHEST-PROBABILITY ANGAT NEGATIVE SAMPLES (BORDERLINE / FALSE POSITIVES)")
    print("=" * 80)

    angat_annotated = angat_frame.copy()
    angat_annotated["rf_probability"] = angat_probs
    top_angat = angat_annotated.sort_values(by="rf_probability", ascending=False).head(10)

    feature_cols = ["B2", "B3", "B4", "B8", "B11", "B12", "ndvi", "ndwi", "ndmi"]
    meta_cols = ["point_id", "latitude", "longitude", "notes", "rf_probability"]
    display_cols = meta_cols + feature_cols

    print(f"\nTop 10 Angat Negative Samples by RF Probability:\n")
    for rank, (orig_idx, row) in enumerate(top_angat.iterrows(), start=1):
        flagged_at_calibrated = row["rf_probability"] >= optimal_th
        status_tag = "[FALSE POSITIVE AT CALIBRATED]" if flagged_at_calibrated else "[SUPPRESSED AT CALIBRATED]"
        print(f"Rank {rank} {status_tag}:")
        print(f"  Row Index:   {orig_idx}")
        print(f"  Point ID:    {row.get('point_id', 'N/A')}")
        print(f"  Coordinates: Lat {row.get('latitude', 'N/A'):.6f}, Lon {row.get('longitude', 'N/A'):.6f}")
        print(f"  RF Prob:     {row['rf_probability']:.4f}")
        print(f"  Notes:       {row.get('notes', 'N/A')}")
        print(f"  Spectral:    NDVI={row['ndvi']:.4f}, NDWI={row['ndwi']:.4f}, NDMI={row['ndmi']:.4f}")
        print(f"  Bands:       B2(Blue)={row['B2']:.4f}, B3(Green)={row['B3']:.4f}, B4(Red)={row['B4']:.4f}, B8(NIR)={row['B8']:.4f}, B11(SWIR1)={row['B11']:.4f}, B12(SWIR2)={row['B12']:.4f}")
        print("-" * 60)

    # 6. Verdict
    acc_met = opt_m["accuracy"] >= 0.80
    fpr_met = opt_angat_fpr <= 0.02

    print("\n" + "=" * 80)
    print("DEFINITIVE SCIENTIFIC VERDICT")
    print("=" * 80)
    if fpr_met and acc_met:
        print("VERDICT: Threshold calibration alone SUCCEEDS in meeting both FPR <= 2% and Accuracy >= 80%.")
    elif fpr_met and not acc_met:
        print("VERDICT: Threshold calibration alone is INSUFFICIENT.")
        print(f"- Enforcing Angat FPR <= 2.0% achieved {opt_angat_fpr*100:.2f}% FPR at threshold {optimal_th:.3f}.")
        print(f"- However, validation accuracy drops to {opt_m['accuracy']*100:.2f}% (failing the >= 80% target),")
        print(f"  and clearing recall drops sharply from {m_baseline_50['recall']*100:.2f}% to {opt_m['recall']*100:.2f}%.")
        print("MATHEMATICAL & REMOTE SENSING EXPLANATION:")
        print("Because the model lacks Angat-specific hard negative training points (dirt roads, exposed rock, riverbeds, structures),")
        print("its decision boundary in the 9-dimensional spectral space cannot separate real clearings from static bare-ground features.")
        print("Raising the probability threshold to suppress false alarms merely truncates the probability distribution,")
        print("causing severe false negatives (missed real clearings). Therefore, retraining with genuine hard negative samples")
        print("and bi-temporal change features is mathematically and practically required.")
    else:
        print("VERDICT: Threshold calibration failed to meet the required FPR constraint.")
    print("=" * 80)


if __name__ == "__main__":
    main()
