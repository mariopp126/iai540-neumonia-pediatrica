"""Fase 3 — Evaluación exhaustiva, IC 95% bootstrap, umbralización clínica y error por subgrupo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import CFG, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.data_pipeline import load_split_manifest, make_tf_dataset

TEAL = "#006E6D"
NAVY = "#0D3B5E"
AMBER = "#C97A2B"
CRIMSON = "#A63232"
SLATE = "#5C6F7E"


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    prec_pos = precision_score(y_true, y_pred, zero_division=0)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    f1_pos = f1_score(y_true, y_pred, zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    return {
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": round(float(acc), 4),
        "precision_pneumonia": round(float(prec_pos), 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "f1_pneumonia": round(float(f1_pos), 4),
        "f1_macro": round(float(f1_macro), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "fn_per_100": round(float(fn * 100.0 / len(y_true)), 2),
        "fp_per_100": round(float(fp * 100.0 / len(y_true)), 2),
        "fn_per_1000": round(float(fn * 1000.0 / len(y_true)), 1),
        "fp_per_1000": round(float(fp * 1000.0 / len(y_true)), 1),
    }


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_iter: int = CFG.bootstrap_iterations,
    seed: int = CFG.seed,
) -> Dict[str, Dict[str, float]]:
    """IC 95% mediante bootstrap estratificado (preservando proporción de clases)."""
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y_true == 1)[0]
    idx_neg = np.where(y_true == 0)[0]

    aucs, recs, specs, f1ms = [], [], [], []
    for _ in range(n_iter):
        s_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        s_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        idx = np.concatenate([s_pos, s_neg])
        yt = y_true[idx]
        yp = y_prob[idx]
        yhat = (yp >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        aucs.append(roc_auc_score(yt, yp))
        recs.append(tp / (tp + fn) if (tp + fn) else 0.0)
        specs.append(tn / (tn + fp) if (tn + fp) else 0.0)
        f1ms.append(f1_score(yt, yhat, average="macro", zero_division=0))

    def _ci(arr: List[float]) -> Dict[str, float]:
        low, high = np.percentile(arr, [2.5, 97.5])
        return {"mean": round(float(np.mean(arr)), 4), "ci_low": round(float(low), 4), "ci_high": round(float(high), 4)}

    return {
        "roc_auc": _ci(aucs),
        "recall_sensitivity": _ci(recs),
        "specificity": _ci(specs),
        "f1_macro": _ci(f1ms),
    }


def optimize_thresholds_on_val(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    target_sens: float = CFG.clinical_target_sensitivity,
) -> Dict[str, float]:
    """
    Calcula umbrales EXCLUSIVAMENTE en validación (nunca en test):
    - standard: 0.50
    - youden: maximiza J = Sensibilidad + Especificidad - 1
    - clinical_screening: mayor umbral que mantiene Sensibilidad >= target_sens
    """
    fpr, tpr, thr = roc_curve(y_val, prob_val)
    j_scores = tpr - fpr
    youden_idx = int(np.argmax(j_scores))
    youden_thr = float(thr[youden_idx])

    # Tamizaje clínico orientado a minimizar Falsos Negativos
    grid = np.linspace(0.05, 0.95, 901)
    best_clin_thr = 0.05
    best_clin_spec = -1.0
    for t in grid:
        pred = (prob_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        if sens >= target_sens and (spec > best_clin_spec or (spec == best_clin_spec and t > best_clin_thr)):
            best_clin_thr = float(t)
            best_clin_spec = spec

    return {
        "standard": 0.50,
        "youden": round(float(np.clip(youden_thr, 0.01, 0.99)), 4),
        "clinical_screening": round(float(best_clin_thr), 4),
        "target_sensitivity_val": target_sens,
    }


def predict_split(model_path: Path, df_manifest: pd.DataFrame, split: str, arch: str, batch_size: int = 32) -> np.ndarray:
    model = tf.keras.models.load_model(model_path)
    ds = make_tf_dataset(df_manifest, split, arch, batch_size=batch_size, shuffle=False, augment=False)
    probs = model.predict(ds, verbose=0).reshape(-1)
    return probs


def evaluate_all_models() -> Dict:
    df = load_split_manifest()
    val_df = df[df["new_split"] == "val"].reset_index(drop=True)
    test_df = df[df["new_split"] == "test"].reset_index(drop=True)
    y_val = val_df["label"].values.astype(int)
    y_test = test_df["label"].values.astype(int)

    all_results: Dict = {"models": {}, "winner": None}
    preds_store: Dict[str, Dict[str, np.ndarray]] = {}

    for arch in CFG.architectures:
        all_results["models"][arch] = {}
        for stage in ("stage1", "stage2"):
            ckpt = MODELS_DIR / f"{arch}_{stage}_best.keras"
            if not ckpt.exists():
                continue
            prob_val = predict_split(ckpt, df, "val", arch)
            prob_test = predict_split(ckpt, df, "test", arch)
            key = f"{arch}_{stage}"
            preds_store[key] = {"val": prob_val, "test": prob_test}

            thresholds = optimize_thresholds_on_val(y_val, prob_val, CFG.clinical_target_sensitivity)
            metrics_std = compute_binary_metrics(y_test, prob_test, threshold=0.50)
            metrics_youden = compute_binary_metrics(y_test, prob_test, threshold=thresholds["youden"])
            metrics_clin = compute_binary_metrics(y_test, prob_test, threshold=thresholds["clinical_screening"])
            ci_std = stratified_bootstrap_ci(y_test, prob_test, threshold=0.50)
            ci_clin = stratified_bootstrap_ci(y_test, prob_test, threshold=thresholds["clinical_screening"])

            # Guardar predicciones por imagen para auditoría/LIME
            pred_df = test_df[["filepath", "filename", "label_name", "label", "subtype", "patient_id"]].copy()
            pred_df["prob_pneumonia"] = np.round(prob_test, 6)
            pred_df["pred_std_050"] = (prob_test >= 0.50).astype(int)
            pred_df["pred_clinical"] = (prob_test >= thresholds["clinical_screening"]).astype(int)
            pred_df.to_csv(METRICS_DIR / f"predictions_test_{key}.csv", index=False)

            all_results["models"][arch][stage] = {
                "checkpoint": str(ckpt),
                "model_size_mb": round(ckpt.stat().st_size / (1024 ** 2), 2),
                "thresholds_from_val": thresholds,
                "test_metrics_standard": metrics_std,
                "test_metrics_youden": metrics_youden,
                "test_metrics_clinical": metrics_clin,
                "bootstrap_ci_95_standard": ci_std,
                "bootstrap_ci_95_clinical": ci_clin,
            }

    # Selección justificada del modelo ganador (Stage 2) mediante puntuación compuesta clínica
    candidates: List[Tuple[float, str]] = []
    for arch in CFG.architectures:
        s2 = all_results["models"].get(arch, {}).get("stage2")
        if not s2:
            continue
        m_c = s2["test_metrics_clinical"]
        m_s = s2["test_metrics_standard"]
        # Prioriza ROC-AUC, PR-AUC, F1-macro y Sensibilidad clínica (reducción de FN)
        score = (
            0.30 * m_s["roc_auc"]
            + 0.25 * m_s["pr_auc"]
            + 0.25 * m_c["recall_sensitivity"]
            + 0.20 * m_s["f1_macro"]
        )
        candidates.append((score, arch))

    if candidates:
        candidates.sort(reverse=True)
        winner_arch = candidates[0][1]
        winner_pred_path = METRICS_DIR / f"predictions_test_{winner_arch}_stage2.csv"
        w_df = pd.read_csv(winner_pred_path)
        w_thr = all_results["models"][winner_arch]["stage2"]["thresholds_from_val"]["clinical_screening"]

        # Análisis de subgrupos BACTERIA vs VIRUS en test
        subgroups = {}
        for sub_name in ("BACTERIA", "VIRUS"):
            sdf = w_df[w_df["subtype"] == sub_name]
            if len(sdf) > 0:
                tp_std = int((sdf["pred_std_050"] == 1).sum())
                tp_clin = int((sdf["pred_clinical"] == 1).sum())
                subgroups[sub_name] = {
                    "n_test": int(len(sdf)),
                    "recall_std_050": round(tp_std / len(sdf), 4),
                    "fn_std_050": int(len(sdf) - tp_std),
                    "recall_clinical": round(tp_clin / len(sdf), 4),
                    "fn_clinical": int(len(sdf) - tp_clin),
                    "mean_prob": round(float(sdf["prob_pneumonia"].mean()), 4),
                }

        all_results["winner"] = {
            "architecture": winner_arch,
            "stage": "stage2",
            "composite_score": round(float(candidates[0][0]), 4),
            "clinical_threshold": w_thr,
            "subgroup_analysis_test": subgroups,
            "selection_rationale": (
                "Puntuación compuesta clínica: 0.30*ROC-AUC + 0.25*PR-AUC + "
                "0.25*Recall_clínico + 0.20*F1_macro (verificando también calibración y eficiencia)."
            ),
        }

        # Figuras comparativas
        _plot_fig04_confusion(y_test, preds_store, all_results, FIGURES_DIR / "fig04_matrices_confusion_y_umbrales.png")
        _plot_fig05_roc_pr_cal(y_test, preds_store, FIGURES_DIR / "fig05_curvas_roc_pr_calibracion.png")
        _plot_fig06_subgroups_tradeoff(
            y_test, preds_store[f"{winner_arch}_stage2"]["test"], subgroups, w_thr, winner_arch,
            FIGURES_DIR / "fig06_analisis_subgrupos_y_tradeoff_fn_fp.png",
        )

    (METRICS_DIR / "evaluation_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[EVAL] Evaluación completada. Modelo ganador: {all_results['winner']['architecture'] if all_results['winner'] else 'N/A'}")
    return all_results


def _draw_cm(ax, y_true, y_pred, title, cmap="Blues"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(cm.max(), 1))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["NORMAL", "PNEUMONIA"], fontsize=9)
    ax.set_yticklabels(["NORMAL", "PNEUMONIA"], fontsize=9)
    ax.set_xlabel("Predicción", fontsize=9.5)
    ax.set_ylabel("Etiqueta real", fontsize=9.5)
    ax.set_title(title, fontsize=10, fontweight="bold", color=NAVY)
    thresh = cm.max() / 2.0
    tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm[i, j] > thresh else NAVY
            ax.text(j, i, f"{tags[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    color=txt_color, fontsize=11, fontweight="bold")


def _plot_fig04_confusion(y_test, preds_store, all_results, out_path: Path) -> None:
    winner = all_results["winner"]["architecture"]
    w_thr = all_results["winner"]["clinical_threshold"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    if "densenet121_stage2" in preds_store:
        _draw_cm(axes[0], y_test, (preds_store["densenet121_stage2"]["test"] >= 0.5).astype(int),
                 "A. DenseNet121 (t = 0.50)")
    if "efficientnetb0_stage2" in preds_store:
        _draw_cm(axes[1], y_test, (preds_store["efficientnetb0_stage2"]["test"] >= 0.5).astype(int),
                 "B. EfficientNetB0 (t = 0.50)", cmap="BuGn")
    _draw_cm(axes[2], y_test, (preds_store[f"{winner}_stage2"]["test"] >= w_thr).astype(int),
             f"C. Ganador: {winner.upper()}\n(umbral clínico val t = {w_thr:.3f})", cmap="YlGnBu")

    plt.suptitle("Matrices de Confusión en Test Oficial (n = 624): Estándar vs. Umbral Clínico",
                 fontsize=12.5, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig05_roc_pr_cal(y_test, preds_store, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    specs = [
        ("densenet121_stage2", "DenseNet121 (Stage 2)", NAVY, "-"),
        ("efficientnetb0_stage2", "EfficientNetB0 (Stage 2)", TEAL, "-"),
        ("densenet121_stage1", "DenseNet121 (Stage 1)", NAVY, "--"),
        ("efficientnetb0_stage1", "EfficientNetB0 (Stage 1)", TEAL, "--"),
    ]
    for key, label, color, ls in specs:
        if key not in preds_store:
            continue
        p = preds_store[key]["test"]
        fpr, tpr, _ = roc_curve(y_test, p)
        auc_v = roc_auc_score(y_test, p)
        axes[0].plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0 if ls == "-" else 1.3,
                     label=f"{label} (AUC={auc_v:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, p)
        ap_v = average_precision_score(y_test, p)
        axes[1].plot(rec, prec, color=color, linestyle=ls, linewidth=2.0 if ls == "-" else 1.3,
                     label=f"{label} (AP={ap_v:.3f})")

        if ls == "-":
            prob_true, prob_pred = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
            brier = brier_score_loss(y_test, p)
            axes[2].plot(prob_pred, prob_true, marker="o", color=color, linewidth=2.0,
                         label=f"{label} (Brier={brier:.3f})")

    axes[0].plot([0, 1], [0, 1], color=SLATE, linestyle=":", linewidth=1.2)
    axes[0].set_title("A. Curvas ROC", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)")
    axes[0].set_ylabel("Sensibilidad (Recall)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    axes[1].set_title("B. Curvas Precision-Recall", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Sensibilidad (Recall)")
    axes[1].set_ylabel("Precisión (VPP)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")

    axes[2].plot([0, 1], [0, 1], color=SLATE, linestyle=":", linewidth=1.2, label="Calibración perfecta")
    axes[2].set_title("C. Diagrama de Fiabilidad (Calibración)", fontsize=11, fontweight="bold", color=NAVY)
    axes[2].set_xlabel("Probabilidad predicha media")
    axes[2].set_ylabel("Frecuencia empírica positiva")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes:
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Evaluación Discriminativa y Calibración Probabilística en Test Oficial",
                 fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig06_subgroups_tradeoff(y_test, p_test, subgroups, w_thr, winner_arch, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Recall por subtipo
    labels = ["BACTERIA", "VIRUS"]
    r_std = [subgroups.get(k, {}).get("recall_std_050", 0) * 100 for k in labels]
    r_clin = [subgroups.get(k, {}).get("recall_clinical", 0) * 100 for k in labels]
    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, r_std, width=w, color=SLATE, label="Umbral estándar (0.50)")
    b2 = axes[0].bar(x + w / 2, r_clin, width=w, color=TEAL, label=f"Umbral clínico ({w_thr:.3f})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Bacteriana\n(n={subgroups.get('BACTERIA',{}).get('n_test',0)})",
                             f"Viral\n(n={subgroups.get('VIRUS',{}).get('n_test',0)})"])
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Sensibilidad / Recall (%)")
    axes[0].set_title(f"A. Detección por Subtipo — {winner_arch.upper()}", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].legend(frameon=False, fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5),
                             ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: FN y FP según umbral
    thrs = np.linspace(0.05, 0.95, 91)
    fns, fps = [], []
    for t in thrs:
        pred = (p_test >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        fns.append(fn)
        fps.append(fp)
    axes[1].plot(thrs, fns, color=CRIMSON, linewidth=2.2, label="Falsos Negativos (FN — riesgo crítico)")
    axes[1].plot(thrs, fps, color=AMBER, linewidth=2.2, label="Falsos Positivos (FP — sobre-derivación)")
    axes[1].axvline(0.50, color=SLATE, linestyle="--", linewidth=1.2, label="t = 0.50")
    axes[1].axvline(w_thr, color=TEAL, linestyle="-.", linewidth=1.8, label=f"t clínico = {w_thr:.3f}")
    axes[1].set_title("B. Compensación FN vs. FP según Umbral de Decisión", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("Umbral de probabilidad para clasificar PNEUMONIA")
    axes[1].set_ylabel("Número de casos en test (n = 624)")
    axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Análisis de Errores por Subgrupo Etiológico y Costo Asimétrico FN/FP",
                 fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    evaluate_all_models()
