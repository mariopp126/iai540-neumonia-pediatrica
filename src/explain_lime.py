"""Fase 4 — Interpretabilidad local reproducible con LIME y auditoría de shortcut learning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from lime import lime_image
from PIL import Image
from skimage.segmentation import mark_boundaries, slic

from src.config import CFG, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.data_pipeline import preprocess_image_numpy, tf_compatible_resize

TEAL = "#006E6D"
NAVY = "#0D3B5E"
CRIMSON = "#A63232"
AMBER = "#C97A2B"


def _select_clinical_cases(pred_df: pd.DataFrame) -> Dict[str, List[pd.Series]]:
    """
    Selecciona casos reales del conjunto test (con umbral clínico aplicado):
    - 2 TP (1 BACTERIA y 1 VIRUS)
    - 2 TN (NORMAL)
    - 2 FN (críticos — si hay menos de 2, usa los disponibles)
    - 2 FP (NORMAL erróneamente marcados)
    """
    tp_b = pred_df[(pred_df["label"] == 1) & (pred_df["pred_clinical"] == 1) & (pred_df["subtype"] == "BACTERIA")]
    tp_v = pred_df[(pred_df["label"] == 1) & (pred_df["pred_clinical"] == 1) & (pred_df["subtype"] == "VIRUS")]
    tn = pred_df[(pred_df["label"] == 0) & (pred_df["pred_clinical"] == 0)]
    fn = pred_df[(pred_df["label"] == 1) & (pred_df["pred_clinical"] == 0)]
    fp = pred_df[(pred_df["label"] == 0) & (pred_df["pred_clinical"] == 1)]

    correct_cases: List[pd.Series] = []
    if len(tp_b) > 0:
        correct_cases.append(tp_b.sort_values("prob_pneumonia", ascending=False).iloc[0])
    if len(tp_v) > 0:
        correct_cases.append(tp_v.sort_values("prob_pneumonia", ascending=False).iloc[0])
    for _, row in tn.sort_values("prob_pneumonia", ascending=True).head(2).iterrows():
        correct_cases.append(row)

    error_cases: List[pd.Series] = []
    # Priorizar FN (los casos de mayor riesgo clínico)
    for _, row in fn.sort_values("prob_pneumonia", ascending=True).head(2).iterrows():
        error_cases.append(row)
    for _, row in fp.sort_values("prob_pneumonia", ascending=False).head(2).iterrows():
        error_cases.append(row)

    return {"correct": correct_cases, "errors": error_cases}


def _border_vs_center_ratio(mask_positive: np.ndarray, margin_frac: float = 0.15) -> Dict[str, float]:
    """
    Heurística cuantitativa para auditar posibles atajos (shortcut learning):
    calcula qué porcentaje del área positiva atribuida por LIME cae en la banda periférica
    (bordes/esquinas/marcadores L-R) frente a la zona central (campo pulmonar aproximado).
    """
    h, w = mask_positive.shape
    mh, mw = int(h * margin_frac), int(w * margin_frac)
    total_pos = int(mask_positive.sum())
    if total_pos == 0:
        return {"positive_pixels": 0, "border_pct": 0.0, "center_pct": 0.0}

    center_mask = np.zeros_like(mask_positive, dtype=bool)
    center_mask[mh : h - mh, mw : w - mw] = True
    pos_bool = mask_positive.astype(bool)
    in_center = int((pos_bool & center_mask).sum())
    in_border = total_pos - in_center
    return {
        "positive_pixels": total_pos,
        "border_pct": round(100.0 * in_border / total_pos, 2),
        "center_pct": round(100.0 * in_center / total_pos, 2),
    }


def _explain_single_case(
    explainer: lime_image.LimeImageExplainer,
    model: tf.keras.Model,
    arch: str,
    filepath: str,
    num_samples: int,
) -> Dict:
    with Image.open(filepath) as im:
        img_full = np.asarray(im.convert("RGB"), dtype=np.uint8)
    # Redimensionado idéntico a tf.image.resize (tf.data): float32 en rango [0, 255]
    img_proc = tf_compatible_resize(img_full, CFG.image_size)

    def predict_fn(images: np.ndarray) -> np.ndarray:
        batch = preprocess_image_numpy(images, arch)
        probs = model.predict(batch, verbose=0).reshape(-1)
        return np.stack([1.0 - probs, probs], axis=1)

    def seg_fn(img: np.ndarray) -> np.ndarray:
        # SLIC sobre escala [0, 1] (equivalente al comportamiento con uint8 -> float de skimage)
        return slic(np.clip(img, 0.0, 255.0) / 255.0, n_segments=60, compactness=10, sigma=1, start_label=0)

    explanation = explainer.explain_instance(
        img_proc,
        classifier_fn=predict_fn,
        top_labels=2,
        hide_color=0,
        num_samples=num_samples,
        segmentation_fn=seg_fn,
        random_seed=CFG.seed,
    )

    # Siempre explicar respecto a la clase PNEUMONIA (índice 1)
    temp_pos, mask_pos = explanation.get_image_and_mask(
        label=1, positive_only=True, num_features=CFG.lime_num_features, hide_rest=False
    )
    temp_both, mask_both = explanation.get_image_and_mask(
        label=1, positive_only=False, num_features=CFG.lime_num_features, hide_rest=False
    )
    ratio = _border_vs_center_ratio(mask_pos > 0)
    return {
        "img_rgb": img_proc / 255.0,  # para visualización imshow en rango [0, 1]
        "overlay_pos": mark_boundaries(temp_pos / 255.0, mask_pos, color=(0.1, 0.85, 0.35)),
        "overlay_both": mark_boundaries(temp_both / 255.0, mask_both, color=(1.0, 0.8, 0.0)),
        "mask_pos_ratio": ratio,
    }


def _plot_lime_panel(cases_results: List[Dict], title: str, out_path: Path) -> None:
    n = len(cases_results)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(12.0, 3.6 * n), dpi=300)
    fig.patch.set_facecolor("white")
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, item in enumerate(cases_results):
        row = item["row"]
        exp = item["exp"]
        border_pct = exp["mask_pos_ratio"]["border_pct"]
        tag = item["case_tag"]

        axes[i, 0].imshow(exp["img_rgb"])
        axes[i, 0].set_title(
            f"{tag} | Real: {row['subtype']}\n{row['filename']} (p={row['prob_pneumonia']:.3f})",
            fontsize=9.2, fontweight="bold", color=NAVY,
        )
        axes[i, 1].imshow(exp["overlay_pos"])
        axes[i, 1].set_title(
            f"LIME — Evidencia a favor PNEUMONIA\n(Borde: {border_pct:.1f}% | Centro: {100-border_pct:.1f}%)",
            fontsize=8.8, color=TEAL,
        )
        axes[i, 2].imshow(exp["overlay_both"])
        axes[i, 2].set_title("LIME — Contribución Pos./Neg. (top-8)", fontsize=8.8, color=AMBER)
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.suptitle(title, fontsize=12.5, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_lime_audit(num_samples: int = CFG.lime_num_samples) -> Dict:
    eval_path = METRICS_DIR / "evaluation_results.json"
    if not eval_path.exists():
        raise FileNotFoundError("Ejecuta primero src/evaluate.py para seleccionar el modelo ganador.")
    eval_res = json.loads(eval_path.read_text(encoding="utf-8"))
    winner_arch = eval_res["winner"]["architecture"]
    ckpt = MODELS_DIR / f"{winner_arch}_stage2_best.keras"
    pred_df = pd.read_csv(METRICS_DIR / f"predictions_test_{winner_arch}_stage2.csv")

    model = tf.keras.models.load_model(ckpt)
    explainer = lime_image.LimeImageExplainer(random_state=CFG.seed)
    cases = _select_clinical_cases(pred_df)

    audit_log: Dict = {
        "architecture": winner_arch,
        "lime_num_samples": num_samples,
        "lime_num_features": CFG.lime_num_features,
        "slic_n_segments": 60,
        "seed": CFG.seed,
        "correct_cases": [],
        "error_cases": [],
    }

    correct_res = []
    for row in cases["correct"]:
        tag = f"TP ({row['subtype']})" if row["label"] == 1 else "TN (NORMAL)"
        exp = _explain_single_case(explainer, model, winner_arch, row["filepath"], num_samples)
        correct_res.append({"case_tag": tag, "row": row, "exp": exp})
        audit_log["correct_cases"].append({
            "case_tag": tag,
            "filename": row["filename"],
            "true_subtype": row["subtype"],
            "prob_pneumonia": float(row["prob_pneumonia"]),
            "spatial_audit": exp["mask_pos_ratio"],
        })

    error_res = []
    for row in cases["errors"]:
        tag = "FN (CRÍTICO)" if row["label"] == 1 else "FP (NORMAL)"
        exp = _explain_single_case(explainer, model, winner_arch, row["filepath"], num_samples)
        error_res.append({"case_tag": tag, "row": row, "exp": exp})
        audit_log["error_cases"].append({
            "case_tag": tag,
            "filename": row["filename"],
            "true_subtype": row["subtype"],
            "prob_pneumonia": float(row["prob_pneumonia"]),
            "spatial_audit": exp["mask_pos_ratio"],
        })

    _plot_lime_panel(
        correct_res,
        f"Explicaciones LIME ({winner_arch.upper()}) — Aciertos Clínicos: TP (Bacteriana/Viral) y TN",
        FIGURES_DIR / "fig07_lime_verdaderos_positivos_y_negativos.png",
    )
    _plot_lime_panel(
        error_res,
        f"Explicaciones LIME ({winner_arch.upper()}) — Análisis de Errores: Falsos Negativos y Falsos Positivos",
        FIGURES_DIR / "fig08_lime_falsos_negativos_y_falsos_positivos.png",
    )

    (METRICS_DIR / "lime_audit.json").write_text(
        json.dumps(audit_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[LIME] Casos explicados: {len(correct_res)} aciertos + {len(error_res)} errores.")
    return audit_log


if __name__ == "__main__":
    run_lime_audit()
