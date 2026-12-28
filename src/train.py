"""Fase 2 — Entrenamiento reproducible en 2 etapas (Feature Extraction + Fine-Tuning)."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    CFG,
    FIGURES_DIR,
    LOGS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    set_global_seed,
)
from src.data_pipeline import load_split_manifest, make_tf_dataset
from src.models import (
    build_cnn_model,
    compile_model,
    count_parameters,
    unfreeze_top_layers_for_finetuning,
)

TEAL = "#006E6D"
NAVY = "#0D3B5E"
AMBER = "#C97A2B"
CRIMSON = "#A63232"


def _select_batch_size() -> tuple[int, bool]:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        return CFG.batch_size_gpu, True
    return CFG.batch_size_cpu, False


def _make_callbacks(ckpt_path: Path, csv_path: Path, tb_dir: Path, patience_es: int):
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor=CFG.monitor_metric,
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=CFG.monitor_metric,
            mode="max",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=CFG.reduce_lr_patience,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(csv_path), append=False),
    ]
    try:
        import importlib.util
        if importlib.util.find_spec("tensorboard") is not None:
            cbs.append(tf.keras.callbacks.TensorBoard(log_dir=str(tb_dir), histogram_freq=0))
    except Exception:
        pass
    return cbs


def train_architecture(
    architecture: str,
    df_manifest: pd.DataFrame,
    class_weight: Dict[int, float],
    stage1_epochs: int = CFG.stage1_epochs,
    stage2_epochs: int = CFG.stage2_epochs,
    batch_size: int | None = None,
) -> Dict:
    """Entrena un modelo (Stage 1 y Stage 2) y guarda checkpoints, CSV logs y tiempos."""
    set_global_seed(CFG.seed)
    auto_bs, has_gpu = _select_batch_size()
    bs = batch_size or auto_bs

    print(f"\n{'='*72}")
    print(f"[TRAIN] Arquitectura: {architecture.upper()} | GPU={has_gpu} | batch_size={bs}")
    print(f"{'='*72}")

    train_ds = make_tf_dataset(df_manifest, "train", architecture, bs, shuffle=True, augment=True)
    val_ds = make_tf_dataset(df_manifest, "val", architecture, bs, shuffle=False, augment=False)

    model, base_model = build_cnn_model(architecture, seed=CFG.seed)

    # ---------- ETAPA 1: Extracción de características ----------
    compile_model(model, learning_rate=CFG.stage1_lr)
    params_s1 = count_parameters(model)
    ckpt_s1 = MODELS_DIR / f"{architecture}_stage1_best.keras"
    csv_s1 = LOGS_DIR / f"{architecture}_stage1_history.csv"
    tb_s1 = LOGS_DIR / "tensorboard" / f"{architecture}_stage1"

    t0 = time.perf_counter()
    hist_s1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=class_weight,
        callbacks=_make_callbacks(ckpt_s1, csv_s1, tb_s1, CFG.early_stopping_patience_s1),
        verbose=1,
    )
    time_s1 = time.perf_counter() - t0
    best_ep_s1 = int(np.argmax(hist_s1.history[CFG.monitor_metric]) + 1)

    # ---------- ETAPA 2: Fine-Tuning ----------
    # Cargar el mejor estado de Stage 1 antes de descongelar
    if ckpt_s1.exists():
        model = tf.keras.models.load_model(ckpt_s1)
        # Re-obtener referencia al submodelo base
        base_model = next(
            l for l in model.layers if isinstance(l, tf.keras.Model)
        )

    unfreeze_info = unfreeze_top_layers_for_finetuning(
        base_model, unfreeze_ratio=CFG.fine_tune_unfreeze_ratio
    )
    compile_model(model, learning_rate=CFG.stage2_lr)
    params_s2 = count_parameters(model)

    ckpt_s2 = MODELS_DIR / f"{architecture}_stage2_best.keras"
    csv_s2 = LOGS_DIR / f"{architecture}_stage2_history.csv"
    tb_s2 = LOGS_DIR / "tensorboard" / f"{architecture}_stage2"

    t1 = time.perf_counter()
    hist_s2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        class_weight=class_weight,
        callbacks=_make_callbacks(ckpt_s2, csv_s2, tb_s2, CFG.early_stopping_patience_s2),
        verbose=1,
    )
    time_s2 = time.perf_counter() - t1
    best_ep_s2 = int(np.argmax(hist_s2.history[CFG.monitor_metric]) + 1)

    # Calcular energía estimada del entrenamiento (fórmula documentada)
    total_time_s = time_s1 + time_s2
    tdp_w = CFG.gpu_t4_tdp_watts_assumed if has_gpu else CFG.cpu_tdp_watts_assumed
    kwh_est = (tdp_w * (total_time_s / 3600.0) * CFG.pue_assumed) / 1000.0
    co2_g_est = kwh_est * CFG.grid_co2_g_per_kwh_assumed

    summary = {
        "architecture": architecture,
        "has_gpu": has_gpu,
        "batch_size": bs,
        "stage1": {
            "epochs_run": len(hist_s1.history["loss"]),
            "best_epoch": best_ep_s1,
            "best_val_auc": round(float(max(hist_s1.history["val_auc"])), 6),
            "best_val_loss": round(float(min(hist_s1.history["val_loss"])), 6),
            "training_seconds": round(time_s1, 2),
            "params": params_s1,
            "checkpoint": str(ckpt_s1),
            "history_csv": str(csv_s1),
        },
        "stage2": {
            "epochs_run": len(hist_s2.history["loss"]),
            "best_epoch": best_ep_s2,
            "best_val_auc": round(float(max(hist_s2.history["val_auc"])), 6),
            "best_val_loss": round(float(min(hist_s2.history["val_loss"])), 6),
            "training_seconds": round(time_s2, 2),
            "params": params_s2,
            "unfreeze_info": unfreeze_info,
            "checkpoint": str(ckpt_s2),
            "history_csv": str(csv_s2),
        },
        "total_training_seconds": round(total_time_s, 2),
        "estimated_training_energy_kwh": round(kwh_est, 6),
        "estimated_training_co2_g": round(co2_g_est, 3),
        "energy_assumptions": {
            "tdp_watts_assumed": tdp_w,
            "pue_assumed": CFG.pue_assumed,
            "grid_co2_g_per_kwh_assumed": CFG.grid_co2_g_per_kwh_assumed,
            "note": "Estimación analítica basada en TDP nominal; no es medición directa por hardware.",
        },
    }

    (METRICS_DIR / f"training_summary_{architecture}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    del model, base_model, hist_s1, hist_s2, train_ds, val_ds
    tf.keras.backend.clear_session()
    gc.collect()
    return summary


def plot_fig03_training_curves(out_path: Path | None = None) -> None:
    """Genera fig03 comparando Stage 1 + Stage 2 de DenseNet121 y EfficientNetB0."""
    out = out_path or (FIGURES_DIR / "fig03_curvas_entrenamiento_comparativas.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)
    fig.patch.set_facecolor("white")

    metrics_cfg = [
        ("loss", "Pérdida (Binary Crossentropy)", axes[0, 0]),
        ("accuracy", "Exactitud (Accuracy)", axes[0, 1]),
        ("auc", "ROC-AUC", axes[1, 0]),
        ("recall", "Sensibilidad (Recall — PNEUMONIA)", axes[1, 1]),
    ]

    style_map = {
        "densenet121": (NAVY, "DenseNet121"),
        "efficientnetb0": (TEAL, "EfficientNetB0"),
    }

    for arch, (color, label) in style_map.items():
        c1 = LOGS_DIR / f"{arch}_stage1_history.csv"
        c2 = LOGS_DIR / f"{arch}_stage2_history.csv"
        if not (c1.exists() and c2.exists()):
            continue
        h1 = pd.read_csv(c1)
        h2 = pd.read_csv(c2)
        s1_len = len(h1)
        df_all = pd.concat([h1, h2], ignore_index=True)
        epochs = np.arange(1, len(df_all) + 1)

        summary_p = METRICS_DIR / f"training_summary_{arch}.json"
        best_global_ep = None
        if summary_p.exists():
            summ = json.loads(summary_p.read_text(encoding="utf-8"))
            best_global_ep = s1_len + summ["stage2"]["best_epoch"]

        for key, title, ax in metrics_cfg:
            ax.plot(epochs, df_all[key], color=color, linestyle="--", alpha=0.65, linewidth=1.6,
                    label=f"{label} — train")
            ax.plot(epochs, df_all[f"val_{key}"], color=color, linestyle="-", linewidth=2.2,
                    label=f"{label} — val")
            ax.axvline(s1_len + 0.5, color=AMBER if arch == "efficientnetb0" else CRIMSON,
                       linestyle=":", alpha=0.55, linewidth=1.2)
            if best_global_ep is not None:
                ax.scatter([best_global_ep], [df_all[f"val_{key}"].iloc[best_global_ep - 1]],
                           color=color, edgecolor="white", s=55, zorder=5)
            ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY)
            ax.set_xlabel("Época acumulada (Etapa 1 → Etapa 2)", fontsize=9.5)
            ax.grid(alpha=0.25, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    axes[0, 0].legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.5, loc="upper right")
    plt.suptitle(
        "Dinámica de Entrenamiento en Dos Etapas: DenseNet121 vs. EfficientNetB0\n"
        "(Líneas verticales: transición Stage 1 → Stage 2 | Puntos: mejor epoch Stage 2 por val_auc)",
        fontsize=12.5, fontweight="bold", color=NAVY, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_all_training(
    stage1_epochs: int = CFG.stage1_epochs,
    stage2_epochs: int = CFG.stage2_epochs,
    batch_size: int | None = None,
    archs: list[str] | None = None,
) -> Dict:
    df_manifest = load_split_manifest()
    split_sum = json.loads((METRICS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    cw = {int(k): float(v) for k, v in split_sum["class_weights_balanced"].items()}

    results = {}
    summary_all_path = METRICS_DIR / "training_summary_all.json"
    if summary_all_path.exists():
        results = json.loads(summary_all_path.read_text(encoding="utf-8"))

    target_archs = archs or list(CFG.architectures)
    for arch in target_archs:
        results[arch] = train_architecture(arch, df_manifest, cw, stage1_epochs, stage2_epochs, batch_size=batch_size)
        summary_all_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    plot_fig03_training_curves()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=CFG.stage1_epochs)
    parser.add_argument("--stage2-epochs", type=int, default=CFG.stage2_epochs)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--arch", type=str, nargs="*", default=None)
    args = parser.parse_args()
    run_all_training(
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        archs=args.arch,
    )
