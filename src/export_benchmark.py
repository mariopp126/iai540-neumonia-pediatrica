"""Fase 5 — Exportación ONNX, validación de paridad numérica, benchmark y diagramas."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import tensorflow as tf
import tf2onnx
from PIL import Image

from src.config import CFG, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.data_pipeline import preprocess_image_numpy, tf_compatible_resize

TEAL = "#006E6D"
NAVY = "#0D3B5E"
AMBER = "#C97A2B"
SLATE = "#5C6F7E"
LIGHT_BG = "#EEF5F5"


def _load_sample_images(pred_csv: Path, arch: str, max_n: int = 120) -> np.ndarray:
    df = pd.read_csv(pred_csv).head(max_n)
    imgs = []
    for fp in df["filepath"].values:
        with Image.open(fp) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        # Redimensionado idéntico a tf.data (tf.image.resize bilinear sin antialias)
        imgs.append(preprocess_image_numpy(tf_compatible_resize(rgb, CFG.image_size), arch))
    return np.stack(imgs, axis=0).astype(np.float32)


def export_keras_to_onnx(keras_path: Path, onnx_path: Path, opset: int = 17) -> Dict:
    """Exporta Keras -> ONNX con soporte robusto para Keras 2 y Keras 3 (fallback SavedModel)."""
    import shutil
    import subprocess
    import sys
    import tempfile

    model = tf.keras.models.load_model(keras_path)
    method_used = "from_keras"
    try:
        spec = (tf.TensorSpec((None, *CFG.image_size, CFG.channels), tf.float32, name="input_image"),)
        tf2onnx.convert.from_keras(model, input_signature=spec, opset=opset, output_path=str(onnx_path))
    except Exception as exc:
        print(f"[ONNX] from_keras falló ({type(exc).__name__}: {exc}); usando fallback SavedModel + tf2onnx CLI...")
        method_used = "saved_model_cli"
        tmp_dir = Path(tempfile.mkdtemp(prefix="iai540_savedmodel_"))
        try:
            sm_dir = tmp_dir / "model"
            if hasattr(model, "export"):
                model.export(str(sm_dir))
            else:
                tf.saved_model.save(model, str(sm_dir))
            subprocess.run(
                [
                    sys.executable, "-m", "tf2onnx.convert",
                    "--saved-model", str(sm_dir),
                    "--output", str(onnx_path),
                    "--opset", str(opset),
                ],
                check=True,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "keras_path": str(keras_path),
        "onnx_path": str(onnx_path),
        "opset": opset,
        "export_method": method_used,
        "keras_size_mb": round(keras_path.stat().st_size / (1024 ** 2), 2),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 2),
        "total_params": int(model.count_params()),
    }


def benchmark_parity_and_latency(
    keras_path: Path, onnx_path: Path, arch: str, sample_batch: np.ndarray, threshold: float
) -> Dict:
    # Paridad numérica Keras vs ONNX Runtime (CPU)
    keras_model = tf.keras.models.load_model(keras_path)
    k_probs = keras_model.predict(sample_batch, verbose=0).reshape(-1)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    o_probs = sess.run(None, {input_name: sample_batch})[0].reshape(-1)

    abs_diff = np.abs(k_probs - o_probs)
    label_agree = float(np.mean((k_probs >= threshold) == (o_probs >= threshold)))

    # Latencia unitaria (batch=1) sobre 50 iteraciones tras 5 de calentamiento
    n_runs = min(50, len(sample_batch))
    for i in range(5):
        _ = keras_model(sample_batch[i : i + 1], training=False)
        _ = sess.run(None, {input_name: sample_batch[i : i + 1]})

    k_times_ms, o_times_ms = [], []
    for i in range(n_runs):
        x = sample_batch[i : i + 1]
        t0 = time.perf_counter()
        _ = keras_model(x, training=False)
        k_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: x})
        o_times_ms.append((time.perf_counter() - t0) * 1000.0)

    def _stats(arr):
        return {
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "std_ms": round(float(np.std(arr)), 2),
        }

    # Energía estimada de inferencia por 1.000 radiografías en CPU (supuesto TDP documentado)
    tdp = CFG.cpu_tdp_watts_assumed
    def _energy_1k(mean_ms: float) -> Dict[str, float]:
        hours = (mean_ms * 1000.0) / (1000.0 * 3600.0)
        kwh = (tdp * hours * CFG.pue_assumed) / 1000.0
        co2_g = kwh * CFG.grid_co2_g_per_kwh_assumed
        return {"kwh_per_1000_imgs": round(kwh, 6), "co2_g_per_1000_imgs": round(co2_g, 4)}

    return {
        "n_parity_samples": int(len(sample_batch)),
        "max_abs_diff": float(f"{np.max(abs_diff):.2e}"),
        "mean_abs_diff": float(f"{np.mean(abs_diff):.2e}"),
        "label_agreement_pct": round(100.0 * label_agree, 2),
        "keras_cpu_latency": _stats(k_times_ms),
        "onnx_cpu_latency": _stats(o_times_ms),
        "speedup_onnx_vs_keras": round(float(np.mean(k_times_ms) / max(np.mean(o_times_ms), 1e-6)), 2),
        "energy_estimate_keras_1k": _energy_1k(float(np.mean(k_times_ms))),
        "energy_estimate_onnx_1k": _energy_1k(float(np.mean(o_times_ms))),
    }


def _plot_fig09_benchmark(bench: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Tamaño en disco de DenseNet121, EfficientNetB0 y ONNX ganador
    label_map = {
        "densenet121": "DenseNet121\n(.keras)",
        "efficientnetb0": "EfficientNetB0\n(.keras)",
        "efficientnetb0_onnx": "EfficientNetB0\n(.onnx)",
    }
    labels_sz = [label_map.get(k.lower(), k.upper()) for k in bench["models_size_mb"].keys()]
    vals_sz = list(bench["models_size_mb"].values())
    colors_sz = [NAVY, TEAL, AMBER][: len(labels_sz)]
    b = axes[0].bar(labels_sz, vals_sz, color=colors_sz, width=0.55)
    axes[0].tick_params(axis="x", labelsize=8.8)
    axes[0].set_title("A. Tamaño del Artefacto (MB)", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_ylabel("Tamaño en disco (MB)")
    for bar in b:
        axes[0].annotate(f"{bar.get_height():.1f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Latencia CPU (media y p95)
    w_lat = bench["parity_and_latency"]
    names = ["Keras Nativo\n(CPU)", "ONNX Runtime\n(CPU)"]
    means = [w_lat["keras_cpu_latency"]["mean_ms"], w_lat["onnx_cpu_latency"]["mean_ms"]]
    p95s = [w_lat["keras_cpu_latency"]["p95_ms"], w_lat["onnx_cpu_latency"]["p95_ms"]]
    x = np.arange(2)
    w = 0.34
    b1 = axes[1].bar(x - w / 2, means, width=w, color=NAVY, label="Media (ms/img)")
    b2 = axes[1].bar(x + w / 2, p95s, width=w, color=TEAL, label="p95 (ms/img)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_title(f"B. Latencia Inferencia — {bench['winner_arch'].upper()}", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_ylabel("Milisegundos por radiografía (ms)")
    axes[1].legend(frameon=False, fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            axes[1].annotate(f"{bar.get_height():.1f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                             ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel C: Huella CO2 estimada por 1.000 inferencias
    co2_vals = [
        w_lat["energy_estimate_keras_1k"]["co2_g_per_1000_imgs"],
        w_lat["energy_estimate_onnx_1k"]["co2_g_per_1000_imgs"],
    ]
    b3 = axes[2].bar(names, co2_vals, color=[SLATE, TEAL], width=0.52)
    axes[2].set_title("C. Huella Estimada por 1.000 RX (gCO₂eq)", fontsize=11, fontweight="bold", color=NAVY)
    axes[2].set_ylabel("gCO₂eq estimado (supuesto TDP)")
    for bar in b3:
        axes[2].annotate(f"{bar.get_height():.2f} g", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    for ax in axes:
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Interoperabilidad ONNX, Latencia CPU y Sostenibilidad Computacional",
                 fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig10_hybrid_architecture(out_path: Path | None = None) -> None:
    """Diagrama limpio de arquitectura híbrida hospitalaria (Edge / API ONNX / Cloud MLOps)."""
    out = out_path or (FIGURES_DIR / "fig10_arquitectura_despliegue_hibrida.png")
    fig, ax = plt.subplots(figsize=(14.5, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Título
    ax.text(7.25, 5.15, "Arquitectura Híbrida de Despliegue Clínico — Apoyo al Triaje Pediátrico",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(7.25, 4.78, "Modelo Human-in-the-Loop con Interoperabilidad ONNX, Privacidad desde el Diseño y Monitoreo MLOps",
            ha="center", va="center", fontsize=9.5, color=SLATE)

    # Cajas principales
    boxes = [
        (0.4, 1.85, 2.2, 2.15, NAVY, "1. Adquisición\nEstación RX / PACS",
         "• Radiografía pediátrica\n• Metadatos DICOM\n• Protocolo de calidad\n• Red local segura"),
        (3.15, 1.85, 2.3, 2.15, TEAL, "2. Anonimización\n& Preprocesamiento",
         "• Eliminación PHI/PII\n• Seudonimización ID\n• RGB 224×224 px\n• Normalización exacta"),
        (6.0, 1.85, 2.45, 2.15, "#115E78", "3. Inferencia Edge\nAPI REST + ONNX",
         "• FastAPI / Docker\n• ONNX Runtime CPU\n• Umbral clínico (val)\n• Baja latencia local"),
        (9.0, 1.85, 2.35, 2.15, AMBER, "4. Triaje Clínico\nHuman-in-the-Loop",
         "• Alerta prioritaria FN↓\n• Revisión radiólogo\n• Explicación LIME\n• Decisión médica final"),
        (11.9, 1.85, 2.25, 2.15, SLATE, "5. Cloud MLOps\n& Gobernanza",
         "• Monitor Data Drift\n• Auditoría FN/FP\n• Aprendizaje Federado\n• Pasaporte de Modelo"),
    ]

    for x, y, w, h, color, head, body in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                       linewidth=1.6, edgecolor=color, facecolor="#F7FAFB")
        ax.add_patch(rect)
        hdr = mpatches.FancyBboxPatch((x, y + h - 0.68), w, 0.68, boxstyle="round,pad=0.06,rounding_size=0.12",
                                      linewidth=0, facecolor=color)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.34, head, ha="center", va="center",
                color="white", fontsize=9.0, fontweight="bold")
        ax.text(x + 0.14, y + h - 0.90, body, ha="left", va="top",
                color="#22313F", fontsize=8.0, linespacing=1.42)

    # Flechas horizontales
    arrows_x = [(2.66, 3.09), (5.51, 5.94), (8.51, 8.94), (11.41, 11.84)]
    for x0, x1 in arrows_x:
        ax.annotate("", xy=(x1, 2.92), xytext=(x0, 2.92),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0))

    # Barra transversal de seguridad / cumplimiento
    gov = mpatches.FancyBboxPatch((0.4, 0.55), 13.75, 0.85, boxstyle="round,pad=0.04,rounding_size=0.12",
                                  linewidth=1.2, edgecolor=TEAL, facecolor=LIGHT_BG)
    ax.add_patch(gov)
    ax.text(7.27, 1.07,
            "Marco Transversal de Seguridad, Ética y Cumplimiento Regulatorio",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=TEAL)
    ax.text(7.27, 0.77,
            "ISO/IEC 42001:2023  |  EU AI Act (Alto Riesgo)  |  NIST AI RMF  |  Modo Sombra (Shadow Mode) previo a producción  |  Cifrado TLS + Registro de Auditoría",
            ha="center", va="center", fontsize=8.2, color=NAVY)

    # Flecha de retroalimentación MLOps -> API
    ax.annotate("", xy=(7.22, 4.08), xytext=(13.02, 4.08),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.4, linestyle="--",
                                connectionstyle="arc3,rad=0.07"))
    ax.text(10.12, 4.56, "Reentrenamiento versionado y actualización controlada de pesos ONNX",
            ha="center", va="center", fontsize=8.0, color=SLATE, style="italic",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))

    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_export_and_benchmark() -> Dict:
    eval_res = json.loads((METRICS_DIR / "evaluation_results.json").read_text(encoding="utf-8"))
    winner_arch = eval_res["winner"]["architecture"]
    w_thr = eval_res["winner"]["clinical_threshold"]
    keras_winner = MODELS_DIR / f"{winner_arch}_stage2_best.keras"
    onnx_winner = MODELS_DIR / f"{winner_arch}_stage2_best.onnx"

    export_info = export_keras_to_onnx(keras_winner, onnx_winner, opset=17)
    sample_batch = _load_sample_images(METRICS_DIR / f"predictions_test_{winner_arch}_stage2.csv", winner_arch, max_n=120)
    parity_latency = benchmark_parity_and_latency(keras_winner, onnx_winner, winner_arch, sample_batch, w_thr)

    models_size_mb = {}
    for arch in CFG.architectures:
        p = MODELS_DIR / f"{arch}_stage2_best.keras"
        if p.exists():
            models_size_mb[arch] = round(p.stat().st_size / (1024 ** 2), 2)
    models_size_mb[f"{winner_arch}_onnx"] = export_info["onnx_size_mb"]

    bench = {
        "winner_arch": winner_arch,
        "clinical_threshold": w_thr,
        "export_info": export_info,
        "models_size_mb": models_size_mb,
        "parity_and_latency": parity_latency,
        "energy_assumptions": {
            "cpu_tdp_watts": CFG.cpu_tdp_watts_assumed,
            "pue": CFG.pue_assumed,
            "grid_co2_g_per_kwh": CFG.grid_co2_g_per_kwh_assumed,
        },
    }

    (METRICS_DIR / "onnx_benchmark.json").write_text(
        json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _plot_fig09_benchmark(bench, FIGURES_DIR / "fig09_benchmark_eficiencia_onnx_sostenibilidad.png")
    plot_fig10_hybrid_architecture(FIGURES_DIR / "fig10_arquitectura_despliegue_hibrida.png")
    print(f"[ONNX] Exportado: {onnx_winner} | Max diff: {parity_latency['max_abs_diff']} | Speedup: {parity_latency['speedup_onnx_vs_keras']}x")
    return bench


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenera solo fig09 y fig10 usando outputs/metrics/onnx_benchmark.json existente.",
    )
    args = parser.parse_args()
    if args.plots_only:
        bench_data = json.loads((METRICS_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
        _plot_fig09_benchmark(bench_data, FIGURES_DIR / "fig09_benchmark_eficiencia_onnx_sostenibilidad.png")
        plot_fig10_hybrid_architecture(FIGURES_DIR / "fig10_arquitectura_despliegue_hibrida.png")
        print("[ONNX] Figuras fig09 y fig10 regeneradas desde onnx_benchmark.json.")
    else:
        run_export_and_benchmark()
