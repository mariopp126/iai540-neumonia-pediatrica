"""Fase 1 — Auditoría de calidad, duplicados, subtipos y EDA del dataset chest_xray."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CFG, DATASET_DIR, FIGURES_DIR, METRICS_DIR, verify_dataset_layout

# Paleta institucional Carver University
TEAL = "#006E6D"
NAVY = "#0D3B5E"
AMBER = "#C97A2B"
SLATE = "#5C6F7E"
CRIMSON = "#A63232"

IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".bmp"}
PATIENT_RE = re.compile(r"(person\d+)_", re.IGNORECASE)


def parse_subtype_and_patient(filename: str, label_name: str) -> Tuple[str, Optional[str]]:
    """Extrae subtipo (NORMAL / BACTERIA / VIRUS) y patient_id si está disponible."""
    lower = filename.lower()
    if label_name == "NORMAL":
        return "NORMAL", None
    subtype = "UNKNOWN"
    if "bacteria" in lower:
        subtype = "BACTERIA"
    elif "virus" in lower:
        subtype = "VIRUS"
    match = PATIENT_RE.search(filename)
    patient_id = match.group(1).lower() if match else None
    return subtype, patient_id


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Hash perceptual de diferencias (dHash 64 bits) para detectar casi-duplicados."""
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:016x}"


def scan_dataset(dataset_dir: Path = DATASET_DIR) -> Tuple[pd.DataFrame, Dict]:
    """Escanea todas las imágenes, valida integridad, calcula hashes y estadísticas."""
    layout = verify_dataset_layout(dataset_dir)
    if not layout["valid"]:
        raise FileNotFoundError(
            f"Dataset inválido o incompleto en {dataset_dir}. Detalles: {layout}"
        )

    rows: List[Dict] = []
    corrupt_files: List[Dict] = []

    for split in ("train", "val", "test"):
        for cls_idx, cls_name in enumerate(CFG.class_names):
            cls_dir = dataset_dir / split / cls_name
            for path in sorted(cls_dir.iterdir()):
                if not (path.is_file() and path.suffix.lower() in IMAGE_EXTS):
                    continue
                subtype, patient_id = parse_subtype_and_patient(path.name, cls_name)
                try:
                    md5 = compute_md5(path)
                    with Image.open(path) as img:
                        img.load()
                        mode = img.mode
                        width, height = img.size
                        arr = np.asarray(img.convert("L"), dtype=np.float32)
                        p_min = float(arr.min())
                        p_max = float(arr.max())
                        p_mean = float(arr.mean())
                        p_std = float(arr.std())
                        has_nan = bool(np.isnan(arr).any())
                        dhash = compute_dhash(img)
                    rows.append({
                        "filepath": str(path),
                        "filename": path.name,
                        "orig_split": split,
                        "label_name": cls_name,
                        "label": cls_idx,
                        "subtype": subtype,
                        "patient_id": patient_id,
                        "mode": mode,
                        "width": width,
                        "height": height,
                        "aspect_ratio": round(width / height, 4) if height else 0.0,
                        "pixel_min": p_min,
                        "pixel_max": p_max,
                        "pixel_mean": round(p_mean, 3),
                        "pixel_std": round(p_std, 3),
                        "has_nan": has_nan,
                        "md5": md5,
                        "dhash": dhash,
                    })
                except Exception as exc:
                    corrupt_files.append({"filepath": str(path), "error": str(exc)})

    df = pd.DataFrame(rows)

    # Auditoría de duplicados exactos (MD5)
    dup_groups = df[df.duplicated("md5", keep=False)].sort_values("md5")
    cross_split_md5 = []
    for md5_val, grp in dup_groups.groupby("md5"):
        splits_involved = sorted(grp["orig_split"].unique().tolist())
        labels_involved = sorted(grp["label_name"].unique().tolist())
        if len(splits_involved) > 1 or len(labels_involved) > 1:
            cross_split_md5.append({
                "md5": md5_val,
                "count": int(len(grp)),
                "splits": splits_involved,
                "labels": labels_involved,
                "files": grp["filename"].tolist(),
            })

    exact_dup_total_extra = int(df.duplicated("md5", keep="first").sum())
    exact_dup_unique_groups = int(dup_groups["md5"].nunique()) if len(dup_groups) else 0
    near_dup_extra_dhash = int(df.duplicated("dhash", keep="first").sum())

    # Subtipos y modos de color
    orig_split_counts = (
        df.groupby(["orig_split", "label_name"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    subtype_counts = (
        df.groupby(["orig_split", "subtype"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    mode_counts = df["mode"].value_counts().to_dict()

    # Conteos de patient_id en PNEUMONIA
    pneu_df = df[df["label_name"] == "PNEUMONIA"]
    unique_patients = int(pneu_df["patient_id"].nunique(dropna=True))
    pneu_without_pid = int(pneu_df["patient_id"].isna().sum())

    summary = {
        "total_images": int(len(df)),
        "corrupt_images_count": len(corrupt_files),
        "corrupt_images": corrupt_files,
        "nan_images_count": int(df["has_nan"].sum()),
        "orig_split_counts": orig_split_counts,
        "subtype_counts": subtype_counts,
        "color_mode_counts": {str(k): int(v) for k, v in mode_counts.items()},
        "dimensions": {
            "width_min": int(df["width"].min()),
            "width_median": float(df["width"].median()),
            "width_max": int(df["width"].max()),
            "height_min": int(df["height"].min()),
            "height_median": float(df["height"].median()),
            "height_max": int(df["height"].max()),
            "aspect_ratio_min": float(df["aspect_ratio"].min()),
            "aspect_ratio_median": float(df["aspect_ratio"].median()),
            "aspect_ratio_max": float(df["aspect_ratio"].max()),
        },
        "pixel_intensity": {
            "global_min": float(df["pixel_min"].min()),
            "global_max": float(df["pixel_max"].max()),
            "mean_of_means": round(float(df["pixel_mean"].mean()), 2),
            "std_of_means": round(float(df["pixel_mean"].std()), 2),
        },
        "duplicates_audit": {
            "exact_md5_extra_copies": exact_dup_total_extra,
            "exact_md5_groups": exact_dup_unique_groups,
            "cross_split_or_label_md5_groups": len(cross_split_md5),
            "cross_split_details_sample": cross_split_md5[:25],
            "near_dup_dhash_extra_copies": near_dup_extra_dhash,
        },
        "patient_id_audit": {
            "pneumonia_unique_patients": unique_patients,
            "pneumonia_missing_patient_id": pneu_without_pid,
        },
    }

    return df, summary


def plot_fig01_distributions(df_manifest: pd.DataFrame, out_path: Path) -> None:
    """Genera fig01: distribución original vs. corregida y desglose por subtipo."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Partición original
    orig = df_manifest.groupby(["orig_split", "label_name"]).size().unstack(fill_value=0)
    orig = orig.reindex(["train", "val", "test"])
    x = np.arange(len(orig))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, orig["NORMAL"], width=w, color=TEAL, label="NORMAL")
    b2 = axes[0].bar(x + w / 2, orig["PNEUMONIA"], width=w, color=NAVY, label="PNEUMONIA")
    axes[0].set_title("A. Partición Oficial (Kermany et al.)", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["train", "val\n(insuficiente)", "test"], fontsize=10)
    axes[0].set_ylabel("Número de imágenes", fontsize=10)
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: Partición corregida (sin fuga de paciente en train/val)
    if "new_split" in df_manifest.columns:
        corr = df_manifest.groupby(["new_split", "label_name"]).size().unstack(fill_value=0)
        corr = corr.reindex(["train", "val", "test"])
        b1 = axes[1].bar(x - w / 2, corr["NORMAL"], width=w, color=TEAL, label="NORMAL")
        b2 = axes[1].bar(x + w / 2, corr["PNEUMONIA"], width=w, color=NAVY, label="PNEUMONIA")
        axes[1].set_title("B. Partición Corregida (Leak-Free)", fontsize=11, fontweight="bold", color=NAVY)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(["train\n(~85% fusión)", "val\n(~15% fusión)", "test\n(intacto)"], fontsize=10)
        axes[1].legend(frameon=False, fontsize=9)
        axes[1].grid(axis="y", alpha=0.25, linestyle="--")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                axes[1].annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                                 ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel C: Subtipos clínicos
    sub_col = "new_split" if "new_split" in df_manifest.columns else "orig_split"
    sub = df_manifest.groupby([sub_col, "subtype"]).size().unstack(fill_value=0)
    sub = sub.reindex(["train", "val", "test"])
    bottom = np.zeros(len(sub))
    colors = {"NORMAL": TEAL, "BACTERIA": NAVY, "VIRUS": AMBER, "UNKNOWN": SLATE}
    for st in [c for c in ("NORMAL", "BACTERIA", "VIRUS", "UNKNOWN") if c in sub.columns]:
        vals = sub[st].values
        axes[2].bar(x, vals, bottom=bottom, width=0.55, color=colors[st], label=st)
        for i, v in enumerate(vals):
            if v > 120:
                axes[2].text(x[i], bottom[i] + v / 2, f"{int(v)}",
                             ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottom += vals
    axes[2].set_title("C. Desglose por Subtipo Clínico", fontsize=11, fontweight="bold", color=NAVY)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["train", "val", "test"], fontsize=10)
    axes[2].legend(frameon=False, fontsize=9)
    axes[2].grid(axis="y", alpha=0.25, linestyle="--")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        "Distribución de Clases, Re-partición Sin Fuga de Paciente y Subtipos de Neumonía",
        fontsize=12.5, fontweight="bold", color=NAVY, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig02_samples_and_dims(df_manifest: pd.DataFrame, out_path: Path) -> None:
    """Genera fig02: mosaico radiográfico + resoluciones + histograma de intensidades."""
    fig = plt.figure(figsize=(15, 7.6), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    # Fila superior: 3 ejemplos reales representativos
    for idx, (subtype, title, color) in enumerate([
        ("NORMAL", "NORMAL (sin hallazgos)", TEAL),
        ("BACTERIA", "PNEUMONIA — Bacteriana", NAVY),
        ("VIRUS", "PNEUMONIA — Viral", AMBER),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        subset = df_manifest[df_manifest["subtype"] == subtype]
        if len(subset) > 0:
            row = subset.iloc[min(5, len(subset) - 1)]
            with Image.open(row["filepath"]) as im:
                ax.imshow(np.asarray(im.convert("L")), cmap="gray")
            ax.set_xlabel(f"{row['filename']} ({int(row['width'])}×{int(row['height'])} px)", fontsize=8)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=color)
        ax.set_xticks([])
        ax.set_yticks([])

    # Fila inferior Panel 1: Dispersión de ancho vs alto
    ax1 = fig.add_subplot(gs[1, 0])
    sample_df = df_manifest.sample(n=min(1500, len(df_manifest)), random_state=CFG.seed)
    for cls_name, color in [("NORMAL", TEAL), ("PNEUMONIA", NAVY)]:
        sub = sample_df[sample_df["label_name"] == cls_name]
        ax1.scatter(sub["width"], sub["height"], alpha=0.35, s=12, color=color, label=cls_name)
    ax1.set_title("A. Resoluciones Originales (muestra)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Ancho (px)")
    ax1.set_ylabel("Alto (px)")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(alpha=0.25, linestyle="--")

    # Fila inferior Panel 2: Distribución de relación de aspecto
    ax2 = fig.add_subplot(gs[1, 1])
    for cls_name, color in [("NORMAL", TEAL), ("PNEUMONIA", NAVY)]:
        sub = df_manifest[df_manifest["label_name"] == cls_name]
        ax2.hist(sub["aspect_ratio"], bins=30, alpha=0.55, density=True, color=color, label=cls_name)
    ax2.set_title("B. Relación de Aspecto (Ancho / Alto)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Ancho / Alto")
    ax2.set_ylabel("Densidad")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(alpha=0.25, linestyle="--")

    # Fila inferior Panel 3: Distribución de intensidad media por imagen
    ax3 = fig.add_subplot(gs[1, 2])
    for cls_name, color in [("NORMAL", TEAL), ("PNEUMONIA", NAVY)]:
        sub = df_manifest[df_manifest["label_name"] == cls_name]
        ax3.hist(sub["pixel_mean"], bins=30, alpha=0.55, density=True, color=color, label=cls_name)
    ax3.set_title("C. Intensidad Media de Píxeles", fontsize=10.5, fontweight="bold", color=NAVY)
    ax3.set_xlabel("Intensidad media (0–255)")
    ax3.set_ylabel("Densidad")
    ax3.legend(frameon=False, fontsize=8.5)
    ax3.grid(alpha=0.25, linestyle="--")

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        "Muestra Comparativa de Radiografías Pediátricas y Perfil Geométrico/Fotométrico del Dataset",
        fontsize=12.5, fontweight="bold", color=NAVY, y=0.99,
    )
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_eda() -> Tuple[pd.DataFrame, Dict]:
    """Ejecuta el EDA completo y guarda el manifiesto CSV y el resumen JSON."""
    df, summary = scan_dataset(DATASET_DIR)
    df.to_csv(METRICS_DIR / "dataset_inventory.csv", index=False)
    (METRICS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_fig02_samples_and_dims(df, FIGURES_DIR / "fig02_muestra_radiografias_y_dimensiones.png")
    print(f"[EDA] Imágenes auditadas: {summary['total_images']}")
    print(f"[EDA] Duplicados MD5 extra: {summary['duplicates_audit']['exact_md5_extra_copies']}")
    print(f"[EDA] Duplicados cruzados split/etiqueta: {summary['duplicates_audit']['cross_split_or_label_md5_groups']}")
    print(f"[EDA] Modos de color: {summary['color_mode_counts']}")
    return df, summary


if __name__ == "__main__":
    df_inv, _ = run_eda()
    plot_fig01_distributions(df_inv, FIGURES_DIR / "fig01_distribucion_clases_y_subtipos.png")
