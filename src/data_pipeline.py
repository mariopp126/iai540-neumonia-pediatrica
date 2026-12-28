"""Fase 1 — Partición leak-free por paciente, pipeline tf.data y pesos de clase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

from src.config import CFG, FIGURES_DIR, METRICS_DIR
from src.eda import plot_fig01_distributions

AUTOTUNE = tf.data.AUTOTUNE


def create_leak_free_split(
    df_inventory: pd.DataFrame,
    val_ratio: float = CFG.val_ratio,
    seed: int = CFG.seed,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Mantiene `test/` oficial intacto y fusiona `train/` + `val/` oficiales.
    En `PNEUMONIA` agrupa por `patient_id` (si existe) para evitar fuga entre train y val.
    En `NORMAL` (sin `patient_id` en el nombre) aplica división estratificada reproducible.
    """
    df = df_inventory.copy()
    df["new_split"] = df["orig_split"]

    pool = df[df["orig_split"].isin(["train", "val"])].copy()
    pneu = pool[pool["label_name"] == "PNEUMONIA"].copy()
    norm = pool[pool["label_name"] == "NORMAL"].copy()

    # División agrupada por paciente en PNEUMONIA
    pneu_groups = pneu["patient_id"].fillna(pneu["filename"])
    gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, va_idx = next(gss.split(pneu, groups=pneu_groups))
    pneu_train_idx = pneu.iloc[tr_idx].index
    pneu_val_idx = pneu.iloc[va_idx].index

    # Verificación estricta de no solapamiento de patient_id conocidos
    train_pids = set(pneu.loc[pneu_train_idx, "patient_id"].dropna())
    val_pids = set(pneu.loc[pneu_val_idx, "patient_id"].dropna())
    patient_overlap = sorted(train_pids.intersection(val_pids))

    # División reproducible en NORMAL
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    n_tr_idx, n_va_idx = next(sss.split(norm, norm["label"]))
    norm_train_idx = norm.iloc[n_tr_idx].index
    norm_val_idx = norm.iloc[n_va_idx].index

    df.loc[pneu_train_idx, "new_split"] = "train"
    df.loc[norm_train_idx, "new_split"] = "train"
    df.loc[pneu_val_idx, "new_split"] = "val"
    df.loc[norm_val_idx, "new_split"] = "val"

    # Comprobar duplicados MD5 exactos entre train y val (o con test)
    train_md5 = set(df[df["new_split"] == "train"]["md5"])
    val_md5 = set(df[df["new_split"] == "val"]["md5"])
    test_md5 = set(df[df["new_split"] == "test"]["md5"])

    # Guardar manifest y resumen
    manifest_path = METRICS_DIR / "split_manifest.csv"
    df.to_csv(manifest_path, index=False)

    # Calcular pesos de clase SOLO sobre el conjunto de entrenamiento
    train_labels = df[df["new_split"] == "train"]["label"].values
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_labels)
    class_weight_dict = {int(c): round(float(w), 6) for c, w in zip(classes, weights)}

    counts_new = (
        df.groupby(["new_split", "label_name"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    subtype_new = (
        df.groupby(["new_split", "subtype"]).size().unstack(fill_value=0).to_dict(orient="index")
    )

    summary = {
        "seed": seed,
        "val_ratio_target": val_ratio,
        "counts_by_split": counts_new,
        "subtypes_by_split": subtype_new,
        "pneumonia_train_unique_patients": len(train_pids),
        "pneumonia_val_unique_patients": len(val_pids),
        "pneumonia_patient_overlap_train_val": len(patient_overlap),
        "md5_overlap_train_val": len(train_md5.intersection(val_md5)),
        "md5_overlap_train_test": len(train_md5.intersection(test_md5)),
        "md5_overlap_val_test": len(val_md5.intersection(test_md5)),
        "class_weights_balanced": class_weight_dict,
        "manifest_path": str(manifest_path),
    }

    (METRICS_DIR / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_fig01_distributions(df, FIGURES_DIR / "fig01_distribucion_clases_y_subtipos.png")
    print(f"[SPLIT] Overlap pacientes train/val: {summary['pneumonia_patient_overlap_train_val']}")
    print(f"[SPLIT] Pesos de clase (balanced): {class_weight_dict}")
    return df, summary


def build_augmentation_layer(seed: int = CFG.seed) -> tf.keras.Sequential:
    """
    Aumento de datos clínicamente válido SOLO para entrenamiento:
    - Rotación leve (±10°) -> factor ~0.028 (en Keras el factor es fracción de 360°).
    - Traslación y zoom suave (±6%).
    - Variación moderada de brillo/contraste (simulación de exposición radiográfica).
    NO se aplican flips horizontales ni verticales para preservar lateralidad anatómica
    (silueta cardíaca/hemidiafragmas) y evitar distorsionar patrones patológicos.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(factor=0.028, fill_mode="reflect", seed=seed),
            tf.keras.layers.RandomTranslation(height_factor=0.05, width_factor=0.05, fill_mode="reflect", seed=seed + 1),
            tf.keras.layers.RandomZoom(height_factor=(-0.06, 0.06), fill_mode="reflect", seed=seed + 2),
            tf.keras.layers.RandomContrast(factor=0.12, seed=seed + 3),
        ],
        name="clinical_data_augmentation",
    )


def get_preprocess_fn(architecture: str):
    """
    Devuelve la función de preprocesamiento exacta de cada arquitectura en Keras:
    - DenseNet121: `densenet.preprocess_input` (escala [0,255] -> [0,1] y normaliza ImageNet).
    - EfficientNetB0: `efficientnet.preprocess_input` (en Keras EfficientNetB0 contiene
      capa interna Rescaling; verificar que la entrada sea [0, 255] float32 sin dividir por 255).
    """
    arch = architecture.lower()
    if arch == "densenet121":
        return tf.keras.applications.densenet.preprocess_input
    if arch == "efficientnetb0":
        return tf.keras.applications.efficientnet.preprocess_input
    raise ValueError(f"Arquitectura no soportada: {architecture}")


def tf_compatible_resize(img_rgb: np.ndarray, size: tuple[int, int] = CFG.image_size) -> np.ndarray:
    """
    Réplica NumPy exacta de `tf.image.resize(..., method='bilinear')` (centros half-pixel, sin
    antialias), que es el redimensionamiento aplicado por `tf.data` en entrenamiento/evaluación.
    Evita la discrepancia de preprocesamiento entre PIL (filtro con antialias) y TensorFlow
    (verificada: 96.0 % vs. 99.4 % de concordancia de umbral sobre test con EfficientNetB0).
    Devuelve float32 en rango [0, 255].
    """
    x = np.asarray(img_rgb, dtype=np.float32)
    if x.ndim == 2:
        x = np.stack([x, x, x], axis=-1)
    h, w = x.shape[:2]
    oh, ow = int(size[0]), int(size[1])
    if (h, w) == (oh, ow):
        return x.copy()
    ys = np.clip((np.arange(oh, dtype=np.float32) + 0.5) * np.float32(h / oh) - 0.5, 0.0, h - 1.0)
    xs = np.clip((np.arange(ow, dtype=np.float32) + 0.5) * np.float32(w / ow) - 0.5, 0.0, w - 1.0)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = x[y0][:, x0] * (1.0 - wx) + x[y0][:, x1] * wx
    bot = x[y1][:, x0] * (1.0 - wx) + x[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def preprocess_image_numpy(img_rgb_uint8: np.ndarray, architecture: str) -> np.ndarray:
    """Preprocesamiento idéntico para inferencia unitaria, LIME y ONNX."""
    arr = np.asarray(img_rgb_uint8, dtype=np.float32)
    fn = get_preprocess_fn(architecture)
    return fn(arr.copy())


def _load_and_decode(filepath: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(filepath)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, CFG.image_size, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)  # rango [0, 255]
    return img, tf.cast(label, tf.float32)


def make_tf_dataset(
    df: pd.DataFrame,
    split: str,
    architecture: str,
    batch_size: int,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = CFG.seed,
) -> tf.data.Dataset:
    """Construye un objeto `tf.data.Dataset` reproducible para una partición dada."""
    sub = df[df["new_split"] == split].reset_index(drop=True)
    paths = sub["filepath"].values
    labels = sub["label"].values.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(sub), seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_load_and_decode, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)

    if augment:
        aug_layer = build_augmentation_layer(seed=seed)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(aug_layer(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=AUTOTUNE,
        )

    preprocess_fn = get_preprocess_fn(architecture)
    ds = ds.map(
        lambda x, y: (preprocess_fn(x), y),
        num_parallel_calls=AUTOTUNE,
    )
    return ds.prefetch(AUTOTUNE)


def load_split_manifest(manifest_path: Path | None = None) -> pd.DataFrame:
    path = manifest_path or (METRICS_DIR / "split_manifest.csv")
    if not path.exists():
        raise FileNotFoundError(f"No existe el manifiesto de partición: {path}")
    return pd.read_csv(path)
